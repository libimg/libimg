//! Clean-room dual-illuminant DNG Camera Profile (`DCP`) color pipeline and
//! pure-image Lens Correction Profile (`LCP`) model.
//!
//! - [`DngCameraProfile`]: dual-illuminant `ColorMatrix1/2`,
//!   `CalibrationIlluminant1/2`, `CameraCalibration1/2`, and `ForwardMatrix1/2`
//!   with iterative inverse-CCT (mired) interpolation (Adobe DNG 1.4 §6),
//!   `BaselineExposure`, 2.5D/3D `HueSatMap1/2`, and 3D `LookTable` HSV LUTs in
//!   ROMM/ProPhoto RGB (D50), plus TOML and standard `.dcp` (`0x4352`) binary
//!   TIFF-container loaders/writers built on `TiffReaderCtx`.
//! - [`LensCorrectionProfile`]: radial + tangential distortion, radial vignette
//!   compensation, and per-channel red/blue transverse chromatic aberration
//!   (TCA), with TOML and compact versioned binary (`LLCP` v1) loaders/writers.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_io::container::{read_u16_endian, read_u32_endian};
use libimg_io::{ByteSource, SafeCursor, SliceSource};
use libimg_ops::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use libimg_ops::point::{validate_color_matrix_3x3, validate_exposure};
use serde::{Deserialize, Serialize};

use crate::camera::det_3x3;
use crate::demosaic::{
    D65_XYZ, bradford_cat, derive_rgb_to_xyz, derive_srgb_to_xyz_d65, invert_3x3_f64, mul_mat_mat,
    mul_mat_vec,
};
use crate::dng::{ParsedIfd, TiffReaderCtx};
use crate::dng_opcodes::clamp_coord;
use crate::unpack::{try_alloc_vec_cap, try_alloc_vec_filled};

/// Standard Adobe `.dcp` TIFF-variant header magic (`0x4352`: `RC` LE / `CR` BE).
pub const DCP_TIFF_MAGIC: u16 = 0x4352;

/// Maximum HSV LUT entries (`hue_divs * sat_divs * val_divs`) accepted per table.
pub const MAX_HSV_LUT_ENTRIES: u64 = 1_048_576;

/// Maximum binary `.dcp` container size accepted by [`DngCameraProfile::from_dcp_bytes`].
pub const MAX_DCP_BYTES: u64 = 16 * 1024 * 1024;

/// Compact versioned binary magic for [`LensCorrectionProfile`] (`LLCP` v1).
const LCP_BIN_MAGIC: &[u8; 8] = b"LLCP\x01\x00\x00\x00";
const MAX_LCP_NAME_BYTES: usize = 1024;

/// ICC / DNG standard D50 white point (`Y = 1.0`).
const D50_XYZ: [f64; 3] = [0.9642, 1.0, 0.8249];

// Standard DNG / DCP TIFF tag IDs.
pub(crate) const TAG_UNIQUE_CAMERA_MODEL: u16 = 50708;
pub(crate) const TAG_COLOR_MATRIX_1: u16 = 50721;
pub(crate) const TAG_COLOR_MATRIX_2: u16 = 50722;
pub(crate) const TAG_CAMERA_CALIBRATION_1: u16 = 50723;
pub(crate) const TAG_CAMERA_CALIBRATION_2: u16 = 50724;
pub(crate) const TAG_BASELINE_EXPOSURE: u16 = 50730;
pub(crate) const TAG_CALIBRATION_ILLUMINANT_1: u16 = 50778;
pub(crate) const TAG_CALIBRATION_ILLUMINANT_2: u16 = 50779;
/// Maximum number of `(x, y)` control points accepted in a DNG `ProfileToneCurve` (`50940`).
pub const MAX_TONE_CURVE_POINTS: usize = 8192;

/// Number of uniformly spaced samples in a baked [`ProfileToneCurveLut`] (`0..=1024`).
const TONE_CURVE_LUT_STEPS: usize = 1024;

pub(crate) const TAG_PROFILE_NAME: u16 = 50936;
pub(crate) const TAG_PROFILE_HUE_SAT_MAP_DIMS: u16 = 50937;
pub(crate) const TAG_PROFILE_HUE_SAT_MAP_DATA_1: u16 = 50938;
pub(crate) const TAG_PROFILE_HUE_SAT_MAP_DATA_2: u16 = 50939;
pub(crate) const TAG_PROFILE_TONE_CURVE: u16 = 50940;
pub(crate) const TAG_FORWARD_MATRIX_1: u16 = 50964;
pub(crate) const TAG_FORWARD_MATRIX_2: u16 = 50965;
pub(crate) const TAG_PROFILE_LOOK_TABLE_DIMS: u16 = 50981;
pub(crate) const TAG_PROFILE_LOOK_TABLE_DATA: u16 = 50982;
pub(crate) const TAG_PROFILE_HUE_SAT_MAP_ENCODING: u16 = 51107;
pub(crate) const TAG_PROFILE_LOOK_TABLE_ENCODING: u16 = 51108;

const IDENTITY_3X3: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

const fn default_illuminant1() -> u16 {
    21 // D65
}

const fn default_identity_3x3() -> [[f32; 3]; 3] {
    IDENTITY_3X3
}

/// Value-axis encoding for DNG `ProfileHueSatMap` and `ProfileLookTable` LUTs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HsvLutEncoding {
    /// Linear ProPhoto RGB value (`0`).
    #[default]
    Linear,
    /// sRGB-encoded ProPhoto RGB value (`1`).
    Srgb,
}

impl HsvLutEncoding {
    pub const fn to_dng_code(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::Srgb => 1,
        }
    }

    pub fn from_dng_code(code: u64) -> ImgResult<Self> {
        match code {
            0 => Ok(Self::Linear),
            1 => Ok(Self::Srgb),
            other => Err(ImgError::unsupported(
                format!("unsupported DNG HSV LUT encoding {other}"),
                None,
            )),
        }
    }
}

/// 2.5D (`val_divs == 1`) or 3D HSV hue-shift / saturation-scale / value-scale LUT.
///
/// Entries follow the Adobe DNG 1.4 memory order: `val` outer, `hue` middle,
/// `sat` inner, with each triple `[hue_shift_deg, sat_scale, val_scale]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HsvLut {
    pub hue_divs: u32,
    pub sat_divs: u32,
    pub val_divs: u32,
    #[serde(default)]
    pub encoding: HsvLutEncoding,
    pub data: Vec<[f32; 3]>,
}

impl HsvLut {
    /// Validate dimensions, entry count, finiteness, and non-negative scale factors.
    pub fn validate(&self) -> ImgResult<()> {
        let expected = checked_hsv_lut_entries(self.hue_divs, self.sat_divs, self.val_divs)?;
        if self.data.len() as u64 != expected {
            return Err(ImgError::malformed_bounds(
                "HSV LUT data length does not match hue_divs * sat_divs * val_divs",
                None,
                expected,
                self.data.len() as u64,
            ));
        }
        for &[dh, ss, vs] in &self.data {
            if !dh.is_finite() || !ss.is_finite() || !vs.is_finite() || ss < 0.0 || vs < 0.0 {
                return Err(ImgError::malformed(
                    "HSV LUT entry must be finite with sat_scale >= 0 and val_scale >= 0",
                    None,
                ));
            }
        }
        Ok(())
    }

    /// Return `true` when every entry is the identity `[0.0, 1.0, 1.0]`.
    pub fn is_identity(&self) -> bool {
        self.data.iter().all(|&e| e == [0.0, 1.0, 1.0])
    }

    /// Sample `[hue_shift_deg, sat_scale, val_scale]` at `(h_deg, s, v_enc)` using
    /// cyclic-hue trilinear (or 2.5D bilinear when `val_divs == 1`) interpolation.
    #[inline]
    pub fn sample(&self, h_deg: f32, s: f32, v_enc: f32) -> [f32; 3] {
        let hd = self.hue_divs as usize;
        let sd = self.sat_divs as usize;
        let vd = self.val_divs as usize;
        if hd == 0
            || sd < 2
            || vd == 0
            || self.data.len() < hd.saturating_mul(sd).saturating_mul(vd)
        {
            return [0.0, 1.0, 1.0];
        }

        let hf = (h_deg.rem_euclid(360.0) / 360.0) * (hd as f32);
        let h0 = (hf.floor() as usize) % hd;
        let h1 = (h0 + 1) % hd;
        let th = hf - hf.floor();

        let sf = s.clamp(0.0, 1.0) * ((sd - 1) as f32);
        let s0 = (sf.floor() as usize).min(sd - 1);
        let s1 = (s0 + 1).min(sd - 1);
        let ts = sf - (s0 as f32);

        let sample_slice = |vi: usize| -> [f32; 3] {
            let v_base = vi * hd * sd;
            let e00 = self.data[v_base + h0 * sd + s0];
            let e01 = self.data[v_base + h0 * sd + s1];
            let e10 = self.data[v_base + h1 * sd + s0];
            let e11 = self.data[v_base + h1 * sd + s1];
            let a = lerp3(e00, e01, ts);
            let b = lerp3(e10, e11, ts);
            lerp3(a, b, th)
        };

        if vd == 1 {
            sample_slice(0)
        } else {
            let vf = v_enc.clamp(0.0, 1.0) * ((vd - 1) as f32);
            let v0 = (vf.floor() as usize).min(vd - 1);
            let v1 = (v0 + 1).min(vd - 1);
            let tv = vf - (v0 as f32);
            lerp3(sample_slice(v0), sample_slice(v1), tv)
        }
    }

    /// Apply this HSV LUT to a linear RGB triplet (typically ROMM/ProPhoto RGB).
    #[inline]
    pub fn apply_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        apply_hsv_delta(rgb, self.encoding, |h, s, ve| self.sample(h, s, ve))
    }
}

fn checked_hsv_lut_entries(hue_divs: u32, sat_divs: u32, val_divs: u32) -> ImgResult<u64> {
    if hue_divs < 1 || sat_divs < 2 || val_divs < 1 {
        return Err(ImgError::malformed(
            "HSV LUT requires hue_divs >= 1, sat_divs >= 2, and val_divs >= 1",
            None,
        ));
    }
    let entries = u64::from(hue_divs)
        .checked_mul(u64::from(sat_divs))
        .and_then(|v| v.checked_mul(u64::from(val_divs)))
        .ok_or_else(|| ImgError::overflow("dcp_hsv_lut_entries", None, None))?;
    if entries > MAX_HSV_LUT_ENTRIES {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            MAX_HSV_LUT_ENTRIES * 12,
            entries.saturating_mul(12),
        ));
    }
    Ok(entries)
}

#[inline]
fn apply_hsv_delta<F>(rgb: [f32; 3], encoding: HsvLutEncoding, sample: F) -> [f32; 3]
where
    F: FnOnce(f32, f32, f32) -> [f32; 3],
{
    let r = if rgb[0].is_finite() {
        rgb[0].max(0.0)
    } else {
        0.0
    };
    let g = if rgb[1].is_finite() {
        rgb[1].max(0.0)
    } else {
        0.0
    };
    let b = if rgb[2].is_finite() {
        rgb[2].max(0.0)
    } else {
        0.0
    };
    let (h, s, v) = rgb_to_hsv(r, g, b);
    if v <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let v_enc = match encoding {
        HsvLutEncoding::Linear => v,
        HsvLutEncoding::Srgb => linear_to_srgb_channel(v.clamp(0.0, 1.0)),
    };
    let [dh, ss, vs] = sample(h, s, v_enc);
    let h_out = (h + dh).rem_euclid(360.0);
    let s_out = (s * ss).clamp(0.0, 1.0);
    let v_out = match encoding {
        HsvLutEncoding::Linear => (v * vs).max(0.0),
        HsvLutEncoding::Srgb => {
            let scaled = srgb_to_linear_channel((v_enc * vs).clamp(0.0, 1.0));
            if v <= 1.0 {
                scaled
            } else {
                // `v_enc` is pinned at `linear_to_srgb_channel(1.0)` for `v >= 1.0`, so
                // scaling linearly by `v` preserves C0 continuity across `v = 1.0`.
                v * scaled
            }
        }
    };
    hsv_to_rgb(h_out, s_out, v_out)
}

/// Validated DNG/DCP 1D `ProfileToneCurve` (`50940`) represented as `(x, y)` control
/// points in `[0.0, 1.0]` with strictly increasing `x`, interpolated via a
/// shape-preserving monotone piecewise cubic Hermite spline (PCHIP).
///
/// **Application domain:** In [`DngCameraProfile`], this curve is evaluated directly on
/// **linear** ProPhoto RGB values (clamped to `[0.0, 1.0]`) after `BaselineExposure` and
/// `ProfileLookTable` and before converting to linear sRGB — rather than inside a
/// gamma-1.8/2.2-encoded ProPhoto RGB space (unlike some Adobe DNG SDK rendering paths).
/// Callers needing gamma-encoded evaluation should pre-encode/decode around
/// [`ProfileToneCurveLut::apply_rgb`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileToneCurve {
    /// Control points `[x, y]` (`2..=MAX_TONE_CURVE_POINTS`, strictly increasing `x`).
    pub points: Vec<[f32; 2]>,
}

/// Baked 1D lookup table (`1025` entries over `[0.0, 1.0]`) for fast [`ProfileToneCurve`]
/// evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileToneCurveLut {
    table: Box<[f32; TONE_CURVE_LUT_STEPS + 1]>,
}

impl ProfileToneCurve {
    /// Construct and validate a tone curve from `[x, y]` control points.
    pub fn new(points: Vec<[f32; 2]>) -> ImgResult<Self> {
        let curve = Self { points };
        curve.validate()?;
        Ok(curve)
    }

    /// Construct and validate a tone curve from flat interleaved `[x0, y0, x1, y1, ...]` floats.
    pub fn from_flat(values: &[f32]) -> ImgResult<Self> {
        if !values.len().is_multiple_of(2) {
            return Err(ImgError::malformed(
                format!(
                    "DNG ProfileToneCurve (50940) length must be even, got {}",
                    values.len()
                ),
                None,
            ));
        }
        let n_pts = values.len() / 2;
        if !(2..=MAX_TONE_CURVE_POINTS).contains(&n_pts) {
            return Err(ImgError::malformed_bounds(
                "DNG ProfileToneCurve (50940) point count out of range 2..=8192",
                None,
                MAX_TONE_CURVE_POINTS as u64,
                n_pts as u64,
            ));
        }
        Self::new(values.as_chunks::<2>().0.to_vec())
    }

    /// Validate control-point count, finiteness, `[0, 1]` bounds, and strict `x` monotonicity.
    pub fn validate(&self) -> ImgResult<()> {
        let n = self.points.len();
        if !(2..=MAX_TONE_CURVE_POINTS).contains(&n) {
            return Err(ImgError::malformed_bounds(
                "DNG ProfileToneCurve (50940) point count out of range 2..=8192",
                None,
                MAX_TONE_CURVE_POINTS as u64,
                n as u64,
            ));
        }
        let mut prev_x: Option<f32> = None;
        for (i, &[x, y]) in self.points.iter().enumerate() {
            if !x.is_finite()
                || !y.is_finite()
                || !(0.0..=1.0).contains(&x)
                || !(0.0..=1.0).contains(&y)
            {
                return Err(ImgError::malformed(
                    format!("DNG ProfileToneCurve point {i} ({x}, {y}) must be finite in [0, 1]"),
                    None,
                ));
            }
            if let Some(px) = prev_x
                && x <= px
            {
                return Err(ImgError::malformed(
                    format!(
                        "DNG ProfileToneCurve X coordinates must be strictly increasing (index {i}: {x} <= {px})"
                    ),
                    None,
                ));
            }
            prev_x = Some(x);
        }
        Ok(())
    }

    /// Return `true` when the curve spans `[0, 1]` with `y == x` at every control point.
    pub fn is_identity(&self) -> bool {
        self.points.len() >= 2
            && self.points.first() == Some(&[0.0, 0.0])
            && self.points.last() == Some(&[1.0, 1.0])
            && self.points.iter().all(|&[x, y]| x == y)
    }

    /// Flatten control points into `[x0, y0, x1, y1, ...]` for TIFF tag `50940` encoding.
    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.points.len() * 2);
        for &[x, y] in &self.points {
            out.push(x);
            out.push(y);
        }
        out
    }

    fn compute_slopes(&self) -> Vec<f64> {
        let n = self.points.len();
        let mut h = Vec::with_capacity(n - 1);
        let mut d = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let hi = f64::from(self.points[i + 1][0]) - f64::from(self.points[i][0]);
            let di = (f64::from(self.points[i + 1][1]) - f64::from(self.points[i][1])) / hi;
            h.push(hi);
            d.push(if di.is_finite() { di } else { 0.0 });
        }
        if n == 2 {
            return vec![d[0], d[0]];
        }
        let mut m = vec![0.0_f64; n];
        for i in 1..n - 1 {
            let d0 = d[i - 1];
            let d1 = d[i];
            if (d0 > 0.0 && d1 > 0.0) || (d0 < 0.0 && d1 < 0.0) {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                let slope = (w1 + w2) / (w1 / d0 + w2 / d1);
                m[i] = if slope.is_finite() { slope } else { 0.0 };
            }
        }
        m[0] = pchip_end_slope(h[0], h[1], d[0], d[1]);
        m[n - 1] = pchip_end_slope(h[n - 2], h[n - 3], d[n - 2], d[n - 3]);
        m
    }

    #[inline]
    fn eval_segment(&self, slopes: &[f64], seg: usize, x: f64) -> f32 {
        let x0 = f64::from(self.points[seg][0]);
        let y0 = f64::from(self.points[seg][1]);
        let x1 = f64::from(self.points[seg + 1][0]);
        let y1 = f64::from(self.points[seg + 1][1]);
        let h = x1 - x0;
        let t = ((x - x0) / h).clamp(0.0, 1.0);
        let t2 = t * t;
        let h00 = (2.0 * t - 3.0) * t2 + 1.0;
        let h10 = ((t - 2.0) * t + 1.0) * t;
        let h01 = (-2.0 * t + 3.0) * t2;
        let h11 = (t - 1.0) * t2;
        let y = h00 * y0 + h10 * h * slopes[seg] + h01 * y1 + h11 * h * slopes[seg + 1];
        if y.is_finite() {
            y.clamp(0.0, 1.0) as f32
        } else {
            y0 as f32
        }
    }

    /// Bake this tone curve into a `1025`-entry uniform 1D LUT after validating it.
    pub fn build_lut(&self) -> ImgResult<ProfileToneCurveLut> {
        self.validate()?;
        let slopes = self.compute_slopes();
        let mut table = Box::new([0.0_f32; TONE_CURVE_LUT_STEPS + 1]);
        let n = self.points.len();
        let first_x = f64::from(self.points[0][0]);
        let first_y = self.points[0][1];
        let last_x = f64::from(self.points[n - 1][0]);
        let last_y = self.points[n - 1][1];
        let mut seg = 0usize;
        for (k, slot) in table.iter_mut().enumerate() {
            let x = (k as f64) / (TONE_CURVE_LUT_STEPS as f64);
            if x <= first_x {
                *slot = first_y;
            } else if x >= last_x {
                *slot = last_y;
            } else {
                while seg + 2 < n && x > f64::from(self.points[seg + 1][0]) {
                    seg += 1;
                }
                *slot = self.eval_segment(&slopes, seg, x);
            }
        }
        Ok(ProfileToneCurveLut { table })
    }
}

#[inline]
fn pchip_end_slope(h0: f64, h1: f64, d0: f64, d1: f64) -> f64 {
    if d0 == 0.0 {
        return 0.0;
    }
    let m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if !m.is_finite() || (m > 0.0) != (d0 > 0.0) {
        0.0
    } else if (d0 > 0.0) != (d1 > 0.0) && m.abs() > 3.0 * d0.abs() {
        3.0 * d0
    } else {
        m
    }
}

impl ProfileToneCurveLut {
    /// Borrow the baked uniformly spaced `1025`-entry LUT samples over `[0.0, 1.0]`.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        self.table.as_slice()
    }

    /// Sample the baked 1D tone curve at `x` (clamped to `[0, 1]`; `NaN` maps to `0.0`).
    #[inline]
    pub fn sample(&self, x: f32) -> f32 {
        let xc = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
        let pos = xc * (TONE_CURVE_LUT_STEPS as f32);
        let idx = (pos as usize).min(TONE_CURVE_LUT_STEPS - 1);
        let frac = pos - (idx as f32);
        let a = self.table[idx];
        let b = self.table[idx + 1];
        a + frac * (b - a)
    }

    /// Apply the tone curve directly to an RGB triplet (in the caller's domain; linear
    /// ProPhoto RGB clamped to `[0.0, 1.0]` inside [`DngCameraProfile`]) using
    /// hue-preserving min/mid/max interpolation (mapping `min` and `max` through the
    /// curve and scaling `mid` proportionally).
    #[inline]
    pub fn apply_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let c = [
            if rgb[0].is_nan() {
                0.0
            } else {
                rgb[0].clamp(0.0, 1.0)
            },
            if rgb[1].is_nan() {
                0.0
            } else {
                rgb[1].clamp(0.0, 1.0)
            },
            if rgb[2].is_nan() {
                0.0
            } else {
                rgb[2].clamp(0.0, 1.0)
            },
        ];
        let (mut i0, mut i1, mut i2) = (0usize, 1usize, 2usize);
        if c[i0] > c[i1] {
            core::mem::swap(&mut i0, &mut i1);
        }
        if c[i1] > c[i2] {
            core::mem::swap(&mut i1, &mut i2);
        }
        if c[i0] > c[i1] {
            core::mem::swap(&mut i0, &mut i1);
        }
        let (lo, mid, hi) = (c[i0], c[i1], c[i2]);
        let lo_out = self.sample(lo);
        if hi <= lo {
            return [lo_out; 3];
        }
        let hi_out = self.sample(hi);
        let mid_out = lo_out + (hi_out - lo_out) * ((mid - lo) / (hi - lo));
        let mut out = [0.0_f32; 3];
        out[i0] = lo_out;
        out[i1] = mid_out;
        out[i2] = hi_out;
        out
    }
}

/// Derive a normalized camera-neutral triplet from CIE `(x, y)` chromaticity (`AsShotWhiteXY`,
/// tag `50729`) and an `XYZ -> camera` `ColorMatrix1`, returning `None` when the chromaticity or
/// resulting camera coordinates are non-finite or non-positive.
pub fn xy_to_camera_neutral(xy: [f32; 2], color_matrix_1: &[[f32; 3]; 3]) -> Option<[f32; 3]> {
    let x = f64::from(xy[0]);
    let y = f64::from(xy[1]);
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y <= 0.0 || x + y > 1.0 {
        return None;
    }
    let xyz = [x / y, 1.0, (1.0 - x - y) / y];
    let cam = mul_mat_vec(&mat3_to_f64(color_matrix_1), xyz);
    if cam.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return None;
    }
    let max_c = cam[0].max(cam[1]).max(cam[2]);
    let out = [
        (cam[0] / max_c) as f32,
        (cam[1] / max_c) as f32,
        (cam[2] / max_c) as f32,
    ];
    out.iter().all(|&v| v.is_finite() && v > 0.0).then_some(out)
}

/// Pure-image dual-illuminant DNG Camera Profile (`DCP`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DngCameraProfile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unique_camera_model: Option<String>,
    #[serde(default = "default_illuminant1")]
    pub calibration_illuminant1: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_illuminant2: Option<u16>,
    #[serde(default = "default_identity_3x3")]
    pub color_matrix_1: [[f32; 3]; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_matrix_2: Option<[[f32; 3]; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_calibration_1: Option<[[f32; 3]; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_calibration_2: Option<[[f32; 3]; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forward_matrix_1: Option<[[f32; 3]; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forward_matrix_2: Option<[[f32; 3]; 3]>,
    #[serde(default)]
    pub baseline_exposure: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_sat_map_1: Option<HsvLut>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_sat_map_2: Option<HsvLut>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look_table: Option<HsvLut>,
    /// Optional 1D `ProfileToneCurve` (`50940`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone_curve: Option<ProfileToneCurve>,
}

impl Default for DngCameraProfile {
    fn default() -> Self {
        Self {
            name: None,
            unique_camera_model: None,
            calibration_illuminant1: default_illuminant1(),
            calibration_illuminant2: None,
            color_matrix_1: IDENTITY_3X3,
            color_matrix_2: None,
            camera_calibration_1: None,
            camera_calibration_2: None,
            forward_matrix_1: None,
            forward_matrix_2: None,
            baseline_exposure: 0.0,
            hue_sat_map_1: None,
            hue_sat_map_2: None,
            look_table: None,
            tone_curve: None,
        }
    }
}

/// Precomputed dual-illuminant color transform resolved for a specific `AsShotNeutral`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedDcpTransform<'a> {
    /// Estimated correlated color temperature (Kelvin) of `AsShotNeutral`.
    pub estimated_cct_kelvin: f64,
    /// Interpolation weight in `[0.0, 1.0]` assigned to illuminant 2 (`0.0` = illuminant 1).
    pub illuminant2_weight: f64,
    /// Linear `WB-camera -> linear sRGB (D65)` matrix (excluding `baseline_exposure` and LUTs).
    pub cam_wb_to_srgb: [[f32; 3]; 3],
    cam_wb_to_prophoto: [[f32; 3]; 3],
    prophoto_to_srgb: [[f32; 3]; 3],
    exposure_gain: f32,
    hue_sat_map_1: Option<&'a HsvLut>,
    hue_sat_map_2: Option<&'a HsvLut>,
    look_table: Option<&'a HsvLut>,
    tone_curve_lut: Option<ProfileToneCurveLut>,
}

impl<'a> ResolvedDcpTransform<'a> {
    /// Return `true` when any non-identity HSV LUT or tone curve is active.
    #[inline]
    pub const fn has_luts(&self) -> bool {
        self.hue_sat_map_1.is_some()
            || self.hue_sat_map_2.is_some()
            || self.look_table.is_some()
            || self.tone_curve_lut.is_some()
    }

    /// Linear `WB-camera -> ROMM/ProPhoto RGB (D50)` matrix used when [`Self::has_luts`] is `true`.
    #[inline]
    pub const fn cam_wb_to_prophoto(&self) -> [[f32; 3]; 3] {
        self.cam_wb_to_prophoto
    }

    /// Linear `ROMM/ProPhoto RGB (D50) -> linear sRGB (D65)` matrix used after LUT/curve stages.
    #[inline]
    pub const fn prophoto_to_srgb(&self) -> [[f32; 3]; 3] {
        self.prophoto_to_srgb
    }

    /// Linear gain `2^baseline_exposure` applied after `HueSatMap` and before `LookTable`.
    #[inline]
    pub const fn exposure_gain(&self) -> f32 {
        self.exposure_gain
    }

    /// Active non-identity `ProfileHueSatMapData1`, if present.
    #[inline]
    pub const fn hue_sat_map_1(&self) -> Option<&'a HsvLut> {
        self.hue_sat_map_1
    }

    /// Active non-identity `ProfileHueSatMapData2`, if present.
    #[inline]
    pub const fn hue_sat_map_2(&self) -> Option<&'a HsvLut> {
        self.hue_sat_map_2
    }

    /// Active non-identity `ProfileLookTable`, if present.
    #[inline]
    pub const fn look_table(&self) -> Option<&'a HsvLut> {
        self.look_table
    }

    /// Active baked non-identity `ProfileToneCurve` LUT, if enabled and present.
    #[inline]
    pub const fn tone_curve_lut(&self) -> Option<&ProfileToneCurveLut> {
        self.tone_curve_lut.as_ref()
    }

    /// Transform a single white-balanced linear camera `[R, G, B, A]` pixel into
    /// linear sRGB (D65) with `alpha = 1.0`.
    #[inline]
    pub fn apply_pixel(&self, px: [f32; 4]) -> [f32; 4] {
        let cam = [px[0], px[1], px[2]];
        if !self.has_luts() {
            let s = mul_mat3_f32(&self.cam_wb_to_srgb, cam);
            return [
                s[0] * self.exposure_gain,
                s[1] * self.exposure_gain,
                s[2] * self.exposure_gain,
                1.0,
            ];
        }
        let mut pp = mul_mat3_f32(&self.cam_wb_to_prophoto, cam);
        let w2 = self.illuminant2_weight as f32;
        pp = match (self.hue_sat_map_1, self.hue_sat_map_2) {
            (Some(m1), Some(m2)) if w2 > 0.0 && w2 < 1.0 => {
                apply_hsv_delta(pp, m1.encoding, |h, s, ve| {
                    lerp3(m1.sample(h, s, ve), m2.sample(h, s, ve), w2)
                })
            }
            (Some(m1), Some(_)) if w2 <= 0.0 => m1.apply_rgb(pp),
            (Some(_), Some(m2)) => m2.apply_rgb(pp),
            (Some(m1), None) => m1.apply_rgb(pp),
            (None, Some(m2)) => m2.apply_rgb(pp),
            (None, None) => pp,
        };
        pp = [
            pp[0] * self.exposure_gain,
            pp[1] * self.exposure_gain,
            pp[2] * self.exposure_gain,
        ];
        if let Some(look) = self.look_table {
            pp = look.apply_rgb(pp);
        }
        if let Some(ref tc) = self.tone_curve_lut {
            // Applied directly in linear ProPhoto RGB (clamped to [0, 1]); see
            // `ProfileToneCurve` for the domain contract vs gamma-encoded ProPhoto.
            pp = tc.apply_rgb(pp);
        }
        let s = mul_mat3_f32(&self.prophoto_to_srgb, pp);
        [s[0], s[1], s[2], 1.0]
    }
}

impl DngCameraProfile {
    /// Validate all matrices, exposure, and optional HSV LUTs.
    pub fn validate(&self) -> ImgResult<()> {
        validate_invertible_3x3(&self.color_matrix_1, "color_matrix_1")?;
        if let Some(m) = &self.color_matrix_2 {
            validate_invertible_3x3(m, "color_matrix_2")?;
        }
        if let Some(m) = &self.camera_calibration_1 {
            validate_invertible_3x3(m, "camera_calibration_1")?;
        }
        if let Some(m) = &self.camera_calibration_2 {
            validate_invertible_3x3(m, "camera_calibration_2")?;
        }
        if let Some(m) = &self.forward_matrix_1 {
            validate_color_matrix_3x3(m)?;
        }
        if let Some(m) = &self.forward_matrix_2 {
            validate_color_matrix_3x3(m)?;
        }
        validate_exposure(self.baseline_exposure)?;
        if let Some(lut) = &self.hue_sat_map_1 {
            lut.validate()?;
        }
        if let Some(lut) = &self.hue_sat_map_2 {
            lut.validate()?;
        }
        if let (Some(m1), Some(m2)) = (&self.hue_sat_map_1, &self.hue_sat_map_2)
            && (m1.hue_divs != m2.hue_divs
                || m1.sat_divs != m2.sat_divs
                || m1.val_divs != m2.val_divs
                || m1.encoding != m2.encoding)
        {
            return Err(ImgError::malformed(
                "DCP hue_sat_map_1 and hue_sat_map_2 must share identical dimensions and encoding",
                None,
            ));
        }
        if let Some(lut) = &self.look_table {
            lut.validate()?;
        }
        if let Some(tc) = &self.tone_curve {
            tc.validate()?;
        }
        Ok(())
    }

    /// Parse and validate a [`DngCameraProfile`] from TOML text.
    pub fn from_toml_str(toml_src: &str) -> ImgResult<Self> {
        let profile: Self = toml::from_str(toml_src)
            .map_err(|e| ImgError::malformed(format!("invalid DCP TOML: {e}"), None))?;
        profile.validate()?;
        Ok(profile)
    }

    /// Serialize this [`DngCameraProfile`] to TOML after validation.
    pub fn to_toml_string(&self) -> ImgResult<String> {
        self.validate()?;
        toml::to_string_pretty(self)
            .map_err(|e| ImgError::malformed(format!("failed to serialize DCP TOML: {e}"), None))
    }

    /// Parse a standard binary Adobe `.dcp` container (`II`/`MM` + magic `0x4352`)
    /// under `budget`.
    pub fn from_dcp_bytes(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let len = bytes.len() as u64;
        if len < 8 {
            return Err(ImgError::malformed_bounds(
                "DCP container smaller than 8-byte header",
                Some(0),
                8,
                len,
            ));
        }
        if len > MAX_DCP_BYTES {
            return Err(ImgError::budget_exceeded(
                BudgetKind::MetadataBytes,
                MAX_DCP_BYTES,
                len,
            ));
        }
        budget.check_bytes_read(len)?;
        budget.check_metadata_bytes(len)?;
        let big_endian = match &bytes[0..2] {
            b"II" => false,
            b"MM" => true,
            _ => return Err(ImgError::malformed("invalid DCP byte order", Some(0))),
        };
        let magic = read_u16_endian(&bytes[2..4], big_endian);
        if magic != DCP_TIFF_MAGIC {
            return Err(ImgError::unsupported(
                format!("unsupported DCP header magic 0x{magic:04X} (expected 0x4352)"),
                Some(2),
            ));
        }
        let first_ifd = u64::from(read_u32_endian(&bytes[4..8], big_endian));
        if first_ifd < 8 {
            return Err(ImgError::malformed_bounds(
                "DCP first IFD offset overlaps 8-byte header",
                Some(first_ifd),
                8,
                first_ifd,
            ));
        }
        let src = SliceSource::new(bytes);
        let ctx = TiffReaderCtx {
            source: &src,
            header_bytes: 8,
            source_len: Some(len),
            big_endian,
            is_bigtiff: false,
            budget,
        };
        let mut total_entries = 0u32;
        let mut meta_bytes = 0u64;
        let ifd = ctx.read_ifd(first_ifd, &mut total_entries, &mut meta_bytes)?;
        let profile =
            read_dcp_from_ifds(&ctx, &ifd, &ifd, true, DcpSeed::default())?.ok_or_else(|| {
                ImgError::malformed("DCP container missing required ColorMatrix1 (50721)", None)
            })?;
        profile.validate()?;
        Ok(profile)
    }

    /// Serialize this [`DngCameraProfile`] as a little-endian Adobe `.dcp` (`0x4352`) binary.
    pub fn to_dcp_bytes(&self) -> ImgResult<Vec<u8>> {
        self.validate()?;
        let mut tags: Vec<(u16, u16, u32, Vec<u8>)> = Vec::new();
        if let Some(u) = &self.unique_camera_model {
            let (count, b) = encode_dcp_ascii(u, "dcp_unique_camera_model_len")?;
            tags.push((TAG_UNIQUE_CAMERA_MODEL, 2, count, b));
        }
        tags.push((
            TAG_COLOR_MATRIX_1,
            10,
            9,
            encode_mat3_srational(&self.color_matrix_1)?,
        ));
        if let Some(m) = &self.color_matrix_2 {
            tags.push((TAG_COLOR_MATRIX_2, 10, 9, encode_mat3_srational(m)?));
        }
        if let Some(m) = &self.camera_calibration_1 {
            tags.push((TAG_CAMERA_CALIBRATION_1, 10, 9, encode_mat3_srational(m)?));
        }
        if let Some(m) = &self.camera_calibration_2 {
            tags.push((TAG_CAMERA_CALIBRATION_2, 10, 9, encode_mat3_srational(m)?));
        }
        if self.baseline_exposure != 0.0 {
            tags.push((
                TAG_BASELINE_EXPOSURE,
                10,
                1,
                encode_srational_le(self.baseline_exposure)?,
            ));
        }
        tags.push((
            TAG_CALIBRATION_ILLUMINANT_1,
            3,
            1,
            self.calibration_illuminant1.to_le_bytes().to_vec(),
        ));
        if let Some(i2) = self.calibration_illuminant2 {
            tags.push((
                TAG_CALIBRATION_ILLUMINANT_2,
                3,
                1,
                i2.to_le_bytes().to_vec(),
            ));
        }
        if let Some(name) = &self.name {
            let (count, b) = encode_dcp_ascii(name, "dcp_profile_name_len")?;
            tags.push((TAG_PROFILE_NAME, 2, count, b));
        }
        if let Some(m1) = self.hue_sat_map_1.as_ref().or(self.hue_sat_map_2.as_ref()) {
            tags.push((TAG_PROFILE_HUE_SAT_MAP_DIMS, 4, 3, encode_lut_dims(m1)));
            if let Some(h1) = &self.hue_sat_map_1 {
                let (cnt, b) = encode_lut_data(h1);
                tags.push((TAG_PROFILE_HUE_SAT_MAP_DATA_1, 11, cnt, b));
            }
            if let Some(h2) = &self.hue_sat_map_2 {
                let (cnt, b) = encode_lut_data(h2);
                tags.push((TAG_PROFILE_HUE_SAT_MAP_DATA_2, 11, cnt, b));
            }
            if m1.encoding != HsvLutEncoding::Linear {
                tags.push((
                    TAG_PROFILE_HUE_SAT_MAP_ENCODING,
                    4,
                    1,
                    m1.encoding.to_dng_code().to_le_bytes().to_vec(),
                ));
            }
        }
        if let Some(tc) = &self.tone_curve {
            let flat = tc.to_flat();
            let cnt = flat.len() as u32;
            let b: Vec<u8> = flat.into_iter().flat_map(f32::to_le_bytes).collect();
            tags.push((TAG_PROFILE_TONE_CURVE, 11, cnt, b));
        }
        if let Some(m) = &self.forward_matrix_1 {
            tags.push((TAG_FORWARD_MATRIX_1, 10, 9, encode_mat3_srational(m)?));
        }
        if let Some(m) = &self.forward_matrix_2 {
            tags.push((TAG_FORWARD_MATRIX_2, 10, 9, encode_mat3_srational(m)?));
        }
        if let Some(look) = &self.look_table {
            tags.push((TAG_PROFILE_LOOK_TABLE_DIMS, 4, 3, encode_lut_dims(look)));
            let (cnt, b) = encode_lut_data(look);
            tags.push((TAG_PROFILE_LOOK_TABLE_DATA, 11, cnt, b));
            if look.encoding != HsvLutEncoding::Linear {
                tags.push((
                    TAG_PROFILE_LOOK_TABLE_ENCODING,
                    4,
                    1,
                    look.encoding.to_dng_code().to_le_bytes().to_vec(),
                ));
            }
        }
        tags.sort_by_key(|t| t.0);

        let ifd_off = 8usize;
        let data_base = ifd_off + 2 + tags.len() * 12 + 4;
        let mut out = Vec::with_capacity(data_base + 512);
        out.extend_from_slice(b"II");
        out.extend_from_slice(&DCP_TIFF_MAGIC.to_le_bytes());
        out.extend_from_slice(&(ifd_off as u32).to_le_bytes());
        out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        let mut extra = Vec::new();
        for (tag, ftype, count, payload) in tags {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ftype.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            if payload.len() <= 4 {
                let mut slot = [0u8; 4];
                slot[..payload.len()].copy_from_slice(&payload);
                out.extend_from_slice(&slot);
            } else {
                let off = u32::try_from(data_base + extra.len())
                    .map_err(|_| ImgError::overflow("dcp_encode_offset", None, None))?;
                out.extend_from_slice(&off.to_le_bytes());
                extra.extend_from_slice(&payload);
                if !extra.len().is_multiple_of(2) {
                    extra.push(0);
                }
            }
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&extra);
        Ok(out)
    }

    /// Resolve the dual-illuminant color transform for `as_shot_neutral` using
    /// iterative inverse-CCT (mired) interpolation per Adobe DNG 1.4 §6,
    /// including any non-identity [`Self::tone_curve`].
    pub fn resolve_transform(
        &self,
        as_shot_neutral: [f32; 3],
    ) -> ImgResult<ResolvedDcpTransform<'_>> {
        self.resolve_transform_with_tone_curve(as_shot_neutral, true)
    }

    /// Same as [`Self::resolve_transform`], explicitly controlling whether
    /// [`Self::tone_curve`] is baked and applied.
    pub fn resolve_transform_with_tone_curve(
        &self,
        as_shot_neutral: [f32; 3],
        apply_tone_curve: bool,
    ) -> ImgResult<ResolvedDcpTransform<'_>> {
        self.validate()?;
        for (i, &n) in as_shot_neutral.iter().enumerate() {
            if !n.is_finite() || n <= 0.0 {
                return Err(ImgError::malformed(
                    format!("as_shot_neutral[{i}] must be finite and strictly positive"),
                    None,
                ));
            }
        }
        let neutral = [
            f64::from(as_shot_neutral[0]),
            f64::from(as_shot_neutral[1]),
            f64::from(as_shot_neutral[2]),
        ];
        let cm1 = mat3_to_f64(&self.color_matrix_1);
        let cm2 = self.color_matrix_2.as_ref().map(mat3_to_f64);
        let cc1 = mat3_to_f64(self.camera_calibration_1.as_ref().unwrap_or(&IDENTITY_3X3));
        let cc2 = mat3_to_f64(
            self.camera_calibration_2
                .as_ref()
                .or(self.camera_calibration_1.as_ref())
                .unwrap_or(&IDENTITY_3X3),
        );

        let t1 = illuminant_cct_kelvin(self.calibration_illuminant1);
        let t2 = self.calibration_illuminant2.and_then(illuminant_cct_kelvin);
        let dual = cm2.is_some() && t1.is_some() && t2.is_some();

        // Start from D50 chromaticity and iterate until white-point (x, y) converges.
        let mut x = 0.3457_f64;
        let mut y = 0.3585_f64;
        let mut cct = 5003.0_f64;
        let mut w2 = 0.0_f64;
        let max_iters = if dual { 16 } else { 1 };
        for _ in 0..max_iters {
            w2 = if let (true, Some(k1), Some(k2)) = (dual, t1, t2) {
                cct_interpolation_weight(cct, k1, k2)
            } else {
                0.0
            };
            let cm = match &cm2 {
                Some(m2) if w2 > 0.0 => lerp_mat3(&cm1, m2, w2),
                _ => cm1,
            };
            let cc = if w2 > 0.0 {
                lerp_mat3(&cc1, &cc2, w2)
            } else {
                cc1
            };
            let xyz_to_cam = mul_mat_mat(&cc, &cm);
            let cam_to_xyz = invert_3x3_f64(&xyz_to_cam)?;
            let xyz = mul_mat_vec(&cam_to_xyz, neutral);
            let sum = xyz[0] + xyz[1] + xyz[2];
            if !sum.is_finite() || sum <= 1.0e-12 {
                break;
            }
            let nx = xyz[0] / sum;
            let ny = xyz[1] / sum;
            cct = xy_to_cct_kelvin(nx, ny);
            let delta = (nx - x).abs() + (ny - y).abs();
            x = nx;
            y = ny;
            if delta < 1.0e-7 {
                break;
            }
        }
        if let (true, Some(k1), Some(k2)) = (dual, t1, t2) {
            w2 = cct_interpolation_weight(cct, k1, k2);
        }

        let cm = match &cm2 {
            Some(m2) if w2 > 0.0 => lerp_mat3(&cm1, m2, w2),
            _ => cm1,
        };
        let cc = if w2 > 0.0 {
            lerp_mat3(&cc1, &cc2, w2)
        } else {
            cc1
        };
        let diag_neutral = [
            [neutral[0], 0.0, 0.0],
            [0.0, neutral[1], 0.0],
            [0.0, 0.0, neutral[2]],
        ];

        let fm_opt = match (&self.forward_matrix_1, &self.forward_matrix_2) {
            (Some(f1), Some(f2)) if w2 > 0.0 => {
                Some(lerp_mat3(&mat3_to_f64(f1), &mat3_to_f64(f2), w2))
            }
            (Some(f1), _) => Some(mat3_to_f64(f1)),
            (None, Some(f2)) => Some(mat3_to_f64(f2)),
            (None, None) => None,
        };

        let cam_wb_to_xyz_d50 = if let Some(fm) = fm_opt {
            let inv_cc = invert_3x3_f64(&cc)?;
            let ref_neutral = mul_mat_vec(&inv_cc, neutral);
            for (i, &rn) in ref_neutral.iter().enumerate() {
                if !rn.is_finite() || rn.abs() < 1.0e-9 {
                    return Err(ImgError::malformed(
                        format!("degenerate DCP reference neutral[{i}]"),
                        None,
                    ));
                }
            }
            let d = [
                [1.0 / ref_neutral[0], 0.0, 0.0],
                [0.0, 1.0 / ref_neutral[1], 0.0],
                [0.0, 0.0, 1.0 / ref_neutral[2]],
            ];
            let cam_to_d50 = mul_mat_mat(&fm, &mul_mat_mat(&d, &inv_cc));
            mul_mat_mat(&cam_to_d50, &diag_neutral)
        } else {
            let xyz_to_cam = mul_mat_mat(&cc, &cm);
            let cam_to_xyz = invert_3x3_f64(&xyz_to_cam)?;
            let xyz_n = mul_mat_vec(&cam_to_xyz, neutral);
            let cat = bradford_cat(xyz_n, D50_XYZ)?;
            mul_mat_mat(&cat, &mul_mat_mat(&cam_to_xyz, &diag_neutral))
        };

        let cat_d50_to_d65 = bradford_cat(D50_XYZ, D65_XYZ)?;
        let xyz_d65_to_srgb = invert_3x3_f64(&derive_srgb_to_xyz_d65()?)?;
        let xyz_d50_to_srgb = mul_mat_mat(&xyz_d65_to_srgb, &cat_d50_to_d65);
        let cam_wb_to_srgb = mat3_to_f32(&mul_mat_mat(&xyz_d50_to_srgb, &cam_wb_to_xyz_d50))?;

        // ROMM / ProPhoto RGB (ISO 22028-2) primaries anchored to D50.
        let prophoto_to_xyz_d50 = derive_rgb_to_xyz(
            (0.7347, 0.2653),
            (0.1596, 0.8404),
            (0.0366, 0.0001),
            D50_XYZ,
        )?;
        let xyz_d50_to_prophoto = invert_3x3_f64(&prophoto_to_xyz_d50)?;
        let cam_wb_to_prophoto =
            mat3_to_f32(&mul_mat_mat(&xyz_d50_to_prophoto, &cam_wb_to_xyz_d50))?;
        let prophoto_to_srgb = mat3_to_f32(&mul_mat_mat(&xyz_d50_to_srgb, &prophoto_to_xyz_d50))?;

        let (h1, h2) = match (&self.hue_sat_map_1, &self.hue_sat_map_2) {
            (Some(a), Some(b)) if a.is_identity() && b.is_identity() => (None, None),
            (Some(a), None) if a.is_identity() => (None, None),
            (None, Some(b)) if b.is_identity() => (None, None),
            (a, b) => (a.as_ref(), b.as_ref()),
        };
        let look = self.look_table.as_ref().filter(|l| !l.is_identity());
        let tone_curve_lut = if apply_tone_curve {
            self.tone_curve
                .as_ref()
                .filter(|tc| !tc.is_identity())
                .map(ProfileToneCurve::build_lut)
                .transpose()?
        } else {
            None
        };

        Ok(ResolvedDcpTransform {
            estimated_cct_kelvin: cct,
            illuminant2_weight: w2,
            cam_wb_to_srgb,
            cam_wb_to_prophoto,
            prophoto_to_srgb,
            exposure_gain: 2.0f32.powf(self.baseline_exposure),
            hue_sat_map_1: h1,
            hue_sat_map_2: h2,
            look_table: look,
            tone_curve_lut,
        })
    }
}

/// Read and validate an optional DNG/DCP `ProfileToneCurve` (`50940`) from `primary`
/// (falling back to `secondary`), enforcing count/type bounds before allocating.
pub(crate) fn read_optional_tone_curve<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    primary: &ParsedIfd,
    secondary: &ParsedIfd,
) -> ImgResult<Option<ProfileToneCurve>> {
    let Some(entry) = primary
        .raw_tags
        .get(&TAG_PROFILE_TONE_CURVE)
        .or_else(|| secondary.raw_tags.get(&TAG_PROFILE_TONE_CURVE))
    else {
        return Ok(None);
    };
    if !matches!(entry.field_type, 11 | 12) {
        return Err(ImgError::malformed(
            format!(
                "DNG ProfileToneCurve (50940) must be FLOAT/DOUBLE, got field type {}",
                entry.field_type
            ),
            None,
        ));
    }
    if !entry.count.is_multiple_of(2) {
        return Err(ImgError::malformed(
            format!(
                "DNG ProfileToneCurve (50940) length must be even, got {}",
                entry.count
            ),
            None,
        ));
    }
    let n_pts = entry.count / 2;
    if !(2..=(MAX_TONE_CURVE_POINTS as u64)).contains(&n_pts) {
        return Err(ImgError::malformed_bounds(
            "DNG ProfileToneCurve (50940) point count out of range 2..=8192",
            None,
            MAX_TONE_CURVE_POINTS as u64,
            n_pts,
        ));
    }
    let vals = ctx.read_tag_f32_vec(entry)?;
    ProfileToneCurve::from_flat(&vals).map(Some)
}

/// Already-parsed base DNG tags passed into [`read_dcp_from_ifds`] so callers do
/// not double-read them against a [`libimg_io::MeteredSource`].
#[derive(Default)]
pub(crate) struct DcpSeed<'a> {
    pub(crate) color_matrix_1: Option<[[f32; 3]; 3]>,
    pub(crate) calibration_illuminant1: Option<u16>,
    pub(crate) unique_camera_model: Option<&'a str>,
    pub(crate) tone_curve: Option<&'a ProfileToneCurve>,
}

/// Extract an optional [`DngCameraProfile`] from DNG/DCP TIFF IFDs.
///
/// When `always_if_cm1` is `false` (used when reading DNG containers), returns
/// `Ok(None)` unless at least one extended DCP tag beyond `ColorMatrix1` /
/// `CalibrationIlluminant1` is present, avoiding allocations on minimal DNGs.
pub(crate) fn read_dcp_from_ifds<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    primary: &ParsedIfd,
    secondary: &ParsedIfd,
    always_if_cm1: bool,
    seed: DcpSeed<'_>,
) -> ImgResult<Option<DngCameraProfile>> {
    let has_tag = |t: u16| primary.raw_tags.contains_key(&t) || secondary.raw_tags.contains_key(&t);
    let has_extended = [
        TAG_COLOR_MATRIX_2,
        TAG_CAMERA_CALIBRATION_1,
        TAG_CAMERA_CALIBRATION_2,
        TAG_FORWARD_MATRIX_1,
        TAG_FORWARD_MATRIX_2,
        TAG_BASELINE_EXPOSURE,
        TAG_PROFILE_HUE_SAT_MAP_DIMS,
        TAG_PROFILE_TONE_CURVE,
        TAG_PROFILE_LOOK_TABLE_DIMS,
    ]
    .into_iter()
    .any(has_tag);
    if !always_if_cm1 && !has_extended {
        return Ok(None);
    }

    let color_matrix_1 = match seed.color_matrix_1 {
        Some(m) => m,
        None => match ctx.read_optional_matrix_3x3(primary, secondary, TAG_COLOR_MATRIX_1)? {
            Some(m) => m,
            None => return Ok(None),
        },
    };
    let color_matrix_2 = ctx.read_optional_matrix_3x3(primary, secondary, TAG_COLOR_MATRIX_2)?;
    let camera_calibration_1 =
        ctx.read_optional_matrix_3x3(primary, secondary, TAG_CAMERA_CALIBRATION_1)?;
    let camera_calibration_2 =
        ctx.read_optional_matrix_3x3(primary, secondary, TAG_CAMERA_CALIBRATION_2)?;
    let forward_matrix_1 =
        ctx.read_optional_matrix_3x3(primary, secondary, TAG_FORWARD_MATRIX_1)?;
    let forward_matrix_2 =
        ctx.read_optional_matrix_3x3(primary, secondary, TAG_FORWARD_MATRIX_2)?;

    let optional_u64_either = |tag: u16| -> ImgResult<Option<u64>> {
        match ctx.optional_tag_u64(primary, tag)? {
            Some(v) => Ok(Some(v)),
            None => ctx.optional_tag_u64(secondary, tag),
        }
    };
    let calibration_illuminant1 = match seed.calibration_illuminant1 {
        Some(v) => v,
        None => optional_u64_either(TAG_CALIBRATION_ILLUMINANT_1)?
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(default_illuminant1()),
    };
    let calibration_illuminant2 =
        optional_u64_either(TAG_CALIBRATION_ILLUMINANT_2)?.and_then(|v| u16::try_from(v).ok());

    let baseline_exposure = match primary
        .raw_tags
        .get(&TAG_BASELINE_EXPOSURE)
        .or_else(|| secondary.raw_tags.get(&TAG_BASELINE_EXPOSURE))
    {
        Some(entry) => {
            let vals = ctx.read_tag_f32_vec(entry)?;
            let ev = *vals.first().ok_or_else(|| {
                ImgError::malformed("DNG BaselineExposure tag (50730) is empty", None)
            })?;
            validate_exposure(ev)?;
            ev
        }
        None => 0.0,
    };

    let hsm_ifd = if primary.raw_tags.contains_key(&TAG_PROFILE_HUE_SAT_MAP_DIMS) {
        Some(primary)
    } else if secondary
        .raw_tags
        .contains_key(&TAG_PROFILE_HUE_SAT_MAP_DIMS)
    {
        Some(secondary)
    } else {
        None
    };
    let (hue_sat_map_1, hue_sat_map_2) = if let Some(ifd) = hsm_ifd {
        let hsm_enc = match ctx.optional_tag_u64(ifd, TAG_PROFILE_HUE_SAT_MAP_ENCODING)? {
            Some(code) => HsvLutEncoding::from_dng_code(code)?,
            None => HsvLutEncoding::Linear,
        };
        let dims = read_lut_dims(ctx, &ifd.raw_tags[&TAG_PROFILE_HUE_SAT_MAP_DIMS])?;
        let m1 = read_optional_hsv_lut(ctx, ifd, TAG_PROFILE_HUE_SAT_MAP_DATA_1, dims, hsm_enc)?;
        let m2 = read_optional_hsv_lut(ctx, ifd, TAG_PROFILE_HUE_SAT_MAP_DATA_2, dims, hsm_enc)?;
        (m1, m2)
    } else {
        (None, None)
    };

    let look_ifd = if primary.raw_tags.contains_key(&TAG_PROFILE_LOOK_TABLE_DIMS) {
        Some(primary)
    } else if secondary
        .raw_tags
        .contains_key(&TAG_PROFILE_LOOK_TABLE_DIMS)
    {
        Some(secondary)
    } else {
        None
    };
    let look_table = if let Some(ifd) = look_ifd {
        let look_enc = match ctx.optional_tag_u64(ifd, TAG_PROFILE_LOOK_TABLE_ENCODING)? {
            Some(code) => HsvLutEncoding::from_dng_code(code)?,
            None => HsvLutEncoding::Linear,
        };
        let dims = read_lut_dims(ctx, &ifd.raw_tags[&TAG_PROFILE_LOOK_TABLE_DIMS])?;
        read_optional_hsv_lut(ctx, ifd, TAG_PROFILE_LOOK_TABLE_DATA, dims, look_enc)?
    } else {
        None
    };

    let name = read_optional_profile_string(ctx, primary, TAG_PROFILE_NAME)?;
    let unique_camera_model = match seed.unique_camera_model {
        Some(s) => Some(s.to_owned()),
        None => ctx.read_optional_ascii(primary, TAG_UNIQUE_CAMERA_MODEL)?,
    };

    let tone_curve = match seed.tone_curve {
        Some(tc) => Some(tc.clone()),
        None => read_optional_tone_curve(ctx, primary, secondary)?,
    };

    Ok(Some(DngCameraProfile {
        name,
        unique_camera_model,
        calibration_illuminant1,
        calibration_illuminant2,
        color_matrix_1,
        color_matrix_2,
        camera_calibration_1,
        camera_calibration_2,
        forward_matrix_1,
        forward_matrix_2,
        baseline_exposure,
        hue_sat_map_1,
        hue_sat_map_2,
        look_table,
        tone_curve,
    }))
}

fn read_optional_profile_string<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    tag: u16,
) -> ImgResult<Option<String>> {
    let Some(entry) = ifd.raw_tags.get(&tag) else {
        return Ok(None);
    };
    // DNG ProfileName allows ASCII (2) or UTF-8 BYTE (1).
    if entry.field_type != 1 && entry.field_type != 2 {
        return Err(ImgError::malformed(
            format!(
                "unexpected ProfileName TIFF field type {}",
                entry.field_type
            ),
            None,
        ));
    }
    let raw = ctx.read_tag_bytes(entry)?;
    let trimmed = raw.split(|&b| b == 0).next().unwrap_or(&[]);
    let s = std::str::from_utf8(trimmed)
        .map_err(|_| ImgError::malformed("DCP ProfileName is not valid UTF-8", None))?;
    Ok(Some(s.to_owned()))
}

fn read_lut_dims<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    entry: &crate::dng::RawTagEntry,
) -> ImgResult<(u32, u32, u32)> {
    let vals = ctx.read_tag_u64_vec(entry)?;
    if vals.len() != 3 {
        return Err(ImgError::malformed_bounds(
            "DNG HSV LUT dims tag must contain exactly 3 entries",
            None,
            3,
            vals.len() as u64,
        ));
    }
    let h = u32::try_from(vals[0])
        .map_err(|_| ImgError::malformed("HSV LUT hue_divs exceeds u32", None))?;
    let s = u32::try_from(vals[1])
        .map_err(|_| ImgError::malformed("HSV LUT sat_divs exceeds u32", None))?;
    let v = u32::try_from(vals[2])
        .map_err(|_| ImgError::malformed("HSV LUT val_divs exceeds u32", None))?;
    let entries = checked_hsv_lut_entries(h, s, v)?;
    ctx.budget.check_alloc_bytes(entries * 12)?;
    Ok((h, s, v))
}

fn read_optional_hsv_lut<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    tag: u16,
    dims: (u32, u32, u32),
    encoding: HsvLutEncoding,
) -> ImgResult<Option<HsvLut>> {
    let Some(entry) = ifd.raw_tags.get(&tag) else {
        return Ok(None);
    };
    let entries = checked_hsv_lut_entries(dims.0, dims.1, dims.2)?;
    let expected_floats = entries * 3;
    if entry.count != expected_floats {
        return Err(ImgError::malformed_bounds(
            format!("DNG HSV LUT tag {tag} float count mismatch"),
            None,
            expected_floats,
            entry.count,
        ));
    }
    let floats = ctx.read_tag_f32_vec(entry)?;
    let mut data = try_alloc_vec_cap::<[f32; 3]>(entries as usize, ctx.budget)?;
    for chunk in floats.as_chunks::<3>().0 {
        data.push(*chunk);
    }
    let lut = HsvLut {
        hue_divs: dims.0,
        sat_divs: dims.1,
        val_divs: dims.2,
        encoding,
        data,
    };
    lut.validate()?;
    Ok(Some(lut))
}

/// Map an EXIF/DNG `LightSource` / `CalibrationIlluminant` code to its nominal CCT in Kelvin.
pub const fn illuminant_cct_kelvin(code: u16) -> Option<f64> {
    match code {
        1 => Some(5500.0),  // Daylight
        2 => Some(4200.0),  // Fluorescent
        3 => Some(2856.0),  // Tungsten (incandescent)
        4 => Some(5500.0),  // Flash
        9 => Some(5500.0),  // Fine weather
        10 => Some(6500.0), // Cloudy weather
        11 => Some(7500.0), // Shade
        12 => Some(6430.0), // Daylight fluorescent (D 5700–7100K)
        13 => Some(5000.0), // Day white fluorescent (N 4600–5400K)
        14 => Some(4230.0), // Cool white fluorescent (W 3900–4500K)
        15 => Some(3450.0), // White fluorescent (WW 3200–3700K)
        16 => Some(2940.0), // Warm white fluorescent (L 2600–3250K)
        17 => Some(2856.0), // Standard light A
        18 => Some(4874.0), // Standard light B
        19 => Some(6774.0), // Standard light C
        20 => Some(5500.0), // D55
        21 => Some(6504.0), // D65
        22 => Some(7500.0), // D75
        23 => Some(5003.0), // D50
        24 => Some(3200.0), // ISO studio tungsten
        _ => None,
    }
}

/// Compute the DNG inverse-CCT (mired) interpolation weight in `[0.0, 1.0]` for
/// illuminant 2 given scene CCT `cct` and calibration temperatures `t1`, `t2`.
#[inline]
pub fn cct_interpolation_weight(cct: f64, t1: f64, t2: f64) -> f64 {
    if !cct.is_finite()
        || !t1.is_finite()
        || !t2.is_finite()
        || cct <= 0.0
        || t1 <= 0.0
        || t2 <= 0.0
    {
        return 0.0;
    }
    let m = 1.0 / cct;
    let m1 = 1.0 / t1;
    let m2 = 1.0 / t2;
    let denom = m2 - m1;
    if denom.abs() < 1.0e-12 {
        0.0
    } else {
        ((m - m1) / denom).clamp(0.0, 1.0)
    }
}

/// Estimate correlated color temperature (Kelvin) from CIE 1931 `(x, y)` using
/// McCamy's cubic formula, clamped safely to `[1500.0, 50000.0]`.
#[inline]
pub fn xy_to_cct_kelvin(x: f64, y: f64) -> f64 {
    if !x.is_finite() || !y.is_finite() {
        return 5003.0;
    }
    let denom = 0.1858 - y;
    if denom.abs() < 1.0e-4 {
        return if x < 0.3320 { 50_000.0 } else { 1500.0 };
    }
    let n = (x - 0.3320) / denom;
    let cct = ((449.0 * n + 3525.0) * n + 6823.3) * n + 5520.33;
    if cct.is_finite() {
        cct.clamp(1500.0, 50_000.0)
    } else {
        5003.0
    }
}

/// Per-channel radial transverse chromatic aberration (TCA) model relative to green.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TcaModel {
    /// Linear radial magnification relative to green (`1.0` = none).
    #[serde(default = "default_one")]
    pub scale: f64,
    /// Additional radial polynomial terms `[k1, k2, k3]` in `scale * (1 + k1*r^2 + k2*r^4 + k3*r^6)`.
    #[serde(default)]
    pub radial: [f64; 3],
}

const fn default_one() -> f64 {
    1.0
}

const fn default_center() -> [f64; 2] {
    [0.5, 0.5]
}

const fn default_focal_scale() -> [f64; 2] {
    [1.0, 1.0]
}

impl Default for TcaModel {
    fn default() -> Self {
        Self {
            scale: 1.0,
            radial: [0.0; 3],
        }
    }
}

impl TcaModel {
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.scale == 1.0 && self.radial[0] == 0.0 && self.radial[1] == 0.0 && self.radial[2] == 0.0
    }

    fn validate(&self, label: &str) -> ImgResult<()> {
        if !self.scale.is_finite()
            || self.scale <= 0.0
            || self.radial.iter().any(|v| !v.is_finite())
        {
            return Err(ImgError::malformed(
                format!("LCP {label} requires finite scale > 0 and finite radial coefficients"),
                None,
            ));
        }
        Ok(())
    }
}

/// Pure-image Lens Correction Profile (`LCP`) for geometric distortion, radial
/// vignette falloff compensation, and red/blue transverse chromatic aberration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LensCorrectionProfile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_length_mm: Option<f32>,
    /// Normalized optical center `[cx, cy]` in `[0.0, 1.0]`.
    #[serde(default = "default_center")]
    pub image_center: [f64; 2],
    /// Normalized focal scale `[fx, fy]` (`> 0.0`, relative to half-diagonal).
    #[serde(default = "default_focal_scale")]
    pub focal_scale: [f64; 2],
    /// Brown-Conrady radial distortion `[k1, k2, k3]` mapping undistorted -> distorted.
    #[serde(default)]
    pub radial_distortion: [f64; 3],
    /// Brown-Conrady tangential distortion `[p1, p2]`.
    #[serde(default)]
    pub tangential_distortion: [f64; 2],
    /// Radial vignette falloff polynomial `[v1, v2, v3]`: observed attenuation is
    /// `f(r) = 1 + v1*r^2 + v2*r^4 + v3*r^6` (negative `v1` models corner darkening);
    /// correction divides by `f(r).clamp(0.05, 20.0)`.
    #[serde(default)]
    pub vignette: [f64; 3],
    /// Red-channel TCA relative to green.
    #[serde(default)]
    pub tca_red: TcaModel,
    /// Blue-channel TCA relative to green.
    #[serde(default)]
    pub tca_blue: TcaModel,
}

impl Default for LensCorrectionProfile {
    fn default() -> Self {
        Self {
            name: None,
            focal_length_mm: None,
            image_center: default_center(),
            focal_scale: default_focal_scale(),
            radial_distortion: [0.0; 3],
            tangential_distortion: [0.0; 2],
            vignette: [0.0; 3],
            tca_red: TcaModel::default(),
            tca_blue: TcaModel::default(),
        }
    }
}

impl LensCorrectionProfile {
    /// Validate all numeric parameters and bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some(fl) = self.focal_length_mm
            && (!fl.is_finite() || fl <= 0.0)
        {
            return Err(ImgError::malformed(
                "LCP focal_length_mm must be finite and > 0",
                None,
            ));
        }
        let [cx, cy] = self.image_center;
        if !cx.is_finite()
            || !cy.is_finite()
            || !(0.0..=1.0).contains(&cx)
            || !(0.0..=1.0).contains(&cy)
        {
            return Err(ImgError::malformed(
                "LCP image_center must be finite and in [0.0, 1.0]",
                None,
            ));
        }
        let [fx, fy] = self.focal_scale;
        if !fx.is_finite() || !fy.is_finite() || fx <= 0.0 || fy <= 0.0 {
            return Err(ImgError::malformed(
                "LCP focal_scale must be finite and strictly positive",
                None,
            ));
        }
        if self
            .radial_distortion
            .iter()
            .chain(&self.tangential_distortion)
            .chain(&self.vignette)
            .any(|v| !v.is_finite())
        {
            return Err(ImgError::malformed(
                "LCP distortion/vignette coefficients must be finite",
                None,
            ));
        }
        self.tca_red.validate("tca_red")?;
        self.tca_blue.validate("tca_blue")?;
        Ok(())
    }

    /// Return `true` when any geometric distortion or TCA term is non-identity.
    #[inline]
    pub fn has_geometric_warp(&self) -> bool {
        self.radial_distortion != [0.0; 3]
            || self.tangential_distortion != [0.0; 2]
            || !self.tca_red.is_identity()
            || !self.tca_blue.is_identity()
    }

    /// Return `true` when this profile performs no distortion, TCA, or vignette change.
    #[inline]
    pub fn is_identity(&self) -> bool {
        !self.has_geometric_warp() && self.vignette == [0.0; 3]
    }

    /// Parse and validate a [`LensCorrectionProfile`] from TOML text.
    pub fn from_toml_str(toml_src: &str) -> ImgResult<Self> {
        let profile: Self = toml::from_str(toml_src)
            .map_err(|e| ImgError::malformed(format!("invalid LCP TOML: {e}"), None))?;
        profile.validate()?;
        Ok(profile)
    }

    /// Serialize this [`LensCorrectionProfile`] to TOML after validation.
    pub fn to_toml_string(&self) -> ImgResult<String> {
        self.validate()?;
        toml::to_string_pretty(self)
            .map_err(|e| ImgError::malformed(format!("failed to serialize LCP TOML: {e}"), None))
    }

    /// Serialize this profile to the compact versioned `LLCP` v1 binary format (little-endian).
    pub fn to_bytes(&self) -> ImgResult<Vec<u8>> {
        self.validate()?;
        let name_bytes = self.name.as_deref().map_or(&[][..], str::as_bytes);
        if name_bytes.len() > MAX_LCP_NAME_BYTES {
            return Err(ImgError::malformed_bounds(
                "LCP name exceeds maximum binary length",
                None,
                MAX_LCP_NAME_BYTES as u64,
                name_bytes.len() as u64,
            ));
        }
        let mut out = Vec::with_capacity(8 + 2 + name_bytes.len() + 1 + 4 + 20 * 8);
        out.extend_from_slice(LCP_BIN_MAGIC);
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(name_bytes);
        match self.focal_length_mm {
            Some(fl) => {
                out.push(1);
                out.extend_from_slice(&fl.to_le_bytes());
            }
            None => {
                out.push(0);
                out.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
        for v in self
            .image_center
            .iter()
            .chain(&self.focal_scale)
            .chain(&self.radial_distortion)
            .chain(&self.tangential_distortion)
            .chain(&self.vignette)
            .chain(std::iter::once(&self.tca_red.scale))
            .chain(&self.tca_red.radial)
            .chain(std::iter::once(&self.tca_blue.scale))
            .chain(&self.tca_blue.radial)
        {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out)
    }

    /// Parse and validate a [`LensCorrectionProfile`] from `LLCP` v1 binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> ImgResult<Self> {
        let mut cur = SafeCursor::new(bytes);
        let magic = cur.read_array::<8>()?;
        if &magic != LCP_BIN_MAGIC {
            return Err(ImgError::unsupported(
                "unsupported LCP binary header magic or version",
                Some(0),
            ));
        }
        let name_len = cur.read_u16_le()? as usize;
        if name_len > MAX_LCP_NAME_BYTES {
            return Err(ImgError::malformed_bounds(
                "LCP binary name exceeds maximum length",
                Some(8),
                MAX_LCP_NAME_BYTES as u64,
                name_len as u64,
            ));
        }
        let name_raw = cur.read_bytes(name_len)?;
        let name = if name_len == 0 {
            None
        } else {
            Some(
                std::str::from_utf8(name_raw)
                    .map_err(|_| {
                        ImgError::malformed("LCP binary name is not valid UTF-8", Some(10))
                    })?
                    .to_owned(),
            )
        };
        let has_fl = cur.read_u8()?;
        let fl_val = cur.read_f32_le()?;
        let focal_length_mm = match has_fl {
            0 => None,
            1 => Some(fl_val),
            _ => return Err(ImgError::malformed("invalid LCP focal_length flag", None)),
        };
        let profile = Self {
            name,
            focal_length_mm,
            image_center: [cur.read_f64_le()?, cur.read_f64_le()?],
            focal_scale: [cur.read_f64_le()?, cur.read_f64_le()?],
            radial_distortion: [cur.read_f64_le()?, cur.read_f64_le()?, cur.read_f64_le()?],
            tangential_distortion: [cur.read_f64_le()?, cur.read_f64_le()?],
            vignette: [cur.read_f64_le()?, cur.read_f64_le()?, cur.read_f64_le()?],
            tca_red: TcaModel {
                scale: cur.read_f64_le()?,
                radial: [cur.read_f64_le()?, cur.read_f64_le()?, cur.read_f64_le()?],
            },
            tca_blue: TcaModel {
                scale: cur.read_f64_le()?,
                radial: [cur.read_f64_le()?, cur.read_f64_le()?, cur.read_f64_le()?],
            },
        };
        if !cur.is_empty() {
            return Err(ImgError::malformed(
                "LCP binary payload contains trailing bytes",
                Some(cur.pos() as u64),
            ));
        }
        profile.validate()?;
        Ok(profile)
    }

    /// Apply distortion, R/B TCA, and radial vignette correction in place to a
    /// linear `width × height` RGBA `f32` image, preserving alpha.
    pub fn apply_rgba_f32(
        &self,
        width: u32,
        height: u32,
        pixels: &mut [[f32; 4]],
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        budget.validate()?;
        self.validate()?;
        let px_u64 = budget.check_dimensions(width, height)?;
        if pixels.len() as u64 != px_u64 {
            return Err(ImgError::malformed_bounds(
                "LCP RGBA f32 pixel count mismatch",
                None,
                px_u64,
                pixels.len() as u64,
            ));
        }
        if self.is_identity() {
            return Ok(());
        }

        let w = width as usize;
        let h = height as usize;
        let wf = f64::from(width);
        let hf = f64::from(height);
        let x0 = self.image_center[0] * wf;
        let y0 = self.image_center[1] * hf;
        let mx = x0.max(wf - x0);
        let my = y0.max(hf - y0);
        let half_diag = (mx * mx + my * my).sqrt().max(1.0e-12);
        let sx_norm = half_diag * self.focal_scale[0];
        let sy_norm = half_diag * self.focal_scale[1];
        let inv_sx = 1.0 / sx_norm;
        let inv_sy = 1.0 / sy_norm;
        let has_vig = self.vignette != [0.0; 3];

        if !self.has_geometric_warp() {
            for y in 0..h {
                let ny = (y as f64 + 0.5 - y0) * inv_sy;
                let ny2 = ny * ny;
                for x in 0..w {
                    let nx = (x as f64 + 0.5 - x0) * inv_sx;
                    let gain = self.vignette_gain(nx * nx + ny2);
                    let px = &mut pixels[y * w + x];
                    px[0] *= gain;
                    px[1] *= gain;
                    px[2] *= gain;
                }
            }
            return Ok(());
        }

        let live = px_u64
            .checked_mul(32)
            .ok_or_else(|| ImgError::overflow("lcp_warp_live_bytes", Some(px_u64), Some(32)))?;
        budget.check_alloc_bytes(live)?;
        let mut src = try_alloc_vec_filled(pixels.len(), [0.0f32; 4], budget)?;
        src.copy_from_slice(pixels);

        let [k1, k2, k3] = self.radial_distortion;
        let [p1, p2] = self.tangential_distortion;
        for y in 0..h {
            let ny = (y as f64 + 0.5 - y0) * inv_sy;
            let ny2 = ny * ny;
            for x in 0..w {
                let nx = (x as f64 + 0.5 - x0) * inv_sx;
                let nx2 = nx * nx;
                let r2 = nx2 + ny2;
                let rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
                let two_xy = 2.0 * nx * ny;
                let dx = nx * rad + p1 * two_xy + p2 * (r2 + 2.0 * nx2);
                let dy = ny * rad + p1 * (r2 + 2.0 * ny2) + p2 * two_xy;

                let (rx, ry) = apply_tca(dx, dy, self.tca_red);
                let (bx, by) = apply_tca(dx, dy, self.tca_blue);

                let r = sample_rgba_ch(
                    &src,
                    w,
                    h,
                    0,
                    x0 + rx * sx_norm - 0.5,
                    y0 + ry * sy_norm - 0.5,
                );
                let g = sample_rgba_ch(
                    &src,
                    w,
                    h,
                    1,
                    x0 + dx * sx_norm - 0.5,
                    y0 + dy * sy_norm - 0.5,
                );
                let b = sample_rgba_ch(
                    &src,
                    w,
                    h,
                    2,
                    x0 + bx * sx_norm - 0.5,
                    y0 + by * sy_norm - 0.5,
                );
                let gain = if has_vig {
                    self.vignette_gain(dx * dx + dy * dy)
                } else {
                    1.0
                };
                let a = src[y * w + x][3];
                pixels[y * w + x] = [r * gain, g * gain, b * gain, a];
            }
        }
        Ok(())
    }

    #[inline]
    fn vignette_gain(&self, r2: f64) -> f32 {
        let [v1, v2, v3] = self.vignette;
        let atten = 1.0 + r2 * (v1 + r2 * (v2 + r2 * v3));
        let clamped = if atten.is_finite() {
            atten.clamp(0.05, 20.0)
        } else {
            1.0
        };
        (1.0 / clamped) as f32
    }
}

#[inline]
fn apply_tca(dx: f64, dy: f64, tca: TcaModel) -> (f64, f64) {
    if tca.is_identity() {
        return (dx, dy);
    }
    let r2 = dx * dx + dy * dy;
    let [k1, k2, k3] = tca.radial;
    let f = tca.scale * (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3)));
    (dx * f, dy * f)
}

#[inline]
fn sample_rgba_ch(src: &[[f32; 4]], w: usize, h: usize, ch: usize, sx: f64, sy: f64) -> f32 {
    let x = clamp_coord(sx, (w - 1) as f64);
    let y = clamp_coord(sy, (h - 1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let v00 = src[y0 * w + x0][ch];
    let v10 = src[y0 * w + x1][ch];
    let v01 = src[y1 * w + x0][ch];
    let v11 = src[y1 * w + x1][ch];
    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

fn validate_invertible_3x3(m: &[[f32; 3]; 3], label: &str) -> ImgResult<()> {
    validate_color_matrix_3x3(m)?;
    let det = det_3x3(m);
    if !det.is_finite() || det.abs() < 1.0e-9 {
        return Err(ImgError::malformed(
            format!("DCP {label} is singular (determinant near zero)"),
            None,
        ));
    }
    Ok(())
}

fn encode_srational_le(v: f32) -> ImgResult<Vec<u8>> {
    const DEN: i32 = 10_000;
    let scaled = (f64::from(v) * f64::from(DEN)).round();
    if !scaled.is_finite() || scaled < f64::from(i32::MIN) || scaled > f64::from(i32::MAX) {
        return Err(ImgError::malformed(
            "DCP value out of SRATIONAL encoding range",
            None,
        ));
    }
    let mut out = Vec::with_capacity(8);
    out.extend_from_slice(&(scaled as i32).to_le_bytes());
    out.extend_from_slice(&DEN.to_le_bytes());
    Ok(out)
}

fn checked_dcp_ascii_count(len: usize, ctx: &'static str) -> ImgResult<u32> {
    if len >= u32::MAX as usize {
        return Err(ImgError::overflow(ctx, Some(len as u64), Some(1)));
    }
    Ok((len as u32) + 1)
}

fn encode_dcp_ascii(s: &str, ctx: &'static str) -> ImgResult<(u32, Vec<u8>)> {
    let count = checked_dcp_ascii_count(s.len(), ctx)?;
    let mut b = Vec::with_capacity(s.len() + 1);
    b.extend_from_slice(s.as_bytes());
    b.push(0);
    Ok((count, b))
}

fn encode_mat3_srational(m: &[[f32; 3]; 3]) -> ImgResult<Vec<u8>> {
    let mut out = Vec::with_capacity(72);
    for row in m {
        for &v in row {
            out.extend_from_slice(&encode_srational_le(v)?);
        }
    }
    Ok(out)
}

fn encode_lut_dims(lut: &HsvLut) -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    out.extend_from_slice(&lut.hue_divs.to_le_bytes());
    out.extend_from_slice(&lut.sat_divs.to_le_bytes());
    out.extend_from_slice(&lut.val_divs.to_le_bytes());
    out
}

fn encode_lut_data(lut: &HsvLut) -> (u32, Vec<u8>) {
    let mut out = Vec::with_capacity(lut.data.len() * 12);
    for e in &lut.data {
        for &v in e {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    ((lut.data.len() * 3) as u32, out)
}

fn mat3_to_f64(m: &[[f32; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [f64::from(m[0][0]), f64::from(m[0][1]), f64::from(m[0][2])],
        [f64::from(m[1][0]), f64::from(m[1][1]), f64::from(m[1][2])],
        [f64::from(m[2][0]), f64::from(m[2][1]), f64::from(m[2][2])],
    ]
}

fn mat3_to_f32(m: &[[f64; 3]; 3]) -> ImgResult<[[f32; 3]; 3]> {
    let out = [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ];
    validate_color_matrix_3x3(&out)?;
    Ok(out)
}

fn lerp_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3], t: f64) -> [[f64; 3]; 3] {
    let inv = 1.0 - t;
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][c] * inv + b[r][c] * t;
        }
    }
    out
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

#[inline]
fn mul_mat3_f32(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let d = max_c - min_c;
    if max_c <= 0.0 || d <= 0.0 {
        return (0.0, 0.0, max_c);
    }
    let s = d / max_c;
    let h_seg = if max_c == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max_c == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (h_seg * 60.0, s, max_c)
}

#[inline]
fn hsv_to_rgb(h_deg: f32, s: f32, v: f32) -> [f32; 3] {
    if s <= 0.0 {
        return [v, v, v];
    }
    let h = h_deg.rem_euclid(360.0) / 60.0;
    let sector = (h.floor() as u32) % 6;
    let f = h - h.floor();
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match sector {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn read_dcp_from_ifds_reads_extended_tags_from_secondary_ifd() {
        let lut = HsvLut {
            hue_divs: 2,
            sat_divs: 2,
            val_divs: 1,
            encoding: HsvLutEncoding::Srgb,
            data: vec![[0.0, 1.0, 0.9]; 4],
        };
        let profile = DngCameraProfile {
            calibration_illuminant1: 17,
            calibration_illuminant2: Some(21),
            color_matrix_1: default_identity_3x3(),
            color_matrix_2: Some([[0.9, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.1]]),
            hue_sat_map_1: Some(lut.clone()),
            look_table: Some(lut.clone()),
            ..DngCameraProfile::default()
        };
        let bytes = profile.to_dcp_bytes().unwrap();
        let budget = ResourceBudget::default();
        let src = SliceSource::new(&bytes);
        let ctx = TiffReaderCtx {
            source: &src,
            header_bytes: 8,
            source_len: Some(bytes.len() as u64),
            big_endian: false,
            is_bigtiff: false,
            budget: &budget,
        };
        let first_ifd = u64::from(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]));
        let mut entries = 0u32;
        let mut meta = 0u64;
        let secondary = ctx.read_ifd(first_ifd, &mut entries, &mut meta).unwrap();
        let empty_primary = ParsedIfd {
            raw_tags: BTreeMap::new(),
            next_ifd: 0,
        };
        let got = read_dcp_from_ifds(
            &ctx,
            &empty_primary,
            &secondary,
            false,
            DcpSeed {
                color_matrix_1: None,
                calibration_illuminant1: None,
                unique_camera_model: None,
                tone_curve: None,
            },
        )
        .unwrap()
        .expect("secondary IFD extended DCP tags must be extracted");
        assert_eq!(got.calibration_illuminant1, 17);
        assert_eq!(got.calibration_illuminant2, Some(21));
        assert_eq!(got.hue_sat_map_1, Some(lut.clone()));
        assert_eq!(got.look_table, Some(lut));

        // Pre-allocation ASCII tag length guard rejects `len >= u32::MAX`.
        assert_eq!(checked_dcp_ascii_count(0, "dcp_test").unwrap(), 1);
        assert_eq!(
            checked_dcp_ascii_count((u32::MAX - 1) as usize, "dcp_test").unwrap(),
            u32::MAX
        );
        assert!(checked_dcp_ascii_count(u32::MAX as usize, "dcp_test").is_err());
    }
}
