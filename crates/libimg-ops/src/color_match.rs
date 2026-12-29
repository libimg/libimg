//! Clean-room, pure-safe, `ResourceBudget`-bounded camera color-profile
//! matching primitives (non-`wasm32`).
//!
//! Covers:
//! - **Colorimetry & CIEDE2000:** CIE 1976 `L*a*b*` conversions, exact
//!   Sharma, Wu & Dalal (2005) [`delta_e_2000_lab`] / [`delta_e_2000_rgb`], and
//!   [`evaluate_color_match`] / [`evaluate_color_match_rgba_f32`] reporting
//!   `mean`/`p95`/`max` `ΔE2000`, JSON-safe `psnr_db`, highlight-clipping
//!   fractions, and [`TonalEnvelopeDelta`].
//! - **Chart reference & extraction:** Built-in 24-patch ColorChecker Classic
//!   (post-Nov 2014, CIE D50 / 2°) [`COLORCHECKER_CLASSIC_24`] and
//!   [`sample_chart_patches`] supporting axis-aligned grids and
//!   projective-homography 4-corner quads with trimmed-mean/median sampling and
//!   per-patch clipping/degeneracy rejection.
//! - **Stage 1 (`T1`) matrix math:** White-point-preserving, ridge-regularized
//!   `3×3` `ForwardMatrix` solver ([`fit_sensor_matrix`]) mapping
//!   white-balanced linear camera RGB to CIE XYZ D50.
//! - **Stage 2 (scene-adaptive edit):** [`measure_headroom_rgba_f32`], paired
//!   [`EditDelta`] fitting (reusing [`crate::look`]), and smooth `C1`
//!   monotonic [`HighlightCompression`] with [`AdaptiveApplyMode`].
//! - **Stage 4 (`T2` global color & tone grade):** Monotonic PAVA
//!   [`ToneCurve1D`] and coarse-to-fine 3D Laplacian / identity-regularized
//!   residual [`CubeLut`] fitting ([`fit_look_from_patches`],
//!   [`fit_look_from_pairs`]) plus [`apply_look_stages_rgba_f32`] and
//!   [`FittedLook::bake_combined_lut`].

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::check_rgba_slice;
use crate::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use crate::icc::{ClutInterpolation, color_math, tetra_weights_3d};
use crate::look::{
    CreativeLutRef, EditDelta, LOOK_QUANTILE_COUNT, LookProfile, QUANTILE_PROBS, TonalEnvelope,
    apply_delta_pixel, extract_look_profile_from_refs, linear_srgb_to_oklab,
    look_profile_from_rgb_samples, sorted_quantile, tonal_from_percentiles, wb_gains,
};
use crate::lut::{CubeLut, LutApplyOptions, LutColorSpace};

/// ICC / DNG standard CIE D50 white point (`Y = 1.0`).
pub const CIE_D50_XYZ: [f64; 3] = color_math::D50_XYZ;
/// IEC 61966-2-1 / CIE D65 white point (`x = 0.3127, y = 0.3290, Y = 1.0`).
pub const CIE_D65_XYZ: [f64; 3] = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];

/// Row count of a standard 24-patch ColorChecker Classic chart.
pub const COLORCHECKER_CLASSIC_ROWS: usize = 4;
/// Column count of a standard 24-patch ColorChecker Classic chart.
pub const COLORCHECKER_CLASSIC_COLS: usize = 6;
/// Maximum chart rows or columns accepted by [`sample_chart_patches`].
pub const MAX_CHART_GRID_DIM: usize = 64;
/// Maximum pixel samples retained per patch during [`sample_chart_patches`].
const MAX_PATCH_SAMPLES: usize = 4_096;

/// Minimum 3D LUT axis size accepted by [`LookFitOptions`].
pub const MIN_FIT_LUT_SIZE: usize = 17;
/// Maximum 3D LUT axis size accepted by [`LookFitOptions`].
pub const MAX_FIT_LUT_SIZE: usize = 65;
/// Default 3D LUT axis size used by [`LookFitOptions`].
pub const DEFAULT_FIT_LUT_SIZE: usize = 33;
/// Minimum knot count for a fitted [`ToneCurve1D`].
pub const MIN_TONE_CURVE_KNOTS: usize = 9;
/// Maximum knot count for a fitted [`ToneCurve1D`].
pub const MAX_TONE_CURVE_KNOTS: usize = 257;
/// Maximum total paired samples retained across all frames during look fitting.
pub const MAX_TOTAL_FIT_SAMPLES: usize = 524_288;

const MAX_HEADROOM_SAMPLES: usize = 65_536;
const MAX_LOOK_PROFILE_SAMPLES: usize = 4_096;
const MAX_LINEAR_SRC: f32 = 64.0;
const DEFAULT_CLIP_THRESHOLD: f32 = 0.995;

const LAB_EPSILON: f64 = 216.0 / 24_389.0;
const LAB_KAPPA: f64 = 24_389.0 / 27.0;
const LAB_DELTA: f64 = 6.0 / 29.0;

// Exact IEC 61966-2-1 sRGB -> XYZ D65 and Bradford-adapted sRGB -> XYZ D50
// derived at compile time from primaries (0.64,0.33), (0.30,0.60), (0.15,0.06),
// D65 (0.3127,0.3290), ICC D50 [0.9642, 1.0, 0.8249], and ICC.1 Annex E Bradford.
const fn const_inv3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let inv_det = 1.0 / (m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02);
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]
}

const fn const_mv3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

const fn const_mm3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    let mut r = 0;
    while r < 3 {
        let mut c = 0;
        while c < 3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            c += 1;
        }
        r += 1;
    }
    out
}

const fn derive_srgb_to_xyz_d65_const() -> [[f64; 3]; 3] {
    let r = [0.64 / 0.33, 1.0, (1.0 - 0.64 - 0.33) / 0.33];
    let g = [0.30 / 0.60, 1.0, (1.0 - 0.30 - 0.60) / 0.60];
    let b = [0.15 / 0.06, 1.0, (1.0 - 0.15 - 0.06) / 0.06];
    let p = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    let s = const_mv3(const_inv3(p), CIE_D65_XYZ);
    [
        [r[0] * s[0], g[0] * s[1], b[0] * s[2]],
        [r[1] * s[0], g[1] * s[1], b[1] * s[2]],
        [r[2] * s[0], g[2] * s[1], b[2] * s[2]],
    ]
}

const fn derive_srgb_to_xyz_d50_const() -> [[f64; 3]; 3] {
    let bfd = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let sc = const_mv3(bfd, CIE_D65_XYZ);
    let dc = const_mv3(bfd, CIE_D50_XYZ);
    let diag = [
        [dc[0] / sc[0], 0.0, 0.0],
        [0.0, dc[1] / sc[1], 0.0],
        [0.0, 0.0, dc[2] / sc[2]],
    ];
    let cat = const_mm3(const_inv3(bfd), const_mm3(diag, bfd));
    const_mm3(cat, SRGB_TO_XYZ_D65)
}

const SRGB_TO_XYZ_D65: [[f64; 3]; 3] = derive_srgb_to_xyz_d65_const();
const SRGB_TO_XYZ_D50: [[f64; 3]; 3] = derive_srgb_to_xyz_d50_const();

const fn lab_f_inv_const(t: f64) -> f64 {
    if t > LAB_DELTA {
        t * t * t
    } else {
        (116.0 * t - 16.0) / LAB_KAPPA
    }
}

const fn lab_to_xyz_d50_const(lab: [f64; 3]) -> [f64; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let yr = if lab[0] > LAB_KAPPA * LAB_EPSILON {
        fy * fy * fy
    } else {
        lab[0] / LAB_KAPPA
    };
    [
        lab_f_inv_const(fx) * CIE_D50_XYZ[0],
        yr * CIE_D50_XYZ[1],
        lab_f_inv_const(fz) * CIE_D50_XYZ[2],
    ]
}

fn try_alloc_cap<T>(count: usize, budget: &ResourceBudget) -> ImgResult<Vec<T>> {
    let bytes = (count as u64)
        .checked_mul(core::mem::size_of::<T>() as u64)
        .ok_or_else(|| ImgError::overflow("color_match_alloc_bytes", Some(count as u64), None))?;
    budget.check_alloc_bytes(bytes)?;
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
    })?;
    Ok(v)
}

fn try_alloc_filled<T: Clone>(count: usize, val: T, budget: &ResourceBudget) -> ImgResult<Vec<T>> {
    let mut v = try_alloc_cap(count, budget)?;
    v.resize(count, val);
    Ok(v)
}

#[inline]
fn sanitize_nonneg_f64(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn sanitize_nonneg_f32(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn rec709_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn safe_hypot(a: f64, b: f64) -> f64 {
    let ax = a.abs();
    let bx = b.abs();
    let hi = ax.max(bx);
    if hi == 0.0 {
        return 0.0;
    }
    let r = ax.min(bx) / hi;
    hi * (1.0 + r * r).sqrt()
}

#[inline]
fn srgb_to_linear_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        0.0
    } else if x <= 0.040_45 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        0.0
    } else if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn encode_rgb(rgb: [f32; 3], cs: LutColorSpace) -> [f32; 3] {
    match cs {
        LutColorSpace::LinearSrgb => rgb,
        LutColorSpace::Srgb => [
            linear_to_srgb_channel(rgb[0]),
            linear_to_srgb_channel(rgb[1]),
            linear_to_srgb_channel(rgb[2]),
        ],
    }
}

#[inline]
fn decode_rgb(rgb: [f32; 3], cs: LutColorSpace) -> [f32; 3] {
    match cs {
        LutColorSpace::LinearSrgb => rgb,
        LutColorSpace::Srgb => [
            srgb_to_linear_channel(rgb[0]),
            srgb_to_linear_channel(rgb[1]),
            srgb_to_linear_channel(rgb[2]),
        ],
    }
}

fn sorted_quantile_f64(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(sorted.len() - 1);
    let t = pos - (i0 as f64);
    sorted[i0] * (1.0 - t) + sorted[i1] * t
}

// ============================================================================
// Colorimetry & CIEDE2000 (Sharma, Wu & Dalal 2005)
// ============================================================================

#[inline]
fn lab_f(t: f64) -> f64 {
    if t > LAB_EPSILON {
        t.cbrt()
    } else {
        (LAB_KAPPA * t + 16.0) / 116.0
    }
}

/// Convert CIE XYZ to CIE 1976 `L*a*b*` relative to `white_xyz`.
///
/// Negative and non-finite XYZ components are clamped to `0.0`; non-positive or
/// non-finite white-point components return `[0.0; 3]`.
#[inline]
pub fn xyz_to_lab(xyz: [f64; 3], white_xyz: [f64; 3]) -> [f64; 3] {
    if white_xyz.iter().any(|&w| !w.is_finite() || w <= 0.0) {
        return [0.0; 3];
    }
    let fx = lab_f(sanitize_nonneg_f64(xyz[0] / white_xyz[0]));
    let fy = lab_f(sanitize_nonneg_f64(xyz[1] / white_xyz[1]));
    let fz = lab_f(sanitize_nonneg_f64(xyz[2] / white_xyz[2]));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Convert CIE 1976 `L*a*b*` to CIE XYZ relative to `white_xyz`.
///
/// Non-finite inputs return `[0.0; 3]`; negative output components clamp to `0.0`.
#[inline]
pub fn lab_to_xyz(lab: [f64; 3], white_xyz: [f64; 3]) -> [f64; 3] {
    if lab.iter().any(|v| !v.is_finite()) || white_xyz.iter().any(|&w| !w.is_finite() || w <= 0.0) {
        return [0.0; 3];
    }
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let yr = if lab[0] > LAB_KAPPA * LAB_EPSILON {
        fy * fy * fy
    } else {
        lab[0] / LAB_KAPPA
    };
    [
        sanitize_nonneg_f64(lab_f_inv_const(fx) * white_xyz[0]),
        sanitize_nonneg_f64(yr * white_xyz[1]),
        sanitize_nonneg_f64(lab_f_inv_const(fz) * white_xyz[2]),
    ]
}

/// Convert linear sRGB (D65) to CIE XYZ (D65) using IEC 61966-2-1 primaries.
#[inline]
pub fn linear_srgb_to_xyz_d65(rgb: [f64; 3]) -> [f64; 3] {
    color_math::mul_mat3_vec(&SRGB_TO_XYZ_D65, rgb)
}

/// Convert linear sRGB (D65) to Bradford-adapted CIE XYZ (ICC D50).
#[inline]
pub fn linear_srgb_to_xyz_d50(rgb: [f64; 3]) -> [f64; 3] {
    color_math::mul_mat3_vec(&SRGB_TO_XYZ_D50, rgb)
}

/// Convert linear sRGB (D65) to CIE 1976 `L*a*b*` (D65).
#[inline]
pub fn linear_srgb_to_lab_d65(rgb: [f32; 3]) -> [f64; 3] {
    let lin = [
        sanitize_nonneg_f64(f64::from(rgb[0])),
        sanitize_nonneg_f64(f64::from(rgb[1])),
        sanitize_nonneg_f64(f64::from(rgb[2])),
    ];
    xyz_to_lab(linear_srgb_to_xyz_d65(lin), CIE_D65_XYZ)
}

/// Convert IEC 61966-2-1 encoded sRGB to CIE 1976 `L*a*b*` (D65).
#[inline]
pub fn srgb_to_lab_d65(rgb: [f32; 3]) -> [f64; 3] {
    let lin = [
        srgb_to_linear_f64(f64::from(rgb[0])),
        srgb_to_linear_f64(f64::from(rgb[1])),
        srgb_to_linear_f64(f64::from(rgb[2])),
    ];
    xyz_to_lab(linear_srgb_to_xyz_d65(lin), CIE_D65_XYZ)
}

#[inline]
fn chroma_pow7_ratio(c: f64) -> f64 {
    if c <= 0.0 {
        return 0.0;
    }
    let r = c / 25.0;
    if r > 1.0e10 {
        return 1.0;
    }
    let r2 = r * r;
    let r4 = r2 * r2;
    let r7 = r4 * r2 * r;
    (r7 / (r7 + 1.0)).sqrt()
}

#[inline]
fn hue_angle_deg(ap: f64, b: f64) -> f64 {
    if ap == 0.0 && b == 0.0 {
        return 0.0;
    }
    let deg = b.atan2(ap).to_degrees();
    if deg < 0.0 { deg + 360.0 } else { deg }
}

/// Compute the exact CIEDE2000 color difference (`ΔE00`, `k_L = k_C = k_H = 1`)
/// between two CIE 1976 `L*a*b*` coordinates following Sharma, Wu & Dalal
/// (2005), *Color Research & Application* 30(1):21–30, Equations (1)–(22).
///
/// Non-finite input components are sanitized to `0.0` and extreme finite
/// outputs clamp to `f64::MAX` so the return value is always finite and `>= 0`.
pub fn delta_e_2000_lab(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
    let (l1, a1, b1) = (fin(lab1[0]), fin(lab1[1]), fin(lab1[2]));
    let (l2, a2, b2) = (fin(lab2[0]), fin(lab2[1]), fin(lab2[2]));

    let c1 = safe_hypot(a1, b1);
    let c2 = safe_hypot(a2, b2);
    let c_bar = 0.5 * c1 + 0.5 * c2;
    let g = 0.5 * (1.0 - chroma_pow7_ratio(c_bar));

    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = safe_hypot(a1p, b1);
    let c2p = safe_hypot(a2p, b2);
    if !c1p.is_finite() || !c2p.is_finite() {
        return f64::MAX;
    }

    let h1p = hue_angle_deg(a1p, b1);
    let h2p = hue_angle_deg(a2p, b2);

    let dl_p = l2 - l1;
    let dc_p = c2p - c1p;
    let zero_chroma = c1p == 0.0 || c2p == 0.0;
    let dh_p = if zero_chroma {
        0.0
    } else {
        let diff = h2p - h1p;
        if diff.abs() <= 180.0 {
            diff
        } else if diff > 180.0 {
            diff - 360.0
        } else {
            diff + 360.0
        }
    };
    let d_big_h_p = 2.0 * (c1p.sqrt() * c2p.sqrt()) * (0.5 * dh_p).to_radians().sin();

    let l_bar_p = 0.5 * l1 + 0.5 * l2;
    let c_bar_p = 0.5 * c1p + 0.5 * c2p;
    let h_sum = h1p + h2p;
    let h_bar_p = if zero_chroma {
        h_sum
    } else if (h1p - h2p).abs() <= 180.0 {
        0.5 * h_sum
    } else if h_sum < 360.0 {
        0.5 * (h_sum + 360.0)
    } else {
        0.5 * (h_sum - 360.0)
    };

    let t = 1.0 - 0.17 * (h_bar_p - 30.0).to_radians().cos()
        + 0.24 * (2.0 * h_bar_p).to_radians().cos()
        + 0.32 * (3.0 * h_bar_p + 6.0).to_radians().cos()
        - 0.20 * (4.0 * h_bar_p - 63.0).to_radians().cos();
    let d_theta_arg = (h_bar_p - 275.0) / 25.0;
    let d_theta = 30.0 * (-(d_theta_arg * d_theta_arg)).exp();
    let r_c = 2.0 * chroma_pow7_ratio(c_bar_p);

    let l50 = (l_bar_p - 50.0).abs();
    let s_l = if l50 > 1.0e150 {
        1.0 + 0.015 * l50
    } else {
        let l50_sq = l50 * l50;
        1.0 + (0.015 * l50_sq) / (20.0 + l50_sq).sqrt()
    };
    let s_c = 1.0 + 0.045 * c_bar_p;
    let s_h = 1.0 + 0.015 * c_bar_p * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;

    let tl = dl_p / s_l;
    let tc = dc_p / s_c;
    let th = d_big_h_p / s_h;
    let sq = tl * tl + tc * tc + th * th + r_t * tc * th;
    if !sq.is_finite() {
        f64::MAX
    } else {
        sq.max(0.0).sqrt()
    }
}

/// Compute CIEDE2000 (D65 `L*a*b*`) between two RGB triplets in `color_space`.
#[inline]
pub fn delta_e_2000_rgb(rgb1: [f32; 3], rgb2: [f32; 3], color_space: LutColorSpace) -> f64 {
    match color_space {
        LutColorSpace::LinearSrgb => {
            delta_e_2000_lab(linear_srgb_to_lab_d65(rgb1), linear_srgb_to_lab_d65(rgb2))
        }
        LutColorSpace::Srgb => delta_e_2000_lab(srgb_to_lab_d65(rgb1), srgb_to_lab_d65(rgb2)),
    }
}

/// Options controlling [`evaluate_color_match`] and [`evaluate_color_match_rgba_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorMatchOptions {
    /// Encoding of the input `predicted` and `target` RGB samples.
    #[serde(default)]
    pub color_space: LutColorSpace,
    /// When `true`, store per-valid-sample `ΔE2000` residuals in the report.
    #[serde(default)]
    pub include_residuals: bool,
    /// Linear sRGB max-channel threshold at or above which a sample is counted
    /// as highlight-clipped (default `0.995`, valid `(0.0, 64.0]`).
    pub clip_threshold: f32,
}

impl Default for ColorMatchOptions {
    fn default() -> Self {
        Self {
            color_space: LutColorSpace::LinearSrgb,
            include_residuals: false,
            clip_threshold: DEFAULT_CLIP_THRESHOLD,
        }
    }
}

impl ColorMatchOptions {
    /// Validate option bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.clip_threshold.is_finite()
            || self.clip_threshold <= 0.0
            || self.clip_threshold > MAX_LINEAR_SRC
        {
            return Err(ImgError::malformed(
                "ColorMatchOptions.clip_threshold must be finite in (0, 64]",
                None,
            ));
        }
        Ok(())
    }
}

/// Comparison between predicted and target `OKLab` [`TonalEnvelope`]s.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TonalEnvelopeDelta {
    /// `predicted.percentiles[i] - target.percentiles[i]`.
    pub percentile_delta: [f32; LOOK_QUANTILE_COUNT],
    /// Unweighted RMS `OKLab` lightness difference across the 9 quantiles.
    pub rms_l_delta: f32,
    /// `predicted.midtone_slope - target.midtone_slope`.
    pub midtone_slope_delta: f32,
    /// `predicted.black_point - target.black_point`.
    pub black_point_delta: f32,
    /// `predicted.highlight_headroom - target.highlight_headroom`.
    pub highlight_headroom_delta: f32,
    /// Predicted `OKLab` tonal envelope.
    pub predicted: TonalEnvelope,
    /// Target `OKLab` tonal envelope.
    pub target: TonalEnvelope,
}

/// Holdout color-accuracy, PSNR, clipping, and tonal-envelope report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorMatchReport {
    /// Number of valid (all-finite) paired samples evaluated.
    pub sample_count: usize,
    /// Number of skipped pairs containing at least one non-finite component.
    pub skipped_non_finite: usize,
    /// Mean CIEDE2000 (D65 `L*a*b*`) across valid pairs.
    pub mean_de2000: f64,
    /// 95th-percentile CIEDE2000 across valid pairs.
    pub p95_de2000: f64,
    /// Maximum CIEDE2000 across valid pairs.
    pub max_de2000: f64,
    /// Peak signal-to-noise ratio (dB, peak `1.0`) measured in `[0, 1]`-clamped
    /// IEC 61966-2-1 sRGB; `None` when MSE is identically `0.0` (JSON-safe).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psnr_db: Option<f64>,
    /// Fraction of valid predicted samples with linear `max(R, G, B) >= clip_threshold`.
    pub predicted_clip_fraction: f64,
    /// Fraction of valid target samples with linear `max(R, G, B) >= clip_threshold`.
    pub target_clip_fraction: f64,
    /// 99th-percentile linear sRGB `max(R, G, B)` of predicted samples.
    pub predicted_highlight_p99: f32,
    /// 99th-percentile linear sRGB `max(R, G, B)` of target samples.
    pub target_highlight_p99: f32,
    /// Optional per-valid-sample `ΔE2000` residuals in input order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residuals: Option<Vec<f64>>,
    /// `OKLab` tonal-envelope comparison (`predicted` vs `target`).
    pub tonal_delta: TonalEnvelopeDelta,
}

fn evaluate_color_match_iter<I>(
    len: usize,
    pairs: I,
    opts: ColorMatchOptions,
    budget: &ResourceBudget,
) -> ImgResult<ColorMatchReport>
where
    I: Iterator<Item = ([f32; 3], [f32; 3])>,
{
    budget.validate()?;
    opts.validate()?;
    if len == 0 {
        return Err(ImgError::malformed(
            "evaluate_color_match requires at least one sample pair",
            None,
        ));
    }
    let q_stride = len.div_ceil(MAX_HEADROOM_SAMPLES).max(1);
    let q_cap = len.div_ceil(q_stride);
    let de_bytes = (len as u64)
        .checked_mul(if opts.include_residuals { 16 } else { 8 })
        .ok_or_else(|| ImgError::overflow("color_match_eval_bytes", Some(len as u64), None))?;
    // 4 f32 quantile buffers: pred_l, tgt_l, pred_peak, tgt_peak.
    let q_bytes = (q_cap as u64)
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("color_match_eval_q_bytes", Some(q_cap as u64), None))?;
    let total_bytes = de_bytes
        .checked_add(q_bytes)
        .ok_or_else(|| ImgError::overflow("color_match_eval_total", None, None))?;
    budget.check_alloc_bytes(total_bytes)?;

    let mut de_vals = try_alloc_cap::<f64>(len, budget)?;
    let mut pred_l = try_alloc_cap::<f32>(q_cap, budget)?;
    let mut tgt_l = try_alloc_cap::<f32>(q_cap, budget)?;
    let mut pred_pk = try_alloc_cap::<f32>(q_cap, budget)?;
    let mut tgt_pk = try_alloc_cap::<f32>(q_cap, budget)?;

    let mut sum_de = 0.0f64;
    let mut max_de = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut pred_clip = 0u64;
    let mut tgt_clip = 0u64;
    let mut skipped = 0usize;
    let mut valid = 0usize;

    for (p, t) in pairs {
        if p.iter().any(|v| !v.is_finite()) || t.iter().any(|v| !v.is_finite()) {
            skipped += 1;
            continue;
        }
        let (p_lin, t_lin, p_srgb, t_srgb) = match opts.color_space {
            LutColorSpace::LinearSrgb => {
                let pl = [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)];
                let tl = [t[0].max(0.0), t[1].max(0.0), t[2].max(0.0)];
                let ps = [
                    linear_to_srgb_f64(f64::from(pl[0])).clamp(0.0, 1.0),
                    linear_to_srgb_f64(f64::from(pl[1])).clamp(0.0, 1.0),
                    linear_to_srgb_f64(f64::from(pl[2])).clamp(0.0, 1.0),
                ];
                let ts = [
                    linear_to_srgb_f64(f64::from(tl[0])).clamp(0.0, 1.0),
                    linear_to_srgb_f64(f64::from(tl[1])).clamp(0.0, 1.0),
                    linear_to_srgb_f64(f64::from(tl[2])).clamp(0.0, 1.0),
                ];
                (pl, tl, ps, ts)
            }
            LutColorSpace::Srgb => {
                let ps = [
                    f64::from(p[0]).clamp(0.0, 1.0),
                    f64::from(p[1]).clamp(0.0, 1.0),
                    f64::from(p[2]).clamp(0.0, 1.0),
                ];
                let ts = [
                    f64::from(t[0]).clamp(0.0, 1.0),
                    f64::from(t[1]).clamp(0.0, 1.0),
                    f64::from(t[2]).clamp(0.0, 1.0),
                ];
                let pl = [
                    srgb_to_linear_f64(f64::from(p[0])).min(f64::from(f32::MAX)) as f32,
                    srgb_to_linear_f64(f64::from(p[1])).min(f64::from(f32::MAX)) as f32,
                    srgb_to_linear_f64(f64::from(p[2])).min(f64::from(f32::MAX)) as f32,
                ];
                let tl = [
                    srgb_to_linear_f64(f64::from(t[0])).min(f64::from(f32::MAX)) as f32,
                    srgb_to_linear_f64(f64::from(t[1])).min(f64::from(f32::MAX)) as f32,
                    srgb_to_linear_f64(f64::from(t[2])).min(f64::from(f32::MAX)) as f32,
                ];
                (pl, tl, ps, ts)
            }
        };

        let de = delta_e_2000_rgb(p, t, opts.color_space);
        de_vals.push(de);
        sum_de += de;
        if de > max_de {
            max_de = de;
        }
        for c in 0..3 {
            let d = p_srgb[c] - t_srgb[c];
            sum_sq += d * d;
        }
        let pp = p_lin[0].max(p_lin[1]).max(p_lin[2]);
        let tp = t_lin[0].max(t_lin[1]).max(t_lin[2]);
        if pp >= opts.clip_threshold {
            pred_clip += 1;
        }
        if tp >= opts.clip_threshold {
            tgt_clip += 1;
        }
        if valid.is_multiple_of(q_stride) {
            pred_l.push(
                linear_srgb_to_oklab([
                    p_lin[0].min(MAX_LINEAR_SRC),
                    p_lin[1].min(MAX_LINEAR_SRC),
                    p_lin[2].min(MAX_LINEAR_SRC),
                ])[0],
            );
            tgt_l.push(
                linear_srgb_to_oklab([
                    t_lin[0].min(MAX_LINEAR_SRC),
                    t_lin[1].min(MAX_LINEAR_SRC),
                    t_lin[2].min(MAX_LINEAR_SRC),
                ])[0],
            );
            pred_pk.push(pp);
            tgt_pk.push(tp);
        }
        valid += 1;
    }

    if valid == 0 {
        return Err(ImgError::malformed(
            "evaluate_color_match found zero valid finite sample pairs",
            None,
        ));
    }

    let residuals = if opts.include_residuals {
        let mut copy = try_alloc_cap::<f64>(de_vals.len(), budget)?;
        copy.extend_from_slice(&de_vals);
        Some(copy)
    } else {
        None
    };

    de_vals.sort_unstable_by(f64::total_cmp);
    pred_l.sort_unstable_by(f32::total_cmp);
    tgt_l.sort_unstable_by(f32::total_cmp);
    pred_pk.sort_unstable_by(f32::total_cmp);
    tgt_pk.sort_unstable_by(f32::total_cmp);

    let mut pp_q = [0.0f32; LOOK_QUANTILE_COUNT];
    let mut tp_q = [0.0f32; LOOK_QUANTILE_COUNT];
    let mut dq = [0.0f32; LOOK_QUANTILE_COUNT];
    let mut dq_sq = 0.0f64;
    for i in 0..LOOK_QUANTILE_COUNT {
        pp_q[i] = sorted_quantile(&pred_l, QUANTILE_PROBS[i]);
        tp_q[i] = sorted_quantile(&tgt_l, QUANTILE_PROBS[i]);
        dq[i] = pp_q[i] - tp_q[i];
        dq_sq += f64::from(dq[i]) * f64::from(dq[i]);
    }
    let pred_env = tonal_from_percentiles(pp_q);
    let tgt_env = tonal_from_percentiles(tp_q);

    let denom = valid as f64;
    let mse = sum_sq / (denom * 3.0);
    let psnr_db = if mse == 0.0 {
        None
    } else if !mse.is_finite() {
        Some(0.0)
    } else {
        Some(10.0 * (1.0 / mse).log10())
    };
    let mean_de = if sum_de.is_finite() {
        sum_de / denom
    } else {
        f64::MAX
    };

    Ok(ColorMatchReport {
        sample_count: valid,
        skipped_non_finite: skipped,
        mean_de2000: mean_de,
        p95_de2000: sorted_quantile_f64(&de_vals, 0.95),
        max_de2000: max_de,
        psnr_db,
        predicted_clip_fraction: (pred_clip as f64) / denom,
        target_clip_fraction: (tgt_clip as f64) / denom,
        predicted_highlight_p99: sorted_quantile(&pred_pk, 0.99),
        target_highlight_p99: sorted_quantile(&tgt_pk, 0.99),
        residuals,
        tonal_delta: TonalEnvelopeDelta {
            percentile_delta: dq,
            rms_l_delta: (dq_sq / (LOOK_QUANTILE_COUNT as f64)).sqrt() as f32,
            midtone_slope_delta: pred_env.midtone_slope - tgt_env.midtone_slope,
            black_point_delta: pred_env.black_point - tgt_env.black_point,
            highlight_headroom_delta: pred_env.highlight_headroom - tgt_env.highlight_headroom,
            predicted: pred_env,
            target: tgt_env,
        },
    })
}

/// Evaluate CIEDE2000, PSNR, clipping, and tonal-envelope accuracy between
/// paired RGB patch slices under `budget`.
pub fn evaluate_color_match(
    predicted: &[[f32; 3]],
    target: &[[f32; 3]],
    opts: ColorMatchOptions,
    budget: &ResourceBudget,
) -> ImgResult<ColorMatchReport> {
    if predicted.len() != target.len() {
        return Err(ImgError::malformed_bounds(
            "evaluate_color_match predicted and target lengths differ",
            None,
            target.len() as u64,
            predicted.len() as u64,
        ));
    }
    evaluate_color_match_iter(
        predicted.len(),
        predicted.iter().copied().zip(target.iter().copied()),
        opts,
        budget,
    )
}

/// Evaluate CIEDE2000, PSNR, clipping, and tonal-envelope accuracy between two
/// aligned `width × height` `RGBA_F32` images under `budget`.
pub fn evaluate_color_match_rgba_f32(
    width: u32,
    height: u32,
    predicted: &[[f32; 4]],
    target: &[[f32; 4]],
    opts: ColorMatchOptions,
    budget: &ResourceBudget,
) -> ImgResult<ColorMatchReport> {
    budget.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let n = check_rgba_slice(width, height, predicted.len(), "evaluate_color_match pred")?;
    let _ = check_rgba_slice(width, height, target.len(), "evaluate_color_match target")?;
    evaluate_color_match_iter(
        n,
        predicted
            .iter()
            .zip(target.iter())
            .map(|(p, t)| ([p[0], p[1], p[2]], [t[0], t[1], t[2]])),
        opts,
        budget,
    )
}

// ============================================================================
// ColorChecker Classic 24-Patch Reference & Chart Patch Extractor
// ============================================================================

/// Reference colorimetric entry for one ColorChecker Classic patch (D50 / 2°).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorCheckerPatch {
    /// 1-based canonical patch index (`1..=24`, row-major `4 × 6`).
    pub index: u8,
    /// Canonical patch name.
    pub name: &'static str,
    /// Published CIE 1976 `L*a*b*` (CIE D50, 2° standard observer, M0).
    pub lab_d50: [f64; 3],
    /// CIE XYZ relative to [`CIE_D50_XYZ`] (`Y = 1.0`), derived from `lab_d50`.
    pub xyz_d50: [f64; 3],
}

const fn cc_patch(index: u8, name: &'static str, lab_d50: [f64; 3]) -> ColorCheckerPatch {
    ColorCheckerPatch {
        index,
        name,
        lab_d50,
        xyz_d50: lab_to_xyz_d50_const(lab_d50),
    }
}

/// Published 24-patch ColorChecker Classic reference values (X-Rite post-Nov
/// 2014 specification, M0, CIE D50 / 2° observer), ordered row-major across
/// `4` rows × `6` columns (`1` = Dark Skin .. `24` = Black 2).
pub const COLORCHECKER_CLASSIC_24: [ColorCheckerPatch; 24] = [
    cc_patch(1, "Dark Skin", [37.54, 14.37, 14.92]),
    cc_patch(2, "Light Skin", [64.66, 19.27, 17.50]),
    cc_patch(3, "Blue Sky", [49.32, -3.82, -22.54]),
    cc_patch(4, "Foliage", [43.46, -12.74, 22.72]),
    cc_patch(5, "Blue Flower", [54.94, 9.61, -24.79]),
    cc_patch(6, "Bluish Green", [70.48, -32.26, -0.37]),
    cc_patch(7, "Orange", [62.73, 35.83, 56.50]),
    cc_patch(8, "Purplish Blue", [39.43, 10.75, -45.17]),
    cc_patch(9, "Moderate Red", [50.57, 48.64, 16.67]),
    cc_patch(10, "Purple", [30.10, 22.54, -20.87]),
    cc_patch(11, "Yellow Green", [71.77, -24.13, 58.19]),
    cc_patch(12, "Orange Yellow", [71.51, 18.24, 67.37]),
    cc_patch(13, "Blue", [28.37, 15.42, -49.80]),
    cc_patch(14, "Green", [54.38, -39.72, 32.27]),
    cc_patch(15, "Red", [42.43, 51.05, 28.62]),
    cc_patch(16, "Yellow", [81.80, 2.67, 80.41]),
    cc_patch(17, "Magenta", [50.63, 51.28, -14.12]),
    cc_patch(18, "Cyan", [49.57, -29.71, -28.32]),
    cc_patch(19, "White 9.5", [95.19, -1.03, 2.93]),
    cc_patch(20, "Neutral 8", [81.29, -0.57, 0.44]),
    cc_patch(21, "Neutral 6.5", [66.89, -0.75, -0.06]),
    cc_patch(22, "Neutral 5", [50.76, -0.13, 0.14]),
    cc_patch(23, "Neutral 3.5", [35.63, -0.46, -0.48]),
    cc_patch(24, "Black 2", [20.64, 0.07, -0.46]),
];

/// Chart placement in image pixel coordinates (`[0, width] × [0, height]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChartGeometry {
    /// Axis-aligned rectangle spanning `[x, x + width] × [y, y + height]`.
    Grid {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    },
    /// Strictly convex quadrilateral ordered `[top_left, top_right,
    /// bottom_right, bottom_left]`, mapped via a 2D projective homography.
    Corners { corners: [[f32; 2]; 4] },
}

impl ChartGeometry {
    /// Construct an axis-aligned grid covering the entire `width × height` image.
    #[inline]
    pub const fn full_image(width: u32, height: u32) -> Self {
        Self::Grid {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
        }
    }
}

/// Options controlling [`sample_chart_patches`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChartSampleOptions {
    /// Number of patch rows (`1..=MAX_CHART_GRID_DIM`, default `4`).
    pub rows: usize,
    /// Number of patch columns (`1..=MAX_CHART_GRID_DIM`, default `6`).
    pub cols: usize,
    /// Chart bounds in pixel coordinates.
    pub geometry: ChartGeometry,
    /// Fractional inset trimmed from each side of every cell (`[0.0, 0.45]`, default `0.25`).
    pub margin: f32,
    /// Symmetric per-channel trimmed-mean fraction (`[0.0, 0.5]`, default `0.20`;
    /// `0.5` selects the exact median).
    pub trim_fraction: f32,
    /// Lower clipping bound; samples with any channel `< clip_low` count as clipped.
    pub clip_low: f32,
    /// Upper clipping bound; samples with any channel `>= clip_high` count as clipped.
    pub clip_high: f32,
    /// Maximum allowed clipped fraction per patch (`[0.0, 1.0]`, default `0.10`).
    pub max_clipped_fraction: f32,
    /// Minimum valid unclipped pixels required per patch (`>= 1`, default `4`).
    pub min_samples_per_patch: usize,
}

impl ChartSampleOptions {
    /// Construct default 24-patch (`4 × 6`) sampling options for `geometry`.
    pub const fn colorchecker_classic(geometry: ChartGeometry) -> Self {
        Self {
            rows: COLORCHECKER_CLASSIC_ROWS,
            cols: COLORCHECKER_CLASSIC_COLS,
            geometry,
            margin: 0.25,
            trim_fraction: 0.20,
            clip_low: 0.0,
            clip_high: 0.98,
            max_clipped_fraction: 0.10,
            min_samples_per_patch: 4,
        }
    }

    /// Validate grid dimensions, margins, trim fraction, and clipping bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if !(1..=MAX_CHART_GRID_DIM).contains(&self.rows)
            || !(1..=MAX_CHART_GRID_DIM).contains(&self.cols)
        {
            return Err(ImgError::malformed(
                format!("chart rows and cols must lie in 1..={MAX_CHART_GRID_DIM}"),
                None,
            ));
        }
        if !self.margin.is_finite() || !(0.0..=0.45).contains(&self.margin) {
            return Err(ImgError::malformed(
                "ChartSampleOptions.margin must be finite in [0.0, 0.45]",
                None,
            ));
        }
        if !self.trim_fraction.is_finite() || !(0.0..=0.5).contains(&self.trim_fraction) {
            return Err(ImgError::malformed(
                "ChartSampleOptions.trim_fraction must be finite in [0.0, 0.5]",
                None,
            ));
        }
        if !self.clip_low.is_finite()
            || !self.clip_high.is_finite()
            || self.clip_low >= self.clip_high
        {
            return Err(ImgError::malformed(
                "ChartSampleOptions requires finite clip_low < clip_high",
                None,
            ));
        }
        if !self.max_clipped_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_clipped_fraction)
        {
            return Err(ImgError::malformed(
                "ChartSampleOptions.max_clipped_fraction must be finite in [0.0, 1.0]",
                None,
            ));
        }
        if self.min_samples_per_patch == 0 || self.min_samples_per_patch > MAX_PATCH_SAMPLES {
            return Err(ImgError::malformed(
                format!(
                    "ChartSampleOptions.min_samples_per_patch must lie in 1..={MAX_PATCH_SAMPLES}"
                ),
                None,
            ));
        }
        Ok(())
    }
}

/// Reason a sampled chart patch was marked invalid by [`sample_chart_patches`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchRejection {
    /// The inset patch region fell completely outside the image bounds.
    OutOfBounds,
    /// Every sampled pixel inside the patch contained a non-finite component.
    NonFinite,
    /// The fraction of clipped samples exceeded `max_clipped_fraction`.
    Clipped,
    /// Fewer than `min_samples_per_patch` valid unclipped samples were found.
    InsufficientSamples,
}

/// One extracted chart patch returned by [`sample_chart_patches`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SampledPatch {
    pub row: usize,
    pub col: usize,
    /// Trimmed-mean (or median) RGB of unclipped samples (`[0.0; 3]` when rejected).
    pub rgb: [f32; 3],
    /// Number of valid unclipped pixels contributing to `rgb`.
    pub sample_count: usize,
    /// Fraction of finite sampled pixels flagged as clipped (`[0.0, 1.0]`).
    pub clipped_fraction: f32,
    /// `None` when valid; otherwise the structured rejection reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection: Option<PatchRejection>,
}

impl SampledPatch {
    /// Return `true` when this patch passed all sampling and clipping checks.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.rejection.is_none()
    }
}

struct QuadHomography {
    fwd: [[f64; 3]; 3],
    inv: [[f64; 3]; 3],
}

impl QuadHomography {
    /// Closed-form unit-square-to-quad projective homography (Heckbert 1989).
    fn from_corners(corners: [[f32; 2]; 4]) -> ImgResult<Self> {
        let mut p = [[0.0f64; 2]; 4];
        for (dst, src) in p.iter_mut().zip(corners.iter()) {
            if !src[0].is_finite() || !src[1].is_finite() {
                return Err(ImgError::malformed(
                    "chart corner coordinates must be finite",
                    None,
                ));
            }
            *dst = [f64::from(src[0]), f64::from(src[1])];
        }
        let mut crosses = [0.0f64; 4];
        for i in 0..4 {
            let a = p[i];
            let b = p[(i + 1) % 4];
            let c = p[(i + 2) % 4];
            crosses[i] = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        }
        let all_pos = crosses.iter().all(|&z| z.is_finite() && z > 0.0);
        let all_neg = crosses.iter().all(|&z| z.is_finite() && z < 0.0);
        if !all_pos && !all_neg {
            return Err(ImgError::malformed(
                "chart corners must form a strictly convex, non-degenerate quadrilateral",
                None,
            ));
        }
        let area = 0.5 * (crosses[0].abs() + crosses[2].abs());
        let min_cross = crosses.iter().fold(f64::MAX, |acc, &z| acc.min(z.abs()));
        if !area.is_finite() || area < 1.0 || min_cross < 1.0e-6 * area {
            return Err(ImgError::malformed(
                "chart corner quadrilateral area is degenerate",
                None,
            ));
        }

        let (x0, y0) = (p[0][0], p[0][1]);
        let (x1, y1) = (p[1][0], p[1][1]);
        let (x2, y2) = (p[2][0], p[2][1]);
        let (x3, y3) = (p[3][0], p[3][1]);
        let dx1 = x1 - x2;
        let dx2 = x3 - x2;
        let dx3 = x0 - x1 + x2 - x3;
        let dy1 = y1 - y2;
        let dy2 = y3 - y2;
        let dy3 = y0 - y1 + y2 - y3;
        let det = dx1 * dy2 - dx2 * dy1;
        if !det.is_finite() || det.abs() < 1.0e-12 {
            return Err(ImgError::malformed(
                "chart corner homography is singular",
                None,
            ));
        }
        let g = (dx3 * dy2 - dx2 * dy3) / det;
        let h = (dx1 * dy3 - dx3 * dy1) / det;
        let fwd = [
            [x1 - x0 + g * x1, x3 - x0 + h * x3, x0],
            [y1 - y0 + g * y1, y3 - y0 + h * y3, y0],
            [g, h, 1.0],
        ];
        let inv = color_math::invert_mat3(&fwd)
            .ok_or_else(|| ImgError::malformed("chart corner homography is singular", None))?;
        Ok(Self { fwd, inv })
    }

    #[inline]
    fn project(m: &[[f64; 3]; 3], x: f64, y: f64) -> Option<[f64; 2]> {
        let v = color_math::mul_mat3_vec(m, [x, y, 1.0]);
        if !v[2].is_finite() || v[2] <= 1.0e-9 {
            return None;
        }
        let px = v[0] / v[2];
        let py = v[1] / v[2];
        (px.is_finite() && py.is_finite()).then_some([px, py])
    }
}

fn trimmed_mean_in_place(vals: &mut [f32], trim: f32) -> f32 {
    vals.sort_unstable_by(f32::total_cmp);
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let cut = ((n as f64) * f64::from(trim)).floor() as usize;
    if cut * 2 >= n {
        return if n.is_multiple_of(2) {
            (0.5 * (f64::from(vals[n / 2 - 1]) + f64::from(vals[n / 2]))) as f32
        } else {
            vals[n / 2]
        };
    }
    let slice = &vals[cut..n - cut];
    let mut sum = 0.0f64;
    for &v in slice {
        sum += f64::from(v);
    }
    (sum / (slice.len() as f64)) as f32
}

/// Extract row-major chart patch RGBs from a `width × height` `RGBA_F32` image
/// using trimmed-mean or median sampling under `budget`.
///
/// Degenerate, concave, or completely out-of-bounds chart geometry returns an
/// error. Individual clipped, non-finite, or undersampled patches are returned
/// with [`SampledPatch::rejection`] set so multi-EV sweeps retain valid
/// neighboring patches.
pub fn sample_chart_patches(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    opts: &ChartSampleOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<SampledPatch>> {
    budget.validate()?;
    opts.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let _ = check_rgba_slice(width, height, rgba.len(), "sample_chart_patches")?;

    let w = width as usize;
    let h = height as usize;
    let wf = f64::from(width);
    let hf = f64::from(height);

    let homography = match opts.geometry {
        ChartGeometry::Grid {
            x,
            y,
            width: gw,
            height: gh,
        } => {
            if !x.is_finite() || !y.is_finite() || !gw.is_finite() || !gh.is_finite() {
                return Err(ImgError::malformed(
                    "chart grid geometry must be finite",
                    None,
                ));
            }
            if gw <= 0.0 || gh <= 0.0 || f64::from(gw) * f64::from(gh) < 1.0 {
                return Err(ImgError::malformed(
                    "chart grid width and height must be positive with area >= 1",
                    None,
                ));
            }
            let (x0, y0) = (f64::from(x), f64::from(y));
            if x0 + f64::from(gw) <= 0.0 || y0 + f64::from(gh) <= 0.0 || x0 >= wf || y0 >= hf {
                return Err(ImgError::malformed(
                    "chart grid lies completely outside image bounds",
                    None,
                ));
            }
            None
        }
        ChartGeometry::Corners { corners } => {
            let qh = QuadHomography::from_corners(corners)?;
            let min_x = corners.iter().fold(f64::MAX, |a, c| a.min(f64::from(c[0])));
            let max_x = corners.iter().fold(f64::MIN, |a, c| a.max(f64::from(c[0])));
            let min_y = corners.iter().fold(f64::MAX, |a, c| a.min(f64::from(c[1])));
            let max_y = corners.iter().fold(f64::MIN, |a, c| a.max(f64::from(c[1])));
            if max_x <= 0.0 || max_y <= 0.0 || min_x >= wf || min_y >= hf {
                return Err(ImgError::malformed(
                    "chart corner quad lies completely outside image bounds",
                    None,
                ));
            }
            Some(qh)
        }
    };

    let patch_count = opts.rows * opts.cols;
    let out_bytes = (patch_count as u64) * (core::mem::size_of::<SampledPatch>() as u64);
    let scratch_bytes = (MAX_PATCH_SAMPLES as u64) * 3 * 4;
    budget.check_alloc_bytes(out_bytes.saturating_add(scratch_bytes))?;

    let mut out = try_alloc_cap::<SampledPatch>(patch_count, budget)?;
    let mut rs = try_alloc_cap::<f32>(MAX_PATCH_SAMPLES, budget)?;
    let mut gs = try_alloc_cap::<f32>(MAX_PATCH_SAMPLES, budget)?;
    let mut bs = try_alloc_cap::<f32>(MAX_PATCH_SAMPLES, budget)?;

    let margin = f64::from(opts.margin);
    let inv_cols = 1.0 / (opts.cols as f64);
    let inv_rows = 1.0 / (opts.rows as f64);

    for row in 0..opts.rows {
        let v0 = ((row as f64) + margin) * inv_rows;
        let v1 = ((row as f64) + 1.0 - margin) * inv_rows;
        for col in 0..opts.cols {
            let u0 = ((col as f64) + margin) * inv_cols;
            let u1 = ((col as f64) + 1.0 - margin) * inv_cols;

            let bbox = match (&homography, opts.geometry) {
                (
                    None,
                    ChartGeometry::Grid {
                        x,
                        y,
                        width: gw,
                        height: gh,
                    },
                ) => Some((
                    f64::from(x) + u0 * f64::from(gw),
                    f64::from(x) + u1 * f64::from(gw),
                    f64::from(y) + v0 * f64::from(gh),
                    f64::from(y) + v1 * f64::from(gh),
                )),
                (Some(qh), _) => {
                    let mut bx0 = f64::MAX;
                    let mut bx1 = f64::MIN;
                    let mut by0 = f64::MAX;
                    let mut by1 = f64::MIN;
                    let mut ok = true;
                    for (u, v) in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)] {
                        if let Some(pt) = QuadHomography::project(&qh.fwd, u, v) {
                            bx0 = bx0.min(pt[0]);
                            bx1 = bx1.max(pt[0]);
                            by0 = by0.min(pt[1]);
                            by1 = by1.max(pt[1]);
                        } else {
                            ok = false;
                        }
                    }
                    ok.then_some((bx0, bx1, by0, by1))
                }
                _ => None,
            };

            let reject = |reason: PatchRejection, clipped_fraction: f32| SampledPatch {
                row,
                col,
                rgb: [0.0; 3],
                sample_count: 0,
                clipped_fraction,
                rejection: Some(reason),
            };

            let Some((bx0, bx1, by0, by1)) = bbox else {
                out.push(reject(PatchRejection::OutOfBounds, 0.0));
                continue;
            };
            if bx1 <= 0.0 || by1 <= 0.0 || bx0 >= wf || by0 >= hf {
                out.push(reject(PatchRejection::OutOfBounds, 0.0));
                continue;
            }
            let ix0 = (bx0.floor().max(0.0) as usize).min(w);
            let ix1 = (bx1.ceil().max(0.0).min(wf) as usize).min(w);
            let iy0 = (by0.floor().max(0.0) as usize).min(h);
            let iy1 = (by1.ceil().max(0.0).min(hf) as usize).min(h);
            if ix0 >= ix1 || iy0 >= iy1 {
                out.push(reject(PatchRejection::InsufficientSamples, 0.0));
                continue;
            }

            let bw = ix1 - ix0;
            let bh = iy1 - iy0;
            let area_px = (bw as u64).saturating_mul(bh as u64);
            let mut stride = 1usize;
            if area_px > MAX_PATCH_SAMPLES as u64 {
                stride = (((area_px as f64) / (MAX_PATCH_SAMPLES as f64))
                    .sqrt()
                    .ceil() as usize)
                    .max(1);
                while bw.div_ceil(stride).saturating_mul(bh.div_ceil(stride)) > MAX_PATCH_SAMPLES {
                    stride += 1;
                }
            }

            rs.clear();
            gs.clear();
            bs.clear();
            let mut seen_any = 0usize;
            let mut finite_cnt = 0usize;
            let mut clipped_cnt = 0usize;

            let mut py = iy0;
            while py < iy1 {
                let cy = (py as f64) + 0.5;
                let row_slice = &rgba[py * w..(py + 1) * w];
                let mut px = ix0;
                while px < ix1 {
                    let cx = (px as f64) + 0.5;
                    let inside = match &homography {
                        None => cx >= bx0 && cx <= bx1 && cy >= by0 && cy <= by1,
                        Some(qh) => QuadHomography::project(&qh.inv, cx, cy).is_some_and(|uv| {
                            uv[0] >= u0 && uv[0] <= u1 && uv[1] >= v0 && uv[1] <= v1
                        }),
                    };
                    if inside {
                        seen_any += 1;
                        let p = row_slice[px];
                        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                            finite_cnt += 1;
                            let is_clip = p[0] < opts.clip_low
                                || p[1] < opts.clip_low
                                || p[2] < opts.clip_low
                                || p[0] >= opts.clip_high
                                || p[1] >= opts.clip_high
                                || p[2] >= opts.clip_high;
                            if is_clip {
                                clipped_cnt += 1;
                            } else if rs.len() < MAX_PATCH_SAMPLES {
                                rs.push(p[0]);
                                gs.push(p[1]);
                                bs.push(p[2]);
                            }
                        }
                    }
                    px += stride;
                }
                py += stride;
            }

            if seen_any == 0 {
                out.push(reject(PatchRejection::InsufficientSamples, 0.0));
                continue;
            }
            if finite_cnt == 0 {
                out.push(reject(PatchRejection::NonFinite, 0.0));
                continue;
            }
            let clipped_frac = ((clipped_cnt as f64) / (finite_cnt as f64)) as f32;
            if clipped_frac > opts.max_clipped_fraction {
                out.push(reject(PatchRejection::Clipped, clipped_frac));
                continue;
            }
            if rs.len() < opts.min_samples_per_patch {
                out.push(reject(PatchRejection::InsufficientSamples, clipped_frac));
                continue;
            }

            let rgb = [
                trimmed_mean_in_place(&mut rs, opts.trim_fraction),
                trimmed_mean_in_place(&mut gs, opts.trim_fraction),
                trimmed_mean_in_place(&mut bs, opts.trim_fraction),
            ];
            out.push(SampledPatch {
                row,
                col,
                rgb,
                sample_count: rs.len(),
                clipped_fraction: clipped_frac,
                rejection: None,
            });
        }
    }
    Ok(out)
}

// ============================================================================
// Stage 1 (T1): Ridge-Regularized White-Point-Preserving ForwardMatrix Solver
// ============================================================================

/// One paired linear camera RGB measurement and CIE XYZ D50 reference patch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorPatchPair {
    /// Linear (black-subtracted, pre-WB or WB) camera RGB measurement.
    pub camera_rgb: [f32; 3],
    /// Target CIE XYZ relative to [`CIE_D50_XYZ`] (`Y = 1.0`).
    pub ref_xyz_d50: [f64; 3],
    /// Positive sample weight (default `1.0`).
    pub weight: f32,
}

impl SensorPatchPair {
    /// Construct a unit-weight paired sensor patch.
    #[inline]
    pub const fn new(camera_rgb: [f32; 3], ref_xyz_d50: [f64; 3]) -> Self {
        Self {
            camera_rgb,
            ref_xyz_d50,
            weight: 1.0,
        }
    }
}

/// Options controlling [`fit_sensor_matrix`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorFitOptions {
    /// Dimensionless ridge penalty pulling `ForwardMatrix` toward the
    /// Bradford-adapted sRGB-to-XYZ-D50 prior (`[0.0, 1e6]`, default `1e-4`).
    pub ridge: f64,
    /// Enforce exact DNG white-point preservation `FM * [1, 1, 1] = CIE_D50_XYZ`.
    pub preserve_white_point: bool,
    /// Jointly solve a positive scalar exposure factor aligning the chart
    /// measurement level to `ref_xyz_d50`.
    pub auto_exposure: bool,
    /// Optional upper clipping threshold; patches with any `camera_rgb[c] >= t`
    /// are excluded before fitting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_high: Option<f32>,
}

impl Default for SensorFitOptions {
    fn default() -> Self {
        Self {
            ridge: 1.0e-4,
            preserve_white_point: true,
            auto_exposure: true,
            clip_high: None,
        }
    }
}

impl SensorFitOptions {
    /// Validate solver options.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.ridge.is_finite() || !(0.0..=1.0e6).contains(&self.ridge) {
            return Err(ImgError::malformed(
                "SensorFitOptions.ridge must be finite in [0.0, 1e6]",
                None,
            ));
        }
        if let Some(ch) = self.clip_high
            && (!ch.is_finite() || ch <= 0.0)
        {
            return Err(ImgError::malformed(
                "SensorFitOptions.clip_high must be finite and > 0",
                None,
            ));
        }
        Ok(())
    }
}

/// Output of [`fit_sensor_matrix`] for a single calibration illuminant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorMatrixFit {
    /// Fitted `3×3` DNG `ForwardMatrix` mapping white-balanced camera RGB to
    /// CIE XYZ D50 (`FM * [1, 1, 1] == CIE_D50_XYZ` when `preserve_white_point`).
    pub forward_matrix: [[f32; 3]; 3],
    /// Camera-neutral RGB triplet normalized so `max(camera_neutral) == 1.0`.
    pub camera_neutral: [f32; 3],
    /// Scalar exposure factor applied to white-balanced camera RGB during fitting.
    pub exposure_scale: f64,
    /// Number of valid patches used in the fit.
    pub valid_patches: usize,
    /// Mean in-sample CIEDE2000 in CIE `L*a*b*` (D50).
    pub mean_de2000: f64,
    /// 95th-percentile in-sample CIEDE2000 in CIE `L*a*b*` (D50).
    pub p95_de2000: f64,
    /// Maximum in-sample CIEDE2000 in CIE `L*a*b*` (D50).
    pub max_de2000: f64,
}

fn solve_ridge_mat3(
    xs: &[[f64; 3]],
    ys: &[[f64; 3]],
    ws: &[f64],
    scale_x: f64,
    ridge: f64,
    prior: Option<&[[f64; 3]; 3]>,
    preserve_wp: bool,
) -> Option<[[f64; 3]; 3]> {
    let mut xtx = [[0.0f64; 3]; 3];
    let mut xty = [[0.0f64; 3]; 3]; // row r = X^T W y_r
    for ((x, y), &w) in xs.iter().zip(ys.iter()).zip(ws.iter()) {
        let sx = [x[0] * scale_x, x[1] * scale_x, x[2] * scale_x];
        for i in 0..3 {
            let wxi = w * sx[i];
            for j in 0..3 {
                xtx[i][j] += wxi * sx[j];
            }
            for r in 0..3 {
                xty[r][i] += wxi * y[r];
            }
        }
    }
    let trace_avg = (xtx[0][0] + xtx[1][1] + xtx[2][2]) / 3.0;
    if !trace_avg.is_finite() || trace_avg <= 1.0e-18 {
        return None;
    }
    let lambda = ridge * trace_avg;
    let mut a = xtx;
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += lambda;
    }
    // Scale-normalize `a` before inverting so `invert_mat3`'s `1e-12` threshold
    // stays dimensionless even for very dim or very bright inputs.
    let norm = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    if !norm.is_finite() || norm <= 1.0e-30 {
        return None;
    }
    let inv_norm = 1.0 / norm;
    let mut a_n = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a_n[i][j] = a[i][j] * inv_norm;
        }
    }
    let a_n_inv = color_math::invert_mat3(&a_n)?;
    let ones_v = color_math::mul_mat3_vec(&a_n_inv, [1.0, 1.0, 1.0]);
    let ones_dot = ones_v[0] + ones_v[1] + ones_v[2];
    if preserve_wp && (!ones_dot.is_finite() || ones_dot.abs() <= 1.0e-12) {
        return None;
    }

    let mut fm = [[0.0f64; 3]; 3];
    for r in 0..3 {
        let mut rhs = [
            xty[r][0] * inv_norm,
            xty[r][1] * inv_norm,
            xty[r][2] * inv_norm,
        ];
        if let Some(p) = prior {
            let lp = lambda * inv_norm;
            rhs[0] += lp * p[r][0];
            rhs[1] += lp * p[r][1];
            rhs[2] += lp * p[r][2];
        }
        let mut m = color_math::mul_mat3_vec(&a_n_inv, rhs);
        if preserve_wp {
            let nu = (m[0] + m[1] + m[2] - CIE_D50_XYZ[r]) / ones_dot;
            m[0] -= nu * ones_v[0];
            m[1] -= nu * ones_v[1];
            m[2] -= nu * ones_v[2];
        }
        if m.iter().any(|v| !v.is_finite()) {
            return None;
        }
        fm[r] = m;
    }
    Some(fm)
}

fn normalize_neutral(n: [f64; 3]) -> Option<[f64; 3]> {
    if n.iter().any(|&v| !v.is_finite() || v <= 1.0e-12) {
        return None;
    }
    let mx = n[0].max(n[1]).max(n[2]);
    let out = [n[0] / mx, n[1] / mx, n[2] / mx];
    out.iter()
        .all(|&v| v.is_finite() && v > 1.0e-6)
        .then_some(out)
}

/// Fit a ridge-regularized `3×3` DNG `ForwardMatrix` from paired linear camera
/// RGB and CIE XYZ D50 chart measurements.
///
/// When `camera_neutral` is `None`, estimates the camera neutral from the
/// unconstrained `cam -> XYZ D50` inverse of [`CIE_D50_XYZ`], falling back to
/// low-chroma (`C*ab <= 4.0`, `Y >= 0.05`) reference patches.
pub fn fit_sensor_matrix(
    patches: &[SensorPatchPair],
    camera_neutral: Option<[f32; 3]>,
    opts: &SensorFitOptions,
) -> ImgResult<SensorMatrixFit> {
    opts.validate()?;
    if patches.len() > MAX_TOTAL_FIT_SAMPLES {
        return Err(ImgError::malformed_bounds(
            "fit_sensor_matrix patch count exceeds MAX_TOTAL_FIT_SAMPLES",
            None,
            MAX_TOTAL_FIT_SAMPLES as u64,
            patches.len() as u64,
        ));
    }
    let mut cams = Vec::new();
    let mut refs = Vec::new();
    let mut ws = Vec::new();
    for p in patches {
        if p.camera_rgb.iter().any(|&v| !v.is_finite() || v < 0.0)
            || p.ref_xyz_d50.iter().any(|&v| !v.is_finite() || v < 0.0)
            || !p.weight.is_finite()
            || p.weight <= 0.0
        {
            continue;
        }
        if let Some(ch) = opts.clip_high
            && p.camera_rgb.iter().any(|&v| v >= ch)
        {
            continue;
        }
        // Gentle inverse-luminance weighting keeps bright white patches from
        // drowning out darker saturated patches while staying exact on linear data.
        let w = f64::from(p.weight) / (p.ref_xyz_d50[1] + 0.1);
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        cams.push([
            f64::from(p.camera_rgb[0]),
            f64::from(p.camera_rgb[1]),
            f64::from(p.camera_rgb[2]),
        ]);
        refs.push(p.ref_xyz_d50);
        ws.push(w);
    }
    if cams.len() < 3 {
        return Err(ImgError::malformed_bounds(
            "fit_sensor_matrix requires at least 3 valid patches",
            None,
            3,
            cams.len() as u64,
        ));
    }

    let neutral = match camera_neutral {
        Some(cn) => normalize_neutral([f64::from(cn[0]), f64::from(cn[1]), f64::from(cn[2])])
            .ok_or_else(|| {
                ImgError::malformed("camera_neutral must be finite and strictly positive", None)
            })?,
        None => {
            let from_ls = solve_ridge_mat3(&cams, &refs, &ws, 1.0, 1.0e-8, None, false)
                .and_then(|m| color_math::invert_mat3(&m))
                .map(|inv| color_math::mul_mat3_vec(&inv, CIE_D50_XYZ))
                .and_then(normalize_neutral);
            if let Some(n) = from_ls {
                n
            } else {
                let mut acc = [0.0f64; 3];
                let mut wsum = 0.0f64;
                for ((c, y), &w) in cams.iter().zip(refs.iter()).zip(ws.iter()) {
                    if y[1] < 0.05 {
                        continue;
                    }
                    let lab = xyz_to_lab(*y, CIE_D50_XYZ);
                    let chroma = safe_hypot(lab[1], lab[2]);
                    if chroma <= 4.0 {
                        let nw = w / (0.25 + chroma * chroma);
                        acc[0] += nw * (c[0] / y[1]);
                        acc[1] += nw * (c[1] / y[1]);
                        acc[2] += nw * (c[2] / y[1]);
                        wsum += nw;
                    }
                }
                if wsum <= 0.0 {
                    return Err(ImgError::malformed(
                        "unable to estimate positive camera_neutral from degenerate patches",
                        None,
                    ));
                }
                normalize_neutral([acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]).ok_or_else(
                    || {
                        ImgError::malformed(
                            "estimated camera_neutral is non-positive or degenerate",
                            None,
                        )
                    },
                )?
            }
        }
    };

    let mut wbs = Vec::with_capacity(cams.len());
    for c in &cams {
        wbs.push([c[0] / neutral[0], c[1] / neutral[1], c[2] / neutral[2]]);
    }

    let mut exp_scale = 1.0f64;
    if opts.auto_exposure {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for ((wb, y), &w) in wbs.iter().zip(refs.iter()).zip(ws.iter()) {
            let m = (wb[0] + wb[1] + wb[2]) / 3.0;
            num += w * m * y[1];
            den += w * m * m;
        }
        if den > 1.0e-18 && num > 1.0e-18 {
            exp_scale = num / den;
        }
    }

    let iters = if opts.auto_exposure { 6 } else { 1 };
    let mut fm = SRGB_TO_XYZ_D50;
    for _ in 0..iters {
        fm = solve_ridge_mat3(
            &wbs,
            &refs,
            &ws,
            exp_scale,
            opts.ridge,
            Some(&SRGB_TO_XYZ_D50),
            opts.preserve_white_point,
        )
        .ok_or_else(|| {
            ImgError::malformed(
                "sensor matrix normal equations are singular (increase ridge or patch diversity)",
                None,
            )
        })?;
        if opts.auto_exposure {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for ((wb, y), &w) in wbs.iter().zip(refs.iter()).zip(ws.iter()) {
                let p = color_math::mul_mat3_vec(&fm, *wb);
                for c in 0..3 {
                    num += w * p[c] * y[c];
                    den += w * p[c] * p[c];
                }
            }
            if den > 1.0e-18 && num > 1.0e-18 {
                let next = num / den;
                if (next - exp_scale).abs() <= 1.0e-12 * exp_scale {
                    exp_scale = next;
                    break;
                }
                exp_scale = next;
            }
        }
    }

    if color_math::invert_mat3(&fm).is_none() {
        return Err(ImgError::malformed(
            "fitted ForwardMatrix is singular (increase ridge or patch diversity)",
            None,
        ));
    }
    let fm_f32 = color_math::mat3_to_f32(&fm);
    if fm_f32.iter().any(|row| row.iter().any(|v| !v.is_finite())) {
        return Err(ImgError::malformed(
            "fitted ForwardMatrix overflowed f32",
            None,
        ));
    }

    let mut des = Vec::with_capacity(wbs.len());
    let mut sum_de = 0.0f64;
    let mut max_de = 0.0f64;
    for (wb, y) in wbs.iter().zip(refs.iter()) {
        let sx = [wb[0] * exp_scale, wb[1] * exp_scale, wb[2] * exp_scale];
        let pred = color_math::mul_mat3_vec(&fm, sx);
        let de = delta_e_2000_lab(xyz_to_lab(pred, CIE_D50_XYZ), xyz_to_lab(*y, CIE_D50_XYZ));
        des.push(de);
        sum_de += de;
        if de > max_de {
            max_de = de;
        }
    }
    des.sort_unstable_by(f64::total_cmp);

    Ok(SensorMatrixFit {
        forward_matrix: fm_f32,
        camera_neutral: [neutral[0] as f32, neutral[1] as f32, neutral[2] as f32],
        exposure_scale: exp_scale,
        valid_patches: wbs.len(),
        mean_de2000: sum_de / (wbs.len() as f64),
        p95_de2000: sorted_quantile_f64(&des, 0.95),
        max_de2000: max_de,
    })
}

// ============================================================================
// Stage 2: Scene-Adaptive Edit, Headroom & C1 Highlight Compression
// ============================================================================

/// Linear sRGB luminance and max-channel highlight headroom statistics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeadroomStats {
    pub luma_p01: f32,
    pub luma_p05: f32,
    pub luma_p50: f32,
    pub luma_p95: f32,
    pub luma_p99: f32,
    pub luma_p999: f32,
    pub peak_p95: f32,
    pub peak_p99: f32,
    pub peak_p999: f32,
    pub peak_max: f32,
    /// Fraction of valid pixels with `max(R, G, B) >= clip_threshold`.
    pub clipped_fraction: f32,
    /// Fraction of valid pixels with `max(R, G, B) > 1.0`.
    pub over_unit_fraction: f32,
    pub valid_pixels: u64,
}

impl HeadroomStats {
    /// Validate finiteness and non-negativity of all stored statistics.
    pub fn validate(&self) -> ImgResult<()> {
        let vals = [
            self.luma_p01,
            self.luma_p05,
            self.luma_p50,
            self.luma_p95,
            self.luma_p99,
            self.luma_p999,
            self.peak_p95,
            self.peak_p99,
            self.peak_p999,
            self.peak_max,
            self.clipped_fraction,
            self.over_unit_fraction,
        ];
        if vals.iter().any(|&v| !v.is_finite() || v < 0.0)
            || self.clipped_fraction > 1.0
            || self.over_unit_fraction > 1.0
        {
            return Err(ImgError::malformed(
                "HeadroomStats contains non-finite or out-of-range value",
                None,
            ));
        }
        Ok(())
    }
}

fn measure_headroom_iter<I>(
    len: usize,
    pixels: I,
    clip_threshold: f32,
    budget: &ResourceBudget,
) -> ImgResult<HeadroomStats>
where
    I: Iterator<Item = [f32; 3]>,
{
    budget.validate()?;
    if !clip_threshold.is_finite() || clip_threshold <= 0.0 {
        return Err(ImgError::malformed(
            "clip_threshold must be finite and > 0",
            None,
        ));
    }
    if len == 0 {
        return Err(ImgError::malformed(
            "measure_headroom requires at least one pixel",
            None,
        ));
    }
    let stride = len.div_ceil(MAX_HEADROOM_SAMPLES).max(1);
    let cap = len.div_ceil(stride);
    budget.check_alloc_bytes((cap as u64).saturating_mul(8))?;
    let mut lumas = try_alloc_cap::<f32>(cap, budget)?;
    let mut peaks = try_alloc_cap::<f32>(cap, budget)?;

    let mut valid = 0u64;
    let mut clipped = 0u64;
    let mut over_unit = 0u64;
    let mut peak_max = 0.0f32;

    for rgb in pixels {
        if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
            continue;
        }
        let c = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
        let pk = c[0].max(c[1]).max(c[2]);
        if pk > peak_max {
            peak_max = pk;
        }
        if pk >= clip_threshold {
            clipped += 1;
        }
        if pk > 1.0 {
            over_unit += 1;
        }
        if (valid as usize).is_multiple_of(stride) {
            lumas.push(rec709_luma(c).min(f32::MAX));
            peaks.push(pk);
        }
        valid += 1;
    }

    if valid == 0 {
        return Err(ImgError::malformed(
            "measure_headroom found zero valid finite pixels",
            None,
        ));
    }

    lumas.sort_unstable_by(f32::total_cmp);
    peaks.sort_unstable_by(f32::total_cmp);
    let denom = valid as f64;
    Ok(HeadroomStats {
        luma_p01: sorted_quantile(&lumas, 0.01),
        luma_p05: sorted_quantile(&lumas, 0.05),
        luma_p50: sorted_quantile(&lumas, 0.50),
        luma_p95: sorted_quantile(&lumas, 0.95),
        luma_p99: sorted_quantile(&lumas, 0.99),
        luma_p999: sorted_quantile(&lumas, 0.999),
        peak_p95: sorted_quantile(&peaks, 0.95),
        peak_p99: sorted_quantile(&peaks, 0.99),
        peak_p999: sorted_quantile(&peaks, 0.999),
        peak_max,
        clipped_fraction: ((clipped as f64) / denom) as f32,
        over_unit_fraction: ((over_unit as f64) / denom) as f32,
        valid_pixels: valid,
    })
}

/// Measure linear sRGB luminance quantiles and highlight headroom on a
/// `width × height` `RGBA_F32` image under `budget`.
pub fn measure_headroom_rgba_f32(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    clip_threshold: f32,
    budget: &ResourceBudget,
) -> ImgResult<HeadroomStats> {
    budget.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let n = check_rgba_slice(width, height, rgba.len(), "measure_headroom")?;
    measure_headroom_iter(
        n,
        rgba.iter().map(|p| [p[0], p[1], p[2]]),
        clip_threshold,
        budget,
    )
}

/// Smooth `C1`, strictly monotonic linear-light highlight shoulder.
///
/// For `x <= knee` (or when `rolloff == 0.0`), acts as identity. For
/// `x > knee`, maps `u = (x - knee) / (ceiling - knee)` via
/// `knee + (ceiling - knee) * u / (1 + u^p)^(1/p)` with `p = rolloff`, which
/// has unit slope at `knee` and stays strictly below `ceiling` for all finite
/// `x`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HighlightCompression {
    /// Linear threshold below which pixels remain untouched (`[0.05, 1.0]`).
    pub knee: f32,
    /// Asymptotic linear highlight ceiling (`[0.1, 1.0]`, `>= knee`).
    pub ceiling: f32,
    /// Shoulder exponent (`0.0` = disabled, otherwise `[0.5, 4.0]`).
    pub rolloff: f32,
    /// Blend in `[0.0, 1.0]` between per-channel roll-off (`0.0`, filmic
    /// desaturation) and max-channel ratio scaling (`1.0`, exact hue ratio).
    pub chroma_preserve: f32,
}

impl Default for HighlightCompression {
    fn default() -> Self {
        Self {
            knee: 0.75,
            ceiling: 1.0,
            rolloff: 0.0,
            chroma_preserve: 0.65,
        }
    }
}

impl HighlightCompression {
    /// Return `true` when highlight compression is disabled.
    #[inline]
    pub const fn is_off(&self) -> bool {
        self.rolloff == 0.0
    }

    /// Validate bounds and ordering.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.knee.is_finite()
            || !self.ceiling.is_finite()
            || !self.rolloff.is_finite()
            || !self.chroma_preserve.is_finite()
        {
            return Err(ImgError::malformed(
                "HighlightCompression parameters must be finite",
                None,
            ));
        }
        if !(0.05..=1.0).contains(&self.knee)
            || !(0.1..=1.0).contains(&self.ceiling)
            || self.knee > self.ceiling
        {
            return Err(ImgError::malformed(
                "HighlightCompression requires 0.05 <= knee <= ceiling <= 1.0 (ceiling >= 0.1)",
                None,
            ));
        }
        if self.rolloff != 0.0 && !(0.5..=4.0).contains(&self.rolloff) {
            return Err(ImgError::malformed(
                "HighlightCompression.rolloff must be 0.0 or in [0.5, 4.0]",
                None,
            ));
        }
        if !(0.0..=1.0).contains(&self.chroma_preserve) {
            return Err(ImgError::malformed(
                "HighlightCompression.chroma_preserve must lie in [0.0, 1.0]",
                None,
            ));
        }
        Ok(())
    }

    /// Compress a single non-negative linear scalar.
    #[inline]
    pub fn apply_scalar(&self, x: f32) -> f32 {
        let v = sanitize_nonneg_f32(x);
        if self.rolloff == 0.0 || v <= self.knee {
            return v;
        }
        let head = self.ceiling - self.knee;
        if head <= 1.0e-6 {
            return self.ceiling;
        }
        let u = f64::from(v - self.knee) / f64::from(head);
        let p = f64::from(self.rolloff);
        let frac = if (p - 1.0).abs() < 1.0e-6 {
            u / (1.0 + u)
        } else if u > 1.0e6 {
            1.0
        } else {
            u / (1.0 + u.powf(p)).powf(1.0 / p)
        };
        let out = f64::from(self.knee) + f64::from(head) * frac.clamp(0.0, 1.0);
        (out as f32).min(self.ceiling)
    }

    /// Compress a linear sRGB triplet while keeping every channel `<= ceiling`.
    #[inline]
    pub fn apply_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let c = [
            sanitize_nonneg_f32(rgb[0]),
            sanitize_nonneg_f32(rgb[1]),
            sanitize_nonneg_f32(rgb[2]),
        ];
        if self.rolloff == 0.0 {
            return c;
        }
        let mx = c[0].max(c[1]).max(c[2]);
        if mx <= self.knee {
            return c;
        }
        let mx_c = self.apply_scalar(mx);
        let scale = mx_c / mx;
        let cp = self.chroma_preserve;
        let om = 1.0 - cp;
        [
            (om * self.apply_scalar(c[0]) + cp * (c[0] * scale)).min(self.ceiling),
            (om * self.apply_scalar(c[1]) + cp * (c[1] * scale)).min(self.ceiling),
            (om * self.apply_scalar(c[2]) + cp * (c[2] * scale)).min(self.ceiling),
        ]
    }
}

/// Stage 2 of the 6-stage sequential-peel style pipeline: low-DOF parametric
/// scene-linear edit, highlight shoulder, and reference/target envelopes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RawEditStage {
    /// Target linear sRGB highlight ceiling used for adaptive roll-off.
    pub target_highlight_ceiling: f32,
    /// Fitted parametric edit delta (exposure, WB/tint, blacks, shadows,
    /// highlights, contrast, chroma).
    pub edit_delta: EditDelta,
    /// Fitted smooth `C1` highlight compression shoulder.
    pub highlight_compression: HighlightCompression,
    /// Target `OKLab` [`LookProfile`] extracted from the reference target(s).
    pub target_look: LookProfile,
    /// Headroom statistics of the reference linear source input(s).
    pub reference_source_headroom: HeadroomStats,
    /// Headroom statistics of the reference target image(s).
    pub target_headroom: HeadroomStats,
}

impl RawEditStage {
    /// Validate all nested Stage 2 fields.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.target_highlight_ceiling.is_finite()
            || !(0.1..=1.0).contains(&self.target_highlight_ceiling)
        {
            return Err(ImgError::malformed(
                "RawEditStage.target_highlight_ceiling must be finite in [0.1, 1.0]",
                None,
            ));
        }
        self.edit_delta.validate()?;
        self.highlight_compression.validate()?;
        self.target_look.validate()?;
        self.reference_source_headroom.validate()?;
        self.target_headroom.validate()
    }
}

/// How Stage 2 adapts to a new target image's measured headroom at apply time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveApplyMode {
    /// Replay the exact fitted `edit_delta` and `highlight_compression` without
    /// per-image adaptation (ideal for calibrated multi-EV / fixed film-sim use).
    Static,
    /// Keep the fitted exposure and shadows, but actively compress highlights
    /// exceeding `target_highlight_ceiling` using the target image's headroom.
    HighlightsOnly,
    /// Adaptively normalize exposure and shadows toward the reference envelope
    /// AND actively compress hot highlights into `target_highlight_ceiling`.
    #[default]
    SceneAdaptive,
}

/// Options controlling [`apply_look_stages_rgba_f32`] and RAW style application.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StyleApplyOptions {
    /// Optional override for the profile's default [`AdaptiveApplyMode`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<AdaptiveApplyMode>,
    /// Exposure adaptation blend in `[0.0, 1.0]` (used in `SceneAdaptive`, default `0.75`).
    pub exposure_adapt_strength: f32,
    /// Maximum adaptive exposure shift in stops (`[0.0, 6.0]`, default `2.5`).
    pub max_adaptive_ev: f32,
    /// Shadow-lift adaptation blend in `[0.0, 1.0]` (used in `SceneAdaptive`, default `0.5`).
    pub shadow_adapt_strength: f32,
    /// Highlight-shoulder adaptation strength in `[0.0, 1.0]` (default `1.0`).
    pub highlight_adapt_strength: f32,
    /// Clipping threshold used for input/output [`HeadroomStats`] (default `0.995`).
    pub clip_threshold: f32,
}

impl Default for StyleApplyOptions {
    fn default() -> Self {
        Self {
            mode: None,
            exposure_adapt_strength: 0.75,
            max_adaptive_ev: 2.5,
            shadow_adapt_strength: 0.5,
            highlight_adapt_strength: 1.0,
            clip_threshold: DEFAULT_CLIP_THRESHOLD,
        }
    }
}

impl StyleApplyOptions {
    /// Construct options pinning a specific [`AdaptiveApplyMode`].
    #[inline]
    pub fn with_mode(mode: AdaptiveApplyMode) -> Self {
        Self {
            mode: Some(mode),
            ..Self::default()
        }
    }

    /// Validate option bounds.
    pub fn validate(&self) -> ImgResult<()> {
        for (name, v) in [
            ("exposure_adapt_strength", self.exposure_adapt_strength),
            ("shadow_adapt_strength", self.shadow_adapt_strength),
            ("highlight_adapt_strength", self.highlight_adapt_strength),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("StyleApplyOptions.{name} must be finite in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        if !self.max_adaptive_ev.is_finite() || !(0.0..=6.0).contains(&self.max_adaptive_ev) {
            return Err(ImgError::malformed(
                "StyleApplyOptions.max_adaptive_ev must be finite in [0.0, 6.0]",
                None,
            ));
        }
        if !self.clip_threshold.is_finite()
            || self.clip_threshold <= 0.0
            || self.clip_threshold > MAX_LINEAR_SRC
        {
            return Err(ImgError::malformed(
                "StyleApplyOptions.clip_threshold must be finite in (0, 64]",
                None,
            ));
        }
        Ok(())
    }
}

/// Diagnostics returned after applying Stage 2 + Stage 4 to an image.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookApplyReport {
    pub mode: AdaptiveApplyMode,
    pub adaptive_ev_offset: f32,
    pub source_headroom: HeadroomStats,
    pub applied_edit_delta: EditDelta,
    pub applied_highlight_compression: HighlightCompression,
    pub output_headroom: HeadroomStats,
}

// ============================================================================
// Stage 4 (T2): Monotonic 1D Tone Curve & Regularized Residual 3D CubeLut
// ============================================================================

/// Monotonic 1D tone curve over `[0.0, 1.0]` with strictly increasing `x` and
/// non-decreasing `y` in `[0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToneCurve1D {
    /// Working color encoding in which `points` are evaluated.
    #[serde(default)]
    pub color_space: LutColorSpace,
    /// Control points `[x, y]` (`2..=MAX_TONE_CURVE_KNOTS`).
    pub points: Vec<[f32; 2]>,
}

impl ToneCurve1D {
    /// Construct a 2-point identity tone curve in `color_space`.
    pub fn identity(color_space: LutColorSpace) -> Self {
        Self {
            color_space,
            points: vec![[0.0, 0.0], [1.0, 1.0]],
        }
    }

    /// Validate point count, `[0, 1]` bounds, strict `x` order, and monotonic `y`.
    pub fn validate(&self) -> ImgResult<()> {
        let n = self.points.len();
        if !(2..=MAX_TONE_CURVE_KNOTS).contains(&n) {
            return Err(ImgError::malformed_bounds(
                "ToneCurve1D point count out of range",
                None,
                MAX_TONE_CURVE_KNOTS as u64,
                n as u64,
            ));
        }
        let mut prev: Option<[f32; 2]> = None;
        for (i, &[x, y]) in self.points.iter().enumerate() {
            if !x.is_finite()
                || !y.is_finite()
                || !(0.0..=1.0).contains(&x)
                || !(0.0..=1.0).contains(&y)
            {
                return Err(ImgError::malformed(
                    format!("ToneCurve1D point {i} must be finite in [0, 1]"),
                    None,
                ));
            }
            if let Some([px, py]) = prev {
                if x <= px {
                    return Err(ImgError::malformed(
                        format!("ToneCurve1D x must be strictly increasing at index {i}"),
                        None,
                    ));
                }
                if y + 1.0e-7 < py {
                    return Err(ImgError::malformed(
                        format!("ToneCurve1D y must be non-decreasing at index {i}"),
                        None,
                    ));
                }
            }
            prev = Some([x, y]);
        }
        Ok(())
    }

    /// Evaluate the curve on a single scalar in `self.color_space` via linear
    /// interpolation, clamping inputs to `[0, 1]`.
    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        let v = if x.is_finite() {
            x.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pts = &self.points;
        let n = pts.len();
        if n < 2 {
            return v;
        }
        if v <= pts[0][0] {
            return pts[0][1];
        }
        if v >= pts[n - 1][0] {
            return pts[n - 1][1];
        }
        let idx = pts.partition_point(|p| p[0] <= v).clamp(1, n - 1);
        let [x0, y0] = pts[idx - 1];
        let [x1, y1] = pts[idx];
        let span = x1 - x0;
        if span <= 0.0 {
            return y0;
        }
        let t = ((v - x0) / span).clamp(0.0, 1.0);
        y0 * (1.0 - t) + y1 * t
    }

    /// Export this curve as a uniform 1D [`CubeLut`] of `size` entries under `budget`.
    pub fn to_cube_lut_1d(&self, size: usize, budget: &ResourceBudget) -> ImgResult<CubeLut> {
        self.validate()?;
        if size < 2 {
            return Err(ImgError::malformed(
                "ToneCurve1D::to_cube_lut_1d requires size >= 2",
                None,
            ));
        }
        let mut entries = try_alloc_cap::<[f32; 3]>(size, budget)?;
        let inv = 1.0 / ((size - 1) as f64);
        for i in 0..size {
            let y = self.eval(((i as f64) * inv) as f32);
            entries.push([y, y, y]);
        }
        Ok(CubeLut::from_1d(size, [0.0; 3], [1.0; 3], entries, budget)?
            .with_color_space(Some(self.color_space)))
    }
}

/// Stage 4 of the 6-stage sequential-peel style pipeline: monotonic 1D tone
/// curve plus metadata/reference for the residual 3D [`CubeLut`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorGradeStage {
    /// Axis size of the fitted residual 3D LUT (`17..=65`).
    pub lut_size: usize,
    /// Working color encoding of the residual 3D LUT.
    #[serde(default)]
    pub lut_color_space: LutColorSpace,
    /// Fraction of finest-level 3D LUT lattice nodes touched by training data.
    pub covered_cell_fraction: f32,
    /// Number of valid paired samples used to fit Stage 4.
    pub sample_count: u64,
    /// Monotonic 1D tone curve applied before the residual 3D LUT.
    pub tone_curve: ToneCurve1D,
    /// Optional reference to the residual 3D `.cube` LUT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_lut: Option<CreativeLutRef>,
}

impl ColorGradeStage {
    /// Validate Stage 4 metadata and tone curve.
    pub fn validate(&self) -> ImgResult<()> {
        if !(MIN_FIT_LUT_SIZE..=MAX_FIT_LUT_SIZE).contains(&self.lut_size) {
            return Err(ImgError::malformed(
                format!(
                    "ColorGradeStage.lut_size must lie in {MIN_FIT_LUT_SIZE}..={MAX_FIT_LUT_SIZE}"
                ),
                None,
            ));
        }
        if !self.covered_cell_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.covered_cell_fraction)
        {
            return Err(ImgError::malformed(
                "ColorGradeStage.covered_cell_fraction must be finite in [0.0, 1.0]",
                None,
            ));
        }
        self.tone_curve.validate()?;
        if let Some(ref r) = self.residual_lut {
            r.validate()?;
        }
        Ok(())
    }
}

/// One aligned `(source, target)` `RGBA_F32` frame pair for [`fit_look_from_pairs`].
#[derive(Debug, Clone, Copy)]
pub struct AlignedImagePair<'a> {
    pub width: u32,
    pub height: u32,
    /// Linear sRGB source image (e.g. developed RAW with `clamp_output = false`).
    pub source_linear: &'a [[f32; 4]],
    /// Target image (e.g. decoded reference JPEG) in `target_color_space`.
    pub target: &'a [[f32; 4]],
    /// Encoding of `target`.
    pub target_color_space: LutColorSpace,
}

/// Options controlling [`fit_look_from_patches`] and [`fit_look_from_pairs`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookFitOptions {
    /// Residual 3D LUT axis size (`17..=65`, default `33`).
    pub lut_size: usize,
    /// Working color encoding for Stage 4 tone curve & 3D LUT (default `Srgb`).
    pub color_space: LutColorSpace,
    /// Fit low-DOF Stage 2 parametric [`EditDelta`] and [`HighlightCompression`]
    /// before Stage 4 (default `true`).
    pub fit_parametric: bool,
    /// 3D graph-Laplacian smoothness weight (`[0.0, 100.0]`, default `0.25`).
    pub smoothness: f64,
    /// Identity-pull regularization weight on the 3D LUT residual
    /// (`[1e-6, 100.0]`, default `0.01`). Higher values pull unseen hues back
    /// to the parametric + tone-curve baseline more rapidly.
    pub identity_weight: f64,
    /// Enforce per-channel same-axis monotonicity (`∂C_out/∂C_in >= 0`) on the
    /// fitted 3D LUT via PAVA (default `true`).
    pub enforce_monotonic: bool,
    /// Uniform knot count for the fitted [`ToneCurve1D`] (`9..=257`, default `33`).
    pub tone_curve_knots: usize,
    /// Minimum valid finite paired samples required (`>= 1`, default `8`).
    pub min_samples: usize,
    /// Maximum deterministically sampled pixels retained per frame pair.
    pub max_samples_per_pair: usize,
    /// Clipping threshold recorded in [`HeadroomStats`] (default `0.995`).
    pub clip_threshold: f32,
}

impl Default for LookFitOptions {
    fn default() -> Self {
        Self {
            lut_size: DEFAULT_FIT_LUT_SIZE,
            color_space: LutColorSpace::Srgb,
            fit_parametric: true,
            smoothness: 0.25,
            identity_weight: 0.01,
            enforce_monotonic: true,
            tone_curve_knots: 33,
            min_samples: 8,
            max_samples_per_pair: 131_072,
            clip_threshold: DEFAULT_CLIP_THRESHOLD,
        }
    }
}

impl LookFitOptions {
    /// Preset tuned for a single `(RAW, JPEG)` reference pair: stronger
    /// smoothness and identity pull so unseen hues fall back cleanly to the
    /// parametric Stage 2 + 1D tone-curve transform without banding.
    pub fn single_pair() -> Self {
        Self {
            smoothness: 0.6,
            identity_weight: 0.08,
            ..Self::default()
        }
    }

    /// Preset tuned for multi-pair, multi-EV, or color-cube sweeps with broad
    /// gamut coverage.
    pub fn multi_pair() -> Self {
        Self {
            smoothness: 0.15,
            identity_weight: 0.000_5,
            ..Self::default()
        }
    }

    /// Validate all solver options.
    pub fn validate(&self) -> ImgResult<()> {
        if !(MIN_FIT_LUT_SIZE..=MAX_FIT_LUT_SIZE).contains(&self.lut_size) {
            return Err(ImgError::malformed(
                format!(
                    "LookFitOptions.lut_size must lie in {MIN_FIT_LUT_SIZE}..={MAX_FIT_LUT_SIZE}"
                ),
                None,
            ));
        }
        if !self.smoothness.is_finite() || !(0.0..=100.0).contains(&self.smoothness) {
            return Err(ImgError::malformed(
                "LookFitOptions.smoothness must be finite in [0.0, 100.0]",
                None,
            ));
        }
        if !self.identity_weight.is_finite() || !(1.0e-6..=100.0).contains(&self.identity_weight) {
            return Err(ImgError::malformed(
                "LookFitOptions.identity_weight must be finite in [1e-6, 100.0]",
                None,
            ));
        }
        if !(MIN_TONE_CURVE_KNOTS..=MAX_TONE_CURVE_KNOTS).contains(&self.tone_curve_knots) {
            return Err(ImgError::malformed(
                format!(
                    "LookFitOptions.tone_curve_knots must lie in {MIN_TONE_CURVE_KNOTS}..={MAX_TONE_CURVE_KNOTS}"
                ),
                None,
            ));
        }
        if self.min_samples == 0 || self.min_samples > MAX_TOTAL_FIT_SAMPLES {
            return Err(ImgError::malformed(
                format!("LookFitOptions.min_samples must lie in 1..={MAX_TOTAL_FIT_SAMPLES}"),
                None,
            ));
        }
        if self.max_samples_per_pair == 0 || self.max_samples_per_pair > MAX_TOTAL_FIT_SAMPLES {
            return Err(ImgError::malformed(
                format!(
                    "LookFitOptions.max_samples_per_pair must lie in 1..={MAX_TOTAL_FIT_SAMPLES}"
                ),
                None,
            ));
        }
        if !self.clip_threshold.is_finite()
            || self.clip_threshold <= 0.0
            || self.clip_threshold > MAX_LINEAR_SRC
        {
            return Err(ImgError::malformed(
                "LookFitOptions.clip_threshold must be finite in (0, 64]",
                None,
            ));
        }
        Ok(())
    }
}

/// Fitted Stage 2 + Stage 4 look returned by [`fit_look_from_patches`] and
/// [`fit_look_from_pairs`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedLook {
    pub raw_edit: RawEditStage,
    pub color_grade: ColorGradeStage,
    /// Smoothly identity-regularized Stage 4b residual 3D [`CubeLut`].
    pub residual_lut: CubeLut,
}

impl FittedLook {
    /// Bake static Stage 2 + Stage 4a tone curve + Stage 4b residual LUT into a
    /// single standalone 3D [`CubeLut`] over `[0, 1]^3` in
    /// `self.color_grade.lut_color_space`.
    pub fn bake_combined_lut(&self, size: usize, budget: &ResourceBudget) -> ImgResult<CubeLut> {
        bake_combined_look_lut(
            &self.raw_edit,
            &self.color_grade,
            &self.residual_lut,
            size,
            budget,
        )
    }
}

/// Bake static Stage 2 + Stage 4 (`tone_curve` + `residual_lut`) into a single
/// standalone 3D [`CubeLut`] over `[0, 1]^3` in `color_grade.lut_color_space`.
pub fn bake_combined_look_lut(
    raw_edit: &RawEditStage,
    color_grade: &ColorGradeStage,
    residual_lut: &CubeLut,
    size: usize,
    budget: &ResourceBudget,
) -> ImgResult<CubeLut> {
    budget.validate()?;
    raw_edit.validate()?;
    color_grade.validate()?;
    if !(MIN_FIT_LUT_SIZE..=MAX_FIT_LUT_SIZE).contains(&size) {
        return Err(ImgError::malformed(
            format!("baked LUT size must lie in {MIN_FIT_LUT_SIZE}..={MAX_FIT_LUT_SIZE}"),
            None,
        ));
    }
    let count = size * size * size;
    let mut entries = try_alloc_cap::<[f32; 3]>(count, budget)?;
    let cs = color_grade.lut_color_space;
    let lut_opts = color_grade
        .residual_lut
        .map(CreativeLutRef::to_apply_options)
        .unwrap_or(LutApplyOptions {
            interpolation: ClutInterpolation::Tetrahedral,
            color_space: cs,
            strength: 1.0,
        });
    let ev = raw_edit.edit_delta.ev_delta.exp2();
    let wb = wb_gains(
        raw_edit.edit_delta.wb_temp_delta,
        raw_edit.edit_delta.wb_tint_delta,
    );
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    let inv = 1.0 / ((size - 1) as f64);

    for ib in 0..size {
        let bf = ((ib as f64) * inv) as f32;
        for ig in 0..size {
            let gf = ((ig as f64) * inv) as f32;
            for ir in 0..size {
                let rf = ((ir as f64) * inv) as f32;
                let lin_in = decode_rgb([rf, gf, bf], cs);
                let s2 = raw_edit.highlight_compression.apply_rgb(apply_delta_pixel(
                    lin_in,
                    gains,
                    &raw_edit.edit_delta,
                ));
                let lin_out =
                    apply_stage4_pixel(s2, &color_grade.tone_curve, Some((residual_lut, lut_opts)));
                let enc = encode_rgb(lin_out, cs);
                entries.push([
                    enc[0].clamp(0.0, 1.0),
                    enc[1].clamp(0.0, 1.0),
                    enc[2].clamp(0.0, 1.0),
                ]);
            }
        }
    }
    Ok(CubeLut::from_3d(size, [0.0; 3], [1.0; 3], entries, budget)?.with_color_space(Some(cs)))
}

#[inline]
fn apply_tone_curve_linear(lin: [f32; 3], curve: &ToneCurve1D) -> [f32; 3] {
    let enc = encode_rgb(
        [
            lin[0].clamp(0.0, 1.0),
            lin[1].clamp(0.0, 1.0),
            lin[2].clamp(0.0, 1.0),
        ],
        curve.color_space,
    );
    let mapped = [curve.eval(enc[0]), curve.eval(enc[1]), curve.eval(enc[2])];
    decode_rgb(mapped, curve.color_space)
}

#[inline]
fn apply_stage4_pixel(
    lin: [f32; 3],
    curve: &ToneCurve1D,
    lut: Option<(&CubeLut, LutApplyOptions)>,
) -> [f32; 3] {
    let clamped = [
        lin[0].clamp(0.0, 1.0),
        lin[1].clamp(0.0, 1.0),
        lin[2].clamp(0.0, 1.0),
    ];
    let Some((lut, opts)) = lut else {
        let out = apply_tone_curve_linear(clamped, curve);
        return [
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
        ];
    };
    if curve.color_space == opts.color_space && opts.strength == 1.0 {
        let enc = encode_rgb(clamped, curve.color_space);
        let tc = [curve.eval(enc[0]), curve.eval(enc[1]), curve.eval(enc[2])];
        let mapped = lut.eval_rgb(tc, opts.interpolation);
        let out = decode_rgb(mapped, opts.color_space);
        [
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
        ]
    } else {
        let tc_lin = apply_tone_curve_linear(clamped, curve);
        let out = lut.eval_rgb_with_opts_unchecked(tc_lin, opts);
        [
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
        ]
    }
}

fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        if !best.is_finite() || best < 1.0e-12 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv = 1.0 / a[col][col];
        for cell in a[col].iter_mut().skip(col) {
            *cell *= inv;
        }
        b[col] *= inv;
        let piv_row = a[col];
        let piv_b = b[col];
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            for (dst, &pv) in a[r][col..].iter_mut().zip(&piv_row[col..]) {
                *dst -= f * pv;
            }
            b[r] -= f * piv_b;
        }
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

#[inline]
fn oklab_shape_basis(l_in: f64) -> [f64; 4] {
    let l = l_in.max(0.0);
    let u = l.min(1.0);
    let om = 1.0 - u;
    let w_black = om * om * om;
    let w_shadow = 9.481_482 * u * om * om * om;
    let w_hl = if l <= 1.0 {
        u * u * u * (1.0 - 0.5 * u) * 2.0
    } else {
        1.0
    };
    let w_contrast = (u - 0.5) * 4.0 * u * om;
    [w_black, w_shadow, -w_hl, w_contrast]
}

fn shape_is_monotonic(c: [f64; 4]) -> bool {
    let mut prev = -1.0f64;
    for i in 0..=64 {
        let l = (i as f64) / 64.0;
        let b = oklab_shape_basis(l);
        let y = (l + c[0] * b[0] + c[1] * b[1] + c[2] * b[2] + c[3] * b[3]).max(0.0);
        if y + 1.0e-7 < prev {
            return false;
        }
        prev = y;
    }
    true
}

fn fit_parametric_edit(
    samples: &[([f32; 3], [f32; 3])],
    target_ceiling: f32,
    budget: &ResourceBudget,
) -> ImgResult<(EditDelta, HighlightCompression)> {
    // 1. WB temp/tint from paired low-chroma midtone samples.
    let mut lr_sum = 0.0f64;
    let mut lg_sum = 0.0f64;
    let mut lb_sum = 0.0f64;
    let mut n_neut = 0.0f64;
    for &(s, t) in samples {
        let sy = rec709_luma(s);
        let ty = rec709_luma(t);
        if !(0.02..=0.85).contains(&sy) || !(0.02..=0.90).contains(&ty) {
            continue;
        }
        if s[0] <= 1.0e-4
            || s[1] <= 1.0e-4
            || s[2] <= 1.0e-4
            || t[0] <= 1.0e-4
            || t[1] <= 1.0e-4
            || t[2] <= 1.0e-4
        {
            continue;
        }
        let slab = linear_srgb_to_oklab(s);
        let sc = (slab[1] * slab[1] + slab[2] * slab[2]).sqrt();
        if sc <= 0.08 {
            let w = f64::from(1.0 - sc / 0.08);
            lr_sum += w * (f64::from(t[0]) / f64::from(s[0])).log2();
            lg_sum += w * (f64::from(t[1]) / f64::from(s[1])).log2();
            lb_sum += w * (f64::from(t[2]) / f64::from(s[2])).log2();
            n_neut += w;
        }
    }
    let (wb_temp_delta, wb_tint_delta) = if n_neut > 1.0e-6 {
        let lr = lr_sum / n_neut;
        let lg = lg_sum / n_neut;
        let lb = lb_sum / n_neut;
        let conf = n_neut / (n_neut + 4.0);
        let t_stop = 0.5 * (lr - lb) * conf;
        let m_stop = (0.5 * (lr + lb) - lg) * conf;
        (
            (t_stop / 0.000_25).clamp(-2_000.0, 2_000.0) as f32,
            (m_stop / 0.006).clamp(-50.0, 50.0) as f32,
        )
    } else {
        (0.0, 0.0)
    };
    let wb = wb_gains(wb_temp_delta, wb_tint_delta);

    // 2. Median log2 exposure shift on midtones (bounded scratch).
    let ev_stride = samples.len().div_ceil(MAX_HEADROOM_SAMPLES).max(1);
    let mut ev_ratios = try_alloc_cap::<f32>(samples.len().div_ceil(ev_stride), budget)?;
    for &(s, t) in samples.iter().step_by(ev_stride) {
        let sy = rec709_luma([s[0] * wb[0], s[1] * wb[1], s[2] * wb[2]]);
        let ty = rec709_luma(t);
        if (0.02..=0.70).contains(&sy) && (0.02..=0.85).contains(&ty) {
            ev_ratios.push((ty / sy).log2());
        }
    }
    let ev_delta = if ev_ratios.len() >= 4 {
        ev_ratios.sort_unstable_by(f32::total_cmp);
        sorted_quantile(&ev_ratios, 0.5).clamp(-2.5, 2.5)
    } else {
        0.0
    };
    drop(ev_ratios);

    // 3. 4x4 ridge regression for OKLab lightness shaping + paired chroma scale.
    let ev = ev_delta.exp2();
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    let mut ata = [[0.0f64; 4]; 4];
    let mut atb = [0.0f64; 4];
    let mut l_cnt = 0.0f64;
    let mut cs_ct = 0.0f64;
    let mut cs_cs = 0.0f64;
    for &(s, t) in samples {
        let slab = linear_srgb_to_oklab([s[0] * gains[0], s[1] * gains[1], s[2] * gains[2]]);
        let tlab = linear_srgb_to_oklab(t);
        if slab[0] <= 1.05 {
            let basis = oklab_shape_basis(f64::from(slab[0]));
            let diff = f64::from(tlab[0] - slab[0]);
            for i in 0..4 {
                for j in 0..4 {
                    ata[i][j] += basis[i] * basis[j];
                }
                atb[i] += basis[i] * diff;
            }
            l_cnt += 1.0;
        }
        if (0.1..=0.9).contains(&slab[0]) {
            let cs = f64::from((slab[1] * slab[1] + slab[2] * slab[2]).sqrt());
            let ct = f64::from((tlab[1] * tlab[1] + tlab[2] * tlab[2]).sqrt());
            if cs >= 0.02 {
                cs_ct += cs * ct;
                cs_cs += cs * cs;
            }
        }
    }
    let mut shape = [0.0f64; 4];
    if l_cnt >= 4.0 {
        let reg = (0.02 * l_cnt).max(0.5);
        for (i, row) in ata.iter_mut().enumerate() {
            row[i] += reg;
        }
        if let Some(sol) = solve_4x4(ata, atb) {
            shape = [
                sol[0].clamp(-0.12, 0.15),
                sol[1].clamp(-0.20, 0.20),
                sol[2].clamp(-0.20, 0.25),
                sol[3].clamp(-0.40, 0.40),
            ];
            let mut shrink = 0;
            while !shape_is_monotonic(shape) && shrink < 16 {
                for v in &mut shape {
                    *v *= 0.8;
                }
                shrink += 1;
            }
            if !shape_is_monotonic(shape) {
                shape = [0.0; 4];
            }
        }
    }
    let c_reg = (0.002 * (samples.len() as f64)).max(0.05);
    let chroma_scale = (((cs_ct + c_reg) / (cs_cs + c_reg)) as f32).clamp(0.5, 1.6);

    let delta = EditDelta {
        ev_delta,
        wb_temp_delta,
        wb_tint_delta,
        black_lift: shape[0] as f32,
        shadow_lift: shape[1] as f32,
        highlight_protect: shape[2] as f32,
        contrast_delta: shape[3] as f32,
        chroma_scale,
    };

    // 4. Fit C1 highlight compression shoulder on bright post-edit samples.
    let ceiling = target_ceiling.clamp(0.25, 1.0);
    let hl_stride = samples.len().div_ceil(8_192).max(1);
    let mut bright =
        try_alloc_cap::<([f32; 3], [f32; 3])>(samples.len().div_ceil(hl_stride), budget)?;
    let mut has_excess = false;
    let thresh = 0.4 * ceiling;
    for &(s, t) in samples.iter().step_by(hl_stride) {
        let pe = apply_delta_pixel(s, gains, &delta);
        let pk = pe[0].max(pe[1]).max(pe[2]);
        if pk > ceiling + 0.01 || pk > 1.0 {
            has_excess = true;
        }
        if pk > thresh {
            bright.push((pe, t));
        }
    }

    let hc = if has_excess && !bright.is_empty() {
        let mut best_hc = HighlightCompression {
            knee: (0.72 * ceiling).clamp(0.05, ceiling - 0.02),
            ceiling,
            rolloff: 1.0,
            chroma_preserve: 0.65,
        };
        let mut best_err = f64::MAX;
        for kf in [0.45f32, 0.55, 0.65, 0.75, 0.85, 0.92] {
            let knee = (kf * ceiling).clamp(0.05, ceiling - 0.02);
            for rolloff in [0.75f32, 1.0, 1.5, 2.5] {
                let cand = HighlightCompression {
                    knee,
                    ceiling,
                    rolloff,
                    chroma_preserve: 0.65,
                };
                let mut err = 0.0f64;
                for &(pe, t) in &bright {
                    let c = cand.apply_rgb(pe);
                    for k in 0..3 {
                        let d = f64::from(c[k] - t[k]);
                        err += d * d;
                    }
                }
                if err < best_err {
                    best_err = err;
                    best_hc = cand;
                }
            }
        }
        best_hc
    } else {
        HighlightCompression {
            knee: (0.75 * ceiling).clamp(0.05, ceiling),
            ceiling,
            rolloff: 0.0,
            chroma_preserve: 0.65,
        }
    };

    Ok((delta, hc))
}

/// Weighted Pool Adjacent Violators Algorithm (isotonic non-decreasing fit).
fn pava_nondecreasing(vals: &mut [f64], weights: &[f64]) {
    let n = vals.len();
    if n <= 1 {
        return;
    }
    let mut blocks: Vec<(usize, f64, f64)> = Vec::with_capacity(n); // (len, w_sum, wy_sum)
    for (&v, &w) in vals.iter().zip(weights.iter()) {
        let wt = w.max(1.0e-12);
        blocks.push((1, wt, wt * v));
        while blocks.len() >= 2 {
            let m = blocks.len();
            let (l1, w1, s1) = blocks[m - 2];
            let (l2, w2, s2) = blocks[m - 1];
            if s1 / w1 <= s2 / w2 {
                break;
            }
            blocks[m - 2] = (l1 + l2, w1 + w2, s1 + s2);
            blocks.pop();
        }
    }
    let mut idx = 0;
    for (len, w, s) in blocks {
        let avg = s / w;
        for slot in &mut vals[idx..idx + len] {
            *slot = avg;
        }
        idx += len;
    }
}

/// Unweighted fixed-stack PAVA for a single 3D LUT scanline (`len <= MAX_FIT_LUT_SIZE`).
fn pava_line_f32(line: &mut [f32]) {
    let n = line.len();
    if n <= 1 {
        return;
    }
    let mut already_ok = true;
    for i in 1..n {
        if line[i] < line[i - 1] {
            already_ok = false;
            break;
        }
    }
    if already_ok {
        return;
    }
    let mut lens = [0usize; MAX_FIT_LUT_SIZE];
    let mut sums = [0.0f64; MAX_FIT_LUT_SIZE];
    let mut top = 0usize;
    for &v in line.iter() {
        lens[top] = 1;
        sums[top] = f64::from(v);
        top += 1;
        while top >= 2 {
            let a = sums[top - 2] / (lens[top - 2] as f64);
            let b = sums[top - 1] / (lens[top - 1] as f64);
            if a <= b {
                break;
            }
            lens[top - 2] += lens[top - 1];
            sums[top - 2] += sums[top - 1];
            top -= 1;
        }
    }
    let mut idx = 0;
    let mut prev = 0.0f32;
    for b in 0..top {
        let avg = ((sums[b] / (lens[b] as f64)) as f32)
            .clamp(0.0, 1.0)
            .max(prev);
        for slot in &mut line[idx..idx + lens[b]] {
            *slot = avg;
        }
        prev = avg;
        idx += lens[b];
    }
}

fn fit_tone_curve_1d(
    enc_pairs: &[([f32; 3], [f32; 3])],
    knots: usize,
    color_space: LutColorSpace,
    identity_weight: f64,
) -> ToneCurve1D {
    let last = knots - 1;
    let mut w_sum = vec![0.0f64; knots];
    let mut r_sum = vec![0.0f64; knots];
    for &(u, v) in enc_pairs {
        let yu = f64::from(rec709_luma(u).clamp(0.0, 1.0));
        let yv = f64::from(rec709_luma(v).clamp(0.0, 1.0));
        let chroma = f64::from(u[0].max(u[1]).max(u[2]) - u[0].min(u[1]).min(u[2]));
        let sw = 1.0 / (1.0 + 4.0 * chroma);
        let pos = yu * (last as f64);
        let i0 = (pos.floor() as usize).min(last - 1);
        let t = (pos - (i0 as f64)).clamp(0.0, 1.0);
        let d = yv - yu;
        w_sum[i0] += sw * (1.0 - t);
        r_sum[i0] += sw * (1.0 - t) * d;
        w_sum[i0 + 1] += sw * t;
        r_sum[i0 + 1] += sw * t * d;
    }

    let mut occ = 0usize;
    let mut w_tot = 0.0f64;
    for &w in &w_sum {
        if w > 1.0e-9 {
            occ += 1;
            w_tot += w;
        }
    }
    if occ == 0 {
        return ToneCurve1D::identity(color_space);
    }
    let w_mean = (w_tot / (occ as f64)).max(1.0e-9);
    let lam_s = 0.5 * ((last as f64) / 32.0);
    let lam_id = (identity_weight * 0.5).clamp(1.0e-4, 10.0);

    // Tridiagonal Thomas solve: (diag(c + lam_id) + lam_s * L_1d) r = c * d_bar.
    let mut c_wt = vec![0.0f64; knots];
    let mut diag = vec![0.0f64; knots];
    let mut rhs = vec![0.0f64; knots];
    for i in 0..knots {
        if w_sum[i] > 1.0e-9 {
            let ci = (w_sum[i] / w_mean).min(8.0);
            c_wt[i] = ci;
            rhs[i] = ci * (r_sum[i] / w_sum[i]);
        }
        let deg = if i == 0 || i == last { 1.0 } else { 2.0 };
        diag[i] = c_wt[i] + lam_id + deg * lam_s;
    }
    let mut cp = vec![0.0f64; knots];
    let mut dp = vec![0.0f64; knots];
    cp[0] = -lam_s / diag[0];
    dp[0] = rhs[0] / diag[0];
    for i in 1..knots {
        let denom = diag[i] - (-lam_s) * cp[i - 1];
        cp[i] = if i < last { -lam_s / denom } else { 0.0 };
        dp[i] = (rhs[i] - (-lam_s) * dp[i - 1]) / denom;
    }
    let mut res = vec![0.0f64; knots];
    res[last] = dp[last];
    for i in (0..last).rev() {
        res[i] = dp[i] - cp[i] * res[i + 1];
    }

    let mut ys = vec![0.0f64; knots];
    let mut pw = vec![0.0f64; knots];
    let inv = 1.0 / (last as f64);
    for i in 0..knots {
        let x = (i as f64) * inv;
        ys[i] = (x + res[i]).clamp(0.0, 1.0);
        pw[i] = c_wt[i] + lam_id;
    }
    pava_nondecreasing(&mut ys, &pw);

    let mut points = Vec::with_capacity(knots);
    let mut prev_y = 0.0f32;
    for (i, &y) in ys.iter().enumerate() {
        let x = ((i as f64) * inv) as f32;
        let yf = (y as f32).clamp(0.0, 1.0).max(prev_y);
        points.push([x, yf]);
        prev_y = yf;
    }
    ToneCurve1D {
        color_space,
        points,
    }
}

#[inline]
fn split_grid(u: f32, last: usize) -> (usize, f32) {
    let s = u.clamp(0.0, 1.0) * (last as f32);
    let i = s as usize;
    if i >= last {
        (last - 1, 1.0)
    } else {
        (i, (s - (i as f32)).clamp(0.0, 1.0))
    }
}

#[inline]
fn sample_grid_trilinear(grid: &[[f32; 3]], n: usize, u: [f32; 3]) -> [f32; 3] {
    let last = n - 1;
    let (ir, dr) = split_grid(u[0], last);
    let (ig, dg) = split_grid(u[1], last);
    let (ib, db) = split_grid(u[2], last);
    let oy = n;
    let oz = n * n;
    let base = ir + ig * oy + ib * oz;
    let c000 = grid[base];
    let c100 = grid[base + 1];
    let c010 = grid[base + oy];
    let c110 = grid[base + 1 + oy];
    let c001 = grid[base + oz];
    let c101 = grid[base + 1 + oz];
    let c011 = grid[base + oy + oz];
    let c111 = grid[base + 1 + oy + oz];
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let c00 = c000[k] * (1.0 - dr) + c100[k] * dr;
        let c10 = c010[k] * (1.0 - dr) + c110[k] * dr;
        let c01 = c001[k] * (1.0 - dr) + c101[k] * dr;
        let c11 = c011[k] * (1.0 - dr) + c111[k] * dr;
        let c0 = c00 * (1.0 - dg) + c10 * dg;
        let c1 = c01 * (1.0 - dg) + c11 * dg;
        out[k] = c0 * (1.0 - db) + c1 * db;
    }
    out
}

fn sor_sweep_3d(
    n: usize,
    c_wt: &[f32],
    rhs: &[[f32; 3]],
    delta: &mut [[f32; 3]],
    lam_s: f32,
    lam_id: f32,
    omega: f32,
) -> f32 {
    let oy = n;
    let oz = n * n;
    let last = n - 1;
    let om = 1.0 - omega;
    let mut max_diff = 0.0f32;
    for b in 0..n {
        for g in 0..n {
            let row_base = g * oy + b * oz;
            for r in 0..n {
                let idx = row_base + r;
                let mut nb = [0.0f32; 3];
                let mut deg = 0u32;
                if r > 0 {
                    let v = delta[idx - 1];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if r < last {
                    let v = delta[idx + 1];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if g > 0 {
                    let v = delta[idx - oy];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if g < last {
                    let v = delta[idx + oy];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if b > 0 {
                    let v = delta[idx - oz];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if b < last {
                    let v = delta[idx + oz];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                let inv_d = 1.0 / (c_wt[idx] + lam_id + (deg as f32) * lam_s);
                let cur = delta[idx];
                let rh = rhs[idx];
                let mut next = [0.0f32; 3];
                for k in 0..3 {
                    let gs = (rh[k] + lam_s * nb[k]) * inv_d;
                    let nv = om * cur[k] + omega * gs;
                    let diff = (nv - cur[k]).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    next[k] = nv;
                }
                delta[idx] = next;
            }
        }
    }
    max_diff
}

fn fit_look_aux_peak_bytes(lut_size: usize, sample_count: usize) -> u64 {
    let lut = lut_solver_peak_bytes(lut_size);
    let headroom = (sample_count.min(MAX_HEADROOM_SAMPLES) as u64) * 8;
    let bright = (sample_count.min(8_192) as u64) * 24;
    let look_proxy = (sample_count.min(MAX_LOOK_PROFILE_SAMPLES) as u64) * 32;
    let tone = (MAX_TONE_CURVE_KNOTS as u64) * 112;
    lut.max(headroom).max(bright).max(look_proxy).max(tone)
}

fn lut_solver_peak_bytes(lut_size: usize) -> u64 {
    let fine = (lut_size as u64) * (lut_size as u64) * (lut_size as u64);
    // `w_sum` (4) + `rhs` (12) + `delta` (12) + previous coarse grid (<= 12) = 40 B/node.
    fine * 40
}

fn fit_residual_lut_3d(
    pairs: &[([f32; 3], [f32; 3])],
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<(CubeLut, f32)> {
    let target_n = opts.lut_size;
    let mut levels = Vec::with_capacity(4);
    let mut m = 9usize;
    while m < target_n {
        levels.push(m);
        m = 2 * (m - 1) + 1;
    }
    levels.push(target_n);

    let mut prev_grid: Option<(usize, Vec<[f32; 3]>)> = None;
    let mut covered_frac = 0.0f32;

    for &n in &levels {
        let count = n * n * n;
        let last = n - 1;
        let oy = n;
        let oz = n * n;
        let mut w_sum = try_alloc_filled::<f32>(count, 0.0, budget)?;
        let mut d_sum = try_alloc_filled::<[f32; 3]>(count, [0.0; 3], budget)?;

        for &(u, v) in pairs {
            let base_r = match &prev_grid {
                Some((pn, pg)) => sample_grid_trilinear(pg, *pn, u),
                None => [0.0; 3],
            };
            let d = [
                (v[0] - u[0]) - base_r[0],
                (v[1] - u[1]) - base_r[1],
                (v[2] - u[2]) - base_r[2],
            ];
            let (ir, dr) = split_grid(u[0], last);
            let (ig, dg) = split_grid(u[1], last);
            let (ib, db) = split_grid(u[2], last);
            let base = ir + ig * oy + ib * oz;
            let (i1, i2, w0, w1, w2, w3) = tetra_weights_3d(1, oy, oz, dr, dg, db);
            for (idx, wt) in [
                (base, w0),
                (base + i1, w1),
                (base + i2, w2),
                (base + 1 + oy + oz, w3),
            ] {
                if wt > 0.0 {
                    w_sum[idx] += wt;
                    d_sum[idx][0] += wt * d[0];
                    d_sum[idx][1] += wt * d[1];
                    d_sum[idx][2] += wt * d[2];
                }
            }
        }

        let mut occ = 0usize;
        let mut w_tot = 0.0f64;
        for &w in &w_sum {
            if w > 1.0e-6 {
                occ += 1;
                w_tot += f64::from(w);
            }
        }
        if n == target_n {
            covered_frac = ((occ as f64) / (count as f64)) as f32;
        }

        let mut delta = try_alloc_filled::<[f32; 3]>(count, [0.0; 3], budget)?;
        if occ > 0 {
            let w_mean = (w_tot / (occ as f64)).max(1.0e-6) as f32;
            let mut min_d = [0.0f32; 3];
            let mut max_d = [0.0f32; 3];
            for i in 0..count {
                let w = w_sum[i];
                if w > 1.0e-6 {
                    let ci = (w / w_mean).min(8.0);
                    let inv_w = 1.0 / w;
                    let mean = [
                        d_sum[i][0] * inv_w,
                        d_sum[i][1] * inv_w,
                        d_sum[i][2] * inv_w,
                    ];
                    for k in 0..3 {
                        min_d[k] = min_d[k].min(mean[k]);
                        max_d[k] = max_d[k].max(mean[k]);
                    }
                    w_sum[i] = ci;
                    d_sum[i] = [ci * mean[0], ci * mean[1], ci * mean[2]];
                } else {
                    w_sum[i] = 0.0;
                    d_sum[i] = [0.0; 3];
                }
            }

            // Scale Laplacian & identity weights so physical correlation length
            // `h * sqrt(lam_s / lam_id)` stays invariant across grid levels.
            let scale = (last as f64) / 32.0;
            let lam_s = (opts.smoothness * scale) as f32;
            let lam_id = (opts.identity_weight / scale).max(1.0e-6) as f32;
            let max_iters = if n <= 17 { 120 } else { 90 };
            for _ in 0..max_iters {
                let diff = sor_sweep_3d(n, &w_sum, &d_sum, &mut delta, lam_s, lam_id, 1.45);
                if diff < 1.0e-5 {
                    break;
                }
            }
            // Two pure Gauss-Seidel sweeps + discrete-maximum-principle clamp
            // guarantee zero overshoot even if SOR terminates early.
            for _ in 0..2 {
                let _ = sor_sweep_3d(n, &w_sum, &d_sum, &mut delta, lam_s, lam_id, 1.0);
            }
            for cell in &mut delta {
                for k in 0..3 {
                    let v = cell[k];
                    cell[k] = if v.is_finite() {
                        v.clamp(min_d[k], max_d[k])
                    } else {
                        0.0
                    };
                }
            }
        }

        if let Some((pn, pg)) = prev_grid.take() {
            let inv = 1.0 / (last as f64);
            for b in 0..n {
                let bf = ((b as f64) * inv) as f32;
                for g in 0..n {
                    let gf = ((g as f64) * inv) as f32;
                    let row_base = g * oy + b * oz;
                    for r in 0..n {
                        let rf = ((r as f64) * inv) as f32;
                        let up = sample_grid_trilinear(&pg, pn, [rf, gf, bf]);
                        let cell = &mut delta[row_base + r];
                        cell[0] += up[0];
                        cell[1] += up[1];
                        cell[2] += up[2];
                    }
                }
            }
        }
        prev_grid = Some((n, delta));
    }

    let Some((n, mut entries)) = prev_grid else {
        return Err(ImgError::malformed(
            "residual LUT solver produced no grid",
            None,
        ));
    };
    let inv = 1.0 / ((n - 1) as f64);
    let oy = n;
    let oz = n * n;
    for b in 0..n {
        let bf = ((b as f64) * inv) as f32;
        for g in 0..n {
            let gf = ((g as f64) * inv) as f32;
            let row_base = g * oy + b * oz;
            for r in 0..n {
                let rf = ((r as f64) * inv) as f32;
                let cell = &mut entries[row_base + r];
                let r_out = (rf + cell[0]).clamp(0.0, 1.0);
                let g_out = (gf + cell[1]).clamp(0.0, 1.0);
                let b_out = (bf + cell[2]).clamp(0.0, 1.0);
                *cell = [
                    if r_out == 0.0 { 0.0 } else { r_out },
                    if g_out == 0.0 { 0.0 } else { g_out },
                    if b_out == 0.0 { 0.0 } else { b_out },
                ];
            }
        }
    }

    if opts.enforce_monotonic {
        let mut line = [0.0f32; MAX_FIT_LUT_SIZE];
        // R monotonic along r axis.
        for b in 0..n {
            for g in 0..n {
                let base = g * oy + b * oz;
                for r in 0..n {
                    line[r] = entries[base + r][0];
                }
                pava_line_f32(&mut line[..n]);
                for r in 0..n {
                    entries[base + r][0] = line[r];
                }
            }
        }
        // G monotonic along g axis.
        for b in 0..n {
            for r in 0..n {
                let base = r + b * oz;
                for g in 0..n {
                    line[g] = entries[base + g * oy][1];
                }
                pava_line_f32(&mut line[..n]);
                for g in 0..n {
                    entries[base + g * oy][1] = line[g];
                }
            }
        }
        // B monotonic along b axis.
        for g in 0..n {
            for r in 0..n {
                let base = r + g * oy;
                for b in 0..n {
                    line[b] = entries[base + b * oz][2];
                }
                pava_line_f32(&mut line[..n]);
                for b in 0..n {
                    entries[base + b * oz][2] = line[b];
                }
            }
        }
    }

    let lut = CubeLut::from_3d(n, [0.0; 3], [1.0; 3], entries, budget)?
        .with_color_space(Some(opts.color_space));
    Ok((lut, covered_frac))
}

fn fit_look_from_linear_samples(
    mut samples: Vec<([f32; 3], [f32; 3])>,
    target_look_override: Option<LookProfile>,
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<FittedLook> {
    if samples.len() < opts.min_samples {
        return Err(ImgError::malformed_bounds(
            "insufficient valid paired samples to fit look profile",
            None,
            opts.min_samples as u64,
            samples.len() as u64,
        ));
    }

    let sample_bytes = (samples.len() as u64) * 24;
    let peak_bytes = sample_bytes
        .checked_add(fit_look_aux_peak_bytes(opts.lut_size, samples.len()))
        .ok_or_else(|| ImgError::overflow("fit_look_peak_bytes", None, None))?;
    budget.check_alloc_bytes(peak_bytes)?;

    let src_headroom = measure_headroom_iter(
        samples.len(),
        samples.iter().map(|p| p.0),
        opts.clip_threshold,
        budget,
    )?;
    let tgt_headroom = measure_headroom_iter(
        samples.len(),
        samples.iter().map(|p| p.1),
        opts.clip_threshold,
        budget,
    )?;

    let lut_ref = CreativeLutRef {
        digest: None,
        color_space: opts.color_space,
        interpolation: ClutInterpolation::Tetrahedral,
        strength: 1.0,
    };

    let target_look = match target_look_override {
        Some(lp) => lp,
        None => {
            let stride = samples.len().div_ceil(MAX_LOOK_PROFILE_SAMPLES).max(1);
            let cap = samples.len().div_ceil(stride);
            budget.check_alloc_bytes(sample_bytes.saturating_add((cap as u64) * 32))?;
            let mut proxy = try_alloc_cap::<[f32; 3]>(cap, budget)?;
            for &(_, t) in samples.iter().step_by(stride) {
                proxy.push(t);
            }
            look_profile_from_rgb_samples(&proxy)
        }
    }
    .with_creative_lut(Some(lut_ref));

    let target_ceiling = tgt_headroom.peak_p999.clamp(0.25, 1.0);
    let (edit_delta, highlight_compression) = if opts.fit_parametric {
        fit_parametric_edit(&samples, target_ceiling, budget)?
    } else {
        (
            EditDelta::identity(),
            HighlightCompression {
                knee: (0.75 * target_ceiling).clamp(0.05, target_ceiling),
                ceiling: target_ceiling,
                rolloff: 0.0,
                chroma_preserve: 0.65,
            },
        )
    };

    // Peel Stage 2 in place and convert both sides into Stage 4 working space.
    let ev = edit_delta.ev_delta.exp2();
    let wb = wb_gains(edit_delta.wb_temp_delta, edit_delta.wb_tint_delta);
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    for (s, t) in &mut samples {
        let s2 = highlight_compression.apply_rgb(apply_delta_pixel(*s, gains, &edit_delta));
        let se = encode_rgb(
            [
                s2[0].clamp(0.0, 1.0),
                s2[1].clamp(0.0, 1.0),
                s2[2].clamp(0.0, 1.0),
            ],
            opts.color_space,
        );
        let te = encode_rgb(*t, opts.color_space);
        *s = [
            se[0].clamp(0.0, 1.0),
            se[1].clamp(0.0, 1.0),
            se[2].clamp(0.0, 1.0),
        ];
        *t = [
            te[0].clamp(0.0, 1.0),
            te[1].clamp(0.0, 1.0),
            te[2].clamp(0.0, 1.0),
        ];
    }

    // Peel Stage 4a: monotonic 1D tone curve.
    let tone_curve = fit_tone_curve_1d(
        &samples,
        opts.tone_curve_knots,
        opts.color_space,
        opts.identity_weight,
    );
    for (s, _) in &mut samples {
        *s = [
            tone_curve.eval(s[0]),
            tone_curve.eval(s[1]),
            tone_curve.eval(s[2]),
        ];
    }

    // Fit Stage 4b: coarse-to-fine regularized residual 3D CubeLut.
    let sample_count = samples.len() as u64;
    let (residual_lut, covered_cell_fraction) = fit_residual_lut_3d(&samples, opts, budget)?;

    let raw_edit = RawEditStage {
        target_highlight_ceiling: target_ceiling,
        edit_delta,
        highlight_compression,
        target_look,
        reference_source_headroom: src_headroom,
        target_headroom: tgt_headroom,
    };
    let color_grade = ColorGradeStage {
        lut_size: opts.lut_size,
        lut_color_space: opts.color_space,
        covered_cell_fraction,
        sample_count,
        tone_curve,
        residual_lut: Some(lut_ref),
    };
    raw_edit.validate()?;
    color_grade.validate()?;

    Ok(FittedLook {
        raw_edit,
        color_grade,
        residual_lut,
    })
}

#[inline]
fn sanitize_fit_pair(
    src_lin: [f32; 3],
    tgt: [f32; 3],
    tgt_cs: LutColorSpace,
) -> Option<([f32; 3], [f32; 3])> {
    if src_lin.iter().any(|v| !v.is_finite()) || tgt.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let s = [
        src_lin[0].clamp(0.0, MAX_LINEAR_SRC),
        src_lin[1].clamp(0.0, MAX_LINEAR_SRC),
        src_lin[2].clamp(0.0, MAX_LINEAR_SRC),
    ];
    let td = decode_rgb(
        [
            tgt[0].clamp(0.0, 1.0),
            tgt[1].clamp(0.0, 1.0),
            tgt[2].clamp(0.0, 1.0),
        ],
        tgt_cs,
    );
    let t = [
        td[0].clamp(0.0, 1.0),
        td[1].clamp(0.0, 1.0),
        td[2].clamp(0.0, 1.0),
    ];
    Some((s, t))
}

/// Fit a factored Stage 2 + Stage 4 look from paired linear-sRGB source patches
/// and target RGB patches (e.g. chart sweeps or color-cube samples).
pub fn fit_look_from_patches(
    source_linear: &[[f32; 3]],
    target: &[[f32; 3]],
    target_color_space: LutColorSpace,
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<FittedLook> {
    budget.validate()?;
    opts.validate()?;
    if source_linear.len() != target.len() {
        return Err(ImgError::malformed_bounds(
            "fit_look_from_patches source and target lengths differ",
            None,
            target.len() as u64,
            source_linear.len() as u64,
        ));
    }
    if source_linear.len() < opts.min_samples {
        return Err(ImgError::malformed_bounds(
            "insufficient paired patches to fit look profile",
            None,
            opts.min_samples as u64,
            source_linear.len() as u64,
        ));
    }
    let stride = source_linear.len().div_ceil(MAX_TOTAL_FIT_SAMPLES).max(1);
    let cap = source_linear.len().div_ceil(stride);
    let peak = (cap as u64)
        .checked_mul(24)
        .and_then(|b| b.checked_add(fit_look_aux_peak_bytes(opts.lut_size, cap)))
        .ok_or_else(|| ImgError::overflow("fit_look_patch_bytes", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let mut samples = try_alloc_cap::<([f32; 3], [f32; 3])>(cap, budget)?;
    for (&s, &t) in source_linear.iter().zip(target.iter()).step_by(stride) {
        if let Some(pair) = sanitize_fit_pair(s, t, target_color_space) {
            samples.push(pair);
        }
    }
    fit_look_from_linear_samples(samples, None, opts, budget)
}

/// Fit a factored Stage 2 + Stage 4 look from `1` or more aligned
/// `(source_linear, target)` `RGBA_F32` image pairs (single-pair reference,
/// multi-EV sweep, or color-cube captures).
pub fn fit_look_from_pairs(
    pairs: &[AlignedImagePair<'_>],
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<FittedLook> {
    budget.validate()?;
    opts.validate()?;
    if pairs.is_empty() {
        return Err(ImgError::malformed(
            "fit_look_from_pairs requires at least one image pair",
            None,
        ));
    }
    let per_pair_cap = opts
        .max_samples_per_pair
        .min((MAX_TOTAL_FIT_SAMPLES / pairs.len()).max(1));
    let mut total_cap = 0usize;
    let mut all_linear_targets = true;
    for pair in pairs {
        let _ = budget.check_dimensions(pair.width, pair.height)?;
        let n = check_rgba_slice(
            pair.width,
            pair.height,
            pair.source_linear.len(),
            "fit_look source",
        )?;
        let _ = check_rgba_slice(
            pair.width,
            pair.height,
            pair.target.len(),
            "fit_look target",
        )?;
        let stride = n.div_ceil(per_pair_cap).max(1);
        total_cap = total_cap.saturating_add(n.div_ceil(stride));
        if pair.target_color_space != LutColorSpace::LinearSrgb {
            all_linear_targets = false;
        }
    }
    total_cap = total_cap.min(MAX_TOTAL_FIT_SAMPLES);
    let peak = (total_cap as u64)
        .checked_mul(24)
        .and_then(|b| b.checked_add(fit_look_aux_peak_bytes(opts.lut_size, total_cap)))
        .ok_or_else(|| ImgError::overflow("fit_look_pair_bytes", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let target_look_override = if all_linear_targets {
        let mut refs = try_alloc_cap::<(u32, u32, &[[f32; 4]])>(pairs.len(), budget)?;
        for p in pairs {
            refs.push((p.width, p.height, p.target));
        }
        Some(extract_look_profile_from_refs(&refs, budget)?)
    } else {
        None
    };

    let mut samples = try_alloc_cap::<([f32; 3], [f32; 3])>(total_cap, budget)?;
    for pair in pairs {
        let n = pair.source_linear.len();
        let stride = n.div_ceil(per_pair_cap).max(1);
        for (s, t) in pair
            .source_linear
            .iter()
            .zip(pair.target.iter())
            .step_by(stride)
        {
            if samples.len() >= total_cap {
                break;
            }
            if let Some(sp) = sanitize_fit_pair(
                [s[0], s[1], s[2]],
                [t[0], t[1], t[2]],
                pair.target_color_space,
            ) {
                samples.push(sp);
            }
        }
    }
    fit_look_from_linear_samples(samples, target_look_override, opts, budget)
}

fn resolve_adaptive_delta(
    raw_edit: &RawEditStage,
    src_headroom: &HeadroomStats,
    mode: AdaptiveApplyMode,
    opts: &StyleApplyOptions,
) -> (EditDelta, f32) {
    let mut delta = raw_edit.edit_delta;
    if mode != AdaptiveApplyMode::SceneAdaptive {
        return (delta, 0.0);
    }
    let ref_h = &raw_edit.reference_source_headroom;
    let mut adapt_ev = 0.0f32;
    if ref_h.luma_p50 > 1.0e-4 && src_headroom.luma_p50 > 1.0e-4 {
        let raw_shift = (ref_h.luma_p50 / src_headroom.luma_p50).log2();
        adapt_ev = (raw_shift * opts.exposure_adapt_strength)
            .clamp(-opts.max_adaptive_ev, opts.max_adaptive_ev);
        delta.ev_delta = (delta.ev_delta + adapt_ev).clamp(-12.0, 12.0);
    }
    let shifted_p05 = src_headroom.luma_p05.max(0.0) * adapt_ev.exp2();
    let sh_diff =
        (ref_h.luma_p05.max(0.0).cbrt() - shifted_p05.cbrt()) * opts.shadow_adapt_strength;
    let mut sh_step = sh_diff.clamp(-0.15, 0.20);
    for _ in 0..8 {
        let cand = (raw_edit.edit_delta.shadow_lift + sh_step).clamp(-0.25, 0.25);
        if shape_is_monotonic([
            f64::from(delta.black_lift),
            f64::from(cand),
            f64::from(delta.highlight_protect),
            f64::from(delta.contrast_delta),
        ]) {
            delta.shadow_lift = cand;
            break;
        }
        sh_step *= 0.5;
    }
    (delta, adapt_ev)
}

fn resolve_adaptive_compression(
    raw_edit: &RawEditStage,
    post_peak_p999: f32,
    post_peak_max: f32,
    mode: AdaptiveApplyMode,
    opts: &StyleApplyOptions,
) -> HighlightCompression {
    let base = raw_edit.highlight_compression;
    if mode == AdaptiveApplyMode::Static {
        return base;
    }
    let ceiling = raw_edit.target_highlight_ceiling.clamp(0.1, 1.0);
    if post_peak_max <= ceiling && base.is_off() {
        return base;
    }
    let strength = opts.highlight_adapt_strength;
    let excess_ev = if post_peak_p999 > ceiling {
        (post_peak_p999 / ceiling).log2().clamp(0.0, 3.0)
    } else {
        0.0
    };
    let max_knee = (ceiling - 0.02).max(0.05);
    let base_knee = if base.is_off() {
        (ceiling * 0.72).clamp(0.05, max_knee)
    } else {
        base.knee.clamp(0.05, max_knee)
    };
    let base_rolloff = if base.is_off() { 1.25 } else { base.rolloff };
    let knee = (base_knee * (1.0 - 0.18 * excess_ev * strength)).clamp(0.05, max_knee);
    let rolloff = (base_rolloff / (1.0 + 0.25 * excess_ev * strength)).clamp(0.5, 4.0);
    HighlightCompression {
        knee,
        ceiling,
        rolloff,
        chroma_preserve: base.chroma_preserve,
    }
}

/// Bundled Stage 2 + Stage 4 inputs for [`apply_look_stages_rgba_f32`].
#[derive(Debug, Clone, Copy)]
pub struct LookStageApply<'a> {
    pub raw_edit: &'a RawEditStage,
    pub color_grade: &'a ColorGradeStage,
    pub residual_lut: Option<&'a CubeLut>,
    pub default_mode: AdaptiveApplyMode,
    pub options: StyleApplyOptions,
}

/// Apply Stage 2 (parametric edit + optional scene-adaptive highlight
/// compression) and Stage 4 (monotonic 1D tone curve + residual 3D [`CubeLut`])
/// in place to a linear sRGB `RGBA_F32` image, preserving alpha.
///
/// Validates all inputs and LUT presence before mutating `rgba`.
pub fn apply_look_stages_rgba_f32(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    apply: &LookStageApply<'_>,
    budget: &ResourceBudget,
) -> ImgResult<LookApplyReport> {
    budget.validate()?;
    apply.raw_edit.validate()?;
    apply.color_grade.validate()?;
    apply.options.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let _ = check_rgba_slice(width, height, rgba.len(), "apply_look_stages")?;

    let active_lut = match (apply.color_grade.residual_lut, apply.residual_lut) {
        (Some(_), None) => {
            return Err(ImgError::malformed(
                "ColorGradeStage references a residual LUT, but no CubeLut was supplied",
                None,
            ));
        }
        (Some(r), Some(lut)) => {
            let opts = r.to_apply_options();
            opts.validate()?;
            Some((lut, opts))
        }
        (None, Some(lut)) => Some((
            lut,
            LutApplyOptions {
                interpolation: ClutInterpolation::Tetrahedral,
                color_space: apply.color_grade.lut_color_space,
                strength: 1.0,
            },
        )),
        (None, None) => None,
    };

    let mode = apply.options.mode.unwrap_or(apply.default_mode);
    let clip_t = apply.options.clip_threshold;
    let source_headroom = measure_headroom_rgba_f32(width, height, rgba, clip_t, budget)?;
    let (delta, adapt_ev) =
        resolve_adaptive_delta(apply.raw_edit, &source_headroom, mode, &apply.options);

    let ev = delta.ev_delta.exp2();
    let wb = wb_gains(delta.wb_temp_delta, delta.wb_tint_delta);
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    for px in rgba.iter_mut() {
        let src = [
            sanitize_nonneg_f32(px[0]).min(1_024.0),
            sanitize_nonneg_f32(px[1]).min(1_024.0),
            sanitize_nonneg_f32(px[2]).min(1_024.0),
        ];
        let ed = apply_delta_pixel(src, gains, &delta);
        px[0] = ed[0];
        px[1] = ed[1];
        px[2] = ed[2];
    }

    let hc = if mode == AdaptiveApplyMode::Static {
        apply.raw_edit.highlight_compression
    } else {
        let post_h = measure_headroom_rgba_f32(width, height, rgba, clip_t, budget)?;
        resolve_adaptive_compression(
            apply.raw_edit,
            post_h.peak_p999,
            post_h.peak_max,
            mode,
            &apply.options,
        )
    };

    for px in rgba.iter_mut() {
        let s2 = hc.apply_rgb([px[0], px[1], px[2]]);
        let out = apply_stage4_pixel(s2, &apply.color_grade.tone_curve, active_lut);
        px[0] = out[0];
        px[1] = out[1];
        px[2] = out[2];
    }

    let output_headroom = measure_headroom_rgba_f32(width, height, rgba, clip_t, budget)?;
    Ok(LookApplyReport {
        mode,
        adaptive_ev_offset: adapt_ev,
        source_headroom,
        applied_edit_delta: delta,
        applied_highlight_compression: hc,
        output_headroom,
    })
}
