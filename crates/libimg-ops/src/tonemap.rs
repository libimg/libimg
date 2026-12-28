//! Clean-room, scene-referred global and edge-aware local tone mapping operators.
//!
//! All operators operate on linear sRGB `[R, G, B, A]` `f32` pixels, preserve
//! alpha verbatim, and remain strictly finite on negative, zero, extreme, and
//! non-finite RGB inputs.
//!
//! - Global curves ([`ToneMapCurve`]): extended [`Reinhard`](ToneMapCurve::Reinhard),
//!   [`Aces`](ToneMapCurve::Aces) filmic rational fit, [`AgX`](ToneMapCurve::AgX)
//!   inset/log2-sigmoid/outset, and Hable-style [`Filmic`](ToneMapCurve::Filmic),
//!   with configurable chrominance-preserving luminance blending (`chroma_preserve`).
//! - Local tone mapping ([`LocalToneMapParams`]): `O(N)` self-guided filter
//!   (He et al., 2010) in log-luminance space using `f64` running box-filter sums
//!   for halo-free, edge-preserving shadow lift, highlight roll-off, and local
//!   detail control prior to the global curve.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::{check_rgba_slice, point};

/// Default scene-referred white point used by [`ToneMapParams`] and [`crate::Op::ToneMap`].
pub const DEFAULT_TONE_MAP_WHITE_POINT: f32 = 4.0;

/// Default chrominance-preservation blend factor (`0.0` = per-channel, `1.0` = luminance-preserving).
pub const DEFAULT_TONE_MAP_CHROMA_PRESERVE: f32 = 0.5;

/// Maximum guided-filter radius accepted by [`LocalToneMapParams`].
pub const MAX_LOCAL_TONE_MAP_RADIUS: u32 = 64;

/// Upper bound applied to sanitized linear inputs before quadratic curve evaluation
/// so `x * x` cannot overflow `f32` into `Inf / Inf = NaN`.
const MAX_SCENE_LINEAR: f32 = 1.0e12;

/// Minimum luminance epsilon for log-luminance decomposition.
const LOG_LUMA_EPS: f32 = 1.0e-5;

/// `ln(0.18)` middle-gray anchor in natural log space.
const LN_MID_GRAY: f32 = -1.714_798_4;

/// Row-normalized Rec.709 -> AgX inset 3×3 matrix (exact neutral `[1, 1, 1]` preservation).
const AGX_INSET: [[f32; 3]; 3] = [
    [0.842_364_16, 0.078_422_9, 0.079_212_94],
    [0.042_329_81, 0.878_501_1, 0.079_169_06],
    [0.042_377_68, 0.078_437_35, 0.879_184_97],
];

/// Exact inverse of [`AGX_INSET`] (AgX outset -> Rec.709).
const AGX_OUTSET: [[f32; 3]; 3] = [
    [1.197_042_3, -0.098_017_25, -0.099_025_01],
    [-0.052_904_07, 1.151_860_5, -0.098_956_45],
    [-0.052_978_86, -0.098_039_82, 1.151_018_7],
];

const AGX_MIN_EV: f32 = -12.473_93;
const AGX_MAX_EV: f32 = 4.026_069;
const AGX_INV_EV_SPAN: f32 = 1.0 / (AGX_MAX_EV - AGX_MIN_EV);

/// Scene-referred global tone-mapping curve family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneMapCurve {
    /// Extended Reinhard curve normalized so `white_point` maps to `1.0`.
    Reinhard,
    /// ACES filmic RRT+ODT rational approximation in linear sRGB.
    Aces,
    /// AgX inset/outset log2-encoded monotonic sigmoid curve (linear sRGB output).
    #[serde(rename = "agx")]
    #[default]
    AgX,
    /// Hable-style filmic shoulder/toe curve normalized so `white_point` maps to `1.0`.
    Filmic,
}

impl ToneMapCurve {
    /// Canonical lowercase identifier matching serde serialization.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reinhard => "reinhard",
            Self::Aces => "aces",
            Self::AgX => "agx",
            Self::Filmic => "filmic",
        }
    }

    /// Parse a canonical lowercase curve identifier.
    #[inline]
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "reinhard" => Some(Self::Reinhard),
            "aces" => Some(Self::Aces),
            "agx" => Some(Self::AgX),
            "filmic" => Some(Self::Filmic),
            _ => None,
        }
    }
}

pub(crate) const fn default_white_point() -> f32 {
    DEFAULT_TONE_MAP_WHITE_POINT
}

pub(crate) const fn default_chroma_preserve() -> f32 {
    DEFAULT_TONE_MAP_CHROMA_PRESERVE
}

/// Parameters for global scene-referred tone mapping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ToneMapParams {
    /// Tone-mapping curve family.
    #[serde(default)]
    pub curve: ToneMapCurve,
    /// Pre-curve exposure adjustment in photographic EV stops (`2^exposure_ev`).
    #[serde(default)]
    pub exposure_ev: f32,
    /// Scene-referred white point (`> 0.0`, finite) used by [`ToneMapCurve::Reinhard`]
    /// and [`ToneMapCurve::Filmic`].
    #[serde(default = "default_white_point")]
    pub white_point: f32,
    /// Blend in `[0.0, 1.0]` between per-channel mapping (`0.0`) and
    /// luminance-preserving, hue-stable mapping with smooth highlight desaturation (`1.0`).
    #[serde(default = "default_chroma_preserve")]
    pub chroma_preserve: f32,
}

impl Default for ToneMapParams {
    fn default() -> Self {
        Self {
            curve: ToneMapCurve::AgX,
            exposure_ev: 0.0,
            white_point: DEFAULT_TONE_MAP_WHITE_POINT,
            chroma_preserve: DEFAULT_TONE_MAP_CHROMA_PRESERVE,
        }
    }
}

impl ToneMapParams {
    /// Validate all tone-mapping parameters.
    pub fn validate(&self) -> ImgResult<()> {
        validate_tone_map(*self)
    }
}

/// Validate [`ToneMapParams`] at boundary construction/compilation time.
pub fn validate_tone_map(params: ToneMapParams) -> ImgResult<()> {
    point::validate_exposure(params.exposure_ev)?;
    if !params.white_point.is_finite() || params.white_point <= 0.0 {
        return Err(ImgError::malformed(
            "tone_map white_point must be finite and strictly positive",
            None,
        ));
    }
    if !params.chroma_preserve.is_finite() || !(0.0..=1.0).contains(&params.chroma_preserve) {
        return Err(ImgError::malformed(
            "tone_map chroma_preserve must be finite and in [0.0, 1.0]",
            None,
        ));
    }
    Ok(())
}

/// Precomputed constants for fast per-pixel and per-span [`ToneMapParams`] evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedToneMap {
    curve: ToneMapCurve,
    exposure_gain: f32,
    inv_white_sq: f32,
    filmic_white_scale: f32,
    chroma_preserve: f32,
}

impl PreparedToneMap {
    /// Precompute exposure gain and white-point normalization factors from `params`.
    #[inline]
    pub fn new(params: ToneMapParams) -> Self {
        let wp = sanitize_linear(params.white_point);
        let inv_white_sq = if wp >= 1.0e6 {
            0.0
        } else {
            let wp_sq = wp * wp;
            if wp_sq > 0.0 && wp_sq.is_finite() {
                (1.0 / wp_sq).min(MAX_SCENE_LINEAR)
            } else {
                MAX_SCENE_LINEAR
            }
        };
        let fw = hable_partial(wp);
        let filmic_white_scale = if fw > 1.0e-12 && fw.is_finite() {
            1.0 / fw
        } else {
            1.0e12
        };
        let chroma_preserve = if params.chroma_preserve.is_nan() {
            0.0
        } else {
            params.chroma_preserve.clamp(0.0, 1.0)
        };
        Self {
            curve: params.curve,
            exposure_gain: 2.0f32.powf(params.exposure_ev),
            inv_white_sq,
            filmic_white_scale,
            chroma_preserve,
        }
    }

    /// Return the configured tone-mapping curve family.
    #[inline]
    pub const fn curve(&self) -> ToneMapCurve {
        self.curve
    }

    /// Return the precomputed linear exposure multiplier (`2^exposure_ev`).
    #[inline]
    pub const fn exposure_gain(&self) -> f32 {
        self.exposure_gain
    }

    /// Return the precomputed `1 / white_point^2` factor used by [`ToneMapCurve::Reinhard`].
    #[inline]
    pub const fn inv_white_sq(&self) -> f32 {
        self.inv_white_sq
    }

    /// Return the precomputed `1 / hable(white_point)` scale used by [`ToneMapCurve::Filmic`].
    #[inline]
    pub const fn filmic_white_scale(&self) -> f32 {
        self.filmic_white_scale
    }

    /// Return the sanitized chrominance-preservation blend factor in `[0.0, 1.0]`.
    #[inline]
    pub const fn chroma_preserve(&self) -> f32 {
        self.chroma_preserve
    }

    /// Evaluate the prepared tone map on one linear sRGB `[R, G, B, A]` pixel.
    #[inline]
    pub fn eval_pixel(&self, px: [f32; 4]) -> [f32; 4] {
        let r = sanitize_scaled(px[0], self.exposure_gain);
        let g = sanitize_scaled(px[1], self.exposure_gain);
        let b = sanitize_scaled(px[2], self.exposure_gain);

        // Preserve exact neutral R == G == B without f32 matrix-row rounding drift.
        if r == g && g == b {
            let v = self.eval_scalar(r);
            return [v, v, v, px[3]];
        }

        let cp = self.chroma_preserve;
        let out = if cp <= 0.0 {
            self.eval_per_channel([r, g, b])
        } else if cp >= 1.0 {
            self.eval_luma_preserving([r, g, b])
        } else {
            let pc = self.eval_per_channel([r, g, b]);
            let lp = self.eval_luma_preserving([r, g, b]);
            let inv = 1.0 - cp;
            [
                (pc[0] * inv + lp[0] * cp).clamp(0.0, 1.0),
                (pc[1] * inv + lp[1] * cp).clamp(0.0, 1.0),
                (pc[2] * inv + lp[2] * cp).clamp(0.0, 1.0),
            ]
        };
        [out[0], out[1], out[2], px[3]]
    }

    /// Evaluate the prepared tone map in place over a slice of RGBA `f32` pixels.
    #[inline]
    pub fn eval_span_inplace(&self, pixels: &mut [[f32; 4]]) {
        for px in pixels.iter_mut() {
            *px = self.eval_pixel(*px);
        }
    }

    #[inline]
    fn eval_scalar(&self, x: f32) -> f32 {
        if x <= 0.0 {
            return 0.0;
        }
        match self.curve {
            ToneMapCurve::Reinhard => {
                let x = x.min(MAX_SCENE_LINEAR);
                let num = x * (1.0 + x * self.inv_white_sq);
                let den = 1.0 + x;
                if num.is_finite() {
                    (num / den).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            }
            ToneMapCurve::Aces => aces_scalar(x),
            ToneMapCurve::AgX => agx_sigmoid_encoded(x).powf(2.2).clamp(0.0, 1.0),
            ToneMapCurve::Filmic => (hable_partial(x) * self.filmic_white_scale).clamp(0.0, 1.0),
        }
    }

    #[inline]
    fn eval_per_channel(&self, rgb: [f32; 3]) -> [f32; 3] {
        match self.curve {
            ToneMapCurve::AgX => {
                let inset = mul_mat3(&AGX_INSET, rgb);
                let curved = [
                    agx_sigmoid_encoded(inset[0]),
                    agx_sigmoid_encoded(inset[1]),
                    agx_sigmoid_encoded(inset[2]),
                ];
                let outset = mul_mat3(&AGX_OUTSET, curved);
                [
                    outset[0].clamp(0.0, 1.0).powf(2.2),
                    outset[1].clamp(0.0, 1.0).powf(2.2),
                    outset[2].clamp(0.0, 1.0).powf(2.2),
                ]
            }
            _ => [
                self.eval_scalar(rgb[0]),
                self.eval_scalar(rgb[1]),
                self.eval_scalar(rgb[2]),
            ],
        }
    }

    #[inline]
    fn eval_luma_preserving(&self, rgb: [f32; 3]) -> [f32; 3] {
        let y = rec709_luma(rgb);
        if y <= 1.0e-12 {
            return [0.0, 0.0, 0.0];
        }
        let y_out = self.eval_scalar(y);
        if y_out >= 1.0 {
            return [1.0, 1.0, 1.0];
        }
        let scale = y_out / y;
        let sr = rgb[0] * scale;
        let sg = rgb[1] * scale;
        let sb = rgb[2] * scale;
        let max_c = sr.max(sg).max(sb);
        if max_c <= 1.0 {
            [sr.max(0.0), sg.max(0.0), sb.max(0.0)]
        } else {
            // Desaturate linearly toward achromatic `y_out`: preserves exact Rec.709
            // luminance and hue direction while keeping every channel in [0, 1].
            let denom = max_c - y_out;
            let t = if denom > 1.0e-12 {
                ((1.0 - y_out) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            [
                (y_out + t * (sr - y_out)).clamp(0.0, 1.0),
                (y_out + t * (sg - y_out)).clamp(0.0, 1.0),
                (y_out + t * (sb - y_out)).clamp(0.0, 1.0),
            ]
        }
    }
}

/// Evaluate global scene-referred tone mapping on a single `[R, G, B, A]` pixel.
#[inline]
pub fn eval_tone_map(params: ToneMapParams, px: [f32; 4]) -> [f32; 4] {
    PreparedToneMap::new(params).eval_pixel(px)
}

/// Apply global scene-referred tone mapping in place over a `width × height` RGBA `f32` buffer.
pub fn apply_tone_map_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    params: ToneMapParams,
) -> ImgResult<()> {
    params.validate()?;
    let _ = check_rgba_slice(width, height, pixels.len(), "tone_map")?;
    PreparedToneMap::new(params).eval_span_inplace(pixels);
    Ok(())
}

/// Parameters for edge-aware, halo-free local tone mapping followed by a global curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocalToneMapParams {
    /// Global scene-referred curve applied after local log-luminance adjustment.
    #[serde(default)]
    pub global: ToneMapParams,
    /// Guided-filter box radius in pixels (`1..=64`).
    #[serde(default = "default_local_radius")]
    pub radius: u32,
    /// Guided-filter edge-preservation variance threshold in log-luminance (`> 0.0`, finite).
    /// Smaller values preserve sharper edges with less smoothing across steps.
    #[serde(default = "default_edge_eps")]
    pub edge_eps: f32,
    /// Shadow adjustment in `[-1.0, 1.0]` (positive lifts shadows, negative deepens).
    #[serde(default)]
    pub shadows: f32,
    /// Highlight adjustment in `[-1.0, 1.0]` (negative rolls off highlights, positive boosts).
    #[serde(default)]
    pub highlights: f32,
    /// Local detail multiplier in `[0.0, 2.0]` (`1.0` preserves original local contrast).
    #[serde(default = "default_detail")]
    pub detail: f32,
}

const fn default_local_radius() -> u32 {
    8
}

const fn default_edge_eps() -> f32 {
    0.04
}

const fn default_detail() -> f32 {
    1.0
}

impl Default for LocalToneMapParams {
    fn default() -> Self {
        Self {
            global: ToneMapParams::default(),
            radius: default_local_radius(),
            edge_eps: default_edge_eps(),
            shadows: 0.0,
            highlights: 0.0,
            detail: default_detail(),
        }
    }
}

impl LocalToneMapParams {
    /// Validate all local and global tone-mapping parameters.
    pub fn validate(&self) -> ImgResult<()> {
        self.global.validate()?;
        if !(1..=MAX_LOCAL_TONE_MAP_RADIUS).contains(&self.radius) {
            return Err(ImgError::malformed_bounds(
                "local tone_map radius must be in 1..=64",
                None,
                u64::from(MAX_LOCAL_TONE_MAP_RADIUS),
                u64::from(self.radius),
            ));
        }
        if !self.edge_eps.is_finite() || self.edge_eps <= 0.0 {
            return Err(ImgError::malformed(
                "local tone_map edge_eps must be finite and strictly positive",
                None,
            ));
        }
        if !self.shadows.is_finite() || !(-1.0..=1.0).contains(&self.shadows) {
            return Err(ImgError::malformed(
                "local tone_map shadows must be finite and in [-1.0, 1.0]",
                None,
            ));
        }
        if !self.highlights.is_finite() || !(-1.0..=1.0).contains(&self.highlights) {
            return Err(ImgError::malformed(
                "local tone_map highlights must be finite and in [-1.0, 1.0]",
                None,
            ));
        }
        if !self.detail.is_finite() || !(0.0..=2.0).contains(&self.detail) {
            return Err(ImgError::malformed(
                "local tone_map detail must be finite and in [0.0, 2.0]",
                None,
            ));
        }
        Ok(())
    }

    /// Return `true` when the local base/detail adjustment is an exact no-op.
    #[inline]
    pub const fn is_local_noop(&self) -> bool {
        self.shadows == 0.0 && self.highlights == 0.0 && self.detail == 1.0
    }
}

/// Apply edge-aware local tone mapping (self-guided filter in log-luminance)
/// followed by `params.global` in place over a `width × height` RGBA `f32` buffer.
pub fn apply_local_tone_map_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    params: LocalToneMapParams,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    params.validate()?;
    let px_u64 = budget.check_dimensions(width, height)?;
    let n = check_rgba_slice(width, height, pixels.len(), "local_tone_map")?;

    if params.is_local_noop() {
        PreparedToneMap::new(params.global).eval_span_inplace(pixels);
        return Ok(());
    }

    let global_post = PreparedToneMap::new(ToneMapParams {
        exposure_ev: 0.0,
        ..params.global
    });
    apply_guided_local_adjust(
        (width as usize, height as usize, n, px_u64),
        pixels,
        GuidedLocalSpec {
            exposure_ev: params.global.exposure_ev,
            radius: params.radius as usize,
            edge_eps: params.edge_eps,
            shadows: params.shadows,
            highlights: params.highlights,
            detail: params.detail,
        },
        budget,
        |px| global_post.eval_pixel(px),
    )
}

fn try_alloc_f32(len: usize, budget: &ResourceBudget) -> ImgResult<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            (len as u64).saturating_mul(4),
        )
    })?;
    v.resize(len, 0.0);
    Ok(v)
}

/// Separable `O(N)` box mean with clamped-to-image window bounds and `f64` running sums.
fn box_mean_2d(src: &[f32], tmp: &mut [f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    box_mean_horiz(src, tmp, w, h, r);
    box_mean_vert(tmp, dst, w, h, r);
}

fn box_mean_2d_inplace(buf: &mut [f32], tmp: &mut [f32], w: usize, h: usize, r: usize) {
    box_mean_horiz(buf, tmp, w, h, r);
    box_mean_vert(tmp, buf, w, h, r);
}

fn box_mean_horiz(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    let rx = r.min(w.saturating_sub(1));
    for y in 0..h {
        let row_s = &src[y * w..(y + 1) * w];
        let row_d = &mut dst[y * w..(y + 1) * w];
        let mut sum = 0.0f64;
        let mut hi = rx;
        for &v in &row_s[..=hi] {
            sum += f64::from(v);
        }
        let mut lo = 0usize;
        for (x, out) in row_d.iter_mut().enumerate() {
            let new_lo = x.saturating_sub(rx);
            let new_hi = (x + rx).min(w - 1);
            while hi < new_hi {
                hi += 1;
                sum += f64::from(row_s[hi]);
            }
            while lo < new_lo {
                sum -= f64::from(row_s[lo]);
                lo += 1;
            }
            *out = (sum / ((hi - lo + 1) as f64)) as f32;
        }
    }
}

fn box_mean_vert(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
    const TILE_W: usize = 64;
    let ry = r.min(h.saturating_sub(1));
    let mut sums = [0.0f64; TILE_W];
    let mut x0 = 0usize;
    while x0 < w {
        let tw = (w - x0).min(TILE_W);
        let acc = &mut sums[..tw];
        acc.fill(0.0);
        let mut hi = ry;
        for y in 0..=hi {
            let row = &src[y * w + x0..y * w + x0 + tw];
            for (s, &v) in acc.iter_mut().zip(row) {
                *s += f64::from(v);
            }
        }
        let mut lo = 0usize;
        for y in 0..h {
            let new_lo = y.saturating_sub(ry);
            let new_hi = (y + ry).min(h - 1);
            while hi < new_hi {
                hi += 1;
                let row = &src[hi * w + x0..hi * w + x0 + tw];
                for (s, &v) in acc.iter_mut().zip(row) {
                    *s += f64::from(v);
                }
            }
            while lo < new_lo {
                let row = &src[lo * w + x0..lo * w + x0 + tw];
                for (s, &v) in acc.iter_mut().zip(row) {
                    *s -= f64::from(v);
                }
                lo += 1;
            }
            let inv = 1.0 / ((hi - lo + 1) as f64);
            let out = &mut dst[y * w + x0..y * w + x0 + tw];
            for (d, &s) in out.iter_mut().zip(acc.iter()) {
                *d = (s * inv) as f32;
            }
        }
        x0 += tw;
    }
}

#[inline]
fn sanitize_linear(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 {
        0.0
    } else if x >= MAX_SCENE_LINEAR {
        MAX_SCENE_LINEAR
    } else {
        x
    }
}

#[inline]
fn sanitize_scaled(x: f32, gain: f32) -> f32 {
    if x.is_nan() || x <= 0.0 {
        return 0.0;
    }
    let v = x * gain;
    if v.is_nan() || v <= 0.0 {
        0.0
    } else if v >= MAX_SCENE_LINEAR {
        MAX_SCENE_LINEAR
    } else {
        v
    }
}

#[inline]
fn rec709_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn mul_mat3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn aces_scalar(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0e6 {
        return 1.0;
    }
    const A: f32 = 2.51;
    const B: f32 = 0.03;
    const C: f32 = 2.43;
    const D: f32 = 0.59;
    const E: f32 = 0.14;
    ((x * (A * x + B)) / (x * (C * x + D) + E)).clamp(0.0, 1.0)
}

#[inline]
fn hable_partial(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    const A: f32 = 0.15;
    const B: f32 = 0.50;
    const C: f32 = 0.10;
    const D: f32 = 0.20;
    const E: f32 = 0.02;
    const F: f32 = 0.30;
    let x = x.min(1.0e6);
    (((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F).max(0.0)
}

#[inline]
fn agx_sigmoid_encoded(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let t = ((x.max(1.0e-10).log2() - AGX_MIN_EV) * AGX_INV_EV_SPAN).clamp(0.0, 1.0);
    // Strictly monotonic 6th-order AgX default contrast polynomial on [0, 1] (Horner form).
    let mut p = 15.5_f32;
    p = p * t - 40.14;
    p = p * t + 31.96;
    p = p * t - 6.868;
    p = p * t + 0.4298;
    p = p * t + 0.1191;
    p = p * t - 0.00232;
    p.clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Additive extended filmic/AgX highlight roll-off & flat-log tone mapping.
//
// Kept separate from `ToneMapCurve` / `Op::ToneMap` so `ToneMapCurve` stays
// exhaustive-match-compatible and `libimg-wasm` `minimal` / `web_default`
// bundles preserve a strict 0 B code delta without target-gated enum variants.
// ---------------------------------------------------------------------------

/// Default highlight-shoulder softness factor for [`ToneMapRolloffParams`].
pub const DEFAULT_TONE_MAP_SHOULDER: f32 = 0.5;

/// Maximum extended AgX highlight ceiling in `log2` linear EV (`4096.0` linear).
const AGX_ROLLOFF_MAX_EV_CAP: f32 = 12.0;

/// Encoded-space saturation multiplier for [`ToneMapRolloffCurve::AgXPunchy`].
const AGX_PUNCHY_SATURATION: f32 = 1.15;

/// Smooth rational toe constant for [`ToneMapRolloffCurve::FilmicShoulder`].
const FILMIC_SHOULDER_TOE: f32 = 0.015;

/// Middle-gray anchor (18% linear reflectance) for [`ToneMapRolloffCurve::Sigmoid`].
const SIGMOID_MID_GRAY: f32 = 0.18;

/// Symmetric achromatic purity inset toward Rec.709 luminance for
/// [`ToneMapRolloffCurve::Sigmoid`] so extreme HDR primaries roll smoothly
/// toward white while midtone purity is restored via gamut-clamped outset.
const SIGMOID_PURITY_INSET: f32 = 0.08;

const fn default_shoulder() -> f32 {
    DEFAULT_TONE_MAP_SHOULDER
}

/// Extended scene-referred filmic, AgX highlight roll-off, and flat-log curve family.
///
/// All curves are clean-room, monotonically non-decreasing on `[0, +inf)`, map
/// `0.0` (and negative / `NaN` inputs) to `0.0`, preserve exact neutral
/// `R == G == B`, and emit strictly finite linear sRGB values in `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneMapRolloffCurve {
    /// Extended-headroom AgX inset/outset log2-sigmoid with a softer highlight
    /// shoulder (`shoulder = 0.0` with `white_point <= 2^4.026` matches
    /// [`ToneMapCurve::AgX`] identically; `shoulder = 1.0` adds `+2.0 EV` headroom).
    #[serde(rename = "agx_soft")]
    #[default]
    AgXSoft,
    /// Extended-headroom AgX inset/outset log2-sigmoid with richer encoded-space
    /// contrast power and gentle chroma boost (`1.15x`) prior to outset.
    #[serde(rename = "agx_punchy")]
    AgXPunchy,
    /// Smooth `C1`-continuous filmic curve combining a subtle rational toe,
    /// near-linear midtone (anchored near `0.18` middle gray), and asymptotic
    /// rational highlight shoulder normalized so `white_point` maps to `1.0`.
    FilmicShoulder,
    /// Smooth `C-infinity` logarithmic dynamic-range-preserving grading curve
    /// (`log2(1 + x / b)`) normalized so `white_point` maps to `1.0`.
    FlatLog,
    /// Hue- and purity-preserving scene-referred generalized log-logistic S-curve
    /// anchored near `0.18` middle gray and normalized so `white_point` maps to
    /// `1.0`, using a symmetric luminance inset/outset and exact RGB
    /// middle-channel ratio preservation to avoid highlight hue skew.
    Sigmoid,
}

impl ToneMapRolloffCurve {
    /// All extended roll-off curve variants in canonical order.
    pub const ALL: [Self; 5] = [
        Self::AgXSoft,
        Self::AgXPunchy,
        Self::FilmicShoulder,
        Self::FlatLog,
        Self::Sigmoid,
    ];

    /// Canonical lowercase identifier matching serde serialization.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AgXSoft => "agx_soft",
            Self::AgXPunchy => "agx_punchy",
            Self::FilmicShoulder => "filmic_shoulder",
            Self::FlatLog => "flat_log",
            Self::Sigmoid => "sigmoid",
        }
    }

    /// Parse a canonical lowercase roll-off curve identifier.
    #[inline]
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "agx_soft" => Some(Self::AgXSoft),
            "agx_punchy" => Some(Self::AgXPunchy),
            "filmic_shoulder" => Some(Self::FilmicShoulder),
            "flat_log" => Some(Self::FlatLog),
            "sigmoid" => Some(Self::Sigmoid),
            _ => None,
        }
    }
}

/// Parameters for extended global filmic/AgX highlight roll-off and flat-log tone mapping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ToneMapRolloffParams {
    /// Extended roll-off curve family.
    #[serde(default)]
    pub curve: ToneMapRolloffCurve,
    /// Pre-curve exposure adjustment in photographic EV stops (`2^exposure_ev`).
    #[serde(default)]
    pub exposure_ev: f32,
    /// Scene-referred white point (`> 0.0`, finite). Normalizes
    /// [`ToneMapRolloffCurve::FilmicShoulder`] and [`ToneMapRolloffCurve::FlatLog`]
    /// to `1.0`, and raises the AgX `max_ev` ceiling (up to `+12 EV`) when
    /// `log2(white_point)` exceeds the shoulder-derived ceiling.
    #[serde(default = "default_white_point")]
    pub white_point: f32,
    /// Highlight-shoulder softness / compression strength in `[0.0, 1.0]` (default `0.5`).
    #[serde(default = "default_shoulder")]
    pub shoulder: f32,
    /// Blend in `[0.0, 1.0]` between per-channel mapping (`0.0`) and
    /// luminance-preserving, hue-stable mapping with smooth highlight desaturation (`1.0`).
    #[serde(default = "default_chroma_preserve")]
    pub chroma_preserve: f32,
}

impl Default for ToneMapRolloffParams {
    fn default() -> Self {
        Self {
            curve: ToneMapRolloffCurve::AgXSoft,
            exposure_ev: 0.0,
            white_point: DEFAULT_TONE_MAP_WHITE_POINT,
            shoulder: DEFAULT_TONE_MAP_SHOULDER,
            chroma_preserve: DEFAULT_TONE_MAP_CHROMA_PRESERVE,
        }
    }
}

impl ToneMapRolloffParams {
    /// Validate all roll-off tone-mapping parameters.
    pub fn validate(&self) -> ImgResult<()> {
        validate_tone_map_rolloff(*self)
    }
}

/// Validate [`ToneMapRolloffParams`] at boundary construction/compilation time.
pub fn validate_tone_map_rolloff(params: ToneMapRolloffParams) -> ImgResult<()> {
    point::validate_exposure(params.exposure_ev)?;
    if !params.white_point.is_finite() || params.white_point <= 0.0 {
        return Err(ImgError::malformed(
            "tone_map_rolloff white_point must be finite and strictly positive",
            None,
        ));
    }
    if !params.shoulder.is_finite() || !(0.0..=1.0).contains(&params.shoulder) {
        return Err(ImgError::malformed(
            "tone_map_rolloff shoulder must be finite and in [0.0, 1.0]",
            None,
        ));
    }
    if !params.chroma_preserve.is_finite() || !(0.0..=1.0).contains(&params.chroma_preserve) {
        return Err(ImgError::malformed(
            "tone_map_rolloff chroma_preserve must be finite and in [0.0, 1.0]",
            None,
        ));
    }
    Ok(())
}

/// Precomputed constants for fast CPU and GPU [`ToneMapRolloffParams`] evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedToneMapRolloff {
    curve: ToneMapRolloffCurve,
    exposure_gain: f32,
    white_scale: f32,
    /// Curve-specific primary coefficient: `inv_ev_span` (AgX), `knee` (FilmicShoulder),
    /// or `inv_b` (FlatLog).
    param_a: f32,
    /// Curve-specific secondary coefficient: encoded `power` (AgX), else `0.0`.
    param_b: f32,
    /// Curve-specific tertiary coefficient: encoded `saturation` (AgX), else `0.0`.
    param_c: f32,
    chroma_preserve: f32,
}

impl PreparedToneMapRolloff {
    /// Precompute exposure gain, shoulder coefficients, and white-point normalization.
    #[inline]
    pub fn new(params: ToneMapRolloffParams) -> Self {
        let wp = sanitize_linear(params.white_point);
        let shoulder = if params.shoulder.is_nan() {
            0.0
        } else {
            params.shoulder.clamp(0.0, 1.0)
        };
        let chroma_preserve = if params.chroma_preserve.is_nan() {
            0.0
        } else {
            params.chroma_preserve.clamp(0.0, 1.0)
        };
        let (white_scale, param_a, param_b, param_c) = match params.curve {
            ToneMapRolloffCurve::AgXSoft => {
                let inv_span = agx_rolloff_inv_span(AGX_MAX_EV + 2.0 * shoulder, wp);
                (1.0, inv_span, 1.0 - 0.15 * shoulder, 1.0)
            }
            ToneMapRolloffCurve::AgXPunchy => {
                let inv_span = agx_rolloff_inv_span(AGX_MAX_EV + shoulder, wp);
                (1.0, inv_span, 1.15 + 0.20 * shoulder, AGX_PUNCHY_SATURATION)
            }
            ToneMapRolloffCurve::FilmicShoulder => {
                let knee = 0.55 - 0.30 * shoulder;
                let fw = filmic_shoulder_partial(wp, knee);
                let scale = if fw > 1.0e-12 && fw.is_finite() {
                    1.0 / fw
                } else {
                    MAX_SCENE_LINEAR
                };
                (scale, knee, 0.0, 0.0)
            }
            ToneMapRolloffCurve::FlatLog => {
                let b = 0.08 - 0.06 * shoulder;
                let inv_b = 1.0 / b;
                let fw = flat_log_partial(wp, inv_b);
                let scale = if fw > 1.0e-12 && fw.is_finite() {
                    1.0 / fw
                } else {
                    MAX_SCENE_LINEAR
                };
                (scale, inv_b, 0.0, 0.0)
            }
            ToneMapRolloffCurve::Sigmoid => {
                let contrast = 1.65 - 0.45 * shoulder;
                let power = 1.0 / (1.0 + 0.35 * shoulder);
                let q = SIGMOID_MID_GRAY.powf(1.0 / power);
                let u_mid = q / (1.0 - q);
                let inv_m = u_mid.powf(1.0 / contrast) / SIGMOID_MID_GRAY;
                let fw = sigmoid_partial(wp, contrast, inv_m, power);
                let scale = if fw > 1.0e-12 && fw.is_finite() {
                    1.0 / fw
                } else {
                    MAX_SCENE_LINEAR
                };
                (scale, contrast, inv_m, power)
            }
        };
        Self {
            curve: params.curve,
            exposure_gain: 2.0f32.powf(params.exposure_ev),
            white_scale,
            param_a,
            param_b,
            param_c,
            chroma_preserve,
        }
    }

    /// Return the configured extended roll-off curve family.
    #[inline]
    pub const fn curve(&self) -> ToneMapRolloffCurve {
        self.curve
    }

    /// Return the precomputed linear exposure multiplier (`2^exposure_ev`).
    #[inline]
    pub const fn exposure_gain(&self) -> f32 {
        self.exposure_gain
    }

    /// Return the precomputed white-point normalization scale.
    #[inline]
    pub const fn white_scale(&self) -> f32 {
        self.white_scale
    }

    /// Return the precomputed curve-specific `[param_a, param_b, param_c]` triple
    /// (`[inv_ev_span, power, saturation]` for AgX variants, `[knee, 0, 0]` for
    /// `FilmicShoulder`, `[inv_b, 0, 0]` for `FlatLog`, and
    /// `[contrast, inv_m, power]` for `Sigmoid`).
    #[inline]
    pub const fn curve_params(&self) -> [f32; 3] {
        [self.param_a, self.param_b, self.param_c]
    }

    /// Return the sanitized chrominance-preservation blend factor in `[0.0, 1.0]`.
    #[inline]
    pub const fn chroma_preserve(&self) -> f32 {
        self.chroma_preserve
    }

    /// Evaluate the prepared roll-off curve on one linear sRGB `[R, G, B, A]` pixel.
    #[inline]
    pub fn eval_pixel(&self, px: [f32; 4]) -> [f32; 4] {
        let r = sanitize_scaled(px[0], self.exposure_gain);
        let g = sanitize_scaled(px[1], self.exposure_gain);
        let b = sanitize_scaled(px[2], self.exposure_gain);

        // Preserve exact neutral R == G == B without f32 matrix-row rounding drift.
        if r == g && g == b {
            let v = self.eval_scalar(r);
            return [v, v, v, px[3]];
        }

        let cp = self.chroma_preserve;
        let out = if cp <= 0.0 {
            self.eval_per_channel([r, g, b])
        } else if cp >= 1.0 {
            self.eval_luma_preserving([r, g, b])
        } else {
            let pc = self.eval_per_channel([r, g, b]);
            let lp = self.eval_luma_preserving([r, g, b]);
            let inv = 1.0 - cp;
            [
                (pc[0] * inv + lp[0] * cp).clamp(0.0, 1.0),
                (pc[1] * inv + lp[1] * cp).clamp(0.0, 1.0),
                (pc[2] * inv + lp[2] * cp).clamp(0.0, 1.0),
            ]
        };
        [out[0], out[1], out[2], px[3]]
    }

    /// Evaluate the prepared roll-off curve in place over a slice of RGBA `f32` pixels.
    #[inline]
    pub fn eval_span_inplace(&self, pixels: &mut [[f32; 4]]) {
        for px in pixels.iter_mut() {
            *px = self.eval_pixel(*px);
        }
    }

    #[inline]
    fn eval_scalar(&self, x: f32) -> f32 {
        if x <= 0.0 {
            return 0.0;
        }
        match self.curve {
            ToneMapRolloffCurve::AgXSoft | ToneMapRolloffCurve::AgXPunchy => {
                agx_rolloff_encoded(x, self.param_a, self.param_b)
                    .powf(2.2)
                    .clamp(0.0, 1.0)
            }
            ToneMapRolloffCurve::FilmicShoulder => {
                (filmic_shoulder_partial(x, self.param_a) * self.white_scale).clamp(0.0, 1.0)
            }
            ToneMapRolloffCurve::FlatLog => {
                (flat_log_partial(x, self.param_a) * self.white_scale).clamp(0.0, 1.0)
            }
            ToneMapRolloffCurve::Sigmoid => {
                (sigmoid_partial(x, self.param_a, self.param_b, self.param_c) * self.white_scale)
                    .clamp(0.0, 1.0)
            }
        }
    }

    #[inline]
    fn eval_per_channel(&self, rgb: [f32; 3]) -> [f32; 3] {
        match self.curve {
            ToneMapRolloffCurve::AgXSoft | ToneMapRolloffCurve::AgXPunchy => {
                let inset = mul_mat3(&AGX_INSET, rgb);
                let mut curved = [
                    agx_rolloff_encoded(inset[0], self.param_a, self.param_b),
                    agx_rolloff_encoded(inset[1], self.param_a, self.param_b),
                    agx_rolloff_encoded(inset[2], self.param_a, self.param_b),
                ];
                if self.param_c != 1.0 {
                    let l = rec709_luma(curved);
                    let sat = self.param_c;
                    curved = [
                        l + sat * (curved[0] - l),
                        l + sat * (curved[1] - l),
                        l + sat * (curved[2] - l),
                    ];
                }
                let outset = mul_mat3(&AGX_OUTSET, curved);
                [
                    outset[0].clamp(0.0, 1.0).powf(2.2),
                    outset[1].clamp(0.0, 1.0).powf(2.2),
                    outset[2].clamp(0.0, 1.0).powf(2.2),
                ]
            }
            ToneMapRolloffCurve::FilmicShoulder | ToneMapRolloffCurve::FlatLog => [
                self.eval_scalar(rgb[0]),
                self.eval_scalar(rgb[1]),
                self.eval_scalar(rgb[2]),
            ],
            ToneMapRolloffCurve::Sigmoid => {
                let y = rec709_luma(rgb);
                let c_min = rgb[0].min(rgb[1]).min(rgb[2]);
                let c_max = rgb[0].max(rgb[1]).max(rgb[2]);
                let span = c_max - c_min;
                if span <= 1.0e-12 {
                    let v = self.eval_scalar(y);
                    return [v, v, v];
                }
                let keep = 1.0 - SIGMOID_PURITY_INSET;
                let in_min = (y + keep * (c_min - y)).max(0.0);
                let in_max = (y + keep * (c_max - y)).max(0.0);
                let lo = self.eval_scalar(in_min);
                let hi = self.eval_scalar(in_max);
                let d = hi - lo;
                let pr = lo + ((rgb[0] - c_min) / span) * d;
                let pg = lo + ((rgb[1] - c_min) / span) * d;
                let pb = lo + ((rgb[2] - c_min) / span) * d;
                let y_out = rec709_luma([pr, pg, pb]);
                let mut boost = 1.0 / keep;
                if hi > y_out + 1.0e-12 {
                    boost = boost.min((1.0 - y_out) / (hi - y_out));
                }
                if y_out > lo + 1.0e-12 {
                    boost = boost.min(y_out / (y_out - lo));
                }
                let boost = boost.max(0.0);
                [
                    (y_out + boost * (pr - y_out)).clamp(0.0, 1.0),
                    (y_out + boost * (pg - y_out)).clamp(0.0, 1.0),
                    (y_out + boost * (pb - y_out)).clamp(0.0, 1.0),
                ]
            }
        }
    }

    #[inline]
    fn eval_luma_preserving(&self, rgb: [f32; 3]) -> [f32; 3] {
        let y = rec709_luma(rgb);
        if y <= 1.0e-12 {
            return [0.0, 0.0, 0.0];
        }
        let y_out = self.eval_scalar(y);
        if y_out >= 1.0 {
            return [1.0, 1.0, 1.0];
        }
        let scale = y_out / y;
        let sr = rgb[0] * scale;
        let sg = rgb[1] * scale;
        let sb = rgb[2] * scale;
        let max_c = sr.max(sg).max(sb);
        if max_c <= 1.0 {
            [sr.max(0.0), sg.max(0.0), sb.max(0.0)]
        } else {
            let denom = max_c - y_out;
            let t = if denom > 1.0e-12 {
                ((1.0 - y_out) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            [
                (y_out + t * (sr - y_out)).clamp(0.0, 1.0),
                (y_out + t * (sg - y_out)).clamp(0.0, 1.0),
                (y_out + t * (sb - y_out)).clamp(0.0, 1.0),
            ]
        }
    }
}

/// Evaluate extended global roll-off tone mapping on one `[R, G, B, A]` pixel.
#[inline]
pub fn eval_tone_map_rolloff(params: ToneMapRolloffParams, px: [f32; 4]) -> [f32; 4] {
    PreparedToneMapRolloff::new(params).eval_pixel(px)
}

/// Apply extended global roll-off tone mapping in place over a `width × height` RGBA `f32` buffer.
pub fn apply_tone_map_rolloff_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    params: ToneMapRolloffParams,
) -> ImgResult<()> {
    params.validate()?;
    let _ = check_rgba_slice(width, height, pixels.len(), "tone_map_rolloff")?;
    PreparedToneMapRolloff::new(params).eval_span_inplace(pixels);
    Ok(())
}

/// Parameters for edge-aware guided-filter local tone mapping followed by an
/// extended [`ToneMapRolloffParams`] curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocalToneMapRolloffParams {
    /// Extended global roll-off curve applied after local log-luminance adjustment.
    #[serde(default)]
    pub rolloff: ToneMapRolloffParams,
    /// Guided-filter box radius in pixels (`1..=64`).
    #[serde(default = "default_local_radius")]
    pub radius: u32,
    /// Guided-filter edge-preservation variance threshold in log-luminance (`> 0.0`, finite).
    #[serde(default = "default_edge_eps")]
    pub edge_eps: f32,
    /// Shadow adjustment in `[-1.0, 1.0]` (positive lifts shadows, negative deepens).
    #[serde(default)]
    pub shadows: f32,
    /// Highlight adjustment in `[-1.0, 1.0]` (negative rolls off highlights, positive boosts).
    #[serde(default)]
    pub highlights: f32,
    /// Local detail multiplier in `[0.0, 2.0]` (`1.0` preserves original local contrast).
    #[serde(default = "default_detail")]
    pub detail: f32,
}

impl Default for LocalToneMapRolloffParams {
    fn default() -> Self {
        Self {
            rolloff: ToneMapRolloffParams::default(),
            radius: default_local_radius(),
            edge_eps: default_edge_eps(),
            shadows: 0.0,
            highlights: 0.0,
            detail: default_detail(),
        }
    }
}

impl LocalToneMapRolloffParams {
    /// Validate all local guided-filter and roll-off curve parameters.
    pub fn validate(&self) -> ImgResult<()> {
        self.rolloff.validate()?;
        LocalToneMapParams {
            global: ToneMapParams::default(),
            radius: self.radius,
            edge_eps: self.edge_eps,
            shadows: self.shadows,
            highlights: self.highlights,
            detail: self.detail,
        }
        .validate()
    }

    /// Return `true` when the local base/detail adjustment is an exact no-op.
    #[inline]
    pub const fn is_local_noop(&self) -> bool {
        self.shadows == 0.0 && self.highlights == 0.0 && self.detail == 1.0
    }
}

/// Apply edge-aware local tone mapping (self-guided filter in log-luminance)
/// followed by `params.rolloff` in place over a `width × height` RGBA `f32` buffer.
pub fn apply_local_tone_map_rolloff_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    params: LocalToneMapRolloffParams,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    params.validate()?;
    let px_u64 = budget.check_dimensions(width, height)?;
    let n = check_rgba_slice(width, height, pixels.len(), "local_tone_map_rolloff")?;

    if params.is_local_noop() {
        PreparedToneMapRolloff::new(params.rolloff).eval_span_inplace(pixels);
        return Ok(());
    }

    let post = PreparedToneMapRolloff::new(ToneMapRolloffParams {
        exposure_ev: 0.0,
        ..params.rolloff
    });
    apply_guided_local_adjust(
        (width as usize, height as usize, n, px_u64),
        pixels,
        GuidedLocalSpec {
            exposure_ev: params.rolloff.exposure_ev,
            radius: params.radius as usize,
            edge_eps: params.edge_eps,
            shadows: params.shadows,
            highlights: params.highlights,
            detail: params.detail,
        },
        budget,
        |px| post.eval_pixel(px),
    )
}

#[derive(Clone, Copy)]
struct GuidedLocalSpec {
    exposure_ev: f32,
    radius: usize,
    edge_eps: f32,
    shadows: f32,
    highlights: f32,
    detail: f32,
}

fn apply_guided_local_adjust(
    dims: (usize, usize, usize, u64),
    pixels: &mut [[f32; 4]],
    spec: GuidedLocalSpec,
    budget: &ResourceBudget,
    post: impl Fn([f32; 4]) -> [f32; 4],
) -> ImgResult<()> {
    let (w, h, n, px_u64) = dims;
    // 4 f32 scratch planes (`l`, `tmp`, `a`, `b`) = 16 B/px, plus the caller's 16 B/px RGBA image.
    let scratch_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("local_tone_map_scratch", Some(px_u64), Some(16)))?;
    let total_live = scratch_bytes
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("local_tone_map_live", Some(scratch_bytes), Some(2)))?;
    budget.check_alloc_bytes(total_live)?;

    let r = spec.radius;
    let exp_gain = 2.0f32.powf(spec.exposure_ev);
    let mut l = try_alloc_f32(n, budget)?;
    let mut tmp = try_alloc_f32(n, budget)?;
    let mut a = try_alloc_f32(n, budget)?;
    let mut b = try_alloc_f32(n, budget)?;

    for (i, px) in pixels.iter().enumerate() {
        let rgb = [
            sanitize_scaled(px[0], exp_gain),
            sanitize_scaled(px[1], exp_gain),
            sanitize_scaled(px[2], exp_gain),
        ];
        let y = rec709_luma(rgb);
        l[i] = (y + LOG_LUMA_EPS).ln();
    }

    box_mean_2d(&l, &mut tmp, &mut a, w, h, r);
    for i in 0..n {
        b[i] = l[i] * l[i];
    }
    box_mean_2d_inplace(&mut b, &mut tmp, w, h, r);

    let eps = spec.edge_eps;
    for i in 0..n {
        let mean_i = a[i];
        let var_i = (b[i] - mean_i * mean_i).max(0.0);
        let ai = var_i / (var_i + eps);
        a[i] = ai;
        b[i] = (1.0 - ai) * mean_i;
    }

    box_mean_2d_inplace(&mut a, &mut tmp, w, h, r);
    box_mean_2d_inplace(&mut b, &mut tmp, w, h, r);

    let shadow_scale = spec.shadows * 1.5 * core::f32::consts::LN_2;
    let highlight_scale = spec.highlights * 1.5 * core::f32::consts::LN_2;
    let detail_gain = spec.detail;

    for (i, px) in pixels.iter_mut().enumerate() {
        let li = l[i];
        let base = a[i] * li + b[i];
        let detail = li - base;
        let ev = (base - LN_MID_GRAY) * core::f32::consts::LOG2_E;
        let sw = 1.0 / (1.0 + (ev + 1.0).clamp(-20.0, 20.0).exp());
        let hw = 1.0 / (1.0 + (1.0 - ev).clamp(-20.0, 20.0).exp());
        let base_adj = base + shadow_scale * sw + highlight_scale * hw;
        let delta_l = (base_adj + detail * detail_gain - li).clamp(-8.0, 8.0);
        let local_gain = delta_l.exp();

        let sr = sanitize_scaled(px[0], exp_gain) * local_gain;
        let sg = sanitize_scaled(px[1], exp_gain) * local_gain;
        let sb = sanitize_scaled(px[2], exp_gain) * local_gain;
        *px = post([sr, sg, sb, px[3]]);
    }
    Ok(())
}

#[inline]
fn agx_rolloff_inv_span(base_max_ev: f32, wp: f32) -> f32 {
    let mut max_ev = base_max_ev;
    if wp > 0.0 {
        let wp_ev = wp.log2().min(AGX_ROLLOFF_MAX_EV_CAP);
        if wp_ev > max_ev {
            max_ev = wp_ev;
        }
    }
    if max_ev == AGX_MAX_EV {
        AGX_INV_EV_SPAN
    } else {
        1.0 / (max_ev - AGX_MIN_EV)
    }
}

#[inline]
fn agx_rolloff_encoded(x: f32, inv_ev_span: f32, power: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let t = ((x.max(1.0e-10).log2() - AGX_MIN_EV) * inv_ev_span).clamp(0.0, 1.0);
    let mut p = 15.5_f32;
    p = p * t - 40.14;
    p = p * t + 31.96;
    p = p * t - 6.868;
    p = p * t + 0.4298;
    p = p * t + 0.1191;
    p = p * t - 0.00232;
    let p = p.clamp(0.0, 1.0);
    if power == 1.0 || p <= 0.0 || p >= 1.0 {
        p
    } else {
        p.powf(power).clamp(0.0, 1.0)
    }
}

#[inline]
fn filmic_shoulder_partial(x: f32, knee: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let x = x.min(1.0e6);
    let c = FILMIC_SHOULDER_TOE;
    if x <= knee {
        return (x * x) / (x + c);
    }
    let kc = knee + c;
    let gk = (knee * knee) / kc;
    let slope = (knee * (knee + 2.0 * c)) / (kc * kc);
    let head = 1.0 - gk;
    let u = slope * (x - knee) / head;
    gk + head * (u / (1.0 + u))
}

#[inline]
fn flat_log_partial(x: f32, inv_b: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    (1.0 + x.min(MAX_SCENE_LINEAR) * inv_b).log2()
}

#[inline]
fn sigmoid_partial(x: f32, contrast: f32, inv_m: f32, power: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let z = (x.min(1.0e6) * inv_m).min(1.0e6);
    if z <= 0.0 {
        return 0.0;
    }
    let u = z.powf(contrast);
    let base = (u / (1.0 + u)).clamp(0.0, 1.0);
    if power == 1.0 || base <= 0.0 || base >= 1.0 {
        base
    } else {
        base.powf(power).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod rolloff_tests {
    use super::*;

    #[test]
    fn rolloff_curves_ids_monotonicity_c1_and_adversarial_inputs() {
        let curves = ToneMapRolloffCurve::ALL;
        for c in curves {
            assert_eq!(ToneMapRolloffCurve::from_id(c.as_str()), Some(c));
        }
        assert_eq!(ToneMapRolloffCurve::from_id("unknown_curve"), None);

        let ramp = [
            0.0f32, 1e-6, 1e-4, 1e-3, 0.01, 0.05, 0.18, 0.35, 0.5, 0.8, 1.0, 2.0, 4.0, 8.0, 32.0,
            1e3, 1e6,
        ];
        for curve in curves {
            for shoulder in [0.0f32, 0.5, 1.0] {
                for chroma_preserve in [0.0f32, 0.6, 1.0] {
                    let p = ToneMapRolloffParams {
                        curve,
                        exposure_ev: 0.0,
                        white_point: 8.0,
                        shoulder,
                        chroma_preserve,
                    };
                    p.validate().unwrap();
                    let prep = PreparedToneMapRolloff::new(p);
                    let mut prev = -1.0f32;
                    for &x in &ramp {
                        let out = prep.eval_pixel([x, x, x, 0.37]);
                        assert_eq!(out[3].to_bits(), 0.37f32.to_bits());
                        for ch in &out[..3] {
                            assert!(ch.is_finite() && (0.0..=1.0).contains(ch));
                        }
                        assert!(
                            out[0] + 1e-6 >= prev,
                            "{curve:?} s={shoulder} cp={chroma_preserve} non-monotonic at {x}: {} < {prev}",
                            out[0]
                        );
                        prev = out[0];
                    }
                    // Adversarial NaN / Inf / negative radiances must stay finite in [0, 1] and keep alpha.
                    for bad in [
                        [f32::NAN, -5.0, f32::INFINITY, 0.25],
                        [f32::NEG_INFINITY, f32::MAX, -0.0, 0.0],
                        [1e30, f32::NAN, 1e-38, 1.0],
                    ] {
                        let out = prep.eval_pixel(bad);
                        assert_eq!(out[3].to_bits(), bad[3].to_bits());
                        for ch in &out[..3] {
                            assert!(
                                ch.is_finite() && (0.0..=1.0).contains(ch),
                                "{curve:?} bad={bad:?} -> {out:?}"
                            );
                        }
                    }
                }
            }
        }

        // FilmicShoulder is C0 and C1 continuous across its knee.
        for shoulder in [0.0f32, 0.5, 1.0] {
            let prep = PreparedToneMapRolloff::new(ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::FilmicShoulder,
                shoulder,
                ..ToneMapRolloffParams::default()
            });
            let knee = prep.curve_params()[0];
            let h = 1.0e-3f32;
            let fm = filmic_shoulder_partial(knee - h, knee);
            let f0 = filmic_shoulder_partial(knee, knee);
            let fp = filmic_shoulder_partial(knee + h, knee);
            assert!((f0 - fm).abs() < 5e-3 && (fp - f0).abs() < 5e-3);
            let dl = (f0 - fm) / h;
            let dr = (fp - f0) / h;
            assert!(
                (dl - dr).abs() < 2e-2,
                "shoulder={shoulder} knee={knee}: dl={dl} dr={dr}"
            );
        }

        // AgXSoft retains more highlight headroom than AgXPunchy; FlatLog lifts deep shadows.
        let soft = eval_tone_map_rolloff(
            ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::AgXSoft,
                white_point: 8.0,
                shoulder: 0.8,
                ..ToneMapRolloffParams::default()
            },
            [4.0, 4.0, 4.0, 1.0],
        );
        let punchy = eval_tone_map_rolloff(
            ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::AgXPunchy,
                white_point: 8.0,
                shoulder: 0.5,
                ..ToneMapRolloffParams::default()
            },
            [4.0, 4.0, 4.0, 1.0],
        );
        assert!(soft[0] < punchy[0], "soft={} punchy={}", soft[0], punchy[0]);
        let flat_dark = eval_tone_map_rolloff(
            ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::FlatLog,
                white_point: 16.0,
                shoulder: 0.7,
                ..ToneMapRolloffParams::default()
            },
            [0.02, 0.02, 0.02, 1.0],
        );
        let agx_dark = eval_tone_map(
            ToneMapParams {
                curve: ToneMapCurve::AgX,
                ..ToneMapParams::default()
            },
            [0.02, 0.02, 0.02, 1.0],
        );
        assert!(
            flat_dark[0] > agx_dark[0],
            "flat={} agx={}",
            flat_dark[0],
            agx_dark[0]
        );

        // Validation rejects out-of-range / non-finite parameters.
        for bad in [
            ToneMapRolloffParams {
                shoulder: -0.01,
                ..ToneMapRolloffParams::default()
            },
            ToneMapRolloffParams {
                shoulder: 1.01,
                ..ToneMapRolloffParams::default()
            },
            ToneMapRolloffParams {
                shoulder: f32::NAN,
                ..ToneMapRolloffParams::default()
            },
            ToneMapRolloffParams {
                white_point: 0.0,
                ..ToneMapRolloffParams::default()
            },
            ToneMapRolloffParams {
                exposure_ev: f32::INFINITY,
                ..ToneMapRolloffParams::default()
            },
            ToneMapRolloffParams {
                chroma_preserve: 1.5,
                ..ToneMapRolloffParams::default()
            },
        ] {
            assert!(bad.validate().is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn local_tone_map_rolloff_noop_tiny_adversarial_and_budget() {
        let budget = ResourceBudget::default();
        let rolloff = ToneMapRolloffParams {
            curve: ToneMapRolloffCurve::AgXSoft,
            exposure_ev: 0.5,
            white_point: 8.0,
            shoulder: 0.7,
            chroma_preserve: 0.5,
        };
        let noop = LocalToneMapRolloffParams {
            rolloff,
            shadows: 0.0,
            highlights: 0.0,
            detail: 1.0,
            ..LocalToneMapRolloffParams::default()
        };
        assert!(noop.is_local_noop());
        let src = vec![
            [0.01, 0.02, 0.03, 0.4],
            [0.2, 0.3, 0.1, 0.8],
            [4.0, 2.0, 1.0, 1.0],
            [f32::NAN, f32::INFINITY, -1.0, 0.5],
        ];
        let mut a = src.clone();
        let mut b = src.clone();
        apply_local_tone_map_rolloff_rgba_f32(2, 2, &mut a, noop, &budget).unwrap();
        apply_tone_map_rolloff_rgba_f32(2, 2, &mut b, rolloff).unwrap();
        assert_eq!(a, b);

        // Shadow lift and highlight compression work in the expected direction.
        let active = LocalToneMapRolloffParams {
            rolloff,
            radius: 2,
            edge_eps: 0.02,
            shadows: 0.6,
            highlights: -0.6,
            detail: 1.0,
        };
        let mut dark_hi = vec![[0.02, 0.02, 0.02, 1.0]; 16];
        for px in &mut dark_hi[8..] {
            *px = [3.5, 3.5, 3.5, 1.0];
        }
        let mut base = dark_hi.clone();
        apply_tone_map_rolloff_rgba_f32(4, 4, &mut base, rolloff).unwrap();
        apply_local_tone_map_rolloff_rgba_f32(4, 4, &mut dark_hi, active, &budget).unwrap();
        assert!(dark_hi[0][0] > base[0][0], "shadow should lift");
        assert!(dark_hi[15][0] < base[15][0], "highlight should compress");

        // Tiny dims, extreme radii (1 and 64), and NaN/Inf stay finite.
        for &(w, h) in &[(1u32, 1u32), (1, 3), (3, 1)] {
            for radius in [1u32, 64] {
                let mut buf = vec![[f32::NAN, -2.0, f32::INFINITY, 0.75]; (w * h) as usize];
                let p = LocalToneMapRolloffParams { radius, ..active };
                apply_local_tone_map_rolloff_rgba_f32(w, h, &mut buf, p, &budget).unwrap();
                for px in &buf {
                    assert_eq!(px[3].to_bits(), 0.75f32.to_bits());
                    assert!(
                        px[..3]
                            .iter()
                            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    );
                }
            }
        }

        // Tight ResourceBudget rejects before allocating scratch.
        let tight = ResourceBudget {
            max_live_bytes: 128,
            max_total_bytes: 128,
            ..budget
        };
        let mut big = vec![[0.2, 0.2, 0.2, 1.0]; 16 * 16];
        assert!(matches!(
            apply_local_tone_map_rolloff_rgba_f32(16, 16, &mut big, active, &tight),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }
}
