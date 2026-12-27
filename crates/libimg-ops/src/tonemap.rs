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

    // 4 f32 scratch planes (`l`, `tmp`, `a`, `b`) = 16 B/px, plus the caller's 16 B/px RGBA image.
    let scratch_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("local_tone_map_scratch", Some(px_u64), Some(16)))?;
    let total_live = scratch_bytes
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("local_tone_map_live", Some(scratch_bytes), Some(2)))?;
    budget.check_alloc_bytes(total_live)?;

    let w = width as usize;
    let h = height as usize;
    let r = params.radius as usize;
    let exp_gain = 2.0f32.powf(params.global.exposure_ev);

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

    // `a` <- mean(L), `b` <- mean(L^2) (temporarily storing L^2 in `b` before box_mean).
    box_mean_2d(&l, &mut tmp, &mut a, w, h, r);
    for i in 0..n {
        b[i] = l[i] * l[i];
    }
    box_mean_2d_inplace(&mut b, &mut tmp, w, h, r);

    // Self-guided linear coefficients: a = var / (var + eps), b = (1 - a) * mean_I.
    let eps = params.edge_eps;
    for i in 0..n {
        let mean_i = a[i];
        let var_i = (b[i] - mean_i * mean_i).max(0.0);
        let ai = var_i / (var_i + eps);
        a[i] = ai;
        b[i] = (1.0 - ai) * mean_i;
    }

    // Smooth coefficients: `a` <- mean(a), `b` <- mean(b).
    box_mean_2d_inplace(&mut a, &mut tmp, w, h, r);
    box_mean_2d_inplace(&mut b, &mut tmp, w, h, r);

    let shadow_scale = params.shadows * 1.5 * core::f32::consts::LN_2;
    let highlight_scale = params.highlights * 1.5 * core::f32::consts::LN_2;
    let detail_gain = params.detail;
    let global_post = PreparedToneMap::new(ToneMapParams {
        exposure_ev: 0.0,
        ..params.global
    });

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
        *px = global_post.eval_pixel([sr, sg, sb, px[3]]);
    }

    Ok(())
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
