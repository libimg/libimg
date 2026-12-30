//! Deterministic `OKLab` `LookProfile` extraction, bounded parametric solver,
//! outlier detection, and burst/temporal sequence smoothing (`#![forbid(unsafe_code)]`).
//!
//! Designed for `< 3 ms` execution per `256–512 px` linear `RGBA_F32` proxy with
//! zero ML weights, zero catalog/DB abstractions, and strict `ResourceBudget`
//! and `NaN`/`Inf` safety.

use core::f32::consts::TAU;

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::icc::ClutInterpolation;
use crate::lut::{CubeLut, LutApplyOptions, LutColorSpace};

/// Schema version for [`LookProfile`].
pub const LOOK_PROFILE_VERSION: u32 = 1;
/// Number of OKLab luminance quantiles (`p1, p5, p10, p25, p50, p75, p90, p95, p99`).
pub const LOOK_QUANTILE_COUNT: usize = 9;
/// Number of equal `45°` OKLCH hue sectors in [`ChromaticEnvelope`].
pub const LOOK_HUE_SECTORS: usize = 8;
/// Maximum long-edge dimension of the internal box-averaged solver proxy.
const PROXY_MAX_EDGE: usize = 48;
const CLIP_HIGH_THRESHOLD: f32 = 0.995;
const CRUSH_LOW_THRESHOLD: f32 = 1e-4;
const MAX_LINEAR_CLAMP: f32 = 64.0;
const NEUTRAL_CHROMA_MAX: f32 = 0.08;
pub(crate) const QUANTILE_PROBS: [f64; LOOK_QUANTILE_COUNT] =
    [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99];
const QUANTILE_WEIGHTS: [f64; LOOK_QUANTILE_COUNT] = [0.8, 1.0, 1.0, 1.4, 2.0, 1.4, 1.0, 1.0, 0.8];

/// Fast, deterministic, zero-`unsafe` cube root for non-negative finite `f32`
/// (IEEE-754 initial guess + 2 Newton-Raphson iterations; max rel err `< 1e-6`).
#[inline]
fn fast_cbrt_nonneg(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    if x < 1e-12 {
        return x.cbrt();
    }
    let mut y = f32::from_bits(x.to_bits() / 3 + 0x2a51_7d3c);
    y = (2.0 * y + x / (y * y)) * (1.0 / 3.0);
    y = (2.0 * y + x / (y * y)) * (1.0 / 3.0);
    y
}

/// Convert linear sRGB (D65) to `OKLab` `[L, a, b]` (Ottosson 2020).
/// Negative and non-finite inputs are clamped to `0.0`.
#[inline]
pub fn linear_srgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let r = if rgb[0].is_finite() && rgb[0] > 0.0 {
        rgb[0]
    } else {
        0.0
    };
    let g = if rgb[1].is_finite() && rgb[1] > 0.0 {
        rgb[1]
    } else {
        0.0
    };
    let b = if rgb[2].is_finite() && rgb[2] > 0.0 {
        rgb[2]
    } else {
        0.0
    };

    let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;

    let l_ = fast_cbrt_nonneg(l);
    let m_ = fast_cbrt_nonneg(m);
    let s_ = fast_cbrt_nonneg(s);

    [
        0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_,
        1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
    ]
}

/// Convert `OKLab` `[L, a, b]` back to linear sRGB (D65), clamping negative
/// and non-finite channels to `0.0`.
#[inline]
pub fn oklab_to_linear_srgb(lab: [f32; 3]) -> [f32; 3] {
    if !lab[0].is_finite() || !lab[1].is_finite() || !lab[2].is_finite() {
        return [0.0, 0.0, 0.0];
    }
    let l_ = (lab[0] + 0.396_337_78 * lab[1] + 0.215_803_76 * lab[2]).max(0.0);
    let m_ = (lab[0] - 0.105_561_346 * lab[1] - 0.063_854_17 * lab[2]).max(0.0);
    let s_ = (lab[0] - 0.089_484_18 * lab[1] - 1.291_485_5 * lab[2]).max(0.0);

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
    let g = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s;
    let b = -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s;
    [
        if r.is_finite() { r.max(0.0) } else { 0.0 },
        if g.is_finite() { g.max(0.0) } else { 0.0 },
        if b.is_finite() { b.max(0.0) } else { 0.0 },
    ]
}

/// Coarse scene-key classification derived from median `OKLab` lightness `p50`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneKey {
    LowKey,
    Neutral,
    HighKey,
}

impl SceneKey {
    fn from_p50(p50: f32) -> Self {
        if p50 < 0.35 {
            Self::LowKey
        } else if p50 > 0.72 {
            Self::HighKey
        } else {
            Self::Neutral
        }
    }
}

/// Target `OKLab` tonal envelope (`p1..p99`, slope, black lift, headroom).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TonalEnvelope {
    /// `OKLab` `L` percentiles `[p1, p5, p10, p25, p50, p75, p90, p95, p99]`.
    pub percentiles: [f32; LOOK_QUANTILE_COUNT],
    /// Midtone contrast slope `(p75 - p25) / 0.5`.
    pub midtone_slope: f32,
    /// Black-point lightness (`p1`).
    pub black_point: f32,
    /// Shadow headroom (`p10 - p1`).
    pub shadow_headroom: f32,
    /// Highlight headroom (`max(0, 1 - p95)`).
    pub highlight_headroom: f32,
    /// Classified scene key.
    pub scene_key: SceneKey,
}

/// Optional protected skin-tone hue/chroma corridor in `OKLCH`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkinCorridor {
    /// Lower hue bound in radians (`[-pi, pi]`, typically `~0.35`).
    pub hue_min_rad: f32,
    /// Upper hue bound in radians (`[-pi, pi]`, typically `~1.15`).
    pub hue_max_rad: f32,
    /// Target mean chroma within the corridor.
    pub target_chroma: f32,
    /// Blend weight in `[0, 1]` when anchoring `chroma_scale`.
    pub weight: f32,
}

/// Target `OKLab` chromatic envelope.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChromaticEnvelope {
    /// Mean `OKLab` `[a, b]` of low-chroma midtone pixels (neutral WB anchor).
    pub neutral_ab: [f32; 2],
    /// Mean `OKLab` chroma `hypot(a, b)` over valid pixels.
    pub global_chroma_mean: f32,
    /// 90th-percentile `OKLab` chroma over valid pixels.
    pub global_chroma_p90: f32,
    /// Mean chroma in shadows (`L < 0.35`).
    pub shadow_chroma: f32,
    /// Mean chroma in midtones (`0.35 <= L <= 0.70`).
    pub midtone_chroma: f32,
    /// Mean chroma in highlights (`L > 0.70`).
    pub highlight_chroma: f32,
    /// Mean chroma across 8 equal `45°` `OKLCH` hue sectors (`[0, 2*pi)`).
    pub hue_sector_chroma: [f32; LOOK_HUE_SECTORS],
    /// Optional protected skin-tone corridor.
    pub skin_corridor: Option<SkinCorridor>,
}

/// Parameter clamp bounds and outlier thresholds for [`solve_look_profile`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookBounds {
    pub max_ev_delta: f32,
    pub max_wb_temp_delta_k: f32,
    pub max_wb_tint_delta: f32,
    pub max_black_lift: f32,
    pub max_shadow_lift: f32,
    pub max_highlight_protect: f32,
    pub max_contrast_delta: f32,
    pub min_chroma_scale: f32,
    pub max_chroma_scale: f32,
    pub max_residual_l: f32,
    pub max_residual_c: f32,
    pub max_clipped_hl_pct: f32,
    pub max_key_delta: f32,
    pub bimodal_chroma_threshold: f32,
    pub monochrome_chroma_threshold: f32,
    pub regularization: f32,
}

impl Default for LookBounds {
    fn default() -> Self {
        Self {
            max_ev_delta: 2.5,
            max_wb_temp_delta_k: 2_000.0,
            max_wb_tint_delta: 50.0,
            max_black_lift: 0.15,
            max_shadow_lift: 0.25,
            max_highlight_protect: 0.25,
            max_contrast_delta: 0.5,
            min_chroma_scale: 0.5,
            max_chroma_scale: 1.6,
            max_residual_l: 0.08,
            max_residual_c: 0.06,
            max_clipped_hl_pct: 15.0,
            max_key_delta: 0.35,
            bimodal_chroma_threshold: 0.08,
            monochrome_chroma_threshold: 0.008,
            regularization: 0.002,
        }
    }
}

impl LookBounds {
    /// Validate that all bounds and thresholds are finite, non-negative, and ordered.
    pub fn validate(&self) -> ImgResult<()> {
        let nonneg = [
            (self.max_ev_delta, "max_ev_delta"),
            (self.max_wb_temp_delta_k, "max_wb_temp_delta_k"),
            (self.max_wb_tint_delta, "max_wb_tint_delta"),
            (self.max_black_lift, "max_black_lift"),
            (self.max_shadow_lift, "max_shadow_lift"),
            (self.max_highlight_protect, "max_highlight_protect"),
            (self.max_contrast_delta, "max_contrast_delta"),
            (self.min_chroma_scale, "min_chroma_scale"),
            (self.max_chroma_scale, "max_chroma_scale"),
            (self.max_residual_l, "max_residual_l"),
            (self.max_residual_c, "max_residual_c"),
            (self.max_clipped_hl_pct, "max_clipped_hl_pct"),
            (self.max_key_delta, "max_key_delta"),
            (self.bimodal_chroma_threshold, "bimodal_chroma_threshold"),
            (
                self.monochrome_chroma_threshold,
                "monochrome_chroma_threshold",
            ),
            (self.regularization, "regularization"),
        ];
        for (v, name) in nonneg {
            if !v.is_finite() || v < 0.0 {
                return Err(ImgError::malformed(
                    format!("LookBounds.{name} must be finite and >= 0, got {v}"),
                    None,
                ));
            }
        }
        if self.min_chroma_scale > self.max_chroma_scale {
            return Err(ImgError::malformed(
                "LookBounds.min_chroma_scale exceeds max_chroma_scale",
                None,
            ));
        }
        if self.max_ev_delta > 12.0 || self.max_clipped_hl_pct > 100.0 {
            return Err(ImgError::malformed(
                "LookBounds.max_ev_delta must be <= 12 and max_clipped_hl_pct <= 100",
                None,
            ));
        }
        Ok(())
    }
}

pub(crate) mod serde_clut_interp {
    use super::{ClutInterpolation, Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &ClutInterpolation, s: S) -> Result<S::Ok, S::Error> {
        let tag = match val {
            ClutInterpolation::Tetrahedral => "tetrahedral",
            ClutInterpolation::Trilinear => "trilinear",
        };
        s.serialize_str(tag)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<ClutInterpolation, D::Error> {
        let tag = String::deserialize(d)?;
        match tag.as_str() {
            "tetrahedral" => Ok(ClutInterpolation::Tetrahedral),
            "trilinear" => Ok(ClutInterpolation::Trilinear),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &["tetrahedral", "trilinear"],
            )),
        }
    }
}

/// Compact, `Copy` reference to an optional external 1D/3D `.cube` creative LUT
/// applied after [`EditDelta`] normalization.
///
/// Keeps [`LookProfile`] small and `Copy` (excluding the LUT table bytes); the
/// optional 32-byte `digest` holds a caller-supplied content hash (e.g. BLAKE3
/// or SHA-256) without coupling `libimg-ops` to a specific hash crate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CreativeLutRef {
    /// Optional 32-byte content digest identifying the referenced `.cube` LUT.
    #[serde(default)]
    pub digest: Option<[u8; 32]>,
    /// Working color encoding expected by the LUT.
    #[serde(default)]
    pub color_space: LutColorSpace,
    /// 3D interpolation mode (default [`ClutInterpolation::Tetrahedral`]).
    #[serde(with = "serde_clut_interp", default)]
    pub interpolation: ClutInterpolation,
    /// Blend strength in `[0.0, 1.0]` (`0.0` = bypass, `1.0` = full LUT).
    pub strength: f32,
}

impl Default for CreativeLutRef {
    fn default() -> Self {
        Self {
            digest: None,
            color_space: LutColorSpace::LinearSrgb,
            interpolation: ClutInterpolation::Tetrahedral,
            strength: 1.0,
        }
    }
}

impl CreativeLutRef {
    /// Convert this reference's evaluation settings into [`LutApplyOptions`].
    #[inline]
    pub const fn to_apply_options(self) -> LutApplyOptions {
        LutApplyOptions {
            interpolation: self.interpolation,
            color_space: self.color_space,
            strength: self.strength,
        }
    }

    /// Validate that `strength` is finite and lies in `0.0..=1.0`.
    pub fn validate(&self) -> ImgResult<()> {
        self.to_apply_options().validate()
    }

    /// Return `true` when `self.digest` is `None` or equals `actual`.
    #[inline]
    pub fn matches_digest(&self, actual: &[u8; 32]) -> bool {
        self.digest.is_none_or(|d| &d == actual)
    }
}

/// Compact, versioned, deterministic target look profile in `OKLab`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookProfile {
    pub version: u32,
    pub tonal: TonalEnvelope,
    pub chromatic: ChromaticEnvelope,
    pub bounds: LookBounds,
    /// Optional scene-key preservation weight in `[0, 1]` (`0.0` = match target
    /// envelope strictly; `1.0` = preserve source median lightness offset).
    pub scene_key_weight: f32,
    /// Optional creative `.cube` LUT reference applied after [`EditDelta`]
    /// normalization via [`apply_look_profile_rgba_f32`] or composed during
    /// [`solve_look_profile_with_lut`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creative_lut: Option<CreativeLutRef>,
}

impl LookProfile {
    /// Attach or clear the optional [`CreativeLutRef`] on this profile.
    #[inline]
    pub const fn with_creative_lut(mut self, creative_lut: Option<CreativeLutRef>) -> Self {
        self.creative_lut = creative_lut;
        self
    }

    /// Validate schema version, finiteness, monotonicity of quantiles, and bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if self.version != LOOK_PROFILE_VERSION {
            return Err(ImgError::unsupported(
                format!("unsupported LookProfile version {}", self.version),
                None,
            ));
        }
        if !self.scene_key_weight.is_finite() || !(0.0..=1.0).contains(&self.scene_key_weight) {
            return Err(ImgError::malformed(
                "LookProfile.scene_key_weight must be finite in 0..=1",
                None,
            ));
        }
        for (i, &p) in self.tonal.percentiles.iter().enumerate() {
            if !p.is_finite() || !(0.0..=4.0).contains(&p) {
                return Err(ImgError::malformed(
                    format!("LookProfile tonal percentile[{i}] out of range: {p}"),
                    None,
                ));
            }
            if i > 0 && p + 1e-6 < self.tonal.percentiles[i - 1] {
                return Err(ImgError::malformed(
                    "LookProfile tonal percentiles must be non-decreasing",
                    None,
                ));
            }
        }
        let ch = &self.chromatic;
        let finite_vals = [
            self.tonal.midtone_slope,
            self.tonal.black_point,
            self.tonal.shadow_headroom,
            self.tonal.highlight_headroom,
            ch.neutral_ab[0],
            ch.neutral_ab[1],
            ch.global_chroma_mean,
            ch.global_chroma_p90,
            ch.shadow_chroma,
            ch.midtone_chroma,
            ch.highlight_chroma,
        ];
        if finite_vals.iter().any(|v| !v.is_finite())
            || ch
                .hue_sector_chroma
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            || ch.global_chroma_mean < 0.0
        {
            return Err(ImgError::malformed(
                "LookProfile contains non-finite or negative chromatic/tonal value",
                None,
            ));
        }
        if let Some(sc) = ch.skin_corridor
            && (!sc.hue_min_rad.is_finite()
                || !sc.hue_max_rad.is_finite()
                || sc.hue_min_rad > sc.hue_max_rad
                || !sc.target_chroma.is_finite()
                || sc.target_chroma < 0.0
                || !sc.weight.is_finite()
                || !(0.0..=1.0).contains(&sc.weight))
        {
            return Err(ImgError::malformed(
                "LookProfile.chromatic.skin_corridor is invalid",
                None,
            ));
        }
        if let Some(ref lut_ref) = self.creative_lut {
            lut_ref.validate()?;
        }
        self.bounds.validate()
    }
}

/// Minimal parametric per-image adjustment produced by [`solve_look_profile`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EditDelta {
    /// Exposure shift in stops (`0.0` = identity).
    pub ev_delta: f32,
    /// Correlated color-temperature shift in Kelvin around D65 (`0.0` = identity;
    /// positive warms, negative cools).
    pub wb_temp_delta: f32,
    /// Green-magenta tint shift (`0.0` = identity; positive shifts toward magenta).
    pub wb_tint_delta: f32,
    /// `OKLab` lightness toe/black-point lift (`0.0` = identity).
    pub black_lift: f32,
    /// `OKLab` lightness shadow lift centered near `L = 0.25` (`0.0` = identity).
    pub shadow_lift: f32,
    /// `OKLab` lightness highlight adjustment centered near `L = 0.80`
    /// (positive pulls highlights down to protect headroom; `0.0` = identity).
    pub highlight_protect: f32,
    /// `OKLab` midtone contrast S-curve delta around `L = 0.5` (`0.0` = identity).
    pub contrast_delta: f32,
    /// Multiplicative `OKLab` chroma scale (`1.0` = identity).
    pub chroma_scale: f32,
}

impl EditDelta {
    /// Identity (no-op) edit delta.
    pub const fn identity() -> Self {
        Self {
            ev_delta: 0.0,
            wb_temp_delta: 0.0,
            wb_tint_delta: 0.0,
            black_lift: 0.0,
            shadow_lift: 0.0,
            highlight_protect: 0.0,
            contrast_delta: 0.0,
            chroma_scale: 1.0,
        }
    }

    /// Validate that all fields are finite and within safe numerical ranges.
    pub fn validate(&self) -> ImgResult<()> {
        let vals = [
            self.ev_delta,
            self.wb_temp_delta,
            self.wb_tint_delta,
            self.black_lift,
            self.shadow_lift,
            self.highlight_protect,
            self.contrast_delta,
            self.chroma_scale,
        ];
        if vals.iter().any(|v| !v.is_finite())
            || self.ev_delta.abs() > 16.0
            || self.chroma_scale < 0.0
            || self.chroma_scale > 16.0
        {
            return Err(ImgError::malformed(
                "EditDelta contains non-finite or out-of-range parameter",
                None,
            ));
        }
        Ok(())
    }
}

impl Default for EditDelta {
    fn default() -> Self {
        Self::identity()
    }
}

/// Classification outcome of [`solve_look_profile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveStatus {
    /// Solved strictly within bounds and all residual/outlier thresholds.
    Matched,
    /// One or more parameters hit a clamp bound, while residuals and scene
    /// diagnostics remained within outlier thresholds.
    Clamped,
    /// Frame diverged beyond safe automatic grading thresholds (inspect `reasons`).
    Outlier,
}

/// Structured reason code explaining a [`SolveStatus::Clamped`] or
/// [`SolveStatus::Outlier`] verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutlierReason {
    DegenerateInput,
    ClampedExposure,
    ClampedWhiteBalance,
    ClampedTone,
    ClampedChroma,
    HighLuminanceResidual,
    HighChromaResidual,
    ExcessiveClipping,
    ExtremeKey,
    MonochromeMismatch,
    BimodalMixedLighting,
}

impl OutlierReason {
    const fn is_hard_outlier(self) -> bool {
        !matches!(
            self,
            Self::ClampedExposure
                | Self::ClampedWhiteBalance
                | Self::ClampedTone
                | Self::ClampedChroma
        )
    }
}

/// Result returned by [`solve_look_profile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveResult {
    pub delta: EditDelta,
    /// Weighted RMS `OKLab` lightness residual across the 9 target quantiles.
    pub residual_l: f32,
    /// `OKLab` chromatic residual combining neutral-axis shift and chroma error.
    pub residual_c: f32,
    /// White-balance estimation confidence in `[0, 1]`.
    pub wb_confidence: f32,
    /// Post-edit clipped-highlight percentage (`0..=100`, any RGB `>= 0.995`).
    pub clipped_hl_pct: f32,
    pub status: SolveStatus,
    pub reasons: Vec<OutlierReason>,
}

/// Options controlling [`smooth_edit_deltas`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TemporalSmoothOptions {
    /// Half-window radius in frames (`0` = no smoothing, default `2`, max `64`).
    pub window_radius: usize,
    /// Smoothing blend strength in `[0, 1]` (`0.0` = identity, default `0.6`).
    pub strength: f32,
    /// Bilateral `|ΔEV|` threshold beyond which neighbor frames are excluded
    /// (prevents bleeding across scene cuts / exposure brackets; default `1.0`).
    pub max_ev_jump: f32,
    /// When `true` (default), `Outlier` frames keep their own delta and do not
    /// contribute weight to neighboring frames.
    pub skip_outliers: bool,
}

impl Default for TemporalSmoothOptions {
    fn default() -> Self {
        Self {
            window_radius: 2,
            strength: 0.6,
            max_ev_jump: 1.0,
            skip_outliers: true,
        }
    }
}

/// Luminance-preserving linear sRGB white-balance gains from `(temp_k, tint)`.
#[inline]
pub(crate) fn wb_gains(temp_delta_k: f32, tint_delta: f32) -> [f32; 3] {
    // Smooth, invertible log-domain mapping: +1000 K shifts R/B by ±0.25 stops
    // and +25 tint pulls G down by 0.15 stops (magenta), pre-luma-normalization.
    let t = (temp_delta_k * 0.000_25).clamp(-2.0, 2.0);
    let m = (tint_delta * 0.006).clamp(-1.5, 1.5);
    let r = t.exp2();
    let g = (-m).exp2();
    let b = (-t).exp2();
    let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(1e-6);
    let inv = 1.0 / y;
    [r * inv, g * inv, b * inv]
}

/// Smooth `OKLab` lightness shaping curve parameterized by
/// `(black_lift, shadow_lift, highlight_protect, contrast_delta)`.
#[inline]
fn shape_oklab_l(
    l_in: f32,
    black_lift: f32,
    shadow_lift: f32,
    highlight_protect: f32,
    contrast_delta: f32,
) -> f32 {
    let l = l_in.max(0.0);
    let u = l.min(1.0);
    let om = 1.0 - u;
    // Toe lift localized near 0, vanishing smoothly at 1.
    let w_black = om * om * om;
    // Shadow bell peaking near u = 0.25 (normalized peak ~1.0).
    let w_shadow = 9.481_482 * u * om * om * om;
    // Highlight shoulder peaking near u = 0.80, extending gently above 1.0.
    let w_hl = if l <= 1.0 {
        u * u * u * (1.0 - 0.5 * u) * 2.0
    } else {
        1.0
    };
    // Smooth zero-endpoint midtone contrast S-curve around 0.5.
    let w_contrast = (u - 0.5) * 4.0 * u * om;
    let out = l + black_lift * w_black + shadow_lift * w_shadow - highlight_protect * w_hl
        + contrast_delta * w_contrast;
    out.max(0.0)
}

#[inline]
pub(crate) fn apply_delta_pixel(rgb: [f32; 3], gains: [f32; 3], delta: &EditDelta) -> [f32; 3] {
    let r = if rgb[0].is_finite() && rgb[0] > 0.0 {
        rgb[0] * gains[0]
    } else {
        0.0
    };
    let g = if rgb[1].is_finite() && rgb[1] > 0.0 {
        rgb[1] * gains[1]
    } else {
        0.0
    };
    let b = if rgb[2].is_finite() && rgb[2] > 0.0 {
        rgb[2] * gains[2]
    } else {
        0.0
    };
    let lab = linear_srgb_to_oklab([r, g, b]);
    let l_out = shape_oklab_l(
        lab[0],
        delta.black_lift,
        delta.shadow_lift,
        delta.highlight_protect,
        delta.contrast_delta,
    );
    let a_out = lab[1] * delta.chroma_scale;
    let b_out = lab[2] * delta.chroma_scale;
    oklab_to_linear_srgb([l_out, a_out, b_out])
}

/// Apply a validated [`EditDelta`] in place to a linear sRGB `RGBA_F32` buffer,
/// preserving alpha and clamping negative/non-finite RGB samples to `0.0`.
pub fn apply_edit_delta_rgba_f32(rgba: &mut [[f32; 4]], delta: &EditDelta) -> ImgResult<()> {
    delta.validate()?;
    let ev = delta.ev_delta.exp2();
    let wb = wb_gains(delta.wb_temp_delta, delta.wb_tint_delta);
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    for px in rgba.iter_mut() {
        let out = apply_delta_pixel([px[0], px[1], px[2]], gains, delta);
        px[0] = out[0];
        px[1] = out[1];
        px[2] = out[2];
    }
    Ok(())
}

fn resolve_creative_lut<'a>(
    profile: &LookProfile,
    creative_lut: Option<&'a CubeLut>,
) -> ImgResult<Option<(&'a CubeLut, LutApplyOptions)>> {
    match (profile.creative_lut, creative_lut) {
        (Some(_), None) => Err(ImgError::malformed(
            "LookProfile references a creative LUT, but no CubeLut was supplied",
            None,
        )),
        (Some(r), Some(lut)) => {
            let opts = r.to_apply_options();
            opts.validate()?;
            Ok(Some((lut, opts)))
        }
        (None, Some(lut)) => Ok(Some((lut, LutApplyOptions::default()))),
        (None, None) => Ok(None),
    }
}

/// Apply `delta` normalization followed by `profile`'s optional creative
/// [`CubeLut`] transform in a single in-place pass over linear sRGB `RGBA_F32`,
/// preserving alpha.
///
/// Validates `profile`, `delta`, and LUT presence before mutating `rgba`. If
/// `profile.creative_lut` is `Some` and `creative_lut` is `None`, returns an
/// error; if `profile.creative_lut` is `None` and `creative_lut` is `Some`,
/// evaluates the supplied LUT with [`LutApplyOptions::default()`]. Does not
/// verify [`CreativeLutRef::digest`]; callers should check it beforehand via
/// [`CreativeLutRef::matches_digest`].
pub fn apply_look_profile_rgba_f32(
    rgba: &mut [[f32; 4]],
    profile: &LookProfile,
    delta: &EditDelta,
    creative_lut: Option<&CubeLut>,
) -> ImgResult<()> {
    profile.validate()?;
    delta.validate()?;
    let active_lut = resolve_creative_lut(profile, creative_lut)?;
    let Some((lut, opts)) = active_lut else {
        return apply_edit_delta_rgba_f32(rgba, delta);
    };
    let ev = delta.ev_delta.exp2();
    let wb = wb_gains(delta.wb_temp_delta, delta.wb_tint_delta);
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    for px in rgba.iter_mut() {
        let norm = apply_delta_pixel([px[0], px[1], px[2]], gains, delta);
        let out = lut.eval_rgb_with_opts_unchecked(norm, opts);
        px[0] = out[0];
        px[1] = out[1];
        px[2] = out[2];
    }
    Ok(())
}

struct ProxyData {
    pixels: Vec<[f32; 3]>,
    src_clipped_pct: f32,
    valid_fraction: f32,
}

fn build_proxy(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    budget: &ResourceBudget,
) -> ImgResult<ProxyData> {
    budget.validate()?;
    let px_u64 = budget.check_dimensions(width, height)?;
    if rgba.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "LookProfile pixel buffer length mismatch",
            None,
            px_u64,
            rgba.len() as u64,
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let long = w.max(h);
    let (pw, ph) = if long <= PROXY_MAX_EDGE {
        (w, h)
    } else {
        (
            ((w * PROXY_MAX_EDGE) / long).max(1),
            ((h * PROXY_MAX_EDGE) / long).max(1),
        )
    };
    let n = pw * ph;
    // Proxy pixels (12) + edited (12) + OKLab (12) + 2 f32 arrays (8) = 44 B/px.
    let scratch_bytes = (n as u64) * 44;
    budget.check_alloc_bytes(scratch_bytes)?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(n).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, scratch_bytes)
    })?;

    let mut total_sampled = 0u64;
    let mut total_valid = 0u64;
    let mut total_clipped = 0u64;

    let mut x_bounds = [(0usize, 0usize); PROXY_MAX_EDGE];
    for (px, slot) in x_bounds[..pw].iter_mut().enumerate() {
        let x0 = (px * w) / pw;
        let x1 = (((px + 1) * w) / pw).clamp(x0 + 1, w);
        *slot = (x0, x1);
    }

    for py in 0..ph {
        let y0 = (py * h) / ph;
        let y1 = (((py + 1) * h) / ph).clamp(y0 + 1, h);
        let mut sums = [[0.0f32; 3]; PROXY_MAX_EDGE];
        let mut cnts = [0u32; PROXY_MAX_EDGE];
        for y in y0..y1 {
            let full_row = &rgba[y * w..(y + 1) * w];
            for px in 0..pw {
                let (x0, x1) = x_bounds[px];
                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut cnt = 0u32;
                for p in &full_row[x0..x1] {
                    let (pr, pg, pb) = (p[0], p[1], p[2]);
                    if (0.0..=MAX_LINEAR_CLAMP).contains(&pr)
                        && (0.0..=MAX_LINEAR_CLAMP).contains(&pg)
                        && (0.0..=MAX_LINEAR_CLAMP).contains(&pb)
                    {
                        if pr >= CLIP_HIGH_THRESHOLD
                            || pg >= CLIP_HIGH_THRESHOLD
                            || pb >= CLIP_HIGH_THRESHOLD
                        {
                            total_clipped += 1;
                        }
                        sr += pr;
                        sg += pg;
                        sb += pb;
                        cnt += 1;
                    } else if pr.is_finite() && pg.is_finite() && pb.is_finite() {
                        let r = pr.clamp(0.0, MAX_LINEAR_CLAMP);
                        let g = pg.clamp(0.0, MAX_LINEAR_CLAMP);
                        let b = pb.clamp(0.0, MAX_LINEAR_CLAMP);
                        if r >= CLIP_HIGH_THRESHOLD
                            || g >= CLIP_HIGH_THRESHOLD
                            || b >= CLIP_HIGH_THRESHOLD
                        {
                            total_clipped += 1;
                        }
                        sr += r;
                        sg += g;
                        sb += b;
                        cnt += 1;
                    } else if (pr.is_infinite() && pr.is_sign_positive())
                        || (pg.is_infinite() && pg.is_sign_positive())
                        || (pb.is_infinite() && pb.is_sign_positive())
                    {
                        total_clipped += 1;
                    }
                }
                total_sampled += (x1 - x0) as u64;
                total_valid += u64::from(cnt);
                sums[px][0] += sr;
                sums[px][1] += sg;
                sums[px][2] += sb;
                cnts[px] += cnt;
            }
        }
        for px in 0..pw {
            let cnt = cnts[px];
            if cnt > 0 {
                let inv = 1.0 / (cnt as f32);
                let s = sums[px];
                pixels.push([s[0] * inv, s[1] * inv, s[2] * inv]);
            } else {
                pixels.push([0.0, 0.0, 0.0]);
            }
        }
    }

    let denom = total_sampled.max(1) as f64;
    Ok(ProxyData {
        pixels,
        src_clipped_pct: (((total_clipped as f64) * 100.0) / denom).clamp(0.0, 100.0) as f32,
        valid_fraction: ((total_valid as f64) / denom) as f32,
    })
}

pub(crate) fn sorted_quantile(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q * ((sorted.len() - 1) as f64);
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(sorted.len() - 1);
    let t = (pos - (i0 as f64)) as f32;
    sorted[i0] + (sorted[i1] - sorted[i0]) * t
}

pub(crate) fn tonal_from_percentiles(p: [f32; LOOK_QUANTILE_COUNT]) -> TonalEnvelope {
    TonalEnvelope {
        percentiles: p,
        midtone_slope: ((p[5] - p[3]) * 2.0).max(0.0),
        black_point: p[0],
        shadow_headroom: (p[2] - p[0]).max(0.0),
        highlight_headroom: (1.0 - p[7]).max(0.0),
        scene_key: SceneKey::from_p50(p[4]),
    }
}

struct ProxyStats {
    tonal: TonalEnvelope,
    chromatic: ChromaticEnvelope,
    neutral_rgb: [f32; 3],
    wb_confidence: f32,
    bimodal_sep: f32,
    skin_chroma: Option<f32>,
}

fn analyze_proxy(pixels: &[[f32; 3]], skin: Option<SkinCorridor>, full_chroma: bool) -> ProxyStats {
    let n = pixels.len();
    let mut labs = Vec::with_capacity(n);
    let mut l_vals = Vec::with_capacity(n);
    let mut c_vals = Vec::with_capacity(n);

    let mut unclipped_count = 0usize;
    for &rgb in pixels {
        let is_clip = rgb[0] >= CLIP_HIGH_THRESHOLD
            && rgb[1] >= CLIP_HIGH_THRESHOLD
            && rgb[2] >= CLIP_HIGH_THRESHOLD;
        let is_crush = rgb[0] <= CRUSH_LOW_THRESHOLD
            && rgb[1] <= CRUSH_LOW_THRESHOLD
            && rgb[2] <= CRUSH_LOW_THRESHOLD;
        if !is_clip && !is_crush {
            unclipped_count += 1;
        }
        labs.push(linear_srgb_to_oklab(rgb));
    }
    let use_mask = unclipped_count >= (n / 4).max(8);

    let mut neut_ab = [0.0f64; 2];
    let mut neut_ab_sq = 0.0f64;
    let mut neut_rgb = [0.0f64; 3];
    let mut neut_cnt = 0u64;

    let mut sh_c = (0.0f64, 0u64);
    let mut mid_c = (0.0f64, 0u64);
    let mut hi_c = (0.0f64, 0u64);
    let mut c_sum = 0.0f64;
    let mut sec_sum = [0.0f64; LOOK_HUE_SECTORS];
    let mut sec_cnt = [0u64; LOOK_HUE_SECTORS];
    let mut skin_acc = (0.0f64, 0u64);

    // Mid-luma chromaticity accumulators for 2x2 PCA bimodality test.
    let mut bm_a = 0.0f64;
    let mut bm_b = 0.0f64;
    let mut bm_cnt = 0u64;

    for (&rgb, &lab) in pixels.iter().zip(&labs) {
        let is_clip = rgb[0] >= CLIP_HIGH_THRESHOLD
            && rgb[1] >= CLIP_HIGH_THRESHOLD
            && rgb[2] >= CLIP_HIGH_THRESHOLD;
        let is_crush = rgb[0] <= CRUSH_LOW_THRESHOLD
            && rgb[1] <= CRUSH_LOW_THRESHOLD
            && rgb[2] <= CRUSH_LOW_THRESHOLD;
        if use_mask && (is_clip || is_crush) {
            continue;
        }
        let (l, a, b) = (lab[0], lab[1], lab[2]);
        let c = (a * a + b * b).sqrt();
        l_vals.push(l);
        c_vals.push(c);
        c_sum += f64::from(c);

        if l < 0.35 {
            sh_c.0 += f64::from(c);
            sh_c.1 += 1;
        } else if l <= 0.70 {
            mid_c.0 += f64::from(c);
            mid_c.1 += 1;
        } else {
            hi_c.0 += f64::from(c);
            hi_c.1 += 1;
        }

        if full_chroma && c > 0.005 {
            let hue = b.atan2(a);
            let h01 = if hue < 0.0 { hue + TAU } else { hue };
            let idx = ((h01 / TAU) * (LOOK_HUE_SECTORS as f32)) as usize;
            let idx = idx.min(LOOK_HUE_SECTORS - 1);
            sec_sum[idx] += f64::from(c);
            sec_cnt[idx] += 1;
            if let Some(sc) = skin
                && hue >= sc.hue_min_rad
                && hue <= sc.hue_max_rad
            {
                skin_acc.0 += f64::from(c);
                skin_acc.1 += 1;
            }
        }

        if (0.15..=0.90).contains(&l) {
            bm_a += f64::from(a);
            bm_b += f64::from(b);
            bm_cnt += 1;
            if c <= NEUTRAL_CHROMA_MAX {
                neut_ab[0] += f64::from(a);
                neut_ab[1] += f64::from(b);
                neut_ab_sq += f64::from(a * a + b * b);
                neut_rgb[0] += f64::from(rgb[0]);
                neut_rgb[1] += f64::from(rgb[1]);
                neut_rgb[2] += f64::from(rgb[2]);
                neut_cnt += 1;
            }
        }
    }

    l_vals.sort_unstable_by_key(|v| v.max(0.0).to_bits());
    if full_chroma {
        c_vals.sort_unstable_by_key(|v| v.max(0.0).to_bits());
    }
    let mut pcts = [0.0f32; LOOK_QUANTILE_COUNT];
    for (i, &q) in QUANTILE_PROBS.iter().enumerate() {
        pcts[i] = sorted_quantile(&l_vals, q);
    }
    let mean_c = if c_vals.is_empty() {
        0.0
    } else {
        (c_sum / (c_vals.len() as f64)) as f32
    };
    let p90_c = sorted_quantile(&c_vals, 0.90);
    let avg = |(s, k): (f64, u64)| -> f32 { if k > 0 { (s / (k as f64)) as f32 } else { 0.0 } };
    let mut hue_sector_chroma = [0.0f32; LOOK_HUE_SECTORS];
    for i in 0..LOOK_HUE_SECTORS {
        hue_sector_chroma[i] = avg((sec_sum[i], sec_cnt[i]));
    }

    let (neutral_ab, neutral_rgb, wb_confidence) = if neut_cnt > 0 {
        let inv = 1.0 / (neut_cnt as f64);
        let ma = neut_ab[0] * inv;
        let mb = neut_ab[1] * inv;
        let var = (neut_ab_sq * inv - (ma * ma + mb * mb)).max(0.0);
        let frac = (neut_cnt as f64) / (l_vals.len().max(1) as f64);
        let frac_conf = (frac / 0.15).min(1.0);
        let var_conf = 1.0 / (1.0 + var / 0.001_6);
        (
            [ma as f32, mb as f32],
            [
                (neut_rgb[0] * inv) as f32,
                (neut_rgb[1] * inv) as f32,
                (neut_rgb[2] * inv) as f32,
            ],
            (frac_conf * var_conf).clamp(0.0, 1.0) as f32,
        )
    } else {
        ([0.0, 0.0], [0.18, 0.18, 0.18], 0.0)
    };

    // Bimodal mixed-lighting detection via 1D Otsu split along the principal
    // chromaticity axis of mid-luminance pixels.
    let bimodal_sep = if full_chroma && bm_cnt >= 16 {
        let inv = 1.0 / (bm_cnt as f64);
        let ma = bm_a * inv;
        let mb = bm_b * inv;
        let mut caa = 0.0f64;
        let mut cbb = 0.0f64;
        let mut cab = 0.0f64;
        for (&rgb, &lab) in pixels.iter().zip(&labs) {
            if !(0.15..=0.90).contains(&lab[0]) {
                continue;
            }
            if use_mask
                && ((rgb[0] >= CLIP_HIGH_THRESHOLD
                    && rgb[1] >= CLIP_HIGH_THRESHOLD
                    && rgb[2] >= CLIP_HIGH_THRESHOLD)
                    || (rgb[0] <= CRUSH_LOW_THRESHOLD
                        && rgb[1] <= CRUSH_LOW_THRESHOLD
                        && rgb[2] <= CRUSH_LOW_THRESHOLD))
            {
                continue;
            }
            let da = f64::from(lab[1]) - ma;
            let db = f64::from(lab[2]) - mb;
            caa += da * da;
            cbb += db * db;
            cab += da * db;
        }
        let angle = 0.5 * (2.0 * cab).atan2(caa - cbb);
        let (ux, uy) = (angle.cos(), angle.sin());
        let mut lo = (0.0f64, 0u64);
        let mut hi = (0.0f64, 0u64);
        let mut tot_sq = 0.0f64;
        for (&rgb, &lab) in pixels.iter().zip(&labs) {
            if !(0.15..=0.90).contains(&lab[0]) {
                continue;
            }
            if use_mask
                && ((rgb[0] >= CLIP_HIGH_THRESHOLD
                    && rgb[1] >= CLIP_HIGH_THRESHOLD
                    && rgb[2] >= CLIP_HIGH_THRESHOLD)
                    || (rgb[0] <= CRUSH_LOW_THRESHOLD
                        && rgb[1] <= CRUSH_LOW_THRESHOLD
                        && rgb[2] <= CRUSH_LOW_THRESHOLD))
            {
                continue;
            }
            let p = (f64::from(lab[1]) - ma) * ux + (f64::from(lab[2]) - mb) * uy;
            tot_sq += p * p;
            if p < 0.0 {
                lo.0 += p;
                lo.1 += 1;
            } else {
                hi.0 += p;
                hi.1 += 1;
            }
        }
        let f_lo = (lo.1 as f64) * inv;
        let f_hi = (hi.1 as f64) * inv;
        let tot_var = tot_sq * inv;
        if f_lo >= 0.20 && f_hi >= 0.20 && tot_var > 1e-8 {
            let mu_lo = lo.0 / (lo.1 as f64);
            let mu_hi = hi.0 / (hi.1 as f64);
            let sep = mu_hi - mu_lo;
            let between_var = f_lo * f_hi * sep * sep;
            // Require strong bimodal separation (Otsu ratio >= 0.72 distinguishes
            // two sharp opposing illuminant clusters from a unimodal Gaussian ~0.64).
            if between_var / tot_var >= 0.72 {
                sep as f32
            } else {
                0.0
            }
        } else {
            0.0
        }
    } else {
        0.0
    };

    ProxyStats {
        tonal: tonal_from_percentiles(pcts),
        chromatic: ChromaticEnvelope {
            neutral_ab,
            global_chroma_mean: mean_c,
            global_chroma_p90: p90_c,
            shadow_chroma: avg(sh_c),
            midtone_chroma: avg(mid_c),
            highlight_chroma: avg(hi_c),
            hue_sector_chroma,
            skin_corridor: skin,
        },
        neutral_rgb,
        wb_confidence,
        bimodal_sep,
        skin_chroma: (skin_acc.1 >= 8).then(|| avg(skin_acc)),
    }
}

/// Build a [`LookProfile`] directly from a bounded, non-empty slice of finite
/// linear sRGB `[R, G, B]` samples (caller enforces `ResourceBudget` for
/// `samples.len() * 20` bytes of internal scratch).
pub(crate) fn look_profile_from_rgb_samples(samples: &[[f32; 3]]) -> LookProfile {
    let st = analyze_proxy(samples, None, true);
    LookProfile {
        version: LOOK_PROFILE_VERSION,
        tonal: st.tonal,
        chromatic: st.chromatic,
        bounds: LookBounds::default(),
        scene_key_weight: 0.0,
        creative_lut: None,
    }
}

/// Extract a [`LookProfile`] from a single linear sRGB `RGBA_F32` reference image.
pub fn extract_look_profile(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    budget: &ResourceBudget,
) -> ImgResult<LookProfile> {
    extract_look_profile_from_refs(&[(width, height, rgba)], budget)
}

/// Extract a [`LookProfile`] by averaging the `OKLab` envelopes of `1..=N`
/// linear sRGB `RGBA_F32` reference ("hero") frames.
pub fn extract_look_profile_from_refs(
    frames: &[(u32, u32, &[[f32; 4]])],
    budget: &ResourceBudget,
) -> ImgResult<LookProfile> {
    budget.validate()?;
    if frames.is_empty() {
        return Err(ImgError::malformed(
            "extract_look_profile_from_refs requires at least one frame",
            None,
        ));
    }
    let mut pcts = [0.0f64; LOOK_QUANTILE_COUNT];
    let mut nab = [0.0f64; 2];
    let mut gc_mean = 0.0f64;
    let mut gc_p90 = 0.0f64;
    let mut sh_c = 0.0f64;
    let mut mid_c = 0.0f64;
    let mut hi_c = 0.0f64;
    let mut sectors = [0.0f64; LOOK_HUE_SECTORS];

    for &(w, h, rgba) in frames {
        let proxy = build_proxy(w, h, rgba, budget)?;
        let st = analyze_proxy(&proxy.pixels, None, true);
        for (dst, &src) in pcts.iter_mut().zip(&st.tonal.percentiles) {
            *dst += f64::from(src);
        }
        nab[0] += f64::from(st.chromatic.neutral_ab[0]);
        nab[1] += f64::from(st.chromatic.neutral_ab[1]);
        gc_mean += f64::from(st.chromatic.global_chroma_mean);
        gc_p90 += f64::from(st.chromatic.global_chroma_p90);
        sh_c += f64::from(st.chromatic.shadow_chroma);
        mid_c += f64::from(st.chromatic.midtone_chroma);
        hi_c += f64::from(st.chromatic.highlight_chroma);
        for (dst, &src) in sectors.iter_mut().zip(&st.chromatic.hue_sector_chroma) {
            *dst += f64::from(src);
        }
    }

    let inv = 1.0 / (frames.len() as f64);
    let mut p_out = [0.0f32; LOOK_QUANTILE_COUNT];
    for i in 0..LOOK_QUANTILE_COUNT {
        let v = (pcts[i] * inv) as f32;
        p_out[i] = if i > 0 {
            v.max(p_out[i - 1])
        } else {
            v.max(0.0)
        };
    }
    let mut s_out = [0.0f32; LOOK_HUE_SECTORS];
    for i in 0..LOOK_HUE_SECTORS {
        s_out[i] = (sectors[i] * inv).max(0.0) as f32;
    }
    let profile = LookProfile {
        version: LOOK_PROFILE_VERSION,
        tonal: tonal_from_percentiles(p_out),
        chromatic: ChromaticEnvelope {
            neutral_ab: [(nab[0] * inv) as f32, (nab[1] * inv) as f32],
            global_chroma_mean: (gc_mean * inv).max(0.0) as f32,
            global_chroma_p90: (gc_p90 * inv).max(0.0) as f32,
            shadow_chroma: (sh_c * inv).max(0.0) as f32,
            midtone_chroma: (mid_c * inv).max(0.0) as f32,
            highlight_chroma: (hi_c * inv).max(0.0) as f32,
            hue_sector_chroma: s_out,
            skin_corridor: None,
        },
        bounds: LookBounds::default(),
        scene_key_weight: 0.0,
        creative_lut: None,
    };
    profile.validate()?;
    Ok(profile)
}

/// Solve a `5x5` linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_5x5(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> Option<[f64; 5]> {
    for col in 0..5 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (row, r) in a.iter().enumerate().skip(col + 1) {
            if r[col].abs() > best {
                best = r[col].abs();
                piv = row;
            }
        }
        if !best.is_finite() || best < 1e-12 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let piv_row = a[col];
        let inv = 1.0 / piv_row[col];
        for row in (col + 1)..5 {
            let f = a[row][col] * inv;
            for (dst, &pv) in a[row][col..5].iter_mut().zip(&piv_row[col..5]) {
                *dst -= f * pv;
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 5];
    for row in (0..5).rev() {
        let mut sum = b[row];
        for k in (row + 1)..5 {
            sum -= a[row][k] * x[k];
        }
        let v = sum / a[row][row];
        if !v.is_finite() {
            return None;
        }
        x[row] = v;
    }
    Some(x)
}

fn solve_wb(
    neutral_rgb: [f32; 3],
    target_ab: [f32; 2],
    confidence: f32,
    bounds: &LookBounds,
    active_lut: Option<(&CubeLut, LutApplyOptions)>,
) -> (f32, f32, bool) {
    if confidence <= 0.05 || (neutral_rgb[0] + neutral_rgb[1] + neutral_rgb[2]) < 1e-4 {
        return (0.0, 0.0, false);
    }
    let eval_ab = |tk: f32, tn: f32| -> [f64; 2] {
        let g = wb_gains(tk, tn);
        let mut rgb = [
            neutral_rgb[0] * g[0],
            neutral_rgb[1] * g[1],
            neutral_rgb[2] * g[2],
        ];
        if let Some((lut, opts)) = active_lut {
            rgb = lut.eval_rgb_with_opts_unchecked(rgb, opts);
        }
        let lab = linear_srgb_to_oklab(rgb);
        [f64::from(lab[1]), f64::from(lab[2])]
    };
    let mut tk = 0.0f32;
    let mut tn = 0.0f32;
    let mut clamped = false;
    let max_t = bounds.max_wb_temp_delta_k;
    let max_m = bounds.max_wb_tint_delta;
    let conf = f64::from(confidence);
    // Blend target softly toward current neutral when confidence is low.
    let init_ab = eval_ab(0.0, 0.0);
    let goal = [
        init_ab[0] + conf * (f64::from(target_ab[0]) - init_ab[0]),
        init_ab[1] + conf * (f64::from(target_ab[1]) - init_ab[1]),
    ];

    for _ in 0..6 {
        let cur = eval_ab(tk, tn);
        let ra = goal[0] - cur[0];
        let rb = goal[1] - cur[1];
        if ra * ra + rb * rb < 1e-10 {
            break;
        }
        let dt = 20.0f32;
        let dm = 0.5f32;
        let pt = eval_ab(tk + dt, tn);
        let pm = eval_ab(tk, tn + dm);
        let j00 = (pt[0] - cur[0]) / f64::from(dt);
        let j10 = (pt[1] - cur[1]) / f64::from(dt);
        let j01 = (pm[0] - cur[0]) / f64::from(dm);
        let j11 = (pm[1] - cur[1]) / f64::from(dm);

        // Scaled damped 2x2 normal equations.
        let h00 = j00 * j00 + j10 * j10 + 1e-11;
        let h01 = j00 * j01 + j10 * j11;
        let h11 = j01 * j01 + j11 * j11 + 1e-8;
        let g0 = j00 * ra + j10 * rb;
        let g1 = j01 * ra + j11 * rb;
        let det = h00 * h11 - h01 * h01;
        if !det.is_finite() || det.abs() < 1e-24 {
            break;
        }
        let step_t = ((h11 * g0 - h01 * g1) / det) as f32;
        let step_m = ((h00 * g1 - h01 * g0) / det) as f32;
        let next_t = tk + step_t;
        let next_m = tn + step_m;
        let ct = next_t.clamp(-max_t, max_t);
        let cm = next_m.clamp(-max_m, max_m);
        if (next_t - ct).abs() > 1.0 || (next_m - cm).abs() > 0.05 {
            clamped = true;
        }
        if (ct - tk).abs() < 0.25 && (cm - tn).abs() < 0.01 {
            tk = ct;
            tn = cm;
            break;
        }
        tk = ct;
        tn = cm;
    }
    let at_bound =
        (max_t > 0.0 && (tk.abs() + 1e-3 >= max_t)) || (max_m > 0.0 && (tn.abs() + 1e-3 >= max_m));
    (tk, tn, clamped && at_bound)
}

#[inline]
fn eval_tonal_q(l_src: f32, p: [f64; 5], active_lut: Option<(&CubeLut, LutApplyOptions)>) -> f64 {
    // Scaling linear RGB by 2^ev scales OKLab L by exactly 2^(ev / 3).
    let l_ev = l_src * ((p[0] as f32) * (1.0 / 3.0)).exp2();
    let l_shaped = shape_oklab_l(l_ev, p[1] as f32, p[2] as f32, p[3] as f32, p[4] as f32);
    if let Some((lut, opts)) = active_lut {
        let g = l_shaped * l_shaped * l_shaped;
        let mapped = lut.eval_rgb_with_opts_unchecked([g, g, g], opts);
        f64::from(linear_srgb_to_oklab(mapped)[0])
    } else {
        f64::from(l_shaped)
    }
}

fn solve_tonal(
    src_q: &[f32; LOOK_QUANTILE_COUNT],
    tgt_q: &[f32; LOOK_QUANTILE_COUNT],
    bounds: &LookBounds,
    active_lut: Option<(&CubeLut, LutApplyOptions)>,
) -> ([f64; 5], bool, bool) {
    let lim = [
        f64::from(bounds.max_ev_delta),
        f64::from(bounds.max_black_lift),
        f64::from(bounds.max_shadow_lift),
        f64::from(bounds.max_highlight_protect),
        f64::from(bounds.max_contrast_delta),
    ];
    // Regularization favors simple exposure shifts over aggressive local tone bends.
    let reg_base = f64::from(bounds.regularization);
    let reg = [
        reg_base * 0.25,
        reg_base * 4.0,
        reg_base * 4.0,
        reg_base * 4.0,
        reg_base * 2.0,
    ];

    let src_mid = if active_lut.is_some() {
        eval_tonal_q(src_q[4], [0.0; 5], active_lut)
    } else {
        f64::from(src_q[4])
    };
    let ev_raw = if src_mid > 0.02 && tgt_q[4] > 0.02 {
        3.0 * (f64::from(tgt_q[4]) / src_mid).log2()
    } else {
        0.0
    };
    let mut p = [ev_raw.clamp(-lim[0], lim[0]), 0.0, 0.0, 0.0, 0.0];
    let mut ev_clamped = (ev_raw - p[0]).abs() > 1e-4;
    let mut tone_clamped = false;

    let cost = |cand: [f64; 5]| -> f64 {
        let mut s = 0.0f64;
        for i in 0..LOOK_QUANTILE_COUNT {
            let r = eval_tonal_q(src_q[i], cand, active_lut) - f64::from(tgt_q[i]);
            s += QUANTILE_WEIGHTS[i] * r * r;
        }
        for k in 0..5 {
            s += reg[k] * cand[k] * cand[k];
        }
        s
    };

    let mut cur_cost = cost(p);
    let mut damp = 1e-3f64;
    let eps = [1e-3f64, 5e-4, 5e-4, 5e-4, 1e-3];

    for _ in 0..12 {
        let mut base = [0.0f64; LOOK_QUANTILE_COUNT];
        for i in 0..LOOK_QUANTILE_COUNT {
            base[i] = eval_tonal_q(src_q[i], p, active_lut);
        }
        let mut jac = [[0.0f64; 5]; LOOK_QUANTILE_COUNT];
        for k in 0..5 {
            let mut pk = p;
            pk[k] += eps[k];
            let inv = 1.0 / eps[k];
            for i in 0..LOOK_QUANTILE_COUNT {
                jac[i][k] = (eval_tonal_q(src_q[i], pk, active_lut) - base[i]) * inv;
            }
        }
        let mut h = [[0.0f64; 5]; 5];
        let mut g = [0.0f64; 5];
        for i in 0..LOOK_QUANTILE_COUNT {
            let w = QUANTILE_WEIGHTS[i];
            let r = base[i] - f64::from(tgt_q[i]);
            for a in 0..5 {
                let wja = w * jac[i][a];
                g[a] -= wja * r;
                for b in 0..5 {
                    h[a][b] += wja * jac[i][b];
                }
            }
        }
        for k in 0..5 {
            g[k] -= reg[k] * p[k];
            h[k][k] += reg[k] + damp * (1.0 + h[k][k]);
        }
        let Some(step) = solve_5x5(h, g) else {
            break;
        };
        let mut cand = [0.0f64; 5];
        let mut hit_ev = false;
        let mut hit_tone = false;
        let mut max_move = 0.0f64;
        for k in 0..5 {
            let raw = p[k] + step[k];
            let c = raw.clamp(-lim[k], lim[k]);
            if (raw - c).abs() > 1e-4 {
                if k == 0 {
                    hit_ev = true;
                } else {
                    hit_tone = true;
                }
            }
            max_move = max_move.max((c - p[k]).abs());
            cand[k] = c;
        }
        let nc = cost(cand);
        if nc < cur_cost {
            p = cand;
            cur_cost = nc;
            ev_clamped |= hit_ev;
            tone_clamped |= hit_tone;
            damp = (damp * 0.3).max(1e-6);
            if max_move < 1e-4 {
                break;
            }
        } else {
            damp *= 5.0;
            if damp > 1e4 {
                break;
            }
        }
    }

    let ev_at = lim[0] > 0.0 && p[0].abs() + 1e-4 >= lim[0];
    let tone_at = (1..5).any(|k| lim[k] > 0.0 && p[k].abs() + 1e-4 >= lim[k]);
    (p, ev_clamped && ev_at, tone_clamped && tone_at)
}

fn weighted_rms_l(a: &[f32; LOOK_QUANTILE_COUNT], b: &[f32; LOOK_QUANTILE_COUNT]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..LOOK_QUANTILE_COUNT {
        let d = f64::from(a[i]) - f64::from(b[i]);
        num += QUANTILE_WEIGHTS[i] * d * d;
        den += QUANTILE_WEIGHTS[i];
    }
    (num / den).sqrt() as f32
}

/// Deterministically solve for the minimal bounded [`EditDelta`] mapping a
/// linear sRGB `RGBA_F32` proxy toward `profile` in `OKLab` (pre-LUT
/// normalization; call [`apply_look_profile_rgba_f32`] to apply an attached
/// creative LUT afterward, or [`solve_look_profile_with_lut`] to solve against
/// a post-LUT target envelope).
pub fn solve_look_profile(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    profile: &LookProfile,
    budget: &ResourceBudget,
) -> ImgResult<SolveResult> {
    profile.validate()?;
    solve_look_profile_inner(width, height, rgba, profile, None, budget)
}

/// Deterministically solve for the minimal bounded [`EditDelta`] such that
/// applying `EditDelta` followed by `profile`'s creative [`CubeLut`] transform
/// matches `profile`'s target `OKLab` envelope.
///
/// Does not verify [`CreativeLutRef::digest`]; callers should check it
/// beforehand via [`CreativeLutRef::matches_digest`].
pub fn solve_look_profile_with_lut(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    profile: &LookProfile,
    creative_lut: Option<&CubeLut>,
    budget: &ResourceBudget,
) -> ImgResult<SolveResult> {
    profile.validate()?;
    let active_lut = resolve_creative_lut(profile, creative_lut)?;
    solve_look_profile_inner(width, height, rgba, profile, active_lut, budget)
}

fn solve_look_profile_inner(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    profile: &LookProfile,
    active_lut: Option<(&CubeLut, LutApplyOptions)>,
    budget: &ResourceBudget,
) -> ImgResult<SolveResult> {
    let proxy = build_proxy(width, height, rgba, budget)?;
    let bounds = &profile.bounds;
    let src_stats = analyze_proxy(&proxy.pixels, profile.chromatic.skin_corridor, true);

    // Guard degenerate (mostly non-finite, blown-out, or completely flat) proxies.
    let src_span = src_stats.tonal.percentiles[8] - src_stats.tonal.percentiles[0];
    let tgt_span = profile.tonal.percentiles[8] - profile.tonal.percentiles[0];
    if proxy.valid_fraction < 0.05
        || proxy.src_clipped_pct >= 95.0
        || (src_span < 1e-4 && tgt_span > 0.02)
        || (src_stats.tonal.percentiles[8] < 1e-4 && profile.tonal.percentiles[4] > 0.05)
    {
        let mut reasons = vec![OutlierReason::DegenerateInput];
        if proxy.src_clipped_pct > bounds.max_clipped_hl_pct {
            reasons.push(OutlierReason::ExcessiveClipping);
        }
        return Ok(SolveResult {
            delta: EditDelta::identity(),
            residual_l: weighted_rms_l(&src_stats.tonal.percentiles, &profile.tonal.percentiles),
            residual_c: (src_stats.chromatic.global_chroma_mean
                - profile.chromatic.global_chroma_mean)
                .abs(),
            wb_confidence: 0.0,
            clipped_hl_pct: proxy.src_clipped_pct,
            status: SolveStatus::Outlier,
            reasons,
        });
    }

    // 1. White balance (2D damped Gauss-Newton on neutral-axis anchor).
    let (wb_temp, wb_tint, wb_clamped) = solve_wb(
        src_stats.neutral_rgb,
        profile.chromatic.neutral_ab,
        src_stats.wb_confidence,
        bounds,
        active_lut,
    );

    // 2. Optional scene-key-adjusted target tonal quantiles + 5D damped Gauss-Newton.
    let key_shift =
        profile.scene_key_weight * (src_stats.tonal.percentiles[4] - profile.tonal.percentiles[4]);
    let mut tgt_q = profile.tonal.percentiles;
    if key_shift != 0.0 {
        for q in &mut tgt_q {
            *q = (*q + key_shift).clamp(0.0, 4.0);
        }
    }
    let (tp, ev_clamped, tone_clamped) =
        solve_tonal(&src_stats.tonal.percentiles, &tgt_q, bounds, active_lut);

    // 3. Chroma scale (1D regularized closed-form on post-WB/EV proxy).
    let ev_gain = (tp[0] as f32).exp2();
    let wb = wb_gains(wb_temp, wb_tint);
    let gains = [wb[0] * ev_gain, wb[1] * ev_gain, wb[2] * ev_gain];
    let mut post_c_sum = 0.0f64;
    for &rgb in &proxy.pixels {
        let mut scaled = [rgb[0] * gains[0], rgb[1] * gains[1], rgb[2] * gains[2]];
        if let Some((lut, opts)) = active_lut {
            scaled = lut.eval_rgb_with_opts_unchecked(scaled, opts);
        }
        let lab = linear_srgb_to_oklab(scaled);
        post_c_sum += f64::from((lab[1] * lab[1] + lab[2] * lab[2]).sqrt());
    }
    let post_c_mean = (post_c_sum / (proxy.pixels.len().max(1) as f64)) as f32;
    let src_is_mono = src_stats.chromatic.global_chroma_mean < bounds.monochrome_chroma_threshold;
    let tgt_is_mono = profile.chromatic.global_chroma_mean < bounds.monochrome_chroma_threshold;
    let (chroma_scale, chroma_clamped) = if post_c_mean < 1e-4 || src_is_mono {
        (
            1.0f32.clamp(bounds.min_chroma_scale, bounds.max_chroma_scale),
            false,
        )
    } else {
        let mut raw_scale = profile.chromatic.global_chroma_mean / post_c_mean;
        if let (Some(sc), Some(src_skin)) = (profile.chromatic.skin_corridor, src_stats.skin_chroma)
            && src_skin > 1e-3
            && sc.weight > 0.0
        {
            let skin_scale =
                sc.target_chroma / (src_skin * ((tp[0] as f32) / 3.0).exp2()).max(1e-3);
            raw_scale = raw_scale * (1.0 - sc.weight) + skin_scale * sc.weight;
        }
        // Mild pull toward 1.0 scaled by regularization.
        let reg_w = (bounds.regularization * 2.0).clamp(0.0, 0.25);
        raw_scale = raw_scale * (1.0 - reg_w) + reg_w;
        let clamped = raw_scale.clamp(bounds.min_chroma_scale, bounds.max_chroma_scale);
        (clamped, (raw_scale - clamped).abs() > 1e-4)
    };

    let delta = EditDelta {
        ev_delta: tp[0] as f32,
        wb_temp_delta: wb_temp,
        wb_tint_delta: wb_tint,
        black_lift: tp[1] as f32,
        shadow_lift: tp[2] as f32,
        highlight_protect: tp[3] as f32,
        contrast_delta: tp[4] as f32,
        chroma_scale,
    };

    // 4. Evaluate exact post-edit residuals and clipping on the proxy.
    let mut edited = Vec::with_capacity(proxy.pixels.len());
    let mut post_clip = 0u64;
    for &rgb in &proxy.pixels {
        let mut out = apply_delta_pixel(rgb, gains, &delta);
        if let Some((lut, opts)) = active_lut {
            out = lut.eval_rgb_with_opts_unchecked(out, opts);
        }
        if out[0] >= CLIP_HIGH_THRESHOLD
            || out[1] >= CLIP_HIGH_THRESHOLD
            || out[2] >= CLIP_HIGH_THRESHOLD
        {
            post_clip += 1;
        }
        edited.push(out);
    }
    let post_stats = analyze_proxy(&edited, None, false);
    let residual_l = weighted_rms_l(&post_stats.tonal.percentiles, &tgt_q);
    let da = post_stats.chromatic.neutral_ab[0] - profile.chromatic.neutral_ab[0];
    let db = post_stats.chromatic.neutral_ab[1] - profile.chromatic.neutral_ab[1];
    let dc = post_stats.chromatic.global_chroma_mean - profile.chromatic.global_chroma_mean;
    let residual_c = (da * da + db * db + dc * dc).sqrt();
    let post_clip_pct = (((post_clip as f64) * 100.0) / (proxy.pixels.len().max(1) as f64)) as f32;
    let clipped_hl_pct = post_clip_pct.max(proxy.src_clipped_pct).clamp(0.0, 100.0);

    // 5. Collect structured clamp and outlier reasons.
    let mut reasons = Vec::new();
    if ev_clamped {
        reasons.push(OutlierReason::ClampedExposure);
    }
    if wb_clamped {
        reasons.push(OutlierReason::ClampedWhiteBalance);
    }
    if tone_clamped {
        reasons.push(OutlierReason::ClampedTone);
    }
    if chroma_clamped {
        reasons.push(OutlierReason::ClampedChroma);
    }
    if residual_l > bounds.max_residual_l {
        reasons.push(OutlierReason::HighLuminanceResidual);
    }
    if residual_c > bounds.max_residual_c {
        reasons.push(OutlierReason::HighChromaResidual);
    }
    if clipped_hl_pct > bounds.max_clipped_hl_pct {
        reasons.push(OutlierReason::ExcessiveClipping);
    }
    let key_delta = (src_stats.tonal.percentiles[4] - profile.tonal.percentiles[4]).abs();
    if key_delta > bounds.max_key_delta {
        reasons.push(OutlierReason::ExtremeKey);
    }
    let mono_hi = bounds.monochrome_chroma_threshold * 3.0;
    if (src_is_mono && profile.chromatic.global_chroma_mean >= mono_hi)
        || (tgt_is_mono && src_stats.chromatic.global_chroma_mean >= mono_hi)
    {
        reasons.push(OutlierReason::MonochromeMismatch);
    }
    if src_stats.bimodal_sep > 0.0 && src_stats.bimodal_sep >= bounds.bimodal_chroma_threshold {
        reasons.push(OutlierReason::BimodalMixedLighting);
    }

    let status = if reasons.iter().any(|r| r.is_hard_outlier()) {
        SolveStatus::Outlier
    } else if !reasons.is_empty() {
        SolveStatus::Clamped
    } else {
        SolveStatus::Matched
    };

    Ok(SolveResult {
        delta,
        residual_l,
        residual_c,
        wb_confidence: src_stats.wb_confidence,
        clipped_hl_pct,
        status,
        reasons,
    })
}

/// Smooth a burst/temporal sequence of [`SolveResult`] deltas using a
/// deterministic Gaussian-weighted bilateral window that avoids bleeding across
/// large exposure jumps or `Outlier` frames.
pub fn smooth_edit_deltas(
    results: &[SolveResult],
    options: &TemporalSmoothOptions,
) -> ImgResult<Vec<EditDelta>> {
    if options.window_radius > 64 {
        return Err(ImgError::malformed_bounds(
            "TemporalSmoothOptions.window_radius must be <= 64",
            None,
            64,
            options.window_radius as u64,
        ));
    }
    if !options.strength.is_finite()
        || !(0.0..=1.0).contains(&options.strength)
        || !options.max_ev_jump.is_finite()
        || options.max_ev_jump < 0.0
    {
        return Err(ImgError::malformed(
            "TemporalSmoothOptions requires strength in 0..=1 and finite max_ev_jump >= 0",
            None,
        ));
    }
    for r in results {
        r.delta.validate()?;
    }
    if results.is_empty() || options.window_radius == 0 || options.strength == 0.0 {
        return Ok(results.iter().map(|r| r.delta).collect());
    }

    let rad = options.window_radius;
    let sigma = (rad as f64) * 0.6 + 0.25;
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let alpha = f64::from(options.strength);

    let mut out = Vec::with_capacity(results.len());
    for (i, cur) in results.iter().enumerate() {
        if options.skip_outliers && cur.status == SolveStatus::Outlier {
            out.push(cur.delta);
            continue;
        }
        let lo = i.saturating_sub(rad);
        let hi = (i + rad + 1).min(results.len());
        let mut acc = [0.0f64; 8];
        let mut wsum = 0.0f64;
        for (j, nb) in results.iter().enumerate().take(hi).skip(lo) {
            if j != i {
                if options.skip_outliers && nb.status == SolveStatus::Outlier {
                    continue;
                }
                if (nb.delta.ev_delta - cur.delta.ev_delta).abs() > options.max_ev_jump {
                    continue;
                }
            }
            let dist = (i.abs_diff(j)) as f64;
            let w = (-dist * dist * inv_2s2).exp();
            let d = nb.delta;
            acc[0] += w * f64::from(d.ev_delta);
            acc[1] += w * f64::from(d.wb_temp_delta);
            acc[2] += w * f64::from(d.wb_tint_delta);
            acc[3] += w * f64::from(d.black_lift);
            acc[4] += w * f64::from(d.shadow_lift);
            acc[5] += w * f64::from(d.highlight_protect);
            acc[6] += w * f64::from(d.contrast_delta);
            acc[7] += w * f64::from(d.chroma_scale);
            wsum += w;
        }
        let inv = 1.0 / wsum.max(1e-12);
        let blend = |orig: f32, avg: f64| -> f32 {
            (f64::from(orig) * (1.0 - alpha) + avg * inv * alpha) as f32
        };
        let c = cur.delta;
        out.push(EditDelta {
            ev_delta: blend(c.ev_delta, acc[0]),
            wb_temp_delta: blend(c.wb_temp_delta, acc[1]),
            wb_tint_delta: blend(c.wb_tint_delta, acc[2]),
            black_lift: blend(c.black_lift, acc[3]),
            shadow_lift: blend(c.shadow_lift, acc[4]),
            highlight_protect: blend(c.highlight_protect, acc[5]),
            contrast_delta: blend(c.contrast_delta, acc[6]),
            chroma_scale: blend(c.chroma_scale, acc[7]),
        });
    }
    Ok(out)
}
