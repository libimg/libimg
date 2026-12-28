//! Clean-room, pure-image SmartRAW ISP stages for `libimg-raw`.
//!
//! All stages are strictly opt-in via [`SmartRawOptions`] on
//! [`crate::DevelopParams`] so default RAW/DNG development remains bit-exact
//! and retains the streaming Bayer fast path. No catalog, document, or UI
//! abstractions live here — only bounded pixel-domain image transforms:
//!
//! - **Highlight reconstruction** ([`HighlightRecoveryMode`],
//!   [`recover_highlights_rgba_f32`]): neutral clip, neighbor-guided
//!   color-ratio, and LCH-guided clipped-channel recovery in white-balanced
//!   linear camera RGB using calibrated per-channel WB clip thresholds to
//!   eliminate pink/magenta casts.
//! - **CFA-aware raw denoise** ([`RawDenoiseParams`],
//!   [`denoise_cfa_plane`], [`denoise_chroma_rgba_f32`], [`denoise_rgba_f32`]):
//!   pre-demosaic same-channel impulse (hot/dead pixel) rejection, Bayer `Gr`/`Gb`
//!   green equilibration, same-channel edge-preserving luma smoothing, and
//!   post-demosaic edge-preserving luma + opponent chroma denoising with detail
//!   retention and `Cr`/`Cb` chroma balance.
//! - **Scene-referred tone mapping** ([`RawToneMap`]): delegates directly to
//!   [`libimg_ops::tonemap`] (global `Reinhard`/`Aces`/`AgX`/`Filmic`, extended
//!   `AgXSoft`/`AgXPunchy`/`FilmicShoulder`/`FlatLog` highlight roll-off, or
//!   `O(N)` guided-filter local tone mapping).
//! - **Declarative pure-image presets** ([`SmartRawPreset`]): constructs clean
//!   [`SmartRawOptions`] values (`Neutral`, `HighlightSafe`, `HighIsoFilmic`,
//!   `FlatLog`, `Vivid`) for Bayer and X-Trans mosaics with zero sidecar or
//!   catalog state.

use libimg_core::{CfaPattern, ImgError, ImgResult, ResourceBudget};
use libimg_ops::tonemap::{
    LocalToneMapParams, LocalToneMapRolloffParams, ToneMapCurve, ToneMapParams,
    ToneMapRolloffCurve, ToneMapRolloffParams, apply_local_tone_map_rgba_f32,
    apply_local_tone_map_rolloff_rgba_f32, apply_tone_map_rgba_f32,
    apply_tone_map_rolloff_rgba_f32,
};
use serde::{Deserialize, Serialize};

use crate::dcp::{DngCameraProfile, LensCorrectionProfile};
use crate::dng_opcodes::OpcodePolicy;
use crate::unpack::{XTransPattern, bayer_channel_at, try_alloc_vec_filled, validate_cfa_pattern};

const fn default_true() -> bool {
    true
}

const fn default_hl_threshold() -> f32 {
    0.99
}

const fn default_one() -> f32 {
    1.0
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

/// Clipped-channel highlight reconstruction algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HighlightRecoveryMode {
    /// Disabled (default; preserves unrecovered WB-linear highlights).
    #[default]
    None,
    /// Clamp every WB-linear channel to the lowest clipped channel threshold
    /// (`min_c(wb_gains[c] * threshold)`), yielding neutral highlights without cast.
    Clip,
    /// Reconstruct clipped channel(s) from unclipped channels using ratios
    /// gathered from nearby fully-unclipped pixels (falling back to neutral WB
    /// ratio `1.0` when no unclipped neighbor exists).
    ColorRatio,
    /// Reconstruct clipped luminance via color-ratio estimation while smoothly
    /// attenuating opponent LCH chroma toward neutral as saturation rises.
    Lch,
}

/// Parameters controlling clipped-channel highlight reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HighlightRecoveryParams {
    #[serde(default)]
    pub mode: HighlightRecoveryMode,
    /// Normalized pre-WB sensor saturation threshold in `(0.0, 1.0]` (default `0.99`).
    #[serde(default = "default_hl_threshold")]
    pub threshold: f32,
    /// Blend strength in `[0.0, 1.0]` between original (`0.0`) and recovered (`1.0`).
    #[serde(default = "default_one")]
    pub strength: f32,
}

impl Default for HighlightRecoveryParams {
    fn default() -> Self {
        Self {
            mode: HighlightRecoveryMode::None,
            threshold: default_hl_threshold(),
            strength: default_one(),
        }
    }
}

impl HighlightRecoveryParams {
    #[inline]
    pub const fn is_off(&self) -> bool {
        matches!(self.mode, HighlightRecoveryMode::None) || self.strength == 0.0
    }

    pub fn validate(&self) -> ImgResult<()> {
        if !self.threshold.is_finite() || self.threshold <= 0.0 || self.threshold > 1.0 {
            return Err(ImgError::malformed(
                "highlight_recovery threshold must be finite and in (0.0, 1.0]",
                None,
            ));
        }
        if !self.strength.is_finite() || !(0.0..=1.0).contains(&self.strength) {
            return Err(ImgError::malformed(
                "highlight_recovery strength must be finite and in [0.0, 1.0]",
                None,
            ));
        }
        Ok(())
    }
}

/// Parameters for CFA-aware pre-demosaic and luma-preserving chroma denoising.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawDenoiseParams {
    /// Same-channel impulse (hot/dead pixel) rejection threshold in `[0.0, 1.0]`
    /// (`0.0` = disabled). When `> 0.0`, isolated outliers outside the neighbor
    /// `[min, max]` band with `|v - median| > threshold * (median + 0.05)` are
    /// replaced with the same-channel median.
    #[serde(default)]
    pub impulse_threshold: f32,
    /// Bayer `Gr`/`Gb` green-equilibration relative threshold in `[0.0, 1.0]`
    /// (`0.0` = disabled). Ignored on non-Bayer (X-Trans) mosaics.
    #[serde(default)]
    pub green_equilibration: f32,
    /// Pre-demosaic same-channel edge-preserving smoothing strength in `[0.0, 1.0]`
    /// (`0.0` = disabled).
    #[serde(default)]
    pub luma_strength: f32,
    /// Post-demosaic luma-guided opponent chroma denoise strength in `[0.0, 1.0]`
    /// (`0.0` = disabled). Preserves Rec.709 luminance when `post_luma_strength == 0.0`.
    #[serde(default)]
    pub chroma_strength: f32,
    /// Edge and fine-texture preservation in `[0.0, 1.0]` (`0.0` = default, preserving
    /// baseline bilateral behavior bit-exact). Higher values tighten bilateral range
    /// sigmas and retain up to `50%` of the high-frequency luminance residual.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub detail_preserve: f32,
    /// Opponent chroma smoothing bias in `[-1.0, 1.0]` (`0.0` = equal `Cr`/`Cb`).
    /// Positive values increase `Cb` (blue-channel) smoothing and reduce `Cr`
    /// (red-channel) smoothing; negative values do the opposite.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub chroma_balance: f32,
    /// Post-demosaic 5×5 edge-preserving bilateral luminance denoise strength in
    /// `[0.0, 1.0]` (`0.0` = disabled). Applies in the same `Y/Cr/Cb` pass as
    /// `chroma_strength` (useful for high-ISO Bayer, X-Trans, and linear RGB RAWs).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub post_luma_strength: f32,
}

impl RawDenoiseParams {
    #[inline]
    pub const fn has_cfa_stage(&self) -> bool {
        self.impulse_threshold > 0.0 || self.green_equilibration > 0.0 || self.luma_strength > 0.0
    }

    /// Return `true` when post-demosaic RGBA luma or chroma denoising is active.
    #[inline]
    pub const fn has_rgba_stage(&self) -> bool {
        self.chroma_strength > 0.0 || self.post_luma_strength > 0.0
    }

    #[inline]
    pub const fn is_off(&self) -> bool {
        !self.has_cfa_stage() && !self.has_rgba_stage()
    }

    pub fn validate(&self) -> ImgResult<()> {
        for (name, v) in [
            ("impulse_threshold", self.impulse_threshold),
            ("green_equilibration", self.green_equilibration),
            ("luma_strength", self.luma_strength),
            ("chroma_strength", self.chroma_strength),
            ("detail_preserve", self.detail_preserve),
            ("post_luma_strength", self.post_luma_strength),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("raw denoise {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        if !self.chroma_balance.is_finite() || !(-1.0..=1.0).contains(&self.chroma_balance) {
            return Err(ImgError::malformed(
                "raw denoise chroma_balance must be finite and in [-1.0, 1.0]",
                None,
            ));
        }
        Ok(())
    }
}

/// Scene-referred tone-mapping stage selection for [`SmartRawOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum RawToneMap {
    /// Global pointwise tone mapping (ACES, AgX, Reinhard, Filmic).
    Global(ToneMapParams),
    /// Edge-aware guided-filter local tone mapping followed by a global curve.
    Local(LocalToneMapParams),
    /// Extended global filmic/AgX highlight roll-off or flat-log tone mapping.
    Rolloff(ToneMapRolloffParams),
    /// Edge-aware guided-filter local tone mapping followed by an extended roll-off curve.
    LocalRolloff(LocalToneMapRolloffParams),
}

impl RawToneMap {
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Global(p) => p.validate(),
            Self::Local(p) => p.validate(),
            Self::Rolloff(p) => p.validate(),
            Self::LocalRolloff(p) => p.validate(),
        }
    }

    /// Apply this tone-mapping stage in place to a `width × height` linear sRGB RGBA `f32` buffer.
    pub fn apply_rgba_f32(
        &self,
        width: u32,
        height: u32,
        pixels: &mut [[f32; 4]],
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        match *self {
            Self::Global(p) => apply_tone_map_rgba_f32(width, height, pixels, p),
            Self::Local(p) => apply_local_tone_map_rgba_f32(width, height, pixels, p, budget),
            Self::Rolloff(p) => apply_tone_map_rolloff_rgba_f32(width, height, pixels, p),
            Self::LocalRolloff(p) => {
                apply_local_tone_map_rolloff_rgba_f32(width, height, pixels, p, budget)
            }
        }
    }
}

/// Declarative, strictly pure-image SmartRAW ISP preset constructing a validated
/// [`SmartRawOptions`] value (no sidecar, catalog, or document state).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SmartRawPreset {
    /// Balanced, faithful rendering: mild hot-pixel & chroma cleanup, color-ratio
    /// highlight recovery, and standard AgX global tone mapping.
    #[default]
    Neutral,
    /// High-dynamic-range highlight protection: full LCH clipped-channel recovery,
    /// light edge-preserving denoise, and guided-filter local highlight compression
    /// into extended-headroom [`ToneMapRolloffCurve::AgXSoft`].
    HighlightSafe,
    /// Low-light / high-ISO rendering: LCH highlight recovery, stronger CFA +
    /// post-demosaic edge-preserving luma/chroma denoise biased slightly toward
    /// blue-channel (`Cb`) noise, and smooth `C1` [`ToneMapRolloffCurve::FilmicShoulder`].
    HighIsoFilmic,
    /// Wide-latitude logarithmic rendering for downstream grading: minimal denoise,
    /// color-ratio highlight recovery, and [`ToneMapRolloffCurve::FlatLog`].
    FlatLog,
    /// Richer contrast and gentle chroma lift with smooth highlight roll-off via
    /// [`ToneMapRolloffCurve::AgXPunchy`].
    Vivid,
}

impl SmartRawPreset {
    /// All built-in SmartRAW presets in canonical order.
    pub const ALL: [Self; 5] = [
        Self::Neutral,
        Self::HighlightSafe,
        Self::HighIsoFilmic,
        Self::FlatLog,
        Self::Vivid,
    ];

    /// Canonical lowercase identifier matching serde serialization.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::HighlightSafe => "highlight_safe",
            Self::HighIsoFilmic => "high_iso_filmic",
            Self::FlatLog => "flat_log",
            Self::Vivid => "vivid",
        }
    }

    /// Parse a canonical lowercase preset identifier.
    #[inline]
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "neutral" => Some(Self::Neutral),
            "highlight_safe" => Some(Self::HighlightSafe),
            "high_iso_filmic" => Some(Self::HighIsoFilmic),
            "flat_log" => Some(Self::FlatLog),
            "vivid" => Some(Self::Vivid),
            _ => None,
        }
    }

    /// Construct the preset's [`SmartRawOptions`] tuned for standard 2×2 Bayer mosaics.
    pub fn options(self) -> SmartRawOptions {
        match self {
            Self::Neutral => SmartRawOptions {
                highlight_recovery: HighlightRecoveryParams {
                    mode: HighlightRecoveryMode::ColorRatio,
                    threshold: 0.99,
                    strength: 0.85,
                },
                denoise: RawDenoiseParams {
                    impulse_threshold: 0.35,
                    green_equilibration: 0.02,
                    chroma_strength: 0.12,
                    detail_preserve: 0.5,
                    ..RawDenoiseParams::default()
                },
                tone_map: Some(RawToneMap::Global(ToneMapParams {
                    curve: ToneMapCurve::AgX,
                    exposure_ev: 0.0,
                    white_point: 4.0,
                    chroma_preserve: 0.6,
                })),
                ..SmartRawOptions::default()
            },
            Self::HighlightSafe => SmartRawOptions {
                highlight_recovery: HighlightRecoveryParams {
                    mode: HighlightRecoveryMode::Lch,
                    threshold: 0.96,
                    strength: 1.0,
                },
                denoise: RawDenoiseParams {
                    impulse_threshold: 0.30,
                    green_equilibration: 0.02,
                    chroma_strength: 0.18,
                    detail_preserve: 0.55,
                    chroma_balance: 0.10,
                    ..RawDenoiseParams::default()
                },
                tone_map: Some(RawToneMap::LocalRolloff(LocalToneMapRolloffParams {
                    rolloff: ToneMapRolloffParams {
                        curve: ToneMapRolloffCurve::AgXSoft,
                        exposure_ev: 0.15,
                        white_point: 8.0,
                        shoulder: 0.75,
                        chroma_preserve: 0.65,
                    },
                    radius: 8,
                    edge_eps: 0.04,
                    shadows: 0.15,
                    highlights: -0.45,
                    detail: 1.0,
                })),
                ..SmartRawOptions::default()
            },
            Self::HighIsoFilmic => SmartRawOptions {
                highlight_recovery: HighlightRecoveryParams {
                    mode: HighlightRecoveryMode::Lch,
                    threshold: 0.98,
                    strength: 0.9,
                },
                denoise: RawDenoiseParams {
                    impulse_threshold: 0.20,
                    green_equilibration: 0.04,
                    luma_strength: 0.35,
                    chroma_strength: 0.65,
                    detail_preserve: 0.45,
                    chroma_balance: 0.25,
                    post_luma_strength: 0.25,
                },
                tone_map: Some(RawToneMap::Rolloff(ToneMapRolloffParams {
                    curve: ToneMapRolloffCurve::FilmicShoulder,
                    exposure_ev: 0.0,
                    white_point: 6.0,
                    shoulder: 0.65,
                    chroma_preserve: 0.55,
                })),
                ..SmartRawOptions::default()
            },
            Self::FlatLog => SmartRawOptions {
                highlight_recovery: HighlightRecoveryParams {
                    mode: HighlightRecoveryMode::ColorRatio,
                    threshold: 0.98,
                    strength: 1.0,
                },
                denoise: RawDenoiseParams {
                    impulse_threshold: 0.40,
                    chroma_strength: 0.08,
                    detail_preserve: 0.7,
                    ..RawDenoiseParams::default()
                },
                tone_map: Some(RawToneMap::Rolloff(ToneMapRolloffParams {
                    curve: ToneMapRolloffCurve::FlatLog,
                    exposure_ev: 0.0,
                    white_point: 16.0,
                    shoulder: 0.5,
                    chroma_preserve: 0.35,
                })),
                ..SmartRawOptions::default()
            },
            Self::Vivid => SmartRawOptions {
                highlight_recovery: HighlightRecoveryParams {
                    mode: HighlightRecoveryMode::Lch,
                    threshold: 0.98,
                    strength: 0.9,
                },
                denoise: RawDenoiseParams {
                    impulse_threshold: 0.30,
                    green_equilibration: 0.02,
                    chroma_strength: 0.16,
                    detail_preserve: 0.55,
                    chroma_balance: 0.10,
                    ..RawDenoiseParams::default()
                },
                tone_map: Some(RawToneMap::Rolloff(ToneMapRolloffParams {
                    curve: ToneMapRolloffCurve::AgXPunchy,
                    exposure_ev: 0.65,
                    white_point: 6.0,
                    shoulder: 0.5,
                    chroma_preserve: 0.45,
                })),
                ..SmartRawOptions::default()
            },
        }
    }

    /// Construct the preset's [`SmartRawOptions`] adapted for `pattern`.
    ///
    /// On [`CfaPattern::XTrans6x6`] (5/9 green density, aperiodic 6×6 R/B spacing),
    /// Bayer `Gr`/`Gb` green equilibration is cleared (avoiding a no-op pass),
    /// pre-demosaic CFA luma smoothing is dialed back slightly, and detail
    /// preservation is nudged up to avoid smearing sparse same-channel R/B sites.
    pub fn options_for_cfa(self, pattern: CfaPattern) -> SmartRawOptions {
        let mut opts = self.options();
        if pattern == CfaPattern::XTrans6x6 {
            opts.denoise.green_equilibration = 0.0;
            opts.denoise.luma_strength *= 0.8;
            opts.denoise.chroma_strength = (opts.denoise.chroma_strength * 0.9).clamp(0.0, 1.0);
            opts.denoise.detail_preserve = (opts.denoise.detail_preserve + 0.05).clamp(0.0, 1.0);
        }
        opts
    }
}

/// Opt-in SmartRAW ISP, DNG opcode, DCP, and LCP configuration attached to
/// [`crate::DevelopParams`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmartRawOptions {
    /// Automatically apply DNG `OpcodeList1/2/3` in
    /// [`crate::decode_and_develop_dng`] when present in the DNG IFDs (default `true`).
    #[serde(default = "default_true")]
    pub apply_opcodes: bool,
    /// Policy for optional/unknown/preview DNG opcodes.
    #[serde(default)]
    pub opcode_policy: OpcodePolicy,
    /// When `true` and `dcp_profile` is `None`, use the DNG container's embedded
    /// dual-illuminant [`DngCameraProfile`] (default `false` to preserve
    /// bit-exact `ColorMatrix1` baseline output).
    #[serde(default)]
    pub use_embedded_dcp: bool,
    /// When `true`, apply the DNG/DCP `ProfileToneCurve` (`50940`) when present
    /// (default `false` to preserve bit-exact baseline output).
    #[serde(default)]
    pub apply_profile_tone_curve: bool,
    /// When `true`, crop developed DNG output to `DefaultCropOrigin`/`DefaultCropSize`
    /// (`50719`/`50720`) after demosaicing when present (default `false`).
    #[serde(default)]
    pub apply_default_crop: bool,
    /// When `true`, refine per-phase/per-channel black levels from DNG `MaskedAreas`
    /// (`50830`) optical-black strips when present and strictly below `white_level`
    /// (default `false`).
    #[serde(default)]
    pub refine_black_from_masked_areas: bool,
    /// Explicit dual-illuminant DNG/DCP camera color profile override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dcp_profile: Option<Box<DngCameraProfile>>,
    /// Optional pure-image lens correction profile (distortion, vignette, TCA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_profile: Option<Box<LensCorrectionProfile>>,
    /// Clipped-channel highlight reconstruction settings (off by default).
    #[serde(default)]
    pub highlight_recovery: HighlightRecoveryParams,
    /// CFA-aware impulse/green-equilibration/luma and chroma denoise (off by default).
    #[serde(default)]
    pub denoise: RawDenoiseParams,
    /// Optional scene-referred global or local tone-mapping stage (off by default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone_map: Option<RawToneMap>,
}

impl Default for SmartRawOptions {
    fn default() -> Self {
        Self {
            apply_opcodes: true,
            opcode_policy: OpcodePolicy::default(),
            use_embedded_dcp: false,
            apply_profile_tone_curve: false,
            apply_default_crop: false,
            refine_black_from_masked_areas: false,
            dcp_profile: None,
            lens_profile: None,
            highlight_recovery: HighlightRecoveryParams::default(),
            denoise: RawDenoiseParams::default(),
            tone_map: None,
        }
    }
}

impl SmartRawOptions {
    /// Construct [`SmartRawOptions`] from a declarative [`SmartRawPreset`].
    #[inline]
    pub fn from_preset(preset: SmartRawPreset) -> Self {
        preset.options()
    }

    /// Construct [`SmartRawOptions`] from a [`SmartRawPreset`] adapted for `pattern`.
    #[inline]
    pub fn from_preset_for_cfa(preset: SmartRawPreset, pattern: CfaPattern) -> Self {
        preset.options_for_cfa(pattern)
    }

    /// Return `true` when equal to [`SmartRawOptions::default()`].
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Return `true` when no SmartRAW ISP, DCP, LCP, or tone-map stage is active
    /// (allowing the streaming Bayer fast path when opcodes are absent/identity).
    #[inline]
    pub fn is_isp_noop(&self) -> bool {
        self.dcp_profile.is_none()
            && self
                .lens_profile
                .as_deref()
                .is_none_or(LensCorrectionProfile::is_identity)
            && self.highlight_recovery.is_off()
            && self.denoise.is_off()
            && self.tone_map.is_none()
    }

    /// Validate all nested SmartRAW parameters, profiles, and tone-map options.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some(dcp) = &self.dcp_profile {
            dcp.validate()?;
        }
        if let Some(lcp) = &self.lens_profile {
            lcp.validate()?;
        }
        self.highlight_recovery.validate()?;
        self.denoise.validate()?;
        if let Some(tm) = &self.tone_map {
            tm.validate()?;
        }
        Ok(())
    }
}

/// Reconstruct clipped highlight channels in place on a demosaiced,
/// white-balanced linear camera `[R, G, B, A]` `f32` image.
///
/// `wb_gains` are the per-channel white-balance multipliers applied to `[0, 1]`
/// sensor-normalized samples, so channel `c` is treated as saturated when
/// `px[c] >= wb_gains[c] * params.threshold`.
pub fn recover_highlights_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    wb_gains: [f32; 3],
    params: HighlightRecoveryParams,
) -> ImgResult<()> {
    params.validate()?;
    for (i, &g) in wb_gains.iter().enumerate() {
        if !g.is_finite() || g <= 0.0 {
            return Err(ImgError::malformed(
                format!("highlight_recovery wb_gains[{i}] must be finite and > 0"),
                None,
            ));
        }
    }
    let expected = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| ImgError::overflow("highlight_recovery_pixels", None, None))?;
    if width == 0 || height == 0 || pixels.len() as u64 != expected {
        return Err(ImgError::malformed_bounds(
            "highlight_recovery RGBA f32 slice length mismatch",
            None,
            expected,
            pixels.len() as u64,
        ));
    }
    if params.is_off() {
        return Ok(());
    }

    let clip = [
        wb_gains[0] * params.threshold,
        wb_gains[1] * params.threshold,
        wb_gains[2] * params.threshold,
    ];
    let min_clip = clip[0].min(clip[1]).min(clip[2]);
    let max_clip = clip[0].max(clip[1]).max(clip[2]);
    let strength = params.strength;
    let inv_s = 1.0 - strength;
    let w = width as usize;
    let h = height as usize;

    if params.mode == HighlightRecoveryMode::Clip {
        for px in pixels.iter_mut() {
            let orig = [px[0].max(0.0), px[1].max(0.0), px[2].max(0.0)];
            if orig[0] >= min_clip || orig[1] >= min_clip || orig[2] >= min_clip {
                for (c, &o) in orig.iter().enumerate() {
                    let rec = o.min(min_clip);
                    px[c] = if strength >= 1.0 || !o.is_finite() {
                        rec
                    } else {
                        o * inv_s + rec * strength
                    };
                }
            }
        }
        return Ok(());
    }

    // Only fully-unclipped neighbors (`n[c] < clip[c]` for all `c`) are sampled,
    // and reconstructed clipped pixels stay `>= clip[c]` on their clipped channel,
    // so in-place iteration is strictly order-independent with zero extra memory.
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let raw = pixels[idx];
            let orig = [
                sanitize_nonneg(raw[0]),
                sanitize_nonneg(raw[1]),
                sanitize_nonneg(raw[2]),
            ];
            let is_clip = [orig[0] >= clip[0], orig[1] >= clip[1], orig[2] >= clip[2]];
            let n_clip =
                usize::from(is_clip[0]) + usize::from(is_clip[1]) + usize::from(is_clip[2]);
            if n_clip == 0 {
                continue;
            }

            let ratio_rec = if n_clip == 3 {
                let white = max_clip.max(orig[0]).max(orig[1]).max(orig[2]);
                [white, white, white]
            } else {
                estimate_color_ratio(pixels, w, h, (x, y), orig, clip, is_clip)
            };

            let rec = match params.mode {
                HighlightRecoveryMode::ColorRatio => ratio_rec,
                HighlightRecoveryMode::Lch => {
                    let l_rec = rec709_luma(ratio_rec);
                    let cr = ratio_rec[0] - l_rec;
                    let cb = ratio_rec[2] - l_rec;
                    let chroma = (cr * cr + cb * cb).sqrt();
                    if chroma <= 1.0e-9 || n_clip == 3 {
                        [l_rec, l_rec, l_rec]
                    } else {
                        let span = (max_clip - min_clip).max(1.0e-4);
                        let sat_frac = ((l_rec - min_clip) / span).clamp(0.0, 1.0);
                        let chan_factor = ((3 - n_clip) as f32) / 3.0;
                        let fade = (1.0 - 0.85 * sat_frac) * chan_factor;
                        // Preserve hue angle `H = atan2(cb, cr)` while scaling chroma `C`.
                        let r = (l_rec + cr * fade).max(0.0);
                        let b = (l_rec + cb * fade).max(0.0);
                        let g = ((l_rec - 0.2126 * r - 0.0722 * b) / 0.7152).max(0.0);
                        // Keep at least one clipped channel >= clip so later neighbors ignore it.
                        [
                            if is_clip[0] { r.max(clip[0]) } else { r },
                            if is_clip[1] { g.max(clip[1]) } else { g },
                            if is_clip[2] { b.max(clip[2]) } else { b },
                        ]
                    }
                }
                HighlightRecoveryMode::None | HighlightRecoveryMode::Clip => orig,
            };

            let blend = |c: usize| {
                let v = orig[c] * inv_s + rec[c] * strength;
                if is_clip[c] { v.max(clip[c]) } else { v }
            };
            pixels[idx] = [blend(0), blend(1), blend(2), raw[3]];
        }
    }
    Ok(())
}

fn estimate_color_ratio(
    pixels: &[[f32; 4]],
    w: usize,
    h: usize,
    pos: (usize, usize),
    orig: [f32; 3],
    clip: [f32; 3],
    is_clip: [bool; 3],
) -> [f32; 3] {
    let (x, y) = pos;
    let y0 = y.saturating_sub(2);
    let y1 = (y + 3).min(h);
    let x0 = x.saturating_sub(2);
    let x1 = (x + 3).min(w);

    // Accumulate luminance-weighted unclipped neighbor RGB to infer local color ratio.
    let mut sum = [0.0f32; 3];
    let mut weight_sum = 0.0f32;
    for ny in y0..y1 {
        let row = &pixels[ny * w..ny * w + w];
        for np in &row[x0..x1] {
            let nr = np[0];
            let ng = np[1];
            let nb = np[2];
            if nr.is_finite()
                && ng.is_finite()
                && nb.is_finite()
                && nr > 1.0e-4
                && ng > 1.0e-4
                && nb > 1.0e-4
                && nr < clip[0]
                && ng < clip[1]
                && nb < clip[2]
            {
                let wt = rec709_luma([nr, ng, nb]);
                sum[0] += nr * wt;
                sum[1] += ng * wt;
                sum[2] += nb * wt;
                weight_sum += wt;
            }
        }
    }

    let mut max_unclipped = 0.0f32;
    let mut unclip_sum = 0.0f32;
    let mut unclip_cnt = 0.0f32;
    for c in 0..3 {
        if !is_clip[c] {
            max_unclipped = max_unclipped.max(orig[c]);
            unclip_sum += orig[c];
            unclip_cnt += 1.0;
        }
    }
    let unclip_mean = if unclip_cnt > 0.0 {
        unclip_sum / unclip_cnt
    } else {
        0.0
    };

    let mut out = orig;
    for c in 0..3 {
        if !is_clip[c] {
            continue;
        }
        let est = if weight_sum > 1.0e-6 {
            let mut acc = 0.0f32;
            let mut cnt = 0.0f32;
            for u in 0..3 {
                if !is_clip[u] && sum[u] > 1.0e-6 {
                    let ratio = (sum[c] / sum[u]).clamp(0.25, 4.0);
                    acc += orig[u] * ratio;
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 { acc / cnt } else { unclip_mean }
        } else {
            unclip_mean
        };
        let cap = (max_unclipped * 2.0).max(clip[c]);
        out[c] = est.clamp(clip[c], cap);
    }
    out
}

/// Apply pre-demosaic CFA-aware impulse rejection, Bayer green equilibration,
/// and edge-preserving same-channel luma smoothing in place on a normalized
/// single-plane CFA `f32` buffer.
pub fn denoise_cfa_plane(
    width: u32,
    height: u32,
    pattern: CfaPattern,
    xtrans: Option<&XTransPattern>,
    plane: &mut [f32],
    params: RawDenoiseParams,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    params.validate()?;
    validate_cfa_pattern(pattern)?;
    let px_u64 = budget.check_dimensions(width, height)?;
    if plane.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "CFA denoise plane length mismatch",
            None,
            px_u64,
            plane.len() as u64,
        ));
    }
    if !params.has_cfa_stage() {
        return Ok(());
    }

    let live = px_u64
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("cfa_denoise_live_bytes", Some(px_u64), Some(8)))?;
    budget.check_alloc_bytes(live)?;
    let mut scratch = try_alloc_vec_filled(plane.len(), 0.0f32, budget)?;
    let w = width as usize;
    let h = height as usize;

    let resolved_xtrans = if pattern == CfaPattern::XTrans6x6 {
        Some(xtrans.unwrap_or(&XTransPattern::STANDARD))
    } else {
        xtrans
    };
    let ch_at = |x: usize, y: usize| -> usize {
        if let Some(xp) = resolved_xtrans {
            xp.channel_at(x as u32, y as u32).rgb_index()
        } else {
            bayer_channel_at(pattern, x as u32, y as u32).map_or(1, |c| c.rgb_index())
        }
    };

    if params.impulse_threshold > 0.0 {
        let mut nbrs = [0.0f32; 24];
        for y in 0..h {
            let y0 = y.saturating_sub(2);
            let y1 = (y + 3).min(h);
            for x in 0..w {
                let x0 = x.saturating_sub(2);
                let x1 = (x + 3).min(w);
                let v = plane[y * w + x];
                let ch = ch_at(x, y);
                let mut n = 0usize;
                for ny in y0..y1 {
                    for nx in x0..x1 {
                        if (nx != x || ny != y) && ch_at(nx, ny) == ch {
                            let nv = plane[ny * w + nx];
                            if nv.is_finite() {
                                nbrs[n] = nv;
                                n += 1;
                            }
                        }
                    }
                }
                if n >= 2 {
                    insertion_sort_f32(&mut nbrs[..n]);
                    let med = if n.is_multiple_of(2) {
                        let a = nbrs[n / 2 - 1];
                        let b = nbrs[n / 2];
                        let sum = a + b;
                        if sum.is_finite() {
                            0.5 * sum
                        } else {
                            0.5 * a + 0.5 * b
                        }
                    } else {
                        nbrs[n / 2]
                    };
                    if !v.is_finite() {
                        scratch[y * w + x] = med;
                    } else {
                        let outside = v < nbrs[0] || v > nbrs[n - 1];
                        let thresh = params.impulse_threshold * (med.max(0.0) + 0.05);
                        scratch[y * w + x] = if outside && (v - med).abs() > thresh {
                            med
                        } else {
                            v
                        };
                    }
                } else if v.is_finite() {
                    scratch[y * w + x] = v;
                } else if n == 1 {
                    scratch[y * w + x] = nbrs[0];
                } else {
                    scratch[y * w + x] = 0.0;
                }
            }
        }
        plane.copy_from_slice(&scratch);
    }

    if params.green_equilibration > 0.0 && pattern != CfaPattern::XTrans6x6 {
        let eq = params.green_equilibration;
        for y in 0..h {
            for x in 0..w {
                let v = sanitize_finite(plane[y * w + x]);
                if ch_at(x, y) != 1 {
                    scratch[y * w + x] = v;
                    continue;
                }
                let mut sum = 0.0f32;
                let mut cnt = 0u32;
                for (dy, dx) in [(-1isize, -1isize), (-1, 1), (1, -1), (1, 1)] {
                    let ny = y as isize + dy;
                    let nx = x as isize + dx;
                    if ny >= 0 && ny < h as isize && nx >= 0 && nx < w as isize {
                        let nv = plane[(ny as usize) * w + (nx as usize)];
                        if nv.is_finite() {
                            sum += nv;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 && sum.is_finite() {
                    let g_diag = sum / (cnt as f32);
                    let diff = (v - g_diag).abs();
                    let mid = 0.5 * (v + g_diag);
                    let thresh = eq * (mid.max(0.0) + 0.01);
                    if diff.is_finite() && mid.is_finite() && diff < thresh && thresh > 0.0 {
                        let w_blend = 1.0 - diff / thresh;
                        let out = v + w_blend * (mid - v);
                        scratch[y * w + x] = if out.is_finite() { out } else { v };
                    } else {
                        scratch[y * w + x] = v;
                    }
                } else {
                    scratch[y * w + x] = v;
                }
            }
        }
        plane.copy_from_slice(&scratch);
    }

    if params.luma_strength > 0.0 {
        let detail = params.detail_preserve;
        let sigma_r = (params.luma_strength * 0.15 * (1.0 - 0.7 * detail)).max(1.0e-4);
        let inv_2sr2 = 0.5 / (sigma_r * sigma_r);
        let keep = 0.5 * detail;
        for y in 0..h {
            let y0 = y.saturating_sub(2);
            let y1 = (y + 3).min(h);
            for x in 0..w {
                let x0 = x.saturating_sub(2);
                let x1 = (x + 3).min(w);
                let v = sanitize_finite(plane[y * w + x]);
                let ch = ch_at(x, y);
                let mut acc = v;
                let mut wsum = 1.0f32;
                for ny in y0..y1 {
                    let dy = (ny as isize - y as isize) as f32;
                    for nx in x0..x1 {
                        if (nx == x && ny == y) || ch_at(nx, ny) != ch {
                            continue;
                        }
                        let nv = plane[ny * w + nx];
                        if !nv.is_finite() {
                            continue;
                        }
                        let dx = (nx as isize - x as isize) as f32;
                        let dv = nv - v;
                        let wt = (-0.125 * (dx * dx + dy * dy) - dv * dv * inv_2sr2).exp();
                        if wt > 0.0 {
                            acc += nv * wt;
                            wsum += wt;
                        }
                    }
                }
                let filtered = if acc.is_finite() { acc / wsum } else { v };
                let out = if keep == 0.0 {
                    filtered
                } else {
                    filtered + keep * (v - filtered)
                };
                scratch[y * w + x] = if out.is_finite() { out } else { v };
            }
        }
        plane.copy_from_slice(&scratch);
    }

    Ok(())
}

/// Apply post-demosaic 5×5 luma-guided opponent chroma denoising in place on a
/// linear RGB `[R, G, B, A]` `f32` image, preserving Rec.709 luminance and alpha.
pub fn denoise_chroma_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    strength: f32,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err(ImgError::malformed(
            "chroma denoise strength must be finite and in [0.0, 1.0]",
            None,
        ));
    }
    denoise_rgba_f32(
        width,
        height,
        pixels,
        RawDenoiseParams {
            chroma_strength: strength,
            ..RawDenoiseParams::default()
        },
        budget,
    )
}

/// Apply post-demosaic 5×5 edge-preserving bilateral luminance and luma-guided
/// opponent chroma denoising in place on a linear RGB `[R, G, B, A]` `f32` image,
/// preserving alpha verbatim.
///
/// Uses `params.post_luma_strength`, `params.chroma_strength`,
/// `params.detail_preserve`, and `params.chroma_balance` (validating all fields
/// of `params`). Non-finite RGB neighbors are ignored so a single `NaN`/`Inf`
/// cannot poison its 5×5 window; non-finite center RGB values are sanitized to
/// `0.0` before filtering. When `post_luma_strength == 0.0`,
/// `detail_preserve == 0.0`, and `chroma_balance == 0.0`, finite outputs match
/// [`denoise_chroma_rgba_f32`] bit-for-bit.
pub fn denoise_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    params: RawDenoiseParams,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    params.validate()?;
    let px_u64 = budget.check_dimensions(width, height)?;
    if pixels.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "chroma denoise RGBA f32 slice length mismatch",
            None,
            px_u64,
            pixels.len() as u64,
        ));
    }
    if !params.has_rgba_stage() {
        return Ok(());
    }

    // Store `[Y, Cr, Cb]` (12 B/px) alongside caller's 16 B/px RGBA buffer.
    // A `NaN` `Y` marks a non-finite source pixel so neighbors skip it.
    let live = px_u64
        .checked_mul(28)
        .ok_or_else(|| ImgError::overflow("chroma_denoise_live_bytes", Some(px_u64), Some(28)))?;
    budget.check_alloc_bytes(live)?;
    let mut ycc = try_alloc_vec_filled(pixels.len(), [0.0f32; 3], budget)?;
    for (dst, px) in ycc.iter_mut().zip(pixels.iter()) {
        if px[0].is_finite() && px[1].is_finite() && px[2].is_finite() {
            let y = rec709_luma([px[0], px[1], px[2]]);
            let cr = px[0] - y;
            let cb = px[2] - y;
            if y.is_finite() && cr.is_finite() && cb.is_finite() {
                *dst = [y, cr, cb];
            } else {
                *dst = [f32::NAN, 0.0, 0.0];
            }
        } else {
            *dst = [f32::NAN, 0.0, 0.0];
        }
    }

    let w = width as usize;
    let h = height as usize;
    let cs = params.chroma_strength;
    let ls = params.post_luma_strength;
    let detail = params.detail_preserve;
    let bal = params.chroma_balance;
    let edge_scale = 1.0 - 0.7 * detail;
    let s_cr = (cs * (1.0 - 0.5 * bal)).clamp(0.0, 1.0);
    let s_cb = (cs * (1.0 + 0.5 * bal)).clamp(0.0, 1.0);
    let inv_s_cr = 1.0 - s_cr;
    let inv_s_cb = 1.0 - s_cb;
    let sigma_y = ((0.04 + 0.16 * cs) * edge_scale).max(1.0e-4);
    let sigma_c = ((0.05 + 0.35 * cs) * (1.0 - 0.4 * detail)).max(1.0e-4);
    let sigma_l = (ls * 0.15 * edge_scale).max(1.0e-4);
    let inv_2sy2 = 0.5 / (sigma_y * sigma_y);
    let inv_2sc2 = 0.5 / (sigma_c * sigma_c);
    let inv_2sl2 = 0.5 / (sigma_l * sigma_l);
    let luma_blend = ls * (1.0 - 0.5 * detail);
    let inv_luma_blend = 1.0 - luma_blend;
    let cfg = RgbaDenoiseCoeffs {
        inv_2sy2,
        inv_2sc2,
        inv_2sl2,
        s_cr,
        s_cb,
        inv_s_cr,
        inv_s_cb,
        luma_blend,
        inv_luma_blend,
    };
    match (ls > 0.0, cs > 0.0) {
        (false, true) => denoise_rgba_kernel::<false, true>(w, h, &ycc, pixels, &cfg),
        (true, false) => denoise_rgba_kernel::<true, false>(w, h, &ycc, pixels, &cfg),
        (true, true) => denoise_rgba_kernel::<true, true>(w, h, &ycc, pixels, &cfg),
        (false, false) => {}
    }
    Ok(())
}

struct RgbaDenoiseCoeffs {
    inv_2sy2: f32,
    inv_2sc2: f32,
    inv_2sl2: f32,
    s_cr: f32,
    s_cb: f32,
    inv_s_cr: f32,
    inv_s_cb: f32,
    luma_blend: f32,
    inv_luma_blend: f32,
}

fn denoise_rgba_kernel<const DO_LUMA: bool, const DO_CHROMA: bool>(
    w: usize,
    h: usize,
    ycc: &[[f32; 3]],
    pixels: &mut [[f32; 4]],
    c: &RgbaDenoiseCoeffs,
) {
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 3).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 3).min(w);
            let idx = y * w + x;
            let raw_c = ycc[idx];
            let [yc, crc, cbc] = if raw_c[0].is_finite() {
                raw_c
            } else {
                [0.0, 0.0, 0.0]
            };
            let mut y_acc = yc;
            let mut y_wsum = 1.0f32;
            let mut cr_acc = crc;
            let mut cb_acc = cbc;
            let mut wsum = 1.0f32;
            for ny in y0..y1 {
                let dy = (ny as isize - y as isize) as f32;
                let row = &ycc[ny * w..ny * w + w];
                for (nx, &[yn, crn, cbn]) in row.iter().enumerate().take(x1).skip(x0) {
                    if (nx == x && ny == y) || !yn.is_finite() {
                        continue;
                    }
                    let dx = (nx as isize - x as isize) as f32;
                    let d2 = dx * dx + dy * dy;
                    let d_y = yn - yc;
                    let dy2 = d_y * d_y;
                    if DO_LUMA {
                        let wt_l = (-0.125 * d2 - dy2 * c.inv_2sl2).exp();
                        if wt_l > 0.0 {
                            y_acc += yn * wt_l;
                            y_wsum += wt_l;
                        }
                    }
                    if DO_CHROMA {
                        let d_cr = crn - crc;
                        let d_cb = cbn - cbc;
                        let wt = (-0.125 * d2
                            - dy2 * c.inv_2sy2
                            - (d_cr * d_cr + d_cb * d_cb) * c.inv_2sc2)
                            .exp();
                        if wt > 0.0 {
                            cr_acc += crn * wt;
                            cb_acc += cbn * wt;
                            wsum += wt;
                        }
                    }
                }
            }
            let y_f = if DO_LUMA && y_acc.is_finite() {
                yc * c.inv_luma_blend + (y_acc / y_wsum) * c.luma_blend
            } else {
                yc
            };
            let (cr_f, cb_f) = if DO_CHROMA && cr_acc.is_finite() && cb_acc.is_finite() {
                (
                    crc * c.inv_s_cr + (cr_acc / wsum) * c.s_cr,
                    cbc * c.inv_s_cb + (cb_acc / wsum) * c.s_cb,
                )
            } else {
                (crc, cbc)
            };
            let r = y_f + cr_f;
            let b = y_f + cb_f;
            let g = (y_f - 0.2126 * r - 0.0722 * b) / 0.7152;
            pixels[idx] = if r.is_finite() && g.is_finite() && b.is_finite() {
                [r, g, b, pixels[idx][3]]
            } else {
                [0.0, 0.0, 0.0, pixels[idx][3]]
            };
        }
    }
}

#[inline]
fn insertion_sort_f32(slice: &mut [f32]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1].total_cmp(&key).is_gt() {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}

#[inline]
fn sanitize_finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

#[inline]
fn rec709_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}
