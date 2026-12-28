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

use crate::dcp::{DngCameraProfile, LensCorrectionProfile, TcaModel};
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
    /// Luminance- and structure-guided clipped-channel reconstruction combining
    /// a local regularized affine guided fit (He et al. 2013) over unclipped
    /// neighbors with a multi-scale pull-push boundary chromaticity pyramid
    /// that fades smoothly toward neutral WB deep inside large clipped regions,
    /// transferring fine unclipped-channel texture while preventing magenta casts.
    Guided,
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

const fn default_defringe_edge_threshold() -> f32 {
    0.08
}

/// Maximum manual radial lateral chromatic aberration scale offset (`±2%`).
const MAX_LATERAL_CA_SHIFT: f32 = 0.02;

/// Maximum automatic radial lateral chromatic aberration scale offset (`±0.5%`).
const MAX_AUTO_LATERAL_CA_SHIFT: f64 = 0.005;

/// Parameters for adaptive pre-demosaic impulse hot/dead-pixel suppression.
///
/// Unlike a bare median threshold, this compares each CFA sample against the
/// second-extreme same-channel neighbor and the local interquartile spread so
/// isolated single-pixel defects are removed while genuine edges and fine
/// textures stay intact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HotPixelParams {
    /// Relative outlier threshold in `[0.0, 1.0]` (`0.0` = disabled).
    #[serde(default)]
    pub threshold: f32,
    /// Blend strength in `[0.0, 1.0]` toward the same-channel median (default `1.0`).
    #[serde(default = "default_one")]
    pub strength: f32,
    /// Also suppress isolated dark/dead pixels below the local same-channel band (default `true`).
    #[serde(default = "default_true")]
    pub suppress_dead: bool,
}

impl Default for HotPixelParams {
    fn default() -> Self {
        Self {
            threshold: 0.0,
            strength: default_one(),
            suppress_dead: true,
        }
    }
}

impl HotPixelParams {
    /// Return `true` when hot-pixel suppression is disabled.
    #[inline]
    pub const fn is_off(&self) -> bool {
        self.threshold == 0.0 || self.strength == 0.0
    }

    /// Return `true` when equal to [`HotPixelParams::default()`].
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Validate all parameters at the configuration boundary.
    pub fn validate(&self) -> ImgResult<()> {
        for (name, v) in [("threshold", self.threshold), ("strength", self.strength)] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("hot_pixel {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        Ok(())
    }
}

/// Parameters for radial lateral chromatic aberration (CA) correction and
/// edge-gated purple/green chromatic defringing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DefringeParams {
    /// Edge-gated purple/magenta and green fringe suppression strength in `[0.0, 1.0]`
    /// (`0.0` = disabled).
    #[serde(default)]
    pub strength: f32,
    /// Minimum normalized local luminance contrast in `[0.0, 1.0]` required to
    /// activate defringing (default `0.08`), protecting flat saturated hues.
    #[serde(default = "default_defringe_edge_threshold")]
    pub edge_threshold: f32,
    /// Manual radial red-channel magnification offset relative to green in
    /// `[-0.02, 0.02]` (`scale = 1.0 + lateral_ca_red`; `0.0` = none).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub lateral_ca_red: f32,
    /// Manual radial blue-channel magnification offset relative to green in
    /// `[-0.02, 0.02]` (`scale = 1.0 + lateral_ca_blue`; `0.0` = none).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub lateral_ca_blue: f32,
    /// Estimate linear radial R/B-vs-G lateral CA from high-contrast radial
    /// edges (clamped to `±0.005`) and add it to the manual offsets.
    #[serde(default)]
    pub auto_lateral_ca: bool,
}

impl Default for DefringeParams {
    fn default() -> Self {
        Self {
            strength: 0.0,
            edge_threshold: default_defringe_edge_threshold(),
            lateral_ca_red: 0.0,
            lateral_ca_blue: 0.0,
            auto_lateral_ca: false,
        }
    }
}

impl DefringeParams {
    /// Return `true` when both lateral CA correction and purple/green defringing are disabled.
    #[inline]
    pub const fn is_off(&self) -> bool {
        self.strength == 0.0
            && self.lateral_ca_red == 0.0
            && self.lateral_ca_blue == 0.0
            && !self.auto_lateral_ca
    }

    /// Return `true` when equal to [`DefringeParams::default()`].
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Validate all parameters at the configuration boundary.
    pub fn validate(&self) -> ImgResult<()> {
        for (name, v) in [
            ("strength", self.strength),
            ("edge_threshold", self.edge_threshold),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("defringe {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        for (name, v) in [
            ("lateral_ca_red", self.lateral_ca_red),
            ("lateral_ca_blue", self.lateral_ca_blue),
        ] {
            if !v.is_finite() || !(-MAX_LATERAL_CA_SHIFT..=MAX_LATERAL_CA_SHIFT).contains(&v) {
                return Err(ImgError::malformed(
                    format!("defringe {name} must be finite and in [-0.02, 0.02]"),
                    None,
                ));
            }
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
    /// Adaptive pre-demosaic impulse hot/dead-pixel suppression (off by default).
    #[serde(default, skip_serializing_if = "HotPixelParams::is_default")]
    pub hot_pixel: HotPixelParams,
    /// Lateral chromatic aberration correction and purple/green defringe (off by default).
    #[serde(default, skip_serializing_if = "DefringeParams::is_default")]
    pub defringe: DefringeParams,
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
            hot_pixel: HotPixelParams::default(),
            defringe: DefringeParams::default(),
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
            && self.hot_pixel.is_off()
            && self.defringe.is_off()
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
        self.hot_pixel.validate()?;
        self.defringe.validate()?;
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
    recover_highlights_rgba_f32_with_budget(
        width,
        height,
        pixels,
        wb_gains,
        params,
        &ResourceBudget::default(),
    )
}

/// Same as [`recover_highlights_rgba_f32`], enforcing `budget` for the
/// multi-scale pull-push scratch pyramid used by [`HighlightRecoveryMode::Guided`]
/// (other modes remain strictly zero-allocation and in-place).
pub fn recover_highlights_rgba_f32_with_budget(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    wb_gains: [f32; 3],
    params: HighlightRecoveryParams,
    budget: &ResourceBudget,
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

    if params.mode == HighlightRecoveryMode::Guided {
        return recover_highlights_guided(w, h, pixels, clip, strength, budget);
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
                HighlightRecoveryMode::None
                | HighlightRecoveryMode::Clip
                | HighlightRecoveryMode::Guided => orig,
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

const GUIDED_CELL: usize = 4;
const GUIDED_MAX_LEVELS: usize = 12;
const GUIDED_MAX_SAMPLE: f64 = 1.0e12;

#[inline]
fn sanitize_guided_f64(v: f32, pos_inf_fallback: f64) -> f64 {
    if v.is_nan() || v <= 0.0 {
        0.0
    } else if v.is_infinite() {
        pos_inf_fallback.clamp(0.0, GUIDED_MAX_SAMPLE)
    } else {
        f64::from(v).min(GUIDED_MAX_SAMPLE)
    }
}

#[inline]
fn sample_grid_bilinear(grid: &[[f32; 4]], gw: usize, gh: usize, fx: f64, fy: f64) -> [f64; 4] {
    let x = fx.clamp(0.0, (gw - 1) as f64);
    let y = fy.clamp(0.0, (gh - 1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let tx = x - x0 as f64;
    let ty = y - y0 as f64;
    let p00 = grid[y0 * gw + x0];
    let p10 = grid[y0 * gw + x1];
    let p01 = grid[y1 * gw + x0];
    let p11 = grid[y1 * gw + x1];
    let mut out = [0.0f64; 4];
    for c in 0..4 {
        let top = f64::from(p00[c]) + (f64::from(p10[c]) - f64::from(p00[c])) * tx;
        let bot = f64::from(p01[c]) + (f64::from(p11[c]) - f64::from(p01[c])) * tx;
        out[c] = top + (bot - top) * ty;
    }
    out
}

/// Build a normalized `[r, g, b, confidence]` coarse reference grid (`4×4` cells)
/// via a pull-push hole-filling pyramid over fully-unclipped pixels.
fn build_guided_ref_grid(
    pixels: &[[f32; 4]],
    w: usize,
    h: usize,
    clip: [f32; 3],
    budget: &ResourceBudget,
) -> ImgResult<(usize, usize, Vec<[f32; 4]>)> {
    let mut dims = Vec::with_capacity(GUIDED_MAX_LEVELS);
    let mut lw = w.div_ceil(GUIDED_CELL);
    let mut lh = h.div_ceil(GUIDED_CELL);
    let mut pyr_cells = 0u64;
    for _ in 0..GUIDED_MAX_LEVELS {
        let cells = (lw as u64)
            .checked_mul(lh as u64)
            .ok_or_else(|| ImgError::overflow("guided_hl_cells", None, None))?;
        pyr_cells = pyr_cells
            .checked_add(cells)
            .ok_or_else(|| ImgError::overflow("guided_hl_pyr_cells", None, None))?;
        dims.push((lw, lh));
        if lw == 1 && lh == 1 {
            break;
        }
        lw = lw.div_ceil(2);
        lh = lh.div_ceil(2);
    }
    let rgba_bytes = (pixels.len() as u64)
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("guided_hl_rgba_bytes", None, None))?;
    let pyr_bytes = pyr_cells
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("guided_hl_pyr_bytes", None, None))?;
    let live = rgba_bytes
        .checked_add(pyr_bytes)
        .ok_or_else(|| ImgError::overflow("guided_hl_live_bytes", None, None))?;
    budget.check_alloc_bytes(live)?;

    let (cw, ch) = dims[0];
    let mut levels: Vec<Vec<[f32; 4]>> = Vec::with_capacity(dims.len());
    let mut l0 = try_alloc_vec_filled(cw * ch, [0.0f32; 4], budget)?;
    let min_clip = f64::from(clip[0].min(clip[1]).min(clip[2])).max(1.0e-6);

    for cy in 0..ch {
        let y0 = cy * GUIDED_CELL;
        let y1 = (y0 + GUIDED_CELL).min(h);
        for cx in 0..cw {
            let x0 = cx * GUIDED_CELL;
            let x1 = (x0 + GUIDED_CELL).min(w);
            let mut sum = [0.0f64; 3];
            let mut wsum = 0.0f64;
            let mut cnt = 0u32;
            for y in y0..y1 {
                let row = &pixels[y * w..y * w + w];
                for p in &row[x0..x1] {
                    let (r, g, b) = (p[0], p[1], p[2]);
                    if r.is_finite()
                        && g.is_finite()
                        && b.is_finite()
                        && r > 1.0e-4
                        && g > 1.0e-4
                        && b > 1.0e-4
                        && r < clip[0]
                        && g < clip[1]
                        && b < clip[2]
                    {
                        let (rf, gf, bf) = (f64::from(r), f64::from(g), f64::from(b));
                        let lum = (0.2126 * rf + 0.7152 * gf + 0.0722 * bf).min(GUIDED_MAX_SAMPLE);
                        // Favor brighter near-clip unclipped pixels and normalize chromaticity.
                        let wt = (lum / min_clip).clamp(1.0e-3, 4.0);
                        let inv_l = wt / lum.max(1.0e-9);
                        sum[0] += rf * inv_l;
                        sum[1] += gf * inv_l;
                        sum[2] += bf * inv_l;
                        wsum += wt;
                        cnt += 1;
                    }
                }
            }
            if wsum > 1.0e-9 && cnt > 0 {
                let area = ((y1 - y0) * (x1 - x0)).max(1) as f64;
                let conf = (f64::from(cnt) / area).clamp(0.0, 1.0);
                l0[cy * cw + cx] = [
                    (sum[0] / wsum) as f32,
                    (sum[1] / wsum) as f32,
                    (sum[2] / wsum) as f32,
                    conf as f32,
                ];
            }
        }
    }
    levels.push(l0);

    // Pull: confidence-weighted 2×2 downsample.
    for li in 1..dims.len() {
        let (pw, ph) = dims[li - 1];
        let (dw, dh) = dims[li];
        let mut cur = try_alloc_vec_filled(dw * dh, [0.0f32; 4], budget)?;
        let prev = &levels[li - 1];
        for y in 0..dh {
            let py0 = y * 2;
            let py1 = (py0 + 2).min(ph);
            for x in 0..dw {
                let px0 = x * 2;
                let px1 = (px0 + 2).min(pw);
                let mut sum = [0.0f64; 3];
                let mut wsum = 0.0f64;
                let mut max_c = 0.0f64;
                for py in py0..py1 {
                    for px in px0..px1 {
                        let v = prev[py * pw + px];
                        let wt = f64::from(v[3]);
                        if wt > 0.0 {
                            sum[0] += f64::from(v[0]) * wt;
                            sum[1] += f64::from(v[1]) * wt;
                            sum[2] += f64::from(v[2]) * wt;
                            wsum += wt;
                            max_c = max_c.max(wt);
                        }
                    }
                }
                if wsum > 1.0e-9 {
                    let area = ((py1 - py0) * (px1 - px0)).max(1) as f64;
                    let conf = (0.5 * (wsum / area) + 0.5 * max_c).clamp(0.0, 1.0);
                    cur[y * dw + x] = [
                        (sum[0] / wsum) as f32,
                        (sum[1] / wsum) as f32,
                        (sum[2] / wsum) as f32,
                        conf as f32,
                    ];
                }
            }
        }
        levels.push(cur);
    }

    // Push: fill low-confidence cells from coarser parent, decaying confidence by 0.72/level
    // so deep blown-out interiors gracefully fade toward neutral WB [1, 1, 1].
    for li in (0..dims.len().saturating_sub(1)).rev() {
        let (fw, fh) = dims[li];
        let (pw, ph) = dims[li + 1];
        let (lo_slice, hi_slice) = levels.split_at_mut(li + 1);
        let fine = &mut lo_slice[li];
        let coarse = &hi_slice[0];
        for y in 0..fh {
            let fy = (y as f64 + 0.5) * 0.5 - 0.5;
            for x in 0..fw {
                let cell = &mut fine[y * fw + x];
                let fc = f64::from(cell[3]);
                if fc >= 0.999 {
                    continue;
                }
                let fx = (x as f64 + 0.5) * 0.5 - 0.5;
                let par = sample_grid_bilinear(coarse, pw, ph, fx, fy);
                let pc = par[3] * 0.72;
                let rem = (1.0 - fc) * pc;
                let tot = fc + rem;
                if tot > 1.0e-9 {
                    cell[0] = ((f64::from(cell[0]) * fc + par[0] * rem) / tot) as f32;
                    cell[1] = ((f64::from(cell[1]) * fc + par[1] * rem) / tot) as f32;
                    cell[2] = ((f64::from(cell[2]) * fc + par[2] * rem) / tot) as f32;
                    cell[3] = tot.clamp(0.0, 1.0) as f32;
                }
            }
        }
    }

    Ok((cw, ch, levels.swap_remove(0)))
}

#[inline]
fn unclipped_guide(rgb: [f64; 3], is_clip: [bool; 3]) -> f64 {
    let mut s = 0.0f64;
    let mut n = 0.0f64;
    for c in 0..3 {
        if !is_clip[c] {
            s += rgb[c];
            n += 1.0;
        }
    }
    if n > 0.0 { s / n } else { 0.0 }
}

fn recover_highlights_guided(
    w: usize,
    h: usize,
    pixels: &mut [[f32; 4]],
    clip: [f32; 3],
    strength: f32,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    let mut any_clipped = false;
    let mut any_nonfinite = false;
    for p in pixels.iter() {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            any_nonfinite = true;
        }
        if p[0] >= clip[0] || p[1] >= clip[1] || p[2] >= clip[2] {
            any_clipped = true;
            break;
        }
    }
    if !any_clipped {
        if any_nonfinite {
            for p in pixels.iter_mut() {
                p[0] = sanitize_nonneg(p[0]);
                p[1] = sanitize_nonneg(p[1]);
                p[2] = sanitize_nonneg(p[2]);
            }
        }
        return Ok(());
    }

    let (cw, ch, ref_grid) = build_guided_ref_grid(pixels, w, h, clip, budget)?;
    let clip64 = [
        f64::from(clip[0]).min(GUIDED_MAX_SAMPLE),
        f64::from(clip[1]).min(GUIDED_MAX_SAMPLE),
        f64::from(clip[2]).min(GUIDED_MAX_SAMPLE),
    ];
    let min_clip = clip64[0].min(clip64[1]).min(clip64[2]);
    let max_clip = clip64[0].max(clip64[1]).max(clip64[2]);
    let span = (max_clip - min_clip).max(1.0e-4);
    let s64 = f64::from(strength);
    let inv_s = 1.0 - s64;
    let inv_cell = 1.0 / (GUIDED_CELL as f64);

    // Order-independent: only fully-unclipped neighbors (`n[c] < clip[c]` for all `c`)
    // are read, and every reconstructed clipped channel stays `>= clip[c]`.
    for y in 0..h {
        let y0 = y.saturating_sub(3);
        let y1 = (y + 4).min(h);
        let fy = (y as f64 + 0.5) * inv_cell - 0.5;
        for x in 0..w {
            let idx = y * w + x;
            let raw = pixels[idx];
            let orig = [
                sanitize_guided_f64(raw[0], max_clip),
                sanitize_guided_f64(raw[1], max_clip),
                sanitize_guided_f64(raw[2], max_clip),
            ];
            let is_clip = [
                orig[0] >= clip64[0],
                orig[1] >= clip64[1],
                orig[2] >= clip64[2],
            ];
            let n_clip =
                usize::from(is_clip[0]) + usize::from(is_clip[1]) + usize::from(is_clip[2]);
            if n_clip == 0 {
                if !raw[0].is_finite() || !raw[1].is_finite() || !raw[2].is_finite() {
                    pixels[idx] = [orig[0] as f32, orig[1] as f32, orig[2] as f32, raw[3]];
                }
                continue;
            }
            if n_clip == 3 {
                let white = max_clip.max(orig[0]).max(orig[1]).max(orig[2]);
                let out_c = |c: usize| -> f32 {
                    let v = (orig[c] * inv_s + white * s64).max(clip64[c]);
                    v.min(f64::from(f32::MAX)) as f32
                };
                pixels[idx] = [out_c(0), out_c(1), out_c(2), raw[3]];
                continue;
            }

            let gp = unclipped_guide(orig, is_clip);
            let mut max_unclipped = 0.0f64;
            for c in 0..3 {
                if !is_clip[c] {
                    max_unclipped = max_unclipped.max(orig[c]);
                }
            }

            // Local 7×7 regularized guided affine fit (He et al. 2013) against `g(q)`.
            let x0 = x.saturating_sub(3);
            let x1 = (x + 4).min(w);
            let mut wsum = 0.0f64;
            let mut sg = 0.0f64;
            let mut sgg = 0.0f64;
            let mut sc = [0.0f64; 3];
            let mut sgc = [0.0f64; 3];
            let mut spatial_wt = 0.0f64;
            for ny in y0..y1 {
                let dy = (ny as isize - y as isize) as f64;
                let row = &pixels[ny * w..ny * w + w];
                for (nx, np) in row[x0..x1].iter().enumerate() {
                    let (nr, ng, nb) = (np[0], np[1], np[2]);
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
                        let dx = ((x0 + nx) as isize - x as isize) as f64;
                        let sw = 1.0 / (1.0 + 0.5 * (dx * dx + dy * dy));
                        let nrgb = [f64::from(nr), f64::from(ng), f64::from(nb)];
                        let lum = 0.2126 * nrgb[0] + 0.7152 * nrgb[1] + 0.0722 * nrgb[2];
                        let wt = sw * (0.25 + (lum / min_clip.max(1.0e-6)).min(2.0));
                        let gq = unclipped_guide(nrgb, is_clip);
                        wsum += wt;
                        spatial_wt += sw;
                        sg += wt * gq;
                        sgg += wt * gq * gq;
                        for c in 0..3 {
                            if is_clip[c] {
                                sc[c] += wt * nrgb[c];
                                sgc[c] += wt * gq * nrgb[c];
                            }
                        }
                    }
                }
            }

            let fx = (x as f64 + 0.5) * inv_cell - 0.5;
            let cref = sample_grid_bilinear(&ref_grid, cw, ch, fx, fy);
            let conf = cref[3].clamp(0.0, 1.0);
            let ref_g = unclipped_guide([cref[0], cref[1], cref[2]], is_clip);
            let local_w = spatial_wt / (spatial_wt + 1.5);
            // Gently relax extreme ratios toward neutral WB as radiance nears `max_clip`.
            let sat_t = ((gp - min_clip) / span).clamp(0.0, 1.0);
            let neutral_pull = 0.35 * sat_t * sat_t * (1.0 - 0.5 * local_w);

            let mut out = [orig[0] as f32, orig[1] as f32, orig[2] as f32, raw[3]];
            let (mean_g, var_g, eps) = if wsum > 1.0e-9 {
                let mg = sg / wsum;
                let vg = (sgg / wsum - mg * mg).max(0.0);
                (mg, vg, 0.01 * (mg * mg + 1.0e-4))
            } else {
                (0.0, 0.0, 1.0)
            };

            for c in 0..3 {
                if !is_clip[c] {
                    continue;
                }
                let r_coarse = if conf > 1.0e-6 && ref_g > 1.0e-6 {
                    let raw_r = (cref[c] / ref_g).clamp(0.35, 3.0);
                    1.0 + (raw_r - 1.0) * conf
                } else {
                    1.0
                };
                let est_coarse = gp * r_coarse;
                let est = if wsum > 1.0e-9 && mean_g > 1.0e-6 {
                    let mean_c = sc[c] / wsum;
                    let cov_gc = sgc[c] / wsum - mean_g * mean_c;
                    let r_prior = (mean_c / mean_g).clamp(0.25, 4.0);
                    let a = ((cov_gc + eps * r_prior) / (var_g + eps)).clamp(0.25, 4.0);
                    let b = mean_c - a * mean_g;
                    let est_local = a * gp + b;
                    est_coarse + (est_local - est_coarse) * local_w
                } else {
                    est_coarse
                };
                let est = est + (gp - est) * neutral_pull;
                let cap = (max_unclipped * 2.5).max(clip64[c]).min(GUIDED_MAX_SAMPLE);
                let rec = if est.is_finite() {
                    est.clamp(clip64[c], cap)
                } else {
                    clip64[c]
                };
                let blended = (orig[c] * inv_s + rec * s64)
                    .max(clip64[c])
                    .min(f64::from(f32::MAX));
                out[c] = (blended as f32).max(clip[c]);
            }
            pixels[idx] = out;
        }
    }
    Ok(())
}

/// Apply adaptive pre-demosaic impulse hot/dead-pixel suppression in place on a
/// normalized single-plane Bayer or 6×6 X-Trans CFA `f32` buffer.
pub fn suppress_hot_pixels_cfa(
    width: u32,
    height: u32,
    pattern: CfaPattern,
    xtrans: Option<&XTransPattern>,
    plane: &mut [f32],
    params: HotPixelParams,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    params.validate()?;
    validate_cfa_pattern(pattern)?;
    let px_u64 = budget.check_dimensions(width, height)?;
    if plane.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "hot_pixel CFA plane length mismatch",
            None,
            px_u64,
            plane.len() as u64,
        ));
    }
    if params.is_off() {
        return Ok(());
    }
    let w = width as usize;
    let h = height as usize;
    let ring_rows = 5usize.min(h);
    let ring_len = ring_rows
        .checked_mul(w)
        .ok_or_else(|| ImgError::overflow("hot_pixel_ring_len", None, None))?;
    let live = px_u64
        .checked_add(ring_len as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| ImgError::overflow("hot_pixel_live_bytes", None, None))?;
    budget.check_alloc_bytes(live)?;
    let mut ring = try_alloc_vec_filled(ring_len, 0.0f32, budget)?;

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

    let mut loaded = 0usize;
    let preload = 3usize.min(h);
    while loaded < preload {
        let slot = loaded % ring_rows;
        ring[slot * w..(slot + 1) * w].copy_from_slice(&plane[loaded * w..(loaded + 1) * w]);
        loaded += 1;
    }

    let s = params.strength;
    let inv_s = 1.0 - s;
    let mut nbrs = [0.0f32; 24];
    for y in 0..h {
        let need = (y + 3).min(h);
        while loaded < need {
            let slot = loaded % ring_rows;
            ring[slot * w..(slot + 1) * w].copy_from_slice(&plane[loaded * w..(loaded + 1) * w]);
            loaded += 1;
        }
        let y0 = y.saturating_sub(2);
        let y1 = need;
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 3).min(w);
            let raw = ring[(y % ring_rows) * w + x];
            let ch = ch_at(x, y);
            let mut n = 0usize;
            for ny in y0..y1 {
                let rrow = &ring[(ny % ring_rows) * w..(ny % ring_rows + 1) * w];
                for (dx, &nv) in rrow[x0..x1].iter().enumerate() {
                    let nx = x0 + dx;
                    if (nx == x && ny == y) || !nv.is_finite() {
                        continue;
                    }
                    if ch_at(nx, ny) == ch && n < nbrs.len() {
                        nbrs[n] = nv.max(0.0);
                        n += 1;
                    }
                }
            }
            if n == 0 {
                plane[y * w + x] = sanitize_nonneg(raw);
                continue;
            }
            insertion_sort_f32(&mut nbrs[..n]);
            let med = if n & 1 == 1 {
                nbrs[n / 2]
            } else {
                0.5 * (nbrs[n / 2 - 1] + nbrs[n / 2])
            };
            if !raw.is_finite() {
                plane[y * w + x] = med;
                continue;
            }
            let v = raw.max(0.0);
            if n < 3 {
                plane[y * w + x] = v;
                continue;
            }
            let hi = if n >= 4 { nbrs[n - 2] } else { nbrs[n - 1] };
            let lo = if n >= 4 { nbrs[1] } else { nbrs[0] };
            let iqr = (nbrs[(3 * (n - 1)) / 4] - nbrs[(n - 1) / 4]).max(0.0);
            let margin = params.threshold * (med + 0.02) + 0.5 * iqr;
            let is_hot = v > hi + margin && v > nbrs[n - 1];
            let is_dead = params.suppress_dead && v + margin < lo && v < nbrs[0];
            if is_hot || is_dead {
                plane[y * w + x] = v * inv_s + med * s;
            } else {
                plane[y * w + x] = v;
            }
        }
    }
    Ok(())
}

/// Estimate linear radial `(red, blue)` lateral CA scale shifts relative to green
/// from high-contrast radial edges via weighted Gauss-Newton alignment.
fn estimate_auto_lateral_ca(pixels: &[[f32; 4]], w: usize, h: usize) -> (f64, f64) {
    if w < 16 || h < 16 {
        return (0.0, 0.0);
    }
    let cx = 0.5 * (w as f64);
    let cy = 0.5 * (h as f64);
    let half_diag = (cx * cx + cy * cy).sqrt();
    let min_r2 = (0.15 * half_diag) * (0.15 * half_diag);
    // Stride large images so estimation stays O(1)-fast and deterministic.
    let step = (w.max(h) / 512).max(1);
    let mut num = [0.0f64; 2];
    let mut den = [0.0f64; 2];
    let mut cnt = [0u32; 2];

    let mut y = 2usize;
    while y + 2 < h {
        let dy = (y as f64 + 0.5) - cy;
        let mut x = 2usize;
        while x + 2 < w {
            let dx = (x as f64 + 0.5) - cx;
            let r2 = dx * dx + dy * dy;
            if r2 >= min_r2 {
                let idx = y * w + x;
                let p = pixels[idx];
                let pl = pixels[idx - 1];
                let pr = pixels[idx + 1];
                let pu = pixels[idx - w];
                let pd = pixels[idx + w];
                let pl2 = pixels[idx - 2];
                let pr2 = pixels[idx + 2];
                let pu2 = pixels[idx - 2 * w];
                let pd2 = pixels[idx + 2 * w];
                let ok = [p, pl, pr, pu, pd, pl2, pr2, pu2, pd2].iter().all(|q| {
                    q[0].is_finite()
                        && q[1].is_finite()
                        && q[2].is_finite()
                        && q[0] >= 0.0
                        && q[1] >= 0.0
                        && q[2] >= 0.0
                        && q[0] < 0.95
                        && q[1] < 0.95
                        && q[2] < 0.95
                });
                if ok {
                    let gx = 0.5 * f64::from(pr[1] - pl[1]);
                    let gy = 0.5 * f64::from(pd[1] - pu[1]);
                    let g_rad = dx * gx + dy * gy;
                    let g_mag = (gx * gx + gy * gy).sqrt();
                    if g_mag > 0.04 && g_rad.abs() > 0.5 * g_mag * r2.sqrt() {
                        let g_c = f64::from(p[1]);
                        let g_bar = 0.25
                            * (f64::from(pl2[1])
                                + f64::from(pr2[1])
                                + f64::from(pu2[1])
                                + f64::from(pd2[1]));
                        for (slot, ch) in [(0usize, 0usize), (1usize, 2usize)] {
                            let ch_x = 0.5 * f64::from(pr[ch] - pl[ch]);
                            let ch_y = 0.5 * f64::from(pd[ch] - pu[ch]);
                            let j = 0.5 * (g_rad + dx * ch_x + dy * ch_y);
                            if j.abs() > 1.0e-3 {
                                let c_c = f64::from(p[ch]);
                                let c_bar = 0.25
                                    * (f64::from(pl2[ch])
                                        + f64::from(pr2[ch])
                                        + f64::from(pu2[ch])
                                        + f64::from(pd2[ch]));
                                let d = (g_c - g_bar) - (c_c - c_bar);
                                // Reject extreme chromatic-object edges beyond ±2% shift.
                                if d.abs() <= 0.02 * j.abs() + 0.05 {
                                    let wt = 1.0 / (1.0 + (d / 0.1) * (d / 0.1));
                                    num[slot] += wt * j * d;
                                    den[slot] += wt * j * j;
                                    cnt[slot] += 1;
                                }
                            }
                        }
                    }
                }
            }
            x += step;
        }
        y += step;
    }

    let finish = |slot: usize| -> f64 {
        if cnt[slot] >= 16 && den[slot] > 1.0e-3 {
            let s = num[slot] / den[slot];
            if s.is_finite() {
                s.clamp(-MAX_AUTO_LATERAL_CA_SHIFT, MAX_AUTO_LATERAL_CA_SHIFT)
            } else {
                0.0
            }
        } else {
            0.0
        }
    };
    (finish(0), finish(1))
}

#[inline]
fn purple_green_fringe_score(r: f32, g: f32, b: f32) -> f32 {
    let rg = r - g;
    let bg = b - g;
    let purple = if bg > 0.0 && rg >= -0.1 * bg {
        rg.max(0.0).min(bg) + 0.35 * bg
    } else {
        0.0
    };
    let green = (g - r.max(b)).max(0.0);
    purple.max(green)
}

#[inline]
fn smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
    if e1 <= e0 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Apply radial lateral chromatic aberration correction (reusing
/// [`LensCorrectionProfile`] / [`TcaModel`]) and edge-gated, luminance-preserving
/// purple/green defringing in place on a linear `[R, G, B, A]` `f32` buffer.
pub fn defringe_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    params: DefringeParams,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    params.validate()?;
    let px_u64 = budget.check_dimensions(width, height)?;
    if pixels.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "defringe RGBA f32 slice length mismatch",
            None,
            px_u64,
            pixels.len() as u64,
        ));
    }
    if params.is_off() {
        return Ok(());
    }
    let w = width as usize;
    let h = height as usize;

    let (auto_r, auto_b) = if params.auto_lateral_ca {
        estimate_auto_lateral_ca(pixels, w, h)
    } else {
        (0.0, 0.0)
    };
    let ca_r = f64::from(params.lateral_ca_red) + auto_r;
    let ca_b = f64::from(params.lateral_ca_blue) + auto_b;
    if ca_r.abs() > 1.0e-7 || ca_b.abs() > 1.0e-7 {
        let lcp = LensCorrectionProfile {
            tca_red: TcaModel {
                scale: 1.0 + ca_r,
                radial: [0.0; 3],
            },
            tca_blue: TcaModel {
                scale: 1.0 + ca_b,
                radial: [0.0; 3],
            },
            ..LensCorrectionProfile::default()
        };
        lcp.apply_rgba_f32(width, height, pixels, budget)?;
    }

    if params.strength <= 0.0 {
        return Ok(());
    }

    let ring_rows = 5usize.min(h);
    let ring_len = ring_rows
        .checked_mul(w)
        .ok_or_else(|| ImgError::overflow("defringe_ring_len", None, None))?;
    let live = px_u64
        .checked_add(ring_len as u64)
        .and_then(|n| n.checked_mul(16))
        .ok_or_else(|| ImgError::overflow("defringe_live_bytes", None, None))?;
    budget.check_alloc_bytes(live)?;
    let mut ring = try_alloc_vec_filled(ring_len, [0.0f32; 4], budget)?;

    let mut loaded = 0usize;
    let preload = 3usize.min(h);
    while loaded < preload {
        let slot = loaded % ring_rows;
        ring[slot * w..(slot + 1) * w].copy_from_slice(&pixels[loaded * w..(loaded + 1) * w]);
        loaded += 1;
    }

    let e0 = params.edge_threshold;
    let e1 = (3.0 * e0 + 0.02).min(1.0);
    for y in 0..h {
        let need = (y + 3).min(h);
        while loaded < need {
            let slot = loaded % ring_rows;
            ring[slot * w..(slot + 1) * w].copy_from_slice(&pixels[loaded * w..(loaded + 1) * w]);
            loaded += 1;
        }
        let y0 = y.saturating_sub(2);
        let y1 = need;
        for x in 0..w {
            let raw = ring[(y % ring_rows) * w + x];
            let r = sanitize_nonneg(raw[0]);
            let g = sanitize_nonneg(raw[1]);
            let b = sanitize_nonneg(raw[2]);
            if !raw[0].is_finite() || !raw[1].is_finite() || !raw[2].is_finite() {
                pixels[y * w + x] = [r, g, b, raw[3]];
            }
            let score = purple_green_fringe_score(r, g, b);
            if score <= 1.0e-5 {
                continue;
            }
            let yc = rec709_luma([r, g, b]);
            let x0 = x.saturating_sub(2);
            let x1 = (x + 3).min(w);
            let mut y_min = yc;
            let mut y_max = yc;
            let mut cr_acc = 0.0f32;
            let mut cb_acc = 0.0f32;
            let mut sc_acc = 0.0f32;
            let mut wsum = 0.0f32;
            for ny in y0..y1 {
                let rrow = &ring[(ny % ring_rows) * w..(ny % ring_rows + 1) * w];
                for (dx, np) in rrow[x0..x1].iter().enumerate() {
                    let nx = x0 + dx;
                    if nx == x && ny == y {
                        continue;
                    }
                    let nr = sanitize_nonneg(np[0]);
                    let ng = sanitize_nonneg(np[1]);
                    let nb = sanitize_nonneg(np[2]);
                    let yn = rec709_luma([nr, ng, nb]);
                    y_min = y_min.min(yn);
                    y_max = y_max.max(yn);
                    let ns = purple_green_fringe_score(nr, ng, nb);
                    // Prefer unfringed neighbors while keeping flat colored regions self-consistent.
                    let wt = 1.0 / (0.02 + ns);
                    cr_acc += (nr - yn) * wt;
                    cb_acc += (nb - yn) * wt;
                    sc_acc += ns * wt;
                    wsum += wt;
                }
            }
            if wsum <= 1.0e-6 {
                continue;
            }
            let contrast = (y_max - y_min) / (y_max + 0.25);
            let edge_gate = smoothstep_f32(e0, e1, contrast);
            if edge_gate <= 0.0 {
                continue;
            }
            let ref_score = sc_acc / wsum;
            let excess = ((score - ref_score) / (score + 1.0e-4)).clamp(0.0, 1.0);
            let alpha = (params.strength * edge_gate * excess).clamp(0.0, 1.0);
            if alpha <= 1.0e-5 {
                continue;
            }
            let cr_ref = cr_acc / wsum;
            let cb_ref = cb_acc / wsum;
            let cr = (r - yc) + (cr_ref - (r - yc)) * alpha;
            let cb = (b - yc) + (cb_ref - (b - yc)) * alpha;
            let nr = (yc + cr).max(0.0);
            let nb = (yc + cb).max(0.0);
            let ng = ((yc - 0.2126 * nr - 0.0722 * nb) / 0.7152).max(0.0);
            pixels[y * w + x] = if nr.is_finite() && ng.is_finite() && nb.is_finite() {
                [nr, ng, nb, raw[3]]
            } else {
                [r, g, b, raw[3]]
            };
        }
    }
    Ok(())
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
