//! Pure-image, composable, zero-unsafe pointwise color grading primitives and
//! fused single-pass execution engine.
//!
//! Provides orthogonal mathematical building blocks — exposure + 3×3 color
//! matrix, smooth 3-zone luminance-weighted lift-gamma-gain/offset
//! ([`ZoneGrade`]), 8-sector raised-cosine OKLCh hue/saturation/lightness band
//! adjustments ([`HueBandAdjust`]), master + per-channel 1D curves
//! ([`ChannelCurves`]), and an optional trailing [`CubeLut`] — composed into a
//! validated, serializable [`ColorGradeParams`] / [`PointwiseGradeChain`] and
//! compiled into a zero-intermediate-allocation [`PreparedGradeChain`].
//!
//! All arithmetic is strictly FMA-free (separate IEEE-754 multiply and add)
//! using clean-room polynomial approximations for `pow`, `cbrt`, `atan2`, and
//! `sin`/`cos` so safe scalar execution, `libimg-simd` kernels (`x86_64` AVX2,
//! `aarch64` NEON, `wasm32::simd128`), and single- vs multi-threaded execution
//! are bit-exact without `libm` calls on the grading/SDR hot path (only
//! prepare-time [`ColorGradeParams::ev_gain`] and the shared HDR `x > 1.0`
//! sRGB transfer fallback delegate to `f32::powf`, matching scalar and SIMD on
//! the same target).

use core::f32::consts::{FRAC_PI_2, LN_2, PI};

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::checked_tile_needed;
use crate::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use crate::color_match::ToneCurve1D;
use crate::look::LOOK_HUE_SECTORS;
use crate::lut::{
    CubeLut, LutApplyOptions, LutBakeOptions, LutChainStage, LutColorSpace, MAX_CUBE_1D_SIZE,
    bake_lut_chain_with_options, clamp_finite, eval_uniform_lut1d_convex,
};
use crate::point::{Lut1D, validate_color_matrix_3x3, validate_exposure, validate_lut1d};

/// Number of uniform OKLCh hue sectors (`45°` spacing, centered at `k * 45°`).
pub const HUE_BAND_COUNT: usize = LOOK_HUE_SECTORS;
/// Uniform 1D table resolution used when compiling [`ToneCurve1D`] or composed
/// master + per-channel curves inside [`PreparedGradeChain`].
pub const GRADE_CURVE_LUT_SIZE: usize = 4_097;
/// Default worker-thread cap for parallel pointwise grading (matches
/// `libimg_io::DEFAULT_TRANSPORT_WORKERS` to avoid contention on many-core hosts).
pub const DEFAULT_GRADE_WORKERS: usize = 12;
/// Hard upper bound on worker threads spawned by [`for_each_rgba_chunk_parallel`].
pub const MAX_GRADE_WORKERS: usize = 12;
/// Minimum pixel count required before spawning scoped worker threads
/// (`65,536` `RGBA_F32` pixels = `1 MiB`).
pub const DEFAULT_GRADE_PARALLEL_THRESHOLD_PX: usize = 65_536;
/// Minimum per-worker pixel chunk size (rounded up to 64 pixels / 1 KiB).
pub const MIN_GRADE_CHUNK_PX: usize = 16_384;

/// Minimum allowed `gamma` power exponent in [`LiftGammaGain`].
pub const MIN_ZONE_GAMMA: f32 = 0.05;
/// Maximum allowed `gamma` power exponent in [`LiftGammaGain`].
pub const MAX_ZONE_GAMMA: f32 = 20.0;
/// Maximum allowed `gain` multiplier in [`LiftGammaGain`].
pub const MAX_ZONE_GAIN: f32 = 16.0;
/// Maximum allowed absolute `lift` or `offset` magnitude in [`LiftGammaGain`].
pub const MAX_ZONE_OFFSET: f32 = 4.0;
/// Minimum allowed smoothstep transition half-width (`feather`) in [`ZoneGrade`].
pub const MIN_ZONE_FEATHER: f32 = 0.01;
/// Maximum allowed absolute `hue_shift_deg` in [`HueBandDelta`].
pub const MAX_HUE_SHIFT_DEG: f32 = 180.0;
/// Maximum allowed `sat_scale` chroma multiplier in [`HueBandDelta`].
pub const MAX_HUE_SAT_SCALE: f32 = 4.0;
/// Maximum allowed absolute `luma_shift` OKLab lightness delta in [`HueBandDelta`].
pub const MAX_HUE_LUMA_SHIFT: f32 = 1.0;
/// Maximum allowed `chroma_gate` width in [`HueBandAdjust`].
pub const MAX_HUE_CHROMA_GATE: f32 = 0.5;
/// Default OKLab chroma gate smoothly damping `luma_shift` near neutral grays.
pub const DEFAULT_HUE_CHROMA_GATE: f32 = 0.02;
/// Canonical 3×3 identity color matrix.
pub const IDENTITY_MATRIX_3X3: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

const CHUNK_ALIGN_PX: usize = 64;
pub(crate) const HUE_NEUTRAL_CHROMA_EPS: f32 = 1.0e-6;
const CBRT_SMALL_THRESHOLD: f32 = 1.0e-12;
const CBRT_MAGIC: u32 = 0x2a51_7d3c;
const TWO_POW_24: f32 = f32::from_bits((127 + 24) << 23);
const TWO_POW_120: f32 = f32::from_bits((127 + 120) << 23);
const TWO_POW_NEG_40: f32 = f32::from_bits((127 - 40) << 23);
const SQRT_HALF_BITS: u32 = 0x3f35_04f3;
const LOG2_BIAS_BITS: u32 = 0x3f80_0000 - SQRT_HALF_BITS;
const INV_THREE: f32 = 1.0 / 3.0;

// Rec.709 relative luminance weights (matching `crate::color::eval_rgb_to_luma`).
pub(crate) const LUMA_R: f32 = 0.2126;
pub(crate) const LUMA_G: f32 = 0.7152;
pub(crate) const LUMA_B: f32 = 0.0722;

// Clean-room FMA-free near-minimax polynomial coefficients (ascending powers),
// mirrored identically in `libimg-simd` for 0-ULP cross-ISA parity.
// - `log2(m) = u * P(u^2)` for `m in [sqrt(0.5), sqrt(2)]`, `u = (m-1)/(m+1)`,
//   max abs error `< 8e-8`.
const LOG2_POLY: [f32; 4] = [2.885_39, 0.961_798_85, 0.576_713_86, 0.431_748_2];
// - `exp2(r) = P(r)` for `r in [-0.5, 0.5]`, `P(0) == 1.0`, max rel error `< 9e-8`.
const EXP2_POLY: [f32; 7] = [
    1.0,
    LN_2,
    0.240_226_5,
    0.055_503_57,
    0.009_618_031,
    0.001_339_086_7,
    0.000_154_697_18,
];
// - `atan(z) * (4 / pi) = z * P(z^2)` for `z in [0, 1]`, max abs error `< 9e-7`.
const ATAN_OCT_POLY: [f32; 7] = [
    1.273_238_8,
    -0.424_332_7,
    0.253_213_05,
    -0.172_041_57,
    0.107_401_386,
    -0.047_672_46,
    0.010_194_224,
];
// - `sin(r) = r * P(r^2)` for `r in [-pi/2, pi/2]`, max abs error `< 2e-7`.
const SIN_POLY: [f32; 5] = [
    1.0,
    -0.166_666_66,
    0.008_333_242_5,
    -0.000_198_227_83,
    2.634_874_6e-6,
];
// - `cos(r) = P(r^2)` for `r in [-pi/2, pi/2]`, max abs error `< 3e-7`.
const COS_POLY: [f32; 5] = [
    1.0,
    -0.499_999_9,
    0.041_665_673,
    -0.001_386_866_7,
    2.347_761e-5,
];

// ============================================================================
// Pure-image parameter types
// ============================================================================

/// Per-channel lift, gamma, gain, and additive RGB offset primitive.
///
/// For each channel `x`, evaluates:
/// 1. `x1 = clamp_finite(gain * (x + lift * (1.0 - clamp01(x))) + offset)`
///    (anchors `x = 1.0` for `lift` while avoiding HDR highlight inversion for
///    `x > 1.0` and keeping `x < 0.0` bounded).
/// 2. If `x1 > 0.0` and `gamma != 1.0`, `x1^gamma` (matching [`crate::Op::Gamma`]:
///    `gamma < 1.0` lifts midtones, `gamma > 1.0` darkens midtones); negative
///    and zero samples pass through linearly without producing `NaN`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LiftGammaGain {
    /// Black-point lift in `[-MAX_ZONE_OFFSET, MAX_ZONE_OFFSET]` (default `0.0`).
    pub lift: [f32; 3],
    /// Power exponent in `[MIN_ZONE_GAMMA, MAX_ZONE_GAMMA]` (default `1.0`).
    pub gamma: [f32; 3],
    /// Multiplicative gain in `[0.0, MAX_ZONE_GAIN]` (default `1.0`).
    pub gain: [f32; 3],
    /// Additive RGB tint offset in `[-MAX_ZONE_OFFSET, MAX_ZONE_OFFSET]` (default `0.0`).
    pub offset: [f32; 3],
}

impl Default for LiftGammaGain {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl LiftGammaGain {
    /// Exact no-op [`LiftGammaGain`].
    pub const IDENTITY: Self = Self {
        lift: [0.0; 3],
        gamma: [1.0; 3],
        gain: [1.0; 3],
        offset: [0.0; 3],
    };

    /// Return `true` when every field equals its exact identity value.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.lift == [0.0; 3]
            && self.gamma == [1.0; 3]
            && self.gain == [1.0; 3]
            && self.offset == [0.0; 3]
    }

    /// Return `true` when any channel has `gamma != 1.0`.
    #[inline]
    pub fn has_gamma(&self) -> bool {
        self.gamma != [1.0; 3]
    }

    /// Validate finiteness and parameter bounds.
    pub fn validate(&self) -> ImgResult<()> {
        self.validate_named("LiftGammaGain")
    }

    fn validate_named(&self, label: &str) -> ImgResult<()> {
        for c in 0..3 {
            check_range(
                self.lift[c],
                -MAX_ZONE_OFFSET,
                MAX_ZONE_OFFSET,
                label,
                "lift",
                c,
            )?;
            check_range(
                self.gamma[c],
                MIN_ZONE_GAMMA,
                MAX_ZONE_GAMMA,
                label,
                "gamma",
                c,
            )?;
            check_range(self.gain[c], 0.0, MAX_ZONE_GAIN, label, "gain", c)?;
            check_range(
                self.offset[c],
                -MAX_ZONE_OFFSET,
                MAX_ZONE_OFFSET,
                label,
                "offset",
                c,
            )?;
        }
        Ok(())
    }
}

/// Smooth 3-zone (shadow / midtone / highlight) plus global tonal grading.
///
/// Computes Rec.709 luminance `y = 0.2126 R + 0.7152 G + 0.0722 B`, shifts
/// `yb = clamp01(clamp01(y) + 0.5 * balance)` (positive `balance` biases toward
/// highlights, negative toward shadows), and forms smooth cubic-Hermite
/// partition-of-unity weights `(w_s, w_m, w_h)` around `shadow_crossover` and
/// `highlight_crossover` with transition half-width `feather`. When the shadow
/// and highlight transitions overlap (`w_s + w_h > 1`), they are renormalized
/// so `w_s + w_m + w_h == 1` with `w_m = 0`.
///
/// The three zones' `(lift, gamma, gain, offset)` parameters are blended by
/// `(w_s, w_m, w_h)` and applied in a single pass, followed by `global`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ZoneGrade {
    /// Shadow-zone lift/gamma/gain/offset.
    pub shadows: LiftGammaGain,
    /// Midtone-zone lift/gamma/gain/offset.
    pub midtones: LiftGammaGain,
    /// Highlight-zone lift/gamma/gain/offset.
    pub highlights: LiftGammaGain,
    /// Global lift/gamma/gain/offset applied after the 3-zone blend.
    pub global: LiftGammaGain,
    /// Shadow-to-midtone crossover center in `[0.0, 1.0]` (default `0.25`).
    pub shadow_crossover: f32,
    /// Midtone-to-highlight crossover center in `[0.0, 1.0]` (default `0.75`);
    /// must satisfy `shadow_crossover <= highlight_crossover`.
    pub highlight_crossover: f32,
    /// Smoothstep transition half-width in `[MIN_ZONE_FEATHER, 1.0]` (default `0.25`).
    pub feather: f32,
    /// Shadow/highlight pivot bias in `[-1.0, 1.0]` (default `0.0`).
    pub balance: f32,
}

impl Default for ZoneGrade {
    fn default() -> Self {
        Self {
            shadows: LiftGammaGain::IDENTITY,
            midtones: LiftGammaGain::IDENTITY,
            highlights: LiftGammaGain::IDENTITY,
            global: LiftGammaGain::IDENTITY,
            shadow_crossover: 0.25,
            highlight_crossover: 0.75,
            feather: 0.25,
            balance: 0.0,
        }
    }
}

impl ZoneGrade {
    /// Return `true` when all three zones and `global` are exact identity.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.shadows.is_identity()
            && self.midtones.is_identity()
            && self.highlights.is_identity()
            && self.global.is_identity()
    }

    /// Validate all zone parameters, crossovers, feather, and balance.
    pub fn validate(&self) -> ImgResult<()> {
        self.shadows.validate_named("ZoneGrade.shadows")?;
        self.midtones.validate_named("ZoneGrade.midtones")?;
        self.highlights.validate_named("ZoneGrade.highlights")?;
        self.global.validate_named("ZoneGrade.global")?;
        check_scalar_range(
            self.shadow_crossover,
            0.0,
            1.0,
            "ZoneGrade.shadow_crossover",
        )?;
        check_scalar_range(
            self.highlight_crossover,
            0.0,
            1.0,
            "ZoneGrade.highlight_crossover",
        )?;
        if self.shadow_crossover > self.highlight_crossover {
            return Err(ImgError::malformed(
                format!(
                    "ZoneGrade.shadow_crossover ({}) must be <= highlight_crossover ({})",
                    self.shadow_crossover, self.highlight_crossover
                ),
                None,
            ));
        }
        check_scalar_range(self.feather, MIN_ZONE_FEATHER, 1.0, "ZoneGrade.feather")?;
        check_scalar_range(self.balance, -1.0, 1.0, "ZoneGrade.balance")?;
        Ok(())
    }

    /// Compute the `[shadow, midtone, highlight]` partition-of-unity weights for
    /// a luminance value `luma` (non-finite maps to `0.0`).
    #[inline]
    pub fn zone_weights(&self, luma: f32) -> [f32; 3] {
        let p = self.prepare_unchecked();
        eval_zone_weights(sanitize_finite(luma), &p)
    }

    /// Evaluate this zone grade on a single RGB triplet (non-finite RGB maps to
    /// `0.0`; identity returns `rgb` unchanged).
    #[inline]
    pub fn eval_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.is_identity() {
            return rgb;
        }
        let p = self.prepare_unchecked();
        eval_zones_rgb(sanitize_rgb(rgb), &p)
    }

    #[inline]
    pub(crate) fn prepare_unchecked(&self) -> PreparedZoneGrade {
        let has_zoned = !self.shadows.is_identity()
            || !self.midtones.is_identity()
            || !self.highlights.is_identity();
        let has_zoned_gamma =
            self.shadows.has_gamma() || self.midtones.has_gamma() || self.highlights.has_gamma();
        let has_global = !self.global.is_identity();
        let has_global_gamma = self.global.has_gamma();
        let feather = self.feather.max(MIN_ZONE_FEATHER);
        PreparedZoneGrade {
            has_zoned,
            has_zoned_gamma,
            has_global,
            has_global_gamma,
            shadow_edge0: self.shadow_crossover - feather,
            highlight_edge0: self.highlight_crossover - feather,
            inv_span: 0.5 / feather,
            balance_shift: self.balance * 0.5,
            shadows: self.shadows,
            midtones: self.midtones,
            highlights: self.highlights,
            global: self.global,
        }
    }
}

/// Adjustment delta for one of the 8 uniform OKLCh hue sectors.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HueBandDelta {
    /// Hue rotation in degrees in `[-180.0, 180.0]` (default `0.0`).
    pub hue_shift_deg: f32,
    /// Multiplicative OKLCh chroma scale in `[0.0, MAX_HUE_SAT_SCALE]` (default `1.0`).
    pub sat_scale: f32,
    /// Additive OKLab lightness (`L`) delta in `[-MAX_HUE_LUMA_SHIFT, MAX_HUE_LUMA_SHIFT]`
    /// (default `0.0`), smoothly gated by chroma near neutral grays.
    pub luma_shift: f32,
}

impl Default for HueBandDelta {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl HueBandDelta {
    /// Exact no-op [`HueBandDelta`].
    pub const IDENTITY: Self = Self {
        hue_shift_deg: 0.0,
        sat_scale: 1.0,
        luma_shift: 0.0,
    };

    /// Return `true` when this band is an exact no-op.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.hue_shift_deg == 0.0 && self.sat_scale == 1.0 && self.luma_shift == 0.0
    }

    /// Validate finiteness and parameter bounds.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(
            self.hue_shift_deg,
            -MAX_HUE_SHIFT_DEG,
            MAX_HUE_SHIFT_DEG,
            "HueBandDelta.hue_shift_deg",
        )?;
        check_scalar_range(
            self.sat_scale,
            0.0,
            MAX_HUE_SAT_SCALE,
            "HueBandDelta.sat_scale",
        )?;
        check_scalar_range(
            self.luma_shift,
            -MAX_HUE_LUMA_SHIFT,
            MAX_HUE_LUMA_SHIFT,
            "HueBandDelta.luma_shift",
        )?;
        Ok(())
    }
}

/// 8-sector smooth raised-cosine hue/saturation/lightness adjustment in OKLCh
/// (Ottosson 2020, D65 linear sRGB).
///
/// Sectors are spaced uniformly every `45°` (`k * 45°` for `k in 0..8`) with a
/// `C^1` raised-cosine (Hann) partition of unity wrapping seamlessly across
/// `360° -> 0°`. When active, negative and non-finite input RGB channels clamp
/// to `0.0` (matching [`crate::look::linear_srgb_to_oklab`]), achromatic pixels
/// (`C <= 1e-6`) keep their OKLab `(L, a, b)` untouched, and `luma_shift` is
/// smoothly ramped from `0` to `1` over `[0, chroma_gate]`. When
/// [`Self::is_identity`] is `true`, the OKLCh conversion is skipped completely.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HueBandAdjust {
    /// Per-sector deltas for OKLCh hue centers `0°, 45°, 90°, ..., 315°`.
    pub bands: [HueBandDelta; HUE_BAND_COUNT],
    /// OKLab chroma threshold in `[0.0, MAX_HUE_CHROMA_GATE]` for smoothly
    /// ramping `luma_shift` away from neutral grays (default `0.02`).
    pub chroma_gate: f32,
}

impl Default for HueBandAdjust {
    fn default() -> Self {
        Self {
            bands: [HueBandDelta::IDENTITY; HUE_BAND_COUNT],
            chroma_gate: DEFAULT_HUE_CHROMA_GATE,
        }
    }
}

impl HueBandAdjust {
    /// Return the center OKLCh hue angle in degrees for sector `index % 8`.
    #[inline]
    pub const fn sector_center_deg(index: usize) -> f32 {
        ((index % HUE_BAND_COUNT) as f32) * 45.0
    }

    /// Return `true` when all 8 bands are exact identity.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.bands.iter().all(HueBandDelta::is_identity)
    }

    /// Validate all 8 bands and `chroma_gate`.
    pub fn validate(&self) -> ImgResult<()> {
        for (i, band) in self.bands.iter().enumerate() {
            check_range(
                band.hue_shift_deg,
                -MAX_HUE_SHIFT_DEG,
                MAX_HUE_SHIFT_DEG,
                "HueBandAdjust.bands",
                "hue_shift_deg",
                i,
            )?;
            check_range(
                band.sat_scale,
                0.0,
                MAX_HUE_SAT_SCALE,
                "HueBandAdjust.bands",
                "sat_scale",
                i,
            )?;
            check_range(
                band.luma_shift,
                -MAX_HUE_LUMA_SHIFT,
                MAX_HUE_LUMA_SHIFT,
                "HueBandAdjust.bands",
                "luma_shift",
                i,
            )?;
        }
        check_scalar_range(
            self.chroma_gate,
            0.0,
            MAX_HUE_CHROMA_GATE,
            "HueBandAdjust.chroma_gate",
        )?;
        Ok(())
    }

    /// Evaluate this 8-band adjustment on a single linear-sRGB triplet
    /// (identity returns `rgb` unchanged).
    #[inline]
    pub fn eval_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.is_identity() {
            return rgb;
        }
        let p = self.prepare_unchecked();
        eval_hue_bands_rgb(sanitize_rgb(rgb), &p)
    }

    #[inline]
    pub(crate) fn prepare_unchecked(&self) -> PreparedHueBands {
        let mut hue_shift_rad = [0.0f32; HUE_BAND_COUNT];
        let mut sat_scale = [1.0f32; HUE_BAND_COUNT];
        let mut luma_shift = [0.0f32; HUE_BAND_COUNT];
        for (i, b) in self.bands.iter().enumerate() {
            hue_shift_rad[i] = b.hue_shift_deg.to_radians().clamp(-PI, PI);
            sat_scale[i] = b.sat_scale;
            luma_shift[i] = b.luma_shift;
        }
        let inv_chroma_gate = if self.chroma_gate > HUE_NEUTRAL_CHROMA_EPS {
            1.0 / self.chroma_gate
        } else {
            0.0
        };
        PreparedHueBands {
            hue_shift_rad,
            sat_scale,
            luma_shift,
            inv_chroma_gate,
        }
    }
}

/// Single-channel 1D curve primitive wrapping either a monotonic
/// [`ToneCurve1D`] or a uniform [`Lut1D`] over `[0.0, 1.0]`.
///
/// [`Curve1D::Lut`] is evaluated with FMA-free convex linear interpolation
/// `a * (1.0 - t) + b * t` (matching [`CubeLut`] and [`ToneCurve1D`], within
/// 1 ULP of [`Lut1D::eval`]) for overflow safety and cross-ISA bit-exactness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Curve1D {
    /// Monotonic piecewise-linear tone curve in `LinearSrgb` or `Srgb`.
    Tone(ToneCurve1D),
    /// Uniform 1D lookup table over `[0.0, 1.0]` in linear sRGB
    /// (`2..=MAX_CUBE_1D_SIZE` finite entries).
    Lut(Lut1D),
}

impl Curve1D {
    /// Validate the underlying curve and enforce the [`MAX_CUBE_1D_SIZE`] cap.
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Tone(c) => c.validate(),
            Self::Lut(l) => {
                validate_lut1d(&l.table)?;
                if l.table.len() > MAX_CUBE_1D_SIZE {
                    return Err(ImgError::malformed_bounds(
                        "Curve1D::Lut table exceeds MAX_CUBE_1D_SIZE",
                        None,
                        MAX_CUBE_1D_SIZE as u64,
                        l.table.len() as u64,
                    ));
                }
                Ok(())
            }
        }
    }

    /// Evaluate this curve on one linear-sRGB scalar, clamping inputs to
    /// `[0.0, 1.0]` (non-finite maps to `0.0`).
    #[inline]
    pub fn eval_linear(&self, x: f32) -> f32 {
        let v = clamp01_pos(sanitize_finite(x));
        match self {
            Self::Tone(c) => match c.color_space {
                LutColorSpace::LinearSrgb => c.eval(v),
                LutColorSpace::Srgb => {
                    let enc = linear_to_srgb_channel(v);
                    srgb_to_linear_channel(c.eval(enc))
                }
            },
            Self::Lut(l) => eval_uniform_lut1d_convex(&l.table, v),
        }
    }

    #[inline]
    fn as_srgb_tone(&self) -> Option<&ToneCurve1D> {
        match self {
            Self::Tone(c) if c.color_space == LutColorSpace::Srgb => Some(c),
            _ => None,
        }
    }
}

/// Optional master and per-channel (`R`, `G`, `B`) 1D curves.
///
/// Applied as `master` first on all three channels, followed by `red`, `green`,
/// and `blue` independently. Only `None` bypasses a channel without clamping
/// HDR inputs `> 1.0` or negative inputs `< 0.0` to `[0.0, 1.0]`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChannelCurves {
    /// Optional curve applied to all three RGB channels before per-channel curves.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub master: Option<Curve1D>,
    /// Optional red-channel curve.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub red: Option<Curve1D>,
    /// Optional green-channel curve.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub green: Option<Curve1D>,
    /// Optional blue-channel curve.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blue: Option<Curve1D>,
}

impl ChannelCurves {
    /// Return `true` when no curve is attached (true HDR-preserving bypass).
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.master.is_none() && self.red.is_none() && self.green.is_none() && self.blue.is_none()
    }

    /// Validate every attached curve.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some(ref c) = self.master {
            c.validate()?;
        }
        if let Some(ref c) = self.red {
            c.validate()?;
        }
        if let Some(ref c) = self.green {
            c.validate()?;
        }
        if let Some(ref c) = self.blue {
            c.validate()?;
        }
        Ok(())
    }

    /// Evaluate `master` then per-channel curves directly (without resampling)
    /// on a linear-sRGB triplet.
    #[inline]
    pub fn eval_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.is_identity() {
            return rgb;
        }
        let mut out = sanitize_rgb(rgb);
        if let Some(ref m) = self.master {
            out = [
                m.eval_linear(out[0]),
                m.eval_linear(out[1]),
                m.eval_linear(out[2]),
            ];
        }
        if let Some(ref r) = self.red {
            out[0] = r.eval_linear(out[0]);
        }
        if let Some(ref g) = self.green {
            out[1] = g.eval_linear(out[1]);
        }
        if let Some(ref b) = self.blue {
            out[2] = b.eval_linear(out[2]);
        }
        out
    }

    fn channel_curve(&self, c: usize) -> Option<&Curve1D> {
        match c {
            0 => self.red.as_ref(),
            1 => self.green.as_ref(),
            _ => self.blue.as_ref(),
        }
    }

    fn all_active_srgb_tone(&self) -> bool {
        if self.is_identity() {
            return false;
        }
        [&self.master, &self.red, &self.green, &self.blue]
            .into_iter()
            .flatten()
            .all(|c| c.as_srgb_tone().is_some())
    }
}

/// Serializable, pure-image parameter block for [`PointwiseGradeChain`].
///
/// Stages execute in order:
/// 1. `exposure_ev` (`2^exposure_ev`) fused algebraically with `matrix_3x3`
/// 2. `zones` (3-zone shadow/midtone/highlight + global [`ZoneGrade`])
/// 3. `hue_bands` (8-sector OKLCh [`HueBandAdjust`])
/// 4. `curves` (master + per-channel [`ChannelCurves`])
/// 5. Optional trailing [`CubeLut`] (configured by `lut_options`, stored on
///    [`PointwiseGradeChain`])
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorGradeParams {
    /// Exposure offset in EV stops (`0.0` = identity; linear gain `2^exposure_ev`).
    pub exposure_ev: f32,
    /// Row-major 3×3 RGB color matrix (default identity).
    pub matrix_3x3: [[f32; 3]; 3],
    /// Smooth 3-zone + global lift/gamma/gain/offset grading.
    pub zones: ZoneGrade,
    /// 8-sector OKLCh hue/saturation/lightness band adjustments.
    pub hue_bands: HueBandAdjust,
    /// Optional master + per-channel 1D curves.
    pub curves: ChannelCurves,
    /// Application options for the optional trailing [`CubeLut`].
    pub lut_options: LutApplyOptions,
}

impl Default for ColorGradeParams {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            matrix_3x3: IDENTITY_MATRIX_3X3,
            zones: ZoneGrade::default(),
            hue_bands: HueBandAdjust::default(),
            curves: ChannelCurves::default(),
            lut_options: LutApplyOptions::default(),
        }
    }
}

impl ColorGradeParams {
    /// Return the linear exposure gain `2^exposure_ev`.
    #[inline]
    pub fn ev_gain(&self) -> f32 {
        2.0f32.powf(self.exposure_ev)
    }

    /// Compute the algebraically fused `2^exposure_ev * matrix_3x3`, rejecting
    /// non-finite products.
    pub fn effective_matrix(&self) -> ImgResult<[[f32; 3]; 3]> {
        validate_exposure(self.exposure_ev)?;
        validate_color_matrix_3x3(&self.matrix_3x3)?;
        let gain = f64::from(self.ev_gain());
        let mut out = [[0.0f32; 3]; 3];
        for (r, row) in self.matrix_3x3.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                let prod = (f64::from(v) * gain) as f32;
                if !prod.is_finite() {
                    return Err(ImgError::malformed(
                        format!(
                            "ColorGradeParams fused exposure * matrix_3x3[{r}][{c}] is non-finite"
                        ),
                        None,
                    ));
                }
                out[r][c] = prod;
            }
        }
        Ok(out)
    }

    /// Return `true` when all parametric stages (ignoring any trailing LUT) are
    /// exact no-ops.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.exposure_ev == 0.0
            && self.matrix_3x3 == IDENTITY_MATRIX_3X3
            && self.zones.is_identity()
            && self.hue_bands.is_identity()
            && self.curves.is_identity()
    }

    /// Validate all parameters (rejecting `NaN`, `Inf`, and out-of-range values).
    pub fn validate(&self) -> ImgResult<()> {
        let _ = self.effective_matrix()?;
        self.zones.validate()?;
        self.hue_bands.validate()?;
        self.curves.validate()?;
        self.lut_options.validate()?;
        Ok(())
    }
}

/// Composable, validated, serializable pointwise color-grading pipeline
/// pairing [`ColorGradeParams`] with an optional trailing [`CubeLut`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PointwiseGradeChain {
    /// Parametric grading stages and trailing LUT options.
    pub params: ColorGradeParams,
    /// Optional pre-baked or trailing 1D/3D [`CubeLut`] (3D tetrahedral LUTs
    /// execute inside the fused SIMD path in `libimg-hal`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lut: Option<CubeLut>,
}

impl PointwiseGradeChain {
    /// Construct an identity [`PointwiseGradeChain`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a chain from [`ColorGradeParams`] without a trailing LUT.
    pub fn from_params(params: ColorGradeParams) -> Self {
        Self { params, lut: None }
    }

    /// Set exposure in EV stops (`2^ev` linear gain).
    pub fn with_exposure_ev(mut self, ev: f32) -> Self {
        self.params.exposure_ev = ev;
        self
    }

    /// Set the row-major 3×3 RGB color matrix.
    pub fn with_matrix_3x3(mut self, matrix: [[f32; 3]; 3]) -> Self {
        self.params.matrix_3x3 = matrix;
        self
    }

    /// Set the 3-zone + global [`ZoneGrade`].
    pub fn with_zones(mut self, zones: ZoneGrade) -> Self {
        self.params.zones = zones;
        self
    }

    /// Set the 8-sector OKLCh [`HueBandAdjust`].
    pub fn with_hue_bands(mut self, hue_bands: HueBandAdjust) -> Self {
        self.params.hue_bands = hue_bands;
        self
    }

    /// Set the master + per-channel [`ChannelCurves`].
    pub fn with_curves(mut self, curves: ChannelCurves) -> Self {
        self.params.curves = curves;
        self
    }

    /// Attach or clear the trailing [`CubeLut`].
    pub fn with_lut(mut self, lut: Option<CubeLut>) -> Self {
        self.lut = lut;
        self
    }

    /// Set the [`LutApplyOptions`] used for the trailing [`CubeLut`].
    pub fn with_lut_options(mut self, options: LutApplyOptions) -> Self {
        self.params.lut_options = options;
        self
    }

    /// Return `true` when every stage is an exact no-op (including when a
    /// trailing LUT is absent or has `lut_options.strength == 0.0`).
    #[inline]
    pub fn is_identity(&self) -> bool {
        let lut_inactive = self.lut.is_none() || self.params.lut_options.strength == 0.0;
        self.params.is_identity() && lut_inactive
    }

    /// Validate all parametric stages and the optional trailing [`CubeLut`].
    pub fn validate(&self) -> ImgResult<()> {
        self.params.validate()?;
        if let Some(ref lut) = self.lut {
            lut.validate()?;
        }
        Ok(())
    }

    /// Validate and compile this chain into a reusable [`PreparedGradeChain`]
    /// under [`ResourceBudget::default()`].
    pub fn prepare(&self) -> ImgResult<PreparedGradeChain> {
        self.prepare_with_budget(&ResourceBudget::default())
    }

    /// Validate and compile this chain into a reusable [`PreparedGradeChain`]
    /// under `budget`, borrowing nothing so it can be shared across frames and
    /// threads.
    pub fn prepare_with_budget(&self, budget: &ResourceBudget) -> ImgResult<PreparedGradeChain> {
        budget.validate()?;
        let eff_matrix = self.params.effective_matrix()?;
        self.params.zones.validate()?;
        self.params.hue_bands.validate()?;
        self.params.curves.validate()?;
        self.params.lut_options.validate()?;
        if let Some(ref lut) = self.lut {
            lut.validate()?;
        }

        let matrix = (eff_matrix != IDENTITY_MATRIX_3X3).then_some(eff_matrix);
        let zones =
            (!self.params.zones.is_identity()).then(|| self.params.zones.prepare_unchecked());
        let hue_bands = (!self.params.hue_bands.is_identity())
            .then(|| self.params.hue_bands.prepare_unchecked());

        let active_lut = self
            .lut
            .as_ref()
            .filter(|_| self.params.lut_options.strength > 0.0);
        let lut_bytes = active_lut.map_or(0u64, |l| {
            (l.table_bytes() as u64).saturating_add(l.title().map_or(0u64, |t| t.len() as u64))
        });

        let (curves_srgb, curve_tables) =
            compile_channel_curves(&self.params.curves, lut_bytes, budget)?;

        let lut = match active_lut {
            Some(src) => Some(src.try_clone_with_budget(budget)?),
            None => None,
        };

        let has_curves = curve_tables.iter().any(Option::is_some);
        let is_identity = matrix.is_none()
            && zones.is_none()
            && hue_bands.is_none()
            && !has_curves
            && lut.is_none();

        Ok(PreparedGradeChain {
            is_identity,
            matrix,
            zones,
            hue_bands,
            curves_srgb,
            curve_tables,
            lut,
            lut_options: self.params.lut_options,
        })
    }

    /// Evaluate the chain directly on one linear-sRGB triplet without
    /// resampling [`ToneCurve1D`] into a uniform table.
    ///
    /// Identity chains return `rgb` verbatim; active chains map non-finite RGB
    /// inputs to `0.0` and guarantee finite RGB outputs.
    pub fn eval_rgb_exact(&self, rgb: [f32; 3]) -> ImgResult<[f32; 3]> {
        self.validate()?;
        let eff_matrix = self.params.effective_matrix()?;
        let has_matrix = eff_matrix != IDENTITY_MATRIX_3X3;
        let has_zones = !self.params.zones.is_identity();
        let has_hue = !self.params.hue_bands.is_identity();
        let has_curves = !self.params.curves.is_identity();
        let active_lut = self
            .lut
            .as_ref()
            .filter(|_| self.params.lut_options.strength > 0.0);
        if !has_matrix && !has_zones && !has_hue && !has_curves && active_lut.is_none() {
            return Ok(rgb);
        }
        let mut v = sanitize_rgb(rgb);
        if has_matrix {
            v = eval_matrix_rgb(v, &eff_matrix);
        }
        if has_zones {
            v = eval_zones_rgb(v, &self.params.zones.prepare_unchecked());
        }
        if has_hue {
            v = eval_hue_bands_rgb(v, &self.params.hue_bands.prepare_unchecked());
        }
        if has_curves {
            v = self.params.curves.eval_rgb(v);
        }
        if let Some(lut) = active_lut {
            v = lut.eval_rgb_with_opts_unchecked(v, self.params.lut_options);
        }
        Ok(v)
    }

    /// Validate, prepare, and apply this chain in place to `rgba` in a single
    /// fused scalar pass, preserving alpha bit-identically.
    pub fn apply_rgba_f32(&self, rgba: &mut [[f32; 4]]) -> ImgResult<()> {
        let prepared = self.prepare()?;
        prepared.apply_rgba_f32(rgba);
        Ok(())
    }

    /// Validate, prepare, and apply this chain in place to `rgba` across up to
    /// `max_workers` (capped at [`MAX_GRADE_WORKERS`]) scoped threads, returning
    /// the worker count used.
    pub fn apply_rgba_f32_parallel(
        &self,
        rgba: &mut [[f32; 4]],
        max_workers: Option<usize>,
    ) -> ImgResult<usize> {
        let prepared = self.prepare()?;
        prepared.apply_rgba_f32_parallel(rgba, max_workers)
    }

    /// Bake this chain into a single `size^3` (`17..=65`) 3D [`CubeLut`] over
    /// `[0, 1]^3` in linear sRGB under `budget` without double-resampling curves.
    pub fn bake_to_cube_lut(&self, size: usize, budget: &ResourceBudget) -> ImgResult<CubeLut> {
        let opts = LutBakeOptions {
            size,
            ..LutBakeOptions::default()
        };
        self.bake_to_cube_lut_with_options(&opts, budget)
    }

    /// Bake this chain into a single 3D [`CubeLut`] using `opts` under `budget`.
    pub fn bake_to_cube_lut_with_options(
        &self,
        opts: &LutBakeOptions,
        budget: &ResourceBudget,
    ) -> ImgResult<CubeLut> {
        let eff_matrix = self.params.effective_matrix()?;
        let mut stages = [LutChainStage::Matrix3x3(IDENTITY_MATRIX_3X3); 5];
        let mut n = 0usize;
        if eff_matrix != IDENTITY_MATRIX_3X3 {
            stages[n] = LutChainStage::Matrix3x3(eff_matrix);
            n += 1;
        }
        if !self.params.zones.is_identity() {
            stages[n] = LutChainStage::ZoneGrade(&self.params.zones);
            n += 1;
        }
        if !self.params.hue_bands.is_identity() {
            stages[n] = LutChainStage::HueBandAdjust(&self.params.hue_bands);
            n += 1;
        }
        if !self.params.curves.is_identity() {
            stages[n] = LutChainStage::ChannelCurves(&self.params.curves);
            n += 1;
        }
        if let Some(ref lut) = self.lut {
            stages[n] = LutChainStage::CubeLut {
                lut,
                options: self.params.lut_options,
            };
            n += 1;
        } else {
            self.params.lut_options.validate()?;
        }
        // Validate inactive zones/hue_bands too so invalid crossover/feather/gate
        // settings still fail closed even when deltas are identity.
        self.params.zones.validate()?;
        self.params.hue_bands.validate()?;
        bake_lut_chain_with_options(&stages[..n], opts, budget)
    }
}

// ============================================================================
// Compiled (prepared) representation & zero-copy HAL lowering view
// ============================================================================

/// Precomputed [`ZoneGrade`] parameters for branch-minimal fused execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedZoneGrade {
    /// Whether any of `shadows`, `midtones`, or `highlights` is non-identity.
    pub has_zoned: bool,
    /// Whether any of `shadows`, `midtones`, or `highlights` has `gamma != 1.0`.
    pub has_zoned_gamma: bool,
    /// Whether `global` is non-identity.
    pub has_global: bool,
    /// Whether `global` has `gamma != 1.0`.
    pub has_global_gamma: bool,
    /// `shadow_crossover - feather`.
    pub shadow_edge0: f32,
    /// `highlight_crossover - feather`.
    pub highlight_edge0: f32,
    /// `1.0 / (2.0 * feather)`.
    pub inv_span: f32,
    /// `0.5 * balance`.
    pub balance_shift: f32,
    /// Shadow-zone parameters.
    pub shadows: LiftGammaGain,
    /// Midtone-zone parameters.
    pub midtones: LiftGammaGain,
    /// Highlight-zone parameters.
    pub highlights: LiftGammaGain,
    /// Global parameters.
    pub global: LiftGammaGain,
}

/// Precomputed [`HueBandAdjust`] parameters (structure-of-arrays, radians).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedHueBands {
    /// Per-sector hue rotation in radians in `[-PI, PI]`.
    pub hue_shift_rad: [f32; HUE_BAND_COUNT],
    /// Per-sector chroma scale in `[0.0, MAX_HUE_SAT_SCALE]`.
    pub sat_scale: [f32; HUE_BAND_COUNT],
    /// Per-sector OKLab lightness delta in `[-MAX_HUE_LUMA_SHIFT, MAX_HUE_LUMA_SHIFT]`.
    pub luma_shift: [f32; HUE_BAND_COUNT],
    /// `1.0 / chroma_gate` when `chroma_gate > 1e-6`, else `0.0` (step gate at `1e-6`).
    pub inv_chroma_gate: f32,
}

/// Borrowed, zero-copy view of a validated [`PreparedGradeChain`] used by
/// `libimg-hal` to lower directly into `libimg-simd` kernels.
#[derive(Debug, Clone, Copy)]
pub struct PreparedGradeView<'a> {
    /// `true` when the entire chain is an exact `O(1)` no-op.
    pub is_identity: bool,
    /// Fused `2^exposure_ev * matrix_3x3`, or `None` when identity.
    pub matrix: Option<&'a [[f32; 3]; 3]>,
    /// Precomputed 3-zone + global grade, or `None` when identity.
    pub zones: Option<&'a PreparedZoneGrade>,
    /// Precomputed 8-sector OKLCh hue bands, or `None` when identity.
    pub hue_bands: Option<&'a PreparedHueBands>,
    /// When `true`, non-empty `curves[c]` slices are indexed and valued in sRGB
    /// (`[0, 1]`), wrapping each active channel in `linear_to_srgb` / `srgb_to_linear`.
    pub curves_srgb: bool,
    /// Per-channel uniform `[0, 1]` 1D LUTs (empty slice = channel bypass).
    pub curves: [&'a [f32]; 3],
    /// Optional active trailing [`CubeLut`] (`lut_options.strength > 0.0`).
    pub lut: Option<&'a CubeLut>,
    /// Validated options for `lut`.
    pub lut_options: LutApplyOptions,
}

/// Validated, immutable, precompiled [`PointwiseGradeChain`].
///
/// Calling [`Self::apply_rgba_f32`] or [`Self::apply_tile_rgba_f32`] performs
/// zero heap allocations and runs every active stage in one fused pass.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedGradeChain {
    is_identity: bool,
    matrix: Option<[[f32; 3]; 3]>,
    zones: Option<PreparedZoneGrade>,
    hue_bands: Option<PreparedHueBands>,
    curves_srgb: bool,
    curve_tables: [Option<Vec<f32>>; 3],
    lut: Option<CubeLut>,
    lut_options: LutApplyOptions,
}

impl PreparedGradeChain {
    /// Return `true` when every stage is inactive (`O(1)` bypass).
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.is_identity
    }

    /// Borrow a zero-copy view of the compiled stages.
    #[inline]
    pub fn as_view(&self) -> PreparedGradeView<'_> {
        PreparedGradeView {
            is_identity: self.is_identity,
            matrix: self.matrix.as_ref(),
            zones: self.zones.as_ref(),
            hue_bands: self.hue_bands.as_ref(),
            curves_srgb: self.curves_srgb,
            curves: [
                self.curve_tables[0].as_deref().unwrap_or(&[]),
                self.curve_tables[1].as_deref().unwrap_or(&[]),
                self.curve_tables[2].as_deref().unwrap_or(&[]),
            ],
            lut: self.lut.as_ref(),
            lut_options: self.lut_options,
        }
    }

    /// Evaluate the compiled chain on one linear-sRGB triplet.
    ///
    /// Identity chains return `rgb` verbatim; active chains map non-finite RGB
    /// inputs to `0.0` and guarantee finite RGB outputs.
    #[inline]
    pub fn eval_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.is_identity {
            return rgb;
        }
        eval_prepared_rgb(rgb, &self.as_view())
    }

    /// Apply the compiled chain in place to `rgba` in a single fused scalar
    /// pass with zero intermediate allocations, preserving alpha bit-identically.
    ///
    /// Identity chains return immediately in `O(1)` without modifying `rgba`.
    pub fn apply_rgba_f32(&self, rgba: &mut [[f32; 4]]) {
        if self.is_identity || rgba.is_empty() {
            return;
        }
        let view = self.as_view();
        for px in rgba.iter_mut() {
            let out = eval_prepared_rgb([px[0], px[1], px[2]], &view);
            px[0] = out[0];
            px[1] = out[1];
            px[2] = out[2];
        }
    }

    /// Apply the compiled chain in place to `rgba` using capped
    /// `std::thread::scope` parallelism (`<= MAX_GRADE_WORKERS`) when
    /// `rgba.len() >= DEFAULT_GRADE_PARALLEL_THRESHOLD_PX`, returning the
    /// number of workers used (`1` when bypassed or run inline).
    ///
    /// Output is bit-exact with [`Self::apply_rgba_f32`].
    pub fn apply_rgba_f32_parallel(
        &self,
        rgba: &mut [[f32; 4]],
        max_workers: Option<usize>,
    ) -> ImgResult<usize> {
        let workers = resolve_grade_workers(max_workers)?;
        if self.is_identity || rgba.is_empty() {
            return Ok(1);
        }
        for_each_rgba_chunk_parallel(rgba, Some(workers), |chunk| self.apply_rgba_f32(chunk))
    }

    /// Apply the compiled chain in place to a strided `tile_w × tile_h` tile
    /// inside `rgba`, preserving alpha and out-of-tile padding pixels verbatim.
    pub fn apply_tile_rgba_f32(
        &self,
        tile_w: u32,
        tile_h: u32,
        row_stride_px: usize,
        rgba: &mut [[f32; 4]],
    ) -> ImgResult<()> {
        validate_tile_bounds(tile_w, tile_h, row_stride_px, rgba.len())?;
        if self.is_identity {
            return Ok(());
        }
        let w = tile_w as usize;
        let h = tile_h as usize;
        for row in 0..h {
            let off = row * row_stride_px;
            self.apply_rgba_f32(&mut rgba[off..off + w]);
        }
        Ok(())
    }

    /// Bake this compiled chain into a `size^3` (`17..=65`) 3D [`CubeLut`] over
    /// `[0, 1]^3` in linear sRGB under `budget`.
    pub fn bake_to_cube_lut(&self, size: usize, budget: &ResourceBudget) -> ImgResult<CubeLut> {
        let opts = LutBakeOptions {
            size,
            ..LutBakeOptions::default()
        };
        crate::lut::bake_lut_fn_with_options(&opts, budget, |rgb| self.eval_rgb(rgb))
    }
}

/// Apply a [`PointwiseGradeChain`] in place to `rgba` (single-threaded safe path).
#[inline]
pub fn apply_pointwise_grade_rgba_f32(
    rgba: &mut [[f32; 4]],
    chain: &PointwiseGradeChain,
) -> ImgResult<()> {
    chain.apply_rgba_f32(rgba)
}

/// Apply a [`PointwiseGradeChain`] in place to `rgba` using capped scoped
/// parallelism (`<= MAX_GRADE_WORKERS`), returning the worker count used.
#[inline]
pub fn apply_pointwise_grade_rgba_f32_parallel(
    rgba: &mut [[f32; 4]],
    chain: &PointwiseGradeChain,
    max_workers: Option<usize>,
) -> ImgResult<usize> {
    chain.apply_rgba_f32_parallel(rgba, max_workers)
}

// ============================================================================
// Capped parallel chunk dispatch
// ============================================================================

/// Return the default worker count for parallel pointwise grading:
/// `std::thread::available_parallelism()` clamped to `1..=DEFAULT_GRADE_WORKERS`.
#[inline]
pub fn default_grade_workers() -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, DEFAULT_GRADE_WORKERS)
}

pub(crate) fn resolve_grade_workers(max_workers: Option<usize>) -> ImgResult<usize> {
    match max_workers {
        Some(0) => Err(ImgError::malformed_bounds(
            "grade max_workers must be at least 1",
            None,
            1,
            0,
        )),
        Some(w) => Ok(w.min(MAX_GRADE_WORKERS)),
        None => Ok(default_grade_workers()),
    }
}

/// Dispatch `f` over disjoint, 64-pixel-aligned (`1 KiB`) mutable chunks of
/// `rgba` using `std::thread::scope` capped at [`MAX_GRADE_WORKERS`].
///
/// - `max_workers = Some(0)` returns an error; values above
///   [`MAX_GRADE_WORKERS`] are clamped to [`MAX_GRADE_WORKERS`]; `None` uses
///   [`default_grade_workers`].
/// - Buffers smaller than [`DEFAULT_GRADE_PARALLEL_THRESHOLD_PX`] (or when
///   `workers == 1`) run inline on the calling thread without spawning.
/// - The calling thread executes the first chunk directly (spawning at most
///   `workers - 1` scoped threads) and falls back inline if the OS refuses to
///   spawn a thread.
/// - Returns the number of threads that participated (`1..=MAX_GRADE_WORKERS`).
pub fn for_each_rgba_chunk_parallel<F>(
    rgba: &mut [[f32; 4]],
    max_workers: Option<usize>,
    f: F,
) -> ImgResult<usize>
where
    F: Fn(&mut [[f32; 4]]) + Sync,
{
    let requested = resolve_grade_workers(max_workers)?;
    if requested <= 1 || rgba.len() < DEFAULT_GRADE_PARALLEL_THRESHOLD_PX {
        if !rgba.is_empty() {
            f(rgba);
        }
        return Ok(1);
    }
    let raw_chunk = rgba.len().div_ceil(requested).max(MIN_GRADE_CHUNK_PX);
    let chunk_px = raw_chunk.next_multiple_of(CHUNK_ALIGN_PX);
    if chunk_px >= rgba.len() {
        f(rgba);
        return Ok(1);
    }

    let f_ref = &f;
    let mut chunks = rgba.chunks_mut(chunk_px);
    let Some(first) = chunks.next() else {
        return Ok(1);
    };
    // Stack-backed `Mutex<Option<...>>` slots avoid heap allocation for chunk
    // slices while letting the caller recover and run a chunk inline if
    // `spawn_scoped` returns `Err` (since `spawn_scoped` drops its closure).
    let slots: [std::sync::Mutex<Option<&mut [[f32; 4]]>>; MAX_GRADE_WORKERS - 1] =
        [const { std::sync::Mutex::new(None) }; MAX_GRADE_WORKERS - 1];
    let mut extra_len = 0usize;
    for chunk in chunks {
        if extra_len < slots.len() {
            if let Ok(mut guard) = slots[extra_len].lock() {
                *guard = Some(chunk);
                extra_len += 1;
            } else {
                f_ref(chunk);
            }
        } else {
            f_ref(chunk);
        }
    }
    if extra_len == 0 {
        f_ref(first);
        return Ok(1);
    }

    let active_slots = &slots[..extra_len];
    let spawned = std::thread::scope(|scope| {
        let mut count = 0usize;
        for slot in active_slots {
            let res = std::thread::Builder::new()
                .name(String::from("libimg-grade"))
                .spawn_scoped(scope, move || {
                    let taken = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some(chunk) = taken {
                        f_ref(chunk);
                    }
                });
            if res.is_ok() {
                count += 1;
            } else if let Some(chunk) = slot.lock().ok().and_then(|mut g| g.take()) {
                f_ref(chunk);
            }
        }
        f_ref(first);
        count
    });
    Ok(1 + spawned)
}

fn validate_tile_bounds(
    tile_w: u32,
    tile_h: u32,
    row_stride_px: usize,
    len: usize,
) -> ImgResult<()> {
    if tile_w == 0 || tile_h == 0 {
        return Err(ImgError::malformed(
            "tile dimensions must be strictly positive",
            None,
        ));
    }
    let w = tile_w as usize;
    let h = tile_h as usize;
    if row_stride_px < w {
        return Err(ImgError::malformed(
            format!("tile row_stride_px {row_stride_px} < tile_w {w}"),
            None,
        ));
    }
    let needed = checked_tile_needed(w, h, row_stride_px, "grade_apply_tile")?;
    if len < needed {
        return Err(ImgError::malformed_bounds(
            "tile buffer shorter than required stride * height",
            None,
            needed as u64,
            len as u64,
        ));
    }
    Ok(())
}

// ============================================================================
// Validation & curve compilation helpers
// ============================================================================

pub(crate) fn check_scalar_range(v: f32, lo: f32, hi: f32, label: &str) -> ImgResult<()> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(ImgError::malformed(
            format!("{label} must be finite in [{lo}, {hi}]"),
            None,
        ));
    }
    Ok(())
}

fn check_range(v: f32, lo: f32, hi: f32, label: &str, field: &str, idx: usize) -> ImgResult<()> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(ImgError::malformed(
            format!("{label}.{field}[{idx}] must be finite in [{lo}, {hi}]"),
            None,
        ));
    }
    Ok(())
}

fn compile_channel_curves(
    curves: &ChannelCurves,
    extra_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<(bool, [Option<Vec<f32>>; 3])> {
    if curves.is_identity() {
        budget.check_alloc_bytes(extra_bytes)?;
        return Ok((false, [None, None, None]));
    }
    let curves_srgb = curves.all_active_srgb_tone();
    let mut lens = [0usize; 3];
    let mut total_bytes = extra_bytes;
    for (c, len_slot) in lens.iter_mut().enumerate() {
        let ch = curves.channel_curve(c);
        let len = match (curves.master.as_ref(), ch) {
            (None, None) => 0,
            (None, Some(Curve1D::Lut(l))) | (Some(Curve1D::Lut(l)), None) => l.table.len(),
            _ => GRADE_CURVE_LUT_SIZE,
        };
        *len_slot = len;
        let bytes = (len as u64)
            .checked_mul(core::mem::size_of::<f32>() as u64)
            .ok_or_else(|| ImgError::overflow("grade_curve_bytes", Some(len as u64), None))?;
        total_bytes = total_bytes
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow("grade_prepare_bytes", Some(total_bytes), None))?;
    }
    budget.check_alloc_bytes(total_bytes)?;

    let mut tables: [Option<Vec<f32>>; 3] = [None, None, None];
    let inv = 1.0 / ((GRADE_CURVE_LUT_SIZE - 1) as f64);
    for c in 0..3 {
        let len = lens[c];
        if len == 0 {
            continue;
        }
        let mut tbl = Vec::new();
        tbl.try_reserve_exact(len).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, total_bytes)
        })?;
        match (curves.master.as_ref(), curves.channel_curve(c)) {
            (None, Some(Curve1D::Lut(l))) | (Some(Curve1D::Lut(l)), None) => {
                tbl.extend_from_slice(&l.table);
            }
            (master, ch) if curves_srgb => {
                let mt = master.and_then(Curve1D::as_srgb_tone);
                let ct = ch.and_then(Curve1D::as_srgb_tone);
                for i in 0..GRADE_CURVE_LUT_SIZE {
                    let mut v = ((i as f64) * inv) as f32;
                    if let Some(m) = mt {
                        v = m.eval(v);
                    }
                    if let Some(k) = ct {
                        v = k.eval(v);
                    }
                    tbl.push(clamp01_pos(v));
                }
            }
            (master, ch) => {
                for i in 0..GRADE_CURVE_LUT_SIZE {
                    let mut v = ((i as f64) * inv) as f32;
                    if let Some(m) = master {
                        v = m.eval_linear(v);
                    }
                    if let Some(k) = ch {
                        v = k.eval_linear(v);
                    }
                    tbl.push(clamp_finite(v));
                }
            }
        }
        tables[c] = Some(tbl);
    }
    Ok((curves_srgb, tables))
}

// ============================================================================
// Strictly FMA-free IEEE-754 scalar math (0-ULP contract with `libimg-simd`)
// ============================================================================

#[inline(always)]
pub(crate) fn sanitize_finite(v: f32) -> f32 {
    if (v.to_bits() & 0x7fff_ffff) <= 0x7f7f_ffff {
        v
    } else {
        0.0
    }
}

#[inline(always)]
pub(crate) fn sanitize_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        sanitize_finite(rgb[0]),
        sanitize_finite(rgb[1]),
        sanitize_finite(rgb[2]),
    ]
}

#[inline(always)]
pub(crate) fn max0_pos(v: f32) -> f32 {
    if v > 0.0 { v } else { 0.0 }
}

#[inline(always)]
pub(crate) fn clamp01_pos(v: f32) -> f32 {
    if v > 0.0 {
        if v < 1.0 { v } else { 1.0 }
    } else {
        0.0
    }
}

/// Map non-finite (`NaN`, `±Inf`) and non-positive (`<= 0.0`, including `-0.0`)
/// values to `+0.0`, and clamp finite values `>= 1.0` to `1.0`.
#[inline(always)]
pub(crate) fn sanitize_unit(v: f32) -> f32 {
    clamp01_pos(sanitize_finite(v))
}

#[inline(always)]
pub(crate) fn smoothstep01(t: f32) -> f32 {
    let u = clamp01_pos(t);
    (u * u) * (3.0 - 2.0 * u)
}

#[inline(always)]
fn horner4(x: f32, c: &[f32; 4]) -> f32 {
    let mut acc = c[3];
    acc = acc * x + c[2];
    acc = acc * x + c[1];
    acc * x + c[0]
}

#[inline(always)]
fn horner5(x: f32, c: &[f32; 5]) -> f32 {
    let mut acc = c[4];
    acc = acc * x + c[3];
    acc = acc * x + c[2];
    acc = acc * x + c[1];
    acc * x + c[0]
}

#[inline(always)]
fn horner7(x: f32, c: &[f32; 7]) -> f32 {
    let mut acc = c[6];
    acc = acc * x + c[5];
    acc = acc * x + c[4];
    acc = acc * x + c[3];
    acc = acc * x + c[2];
    acc = acc * x + c[1];
    acc * x + c[0]
}

/// Strictly FMA-free `2^y` for `y <= 0.0` (and bounded `y < 128.0`), returning
/// `0.0` for `NaN` or `y < -150.0` and `f32::MAX` for `y >= 128.0`.
#[inline(always)]
pub(crate) fn fast_exp2(y: f32) -> f32 {
    if y >= 128.0 {
        return f32::MAX;
    }
    if y.is_nan() || y < -150.0 {
        return 0.0;
    }
    let kf = (y + 0.5).floor();
    let r = y - kf;
    let poly = horner7(r, &EXP2_POLY);
    let k = kf as i32;
    let k_hi = k >> 1;
    let k_lo = k - k_hi;
    let s_hi = f32::from_bits(((k_hi + 127) as u32) << 23);
    let s_lo = f32::from_bits(((k_lo + 127) as u32) << 23);
    clamp_finite((poly * s_hi) * s_lo)
}

#[inline(always)]
fn fast_pow_pos(x: f32, p: f32) -> f32 {
    if x <= 0.0 || x.is_nan() || p == 1.0 {
        return x;
    }
    let sub = x < f32::MIN_POSITIVE;
    let xn = if sub { x * TWO_POW_24 } else { x };
    let e_bias = if sub { -24i32 } else { 0i32 };
    let adj = xn.to_bits().wrapping_add(LOG2_BIAS_BITS);
    let e = ((adj >> 23) as i32) - 127 + e_bias;
    let m = f32::from_bits((adj & 0x007f_ffff) + SQRT_HALF_BITS);
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let l2 = (e as f32) + u * horner4(u2, &LOG2_POLY);
    fast_exp2(p * l2)
}

#[inline(always)]
fn fast_cbrt_nonneg(x: f32) -> f32 {
    if x <= 0.0 || x.is_nan() {
        return 0.0;
    }
    let small = x < CBRT_SMALL_THRESHOLD;
    let xs = if small { x * TWO_POW_120 } else { x };
    let mut y = f32::from_bits(xs.to_bits() / 3 + CBRT_MAGIC);
    y = (2.0 * y + xs / (y * y)) * INV_THREE;
    y = (2.0 * y + xs / (y * y)) * INV_THREE;
    if small { y * TWO_POW_NEG_40 } else { y }
}

#[inline(always)]
pub(crate) fn atan2_octants(b: f32, a: f32) -> f32 {
    let ax = f32::from_bits(a.to_bits() & 0x7fff_ffff);
    let ay = f32::from_bits(b.to_bits() & 0x7fff_ffff);
    let swap = ay > ax;
    let mn = if swap { ax } else { ay };
    let mx = if swap { ay } else { ax };
    let z = if mx > 0.0 { mn / mx } else { 0.0 };
    let z2 = z * z;
    let mut t = clamp01_pos(z * horner7(z2, &ATAN_OCT_POLY));
    if swap {
        t = 2.0 - t;
    }
    if a < 0.0 {
        t = 4.0 - t;
    }
    if b < 0.0 {
        t = 8.0 - t;
    }
    if t >= 8.0 { 0.0 } else { t }
}

#[inline(always)]
fn sincos_poly(angle: f32) -> (f32, f32) {
    let abs_a = f32::from_bits(angle.to_bits() & 0x7fff_ffff);
    let flip = abs_a > FRAC_PI_2;
    let signed_pi = f32::from_bits(PI.to_bits() | (angle.to_bits() & 0x8000_0000));
    let r = if flip { signed_pi - angle } else { angle };
    let r2 = r * r;
    let s = r * horner5(r2, &SIN_POLY);
    let c0 = horner5(r2, &COS_POLY);
    let c = if flip { -c0 } else { c0 };
    (s, c)
}

#[inline(always)]
pub(crate) fn eval_matrix_rgb(rgb: [f32; 3], m: &[[f32; 3]; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    [
        clamp_finite((m[0][0] * r + m[0][1] * g) + m[0][2] * b),
        clamp_finite((m[1][0] * r + m[1][1] * g) + m[1][2] * b),
        clamp_finite((m[2][0] * r + m[2][1] * g) + m[2][2] * b),
    ]
}

#[inline(always)]
fn eval_zone_weights(y: f32, z: &PreparedZoneGrade) -> [f32; 3] {
    let yc = clamp01_pos(y);
    let yb = clamp01_pos(yc + z.balance_shift);
    let mut ws = 1.0 - smoothstep01((yb - z.shadow_edge0) * z.inv_span);
    let mut wh = smoothstep01((yb - z.highlight_edge0) * z.inv_span);
    let sh = ws + wh;
    let wm = if sh > 1.0 {
        let inv = 1.0 / sh;
        ws *= inv;
        wh *= inv;
        0.0
    } else {
        1.0 - sh
    };
    [ws, wm, wh]
}

#[inline(always)]
fn apply_lgg_channel(x: f32, lift: f32, gain: f32, offset: f32, gamma: f32, do_gamma: bool) -> f32 {
    let lifted = x + lift * (1.0 - clamp01_pos(x));
    let x1 = clamp_finite(gain * lifted + offset);
    if do_gamma {
        fast_pow_pos(x1, gamma)
    } else {
        x1
    }
}

#[inline(always)]
pub(crate) fn eval_zones_rgb(mut rgb: [f32; 3], z: &PreparedZoneGrade) -> [f32; 3] {
    if z.has_zoned {
        let y = (LUMA_R * rgb[0] + LUMA_G * rgb[1]) + LUMA_B * rgb[2];
        let [ws, wm, wh] = eval_zone_weights(y, z);
        for (c, ch) in rgb.iter_mut().enumerate() {
            let lift =
                (ws * z.shadows.lift[c] + wm * z.midtones.lift[c]) + wh * z.highlights.lift[c];
            let gain =
                (ws * z.shadows.gain[c] + wm * z.midtones.gain[c]) + wh * z.highlights.gain[c];
            let off = (ws * z.shadows.offset[c] + wm * z.midtones.offset[c])
                + wh * z.highlights.offset[c];
            let gamma = if z.has_zoned_gamma {
                (ws * z.shadows.gamma[c] + wm * z.midtones.gamma[c]) + wh * z.highlights.gamma[c]
            } else {
                1.0
            };
            *ch = apply_lgg_channel(*ch, lift, gain, off, gamma, z.has_zoned_gamma);
        }
    }
    if z.has_global {
        for (c, ch) in rgb.iter_mut().enumerate() {
            *ch = apply_lgg_channel(
                *ch,
                z.global.lift[c],
                z.global.gain[c],
                z.global.offset[c],
                z.global.gamma[c],
                z.has_global_gamma,
            );
        }
    }
    rgb
}

/// Strictly FMA-free Ottosson 2020 linear sRGB (D65) -> OKLab `[L, a, b]`
/// matching `libimg-simd` to 0 ULP. Expects finite `rgb` (negative channels
/// clamp to `+0.0`).
#[inline(always)]
pub(crate) fn linear_srgb_to_oklab_fast(rgb: [f32; 3]) -> [f32; 3] {
    let r = max0_pos(rgb[0]);
    let g = max0_pos(rgb[1]);
    let b = max0_pos(rgb[2]);

    // Ottosson 2020 linear sRGB (D65) -> OKLab (matches `crate::look`).
    let l = clamp_finite((0.412_221_46 * r + 0.536_332_55 * g) + 0.051_445_995 * b);
    let m = clamp_finite((0.211_903_5 * r + 0.680_699_5 * g) + 0.107_396_96 * b);
    let s = clamp_finite((0.088_302_46 * r + 0.281_718_85 * g) + 0.629_978_7 * b);

    let l_ = fast_cbrt_nonneg(l);
    let m_ = fast_cbrt_nonneg(m);
    let s_ = fast_cbrt_nonneg(s);

    [
        (0.210_454_26 * l_ + 0.793_617_8 * m_) - 0.004_072_047 * s_,
        (1.977_998_5 * l_ - 2.428_592_2 * m_) + 0.450_593_7 * s_,
        (0.025_904_037 * l_ + 0.782_771_77 * m_) - 0.808_675_77 * s_,
    ]
}

#[inline(always)]
pub(crate) fn eval_hue_bands_rgb(rgb: [f32; 3], hb: &PreparedHueBands) -> [f32; 3] {
    let [ok_l, ok_a, ok_b] = linear_srgb_to_oklab_fast(rgb);

    let chroma = (ok_a * ok_a + ok_b * ok_b).sqrt();
    let (nl, na, nb) = if chroma > HUE_NEUTRAL_CHROMA_EPS {
        let oct = atan2_octants(ok_b, ok_a);
        let kf = oct.floor();
        let k0 = (kf as usize) & 7;
        let k1 = (k0 + 1) & 7;
        let frac = oct - kf;
        let sr = (frac - 0.5) * PI;
        let sr2 = sr * sr;
        let w1 = clamp01_pos(0.5 + 0.5 * (sr * horner5(sr2, &SIN_POLY)));
        let w0 = 1.0 - w1;

        let dh = hb.hue_shift_rad[k0] * w0 + hb.hue_shift_rad[k1] * w1;
        let sat = hb.sat_scale[k0] * w0 + hb.sat_scale[k1] * w1;
        let dl = hb.luma_shift[k0] * w0 + hb.luma_shift[k1] * w1;

        let gate = if hb.inv_chroma_gate > 0.0 {
            smoothstep01(chroma * hb.inv_chroma_gate)
        } else {
            1.0
        };
        let (sin_dh, cos_dh) = sincos_poly(dh);
        let ra = (ok_a * cos_dh - ok_b * sin_dh) * sat;
        let rb = (ok_a * sin_dh + ok_b * cos_dh) * sat;
        let rl = max0_pos(ok_l + dl * gate);
        (rl, ra, rb)
    } else {
        (ok_l, ok_a, ok_b)
    };

    let il_ = max0_pos((nl + 0.396_337_78 * na) + 0.215_803_76 * nb);
    let im_ = max0_pos((nl - 0.105_561_346 * na) - 0.063_854_17 * nb);
    let is_ = max0_pos((nl - 0.089_484_18 * na) - 1.291_485_5 * nb);

    let il = clamp_finite((il_ * il_) * il_);
    let im = clamp_finite((im_ * im_) * im_);
    let is = clamp_finite((is_ * is_) * is_);

    [
        max0_pos(clamp_finite(
            (4.076_741_7 * il - 3.307_711_6 * im) + 0.230_969_94 * is,
        )),
        max0_pos(clamp_finite(
            (-1.268_438 * il + 2.609_757_4 * im) - 0.341_319_38 * is,
        )),
        max0_pos(clamp_finite(
            (-0.004_196_086_3 * il - 0.703_418_6 * im) + 1.707_614_7 * is,
        )),
    ]
}

#[inline(always)]
fn eval_prepared_curve_channel(x: f32, table: &[f32], srgb: bool) -> f32 {
    if table.len() < 2 {
        return x;
    }
    let u = clamp01_pos(x);
    if srgb {
        let enc = linear_to_srgb_channel(u);
        let mapped = eval_uniform_lut1d_convex(table, enc);
        clamp_finite(srgb_to_linear_channel(mapped))
    } else {
        eval_uniform_lut1d_convex(table, u)
    }
}

#[inline(always)]
fn eval_prepared_rgb(rgb: [f32; 3], view: &PreparedGradeView<'_>) -> [f32; 3] {
    let mut v = sanitize_rgb(rgb);
    if let Some(m) = view.matrix {
        v = eval_matrix_rgb(v, m);
    }
    if let Some(z) = view.zones {
        v = eval_zones_rgb(v, z);
    }
    if let Some(hb) = view.hue_bands {
        v = eval_hue_bands_rgb(v, hb);
    }
    if !view.curves[0].is_empty() || !view.curves[1].is_empty() || !view.curves[2].is_empty() {
        v = [
            eval_prepared_curve_channel(v[0], view.curves[0], view.curves_srgb),
            eval_prepared_curve_channel(v[1], view.curves[1], view.curves_srgb),
            eval_prepared_curve_channel(v[2], view.curves[2], view.curves_srgb),
        ];
    }
    if let Some(lut) = view.lut {
        v = lut.eval_rgb_with_opts_unchecked(v, view.lut_options);
    }
    v
}
