//! Pure mathematical mask primitives, exact `256×256` tile coverage summaries,
//! `O(1)`-radius guided edge refinement, and a safe mask-sparse halo-tiled
//! parallel CPU scheduler (non-`wasm32`).
//!
//! All per-pixel evaluation math is strictly FMA-free (separate IEEE-754
//! multiply and add/subtract, correctly rounded division and `sqrt`, and the
//! same clean-room `cbrt`/`atan2` polynomials as [`crate::grade`]) so prepared
//! pointwise masks match `libimg-simd`'s `mask_eval_f32` to 0 ULP across
//! `x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`. Note that
//! [`RadialGradientMask::prepare`] calls `f64::sin_cos` once on the scalar
//! `rotation_rad` parameter when building the `2×2` inverse-transform matrix;
//! given a [`PreparedMask`], per-pixel evaluation uses no `libm` calls.
//!
//! This module intentionally contains no document trees, selection/brush UI
//! state, or application presets.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::grade::{
    DEFAULT_GRADE_PARALLEL_THRESHOLD_PX, HUE_NEUTRAL_CHROMA_EPS, LUMA_B, LUMA_G, LUMA_R,
    MAX_GRADE_WORKERS, MIN_GRADE_CHUNK_PX, atan2_octants, check_scalar_range, clamp01_pos,
    linear_srgb_to_oklab_fast, max0_pos, resolve_grade_workers, sanitize_finite, sanitize_rgb,
    sanitize_unit, smoothstep01,
};
use crate::lut::clamp_finite;
use crate::{check_rgba_slice, checked_pixel_count};

/// Canonical tile edge in pixels for [`MaskTileSummary`] and the mask-sparse
/// halo-tiled parallel scheduler (`256×256`).
pub const MASK_SUMMARY_TILE_SIZE: u32 = 256;

/// Minimum non-degenerate gradient segment length or ellipse radius in pixels.
pub const MIN_MASK_SPAN: f32 = 1.0e-6;

/// Maximum absolute pixel-space coordinate or ellipse radius (`1e7`).
pub const MAX_MASK_COORD: f32 = 1.0e7;

/// Maximum absolute rotation angle in radians for [`RadialGradientMask`].
pub const MAX_MASK_ROTATION_RAD: f32 = 1.0e4;

/// Maximum linear luminance bound or feather for [`LuminosityRangeMask`].
pub const MAX_MASK_RANGE_LUMA: f32 = 1.0e6;

/// Maximum OKLab lightness, distance tolerance, or chroma tolerance for
/// [`ColorRangeMask`].
pub const MAX_COLOR_RANGE_TOLERANCE: f32 = 4.0;

/// Maximum absolute OKLab `a`/`b` target coordinate for [`ColorRangeMask`].
pub const MAX_COLOR_RANGE_AB: f32 = 2.0;

/// Maximum angular hue tolerance in degrees for [`ColorRangeMask`].
pub const MAX_COLOR_RANGE_HUE_DEG: f32 = 180.0;

/// Maximum box-filter radius in pixels for [`GuidedEdgeRefine`] (halo is `2 * radius <= 256`).
pub const MAX_GUIDED_REFINE_RADIUS: u32 = 128;

/// Minimum regularization `eps` for [`GuidedEdgeRefine`].
pub const MIN_GUIDED_REFINE_EPS: f32 = 1.0e-8;

/// Maximum regularization `eps` for [`GuidedEdgeRefine`].
pub const MAX_GUIDED_REFINE_EPS: f32 = 100.0;

// Feather/smoothness values at or below this threshold act as a hard step so
// `1.0 / feather` never overflows or produces `0.0 * Inf = NaN`.
const HARD_FEATHER_EPS: f32 = 1.0e-12;
const CHUNK_ALIGN_PX: usize = 64;
const MIN_SPARSE_STRIP_ROWS: usize = 16;
const GUIDED_VERT_STRIPE: usize = 32;

// ============================================================================
// Small FMA-free & allocation helpers
// ============================================================================

#[inline(always)]
fn abs_f32(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & 0x7fff_ffff)
}

#[inline(always)]
fn min2(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn max2(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
fn inv_feather_or_zero(feather: f32) -> f32 {
    if feather > HARD_FEATHER_EPS {
        (1.0 / f64::from(feather)) as f32
    } else {
        0.0
    }
}

#[inline(always)]
fn eval_falloff_ramp(
    coord: f32,
    edge0: f32,
    inv_feather: f32,
    smoothstep: bool,
    invert: bool,
) -> f32 {
    let f = if inv_feather.is_finite() && inv_feather > 0.0 {
        let t = (coord - edge0) * inv_feather;
        if smoothstep {
            smoothstep01(t)
        } else {
            clamp01_pos(t)
        }
    } else if coord <= edge0 {
        0.0
    } else {
        1.0
    };
    if invert { f } else { 1.0 - f }
}

#[inline(always)]
fn ramp_out_smooth(dist: f32, tol: f32, inv_smooth: f32) -> f32 {
    if inv_smooth.is_finite() && inv_smooth > 0.0 {
        1.0 - smoothstep01((dist - tol) * inv_smooth)
    } else if dist <= tol {
        1.0
    } else {
        0.0
    }
}

#[inline(always)]
fn sanitized_luma_nonneg(px: [f32; 4]) -> f32 {
    let r = sanitize_finite(px[0]);
    let g = sanitize_finite(px[1]);
    let b = sanitize_finite(px[2]);
    max0_pos(clamp_finite((LUMA_R * r + LUMA_G * g) + LUMA_B * b))
}

#[inline(always)]
fn coverage_from_single(v: f32) -> TileMaskCoverage {
    if v <= 0.0 {
        TileMaskCoverage::Empty
    } else {
        TileMaskCoverage::Uniform(v)
    }
}

fn classify_ramp_interval(
    lo: f32,
    hi: f32,
    edge0: f32,
    inv_feather: f32,
    smoothstep: bool,
    invert: bool,
) -> TileMaskCoverage {
    if lo.is_nan() || hi.is_nan() || !edge0.is_finite() {
        return TileMaskCoverage::Partial;
    }
    if lo == hi {
        return coverage_from_single(eval_falloff_ramp(
            lo,
            edge0,
            inv_feather,
            smoothstep,
            invert,
        ));
    }
    if inv_feather.is_finite() && inv_feather > 0.0 {
        let k_min = clamp01_pos((lo - edge0) * inv_feather);
        let k_max = clamp01_pos((hi - edge0) * inv_feather);
        if k_max == 0.0 {
            return coverage_from_single(if invert { 0.0 } else { 1.0 });
        }
        if k_min == 1.0 {
            return coverage_from_single(if invert { 1.0 } else { 0.0 });
        }
    } else {
        if hi <= edge0 {
            return coverage_from_single(if invert { 0.0 } else { 1.0 });
        }
        if lo > edge0 {
            return coverage_from_single(if invert { 1.0 } else { 0.0 });
        }
    }
    TileMaskCoverage::Partial
}

pub(crate) fn checked_bytes(count: usize, elem_size: usize, label: &'static str) -> ImgResult<u64> {
    (count as u64)
        .checked_mul(elem_size as u64)
        .ok_or_else(|| ImgError::overflow(label, Some(count as u64), Some(elem_size as u64)))
}

pub(crate) fn try_alloc_filled<T: Copy>(
    len: usize,
    fill: T,
    budget: &ResourceBudget,
    requested_total: u64,
) -> ImgResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            requested_total,
        )
    })?;
    v.resize(len, fill);
    Ok(v)
}

pub(crate) fn try_alloc_cap<T>(
    cap: usize,
    budget: &ResourceBudget,
    requested_total: u64,
) -> ImgResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            requested_total,
        )
    })?;
    Ok(v)
}

fn check_mask_slice(width: u32, height: u32, len: usize, label: &str) -> ImgResult<usize> {
    let expected = checked_pixel_count(width, height)?;
    if len != expected {
        return Err(ImgError::malformed_bounds(
            format!("{label} f32 slice length does not match {width}x{height}"),
            None,
            expected as u64,
            len as u64,
        ));
    }
    Ok(expected)
}

pub(crate) fn remaining_budget(
    budget: &ResourceBudget,
    reserved: u64,
) -> ImgResult<ResourceBudget> {
    budget.check_alloc_bytes(reserved)?;
    let mut rem = budget.clone();
    rem.max_live_bytes = rem.max_live_bytes.saturating_sub(reserved);
    rem.max_total_bytes = rem.max_total_bytes.saturating_sub(reserved);
    Ok(rem)
}

/// Sanitize a single mask coverage sample into `[+0.0, 1.0]` (`NaN`, `±Inf`,
/// and `<= 0.0` including `-0.0` map to `+0.0`; finite `>= 1.0` clamp to `1.0`).
#[inline]
pub fn sanitize_mask_coverage(v: f32) -> f32 {
    sanitize_unit(v)
}

// ============================================================================
// Pointwise / analytical mask primitives
// ============================================================================

/// Transition curve used by [`LinearGradientMask`] and [`RadialGradientMask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskFalloff {
    /// Cubic Hermite smoothstep `3t^2 - 2t^3` (`C1` continuous).
    #[default]
    Smoothstep,
    /// Piecewise-linear ramp `t`.
    Linear,
}

/// Analytical linear gradient mask in pixel-space coordinates.
///
/// Evaluated at pixel centers `(x + 0.5, y + 0.5)` by projecting onto the
/// segment `start -> end` (`t = 0` at `start`, `t = 1` at `end`). With
/// `invert = false`, coverage transitions from `1.0` at `t <= 0.5 - feather/2`
/// to `0.0` at `t >= 0.5 + feather/2` (`feather = 1.0` spans the full segment;
/// `feather = 0.0` is a hard step at `t = 0.5`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LinearGradientMask {
    /// Segment start `[x, y]` in pixels (coverage `1.0` when `!invert`).
    pub start: [f32; 2],
    /// Segment end `[x, y]` in pixels (coverage `0.0` when `!invert`).
    pub end: [f32; 2],
    /// Fractional transition width centered at `t = 0.5`, in `[0.0, 1.0]`.
    pub feather: f32,
    /// Transition curve shape.
    pub falloff: MaskFalloff,
    /// When `true`, swaps coverage to `0.0` at `start` and `1.0` at `end`.
    pub invert: bool,
}

impl Default for LinearGradientMask {
    fn default() -> Self {
        Self {
            start: [0.0, 0.0],
            end: [1.0, 0.0],
            feather: 1.0,
            falloff: MaskFalloff::Smoothstep,
            invert: false,
        }
    }
}

impl LinearGradientMask {
    /// Validate finite coordinate bounds, non-degenerate segment length
    /// (`>= MIN_MASK_SPAN`), and `feather in [0.0, 1.0]`.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(
            self.start[0],
            -MAX_MASK_COORD,
            MAX_MASK_COORD,
            "linear_mask.start[0]",
        )?;
        check_scalar_range(
            self.start[1],
            -MAX_MASK_COORD,
            MAX_MASK_COORD,
            "linear_mask.start[1]",
        )?;
        check_scalar_range(
            self.end[0],
            -MAX_MASK_COORD,
            MAX_MASK_COORD,
            "linear_mask.end[0]",
        )?;
        check_scalar_range(
            self.end[1],
            -MAX_MASK_COORD,
            MAX_MASK_COORD,
            "linear_mask.end[1]",
        )?;
        check_scalar_range(self.feather, 0.0, 1.0, "linear_mask.feather")?;
        let dx = f64::from(self.end[0]) - f64::from(self.start[0]);
        let dy = f64::from(self.end[1]) - f64::from(self.start[1]);
        let len = (dx * dx + dy * dy).sqrt();
        if !len.is_finite() || len < f64::from(MIN_MASK_SPAN) {
            return Err(ImgError::malformed(
                format!("linear_mask segment length must be >= {MIN_MASK_SPAN}"),
                None,
            ));
        }
        Ok(())
    }

    /// Validate and precompute projection coefficients for fast evaluation.
    pub fn prepare(&self) -> ImgResult<PreparedLinearGradient> {
        self.validate()?;
        let dx = f64::from(self.end[0]) - f64::from(self.start[0]);
        let dy = f64::from(self.end[1]) - f64::from(self.start[1]);
        let len_sq = dx * dx + dy * dy;
        let feather = sanitize_unit(self.feather);
        Ok(PreparedLinearGradient {
            start_x: self.start[0],
            start_y: self.start[1],
            dir_x: (dx / len_sq) as f32,
            dir_y: (dy / len_sq) as f32,
            edge0: (0.5 - 0.5 * f64::from(feather)) as f32,
            inv_feather: inv_feather_or_zero(feather),
            smoothstep: self.falloff == MaskFalloff::Smoothstep,
            invert: self.invert,
        })
    }

    /// Evaluate into a freshly allocated `width × height` mask buffer and its
    /// exact `256×256` [`MaskTileSummary`], enforcing `budget`.
    pub fn eval_with_summary(
        &self,
        width: u32,
        height: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<f32>, MaskTileSummary)> {
        PreparedMask::Linear(self.prepare()?).eval_with_summary(width, height, None, budget)
    }

    /// Evaluate into a caller-provided `width × height` mask buffer.
    pub fn eval_into(&self, width: u32, height: u32, out: &mut [f32]) -> ImgResult<()> {
        PreparedMask::Linear(self.prepare()?).eval_into(width, height, None, out)
    }
}

/// Analytical rotated elliptical radial gradient mask in pixel-space coordinates.
///
/// Evaluated at pixel centers `(x + 0.5, y + 0.5)`. The offset from `center`
/// is rotated by `-rotation_rad` and divided by `radii = [rx, ry]` to yield
/// normalized elliptical radius `r`. With `invert = false`, coverage is `1.0`
/// for `r <= 1.0 - feather` and transitions to `0.0` at `r >= 1.0`
/// (`feather = 0.0` is a hard ellipse at `r = 1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RadialGradientMask {
    /// Ellipse center `[x, y]` in pixels.
    pub center: [f32; 2],
    /// Semi-axes `[rx, ry]` in pixels, each in `[MIN_MASK_SPAN, MAX_MASK_COORD]`.
    pub radii: [f32; 2],
    /// Counter-clockwise rotation angle of the ellipse `rx` axis in radians.
    pub rotation_rad: f32,
    /// Inner-to-outer transition fraction in `[0.0, 1.0]`.
    pub feather: f32,
    /// Transition curve shape.
    pub falloff: MaskFalloff,
    /// When `true`, swaps coverage to `0.0` inside and `1.0` outside.
    pub invert: bool,
}

impl Default for RadialGradientMask {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0],
            radii: [1.0, 1.0],
            rotation_rad: 0.0,
            feather: 1.0,
            falloff: MaskFalloff::Smoothstep,
            invert: false,
        }
    }
}

impl RadialGradientMask {
    /// Validate finite bounds on `center`, `radii`, `rotation_rad`, and `feather`.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(
            self.center[0],
            -MAX_MASK_COORD,
            MAX_MASK_COORD,
            "radial_mask.center[0]",
        )?;
        check_scalar_range(
            self.center[1],
            -MAX_MASK_COORD,
            MAX_MASK_COORD,
            "radial_mask.center[1]",
        )?;
        check_scalar_range(
            self.radii[0],
            MIN_MASK_SPAN,
            MAX_MASK_COORD,
            "radial_mask.radii[0]",
        )?;
        check_scalar_range(
            self.radii[1],
            MIN_MASK_SPAN,
            MAX_MASK_COORD,
            "radial_mask.radii[1]",
        )?;
        check_scalar_range(
            self.rotation_rad,
            -MAX_MASK_ROTATION_RAD,
            MAX_MASK_ROTATION_RAD,
            "radial_mask.rotation_rad",
        )?;
        check_scalar_range(self.feather, 0.0, 1.0, "radial_mask.feather")
    }

    /// Validate and precompute the `2×2` inverse rotation-and-scale matrix.
    ///
    /// Uses `f64::sin_cos` once on `rotation_rad`; subsequent per-pixel
    /// evaluation on the returned [`PreparedRadialGradient`] is strictly
    /// FMA-free and uses no `libm` calls.
    pub fn prepare(&self) -> ImgResult<PreparedRadialGradient> {
        self.validate()?;
        let (sin_a, cos_a) = f64::from(self.rotation_rad).sin_cos();
        let rx = f64::from(self.radii[0]);
        let ry = f64::from(self.radii[1]);
        let feather = sanitize_unit(self.feather);
        Ok(PreparedRadialGradient {
            center_x: self.center[0],
            center_y: self.center[1],
            m00: (cos_a / rx) as f32,
            m01: (sin_a / rx) as f32,
            m10: (-sin_a / ry) as f32,
            m11: (cos_a / ry) as f32,
            inner: (1.0 - f64::from(feather)) as f32,
            inv_feather: inv_feather_or_zero(feather),
            smoothstep: self.falloff == MaskFalloff::Smoothstep,
            invert: self.invert,
        })
    }

    /// Evaluate into a freshly allocated `width × height` mask buffer and its
    /// exact `256×256` [`MaskTileSummary`], enforcing `budget`.
    pub fn eval_with_summary(
        &self,
        width: u32,
        height: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<f32>, MaskTileSummary)> {
        PreparedMask::Radial(self.prepare()?).eval_with_summary(width, height, None, budget)
    }

    /// Evaluate into a caller-provided `width × height` mask buffer.
    pub fn eval_into(&self, width: u32, height: u32, out: &mut [f32]) -> ImgResult<()> {
        PreparedMask::Radial(self.prepare()?).eval_into(width, height, None, out)
    }
}

/// Rec.709 linear-sRGB luminosity range mask with symmetric cubic-Hermite
/// rolloff outside `[lo, hi]`.
///
/// Non-finite RGB channels sanitize to `0.0`, and negative luminance clamps to
/// `+0.0`. With `invert = false`, coverage is `1.0` inside `[lo, hi]`, smoothly
/// rolling off to `0.0` over `[lo - feather, lo]` and `[hi, hi + feather]`
/// (`feather = 0.0` yields a hard closed interval `[lo, hi]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LuminosityRangeMask {
    /// Lower bound of the full-coverage luminance interval.
    pub lo: f32,
    /// Upper bound of the full-coverage luminance interval (`hi >= lo`).
    pub hi: f32,
    /// Cubic-Hermite rolloff width outside `[lo, hi]`.
    pub feather: f32,
    /// When `true`, returns `1.0 - coverage`.
    pub invert: bool,
}

impl Default for LuminosityRangeMask {
    fn default() -> Self {
        Self {
            lo: 0.0,
            hi: 1.0,
            feather: 0.1,
            invert: false,
        }
    }
}

impl LuminosityRangeMask {
    /// Validate `0.0 <= lo <= hi <= MAX_MASK_RANGE_LUMA` and finite `feather`.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(self.lo, 0.0, MAX_MASK_RANGE_LUMA, "luminosity_mask.lo")?;
        check_scalar_range(self.hi, 0.0, MAX_MASK_RANGE_LUMA, "luminosity_mask.hi")?;
        if self.lo > self.hi {
            return Err(ImgError::malformed(
                "luminosity_mask.lo must be <= luminosity_mask.hi",
                None,
            ));
        }
        check_scalar_range(
            self.feather,
            0.0,
            MAX_MASK_RANGE_LUMA,
            "luminosity_mask.feather",
        )
    }

    /// Validate and precompute reciprocal feather width.
    pub fn prepare(&self) -> ImgResult<PreparedLuminosityRange> {
        self.validate()?;
        Ok(PreparedLuminosityRange {
            lo: max0_pos(self.lo),
            hi: max0_pos(self.hi),
            inv_feather: inv_feather_or_zero(self.feather),
            invert: self.invert,
        })
    }

    /// Evaluate over linear-sRGB `rgba` into a new mask buffer and exact
    /// `256×256` [`MaskTileSummary`], enforcing `budget`.
    pub fn eval_with_summary(
        &self,
        width: u32,
        height: u32,
        rgba: &[[f32; 4]],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<f32>, MaskTileSummary)> {
        PreparedMask::Luminosity(self.prepare()?).eval_with_summary(
            width,
            height,
            Some(rgba),
            budget,
        )
    }

    /// Evaluate over linear-sRGB `rgba` into `out`.
    pub fn eval_into(
        &self,
        width: u32,
        height: u32,
        rgba: &[[f32; 4]],
        out: &mut [f32],
    ) -> ImgResult<()> {
        PreparedMask::Luminosity(self.prepare()?).eval_into(width, height, Some(rgba), out)
    }
}

/// Perceptual OKLab color-range mask combining Euclidean OKLab distance,
/// chroma difference, and optional wrapped hue-angle tolerance with
/// cubic-Hermite rolloff.
///
/// Input linear-sRGB pixels are sanitized (`NaN`/`±Inf`/`< 0` -> `+0.0`) and
/// converted to OKLab via the same FMA-free Ottosson 2020 transform as
/// [`crate::grade`]. Each criterion evaluates `1.0` within its tolerance and
/// rolls off via smoothstep over `smoothness` (in OKLab units for distance and
/// chroma, and `smoothness * 180.0` degrees for hue). Hue gating activates only
/// when `hue_tolerance_deg < 180.0` and the target is chromatic
/// (`C_target > 1e-6`); in that case achromatic pixels (`C <= 1e-6`) receive
/// hue weight `0.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorRangeMask {
    /// Target color `[L, a, b]` in OKLab (`L in [0, 4]`, `a, b in [-2, 2]`).
    pub target_oklab: [f32; 3],
    /// Euclidean OKLab distance tolerance (`sqrt(dL^2 + da^2 + db^2)`).
    pub distance_tolerance: f32,
    /// Absolute OKLab chroma difference tolerance (`|C - C_target|`).
    pub chroma_tolerance: f32,
    /// Shortest wrapped angular hue tolerance in degrees (`[0, 180]`; `180` disables hue gating).
    pub hue_tolerance_deg: f32,
    /// Cubic-Hermite rolloff width in `[0.0, 1.0]` (`0.0` = hard cutoff).
    pub smoothness: f32,
    /// When `true`, returns `1.0 - coverage`.
    pub invert: bool,
}

impl Default for ColorRangeMask {
    fn default() -> Self {
        Self {
            target_oklab: [0.5, 0.0, 0.0],
            distance_tolerance: 0.15,
            chroma_tolerance: 0.15,
            hue_tolerance_deg: MAX_COLOR_RANGE_HUE_DEG,
            smoothness: 0.1,
            invert: false,
        }
    }
}

impl ColorRangeMask {
    /// Construct a [`ColorRangeMask`] with default tolerances centered on a
    /// linear-sRGB `[r, g, b]` sample (sanitized and clamped into the valid
    /// OKLab target bounds).
    pub fn from_linear_srgb(rgb: [f32; 3]) -> Self {
        let [l, a, b] = linear_srgb_to_oklab_fast(sanitize_rgb(rgb));
        Self {
            target_oklab: [
                l.clamp(0.0, MAX_COLOR_RANGE_TOLERANCE),
                a.clamp(-MAX_COLOR_RANGE_AB, MAX_COLOR_RANGE_AB),
                b.clamp(-MAX_COLOR_RANGE_AB, MAX_COLOR_RANGE_AB),
            ],
            ..Self::default()
        }
    }

    /// Validate finite bounds on target OKLab, tolerances, and smoothness.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(
            self.target_oklab[0],
            0.0,
            MAX_COLOR_RANGE_TOLERANCE,
            "color_mask.target_oklab[0]",
        )?;
        check_scalar_range(
            self.target_oklab[1],
            -MAX_COLOR_RANGE_AB,
            MAX_COLOR_RANGE_AB,
            "color_mask.target_oklab[1]",
        )?;
        check_scalar_range(
            self.target_oklab[2],
            -MAX_COLOR_RANGE_AB,
            MAX_COLOR_RANGE_AB,
            "color_mask.target_oklab[2]",
        )?;
        check_scalar_range(
            self.distance_tolerance,
            0.0,
            MAX_COLOR_RANGE_TOLERANCE,
            "color_mask.distance_tolerance",
        )?;
        check_scalar_range(
            self.chroma_tolerance,
            0.0,
            MAX_COLOR_RANGE_TOLERANCE,
            "color_mask.chroma_tolerance",
        )?;
        check_scalar_range(
            self.hue_tolerance_deg,
            0.0,
            MAX_COLOR_RANGE_HUE_DEG,
            "color_mask.hue_tolerance_deg",
        )?;
        check_scalar_range(self.smoothness, 0.0, 1.0, "color_mask.smoothness")
    }

    /// Validate and precompute target chroma, octant hue, and reciprocal widths.
    pub fn prepare(&self) -> ImgResult<PreparedColorRange> {
        self.validate()?;
        let tl = max0_pos(self.target_oklab[0]);
        let ta = self.target_oklab[1];
        let tb = self.target_oklab[2];
        let target_chroma = (ta * ta + tb * tb).sqrt();
        let target_oct = atan2_octants(tb, ta);
        let use_hue = target_chroma > HUE_NEUTRAL_CHROMA_EPS
            && self.hue_tolerance_deg < MAX_COLOR_RANGE_HUE_DEG;
        let smooth = sanitize_unit(self.smoothness);
        let inv_smooth = inv_feather_or_zero(smooth);
        let inv_hue_smooth_oct = if smooth > HARD_FEATHER_EPS {
            (1.0 / (f64::from(smooth) * 4.0)) as f32
        } else {
            0.0
        };
        Ok(PreparedColorRange {
            target_l: tl,
            target_a: ta,
            target_b: tb,
            target_chroma,
            target_oct,
            dist_tol: max0_pos(self.distance_tolerance),
            chroma_tol: max0_pos(self.chroma_tolerance),
            hue_tol_oct: (f64::from(max0_pos(self.hue_tolerance_deg)) / 45.0) as f32,
            inv_smooth,
            inv_hue_smooth_oct,
            use_hue,
            invert: self.invert,
        })
    }

    /// Evaluate over linear-sRGB `rgba` into a new mask buffer and exact
    /// `256×256` [`MaskTileSummary`], enforcing `budget`.
    pub fn eval_with_summary(
        &self,
        width: u32,
        height: u32,
        rgba: &[[f32; 4]],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<f32>, MaskTileSummary)> {
        PreparedMask::ColorRange(self.prepare()?).eval_with_summary(
            width,
            height,
            Some(rgba),
            budget,
        )
    }

    /// Evaluate over linear-sRGB `rgba` into `out`.
    pub fn eval_into(
        &self,
        width: u32,
        height: u32,
        rgba: &[[f32; 4]],
        out: &mut [f32],
    ) -> ImgResult<()> {
        PreparedMask::ColorRange(self.prepare()?).eval_into(width, height, Some(rgba), out)
    }
}

/// Serializable union of the four pointwise/analytical mask primitives.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MaskSpec {
    /// Linear gradient mask.
    Linear(LinearGradientMask),
    /// Rotated elliptical radial gradient mask.
    Radial(RadialGradientMask),
    /// Rec.709 luminosity range mask.
    Luminosity(LuminosityRangeMask),
    /// OKLab color range mask.
    ColorRange(ColorRangeMask),
}

impl MaskSpec {
    /// Validate the underlying mask parameters.
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Linear(m) => m.validate(),
            Self::Radial(m) => m.validate(),
            Self::Luminosity(m) => m.validate(),
            Self::ColorRange(m) => m.validate(),
        }
    }

    /// Validate and compile into a [`PreparedMask`].
    pub fn prepare(&self) -> ImgResult<PreparedMask> {
        match self {
            Self::Linear(m) => Ok(PreparedMask::Linear(m.prepare()?)),
            Self::Radial(m) => Ok(PreparedMask::Radial(m.prepare()?)),
            Self::Luminosity(m) => Ok(PreparedMask::Luminosity(m.prepare()?)),
            Self::ColorRange(m) => Ok(PreparedMask::ColorRange(m.prepare()?)),
        }
    }
}

/// Precomputed [`LinearGradientMask`] coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedLinearGradient {
    /// Start X coordinate in pixels.
    pub start_x: f32,
    /// Start Y coordinate in pixels.
    pub start_y: f32,
    /// `dx / (dx^2 + dy^2)`.
    pub dir_x: f32,
    /// `dy / (dx^2 + dy^2)`.
    pub dir_y: f32,
    /// Lower transition edge `0.5 - 0.5 * feather`.
    pub edge0: f32,
    /// `1.0 / feather`, or `0.0` for a hard step at `edge0`.
    pub inv_feather: f32,
    /// `true` for cubic-Hermite smoothstep, `false` for linear ramp.
    pub smoothstep: bool,
    /// Whether to invert output coverage.
    pub invert: bool,
}

impl PreparedLinearGradient {
    /// Evaluate coverage at continuous pixel-space point `(px, py)`.
    #[inline]
    pub fn eval_at(&self, px: f32, py: f32) -> f32 {
        let t = (px - self.start_x) * self.dir_x + (py - self.start_y) * self.dir_y;
        eval_falloff_ramp(
            t,
            self.edge0,
            self.inv_feather,
            self.smoothstep,
            self.invert,
        )
    }

    /// Evaluate coverage at integer pixel `(x, y)` (center `(x + 0.5, y + 0.5)`).
    #[inline]
    pub fn eval_pixel(&self, x: u32, y: u32) -> f32 {
        self.eval_at((x as f32) + 0.5, (y as f32) + 0.5)
    }

    /// Evaluate a horizontal row starting at `(x0, y)` into `out`.
    pub fn eval_row(&self, x0: u32, y: u32, out: &mut [f32]) {
        let y_term = (((y as f32) + 0.5) - self.start_y) * self.dir_y;
        for (i, slot) in out.iter_mut().enumerate() {
            let px = (x0.wrapping_add(i as u32) as f32) + 0.5;
            let t = (px - self.start_x) * self.dir_x + y_term;
            *slot = eval_falloff_ramp(
                t,
                self.edge0,
                self.inv_feather,
                self.smoothstep,
                self.invert,
            );
        }
    }

    /// Sound `O(1)` tile classification using IEEE-754 monotonic corner bounds.
    /// Never misclassifies a non-empty tile as [`TileMaskCoverage::Empty`].
    pub fn classify_tile_conservative(&self, x0: u32, y0: u32, w: u32, h: u32) -> TileMaskCoverage {
        if w == 0 || h == 0 {
            return TileMaskCoverage::Empty;
        }
        let (Some(x1), Some(y1)) = (x0.checked_add(w - 1), y0.checked_add(h - 1)) else {
            return TileMaskCoverage::Partial;
        };
        let tx0 = (((x0 as f32) + 0.5) - self.start_x) * self.dir_x;
        let tx1 = (((x1 as f32) + 0.5) - self.start_x) * self.dir_x;
        let ty0 = (((y0 as f32) + 0.5) - self.start_y) * self.dir_y;
        let ty1 = (((y1 as f32) + 0.5) - self.start_y) * self.dir_y;
        let t_min = min2(tx0, tx1) + min2(ty0, ty1);
        let t_max = max2(tx0, tx1) + max2(ty0, ty1);
        if !t_min.is_finite() || !t_max.is_finite() {
            return TileMaskCoverage::Partial;
        }
        classify_ramp_interval(
            t_min,
            t_max,
            self.edge0,
            self.inv_feather,
            self.smoothstep,
            self.invert,
        )
    }
}

/// Precomputed [`RadialGradientMask`] coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedRadialGradient {
    /// Center X coordinate in pixels.
    pub center_x: f32,
    /// Center Y coordinate in pixels.
    pub center_y: f32,
    /// `cos(rotation_rad) / rx`.
    pub m00: f32,
    /// `sin(rotation_rad) / rx`.
    pub m01: f32,
    /// `-sin(rotation_rad) / ry`.
    pub m10: f32,
    /// `cos(rotation_rad) / ry`.
    pub m11: f32,
    /// Inner normalized radius `1.0 - feather`.
    pub inner: f32,
    /// `1.0 / feather`, or `0.0` for a hard step at `inner`.
    pub inv_feather: f32,
    /// `true` for cubic-Hermite smoothstep, `false` for linear ramp.
    pub smoothstep: bool,
    /// Whether to invert output coverage.
    pub invert: bool,
}

impl PreparedRadialGradient {
    /// Evaluate coverage at continuous pixel-space point `(px, py)`.
    #[inline]
    pub fn eval_at(&self, px: f32, py: f32) -> f32 {
        let dx = px - self.center_x;
        let dy = py - self.center_y;
        let u = dx * self.m00 + dy * self.m01;
        let v = dx * self.m10 + dy * self.m11;
        let r = (u * u + v * v).sqrt();
        eval_falloff_ramp(
            r,
            self.inner,
            self.inv_feather,
            self.smoothstep,
            self.invert,
        )
    }

    /// Evaluate coverage at integer pixel `(x, y)` (center `(x + 0.5, y + 0.5)`).
    #[inline]
    pub fn eval_pixel(&self, x: u32, y: u32) -> f32 {
        self.eval_at((x as f32) + 0.5, (y as f32) + 0.5)
    }

    /// Evaluate a horizontal row starting at `(x0, y)` into `out`.
    pub fn eval_row(&self, x0: u32, y: u32, out: &mut [f32]) {
        let dy = ((y as f32) + 0.5) - self.center_y;
        let uy = dy * self.m01;
        let vy = dy * self.m11;
        for (i, slot) in out.iter_mut().enumerate() {
            let dx = ((x0.wrapping_add(i as u32) as f32) + 0.5) - self.center_x;
            let u = dx * self.m00 + uy;
            let v = dx * self.m10 + vy;
            let r = (u * u + v * v).sqrt();
            *slot = eval_falloff_ramp(
                r,
                self.inner,
                self.inv_feather,
                self.smoothstep,
                self.invert,
            );
        }
    }

    /// Sound `O(1)` tile classification using IEEE-754 interval bounds on the
    /// rotated ellipse coordinates. Never misclassifies a non-empty tile as
    /// [`TileMaskCoverage::Empty`]; rotated corner-grazing tiles may be
    /// conservatively reported as [`TileMaskCoverage::Partial`].
    pub fn classify_tile_conservative(&self, x0: u32, y0: u32, w: u32, h: u32) -> TileMaskCoverage {
        if w == 0 || h == 0 {
            return TileMaskCoverage::Empty;
        }
        let (Some(x1), Some(y1)) = (x0.checked_add(w - 1), y0.checked_add(h - 1)) else {
            return TileMaskCoverage::Partial;
        };
        let dx0 = ((x0 as f32) + 0.5) - self.center_x;
        let dx1 = ((x1 as f32) + 0.5) - self.center_x;
        let dy0 = ((y0 as f32) + 0.5) - self.center_y;
        let dy1 = ((y1 as f32) + 0.5) - self.center_y;
        let u_lo = min2(dx0 * self.m00, dx1 * self.m00) + min2(dy0 * self.m01, dy1 * self.m01);
        let u_hi = max2(dx0 * self.m00, dx1 * self.m00) + max2(dy0 * self.m01, dy1 * self.m01);
        let v_lo = min2(dx0 * self.m10, dx1 * self.m10) + min2(dy0 * self.m11, dy1 * self.m11);
        let v_hi = max2(dx0 * self.m10, dx1 * self.m10) + max2(dy0 * self.m11, dy1 * self.m11);
        if !u_lo.is_finite() || !u_hi.is_finite() || !v_lo.is_finite() || !v_hi.is_finite() {
            return TileMaskCoverage::Partial;
        }
        let u_min = if u_lo > 0.0 {
            u_lo
        } else if u_hi < 0.0 {
            -u_hi
        } else {
            0.0
        };
        let v_min = if v_lo > 0.0 {
            v_lo
        } else if v_hi < 0.0 {
            -v_hi
        } else {
            0.0
        };
        let u_max = max2(abs_f32(u_lo), abs_f32(u_hi));
        let v_max = max2(abs_f32(v_lo), abs_f32(v_hi));
        let r_min = (u_min * u_min + v_min * v_min).sqrt();
        let r_max = (u_max * u_max + v_max * v_max).sqrt();
        classify_ramp_interval(
            r_min,
            r_max,
            self.inner,
            self.inv_feather,
            self.smoothstep,
            self.invert,
        )
    }
}

/// Precomputed [`LuminosityRangeMask`] coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedLuminosityRange {
    /// Lower luminance bound (`>= 0.0`).
    pub lo: f32,
    /// Upper luminance bound (`>= lo`).
    pub hi: f32,
    /// `1.0 / feather`, or `0.0` for a hard closed interval `[lo, hi]`.
    pub inv_feather: f32,
    /// Whether to invert output coverage.
    pub invert: bool,
}

impl PreparedLuminosityRange {
    /// Evaluate coverage for a single linear-sRGB pixel (alpha ignored).
    #[inline]
    pub fn eval_rgba(&self, px: [f32; 4]) -> f32 {
        let y = sanitized_luma_nonneg(px);
        let v = if self.inv_feather.is_finite() && self.inv_feather > 0.0 {
            let w_lo = 1.0 - smoothstep01((self.lo - y) * self.inv_feather);
            let w_hi = 1.0 - smoothstep01((y - self.hi) * self.inv_feather);
            w_lo * w_hi
        } else if y >= self.lo && y <= self.hi {
            1.0
        } else {
            0.0
        };
        if self.invert { 1.0 - v } else { v }
    }

    /// Evaluate over `rgba` into `out` (up to `min(rgba.len(), out.len())`).
    pub fn eval_row(&self, rgba: &[[f32; 4]], out: &mut [f32]) {
        for (slot, &px) in out.iter_mut().zip(rgba.iter()) {
            *slot = self.eval_rgba(px);
        }
    }
}

/// Precomputed [`ColorRangeMask`] coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedColorRange {
    /// Target OKLab `L`.
    pub target_l: f32,
    /// Target OKLab `a`.
    pub target_a: f32,
    /// Target OKLab `b`.
    pub target_b: f32,
    /// Target OKLab chroma `sqrt(a^2 + b^2)`.
    pub target_chroma: f32,
    /// Target hue angle in octants `[0, 8)` (`1 octant = 45°`).
    pub target_oct: f32,
    /// Euclidean OKLab distance tolerance.
    pub dist_tol: f32,
    /// Absolute OKLab chroma tolerance.
    pub chroma_tol: f32,
    /// Hue tolerance in octants (`hue_tolerance_deg / 45.0`).
    pub hue_tol_oct: f32,
    /// `1.0 / smoothness`, or `0.0` for hard cutoff.
    pub inv_smooth: f32,
    /// `1.0 / (4.0 * smoothness)`, or `0.0` for hard cutoff.
    pub inv_hue_smooth_oct: f32,
    /// Whether angular hue gating is active.
    pub use_hue: bool,
    /// Whether to invert output coverage.
    pub invert: bool,
}

impl PreparedColorRange {
    /// Evaluate coverage for a single linear-sRGB pixel (alpha ignored).
    #[inline]
    pub fn eval_rgba(&self, px: [f32; 4]) -> f32 {
        let [ok_l, ok_a, ok_b] = linear_srgb_to_oklab_fast(sanitize_rgb([px[0], px[1], px[2]]));
        let dl = ok_l - self.target_l;
        let da = ok_a - self.target_a;
        let db = ok_b - self.target_b;
        let dist = ((dl * dl + da * da) + db * db).sqrt();
        let chroma = (ok_a * ok_a + ok_b * ok_b).sqrt();
        let dc = abs_f32(chroma - self.target_chroma);
        let w_dist = ramp_out_smooth(dist, self.dist_tol, self.inv_smooth);
        let w_chroma = ramp_out_smooth(dc, self.chroma_tol, self.inv_smooth);
        let w_hue = if self.use_hue {
            if chroma > HUE_NEUTRAL_CHROMA_EPS {
                let oct = atan2_octants(ok_b, ok_a);
                let raw = abs_f32(oct - self.target_oct);
                let dh = if raw > 4.0 { 8.0 - raw } else { raw };
                ramp_out_smooth(dh, self.hue_tol_oct, self.inv_hue_smooth_oct)
            } else {
                0.0
            }
        } else {
            1.0
        };
        let v = (w_dist * w_chroma) * w_hue;
        if self.invert { 1.0 - v } else { v }
    }

    /// Evaluate over `rgba` into `out` (up to `min(rgba.len(), out.len())`).
    pub fn eval_row(&self, rgba: &[[f32; 4]], out: &mut [f32]) {
        for (slot, &px) in out.iter_mut().zip(rgba.iter()) {
            *slot = self.eval_rgba(px);
        }
    }
}

/// Validated, precomputed pointwise mask ready for scalar or SIMD evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PreparedMask {
    /// Precomputed linear gradient.
    Linear(PreparedLinearGradient),
    /// Precomputed rotated elliptical radial gradient.
    Radial(PreparedRadialGradient),
    /// Precomputed Rec.709 luminosity range.
    Luminosity(PreparedLuminosityRange),
    /// Precomputed OKLab color range.
    ColorRange(PreparedColorRange),
}

impl PreparedMask {
    /// Returns `true` when evaluation requires an input linear-sRGB image
    /// (`Luminosity` and `ColorRange`).
    #[inline]
    pub const fn requires_image(&self) -> bool {
        matches!(self, Self::Luminosity(_) | Self::ColorRange(_))
    }

    /// Sound `O(1)` tile classification for analytical masks; returns
    /// [`TileMaskCoverage::Partial`] for image-dependent masks.
    #[inline]
    pub fn classify_tile_conservative(&self, x0: u32, y0: u32, w: u32, h: u32) -> TileMaskCoverage {
        match self {
            Self::Linear(m) => m.classify_tile_conservative(x0, y0, w, h),
            Self::Radial(m) => m.classify_tile_conservative(x0, y0, w, h),
            Self::Luminosity(_) | Self::ColorRange(_) => {
                if w == 0 || h == 0 {
                    TileMaskCoverage::Empty
                } else {
                    TileMaskCoverage::Partial
                }
            }
        }
    }

    /// Evaluate a single horizontal row segment starting at `(x0, y)` into `out`.
    ///
    /// Matching [`Self::eval_into`], any provided `Some(rgba_row)` must have
    /// length equal to `out.len()`, including for analytical masks.
    pub fn eval_row(
        &self,
        x0: u32,
        y: u32,
        rgba_row: Option<&[[f32; 4]]>,
        out: &mut [f32],
    ) -> ImgResult<()> {
        match self {
            Self::Linear(m) => {
                if rgba_row.is_some() {
                    let _ = require_rgba_row(rgba_row, out.len())?;
                }
                m.eval_row(x0, y, out);
            }
            Self::Radial(m) => {
                if rgba_row.is_some() {
                    let _ = require_rgba_row(rgba_row, out.len())?;
                }
                m.eval_row(x0, y, out);
            }
            Self::Luminosity(m) => {
                let src = require_rgba_row(rgba_row, out.len())?;
                m.eval_row(src, out);
            }
            Self::ColorRange(m) => {
                let src = require_rgba_row(rgba_row, out.len())?;
                m.eval_row(src, out);
            }
        }
        Ok(())
    }

    /// Evaluate into a caller-provided `width × height` mask buffer.
    pub fn eval_into(
        &self,
        width: u32,
        height: u32,
        rgba: Option<&[[f32; 4]]>,
        out: &mut [f32],
    ) -> ImgResult<()> {
        let _ = check_mask_slice(width, height, out.len(), "mask out")?;
        let src = self.validate_rgba(width, height, rgba)?;
        let w = width as usize;
        for (y, row_out) in out.chunks_mut(w).enumerate() {
            let y_u32 = y as u32;
            match (self, src) {
                (Self::Linear(m), _) => m.eval_row(0, y_u32, row_out),
                (Self::Radial(m), _) => m.eval_row(0, y_u32, row_out),
                (Self::Luminosity(m), Some(s)) => m.eval_row(&s[y * w..(y + 1) * w], row_out),
                (Self::ColorRange(m), Some(s)) => m.eval_row(&s[y * w..(y + 1) * w], row_out),
                _ => {}
            }
        }
        Ok(())
    }

    /// Evaluate into a freshly allocated `width × height` buffer plus its
    /// exact `256×256` [`MaskTileSummary`], enforcing `budget`.
    pub fn eval_with_summary(
        &self,
        width: u32,
        height: u32,
        rgba: Option<&[[f32; 4]]>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<f32>, MaskTileSummary)> {
        self.eval_with_summary_parallel(width, height, rgba, budget, Some(1))
    }

    /// Evaluate in parallel across up to `max_workers` (capped at
    /// [`MAX_GRADE_WORKERS`]) into a new `width × height` buffer plus its exact
    /// `256×256` [`MaskTileSummary`], skipping provably empty analytical tiles
    /// in `O(1)`.
    pub fn eval_with_summary_parallel(
        &self,
        width: u32,
        height: u32,
        rgba: Option<&[[f32; 4]]>,
        budget: &ResourceBudget,
        max_workers: Option<usize>,
    ) -> ImgResult<(Vec<f32>, MaskTileSummary)> {
        self.eval_with_summary_using(
            width,
            height,
            rgba,
            budget,
            max_workers,
            |x0, y, s, o| match (self, s) {
                (Self::Linear(m), _) => m.eval_row(x0, y, o),
                (Self::Radial(m), _) => m.eval_row(x0, y, o),
                (Self::Luminosity(m), Some(r)) => m.eval_row(r, o),
                (Self::ColorRange(m), Some(r)) => m.eval_row(r, o),
                _ => {}
            },
        )
    }

    /// Evaluate into a new `width × height` buffer plus its exact `256×256`
    /// [`MaskTileSummary`] using a caller-supplied row kernel (e.g. SIMD
    /// dispatch from `libimg-hal`), skipping provably empty analytical tiles.
    pub fn eval_with_summary_using<F>(
        &self,
        width: u32,
        height: u32,
        rgba: Option<&[[f32; 4]]>,
        budget: &ResourceBudget,
        max_workers: Option<usize>,
        eval_row: F,
    ) -> ImgResult<(Vec<f32>, MaskTileSummary)>
    where
        F: Fn(u32, u32, Option<&[[f32; 4]]>, &mut [f32]) + Sync,
    {
        let _ = resolve_grade_workers(max_workers)?;
        let _ = budget.check_dimensions(width, height)?;
        let n = checked_pixel_count(width, height)?;
        let src = self.validate_rgba(width, height, rgba)?;
        let (cols, rows, tile_count) = checked_tile_grid(width, height, budget)?;

        let out_bytes = checked_bytes(n, core::mem::size_of::<f32>(), "mask_eval_out_bytes")?;
        let tiles_bytes = checked_bytes(
            tile_count,
            core::mem::size_of::<TileMaskCoverage>(),
            "mask_eval_tiles_bytes",
        )?;
        let total_bytes = out_bytes
            .checked_add(tiles_bytes)
            .ok_or_else(|| ImgError::overflow("mask_eval_total_bytes", Some(out_bytes), None))?;
        budget.check_alloc_bytes(total_bytes)?;

        let mut out = try_alloc_filled(n, 0.0f32, budget, total_bytes)?;
        let mut plan_tiles = try_alloc_cap(tile_count, budget, total_bytes)?;
        let ts = MASK_SUMMARY_TILE_SIZE;
        for ty in 0..rows {
            let y0 = ty * ts;
            let th = (height - y0).min(ts);
            for tx in 0..cols {
                let x0 = tx * ts;
                let tw = (width - x0).min(ts);
                plan_tiles.push(self.classify_tile_conservative(x0, y0, tw, th));
            }
        }
        let plan = MaskTileSummary::from_tiles_unchecked(width, height, cols, rows, plan_tiles);
        if plan.active_tiles() == 0 {
            return Ok((out, plan));
        }

        let rem = remaining_budget(budget, total_bytes)?;
        let result_bytes = checked_bytes(
            tile_count,
            core::mem::size_of::<Mutex<TileMaskCoverage>>(),
            "mask_eval_result_bytes",
        )?;
        let w = width as usize;

        // Fast inline path when budget cannot hold per-tile result slots or
        // when single-threaded execution is requested.
        let use_parallel = max_workers != Some(1)
            && plan.active_tiles() > 1
            && rem.check_alloc_bytes(result_bytes).is_ok();
        if !use_parallel {
            let mut exact = plan.tiles;
            for ty in 0..rows {
                let y0 = ty * ts;
                let th = (height - y0).min(ts) as usize;
                for tx in 0..cols {
                    let idx = (ty as usize) * (cols as usize) + (tx as usize);
                    let x0 = tx * ts;
                    let tw = (width - x0).min(ts) as usize;
                    match exact[idx] {
                        TileMaskCoverage::Empty => {}
                        TileMaskCoverage::Uniform(u) => {
                            for ly in 0..th {
                                let off = (y0 as usize + ly) * w + x0 as usize;
                                out[off..off + tw].fill(u);
                            }
                        }
                        TileMaskCoverage::Partial => {
                            let mut acc = CoverageAcc::new();
                            for ly in 0..th {
                                let gy = y0 + ly as u32;
                                let off = (gy as usize) * w + x0 as usize;
                                let row_out = &mut out[off..off + tw];
                                let row_src = src.map(|s| &s[off..off + tw]);
                                eval_row(x0, gy, row_src, row_out);
                                acc.observe_slice(row_out);
                            }
                            exact[idx] = acc.finish();
                        }
                    }
                }
            }
            return Ok((
                out,
                MaskTileSummary::from_tiles_unchecked(width, height, cols, rows, exact),
            ));
        }

        let mut results: Vec<Mutex<TileMaskCoverage>> =
            try_alloc_cap(tile_count, &rem, result_bytes)?;
        for &c in &plan.tiles {
            results.push(Mutex::new(c));
        }
        let exec_budget = remaining_budget(&rem, result_bytes)?;
        let cfg = SparseHaloConfig {
            halo: 0,
            max_workers,
            scratch_bytes_per_worker: 0,
        };
        let results_ref = &results;
        let eval_ref = &eval_row;
        try_for_each_sparse_halo_tile_parallel(
            &plan,
            &mut out,
            cfg,
            &exec_budget,
            |job, mut t| {
                let rect = job.rect.tile;
                let th = rect.height as usize;
                let tw = rect.width as usize;
                match job.coverage {
                    TileMaskCoverage::Empty => {}
                    TileMaskCoverage::Uniform(u) => {
                        for ly in 0..th {
                            t.row_mut(ly).fill(u);
                        }
                    }
                    TileMaskCoverage::Partial => {
                        let mut acc = CoverageAcc::new();
                        for ly in 0..th {
                            let gy = rect.y + ly as u32;
                            let off = (gy as usize) * w + rect.x as usize;
                            let row_out = t.row_mut(ly);
                            let row_src = src.map(|s| &s[off..off + tw]);
                            eval_ref(rect.x, gy, row_src, row_out);
                            acc.observe_slice(row_out);
                        }
                        let idx = (rect.ty as usize) * (cols as usize) + (rect.tx as usize);
                        if let Ok(mut guard) = results_ref[idx].lock() {
                            *guard = acc.finish();
                        }
                    }
                }
                Ok(())
            },
        )?;

        let mut exact = plan.tiles;
        for (dst_c, slot) in exact.iter_mut().zip(results) {
            if let Ok(c) = slot.into_inner() {
                *dst_c = c;
            }
        }
        Ok((
            out,
            MaskTileSummary::from_tiles_unchecked(width, height, cols, rows, exact),
        ))
    }

    fn validate_rgba<'a>(
        &self,
        width: u32,
        height: u32,
        rgba: Option<&'a [[f32; 4]]>,
    ) -> ImgResult<Option<&'a [[f32; 4]]>> {
        if self.requires_image() {
            let Some(src) = rgba else {
                return Err(ImgError::malformed(
                    "image-dependent mask (Luminosity/ColorRange) requires an RGBA input slice",
                    None,
                ));
            };
            let _ = check_rgba_slice(width, height, src.len(), "mask input")?;
            Ok(Some(src))
        } else {
            if let Some(src) = rgba {
                let _ = check_rgba_slice(width, height, src.len(), "mask input")?;
            }
            Ok(None)
        }
    }
}

fn require_rgba_row(rgba: Option<&[[f32; 4]]>, expected: usize) -> ImgResult<&[[f32; 4]]> {
    let Some(src) = rgba else {
        return Err(ImgError::malformed(
            "image-dependent mask (Luminosity/ColorRange) requires an RGBA input slice",
            None,
        ));
    };
    if src.len() != expected {
        return Err(ImgError::malformed_bounds(
            "mask input RGBA row length does not match output row length",
            None,
            expected as u64,
            src.len() as u64,
        ));
    }
    Ok(src)
}

// ============================================================================
// Exact 256×256 tile coverage summary
// ============================================================================

/// Exact coverage classification of a single `256×256` mask tile after
/// sanitizing each sample into `[+0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileMaskCoverage {
    /// Every sample in the tile sanitizes to `+0.0` (`mask_max == 0.0`).
    Empty,
    /// Every sample in the tile sanitizes to the exact same strictly positive
    /// value in `(0.0, 1.0]`.
    Uniform(f32),
    /// The tile contains at least two distinct sanitized coverage values.
    Partial,
}

impl TileMaskCoverage {
    /// Combine two tile coverages into the coverage of their union.
    #[inline]
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, Self::Empty) => Self::Empty,
            (Self::Uniform(a), Self::Uniform(b)) if a.to_bits() == b.to_bits() => Self::Uniform(a),
            _ => Self::Partial,
        }
    }

    /// Returns `true` for [`Self::Uniform`] and [`Self::Partial`].
    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::Empty)
    }

    /// Validate that a [`Self::Uniform`] payload is finite in `(0.0, 1.0]`.
    #[inline]
    pub fn validate(self) -> ImgResult<()> {
        if let Self::Uniform(v) = self
            && (!v.is_finite() || v <= 0.0 || v > 1.0)
        {
            return Err(ImgError::malformed(
                "TileMaskCoverage::Uniform value must be finite in (0.0, 1.0]",
                None,
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct CoverageAcc {
    state: Option<TileMaskCoverage>,
}

impl CoverageAcc {
    #[inline]
    const fn new() -> Self {
        Self { state: None }
    }

    #[inline]
    fn observe_slice(&mut self, slice: &[f32]) {
        if matches!(self.state, Some(TileMaskCoverage::Partial)) || slice.is_empty() {
            return;
        }
        let first = match self.state {
            None => sanitize_unit(slice[0]),
            Some(TileMaskCoverage::Empty) => 0.0,
            Some(TileMaskCoverage::Uniform(v)) => v,
            Some(TileMaskCoverage::Partial) => return,
        };
        let first_bits = first.to_bits();
        for &raw in slice {
            if sanitize_unit(raw).to_bits() != first_bits {
                self.state = Some(TileMaskCoverage::Partial);
                return;
            }
        }
        self.state = Some(coverage_from_single(first));
    }

    #[inline]
    fn finish(self) -> TileMaskCoverage {
        self.state.unwrap_or(TileMaskCoverage::Empty)
    }
}

/// Pixel bounds of a single `256×256` (or edge-clipped) tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaskTileRect {
    /// Tile column index (`0..cols`).
    pub tx: u32,
    /// Tile row index (`0..rows`).
    pub ty: u32,
    /// Left pixel coordinate in the image.
    pub x: u32,
    /// Top pixel coordinate in the image.
    pub y: u32,
    /// Tile width in pixels (`1..=MASK_SUMMARY_TILE_SIZE`).
    pub width: u32,
    /// Tile height in pixels (`1..=MASK_SUMMARY_TILE_SIZE`).
    pub height: u32,
}

/// Pixel bounds of a tile together with its image-clamped symmetric halo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HaloTileRect {
    /// Interior output tile rectangle.
    pub tile: MaskTileRect,
    /// Left pixel coordinate of the clamped halo region.
    pub halo_x: u32,
    /// Top pixel coordinate of the clamped halo region.
    pub halo_y: u32,
    /// Width of the clamped halo region in pixels.
    pub halo_width: u32,
    /// Height of the clamped halo region in pixels.
    pub halo_height: u32,
}

fn checked_tile_grid(
    width: u32,
    height: u32,
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32, usize)> {
    let _ = checked_pixel_count(width, height)?;
    let cols = width.div_ceil(MASK_SUMMARY_TILE_SIZE);
    let rows = height.div_ceil(MASK_SUMMARY_TILE_SIZE);
    let count_u64 = u64::from(cols)
        .checked_mul(u64::from(rows))
        .ok_or_else(|| ImgError::overflow("mask_tile_count", Some(u64::from(cols)), None))?;
    budget.check_tile_count(count_u64)?;
    let count = usize::try_from(count_u64)
        .map_err(|_| ImgError::overflow("mask_tile_count_usize", Some(count_u64), None))?;
    Ok((cols, rows, count))
}

#[inline]
fn same_non_partial(a: TileMaskCoverage, b: TileMaskCoverage) -> bool {
    match (a, b) {
        (TileMaskCoverage::Empty, TileMaskCoverage::Empty) => true,
        (TileMaskCoverage::Uniform(x), TileMaskCoverage::Uniform(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

/// In-place `O(len)` 1D sliding-window `TileMaskCoverage::merge` of radius `r`
/// over `buf[0], buf[stride], ..., buf[(len - 1) * stride]`.
///
/// Because `merge` forms a flat join-semilattice with top `Partial`, an entry
/// `i` inside a maximal contiguous non-`Partial` run `[s, e)` stays equal to
/// the run value iff its clamped window `[i - r, i + r]` stays inside `[s, e)`.
/// Each run `[s, e)` is fully scanned before overwriting only `[s, e)`, so no
/// auxiliary allocation is needed.
fn dilate_coverage_1d_inplace(buf: &mut [TileMaskCoverage], len: usize, stride: usize, r: usize) {
    if len <= 1 || r == 0 {
        return;
    }
    let mut s = 0usize;
    while s < len {
        let cov = buf[s * stride];
        if matches!(cov, TileMaskCoverage::Partial) {
            s += 1;
            continue;
        }
        let mut e = s + 1;
        while e < len && same_non_partial(buf[e * stride], cov) {
            e += 1;
        }
        let keep_lo = if s == 0 {
            0
        } else {
            s.saturating_add(r).min(e)
        };
        let keep_hi = if e == len {
            e
        } else {
            e.saturating_sub(r).max(keep_lo)
        };
        for i in s..keep_lo {
            buf[i * stride] = TileMaskCoverage::Partial;
        }
        for i in keep_hi..e {
            buf[i * stride] = TileMaskCoverage::Partial;
        }
        s = e;
    }
}

/// Exact `256×256` tile-level coverage summary over a `width × height` mask.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskTileSummary {
    width: u32,
    height: u32,
    cols: u32,
    rows: u32,
    tiles: Vec<TileMaskCoverage>,
    empty_tiles: usize,
    uniform_tiles: usize,
    partial_tiles: usize,
    global_coverage: TileMaskCoverage,
}

impl MaskTileSummary {
    fn from_tiles_unchecked(
        width: u32,
        height: u32,
        cols: u32,
        rows: u32,
        tiles: Vec<TileMaskCoverage>,
    ) -> Self {
        let mut empty_tiles = 0usize;
        let mut uniform_tiles = 0usize;
        let mut partial_tiles = 0usize;
        let mut global: Option<TileMaskCoverage> = None;
        for &t in &tiles {
            match t {
                TileMaskCoverage::Empty => empty_tiles += 1,
                TileMaskCoverage::Uniform(_) => uniform_tiles += 1,
                TileMaskCoverage::Partial => partial_tiles += 1,
            }
            global = Some(match global {
                None => t,
                Some(prev) => prev.merge(t),
            });
        }
        Self {
            width,
            height,
            cols,
            rows,
            tiles,
            empty_tiles,
            uniform_tiles,
            partial_tiles,
            global_coverage: global.unwrap_or(TileMaskCoverage::Empty),
        }
    }

    /// Classify every `256×256` tile of `mask` exactly (after sanitizing each
    /// sample into `[+0.0, 1.0]`), enforcing `budget`.
    pub fn from_mask(
        width: u32,
        height: u32,
        mask: &[f32],
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let _ = budget.check_dimensions(width, height)?;
        let _ = check_mask_slice(width, height, mask.len(), "mask summary")?;
        let (cols, rows, tile_count) = checked_tile_grid(width, height, budget)?;
        let bytes = checked_bytes(
            tile_count,
            core::mem::size_of::<TileMaskCoverage>(),
            "mask_summary_bytes",
        )?;
        budget.check_alloc_bytes(bytes)?;
        let mut tiles = try_alloc_cap(tile_count, budget, bytes)?;

        let w = width as usize;
        let ts = MASK_SUMMARY_TILE_SIZE;
        for ty in 0..rows {
            let y0 = (ty * ts) as usize;
            let th = (height - ty * ts).min(ts) as usize;
            for tx in 0..cols {
                let x0 = (tx * ts) as usize;
                let tw = (width - tx * ts).min(ts) as usize;
                let mut acc = CoverageAcc::new();
                for ly in 0..th {
                    let off = (y0 + ly) * w + x0;
                    acc.observe_slice(&mask[off..off + tw]);
                    if matches!(acc.state, Some(TileMaskCoverage::Partial)) {
                        break;
                    }
                }
                tiles.push(acc.finish());
            }
        }
        Ok(Self::from_tiles_unchecked(width, height, cols, rows, tiles))
    }

    /// Construct a summary where every tile has constant sanitized `coverage`.
    pub fn uniform(
        width: u32,
        height: u32,
        coverage: f32,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let _ = budget.check_dimensions(width, height)?;
        let (cols, rows, tile_count) = checked_tile_grid(width, height, budget)?;
        let bytes = checked_bytes(
            tile_count,
            core::mem::size_of::<TileMaskCoverage>(),
            "mask_summary_bytes",
        )?;
        budget.check_alloc_bytes(bytes)?;
        let cov = coverage_from_single(sanitize_unit(coverage));
        let tiles = try_alloc_filled(tile_count, cov, budget, bytes)?;
        Ok(Self::from_tiles_unchecked(width, height, cols, rows, tiles))
    }

    /// Construct a summary from a row-major `Vec<TileMaskCoverage>`, validating
    /// dimensions, tile count, budget, and every `Uniform(v)` payload.
    pub fn from_tiles(
        width: u32,
        height: u32,
        tiles: Vec<TileMaskCoverage>,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let _ = budget.check_dimensions(width, height)?;
        let (cols, rows, tile_count) = checked_tile_grid(width, height, budget)?;
        if tiles.len() != tile_count {
            return Err(ImgError::malformed_bounds(
                "mask summary tile slice length does not match 256x256 grid",
                None,
                tile_count as u64,
                tiles.len() as u64,
            ));
        }
        let bytes = checked_bytes(
            tile_count,
            core::mem::size_of::<TileMaskCoverage>(),
            "mask_summary_bytes",
        )?;
        budget.check_alloc_bytes(bytes)?;
        for &t in &tiles {
            t.validate()?;
        }
        Ok(Self::from_tiles_unchecked(width, height, cols, rows, tiles))
    }

    /// Image width in pixels.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Tile edge length in pixels (always [`MASK_SUMMARY_TILE_SIZE`]).
    #[inline]
    pub const fn tile_size(&self) -> u32 {
        MASK_SUMMARY_TILE_SIZE
    }

    /// Number of tile columns.
    #[inline]
    pub const fn cols(&self) -> u32 {
        self.cols
    }

    /// Number of tile rows.
    #[inline]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    /// Total number of tiles (`cols * rows`).
    #[inline]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Number of [`TileMaskCoverage::Empty`] tiles.
    #[inline]
    pub const fn empty_tiles(&self) -> usize {
        self.empty_tiles
    }

    /// Number of [`TileMaskCoverage::Uniform`] tiles.
    #[inline]
    pub const fn uniform_tiles(&self) -> usize {
        self.uniform_tiles
    }

    /// Number of [`TileMaskCoverage::Partial`] tiles.
    #[inline]
    pub const fn partial_tiles(&self) -> usize {
        self.partial_tiles
    }

    /// Number of non-empty tiles (`uniform_tiles + partial_tiles`).
    #[inline]
    pub const fn active_tiles(&self) -> usize {
        self.uniform_tiles + self.partial_tiles
    }

    /// Returns `true` when every tile is [`TileMaskCoverage::Empty`].
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.active_tiles() == 0
    }

    /// Row-major slice of per-tile coverage entries.
    #[inline]
    pub fn tiles(&self) -> &[TileMaskCoverage] {
        &self.tiles
    }

    /// Return the coverage of tile `(tx, ty)`, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, tx: u32, ty: u32) -> Option<TileMaskCoverage> {
        if tx >= self.cols || ty >= self.rows {
            return None;
        }
        Some(self.tiles[(ty as usize) * (self.cols as usize) + (tx as usize)])
    }

    /// Return the interior pixel bounds of tile `(tx, ty)`.
    #[inline]
    pub fn tile_rect(&self, tx: u32, ty: u32) -> Option<MaskTileRect> {
        if tx >= self.cols || ty >= self.rows {
            return None;
        }
        let ts = MASK_SUMMARY_TILE_SIZE;
        let x = tx * ts;
        let y = ty * ts;
        Some(MaskTileRect {
            tx,
            ty,
            x,
            y,
            width: (self.width - x).min(ts),
            height: (self.height - y).min(ts),
        })
    }

    /// Return the interior and image-clamped halo pixel bounds of tile `(tx, ty)`.
    #[inline]
    pub fn halo_rect(&self, tx: u32, ty: u32, halo: u32) -> Option<HaloTileRect> {
        let tile = self.tile_rect(tx, ty)?;
        let halo_x = tile.x.saturating_sub(halo);
        let halo_y = tile.y.saturating_sub(halo);
        let hx1 = tile
            .x
            .saturating_add(tile.width)
            .saturating_add(halo)
            .min(self.width);
        let hy1 = tile
            .y
            .saturating_add(tile.height)
            .saturating_add(halo)
            .min(self.height);
        Some(HaloTileRect {
            tile,
            halo_x,
            halo_y,
            halo_width: hx1 - halo_x,
            halo_height: hy1 - halo_y,
        })
    }

    /// Combine the coverage of all tiles overlapping the `halo`-expanded
    /// neighborhood of tile `(tx, ty)`.
    ///
    /// Short-circuits in `O(1)` when `halo == 0`, the center tile is `Partial`,
    /// the whole summary is empty or globally uniform, or the expanded window
    /// covers the entire tile grid.
    pub fn halo_coverage(&self, tx: u32, ty: u32, halo: u32) -> Option<TileMaskCoverage> {
        let center = self.get(tx, ty)?;
        if halo == 0
            || matches!(center, TileMaskCoverage::Partial)
            || self.is_empty()
            || !matches!(self.global_coverage, TileMaskCoverage::Partial)
        {
            return Some(center);
        }
        let r_tiles = halo.div_ceil(MASK_SUMMARY_TILE_SIZE);
        let tx0 = tx.saturating_sub(r_tiles);
        let ty0 = ty.saturating_sub(r_tiles);
        let tx1 = tx.saturating_add(r_tiles).min(self.cols - 1);
        let ty1 = ty.saturating_add(r_tiles).min(self.rows - 1);
        if tx0 == 0 && ty0 == 0 && tx1 + 1 == self.cols && ty1 + 1 == self.rows {
            return Some(self.global_coverage);
        }
        let mut acc = center;
        let cols = self.cols as usize;
        for ny in ty0..=ty1 {
            let row_off = (ny as usize) * cols;
            for nx in tx0..=tx1 {
                acc = acc.merge(self.tiles[row_off + (nx as usize)]);
                if matches!(acc, TileMaskCoverage::Partial) {
                    return Some(TileMaskCoverage::Partial);
                }
            }
        }
        Some(acc)
    }

    /// Return a new summary where each tile holds [`Self::halo_coverage`] for
    /// symmetric pixel radius `halo`.
    ///
    /// Runs in `O(tile_count)` time for any `halo` (including `u32::MAX`) with
    /// zero auxiliary scratch beyond the returned summary, short-circuiting
    /// empty, globally uniform, and full-grid-covering halos and otherwise
    /// applying a separable 2-pass in-place run-length dilation.
    pub fn dilate_halo(&self, halo: u32, budget: &ResourceBudget) -> ImgResult<Self> {
        let len = self.tiles.len();
        let bytes = checked_bytes(
            len,
            core::mem::size_of::<TileMaskCoverage>(),
            "mask_dilate_bytes",
        )?;
        budget.check_alloc_bytes(bytes)?;
        if halo == 0 {
            let mut out = try_alloc_cap(len, budget, bytes)?;
            out.extend_from_slice(&self.tiles);
            return Ok(Self::from_tiles_unchecked(
                self.width,
                self.height,
                self.cols,
                self.rows,
                out,
            ));
        }
        if self.is_empty() || !matches!(self.global_coverage, TileMaskCoverage::Partial) {
            let out = try_alloc_filled(len, self.global_coverage, budget, bytes)?;
            return Ok(Self::from_tiles_unchecked(
                self.width,
                self.height,
                self.cols,
                self.rows,
                out,
            ));
        }
        let r_tiles = halo.div_ceil(MASK_SUMMARY_TILE_SIZE);
        if r_tiles >= self.cols.saturating_sub(1) && r_tiles >= self.rows.saturating_sub(1) {
            let out = try_alloc_filled(len, TileMaskCoverage::Partial, budget, bytes)?;
            return Ok(Self::from_tiles_unchecked(
                self.width,
                self.height,
                self.cols,
                self.rows,
                out,
            ));
        }
        let mut out = try_alloc_cap(len, budget, bytes)?;
        out.extend_from_slice(&self.tiles);
        let cols = self.cols as usize;
        let rows = self.rows as usize;
        let r = r_tiles as usize;
        for ty in 0..rows {
            let off = ty * cols;
            dilate_coverage_1d_inplace(&mut out[off..off + cols], cols, 1, r);
        }
        for tx in 0..cols {
            dilate_coverage_1d_inplace(&mut out[tx..], rows, cols, r);
        }
        Ok(Self::from_tiles_unchecked(
            self.width,
            self.height,
            self.cols,
            self.rows,
            out,
        ))
    }

    fn row_slice(&self, ty: u32) -> &[TileMaskCoverage] {
        let cols = self.cols as usize;
        let off = (ty as usize) * cols;
        &self.tiles[off..off + cols]
    }
}

// ============================================================================
// Safe, capped mask-sparse 256×256 halo-tiled parallel scheduler
// ============================================================================

/// Execution counters returned by the mask-sparse `256×256` tile schedulers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SparseTileStats {
    /// Total `256×256` tiles in the image grid.
    pub total_tiles: usize,
    /// Tiles skipped in `O(1)` because their (halo-expanded) coverage was `Empty`.
    pub empty_tiles: usize,
    /// Active tiles with `Uniform(u)` (halo-expanded) coverage.
    pub uniform_tiles: usize,
    /// Active tiles with `Partial` (halo-expanded) coverage.
    pub partial_tiles: usize,
    /// Number of threads that participated (`1..=MAX_GRADE_WORKERS`).
    pub workers_used: usize,
}

impl SparseTileStats {
    /// Number of non-empty tiles visited (`uniform_tiles + partial_tiles`).
    #[inline]
    pub const fn active_tiles(&self) -> usize {
        self.uniform_tiles + self.partial_tiles
    }
}

/// Configuration for [`try_for_each_sparse_halo_tile_parallel`] and
/// [`try_for_each_sparse_halo_tile_with_scratch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SparseHaloConfig {
    /// Symmetric pixel halo radius around each `256×256` tile.
    pub halo: u32,
    /// Optional worker cap (`None` uses [`crate::default_grade_workers`],
    /// `Some(0)` returns an error, values above [`MAX_GRADE_WORKERS`] clamp to
    /// [`MAX_GRADE_WORKERS`]).
    pub max_workers: Option<usize>,
    /// Per-worker scratch byte reservation enforced against `budget`. Worker
    /// count is scaled down to fit; fails closed if a single worker exceeds
    /// `budget` (when at least one tile is active).
    pub scratch_bytes_per_worker: u64,
}

/// Active tile descriptor passed to halo-tiled parallel callbacks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HaloTileJob {
    /// Interior and image-clamped halo bounds of the tile.
    pub rect: HaloTileRect,
    /// Halo-expanded coverage (`Uniform` or `Partial`; never `Empty`).
    pub coverage: TileMaskCoverage,
}

/// Disjoint, zero-`unsafe` mutable view of a single `256×256` (or edge-clipped)
/// output tile inside a row-major buffer.
pub struct SparseTileMut<'a, 'b, T> {
    inner: SparseTileMutInner<'a, 'b, T>,
}

enum SparseTileMutInner<'a, 'b, T> {
    Strided {
        buf: &'a mut [T],
        stride: usize,
        width: usize,
        height: usize,
    },
    Rows {
        rows: &'a mut [&'b mut [T]],
        width: usize,
    },
}

impl<T> SparseTileMut<'_, '_, T> {
    /// Tile width in elements.
    #[inline]
    pub const fn width(&self) -> usize {
        match &self.inner {
            SparseTileMutInner::Strided { width, .. } | SparseTileMutInner::Rows { width, .. } => {
                *width
            }
        }
    }

    /// Tile height in rows.
    #[inline]
    pub const fn height(&self) -> usize {
        match &self.inner {
            SparseTileMutInner::Strided { height, .. } => *height,
            SparseTileMutInner::Rows { rows, .. } => rows.len(),
        }
    }

    /// Borrow row `ly` (`ly < self.height()`) immutably.
    #[inline]
    pub fn row(&self, ly: usize) -> &[T] {
        match &self.inner {
            SparseTileMutInner::Strided {
                buf,
                stride,
                width,
                height,
            } => {
                assert!(
                    ly < *height,
                    "SparseTileMut row index {ly} out of bounds for height {height}"
                );
                let off = ly * *stride;
                &buf[off..off + *width]
            }
            SparseTileMutInner::Rows { rows, .. } => rows[ly],
        }
    }

    /// Borrow row `ly` (`ly < self.height()`) mutably.
    #[inline]
    pub fn row_mut(&mut self, ly: usize) -> &mut [T] {
        match &mut self.inner {
            SparseTileMutInner::Strided {
                buf,
                stride,
                width,
                height,
            } => {
                assert!(
                    ly < *height,
                    "SparseTileMut row index {ly} out of bounds for height {height}"
                );
                let off = ly * *stride;
                &mut buf[off..off + *width]
            }
            SparseTileMutInner::Rows { rows, .. } => rows[ly],
        }
    }
}

/// Dispatch `f(offset, chunk)` over disjoint, 64-element-aligned mutable chunks
/// of `buf` using `std::thread::scope` capped at [`MAX_GRADE_WORKERS`], with
/// inline fallback if the OS refuses to spawn a thread.
pub fn for_each_indexed_chunk_parallel<T, F>(
    buf: &mut [T],
    max_workers: Option<usize>,
    f: F,
) -> ImgResult<usize>
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let requested = resolve_grade_workers(max_workers)?;
    if requested <= 1 || buf.len() < DEFAULT_GRADE_PARALLEL_THRESHOLD_PX {
        if !buf.is_empty() {
            f(0, buf);
        }
        return Ok(1);
    }
    let raw_chunk = buf.len().div_ceil(requested).max(MIN_GRADE_CHUNK_PX);
    let chunk_len = raw_chunk.next_multiple_of(CHUNK_ALIGN_PX);
    if chunk_len >= buf.len() {
        f(0, buf);
        return Ok(1);
    }

    let f_ref = &f;
    let mut chunks = buf.chunks_mut(chunk_len).enumerate();
    let Some((_, first)) = chunks.next() else {
        return Ok(1);
    };
    type ChunkSlot<'a, T> = Mutex<Option<(usize, &'a mut [T])>>;
    let slots: [ChunkSlot<'_, T>; MAX_GRADE_WORKERS - 1] =
        [const { Mutex::new(None) }; MAX_GRADE_WORKERS - 1];
    let mut extra_len = 0usize;
    for (idx, chunk) in chunks {
        let off = idx * chunk_len;
        if extra_len < slots.len() {
            if let Ok(mut guard) = slots[extra_len].lock() {
                *guard = Some((off, chunk));
                extra_len += 1;
            } else {
                f_ref(off, chunk);
            }
        } else {
            f_ref(off, chunk);
        }
    }
    if extra_len == 0 {
        f_ref(0, first);
        return Ok(1);
    }

    let active_slots = &slots[..extra_len];
    let spawned = std::thread::scope(|scope| {
        let mut count = 0usize;
        for slot in active_slots {
            let res = std::thread::Builder::new()
                .name(String::from("libimg-tile"))
                .spawn_scoped(scope, move || {
                    let taken = slot.lock().ok().and_then(|mut g| g.take());
                    if let Some((off, chunk)) = taken {
                        f_ref(off, chunk);
                    }
                });
            if res.is_ok() {
                count += 1;
            } else if let Some((off, chunk)) = slot.lock().ok().and_then(|mut g| g.take()) {
                f_ref(off, chunk);
            }
        }
        f_ref(0, first);
        count
    });
    Ok(1 + spawned)
}

fn process_sparse_strip<T, F>(
    tile_row: &[TileMaskCoverage],
    width: usize,
    y_start: u32,
    strip: &mut [T],
    f: &F,
) where
    F: Fn(u32, u32, TileMaskCoverage, &mut [T]),
{
    let ts = MASK_SUMMARY_TILE_SIZE as usize;
    let sh = strip.len() / width;
    let cols = tile_row.len();
    let mut tx = 0usize;
    while tx < cols {
        let cov = tile_row[tx];
        if !cov.is_active() {
            tx += 1;
            continue;
        }
        let mut tx_end = tx + 1;
        while tx_end < cols && tile_row[tx_end] == cov {
            tx_end += 1;
        }
        let x0 = tx * ts;
        let x1 = tx_end.saturating_mul(ts).min(width);
        let x0_u32 = x0 as u32;
        for ly in 0..sh {
            let off = ly * width + x0;
            f(
                x0_u32,
                y_start + ly as u32,
                cov,
                &mut strip[off..off + (x1 - x0)],
            );
        }
        tx = tx_end;
    }
}

/// Dispatch a pointwise (`halo == 0`) row callback over all active `256×256`
/// tiles of `summary`, skipping [`TileMaskCoverage::Empty`] tiles in `O(1)` and
/// coalescing horizontally adjacent tiles with identical coverage.
///
/// Active tile rows are split into L2-friendly horizontal sub-strips and pulled
/// dynamically by up to `MAX_GRADE_WORKERS` (`12`) scoped threads so even a
/// single active tile row saturates all workers with zero output-tile copy.
pub fn for_each_sparse_tile_strip_parallel<T, F>(
    summary: &MaskTileSummary,
    dst: &mut [T],
    max_workers: Option<usize>,
    f: F,
) -> ImgResult<SparseTileStats>
where
    T: Send,
    F: Fn(u32, u32, TileMaskCoverage, &mut [T]) + Sync,
{
    let requested = resolve_grade_workers(max_workers)?;
    let expected = checked_pixel_count(summary.width, summary.height)?;
    if dst.len() != expected {
        return Err(ImgError::malformed_bounds(
            "sparse tile dst slice length does not match summary dimensions",
            None,
            expected as u64,
            dst.len() as u64,
        ));
    }
    let mut stats = SparseTileStats {
        total_tiles: summary.tile_count(),
        empty_tiles: summary.empty_tiles,
        uniform_tiles: summary.uniform_tiles,
        partial_tiles: summary.partial_tiles,
        workers_used: 1,
    };
    if summary.active_tiles() == 0 {
        return Ok(stats);
    }

    let width = summary.width as usize;
    let ts = MASK_SUMMARY_TILE_SIZE as usize;
    let band_elems = width.saturating_mul(ts);

    let mut active_px = 0usize;
    let mut active_row_height = 0usize;
    for ty in 0..summary.rows {
        let th =
            (summary.height - ty * MASK_SUMMARY_TILE_SIZE).min(MASK_SUMMARY_TILE_SIZE) as usize;
        let row_cov = summary.row_slice(ty);
        let mut row_active_w = 0usize;
        for (tx, &cov) in row_cov.iter().enumerate() {
            if cov.is_active() {
                let x0 = tx * ts;
                row_active_w += (width - x0).min(ts);
            }
        }
        if row_active_w > 0 {
            active_row_height += th;
            active_px = active_px.saturating_add(row_active_w.saturating_mul(th));
        }
    }

    if requested <= 1 || active_px < DEFAULT_GRADE_PARALLEL_THRESHOLD_PX {
        for (ty, band) in dst.chunks_mut(band_elems).enumerate() {
            let ty_u32 = ty as u32;
            process_sparse_strip(
                summary.row_slice(ty_u32),
                width,
                ty_u32 * MASK_SUMMARY_TILE_SIZE,
                band,
                &f,
            );
        }
        return Ok(stats);
    }

    let target_strips = requested.saturating_mul(4);
    let strip_h = (active_row_height / target_strips).clamp(MIN_SPARSE_STRIP_ROWS, ts);
    let est_strips = active_row_height
        .div_ceil(strip_h)
        .saturating_add(summary.rows as usize);

    type StripSlot<'a, T> = Mutex<Option<(u32, u32, &'a mut [T])>>;
    let mut queue: Vec<StripSlot<'_, T>> = Vec::new();
    if queue.try_reserve_exact(est_strips).is_err() {
        for (ty, band) in dst.chunks_mut(band_elems).enumerate() {
            let ty_u32 = ty as u32;
            process_sparse_strip(
                summary.row_slice(ty_u32),
                width,
                ty_u32 * MASK_SUMMARY_TILE_SIZE,
                band,
                &f,
            );
        }
        return Ok(stats);
    }

    let strip_elems = width.saturating_mul(strip_h);
    for (ty, band) in dst.chunks_mut(band_elems).enumerate() {
        let ty_u32 = ty as u32;
        let row_cov = summary.row_slice(ty_u32);
        if !row_cov.iter().any(|c| c.is_active()) {
            continue;
        }
        let y_base = ty_u32 * MASK_SUMMARY_TILE_SIZE;
        for (si, strip) in band.chunks_mut(strip_elems).enumerate() {
            let y_start = y_base + (si * strip_h) as u32;
            queue.push(Mutex::new(Some((ty_u32, y_start, strip))));
        }
    }

    if queue.len() <= 1 {
        for slot in queue {
            if let Ok(Some((ty_u32, y_start, strip))) = slot.into_inner() {
                process_sparse_strip(summary.row_slice(ty_u32), width, y_start, strip, &f);
            }
        }
        return Ok(stats);
    }

    let workers = requested.min(queue.len()).min(MAX_GRADE_WORKERS);
    let next = AtomicUsize::new(0);
    let queue_ref = &queue;
    let next_ref = &next;
    let f_ref = &f;
    let drain = move || {
        loop {
            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
            if idx >= queue_ref.len() {
                break;
            }
            let taken = queue_ref[idx].lock().ok().and_then(|mut g| g.take());
            if let Some((ty_u32, y_start, strip)) = taken {
                process_sparse_strip(summary.row_slice(ty_u32), width, y_start, strip, f_ref);
            }
        }
    };

    let spawned = std::thread::scope(|scope| {
        let mut count = 0usize;
        for _ in 1..workers {
            if std::thread::Builder::new()
                .name(String::from("libimg-tile"))
                .spawn_scoped(scope, drain)
                .is_ok()
            {
                count += 1;
            }
        }
        drain();
        count
    });
    stats.workers_used = 1 + spawned;
    Ok(stats)
}

/// Execute a fallible callback over every active `256×256` tile whose
/// `config.halo`-expanded coverage in `summary` is non-empty, skipping `Empty`
/// tiles in `O(1)`.
pub fn try_for_each_sparse_halo_tile_parallel<T, F>(
    summary: &MaskTileSummary,
    dst: &mut [T],
    config: SparseHaloConfig,
    budget: &ResourceBudget,
    f: F,
) -> ImgResult<SparseTileStats>
where
    T: Send,
    F: Fn(HaloTileJob, SparseTileMut<'_, '_, T>) -> ImgResult<()> + Sync,
{
    try_for_each_sparse_halo_tile_with_scratch(
        summary,
        dst,
        config,
        budget,
        || Ok(()),
        |_, job, tile| f(job, tile),
    )
}

struct HaloTileWork<'buf, T> {
    tile_index: usize,
    job: HaloTileJob,
    rows: Vec<&'buf mut [T]>,
}

fn record_first_error(
    slot: &Mutex<Option<(usize, ImgError)>>,
    failed: &AtomicBool,
    order: usize,
    err: ImgError,
) {
    failed.store(true, Ordering::Release);
    if let Ok(mut guard) = slot.lock() {
        let replace = match guard.as_ref() {
            None => true,
            Some((prev, _)) => order < *prev,
        };
        if replace {
            *guard = Some((order, err));
        }
    }
}

/// Execute a fallible callback with per-worker scratch state over every active
/// `256×256` tile whose `config.halo`-expanded coverage in `summary` is
/// non-empty, skipping `Empty` tiles completely in `O(1)`.
///
/// Every tile is presented with its exact `256×256` (or edge-clipped) bounds
/// regardless of worker count, guaranteeing 1T-vs-MT bit-exact determinism for
/// deterministic tile kernels. Active tile rows are split into disjoint
/// per-tile row slices (100% safe Rust, zero output-tile copy) so even a single
/// active tile row can utilize up to [`MAX_GRADE_WORKERS`] (`12`) workers.
/// When `budget` cannot accommodate multiple workers' scratch or the parallel
/// tile-queue metadata, execution scales down cleanly (down to 1 inline worker
/// with zero queue allocation), failing closed only if a single worker's
/// `scratch_bytes_per_worker` exceeds `budget`.
pub fn try_for_each_sparse_halo_tile_with_scratch<T, S, I, F>(
    summary: &MaskTileSummary,
    dst: &mut [T],
    config: SparseHaloConfig,
    budget: &ResourceBudget,
    init_scratch: I,
    f: F,
) -> ImgResult<SparseTileStats>
where
    T: Send,
    I: Fn() -> ImgResult<S> + Sync,
    F: Fn(&mut S, HaloTileJob, SparseTileMut<'_, '_, T>) -> ImgResult<()> + Sync,
{
    let requested = resolve_grade_workers(config.max_workers)?;
    let expected = checked_pixel_count(summary.width, summary.height)?;
    if dst.len() != expected {
        return Err(ImgError::malformed_bounds(
            "sparse halo tile dst slice length does not match summary dimensions",
            None,
            expected as u64,
            dst.len() as u64,
        ));
    }

    let mut stats = SparseTileStats {
        total_tiles: summary.tile_count(),
        empty_tiles: 0,
        uniform_tiles: 0,
        partial_tiles: 0,
        workers_used: 1,
    };
    if summary.active_tiles() == 0 {
        stats.empty_tiles = stats.total_tiles;
        return Ok(stats);
    }

    let ts = MASK_SUMMARY_TILE_SIZE;
    let r_tiles = config.halo.div_ceil(ts);
    let dilate_bytes = (summary.tile_count() as u64)
        .saturating_mul(core::mem::size_of::<TileMaskCoverage>() as u64);
    let dilated = if r_tiles > 2
        && matches!(summary.global_coverage, TileMaskCoverage::Partial)
        && (r_tiles < summary.cols.saturating_sub(1) || r_tiles < summary.rows.saturating_sub(1))
        && dilate_bytes
            .checked_add(config.scratch_bytes_per_worker)
            .is_some_and(|b| budget.check_alloc_bytes(b).is_ok())
    {
        summary.dilate_halo(config.halo, budget).ok()
    } else {
        None
    };
    let held_dilate_bytes = if dilated.is_some() { dilate_bytes } else { 0 };
    let lookup_cov = |d: Option<&MaskTileSummary>, tx: u32, ty: u32| -> TileMaskCoverage {
        match d {
            Some(ds) => ds.get(tx, ty).unwrap_or(TileMaskCoverage::Empty),
            None => summary
                .halo_coverage(tx, ty, config.halo)
                .unwrap_or(TileMaskCoverage::Empty),
        }
    };
    let mut active_px = 0usize;
    let mut active_row_ptrs = 0u64;
    for ty in 0..summary.rows {
        let th = (summary.height - ty * ts).min(ts) as usize;
        for tx in 0..summary.cols {
            let cov = lookup_cov(dilated.as_ref(), tx, ty);
            match cov {
                TileMaskCoverage::Empty => stats.empty_tiles += 1,
                TileMaskCoverage::Uniform(_) => {
                    stats.uniform_tiles += 1;
                    let tw = (summary.width - tx * ts).min(ts) as usize;
                    active_px = active_px.saturating_add(tw.saturating_mul(th));
                    active_row_ptrs = active_row_ptrs.saturating_add(th as u64);
                }
                TileMaskCoverage::Partial => {
                    stats.partial_tiles += 1;
                    let tw = (summary.width - tx * ts).min(ts) as usize;
                    active_px = active_px.saturating_add(tw.saturating_mul(th));
                    active_row_ptrs = active_row_ptrs.saturating_add(th as u64);
                }
            }
        }
    }

    let active_tiles = stats.active_tiles();
    if active_tiles == 0 {
        return Ok(stats);
    }

    budget.check_alloc_bytes(config.scratch_bytes_per_worker)?;

    let width = summary.width as usize;
    let cols = summary.cols as usize;
    let slot_bytes = (active_tiles as u64)
        .saturating_mul(core::mem::size_of::<Mutex<Option<HaloTileWork<'_, T>>>>() as u64);
    let ptr_bytes = active_row_ptrs.saturating_mul(core::mem::size_of::<&mut [T]>() as u64);
    let col_map_bytes = (cols as u64).saturating_mul(core::mem::size_of::<Option<usize>>() as u64);
    let row_works_bytes =
        (cols as u64).saturating_mul(core::mem::size_of::<HaloTileWork<'_, T>>() as u64);
    let queue_bytes = slot_bytes
        .saturating_add(ptr_bytes)
        .saturating_add(col_map_bytes)
        .saturating_add(row_works_bytes);

    let mut workers =
        if requested <= 1 || active_tiles <= 1 || active_px < DEFAULT_GRADE_PARALLEL_THRESHOLD_PX {
            1
        } else {
            requested.min(active_tiles).min(MAX_GRADE_WORKERS)
        };

    while workers > 1 {
        let total = (workers as u64)
            .checked_mul(config.scratch_bytes_per_worker)
            .and_then(|s| s.checked_add(queue_bytes))
            .and_then(|s| s.checked_add(held_dilate_bytes));
        if let Some(bytes) = total
            && budget.check_alloc_bytes(bytes).is_ok()
        {
            break;
        }
        workers -= 1;
    }

    if workers <= 1 {
        let mut scratch = init_scratch()?;
        for ty in 0..summary.rows {
            for tx in 0..summary.cols {
                let cov = lookup_cov(dilated.as_ref(), tx, ty);
                if !cov.is_active() {
                    continue;
                }
                let Some(rect) = summary.halo_rect(tx, ty, config.halo) else {
                    continue;
                };
                let tw = rect.tile.width as usize;
                let th = rect.tile.height as usize;
                let start = (rect.tile.y as usize) * width + (rect.tile.x as usize);
                let end = start + (th - 1) * width + tw;
                let tile = SparseTileMut {
                    inner: SparseTileMutInner::Strided {
                        buf: &mut dst[start..end],
                        stride: width,
                        width: tw,
                        height: th,
                    },
                };
                f(
                    &mut scratch,
                    HaloTileJob {
                        rect,
                        coverage: cov,
                    },
                    tile,
                )?;
            }
        }
        return Ok(stats);
    }

    let mut queue: Vec<Mutex<Option<HaloTileWork<'_, T>>>> =
        try_alloc_cap(active_tiles, budget, queue_bytes)?;
    let mut col_map: Vec<Option<usize>> = try_alloc_filled(cols, None, budget, queue_bytes)?;
    let mut row_works: Vec<HaloTileWork<'_, T>> = try_alloc_cap(cols, budget, queue_bytes)?;
    let band_elems = width.saturating_mul(ts as usize);

    for (ty, band) in dst.chunks_mut(band_elems).enumerate() {
        let ty_u32 = ty as u32;
        let th = (summary.height - ty_u32 * ts).min(ts) as usize;
        col_map.fill(None);
        let mut row_active = 0usize;
        for (tx, slot) in col_map.iter_mut().enumerate() {
            let cov = lookup_cov(dilated.as_ref(), tx as u32, ty_u32);
            if cov.is_active() {
                *slot = Some(row_active);
                row_active += 1;
            }
        }
        if row_active == 0 {
            continue;
        }
        for (tx, slot) in col_map.iter().enumerate() {
            if slot.is_none() {
                continue;
            }
            let tx_u32 = tx as u32;
            let cov = lookup_cov(dilated.as_ref(), tx_u32, ty_u32);
            let Some(rect) = summary.halo_rect(tx_u32, ty_u32, config.halo) else {
                continue;
            };
            let rows = try_alloc_cap(th, budget, queue_bytes)?;
            row_works.push(HaloTileWork {
                tile_index: ty * cols + tx,
                job: HaloTileJob {
                    rect,
                    coverage: cov,
                },
                rows,
            });
        }
        for row in band.chunks_mut(width) {
            for (tx, seg) in row.chunks_mut(ts as usize).enumerate() {
                if let Some(wi) = col_map[tx] {
                    row_works[wi].rows.push(seg);
                }
            }
        }
        for work in row_works.drain(..) {
            queue.push(Mutex::new(Some(work)));
        }
    }
    drop(row_works);
    drop(col_map);
    drop(dilated);

    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<(usize, ImgError)>> = Mutex::new(None);
    let queue_ref = &queue;
    let next_ref = &next;
    let failed_ref = &failed;
    let err_ref = &first_err;
    let init_ref = &init_scratch;
    let f_ref = &f;

    let run_worker = move || {
        let mut scratch: Option<S> = None;
        while !failed_ref.load(Ordering::Acquire) {
            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
            if idx >= queue_ref.len() {
                break;
            }
            let taken = queue_ref[idx].lock().ok().and_then(|mut g| g.take());
            let Some(mut work) = taken else {
                continue;
            };
            if scratch.is_none() {
                match init_ref() {
                    Ok(s) => scratch = Some(s),
                    Err(e) => {
                        record_first_error(err_ref, failed_ref, work.tile_index, e);
                        break;
                    }
                }
            }
            if let Some(s) = scratch.as_mut() {
                let tw = work.job.rect.tile.width as usize;
                let tile = SparseTileMut {
                    inner: SparseTileMutInner::Rows {
                        rows: &mut work.rows,
                        width: tw,
                    },
                };
                if let Err(e) = f_ref(s, work.job, tile) {
                    record_first_error(err_ref, failed_ref, work.tile_index, e);
                    break;
                }
            }
        }
    };

    let spawned = std::thread::scope(|scope| {
        let mut count = 0usize;
        for _ in 1..workers {
            if std::thread::Builder::new()
                .name(String::from("libimg-halo"))
                .spawn_scoped(scope, run_worker)
                .is_ok()
            {
                count += 1;
            }
        }
        run_worker();
        count
    });

    if let Ok(Some((_, err))) = first_err.into_inner() {
        return Err(err);
    }
    stats.workers_used = 1 + spawned;
    Ok(stats)
}

// ============================================================================
// GuidedEdgeRefine: O(1)-radius separable box-guided edge-aware mask refinement
// ============================================================================

/// Fast `O(1)`-radius separable box-guided edge-aware mask refinement
/// (He, Sun & Tang guided filter on Rec.709 guidance luminance).
///
/// Executes on `256×256` tiles with an exact `2 * radius` image-clamped halo
/// and `f64` running sums (strictly FMA-free), so:
/// - Runtime per pixel is independent of `radius`.
/// - Peak scratch memory is bounded to `O((min(W, 256) + 4r) * (min(H, 256) + 4r))`
///   per worker instead of full-frame `O(W * H)`.
/// - Single-threaded and multi-threaded runs (and summarized vs unsummarized
///   runs) are 0-ULP bit-exact.
/// - Tiles whose `2 * radius` halo has constant sanitized mask value `u`
///   (including `0.0`) output `u` directly without running the filter.
/// - Guidance Rec.709 luminance is computed from finite-sanitized RGB
///   (`NaN`/`±Inf` mapped to `0.0`) and clamped to `[0.0, 1.0]` (HDR guide
///   highlights above `1.0` saturate to `1.0`).
/// - At image borders, box means are normalized over the valid in-bounds
///   (truncated) window pixels rather than replicating edge samples.
/// - `radius == 0` is a sanitize-only identity pass (`[+0.0, 1.0]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GuidedEdgeRefine {
    /// Box-filter radius in pixels (`0..=MAX_GUIDED_REFINE_RADIUS`).
    pub radius: u32,
    /// Variance regularization `eps` in `[MIN_GUIDED_REFINE_EPS, MAX_GUIDED_REFINE_EPS]`.
    pub eps: f32,
}

impl Default for GuidedEdgeRefine {
    fn default() -> Self {
        Self {
            radius: 8,
            eps: 1.0e-3,
        }
    }
}

struct GuidedScratch {
    i: Vec<f32>,
    p: Vec<f32>,
    h4: Vec<[f64; 4]>,
    ab: Vec<[f64; 2]>,
    hab: Vec<[f64; 2]>,
}

struct GuidedScratchDims {
    outer: usize,
    h4: usize,
    ab: usize,
    hab: usize,
    total_bytes: u64,
}

impl GuidedScratchDims {
    fn compute(width: u32, height: u32, radius: u32) -> ImgResult<Self> {
        if radius == 0 {
            return Ok(Self {
                outer: 0,
                h4: 0,
                ab: 0,
                hab: 0,
                total_bytes: 0,
            });
        }
        let r = radius as usize;
        let w = width as usize;
        let h = height as usize;
        let tw = w.min(MASK_SUMMARY_TILE_SIZE as usize);
        let th = h.min(MASK_SUMMARY_TILE_SIZE as usize);
        let mw = tw.saturating_add(2 * r).min(w);
        let mh = th.saturating_add(2 * r).min(h);
        let hw = tw.saturating_add(4 * r).min(w);
        let hh = th.saturating_add(4 * r).min(h);

        let outer = hw * hh;
        let h4 = mw * hh;
        let ab = mw * mh;
        let hab = tw * mh;

        let b_ip = checked_bytes(outer, 2 * core::mem::size_of::<f32>(), "guided_ip_bytes")?;
        let b_h4 = checked_bytes(h4, core::mem::size_of::<[f64; 4]>(), "guided_h4_bytes")?;
        let b_ab = checked_bytes(ab, core::mem::size_of::<[f64; 2]>(), "guided_ab_bytes")?;
        let b_hab = checked_bytes(hab, core::mem::size_of::<[f64; 2]>(), "guided_hab_bytes")?;
        let total_bytes = b_ip
            .checked_add(b_h4)
            .and_then(|s| s.checked_add(b_ab))
            .and_then(|s| s.checked_add(b_hab))
            .ok_or_else(|| ImgError::overflow("guided_scratch_bytes", Some(b_h4), None))?;
        Ok(Self {
            outer,
            h4,
            ab,
            hab,
            total_bytes,
        })
    }
}

impl GuidedScratch {
    fn new(dims: &GuidedScratchDims, budget: &ResourceBudget) -> ImgResult<Self> {
        let total = dims.total_bytes;
        Ok(Self {
            i: try_alloc_filled(dims.outer, 0.0, budget, total)?,
            p: try_alloc_filled(dims.outer, 0.0, budget, total)?,
            h4: try_alloc_filled(dims.h4, [0.0; 4], budget, total)?,
            ab: try_alloc_filled(dims.ab, [0.0; 2], budget, total)?,
            hab: try_alloc_filled(dims.hab, [0.0; 2], budget, total)?,
        })
    }
}

impl GuidedEdgeRefine {
    /// Validate `radius <= MAX_GUIDED_REFINE_RADIUS` and finite `eps`.
    pub fn validate(&self) -> ImgResult<()> {
        if self.radius > MAX_GUIDED_REFINE_RADIUS {
            return Err(ImgError::malformed_bounds(
                "guided_refine.radius exceeds MAX_GUIDED_REFINE_RADIUS",
                None,
                u64::from(MAX_GUIDED_REFINE_RADIUS),
                u64::from(self.radius),
            ));
        }
        check_scalar_range(
            self.eps,
            MIN_GUIDED_REFINE_EPS,
            MAX_GUIDED_REFINE_EPS,
            "guided_refine.eps",
        )
    }

    /// Exact symmetric halo radius in pixels (`2 * radius`).
    #[inline]
    pub const fn halo_radius(&self) -> u32 {
        self.radius.saturating_mul(2)
    }

    /// Exact per-worker scratch allocation in bytes for a `width × height` image.
    pub fn scratch_bytes_per_worker(&self, width: u32, height: u32) -> ImgResult<u64> {
        self.validate()?;
        let _ = checked_pixel_count(width, height)?;
        Ok(GuidedScratchDims::compute(width, height, self.radius)?.total_bytes)
    }

    /// Refine `mask` guided by linear-sRGB `guide` into a freshly allocated
    /// `width × height` buffer (single-threaded), enforcing `budget`.
    pub fn refine_rgba_f32(
        &self,
        width: u32,
        height: u32,
        guide: &[[f32; 4]],
        mask: &[f32],
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<f32>> {
        self.validate()?;
        let _ = budget.check_dimensions(width, height)?;
        let n = check_rgba_slice(width, height, guide.len(), "guided refine guide")?;
        let _ = check_mask_slice(width, height, mask.len(), "guided refine mask")?;
        let out_bytes = checked_bytes(n, core::mem::size_of::<f32>(), "guided_out_bytes")?;
        let rem = remaining_budget(budget, out_bytes)?;
        let dims = GuidedScratchDims::compute(width, height, self.radius)?;
        rem.check_alloc_bytes(dims.total_bytes)?;
        let mut out = try_alloc_filled(n, 0.0f32, budget, out_bytes)?;
        self.refine_rgba_f32_into(width, height, guide, mask, &mut out, &rem)?;
        Ok(out)
    }

    /// Refine `mask` guided by linear-sRGB `guide` into caller-provided `out`
    /// (single-threaded, `256×256` halo-tiled), enforcing `budget`.
    pub fn refine_rgba_f32_into(
        &self,
        width: u32,
        height: u32,
        guide: &[[f32; 4]],
        mask: &[f32],
        out: &mut [f32],
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        self.validate()?;
        let _ = budget.check_dimensions(width, height)?;
        let _ = check_rgba_slice(width, height, guide.len(), "guided refine guide")?;
        let _ = check_mask_slice(width, height, mask.len(), "guided refine mask")?;
        let _ = check_mask_slice(width, height, out.len(), "guided refine out")?;
        let dims = GuidedScratchDims::compute(width, height, self.radius)?;
        budget.check_alloc_bytes(dims.total_bytes)?;
        let mut scratch = GuidedScratch::new(&dims, budget)?;

        let ts = MASK_SUMMARY_TILE_SIZE;
        let cols = width.div_ceil(ts);
        let rows = height.div_ceil(ts);
        let halo = self.halo_radius();
        let w = width as usize;
        let h = height as usize;
        for ty in 0..rows {
            let y = ty * ts;
            let th = (height - y).min(ts);
            for tx in 0..cols {
                let x = tx * ts;
                let tw = (width - x).min(ts);
                let halo_x = x.saturating_sub(halo);
                let halo_y = y.saturating_sub(halo);
                let hx1 = x.saturating_add(tw).saturating_add(halo).min(width);
                let hy1 = y.saturating_add(th).saturating_add(halo).min(height);
                let rect = HaloTileRect {
                    tile: MaskTileRect {
                        tx,
                        ty,
                        x,
                        y,
                        width: tw,
                        height: th,
                    },
                    halo_x,
                    halo_y,
                    halo_width: hx1 - halo_x,
                    halo_height: hy1 - halo_y,
                };
                let start = (y as usize) * w + (x as usize);
                let mut tile = SparseTileMut {
                    inner: SparseTileMutInner::Strided {
                        buf: &mut out[start..],
                        stride: w,
                        width: tw as usize,
                        height: th as usize,
                    },
                };
                self.refine_tile_into(&mut scratch, (w, h), guide, mask, &rect, &mut tile);
            }
        }
        Ok(())
    }

    /// Refine `mask` guided by `guide` in parallel into a freshly allocated
    /// zero-initialized buffer, skipping `Empty` `2 * radius`-halo tiles in
    /// `O(1)` (zero compute and zero output copy) and filling `Uniform(u)`
    /// halo tiles directly.
    ///
    /// Output is 0-ULP bit-exact with [`Self::refine_rgba_f32`] whenever
    /// `summary` accurately classifies `mask`.
    pub fn refine_rgba_f32_sparse_parallel(
        &self,
        guide: &[[f32; 4]],
        mask: &[f32],
        summary: &MaskTileSummary,
        budget: &ResourceBudget,
        max_workers: Option<usize>,
    ) -> ImgResult<(Vec<f32>, SparseTileStats)> {
        self.validate()?;
        let _ = resolve_grade_workers(max_workers)?;
        let width = summary.width;
        let height = summary.height;
        let _ = budget.check_dimensions(width, height)?;
        let n = check_rgba_slice(width, height, guide.len(), "guided refine guide")?;
        let _ = check_mask_slice(width, height, mask.len(), "guided refine mask")?;
        let out_bytes = checked_bytes(n, core::mem::size_of::<f32>(), "guided_out_bytes")?;
        let rem = remaining_budget(budget, out_bytes)?;
        if self.has_partial_halo(summary) {
            let dims = GuidedScratchDims::compute(width, height, self.radius)?;
            rem.check_alloc_bytes(dims.total_bytes)?;
        }
        let mut out = try_alloc_filled(n, 0.0f32, budget, out_bytes)?;
        let stats = self.run_sparse_parallel(guide, mask, &mut out, summary, &rem, max_workers)?;
        Ok((out, stats))
    }

    /// Refine `mask` guided by `guide` in parallel into caller-provided `out`,
    /// zeroing `Empty` `2 * radius`-halo tiles, filling `Uniform(u)` halo tiles
    /// directly, and running the guided filter only on `Partial` halo tiles.
    pub fn refine_rgba_f32_sparse_into_parallel(
        &self,
        guide: &[[f32; 4]],
        mask: &[f32],
        out: &mut [f32],
        summary: &MaskTileSummary,
        budget: &ResourceBudget,
        max_workers: Option<usize>,
    ) -> ImgResult<SparseTileStats> {
        self.validate()?;
        let _ = resolve_grade_workers(max_workers)?;
        let width = summary.width;
        let height = summary.height;
        let _ = budget.check_dimensions(width, height)?;
        let _ = check_rgba_slice(width, height, guide.len(), "guided refine guide")?;
        let _ = check_mask_slice(width, height, mask.len(), "guided refine mask")?;
        let _ = check_mask_slice(width, height, out.len(), "guided refine out")?;

        let stats = self.run_sparse_parallel(guide, mask, out, summary, budget, max_workers)?;
        if stats.empty_tiles > 0 {
            let halo = self.halo_radius();
            let w = width as usize;
            for ty in 0..summary.rows {
                for tx in 0..summary.cols {
                    if summary.halo_coverage(tx, ty, halo) == Some(TileMaskCoverage::Empty)
                        && let Some(rect) = summary.tile_rect(tx, ty)
                    {
                        let x0 = rect.x as usize;
                        let tw = rect.width as usize;
                        for ly in 0..rect.height as usize {
                            let off = (rect.y as usize + ly) * w + x0;
                            out[off..off + tw].fill(0.0);
                        }
                    }
                }
            }
        }
        Ok(stats)
    }

    fn has_partial_halo(&self, summary: &MaskTileSummary) -> bool {
        if !matches!(summary.global_coverage, TileMaskCoverage::Partial) {
            return false;
        }
        // On a connected rectangular grid, a non-uniform summary with no
        // `Partial` tiles has at least one adjacent differing pair, so any
        // `halo > 0` (`r_tiles >= 1`) produces at least one `Partial` halo.
        summary.partial_tiles > 0 || self.halo_radius() > 0
    }

    fn run_sparse_parallel(
        &self,
        guide: &[[f32; 4]],
        mask: &[f32],
        out: &mut [f32],
        summary: &MaskTileSummary,
        budget: &ResourceBudget,
        max_workers: Option<usize>,
    ) -> ImgResult<SparseTileStats> {
        let halo = self.halo_radius();
        let has_partial = self.has_partial_halo(summary);
        let dims = if has_partial {
            GuidedScratchDims::compute(summary.width, summary.height, self.radius)?
        } else {
            GuidedScratchDims::compute(summary.width, summary.height, 0)?
        };
        let cfg = SparseHaloConfig {
            halo,
            max_workers,
            scratch_bytes_per_worker: dims.total_bytes,
        };
        let img_dims = (summary.width as usize, summary.height as usize);
        let dims_ref = &dims;
        try_for_each_sparse_halo_tile_with_scratch(
            summary,
            out,
            cfg,
            budget,
            || Ok(None::<GuidedScratch>),
            |scratch_opt, job, mut tile| {
                match job.coverage {
                    TileMaskCoverage::Empty => {}
                    TileMaskCoverage::Uniform(u) => {
                        for ly in 0..tile.height() {
                            tile.row_mut(ly).fill(u);
                        }
                    }
                    TileMaskCoverage::Partial => {
                        if scratch_opt.is_none() {
                            *scratch_opt = Some(GuidedScratch::new(dims_ref, budget)?);
                        }
                        if let Some(scratch) = scratch_opt.as_mut() {
                            self.refine_tile_into(
                                scratch, img_dims, guide, mask, &job.rect, &mut tile,
                            );
                        }
                    }
                }
                Ok(())
            },
        )
    }

    fn refine_tile_into(
        &self,
        scratch: &mut GuidedScratch,
        (w, h): (usize, usize),
        guide: &[[f32; 4]],
        mask: &[f32],
        rect: &HaloTileRect,
        tile_out: &mut SparseTileMut<'_, '_, f32>,
    ) {
        let x0 = rect.tile.x as usize;
        let y0 = rect.tile.y as usize;
        let tw = rect.tile.width as usize;
        let th = rect.tile.height as usize;
        let r = self.radius as usize;

        if r == 0 {
            for ly in 0..th {
                let src_row = &mask[(y0 + ly) * w + x0..(y0 + ly) * w + x0 + tw];
                let dst_row = tile_out.row_mut(ly);
                for (d, &m) in dst_row.iter_mut().zip(src_row.iter()) {
                    *d = sanitize_unit(m);
                }
            }
            return;
        }

        let x1 = x0 + tw;
        let y1 = y0 + th;
        let hx0 = rect.halo_x as usize;
        let hy0 = rect.halo_y as usize;
        let hw = rect.halo_width as usize;
        let hh = rect.halo_height as usize;
        let mx0 = x0.saturating_sub(r);
        let my0 = y0.saturating_sub(r);
        let mx1 = (x1 + r).min(w);
        let my1 = (y1 + r).min(h);
        let mw = mx1 - mx0;
        let mh = my1 - my0;

        // Pass 0: load sanitized mask over outer halo; short-circuit constant
        // halos so summarized and unsummarized runs stay 0-ULP identical.
        let mut p_min = 1.0f32;
        let mut p_max = 0.0f32;
        for ly in 0..hh {
            let src_row = &mask[(hy0 + ly) * w + hx0..(hy0 + ly) * w + hx0 + hw];
            let dst_row = &mut scratch.p[ly * hw..(ly + 1) * hw];
            for (d, &raw) in dst_row.iter_mut().zip(src_row.iter()) {
                let pv = sanitize_unit(raw);
                *d = pv;
                p_min = min2(p_min, pv);
                p_max = max2(p_max, pv);
            }
        }
        if p_min.to_bits() == p_max.to_bits() {
            for ly in 0..th {
                tile_out.row_mut(ly).fill(p_min);
            }
            return;
        }

        for ly in 0..hh {
            let src_row = &guide[(hy0 + ly) * w + hx0..(hy0 + ly) * w + hx0 + hw];
            let dst_row = &mut scratch.i[ly * hw..(ly + 1) * hw];
            for (d, &px) in dst_row.iter_mut().zip(src_row.iter()) {
                *d = clamp01_pos(sanitized_luma_nonneg(px));
            }
        }

        // Pass 1a: horizontal O(1) box mean of (I, p, I*I, I*p): hw×hh -> mw×hh.
        for ly in 0..hh {
            let row_i = &scratch.i[ly * hw..(ly + 1) * hw];
            let row_p = &scratch.p[ly * hw..(ly + 1) * hw];
            let row_out = &mut scratch.h4[ly * mw..(ly + 1) * mw];
            let mut lo = mx0.saturating_sub(r) - hx0;
            let mut hi = (mx0 + r).min(w - 1) - hx0;
            let mut s = [0.0f64; 4];
            for k in lo..=hi {
                let iv = f64::from(row_i[k]);
                let pv = f64::from(row_p[k]);
                s[0] += iv;
                s[1] += pv;
                s[2] += iv * iv;
                s[3] += iv * pv;
            }
            for (lx, out_slot) in row_out.iter_mut().enumerate() {
                let gx = mx0 + lx;
                let new_lo = gx.saturating_sub(r) - hx0;
                let new_hi = (gx + r).min(w - 1) - hx0;
                while hi < new_hi {
                    hi += 1;
                    let iv = f64::from(row_i[hi]);
                    let pv = f64::from(row_p[hi]);
                    s[0] += iv;
                    s[1] += pv;
                    s[2] += iv * iv;
                    s[3] += iv * pv;
                }
                while lo < new_lo {
                    let iv = f64::from(row_i[lo]);
                    let pv = f64::from(row_p[lo]);
                    s[0] -= iv;
                    s[1] -= pv;
                    s[2] -= iv * iv;
                    s[3] -= iv * pv;
                    lo += 1;
                }
                let inv = 1.0 / ((hi - lo + 1) as f64);
                *out_slot = [s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv];
            }
        }

        // Pass 1b: vertical O(1) box mean -> linear coefficients (a, b): mw×hh -> mw×mh.
        let eps = f64::from(self.eps);
        let mut sums4 = [[0.0f64; 4]; GUIDED_VERT_STRIPE];
        let mut cx = 0usize;
        while cx < mw {
            let cw = (mw - cx).min(GUIDED_VERT_STRIPE);
            let acc = &mut sums4[..cw];
            acc.fill([0.0; 4]);
            let mut lo = my0.saturating_sub(r) - hy0;
            let mut hi = (my0 + r).min(h - 1) - hy0;
            for k in lo..=hi {
                let row = &scratch.h4[k * mw + cx..k * mw + cx + cw];
                for (a, v) in acc.iter_mut().zip(row.iter()) {
                    a[0] += v[0];
                    a[1] += v[1];
                    a[2] += v[2];
                    a[3] += v[3];
                }
            }
            for ly in 0..mh {
                let gy = my0 + ly;
                let new_lo = gy.saturating_sub(r) - hy0;
                let new_hi = (gy + r).min(h - 1) - hy0;
                while hi < new_hi {
                    hi += 1;
                    let row = &scratch.h4[hi * mw + cx..hi * mw + cx + cw];
                    for (a, v) in acc.iter_mut().zip(row.iter()) {
                        a[0] += v[0];
                        a[1] += v[1];
                        a[2] += v[2];
                        a[3] += v[3];
                    }
                }
                while lo < new_lo {
                    let row = &scratch.h4[lo * mw + cx..lo * mw + cx + cw];
                    for (a, v) in acc.iter_mut().zip(row.iter()) {
                        a[0] -= v[0];
                        a[1] -= v[1];
                        a[2] -= v[2];
                        a[3] -= v[3];
                    }
                    lo += 1;
                }
                let inv = 1.0 / ((hi - lo + 1) as f64);
                let out_row = &mut scratch.ab[ly * mw + cx..ly * mw + cx + cw];
                for (dst, s) in out_row.iter_mut().zip(acc.iter()) {
                    let mean_i = s[0] * inv;
                    let mean_p = s[1] * inv;
                    let mean_ii = s[2] * inv;
                    let mean_ip = s[3] * inv;
                    let var_raw = mean_ii - mean_i * mean_i;
                    let var_i = if var_raw > 0.0 { var_raw } else { 0.0 };
                    let cov_ip = mean_ip - mean_i * mean_p;
                    let a = cov_ip / (var_i + eps);
                    let b = mean_p - a * mean_i;
                    *dst = [a, b];
                }
            }
            cx += cw;
        }

        // Pass 2a: horizontal O(1) box mean of (a, b): mw×mh -> tw×mh.
        for ly in 0..mh {
            let row_ab = &scratch.ab[ly * mw..(ly + 1) * mw];
            let row_out = &mut scratch.hab[ly * tw..(ly + 1) * tw];
            let mut lo = x0.saturating_sub(r) - mx0;
            let mut hi = (x0 + r).min(w - 1) - mx0;
            let mut sa = 0.0f64;
            let mut sb = 0.0f64;
            for v in &row_ab[lo..=hi] {
                sa += v[0];
                sb += v[1];
            }
            for (lx, out_slot) in row_out.iter_mut().enumerate() {
                let gx = x0 + lx;
                let new_lo = gx.saturating_sub(r) - mx0;
                let new_hi = (gx + r).min(w - 1) - mx0;
                while hi < new_hi {
                    hi += 1;
                    sa += row_ab[hi][0];
                    sb += row_ab[hi][1];
                }
                while lo < new_lo {
                    sa -= row_ab[lo][0];
                    sb -= row_ab[lo][1];
                    lo += 1;
                }
                let inv = 1.0 / ((hi - lo + 1) as f64);
                *out_slot = [sa * inv, sb * inv];
            }
        }

        // Pass 2b: vertical O(1) box mean of (a, b) + apply `q = mean_a * I + mean_b`.
        let mut sums2 = [[0.0f64; 2]; GUIDED_VERT_STRIPE];
        let mut cx = 0usize;
        while cx < tw {
            let cw = (tw - cx).min(GUIDED_VERT_STRIPE);
            let acc = &mut sums2[..cw];
            acc.fill([0.0; 2]);
            let mut lo = y0.saturating_sub(r) - my0;
            let mut hi = (y0 + r).min(h - 1) - my0;
            for k in lo..=hi {
                let row = &scratch.hab[k * tw + cx..k * tw + cx + cw];
                for (a, v) in acc.iter_mut().zip(row.iter()) {
                    a[0] += v[0];
                    a[1] += v[1];
                }
            }
            for ly in 0..th {
                let gy = y0 + ly;
                let new_lo = gy.saturating_sub(r) - my0;
                let new_hi = (gy + r).min(h - 1) - my0;
                while hi < new_hi {
                    hi += 1;
                    let row = &scratch.hab[hi * tw + cx..hi * tw + cx + cw];
                    for (a, v) in acc.iter_mut().zip(row.iter()) {
                        a[0] += v[0];
                        a[1] += v[1];
                    }
                }
                while lo < new_lo {
                    let row = &scratch.hab[lo * tw + cx..lo * tw + cx + cw];
                    for (a, v) in acc.iter_mut().zip(row.iter()) {
                        a[0] -= v[0];
                        a[1] -= v[1];
                    }
                    lo += 1;
                }
                let inv = 1.0 / ((hi - lo + 1) as f64);
                let i_off = (gy - hy0) * hw + (x0 - hx0) + cx;
                let i_row = &scratch.i[i_off..i_off + cw];
                let out_row = &mut tile_out.row_mut(ly)[cx..cx + cw];
                for ((dst, s), &iv) in out_row.iter_mut().zip(acc.iter()).zip(i_row.iter()) {
                    let mean_a = s[0] * inv;
                    let mean_b = s[1] * inv;
                    let q = (mean_a * f64::from(iv) + mean_b) as f32;
                    *dst = clamp01_pos(q);
                }
            }
            cx += cw;
        }
    }
}
