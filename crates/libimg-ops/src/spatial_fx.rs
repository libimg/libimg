//! Pure-image, zero-unsafe edge-aware and classical spatial filter primitives
//! executed over halo-padded `256×256` tiles with capped `std::thread::scope`
//! parallelism (`<= MAX_GRADE_WORKERS = 12`) and optional
//! [`MaskTileSummary`] active-tile skipping.
//!
//! Provides eight orthogonal mathematical primitives — [`GuidedFilter`] (with
//! [`GuidedSeparation`] base/detail decomposition), [`BilateralFilter`],
//! 2–3 band Difference-of-Gaussians [`BandpassDetail`], [`UnsharpMask`],
//! [`HighPass`], [`MedianFilter`], [`MotionBlur`], and [`RadialBlur`] — plus
//! the unified [`SpatialFx`] enum, [`SpatialFxOptions`], and
//! [`SpatialFxKernels`] hook so `libimg-hal` can plug in strictly FMA-free,
//! 0-ULP `libimg-simd` row kernels without introducing a `libimg-simd`
//! dependency in `libimg-ops`.
//!
//! # Sanitization, border & alpha contract
//! - **RGB sanitization:** Non-finite samples (`NaN`, `±Inf`) and `-0.0` map to
//!   `+0.0`; finite samples clamp to `[-MAX_SPATIAL_SAMPLE, MAX_SPATIAL_SAMPLE]`
//!   (`±65,504.0`, matching IEEE-754 `f16` max) so sums and squared moments
//!   never overflow `f32` or `f64`.
//! - **Borders:** All eight primitives clamp out-of-bounds coordinates to
//!   `[0, width - 1] × [0, height - 1]` (edge replication, zero wrap bleed).
//! - **Alpha:** [`GuidedFilter`], [`BilateralFilter`], [`BandpassDetail`],
//!   [`UnsharpMask`], [`HighPass`], and [`MedianFilter`] preserve source alpha
//!   bit-identically. Resampling blurs ([`MotionBlur`] and [`RadialBlur`])
//!   sanitize sampled alpha into `[+0.0, 1.0]` and clamp the averaged alpha to
//!   `[+0.0, 1.0]`.
//! - **FMA-free determinism:** All arithmetic uses separate multiply and
//!   add/subtract (no `mul_add`), and every active `256×256` tile computes its
//!   own fixed-grid halo independently. Single-threaded, multi-threaded, and
//!   mask-sparse runs are therefore 0-ULP bit-identical on all active tiles.
//! - **Mask-sparse skipping:** When [`SpatialFxOptions::mask_summary`] is
//!   provided, output tiles classified as [`TileMaskCoverage::Empty`] are
//!   skipped in `O(1)` (left untouched by `*_into` entry points, or copied
//!   verbatim from `src` by allocating entry points), while active tiles read
//!   their full clamped halo from `src`.

use core::f32::consts::PI;

use libimg_core::{ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::grade::{
    LUMA_B, LUMA_G, LUMA_R, check_scalar_range, clamp01_pos, fast_exp2, resolve_grade_workers,
    sanitize_unit,
};
use crate::lut::clamp_finite;
use crate::mask::{
    HaloTileJob, MASK_SUMMARY_TILE_SIZE, MaskTileSummary, SparseHaloConfig, SparseTileMut,
    SparseTileStats, TileMaskCoverage, checked_bytes, for_each_sparse_tile_strip_parallel,
    remaining_budget, try_alloc_cap, try_alloc_filled, try_for_each_sparse_halo_tile_with_scratch,
};
use crate::spatial::gaussian_kernel_1d;
use crate::{OpKind, check_rgba_slice};

/// Maximum finite RGB sample magnitude retained during spatial filtering
/// (`65,504.0`, matching IEEE-754 `f16` max; guarantees overflow-free sums and
/// squared moments in both `f32` and `f64`).
pub const MAX_SPATIAL_SAMPLE: f32 = 65_504.0;
/// Maximum box-filter radius in pixels for [`GuidedFilter`].
pub const MAX_GUIDED_FILTER_RADIUS: u32 = 128;
/// Minimum variance regularization `eps` for [`GuidedFilter`].
pub const MIN_GUIDED_FILTER_EPS: f32 = 1.0e-8;
/// Maximum variance regularization `eps` for [`GuidedFilter`].
pub const MAX_GUIDED_FILTER_EPS: f32 = 1.0e4;
/// Maximum neighborhood radius in pixels for [`BilateralFilter`].
pub const MAX_BILATERAL_RADIUS: u32 = 16;
/// Maximum Gaussian `sigma` (in pixels) for [`BilateralFilter::sigma_spatial`],
/// [`BandpassDetail`], [`UnsharpMask::radius`], and [`HighPass::radius`].
pub const MAX_SPATIAL_SIGMA: f32 = 64.0;
/// Maximum RGB range `sigma` for [`BilateralFilter::sigma_range`].
pub const MAX_BILATERAL_SIGMA_RANGE: f32 = 64.0;
/// Maximum absolute detail gain / amount / contrast magnitude for
/// [`GuidedFilter::detail_gain`], [`BandpassDetail`], [`UnsharpMask::amount`],
/// and [`HighPass::contrast`].
pub const MAX_SPATIAL_DETAIL_GAIN: f32 = 8.0;
/// Maximum base contrast multiplier for [`BandpassDetail::contrast`].
pub const MAX_BANDPASS_CONTRAST: f32 = 4.0;
/// Maximum neighborhood radius in pixels for [`MedianFilter`] (`15×15` window).
pub const MAX_MEDIAN_RADIUS: u32 = 7;
/// Maximum absolute angle in radians for [`MotionBlur::angle_rad`].
pub const MAX_BLUR_ANGLE_RAD: f32 = 1.0e4;
/// Maximum blur stroke length in pixels for [`MotionBlur::distance`].
pub const MAX_MOTION_BLUR_DISTANCE: f32 = 256.0;
/// Maximum absolute normalized center coordinate for [`RadialBlur::center`].
pub const MAX_RADIAL_CENTER: f32 = 4.0;
/// Maximum radial zoom strength for [`RadialBlur::zoom`].
pub const MAX_RADIAL_ZOOM: f32 = 1.0;
/// Maximum absolute radial spin angle in radians for [`RadialBlur::spin_rad`].
pub const MAX_RADIAL_SPIN_RAD: f32 = PI;
/// Maximum sample count for [`RadialBlur::steps`].
pub const MAX_RADIAL_BLUR_STEPS: u32 = 128;

const MAX_GAUSS_HALF_TAPS: usize = 65;
const MAX_MEDIAN_WINDOW: usize =
    (2 * MAX_MEDIAN_RADIUS as usize + 1) * (2 * MAX_MEDIAN_RADIUS as usize + 1);
const MAX_MOTION_SAMPLES: usize = MAX_MOTION_BLUR_DISTANCE as usize + 1;
const MAX_BILATERAL_TAPS: usize =
    (2 * MAX_BILATERAL_RADIUS as usize + 1) * (2 * MAX_BILATERAL_RADIUS as usize + 1);
// Keeps `d2 * neg_k` strictly finite in `f32` for opposing `±MAX_SPATIAL_SAMPLE`
// pixels (`max d2 = 3 * (2 * 65504)^2 ≈ 5.15e10`, `5.15e10 * 1e26 < f32::MAX`).
const BILATERAL_MIN_NEG_LOG2_SCALE: f64 = -1.0e26;
const BILATERAL_EXP2_CUTOFF: f64 = -151.0;
const BILATERAL_MAX_D2_CAP: f32 = 1.0e12;
const HIGH_PASS_NEUTRAL: f32 = 0.5;

// ============================================================================
// Pure-image parameter structs
// ============================================================================

/// Fast `O(1)`-radius separable box-guided image filter (He, Sun & Tang) using
/// Rec.709 luminance guidance and clamped-border (`BorderMode::Clamp`) windows.
///
/// Computes the edge-preserving linear model `base_c = mean(a_c) * I + mean(b_c)`
/// per RGB channel using tile-shifted `f64` running sums (zero catastrophic
/// cancellation on constant or near-constant HDR patches) and outputs:
/// `out_c = base_c + detail_gain * (src_c - base_c)`.
///
/// - `detail_gain == 0.0` (default) outputs the smoothed `base` image.
/// - `detail_gain == 1.0` or `radius == 0` is a sanitize-only identity pass.
/// - Unlike [`crate::GuidedEdgeRefine`], guidance luminance is **not** clamped
///   to `[0, 1]`; it preserves the full sanitized HDR range
///   `[-MAX_SPATIAL_SAMPLE, MAX_SPATIAL_SAMPLE]`, and borders replicate edge
///   pixels over a constant `(2 * radius + 1)^2` window.
/// - Use [`Self::separate_rgba_f32`] or [`Self::separate_with_guide_rgba_f32`]
///   to obtain both `base` and `detail = sanitized_src - base`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GuidedFilter {
    /// Box-filter radius in pixels (`0..=MAX_GUIDED_FILTER_RADIUS`).
    pub radius: u32,
    /// Variance regularization `eps` in
    /// `[MIN_GUIDED_FILTER_EPS, MAX_GUIDED_FILTER_EPS]`.
    pub eps: f32,
    /// Detail recombination gain in
    /// `[-MAX_SPATIAL_DETAIL_GAIN, MAX_SPATIAL_DETAIL_GAIN]` (`0.0` = `base`).
    pub detail_gain: f32,
}

impl Default for GuidedFilter {
    fn default() -> Self {
        Self {
            radius: 8,
            eps: 1.0e-3,
            detail_gain: 0.0,
        }
    }
}

/// Base/detail decomposition produced by [`GuidedFilter::separate_rgba_f32`]
/// and [`GuidedFilter::separate_with_guide_rgba_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct GuidedSeparation {
    /// Edge-preserving smoothed base layer (source alpha preserved).
    pub base: Vec<[f32; 4]>,
    /// Residual detail layer `sanitized_src.rgb - base.rgb` (source alpha
    /// preserved; `[0, 0, 0, src.a]` on skipped `Empty` mask tiles).
    pub detail: Vec<[f32; 4]>,
    /// Tile-execution statistics from the guided base pass.
    pub stats: SparseTileStats,
}

/// Tiled edge-preserving spatial + RGB-range bilateral filter.
///
/// For each pixel `p`, averages clamped-border neighbors `q` in
/// `[-radius, radius]^2` weighted by:
/// `w = exp(-(dx^2 + dy^2) / (2 * sigma_spatial^2)) * exp(-||q - p||_2^2 / (2 * sigma_range^2))`,
/// using the shared FMA-free polynomial `exp2` (max relative error `< 1e-7`).
/// `radius == 0`, `sigma_spatial == 0.0`, or `sigma_range == 0.0` selects the
/// sanitize-only identity fast path.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BilateralFilter {
    /// Square neighborhood radius in pixels (`0..=MAX_BILATERAL_RADIUS`).
    pub radius: u32,
    /// Spatial Gaussian standard deviation in pixels (`[0.0, MAX_SPATIAL_SIGMA]`).
    pub sigma_spatial: f32,
    /// Euclidean RGB range standard deviation (`[0.0, MAX_BILATERAL_SIGMA_RANGE]`).
    pub sigma_range: f32,
}

impl Default for BilateralFilter {
    fn default() -> Self {
        Self {
            radius: 4,
            sigma_spatial: 2.0,
            sigma_range: 0.1,
        }
    }
}

/// 2–3 band Difference-of-Gaussians (DoG) multiscale detail and base-contrast
/// shaping primitive.
///
/// Given sanitized `src` and separable Gaussian blurs `g1 = G(src, sigma_fine)`
/// (or `src` when `0`), `g2 = G(src, sigma_mid)` (or `g1` when `0`), and
/// `g3 = G(src, sigma_coarse)` (or `g2` when `0`, selecting 2-band mode):
/// - `b_fine = src - g1`
/// - `b_mid = g1 - g2`
/// - `b_coarse = g2 - g3`
/// - `base = g3`
/// - `out = pivot + (base - pivot) * contrast + gain_fine * b_fine + gain_mid * b_mid + gain_coarse * b_coarse`
///
/// Active (strictly positive) sigmas must be non-decreasing. When all gains
/// equal `1.0` and `contrast == 1.0`, the telescoping sum reduces to a
/// sanitize-only identity fast path.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BandpassDetail {
    /// Fine Gaussian `sigma` in pixels (`[0.0, MAX_SPATIAL_SIGMA]`).
    pub sigma_fine: f32,
    /// Mid Gaussian `sigma` in pixels (`0.0` or `[sigma_fine, MAX_SPATIAL_SIGMA]`).
    pub sigma_mid: f32,
    /// Coarse Gaussian `sigma` in pixels (`0.0` for 2-band mode, or
    /// `[max(sigma_fine, sigma_mid), MAX_SPATIAL_SIGMA]` for 3-band mode).
    pub sigma_coarse: f32,
    /// Multiplier for `b_fine` in `[-MAX_SPATIAL_DETAIL_GAIN, MAX_SPATIAL_DETAIL_GAIN]`.
    pub gain_fine: f32,
    /// Multiplier for `b_mid` in `[-MAX_SPATIAL_DETAIL_GAIN, MAX_SPATIAL_DETAIL_GAIN]`.
    pub gain_mid: f32,
    /// Multiplier for `b_coarse` in `[-MAX_SPATIAL_DETAIL_GAIN, MAX_SPATIAL_DETAIL_GAIN]`.
    pub gain_coarse: f32,
    /// Linear contrast multiplier applied to `base` around `pivot`
    /// (`[0.0, MAX_BANDPASS_CONTRAST]`, default `1.0`).
    pub contrast: f32,
    /// Base contrast pivot in `[0.0, 1.0]` (default `0.5`).
    pub pivot: f32,
}

impl Default for BandpassDetail {
    fn default() -> Self {
        Self {
            sigma_fine: 1.0,
            sigma_mid: 4.0,
            sigma_coarse: 0.0,
            gain_fine: 1.0,
            gain_mid: 1.0,
            gain_coarse: 1.0,
            contrast: 1.0,
            pivot: 0.5,
        }
    }
}

/// Separable Gaussian unsharp mask with a `C0`-continuous soft-threshold
/// deadzone.
///
/// For each sanitized RGB channel `s` and clamped-border Gaussian blur `b`
/// (using [`gaussian_kernel_1d`]`(radius)`):
/// - `diff = s - b`
/// - if `|diff| <= threshold`: `out = s`
/// - else: `out = s + amount * sign(diff) * (|diff| - threshold)`
///
/// Positive `amount` sharpens; negative `amount` softens; `radius == 0.0` or
/// `amount == 0.0` selects the sanitize-only identity fast path.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UnsharpMask {
    /// Gaussian `sigma` in pixels (`[0.0, MAX_SPATIAL_SIGMA]`).
    pub radius: f32,
    /// Sharpening amount in `[-MAX_SPATIAL_DETAIL_GAIN, MAX_SPATIAL_DETAIL_GAIN]`.
    pub amount: f32,
    /// Non-negative soft-threshold deadzone in `[0.0, MAX_SPATIAL_SAMPLE]`.
    pub threshold: f32,
}

impl Default for UnsharpMask {
    fn default() -> Self {
        Self {
            radius: 1.0,
            amount: 1.0,
            threshold: 0.0,
        }
    }
}

/// Separable Gaussian high-pass filter centered at neutral gray `0.5`.
///
/// Outputs `clamp(0.5 + contrast * (s - blur), 0.0, 1.0)` per RGB channel and
/// preserves source alpha bit-identically. When `radius == 0.0` or
/// `contrast == 0.0`, outputs `[0.5, 0.5, 0.5, src.a]` directly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HighPass {
    /// Gaussian `sigma` in pixels (`[0.0, MAX_SPATIAL_SIGMA]`).
    pub radius: f32,
    /// High-frequency contrast scale in `[0.0, MAX_SPATIAL_DETAIL_GAIN]`.
    pub contrast: f32,
}

impl Default for HighPass {
    fn default() -> Self {
        Self {
            radius: 3.0,
            contrast: 1.0,
        }
    }
}

/// Exact per-channel RGB median filter over a `(2 * radius + 1)^2`
/// clamped-border window (source alpha preserved bit-identically).
///
/// - `radius == 0`: sanitize-only identity fast path.
/// - `radius == 1` (`3×3`): exact 19-comparator sorting network (dispatched via
///   [`SpatialFxKernels::median3x3_row`]).
/// - `radius == 2` (`5×5`): exact branchless forgetful-selection network.
/// - `radius in 3..=MAX_MEDIAN_RADIUS`: exact stack-buffered selection
///   (`select_nth_unstable_by(f32::total_cmp)`), zero per-pixel heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct MedianFilter {
    /// Square neighborhood radius in pixels (`0..=MAX_MEDIAN_RADIUS`).
    pub radius: u32,
}

impl Default for MedianFilter {
    fn default() -> Self {
        Self { radius: 1 }
    }
}

/// Symmetric directional linear motion blur with clamped-border bilinear
/// sampling over a stroke of total length `distance` along `angle_rad`.
///
/// For `distance > 0.0`, samples `2 * ceil(0.5 * distance) + 1` evenly spaced
/// points spanning `[-distance / 2, +distance / 2]` (spacing `<= 1 px`, always
/// including the exact center and both endpoints). `distance == 0.0` is a
/// sanitize-only identity fast path (RGB clamped to `±MAX_SPATIAL_SAMPLE`,
/// alpha sanitized to `[+0.0, 1.0]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MotionBlur {
    /// Stroke angle in radians (`[-MAX_BLUR_ANGLE_RAD, MAX_BLUR_ANGLE_RAD]`).
    pub angle_rad: f32,
    /// Total stroke length in pixels (`[0.0, MAX_MOTION_BLUR_DISTANCE]`).
    pub distance: f32,
}

impl Default for MotionBlur {
    fn default() -> Self {
        Self {
            angle_rad: 0.0,
            distance: 8.0,
        }
    }
}

/// Symmetric radial zoom and/or spin blur around a normalized `center` with
/// clamped-border bilinear sampling.
///
/// Pixel centers `(x + 0.5, y + 0.5)` are measured relative to
/// `(center[0] * width, center[1] * height)`. For `k in 0..steps` with
/// `u = k / (steps - 1) - 0.5` in `[-0.5, 0.5]`, each sample applies scale
/// `1.0 + u * zoom` and rotation `u * spin_rad`. `steps == 1` or
/// `zoom == 0.0 && spin_rad == 0.0` is a sanitize-only identity fast path.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RadialBlur {
    /// Normalized center `[cx, cy]` (each in `[-MAX_RADIAL_CENTER, MAX_RADIAL_CENTER]`).
    pub center: [f32; 2],
    /// Symmetric radial zoom span in `[0.0, MAX_RADIAL_ZOOM]`.
    pub zoom: f32,
    /// Symmetric rotational spin span in radians
    /// (`[-MAX_RADIAL_SPIN_RAD, MAX_RADIAL_SPIN_RAD]`).
    pub spin_rad: f32,
    /// Number of evenly spaced samples (`1..=MAX_RADIAL_BLUR_STEPS`).
    pub steps: u32,
}

impl Default for RadialBlur {
    fn default() -> Self {
        Self {
            center: [0.5, 0.5],
            zoom: 0.0,
            spin_rad: 0.0,
            steps: 16,
        }
    }
}

/// Unified tagged enum of all eight M26 pure-image spatial primitives.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "spatial_fx", rename_all = "snake_case")]
pub enum SpatialFx {
    /// Self-guided [`GuidedFilter`] (use [`GuidedFilter::apply_with_guide_rgba_f32`]
    /// for a separate guidance image).
    Guided(GuidedFilter),
    /// Edge-preserving [`BilateralFilter`].
    Bilateral(BilateralFilter),
    /// 2–3 band DoG [`BandpassDetail`].
    Bandpass(BandpassDetail),
    /// Soft-thresholded [`UnsharpMask`].
    UnsharpMask(UnsharpMask),
    /// Neutral-gray `0.5` [`HighPass`].
    HighPass(HighPass),
    /// Exact [`MedianFilter`].
    Median(MedianFilter),
    /// Directional [`MotionBlur`].
    MotionBlur(MotionBlur),
    /// Zoom/spin [`RadialBlur`].
    RadialBlur(RadialBlur),
}

/// Execution options for `256×256` halo-tiled spatial filter dispatch.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpatialFxOptions<'a> {
    /// Worker-thread limit (`None` = [`crate::default_grade_workers`],
    /// `Some(0)` returns an error, values `> MAX_GRADE_WORKERS` clamp to `12`).
    pub max_workers: Option<usize>,
    /// Optional `256×256` output-tile mask summary; `Empty` tiles are skipped
    /// in `O(1)`.
    pub mask_summary: Option<&'a MaskTileSummary>,
}

impl<'a> SpatialFxOptions<'a> {
    /// Single-threaded dense execution.
    #[inline]
    pub const fn sequential() -> Self {
        Self {
            max_workers: Some(1),
            mask_summary: None,
        }
    }

    /// Parallel dense execution with up to `max_workers` (capped at `12`).
    #[inline]
    pub const fn parallel(max_workers: Option<usize>) -> Self {
        Self {
            max_workers,
            mask_summary: None,
        }
    }

    /// Attach an output-tile [`MaskTileSummary`] for `O(1)` `Empty`-tile skipping.
    #[inline]
    pub const fn with_mask_summary(mut self, summary: &'a MaskTileSummary) -> Self {
        self.mask_summary = Some(summary);
        self
    }
}

/// Function-pointer table of strictly FMA-free row kernels used by
/// [`apply_spatial_fx_rgba_f32_with_kernels`] and
/// [`apply_spatial_fx_rgba_f32_into_with_kernels`].
///
/// Defaults to safe scalar implementations; `libimg-hal` supplies
/// `libimg-simd`'s 0-ULP bit-exact AVX2/NEON/`simd128` kernels when SIMD is
/// enabled.
#[derive(Clone, Copy)]
pub struct SpatialFxKernels {
    /// Symmetric-odd horizontal convolution over a pre-padded row.
    pub convolve_sym_h: ConvolveSymHFn,
    /// Symmetric-odd vertical convolution over `2 * r + 1` strided rows.
    pub convolve_sym_v: ConvolveSymVFn,
    /// Exact `3×3` RGB median over three pre-padded rows, preserving center alpha.
    pub median3x3_row: Median3x3RowFn,
}

/// Row-kernel signature for symmetric-odd horizontal `RGBA_F32` convolution.
pub type ConvolveSymHFn = fn(&[[f32; 4]], &mut [[f32; 4]], &[f32]);
/// Row-kernel signature for symmetric-odd vertical `RGBA_F32` convolution.
pub type ConvolveSymVFn = fn(&[[f32; 4]], usize, &mut [[f32; 4]], &[f32]);
/// Row-kernel signature for exact `3×3` RGB median over three pre-padded rows.
pub type Median3x3RowFn = fn(&[[f32; 4]], &[[f32; 4]], &[[f32; 4]], &mut [[f32; 4]]);

impl SpatialFxKernels {
    /// Safe, strictly FMA-free scalar row kernels.
    pub const SAFE: Self = Self {
        convolve_sym_h: convolve_sym_h_rgba_f32_safe,
        convolve_sym_v: convolve_sym_v_rgba_f32_safe,
        median3x3_row: median3x3_row_rgba_f32_safe,
    };
}

impl Default for SpatialFxKernels {
    fn default() -> Self {
        Self::SAFE
    }
}

impl core::fmt::Debug for SpatialFxKernels {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SpatialFxKernels").finish_non_exhaustive()
    }
}

// ============================================================================
// Validation, metadata & convenience methods
// ============================================================================

/// Return the Gaussian support radius in pixels matching
/// [`gaussian_kernel_1d`]`(sigma).len() / 2` (`0` or `1..=64`).
#[inline]
pub fn gaussian_support_radius(sigma: f32) -> u32 {
    if !sigma.is_finite() || sigma <= 0.0 {
        return 0;
    }
    let denom = 2.0 * sigma * sigma;
    if !denom.is_finite() || denom <= 0.0 {
        return 0;
    }
    (sigma * 3.0).ceil().clamp(1.0, 64.0) as u32
}

/// Sanitize a single spatial-filter RGB sample: `NaN`, `±Inf`, and `-0.0` map
/// to `+0.0`; finite values clamp to `[-MAX_SPATIAL_SAMPLE, MAX_SPATIAL_SAMPLE]`.
#[inline(always)]
pub fn sanitize_spatial_sample(v: f32) -> f32 {
    let abs_bits = v.to_bits() & 0x7fff_ffff;
    if abs_bits == 0 || abs_bits > 0x7f7f_ffff {
        0.0
    } else {
        v.clamp(-MAX_SPATIAL_SAMPLE, MAX_SPATIAL_SAMPLE)
    }
}

impl GuidedFilter {
    /// Validate `radius`, `eps`, and `detail_gain`.
    pub fn validate(&self) -> ImgResult<()> {
        if self.radius > MAX_GUIDED_FILTER_RADIUS {
            return Err(ImgError::malformed_bounds(
                "guided filter radius exceeds MAX_GUIDED_FILTER_RADIUS",
                None,
                u64::from(MAX_GUIDED_FILTER_RADIUS),
                u64::from(self.radius),
            ));
        }
        check_scalar_range(
            self.eps,
            MIN_GUIDED_FILTER_EPS,
            MAX_GUIDED_FILTER_EPS,
            "guided filter eps",
        )?;
        check_scalar_range(
            self.detail_gain,
            -MAX_SPATIAL_DETAIL_GAIN,
            MAX_SPATIAL_DETAIL_GAIN,
            "guided filter detail_gain",
        )
    }

    /// Returns `true` when this filter reduces to a sanitize-only identity pass.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.radius == 0 || self.detail_gain == 1.0
    }

    /// Symmetric pixel halo radius (`2 * radius`, or `0` when identity).
    #[inline]
    pub const fn halo_radius(&self) -> u32 {
        if self.is_identity() {
            0
        } else {
            self.radius.saturating_mul(2)
        }
    }

    /// Apply self-guided filtering into a newly allocated buffer.
    pub fn apply_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        self.apply_with_guide_rgba_f32(dims, src, None, options, budget)
    }

    /// Apply self-guided (`guide = None`) or joint-guided (`guide = Some`)
    /// filtering into a newly allocated buffer.
    pub fn apply_with_guide_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        guide: Option<&[[f32; 4]]>,
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        self.validate()?;
        let n = validate_common(dims, src, options, budget)?;
        if let Some(g) = guide {
            let _ = check_rgba_slice(dims.0, dims.1, g.len(), "guided filter guide")?;
        }
        alloc_and_run(dims, src, n, options, budget, |out, rem| {
            run_guided_into(*self, dims, src, guide.unwrap_or(src), out, options, rem)
        })
    }

    /// Apply self-guided (`guide = None`) or joint-guided (`guide = Some`)
    /// filtering into caller-provided `out` (leaving `Empty` mask tiles untouched).
    pub fn apply_with_guide_into(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        guide: Option<&[[f32; 4]]>,
        out: &mut [[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<SparseTileStats> {
        self.validate()?;
        let _ = validate_common(dims, src, options, budget)?;
        let _ = check_rgba_slice(dims.0, dims.1, out.len(), "guided filter out")?;
        if let Some(g) = guide {
            let _ = check_rgba_slice(dims.0, dims.1, g.len(), "guided filter guide")?;
        }
        run_guided_into(*self, dims, src, guide.unwrap_or(src), out, options, budget)
    }

    /// Separate `src` into self-guided `base` and `detail = sanitized_src - base`.
    pub fn separate_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<GuidedSeparation> {
        self.separate_with_guide_rgba_f32(dims, src, None, options, budget)
    }

    /// Separate `src` into `base` and `detail = sanitized_src - base` using
    /// optional external `guide` (ignores `self.detail_gain` after validating it).
    pub fn separate_with_guide_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        guide: Option<&[[f32; 4]]>,
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<GuidedSeparation> {
        self.validate()?;
        let n = validate_common(dims, src, options, budget)?;
        if let Some(g) = guide {
            let _ = check_rgba_slice(dims.0, dims.1, g.len(), "guided filter guide")?;
        }
        let buf_bytes = checked_bytes(n, core::mem::size_of::<[f32; 4]>(), "guided_sep_bytes")?;
        let pair_bytes = buf_bytes
            .checked_mul(2)
            .ok_or_else(|| ImgError::overflow("guided_sep_pair_bytes", Some(buf_bytes), Some(2)))?;
        let rem = remaining_budget(budget, pair_bytes)?;
        let mut base = try_alloc_filled(n, [0.0; 4], budget, pair_bytes)?;
        let mut detail = try_alloc_filled(n, [0.0; 4], budget, pair_bytes)?;

        let base_filter = Self {
            radius: self.radius,
            eps: self.eps,
            detail_gain: 0.0,
        };
        let stats = run_guided_into(
            base_filter,
            dims,
            src,
            guide.unwrap_or(src),
            &mut base,
            options,
            &rem,
        )?;
        let w = dims.0 as usize;
        if let Some(summary) = options.mask_summary {
            if stats.empty_tiles > 0 {
                copy_empty_tiles(src, &mut base, summary);
                fill_empty_detail_tiles(src, &mut detail, summary);
            }
            let _ = for_each_sparse_tile_strip_parallel(
                summary,
                &mut detail,
                options.max_workers,
                |x0, y, _cov, row_out| {
                    let off = (y as usize) * w + (x0 as usize);
                    let len = row_out.len();
                    write_detail_span(&src[off..off + len], &base[off..off + len], row_out);
                },
            )?;
        } else {
            let _ = crate::mask::for_each_indexed_chunk_parallel(
                &mut detail,
                options.max_workers,
                |off, chunk| {
                    let len = chunk.len();
                    write_detail_span(&src[off..off + len], &base[off..off + len], chunk);
                },
            )?;
        }
        Ok(GuidedSeparation {
            base,
            detail,
            stats,
        })
    }
}

impl BilateralFilter {
    /// Validate `radius`, `sigma_spatial`, and `sigma_range`.
    pub fn validate(&self) -> ImgResult<()> {
        if self.radius > MAX_BILATERAL_RADIUS {
            return Err(ImgError::malformed_bounds(
                "bilateral filter radius exceeds MAX_BILATERAL_RADIUS",
                None,
                u64::from(MAX_BILATERAL_RADIUS),
                u64::from(self.radius),
            ));
        }
        check_scalar_range(
            self.sigma_spatial,
            0.0,
            MAX_SPATIAL_SIGMA,
            "bilateral sigma_spatial",
        )?;
        check_scalar_range(
            self.sigma_range,
            0.0,
            MAX_BILATERAL_SIGMA_RANGE,
            "bilateral sigma_range",
        )
    }

    /// Returns `true` when this filter reduces to a sanitize-only identity pass.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.radius == 0 || self.sigma_spatial == 0.0 || self.sigma_range == 0.0
    }

    /// Symmetric pixel halo radius (`radius`, or `0` when identity).
    #[inline]
    pub const fn halo_radius(&self) -> u32 {
        if self.is_identity() { 0 } else { self.radius }
    }

    /// Apply into a newly allocated buffer.
    pub fn apply_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        apply_spatial_fx_rgba_f32(dims, src, SpatialFx::Bilateral(*self), options, budget)
    }
}

impl BandpassDetail {
    /// Construct a 2-band DoG filter (`sigma_coarse = 0.0`, neutral base contrast).
    #[inline]
    pub const fn two_band(sigma_fine: f32, sigma_mid: f32, gain_fine: f32, gain_mid: f32) -> Self {
        Self {
            sigma_fine,
            sigma_mid,
            sigma_coarse: 0.0,
            gain_fine,
            gain_mid,
            gain_coarse: 1.0,
            contrast: 1.0,
            pivot: 0.5,
        }
    }

    /// Construct a 3-band DoG filter with neutral base contrast.
    #[inline]
    pub const fn three_band(
        sigma_fine: f32,
        sigma_mid: f32,
        sigma_coarse: f32,
        gain_fine: f32,
        gain_mid: f32,
        gain_coarse: f32,
    ) -> Self {
        Self {
            sigma_fine,
            sigma_mid,
            sigma_coarse,
            gain_fine,
            gain_mid,
            gain_coarse,
            contrast: 1.0,
            pivot: 0.5,
        }
    }

    /// Validate sigmas (including non-decreasing order), gains, `contrast`, and `pivot`.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(
            self.sigma_fine,
            0.0,
            MAX_SPATIAL_SIGMA,
            "bandpass sigma_fine",
        )?;
        check_scalar_range(self.sigma_mid, 0.0, MAX_SPATIAL_SIGMA, "bandpass sigma_mid")?;
        check_scalar_range(
            self.sigma_coarse,
            0.0,
            MAX_SPATIAL_SIGMA,
            "bandpass sigma_coarse",
        )?;
        if self.sigma_mid > 0.0 && self.sigma_mid < self.sigma_fine {
            return Err(ImgError::malformed(
                "bandpass sigma_mid must be >= sigma_fine when positive",
                None,
            ));
        }
        let prev = if self.sigma_mid > self.sigma_fine {
            self.sigma_mid
        } else {
            self.sigma_fine
        };
        if self.sigma_coarse > 0.0 && self.sigma_coarse < prev {
            return Err(ImgError::malformed(
                "bandpass sigma_coarse must be >= max(sigma_fine, sigma_mid) when positive",
                None,
            ));
        }
        check_scalar_range(
            self.gain_fine,
            -MAX_SPATIAL_DETAIL_GAIN,
            MAX_SPATIAL_DETAIL_GAIN,
            "bandpass gain_fine",
        )?;
        check_scalar_range(
            self.gain_mid,
            -MAX_SPATIAL_DETAIL_GAIN,
            MAX_SPATIAL_DETAIL_GAIN,
            "bandpass gain_mid",
        )?;
        check_scalar_range(
            self.gain_coarse,
            -MAX_SPATIAL_DETAIL_GAIN,
            MAX_SPATIAL_DETAIL_GAIN,
            "bandpass gain_coarse",
        )?;
        check_scalar_range(
            self.contrast,
            0.0,
            MAX_BANDPASS_CONTRAST,
            "bandpass contrast",
        )?;
        check_scalar_range(self.pivot, 0.0, 1.0, "bandpass pivot")
    }

    /// Returns `true` when this filter reduces to a sanitize-only identity pass.
    #[inline]
    pub fn is_identity(&self) -> bool {
        if self.contrast != 1.0 {
            return false;
        }
        let r1 = gaussian_support_radius(self.sigma_fine);
        let r2 = gaussian_support_radius(self.sigma_mid);
        let r3 = gaussian_support_radius(self.sigma_coarse);
        let fine_id = r1 == 0 || self.gain_fine == 1.0;
        let mid_id = r2 == 0 || self.sigma_mid == self.sigma_fine || self.gain_mid == 1.0;
        let prev_s = if r2 > 0 {
            self.sigma_mid
        } else {
            self.sigma_fine
        };
        let coarse_id = r3 == 0 || self.sigma_coarse == prev_s || self.gain_coarse == 1.0;
        fine_id && mid_id && coarse_id
    }

    /// Symmetric pixel halo radius (`0..=64`).
    #[inline]
    pub fn halo_radius(&self) -> u32 {
        if self.is_identity() {
            return 0;
        }
        let plan = self.build_plan();
        plan.max_radius as u32
    }

    fn build_plan(&self) -> BandpassPlan {
        // Map (g0=src, g1, g2, g3) onto distinct active Gaussian levels and
        // fold the exact telescoping weights:
        //   out = bias + w_src * src + sum_i w_i * G(src, sigma_i)
        // where bias = pivot * (1 - contrast).
        let s1 = if gaussian_support_radius(self.sigma_fine) > 0 {
            self.sigma_fine
        } else {
            0.0
        };
        let s2 = if gaussian_support_radius(self.sigma_mid) > 0 {
            self.sigma_mid
        } else {
            s1
        };
        let s3 = if gaussian_support_radius(self.sigma_coarse) > 0 {
            self.sigma_coarse
        } else {
            s2
        };

        let gf = f64::from(self.gain_fine);
        let gm = f64::from(self.gain_mid);
        let gc = f64::from(self.gain_coarse);
        let ct = f64::from(self.contrast);
        let pv = f64::from(self.pivot);

        let mut sigmas = [0.0f32; 3];
        let mut weights = [0.0f64; 3];
        let mut count = 0usize;
        // Skip zero-width bands so each distinct Gaussian boundary receives a
        // single exact `next_gain - prev_gain` difference with zero rounding drift.
        let mut bands = [(0.0f32, 0.0f64); 3];
        let mut nb = 0usize;
        if s1 != 0.0 {
            bands[nb] = (s1, gf);
            nb += 1;
        }
        if s2 != s1 {
            bands[nb] = (s2, gm);
            nb += 1;
        }
        if s3 != s2 {
            bands[nb] = (s3, gc);
            nb += 1;
        }
        let w_src = if nb == 0 {
            ct
        } else {
            for i in 0..nb {
                let next_g = if i + 1 < nb { bands[i + 1].1 } else { ct };
                sigmas[count] = bands[i].0;
                weights[count] = next_g - bands[i].1;
                count += 1;
            }
            bands[0].1
        };

        let mut terms = [BandpassTerm::EMPTY; 3];
        let mut active = 0usize;
        let mut max_radius = 0usize;
        for i in 0..count {
            let wf = weights[i] as f32;
            if wf == 0.0 {
                continue;
            }
            let half = HalfKernel::from_sigma(sigmas[i]);
            if half.radius > max_radius {
                max_radius = half.radius;
            }
            terms[active] = BandpassTerm { weight: wf, half };
            active += 1;
        }
        BandpassPlan {
            bias: (pv * (1.0 - ct)) as f32,
            w_src: w_src as f32,
            terms,
            count: active,
            max_radius,
        }
    }

    /// Apply into a newly allocated buffer.
    pub fn apply_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        apply_spatial_fx_rgba_f32(dims, src, SpatialFx::Bandpass(*self), options, budget)
    }
}

impl UnsharpMask {
    /// Validate `radius`, `amount`, and `threshold`.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(self.radius, 0.0, MAX_SPATIAL_SIGMA, "unsharp mask radius")?;
        check_scalar_range(
            self.amount,
            -MAX_SPATIAL_DETAIL_GAIN,
            MAX_SPATIAL_DETAIL_GAIN,
            "unsharp mask amount",
        )?;
        check_scalar_range(
            self.threshold,
            0.0,
            MAX_SPATIAL_SAMPLE,
            "unsharp mask threshold",
        )
    }

    /// Returns `true` when this filter reduces to a sanitize-only identity pass.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.amount == 0.0 || gaussian_support_radius(self.radius) == 0
    }

    /// Symmetric pixel halo radius (`0..=64`).
    #[inline]
    pub fn halo_radius(&self) -> u32 {
        if self.is_identity() {
            0
        } else {
            gaussian_support_radius(self.radius)
        }
    }

    /// Apply into a newly allocated buffer.
    pub fn apply_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        apply_spatial_fx_rgba_f32(dims, src, SpatialFx::UnsharpMask(*self), options, budget)
    }
}

impl HighPass {
    /// Validate `radius` and `contrast`.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(self.radius, 0.0, MAX_SPATIAL_SIGMA, "high pass radius")?;
        check_scalar_range(
            self.contrast,
            0.0,
            MAX_SPATIAL_DETAIL_GAIN,
            "high pass contrast",
        )
    }

    /// Returns `true` when output is constant neutral gray `0.5` (no blur needed).
    #[inline]
    pub fn is_neutral(&self) -> bool {
        self.contrast == 0.0 || gaussian_support_radius(self.radius) == 0
    }

    /// Symmetric pixel halo radius (`0..=64`).
    #[inline]
    pub fn halo_radius(&self) -> u32 {
        if self.is_neutral() {
            0
        } else {
            gaussian_support_radius(self.radius)
        }
    }

    /// Apply into a newly allocated buffer.
    pub fn apply_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        apply_spatial_fx_rgba_f32(dims, src, SpatialFx::HighPass(*self), options, budget)
    }
}

impl MedianFilter {
    /// Validate `radius`.
    pub fn validate(&self) -> ImgResult<()> {
        if self.radius > MAX_MEDIAN_RADIUS {
            return Err(ImgError::malformed_bounds(
                "median filter radius exceeds MAX_MEDIAN_RADIUS",
                None,
                u64::from(MAX_MEDIAN_RADIUS),
                u64::from(self.radius),
            ));
        }
        Ok(())
    }

    /// Returns `true` when `radius == 0`.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.radius == 0
    }

    /// Symmetric pixel halo radius (`self.radius`).
    #[inline]
    pub const fn halo_radius(&self) -> u32 {
        self.radius
    }

    /// Apply into a newly allocated buffer.
    pub fn apply_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        apply_spatial_fx_rgba_f32(dims, src, SpatialFx::Median(*self), options, budget)
    }
}

impl MotionBlur {
    /// Validate `angle_rad` and `distance`.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(
            self.angle_rad,
            -MAX_BLUR_ANGLE_RAD,
            MAX_BLUR_ANGLE_RAD,
            "motion blur angle_rad",
        )?;
        check_scalar_range(
            self.distance,
            0.0,
            MAX_MOTION_BLUR_DISTANCE,
            "motion blur distance",
        )
    }

    /// Returns `true` when `distance == 0.0`.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.distance == 0.0
    }

    /// Number of evenly spaced samples evaluated along the stroke (`1` or odd `3..=257`).
    #[inline]
    pub fn sample_count(&self) -> usize {
        if !self.distance.is_finite() || self.distance <= 0.0 {
            return 1;
        }
        let half = (0.5 * f64::from(self.distance))
            .ceil()
            .clamp(1.0, (MAX_MOTION_BLUR_DISTANCE as f64) * 0.5) as usize;
        2 * half + 1
    }

    /// Conservative symmetric pixel halo radius (`0` when identity).
    #[inline]
    pub fn halo_radius(&self) -> u32 {
        if !self.distance.is_finite() || self.distance <= 0.0 {
            return 0;
        }
        let half = (0.5 * f64::from(self.distance))
            .ceil()
            .clamp(1.0, (MAX_MOTION_BLUR_DISTANCE as f64) * 0.5) as u32;
        half + 1
    }

    /// Apply into a newly allocated buffer.
    pub fn apply_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        apply_spatial_fx_rgba_f32(dims, src, SpatialFx::MotionBlur(*self), options, budget)
    }
}

impl RadialBlur {
    /// Validate `center`, `zoom`, `spin_rad`, and `steps`.
    pub fn validate(&self) -> ImgResult<()> {
        check_scalar_range(
            self.center[0],
            -MAX_RADIAL_CENTER,
            MAX_RADIAL_CENTER,
            "radial blur center[0]",
        )?;
        check_scalar_range(
            self.center[1],
            -MAX_RADIAL_CENTER,
            MAX_RADIAL_CENTER,
            "radial blur center[1]",
        )?;
        check_scalar_range(self.zoom, 0.0, MAX_RADIAL_ZOOM, "radial blur zoom")?;
        check_scalar_range(
            self.spin_rad,
            -MAX_RADIAL_SPIN_RAD,
            MAX_RADIAL_SPIN_RAD,
            "radial blur spin_rad",
        )?;
        if self.steps == 0 || self.steps > MAX_RADIAL_BLUR_STEPS {
            return Err(ImgError::malformed_bounds(
                "radial blur steps must be in 1..=MAX_RADIAL_BLUR_STEPS",
                None,
                u64::from(MAX_RADIAL_BLUR_STEPS),
                u64::from(self.steps),
            ));
        }
        Ok(())
    }

    /// Returns `true` when `steps <= 1` or both `zoom` and `spin_rad` are `0.0`.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.steps <= 1 || (self.zoom == 0.0 && self.spin_rad == 0.0)
    }

    /// Apply into a newly allocated buffer.
    pub fn apply_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        apply_spatial_fx_rgba_f32(dims, src, SpatialFx::RadialBlur(*self), options, budget)
    }
}

impl SpatialFx {
    /// Operator category metadata.
    #[inline]
    pub const fn kind(&self) -> OpKind {
        OpKind::Spatial
    }

    /// Canonical identifier for this spatial primitive.
    #[inline]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::Guided(_) => "guided_filter",
            Self::Bilateral(_) => "bilateral_filter",
            Self::Bandpass(_) => "bandpass_detail",
            Self::UnsharpMask(_) => "unsharp_mask",
            Self::HighPass(_) => "high_pass",
            Self::Median(_) => "median_filter",
            Self::MotionBlur(_) => "motion_blur",
            Self::RadialBlur(_) => "radial_blur",
        }
    }

    /// Validate the contained primitive's parameters.
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Guided(p) => p.validate(),
            Self::Bilateral(p) => p.validate(),
            Self::Bandpass(p) => p.validate(),
            Self::UnsharpMask(p) => p.validate(),
            Self::HighPass(p) => p.validate(),
            Self::Median(p) => p.validate(),
            Self::MotionBlur(p) => p.validate(),
            Self::RadialBlur(p) => p.validate(),
        }
    }

    /// Apply into a newly allocated buffer using safe scalar row kernels.
    pub fn apply_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
        apply_spatial_fx_rgba_f32(dims, src, *self, options, budget)
    }

    /// Apply into caller-provided `out` using safe scalar row kernels.
    pub fn apply_rgba_f32_into(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        out: &mut [[f32; 4]],
        options: SpatialFxOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<SparseTileStats> {
        apply_spatial_fx_rgba_f32_into(dims, src, out, *self, options, budget)
    }
}

// ============================================================================
// Top-level entry points
// ============================================================================

/// Apply `fx` to `src` (`dims = (width, height)`) into a newly allocated buffer
/// using safe, strictly FMA-free scalar row kernels.
///
/// Skipped [`TileMaskCoverage::Empty`] tiles (when `options.mask_summary` is
/// `Some`) are copied verbatim from `src`.
pub fn apply_spatial_fx_rgba_f32(
    dims: (u32, u32),
    src: &[[f32; 4]],
    fx: SpatialFx,
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
    apply_spatial_fx_rgba_f32_with_kernels(dims, src, fx, options, SpatialFxKernels::SAFE, budget)
}

/// Apply `fx` to `src` (`dims = (width, height)`) into caller-provided `out`
/// using safe, strictly FMA-free scalar row kernels.
///
/// Skipped [`TileMaskCoverage::Empty`] tiles are left untouched in `out`.
pub fn apply_spatial_fx_rgba_f32_into(
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    fx: SpatialFx,
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    apply_spatial_fx_rgba_f32_into_with_kernels(
        dims,
        src,
        out,
        fx,
        options,
        SpatialFxKernels::SAFE,
        budget,
    )
}

/// Apply `fx` into a newly allocated buffer using caller-supplied `kernels`.
pub fn apply_spatial_fx_rgba_f32_with_kernels(
    dims: (u32, u32),
    src: &[[f32; 4]],
    fx: SpatialFx,
    options: SpatialFxOptions<'_>,
    kernels: SpatialFxKernels,
    budget: &ResourceBudget,
) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)> {
    fx.validate()?;
    let n = validate_common(dims, src, options, budget)?;
    alloc_and_run(dims, src, n, options, budget, |out, rem| {
        dispatch_fx_into(dims, src, out, fx, options, kernels, rem)
    })
}

/// Apply `fx` into caller-provided `out` using caller-supplied `kernels`,
/// leaving skipped [`TileMaskCoverage::Empty`] tiles untouched.
pub fn apply_spatial_fx_rgba_f32_into_with_kernels(
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    fx: SpatialFx,
    options: SpatialFxOptions<'_>,
    kernels: SpatialFxKernels,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    fx.validate()?;
    let _ = validate_common(dims, src, options, budget)?;
    let _ = check_rgba_slice(dims.0, dims.1, out.len(), "spatial fx out")?;
    dispatch_fx_into(dims, src, out, fx, options, kernels, budget)
}

// ============================================================================
// Safe, strictly FMA-free row kernels (0-ULP contract with `libimg-simd`)
// ============================================================================

#[inline(always)]
fn canon_finite_pos_zero(v: f32) -> f32 {
    let abs_bits = v.to_bits() & 0x7fff_ffff;
    if abs_bits == 0 || abs_bits > 0x7f7f_ffff {
        0.0
    } else {
        v
    }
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
fn cs2(a: f32, b: f32) -> (f32, f32) {
    (min2(a, b), max2(a, b))
}

/// Safe, strictly FMA-free symmetric-odd horizontal convolution over a
/// pre-padded row (`half_weights = [w_0, w_1, ..., w_r]`).
pub fn convolve_sym_h_rgba_f32_safe(
    padded_src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
    half_weights: &[f32],
) {
    if dst.is_empty() {
        return;
    }
    let Some((&w0, tail_w)) = half_weights.split_first() else {
        dst.fill([0.0; 4]);
        return;
    };
    let r = tail_w.len();
    let Some(span) = r.checked_mul(2) else {
        return;
    };
    let Some(avail) = padded_src.len().checked_sub(span) else {
        return;
    };
    let n = dst.len().min(avail);
    for (x, out) in dst[..n].iter_mut().enumerate() {
        let win = &padded_src[x..x + span + 1];
        let c = win[r];
        let mut a0 = c[0] * w0;
        let mut a1 = c[1] * w0;
        let mut a2 = c[2] * w0;
        let mut a3 = c[3] * w0;
        for (k, &w) in tail_w.iter().enumerate() {
            let d = k + 1;
            let lo = win[r - d];
            let hi = win[r + d];
            a0 += (lo[0] + hi[0]) * w;
            a1 += (lo[1] + hi[1]) * w;
            a2 += (lo[2] + hi[2]) * w;
            a3 += (lo[3] + hi[3]) * w;
        }
        *out = [a0, a1, a2, a3];
    }
}

/// Safe, strictly FMA-free symmetric-odd vertical convolution over
/// `2 * r + 1` contiguous strided rows (`half_weights = [w_0, w_1, ..., w_r]`).
pub fn convolve_sym_v_rgba_f32_safe(
    rows: &[[f32; 4]],
    stride: usize,
    dst: &mut [[f32; 4]],
    half_weights: &[f32],
) {
    if dst.is_empty() {
        return;
    }
    let Some((&w0, tail_w)) = half_weights.split_first() else {
        dst.fill([0.0; 4]);
        return;
    };
    let r = tail_w.len();
    let n0 = dst.len().min(stride);
    if n0 == 0 {
        return;
    }
    let Some(last_off) = r.checked_mul(2).and_then(|t| t.checked_mul(stride)) else {
        return;
    };
    let Some(rem) = rows.len().checked_sub(last_off) else {
        return;
    };
    let n = n0.min(rem);
    if n == 0 {
        return;
    }
    let center = &rows[r * stride..r * stride + n];
    for (out, &c) in dst[..n].iter_mut().zip(center.iter()) {
        *out = [c[0] * w0, c[1] * w0, c[2] * w0, c[3] * w0];
    }
    for (k, &w) in tail_w.iter().enumerate() {
        let d = k + 1;
        let lo_row = &rows[(r - d) * stride..(r - d) * stride + n];
        let hi_row = &rows[(r + d) * stride..(r + d) * stride + n];
        for ((out, &lo), &hi) in dst[..n].iter_mut().zip(lo_row.iter()).zip(hi_row.iter()) {
            out[0] += (lo[0] + hi[0]) * w;
            out[1] += (lo[1] + hi[1]) * w;
            out[2] += (lo[2] + hi[2]) * w;
            out[3] += (lo[3] + hi[3]) * w;
        }
    }
}

#[inline(always)]
fn median9(p: [f32; 9]) -> f32 {
    // 19-comparator optimal median-of-9 network (inputs finite, no -0.0).
    let (a0, a1) = cs2(p[0], p[1]);
    let (a1, a2) = cs2(a1, p[2]);
    let (a0, a1) = cs2(a0, a1);

    let (b0, b1) = cs2(p[3], p[4]);
    let (b1, b2) = cs2(b1, p[5]);
    let (b0, b1) = cs2(b0, b1);

    let (c0, c1) = cs2(p[6], p[7]);
    let (c1, c2) = cs2(c1, p[8]);
    let (c0, c1) = cs2(c0, c1);

    let m0 = max2(max2(a0, b0), c0);
    let m2 = min2(min2(a2, b2), c2);
    let (d0, d1) = cs2(a1, b1);
    let d1 = min2(d1, c1);
    let m1 = max2(d0, d1);

    let (e0, e1) = cs2(m0, m1);
    let e1 = min2(e1, m2);
    max2(e0, e1)
}

/// Safe exact `3×3` RGB median over three pre-padded rows (`len >= n + 2`),
/// canonicalizing `NaN`/`±Inf`/`-0.0` RGB lanes to `+0.0` and preserving
/// `r1[x + 1][3]` bit-identically.
pub fn median3x3_row_rgba_f32_safe(
    r0: &[[f32; 4]],
    r1: &[[f32; 4]],
    r2: &[[f32; 4]],
    dst: &mut [[f32; 4]],
) {
    let min_len = r0.len().min(r1.len()).min(r2.len());
    let Some(avail) = min_len.checked_sub(2) else {
        return;
    };
    let n = dst.len().min(avail);
    for (x, out) in dst[..n].iter_mut().enumerate() {
        let w0 = &r0[x..x + 3];
        let w1 = &r1[x..x + 3];
        let w2 = &r2[x..x + 3];
        let mut rgb = [0.0f32; 3];
        for (c, slot) in rgb.iter_mut().enumerate() {
            *slot = median9([
                canon_finite_pos_zero(w0[0][c]),
                canon_finite_pos_zero(w0[1][c]),
                canon_finite_pos_zero(w0[2][c]),
                canon_finite_pos_zero(w1[0][c]),
                canon_finite_pos_zero(w1[1][c]),
                canon_finite_pos_zero(w1[2][c]),
                canon_finite_pos_zero(w2[0][c]),
                canon_finite_pos_zero(w2[1][c]),
                canon_finite_pos_zero(w2[2][c]),
            ]);
        }
        *out = [rgb[0], rgb[1], rgb[2], w1[1][3]];
    }
}

/// Exact branchless forgetful-selection median of 25 finite, non-`-0.0` values.
///
/// At step `s in 0..12`, `rem = 25 - 2s` elements remain and `buf[0..m]` holds
/// `m = 14 - s = (rem + 1) / 2 + 1` of them. Dropping both the minimum and
/// maximum of `buf[0..m]` eliminates one element strictly below and one
/// strictly above the median rank, preserving the exact median down to `m = 3`.
#[inline]
fn median25(v: &[f32; 25]) -> f32 {
    let mut buf = [0.0f32; 14];
    buf.copy_from_slice(&v[..14]);
    for step in 0..12 {
        let m = 14 - step;
        let hi_idx = m - 1;
        for i in 0..hi_idx {
            let (lo, hi) = cs2(buf[i], buf[hi_idx]);
            buf[i] = lo;
            buf[hi_idx] = hi;
        }
        let lo_idx = m - 2;
        for i in 0..lo_idx {
            let (lo, hi) = cs2(buf[lo_idx], buf[i]);
            buf[lo_idx] = lo;
            buf[i] = hi;
        }
        if step < 11 {
            buf[lo_idx] = v[14 + step];
        }
    }
    buf[0]
}

// ============================================================================
// Shared validation, tile-dispatch & sanitization helpers
// ============================================================================

#[inline(always)]
fn sanitize_rgb_keep_alpha(px: [f32; 4]) -> [f32; 4] {
    [
        sanitize_spatial_sample(px[0]),
        sanitize_spatial_sample(px[1]),
        sanitize_spatial_sample(px[2]),
        px[3],
    ]
}

#[inline(always)]
fn sanitize_rgb_zero_alpha(px: [f32; 4]) -> [f32; 4] {
    [
        sanitize_spatial_sample(px[0]),
        sanitize_spatial_sample(px[1]),
        sanitize_spatial_sample(px[2]),
        0.0,
    ]
}

#[inline(always)]
fn sanitize_rgba_resample(px: [f32; 4]) -> [f32; 4] {
    [
        sanitize_spatial_sample(px[0]),
        sanitize_spatial_sample(px[1]),
        sanitize_spatial_sample(px[2]),
        sanitize_unit(px[3]),
    ]
}

#[inline(always)]
fn sanitized_guide_luma(px: [f32; 4]) -> f32 {
    let r = sanitize_spatial_sample(px[0]);
    let g = sanitize_spatial_sample(px[1]);
    let b = sanitize_spatial_sample(px[2]);
    (LUMA_R * r + LUMA_G * g) + LUMA_B * b
}

#[inline(always)]
fn write_detail_span(src: &[[f32; 4]], base: &[[f32; 4]], out: &mut [[f32; 4]]) {
    for ((d, &s), &b) in out.iter_mut().zip(src.iter()).zip(base.iter()) {
        *d = [
            clamp_finite(sanitize_spatial_sample(s[0]) - b[0]),
            clamp_finite(sanitize_spatial_sample(s[1]) - b[1]),
            clamp_finite(sanitize_spatial_sample(s[2]) - b[2]),
            s[3],
        ];
    }
}

fn validate_common(
    dims: (u32, u32),
    src: &[[f32; 4]],
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
) -> ImgResult<usize> {
    budget.validate()?;
    let _ = resolve_grade_workers(options.max_workers)?;
    let (width, height) = dims;
    let _ = budget.check_dimensions(width, height)?;
    let n = check_rgba_slice(width, height, src.len(), "spatial fx src")?;
    if let Some(summary) = options.mask_summary
        && (summary.width() != width || summary.height() != height)
    {
        return Err(ImgError::malformed(
            format!(
                "spatial fx mask_summary dimensions {}x{} do not match image {width}x{height}",
                summary.width(),
                summary.height()
            ),
            None,
        ));
    }
    Ok(n)
}

fn copy_empty_tiles(src: &[[f32; 4]], out: &mut [[f32; 4]], summary: &MaskTileSummary) {
    let w = summary.width() as usize;
    for ty in 0..summary.rows() {
        for tx in 0..summary.cols() {
            if summary.get(tx, ty) == Some(TileMaskCoverage::Empty)
                && let Some(rect) = summary.tile_rect(tx, ty)
            {
                let x0 = rect.x as usize;
                let tw = rect.width as usize;
                for ly in 0..rect.height as usize {
                    let off = (rect.y as usize + ly) * w + x0;
                    out[off..off + tw].copy_from_slice(&src[off..off + tw]);
                }
            }
        }
    }
}

fn fill_empty_detail_tiles(src: &[[f32; 4]], detail: &mut [[f32; 4]], summary: &MaskTileSummary) {
    let w = summary.width() as usize;
    for ty in 0..summary.rows() {
        for tx in 0..summary.cols() {
            if summary.get(tx, ty) == Some(TileMaskCoverage::Empty)
                && let Some(rect) = summary.tile_rect(tx, ty)
            {
                let x0 = rect.x as usize;
                let tw = rect.width as usize;
                for ly in 0..rect.height as usize {
                    let off = (rect.y as usize + ly) * w + x0;
                    for (d, &s) in detail[off..off + tw]
                        .iter_mut()
                        .zip(src[off..off + tw].iter())
                    {
                        *d = [0.0, 0.0, 0.0, s[3]];
                    }
                }
            }
        }
    }
}

fn alloc_and_run<F>(
    _dims: (u32, u32),
    src: &[[f32; 4]],
    n: usize,
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
    run: F,
) -> ImgResult<(Vec<[f32; 4]>, SparseTileStats)>
where
    F: FnOnce(&mut [[f32; 4]], &ResourceBudget) -> ImgResult<SparseTileStats>,
{
    let out_bytes = checked_bytes(n, core::mem::size_of::<[f32; 4]>(), "spatial_fx_out_bytes")?;
    let rem = remaining_budget(budget, out_bytes)?;
    if let Some(summary) = options.mask_summary
        && summary.is_empty()
    {
        let mut out = try_alloc_cap(n, budget, out_bytes)?;
        out.extend_from_slice(src);
        return Ok((
            out,
            SparseTileStats {
                total_tiles: summary.tile_count(),
                empty_tiles: summary.tile_count(),
                uniform_tiles: 0,
                partial_tiles: 0,
                workers_used: 1,
            },
        ));
    }
    let mut out = try_alloc_filled(n, [0.0; 4], budget, out_bytes)?;
    let stats = run(&mut out, &rem)?;
    if let Some(summary) = options.mask_summary
        && stats.empty_tiles > 0
    {
        copy_empty_tiles(src, &mut out, summary);
    }
    Ok((out, stats))
}

fn run_tiled_with_scratch<S, I, F>(
    dims: (u32, u32),
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    scratch_bytes_per_worker: u64,
    budget: &ResourceBudget,
    init_scratch: I,
    f: F,
) -> ImgResult<SparseTileStats>
where
    I: Fn(&ResourceBudget) -> ImgResult<S> + Sync,
    F: Fn(&mut S, HaloTileJob, SparseTileMut<'_, '_, [f32; 4]>) -> ImgResult<()> + Sync,
{
    let cfg = SparseHaloConfig {
        halo: 0,
        max_workers: options.max_workers,
        scratch_bytes_per_worker,
    };
    if let Some(summary) = options.mask_summary {
        return try_for_each_sparse_halo_tile_with_scratch(
            summary,
            out,
            cfg,
            budget,
            || init_scratch(budget),
            f,
        );
    }
    let summary = MaskTileSummary::uniform(dims.0, dims.1, 1.0, budget)?;
    let sum_bytes = checked_bytes(
        summary.tile_count(),
        core::mem::size_of::<TileMaskCoverage>(),
        "spatial_fx_summary_bytes",
    )?;
    let rem = remaining_budget(budget, sum_bytes)?;
    try_for_each_sparse_halo_tile_with_scratch(&summary, out, cfg, &rem, || init_scratch(&rem), f)
}

fn run_pointwise_row<F>(
    dims: (u32, u32),
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
    f: F,
) -> ImgResult<SparseTileStats>
where
    F: Fn(u32, u32, &mut [[f32; 4]]) + Sync,
{
    if let Some(summary) = options.mask_summary {
        return for_each_sparse_tile_strip_parallel(
            summary,
            out,
            options.max_workers,
            |x0, y, _cov, row| f(x0, y, row),
        );
    }
    let summary = MaskTileSummary::uniform(dims.0, dims.1, 1.0, budget)?;
    for_each_sparse_tile_strip_parallel(&summary, out, options.max_workers, |x0, y, _cov, row| {
        f(x0, y, row)
    })
}

fn run_sanitize_identity(
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
    sanitize_alpha: bool,
) -> ImgResult<SparseTileStats> {
    let w = dims.0 as usize;
    run_pointwise_row(dims, out, options, budget, |x0, y, row_out| {
        let off = (y as usize) * w + (x0 as usize);
        let row_src = &src[off..off + row_out.len()];
        if sanitize_alpha {
            for (d, &s) in row_out.iter_mut().zip(row_src.iter()) {
                *d = sanitize_rgba_resample(s);
            }
        } else {
            for (d, &s) in row_out.iter_mut().zip(row_src.iter()) {
                *d = sanitize_rgb_keep_alpha(s);
            }
        }
    })
}

fn fill_padded_row(
    src_row: &[[f32; 4]],
    x0: usize,
    tw: usize,
    r: usize,
    dst: &mut [[f32; 4]],
    keep_alpha: bool,
) {
    let w = src_row.len();
    let pw = tw + 2 * r;
    let max_x = w - 1;
    if keep_alpha {
        for (i, slot) in dst[..pw].iter_mut().enumerate() {
            let gx = (x0 + i).saturating_sub(r).min(max_x);
            *slot = sanitize_rgb_keep_alpha(src_row[gx]);
        }
    } else {
        for (i, slot) in dst[..pw].iter_mut().enumerate() {
            let gx = (x0 + i).saturating_sub(r).min(max_x);
            *slot = sanitize_rgb_zero_alpha(src_row[gx]);
        }
    }
}

fn dispatch_fx_into(
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    fx: SpatialFx,
    options: SpatialFxOptions<'_>,
    kernels: SpatialFxKernels,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    match fx {
        SpatialFx::Guided(p) => run_guided_into(p, dims, src, src, out, options, budget),
        SpatialFx::Bilateral(p) => run_bilateral_into(p, dims, src, out, options, budget),
        SpatialFx::Bandpass(p) => run_bandpass_into(p, dims, src, out, options, kernels, budget),
        SpatialFx::UnsharpMask(p) => run_gauss_single_into(
            GaussMode::Unsharp(p),
            dims,
            src,
            out,
            options,
            kernels,
            budget,
        ),
        SpatialFx::HighPass(p) => run_gauss_single_into(
            GaussMode::HighPass(p),
            dims,
            src,
            out,
            options,
            kernels,
            budget,
        ),
        SpatialFx::Median(p) => run_median_into(p, dims, src, out, options, kernels, budget),
        SpatialFx::MotionBlur(p) => run_motion_blur_into(p, dims, src, out, options, budget),
        SpatialFx::RadialBlur(p) => run_radial_blur_into(p, dims, src, out, options, budget),
    }
}

// ============================================================================
// 1. GuidedFilter (O(1)-radius, tile-shifted f64 running sums, Clamp border)
// ============================================================================

struct GuidedFxDims {
    outer: usize,
    h8: usize,
    ab: usize,
    hab: usize,
    v8: usize,
    v6: usize,
    total_bytes: u64,
}

impl GuidedFxDims {
    fn compute(width: u32, height: u32, radius: u32) -> ImgResult<Self> {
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
        let h8 = mw * hh;
        let ab = mw * mh;
        let hab = tw * mh;
        let v8 = mw;
        let v6 = tw;

        let b0 = checked_bytes(outer, core::mem::size_of::<[f32; 4]>(), "guided_fx_outer")?;
        let b1 = checked_bytes(h8, core::mem::size_of::<[f64; 8]>(), "guided_fx_h8")?;
        let b2 = checked_bytes(ab, core::mem::size_of::<[f64; 6]>(), "guided_fx_ab")?;
        let b3 = checked_bytes(hab, core::mem::size_of::<[f64; 6]>(), "guided_fx_hab")?;
        let b4 = checked_bytes(v8, core::mem::size_of::<[f64; 8]>(), "guided_fx_v8")?;
        let b5 = checked_bytes(v6, core::mem::size_of::<[f64; 6]>(), "guided_fx_v6")?;
        let total_bytes = b0
            .checked_add(b1)
            .and_then(|s| s.checked_add(b2))
            .and_then(|s| s.checked_add(b3))
            .and_then(|s| s.checked_add(b4))
            .and_then(|s| s.checked_add(b5))
            .ok_or_else(|| ImgError::overflow("guided_fx_scratch_bytes", Some(b1), None))?;
        Ok(Self {
            outer,
            h8,
            ab,
            hab,
            v8,
            v6,
            total_bytes,
        })
    }
}

struct GuidedFxScratch {
    outer: Vec<[f32; 4]>,
    h8: Vec<[f64; 8]>,
    ab: Vec<[f64; 6]>,
    hab: Vec<[f64; 6]>,
    v8: Vec<[f64; 8]>,
    v6: Vec<[f64; 6]>,
}

impl GuidedFxScratch {
    fn alloc(d: &GuidedFxDims, budget: &ResourceBudget) -> ImgResult<Self> {
        let tb = d.total_bytes;
        Ok(Self {
            outer: try_alloc_filled(d.outer, [0.0; 4], budget, tb)?,
            h8: try_alloc_filled(d.h8, [0.0; 8], budget, tb)?,
            ab: try_alloc_filled(d.ab, [0.0; 6], budget, tb)?,
            hab: try_alloc_filled(d.hab, [0.0; 6], budget, tb)?,
            v8: try_alloc_filled(d.v8, [0.0; 8], budget, tb)?,
            v6: try_alloc_filled(d.v6, [0.0; 6], budget, tb)?,
        })
    }
}

#[inline(always)]
fn clamp_local(g: isize, len: usize, base: usize) -> usize {
    (g.clamp(0, (len - 1) as isize) as usize) - base
}

#[inline(always)]
fn guided_moment8(px: [f32; 4], ref_px: [f64; 4]) -> [f64; 8] {
    let dr = f64::from(px[0]) - ref_px[0];
    let dg = f64::from(px[1]) - ref_px[1];
    let db = f64::from(px[2]) - ref_px[2];
    let di = f64::from(px[3]) - ref_px[3];
    [dr, dg, db, di, di * dr, di * dg, di * db, di * di]
}

#[inline(always)]
fn add_scaled<const N: usize>(acc: &mut [f64; N], v: &[f64; N], scale: f64) {
    for (a, &x) in acc.iter_mut().zip(v.iter()) {
        *a += x * scale;
    }
}

#[inline(always)]
fn add_sub<const N: usize>(acc: &mut [f64; N], add: &[f64; N], sub: &[f64; N]) {
    for ((a, &p), &m) in acc.iter_mut().zip(add.iter()).zip(sub.iter()) {
        *a = (*a + p) - m;
    }
}

#[inline(always)]
fn neumaier_step<const N: usize>(
    acc: &mut [f64; N],
    comp: &mut [f64; N],
    v: &[f64; N],
    negate: bool,
) {
    for ((s, c), &raw) in acc.iter_mut().zip(comp.iter_mut()).zip(v.iter()) {
        let x = if negate { -raw } else { raw };
        let t = *s + x;
        if s.abs() >= x.abs() {
            *c += (*s - t) + x;
        } else {
            *c += (x - t) + *s;
        }
        *s = t;
    }
}

#[inline(always)]
fn solve_guided_ab(acc: &[f64; 8], inv_win: f64, eps: f64) -> [f64; 6] {
    let mp_r = acc[0] * inv_win;
    let mp_g = acc[1] * inv_win;
    let mp_b = acc[2] * inv_win;
    let mi = acc[3] * inv_win;
    let mip_r = acc[4] * inv_win;
    let mip_g = acc[5] * inv_win;
    let mip_b = acc[6] * inv_win;
    let mii = acc[7] * inv_win;
    let raw_var = mii - mi * mi;
    // By Cauchy-Schwarz, zero guide variance implies zero covariance; also
    // zero slope when rounding pushes `raw_var <= 0.0`.
    let (ar, ag, ab) = if raw_var > 0.0 {
        let inv_denom = 1.0 / (raw_var + eps);
        (
            (mip_r - mi * mp_r) * inv_denom,
            (mip_g - mi * mp_g) * inv_denom,
            (mip_b - mi * mp_b) * inv_denom,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    [ar, ag, ab, mp_r - ar * mi, mp_g - ag * mi, mp_b - ab * mi]
}

#[inline(always)]
fn apply_guided_px(
    acc: &[f64; 6],
    inv_win: f64,
    ref_px: [f64; 4],
    op: [f32; 4],
    alpha: f32,
    detail_gain: f32,
) -> [f32; 4] {
    let di = f64::from(op[3]) - ref_px[3];
    let br = clamp_finite((ref_px[0] + (acc[0] * inv_win) * di + acc[3] * inv_win) as f32);
    let bg = clamp_finite((ref_px[1] + (acc[1] * inv_win) * di + acc[4] * inv_win) as f32);
    let bb = clamp_finite((ref_px[2] + (acc[2] * inv_win) * di + acc[5] * inv_win) as f32);
    if detail_gain == 0.0 {
        [br, bg, bb, alpha]
    } else {
        [
            clamp_finite(br + detail_gain * (op[0] - br)),
            clamp_finite(bg + detail_gain * (op[1] - bg)),
            clamp_finite(bb + detail_gain * (op[2] - bb)),
            alpha,
        ]
    }
}

#[inline(always)]
fn init_clamped_span(center: usize, r: usize, len: usize) -> (usize, usize, usize, usize) {
    let left_pad = r.saturating_sub(center);
    let lo = center.saturating_sub(r);
    let end_raw = center.saturating_add(r);
    let max_i = len - 1;
    let hi = end_raw.min(max_i);
    let right_pad = end_raw.saturating_sub(max_i);
    (left_pad, lo, hi, right_pad)
}

fn run_guided_tile(
    params: GuidedFilter,
    img_dims: (usize, usize),
    src: &[[f32; 4]],
    guide: &[[f32; 4]],
    job: HaloTileJob,
    scratch: &mut GuidedFxScratch,
    mut tile_out: SparseTileMut<'_, '_, [f32; 4]>,
) {
    let (w, h) = img_dims;
    let r = params.radius as usize;
    let r_i = r as isize;
    let inv_win = 1.0 / ((2 * r + 1) as f64);
    let eps = f64::from(params.eps);
    let detail_gain = params.detail_gain;

    let rect = job.rect.tile;
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.width as usize;
    let th = rect.height as usize;

    let mx0 = x0.saturating_sub(r);
    let mx1 = (x0 + tw).saturating_add(r).min(w);
    let my0 = y0.saturating_sub(r);
    let my1 = (y0 + th).saturating_add(r).min(h);
    let mw = mx1 - mx0;
    let mh = my1 - my0;

    let hx0 = mx0.saturating_sub(r);
    let hx1 = mx1.saturating_add(r).min(w);
    let hy0 = my0.saturating_sub(r);
    let hy1 = my1.saturating_add(r).min(h);
    let hw = hx1 - hx0;
    let hh = hy1 - hy0;

    // Pass 0: load sanitized [p_r, p_g, p_b, I] over image-clamped outer halo
    // and track per-channel bounds for a robust narrow-range-only shift.
    let mut ch_lo = [f32::INFINITY; 4];
    let mut ch_hi = [f32::NEG_INFINITY; 4];
    for ly in 0..hh {
        let off = (hy0 + ly) * w + hx0;
        let s_row = &src[off..off + hw];
        let g_row = &guide[off..off + hw];
        let d_row = &mut scratch.outer[ly * hw..(ly + 1) * hw];
        for ((d, &sp), &gp) in d_row.iter_mut().zip(s_row.iter()).zip(g_row.iter()) {
            let px = [
                sanitize_spatial_sample(sp[0]),
                sanitize_spatial_sample(sp[1]),
                sanitize_spatial_sample(sp[2]),
                sanitized_guide_luma(gp),
            ];
            for c in 0..4 {
                if px[c] < ch_lo[c] {
                    ch_lo[c] = px[c];
                }
                if px[c] > ch_hi[c] {
                    ch_hi[c] = px[c];
                }
            }
            *d = px;
        }
    }

    // Shift only when a channel's span is narrow relative to its midpoint so
    // constant/near-constant HDR patches avoid cancellation while a single
    // HDR outlier pixel (e.g. 65504 next to 0/0.001) cannot shift the tile.
    let mut ref_px = [0.0f64; 4];
    let mut max_dev = 0.0f64;
    for c in 0..4 {
        let lo = f64::from(ch_lo[c]);
        let hi = f64::from(ch_hi[c]);
        let mid = 0.5 * (lo + hi);
        let span = hi - lo;
        let rc = if span < mid.abs() { mid } else { 0.0 };
        ref_px[c] = rc;
        let dev = (lo - rc).abs().max((hi - rc).abs());
        if dev > max_dev {
            max_dev = dev;
        }
    }
    // Use O(1) Neumaier-compensated running sums when an extreme HDR spike's
    // squared-moment rounding drift could be noticeable relative to `eps`.
    let high_dr = max_dev * max_dev * ((2 * r + 1) as f64) * 1.0e-10 >= eps;

    // Pass 1a: horizontal clamped O(1) box mean of shifted 8 moments (hw×hh -> mw×hh).
    let (x_lp, x_lo, x_hi, x_rp) = init_clamped_span(mx0, r, w);
    if high_dr {
        for ly in 0..hh {
            let row_in = &scratch.outer[ly * hw..(ly + 1) * hw];
            let row_out = &mut scratch.h8[ly * mw..(ly + 1) * mw];
            let mut acc = [0.0f64; 8];
            let mut comp = [0.0f64; 8];
            if x_lp > 0 {
                let m = guided_moment8(row_in[0], ref_px);
                for _ in 0..x_lp {
                    neumaier_step(&mut acc, &mut comp, &m, false);
                }
            }
            for px in &row_in[(x_lo - hx0)..=(x_hi - hx0)] {
                let m = guided_moment8(*px, ref_px);
                neumaier_step(&mut acc, &mut comp, &m, false);
            }
            if x_rp > 0 {
                let m = guided_moment8(row_in[hw - 1], ref_px);
                for _ in 0..x_rp {
                    neumaier_step(&mut acc, &mut comp, &m, false);
                }
            }
            for (lx, slot) in row_out.iter_mut().enumerate() {
                if lx > 0 {
                    let gx = (mx0 + lx) as isize;
                    let add_i = clamp_local(gx + r_i, w, hx0);
                    let sub_i = clamp_local(gx - 1 - r_i, w, hx0);
                    if add_i != sub_i {
                        let ma = guided_moment8(row_in[add_i], ref_px);
                        let ms = guided_moment8(row_in[sub_i], ref_px);
                        neumaier_step(&mut acc, &mut comp, &ma, false);
                        neumaier_step(&mut acc, &mut comp, &ms, true);
                    }
                }
                for ((d, &a), &c) in slot.iter_mut().zip(acc.iter()).zip(comp.iter()) {
                    *d = (a + c) * inv_win;
                }
            }
        }
    } else {
        for ly in 0..hh {
            let row_in = &scratch.outer[ly * hw..(ly + 1) * hw];
            let row_out = &mut scratch.h8[ly * mw..(ly + 1) * mw];
            let mut acc = [0.0f64; 8];
            if x_lp > 0 {
                let m = guided_moment8(row_in[0], ref_px);
                add_scaled(&mut acc, &m, x_lp as f64);
            }
            for px in &row_in[(x_lo - hx0)..=(x_hi - hx0)] {
                let m = guided_moment8(*px, ref_px);
                for (a, &v) in acc.iter_mut().zip(m.iter()) {
                    *a += v;
                }
            }
            if x_rp > 0 {
                let m = guided_moment8(row_in[hw - 1], ref_px);
                add_scaled(&mut acc, &m, x_rp as f64);
            }
            for (lx, slot) in row_out.iter_mut().enumerate() {
                if lx > 0 {
                    let gx = (mx0 + lx) as isize;
                    let add_i = clamp_local(gx + r_i, w, hx0);
                    let sub_i = clamp_local(gx - 1 - r_i, w, hx0);
                    if add_i != sub_i {
                        let ma = guided_moment8(row_in[add_i], ref_px);
                        let ms = guided_moment8(row_in[sub_i], ref_px);
                        add_sub(&mut acc, &ma, &ms);
                    }
                }
                for (d, &a) in slot.iter_mut().zip(acc.iter()) {
                    *d = a * inv_win;
                }
            }
        }
    }

    // Pass 1b: vertical clamped O(1) box mean + solve shifted (a, b) (mw×hh -> mw×mh).
    let (y_lp, y_lo, y_hi, y_rp) = init_clamped_span(my0, r, h);
    if high_dr {
        for lx in 0..mw {
            let mut acc = [0.0f64; 8];
            let mut comp = [0.0f64; 8];
            if y_lp > 0 {
                let m = scratch.h8[lx];
                for _ in 0..y_lp {
                    neumaier_step(&mut acc, &mut comp, &m, false);
                }
            }
            for ky in (y_lo - hy0)..=(y_hi - hy0) {
                neumaier_step(&mut acc, &mut comp, &scratch.h8[ky * mw + lx], false);
            }
            if y_rp > 0 {
                let m = scratch.h8[(hh - 1) * mw + lx];
                for _ in 0..y_rp {
                    neumaier_step(&mut acc, &mut comp, &m, false);
                }
            }
            for ly in 0..mh {
                if ly > 0 {
                    let gy = (my0 + ly) as isize;
                    let add_y = clamp_local(gy + r_i, h, hy0);
                    let sub_y = clamp_local(gy - 1 - r_i, h, hy0);
                    if add_y != sub_y {
                        neumaier_step(&mut acc, &mut comp, &scratch.h8[add_y * mw + lx], false);
                        neumaier_step(&mut acc, &mut comp, &scratch.h8[sub_y * mw + lx], true);
                    }
                }
                let sum = core::array::from_fn(|i| acc[i] + comp[i]);
                scratch.ab[ly * mw + lx] = solve_guided_ab(&sum, inv_win, eps);
            }
        }
    } else {
        let v8 = &mut scratch.v8[..mw];
        v8.fill([0.0; 8]);
        if y_lp > 0 {
            let s = y_lp as f64;
            for (a, m) in v8.iter_mut().zip(scratch.h8[..mw].iter()) {
                add_scaled(a, m, s);
            }
        }
        for ky in (y_lo - hy0)..=(y_hi - hy0) {
            let row = &scratch.h8[ky * mw..(ky + 1) * mw];
            for (a, m) in v8.iter_mut().zip(row.iter()) {
                for (ac, &mc) in a.iter_mut().zip(m.iter()) {
                    *ac += mc;
                }
            }
        }
        if y_rp > 0 {
            let s = y_rp as f64;
            let row = &scratch.h8[(hh - 1) * mw..hh * mw];
            for (a, m) in v8.iter_mut().zip(row.iter()) {
                add_scaled(a, m, s);
            }
        }
        for ly in 0..mh {
            if ly > 0 {
                let gy = (my0 + ly) as isize;
                let add_y = clamp_local(gy + r_i, h, hy0);
                let sub_y = clamp_local(gy - 1 - r_i, h, hy0);
                if add_y != sub_y {
                    let r_add = &scratch.h8[add_y * mw..(add_y + 1) * mw];
                    let r_sub = &scratch.h8[sub_y * mw..(sub_y + 1) * mw];
                    for ((a, p), m) in v8.iter_mut().zip(r_add.iter()).zip(r_sub.iter()) {
                        add_sub(a, p, m);
                    }
                }
            }
            let ab_row = &mut scratch.ab[ly * mw..(ly + 1) * mw];
            for (slot, acc) in ab_row.iter_mut().zip(v8.iter()) {
                *slot = solve_guided_ab(acc, inv_win, eps);
            }
        }
    }

    // Pass 2a: horizontal clamped O(1) box mean of (a, b) (mw×mh -> tw×mh).
    let (ax_lp, ax_lo, ax_hi, ax_rp) = init_clamped_span(x0, r, w);
    if high_dr {
        for ly in 0..mh {
            let row_in = &scratch.ab[ly * mw..(ly + 1) * mw];
            let row_out = &mut scratch.hab[ly * tw..(ly + 1) * tw];
            let mut acc = [0.0f64; 6];
            let mut comp = [0.0f64; 6];
            for _ in 0..ax_lp {
                neumaier_step(&mut acc, &mut comp, &row_in[0], false);
            }
            for v in &row_in[(ax_lo - mx0)..=(ax_hi - mx0)] {
                neumaier_step(&mut acc, &mut comp, v, false);
            }
            for _ in 0..ax_rp {
                neumaier_step(&mut acc, &mut comp, &row_in[mw - 1], false);
            }
            for (lx, slot) in row_out.iter_mut().enumerate() {
                if lx > 0 {
                    let gx = (x0 + lx) as isize;
                    let add_i = clamp_local(gx + r_i, w, mx0);
                    let sub_i = clamp_local(gx - 1 - r_i, w, mx0);
                    if add_i != sub_i {
                        neumaier_step(&mut acc, &mut comp, &row_in[add_i], false);
                        neumaier_step(&mut acc, &mut comp, &row_in[sub_i], true);
                    }
                }
                for ((d, &a), &c) in slot.iter_mut().zip(acc.iter()).zip(comp.iter()) {
                    *d = (a + c) * inv_win;
                }
            }
        }
    } else {
        for ly in 0..mh {
            let row_in = &scratch.ab[ly * mw..(ly + 1) * mw];
            let row_out = &mut scratch.hab[ly * tw..(ly + 1) * tw];
            let mut acc = [0.0f64; 6];
            if ax_lp > 0 {
                add_scaled(&mut acc, &row_in[0], ax_lp as f64);
            }
            for v in &row_in[(ax_lo - mx0)..=(ax_hi - mx0)] {
                for (a, &x) in acc.iter_mut().zip(v.iter()) {
                    *a += x;
                }
            }
            if ax_rp > 0 {
                add_scaled(&mut acc, &row_in[mw - 1], ax_rp as f64);
            }
            for (lx, slot) in row_out.iter_mut().enumerate() {
                if lx > 0 {
                    let gx = (x0 + lx) as isize;
                    let add_i = clamp_local(gx + r_i, w, mx0);
                    let sub_i = clamp_local(gx - 1 - r_i, w, mx0);
                    if add_i != sub_i {
                        add_sub(&mut acc, &row_in[add_i], &row_in[sub_i]);
                    }
                }
                for (d, &a) in slot.iter_mut().zip(acc.iter()) {
                    *d = a * inv_win;
                }
            }
        }
    }

    // Pass 2b: vertical clamped O(1) box mean of (a, b) + apply (tw×mh -> tw×th).
    let (ay_lp, ay_lo, ay_hi, ay_rp) = init_clamped_span(y0, r, h);
    let ox_off = x0 - hx0;
    let oy_off = y0 - hy0;
    if high_dr {
        for lx in 0..tw {
            let mut acc = [0.0f64; 6];
            let mut comp = [0.0f64; 6];
            for _ in 0..ay_lp {
                neumaier_step(&mut acc, &mut comp, &scratch.hab[lx], false);
            }
            for ky in (ay_lo - my0)..=(ay_hi - my0) {
                neumaier_step(&mut acc, &mut comp, &scratch.hab[ky * tw + lx], false);
            }
            for _ in 0..ay_rp {
                neumaier_step(&mut acc, &mut comp, &scratch.hab[(mh - 1) * tw + lx], false);
            }
            for ly in 0..th {
                if ly > 0 {
                    let gy = (y0 + ly) as isize;
                    let add_y = clamp_local(gy + r_i, h, my0);
                    let sub_y = clamp_local(gy - 1 - r_i, h, my0);
                    if add_y != sub_y {
                        neumaier_step(&mut acc, &mut comp, &scratch.hab[add_y * tw + lx], false);
                        neumaier_step(&mut acc, &mut comp, &scratch.hab[sub_y * tw + lx], true);
                    }
                }
                let sum = core::array::from_fn(|i| acc[i] + comp[i]);
                let op = scratch.outer[(oy_off + ly) * hw + ox_off + lx];
                let alpha = src[(y0 + ly) * w + x0 + lx][3];
                tile_out.row_mut(ly)[lx] =
                    apply_guided_px(&sum, inv_win, ref_px, op, alpha, detail_gain);
            }
        }
    } else {
        let v6 = &mut scratch.v6[..tw];
        v6.fill([0.0; 6]);
        if ay_lp > 0 {
            let s = ay_lp as f64;
            for (a, m) in v6.iter_mut().zip(scratch.hab[..tw].iter()) {
                add_scaled(a, m, s);
            }
        }
        for ky in (ay_lo - my0)..=(ay_hi - my0) {
            let row = &scratch.hab[ky * tw..(ky + 1) * tw];
            for (a, m) in v6.iter_mut().zip(row.iter()) {
                for (ac, &mc) in a.iter_mut().zip(m.iter()) {
                    *ac += mc;
                }
            }
        }
        if ay_rp > 0 {
            let s = ay_rp as f64;
            let row = &scratch.hab[(mh - 1) * tw..mh * tw];
            for (a, m) in v6.iter_mut().zip(row.iter()) {
                add_scaled(a, m, s);
            }
        }
        for ly in 0..th {
            if ly > 0 {
                let gy = (y0 + ly) as isize;
                let add_y = clamp_local(gy + r_i, h, my0);
                let sub_y = clamp_local(gy - 1 - r_i, h, my0);
                if add_y != sub_y {
                    let r_add = &scratch.hab[add_y * tw..(add_y + 1) * tw];
                    let r_sub = &scratch.hab[sub_y * tw..(sub_y + 1) * tw];
                    for ((a, p), m) in v6.iter_mut().zip(r_add.iter()).zip(r_sub.iter()) {
                        add_sub(a, p, m);
                    }
                }
            }
            let o_row =
                &scratch.outer[(oy_off + ly) * hw + ox_off..(oy_off + ly) * hw + ox_off + tw];
            let s_row = &src[(y0 + ly) * w + x0..(y0 + ly) * w + x0 + tw];
            let d_row = tile_out.row_mut(ly);
            for (((dst, acc), &op), &sp) in d_row
                .iter_mut()
                .zip(v6.iter())
                .zip(o_row.iter())
                .zip(s_row.iter())
            {
                *dst = apply_guided_px(acc, inv_win, ref_px, op, sp[3], detail_gain);
            }
        }
    }
}

fn run_guided_into(
    params: GuidedFilter,
    dims: (u32, u32),
    src: &[[f32; 4]],
    guide: &[[f32; 4]],
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    if params.is_identity() {
        return run_sanitize_identity(dims, src, out, options, budget, false);
    }
    let sdims = GuidedFxDims::compute(dims.0, dims.1, params.radius)?;
    let img_dims = (dims.0 as usize, dims.1 as usize);
    run_tiled_with_scratch(
        dims,
        out,
        options,
        sdims.total_bytes,
        budget,
        |b| GuidedFxScratch::alloc(&sdims, b),
        |scratch, job, tile_out| {
            run_guided_tile(params, img_dims, src, guide, job, scratch, tile_out);
            Ok(())
        },
    )
}

// ============================================================================
// 2. BilateralFilter (halo-padded 256×256 tiled, FMA-free fast_exp2)
// ============================================================================

fn run_bilateral_into(
    params: BilateralFilter,
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    if params.is_identity() {
        return run_sanitize_identity(dims, src, out, options, budget, false);
    }
    let r = params.radius as usize;
    let side = 2 * r + 1;
    let ss = f64::from(params.sigma_spatial);
    let inv_two_ss2 = 1.0 / (2.0 * ss * ss);
    let mut ws = [0.0f32; MAX_BILATERAL_TAPS];
    for dy in 0..side {
        let fy = (dy as f64) - (r as f64);
        for dx in 0..side {
            let fx = (dx as f64) - (r as f64);
            let d2 = fx * fx + fy * fy;
            ws[dy * side + dx] = if d2 == 0.0 {
                1.0
            } else if inv_two_ss2.is_finite() {
                (-d2 * inv_two_ss2).exp() as f32
            } else {
                0.0
            };
        }
    }
    let sr = f64::from(params.sigma_range);
    let neg_k_f64 = -core::f64::consts::LOG2_E / (2.0 * sr * sr);
    let exact_only = !neg_k_f64.is_finite() || neg_k_f64 < BILATERAL_MIN_NEG_LOG2_SCALE;
    let neg_k = if exact_only { 0.0f32 } else { neg_k_f64 as f32 };
    let max_d2 = if exact_only {
        0.0f32
    } else if neg_k_f64 < BILATERAL_EXP2_CUTOFF / f64::from(BILATERAL_MAX_D2_CAP) {
        (BILATERAL_EXP2_CUTOFF / neg_k_f64) as f32
    } else {
        BILATERAL_MAX_D2_CAP
    };

    let w = dims.0 as usize;
    let h = dims.1 as usize;
    let max_pw = w.min(MASK_SUMMARY_TILE_SIZE as usize) + 2 * r;
    let max_ph = h.min(MASK_SUMMARY_TILE_SIZE as usize) + 2 * r;
    let pad_len = max_pw * max_ph;
    let scratch_bytes = checked_bytes(pad_len, core::mem::size_of::<[f32; 4]>(), "bilateral_pad")?;
    let ws_ref = &ws[..side * side];

    run_tiled_with_scratch(
        dims,
        out,
        options,
        scratch_bytes,
        budget,
        |b| try_alloc_filled(pad_len, [0.0f32; 4], b, scratch_bytes),
        |pad, job, mut tile_out| {
            let rect = job.rect.tile;
            let x0 = rect.x as usize;
            let y0 = rect.y as usize;
            let tw = rect.width as usize;
            let th = rect.height as usize;
            let pw = tw + 2 * r;
            let ph = th + 2 * r;
            let max_y = h - 1;
            for py in 0..ph {
                let gy = (y0 + py).saturating_sub(r).min(max_y);
                fill_padded_row(
                    &src[gy * w..(gy + 1) * w],
                    x0,
                    tw,
                    r,
                    &mut pad[py * pw..(py + 1) * pw],
                    true,
                );
            }
            for ly in 0..th {
                let c_row = &pad[(ly + r) * pw + r..(ly + r) * pw + r + tw];
                let d_row = tile_out.row_mut(ly);
                for (lx, (dst, &cp)) in d_row.iter_mut().zip(c_row.iter()).enumerate() {
                    let mut ar = 0.0f32;
                    let mut ag = 0.0f32;
                    let mut ab = 0.0f32;
                    let mut wsum = 0.0f32;
                    for ky in 0..side {
                        let p_row = &pad[(ly + ky) * pw + lx..(ly + ky) * pw + lx + side];
                        let w_row = &ws_ref[ky * side..(ky + 1) * side];
                        for (&qp, &w_s) in p_row.iter().zip(w_row.iter()) {
                            if w_s == 0.0 {
                                continue;
                            }
                            let dr = qp[0] - cp[0];
                            let dg = qp[1] - cp[1];
                            let db = qp[2] - cp[2];
                            let d2 = (dr * dr + dg * dg) + db * db;
                            let w_r = if d2 == 0.0 {
                                1.0
                            } else if exact_only || d2 > max_d2 {
                                0.0
                            } else {
                                fast_exp2(d2 * neg_k)
                            };
                            let wt = w_s * w_r;
                            ar += wt * qp[0];
                            ag += wt * qp[1];
                            ab += wt * qp[2];
                            wsum += wt;
                        }
                    }
                    let inv = if wsum > 0.0 { 1.0 / wsum } else { 0.0 };
                    *dst = [
                        clamp_finite(ar * inv),
                        clamp_finite(ag * inv),
                        clamp_finite(ab * inv),
                        cp[3],
                    ];
                }
            }
            Ok(())
        },
    )
}

// ============================================================================
// 3–5. Separable Gaussian primitives: BandpassDetail, UnsharpMask, HighPass
// ============================================================================

#[derive(Clone, Copy)]
struct HalfKernel {
    radius: usize,
    weights: [f32; MAX_GAUSS_HALF_TAPS],
}

impl HalfKernel {
    const EMPTY: Self = Self {
        radius: 0,
        weights: [0.0; MAX_GAUSS_HALF_TAPS],
    };

    fn from_sigma(sigma: f32) -> Self {
        let full = gaussian_kernel_1d(sigma);
        let r = full.len() / 2;
        let mut weights = [0.0f32; MAX_GAUSS_HALF_TAPS];
        let len = (r + 1).min(MAX_GAUSS_HALF_TAPS);
        weights[..len].copy_from_slice(&full[r..r + len]);
        Self {
            radius: len - 1,
            weights,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f32] {
        &self.weights[..=self.radius]
    }
}

#[derive(Clone, Copy)]
struct BandpassTerm {
    weight: f32,
    half: HalfKernel,
}

impl BandpassTerm {
    const EMPTY: Self = Self {
        weight: 0.0,
        half: HalfKernel::EMPTY,
    };
}

struct BandpassPlan {
    bias: f32,
    w_src: f32,
    terms: [BandpassTerm; 3],
    count: usize,
    max_radius: usize,
}

struct GaussScratch {
    pad_row: Vec<[f32; 4]>,
    horiz: Vec<[f32; 4]>,
    blur_row: Vec<[f32; 4]>,
}

impl GaussScratch {
    fn dims(width: u32, height: u32, max_r: usize) -> ImgResult<(usize, usize, usize, u64)> {
        let tw = (width as usize).min(MASK_SUMMARY_TILE_SIZE as usize);
        let th = (height as usize).min(MASK_SUMMARY_TILE_SIZE as usize);
        let pad_len = tw + 2 * max_r;
        let horiz_len = tw * (th + 2 * max_r);
        let blur_len = tw;
        let total_elems = pad_len
            .checked_add(horiz_len)
            .and_then(|s| s.checked_add(blur_len))
            .ok_or_else(|| ImgError::overflow("gauss_fx_elems", Some(horiz_len as u64), None))?;
        let bytes = checked_bytes(total_elems, core::mem::size_of::<[f32; 4]>(), "gauss_fx")?;
        Ok((pad_len, horiz_len, blur_len, bytes))
    }

    fn alloc(lens: (usize, usize, usize, u64), budget: &ResourceBudget) -> ImgResult<Self> {
        let (pad_len, horiz_len, blur_len, bytes) = lens;
        Ok(Self {
            pad_row: try_alloc_filled(pad_len, [0.0; 4], budget, bytes)?,
            horiz: try_alloc_filled(horiz_len, [0.0; 4], budget, bytes)?,
            blur_row: try_alloc_filled(blur_len, [0.0; 4], budget, bytes)?,
        })
    }
}

fn convolve_tile_horiz(
    src: &[[f32; 4]],
    img_dims: (usize, usize),
    rect: (usize, usize, usize, usize),
    half: &HalfKernel,
    scratch: &mut GaussScratch,
    conv_h: ConvolveSymHFn,
) {
    let (w, h) = img_dims;
    let (x0, y0, tw, th) = rect;
    let r = half.radius;
    let pw = tw + 2 * r;
    let ph = th + 2 * r;
    let max_y = h - 1;
    let hw = half.as_slice();
    for py in 0..ph {
        let gy = (y0 + py).saturating_sub(r).min(max_y);
        fill_padded_row(
            &src[gy * w..(gy + 1) * w],
            x0,
            tw,
            r,
            &mut scratch.pad_row[..pw],
            false,
        );
        conv_h(
            &scratch.pad_row[..pw],
            &mut scratch.horiz[py * tw..(py + 1) * tw],
            hw,
        );
    }
}

#[derive(Clone, Copy)]
enum GaussMode {
    Unsharp(UnsharpMask),
    HighPass(HighPass),
}

#[inline(always)]
fn unsharp_channel(s: f32, b: f32, amount: f32, threshold: f32) -> f32 {
    let diff = s - b;
    if threshold == 0.0 {
        return clamp_finite(s + amount * diff);
    }
    let ad = f32::from_bits(diff.to_bits() & 0x7fff_ffff);
    if ad <= threshold {
        s
    } else {
        let excess = if diff >= 0.0 {
            ad - threshold
        } else {
            -(ad - threshold)
        };
        clamp_finite(s + amount * excess)
    }
}

fn run_gauss_single_into(
    mode: GaussMode,
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    kernels: SpatialFxKernels,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    let sigma = match mode {
        GaussMode::Unsharp(p) => {
            if p.is_identity() {
                return run_sanitize_identity(dims, src, out, options, budget, false);
            }
            p.radius
        }
        GaussMode::HighPass(p) => {
            if p.is_neutral() {
                let w = dims.0 as usize;
                return run_pointwise_row(dims, out, options, budget, |x0, y, row_out| {
                    let off = (y as usize) * w + (x0 as usize);
                    let rlen = row_out.len();
                    for (d, &s) in row_out.iter_mut().zip(src[off..off + rlen].iter()) {
                        *d = [
                            HIGH_PASS_NEUTRAL,
                            HIGH_PASS_NEUTRAL,
                            HIGH_PASS_NEUTRAL,
                            s[3],
                        ];
                    }
                });
            }
            p.radius
        }
    };

    let half = HalfKernel::from_sigma(sigma);
    let r = half.radius;
    let lens = GaussScratch::dims(dims.0, dims.1, r)?;
    let img_dims = (dims.0 as usize, dims.1 as usize);
    let w = img_dims.0;

    run_tiled_with_scratch(
        dims,
        out,
        options,
        lens.3,
        budget,
        |b| GaussScratch::alloc(lens, b),
        |scratch, job, mut tile_out| {
            let tr = job.rect.tile;
            let (x0, y0, tw, th) = (
                tr.x as usize,
                tr.y as usize,
                tr.width as usize,
                tr.height as usize,
            );
            convolve_tile_horiz(
                src,
                img_dims,
                (x0, y0, tw, th),
                &half,
                scratch,
                kernels.convolve_sym_h,
            );
            let hw = half.as_slice();
            let span_rows = 2 * r + 1;
            for ly in 0..th {
                let slice = &scratch.horiz[ly * tw..(ly + span_rows) * tw];
                let blur = &mut scratch.blur_row[..tw];
                (kernels.convolve_sym_v)(slice, tw, blur, hw);
                let s_row = &src[(y0 + ly) * w + x0..(y0 + ly) * w + x0 + tw];
                let d_row = tile_out.row_mut(ly);
                match mode {
                    GaussMode::Unsharp(p) => {
                        for ((d, &sp), &bp) in d_row.iter_mut().zip(s_row.iter()).zip(blur.iter()) {
                            *d = [
                                unsharp_channel(
                                    sanitize_spatial_sample(sp[0]),
                                    bp[0],
                                    p.amount,
                                    p.threshold,
                                ),
                                unsharp_channel(
                                    sanitize_spatial_sample(sp[1]),
                                    bp[1],
                                    p.amount,
                                    p.threshold,
                                ),
                                unsharp_channel(
                                    sanitize_spatial_sample(sp[2]),
                                    bp[2],
                                    p.amount,
                                    p.threshold,
                                ),
                                sp[3],
                            ];
                        }
                    }
                    GaussMode::HighPass(p) => {
                        for ((d, &sp), &bp) in d_row.iter_mut().zip(s_row.iter()).zip(blur.iter()) {
                            *d = [
                                clamp01_pos(
                                    HIGH_PASS_NEUTRAL
                                        + p.contrast * (sanitize_spatial_sample(sp[0]) - bp[0]),
                                ),
                                clamp01_pos(
                                    HIGH_PASS_NEUTRAL
                                        + p.contrast * (sanitize_spatial_sample(sp[1]) - bp[1]),
                                ),
                                clamp01_pos(
                                    HIGH_PASS_NEUTRAL
                                        + p.contrast * (sanitize_spatial_sample(sp[2]) - bp[2]),
                                ),
                                sp[3],
                            ];
                        }
                    }
                }
            }
            Ok(())
        },
    )
}

fn run_bandpass_into(
    params: BandpassDetail,
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    kernels: SpatialFxKernels,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    if params.is_identity() {
        return run_sanitize_identity(dims, src, out, options, budget, false);
    }
    let plan = params.build_plan();
    let w = dims.0 as usize;
    if plan.count == 0 {
        let bias = plan.bias;
        let ws = plan.w_src;
        return run_pointwise_row(dims, out, options, budget, |x0, y, row_out| {
            let off = (y as usize) * w + (x0 as usize);
            let rlen = row_out.len();
            for (d, &sp) in row_out.iter_mut().zip(src[off..off + rlen].iter()) {
                *d = [
                    clamp_finite(bias + ws * sanitize_spatial_sample(sp[0])),
                    clamp_finite(bias + ws * sanitize_spatial_sample(sp[1])),
                    clamp_finite(bias + ws * sanitize_spatial_sample(sp[2])),
                    sp[3],
                ];
            }
        });
    }

    let lens = GaussScratch::dims(dims.0, dims.1, plan.max_radius)?;
    let img_dims = (w, dims.1 as usize);
    let plan_ref = &plan;

    run_tiled_with_scratch(
        dims,
        out,
        options,
        lens.3,
        budget,
        |b| GaussScratch::alloc(lens, b),
        |scratch, job, mut tile_out| {
            let tr = job.rect.tile;
            let (x0, y0, tw, th) = (
                tr.x as usize,
                tr.y as usize,
                tr.width as usize,
                tr.height as usize,
            );
            let bias = plan_ref.bias;
            let ws = plan_ref.w_src;
            for ly in 0..th {
                let s_row = &src[(y0 + ly) * w + x0..(y0 + ly) * w + x0 + tw];
                let d_row = tile_out.row_mut(ly);
                for (d, &sp) in d_row.iter_mut().zip(s_row.iter()) {
                    *d = [
                        bias + ws * sanitize_spatial_sample(sp[0]),
                        bias + ws * sanitize_spatial_sample(sp[1]),
                        bias + ws * sanitize_spatial_sample(sp[2]),
                        sp[3],
                    ];
                }
            }
            for term in &plan_ref.terms[..plan_ref.count] {
                convolve_tile_horiz(
                    src,
                    img_dims,
                    (x0, y0, tw, th),
                    &term.half,
                    scratch,
                    kernels.convolve_sym_h,
                );
                let hw = term.half.as_slice();
                let span_rows = 2 * term.half.radius + 1;
                let wt = term.weight;
                for ly in 0..th {
                    let slice = &scratch.horiz[ly * tw..(ly + span_rows) * tw];
                    let blur = &mut scratch.blur_row[..tw];
                    (kernels.convolve_sym_v)(slice, tw, blur, hw);
                    let d_row = tile_out.row_mut(ly);
                    for (d, &bp) in d_row.iter_mut().zip(blur.iter()) {
                        d[0] = clamp_finite(d[0] + wt * bp[0]);
                        d[1] = clamp_finite(d[1] + wt * bp[1]);
                        d[2] = clamp_finite(d[2] + wt * bp[2]);
                    }
                }
            }
            Ok(())
        },
    )
}

// ============================================================================
// 6. MedianFilter (3×3 sorting network, 5×5 forgetful selection, r<=7 exact)
// ============================================================================

fn run_median_into(
    params: MedianFilter,
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    kernels: SpatialFxKernels,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    if params.is_identity() {
        return run_sanitize_identity(dims, src, out, options, budget, false);
    }
    let r = params.radius as usize;
    let w = dims.0 as usize;
    let h = dims.1 as usize;
    let max_pw = w.min(MASK_SUMMARY_TILE_SIZE as usize) + 2 * r;
    let max_ph = h.min(MASK_SUMMARY_TILE_SIZE as usize) + 2 * r;
    let pad_len = max_pw * max_ph;
    let scratch_bytes = checked_bytes(pad_len, core::mem::size_of::<[f32; 4]>(), "median_pad")?;

    run_tiled_with_scratch(
        dims,
        out,
        options,
        scratch_bytes,
        budget,
        |b| try_alloc_filled(pad_len, [0.0f32; 4], b, scratch_bytes),
        |pad, job, mut tile_out| {
            let tr = job.rect.tile;
            let (x0, y0, tw, th) = (
                tr.x as usize,
                tr.y as usize,
                tr.width as usize,
                tr.height as usize,
            );
            let pw = tw + 2 * r;
            let ph = th + 2 * r;
            let max_y = h - 1;
            for py in 0..ph {
                let gy = (y0 + py).saturating_sub(r).min(max_y);
                fill_padded_row(
                    &src[gy * w..(gy + 1) * w],
                    x0,
                    tw,
                    r,
                    &mut pad[py * pw..(py + 1) * pw],
                    true,
                );
            }
            if r == 1 {
                for ly in 0..th {
                    let r0 = &pad[ly * pw..(ly + 1) * pw];
                    let r1 = &pad[(ly + 1) * pw..(ly + 2) * pw];
                    let r2 = &pad[(ly + 2) * pw..(ly + 3) * pw];
                    (kernels.median3x3_row)(r0, r1, r2, tile_out.row_mut(ly));
                }
            } else if r == 2 {
                for ly in 0..th {
                    let d_row = tile_out.row_mut(ly);
                    for (lx, dst) in d_row.iter_mut().enumerate() {
                        let mut vr = [0.0f32; 25];
                        let mut vg = [0.0f32; 25];
                        let mut vb = [0.0f32; 25];
                        for ky in 0..5 {
                            let row = &pad[(ly + ky) * pw + lx..(ly + ky) * pw + lx + 5];
                            let base = ky * 5;
                            for (kx, &px) in row.iter().enumerate() {
                                vr[base + kx] = px[0];
                                vg[base + kx] = px[1];
                                vb[base + kx] = px[2];
                            }
                        }
                        let alpha = pad[(ly + 2) * pw + lx + 2][3];
                        *dst = [median25(&vr), median25(&vg), median25(&vb), alpha];
                    }
                }
            } else {
                let side = 2 * r + 1;
                let count = side * side;
                let mid = count / 2;
                let mut vr = [0.0f32; MAX_MEDIAN_WINDOW];
                let mut vg = [0.0f32; MAX_MEDIAN_WINDOW];
                let mut vb = [0.0f32; MAX_MEDIAN_WINDOW];
                for ly in 0..th {
                    let d_row = tile_out.row_mut(ly);
                    for (lx, dst) in d_row.iter_mut().enumerate() {
                        let mut idx = 0usize;
                        for ky in 0..side {
                            let row = &pad[(ly + ky) * pw + lx..(ly + ky) * pw + lx + side];
                            for &px in row {
                                vr[idx] = px[0];
                                vg[idx] = px[1];
                                vb[idx] = px[2];
                                idx += 1;
                            }
                        }
                        let (_, &mut mr, _) =
                            vr[..count].select_nth_unstable_by(mid, f32::total_cmp);
                        let (_, &mut mg, _) =
                            vg[..count].select_nth_unstable_by(mid, f32::total_cmp);
                        let (_, &mut mb, _) =
                            vb[..count].select_nth_unstable_by(mid, f32::total_cmp);
                        let alpha = pad[(ly + r) * pw + lx + r][3];
                        *dst = [mr, mg, mb, alpha];
                    }
                }
            }
            Ok(())
        },
    )
}

// ============================================================================
// 7–8. MotionBlur & RadialBlur (clamped-border bilinear, zero-scratch tiled)
// ============================================================================

#[inline(always)]
fn sample_bilinear_clamped(src: &[[f32; 4]], w: usize, h: usize, sx: f32, sy: f32) -> [f32; 4] {
    let max_x = w - 1;
    let max_y = h - 1;
    let cx = if sx.is_finite() {
        sx.clamp(0.0, max_x as f32)
    } else {
        0.0
    };
    let cy = if sy.is_finite() {
        sy.clamp(0.0, max_y as f32)
    } else {
        0.0
    };
    let fx0 = cx.floor();
    let fy0 = cy.floor();
    let x0 = (fx0 as usize).min(max_x);
    let y0 = (fy0 as usize).min(max_y);
    let x1 = (x0 + 1).min(max_x);
    let y1 = (y0 + 1).min(max_y);
    let tx = clamp01_pos(cx - fx0);
    let ty = clamp01_pos(cy - fy0);
    let omx = 1.0 - tx;
    let omy = 1.0 - ty;

    let r0 = y0 * w;
    let r1 = y1 * w;
    let p00 = sanitize_rgba_resample(src[r0 + x0]);
    let p10 = sanitize_rgba_resample(src[r0 + x1]);
    let p01 = sanitize_rgba_resample(src[r1 + x0]);
    let p11 = sanitize_rgba_resample(src[r1 + x1]);

    let w00 = omx * omy;
    let w10 = tx * omy;
    let w01 = omx * ty;
    let w11 = tx * ty;
    [
        (w00 * p00[0] + w10 * p10[0]) + (w01 * p01[0] + w11 * p11[0]),
        (w00 * p00[1] + w10 * p10[1]) + (w01 * p01[1] + w11 * p11[1]),
        (w00 * p00[2] + w10 * p10[2]) + (w01 * p01[2] + w11 * p11[2]),
        (w00 * p00[3] + w10 * p10[3]) + (w01 * p01[3] + w11 * p11[3]),
    ]
}

fn run_motion_blur_into(
    params: MotionBlur,
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    if params.is_identity() {
        return run_sanitize_identity(dims, src, out, options, budget, true);
    }
    let count = params.sample_count();
    let half_steps = (count - 1) / 2;
    let half_dist = 0.5 * f64::from(params.distance);
    let (sin_a, cos_a) = f64::from(params.angle_rad).sin_cos();
    let mut offsets = [(0.0f32, 0.0f32); MAX_MOTION_SAMPLES];
    for (k, slot) in offsets[..count].iter_mut().enumerate() {
        let t = ((k as f64) - (half_steps as f64)) / (half_steps as f64) * half_dist;
        *slot = ((t * cos_a) as f32, (t * sin_a) as f32);
    }
    let taps = &offsets[..count];
    let inv = (1.0 / (count as f64)) as f32;
    let w = dims.0 as usize;
    let h = dims.1 as usize;

    run_pointwise_row(dims, out, options, budget, |x0, y, row_out| {
        let fy = y as f32;
        for (i, dst) in row_out.iter_mut().enumerate() {
            let fx = (x0 as usize + i) as f32;
            let mut acc = [0.0f32; 4];
            for &(dx, dy) in taps {
                let s = sample_bilinear_clamped(src, w, h, fx + dx, fy + dy);
                acc[0] += s[0];
                acc[1] += s[1];
                acc[2] += s[2];
                acc[3] += s[3];
            }
            *dst = [
                clamp_finite(acc[0] * inv),
                clamp_finite(acc[1] * inv),
                clamp_finite(acc[2] * inv),
                clamp01_pos(acc[3] * inv),
            ];
        }
    })
}

fn run_radial_blur_into(
    params: RadialBlur,
    dims: (u32, u32),
    src: &[[f32; 4]],
    out: &mut [[f32; 4]],
    options: SpatialFxOptions<'_>,
    budget: &ResourceBudget,
) -> ImgResult<SparseTileStats> {
    if params.is_identity() {
        return run_sanitize_identity(dims, src, out, options, budget, true);
    }
    let steps = params.steps as usize;
    let denom = (steps - 1) as f64;
    let zoom = f64::from(params.zoom);
    let spin = f64::from(params.spin_rad);
    let mut xforms = [(1.0f32, 0.0f32); MAX_RADIAL_BLUR_STEPS as usize];
    for (k, slot) in xforms[..steps].iter_mut().enumerate() {
        let u = (k as f64) / denom - 0.5;
        let scale = 1.0 + u * zoom;
        let (sin_t, cos_t) = (u * spin).sin_cos();
        *slot = ((scale * cos_t) as f32, (scale * sin_t) as f32);
    }
    let taps = &xforms[..steps];
    let inv = (1.0 / (steps as f64)) as f32;
    let w = dims.0 as usize;
    let h = dims.1 as usize;
    let cx = (f64::from(params.center[0]) * (w as f64)) as f32;
    let cy = (f64::from(params.center[1]) * (h as f64)) as f32;
    let cx_m = cx - 0.5;
    let cy_m = cy - 0.5;

    run_pointwise_row(dims, out, options, budget, |x0, y, row_out| {
        let dy = ((y as f32) + 0.5) - cy;
        for (i, dst) in row_out.iter_mut().enumerate() {
            let dx = (((x0 as usize + i) as f32) + 0.5) - cx;
            let mut acc = [0.0f32; 4];
            for &(sc, ss) in taps {
                let sx = cx_m + (dx * sc - dy * ss);
                let sy = cy_m + (dx * ss + dy * sc);
                let s = sample_bilinear_clamped(src, w, h, sx, sy);
                acc[0] += s[0];
                acc[1] += s[1];
                acc[2] += s[2];
                acc[3] += s[3];
            }
            *dst = [
                clamp_finite(acc[0] * inv),
                clamp_finite(acc[1] * inv),
                clamp_finite(acc[2] * inv),
                clamp01_pos(acc[3] * inv),
            ];
        }
    })
}
