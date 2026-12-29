//! Deterministic, pure-image programmatic cull telemetry (`#![forbid(unsafe_code)]`).
//!
//! Computes zero-ML, `ResourceBudget`-bounded focus/sharpness (global, coarse
//! 2x2, center, and `8x8` spatial grid Laplacian variance + Tenengrad),
//! directional motion-blur anisotropy (2x2 Sobel structure tensor), exposure
//! health (per-channel/any/all clipping & shadow crush + `p1..p99` luminance
//! percentiles), 64-bit `pHash` and `dHash` perceptual hashes with deterministic
//! Hamming clustering, and optional flat-patch high-frequency MAD noise
//! estimation (Immerkaer 3x3 kernel).
//!
//! Strictly pure-image: zero catalog, database, filesystem, or ML abstractions.

use core::f64::consts::{FRAC_PI_2, PI};

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::color::srgb_to_linear_channel;

/// Spatial grid edge length for per-region sharpness scoring (`8x8`).
pub const CULL_GRID_SIZE: usize = 8;
/// Maximum number of hashes accepted by [`cluster_hashes_hamming`] to bound
/// worst-case `O(N * K)` work.
pub const MAX_CLUSTER_HASHES: usize = 16_384;

const SDR_HIST_BINS: usize = 4_096;
const HDR_HIST_BINS: usize = 1_024;
const TOTAL_HIST_BINS: usize = SDR_HIST_BINS + HDR_HIST_BINS;
const HDR_MAX_LOG2: f64 = 16.0; // covers (1.0, 65536.0]
const MAX_LUMA_CLAMP: f32 = 65_536.0;
const NOISE_PATCH_EDGE: usize = 8;
const MAX_AXIS_RATIO: f64 = 1_000.0;
/// `1.4826 / sqrt(36)`: converts median(|Immerkaer 3x3 response|) to Gaussian sigma.
const IMMERKAER_MAD_TO_SIGMA: f32 = 1.482_602_2 / 6.0;

/// Options controlling [`compute_cull_telemetry`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CullOptions {
    /// `true` when input RGB is already linear light (default); `false` applies
    /// the IEC 61966-2-1 sRGB EOTF before computing Rec.709 luminance.
    pub input_is_linear: bool,
    /// Per-channel threshold at or above which an input RGB sample counts as a
    /// clipped highlight (default `0.99`).
    pub highlight_clip_threshold: f32,
    /// Per-channel threshold at or below which an input RGB sample counts as a
    /// crushed shadow (default `0.005`).
    pub shadow_crush_threshold: f32,
    /// When `true`, compute the optional flat-patch high-frequency MAD noise
    /// estimate ([`CullTelemetry::noise_mad`]).
    pub compute_noise: bool,
}

impl Default for CullOptions {
    fn default() -> Self {
        Self {
            input_is_linear: true,
            highlight_clip_threshold: 0.99,
            shadow_crush_threshold: 0.005,
            compute_noise: false,
        }
    }
}

impl CullOptions {
    /// Validate that thresholds are finite and `0.0 <= shadow < highlight`.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.shadow_crush_threshold.is_finite()
            || !self.highlight_clip_threshold.is_finite()
            || self.shadow_crush_threshold < 0.0
            || self.shadow_crush_threshold >= self.highlight_clip_threshold
        {
            return Err(ImgError::malformed(
                format!(
                    "cull thresholds must satisfy 0 <= shadow ({}) < highlight ({}) and be finite",
                    self.shadow_crush_threshold, self.highlight_clip_threshold
                ),
                None,
            ));
        }
        Ok(())
    }
}

/// Multi-scale and spatially resolved focus/sharpness metrics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SharpnessTelemetry {
    /// Global variance of the 4-neighbor discrete Laplacian over interior pixels.
    pub global_laplacian_var: f32,
    /// Global mean squared Sobel gradient magnitude (`gx^2 + gy^2`, normalized by `1/16`).
    pub global_tenengrad: f32,
    /// Laplacian variance on the 2x2 box-downsampled luminance image (`0.0` if `< 6x6`).
    pub coarse_laplacian_var: f32,
    /// Laplacian variance over the central 50%x50% region (grid cells `2..6 x 2..6`).
    pub center_laplacian_var: f32,
    /// Mean Tenengrad over the central 50%x50% region (grid cells `2..6 x 2..6`).
    pub center_tenengrad: f32,
    /// Per-cell Laplacian variance indexed `[gy][gx]`.
    pub grid_laplacian_var: [[f32; CULL_GRID_SIZE]; CULL_GRID_SIZE],
    /// Per-cell mean Tenengrad indexed `[gy][gx]`.
    pub grid_tenengrad: [[f32; CULL_GRID_SIZE]; CULL_GRID_SIZE],
    /// `(gx, gy)` index of the sharpest cell by `grid_tenengrad` (ties break row-major).
    pub peak_grid_cell: (u8, u8),
}

/// Directional gradient anisotropy indicator derived from the 2x2 Sobel structure tensor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MotionBlurTelemetry {
    /// Coherence `(lambda1 - lambda2) / (lambda1 + lambda2)` in `[0, 1]`.
    /// Near `0` for flat or isotropic blur/defocus; near `1` for strongly
    /// directional streaks or 1D camera shake.
    pub anisotropy: f32,
    /// `sqrt(lambda1 / lambda2)` clamped to `[1, 1000]` (gradient-strength ratio).
    pub axis_ratio: f32,
    /// Inferred motion-blur streak orientation (weakest-gradient axis) in `[-pi/2, pi/2]`.
    pub blur_angle_rad: f32,
    /// Mean trace `(Jxx + Jyy) / N` of the Sobel structure tensor.
    pub gradient_energy: f32,
}

/// Key luminance percentiles (`p1, p5, p25, p50, p75, p95, p99`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LumaPercentiles {
    pub p1: f32,
    pub p5: f32,
    pub p25: f32,
    pub p50: f32,
    pub p75: f32,
    pub p95: f32,
    pub p99: f32,
}

/// Clipping, shadow-crush, and luminance-distribution metrics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExposureTelemetry {
    /// Percentage (`0..=100`) of pixels clipped per `[R, G, B]` channel.
    pub clipped_highlight_pct_rgb: [f32; 3],
    /// Percentage (`0..=100`) of pixels with at least one RGB channel clipped.
    pub clipped_highlight_any_pct: f32,
    /// Percentage (`0..=100`) of pixels with all three RGB channels clipped.
    pub clipped_highlight_all_pct: f32,
    /// Percentage (`0..=100`) of pixels crushed per `[R, G, B]` channel.
    pub crushed_shadow_pct_rgb: [f32; 3],
    /// Percentage (`0..=100`) of pixels with at least one RGB channel crushed.
    pub crushed_shadow_any_pct: f32,
    /// Percentage (`0..=100`) of pixels with all three RGB channels crushed.
    pub crushed_shadow_all_pct: f32,
    /// Key linear Rec.709 luminance percentiles.
    pub percentiles: LumaPercentiles,
    /// Mean linear Rec.709 luminance (clamped to `[0, 65536]`, `NaN` treated as `0`).
    pub mean_luma: f32,
    /// Count of pixels containing at least one non-finite (`NaN`/`±Inf`) RGB sample.
    pub non_finite_pixels: u64,
}

/// Complete deterministic cull telemetry for a single image frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CullTelemetry {
    pub width: u32,
    pub height: u32,
    pub sharpness: SharpnessTelemetry,
    pub motion_blur: MotionBlurTelemetry,
    pub exposure: ExposureTelemetry,
    /// 64-bit DCT perceptual hash (32x32 area-averaged luma, top-left 8x8 DCT;
    /// bit 0 is always `0` to exclude DC, bits `1..64` compare the 63 AC
    /// coefficients against their median for brightness/contrast invariance).
    pub phash: u64,
    /// 64-bit horizontal difference hash (9x8 area-averaged luma,
    /// bit `y * 8 + x` set when `grid[y][x] > grid[y][x + 1]`).
    pub dhash: u64,
    /// Optional flat-patch Gaussian-equivalent noise sigma estimate via MAD of
    /// the Immerkaer 3x3 high-pass kernel (`None` unless `compute_noise` is set).
    pub noise_mad: Option<f32>,
}

/// A deterministic near-duplicate cluster produced by [`cluster_hashes_hamming`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HashCluster {
    /// Index into the input slice of the cluster's leader/representative hash.
    pub representative: usize,
    /// Sorted indices of all members (every member is within `max_distance` of
    /// `representative`).
    pub members: Vec<usize>,
}

fn alloc_filled<T: Copy>(len: usize, fill: T, budget: &ResourceBudget) -> ImgResult<Vec<T>> {
    let bytes = (len as u64)
        .checked_mul(core::mem::size_of::<T>() as u64)
        .ok_or_else(|| ImgError::overflow("cull_alloc", Some(len as u64), None))?;
    budget.check_alloc_bytes(bytes)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
    })?;
    v.resize(len, fill);
    Ok(v)
}

#[inline]
fn sanitize_channel_for_luma(v: f32, is_linear: bool) -> f32 {
    let clamped = if v.is_nan() || v <= 0.0 {
        0.0
    } else if v.is_infinite() || v > MAX_LUMA_CLAMP {
        MAX_LUMA_CLAMP
    } else {
        v
    };
    if is_linear {
        clamped
    } else {
        srgb_to_linear_channel(clamped).min(MAX_LUMA_CLAMP)
    }
}

#[inline]
fn luma_to_bin(y: f32) -> usize {
    if y <= 0.0 {
        0
    } else if y <= 1.0 {
        ((y * ((SDR_HIST_BINS - 1) as f32)).round() as usize).min(SDR_HIST_BINS - 1)
    } else {
        let lg = f64::from(y.min(MAX_LUMA_CLAMP)).log2();
        let idx = ((lg / HDR_MAX_LOG2) * (HDR_HIST_BINS as f64)) as usize;
        SDR_HIST_BINS + idx.min(HDR_HIST_BINS - 1)
    }
}

#[inline]
fn bin_to_luma(bin: usize) -> f32 {
    if bin < SDR_HIST_BINS {
        (bin as f32) / ((SDR_HIST_BINS - 1) as f32)
    } else {
        let h = (bin - SDR_HIST_BINS) as f64 + 0.5;
        ((h / (HDR_HIST_BINS as f64)) * HDR_MAX_LOG2).exp2() as f32
    }
}

fn hist_percentile(hist: &[u64; TOTAL_HIST_BINS], total: u64, q: f64) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let rank = ((q * ((total - 1) as f64)).round() as u64).min(total - 1);
    let mut acc = 0u64;
    for (bin, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc > rank {
            return bin_to_luma(bin);
        }
    }
    bin_to_luma(TOTAL_HIST_BINS - 1)
}

#[derive(Clone, Copy, Default)]
struct CellAccum {
    lap_sum: f64,
    lap_sq: f64,
    ten_sum: f64,
    count: u64,
}

impl CellAccum {
    #[inline]
    fn add(&mut self, lap: f64, ten: f64) {
        self.lap_sum += lap;
        self.lap_sq += lap * lap;
        self.ten_sum += ten;
        self.count += 1;
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        self.lap_sum += other.lap_sum;
        self.lap_sq += other.lap_sq;
        self.ten_sum += other.ten_sum;
        self.count += other.count;
    }

    #[inline]
    fn lap_var(self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let inv = 1.0 / (self.count as f64);
        let mean = self.lap_sum * inv;
        let var = (self.lap_sq * inv - mean * mean).max(0.0);
        if var.is_finite() {
            var.min(f64::from(f32::MAX)) as f32
        } else {
            f32::MAX
        }
    }

    #[inline]
    fn ten_mean(self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let m = (self.ten_sum / (self.count as f64)).max(0.0);
        if m.is_finite() {
            m.min(f64::from(f32::MAX)) as f32
        } else {
            f32::MAX
        }
    }
}

/// Area-average (when downsampling) or nearest-center sample (when upsampling)
/// a row-major luminance plane into a fixed `dw x dh` `f64` grid.
fn downsample_luma_grid(luma: &[f32], sw: usize, sh: usize, dw: usize, dh: usize, out: &mut [f64]) {
    for dy in 0..dh {
        let y0 = (dy * sh) / dh;
        let y1 = (((dy + 1) * sh).div_ceil(dh)).clamp(y0 + 1, sh);
        for dx in 0..dw {
            let x0 = (dx * sw) / dw;
            let x1 = (((dx + 1) * sw).div_ceil(dw)).clamp(x0 + 1, sw);
            let mut sum = 0.0f64;
            for y in y0..y1 {
                let row = &luma[y * sw + x0..y * sw + x1];
                for &v in row {
                    sum += f64::from(v);
                }
            }
            let cnt = ((y1 - y0) * (x1 - x0)) as f64;
            out[dy * dw + dx] = sum / cnt;
        }
    }
}

fn compute_phash(luma: &[f32], w: usize, h: usize) -> u64 {
    const N: usize = 32;
    const K: usize = 8;
    let mut grid = [0.0f64; N * N];
    downsample_luma_grid(luma, w, h, N, N, &mut grid);

    let mut cos_tbl = [[0.0f64; N]; K];
    for (u, row) in cos_tbl.iter_mut().enumerate() {
        let factor = PI * (u as f64) / ((2 * N) as f64);
        for (x, slot) in row.iter_mut().enumerate() {
            *slot = (((2 * x + 1) as f64) * factor).cos();
        }
    }

    // Separable 2D DCT-II retaining only the top-left 8x8 frequencies.
    let mut row_dct = [[0.0f64; K]; N];
    for y in 0..N {
        let src = &grid[y * N..(y + 1) * N];
        for u in 0..K {
            let c = &cos_tbl[u];
            let mut acc = 0.0f64;
            for x in 0..N {
                acc += src[x] * c[x];
            }
            row_dct[y][u] = acc;
        }
    }

    let mut dct = [0.0f64; K * K];
    for v in 0..K {
        let cv = &cos_tbl[v];
        for u in 0..K {
            let mut acc = 0.0f64;
            for y in 0..N {
                acc += row_dct[y][u] * cv[y];
            }
            dct[v * K + u] = acc;
        }
    }

    let mut ac = [0.0f64; 63];
    ac.copy_from_slice(&dct[1..64]);
    ac.sort_unstable_by(f64::total_cmp);
    let median = ac[31];
    if ac[62] - ac[0] <= 1e-9 * dct[0].abs().max(1.0) {
        return 0;
    }

    let mut hash = 0u64;
    for (i, &val) in dct.iter().enumerate().skip(1) {
        if val > median {
            hash |= 1u64 << i;
        }
    }
    hash
}

fn compute_dhash(luma: &[f32], w: usize, h: usize) -> u64 {
    let mut grid = [0.0f64; 9 * 8];
    downsample_luma_grid(luma, w, h, 9, 8, &mut grid);
    let mut hash = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            let a = grid[y * 9 + x];
            let b = grid[y * 9 + x + 1];
            let eps = 1e-12 * a.abs().max(b.abs()).max(1.0);
            if a > b + eps {
                hash |= 1u64 << (y * 8 + x);
            }
        }
    }
    hash
}

fn compute_coarse_laplacian_var(luma: &[f32], w: usize, h: usize) -> f32 {
    let cw = w / 2;
    let ch = h / 2;
    if cw < 3 || ch < 3 {
        return 0.0;
    }
    let sample = |cx: usize, cy: usize| -> f64 {
        let x = cx * 2;
        let y = cy * 2;
        let r0 = y * w + x;
        let r1 = (y + 1) * w + x;
        0.25 * (f64::from(luma[r0])
            + f64::from(luma[r0 + 1])
            + f64::from(luma[r1])
            + f64::from(luma[r1 + 1]))
    };
    let mut acc = CellAccum::default();
    for cy in 1..(ch - 1) {
        for cx in 1..(cw - 1) {
            let c = sample(cx, cy);
            let lap =
                sample(cx - 1, cy) + sample(cx + 1, cy) + sample(cx, cy - 1) + sample(cx, cy + 1)
                    - 4.0 * c;
            acc.add(lap, 0.0);
        }
    }
    acc.lap_var()
}

fn compute_flat_patch_noise_mad(
    luma: &[f32],
    w: usize,
    h: usize,
    patches: &mut Vec<(f32, f32)>,
) -> f32 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let immerkaer = |x: usize, y: usize| -> f32 {
        let r0 = (y - 1) * w;
        let r1 = y * w;
        let r2 = (y + 1) * w;
        let v = (luma[r0 + x - 1] - 2.0 * luma[r0 + x] + luma[r0 + x + 1])
            + (-2.0 * luma[r1 + x - 1] + 4.0 * luma[r1 + x] - 2.0 * luma[r1 + x + 1])
            + (luma[r2 + x - 1] - 2.0 * luma[r2 + x] + luma[r2 + x + 1]);
        v.abs()
    };

    if w < NOISE_PATCH_EDGE || h < NOISE_PATCH_EDGE {
        patches.clear();
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                patches.push((0.0, immerkaer(x, y)));
            }
        }
        patches.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let n = patches.len();
        let med = if n.is_multiple_of(2) {
            0.5 * (patches[n / 2 - 1].1 + patches[n / 2].1)
        } else {
            patches[n / 2].1
        };
        let sigma = med * IMMERKAER_MAD_TO_SIGMA;
        return if sigma.is_finite() {
            sigma.max(0.0)
        } else {
            0.0
        };
    }

    let px_count = w / NOISE_PATCH_EDGE;
    let py_count = h / NOISE_PATCH_EDGE;
    patches.clear();
    let mut hp = [0.0f32; 36]; // 6x6 interior of each 8x8 patch
    for py in 0..py_count {
        let y0 = py * NOISE_PATCH_EDGE;
        for px in 0..px_count {
            let x0 = px * NOISE_PATCH_EDGE;
            let mut grad_sum = 0.0f32;
            let mut k = 0usize;
            for dy in 1..(NOISE_PATCH_EDGE - 1) {
                let y = y0 + dy;
                for dx in 1..(NOISE_PATCH_EDGE - 1) {
                    let x = x0 + dx;
                    let gx = luma[y * w + x + 1] - luma[y * w + x - 1];
                    let gy = luma[(y + 1) * w + x] - luma[(y - 1) * w + x];
                    grad_sum += gx * gx + gy * gy;
                    hp[k] = immerkaer(x, y);
                    k += 1;
                }
            }
            hp.sort_unstable_by(f32::total_cmp);
            let med = 0.5 * (hp[17] + hp[18]);
            patches.push((grad_sum, med));
        }
    }

    // Select the flattest 20% of patches (at least 1) by gradient energy, then
    // take the median of their per-patch MAD values.
    patches.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let keep = (patches.len() / 5).max(1);
    let flat = &mut patches[..keep];
    flat.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let mad = if keep.is_multiple_of(2) {
        0.5 * (flat[keep / 2 - 1].1 + flat[keep / 2].1)
    } else {
        flat[keep / 2].1
    };
    let sigma = mad * IMMERKAER_MAD_TO_SIGMA;
    if sigma.is_finite() {
        sigma.max(0.0)
    } else {
        0.0
    }
}

/// Compute deterministic programmatic cull telemetry for an interleaved
/// `RGBA_F32` image of size `width x height` under `budget`.
pub fn compute_cull_telemetry(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    options: &CullOptions,
    budget: &ResourceBudget,
) -> ImgResult<CullTelemetry> {
    budget.validate()?;
    options.validate()?;
    let px_u64 = budget.check_dimensions(width, height)?;
    if rgba.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "compute_cull_telemetry pixel buffer length mismatch",
            None,
            px_u64,
            rgba.len() as u64,
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let npx = rgba.len();
    let patch_cap = if !options.compute_noise || w < 3 || h < 3 {
        0
    } else if w >= NOISE_PATCH_EDGE && h >= NOISE_PATCH_EDGE {
        (w / NOISE_PATCH_EDGE) * (h / NOISE_PATCH_EDGE)
    } else {
        (w - 2) * (h - 2)
    };
    let luma_bytes = px_u64
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("cull_luma_bytes", Some(px_u64), Some(4)))?;
    let patch_bytes = (patch_cap as u64)
        .checked_mul(core::mem::size_of::<(f32, f32)>() as u64)
        .ok_or_else(|| ImgError::overflow("cull_patch_bytes", None, None))?;
    let peak = luma_bytes
        .checked_add(patch_bytes)
        .ok_or_else(|| ImgError::overflow("cull_peak_bytes", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let mut luma = alloc_filled(npx, 0.0f32, budget)?;
    let mut hist = [0u64; TOTAL_HIST_BINS];
    let mut clip_rgb = [0u64; 3];
    let mut clip_any = 0u64;
    let mut clip_all = 0u64;
    let mut crush_rgb = [0u64; 3];
    let mut crush_any = 0u64;
    let mut crush_all = 0u64;
    let mut non_finite = 0u64;
    let mut luma_sum = 0.0f64;

    let hi_t = options.highlight_clip_threshold;
    let lo_t = options.shadow_crush_threshold;
    let is_lin = options.input_is_linear;

    for (px, l_out) in rgba.iter().zip(luma.iter_mut()) {
        let mut c_hi = 0u32;
        let mut c_lo = 0u32;
        let mut bad = false;
        for c in 0..3 {
            let v = px[c];
            if !v.is_finite() {
                bad = true;
                if v.is_infinite() && v.is_sign_positive() {
                    clip_rgb[c] += 1;
                    c_hi += 1;
                } else if v.is_infinite() {
                    crush_rgb[c] += 1;
                    c_lo += 1;
                }
            } else {
                if v >= hi_t {
                    clip_rgb[c] += 1;
                    c_hi += 1;
                }
                if v <= lo_t {
                    crush_rgb[c] += 1;
                    c_lo += 1;
                }
            }
        }
        if bad {
            non_finite += 1;
        }
        if c_hi > 0 {
            clip_any += 1;
            if c_hi == 3 {
                clip_all += 1;
            }
        }
        if c_lo > 0 {
            crush_any += 1;
            if c_lo == 3 {
                crush_all += 1;
            }
        }
        let r = sanitize_channel_for_luma(px[0], is_lin);
        let g = sanitize_channel_for_luma(px[1], is_lin);
        let b = sanitize_channel_for_luma(px[2], is_lin);
        let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, MAX_LUMA_CLAMP);
        *l_out = y;
        luma_sum += f64::from(y);
        hist[luma_to_bin(y)] += 1;
    }

    // Single-pass Laplacian, Sobel Tenengrad, 8x8 grid, and 2x2 structure tensor.
    let mut grid = [[CellAccum::default(); CULL_GRID_SIZE]; CULL_GRID_SIZE];
    let mut jxx = 0.0f64;
    let mut jyy = 0.0f64;
    let mut jxy = 0.0f64;
    let mut interior = 0u64;

    if w >= 3 && h >= 3 {
        for y in 1..(h - 1) {
            let gy_idx = (y * CULL_GRID_SIZE) / h;
            let r0 = &luma[(y - 1) * w..y * w];
            let r1 = &luma[y * w..(y + 1) * w];
            let r2 = &luma[(y + 1) * w..(y + 2) * w];
            for x in 1..(w - 1) {
                let p00 = f64::from(r0[x - 1]);
                let p01 = f64::from(r0[x]);
                let p02 = f64::from(r0[x + 1]);
                let p10 = f64::from(r1[x - 1]);
                let p11 = f64::from(r1[x]);
                let p12 = f64::from(r1[x + 1]);
                let p20 = f64::from(r2[x - 1]);
                let p21 = f64::from(r2[x]);
                let p22 = f64::from(r2[x + 1]);

                let lap = p01 + p10 + p12 + p21 - 4.0 * p11;
                let gx = 0.25 * ((p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20));
                let gy = 0.25 * ((p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02));
                let gx2 = gx * gx;
                let gy2 = gy * gy;
                let ten = gx2 + gy2;

                jxx += gx2;
                jyy += gy2;
                jxy += gx * gy;
                let gx_idx = (x * CULL_GRID_SIZE) / w;
                grid[gy_idx][gx_idx].add(lap, ten);
            }
            interior += (w - 2) as u64;
        }
    }

    let mut global_acc = CellAccum::default();
    let mut center_acc = CellAccum::default();
    let mut grid_lap = [[0.0f32; CULL_GRID_SIZE]; CULL_GRID_SIZE];
    let mut grid_ten = [[0.0f32; CULL_GRID_SIZE]; CULL_GRID_SIZE];
    let mut peak_cell = (0u8, 0u8);
    let mut peak_val = -1.0f32;
    for gy in 0..CULL_GRID_SIZE {
        for gx in 0..CULL_GRID_SIZE {
            let cell = grid[gy][gx];
            global_acc.merge(cell);
            if (2..6).contains(&gy) && (2..6).contains(&gx) {
                center_acc.merge(cell);
            }
            let lv = cell.lap_var();
            let tv = cell.ten_mean();
            grid_lap[gy][gx] = lv;
            grid_ten[gy][gx] = tv;
            if tv > peak_val {
                peak_val = tv;
                peak_cell = (gx as u8, gy as u8);
            }
        }
    }

    let coarse_lap = compute_coarse_laplacian_var(&luma, w, h);

    let trace = jxx + jyy;
    let motion_blur = if interior > 0 && trace > 1e-12 && trace.is_finite() {
        let diff = (jxx - jyy).hypot(2.0 * jxy);
        let l1 = 0.5 * (trace + diff);
        let l2 = (0.5 * (trace - diff)).max(0.0);
        let aniso = (diff / trace).clamp(0.0, 1.0) as f32;
        let ratio = if l2 > 1e-12 * l1.max(1.0) {
            (l1 / l2).sqrt().clamp(1.0, MAX_AXIS_RATIO) as f32
        } else {
            MAX_AXIS_RATIO as f32
        };
        let strong_angle = 0.5 * (2.0 * jxy).atan2(jxx - jyy);
        let mut weak_angle = strong_angle + FRAC_PI_2;
        if weak_angle > FRAC_PI_2 {
            weak_angle -= PI;
        }
        if weak_angle < -FRAC_PI_2 {
            weak_angle += PI;
        }
        let energy = (trace / (interior as f64)).min(f64::from(f32::MAX)) as f32;
        MotionBlurTelemetry {
            anisotropy: aniso,
            axis_ratio: ratio,
            blur_angle_rad: weak_angle as f32,
            gradient_energy: energy,
        }
    } else {
        MotionBlurTelemetry {
            anisotropy: 0.0,
            axis_ratio: 1.0,
            blur_angle_rad: 0.0,
            gradient_energy: 0.0,
        }
    };

    let pct = |n: u64| -> f32 { (((n as f64) * 100.0) / (px_u64 as f64)).clamp(0.0, 100.0) as f32 };
    let exposure = ExposureTelemetry {
        clipped_highlight_pct_rgb: [pct(clip_rgb[0]), pct(clip_rgb[1]), pct(clip_rgb[2])],
        clipped_highlight_any_pct: pct(clip_any),
        clipped_highlight_all_pct: pct(clip_all),
        crushed_shadow_pct_rgb: [pct(crush_rgb[0]), pct(crush_rgb[1]), pct(crush_rgb[2])],
        crushed_shadow_any_pct: pct(crush_any),
        crushed_shadow_all_pct: pct(crush_all),
        percentiles: LumaPercentiles {
            p1: hist_percentile(&hist, px_u64, 0.01),
            p5: hist_percentile(&hist, px_u64, 0.05),
            p25: hist_percentile(&hist, px_u64, 0.25),
            p50: hist_percentile(&hist, px_u64, 0.50),
            p75: hist_percentile(&hist, px_u64, 0.75),
            p95: hist_percentile(&hist, px_u64, 0.95),
            p99: hist_percentile(&hist, px_u64, 0.99),
        },
        mean_luma: (luma_sum / (px_u64 as f64)) as f32,
        non_finite_pixels: non_finite,
    };

    let phash = compute_phash(&luma, w, h);
    let dhash = compute_dhash(&luma, w, h);

    let noise_mad = if options.compute_noise {
        let mut patches = Vec::new();
        if patch_cap > 0 {
            patches.try_reserve_exact(patch_cap).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, peak)
            })?;
        }
        Some(compute_flat_patch_noise_mad(&luma, w, h, &mut patches))
    } else {
        None
    };

    Ok(CullTelemetry {
        width,
        height,
        sharpness: SharpnessTelemetry {
            global_laplacian_var: global_acc.lap_var(),
            global_tenengrad: global_acc.ten_mean(),
            coarse_laplacian_var: coarse_lap,
            center_laplacian_var: center_acc.lap_var(),
            center_tenengrad: center_acc.ten_mean(),
            grid_laplacian_var: grid_lap,
            grid_tenengrad: grid_ten,
            peak_grid_cell: peak_cell,
        },
        motion_blur,
        exposure,
        phash,
        dhash,
        noise_mad,
    })
}

/// Bitwise Hamming distance between two 64-bit perceptual hashes (`0..=64`).
#[inline]
pub const fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Deterministically cluster 64-bit perceptual hashes using greedy leader
/// assignment: each hash joins the earliest cluster whose representative is
/// within `max_distance` bits (preventing single-linkage chaining drift), or
/// starts a new cluster.
pub fn cluster_hashes_hamming(
    hashes: &[u64],
    max_distance: u32,
    budget: &ResourceBudget,
) -> ImgResult<Vec<HashCluster>> {
    budget.validate()?;
    if max_distance > 64 {
        return Err(ImgError::malformed_bounds(
            "Hamming max_distance must be in 0..=64",
            None,
            64,
            u64::from(max_distance),
        ));
    }
    if hashes.len() > MAX_CLUSTER_HASHES {
        return Err(ImgError::malformed_bounds(
            "cluster_hashes_hamming input exceeds MAX_CLUSTER_HASHES",
            None,
            MAX_CLUSTER_HASHES as u64,
            hashes.len() as u64,
        ));
    }
    let worst_bytes = (hashes.len() as u64)
        .checked_mul((core::mem::size_of::<HashCluster>() + core::mem::size_of::<usize>()) as u64)
        .ok_or_else(|| ImgError::overflow("cull_cluster_bytes", None, None))?;
    budget.check_alloc_bytes(worst_bytes)?;

    let mut clusters: Vec<HashCluster> = Vec::new();
    for (idx, &h) in hashes.iter().enumerate() {
        let mut placed = false;
        for cl in &mut clusters {
            if hamming_distance(hashes[cl.representative], h) <= max_distance {
                cl.members.push(idx);
                placed = true;
                break;
            }
        }
        if !placed {
            clusters.push(HashCluster {
                representative: idx,
                members: vec![idx],
            });
        }
    }
    Ok(clusters)
}
