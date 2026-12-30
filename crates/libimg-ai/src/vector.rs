//! Stateless, FMA-free vector math: overflow-safe L2 normalization, 0-ULP
//! `dot_f32` / `cosine_dot_f32_batch` (with optional `libimg-simd` dispatch),
//! and deterministic tiled `cosine_top_k`.

use core::cmp::Ordering;
use std::collections::BinaryHeap;

use libimg_core::{ImgError, ImgResult};
use serde::{Deserialize, Serialize};

use crate::align::canon_zero_f32;
use crate::parallel::map_ranges_parallel;

/// Canonical quiet-NaN bit pattern matching `libimg_simd::dot_f32`.
const DOT_CANON_NAN_BITS: u32 = 0x7fc0_0000;

/// Fixed row-tile size for `cosine_top_k` (`1024 * 4 = 4 KiB` stack scratch).
const TOP_K_TILE_ROWS: usize = 1_024;

/// Returns `true` when `libimg-ai` was compiled with the `simd` feature.
#[inline]
pub const fn simd_compiled() -> bool {
    cfg!(feature = "simd")
}

/// Portable, strictly FMA-free dot product of `a[..n]` and `b[..n]`
/// (`n = a.len().min(b.len())`), 0-ULP bit-exact with `libimg_simd::dot_f32`
/// across scalar, `x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`.
pub fn dot_f32_safe(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a16, a_rem) = a[..n].as_chunks::<16>();
    let (b16, b_rem) = b[..n].as_chunks::<16>();

    let mut acc0 = [0.0f32; 4];
    let mut acc1 = [0.0f32; 4];
    let mut acc2 = [0.0f32; 4];
    let mut acc3 = [0.0f32; 4];

    for (x, y) in a16.iter().zip(b16.iter()) {
        for k in 0..4 {
            acc0[k] += x[k] * y[k];
        }
        for k in 0..4 {
            acc1[k] += x[4 + k] * y[4 + k];
        }
        for k in 0..4 {
            acc2[k] += x[8 + k] * y[8 + k];
        }
        for k in 0..4 {
            acc3[k] += x[12 + k] * y[12 + k];
        }
    }

    let mut s0 = [
        acc0[0] + acc2[0],
        acc0[1] + acc2[1],
        acc0[2] + acc2[2],
        acc0[3] + acc2[3],
    ];
    let mut s1 = [
        acc1[0] + acc3[0],
        acc1[1] + acc3[1],
        acc1[2] + acc3[2],
        acc1[3] + acc3[3],
    ];

    let (a_tail, b_tail) = if a_rem.len() >= 8 {
        for k in 0..4 {
            s0[k] += a_rem[k] * b_rem[k];
        }
        for k in 0..4 {
            s1[k] += a_rem[4 + k] * b_rem[4 + k];
        }
        (&a_rem[8..], &b_rem[8..])
    } else {
        (a_rem, b_rem)
    };

    let s = [s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]];
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
        sum += x * y;
    }
    if sum.is_nan() {
        f32::from_bits(DOT_CANON_NAN_BITS)
    } else {
        sum
    }
}

/// Compute the strictly FMA-free dot product of `a` and `b`, dispatching to
/// `libimg-simd` when `simd` is `true` and the `simd` feature is enabled.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32], simd: bool) -> f32 {
    #[cfg(feature = "simd")]
    if simd {
        return libimg_simd::dot_f32(a, b);
    }
    #[cfg(not(feature = "simd"))]
    let _ = simd;
    dot_f32_safe(a, b)
}

/// Portable, strictly FMA-free batched dot product between `query` and each
/// contiguous row of row-major `matrix`, writing
/// `rows = out.len().min(matrix.len() / dim)` entries into `out[..rows]`.
pub fn cosine_dot_f32_batch_safe(query: &[f32], matrix: &[f32], out: &mut [f32]) {
    if out.is_empty() {
        return;
    }
    let dim = query.len();
    if dim == 0 {
        out.fill(0.0);
        return;
    }
    let rows = out.len().min(matrix.len() / dim);
    for (row, dst) in matrix
        .chunks_exact(dim)
        .take(rows)
        .zip(out[..rows].iter_mut())
    {
        *dst = dot_f32_safe(query, row);
    }
}

/// Compute strictly FMA-free batched dot products between `query` and each row
/// of `matrix`, dispatching to `libimg-simd` when `simd` is `true` and the
/// `simd` feature is enabled. 0-ULP bit-exact with
/// [`cosine_dot_f32_batch_safe`].
#[inline]
pub fn cosine_dot_f32_batch(query: &[f32], matrix: &[f32], out: &mut [f32], simd: bool) {
    #[cfg(feature = "simd")]
    if simd {
        libimg_simd::cosine_dot_f32_batch(query, matrix, out);
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = simd;
    cosine_dot_f32_batch_safe(query, matrix, out);
}

/// Compute the Euclidean (L2) norm of `v` in `f64` (immune to `f32` overflow
/// and subnormal underflow). Fails closed if any element is `NaN` or `±Inf`.
pub fn l2_norm_f32(v: &[f32]) -> ImgResult<f64> {
    let mut sum_sq = 0.0f64;
    for (i, &x) in v.iter().enumerate() {
        if !x.is_finite() {
            return Err(ImgError::malformed(
                format!("vector contains non-finite value {x} at index {i}"),
                Some(i as u64),
            ));
        }
        let d = f64::from(x);
        sum_sq += d * d;
    }
    Ok(sum_sq.sqrt())
}

/// L2-normalize `v` in place, returning its original `f64` L2 norm.
///
/// Fails closed (leaving `v` completely unmodified) when `v` is empty, has
/// zero norm, or contains any `NaN`/`±Inf` element.
pub fn l2_normalize_in_place(v: &mut [f32]) -> ImgResult<f64> {
    if v.is_empty() {
        return Err(ImgError::malformed(
            "cannot L2-normalize an empty vector",
            None,
        ));
    }
    let norm = l2_norm_f32(v)?;
    if !norm.is_finite() || norm == 0.0 {
        return Err(ImgError::malformed(
            "cannot L2-normalize a zero-norm vector",
            None,
        ));
    }
    for x in v.iter_mut() {
        *x = canon_zero_f32((f64::from(*x) / norm) as f32);
    }
    Ok(norm)
}

/// Return a newly allocated L2-normalized copy of `v`.
///
/// Fails closed when `v` is empty, has zero norm, or contains `NaN`/`±Inf`.
pub fn l2_normalize(v: &[f32]) -> ImgResult<Vec<f32>> {
    if v.is_empty() {
        return Err(ImgError::malformed(
            "cannot L2-normalize an empty vector",
            None,
        ));
    }
    let norm = l2_norm_f32(v)?;
    if !norm.is_finite() || norm == 0.0 {
        return Err(ImgError::malformed(
            "cannot L2-normalize a zero-norm vector",
            None,
        ));
    }
    Ok(v.iter()
        .map(|&x| canon_zero_f32((f64::from(x) / norm) as f32))
        .collect())
}

/// Input normalization contract for [`cosine_top_k_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorNorm {
    /// Assume `query` and candidate rows are already L2-normalized and score
    /// directly via FMA-free [`cosine_dot_f32_batch`].
    #[default]
    PreNormalized,
    /// Normalize `query` and divide each candidate dot product by its exact
    /// `f64` L2 norm (skipping zero-norm and non-finite candidate rows).
    Normalize,
}

/// Options controlling [`cosine_top_k_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CosineTopKOptions {
    /// Whether vectors are already unit-length or should be normalized.
    pub norm: VectorNorm,
    /// Enable `libimg-simd` dispatch when compiled with `feature = "simd"`.
    pub simd: bool,
    /// Optional worker cap (`Some(0)` errors, `> 12` clamps to `12`, `None`
    /// uses `default_ai_workers()`).
    pub max_workers: Option<usize>,
}

impl Default for CosineTopKOptions {
    fn default() -> Self {
        Self {
            norm: VectorNorm::PreNormalized,
            simd: false,
            max_workers: Some(1),
        }
    }
}

impl CosineTopKOptions {
    /// Fast preset for pre-normalized vectors with SIMD enabled (when compiled)
    /// and default capped parallelism (`<= 12` workers).
    #[inline]
    pub const fn pre_normalized_simd() -> Self {
        Self {
            norm: VectorNorm::PreNormalized,
            simd: simd_compiled(),
            max_workers: None,
        }
    }

    /// Set the normalization mode.
    #[must_use]
    #[inline]
    pub const fn with_norm(mut self, norm: VectorNorm) -> Self {
        self.norm = norm;
        self
    }

    /// Enable or disable `libimg-simd` dispatch (clamped to `false` without
    /// `feature = "simd"`).
    #[must_use]
    #[inline]
    pub const fn with_simd_enabled(mut self, enabled: bool) -> Self {
        self.simd = enabled && simd_compiled();
        self
    }

    /// Set the worker-thread cap.
    #[must_use]
    #[inline]
    pub const fn with_max_workers(mut self, max_workers: Option<usize>) -> Self {
        self.max_workers = max_workers;
        self
    }
}

/// Single ranked result returned by [`cosine_top_k`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CosineMatch {
    /// Zero-based row index inside the `candidates` flat slice.
    pub index: usize,
    /// Finite similarity score (`-0.0` canonicalized to `+0.0`).
    pub score: f32,
}

/// Wrapper inverting [`CosineMatch`] ordering so `BinaryHeap` pops the *worst*
/// retained entry first (lowest score, or largest index on tie).
#[derive(Clone, Copy, PartialEq)]
struct WorstFirst(CosineMatch);

impl Eq for WorstFirst {}

#[inline]
fn is_better(a: CosineMatch, b: CosineMatch) -> bool {
    match a.score.total_cmp(&b.score) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => a.index < b.index,
    }
}

impl Ord for WorstFirst {
    fn cmp(&self, other: &Self) -> Ordering {
        // `self` is "greater" (evicted first) when it is strictly worse.
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.index.cmp(&other.0.index))
    }
}

impl PartialOrd for WorstFirst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn push_top_k(heap: &mut BinaryHeap<WorstFirst>, cap: usize, cand: CosineMatch) {
    if heap.len() < cap {
        heap.push(WorstFirst(cand));
    } else if let Some(mut worst) = heap.peek_mut()
        && is_better(cand, worst.0)
    {
        *worst = WorstFirst(cand);
    }
}

fn drain_sorted_best_first(heap: BinaryHeap<WorstFirst>) -> Vec<CosineMatch> {
    // `into_sorted_vec` sorts ascending by `WorstFirst::cmp`, which places the
    // best match (highest score, smallest index) first.
    heap.into_sorted_vec().into_iter().map(|w| w.0).collect()
}

/// Select the top `k` finite scores ranked by `(score desc, index asc)`,
/// skipping `NaN`/`±Inf` entries and canonicalizing `-0.0` to `+0.0`.
#[cfg(feature = "wgpu")]
pub(crate) fn select_top_k_scores(scores: &[f32], k: usize) -> Vec<CosineMatch> {
    if scores.is_empty() || k == 0 {
        return Vec::new();
    }
    let cap = k.min(scores.len());
    let mut heap = BinaryHeap::with_capacity(cap);
    for (index, &raw) in scores.iter().enumerate() {
        if raw.is_finite() {
            push_top_k(
                &mut heap,
                cap,
                CosineMatch {
                    index,
                    score: canon_zero_f32(raw),
                },
            );
        }
    }
    drain_sorted_best_first(heap)
}

/// Return the top `k` candidate rows most similar to `query` using
/// [`CosineTopKOptions::default`] (pre-normalized, portable safe, `1T`).
pub fn cosine_top_k(query: &[f32], candidates: &[f32], k: usize) -> ImgResult<Vec<CosineMatch>> {
    cosine_top_k_with_options(query, candidates, k, CosineTopKOptions::default())
}

/// Return the top `k` candidate rows from row-major `candidates`
/// (`rows * query.len()` elements) ranked by `(score desc, index asc)`.
///
/// - Fails closed when `candidates.len()` is not a multiple of `query.len()`,
///   when `query` is empty with non-empty `candidates`, when `query` contains
///   `NaN`/`±Inf`, when `query` has zero norm, or when `max_workers == Some(0)`.
/// - Returns `Ok(vec![])` when both `query` and `candidates` are empty, when
///   `candidates` has `0` rows, or when `k == 0`.
/// - Candidate rows yielding non-finite scores (`NaN`/`±Inf`), and zero-norm
///   candidate rows under [`VectorNorm::Normalize`], are skipped so `NaN` never
///   enters the returned ranking.
/// - Deterministic and 0-ULP identical across `1T` vs `12T` and safe vs SIMD.
pub fn cosine_top_k_with_options(
    query: &[f32],
    candidates: &[f32],
    k: usize,
    options: CosineTopKOptions,
) -> ImgResult<Vec<CosineMatch>> {
    let _ = crate::parallel::resolve_workers(options.max_workers)?;
    let dim = query.len();
    if dim == 0 {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        return Err(ImgError::malformed_bounds(
            "cosine_top_k query is empty but candidates slice is non-empty",
            None,
            0,
            candidates.len() as u64,
        ));
    }
    if !candidates.len().is_multiple_of(dim) {
        return Err(ImgError::malformed_bounds(
            format!(
                "candidates length ({}) is not a multiple of query dimension ({dim})",
                candidates.len()
            ),
            None,
            dim as u64,
            candidates.len() as u64,
        ));
    }

    let q_norm = l2_norm_f32(query)?;
    if !q_norm.is_finite() || q_norm == 0.0 {
        return Err(ImgError::malformed(
            "cosine_top_k query must have non-zero finite L2 norm",
            None,
        ));
    }

    let rows = candidates.len() / dim;
    if rows == 0 || k == 0 {
        return Ok(Vec::new());
    }
    let cap = k.min(rows);
    let simd = options.simd && simd_compiled();

    let total_work = (rows as u64).saturating_mul(dim as u64);
    let partials = map_ranges_parallel(rows, total_work, options.max_workers, |lo, hi| {
        let local_cap = cap.min(hi - lo);
        let mut heap = BinaryHeap::with_capacity(local_cap);
        match options.norm {
            VectorNorm::PreNormalized => {
                let mut scores = [0.0f32; TOP_K_TILE_ROWS];
                let mut r = lo;
                while r < hi {
                    let take = (hi - r).min(TOP_K_TILE_ROWS);
                    let mat = &candidates[r * dim..(r + take) * dim];
                    cosine_dot_f32_batch(query, mat, &mut scores[..take], simd);
                    for (off, &raw) in scores[..take].iter().enumerate() {
                        if raw.is_finite() {
                            push_top_k(
                                &mut heap,
                                local_cap,
                                CosineMatch {
                                    index: r + off,
                                    score: canon_zero_f32(raw),
                                },
                            );
                        }
                    }
                    r += take;
                }
            }
            VectorNorm::Normalize => {
                let mut scores = [0.0f32; TOP_K_TILE_ROWS];
                let mut r = lo;
                while r < hi {
                    let take = (hi - r).min(TOP_K_TILE_ROWS);
                    let mat = &candidates[r * dim..(r + take) * dim];
                    cosine_dot_f32_batch(query, mat, &mut scores[..take], simd);
                    for (off, &raw_dot) in scores[..take].iter().enumerate() {
                        let row = &mat[off * dim..(off + 1) * dim];
                        let Ok(c_norm) = l2_norm_f32(row) else {
                            continue;
                        };
                        if !c_norm.is_finite() || c_norm == 0.0 {
                            continue;
                        }
                        // Use the FMA-free SIMD dot when strictly normal and
                        // scaled above the per-term f32 subnormal threshold;
                        // fall back to f64 on overflow, zero, or subnormal loss.
                        let norm_prod = q_norm * c_norm;
                        let dot_f64 = if raw_dot.is_normal()
                            && norm_prod >= f64::from(f32::MIN_POSITIVE) * (dim as f64)
                        {
                            f64::from(raw_dot)
                        } else {
                            let mut acc = 0.0f64;
                            for (&qx, &cx) in query.iter().zip(row.iter()) {
                                acc += f64::from(qx) * f64::from(cx);
                            }
                            acc
                        };
                        let score = (dot_f64 / norm_prod).clamp(-1.0, 1.0);
                        if score.is_finite() {
                            push_top_k(
                                &mut heap,
                                local_cap,
                                CosineMatch {
                                    index: r + off,
                                    score: canon_zero_f32(score as f32),
                                },
                            );
                        }
                    }
                    r += take;
                }
            }
        }
        heap
    })?;

    let mut iter = partials.into_iter();
    if iter.len() == 1
        && let Some(only) = iter.next()
    {
        return Ok(drain_sorted_best_first(only));
    }

    let mut merged = BinaryHeap::with_capacity(cap);
    for heap in iter {
        for item in heap {
            push_top_k(&mut merged, cap, item.0);
        }
    }
    Ok(drain_sorted_best_first(merged))
}
