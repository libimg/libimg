//! Optional portable `wgpu` GPU executor ([`WgpuVisionBackend`]) for
//! [`VisionGraph`], batched cosine similarity, and 5-point similarity-aligned
//! `RGBA_F32 -> NCHW` warping, backed by `libimg_wgpu::tensor`.
//!
//! Enabled strictly via `feature = "wgpu"` (zero impact on default or WASM
//! builds). `WgpuVisionBackend` is cheaply `Clone` (and `Send + Sync` on
//! non-`wasm32` targets, where `wgpu` handles are thread-safe and it
//! implements [`crate::VisionModelBackend`]) and remains
//! stateless across calls: [`crate::VisionModelBackend::execute`] uploads each
//! referenced weight once per run and releases dead inputs, weights, and
//! activations immediately into the session's `ResourceBudget`-bounded buffer
//! pool. For zero-reupload steady-state inference, upload weights explicitly
//! into an ABA-free [`WgpuWeightCache`] via
//! [`WgpuVisionBackend::upload_weights`] or
//! [`WgpuVisionBackend::upload_graph_weights`] and call
//! [`WgpuVisionBackend::execute_cached`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use libimg_core::{BudgetTracker, ImgError, ImgResult, ResourceBudget};
use libimg_ir::ImageViewF32;
use libimg_wgpu::{
    GpuActivation, GpuAdapterInfo, GpuConcatInput, GpuConv2dParams, GpuCosineMode, GpuCosineParams,
    GpuDepthwiseConv2dParams, GpuMatMulParams, GpuPool2dParams, GpuTensorBuffer, GpuTensorDispatch,
    GpuTensorRef, GpuTensorRunner, GpuTensorSession, GpuTensorSlot, GpuTensorStats, GpuTuning,
    GpuWarpFilter, GpuWarpRgbToNchwParams, WgpuBackend,
};
use serde::{Deserialize, Serialize};

use crate::align::{FaceLandmarks5, SimilarityAlign, SimilarityTransform2D};
#[cfg(not(target_arch = "wasm32"))]
use crate::graph::VisionModelBackend;
use crate::graph::{GraphNode, GraphRunStats, TensorOp, VisionGraph, WeightStore};
use crate::tensor::{AiTensor, TensorDType, TensorShape};
use crate::vector::{CosineMatch, VectorNorm, l2_norm_f32, select_top_k_scores};

/// Per-channel normalization and channel-order options for
/// [`WgpuVisionBackend::warp_align_to_nchw`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WgpuWarpNorm {
    /// Per-output-channel mean subtracted prior to dividing by `std`.
    pub mean: [f32; 3],
    /// Per-output-channel strictly positive finite standard deviation.
    pub std: [f32; 3],
    /// Swap `R` and `B` channels (RGB -> BGR) before applying `mean`/`std`.
    pub swap_rb: bool,
}

impl Default for WgpuWarpNorm {
    fn default() -> Self {
        Self {
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
            swap_rb: false,
        }
    }
}

#[derive(Debug)]
struct WgpuWeightCacheInner {
    source: Arc<WeightStore>,
    buffers: BTreeMap<String, GpuTensorBuffer>,
    gpu_bytes: u64,
}

/// Pre-uploaded GPU-resident weight buffers paired with their immutable
/// `Arc<WeightStore>` source for zero-reupload steady-state execution via
/// [`WgpuVisionBackend::execute_cached`].
#[derive(Debug, Clone)]
pub struct WgpuWeightCache {
    inner: Arc<WgpuWeightCacheInner>,
}

impl WgpuWeightCache {
    /// Borrow the underlying immutable [`WeightStore`].
    #[inline]
    pub fn weights(&self) -> &WeightStore {
        &self.inner.source
    }

    /// Number of GPU-resident weight tensors in this cache.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.buffers.len()
    }

    /// Returns `true` when no weight tensors are cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.buffers.is_empty()
    }

    /// Total allocated GPU bytes held by this cache.
    #[inline]
    pub fn gpu_bytes(&self) -> u64 {
        self.inner.gpu_bytes
    }
}

/// Portable, stateless `wgpu` compute backend implementing
/// [`crate::VisionModelBackend`] (on non-`wasm32` targets) over
/// [`GpuTensorRunner`].
///
/// Cloning shares the underlying `Arc<GpuTensorRunner>` (device, queue, and
/// lazily compiled WGSL compute pipelines) so a single backend instance can be
/// reused across detectors, embedders, and segmenters.
#[derive(Debug, Clone)]
pub struct WgpuVisionBackend {
    runner: Arc<GpuTensorRunner>,
}

impl WgpuVisionBackend {
    /// Initialize a new [`WgpuBackend`] (hardware GPU preferred, Vulkan/Lavapipe
    /// software fallback allowed) tuned with [`GpuTuning::for_adapter`]
    /// (unified-memory zero-copy staging + `16 KiB` alignment on Apple Silicon,
    /// `[8, 8]` spatial workgroups on software adapters).
    pub fn new() -> ImgResult<Self> {
        let backend = Arc::new(WgpuBackend::new()?);
        Self::from_backend_tuned(backend)
    }

    /// Wrap an existing [`WgpuBackend`], honoring its currently configured
    /// [`GpuTuning`].
    pub fn from_backend(backend: Arc<WgpuBackend>) -> ImgResult<Self> {
        Ok(Self {
            runner: Arc::new(GpuTensorRunner::new(backend)?),
        })
    }

    /// Wrap an existing [`WgpuBackend`] using [`GpuTuning::for_adapter`]
    /// derived from its probed [`GpuAdapterInfo`].
    pub fn from_backend_tuned(backend: Arc<WgpuBackend>) -> ImgResult<Self> {
        Ok(Self {
            runner: Arc::new(GpuTensorRunner::with_adapter_tuning(backend)?),
        })
    }

    /// Wrap an existing [`WgpuBackend`] with an explicit validated
    /// [`GpuTuning`].
    pub fn with_tuning(backend: Arc<WgpuBackend>, tuning: GpuTuning) -> ImgResult<Self> {
        Ok(Self {
            runner: Arc::new(GpuTensorRunner::with_tuning(backend, tuning)?),
        })
    }

    /// Wrap an already-constructed [`GpuTensorRunner`].
    #[inline]
    pub const fn from_runner(runner: Arc<GpuTensorRunner>) -> Self {
        Self { runner }
    }

    /// Borrow the underlying [`GpuTensorRunner`].
    #[inline]
    pub fn runner(&self) -> &GpuTensorRunner {
        &self.runner
    }

    /// Sanitized metadata about the active GPU adapter.
    #[inline]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        self.runner.adapter_info()
    }

    /// Active [`GpuTuning`] used for tensor execution.
    #[inline]
    pub fn tuning(&self) -> &GpuTuning {
        self.runner.tuning()
    }

    /// True when `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging is active.
    #[inline]
    pub fn uses_zero_copy_staging(&self) -> bool {
        self.runner.uses_zero_copy_staging()
    }

    /// Active 2D workgroup for shared-memory-free spatial tensor kernels.
    #[inline]
    pub fn spatial_workgroup(&self) -> [u32; 2] {
        self.runner.spatial_workgroup()
    }

    /// Upload every tensor in `weights` to GPU memory under `budget`,
    /// enforcing cumulative `max_live_bytes` and `max_total_bytes` via
    /// [`BudgetTracker`] before each `device.create_buffer`.
    pub fn upload_weights(
        &self,
        weights: Arc<WeightStore>,
        budget: &ResourceBudget,
    ) -> ImgResult<WgpuWeightCache> {
        budget.validate()?;
        let eff = self.runner.effective_budget(budget);
        let tracker = BudgetTracker::new(eff.clone());
        let mut buffers = BTreeMap::new();
        let mut gpu_bytes = 0u64;
        for (name, tensor) in weights.iter() {
            let bytes = tensor.shape().check_budget(TensorDType::F32, &eff)?;
            tracker.try_alloc(bytes)?;
            let buf = self.runner.upload_f32(tensor.as_slice(), &eff)?;
            gpu_bytes = gpu_bytes.saturating_add(buf.allocated_bytes());
            buffers.insert(name.to_string(), buf);
        }
        Ok(WgpuWeightCache {
            inner: Arc::new(WgpuWeightCacheInner {
                source: weights,
                buffers,
                gpu_bytes,
            }),
        })
    }

    /// Validate `graph` against `weights` and upload only the deduplicated
    /// weight tensors referenced by `graph` under `budget`.
    pub fn upload_graph_weights(
        &self,
        graph: &VisionGraph,
        weights: Arc<WeightStore>,
        budget: &ResourceBudget,
    ) -> ImgResult<WgpuWeightCache> {
        budget.validate()?;
        graph.validate(&weights)?;
        let eff = self.runner.effective_budget(budget);
        let mut names = BTreeSet::new();
        for node in graph.nodes() {
            for wn in op_weight_names(&node.op).into_iter().flatten() {
                names.insert(wn);
            }
        }
        let tracker = BudgetTracker::new(eff.clone());
        let mut buffers = BTreeMap::new();
        let mut gpu_bytes = 0u64;
        for name in names {
            let tensor = weights.require(name)?;
            let bytes = tensor.shape().check_budget(TensorDType::F32, &eff)?;
            tracker.try_alloc(bytes)?;
            let buf = self.runner.upload_f32(tensor.as_slice(), &eff)?;
            gpu_bytes = gpu_bytes.saturating_add(buf.allocated_bytes());
            buffers.insert(name.to_string(), buf);
        }
        Ok(WgpuWeightCache {
            inner: Arc::new(WgpuWeightCacheInner {
                source: weights,
                buffers,
                gpu_bytes,
            }),
        })
    }

    /// Execute `graph` with `weights` (uploading each referenced weight once
    /// per run and releasing it after its last consumer), returning ordered
    /// outputs plus both [`GraphRunStats`] and detailed [`GpuTensorStats`].
    pub fn execute_with_stats(
        &self,
        graph: &VisionGraph,
        weights: &WeightStore,
        inputs: &[AiTensor],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<AiTensor>, GraphRunStats, GpuTensorStats)> {
        self.execute_inner(graph, weights, None, inputs, budget)
    }

    /// Execute `graph` against pre-uploaded [`WgpuWeightCache`] buffers
    /// (zero weight re-upload). `cache.gpu_bytes()` is reserved against
    /// `budget.max_live_bytes` before any session buffer is created.
    pub fn execute_cached(
        &self,
        graph: &VisionGraph,
        cache: &WgpuWeightCache,
        inputs: &[AiTensor],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<AiTensor>, GraphRunStats, GpuTensorStats)> {
        self.execute_inner(graph, &cache.inner.source, Some(cache), inputs, budget)
    }

    /// Compute batched cosine similarity between row-major `queries`
    /// (`[num_queries, dim]`) and `candidates` (`[rows, dim]`) on the GPU,
    /// returning `[num_queries * rows]` scores.
    ///
    /// Under [`VectorNorm::Normalize`], non-finite and zero-norm vectors yield
    /// quiet `NaN`.
    pub fn cosine_similarity_batch(
        &self,
        queries: &[f32],
        num_queries: usize,
        candidates: &[f32],
        dim: usize,
        norm: VectorNorm,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<f32>, GpuTensorStats)> {
        budget.validate()?;
        let expected_q = num_queries.checked_mul(dim).ok_or_else(|| {
            ImgError::overflow(
                "cosine_queries_len",
                Some(num_queries as u64),
                Some(dim as u64),
            )
        })?;
        if queries.len() != expected_q {
            return Err(ImgError::malformed_bounds(
                "cosine_similarity_batch queries length mismatch",
                None,
                expected_q as u64,
                queries.len() as u64,
            ));
        }
        let rows = if dim == 0 {
            if !candidates.is_empty() {
                return Err(ImgError::malformed_bounds(
                    "cosine_similarity_batch dim is 0 but candidates slice is non-empty",
                    None,
                    0,
                    candidates.len() as u64,
                ));
            }
            0
        } else {
            if !candidates.len().is_multiple_of(dim) {
                return Err(ImgError::malformed_bounds(
                    format!(
                        "candidates length ({}) is not a multiple of dimension ({dim})",
                        candidates.len()
                    ),
                    None,
                    dim as u64,
                    candidates.len() as u64,
                ));
            }
            candidates.len() / dim
        };
        self.runner.cosine_similarity(
            queries,
            candidates,
            GpuCosineParams {
                num_queries,
                rows,
                dim,
                mode: map_cosine_mode(norm),
            },
            budget,
        )
    }

    /// GPU-accelerated top-`k` cosine similarity matching the validation,
    /// `NaN`/zero-norm skipping, and `(score desc, index asc)` tie-breaking
    /// contract of [`crate::cosine_top_k_with_options`].
    pub fn cosine_top_k(
        &self,
        query: &[f32],
        candidates: &[f32],
        k: usize,
        norm: VectorNorm,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<CosineMatch>, GpuTensorStats)> {
        budget.validate()?;
        let dim = query.len();
        if dim == 0 {
            if candidates.is_empty() {
                return Ok((Vec::new(), self.empty_stats()));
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
            return Ok((Vec::new(), self.empty_stats()));
        }
        let (scores, stats) = self.runner.cosine_similarity(
            query,
            candidates,
            GpuCosineParams {
                num_queries: 1,
                rows,
                dim,
                mode: map_cosine_mode(norm),
            },
            budget,
        )?;
        Ok((select_top_k_scores(&scores, k), stats))
    }

    /// Estimate the exact 2D Umeyama 5-point similarity transform on CPU and
    /// execute the inverse bilinear warp + RGB/BGR `(c - mean) / std`
    /// normalization directly on the GPU, producing a `[1, 3, out_h, out_w]`
    /// [`AiTensor`].
    pub fn warp_align_to_nchw(
        &self,
        align: &SimilarityAlign,
        src: &ImageViewF32<'_>,
        landmarks_px: &FaceLandmarks5,
        norm: WgpuWarpNorm,
        budget: &ResourceBudget,
    ) -> ImgResult<(AiTensor, SimilarityTransform2D, GpuTensorStats)> {
        budget.validate()?;
        let eff = self.runner.effective_budget(budget);
        let src_px = eff.check_dimensions(src.width, src.height)?;
        if src.pixels.len() as u64 != src_px {
            return Err(ImgError::malformed_bounds(
                "source ImageViewF32 pixel length mismatch",
                None,
                src_px,
                src.pixels.len() as u64,
            ));
        }
        let _ = eff.check_dimensions(align.out_width, align.out_height)?;
        let transform = align.estimate(landmarks_px)?;
        let inv = transform.inverse()?;
        let m = inv.matrix_2x3();
        let params = GpuWarpRgbToNchwParams {
            src_width: src.width,
            src_height: src.height,
            src_channels: 4,
            out_width: align.out_width,
            out_height: align.out_height,
            inv_affine: [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]],
            filter: GpuWarpFilter::Bilinear,
            border: align.border,
            fill_rgb: [align.fill_rgba[0], align.fill_rgba[1], align.fill_rgba[2]],
            swap_rb: norm.swap_rb,
            mean: norm.mean,
            std: norm.std,
        };
        let src_f32: &[f32] = bytemuck::cast_slice(src.pixels);
        let (data, stats) = self.runner.warp_rgb_to_nchw(src_f32, params, &eff)?;
        let shape = TensorShape::new(vec![
            1,
            3,
            align.out_height as usize,
            align.out_width as usize,
        ])?;
        Ok((AiTensor::from_vec(shape, data)?, transform, stats))
    }

    fn empty_stats(&self) -> GpuTensorStats {
        GpuTensorStats {
            used_zero_copy: self.runner.uses_zero_copy_staging(),
            spatial_workgroup: self.runner.spatial_workgroup(),
            ..GpuTensorStats::default()
        }
    }

    fn execute_inner(
        &self,
        graph: &VisionGraph,
        weights: &WeightStore,
        cache: Option<&WgpuWeightCache>,
        inputs: &[AiTensor],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<AiTensor>, GraphRunStats, GpuTensorStats)> {
        budget.validate()?;
        graph.validate(weights)?;

        let num_inputs = graph.inputs().len();
        if inputs.len() != num_inputs {
            return Err(ImgError::malformed_bounds(
                "VisionGraph input count mismatch",
                None,
                num_inputs as u64,
                inputs.len() as u64,
            ));
        }

        let nodes = graph.nodes();
        let num_nodes = nodes.len();
        let eff = self.runner.effective_budget(budget);
        let tracker = BudgetTracker::new(eff.clone());

        // Compute last-use lifetimes for inputs, intermediate activations, and
        // (when uncached) referenced weight tensors.
        let mut input_last_use: Vec<Option<usize>> = vec![None; num_inputs];
        let mut node_last_use = vec![0usize; num_nodes];
        let mut weight_last_use: BTreeMap<&str, usize> = BTreeMap::new();
        for (ni, node) in nodes.iter().enumerate() {
            for &tid in &node.inputs {
                if tid.0 < num_inputs {
                    input_last_use[tid.0] = Some(ni);
                } else {
                    node_last_use[tid.0 - num_inputs] = ni;
                }
            }
            for wn in op_weight_names(&node.op).into_iter().flatten() {
                if let Some(c) = cache {
                    if !c.inner.buffers.contains_key(wn) {
                        return Err(ImgError::malformed(
                            format!("WgpuWeightCache is missing referenced weight '{wn}'"),
                            None,
                        ));
                    }
                } else {
                    weight_last_use.insert(wn, ni);
                }
            }
        }
        let mut is_output = vec![false; num_nodes];
        for &tid in graph.outputs() {
            if tid.0 >= num_inputs {
                let si = tid.0 - num_inputs;
                is_output[si] = true;
                node_last_use[si] = usize::MAX;
            }
        }

        let reserved = cache.map_or(0, WgpuWeightCache::gpu_bytes);
        let mut session = self.runner.begin_session_with_reserved(budget, reserved)?;

        let mut input_slots: Vec<Option<GpuTensorSlot>> = vec![None; num_inputs];
        let mut node_slots: Vec<Option<LiveNode>> = (0..num_nodes).map(|_| None).collect();
        let mut weight_slots: BTreeMap<&str, GpuTensorSlot> = BTreeMap::new();

        for (ni, node) in nodes.iter().enumerate() {
            // Gather input shapes first so shape/budget errors fail closed
            // before uploading any new inputs or weights for this node.
            let mut in_shapes = Vec::with_capacity(node.inputs.len());
            for &tid in &node.inputs {
                if tid.0 < num_inputs {
                    in_shapes.push(inputs[tid.0].shape().clone());
                } else {
                    let live = node_slots[tid.0 - num_inputs].as_ref().ok_or_else(|| {
                        ImgError::malformed(
                            format!(
                                "internal error: activation TensorId({}) already released",
                                tid.0
                            ),
                            None,
                        )
                    })?;
                    in_shapes.push(live.shape.clone());
                }
            }

            let out_shape = infer_node_output_shape(node, &in_shapes, weights)?;
            let out_bytes = out_shape.check_budget(TensorDType::F32, &eff)?;
            tracker.try_alloc(out_bytes)?;

            // Lazily upload graph inputs on first use.
            let mut in_refs = Vec::with_capacity(node.inputs.len());
            for &tid in &node.inputs {
                if tid.0 < num_inputs {
                    let slot = match input_slots[tid.0] {
                        Some(s) => s,
                        None => {
                            let s = session.upload_f32(inputs[tid.0].as_slice())?;
                            input_slots[tid.0] = Some(s);
                            s
                        }
                    };
                    in_refs.push(GpuTensorRef::Slot(slot));
                } else {
                    let live = node_slots[tid.0 - num_inputs].as_ref().ok_or_else(|| {
                        ImgError::malformed(
                            format!("internal error: missing activation TensorId({})", tid.0),
                            None,
                        )
                    })?;
                    in_refs.push(GpuTensorRef::Slot(live.slot));
                }
            }

            // Resolve up to two referenced weights (cached external or uploaded once per run).
            let w_names = op_weight_names(&node.op);
            let mut w_refs: [Option<GpuTensorRef<'_>>; 2] = [None, None];
            for (wi, maybe_name) in w_names.iter().enumerate() {
                if let Some(wn) = *maybe_name {
                    w_refs[wi] = Some(resolve_weight_ref(
                        wn,
                        weights,
                        cache,
                        &mut weight_slots,
                        &mut session,
                    )?);
                }
            }

            let out_slot =
                dispatch_graph_node(&mut session, node, &in_shapes, &in_refs, w_refs, weights)?;

            // Release dead graph inputs and intermediate activations immediately.
            for &tid in &node.inputs {
                if tid.0 < num_inputs {
                    if input_last_use[tid.0] == Some(ni)
                        && let Some(dead) = input_slots[tid.0].take()
                    {
                        session.release(dead)?;
                    }
                } else {
                    let si = tid.0 - num_inputs;
                    if !is_output[si]
                        && node_last_use[si] == ni
                        && let Some(dead) = node_slots[si].take()
                    {
                        session.release(dead.slot)?;
                        tracker.free(dead.byte_len);
                    }
                }
            }

            // Release uncached weights after their final consumer.
            if cache.is_none() {
                for wn in w_names.into_iter().flatten() {
                    if weight_last_use.get(wn) == Some(&ni)
                        && let Some(dead) = weight_slots.remove(wn)
                    {
                        session.release(dead)?;
                    }
                }
            }

            if is_output[ni] || node_last_use[ni] > ni {
                node_slots[ni] = Some(LiveNode {
                    slot: out_slot,
                    shape: out_shape,
                    byte_len: out_bytes,
                });
            } else {
                session.release(out_slot)?;
                tracker.free(out_bytes);
            }
        }

        // Account for pass-through input clones and duplicate node outputs in
        // `tracker` (matching `CpuVisionBackend`), then read unique node
        // outputs back from the GPU in one `finish_and_read` call.
        let mut out_seen = vec![false; num_nodes];
        let mut read_slots = Vec::new();
        let mut read_node_idx = Vec::new();
        let mut node_to_read: Vec<Option<usize>> = vec![None; num_nodes];
        let mut out_refs = vec![0usize; num_nodes];

        for &tid in graph.outputs() {
            if tid.0 < num_inputs {
                let bytes = inputs[tid.0].shape().check_budget(TensorDType::F32, &eff)?;
                tracker.try_alloc(bytes)?;
            } else {
                let si = tid.0 - num_inputs;
                let live = node_slots[si].as_ref().ok_or_else(|| {
                    ImgError::malformed(
                        format!("missing output activation TensorId({})", tid.0),
                        None,
                    )
                })?;
                out_refs[si] += 1;
                if out_seen[si] {
                    tracker.try_alloc(live.byte_len)?;
                } else {
                    out_seen[si] = true;
                    node_to_read[si] = Some(read_slots.len());
                    read_slots.push(live.slot);
                    read_node_idx.push(si);
                }
            }
        }

        let (read_vecs, gpu_stats) = session.finish_and_read(&read_slots)?;
        let mut decoded: Vec<Option<AiTensor>> = Vec::with_capacity(read_vecs.len());
        for (si, data) in read_node_idx.into_iter().zip(read_vecs) {
            let live = node_slots[si].take().ok_or_else(|| {
                ImgError::malformed(format!("missing output metadata for node {si}"), None)
            })?;
            decoded.push(Some(AiTensor::from_vec(live.shape, data)?));
        }

        let mut outputs = Vec::with_capacity(graph.outputs().len());
        for &tid in graph.outputs() {
            if tid.0 < num_inputs {
                outputs.push(inputs[tid.0].clone());
            } else {
                let si = tid.0 - num_inputs;
                let ri = node_to_read[si].ok_or_else(|| {
                    ImgError::malformed(format!("missing readback index for node {si}"), None)
                })?;
                out_refs[si] -= 1;
                let tensor = if out_refs[si] == 0 {
                    decoded[ri].take()
                } else {
                    decoded[ri].as_ref().cloned()
                }
                .ok_or_else(|| {
                    ImgError::malformed(format!("missing decoded output for node {si}"), None)
                })?;
                outputs.push(tensor);
            }
        }

        let run_stats = GraphRunStats {
            peak_live_bytes: gpu_stats
                .transfer
                .vram_peak_bytes
                .max(tracker.peak_live_bytes()),
            total_bytes: gpu_stats.total_allocated_bytes.max(tracker.total_bytes()),
            max_workers_used: 1,
            nodes_executed: num_nodes,
        };
        Ok((outputs, run_stats, gpu_stats))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl VisionModelBackend for WgpuVisionBackend {
    fn backend_name(&self) -> &'static str {
        "wgpu"
    }

    fn execute(
        &self,
        graph: &VisionGraph,
        weights: &WeightStore,
        inputs: &[AiTensor],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<AiTensor>, GraphRunStats)> {
        let (outputs, stats, _) = self.execute_with_stats(graph, weights, inputs, budget)?;
        Ok((outputs, stats))
    }
}

struct LiveNode {
    slot: GpuTensorSlot,
    shape: TensorShape,
    byte_len: u64,
}

const fn map_cosine_mode(norm: VectorNorm) -> GpuCosineMode {
    match norm {
        VectorNorm::PreNormalized => GpuCosineMode::PreNormalized,
        VectorNorm::Normalize => GpuCosineMode::Normalize,
    }
}

fn op_weight_names(op: &TensorOp) -> [Option<&str>; 2] {
    match op {
        TensorOp::Conv2d { weight, bias, .. }
        | TensorOp::DepthwiseConv2d { weight, bias, .. }
        | TensorOp::Linear { weight, bias } => [Some(weight.as_str()), bias.as_deref()],
        TensorOp::FoldedBatchNorm { scale, shift } => [Some(scale.as_str()), Some(shift.as_str())],
        TensorOp::LayerNorm { weight, bias, .. } => [weight.as_deref(), bias.as_deref()],
        TensorOp::MatMul
        | TensorOp::ReLU
        | TensorOp::SiLU
        | TensorOp::GELU
        | TensorOp::MaxPool2d { .. }
        | TensorOp::UpsampleNearest2x
        | TensorOp::GlobalAvgPool { .. }
        | TensorOp::Softmax { .. }
        | TensorOp::Add
        | TensorOp::Concat { .. } => [None, None],
    }
}

fn resolve_weight_ref<'a, 'g>(
    name: &'g str,
    weights: &WeightStore,
    cache: Option<&'a WgpuWeightCache>,
    weight_slots: &mut BTreeMap<&'g str, GpuTensorSlot>,
    session: &mut GpuTensorSession<'a>,
) -> ImgResult<GpuTensorRef<'a>> {
    if let Some(c) = cache {
        let buf = c.inner.buffers.get(name).ok_or_else(|| {
            ImgError::malformed(
                format!("WgpuWeightCache is missing referenced weight '{name}'"),
                None,
            )
        })?;
        return Ok(GpuTensorRef::External(buf));
    }
    if let Some(&slot) = weight_slots.get(name) {
        return Ok(GpuTensorRef::Slot(slot));
    }
    let tensor = weights.require(name)?;
    let slot = session.upload_f32(tensor.as_slice())?;
    weight_slots.insert(name, slot);
    Ok(GpuTensorRef::Slot(slot))
}

fn infer_node_output_shape(
    node: &GraphNode,
    in_shapes: &[TensorShape],
    weights: &WeightStore,
) -> ImgResult<TensorShape> {
    match &node.op {
        TensorOp::Conv2d { weight, params, .. } => {
            let [n, cin, in_h, in_w] = in_shapes[0].as_nchw("Conv2d input")?;
            let [cout, w_cin, kh, kw] =
                weights.require(weight)?.shape().as_nchw("Conv2d weight")?;
            if n == 0 {
                return Err(ImgError::malformed("Conv2d batch size must be > 0", None));
            }
            if cin != w_cin {
                return Err(ImgError::malformed_bounds(
                    "Conv2d input channel mismatch",
                    None,
                    w_cin as u64,
                    cin as u64,
                ));
            }
            let [out_h, out_w] = params.output_hw(in_h, in_w, kh, kw)?;
            TensorShape::new(vec![n, cout, out_h, out_w])
        }
        TensorOp::DepthwiseConv2d { weight, params, .. } => {
            let [n, c, in_h, in_w] = in_shapes[0].as_nchw("DepthwiseConv2d input")?;
            let [wc, _, kh, kw] = weights
                .require(weight)?
                .shape()
                .as_nchw("DepthwiseConv2d weight")?;
            if n == 0 {
                return Err(ImgError::malformed(
                    "DepthwiseConv2d batch size must be > 0",
                    None,
                ));
            }
            if c != wc {
                return Err(ImgError::malformed_bounds(
                    "DepthwiseConv2d channel mismatch",
                    None,
                    wc as u64,
                    c as u64,
                ));
            }
            let [out_h, out_w] = params.output_hw(in_h, in_w, kh, kw)?;
            TensorShape::new(vec![n, c, out_h, out_w])
        }
        TensorOp::Linear { weight, .. } => {
            let Some((&in_k, prefix)) = in_shapes[0].dims().split_last() else {
                return Err(ImgError::malformed(
                    "Linear input must have rank >= 1",
                    None,
                ));
            };
            let [m, k] = weights.require(weight)?.shape().as_2d("Linear weight")?;
            if in_k != k {
                return Err(ImgError::malformed_bounds(
                    "Linear input last dimension does not match weight columns",
                    None,
                    k as u64,
                    in_k as u64,
                ));
            }
            let mut out_dims = prefix.to_vec();
            out_dims.push(m);
            TensorShape::new(out_dims)
        }
        TensorOp::MatMul => match (in_shapes[0].dims(), in_shapes[1].dims()) {
            (&[m, k1], &[k2, n]) if k1 == k2 => TensorShape::new(vec![m, n]),
            (&[b1, m, k1], &[b2, k2, n]) if b1 == b2 && k1 == k2 => {
                TensorShape::new(vec![b1, m, n])
            }
            (ad, bd) => Err(ImgError::malformed(
                format!("incompatible MatMul shapes {ad:?} and {bd:?}"),
                None,
            )),
        },
        TensorOp::FoldedBatchNorm { scale, .. } => {
            let c = match in_shapes[0].dims() {
                &[_, c, _, _] | &[_, c] => c,
                other => {
                    return Err(ImgError::malformed(
                        format!("FoldedBatchNorm expects [N, C, H, W] or [N, C], got {other:?}"),
                        None,
                    ));
                }
            };
            let sl = weights.require(scale)?.shape().as_1d(scale)?;
            if c != sl {
                return Err(ImgError::malformed_bounds(
                    "FoldedBatchNorm channel mismatch",
                    None,
                    sl as u64,
                    c as u64,
                ));
            }
            Ok(in_shapes[0].clone())
        }
        TensorOp::LayerNorm { weight, bias, .. } => {
            let Some(&d) = in_shapes[0].dims().last() else {
                return Err(ImgError::malformed(
                    "LayerNorm input must have rank >= 1",
                    None,
                ));
            };
            if d == 0 {
                return Err(ImgError::malformed(
                    "LayerNorm normalized axis must be non-zero",
                    None,
                ));
            }
            if let Some(wn) = weight {
                let wl = weights.require(wn)?.shape().as_1d(wn)?;
                if wl != d {
                    return Err(ImgError::malformed_bounds(
                        "LayerNorm weight length mismatch",
                        None,
                        d as u64,
                        wl as u64,
                    ));
                }
            }
            if let Some(bn) = bias {
                let bl = weights.require(bn)?.shape().as_1d(bn)?;
                if bl != d {
                    return Err(ImgError::malformed_bounds(
                        "LayerNorm bias length mismatch",
                        None,
                        d as u64,
                        bl as u64,
                    ));
                }
            }
            Ok(in_shapes[0].clone())
        }
        TensorOp::ReLU | TensorOp::SiLU | TensorOp::GELU => Ok(in_shapes[0].clone()),
        TensorOp::MaxPool2d { params } => {
            let [n, c, in_h, in_w] = in_shapes[0].as_nchw("MaxPool2d input")?;
            let [out_h, out_w] = params.output_hw(in_h, in_w)?;
            TensorShape::new(vec![n, c, out_h, out_w])
        }
        TensorOp::UpsampleNearest2x => {
            let [n, c, in_h, in_w] = in_shapes[0].as_nchw("UpsampleNearest2x input")?;
            let out_h = in_h
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("upsample2x_h", Some(in_h as u64), Some(2)))?;
            let out_w = in_w
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("upsample2x_w", Some(in_w as u64), Some(2)))?;
            TensorShape::new(vec![n, c, out_h, out_w])
        }
        TensorOp::GlobalAvgPool { keepdims } => {
            let [n, c, h, w] = in_shapes[0].as_nchw("GlobalAvgPool input")?;
            if h == 0 || w == 0 {
                return Err(ImgError::malformed(
                    "GlobalAvgPool spatial dimensions must be strictly positive",
                    None,
                ));
            }
            if *keepdims {
                TensorShape::new(vec![n, c, 1, 1])
            } else {
                TensorShape::new(vec![n, c])
            }
        }
        TensorOp::Softmax { axis } => {
            let dims = in_shapes[0].dims();
            if *axis >= dims.len() {
                return Err(ImgError::malformed_bounds(
                    format!("Softmax axis {axis} out of range for rank {}", dims.len()),
                    None,
                    dims.len() as u64,
                    *axis as u64,
                ));
            }
            if dims[*axis] == 0 {
                return Err(ImgError::malformed(
                    "Softmax axis length must be strictly positive",
                    None,
                ));
            }
            Ok(in_shapes[0].clone())
        }
        TensorOp::Add => {
            if in_shapes[0] != in_shapes[1] {
                return Err(ImgError::malformed(
                    format!(
                        "Add shape mismatch: {:?} vs {:?}",
                        in_shapes[0].dims(),
                        in_shapes[1].dims()
                    ),
                    None,
                ));
            }
            Ok(in_shapes[0].clone())
        }
        TensorOp::Concat { axis } => {
            let Some(first) = in_shapes.first() else {
                return Err(ImgError::malformed(
                    "Concat requires at least one input tensor",
                    None,
                ));
            };
            let ref_dims = first.dims();
            if *axis >= ref_dims.len() {
                return Err(ImgError::malformed_bounds(
                    format!(
                        "Concat axis {axis} out of range for rank {}",
                        ref_dims.len()
                    ),
                    None,
                    ref_dims.len() as u64,
                    *axis as u64,
                ));
            }
            let mut out_axis = 0usize;
            for (idx, s) in in_shapes.iter().enumerate() {
                let d = s.dims();
                if d.len() != ref_dims.len() {
                    return Err(ImgError::malformed(
                        format!(
                            "Concat input {idx} rank {} does not match {}",
                            d.len(),
                            ref_dims.len()
                        ),
                        None,
                    ));
                }
                for (ax, (&a, &b)) in d.iter().zip(ref_dims.iter()).enumerate() {
                    if ax != *axis && a != b {
                        return Err(ImgError::malformed(
                            format!("Concat input {idx} dim {ax} mismatch: expected {b}, got {a}"),
                            None,
                        ));
                    }
                }
                out_axis = out_axis.checked_add(d[*axis]).ok_or_else(|| {
                    ImgError::overflow(
                        "concat_axis_len",
                        Some(out_axis as u64),
                        Some(d[*axis] as u64),
                    )
                })?;
            }
            let mut out_dims = ref_dims.to_vec();
            out_dims[*axis] = out_axis;
            TensorShape::new(out_dims)
        }
    }
}

fn require_wref<'a>(r: Option<GpuTensorRef<'a>>, label: &str) -> ImgResult<GpuTensorRef<'a>> {
    r.ok_or_else(|| ImgError::malformed(format!("internal error: missing {label} ref"), None))
}

fn safe_dim_product(dims: &[usize]) -> usize {
    if dims.contains(&0) {
        return 0;
    }
    dims.iter().copied().fold(1usize, usize::saturating_mul)
}

fn dispatch_graph_node<'a>(
    session: &mut GpuTensorSession<'a>,
    node: &GraphNode,
    in_shapes: &[TensorShape],
    in_refs: &[GpuTensorRef<'a>],
    w_refs: [Option<GpuTensorRef<'a>>; 2],
    weights: &WeightStore,
) -> ImgResult<GpuTensorSlot> {
    match &node.op {
        TensorOp::Conv2d { weight, params, .. } => {
            let input_nchw = in_shapes[0].as_nchw("Conv2d input")?;
            let [cout, _, kh, kw] = weights.require(weight)?.shape().as_nchw("Conv2d weight")?;
            session.dispatch(&GpuTensorDispatch::Conv2d {
                input: in_refs[0],
                weight: require_wref(w_refs[0], "Conv2d weight")?,
                bias: w_refs[1],
                params: GpuConv2dParams {
                    input_nchw,
                    cout,
                    kernel: [kh, kw],
                    stride: params.stride,
                    padding: params.padding,
                    dilation: params.dilation,
                    groups: 1,
                },
            })
        }
        TensorOp::DepthwiseConv2d { weight, params, .. } => {
            let input_nchw = in_shapes[0].as_nchw("DepthwiseConv2d input")?;
            let [_, _, kh, kw] = weights
                .require(weight)?
                .shape()
                .as_nchw("DepthwiseConv2d weight")?;
            session.dispatch(&GpuTensorDispatch::DepthwiseConv2d {
                input: in_refs[0],
                weight: require_wref(w_refs[0], "DepthwiseConv2d weight")?,
                bias: w_refs[1],
                params: GpuDepthwiseConv2dParams {
                    input_nchw,
                    kernel: [kh, kw],
                    stride: params.stride,
                    padding: params.padding,
                    dilation: params.dilation,
                },
            })
        }
        TensorOp::Linear { weight, .. } => {
            let [out_features, k] = weights.require(weight)?.shape().as_2d("Linear weight")?;
            let rows = in_shapes[0].numel() / k;
            session.dispatch(&GpuTensorDispatch::MatMul {
                a: in_refs[0],
                b: require_wref(w_refs[0], "Linear weight")?,
                bias: w_refs[1],
                params: GpuMatMulParams {
                    batch: 1,
                    m: rows,
                    n: out_features,
                    k,
                    transpose_b: true,
                    broadcast_b: true,
                },
            })
        }
        TensorOp::MatMul => {
            let (batch, m, k, n) = match (in_shapes[0].dims(), in_shapes[1].dims()) {
                (&[m, k], &[_, n]) => (1, m, k, n),
                (&[b, m, k], &[_, _, n]) => (b, m, k, n),
                (ad, bd) => {
                    return Err(ImgError::malformed(
                        format!("incompatible MatMul shapes {ad:?} and {bd:?}"),
                        None,
                    ));
                }
            };
            session.dispatch(&GpuTensorDispatch::MatMul {
                a: in_refs[0],
                b: in_refs[1],
                bias: None,
                params: GpuMatMulParams {
                    batch,
                    m,
                    n,
                    k,
                    transpose_b: false,
                    broadcast_b: false,
                },
            })
        }
        TensorOp::FoldedBatchNorm { .. } => {
            let (batch, channels, plane) = match in_shapes[0].dims() {
                &[n, c, h, w] => (n, c, if n == 0 { 0 } else { h * w }),
                &[n, c] => (n, c, 1),
                other => {
                    return Err(ImgError::malformed(
                        format!("FoldedBatchNorm expects [N, C, H, W] or [N, C], got {other:?}"),
                        None,
                    ));
                }
            };
            session.dispatch(&GpuTensorDispatch::FoldedBatchNorm {
                input: in_refs[0],
                scale: require_wref(w_refs[0], "FoldedBatchNorm scale")?,
                shift: require_wref(w_refs[1], "FoldedBatchNorm shift")?,
                batch,
                channels,
                plane,
            })
        }
        TensorOp::LayerNorm { eps, .. } => {
            let dim = *in_shapes[0]
                .dims()
                .last()
                .ok_or_else(|| ImgError::malformed("LayerNorm input must have rank >= 1", None))?;
            let rows = in_shapes[0].numel() / dim;
            session.dispatch(&GpuTensorDispatch::LayerNorm {
                input: in_refs[0],
                weight: w_refs[0],
                bias: w_refs[1],
                rows,
                dim,
                eps: *eps,
            })
        }
        TensorOp::ReLU => session.dispatch(&GpuTensorDispatch::Activation {
            input: in_refs[0],
            kind: GpuActivation::Relu,
        }),
        TensorOp::SiLU => session.dispatch(&GpuTensorDispatch::Activation {
            input: in_refs[0],
            kind: GpuActivation::Silu,
        }),
        TensorOp::GELU => session.dispatch(&GpuTensorDispatch::Activation {
            input: in_refs[0],
            kind: GpuActivation::Gelu,
        }),
        TensorOp::MaxPool2d { params } => {
            let input_nchw = in_shapes[0].as_nchw("MaxPool2d input")?;
            session.dispatch(&GpuTensorDispatch::MaxPool2d {
                input: in_refs[0],
                params: GpuPool2dParams {
                    input_nchw,
                    kernel: params.kernel,
                    stride: params.stride,
                    padding: params.padding,
                },
            })
        }
        TensorOp::UpsampleNearest2x => session.dispatch(&GpuTensorDispatch::UpsampleNearest2x {
            input: in_refs[0],
            input_nchw: in_shapes[0].as_nchw("UpsampleNearest2x input")?,
        }),
        TensorOp::GlobalAvgPool { .. } => session.dispatch(&GpuTensorDispatch::GlobalAvgPool {
            input: in_refs[0],
            input_nchw: in_shapes[0].as_nchw("GlobalAvgPool input")?,
        }),
        TensorOp::Softmax { axis } => {
            let dims = in_shapes[0].dims();
            let outer = safe_dim_product(&dims[..*axis]);
            let inner = safe_dim_product(&dims[*axis + 1..]);
            session.dispatch(&GpuTensorDispatch::Softmax {
                input: in_refs[0],
                outer,
                axis_len: dims[*axis],
                inner,
            })
        }
        TensorOp::Add => session.dispatch(&GpuTensorDispatch::Add {
            a: in_refs[0],
            b: in_refs[1],
        }),
        TensorOp::Concat { axis } => {
            let ref_dims = in_shapes[0].dims();
            let outer = safe_dim_product(&ref_dims[..*axis]);
            let inner = safe_dim_product(&ref_dims[*axis + 1..]);
            let items: Vec<GpuConcatInput<'a>> = in_refs
                .iter()
                .zip(in_shapes.iter())
                .map(|(&tensor, s)| GpuConcatInput {
                    tensor,
                    axis_len: s.dims()[*axis],
                })
                .collect();
            session.dispatch(&GpuTensorDispatch::Concat {
                inputs: &items,
                outer,
                inner,
            })
        }
    }
}
