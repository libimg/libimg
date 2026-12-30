#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! Safe, stateless, pure-Rust live image AI foundation for `libimg`.
//!
//! `libimg-ai` owns **stateless single- and batch-image compute only**:
//! - [`safetensors`]: strict `ResourceBudget`-bounded zero-copy `.safetensors`
//!   reader (`F32`, `F16`, `BF16`, `I8`, `U8`) and deterministic serializer.
//! - [`tensor`]: [`TensorDType`], [`TensorShape`], [`AiTensor`],
//!   [`ColorEncoding`], and SHA-256-verified [`ModelManifest`].
//! - [`preprocess`]: [`ImagePreprocess`] (`Letterbox` / `CenterCrop`, EXIF
//!   orientation, color transfer, RGB/BGR mean/std normalization) from
//!   `libimg_ir::ImageViewF32` / `RGBA_F32` reusing `libimg-ops`.
//! - [`align`]: [`NormRect`], [`FaceLandmarks5`], and exact 2D Umeyama
//!   [`SimilarityAlign`] (`112 × 112` ArcFace bilinear warp).
//! - [`nms`]: deterministic, strictly finite [`nms_detections`] and
//!   [`soft_nms_detections`].
//! - [`vector`]: overflow-safe [`l2_normalize`], FMA-free 0-ULP [`dot_f32`] /
//!   [`cosine_dot_f32_batch`] (optional `libimg-simd` dispatch via `feature =
//!   "simd"`), and deterministic tiled [`cosine_top_k`].
//! - [`graph`]: pure-Rust [`TensorOp`] / [`VisionGraph`] DAG, BatchNorm
//!   folding, [`WeightStore`], [`VisionModelBackend`], and `<= 12`-worker
//!   [`CpuVisionBackend`].
//! - [`tokenizer`]: pure-Rust, `ResourceBudget`-bounded CLIP-compatible
//!   byte-level BPE [`ClipBpeTokenizer`] and [`TokenizedBatch`].
//! - [`model`]: stateless [`FaceDetector`], [`FaceEmbedder`],
//!   [`ImageEmbedder`], [`TextEmbedder`], and [`Segmenter`] traits plus
//!   graph-backed implementations.
//! - [`provider`]: modular [`BackendSelector`], [`ProviderPolicy`], and
//!   FFI-free [`ExecutionProvider`] / [`ExternalBackendRegistry`] negotiation
//!   seam driven by `libimg_hal::TargetCapabilities` (`Wgpu -> CpuSimd ->
//!   CpuScalar` fallback).
//! - `wgpu_backend` *(opt-in `feature = "wgpu"`)*: portable `WgpuVisionBackend`
//!   implementing [`VisionModelBackend`] over `libimg-wgpu` WGSL tensor/warp
//!   compute kernels, plus explicit `WgpuWeightCache` and `WgpuWarpNorm`.
//!
//! This crate intentionally contains **no** catalog database, cross-photo
//! clustering, persistent identity records, CRDT/XMP provenance, or model-hub
//! download logic.

pub mod align;
pub mod graph;
pub mod model;
pub mod nms;
mod parallel;
pub mod preprocess;
pub mod provider;
pub mod safetensors;
pub mod tensor;
pub mod tokenizer;
pub mod vector;
#[cfg(feature = "wgpu")]
pub mod wgpu_backend;

/// Returns `true` when `libimg-ai` was compiled with the optional `wgpu` feature.
#[inline]
pub const fn wgpu_compiled() -> bool {
    cfg!(feature = "wgpu")
}

/// Default worker-thread cap for parallel CPU tensor and vector execution
/// (matches `libimg_ops::DEFAULT_GRADE_WORKERS`).
pub const DEFAULT_AI_WORKERS: usize = 12;

/// Hard upper bound on worker threads used by `libimg-ai`
/// (matches `libimg_ops::MAX_GRADE_WORKERS`).
pub const MAX_AI_WORKERS: usize = 12;

#[cfg(not(target_arch = "wasm32"))]
const _: () = {
    assert!(DEFAULT_AI_WORKERS == libimg_ops::DEFAULT_GRADE_WORKERS);
    assert!(MAX_AI_WORKERS == libimg_ops::MAX_GRADE_WORKERS);
};

pub use align::{
    ARCFACE_112_SIZE, ARCFACE_112_TEMPLATE, AlignedCrop, FaceLandmarks5, MAX_ALIGN_SCALE,
    MIN_ALIGN_SCALE, NormRect, SimilarityAlign, SimilarityTransform2D,
};
pub use graph::{
    BatchNormStats, Conv2dParams, CpuVisionBackend, GraphNode, GraphRunStats, MAX_GRAPH_NODES,
    Pool2dParams, TensorGraph, TensorId, TensorOp, VisionGraph, VisionModelBackend, WeightStore,
    fold_batch_norm, fold_batch_norm_into_conv,
};
pub use model::{
    FACE_CANDIDATE_FIELDS, FaceDetector, FaceDetectorConfig, FaceEmbedder, FaceHeadLayout,
    GraphFaceDetector, GraphFaceEmbedder, GraphImageEmbedder, GraphSegmenter, GraphTextEmbedder,
    ImageEmbedder, SegmentationMask, Segmenter, SegmenterConfig, TextEmbedder, TextEmbedderConfig,
    TextPooling,
};
pub use nms::{Detection, NmsConfig, SoftNmsMethod, nms_detections, soft_nms_detections};
pub use parallel::default_ai_workers;
pub use preprocess::{ImageInput, ImagePreprocess, PreprocessTransform, ResizeMode};
pub use provider::{
    BackendSelector, ExecutionProvider, ExternalBackendRegistry, MAX_EXTERNAL_PROVIDERS,
    PowerPreference, ProviderCandidate, ProviderDescriptor, ProviderKind, ProviderPolicy,
    ProviderRejection, ProviderSelection, SelectedBackend,
};
pub use safetensors::{
    MAX_SAFETENSORS_HEADER_BYTES, MAX_SAFETENSORS_METADATA_ENTRIES, MAX_SAFETENSORS_TENSORS,
    SafeTensorEntry, SafeTensorsFile, TensorInfo, TensorView, serialize_safetensors,
};
pub use tensor::{
    AiTensor, ColorEncoding, MAX_EXACT_F32_INDEX, MAX_TENSOR_RANK, ModelManifest, SHA256_HEX_LEN,
    TensorDType, TensorShape, TensorSpec, bf16_to_f32, f16_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits, sha256_hex,
};
pub use tokenizer::{
    CLIP_END_OF_WORD, CLIP_EOT_TOKEN, CLIP_SOT_TOKEN, ClipBpeTokenizer, ClipTokenizerConfig,
    DEFAULT_CLIP_CONTEXT_LENGTH, MAX_CLIP_CONTEXT_LENGTH, MAX_TOKEN_BYTES,
    MAX_TOKENIZER_INPUT_BYTES, MAX_TOKENIZER_MERGES, MAX_TOKENIZER_VOCAB_SIZE,
    MIN_CLIP_CONTEXT_LENGTH, TokenizedBatch, clip_bytes_to_unicode, clip_unicode_to_byte,
};
pub use vector::{
    CosineMatch, CosineTopKOptions, VectorNorm, cosine_dot_f32_batch, cosine_dot_f32_batch_safe,
    cosine_top_k, cosine_top_k_with_options, dot_f32, dot_f32_safe, l2_norm_f32, l2_normalize,
    l2_normalize_in_place, simd_compiled,
};
#[cfg(feature = "wgpu")]
pub use wgpu_backend::{WgpuVisionBackend, WgpuWarpNorm, WgpuWeightCache};
