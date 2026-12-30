#![forbid(unsafe_code)]

//! Safe, portable WebGPU/Vulkan/Metal/DX12 compute backend for `libimg`, combining:
//! - [`shaders`]: 41 static WGSL compute shaders (`rgba_u8_to_f32`, fused `opchain`, sparse
//!   active-tile `masked_lerp_rgba_f32`, `var<workgroup>`-tiled separable `convolve_h`/`convolve_v`,
//!   `rgba_f32_to_u8`, `tonemap`, separable `resample_h`/`resample_v`, `mipmap_2x2`, SmartRAW
//!   `hot_pixel`/`bayer_demosaic`/`bayer_rcd`/`bayer_amaze`/`highlight_recover`/
//!   `guided_highlight`/`dcp_transform`/`defringe`/`cfa_denoise`/`xtrans_demosaic`/
//!   `xtrans_directional`/`xtrans_markesteijn`/`raw_denoise`, guided-filter local tone mapping
//!   `ltm_prep`/`ltm_box_h`/`ltm_box_v`/`ltm_apply`, Burst HDR `burst_align`/`burst_merge`,
//!   1D/3D `.cube` LUT `cube_lut`, exact ICC v2/v4 `icc_softproof`,
//!   `var<workgroup>`-tiled separable `sharpen`, fused `rgba_mega`/`sharpen_mega`,
//!   `StyleProfile` `style_pointwise`/`style_spatial`, single-pass `geometry_warp`,
//!   zero-readback `display_export`, and M26 fused `m26_pointwise_grade`, `m26_blend_mask`, and
//!   `var<workgroup>`-tiled/separable `m26_spatial_fx`)
//!   validated at compile/init boundaries via `naga::front::wgsl::parse_str` +
//!   `naga::valid::Validator` (and verified for Metal MSL translation in tests).
//! - [`backend`]: [`WgpuBackend`] executing GPU-resident [`GpuImageHandle`] / [`GpuGraph`] and
//!   ping-pong `STORAGE` buffer chains (`0` intermediate readbacks), persistent pinned staging
//!   ([`PinnedStagingRing`]), optional `MAPPABLE_PRIMARY_BUFFERS` unified-memory zero-copy staging,
//!   [`GpuTuning`] workgroup/staging/budget sizing, and explicit 3-number + `T_chain(K)` +
//!   [`GpuStageTelemetry`] timing & `vram_peak_bytes`/`h2d_bytes`/`d2h_bytes` accounting.
//! - [`tensor`]: 16 generic, lazily validated/compiled WGSL `f32` tensor, linear-algebra, and
//!   inverse-affine warp compute shaders ([`ALL_TENSOR_SHADERS`], `var<workgroup> <= 2,048 B`)
//!   plus [`GpuTensorRunner`] / [`GpuTensorSession`] / [`GpuTensorDispatch`] with
//!   `ResourceBudget`-bounded dead-activation buffer pooling and zero-copy unified-memory support.

pub mod backend;
pub mod shaders;
pub mod tensor;

pub use ::wgpu as raw_wgpu;

#[cfg(not(target_arch = "wasm32"))]
pub use backend::{
    BatchDoubleBuffer, BatchGpuOp, BatchMode, BatchReport, GpuBlendMask, GpuBlendMaskRequest,
    GpuBlendOutput, GpuCubeLutParams, GpuMaskImageSource, GpuPointwiseGradeParams,
    GpuSoftProofOutput, GpuSoftProofParams, GpuSpatialFx, GpuStyleProfileParams,
};
pub use backend::{
    DEFAULT_GPU_FRAME_LAG, GpuAdapterInfo, GpuBackendSelection, GpuBayerAlgorithm,
    GpuBayerDemosaicParams, GpuBenchmarkReport, GpuBenchmarkRequest, GpuBurstFrameF32,
    GpuBurstOptions, GpuBurstOutput, GpuBurstStats, GpuCfaDenoiseParams, GpuDcpParams,
    GpuDefringeParams, GpuDisplayColorSpace, GpuDisplayExportOptions, GpuDisplayFormat,
    GpuExecOutput, GpuGraph, GpuGraphOp, GpuGraphOutput, GpuGraphPlan, GpuGraphWorkspace,
    GpuHighlightRecoverParams, GpuHighlightRecoveryMode, GpuHotPixelParams, GpuHsvLut,
    GpuHsvLutEncoding, GpuImageFormat, GpuImageHandle, GpuMemoryArchitecture, GpuOpChainParams,
    GpuRawDenoiseParams, GpuSharpenMode, GpuSharpenParams, GpuSparseDispatchStats, GpuStage,
    GpuStageTelemetry, GpuStagingMode, GpuTextureHandle, GpuTileConfig, GpuTilePlan, GpuTileRect,
    GpuTiledOutput, GpuTimingBreakdown, GpuTransferStats, GpuTuning, GpuXTransAlgorithm,
    GpuXTransDemosaicParams, GpuXTransPattern, MAX_CONVOLVE_RADIUS, MAX_GPU_BURST_ALIGN_RADIUS,
    MAX_GPU_BURST_BLOCK_SIZE, MAX_GPU_BURST_EV_ABS, MAX_GPU_BURST_FRAMES, MAX_GPU_DCP_HSV_ENTRIES,
    MAX_GPU_DCP_TONE_CURVE_LEN, MAX_GPU_DISPLAY_F16_VALUE, MAX_GPU_GRAPH_OPS,
    MAX_GPU_SHARPEN_AMOUNT, MAX_GPU_SHARPEN_SIGMA, PackedU8Input, PinnedStagingRing, WgpuBackend,
    WgpuConfig, lower_compiled_opchain, lower_opchain_unfused, probe_adapter,
    probe_default_adapter,
};
pub use shaders::{
    ALL_SHADERS, BAYER_AMAZE_WGSL, BAYER_DEMOSAIC_WGSL, BAYER_RCD_WGSL, BURST_ALIGN_WGSL,
    BURST_MERGE_WGSL, CFA_DENOISE_WGSL, CONVOLVE_H_WGSL, CONVOLVE_V_WGSL, CUBE_LUT_WGSL,
    DCP_TRANSFORM_WGSL, DEFRINGE_WGSL, DISPLAY_EXPORT_WGSL, GEOMETRY_WARP_WGSL,
    GUIDED_HIGHLIGHT_WGSL, HIGHLIGHT_RECOVER_WGSL, HOT_PIXEL_WGSL, ICC_SOFTPROOF_WGSL,
    LTM_APPLY_WGSL, LTM_BOX_H_WGSL, LTM_BOX_V_WGSL, LTM_PREP_WGSL, M26_BLEND_MASK_WGSL,
    M26_POINTWISE_GRADE_WGSL, M26_SPATIAL_FX_WGSL, MASKED_LERP_RGBA_F32_WGSL,
    MAX_SHARED_BOX_RADIUS, MAX_SHARED_CONVOLVE_RADIUS, MAX_WORKGROUP_STORAGE_BYTES,
    MIPMAP_2X2_WGSL, OPCHAIN_WGSL, RAW_DENOISE_WGSL, RESAMPLE_H_WGSL, RESAMPLE_V_WGSL,
    RGBA_F32_TO_U8_WGSL, RGBA_MEGA_WGSL, RGBA_U8_TO_F32_WGSL, SHARPEN_MEGA_WGSL, SHARPEN_WGSL,
    STYLE_POINTWISE_WGSL, STYLE_SPATIAL_WGSL, ShaderDescriptor, TONEMAP_WGSL, ValidatedShader,
    WORKGROUP_EDGE_2D, XTRANS_DEMOSAIC_WGSL, XTRANS_DIRECTIONAL_WGSL, XTRANS_MARKESTEIJN_WGSL,
    validate_all_shaders, validate_wgsl,
};
pub use tensor::{
    ALL_TENSOR_SHADERS, GpuActivation, GpuAttentionParams, GpuConcatInput, GpuConv2dParams,
    GpuCosineMode, GpuCosineParams, GpuDepthwiseConv2dParams, GpuEmbeddingLookupParams,
    GpuMatMulParams, GpuPool2dParams, GpuTensorBuffer, GpuTensorDispatch, GpuTensorRef,
    GpuTensorRunner, GpuTensorSession, GpuTensorSlot, GpuTensorStats, GpuWarpFilter,
    GpuWarpRgbToNchwParams, TENSOR_ACTIVATION_WGSL, TENSOR_ADD_WGSL, TENSOR_CONCAT_WGSL,
    TENSOR_CONV2D_WGSL, TENSOR_COSINE_SIMILARITY_WGSL, TENSOR_DEPTHWISE_CONV2D_WGSL,
    TENSOR_EMBEDDING_LOOKUP_WGSL, TENSOR_FOLDED_BATCH_NORM_WGSL, TENSOR_GLOBAL_AVG_POOL_WGSL,
    TENSOR_LAYER_NORM_WGSL, TENSOR_MATMUL_WGSL, TENSOR_MAX_EXACT_F32_INDEX, TENSOR_MAX_POOL2D_WGSL,
    TENSOR_MAX_WORKGROUP_STORAGE_BYTES, TENSOR_SCALED_DOT_PRODUCT_ATTENTION_WGSL,
    TENSOR_SOFTMAX_WGSL, TENSOR_TILE_EDGE, TENSOR_UPSAMPLE_NEAREST_2X_WGSL,
    TENSOR_WARP_RGB_TO_NCHW_WGSL, TENSOR_WORKGROUP_1D, validate_all_tensor_shaders,
};
