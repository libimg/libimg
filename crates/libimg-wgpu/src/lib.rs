#![forbid(unsafe_code)]

//! Safe, portable WebGPU/Vulkan/Metal/DX12 compute backend for `libimg`, combining:
//! - [`shaders`]: 12 static WGSL compute shaders (`rgba_u8_to_f32`, fused `opchain`, sparse
//!   active-tile `masked_lerp_rgba_f32`, `var<workgroup>`-tiled separable `convolve_h`/`convolve_v`,
//!   `rgba_f32_to_u8`, `tonemap`, separable `resample_h`/`resample_v`, `mipmap_2x2`, and SmartRAW
//!   `bayer_demosaic`/`highlight_recover`) validated at compile/init boundaries via
//!   `naga::front::wgsl::parse_str` + `naga::valid::Validator` (and verified for Metal MSL
//!   translation in tests).
//! - [`backend`]: [`WgpuBackend`] executing GPU-resident [`GpuImageHandle`] / [`GpuGraph`] and
//!   ping-pong `STORAGE` buffer chains (`0` intermediate readbacks), persistent pinned staging
//!   ([`PinnedStagingRing`]), optional `MAPPABLE_PRIMARY_BUFFERS` unified-memory zero-copy staging,
//!   and explicit 3-number + `T_chain(K)` + [`GpuStageTelemetry`] timing &
//!   `vram_peak_bytes`/`h2d_bytes`/`d2h_bytes` accounting.

pub mod backend;
pub mod shaders;

pub use backend::{
    DEFAULT_GPU_FRAME_LAG, GpuAdapterInfo, GpuBackendSelection, GpuBayerAlgorithm,
    GpuBayerDemosaicParams, GpuBenchmarkReport, GpuBenchmarkRequest, GpuExecOutput, GpuGraph,
    GpuGraphOp, GpuGraphOutput, GpuGraphPlan, GpuHighlightRecoverParams, GpuHighlightRecoveryMode,
    GpuImageFormat, GpuImageHandle, GpuMemoryArchitecture, GpuOpChainParams,
    GpuSparseDispatchStats, GpuStage, GpuStageTelemetry, GpuStagingMode, GpuTimingBreakdown,
    GpuTransferStats, MAX_CONVOLVE_RADIUS, MAX_GPU_GRAPH_OPS, PackedU8Input, PinnedStagingRing,
    WgpuBackend, WgpuConfig, lower_compiled_opchain, lower_opchain_unfused, probe_adapter,
    probe_default_adapter,
};
pub use shaders::{
    ALL_SHADERS, BAYER_DEMOSAIC_WGSL, CONVOLVE_H_WGSL, CONVOLVE_V_WGSL, HIGHLIGHT_RECOVER_WGSL,
    MASKED_LERP_RGBA_F32_WGSL, MAX_SHARED_CONVOLVE_RADIUS, MAX_WORKGROUP_STORAGE_BYTES,
    MIPMAP_2X2_WGSL, OPCHAIN_WGSL, RESAMPLE_H_WGSL, RESAMPLE_V_WGSL, RGBA_F32_TO_U8_WGSL,
    RGBA_U8_TO_F32_WGSL, ShaderDescriptor, TONEMAP_WGSL, ValidatedShader, WORKGROUP_EDGE_2D,
    validate_all_shaders, validate_wgsl,
};
