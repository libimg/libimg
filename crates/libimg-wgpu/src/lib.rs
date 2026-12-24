#![forbid(unsafe_code)]

//! Safe, portable WebGPU/Vulkan/Metal/DX12 compute backend for `libimg`, combining:
//! - [`shaders`]: static WGSL compute shaders (`rgba_u8_to_f32`, fused `opchain`, sparse active-tile
//!   `masked_lerp_rgba_f32`, separable `convolve_h`/`convolve_v`, and `rgba_f32_to_u8`) validated
//!   at compile/init boundaries via `naga::front::wgsl::parse_str` + `naga::valid::Validator`.
//! - [`backend`]: [`WgpuBackend`] executing GPU-resident ping-pong `STORAGE` buffer chains (`0`
//!   intermediate readbacks), persistent pinned staging ([`PinnedStagingRing`]), and explicit
//!   3-number + `T_chain(K)` timing & `vram_peak_bytes`/`h2d_bytes`/`d2h_bytes` accounting.

pub mod backend;
pub mod shaders;

pub use backend::{
    DEFAULT_GPU_FRAME_LAG, GpuAdapterInfo, GpuBackendSelection, GpuBenchmarkReport,
    GpuBenchmarkRequest, GpuExecOutput, GpuOpChainParams, GpuSparseDispatchStats, GpuStage,
    GpuTimingBreakdown, GpuTransferStats, PackedU8Input, PinnedStagingRing, WgpuBackend,
    WgpuConfig, lower_compiled_opchain, lower_opchain_unfused, probe_adapter,
    probe_default_adapter,
};
pub use shaders::{
    ALL_SHADERS, CONVOLVE_H_WGSL, CONVOLVE_V_WGSL, MASKED_LERP_RGBA_F32_WGSL, OPCHAIN_WGSL,
    RGBA_F32_TO_U8_WGSL, RGBA_U8_TO_F32_WGSL, ShaderDescriptor, ValidatedShader, WORKGROUP_EDGE_2D,
    validate_all_shaders, validate_wgsl,
};
