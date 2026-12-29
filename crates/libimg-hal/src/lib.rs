#![forbid(unsafe_code)]

//! Portable CPU SIMD capability dispatch, 4-path sparse tile kernel execution,
//! and sequential / optional rayon parallel executors for `libimg`.

pub mod cpu;
pub mod exec;
pub mod profile;

pub use cpu::{
    CpuBackend, CpuCapabilities, ExecutionStats, PartialBinaryDispatchMode, SimdLevel,
    TileKernelConfig,
};
#[cfg(feature = "parallel")]
pub use exec::RayonExecutor;
pub use exec::{SequentialExecutor, TileExecutor};
pub use profile::{
    BASELINE_WORKGROUP_STORAGE_BYTES, CpuIsaFeatures, CpuTopology, CpuWorkloadKind,
    DEFAULT_L1_BLOCK_ELEMS, GpuBufferPlan, GpuCapabilities, GpuComputeTier, GpuTileSizing,
    MAX_TUNING_L1_BLOCK_ELEMS, MAX_TUNING_TILE_EDGE, MAX_TUNING_WORKGROUP_INVOCATIONS,
    MemoryArchitecture, SimulationSpec, SimulationTarget, TargetCapabilities, TuningOverrides,
    TuningProfile,
};
#[cfg(not(target_arch = "wasm32"))]
pub use profile::{GpuDispatchProfile, MetalGpuFamily};
