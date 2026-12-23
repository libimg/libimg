#![forbid(unsafe_code)]

//! Portable CPU SIMD capability dispatch, 4-path sparse tile kernel execution,
//! and sequential / optional rayon parallel executors for `libimg`.

pub mod cpu;
pub mod exec;

pub use cpu::{
    CpuBackend, CpuCapabilities, ExecutionStats, PartialBinaryDispatchMode, SimdLevel,
    TileKernelConfig,
};
#[cfg(feature = "parallel")]
pub use exec::RayonExecutor;
pub use exec::{SequentialExecutor, TileExecutor};
