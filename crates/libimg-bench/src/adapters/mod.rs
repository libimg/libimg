#![forbid(unsafe_code)]

mod agent;
mod bombs;
mod dispatch;
mod image_rs_exec;
mod libimg_exec;
mod masks;
mod multirep;
mod multirep_r5;
mod multirep_tiles;
mod raw;
mod reference;
mod streaming;
mod subprocess;
mod wgpu;

#[cfg(test)]
mod tests;

pub use dispatch::{enrich_wasm_binary_spec, execute_workload_once, resolve_adapter};
pub use multirep::DEFAULT_MULTI_REP_DIRTY_FRAC;
pub use streaming::supports_zero_preload_tstream;
pub use subprocess::build_subprocess_args;

use crate::memory::ProcMemSnapshot;
use crate::oracles::{BombGateResult, OracleImage};
use crate::wasm_runner::{BuiltWasmBundle, WasmRunOutput};
use libimg_bench_schema::{
    BinarySpec, GpuTimingMetrics, InputSpec, MultiRepMetrics, ResourceBudget, ServingTimingMetrics,
    SparseMaskMetrics, TestSpec,
};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub enum AdapterKind {
    LibimgSafe,
    LibimgSimd,
    LibimgWgpu,
    LibimgRaw,
    LibimgAgent,
    DenseNoopTile,
    ImageRs,
    ZuneJpeg,
    ReferenceOracle,
    SubprocessCli {
        executable: PathBuf,
        template_args: Vec<String>,
        library_name: String,
    },
    Wasm {
        wasm_path: PathBuf,
        chrome_bundle: Option<BuiltWasmBundle>,
    },
}

#[derive(Debug, Clone)]
pub struct WorkloadOutcome {
    pub output_image: Option<OracleImage>,
    pub multi_rep: Option<MultiRepMetrics>,
    pub sparse_mask: Option<SparseMaskMetrics>,
    pub bomb_gate: Option<BombGateResult>,
    pub wasm_output: Option<WasmRunOutput>,
    pub subprocess_mem: Option<ProcMemSnapshot>,
    pub serving_timing: Option<ServingTimingMetrics>,
    pub gpu_timing: Option<GpuTimingMetrics>,
    pub vram_peak_bytes: Option<u64>,
    pub h2d_bytes: Option<u64>,
    pub d2h_bytes: Option<u64>,
    pub gpu_leaked_bytes: Option<u64>,
    pub header_ingest_bytes: Option<u64>,
    pub src_pixels: u64,
    pub dst_pixels: u64,
    pub src_bytes: u64,
    pub dst_bytes: u64,
    pub temp_disk_bytes: u64,
    pub fusion_speedup: Option<f64>,
    pub dram_amplification: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct WorkloadRequest<'a> {
    pub adapter: &'a AdapterKind,
    pub binary: &'a BinarySpec,
    pub input: &'a InputSpec,
    pub test: &'a TestSpec,
    pub asset_path: &'a Path,
    pub input_bytes: &'a [u8],
    pub threads: u32,
    pub worker_pool_m: u32,
    pub produce_oracle_output: bool,
}

pub(crate) fn to_libimg_budget(budget: &ResourceBudget) -> libimg::ResourceBudget {
    let mut out = libimg::ResourceBudget {
        max_live_bytes: budget.max_live_bytes.max(1),
        max_total_bytes: budget.max_total_bytes.max(budget.max_live_bytes.max(1)),
        // Match ReferenceOracle's 128-frame animated bomb gate default when max_frames is omitted.
        max_frames: budget.max_frames.unwrap_or(128).max(1),
        ..libimg::ResourceBudget::default()
    };
    if let Some(mb) = budget.max_bytes_read {
        out.max_bytes_read = mb.max(1);
    }
    if let Some(ms) = budget.max_scans {
        out.max_scans = ms.max(1);
    }
    if budget.max_wall_ms > 0 {
        out.max_wall_ms = budget.max_wall_ms;
    }
    out
}
