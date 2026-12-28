//! Offline analytical roofline, CPU/GPU crossover, P/E-core thread-scaling, tile-size,
//! and Metal SIMD-group workgroup-occupancy simulator backed by explicit
//! [`libimg::SimulationTarget`] fixtures.
//!
//! All outputs are deterministic analytical estimates (`is_simulated = true`) derived from
//! parameterized [`SimulationSpec`] inputs and [`TuningProfile::for_capabilities`]; they
//! are never recorded into `data/benchmarks.sqlite` and never alter runtime
//! `TargetCapabilities::detect()`.

use std::fmt::Write as _;

use anyhow::{Result, bail};
use libimg::{SimulationSpec, SimulationTarget, TuningProfile};
use serde::Serialize;

const RGBA_F32_BYTES: u64 = 16;
const DEFAULT_WIDTH: u32 = 4096;
const DEFAULT_HEIGHT: u32 = 2160;
const MAX_SIM_DIM: u32 = 65_536;
const TILE_SWEEP_EDGES: [u32; 5] = [32, 64, 128, 256, 512];
const WORKGROUP_SWEEP: [[u32; 2]; 7] = [
    [8, 8],
    [16, 8],
    [16, 16],
    [32, 8],
    [8, 32],
    [32, 16],
    [32, 32],
];
const CROSSOVER_SWEEP_PIXELS: [u64; 8] = [
    16_384, 65_536, 131_072, 262_144, 524_288, 1_048_576, 2_073_600, 8_847_360,
];
/// Reference 1D convolution radius (`sigma = 4.0`, `25` taps) for tile/workgroup sweeps.
const REF_CONVOLVE_RADIUS: u32 = 12;
/// Maximum shared-memory 1D convolution radius in `libimg-wgpu` (`41` taps).
const MAX_SHARED_CONVOLVE_RADIUS: u32 = 20;

/// Output rendering format for `libimg-bench simulate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimulateFormat {
    Text,
    Json,
    Markdown,
}

impl SimulateFormat {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "text" | "summary" => Ok(Self::Text),
            "json" => Ok(Self::Json),
            "md" | "markdown" => Ok(Self::Markdown),
            other => bail!("unsupported simulate --format '{other}' (expected text, json, or md)"),
        }
    }
}

/// Options configuring an offline [`run_simulation`] pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimulateOptions {
    pub target: SimulationTarget,
    pub width: u32,
    pub height: u32,
}

impl Default for SimulateOptions {
    fn default() -> Self {
        Self {
            target: SimulationTarget::M2Max38Core,
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
        }
    }
}

/// Roofline bottleneck classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RooflineBound {
    Memory,
    Compute,
}

/// Representative pure-image kernel workload descriptor (per pixel).
#[derive(Debug, Clone, Copy)]
struct KernelWorkload {
    id: &'static str,
    label: &'static str,
    /// Arithmetic operations (FLOPs or equivalent FP32-lane ops) per output pixel.
    flops_per_px: f64,
    /// Minimum DRAM traffic (read + write) per pixel for a resident/zero-copy pass.
    resident_bytes_per_px: f64,
    /// Host input + output bytes per pixel copied by a staged upload/readback roundtrip
    /// (each staged transfer adds an extra read+write blit on unified memory).
    io_bytes_per_px: f64,
    /// `libimg-wgpu` `var<workgroup>` shared-memory bytes at `[16, 16]` (`0` if direct).
    wg_storage_bytes_16x16: u32,
}

const WORKLOADS: [KernelWorkload; 7] = [
    KernelWorkload {
        id: "gain_bias_rgba_f32",
        label: "Gain/bias RGBA f32 (in-place)",
        flops_per_px: 8.0,
        resident_bytes_per_px: 32.0,
        io_bytes_per_px: 32.0,
        wg_storage_bytes_16x16: 0,
    },
    KernelWorkload {
        id: "affine_4x4_rgba_f32",
        label: "Affine 4x4 RGBA f32",
        flops_per_px: 32.0,
        resident_bytes_per_px: 32.0,
        io_bytes_per_px: 32.0,
        wg_storage_bytes_16x16: 0,
    },
    KernelWorkload {
        id: "opchain_fused_srgb_tonemap",
        label: "Fused sRGB + 4x4 + AgX tone map",
        flops_per_px: 140.0,
        resident_bytes_per_px: 32.0,
        io_bytes_per_px: 8.0,
        wg_storage_bytes_16x16: 0,
    },
    KernelWorkload {
        id: "exr_f16_to_f32_rgba",
        label: "EXR f16->f32 RGBA (fp16 fcvtl)",
        flops_per_px: 8.0,
        resident_bytes_per_px: 24.0,
        io_bytes_per_px: 24.0,
        wg_storage_bytes_16x16: 0,
    },
    KernelWorkload {
        id: "convolve_sep_r12_rgba_f32",
        label: "Separable Gaussian r=12 (25-tap, H+V)",
        // 2 passes * 4 channels * (12 add + 12 fma + 1 mul) = 296 FLOP/px (symmetric CPU);
        // GPU executes 25 taps/pass = 400 FLOP/px — modeled at shared 296 FLOP/px nominal.
        flops_per_px: 296.0,
        resident_bytes_per_px: 64.0,
        io_bytes_per_px: 32.0,
        wg_storage_bytes_16x16: 14_500,
    },
    KernelWorkload {
        id: "resample_lanczos3_rgba_f32",
        label: "Separable Lanczos3 6-tap (H+V)",
        flops_per_px: 96.0,
        resident_bytes_per_px: 64.0,
        io_bytes_per_px: 32.0,
        wg_storage_bytes_16x16: 8_192,
    },
    KernelWorkload {
        id: "smartraw_mhc_hl_tonemap",
        label: "SmartRAW graph (MHC + HL + 3x3 + ToneMap)",
        flops_per_px: 260.0,
        resident_bytes_per_px: 84.0,
        io_bytes_per_px: 20.0,
        wg_storage_bytes_16x16: 6_400,
    },
];

/// Derived peak ceilings and roofline ridge points for a [`SimulationSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RooflineCeilings {
    pub p_core_fp32_gflops: f64,
    pub e_core_fp32_gflops: f64,
    pub cpu_p_only_fp32_gflops: f64,
    pub cpu_all_fp32_gflops: f64,
    pub cpu_sustained_bw_gb_s: f64,
    pub cpu_p_only_ridge_flop_per_byte: f64,
    pub gpu_fp32_gflops: f64,
    pub gpu_sustained_bw_gb_s: f64,
    pub gpu_ridge_flop_per_byte: f64,
    /// Ratio `p_core_fp32_gflops / e_core_fp32_gflops`, or `None` when `efficiency_cores == 0`.
    pub p_to_e_compute_ratio: Option<f64>,
}

/// Per-workload analytical roofline and `Unified` zero-copy vs `Staged` crossover.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KernelRoofline {
    pub id: &'static str,
    pub label: &'static str,
    pub flops_per_px: f64,
    pub resident_bytes_per_px: f64,
    pub io_bytes_per_px: f64,
    pub arithmetic_intensity_flop_per_byte: f64,
    pub cpu_1p_ms: f64,
    pub cpu_p_only_ms: f64,
    pub cpu_p_only_bound: RooflineBound,
    pub gpu_zero_copy_ms: f64,
    pub gpu_staged_ms: f64,
    pub gpu_bound: RooflineBound,
    pub zero_copy_speedup_vs_staged: f64,
    pub gpu_zero_copy_speedup_vs_cpu_p: f64,
    /// Minimum pixel count where `gpu_zero_copy` beats `cpu_p_only` (`None` if never).
    pub crossover_zero_copy_vs_cpu_p_px: Option<u64>,
    /// Minimum pixel count where `gpu_staged` beats `cpu_p_only` (`None` if never).
    pub crossover_staged_vs_cpu_p_px: Option<u64>,
    /// Minimum pixel count where `gpu_zero_copy` beats single-P-core CPU (`None` if never).
    pub crossover_zero_copy_vs_cpu_1p_px: Option<u64>,
    pub wg_storage_bytes_16x16: u32,
    pub gpu_occupancy_16x16_pct: f64,
}

/// Hybrid P-core / E-core thread-scaling point for the reference `convolve_sep_r12` workload.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ThreadScalingPoint {
    pub threads: usize,
    pub p_threads: usize,
    pub e_threads: usize,
    pub peak_fp32_gflops: f64,
    pub effective_bw_gb_s: f64,
    /// Dynamic work-stealing latency estimate (ms) across `p_threads + e_threads`.
    pub dynamic_ms: f64,
    /// Static equal-strip synchronous-barrier latency estimate (ms), capturing E-core
    /// tail-latency stragglers when `e_threads > 0`.
    pub static_barrier_ms: f64,
    pub dynamic_speedup_vs_1p: f64,
    pub static_barrier_speedup_vs_1p: f64,
    pub matches_preferred_profile: bool,
}

/// Tile-size and 128 B cacheline alignment sweep point (RGBA `f32`, `r = 12` halo).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TileSweepPoint {
    pub tile_edge: u32,
    pub row_bytes: u64,
    pub cachelines_per_row: u64,
    pub cacheline_aligned: bool,
    pub tile_bytes: u64,
    pub tile_with_halo_bytes: u64,
    pub halo_overhead_pct: f64,
    pub fits_l1d: bool,
    pub fits_l1d_with_halo: bool,
    pub fits_l2: bool,
    pub matches_profile_tile_edge: bool,
}

/// 2D GPU workgroup sweep point modeling 32-wide Metal SIMD-group occupancy and
/// `convolve_h` / `convolve_v` shared-memory footprints (`radius = 20`, `41` taps).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct WorkgroupSweepPoint {
    pub workgroup_2d: [u32; 2],
    pub invocations: u32,
    pub simdgroups_per_workgroup: u32,
    pub simdgroup_aligned: bool,
    /// `convolve_h` shared-memory bytes for `(wx + 2 * 20) * wy * 16 + 41 * 4`
    /// (also achieved by `convolve_v` when dispatched with [`Self::convolve_v_transposed_workgroup_2d`]).
    pub convolve_r20_shared_bytes: u32,
    /// Untransposed `convolve_v` shared-memory bytes for `wx * (wy + 2 * 20) * 16 + 41 * 4`.
    pub convolve_v_r20_shared_bytes: u32,
    /// Transposed `[wy, wx]` workgroup pairing for `convolve_v` (e.g. `8×32` for `32×8`).
    pub convolve_v_transposed_workgroup_2d: [u32; 2],
    pub fits_profile_storage_budget: bool,
    pub fits_hardware_storage_limit: bool,
    pub fits_profile_storage_budget_convolve_v: bool,
    pub max_workgroups_per_core_convolve: u32,
    pub occupancy_convolve_pct: f64,
    pub max_workgroups_per_core_convolve_v: u32,
    pub occupancy_convolve_v_pct: f64,
    pub max_workgroups_per_core_pointwise: u32,
    pub occupancy_pointwise_pct: f64,
    pub matches_profile_workgroup: bool,
}

/// Frame-size crossover curve point for `convolve_sep_r12_rgba_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CrossoverPoint {
    pub pixels: u64,
    pub cpu_1p_ms: f64,
    pub cpu_p_only_ms: f64,
    pub gpu_zero_copy_ms: f64,
    pub gpu_staged_ms: f64,
    pub profile_prefers_gpu: bool,
    pub winner_vs_cpu_p: &'static str,
}

/// Complete deterministic output of [`run_simulation`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SimulationReport {
    pub schema: &'static str,
    /// Always `true`: marks this report as an analytical simulation, not hardware telemetry.
    pub is_simulated: bool,
    pub frame_width: u32,
    pub frame_height: u32,
    pub frame_pixels: u64,
    pub spec: SimulationSpec,
    pub tuning_profile: TuningProfile,
    pub ceilings: RooflineCeilings,
    pub kernels: Vec<KernelRoofline>,
    pub thread_scaling: Vec<ThreadScalingPoint>,
    pub tile_sweep: Vec<TileSweepPoint>,
    pub workgroup_sweep: Vec<WorkgroupSweepPoint>,
    pub crossover_curve: Vec<CrossoverPoint>,
    pub assumptions: Vec<&'static str>,
}

/// Run the offline analytical simulation for `opts`.
pub fn run_simulation(opts: SimulateOptions) -> Result<SimulationReport> {
    if opts.width == 0 || opts.height == 0 || opts.width > MAX_SIM_DIM || opts.height > MAX_SIM_DIM
    {
        bail!(
            "simulate dimensions must be in 1..={MAX_SIM_DIM}, got {}x{}",
            opts.width,
            opts.height
        );
    }
    let spec = opts.target.spec();
    let profile = opts.target.tuning_profile();
    profile.validate()?;
    let frame_pixels = u64::from(opts.width) * u64::from(opts.height);

    let p_gflops = spec.p_core_fp32_gflops();
    let e_gflops = spec.e_core_fp32_gflops();
    let cpu_p_gflops = spec.cpu_p_only_fp32_gflops();
    let cpu_all_gflops = spec.cpu_all_fp32_gflops();
    let cpu_bw = spec.cpu_sustained_bw_gb_s();
    let gpu_gflops = spec.gpu_fp32_gflops();
    let gpu_bw = spec.gpu_sustained_bw_gb_s();
    let ceilings = RooflineCeilings {
        p_core_fp32_gflops: p_gflops,
        e_core_fp32_gflops: e_gflops,
        cpu_p_only_fp32_gflops: cpu_p_gflops,
        cpu_all_fp32_gflops: cpu_all_gflops,
        cpu_sustained_bw_gb_s: cpu_bw,
        cpu_p_only_ridge_flop_per_byte: cpu_p_gflops / cpu_bw,
        gpu_fp32_gflops: gpu_gflops,
        gpu_sustained_bw_gb_s: gpu_bw,
        gpu_ridge_flop_per_byte: gpu_gflops / gpu_bw,
        p_to_e_compute_ratio: if spec.capabilities.topology.efficiency_cores > 0 && e_gflops > 0.0 {
            Some(p_gflops / e_gflops)
        } else {
            None
        },
    };

    let kernels = WORKLOADS
        .iter()
        .map(|w| eval_kernel(&spec, w, frame_pixels))
        .collect();

    let ref_wl = &WORKLOADS[4]; // convolve_sep_r12_rgba_f32
    let thread_scaling = build_thread_scaling(&spec, &profile, ref_wl, frame_pixels);
    let tile_sweep = build_tile_sweep(&spec, &profile);
    let workgroup_sweep = build_workgroup_sweep(&spec, &profile);
    let crossover_curve = build_crossover_curve(&spec, &profile, ref_wl);

    let assumptions = vec![
        "Analytical roofline model (is_simulated=true); not measured on physical Apple Silicon hardware.",
        "SimulationTarget presets are explicit offline inputs and never consulted by TargetCapabilities::detect().",
        "Bandwidths use decimal GB/s (10^9 B/s); GFLOP/s = 10^9 FP32 ops/s (FMA = 2 FLOPs).",
        "Staged unified-memory roundtrip adds 2x io_bytes_per_px (read+write blit per upload/readback staging copy) plus gpu_staged_extra_overhead_us; zero-copy avoids the staging blit.",
        "Static-barrier thread scaling models equal-sized strips synchronized on the slowest active core (E-core when threads > P-cores); dynamic scaling models ideal work stealing plus 1.5 us/worker fork-join overhead.",
        "Occupancy reflects thread-count and threadgroup-SRAM limits only (register-file pressure is excluded).",
    ];

    Ok(SimulationReport {
        schema: "libimg.simulate.v1",
        is_simulated: true,
        frame_width: opts.width,
        frame_height: opts.height,
        frame_pixels,
        spec,
        tuning_profile: profile,
        ceilings,
        kernels,
        thread_scaling,
        tile_sweep,
        workgroup_sweep,
        crossover_curve,
        assumptions,
    })
}

/// Time in nanoseconds per pixel under a simple roofline (`GFLOP/s` and `GB/s` cancel `10^9`).
fn roofline_ns_per_px(
    flops_per_px: f64,
    bytes_per_px: f64,
    gflops: f64,
    bw_gb_s: f64,
) -> (f64, RooflineBound) {
    let t_comp = flops_per_px / gflops;
    let t_mem = bytes_per_px / bw_gb_s;
    if t_comp > t_mem {
        (t_comp, RooflineBound::Compute)
    } else {
        (t_mem, RooflineBound::Memory)
    }
}

fn solve_crossover_px(cpu_ns_per_px: f64, gpu_ns_per_px: f64, gpu_overhead_us: f64) -> Option<u64> {
    let delta = cpu_ns_per_px - gpu_ns_per_px;
    if delta <= 0.0 {
        return None;
    }
    let px = ((gpu_overhead_us * 1_000.0) / delta).ceil();
    if px.is_finite() && px >= 1.0 && px <= (u64::MAX as f64) {
        Some(px as u64)
    } else {
        None
    }
}

fn occupancy_for(spec: &SimulationSpec, invocations: u32, shared_bytes: u32) -> (u32, f64) {
    let hw_limit = spec
        .capabilities
        .gpu
        .map_or(16_384, |g| g.max_workgroup_storage_bytes);
    if invocations == 0 || shared_bytes > hw_limit {
        return (0, 0.0);
    }
    let by_threads = spec.gpu_max_threads_per_core / invocations;
    let by_mem = spec
        .gpu_threadgroup_mem_per_core_bytes
        .checked_div(shared_bytes)
        .unwrap_or(by_threads);
    let wgs = by_threads.min(by_mem);
    let pct = (f64::from(wgs * invocations) / f64::from(spec.gpu_max_threads_per_core)) * 100.0;
    (wgs, pct)
}

fn eval_kernel(spec: &SimulationSpec, w: &KernelWorkload, pixels: u64) -> KernelRoofline {
    let px = pixels as f64;
    let (cpu_1p_ns, _) = roofline_ns_per_px(
        w.flops_per_px,
        w.resident_bytes_per_px,
        spec.p_core_fp32_gflops(),
        spec.cpu_single_core_bw_gb_s,
    );
    let (cpu_p_ns, cpu_p_bound) = roofline_ns_per_px(
        w.flops_per_px,
        w.resident_bytes_per_px,
        spec.cpu_p_only_fp32_gflops(),
        spec.cpu_sustained_bw_gb_s(),
    );
    let gpu_bw = spec.gpu_sustained_bw_gb_s();
    let (gpu_zc_ns, gpu_bound) = roofline_ns_per_px(
        w.flops_per_px,
        w.resident_bytes_per_px,
        spec.gpu_fp32_gflops(),
        gpu_bw,
    );
    // Staged upload/readback adds a full read+write staging copy for input + output buffers.
    let gpu_staged_ns = gpu_zc_ns + (2.0 * w.io_bytes_per_px) / gpu_bw;
    let zc_ov_us = spec.gpu_launch_overhead_us;
    let st_ov_us = zc_ov_us + spec.gpu_staged_extra_overhead_us;

    let cpu_1p_ms = (px * cpu_1p_ns) * 1e-6;
    let cpu_p_only_ms = (px * cpu_p_ns) * 1e-6;
    let gpu_zero_copy_ms = zc_ov_us * 1e-3 + (px * gpu_zc_ns) * 1e-6;
    let gpu_staged_ms = st_ov_us * 1e-3 + (px * gpu_staged_ns) * 1e-6;
    let (_, occ_pct) = occupancy_for(spec, 256, w.wg_storage_bytes_16x16);

    KernelRoofline {
        id: w.id,
        label: w.label,
        flops_per_px: w.flops_per_px,
        resident_bytes_per_px: w.resident_bytes_per_px,
        io_bytes_per_px: w.io_bytes_per_px,
        arithmetic_intensity_flop_per_byte: w.flops_per_px / w.resident_bytes_per_px,
        cpu_1p_ms,
        cpu_p_only_ms,
        cpu_p_only_bound: cpu_p_bound,
        gpu_zero_copy_ms,
        gpu_staged_ms,
        gpu_bound,
        zero_copy_speedup_vs_staged: gpu_staged_ms / gpu_zero_copy_ms,
        gpu_zero_copy_speedup_vs_cpu_p: cpu_p_only_ms / gpu_zero_copy_ms,
        crossover_zero_copy_vs_cpu_p_px: solve_crossover_px(cpu_p_ns, gpu_zc_ns, zc_ov_us),
        crossover_staged_vs_cpu_p_px: solve_crossover_px(cpu_p_ns, gpu_staged_ns, st_ov_us),
        crossover_zero_copy_vs_cpu_1p_px: solve_crossover_px(cpu_1p_ns, gpu_zc_ns, zc_ov_us),
        wg_storage_bytes_16x16: w.wg_storage_bytes_16x16,
        gpu_occupancy_16x16_pct: occ_pct,
    }
}

fn build_thread_scaling(
    spec: &SimulationSpec,
    profile: &TuningProfile,
    w: &KernelWorkload,
    pixels: u64,
) -> Vec<ThreadScalingPoint> {
    let topo = &spec.capabilities.topology;
    let p_max = topo.performance_cores;
    let total = topo.logical_cores;
    let p_gf = spec.p_core_fp32_gflops();
    let e_gf = spec.e_core_fp32_gflops();
    let e_bw = if topo.efficiency_cores > 0 {
        spec.cpu_single_core_bw_gb_s * 0.4
    } else {
        0.0
    };
    let cap_bw = spec.cpu_sustained_bw_gb_s();
    let px = pixels as f64;
    let (ns_1p, _) = roofline_ns_per_px(
        w.flops_per_px,
        w.resident_bytes_per_px,
        p_gf,
        spec.cpu_single_core_bw_gb_s,
    );
    let base_ms = px * ns_1p * 1e-6;

    let mut counts = vec![
        1usize,
        2,
        4,
        p_max,
        p_max + topo.efficiency_cores / 2,
        total,
    ];
    counts.retain(|&t| t >= 1 && t <= total);
    counts.sort_unstable();
    counts.dedup();

    counts
        .into_iter()
        .map(|threads| {
            let p_threads = threads.min(p_max);
            let e_threads = threads - p_threads;
            let peak_gf = (p_threads as f64) * p_gf + (e_threads as f64) * e_gf;
            let eff_bw = ((p_threads as f64) * spec.cpu_single_core_bw_gb_s
                + (e_threads as f64) * e_bw)
                .min(cap_bw);
            let fork_ms = if threads == 1 {
                0.0
            } else {
                (threads as f64) * 1.5e-3
            };
            let (dyn_ns, _) =
                roofline_ns_per_px(w.flops_per_px, w.resident_bytes_per_px, peak_gf, eff_bw);
            let dynamic_ms = fork_ms + px * dyn_ns * 1e-6;

            // Static equal-strip barrier: every active thread gets `1 / threads` of the frame,
            // so the slowest active core dictates both compute and per-strip bandwidth completion.
            let (slowest_gf, static_bw) = if e_threads > 0 {
                (e_gf, eff_bw.min((threads as f64) * e_bw))
            } else {
                (p_gf, eff_bw)
            };
            let static_gf = (threads as f64) * slowest_gf;
            let (stat_ns, _) = roofline_ns_per_px(
                w.flops_per_px,
                w.resident_bytes_per_px,
                static_gf,
                static_bw,
            );
            let static_barrier_ms = fork_ms + px * stat_ns * 1e-6;

            ThreadScalingPoint {
                threads,
                p_threads,
                e_threads,
                peak_fp32_gflops: peak_gf,
                effective_bw_gb_s: eff_bw,
                dynamic_ms,
                static_barrier_ms,
                dynamic_speedup_vs_1p: base_ms / dynamic_ms,
                static_barrier_speedup_vs_1p: base_ms / static_barrier_ms,
                matches_preferred_profile: threads == profile.preferred_cpu_threads,
            }
        })
        .collect()
}

fn build_tile_sweep(spec: &SimulationSpec, profile: &TuningProfile) -> Vec<TileSweepPoint> {
    let topo = &spec.capabilities.topology;
    let cl = (topo.cacheline_bytes as u64).max(1);
    let l1d = topo.l1d_cache_bytes.unwrap_or(0);
    let l2 = topo.l2_cache_bytes.unwrap_or(0);
    let halo = u64::from(REF_CONVOLVE_RADIUS) * 2;
    TILE_SWEEP_EDGES
        .iter()
        .map(|&edge| {
            let e = u64::from(edge);
            let row_bytes = e * RGBA_F32_BYTES;
            let tile_bytes = e * row_bytes;
            let eh = e + halo;
            let tile_with_halo_bytes = eh * eh * RGBA_F32_BYTES;
            let halo_overhead_pct =
                ((tile_with_halo_bytes - tile_bytes) as f64 / tile_bytes as f64) * 100.0;
            TileSweepPoint {
                tile_edge: edge,
                row_bytes,
                cachelines_per_row: row_bytes.div_ceil(cl),
                cacheline_aligned: row_bytes.is_multiple_of(cl),
                tile_bytes,
                tile_with_halo_bytes,
                halo_overhead_pct,
                fits_l1d: l1d > 0 && tile_bytes <= l1d,
                fits_l1d_with_halo: l1d > 0 && tile_with_halo_bytes <= l1d,
                fits_l2: l2 > 0 && tile_with_halo_bytes <= l2,
                matches_profile_tile_edge: edge == profile.tile_edge,
            }
        })
        .collect()
}

fn build_workgroup_sweep(
    spec: &SimulationSpec,
    profile: &TuningProfile,
) -> Vec<WorkgroupSweepPoint> {
    let hw_limit = spec
        .capabilities
        .gpu
        .map_or(16_384, |g| g.max_workgroup_storage_bytes);
    let sg = spec.gpu_simdgroup_width.max(1);
    let taps = MAX_SHARED_CONVOLVE_RADIUS * 2 + 1;
    WORKGROUP_SWEEP
        .iter()
        .map(|&[wx, wy]| {
            let invocations = wx * wy;
            let shared = (wx + 2 * MAX_SHARED_CONVOLVE_RADIUS) * wy * 16 + taps * 4;
            let shared_v = wx * (wy + 2 * MAX_SHARED_CONVOLVE_RADIUS) * 16 + taps * 4;
            let (wg_conv, occ_conv) = occupancy_for(spec, invocations, shared);
            let (wg_conv_v, occ_conv_v) = occupancy_for(spec, invocations, shared_v);
            let (wg_pw, occ_pw) = occupancy_for(spec, invocations, 0);
            WorkgroupSweepPoint {
                workgroup_2d: [wx, wy],
                invocations,
                simdgroups_per_workgroup: invocations.div_ceil(sg),
                simdgroup_aligned: invocations.is_multiple_of(sg),
                convolve_r20_shared_bytes: shared,
                convolve_v_r20_shared_bytes: shared_v,
                convolve_v_transposed_workgroup_2d: [wy, wx],
                fits_profile_storage_budget: shared <= profile.gpu_workgroup_storage_budget_bytes,
                fits_hardware_storage_limit: shared <= hw_limit,
                fits_profile_storage_budget_convolve_v: shared_v
                    <= profile.gpu_workgroup_storage_budget_bytes,
                max_workgroups_per_core_convolve: wg_conv,
                occupancy_convolve_pct: occ_conv,
                max_workgroups_per_core_convolve_v: wg_conv_v,
                occupancy_convolve_v_pct: occ_conv_v,
                max_workgroups_per_core_pointwise: wg_pw,
                occupancy_pointwise_pct: occ_pw,
                matches_profile_workgroup: [wx, wy] == profile.gpu_workgroup_2d,
            }
        })
        .collect()
}

fn build_crossover_curve(
    spec: &SimulationSpec,
    profile: &TuningProfile,
    w: &KernelWorkload,
) -> Vec<CrossoverPoint> {
    CROSSOVER_SWEEP_PIXELS
        .iter()
        .map(|&pixels| {
            let k = eval_kernel(spec, w, pixels);
            let winner = if k.gpu_zero_copy_ms < k.cpu_p_only_ms {
                "gpu_zero_copy"
            } else {
                "cpu_p_only"
            };
            CrossoverPoint {
                pixels,
                cpu_1p_ms: k.cpu_1p_ms,
                cpu_p_only_ms: k.cpu_p_only_ms,
                gpu_zero_copy_ms: k.gpu_zero_copy_ms,
                gpu_staged_ms: k.gpu_staged_ms,
                profile_prefers_gpu: profile.should_prefer_gpu(pixels),
                winner_vs_cpu_p: winner,
            }
        })
        .collect()
}

fn fmt_opt_px(px: Option<u64>) -> String {
    match px {
        Some(v) => format!("{v}"),
        None => "never".to_string(),
    }
}

/// Render a compact catalog of all built-in [`SimulationTarget`] presets and their
/// derived [`TuningProfile`] settings.
pub fn render_target_catalog(format: SimulateFormat) -> Result<String> {
    if format == SimulateFormat::Json {
        let rows: Vec<_> = SimulationTarget::ALL
            .iter()
            .map(|&t| {
                let s = t.spec();
                serde_json::json!({
                    "id": s.id,
                    "label": s.label,
                    "gpu_family": s.gpu_family,
                    "is_placeholder": s.is_placeholder,
                    "microarch_estimated": s.microarch_estimated,
                    "memory_bandwidth_gb_s": s.memory_bandwidth_gb_s,
                    "performance_cores": s.capabilities.topology.performance_cores,
                    "efficiency_cores": s.capabilities.topology.efficiency_cores,
                    "gpu_cores": s.capabilities.gpu.and_then(|g| g.core_count),
                    "i8mm": s.capabilities.isa.i8mm,
                    "sme": s.capabilities.isa.sme,
                    "tuning_profile": t.tuning_profile(),
                })
            })
            .collect();
        return Ok(serde_json::to_string_pretty(&rows)?);
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "| ID | Label | P+E | GPU | BW (GB/s) | ISA | WG | Xover (px) | Status |"
    );
    let _ = writeln!(out, "|---|---|---|---|---:|---|---|---:|---|");
    for target in SimulationTarget::ALL {
        let s = target.spec();
        let t = &s.capabilities.topology;
        let p = target.tuning_profile();
        let isa = if s.capabilities.isa.sme {
            "neon+fp16+dot+i8mm+sme"
        } else if s.capabilities.isa.i8mm {
            "neon+fp16+dot+i8mm"
        } else {
            "neon+fp16+dot"
        };
        let status = if s.is_placeholder {
            "placeholder (speculative)"
        } else if s.microarch_estimated {
            "shipped (est. microarch)"
        } else {
            "shipped"
        };
        let _ = writeln!(
            out,
            "| {} | {} | {}P+{}E | {} ({}c) | {} | {} | {}x{} | {} | {} |",
            s.id,
            s.label,
            t.performance_cores,
            t.efficiency_cores,
            s.gpu_family,
            s.capabilities.gpu.and_then(|g| g.core_count).unwrap_or(0),
            s.memory_bandwidth_gb_s,
            isa,
            p.gpu_workgroup_2d[0],
            p.gpu_workgroup_2d[1],
            p.gpu_crossover_pixels,
            status,
        );
    }
    Ok(out.trim_end().to_string())
}

/// Render a [`SimulationReport`] as JSON, Markdown, or a concise human-readable summary.
pub fn render_simulation(report: &SimulationReport, format: SimulateFormat) -> Result<String> {
    if format == SimulateFormat::Json {
        return Ok(serde_json::to_string_pretty(report)?);
    }
    let s = &report.spec;
    let c = &report.ceilings;
    let p = &report.tuning_profile;
    let t = &s.capabilities.topology;
    let mut out = String::new();
    let tag = if s.is_placeholder {
        " [PLACEHOLDER — SPECULATIVE]"
    } else if s.microarch_estimated {
        " [SHIPPED — ESTIMATED MICROARCH]"
    } else {
        ""
    };
    let heading = if format == SimulateFormat::Markdown {
        "## "
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "{heading}libimg Simulation Report (ANALYTICAL / SIMULATED): {} ({}){tag}",
        s.label, s.id
    );
    let _ = writeln!(
        out,
        "Frame: {}x{} ({} px) | Topology: {}P+{}E, {} B cacheline, L1D {} KiB, L2 {} MiB | GPU: {} ({} cores, {}-wide SIMDgroup)",
        report.frame_width,
        report.frame_height,
        report.frame_pixels,
        t.performance_cores,
        t.efficiency_cores,
        t.cacheline_bytes,
        t.l1d_cache_bytes.unwrap_or(0) / 1024,
        t.l2_cache_bytes.unwrap_or(0) / (1024 * 1024),
        s.gpu_family,
        s.capabilities.gpu.and_then(|g| g.core_count).unwrap_or(0),
        s.gpu_simdgroup_width,
    );
    let _ = writeln!(
        out,
        "Ceilings: peak BW {} GB/s | CPU P-only {:.1} GFLOP/s @ {:.1} GB/s (ridge {:.2} FLOP/B) | GPU {:.1} GFLOP/s @ {:.1} GB/s (ridge {:.2} FLOP/B) | P/E ratio {}",
        s.memory_bandwidth_gb_s,
        c.cpu_p_only_fp32_gflops,
        c.cpu_sustained_bw_gb_s,
        c.cpu_p_only_ridge_flop_per_byte,
        c.gpu_fp32_gflops,
        c.gpu_sustained_bw_gb_s,
        c.gpu_ridge_flop_per_byte,
        c.p_to_e_compute_ratio
            .map_or_else(|| "n/a".to_owned(), |r| format!("{r:.2}x")),
    );
    let _ = writeln!(
        out,
        "Derived TuningProfile: tile={} strip={} l1_block={} px threads={} wg={}x{} wg_mem={} B crossover={} px zero_copy={}",
        p.tile_edge,
        p.strip_height,
        p.l1_block_elems,
        p.preferred_cpu_threads,
        p.gpu_workgroup_2d[0],
        p.gpu_workgroup_2d[1],
        p.gpu_workgroup_storage_budget_bytes,
        p.gpu_crossover_pixels,
        p.zero_copy_preferred,
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Kernel | AI (F/B) | CPU 1P (ms) | CPU P-only (ms) | GPU ZC (ms) | GPU Staged (ms) | ZC/Staged | ZC vs CPU-P | Xover ZC (px) | Xover Staged (px) | Occ 16x16 |"
    );
    let _ = writeln!(
        out,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for k in &report.kernels {
        let _ = writeln!(
            out,
            "| {} | {:.2} | {:.3} | {:.3} ({:?}) | {:.3} ({:?}) | {:.3} | {:.2}x | {:.2}x | {} | {} | {:.1}% |",
            k.id,
            k.arithmetic_intensity_flop_per_byte,
            k.cpu_1p_ms,
            k.cpu_p_only_ms,
            k.cpu_p_only_bound,
            k.gpu_zero_copy_ms,
            k.gpu_bound,
            k.gpu_staged_ms,
            k.zero_copy_speedup_vs_staged,
            k.gpu_zero_copy_speedup_vs_cpu_p,
            fmt_opt_px(k.crossover_zero_copy_vs_cpu_p_px),
            fmt_opt_px(k.crossover_staged_vs_cpu_p_px),
            k.gpu_occupancy_16x16_pct,
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "Thread scaling (convolve_sep_r12_rgba_f32, {}x{}):",
        report.frame_width, report.frame_height
    );
    let _ = writeln!(
        out,
        "| Threads | Mix | Peak GFLOP/s | Eff BW (GB/s) | Dynamic (ms / x) | Static Barrier (ms / x) | Profile |"
    );
    let _ = writeln!(out, "|---:|---|---:|---:|---:|---:|---|");
    for ts in &report.thread_scaling {
        let _ = writeln!(
            out,
            "| {} | {}P+{}E | {:.1} | {:.0} | {:.3} ({:.2}x) | {:.3} ({:.2}x) | {} |",
            ts.threads,
            ts.p_threads,
            ts.e_threads,
            ts.peak_fp32_gflops,
            ts.effective_bw_gb_s,
            ts.dynamic_ms,
            ts.dynamic_speedup_vs_1p,
            ts.static_barrier_ms,
            ts.static_barrier_speedup_vs_1p,
            if ts.matches_preferred_profile {
                "preferred"
            } else {
                ""
            },
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "Tile sweep (RGBA f32, r={REF_CONVOLVE_RADIUS} halo):");
    let _ = writeln!(
        out,
        "| Edge | Row B (CL) | Tile KiB | +Halo KiB | Halo % | L1D | L2 | Profile |"
    );
    let _ = writeln!(out, "|---:|---:|---:|---:|---:|---|---|---|");
    for tp in &report.tile_sweep {
        let _ = writeln!(
            out,
            "| {} | {} ({}) | {:.1} | {:.1} | {:.1}% | {} | {} | {} |",
            tp.tile_edge,
            tp.row_bytes,
            tp.cachelines_per_row,
            tp.tile_bytes as f64 / 1024.0,
            tp.tile_with_halo_bytes as f64 / 1024.0,
            tp.halo_overhead_pct,
            if tp.fits_l1d_with_halo {
                "yes+halo"
            } else if tp.fits_l1d {
                "tile-only"
            } else {
                "no"
            },
            if tp.fits_l2 { "yes" } else { "no" },
            if tp.matches_profile_tile_edge {
                "selected"
            } else {
                ""
            },
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "Workgroup sweep ({}-wide SIMDgroup, convolve_h / convolve_v r={MAX_SHARED_CONVOLVE_RADIUS}; transpose [wx,wy]->[wy,wx] for symmetric convolve_v):",
        s.gpu_simdgroup_width
    );
    let _ = writeln!(
        out,
        "| WG | Threads | SIMDgroups | ConvH B | ConvV B | Fits H | ConvH WG/core (Occ) | ConvV WG/core (Occ) | PW Occ | Profile |"
    );
    let _ = writeln!(out, "|---|---:|---:|---:|---:|---|---:|---:|---:|---|");
    for wp in &report.workgroup_sweep {
        let _ = writeln!(
            out,
            "| {}x{} | {} | {} | {} | {} | {} | {} ({:.1}%) | {} ({:.1}%) | {:.1}% | {} |",
            wp.workgroup_2d[0],
            wp.workgroup_2d[1],
            wp.invocations,
            wp.simdgroups_per_workgroup,
            wp.convolve_r20_shared_bytes,
            wp.convolve_v_r20_shared_bytes,
            if wp.fits_profile_storage_budget {
                "yes"
            } else if wp.fits_hardware_storage_limit {
                "hw-only"
            } else {
                "no"
            },
            wp.max_workgroups_per_core_convolve,
            wp.occupancy_convolve_pct,
            wp.max_workgroups_per_core_convolve_v,
            wp.occupancy_convolve_v_pct,
            wp.occupancy_pointwise_pct,
            if wp.matches_profile_workgroup {
                "selected"
            } else {
                ""
            },
        );
    }
    let _ = writeln!(out);
    let _ = write!(
        out,
        "Note: analytical simulation only (not measured on physical Apple Silicon hardware)."
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_all_targets_and_formats_are_deterministic_and_consistent() {
        for target in SimulationTarget::ALL {
            let rep = run_simulation(SimulateOptions {
                target,
                ..SimulateOptions::default()
            })
            .unwrap();
            assert!(rep.is_simulated);
            assert_eq!(rep.kernels.len(), WORKLOADS.len());
            for k in &rep.kernels {
                assert!(k.gpu_zero_copy_ms < k.gpu_staged_ms, "{}", k.id);
                assert!(k.zero_copy_speedup_vs_staged > 1.0, "{}", k.id);
                assert!(k.gpu_occupancy_16x16_pct > 0.0 && k.gpu_occupancy_16x16_pct <= 100.0);
                assert!(k.cpu_p_only_ms < k.cpu_1p_ms, "{}", k.id);
            }
            // Every workgroup in the sweep aligns to 32-wide Metal SIMD-groups.
            assert!(rep.workgroup_sweep.iter().all(|w| w.simdgroup_aligned));
            // 16x16 convolve_h r=20 matches the exact 14,500 B WGSL shader footprint.
            let wg16 = rep
                .workgroup_sweep
                .iter()
                .find(|w| w.workgroup_2d == [16, 16])
                .unwrap();
            assert_eq!(wg16.convolve_r20_shared_bytes, 14_500);
            assert_eq!(wg16.convolve_v_r20_shared_bytes, 14_500);
            assert!(wg16.fits_profile_storage_budget);
            // Transposed 8x32 convolve_v mirrors 32x8 convolve_h (9,380 B).
            let wg32x8 = rep
                .workgroup_sweep
                .iter()
                .find(|w| w.workgroup_2d == [32, 8])
                .unwrap();
            let wg8x32 = rep
                .workgroup_sweep
                .iter()
                .find(|w| w.workgroup_2d == [8, 32])
                .unwrap();
            assert_eq!(wg32x8.convolve_r20_shared_bytes, 9_380);
            assert_eq!(wg32x8.convolve_v_transposed_workgroup_2d, [8, 32]);
            assert_eq!(
                wg8x32.convolve_v_r20_shared_bytes,
                wg32x8.convolve_r20_shared_bytes
            );
            assert_eq!(
                wg8x32.occupancy_convolve_v_pct,
                wg32x8.occupancy_convolve_pct
            );
            assert!(wg32x8.convolve_v_r20_shared_bytes > wg32x8.convolve_r20_shared_bytes);
            // Every tile edge >= 32 (512 B row) aligns to the 128 B cacheline.
            assert!(rep.tile_sweep.iter().all(|t| t.cacheline_aligned));
            // Static barrier exhibits E-core straggler slowdown vs P-only on hybrid chips.
            let p_only = rep
                .thread_scaling
                .iter()
                .find(|t| t.matches_preferred_profile)
                .unwrap();
            let all = rep.thread_scaling.last().unwrap();
            if rep.spec.capabilities.topology.efficiency_cores > 0 {
                assert!(rep.ceilings.p_to_e_compute_ratio.is_some_and(|r| r > 1.0));
                assert!(all.e_threads > 0);
                assert!(all.static_barrier_ms > p_only.static_barrier_ms);
            } else {
                assert_eq!(rep.ceilings.p_to_e_compute_ratio, None);
                assert_eq!(rep.ceilings.e_core_fp32_gflops, 0.0);
                assert_eq!(all.e_threads, 0);
                assert_eq!(all.threads, p_only.threads);
            }

            let json = render_simulation(&rep, SimulateFormat::Json).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed["is_simulated"], true);
            assert_eq!(parsed["spec"]["id"], target.id());
            let text = render_simulation(&rep, SimulateFormat::Text).unwrap();
            assert!(text.contains("ANALYTICAL / SIMULATED"));
        }

        // Invalid dimensions & format fail loudly.
        assert!(
            run_simulation(SimulateOptions {
                width: 0,
                ..SimulateOptions::default()
            })
            .is_err()
        );
        assert!(
            run_simulation(SimulateOptions {
                height: MAX_SIM_DIM + 1,
                ..SimulateOptions::default()
            })
            .is_err()
        );
        assert!(SimulateFormat::parse("yaml").is_err());

        let cat_json = render_target_catalog(SimulateFormat::Json).unwrap();
        let cat: serde_json::Value = serde_json::from_str(&cat_json).unwrap();
        assert_eq!(cat.as_array().unwrap().len(), SimulationTarget::ALL.len());
        let cat_md = render_target_catalog(SimulateFormat::Markdown).unwrap();
        assert!(cat_md.contains("m2-max-38c") && cat_md.contains("m5-ultra"));
        assert!(cat_md.contains("placeholder (speculative)"));
    }
}
