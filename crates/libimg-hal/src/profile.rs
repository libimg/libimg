//! Modular, dynamically probed [`TargetCapabilities`] and capability-derived [`TuningProfile`].
//!
//! All tuning decisions are derived purely from runtime-probed hardware capabilities
//! (ISA feature flags, cacheline and L1D/L2 sizes, performance vs. efficiency core
//! topology, system memory, and optional GPU adapter metadata) rather than hardcoded
//! processor-model lookup tables. Probing is `#![forbid(unsafe_code)]`, cached once per
//! process via [`std::sync::OnceLock`], and falls back gracefully inside sandboxes,
//! containers, and `wasm32`.

use std::sync::OnceLock;

use libimg_core::{ImgError, ImgResult};
use serde::{Deserialize, Serialize};

use crate::cpu::{CpuCapabilities, SimdLevel};

/// Default L1D-resident RGBA `f32` chunk size (`1024` pixels = `16 KiB`).
pub const DEFAULT_L1_BLOCK_ELEMS: usize = 1024;

/// Maximum accepted [`TuningProfile::tile_edge`] and [`TuningProfile::strip_height`].
pub const MAX_TUNING_TILE_EDGE: u32 = 4096;

/// Maximum accepted [`TuningProfile::l1_block_elems`] (`1 Mi` RGBA `f32` pixels).
pub const MAX_TUNING_L1_BLOCK_ELEMS: usize = 1 << 20;

/// Maximum accepted 2D GPU workgroup invocation product (`x * y`).
pub const MAX_TUNING_WORKGROUP_INVOCATIONS: u32 = 4096;

/// Baseline WebGPU guaranteed compute workgroup shared-memory budget (`16 KiB`).
pub const BASELINE_WORKGROUP_STORAGE_BYTES: u32 = 16_384;

const RGBA_F32_BYTES: usize = 16;

/// Fine-grained CPU ISA feature flags probed safely at runtime.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CpuIsaFeatures {
    // x86_64
    pub sse42: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512f: bool,
    // aarch64
    pub neon: bool,
    pub fp16: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub sme: bool,
    pub crc: bool,
    pub sve2: bool,
    // wasm32
    pub wasm_simd128: bool,
}

impl CpuIsaFeatures {
    /// Probe ISA features supported by the current target using stable `std::arch`
    /// intrinsics (plus OS-reported `sme` on `aarch64` Linux/macOS via
    /// [`TargetCapabilities::detect`]).
    pub fn detect_std_arch() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                sse42: std::arch::is_x86_feature_detected!("sse4.2"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                f16c: std::arch::is_x86_feature_detected!("f16c"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                ..Self::default()
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                fp16: std::arch::is_aarch64_feature_detected!("fp16"),
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
                i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
                // `is_aarch64_feature_detected!("sme")` is unstable on stable Rust;
                // populated from OS `sysctl` (macOS) or `/proc/cpuinfo` (Linux).
                sme: false,
                crc: std::arch::is_aarch64_feature_detected!("crc"),
                sve2: std::arch::is_aarch64_feature_detected!("sve2"),
                ..Self::default()
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self {
                wasm_simd128: cfg!(target_feature = "simd128"),
                ..Self::default()
            }
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "wasm32"
        )))]
        {
            Self::default()
        }
    }

    /// Map fine-grained ISA flags to the coarse [`CpuCapabilities`] summary token.
    pub const fn to_cpu_capabilities(self) -> CpuCapabilities {
        if self.avx512f {
            CpuCapabilities {
                level: SimdLevel::Avx512,
                has_fma: self.fma,
                vector_lanes_f32: 16,
            }
        } else if self.avx2 && self.fma {
            CpuCapabilities {
                level: SimdLevel::Avx2Fma,
                has_fma: true,
                vector_lanes_f32: 8,
            }
        } else if self.sse42 {
            CpuCapabilities {
                level: SimdLevel::Sse42,
                has_fma: false,
                vector_lanes_f32: 4,
            }
        } else if self.sve2 {
            CpuCapabilities {
                level: SimdLevel::Sve2,
                has_fma: true,
                vector_lanes_f32: 8,
            }
        } else if self.neon {
            CpuCapabilities {
                level: SimdLevel::Neon,
                has_fma: true,
                vector_lanes_f32: 4,
            }
        } else if self.wasm_simd128 {
            CpuCapabilities {
                level: SimdLevel::WasmSimd128,
                has_fma: false,
                vector_lanes_f32: 4,
            }
        } else {
            CpuCapabilities::scalar()
        }
    }

    /// Returns `true` when 8-bit integer dot-product or matrix-multiply SIMD is present.
    #[inline]
    pub const fn has_wide_int_dot(self) -> bool {
        self.dotprod || self.i8mm
    }
}

/// CPU core topology, cache hierarchy, and host memory capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuTopology {
    /// Total logical hardware threads available (`>= 1`).
    pub logical_cores: usize,
    /// Total physical cores when known (falls back to `logical_cores`, `>= 1`).
    pub physical_cores: usize,
    /// Performance-tier (P-core) logical threads (`== logical_cores` on homogeneous CPUs).
    pub performance_cores: usize,
    /// Efficiency-tier (E-core) logical threads (`0` on homogeneous CPUs).
    pub efficiency_cores: usize,
    /// L1 data cache coherency line size in bytes (typically `64` or `128`).
    pub cacheline_bytes: usize,
    /// Performance-core L1 data cache size in bytes, if probed.
    pub l1d_cache_bytes: Option<u64>,
    /// Performance-core L2 cache size in bytes, if probed.
    pub l2_cache_bytes: Option<u64>,
    /// Total host physical memory in bytes, if probed.
    pub system_memory_bytes: Option<u64>,
}

impl Default for CpuTopology {
    fn default() -> Self {
        Self::portable(1)
    }
}

impl CpuTopology {
    /// Construct a homogeneous fallback topology with architecture-default cacheline size.
    pub const fn portable(logical_cores: usize) -> Self {
        let cores = if logical_cores == 0 { 1 } else { logical_cores };
        Self {
            logical_cores: cores,
            physical_cores: cores,
            performance_cores: cores,
            efficiency_cores: 0,
            cacheline_bytes: default_cacheline_bytes(),
            l1d_cache_bytes: None,
            l2_cache_bytes: None,
            system_memory_bytes: None,
        }
    }

    /// Returns `true` when both performance and efficiency core tiers are present.
    #[inline]
    pub const fn is_hybrid(&self) -> bool {
        self.performance_cores > 0 && self.efficiency_cores > 0
    }
}

/// GPU host/device memory architecture classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryArchitecture {
    /// Shared CPU/GPU physical memory (e.g. Apple Silicon Metal or integrated SoC GPU).
    Unified,
    /// Separate device VRAM connected over an interconnect (e.g. PCIe discrete GPU).
    #[default]
    Discrete,
    /// CPU-executed software rasterizer/compute fallback (e.g. Mesa Lavapipe).
    Software,
}

/// Optional GPU adapter capability metadata supplied to [`TargetCapabilities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuCapabilities {
    pub memory_architecture: MemoryArchitecture,
    /// True for Apple GPU / Metal adapters (32-wide SIMDgroup, tile-based unified memory).
    pub is_apple_gpu: bool,
    /// Hint indicating hardware dynamic register/threadgroup memory caching (e.g. Apple9+).
    pub supports_dynamic_caching: bool,
    /// True when the adapter supports directly host-mappable primary `STORAGE` buffers.
    pub supports_mappable_primary_buffers: bool,
    /// True when the adapter supports hardware GPU timestamp queries.
    pub supports_timestamp_query: bool,
    /// Maximum compute workgroup dimensions `[x, y, z]`.
    pub max_workgroup_size: [u32; 3],
    /// Maximum total invocations per compute workgroup.
    pub max_workgroup_invocations: u32,
    /// Maximum `var<workgroup>` / threadgroup shared-memory bytes per workgroup.
    pub max_workgroup_storage_bytes: u32,
    /// Optional GPU core / compute-unit count when reported by the platform.
    pub core_count: Option<u32>,
    /// Optional unified memory pool size in bytes (for [`MemoryArchitecture::Unified`]).
    pub unified_memory_bytes: Option<u64>,
    /// Optional maximum single GPU buffer allocation in bytes.
    pub max_buffer_bytes: Option<u64>,
    /// Optional maximum single GPU storage-buffer binding size in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_storage_buffer_binding_size: Option<u64>,
}

impl Default for GpuCapabilities {
    fn default() -> Self {
        Self {
            memory_architecture: MemoryArchitecture::Discrete,
            is_apple_gpu: false,
            supports_dynamic_caching: false,
            supports_mappable_primary_buffers: false,
            supports_timestamp_query: false,
            max_workgroup_size: [256, 256, 64],
            max_workgroup_invocations: 256,
            max_workgroup_storage_bytes: BASELINE_WORKGROUP_STORAGE_BYTES,
            core_count: None,
            unified_memory_bytes: None,
            max_buffer_bytes: None,
            max_storage_buffer_binding_size: None,
        }
    }
}

/// Combined CPU ISA, topology, and optional GPU capability snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetCapabilities {
    pub cpu: CpuCapabilities,
    pub isa: CpuIsaFeatures,
    pub topology: CpuTopology,
    pub gpu: Option<GpuCapabilities>,
}

impl Default for TargetCapabilities {
    fn default() -> Self {
        Self::detect()
    }
}

impl TargetCapabilities {
    /// Return the process-cached runtime-probed host [`TargetCapabilities`] (`gpu: None`).
    ///
    /// Never fails or panics in restricted sandboxes or containers.
    pub fn detect() -> Self {
        static CACHED: OnceLock<TargetCapabilities> = OnceLock::new();
        *CACHED.get_or_init(Self::probe_uncached)
    }

    /// Perform a fresh runtime probe of CPU ISA features and OS topology (`gpu: None`).
    pub fn probe_uncached() -> Self {
        let mut isa = CpuIsaFeatures::detect_std_arch();
        let fallback_logical = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);

        #[cfg(target_os = "macos")]
        let topology = {
            let (topo, hints) = probe_macos_sysctl(fallback_logical);
            #[cfg(target_arch = "aarch64")]
            {
                isa.fp16 |= hints.fp16;
                isa.dotprod |= hints.dotprod;
                isa.i8mm |= hints.i8mm;
                isa.sme |= hints.sme;
                isa.crc |= hints.crc;
                isa.sve2 |= hints.sve2;
            }
            #[cfg(not(target_arch = "aarch64"))]
            let _ = (
                hints.fp16,
                hints.dotprod,
                hints.i8mm,
                hints.sme,
                hints.crc,
                hints.sve2,
            );
            topo
        };

        #[cfg(target_os = "linux")]
        let topology = {
            #[cfg(target_arch = "aarch64")]
            if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
                isa.sme |= parse_linux_cpuinfo_has_feature(&cpuinfo, "sme");
            }
            probe_linux_topology(fallback_logical)
        };

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let topology = CpuTopology::portable(fallback_logical);

        // Keep `isa` mutable binding used cleanly on non-aarch64 targets.
        let _ = &mut isa;
        let cpu = isa.to_cpu_capabilities();
        Self {
            cpu,
            isa,
            topology,
            gpu: None,
        }
    }

    /// Zero-syscall deterministic scalar/single-thread baseline capability snapshot.
    pub const fn portable_default() -> Self {
        Self {
            cpu: CpuCapabilities::scalar(),
            isa: CpuIsaFeatures {
                sse42: false,
                avx2: false,
                fma: false,
                f16c: false,
                avx512f: false,
                neon: false,
                fp16: false,
                dotprod: false,
                i8mm: false,
                sme: false,
                crc: false,
                sve2: false,
                wasm_simd128: false,
            },
            topology: CpuTopology::portable(1),
            gpu: None,
        }
    }

    /// Attach GPU adapter metadata to this capability snapshot.
    #[must_use]
    #[inline]
    pub const fn with_gpu(mut self, gpu: GpuCapabilities) -> Self {
        self.gpu = Some(gpu);
        self
    }

    /// Clear any attached GPU adapter metadata.
    #[must_use]
    #[inline]
    pub const fn without_gpu(mut self) -> Self {
        self.gpu = None;
        self
    }
}

/// Modular CPU/GPU execution tuning parameters derived from [`TargetCapabilities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuningProfile {
    /// Preferred square tile edge in pixels (e.g. `64` or `128`).
    pub tile_edge: u32,
    /// Preferred streaming/parallel strip height in rows (e.g. `32`, `64`, or `128`).
    pub strip_height: u32,
    /// L1D-resident chunk length in RGBA `f32` pixels for multi-stage pointwise passes.
    pub l1_block_elems: usize,
    /// Preferred worker thread count (favors P-cores on hybrid topologies to avoid
    /// E-core tail-latency stragglers on synchronous tile barriers).
    pub preferred_cpu_threads: usize,
    /// Preferred 2D GPU compute workgroup dimensions `[x, y]`, clamped to adapter limits.
    pub gpu_workgroup_2d: [u32; 2],
    /// Recommended per-workgroup shared/threadgroup memory budget in bytes.
    pub gpu_workgroup_storage_budget_bytes: u32,
    /// Minimum image pixel count above which GPU offload is preferred (`u64::MAX` disables).
    pub gpu_crossover_pixels: u64,
    /// True when unified-memory zero-copy (`MAPPABLE_PRIMARY_BUFFERS`) staging is preferred.
    pub zero_copy_preferred: bool,
    /// Optional recommended GPU working-set memory budget in bytes.
    pub gpu_memory_budget_bytes: Option<u64>,
}

impl Default for TuningProfile {
    fn default() -> Self {
        Self::portable_default()
    }
}

/// Explicit per-field overrides applied to a [`TuningProfile`] via
/// [`TuningProfile::with_overrides`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuningOverrides {
    pub tile_edge: Option<u32>,
    pub strip_height: Option<u32>,
    pub l1_block_elems: Option<usize>,
    pub preferred_cpu_threads: Option<usize>,
    pub gpu_workgroup_2d: Option<[u32; 2]>,
    pub gpu_workgroup_storage_budget_bytes: Option<u32>,
    pub gpu_crossover_pixels: Option<u64>,
    pub zero_copy_preferred: Option<bool>,
    pub gpu_memory_budget_bytes: Option<Option<u64>>,
}

impl TuningProfile {
    /// Zero-syscall default profile matching legacy [`crate::CpuBackend::new`] behavior
    /// (`tile_edge = 64`, `strip_height = 64`, `l1_block_elems = 1024`).
    pub const fn portable_default() -> Self {
        Self {
            tile_edge: 64,
            strip_height: 64,
            l1_block_elems: DEFAULT_L1_BLOCK_ELEMS,
            preferred_cpu_threads: 1,
            gpu_workgroup_2d: [16, 16],
            gpu_workgroup_storage_budget_bytes: BASELINE_WORKGROUP_STORAGE_BYTES,
            gpu_crossover_pixels: u64::MAX,
            zero_copy_preferred: false,
            gpu_memory_budget_bytes: None,
        }
    }

    /// Derive a validated [`TuningProfile`] strictly from probed [`TargetCapabilities`].
    pub fn for_capabilities(caps: &TargetCapabilities) -> Self {
        let topo = &caps.topology;
        let cacheline = sanitize_cacheline(topo.cacheline_bytes);
        let is_wasm = caps.cpu.level == SimdLevel::WasmSimd128 || cfg!(target_arch = "wasm32");
        let is_scalar = caps.cpu.level == SimdLevel::Scalar;
        let wide_cache = cacheline >= 128
            && (topo.l1d_cache_bytes.is_some_and(|b| b >= 128 * 1024)
                || topo.l2_cache_bytes.is_some_and(|b| b >= 4 * 1024 * 1024));
        let large_l1 = topo.l1d_cache_bytes.is_some_and(|b| b >= 128 * 1024);

        let tile_edge = if is_wasm || is_scalar {
            64
        } else if wide_cache || (large_l1 && (caps.isa.sme || caps.isa.avx512f)) {
            128
        } else {
            64
        };

        let strip_height = if is_wasm || is_scalar {
            32
        } else if wide_cache || large_l1 || caps.isa.sme || caps.isa.avx512f {
            128
        } else {
            64
        };

        let align_elems = (cacheline / RGBA_F32_BYTES).max(4);
        let raw_l1_elems = match topo.l1d_cache_bytes {
            Some(l1d) if l1d > 0 => {
                // Keep roughly half of L1D for the active RGBA f32 chunk, leaving room
                // for LUTs, weights, and mask/alpha slabs.
                let half_elems = (l1d / 2) / (RGBA_F32_BYTES as u64);
                usize::try_from(half_elems).unwrap_or(4096).clamp(256, 4096)
            }
            _ if is_scalar => 512,
            _ if cacheline >= 128 => 2048,
            _ => DEFAULT_L1_BLOCK_ELEMS,
        };
        let l1_block_elems = ((raw_l1_elems / align_elems) * align_elems).max(64);

        let logical = topo.logical_cores.max(1);
        let preferred_cpu_threads = if cfg!(target_arch = "wasm32") {
            1
        } else if topo.is_hybrid() {
            let p = topo.performance_cores.min(logical);
            let e = topo.efficiency_cores.min(logical.saturating_sub(p));
            if p >= 4 {
                p
            } else {
                (p + e / 2).clamp(1, logical)
            }
        } else {
            logical
        };

        let (
            gpu_workgroup_2d,
            gpu_workgroup_storage_budget_bytes,
            gpu_crossover_pixels,
            zero_copy_preferred,
            gpu_memory_budget_bytes,
        ) = match caps.gpu {
            Some(gpu) => derive_gpu_tuning(&gpu, topo.system_memory_bytes),
            None => (
                [16, 16],
                BASELINE_WORKGROUP_STORAGE_BYTES,
                u64::MAX,
                false,
                None,
            ),
        };

        Self {
            tile_edge,
            strip_height,
            l1_block_elems,
            preferred_cpu_threads,
            gpu_workgroup_2d,
            gpu_workgroup_storage_budget_bytes,
            gpu_crossover_pixels,
            zero_copy_preferred,
            gpu_memory_budget_bytes,
        }
    }

    /// Apply explicit [`TuningOverrides`] and validate the resulting profile.
    pub fn with_overrides(mut self, overrides: TuningOverrides) -> ImgResult<Self> {
        if let Some(v) = overrides.tile_edge {
            self.tile_edge = v;
        }
        if let Some(v) = overrides.strip_height {
            self.strip_height = v;
        }
        if let Some(v) = overrides.l1_block_elems {
            self.l1_block_elems = v;
        }
        if let Some(v) = overrides.preferred_cpu_threads {
            self.preferred_cpu_threads = v;
        }
        if let Some(v) = overrides.gpu_workgroup_2d {
            self.gpu_workgroup_2d = v;
        }
        if let Some(v) = overrides.gpu_workgroup_storage_budget_bytes {
            self.gpu_workgroup_storage_budget_bytes = v;
        }
        if let Some(v) = overrides.gpu_crossover_pixels {
            self.gpu_crossover_pixels = v;
        }
        if let Some(v) = overrides.zero_copy_preferred {
            self.zero_copy_preferred = v;
        }
        if let Some(v) = overrides.gpu_memory_budget_bytes {
            self.gpu_memory_budget_bytes = v;
        }
        self.validate()?;
        Ok(self)
    }

    /// Validate that all tuning dimensions and counts are strictly positive and bounded.
    pub fn validate(&self) -> ImgResult<()> {
        if self.tile_edge == 0 || self.tile_edge > MAX_TUNING_TILE_EDGE {
            return Err(ImgError::malformed(
                format!(
                    "TuningProfile.tile_edge must be in 1..={MAX_TUNING_TILE_EDGE}, got {}",
                    self.tile_edge
                ),
                None,
            ));
        }
        if self.strip_height == 0 || self.strip_height > MAX_TUNING_TILE_EDGE {
            return Err(ImgError::malformed(
                format!(
                    "TuningProfile.strip_height must be in 1..={MAX_TUNING_TILE_EDGE}, got {}",
                    self.strip_height
                ),
                None,
            ));
        }
        if self.l1_block_elems == 0 || self.l1_block_elems > MAX_TUNING_L1_BLOCK_ELEMS {
            return Err(ImgError::malformed(
                format!(
                    "TuningProfile.l1_block_elems must be in 1..={MAX_TUNING_L1_BLOCK_ELEMS}, got {}",
                    self.l1_block_elems
                ),
                None,
            ));
        }
        if self.preferred_cpu_threads == 0 {
            return Err(ImgError::malformed(
                "TuningProfile.preferred_cpu_threads must be >= 1",
                None,
            ));
        }
        let [wx, wy] = self.gpu_workgroup_2d;
        let inv = wx.saturating_mul(wy);
        if wx == 0 || wy == 0 || inv > MAX_TUNING_WORKGROUP_INVOCATIONS {
            return Err(ImgError::malformed(
                format!(
                    "TuningProfile.gpu_workgroup_2d [{wx}, {wy}] must be non-zero with product <= {MAX_TUNING_WORKGROUP_INVOCATIONS}"
                ),
                None,
            ));
        }
        if self.gpu_workgroup_storage_budget_bytes == 0 {
            return Err(ImgError::malformed(
                "TuningProfile.gpu_workgroup_storage_budget_bytes must be >= 1",
                None,
            ));
        }
        if let Some(0) = self.gpu_memory_budget_bytes {
            return Err(ImgError::malformed(
                "TuningProfile.gpu_memory_budget_bytes must be >= 1 when specified",
                None,
            ));
        }
        Ok(())
    }

    /// Returns `true` when `pixels` meets or exceeds the GPU offload crossover threshold.
    #[inline]
    pub const fn should_prefer_gpu(&self, pixels: u64) -> bool {
        self.gpu_crossover_pixels < u64::MAX && pixels >= self.gpu_crossover_pixels
    }
}

/// Explicit offline simulation fixture presets supplying parameterized
/// [`TargetCapabilities`] and analytical roofline inputs (for example via
/// `libimg-bench simulate`).
///
/// **Runtime separation:** these presets are strictly opt-in simulation fixtures and are
/// **never** consulted by [`TargetCapabilities::detect`],
/// [`TargetCapabilities::probe_uncached`], or [`TuningProfile::for_capabilities`].
/// Calling [`SimulationTarget::tuning_profile`] simply feeds the preset's
/// [`TargetCapabilities`] through the same dynamic [`TuningProfile::for_capabilities`]
/// derivation used on real hardware.
///
/// Offline simulation presets span Apple M1 through M6 (Base / Pro / Max / Ultra where
/// shipped, plus [`SimulationTarget::M6MaxPlaceholder`] as a speculative forward-looking
/// fixture). Apple did not ship an M4 Ultra, and only base M6 has shipped in the M6
/// generation. Full/unbinned SKU core counts are used except M2 Max, which exposes both
/// 30-core and 38-core GPU variants (the current simulation optimization focus).
///
/// Consistent with macOS `hw.perflevel*` parsing in [`TargetCapabilities`], multi-tier
/// M5/M6 `Super` and `Performance` cores are folded into `performance_cores` while
/// `Efficiency` cores map to `efficiency_cores` (so M5 Pro/Max/Ultra `S+P` chips report
/// `efficiency_cores = 0` and M6 `2S+4P+6E` reports `6P+6E`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum SimulationTarget {
    /// Apple M1 (4P+4E, 68.25 GB/s, Apple7 8-core GPU).
    M1,
    /// Apple M1 Pro (8P+2E, 200 GB/s, Apple7 16-core GPU).
    M1Pro,
    /// Apple M1 Max (8P+2E, 400 GB/s, Apple7 32-core GPU).
    M1Max,
    /// Apple M1 Ultra (16P+4E, 800 GB/s, Apple7 64-core GPU).
    M1Ultra,
    /// Apple M2 (4P+4E, 100 GB/s, Apple8 10-core GPU).
    M2,
    /// Apple M2 Pro (8P+4E, 200 GB/s, Apple8 19-core GPU).
    M2Pro,
    /// Apple M2 Max 30-core GPU (8P+4E, 400 GB/s, Apple8).
    #[serde(rename = "m2-max-30c")]
    M2Max30Core,
    /// Apple M2 Max 38-core GPU (8P+4E, 400 GB/s, Apple8).
    #[serde(rename = "m2-max-38c")]
    M2Max38Core,
    /// Apple M2 Ultra (16P+8E, 800 GB/s, Apple8 76-core GPU).
    M2Ultra,
    /// Apple M3 (4P+4E, 100 GB/s, Apple9 10-core GPU).
    M3,
    /// Apple M3 Pro (6P+6E, 150 GB/s, Apple9 18-core GPU).
    M3Pro,
    /// Apple M3 Max (12P+4E, 400 GB/s, Apple9 40-core GPU).
    M3Max,
    /// Apple M3 Ultra (24P+8E, 800 GB/s, Apple9 80-core GPU).
    M3Ultra,
    /// Apple M4 (4P+6E, 120 GB/s, Apple9 10-core GPU, SME).
    M4,
    /// Apple M4 Pro (10P+4E, 273 GB/s, Apple9 20-core GPU, SME).
    M4Pro,
    /// Apple M4 Max (12P+4E, 546 GB/s, Apple9 40-core GPU, SME).
    M4Max,
    /// Apple M5 (4S+6E, 153.6 GB/s, Apple10 10-core GPU, SME).
    M5,
    /// Apple M5 Pro (6S+12P folded as 18P+0E, 307.2 GB/s, Apple10 20-core GPU, SME).
    M5Pro,
    /// Apple M5 Max (6S+12P folded as 18P+0E, 614.4 GB/s, Apple10 40-core GPU, SME).
    M5Max,
    /// Apple M5 Ultra (12S+24P folded as 36P+0E, 1228.8 GB/s, Apple10 80-core GPU, SME).
    M5Ultra,
    /// Apple M6 (2S+4P+6E folded as 6P+6E, 170 GB/s, 12-core GPU, SME).
    M6,
    /// Speculative unannounced forward-looking placeholder fixture (`is_placeholder = true`);
    /// not published hardware specifications.
    M6MaxPlaceholder,
}

/// Parameterized analytical hardware specification for a [`SimulationTarget`].
///
/// Bandwidths are expressed in decimal `GB/s` (`10^9` bytes/s). Clock, sustained-bandwidth
/// fraction, occupancy, and launch-overhead fields are explicit analytical model inputs for
/// offline roofline and crossover estimation, not measured runtime telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SimulationSpec {
    pub target: SimulationTarget,
    pub id: &'static str,
    pub label: &'static str,
    pub gpu_family: &'static str,
    /// `true` for speculative/unannounced forward-looking fixtures
    /// (e.g. [`SimulationTarget::M6MaxPlaceholder`]).
    pub is_placeholder: bool,
    /// `true` when nominal clock, cache, or GPU-family/SRAM parameters are estimated
    /// analytical inputs rather than independently published specs (e.g. M5/M6 and
    /// speculative placeholders).
    pub microarch_estimated: bool,
    pub capabilities: TargetCapabilities,
    /// Peak unified memory bandwidth in decimal `GB/s` (`10^9 B/s`).
    pub memory_bandwidth_gb_s: f64,
    /// Number of 128-bit NEON FP/SIMD execution pipes per P-core.
    pub p_core_neon_pipes: u32,
    /// Number of 128-bit NEON FP/SIMD execution pipes per E-core.
    pub e_core_neon_pipes: u32,
    /// Nominal P-core clock frequency in GHz.
    pub p_core_clock_ghz: f64,
    /// Nominal E-core clock frequency in GHz.
    pub e_core_clock_ghz: f64,
    /// Modeled single-P-core sustained DRAM bandwidth ceiling in decimal `GB/s`.
    pub cpu_single_core_bw_gb_s: f64,
    /// Modeled fraction of `memory_bandwidth_gb_s` reachable across all CPU clusters.
    pub cpu_all_core_bw_fraction: f64,
    /// GPU SIMD-group (warp/wavefront) width in threads (`32` on Apple Metal GPUs).
    pub gpu_simdgroup_width: u32,
    /// FP32 ALUs per GPU core (`128` on Apple7–Apple9 GPUs).
    pub gpu_fp32_alus_per_core: u32,
    /// Nominal GPU clock frequency in GHz.
    pub gpu_clock_ghz: f64,
    /// Maximum resident threads per GPU core for occupancy modeling.
    pub gpu_max_threads_per_core: u32,
    /// Modeled per-core threadgroup SRAM pool in bytes for occupancy modeling.
    pub gpu_threadgroup_mem_per_core_bytes: u32,
    /// Modeled fraction of `memory_bandwidth_gb_s` sustained by GPU compute kernels.
    pub gpu_bw_fraction: f64,
    /// Modeled fixed Metal command-buffer submit + completion overhead in microseconds.
    pub gpu_launch_overhead_us: f64,
    /// Modeled extra fixed overhead in microseconds for staged upload/readback blits.
    pub gpu_staged_extra_overhead_us: f64,
}

impl SimulationSpec {
    /// Theoretical peak FP32 FMA throughput of one P-core in `GFLOP/s` (`pipes * 4 * 2 * GHz`).
    #[inline]
    pub fn p_core_fp32_gflops(&self) -> f64 {
        f64::from(self.p_core_neon_pipes) * 4.0 * 2.0 * self.p_core_clock_ghz
    }

    /// Theoretical peak FP32 FMA throughput of one E-core in `GFLOP/s` (`pipes * 4 * 2 * GHz`).
    #[inline]
    pub fn e_core_fp32_gflops(&self) -> f64 {
        f64::from(self.e_core_neon_pipes) * 4.0 * 2.0 * self.e_core_clock_ghz
    }

    /// Theoretical peak FP32 FMA throughput across all P-cores in `GFLOP/s`.
    #[inline]
    pub fn cpu_p_only_fp32_gflops(&self) -> f64 {
        (self.capabilities.topology.performance_cores as f64) * self.p_core_fp32_gflops()
    }

    /// Theoretical peak FP32 FMA throughput across all P- and E-cores in `GFLOP/s`.
    #[inline]
    pub fn cpu_all_fp32_gflops(&self) -> f64 {
        self.cpu_p_only_fp32_gflops()
            + (self.capabilities.topology.efficiency_cores as f64) * self.e_core_fp32_gflops()
    }

    /// Theoretical peak GPU FP32 FMA throughput in `GFLOP/s` (`cores * ALUs * 2 * GHz`).
    #[inline]
    pub fn gpu_fp32_gflops(&self) -> f64 {
        let cores = self
            .capabilities
            .gpu
            .and_then(|g| g.core_count)
            .unwrap_or(0);
        f64::from(cores) * f64::from(self.gpu_fp32_alus_per_core) * 2.0 * self.gpu_clock_ghz
    }

    /// Modeled sustained CPU-cluster memory bandwidth ceiling in decimal `GB/s`.
    #[inline]
    pub fn cpu_sustained_bw_gb_s(&self) -> f64 {
        self.memory_bandwidth_gb_s * self.cpu_all_core_bw_fraction
    }

    /// Modeled sustained GPU memory bandwidth ceiling in decimal `GB/s`.
    #[inline]
    pub fn gpu_sustained_bw_gb_s(&self) -> f64 {
        self.memory_bandwidth_gb_s * self.gpu_bw_fraction
    }
}

struct AppleSimCapsInput {
    p_cores: usize,
    e_cores: usize,
    l2_mib: u64,
    mem_gib: u64,
    i8mm: bool,
    sme: bool,
    gpu_cores: u32,
    dynamic_caching: bool,
}

const fn build_apple_sim_caps(cfg: AppleSimCapsInput) -> TargetCapabilities {
    let isa = CpuIsaFeatures {
        sse42: false,
        avx2: false,
        fma: false,
        f16c: false,
        avx512f: false,
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: cfg.i8mm,
        sme: cfg.sme,
        crc: true,
        sve2: false,
        wasm_simd128: false,
    };
    let total_cores = cfg.p_cores + cfg.e_cores;
    let mem_bytes = cfg.mem_gib * 1024 * 1024 * 1024;
    TargetCapabilities {
        cpu: isa.to_cpu_capabilities(),
        isa,
        topology: CpuTopology {
            logical_cores: total_cores,
            physical_cores: total_cores,
            performance_cores: cfg.p_cores,
            efficiency_cores: cfg.e_cores,
            cacheline_bytes: 128,
            l1d_cache_bytes: Some(128 * 1024),
            l2_cache_bytes: Some(cfg.l2_mib * 1024 * 1024),
            system_memory_bytes: Some(mem_bytes),
        },
        gpu: Some(GpuCapabilities {
            memory_architecture: MemoryArchitecture::Unified,
            is_apple_gpu: true,
            supports_dynamic_caching: cfg.dynamic_caching,
            supports_mappable_primary_buffers: true,
            supports_timestamp_query: true,
            max_workgroup_size: [1024, 1024, 1024],
            max_workgroup_invocations: 1024,
            max_workgroup_storage_bytes: 32_768,
            core_count: Some(cfg.gpu_cores),
            unified_memory_bytes: Some(mem_bytes),
            max_buffer_bytes: Some(mem_bytes / 2),
            max_storage_buffer_binding_size: None,
        }),
    }
}

struct AppleGenModel {
    gpu_family: &'static str,
    l2_mib: u64,
    i8mm: bool,
    sme: bool,
    dynamic_caching: bool,
    microarch_estimated: bool,
    p_clock_ghz: f64,
    e_clock_ghz: f64,
    gpu_clock_ghz: f64,
    gpu_tg_mem_bytes: u32,
    gpu_bw_fraction: f64,
    gpu_launch_us: f64,
    gpu_staged_extra_us: f64,
}

struct AppleSkuInput {
    target: SimulationTarget,
    label: &'static str,
    is_placeholder: bool,
    p_cores: usize,
    e_cores: usize,
    gpu_cores: u32,
    mem_gib: u64,
    bw_gb_s: f64,
    cpu_1c_bw_gb_s: f64,
    cpu_bw_fraction: f64,
    p_clock_ghz: Option<f64>,
    e_clock_ghz: Option<f64>,
    gpu_clock_ghz: Option<f64>,
}

const GEN_M1: AppleGenModel = AppleGenModel {
    gpu_family: "Apple7",
    l2_mib: 12,
    i8mm: false,
    sme: false,
    dynamic_caching: false,
    microarch_estimated: false,
    p_clock_ghz: 3.23,
    e_clock_ghz: 2.06,
    gpu_clock_ghz: 1.296,
    gpu_tg_mem_bytes: 65_536,
    gpu_bw_fraction: 0.85,
    gpu_launch_us: 65.0,
    gpu_staged_extra_us: 35.0,
};

const GEN_M2: AppleGenModel = AppleGenModel {
    gpu_family: "Apple8",
    l2_mib: 16,
    i8mm: true,
    sme: false,
    dynamic_caching: false,
    microarch_estimated: false,
    p_clock_ghz: 3.69,
    e_clock_ghz: 2.42,
    gpu_clock_ghz: 1.398,
    gpu_tg_mem_bytes: 65_536,
    gpu_bw_fraction: 0.85,
    gpu_launch_us: 60.0,
    gpu_staged_extra_us: 35.0,
};

const GEN_M3: AppleGenModel = AppleGenModel {
    gpu_family: "Apple9",
    l2_mib: 16,
    i8mm: true,
    sme: false,
    dynamic_caching: true,
    microarch_estimated: false,
    p_clock_ghz: 4.05,
    e_clock_ghz: 2.75,
    gpu_clock_ghz: 1.38,
    gpu_tg_mem_bytes: 98_304,
    gpu_bw_fraction: 0.87,
    gpu_launch_us: 55.0,
    gpu_staged_extra_us: 30.0,
};

const GEN_M4: AppleGenModel = AppleGenModel {
    gpu_family: "Apple9",
    l2_mib: 16,
    i8mm: true,
    sme: true,
    dynamic_caching: true,
    microarch_estimated: false,
    p_clock_ghz: 4.51,
    e_clock_ghz: 2.59,
    gpu_clock_ghz: 1.578,
    gpu_tg_mem_bytes: 98_304,
    gpu_bw_fraction: 0.88,
    gpu_launch_us: 50.0,
    gpu_staged_extra_us: 30.0,
};

const GEN_M5: AppleGenModel = AppleGenModel {
    gpu_family: "Apple10",
    l2_mib: 16,
    i8mm: true,
    sme: true,
    dynamic_caching: true,
    microarch_estimated: true,
    p_clock_ghz: 4.61,
    e_clock_ghz: 2.90,
    gpu_clock_ghz: 1.62,
    gpu_tg_mem_bytes: 98_304,
    gpu_bw_fraction: 0.88,
    gpu_launch_us: 48.0,
    gpu_staged_extra_us: 28.0,
};

const GEN_M6: AppleGenModel = AppleGenModel {
    gpu_family: "Apple10+ (modeled)",
    l2_mib: 16,
    i8mm: true,
    sme: true,
    dynamic_caching: true,
    microarch_estimated: true,
    p_clock_ghz: 4.50,
    e_clock_ghz: 2.95,
    gpu_clock_ghz: 1.70,
    gpu_tg_mem_bytes: 131_072,
    gpu_bw_fraction: 0.88,
    gpu_launch_us: 45.0,
    gpu_staged_extra_us: 25.0,
};

const GEN_M6_PLACEHOLDER: AppleGenModel = AppleGenModel {
    gpu_family: "Apple10+ (placeholder)",
    l2_mib: 24,
    p_clock_ghz: 4.80,
    e_clock_ghz: 2.90,
    ..GEN_M6
};

const fn opt_f64(v: Option<f64>, fallback: f64) -> f64 {
    match v {
        Some(x) => x,
        None => fallback,
    }
}

const fn build_apple_sim_spec(family: &AppleGenModel, sku: AppleSkuInput) -> SimulationSpec {
    SimulationSpec {
        target: sku.target,
        id: sku.target.id(),
        label: sku.label,
        gpu_family: family.gpu_family,
        is_placeholder: sku.is_placeholder,
        microarch_estimated: family.microarch_estimated || sku.is_placeholder,
        capabilities: build_apple_sim_caps(AppleSimCapsInput {
            p_cores: sku.p_cores,
            e_cores: sku.e_cores,
            l2_mib: family.l2_mib,
            mem_gib: sku.mem_gib,
            i8mm: family.i8mm,
            sme: family.sme,
            gpu_cores: sku.gpu_cores,
            dynamic_caching: family.dynamic_caching,
        }),
        memory_bandwidth_gb_s: sku.bw_gb_s,
        p_core_neon_pipes: 4,
        e_core_neon_pipes: if sku.e_cores > 0 { 2 } else { 0 },
        p_core_clock_ghz: opt_f64(sku.p_clock_ghz, family.p_clock_ghz),
        e_core_clock_ghz: if sku.e_cores > 0 {
            opt_f64(sku.e_clock_ghz, family.e_clock_ghz)
        } else {
            0.0
        },
        cpu_single_core_bw_gb_s: sku.cpu_1c_bw_gb_s,
        cpu_all_core_bw_fraction: sku.cpu_bw_fraction,
        gpu_simdgroup_width: 32,
        gpu_fp32_alus_per_core: 128,
        gpu_clock_ghz: opt_f64(sku.gpu_clock_ghz, family.gpu_clock_ghz),
        gpu_max_threads_per_core: 3072,
        gpu_threadgroup_mem_per_core_bytes: family.gpu_tg_mem_bytes,
        gpu_bw_fraction: family.gpu_bw_fraction,
        gpu_launch_overhead_us: family.gpu_launch_us,
        gpu_staged_extra_overhead_us: family.gpu_staged_extra_us,
    }
}

impl SimulationTarget {
    /// All built-in offline simulation presets in generation and tier order
    /// (21 shipped M1–M6 tiers plus 1 speculative `M6MaxPlaceholder`).
    pub const ALL: [Self; 22] = [
        Self::M1,
        Self::M1Pro,
        Self::M1Max,
        Self::M1Ultra,
        Self::M2,
        Self::M2Pro,
        Self::M2Max30Core,
        Self::M2Max38Core,
        Self::M2Ultra,
        Self::M3,
        Self::M3Pro,
        Self::M3Max,
        Self::M3Ultra,
        Self::M4,
        Self::M4Pro,
        Self::M4Max,
        Self::M5,
        Self::M5Pro,
        Self::M5Max,
        Self::M5Ultra,
        Self::M6,
        Self::M6MaxPlaceholder,
    ];

    /// Canonical kebab-case CLI identifier for this preset.
    #[inline]
    pub const fn id(self) -> &'static str {
        match self {
            Self::M1 => "m1",
            Self::M1Pro => "m1-pro",
            Self::M1Max => "m1-max",
            Self::M1Ultra => "m1-ultra",
            Self::M2 => "m2",
            Self::M2Pro => "m2-pro",
            Self::M2Max30Core => "m2-max-30c",
            Self::M2Max38Core => "m2-max-38c",
            Self::M2Ultra => "m2-ultra",
            Self::M3 => "m3",
            Self::M3Pro => "m3-pro",
            Self::M3Max => "m3-max",
            Self::M3Ultra => "m3-ultra",
            Self::M4 => "m4",
            Self::M4Pro => "m4-pro",
            Self::M4Max => "m4-max",
            Self::M5 => "m5",
            Self::M5Pro => "m5-pro",
            Self::M5Max => "m5-max",
            Self::M5Ultra => "m5-ultra",
            Self::M6 => "m6",
            Self::M6MaxPlaceholder => "m6-max-placeholder",
        }
    }

    /// Parse a canonical preset identifier (case-insensitive); `"m2-max"` is accepted as
    /// a convenience alias for [`SimulationTarget::M2Max38Core`].
    pub fn from_id(raw: &str) -> ImgResult<Self> {
        let norm = raw.trim().to_ascii_lowercase();
        if norm == "m2-max" {
            return Ok(Self::M2Max38Core);
        }
        if let Some(found) = Self::ALL.into_iter().find(|t| t.id() == norm) {
            return Ok(found);
        }
        let valid = Self::ALL.map(Self::id).join(", ");
        Err(ImgError::malformed(
            format!("unknown simulation target '{norm}' (expected one of: {valid})"),
            None,
        ))
    }

    /// Return the full parameterized [`SimulationSpec`] for this offline fixture.
    pub const fn spec(self) -> SimulationSpec {
        macro_rules! sku {
            ($fam:expr, $label:expr, $p:expr, $e:expr, $gpu:expr, $mem:expr, $bw:expr, $bw1:expr, $bwf:expr $(, $k:ident = $v:expr)*) => {
                build_apple_sim_spec(
                    &$fam,
                    AppleSkuInput {
                        $( $k: $v, )*
                        ..AppleSkuInput {
                            target: self,
                            label: $label,
                            is_placeholder: false,
                            p_cores: $p,
                            e_cores: $e,
                            gpu_cores: $gpu,
                            mem_gib: $mem,
                            bw_gb_s: $bw,
                            cpu_1c_bw_gb_s: $bw1,
                            cpu_bw_fraction: $bwf,
                            p_clock_ghz: None,
                            e_clock_ghz: None,
                            gpu_clock_ghz: None,
                        }
                    },
                )
            };
        }
        match self {
            Self::M1 => sku!(
                GEN_M1,
                "Apple M1 (4P+4E, 8-core GPU)",
                4,
                4,
                8,
                16,
                68.25,
                48.0,
                0.80,
                gpu_clock_ghz = Some(1.278)
            ),
            Self::M1Pro => sku!(
                GEN_M1,
                "Apple M1 Pro (8P+2E, 16-core GPU)",
                8,
                2,
                16,
                32,
                200.0,
                85.0,
                0.75
            ),
            Self::M1Max => sku!(
                GEN_M1,
                "Apple M1 Max (8P+2E, 32-core GPU)",
                8,
                2,
                32,
                64,
                400.0,
                90.0,
                0.62
            ),
            Self::M1Ultra => sku!(
                GEN_M1,
                "Apple M1 Ultra (16P+4E, 64-core GPU)",
                16,
                4,
                64,
                128,
                800.0,
                90.0,
                0.60
            ),
            Self::M2 => sku!(
                GEN_M2,
                "Apple M2 (4P+4E, 10-core GPU)",
                4,
                4,
                10,
                24,
                100.0,
                65.0,
                0.80,
                p_clock_ghz = Some(3.50)
            ),
            Self::M2Pro => sku!(
                GEN_M2,
                "Apple M2 Pro (8P+4E, 19-core GPU)",
                8,
                4,
                19,
                32,
                200.0,
                95.0,
                0.75,
                p_clock_ghz = Some(3.49)
            ),
            Self::M2Max30Core => sku!(
                GEN_M2,
                "Apple M2 Max (8P+4E, 30-core GPU)",
                8,
                4,
                30,
                32,
                400.0,
                100.0,
                0.65
            ),
            Self::M2Max38Core => sku!(
                GEN_M2,
                "Apple M2 Max (8P+4E, 38-core GPU)",
                8,
                4,
                38,
                64,
                400.0,
                100.0,
                0.65
            ),
            Self::M2Ultra => sku!(
                GEN_M2,
                "Apple M2 Ultra (16P+8E, 76-core GPU)",
                16,
                8,
                76,
                192,
                800.0,
                100.0,
                0.62
            ),
            Self::M3 => sku!(
                GEN_M3,
                "Apple M3 (4P+4E, 10-core GPU)",
                4,
                4,
                10,
                24,
                100.0,
                68.0,
                0.80
            ),
            Self::M3Pro => sku!(
                GEN_M3,
                "Apple M3 Pro (6P+6E, 18-core GPU)",
                6,
                6,
                18,
                36,
                150.0,
                88.0,
                0.78
            ),
            Self::M3Max => sku!(
                GEN_M3,
                "Apple M3 Max (12P+4E, 40-core GPU)",
                12,
                4,
                40,
                64,
                400.0,
                105.0,
                0.68
            ),
            Self::M3Ultra => sku!(
                GEN_M3,
                "Apple M3 Ultra (24P+8E, 80-core GPU)",
                24,
                8,
                80,
                256,
                800.0,
                105.0,
                0.65
            ),
            Self::M4 => sku!(
                GEN_M4,
                "Apple M4 (4P+6E, 10-core GPU)",
                4,
                6,
                10,
                24,
                120.0,
                78.0,
                0.80,
                p_clock_ghz = Some(4.41),
                e_clock_ghz = Some(2.89),
                gpu_clock_ghz = Some(1.47)
            ),
            Self::M4Pro => sku!(
                GEN_M4,
                "Apple M4 Pro (10P+4E, 20-core GPU)",
                10,
                4,
                20,
                48,
                273.0,
                115.0,
                0.75
            ),
            Self::M4Max => sku!(
                GEN_M4,
                "Apple M4 Max (12P+4E, 40-core GPU)",
                12,
                4,
                40,
                64,
                546.0,
                125.0,
                0.70
            ),
            Self::M5 => sku!(
                GEN_M5,
                "Apple M5 (4S+6E, 10-core GPU)",
                4,
                6,
                10,
                32,
                153.6,
                95.0,
                0.80
            ),
            // M5 Pro/Max/Ultra combine Super + Performance cores (no E-cores);
            // nominal p_clock_ghz is a blended analytical estimate across both tiers.
            Self::M5Pro => sku!(
                GEN_M5,
                "Apple M5 Pro (6S+12P, 20-core GPU)",
                18,
                0,
                20,
                64,
                307.2,
                120.0,
                0.78,
                p_clock_ghz = Some(4.30)
            ),
            Self::M5Max => sku!(
                GEN_M5,
                "Apple M5 Max (6S+12P, 40-core GPU)",
                18,
                0,
                40,
                128,
                614.4,
                135.0,
                0.72,
                p_clock_ghz = Some(4.30)
            ),
            Self::M5Ultra => sku!(
                GEN_M5,
                "Apple M5 Ultra (12S+24P, 80-core GPU)",
                36,
                0,
                80,
                256,
                1228.8,
                135.0,
                0.68,
                p_clock_ghz = Some(4.30)
            ),
            // M6 combines 2 Super + 4 Performance + 6 Efficiency cores (folded as 6P+6E).
            Self::M6 => sku!(
                GEN_M6,
                "Apple M6 (2S+4P+6E, 12-core GPU)",
                6,
                6,
                12,
                32,
                170.0,
                105.0,
                0.80
            ),
            Self::M6MaxPlaceholder => sku!(
                GEN_M6_PLACEHOLDER,
                "Apple M6 Max Placeholder (speculative, 14P+4E, 48-core GPU)",
                14,
                4,
                48,
                128,
                680.0,
                150.0,
                0.72,
                is_placeholder = true
            ),
        }
    }

    /// Return the preset's parameterized [`TargetCapabilities`] input.
    #[inline]
    pub const fn capabilities(self) -> TargetCapabilities {
        self.spec().capabilities
    }

    /// Derive a [`TuningProfile`] from this preset via [`TuningProfile::for_capabilities`].
    #[inline]
    pub fn tuning_profile(self) -> TuningProfile {
        TuningProfile::for_capabilities(&self.capabilities())
    }
}

fn derive_gpu_tuning(
    gpu: &GpuCapabilities,
    system_memory_bytes: Option<u64>,
) -> ([u32; 2], u32, u64, bool, Option<u64>) {
    let preferred_wg = match gpu.memory_architecture {
        MemoryArchitecture::Software => [8, 8],
        MemoryArchitecture::Unified if gpu.is_apple_gpu && gpu.supports_dynamic_caching => [32, 16],
        MemoryArchitecture::Unified | MemoryArchitecture::Discrete => [16, 16],
    };
    let wg = clamp_workgroup_2d(
        preferred_wg,
        gpu.max_workgroup_size,
        gpu.max_workgroup_invocations,
    );

    let storage_cap = if gpu.supports_dynamic_caching {
        32_768
    } else {
        BASELINE_WORKGROUP_STORAGE_BYTES
    };
    let storage_budget = gpu.max_workgroup_storage_bytes.max(1).min(storage_cap);

    let zero_copy = gpu.memory_architecture == MemoryArchitecture::Unified
        && gpu.supports_mappable_primary_buffers;

    let crossover = match gpu.memory_architecture {
        MemoryArchitecture::Software => u64::MAX,
        MemoryArchitecture::Unified => {
            let mut base: u64 = if zero_copy { 262_144 } else { 524_288 };
            if let Some(cores) = gpu.core_count.filter(|&c| c > 0) {
                if cores >= 32 {
                    base /= 2;
                } else if cores >= 16 {
                    base = (base * 3) / 4;
                } else if cores <= 8 {
                    base = (base * 3) / 2;
                }
            }
            if gpu.supports_dynamic_caching {
                base = (base * 3) / 4;
            }
            base.clamp(65_536, 1_048_576)
        }
        MemoryArchitecture::Discrete => {
            let mut base: u64 = 1_048_576;
            if let Some(cores) = gpu.core_count.filter(|&c| c > 0) {
                if cores >= 64 {
                    base = 524_288;
                } else if cores >= 32 {
                    base = 786_432;
                }
            }
            base.clamp(524_288, 4_194_304)
        }
    };

    // Aggregate working-set budget comes from the shared/host memory pool when known,
    // never from single-buffer `gpu.max_buffer_bytes` (which bounds individual buffers
    // and staging rings, not multi-buffer graph totals).
    let mem_budget = match gpu.memory_architecture {
        MemoryArchitecture::Unified => gpu
            .unified_memory_bytes
            .filter(|&b| b > 0)
            .or(system_memory_bytes.filter(|&b| b > 0))
            .map(|m| m / 2),
        MemoryArchitecture::Software => system_memory_bytes.map(|m| m / 2),
        MemoryArchitecture::Discrete => None,
    }
    .filter(|&b| b > 0);

    (wg, storage_budget, crossover, zero_copy, mem_budget)
}

fn clamp_workgroup_2d(preferred: [u32; 2], max_size: [u32; 3], max_invocations: u32) -> [u32; 2] {
    let max_x = max_size[0].max(1);
    let max_y = max_size[1].max(1);
    let max_inv = max_invocations.clamp(1, MAX_TUNING_WORKGROUP_INVOCATIONS);
    let mut x = floor_pow2(preferred[0].min(max_x));
    let mut y = floor_pow2(preferred[1].min(max_y));
    while u64::from(x) * u64::from(y) > u64::from(max_inv) && (x > 1 || y > 1) {
        if x >= y && x > 1 {
            x /= 2;
        } else {
            y /= 2;
        }
    }
    [x, y]
}

#[inline]
const fn floor_pow2(v: u32) -> u32 {
    if v <= 1 {
        1
    } else {
        1u32 << (31 - v.leading_zeros())
    }
}

#[inline]
const fn default_cacheline_bytes() -> usize {
    if cfg!(all(target_arch = "aarch64", target_vendor = "apple")) {
        128
    } else {
        64
    }
}

#[inline]
const fn sanitize_cacheline(bytes: usize) -> usize {
    if bytes >= 16 && bytes <= 512 && bytes.is_power_of_two() {
        bytes
    } else {
        default_cacheline_bytes()
    }
}

#[cfg(any(target_os = "macos", test))]
const MAX_MACOS_PERFLEVELS: usize = 8;

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct MacOsArmHints {
    fp16: bool,
    dotprod: bool,
    i8mm: bool,
    sme: bool,
    crc: bool,
    sve2: bool,
}

#[cfg(any(target_os = "macos", test))]
#[inline]
fn parse_sysctl_flag(val: &str) -> bool {
    val.parse::<u64>().is_ok_and(|v| v > 0)
}

#[cfg(target_os = "macos")]
fn probe_macos_sysctl(fallback_logical: usize) -> (CpuTopology, MacOsArmHints) {
    const KEYS: &[&str] = &[
        "hw.cachelinesize",
        "hw.l1dcachesize",
        "hw.l2cachesize",
        "hw.memsize",
        "hw.logicalcpu",
        "hw.physicalcpu",
        "hw.nperflevels",
        "hw.perflevel0.name",
        "hw.perflevel0.logicalcpu",
        "hw.perflevel0.physicalcpu",
        "hw.perflevel0.l1dcachesize",
        "hw.perflevel0.l2cachesize",
        "hw.perflevel1.name",
        "hw.perflevel1.logicalcpu",
        "hw.perflevel1.physicalcpu",
        "hw.perflevel1.l1dcachesize",
        "hw.perflevel1.l2cachesize",
        "hw.perflevel2.name",
        "hw.perflevel2.logicalcpu",
        "hw.perflevel2.physicalcpu",
        "hw.perflevel2.l1dcachesize",
        "hw.perflevel2.l2cachesize",
        "hw.perflevel3.name",
        "hw.perflevel3.logicalcpu",
        "hw.perflevel3.physicalcpu",
        "hw.perflevel3.l1dcachesize",
        "hw.perflevel3.l2cachesize",
        "hw.perflevel4.name",
        "hw.perflevel4.logicalcpu",
        "hw.perflevel4.physicalcpu",
        "hw.perflevel4.l1dcachesize",
        "hw.perflevel4.l2cachesize",
        "hw.perflevel5.name",
        "hw.perflevel5.logicalcpu",
        "hw.perflevel5.physicalcpu",
        "hw.perflevel5.l1dcachesize",
        "hw.perflevel5.l2cachesize",
        "hw.perflevel6.name",
        "hw.perflevel6.logicalcpu",
        "hw.perflevel6.physicalcpu",
        "hw.perflevel6.l1dcachesize",
        "hw.perflevel6.l2cachesize",
        "hw.perflevel7.name",
        "hw.perflevel7.logicalcpu",
        "hw.perflevel7.physicalcpu",
        "hw.perflevel7.l1dcachesize",
        "hw.perflevel7.l2cachesize",
        "hw.optional.arm.FEAT_FP16",
        "hw.optional.arm.FEAT_DotProd",
        "hw.optional.arm.FEAT_I8MM",
        "hw.optional.arm.FEAT_SME",
        "hw.optional.arm.FEAT_SME2",
        "hw.optional.arm.FEAT_CRC32",
        "hw.optional.arm.FEAT_SVE2",
    ];
    let Ok(output) = std::process::Command::new("/usr/sbin/sysctl")
        .arg("-i")
        .args(KEYS)
        .output()
    else {
        return (
            CpuTopology::portable(fallback_logical),
            MacOsArmHints::default(),
        );
    };
    if !output.status.success() {
        return (
            CpuTopology::portable(fallback_logical),
            MacOsArmHints::default(),
        );
    }
    let text = String::from_utf8_lossy(&output.stdout);
    parse_macos_sysctl(&text, fallback_logical)
}

#[cfg(any(target_os = "macos", test))]
fn parse_macos_sysctl(output: &str, fallback_logical: usize) -> (CpuTopology, MacOsArmHints) {
    let mut logical: Option<usize> = None;
    let mut physical: Option<usize> = None;
    let mut nperflevels: Option<usize> = None;
    let mut cacheline: Option<usize> = None;
    let mut l1d: Option<u64> = None;
    let mut l2: Option<u64> = None;
    let mut memsize: Option<u64> = None;
    let mut perf_logical = [0usize; MAX_MACOS_PERFLEVELS];
    let mut perf_physical = [0usize; MAX_MACOS_PERFLEVELS];
    let mut perf_l1d = [None::<u64>; MAX_MACOS_PERFLEVELS];
    let mut perf_l2 = [None::<u64>; MAX_MACOS_PERFLEVELS];
    let mut perf_is_eff: [Option<bool>; MAX_MACOS_PERFLEVELS] = [None; MAX_MACOS_PERFLEVELS];
    let mut hints = MacOsArmHints::default();

    for line in output.lines() {
        let Some((raw_key, raw_val)) = line.split_once(':') else {
            continue;
        };
        let key = raw_key.trim();
        let val = raw_val.trim();
        match key {
            "hw.logicalcpu" => logical = val.parse::<usize>().ok().filter(|&v| v > 0),
            "hw.physicalcpu" => physical = val.parse::<usize>().ok().filter(|&v| v > 0),
            "hw.nperflevels" => nperflevels = val.parse::<usize>().ok().filter(|&v| v > 0),
            "hw.cachelinesize" => cacheline = val.parse::<usize>().ok(),
            "hw.l1dcachesize" => l1d = val.parse::<u64>().ok().filter(|&v| v > 0),
            "hw.l2cachesize" => l2 = val.parse::<u64>().ok().filter(|&v| v > 0),
            "hw.memsize" => memsize = val.parse::<u64>().ok().filter(|&v| v > 0),
            "hw.optional.arm.FEAT_FP16" => hints.fp16 |= parse_sysctl_flag(val),
            "hw.optional.arm.FEAT_DotProd" => hints.dotprod |= parse_sysctl_flag(val),
            "hw.optional.arm.FEAT_I8MM" => hints.i8mm |= parse_sysctl_flag(val),
            "hw.optional.arm.FEAT_SME" | "hw.optional.arm.FEAT_SME2" => {
                hints.sme |= parse_sysctl_flag(val);
            }
            "hw.optional.arm.FEAT_CRC32" => hints.crc |= parse_sysctl_flag(val),
            "hw.optional.arm.FEAT_SVE2" => hints.sve2 |= parse_sysctl_flag(val),
            _ => {
                if let Some(rest) = key.strip_prefix("hw.perflevel")
                    && let Some((idx_s, field)) = rest.split_once('.')
                    && let Ok(idx) = idx_s.parse::<usize>()
                    && idx < MAX_MACOS_PERFLEVELS
                {
                    match field {
                        "logicalcpu" => {
                            if let Ok(n) = val.parse::<usize>() {
                                perf_logical[idx] = n;
                            }
                        }
                        "physicalcpu" => {
                            if let Ok(n) = val.parse::<usize>() {
                                perf_physical[idx] = n;
                            }
                        }
                        "l1dcachesize" => {
                            perf_l1d[idx] = val.parse::<u64>().ok().filter(|&v| v > 0);
                        }
                        "l2cachesize" => {
                            perf_l2[idx] = val.parse::<u64>().ok().filter(|&v| v > 0);
                        }
                        "name" => {
                            let lower = val.to_ascii_lowercase();
                            if lower.contains("efficiency") {
                                perf_is_eff[idx] = Some(true);
                            } else if lower.contains("performance")
                                || lower.contains("super")
                                || lower.contains("prime")
                            {
                                perf_is_eff[idx] = Some(false);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let active_levels = nperflevels.map_or(MAX_MACOS_PERFLEVELS, |n| n.min(MAX_MACOS_PERFLEVELS));
    let mut p_cores = 0usize;
    let mut e_cores = 0usize;
    let mut p_l1d: Option<u64> = None;
    let mut p_l2: Option<u64> = None;
    for idx in 0..active_levels {
        let count = if perf_logical[idx] > 0 {
            perf_logical[idx]
        } else {
            perf_physical[idx]
        };
        if count == 0 {
            continue;
        }
        let is_eff = perf_is_eff[idx].unwrap_or(idx > 0);
        if is_eff {
            e_cores = e_cores.saturating_add(count);
        } else {
            p_cores = p_cores.saturating_add(count);
            if p_l1d.is_none() {
                p_l1d = perf_l1d[idx];
            }
            if p_l2.is_none() {
                p_l2 = perf_l2[idx];
            }
        }
    }

    let perf_sum = p_cores.saturating_add(e_cores);
    let logical_cores = logical
        .or_else(|| (perf_sum > 0).then_some(perf_sum))
        .unwrap_or(fallback_logical)
        .max(1);
    let physical_cores = physical.unwrap_or(logical_cores).clamp(1, logical_cores);
    let (performance_cores, efficiency_cores) = if p_cores > 0 && perf_sum == logical_cores {
        (p_cores, e_cores)
    } else if p_cores > 0 && p_cores <= logical_cores {
        (p_cores, logical_cores - p_cores)
    } else {
        (logical_cores, 0)
    };

    let topo = CpuTopology {
        logical_cores,
        physical_cores,
        performance_cores,
        efficiency_cores,
        cacheline_bytes: cacheline.map_or(default_cacheline_bytes(), sanitize_cacheline),
        l1d_cache_bytes: p_l1d.or(perf_l1d[0]).or(l1d),
        l2_cache_bytes: p_l2.or(perf_l2[0]).or(l2),
        system_memory_bytes: memsize,
    };
    (topo, hints)
}

#[cfg(target_os = "linux")]
fn probe_linux_topology(fallback_logical: usize) -> CpuTopology {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
    probe_linux_topology_from(
        std::path::Path::new("/sys/devices/system/cpu"),
        meminfo.as_deref(),
        fallback_logical,
    )
}

#[cfg(any(target_os = "linux", test))]
fn probe_linux_cpu_cache(
    cpu_root: &std::path::Path,
    cpu_id: u32,
) -> (Option<usize>, Option<u64>, Option<u64>) {
    use std::fs;
    let mut cacheline: Option<usize> = None;
    let mut l1d: Option<u64> = None;
    let mut l2: Option<u64> = None;
    for idx in 0..8 {
        let dir = cpu_root.join(format!("cpu{cpu_id}/cache/index{idx}"));
        let Ok(level_s) = fs::read_to_string(dir.join("level")) else {
            continue;
        };
        let level = level_s.trim();
        let kind = fs::read_to_string(dir.join("type")).ok();
        let kind_trim = kind.as_deref().map(str::trim);
        if level == "1" && matches!(kind_trim, Some("Data" | "Unified") | None) {
            if cacheline.is_none()
                && let Ok(cl) = fs::read_to_string(dir.join("coherency_line_size"))
            {
                cacheline = cl.trim().parse::<usize>().ok();
            }
            if l1d.is_none()
                && let Ok(sz) = fs::read_to_string(dir.join("size"))
            {
                l1d = parse_linux_cache_size(&sz);
            }
        } else if level == "2"
            && l2.is_none()
            && let Ok(sz) = fs::read_to_string(dir.join("size"))
        {
            l2 = parse_linux_cache_size(&sz);
        }
    }
    (cacheline, l1d, l2)
}

#[cfg(any(target_os = "linux", test))]
fn update_best_cpu(best: &mut Option<(u64, u32)>, score: u64, cpu_id: u32) {
    match *best {
        Some((prev_score, prev_id))
            if prev_score > score || (prev_score == score && prev_id <= cpu_id) => {}
        _ => *best = Some((score, cpu_id)),
    }
}

#[cfg(any(target_os = "linux", test))]
fn probe_linux_topology_from(
    cpu_root: &std::path::Path,
    meminfo: Option<&str>,
    fallback_logical: usize,
) -> CpuTopology {
    use std::collections::BTreeSet;
    use std::fs;

    const MAX_PROBED_CPUS: usize = 1024;
    let logical_cores = fallback_logical.max(1);

    let mut capacities = Vec::new();
    let mut max_freqs = Vec::new();
    let mut best_cap_cpu: Option<(u64, u32)> = None;
    let mut best_freq_cpu: Option<(u64, u32)> = None;
    let mut phys_ids: BTreeSet<(i64, i64)> = BTreeSet::new();
    let mut seen_cpus = 0usize;
    if let Ok(entries) = fs::read_dir(cpu_root) {
        for entry in entries.flatten() {
            if seen_cpus >= MAX_PROBED_CPUS {
                break;
            }
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Some(num_str) = name_str.strip_prefix("cpu") else {
                continue;
            };
            if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(cpu_id) = num_str.parse::<u32>() else {
                continue;
            };
            seen_cpus += 1;
            let p = entry.path();
            if let Ok(cap_s) = fs::read_to_string(p.join("cpu_capacity"))
                && let Ok(cap) = cap_s.trim().parse::<u64>()
                && cap > 0
            {
                capacities.push(cap);
                update_best_cpu(&mut best_cap_cpu, cap, cpu_id);
            }
            if let Ok(freq_s) = fs::read_to_string(p.join("cpufreq/cpuinfo_max_freq"))
                && let Ok(freq) = freq_s.trim().parse::<u64>()
                && freq > 0
            {
                max_freqs.push(freq);
                update_best_cpu(&mut best_freq_cpu, freq, cpu_id);
            }
            if let (Ok(pkg_s), Ok(core_s)) = (
                fs::read_to_string(p.join("topology/physical_package_id")),
                fs::read_to_string(p.join("topology/core_id")),
            ) && let (Ok(pkg), Ok(core)) =
                (pkg_s.trim().parse::<i64>(), core_s.trim().parse::<i64>())
            {
                phys_ids.insert((pkg, core));
            }
        }
    }

    // Prefer the highest-capacity (else highest max-frequency) CPU so hybrid ARM
    // big.LITTLE / Apple Silicon Linux hosts report P-core caches rather than an
    // E-core `cpu0`; only trust `cpu_capacity` over `cpuinfo_max_freq` when at
    // least two CPUs report distinct capacities (so a single or all-tied `1024`
    // cannot shadow `cpuinfo_max_freq`). Fall back to `cpu0` for any missing attribute.
    let has_distinct_capacities =
        capacities.len() >= 2 && capacities.iter().any(|&c| c != capacities[0]);
    let preferred_cpu = if has_distinct_capacities {
        best_cap_cpu
    } else {
        best_freq_cpu.or(best_cap_cpu)
    }
    .map_or(0, |(_, cpu_id)| cpu_id);
    let (mut cacheline, mut l1d, mut l2) = probe_linux_cpu_cache(cpu_root, preferred_cpu);
    if preferred_cpu != 0 && (cacheline.is_none() || l1d.is_none() || l2.is_none()) {
        let (fb_cl, fb_l1d, fb_l2) = probe_linux_cpu_cache(cpu_root, 0);
        cacheline = cacheline.or(fb_cl);
        l1d = l1d.or(fb_l1d);
        l2 = l2.or(fb_l2);
    }

    let (performance_cores, efficiency_cores) = if has_distinct_capacities {
        classify_core_capacities(&capacities, logical_cores)
    } else if max_freqs.len() >= 2 {
        classify_core_capacities(&max_freqs, logical_cores)
    } else {
        (logical_cores, 0)
    };

    let physical_cores = if phys_ids.is_empty() {
        logical_cores
    } else {
        phys_ids.len().clamp(1, logical_cores)
    };

    let system_memory_bytes = meminfo.and_then(parse_linux_memtotal_bytes);

    CpuTopology {
        logical_cores,
        physical_cores,
        performance_cores,
        efficiency_cores,
        cacheline_bytes: cacheline.map_or(default_cacheline_bytes(), sanitize_cacheline),
        l1d_cache_bytes: l1d,
        l2_cache_bytes: l2,
        system_memory_bytes,
    }
}

#[cfg(any(all(target_os = "linux", target_arch = "aarch64"), test))]
fn parse_linux_cpuinfo_has_feature(cpuinfo: &str, feature: &str) -> bool {
    for line in cpuinfo.lines() {
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("features")
            && val.split_ascii_whitespace().any(|tok| tok == feature)
        {
            return true;
        }
    }
    false
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_cache_size(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (num_s, mult) = match s.as_bytes().last().copied() {
        Some(b'K' | b'k') => (&s[..s.len() - 1], 1024u64),
        Some(b'M' | b'm') => (&s[..s.len() - 1], 1024u64 * 1024),
        Some(b'G' | b'g') => (&s[..s.len() - 1], 1024u64 * 1024 * 1024),
        _ => (s, 1u64),
    };
    num_s
        .trim()
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(mult))
        .filter(|&b| b > 0)
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_memtotal_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        if key.trim() != "MemTotal" {
            continue;
        }
        let mut parts = val.split_ascii_whitespace();
        let num = parts.next()?.parse::<u64>().ok()?;
        let mult = match parts.next() {
            Some("kB" | "KiB") => 1024u64,
            Some("mB" | "MB" | "MiB") => 1024u64 * 1024,
            None | Some("B") => 1u64,
            _ => return None,
        };
        return num.checked_mul(mult).filter(|&b| b > 0);
    }
    None
}

#[cfg(any(target_os = "linux", test))]
fn classify_core_capacities(capacities: &[u64], logical_cores: usize) -> (usize, usize) {
    let logical = logical_cores.max(1);
    let (Some(&min_c), Some(&max_c)) = (capacities.iter().min(), capacities.iter().max()) else {
        return (logical, 0);
    };
    if max_c == 0 || u128::from(min_c) * 100 >= u128::from(max_c) * 90 {
        return (logical, 0);
    }
    let threshold = u128::from(max_c) * 90;
    let p_raw = capacities
        .iter()
        .filter(|&&c| u128::from(c) * 100 >= threshold)
        .count();
    if p_raw == 0 || p_raw >= capacities.len() {
        return (logical, 0);
    }
    if capacities.len() == logical {
        (p_raw, logical - p_raw)
    } else {
        // Container/cgroup quota may expose fewer logical threads than host sysfs CPUs.
        let p = p_raw.clamp(1, logical);
        (p, logical - p)
    }
}

/// CPU workload scheduling class used to size worker counts on hybrid P+E
/// (and multi-tier Super+Performance+Efficiency) topologies such as Apple M1–M6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpuWorkloadKind {
    /// Synchronous tile/strip passes with a per-frame barrier (default).
    /// Prefers P-cores (including folded Super cores) when `>= 4` are present
    /// to avoid E-core tail-latency stragglers.
    #[default]
    LatencyBarrier,
    /// Dynamically work-stolen independent tasks (e.g. batch decode or
    /// fine-grained tile queues) that can usefully absorb both P- and E-cores.
    ThroughputWorkStealing,
    /// Low-priority background work (e.g. prefetch/thumbnailing): prefers
    /// E-cores when present so foreground P-cores remain uncongested.
    Background,
}

/// Capability-derived GPU execution tier (zero hardcoded chip-name tables).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuComputeTier {
    /// CPU-executed software fallback adapter (e.g. Mesa Lavapipe).
    Software,
    /// Separate device VRAM over an interconnect (e.g. PCIe discrete GPU).
    #[default]
    Discrete,
    /// Unified-memory GPU with statically partitioned threadgroup/register SRAM
    /// (e.g. Metal Apple7/Apple8 on M1–M2, or non-Apple integrated GPUs).
    UnifiedStatic,
    /// Unified-memory GPU with hardware dynamic register/threadgroup memory
    /// caching (e.g. Metal Apple9/Apple10+ on M3–M6).
    UnifiedDynamic,
}

/// Capability-derived GPU workgroup, tile, and staging/buffer sizing plan.
///
/// Computed from [`TuningProfile`] and optional [`GpuCapabilities`] without
/// altering [`TuningProfile`]'s struct layout (preserving `CpuBackend` size and
/// `0 B` `wasm32` overhead).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuBufferPlan {
    /// Derived GPU execution tier.
    pub tier: GpuComputeTier,
    /// Preferred 2D pointwise/general compute workgroup `[x, y]`, clamped to adapter limits.
    pub workgroup_2d: [u32; 2],
    /// Preferred horizontal 1D-stencil workgroup `[x, y]` (e.g. `[32, 8]` on
    /// 32-wide Apple SIMDgroups to reduce halo SRAM and raise occupancy).
    pub horiz_workgroup_2d: [u32; 2],
    /// Preferred square GPU processing tile edge in pixels (`64`, `128`, or `256`).
    pub tile_edge: u32,
    /// Per-workgroup shared/threadgroup memory budget in bytes (`16 KiB` static,
    /// up to `32 KiB` with dynamic caching, clamped to adapter limits).
    pub workgroup_storage_budget_bytes: u32,
    /// Recommended per-direction staging-ring capacity in bytes (compact fallback
    /// on zero-copy unified memory; larger batch buffer on discrete PCIe GPUs).
    pub staging_ring_bytes: u64,
    /// Recommended staging buffer alignment in bytes (power of two, `>= 4`;
    /// `16_384` for Apple Silicon 16 KiB VM pages, `4_096` for other unified GPUs,
    /// `256` for discrete, `64` for software).
    pub staging_alignment_bytes: u64,
    /// Recommended in-flight staging slot count (`1` for zero-copy/software,
    /// `2` for double-buffered staged transfers).
    pub staging_slots: u32,
    /// Optional recommended maximum in-flight GPU working-set budget in bytes.
    pub max_in_flight_bytes: Option<u64>,
    /// True when direct `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging is preferred.
    pub zero_copy_preferred: bool,
}

impl GpuCapabilities {
    /// Classify this adapter into a [`GpuComputeTier`] strictly from capabilities.
    #[inline]
    pub const fn compute_tier(&self) -> GpuComputeTier {
        match self.memory_architecture {
            MemoryArchitecture::Software => GpuComputeTier::Software,
            MemoryArchitecture::Discrete => GpuComputeTier::Discrete,
            MemoryArchitecture::Unified if self.supports_dynamic_caching => {
                GpuComputeTier::UnifiedDynamic
            }
            MemoryArchitecture::Unified => GpuComputeTier::UnifiedStatic,
        }
    }
}

impl TargetCapabilities {
    /// Recommend a bounded worker thread count for `kind` from probed P/E topology.
    pub fn preferred_threads_for(&self, kind: CpuWorkloadKind) -> usize {
        if cfg!(target_arch = "wasm32") {
            return 1;
        }
        let topo = &self.topology;
        let logical = topo.logical_cores.max(1);
        if !topo.is_hybrid() {
            return match kind {
                CpuWorkloadKind::LatencyBarrier | CpuWorkloadKind::ThroughputWorkStealing => {
                    logical
                }
                CpuWorkloadKind::Background => (logical / 4).clamp(1, logical),
            };
        }
        let p = topo.performance_cores.min(logical);
        let e = topo.efficiency_cores.min(logical.saturating_sub(p));
        match kind {
            CpuWorkloadKind::LatencyBarrier => {
                if p >= 4 {
                    p
                } else {
                    (p + e / 2).clamp(1, logical)
                }
            }
            CpuWorkloadKind::ThroughputWorkStealing => logical,
            CpuWorkloadKind::Background => e.clamp(1, logical),
        }
    }

    /// Derive a [`GpuBufferPlan`] from `self` via [`TuningProfile::for_capabilities`].
    #[inline]
    pub fn gpu_buffer_plan(&self) -> GpuBufferPlan {
        TuningProfile::for_capabilities(self).gpu_buffer_plan(self.gpu.as_ref())
    }

    /// Derive a 2D halo-tiled [`GpuTileSizing`] recommendation for large frames
    /// (e.g. 50+ MP RAW) from `self` and an optional adapter `max_texture_dimension_2d`.
    #[inline]
    pub fn gpu_tile_sizing(&self, max_texture_dim_2d: Option<u32>) -> GpuTileSizing {
        TuningProfile::for_capabilities(self).gpu_tile_sizing(self.gpu.as_ref(), max_texture_dim_2d)
    }
}

impl TuningProfile {
    /// Derive a modular [`GpuBufferPlan`] combining this profile's tuned budgets
    /// (including any [`TuningOverrides`]) with optional [`GpuCapabilities`].
    pub fn gpu_buffer_plan(&self, gpu: Option<&GpuCapabilities>) -> GpuBufferPlan {
        const MIB: u64 = 1024 * 1024;
        let (tier, is_apple, cores, max_wg_size, max_inv, max_storage, max_buf) = match gpu {
            Some(g) => (
                g.compute_tier(),
                g.is_apple_gpu,
                g.core_count,
                g.max_workgroup_size,
                g.max_workgroup_invocations,
                g.max_workgroup_storage_bytes.max(1),
                g.max_buffer_bytes.filter(|&b| b > 0),
            ),
            None => {
                let inferred = if self.zero_copy_preferred {
                    if self.gpu_workgroup_storage_budget_bytes > BASELINE_WORKGROUP_STORAGE_BYTES {
                        GpuComputeTier::UnifiedDynamic
                    } else {
                        GpuComputeTier::UnifiedStatic
                    }
                } else if self.gpu_crossover_pixels == u64::MAX {
                    GpuComputeTier::Software
                } else {
                    GpuComputeTier::Discrete
                };
                (
                    inferred,
                    false,
                    None,
                    [
                        MAX_TUNING_WORKGROUP_INVOCATIONS,
                        MAX_TUNING_WORKGROUP_INVOCATIONS,
                        64,
                    ],
                    MAX_TUNING_WORKGROUP_INVOCATIONS,
                    self.gpu_workgroup_storage_budget_bytes.max(1),
                    self.gpu_memory_budget_bytes,
                )
            }
        };

        let workgroup_2d = clamp_workgroup_2d(self.gpu_workgroup_2d, max_wg_size, max_inv);
        let pref_horiz = match tier {
            GpuComputeTier::Software => [8, 8],
            GpuComputeTier::UnifiedStatic | GpuComputeTier::UnifiedDynamic if is_apple => [32, 8],
            GpuComputeTier::UnifiedDynamic => [32, 8],
            GpuComputeTier::UnifiedStatic | GpuComputeTier::Discrete => [16, 16],
        };
        let horiz_workgroup_2d = clamp_workgroup_2d(pref_horiz, max_wg_size, max_inv);

        let zero_copy = self.zero_copy_preferred
            && matches!(
                tier,
                GpuComputeTier::UnifiedStatic | GpuComputeTier::UnifiedDynamic
            )
            && gpu.is_none_or(|g| g.supports_mappable_primary_buffers);
        let (tile_edge, align, slots, base_staging) = match tier {
            GpuComputeTier::Software => (64, 64u64, 1u32, MIB),
            GpuComputeTier::Discrete => (128, 256u64, 2u32, 32 * MIB),
            GpuComputeTier::UnifiedStatic => {
                let a = if is_apple { 16_384 } else { 4_096 };
                if zero_copy {
                    (128, a, 1, 2 * MIB)
                } else {
                    (128, a, 2, 16 * MIB)
                }
            }
            GpuComputeTier::UnifiedDynamic => {
                let a = if is_apple { 16_384 } else { 4_096 };
                let te = if cores.is_some_and(|c| c >= 16) {
                    256
                } else {
                    128
                };
                if zero_copy {
                    (te, a, 1, 4 * MIB)
                } else {
                    let ring = if cores.is_some_and(|c| c >= 32) {
                        32 * MIB
                    } else {
                        16 * MIB
                    };
                    (te, a, 2, ring)
                }
            }
        };

        // Keep aggregate `max_in_flight_bytes` decoupled from single-buffer `max_buf`
        // so multi-buffer graphs (e.g. 24-51 MP SmartRAW) are not rejected when each
        // individual buffer fits `max_buffer_bytes`.
        let max_in_flight_bytes = self.gpu_memory_budget_bytes.filter(|&b| b > 0);
        let single_buf_cap = match (max_in_flight_bytes, max_buf) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
        .filter(|&b| b > 0);

        // Keep each single-buffer staging direction to at most 1/4 of the single-buffer
        // / working-set cap (or at least `align`, clamped down on tiny synthetic budgets).
        let staging_ring_bytes = match single_buf_cap {
            Some(cap) => {
                let quarter = (cap / 4).max(4);
                let raw = base_staging.min(quarter);
                if raw >= align {
                    (raw / align) * align
                } else {
                    (raw / 4).max(1) * 4
                }
            }
            None => base_staging,
        };

        GpuBufferPlan {
            tier,
            workgroup_2d,
            horiz_workgroup_2d,
            tile_edge,
            workgroup_storage_budget_bytes: self
                .gpu_workgroup_storage_budget_bytes
                .max(1)
                .min(max_storage),
            staging_ring_bytes,
            staging_alignment_bytes: align,
            staging_slots: slots,
            max_in_flight_bytes,
            zero_copy_preferred: zero_copy,
        }
    }

    /// Derive a 2D halo-tiled [`GpuTileSizing`] recommendation from this profile,
    /// optional [`GpuCapabilities`], and an optional adapter `max_texture_dimension_2d`.
    pub fn gpu_tile_sizing(
        &self,
        gpu: Option<&GpuCapabilities>,
        max_texture_dim_2d: Option<u32>,
    ) -> GpuTileSizing {
        let plan = self.gpu_buffer_plan(gpu);
        let max_buf = gpu.and_then(|g| g.max_buffer_bytes).filter(|&b| b > 0);
        plan.tile_sizing_2d(max_texture_dim_2d, max_buf)
    }
}

/// Capability-derived 2D macro-tile and workgroup sizing recommendation for
/// halo-overlapped GPU execution of large (e.g. 50+ MP) frames.
///
/// Computed from [`GpuBufferPlan`] without modifying [`TuningProfile`],
/// [`GpuCapabilities`], or [`GpuBufferPlan`] struct layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTileSizing {
    /// Preferred square inner (non-halo) macro-tile edge in pixels (`>= 1`).
    pub preferred_inner_edge: u32,
    /// Optional upper bound on padded (`inner + 2 * halo`) tile edge in pixels.
    pub max_padded_edge: Option<u32>,
    /// Preferred 2D pointwise/general compute workgroup `[x, y]`.
    pub workgroup_2d: [u32; 2],
    /// Optional upper bound on per-tile GPU VRAM working set in bytes.
    pub max_tile_vram_bytes: Option<u64>,
}

impl GpuBufferPlan {
    /// Compute a 2D macro-tile sizing recommendation respecting this plan's
    /// compute tier, workgroup size, `max_in_flight_bytes`, and optional
    /// adapter `max_texture_dimension_2d` / single-buffer byte limits.
    #[must_use]
    pub fn tile_sizing_2d(
        &self,
        max_texture_dim_2d: Option<u32>,
        max_single_buffer_bytes: Option<u64>,
    ) -> GpuTileSizing {
        let base_edge: u32 = match self.tier {
            GpuComputeTier::Software => self.tile_edge.saturating_mul(16).clamp(256, 1024),
            GpuComputeTier::Discrete | GpuComputeTier::UnifiedStatic => {
                self.tile_edge.saturating_mul(16).clamp(512, 2048)
            }
            GpuComputeTier::UnifiedDynamic => self.tile_edge.saturating_mul(12).clamp(1024, 3072),
        };
        let tex_cap = max_texture_dim_2d.filter(|&d| d > 0);
        let mut edge = base_edge;
        if let Some(d) = tex_cap {
            edge = edge.min(d);
        }
        // Leave headroom for RGBA f32 (16 B/px) inside a single storage buffer.
        if let Some(buf_cap) = max_single_buffer_bytes.filter(|&b| b > 0) {
            let max_px = (buf_cap / 16).max(1);
            let sq = u32::try_from(max_px.isqrt()).unwrap_or(u32::MAX).max(1);
            edge = edge.min(sq);
        }
        // Leave headroom for a typical multi-buffer SmartRAW tile (~64 B/px).
        if let Some(vram_cap) = self.max_in_flight_bytes.filter(|&b| b > 0) {
            let max_px = (vram_cap / 64).max(1);
            let sq = u32::try_from(max_px.isqrt()).unwrap_or(u32::MAX).max(1);
            edge = edge.min(sq);
        }
        let align = self.workgroup_2d[0].max(self.workgroup_2d[1]).max(1);
        if edge >= align {
            edge = (edge / align) * align;
        }
        GpuTileSizing {
            preferred_inner_edge: edge.max(1),
            max_padded_edge: tex_cap,
            workgroup_2d: self.workgroup_2d,
            max_tile_vram_bytes: self.max_in_flight_bytes.filter(|&b| b > 0),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TargetCapabilities {
    /// Return a deterministic, strictly ascending `1..=logical_cores` thread-scaling
    /// ladder for benchmarking homogeneous and hybrid (P/E or Super+P+E) topologies.
    ///
    /// Always includes powers of two up to `logical_cores`, the folded P-core count
    /// (on hybrid CPUs), [`CpuWorkloadKind::LatencyBarrier`]'s preferred thread count,
    /// and `logical_cores` itself (deduplicated).
    #[must_use]
    pub fn thread_scaling_ladder(&self) -> Vec<usize> {
        let logical = self.topology.logical_cores.max(1);
        let mut ladder = Vec::with_capacity(12);
        let mut t = 1usize;
        while t <= logical {
            ladder.push(t);
            let Some(next) = t.checked_mul(2) else {
                break;
            };
            t = next;
        }
        if self.topology.is_hybrid() {
            let p = self.topology.performance_cores.clamp(1, logical);
            ladder.push(p);
        }
        ladder.push(
            self.preferred_threads_for(CpuWorkloadKind::LatencyBarrier)
                .clamp(1, logical),
        );
        ladder.push(logical);
        ladder.sort_unstable();
        ladder.dedup();
        ladder
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl SimulationTarget {
    /// Apple Silicon M-series generation number (`1..=6`) for this offline preset.
    #[must_use]
    #[inline]
    pub const fn generation(self) -> u8 {
        match self {
            Self::M1 | Self::M1Pro | Self::M1Max | Self::M1Ultra => 1,
            Self::M2 | Self::M2Pro | Self::M2Max30Core | Self::M2Max38Core | Self::M2Ultra => 2,
            Self::M3 | Self::M3Pro | Self::M3Max | Self::M3Ultra => 3,
            Self::M4 | Self::M4Pro | Self::M4Max => 4,
            Self::M5 | Self::M5Pro | Self::M5Max | Self::M5Ultra => 5,
            Self::M6 | Self::M6MaxPlaceholder => 6,
        }
    }

    /// Match a macOS `machdep.cpu.brand_string` (e.g. `"Apple M6"`, `"Apple M2 Max"`)
    /// to the closest offline [`SimulationTarget`] preset using strict ASCII token
    /// boundaries (so `"Apple M10"` is parsed as generation `10`, never `"Apple M1"`).
    ///
    /// Strictly for offline roofline preset selection (e.g. `scripts/bench_apple_silicon.sh`);
    /// **never** consulted by [`TargetCapabilities::detect`]. Unmodeled higher tiers and
    /// future M6+ generations map to the closest same-class M-series preset (`M4 Ultra` ->
    /// `M4Max`, `M6 Pro/Max/Ultra` and `M7+ Pro/Max/Ultra` -> `M6MaxPlaceholder`, `M7+`
    /// base -> `M6`). Returns `None` for non-Apple, non-M-series, or malformed strings.
    #[must_use]
    pub fn match_apple_brand(brand: &str, gpu_cores: Option<u32>) -> Option<Self> {
        let lower = brand.to_ascii_lowercase();
        let tokens: Vec<&str> = lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();
        for (i, &tok) in tokens.iter().enumerate() {
            if tok != "apple" {
                continue;
            }
            let Some(&model) = tokens.get(i + 1) else {
                continue;
            };
            let Some(digits) = model.strip_prefix('m') else {
                continue;
            };
            if digits.is_empty()
                || digits.starts_with('0')
                || !digits.bytes().all(|b| b.is_ascii_digit())
            {
                continue;
            }
            let Ok(gen_num) = digits.parse::<u32>() else {
                continue;
            };
            let tier = tokens.get(i + 2).copied().unwrap_or("");
            let matched = match (gen_num, tier) {
                (1, "ultra") => Self::M1Ultra,
                (1, "max") => Self::M1Max,
                (1, "pro") => Self::M1Pro,
                (1, _) => Self::M1,
                (2, "ultra") => Self::M2Ultra,
                (2, "max") if gpu_cores == Some(30) => Self::M2Max30Core,
                (2, "max") => Self::M2Max38Core,
                (2, "pro") => Self::M2Pro,
                (2, _) => Self::M2,
                (3, "ultra") => Self::M3Ultra,
                (3, "max") => Self::M3Max,
                (3, "pro") => Self::M3Pro,
                (3, _) => Self::M3,
                (4, "max" | "ultra") => Self::M4Max,
                (4, "pro") => Self::M4Pro,
                (4, _) => Self::M4,
                (5, "ultra") => Self::M5Ultra,
                (5, "max") => Self::M5Max,
                (5, "pro") => Self::M5Pro,
                (5, _) => Self::M5,
                (6.., "pro" | "max" | "ultra") => Self::M6MaxPlaceholder,
                (6.., _) => Self::M6,
                (0, _) => continue,
            };
            return Some(matched);
        }
        None
    }
}

/// Apple Silicon Metal GPU feature family (`MTLGPUFamilyApple7`–`Apple10`)
/// used to describe threadgroup, SIMDgroup, dynamic-caching, and MSL
/// readiness when `wgpu` cannot report them directly from `AdapterInfo`.
///
/// Appended at EOF under `#[cfg(not(target_arch = "wasm32"))]` to preserve
/// `wasm32` line numbers and zero-byte overhead.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalGpuFamily {
    /// Apple7 (M1 family): 32-wide SIMDgroup, static 32 KiB threadgroup SRAM, MSL 2.3.
    Apple7,
    /// Apple8 (M2 family): 32-wide SIMDgroup, static 32 KiB threadgroup SRAM, MSL 3.0.
    Apple8,
    /// Apple9 (M3/M4 families): hardware dynamic register/threadgroup caching, MSL 3.1.
    Apple9,
    /// Apple10 (M5/M6+ families): dynamic caching + next-gen unified GPU, MSL 3.2.
    Apple10,
}

#[cfg(not(target_arch = "wasm32"))]
impl MetalGpuFamily {
    /// Map an Apple Silicon M-series generation (`1..`) to its Metal GPU family
    /// (`0` returns `None`; generations `>= 5` map to [`Self::Apple10`]).
    #[must_use]
    #[inline]
    pub const fn from_generation(generation: u8) -> Option<Self> {
        match generation {
            0 => None,
            1 => Some(Self::Apple7),
            2 => Some(Self::Apple8),
            3 | 4 => Some(Self::Apple9),
            5.. => Some(Self::Apple10),
        }
    }

    /// Canonical lowercase identifier (`"apple7"`..`"apple10"`).
    #[must_use]
    #[inline]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Apple7 => "apple7",
            Self::Apple8 => "apple8",
            Self::Apple9 => "apple9",
            Self::Apple10 => "apple10",
        }
    }

    /// True when the family provides hardware dynamic register/threadgroup caching.
    #[must_use]
    #[inline]
    pub const fn supports_dynamic_caching(self) -> bool {
        matches!(self, Self::Apple9 | Self::Apple10)
    }

    /// Hardware SIMDgroup lane width (`32` across all Apple Silicon GPU families).
    #[must_use]
    #[inline]
    pub const fn simdgroup_width(self) -> u32 {
        32
    }

    /// Hardware per-threadgroup shared-memory ceiling in bytes (`32 KiB`).
    #[must_use]
    #[inline]
    pub const fn max_threadgroup_memory_bytes(self) -> u32 {
        32_768
    }

    /// Recommended per-threadgroup shared-memory budget in bytes (`16 KiB` on
    /// statically partitioned Apple7/8 for occupancy, `32 KiB` on Apple9/10).
    #[must_use]
    #[inline]
    pub const fn recommended_threadgroup_memory_bytes(self) -> u32 {
        if self.supports_dynamic_caching() {
            32_768
        } else {
            BASELINE_WORKGROUP_STORAGE_BYTES
        }
    }

    /// Baseline Metal Shading Language `(major, minor)` version for this family.
    #[must_use]
    #[inline]
    pub const fn msl_version(self) -> (u8, u8) {
        match self {
            Self::Apple7 => (2, 3),
            Self::Apple8 => (3, 0),
            Self::Apple9 => (3, 1),
            Self::Apple10 => (3, 2),
        }
    }

    /// Preferred 2D threadgroup `[x, y]` for pointwise/fused compute shaders.
    #[must_use]
    #[inline]
    pub const fn preferred_pointwise_workgroup_2d(self) -> [u32; 2] {
        if self.supports_dynamic_caching() {
            [32, 16]
        } else {
            [16, 16]
        }
    }

    /// Preferred 2D threadgroup `[x, y]` for horizontal separable stencil passes
    /// (aligned to one 32-wide Apple SIMDgroup per row).
    #[must_use]
    #[inline]
    pub const fn preferred_horiz_workgroup_2d(self) -> [u32; 2] {
        [32, 8]
    }

    /// Preferred 2D threadgroup `[x, y]` for 2D-gather geometry warp shaders
    /// (square `[16, 16]` for isotropic cache locality under rotation/keystone).
    #[must_use]
    #[inline]
    pub const fn preferred_geometry_workgroup_2d(self) -> [u32; 2] {
        [16, 16]
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl SimulationTarget {
    /// Metal GPU feature family corresponding to this Apple Silicon preset.
    #[must_use]
    #[inline]
    pub const fn metal_family(self) -> MetalGpuFamily {
        match self.generation() {
            1 => MetalGpuFamily::Apple7,
            2 => MetalGpuFamily::Apple8,
            3 | 4 => MetalGpuFamily::Apple9,
            _ => MetalGpuFamily::Apple10,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl GpuCapabilities {
    /// Annotate this descriptor with a known Apple Silicon [`MetalGpuFamily`],
    /// setting `is_apple_gpu = true` and `supports_dynamic_caching` accordingly.
    #[must_use]
    #[inline]
    pub const fn with_metal_family(mut self, family: MetalGpuFamily) -> Self {
        self.is_apple_gpu = true;
        self.supports_dynamic_caching = family.supports_dynamic_caching();
        self
    }

    /// Annotate this descriptor with the host unified-memory pool size in bytes
    /// (`0` clears the field to `None`).
    #[must_use]
    #[inline]
    pub const fn with_unified_memory(mut self, bytes: u64) -> Self {
        self.unified_memory_bytes = if bytes > 0 { Some(bytes) } else { None };
        self
    }
}

/// Complete capability-derived GPU threadgroup and macro-tile dispatch profile
/// covering pointwise, horizontal-stencil, and 2D-gather geometry shaders.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDispatchProfile {
    /// Derived GPU execution tier.
    pub tier: GpuComputeTier,
    /// Clamped 2D threadgroup `[x, y]` for pointwise/fused and display-export shaders.
    pub pointwise_workgroup_2d: [u32; 2],
    /// Clamped 2D threadgroup `[x, y]` for horizontal separable style/blur passes.
    pub horiz_workgroup_2d: [u32; 2],
    /// Clamped 2D threadgroup `[x, y]` for 2D-gather geometry warp shaders.
    pub geometry_workgroup_2d: [u32; 2],
    /// Per-threadgroup shared-memory budget in bytes.
    pub workgroup_storage_budget_bytes: u32,
    /// Recommended staging/workspace buffer alignment in bytes (e.g. `16_384` on Apple Silicon).
    pub staging_alignment_bytes: u64,
    /// Optional recommended maximum in-flight GPU working-set budget in bytes.
    pub max_in_flight_bytes: Option<u64>,
    /// True when direct `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging is preferred.
    pub zero_copy_preferred: bool,
    /// True when targeting a unified-memory GPU with dynamic threadgroup caching.
    pub unified_dynamic: bool,
    /// Default 2D macro-tile sizing recommendation.
    pub tile_sizing: GpuTileSizing,
}

#[cfg(not(target_arch = "wasm32"))]
impl GpuBufferPlan {
    /// Preferred square-biased 2D threadgroup `[x, y]` for 2D-gather geometry
    /// warp shaders (clamped to adapter limits and `self.workgroup_2d` on compact
    /// overrides so rotated/keystone 6×6 Lanczos3 gathers stay cache-coherent).
    #[must_use]
    pub fn geometry_workgroup_2d(&self, gpu: Option<&GpuCapabilities>) -> [u32; 2] {
        let pref = match self.tier {
            GpuComputeTier::Software => [8, 8],
            GpuComputeTier::Discrete
            | GpuComputeTier::UnifiedStatic
            | GpuComputeTier::UnifiedDynamic => [16, 16],
        };
        let (max_sz, max_inv) = match gpu {
            Some(g) => (g.max_workgroup_size, g.max_workgroup_invocations),
            None => (
                [
                    MAX_TUNING_WORKGROUP_INVOCATIONS,
                    MAX_TUNING_WORKGROUP_INVOCATIONS,
                    64,
                ],
                MAX_TUNING_WORKGROUP_INVOCATIONS,
            ),
        };
        let pw_inv = self.workgroup_2d[0]
            .saturating_mul(self.workgroup_2d[1])
            .max(1);
        clamp_workgroup_2d(pref, max_sz, max_inv.min(pw_inv.max(64)))
    }

    /// Compute a halo- and footprint-aware 2D macro-tile sizing recommendation
    /// ensuring `preferred_inner_edge + 2 * halo` fits within `max_texture_dim_2d`,
    /// `max_single_buffer_bytes` (`16 B/px`), and `max_in_flight_bytes`
    /// (`bytes_per_px`, floored to `RGBA_F32_BYTES = 16`).
    #[must_use]
    pub fn tile_sizing_for_halo(
        &self,
        halo: u32,
        bytes_per_px: u64,
        max_texture_dim_2d: Option<u32>,
        max_single_buffer_bytes: Option<u64>,
    ) -> GpuTileSizing {
        let base_edge: u32 = match self.tier {
            GpuComputeTier::Software => self.tile_edge.saturating_mul(16).clamp(256, 1024),
            GpuComputeTier::Discrete | GpuComputeTier::UnifiedStatic => {
                self.tile_edge.saturating_mul(16).clamp(512, 2048)
            }
            GpuComputeTier::UnifiedDynamic => self.tile_edge.saturating_mul(12).clamp(1024, 3072),
        };
        let tex_cap = max_texture_dim_2d.filter(|&d| d > 0);
        let mut padded_cap = u32::MAX;
        if let Some(d) = tex_cap {
            padded_cap = padded_cap.min(d);
        }
        if let Some(buf_cap) = max_single_buffer_bytes.filter(|&b| b > 0) {
            let max_px = (buf_cap / 16).max(1);
            let sq = u32::try_from(max_px.isqrt()).unwrap_or(u32::MAX).max(1);
            padded_cap = padded_cap.min(sq);
        }
        let bpp = bytes_per_px.max(RGBA_F32_BYTES as u64);
        if let Some(vram_cap) = self.max_in_flight_bytes.filter(|&b| b > 0) {
            let max_px = (vram_cap / bpp).max(1);
            let sq = u32::try_from(max_px.isqrt()).unwrap_or(u32::MAX).max(1);
            padded_cap = padded_cap.min(sq);
        }
        let two_halo = halo.saturating_mul(2);
        let inner_cap = padded_cap.saturating_sub(two_halo).max(1);
        let mut edge = base_edge.min(inner_cap);
        let align = self.workgroup_2d[0].max(self.workgroup_2d[1]).max(1);
        if edge >= align {
            edge = (edge / align) * align;
        }
        GpuTileSizing {
            preferred_inner_edge: edge.max(1),
            max_padded_edge: tex_cap,
            workgroup_2d: self.workgroup_2d,
            max_tile_vram_bytes: self.max_in_flight_bytes.filter(|&b| b > 0),
        }
    }

    /// Build a complete [`GpuDispatchProfile`] from this buffer plan, optional
    /// [`GpuCapabilities`], and optional adapter `max_texture_dimension_2d`.
    #[must_use]
    pub fn dispatch_profile(
        &self,
        gpu: Option<&GpuCapabilities>,
        max_texture_dim_2d: Option<u32>,
    ) -> GpuDispatchProfile {
        let max_buf = gpu.and_then(|g| g.max_buffer_bytes).filter(|&b| b > 0);
        GpuDispatchProfile {
            tier: self.tier,
            pointwise_workgroup_2d: self.workgroup_2d,
            horiz_workgroup_2d: self.horiz_workgroup_2d,
            geometry_workgroup_2d: self.geometry_workgroup_2d(gpu),
            workgroup_storage_budget_bytes: self.workgroup_storage_budget_bytes,
            staging_alignment_bytes: self.staging_alignment_bytes,
            max_in_flight_bytes: self.max_in_flight_bytes,
            zero_copy_preferred: self.zero_copy_preferred,
            unified_dynamic: self.tier == GpuComputeTier::UnifiedDynamic,
            tile_sizing: self.tile_sizing_2d(max_texture_dim_2d, max_buf),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TuningProfile {
    /// Derive a [`GpuDispatchProfile`] from this profile, optional
    /// [`GpuCapabilities`], and optional adapter `max_texture_dimension_2d`.
    #[must_use]
    pub fn gpu_dispatch_profile(
        &self,
        gpu: Option<&GpuCapabilities>,
        max_texture_dim_2d: Option<u32>,
    ) -> GpuDispatchProfile {
        self.gpu_buffer_plan(gpu)
            .dispatch_profile(gpu, max_texture_dim_2d)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TargetCapabilities {
    /// Derive a [`GpuDispatchProfile`] from `self` and an optional adapter
    /// `max_texture_dimension_2d`.
    #[must_use]
    pub fn gpu_dispatch_profile(&self, max_texture_dim_2d: Option<u32>) -> GpuDispatchProfile {
        TuningProfile::for_capabilities(self)
            .gpu_dispatch_profile(self.gpu.as_ref(), max_texture_dim_2d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_detect_produces_valid_profile() {
        let caps = TargetCapabilities::detect();
        assert_eq!(caps.cpu, CpuCapabilities::detect());
        assert!(caps.topology.logical_cores >= 1);
        assert!(caps.topology.physical_cores >= 1);
        assert!(caps.topology.performance_cores >= 1);
        assert_eq!(
            caps.topology.performance_cores + caps.topology.efficiency_cores,
            caps.topology.logical_cores
        );
        assert!(caps.topology.cacheline_bytes.is_power_of_two());
        let profile = TuningProfile::for_capabilities(&caps);
        profile.validate().unwrap();
        assert_eq!(profile.gpu_crossover_pixels, u64::MAX);
        assert!(!profile.should_prefer_gpu(u64::MAX));
        assert!(!profile.zero_copy_preferred);
    }

    #[test]
    fn macos_sysctl_parser_handles_hybrid_and_multi_tier_without_chip_tables() {
        let sample = "\
hw.cachelinesize: 128
hw.l1dcachesize: 65536
hw.l2cachesize: 4194304
hw.memsize: 68719476736
hw.logicalcpu: 18
hw.physicalcpu: 18
hw.perflevel0.name: Super
hw.perflevel0.logicalcpu: 6
hw.perflevel0.l1dcachesize: 131072
hw.perflevel0.l2cachesize: 16777216
hw.perflevel1.name: Performance
hw.perflevel1.logicalcpu: 6
hw.perflevel2.name: Efficiency
hw.perflevel2.logicalcpu: 6
hw.optional.arm.FEAT_FP16: 1
hw.optional.arm.FEAT_DotProd: 1
hw.optional.arm.FEAT_I8MM: 1
hw.optional.arm.FEAT_SME: 1
";
        let (topo, hints) = parse_macos_sysctl(sample, 1);
        assert_eq!(topo.logical_cores, 18);
        assert_eq!(topo.performance_cores, 12);
        assert_eq!(topo.efficiency_cores, 6);
        assert!(topo.is_hybrid());
        assert_eq!(topo.cacheline_bytes, 128);
        assert_eq!(topo.l1d_cache_bytes, Some(131_072));
        assert_eq!(topo.l2_cache_bytes, Some(16_777_216));
        assert_eq!(topo.system_memory_bytes, Some(68_719_476_736));
        assert!(hints.fp16 && hints.dotprod && hints.i8mm && hints.sme);

        // Empty/malformed sysctl output falls back safely.
        let (fb, fb_hints) = parse_macos_sysctl("garbage\nhw.cachelinesize: 99\n", 4);
        assert_eq!(fb.logical_cores, 4);
        assert_eq!(fb.performance_cores, 4);
        assert_eq!(fb.efficiency_cores, 0);
        assert_eq!(fb.cacheline_bytes, default_cacheline_bytes());
        assert_eq!(fb_hints, MacOsArmHints::default());
    }

    #[test]
    fn linux_parsers_handle_features_cache_mem_and_hybrid_capacities() {
        let cpuinfo = "processor\t: 0\nFeatures\t: fp asimd asimdhp asimddp i8mm sme crc32\n";
        assert!(parse_linux_cpuinfo_has_feature(cpuinfo, "sme"));
        assert!(!parse_linux_cpuinfo_has_feature(cpuinfo, "sme2"));
        assert_eq!(parse_linux_cache_size("128K\n"), Some(131_072));
        assert_eq!(parse_linux_cache_size("16M"), Some(16 * 1024 * 1024));
        assert_eq!(parse_linux_cache_size("0K"), None);
        assert_eq!(parse_linux_cache_size("bad"), None);
        assert_eq!(
            parse_linux_memtotal_bytes("MemTotal:       33554432 kB\n"),
            Some(32 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            classify_core_capacities(&[1024, 1024, 1024, 1024, 512, 512, 512, 512], 8),
            (4, 4)
        );
        assert_eq!(
            classify_core_capacities(&[1024, 1000, 1024, 1000], 4),
            (4, 0)
        );
        assert_eq!(
            classify_core_capacities(&[1024, 1024, 1024, 1024, 400, 400], 2),
            (2, 0)
        );
    }

    #[test]
    fn tuning_profile_scales_across_unified_discrete_software_and_overrides() {
        let arm_isa = CpuIsaFeatures {
            neon: true,
            fp16: true,
            dotprod: true,
            i8mm: true,
            sme: true,
            crc: true,
            ..CpuIsaFeatures::default()
        };
        let base_caps = TargetCapabilities {
            cpu: arm_isa.to_cpu_capabilities(),
            isa: arm_isa,
            topology: CpuTopology {
                logical_cores: 14,
                physical_cores: 14,
                performance_cores: 10,
                efficiency_cores: 4,
                cacheline_bytes: 128,
                l1d_cache_bytes: Some(128 * 1024),
                l2_cache_bytes: Some(16 * 1024 * 1024),
                system_memory_bytes: Some(32 * 1024 * 1024 * 1024),
            },
            gpu: None,
        };

        let dyn_gpu = GpuCapabilities {
            memory_architecture: MemoryArchitecture::Unified,
            is_apple_gpu: true,
            supports_dynamic_caching: true,
            supports_mappable_primary_buffers: true,
            supports_timestamp_query: true,
            max_workgroup_size: [1024, 1024, 1024],
            max_workgroup_invocations: 1024,
            max_workgroup_storage_bytes: 32_768,
            core_count: Some(40),
            unified_memory_bytes: Some(32 * 1024 * 1024 * 1024),
            max_buffer_bytes: Some(24 * 1024 * 1024 * 1024),
            max_storage_buffer_binding_size: None,
        };
        let p_dyn = TuningProfile::for_capabilities(&base_caps.with_gpu(dyn_gpu));
        p_dyn.validate().unwrap();
        assert_eq!(p_dyn.tile_edge, 128);
        assert_eq!(p_dyn.strip_height, 128);
        assert_eq!(p_dyn.l1_block_elems, 4096);
        assert_eq!(p_dyn.preferred_cpu_threads, 10);
        assert_eq!(p_dyn.gpu_workgroup_2d, [32, 16]);
        assert_eq!(p_dyn.gpu_workgroup_storage_budget_bytes, 32_768);
        assert!(p_dyn.zero_copy_preferred);
        assert_eq!(p_dyn.gpu_memory_budget_bytes, Some(16 * 1024 * 1024 * 1024));

        // Older unified GPU without dynamic caching and fewer cores gets [16, 16] & higher crossover.
        let entry_gpu = GpuCapabilities {
            supports_dynamic_caching: false,
            core_count: Some(8),
            ..dyn_gpu
        };
        let p_entry = TuningProfile::for_capabilities(&base_caps.with_gpu(entry_gpu));
        assert_eq!(p_entry.gpu_workgroup_2d, [16, 16]);
        assert_eq!(p_entry.gpu_workgroup_storage_budget_bytes, 16_384);
        assert!(p_dyn.gpu_crossover_pixels < p_entry.gpu_crossover_pixels);

        // Discrete GPU disables zero-copy and has higher crossover than unified.
        let p_disc = TuningProfile::for_capabilities(&base_caps.with_gpu(GpuCapabilities {
            memory_architecture: MemoryArchitecture::Discrete,
            supports_mappable_primary_buffers: true,
            ..GpuCapabilities::default()
        }));
        assert!(!p_disc.zero_copy_preferred);
        assert!(p_disc.gpu_crossover_pixels > p_entry.gpu_crossover_pixels);

        // Software fallback disables GPU offload.
        let p_sw = TuningProfile::for_capabilities(&base_caps.with_gpu(GpuCapabilities {
            memory_architecture: MemoryArchitecture::Software,
            max_workgroup_size: [16, 4, 1],
            max_workgroup_invocations: 32,
            ..GpuCapabilities::default()
        }));
        assert_eq!(p_sw.gpu_crossover_pixels, u64::MAX);
        assert_eq!(p_sw.gpu_workgroup_2d, [8, 4]);

        // Explicit overrides validate strictly.
        let custom = p_dyn
            .with_overrides(TuningOverrides {
                tile_edge: Some(64),
                l1_block_elems: Some(2048),
                ..TuningOverrides::default()
            })
            .unwrap();
        assert_eq!(custom.tile_edge, 64);
        assert_eq!(custom.l1_block_elems, 2048);
        assert!(
            p_dyn
                .with_overrides(TuningOverrides {
                    gpu_workgroup_2d: Some([0, 16]),
                    ..TuningOverrides::default()
                })
                .is_err()
        );
        assert!(
            p_dyn
                .with_overrides(TuningOverrides {
                    preferred_cpu_threads: Some(0),
                    ..TuningOverrides::default()
                })
                .is_err()
        );

        // CpuBackend & TileKernelConfig wiring preserves CpuBackend::new() defaults.
        let default_be = crate::CpuBackend::new();
        assert_eq!(
            default_be.tuning_profile(),
            &TuningProfile::portable_default()
        );
        assert_eq!(default_be.config, crate::TileKernelConfig::default());
        let tuned_be = crate::CpuBackend::from_capabilities(&base_caps);
        assert_eq!(tuned_be.tuning_profile().tile_edge, 128);
        assert_eq!(tuned_be.config.transition_cutoff, 6);
        let overridden_be = tuned_be.with_tuning_profile(custom).unwrap();
        assert_eq!(overridden_be.tuning_profile().l1_block_elems, 2048);
        assert_eq!(
            crate::TileKernelConfig::from_profile(&custom).transition_cutoff,
            8
        );
        #[cfg(feature = "parallel")]
        {
            use crate::TileExecutor;
            let two = custom
                .with_overrides(TuningOverrides {
                    preferred_cpu_threads: Some(2),
                    ..TuningOverrides::default()
                })
                .unwrap();
            let exec = crate::RayonExecutor::from_profile(&two).unwrap();
            assert_eq!(exec.max_workers(), 2);
        }
    }

    #[test]
    fn linux_cache_probe_prefers_highest_capacity_or_freq_p_core() {
        use std::fs;
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let guard = TempDirGuard(
            std::env::temp_dir().join(format!("libimg-hal-sysfs-test-{}", std::process::id())),
        );
        let root = &guard.0;
        let _ = fs::remove_dir_all(root);
        let write_cache = |cpu: u32, l1d: &str, l2: Option<&str>, cl: &str| {
            let d0 = root.join(format!("cpu{cpu}/cache/index0"));
            fs::create_dir_all(&d0).unwrap();
            fs::write(d0.join("level"), "1\n").unwrap();
            fs::write(d0.join("type"), "Data\n").unwrap();
            fs::write(d0.join("size"), format!("{l1d}\n")).unwrap();
            fs::write(d0.join("coherency_line_size"), format!("{cl}\n")).unwrap();
            if let Some(l2_s) = l2 {
                let d2 = root.join(format!("cpu{cpu}/cache/index2"));
                fs::create_dir_all(&d2).unwrap();
                fs::write(d2.join("level"), "2\n").unwrap();
                fs::write(d2.join("type"), "Unified\n").unwrap();
                fs::write(d2.join("size"), format!("{l2_s}\n")).unwrap();
            }
        };

        // cpu0 is an E-core (64K L1D, 4M L2), cpu4 is a P-core (128K L1D, 16M L2).
        write_cache(0, "64K", Some("4M"), "128");
        write_cache(4, "128K", Some("16M"), "128");
        fs::create_dir_all(root.join("cpu0/cpufreq")).unwrap();
        fs::create_dir_all(root.join("cpu4/cpufreq")).unwrap();
        fs::write(root.join("cpu0/cpufreq/cpuinfo_max_freq"), "2424000\n").unwrap();
        fs::write(root.join("cpu4/cpufreq/cpuinfo_max_freq"), "3696000\n").unwrap();

        // Max-freq selection when cpu_capacity is absent.
        let by_freq = probe_linux_topology_from(root, Some("MemTotal: 65536 kB\n"), 2);
        assert_eq!(by_freq.l1d_cache_bytes, Some(128 * 1024));
        assert_eq!(by_freq.l2_cache_bytes, Some(16 * 1024 * 1024));
        assert_eq!(by_freq.cacheline_bytes, 128);
        assert_eq!(by_freq.system_memory_bytes, Some(65536 * 1024));

        // A single or all-tied cpu_capacity must not shadow cpuinfo_max_freq.
        fs::write(root.join("cpu0/cpu_capacity"), "1024\n").unwrap();
        let single_cap = probe_linux_topology_from(root, None, 2);
        assert_eq!(single_cap.l1d_cache_bytes, Some(128 * 1024));
        assert_eq!(single_cap.l2_cache_bytes, Some(16 * 1024 * 1024));
        fs::write(root.join("cpu4/cpu_capacity"), "1024\n").unwrap();
        let tied_cap = probe_linux_topology_from(root, None, 2);
        assert_eq!(tied_cap.l1d_cache_bytes, Some(128 * 1024));
        assert_eq!(tied_cap.l2_cache_bytes, Some(16 * 1024 * 1024));

        // Distinct cpu_capacity takes precedence over max_freq, and missing L2 falls back to cpu0.
        write_cache(5, "128K", None, "128");
        fs::write(root.join("cpu0/cpu_capacity"), "384\n").unwrap();
        fs::write(root.join("cpu4/cpu_capacity"), "900\n").unwrap();
        fs::write(root.join("cpu5/cpu_capacity"), "1024\n").unwrap();
        let by_cap = probe_linux_topology_from(root, None, 3);
        assert_eq!(by_cap.l1d_cache_bytes, Some(128 * 1024));
        assert_eq!(by_cap.l2_cache_bytes, Some(4 * 1024 * 1024));
    }

    #[test]
    fn simulation_targets_are_valid_and_separate_from_runtime_detect() {
        for target in SimulationTarget::ALL {
            assert_eq!(SimulationTarget::from_id(target.id()).unwrap(), target);
            let spec = target.spec();
            assert_eq!(spec.id, target.id());
            assert_eq!(spec.target, target);
            assert_eq!(
                spec.is_placeholder,
                target == SimulationTarget::M6MaxPlaceholder
            );
            assert_eq!(
                spec.microarch_estimated,
                matches!(
                    target,
                    SimulationTarget::M5
                        | SimulationTarget::M5Pro
                        | SimulationTarget::M5Max
                        | SimulationTarget::M5Ultra
                        | SimulationTarget::M6
                        | SimulationTarget::M6MaxPlaceholder
                )
            );
            assert!(spec.p_core_fp32_gflops() > spec.e_core_fp32_gflops());
            if spec.capabilities.topology.efficiency_cores > 0 {
                assert!(spec.e_core_neon_pipes > 0);
                assert!(spec.e_core_clock_ghz > 0.0);
                assert!(spec.cpu_all_fp32_gflops() > spec.cpu_p_only_fp32_gflops());
            } else {
                assert_eq!(spec.e_core_neon_pipes, 0);
                assert_eq!(spec.e_core_clock_ghz, 0.0);
                assert_eq!(spec.e_core_fp32_gflops(), 0.0);
                assert_eq!(spec.cpu_all_fp32_gflops(), spec.cpu_p_only_fp32_gflops());
            }
            assert!(spec.cpu_single_core_bw_gb_s < spec.cpu_sustained_bw_gb_s());
            assert!(spec.gpu_fp32_gflops() > spec.cpu_all_fp32_gflops());
            assert!(spec.gpu_sustained_bw_gb_s() > spec.cpu_sustained_bw_gb_s());
            assert_eq!(spec.gpu_simdgroup_width, 32);
            assert_eq!(spec.capabilities.topology.cacheline_bytes, 128);
            assert_eq!(spec.capabilities.topology.l1d_cache_bytes, Some(128 * 1024));
            let prof = target.tuning_profile();
            prof.validate().unwrap();
            assert_eq!(prof, TuningProfile::for_capabilities(&spec.capabilities));
            assert!(prof.zero_copy_preferred);
        }
        assert_eq!(SimulationTarget::ALL.len(), 22);
        assert_eq!(
            SimulationTarget::from_id("m2-max").unwrap(),
            SimulationTarget::M2Max38Core
        );
        assert_eq!(
            SimulationTarget::M5Ultra.spec().memory_bandwidth_gb_s,
            1228.8
        );
        assert_eq!(SimulationTarget::M2Pro.spec().p_core_clock_ghz, 3.49);
        assert_eq!(SimulationTarget::M6.spec().memory_bandwidth_gb_s, 170.0);
        assert_eq!(
            SimulationTarget::M6.capabilities().topology.logical_cores,
            12
        );
        assert!(SimulationTarget::from_id("unknown-chip").is_err());

        let m2_30 = SimulationTarget::M2Max30Core.spec();
        let m2_38 = SimulationTarget::M2Max38Core.spec();
        assert_eq!(m2_38.capabilities.topology.performance_cores, 8);
        assert_eq!(m2_38.capabilities.topology.efficiency_cores, 4);
        assert_eq!(m2_38.memory_bandwidth_gb_s, 400.0);
        assert_eq!(m2_38.gpu_family, "Apple8");
        assert_eq!(m2_30.capabilities.gpu.unwrap().core_count, Some(30));
        assert_eq!(m2_38.capabilities.gpu.unwrap().core_count, Some(38));
        assert!(m2_38.capabilities.isa.fp16 && m2_38.capabilities.isa.dotprod);
        assert!(m2_38.capabilities.isa.i8mm && !m2_38.capabilities.isa.sme);
        assert!(SimulationTarget::M4Max.capabilities().isa.sme);
        assert!(
            SimulationTarget::M2Max38Core
                .tuning_profile()
                .gpu_crossover_pixels
                < SimulationTarget::M2Max30Core
                    .tuning_profile()
                    .gpu_crossover_pixels
        );

        // Runtime `detect()` never injects a simulated GPU preset.
        let live = TargetCapabilities::detect();
        assert!(live.gpu.is_none());
        assert!(TargetCapabilities::probe_uncached().gpu.is_none());
    }

    #[test]
    fn gpu_buffer_plan_and_cpu_workload_threads_cover_m1_through_m6() {
        const MIB: u64 = 1024 * 1024;
        for target in SimulationTarget::ALL {
            let spec = target.spec();
            let caps = spec.capabilities;
            let gpu = caps.gpu.expect("every simulation target has a GPU");
            let plan = caps.gpu_buffer_plan();
            assert_eq!(plan.staging_alignment_bytes, 16_384, "{}", target.id());
            assert_eq!(plan.horiz_workgroup_2d, [32, 8], "{}", target.id());
            assert!(plan.zero_copy_preferred, "{}", target.id());
            assert_eq!(plan.staging_slots, 1, "{}", target.id());
            assert!(plan.max_in_flight_bytes.is_some_and(|b| b > 0));
            if gpu.supports_dynamic_caching {
                assert_eq!(plan.tier, GpuComputeTier::UnifiedDynamic, "{}", target.id());
                assert_eq!(
                    plan.workgroup_storage_budget_bytes,
                    32_768,
                    "{}",
                    target.id()
                );
                assert_eq!(plan.staging_ring_bytes, 4 * MIB, "{}", target.id());
                let exp_tile = if gpu.core_count.is_some_and(|c| c >= 16) {
                    256
                } else {
                    128
                };
                assert_eq!(plan.tile_edge, exp_tile, "{}", target.id());
            } else {
                assert_eq!(plan.tier, GpuComputeTier::UnifiedStatic, "{}", target.id());
                assert_eq!(
                    plan.workgroup_storage_budget_bytes,
                    BASELINE_WORKGROUP_STORAGE_BYTES,
                    "{}",
                    target.id()
                );
                assert_eq!(plan.staging_ring_bytes, 2 * MIB, "{}", target.id());
                assert_eq!(plan.tile_edge, 128, "{}", target.id());
            }

            let topo = caps.topology;
            if !cfg!(target_arch = "wasm32") {
                assert_eq!(
                    caps.preferred_threads_for(CpuWorkloadKind::ThroughputWorkStealing),
                    topo.logical_cores,
                    "{}",
                    target.id()
                );
                if topo.is_hybrid() && topo.performance_cores >= 4 {
                    assert_eq!(
                        caps.preferred_threads_for(CpuWorkloadKind::LatencyBarrier),
                        topo.performance_cores,
                        "{}",
                        target.id()
                    );
                    assert_eq!(
                        caps.preferred_threads_for(CpuWorkloadKind::Background),
                        topo.efficiency_cores,
                        "{}",
                        target.id()
                    );
                }
            }
        }

        // Apple7/8 (M1/M2) are static; Apple9+ (M3..M6) are dynamic.
        assert_eq!(
            SimulationTarget::M1.capabilities().gpu_buffer_plan().tier,
            GpuComputeTier::UnifiedStatic
        );
        assert_eq!(
            SimulationTarget::M2Max38Core
                .capabilities()
                .gpu_buffer_plan()
                .tier,
            GpuComputeTier::UnifiedStatic
        );
        assert_eq!(
            SimulationTarget::M3.capabilities().gpu_buffer_plan().tier,
            GpuComputeTier::UnifiedDynamic
        );
        assert_eq!(
            SimulationTarget::M6MaxPlaceholder
                .capabilities()
                .gpu_buffer_plan()
                .tier,
            GpuComputeTier::UnifiedDynamic
        );

        // Discrete, software, non-Apple unified, tiny buffer clamp, and gpu=None inference.
        let disc = TargetCapabilities::portable_default()
            .with_gpu(GpuCapabilities::default())
            .gpu_buffer_plan();
        assert_eq!(disc.tier, GpuComputeTier::Discrete);
        assert_eq!(disc.staging_alignment_bytes, 256);
        assert_eq!(disc.staging_slots, 2);
        assert_eq!(disc.staging_ring_bytes, 32 * MIB);
        assert!(!disc.zero_copy_preferred);

        let sw = TargetCapabilities::portable_default()
            .with_gpu(GpuCapabilities {
                memory_architecture: MemoryArchitecture::Software,
                ..GpuCapabilities::default()
            })
            .gpu_buffer_plan();
        assert_eq!(sw.tier, GpuComputeTier::Software);
        assert_eq!(sw.staging_alignment_bytes, 64);
        assert_eq!(sw.staging_slots, 1);
        assert_eq!(sw.horiz_workgroup_2d, [8, 8]);
        assert_eq!(sw.staging_ring_bytes, MIB);

        let igpu_tiny = TargetCapabilities::portable_default()
            .with_gpu(GpuCapabilities {
                memory_architecture: MemoryArchitecture::Unified,
                is_apple_gpu: false,
                supports_mappable_primary_buffers: false,
                max_buffer_bytes: Some(128 * 1024),
                ..GpuCapabilities::default()
            })
            .gpu_buffer_plan();
        assert_eq!(igpu_tiny.tier, GpuComputeTier::UnifiedStatic);
        assert_eq!(igpu_tiny.staging_alignment_bytes, 4_096);
        assert_eq!(igpu_tiny.staging_slots, 2);
        assert_eq!(igpu_tiny.staging_ring_bytes, 32 * 1024);
        assert_eq!(igpu_tiny.max_in_flight_bytes, None);

        // Aggregate `max_in_flight_bytes` stays decoupled from single-buffer `max_buffer_bytes`.
        const GIB: u64 = 1024 * MIB;
        let mut host_32g = TargetCapabilities::portable_default();
        host_32g.topology.system_memory_bytes = Some(32 * GIB);
        let uni_1g_buf = host_32g
            .with_gpu(GpuCapabilities {
                memory_architecture: MemoryArchitecture::Unified,
                unified_memory_bytes: Some(32 * GIB),
                max_buffer_bytes: Some(GIB),
                ..GpuCapabilities::default()
            })
            .gpu_buffer_plan();
        assert_eq!(uni_1g_buf.max_in_flight_bytes, Some(16 * GIB));
        let sw_1g_buf = host_32g
            .with_gpu(GpuCapabilities {
                memory_architecture: MemoryArchitecture::Software,
                max_buffer_bytes: Some(GIB),
                ..GpuCapabilities::default()
            })
            .gpu_buffer_plan();
        assert_eq!(sw_1g_buf.max_in_flight_bytes, Some(16 * GIB));
        let disc_1g_buf = host_32g
            .with_gpu(GpuCapabilities {
                memory_architecture: MemoryArchitecture::Discrete,
                max_buffer_bytes: Some(GIB),
                ..GpuCapabilities::default()
            })
            .gpu_buffer_plan();
        assert_eq!(disc_1g_buf.max_in_flight_bytes, None);

        let inferred_sw = TuningProfile::portable_default().gpu_buffer_plan(None);
        assert_eq!(inferred_sw.tier, GpuComputeTier::Software);
        let inferred_dyn = SimulationTarget::M6.tuning_profile().gpu_buffer_plan(None);
        assert_eq!(inferred_dyn.tier, GpuComputeTier::UnifiedDynamic);

        if !cfg!(target_arch = "wasm32") {
            let mut small_hybrid = TargetCapabilities::portable_default();
            small_hybrid.topology.logical_cores = 6;
            small_hybrid.topology.performance_cores = 2;
            small_hybrid.topology.efficiency_cores = 4;
            assert_eq!(
                small_hybrid.preferred_threads_for(CpuWorkloadKind::LatencyBarrier),
                4
            );
            assert_eq!(
                small_hybrid.preferred_threads_for(CpuWorkloadKind::Background),
                4
            );
            let mut homo = TargetCapabilities::portable_default();
            homo.topology = CpuTopology::portable(8);
            assert_eq!(homo.preferred_threads_for(CpuWorkloadKind::Background), 2);
        }
    }

    #[test]
    fn macos_sysctl_handles_m6_plus_eight_tiers_cache_fallback_and_isa_hints() {
        // M6 3-tier (2S+4P+6E) with physicalcpu fallback on perflevel1, missing p0 cache,
        // FEAT_SME=1 + FEAT_SME2=0 (must not clear), CRC32, SVE2, and nperflevels=3 ignoring
        // a stale perflevel3 entry.
        let m6_like = "\
hw.cachelinesize: 128
hw.l1dcachesize: 65536
hw.l2cachesize: 4194304
hw.memsize: 34359738368
hw.logicalcpu: 12
hw.physicalcpu: 12
hw.nperflevels: 3
hw.perflevel0.name: Super
hw.perflevel0.logicalcpu: 2
hw.perflevel1.name: Performance
hw.perflevel1.physicalcpu: 4
hw.perflevel1.l1dcachesize: 131072
hw.perflevel1.l2cachesize: 16777216
hw.perflevel2.name: Efficiency
hw.perflevel2.logicalcpu: 6
hw.perflevel2.l1dcachesize: 65536
hw.perflevel3.name: Performance
hw.perflevel3.logicalcpu: 99
hw.optional.arm.FEAT_SME: 1
hw.optional.arm.FEAT_SME2: 0
hw.optional.arm.FEAT_CRC32: 1
hw.optional.arm.FEAT_SVE2: 1
";
        let (topo, hints) = parse_macos_sysctl(m6_like, 1);
        assert_eq!(topo.logical_cores, 12);
        assert_eq!(topo.performance_cores, 6);
        assert_eq!(topo.efficiency_cores, 6);
        assert_eq!(topo.l1d_cache_bytes, Some(131_072));
        assert_eq!(topo.l2_cache_bytes, Some(16_777_216));
        assert!(hints.sme && hints.crc && hints.sve2);

        // FEAT_SME2 alone implies sme; 6-tier synthetic future M7+ with Prime & perflevel5,
        // plus perflevel0 marked Efficiency (cache picked from first active non-efficiency tier).
        let multi = "\
hw.nperflevels: 6
hw.perflevel0.name: Efficiency
hw.perflevel0.logicalcpu: 4
hw.perflevel0.l1dcachesize: 65536
hw.perflevel0.l2cachesize: 4194304
hw.perflevel1.name: Prime
hw.perflevel1.logicalcpu: 2
hw.perflevel1.l1dcachesize: 262144
hw.perflevel1.l2cachesize: 33554432
hw.perflevel2.name: Super
hw.perflevel2.logicalcpu: 4
hw.perflevel4.name: Performance
hw.perflevel4.logicalcpu: 8
hw.perflevel5.name: Efficiency
hw.perflevel5.logicalcpu: 6
hw.optional.arm.FEAT_SME2: 1
";
        let (mt, mh) = parse_macos_sysctl(multi, 1);
        assert_eq!(mt.logical_cores, 24);
        assert_eq!(mt.performance_cores, 14);
        assert_eq!(mt.efficiency_cores, 10);
        assert_eq!(mt.l1d_cache_bytes, Some(262_144));
        assert_eq!(mt.l2_cache_bytes, Some(33_554_432));
        assert!(mh.sme && !mh.crc && !mh.sve2);

        // M5 Ultra 2-tier (12S+24P) folds to 36P+0E (not hybrid).
        let m5u = "\
hw.logicalcpu: 36
hw.physicalcpu: 36
hw.nperflevels: 2
hw.perflevel0.name: Super
hw.perflevel0.logicalcpu: 12
hw.perflevel1.name: Performance
hw.perflevel1.logicalcpu: 24
";
        let (ut, _) = parse_macos_sysctl(m5u, 1);
        assert_eq!((ut.performance_cores, ut.efficiency_cores), (36, 0));
        assert!(!ut.is_hybrid());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn hal_zero_sentinels_zero_copy_guard_ladder_and_brand_matching() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut host = TargetCapabilities::portable_default();
        host.topology.system_memory_bytes = Some(64 * GIB);

        // `Some(0)` unified_memory_bytes falls back to system_memory_bytes; `Some(0)`
        // core_count matches `None` instead of penalizing crossover as `<= 8` cores.
        let g_none = GpuCapabilities {
            memory_architecture: MemoryArchitecture::Unified,
            is_apple_gpu: true,
            supports_mappable_primary_buffers: true,
            core_count: None,
            unified_memory_bytes: None,
            ..GpuCapabilities::default()
        };
        let g_zero = GpuCapabilities {
            core_count: Some(0),
            unified_memory_bytes: Some(0),
            ..g_none
        };
        let p_none = TuningProfile::for_capabilities(&host.with_gpu(g_none));
        let p_zero = TuningProfile::for_capabilities(&host.with_gpu(g_zero));
        assert_eq!(p_zero.gpu_memory_budget_bytes, Some(32 * GIB));
        assert_eq!(p_zero.gpu_crossover_pixels, p_none.gpu_crossover_pixels);

        // Overriding `zero_copy_preferred = true` cannot bypass a Unified GPU lacking
        // `MAPPABLE_PRIMARY_BUFFERS`.
        let g_no_map = GpuCapabilities {
            supports_mappable_primary_buffers: false,
            ..g_none
        };
        let forced = TuningProfile::for_capabilities(&host.with_gpu(g_no_map))
            .with_overrides(TuningOverrides {
                zero_copy_preferred: Some(true),
                ..TuningOverrides::default()
            })
            .unwrap();
        let plan = forced.gpu_buffer_plan(Some(&g_no_map));
        assert!(!plan.zero_copy_preferred);
        assert_eq!(plan.staging_slots, 2);
        assert_eq!(plan.staging_ring_bytes, 16 * 1024 * 1024);

        // Thread scaling ladders are strictly ascending, deduplicated, and include P & N.
        assert_eq!(
            TargetCapabilities::portable_default().thread_scaling_ladder(),
            vec![1]
        );
        assert_eq!(
            SimulationTarget::M6.capabilities().thread_scaling_ladder(),
            vec![1, 2, 4, 6, 8, 12]
        );
        assert_eq!(
            SimulationTarget::M2Max38Core
                .capabilities()
                .thread_scaling_ladder(),
            vec![1, 2, 4, 8, 12]
        );
        assert_eq!(
            SimulationTarget::M5Ultra
                .capabilities()
                .thread_scaling_ladder(),
            vec![1, 2, 4, 8, 16, 32, 36]
        );
        let mut small = TargetCapabilities::portable_default();
        small.topology.logical_cores = 6;
        small.topology.performance_cores = 2;
        small.topology.efficiency_cores = 4;
        assert_eq!(small.thread_scaling_ladder(), vec![1, 2, 4, 6]);
        for target in SimulationTarget::ALL {
            let caps = target.capabilities();
            let ladder = caps.thread_scaling_ladder();
            assert_eq!(ladder.first().copied(), Some(1));
            assert_eq!(ladder.last().copied(), Some(caps.topology.logical_cores));
            assert!(ladder.windows(2).all(|w| w[0] < w[1]));
        }

        // Generation monotonicity & strict token-boundary offline brand matching.
        let mut prev_gen = 1u8;
        for target in SimulationTarget::ALL {
            let g = target.generation();
            assert!((1..=6).contains(&g) && g >= prev_gen);
            prev_gen = g;
        }
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M1", None),
            Some(SimulationTarget::M1)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M2 Max", Some(30)),
            Some(SimulationTarget::M2Max30Core)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M2 Max", Some(38)),
            Some(SimulationTarget::M2Max38Core)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M2 Max", None),
            Some(SimulationTarget::M2Max38Core)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M4 Ultra", None),
            Some(SimulationTarget::M4Max)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M5 Ultra", None),
            Some(SimulationTarget::M5Ultra)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M6", None),
            Some(SimulationTarget::M6)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M6 Pro", None),
            Some(SimulationTarget::M6MaxPlaceholder)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M7", None),
            Some(SimulationTarget::M6)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M7 Max", None),
            Some(SimulationTarget::M6MaxPlaceholder)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M10", None),
            Some(SimulationTarget::M6)
        );
        assert_eq!(
            SimulationTarget::match_apple_brand("Apple M10 Ultra", None),
            Some(SimulationTarget::M6MaxPlaceholder)
        );
        for non_match in [
            "",
            "Apple",
            "Apple M0",
            "Apple M01",
            "Apple A18 Pro",
            "Apple M1x",
            "AMD EPYC 9654",
            "Intel(R) Core(TM) i9-9980HK",
        ] {
            assert_eq!(
                SimulationTarget::match_apple_brand(non_match, None),
                None,
                "unexpected match for {non_match:?}"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn metal_gpu_family_and_dispatch_profile_match_apple_silicon_tiers() {
        assert_eq!(MetalGpuFamily::from_generation(0), None);
        assert_eq!(
            MetalGpuFamily::from_generation(1),
            Some(MetalGpuFamily::Apple7)
        );
        assert_eq!(
            MetalGpuFamily::from_generation(2),
            Some(MetalGpuFamily::Apple8)
        );
        assert_eq!(
            MetalGpuFamily::from_generation(3),
            Some(MetalGpuFamily::Apple9)
        );
        assert_eq!(
            MetalGpuFamily::from_generation(4),
            Some(MetalGpuFamily::Apple9)
        );
        assert_eq!(
            MetalGpuFamily::from_generation(5),
            Some(MetalGpuFamily::Apple10)
        );
        assert_eq!(
            MetalGpuFamily::from_generation(6),
            Some(MetalGpuFamily::Apple10)
        );
        assert_eq!(
            MetalGpuFamily::from_generation(9),
            Some(MetalGpuFamily::Apple10)
        );

        assert!(!MetalGpuFamily::Apple7.supports_dynamic_caching());
        assert!(!MetalGpuFamily::Apple8.supports_dynamic_caching());
        assert!(MetalGpuFamily::Apple9.supports_dynamic_caching());
        assert!(MetalGpuFamily::Apple10.supports_dynamic_caching());
        assert_eq!(MetalGpuFamily::Apple7.msl_version(), (2, 3));
        assert_eq!(MetalGpuFamily::Apple8.msl_version(), (3, 0));
        assert_eq!(MetalGpuFamily::Apple9.msl_version(), (3, 1));
        assert_eq!(MetalGpuFamily::Apple10.msl_version(), (3, 2));

        for target in SimulationTarget::ALL {
            let fam = target.metal_family();
            let caps = target.capabilities();
            let gpu = caps.gpu.expect("SimulationTarget must include GPU caps");
            assert_eq!(
                gpu.supports_dynamic_caching,
                fam.supports_dynamic_caching(),
                "{target:?} dynamic caching mismatch"
            );
            assert_eq!(fam.simdgroup_width(), 32);
            assert_eq!(fam.max_threadgroup_memory_bytes(), 32_768);
            let disp = caps.gpu_dispatch_profile(Some(16_384));
            assert_eq!(
                disp.pointwise_workgroup_2d,
                fam.preferred_pointwise_workgroup_2d()
            );
            assert_eq!(disp.horiz_workgroup_2d, [32, 8]);
            assert_eq!(disp.geometry_workgroup_2d, [16, 16]);
            assert_eq!(disp.unified_dynamic, fam.supports_dynamic_caching());
            assert_eq!(disp.staging_alignment_bytes, 16_384);
            assert!(disp.zero_copy_preferred);
            assert_eq!(
                disp.workgroup_storage_budget_bytes,
                fam.recommended_threadgroup_memory_bytes()
            );
            if fam.supports_dynamic_caching() {
                assert!((1024..=3072).contains(&disp.tile_sizing.preferred_inner_edge));
            } else {
                assert!((512..=2048).contains(&disp.tile_sizing.preferred_inner_edge));
            }
        }

        // Software adapter (Lavapipe-like) stays compact [8, 8] with staged transfers.
        let sw_gpu = GpuCapabilities {
            memory_architecture: MemoryArchitecture::Software,
            is_apple_gpu: false,
            supports_dynamic_caching: false,
            supports_mappable_primary_buffers: false,
            supports_timestamp_query: false,
            max_workgroup_size: [1024, 1024, 64],
            max_workgroup_invocations: 1024,
            max_workgroup_storage_bytes: 32_768,
            core_count: None,
            unified_memory_bytes: None,
            max_buffer_bytes: Some(256 * 1024 * 1024),
            max_storage_buffer_binding_size: None,
        };
        let sw_caps = TargetCapabilities::portable_default().with_gpu(sw_gpu);
        let sw_disp = sw_caps.gpu_dispatch_profile(Some(8192));
        assert_eq!(sw_disp.tier, GpuComputeTier::Software);
        assert_eq!(sw_disp.pointwise_workgroup_2d, [8, 8]);
        assert_eq!(sw_disp.horiz_workgroup_2d, [8, 8]);
        assert_eq!(sw_disp.geometry_workgroup_2d, [8, 8]);
        assert!(!sw_disp.unified_dynamic);
        assert!(!sw_disp.zero_copy_preferred);

        // `with_metal_family` upgrades a generic Apple adapter descriptor cleanly.
        let base_apple = GpuCapabilities {
            memory_architecture: MemoryArchitecture::Unified,
            is_apple_gpu: true,
            supports_dynamic_caching: false,
            supports_mappable_primary_buffers: true,
            supports_timestamp_query: true,
            max_workgroup_size: [1024, 1024, 1024],
            max_workgroup_invocations: 1024,
            max_workgroup_storage_bytes: 32_768,
            core_count: Some(40),
            unified_memory_bytes: None,
            max_buffer_bytes: Some(4 * 1024 * 1024 * 1024),
            max_storage_buffer_binding_size: None,
        }
        .with_metal_family(MetalGpuFamily::Apple9)
        .with_unified_memory(64 * 1024 * 1024 * 1024);
        assert_eq!(base_apple.compute_tier(), GpuComputeTier::UnifiedDynamic);
        assert_eq!(
            base_apple.unified_memory_bytes,
            Some(64 * 1024 * 1024 * 1024)
        );
        assert_eq!(base_apple.with_unified_memory(0).unified_memory_bytes, None);

        // Halo-aware tile sizing keeps `inner + 2 * halo` inside padded/VRAM caps.
        let plan = TargetCapabilities::portable_default()
            .with_gpu(base_apple)
            .gpu_buffer_plan();
        let sized = plan.tile_sizing_for_halo(192, 96, Some(1024), Some(16 * 1024 * 1024));
        assert!(sized.preferred_inner_edge + 2 * 192 <= 1024);
        assert_eq!(sized.preferred_inner_edge % 32, 0);
        // Zero halo and default 64 B/px matches `tile_sizing_2d`.
        assert_eq!(
            plan.tile_sizing_for_halo(0, 64, Some(16_384), base_apple.max_buffer_bytes),
            plan.tile_sizing_2d(Some(16_384), base_apple.max_buffer_bytes)
        );
        // Extreme halo saturates safely to >= 1 without overflowing.
        let tiny = plan.tile_sizing_for_halo(u32::MAX / 2, 128, Some(512), Some(1024));
        assert_eq!(tiny.preferred_inner_edge, 1);
    }
}
