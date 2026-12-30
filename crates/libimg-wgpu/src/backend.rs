//! Safe `wgpu` compute pipeline runner, GPU-resident ping-pong executor, persistent pinned
//! staging ring, and 3-number + `T_chain(K)` timing & transfer telemetry.

use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard, mpsc,
};
use std::time::{Duration, Instant};

use libimg_core::{BudgetKind, CfaPattern, ImgError, ImgResult, ResourceBudget};
use libimg_ir::mask::AlphaSlab;
use libimg_ir::opchain::CompiledStage;
use libimg_ir::{CompiledOpChain, MASK_TILE_EDGE, Mask, Op, OpChain, TileState, next_mip_dims};
use libimg_ops::{
    BorderMode, LocalToneMapParams, LocalToneMapRolloffParams, PreparedToneMap,
    PreparedToneMapRolloff, ResampleFilter, ResampleTable, ToneMapCurve, ToneMapParams,
    ToneMapRolloffCurve, ToneMapRolloffParams,
};
#[cfg(not(target_arch = "wasm32"))]
use libimg_ops::{
    ClutInterpolation, CropRect, CubeLut, CubeLutKind, GeometryTransform, LutApplyOptions,
    LutColorSpace, OutputSharpenOptions, SOFTPROOF_PROGRAM_VERSION, SoftProofProgram,
    SoftProofReport, SoftProofTransform,
};
use serde::{Deserialize, Serialize};

use crate::shaders::{
    BAYER_AMAZE_WGSL, BAYER_DEMOSAIC_WGSL, BAYER_RCD_WGSL, BURST_ALIGN_WGSL, BURST_MERGE_WGSL,
    CFA_DENOISE_WGSL, CONVOLVE_H_DIRECT_WGSL, CONVOLVE_H_WGSL, CONVOLVE_V_DIRECT_WGSL,
    CONVOLVE_V_WGSL, DCP_TRANSFORM_WGSL, DEFRINGE_WGSL, DISPLAY_EXPORT_WGSL, GUIDED_HIGHLIGHT_WGSL,
    HIGHLIGHT_RECOVER_WGSL, HOT_PIXEL_WGSL, LTM_APPLY_WGSL, LTM_BOX_H_WGSL, LTM_BOX_V_WGSL,
    LTM_PREP_WGSL, MASKED_LERP_RGBA_F32_WGSL, MAX_WORKGROUP_STORAGE_BYTES, MIPMAP_2X2_WGSL,
    OPCHAIN_WGSL, RAW_DENOISE_WGSL, RESAMPLE_H_WGSL, RESAMPLE_V_WGSL, RGBA_F32_TO_U8_WGSL,
    RGBA_MEGA_WGSL, RGBA_U8_TO_F32_WGSL, SHARPEN_DIRECT_WGSL, SHARPEN_MEGA_DIRECT_WGSL,
    SHARPEN_MEGA_WGSL, SHARPEN_WGSL, TONEMAP_WGSL, WORKGROUP_EDGE_2D, XTRANS_DEMOSAIC_WGSL,
    XTRANS_DIRECTIONAL_WGSL, XTRANS_MARKESTEIJN_WGSL, specialize_pointwise_workgroup,
    validate_all_shaders, validate_software_shaders,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::shaders::{
    CUBE_LUT_WGSL, GEOMETRY_WARP_WGSL, ICC_SOFTPROOF_WGSL, M26_BLEND_MASK_WGSL,
    M26_POINTWISE_GRADE_WGSL, M26_SPATIAL_FX_WGSL, STYLE_POINTWISE_WGSL, STYLE_SPATIAL_WGSL,
};

#[cfg(not(target_arch = "wasm32"))]
mod m26;
mod style_geom;
#[cfg(not(target_arch = "wasm32"))]
pub use m26::{
    BatchDoubleBuffer, BatchGpuOp, BatchMode, BatchReport, GpuBlendMask, GpuBlendMaskRequest,
    GpuBlendOutput, GpuMaskImageSource, GpuPointwiseGradeParams, GpuSpatialFx,
};
#[cfg(not(target_arch = "wasm32"))]
pub use style_geom::GpuStyleProfileParams;
#[cfg(not(target_arch = "wasm32"))]
use style_geom::{
    CachedStyleBuf, GEOMETRY_UNIFORM_BYTES, PreparedStyleProfile, STYLE_PW_UNIFORM_BYTES,
    STYLE_SP_UNIFORM_BYTES, StylePrepCtx, crop_rect_transform, plan_gpu_geometry,
};
pub use style_geom::{
    GpuDisplayColorSpace, GpuDisplayExportOptions, GpuDisplayFormat, GpuTextureHandle,
    MAX_GPU_DISPLAY_F16_VALUE,
};

static NEXT_BACKEND_ID: AtomicU64 = AtomicU64::new(1);

/// Serializes `wgpu` instance creation, adapter enumeration, `request_device` (including
/// `vkGetDeviceProcAddr`), and final `Queue`/`Device`/`Instance` teardown within the process.
///
/// In the Khronos Vulkan loader (observed in `libvulkan.so.1` 1.4.341.0),
/// `loader_get_icd_and_device` (called by `vkGetDeviceProcAddr` and `vkDestroyDevice`) walks the
/// global `loader.instances` -> `icd_terms` -> `logical_device_list` holding only
/// `loader_global_instance_list_lock`, while `vkEnumeratePhysicalDevices` (unloading/freeing
/// zero-device ICDs via `dlclose`), `vkCreateDevice`, and `vkDestroyDevice` mutate those lists
/// holding only `loader_lock`. Serializing the lifecycle boundary—paired with
/// `InstanceFlags::empty()` in [`create_instance`] so `VK_EXT_debug_utils` never invokes
/// `loader_get_icd_and_device` during steady-state execution—prevents the cross-thread UAF while
/// keeping shader validation, pipeline compilation, and GPU dispatch parallel.
static WGPU_LOADER_LIFECYCLE_LOCK: Mutex<()> = Mutex::new(());

fn lock_loader_lifecycle() -> MutexGuard<'static, ()> {
    WGPU_LOADER_LIFECYCLE_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Keeps the underlying `wgpu` `Queue`, `Device`, and `Instance` alive until every referencing
/// [`WgpuBackend`] and [`PinnedStagingRing`] field has dropped, then drops the final handles while
/// holding [`WGPU_LOADER_LIFECYCLE_LOCK`].
///
/// Must never be dropped while the current thread already holds [`WGPU_LOADER_LIFECYCLE_LOCK`].
pub(crate) struct DeviceLease {
    handles: Option<(wgpu::Queue, wgpu::Device, wgpu::Instance)>,
}

impl DeviceLease {
    fn new_shared(
        queue: wgpu::Queue,
        device: wgpu::Device,
        instance: wgpu::Instance,
    ) -> (Arc<Self>, wgpu::Device, wgpu::Queue) {
        let device_clone = device.clone();
        let queue_clone = queue.clone();
        let lease = Arc::new(Self {
            handles: Some((queue, device, instance)),
        });
        (lease, device_clone, queue_clone)
    }
}

impl Drop for DeviceLease {
    fn drop(&mut self) {
        let _guard = lock_loader_lifecycle();
        if let Some((queue, device, instance)) = self.handles.take() {
            drop(queue);
            drop(device);
            drop(instance);
        }
    }
}

/// Default pipelined dispatch depth (`gpu_frame_lag = 5`, matching benchmark pitfall guard `P6`).
pub const DEFAULT_GPU_FRAME_LAG: u32 = 5;

/// Maximum 1D separable convolution radius accepted by [`GpuStage::SeparableConvolve`].
pub const MAX_CONVOLVE_RADIUS: usize = 512;

/// Maximum number of operations accepted in a single [`GpuGraph`].
pub const MAX_GPU_GRAPH_OPS: usize = 256;

/// Maximum pixel count addressable by 32-bit packed byte/word shader indices (`<= 2^28 - 1`).
const MAX_GPU_PIXELS: u64 = (1u64 << 28) - 1;

pub(crate) const COPY_ALIGN: u64 = wgpu::COPY_BUFFER_ALIGNMENT;
const TILE_WORKGROUPS_PER_AXIS: u32 = MASK_TILE_EDGE / WORKGROUP_EDGE_2D;

const FLAG_SRGB_TO_LINEAR: u32 = 1;
const FLAG_GAIN_BIAS: u32 = 2;
const FLAG_COLOR_MATRIX: u32 = 4;
const FLAG_LINEAR_TO_SRGB: u32 = 8;
const FLAG_CLAMP: u32 = 16;
const FLAG_PREMUL: u32 = 32;
const FLAG_UNPREMUL: u32 = 64;

const IDENTITY_4X4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Portable GPU backend family selector for [`WgpuConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackendSelection {
    /// Enable all primary backends (Vulkan, Metal, DX12, Browser WebGPU).
    #[default]
    Primary,
    /// Restrict adapter enumeration to Vulkan (including Mesa Lavapipe software Vulkan ICD).
    Vulkan,
    /// Restrict adapter enumeration to Apple Metal.
    Metal,
    /// Restrict adapter enumeration to DirectX 12.
    Dx12,
    /// Restrict adapter enumeration to Browser WebGPU.
    BrowserWebGpu,
    /// Disable all backends (deterministic no-adapter configuration for boundary error testing).
    None,
}

impl GpuBackendSelection {
    fn to_wgpu(self) -> wgpu::Backends {
        match self {
            Self::Primary => wgpu::Backends::PRIMARY,
            Self::Vulkan => wgpu::Backends::VULKAN,
            Self::Metal => wgpu::Backends::METAL,
            Self::Dx12 => wgpu::Backends::DX12,
            Self::BrowserWebGpu => wgpu::Backends::BROWSER_WEBGPU,
            Self::None => wgpu::Backends::empty(),
        }
    }
}

/// GPU host/device memory architecture probed from the active `wgpu` adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuMemoryArchitecture {
    /// Shared CPU/GPU physical memory (e.g. Apple Silicon Metal or integrated SoC GPU).
    Unified,
    /// Separate device VRAM over an interconnect (e.g. PCIe discrete GPU).
    #[default]
    Discrete,
    /// CPU-executed software fallback adapter (e.g. Mesa Lavapipe).
    Software,
}

/// Host<->device transfer policy for [`GpuImageHandle`] and [`GpuGraph`] execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuStagingMode {
    /// Use zero-copy `MAPPABLE_PRIMARY_BUFFERS` on [`GpuMemoryArchitecture::Unified`]
    /// adapters when negotiated; otherwise use portable staged copies.
    #[default]
    Auto,
    /// Always use portable `queue.write_buffer` / `MAP_READ` staging copies.
    Staged,
    /// Request direct `MAPPABLE_PRIMARY_BUFFERS` primary-buffer mapping when negotiated,
    /// falling back to [`Self::Staged`] if the adapter lacks the feature.
    ZeroCopy,
}

/// Initialization options for [`WgpuBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgpuConfig {
    /// Backend API families eligible for adapter discovery.
    pub backends: GpuBackendSelection,
    /// Allow software/fallback Vulkan adapters (e.g. Mesa Lavapipe) when no discrete/integrated
    /// hardware GPU is present.
    pub allow_fallback_adapter: bool,
    /// Request hardware `TIMESTAMP_QUERY` support when offered by the selected adapter.
    pub enable_timestamp_query: bool,
    /// Request `MAPPABLE_PRIMARY_BUFFERS` support (for unified-memory zero-copy staging)
    /// when offered by the selected adapter.
    pub enable_mappable_primary_buffers: bool,
}

impl Default for WgpuConfig {
    fn default() -> Self {
        Self {
            backends: GpuBackendSelection::Primary,
            allow_fallback_adapter: true,
            enable_timestamp_query: true,
            enable_mappable_primary_buffers: true,
        }
    }
}

/// Maximum accepted [`GpuTuning::staging_alignment_bytes`] (`64 KiB`).
const MAX_STAGING_ALIGNMENT_BYTES: u64 = 65_536;

/// Maximum accepted [`GpuTuning::workgroup_2d`] invocation product.
const MAX_GPU_TUNING_WORKGROUP_INVOCATIONS: u32 = 1024;

/// Maximum accepted [`GpuTuning::tile_edge`].
const MAX_GPU_TUNING_TILE_EDGE: u32 = 4096;

/// Portable GPU execution tuning parameters (workgroup, tile, staging-ring, and
/// working-set memory budget) consumed by [`WgpuBackend::with_gpu_tuning`] and
/// [`PinnedStagingRing::for_tuning`].
///
/// Mirrors `libimg-hal`'s `TuningProfile` / `GpuBufferPlan` without adding a
/// runtime crate dependency (the top-level `libimg` facade provides direct
/// conversion helpers under `feature = "wgpu"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTuning {
    /// Preferred 2D workgroup `[x, y]` for shared-memory-free pointwise kernels
    /// (`opchain`, `tonemap`), clamped to adapter limits as powers of two.
    pub workgroup_2d: [u32; 2],
    /// Recommended per-workgroup shared/threadgroup memory budget in bytes.
    pub workgroup_storage_budget_bytes: u32,
    /// Preferred square GPU processing tile edge in pixels (`1..=4096`).
    pub tile_edge: u32,
    /// Default staging policy applied when callers pass [`GpuStagingMode::Auto`].
    pub staging_mode: GpuStagingMode,
    /// Target per-direction staging-ring capacity in bytes for staged transfers
    /// (`>= 4`). On zero-copy unified-memory adapters, [`PinnedStagingRing::for_tuning`]
    /// keeps staging compact at the caller's aligned minimum instead.
    pub staging_ring_bytes: u64,
    /// Staging buffer alignment in bytes (power of two in `4..=65_536`; e.g.
    /// `16_384` for Apple Silicon 16 KiB VM pages, `256` for discrete GPUs).
    pub staging_alignment_bytes: u64,
    /// Optional aggregate upper bound clamping [`ResourceBudget::max_live_bytes`]
    /// during [`GpuGraph`] execution and tuned staging-ring allocation.
    ///
    /// Distinct from the adapter's single-buffer `max_buffer_size` /
    /// `max_storage_buffer_binding_size` limits, which are enforced per buffer
    /// during planning and allocation.
    pub memory_budget_bytes: Option<u64>,
}

impl Default for GpuTuning {
    fn default() -> Self {
        Self {
            workgroup_2d: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D],
            workgroup_storage_budget_bytes: MAX_WORKGROUP_STORAGE_BYTES,
            tile_edge: 64,
            staging_mode: GpuStagingMode::Auto,
            staging_ring_bytes: 1024 * 1024,
            staging_alignment_bytes: 64,
            memory_budget_bytes: None,
        }
    }
}

impl GpuTuning {
    /// Derive baseline [`GpuTuning`] directly from probed [`GpuAdapterInfo`].
    pub fn for_adapter(info: &GpuAdapterInfo) -> Self {
        const MIB: u64 = 1024 * 1024;
        let (pref_wg, tile_edge, align, base_ring, mode) = match info.memory_architecture {
            GpuMemoryArchitecture::Software => ([8, 8], 64, 64u64, MIB, GpuStagingMode::Staged),
            GpuMemoryArchitecture::Discrete => {
                ([16, 16], 128, 256u64, 32 * MIB, GpuStagingMode::Staged)
            }
            GpuMemoryArchitecture::Unified => {
                let a = if info.is_apple_gpu { 16_384 } else { 4_096 };
                if info.supports_mappable_primary_buffers {
                    ([16, 16], 128, a, 2 * MIB, GpuStagingMode::ZeroCopy)
                } else {
                    ([16, 16], 128, a, 16 * MIB, GpuStagingMode::Staged)
                }
            }
        };
        let workgroup_2d = clamp_wg_2d(
            pref_wg,
            info.max_workgroup_size,
            info.max_workgroup_invocations,
        );
        // `info.max_buffer_bytes` is a single-buffer limit: use it to size each
        // staging ring buffer, while leaving aggregate `memory_budget_bytes` unset
        // so multi-buffer graphs are governed by the caller's `ResourceBudget` and
        // per-buffer `max_buffer_size` / `max_storage_buffer_binding_size` checks.
        let single_buf_cap = (info.max_buffer_bytes > 0).then_some(info.max_buffer_bytes);
        let staging_ring_bytes = match single_buf_cap {
            Some(cap) => {
                let raw = base_ring.min((cap / 4).max(COPY_ALIGN));
                if raw >= align {
                    (raw / align) * align
                } else {
                    (raw / COPY_ALIGN).max(1) * COPY_ALIGN
                }
            }
            None => base_ring,
        };
        Self {
            workgroup_2d,
            workgroup_storage_budget_bytes: info
                .max_workgroup_storage_bytes
                .clamp(1, MAX_WORKGROUP_STORAGE_BYTES),
            tile_edge,
            staging_mode: mode,
            staging_ring_bytes,
            staging_alignment_bytes: align,
            memory_budget_bytes: None,
        }
    }

    /// Validate all tuning bounds.
    pub fn validate(&self) -> ImgResult<()> {
        let [wx, wy] = self.workgroup_2d;
        if wx == 0 || wy == 0 || wx.saturating_mul(wy) > MAX_GPU_TUNING_WORKGROUP_INVOCATIONS {
            return Err(ImgError::malformed(
                format!(
                    "GpuTuning.workgroup_2d [{wx}, {wy}] must be non-zero with product <= {MAX_GPU_TUNING_WORKGROUP_INVOCATIONS}"
                ),
                None,
            ));
        }
        if self.workgroup_storage_budget_bytes == 0 {
            return Err(ImgError::malformed(
                "GpuTuning.workgroup_storage_budget_bytes must be >= 1",
                None,
            ));
        }
        if self.tile_edge == 0 || self.tile_edge > MAX_GPU_TUNING_TILE_EDGE {
            return Err(ImgError::malformed(
                format!(
                    "GpuTuning.tile_edge must be in 1..={MAX_GPU_TUNING_TILE_EDGE}, got {}",
                    self.tile_edge
                ),
                None,
            ));
        }
        if self.staging_ring_bytes < COPY_ALIGN {
            return Err(ImgError::malformed(
                format!(
                    "GpuTuning.staging_ring_bytes must be >= {COPY_ALIGN}, got {}",
                    self.staging_ring_bytes
                ),
                None,
            ));
        }
        if !self.staging_alignment_bytes.is_power_of_two()
            || !(COPY_ALIGN..=MAX_STAGING_ALIGNMENT_BYTES).contains(&self.staging_alignment_bytes)
        {
            return Err(ImgError::malformed(
                format!(
                    "GpuTuning.staging_alignment_bytes must be a power of two in {COPY_ALIGN}..={MAX_STAGING_ALIGNMENT_BYTES}, got {}",
                    self.staging_alignment_bytes
                ),
                None,
            ));
        }
        if let Some(0) = self.memory_budget_bytes {
            return Err(ImgError::malformed(
                "GpuTuning.memory_budget_bytes must be >= 1 when specified",
                None,
            ));
        }
        Ok(())
    }

    /// Return `budget` with `max_live_bytes` clamped to `self.memory_budget_bytes` when set.
    #[must_use]
    pub fn effective_budget(&self, budget: &ResourceBudget) -> ResourceBudget {
        let mut out = budget.clone();
        if let Some(cap) = self.memory_budget_bytes
            && out.max_live_bytes > cap
        {
            out.max_live_bytes = cap;
        }
        out
    }

    /// Compute the aligned per-direction staging capacity for `min_bytes`.
    ///
    /// On unified-memory (or explicit zero-copy) paths with `zero_copy_active`,
    /// avoids reserving `staging_ring_bytes` of redundant staging RAM and aligns
    /// only `min_bytes`.
    pub fn staging_capacity_for(
        &self,
        min_bytes: u64,
        arch: GpuMemoryArchitecture,
        zero_copy_active: bool,
    ) -> ImgResult<u64> {
        self.validate()?;
        let compact = zero_copy_active
            && (arch == GpuMemoryArchitecture::Unified
                || self.staging_mode == GpuStagingMode::ZeroCopy);
        let target = if compact {
            min_bytes.max(COPY_ALIGN)
        } else {
            min_bytes.max(self.staging_ring_bytes).max(COPY_ALIGN)
        };
        align_up_pow2(target, self.staging_alignment_bytes)
    }

    /// True when `info` is a unified-memory GPU and this tuning selects a
    /// dynamic-caching threadgroup memory budget (`> 16 KiB`, e.g. Metal Apple9+).
    #[inline]
    #[must_use]
    pub const fn is_unified_dynamic(&self, info: &GpuAdapterInfo) -> bool {
        matches!(info.memory_architecture, GpuMemoryArchitecture::Unified)
            && self.workgroup_storage_budget_bytes > MAX_WORKGROUP_STORAGE_BYTES
    }

    /// Preferred 2D threadgroup `[x, y]` for horizontal separable style/blur
    /// passes (e.g. `[32, 8]` on 32-wide Apple Silicon SIMDgroups and
    /// dynamic-caching tunings, `[8, 8]` on software adapters, `[16, 16]` on
    /// discrete/static non-Apple GPUs), clamped to `info` limits.
    #[must_use]
    pub fn horiz_workgroup_2d(&self, info: &GpuAdapterInfo) -> [u32; 2] {
        let dyn_hint = self.workgroup_storage_budget_bytes > MAX_WORKGROUP_STORAGE_BYTES;
        let pref = match info.memory_architecture {
            GpuMemoryArchitecture::Software => {
                if dyn_hint || self.workgroup_2d[0] >= 32 {
                    [32, 8]
                } else {
                    [8, 8]
                }
            }
            GpuMemoryArchitecture::Unified if info.is_apple_gpu || dyn_hint => [32, 8],
            GpuMemoryArchitecture::Unified | GpuMemoryArchitecture::Discrete => [16, 16],
        };
        clamp_wg_2d(
            pref,
            info.max_workgroup_size,
            info.max_workgroup_invocations.min(1024),
        )
    }

    /// Preferred square-biased 2D threadgroup `[x, y]` for 2D-gather geometry
    /// warp shaders (isotropic `[16, 16]` on hardware GPUs and wide/dynamic
    /// tunings, `[8, 8]` on software adapters), clamped to `info` limits.
    #[must_use]
    pub fn geometry_workgroup_2d(&self, info: &GpuAdapterInfo) -> [u32; 2] {
        let dyn_hint = self.workgroup_storage_budget_bytes > MAX_WORKGROUP_STORAGE_BYTES;
        let pref = match info.memory_architecture {
            GpuMemoryArchitecture::Software => {
                if dyn_hint || self.workgroup_2d[0] >= 32 {
                    [16, 16]
                } else {
                    [8, 8]
                }
            }
            GpuMemoryArchitecture::Unified | GpuMemoryArchitecture::Discrete => [16, 16],
        };
        let pw_inv = self.workgroup_2d[0]
            .saturating_mul(self.workgroup_2d[1])
            .max(1);
        clamp_wg_2d(
            pref,
            info.max_workgroup_size,
            info.max_workgroup_invocations.min(1024).min(pw_inv.max(64)),
        )
    }

    /// Derive a 2D-tiled [`GpuTileConfig`] matching `libimg-hal`'s
    /// `GpuBufferPlan::tile_sizing_2d` (64 B/px nominal footprint, zero halo).
    #[must_use]
    pub fn recommended_tile_config(
        &self,
        info: &GpuAdapterInfo,
        max_texture_dim_2d: Option<u32>,
    ) -> GpuTileConfig {
        self.recommended_tile_config_for_halo(info, 0, 64, max_texture_dim_2d)
    }

    /// Derive a halo- and footprint-aware 2D-tiled [`GpuTileConfig`] matching
    /// `libimg-hal`'s `GpuBufferPlan::tile_sizing_for_halo`.
    #[must_use]
    pub fn recommended_tile_config_for_halo(
        &self,
        info: &GpuAdapterInfo,
        halo: u32,
        bytes_per_px: u64,
        max_texture_dim_2d: Option<u32>,
    ) -> GpuTileConfig {
        let base_edge = match info.memory_architecture {
            GpuMemoryArchitecture::Software => self.tile_edge.saturating_mul(16).clamp(256, 1024),
            GpuMemoryArchitecture::Unified if self.is_unified_dynamic(info) => {
                self.tile_edge.saturating_mul(12).clamp(1024, 3072)
            }
            GpuMemoryArchitecture::Discrete | GpuMemoryArchitecture::Unified => {
                self.tile_edge.saturating_mul(16).clamp(512, 2048)
            }
        };
        let tex_cap = max_texture_dim_2d.filter(|&d| d > 0);
        let mut padded_cap = tex_cap.unwrap_or(u32::MAX);
        if info.max_buffer_bytes > 0 {
            let max_px = (info.max_buffer_bytes / 16).max(1);
            let sq = u32::try_from(max_px.isqrt()).unwrap_or(u32::MAX).max(1);
            padded_cap = padded_cap.min(sq);
        }
        let bpp = bytes_per_px.max(16);
        let vram_cap = self.memory_budget_bytes.filter(|&b| b > 0);
        if let Some(cap) = vram_cap {
            let max_px = (cap / bpp).max(1);
            let sq = u32::try_from(max_px.isqrt()).unwrap_or(u32::MAX).max(1);
            padded_cap = padded_cap.min(sq);
        }
        let inner_cap = padded_cap.saturating_sub(halo.saturating_mul(2)).max(1);
        let mut edge = base_edge.min(inner_cap);
        let wg = clamp_wg_2d(
            self.workgroup_2d,
            info.max_workgroup_size,
            info.max_workgroup_invocations,
        );
        let align = wg[0].max(wg[1]).max(1);
        if edge >= align {
            edge = (edge / align) * align;
        }
        GpuTileConfig {
            max_tile_edge: Some(edge.max(1)),
            max_padded_edge: tex_cap,
            max_tile_vram_bytes: vram_cap,
        }
    }

    pub(crate) fn clamp_workgroup_to_limits(&self, limits: &wgpu::Limits) -> [u32; 2] {
        clamp_wg_2d(
            self.workgroup_2d,
            [
                limits.max_compute_workgroup_size_x,
                limits.max_compute_workgroup_size_y,
                limits.max_compute_workgroup_size_z,
            ],
            limits.max_compute_invocations_per_workgroup,
        )
    }

    fn clamp_wg_to_limits(wg: [u32; 2], limits: &wgpu::Limits) -> [u32; 2] {
        clamp_wg_2d(
            wg,
            [
                limits.max_compute_workgroup_size_x,
                limits.max_compute_workgroup_size_y,
                limits.max_compute_workgroup_size_z,
            ],
            limits.max_compute_invocations_per_workgroup.min(1024),
        )
    }
}

#[inline]
const fn floor_pow2_u32(v: u32) -> u32 {
    if v <= 1 {
        1
    } else {
        1u32 << (31 - v.leading_zeros())
    }
}

fn clamp_wg_2d(preferred: [u32; 2], max_size: [u32; 3], max_invocations: u32) -> [u32; 2] {
    let max_x = max_size[0].max(1);
    let max_y = max_size[1].max(1);
    let max_inv = max_invocations.clamp(1, MAX_GPU_TUNING_WORKGROUP_INVOCATIONS);
    let mut x = floor_pow2_u32(preferred[0].min(max_x));
    let mut y = floor_pow2_u32(preferred[1].min(max_y));
    while u64::from(x) * u64::from(y) > u64::from(max_inv) && (x > 1 || y > 1) {
        if x >= y && x > 1 {
            x /= 2;
        } else {
            y /= 2;
        }
    }
    [x, y]
}

pub(crate) fn align_up_pow2(bytes: u64, align: u64) -> ImgResult<u64> {
    let a = align.max(COPY_ALIGN);
    debug_assert!(a.is_power_of_two());
    let mask = a - 1;
    bytes
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| ImgError::overflow("gpu_align_up_pow2", Some(bytes), Some(a)))
}

/// Sanitized adapter metadata discovered by [`WgpuBackend`] or [`probe_adapter`] (never includes
/// hostnames or filesystem paths).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub vendor: String,
    pub vendor_id: u32,
    pub adapter: String,
    pub device_id: u32,
    pub device_type: String,
    pub backend: String,
    pub driver_version: String,
    pub unified_memory: bool,
    pub is_software_fallback: bool,
    pub supports_timestamp_query: bool,
    #[serde(default)]
    pub memory_architecture: GpuMemoryArchitecture,
    #[serde(default)]
    pub supports_mappable_primary_buffers: bool,
    #[serde(default)]
    pub is_apple_gpu: bool,
    #[serde(default)]
    pub max_workgroup_size: [u32; 3],
    #[serde(default)]
    pub max_workgroup_invocations: u32,
    #[serde(default)]
    pub max_workgroup_storage_bytes: u32,
    #[serde(default)]
    pub max_buffer_bytes: u64,
    #[serde(default)]
    pub max_storage_buffer_binding_size: u64,
}

/// Three-number GPU core timing tuple plus `T_chain(K)` (all durations in nanoseconds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTimingBreakdown {
    /// One-shot cold device + WGSL validation + compute pipeline compilation latency.
    pub t_cold_init_ns: u64,
    /// Steady-state per-dispatch compute latency over already GPU-resident buffers (`0` H2D/D2H).
    pub t_kernel_pipelined_ns: u64,
    /// End-to-end latency from pageable host slice -> GPU dispatch -> transient staging readback.
    pub t_e2e_host_pageable_ns: u64,
    /// End-to-end latency using a persistent pre-allocated `MAP_WRITE`/`MAP_READ` staging ring.
    pub t_e2e_host_pinned_ns: u64,
    /// End-to-end latency on unified/shared-memory GPUs (`None` on discrete and software adapters).
    /// Uses direct `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging when negotiated, falling back to
    /// the persistent host-visible `MAP_WRITE`/`MAP_READ` staging ring otherwise.
    pub t_e2e_unified_shared_ns: Option<u64>,
    /// End-to-end latency of a `K`-stage GPU-resident ping-pong chain with 1 upload + 1 readback.
    pub t_chain_k_ns: Option<u64>,
}

/// Exact GPU buffer allocation and host<->device byte transfer telemetry for an execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GpuTransferStats {
    /// Peak simultaneously live GPU buffer bytes (`STORAGE` + `UNIFORM` + staging).
    pub vram_peak_bytes: u64,
    /// Residual live GPU buffer bytes after execution cleanup (`0` when leak-free).
    pub vram_live_bytes: u64,
    /// Total host-to-device bytes uploaded (pixel payload + stage parameters/slabs, padded to
    /// `wgpu::COPY_BUFFER_ALIGNMENT = 4` B).
    pub h2d_bytes: u64,
    /// Total device-to-host payload bytes read back into host output (single readback at chain
    /// exit; on non-4-byte-aligned odd RGB8 frames the mapped slice is rounded up by at most 3 B
    /// to `COPY_BUFFER_ALIGNMENT` while `d2h_bytes` records exact unpadded payload length).
    pub d2h_bytes: u64,
    /// Total compute pass dispatches encoded.
    pub compute_dispatches: u32,
    /// Total device-to-host staging readbacks performed (`1` for any non-empty `K`-op chain).
    pub readback_count: u32,
}

/// Sparse `64x64` masked-blend dispatch telemetry proving `Empty` tiles are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GpuSparseDispatchStats {
    pub total_tiles: u32,
    pub active_tiles_dispatched: u32,
    pub empty_tiles_skipped: u32,
    pub transfer: GpuTransferStats,
}

/// Output payload paired with exact [`GpuTransferStats`].
#[derive(Debug, Clone, PartialEq)]
pub struct GpuExecOutput<T> {
    pub data: T,
    pub stats: GpuTransferStats,
}

/// Per-phase GPU timing and transfer telemetry (`T_upload` / `T_shader` / `T_gpu_ns` /
/// `T_readback`) emitted by [`GpuImageHandle`] and [`GpuGraph`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GpuStageTelemetry {
    /// Host-observed upload / parameter-staging duration in nanoseconds.
    pub t_upload_ns: u64,
    /// Host-observed command encode, submit, and completion wait duration in nanoseconds.
    pub t_shader_ns: u64,
    /// Hardware `TIMESTAMP_QUERY` GPU kernel duration in nanoseconds, when available.
    pub t_gpu_ns: Option<u64>,
    /// Host-observed readback / map duration in nanoseconds (`0` for GPU-resident steps).
    pub t_readback_ns: u64,
    /// True when [`Self::t_gpu_ns`] was measured via hardware `TIMESTAMP_QUERY`.
    pub used_timestamp_query: bool,
    /// True when `MAPPABLE_PRIMARY_BUFFERS` avoided a separate staging buffer copy.
    pub used_zero_copy: bool,
    /// Active adapter memory architecture.
    pub memory_architecture: GpuMemoryArchitecture,
    /// Exact VRAM and pixel-payload transfer counters (excludes 16 B timestamp query reads).
    pub transfer: GpuTransferStats,
}

impl GpuStageTelemetry {
    /// Alias returning the optional hardware GPU kernel duration (`self.t_gpu_ns`).
    #[inline]
    pub const fn gpu_kernel_ns(&self) -> Option<u64> {
        self.t_gpu_ns
    }
}

/// Parameters for a fused `opchain` compute dispatch:
/// `srgb_to_linear -> gain_bias -> color_matrix (3x3 or 4x4 + bias) -> premul/unpremul -> linear_to_srgb -> clamp`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuOpChainParams {
    pub apply_srgb_to_linear: bool,
    pub gain_bias: Option<([f32; 4], [f32; 4])>,
    pub color_matrix: Option<([[f32; 4]; 4], [f32; 4])>,
    pub apply_premul: bool,
    pub apply_unpremul: bool,
    pub apply_linear_to_srgb: bool,
    pub clamp: Option<([f32; 4], [f32; 4])>,
}

impl Default for GpuOpChainParams {
    fn default() -> Self {
        Self::identity()
    }
}

impl GpuOpChainParams {
    /// Construct a no-op stage (all sub-stages disabled).
    pub const fn identity() -> Self {
        Self {
            apply_srgb_to_linear: false,
            gain_bias: None,
            color_matrix: None,
            apply_premul: false,
            apply_unpremul: false,
            apply_linear_to_srgb: false,
            clamp: None,
        }
    }

    /// Construct a per-channel `px * gain + bias` stage.
    pub const fn gain_bias(gain: [f32; 4], bias: [f32; 4]) -> Self {
        Self {
            gain_bias: Some((gain, bias)),
            ..Self::identity()
        }
    }

    /// Construct an RGB 3x3 color matrix stage preserving alpha (`out.a = in.a`).
    pub const fn color_matrix_3x3(matrix: [[f32; 3]; 3]) -> Self {
        Self {
            color_matrix: Some((
                [
                    [matrix[0][0], matrix[0][1], matrix[0][2], 0.0],
                    [matrix[1][0], matrix[1][1], matrix[1][2], 0.0],
                    [matrix[2][0], matrix[2][1], matrix[2][2], 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                [0.0; 4],
            )),
            ..Self::identity()
        }
    }

    /// Construct a full 4x4 affine color transform `out = matrix * in + bias`.
    pub const fn affine_4x4(matrix: [[f32; 4]; 4], bias: [f32; 4]) -> Self {
        Self {
            color_matrix: Some((matrix, bias)),
            ..Self::identity()
        }
    }

    /// Construct an IEC 61966-2-1 `sRGB -> linear` EOTF stage.
    pub const fn srgb_to_linear() -> Self {
        Self {
            apply_srgb_to_linear: true,
            ..Self::identity()
        }
    }

    /// Construct an IEC 61966-2-1 `linear -> sRGB` inverse EOTF stage.
    pub const fn linear_to_srgb() -> Self {
        Self {
            apply_linear_to_srgb: true,
            ..Self::identity()
        }
    }

    /// Construct a per-channel clamp `[min, max]` stage.
    pub const fn clamp(min: [f32; 4], max: [f32; 4]) -> Self {
        Self {
            clamp: Some((min, max)),
            ..Self::identity()
        }
    }

    /// Enable pre-stage `sRGB -> linear` transfer on `self`.
    #[must_use]
    pub const fn with_srgb_to_linear(mut self, enabled: bool) -> Self {
        self.apply_srgb_to_linear = enabled;
        self
    }

    /// Set per-channel `gain` and `bias` on `self`.
    #[must_use]
    pub const fn with_gain_bias(mut self, gain: [f32; 4], bias: [f32; 4]) -> Self {
        self.gain_bias = Some((gain, bias));
        self
    }

    /// Set an RGB 3x3 color matrix (preserving alpha) on `self`.
    #[must_use]
    pub const fn with_color_matrix_3x3(mut self, matrix: [[f32; 3]; 3]) -> Self {
        self.color_matrix = Some((
            [
                [matrix[0][0], matrix[0][1], matrix[0][2], 0.0],
                [matrix[1][0], matrix[1][1], matrix[1][2], 0.0],
                [matrix[2][0], matrix[2][1], matrix[2][2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            [0.0; 4],
        ));
        self
    }

    /// Enable post-stage `linear -> sRGB` transfer on `self`.
    #[must_use]
    pub const fn with_linear_to_srgb(mut self, enabled: bool) -> Self {
        self.apply_linear_to_srgb = enabled;
        self
    }

    /// Set post-stage per-channel clamp `[min, max]` on `self`.
    #[must_use]
    pub const fn with_clamp(mut self, min: [f32; 4], max: [f32; 4]) -> Self {
        self.clamp = Some((min, max));
        self
    }

    /// Validate that all configured floats are finite and clamp bounds are ordered.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some((gain, bias)) = self.gain_bias
            && (!all_finite_4(gain) || !all_finite_4(bias))
        {
            return Err(ImgError::malformed(
                "GpuOpChainParams gain/bias values must be finite",
                None,
            ));
        }
        if let Some((m, bias)) = self.color_matrix
            && (!m.iter().copied().all(all_finite_4) || !all_finite_4(bias))
        {
            return Err(ImgError::malformed(
                "GpuOpChainParams color_matrix/bias values must be finite",
                None,
            ));
        }
        if let Some((lo, hi)) = self.clamp {
            if !all_finite_4(lo) || !all_finite_4(hi) {
                return Err(ImgError::malformed(
                    "GpuOpChainParams clamp bounds must be finite",
                    None,
                ));
            }
            for c in 0..4 {
                if lo[c] > hi[c] {
                    return Err(ImgError::malformed(
                        "GpuOpChainParams clamp min must not exceed max",
                        None,
                    ));
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> u32 {
        let mut f = 0u32;
        if self.apply_srgb_to_linear {
            f |= FLAG_SRGB_TO_LINEAR;
        }
        if self.gain_bias.is_some() {
            f |= FLAG_GAIN_BIAS;
        }
        if self.color_matrix.is_some() {
            f |= FLAG_COLOR_MATRIX;
        }
        if self.apply_premul {
            f |= FLAG_PREMUL;
        }
        if self.apply_unpremul {
            f |= FLAG_UNPREMUL;
        }
        if self.apply_linear_to_srgb {
            f |= FLAG_LINEAR_TO_SRGB;
        }
        if self.clamp.is_some() {
            f |= FLAG_CLAMP;
        }
        f
    }

    fn encode_uniform(&self, width: u32, height: u32, offset_x: u32, offset_y: u32) -> [u8; 176] {
        let (matrix, matrix_bias) = self.color_matrix.unwrap_or((IDENTITY_4X4, [0.0; 4]));
        let (gain, bias) = self.gain_bias.unwrap_or(([1.0; 4], [0.0; 4]));
        let (clamp_min, clamp_max) = self.clamp.unwrap_or(([0.0; 4], [1.0; 4]));
        let mut buf = [0u8; 176];
        write_vec4_f32(&mut buf, 0, matrix[0]);
        write_vec4_f32(&mut buf, 16, matrix[1]);
        write_vec4_f32(&mut buf, 32, matrix[2]);
        write_vec4_f32(&mut buf, 48, matrix[3]);
        write_vec4_f32(&mut buf, 64, gain);
        write_vec4_f32(&mut buf, 80, bias);
        write_vec4_f32(&mut buf, 96, matrix_bias);
        write_vec4_f32(&mut buf, 112, clamp_min);
        write_vec4_f32(&mut buf, 128, clamp_max);
        write_vec4_u32(&mut buf, 144, [width, height, self.flags(), 0]);
        write_vec4_u32(&mut buf, 160, [offset_x, offset_y, 0, 0]);
        buf
    }

    fn can_append_gain_bias(&self) -> bool {
        self.gain_bias.is_none()
            && self.color_matrix.is_none()
            && !self.apply_premul
            && !self.apply_unpremul
            && !self.apply_linear_to_srgb
            && self.clamp.is_none()
    }

    fn can_append_matrix(&self) -> bool {
        self.color_matrix.is_none()
            && !self.apply_premul
            && !self.apply_unpremul
            && !self.apply_linear_to_srgb
            && self.clamp.is_none()
    }

    fn can_append_premul(&self) -> bool {
        !self.apply_premul
            && !self.apply_unpremul
            && !self.apply_linear_to_srgb
            && self.clamp.is_none()
    }

    fn can_append_unpremul(&self) -> bool {
        !self.apply_unpremul && !self.apply_linear_to_srgb && self.clamp.is_none()
    }

    fn can_append_linear_to_srgb(&self) -> bool {
        !self.apply_linear_to_srgb && self.clamp.is_none()
    }

    fn can_append_clamp(&self) -> bool {
        self.clamp.is_none()
    }
}

/// Bayer CFA demosaic algorithm executed by the `bayer_demosaic` WGSL kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBayerAlgorithm {
    /// Parity-preserving 3x3 bilinear Bayer interpolation.
    Bilinear,
    /// 5x5 gradient-corrected linear Malvar-He-Cutler Bayer interpolation.
    #[default]
    MalvarHeCutler,
    /// 4-pass Ratio Corrected Demosaicing (RCD).
    Rcd,
    /// 6-pass aliasing-minimizing directional LMMSE + Nyquist-refined AMaZE.
    Amaze,
    /// Dual-mode edge-adaptive blend of RCD (high-contrast edges) and AMaZE
    /// (fine textures and Nyquist-prone detail).
    DualRcdAmaze,
}

/// Parameters for GPU SmartRAW 2x2 Bayer CFA demosaicing (`BayerF32 -> RgbaF32`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuBayerDemosaicParams {
    pub pattern: CfaPattern,
    pub algorithm: GpuBayerAlgorithm,
    /// Optional pre-demosaic `[R, G, B]` white-balance gains (all finite and `> 0.0`).
    pub wb_gains: [f32; 3],
}

impl GpuBayerDemosaicParams {
    pub const fn new(pattern: CfaPattern, algorithm: GpuBayerAlgorithm) -> Self {
        Self {
            pattern,
            algorithm,
            wb_gains: [1.0, 1.0, 1.0],
        }
    }

    pub fn validate(&self) -> ImgResult<()> {
        let _ = bayer_pattern_xor(self.pattern)?;
        validate_wb_gains(self.wb_gains, "bayer_demosaic")
    }
}

/// SmartRAW highlight channel recovery mode executed by the `highlight_recover` WGSL kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuHighlightRecoveryMode {
    /// Clamp all channels toward the lowest white-balanced clip threshold.
    Clip,
    /// Reconstruct clipped channels from 5x5 luminance-weighted unclipped neighbor ratios.
    ColorRatio,
    /// Color-ratio reconstruction with smooth hue-preserving LCH chroma roll-off.
    #[default]
    Lch,
    /// Multi-scale 4x4 pull-push reference pyramid + 7x7 regularized guided
    /// affine highlight reconstruction.
    Guided,
}

/// Parameters for GPU SmartRAW highlight recovery (matching `libimg-raw` semantics).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuHighlightRecoverParams {
    pub mode: GpuHighlightRecoveryMode,
    /// Per-channel `[R, G, B]` white-balance gains (all finite and `> 0.0`).
    pub wb_gains: [f32; 3],
    /// Normalized sensor clip threshold in `(0.0, 1.0]`.
    pub threshold: f32,
    /// Blend strength in `[0.0, 1.0]` (`0.0` passes pixels through unchanged).
    pub strength: f32,
}

impl GpuHighlightRecoverParams {
    pub fn validate(&self) -> ImgResult<()> {
        validate_wb_gains(self.wb_gains, "highlight_recovery")?;
        if !self.threshold.is_finite() || self.threshold <= 0.0 || self.threshold > 1.0 {
            return Err(ImgError::malformed(
                "highlight_recovery threshold must be finite and in (0.0, 1.0]",
                None,
            ));
        }
        if !self.strength.is_finite() || !(0.0..=1.0).contains(&self.strength) {
            return Err(ImgError::malformed(
                "highlight_recovery strength must be finite and in [0.0, 1.0]",
                None,
            ));
        }
        Ok(())
    }
}

/// Compact 72-bit packed 6x6 X-Trans CFA RGB-index pattern (`0 = R`, `1 = G`, `2 = B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuXTransPattern {
    /// 36 row-major 2-bit RGB indices (`0..16` in `[0]`, `16..32` in `[1]`, `32..36` in `[2]`).
    bits: [u32; 3],
}

const fn pack_xtrans_rgb_unchecked(cells: [u8; 36]) -> [u32; 3] {
    let mut bits = [0u32; 3];
    let mut i = 0usize;
    while i < 36 {
        let word = i / 16;
        let shift = (i % 16) * 2;
        bits[word] |= ((cells[i] & 3) as u32) << shift;
        i += 1;
    }
    bits
}

impl GpuXTransPattern {
    /// Standard Fujifilm 6x6 X-Trans CFA layout (20 G, 8 R, 8 B), matching
    /// `libimg_raw::XTransPattern::STANDARD`.
    pub const STANDARD: Self = Self {
        bits: pack_xtrans_rgb_unchecked([
            1, 2, 1, 1, 0, 1, // row 0
            0, 1, 0, 2, 1, 2, // row 1
            1, 2, 1, 1, 0, 1, // row 2
            1, 0, 1, 1, 2, 1, // row 3
            2, 1, 2, 0, 1, 0, // row 4
            1, 0, 1, 1, 2, 1, // row 5
        ]),
    };

    /// Pack and validate 36 row-major RGB indices (`0 = R`, `1 = G`, `2 = B`).
    /// Requires at least one cell of each primary.
    pub fn from_rgb_indices(cells: [u8; 36]) -> ImgResult<Self> {
        let mut seen = [false; 3];
        for (i, &c) in cells.iter().enumerate() {
            if c > 2 {
                return Err(ImgError::malformed(
                    format!("xtrans pattern cell[{i}] must be in 0..=2, got {c}"),
                    None,
                ));
            }
            seen[usize::from(c)] = true;
        }
        if !(seen[0] && seen[1] && seen[2]) {
            return Err(ImgError::malformed(
                "xtrans pattern must contain at least one R, G, and B photosite",
                None,
            ));
        }
        Ok(Self {
            bits: pack_xtrans_rgb_unchecked(cells),
        })
    }

    /// Return the RGB channel index (`0 = R`, `1 = G`, `2 = B`) at `(x, y)`.
    #[inline]
    pub const fn channel_at(&self, x: u32, y: u32) -> u8 {
        let idx = ((y % 6) * 6 + (x % 6)) as usize;
        ((self.bits[idx / 16] >> ((idx % 16) * 2)) & 3) as u8
    }

    /// Unpack to 36 row-major RGB channel indices.
    pub const fn to_rgb_indices(&self) -> [u8; 36] {
        let mut out = [0u8; 36];
        let mut i = 0usize;
        while i < 36 {
            out[i] = ((self.bits[i / 16] >> ((i % 16) * 2)) & 3) as u8;
            i += 1;
        }
        out
    }

    /// Validate packed bits (including deserialized values).
    pub fn validate(&self) -> ImgResult<()> {
        if (self.bits[2] & !0xff) != 0 {
            return Err(ImgError::malformed(
                "xtrans pattern has non-zero reserved upper bits",
                None,
            ));
        }
        let _ = Self::from_rgb_indices(self.to_rgb_indices())?;
        Ok(())
    }

    /// Return this 6x6 pattern shifted so local `(0, 0)` corresponds to global `(dx, dy)`.
    #[must_use]
    pub const fn shifted(&self, dx: u32, dy: u32) -> Self {
        let sx = dx % 6;
        let sy = dy % 6;
        if sx == 0 && sy == 0 {
            return *self;
        }
        let mut cells = [0u8; 36];
        let mut y = 0u32;
        while y < 6 {
            let mut x = 0u32;
            while x < 6 {
                cells[(y * 6 + x) as usize] = self.channel_at(x + sx, y + sy);
                x += 1;
            }
            y += 1;
        }
        Self {
            bits: pack_xtrans_rgb_unchecked(cells),
        }
    }

    #[inline]
    const fn as_vec4_u32(&self) -> [u32; 4] {
        [self.bits[0], self.bits[1], self.bits[2], 0]
    }
}

impl Default for GpuXTransPattern {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// 6×6 X-Trans demosaicing algorithm executed on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuXTransAlgorithm {
    /// Single-pass inverse-distance-weighted bilinear interpolation (halo `5`).
    #[default]
    Bilinear,
    /// Two-pass 4-direction gradient-weighted green + bounded color-ratio chroma (halo `10`).
    Directional,
    /// Multi-pass 3-stage Markesteijn-style AHD demosaicing with 3×3 median polish (halo `15`).
    Markesteijn,
}

/// Parameters for GPU SmartRAW 6×6 X-Trans demosaicing (`BayerF32 -> RgbaF32`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuXTransDemosaicParams {
    #[serde(default)]
    pub pattern: GpuXTransPattern,
    #[serde(default)]
    pub algorithm: GpuXTransAlgorithm,
    /// Optional pre-demosaic `[R, G, B]` white-balance gains (all finite and `> 0.0`).
    pub wb_gains: [f32; 3],
}

impl GpuXTransDemosaicParams {
    pub const fn new(pattern: GpuXTransPattern) -> Self {
        Self {
            pattern,
            algorithm: GpuXTransAlgorithm::Bilinear,
            wb_gains: [1.0, 1.0, 1.0],
        }
    }

    #[must_use]
    pub const fn with_algorithm(mut self, algorithm: GpuXTransAlgorithm) -> Self {
        self.algorithm = algorithm;
        self
    }

    pub fn validate(&self) -> ImgResult<()> {
        self.pattern.validate()?;
        validate_wb_gains(self.wb_gains, "xtrans_demosaic")
    }
}

/// Maximum HSV LUT entries (`hue_divs * sat_divs * val_divs`) accepted per GPU DCP table.
pub const MAX_GPU_DCP_HSV_ENTRIES: u64 = 1_048_576;

/// Maximum uniform 1D `ProfileToneCurve` LUT samples accepted by [`GpuDcpParams`].
pub const MAX_GPU_DCP_TONE_CURVE_LEN: usize = 65_536;

/// Value-axis encoding for GPU DCP `HueSatMap` and `LookTable` HSV LUTs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuHsvLutEncoding {
    #[default]
    Linear,
    Srgb,
}

/// 2.5D (`val_divs == 1`) or 3D HSV LUT in DNG memory order (`val` outer, `hue`
/// middle, `sat` inner; each entry `[hue_shift_deg, sat_scale, val_scale]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuHsvLut {
    pub hue_divs: u32,
    pub sat_divs: u32,
    pub val_divs: u32,
    #[serde(default)]
    pub encoding: GpuHsvLutEncoding,
    pub data: Vec<[f32; 3]>,
}

impl GpuHsvLut {
    pub fn validate(&self) -> ImgResult<()> {
        if self.hue_divs < 1 || self.sat_divs < 2 || self.val_divs < 1 {
            return Err(ImgError::malformed(
                "GPU DCP HSV LUT requires hue_divs >= 1, sat_divs >= 2, and val_divs >= 1",
                None,
            ));
        }
        let expected = u64::from(self.hue_divs)
            .checked_mul(u64::from(self.sat_divs))
            .and_then(|v| v.checked_mul(u64::from(self.val_divs)))
            .ok_or_else(|| ImgError::overflow("gpu_dcp_hsv_entries", None, None))?;
        if expected > MAX_GPU_DCP_HSV_ENTRIES {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                MAX_GPU_DCP_HSV_ENTRIES * 12,
                expected.saturating_mul(12),
            ));
        }
        if self.data.len() as u64 != expected {
            return Err(ImgError::malformed_bounds(
                "GPU DCP HSV LUT length mismatch",
                None,
                expected,
                self.data.len() as u64,
            ));
        }
        for &[dh, ss, vs] in &self.data {
            if !dh.is_finite() || !ss.is_finite() || !vs.is_finite() || ss < 0.0 || vs < 0.0 {
                return Err(ImgError::malformed(
                    "GPU DCP HSV LUT entry must be finite with sat_scale >= 0 and val_scale >= 0",
                    None,
                ));
            }
        }
        Ok(())
    }
}

/// Pre-resolved Adobe DNG Camera Profile (`DCP`) transform executed pointwise on
/// the GPU (`RgbaF32 -> RgbaF32`, matching `libimg_raw::ResolvedDcpTransform`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuDcpParams {
    /// Linear `WB-camera -> linear sRGB (D65)` matrix (used when no LUTs/curve are active).
    pub cam_wb_to_srgb: [[f32; 3]; 3],
    /// Linear `WB-camera -> ROMM/ProPhoto RGB (D50)` matrix (used when LUTs/curve are active).
    pub cam_wb_to_prophoto: [[f32; 3]; 3],
    /// Linear `ROMM/ProPhoto RGB (D50) -> linear sRGB (D65)` matrix.
    pub prophoto_to_srgb: [[f32; 3]; 3],
    /// Linear `2^baseline_exposure` gain (finite, `>= 0.0`).
    pub exposure_gain: f32,
    /// Dual-illuminant interpolation weight for `hue_sat_map_2` in `[0.0, 1.0]`.
    pub illuminant2_weight: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_sat_map_1: Option<GpuHsvLut>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hue_sat_map_2: Option<GpuHsvLut>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look_table: Option<GpuHsvLut>,
    /// Optional uniformly spaced baked 1D `ProfileToneCurve` LUT over `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone_curve_lut: Option<Vec<f32>>,
    /// Clamp output linear sRGB channels to `[0.0, 1.0]` after the transform.
    #[serde(default)]
    pub clamp_output: bool,
}

impl GpuDcpParams {
    #[inline]
    pub const fn has_luts(&self) -> bool {
        self.hue_sat_map_1.is_some()
            || self.hue_sat_map_2.is_some()
            || self.look_table.is_some()
            || self.tone_curve_lut.is_some()
    }

    pub fn validate(&self) -> ImgResult<()> {
        for m in [
            &self.cam_wb_to_srgb,
            &self.cam_wb_to_prophoto,
            &self.prophoto_to_srgb,
        ] {
            libimg_ops::point::validate_color_matrix_3x3(m)?;
        }
        if !self.exposure_gain.is_finite() || self.exposure_gain < 0.0 {
            return Err(ImgError::malformed(
                "GPU DCP exposure_gain must be finite and >= 0.0",
                None,
            ));
        }
        if !self.illuminant2_weight.is_finite() || !(0.0..=1.0).contains(&self.illuminant2_weight) {
            return Err(ImgError::malformed(
                "GPU DCP illuminant2_weight must be finite and in [0.0, 1.0]",
                None,
            ));
        }
        if let Some(ref l) = self.hue_sat_map_1 {
            l.validate()?;
        }
        if let Some(ref l) = self.hue_sat_map_2 {
            l.validate()?;
        }
        if let (Some(m1), Some(m2)) = (&self.hue_sat_map_1, &self.hue_sat_map_2)
            && (m1.hue_divs != m2.hue_divs
                || m1.sat_divs != m2.sat_divs
                || m1.val_divs != m2.val_divs
                || m1.encoding != m2.encoding)
        {
            return Err(ImgError::malformed(
                "GPU DCP hue_sat_map_1 and hue_sat_map_2 must share identical dimensions and encoding",
                None,
            ));
        }
        if let Some(ref l) = self.look_table {
            l.validate()?;
        }
        if let Some(ref tc) = self.tone_curve_lut {
            if !(2..=MAX_GPU_DCP_TONE_CURVE_LEN).contains(&tc.len()) {
                return Err(ImgError::malformed_bounds(
                    "GPU DCP tone_curve_lut length must be in 2..=65536",
                    None,
                    MAX_GPU_DCP_TONE_CURVE_LEN as u64,
                    tc.len() as u64,
                ));
            }
            if tc
                .iter()
                .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
            {
                return Err(ImgError::malformed(
                    "GPU DCP tone_curve_lut entries must be finite and in [0.0, 1.0]",
                    None,
                ));
            }
        }
        Ok(())
    }

    fn packed_lut_floats(&self) -> ImgResult<u64> {
        let mut total = 0u64;
        for lut in [&self.hue_sat_map_1, &self.hue_sat_map_2, &self.look_table]
            .into_iter()
            .flatten()
        {
            let f = (lut.data.len() as u64)
                .checked_mul(3)
                .ok_or_else(|| ImgError::overflow("gpu_dcp_lut_floats", None, None))?;
            total = total
                .checked_add(f)
                .ok_or_else(|| ImgError::overflow("gpu_dcp_lut_floats", None, None))?;
        }
        if let Some(ref tc) = self.tone_curve_lut {
            total = total
                .checked_add(tc.len() as u64)
                .ok_or_else(|| ImgError::overflow("gpu_dcp_lut_floats", None, None))?;
        }
        Ok(total.max(1))
    }

    fn packed_lut_bytes(&self) -> ImgResult<u64> {
        let raw = self
            .packed_lut_floats()?
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("gpu_dcp_lut_bytes", None, None))?;
        align_up_copy(raw.max(COPY_ALIGN))
    }
}

/// Parameters for GPU SmartRAW pre-demosaic CFA denoising (`BayerF32 -> BayerF32`),
/// matching `libimg_raw::denoise_cfa_plane` for Bayer and 6x6 X-Trans mosaics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuCfaDenoiseParams {
    pub pattern: CfaPattern,
    /// Optional explicit 6x6 X-Trans layout (defaults to [`GpuXTransPattern::STANDARD`]
    /// when `pattern == CfaPattern::XTrans6x6`; ignored for Bayer patterns).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtrans: Option<GpuXTransPattern>,
    /// Same-channel impulse (hot/dead pixel) rejection threshold in `[0.0, 1.0]`.
    #[serde(default)]
    pub impulse_threshold: f32,
    /// Bayer `Gr`/`Gb` green-equilibration threshold in `[0.0, 1.0]` (ignored on X-Trans).
    #[serde(default)]
    pub green_equilibration: f32,
    /// Same-channel 5x5 edge-preserving bilateral luma strength in `[0.0, 1.0]`.
    #[serde(default)]
    pub luma_strength: f32,
    /// Edge and fine-texture preservation in `[0.0, 1.0]`.
    #[serde(default)]
    pub detail_preserve: f32,
}

impl GpuCfaDenoiseParams {
    pub const fn new(pattern: CfaPattern) -> Self {
        Self {
            pattern,
            xtrans: None,
            impulse_threshold: 0.0,
            green_equilibration: 0.0,
            luma_strength: 0.0,
            detail_preserve: 0.0,
        }
    }

    /// Return `true` when no CFA denoise sub-pass is active for `self.pattern`.
    #[inline]
    pub const fn is_off(&self) -> bool {
        self.impulse_threshold <= 0.0
            && (self.green_equilibration <= 0.0 || matches!(self.pattern, CfaPattern::XTrans6x6))
            && self.luma_strength <= 0.0
    }

    pub fn validate(&self) -> ImgResult<()> {
        if self.pattern == CfaPattern::XTrans6x6 {
            if let Some(ref xp) = self.xtrans {
                xp.validate()?;
            }
        } else {
            let _ = bayer_pattern_xor(self.pattern)?;
        }
        for (name, v) in [
            ("impulse_threshold", self.impulse_threshold),
            ("green_equilibration", self.green_equilibration),
            ("luma_strength", self.luma_strength),
            ("detail_preserve", self.detail_preserve),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("cfa_denoise {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        Ok(())
    }

    fn pass_modes(&self) -> ([u32; 3], usize) {
        let mut modes = [3u32, 0, 0];
        let mut n = 0usize;
        if self.impulse_threshold > 0.0 {
            modes[n] = 0;
            n += 1;
        }
        if self.green_equilibration > 0.0 && self.pattern != CfaPattern::XTrans6x6 {
            modes[n] = 1;
            n += 1;
        }
        if self.luma_strength > 0.0 {
            modes[n] = 2;
            n += 1;
        }
        if n == 0 { ([3, 0, 0], 1) } else { (modes, n) }
    }
}

/// Parameters for GPU SmartRAW post-demosaic 5x5 edge-preserving luma/chroma denoising
/// (`RgbaF32 -> RgbaF32`), matching `libimg_raw::denoise_rgba_f32`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuRawDenoiseParams {
    /// Post-demosaic bilateral luminance denoise strength in `[0.0, 1.0]`.
    #[serde(default)]
    pub luma_strength: f32,
    /// Post-demosaic luma-guided opponent chroma denoise strength in `[0.0, 1.0]`.
    #[serde(default)]
    pub chroma_strength: f32,
    /// Edge and fine-texture preservation in `[0.0, 1.0]`.
    #[serde(default)]
    pub detail_preserve: f32,
    /// Opponent chroma bias in `[-1.0, 1.0]` (`+` favors `Cb`, `-` favors `Cr`).
    #[serde(default)]
    pub chroma_balance: f32,
}

impl GpuRawDenoiseParams {
    #[inline]
    pub const fn is_off(&self) -> bool {
        self.luma_strength <= 0.0 && self.chroma_strength <= 0.0
    }

    pub fn validate(&self) -> ImgResult<()> {
        for (name, v) in [
            ("luma_strength", self.luma_strength),
            ("chroma_strength", self.chroma_strength),
            ("detail_preserve", self.detail_preserve),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("raw_denoise {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        if !self.chroma_balance.is_finite() || !(-1.0..=1.0).contains(&self.chroma_balance) {
            return Err(ImgError::malformed(
                "raw_denoise chroma_balance must be finite and in [-1.0, 1.0]",
                None,
            ));
        }
        Ok(())
    }
}

/// GPU-resident compute stage executed over ping-pong `vec4<f32>` `STORAGE` buffers without host
/// readbacks.
#[derive(Debug, Clone, PartialEq)]
pub enum GpuStage {
    /// Fused pointwise `opchain` dispatch.
    OpChain(GpuOpChainParams),
    /// Scene-referred global tone mapping (`Reinhard`, `Aces`, `AgX`, `Filmic`).
    ToneMap(PreparedToneMap),
    /// Extended global filmic/AgX highlight roll-off or flat-log tone mapping.
    ToneMapRolloff(PreparedToneMapRolloff),
    /// Edge-aware guided-filter local tone mapping followed by a global curve.
    LocalToneMap(LocalToneMapParams),
    /// Edge-aware guided-filter local tone mapping followed by an extended roll-off curve.
    LocalToneMapRolloff(LocalToneMapRolloffParams),
    /// SmartRAW highlight channel recovery (`Clip`, `ColorRatio`, `Lch`).
    HighlightRecover(GpuHighlightRecoverParams),
    /// SmartRAW post-demosaic 5x5 edge-preserving luma/chroma denoise.
    RawDenoise(GpuRawDenoiseParams),
    /// Separable 2D convolution (`convolve_h` ping->pong followed by `convolve_v` pong->ping).
    SeparableConvolve {
        weights: Vec<f32>,
        border: BorderMode,
    },
    /// Sparse `64x64` active-tile blend between chain-entry base pixels and current pixels.
    MaskedLerp { mask: Mask },
}

impl GpuStage {
    /// Separable 2D Gaussian blur matching [`libimg_ops::spatial::gaussian_kernel_1d`].
    pub fn separable_gaussian(sigma: f32, border: BorderMode) -> ImgResult<Self> {
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(ImgError::malformed(
                format!("separable_gaussian sigma must be finite and > 0, got {sigma}"),
                None,
            ));
        }
        let weights = libimg_ops::spatial::gaussian_kernel_1d(sigma);
        let stage = Self::SeparableConvolve { weights, border };
        stage.validate()?;
        Ok(stage)
    }

    /// Separable 2D box blur with uniform `(2 * radius + 1)` weights (`1 <= radius <= MAX_CONVOLVE_RADIUS`).
    pub fn box_blur(radius: u32, border: BorderMode) -> ImgResult<Self> {
        let r = radius as usize;
        if r == 0 || r > MAX_CONVOLVE_RADIUS {
            return Err(ImgError::malformed(
                format!("box_blur radius must be in 1..={MAX_CONVOLVE_RADIUS}, got {radius}"),
                None,
            ));
        }
        let taps = 2 * r + 1;
        let w = 1.0 / (taps as f32);
        Ok(Self::SeparableConvolve {
            weights: vec![w; taps],
            border,
        })
    }

    /// Validated global scene-referred tone-mapping stage matching [`PreparedToneMap`].
    pub fn tone_map(params: ToneMapParams) -> ImgResult<Self> {
        params.validate()?;
        let prep = PreparedToneMap::new(params);
        validate_prepared_tonemap(&prep)?;
        Ok(Self::ToneMap(prep))
    }

    /// Validated extended filmic/AgX highlight roll-off or flat-log tone-mapping stage.
    pub fn tone_map_rolloff(params: ToneMapRolloffParams) -> ImgResult<Self> {
        params.validate()?;
        let prep = PreparedToneMapRolloff::new(params);
        validate_prepared_tonemap_rolloff(&prep)?;
        Ok(Self::ToneMapRolloff(prep))
    }

    /// Validated edge-aware guided-filter local tone-mapping stage.
    pub fn local_tone_map(params: LocalToneMapParams) -> ImgResult<Self> {
        params.validate()?;
        Ok(Self::LocalToneMap(params))
    }

    /// Validated edge-aware guided-filter local tone-mapping stage with extended roll-off.
    pub fn local_tone_map_rolloff(params: LocalToneMapRolloffParams) -> ImgResult<Self> {
        params.validate()?;
        Ok(Self::LocalToneMapRolloff(params))
    }

    /// Validated SmartRAW post-demosaic luma/chroma denoise stage.
    pub fn raw_denoise(params: GpuRawDenoiseParams) -> ImgResult<Self> {
        params.validate()?;
        Ok(Self::RawDenoise(params))
    }

    /// RGB 3x3 color-matrix stage preserving alpha, reusing the fused `opchain` kernel.
    pub const fn color_matrix_3x3(matrix: [[f32; 3]; 3]) -> Self {
        Self::OpChain(GpuOpChainParams::color_matrix_3x3(matrix))
    }

    /// Number of compute kernel dispatches contributed by this stage (`2` for separable `H+V`,
    /// `7` for active guided-filter local tone mapping, `1` for pointwise, tone map,
    /// highlight recovery, raw denoise, no-op local tone map, or non-empty sparse mask).
    pub const fn kernel_count(&self) -> usize {
        match self {
            Self::OpChain(_)
            | Self::ToneMap(_)
            | Self::ToneMapRolloff(_)
            | Self::HighlightRecover(_)
            | Self::RawDenoise(_)
            | Self::MaskedLerp { .. } => 1,
            Self::LocalToneMap(p) => {
                if p.is_local_noop() {
                    1
                } else {
                    7
                }
            }
            Self::LocalToneMapRolloff(p) => {
                if p.is_local_noop() {
                    1
                } else {
                    7
                }
            }
            Self::SeparableConvolve { .. } => 2,
        }
    }

    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::OpChain(p) => p.validate(),
            Self::ToneMap(p) => validate_prepared_tonemap(p),
            Self::ToneMapRolloff(p) => validate_prepared_tonemap_rolloff(p),
            Self::LocalToneMap(p) => p.validate(),
            Self::LocalToneMapRolloff(p) => p.validate(),
            Self::HighlightRecover(p) => p.validate(),
            Self::RawDenoise(p) => p.validate(),
            Self::SeparableConvolve { weights, .. } => {
                let _ = validate_convolve_weights(weights)?;
                Ok(())
            }
            Self::MaskedLerp { .. } => Ok(()),
        }
    }
}

/// Lower an algebraically compiled [`CompiledOpChain`] into minimal fused [`GpuStage`]s.
pub fn lower_compiled_opchain(compiled: &CompiledOpChain) -> ImgResult<Vec<GpuStage>> {
    let mut out: Vec<GpuStage> = Vec::new();
    let mut cur: Option<GpuOpChainParams> = None;

    for stage in compiled.stages() {
        match *stage {
            CompiledStage::SrgbToLinear => {
                if let Some(prev) = cur.take() {
                    out.push(GpuStage::OpChain(prev));
                }
                cur = Some(GpuOpChainParams::srgb_to_linear());
            }
            CompiledStage::DiagFma { mul, add } => {
                if let Some(ref mut p) = cur
                    && p.can_append_gain_bias()
                {
                    p.gain_bias = Some((mul, add));
                } else {
                    if let Some(prev) = cur.take() {
                        out.push(GpuStage::OpChain(prev));
                    }
                    cur = Some(GpuOpChainParams::gain_bias(mul, add));
                }
            }
            CompiledStage::Affine4x4 { matrix, bias } => {
                if let Some(ref mut p) = cur
                    && p.can_append_matrix()
                {
                    p.color_matrix = Some((matrix, bias));
                } else {
                    if let Some(prev) = cur.take() {
                        out.push(GpuStage::OpChain(prev));
                    }
                    cur = Some(GpuOpChainParams::affine_4x4(matrix, bias));
                }
            }
            CompiledStage::Swizzle { order } => {
                let matrix = swizzle_matrix(order);
                if let Some(ref mut p) = cur
                    && p.can_append_matrix()
                {
                    p.color_matrix = Some((matrix, [0.0; 4]));
                } else {
                    if let Some(prev) = cur.take() {
                        out.push(GpuStage::OpChain(prev));
                    }
                    cur = Some(GpuOpChainParams::affine_4x4(matrix, [0.0; 4]));
                }
            }
            CompiledStage::Premul => {
                if let Some(ref mut p) = cur
                    && p.can_append_premul()
                {
                    p.apply_premul = true;
                } else {
                    if let Some(prev) = cur.take() {
                        out.push(GpuStage::OpChain(prev));
                    }
                    let mut p = GpuOpChainParams::identity();
                    p.apply_premul = true;
                    cur = Some(p);
                }
            }
            CompiledStage::Unpremul => {
                if let Some(ref mut p) = cur
                    && p.can_append_unpremul()
                {
                    p.apply_unpremul = true;
                } else {
                    if let Some(prev) = cur.take() {
                        out.push(GpuStage::OpChain(prev));
                    }
                    let mut p = GpuOpChainParams::identity();
                    p.apply_unpremul = true;
                    cur = Some(p);
                }
            }
            CompiledStage::LinearToSrgb => {
                if let Some(ref mut p) = cur
                    && p.can_append_linear_to_srgb()
                {
                    p.apply_linear_to_srgb = true;
                } else {
                    if let Some(prev) = cur.take() {
                        out.push(GpuStage::OpChain(prev));
                    }
                    cur = Some(GpuOpChainParams::linear_to_srgb());
                }
            }
            CompiledStage::Clamp { min, max } => {
                if let Some(ref mut p) = cur
                    && p.can_append_clamp()
                {
                    p.clamp = Some((min, max));
                } else {
                    if let Some(prev) = cur.take() {
                        out.push(GpuStage::OpChain(prev));
                    }
                    cur = Some(GpuOpChainParams::clamp(min, max));
                }
            }
            CompiledStage::ToneMap(prep) => {
                if let Some(prev) = cur.take() {
                    out.push(GpuStage::OpChain(prev));
                }
                out.push(GpuStage::ToneMap(prep));
            }
            other => {
                return Err(ImgError::unsupported(
                    format!("CompiledStage {other:?} is not supported by libimg-wgpu opchain"),
                    None,
                ));
            }
        }
    }
    if let Some(last) = cur {
        last.validate()?;
        out.push(GpuStage::OpChain(last));
    }
    for st in &out {
        st.validate()?;
    }
    Ok(out)
}

/// Lower each individual [`Op`] of `chain` into its own GPU-resident [`GpuStage`] without
/// collapsing adjacent ops (used to execute and time `K`-stage GPU-resident ping-pong chains with
/// zero intermediate host readbacks).
pub fn lower_opchain_unfused(chain: &OpChain) -> ImgResult<Vec<GpuStage>> {
    let mut out = Vec::with_capacity(chain.ops.len());
    for op in &chain.ops {
        op.validate()?;
        let params = match *op {
            Op::Add { value } => GpuOpChainParams::gain_bias([1.0; 4], value),
            Op::Mul { value } => GpuOpChainParams::gain_bias(value, [0.0; 4]),
            Op::Fma { mul, add } => GpuOpChainParams::gain_bias(mul, add),
            Op::Clamp { min, max } => GpuOpChainParams::clamp(min, max),
            Op::Exposure { ev } => {
                let s = 2.0f32.powf(ev);
                if !s.is_finite() {
                    return Err(ImgError::malformed(
                        "Op::Exposure gain overflowed f32",
                        None,
                    ));
                }
                GpuOpChainParams::gain_bias([s, s, s, 1.0], [0.0; 4])
            }
            Op::WhiteBalance { scales } => {
                GpuOpChainParams::gain_bias([scales[0], scales[1], scales[2], 1.0], [0.0; 4])
            }
            Op::ColorMatrix3x3 { matrix } => GpuOpChainParams::color_matrix_3x3(matrix),
            Op::ColorMatrix4x4 { matrix } => GpuOpChainParams::affine_4x4(matrix, [0.0; 4]),
            Op::Invert => {
                GpuOpChainParams::gain_bias([-1.0, -1.0, -1.0, 1.0], [1.0, 1.0, 1.0, 0.0])
            }
            Op::SrgbToLinear => GpuOpChainParams::srgb_to_linear(),
            Op::LinearToSrgb => GpuOpChainParams::linear_to_srgb(),
            Op::RgbToLuma => GpuOpChainParams::color_matrix_3x3([
                [0.2126, 0.7152, 0.0722],
                [0.2126, 0.7152, 0.0722],
                [0.2126, 0.7152, 0.0722],
            ]),
            Op::Premul => {
                let mut p = GpuOpChainParams::identity();
                p.apply_premul = true;
                p
            }
            Op::Unpremul => {
                let mut p = GpuOpChainParams::identity();
                p.apply_unpremul = true;
                p
            }
            Op::Swizzle { order } => GpuOpChainParams::affine_4x4(swizzle_matrix(order), [0.0; 4]),
            Op::MaskLerp { target, amount } => {
                let inv = 1.0 - amount;
                GpuOpChainParams::gain_bias(
                    [inv, inv, inv, inv],
                    [
                        target[0] * amount,
                        target[1] * amount,
                        target[2] * amount,
                        target[3] * amount,
                    ],
                )
            }
            Op::ToneMap {
                curve,
                exposure_ev,
                white_point,
                chroma_preserve,
            } => {
                out.push(GpuStage::tone_map(ToneMapParams {
                    curve,
                    exposure_ev,
                    white_point,
                    chroma_preserve,
                })?);
                continue;
            }
            ref other => {
                return Err(ImgError::unsupported(
                    format!(
                        "Op '{}' is not supported by libimg-wgpu opchain",
                        other.id()
                    ),
                    None,
                ));
            }
        };
        params.validate()?;
        out.push(GpuStage::OpChain(params));
    }
    Ok(out)
}

/// Request specification for [`WgpuBackend::measure_three_number_timing`].
#[derive(Debug, Clone)]
pub struct GpuBenchmarkRequest<'a> {
    pub width: u32,
    pub height: u32,
    /// Packed source channels (`3` for RGB8 or `4` for RGBA8).
    pub channels: u32,
    /// Tightly packed `u8` source pixels (`width * height * channels` bytes).
    pub src_u8: &'a [u8],
    /// Single/fused stage list measured for `t_kernel_pipelined_ns` and `t_e2e_host_*_ns`.
    pub kernel_stages: &'a [GpuStage],
    /// Multi-op (`K >= 4` for `H6`) GPU-resident chain measured for `t_chain_k_ns` and final
    /// single-upload / single-readback output + [`GpuTransferStats`].
    pub chain_stages: &'a [GpuStage],
    /// Number of back-to-back dispatches batched for `t_kernel_pipelined_ns` (clamped to `>= 1`).
    pub frame_lag: u32,
    /// Safety budget enforced across all GPU storage and staging allocations.
    pub budget: &'a ResourceBudget,
}

/// Full 3-number + `T_chain(K)` timing report and verified single-readback output bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuBenchmarkReport {
    pub adapter: GpuAdapterInfo,
    pub timing: GpuTimingBreakdown,
    pub transfer: GpuTransferStats,
    pub chain_k: u32,
    pub used_timestamp_query: bool,
    pub output_u8: Vec<u8>,
}

/// Lock-free GPU VRAM and H2D/D2H byte accounting ledger.
#[derive(Debug, Default)]
pub(crate) struct GpuVramLedger {
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    total_bytes: AtomicU64,
    h2d_bytes: AtomicU64,
    d2h_bytes: AtomicU64,
    dispatches: AtomicU64,
    readbacks: AtomicU64,
}

impl GpuVramLedger {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn try_add_live(&self, size: u64, budget: &ResourceBudget) -> ImgResult<u64> {
        let mut live = self.live_bytes.load(Ordering::Relaxed);
        loop {
            let candidate = live
                .checked_add(size)
                .ok_or_else(|| ImgError::overflow("gpu_vram_live_bytes", Some(live), Some(size)))?;
            if candidate > budget.max_live_bytes {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    budget.max_live_bytes,
                    candidate,
                ));
            }
            match self.live_bytes.compare_exchange_weak(
                live,
                candidate,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(candidate),
                Err(observed) => live = observed,
            }
        }
    }

    /// Account for already-allocated external resident GPU bytes against
    /// `max_live_bytes` (without double-charging `max_total_bytes`).
    pub(crate) fn reserve_live(&self, size: u64, budget: &ResourceBudget) -> ImgResult<()> {
        if size == 0 {
            return Ok(());
        }
        let next_live = self.try_add_live(size, budget)?;
        self.peak_bytes.fetch_max(next_live, Ordering::Relaxed);
        Ok(())
    }

    fn record_alloc(&self, size: u64, budget: &ResourceBudget) -> ImgResult<()> {
        let next_live = self.try_add_live(size, budget)?;
        let mut total = self.total_bytes.load(Ordering::Relaxed);
        loop {
            let Some(candidate) = total.checked_add(size) else {
                self.live_bytes.fetch_sub(size, Ordering::Relaxed);
                return Err(ImgError::overflow(
                    "gpu_vram_total_bytes",
                    Some(total),
                    Some(size),
                ));
            };
            if candidate > budget.max_total_bytes {
                self.live_bytes.fetch_sub(size, Ordering::Relaxed);
                return Err(ImgError::budget_exceeded(
                    BudgetKind::TotalBytes,
                    budget.max_total_bytes,
                    candidate,
                ));
            }
            match self.total_bytes.compare_exchange_weak(
                total,
                candidate,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => total = observed,
            }
        }
        self.peak_bytes.fetch_max(next_live, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn record_free(&self, size: u64) {
        self.live_bytes.fetch_sub(size, Ordering::Relaxed);
    }

    pub(crate) fn live_bytes(&self) -> u64 {
        self.live_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes.load(Ordering::Relaxed)
    }

    fn record_h2d(&self, bytes: u64) {
        self.h2d_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    fn record_d2h(&self, bytes: u64) {
        self.d2h_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.readbacks.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_dispatch(&self) {
        self.dispatches.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> GpuTransferStats {
        GpuTransferStats {
            vram_peak_bytes: self.peak_bytes.load(Ordering::Relaxed),
            vram_live_bytes: self.live_bytes.load(Ordering::Relaxed),
            h2d_bytes: self.h2d_bytes.load(Ordering::Relaxed),
            d2h_bytes: self.d2h_bytes.load(Ordering::Relaxed),
            compute_dispatches: u32::try_from(self.dispatches.load(Ordering::Relaxed))
                .unwrap_or(u32::MAX),
            readback_count: u32::try_from(self.readbacks.load(Ordering::Relaxed))
                .unwrap_or(u32::MAX),
        }
    }
}

/// RAII `wgpu::Buffer` wrapper that deterministically calls `buffer.destroy()` and releases its
/// bytes from [`GpuVramLedger`] on `Drop`.
pub(crate) struct TrackedGpuBuffer {
    pub(crate) buffer: wgpu::Buffer,
    pub(crate) size: u64,
    ledger: Arc<GpuVramLedger>,
}

impl Drop for TrackedGpuBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
        self.ledger.record_free(self.size);
    }
}

/// Persistent pre-allocated `MAP_WRITE` upload and `MAP_READ` download staging buffers for
/// pinned host<->device transfers (`t_e2e_host_pinned_ns`).
pub struct PinnedStagingRing {
    owner_backend_id: u64,
    upload: TrackedGpuBuffer,
    readback: TrackedGpuBuffer,
    upload_capacity: u64,
    readback_capacity: u64,
    upload_mapped: bool,
    ledger: Arc<GpuVramLedger>,
    // Must stay last (struct fields drop in declaration order) so `upload` and `readback` drop
    // before `DeviceLease::drop` acquires `WGPU_LOADER_LIFECYCLE_LOCK` if this ring outlives its
    // owning `WgpuBackend`.
    _device_lease: Arc<DeviceLease>,
}

impl PinnedStagingRing {
    /// Allocate a persistent staging ring sized for `upload_bytes` and `readback_bytes`.
    pub fn new(
        backend: &WgpuBackend,
        upload_bytes: u64,
        readback_bytes: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        let ledger = GpuVramLedger::new();
        Self::with_ledger(backend, upload_bytes, readback_bytes, budget, ledger)
    }

    /// Allocate a persistent staging ring sized and aligned according to `tuning`
    /// and the active adapter's [`GpuMemoryArchitecture`].
    ///
    /// On zero-copy unified-memory adapters, keeps each direction compact at the
    /// aligned `min_*_bytes`. On staged/discrete adapters, pre-sizes up to
    /// `tuning.staging_ring_bytes` when `budget` permits, falling back to the
    /// aligned `min_*_bytes` on tighter budgets (and still failing loudly if the
    /// required minimum itself exceeds the effective budget).
    pub fn for_tuning(
        backend: &WgpuBackend,
        tuning: &GpuTuning,
        min_upload_bytes: u64,
        min_readback_bytes: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        tuning.validate()?;
        let eff_budget = tuning.effective_budget(budget);
        let arch = backend.memory_architecture();
        let zc_active = match tuning.staging_mode {
            GpuStagingMode::Auto => backend.uses_zero_copy_staging(),
            GpuStagingMode::Staged => false,
            GpuStagingMode::ZeroCopy => backend.mappable_primary_buffers_enabled,
        };
        let mut up = tuning.staging_capacity_for(min_upload_bytes, arch, zc_active)?;
        let mut dn = tuning.staging_capacity_for(min_readback_bytes, arch, zc_active)?;
        let cap = eff_budget.max_live_bytes.min(eff_budget.max_total_bytes);
        if up.saturating_add(dn) > cap {
            up = align_up_pow2(
                min_upload_bytes.max(COPY_ALIGN),
                tuning.staging_alignment_bytes,
            )?;
            dn = align_up_pow2(
                min_readback_bytes.max(COPY_ALIGN),
                tuning.staging_alignment_bytes,
            )?;
            if up.saturating_add(dn) > cap {
                up = align_up_copy(min_upload_bytes.max(COPY_ALIGN))?;
                dn = align_up_copy(min_readback_bytes.max(COPY_ALIGN))?;
            }
        }
        let ledger = GpuVramLedger::new();
        Self::with_ledger(backend, up, dn, &eff_budget, ledger)
    }

    fn with_ledger(
        backend: &WgpuBackend,
        upload_bytes: u64,
        readback_bytes: u64,
        budget: &ResourceBudget,
        ledger: Arc<GpuVramLedger>,
    ) -> ImgResult<Self> {
        let up_cap = align_up_copy(upload_bytes.max(COPY_ALIGN))?;
        let dn_cap = align_up_copy(readback_bytes.max(COPY_ALIGN))?;
        let upload = backend.alloc_buffer(
            &ledger,
            "libimg-pinned-upload",
            up_cap,
            wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::MAPPED_STAGING,
            budget,
        )?;
        let readback = backend.alloc_buffer(
            &ledger,
            "libimg-pinned-readback",
            dn_cap,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            budget,
        )?;
        Ok(Self {
            owner_backend_id: backend.backend_id,
            upload,
            readback,
            upload_capacity: up_cap,
            readback_capacity: dn_cap,
            upload_mapped: true,
            ledger,
            _device_lease: Arc::clone(&backend.device_lease),
        })
    }

    #[inline]
    pub const fn upload_capacity(&self) -> u64 {
        self.upload_capacity
    }

    #[inline]
    pub const fn readback_capacity(&self) -> u64 {
        self.readback_capacity
    }

    fn ensure_capacity(
        &mut self,
        backend: &WgpuBackend,
        upload_bytes: u64,
        readback_bytes: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        let up_cap = align_up_copy(upload_bytes.max(COPY_ALIGN))?;
        let dn_cap = align_up_copy(readback_bytes.max(COPY_ALIGN))?;
        if up_cap > self.upload_capacity {
            if self.upload_mapped {
                self.upload.buffer.unmap();
                self.upload_mapped = false;
            }
            self.upload = backend.alloc_buffer(
                &self.ledger,
                "libimg-pinned-upload",
                up_cap,
                wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                BufAllocOpts::MAPPED_STAGING,
                budget,
            )?;
            self.upload_capacity = up_cap;
            self.upload_mapped = true;
        }
        if dn_cap > self.readback_capacity {
            self.readback = backend.alloc_buffer(
                &self.ledger,
                "libimg-pinned-readback",
                dn_cap,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::HOST_OR_UNIFORM,
                budget,
            )?;
            self.readback_capacity = dn_cap;
        }
        Ok(())
    }

    fn ensure_upload_mapped(&mut self, backend: &WgpuBackend) -> ImgResult<()> {
        if self.upload_mapped {
            return Ok(());
        }
        let (tx, rx) = mpsc::channel();
        self.upload
            .buffer
            .slice(..)
            .map_async(wgpu::MapMode::Write, move |res| {
                let _ = tx.send(res);
            });
        backend.poll_wait()?;
        recv_map_result(&rx, "pinned upload remap")?;
        self.upload_mapped = true;
        Ok(())
    }

    /// Explicitly unmap and destroy the staging buffers immediately.
    pub fn destroy(mut self) {
        if self.upload_mapped {
            self.upload.buffer.unmap();
            self.upload_mapped = false;
        }
        drop(self);
    }
}

pub(crate) struct CompiledPipeline {
    pub(crate) layout: wgpu::BindGroupLayout,
    pub(crate) pipeline: wgpu::ComputePipeline,
}

/// Safe `wgpu` compute backend owning a validated device, queue, core pre-compiled WGSL compute
/// pipelines, and lazily initialized (`OnceLock`) specialized compute pipelines for `libimg`.
pub struct WgpuBackend {
    pub(crate) backend_id: u64,
    adapter_info: GpuAdapterInfo,
    pub(crate) limits: wgpu::Limits,
    cold_init_ns: u64,
    timestamp_query_enabled: bool,
    timestamp_period_ns: f32,
    mappable_primary_buffers_enabled: bool,
    tuning: GpuTuning,
    pointwise_wg: [u32; 2],
    horiz_wg: [u32; 2],
    geometry_wg: [u32; 2],
    tonemap_wgsl: Option<String>,
    rgba_mega_wgsl: Option<String>,
    display_export_wgsl: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    style_pointwise_wgsl: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    style_spatial_wgsl: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    style_spatial_horiz_wgsl: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    geometry_warp_wgsl: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    m26_pointwise_grade_wgsl: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    m26_blend_mask_wgsl: Option<String>,
    u8_to_f32: CompiledPipeline,
    opchain: CompiledPipeline,
    f32_to_u8: CompiledPipeline,
    masked_lerp: OnceLock<CompiledPipeline>,
    convolve_h: OnceLock<CompiledPipeline>,
    convolve_v: OnceLock<CompiledPipeline>,
    tonemap: OnceLock<CompiledPipeline>,
    resample_h: OnceLock<CompiledPipeline>,
    resample_v: OnceLock<CompiledPipeline>,
    mipmap_2x2: OnceLock<CompiledPipeline>,
    bayer_demosaic: OnceLock<CompiledPipeline>,
    highlight_recover: OnceLock<CompiledPipeline>,
    cfa_denoise: OnceLock<CompiledPipeline>,
    xtrans_demosaic: OnceLock<CompiledPipeline>,
    raw_denoise: OnceLock<CompiledPipeline>,
    ltm_prep: OnceLock<CompiledPipeline>,
    ltm_box_h: OnceLock<CompiledPipeline>,
    ltm_box_v: OnceLock<CompiledPipeline>,
    ltm_apply: OnceLock<CompiledPipeline>,
    hot_pixel: OnceLock<CompiledPipeline>,
    bayer_rcd: OnceLock<CompiledPipeline>,
    bayer_amaze: OnceLock<CompiledPipeline>,
    guided_highlight: OnceLock<CompiledPipeline>,
    defringe: OnceLock<CompiledPipeline>,
    xtrans_directional: OnceLock<CompiledPipeline>,
    xtrans_markesteijn: OnceLock<CompiledPipeline>,
    dcp_transform: OnceLock<CompiledPipeline>,
    burst_align: OnceLock<CompiledPipeline>,
    burst_merge: OnceLock<CompiledPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    cube_lut: OnceLock<CompiledPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    icc_softproof: OnceLock<CompiledPipeline>,
    sharpen: OnceLock<CompiledPipeline>,
    rgba_mega: OnceLock<CompiledPipeline>,
    sharpen_mega: OnceLock<CompiledPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    style_pointwise: OnceLock<CompiledPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    style_spatial: OnceLock<CompiledPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    style_spatial_horiz: OnceLock<CompiledPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    geometry_warp: OnceLock<CompiledPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    m26_pointwise_grade: OnceLock<CompiledPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    m26_blend_mask: OnceLock<CompiledPipeline>,
    #[cfg(not(target_arch = "wasm32"))]
    m26_spatial_fx: OnceLock<CompiledPipeline>,
    display_export: OnceLock<CompiledPipeline>,
    pub(crate) queue: wgpu::Queue,
    pub(crate) device: wgpu::Device,
    // Must stay last (struct fields drop in declaration order) so every pipeline, queue, and
    // device clone drops before `DeviceLease::drop` acquires `WGPU_LOADER_LIFECYCLE_LOCK` for
    // final device/instance teardown.
    pub(crate) device_lease: Arc<DeviceLease>,
}

impl std::fmt::Debug for WgpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuBackend")
            .field("adapter_info", &self.adapter_info)
            .field("cold_init_ns", &self.cold_init_ns)
            .field("timestamp_query_enabled", &self.timestamp_query_enabled)
            .finish_non_exhaustive()
    }
}

/// Lightweight adapter discovery with [`WgpuConfig::default()`]; drops the temporary `wgpu`
/// instance immediately and returns `None` when no WebGPU/Vulkan/Metal/DX12 adapter is installed.
pub fn probe_default_adapter() -> Option<GpuAdapterInfo> {
    probe_adapter(WgpuConfig::default()).ok()
}

/// Discover the preferred `wgpu` adapter for `config`, failing with [`ImgError::UnsupportedFeature`]
/// when no adapter is available.
pub fn probe_adapter(config: WgpuConfig) -> ImgResult<GpuAdapterInfo> {
    // Declared first so `adapter` and `instance` both drop while the loader lock is held.
    let _loader_guard = lock_loader_lifecycle();
    let instance = create_instance(config.backends);
    let (adapter, is_fallback) = select_adapter(&instance, config.allow_fallback_adapter)?;
    Ok(build_adapter_info(&adapter, is_fallback))
}

impl WgpuBackend {
    /// Initialize a [`WgpuBackend`] with [`WgpuConfig::default()`] (hardware GPU preferred; Mesa
    /// Lavapipe / software Vulkan fallback allowed; fails loudly when no adapter exists).
    pub fn new() -> ImgResult<Self> {
        Self::with_config(WgpuConfig::default())
    }

    /// Initialize a [`WgpuBackend`] with explicit [`WgpuConfig`], validating every WGSL module via
    /// `naga` before pipeline creation and recording `cold_init_ns`.
    pub fn with_config(config: WgpuConfig) -> ImgResult<Self> {
        // Validate all WGSL kernels through naga at the init boundary outside the loader lock.
        let t_validate = Instant::now();
        let _validated = validate_all_shaders()?;
        validate_software_shaders()?;
        let validate_elapsed = t_validate.elapsed();

        let (
            adapter_info,
            timestamp_query_enabled,
            mappable_primary_buffers_enabled,
            raw_handles,
            t_init,
        ) = {
            // Declared first so `adapter` (and `instance` on early `Err`) drops under the lock.
            let _loader_guard = lock_loader_lifecycle();
            let t_init = Instant::now();

            let instance = create_instance(config.backends);
            let (adapter, is_fallback) = select_adapter(&instance, config.allow_fallback_adapter)?;
            let adapter_info = build_adapter_info(&adapter, is_fallback);

            let timestamp_query_enabled =
                config.enable_timestamp_query && adapter_info.supports_timestamp_query;
            let mappable_primary_buffers_enabled = config.enable_mappable_primary_buffers
                && adapter_info.supports_mappable_primary_buffers;
            let mut required_features = wgpu::Features::empty();
            if timestamp_query_enabled {
                required_features |= wgpu::Features::TIMESTAMP_QUERY;
            }
            if mappable_primary_buffers_enabled {
                required_features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
            }

            let adapter_limits = adapter.limits();
            let mut required_limits =
                wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
            required_limits.max_storage_buffer_binding_size =
                adapter_limits.max_storage_buffer_binding_size;
            required_limits.max_buffer_size = adapter_limits.max_buffer_size;
            required_limits.max_compute_workgroup_size_x =
                adapter_limits.max_compute_workgroup_size_x;
            required_limits.max_compute_workgroup_size_y =
                adapter_limits.max_compute_workgroup_size_y;
            required_limits.max_compute_workgroup_size_z =
                adapter_limits.max_compute_workgroup_size_z;
            required_limits.max_compute_invocations_per_workgroup =
                adapter_limits.max_compute_invocations_per_workgroup;
            required_limits.max_compute_workgroups_per_dimension =
                adapter_limits.max_compute_workgroups_per_dimension;
            required_limits.max_compute_workgroup_storage_size =
                adapter_limits.max_compute_workgroup_storage_size;
            required_limits.max_storage_buffers_per_shader_stage =
                adapter_limits.max_storage_buffers_per_shader_stage;

            if required_limits.max_storage_buffers_per_shader_stage < 6 {
                return Err(ImgError::unsupported(
                    format!(
                        "wgpu adapter '{}' supports only {} storage buffers/stage (need >= 6)",
                        adapter_info.adapter, required_limits.max_storage_buffers_per_shader_stage
                    ),
                    None,
                ));
            }
            if required_limits.max_compute_workgroup_storage_size < MAX_WORKGROUP_STORAGE_BYTES {
                return Err(ImgError::unsupported(
                    format!(
                        "wgpu adapter '{}' supports only {} B workgroup storage (need >= {MAX_WORKGROUP_STORAGE_BYTES} B)",
                        adapter_info.adapter, required_limits.max_compute_workgroup_storage_size
                    ),
                    None,
                ));
            }
            if required_limits.max_compute_workgroup_size_x < WORKGROUP_EDGE_2D
                || required_limits.max_compute_workgroup_size_y < WORKGROUP_EDGE_2D
                || required_limits.max_compute_invocations_per_workgroup
                    < WORKGROUP_EDGE_2D * WORKGROUP_EDGE_2D
                || required_limits.max_compute_workgroups_per_dimension < 4
            {
                return Err(ImgError::unsupported(
                    format!(
                        "wgpu adapter '{}' compute limits ({}x{}, {} invocations, {} workgroups/dim) below required 16x16 / 256 / 4",
                        adapter_info.adapter,
                        required_limits.max_compute_workgroup_size_x,
                        required_limits.max_compute_workgroup_size_y,
                        required_limits.max_compute_invocations_per_workgroup,
                        required_limits.max_compute_workgroups_per_dimension,
                    ),
                    None,
                ));
            }

            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("libimg-wgpu-device"),
                    required_features,
                    required_limits,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                }))
                .map_err(|err| {
                    ImgError::unsupported(format!("wgpu request_device failed: {err}"), None)
                })?;

            (
                adapter_info,
                timestamp_query_enabled,
                mappable_primary_buffers_enabled,
                (queue, device, instance),
                t_init,
            )
        };

        // Constructed after releasing `_loader_guard` so `DeviceLease::drop` can never re-enter
        // the mutex, and bound before `device`/`queue`/pipelines so Rust's reverse local drop
        // order releases `device_lease` last on any early return or panic.
        let (device_lease, device, queue) =
            DeviceLease::new_shared(raw_handles.0, raw_handles.1, raw_handles.2);

        let limits = device.limits();
        let timestamp_period_ns = if timestamp_query_enabled {
            queue.get_timestamp_period()
        } else {
            0.0
        };

        // Compile the 3 core pointwise/conversion pipelines inside the cold-init window;
        // specialized pipelines (mask, convolve, tonemap, resample, mipmap, SmartRAW) are
        // already naga-validated above and compile lazily via `OnceLock` on first use to
        // avoid eager shader-JIT latency and RSS overhead for unused stages.
        let unary_bgl = [bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)];
        let u8_to_f32 = compile_pipeline(
            &device,
            "libimg-rgba-u8-to-f32",
            RGBA_U8_TO_F32_WGSL,
            "rgba_u8_to_f32",
            &unary_bgl,
        );
        let opchain = compile_pipeline(
            &device,
            "libimg-opchain",
            OPCHAIN_WGSL,
            "opchain",
            &unary_bgl,
        );
        let f32_to_u8 = compile_pipeline(
            &device,
            "libimg-rgba-f32-to-u8",
            RGBA_F32_TO_U8_WGSL,
            "rgba_f32_to_u8",
            &unary_bgl,
        );

        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| {
                ImgError::unsupported(format!("wgpu initial poll failed: {err}"), None)
            })?;

        let cold_init_ns = elapsed_ns_nonzero(validate_elapsed.saturating_add(t_init.elapsed()));

        Ok(Self {
            backend_id: NEXT_BACKEND_ID.fetch_add(1, Ordering::Relaxed),
            adapter_info,
            limits,
            cold_init_ns,
            timestamp_query_enabled,
            timestamp_period_ns,
            mappable_primary_buffers_enabled,
            tuning: GpuTuning::default(),
            pointwise_wg: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D],
            horiz_wg: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D],
            geometry_wg: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D],
            tonemap_wgsl: None,
            rgba_mega_wgsl: None,
            display_export_wgsl: None,
            #[cfg(not(target_arch = "wasm32"))]
            style_pointwise_wgsl: None,
            #[cfg(not(target_arch = "wasm32"))]
            style_spatial_wgsl: None,
            #[cfg(not(target_arch = "wasm32"))]
            style_spatial_horiz_wgsl: None,
            #[cfg(not(target_arch = "wasm32"))]
            geometry_warp_wgsl: None,
            #[cfg(not(target_arch = "wasm32"))]
            m26_pointwise_grade_wgsl: None,
            #[cfg(not(target_arch = "wasm32"))]
            m26_blend_mask_wgsl: None,
            u8_to_f32,
            opchain,
            f32_to_u8,
            masked_lerp: OnceLock::new(),
            convolve_h: OnceLock::new(),
            convolve_v: OnceLock::new(),
            tonemap: OnceLock::new(),
            resample_h: OnceLock::new(),
            resample_v: OnceLock::new(),
            mipmap_2x2: OnceLock::new(),
            bayer_demosaic: OnceLock::new(),
            highlight_recover: OnceLock::new(),
            cfa_denoise: OnceLock::new(),
            xtrans_demosaic: OnceLock::new(),
            raw_denoise: OnceLock::new(),
            ltm_prep: OnceLock::new(),
            ltm_box_h: OnceLock::new(),
            ltm_box_v: OnceLock::new(),
            ltm_apply: OnceLock::new(),
            hot_pixel: OnceLock::new(),
            bayer_rcd: OnceLock::new(),
            bayer_amaze: OnceLock::new(),
            guided_highlight: OnceLock::new(),
            defringe: OnceLock::new(),
            xtrans_directional: OnceLock::new(),
            xtrans_markesteijn: OnceLock::new(),
            dcp_transform: OnceLock::new(),
            burst_align: OnceLock::new(),
            burst_merge: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            cube_lut: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            icc_softproof: OnceLock::new(),
            sharpen: OnceLock::new(),
            rgba_mega: OnceLock::new(),
            sharpen_mega: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            style_pointwise: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            style_spatial: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            style_spatial_horiz: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            geometry_warp: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            m26_pointwise_grade: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            m26_blend_mask: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            m26_spatial_fx: OnceLock::new(),
            display_export: OnceLock::new(),
            queue,
            device,
            device_lease,
        })
    }

    /// Return sanitized metadata about the active `wgpu` adapter.
    #[inline]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.adapter_info
    }

    /// Return the measured one-shot cold initialization latency in nanoseconds (`>= 1`).
    #[inline]
    pub const fn cold_init_ns(&self) -> u64 {
        self.cold_init_ns
    }

    /// Return whether hardware `TIMESTAMP_QUERY` was negotiated on this device.
    #[inline]
    pub const fn timestamp_query_enabled(&self) -> bool {
        self.timestamp_query_enabled
    }

    /// Return whether `MAPPABLE_PRIMARY_BUFFERS` was negotiated on this device.
    #[inline]
    pub const fn mappable_primary_buffers_enabled(&self) -> bool {
        self.mappable_primary_buffers_enabled
    }

    /// Return the probed [`GpuMemoryArchitecture`] of the active adapter.
    #[inline]
    pub const fn memory_architecture(&self) -> GpuMemoryArchitecture {
        self.adapter_info.memory_architecture
    }

    /// Return whether [`GpuStagingMode::Auto`] selects zero-copy primary-buffer staging
    /// (true on unified-memory adapters with `MAPPABLE_PRIMARY_BUFFERS` negotiated).
    #[inline]
    pub const fn uses_zero_copy_staging(&self) -> bool {
        self.mappable_primary_buffers_enabled
            && matches!(
                self.adapter_info.memory_architecture,
                GpuMemoryArchitecture::Unified
            )
    }

    /// Apply validated [`GpuTuning`] (workgroup size, staging policy, and optional
    /// working-set memory budget) to this backend.
    ///
    /// When the adapter-clamped `workgroup_2d` (or derived horizontal-stencil /
    /// geometry-warp threadgroup) differs from the active workgroup (default
    /// `[16, 16]`), the shared-memory-free kernels (`opchain`, `tonemap`,
    /// `rgba_mega`, `style_pointwise`, `style_spatial`, `geometry_warp`,
    /// `m26_pointwise_grade`, `m26_blend_mask`, and
    /// `display_export`) are specialized and re-validated through `naga` (with
    /// all non-`opchain` pipelines still compiled lazily on first use).
    pub fn with_gpu_tuning(mut self, tuning: GpuTuning) -> ImgResult<Self> {
        const DEFAULT_WG: [u32; 2] = [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D];
        tuning.validate()?;
        let pw_wg = tuning.clamp_workgroup_to_limits(&self.limits);
        let h_wg = GpuTuning::clamp_wg_to_limits(
            tuning.horiz_workgroup_2d(&self.adapter_info),
            &self.limits,
        );
        let g_wg = GpuTuning::clamp_wg_to_limits(
            tuning.geometry_workgroup_2d(&self.adapter_info),
            &self.limits,
        );
        if pw_wg != self.pointwise_wg {
            let unary_bgl = [bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)];
            if pw_wg == DEFAULT_WG {
                self.opchain = compile_pipeline(
                    &self.device,
                    "libimg-opchain",
                    OPCHAIN_WGSL,
                    "opchain",
                    &unary_bgl,
                );
                self.tonemap_wgsl = None;
                self.rgba_mega_wgsl = None;
                self.display_export_wgsl = None;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.style_pointwise_wgsl = None;
                    self.style_spatial_wgsl = None;
                    self.m26_pointwise_grade_wgsl = None;
                    self.m26_blend_mask_wgsl = None;
                }
            } else {
                let op_src = specialize_pointwise_workgroup("opchain", OPCHAIN_WGSL, pw_wg)?;
                let tm_src = specialize_pointwise_workgroup("tonemap", TONEMAP_WGSL, pw_wg)?;
                let mega_src = specialize_pointwise_workgroup("rgba_mega", RGBA_MEGA_WGSL, pw_wg)?;
                let disp_src =
                    specialize_pointwise_workgroup("display_export", DISPLAY_EXPORT_WGSL, pw_wg)?;
                #[cfg(not(target_arch = "wasm32"))]
                let spw_src =
                    specialize_pointwise_workgroup("style_pointwise", STYLE_POINTWISE_WGSL, pw_wg)?;
                #[cfg(not(target_arch = "wasm32"))]
                let ssp_src =
                    specialize_pointwise_workgroup("style_spatial", STYLE_SPATIAL_WGSL, pw_wg)?;
                #[cfg(not(target_arch = "wasm32"))]
                let m26_g_src = specialize_pointwise_workgroup(
                    "m26_pointwise_grade",
                    M26_POINTWISE_GRADE_WGSL,
                    pw_wg,
                )?;
                #[cfg(not(target_arch = "wasm32"))]
                let m26_b_src =
                    specialize_pointwise_workgroup("m26_blend_mask", M26_BLEND_MASK_WGSL, pw_wg)?;
                self.opchain = compile_pipeline(
                    &self.device,
                    "libimg-opchain-tuned",
                    &op_src,
                    "opchain",
                    &unary_bgl,
                );
                self.tonemap_wgsl = Some(tm_src);
                self.rgba_mega_wgsl = Some(mega_src);
                self.display_export_wgsl = Some(disp_src);
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.style_pointwise_wgsl = Some(spw_src);
                    self.style_spatial_wgsl = Some(ssp_src);
                    self.m26_pointwise_grade_wgsl = Some(m26_g_src);
                    self.m26_blend_mask_wgsl = Some(m26_b_src);
                }
            }
            self.tonemap = OnceLock::new();
            self.rgba_mega = OnceLock::new();
            self.display_export = OnceLock::new();
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.style_pointwise = OnceLock::new();
                self.style_spatial = OnceLock::new();
                self.m26_pointwise_grade = OnceLock::new();
                self.m26_blend_mask = OnceLock::new();
            }
            self.pointwise_wg = pw_wg;
        }
        if h_wg != self.horiz_wg {
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.style_spatial_horiz_wgsl = if h_wg == DEFAULT_WG {
                    None
                } else {
                    Some(specialize_pointwise_workgroup(
                        "style_spatial",
                        STYLE_SPATIAL_WGSL,
                        h_wg,
                    )?)
                };
                self.style_spatial_horiz = OnceLock::new();
            }
            self.horiz_wg = h_wg;
        }
        if g_wg != self.geometry_wg {
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.geometry_warp_wgsl = if g_wg == DEFAULT_WG {
                    None
                } else {
                    Some(specialize_pointwise_workgroup(
                        "geometry_warp",
                        GEOMETRY_WARP_WGSL,
                        g_wg,
                    )?)
                };
                self.geometry_warp = OnceLock::new();
            }
            self.geometry_wg = g_wg;
        }
        self.tuning = tuning;
        Ok(self)
    }

    /// Return the active [`GpuTuning`] configuration.
    #[inline]
    pub const fn tuning(&self) -> &GpuTuning {
        &self.tuning
    }

    /// Return the active adapter-clamped 2D workgroup used for pointwise
    /// (`opchain`, `tonemap`, `rgba_mega`, `style_pointwise`,
    /// `m26_pointwise_grade`, `m26_blend_mask`, `display_export`)
    /// dispatches.
    #[inline]
    pub const fn effective_pointwise_workgroup_2d(&self) -> [u32; 2] {
        self.pointwise_wg
    }

    /// Return the active adapter-clamped 2D workgroup used for horizontal
    /// separable `style_spatial` passes (e.g. `[32, 8]` on Apple Silicon).
    #[inline]
    pub const fn effective_horiz_workgroup_2d(&self) -> [u32; 2] {
        self.horiz_wg
    }

    /// Return the active adapter-clamped 2D workgroup used for 2D-gather
    /// `geometry_warp` dispatches.
    #[inline]
    pub const fn effective_geometry_workgroup_2d(&self) -> [u32; 2] {
        self.geometry_wg
    }

    /// Return the default tuning- and adapter-derived [`GpuTileConfig`] for this backend.
    #[must_use]
    pub fn recommended_tile_config(&self) -> GpuTileConfig {
        self.tuning.recommended_tile_config(
            &self.adapter_info,
            Some(self.limits.max_texture_dimension_2d),
        )
    }

    /// Return a halo- and footprint-aware [`GpuTileConfig`] tailored to `graph`
    /// on a `width × height` frame using this backend's active [`GpuTuning`].
    pub fn recommended_tile_config_for_graph(
        &self,
        width: u32,
        height: u32,
        graph: &GpuGraph,
    ) -> ImgResult<GpuTileConfig> {
        let halo = graph.required_halo(width, height)?;
        #[cfg(not(target_arch = "wasm32"))]
        let has_style_blur = graph
            .ops
            .iter()
            .any(|op| matches!(op, GpuGraphOp::StyleProfile(p) if p.has_spatial_blur()));
        #[cfg(target_arch = "wasm32")]
        let has_style_blur = false;
        // Input + ping + pong + scratch.a + scratch.b + readback = 96 B/px for spatial style.
        let bpp = if has_style_blur { 96 } else { 64 };
        Ok(self.tuning.recommended_tile_config_for_halo(
            &self.adapter_info,
            halo,
            bpp,
            Some(self.limits.max_texture_dimension_2d),
        ))
    }

    /// Return the active adapter's negotiated `max_texture_dimension_2d` limit.
    #[inline]
    pub const fn max_texture_dimension_2d(&self) -> u32 {
        self.limits.max_texture_dimension_2d
    }

    /// Return the active adapter's effective single storage-buffer byte limit
    /// (`min(max_buffer_size, max_storage_buffer_binding_size)`).
    #[inline]
    pub const fn max_storage_buffer_bytes(&self) -> u64 {
        let a = self.limits.max_buffer_size;
        let b = self.limits.max_storage_buffer_binding_size;
        if a < b { a } else { b }
    }

    /// Return `budget` clamped by `self.tuning().memory_budget_bytes` when set.
    #[must_use]
    pub fn effective_budget(&self, budget: &ResourceBudget) -> ResourceBudget {
        self.tuning.effective_budget(budget)
    }

    #[inline]
    fn plan_limits(&self, external_guided: bool) -> PlanLimits {
        PlanLimits {
            max_wg_per_dim: self.limits.max_compute_workgroups_per_dimension,
            pointwise_wg: self.pointwise_wg,
            horiz_wg: self.horiz_wg,
            geometry_wg: self.geometry_wg,
            max_mega_bytes: self.max_storage_buffer_bytes(),
            external_guided,
        }
    }

    /// Validate and plan `graph` against this backend's exact adapter dispatch limit,
    /// per-buffer storage limit, active tuned pointwise workgroup, and effective
    /// aggregate [`GpuTuning::memory_budget_bytes`].
    pub fn plan_graph(
        &self,
        width: u32,
        height: u32,
        format: GpuImageFormat,
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphPlan> {
        let eff = self.effective_budget(budget);
        let (plan, scratch) =
            graph.plan_with_limits_ext((width, height, format), self.plan_limits(false), &eff)?;
        self.check_plan_storage_limits(&plan, scratch)?;
        Ok(plan)
    }

    fn check_plan_storage_limits(
        &self,
        plan: &GpuGraphPlan,
        scratch: GraphScratchSpec,
    ) -> ImgResult<()> {
        self.check_storage_limit(plan.max_stage_bytes)?;
        self.check_storage_limit(plan.output_bytes)?;
        if plan.max_mask_base_bytes > 0 {
            self.check_storage_limit(plan.max_mask_base_bytes)?;
        }
        for sz in [
            scratch.a,
            scratch.b,
            scratch.c,
            scratch.ca,
            scratch.max_aux_storage,
        ] {
            if sz > 0 {
                self.check_storage_limit(sz)?;
            }
        }
        Ok(())
    }

    #[inline]
    const fn resolve_zero_copy(&self, mode: GpuStagingMode) -> bool {
        let effective = match mode {
            GpuStagingMode::Auto => self.tuning.staging_mode,
            other => other,
        };
        match effective {
            GpuStagingMode::Auto => self.uses_zero_copy_staging(),
            GpuStagingMode::Staged => false,
            GpuStagingMode::ZeroCopy => self.mappable_primary_buffers_enabled,
        }
    }

    #[inline]
    const fn uses_shared_workgroup_convolve(&self) -> bool {
        !matches!(
            self.adapter_info.memory_architecture,
            GpuMemoryArchitecture::Software
        )
    }

    fn masked_lerp_pipeline(&self) -> &CompiledPipeline {
        self.masked_lerp.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-masked-lerp-rgba-f32",
                MASKED_LERP_RGBA_F32_WGSL,
                "masked_lerp_rgba_f32",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, false),
                    bgl_storage(4, true),
                    bgl_storage(5, true),
                    bgl_storage(6, true),
                ],
            )
        })
    }

    fn convolve_h_pipeline(&self) -> &CompiledPipeline {
        self.convolve_h.get_or_init(|| {
            let (label, src) = if self.uses_shared_workgroup_convolve() {
                ("libimg-convolve-h", CONVOLVE_H_WGSL)
            } else {
                ("libimg-convolve-h-direct", CONVOLVE_H_DIRECT_WGSL)
            };
            compile_pipeline(
                &self.device,
                label,
                src,
                "convolve_h",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    fn convolve_v_pipeline(&self) -> &CompiledPipeline {
        self.convolve_v.get_or_init(|| {
            let (label, src) = if self.uses_shared_workgroup_convolve() {
                ("libimg-convolve-v", CONVOLVE_V_WGSL)
            } else {
                ("libimg-convolve-v-direct", CONVOLVE_V_DIRECT_WGSL)
            };
            compile_pipeline(
                &self.device,
                label,
                src,
                "convolve_v",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    fn tonemap_pipeline(&self) -> &CompiledPipeline {
        self.tonemap.get_or_init(|| {
            let src = self.tonemap_wgsl.as_deref().unwrap_or(TONEMAP_WGSL);
            compile_pipeline(
                &self.device,
                "libimg-tonemap",
                src,
                "tonemap",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn resample_h_pipeline(&self) -> &CompiledPipeline {
        self.resample_h.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-resample-h",
                RESAMPLE_H_WGSL,
                "resample_h",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                ],
            )
        })
    }

    fn resample_v_pipeline(&self) -> &CompiledPipeline {
        self.resample_v.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-resample-v",
                RESAMPLE_V_WGSL,
                "resample_v",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                ],
            )
        })
    }

    fn mipmap_2x2_pipeline(&self) -> &CompiledPipeline {
        self.mipmap_2x2.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-mipmap-2x2",
                MIPMAP_2X2_WGSL,
                "mipmap_2x2",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn bayer_demosaic_pipeline(&self) -> &CompiledPipeline {
        self.bayer_demosaic.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-bayer-demosaic",
                BAYER_DEMOSAIC_WGSL,
                "bayer_demosaic",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn highlight_recover_pipeline(&self) -> &CompiledPipeline {
        self.highlight_recover.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-highlight-recover",
                HIGHLIGHT_RECOVER_WGSL,
                "highlight_recover",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn cfa_denoise_pipeline(&self) -> &CompiledPipeline {
        self.cfa_denoise.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-cfa-denoise",
                CFA_DENOISE_WGSL,
                "cfa_denoise",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn xtrans_demosaic_pipeline(&self) -> &CompiledPipeline {
        self.xtrans_demosaic.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-xtrans-demosaic",
                XTRANS_DEMOSAIC_WGSL,
                "xtrans_demosaic",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn raw_denoise_pipeline(&self) -> &CompiledPipeline {
        self.raw_denoise.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-raw-denoise",
                RAW_DENOISE_WGSL,
                "raw_denoise",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn ltm_prep_pipeline(&self) -> &CompiledPipeline {
        self.ltm_prep.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-ltm-prep",
                LTM_PREP_WGSL,
                "ltm_prep",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn ltm_box_h_pipeline(&self) -> &CompiledPipeline {
        self.ltm_box_h.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-ltm-box-h",
                LTM_BOX_H_WGSL,
                "ltm_box_h",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn ltm_box_v_pipeline(&self) -> &CompiledPipeline {
        self.ltm_box_v.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-ltm-box-v",
                LTM_BOX_V_WGSL,
                "ltm_box_v",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn ltm_apply_pipeline(&self) -> &CompiledPipeline {
        self.ltm_apply.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-ltm-apply",
                LTM_APPLY_WGSL,
                "ltm_apply",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    fn hot_pixel_pipeline(&self) -> &CompiledPipeline {
        self.hot_pixel.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-hot-pixel",
                HOT_PIXEL_WGSL,
                "hot_pixel",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn bayer_rcd_pipeline(&self) -> &CompiledPipeline {
        self.bayer_rcd.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-bayer-rcd",
                BAYER_RCD_WGSL,
                "bayer_rcd",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    fn bayer_amaze_pipeline(&self) -> &CompiledPipeline {
        self.bayer_amaze.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-bayer-amaze",
                BAYER_AMAZE_WGSL,
                "bayer_amaze",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                ],
            )
        })
    }

    fn guided_highlight_pipeline(&self) -> &CompiledPipeline {
        self.guided_highlight.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-guided-highlight",
                GUIDED_HIGHLIGHT_WGSL,
                "guided_highlight",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    fn defringe_pipeline(&self) -> &CompiledPipeline {
        self.defringe.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-defringe",
                DEFRINGE_WGSL,
                "defringe",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    fn xtrans_directional_pipeline(&self) -> &CompiledPipeline {
        self.xtrans_directional.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-xtrans-directional",
                XTRANS_DIRECTIONAL_WGSL,
                "xtrans_directional",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    fn xtrans_markesteijn_pipeline(&self) -> &CompiledPipeline {
        self.xtrans_markesteijn.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-xtrans-markesteijn",
                XTRANS_MARKESTEIJN_WGSL,
                "xtrans_markesteijn",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                ],
            )
        })
    }

    fn dcp_transform_pipeline(&self) -> &CompiledPipeline {
        self.dcp_transform.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-dcp-transform",
                DCP_TRANSFORM_WGSL,
                "dcp_transform",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    fn burst_align_pipeline(&self) -> &CompiledPipeline {
        self.burst_align.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-burst-align",
                BURST_ALIGN_WGSL,
                "burst_align",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, false),
                ],
            )
        })
    }

    fn burst_merge_pipeline(&self) -> &CompiledPipeline {
        self.burst_merge.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-burst-merge",
                BURST_MERGE_WGSL,
                "burst_merge",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, false),
                    bgl_storage(4, false),
                    bgl_storage(5, false),
                    bgl_storage(6, false),
                ],
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn cube_lut_pipeline(&self) -> &CompiledPipeline {
        self.cube_lut.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-cube-lut",
                CUBE_LUT_WGSL,
                "cube_lut",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn icc_softproof_pipeline(&self) -> &CompiledPipeline {
        self.icc_softproof.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-icc-softproof",
                ICC_SOFTPROOF_WGSL,
                "icc_softproof",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, false),
                ],
            )
        })
    }

    fn sharpen_pipeline(&self) -> &CompiledPipeline {
        self.sharpen.get_or_init(|| {
            let (label, src) = if self.uses_shared_workgroup_convolve() {
                ("libimg-sharpen", SHARPEN_WGSL)
            } else {
                ("libimg-sharpen-direct", SHARPEN_DIRECT_WGSL)
            };
            compile_pipeline(
                &self.device,
                label,
                src,
                "sharpen",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                ],
            )
        })
    }

    fn rgba_mega_pipeline(&self) -> &CompiledPipeline {
        self.rgba_mega.get_or_init(|| {
            let src = self.rgba_mega_wgsl.as_deref().unwrap_or(RGBA_MEGA_WGSL);
            compile_pipeline(
                &self.device,
                "libimg-rgba-mega",
                src,
                "rgba_mega",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    fn sharpen_mega_pipeline(&self) -> &CompiledPipeline {
        self.sharpen_mega.get_or_init(|| {
            let (label, src) = if self.uses_shared_workgroup_convolve() {
                ("libimg-sharpen-mega", SHARPEN_MEGA_WGSL)
            } else {
                ("libimg-sharpen-mega-direct", SHARPEN_MEGA_DIRECT_WGSL)
            };
            compile_pipeline(
                &self.device,
                label,
                src,
                "sharpen_mega",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                ],
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn style_pointwise_pipeline(&self) -> &CompiledPipeline {
        self.style_pointwise.get_or_init(|| {
            let src = self
                .style_pointwise_wgsl
                .as_deref()
                .unwrap_or(STYLE_POINTWISE_WGSL);
            compile_pipeline(
                &self.device,
                "libimg-style-pointwise",
                src,
                "style_pointwise",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn style_spatial_pipeline(&self) -> &CompiledPipeline {
        self.style_spatial.get_or_init(|| {
            let src = self
                .style_spatial_wgsl
                .as_deref()
                .unwrap_or(STYLE_SPATIAL_WGSL);
            compile_pipeline(
                &self.device,
                "libimg-style-spatial",
                src,
                "style_spatial",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                ],
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn style_spatial_horiz_pipeline(&self) -> &CompiledPipeline {
        if self.horiz_wg == self.pointwise_wg {
            return self.style_spatial_pipeline();
        }
        self.style_spatial_horiz.get_or_init(|| {
            let src = self
                .style_spatial_horiz_wgsl
                .as_deref()
                .unwrap_or(STYLE_SPATIAL_WGSL);
            compile_pipeline(
                &self.device,
                "libimg-style-spatial-horiz",
                src,
                "style_spatial",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                ],
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn geometry_warp_pipeline(&self) -> &CompiledPipeline {
        self.geometry_warp.get_or_init(|| {
            let src = self
                .geometry_warp_wgsl
                .as_deref()
                .unwrap_or(GEOMETRY_WARP_WGSL);
            compile_pipeline(
                &self.device,
                "libimg-geometry-warp",
                src,
                "geometry_warp",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn m26_pointwise_grade_pipeline(&self) -> &CompiledPipeline {
        self.m26_pointwise_grade.get_or_init(|| {
            let src = self
                .m26_pointwise_grade_wgsl
                .as_deref()
                .unwrap_or(M26_POINTWISE_GRADE_WGSL);
            compile_pipeline(
                &self.device,
                "libimg-m26-pointwise-grade",
                src,
                "m26_pointwise_grade",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                ],
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn m26_blend_mask_pipeline(&self) -> &CompiledPipeline {
        self.m26_blend_mask.get_or_init(|| {
            let src = self
                .m26_blend_mask_wgsl
                .as_deref()
                .unwrap_or(M26_BLEND_MASK_WGSL);
            compile_pipeline(
                &self.device,
                "libimg-m26-blend-mask",
                src,
                "m26_blend_mask",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                ],
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn m26_spatial_fx_pipeline(&self) -> &CompiledPipeline {
        self.m26_spatial_fx.get_or_init(|| {
            compile_pipeline(
                &self.device,
                "libimg-m26-spatial-fx",
                M26_SPATIAL_FX_WGSL,
                "m26_spatial_fx",
                &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                    bgl_storage(5, false),
                    bgl_storage(6, false),
                ],
            )
        })
    }

    fn display_export_pipeline(&self) -> &CompiledPipeline {
        self.display_export.get_or_init(|| {
            let src = self
                .display_export_wgsl
                .as_deref()
                .unwrap_or(DISPLAY_EXPORT_WGSL);
            compile_pipeline(
                &self.device,
                "libimg-display-export",
                src,
                "display_export",
                &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
            )
        })
    }

    fn warm_ltm_pipelines(&self) {
        let _ = (
            self.ltm_prep_pipeline(),
            self.ltm_box_h_pipeline(),
            self.ltm_box_v_pipeline(),
            self.ltm_apply_pipeline(),
            self.tonemap_pipeline(),
        );
    }

    fn warm_graph_pipelines(&self, graph: &GpuGraph) {
        for seg in partition_graph_segments(&graph.ops, self.max_storage_buffer_bytes()) {
            let op = match seg {
                GraphSegment::Single(idx) => &graph.ops[idx],
                GraphSegment::FusedPointwise { .. } => {
                    let _ = self.rgba_mega_pipeline();
                    continue;
                }
                GraphSegment::FusedSharpen { .. } => {
                    let _ = self.sharpen_pipeline();
                    let _ = self.sharpen_mega_pipeline();
                    continue;
                }
            };
            match op {
                GpuGraphOp::OpChain(_) => {}
                GpuGraphOp::ToneMap(_) | GpuGraphOp::ToneMapRolloff(_) => {
                    let _ = self.tonemap_pipeline();
                }
                GpuGraphOp::LocalToneMap(p) => {
                    if p.is_local_noop() {
                        let _ = self.tonemap_pipeline();
                    } else {
                        self.warm_ltm_pipelines();
                    }
                }
                GpuGraphOp::LocalToneMapRolloff(p) => {
                    if p.is_local_noop() {
                        let _ = self.tonemap_pipeline();
                    } else {
                        self.warm_ltm_pipelines();
                    }
                }
                GpuGraphOp::HighlightRecover(p) => {
                    if p.mode == GpuHighlightRecoveryMode::Guided {
                        let _ = self.guided_highlight_pipeline();
                    } else {
                        let _ = self.highlight_recover_pipeline();
                    }
                }
                GpuGraphOp::HotPixel(_) => {
                    let _ = self.hot_pixel_pipeline();
                }
                GpuGraphOp::Defringe(_) => {
                    let _ = self.defringe_pipeline();
                }
                GpuGraphOp::CfaDenoise(_) => {
                    let _ = self.cfa_denoise_pipeline();
                }
                GpuGraphOp::DcpTransform(_) => {
                    let _ = self.dcp_transform_pipeline();
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::CubeLut(_) => {
                    let _ = self.cube_lut_pipeline();
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::SoftProof(_) => {
                    let _ = self.icc_softproof_pipeline();
                }
                GpuGraphOp::Sharpen(_) => {
                    let _ = self.sharpen_pipeline();
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::StyleProfile(p) => {
                    let _ = self.style_pointwise_pipeline();
                    if p.has_spatial_blur() {
                        let _ = self.style_spatial_pipeline();
                        let _ = self.style_spatial_horiz_pipeline();
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::Geometry(_) => {
                    let _ = self.geometry_warp_pipeline();
                }
                GpuGraphOp::XTransDemosaic(p) => match p.algorithm {
                    GpuXTransAlgorithm::Bilinear => {
                        let _ = self.xtrans_demosaic_pipeline();
                    }
                    GpuXTransAlgorithm::Directional => {
                        let _ = self.xtrans_directional_pipeline();
                    }
                    GpuXTransAlgorithm::Markesteijn => {
                        let _ = self.xtrans_markesteijn_pipeline();
                    }
                },
                GpuGraphOp::RawDenoise(_) => {
                    let _ = self.raw_denoise_pipeline();
                }
                GpuGraphOp::SeparableConvolve { .. } => {
                    let _ = self.convolve_h_pipeline();
                    let _ = self.convolve_v_pipeline();
                }
                GpuGraphOp::MaskedLerp { .. } => {
                    let _ = self.masked_lerp_pipeline();
                }
                GpuGraphOp::Resample { .. } => {
                    let _ = self.resample_h_pipeline();
                    let _ = self.resample_v_pipeline();
                }
                GpuGraphOp::Mipmap2x2 => {
                    let _ = self.mipmap_2x2_pipeline();
                }
                GpuGraphOp::BayerDemosaic(p) => match p.algorithm {
                    GpuBayerAlgorithm::Bilinear | GpuBayerAlgorithm::MalvarHeCutler => {
                        let _ = self.bayer_demosaic_pipeline();
                    }
                    GpuBayerAlgorithm::Rcd => {
                        let _ = self.bayer_rcd_pipeline();
                    }
                    GpuBayerAlgorithm::Amaze => {
                        let _ = self.bayer_amaze_pipeline();
                    }
                    GpuBayerAlgorithm::DualRcdAmaze => {
                        let _ = (self.bayer_rcd_pipeline(), self.bayer_amaze_pipeline());
                    }
                },
            }
        }
    }

    /// Convert RGBA8 pixels (`width * height * 4` bytes) to normalized `[0.0, 1.0]` RGBA `f32`
    /// on the GPU.
    pub fn rgba_u8_to_f32(
        &self,
        width: u32,
        height: u32,
        src_rgba8: &[u8],
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<[f32; 4]>>> {
        let pixels = self.validate_frame_dims(width, height, budget)?;
        let src_len = checked_packed_u8_len(pixels, 4)?;
        if src_rgba8.len() != src_len {
            return Err(ImgError::malformed_bounds(
                "rgba_u8_to_f32 source byte length mismatch",
                None,
                src_len as u64,
                src_rgba8.len() as u64,
            ));
        }
        let f32_bytes = checked_rgba_f32_bytes(pixels)?;
        let ledger = GpuVramLedger::new();
        let src_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-src-rgba8",
            src_rgba8,
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        let dst_buf = self.alloc_buffer(
            &ledger,
            "libimg-dst-rgba-f32",
            f32_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let readback = self.alloc_buffer(
            &ledger,
            "libimg-readback-f32",
            f32_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            budget,
        )?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-rgba-u8-to-f32-enc"),
            });
        let mut transient = Vec::new();
        {
            let mut ectx = EncodeCtx {
                encoder: &mut encoder,
                ledger: &ledger,
                transient: &mut transient,
                budget,
            };
            self.encode_u8_to_f32(
                &mut ectx,
                (width, height, 4),
                &src_buf.buffer,
                &dst_buf.buffer,
            )?;
        }
        encoder.copy_buffer_to_buffer(&dst_buf.buffer, 0, &readback.buffer, 0, f32_bytes);
        self.queue.submit(Some(encoder.finish()));
        drop(transient);
        drop(src_buf);
        drop(dst_buf);

        let data =
            self.map_read_rgba_f32_vec(&ledger, &readback.buffer, f32_bytes, pixels as usize)?;
        drop(readback);
        self.poll_wait()?;

        Ok(GpuExecOutput {
            data,
            stats: ledger.snapshot(),
        })
    }

    /// Quantize normalized RGBA `f32` pixels (`width * height` elements) to RGBA8 bytes on the GPU.
    pub fn rgba_f32_to_u8(
        &self,
        width: u32,
        height: u32,
        src_rgba: &[[f32; 4]],
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<u8>>> {
        self.pack_f32_to_u8(width, height, 4, src_rgba, budget)
    }

    /// Quantize normalized RGBA `f32` pixels to either tightly packed RGB8 (`channels = 3`) or
    /// RGBA8 (`channels = 4`) on the GPU.
    pub fn pack_f32_to_u8(
        &self,
        width: u32,
        height: u32,
        channels: u32,
        src_rgba: &[[f32; 4]],
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<u8>>> {
        validate_u8_channels(channels)?;
        let pixels = self.validate_frame_dims(width, height, budget)?;
        if src_rgba.len() as u64 != pixels {
            return Err(ImgError::malformed_bounds(
                "pack_f32_to_u8 source pixel count mismatch",
                None,
                pixels,
                src_rgba.len() as u64,
            ));
        }
        let dst_len = checked_packed_u8_len(pixels, channels)?;
        let dst_aligned = align_up_copy(dst_len as u64)?;
        let ledger = GpuVramLedger::new();
        let src_bytes: &[u8] = bytemuck::cast_slice(src_rgba);
        let src_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-src-rgba-f32",
            src_bytes,
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        let dst_buf = self.alloc_buffer(
            &ledger,
            "libimg-dst-u8",
            dst_aligned,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let readback = self.alloc_buffer(
            &ledger,
            "libimg-readback-u8",
            dst_aligned,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            budget,
        )?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-f32-to-u8-enc"),
            });
        let mut transient = Vec::new();
        {
            let mut ectx = EncodeCtx {
                encoder: &mut encoder,
                ledger: &ledger,
                transient: &mut transient,
                budget,
            };
            self.encode_f32_to_u8(
                &mut ectx,
                (width, height, channels),
                &src_buf.buffer,
                &dst_buf.buffer,
            )?;
        }
        encoder.copy_buffer_to_buffer(&dst_buf.buffer, 0, &readback.buffer, 0, dst_aligned);
        self.queue.submit(Some(encoder.finish()));
        drop(transient);
        drop(src_buf);
        drop(dst_buf);

        let data = self.map_read_vec(&ledger, &readback.buffer, dst_aligned, dst_len)?;
        drop(readback);
        self.poll_wait()?;
        Ok(GpuExecOutput {
            data,
            stats: ledger.snapshot(),
        })
    }

    /// Execute a GPU-resident chain of [`GpuStage`]s over RGBA `f32` pixels using two ping-pong
    /// `STORAGE` buffers (`0` intermediate readbacks; single upload + single readback).
    pub fn execute_chain_rgba_f32(
        &self,
        width: u32,
        height: u32,
        src_rgba: &[[f32; 4]],
        stages: &[GpuStage],
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<[f32; 4]>>> {
        let pixels = self.validate_frame_dims(width, height, budget)?;
        if src_rgba.len() as u64 != pixels {
            return Err(ImgError::malformed_bounds(
                "execute_chain_rgba_f32 source pixel count mismatch",
                None,
                pixels,
                src_rgba.len() as u64,
            ));
        }
        validate_stages_for_frame(stages, width, height)?;

        let f32_bytes = checked_rgba_f32_bytes(pixels)?;
        let ledger = GpuVramLedger::new();
        let src_bytes: &[u8] = bytemuck::cast_slice(src_rgba);
        let ping = self.upload_storage_bytes(
            &ledger,
            "libimg-ping-f32",
            src_bytes,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            budget,
        )?;
        let pong = if stages.is_empty() {
            None
        } else {
            Some(self.alloc_buffer(
                &ledger,
                "libimg-pong-f32",
                f32_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::STORAGE,
                budget,
            )?)
        };
        let readback = self.alloc_buffer(
            &ledger,
            "libimg-chain-f32-readback",
            f32_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            budget,
        )?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-chain-f32-enc"),
            });
        let mut transient = Vec::new();
        let final_is_pong = if let Some(ref pong_buf) = pong {
            let mut ectx = EncodeCtx {
                encoder: &mut encoder,
                ledger: &ledger,
                transient: &mut transient,
                budget,
            };
            self.encode_stage_chain(
                &mut ectx,
                (width, height, f32_bytes),
                [&ping.buffer, &pong_buf.buffer],
                stages,
            )? == 1
        } else {
            false
        };
        let final_buf = match (final_is_pong, pong.as_ref()) {
            (true, Some(p)) => &p.buffer,
            _ => &ping.buffer,
        };
        encoder.copy_buffer_to_buffer(final_buf, 0, &readback.buffer, 0, f32_bytes);
        self.queue.submit(Some(encoder.finish()));
        drop(transient);
        drop(pong);
        drop(ping);

        let data =
            self.map_read_rgba_f32_vec(&ledger, &readback.buffer, f32_bytes, pixels as usize)?;
        drop(readback);
        self.poll_wait()?;
        Ok(GpuExecOutput {
            data,
            stats: ledger.snapshot(),
        })
    }

    /// Execute a compiled [`CompiledOpChain`] over RGBA `f32` pixels on the GPU.
    pub fn execute_opchain_f32(
        &self,
        width: u32,
        height: u32,
        src_rgba: &[[f32; 4]],
        compiled: &CompiledOpChain,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<[f32; 4]>>> {
        let stages = lower_compiled_opchain(compiled)?;
        self.execute_chain_rgba_f32(width, height, src_rgba, &stages, budget)
    }

    /// Execute separable 2D convolution (`convolve_h` + `convolve_v`) over GPU-resident ping-pong
    /// buffers with zero intermediate host readback.
    pub fn execute_separable_convolve_f32(
        &self,
        width: u32,
        height: u32,
        src_rgba: &[[f32; 4]],
        weights: &[f32],
        border: BorderMode,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<[f32; 4]>>> {
        let stage = GpuStage::SeparableConvolve {
            weights: weights.to_vec(),
            border,
        };
        self.execute_chain_rgba_f32(width, height, src_rgba, &[stage], budget)
    }

    /// Execute sparse `64x64` masked linear interpolation between `base_rgba` and `edited_rgba`,
    /// dispatching workgroups strictly for non-`Empty` tiles and skipping all `Empty` tiles.
    pub fn execute_masked_lerp_f32(
        &self,
        width: u32,
        height: u32,
        base_rgba: &[[f32; 4]],
        edited_rgba: &[[f32; 4]],
        mask: &Mask,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, GpuSparseDispatchStats)> {
        let pixels = self.validate_frame_dims(width, height, budget)?;
        if mask.dims() != (width, height) {
            return Err(ImgError::malformed(
                format!(
                    "mask dims {:?} do not match image dims ({width}, {height})",
                    mask.dims()
                ),
                None,
            ));
        }
        if base_rgba.len() as u64 != pixels || edited_rgba.len() as u64 != pixels {
            return Err(ImgError::malformed_bounds(
                "execute_masked_lerp_f32 buffer pixel count mismatch",
                None,
                pixels,
                base_rgba.len().min(edited_rgba.len()) as u64,
            ));
        }

        let f32_bytes = checked_rgba_f32_bytes(pixels)?;
        let ledger = GpuVramLedger::new();
        let base_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-mask-base",
            bytemuck::cast_slice(base_rgba),
            wgpu::BufferUsages::COPY_SRC,
            budget,
        )?;
        let edit_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-mask-edited",
            bytemuck::cast_slice(edited_rgba),
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        let dst_buf = self.alloc_buffer(
            &ledger,
            "libimg-mask-dst",
            f32_bytes,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let readback = self.alloc_buffer(
            &ledger,
            "libimg-mask-readback",
            f32_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            budget,
        )?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-masked-lerp-enc"),
            });
        // Seed dst from base on-device (GPU->GPU copy) so skipped Empty tiles keep exact base.
        encoder.copy_buffer_to_buffer(&base_buf.buffer, 0, &dst_buf.buffer, 0, f32_bytes);
        let mut transient = Vec::new();
        let (total_tiles, active_tiles, empty_tiles) = {
            let mut ectx = EncodeCtx {
                encoder: &mut encoder,
                ledger: &ledger,
                transient: &mut transient,
                budget,
            };
            self.encode_masked_lerp(
                &mut ectx,
                (width, height),
                (&base_buf.buffer, &edit_buf.buffer, &dst_buf.buffer),
                mask,
            )?
        };
        encoder.copy_buffer_to_buffer(&dst_buf.buffer, 0, &readback.buffer, 0, f32_bytes);
        self.queue.submit(Some(encoder.finish()));
        drop(transient);
        drop(dst_buf);
        drop(edit_buf);
        drop(base_buf);

        let data =
            self.map_read_rgba_f32_vec(&ledger, &readback.buffer, f32_bytes, pixels as usize)?;
        drop(readback);
        self.poll_wait()?;
        let sparse_stats = GpuSparseDispatchStats {
            total_tiles,
            active_tiles_dispatched: active_tiles,
            empty_tiles_skipped: empty_tiles,
            transfer: ledger.snapshot(),
        };
        Ok((data, sparse_stats))
    }

    /// Execute a full `RGBA8 -> f32 -> [GpuStage; K] -> RGBA8` pipeline from pageable host memory
    /// with a single upload, GPU-resident ping-pong buffers (`0` intermediate readbacks), and a
    /// single readback.
    pub fn execute_chain_rgba8(
        &self,
        width: u32,
        height: u32,
        src_rgba8: &[u8],
        stages: &[GpuStage],
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<u8>>> {
        self.execute_chain_packed_u8(width, height, 4, src_rgba8, stages, budget)
    }

    /// Execute a full `packed u8 (RGB8/RGBA8) -> f32 -> [GpuStage; K] -> packed u8` pipeline from
    /// pageable host memory with a single H2D upload and a single D2H readback.
    pub fn execute_chain_packed_u8(
        &self,
        width: u32,
        height: u32,
        channels: u32,
        src_u8: &[u8],
        stages: &[GpuStage],
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<u8>>> {
        validate_u8_channels(channels)?;
        let pixels = self.validate_frame_dims(width, height, budget)?;
        let byte_len = checked_packed_u8_len(pixels, channels)?;
        if src_u8.len() != byte_len {
            return Err(ImgError::malformed_bounds(
                "execute_chain_packed_u8 source byte length mismatch",
                None,
                byte_len as u64,
                src_u8.len() as u64,
            ));
        }
        validate_stages_for_frame(stages, width, height)?;

        let u8_aligned = align_up_copy(byte_len as u64)?;
        let f32_bytes = checked_rgba_f32_bytes(pixels)?;
        let ledger = GpuVramLedger::new();

        let src_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-chain-src-u8",
            src_u8,
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        let ping = self.alloc_buffer(
            &ledger,
            "libimg-chain-ping-f32",
            f32_bytes,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let pong = if stages.is_empty() {
            None
        } else {
            Some(self.alloc_buffer(
                &ledger,
                "libimg-chain-pong-f32",
                f32_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::STORAGE,
                budget,
            )?)
        };
        let dst_buf = self.alloc_buffer(
            &ledger,
            "libimg-chain-dst-u8",
            u8_aligned,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let readback = self.alloc_buffer(
            &ledger,
            "libimg-chain-readback-u8",
            u8_aligned,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            budget,
        )?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-chain-pageable-enc"),
            });
        let mut transient = Vec::new();
        {
            let mut ectx = EncodeCtx {
                encoder: &mut encoder,
                ledger: &ledger,
                transient: &mut transient,
                budget,
            };
            self.encode_u8_to_f32(
                &mut ectx,
                (width, height, channels),
                &src_buf.buffer,
                &ping.buffer,
            )?;
            let final_is_pong = if let Some(ref pong_buf) = pong {
                self.encode_stage_chain(
                    &mut ectx,
                    (width, height, f32_bytes),
                    [&ping.buffer, &pong_buf.buffer],
                    stages,
                )? == 1
            } else {
                false
            };
            let final_f32 = match (final_is_pong, pong.as_ref()) {
                (true, Some(p)) => &p.buffer,
                _ => &ping.buffer,
            };
            self.encode_f32_to_u8(
                &mut ectx,
                (width, height, channels),
                final_f32,
                &dst_buf.buffer,
            )?;
        }
        encoder.copy_buffer_to_buffer(&dst_buf.buffer, 0, &readback.buffer, 0, u8_aligned);
        self.queue.submit(Some(encoder.finish()));
        drop(transient);
        drop(dst_buf);
        drop(pong);
        drop(ping);
        drop(src_buf);

        let data = self.map_read_vec(&ledger, &readback.buffer, u8_aligned, byte_len)?;
        black_box(data.as_slice());
        drop(readback);
        self.poll_wait()?;

        Ok(GpuExecOutput {
            data,
            stats: ledger.snapshot(),
        })
    }
}

/// Packed `u8` (RGB8 or RGBA8) source surface for GPU execution.
#[derive(Debug, Clone, Copy)]
pub struct PackedU8Input<'a> {
    /// Frame width in pixels (`>= 1`).
    pub width: u32,
    /// Frame height in pixels (`>= 1`).
    pub height: u32,
    /// Packed channel count (`3` for RGB8, `4` for RGBA8).
    pub channels: u32,
    /// Tightly packed `u8` samples (`width * height * channels` bytes).
    pub bytes: &'a [u8],
}

impl WgpuBackend {
    /// Execute a full `packed u8 (RGB8/RGBA8) -> f32 -> [GpuStage; K] -> packed u8` pipeline using
    /// a persistent pre-allocated [`PinnedStagingRing`] (`MAP_WRITE`/`MAP_READ`).
    pub fn execute_chain_packed_u8_pinned(
        &self,
        staging: &mut PinnedStagingRing,
        input: PackedU8Input<'_>,
        stages: &[GpuStage],
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<u8>>> {
        let PackedU8Input {
            width,
            height,
            channels,
            bytes: src_u8,
        } = input;
        if staging.owner_backend_id != self.backend_id {
            return Err(ImgError::unsupported(
                "PinnedStagingRing was created on a different WgpuBackend device",
                None,
            ));
        }
        validate_u8_channels(channels)?;
        let pixels = self.validate_frame_dims(width, height, budget)?;
        let byte_len = checked_packed_u8_len(pixels, channels)?;
        if src_u8.len() != byte_len {
            return Err(ImgError::malformed_bounds(
                "execute_chain_packed_u8_pinned source byte length mismatch",
                None,
                byte_len as u64,
                src_u8.len() as u64,
            ));
        }
        validate_stages_for_frame(stages, width, height)?;

        let u8_aligned = align_up_copy(byte_len as u64)?;
        let f32_bytes = checked_rgba_f32_bytes(pixels)?;
        staging.ensure_capacity(self, u8_aligned, u8_aligned, budget)?;
        staging.ensure_upload_mapped(self)?;

        // Account staging ring occupancy + device buffers against a single per-call ledger.
        let ledger = GpuVramLedger::new();
        let ring_bytes = staging
            .upload_capacity
            .checked_add(staging.readback_capacity)
            .ok_or_else(|| {
                ImgError::overflow(
                    "gpu_pinned_ring_bytes",
                    Some(staging.upload_capacity),
                    Some(staging.readback_capacity),
                )
            })?;
        ledger.record_alloc(ring_bytes, budget)?;

        let exec_res = (|| -> ImgResult<Vec<u8>> {
            let src_buf = self.alloc_buffer(
                &ledger,
                "libimg-pinned-src-u8",
                u8_aligned,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::STORAGE,
                budget,
            )?;
            let ping = self.alloc_buffer(
                &ledger,
                "libimg-pinned-ping-f32",
                f32_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::STORAGE,
                budget,
            )?;
            let pong = if stages.is_empty() {
                None
            } else {
                Some(self.alloc_buffer(
                    &ledger,
                    "libimg-pinned-pong-f32",
                    f32_bytes,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    BufAllocOpts::STORAGE,
                    budget,
                )?)
            };
            let dst_buf = self.alloc_buffer(
                &ledger,
                "libimg-pinned-dst-u8",
                u8_aligned,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                BufAllocOpts::STORAGE,
                budget,
            )?;

            // Copy host bytes directly into the persistent MAP_WRITE upload buffer.
            {
                let mut view = staging
                    .upload
                    .buffer
                    .slice(..u8_aligned)
                    .get_mapped_range_mut()
                    .map_err(|err| {
                        ImgError::unsupported(
                            format!("wgpu get_mapped_range_mut failed: {err}"),
                            None,
                        )
                    })?;
                view.slice(..byte_len).copy_from_slice(src_u8);
                if (byte_len as u64) < u8_aligned {
                    view.slice(byte_len..).fill(0);
                }
            }
            staging.upload.buffer.unmap();
            staging.upload_mapped = false;
            ledger.record_h2d(u8_aligned);

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("libimg-chain-pinned-enc"),
                });
            encoder.copy_buffer_to_buffer(
                &staging.upload.buffer,
                0,
                &src_buf.buffer,
                0,
                u8_aligned,
            );

            let mut transient = Vec::new();
            {
                let mut ectx = EncodeCtx {
                    encoder: &mut encoder,
                    ledger: &ledger,
                    transient: &mut transient,
                    budget,
                };
                self.encode_u8_to_f32(
                    &mut ectx,
                    (width, height, channels),
                    &src_buf.buffer,
                    &ping.buffer,
                )?;
                let final_is_pong = if let Some(ref pong_buf) = pong {
                    self.encode_stage_chain(
                        &mut ectx,
                        (width, height, f32_bytes),
                        [&ping.buffer, &pong_buf.buffer],
                        stages,
                    )? == 1
                } else {
                    false
                };
                let final_f32 = match (final_is_pong, pong.as_ref()) {
                    (true, Some(p)) => &p.buffer,
                    _ => &ping.buffer,
                };
                self.encode_f32_to_u8(
                    &mut ectx,
                    (width, height, channels),
                    final_f32,
                    &dst_buf.buffer,
                )?;
            }
            encoder.copy_buffer_to_buffer(
                &dst_buf.buffer,
                0,
                &staging.readback.buffer,
                0,
                u8_aligned,
            );
            self.queue.submit(Some(encoder.finish()));
            drop(transient);
            drop(dst_buf);
            drop(pong);
            drop(ping);
            drop(src_buf);

            // Synchronously map readback AND re-arm upload mapping in one poll cycle.
            let (r_tx, r_rx) = mpsc::channel();
            staging.readback.buffer.slice(..u8_aligned).map_async(
                wgpu::MapMode::Read,
                move |res| {
                    let _ = r_tx.send(res);
                },
            );
            let (w_tx, w_rx) = mpsc::channel();
            staging
                .upload
                .buffer
                .slice(..)
                .map_async(wgpu::MapMode::Write, move |res| {
                    let _ = w_tx.send(res);
                });
            if let Err(poll_err) = self.poll_wait() {
                staging.readback.buffer.unmap();
                staging.upload.buffer.unmap();
                staging.upload_mapped = false;
                return Err(poll_err);
            }
            let w_res = recv_map_result(&w_rx, "pinned upload re-arm");
            staging.upload_mapped = w_res.is_ok();
            if let Err(r_err) = recv_map_result(&r_rx, "pinned readback map") {
                staging.readback.buffer.unmap();
                return Err(r_err);
            }
            let range_res = staging
                .readback
                .buffer
                .slice(..u8_aligned)
                .get_mapped_range()
                .map_err(|err| {
                    ImgError::unsupported(format!("wgpu get_mapped_range failed: {err}"), None)
                });
            let data = match range_res {
                Ok(mapped) => {
                    let out = mapped[..byte_len].to_vec();
                    black_box(out.as_slice());
                    drop(mapped);
                    staging.readback.buffer.unmap();
                    out
                }
                Err(err) => {
                    staging.readback.buffer.unmap();
                    return Err(err);
                }
            };
            ledger.record_d2h(byte_len as u64);

            w_res?;
            Ok(data)
        })();

        ledger.record_free(ring_bytes);
        let data = exec_res?;
        Ok(GpuExecOutput {
            data,
            stats: ledger.snapshot(),
        })
    }

    /// Measure the full 3-number core GPU timing breakdown (`t_cold_init_ns`,
    /// `t_kernel_pipelined_ns`, `t_e2e_host_pageable_ns`, `t_e2e_host_pinned_ns`,
    /// `t_e2e_unified_shared_ns`) plus `t_chain_k_ns` and exact single-upload/single-readback
    /// [`GpuTransferStats`], destroying all GPU buffers before returning (`vram_live_bytes == 0`).
    pub fn measure_three_number_timing(
        &self,
        req: &GpuBenchmarkRequest<'_>,
    ) -> ImgResult<GpuBenchmarkReport> {
        validate_u8_channels(req.channels)?;
        let pixels = self.validate_frame_dims(req.width, req.height, req.budget)?;
        let byte_len = checked_packed_u8_len(pixels, req.channels)?;
        if req.src_u8.len() != byte_len {
            return Err(ImgError::malformed_bounds(
                "GpuBenchmarkRequest src_u8 byte length mismatch",
                None,
                byte_len as u64,
                req.src_u8.len() as u64,
            ));
        }
        if req.kernel_stages.is_empty() {
            return Err(ImgError::malformed(
                "GpuBenchmarkRequest.kernel_stages must be non-empty",
                None,
            ));
        }
        if req.chain_stages.is_empty() {
            return Err(ImgError::malformed(
                "GpuBenchmarkRequest.chain_stages must be non-empty",
                None,
            ));
        }
        validate_stages_for_frame(req.kernel_stages, req.width, req.height)?;
        validate_stages_for_frame(req.chain_stages, req.width, req.height)?;

        let frame_lag = req.frame_lag.max(1);

        // 1. Steady-state pipelined kernel latency over already GPU-resident buffers (0 H2D/D2H).
        let (t_kernel_pipelined_ns, used_timestamp_query, kernel_peak_bytes) =
            self.measure_resident_kernel_ns(req, frame_lag)?;
        let mut overall_vram_peak = kernel_peak_bytes;

        // 2. End-to-end latency over pageable host memory (write_buffer + compute + fresh MAP_READ).
        let t_page = Instant::now();
        let pageable_out = self.execute_chain_packed_u8(
            req.width,
            req.height,
            req.channels,
            req.src_u8,
            req.kernel_stages,
            req.budget,
        )?;
        black_box(pageable_out.data.as_slice());
        let t_e2e_host_pageable_ns = elapsed_ns_nonzero(t_page.elapsed());
        overall_vram_peak = overall_vram_peak.max(pageable_out.stats.vram_peak_bytes);
        drop(pageable_out);

        // 3. End-to-end latency over pre-allocated persistent MAP_WRITE/MAP_READ pinned staging.
        let packed_in = PackedU8Input {
            width: req.width,
            height: req.height,
            channels: req.channels,
            bytes: req.src_u8,
        };
        let mut ring = PinnedStagingRing::new(self, byte_len as u64, byte_len as u64, req.budget)?;
        let t_pin = Instant::now();
        let pinned_out = self.execute_chain_packed_u8_pinned(
            &mut ring,
            packed_in,
            req.kernel_stages,
            req.budget,
        )?;
        black_box(pinned_out.data.as_slice());
        let t_e2e_host_pinned_ns = elapsed_ns_nonzero(t_pin.elapsed());
        overall_vram_peak = overall_vram_peak.max(pinned_out.stats.vram_peak_bytes);
        drop(pinned_out);

        // 4. Unified shared-memory path (recorded only on genuine unified-memory GPU adapters).
        let t_e2e_unified_shared_ns = if self.adapter_info.unified_memory {
            let t_uni = Instant::now();
            let uni_out = if self.mappable_primary_buffers_enabled {
                self.execute_chain_packed_u8_zero_copy(packed_in, req.kernel_stages, req.budget)?
            } else {
                self.execute_chain_packed_u8_pinned(
                    &mut ring,
                    packed_in,
                    req.kernel_stages,
                    req.budget,
                )?
            };
            black_box(uni_out.data.as_slice());
            overall_vram_peak = overall_vram_peak.max(uni_out.stats.vram_peak_bytes);
            Some(elapsed_ns_nonzero(t_uni.elapsed()))
        } else {
            None
        };

        // 5. K-stage GPU-resident ping-pong chain: 1 H2D upload, K dispatches (0 intermediate
        //    readbacks), 1 D2H readback. Measured over the warm persistent pinned ring, then the
        //    ring is explicitly destroyed so residual live GPU memory is strictly 0.
        let t_chain = Instant::now();
        let chain_out = self.execute_chain_packed_u8_pinned(
            &mut ring,
            packed_in,
            req.chain_stages,
            req.budget,
        )?;
        black_box(chain_out.data.as_slice());
        let t_chain_k_ns = elapsed_ns_nonzero(t_chain.elapsed());

        ring.destroy();
        self.poll_wait()?;

        let mut transfer = chain_out.stats;
        transfer.vram_peak_bytes = transfer.vram_peak_bytes.max(overall_vram_peak);

        let chain_k: usize = req.chain_stages.iter().map(GpuStage::kernel_count).sum();
        let timing = GpuTimingBreakdown {
            t_cold_init_ns: self.cold_init_ns.max(1),
            t_kernel_pipelined_ns,
            t_e2e_host_pageable_ns,
            t_e2e_host_pinned_ns,
            t_e2e_unified_shared_ns,
            t_chain_k_ns: Some(t_chain_k_ns),
        };

        Ok(GpuBenchmarkReport {
            adapter: self.adapter_info.clone(),
            timing,
            transfer,
            chain_k: u32::try_from(chain_k).unwrap_or(u32::MAX),
            used_timestamp_query,
            output_u8: chain_out.data,
        })
    }

    fn measure_resident_kernel_ns(
        &self,
        req: &GpuBenchmarkRequest<'_>,
        frame_lag: u32,
    ) -> ImgResult<(u64, bool, u64)> {
        let width = req.width;
        let height = req.height;
        let channels = req.channels;
        let src_u8 = req.src_u8;
        let stages = req.kernel_stages;
        let budget = req.budget;
        let pixels = u64::from(width) * u64::from(height);
        let f32_bytes = checked_rgba_f32_bytes(pixels)?;
        let ledger = GpuVramLedger::new();

        // Pre-populate ping buffer on GPU and synchronize completely before starting kernel timer.
        let src_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-kern-src-u8",
            src_u8,
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        let ping = self.alloc_buffer(
            &ledger,
            "libimg-kern-ping-f32",
            f32_bytes,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let pong = self.alloc_buffer(
            &ledger,
            "libimg-kern-pong-f32",
            f32_bytes,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::STORAGE,
            budget,
        )?;

        {
            let mut init_enc =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("libimg-kern-resident-seed"),
                    });
            let mut init_tmp = Vec::new();
            {
                let mut ectx = EncodeCtx {
                    encoder: &mut init_enc,
                    ledger: &ledger,
                    transient: &mut init_tmp,
                    budget,
                };
                self.encode_u8_to_f32(
                    &mut ectx,
                    (width, height, channels),
                    &src_buf.buffer,
                    &ping.buffer,
                )?;
            }
            self.queue.submit(Some(init_enc.finish()));
            self.poll_wait()?;
        }
        drop(src_buf);

        // Optional GPU timestamp query resources (2 x u64 = 16 bytes) bounding the pipelined batch.
        let ts_resources = if self.timestamp_query_enabled
            && self.timestamp_period_ns.is_finite()
            && self.timestamp_period_ns > 0.0
        {
            let qs = self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("libimg-kern-timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve = self.alloc_buffer(
                &ledger,
                "libimg-kern-ts-resolve",
                16,
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                BufAllocOpts::HOST_OR_UNIFORM,
                budget,
            )?;
            let rb = self.alloc_buffer(
                &ledger,
                "libimg-kern-ts-readback",
                16,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::HOST_OR_UNIFORM,
                budget,
            )?;
            Some((qs, resolve, rb))
        } else {
            None
        };

        // Pre-upload stage uniform/weight/mask buffers (and optional MaskedLerp base snapshot)
        // and flush pending queue writes so the timed submit contains strictly GPU-resident
        // compute dispatches even on the non-TIMESTAMP_QUERY wall-clock fallback.
        let prepared = self.prepare_stages(&ledger, width, height, stages, budget)?;
        let shared_mask_base = if prepared
            .iter()
            .any(|s| matches!(s, PreparedStage::MaskedLerp(_)))
        {
            let snap = self.alloc_buffer(
                &ledger,
                "libimg-kern-mask-base",
                f32_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::STORAGE,
                budget,
            )?;
            let mut snap_enc =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("libimg-kern-mask-base-enc"),
                    });
            snap_enc.copy_buffer_to_buffer(&ping.buffer, 0, &snap.buffer, 0, f32_bytes);
            self.queue.submit(Some(snap_enc.finish()));
            Some(snap)
        } else {
            self.queue.submit([]);
            None
        };
        self.poll_wait()?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-kern-pipelined-enc"),
            });
        let total_passes = prepared
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.pass_count()))
            .and_then(|p| p.checked_mul(frame_lag as usize))
            .ok_or_else(|| {
                ImgError::overflow(
                    "gpu_pipelined_total_passes",
                    Some(u64::from(frame_lag)),
                    None,
                )
            })?;
        let mut ts_cursor = TimestampCursor {
            query_set: ts_resources.as_ref().map(|(qs, _, _)| qs),
            pass_idx: 0,
            total_passes,
        };
        let mask_base_ref = shared_mask_base.as_ref().map(|b| &b.buffer);
        for _ in 0..frame_lag {
            let _ = self.encode_prepared_chain_with_base(
                &mut encoder,
                &ledger,
                (f32_bytes, [&ping.buffer, &pong.buffer], mask_base_ref),
                &prepared,
                &mut ts_cursor,
            )?;
        }
        if total_passes > 0
            && let Some((ref qs, ref resolve, ref rb)) = ts_resources
        {
            encoder.resolve_query_set(qs, 0..2, &resolve.buffer, 0);
            encoder.copy_buffer_to_buffer(&resolve.buffer, 0, &rb.buffer, 0, 16);
        }

        let cmd = encoder.finish();
        let t_wall = Instant::now();
        self.queue.submit(Some(cmd));
        self.poll_wait()?;
        let wall_total_ns = elapsed_ns_nonzero(t_wall.elapsed());
        let wall_per_iter_ns = (wall_total_ns / u64::from(frame_lag)).max(1);
        drop(shared_mask_base);

        let mut kernel_ns = wall_per_iter_ns;
        let mut used_ts = false;
        if let Some((qs, resolve, rb)) = ts_resources {
            drop(qs);
            drop(resolve);
            if total_passes > 0
                && let Ok(raw) = self.map_read_vec(&ledger, &rb.buffer, 16, 16)
            {
                let start_ticks = u64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]);
                let end_ticks = u64::from_le_bytes([
                    raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
                ]);
                if end_ticks > start_ticks {
                    let delta_ns = ((end_ticks - start_ticks) as f64)
                        * f64::from(self.timestamp_period_ns)
                        / f64::from(frame_lag);
                    if delta_ns.is_finite() && delta_ns > 0.0 && delta_ns < 9.0e18 {
                        kernel_ns = (delta_ns.round() as u64).max(1);
                        used_ts = true;
                    }
                }
            }
            drop(rb);
        }

        drop(prepared);
        drop(pong);
        drop(ping);
        self.poll_wait()?;

        Ok((kernel_ns, used_ts, ledger.snapshot().vram_peak_bytes))
    }

    fn validate_frame_dims(
        &self,
        width: u32,
        height: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<u64> {
        self.validate_frame_dims_for_format(width, height, GpuImageFormat::RgbaF32, budget)
    }

    fn validate_frame_dims_for_format(
        &self,
        width: u32,
        height: u32,
        format: GpuImageFormat,
        budget: &ResourceBudget,
    ) -> ImgResult<u64> {
        let pixels = check_gpu_frame_dims(width, height, budget)?;
        let frame_bytes = format.checked_bytes(pixels)?;
        self.check_storage_limit(frame_bytes)?;
        Ok(pixels)
    }

    pub(crate) fn check_storage_limit(&self, size: u64) -> ImgResult<()> {
        let max_binding = self.limits.max_storage_buffer_binding_size;
        let max_buf = self.limits.max_buffer_size;
        let limit = max_binding.min(max_buf);
        if size > limit {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                limit,
                size,
            ));
        }
        Ok(())
    }

    pub(crate) fn alloc_buffer(
        &self,
        ledger: &Arc<GpuVramLedger>,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
        opts: BufAllocOpts,
        budget: &ResourceBudget,
    ) -> ImgResult<TrackedGpuBuffer> {
        let alloc_size = align_up_copy(size.max(COPY_ALIGN))?;
        if opts.is_storage {
            self.check_storage_limit(alloc_size)?;
        } else if alloc_size > self.limits.max_buffer_size {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.limits.max_buffer_size,
                alloc_size,
            ));
        }
        ledger.record_alloc(alloc_size, budget)?;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: alloc_size,
            usage,
            mapped_at_creation: opts.mapped_at_creation,
        });
        Ok(TrackedGpuBuffer {
            buffer,
            size: alloc_size,
            ledger: Arc::clone(ledger),
        })
    }

    fn upload_storage_bytes(
        &self,
        ledger: &Arc<GpuVramLedger>,
        label: &str,
        bytes: &[u8],
        extra_usage: wgpu::BufferUsages,
        budget: &ResourceBudget,
    ) -> ImgResult<TrackedGpuBuffer> {
        let aligned = align_up_copy((bytes.len() as u64).max(COPY_ALIGN))?;
        let buf = self.alloc_buffer(
            ledger,
            label,
            aligned,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra_usage,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let aligned_usize = usize::try_from(aligned)
            .map_err(|_| ImgError::overflow("gpu_upload_usize", Some(aligned), None))?;
        if bytes.len() == aligned_usize {
            self.queue.write_buffer(&buf.buffer, 0, bytes);
        } else {
            let full_words_end = bytes.len() & !3usize;
            if full_words_end > 0 {
                self.queue
                    .write_buffer(&buf.buffer, 0, &bytes[..full_words_end]);
            }
            let mut tail = [0u8; 4];
            let rem = &bytes[full_words_end..];
            tail[..rem.len()].copy_from_slice(rem);
            self.queue
                .write_buffer(&buf.buffer, full_words_end as u64, &tail);
        }
        ledger.record_h2d(aligned);
        Ok(buf)
    }

    pub(crate) fn upload_uniform_bytes(
        &self,
        ledger: &Arc<GpuVramLedger>,
        label: &str,
        bytes: &[u8],
        budget: &ResourceBudget,
    ) -> ImgResult<TrackedGpuBuffer> {
        let aligned = align_up_copy((bytes.len() as u64).max(16))?;
        let buf = self.alloc_buffer(
            ledger,
            label,
            aligned,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            budget,
        )?;
        self.queue.write_buffer(&buf.buffer, 0, bytes);
        ledger.record_h2d(bytes.len() as u64);
        Ok(buf)
    }

    pub(crate) fn map_read_with<T>(
        &self,
        ledger: &GpuVramLedger,
        readback: &wgpu::Buffer,
        map_bytes: u64,
        out_len: usize,
        decode: impl FnOnce(&[u8]) -> ImgResult<T>,
    ) -> ImgResult<T> {
        let (tx, rx) = mpsc::channel();
        readback
            .slice(..map_bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        if let Err(err) = self.poll_wait() {
            readback.unmap();
            return Err(err);
        }
        if let Err(err) = recv_map_result(&rx, "readback map_async") {
            readback.unmap();
            return Err(err);
        }
        let view_res = readback
            .slice(..map_bytes)
            .get_mapped_range()
            .map_err(|err| {
                ImgError::unsupported(format!("wgpu get_mapped_range failed: {err}"), None)
            });
        let out_res = match view_res {
            Ok(view) => {
                let res = decode(&view[..out_len]);
                drop(view);
                readback.unmap();
                res
            }
            Err(err) => {
                readback.unmap();
                return Err(err);
            }
        };
        let out = out_res?;
        ledger.record_d2h(out_len as u64);
        Ok(out)
    }

    fn map_read_vec(
        &self,
        ledger: &GpuVramLedger,
        readback: &wgpu::Buffer,
        map_bytes: u64,
        out_len: usize,
    ) -> ImgResult<Vec<u8>> {
        self.map_read_with(ledger, readback, map_bytes, out_len, |slice| {
            Ok(slice.to_vec())
        })
    }

    fn map_read_rgba_f32_vec(
        &self,
        ledger: &GpuVramLedger,
        readback: &wgpu::Buffer,
        f32_bytes: u64,
        pixels: usize,
    ) -> ImgResult<Vec<[f32; 4]>> {
        let byte_len = pixels.checked_mul(16).ok_or_else(|| {
            ImgError::overflow("map_read_rgba_f32_vec", Some(pixels as u64), Some(16))
        })?;
        // Decode directly from the mapped staging `BufferView` to avoid holding a duplicate
        // intermediate `Vec<u8>` alongside the output `Vec<[f32; 4]>`.
        self.map_read_with(ledger, readback, f32_bytes, byte_len, |raw| {
            bytes_to_rgba_f32_vec(raw, pixels)
        })
    }

    pub(crate) fn poll_wait(&self) -> ImgResult<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| {
                ImgError::unsupported(format!("wgpu device poll failed: {err}"), None)
            })?;
        Ok(())
    }

    fn dispatch_2d_chunks(&self, width: u32, height: u32) -> Vec<(u32, u32, u32, u32)> {
        self.dispatch_2d_chunks_for_wg(width, height, [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D])
    }

    fn dispatch_2d_chunks_for_wg(
        &self,
        width: u32,
        height: u32,
        wg: [u32; 2],
    ) -> Vec<(u32, u32, u32, u32)> {
        let wx = wg[0].max(1);
        let wy = wg[1].max(1);
        let max_wg = self.limits.max_compute_workgroups_per_dimension.max(1);
        let max_px_x = max_wg.saturating_mul(wx).max(wx);
        let max_px_y = max_wg.saturating_mul(wy).max(wy);
        let mut chunks = Vec::new();
        let mut oy = 0u32;
        while oy < height {
            let rem_y = height - oy;
            let span_y = rem_y.min(max_px_y);
            let wg_y = span_y.div_ceil(wy);
            let mut ox = 0u32;
            while ox < width {
                let rem_x = width - ox;
                let span_x = rem_x.min(max_px_x);
                let wg_x = span_x.div_ceil(wx);
                chunks.push((ox, oy, wg_x, wg_y));
                ox = ox.saturating_add(span_x);
            }
            oy = oy.saturating_add(span_y);
        }
        chunks
    }

    fn encode_u8_to_f32(
        &self,
        ectx: &mut EncodeCtx<'_>,
        dims_ch: (u32, u32, u32),
        src_u8: &wgpu::Buffer,
        dst_f32: &wgpu::Buffer,
    ) -> ImgResult<()> {
        let (width, height, channels) = dims_ch;
        for (ox, oy, wg_x, wg_y) in self.dispatch_2d_chunks(width, height) {
            let mut raw = [0u8; 32];
            write_vec4_u32(&mut raw, 0, [width, height, channels, 0]);
            write_vec4_u32(&mut raw, 16, [ox, oy, 0, 0]);
            let ubuf =
                self.upload_uniform_bytes(ectx.ledger, "libimg-u8-to-f32-u", &raw, ectx.budget)?;
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("libimg-u8-to-f32-bg"),
                layout: &self.u8_to_f32.layout,
                entries: &[
                    bg_entry(0, &ubuf.buffer),
                    bg_entry(1, src_u8),
                    bg_entry(2, dst_f32),
                ],
            });
            let mut pass = ectx
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("libimg-u8-to-f32-pass"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&self.u8_to_f32.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
            drop(pass);
            ectx.ledger.record_dispatch();
            ectx.transient.push(ubuf);
        }
        Ok(())
    }

    fn encode_f32_to_u8(
        &self,
        ectx: &mut EncodeCtx<'_>,
        dims_ch: (u32, u32, u32),
        src_f32: &wgpu::Buffer,
        dst_u8: &wgpu::Buffer,
    ) -> ImgResult<()> {
        let (width, height, channels) = dims_ch;
        if channels == 3 {
            let pixels = u64::from(width) * u64::from(height);
            let total_bytes_u64 = pixels * 3;
            let total_bytes = u32::try_from(total_bytes_u64).map_err(|_| {
                ImgError::overflow("gpu_rgb8_total_bytes_u32", Some(total_bytes_u64), None)
            })?;
            let total_words = total_bytes_u64.div_ceil(4) as u32;
            let max_wg = self.limits.max_compute_workgroups_per_dimension.max(1);
            let max_stride = max_wg
                .saturating_mul(WORKGROUP_EDGE_2D)
                .clamp(WORKGROUP_EDGE_2D, 65_536);
            let word_stride = total_words.min(max_stride);
            let word_rows = total_words.div_ceil(word_stride);
            for (ox, oy, wg_x, wg_y) in self.dispatch_2d_chunks(word_stride, word_rows) {
                let mut raw = [0u8; 32];
                write_vec4_u32(&mut raw, 0, [width, height, 3, word_stride]);
                write_vec4_u32(&mut raw, 16, [ox, oy, total_bytes, total_words]);
                let ubuf = self.upload_uniform_bytes(
                    ectx.ledger,
                    "libimg-f32-to-rgb8-u",
                    &raw,
                    ectx.budget,
                )?;
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("libimg-f32-to-rgb8-bg"),
                    layout: &self.f32_to_u8.layout,
                    entries: &[
                        bg_entry(0, &ubuf.buffer),
                        bg_entry(1, src_f32),
                        bg_entry(2, dst_u8),
                    ],
                });
                let mut pass = ectx
                    .encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("libimg-f32-to-rgb8-pass"),
                        timestamp_writes: None,
                    });
                pass.set_pipeline(&self.f32_to_u8.pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
                drop(pass);
                ectx.ledger.record_dispatch();
                ectx.transient.push(ubuf);
            }
            return Ok(());
        }

        for (ox, oy, wg_x, wg_y) in self.dispatch_2d_chunks(width, height) {
            let mut raw = [0u8; 32];
            write_vec4_u32(&mut raw, 0, [width, height, 4, 0]);
            write_vec4_u32(&mut raw, 16, [ox, oy, 0, 0]);
            let ubuf =
                self.upload_uniform_bytes(ectx.ledger, "libimg-f32-to-u8-u", &raw, ectx.budget)?;
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("libimg-f32-to-u8-bg"),
                layout: &self.f32_to_u8.layout,
                entries: &[
                    bg_entry(0, &ubuf.buffer),
                    bg_entry(1, src_f32),
                    bg_entry(2, dst_u8),
                ],
            });
            let mut pass = ectx
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("libimg-f32-to-u8-pass"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&self.f32_to_u8.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
            drop(pass);
            ectx.ledger.record_dispatch();
            ectx.transient.push(ubuf);
        }
        Ok(())
    }

    fn encode_stage_chain(
        &self,
        ectx: &mut EncodeCtx<'_>,
        frame: (u32, u32, u64),
        ping_pong: [&wgpu::Buffer; 2],
        stages: &[GpuStage],
    ) -> ImgResult<usize> {
        let prepared = self.prepare_stages(ectx.ledger, frame.0, frame.1, stages, ectx.budget)?;
        let mut ts = TimestampCursor::none();
        let cur = self.encode_prepared_chain(ectx, frame.2, ping_pong, &prepared, &mut ts)?;
        for st in prepared {
            st.collect_buffers(ectx.transient);
        }
        Ok(cur)
    }

    fn prepare_stages(
        &self,
        ledger: &Arc<GpuVramLedger>,
        width: u32,
        height: u32,
        stages: &[GpuStage],
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<PreparedStage>> {
        let chunks_2d = self.dispatch_2d_chunks(width, height);
        let pw_chunks = self.dispatch_2d_chunks_for_wg(width, height, self.pointwise_wg);
        let mut out = Vec::with_capacity(stages.len());
        for stage in stages {
            match stage {
                GpuStage::OpChain(params) => {
                    let mut chunk_uniforms = Vec::with_capacity(pw_chunks.len());
                    for &(ox, oy, wg_x, wg_y) in &pw_chunks {
                        let raw = params.encode_uniform(width, height, ox, oy);
                        let ubuf =
                            self.upload_uniform_bytes(ledger, "libimg-opchain-u", &raw, budget)?;
                        chunk_uniforms.push((ubuf, wg_x, wg_y));
                    }
                    out.push(PreparedStage::OpChain { chunk_uniforms });
                }
                GpuStage::SeparableConvolve { weights, border } => {
                    let radius = validate_convolve_weights(weights)?;
                    let _ = (self.convolve_h_pipeline(), self.convolve_v_pipeline());
                    let mode = border_mode_code(*border);
                    let wbuf = self.upload_storage_bytes(
                        ledger,
                        "libimg-convolve-weights",
                        bytemuck::cast_slice(weights),
                        wgpu::BufferUsages::empty(),
                        budget,
                    )?;
                    let mut chunk_uniforms = Vec::with_capacity(chunks_2d.len());
                    for &(ox, oy, wg_x, wg_y) in &chunks_2d {
                        let mut raw = [0u8; 32];
                        write_vec4_u32(&mut raw, 0, [width, height, radius, mode]);
                        write_vec4_u32(&mut raw, 16, [ox, oy, 0, 0]);
                        let ubuf =
                            self.upload_uniform_bytes(ledger, "libimg-convolve-u", &raw, budget)?;
                        chunk_uniforms.push((ubuf, wg_x, wg_y));
                    }
                    out.push(PreparedStage::SeparableConvolve {
                        weights: wbuf,
                        chunk_uniforms,
                    });
                }
                GpuStage::ToneMap(prep) => {
                    validate_prepared_tonemap(prep)?;
                    let _ = self.tonemap_pipeline();
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-tonemap-u",
                        &pw_chunks,
                        budget,
                        |ox, oy| encode_tonemap_uniform(prep, width, height, ox, oy),
                    )?;
                    out.push(PreparedStage::ToneMap { chunk_uniforms });
                }
                GpuStage::ToneMapRolloff(prep) => {
                    validate_prepared_tonemap_rolloff(prep)?;
                    let _ = self.tonemap_pipeline();
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-tonemap-rolloff-u",
                        &pw_chunks,
                        budget,
                        |ox, oy| encode_tonemap_rolloff_uniform(prep, width, height, ox, oy),
                    )?;
                    out.push(PreparedStage::ToneMap { chunk_uniforms });
                }
                GpuStage::LocalToneMap(params) => {
                    let spec = LtmSpec::from_global(*params)?;
                    out.push(self.prepare_ltm_stage(
                        ledger,
                        (width, height),
                        (&chunks_2d, &pw_chunks),
                        spec,
                        budget,
                    )?);
                }
                GpuStage::LocalToneMapRolloff(params) => {
                    let spec = LtmSpec::from_rolloff(*params)?;
                    out.push(self.prepare_ltm_stage(
                        ledger,
                        (width, height),
                        (&chunks_2d, &pw_chunks),
                        spec,
                        budget,
                    )?);
                }
                GpuStage::HighlightRecover(params) => {
                    params.validate()?;
                    if params.mode == GpuHighlightRecoveryMode::Guided {
                        let _ = self.guided_highlight_pipeline();
                        out.push(self.prepare_guided_stage(
                            ledger,
                            (width, height),
                            params,
                            budget,
                        )?);
                    } else {
                        let _ = self.highlight_recover_pipeline();
                        let chunk_uniforms = self.upload_chunk_uniforms(
                            ledger,
                            "libimg-highlight-u",
                            &chunks_2d,
                            budget,
                            |ox, oy| encode_highlight_uniform(params, width, height, ox, oy),
                        )?;
                        out.push(PreparedStage::HighlightRecover { chunk_uniforms });
                    }
                }
                GpuStage::RawDenoise(params) => {
                    params.validate()?;
                    let _ = self.raw_denoise_pipeline();
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-raw-denoise-u",
                        &chunks_2d,
                        budget,
                        |ox, oy| encode_raw_denoise_uniform(params, width, height, ox, oy),
                    )?;
                    out.push(PreparedStage::RawDenoise { chunk_uniforms });
                }
                GpuStage::MaskedLerp { mask } => {
                    let _ = self.masked_lerp_pipeline();
                    let prep = self.prepare_mask_buffers(ledger, width, height, mask, budget)?;
                    out.push(PreparedStage::MaskedLerp(prep));
                }
            }
        }
        Ok(out)
    }

    fn encode_prepared_chain<'q>(
        &self,
        ectx: &mut EncodeCtx<'_>,
        f32_bytes: u64,
        ping_pong: [&wgpu::Buffer; 2],
        prepared: &[PreparedStage],
        ts_cursor: &mut TimestampCursor<'q>,
    ) -> ImgResult<usize> {
        let has_mask = prepared
            .iter()
            .any(|s| matches!(s, PreparedStage::MaskedLerp(_)));
        let base_snapshot_idx = if has_mask {
            let snap = self.alloc_buffer(
                ectx.ledger,
                "libimg-chain-mask-base",
                f32_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::STORAGE,
                ectx.budget,
            )?;
            ectx.encoder
                .copy_buffer_to_buffer(ping_pong[0], 0, &snap.buffer, 0, f32_bytes);
            let idx = ectx.transient.len();
            ectx.transient.push(snap);
            Some(idx)
        } else {
            None
        };
        let base_ref = base_snapshot_idx.map(|idx| &ectx.transient[idx].buffer);
        self.encode_prepared_chain_with_base(
            ectx.encoder,
            ectx.ledger,
            (f32_bytes, ping_pong, base_ref),
            prepared,
            ts_cursor,
        )
    }

    fn encode_prepared_chain_with_base<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        buffers: (u64, [&wgpu::Buffer; 2], Option<&wgpu::Buffer>),
        prepared: &[PreparedStage],
        ts_cursor: &mut TimestampCursor<'q>,
    ) -> ImgResult<usize> {
        let (f32_bytes, ping_pong, mask_base) = buffers;
        let mut cur = 0usize;
        for stage in prepared {
            match stage {
                PreparedStage::OpChain { chunk_uniforms } => {
                    let next = 1 - cur;
                    for (ubuf, wg_x, wg_y) in chunk_uniforms {
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("libimg-opchain-bg"),
                            layout: &self.opchain.layout,
                            entries: &[
                                bg_entry(0, &ubuf.buffer),
                                bg_entry(1, ping_pong[cur]),
                                bg_entry(2, ping_pong[next]),
                            ],
                        });
                        let ts = ts_cursor.next_writes();
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("libimg-opchain-pass"),
                            timestamp_writes: ts,
                        });
                        pass.set_pipeline(&self.opchain.pipeline);
                        pass.set_bind_group(0, &bg, &[]);
                        pass.dispatch_workgroups(*wg_x, *wg_y, 1);
                        drop(pass);
                        ledger.record_dispatch();
                    }
                    cur = next;
                }
                PreparedStage::SeparableConvolve {
                    weights,
                    chunk_uniforms,
                } => {
                    let conv_h = self.convolve_h_pipeline();
                    let conv_v = self.convolve_v_pipeline();
                    // Horizontal pass: cur -> mid (remains GPU-resident).
                    let mid = 1 - cur;
                    for (ubuf, wg_x, wg_y) in chunk_uniforms {
                        let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("libimg-convolve-h-bg"),
                            layout: &conv_h.layout,
                            entries: &[
                                bg_entry(0, &ubuf.buffer),
                                bg_entry(1, ping_pong[cur]),
                                bg_entry(2, ping_pong[mid]),
                                bg_entry(3, &weights.buffer),
                            ],
                        });
                        let ts = ts_cursor.next_writes();
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("libimg-convolve-h-pass"),
                            timestamp_writes: ts,
                        });
                        pass.set_pipeline(&conv_h.pipeline);
                        pass.set_bind_group(0, &bg_h, &[]);
                        pass.dispatch_workgroups(*wg_x, *wg_y, 1);
                        drop(pass);
                        ledger.record_dispatch();
                    }
                    // Vertical pass: mid -> cur (0 intermediate readbacks).
                    let dst = cur;
                    for (ubuf, wg_x, wg_y) in chunk_uniforms {
                        let bg_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("libimg-convolve-v-bg"),
                            layout: &conv_v.layout,
                            entries: &[
                                bg_entry(0, &ubuf.buffer),
                                bg_entry(1, ping_pong[mid]),
                                bg_entry(2, ping_pong[dst]),
                                bg_entry(3, &weights.buffer),
                            ],
                        });
                        let ts = ts_cursor.next_writes();
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("libimg-convolve-v-pass"),
                            timestamp_writes: ts,
                        });
                        pass.set_pipeline(&conv_v.pipeline);
                        pass.set_bind_group(0, &bg_v, &[]);
                        pass.dispatch_workgroups(*wg_x, *wg_y, 1);
                        drop(pass);
                        ledger.record_dispatch();
                    }
                    cur = dst;
                }
                PreparedStage::ToneMap { chunk_uniforms } => {
                    let next = 1 - cur;
                    self.dispatch_unary_chunks(
                        encoder,
                        ledger,
                        (self.tonemap_pipeline(), "libimg-tonemap-pass"),
                        (ping_pong[cur], ping_pong[next]),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    cur = next;
                }
                PreparedStage::HighlightRecover { chunk_uniforms } => {
                    let next = 1 - cur;
                    self.dispatch_unary_chunks(
                        encoder,
                        ledger,
                        (self.highlight_recover_pipeline(), "libimg-highlight-pass"),
                        (ping_pong[cur], ping_pong[next]),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    cur = next;
                }
                PreparedStage::GuidedHighlight {
                    guided,
                    pyr_a,
                    pyr_b,
                } => {
                    let next = 1 - cur;
                    self.dispatch_guided_highlight(
                        encoder,
                        ledger,
                        (ping_pong[cur], ping_pong[next]),
                        (
                            pyr_a.as_ref().map(|b| &b.buffer),
                            pyr_b.as_ref().map(|b| &b.buffer),
                            None,
                        ),
                        guided,
                        ts_cursor,
                    )?;
                    cur = next;
                }
                PreparedStage::RawDenoise { chunk_uniforms } => {
                    let next = 1 - cur;
                    self.dispatch_unary_chunks(
                        encoder,
                        ledger,
                        (self.raw_denoise_pipeline(), "libimg-raw-denoise-pass"),
                        (ping_pong[cur], ping_pong[next]),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    cur = next;
                }
                PreparedStage::LocalToneMap {
                    ltm,
                    scratch_a,
                    scratch_b,
                } => {
                    let mid = 1 - cur;
                    let dst = cur;
                    self.dispatch_ltm(
                        encoder,
                        ledger,
                        (ping_pong[cur], ping_pong[mid], ping_pong[dst]),
                        (&scratch_a.buffer, &scratch_b.buffer),
                        ltm,
                        ts_cursor,
                    );
                    cur = dst;
                }
                PreparedStage::MaskedLerp(prep) => {
                    let Some(base) = mask_base else {
                        return Err(ImgError::malformed(
                            "missing base snapshot for MaskedLerp stage",
                            None,
                        ));
                    };
                    let next = 1 - cur;
                    encoder.copy_buffer_to_buffer(base, 0, ping_pong[next], 0, f32_bytes);
                    self.dispatch_prepared_mask(
                        encoder,
                        ledger,
                        prep,
                        (base, ping_pong[cur], ping_pong[next]),
                        ts_cursor,
                    );
                    cur = next;
                }
            }
        }
        Ok(cur)
    }

    fn prepare_mask_buffers(
        &self,
        ledger: &Arc<GpuVramLedger>,
        width: u32,
        height: u32,
        mask: &Mask,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedMask> {
        let max_wg_z = self.limits.max_compute_workgroups_per_dimension.max(1);
        let layout = estimate_mask_buffer_layout(mask, max_wg_z)?;
        let total_tiles = layout.total_tiles;
        let active_count = layout.active_count;
        let empty_count = total_tiles.saturating_sub(active_count);

        if active_count == 0 {
            return Ok(PreparedMask {
                total_tiles,
                active_tiles: 0,
                empty_tiles: empty_count,
                tiles_buf: None,
                binary_buf: None,
                alpha_buf: None,
                chunk_uniforms: Vec::new(),
            });
        }

        let active_words_len = (active_count as usize).checked_mul(4).ok_or_else(|| {
            ImgError::overflow(
                "gpu_mask_active_words",
                Some(u64::from(active_count)),
                Some(4),
            )
        })?;
        let active_bytes = layout.active_bytes;
        self.check_storage_limit(active_bytes)?;
        if active_bytes > budget.max_live_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                active_bytes,
            ));
        }

        let bin_slab = mask.binary_slab();
        let bin_words_len = layout.bin_words_len;
        let bin_bytes = layout.bin_bytes;
        self.check_storage_limit(bin_bytes)?;

        let alpha_bytes = layout.alpha_bytes;
        self.check_storage_limit(alpha_bytes)?;
        let total_mask_bytes = layout.total_bytes;
        let projected_live = ledger
            .snapshot()
            .vram_live_bytes
            .saturating_add(total_mask_bytes);
        if projected_live > budget.max_live_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                projected_live,
            ));
        }

        let (cols, rows) = mask.grid_dims();
        let mut active_words: Vec<u32> = Vec::with_capacity(active_words_len);
        for ty in 0..rows {
            for tx in 0..cols {
                let tag = mask.tile_tag(tx, ty);
                let state_code = match tag.state() {
                    TileState::Empty => continue,
                    TileState::Full => 1u32,
                    TileState::PartialBinary => 2u32,
                    TileState::PartialAlpha => 3u32,
                };
                let slab_idx = u32::try_from(tag.slab_index()).map_err(|_| {
                    ImgError::overflow("gpu_mask_slab_idx_u32", Some(tag.slab_index() as u64), None)
                })?;
                active_words.extend_from_slice(&[tx, ty, state_code, slab_idx]);
            }
        }

        // Pack binary slab (each BinaryTile has 64 little-endian u64 rows -> 128 u32 words).
        let mut bin_words: Vec<u32> = if bin_slab.is_empty() {
            vec![0u32; 1]
        } else {
            Vec::with_capacity(bin_words_len)
        };
        for tile in bin_slab {
            for &row_bits in &tile.rows {
                bin_words.push(row_bits as u32);
                bin_words.push((row_bits >> 32) as u32);
            }
        }

        // Upload active-tile & binary slabs first, then upload alpha slab (zero-copy borrow for U8).
        let tiles_buf = self.upload_storage_bytes(
            ledger,
            "libimg-mask-active-tiles",
            bytemuck::cast_slice(&active_words),
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        drop(active_words);
        let binary_buf = self.upload_storage_bytes(
            ledger,
            "libimg-mask-binary-slab",
            bytemuck::cast_slice(&bin_words),
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        drop(bin_words);

        let dummy_alpha = [0u8; 4];
        let (alpha_is_u16, alpha_buf) = match mask.alpha_slab() {
            AlphaSlab::U8(tiles) => {
                let raw: &[u8] = if tiles.is_empty() {
                    &dummy_alpha
                } else {
                    bytemuck::cast_slice(tiles)
                };
                let buf = self.upload_storage_bytes(
                    ledger,
                    "libimg-mask-alpha-slab",
                    raw,
                    wgpu::BufferUsages::empty(),
                    budget,
                )?;
                (0u32, buf)
            }
            AlphaSlab::U16(tiles) => {
                let buf = if tiles.is_empty() {
                    self.upload_storage_bytes(
                        ledger,
                        "libimg-mask-alpha-slab",
                        &dummy_alpha,
                        wgpu::BufferUsages::empty(),
                        budget,
                    )?
                } else if cfg!(target_endian = "little") {
                    self.upload_storage_bytes(
                        ledger,
                        "libimg-mask-alpha-slab",
                        bytemuck::cast_slice(tiles),
                        wgpu::BufferUsages::empty(),
                        budget,
                    )?
                } else {
                    let byte_cap = usize::try_from(alpha_bytes).map_err(|_| {
                        ImgError::overflow("gpu_mask_alpha_u16_usize", Some(alpha_bytes), None)
                    })?;
                    let mut raw = Vec::with_capacity(byte_cap);
                    for t in tiles.iter() {
                        for &sample in t {
                            raw.extend_from_slice(&sample.to_le_bytes());
                        }
                    }
                    self.upload_storage_bytes(
                        ledger,
                        "libimg-mask-alpha-slab",
                        &raw,
                        wgpu::BufferUsages::empty(),
                        budget,
                    )?
                };
                (1u32, buf)
            }
        };

        let mut chunk_uniforms = Vec::new();
        let mut first = 0u32;
        while first < active_count {
            let count = (active_count - first).min(max_wg_z);
            let mut raw = [0u8; 32];
            write_vec4_u32(&mut raw, 0, [width, height, active_count, alpha_is_u16]);
            write_vec4_u32(&mut raw, 16, [first, 0, 0, 0]);
            let ubuf = self.upload_uniform_bytes(ledger, "libimg-mask-u", &raw, budget)?;
            chunk_uniforms.push((ubuf, count));
            first = first.saturating_add(count);
        }

        Ok(PreparedMask {
            total_tiles,
            active_tiles: active_count,
            empty_tiles: empty_count,
            tiles_buf: Some(tiles_buf),
            binary_buf: Some(binary_buf),
            alpha_buf: Some(alpha_buf),
            chunk_uniforms,
        })
    }

    fn dispatch_prepared_mask<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        prep: &PreparedMask,
        buffers: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        ts_cursor: &mut TimestampCursor<'q>,
    ) {
        if prep.active_tiles == 0 {
            return;
        }
        let (base_buf, edit_buf, dst_buf) = buffers;
        let (Some(tb), Some(bb), Some(ab)) = (
            prep.tiles_buf.as_ref(),
            prep.binary_buf.as_ref(),
            prep.alpha_buf.as_ref(),
        ) else {
            return;
        };
        let (tiles_buf, binary_buf, alpha_buf) = (&tb.buffer, &bb.buffer, &ab.buffer);
        let masked_lerp = self.masked_lerp_pipeline();

        for (ubuf, chunk_count) in &prep.chunk_uniforms {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("libimg-masked-lerp-bg"),
                layout: &masked_lerp.layout,
                entries: &[
                    bg_entry(0, &ubuf.buffer),
                    bg_entry(1, base_buf),
                    bg_entry(2, edit_buf),
                    bg_entry(3, dst_buf),
                    bg_entry(4, tiles_buf),
                    bg_entry(5, binary_buf),
                    bg_entry(6, alpha_buf),
                ],
            });
            let ts = ts_cursor.next_writes();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("libimg-masked-lerp-pass"),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&masked_lerp.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(
                TILE_WORKGROUPS_PER_AXIS,
                TILE_WORKGROUPS_PER_AXIS,
                *chunk_count,
            );
            drop(pass);
            ledger.record_dispatch();
        }
    }

    fn encode_masked_lerp(
        &self,
        ectx: &mut EncodeCtx<'_>,
        dims: (u32, u32),
        buffers: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        mask: &Mask,
    ) -> ImgResult<(u32, u32, u32)> {
        let prep = self.prepare_mask_buffers(ectx.ledger, dims.0, dims.1, mask, ectx.budget)?;
        let counts = (prep.total_tiles, prep.active_tiles, prep.empty_tiles);
        let mut ts = TimestampCursor::none();
        self.dispatch_prepared_mask(ectx.encoder, ectx.ledger, &prep, buffers, &mut ts);
        prep.collect_buffers(ectx.transient);
        Ok(counts)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BufAllocOpts {
    mapped_at_creation: bool,
    is_storage: bool,
}

impl BufAllocOpts {
    pub(crate) const STORAGE: Self = Self {
        mapped_at_creation: false,
        is_storage: true,
    };
    pub(crate) const HOST_OR_UNIFORM: Self = Self {
        mapped_at_creation: false,
        is_storage: false,
    };
    const MAPPED_STAGING: Self = Self {
        mapped_at_creation: true,
        is_storage: false,
    };
    const MAPPED_STORAGE: Self = Self {
        mapped_at_creation: true,
        is_storage: true,
    };
}

struct EncodeCtx<'a> {
    encoder: &'a mut wgpu::CommandEncoder,
    ledger: &'a Arc<GpuVramLedger>,
    transient: &'a mut Vec<TrackedGpuBuffer>,
    budget: &'a ResourceBudget,
}

struct TimestampCursor<'q> {
    query_set: Option<&'q wgpu::QuerySet>,
    pass_idx: usize,
    total_passes: usize,
}

impl<'q> TimestampCursor<'q> {
    const fn none() -> Self {
        Self {
            query_set: None,
            pass_idx: 0,
            total_passes: 0,
        }
    }

    fn next_writes(&mut self) -> Option<wgpu::ComputePassTimestampWrites<'q>> {
        let idx = self.pass_idx;
        self.pass_idx += 1;
        make_ts_writes(self.query_set, idx, self.total_passes)
    }
}

struct PreparedMask {
    total_tiles: u32,
    active_tiles: u32,
    empty_tiles: u32,
    tiles_buf: Option<TrackedGpuBuffer>,
    binary_buf: Option<TrackedGpuBuffer>,
    alpha_buf: Option<TrackedGpuBuffer>,
    chunk_uniforms: Vec<(TrackedGpuBuffer, u32)>,
}

impl PreparedMask {
    fn collect_buffers(self, dst: &mut Vec<TrackedGpuBuffer>) {
        if let Some(b) = self.tiles_buf {
            dst.push(b);
        }
        if let Some(b) = self.binary_buf {
            dst.push(b);
        }
        if let Some(b) = self.alpha_buf {
            dst.push(b);
        }
        for (u, _) in self.chunk_uniforms {
            dst.push(u);
        }
    }
}

type DispatchChunk2D = (u32, u32, u32, u32);

struct PreparedLtm {
    prep_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
    box_h_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
    box_v_coeff_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
    box_v_mean_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
    apply_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
    tm_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
}

impl PreparedLtm {
    fn pass_count(&self) -> usize {
        self.prep_chunks.len()
            + self.box_h_chunks.len() * 2
            + self.box_v_coeff_chunks.len()
            + self.box_v_mean_chunks.len()
            + self.apply_chunks.len()
            + self.tm_chunks.len()
    }

    fn collect_buffers(self, dst: &mut Vec<TrackedGpuBuffer>) {
        for list in [
            self.prep_chunks,
            self.box_h_chunks,
            self.box_v_coeff_chunks,
            self.box_v_mean_chunks,
            self.apply_chunks,
            self.tm_chunks,
        ] {
            for (u, _, _) in list {
                dst.push(u);
            }
        }
    }
}

enum PreparedStage {
    OpChain {
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    ToneMap {
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    HighlightRecover {
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    GuidedHighlight {
        guided: Box<PreparedGuided>,
        pyr_a: Option<TrackedGpuBuffer>,
        pyr_b: Option<TrackedGpuBuffer>,
    },
    RawDenoise {
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    LocalToneMap {
        ltm: Box<PreparedLtm>,
        scratch_a: TrackedGpuBuffer,
        scratch_b: TrackedGpuBuffer,
    },
    SeparableConvolve {
        weights: TrackedGpuBuffer,
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    MaskedLerp(PreparedMask),
}

impl PreparedStage {
    fn pass_count(&self) -> usize {
        match self {
            Self::OpChain { chunk_uniforms }
            | Self::ToneMap { chunk_uniforms }
            | Self::HighlightRecover { chunk_uniforms }
            | Self::RawDenoise { chunk_uniforms } => chunk_uniforms.len(),
            Self::GuidedHighlight { guided, .. } => guided.pass_count(),
            Self::LocalToneMap { ltm, .. } => ltm.pass_count(),
            Self::SeparableConvolve { chunk_uniforms, .. } => chunk_uniforms.len() * 2,
            Self::MaskedLerp(m) => m.chunk_uniforms.len(),
        }
    }

    fn collect_buffers(self, dst: &mut Vec<TrackedGpuBuffer>) {
        match self {
            Self::OpChain { chunk_uniforms }
            | Self::ToneMap { chunk_uniforms }
            | Self::HighlightRecover { chunk_uniforms }
            | Self::RawDenoise { chunk_uniforms } => {
                for (u, _, _) in chunk_uniforms {
                    dst.push(u);
                }
            }
            Self::GuidedHighlight {
                guided,
                pyr_a,
                pyr_b,
            } => {
                guided.collect_buffers(dst);
                if let Some(a) = pyr_a {
                    dst.push(a);
                }
                if let Some(b) = pyr_b {
                    dst.push(b);
                }
            }
            Self::LocalToneMap {
                ltm,
                scratch_a,
                scratch_b,
            } => {
                ltm.collect_buffers(dst);
                dst.push(scratch_a);
                dst.push(scratch_b);
            }
            Self::SeparableConvolve {
                weights,
                chunk_uniforms,
            } => {
                dst.push(weights);
                for (u, _, _) in chunk_uniforms {
                    dst.push(u);
                }
            }
            Self::MaskedLerp(m) => m.collect_buffers(dst),
        }
    }
}

fn make_ts_writes(
    qs: Option<&wgpu::QuerySet>,
    pass_idx: usize,
    total_passes: usize,
) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
    let query_set = qs?;
    if total_passes == 0 {
        return None;
    }
    let beginning_of_pass_write_index = (pass_idx == 0).then_some(0);
    let end_of_pass_write_index = (pass_idx + 1 == total_passes).then_some(1);
    if beginning_of_pass_write_index.is_none() && end_of_pass_write_index.is_none() {
        return None;
    }
    Some(wgpu::ComputePassTimestampWrites {
        query_set,
        beginning_of_pass_write_index,
        end_of_pass_write_index,
    })
}

fn create_instance(backends: GpuBackendSelection) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends.to_wgpu();
    // Disable implicit `InstanceFlags::from_build_config()` validation and debug flags
    // (`VK_LAYER_KHRONOS_validation` / `VK_EXT_debug_utils`): prevents steady-state
    // `vkSetDebugUtilsObjectNameEXT` calls from entering the Vulkan loader's
    // `loader_get_icd_and_device` outside `WGPU_LOADER_LIFECYCLE_LOCK`, and keeps debug & release
    // GPU timings free of layer overhead.
    desc.flags = wgpu::InstanceFlags::empty();
    wgpu::Instance::new(desc)
}

fn select_adapter(
    instance: &wgpu::Instance,
    allow_fallback: bool,
) -> ImgResult<(wgpu::Adapter, bool)> {
    if let Ok(primary) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
    {
        let info = primary.get_info();
        let is_sw = matches!(info.device_type, wgpu::DeviceType::Cpu);
        if !is_sw || allow_fallback {
            return Ok((primary, is_sw));
        }
    }
    if allow_fallback
        && let Ok(fallback) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                compatible_surface: None,
                apply_limit_buckets: false,
            }))
    {
        return Ok((fallback, true));
    }
    Err(ImgError::unsupported(
        "no compatible wgpu compute adapter found (hardware GPU and software Vulkan ICD unavailable)",
        None,
    ))
}

fn build_adapter_info(adapter: &wgpu::Adapter, is_fallback: bool) -> GpuAdapterInfo {
    let info = adapter.get_info();
    let is_sw = is_fallback || matches!(info.device_type, wgpu::DeviceType::Cpu);
    let backend = match info.backend {
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Metal => "metal",
        wgpu::Backend::Dx12 => "dx12",
        wgpu::Backend::Gl => "gles",
        wgpu::Backend::BrowserWebGpu => "browser_webgpu",
        wgpu::Backend::Noop => "noop",
    }
    .to_string();
    let device_type = match info.device_type {
        wgpu::DeviceType::DiscreteGpu => "discrete_gpu",
        wgpu::DeviceType::IntegratedGpu => "integrated_gpu",
        wgpu::DeviceType::VirtualGpu => "virtual_gpu",
        wgpu::DeviceType::Cpu => "cpu",
        wgpu::DeviceType::Other => "other",
    }
    .to_string();
    let vendor = classify_vendor(info.vendor, &info.name, &info.driver);
    let driver_version = match (info.driver.trim(), info.driver_info.trim()) {
        ("", "") => "unknown".to_string(),
        (d, "") => d.to_string(),
        ("", di) => di.to_string(),
        (d, di) if di.contains(d) => di.to_string(),
        (d, di) => format!("{d} ({di})"),
    };
    let adapter_name = if info.name.trim().is_empty() {
        "unknown-wgpu-adapter".to_string()
    } else {
        info.name.trim().to_string()
    };
    // Only genuine hardware integrated GPUs (e.g. Apple Silicon / SoC iGPU) report unified_memory;
    // discrete PCIe GPUs and CPU software ICDs (Lavapipe) report `false`.
    let unified_memory = !is_sw && matches!(info.device_type, wgpu::DeviceType::IntegratedGpu);
    let memory_architecture = if is_sw {
        GpuMemoryArchitecture::Software
    } else if unified_memory {
        GpuMemoryArchitecture::Unified
    } else {
        GpuMemoryArchitecture::Discrete
    };
    let features = adapter.features();
    let supports_timestamp_query = features.contains(wgpu::Features::TIMESTAMP_QUERY);
    let supports_mappable_primary_buffers =
        features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
    let is_apple_gpu = vendor == "apple";
    let limits = adapter.limits();

    GpuAdapterInfo {
        vendor,
        vendor_id: info.vendor,
        adapter: adapter_name,
        device_id: info.device,
        device_type,
        backend,
        driver_version,
        unified_memory,
        is_software_fallback: is_sw,
        supports_timestamp_query,
        memory_architecture,
        supports_mappable_primary_buffers,
        is_apple_gpu,
        max_workgroup_size: [
            limits.max_compute_workgroup_size_x,
            limits.max_compute_workgroup_size_y,
            limits.max_compute_workgroup_size_z,
        ],
        max_workgroup_invocations: limits.max_compute_invocations_per_workgroup,
        max_workgroup_storage_bytes: limits.max_compute_workgroup_storage_size,
        max_buffer_bytes: limits.max_buffer_size,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
    }
}

fn classify_vendor(vendor_id: u32, name: &str, driver: &str) -> String {
    match vendor_id {
        0x10de => return "nvidia".to_string(),
        0x1002 | 0x1022 => return "amd".to_string(),
        0x8086 => return "intel".to_string(),
        0x106b => return "apple".to_string(),
        0x13b5 => return "arm".to_string(),
        0x5143 => return "qualcomm".to_string(),
        0x10005 => return "mesa".to_string(),
        _ => {}
    }
    let lower = format!(
        "{} {}",
        name.to_ascii_lowercase(),
        driver.to_ascii_lowercase()
    );
    if lower.contains("nvidia") {
        "nvidia"
    } else if lower.contains("amd") || lower.contains("radeon") {
        "amd"
    } else if lower.contains("intel") {
        "intel"
    } else if lower.contains("apple") {
        "apple"
    } else if lower.contains("llvmpipe") || lower.contains("lavapipe") || lower.contains("mesa") {
        "mesa"
    } else if lower.contains("swiftshader") || lower.contains("google") {
        "google"
    } else if lower.contains("microsoft") || lower.contains("warp") {
        "microsoft"
    } else {
        "unknown"
    }
    .to_string()
}

pub(crate) fn compile_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl_source: &str,
    entry_point: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> CompiledPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    });
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipe_layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    CompiledPipeline { layout, pipeline }
}

pub(crate) const fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) const fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bg_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn recv_map_result(
    rx: &mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    context: &str,
) -> ImgResult<()> {
    match rx.recv() {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(ImgError::unsupported(
            format!("wgpu {context} failed: {err}"),
            None,
        )),
        Err(err) => Err(ImgError::unsupported(
            format!("wgpu {context} callback dropped: {err}"),
            None,
        )),
    }
}

#[inline]
fn elapsed_ns_nonzero(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX).max(1)
}

#[inline]
pub(crate) fn align_up_copy(bytes: u64) -> ImgResult<u64> {
    let add = COPY_ALIGN - 1;
    let sum = bytes
        .checked_add(add)
        .ok_or_else(|| ImgError::overflow("gpu_align_up_copy", Some(bytes), Some(add)))?;
    Ok(sum & !add)
}

#[inline]
fn validate_u8_channels(channels: u32) -> ImgResult<()> {
    if channels == 3 || channels == 4 {
        Ok(())
    } else {
        Err(ImgError::unsupported(
            format!(
                "libimg-wgpu packed u8 path supports 3 (RGB) or 4 (RGBA) channels, got {channels}"
            ),
            None,
        ))
    }
}

#[inline]
fn checked_packed_u8_len(pixels: u64, channels: u32) -> ImgResult<usize> {
    let bytes = pixels.checked_mul(u64::from(channels)).ok_or_else(|| {
        ImgError::overflow(
            "gpu_packed_u8_bytes",
            Some(pixels),
            Some(u64::from(channels)),
        )
    })?;
    usize::try_from(bytes).map_err(|_| ImgError::overflow("gpu_packed_u8_usize", Some(bytes), None))
}

#[inline]
fn checked_rgba_f32_bytes(pixels: u64) -> ImgResult<u64> {
    pixels
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("gpu_rgba_f32_bytes", Some(pixels), Some(16)))
}

fn validate_convolve_weights(weights: &[f32]) -> ImgResult<u32> {
    if weights.is_empty() || weights.len().is_multiple_of(2) {
        return Err(ImgError::malformed(
            format!(
                "separable convolution weights must have non-empty odd length, got {}",
                weights.len()
            ),
            None,
        ));
    }
    let radius = weights.len() / 2;
    if radius > MAX_CONVOLVE_RADIUS {
        return Err(ImgError::malformed_bounds(
            "separable convolution radius exceeds 512",
            None,
            MAX_CONVOLVE_RADIUS as u64,
            radius as u64,
        ));
    }
    if !weights.iter().all(|w| w.is_finite()) {
        return Err(ImgError::malformed(
            "separable convolution weights must all be finite",
            None,
        ));
    }
    Ok(radius as u32)
}

fn validate_stages_for_frame(stages: &[GpuStage], width: u32, height: u32) -> ImgResult<()> {
    for stage in stages {
        stage.validate()?;
        if let GpuStage::MaskedLerp { mask } = stage
            && mask.dims() != (width, height)
        {
            return Err(ImgError::malformed(
                format!(
                    "GpuStage::MaskedLerp mask dims {:?} mismatch frame ({width}, {height})",
                    mask.dims()
                ),
                None,
            ));
        }
    }
    Ok(())
}

const fn border_mode_code(mode: BorderMode) -> u32 {
    match mode {
        BorderMode::Clamp => 0,
        BorderMode::Zero => 1,
        BorderMode::Reflect => 2,
    }
}

fn swizzle_matrix(order: [u8; 4]) -> [[f32; 4]; 4] {
    let mut m = [[0.0f32; 4]; 4];
    for (row, &src_c) in order.iter().enumerate() {
        if (src_c as usize) < 4 {
            m[row][src_c as usize] = 1.0;
        }
    }
    m
}

fn bytes_to_rgba_f32_vec(raw: &[u8], pixels: usize) -> ImgResult<Vec<[f32; 4]>> {
    let expected = pixels.checked_mul(16).ok_or_else(|| {
        ImgError::overflow("bytes_to_rgba_f32_vec", Some(pixels as u64), Some(16))
    })?;
    if raw.len() != expected {
        return Err(ImgError::malformed_bounds(
            "RGBA f32 readback byte length mismatch",
            None,
            expected as u64,
            raw.len() as u64,
        ));
    }
    #[cfg(target_endian = "little")]
    if let Ok(typed) = bytemuck::try_cast_slice::<u8, [f32; 4]>(raw) {
        return Ok(typed.to_vec());
    }
    let mut out = Vec::with_capacity(pixels);
    for chunk in raw.as_chunks::<16>().0 {
        out.push([
            f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
            f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
        ]);
    }
    Ok(out)
}

#[inline]
fn all_finite_4(v: [f32; 4]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite() && v[3].is_finite()
}

#[inline]
fn write_vec4_f32(dst: &mut [u8], offset: usize, v: [f32; 4]) {
    for (i, ch) in v.into_iter().enumerate() {
        dst[offset + i * 4..offset + (i + 1) * 4].copy_from_slice(&ch.to_le_bytes());
    }
}

#[inline]
fn write_vec4_u32(dst: &mut [u8], offset: usize, v: [u32; 4]) {
    for (i, ch) in v.into_iter().enumerate() {
        dst[offset + i * 4..offset + (i + 1) * 4].copy_from_slice(&ch.to_le_bytes());
    }
}

/// Pixel layout of a GPU-resident [`GpuImageHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuImageFormat {
    /// Interleaved 4-channel `vec4<f32>` RGBA (`16` bytes per pixel).
    RgbaF32,
    /// Single-plane normalized `f32` 2x2 Bayer CFA mosaic (`4` bytes per pixel).
    BayerF32,
}

impl GpuImageFormat {
    #[inline]
    pub const fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::RgbaF32 => 16,
            Self::BayerF32 => 4,
        }
    }

    fn checked_bytes(self, pixels: u64) -> ImgResult<u64> {
        let bpp = self.bytes_per_pixel();
        pixels
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("gpu_image_bytes", Some(pixels), Some(bpp)))
    }
}

/// RAII handle owning a GPU-resident image `STORAGE` buffer for multi-stage [`GpuGraph`]
/// execution without intermediate CPU<->GPU roundtrips.
pub struct GpuImageHandle {
    owner_backend_id: u64,
    width: u32,
    height: u32,
    format: GpuImageFormat,
    byte_len: u64,
    mappable_primary: bool,
    // Coordinates shared `&GpuImageHandle` access across threads: read-locked during GPU
    // submissions referencing `buffer`, write-locked while directly host-mapping `buffer`.
    map_lock: RwLock<()>,
    buffer: TrackedGpuBuffer,
    // Must stay last so `buffer` drops before `DeviceLease` acquires the loader lock.
    _device_lease: Arc<DeviceLease>,
}

impl std::fmt::Debug for GpuImageHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuImageHandle")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("byte_len", &self.byte_len)
            .field("mappable_primary", &self.mappable_primary)
            .finish_non_exhaustive()
    }
}

impl GpuImageHandle {
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub const fn dims(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    pub const fn format(&self) -> GpuImageFormat {
        self.format
    }

    #[inline]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// True when backed by a `MAPPABLE_PRIMARY_BUFFERS` `STORAGE | MAP_READ` buffer
    /// that can be read back directly without an extra staging copy.
    #[inline]
    pub const fn is_mappable_primary(&self) -> bool {
        self.mappable_primary
    }

    /// Immediately destroy the underlying GPU buffer and release its VRAM accounting.
    pub fn destroy(self) {
        drop(self);
    }

    fn lock_gpu_read(&self) -> RwLockReadGuard<'_, ()> {
        self.map_lock.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_host_map(&self) -> RwLockWriteGuard<'_, ()> {
        self.map_lock
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Single operation inside a GPU-resident [`GpuGraph`] (supports both dimension-preserving
/// and format/dimension-changing stages).
#[derive(Debug, Clone, PartialEq)]
pub enum GpuGraphOp {
    /// Fused pointwise `opchain` (`RgbaF32 -> RgbaF32`).
    OpChain(GpuOpChainParams),
    /// Global scene-referred tone mapping (`RgbaF32 -> RgbaF32`).
    ToneMap(PreparedToneMap),
    /// Extended global filmic/AgX highlight roll-off or flat-log tone mapping (`RgbaF32 -> RgbaF32`).
    ToneMapRolloff(PreparedToneMapRolloff),
    /// Edge-aware guided-filter local tone mapping followed by a global curve (`RgbaF32 -> RgbaF32`).
    LocalToneMap(LocalToneMapParams),
    /// Edge-aware guided-filter local tone mapping followed by an extended roll-off curve (`RgbaF32 -> RgbaF32`).
    LocalToneMapRolloff(LocalToneMapRolloffParams),
    /// Separable 2D convolution (`RgbaF32 -> RgbaF32`, tiled `var<workgroup>` for `radius <= 20`).
    SeparableConvolve {
        weights: Vec<f32>,
        border: BorderMode,
    },
    /// Sparse `64x64` active-tile blend against the first `RgbaF32` frame at the current
    /// resolution (graph input, or output of the most recent `BayerDemosaic` /
    /// `XTransDemosaic` / `Resample` / `Mipmap2x2`).
    MaskedLerp { mask: Mask },
    /// Separable 2D resampling via [`ResampleTable`] (`RgbaF32 -> RgbaF32`).
    Resample {
        dst_width: u32,
        dst_height: u32,
        filter: ResampleFilter,
        border: BorderMode,
    },
    /// One `2x2` box-downsample mip step to [`next_mip_dims`] (`RgbaF32 -> RgbaF32`).
    Mipmap2x2,
    /// SmartRAW adaptive pre-demosaic 5x5 hot/dead-pixel suppression (`BayerF32 -> BayerF32`).
    HotPixel(GpuHotPixelParams),
    /// SmartRAW pre-demosaic CFA denoise for Bayer or 6x6 X-Trans (`BayerF32 -> BayerF32`).
    CfaDenoise(GpuCfaDenoiseParams),
    /// SmartRAW 2x2 Bayer CFA demosaic (`BayerF32 -> RgbaF32`).
    BayerDemosaic(GpuBayerDemosaicParams),
    /// SmartRAW 6×6 X-Trans CFA demosaic (`BayerF32 -> RgbaF32`).
    XTransDemosaic(GpuXTransDemosaicParams),
    /// SmartRAW highlight channel recovery (`RgbaF32 -> RgbaF32`).
    HighlightRecover(GpuHighlightRecoverParams),
    /// SmartRAW resolved Adobe DNG Camera Profile (`DCP`) color transform (`RgbaF32 -> RgbaF32`).
    DcpTransform(Box<GpuDcpParams>),
    /// SmartRAW radial lateral CA correction and purple/green defringing (`RgbaF32 -> RgbaF32`).
    Defringe(GpuDefringeParams),
    /// SmartRAW post-demosaic 5x5 edge-preserving luma/chroma denoise (`RgbaF32 -> RgbaF32`).
    RawDenoise(GpuRawDenoiseParams),
    /// Adobe Cube LUT v1.0 (`.cube`) 1D/3D application (`RgbaF32 -> RgbaF32`,
    /// tetrahedral or trilinear interpolation; non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    CubeLut(Box<GpuCubeLutParams>),
    /// Exact ICC v2/v4 `source -> proof -> display` soft-proofing with optional
    /// out-of-gamut overlay (`RgbaF32 -> RgbaF32`; non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    SoftProof(Box<GpuSoftProofParams>),
    /// Two-pass `var<workgroup>`-tiled separable Gaussian output sharpening,
    /// RGB unsharp mask, or midtone clarity (`RgbaF32 -> RgbaF32`).
    Sharpen(GpuSharpenParams),
    /// Fused GPU-resident `StyleProfile` Stages 2–6 (`RgbaF32 -> RgbaF32`,
    /// non-`wasm32` only): EV/WB/OKLab tonal shaping + `HighlightCompression`,
    /// radial vignette, separable dual-radius bloom/halation, 1D `ToneCurve1D`
    /// plus optional 1D/3D `CubeLut`, OKLab-L guided clarity & sharpen, and
    /// deterministic luminance-keyed film grain.
    #[cfg(not(target_arch = "wasm32"))]
    StyleProfile(Box<GpuStyleProfileParams>),
    /// Single-pass editorial geometry, `k1`/`k2` radial distortion, `3×3`
    /// inverse homography/keystone/rotate/scale, optional inscribed `auto_crop`,
    /// and `CropSpec` (`RgbaF32 -> RgbaF32`, resets `MaskedLerp` base;
    /// non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    Geometry(Box<GeometryTransform>),
}

impl From<GpuStage> for GpuGraphOp {
    fn from(stage: GpuStage) -> Self {
        match stage {
            GpuStage::OpChain(p) => Self::OpChain(p),
            GpuStage::ToneMap(p) => Self::ToneMap(p),
            GpuStage::ToneMapRolloff(p) => Self::ToneMapRolloff(p),
            GpuStage::LocalToneMap(p) => Self::LocalToneMap(p),
            GpuStage::LocalToneMapRolloff(p) => Self::LocalToneMapRolloff(p),
            GpuStage::HighlightRecover(p) => Self::HighlightRecover(p),
            GpuStage::RawDenoise(p) => Self::RawDenoise(p),
            GpuStage::SeparableConvolve { weights, border } => {
                Self::SeparableConvolve { weights, border }
            }
            GpuStage::MaskedLerp { mask } => Self::MaskedLerp { mask },
        }
    }
}

/// Validated pre-allocation plan computed by [`GpuGraph::plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuGraphPlan {
    pub output_width: u32,
    pub output_height: u32,
    pub output_format: GpuImageFormat,
    pub output_bytes: u64,
    /// Largest single intermediate/output GPU pixel buffer required (in bytes).
    pub max_stage_bytes: u64,
    /// Largest `MaskedLerp` base-snapshot buffer required (`0` when no mask op is present).
    pub max_mask_base_bytes: u64,
    /// Total logical compute kernel steps (e.g. `2` per `SeparableConvolve` or `Resample`).
    pub kernel_steps: usize,
    /// Estimated peak live GPU bytes during `execute_graph` (input + ping/pong + mask base +
    /// weights/resample tables + `MaskedLerp` slabs + chunk uniforms, excluding optional
    /// 32-byte timestamp query buffers).
    pub estimated_peak_bytes: u64,
    /// Estimated cumulative GPU bytes allocated/reserved during `execute_graph`
    /// (`estimated_peak_bytes` plus the exact-sized compaction output buffer on shrinking
    /// multi-step graphs).
    pub estimated_total_bytes: u64,
}

/// Multi-stage GPU-resident compute graph executed in a single compute command submission
/// with zero intermediate CPU<->GPU roundtrips.
///
/// On shrinking multi-step graphs (`max_stage_bytes > output_bytes`), a second
/// device-to-device compaction copy submission runs after freeing the inactive ping-pong
/// slot to return an exact-sized [`GpuImageHandle`]; its latency is included in
/// [`GpuStageTelemetry::t_shader_ns`] and its allocation is accounted for in
/// [`GpuGraphPlan::estimated_total_bytes`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuGraph {
    ops: Vec<GpuGraphOp>,
}

impl GpuGraph {
    pub const fn new() -> Self {
        Self { ops: Vec::new() }
    }

    pub fn push(&mut self, op: GpuGraphOp) -> &mut Self {
        self.ops.push(op);
        self
    }

    pub fn push_stage(&mut self, stage: GpuStage) -> &mut Self {
        self.ops.push(stage.into());
        self
    }

    /// Lower and append a [`CompiledOpChain`] (including `Op::ToneMap` stages).
    pub fn push_compiled_opchain(&mut self, compiled: &CompiledOpChain) -> ImgResult<&mut Self> {
        for stage in lower_compiled_opchain(compiled)? {
            self.ops.push(stage.into());
        }
        Ok(self)
    }

    pub fn opchain(&mut self, params: GpuOpChainParams) -> &mut Self {
        self.push(GpuGraphOp::OpChain(params))
    }

    /// Append an RGB 3x3 color-matrix stage preserving alpha (reusing fused `opchain`).
    pub fn color_matrix_3x3(&mut self, matrix: [[f32; 3]; 3]) -> &mut Self {
        self.push(GpuGraphOp::OpChain(GpuOpChainParams::color_matrix_3x3(
            matrix,
        )))
    }

    pub fn tone_map(&mut self, params: ToneMapParams) -> ImgResult<&mut Self> {
        let stage = GpuStage::tone_map(params)?;
        Ok(self.push_stage(stage))
    }

    pub fn tone_map_rolloff(&mut self, params: ToneMapRolloffParams) -> ImgResult<&mut Self> {
        let stage = GpuStage::tone_map_rolloff(params)?;
        Ok(self.push_stage(stage))
    }

    pub fn local_tone_map(&mut self, params: LocalToneMapParams) -> ImgResult<&mut Self> {
        let stage = GpuStage::local_tone_map(params)?;
        Ok(self.push_stage(stage))
    }

    pub fn local_tone_map_rolloff(
        &mut self,
        params: LocalToneMapRolloffParams,
    ) -> ImgResult<&mut Self> {
        let stage = GpuStage::local_tone_map_rolloff(params)?;
        Ok(self.push_stage(stage))
    }

    pub fn separable_gaussian(&mut self, sigma: f32, border: BorderMode) -> ImgResult<&mut Self> {
        let stage = GpuStage::separable_gaussian(sigma, border)?;
        Ok(self.push_stage(stage))
    }

    pub fn box_blur(&mut self, radius: u32, border: BorderMode) -> ImgResult<&mut Self> {
        let stage = GpuStage::box_blur(radius, border)?;
        Ok(self.push_stage(stage))
    }

    pub fn masked_lerp(&mut self, mask: Mask) -> &mut Self {
        self.push(GpuGraphOp::MaskedLerp { mask })
    }

    pub fn resample(
        &mut self,
        dst_width: u32,
        dst_height: u32,
        filter: ResampleFilter,
        border: BorderMode,
    ) -> &mut Self {
        self.push(GpuGraphOp::Resample {
            dst_width,
            dst_height,
            filter,
            border,
        })
    }

    pub fn mipmap_2x2(&mut self) -> &mut Self {
        self.push(GpuGraphOp::Mipmap2x2)
    }

    pub fn hot_pixel(&mut self, params: GpuHotPixelParams) -> &mut Self {
        self.push(GpuGraphOp::HotPixel(params))
    }

    pub fn cfa_denoise(&mut self, params: GpuCfaDenoiseParams) -> &mut Self {
        self.push(GpuGraphOp::CfaDenoise(params))
    }

    pub fn bayer_demosaic(&mut self, params: GpuBayerDemosaicParams) -> &mut Self {
        self.push(GpuGraphOp::BayerDemosaic(params))
    }

    pub fn xtrans_demosaic(&mut self, params: GpuXTransDemosaicParams) -> &mut Self {
        self.push(GpuGraphOp::XTransDemosaic(params))
    }

    pub fn highlight_recover(&mut self, params: GpuHighlightRecoverParams) -> &mut Self {
        self.push(GpuGraphOp::HighlightRecover(params))
    }

    pub fn dcp_transform(&mut self, params: GpuDcpParams) -> &mut Self {
        self.push(GpuGraphOp::DcpTransform(Box::new(params)))
    }

    pub fn defringe(&mut self, params: GpuDefringeParams) -> &mut Self {
        self.push(GpuGraphOp::Defringe(params))
    }

    pub fn raw_denoise(&mut self, params: GpuRawDenoiseParams) -> &mut Self {
        self.push(GpuGraphOp::RawDenoise(params))
    }

    /// Append a 1D or 3D `.cube` LUT application stage (non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn cube_lut(&mut self, params: GpuCubeLutParams) -> &mut Self {
        self.push(GpuGraphOp::CubeLut(Box::new(params)))
    }

    /// Append an ICC v2/v4 soft-proofing stage with optional out-of-gamut
    /// overlay (non-`wasm32` only). Use [`WgpuBackend::soft_proof_rgba_f32`] or
    /// [`WgpuBackend::soft_proof_rgba_f32_tiled`] when the per-pixel
    /// [`SoftProofReport`] mask or `ΔE*ab` buffer is also needed.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn soft_proof(&mut self, params: GpuSoftProofParams) -> &mut Self {
        self.push(GpuGraphOp::SoftProof(Box::new(params)))
    }

    /// Append a tiled separable Gaussian sharpen / unsharp-mask / clarity stage.
    pub fn sharpen(&mut self, params: GpuSharpenParams) -> &mut Self {
        self.push(GpuGraphOp::Sharpen(params))
    }

    /// Append a fused GPU-resident `StyleProfile` (Stages 2–6) stage (non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn style_profile(&mut self, params: GpuStyleProfileParams) -> &mut Self {
        self.push(GpuGraphOp::StyleProfile(Box::new(params)))
    }

    /// Append a single-pass editorial [`GeometryTransform`] stage (non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn geometry(&mut self, transform: GeometryTransform) -> &mut Self {
        self.push(GpuGraphOp::Geometry(Box::new(transform)))
    }

    /// Append an exact zero-resampling pixel [`CropRect`] stage (non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn crop(&mut self, rect: CropRect) -> &mut Self {
        self.geometry(crop_rect_transform(rect))
    }

    #[inline]
    pub fn ops(&self) -> &[GpuGraphOp] {
        &self.ops
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Validate all operations, format transitions, parameters, intermediate dimensions,
    /// and `ResourceBudget` bounds (including `MaskedLerp` slabs, per-op chunk uniforms,
    /// and shrinking-graph compaction against `max_total_bytes`) before any GPU buffer is
    /// allocated.
    ///
    /// Chunk-uniform counts use the baseline WebGPU `65_535` workgroups-per-dimension limit;
    /// [`WgpuBackend::execute_graph`] re-validates against the active adapter's exact limit.
    pub fn plan(
        &self,
        width: u32,
        height: u32,
        format: GpuImageFormat,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphPlan> {
        self.plan_with_max_wg(width, height, format, DEFAULT_PLAN_MAX_WG_PER_DIM, budget)
    }

    fn plan_with_max_wg(
        &self,
        width: u32,
        height: u32,
        format: GpuImageFormat,
        max_wg_per_dim: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphPlan> {
        let (plan, _) = self.plan_with_limits_ext(
            (width, height, format),
            PlanLimits {
                max_wg_per_dim,
                pointwise_wg: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D],
                horiz_wg: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D],
                geometry_wg: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D],
                max_mega_bytes: MAX_MEGA_DATA_BYTES,
                external_guided: false,
            },
            budget,
        )?;
        Ok(plan)
    }

    fn plan_with_limits_ext(
        &self,
        spec: (u32, u32, GpuImageFormat),
        limits: PlanLimits,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuGraphPlan, GraphScratchSpec)> {
        let PlanLimits {
            max_wg_per_dim,
            pointwise_wg,
            horiz_wg,
            geometry_wg,
            max_mega_bytes,
            external_guided,
        } = limits;
        #[cfg(target_arch = "wasm32")]
        let _ = (horiz_wg, geometry_wg);
        let (width, height, format) = spec;
        if self.ops.len() > MAX_GPU_GRAPH_OPS {
            return Err(ImgError::malformed_bounds(
                "GpuGraph exceeds maximum operation count",
                None,
                MAX_GPU_GRAPH_OPS as u64,
                self.ops.len() as u64,
            ));
        }
        let in_px = check_gpu_frame_dims(width, height, budget)?;
        let in_bytes = format.checked_bytes(in_px)?;
        budget.check_alloc_bytes(in_bytes)?;

        let mut cur_w = width;
        let mut cur_h = height;
        let mut cur_fmt = format;
        let mut max_stage_bytes = in_bytes;
        let mut max_mask_base_bytes = 0u64;
        let mut scratch = GraphScratchSpec::default();
        let mut kernel_steps = 0usize;
        let mut aux_bytes = 0u64;
        let add_aux = |acc: &mut u64, add: u64| -> ImgResult<()> {
            *acc = acc
                .checked_add(add)
                .ok_or_else(|| ImgError::overflow("gpu_graph_aux", None, None))?;
            Ok(())
        };

        let segments = partition_graph_segments(&self.ops, max_mega_bytes);
        for seg in &segments {
            let (idx, op) = match *seg {
                GraphSegment::Single(idx) => (idx, &self.ops[idx]),
                GraphSegment::FusedPointwise {
                    start,
                    end,
                    data_bytes,
                } => {
                    for (i, stage) in self.ops[start..end].iter().enumerate() {
                        validate_mega_op(start + i, stage, cur_fmt, budget)?;
                    }
                    let mb = align_up_copy(data_bytes.max(COPY_ALIGN))?;
                    budget.check_alloc_bytes(mb)?;
                    scratch.max_aux_storage = scratch.max_aux_storage.max(mb);
                    add_aux(&mut aux_bytes, mb)?;
                    add_aux(&mut scratch.shared_aux, mb)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d_for_wg(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            pointwise_wg,
                            RGBA_MEGA_UNIFORM_BYTES,
                        )?,
                    )?;
                    kernel_steps += 1;
                    continue;
                }
                GraphSegment::FusedSharpen {
                    sharpen_idx,
                    end,
                    data_bytes,
                } => {
                    let GpuGraphOp::Sharpen(ref p) = self.ops[sharpen_idx] else {
                        return Err(ImgError::malformed(
                            "internal GpuGraph fused sharpen segment mismatch",
                            None,
                        ));
                    };
                    require_graph_format(sharpen_idx, "Sharpen", cur_fmt, GpuImageFormat::RgbaF32)?;
                    p.validate()?;
                    for (i, stage) in self.ops[sharpen_idx + 1..end].iter().enumerate() {
                        validate_mega_op(sharpen_idx + 1 + i, stage, cur_fmt, budget)?;
                    }
                    let dst_bytes = checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?;
                    scratch.a = scratch.a.max(dst_bytes);
                    let mb = align_up_copy(data_bytes.max(COPY_ALIGN))?;
                    budget.check_alloc_bytes(mb)?;
                    scratch.max_aux_storage = scratch.max_aux_storage.max(mb);
                    add_aux(&mut aux_bytes, mb)?;
                    add_aux(&mut scratch.shared_aux, mb)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            SHARPEN_UNIFORM_BYTES,
                        )?,
                    )?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            SHARPEN_MEGA_UNIFORM_BYTES,
                        )?,
                    )?;
                    kernel_steps += 2;
                    continue;
                }
            };
            match op {
                GpuGraphOp::OpChain(p) => {
                    require_graph_format(idx, "OpChain", cur_fmt, GpuImageFormat::RgbaF32)?;
                    p.validate()?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d_for_wg(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            pointwise_wg,
                            176,
                        )?,
                    )?;
                    kernel_steps += 1;
                }
                GpuGraphOp::ToneMap(p) => {
                    require_graph_format(idx, "ToneMap", cur_fmt, GpuImageFormat::RgbaF32)?;
                    validate_prepared_tonemap(p)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d_for_wg(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            pointwise_wg,
                            48,
                        )?,
                    )?;
                    kernel_steps += 1;
                }
                GpuGraphOp::ToneMapRolloff(p) => {
                    require_graph_format(idx, "ToneMapRolloff", cur_fmt, GpuImageFormat::RgbaF32)?;
                    validate_prepared_tonemap_rolloff(p)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d_for_wg(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            pointwise_wg,
                            48,
                        )?,
                    )?;
                    kernel_steps += 1;
                }
                GpuGraphOp::LocalToneMap(p) => {
                    require_graph_format(idx, "LocalToneMap", cur_fmt, GpuImageFormat::RgbaF32)?;
                    let spec = LtmSpec::from_global(*p)?;
                    let (u_bytes, plane_bytes, steps) =
                        plan_ltm_cost(cur_w, cur_h, max_wg_per_dim, pointwise_wg, spec.is_noop)?;
                    add_aux(&mut aux_bytes, u_bytes)?;
                    scratch.a = scratch.a.max(plane_bytes);
                    scratch.b = scratch.b.max(plane_bytes);
                    kernel_steps += steps;
                }
                GpuGraphOp::LocalToneMapRolloff(p) => {
                    require_graph_format(
                        idx,
                        "LocalToneMapRolloff",
                        cur_fmt,
                        GpuImageFormat::RgbaF32,
                    )?;
                    let spec = LtmSpec::from_rolloff(*p)?;
                    let (u_bytes, plane_bytes, steps) =
                        plan_ltm_cost(cur_w, cur_h, max_wg_per_dim, pointwise_wg, spec.is_noop)?;
                    add_aux(&mut aux_bytes, u_bytes)?;
                    scratch.a = scratch.a.max(plane_bytes);
                    scratch.b = scratch.b.max(plane_bytes);
                    kernel_steps += steps;
                }
                GpuGraphOp::HighlightRecover(p) => {
                    require_graph_format(
                        idx,
                        "HighlightRecover",
                        cur_fmt,
                        GpuImageFormat::RgbaF32,
                    )?;
                    p.validate()?;
                    if p.mode == GpuHighlightRecoveryMode::Guided {
                        let (u_bytes, pa, pb, steps) = plan_guided_cost(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            p.strength == 0.0 || external_guided,
                        )?;
                        add_aux(&mut aux_bytes, u_bytes)?;
                        scratch.a = scratch.a.max(pa);
                        scratch.b = scratch.b.max(pb);
                        kernel_steps += steps;
                    } else {
                        add_aux(
                            &mut aux_bytes,
                            chunk_uniform_bytes_2d(cur_w, cur_h, max_wg_per_dim, 48)?,
                        )?;
                        kernel_steps += 1;
                    }
                }
                GpuGraphOp::Defringe(p) => {
                    require_graph_format(idx, "Defringe", cur_fmt, GpuImageFormat::RgbaF32)?;
                    p.validate()?;
                    let (u_bytes, needs_ca, steps) =
                        plan_defringe_cost(cur_w, cur_h, max_wg_per_dim, p)?;
                    add_aux(&mut aux_bytes, u_bytes)?;
                    if needs_ca {
                        scratch.ca = scratch.ca.max(DEFRINGE_CA_BUF_BYTES);
                    }
                    kernel_steps += steps;
                }
                GpuGraphOp::RawDenoise(p) => {
                    require_graph_format(idx, "RawDenoise", cur_fmt, GpuImageFormat::RgbaF32)?;
                    p.validate()?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(cur_w, cur_h, max_wg_per_dim, 64)?,
                    )?;
                    kernel_steps += 1;
                }
                GpuGraphOp::HotPixel(p) => {
                    require_graph_format(idx, "HotPixel", cur_fmt, GpuImageFormat::BayerF32)?;
                    p.validate()?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(cur_w, cur_h, max_wg_per_dim, 64)?,
                    )?;
                    kernel_steps += 1;
                }
                GpuGraphOp::CfaDenoise(p) => {
                    require_graph_format(idx, "CfaDenoise", cur_fmt, GpuImageFormat::BayerF32)?;
                    p.validate()?;
                    let (_, n_passes) = p.pass_modes();
                    let per_pass = chunk_uniform_bytes_2d(cur_w, cur_h, max_wg_per_dim, 64)?;
                    let total_u = per_pass
                        .checked_mul(n_passes as u64)
                        .ok_or_else(|| ImgError::overflow("gpu_graph_cfa_denoise_u", None, None))?;
                    add_aux(&mut aux_bytes, total_u)?;
                    kernel_steps += n_passes;
                }
                GpuGraphOp::SeparableConvolve { weights, .. } => {
                    require_graph_format(
                        idx,
                        "SeparableConvolve",
                        cur_fmt,
                        GpuImageFormat::RgbaF32,
                    )?;
                    let _ = validate_convolve_weights(weights)?;
                    let wb = (weights.len() as u64)
                        .checked_mul(4)
                        .ok_or_else(|| ImgError::overflow("gpu_graph_weights", None, None))?;
                    add_aux(&mut aux_bytes, wb)?;
                    add_aux(&mut scratch.shared_aux, wb)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(cur_w, cur_h, max_wg_per_dim, 32)?,
                    )?;
                    kernel_steps += 2;
                }
                GpuGraphOp::MaskedLerp { mask } => {
                    require_graph_format(idx, "MaskedLerp", cur_fmt, GpuImageFormat::RgbaF32)?;
                    if mask.dims() != (cur_w, cur_h) {
                        return Err(ImgError::malformed(
                            format!(
                                "GpuGraph op {idx} MaskedLerp mask dims {:?} mismatch ({cur_w}, {cur_h})",
                                mask.dims()
                            ),
                            None,
                        ));
                    }
                    let cur_bytes = checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?;
                    max_mask_base_bytes = max_mask_base_bytes.max(cur_bytes);
                    let mask_layout = estimate_mask_buffer_layout(mask, max_wg_per_dim)?;
                    add_aux(&mut aux_bytes, mask_layout.total_bytes)?;
                    kernel_steps += 1;
                }
                GpuGraphOp::Resample {
                    dst_width,
                    dst_height,
                    filter,
                    ..
                } => {
                    require_graph_format(idx, "Resample", cur_fmt, GpuImageFormat::RgbaF32)?;
                    let mid_px = check_gpu_frame_dims(*dst_width, cur_h, budget)?;
                    let dst_px = check_gpu_frame_dims(*dst_width, *dst_height, budget)?;
                    let mid_bytes = checked_rgba_f32_bytes(mid_px)?;
                    let dst_bytes = checked_rgba_f32_bytes(dst_px)?;
                    let tx = ResampleTable::byte_size_estimate(cur_w, *dst_width, *filter)?;
                    let ty = ResampleTable::byte_size_estimate(cur_h, *dst_height, *filter)?;
                    budget.check_alloc_bytes(mid_bytes)?;
                    budget.check_alloc_bytes(dst_bytes)?;
                    add_aux(&mut aux_bytes, tx)?;
                    add_aux(&mut aux_bytes, ty)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(*dst_width, cur_h, max_wg_per_dim, 32)?,
                    )?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(*dst_width, *dst_height, max_wg_per_dim, 32)?,
                    )?;
                    max_stage_bytes = max_stage_bytes.max(mid_bytes).max(dst_bytes);
                    cur_w = *dst_width;
                    cur_h = *dst_height;
                    kernel_steps += 2;
                }
                GpuGraphOp::Mipmap2x2 => {
                    require_graph_format(idx, "Mipmap2x2", cur_fmt, GpuImageFormat::RgbaF32)?;
                    let (dw, dh) = next_mip_dims(cur_w, cur_h);
                    let dst_px = check_gpu_frame_dims(dw, dh, budget)?;
                    let dst_bytes = checked_rgba_f32_bytes(dst_px)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(dw, dh, max_wg_per_dim, 32)?,
                    )?;
                    max_stage_bytes = max_stage_bytes.max(dst_bytes);
                    cur_w = dw;
                    cur_h = dh;
                    kernel_steps += 1;
                }
                GpuGraphOp::BayerDemosaic(p) => {
                    require_graph_format(idx, "BayerDemosaic", cur_fmt, GpuImageFormat::BayerF32)?;
                    p.validate()?;
                    let dst_bytes = checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?;
                    budget.check_alloc_bytes(dst_bytes)?;
                    let per_pass = chunk_uniform_bytes_2d(cur_w, cur_h, max_wg_per_dim, 48)?;
                    let steps = if cur_w < 2 || cur_h < 2 {
                        1usize
                    } else {
                        match p.algorithm {
                            GpuBayerAlgorithm::Bilinear | GpuBayerAlgorithm::MalvarHeCutler => 1,
                            GpuBayerAlgorithm::Rcd => {
                                scratch.a = scratch.a.max(dst_bytes);
                                4
                            }
                            GpuBayerAlgorithm::Amaze => {
                                scratch.a = scratch.a.max(dst_bytes);
                                scratch.b = scratch.b.max(dst_bytes);
                                6
                            }
                            GpuBayerAlgorithm::DualRcdAmaze => {
                                scratch.a = scratch.a.max(dst_bytes);
                                scratch.b = scratch.b.max(dst_bytes);
                                scratch.c = scratch.c.max(dst_bytes);
                                10
                            }
                        }
                    };
                    let total_u = per_pass
                        .checked_mul(steps as u64)
                        .ok_or_else(|| ImgError::overflow("gpu_graph_bayer_u", None, None))?;
                    add_aux(&mut aux_bytes, total_u)?;
                    max_stage_bytes = max_stage_bytes.max(dst_bytes);
                    cur_fmt = GpuImageFormat::RgbaF32;
                    kernel_steps += steps;
                }
                GpuGraphOp::DcpTransform(p) => {
                    require_graph_format(idx, "DcpTransform", cur_fmt, GpuImageFormat::RgbaF32)?;
                    p.validate()?;
                    let lut_bytes = p.packed_lut_bytes()?;
                    budget.check_alloc_bytes(lut_bytes)?;
                    scratch.max_aux_storage = scratch.max_aux_storage.max(lut_bytes);
                    add_aux(&mut aux_bytes, lut_bytes)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(cur_w, cur_h, max_wg_per_dim, DCP_UNIFORM_BYTES)?,
                    )?;
                    kernel_steps += 1;
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::CubeLut(p) => {
                    require_graph_format(idx, "CubeLut", cur_fmt, GpuImageFormat::RgbaF32)?;
                    p.validate()?;
                    let lut_bytes = align_up_copy((p.lut.table_bytes() as u64).max(COPY_ALIGN))?;
                    budget.check_alloc_bytes(lut_bytes)?;
                    scratch.max_aux_storage = scratch.max_aux_storage.max(lut_bytes);
                    add_aux(&mut aux_bytes, lut_bytes)?;
                    add_aux(&mut scratch.shared_aux, lut_bytes)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            CUBE_LUT_UNIFORM_BYTES,
                        )?,
                    )?;
                    kernel_steps += 1;
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::SoftProof(p) => {
                    require_graph_format(idx, "SoftProof", cur_fmt, GpuImageFormat::RgbaF32)?;
                    p.validate()?;
                    let prog_bytes = align_up_copy((p.program.byte_len() as u64).max(COPY_ALIGN))?;
                    budget.check_alloc_bytes(prog_bytes)?;
                    scratch.max_aux_storage = scratch.max_aux_storage.max(prog_bytes);
                    add_aux(&mut aux_bytes, prog_bytes)?;
                    add_aux(&mut aux_bytes, COPY_ALIGN)?;
                    add_aux(&mut scratch.shared_aux, prog_bytes)?;
                    add_aux(&mut scratch.shared_aux, COPY_ALIGN)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            SOFTPROOF_UNIFORM_BYTES,
                        )?,
                    )?;
                    kernel_steps += 1;
                }
                GpuGraphOp::Sharpen(p) => {
                    require_graph_format(idx, "Sharpen", cur_fmt, GpuImageFormat::RgbaF32)?;
                    p.validate()?;
                    let dst_bytes = checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?;
                    scratch.a = scratch.a.max(dst_bytes);
                    let taps = u64::from(p.halo_radius()) * 2 + 1;
                    let wb = align_up_copy(taps * 4)?;
                    scratch.max_aux_storage = scratch.max_aux_storage.max(wb);
                    add_aux(&mut aux_bytes, wb)?;
                    add_aux(&mut scratch.shared_aux, wb)?;
                    let per_pass = chunk_uniform_bytes_2d(
                        cur_w,
                        cur_h,
                        max_wg_per_dim,
                        SHARPEN_UNIFORM_BYTES,
                    )?;
                    add_aux(
                        &mut aux_bytes,
                        per_pass
                            .checked_mul(2)
                            .ok_or_else(|| ImgError::overflow("gpu_graph_sharpen_u", None, None))?,
                    )?;
                    kernel_steps += 2;
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::StyleProfile(p) => {
                    require_graph_format(idx, "StyleProfile", cur_fmt, GpuImageFormat::RgbaF32)?;
                    p.validate()?;
                    let counts = p.pass_counts();
                    if counts.needs_scratch_a || counts.needs_scratch_b {
                        let dst_bytes =
                            checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?;
                        if counts.needs_scratch_a {
                            scratch.a = scratch.a.max(dst_bytes);
                        }
                        if counts.needs_scratch_b {
                            scratch.b = scratch.b.max(dst_bytes);
                        }
                    }
                    let data_bytes = p.data_bytes()?;
                    budget.check_alloc_bytes(data_bytes)?;
                    scratch.max_aux_storage = scratch.max_aux_storage.max(data_bytes);
                    add_aux(&mut aux_bytes, data_bytes)?;
                    add_aux(&mut scratch.shared_aux, data_bytes)?;
                    let pw_u = chunk_uniform_bytes_2d_for_wg(
                        cur_w,
                        cur_h,
                        max_wg_per_dim,
                        pointwise_wg,
                        STYLE_PW_UNIFORM_BYTES,
                    )?;
                    add_aux(
                        &mut aux_bytes,
                        pw_u.checked_mul(counts.pw_passes).ok_or_else(|| {
                            ImgError::overflow("gpu_graph_style_pw_u", None, None)
                        })?,
                    )?;
                    if counts.sp_pw_passes > 0 {
                        let sp_u = chunk_uniform_bytes_2d_for_wg(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            pointwise_wg,
                            STYLE_SP_UNIFORM_BYTES,
                        )?;
                        add_aux(
                            &mut aux_bytes,
                            sp_u.checked_mul(counts.sp_pw_passes).ok_or_else(|| {
                                ImgError::overflow("gpu_graph_style_sp_u", None, None)
                            })?,
                        )?;
                    }
                    if counts.sp_h_passes > 0 {
                        let sh_u = chunk_uniform_bytes_2d_for_wg(
                            cur_w,
                            cur_h,
                            max_wg_per_dim,
                            horiz_wg,
                            STYLE_SP_UNIFORM_BYTES,
                        )?;
                        add_aux(
                            &mut aux_bytes,
                            sh_u.checked_mul(counts.sp_h_passes).ok_or_else(|| {
                                ImgError::overflow("gpu_graph_style_sh_u", None, None)
                            })?,
                        )?;
                    }
                    kernel_steps += counts.total();
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::Geometry(t) => {
                    require_graph_format(idx, "Geometry", cur_fmt, GpuImageFormat::RgbaF32)?;
                    let (gplan, _) = plan_gpu_geometry(cur_w, cur_h, t, budget)?;
                    let (dw, dh) = gplan.output_dims();
                    let dst_bytes = gplan.output_bytes();
                    budget.check_alloc_bytes(dst_bytes)?;
                    add_aux(
                        &mut aux_bytes,
                        chunk_uniform_bytes_2d_for_wg(
                            dw,
                            dh,
                            max_wg_per_dim,
                            geometry_wg,
                            GEOMETRY_UNIFORM_BYTES,
                        )?,
                    )?;
                    max_stage_bytes = max_stage_bytes.max(dst_bytes);
                    cur_w = dw;
                    cur_h = dh;
                    kernel_steps += 1;
                }
                GpuGraphOp::XTransDemosaic(p) => {
                    require_graph_format(idx, "XTransDemosaic", cur_fmt, GpuImageFormat::BayerF32)?;
                    p.validate()?;
                    let dst_bytes = checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?;
                    budget.check_alloc_bytes(dst_bytes)?;
                    let steps = match p.algorithm {
                        GpuXTransAlgorithm::Bilinear => 1usize,
                        GpuXTransAlgorithm::Directional => {
                            scratch.a = scratch.a.max(dst_bytes);
                            2
                        }
                        GpuXTransAlgorithm::Markesteijn => {
                            scratch.a = scratch.a.max(dst_bytes);
                            scratch.b = scratch.b.max(dst_bytes);
                            10
                        }
                    };
                    let per_pass = chunk_uniform_bytes_2d(cur_w, cur_h, max_wg_per_dim, 64)?;
                    let total_u = per_pass
                        .checked_mul(steps as u64)
                        .ok_or_else(|| ImgError::overflow("gpu_graph_xtrans_u", None, None))?;
                    add_aux(&mut aux_bytes, total_u)?;
                    max_stage_bytes = max_stage_bytes.max(dst_bytes);
                    cur_fmt = GpuImageFormat::RgbaF32;
                    kernel_steps += steps;
                }
            }
        }

        scratch.per_exec_aux = aux_bytes;
        add_aux(&mut aux_bytes, scratch.total_bytes()?)?;

        let output_bytes = cur_fmt.checked_bytes(u64::from(cur_w) * u64::from(cur_h))?;
        let needs_pong = segments_need_pong(&self.ops, &segments, kernel_steps);
        let scratch_slots = if needs_pong { 2u64 } else { 1u64 };
        let slot_bytes = if needs_pong {
            max_stage_bytes
        } else {
            output_bytes
        };
        let min_peak = in_bytes
            .checked_add(
                slot_bytes
                    .checked_mul(scratch_slots)
                    .ok_or_else(|| ImgError::overflow("gpu_graph_slots", None, None))?,
            )
            .and_then(|v| v.checked_add(max_mask_base_bytes))
            .and_then(|v| v.checked_add(aux_bytes))
            .ok_or_else(|| ImgError::overflow("gpu_graph_peak_bytes", None, None))?;
        budget.check_alloc_bytes(min_peak)?;
        let compact_bytes = if slot_bytes == output_bytes {
            0u64
        } else {
            output_bytes
        };
        let min_total = min_peak
            .checked_add(compact_bytes)
            .ok_or_else(|| ImgError::overflow("gpu_graph_total_bytes", None, None))?;
        if min_total > budget.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                budget.max_total_bytes,
                min_total,
            ));
        }

        Ok((
            GpuGraphPlan {
                output_width: cur_w,
                output_height: cur_h,
                output_format: cur_fmt,
                output_bytes,
                max_stage_bytes,
                max_mask_base_bytes,
                kernel_steps,
                estimated_peak_bytes: min_peak,
                estimated_total_bytes: min_total,
            },
            scratch,
        ))
    }
}

/// Host RGBA `f32` output and combined telemetry from [`WgpuBackend::run_graph_rgba_f32`]
/// or [`WgpuBackend::run_graph_bayer_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct GpuGraphOutput {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
    pub telemetry: GpuStageTelemetry,
}

struct LedgerReservation {
    size: u64,
    ledger: Arc<GpuVramLedger>,
}

impl LedgerReservation {
    fn acquire(ledger: &Arc<GpuVramLedger>, size: u64, budget: &ResourceBudget) -> ImgResult<Self> {
        ledger.record_alloc(size, budget)?;
        Ok(Self {
            size,
            ledger: Arc::clone(ledger),
        })
    }
}

impl Drop for LedgerReservation {
    fn drop(&mut self) {
        self.ledger.record_free(self.size);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnaryKind {
    OpChain,
    ToneMap,
    HighlightRecover,
    RawDenoise,
    HotPixel,
    CfaDenoise,
    Mipmap2x2,
    BayerDemosaic,
    XTransDemosaic,
    #[cfg(not(target_arch = "wasm32"))]
    Geometry,
}

enum PreparedGraphOp {
    Unary {
        kind: UnaryKind,
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
        resets_mask_base: bool,
        out_bytes: u64,
    },
    BayerMultiPass(Box<PreparedBayerMulti>),
    XTransMultiPass(Box<PreparedXTransMulti>),
    DcpTransform {
        lut: TrackedGpuBuffer,
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    CubeLut {
        lut: Arc<TrackedGpuBuffer>,
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    SoftProof {
        program: Arc<TrackedGpuBuffer>,
        diag_dummy: Arc<TrackedGpuBuffer>,
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    Sharpen {
        weights: Arc<TrackedGpuBuffer>,
        h_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
        v_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    FusedPointwise {
        mega_data: Arc<TrackedGpuBuffer>,
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    FusedSharpen {
        mega_data: Arc<TrackedGpuBuffer>,
        h_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
        v_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    StyleProfile(Box<PreparedStyleProfile>),
    GuidedHighlight(Box<PreparedGuided>),
    Defringe(Box<PreparedDefringe>),
    SeparableConvolve {
        weights: Arc<TrackedGpuBuffer>,
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
    },
    LocalToneMap(Box<PreparedLtm>),
    Resample {
        h_idx: TrackedGpuBuffer,
        h_wt: TrackedGpuBuffer,
        h_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
        v_idx: TrackedGpuBuffer,
        v_wt: TrackedGpuBuffer,
        v_chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
        out_bytes: u64,
    },
    MaskedLerp {
        mask: PreparedMask,
        frame_bytes: u64,
    },
}

impl PreparedGraphOp {
    fn pass_count(&self) -> usize {
        match self {
            Self::Unary { chunk_uniforms, .. } => chunk_uniforms.len(),
            Self::BayerMultiPass(b) => b.pass_count(),
            Self::XTransMultiPass(x) => x.pass_count(),
            Self::DcpTransform { chunk_uniforms, .. } => chunk_uniforms.len(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::CubeLut { chunk_uniforms, .. } => chunk_uniforms.len(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::SoftProof { chunk_uniforms, .. } => chunk_uniforms.len(),
            Self::Sharpen {
                h_chunks, v_chunks, ..
            }
            | Self::FusedSharpen {
                h_chunks, v_chunks, ..
            } => h_chunks.len() + v_chunks.len(),
            Self::FusedPointwise { chunk_uniforms, .. } => chunk_uniforms.len(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::StyleProfile(s) => s.pass_count(),
            Self::GuidedHighlight(g) => g.pass_count(),
            Self::Defringe(d) => d.pass_count(),
            Self::SeparableConvolve { chunk_uniforms, .. } => chunk_uniforms.len() * 2,
            Self::LocalToneMap(ltm) => ltm.pass_count(),
            Self::Resample {
                h_chunks, v_chunks, ..
            } => h_chunks.len() + v_chunks.len(),
            Self::MaskedLerp { mask, .. } => mask.chunk_uniforms.len(),
        }
    }

    #[inline]
    const fn supports_compact_roi(&self) -> bool {
        match self {
            Self::FusedPointwise { .. } | Self::FusedSharpen { .. } => true,
            #[cfg(not(target_arch = "wasm32"))]
            Self::StyleProfile(_) => true,
            _ => false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GraphSlot {
    Input,
    Ping,
    Pong,
}

impl WgpuBackend {
    /// Upload an RGBA `f32` frame into a GPU-resident [`GpuImageHandle`] using
    /// [`GpuStagingMode::Auto`].
    pub fn upload_rgba_f32(
        &self,
        width: u32,
        height: u32,
        pixels: &[[f32; 4]],
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        self.upload_rgba_f32_with_mode(width, height, pixels, GpuStagingMode::Auto, budget)
    }

    /// Upload an RGBA `f32` frame into a GPU-resident [`GpuImageHandle`] with explicit
    /// [`GpuStagingMode`].
    pub fn upload_rgba_f32_with_mode(
        &self,
        width: u32,
        height: u32,
        pixels: &[[f32; 4]],
        mode: GpuStagingMode,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        let px = self.validate_frame_dims(width, height, budget)?;
        if pixels.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "upload_rgba_f32 pixel count mismatch",
                None,
                px,
                pixels.len() as u64,
            ));
        }
        self.upload_raw_handle(
            (width, height, GpuImageFormat::RgbaF32),
            bytemuck::cast_slice(pixels),
            mode,
            budget,
        )
    }

    /// Upload a normalized single-plane `f32` Bayer CFA mosaic into a GPU-resident
    /// [`GpuImageHandle`] using [`GpuStagingMode::Auto`].
    pub fn upload_bayer_f32(
        &self,
        width: u32,
        height: u32,
        plane: &[f32],
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        self.upload_bayer_f32_with_mode(width, height, plane, GpuStagingMode::Auto, budget)
    }

    /// Upload a normalized single-plane `f32` Bayer CFA mosaic with explicit [`GpuStagingMode`].
    pub fn upload_bayer_f32_with_mode(
        &self,
        width: u32,
        height: u32,
        plane: &[f32],
        mode: GpuStagingMode,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        let px =
            self.validate_frame_dims_for_format(width, height, GpuImageFormat::BayerF32, budget)?;
        if plane.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "upload_bayer_f32 sample count mismatch",
                None,
                px,
                plane.len() as u64,
            ));
        }
        self.upload_raw_handle(
            (width, height, GpuImageFormat::BayerF32),
            bytemuck::cast_slice(plane),
            mode,
            budget,
        )
    }

    /// Upload packed RGB8/RGBA8 bytes and convert to a GPU-resident `RgbaF32`
    /// [`GpuImageHandle`].
    pub fn upload_packed_u8(
        &self,
        input: PackedU8Input<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        validate_u8_channels(input.channels)?;
        let px = self.validate_frame_dims(input.width, input.height, budget)?;
        let expected = checked_packed_u8_len(px, input.channels)?;
        if input.bytes.len() != expected {
            return Err(ImgError::malformed_bounds(
                "upload_packed_u8 byte length mismatch",
                None,
                expected as u64,
                input.bytes.len() as u64,
            ));
        }
        let f32_bytes = checked_rgba_f32_bytes(px)?;
        let zero_copy = self.uses_zero_copy_staging();
        let ledger = GpuVramLedger::new();
        let t_up = Instant::now();
        let src_buf = self.upload_storage_maybe_zero_copy(
            &ledger,
            "libimg-handle-src-u8",
            input.bytes,
            zero_copy,
            budget,
        )?;
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());

        let dst_usage = storage_handle_usage(zero_copy);
        let dst_buf = self.alloc_buffer(
            &ledger,
            "libimg-handle-rgba-f32",
            f32_bytes,
            dst_usage,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let t_sh = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-upload-u8-enc"),
            });
        let mut transient = Vec::new();
        {
            let mut ectx = EncodeCtx {
                encoder: &mut encoder,
                ledger: &ledger,
                transient: &mut transient,
                budget,
            };
            self.encode_u8_to_f32(
                &mut ectx,
                (input.width, input.height, input.channels),
                &src_buf.buffer,
                &dst_buf.buffer,
            )?;
        }
        self.queue.submit(Some(encoder.finish()));
        self.poll_wait()?;
        let t_shader_ns = elapsed_ns_nonzero(t_sh.elapsed());
        drop(transient);
        drop(src_buf);

        let transfer = ledger.snapshot();
        let handle = GpuImageHandle {
            owner_backend_id: self.backend_id,
            width: input.width,
            height: input.height,
            format: GpuImageFormat::RgbaF32,
            byte_len: f32_bytes,
            mappable_primary: zero_copy,
            map_lock: RwLock::new(()),
            buffer: dst_buf,
            _device_lease: Arc::clone(&self.device_lease),
        };
        Ok((
            handle,
            GpuStageTelemetry {
                t_upload_ns,
                t_shader_ns,
                t_gpu_ns: None,
                t_readback_ns: 0,
                used_timestamp_query: false,
                used_zero_copy: zero_copy,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        ))
    }

    /// Read back a GPU-resident `RgbaF32` [`GpuImageHandle`] into host memory.
    ///
    /// When `handle.is_mappable_primary()` is `true`, maps the primary `STORAGE` buffer
    /// directly without allocating a staging buffer or issuing a GPU copy.
    pub fn readback_rgba_f32(
        &self,
        handle: &GpuImageHandle,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, GpuStageTelemetry)> {
        let ledger = GpuVramLedger::new();
        self.readback_rgba_f32_in_ledger(handle, &ledger, true, budget)
    }

    fn readback_rgba_f32_in_ledger(
        &self,
        handle: &GpuImageHandle,
        ledger: &Arc<GpuVramLedger>,
        reserve_handle: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, GpuStageTelemetry)> {
        self.check_handle_owner(handle)?;
        if handle.format != GpuImageFormat::RgbaF32 {
            return Err(ImgError::malformed(
                format!(
                    "readback_rgba_f32 requires RgbaF32 handle, got {:?}",
                    handle.format
                ),
                None,
            ));
        }
        let px = self.validate_frame_dims(handle.width, handle.height, budget)?;
        let px_usize = usize::try_from(px)
            .map_err(|_| ImgError::overflow("gpu_readback_pixels_usize", Some(px), None))?;
        let handle_res = if reserve_handle {
            Some(LedgerReservation::acquire(
                ledger,
                handle.buffer.size,
                budget,
            )?)
        } else {
            None
        };

        let t_rb = Instant::now();
        let pixels = if handle.mappable_primary {
            let _map_guard = handle.lock_host_map();
            self.map_read_rgba_f32_vec(ledger, &handle.buffer.buffer, handle.byte_len, px_usize)?
        } else {
            let rb = self.alloc_buffer(
                ledger,
                "libimg-handle-readback",
                handle.byte_len,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::HOST_OR_UNIFORM,
                budget,
            )?;
            let out = {
                let _gpu_guard = handle.lock_gpu_read();
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("libimg-handle-readback-enc"),
                        });
                encoder.copy_buffer_to_buffer(
                    &handle.buffer.buffer,
                    0,
                    &rb.buffer,
                    0,
                    handle.byte_len,
                );
                self.queue.submit(Some(encoder.finish()));
                self.map_read_rgba_f32_vec(ledger, &rb.buffer, handle.byte_len, px_usize)?
            };
            drop(rb);
            out
        };
        let t_readback_ns = elapsed_ns_nonzero(t_rb.elapsed());
        drop(handle_res);

        Ok((
            pixels,
            GpuStageTelemetry {
                t_upload_ns: 0,
                t_shader_ns: 0,
                t_gpu_ns: None,
                t_readback_ns,
                used_timestamp_query: false,
                used_zero_copy: handle.mappable_primary,
                memory_architecture: self.memory_architecture(),
                transfer: ledger.snapshot(),
            },
        ))
    }

    /// Quantize and read back a GPU-resident `RgbaF32` [`GpuImageHandle`] as tightly
    /// packed RGB8 (`channels = 3`) or RGBA8 (`channels = 4`).
    pub fn readback_packed_u8(
        &self,
        handle: &GpuImageHandle,
        channels: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<u8>, GpuStageTelemetry)> {
        self.check_handle_owner(handle)?;
        validate_u8_channels(channels)?;
        if handle.format != GpuImageFormat::RgbaF32 {
            return Err(ImgError::malformed(
                format!(
                    "readback_packed_u8 requires RgbaF32 handle, got {:?}",
                    handle.format
                ),
                None,
            ));
        }
        let px = self.validate_frame_dims(handle.width, handle.height, budget)?;
        let out_len = checked_packed_u8_len(px, channels)?;
        let out_aligned = align_up_copy((out_len as u64).max(COPY_ALIGN))?;
        let zero_copy = self.uses_zero_copy_staging()
            || (handle.mappable_primary && self.mappable_primary_buffers_enabled);
        let ledger = GpuVramLedger::new();
        let handle_res = LedgerReservation::acquire(&ledger, handle.buffer.size, budget)?;

        let dst_buf = self.alloc_buffer(
            &ledger,
            "libimg-handle-dst-u8",
            out_aligned,
            storage_handle_usage(zero_copy),
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let rb_buf = if zero_copy {
            None
        } else {
            Some(self.alloc_buffer(
                &ledger,
                "libimg-handle-rb-u8",
                out_aligned,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::HOST_OR_UNIFORM,
                budget,
            )?)
        };

        let t_sh = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-readback-u8-enc"),
            });
        let mut transient = Vec::new();
        {
            let mut ectx = EncodeCtx {
                encoder: &mut encoder,
                ledger: &ledger,
                transient: &mut transient,
                budget,
            };
            self.encode_f32_to_u8(
                &mut ectx,
                (handle.width, handle.height, channels),
                &handle.buffer.buffer,
                &dst_buf.buffer,
            )?;
        }
        if let Some(ref rb) = rb_buf {
            encoder.copy_buffer_to_buffer(&dst_buf.buffer, 0, &rb.buffer, 0, out_aligned);
        }
        {
            let _gpu_guard = handle.lock_gpu_read();
            self.queue.submit(Some(encoder.finish()));
            self.poll_wait()?;
        }
        let t_shader_ns = elapsed_ns_nonzero(t_sh.elapsed());
        drop(transient);

        let t_rb = Instant::now();
        let data = match rb_buf {
            Some(rb) => {
                let v = self.map_read_vec(&ledger, &rb.buffer, out_aligned, out_len)?;
                drop(rb);
                v
            }
            None => self.map_read_vec(&ledger, &dst_buf.buffer, out_aligned, out_len)?,
        };
        let t_readback_ns = elapsed_ns_nonzero(t_rb.elapsed());
        drop(dst_buf);
        drop(handle_res);

        Ok((
            data,
            GpuStageTelemetry {
                t_upload_ns: 0,
                t_shader_ns,
                t_gpu_ns: None,
                t_readback_ns,
                used_timestamp_query: false,
                used_zero_copy: zero_copy,
                memory_architecture: self.memory_architecture(),
                transfer: ledger.snapshot(),
            },
        ))
    }

    /// Execute `graph` over a GPU-resident `input` handle with zero intermediate or
    /// trailing CPU<->GPU pixel readbacks (`readback_count == 0`), using
    /// [`GpuStagingMode::Auto`].
    pub fn execute_graph(
        &self,
        input: &GpuImageHandle,
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        self.execute_graph_with_mode(input, graph, GpuStagingMode::Auto, budget)
    }

    /// Execute `graph` over a GPU-resident `input` handle with explicit [`GpuStagingMode`]
    /// controlling whether the returned [`GpuImageHandle`] is directly host-mappable.
    pub fn execute_graph_with_mode(
        &self,
        input: &GpuImageHandle,
        graph: &GpuGraph,
        mode: GpuStagingMode,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        let ledger = GpuVramLedger::new();
        self.execute_graph_in_ledger(
            input,
            graph,
            mode,
            GraphLedgerCtx {
                ledger: &ledger,
                reserve_input: true,
                reserved_after_bytes: 0,
            },
            budget,
        )
    }

    fn execute_graph_in_ledger(
        &self,
        input: &GpuImageHandle,
        graph: &GpuGraph,
        mode: GpuStagingMode,
        lctx: GraphLedgerCtx<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        let eff_budget = self.effective_budget(budget);
        let budget = &eff_budget;
        self.check_handle_owner(input)?;
        let (plan, scratch_spec) = graph.plan_with_limits_ext(
            (input.width, input.height, input.format),
            self.plan_limits(false),
            budget,
        )?;
        self.check_plan_storage_limits(&plan, scratch_spec)?;

        let zero_copy = self.resolve_zero_copy(mode);
        let ledger = lctx.ledger;
        let input_res = if lctx.reserve_input {
            Some(LedgerReservation::acquire(
                ledger,
                input.buffer.size,
                budget,
            )?)
        } else {
            None
        };

        if graph.is_empty() {
            let out_buf = self.alloc_buffer(
                ledger,
                "libimg-graph-copy",
                plan.output_bytes,
                storage_handle_usage(zero_copy),
                BufAllocOpts::STORAGE,
                budget,
            )?;
            let t_sh = Instant::now();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("libimg-graph-copy-enc"),
                });
            encoder.copy_buffer_to_buffer(
                &input.buffer.buffer,
                0,
                &out_buf.buffer,
                0,
                plan.output_bytes,
            );
            {
                let _gpu_guard = input.lock_gpu_read();
                self.queue.submit(Some(encoder.finish()));
                self.poll_wait()?;
            }
            let t_shader_ns = elapsed_ns_nonzero(t_sh.elapsed());
            drop(input_res);
            let transfer = ledger.snapshot();
            return Ok((
                GpuImageHandle {
                    owner_backend_id: self.backend_id,
                    width: plan.output_width,
                    height: plan.output_height,
                    format: plan.output_format,
                    byte_len: plan.output_bytes,
                    mappable_primary: zero_copy,
                    map_lock: RwLock::new(()),
                    buffer: out_buf,
                    _device_lease: Arc::clone(&self.device_lease),
                },
                GpuStageTelemetry {
                    t_upload_ns: 0,
                    t_shader_ns,
                    t_gpu_ns: None,
                    t_readback_ns: 0,
                    used_timestamp_query: false,
                    used_zero_copy: zero_copy,
                    memory_architecture: self.memory_architecture(),
                    transfer,
                },
            ));
        }

        let single_step = !graph_needs_pong(
            &graph.ops,
            plan.kernel_steps,
            self.max_storage_buffer_bytes(),
        );
        let slot_bytes = if single_step {
            plan.output_bytes
        } else {
            plan.max_stage_bytes
        };
        let reuse_slot_as_output = slot_bytes == plan.output_bytes;
        let slot_usage = storage_handle_usage(zero_copy && reuse_slot_as_output);
        let compact_bytes = if reuse_slot_as_output {
            0u64
        } else {
            plan.output_bytes
        };
        // Compile any lazily initialized pipelines before starting upload/shader timers.
        self.warm_graph_pipelines(graph);

        let t_prep = Instant::now();
        let ping = self.alloc_buffer(
            ledger,
            "libimg-graph-ping",
            slot_bytes,
            slot_usage,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let pong = if single_step {
            None
        } else {
            Some(self.alloc_buffer(
                ledger,
                "libimg-graph-pong",
                slot_bytes,
                slot_usage,
                BufAllocOpts::STORAGE,
                budget,
            )?)
        };
        let mask_base = if plan.max_mask_base_bytes > 0 {
            Some(self.alloc_buffer(
                ledger,
                "libimg-graph-mask-base",
                plan.max_mask_base_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::STORAGE,
                budget,
            )?)
        } else {
            None
        };
        let scratch_bufs = self.alloc_graph_scratch(ledger, scratch_spec, budget)?;

        let prepared = self.prepare_graph_ops(ledger, input.width, input.height, graph, budget)?;
        let total_passes = prepared
            .iter()
            .try_fold(0usize, |acc, op| acc.checked_add(op.pass_count()))
            .ok_or_else(|| ImgError::overflow("gpu_graph_total_passes", None, None))?;
        let ts_reserved_after = compact_bytes.saturating_add(lctx.reserved_after_bytes);
        let ts_resources =
            self.try_alloc_timestamp_pair(ledger, total_passes, ts_reserved_after, budget);
        let t_upload_ns = elapsed_ns_nonzero(t_prep.elapsed());

        let t_sh = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-graph-enc"),
            });
        let mut ts_cursor = TimestampCursor {
            query_set: ts_resources.as_ref().map(|(qs, _, _)| qs),
            pass_idx: 0,
            total_passes,
        };

        let final_slot = self.encode_graph_ops(
            &mut encoder,
            ledger,
            GraphBuffers {
                input: &input.buffer.buffer,
                input_is_rgba: input.format == GpuImageFormat::RgbaF32,
                input_bytes: input.byte_len,
                ping: &ping.buffer,
                pong: pong.as_ref().map(|b| &b.buffer),
                mask_base: mask_base.as_ref().map(|b| &b.buffer),
                scratch: scratch_bufs.as_refs(),
                global_guided_grid: None,
            },
            &prepared,
            &mut ts_cursor,
        )?;

        if total_passes > 0
            && let Some((ref qs, ref resolve, ref rb)) = ts_resources
        {
            encoder.resolve_query_set(qs, 0..2, &resolve.buffer, 0);
            encoder.copy_buffer_to_buffer(&resolve.buffer, 0, &rb.buffer, 0, 16);
        }

        {
            let _gpu_guard = input.lock_gpu_read();
            self.queue.submit(Some(encoder.finish()));
            self.poll_wait()?;
        }
        let mut shader_elapsed = t_sh.elapsed();

        let t_gpu_ns = self.read_timestamp_pair_ns(ts_resources, total_passes);
        drop(prepared);
        drop(scratch_bufs);
        drop(mask_base);

        // Keep only the active output slot; if the graph shrank the image, compact into
        // an exact-sized handle after freeing the inactive ping-pong slot.
        let active_buf = match final_slot {
            GraphSlot::Ping => {
                drop(pong);
                ping
            }
            GraphSlot::Pong => {
                drop(ping);
                pong.ok_or_else(|| {
                    ImgError::malformed("internal GpuGraph missing pong buffer", None)
                })?
            }
            GraphSlot::Input => {
                return Err(ImgError::malformed(
                    "internal GpuGraph produced no output slot",
                    None,
                ));
            }
        };

        let out_buf = if reuse_slot_as_output {
            active_buf
        } else {
            let compact = self.alloc_buffer(
                ledger,
                "libimg-graph-out",
                plan.output_bytes,
                storage_handle_usage(zero_copy),
                BufAllocOpts::STORAGE,
                budget,
            )?;
            let t_compact = Instant::now();
            let mut copy_enc =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("libimg-graph-compact-enc"),
                    });
            copy_enc.copy_buffer_to_buffer(
                &active_buf.buffer,
                0,
                &compact.buffer,
                0,
                plan.output_bytes,
            );
            self.queue.submit(Some(copy_enc.finish()));
            self.poll_wait()?;
            shader_elapsed = shader_elapsed.saturating_add(t_compact.elapsed());
            drop(active_buf);
            compact
        };
        let t_shader_ns = elapsed_ns_nonzero(shader_elapsed);

        drop(input_res);
        let transfer = ledger.snapshot();
        let handle = GpuImageHandle {
            owner_backend_id: self.backend_id,
            width: plan.output_width,
            height: plan.output_height,
            format: plan.output_format,
            byte_len: plan.output_bytes,
            mappable_primary: zero_copy,
            map_lock: RwLock::new(()),
            buffer: out_buf,
            _device_lease: Arc::clone(&self.device_lease),
        };
        Ok((
            handle,
            GpuStageTelemetry {
                t_upload_ns,
                t_shader_ns,
                t_gpu_ns,
                t_readback_ns: 0,
                used_timestamp_query: t_gpu_ns.is_some(),
                used_zero_copy: zero_copy,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        ))
    }

    /// Upload an RGBA `f32` frame once, execute `graph` entirely on the GPU, and read back
    /// the final `RgbaF32` result once (`readback_count == 1`, `vram_live_bytes == 0`),
    /// enforcing `budget` (`max_live_bytes` and cumulative `max_total_bytes`) through a
    /// single cross-phase VRAM ledger.
    pub fn run_graph_rgba_f32(
        &self,
        width: u32,
        height: u32,
        src: &[[f32; 4]],
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        let px = self.validate_frame_dims(width, height, budget)?;
        if src.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "upload_rgba_f32 pixel count mismatch",
                None,
                px,
                src.len() as u64,
            ));
        }
        self.run_graph_raw(
            (width, height, GpuImageFormat::RgbaF32),
            bytemuck::cast_slice(src),
            graph,
            "run_graph_rgba_f32 requires an RgbaF32 graph output",
            budget,
        )
    }

    /// Upload a normalized single-plane Bayer `f32` mosaic once, execute `graph` (starting
    /// with [`GpuGraphOp::BayerDemosaic`]) entirely on the GPU, and read back the final
    /// `RgbaF32` result once (`readback_count == 1`, `vram_live_bytes == 0`), enforcing
    /// `budget` (`max_live_bytes` and cumulative `max_total_bytes`) through a single
    /// cross-phase VRAM ledger.
    pub fn run_graph_bayer_f32(
        &self,
        width: u32,
        height: u32,
        src_cfa: &[f32],
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        let px =
            self.validate_frame_dims_for_format(width, height, GpuImageFormat::BayerF32, budget)?;
        if src_cfa.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "upload_bayer_f32 sample count mismatch",
                None,
                px,
                src_cfa.len() as u64,
            ));
        }
        self.run_graph_raw(
            (width, height, GpuImageFormat::BayerF32),
            bytemuck::cast_slice(src_cfa),
            graph,
            "run_graph_bayer_f32 requires a graph that demosaics to RgbaF32",
            budget,
        )
    }

    /// Execute an `RGBA_F32` [`GpuGraph`] end-to-end through a persistent
    /// pre-allocated [`PinnedStagingRing`] in a single command-encoder
    /// submission and single `poll_wait` cycle (`MAP_WRITE` upload copy,
    /// fused GPU-resident execution, `MAP_READ` readback copy, and upload
    /// re-arm), accounting staging-ring occupancy and device buffers in one
    /// VRAM ledger.
    pub fn run_graph_rgba_f32_pinned(
        &self,
        staging: &mut PinnedStagingRing,
        dims: (u32, u32),
        src: &[[f32; 4]],
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        let eff_budget = self.effective_budget(budget);
        let px = self.validate_frame_dims(dims.0, dims.1, &eff_budget)?;
        if src.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "upload_rgba_f32 pixel count mismatch",
                None,
                px,
                src.len() as u64,
            ));
        }
        self.run_graph_raw_pinned(
            staging,
            (dims.0, dims.1, GpuImageFormat::RgbaF32),
            bytemuck::cast_slice(src),
            graph,
            "run_graph_rgba_f32_pinned requires an RgbaF32 graph output",
            &eff_budget,
        )
    }

    /// Execute a normalized single-plane CFA `f32` [`GpuGraph`] end-to-end through a
    /// persistent pre-allocated [`PinnedStagingRing`] (`MAP_WRITE` upload, single-submit
    /// GPU-resident execution, `MAP_READ` readback with upload re-armed in the same poll
    /// cycle), accounting staging-ring occupancy and device buffers in one VRAM ledger.
    pub fn run_graph_bayer_f32_pinned(
        &self,
        staging: &mut PinnedStagingRing,
        width: u32,
        height: u32,
        src_cfa: &[f32],
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        if staging.owner_backend_id != self.backend_id {
            return Err(ImgError::unsupported(
                "PinnedStagingRing was created on a different WgpuBackend device",
                None,
            ));
        }
        let eff_budget = self.effective_budget(budget);
        let px = self.validate_frame_dims_for_format(
            width,
            height,
            GpuImageFormat::BayerF32,
            &eff_budget,
        )?;
        if src_cfa.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "upload_bayer_f32 sample count mismatch",
                None,
                px,
                src_cfa.len() as u64,
            ));
        }
        self.run_graph_raw_pinned(
            staging,
            (width, height, GpuImageFormat::BayerF32),
            bytemuck::cast_slice(src_cfa),
            graph,
            "run_graph_bayer_f32_pinned requires a graph that demosaics to RgbaF32",
            &eff_budget,
        )
    }

    fn run_graph_raw_pinned(
        &self,
        staging: &mut PinnedStagingRing,
        spec: (u32, u32, GpuImageFormat),
        bytes: &[u8],
        graph: &GpuGraph,
        format_err: &'static str,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        if staging.owner_backend_id != self.backend_id {
            return Err(ImgError::unsupported(
                "PinnedStagingRing was created on a different WgpuBackend device",
                None,
            ));
        }
        let (width, height, format) = spec;
        let (plan, scratch_spec) =
            graph.plan_with_limits_ext(spec, self.plan_limits(false), budget)?;
        if plan.output_format != GpuImageFormat::RgbaF32 {
            return Err(ImgError::malformed(format_err, None));
        }
        self.check_plan_storage_limits(&plan, scratch_spec)?;

        let up_aligned = align_up_copy((bytes.len() as u64).max(COPY_ALIGN))?;
        let dn_aligned = align_up_copy(plan.output_bytes.max(COPY_ALIGN))?;
        staging.ensure_capacity(self, up_aligned, dn_aligned, budget)?;
        staging.ensure_upload_mapped(self)?;

        let ring_bytes = staging
            .upload_capacity
            .checked_add(staging.readback_capacity)
            .ok_or_else(|| {
                ImgError::overflow(
                    "gpu_pinned_ring_bytes",
                    Some(staging.upload_capacity),
                    Some(staging.readback_capacity),
                )
            })?;
        let run_peak = plan
            .estimated_peak_bytes
            .checked_add(ring_bytes)
            .ok_or_else(|| ImgError::overflow("gpu_run_graph_pinned_peak", None, None))?;
        budget.check_alloc_bytes(run_peak)?;
        let run_total = plan
            .estimated_total_bytes
            .checked_add(ring_bytes)
            .ok_or_else(|| ImgError::overflow("gpu_run_graph_pinned_total", None, None))?;
        if run_total > budget.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                budget.max_total_bytes,
                run_total,
            ));
        }

        let (out_w, out_h) = (plan.output_width, plan.output_height);
        let out_px = self.validate_frame_dims(out_w, out_h, budget)?;
        let out_px_usize = usize::try_from(out_px)
            .map_err(|_| ImgError::overflow("gpu_readback_pixels_usize", Some(out_px), None))?;
        let out_byte_len = usize::try_from(plan.output_bytes).map_err(|_| {
            ImgError::overflow("gpu_readback_bytes_usize", Some(plan.output_bytes), None)
        })?;

        self.warm_graph_pipelines(graph);
        let ledger = GpuVramLedger::new();
        let ring_res = LedgerReservation::acquire(&ledger, ring_bytes, budget)?;

        let t_up = Instant::now();
        let in_buf = self.alloc_buffer(
            &ledger,
            "libimg-pinned-graph-in",
            up_aligned,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        {
            let mut view = staging
                .upload
                .buffer
                .slice(..up_aligned)
                .get_mapped_range_mut()
                .map_err(|err| {
                    ImgError::unsupported(format!("wgpu get_mapped_range_mut failed: {err}"), None)
                })?;
            view.slice(..bytes.len()).copy_from_slice(bytes);
            if (bytes.len() as u64) < up_aligned {
                view.slice(bytes.len()..).fill(0);
            }
        }
        staging.upload.buffer.unmap();
        staging.upload_mapped = false;
        ledger.record_h2d(up_aligned);

        let single_step = !graph_needs_pong(
            &graph.ops,
            plan.kernel_steps,
            self.max_storage_buffer_bytes(),
        );
        let slot_bytes = if single_step {
            plan.output_bytes
        } else {
            plan.max_stage_bytes
        };
        let slot_usage = storage_handle_usage(false);
        let ping = self.alloc_buffer(
            &ledger,
            "libimg-graph-ping",
            slot_bytes,
            slot_usage,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let pong = if single_step {
            None
        } else {
            Some(self.alloc_buffer(
                &ledger,
                "libimg-graph-pong",
                slot_bytes,
                slot_usage,
                BufAllocOpts::STORAGE,
                budget,
            )?)
        };
        let mask_base = if plan.max_mask_base_bytes > 0 {
            Some(self.alloc_buffer(
                &ledger,
                "libimg-graph-mask-base",
                plan.max_mask_base_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::STORAGE,
                budget,
            )?)
        } else {
            None
        };
        let scratch_bufs = self.alloc_graph_scratch(&ledger, scratch_spec, budget)?;
        let prepared = self.prepare_graph_ops(&ledger, width, height, graph, budget)?;
        let total_passes = prepared
            .iter()
            .try_fold(0usize, |acc, op| acc.checked_add(op.pass_count()))
            .ok_or_else(|| ImgError::overflow("gpu_graph_total_passes", None, None))?;
        let ts_resources = self.try_alloc_timestamp_pair(&ledger, total_passes, 0, budget);
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());

        let t_sh = Instant::now();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-pinned-graph-enc"),
            });
        enc.copy_buffer_to_buffer(&staging.upload.buffer, 0, &in_buf.buffer, 0, up_aligned);
        let mut ts_cursor = TimestampCursor {
            query_set: ts_resources.as_ref().map(|(qs, _, _)| qs),
            pass_idx: 0,
            total_passes,
        };
        let final_slot = self.encode_graph_ops(
            &mut enc,
            &ledger,
            GraphBuffers {
                input: &in_buf.buffer,
                input_is_rgba: format == GpuImageFormat::RgbaF32,
                input_bytes: bytes.len() as u64,
                ping: &ping.buffer,
                pong: pong.as_ref().map(|b| &b.buffer),
                mask_base: mask_base.as_ref().map(|b| &b.buffer),
                scratch: scratch_bufs.as_refs(),
                global_guided_grid: None,
            },
            &prepared,
            &mut ts_cursor,
        )?;
        if total_passes > 0
            && let Some((ref qs, ref resolve, ref rb)) = ts_resources
        {
            enc.resolve_query_set(qs, 0..2, &resolve.buffer, 0);
            enc.copy_buffer_to_buffer(&resolve.buffer, 0, &rb.buffer, 0, 16);
        }
        let active = resolve_slot(
            final_slot,
            &in_buf.buffer,
            &ping.buffer,
            pong.as_ref().map(|b| &b.buffer),
        )?;
        enc.copy_buffer_to_buffer(active, 0, &staging.readback.buffer, 0, plan.output_bytes);
        self.queue.submit(Some(enc.finish()));

        let (r_tx, r_rx) = mpsc::channel();
        staging
            .readback
            .buffer
            .slice(..dn_aligned)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = r_tx.send(res);
            });
        let (w_tx, w_rx) = mpsc::channel();
        staging
            .upload
            .buffer
            .slice(..)
            .map_async(wgpu::MapMode::Write, move |res| {
                let _ = w_tx.send(res);
            });
        let ts_rx = arm_timestamp_map(ts_resources.as_ref(), total_passes);
        if let Err(poll_err) = self.poll_wait() {
            staging.readback.buffer.unmap();
            staging.upload.buffer.unmap();
            staging.upload_mapped = false;
            if let Some((_, _, ref ts_rb)) = ts_resources {
                ts_rb.buffer.unmap();
            }
            return Err(poll_err);
        }
        let t_shader_ns = elapsed_ns_nonzero(t_sh.elapsed());

        let t_rb = Instant::now();
        let t_gpu_ns = self.finish_timestamp_map(ts_resources, ts_rx);
        let w_res = recv_map_result(&w_rx, "pinned upload re-arm");
        staging.upload_mapped = w_res.is_ok();
        if let Err(r_err) = recv_map_result(&r_rx, "pinned readback map") {
            staging.readback.buffer.unmap();
            return Err(r_err);
        }
        let range_res = staging
            .readback
            .buffer
            .slice(..dn_aligned)
            .get_mapped_range()
            .map_err(|err| {
                ImgError::unsupported(format!("wgpu get_mapped_range failed: {err}"), None)
            });
        let pixels = match range_res {
            Ok(mapped) => {
                let res = bytes_to_rgba_f32_vec(&mapped[..out_byte_len], out_px_usize);
                drop(mapped);
                staging.readback.buffer.unmap();
                res?
            }
            Err(err) => {
                staging.readback.buffer.unmap();
                return Err(err);
            }
        };
        ledger.record_d2h(plan.output_bytes);
        w_res?;
        let t_readback_ns = elapsed_ns_nonzero(t_rb.elapsed());
        drop(prepared);
        drop(scratch_bufs);
        drop(mask_base);
        drop(pong);
        drop(ping);
        drop(in_buf);
        drop(ring_res);
        let transfer = ledger.snapshot();
        Ok(GpuGraphOutput {
            width: out_w,
            height: out_h,
            pixels,
            telemetry: GpuStageTelemetry {
                t_upload_ns,
                t_shader_ns,
                t_gpu_ns,
                t_readback_ns,
                used_timestamp_query: t_gpu_ns.is_some(),
                used_zero_copy: false,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        })
    }

    fn run_graph_raw(
        &self,
        spec: (u32, u32, GpuImageFormat),
        bytes: &[u8],
        graph: &GpuGraph,
        format_err: &'static str,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        let eff_budget = self.effective_budget(budget);
        let budget = &eff_budget;
        let (plan, scratch_spec) =
            graph.plan_with_limits_ext(spec, self.plan_limits(false), budget)?;
        if plan.output_format != GpuImageFormat::RgbaF32 {
            return Err(ImgError::malformed(format_err, None));
        }
        self.check_plan_storage_limits(&plan, scratch_spec)?;
        let zero_copy = self.resolve_zero_copy(GpuStagingMode::Auto);
        let readback_staging_bytes = if zero_copy { 0u64 } else { plan.output_bytes };
        let readback_peak = plan
            .output_bytes
            .checked_add(readback_staging_bytes)
            .ok_or_else(|| ImgError::overflow("gpu_run_graph_readback_peak", None, None))?;
        budget.check_alloc_bytes(readback_peak)?;
        let run_total = plan
            .estimated_total_bytes
            .checked_add(readback_staging_bytes)
            .ok_or_else(|| ImgError::overflow("gpu_run_graph_total_bytes", None, None))?;
        if run_total > budget.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                budget.max_total_bytes,
                run_total,
            ));
        }

        // Single-submit fast path: when staged readback fits concurrently under
        // `max_live_bytes`, coalesce upload writes, compute passes, and the
        // readback copy into 1 `queue.submit` + 1 poll (omitting the optional
        // 32 B timestamp pair so `vram_peak_bytes <= estimated_peak_bytes +
        // output_bytes`; `execute_graph` and `run_graph_*_pinned` retain
        // `TIMESTAMP_QUERY`). Tight budgets keep the two-phase path below.
        if !zero_copy
            && !graph.is_empty()
            && plan
                .estimated_peak_bytes
                .checked_add(readback_staging_bytes)
                .is_some_and(|p| p <= budget.max_live_bytes)
        {
            return self.run_graph_raw_single_submit(
                spec,
                bytes,
                graph,
                (plan, scratch_spec),
                budget,
            );
        }

        let ledger = GpuVramLedger::new();
        let (in_handle, up_tel) =
            self.upload_raw_handle_in_ledger(spec, bytes, GpuStagingMode::Auto, &ledger, budget)?;
        let (out_handle, exec_tel) = self.execute_graph_in_ledger(
            &in_handle,
            graph,
            GpuStagingMode::Auto,
            GraphLedgerCtx {
                ledger: &ledger,
                reserve_input: false,
                reserved_after_bytes: readback_staging_bytes,
            },
            budget,
        )?;
        in_handle.destroy();
        let (out_w, out_h) = out_handle.dims();
        let (pixels, rb_tel) =
            self.readback_rgba_f32_in_ledger(&out_handle, &ledger, false, budget)?;
        out_handle.destroy();
        let transfer = ledger.snapshot();
        Ok(GpuGraphOutput {
            width: out_w,
            height: out_h,
            pixels,
            telemetry: GpuStageTelemetry {
                t_upload_ns: up_tel.t_upload_ns.saturating_add(exec_tel.t_upload_ns),
                t_shader_ns: exec_tel.t_shader_ns,
                t_gpu_ns: exec_tel.t_gpu_ns,
                t_readback_ns: rb_tel.t_readback_ns,
                used_timestamp_query: exec_tel.used_timestamp_query,
                used_zero_copy: up_tel.used_zero_copy && rb_tel.used_zero_copy,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        })
    }

    fn execute_chain_packed_u8_zero_copy(
        &self,
        input: PackedU8Input<'_>,
        stages: &[GpuStage],
        budget: &ResourceBudget,
    ) -> ImgResult<GpuExecOutput<Vec<u8>>> {
        let px = self.validate_frame_dims(input.width, input.height, budget)?;
        let byte_len = checked_packed_u8_len(px, input.channels)?;
        let u8_aligned = align_up_copy((byte_len as u64).max(COPY_ALIGN))?;
        let f32_bytes = checked_rgba_f32_bytes(px)?;
        let ledger = GpuVramLedger::new();

        let src_buf = self.upload_storage_maybe_zero_copy(
            &ledger,
            "libimg-zc-src-u8",
            input.bytes,
            true,
            budget,
        )?;
        let ping = self.alloc_buffer(
            &ledger,
            "libimg-zc-ping-f32",
            f32_bytes,
            storage_handle_usage(false),
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let pong = if stages.is_empty() {
            None
        } else {
            Some(self.alloc_buffer(
                &ledger,
                "libimg-zc-pong-f32",
                f32_bytes,
                storage_handle_usage(false),
                BufAllocOpts::STORAGE,
                budget,
            )?)
        };
        let dst_buf = self.alloc_buffer(
            &ledger,
            "libimg-zc-dst-u8",
            u8_aligned,
            storage_handle_usage(true),
            BufAllocOpts::STORAGE,
            budget,
        )?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-zc-chain-enc"),
            });
        let mut transient = Vec::new();
        {
            let mut ectx = EncodeCtx {
                encoder: &mut encoder,
                ledger: &ledger,
                transient: &mut transient,
                budget,
            };
            self.encode_u8_to_f32(
                &mut ectx,
                (input.width, input.height, input.channels),
                &src_buf.buffer,
                &ping.buffer,
            )?;
            let final_buf = if let Some(ref pong_buf) = pong {
                let cur = self.encode_stage_chain(
                    &mut ectx,
                    (input.width, input.height, f32_bytes),
                    [&ping.buffer, &pong_buf.buffer],
                    stages,
                )?;
                if cur == 0 {
                    &ping.buffer
                } else {
                    &pong_buf.buffer
                }
            } else {
                &ping.buffer
            };
            self.encode_f32_to_u8(
                &mut ectx,
                (input.width, input.height, input.channels),
                final_buf,
                &dst_buf.buffer,
            )?;
        }
        self.queue.submit(Some(encoder.finish()));
        let data = self.map_read_vec(&ledger, &dst_buf.buffer, u8_aligned, byte_len)?;
        drop(transient);
        drop(dst_buf);
        drop(pong);
        drop(ping);
        drop(src_buf);
        Ok(GpuExecOutput {
            data,
            stats: ledger.snapshot(),
        })
    }

    fn upload_raw_handle(
        &self,
        spec: (u32, u32, GpuImageFormat),
        bytes: &[u8],
        mode: GpuStagingMode,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        let ledger = GpuVramLedger::new();
        self.upload_raw_handle_in_ledger(spec, bytes, mode, &ledger, budget)
    }

    fn upload_raw_handle_in_ledger(
        &self,
        spec: (u32, u32, GpuImageFormat),
        bytes: &[u8],
        mode: GpuStagingMode,
        ledger: &Arc<GpuVramLedger>,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        let (width, height, format) = spec;
        let zero_copy = self.resolve_zero_copy(mode);
        let t_up = Instant::now();
        let buffer = self.upload_storage_maybe_zero_copy(
            ledger,
            "libimg-image-handle",
            bytes,
            zero_copy,
            budget,
        )?;
        if !zero_copy {
            self.queue.submit([]);
            self.poll_wait()?;
        }
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());
        let transfer = ledger.snapshot();
        let handle = GpuImageHandle {
            owner_backend_id: self.backend_id,
            width,
            height,
            format,
            byte_len: bytes.len() as u64,
            mappable_primary: zero_copy,
            map_lock: RwLock::new(()),
            buffer,
            _device_lease: Arc::clone(&self.device_lease),
        };
        Ok((
            handle,
            GpuStageTelemetry {
                t_upload_ns,
                t_shader_ns: 0,
                t_gpu_ns: None,
                t_readback_ns: 0,
                used_timestamp_query: false,
                used_zero_copy: zero_copy,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        ))
    }

    pub(crate) fn upload_storage_maybe_zero_copy(
        &self,
        ledger: &Arc<GpuVramLedger>,
        label: &str,
        bytes: &[u8],
        zero_copy: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<TrackedGpuBuffer> {
        if !zero_copy {
            return self.upload_storage_bytes(
                ledger,
                label,
                bytes,
                wgpu::BufferUsages::COPY_SRC,
                budget,
            );
        }
        let aligned = align_up_copy((bytes.len() as u64).max(COPY_ALIGN))?;
        let aligned_usize = usize::try_from(aligned)
            .map_err(|_| ImgError::overflow("gpu_zc_upload_usize", Some(aligned), None))?;
        // Include `MAP_WRITE` strictly on upload buffers so `wgpu-core` maps the primary
        // buffer directly during `mapped_at_creation` instead of allocating a hidden staging
        // buffer and deferring a copy. Output/readback buffers stay `MAP_READ`-only via
        // `storage_handle_usage(true)` to avoid write-combined CPU readback caches on Metal
        // and `CpuToGpu` placement on Vulkan.
        let buf = self.alloc_buffer(
            ledger,
            label,
            aligned,
            storage_upload_usage(),
            BufAllocOpts::MAPPED_STORAGE,
            budget,
        )?;
        let view_res = buf
            .buffer
            .slice(..aligned)
            .get_mapped_range_mut()
            .map_err(|err| {
                ImgError::unsupported(format!("wgpu get_mapped_range_mut failed: {err}"), None)
            });
        match view_res {
            Ok(mut view) => {
                view.slice(..bytes.len()).copy_from_slice(bytes);
                if bytes.len() < aligned_usize {
                    let zeros = [0u8; 4];
                    let pad = aligned_usize - bytes.len();
                    view.slice(bytes.len()..aligned_usize)
                        .copy_from_slice(&zeros[..pad]);
                }
                drop(view);
                buf.buffer.unmap();
            }
            Err(err) => {
                buf.buffer.unmap();
                return Err(err);
            }
        }
        ledger.record_h2d(aligned);
        Ok(buf)
    }

    fn check_handle_owner(&self, handle: &GpuImageHandle) -> ImgResult<()> {
        if handle.owner_backend_id != self.backend_id {
            return Err(ImgError::malformed(
                "GpuImageHandle belongs to a different WgpuBackend instance",
                None,
            ));
        }
        Ok(())
    }

    fn upload_chunk_uniforms<const N: usize>(
        &self,
        ledger: &Arc<GpuVramLedger>,
        label: &str,
        chunks: &[(u32, u32, u32, u32)],
        budget: &ResourceBudget,
        encode: impl Fn(u32, u32) -> [u8; N],
    ) -> ImgResult<Vec<(TrackedGpuBuffer, u32, u32)>> {
        let mut out = Vec::with_capacity(chunks.len());
        for &(ox, oy, wg_x, wg_y) in chunks {
            let raw = encode(ox, oy);
            let ubuf = self.upload_uniform_bytes(ledger, label, &raw, budget)?;
            out.push((ubuf, wg_x, wg_y));
        }
        Ok(out)
    }

    fn dispatch_unary_chunks<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        pipe: (&CompiledPipeline, &str),
        io: (&wgpu::Buffer, &wgpu::Buffer),
        chunk_uniforms: &[(TrackedGpuBuffer, u32, u32)],
        ts_cursor: &mut TimestampCursor<'q>,
    ) {
        let (compiled, label) = pipe;
        let (src, dst) = io;
        for (ubuf, wg_x, wg_y) in chunk_uniforms {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &compiled.layout,
                entries: &[
                    bg_entry(0, &ubuf.buffer),
                    bg_entry(1, src),
                    bg_entry(2, dst),
                ],
            });
            let ts = ts_cursor.next_writes();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&compiled.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(*wg_x, *wg_y, 1);
            drop(pass);
            ledger.record_dispatch();
        }
    }

    fn dispatch_convolve_chunks<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        pipe: (&CompiledPipeline, &str),
        bufs: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        chunk_uniforms: &[(TrackedGpuBuffer, u32, u32)],
        ts_cursor: &mut TimestampCursor<'q>,
    ) {
        let (compiled, label) = pipe;
        let (src, dst, weights) = bufs;
        for (ubuf, wg_x, wg_y) in chunk_uniforms {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &compiled.layout,
                entries: &[
                    bg_entry(0, &ubuf.buffer),
                    bg_entry(1, src),
                    bg_entry(2, dst),
                    bg_entry(3, weights),
                ],
            });
            let ts = ts_cursor.next_writes();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&compiled.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(*wg_x, *wg_y, 1);
            drop(pass);
            ledger.record_dispatch();
        }
    }

    fn dispatch_resample_chunks<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        pipe: (&CompiledPipeline, &str),
        bufs: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        chunk_uniforms: &[(TrackedGpuBuffer, u32, u32)],
        ts_cursor: &mut TimestampCursor<'q>,
    ) {
        let (compiled, label) = pipe;
        let (src, dst, idx_buf, wt_buf) = bufs;
        for (ubuf, wg_x, wg_y) in chunk_uniforms {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &compiled.layout,
                entries: &[
                    bg_entry(0, &ubuf.buffer),
                    bg_entry(1, src),
                    bg_entry(2, dst),
                    bg_entry(3, idx_buf),
                    bg_entry(4, wt_buf),
                ],
            });
            let ts = ts_cursor.next_writes();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&compiled.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(*wg_x, *wg_y, 1);
            drop(pass);
            ledger.record_dispatch();
        }
    }

    fn prepare_ltm_uniforms(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        chunks: (&[DispatchChunk2D], &[DispatchChunk2D]),
        spec: LtmSpec,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedLtm> {
        let (w, h) = dims;
        let (chunks_2d, pw_chunks) = chunks;
        let gain_bits = spec.exp_gain.to_bits();
        let eps_bits = spec.edge_eps.to_bits();
        let prep_chunks = self.upload_chunk_uniforms(
            ledger,
            "libimg-ltm-prep-u",
            chunks_2d,
            budget,
            |ox, oy| encode_dims_offset_uniform([w, h, gain_bits, 0], ox, oy),
        )?;
        let box_h_chunks = self.upload_chunk_uniforms(
            ledger,
            "libimg-ltm-box-h-u",
            chunks_2d,
            budget,
            |ox, oy| encode_dims_offset_uniform([w, h, spec.radius, 0], ox, oy),
        )?;
        let box_v_coeff_chunks = self.upload_chunk_uniforms(
            ledger,
            "libimg-ltm-box-vc-u",
            chunks_2d,
            budget,
            |ox, oy| encode_ltm_box_v_uniform([w, h, spec.radius, 1], ox, oy, eps_bits),
        )?;
        let box_v_mean_chunks = self.upload_chunk_uniforms(
            ledger,
            "libimg-ltm-box-vm-u",
            chunks_2d,
            budget,
            |ox, oy| encode_ltm_box_v_uniform([w, h, spec.radius, 0], ox, oy, 0),
        )?;
        let apply_chunks = self.upload_chunk_uniforms(
            ledger,
            "libimg-ltm-apply-u",
            chunks_2d,
            budget,
            |ox, oy| encode_ltm_apply_uniform(&spec, w, h, ox, oy),
        )?;
        let tm_chunks =
            self.upload_chunk_uniforms(ledger, "libimg-ltm-tm-u", pw_chunks, budget, |ox, oy| {
                spec.post_curve.encode_uniform(w, h, ox, oy)
            })?;
        Ok(PreparedLtm {
            prep_chunks,
            box_h_chunks,
            box_v_coeff_chunks,
            box_v_mean_chunks,
            apply_chunks,
            tm_chunks,
        })
    }

    fn prepare_ltm_stage(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        chunks: (&[DispatchChunk2D], &[DispatchChunk2D]),
        spec: LtmSpec,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedStage> {
        let (w, h) = dims;
        if spec.is_noop {
            let _ = self.tonemap_pipeline();
            let chunk_uniforms = self.upload_chunk_uniforms(
                ledger,
                "libimg-ltm-noop-u",
                chunks.1,
                budget,
                |ox, oy| spec.post_curve.encode_uniform(w, h, ox, oy),
            )?;
            return Ok(PreparedStage::ToneMap { chunk_uniforms });
        }
        self.warm_ltm_pipelines();
        let plane_bytes = checked_ltm_plane_bytes(w, h)?;
        self.check_storage_limit(plane_bytes)?;
        let scratch_a = self.alloc_buffer(
            ledger,
            "libimg-stage-ltm-a",
            plane_bytes,
            wgpu::BufferUsages::STORAGE,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let scratch_b = self.alloc_buffer(
            ledger,
            "libimg-stage-ltm-b",
            plane_bytes,
            wgpu::BufferUsages::STORAGE,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let ltm = self.prepare_ltm_uniforms(ledger, dims, chunks, spec, budget)?;
        Ok(PreparedStage::LocalToneMap {
            ltm: Box::new(ltm),
            scratch_a,
            scratch_b,
        })
    }

    fn prepare_ltm_graph_op(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        spec: LtmSpec,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedGraphOp> {
        let (w, h) = dims;
        let pw_chunks = self.dispatch_2d_chunks_for_wg(w, h, self.pointwise_wg);
        if spec.is_noop {
            let chunk_uniforms = self.upload_chunk_uniforms(
                ledger,
                "libimg-graph-ltm-noop-u",
                &pw_chunks,
                budget,
                |ox, oy| spec.post_curve.encode_uniform(w, h, ox, oy),
            )?;
            return Ok(PreparedGraphOp::Unary {
                kind: UnaryKind::ToneMap,
                chunk_uniforms,
                resets_mask_base: false,
                out_bytes: checked_rgba_f32_bytes(u64::from(w) * u64::from(h))?,
            });
        }
        let chunks_2d = self.dispatch_2d_chunks(w, h);
        let ltm =
            self.prepare_ltm_uniforms(ledger, dims, (&chunks_2d, &pw_chunks), spec, budget)?;
        Ok(PreparedGraphOp::LocalToneMap(Box::new(ltm)))
    }

    fn dispatch_ltm<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        rgba: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        scratch: (&wgpu::Buffer, &wgpu::Buffer),
        ltm: &PreparedLtm,
        ts_cursor: &mut TimestampCursor<'q>,
    ) {
        let (src, mid, dst) = rgba;
        let (sa, sb) = scratch;
        self.dispatch_unary_chunks(
            encoder,
            ledger,
            (self.ltm_prep_pipeline(), "libimg-ltm-prep"),
            (src, sa),
            &ltm.prep_chunks,
            ts_cursor,
        );
        self.dispatch_unary_chunks(
            encoder,
            ledger,
            (self.ltm_box_h_pipeline(), "libimg-ltm-box-h1"),
            (sa, sb),
            &ltm.box_h_chunks,
            ts_cursor,
        );
        self.dispatch_unary_chunks(
            encoder,
            ledger,
            (self.ltm_box_v_pipeline(), "libimg-ltm-box-v-coeff"),
            (sb, sa),
            &ltm.box_v_coeff_chunks,
            ts_cursor,
        );
        self.dispatch_unary_chunks(
            encoder,
            ledger,
            (self.ltm_box_h_pipeline(), "libimg-ltm-box-h2"),
            (sa, sb),
            &ltm.box_h_chunks,
            ts_cursor,
        );
        self.dispatch_unary_chunks(
            encoder,
            ledger,
            (self.ltm_box_v_pipeline(), "libimg-ltm-box-v-mean"),
            (sb, sa),
            &ltm.box_v_mean_chunks,
            ts_cursor,
        );
        self.dispatch_convolve_chunks(
            encoder,
            ledger,
            (self.ltm_apply_pipeline(), "libimg-ltm-apply"),
            (src, mid, sa),
            &ltm.apply_chunks,
            ts_cursor,
        );
        self.dispatch_unary_chunks(
            encoder,
            ledger,
            (self.tonemap_pipeline(), "libimg-ltm-tonemap"),
            (mid, dst),
            &ltm.tm_chunks,
            ts_cursor,
        );
    }

    fn prepare_graph_ops(
        &self,
        ledger: &Arc<GpuVramLedger>,
        cur_w: u32,
        cur_h: u32,
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<PreparedGraphOp>> {
        self.prepare_graph_ops_slice(
            ledger,
            (cur_w, cur_h),
            &graph.ops,
            TileExecCtx::full_frame(cur_w, cur_h),
            budget,
        )
    }

    fn prepare_graph_ops_slice(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        ops: &[GpuGraphOp],
        tctx: TileExecCtx,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<PreparedGraphOp>> {
        self.prepare_graph_ops_slice_cached(ledger, dims, ops, tctx, budget, None)
    }

    fn prepare_graph_ops_slice_cached(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        ops: &[GpuGraphOp],
        tctx: TileExecCtx,
        budget: &ResourceBudget,
        mut cache: Option<&mut CachedOpBuffers>,
    ) -> ImgResult<Vec<PreparedGraphOp>> {
        let (mut cur_w, mut cur_h) = dims;
        let segments = partition_graph_segments(ops, self.max_storage_buffer_bytes());
        let mut out = Vec::with_capacity(segments.len());
        for (seg_idx, seg) in segments.iter().enumerate() {
            let is_last = seg_idx + 1 == segments.len();
            let roi = if is_last { tctx.final_roi } else { None };
            let (op_idx, op) = match *seg {
                GraphSegment::Single(idx) => (idx, &ops[idx]),
                GraphSegment::FusedPointwise { start, end, .. } => {
                    let cached = cache.as_deref().and_then(|c| c.find_mega(start));
                    let was_cached = cached.is_some();
                    let (mega, chunk_uniforms) = self.prepare_fused_pointwise(
                        ledger,
                        (cur_w, cur_h, roi.unwrap_or([0, 0, cur_w, cur_h])),
                        &ops[start..end],
                        cached,
                        budget,
                    )?;
                    if !was_cached && let Some(c) = cache.as_deref_mut() {
                        c.mega.push((start, mega.clone()));
                    }
                    out.push(PreparedGraphOp::FusedPointwise {
                        mega_data: mega.buf,
                        chunk_uniforms,
                    });
                    continue;
                }
                GraphSegment::FusedSharpen {
                    sharpen_idx, end, ..
                } => {
                    let cached = cache.as_deref().and_then(|c| c.find_mega(sharpen_idx));
                    let was_cached = cached.is_some();
                    let (mega, h_chunks, v_chunks) = self.prepare_fused_sharpen(
                        ledger,
                        (cur_w, cur_h, roi.unwrap_or([0, 0, cur_w, cur_h])),
                        &ops[sharpen_idx..end],
                        cached,
                        budget,
                    )?;
                    if !was_cached && let Some(c) = cache.as_deref_mut() {
                        c.mega.push((sharpen_idx, mega.clone()));
                    }
                    out.push(PreparedGraphOp::FusedSharpen {
                        mega_data: mega.buf,
                        h_chunks,
                        v_chunks,
                    });
                    continue;
                }
            };
            match op {
                GpuGraphOp::OpChain(params) => {
                    let chunks = self.dispatch_2d_chunks_for_wg(cur_w, cur_h, self.pointwise_wg);
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-opchain-u",
                        &chunks,
                        budget,
                        |ox, oy| params.encode_uniform(cur_w, cur_h, ox, oy),
                    )?;
                    out.push(PreparedGraphOp::Unary {
                        kind: UnaryKind::OpChain,
                        chunk_uniforms,
                        resets_mask_base: false,
                        out_bytes: checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?,
                    });
                }
                GpuGraphOp::ToneMap(prep) => {
                    let chunks = self.dispatch_2d_chunks_for_wg(cur_w, cur_h, self.pointwise_wg);
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-tonemap-u",
                        &chunks,
                        budget,
                        |ox, oy| encode_tonemap_uniform(prep, cur_w, cur_h, ox, oy),
                    )?;
                    out.push(PreparedGraphOp::Unary {
                        kind: UnaryKind::ToneMap,
                        chunk_uniforms,
                        resets_mask_base: false,
                        out_bytes: checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?,
                    });
                }
                GpuGraphOp::ToneMapRolloff(prep) => {
                    let chunks = self.dispatch_2d_chunks_for_wg(cur_w, cur_h, self.pointwise_wg);
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-tonemap-rolloff-u",
                        &chunks,
                        budget,
                        |ox, oy| encode_tonemap_rolloff_uniform(prep, cur_w, cur_h, ox, oy),
                    )?;
                    out.push(PreparedGraphOp::Unary {
                        kind: UnaryKind::ToneMap,
                        chunk_uniforms,
                        resets_mask_base: false,
                        out_bytes: checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?,
                    });
                }
                GpuGraphOp::LocalToneMap(params) => {
                    let spec = LtmSpec::from_global(*params)?;
                    out.push(self.prepare_ltm_graph_op(ledger, (cur_w, cur_h), spec, budget)?);
                }
                GpuGraphOp::LocalToneMapRolloff(params) => {
                    let spec = LtmSpec::from_rolloff(*params)?;
                    out.push(self.prepare_ltm_graph_op(ledger, (cur_w, cur_h), spec, budget)?);
                }
                GpuGraphOp::HighlightRecover(params) => {
                    if params.mode == GpuHighlightRecoveryMode::Guided {
                        let guided = self.prepare_guided_uniforms(
                            ledger,
                            (cur_w, cur_h),
                            params,
                            tctx,
                            budget,
                        )?;
                        out.push(PreparedGraphOp::GuidedHighlight(Box::new(guided)));
                    } else {
                        let chunks = self.dispatch_2d_chunks(cur_w, cur_h);
                        let chunk_uniforms = self.upload_chunk_uniforms(
                            ledger,
                            "libimg-graph-highlight-u",
                            &chunks,
                            budget,
                            |ox, oy| encode_highlight_uniform(params, cur_w, cur_h, ox, oy),
                        )?;
                        out.push(PreparedGraphOp::Unary {
                            kind: UnaryKind::HighlightRecover,
                            chunk_uniforms,
                            resets_mask_base: false,
                            out_bytes: checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?,
                        });
                    }
                }
                GpuGraphOp::Defringe(params) => {
                    let def =
                        self.prepare_defringe(ledger, (cur_w, cur_h), params, tctx, budget)?;
                    out.push(PreparedGraphOp::Defringe(Box::new(def)));
                }
                GpuGraphOp::RawDenoise(params) => {
                    let chunks = self.dispatch_2d_chunks(cur_w, cur_h);
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-raw-denoise-u",
                        &chunks,
                        budget,
                        |ox, oy| encode_raw_denoise_uniform(params, cur_w, cur_h, ox, oy),
                    )?;
                    out.push(PreparedGraphOp::Unary {
                        kind: UnaryKind::RawDenoise,
                        chunk_uniforms,
                        resets_mask_base: false,
                        out_bytes: checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?,
                    });
                }
                GpuGraphOp::HotPixel(params) => {
                    let (pat_code, xtrans_bits) = encode_shifted_cfa_pattern(
                        params.pattern,
                        params.xtrans,
                        tctx.origin_x,
                        tctx.origin_y,
                    )?;
                    let chunks = self.dispatch_2d_chunks(cur_w, cur_h);
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-hot-pixel-u",
                        &chunks,
                        budget,
                        |ox, oy| {
                            encode_hot_pixel_uniform(
                                params,
                                (pat_code, xtrans_bits),
                                (cur_w, cur_h),
                                (ox, oy),
                            )
                        },
                    )?;
                    out.push(PreparedGraphOp::Unary {
                        kind: UnaryKind::HotPixel,
                        chunk_uniforms,
                        resets_mask_base: false,
                        out_bytes: GpuImageFormat::BayerF32
                            .checked_bytes(u64::from(cur_w) * u64::from(cur_h))?,
                    });
                }
                GpuGraphOp::CfaDenoise(params) => {
                    let (pat_code, xtrans_bits) = encode_shifted_cfa_pattern(
                        params.pattern,
                        params.xtrans,
                        tctx.origin_x,
                        tctx.origin_y,
                    )?;
                    let (modes, n_passes) = params.pass_modes();
                    let chunks = self.dispatch_2d_chunks(cur_w, cur_h);
                    let out_bytes = GpuImageFormat::BayerF32
                        .checked_bytes(u64::from(cur_w) * u64::from(cur_h))?;
                    for &mode in &modes[..n_passes] {
                        let chunk_uniforms = self.upload_chunk_uniforms(
                            ledger,
                            "libimg-graph-cfa-denoise-u",
                            &chunks,
                            budget,
                            |ox, oy| {
                                encode_cfa_denoise_uniform(
                                    params,
                                    (mode, pat_code, xtrans_bits),
                                    (cur_w, cur_h),
                                    (ox, oy),
                                )
                            },
                        )?;
                        out.push(PreparedGraphOp::Unary {
                            kind: UnaryKind::CfaDenoise,
                            chunk_uniforms,
                            resets_mask_base: false,
                            out_bytes,
                        });
                    }
                }
                GpuGraphOp::BayerDemosaic(params) => {
                    let pat_xor = bayer_pattern_xor(params.pattern)? ^ tctx.bayer_phase_xor();
                    let out_bytes = checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?;
                    let is_multi = cur_w >= 2
                        && cur_h >= 2
                        && matches!(
                            params.algorithm,
                            GpuBayerAlgorithm::Rcd
                                | GpuBayerAlgorithm::Amaze
                                | GpuBayerAlgorithm::DualRcdAmaze
                        );
                    if is_multi {
                        let mp = self.prepare_bayer_multi(
                            ledger,
                            (cur_w, cur_h),
                            params,
                            pat_xor,
                            out_bytes,
                            budget,
                        )?;
                        out.push(PreparedGraphOp::BayerMultiPass(Box::new(mp)));
                    } else {
                        let chunks = self.dispatch_2d_chunks(cur_w, cur_h);
                        let chunk_uniforms = self.upload_chunk_uniforms(
                            ledger,
                            "libimg-graph-bayer-u",
                            &chunks,
                            budget,
                            |ox, oy| encode_bayer_uniform(params, pat_xor, cur_w, cur_h, ox, oy),
                        )?;
                        out.push(PreparedGraphOp::Unary {
                            kind: UnaryKind::BayerDemosaic,
                            chunk_uniforms,
                            resets_mask_base: true,
                            out_bytes,
                        });
                    }
                }
                GpuGraphOp::DcpTransform(params) => {
                    let (lut, chunk_uniforms) =
                        self.prepare_dcp_transform(ledger, (cur_w, cur_h), params, budget)?;
                    out.push(PreparedGraphOp::DcpTransform {
                        lut,
                        chunk_uniforms,
                    });
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::CubeLut(params) => {
                    let cached = cache.as_deref().and_then(|c| {
                        c.cube_luts
                            .iter()
                            .find(|(i, _)| *i == op_idx)
                            .map(|(_, b)| Arc::clone(b))
                    });
                    let was_cached = cached.is_some();
                    let (lut, chunk_uniforms) =
                        self.prepare_cube_lut(ledger, (cur_w, cur_h), params, cached, budget)?;
                    if !was_cached && let Some(c) = cache.as_deref_mut() {
                        c.cube_luts.push((op_idx, Arc::clone(&lut)));
                    }
                    out.push(PreparedGraphOp::CubeLut {
                        lut,
                        chunk_uniforms,
                    });
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::SoftProof(params) => {
                    let cached = cache.as_deref().and_then(|c| {
                        c.soft_proofs
                            .iter()
                            .find(|(i, _, _)| *i == op_idx)
                            .map(|(_, p, d)| (Arc::clone(p), Arc::clone(d)))
                    });
                    let was_cached = cached.is_some();
                    let (program, diag_dummy, chunk_uniforms) =
                        self.prepare_soft_proof(ledger, (cur_w, cur_h), params, cached, budget)?;
                    if !was_cached && let Some(c) = cache.as_deref_mut() {
                        c.soft_proofs
                            .push((op_idx, Arc::clone(&program), Arc::clone(&diag_dummy)));
                    }
                    out.push(PreparedGraphOp::SoftProof {
                        program,
                        diag_dummy,
                        chunk_uniforms,
                    });
                }
                GpuGraphOp::Sharpen(params) => {
                    let cached = cache.as_deref().and_then(|c| c.find_weights(op_idx));
                    let was_cached = cached.is_some();
                    let (weights, h_chunks, v_chunks) =
                        self.prepare_sharpen(ledger, (cur_w, cur_h), params, cached, budget)?;
                    if !was_cached && let Some(c) = cache.as_deref_mut() {
                        c.weights.push((op_idx, Arc::clone(&weights)));
                    }
                    out.push(PreparedGraphOp::Sharpen {
                        weights,
                        h_chunks,
                        v_chunks,
                    });
                }
                GpuGraphOp::XTransDemosaic(params) => {
                    let shifted = GpuXTransDemosaicParams {
                        pattern: params.pattern.shifted(tctx.origin_x, tctx.origin_y),
                        algorithm: params.algorithm,
                        wb_gains: params.wb_gains,
                    };
                    let out_bytes = checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?;
                    if shifted.algorithm == GpuXTransAlgorithm::Bilinear {
                        let chunks = self.dispatch_2d_chunks(cur_w, cur_h);
                        let chunk_uniforms = self.upload_chunk_uniforms(
                            ledger,
                            "libimg-graph-xtrans-u",
                            &chunks,
                            budget,
                            |ox, oy| encode_xtrans_uniform(&shifted, (cur_w, cur_h, 0), ox, oy),
                        )?;
                        out.push(PreparedGraphOp::Unary {
                            kind: UnaryKind::XTransDemosaic,
                            chunk_uniforms,
                            resets_mask_base: true,
                            out_bytes,
                        });
                    } else {
                        let mp = self.prepare_xtrans_multi(
                            ledger,
                            (cur_w, cur_h),
                            &shifted,
                            out_bytes,
                            budget,
                        )?;
                        out.push(PreparedGraphOp::XTransMultiPass(Box::new(mp)));
                    }
                }
                GpuGraphOp::Mipmap2x2 => {
                    let (dw, dh) = next_mip_dims(cur_w, cur_h);
                    let chunks = self.dispatch_2d_chunks(dw, dh);
                    let (sw, sh) = (cur_w, cur_h);
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-mip-u",
                        &chunks,
                        budget,
                        |ox, oy| encode_dims_offset_uniform([sw, sh, dw, dh], ox, oy),
                    )?;
                    cur_w = dw;
                    cur_h = dh;
                    out.push(PreparedGraphOp::Unary {
                        kind: UnaryKind::Mipmap2x2,
                        chunk_uniforms,
                        resets_mask_base: true,
                        out_bytes: checked_rgba_f32_bytes(u64::from(dw) * u64::from(dh))?,
                    });
                }
                GpuGraphOp::SeparableConvolve { weights, border } => {
                    let radius = validate_convolve_weights(weights)?;
                    let mode = border_mode_code(*border);
                    let wbuf = match cache.as_deref().and_then(|c| c.find_weights(op_idx)) {
                        Some(buf) => buf,
                        None => {
                            let buf = Arc::new(self.upload_storage_bytes(
                                ledger,
                                "libimg-graph-conv-w",
                                bytemuck::cast_slice(weights),
                                wgpu::BufferUsages::empty(),
                                budget,
                            )?);
                            if let Some(c) = cache.as_deref_mut() {
                                c.weights.push((op_idx, Arc::clone(&buf)));
                            }
                            buf
                        }
                    };
                    let chunks = self.dispatch_2d_chunks(cur_w, cur_h);
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-conv-u",
                        &chunks,
                        budget,
                        |ox, oy| encode_dims_offset_uniform([cur_w, cur_h, radius, mode], ox, oy),
                    )?;
                    out.push(PreparedGraphOp::SeparableConvolve {
                        weights: wbuf,
                        chunk_uniforms,
                    });
                }
                GpuGraphOp::Resample {
                    dst_width,
                    dst_height,
                    filter,
                    border,
                } => {
                    let (sw, sh, dw, dh) = (cur_w, cur_h, *dst_width, *dst_height);
                    let tx = ResampleTable::build(sw, dw, *filter, *border)?;
                    let ty = ResampleTable::build(sh, dh, *filter, *border)?;
                    let h_taps = tx.taps_per_pixel as u32;
                    let v_taps = ty.taps_per_pixel as u32;
                    let h_idx = self.upload_storage_bytes(
                        ledger,
                        "libimg-graph-resh-idx",
                        bytemuck::cast_slice(&tx.indices),
                        wgpu::BufferUsages::empty(),
                        budget,
                    )?;
                    let h_wt = self.upload_storage_bytes(
                        ledger,
                        "libimg-graph-resh-wt",
                        bytemuck::cast_slice(&tx.weights),
                        wgpu::BufferUsages::empty(),
                        budget,
                    )?;
                    let v_idx = self.upload_storage_bytes(
                        ledger,
                        "libimg-graph-resv-idx",
                        bytemuck::cast_slice(&ty.indices),
                        wgpu::BufferUsages::empty(),
                        budget,
                    )?;
                    let v_wt = self.upload_storage_bytes(
                        ledger,
                        "libimg-graph-resv-wt",
                        bytemuck::cast_slice(&ty.weights),
                        wgpu::BufferUsages::empty(),
                        budget,
                    )?;
                    let hc = self.dispatch_2d_chunks(dw, sh);
                    let h_chunks = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-resh-u",
                        &hc,
                        budget,
                        |ox, oy| encode_dims_offset_uniform([sw, sh, dw, h_taps], ox, oy),
                    )?;
                    let vc = self.dispatch_2d_chunks(dw, dh);
                    let v_chunks = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-resv-u",
                        &vc,
                        budget,
                        |ox, oy| encode_dims_offset_uniform([dw, sh, dh, v_taps], ox, oy),
                    )?;
                    cur_w = dw;
                    cur_h = dh;
                    out.push(PreparedGraphOp::Resample {
                        h_idx,
                        h_wt,
                        h_chunks,
                        v_idx,
                        v_wt,
                        v_chunks,
                        out_bytes: checked_rgba_f32_bytes(u64::from(dw) * u64::from(dh))?,
                    });
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::StyleProfile(params) => {
                    let cached = cache.as_deref().and_then(|c| c.find_style(op_idx));
                    let was_cached = cached.is_some();
                    let (prep, entry) = self.prepare_style_op(
                        params,
                        StylePrepCtx {
                            ledger,
                            dims: (cur_w, cur_h),
                            tctx,
                            final_roi: roi,
                            budget,
                            cached,
                        },
                    )?;
                    if !was_cached && let Some(ref mut c) = cache {
                        c.styles.push((op_idx, entry));
                    }
                    out.push(PreparedGraphOp::StyleProfile(Box::new(prep)));
                }
                #[cfg(not(target_arch = "wasm32"))]
                GpuGraphOp::Geometry(transform) => {
                    let (gplan, base_u) = plan_gpu_geometry(cur_w, cur_h, transform, budget)?;
                    let (dw, dh) = gplan.output_dims();
                    let rect = gplan.output_rect();
                    let chunks = self.dispatch_2d_chunks_for_wg(dw, dh, self.geometry_wg);
                    let chunk_uniforms = self.upload_chunk_uniforms(
                        ledger,
                        "libimg-graph-geom-u",
                        &chunks,
                        budget,
                        |ox, oy| {
                            let mut u = base_u;
                            write_vec4_u32(&mut u, 16, [ox, oy, rect.x, rect.y]);
                            u
                        },
                    )?;
                    cur_w = dw;
                    cur_h = dh;
                    out.push(PreparedGraphOp::Unary {
                        kind: UnaryKind::Geometry,
                        chunk_uniforms,
                        resets_mask_base: true,
                        out_bytes: gplan.output_bytes(),
                    });
                }
                GpuGraphOp::MaskedLerp { mask } => {
                    let prep = self.prepare_mask_buffers(ledger, cur_w, cur_h, mask, budget)?;
                    out.push(PreparedGraphOp::MaskedLerp {
                        mask: prep,
                        frame_bytes: checked_rgba_f32_bytes(u64::from(cur_w) * u64::from(cur_h))?,
                    });
                }
            }
        }
        Ok(out)
    }

    fn encode_graph_ops<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        bufs: GraphBuffers<'_>,
        prepared: &[PreparedGraphOp],
        ts_cursor: &mut TimestampCursor<'q>,
    ) -> ImgResult<GraphSlot> {
        let resolve = |slot: GraphSlot| -> ImgResult<&wgpu::Buffer> {
            match slot {
                GraphSlot::Input => Ok(bufs.input),
                GraphSlot::Ping => Ok(bufs.ping),
                GraphSlot::Pong => bufs.pong.ok_or_else(|| {
                    ImgError::malformed("internal GpuGraph missing pong buffer", None)
                }),
            }
        };
        let next_slot = |slot: GraphSlot| match slot {
            GraphSlot::Input | GraphSlot::Pong => GraphSlot::Ping,
            GraphSlot::Ping => GraphSlot::Pong,
        };

        let mut cur = GraphSlot::Input;
        let mut mask_base_ready = false;
        let mut cur_bytes = bufs.input_bytes;
        let mut cur_is_rgba = bufs.input_is_rgba;

        for (idx, op) in prepared.iter().enumerate() {
            if !mask_base_ready
                && cur_is_rgba
                && let Some(base_buf) = bufs.mask_base
                && has_mask_before_reset(&prepared[idx..])
            {
                encoder.copy_buffer_to_buffer(resolve(cur)?, 0, base_buf, 0, cur_bytes);
                mask_base_ready = true;
            }
            match op {
                PreparedGraphOp::Unary {
                    kind,
                    chunk_uniforms,
                    resets_mask_base,
                    out_bytes,
                } => {
                    let dst_slot = next_slot(cur);
                    let pipe = match kind {
                        UnaryKind::OpChain => (&self.opchain, "libimg-graph-opchain"),
                        UnaryKind::ToneMap => (self.tonemap_pipeline(), "libimg-graph-tonemap"),
                        UnaryKind::HighlightRecover => {
                            (self.highlight_recover_pipeline(), "libimg-graph-highlight")
                        }
                        UnaryKind::RawDenoise => {
                            (self.raw_denoise_pipeline(), "libimg-graph-raw-denoise")
                        }
                        UnaryKind::HotPixel => {
                            (self.hot_pixel_pipeline(), "libimg-graph-hot-pixel")
                        }
                        UnaryKind::CfaDenoise => {
                            (self.cfa_denoise_pipeline(), "libimg-graph-cfa-denoise")
                        }
                        UnaryKind::Mipmap2x2 => (self.mipmap_2x2_pipeline(), "libimg-graph-mipmap"),
                        UnaryKind::BayerDemosaic => {
                            (self.bayer_demosaic_pipeline(), "libimg-graph-bayer")
                        }
                        UnaryKind::XTransDemosaic => {
                            (self.xtrans_demosaic_pipeline(), "libimg-graph-xtrans")
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        UnaryKind::Geometry => {
                            (self.geometry_warp_pipeline(), "libimg-graph-geometry")
                        }
                    };
                    self.dispatch_unary_chunks(
                        encoder,
                        ledger,
                        pipe,
                        (resolve(cur)?, resolve(dst_slot)?),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    cur = dst_slot;
                    cur_bytes = *out_bytes;
                    cur_is_rgba = !matches!(kind, UnaryKind::CfaDenoise | UnaryKind::HotPixel);
                    if *resets_mask_base {
                        mask_base_ready = false;
                    }
                }
                PreparedGraphOp::BayerMultiPass(mp) => {
                    let dst_slot = next_slot(cur);
                    self.dispatch_bayer_multi(
                        encoder,
                        ledger,
                        (resolve(cur)?, resolve(dst_slot)?),
                        bufs.scratch,
                        mp,
                        ts_cursor,
                    )?;
                    cur = dst_slot;
                    cur_bytes = mp.out_bytes;
                    cur_is_rgba = true;
                    mask_base_ready = false;
                }
                PreparedGraphOp::XTransMultiPass(mp) => {
                    let dst_slot = next_slot(cur);
                    self.dispatch_xtrans_multi(
                        encoder,
                        ledger,
                        (resolve(cur)?, resolve(dst_slot)?),
                        bufs.scratch,
                        mp,
                        ts_cursor,
                    )?;
                    cur = dst_slot;
                    cur_bytes = mp.out_bytes;
                    cur_is_rgba = true;
                    mask_base_ready = false;
                }
                PreparedGraphOp::DcpTransform {
                    lut,
                    chunk_uniforms,
                } => {
                    let dst_slot = next_slot(cur);
                    self.dispatch_convolve_chunks(
                        encoder,
                        ledger,
                        (self.dcp_transform_pipeline(), "libimg-graph-dcp"),
                        (resolve(cur)?, resolve(dst_slot)?, &lut.buffer),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
                #[cfg(not(target_arch = "wasm32"))]
                PreparedGraphOp::CubeLut {
                    lut,
                    chunk_uniforms,
                } => {
                    let dst_slot = next_slot(cur);
                    self.dispatch_convolve_chunks(
                        encoder,
                        ledger,
                        (self.cube_lut_pipeline(), "libimg-graph-cube-lut"),
                        (resolve(cur)?, resolve(dst_slot)?, &lut.buffer),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
                #[cfg(not(target_arch = "wasm32"))]
                PreparedGraphOp::SoftProof {
                    program,
                    diag_dummy,
                    chunk_uniforms,
                } => {
                    let dst_slot = next_slot(cur);
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (self.icc_softproof_pipeline(), "libimg-graph-softproof"),
                        (
                            resolve(cur)?,
                            resolve(dst_slot)?,
                            &program.buffer,
                            &diag_dummy.buffer,
                        ),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
                PreparedGraphOp::Sharpen {
                    weights,
                    h_chunks,
                    v_chunks,
                } => {
                    let Some(sa) = bufs.scratch.a else {
                        return Err(ImgError::malformed(
                            "internal GpuGraph missing sharpen scratch buffer",
                            None,
                        ));
                    };
                    let src_b = resolve(cur)?;
                    let dst_slot = next_slot(cur);
                    let dst_b = resolve(dst_slot)?;
                    let pipe = self.sharpen_pipeline();
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (pipe, "libimg-graph-sharpen-h"),
                        (src_b, sa, src_b, &weights.buffer),
                        h_chunks,
                        ts_cursor,
                    );
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (pipe, "libimg-graph-sharpen-v"),
                        (src_b, dst_b, sa, &weights.buffer),
                        v_chunks,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
                #[cfg(not(target_arch = "wasm32"))]
                PreparedGraphOp::StyleProfile(prep) => {
                    cur = self.encode_style_op(encoder, ledger, &bufs, cur, prep, ts_cursor)?;
                }
                PreparedGraphOp::FusedPointwise {
                    mega_data,
                    chunk_uniforms,
                } => {
                    let dst_slot = next_slot(cur);
                    self.dispatch_convolve_chunks(
                        encoder,
                        ledger,
                        (self.rgba_mega_pipeline(), "libimg-graph-rgba-mega"),
                        (resolve(cur)?, resolve(dst_slot)?, &mega_data.buffer),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
                PreparedGraphOp::FusedSharpen {
                    mega_data,
                    h_chunks,
                    v_chunks,
                } => {
                    let Some(sa) = bufs.scratch.a else {
                        return Err(ImgError::malformed(
                            "internal GpuGraph missing fused sharpen scratch buffer",
                            None,
                        ));
                    };
                    let dst_slot = next_slot(cur);
                    let src_b = resolve(cur)?;
                    let dst_b = resolve(dst_slot)?;
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (self.sharpen_pipeline(), "libimg-graph-sharpen-mega-h"),
                        (src_b, sa, src_b, &mega_data.buffer),
                        h_chunks,
                        ts_cursor,
                    );
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (self.sharpen_mega_pipeline(), "libimg-graph-sharpen-mega-v"),
                        (src_b, dst_b, sa, &mega_data.buffer),
                        v_chunks,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
                PreparedGraphOp::GuidedHighlight(guided) => {
                    let dst_slot = next_slot(cur);
                    self.dispatch_guided_highlight(
                        encoder,
                        ledger,
                        (resolve(cur)?, resolve(dst_slot)?),
                        (bufs.scratch.a, bufs.scratch.b, bufs.global_guided_grid),
                        guided,
                        ts_cursor,
                    )?;
                    cur = dst_slot;
                }
                PreparedGraphOp::Defringe(def) => {
                    if let Some(ref est) = def.est_chunk {
                        let Some(ca_buf) = bufs.scratch.ca else {
                            return Err(ImgError::malformed(
                                "internal GpuGraph missing defringe CA scratch buffer",
                                None,
                            ));
                        };
                        let src_b = resolve(cur)?;
                        self.dispatch_convolve_chunks(
                            encoder,
                            ledger,
                            (self.defringe_pipeline(), "libimg-graph-defringe-ca-est"),
                            (src_b, ca_buf, src_b),
                            est,
                            ts_cursor,
                        );
                    }
                    if let Some(ref warp) = def.warp_chunks {
                        let dst_slot = next_slot(cur);
                        let src_b = resolve(cur)?;
                        let aux_b = if def.est_chunk.is_some() {
                            bufs.scratch.ca.ok_or_else(|| {
                                ImgError::malformed(
                                    "internal GpuGraph missing defringe CA scratch buffer",
                                    None,
                                )
                            })?
                        } else {
                            src_b
                        };
                        self.dispatch_convolve_chunks(
                            encoder,
                            ledger,
                            (self.defringe_pipeline(), "libimg-graph-defringe-warp"),
                            (src_b, resolve(dst_slot)?, aux_b),
                            warp,
                            ts_cursor,
                        );
                        cur = dst_slot;
                    }
                    if let Some(ref fringe) = def.fringe_chunks {
                        let dst_slot = next_slot(cur);
                        let src_b = resolve(cur)?;
                        self.dispatch_convolve_chunks(
                            encoder,
                            ledger,
                            (self.defringe_pipeline(), "libimg-graph-defringe"),
                            (src_b, resolve(dst_slot)?, src_b),
                            fringe,
                            ts_cursor,
                        );
                        cur = dst_slot;
                    }
                }
                PreparedGraphOp::LocalToneMap(ltm) => {
                    let (Some(sa), Some(sb)) = (bufs.scratch.a, bufs.scratch.b) else {
                        return Err(ImgError::malformed(
                            "internal GpuGraph missing local tone-map scratch buffers",
                            None,
                        ));
                    };
                    let scratch = (sa, sb);
                    let mid_slot = next_slot(cur);
                    let dst_slot = next_slot(mid_slot);
                    self.dispatch_ltm(
                        encoder,
                        ledger,
                        (resolve(cur)?, resolve(mid_slot)?, resolve(dst_slot)?),
                        scratch,
                        ltm,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
                PreparedGraphOp::SeparableConvolve {
                    weights,
                    chunk_uniforms,
                } => {
                    let mid_slot = next_slot(cur);
                    let dst_slot = next_slot(mid_slot);
                    self.dispatch_convolve_chunks(
                        encoder,
                        ledger,
                        (self.convolve_h_pipeline(), "libimg-graph-conv-h"),
                        (resolve(cur)?, resolve(mid_slot)?, &weights.buffer),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    self.dispatch_convolve_chunks(
                        encoder,
                        ledger,
                        (self.convolve_v_pipeline(), "libimg-graph-conv-v"),
                        (resolve(mid_slot)?, resolve(dst_slot)?, &weights.buffer),
                        chunk_uniforms,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
                PreparedGraphOp::Resample {
                    h_idx,
                    h_wt,
                    h_chunks,
                    v_idx,
                    v_wt,
                    v_chunks,
                    out_bytes,
                } => {
                    let mid_slot = next_slot(cur);
                    let dst_slot = next_slot(mid_slot);
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (self.resample_h_pipeline(), "libimg-graph-resample-h"),
                        (
                            resolve(cur)?,
                            resolve(mid_slot)?,
                            &h_idx.buffer,
                            &h_wt.buffer,
                        ),
                        h_chunks,
                        ts_cursor,
                    );
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (self.resample_v_pipeline(), "libimg-graph-resample-v"),
                        (
                            resolve(mid_slot)?,
                            resolve(dst_slot)?,
                            &v_idx.buffer,
                            &v_wt.buffer,
                        ),
                        v_chunks,
                        ts_cursor,
                    );
                    cur = dst_slot;
                    cur_bytes = *out_bytes;
                    mask_base_ready = false;
                }
                PreparedGraphOp::MaskedLerp { mask, frame_bytes } => {
                    let Some(base_buf) = bufs.mask_base else {
                        return Err(ImgError::malformed(
                            "missing base snapshot for GpuGraph MaskedLerp",
                            None,
                        ));
                    };
                    let dst_slot = next_slot(cur);
                    let dst_buf = resolve(dst_slot)?;
                    encoder.copy_buffer_to_buffer(base_buf, 0, dst_buf, 0, *frame_bytes);
                    self.dispatch_prepared_mask(
                        encoder,
                        ledger,
                        mask,
                        (base_buf, resolve(cur)?, dst_buf),
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
            }
        }
        Ok(cur)
    }

    fn try_alloc_timestamp_pair(
        &self,
        ledger: &Arc<GpuVramLedger>,
        total_passes: usize,
        reserved_after_bytes: u64,
        budget: &ResourceBudget,
    ) -> Option<(wgpu::QuerySet, TrackedGpuBuffer, TrackedGpuBuffer)> {
        if total_passes == 0
            || !self.timestamp_query_enabled
            || !self.timestamp_period_ns.is_finite()
            || self.timestamp_period_ns <= 0.0
        {
            return None;
        }
        // Optional 32-byte timestamp buffers must never starve a tight `max_live_bytes` or
        // later required compaction / staged-readback allocations under `max_total_bytes`.
        const TS_PAIR_BYTES: u64 = 32;
        let needed_live = ledger
            .live_bytes
            .load(Ordering::Relaxed)
            .checked_add(TS_PAIR_BYTES)?;
        let needed_total = ledger
            .total_bytes
            .load(Ordering::Relaxed)
            .checked_add(TS_PAIR_BYTES)?
            .checked_add(reserved_after_bytes)?;
        if needed_live > budget.max_live_bytes || needed_total > budget.max_total_bytes {
            return None;
        }
        let resolve = self
            .alloc_buffer(
                ledger,
                "libimg-graph-ts-resolve",
                16,
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                BufAllocOpts::HOST_OR_UNIFORM,
                budget,
            )
            .ok()?;
        let rb = self
            .alloc_buffer(
                ledger,
                "libimg-graph-ts-rb",
                16,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::HOST_OR_UNIFORM,
                budget,
            )
            .ok()?;
        let qs = self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("libimg-graph-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        Some((qs, resolve, rb))
    }

    fn read_timestamp_pair_ns(
        &self,
        ts_resources: Option<(wgpu::QuerySet, TrackedGpuBuffer, TrackedGpuBuffer)>,
        total_passes: usize,
    ) -> Option<u64> {
        let (qs, resolve, rb) = ts_resources?;
        drop(qs);
        drop(resolve);
        if total_passes == 0 {
            return None;
        }
        // Use a throwaway ledger so the 16 B timestamp query does not inflate pixel
        // `d2h_bytes` or `readback_count` on GPU-resident graph telemetry.
        let scratch_ledger = GpuVramLedger::new();
        let raw = self
            .map_read_vec(&scratch_ledger, &rb.buffer, 16, 16)
            .ok()?;
        self.decode_timestamp_pair_ns(&raw)
    }

    fn finish_timestamp_map(
        &self,
        ts_resources: Option<(wgpu::QuerySet, TrackedGpuBuffer, TrackedGpuBuffer)>,
        ts_rx: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    ) -> Option<u64> {
        let (qs, resolve, rb) = ts_resources?;
        drop(qs);
        drop(resolve);
        let rx = ts_rx?;
        if recv_map_result(&rx, "timestamp map_async").is_err() {
            rb.buffer.unmap();
            return None;
        }
        let Ok(view) = rb.buffer.slice(..16).get_mapped_range() else {
            rb.buffer.unmap();
            return None;
        };
        let decoded = self.decode_timestamp_pair_ns(&view[..16]);
        drop(view);
        rb.buffer.unmap();
        decoded
    }

    fn decode_timestamp_pair_ns(&self, raw: &[u8]) -> Option<u64> {
        if raw.len() < 16 {
            return None;
        }
        let start = u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        let end = u64::from_le_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        if end <= start {
            return None;
        }
        let delta_ns = ((end - start) as f64) * f64::from(self.timestamp_period_ns);
        if delta_ns.is_finite() && delta_ns > 0.0 && delta_ns < 9.0e18 {
            Some((delta_ns.round() as u64).max(1))
        } else {
            None
        }
    }
}

/// Baseline WebGPU guaranteed `max_compute_workgroups_per_dimension` used by
/// adapter-independent [`GpuGraph::plan`] chunk-uniform accounting.
const DEFAULT_PLAN_MAX_WG_PER_DIM: u32 = 65_535;

struct GraphLedgerCtx<'a> {
    ledger: &'a Arc<GpuVramLedger>,
    reserve_input: bool,
    reserved_after_bytes: u64,
}

struct MaskByteLayout {
    total_tiles: u32,
    active_count: u32,
    active_bytes: u64,
    bin_words_len: usize,
    bin_bytes: u64,
    alpha_bytes: u64,
    total_bytes: u64,
}

fn chunk_uniform_bytes_2d(
    width: u32,
    height: u32,
    max_wg_per_dim: u32,
    uniform_bytes: u64,
) -> ImgResult<u64> {
    chunk_uniform_bytes_2d_for_wg(
        width,
        height,
        max_wg_per_dim,
        [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D],
        uniform_bytes,
    )
}

fn chunk_uniform_bytes_2d_for_wg(
    width: u32,
    height: u32,
    max_wg_per_dim: u32,
    wg: [u32; 2],
    uniform_bytes: u64,
) -> ImgResult<u64> {
    let wx = wg[0].max(1);
    let wy = wg[1].max(1);
    let max_wg = max_wg_per_dim.max(1);
    let max_px_x = max_wg.saturating_mul(wx).max(wx);
    let max_px_y = max_wg.saturating_mul(wy).max(wy);
    let cx = u64::from(width.div_ceil(max_px_x));
    let cy = u64::from(height.div_ceil(max_px_y));
    let aligned = align_up_copy(uniform_bytes.max(16))?;
    cx.checked_mul(cy)
        .and_then(|n| n.checked_mul(aligned))
        .ok_or_else(|| ImgError::overflow("gpu_graph_uniform_bytes", None, None))
}

fn checked_ltm_plane_bytes(width: u32, height: u32) -> ImgResult<u64> {
    let raw = (u64::from(width) * u64::from(height))
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("gpu_ltm_plane_bytes", None, None))?;
    align_up_copy(raw.max(COPY_ALIGN))
}

fn plan_ltm_cost(
    width: u32,
    height: u32,
    max_wg_per_dim: u32,
    pointwise_wg: [u32; 2],
    is_noop: bool,
) -> ImgResult<(u64, u64, usize)> {
    let tm_u = chunk_uniform_bytes_2d_for_wg(width, height, max_wg_per_dim, pointwise_wg, 48)?;
    if is_noop {
        return Ok((tm_u, 0, 1));
    }
    let u32_chunk = chunk_uniform_bytes_2d(width, height, max_wg_per_dim, 32)?;
    let apply_u = chunk_uniform_bytes_2d(width, height, max_wg_per_dim, 48)?;
    // 4 distinct 32-byte uniform sets (prep, shared box_h, box_v_coeff, box_v_mean) + apply + tm.
    let total_u = u32_chunk
        .checked_mul(4)
        .and_then(|v| v.checked_add(apply_u))
        .and_then(|v| v.checked_add(tm_u))
        .ok_or_else(|| ImgError::overflow("gpu_graph_ltm_uniform_bytes", None, None))?;
    let plane_bytes = checked_ltm_plane_bytes(width, height)?;
    Ok((total_u, plane_bytes, 7))
}

fn estimate_mask_buffer_layout(mask: &Mask, max_wg_per_dim: u32) -> ImgResult<MaskByteLayout> {
    let (cols, rows) = mask.grid_dims();
    let total_tiles_u64 = u64::from(cols) * u64::from(rows);
    let total_tiles = u32::try_from(total_tiles_u64)
        .map_err(|_| ImgError::overflow("gpu_mask_total_tiles_u32", Some(total_tiles_u64), None))?;

    // Zero-alloc pre-count of non-Empty tiles so budget + storage-binding limits are enforced
    // before allocating host packing buffers (even when `mask` was built under a looser budget).
    let mut active_count = 0u32;
    for ty in 0..rows {
        for tx in 0..cols {
            if mask.tile_tag(tx, ty).state() != TileState::Empty {
                active_count = active_count.checked_add(1).ok_or_else(|| {
                    ImgError::overflow(
                        "gpu_mask_active_count",
                        Some(u64::from(active_count)),
                        Some(1),
                    )
                })?;
            }
        }
    }
    if active_count == 0 {
        return Ok(MaskByteLayout {
            total_tiles,
            active_count: 0,
            active_bytes: 0,
            bin_words_len: 0,
            bin_bytes: 0,
            alpha_bytes: 0,
            total_bytes: 0,
        });
    }

    let active_bytes = u64::from(active_count).checked_mul(16).ok_or_else(|| {
        ImgError::overflow(
            "gpu_mask_active_bytes",
            Some(u64::from(active_count)),
            Some(16),
        )
    })?;

    // Pre-validate binary slab size (`slab_idx * 128u` fits u32 when len < 2^25).
    let bin_slab = mask.binary_slab();
    if bin_slab.len() as u64 >= (1u64 << 25) {
        return Err(ImgError::overflow(
            "gpu_mask_binary_slab_u32_word_index",
            Some(bin_slab.len() as u64),
            Some(128),
        ));
    }
    let bin_words_len = if bin_slab.is_empty() {
        1usize
    } else {
        bin_slab.len().checked_mul(128).ok_or_else(|| {
            ImgError::overflow(
                "gpu_mask_binary_words",
                Some(bin_slab.len() as u64),
                Some(128),
            )
        })?
    };
    let bin_bytes = (bin_words_len as u64).checked_mul(4).ok_or_else(|| {
        ImgError::overflow("gpu_mask_binary_bytes", Some(bin_words_len as u64), Some(4))
    })?;

    // Pre-validate alpha slab size (`slab_idx * 1024u` for U8 -> len < 2^22;
    // `slab_idx * 2048u` for U16 -> len < 2^21 so WGSL u32 word indexing never wraps).
    let alpha_bytes = match mask.alpha_slab() {
        AlphaSlab::U8(tiles) if tiles.is_empty() => 4u64,
        AlphaSlab::U8(tiles) => {
            if tiles.len() as u64 >= (1u64 << 22) {
                return Err(ImgError::overflow(
                    "gpu_mask_alpha_u8_slab_u32_word_index",
                    Some(tiles.len() as u64),
                    Some(1024),
                ));
            }
            (tiles.len() as u64).checked_mul(4096).ok_or_else(|| {
                ImgError::overflow(
                    "gpu_mask_alpha_u8_bytes",
                    Some(tiles.len() as u64),
                    Some(4096),
                )
            })?
        }
        AlphaSlab::U16(tiles) if tiles.is_empty() => 4u64,
        AlphaSlab::U16(tiles) => {
            if tiles.len() as u64 >= (1u64 << 21) {
                return Err(ImgError::overflow(
                    "gpu_mask_alpha_u16_slab_u32_word_index",
                    Some(tiles.len() as u64),
                    Some(2048),
                ));
            }
            (tiles.len() as u64).checked_mul(8192).ok_or_else(|| {
                ImgError::overflow(
                    "gpu_mask_alpha_u16_bytes",
                    Some(tiles.len() as u64),
                    Some(8192),
                )
            })?
        }
    };

    let chunks = u64::from(active_count.div_ceil(max_wg_per_dim.max(1)));
    let uniform_bytes = chunks
        .checked_mul(32)
        .ok_or_else(|| ImgError::overflow("gpu_mask_uniform_bytes", Some(chunks), Some(32)))?;
    let total_bytes = active_bytes
        .checked_add(bin_bytes)
        .and_then(|v| v.checked_add(alpha_bytes))
        .and_then(|v| v.checked_add(uniform_bytes))
        .ok_or_else(|| ImgError::overflow("gpu_mask_total_bytes", Some(active_bytes), None))?;

    Ok(MaskByteLayout {
        total_tiles,
        active_count,
        active_bytes,
        bin_words_len,
        bin_bytes,
        alpha_bytes,
        total_bytes,
    })
}

#[derive(Clone, Copy)]
struct GraphBuffers<'a> {
    input: &'a wgpu::Buffer,
    input_is_rgba: bool,
    input_bytes: u64,
    ping: &'a wgpu::Buffer,
    pong: Option<&'a wgpu::Buffer>,
    mask_base: Option<&'a wgpu::Buffer>,
    scratch: GraphScratchRefs<'a>,
    global_guided_grid: Option<&'a wgpu::Buffer>,
}

fn has_mask_before_reset(ops: &[PreparedGraphOp]) -> bool {
    for op in ops {
        match op {
            PreparedGraphOp::MaskedLerp { .. } => return true,
            PreparedGraphOp::Unary {
                resets_mask_base: true,
                ..
            }
            | PreparedGraphOp::BayerMultiPass(_)
            | PreparedGraphOp::XTransMultiPass(_)
            | PreparedGraphOp::Resample { .. } => return false,
            _ => {}
        }
    }
    false
}

#[inline]
pub(crate) fn storage_handle_usage(zero_copy: bool) -> wgpu::BufferUsages {
    let base =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    if zero_copy {
        base | wgpu::BufferUsages::MAP_READ
    } else {
        base
    }
}

#[inline]
fn storage_upload_usage() -> wgpu::BufferUsages {
    storage_handle_usage(true) | wgpu::BufferUsages::MAP_WRITE
}

fn check_gpu_frame_dims(width: u32, height: u32, budget: &ResourceBudget) -> ImgResult<u64> {
    budget.validate()?;
    let pixels = budget.check_dimensions(width, height)?;
    if pixels > MAX_GPU_PIXELS {
        return Err(ImgError::budget_exceeded(
            BudgetKind::Pixels,
            MAX_GPU_PIXELS,
            pixels,
        ));
    }
    Ok(pixels)
}

fn require_graph_format(
    idx: usize,
    op_name: &str,
    actual: GpuImageFormat,
    expected: GpuImageFormat,
) -> ImgResult<()> {
    if actual != expected {
        return Err(ImgError::malformed(
            format!("GpuGraph op {idx} ({op_name}) expects {expected:?}, got {actual:?}"),
            None,
        ));
    }
    Ok(())
}

fn validate_wb_gains(wb_gains: [f32; 3], label: &str) -> ImgResult<()> {
    for (i, &g) in wb_gains.iter().enumerate() {
        if !g.is_finite() || g <= 0.0 {
            return Err(ImgError::malformed(
                format!("{label} wb_gains[{i}] must be finite and > 0"),
                None,
            ));
        }
    }
    Ok(())
}

fn validate_prepared_tonemap(prep: &PreparedToneMap) -> ImgResult<()> {
    if !prep.exposure_gain().is_finite()
        || prep.exposure_gain() < 0.0
        || !prep.inv_white_sq().is_finite()
        || !prep.filmic_white_scale().is_finite()
        || !prep.chroma_preserve().is_finite()
        || !(0.0..=1.0).contains(&prep.chroma_preserve())
    {
        return Err(ImgError::malformed(
            "PreparedToneMap contains non-finite or out-of-range GPU coefficients",
            None,
        ));
    }
    Ok(())
}

fn bayer_pattern_xor(pattern: CfaPattern) -> ImgResult<u32> {
    match pattern {
        CfaPattern::Rggb => Ok(0),
        CfaPattern::Grbg => Ok(1),
        CfaPattern::Gbrg => Ok(2),
        CfaPattern::Bggr => Ok(3),
        other => Err(ImgError::unsupported(
            format!("GPU bayer_demosaic requires a 2x2 Bayer CFA pattern, got {other:?}"),
            None,
        )),
    }
}

const fn tonemap_curve_code(curve: ToneMapCurve) -> u32 {
    match curve {
        ToneMapCurve::Reinhard => 0,
        ToneMapCurve::Aces => 1,
        ToneMapCurve::AgX => 2,
        ToneMapCurve::Filmic => 3,
    }
}

fn encode_dims_offset_uniform(dims: [u32; 4], ox: u32, oy: u32) -> [u8; 32] {
    let mut buf = [0u8; 32];
    write_vec4_u32(&mut buf, 0, dims);
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    buf
}

fn encode_tonemap_uniform(
    prep: &PreparedToneMap,
    width: u32,
    height: u32,
    ox: u32,
    oy: u32,
) -> [u8; 48] {
    let mut buf = [0u8; 48];
    write_vec4_u32(
        &mut buf,
        0,
        [width, height, tonemap_curve_code(prep.curve()), 0],
    );
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_f32(
        &mut buf,
        32,
        [
            prep.exposure_gain(),
            prep.inv_white_sq(),
            prep.filmic_white_scale(),
            prep.chroma_preserve(),
        ],
    );
    buf
}

fn encode_highlight_uniform(
    params: &GpuHighlightRecoverParams,
    width: u32,
    height: u32,
    ox: u32,
    oy: u32,
) -> [u8; 48] {
    let mode = match params.mode {
        GpuHighlightRecoveryMode::Clip => 0,
        GpuHighlightRecoveryMode::ColorRatio => 1,
        GpuHighlightRecoveryMode::Lch | GpuHighlightRecoveryMode::Guided => 2,
    };
    let mut buf = [0u8; 48];
    write_vec4_u32(&mut buf, 0, [width, height, mode, 0]);
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_f32(
        &mut buf,
        32,
        [
            params.wb_gains[0] * params.threshold,
            params.wb_gains[1] * params.threshold,
            params.wb_gains[2] * params.threshold,
            params.strength,
        ],
    );
    buf
}

fn encode_bayer_uniform(
    params: &GpuBayerDemosaicParams,
    pat_xor: u32,
    width: u32,
    height: u32,
    ox: u32,
    oy: u32,
) -> [u8; 48] {
    let algo = match params.algorithm {
        GpuBayerAlgorithm::MalvarHeCutler => 1,
        // Multi-pass algorithms only reach `bayer_demosaic` for degenerate 1D (w==1 || h==1) frames.
        GpuBayerAlgorithm::Bilinear
        | GpuBayerAlgorithm::Rcd
        | GpuBayerAlgorithm::Amaze
        | GpuBayerAlgorithm::DualRcdAmaze => 0,
    };
    let mut buf = [0u8; 48];
    write_vec4_u32(&mut buf, 0, [width, height, pat_xor, algo]);
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_f32(
        &mut buf,
        32,
        [
            params.wb_gains[0],
            params.wb_gains[1],
            params.wb_gains[2],
            1.0,
        ],
    );
    buf
}

fn validate_prepared_tonemap_rolloff(prep: &PreparedToneMapRolloff) -> ImgResult<()> {
    let cp = prep.curve_params();
    if !prep.exposure_gain().is_finite()
        || prep.exposure_gain() < 0.0
        || !prep.white_scale().is_finite()
        || !cp[0].is_finite()
        || !cp[1].is_finite()
        || !cp[2].is_finite()
        || !prep.chroma_preserve().is_finite()
        || !(0.0..=1.0).contains(&prep.chroma_preserve())
    {
        return Err(ImgError::malformed(
            "PreparedToneMapRolloff contains non-finite or out-of-range GPU coefficients",
            None,
        ));
    }
    Ok(())
}

const fn tonemap_rolloff_curve_code(curve: ToneMapRolloffCurve) -> u32 {
    match curve {
        ToneMapRolloffCurve::AgXSoft => 4,
        ToneMapRolloffCurve::AgXPunchy => 5,
        ToneMapRolloffCurve::FilmicShoulder => 6,
        ToneMapRolloffCurve::FlatLog => 7,
        ToneMapRolloffCurve::Sigmoid => 8,
    }
}

fn encode_tonemap_rolloff_uniform(
    prep: &PreparedToneMapRolloff,
    width: u32,
    height: u32,
    ox: u32,
    oy: u32,
) -> [u8; 48] {
    let [pa, pb, pc] = prep.curve_params();
    let mut buf = [0u8; 48];
    write_vec4_u32(
        &mut buf,
        0,
        [
            width,
            height,
            tonemap_rolloff_curve_code(prep.curve()),
            pa.to_bits(),
        ],
    );
    write_vec4_u32(&mut buf, 16, [ox, oy, pb.to_bits(), pc.to_bits()]);
    write_vec4_f32(
        &mut buf,
        32,
        [
            prep.exposure_gain(),
            0.0,
            prep.white_scale(),
            prep.chroma_preserve(),
        ],
    );
    buf
}

#[derive(Clone, Copy)]
enum LtmPostCurve {
    Global(PreparedToneMap),
    Rolloff(PreparedToneMapRolloff),
}

impl LtmPostCurve {
    fn encode_uniform(self, width: u32, height: u32, ox: u32, oy: u32) -> [u8; 48] {
        match self {
            Self::Global(p) => encode_tonemap_uniform(&p, width, height, ox, oy),
            Self::Rolloff(p) => encode_tonemap_rolloff_uniform(&p, width, height, ox, oy),
        }
    }
}

#[derive(Clone, Copy)]
struct LtmSpec {
    is_noop: bool,
    radius: u32,
    edge_eps: f32,
    exp_gain: f32,
    shadow_scale: f32,
    highlight_scale: f32,
    detail_gain: f32,
    post_curve: LtmPostCurve,
}

impl LtmSpec {
    fn from_global(params: LocalToneMapParams) -> ImgResult<Self> {
        params.validate()?;
        let is_noop = params.is_local_noop();
        let mut post = params.global;
        let exp_gain = 2.0f32.powf(params.global.exposure_ev);
        if !is_noop {
            post.exposure_ev = 0.0;
        }
        let prep = PreparedToneMap::new(post);
        validate_prepared_tonemap(&prep)?;
        Ok(Self {
            is_noop,
            radius: params.radius,
            edge_eps: params.edge_eps,
            exp_gain,
            shadow_scale: params.shadows * 1.5 * core::f32::consts::LN_2,
            highlight_scale: params.highlights * 1.5 * core::f32::consts::LN_2,
            detail_gain: params.detail,
            post_curve: LtmPostCurve::Global(prep),
        })
    }

    fn from_rolloff(params: LocalToneMapRolloffParams) -> ImgResult<Self> {
        params.validate()?;
        let is_noop = params.is_local_noop();
        let mut post = params.rolloff;
        let exp_gain = 2.0f32.powf(params.rolloff.exposure_ev);
        if !is_noop {
            post.exposure_ev = 0.0;
        }
        let prep = PreparedToneMapRolloff::new(post);
        validate_prepared_tonemap_rolloff(&prep)?;
        Ok(Self {
            is_noop,
            radius: params.radius,
            edge_eps: params.edge_eps,
            exp_gain,
            shadow_scale: params.shadows * 1.5 * core::f32::consts::LN_2,
            highlight_scale: params.highlights * 1.5 * core::f32::consts::LN_2,
            detail_gain: params.detail,
            post_curve: LtmPostCurve::Rolloff(prep),
        })
    }
}

fn encode_ltm_box_v_uniform(dims_rad: [u32; 4], ox: u32, oy: u32, eps_bits: u32) -> [u8; 32] {
    let mut buf = [0u8; 32];
    write_vec4_u32(&mut buf, 0, dims_rad);
    write_vec4_u32(&mut buf, 16, [ox, oy, eps_bits, 0]);
    buf
}

fn encode_ltm_apply_uniform(spec: &LtmSpec, width: u32, height: u32, ox: u32, oy: u32) -> [u8; 48] {
    let mut buf = [0u8; 48];
    write_vec4_u32(&mut buf, 0, [width, height, 0, 0]);
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_f32(
        &mut buf,
        32,
        [
            spec.exp_gain,
            spec.shadow_scale,
            spec.highlight_scale,
            spec.detail_gain,
        ],
    );
    buf
}

fn encode_shifted_cfa_pattern(
    pattern: CfaPattern,
    xtrans: Option<GpuXTransPattern>,
    origin_x: u32,
    origin_y: u32,
) -> ImgResult<(u32, [u32; 4])> {
    if pattern == CfaPattern::XTrans6x6 {
        let xp = xtrans
            .unwrap_or(GpuXTransPattern::STANDARD)
            .shifted(origin_x, origin_y);
        Ok((4, xp.as_vec4_u32()))
    } else {
        let phase_xor = ((origin_y & 1) << 1) | (origin_x & 1);
        Ok((bayer_pattern_xor(pattern)? ^ phase_xor, [0; 4]))
    }
}

fn encode_cfa_denoise_uniform(
    params: &GpuCfaDenoiseParams,
    mode_pat: (u32, u32, [u32; 4]),
    dims: (u32, u32),
    offset: (u32, u32),
) -> [u8; 64] {
    let (mode, pat_code, xtrans_bits) = mode_pat;
    let thresh_or_eq = match mode {
        0 => params.impulse_threshold,
        1 => params.green_equilibration,
        _ => 0.0,
    };
    let detail = params.detail_preserve;
    let sigma_r = (params.luma_strength * 0.15 * (1.0 - 0.7 * detail)).max(1.0e-4);
    let inv_2sr2 = 0.5 / (sigma_r * sigma_r);
    let keep = 0.5 * detail;
    let mut buf = [0u8; 64];
    write_vec4_u32(&mut buf, 0, [dims.0, dims.1, mode, pat_code]);
    write_vec4_u32(&mut buf, 16, [offset.0, offset.1, 0, 0]);
    write_vec4_f32(&mut buf, 32, [thresh_or_eq, inv_2sr2, keep, 0.0]);
    write_vec4_u32(&mut buf, 48, xtrans_bits);
    buf
}

fn encode_xtrans_uniform(
    params: &GpuXTransDemosaicParams,
    dims_pass: (u32, u32, u32),
    ox: u32,
    oy: u32,
) -> [u8; 64] {
    let (width, height, pass) = dims_pass;
    let mut buf = [0u8; 64];
    write_vec4_u32(&mut buf, 0, [width, height, pass, 0]);
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_f32(
        &mut buf,
        32,
        [
            params.wb_gains[0],
            params.wb_gains[1],
            params.wb_gains[2],
            0.0,
        ],
    );
    write_vec4_u32(&mut buf, 48, params.pattern.as_vec4_u32());
    buf
}

fn encode_raw_denoise_uniform(
    params: &GpuRawDenoiseParams,
    width: u32,
    height: u32,
    ox: u32,
    oy: u32,
) -> [u8; 64] {
    let cs = params.chroma_strength;
    let ls = params.luma_strength;
    let detail = params.detail_preserve;
    let bal = params.chroma_balance;
    let edge_scale = 1.0 - 0.7 * detail;
    let s_cr = (cs * (1.0 - 0.5 * bal)).clamp(0.0, 1.0);
    let s_cb = (cs * (1.0 + 0.5 * bal)).clamp(0.0, 1.0);
    let sigma_y = ((0.04 + 0.16 * cs) * edge_scale).max(1.0e-4);
    let sigma_c = ((0.05 + 0.35 * cs) * (1.0 - 0.4 * detail)).max(1.0e-4);
    let sigma_l = (ls * 0.15 * edge_scale).max(1.0e-4);
    let inv_2sy2 = 0.5 / (sigma_y * sigma_y);
    let inv_2sc2 = 0.5 / (sigma_c * sigma_c);
    let inv_2sl2 = 0.5 / (sigma_l * sigma_l);
    let luma_blend = ls * (1.0 - 0.5 * detail);
    let flags = u32::from(ls > 0.0) | (u32::from(cs > 0.0) << 1);
    let mut buf = [0u8; 64];
    write_vec4_u32(&mut buf, 0, [width, height, flags, 0]);
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_f32(&mut buf, 32, [inv_2sy2, inv_2sc2, inv_2sl2, 0.0]);
    write_vec4_f32(&mut buf, 48, [s_cr, s_cb, luma_blend, 0.0]);
    buf
}

const GUIDED_CELL: u32 = 4;
const GUIDED_MAX_LEVELS: usize = 12;
const GUIDED_UNIFORM_BYTES: u64 = 80;
const DEFRINGE_UNIFORM_BYTES: u64 = 80;
const DEFRINGE_CA_BUF_BYTES: u64 = 48;
const MAX_GPU_LATERAL_CA_SHIFT: f32 = 0.02;
const MAX_GPU_AUTO_LATERAL_CA_SHIFT: f64 = 0.005;

const fn default_gpu_true() -> bool {
    true
}

const fn default_gpu_one() -> f32 {
    1.0
}

const fn default_gpu_defringe_edge() -> f32 {
    0.08
}

/// Parameters for GPU SmartRAW adaptive pre-demosaic 5x5 hot/dead-pixel
/// suppression (`BayerF32 -> BayerF32`), matching `libimg_raw::HotPixelParams`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuHotPixelParams {
    /// Source CFA pattern (2x2 Bayer or `CfaPattern::XTrans6x6`).
    pub pattern: CfaPattern,
    /// Optional explicit 6x6 X-Trans pattern (defaults to `STANDARD` for X-Trans).
    #[serde(default)]
    pub xtrans: Option<GpuXTransPattern>,
    /// Relative outlier threshold in `[0.0, 1.0]` (`0.0` = disabled).
    #[serde(default)]
    pub threshold: f32,
    /// Blend strength in `[0.0, 1.0]` toward the same-channel median (default `1.0`).
    #[serde(default = "default_gpu_one")]
    pub strength: f32,
    /// Also suppress isolated dark/dead pixels (default `true`).
    #[serde(default = "default_gpu_true")]
    pub suppress_dead: bool,
}

impl GpuHotPixelParams {
    pub const fn new(pattern: CfaPattern) -> Self {
        Self {
            pattern,
            xtrans: None,
            threshold: 0.0,
            strength: 1.0,
            suppress_dead: true,
        }
    }

    #[inline]
    pub const fn is_off(&self) -> bool {
        self.threshold == 0.0 || self.strength == 0.0
    }

    pub fn validate(&self) -> ImgResult<()> {
        if self.pattern == CfaPattern::XTrans6x6 {
            if let Some(ref xp) = self.xtrans {
                xp.validate()?;
            }
        } else {
            let _ = bayer_pattern_xor(self.pattern)?;
            if self.xtrans.is_some() {
                return Err(ImgError::malformed(
                    "hot_pixel xtrans pattern must be None for 2x2 Bayer CFA",
                    None,
                ));
            }
        }
        for (name, v) in [("threshold", self.threshold), ("strength", self.strength)] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("hot_pixel {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        Ok(())
    }
}

/// Parameters for GPU SmartRAW radial lateral CA correction and edge-gated
/// purple/green chromatic defringing (`RgbaF32 -> RgbaF32`), matching
/// `libimg_raw::DefringeParams`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuDefringeParams {
    /// Edge-gated purple/green fringe suppression strength in `[0.0, 1.0]`.
    #[serde(default)]
    pub strength: f32,
    /// Minimum normalized local luminance contrast in `[0.0, 1.0]` (default `0.08`).
    #[serde(default = "default_gpu_defringe_edge")]
    pub edge_threshold: f32,
    /// Manual radial red-channel magnification offset in `[-0.02, 0.02]`.
    #[serde(default)]
    pub lateral_ca_red: f32,
    /// Manual radial blue-channel magnification offset in `[-0.02, 0.02]`.
    #[serde(default)]
    pub lateral_ca_blue: f32,
    /// Estimate linear radial R/B-vs-G lateral CA (`±0.005`) on GPU and add to
    /// the manual offsets.
    #[serde(default)]
    pub auto_lateral_ca: bool,
}

impl Default for GpuDefringeParams {
    fn default() -> Self {
        Self {
            strength: 0.0,
            edge_threshold: default_gpu_defringe_edge(),
            lateral_ca_red: 0.0,
            lateral_ca_blue: 0.0,
            auto_lateral_ca: false,
        }
    }
}

impl GpuDefringeParams {
    #[inline]
    pub const fn is_off(&self) -> bool {
        self.strength == 0.0
            && self.lateral_ca_red == 0.0
            && self.lateral_ca_blue == 0.0
            && !self.auto_lateral_ca
    }

    pub fn validate(&self) -> ImgResult<()> {
        for (name, v) in [
            ("strength", self.strength),
            ("edge_threshold", self.edge_threshold),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("defringe {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        for (name, v) in [
            ("lateral_ca_red", self.lateral_ca_red),
            ("lateral_ca_blue", self.lateral_ca_blue),
        ] {
            if !v.is_finite()
                || !(-MAX_GPU_LATERAL_CA_SHIFT..=MAX_GPU_LATERAL_CA_SHIFT).contains(&v)
            {
                return Err(ImgError::malformed(
                    format!("defringe {name} must be finite and in [-0.02, 0.02]"),
                    None,
                ));
            }
        }
        Ok(())
    }
}

/// Configuration for halo-overlapped 2D-tiled GPU SmartRAW execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GpuTileConfig {
    /// Optional upper bound on the inner (non-halo) square tile edge in pixels.
    /// When `None`, executes as a single tile if the entire frame fits all
    /// device and budget limits, otherwise chooses an architecture-tuned
    /// macro-tile edge from [`GpuTuning`].
    #[serde(default)]
    pub max_tile_edge: Option<u32>,
    /// Optional upper bound on the padded (`inner + 2 * halo`) tile edge in
    /// pixels (always further clamped to `max_texture_dimension_2d`).
    #[serde(default)]
    pub max_padded_edge: Option<u32>,
    /// Optional upper bound on peak GPU VRAM bytes during tiled execution
    /// (always further clamped to the effective `ResourceBudget::max_live_bytes`).
    #[serde(default)]
    pub max_tile_vram_bytes: Option<u64>,
}

impl GpuTileConfig {
    pub fn validate(&self) -> ImgResult<()> {
        if self.max_tile_edge == Some(0) {
            return Err(ImgError::malformed(
                "GpuTileConfig.max_tile_edge must be >= 1",
                None,
            ));
        }
        if self.max_padded_edge == Some(0) {
            return Err(ImgError::malformed(
                "GpuTileConfig.max_padded_edge must be >= 1",
                None,
            ));
        }
        if self.max_tile_vram_bytes == Some(0) {
            return Err(ImgError::malformed(
                "GpuTileConfig.max_tile_vram_bytes must be >= 1",
                None,
            ));
        }
        Ok(())
    }
}

/// Pixel rectangle `(x, y, width, height)` in global image coordinates passed
/// to [`WgpuBackend::run_graph_bayer_f32_tiled_stream`] callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuTileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Validated pre-allocation plan for halo-overlapped 2D-tiled GPU execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTilePlan {
    pub width: u32,
    pub height: u32,
    pub inner_tile_w: u32,
    pub inner_tile_h: u32,
    pub halo: u32,
    pub max_padded_w: u32,
    pub max_padded_h: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tile_count: u64,
    pub has_guided_prepass: bool,
    pub has_auto_ca_prepass: bool,
    pub max_single_buffer_bytes: u64,
    pub estimated_peak_vram_bytes: u64,
    pub estimated_total_vram_bytes: u64,
}

impl GpuTilePlan {
    #[inline]
    pub const fn is_single_tile(&self) -> bool {
        self.tile_count == 1
    }
}

/// Full-frame RGBA `f32` output, plan, and aggregated telemetry from
/// [`WgpuBackend::run_graph_bayer_f32_tiled`].
#[derive(Debug, Clone, PartialEq)]
pub struct GpuTiledOutput {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
    pub plan: GpuTilePlan,
    pub telemetry: GpuStageTelemetry,
}

#[derive(Clone, Copy, Default)]
struct GraphScratchSpec {
    a: u64,
    b: u64,
    c: u64,
    ca: u64,
    max_aux_storage: u64,
    per_exec_aux: u64,
    /// Subset of `per_exec_aux` (immutable `CubeLut` tables, `SoftProof`
    /// programs/dummy diag buffers, convolution/sharpen weights, and packed
    /// fused mega-pipeline buffers) uploaded once and reused across tiles in
    /// the final tiled execution pass.
    shared_aux: u64,
}

#[derive(Clone)]
struct CachedMegaBuf {
    buf: Arc<TrackedGpuBuffer>,
    stage_count: u32,
    table_off: u32,
}

/// Tile-invariant GPU auxiliary buffers cached by starting op index across the
/// final pass of a 2D-tiled graph execution (and across warm calls on a
/// [`GpuGraphWorkspace`]).
#[derive(Default)]
struct CachedOpBuffers {
    #[cfg(not(target_arch = "wasm32"))]
    cube_luts: Vec<(usize, Arc<TrackedGpuBuffer>)>,
    #[cfg(not(target_arch = "wasm32"))]
    soft_proofs: Vec<(usize, Arc<TrackedGpuBuffer>, Arc<TrackedGpuBuffer>)>,
    #[cfg(not(target_arch = "wasm32"))]
    styles: Vec<(usize, CachedStyleBuf)>,
    weights: Vec<(usize, Arc<TrackedGpuBuffer>)>,
    mega: Vec<(usize, CachedMegaBuf)>,
}

impl CachedOpBuffers {
    fn find_weights(&self, op_idx: usize) -> Option<Arc<TrackedGpuBuffer>> {
        self.weights
            .iter()
            .find(|(i, _)| *i == op_idx)
            .map(|(_, b)| Arc::clone(b))
    }

    fn find_mega(&self, op_idx: usize) -> Option<CachedMegaBuf> {
        self.mega
            .iter()
            .find(|(i, _)| *i == op_idx)
            .map(|(_, m)| m.clone())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn find_style(&self, op_idx: usize) -> Option<CachedStyleBuf> {
        self.styles
            .iter()
            .find(|(i, _)| *i == op_idx)
            .map(|(_, s)| s.clone())
    }
}

/// Baseline WebGPU single-storage-buffer cap (128 MiB) bounding a fused
/// `mega_data` program so adapter-independent [`GpuGraph::plan`] and
/// [`WgpuBackend::plan_graph`] agree on standard adapters while `WgpuBackend`
/// further clamps to [`WgpuBackend::max_storage_buffer_bytes`].
const MAX_MEGA_DATA_BYTES: u64 = 128 * 1024 * 1024;
const RGBA_MEGA_UNIFORM_BYTES: u64 = 48;
const SHARPEN_MEGA_UNIFORM_BYTES: u64 = 64;
const MEGA_OP_OPCHAIN: u32 = 1;
const MEGA_OP_TONEMAP: u32 = 2;
#[cfg(not(target_arch = "wasm32"))]
const MEGA_OP_CUBE_LUT: u32 = 3;
#[cfg(not(target_arch = "wasm32"))]
const MEGA_OP_SOFTPROOF: u32 = 4;

#[derive(Clone, Copy)]
struct PlanLimits {
    max_wg_per_dim: u32,
    pointwise_wg: [u32; 2],
    horiz_wg: [u32; 2],
    geometry_wg: [u32; 2],
    max_mega_bytes: u64,
    external_guided: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphSegment {
    Single(usize),
    /// Contiguous run `ops[start..end]` (`end - start >= 2`) of pointwise
    /// `RgbaF32 -> RgbaF32` stages executed in one `rgba_mega` pass.
    FusedPointwise {
        start: usize,
        end: usize,
        data_bytes: u64,
    },
    /// `ops[sharpen_idx]` (`Sharpen`) whose vertical-blur + combine pass is
    /// fused with trailing pointwise stages `ops[sharpen_idx + 1..end]`
    /// (`end > sharpen_idx + 1`).
    FusedSharpen {
        sharpen_idx: usize,
        end: usize,
        data_bytes: u64,
    },
}

/// Return the packed `u32` word count (4-word header + inline params + payload)
/// when `op` is eligible for `rgba_mega` / `sharpen_mega` fusion.
fn mega_stage_words(op: &GpuGraphOp) -> Option<u64> {
    match op {
        GpuGraphOp::OpChain(_) => Some(4 + 36),
        GpuGraphOp::ToneMap(_) | GpuGraphOp::ToneMapRolloff(_) => Some(4 + 7),
        #[cfg(not(target_arch = "wasm32"))]
        GpuGraphOp::CubeLut(p) => (p.lut.entries().len() as u64)
            .checked_mul(3)
            .and_then(|n| n.checked_add(4 + 8)),
        #[cfg(not(target_arch = "wasm32"))]
        GpuGraphOp::SoftProof(p) => (p.program.words().len() as u64).checked_add(4 + 21),
        _ => None,
    }
}

/// Partition `ops` into single-op and fused mega-pipeline segments without
/// exceeding `max_mega_bytes.min(MAX_MEGA_DATA_BYTES)` per packed `mega_data`
/// storage buffer.
fn partition_graph_segments(ops: &[GpuGraphOp], max_mega_bytes: u64) -> Vec<GraphSegment> {
    let cap = max_mega_bytes.min(MAX_MEGA_DATA_BYTES);
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        if let GpuGraphOp::Sharpen(ref p) = ops[i] {
            let mut words = u64::from(p.halo_radius()) * 2 + 1;
            let mut j = i + 1;
            while j < ops.len() {
                let Some(sw) = mega_stage_words(&ops[j]) else {
                    break;
                };
                let Some(next_words) = words.checked_add(sw) else {
                    break;
                };
                if next_words.checked_mul(4).is_none_or(|b| b > cap) {
                    break;
                }
                words = next_words;
                j += 1;
            }
            if j > i + 1 {
                out.push(GraphSegment::FusedSharpen {
                    sharpen_idx: i,
                    end: j,
                    data_bytes: words * 4,
                });
                i = j;
            } else {
                out.push(GraphSegment::Single(i));
                i += 1;
            }
        } else if let Some(w0) = mega_stage_words(&ops[i]) {
            let mut words = w0;
            let mut j = i + 1;
            while j < ops.len() {
                let Some(sw) = mega_stage_words(&ops[j]) else {
                    break;
                };
                let Some(next_words) = words.checked_add(sw) else {
                    break;
                };
                if next_words.checked_mul(4).is_none_or(|b| b > cap) {
                    break;
                }
                words = next_words;
                j += 1;
            }
            if j >= i + 2 {
                out.push(GraphSegment::FusedPointwise {
                    start: i,
                    end: j,
                    data_bytes: words * 4,
                });
                i = j;
            } else {
                out.push(GraphSegment::Single(i));
                i += 1;
            }
        } else {
            out.push(GraphSegment::Single(i));
            i += 1;
        }
    }
    out
}

fn validate_mega_op(
    idx: usize,
    op: &GpuGraphOp,
    cur_fmt: GpuImageFormat,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    #[cfg(target_arch = "wasm32")]
    let _ = budget;
    match op {
        GpuGraphOp::OpChain(p) => {
            require_graph_format(idx, "OpChain", cur_fmt, GpuImageFormat::RgbaF32)?;
            p.validate()
        }
        GpuGraphOp::ToneMap(p) => {
            require_graph_format(idx, "ToneMap", cur_fmt, GpuImageFormat::RgbaF32)?;
            validate_prepared_tonemap(p)
        }
        GpuGraphOp::ToneMapRolloff(p) => {
            require_graph_format(idx, "ToneMapRolloff", cur_fmt, GpuImageFormat::RgbaF32)?;
            validate_prepared_tonemap_rolloff(p)
        }
        #[cfg(not(target_arch = "wasm32"))]
        GpuGraphOp::CubeLut(p) => {
            require_graph_format(idx, "CubeLut", cur_fmt, GpuImageFormat::RgbaF32)?;
            p.validate()?;
            let lut_bytes = align_up_copy((p.lut.table_bytes() as u64).max(COPY_ALIGN))?;
            budget.check_alloc_bytes(lut_bytes)
        }
        #[cfg(not(target_arch = "wasm32"))]
        GpuGraphOp::SoftProof(p) => {
            require_graph_format(idx, "SoftProof", cur_fmt, GpuImageFormat::RgbaF32)?;
            p.validate()?;
            let prog_bytes = align_up_copy((p.program.byte_len() as u64).max(COPY_ALIGN))?;
            budget.check_alloc_bytes(prog_bytes)
        }
        _ => Err(ImgError::malformed(
            "internal GpuGraph non-fusible op in mega segment",
            None,
        )),
    }
}

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn push_le_u32_range(dst: &mut Vec<u32>, buf: &[u8], start: usize, end: usize) {
    for &chunk in buf[start..end].as_chunks::<4>().0 {
        dst.push(u32::from_le_bytes(chunk));
    }
}

/// Pack optional leading Gaussian `prefix_weights` followed by a 4-word-per-stage
/// descriptor table and inline params/payloads for `stages` (reusing the exact
/// standalone `encode_*_uniform` serializers so fused and standalone parameters
/// cannot drift). Returns `(words, stage_count, table_off)`.
fn pack_mega_stages(
    prefix_weights: &[f32],
    stages: &[GpuGraphOp],
    budget: &ResourceBudget,
) -> ImgResult<(Vec<u32>, u32, u32)> {
    let mut total_words = prefix_weights.len() as u64;
    for op in stages {
        let sw = mega_stage_words(op).ok_or_else(|| {
            ImgError::malformed("internal GpuGraph non-fusible op in mega segment", None)
        })?;
        total_words = total_words
            .checked_add(sw)
            .ok_or_else(|| ImgError::overflow("gpu_mega_words", None, None))?;
    }
    let total_bytes = total_words
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("gpu_mega_bytes", None, None))?;
    budget.check_alloc_bytes(total_bytes)?;
    let _ = u32::try_from(total_words)
        .map_err(|_| ImgError::overflow("gpu_mega_words_u32", Some(total_words), None))?;
    let total_usize = usize::try_from(total_words)
        .map_err(|_| ImgError::overflow("gpu_mega_words_usize", Some(total_words), None))?;
    let mut words = Vec::new();
    words.try_reserve_exact(total_usize).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, total_bytes)
    })?;
    for &w in prefix_weights {
        words.push(w.to_bits());
    }
    let table_off = words.len() as u32;
    let stage_count = stages.len() as u32;
    words.resize(words.len() + stages.len() * 4, 0);
    for (s, op) in stages.iter().enumerate() {
        let poff = words.len() as u32;
        let (kind, doff, aux) = match op {
            GpuGraphOp::OpChain(p) => {
                p.validate()?;
                let u = p.encode_uniform(0, 0, 0, 0);
                push_le_u32_range(&mut words, &u, 0, 144);
                (MEGA_OP_OPCHAIN, 0, read_le_u32(&u, 152))
            }
            GpuGraphOp::ToneMap(p) => {
                validate_prepared_tonemap(p)?;
                let u = encode_tonemap_uniform(p, 0, 0, 0, 0);
                push_le_u32_range(&mut words, &u, 32, 48);
                words.push(read_le_u32(&u, 12));
                words.push(read_le_u32(&u, 24));
                words.push(read_le_u32(&u, 28));
                (MEGA_OP_TONEMAP, 0, read_le_u32(&u, 8))
            }
            GpuGraphOp::ToneMapRolloff(p) => {
                validate_prepared_tonemap_rolloff(p)?;
                let u = encode_tonemap_rolloff_uniform(p, 0, 0, 0, 0);
                push_le_u32_range(&mut words, &u, 32, 48);
                words.push(read_le_u32(&u, 12));
                words.push(read_le_u32(&u, 24));
                words.push(read_le_u32(&u, 28));
                (MEGA_OP_TONEMAP, 0, read_le_u32(&u, 8))
            }
            #[cfg(not(target_arch = "wasm32"))]
            GpuGraphOp::CubeLut(p) => {
                p.validate()?;
                let u = encode_cube_lut_uniform(p, (0, 0), 0, 0);
                words.push(read_le_u32(&u, 8));
                push_le_u32_range(&mut words, &u, 32, 60);
                let doff = words.len() as u32;
                for &[r, g, b] in p.lut.entries() {
                    words.push(r.to_bits());
                    words.push(g.to_bits());
                    words.push(b.to_bits());
                }
                (MEGA_OP_CUBE_LUT, doff, read_le_u32(&u, 12))
            }
            #[cfg(not(target_arch = "wasm32"))]
            GpuGraphOp::SoftProof(p) => {
                p.validate()?;
                let u = encode_softproof_uniform(p, (0, 0), false, 0, 0);
                words.push(read_le_u32(&u, 12));
                push_le_u32_range(&mut words, &u, 32, 112);
                let doff = words.len() as u32;
                words.extend_from_slice(p.program.words());
                (MEGA_OP_SOFTPROOF, doff, read_le_u32(&u, 8))
            }
            _ => {
                return Err(ImgError::malformed(
                    "internal GpuGraph non-fusible op in mega segment",
                    None,
                ));
            }
        };
        let h = table_off as usize + s * 4;
        words[h] = kind;
        words[h + 1] = poff;
        words[h + 2] = doff;
        words[h + 3] = aux;
    }
    debug_assert_eq!(words.len(), total_usize);
    Ok((words, stage_count, table_off))
}

fn encode_rgba_mega_uniform(
    dims: (u32, u32),
    stage_meta: (u32, u32),
    offset: (u32, u32),
    roi: [u32; 4],
) -> [u8; 48] {
    let mut buf = [0u8; 48];
    write_vec4_u32(&mut buf, 0, [dims.0, dims.1, stage_meta.0, stage_meta.1]);
    write_vec4_u32(&mut buf, 16, [offset.0, offset.1, 0, 0]);
    write_vec4_u32(&mut buf, 32, roi);
    buf
}

fn encode_sharpen_mega_uniform(
    params: &GpuSharpenParams,
    dims: (u32, u32),
    radius: u32,
    offset: (u32, u32),
    stage_meta: (u32, u32),
    roi: [u32; 4],
) -> [u8; 64] {
    let base = encode_sharpen_uniform(params, dims, radius, true, offset.0, offset.1);
    let mut buf = [0u8; 64];
    buf[..48].copy_from_slice(&base);
    write_vec4_u32(
        &mut buf,
        16,
        [offset.0, offset.1, stage_meta.0, stage_meta.1],
    );
    write_vec4_u32(&mut buf, 48, roi);
    buf
}

/// Return `true` when every op's prepared uniforms depend solely on padded tile
/// dimensions `(pw, ph)` and `final_roi` (not on `origin_x`/`origin_y`, CFA
/// phase, `inner`, or `full_w`/`full_h`), allowing consecutive matching tiles
/// to reuse their prepared uniform buffers without re-allocation.
fn graph_is_tile_origin_invariant(ops: &[GpuGraphOp]) -> bool {
    ops.iter().all(|op| match op {
        GpuGraphOp::OpChain(_)
        | GpuGraphOp::ToneMap(_)
        | GpuGraphOp::ToneMapRolloff(_)
        | GpuGraphOp::Sharpen(_)
        | GpuGraphOp::SeparableConvolve { .. }
        | GpuGraphOp::RawDenoise(_)
        | GpuGraphOp::DcpTransform(_)
        | GpuGraphOp::LocalToneMap(_)
        | GpuGraphOp::LocalToneMapRolloff(_) => true,
        GpuGraphOp::HighlightRecover(p) => p.mode != GpuHighlightRecoveryMode::Guided,
        #[cfg(not(target_arch = "wasm32"))]
        GpuGraphOp::CubeLut(_) | GpuGraphOp::SoftProof(_) => true,
        #[cfg(not(target_arch = "wasm32"))]
        GpuGraphOp::StyleProfile(p) => p.is_origin_invariant(),
        _ => false,
    })
}

fn arm_timestamp_map(
    ts_resources: Option<&(wgpu::QuerySet, TrackedGpuBuffer, TrackedGpuBuffer)>,
    total_passes: usize,
) -> Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>> {
    if total_passes == 0 {
        return None;
    }
    let (_, _, rb) = ts_resources?;
    let (tx, rx) = mpsc::channel();
    rb.buffer
        .slice(..16)
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    Some(rx)
}

/// Return `true` when executing `segments` requires a second (`pong`) ping-pong
/// stage slot. A lone `Sharpen` or `FusedSharpen` runs 2 logical passes
/// (`kernel_steps == 2`) but stages pass 0 in `scratch.a` and writes pass 1
/// directly into `ping`; a lone `FusedPointwise` has `kernel_steps == 1`.
#[inline]
fn segments_need_pong(ops: &[GpuGraphOp], segments: &[GraphSegment], kernel_steps: usize) -> bool {
    if kernel_steps <= 1 {
        return false;
    }
    !matches!(
        segments,
        [GraphSegment::FusedSharpen { .. }]
            | [GraphSegment::Single(0)] if matches!(ops.first(), Some(GpuGraphOp::Sharpen(_)))
    )
}

#[inline]
fn graph_needs_pong(ops: &[GpuGraphOp], kernel_steps: usize, max_mega_bytes: u64) -> bool {
    if kernel_steps <= 1 {
        return false;
    }
    let segs = partition_graph_segments(ops, max_mega_bytes);
    segments_need_pong(ops, &segs, kernel_steps)
}

impl GraphScratchSpec {
    fn total_bytes(self) -> ImgResult<u64> {
        self.a
            .checked_add(self.b)
            .and_then(|v| v.checked_add(self.c))
            .and_then(|v| v.checked_add(self.ca))
            .ok_or_else(|| ImgError::overflow("gpu_graph_scratch_bytes", None, None))
    }

    fn max_single(self) -> u64 {
        self.a
            .max(self.b)
            .max(self.c)
            .max(self.ca)
            .max(self.max_aux_storage)
    }
}

struct GraphScratchBufs {
    a: Option<TrackedGpuBuffer>,
    b: Option<TrackedGpuBuffer>,
    c: Option<TrackedGpuBuffer>,
    ca: Option<TrackedGpuBuffer>,
}

#[derive(Clone, Copy)]
struct GraphScratchRefs<'a> {
    a: Option<&'a wgpu::Buffer>,
    b: Option<&'a wgpu::Buffer>,
    c: Option<&'a wgpu::Buffer>,
    ca: Option<&'a wgpu::Buffer>,
}

impl GraphScratchBufs {
    fn as_refs(&self) -> GraphScratchRefs<'_> {
        GraphScratchRefs {
            a: self.a.as_ref().map(|b| &b.buffer),
            b: self.b.as_ref().map(|b| &b.buffer),
            c: self.c.as_ref().map(|b| &b.buffer),
            ca: self.ca.as_ref().map(|b| &b.buffer),
        }
    }
}

#[derive(Clone, Copy)]
struct TileExecCtx {
    is_tiled: bool,
    full_w: u32,
    full_h: u32,
    origin_x: u32,
    origin_y: u32,
    inner: [u32; 4],
    global_guided: Option<(u32, u32)>,
    auto_ca_override: Option<[f32; 2]>,
    /// Optional `[roi_x, roi_y, dst_w, dst_h]` compact output rect applied when
    /// the final prepared segment is `FusedPointwise` or `FusedSharpen`.
    final_roi: Option<[u32; 4]>,
}

impl TileExecCtx {
    const fn full_frame(w: u32, h: u32) -> Self {
        Self {
            is_tiled: false,
            full_w: w,
            full_h: h,
            origin_x: 0,
            origin_y: 0,
            inner: [0, 0, w, h],
            global_guided: None,
            auto_ca_override: None,
            final_roi: None,
        }
    }

    #[inline]
    const fn bayer_phase_xor(self) -> u32 {
        ((self.origin_y & 1) << 1) | (self.origin_x & 1)
    }
}

#[derive(Clone, Copy)]
struct GuidedLevel {
    w: u32,
    h: u32,
    off: u32,
    is_odd: bool,
}

struct GuidedPyrLayout {
    levels: [GuidedLevel; GUIDED_MAX_LEVELS],
    count: usize,
    even_bytes: u64,
    odd_bytes: u64,
}

impl GuidedPyrLayout {
    fn build(width: u32, height: u32) -> ImgResult<Self> {
        let mut levels = [GuidedLevel {
            w: 0,
            h: 0,
            off: 0,
            is_odd: false,
        }; GUIDED_MAX_LEVELS];
        let mut lw = width.div_ceil(GUIDED_CELL).max(1);
        let mut lh = height.div_ceil(GUIDED_CELL).max(1);
        let mut even_cells = 0u64;
        let mut odd_cells = 0u64;
        let mut count = 0usize;
        for (li, slot) in levels.iter_mut().enumerate() {
            let cells = u64::from(lw)
                .checked_mul(u64::from(lh))
                .ok_or_else(|| ImgError::overflow("gpu_guided_cells", None, None))?;
            let is_odd = (li & 1) == 1;
            let acc = if is_odd {
                &mut odd_cells
            } else {
                &mut even_cells
            };
            let end = acc
                .checked_add(cells)
                .ok_or_else(|| ImgError::overflow("gpu_guided_pyr_cells", None, None))?;
            let _ = u32::try_from(end)
                .map_err(|_| ImgError::overflow("gpu_guided_pyr_u32", Some(end), None))?;
            *slot = GuidedLevel {
                w: lw,
                h: lh,
                off: *acc as u32,
                is_odd,
            };
            *acc = end;
            count += 1;
            if lw == 1 && lh == 1 {
                break;
            }
            lw = lw.div_ceil(2);
            lh = lh.div_ceil(2);
        }
        let even_bytes = even_cells
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("gpu_guided_even_bytes", None, None))?;
        let odd_bytes = odd_cells
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("gpu_guided_odd_bytes", None, None))?;
        Ok(Self {
            levels,
            count,
            even_bytes,
            odd_bytes,
        })
    }

    fn pull_push_uniform_bytes(&self, max_wg_per_dim: u32) -> ImgResult<u64> {
        let mut total = 0u64;
        for &lv in &self.levels[1..self.count] {
            let u = chunk_uniform_bytes_2d(lv.w, lv.h, max_wg_per_dim, GUIDED_UNIFORM_BYTES)?;
            total = total
                .checked_add(u)
                .ok_or_else(|| ImgError::overflow("gpu_guided_pull_u", None, None))?;
        }
        for &lv in &self.levels[..self.count.saturating_sub(1)] {
            let u = chunk_uniform_bytes_2d(lv.w, lv.h, max_wg_per_dim, GUIDED_UNIFORM_BYTES)?;
            total = total
                .checked_add(u)
                .ok_or_else(|| ImgError::overflow("gpu_guided_push_u", None, None))?;
        }
        Ok(total)
    }
}

fn plan_guided_cost(
    width: u32,
    height: u32,
    max_wg_per_dim: u32,
    apply_only: bool,
) -> ImgResult<(u64, u64, u64, usize)> {
    let apply_u = chunk_uniform_bytes_2d(width, height, max_wg_per_dim, GUIDED_UNIFORM_BYTES)?;
    if apply_only {
        return Ok((apply_u, 0, 0, 1));
    }
    let layout = GuidedPyrLayout::build(width, height)?;
    let l0 = layout.levels[0];
    let seed_u = chunk_uniform_bytes_2d(l0.w, l0.h, max_wg_per_dim, GUIDED_UNIFORM_BYTES)?;
    let pp_u = layout.pull_push_uniform_bytes(max_wg_per_dim)?;
    let total_u = seed_u
        .checked_add(pp_u)
        .and_then(|v| v.checked_add(apply_u))
        .ok_or_else(|| ImgError::overflow("gpu_guided_u_bytes", None, None))?;
    Ok((
        total_u,
        layout.even_bytes,
        layout.odd_bytes,
        2 * layout.count,
    ))
}

fn plan_defringe_cost(
    width: u32,
    height: u32,
    max_wg_per_dim: u32,
    p: &GpuDefringeParams,
) -> ImgResult<(u64, bool, usize)> {
    let per_pass = chunk_uniform_bytes_2d(width, height, max_wg_per_dim, DEFRINGE_UNIFORM_BYTES)?;
    let has_warp =
        p.auto_lateral_ca || p.lateral_ca_red.abs() > 1.0e-7 || p.lateral_ca_blue.abs() > 1.0e-7;
    let has_fringe = p.strength > 0.0;
    let mut u = 0u64;
    let mut steps = 0usize;
    if p.auto_lateral_ca {
        u = u
            .checked_add(DEFRINGE_UNIFORM_BYTES)
            .ok_or_else(|| ImgError::overflow("gpu_defringe_u", None, None))?;
        steps += 1;
    }
    let img_passes = match (has_warp, has_fringe) {
        (true, true) => 2usize,
        _ => 1usize,
    };
    let img_u = per_pass
        .checked_mul(img_passes as u64)
        .ok_or_else(|| ImgError::overflow("gpu_defringe_u", None, None))?;
    u = u
        .checked_add(img_u)
        .ok_or_else(|| ImgError::overflow("gpu_defringe_u", None, None))?;
    steps += img_passes;
    Ok((u, p.auto_lateral_ca, steps))
}

type ChunkUniforms = Vec<(TrackedGpuBuffer, u32, u32)>;

struct PreparedBayerMulti {
    rcd: Option<[ChunkUniforms; 4]>,
    amaze: Option<[ChunkUniforms; 6]>,
    out_bytes: u64,
}

impl PreparedBayerMulti {
    fn pass_count(&self) -> usize {
        let r = self
            .rcd
            .as_ref()
            .map_or(0, |ps| ps.iter().map(Vec::len).sum());
        let a = self
            .amaze
            .as_ref()
            .map_or(0, |ps| ps.iter().map(Vec::len).sum());
        r + a
    }
}

struct PreparedGuidedStep {
    dst_is_odd: bool,
    chunks: ChunkUniforms,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GuidedGridSource {
    Passthrough,
    Local,
    Global,
}

struct PreparedGuided {
    source: GuidedGridSource,
    seed: ChunkUniforms,
    steps: Vec<PreparedGuidedStep>,
    apply: ChunkUniforms,
}

impl PreparedGuided {
    fn pass_count(&self) -> usize {
        self.seed.len()
            + self.steps.iter().map(|s| s.chunks.len()).sum::<usize>()
            + self.apply.len()
    }

    fn collect_buffers(self, dst: &mut Vec<TrackedGpuBuffer>) {
        for (u, _, _) in self.seed {
            dst.push(u);
        }
        for s in self.steps {
            for (u, _, _) in s.chunks {
                dst.push(u);
            }
        }
        for (u, _, _) in self.apply {
            dst.push(u);
        }
    }
}

struct PreparedDefringe {
    est_chunk: Option<ChunkUniforms>,
    warp_chunks: Option<ChunkUniforms>,
    fringe_chunks: Option<ChunkUniforms>,
}

impl PreparedDefringe {
    fn pass_count(&self) -> usize {
        self.est_chunk.as_ref().map_or(0, Vec::len)
            + self.warp_chunks.as_ref().map_or(0, Vec::len)
            + self.fringe_chunks.as_ref().map_or(0, Vec::len)
    }
}

fn encode_hot_pixel_uniform(
    params: &GpuHotPixelParams,
    pat: (u32, [u32; 4]),
    dims: (u32, u32),
    offset: (u32, u32),
) -> [u8; 64] {
    let mut buf = [0u8; 64];
    write_vec4_u32(
        &mut buf,
        0,
        [dims.0, dims.1, pat.0, u32::from(params.suppress_dead)],
    );
    write_vec4_u32(&mut buf, 16, [offset.0, offset.1, 0, 0]);
    write_vec4_f32(&mut buf, 32, [params.threshold, params.strength, 0.0, 0.0]);
    write_vec4_u32(&mut buf, 48, pat.1);
    buf
}

fn encode_bayer_pass_uniform(dims: [u32; 4], wg_off: [u32; 4], wb_gains: [f32; 3]) -> [u8; 48] {
    let mut buf = [0u8; 48];
    write_vec4_u32(&mut buf, 0, dims);
    write_vec4_u32(&mut buf, 16, wg_off);
    write_vec4_f32(&mut buf, 32, [wb_gains[0], wb_gains[1], wb_gains[2], 0.0]);
    buf
}

fn encode_guided_uniform(
    dims: [u32; 4],
    wg_mode: [u32; 4],
    offsets: [u32; 4],
    grid: [u32; 4],
    clip_strength: [f32; 4],
) -> [u8; 80] {
    let mut buf = [0u8; 80];
    write_vec4_u32(&mut buf, 0, dims);
    write_vec4_u32(&mut buf, 16, wg_mode);
    write_vec4_u32(&mut buf, 32, offsets);
    write_vec4_u32(&mut buf, 48, grid);
    write_vec4_f32(&mut buf, 64, clip_strength);
    buf
}

fn encode_defringe_uniform(
    dims: [u32; 4],
    wg_off: [u32; 4],
    global_geom: [u32; 4],
    inner_rect: [u32; 4],
    coeffs: [f32; 4],
) -> [u8; 80] {
    let mut buf = [0u8; 80];
    write_vec4_u32(&mut buf, 0, dims);
    write_vec4_u32(&mut buf, 16, wg_off);
    write_vec4_u32(&mut buf, 32, global_geom);
    write_vec4_u32(&mut buf, 48, inner_rect);
    write_vec4_f32(&mut buf, 64, coeffs);
    buf
}

fn guided_clip_strength(p: &GpuHighlightRecoverParams) -> [f32; 4] {
    [
        p.wb_gains[0] * p.threshold,
        p.wb_gains[1] * p.threshold,
        p.wb_gains[2] * p.threshold,
        p.strength,
    ]
}

fn try_alloc_host_filled<T: Copy>(
    len: usize,
    value: T,
    budget: &ResourceBudget,
) -> ImgResult<Vec<T>> {
    let bytes = (len as u64)
        .checked_mul(core::mem::size_of::<T>() as u64)
        .ok_or_else(|| ImgError::overflow("gpu_tile_host_alloc", None, None))?;
    budget.check_alloc_bytes(bytes)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
    })?;
    v.resize(len, value);
    Ok(v)
}

fn max_padded_dim(full: u32, inner: u32, halo: u32) -> u32 {
    if inner >= full {
        full
    } else if inner.saturating_mul(2) >= full {
        inner.saturating_add(halo).min(full)
    } else {
        inner.saturating_add(halo.saturating_mul(2)).min(full)
    }
}

fn op_halo_radius(op: &GpuGraphOp, width: u32, height: u32) -> ImgResult<u32> {
    match op {
        GpuGraphOp::OpChain(_)
        | GpuGraphOp::DcpTransform(_)
        | GpuGraphOp::ToneMap(_)
        | GpuGraphOp::ToneMapRolloff(_) => Ok(0),
        #[cfg(not(target_arch = "wasm32"))]
        GpuGraphOp::CubeLut(_) | GpuGraphOp::SoftProof(_) => Ok(0),
        GpuGraphOp::Sharpen(p) => {
            p.validate()?;
            Ok(p.halo_radius())
        }
        #[cfg(not(target_arch = "wasm32"))]
        GpuGraphOp::StyleProfile(p) => {
            p.validate()?;
            Ok(p.halo_radius())
        }
        #[cfg(not(target_arch = "wasm32"))]
        GpuGraphOp::Geometry(_) => Err(ImgError::unsupported(
            "2D-tiled GPU graph execution does not support Geometry",
            None,
        )),
        GpuGraphOp::LocalToneMap(p) => {
            if p.is_local_noop() {
                Ok(0)
            } else {
                p.radius
                    .checked_mul(2)
                    .ok_or_else(|| ImgError::overflow("gpu_tile_ltm_halo", None, None))
            }
        }
        GpuGraphOp::LocalToneMapRolloff(p) => {
            if p.is_local_noop() {
                Ok(0)
            } else {
                p.radius
                    .checked_mul(2)
                    .ok_or_else(|| ImgError::overflow("gpu_tile_ltm_halo", None, None))
            }
        }
        GpuGraphOp::SeparableConvolve { weights, .. } => u32::try_from(weights.len() / 2)
            .map_err(|_| ImgError::overflow("gpu_tile_conv_halo", None, None)),
        GpuGraphOp::HotPixel(p) => Ok(if p.is_off() { 0 } else { 2 }),
        GpuGraphOp::CfaDenoise(p) => Ok(if p.is_off() {
            0
        } else {
            (p.pass_modes().1 as u32) * 2
        }),
        GpuGraphOp::BayerDemosaic(p) => Ok(match p.algorithm {
            GpuBayerAlgorithm::Bilinear => 1,
            GpuBayerAlgorithm::MalvarHeCutler => 2,
            GpuBayerAlgorithm::Rcd => 6,
            GpuBayerAlgorithm::Amaze | GpuBayerAlgorithm::DualRcdAmaze => 10,
        }),
        // Bilinear: ±5 fallback; Directional: ±5 green + ±5 chroma; Markesteijn: 15-px 3-pass halo.
        GpuGraphOp::XTransDemosaic(p) => Ok(match p.algorithm {
            GpuXTransAlgorithm::Bilinear => 5,
            GpuXTransAlgorithm::Directional => 10,
            GpuXTransAlgorithm::Markesteijn => 15,
        }),
        GpuGraphOp::HighlightRecover(p) => Ok(if p.strength == 0.0 {
            0
        } else {
            match p.mode {
                GpuHighlightRecoveryMode::Clip => 0,
                GpuHighlightRecoveryMode::ColorRatio | GpuHighlightRecoveryMode::Lch => 2,
                GpuHighlightRecoveryMode::Guided => 3,
            }
        }),
        GpuGraphOp::Defringe(p) => {
            p.validate()?;
            let has_ca = p.auto_lateral_ca
                || p.lateral_ca_red.abs() > 1.0e-7
                || p.lateral_ca_blue.abs() > 1.0e-7;
            let ca_halo = if has_ca {
                let manual = f64::from(p.lateral_ca_red.abs().max(p.lateral_ca_blue.abs()));
                let max_ca = manual
                    + if p.auto_lateral_ca {
                        MAX_GPU_AUTO_LATERAL_CA_SHIFT
                    } else {
                        0.0
                    };
                let half = 0.5 * f64::from(width.max(height));
                let shift = (max_ca * half).ceil() + 1.0;
                if !shift.is_finite() || shift > f64::from(u32::MAX / 4) {
                    return Err(ImgError::overflow("gpu_tile_ca_halo", None, None));
                }
                let s = shift as u32;
                if p.auto_lateral_ca { s.max(2) } else { s }
            } else {
                0
            };
            let fringe_halo = if p.strength > 0.0 { 2 } else { 0 };
            ca_halo
                .checked_add(fringe_halo)
                .ok_or_else(|| ImgError::overflow("gpu_tile_defringe_halo", None, None))
        }
        GpuGraphOp::RawDenoise(p) => Ok(if p.is_off() { 0 } else { 2 }),
        GpuGraphOp::MaskedLerp { .. } => Err(ImgError::unsupported(
            "2D-tiled GPU graph execution does not support MaskedLerp",
            None,
        )),
        GpuGraphOp::Resample { .. } => Err(ImgError::unsupported(
            "2D-tiled GPU graph execution does not support Resample",
            None,
        )),
        GpuGraphOp::Mipmap2x2 => Err(ImgError::unsupported(
            "2D-tiled GPU graph execution does not support Mipmap2x2",
            None,
        )),
    }
}

#[inline]
fn step_down_tile_units(k: u32) -> u32 {
    (((u64::from(k) * 3) / 4) as u32).max(1)
}

impl GpuGraph {
    /// Compute the exact cumulative per-side overlap halo (in pixels) required
    /// to execute this dimension-preserving graph across 2D tiles of a
    /// `width × height` frame without tile-boundary seams.
    ///
    /// Returns [`ImgError::UnsupportedFeature`] for `MaskedLerp`, `Resample`,
    /// and `Mipmap2x2`.
    pub fn required_halo(&self, width: u32, height: u32) -> ImgResult<u32> {
        let mut halo = 0u32;
        for op in &self.ops {
            let r = op_halo_radius(op, width, height)?;
            halo = halo
                .checked_add(r)
                .ok_or_else(|| ImgError::overflow("gpu_tile_total_halo", None, None))?;
        }
        Ok(halo)
    }
}

#[derive(Clone, Copy)]
struct TileGraphMeta {
    in_fmt: GpuImageFormat,
    halo: u32,
    guided_idx: Option<usize>,
    auto_ca_idx: Option<usize>,
}

fn inspect_tileable_graph(
    graph: &GpuGraph,
    width: u32,
    height: u32,
    in_fmt: GpuImageFormat,
) -> ImgResult<TileGraphMeta> {
    if graph.ops.len() > MAX_GPU_GRAPH_OPS {
        return Err(ImgError::malformed_bounds(
            "GpuGraph exceeds maximum operation count",
            None,
            MAX_GPU_GRAPH_OPS as u64,
            graph.ops.len() as u64,
        ));
    }
    let halo = graph.required_halo(width, height)?;
    let mut guided_idx = None;
    let mut auto_ca_idx = None;
    let mut cur_fmt = in_fmt;
    for (idx, op) in graph.ops.iter().enumerate() {
        match op {
            GpuGraphOp::HotPixel(p) => {
                require_graph_format(idx, "HotPixel", cur_fmt, GpuImageFormat::BayerF32)?;
                p.validate()?;
            }
            GpuGraphOp::CfaDenoise(p) => {
                require_graph_format(idx, "CfaDenoise", cur_fmt, GpuImageFormat::BayerF32)?;
                p.validate()?;
            }
            GpuGraphOp::BayerDemosaic(p) => {
                require_graph_format(idx, "BayerDemosaic", cur_fmt, GpuImageFormat::BayerF32)?;
                p.validate()?;
                cur_fmt = GpuImageFormat::RgbaF32;
            }
            GpuGraphOp::XTransDemosaic(p) => {
                require_graph_format(idx, "XTransDemosaic", cur_fmt, GpuImageFormat::BayerF32)?;
                p.validate()?;
                cur_fmt = GpuImageFormat::RgbaF32;
            }
            GpuGraphOp::HighlightRecover(p) => {
                require_graph_format(idx, "HighlightRecover", cur_fmt, GpuImageFormat::RgbaF32)?;
                p.validate()?;
                if p.mode == GpuHighlightRecoveryMode::Guided && p.strength > 0.0 {
                    if guided_idx.is_some() {
                        return Err(ImgError::unsupported(
                            "2D-tiled GPU graph supports at most one active Guided highlight recovery op",
                            None,
                        ));
                    }
                    if auto_ca_idx.is_some() {
                        return Err(ImgError::unsupported(
                            "2D-tiled GPU graph requires Guided highlight recovery before auto_lateral_ca",
                            None,
                        ));
                    }
                    guided_idx = Some(idx);
                }
            }
            GpuGraphOp::Defringe(p) => {
                require_graph_format(idx, "Defringe", cur_fmt, GpuImageFormat::RgbaF32)?;
                p.validate()?;
                if p.auto_lateral_ca {
                    if auto_ca_idx.is_some() {
                        return Err(ImgError::unsupported(
                            "2D-tiled GPU graph supports at most one auto_lateral_ca defringe op",
                            None,
                        ));
                    }
                    auto_ca_idx = Some(idx);
                }
            }
            GpuGraphOp::OpChain(p) => {
                require_graph_format(idx, "OpChain", cur_fmt, GpuImageFormat::RgbaF32)?;
                p.validate()?;
            }
            GpuGraphOp::DcpTransform(p) => {
                require_graph_format(idx, "DcpTransform", cur_fmt, GpuImageFormat::RgbaF32)?;
                p.validate()?;
            }
            #[cfg(not(target_arch = "wasm32"))]
            GpuGraphOp::CubeLut(p) => {
                require_graph_format(idx, "CubeLut", cur_fmt, GpuImageFormat::RgbaF32)?;
                p.validate()?;
            }
            #[cfg(not(target_arch = "wasm32"))]
            GpuGraphOp::SoftProof(p) => {
                require_graph_format(idx, "SoftProof", cur_fmt, GpuImageFormat::RgbaF32)?;
                p.validate()?;
            }
            GpuGraphOp::Sharpen(p) => {
                require_graph_format(idx, "Sharpen", cur_fmt, GpuImageFormat::RgbaF32)?;
                p.validate()?;
            }
            #[cfg(not(target_arch = "wasm32"))]
            GpuGraphOp::StyleProfile(p) => {
                require_graph_format(idx, "StyleProfile", cur_fmt, GpuImageFormat::RgbaF32)?;
                p.validate()?;
            }
            #[cfg(not(target_arch = "wasm32"))]
            GpuGraphOp::Geometry(_) => {}
            GpuGraphOp::ToneMap(p) => {
                require_graph_format(idx, "ToneMap", cur_fmt, GpuImageFormat::RgbaF32)?;
                validate_prepared_tonemap(p)?;
            }
            GpuGraphOp::ToneMapRolloff(p) => {
                require_graph_format(idx, "ToneMapRolloff", cur_fmt, GpuImageFormat::RgbaF32)?;
                validate_prepared_tonemap_rolloff(p)?;
            }
            GpuGraphOp::LocalToneMap(p) => {
                require_graph_format(idx, "LocalToneMap", cur_fmt, GpuImageFormat::RgbaF32)?;
                let _ = LtmSpec::from_global(*p)?;
            }
            GpuGraphOp::LocalToneMapRolloff(p) => {
                require_graph_format(idx, "LocalToneMapRolloff", cur_fmt, GpuImageFormat::RgbaF32)?;
                let _ = LtmSpec::from_rolloff(*p)?;
            }
            GpuGraphOp::RawDenoise(p) => {
                require_graph_format(idx, "RawDenoise", cur_fmt, GpuImageFormat::RgbaF32)?;
                p.validate()?;
            }
            GpuGraphOp::SeparableConvolve { weights, .. } => {
                require_graph_format(idx, "SeparableConvolve", cur_fmt, GpuImageFormat::RgbaF32)?;
                let _ = validate_convolve_weights(weights)?;
            }
            GpuGraphOp::MaskedLerp { .. } | GpuGraphOp::Resample { .. } | GpuGraphOp::Mipmap2x2 => {
            }
        }
    }
    if cur_fmt != GpuImageFormat::RgbaF32 {
        return Err(ImgError::malformed(
            "2D-tiled GPU graph requires a graph that demosaics BayerF32 to RgbaF32",
            None,
        ));
    }
    Ok(TileGraphMeta {
        in_fmt,
        halo,
        guided_idx,
        auto_ca_idx,
    })
}

struct TileEvalLimits<'a> {
    padded_cap: u32,
    vram_cap: u64,
    host_live_cap: u64,
    eff_budget: &'a ResourceBudget,
    global_pyr: Option<(&'a GuidedPyrLayout, u64)>,
}

struct TilePlanInternal {
    plan: GpuTilePlan,
    scratch: GraphScratchSpec,
    in_bytes: u64,
    slot_bytes: u64,
    has_pong: bool,
    rb_bytes: u64,
}

fn tile_rects(plan: &GpuTilePlan, tx: u32, ty: u32) -> (GpuTileRect, GpuTileRect) {
    let ix0 = tx * plan.inner_tile_w;
    let iy0 = ty * plan.inner_tile_h;
    let ix1 = ix0.saturating_add(plan.inner_tile_w).min(plan.width);
    let iy1 = iy0.saturating_add(plan.inner_tile_h).min(plan.height);
    let px0 = ix0.saturating_sub(plan.halo);
    let py0 = iy0.saturating_sub(plan.halo);
    let px1 = ix1.saturating_add(plan.halo).min(plan.width);
    let py1 = iy1.saturating_add(plan.halo).min(plan.height);
    (
        GpuTileRect {
            x: ix0,
            y: iy0,
            width: ix1 - ix0,
            height: iy1 - iy0,
        },
        GpuTileRect {
            x: px0,
            y: py0,
            width: px1 - px0,
            height: py1 - py0,
        },
    )
}

fn resolve_slot<'a>(
    slot: GraphSlot,
    input: &'a wgpu::Buffer,
    ping: &'a wgpu::Buffer,
    pong: Option<&'a wgpu::Buffer>,
) -> ImgResult<&'a wgpu::Buffer> {
    match slot {
        GraphSlot::Input => Ok(input),
        GraphSlot::Ping => Ok(ping),
        GraphSlot::Pong => {
            pong.ok_or_else(|| ImgError::malformed("internal GpuGraph missing pong buffer", None))
        }
    }
}

fn finish_auto_ca_f64(num_n: f64, den_n: f64, cnt: f64, inv_scale: f64) -> f32 {
    if cnt >= 16.0 && inv_scale > 0.0 {
        let den_min = 1.0e-3 * inv_scale * inv_scale;
        if den_n > den_min {
            let s = (num_n / den_n) * inv_scale;
            if s.is_finite() {
                return s.clamp(
                    -MAX_GPU_AUTO_LATERAL_CA_SHIFT,
                    MAX_GPU_AUTO_LATERAL_CA_SHIFT,
                ) as f32;
            }
        }
    }
    0.0
}

impl WgpuBackend {
    fn default_macro_tile_edge(&self) -> u32 {
        let base = match self.adapter_info.memory_architecture {
            GpuMemoryArchitecture::Software => {
                self.tuning.tile_edge.saturating_mul(16).clamp(256, 1024)
            }
            GpuMemoryArchitecture::Unified
                if self.tuning.is_unified_dynamic(&self.adapter_info) =>
            {
                self.tuning.tile_edge.saturating_mul(12).clamp(1024, 3072)
            }
            GpuMemoryArchitecture::Discrete | GpuMemoryArchitecture::Unified => {
                self.tuning.tile_edge.saturating_mul(16).clamp(512, 2048)
            }
        };
        let align = self.pointwise_wg[0].max(self.pointwise_wg[1]).max(1);
        if base >= align {
            (base / align) * align
        } else {
            base
        }
    }

    fn alloc_graph_scratch(
        &self,
        ledger: &Arc<GpuVramLedger>,
        spec: GraphScratchSpec,
        budget: &ResourceBudget,
    ) -> ImgResult<GraphScratchBufs> {
        let alloc_opt = |label: &str, sz: u64, usage: wgpu::BufferUsages| {
            if sz == 0 {
                Ok(None)
            } else {
                self.alloc_buffer(ledger, label, sz, usage, BufAllocOpts::STORAGE, budget)
                    .map(Some)
            }
        };
        let st = wgpu::BufferUsages::STORAGE;
        Ok(GraphScratchBufs {
            a: alloc_opt("libimg-graph-scratch-a", spec.a, st)?,
            b: alloc_opt("libimg-graph-scratch-b", spec.b, st)?,
            c: alloc_opt("libimg-graph-scratch-c", spec.c, st)?,
            ca: alloc_opt(
                "libimg-graph-scratch-ca",
                spec.ca,
                st | wgpu::BufferUsages::COPY_SRC,
            )?,
        })
    }

    fn prepare_bayer_multi(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuBayerDemosaicParams,
        pat_xor: u32,
        out_bytes: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedBayerMulti> {
        let (w, h) = dims;
        let chunks = self.dispatch_2d_chunks(w, h);
        let mk = |label: &str, pass: u32, blend: u32| {
            self.upload_chunk_uniforms(ledger, label, &chunks, budget, |ox, oy| {
                encode_bayer_pass_uniform(
                    [w, h, pat_xor, pass],
                    [ox, oy, blend, 0],
                    params.wb_gains,
                )
            })
        };
        let need_rcd = matches!(
            params.algorithm,
            GpuBayerAlgorithm::Rcd | GpuBayerAlgorithm::DualRcdAmaze
        );
        let need_amaze = matches!(
            params.algorithm,
            GpuBayerAlgorithm::Amaze | GpuBayerAlgorithm::DualRcdAmaze
        );
        let blend = u32::from(params.algorithm == GpuBayerAlgorithm::DualRcdAmaze);
        let rcd = if need_rcd {
            Some([
                mk("libimg-rcd-p0-u", 0, 0)?,
                mk("libimg-rcd-p1-u", 1, 0)?,
                mk("libimg-rcd-p2-u", 2, 0)?,
                mk("libimg-rcd-p3-u", 3, 0)?,
            ])
        } else {
            None
        };
        let amaze = if need_amaze {
            Some([
                mk("libimg-amaze-p0-u", 0, 0)?,
                mk("libimg-amaze-p1-u", 1, 0)?,
                mk("libimg-amaze-p2-u", 2, 0)?,
                mk("libimg-amaze-p3-u", 3, 0)?,
                mk("libimg-amaze-p4-u", 4, 0)?,
                mk("libimg-amaze-p5-u", 5, blend)?,
            ])
        } else {
            None
        };
        Ok(PreparedBayerMulti {
            rcd,
            amaze,
            out_bytes,
        })
    }

    fn dispatch_bayer_multi<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        io: (&wgpu::Buffer, &wgpu::Buffer),
        scratch: GraphScratchRefs<'_>,
        mp: &PreparedBayerMulti,
        ts_cursor: &mut TimestampCursor<'q>,
    ) -> ImgResult<()> {
        let (src_cfa, dst) = io;
        let sa = scratch.a.ok_or_else(|| {
            ImgError::malformed("internal GpuGraph missing demosaic scratch_a", None)
        })?;
        if let Some(ref rcd) = mp.rcd {
            let rcd_out = if mp.amaze.is_some() {
                scratch.c.ok_or_else(|| {
                    ImgError::malformed("internal GpuGraph missing dual demosaic scratch_c", None)
                })?
            } else {
                dst
            };
            let pipe = (self.bayer_rcd_pipeline(), "libimg-graph-bayer-rcd");
            self.dispatch_convolve_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, sa, rcd_out),
                &rcd[0],
                ts_cursor,
            );
            self.dispatch_convolve_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, rcd_out, sa),
                &rcd[1],
                ts_cursor,
            );
            self.dispatch_convolve_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, sa, rcd_out),
                &rcd[2],
                ts_cursor,
            );
            self.dispatch_convolve_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, rcd_out, sa),
                &rcd[3],
                ts_cursor,
            );
        }
        if let Some(ref am) = mp.amaze {
            let sb = scratch.b.ok_or_else(|| {
                ImgError::malformed("internal GpuGraph missing demosaic scratch_b", None)
            })?;
            let rcd_ref = if mp.rcd.is_some() {
                scratch.c.ok_or_else(|| {
                    ImgError::malformed("internal GpuGraph missing dual demosaic scratch_c", None)
                })?
            } else {
                sb
            };
            let pipe = (self.bayer_amaze_pipeline(), "libimg-graph-bayer-amaze");
            self.dispatch_resample_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, sa, sb, sb),
                &am[0],
                ts_cursor,
            );
            self.dispatch_resample_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, sb, sa, sa),
                &am[1],
                ts_cursor,
            );
            self.dispatch_resample_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, dst, sa, sb),
                &am[2],
                ts_cursor,
            );
            self.dispatch_resample_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, sa, dst, dst),
                &am[3],
                ts_cursor,
            );
            self.dispatch_resample_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, sb, sa, sa),
                &am[4],
                ts_cursor,
            );
            self.dispatch_resample_chunks(
                encoder,
                ledger,
                pipe,
                (src_cfa, dst, sb, rcd_ref),
                &am[5],
                ts_cursor,
            );
        }
        Ok(())
    }

    fn prepare_guided_pull_push(
        &self,
        ledger: &Arc<GpuVramLedger>,
        layout: &GuidedPyrLayout,
        cs: [f32; 4],
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<PreparedGuidedStep>> {
        let mut steps = Vec::with_capacity(layout.count.saturating_sub(1) * 2);
        for li in 1..layout.count {
            let prev = layout.levels[li - 1];
            let cur = layout.levels[li];
            let ch = self.dispatch_2d_chunks(cur.w, cur.h);
            let chunks = self.upload_chunk_uniforms(
                ledger,
                "libimg-guided-pull-u",
                &ch,
                budget,
                |ox, oy| {
                    encode_guided_uniform(
                        [cur.w, cur.h, prev.w, prev.h],
                        [ox, oy, 1, 0],
                        [prev.off, cur.off, 0, 0],
                        [cur.w, cur.h, 0, 0],
                        cs,
                    )
                },
            )?;
            steps.push(PreparedGuidedStep {
                dst_is_odd: cur.is_odd,
                chunks,
            });
        }
        for li in (0..layout.count.saturating_sub(1)).rev() {
            let fine = layout.levels[li];
            let coarse = layout.levels[li + 1];
            let ch = self.dispatch_2d_chunks(fine.w, fine.h);
            let chunks = self.upload_chunk_uniforms(
                ledger,
                "libimg-guided-push-u",
                &ch,
                budget,
                |ox, oy| {
                    encode_guided_uniform(
                        [fine.w, fine.h, coarse.w, coarse.h],
                        [ox, oy, 2, 0],
                        [coarse.off, fine.off, 0, 0],
                        [fine.w, fine.h, 0, 0],
                        cs,
                    )
                },
            )?;
            steps.push(PreparedGuidedStep {
                dst_is_odd: fine.is_odd,
                chunks,
            });
        }
        Ok(steps)
    }

    fn prepare_guided_uniforms(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuHighlightRecoverParams,
        tctx: TileExecCtx,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedGuided> {
        let (w, h) = dims;
        let cs = guided_clip_strength(params);
        let apply_ch = self.dispatch_2d_chunks(w, h);
        if params.strength == 0.0 {
            let apply = self.upload_chunk_uniforms(
                ledger,
                "libimg-guided-pass-u",
                &apply_ch,
                budget,
                |ox, oy| {
                    encode_guided_uniform([w, h, w, h], [ox, oy, 3, 0], [0; 4], [1, 1, 0, 0], cs)
                },
            )?;
            return Ok(PreparedGuided {
                source: GuidedGridSource::Passthrough,
                seed: Vec::new(),
                steps: Vec::new(),
                apply,
            });
        }
        if let Some((gw, gh)) = tctx.global_guided {
            let apply = self.upload_chunk_uniforms(
                ledger,
                "libimg-guided-apply-u",
                &apply_ch,
                budget,
                |ox, oy| {
                    encode_guided_uniform(
                        [w, h, w, h],
                        [ox, oy, 3, 0],
                        [0; 4],
                        [gw, gh, tctx.origin_x, tctx.origin_y],
                        cs,
                    )
                },
            )?;
            return Ok(PreparedGuided {
                source: GuidedGridSource::Global,
                seed: Vec::new(),
                steps: Vec::new(),
                apply,
            });
        }
        let layout = GuidedPyrLayout::build(w, h)?;
        let l0 = layout.levels[0];
        let seed_ch = self.dispatch_2d_chunks(l0.w, l0.h);
        let seed = self.upload_chunk_uniforms(
            ledger,
            "libimg-guided-seed-u",
            &seed_ch,
            budget,
            |ox, oy| {
                encode_guided_uniform(
                    [l0.w, l0.h, w, h],
                    [ox, oy, 0, 0],
                    [0; 4],
                    [l0.w, l0.h, 0, 0],
                    cs,
                )
            },
        )?;
        let steps = self.prepare_guided_pull_push(ledger, &layout, cs, budget)?;
        let apply = self.upload_chunk_uniforms(
            ledger,
            "libimg-guided-apply-u",
            &apply_ch,
            budget,
            |ox, oy| {
                encode_guided_uniform([w, h, w, h], [ox, oy, 3, 0], [0; 4], [l0.w, l0.h, 0, 0], cs)
            },
        )?;
        Ok(PreparedGuided {
            source: GuidedGridSource::Local,
            seed,
            steps,
            apply,
        })
    }

    fn prepare_guided_stage(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuHighlightRecoverParams,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedStage> {
        let (w, h) = dims;
        let (pyr_a, pyr_b) = if params.strength == 0.0 {
            (None, None)
        } else {
            let layout = GuidedPyrLayout::build(w, h)?;
            let a = self.alloc_buffer(
                ledger,
                "libimg-stage-guided-a",
                layout.even_bytes,
                wgpu::BufferUsages::STORAGE,
                BufAllocOpts::STORAGE,
                budget,
            )?;
            let b = if layout.odd_bytes > 0 {
                Some(self.alloc_buffer(
                    ledger,
                    "libimg-stage-guided-b",
                    layout.odd_bytes,
                    wgpu::BufferUsages::STORAGE,
                    BufAllocOpts::STORAGE,
                    budget,
                )?)
            } else {
                None
            };
            (Some(a), b)
        };
        let guided = self.prepare_guided_uniforms(
            ledger,
            dims,
            params,
            TileExecCtx::full_frame(w, h),
            budget,
        )?;
        Ok(PreparedStage::GuidedHighlight {
            guided: Box::new(guided),
            pyr_a,
            pyr_b,
        })
    }

    fn dispatch_guided_steps<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        pyr_a: &wgpu::Buffer,
        pyr_b: Option<&wgpu::Buffer>,
        steps: &[PreparedGuidedStep],
        ts_cursor: &mut TimestampCursor<'q>,
    ) -> ImgResult<()> {
        let pipe = (self.guided_highlight_pipeline(), "libimg-guided-pyr");
        for step in steps {
            let pb = pyr_b.ok_or_else(|| {
                ImgError::malformed("internal GpuGraph missing guided pyramid odd buffer", None)
            })?;
            let (s, d) = if step.dst_is_odd {
                (pyr_a, pb)
            } else {
                (pb, pyr_a)
            };
            self.dispatch_convolve_chunks(
                encoder,
                ledger,
                pipe,
                (s, d, s),
                &step.chunks,
                ts_cursor,
            );
        }
        Ok(())
    }

    fn dispatch_guided_highlight<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        io: (&wgpu::Buffer, &wgpu::Buffer),
        grids: (
            Option<&wgpu::Buffer>,
            Option<&wgpu::Buffer>,
            Option<&wgpu::Buffer>,
        ),
        guided: &PreparedGuided,
        ts_cursor: &mut TimestampCursor<'q>,
    ) -> ImgResult<()> {
        let (src, dst) = io;
        let (pyr_a, pyr_b, global_grid) = grids;
        let pipe = (self.guided_highlight_pipeline(), "libimg-guided-hl");
        let aux = match guided.source {
            GuidedGridSource::Passthrough => src,
            GuidedGridSource::Global => global_grid.ok_or_else(|| {
                ImgError::malformed(
                    "internal GpuGraph missing global guided reference grid",
                    None,
                )
            })?,
            GuidedGridSource::Local => {
                let pa = pyr_a.ok_or_else(|| {
                    ImgError::malformed(
                        "internal GpuGraph missing guided pyramid even buffer",
                        None,
                    )
                })?;
                self.dispatch_convolve_chunks(
                    encoder,
                    ledger,
                    pipe,
                    (src, pa, src),
                    &guided.seed,
                    ts_cursor,
                );
                self.dispatch_guided_steps(encoder, ledger, pa, pyr_b, &guided.steps, ts_cursor)?;
                pa
            }
        };
        self.dispatch_convolve_chunks(
            encoder,
            ledger,
            pipe,
            (src, dst, aux),
            &guided.apply,
            ts_cursor,
        );
        Ok(())
    }

    fn prepare_defringe(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuDefringeParams,
        tctx: TileExecCtx,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedDefringe> {
        let (w, h) = dims;
        let (global_geom, inner_rect) = if tctx.is_tiled {
            (
                [tctx.full_w, tctx.full_h, tctx.origin_x, tctx.origin_y],
                tctx.inner,
            )
        } else {
            ([w, h, 0, 0], [0, 0, w, h])
        };
        let (use_auto_gpu, ca_r, ca_b) = if params.auto_lateral_ca {
            if let Some([ar, ab]) = tctx.auto_ca_override {
                (
                    false,
                    params.lateral_ca_red + ar,
                    params.lateral_ca_blue + ab,
                )
            } else {
                (true, params.lateral_ca_red, params.lateral_ca_blue)
            }
        } else {
            (false, params.lateral_ca_red, params.lateral_ca_blue)
        };
        let coeffs = [params.strength, params.edge_threshold, ca_r, ca_b];
        let est_chunk = if use_auto_gpu {
            let bytes =
                encode_defringe_uniform([w, h, 0, 0], [0; 4], global_geom, inner_rect, coeffs);
            let ubuf =
                self.upload_uniform_bytes(ledger, "libimg-defringe-est-u", &bytes, budget)?;
            Some(vec![(ubuf, 1, 1)])
        } else {
            None
        };
        let has_warp = use_auto_gpu || ca_r.abs() > 1.0e-7 || ca_b.abs() > 1.0e-7;
        let has_fringe = params.strength > 0.0;
        let chunks = self.dispatch_2d_chunks(w, h);
        let warp_chunks = if has_warp || !has_fringe {
            let flags = u32::from(use_auto_gpu);
            Some(self.upload_chunk_uniforms(
                ledger,
                "libimg-defringe-warp-u",
                &chunks,
                budget,
                |ox, oy| {
                    encode_defringe_uniform(
                        [w, h, 1, flags],
                        [ox, oy, 0, 0],
                        global_geom,
                        inner_rect,
                        coeffs,
                    )
                },
            )?)
        } else {
            None
        };
        let fringe_chunks = if has_fringe {
            Some(self.upload_chunk_uniforms(
                ledger,
                "libimg-defringe-u",
                &chunks,
                budget,
                |ox, oy| {
                    encode_defringe_uniform(
                        [w, h, 2, 0],
                        [ox, oy, 0, 0],
                        global_geom,
                        inner_rect,
                        coeffs,
                    )
                },
            )?)
        } else {
            None
        };
        Ok(PreparedDefringe {
            est_chunk,
            warp_chunks,
            fringe_chunks,
        })
    }

    fn eval_tile_candidate(
        &self,
        full: (u32, u32),
        inner: (u32, u32),
        graph: &GpuGraph,
        meta: TileGraphMeta,
        lim: &TileEvalLimits<'_>,
    ) -> ImgResult<TilePlanInternal> {
        let (w, h) = full;
        let (iw, ih) = (inner.0.min(w).max(1), inner.1.min(h).max(1));
        let pw = max_padded_dim(w, iw, meta.halo);
        let ph = max_padded_dim(h, ih, meta.halo);
        if pw > lim.padded_cap {
            return Err(ImgError::budget_exceeded(
                BudgetKind::Width,
                u64::from(lim.padded_cap),
                u64::from(pw),
            ));
        }
        if ph > lim.padded_cap {
            return Err(ImgError::budget_exceeded(
                BudgetKind::Height,
                u64::from(lim.padded_cap),
                u64::from(ph),
            ));
        }
        let tx = w.div_ceil(iw);
        let ty = h.div_ceil(ih);
        let tile_count = u64::from(tx) * u64::from(ty);
        let is_multi = tile_count > 1;
        let use_guided_pre = is_multi && meta.guided_idx.is_some();
        let use_ca_pre = is_multi && meta.auto_ca_idx.is_some();
        let max_wg = self.limits.max_compute_workgroups_per_dimension;

        let mut probe_budget = lim.eff_budget.clone();
        probe_budget.max_live_bytes = lim.vram_cap.min(probe_budget.max_total_bytes);
        let (tp, scratch) = graph.plan_with_limits_ext(
            (pw, ph, meta.in_fmt),
            self.plan_limits(use_guided_pre),
            &probe_budget,
        )?;
        self.check_plan_storage_limits(&tp, scratch)?;

        let in_bytes = align_up_copy(
            meta.in_fmt
                .checked_bytes(u64::from(pw) * u64::from(ph))?
                .max(COPY_ALIGN),
        )?;
        let has_pong =
            graph_needs_pong(&graph.ops, tp.kernel_steps, self.max_storage_buffer_bytes());
        let slot_bytes = if has_pong {
            tp.max_stage_bytes
        } else {
            tp.output_bytes
        };
        let slots_total = if has_pong {
            slot_bytes
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("gpu_tile_slots", None, None))?
        } else {
            slot_bytes
        };
        let inner_rgba_bytes = checked_rgba_f32_bytes(u64::from(iw) * u64::from(ih))?;
        let rb_min = if use_ca_pre {
            DEFRINGE_CA_BUF_BYTES
        } else {
            COPY_ALIGN
        };
        let rb_bytes = align_up_copy(inner_rgba_bytes.max(rb_min))?;
        if rb_bytes > self.limits.max_buffer_size {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.limits.max_buffer_size,
                rb_bytes,
            ));
        }

        let (pyr_even, pyr_odd, pyr_pp_u, seed_u) = if use_guided_pre {
            let (layout, pp_u) = lim.global_pyr.ok_or_else(|| {
                ImgError::malformed("internal missing global guided pyramid layout", None)
            })?;
            self.check_storage_limit(layout.even_bytes)?;
            if layout.odd_bytes > 0 {
                self.check_storage_limit(layout.odd_bytes)?;
            }
            let su = chunk_uniform_bytes_2d(
                iw.div_ceil(GUIDED_CELL),
                ih.div_ceil(GUIDED_CELL),
                max_wg,
                GUIDED_UNIFORM_BYTES,
            )?;
            (layout.even_bytes, layout.odd_bytes, pp_u, su)
        } else {
            (0, 0, 0, 0)
        };

        let persistent = in_bytes
            .checked_add(slots_total)
            .and_then(|v| v.checked_add(scratch.total_bytes().ok()?))
            .and_then(|v| v.checked_add(rb_bytes))
            .ok_or_else(|| ImgError::overflow("gpu_tile_persistent", None, None))?;
        let per_tile_aux = scratch
            .per_exec_aux
            .checked_add(seed_u)
            .and_then(|v| {
                v.checked_add(if use_ca_pre {
                    DEFRINGE_UNIFORM_BYTES
                } else {
                    0
                })
            })
            .ok_or_else(|| ImgError::overflow("gpu_tile_aux", None, None))?;
        let pp_transient = pyr_odd
            .checked_add(pyr_pp_u)
            .ok_or_else(|| ImgError::overflow("gpu_tile_pyr_peak", None, None))?;
        let peak_vram = persistent
            .checked_add(pyr_even)
            .and_then(|v| v.checked_add(per_tile_aux.max(pp_transient)))
            .ok_or_else(|| ImgError::overflow("gpu_tile_peak_vram", None, None))?;
        if peak_vram > lim.vram_cap {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                lim.vram_cap,
                peak_vram,
            ));
        }

        // Include reusable host-side `tile_in` + `tile_out` scratch buffers.
        let host_scratch = in_bytes
            .checked_add(inner_rgba_bytes)
            .ok_or_else(|| ImgError::overflow("gpu_tile_host_scratch", None, None))?;
        let combined_live = peak_vram
            .checked_add(host_scratch)
            .ok_or_else(|| ImgError::overflow("gpu_tile_combined_live", None, None))?;
        if combined_live > lim.host_live_cap {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                lim.host_live_cap,
                combined_live,
            ));
        }

        let pre_passes = u64::from(use_guided_pre) + u64::from(use_ca_pre);
        let final_per_tile_aux = per_tile_aux.saturating_sub(scratch.shared_aux);
        let final_aux = final_per_tile_aux
            .checked_mul(tile_count)
            .and_then(|v| v.checked_add(scratch.shared_aux))
            .ok_or_else(|| ImgError::overflow("gpu_tile_final_aux", None, None))?;
        let all_tile_aux = per_tile_aux
            .checked_mul(tile_count)
            .and_then(|v| v.checked_mul(pre_passes))
            .and_then(|v| v.checked_add(final_aux))
            .ok_or_else(|| ImgError::overflow("gpu_tile_total_aux", None, None))?;
        let total_vram = persistent
            .checked_add(pyr_even)
            .and_then(|v| v.checked_add(pyr_odd))
            .and_then(|v| v.checked_add(pyr_pp_u))
            .and_then(|v| v.checked_add(all_tile_aux))
            .ok_or_else(|| ImgError::overflow("gpu_tile_total_vram", None, None))?;

        let max_single = slot_bytes
            .max(in_bytes)
            .max(rb_bytes)
            .max(scratch.max_single())
            .max(pyr_even)
            .max(pyr_odd);

        Ok(TilePlanInternal {
            plan: GpuTilePlan {
                width: w,
                height: h,
                inner_tile_w: iw,
                inner_tile_h: ih,
                halo: meta.halo,
                max_padded_w: pw,
                max_padded_h: ph,
                tiles_x: tx,
                tiles_y: ty,
                tile_count,
                has_guided_prepass: use_guided_pre,
                has_auto_ca_prepass: use_ca_pre,
                max_single_buffer_bytes: max_single,
                estimated_peak_vram_bytes: peak_vram,
                estimated_total_vram_bytes: total_vram,
            },
            scratch,
            in_bytes,
            slot_bytes,
            has_pong,
            rb_bytes,
        })
    }

    fn plan_tiled_internal(
        &self,
        spec: (u32, u32, GpuImageFormat),
        graph: &GpuGraph,
        config: GpuTileConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<(TilePlanInternal, TileGraphMeta, Option<GuidedPyrLayout>)> {
        budget.validate()?;
        config.validate()?;
        let (w, h, in_fmt) = spec;
        let dims = (w, h);
        let _ = check_gpu_frame_dims(w, h, budget)?;
        let meta = inspect_tileable_graph(graph, w, h, in_fmt)?;
        let eff = self.effective_budget(budget);
        let padded_cap = self
            .limits
            .max_texture_dimension_2d
            .min(config.max_padded_edge.unwrap_or(u32::MAX));
        let vram_cap = eff
            .max_live_bytes
            .min(config.max_tile_vram_bytes.unwrap_or(u64::MAX));
        let max_wg = self.limits.max_compute_workgroups_per_dimension;

        let global_pyr_owned = if meta.guided_idx.is_some() {
            let layout = GuidedPyrLayout::build(w, h)?;
            let pp_u = layout.pull_push_uniform_bytes(max_wg)?;
            Some((layout, pp_u))
        } else {
            None
        };
        let lim = TileEvalLimits {
            padded_cap,
            vram_cap,
            host_live_cap: budget.max_live_bytes,
            eff_budget: &eff,
            global_pyr: global_pyr_owned.as_ref().map(|(l, u)| (l, *u)),
        };

        let check_totals = |cand: &TilePlanInternal| -> ImgResult<()> {
            eff.check_tile_count(cand.plan.tile_count)?;
            if cand.plan.estimated_total_vram_bytes > eff.max_total_bytes {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::TotalBytes,
                    eff.max_total_bytes,
                    cand.plan.estimated_total_vram_bytes,
                ));
            }
            let host_scratch = cand
                .in_bytes
                .checked_add(
                    u64::from(cand.plan.inner_tile_w) * u64::from(cand.plan.inner_tile_h) * 16,
                )
                .ok_or_else(|| ImgError::overflow("gpu_tile_host_total", None, None))?;
            let combined_total = cand
                .plan
                .estimated_total_vram_bytes
                .checked_add(host_scratch)
                .ok_or_else(|| ImgError::overflow("gpu_tile_combined_total", None, None))?;
            if combined_total > budget.max_total_bytes {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::TotalBytes,
                    budget.max_total_bytes,
                    combined_total,
                ));
            }
            Ok(())
        };

        // Fast path: single-tile execution when the full frame fits all caps.
        let max_dim = w.max(h);
        if config.max_tile_edge.is_none_or(|e| e >= max_dim)
            && let Ok(single) = self.eval_tile_candidate(dims, dims, graph, meta, &lim)
            && check_totals(&single).is_ok()
        {
            return Ok((single, meta, None));
        }

        let align = if meta.guided_idx.is_some() {
            GUIDED_CELL
        } else {
            1
        };
        let raw_cap = match config.max_tile_edge {
            Some(e) => e.min(max_dim).min(padded_cap),
            None => {
                let pref = self
                    .default_macro_tile_edge()
                    .max(meta.halo.saturating_mul(2).saturating_add(align));
                pref.min(max_dim).min(padded_cap)
            }
        };
        if raw_cap < align {
            if max_dim <= align && config.max_tile_edge.is_none_or(|e| e >= max_dim) {
                let single = self.eval_tile_candidate(dims, dims, graph, meta, &lim)?;
                check_totals(&single)?;
                return Ok((single, meta, None));
            }
            return Err(ImgError::malformed(
                format!(
                    "2D-tiled Guided highlight recovery requires inner tile edge >= {align} (got {raw_cap})"
                ),
                None,
            ));
        }

        let max_k = raw_cap / align;
        let mut lo = 1u32;
        let mut hi = max_k;
        let mut best_k = 0u32;
        let mut best_cand: Option<TilePlanInternal> = None;
        let mut last_err: Option<ImgError> = None;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let edge = mid * align;
            match self.eval_tile_candidate(dims, (edge, edge), graph, meta, &lim) {
                Ok(cand) => {
                    best_k = mid;
                    best_cand = Some(cand);
                    if mid == max_k {
                        break;
                    }
                    lo = mid + 1;
                }
                Err(err) => {
                    last_err = Some(err);
                    if mid == 1 {
                        break;
                    }
                    hi = mid - 1;
                }
            }
        }

        let Some(mut chosen) = best_cand else {
            return Err(last_err.unwrap_or_else(|| {
                ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    vram_cap,
                    vram_cap.saturating_add(1),
                )
            }));
        };

        // If `max_total_bytes` is tight (e.g. equal to `max_live_bytes`), step
        // down slightly to trade persistent tile buffer size for per-tile uniforms.
        if let Err(mut tot_err) = check_totals(&chosen) {
            let mut found = false;
            let mut k = best_k;
            for _ in 0..16 {
                if k <= 1 {
                    break;
                }
                k = step_down_tile_units(k);
                let edge = k * align;
                if let Ok(cand) = self.eval_tile_candidate(dims, (edge, edge), graph, meta, &lim) {
                    match check_totals(&cand) {
                        Ok(()) => {
                            chosen = cand;
                            found = true;
                            break;
                        }
                        Err(e) => tot_err = e,
                    }
                }
            }
            if !found {
                return Err(tot_err);
            }
        }

        let pyr_out = if chosen.plan.has_guided_prepass {
            global_pyr_owned.map(|(l, _)| l)
        } else {
            None
        };
        Ok((chosen, meta, pyr_out))
    }

    /// Validate and plan halo-overlapped 2D-tiled execution of a
    /// `BayerF32 -> RgbaF32` [`GpuGraph`] within the adapter's
    /// `max_texture_dimension_2d`, `max_buffer_size`,
    /// `max_storage_buffer_binding_size`, `config`, and `budget`.
    pub fn plan_tiled_graph(
        &self,
        width: u32,
        height: u32,
        graph: &GpuGraph,
        config: GpuTileConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuTilePlan> {
        let (internal, _, _) = self.plan_tiled_internal(
            (width, height, GpuImageFormat::BayerF32),
            graph,
            config,
            budget,
        )?;
        Ok(internal.plan)
    }

    /// Validate and plan halo-overlapped 2D-tiled execution of an
    /// `RgbaF32 -> RgbaF32` [`GpuGraph`] (e.g. `CubeLut`, `SoftProof`,
    /// `Sharpen`, `SeparableConvolve`, `LocalToneMap`, `OpChain`) within the
    /// adapter's limits, `config`, and `budget`.
    pub fn plan_tiled_graph_rgba(
        &self,
        width: u32,
        height: u32,
        graph: &GpuGraph,
        config: GpuTileConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuTilePlan> {
        let (internal, _, _) = self.plan_tiled_internal(
            (width, height, GpuImageFormat::RgbaF32),
            graph,
            config,
            budget,
        )?;
        Ok(internal.plan)
    }

    /// Execute a `BayerF32 -> RgbaF32` [`GpuGraph`] across halo-overlapped 2D
    /// tiles, reusing one set of GPU tile buffers and streaming padded input
    /// CFA tiles from `fill_tile` and inner RGBA `f32` tiles to `emit_tile`
    /// without allocating a full-frame host `f32` input or output buffer.
    ///
    /// When `tiles > 1` and the graph contains active `Guided` highlight
    /// recovery or `auto_lateral_ca`, a global GPU pre-pass builds the exact
    /// full-frame 4x4 pull-push reference pyramid and/or global lateral-CA
    /// shift so tile boundaries remain seam-free (calling `fill_tile` once per
    /// pre-pass in addition to the final pass).
    pub fn run_graph_bayer_f32_tiled_stream(
        &self,
        dims: (u32, u32),
        graph: &GpuGraph,
        config: GpuTileConfig,
        budget: &ResourceBudget,
        fill_tile: impl FnMut(GpuTileRect, &mut [f32]) -> ImgResult<()>,
        emit_tile: impl FnMut(GpuTileRect, &[[f32; 4]]) -> ImgResult<()>,
    ) -> ImgResult<(GpuTilePlan, GpuStageTelemetry)> {
        self.run_graph_tiled_stream_inner(
            (dims.0, dims.1, GpuImageFormat::BayerF32),
            graph,
            config,
            budget,
            fill_tile,
            emit_tile,
        )
    }

    /// Execute an `RgbaF32 -> RgbaF32` [`GpuGraph`] across halo-overlapped 2D
    /// tiles, reusing one set of GPU tile buffers and streaming padded input
    /// RGBA `f32` tiles from `fill_tile` and inner RGBA `f32` tiles to
    /// `emit_tile` with strictly bounded VRAM.
    pub fn run_graph_rgba_f32_tiled_stream(
        &self,
        dims: (u32, u32),
        graph: &GpuGraph,
        config: GpuTileConfig,
        budget: &ResourceBudget,
        fill_tile: impl FnMut(GpuTileRect, &mut [[f32; 4]]) -> ImgResult<()>,
        emit_tile: impl FnMut(GpuTileRect, &[[f32; 4]]) -> ImgResult<()>,
    ) -> ImgResult<(GpuTilePlan, GpuStageTelemetry)> {
        self.run_graph_tiled_stream_inner(
            (dims.0, dims.1, GpuImageFormat::RgbaF32),
            graph,
            config,
            budget,
            fill_tile,
            emit_tile,
        )
    }

    fn run_graph_tiled_stream_inner<T: bytemuck::Pod>(
        &self,
        spec: (u32, u32, GpuImageFormat),
        graph: &GpuGraph,
        config: GpuTileConfig,
        budget: &ResourceBudget,
        mut fill_tile: impl FnMut(GpuTileRect, &mut [T]) -> ImgResult<()>,
        mut emit_tile: impl FnMut(GpuTileRect, &[[f32; 4]]) -> ImgResult<()>,
    ) -> ImgResult<(GpuTilePlan, GpuStageTelemetry)> {
        let (internal, meta, global_pyr_layout) =
            self.plan_tiled_internal(spec, graph, config, budget)?;
        let plan = internal.plan;
        let (w, h, in_fmt) = spec;
        let input_is_rgba = in_fmt == GpuImageFormat::RgbaF32;
        let mut gpu_budget = self.effective_budget(budget);
        if let Some(cap) = config.max_tile_vram_bytes {
            gpu_budget.max_live_bytes = gpu_budget.max_live_bytes.min(cap);
        }

        self.warm_graph_pipelines(graph);
        if !input_is_rgba && (w < 2 || h < 2) {
            let _ = self.bayer_demosaic_pipeline();
        }

        let max_pad_px =
            usize::try_from(u64::from(plan.max_padded_w) * u64::from(plan.max_padded_h))
                .map_err(|_| ImgError::overflow("gpu_tile_pad_px_usize", None, None))?;
        let max_in_px =
            usize::try_from(u64::from(plan.inner_tile_w) * u64::from(plan.inner_tile_h))
                .map_err(|_| ImgError::overflow("gpu_tile_in_px_usize", None, None))?;
        let mut tile_in = try_alloc_host_filled(max_pad_px, T::zeroed(), budget)?;
        let mut tile_out = try_alloc_host_filled(max_in_px, [0.0f32; 4], budget)?;

        self.warm_graph_pipelines(graph);
        let ledger = GpuVramLedger::new();
        let t_alloc = Instant::now();
        let in_buf = self.alloc_buffer(
            &ledger,
            "libimg-tile-in",
            internal.in_bytes,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            &gpu_budget,
        )?;
        let slot_usage = storage_handle_usage(false);
        let ping = self.alloc_buffer(
            &ledger,
            "libimg-tile-ping",
            internal.slot_bytes,
            slot_usage,
            BufAllocOpts::STORAGE,
            &gpu_budget,
        )?;
        let pong = if internal.has_pong {
            Some(self.alloc_buffer(
                &ledger,
                "libimg-tile-pong",
                internal.slot_bytes,
                slot_usage,
                BufAllocOpts::STORAGE,
                &gpu_budget,
            )?)
        } else {
            None
        };
        let scratch_bufs = self.alloc_graph_scratch(&ledger, internal.scratch, &gpu_budget)?;
        let rb_buf = self.alloc_buffer(
            &ledger,
            "libimg-tile-rb",
            internal.rb_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            &gpu_budget,
        )?;
        let mut t_upload = t_alloc.elapsed();
        let mut t_shader = Duration::ZERO;
        let mut t_readback = Duration::ZERO;

        // Pre-pass A: global 4x4 pull-push reference pyramid for Guided highlight recovery.
        let mut global_guided_buf: Option<TrackedGpuBuffer> = None;
        let mut global_guided_dims: Option<(u32, u32)> = None;
        if let (true, Some(g_idx), Some(layout)) = (
            plan.has_guided_prepass,
            meta.guided_idx,
            global_pyr_layout.as_ref(),
        ) {
            let GpuGraphOp::HighlightRecover(ref gp) = graph.ops[g_idx] else {
                return Err(ImgError::malformed(
                    "internal guided op index mismatch",
                    None,
                ));
            };
            let cs = guided_clip_strength(gp);
            let l0 = layout.levels[0];
            let pyr_a = self.alloc_buffer(
                &ledger,
                "libimg-tile-guided-pyr-a",
                layout.even_bytes,
                wgpu::BufferUsages::STORAGE,
                BufAllocOpts::STORAGE,
                &gpu_budget,
            )?;
            let prefix = &graph.ops[..g_idx];
            for ty in 0..plan.tiles_y {
                for tx in 0..plan.tiles_x {
                    let (inner, pad) = tile_rects(&plan, tx, ty);
                    let pad_px = (pad.width as usize) * (pad.height as usize);
                    let t_up = Instant::now();
                    fill_tile(pad, &mut tile_in[..pad_px])?;
                    let bytes: &[u8] = bytemuck::cast_slice(&tile_in[..pad_px]);
                    self.queue.write_buffer(&in_buf.buffer, 0, bytes);
                    ledger.record_h2d(bytes.len() as u64);
                    let tctx = TileExecCtx {
                        is_tiled: true,
                        full_w: w,
                        full_h: h,
                        origin_x: pad.x,
                        origin_y: pad.y,
                        inner: [
                            inner.x,
                            inner.y,
                            inner.x + inner.width,
                            inner.y + inner.height,
                        ],
                        global_guided: None,
                        auto_ca_override: None,
                        final_roi: None,
                    };
                    let prepared = self.prepare_graph_ops_slice(
                        &ledger,
                        (pad.width, pad.height),
                        prefix,
                        tctx,
                        &gpu_budget,
                    )?;
                    let cw = inner.width.div_ceil(GUIDED_CELL);
                    let ch = inner.height.div_ceil(GUIDED_CELL);
                    let seed_ch = self.dispatch_2d_chunks(cw, ch);
                    let seed_u = self.upload_chunk_uniforms(
                        &ledger,
                        "libimg-tile-guided-seed-u",
                        &seed_ch,
                        &gpu_budget,
                        |ox, oy| {
                            encode_guided_uniform(
                                [cw, ch, pad.width, pad.height],
                                [ox, oy, 0, 0],
                                [
                                    inner.x - pad.x,
                                    inner.y - pad.y,
                                    inner.x / GUIDED_CELL,
                                    inner.y / GUIDED_CELL,
                                ],
                                [l0.w, l0.h, 0, 0],
                                cs,
                            )
                        },
                    )?;
                    t_upload += t_up.elapsed();

                    let t_sh = Instant::now();
                    let mut enc =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("libimg-tile-guided-seed-enc"),
                            });
                    let mut ts = TimestampCursor {
                        query_set: None,
                        pass_idx: 0,
                        total_passes: 0,
                    };
                    let slot = self.encode_graph_ops(
                        &mut enc,
                        &ledger,
                        GraphBuffers {
                            input: &in_buf.buffer,
                            input_is_rgba,
                            input_bytes: bytes.len() as u64,
                            ping: &ping.buffer,
                            pong: pong.as_ref().map(|b| &b.buffer),
                            mask_base: None,
                            scratch: scratch_bufs.as_refs(),
                            global_guided_grid: None,
                        },
                        &prepared,
                        &mut ts,
                    )?;
                    let active = resolve_slot(
                        slot,
                        &in_buf.buffer,
                        &ping.buffer,
                        pong.as_ref().map(|b| &b.buffer),
                    )?;
                    self.dispatch_convolve_chunks(
                        &mut enc,
                        &ledger,
                        (self.guided_highlight_pipeline(), "libimg-tile-guided-seed"),
                        (active, &pyr_a.buffer, active),
                        &seed_u,
                        &mut ts,
                    );
                    self.queue.submit(Some(enc.finish()));
                    self.poll_wait()?;
                    t_shader += t_sh.elapsed();
                }
            }
            if layout.count > 1 {
                let t_up = Instant::now();
                let pyr_b = self.alloc_buffer(
                    &ledger,
                    "libimg-tile-guided-pyr-b",
                    layout.odd_bytes,
                    wgpu::BufferUsages::STORAGE,
                    BufAllocOpts::STORAGE,
                    &gpu_budget,
                )?;
                let steps = self.prepare_guided_pull_push(&ledger, layout, cs, &gpu_budget)?;
                t_upload += t_up.elapsed();
                let t_sh = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("libimg-tile-guided-pp-enc"),
                    });
                let mut ts = TimestampCursor {
                    query_set: None,
                    pass_idx: 0,
                    total_passes: 0,
                };
                self.dispatch_guided_steps(
                    &mut enc,
                    &ledger,
                    &pyr_a.buffer,
                    Some(&pyr_b.buffer),
                    &steps,
                    &mut ts,
                )?;
                self.queue.submit(Some(enc.finish()));
                self.poll_wait()?;
                t_shader += t_sh.elapsed();
                drop(steps);
                drop(pyr_b);
            }
            global_guided_dims = Some((l0.w, l0.h));
            global_guided_buf = Some(pyr_a);
        }

        // Pre-pass B: global deterministic `auto_lateral_ca` accumulation across tiles.
        let mut auto_ca_override: Option<[f32; 2]> = None;
        if let (true, Some(ca_idx)) = (plan.has_auto_ca_prepass, meta.auto_ca_idx) {
            let ca_buf = scratch_bufs.ca.as_ref().ok_or_else(|| {
                ImgError::malformed("internal missing tiled CA scratch buffer", None)
            })?;
            let prefix = &graph.ops[..ca_idx];
            let mut acc_r = [0.0f64; 3];
            let mut acc_b = [0.0f64; 3];
            let mut inv_scale = 0.0f64;
            for ty in 0..plan.tiles_y {
                for tx in 0..plan.tiles_x {
                    let (inner, pad) = tile_rects(&plan, tx, ty);
                    let pad_px = (pad.width as usize) * (pad.height as usize);
                    let t_up = Instant::now();
                    fill_tile(pad, &mut tile_in[..pad_px])?;
                    let bytes: &[u8] = bytemuck::cast_slice(&tile_in[..pad_px]);
                    self.queue.write_buffer(&in_buf.buffer, 0, bytes);
                    ledger.record_h2d(bytes.len() as u64);
                    let inner_arr = [
                        inner.x,
                        inner.y,
                        inner.x + inner.width,
                        inner.y + inner.height,
                    ];
                    let tctx = TileExecCtx {
                        is_tiled: true,
                        full_w: w,
                        full_h: h,
                        origin_x: pad.x,
                        origin_y: pad.y,
                        inner: inner_arr,
                        global_guided: global_guided_dims,
                        auto_ca_override: None,
                        final_roi: None,
                    };
                    let prepared = self.prepare_graph_ops_slice(
                        &ledger,
                        (pad.width, pad.height),
                        prefix,
                        tctx,
                        &gpu_budget,
                    )?;
                    let est_bytes = encode_defringe_uniform(
                        [pad.width, pad.height, 0, 0],
                        [0; 4],
                        [w, h, pad.x, pad.y],
                        inner_arr,
                        [0.0; 4],
                    );
                    let est_u = vec![(
                        self.upload_uniform_bytes(
                            &ledger,
                            "libimg-tile-ca-est-u",
                            &est_bytes,
                            &gpu_budget,
                        )?,
                        1,
                        1,
                    )];
                    t_upload += t_up.elapsed();

                    let t_sh = Instant::now();
                    let mut enc =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("libimg-tile-ca-est-enc"),
                            });
                    let mut ts = TimestampCursor {
                        query_set: None,
                        pass_idx: 0,
                        total_passes: 0,
                    };
                    let slot = self.encode_graph_ops(
                        &mut enc,
                        &ledger,
                        GraphBuffers {
                            input: &in_buf.buffer,
                            input_is_rgba,
                            input_bytes: bytes.len() as u64,
                            ping: &ping.buffer,
                            pong: pong.as_ref().map(|b| &b.buffer),
                            mask_base: None,
                            scratch: scratch_bufs.as_refs(),
                            global_guided_grid: global_guided_buf.as_ref().map(|b| &b.buffer),
                        },
                        &prepared,
                        &mut ts,
                    )?;
                    let active = resolve_slot(
                        slot,
                        &in_buf.buffer,
                        &ping.buffer,
                        pong.as_ref().map(|b| &b.buffer),
                    )?;
                    self.dispatch_convolve_chunks(
                        &mut enc,
                        &ledger,
                        (self.defringe_pipeline(), "libimg-tile-ca-est"),
                        (active, &ca_buf.buffer, active),
                        &est_u,
                        &mut ts,
                    );
                    enc.copy_buffer_to_buffer(
                        &ca_buf.buffer,
                        0,
                        &rb_buf.buffer,
                        0,
                        DEFRINGE_CA_BUF_BYTES,
                    );
                    self.queue.submit(Some(enc.finish()));
                    self.poll_wait()?;
                    t_shader += t_sh.elapsed();

                    let t_rb = Instant::now();
                    let part = self.map_read_with(
                        &ledger,
                        &rb_buf.buffer,
                        DEFRINGE_CA_BUF_BYTES,
                        DEFRINGE_CA_BUF_BYTES as usize,
                        |raw| {
                            let mut vals = [0.0f32; 12];
                            bytemuck::cast_slice_mut(&mut vals).copy_from_slice(raw);
                            Ok(vals)
                        },
                    )?;
                    t_readback += t_rb.elapsed();
                    acc_r[0] += f64::from(part[4]);
                    acc_r[1] += f64::from(part[5]);
                    acc_r[2] += f64::from(part[6]);
                    inv_scale = f64::from(part[7]);
                    acc_b[0] += f64::from(part[8]);
                    acc_b[1] += f64::from(part[9]);
                    acc_b[2] += f64::from(part[10]);
                }
            }
            auto_ca_override = Some([
                finish_auto_ca_f64(acc_r[0], acc_r[1], acc_r[2], inv_scale),
                finish_auto_ca_f64(acc_b[0], acc_b[1], acc_b[2], inv_scale),
            ]);
        }

        // Final pass: execute full graph per padded tile and read back only the inner rect.
        let is_multi = !plan.is_single_tile();
        let origin_invariant = graph_is_tile_origin_invariant(&graph.ops);
        let mut shared_aux = CachedOpBuffers::default();
        type TilePrepKey = (u32, u32, Option<[u32; 4]>);
        let mut last_prepared: Option<(TilePrepKey, Vec<PreparedGraphOp>)> = None;
        for ty in 0..plan.tiles_y {
            for tx in 0..plan.tiles_x {
                let (inner, pad) = tile_rects(&plan, tx, ty);
                let pad_px = (pad.width as usize) * (pad.height as usize);
                let in_px = (inner.width as usize) * (inner.height as usize);
                let t_up = Instant::now();
                fill_tile(pad, &mut tile_in[..pad_px])?;
                let bytes: &[u8] = bytemuck::cast_slice(&tile_in[..pad_px]);
                self.queue.write_buffer(&in_buf.buffer, 0, bytes);
                ledger.record_h2d(bytes.len() as u64);
                let final_roi = (is_multi
                    && (pad.width != inner.width || pad.height != inner.height))
                    .then_some([inner.x - pad.x, inner.y - pad.y, inner.width, inner.height]);
                let prep_key = (pad.width, pad.height, final_roi);
                let reuse_prepared =
                    origin_invariant && last_prepared.as_ref().is_some_and(|(k, _)| *k == prep_key);
                if !reuse_prepared {
                    // Drop prior tile uniforms before allocating the next tile's
                    // so two sets are never live simultaneously under tight VRAM caps.
                    drop(last_prepared.take());
                    let tctx = TileExecCtx {
                        is_tiled: is_multi,
                        full_w: w,
                        full_h: h,
                        origin_x: pad.x,
                        origin_y: pad.y,
                        inner: [
                            inner.x,
                            inner.y,
                            inner.x + inner.width,
                            inner.y + inner.height,
                        ],
                        global_guided: global_guided_dims,
                        auto_ca_override,
                        final_roi,
                    };
                    let built = self.prepare_graph_ops_slice_cached(
                        &ledger,
                        (pad.width, pad.height),
                        &graph.ops,
                        tctx,
                        &gpu_budget,
                        Some(&mut shared_aux),
                    )?;
                    last_prepared = Some((prep_key, built));
                }
                let Some((_, ref prepared)) = last_prepared else {
                    return Err(ImgError::malformed(
                        "internal GpuGraph missing prepared tile ops",
                        None,
                    ));
                };
                t_upload += t_up.elapsed();

                let t_sh = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("libimg-tile-exec-enc"),
                    });
                let mut ts = TimestampCursor {
                    query_set: None,
                    pass_idx: 0,
                    total_passes: 0,
                };
                let slot = self.encode_graph_ops(
                    &mut enc,
                    &ledger,
                    GraphBuffers {
                        input: &in_buf.buffer,
                        input_is_rgba,
                        input_bytes: bytes.len() as u64,
                        ping: &ping.buffer,
                        pong: pong.as_ref().map(|b| &b.buffer),
                        mask_base: None,
                        scratch: scratch_bufs.as_refs(),
                        global_guided_grid: global_guided_buf.as_ref().map(|b| &b.buffer),
                    },
                    prepared,
                    &mut ts,
                )?;
                let active = resolve_slot(
                    slot,
                    &in_buf.buffer,
                    &ping.buffer,
                    pong.as_ref().map(|b| &b.buffer),
                )?;
                let off_x = u64::from(inner.x - pad.x);
                let off_y = u64::from(inner.y - pad.y);
                let row_bytes = u64::from(inner.width) * 16;
                let src_stride = u64::from(pad.width) * 16;
                let inner_bytes = (in_px as u64) * 16;
                let compacted = final_roi.is_some()
                    && prepared
                        .last()
                        .is_some_and(PreparedGraphOp::supports_compact_roi);
                if compacted {
                    enc.copy_buffer_to_buffer(active, 0, &rb_buf.buffer, 0, inner_bytes);
                } else if pad.width == inner.width && off_x == 0 {
                    enc.copy_buffer_to_buffer(
                        active,
                        off_y * src_stride,
                        &rb_buf.buffer,
                        0,
                        inner_bytes,
                    );
                } else {
                    for ry in 0..u64::from(inner.height) {
                        enc.copy_buffer_to_buffer(
                            active,
                            (off_y + ry) * src_stride + off_x * 16,
                            &rb_buf.buffer,
                            ry * row_bytes,
                            row_bytes,
                        );
                    }
                }
                self.queue.submit(Some(enc.finish()));
                let (r_tx, r_rx) = mpsc::channel();
                rb_buf
                    .buffer
                    .slice(..inner_bytes)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        let _ = r_tx.send(res);
                    });
                if let Err(err) = self.poll_wait() {
                    rb_buf.buffer.unmap();
                    return Err(err);
                }
                t_shader += t_sh.elapsed();

                let t_rb = Instant::now();
                if let Err(err) = recv_map_result(&r_rx, "tile readback map_async") {
                    rb_buf.buffer.unmap();
                    return Err(err);
                }
                let out_slice = &mut tile_out[..in_px];
                let view = match rb_buf.buffer.slice(..inner_bytes).get_mapped_range() {
                    Ok(v) => v,
                    Err(err) => {
                        rb_buf.buffer.unmap();
                        return Err(ImgError::unsupported(
                            format!("wgpu get_mapped_range failed: {err}"),
                            None,
                        ));
                    }
                };
                bytemuck::cast_slice_mut(out_slice).copy_from_slice(&view[..inner_bytes as usize]);
                drop(view);
                rb_buf.buffer.unmap();
                ledger.record_d2h(inner_bytes);
                t_readback += t_rb.elapsed();
                emit_tile(inner, out_slice)?;
            }
        }

        drop(last_prepared);
        drop(shared_aux);
        drop(global_guided_buf);
        drop(rb_buf);
        drop(scratch_bufs);
        drop(pong);
        drop(ping);
        drop(in_buf);
        let transfer = ledger.snapshot();
        Ok((
            plan,
            GpuStageTelemetry {
                t_upload_ns: elapsed_ns_nonzero(t_upload),
                t_shader_ns: elapsed_ns_nonzero(t_shader),
                t_gpu_ns: None,
                t_readback_ns: elapsed_ns_nonzero(t_readback),
                used_timestamp_query: false,
                used_zero_copy: false,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        ))
    }

    /// Execute a `BayerF32 -> RgbaF32` [`GpuGraph`] over a full-frame
    /// normalized CFA `f32` slice using halo-overlapped 2D tiling, assembling
    /// and returning the full RGBA `f32` output under `budget` (accounting for
    /// the host output buffer alongside tile GPU VRAM and host tile scratch).
    pub fn run_graph_bayer_f32_tiled(
        &self,
        dims: (u32, u32),
        src_cfa: &[f32],
        graph: &GpuGraph,
        config: GpuTileConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuTiledOutput> {
        budget.validate()?;
        let (w, h) = dims;
        let px = check_gpu_frame_dims(w, h, budget)?;
        if src_cfa.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "run_graph_bayer_f32_tiled sample count mismatch",
                None,
                px,
                src_cfa.len() as u64,
            ));
        }
        let out_bytes = checked_rgba_f32_bytes(px)?;
        budget.check_alloc_bytes(out_bytes)?;
        let rem_live = budget.max_live_bytes.saturating_sub(out_bytes);
        let rem_total = budget.max_total_bytes.saturating_sub(out_bytes);
        if rem_live == 0 {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                out_bytes.saturating_add(1),
            ));
        }
        if rem_total == 0 {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                budget.max_total_bytes,
                out_bytes.saturating_add(1),
            ));
        }
        let mut tile_budget = budget.clone();
        tile_budget.max_live_bytes = rem_live;
        tile_budget.max_total_bytes = rem_total;
        // Validate the tile plan before allocating the full-frame host output buffer.
        let _ = self.plan_tiled_internal(
            (w, h, GpuImageFormat::BayerF32),
            graph,
            config,
            &tile_budget,
        )?;
        let px_usize = usize::try_from(px)
            .map_err(|_| ImgError::overflow("gpu_tiled_out_px_usize", Some(px), None))?;
        let mut pixels = try_alloc_host_filled(px_usize, [0.0f32; 4], budget)?;
        let w0 = w as usize;
        let (plan, telemetry) = self.run_graph_bayer_f32_tiled_stream(
            dims,
            graph,
            config,
            &tile_budget,
            |pad, dst| {
                let pw = pad.width as usize;
                let px0 = pad.x as usize;
                for ry in 0..pad.height as usize {
                    let sy = pad.y as usize + ry;
                    dst[ry * pw..(ry + 1) * pw]
                        .copy_from_slice(&src_cfa[sy * w0 + px0..sy * w0 + px0 + pw]);
                }
                Ok(())
            },
            |inner, src| {
                let iw = inner.width as usize;
                let ix0 = inner.x as usize;
                for ry in 0..inner.height as usize {
                    let dy = inner.y as usize + ry;
                    pixels[dy * w0 + ix0..dy * w0 + ix0 + iw]
                        .copy_from_slice(&src[ry * iw..(ry + 1) * iw]);
                }
                Ok(())
            },
        )?;
        Ok(GpuTiledOutput {
            width: w,
            height: h,
            pixels,
            plan,
            telemetry,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
const CUBE_LUT_UNIFORM_BYTES: u64 = 64;
#[cfg(not(target_arch = "wasm32"))]
const SOFTPROOF_UNIFORM_BYTES: u64 = 112;
const SHARPEN_UNIFORM_BYTES: u64 = 48;

/// Maximum Gaussian `sigma` accepted by [`GpuSharpenParams`] (note
/// [`libimg_ops::spatial::gaussian_kernel_1d`] clamps kernel radius to `1..=64`).
pub const MAX_GPU_SHARPEN_SIGMA: f32 = 64.0;
/// Maximum absolute `amount` accepted by [`GpuSharpenParams`].
pub const MAX_GPU_SHARPEN_AMOUNT: f32 = 16.0;

/// Parameters for GPU 1D/3D Adobe `.cube` LUT evaluation
/// ([`GpuGraphOp::CubeLut`], non-`wasm32` only).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq)]
pub struct GpuCubeLutParams {
    /// Validated 1D or 3D `.cube` LUT (shared via `Arc` for cheap graph cloning).
    pub lut: Arc<CubeLut>,
    /// Interpolation mode, working color encoding, and blend strength.
    pub options: LutApplyOptions,
}

#[cfg(not(target_arch = "wasm32"))]
impl GpuCubeLutParams {
    /// Wrap an owned [`CubeLut`] and [`LutApplyOptions`].
    pub fn new(lut: CubeLut, options: LutApplyOptions) -> Self {
        Self {
            lut: Arc::new(lut),
            options,
        }
    }

    /// Wrap a shared [`Arc<CubeLut>`] and [`LutApplyOptions`].
    pub fn from_arc(lut: Arc<CubeLut>, options: LutApplyOptions) -> Self {
        Self { lut, options }
    }

    /// Validate LUT options and dimensions.
    pub fn validate(&self) -> ImgResult<()> {
        self.options.validate()?;
        if self.lut.size() < 2 || self.lut.entries().is_empty() {
            return Err(ImgError::malformed(
                "GpuCubeLutParams requires a non-empty CubeLut with size >= 2",
                None,
            ));
        }
        Ok(())
    }
}

/// Parameters for exact GPU ICC v2/v4 soft-proofing
/// ([`GpuGraphOp::SoftProof`], [`WgpuBackend::soft_proof_rgba_f32`],
/// [`WgpuBackend::soft_proof_rgba_f32_tiled`]; non-`wasm32` only).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq)]
pub struct GpuSoftProofParams {
    /// Flattened, validated ICC soft-proofing program exported from
    /// [`SoftProofTransform::export_program`].
    pub program: Arc<SoftProofProgram>,
    /// Treat input/output `RGBA_F32` as premultiplied alpha.
    pub premultiplied: bool,
    /// Optional straight-alpha `[r, g, b, opacity]` warning overlay blended
    /// onto out-of-gamut pixels before re-premultiplication (each component in
    /// `0.0..=1.0`).
    pub overlay: Option<[f32; 4]>,
    /// When `true`, [`WgpuBackend::soft_proof_rgba_f32`] and
    /// [`WgpuBackend::soft_proof_rgba_f32_tiled`] also populate
    /// [`GpuSoftProofOutput::delta_e`] with per-pixel CIE76 `ΔE*ab`.
    pub emit_delta_e: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl GpuSoftProofParams {
    /// Export `transform` into a [`SoftProofProgram`] under `budget` with
    /// straight alpha, no overlay, and `emit_delta_e = false`.
    pub fn from_transform(
        transform: &SoftProofTransform,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let program = transform.export_program(budget)?;
        Ok(Self {
            program: Arc::new(program),
            premultiplied: false,
            overlay: None,
            emit_delta_e: false,
        })
    }

    /// Validate program version, captured [`libimg_ops::SoftProofOptions`], and
    /// optional out-of-gamut overlay color.
    pub fn validate(&self) -> ImgResult<()> {
        if self.program.words().first().copied() != Some(SOFTPROOF_PROGRAM_VERSION) {
            return Err(ImgError::malformed(
                "GpuSoftProofParams has unsupported SoftProofProgram version",
                None,
            ));
        }
        self.program.options().validate()?;
        if let Some(ov) = self.overlay
            && ov
                .iter()
                .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        {
            return Err(ImgError::malformed(
                "GpuSoftProofParams.overlay components must be finite in 0..=1",
                None,
            ));
        }
        Ok(())
    }
}

/// Output of [`WgpuBackend::soft_proof_rgba_f32`] and
/// [`WgpuBackend::soft_proof_rgba_f32_tiled`] (non-`wasm32` only).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct GpuSoftProofOutput {
    pub width: u32,
    pub height: u32,
    /// Soft-proofed `RGBA_F32` pixels (with optional out-of-gamut overlay applied).
    pub pixels: Vec<[f32; 4]>,
    /// Out-of-gamut mask (`0`/`255` when `emit_mask` is `true`) and CIE76
    /// `ΔE*ab` summary telemetry matching [`SoftProofTransform::apply_rgba_f32`].
    pub report: SoftProofReport,
    /// Per-pixel CIE76 `ΔE*ab` gamut round-trip error, or empty when
    /// [`GpuSoftProofParams::emit_delta_e`] is `false`.
    pub delta_e: Vec<f32>,
    /// Executed 2D tile plan (`halo == 0`).
    pub plan: GpuTilePlan,
    /// Upload/shader/readback timing and VRAM transfer telemetry.
    pub telemetry: GpuStageTelemetry,
}

/// Sharpening / local-contrast mode for [`GpuSharpenParams`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuSharpenMode {
    /// Luminance-only, soft-thresholded, halo-limited output sharpening on
    /// `[0, 1]`-sanitized RGB, matching `libimg_ops::sharpen_for_output_rgba_f32`.
    OutputLuma,
    /// Per-channel RGB unsharp mask (`orig + amount * (orig - blur)` when
    /// `|orig - blur| >= threshold`), matching `libimg_ir::unsharp` when
    /// `halo_limit` is `None`, `clamp_output` is `false`, and `border` is
    /// [`BorderMode::Clamp`].
    UnsharpMask,
    /// Midtone-weighted, soft-thresholded, halo-limited luminance local contrast
    /// on `[0, 1]`-sanitized RGB: multiplies `amount` by `4 * Y * (1 - Y)`
    /// (peaking at `1.0` for `Y = 0.5`, vanishing at `0` and `1`), supporting
    /// negative `amount` for softening and positive `amount` for punch.
    Clarity,
}

/// Parameters for two-pass `var<workgroup>`-tiled separable Gaussian sharpening
/// and clarity ([`GpuGraphOp::Sharpen`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuSharpenParams {
    pub mode: GpuSharpenMode,
    /// Gaussian standard deviation in pixels (`0.0..=MAX_GPU_SHARPEN_SIGMA`).
    pub sigma: f32,
    /// Sharpening strength (`0.0..=MAX_GPU_SHARPEN_AMOUNT` for `OutputLuma`;
    /// `-MAX_GPU_SHARPEN_AMOUNT..=MAX_GPU_SHARPEN_AMOUNT` for `UnsharpMask`
    /// and `Clarity`).
    pub amount: f32,
    /// Difference threshold suppressing flat-area noise (`>= 0.0`; `<= 1.0` for
    /// `OutputLuma` and `Clarity`).
    pub threshold: f32,
    /// Optional cap on `|delta|` (`>= 0.0`; `<= 1.0` for `OutputLuma` and `Clarity`).
    pub halo_limit: Option<f32>,
    /// Border handling mode for the separable Gaussian blur.
    pub border: BorderMode,
    /// Clamp RGB output to `[0, 1]` (always active for `OutputLuma`/`Clarity`).
    pub clamp_output: bool,
}

impl GpuSharpenParams {
    /// Construct [`GpuSharpenMode::OutputLuma`] parameters matching
    /// `libimg_ops::sharpen_for_output_rgba_f32` (non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_output_sharpen(options: &OutputSharpenOptions) -> ImgResult<Self> {
        options.validate()?;
        let (sigma, amount) = options.resolved_kernel_params();
        let p = Self {
            mode: GpuSharpenMode::OutputLuma,
            sigma,
            amount,
            threshold: options.threshold,
            halo_limit: Some(options.halo_limit),
            border: BorderMode::Clamp,
            clamp_output: true,
        };
        p.validate()?;
        Ok(p)
    }

    /// Construct [`GpuSharpenMode::UnsharpMask`] parameters matching
    /// `libimg_ir::unsharp` (`BorderMode::Clamp`, no halo cap, unclamped).
    pub fn unsharp_mask(sigma: f32, amount: f32, threshold: f32) -> ImgResult<Self> {
        let p = Self {
            mode: GpuSharpenMode::UnsharpMask,
            sigma,
            amount,
            threshold,
            halo_limit: None,
            border: BorderMode::Clamp,
            clamp_output: false,
        };
        p.validate()?;
        Ok(p)
    }

    /// Construct [`GpuSharpenMode::Clarity`] parameters with zero threshold,
    /// [`BorderMode::Clamp`], and `[0, 1]` clamping.
    pub fn clarity(sigma: f32, amount: f32, halo_limit: f32) -> ImgResult<Self> {
        let p = Self {
            mode: GpuSharpenMode::Clarity,
            sigma,
            amount,
            threshold: 0.0,
            halo_limit: Some(halo_limit),
            border: BorderMode::Clamp,
            clamp_output: true,
        };
        p.validate()?;
        Ok(p)
    }

    /// Validate all parameter ranges and finiteness.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.sigma.is_finite() || !(0.0..=MAX_GPU_SHARPEN_SIGMA).contains(&self.sigma) {
            return Err(ImgError::malformed(
                format!(
                    "GpuSharpenParams.sigma must be finite in 0..={MAX_GPU_SHARPEN_SIGMA}, got {}",
                    self.sigma
                ),
                None,
            ));
        }
        let min_amt = if self.mode == GpuSharpenMode::OutputLuma {
            0.0
        } else {
            -MAX_GPU_SHARPEN_AMOUNT
        };
        if !self.amount.is_finite() || !(min_amt..=MAX_GPU_SHARPEN_AMOUNT).contains(&self.amount) {
            return Err(ImgError::malformed(
                format!(
                    "GpuSharpenParams.amount must be finite in {min_amt}..={MAX_GPU_SHARPEN_AMOUNT}, got {}",
                    self.amount
                ),
                None,
            ));
        }
        let unit_mode = self.mode != GpuSharpenMode::UnsharpMask;
        if !self.threshold.is_finite()
            || self.threshold < 0.0
            || (unit_mode && self.threshold > 1.0)
        {
            return Err(ImgError::malformed(
                "GpuSharpenParams.threshold is out of range",
                None,
            ));
        }
        if let Some(h) = self.halo_limit
            && (!h.is_finite() || h < 0.0 || (unit_mode && h > 1.0))
        {
            return Err(ImgError::malformed(
                "GpuSharpenParams.halo_limit is out of range",
                None,
            ));
        }
        Ok(())
    }

    /// Required 1D Gaussian halo radius in pixels (`0` when `sigma == 0` or
    /// `amount == 0`).
    #[inline]
    pub fn halo_radius(&self) -> u32 {
        if !self.sigma.is_finite() || self.sigma <= 0.0 || self.amount == 0.0 {
            return 0;
        }
        let denom = 2.0 * self.sigma * self.sigma;
        if !denom.is_finite() || denom <= 0.0 {
            return 0;
        }
        (self.sigma * 3.0).ceil().clamp(1.0, 64.0) as u32
    }

    fn kernel_weights(&self) -> Vec<f32> {
        if self.halo_radius() == 0 {
            vec![1.0]
        } else {
            libimg_ops::spatial::gaussian_kernel_1d(self.sigma)
        }
    }
}

fn subtract_host_budget(budget: &ResourceBudget, host_bytes: u64) -> ImgResult<ResourceBudget> {
    budget.check_alloc_bytes(host_bytes)?;
    let rem_live = budget.max_live_bytes.saturating_sub(host_bytes);
    let rem_total = budget.max_total_bytes.saturating_sub(host_bytes);
    if rem_live == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            host_bytes.saturating_add(1),
        ));
    }
    if rem_total == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TotalBytes,
            budget.max_total_bytes,
            host_bytes.saturating_add(1),
        ));
    }
    let mut sub = budget.clone();
    sub.max_live_bytes = rem_live;
    sub.max_total_bytes = rem_total;
    Ok(sub)
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_cube_lut_uniform(
    params: &GpuCubeLutParams,
    dims: (u32, u32),
    ox: u32,
    oy: u32,
) -> [u8; 64] {
    let dmin = params.lut.domain_min();
    let dmax = params.lut.domain_max();
    let unit = dmin == [0.0; 3] && dmax == [1.0; 3];
    let flags = u32::from(params.lut.kind() == CubeLutKind::ThreeD)
        | (u32::from(params.options.interpolation == ClutInterpolation::Trilinear) << 1)
        | (u32::from(params.options.color_space == LutColorSpace::Srgb) << 2)
        | (u32::from(unit) << 3);
    let mut buf = [0u8; 64];
    write_vec4_u32(
        &mut buf,
        0,
        [dims.0, dims.1, params.lut.size() as u32, flags],
    );
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_f32(
        &mut buf,
        32,
        [dmin[0], dmin[1], dmin[2], params.options.strength],
    );
    write_vec4_f32(&mut buf, 48, [dmax[0], dmax[1], dmax[2], 0.0]);
    buf
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_softproof_uniform(
    params: &GpuSoftProofParams,
    dims: (u32, u32),
    write_diag: bool,
    ox: u32,
    oy: u32,
) -> [u8; 112] {
    let prog = &*params.program;
    let st = prog.stage_offsets();
    let src_abs = prog.src_to_proof_abs();
    let bpc = prog.bpc();
    let disp_scale = prog.proof_to_disp_scale();
    let flags = u32::from(params.premultiplied)
        | (u32::from(src_abs.is_some()) << 1)
        | (u32::from(bpc.is_some()) << 2)
        | (u32::from(disp_scale.is_some()) << 3)
        | (u32::from(prog.disp_is_gray()) << 4)
        | (u32::from(params.overlay.is_some()) << 5)
        | (u32::from(write_diag) << 6);
    let sa = src_abs.unwrap_or([1.0, 1.0, 1.0]);
    let (bpc_s, bpc_o) = bpc.unwrap_or((1.0, [0.0, 0.0, 0.0]));
    let ds = disp_scale.unwrap_or([1.0, 1.0, 1.0]);
    let ov = params.overlay.unwrap_or([0.0, 0.0, 0.0, 0.0]);
    let mut buf = [0u8; 112];
    write_vec4_u32(&mut buf, 0, [dims.0, dims.1, flags, st[4]]);
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_u32(&mut buf, 32, [st[0], st[1], st[2], st[3]]);
    write_vec4_f32(
        &mut buf,
        48,
        [sa[0], sa[1], sa[2], prog.options().gamut_delta_e_threshold],
    );
    write_vec4_f32(&mut buf, 64, [bpc_o[0], bpc_o[1], bpc_o[2], bpc_s]);
    write_vec4_f32(
        &mut buf,
        80,
        [ds[0], ds[1], ds[2], prog.proof_black_point_y()],
    );
    write_vec4_f32(&mut buf, 96, ov);
    buf
}

fn encode_sharpen_uniform(
    params: &GpuSharpenParams,
    dims: (u32, u32),
    radius: u32,
    is_vert: bool,
    ox: u32,
    oy: u32,
) -> [u8; 48] {
    let mode = match params.mode {
        GpuSharpenMode::OutputLuma => 0u32,
        GpuSharpenMode::UnsharpMask => 1u32,
        GpuSharpenMode::Clarity => 2u32,
    };
    let flags = mode
        | (u32::from(is_vert) << 2)
        | (border_mode_code(params.border) << 3)
        | (u32::from(params.halo_limit.is_some()) << 5)
        | (u32::from(params.clamp_output) << 6);
    let mut buf = [0u8; 48];
    write_vec4_u32(&mut buf, 0, [dims.0, dims.1, radius, flags]);
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_f32(
        &mut buf,
        32,
        [
            params.amount,
            params.threshold,
            params.halo_limit.unwrap_or(0.0),
            0.0,
        ],
    );
    buf
}

impl WgpuBackend {
    /// Execute an `RgbaF32 -> RgbaF32` [`GpuGraph`] over a full-frame RGBA
    /// `f32` slice using halo-overlapped 2D tiling, assembling and returning
    /// the full RGBA `f32` output under `budget` (accounting for the host
    /// output buffer alongside tile GPU VRAM and host tile scratch).
    pub fn run_graph_rgba_f32_tiled(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        graph: &GpuGraph,
        config: GpuTileConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuTiledOutput> {
        budget.validate()?;
        let (w, h) = dims;
        let px = check_gpu_frame_dims(w, h, budget)?;
        if src.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "run_graph_rgba_f32_tiled pixel count mismatch",
                None,
                px,
                src.len() as u64,
            ));
        }
        let out_bytes = checked_rgba_f32_bytes(px)?;
        let tile_budget = subtract_host_budget(budget, out_bytes)?;
        let _ =
            self.plan_tiled_internal((w, h, GpuImageFormat::RgbaF32), graph, config, &tile_budget)?;
        let px_usize = usize::try_from(px)
            .map_err(|_| ImgError::overflow("gpu_tiled_out_px_usize", Some(px), None))?;
        let mut pixels = try_alloc_host_filled(px_usize, [0.0f32; 4], budget)?;
        let w0 = w as usize;
        let (plan, telemetry) = self.run_graph_rgba_f32_tiled_stream(
            dims,
            graph,
            config,
            &tile_budget,
            |pad, dst| {
                let pw = pad.width as usize;
                let px0 = pad.x as usize;
                for ry in 0..pad.height as usize {
                    let sy = pad.y as usize + ry;
                    dst[ry * pw..(ry + 1) * pw]
                        .copy_from_slice(&src[sy * w0 + px0..sy * w0 + px0 + pw]);
                }
                Ok(())
            },
            |inner, tile| {
                let iw = inner.width as usize;
                let ix0 = inner.x as usize;
                for ry in 0..inner.height as usize {
                    let dy = inner.y as usize + ry;
                    pixels[dy * w0 + ix0..dy * w0 + ix0 + iw]
                        .copy_from_slice(&tile[ry * iw..(ry + 1) * iw]);
                }
                Ok(())
            },
        )?;
        Ok(GpuTiledOutput {
            width: w,
            height: h,
            pixels,
            plan,
            telemetry,
        })
    }

    /// Apply a 1D or 3D `.cube` LUT to an `RGBA_F32` image on the GPU in a
    /// single `GpuGraph` submission (non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_cube_lut_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        params: GpuCubeLutParams,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        let mut graph = GpuGraph::new();
        graph.cube_lut(params);
        self.run_graph_rgba_f32(dims.0, dims.1, src, &graph, budget)
    }

    /// Run halo-overlapped 2D-tiled GPU sharpening / unsharp mask / clarity
    /// over an `RGBA_F32` image with bounded VRAM and zero tile seams.
    pub fn sharpen_rgba_f32_tiled(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        params: GpuSharpenParams,
        config: GpuTileConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuTiledOutput> {
        let mut graph = GpuGraph::new();
        graph.sharpen(params);
        self.run_graph_rgba_f32_tiled(dims, src, &graph, config, budget)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn prepare_cube_lut(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuCubeLutParams,
        cached: Option<Arc<TrackedGpuBuffer>>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Arc<TrackedGpuBuffer>, ChunkUniforms)> {
        params.validate()?;
        let lut_buf = match cached {
            Some(buf) => buf,
            None => Arc::new(self.upload_storage_bytes(
                ledger,
                "libimg-graph-cube-lut",
                bytemuck::cast_slice(params.lut.entries()),
                wgpu::BufferUsages::empty(),
                budget,
            )?),
        };
        let chunks = self.dispatch_2d_chunks(dims.0, dims.1);
        let chunk_uniforms = self.upload_chunk_uniforms(
            ledger,
            "libimg-graph-cube-lut-u",
            &chunks,
            budget,
            |ox, oy| encode_cube_lut_uniform(params, dims, ox, oy),
        )?;
        Ok((lut_buf, chunk_uniforms))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn prepare_soft_proof(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuSoftProofParams,
        cached: Option<(Arc<TrackedGpuBuffer>, Arc<TrackedGpuBuffer>)>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Arc<TrackedGpuBuffer>, Arc<TrackedGpuBuffer>, ChunkUniforms)> {
        params.validate()?;
        let (prog_buf, diag_dummy) = match cached {
            Some(pair) => pair,
            None => {
                let prog = Arc::new(self.upload_storage_bytes(
                    ledger,
                    "libimg-graph-softproof-prog",
                    bytemuck::cast_slice(params.program.words()),
                    wgpu::BufferUsages::empty(),
                    budget,
                )?);
                let diag = Arc::new(self.alloc_buffer(
                    ledger,
                    "libimg-graph-softproof-diag-dummy",
                    COPY_ALIGN,
                    wgpu::BufferUsages::STORAGE,
                    BufAllocOpts::STORAGE,
                    budget,
                )?);
                (prog, diag)
            }
        };
        let chunks = self.dispatch_2d_chunks(dims.0, dims.1);
        let chunk_uniforms = self.upload_chunk_uniforms(
            ledger,
            "libimg-graph-softproof-u",
            &chunks,
            budget,
            |ox, oy| encode_softproof_uniform(params, dims, false, ox, oy),
        )?;
        Ok((prog_buf, diag_dummy, chunk_uniforms))
    }

    fn prepare_sharpen(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuSharpenParams,
        cached: Option<Arc<TrackedGpuBuffer>>,
        budget: &ResourceBudget,
    ) -> ImgResult<(Arc<TrackedGpuBuffer>, ChunkUniforms, ChunkUniforms)> {
        params.validate()?;
        let (radius, wbuf) = match cached {
            Some(buf) => (params.halo_radius(), buf),
            None => {
                let weights = params.kernel_weights();
                let radius = validate_convolve_weights(&weights)?;
                let buf = Arc::new(self.upload_storage_bytes(
                    ledger,
                    "libimg-graph-sharpen-w",
                    bytemuck::cast_slice(&weights),
                    wgpu::BufferUsages::empty(),
                    budget,
                )?);
                (radius, buf)
            }
        };
        let chunks = self.dispatch_2d_chunks(dims.0, dims.1);
        let h_chunks = self.upload_chunk_uniforms(
            ledger,
            "libimg-graph-sharpen-hu",
            &chunks,
            budget,
            |ox, oy| encode_sharpen_uniform(params, dims, radius, false, ox, oy),
        )?;
        let v_chunks = self.upload_chunk_uniforms(
            ledger,
            "libimg-graph-sharpen-vu",
            &chunks,
            budget,
            |ox, oy| encode_sharpen_uniform(params, dims, radius, true, ox, oy),
        )?;
        Ok((wbuf, h_chunks, v_chunks))
    }

    fn prepare_fused_pointwise(
        &self,
        ledger: &Arc<GpuVramLedger>,
        geom: (u32, u32, [u32; 4]),
        stages: &[GpuGraphOp],
        cached: Option<CachedMegaBuf>,
        budget: &ResourceBudget,
    ) -> ImgResult<(CachedMegaBuf, ChunkUniforms)> {
        let (w, h, roi) = geom;
        let mega = match cached {
            Some(m) => m,
            None => {
                let (words, stage_count, table_off) = pack_mega_stages(&[], stages, budget)?;
                let buf = Arc::new(self.upload_storage_bytes(
                    ledger,
                    "libimg-graph-mega-data",
                    bytemuck::cast_slice(&words),
                    wgpu::BufferUsages::empty(),
                    budget,
                )?);
                CachedMegaBuf {
                    buf,
                    stage_count,
                    table_off,
                }
            }
        };
        let chunks = self.dispatch_2d_chunks_for_wg(roi[2], roi[3], self.pointwise_wg);
        let meta = (mega.stage_count, mega.table_off);
        let chunk_uniforms = self.upload_chunk_uniforms(
            ledger,
            "libimg-graph-mega-u",
            &chunks,
            budget,
            |ox, oy| encode_rgba_mega_uniform((w, h), meta, (ox, oy), roi),
        )?;
        Ok((mega, chunk_uniforms))
    }

    fn prepare_fused_sharpen(
        &self,
        ledger: &Arc<GpuVramLedger>,
        geom: (u32, u32, [u32; 4]),
        ops: &[GpuGraphOp],
        cached: Option<CachedMegaBuf>,
        budget: &ResourceBudget,
    ) -> ImgResult<(CachedMegaBuf, ChunkUniforms, ChunkUniforms)> {
        let Some((GpuGraphOp::Sharpen(params), stages)) = ops.split_first() else {
            return Err(ImgError::malformed(
                "internal GpuGraph fused sharpen segment mismatch",
                None,
            ));
        };
        params.validate()?;
        let (w, h, roi) = geom;
        let (radius, mega) = match cached {
            Some(m) => (params.halo_radius(), m),
            None => {
                let weights = params.kernel_weights();
                let radius = validate_convolve_weights(&weights)?;
                let (words, stage_count, table_off) = pack_mega_stages(&weights, stages, budget)?;
                let buf = Arc::new(self.upload_storage_bytes(
                    ledger,
                    "libimg-graph-sharpen-mega-data",
                    bytemuck::cast_slice(&words),
                    wgpu::BufferUsages::empty(),
                    budget,
                )?);
                (
                    radius,
                    CachedMegaBuf {
                        buf,
                        stage_count,
                        table_off,
                    },
                )
            }
        };
        let h_grid = self.dispatch_2d_chunks(w, h);
        let h_chunks = self.upload_chunk_uniforms(
            ledger,
            "libimg-graph-sharpen-mega-hu",
            &h_grid,
            budget,
            |ox, oy| encode_sharpen_uniform(params, (w, h), radius, false, ox, oy),
        )?;
        let v_grid = self.dispatch_2d_chunks(roi[2], roi[3]);
        let meta = (mega.stage_count, mega.table_off);
        let v_chunks = self.upload_chunk_uniforms(
            ledger,
            "libimg-graph-sharpen-mega-vu",
            &v_grid,
            budget,
            |ox, oy| encode_sharpen_mega_uniform(params, (w, h), radius, (ox, oy), meta, roi),
        )?;
        Ok((mega, h_chunks, v_chunks))
    }

    fn run_graph_raw_single_submit(
        &self,
        spec: (u32, u32, GpuImageFormat),
        bytes: &[u8],
        graph: &GpuGraph,
        planned: (GpuGraphPlan, GraphScratchSpec),
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        let (width, height, format) = spec;
        let (plan, scratch_spec) = planned;
        let out_dims = self.validated_rgba_out_dims(&plan, budget)?;
        self.warm_graph_pipelines(graph);

        let ledger = GpuVramLedger::new();
        let t_up = Instant::now();
        let in_buf = self.upload_storage_maybe_zero_copy(
            &ledger,
            "libimg-image-handle",
            bytes,
            false,
            budget,
        )?;
        let single_step = !graph_needs_pong(
            &graph.ops,
            plan.kernel_steps,
            self.max_storage_buffer_bytes(),
        );
        let slot_bytes = if single_step {
            plan.output_bytes
        } else {
            plan.max_stage_bytes
        };
        let slot_usage = storage_handle_usage(false);
        let ping = self.alloc_buffer(
            &ledger,
            "libimg-graph-ping",
            slot_bytes,
            slot_usage,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let pong = if single_step {
            None
        } else {
            Some(self.alloc_buffer(
                &ledger,
                "libimg-graph-pong",
                slot_bytes,
                slot_usage,
                BufAllocOpts::STORAGE,
                budget,
            )?)
        };
        let mask_base = if plan.max_mask_base_bytes > 0 {
            Some(self.alloc_buffer(
                &ledger,
                "libimg-graph-mask-base",
                plan.max_mask_base_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::STORAGE,
                budget,
            )?)
        } else {
            None
        };
        let scratch_bufs = self.alloc_graph_scratch(&ledger, scratch_spec, budget)?;
        let prepared = self.prepare_graph_ops(&ledger, width, height, graph, budget)?;
        let rb_aligned = align_up_copy(plan.output_bytes.max(COPY_ALIGN))?;
        let rb_buf = self.alloc_buffer(
            &ledger,
            "libimg-graph-rb",
            rb_aligned,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            budget,
        )?;
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());

        let (pixels, t_shader_ns, t_readback_ns) = self.submit_and_readback_rgba_f32(
            &ledger,
            GraphBuffers {
                input: &in_buf.buffer,
                input_is_rgba: format == GpuImageFormat::RgbaF32,
                input_bytes: bytes.len() as u64,
                ping: &ping.buffer,
                pong: pong.as_ref().map(|b| &b.buffer),
                mask_base: mask_base.as_ref().map(|b| &b.buffer),
                scratch: scratch_bufs.as_refs(),
                global_guided_grid: None,
            },
            &prepared,
            (&rb_buf.buffer, rb_aligned, plan.output_bytes),
            out_dims,
        )?;
        drop(rb_buf);
        drop(prepared);
        drop(scratch_bufs);
        drop(mask_base);
        drop(pong);
        drop(ping);
        drop(in_buf);
        let transfer = ledger.snapshot();
        Ok(GpuGraphOutput {
            width: plan.output_width,
            height: plan.output_height,
            pixels,
            telemetry: GpuStageTelemetry {
                t_upload_ns,
                t_shader_ns,
                t_gpu_ns: None,
                t_readback_ns,
                used_timestamp_query: false,
                used_zero_copy: false,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        })
    }

    fn validated_rgba_out_dims(
        &self,
        plan: &GpuGraphPlan,
        budget: &ResourceBudget,
    ) -> ImgResult<(usize, usize)> {
        let out_px = self.validate_frame_dims(plan.output_width, plan.output_height, budget)?;
        let out_px_usize = usize::try_from(out_px)
            .map_err(|_| ImgError::overflow("gpu_readback_pixels_usize", Some(out_px), None))?;
        let out_byte_len = usize::try_from(plan.output_bytes).map_err(|_| {
            ImgError::overflow("gpu_readback_bytes_usize", Some(plan.output_bytes), None)
        })?;
        Ok((out_px_usize, out_byte_len))
    }

    fn submit_and_readback_rgba_f32(
        &self,
        ledger: &Arc<GpuVramLedger>,
        bufs: GraphBuffers<'_>,
        prepared: &[PreparedGraphOp],
        rb: (&wgpu::Buffer, u64, u64),
        out_dims: (usize, usize),
    ) -> ImgResult<(Vec<[f32; 4]>, u64, u64)> {
        let (rb_buf, rb_aligned, out_bytes) = rb;
        let (out_px_usize, out_byte_len) = out_dims;
        let t_sh = Instant::now();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-graph-single-enc"),
            });
        let mut ts_cursor = TimestampCursor {
            query_set: None,
            pass_idx: 0,
            total_passes: 0,
        };
        let final_slot = self.encode_graph_ops(&mut enc, ledger, bufs, prepared, &mut ts_cursor)?;
        let active = resolve_slot(final_slot, bufs.input, bufs.ping, bufs.pong)?;
        enc.copy_buffer_to_buffer(active, 0, rb_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let (r_tx, r_rx) = mpsc::channel();
        rb_buf
            .slice(..rb_aligned)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = r_tx.send(res);
            });
        if let Err(err) = self.poll_wait() {
            rb_buf.unmap();
            return Err(err);
        }
        let t_shader_ns = elapsed_ns_nonzero(t_sh.elapsed());

        let t_rb = Instant::now();
        if let Err(err) = recv_map_result(&r_rx, "readback map_async") {
            rb_buf.unmap();
            return Err(err);
        }
        let range_res = rb_buf
            .slice(..rb_aligned)
            .get_mapped_range()
            .map_err(|err| {
                ImgError::unsupported(format!("wgpu get_mapped_range failed: {err}"), None)
            });
        let pixels = match range_res {
            Ok(mapped) => {
                let res = bytes_to_rgba_f32_vec(&mapped[..out_byte_len], out_px_usize);
                drop(mapped);
                rb_buf.unmap();
                res?
            }
            Err(err) => {
                rb_buf.unmap();
                return Err(err);
            }
        };
        ledger.record_d2h(out_bytes);
        let t_readback_ns = elapsed_ns_nonzero(t_rb.elapsed());
        Ok((pixels, t_shader_ns, t_readback_ns))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn plan_soft_proof_tiles(
        &self,
        dims: (u32, u32),
        prog_bytes: u64,
        config: GpuTileConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuTilePlan> {
        let (w, h) = dims;
        let eff = self.effective_budget(budget);
        self.check_storage_limit(prog_bytes)?;
        let edge_cap = self
            .limits
            .max_texture_dimension_2d
            .min(config.max_padded_edge.unwrap_or(u32::MAX));
        let vram_cap = eff
            .max_live_bytes
            .min(config.max_tile_vram_bytes.unwrap_or(u64::MAX));
        let max_wg = self.limits.max_compute_workgroups_per_dimension;

        let eval = |iw_in: u32, ih_in: u32| -> ImgResult<(GpuTilePlan, u64)> {
            let iw = iw_in.min(w).max(1);
            let ih = ih_in.min(h).max(1);
            if iw > edge_cap {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::Width,
                    u64::from(edge_cap),
                    u64::from(iw),
                ));
            }
            if ih > edge_cap {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::Height,
                    u64::from(edge_cap),
                    u64::from(ih),
                ));
            }
            let tpx = u64::from(iw) * u64::from(ih);
            let rgba_b = align_up_copy(checked_rgba_f32_bytes(tpx)?.max(COPY_ALIGN))?;
            let diag_b = align_up_copy(
                tpx.checked_mul(4)
                    .ok_or_else(|| ImgError::overflow("gpu_sp_diag_bytes", None, None))?
                    .max(COPY_ALIGN),
            )?;
            let rb_b = align_up_copy(
                rgba_b
                    .checked_add(diag_b)
                    .ok_or_else(|| ImgError::overflow("gpu_sp_rb_bytes", None, None))?,
            )?;
            self.check_storage_limit(rgba_b)?;
            self.check_storage_limit(diag_b)?;
            if rb_b > self.limits.max_buffer_size {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    self.limits.max_buffer_size,
                    rb_b,
                ));
            }
            let tx = w.div_ceil(iw);
            let ty = h.div_ceil(ih);
            let tile_count = u64::from(tx) * u64::from(ty);
            let u_b = chunk_uniform_bytes_2d(iw, ih, max_wg, SOFTPROOF_UNIFORM_BYTES)?;
            let persistent = prog_bytes
                .checked_add(rgba_b)
                .and_then(|v| v.checked_add(rgba_b))
                .and_then(|v| v.checked_add(diag_b))
                .and_then(|v| v.checked_add(rb_b))
                .ok_or_else(|| ImgError::overflow("gpu_sp_persistent", None, None))?;
            let peak = persistent
                .checked_add(u_b)
                .ok_or_else(|| ImgError::overflow("gpu_sp_peak", None, None))?;
            if peak > vram_cap {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    vram_cap,
                    peak,
                ));
            }
            let host_scratch = if tile_count > 1 { rgba_b } else { 0 };
            let combined_live = peak
                .checked_add(host_scratch)
                .ok_or_else(|| ImgError::overflow("gpu_sp_combined_live", None, None))?;
            if combined_live > budget.max_live_bytes {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    budget.max_live_bytes,
                    combined_live,
                ));
            }
            let total = persistent
                .checked_add(
                    u_b.checked_mul(tile_count)
                        .ok_or_else(|| ImgError::overflow("gpu_sp_u_total", None, None))?,
                )
                .ok_or_else(|| ImgError::overflow("gpu_sp_total", None, None))?;
            Ok((
                GpuTilePlan {
                    width: w,
                    height: h,
                    inner_tile_w: iw,
                    inner_tile_h: ih,
                    halo: 0,
                    max_padded_w: iw,
                    max_padded_h: ih,
                    tiles_x: tx,
                    tiles_y: ty,
                    tile_count,
                    has_guided_prepass: false,
                    has_auto_ca_prepass: false,
                    max_single_buffer_bytes: rb_b.max(prog_bytes),
                    estimated_peak_vram_bytes: peak,
                    estimated_total_vram_bytes: total,
                },
                host_scratch,
            ))
        };

        let check_totals = |plan: &GpuTilePlan, host_scratch: u64| -> ImgResult<()> {
            eff.check_tile_count(plan.tile_count)?;
            if plan.estimated_total_vram_bytes > eff.max_total_bytes {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::TotalBytes,
                    eff.max_total_bytes,
                    plan.estimated_total_vram_bytes,
                ));
            }
            let comb = plan
                .estimated_total_vram_bytes
                .checked_add(host_scratch)
                .ok_or_else(|| ImgError::overflow("gpu_sp_combined_total", None, None))?;
            if comb > budget.max_total_bytes {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::TotalBytes,
                    budget.max_total_bytes,
                    comb,
                ));
            }
            Ok(())
        };

        let max_dim = w.max(h);
        if config.max_tile_edge.is_none_or(|e| e >= max_dim)
            && let Ok((single, hs)) = eval(w, h)
            && check_totals(&single, hs).is_ok()
        {
            return Ok(single);
        }

        let raw_cap = config
            .max_tile_edge
            .unwrap_or_else(|| self.default_macro_tile_edge())
            .min(max_dim)
            .min(edge_cap)
            .max(1);
        let (mut lo, mut hi, mut best_e) = (1u32, raw_cap, 0u32);
        let mut best: Option<(GpuTilePlan, u64)> = None;
        let mut last_err: Option<ImgError> = None;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            match eval(mid, mid) {
                Ok(cand) => {
                    best_e = mid;
                    best = Some(cand);
                    if mid == raw_cap {
                        break;
                    }
                    lo = mid + 1;
                }
                Err(err) => {
                    last_err = Some(err);
                    if mid == 1 {
                        break;
                    }
                    hi = mid - 1;
                }
            }
        }
        let Some((mut chosen, hs)) = best else {
            return Err(last_err.unwrap_or_else(|| {
                ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    vram_cap,
                    vram_cap.saturating_add(1),
                )
            }));
        };
        if let Err(mut tot_err) = check_totals(&chosen, hs) {
            let mut found = false;
            let mut e = best_e;
            for _ in 0..16 {
                if e <= 1 {
                    break;
                }
                e = step_down_tile_units(e);
                if let Ok((cand, chs)) = eval(e, e) {
                    match check_totals(&cand, chs) {
                        Ok(()) => {
                            chosen = cand;
                            found = true;
                            break;
                        }
                        Err(err) => tot_err = err,
                    }
                }
            }
            if !found {
                return Err(tot_err);
            }
        }
        Ok(chosen)
    }

    /// Execute exact GPU ICC v2/v4 soft-proofing with [`GpuTileConfig::default()`],
    /// returning soft-proofed pixels (with optional out-of-gamut overlay),
    /// [`SoftProofReport`] mask/telemetry, and optional per-pixel `ΔE*ab`
    /// (non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn soft_proof_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        params: &GpuSoftProofParams,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuSoftProofOutput> {
        self.soft_proof_rgba_f32_tiled(dims, src, params, GpuTileConfig::default(), budget)
    }

    /// Execute exact GPU ICC v2/v4 soft-proofing across 2D tiles, uploading the
    /// [`SoftProofProgram`] once and reusing one bounded set of GPU tile buffers
    /// while collecting [`SoftProofReport`] and optional per-pixel `ΔE*ab`
    /// (non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn soft_proof_rgba_f32_tiled(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        params: &GpuSoftProofParams,
        config: GpuTileConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuSoftProofOutput> {
        budget.validate()?;
        config.validate()?;
        params.validate()?;
        let (w, h) = dims;
        let px = check_gpu_frame_dims(w, h, budget)?;
        if src.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "soft_proof_rgba_f32_tiled pixel count mismatch",
                None,
                px,
                src.len() as u64,
            ));
        }
        let opts = params.program.options();
        let out_bytes = checked_rgba_f32_bytes(px)?;
        let mask_bytes = if opts.emit_mask { px } else { 0 };
        let de_bytes = if params.emit_delta_e {
            px.checked_mul(4)
                .ok_or_else(|| ImgError::overflow("gpu_sp_host_de_bytes", None, None))?
        } else {
            0
        };
        let host_out = out_bytes
            .checked_add(mask_bytes)
            .and_then(|v| v.checked_add(de_bytes))
            .ok_or_else(|| ImgError::overflow("gpu_sp_host_out_bytes", None, None))?;
        let tile_budget = subtract_host_budget(budget, host_out)?;
        let prog_bytes = align_up_copy((params.program.byte_len() as u64).max(COPY_ALIGN))?;
        let plan = self.plan_soft_proof_tiles(dims, prog_bytes, config, &tile_budget)?;

        let px_usize = usize::try_from(px)
            .map_err(|_| ImgError::overflow("gpu_sp_px_usize", Some(px), None))?;
        let mut pixels = try_alloc_host_filled(px_usize, [0.0f32; 4], budget)?;
        let mut mask = if opts.emit_mask {
            try_alloc_host_filled(px_usize, 0u8, budget)?
        } else {
            Vec::new()
        };
        let mut delta_e = if params.emit_delta_e {
            try_alloc_host_filled(px_usize, 0.0f32, budget)?
        } else {
            Vec::new()
        };

        let mut gpu_budget = self.effective_budget(&tile_budget);
        if let Some(cap) = config.max_tile_vram_bytes {
            gpu_budget.max_live_bytes = gpu_budget.max_live_bytes.min(cap);
        }
        let pipe = self.icc_softproof_pipeline();
        let max_tpx = u64::from(plan.inner_tile_w) * u64::from(plan.inner_tile_h);
        let max_rgba_b = align_up_copy(checked_rgba_f32_bytes(max_tpx)?.max(COPY_ALIGN))?;
        let max_diag_b = align_up_copy((max_tpx * 4).max(COPY_ALIGN))?;
        let max_rb_b = align_up_copy(max_rgba_b + max_diag_b)?;
        let is_multi = !plan.is_single_tile();
        let mut tile_in = if is_multi {
            let n = usize::try_from(max_tpx)
                .map_err(|_| ImgError::overflow("gpu_sp_tile_px", Some(max_tpx), None))?;
            try_alloc_host_filled(n, [0.0f32; 4], &tile_budget)?
        } else {
            Vec::new()
        };

        let ledger = GpuVramLedger::new();
        let t_alloc = Instant::now();
        let prog_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-sp-prog",
            bytemuck::cast_slice(params.program.words()),
            wgpu::BufferUsages::empty(),
            &gpu_budget,
        )?;
        let in_buf = self.alloc_buffer(
            &ledger,
            "libimg-sp-in",
            max_rgba_b,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::STORAGE,
            &gpu_budget,
        )?;
        let out_buf = self.alloc_buffer(
            &ledger,
            "libimg-sp-out",
            max_rgba_b,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            &gpu_budget,
        )?;
        let diag_buf = self.alloc_buffer(
            &ledger,
            "libimg-sp-diag",
            max_diag_b,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            &gpu_budget,
        )?;
        let rb_buf = self.alloc_buffer(
            &ledger,
            "libimg-sp-rb",
            max_rb_b,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            &gpu_budget,
        )?;
        let mut t_upload = t_alloc.elapsed();
        let mut t_shader = Duration::ZERO;
        let mut t_readback = Duration::ZERO;

        let w0 = w as usize;
        let mut oog_count = 0u64;
        let mut max_de = 0.0f32;
        let mut sum_de = 0.0f64;

        for ty in 0..plan.tiles_y {
            for tx in 0..plan.tiles_x {
                let (inner, _) = tile_rects(&plan, tx, ty);
                let tw = inner.width as usize;
                let th = inner.height as usize;
                let tx0 = inner.x as usize;
                let ty0 = inner.y as usize;
                let tpx = tw * th;
                let rgba_b = (tpx as u64) * 16;
                let diag_b = (tpx as u64) * 4;
                let total_rb = rgba_b + diag_b;

                let t_up = Instant::now();
                let in_bytes: &[u8] = if is_multi {
                    for ry in 0..th {
                        let sy = ty0 + ry;
                        tile_in[ry * tw..(ry + 1) * tw]
                            .copy_from_slice(&src[sy * w0 + tx0..sy * w0 + tx0 + tw]);
                    }
                    bytemuck::cast_slice(&tile_in[..tpx])
                } else {
                    bytemuck::cast_slice(src)
                };
                self.queue.write_buffer(&in_buf.buffer, 0, in_bytes);
                ledger.record_h2d(in_bytes.len() as u64);
                let chunks = self.dispatch_2d_chunks(inner.width, inner.height);
                let chunk_uniforms = self.upload_chunk_uniforms(
                    &ledger,
                    "libimg-sp-u",
                    &chunks,
                    &gpu_budget,
                    |ox, oy| {
                        encode_softproof_uniform(params, (inner.width, inner.height), true, ox, oy)
                    },
                )?;
                t_upload += t_up.elapsed();

                let t_sh = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("libimg-sp-enc"),
                    });
                let mut ts = TimestampCursor {
                    query_set: None,
                    pass_idx: 0,
                    total_passes: 0,
                };
                self.dispatch_resample_chunks(
                    &mut enc,
                    &ledger,
                    (pipe, "libimg-sp"),
                    (
                        &in_buf.buffer,
                        &out_buf.buffer,
                        &prog_buf.buffer,
                        &diag_buf.buffer,
                    ),
                    &chunk_uniforms,
                    &mut ts,
                );
                enc.copy_buffer_to_buffer(&out_buf.buffer, 0, &rb_buf.buffer, 0, rgba_b);
                enc.copy_buffer_to_buffer(&diag_buf.buffer, 0, &rb_buf.buffer, rgba_b, diag_b);
                self.queue.submit(Some(enc.finish()));
                self.poll_wait()?;
                t_shader += t_sh.elapsed();

                let t_rb = Instant::now();
                let rgba_len = tpx * 16;
                let total_rb_usize = usize::try_from(total_rb).map_err(|_| {
                    ImgError::overflow("gpu_softproof_readback_usize", Some(total_rb), None)
                })?;
                self.map_read_with(&ledger, &rb_buf.buffer, total_rb, total_rb_usize, |raw| {
                    let (px_raw, diag_raw) = raw.split_at(rgba_len);
                    let row_b = tw * 16;
                    for ry in 0..th {
                        let dy = ty0 + ry;
                        let dst_row = &mut pixels[dy * w0 + tx0..dy * w0 + tx0 + tw];
                        bytemuck::cast_slice_mut(dst_row)
                            .copy_from_slice(&px_raw[ry * row_b..(ry + 1) * row_b]);
                    }
                    let (words, _) = diag_raw.as_chunks::<4>();
                    for ry in 0..th {
                        let row_base = (ty0 + ry) * w0 + tx0;
                        let src_w = &words[ry * tw..(ry + 1) * tw];
                        for (rx, &wb) in src_w.iter().enumerate() {
                            let word = u32::from_ne_bytes(wb);
                            let oog = (word & 0x8000_0000) != 0;
                            let raw_de = f32::from_bits(word & 0x7fff_ffff);
                            let de = if raw_de.is_finite() { raw_de } else { 0.0 };
                            max_de = max_de.max(de);
                            sum_de += f64::from(de);
                            let gi = row_base + rx;
                            if oog {
                                oog_count += 1;
                                if let Some(slot) = mask.get_mut(gi) {
                                    *slot = 255;
                                }
                            }
                            if let Some(slot) = delta_e.get_mut(gi) {
                                *slot = de;
                            }
                        }
                    }
                    Ok(())
                })?;
                t_readback += t_rb.elapsed();
            }
        }

        drop(rb_buf);
        drop(diag_buf);
        drop(out_buf);
        drop(in_buf);
        drop(prog_buf);
        let transfer = ledger.snapshot();
        let denom = px as f64;
        let report = SoftProofReport {
            out_of_gamut_mask: mask,
            total_pixels: px,
            out_of_gamut_pixels: oog_count,
            out_of_gamut_pct: (((oog_count as f64) * 100.0) / denom).clamp(0.0, 100.0) as f32,
            max_gamut_delta_e: max_de,
            mean_gamut_delta_e: (sum_de / denom) as f32,
            src_black_point_y: params.program.src_black_point_y(),
            proof_black_point_y: params.program.proof_black_point_y(),
        };
        Ok(GpuSoftProofOutput {
            width: w,
            height: h,
            pixels,
            report,
            delta_e,
            plan,
            telemetry: GpuStageTelemetry {
                t_upload_ns: elapsed_ns_nonzero(t_upload),
                t_shader_ns: elapsed_ns_nonzero(t_shader),
                t_gpu_ns: None,
                t_readback_ns: elapsed_ns_nonzero(t_readback),
                used_timestamp_query: false,
                used_zero_copy: false,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        })
    }
}

const DCP_UNIFORM_BYTES: u64 = 192;
const BURST_ALIGN_UNIFORM_BYTES: u64 = 128;
const BURST_MERGE_UNIFORM_BYTES: u64 = 240;
const BURST_STATS_BYTES: u64 = 16;
const BURST_MAX_SAMPLE: f64 = 1.0e12;
const BURST_CLIP_FEATHER_FRAC: f64 = 0.08;
const BURST_MIN_ALIGN_PAIRS: u64 = 16;
const BURST_ALIGN_TARGET_GRID: u32 = 64;
const BURST_ALIGN_SCORE_SCALE: f64 = 1_000_000.0;
const BURST_SUBPIXEL_IMPROVE_EPS: f64 = 1.0e-6;
const BURST_MAX_ALIGN_CANDS: usize = 625;
const BURST_MAX_INNER_EDGE: u32 = 4096;

/// Maximum input frames accepted by [`WgpuBackend::merge_burst_f32`].
pub const MAX_GPU_BURST_FRAMES: usize = 64;
/// Maximum absolute `exposure_ev` (stops) accepted per GPU burst frame.
pub const MAX_GPU_BURST_EV_ABS: f32 = 16.0;
/// Maximum global alignment search radius (pixels) for GPU burst merge.
pub const MAX_GPU_BURST_ALIGN_RADIUS: u32 = 24;
/// Maximum spatial block edge (pixels) for GPU burst ghost scoring.
pub const MAX_GPU_BURST_BLOCK_SIZE: u32 = 64;

struct PreparedXTransMulti {
    algorithm: GpuXTransAlgorithm,
    passes: Vec<ChunkUniforms>,
    out_bytes: u64,
}

impl PreparedXTransMulti {
    fn pass_count(&self) -> usize {
        self.passes.iter().map(Vec::len).sum()
    }
}

#[derive(Clone, Copy)]
struct DcpLutLayout {
    hsm1: [u32; 4],
    hsm2: [u32; 4],
    look: [u32; 4],
    tc_off: u32,
    tc_len: u32,
    flags: u32,
}

fn encode_dcp_uniform(
    params: &GpuDcpParams,
    layout: DcpLutLayout,
    dims: (u32, u32),
    ox: u32,
    oy: u32,
) -> [u8; 192] {
    let mut buf = [0u8; 192];
    write_vec4_u32(&mut buf, 0, [dims.0, dims.1, layout.flags, layout.tc_len]);
    write_vec4_u32(&mut buf, 16, [ox, oy, layout.tc_off, 0]);
    write_vec4_f32(
        &mut buf,
        32,
        [params.exposure_gain, params.illuminant2_weight, 0.0, 0.0],
    );
    let m_in = if params.has_luts() {
        &params.cam_wb_to_prophoto
    } else {
        &params.cam_wb_to_srgb
    };
    for (r, row) in m_in.iter().enumerate() {
        write_vec4_f32(&mut buf, 48 + r * 16, [row[0], row[1], row[2], 0.0]);
    }
    for (r, row) in params.prophoto_to_srgb.iter().enumerate() {
        write_vec4_f32(&mut buf, 96 + r * 16, [row[0], row[1], row[2], 0.0]);
    }
    write_vec4_u32(&mut buf, 144, layout.hsm1);
    write_vec4_u32(&mut buf, 160, layout.hsm2);
    write_vec4_u32(&mut buf, 176, layout.look);
    buf
}

fn write_vec4_i32(dst: &mut [u8], offset: usize, v: [i32; 4]) {
    write_vec4_u32(
        dst,
        offset,
        [v[0] as u32, v[1] as u32, v[2] as u32, v[3] as u32],
    );
}

/// One pre-linearized, pre-white-balance `f32` CFA frame for GPU Burst HDR merge.
#[derive(Debug, Clone, Copy)]
pub struct GpuBurstFrameF32<'a> {
    /// Row-major `f32` CFA samples (`width * height`).
    pub samples: &'a [f32],
    /// Relative exposure in EV stops (`[-16.0, 16.0]`).
    pub exposure_ev: f32,
    /// Sensor saturation level in the frame's linear units (`(0.0, 1.0e12]`).
    pub clip_level: f32,
    /// Normalized quantization variance floor in `[0.0, 1.0]` (default `1.0e-12`).
    pub quant_var: f32,
}

impl<'a> GpuBurstFrameF32<'a> {
    #[must_use]
    pub const fn new(samples: &'a [f32], exposure_ev: f32) -> Self {
        Self {
            samples,
            exposure_ev,
            clip_level: 1.0,
            quant_var: 1.0e-12,
        }
    }

    #[must_use]
    pub const fn with_clip_level(mut self, clip_level: f32) -> Self {
        self.clip_level = clip_level;
        self
    }

    #[must_use]
    pub const fn with_quant_var(mut self, quant_var: f32) -> Self {
        self.quant_var = quant_var;
        self
    }
}

/// Configuration for [`WgpuBackend::merge_burst_f32`] and
/// [`WgpuBackend::merge_burst_f32_tiled`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuBurstOptions {
    pub reference_index: usize,
    pub clip_threshold: f32,
    pub ghost_rejection: f32,
    pub read_noise: f32,
    pub shot_noise: f32,
    pub block_size: u32,
    pub max_align_shift: u32,
    pub subpixel_align: bool,
}

impl Default for GpuBurstOptions {
    fn default() -> Self {
        Self {
            reference_index: 0,
            clip_threshold: 0.98,
            ghost_rejection: 1.0,
            read_noise: 0.005,
            shot_noise: 0.001,
            block_size: 8,
            max_align_shift: 0,
            subpixel_align: false,
        }
    }
}

impl GpuBurstOptions {
    pub fn validate(&self) -> ImgResult<()> {
        if !self.clip_threshold.is_finite()
            || self.clip_threshold <= 0.0
            || self.clip_threshold > 1.0
        {
            return Err(ImgError::malformed(
                "GPU burst clip_threshold must be finite and in (0.0, 1.0]",
                None,
            ));
        }
        if !self.ghost_rejection.is_finite() || !(0.0..=4.0).contains(&self.ghost_rejection) {
            return Err(ImgError::malformed(
                "GPU burst ghost_rejection must be finite and in [0.0, 4.0]",
                None,
            ));
        }
        for (name, v) in [
            ("read_noise", self.read_noise),
            ("shot_noise", self.shot_noise),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("GPU burst {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        if !(1..=MAX_GPU_BURST_BLOCK_SIZE).contains(&self.block_size) {
            return Err(ImgError::malformed_bounds(
                "GPU burst block_size must be in 1..=64",
                None,
                u64::from(MAX_GPU_BURST_BLOCK_SIZE),
                u64::from(self.block_size),
            ));
        }
        if self.max_align_shift > MAX_GPU_BURST_ALIGN_RADIUS {
            return Err(ImgError::malformed_bounds(
                "GPU burst max_align_shift exceeds maximum radius",
                None,
                u64::from(MAX_GPU_BURST_ALIGN_RADIUS),
                u64::from(self.max_align_shift),
            ));
        }
        Ok(())
    }
}

/// Summary counters returned by GPU Burst HDR align+merge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuBurstStats {
    pub frame_count: usize,
    pub reference_index: usize,
    pub reference_ev: f32,
    pub max_scene_value: f32,
    pub clipped_ref_pixels: u64,
    pub recovered_highlight_pixels: u64,
    pub ghost_rejected_samples: u64,
    pub frame_shifts: Vec<(i32, i32)>,
    pub frame_shifts_f32: Vec<(f32, f32)>,
    pub tiles_x: u32,
    pub tiles_y: u32,
}

/// Merged scene-referred linear `f32` CFA mosaic and telemetry from GPU Burst HDR.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuBurstOutput {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<f32>,
    pub stats: GpuBurstStats,
    pub telemetry: GpuStageTelemetry,
}

#[derive(Clone, Copy)]
struct GpuBurstFrameMeta {
    clip: f32,
    inv_clip: f32,
    gain: f32,
    inv_gain: f32,
    sigma_scale: f32,
    gain_over_clip: f32,
    quant_var: f32,
    qx: i32,
    qy: i32,
    dx: i32,
    dy: i32,
    use_subpixel: bool,
}

#[derive(Clone, Copy)]
struct GpuBurstTilePlan {
    iw: u32,
    ih: u32,
    tx: u32,
    ty: u32,
    max_alt_px: usize,
    ref_bytes: u64,
    alt_bytes: u64,
    blk_bytes: u64,
    acc_bytes: u64,
    out_bytes: u64,
    rb_bytes: u64,
    cand_bytes: u64,
}

#[derive(Clone, Copy)]
struct GpuBurstSpec {
    w: u32,
    h: u32,
    is_xtrans: bool,
    xtrans_bits: [u32; 4],
    use_blocks: bool,
    do_align: bool,
    bs: u32,
    fbw: u32,
    fbh: u32,
    shift_halo: u32,
    t_lo: f32,
    t_hi: f32,
    ghost: f32,
    read_var: f32,
    shot_k: f32,
    edges: [f32; 6],
}

struct GpuBurstBufs {
    ref_buf: TrackedGpuBuffer,
    alt_buf: TrackedGpuBuffer,
    blk_buf: TrackedGpuBuffer,
    acc_buf: TrackedGpuBuffer,
    out_buf: TrackedGpuBuffer,
    stats_buf: TrackedGpuBuffer,
    rb_buf: TrackedGpuBuffer,
    merge_u_a: TrackedGpuBuffer,
    merge_u_b: TrackedGpuBuffer,
    align_u: Option<TrackedGpuBuffer>,
    cands_buf: Option<TrackedGpuBuffer>,
    scores_buf: Option<TrackedGpuBuffer>,
}

fn clamp_f64_to_f32(v: f64, lo: f64, hi: f64) -> f32 {
    if !v.is_finite() {
        if v.is_sign_positive() {
            hi as f32
        } else {
            lo as f32
        }
    } else {
        v.clamp(lo, hi) as f32
    }
}

fn copy_rect_f32<'a>(
    src: &'a [f32],
    full_w: u32,
    full_h: u32,
    rect: GpuTileRect,
    scratch: &'a mut [f32],
) -> &'a [f32] {
    if rect.x == 0 && rect.y == 0 && rect.width == full_w && rect.height == full_h {
        return src;
    }
    let rw = rect.width as usize;
    let rh = rect.height as usize;
    let fw = full_w as usize;
    let rx = rect.x as usize;
    let ry = rect.y as usize;
    let dst = &mut scratch[..rw * rh];
    for r in 0..rh {
        let s_off = (ry + r) * fw + rx;
        dst[r * rw..(r + 1) * rw].copy_from_slice(&src[s_off..s_off + rw]);
    }
    dst
}

fn expand_rect(rect: GpuTileRect, halo: u32, full_w: u32, full_h: u32) -> GpuTileRect {
    let x0 = rect.x.saturating_sub(halo);
    let y0 = rect.y.saturating_sub(halo);
    let x1 = rect
        .x
        .saturating_add(rect.width)
        .saturating_add(halo)
        .min(full_w);
    let y1 = rect
        .y
        .saturating_add(rect.height)
        .saturating_add(halo)
        .min(full_h);
    GpuTileRect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    }
}

#[derive(Clone, Copy)]
struct BurstMergeTileGeom {
    inner: GpuTileRect,
    ref_rect: GpuTileRect,
    alt_rect: GpuTileRect,
    blk_lo_x: u32,
    blk_lo_y: u32,
    blk_tw: u32,
    blk_th: u32,
}

fn encode_burst_merge_uniform(
    spec: &GpuBurstSpec,
    tg: &BurstMergeTileGeom,
    rf: &GpuBurstFrameMeta,
    alt: &GpuBurstFrameMeta,
    mode: u32,
    single_frame: bool,
) -> [u8; 240] {
    let flags = u32::from(spec.is_xtrans)
        | (u32::from(spec.use_blocks) << 1)
        | (u32::from(alt.use_subpixel) << 2)
        | (u32::from(single_frame) << 3);
    let e_clip_ref = clamp_f64_to_f32(
        f64::from(spec.t_hi) * f64::from(rf.clip),
        0.0,
        BURST_MAX_SAMPLE,
    );
    let mut buf = [0u8; 240];
    write_vec4_u32(&mut buf, 0, [spec.w, spec.h, mode, flags]);
    write_vec4_u32(
        &mut buf,
        16,
        [tg.inner.x, tg.inner.y, tg.inner.width, tg.inner.height],
    );
    write_vec4_u32(
        &mut buf,
        32,
        [
            tg.ref_rect.x,
            tg.ref_rect.y,
            tg.ref_rect.width,
            tg.ref_rect.height,
        ],
    );
    write_vec4_u32(
        &mut buf,
        48,
        [
            tg.alt_rect.x,
            tg.alt_rect.y,
            tg.alt_rect.width,
            tg.alt_rect.height,
        ],
    );
    write_vec4_u32(&mut buf, 64, [spec.bs, spec.fbw, spec.fbh, tg.blk_lo_x]);
    write_vec4_u32(&mut buf, 80, [tg.blk_lo_y, tg.blk_tw, tg.blk_th, 0]);
    write_vec4_u32(&mut buf, 96, [0, 0, 0, 0]);
    write_vec4_i32(&mut buf, 112, [alt.qx, alt.qy, alt.dx, alt.dy]);
    write_vec4_f32(
        &mut buf,
        128,
        [rf.clip, rf.inv_clip, rf.quant_var, e_clip_ref],
    );
    write_vec4_f32(
        &mut buf,
        144,
        [alt.clip, alt.inv_clip, alt.gain, alt.inv_gain],
    );
    write_vec4_f32(
        &mut buf,
        160,
        [
            alt.sigma_scale,
            alt.quant_var,
            alt.gain_over_clip,
            rf.sigma_scale,
        ],
    );
    write_vec4_f32(
        &mut buf,
        176,
        [spec.t_lo, spec.t_hi, spec.ghost, spec.read_var],
    );
    write_vec4_f32(
        &mut buf,
        192,
        [spec.shot_k, spec.edges[0], spec.edges[1], spec.edges[2]],
    );
    write_vec4_f32(
        &mut buf,
        208,
        [spec.edges[3], spec.edges[4], spec.edges[5], 0.0],
    );
    write_vec4_u32(&mut buf, 224, spec.xtrans_bits);
    buf
}

impl WgpuBackend {
    fn prepare_xtrans_multi(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuXTransDemosaicParams,
        out_bytes: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedXTransMulti> {
        let (w, h) = dims;
        let chunks = self.dispatch_2d_chunks(w, h);
        let n_passes = match params.algorithm {
            GpuXTransAlgorithm::Bilinear => 0u32,
            GpuXTransAlgorithm::Directional => 2u32,
            GpuXTransAlgorithm::Markesteijn => 10u32,
        };
        let mut passes = Vec::with_capacity(n_passes as usize);
        for pass in 0..n_passes {
            passes.push(self.upload_chunk_uniforms(
                ledger,
                "libimg-xtrans-mp-u",
                &chunks,
                budget,
                |ox, oy| encode_xtrans_uniform(params, (w, h, pass), ox, oy),
            )?);
        }
        Ok(PreparedXTransMulti {
            algorithm: params.algorithm,
            passes,
            out_bytes,
        })
    }

    fn dispatch_xtrans_multi<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        io: (&wgpu::Buffer, &wgpu::Buffer),
        scratch: GraphScratchRefs<'_>,
        mp: &PreparedXTransMulti,
        ts_cursor: &mut TimestampCursor<'q>,
    ) -> ImgResult<()> {
        let (src_cfa, dst) = io;
        let sa = scratch.a.ok_or_else(|| {
            ImgError::malformed("internal GpuGraph missing X-Trans scratch_a", None)
        })?;
        match mp.algorithm {
            GpuXTransAlgorithm::Directional => {
                let pipe = (
                    self.xtrans_directional_pipeline(),
                    "libimg-graph-xtrans-dir",
                );
                self.dispatch_convolve_chunks(
                    encoder,
                    ledger,
                    pipe,
                    (src_cfa, sa, dst),
                    &mp.passes[0],
                    ts_cursor,
                );
                self.dispatch_convolve_chunks(
                    encoder,
                    ledger,
                    pipe,
                    (src_cfa, dst, sa),
                    &mp.passes[1],
                    ts_cursor,
                );
            }
            GpuXTransAlgorithm::Markesteijn => {
                let sb = scratch.b.ok_or_else(|| {
                    ImgError::malformed("internal GpuGraph missing X-Trans scratch_b", None)
                })?;
                let pipe = (self.xtrans_markesteijn_pipeline(), "libimg-graph-xtrans-mk");
                let schedule: [(&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer); 10] = [
                    (sa, sb, sb),   // 0: 1a g_dir
                    (sb, sa, sa),   // 1: 1a e_dir
                    (dst, sa, sb),  // 2: 1b vote -> dst.y
                    (sa, dst, dst), // 3: 1c chroma -> sa
                    (dst, sa, sa),  // 4: 2a g_dir -> dst (sa.y kept for fallback)
                    (sb, sa, dst),  // 5: 2a e_dir -> sb
                    (sa, dst, sb),  // 6: 2b vote -> sa.y (fallback own sa.y)
                    (sb, sa, sa),   // 7: 2c chroma -> sb
                    (sa, sb, sb),   // 8: 3a green polish -> sa (dr, db, g_new)
                    (dst, sa, sb),  // 9: 3b 3x3 median -> dst
                ];
                for (i, (out_b, a0, a1)) in schedule.into_iter().enumerate() {
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        pipe,
                        (src_cfa, out_b, a0, a1),
                        &mp.passes[i],
                        ts_cursor,
                    );
                }
            }
            GpuXTransAlgorithm::Bilinear => {
                return Err(ImgError::malformed(
                    "internal GpuGraph unexpected Bilinear in XTransMultiPass",
                    None,
                ));
            }
        }
        Ok(())
    }

    fn prepare_dcp_transform(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuDcpParams,
        budget: &ResourceBudget,
    ) -> ImgResult<(TrackedGpuBuffer, ChunkUniforms)> {
        let total_floats = params.packed_lut_floats()?;
        let lut_bytes = params.packed_lut_bytes()?;
        budget.check_alloc_bytes(lut_bytes)?;
        let cap = usize::try_from(total_floats)
            .map_err(|_| ImgError::overflow("gpu_dcp_lut_usize", Some(total_floats), None))?;
        let mut packed = Vec::<f32>::new();
        packed.try_reserve_exact(cap).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, lut_bytes)
        })?;
        let push_lut = |opt: &Option<GpuHsvLut>, dst: &mut Vec<f32>| -> ImgResult<[u32; 4]> {
            let Some(lut) = opt else {
                return Ok([0, 0, 0, 0]);
            };
            let off = u32::try_from(dst.len())
                .map_err(|_| ImgError::overflow("gpu_dcp_lut_off", None, None))?;
            for &[a, b, c] in &lut.data {
                dst.push(a);
                dst.push(b);
                dst.push(c);
            }
            Ok([lut.hue_divs, lut.sat_divs, lut.val_divs, off])
        };
        let hsm1 = push_lut(&params.hue_sat_map_1, &mut packed)?;
        let hsm2 = push_lut(&params.hue_sat_map_2, &mut packed)?;
        let look = push_lut(&params.look_table, &mut packed)?;
        let (tc_off, tc_len) = if let Some(ref tc) = params.tone_curve_lut {
            let off = u32::try_from(packed.len())
                .map_err(|_| ImgError::overflow("gpu_dcp_tc_off", None, None))?;
            packed.extend_from_slice(tc);
            (off, tc.len() as u32)
        } else {
            (0, 0)
        };
        if packed.is_empty() {
            packed.push(0.0);
        }
        let is_srgb = |l: &Option<GpuHsvLut>| {
            u32::from(
                l.as_ref()
                    .is_some_and(|x| x.encoding == GpuHsvLutEncoding::Srgb),
            )
        };
        let flags = u32::from(params.has_luts())
            | (u32::from(params.clamp_output) << 1)
            | (is_srgb(&params.hue_sat_map_1) << 2)
            | (is_srgb(&params.hue_sat_map_2) << 3)
            | (is_srgb(&params.look_table) << 4);
        let layout = DcpLutLayout {
            hsm1,
            hsm2,
            look,
            tc_off,
            tc_len,
            flags,
        };
        let lut_buf = self.upload_storage_bytes(
            ledger,
            "libimg-graph-dcp-lut",
            bytemuck::cast_slice(&packed),
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        drop(packed);
        let chunks = self.dispatch_2d_chunks(dims.0, dims.1);
        let chunk_uniforms =
            self.upload_chunk_uniforms(ledger, "libimg-graph-dcp-u", &chunks, budget, |ox, oy| {
                encode_dcp_uniform(params, layout, dims, ox, oy)
            })?;
        Ok((lut_buf, chunk_uniforms))
    }

    fn eval_burst_tile(
        &self,
        spec: &GpuBurstSpec,
        inner: (u32, u32),
        padded_cap: u32,
        vram_cap: u64,
        host_live_cap: u64,
        single_frame: bool,
    ) -> ImgResult<GpuBurstTilePlan> {
        let iw = inner.0.min(spec.w).max(1);
        let ih = inner.1.min(spec.h).max(1);
        let (max_btw, max_bth, max_rw, max_rh) = if spec.use_blocks {
            let btw = ((iw - 1) / spec.bs + 4).min(spec.fbw);
            let bth = ((ih - 1) / spec.bs + 4).min(spec.fbh);
            (
                btw,
                bth,
                btw.saturating_mul(spec.bs).min(spec.w),
                bth.saturating_mul(spec.bs).min(spec.h),
            )
        } else {
            (1, 1, iw, ih)
        };
        let halo2 = spec.shift_halo.saturating_mul(2);
        let max_aw = if single_frame {
            1
        } else {
            max_rw.saturating_add(halo2).min(spec.w)
        };
        let max_ah = if single_frame {
            1
        } else {
            max_rh.saturating_add(halo2).min(spec.h)
        };
        if max_rw > padded_cap || max_rh > padded_cap || max_aw > padded_cap || max_ah > padded_cap
        {
            return Err(ImgError::malformed_bounds(
                "GPU burst padded tile exceeds max_padded_edge",
                None,
                u64::from(padded_cap),
                u64::from(max_rw.max(max_rh).max(max_aw).max(max_ah)),
            ));
        }
        let in_px = u64::from(iw) * u64::from(ih);
        let ref_px = u64::from(max_rw) * u64::from(max_rh);
        let alt_px = u64::from(max_aw) * u64::from(max_ah);
        let blk_px = u64::from(max_btw) * u64::from(max_bth);
        let ref_bytes = align_up_copy(
            ref_px
                .checked_mul(4)
                .ok_or_else(|| ImgError::overflow("gpu_burst_ref_bytes", None, None))?
                .max(COPY_ALIGN),
        )?;
        let alt_bytes = align_up_copy(
            alt_px
                .checked_mul(4)
                .ok_or_else(|| ImgError::overflow("gpu_burst_alt_bytes", None, None))?
                .max(COPY_ALIGN),
        )?;
        let blk_bytes = align_up_copy(
            blk_px
                .checked_mul(8)
                .ok_or_else(|| ImgError::overflow("gpu_burst_blk_bytes", None, None))?
                .max(8),
        )?;
        let acc_bytes = if single_frame {
            16u64
        } else {
            align_up_copy(
                in_px
                    .checked_mul(16)
                    .ok_or_else(|| ImgError::overflow("gpu_burst_acc_bytes", None, None))?
                    .max(16),
            )?
        };
        let out_bytes = align_up_copy(
            in_px
                .checked_mul(4)
                .ok_or_else(|| ImgError::overflow("gpu_burst_out_bytes", None, None))?
                .max(COPY_ALIGN),
        )?;
        let cand_bytes = if spec.do_align {
            align_up_copy((BURST_MAX_ALIGN_CANDS as u64) * 8)?
        } else {
            0
        };
        for sz in [
            ref_bytes, alt_bytes, blk_bytes, acc_bytes, out_bytes, cand_bytes,
        ] {
            if sz > 0 {
                self.check_storage_limit(sz)?;
            }
        }
        let rb_bytes = align_up_copy(
            out_bytes
                .checked_add(BURST_STATS_BYTES)
                .ok_or_else(|| ImgError::overflow("gpu_burst_rb_bytes", None, None))?
                .max(cand_bytes),
        )?;
        if rb_bytes > self.limits.max_buffer_size {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.limits.max_buffer_size,
                rb_bytes,
            ));
        }
        let align_aux = if spec.do_align {
            BURST_ALIGN_UNIFORM_BYTES + cand_bytes * 2
        } else {
            0
        };
        let fixed = BURST_STATS_BYTES + BURST_MERGE_UNIFORM_BYTES * 2 + align_aux;
        let vram = [
            ref_bytes, alt_bytes, blk_bytes, acc_bytes, out_bytes, rb_bytes, fixed,
        ]
        .into_iter()
        .try_fold(0u64, |a, b| a.checked_add(b))
        .ok_or_else(|| ImgError::overflow("gpu_burst_vram", None, None))?;
        if vram > vram_cap {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                vram_cap,
                vram,
            ));
        }
        let tx = spec.w.div_ceil(iw);
        let ty = spec.h.div_ceil(ih);
        let scratch_px = if tx == 1 && ty == 1 {
            0u64
        } else {
            ref_px.max(alt_px)
        };
        let host_scratch = scratch_px.saturating_mul(4);
        let combined = vram
            .checked_add(host_scratch)
            .ok_or_else(|| ImgError::overflow("gpu_burst_combined", None, None))?;
        if combined > host_live_cap {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                host_live_cap,
                combined,
            ));
        }
        let max_alt_px = usize::try_from(scratch_px)
            .map_err(|_| ImgError::overflow("gpu_burst_scratch_usize", None, None))?;
        Ok(GpuBurstTilePlan {
            iw,
            ih,
            tx,
            ty,
            max_alt_px,
            ref_bytes,
            alt_bytes,
            blk_bytes,
            acc_bytes,
            out_bytes,
            rb_bytes,
            cand_bytes,
        })
    }

    fn plan_burst_tiles(
        &self,
        spec: &GpuBurstSpec,
        config: GpuTileConfig,
        vram_cap: u64,
        host_live_cap: u64,
        single_frame: bool,
    ) -> ImgResult<GpuBurstTilePlan> {
        let max_wg_edge = self
            .limits
            .max_compute_workgroups_per_dimension
            .saturating_mul(WORKGROUP_EDGE_2D);
        let padded_cap = config
            .max_padded_edge
            .unwrap_or(u32::MAX)
            .min(self.limits.max_texture_dimension_2d.max(1));
        let max_dim = spec.w.max(spec.h);
        let edge_cap = config
            .max_tile_edge
            .unwrap_or(max_dim)
            .min(max_dim)
            .min(BURST_MAX_INNER_EDGE)
            .min(max_wg_edge)
            .min(padded_cap)
            .max(1);
        if edge_cap >= max_dim
            && let Ok(p) = self.eval_burst_tile(
                spec,
                (spec.w, spec.h),
                padded_cap,
                vram_cap,
                host_live_cap,
                single_frame,
            )
        {
            return Ok(p);
        }
        let (mut lo, mut hi) = (1u32, edge_cap);
        let mut best = None;
        let mut last_err = None;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            match self.eval_burst_tile(
                spec,
                (mid, mid),
                padded_cap,
                vram_cap,
                host_live_cap,
                single_frame,
            ) {
                Ok(p) => {
                    best = Some(p);
                    if mid == edge_cap {
                        break;
                    }
                    lo = mid + 1;
                }
                Err(e) => {
                    last_err = Some(e);
                    if mid == 1 {
                        break;
                    }
                    hi = mid - 1;
                }
            }
        }
        best.ok_or_else(|| {
            last_err.unwrap_or_else(|| {
                ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    vram_cap,
                    vram_cap.saturating_add(1),
                )
            })
        })
    }

    fn dispatch_burst_merge_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        bufs: &GpuBurstBufs,
        ubuf: &wgpu::Buffer,
        wg: (u32, u32),
        label: &str,
    ) {
        let pipe = self.burst_merge_pipeline();
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipe.layout,
            entries: &[
                bg_entry(0, ubuf),
                bg_entry(1, &bufs.ref_buf.buffer),
                bg_entry(2, &bufs.alt_buf.buffer),
                bg_entry(3, &bufs.blk_buf.buffer),
                bg_entry(4, &bufs.acc_buf.buffer),
                bg_entry(5, &bufs.out_buf.buffer),
                bg_entry(6, &bufs.stats_buf.buffer),
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipe.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg.0, wg.1, 1);
        drop(pass);
        ledger.record_dispatch();
    }

    fn score_burst_cands(
        &self,
        ctx: &BurstAlignCtx<'_>,
        alt_pair: (&[f32], &GpuBurstFrameMeta),
        cands: &[[i32; 2]],
        scratch: &mut [f32],
        timings: &mut [Duration; 3],
    ) -> ImgResult<Vec<Option<f64>>> {
        if cands.is_empty() {
            return Ok(Vec::new());
        }
        let (Some(align_u), Some(cands_buf), Some(scores_buf)) = (
            ctx.bufs.align_u.as_ref(),
            ctx.bufs.cands_buf.as_ref(),
            ctx.bufs.scores_buf.as_ref(),
        ) else {
            return Err(ImgError::malformed(
                "internal missing GPU burst align buffers",
                None,
            ));
        };
        let (alt_samples, alt_meta) = alt_pair;
        let spec = ctx.spec;
        let plan = ctx.plan;
        let step_x = (spec.w / BURST_ALIGN_TARGET_GRID).max(1);
        let step_y = (spec.h / BURST_ALIGN_TARGET_GRID).max(1);
        let n_cands = cands.len();
        let score_bytes = (n_cands as u64) * 8;
        let mut totals = vec![(0u64, 0u64); n_cands];
        let t_c = Instant::now();
        let cb: &[u8] = bytemuck::cast_slice(cands);
        self.queue.write_buffer(&cands_buf.buffer, 0, cb);
        ctx.ledger.record_h2d(cb.len() as u64);
        timings[0] += t_c.elapsed();

        let pipe = self.burst_align_pipeline();
        let single_tile = plan.tx == 1 && plan.ty == 1;
        for ty in 0..plan.ty {
            let iy0 = ty * plan.ih;
            let ih = (spec.h - iy0).min(plan.ih);
            let gy_start = iy0.div_ceil(step_y).saturating_mul(step_y);
            if gy_start >= iy0 + ih {
                continue;
            }
            let ny = (iy0 + ih - 1 - gy_start) / step_y + 1;
            for tx in 0..plan.tx {
                let ix0 = tx * plan.iw;
                let iw = (spec.w - ix0).min(plan.iw);
                let gx_start = ix0.div_ceil(step_x).saturating_mul(step_x);
                if gx_start >= ix0 + iw {
                    continue;
                }
                let nx = (ix0 + iw - 1 - gx_start) / step_x + 1;
                let inner = GpuTileRect {
                    x: ix0,
                    y: iy0,
                    width: iw,
                    height: ih,
                };
                let alt_rect = expand_rect(inner, spec.shift_halo, spec.w, spec.h);
                let t_up = Instant::now();
                if !single_tile {
                    let rs = copy_rect_f32(ctx.ref_samples, spec.w, spec.h, inner, scratch);
                    let rb: &[u8] = bytemuck::cast_slice(rs);
                    self.queue.write_buffer(&ctx.bufs.ref_buf.buffer, 0, rb);
                    ctx.ledger.record_h2d(rb.len() as u64);
                    let als = copy_rect_f32(alt_samples, spec.w, spec.h, alt_rect, scratch);
                    let ab: &[u8] = bytemuck::cast_slice(als);
                    self.queue.write_buffer(&ctx.bufs.alt_buf.buffer, 0, ab);
                    ctx.ledger.record_h2d(ab.len() as u64);
                }
                let mut u = [0u8; 128];
                write_vec4_u32(
                    &mut u,
                    0,
                    [spec.w, spec.h, u32::from(spec.is_xtrans), n_cands as u32],
                );
                write_vec4_u32(&mut u, 16, [inner.x, inner.y, inner.width, inner.height]);
                write_vec4_u32(
                    &mut u,
                    32,
                    [alt_rect.x, alt_rect.y, alt_rect.width, alt_rect.height],
                );
                write_vec4_u32(&mut u, 48, [gx_start, gy_start, step_x, step_y]);
                write_vec4_u32(&mut u, 64, [nx, ny, 0, 0]);
                write_vec4_f32(
                    &mut u,
                    80,
                    [ctx.ref_meta.clip, ctx.ref_meta.inv_clip, spec.t_hi, 0.0],
                );
                write_vec4_f32(
                    &mut u,
                    96,
                    [alt_meta.clip, alt_meta.inv_clip, alt_meta.inv_gain, 0.0],
                );
                write_vec4_u32(&mut u, 112, spec.xtrans_bits);
                self.queue.write_buffer(&align_u.buffer, 0, &u);
                ctx.ledger.record_h2d(u.len() as u64);
                timings[0] += t_up.elapsed();

                let t_sh = Instant::now();
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("libimg-burst-align"),
                    layout: &pipe.layout,
                    entries: &[
                        bg_entry(0, &align_u.buffer),
                        bg_entry(1, &ctx.bufs.ref_buf.buffer),
                        bg_entry(2, &ctx.bufs.alt_buf.buffer),
                        bg_entry(3, &cands_buf.buffer),
                        bg_entry(4, &scores_buf.buffer),
                    ],
                });
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("libimg-burst-align-enc"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("libimg-burst-align"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipe.pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(n_cands as u32, 1, 1);
                }
                ctx.ledger.record_dispatch();
                enc.copy_buffer_to_buffer(
                    &scores_buf.buffer,
                    0,
                    &ctx.bufs.rb_buf.buffer,
                    0,
                    score_bytes,
                );
                self.queue.submit(Some(enc.finish()));
                self.poll_wait()?;
                timings[1] += t_sh.elapsed();

                let t_rb = Instant::now();
                self.map_read_with(
                    ctx.ledger,
                    &ctx.bufs.rb_buf.buffer,
                    score_bytes,
                    score_bytes as usize,
                    |raw| {
                        for (acc, chunk) in totals.iter_mut().zip(raw.as_chunks::<8>().0) {
                            let s = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            let c = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                            acc.0 = acc.0.saturating_add(u64::from(s));
                            acc.1 = acc.1.saturating_add(u64::from(c));
                        }
                        Ok(())
                    },
                )?;
                timings[2] += t_rb.elapsed();
            }
        }
        Ok(totals
            .into_iter()
            .map(|(s, c)| {
                (c >= BURST_MIN_ALIGN_PAIRS)
                    .then_some((s as f64) / ((c as f64) * BURST_ALIGN_SCORE_SCALE))
            })
            .collect())
    }

    fn align_burst_frame(
        &self,
        ctx: &BurstAlignCtx<'_>,
        alt_pair: (&[f32], &GpuBurstFrameMeta),
        opts: &GpuBurstOptions,
        scratch: &mut [f32],
        timings: &mut [Duration; 3],
    ) -> ImgResult<(i32, i32)> {
        let spec = ctx.spec;
        let period = if spec.is_xtrans { 6i32 } else { 2i32 };
        let max_steps = (opts.max_align_shift as i32) / period;
        let mut best_q = (0i32, 0i32);
        let mut best_score = f64::INFINITY;
        let mut have_best_score = false;
        if max_steps > 0 && spec.w > period as u32 && spec.h > period as u32 {
            let mut cands =
                Vec::with_capacity(((2 * max_steps + 1) * (2 * max_steps + 1)) as usize);
            cands.push([0, 0]);
            for sy in -max_steps..=max_steps {
                for sx in -max_steps..=max_steps {
                    if sx == 0 && sy == 0 {
                        continue;
                    }
                    cands.push([sx * period * 4, sy * period * 4]);
                }
            }
            let scores = self.score_burst_cands(ctx, alt_pair, &cands, scratch, timings)?;
            if let Some(sc0) = scores[0] {
                best_score = sc0;
            }
            have_best_score = true;
            for (&[qx, qy], &sc_opt) in cands.iter().zip(&scores).skip(1) {
                if let Some(sc) = sc_opt
                    && sc < best_score
                {
                    best_score = sc;
                    best_q = (qx, qy);
                }
            }
        }
        if !opts.subpixel_align || spec.w <= 2 || spec.h <= 2 {
            return Ok(best_q);
        }
        if !have_best_score {
            let s =
                self.score_burst_cands(ctx, alt_pair, &[[best_q.0, best_q.1]], scratch, timings)?;
            best_score = s[0].unwrap_or(f64::INFINITY);
        }
        let limit_q = (opts.max_align_shift as i32) * 4;
        let stages: &[(i32, i32)] = if spec.is_xtrans {
            &[(8, 2), (4, 1), (2, 1), (1, 1)]
        } else {
            &[(4, 1), (2, 1), (1, 1)]
        };
        for &(step_q, rad) in stages {
            let (cx, cy) = best_q;
            let mut cands = Vec::with_capacity(24);
            for oy in -rad..=rad {
                let qy = cy + oy * step_q;
                if qy < -limit_q || qy > limit_q {
                    continue;
                }
                for ox in -rad..=rad {
                    if ox == 0 && oy == 0 {
                        continue;
                    }
                    let qx = cx + ox * step_q;
                    if qx < -limit_q || qx > limit_q {
                        continue;
                    }
                    cands.push([qx, qy]);
                }
            }
            let scores = self.score_burst_cands(ctx, alt_pair, &cands, scratch, timings)?;
            for (&[qx, qy], &sc_opt) in cands.iter().zip(&scores) {
                if let Some(sc) = sc_opt
                    && sc + BURST_SUBPIXEL_IMPROVE_EPS < best_score
                {
                    best_score = sc;
                    best_q = (qx, qy);
                }
            }
        }
        Ok(best_q)
    }

    /// Execute GPU-accelerated Burst HDR alignment (integer or quarter-pixel
    /// sub-pixel) and robust ghost-rejected merge over pre-linearized `f32`
    /// Bayer or 6×6 X-Trans CFA frames using default automatic 2D tiling.
    pub fn merge_burst_f32(
        &self,
        dims: (u32, u32),
        cfa: (CfaPattern, Option<GpuXTransPattern>),
        frames: &[GpuBurstFrameF32<'_>],
        options: &GpuBurstOptions,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuBurstOutput> {
        self.merge_burst_f32_tiled(dims, cfa, frames, options, GpuTileConfig::default(), budget)
    }

    /// Execute GPU-accelerated Burst HDR align+merge across seam-free 2D tiles
    /// governed by `config` and `budget`, streaming one alternate frame at a
    /// time so GPU VRAM stays `O(tile_px)` independent of `frames.len()`.
    pub fn merge_burst_f32_tiled(
        &self,
        dims: (u32, u32),
        cfa: (CfaPattern, Option<GpuXTransPattern>),
        frames: &[GpuBurstFrameF32<'_>],
        options: &GpuBurstOptions,
        config: GpuTileConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuBurstOutput> {
        budget.validate()?;
        options.validate()?;
        config.validate()?;
        let (pattern, xtrans_opt) = cfa;
        let (is_xtrans, xtrans_bits) = if pattern == CfaPattern::XTrans6x6 {
            let xp = xtrans_opt.unwrap_or(GpuXTransPattern::STANDARD);
            xp.validate()?;
            (true, xp.as_vec4_u32())
        } else {
            if xtrans_opt.is_some() {
                return Err(ImgError::malformed(
                    "GPU burst xtrans pattern must be None for non-X-Trans CFA",
                    None,
                ));
            }
            let _ = bayer_pattern_xor(pattern)?;
            (false, [0; 4])
        };
        let n = frames.len();
        if n == 0 {
            return Err(ImgError::malformed(
                "GPU burst must contain at least 1 frame",
                None,
            ));
        }
        if n > MAX_GPU_BURST_FRAMES {
            return Err(ImgError::malformed_bounds(
                "GPU burst exceeds MAX_GPU_BURST_FRAMES",
                None,
                MAX_GPU_BURST_FRAMES as u64,
                n as u64,
            ));
        }
        budget.check_frames(n as u32)?;
        let ref_idx = options.reference_index;
        if ref_idx >= n {
            return Err(ImgError::malformed_bounds(
                "GPU burst reference_index out of range",
                None,
                n as u64,
                ref_idx as u64,
            ));
        }
        let (w, h) = dims;
        let px_u64 = budget.check_dimensions(w, h)?;
        let ref_ev = frames[ref_idx].exposure_ev;
        if !ref_ev.is_finite() || ref_ev.abs() > MAX_GPU_BURST_EV_ABS {
            return Err(ImgError::malformed(
                format!(
                    "GPU burst frame {ref_idx} exposure_ev must be finite and in [-16.0, 16.0]"
                ),
                None,
            ));
        }
        let mut metas = Vec::with_capacity(n);
        for (i, f) in frames.iter().enumerate() {
            if !f.exposure_ev.is_finite() || f.exposure_ev.abs() > MAX_GPU_BURST_EV_ABS {
                return Err(ImgError::malformed(
                    format!("GPU burst frame {i} exposure_ev must be finite and in [-16.0, 16.0]"),
                    None,
                ));
            }
            if !f.clip_level.is_finite()
                || f.clip_level <= 0.0
                || f64::from(f.clip_level) > BURST_MAX_SAMPLE
            {
                return Err(ImgError::malformed(
                    format!("GPU burst frame {i} clip_level must be finite and in (0.0, 1.0e12]"),
                    None,
                ));
            }
            if !f.quant_var.is_finite() || !(0.0..=1.0).contains(&f.quant_var) {
                return Err(ImgError::malformed(
                    format!("GPU burst frame {i} quant_var must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
            if f.samples.len() as u64 != px_u64 {
                return Err(ImgError::malformed_bounds(
                    format!("GPU burst frame {i} sample length mismatch"),
                    None,
                    px_u64,
                    f.samples.len() as u64,
                ));
            }
            let clip = f64::from(f.clip_level);
            let gain = 2.0f64.powf(f64::from(f.exposure_ev) - f64::from(ref_ev));
            let inv_gain = 1.0 / gain;
            metas.push(GpuBurstFrameMeta {
                clip: f.clip_level,
                inv_clip: clamp_f64_to_f32(1.0 / clip, 0.0, 1.0e38),
                gain: clamp_f64_to_f32(gain, 0.0, 1.0e30),
                inv_gain: clamp_f64_to_f32(inv_gain, 0.0, 1.0e30),
                sigma_scale: clamp_f64_to_f32(clip * inv_gain, 1.0e-15, 1.0e20),
                gain_over_clip: clamp_f64_to_f32(gain / clip, 0.0, 1.0e30),
                quant_var: f.quant_var,
                qx: 0,
                qy: 0,
                dx: 0,
                dy: 0,
                use_subpixel: false,
            });
        }

        let single_frame = n == 1;
        let use_blocks = !single_frame && options.ghost_rejection > 0.0 && options.block_size >= 2;
        let do_align = !single_frame && options.max_align_shift > 0;
        let interp_halo = if do_align && options.subpixel_align {
            if is_xtrans { 3 } else { 2 }
        } else {
            0
        };
        let t_hi = f64::from(options.clip_threshold);
        let t_lo = (t_hi * (1.0 - BURST_CLIP_FEATHER_FRAC)).min(t_hi);
        let inv_g = if options.ghost_rejection > 0.0 {
            (1.0 / f64::from(options.ghost_rejection)).min(1.0e29)
        } else {
            1.0
        };
        let spec = GpuBurstSpec {
            w,
            h,
            is_xtrans,
            xtrans_bits,
            use_blocks,
            do_align,
            bs: options.block_size,
            fbw: if use_blocks {
                w.div_ceil(options.block_size)
            } else {
                1
            },
            fbh: if use_blocks {
                h.div_ceil(options.block_size)
            } else {
                1
            },
            shift_halo: if do_align {
                options.max_align_shift + interp_halo
            } else {
                0
            },
            t_lo: t_lo as f32,
            t_hi: options.clip_threshold,
            ghost: options.ghost_rejection,
            read_var: (f64::from(options.read_noise) * f64::from(options.read_noise)) as f32,
            shot_k: options.shot_noise,
            edges: [
                (1.8 * inv_g) as f32,
                (3.6 * inv_g) as f32,
                (3.0 * inv_g) as f32,
                (6.0 * inv_g) as f32,
                (2.5 * inv_g) as f32,
                (5.0 * inv_g) as f32,
            ],
        };

        let host_out_bytes = px_u64
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("gpu_burst_host_out", Some(px_u64), Some(4)))?;
        budget.check_alloc_bytes(host_out_bytes)?;
        let rem_live = budget.max_live_bytes.saturating_sub(host_out_bytes);
        let rem_total = budget.max_total_bytes.saturating_sub(host_out_bytes);
        if rem_live == 0 {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                host_out_bytes.saturating_add(1),
            ));
        }
        if rem_total == 0 {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                budget.max_total_bytes,
                host_out_bytes.saturating_add(1),
            ));
        }
        let mut gpu_budget = self.effective_budget(budget);
        gpu_budget.max_live_bytes = gpu_budget.max_live_bytes.min(rem_live);
        gpu_budget.max_total_bytes = gpu_budget.max_total_bytes.min(rem_total);
        if let Some(cap) = config.max_tile_vram_bytes {
            gpu_budget.max_live_bytes = gpu_budget.max_live_bytes.min(cap);
        }
        let vram_cap = gpu_budget.max_live_bytes.min(gpu_budget.max_total_bytes);
        let plan = self.plan_burst_tiles(
            &spec,
            config,
            vram_cap,
            rem_live.min(rem_total),
            single_frame,
        )?;

        let _ = self.burst_merge_pipeline();
        if do_align {
            let _ = self.burst_align_pipeline();
        }

        let px_usize = usize::try_from(px_u64)
            .map_err(|_| ImgError::overflow("gpu_burst_px_usize", Some(px_u64), None))?;
        let mut out_samples = try_alloc_host_filled(px_usize, 0.0f32, budget)?;
        let mut scratch = try_alloc_host_filled(plan.max_alt_px, 0.0f32, budget)?;

        let ledger = GpuVramLedger::new();
        let t_alloc = Instant::now();
        let st_dst = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let st_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let u_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let bufs = GpuBurstBufs {
            ref_buf: self.alloc_buffer(
                &ledger,
                "libimg-burst-ref",
                plan.ref_bytes,
                st_dst,
                BufAllocOpts::STORAGE,
                &gpu_budget,
            )?,
            alt_buf: self.alloc_buffer(
                &ledger,
                "libimg-burst-alt",
                plan.alt_bytes,
                st_dst,
                BufAllocOpts::STORAGE,
                &gpu_budget,
            )?,
            blk_buf: self.alloc_buffer(
                &ledger,
                "libimg-burst-blk",
                plan.blk_bytes,
                wgpu::BufferUsages::STORAGE,
                BufAllocOpts::STORAGE,
                &gpu_budget,
            )?,
            acc_buf: self.alloc_buffer(
                &ledger,
                "libimg-burst-acc",
                plan.acc_bytes,
                wgpu::BufferUsages::STORAGE,
                BufAllocOpts::STORAGE,
                &gpu_budget,
            )?,
            out_buf: self.alloc_buffer(
                &ledger,
                "libimg-burst-out",
                plan.out_bytes,
                st_src,
                BufAllocOpts::STORAGE,
                &gpu_budget,
            )?,
            stats_buf: self.alloc_buffer(
                &ledger,
                "libimg-burst-stats",
                BURST_STATS_BYTES,
                st_dst | wgpu::BufferUsages::COPY_SRC,
                BufAllocOpts::STORAGE,
                &gpu_budget,
            )?,
            rb_buf: self.alloc_buffer(
                &ledger,
                "libimg-burst-rb",
                plan.rb_bytes,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::HOST_OR_UNIFORM,
                &gpu_budget,
            )?,
            merge_u_a: self.alloc_buffer(
                &ledger,
                "libimg-burst-ua",
                BURST_MERGE_UNIFORM_BYTES,
                u_usage,
                BufAllocOpts::HOST_OR_UNIFORM,
                &gpu_budget,
            )?,
            merge_u_b: self.alloc_buffer(
                &ledger,
                "libimg-burst-ub",
                BURST_MERGE_UNIFORM_BYTES,
                u_usage,
                BufAllocOpts::HOST_OR_UNIFORM,
                &gpu_budget,
            )?,
            align_u: if do_align {
                Some(self.alloc_buffer(
                    &ledger,
                    "libimg-burst-au",
                    BURST_ALIGN_UNIFORM_BYTES,
                    u_usage,
                    BufAllocOpts::HOST_OR_UNIFORM,
                    &gpu_budget,
                )?)
            } else {
                None
            },
            cands_buf: if do_align {
                Some(self.alloc_buffer(
                    &ledger,
                    "libimg-burst-cands",
                    plan.cand_bytes,
                    st_dst,
                    BufAllocOpts::STORAGE,
                    &gpu_budget,
                )?)
            } else {
                None
            },
            scores_buf: if do_align {
                Some(self.alloc_buffer(
                    &ledger,
                    "libimg-burst-scores",
                    plan.cand_bytes,
                    st_src,
                    BufAllocOpts::STORAGE,
                    &gpu_budget,
                )?)
            } else {
                None
            },
        };
        let mut timings = [t_alloc.elapsed(), Duration::ZERO, Duration::ZERO];
        let single_tile = plan.tx == 1 && plan.ty == 1;
        let ref_samples = frames[ref_idx].samples;
        let ref_meta = metas[ref_idx];
        if single_tile {
            let t_up = Instant::now();
            let rb: &[u8] = bytemuck::cast_slice(ref_samples);
            self.queue.write_buffer(&bufs.ref_buf.buffer, 0, rb);
            ledger.record_h2d(rb.len() as u64);
            timings[0] += t_up.elapsed();
        }

        let mut shifts = vec![(0i32, 0i32); n];
        let mut shifts_f32 = vec![(0.0f32, 0.0f32); n];
        if do_align {
            let period_q = if is_xtrans { 24 } else { 8 };
            let actx = BurstAlignCtx {
                ledger: &ledger,
                spec: &spec,
                plan: &plan,
                bufs: &bufs,
                ref_samples,
                ref_meta: &ref_meta,
            };
            for fi in 0..n {
                if fi == ref_idx {
                    continue;
                }
                if single_tile {
                    let t_up = Instant::now();
                    let ab: &[u8] = bytemuck::cast_slice(frames[fi].samples);
                    self.queue.write_buffer(&bufs.alt_buf.buffer, 0, ab);
                    ledger.record_h2d(ab.len() as u64);
                    timings[0] += t_up.elapsed();
                }
                let am = metas[fi];
                let (qx, qy) = self.align_burst_frame(
                    &actx,
                    (frames[fi].samples, &am),
                    options,
                    &mut scratch,
                    &mut timings,
                )?;
                let fx = (qx as f32) * 0.25;
                let fy = (qy as f32) * 0.25;
                let exact_phase = qx.rem_euclid(period_q) == 0 && qy.rem_euclid(period_q) == 0;
                metas[fi].qx = qx;
                metas[fi].qy = qy;
                metas[fi].dx = if exact_phase {
                    qx / 4
                } else {
                    fx.round() as i32
                };
                metas[fi].dy = if exact_phase {
                    qy / 4
                } else {
                    fy.round() as i32
                };
                metas[fi].use_subpixel = options.subpixel_align && !exact_phase;
                shifts[fi] = (metas[fi].dx, metas[fi].dy);
                shifts_f32[fi] = (fx, fy);
            }
        }

        let mut clipped_ref_pixels = 0u64;
        let mut recovered_highlight_pixels = 0u64;
        let mut ghost_rejected_samples = 0u64;
        let mut max_scene_value = 0.0f32;
        let zero_stats = [0u8; 16];

        for ty in 0..plan.ty {
            let iy0 = ty * plan.ih;
            let ih = (h - iy0).min(plan.ih);
            for tx in 0..plan.tx {
                let ix0 = tx * plan.iw;
                let iw = (w - ix0).min(plan.iw);
                let inner = GpuTileRect {
                    x: ix0,
                    y: iy0,
                    width: iw,
                    height: ih,
                };
                let (blk_lo_x, blk_lo_y, blk_tw, blk_th, ref_rect) = if use_blocks {
                    let blx = (ix0 / spec.bs).saturating_sub(1);
                    let bly = (iy0 / spec.bs).saturating_sub(1);
                    let bhx = ((ix0 + iw - 1) / spec.bs + 2).min(spec.fbw);
                    let bhy = ((iy0 + ih - 1) / spec.bs + 2).min(spec.fbh);
                    let rx0 = blx * spec.bs;
                    let ry0 = bly * spec.bs;
                    let rx1 = (bhx * spec.bs).min(w);
                    let ry1 = (bhy * spec.bs).min(h);
                    (
                        blx,
                        bly,
                        bhx - blx,
                        bhy - bly,
                        GpuTileRect {
                            x: rx0,
                            y: ry0,
                            width: rx1 - rx0,
                            height: ry1 - ry0,
                        },
                    )
                } else {
                    (0, 0, 1, 1, inner)
                };
                let alt_rect = if single_frame {
                    GpuTileRect {
                        x: 0,
                        y: 0,
                        width: 1,
                        height: 1,
                    }
                } else {
                    expand_rect(ref_rect, spec.shift_halo, w, h)
                };
                let tg = BurstMergeTileGeom {
                    inner,
                    ref_rect,
                    alt_rect,
                    blk_lo_x,
                    blk_lo_y,
                    blk_tw,
                    blk_th,
                };
                let in_wg = (
                    iw.div_ceil(WORKGROUP_EDGE_2D),
                    ih.div_ceil(WORKGROUP_EDGE_2D),
                );
                let tile_out_bytes = (u64::from(iw) * u64::from(ih)) * 4;

                let t_up = Instant::now();
                if !single_tile {
                    let rs = copy_rect_f32(ref_samples, w, h, ref_rect, &mut scratch);
                    let rb: &[u8] = bytemuck::cast_slice(rs);
                    self.queue.write_buffer(&bufs.ref_buf.buffer, 0, rb);
                    ledger.record_h2d(rb.len() as u64);
                }
                self.queue
                    .write_buffer(&bufs.stats_buf.buffer, 0, &zero_stats);
                let u_init =
                    encode_burst_merge_uniform(&spec, &tg, &ref_meta, &ref_meta, 0, single_frame);
                self.queue.write_buffer(&bufs.merge_u_a.buffer, 0, &u_init);
                ledger.record_h2d((zero_stats.len() + u_init.len()) as u64);
                timings[0] += t_up.elapsed();

                let t_sh = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("libimg-burst-init-enc"),
                    });
                self.dispatch_burst_merge_pass(
                    &mut enc,
                    &ledger,
                    &bufs,
                    &bufs.merge_u_a.buffer,
                    in_wg,
                    "libimg-burst-init",
                );
                if single_frame {
                    enc.copy_buffer_to_buffer(
                        &bufs.out_buf.buffer,
                        0,
                        &bufs.rb_buf.buffer,
                        0,
                        tile_out_bytes,
                    );
                    enc.copy_buffer_to_buffer(
                        &bufs.stats_buf.buffer,
                        0,
                        &bufs.rb_buf.buffer,
                        tile_out_bytes,
                        BURST_STATS_BYTES,
                    );
                }
                self.queue.submit(Some(enc.finish()));
                timings[1] += t_sh.elapsed();

                if !single_frame {
                    let blk_wg = (
                        blk_tw.div_ceil(WORKGROUP_EDGE_2D),
                        blk_th.div_ceil(WORKGROUP_EDGE_2D),
                    );
                    for (fi, frame) in frames.iter().enumerate() {
                        if fi == ref_idx {
                            continue;
                        }
                        let am = &metas[fi];
                        let t_up = Instant::now();
                        let als = copy_rect_f32(frame.samples, w, h, alt_rect, &mut scratch);
                        let ab: &[u8] = bytemuck::cast_slice(als);
                        self.queue.write_buffer(&bufs.alt_buf.buffer, 0, ab);
                        let mut h2d = ab.len() as u64;
                        if use_blocks {
                            let u_blk =
                                encode_burst_merge_uniform(&spec, &tg, &ref_meta, am, 1, false);
                            self.queue.write_buffer(&bufs.merge_u_a.buffer, 0, &u_blk);
                            h2d += u_blk.len() as u64;
                        }
                        let u_acc = encode_burst_merge_uniform(&spec, &tg, &ref_meta, am, 2, false);
                        self.queue.write_buffer(&bufs.merge_u_b.buffer, 0, &u_acc);
                        h2d += u_acc.len() as u64;
                        ledger.record_h2d(h2d);
                        timings[0] += t_up.elapsed();

                        let t_sh = Instant::now();
                        let mut enc =
                            self.device
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("libimg-burst-alt-enc"),
                                });
                        if use_blocks {
                            self.dispatch_burst_merge_pass(
                                &mut enc,
                                &ledger,
                                &bufs,
                                &bufs.merge_u_a.buffer,
                                blk_wg,
                                "libimg-burst-blk",
                            );
                        }
                        self.dispatch_burst_merge_pass(
                            &mut enc,
                            &ledger,
                            &bufs,
                            &bufs.merge_u_b.buffer,
                            in_wg,
                            "libimg-burst-acc",
                        );
                        self.queue.submit(Some(enc.finish()));
                        timings[1] += t_sh.elapsed();
                    }

                    let t_up = Instant::now();
                    let u_fin =
                        encode_burst_merge_uniform(&spec, &tg, &ref_meta, &ref_meta, 3, false);
                    self.queue.write_buffer(&bufs.merge_u_a.buffer, 0, &u_fin);
                    ledger.record_h2d(u_fin.len() as u64);
                    timings[0] += t_up.elapsed();

                    let t_sh = Instant::now();
                    let mut enc =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("libimg-burst-fin-enc"),
                            });
                    self.dispatch_burst_merge_pass(
                        &mut enc,
                        &ledger,
                        &bufs,
                        &bufs.merge_u_a.buffer,
                        in_wg,
                        "libimg-burst-fin",
                    );
                    enc.copy_buffer_to_buffer(
                        &bufs.out_buf.buffer,
                        0,
                        &bufs.rb_buf.buffer,
                        0,
                        tile_out_bytes,
                    );
                    enc.copy_buffer_to_buffer(
                        &bufs.stats_buf.buffer,
                        0,
                        &bufs.rb_buf.buffer,
                        tile_out_bytes,
                        BURST_STATS_BYTES,
                    );
                    self.queue.submit(Some(enc.finish()));
                    timings[1] += t_sh.elapsed();
                }

                let t_wait = Instant::now();
                self.poll_wait()?;
                timings[1] += t_wait.elapsed();

                let total_rb = tile_out_bytes + BURST_STATS_BYTES;
                let out_len = tile_out_bytes as usize;
                let t_rb = Instant::now();
                self.map_read_with(
                    &ledger,
                    &bufs.rb_buf.buffer,
                    total_rb,
                    total_rb as usize,
                    |raw| {
                        let iwu = iw as usize;
                        let row_b = iwu * 4;
                        let wu = w as usize;
                        for ry in 0..ih as usize {
                            let dst_off = (iy0 as usize + ry) * wu + ix0 as usize;
                            let dst_b: &mut [u8] =
                                bytemuck::cast_slice_mut(&mut out_samples[dst_off..dst_off + iwu]);
                            dst_b.copy_from_slice(&raw[ry * row_b..(ry + 1) * row_b]);
                        }
                        let mut st = [0u32; 4];
                        bytemuck::cast_slice_mut(&mut st)
                            .copy_from_slice(&raw[out_len..out_len + 16]);
                        clipped_ref_pixels += u64::from(st[0]);
                        recovered_highlight_pixels += u64::from(st[1]);
                        ghost_rejected_samples += u64::from(st[2]);
                        let tile_max = f32::from_bits(st[3]);
                        if tile_max.is_finite() && tile_max > max_scene_value {
                            max_scene_value = tile_max;
                        }
                        Ok(())
                    },
                )?;
                timings[2] += t_rb.elapsed();
            }
        }

        drop(bufs);
        let transfer = ledger.snapshot();
        Ok(GpuBurstOutput {
            width: w,
            height: h,
            samples: out_samples,
            stats: GpuBurstStats {
                frame_count: n,
                reference_index: ref_idx,
                reference_ev: ref_ev,
                max_scene_value,
                clipped_ref_pixels,
                recovered_highlight_pixels,
                ghost_rejected_samples,
                frame_shifts: shifts,
                frame_shifts_f32: shifts_f32,
                tiles_x: plan.tx,
                tiles_y: plan.ty,
            },
            telemetry: GpuStageTelemetry {
                t_upload_ns: elapsed_ns_nonzero(timings[0]),
                t_shader_ns: elapsed_ns_nonzero(timings[1]),
                t_gpu_ns: None,
                t_readback_ns: elapsed_ns_nonzero(timings[2]),
                used_timestamp_query: false,
                used_zero_copy: false,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        })
    }
}

struct BurstAlignCtx<'a> {
    ledger: &'a Arc<GpuVramLedger>,
    spec: &'a GpuBurstSpec,
    plan: &'a GpuBurstTilePlan,
    bufs: &'a GpuBurstBufs,
    ref_samples: &'a [f32],
    ref_meta: &'a GpuBurstFrameMeta,
}

type WorkspacePrepKey = (u32, u32, GpuImageFormat, [u32; 2], [u32; 2], [u32; 2], u64);

/// Persistent, device-bound buffer and prepared-program workspace for repeated
/// [`WgpuBackend::run_graph_rgba_f32_in_workspace`] calls.
///
/// Retains the input, ping/pong, `MaskedLerp` base, multi-pass scratch, and
/// `MAP_READ` readback staging buffers alongside cached `CubeLut`, `SoftProof`,
/// kernel-weight, fused `mega_data`, and chunk-uniform buffers. Warm calls
/// with the same [`GpuGraph`] and frame dimensions execute with zero new GPU
/// buffer allocations, zero auxiliary/uniform re-uploads, one command-encoder
/// submission, and one `poll_wait` cycle.
///
/// Tighter subsequent [`ResourceBudget`]s automatically evict oversized or
/// unused retained buffers (or clear and fall back to the two-phase
/// drop-before-readback path when readback staging cannot coexist with
/// `estimated_peak_bytes`). Dropping the workspace (or calling
/// [`Self::clear`]) immediately destroys every retained GPU buffer.
pub struct GpuGraphWorkspace {
    owner_backend_id: u64,
    tile_config: GpuTileConfig,
    in_buf: Option<TrackedGpuBuffer>,
    ping: Option<TrackedGpuBuffer>,
    pong: Option<TrackedGpuBuffer>,
    mask_base: Option<TrackedGpuBuffer>,
    scratch: GraphScratchBufs,
    rb_buf: Option<TrackedGpuBuffer>,
    cached_graph: Option<GpuGraph>,
    cached_aux: CachedOpBuffers,
    cached_prepared: Option<(WorkspacePrepKey, Vec<PreparedGraphOp>)>,
    ledger: Arc<GpuVramLedger>,
    // Must stay last so every retained `TrackedGpuBuffer` drops before
    // `DeviceLease::drop` acquires `WGPU_LOADER_LIFECYCLE_LOCK`.
    _device_lease: Arc<DeviceLease>,
}

impl GpuGraphWorkspace {
    /// Return the total GPU buffer bytes currently retained by this workspace.
    #[inline]
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        self.ledger.live_bytes.load(Ordering::Relaxed)
    }

    /// Return the tuning-derived [`GpuTileConfig`] bound to this workspace.
    #[inline]
    #[must_use]
    pub const fn tile_config(&self) -> GpuTileConfig {
        self.tile_config
    }

    /// Replace the [`GpuTileConfig`] bound to this workspace after validation.
    pub fn set_tile_config(&mut self, config: GpuTileConfig) -> ImgResult<()> {
        config.validate()?;
        self.tile_config = config;
        Ok(())
    }

    /// Return the `(pointwise, horiz, geometry)` 2D workgroups baked into the
    /// currently cached prepared graph, or `None` when empty/invalidated.
    #[inline]
    #[must_use]
    pub fn cached_workgroups(&self) -> Option<([u32; 2], [u32; 2], [u32; 2])> {
        self.cached_prepared.as_ref().map(|(k, _)| (k.3, k.4, k.5))
    }

    /// Destroy all retained GPU buffers and cached graph programs immediately.
    pub fn clear(&mut self) {
        self.cached_prepared = None;
        self.cached_aux = CachedOpBuffers::default();
        self.cached_graph = None;
        self.rb_buf = None;
        self.scratch = GraphScratchBufs {
            a: None,
            b: None,
            c: None,
            ca: None,
        };
        self.mask_base = None;
        self.pong = None;
        self.ping = None;
        self.in_buf = None;
        self.ledger = GpuVramLedger::new();
    }
}

#[inline]
fn slot_projected_bytes(slot: &Option<TrackedGpuBuffer>, needed: u64) -> u64 {
    match slot {
        Some(b) if b.size >= needed => b.size,
        _ => needed,
    }
}

#[inline]
fn trim_slot(slot: &mut Option<TrackedGpuBuffer>, needed: u64, exact: bool) {
    let drop_it = match slot {
        Some(b) => b.size < needed || (exact && b.size != needed),
        None => false,
    };
    if drop_it {
        *slot = None;
    }
}

impl WgpuBackend {
    /// Create an empty persistent [`GpuGraphWorkspace`] bound to this backend,
    /// seeded with [`Self::recommended_tile_config`].
    #[must_use]
    pub fn create_graph_workspace(&self) -> GpuGraphWorkspace {
        GpuGraphWorkspace {
            owner_backend_id: self.backend_id,
            tile_config: self.recommended_tile_config(),
            in_buf: None,
            ping: None,
            pong: None,
            mask_base: None,
            scratch: GraphScratchBufs {
                a: None,
                b: None,
                c: None,
                ca: None,
            },
            rb_buf: None,
            cached_graph: None,
            cached_aux: CachedOpBuffers::default(),
            cached_prepared: None,
            ledger: GpuVramLedger::new(),
            _device_lease: Arc::clone(&self.device_lease),
        }
    }

    /// Create an empty persistent [`GpuGraphWorkspace`] bound to this backend
    /// with an explicit validated [`GpuTileConfig`] (e.g. derived from
    /// `libimg-hal`'s `TuningProfile` / `GpuDispatchProfile`).
    pub fn create_graph_workspace_with_tile_config(
        &self,
        tile_config: GpuTileConfig,
    ) -> ImgResult<GpuGraphWorkspace> {
        tile_config.validate()?;
        let mut ws = self.create_graph_workspace();
        ws.tile_config = tile_config;
        Ok(ws)
    }

    /// Fast workspace-cache equality check for two already-validated graphs
    /// (called after `plan_with_limits_ext`), short-circuiting shared
    /// `Arc<CubeLut>` and `Arc<SoftProofProgram>` payloads via `Arc::ptr_eq`
    /// so warm calls avoid scanning non-`Eq` `f32` LUT slices.
    fn workspace_graphs_eq(a: &GpuGraph, b: &GpuGraph) -> bool {
        let (GpuGraph { ops: a_ops }, GpuGraph { ops: b_ops }) = (a, b);
        if a_ops.len() != b_ops.len() {
            return false;
        }
        a_ops.iter().zip(b_ops).all(|pair| match pair {
            #[cfg(not(target_arch = "wasm32"))]
            (GpuGraphOp::CubeLut(x), GpuGraphOp::CubeLut(y)) => {
                let GpuCubeLutParams {
                    lut: x_lut,
                    options: x_options,
                } = x.as_ref();
                let GpuCubeLutParams {
                    lut: y_lut,
                    options: y_options,
                } = y.as_ref();
                x_options == y_options && (Arc::ptr_eq(x_lut, y_lut) || x_lut == y_lut)
            }
            #[cfg(not(target_arch = "wasm32"))]
            (GpuGraphOp::SoftProof(x), GpuGraphOp::SoftProof(y)) => {
                let GpuSoftProofParams {
                    program: x_program,
                    premultiplied: x_premultiplied,
                    overlay: x_overlay,
                    emit_delta_e: x_emit_delta_e,
                } = x.as_ref();
                let GpuSoftProofParams {
                    program: y_program,
                    premultiplied: y_premultiplied,
                    overlay: y_overlay,
                    emit_delta_e: y_emit_delta_e,
                } = y.as_ref();
                x_premultiplied == y_premultiplied
                    && x_overlay == y_overlay
                    && x_emit_delta_e == y_emit_delta_e
                    && (Arc::ptr_eq(x_program, y_program) || x_program == y_program)
            }
            #[cfg(not(target_arch = "wasm32"))]
            (GpuGraphOp::StyleProfile(x), GpuGraphOp::StyleProfile(y)) => x.workspace_eq(y),
            (x, y) => x == y,
        })
    }

    fn ensure_workspace_slot(
        &self,
        slot: &mut Option<TrackedGpuBuffer>,
        ledger: &Arc<GpuVramLedger>,
        spec: (&str, u64, wgpu::BufferUsages, BufAllocOpts),
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        let (label, needed, usage, opts) = spec;
        if needed == 0 || slot.as_ref().is_some_and(|b| b.size >= needed) {
            return Ok(());
        }
        *slot = None;
        *slot = Some(self.alloc_buffer(ledger, label, needed, usage, opts, budget)?);
        Ok(())
    }

    /// Execute an `RGBA_F32` [`GpuGraph`] end-to-end reusing persistent GPU
    /// staging, ping/pong, scratch, and fused auxiliary/uniform buffers stored
    /// in `workspace`.
    ///
    /// Per-call `telemetry.transfer.vram_peak_bytes` accounts for all live GPU
    /// bytes retained by `workspace` during the call, `vram_live_bytes` reports
    /// `0` transient leaks (inspect [`GpuGraphWorkspace::reserved_bytes`] for
    /// persistent occupancy), and on warm hits `h2d_bytes` equals only the
    /// uploaded input pixel bytes.
    pub fn run_graph_rgba_f32_in_workspace(
        &self,
        workspace: &mut GpuGraphWorkspace,
        dims: (u32, u32),
        src: &[[f32; 4]],
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        self.run_graph_raw_in_workspace(
            workspace,
            (dims.0, dims.1, GpuImageFormat::RgbaF32),
            (src.len() as u64, bytemuck::cast_slice(src)),
            graph,
            (
                "upload_rgba_f32 pixel count mismatch",
                "run_graph_rgba_f32_in_workspace requires an RgbaF32 graph output",
            ),
            budget,
        )
    }

    /// Execute a normalized single-plane `BayerF32` (or 6×6 X-Trans CFA)
    /// [`GpuGraph`] end-to-end (e.g. `RAW -> StyleProfile -> Geometry`) reusing
    /// persistent GPU buffers and cached aux/uniform programs in `workspace`
    /// (`1` upload, `1` readback, `0` intermediate roundtrips).
    pub fn run_graph_bayer_f32_in_workspace(
        &self,
        workspace: &mut GpuGraphWorkspace,
        dims: (u32, u32),
        src_cfa: &[f32],
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        self.run_graph_raw_in_workspace(
            workspace,
            (dims.0, dims.1, GpuImageFormat::BayerF32),
            (src_cfa.len() as u64, bytemuck::cast_slice(src_cfa)),
            graph,
            (
                "upload_bayer_f32 pixel count mismatch",
                "run_graph_bayer_f32_in_workspace requires an RgbaF32 graph output",
            ),
            budget,
        )
    }

    /// Execute a dimension-preserving `RGBA_F32` [`GpuGraph`] governed by
    /// `workspace.tile_config()`: runs directly inside `workspace` when the
    /// planned [`GpuTilePlan`] fits in a single tile, and otherwise clears
    /// retained workspace slots and executes via [`Self::run_graph_rgba_f32_tiled`].
    pub fn run_graph_rgba_f32_tiled_in_workspace(
        &self,
        workspace: &mut GpuGraphWorkspace,
        dims: (u32, u32),
        src: &[[f32; 4]],
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuTiledOutput> {
        if workspace.owner_backend_id != self.backend_id {
            return Err(ImgError::unsupported(
                "GpuGraphWorkspace was created on a different WgpuBackend device",
                None,
            ));
        }
        let cfg = workspace.tile_config;
        let plan = self.plan_tiled_graph_rgba(dims.0, dims.1, graph, cfg, budget)?;
        if plan.is_single_tile() {
            let mut tile_budget = budget.clone();
            if let Some(cap) = cfg.max_tile_vram_bytes
                && tile_budget.max_live_bytes > cap
            {
                tile_budget.max_live_bytes = cap;
            }
            let out =
                self.run_graph_rgba_f32_in_workspace(workspace, dims, src, graph, &tile_budget)?;
            return Ok(GpuTiledOutput {
                width: out.width,
                height: out.height,
                pixels: out.pixels,
                plan,
                telemetry: out.telemetry,
            });
        }
        workspace.clear();
        self.run_graph_rgba_f32_tiled(dims, src, graph, cfg, budget)
    }

    /// Execute `graph` on a GPU-resident [`GpuImageHandle`] (`BayerF32` or
    /// `RgbaF32`), reusing `workspace`'s persistent ping/pong, scratch, and
    /// cached aux/uniform buffers and returning an exact-sized GPU-resident
    /// [`GpuImageHandle`] with zero CPU readback (`readback_count == 0`).
    ///
    /// On tight budgets where the output handle cannot coexist with the
    /// retained workspace slots, clears `workspace` and delegates to
    /// [`Self::execute_graph`].
    pub fn execute_graph_in_workspace(
        &self,
        workspace: &mut GpuGraphWorkspace,
        input: &GpuImageHandle,
        graph: &GpuGraph,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuImageHandle, GpuStageTelemetry)> {
        if workspace.owner_backend_id != self.backend_id {
            return Err(ImgError::unsupported(
                "GpuGraphWorkspace was created on a different WgpuBackend device",
                None,
            ));
        }
        self.check_handle_owner(input)?;
        budget.validate()?;
        let eff_budget = self.effective_budget(budget);
        let budget = &eff_budget;
        let spec = (input.width, input.height, input.format);
        let (plan, scratch_spec) =
            graph.plan_with_limits_ext(spec, self.plan_limits(false), budget)?;
        self.check_plan_storage_limits(&plan, scratch_spec)?;
        let out_bytes = align_up_copy(plan.output_bytes.max(COPY_ALIGN))?;
        let Some(single_peak) = plan.estimated_peak_bytes.checked_add(out_bytes) else {
            return Err(ImgError::overflow(
                "gpu_workspace_handle_peak_bytes",
                None,
                None,
            ));
        };
        if single_peak > budget.max_live_bytes || single_peak > budget.max_total_bytes {
            workspace.clear();
            return self.execute_graph(input, graph, budget);
        }
        let external_bytes = input
            .byte_len
            .checked_add(out_bytes)
            .ok_or_else(|| ImgError::overflow("gpu_workspace_external_bytes", None, None))?;
        let mut ws_budget = budget.clone();
        ws_budget.max_live_bytes = budget.max_live_bytes.saturating_sub(external_bytes);
        ws_budget.max_total_bytes = budget.max_total_bytes.saturating_sub(external_bytes);

        self.warm_graph_pipelines(graph);
        let t_up = Instant::now();
        let aux_h2d = self.prepare_workspace_slots(
            workspace,
            spec,
            graph,
            (&plan, scratch_spec),
            (0, 0),
            &ws_budget,
        )?;
        let zero_copy = self.resolve_zero_copy(GpuStagingMode::Auto);
        let call_ledger = GpuVramLedger::new();
        let in_res = LedgerReservation::acquire(&call_ledger, input.byte_len, budget)?;
        let ws_res = LedgerReservation::acquire(&call_ledger, workspace.reserved_bytes(), budget)?;
        let out_buf = self.alloc_buffer(
            &call_ledger,
            "libimg-ws-out-handle",
            out_bytes,
            storage_handle_usage(zero_copy),
            BufAllocOpts::STORAGE,
            budget,
        )?;
        if aux_h2d > 0 {
            call_ledger.record_h2d(aux_h2d);
        }
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());

        let (Some(ping), Some((_, prepared))) =
            (workspace.ping.as_ref(), workspace.cached_prepared.as_ref())
        else {
            return Err(ImgError::malformed(
                "internal GpuGraphWorkspace missing required slot",
                None,
            ));
        };
        let _in_guard = input.lock_gpu_read();
        let t_sh = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-ws-exec-handle"),
            });
        let mut ts = TimestampCursor::none();
        let final_slot = self.encode_graph_ops(
            &mut encoder,
            &call_ledger,
            GraphBuffers {
                input: &input.buffer.buffer,
                input_is_rgba: input.format == GpuImageFormat::RgbaF32,
                input_bytes: input.byte_len,
                ping: &ping.buffer,
                pong: workspace.pong.as_ref().map(|b| &b.buffer),
                mask_base: workspace.mask_base.as_ref().map(|b| &b.buffer),
                scratch: workspace.scratch.as_refs(),
                global_guided_grid: None,
            },
            prepared,
            &mut ts,
        )?;
        let active = match final_slot {
            GraphSlot::Input => &input.buffer.buffer,
            GraphSlot::Ping => &ping.buffer,
            GraphSlot::Pong => {
                &workspace
                    .pong
                    .as_ref()
                    .ok_or_else(|| {
                        ImgError::malformed("internal GpuGraph missing pong buffer", None)
                    })?
                    .buffer
            }
        };
        encoder.copy_buffer_to_buffer(active, 0, &out_buf.buffer, 0, plan.output_bytes);
        self.queue.submit([encoder.finish()]);
        self.poll_wait()?;
        let t_shader_ns = elapsed_ns_nonzero(t_sh.elapsed());
        drop(ws_res);
        drop(in_res);
        let transfer = call_ledger.snapshot();
        let handle = GpuImageHandle {
            owner_backend_id: self.backend_id,
            width: plan.output_width,
            height: plan.output_height,
            format: plan.output_format,
            byte_len: plan.output_bytes,
            mappable_primary: zero_copy,
            map_lock: RwLock::new(()),
            buffer: out_buf,
            _device_lease: Arc::clone(&self.device_lease),
        };
        Ok((
            handle,
            GpuStageTelemetry {
                t_upload_ns,
                t_shader_ns,
                t_gpu_ns: None,
                t_readback_ns: 0,
                used_timestamp_query: false,
                used_zero_copy: zero_copy,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        ))
    }

    fn prepare_workspace_slots(
        &self,
        workspace: &mut GpuGraphWorkspace,
        spec: (u32, u32, GpuImageFormat),
        graph: &GpuGraph,
        planned: (&GpuGraphPlan, GraphScratchSpec),
        io_needed: (u64, u64),
        budget: &ResourceBudget,
    ) -> ImgResult<u64> {
        let (width, height, in_fmt) = spec;
        let (plan, scratch_spec) = planned;
        let (in_needed, rb_needed) = io_needed;
        let max_mega = self.max_storage_buffer_bytes();
        let needs_pong = graph_needs_pong(&graph.ops, plan.kernel_steps, max_mega);
        let slot_needed = if needs_pong {
            plan.max_stage_bytes
        } else {
            plan.output_bytes
        };
        let pong_needed = if needs_pong { slot_needed } else { 0 };
        let mask_needed = plan.max_mask_base_bytes;

        let prep_key: WorkspacePrepKey = (
            width,
            height,
            in_fmt,
            self.pointwise_wg,
            self.horiz_wg,
            self.geometry_wg,
            max_mega,
        );
        if !workspace
            .cached_graph
            .as_ref()
            .is_some_and(|cached| Self::workspace_graphs_eq(cached, graph))
        {
            workspace.cached_prepared = None;
            workspace.cached_aux = CachedOpBuffers::default();
            workspace.cached_graph = None;
        } else if workspace
            .cached_prepared
            .as_ref()
            .is_some_and(|(k, _)| *k != prep_key)
        {
            workspace.cached_prepared = None;
        }

        let projected = [
            slot_projected_bytes(&workspace.in_buf, in_needed),
            slot_projected_bytes(&workspace.ping, slot_needed),
            slot_projected_bytes(&workspace.pong, pong_needed),
            slot_projected_bytes(&workspace.mask_base, mask_needed),
            slot_projected_bytes(&workspace.scratch.a, scratch_spec.a),
            slot_projected_bytes(&workspace.scratch.b, scratch_spec.b),
            slot_projected_bytes(&workspace.scratch.c, scratch_spec.c),
            slot_projected_bytes(&workspace.scratch.ca, scratch_spec.ca),
            slot_projected_bytes(&workspace.rb_buf, rb_needed),
            scratch_spec.per_exec_aux,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add);
        let exact_trim =
            projected.is_none_or(|p| p > budget.max_live_bytes || p > budget.max_total_bytes);
        trim_slot(&mut workspace.in_buf, in_needed, exact_trim);
        trim_slot(&mut workspace.ping, slot_needed, exact_trim);
        trim_slot(&mut workspace.pong, pong_needed, exact_trim);
        trim_slot(&mut workspace.mask_base, mask_needed, exact_trim);
        trim_slot(&mut workspace.scratch.a, scratch_spec.a, exact_trim);
        trim_slot(&mut workspace.scratch.b, scratch_spec.b, exact_trim);
        trim_slot(&mut workspace.scratch.c, scratch_spec.c, exact_trim);
        trim_slot(&mut workspace.scratch.ca, scratch_spec.ca, exact_trim);
        trim_slot(&mut workspace.rb_buf, rb_needed, exact_trim);

        // Bound this call's retained + newly allocated bytes to `budget`
        // without charging freed buffers from earlier calls against
        // `budget.max_total_bytes`.
        let retained_before = workspace.reserved_bytes();
        let remaining_total = budget.max_total_bytes.saturating_sub(retained_before);
        let mut alloc_budget = budget.clone();
        alloc_budget.max_total_bytes = workspace
            .ledger
            .total_bytes
            .load(Ordering::Relaxed)
            .saturating_add(remaining_total);

        let h2d_before = workspace.ledger.h2d_bytes.load(Ordering::Relaxed);
        let rw_storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let slot_usage = storage_handle_usage(false);
        let st = wgpu::BufferUsages::STORAGE;
        self.ensure_workspace_slot(
            &mut workspace.in_buf,
            &workspace.ledger,
            ("libimg-ws-in", in_needed, rw_storage, BufAllocOpts::STORAGE),
            &alloc_budget,
        )?;
        self.ensure_workspace_slot(
            &mut workspace.ping,
            &workspace.ledger,
            (
                "libimg-ws-ping",
                slot_needed,
                slot_usage,
                BufAllocOpts::STORAGE,
            ),
            &alloc_budget,
        )?;
        self.ensure_workspace_slot(
            &mut workspace.pong,
            &workspace.ledger,
            (
                "libimg-ws-pong",
                pong_needed,
                slot_usage,
                BufAllocOpts::STORAGE,
            ),
            &alloc_budget,
        )?;
        self.ensure_workspace_slot(
            &mut workspace.mask_base,
            &workspace.ledger,
            (
                "libimg-ws-mask",
                mask_needed,
                rw_storage,
                BufAllocOpts::STORAGE,
            ),
            &alloc_budget,
        )?;
        self.ensure_workspace_slot(
            &mut workspace.scratch.a,
            &workspace.ledger,
            ("libimg-ws-sa", scratch_spec.a, st, BufAllocOpts::STORAGE),
            &alloc_budget,
        )?;
        self.ensure_workspace_slot(
            &mut workspace.scratch.b,
            &workspace.ledger,
            ("libimg-ws-sb", scratch_spec.b, st, BufAllocOpts::STORAGE),
            &alloc_budget,
        )?;
        self.ensure_workspace_slot(
            &mut workspace.scratch.c,
            &workspace.ledger,
            ("libimg-ws-sc", scratch_spec.c, st, BufAllocOpts::STORAGE),
            &alloc_budget,
        )?;
        self.ensure_workspace_slot(
            &mut workspace.scratch.ca,
            &workspace.ledger,
            (
                "libimg-ws-sca",
                scratch_spec.ca,
                st | wgpu::BufferUsages::COPY_SRC,
                BufAllocOpts::STORAGE,
            ),
            &alloc_budget,
        )?;
        self.ensure_workspace_slot(
            &mut workspace.rb_buf,
            &workspace.ledger,
            (
                "libimg-ws-rb",
                rb_needed,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                BufAllocOpts::HOST_OR_UNIFORM,
            ),
            &alloc_budget,
        )?;

        if workspace.cached_prepared.is_none() {
            let built = self.prepare_graph_ops_slice_cached(
                &workspace.ledger,
                (width, height),
                &graph.ops,
                TileExecCtx::full_frame(width, height),
                &alloc_budget,
                Some(&mut workspace.cached_aux),
            )?;
            workspace.cached_prepared = Some((prep_key, built));
            if workspace.cached_graph.is_none() {
                workspace.cached_graph = Some(graph.clone());
            }
        }
        Ok(workspace
            .ledger
            .h2d_bytes
            .load(Ordering::Relaxed)
            .saturating_sub(h2d_before))
    }

    fn run_graph_raw_in_workspace(
        &self,
        workspace: &mut GpuGraphWorkspace,
        spec: (u32, u32, GpuImageFormat),
        input: (u64, &[u8]),
        graph: &GpuGraph,
        errs: (&'static str, &'static str),
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        if workspace.owner_backend_id != self.backend_id {
            return Err(ImgError::unsupported(
                "GpuGraphWorkspace was created on a different WgpuBackend device",
                None,
            ));
        }
        let eff_budget = self.effective_budget(budget);
        let budget = &eff_budget;
        let (width, height, in_fmt) = spec;
        let (src_px, bytes) = input;
        let (len_err, out_err) = errs;
        let px = self.validate_frame_dims(width, height, budget)?;
        if src_px != px {
            return Err(ImgError::malformed_bounds(len_err, None, px, src_px));
        }
        let (plan, scratch_spec) =
            graph.plan_with_limits_ext(spec, self.plan_limits(false), budget)?;
        if plan.output_format != GpuImageFormat::RgbaF32 {
            return Err(ImgError::malformed(out_err, None));
        }
        self.check_plan_storage_limits(&plan, scratch_spec)?;

        let in_needed = align_up_copy((bytes.len() as u64).max(COPY_ALIGN))?;
        let rb_exact = align_up_copy(plan.output_bytes.max(COPY_ALIGN))?;
        let Some(single_peak) = plan.estimated_peak_bytes.checked_add(rb_exact) else {
            return Err(ImgError::overflow("gpu_workspace_peak_bytes", None, None));
        };
        if single_peak > budget.max_live_bytes || single_peak > budget.max_total_bytes {
            workspace.clear();
            return self.run_graph_raw(spec, bytes, graph, out_err, budget);
        }
        // Honor page-aligned staging (e.g. Apple Silicon 16 KiB VM pages) when
        // tuning requests > 64 B alignment and the padded buffer fits the budget
        // and adapter limit; tight budgets keep the exact copy-aligned footprint.
        let mut rb_needed = rb_exact;
        let stage_align = self.tuning.staging_alignment_bytes;
        if stage_align > 64
            && let Ok(aligned) = align_up_pow2(rb_exact, stage_align)
            && aligned <= self.limits.max_buffer_size
            && plan
                .estimated_peak_bytes
                .checked_add(aligned)
                .is_some_and(|p| p <= budget.max_live_bytes && p <= budget.max_total_bytes)
        {
            rb_needed = aligned;
        }
        let out_dims = self.validated_rgba_out_dims(&plan, budget)?;
        self.warm_graph_pipelines(graph);

        let t_up = Instant::now();
        let aux_h2d = self.prepare_workspace_slots(
            workspace,
            spec,
            graph,
            (&plan, scratch_spec),
            (in_needed, rb_needed),
            budget,
        )?;

        let (Some(in_buf), Some(ping), Some(rb_buf), Some((_, prepared))) = (
            workspace.in_buf.as_ref(),
            workspace.ping.as_ref(),
            workspace.rb_buf.as_ref(),
            workspace.cached_prepared.as_ref(),
        ) else {
            return Err(ImgError::malformed(
                "internal GpuGraphWorkspace missing required slot",
                None,
            ));
        };

        let call_ledger = GpuVramLedger::new();
        let ws_res = LedgerReservation::acquire(&call_ledger, workspace.reserved_bytes(), budget)?;
        self.queue.write_buffer(&in_buf.buffer, 0, bytes);
        call_ledger.record_h2d((bytes.len() as u64).saturating_add(aux_h2d));
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());

        let (pixels, t_shader_ns, t_readback_ns) = self.submit_and_readback_rgba_f32(
            &call_ledger,
            GraphBuffers {
                input: &in_buf.buffer,
                input_is_rgba: in_fmt == GpuImageFormat::RgbaF32,
                input_bytes: bytes.len() as u64,
                ping: &ping.buffer,
                pong: workspace.pong.as_ref().map(|b| &b.buffer),
                mask_base: workspace.mask_base.as_ref().map(|b| &b.buffer),
                scratch: workspace.scratch.as_refs(),
                global_guided_grid: None,
            },
            prepared,
            (&rb_buf.buffer, rb_exact, plan.output_bytes),
            out_dims,
        )?;
        drop(ws_res);
        let transfer = call_ledger.snapshot();
        Ok(GpuGraphOutput {
            width: plan.output_width,
            height: plan.output_height,
            pixels,
            telemetry: GpuStageTelemetry {
                t_upload_ns,
                t_shader_ns,
                t_gpu_ns: None,
                t_readback_ns,
                used_timestamp_query: false,
                used_zero_copy: false,
                memory_architecture: self.memory_architecture(),
                transfer,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libimg_ir::{AlphaPrecision, RectU32, from_rect};

    fn sample_rgba(w: u32, h: u32) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let i = (y * 37 + x * 13) % 251;
                out.push([
                    (i as f32) / 251.0,
                    (((i * 3 + 17) % 251) as f32) / 251.0,
                    (((i * 7 + 53) % 251) as f32) / 251.0,
                    1.0,
                ]);
            }
        }
        out
    }

    #[test]
    fn zero_copy_upload_usage_packed_u8_and_concurrent_handle_access() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();

        // Output/readback handles stay MAP_READ-only; upload buffers add MAP_WRITE.
        assert!(storage_upload_usage().contains(wgpu::BufferUsages::MAP_WRITE));
        assert!(storage_upload_usage().contains(wgpu::BufferUsages::MAP_READ));
        assert!(storage_handle_usage(true).contains(wgpu::BufferUsages::MAP_READ));
        assert!(!storage_handle_usage(true).contains(wgpu::BufferUsages::MAP_WRITE));
        assert!(!storage_handle_usage(false).contains(wgpu::BufferUsages::MAP_READ));

        if !gpu.mappable_primary_buffers_enabled() {
            let info = gpu.adapter_info();
            assert_ne!(
                gpu.memory_architecture(),
                GpuMemoryArchitecture::Software,
                "expected MAPPABLE_PRIMARY_BUFFERS on Software adapter {info:?}"
            );
            eprintln!(
                "SKIP zero_copy_upload_usage_packed_u8_and_concurrent_handle_access: \
                 MAPPABLE_PRIMARY_BUFFERS unavailable on {info:?}"
            );
            return;
        }

        // Exercise `execute_chain_packed_u8_zero_copy` for RGB8 & RGBA8, empty & non-empty chains.
        let (w, h) = (19u32, 13u32);
        let stage = GpuStage::OpChain(GpuOpChainParams {
            gain_bias: Some(([1.15, 0.9, 1.05, 1.0], [0.02, -0.01, 0.01, 0.0])),
            ..GpuOpChainParams::default()
        });
        for channels in [3u32, 4u32] {
            let bytes: Vec<u8> = (0..(w * h * channels))
                .map(|i| ((i * 29 + 11) % 256) as u8)
                .collect();
            let input = PackedU8Input {
                width: w,
                height: h,
                channels,
                bytes: &bytes,
            };
            for stages in [&[][..], std::slice::from_ref(&stage)] {
                let zc = gpu
                    .execute_chain_packed_u8_zero_copy(input, stages, &budget)
                    .expect("zero-copy packed u8");
                let staged = gpu
                    .execute_chain_packed_u8(w, h, channels, &bytes, stages, &budget)
                    .expect("staged packed u8");
                assert_eq!(zc.data, staged.data, "ch={channels} len={}", stages.len());
                assert_eq!(zc.stats.vram_live_bytes, 0);
                assert_eq!(zc.stats.readback_count, 1);
            }
        }

        // Verify live buffer usage bits on uploaded vs graph-output zero-copy handles.
        let src = sample_rgba(17, 15);
        let (up_handle, up_tel) = gpu
            .upload_rgba_f32_with_mode(17, 15, &src, GpuStagingMode::ZeroCopy, &budget)
            .expect("zero-copy upload");
        assert!(up_tel.used_zero_copy && up_handle.is_mappable_primary());
        assert!(
            up_handle
                .buffer
                .buffer
                .usage()
                .contains(wgpu::BufferUsages::MAP_WRITE)
        );
        let mut graph = GpuGraph::new();
        graph.push_stage(stage.clone());
        let (out_handle, _) = gpu
            .execute_graph_with_mode(&up_handle, &graph, GpuStagingMode::ZeroCopy, &budget)
            .expect("zero-copy graph");
        assert!(
            out_handle
                .buffer
                .buffer
                .usage()
                .contains(wgpu::BufferUsages::MAP_READ)
        );
        assert!(
            !out_handle
                .buffer
                .buffer
                .usage()
                .contains(wgpu::BufferUsages::MAP_WRITE)
        );
        let (expected_out, _) = gpu.readback_rgba_f32(&out_handle, &budget).unwrap();
        out_handle.destroy();

        // Concurrent readback_rgba_f32 + readback_packed_u8 + execute_graph on a shared
        // mappable_primary `&GpuImageHandle` must serialize cleanly via `map_lock`.
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    for _ in 0..4 {
                        let (px, _) = gpu.readback_rgba_f32(&up_handle, &budget).unwrap();
                        assert_eq!(px, src);
                    }
                });
            }
            s.spawn(|| {
                for _ in 0..4 {
                    let (h_out, _) = gpu
                        .execute_graph_with_mode(
                            &up_handle,
                            &graph,
                            GpuStagingMode::ZeroCopy,
                            &budget,
                        )
                        .unwrap();
                    let (px, _) = gpu.readback_rgba_f32(&h_out, &budget).unwrap();
                    assert_eq!(px, expected_out);
                    h_out.destroy();
                }
            });
            s.spawn(|| {
                for _ in 0..4 {
                    let (u8s, _) = gpu.readback_packed_u8(&up_handle, 4, &budget).unwrap();
                    assert_eq!(u8s.len(), 17 * 15 * 4);
                }
            });
        });
        up_handle.destroy();
    }

    #[test]
    fn graph_plan_exact_mask_compaction_cross_phase_ledger_and_bayer_4bpp() {
        let mut gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let (w, h) = (32u32, 32u32);
        let src = sample_rgba(w, h);
        let mask = from_rect(
            (w, h),
            RectU32::new(4, 4, 16, 16).unwrap(),
            AlphaPrecision::U8,
            &budget,
        )
        .unwrap();

        let mut graph = GpuGraph::new();
        graph.opchain(GpuOpChainParams::default());
        graph.masked_lerp(mask);
        graph.mipmap_2x2(); // shrinks 32x32 -> 16x16, triggering compaction copy

        let plan = graph
            .plan_with_max_wg(
                w,
                h,
                GpuImageFormat::RgbaF32,
                gpu.limits.max_compute_workgroups_per_dimension,
                &budget,
            )
            .unwrap();
        assert_eq!(
            plan.estimated_total_bytes,
            plan.estimated_peak_bytes + plan.output_bytes
        );

        // One byte below peak or total fails in `plan()` before allocating.
        let tight_live = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes - 1,
            max_total_bytes: plan.estimated_total_bytes,
            ..budget
        };
        assert!(matches!(
            graph.plan(w, h, GpuImageFormat::RgbaF32, &tight_live),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));
        let tight_total = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes,
            max_total_bytes: plan.estimated_total_bytes - 1,
            ..budget
        };
        assert!(matches!(
            graph.plan(w, h, GpuImageFormat::RgbaF32, &tight_total),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::TotalBytes,
                ..
            })
        ));

        // Exact `plan` budget succeeds in `execute_graph` (optional timestamps skip cleanly).
        let (in_h, _) = gpu.upload_rgba_f32(w, h, &src, &budget).unwrap();
        let exact_exec = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes,
            max_total_bytes: plan.estimated_total_bytes,
            ..budget
        };
        let (out_h, tel) = gpu.execute_graph(&in_h, &graph, &exact_exec).unwrap();
        assert_eq!(tel.transfer.vram_peak_bytes, plan.estimated_peak_bytes);
        assert!(tel.t_shader_ns >= 1);
        assert!(!tel.used_timestamp_query);
        out_h.destroy();
        in_h.destroy();

        // Cross-phase `run_graph_rgba_f32` includes staged readback in cumulative `max_total_bytes`.
        let rb_extra = if gpu.uses_zero_copy_staging() {
            0
        } else {
            plan.output_bytes
        };
        let run_total = plan.estimated_total_bytes + rb_extra;
        let run_short = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes,
            max_total_bytes: run_total - 1,
            ..budget
        };
        assert!(matches!(
            gpu.run_graph_rgba_f32(w, h, &src, &graph, &run_short),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::TotalBytes,
                ..
            })
        ));
        let run_exact = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes,
            max_total_bytes: run_total,
            ..budget
        };
        let run_out = gpu
            .run_graph_rgba_f32(w, h, &src, &graph, &run_exact)
            .unwrap();
        assert_eq!(run_out.telemetry.transfer.vram_live_bytes, 0);
        assert_eq!(run_out.telemetry.transfer.readback_count, 1);

        // `upload_bayer_f32_with_mode` validates 4 B/px rather than 16 B/px.
        let orig_limit = gpu.limits.max_storage_buffer_binding_size;
        gpu.limits.max_storage_buffer_binding_size = 64 * 4; // fits 8x8 BayerF32, not 8x8 RgbaF32
        let bayer_budget = ResourceBudget {
            max_live_bytes: 64 * 4,
            max_total_bytes: 64 * 4,
            ..budget
        };
        let plane = vec![0.5f32; 64];
        let (bh, _) = gpu
            .upload_bayer_f32_with_mode(8, 8, &plane, GpuStagingMode::Staged, &bayer_budget)
            .expect("8x8 BayerF32 fits 4 B/px limit");
        bh.destroy();
        assert!(gpu.validate_frame_dims(8, 8, &budget).is_err());
        gpu.limits.max_storage_buffer_binding_size = orig_limit;
    }

    #[test]
    fn lazy_pipelines_and_tiled_vs_direct_convolve_parity() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();

        // All 26 specialized pipelines start uninitialized until first use.
        assert!(gpu.masked_lerp.get().is_none());
        assert!(gpu.convolve_h.get().is_none());
        assert!(gpu.convolve_v.get().is_none());
        assert!(gpu.tonemap.get().is_none());
        assert!(gpu.resample_h.get().is_none());
        assert!(gpu.resample_v.get().is_none());
        assert!(gpu.mipmap_2x2.get().is_none());
        assert!(gpu.bayer_demosaic.get().is_none());
        assert!(gpu.highlight_recover.get().is_none());
        assert!(gpu.cfa_denoise.get().is_none());
        assert!(gpu.xtrans_demosaic.get().is_none());
        assert!(gpu.raw_denoise.get().is_none());
        assert!(gpu.ltm_prep.get().is_none());
        assert!(gpu.ltm_box_h.get().is_none());
        assert!(gpu.ltm_box_v.get().is_none());
        assert!(gpu.ltm_apply.get().is_none());
        assert!(gpu.hot_pixel.get().is_none());
        assert!(gpu.bayer_rcd.get().is_none());
        assert!(gpu.bayer_amaze.get().is_none());
        assert!(gpu.guided_highlight.get().is_none());
        assert!(gpu.defringe.get().is_none());
        assert!(gpu.xtrans_directional.get().is_none());
        assert!(gpu.xtrans_markesteijn.get().is_none());
        assert!(gpu.dcp_transform.get().is_none());
        assert!(gpu.burst_align.get().is_none());
        assert!(gpu.burst_merge.get().is_none());
        #[cfg(not(target_arch = "wasm32"))]
        assert!(gpu.cube_lut.get().is_none());
        #[cfg(not(target_arch = "wasm32"))]
        assert!(gpu.icc_softproof.get().is_none());
        assert!(gpu.sharpen.get().is_none());

        assert_eq!(
            gpu.uses_shared_workgroup_convolve(),
            gpu.memory_architecture() != GpuMemoryArchitecture::Software
        );

        // Compile both tiled (`var<workgroup>`) and direct (barrier-free) shaders explicitly and
        // verify parity across shared-memory (r <= 20) and fallback (r = 21) radii and all borders.
        let bgl = [
            bgl_uniform(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, true),
        ];
        let tiled_h = compile_pipeline(&gpu.device, "t-ch", CONVOLVE_H_WGSL, "convolve_h", &bgl);
        let tiled_v = compile_pipeline(&gpu.device, "t-cv", CONVOLVE_V_WGSL, "convolve_v", &bgl);
        let direct_h = compile_pipeline(
            &gpu.device,
            "d-ch",
            CONVOLVE_H_DIRECT_WGSL,
            "convolve_h",
            &bgl,
        );
        let direct_v = compile_pipeline(
            &gpu.device,
            "d-cv",
            CONVOLVE_V_DIRECT_WGSL,
            "convolve_v",
            &bgl,
        );

        let (w, h) = (35u32, 23u32);
        let mut src = sample_rgba(w, h);
        src[17] = [f32::NAN, f32::INFINITY, -0.5, 0.75];
        let bytes = (w * h * 16) as u64;
        let run_pair = |ph: &CompiledPipeline,
                        pv: &CompiledPipeline,
                        weights: &[f32],
                        radius: u32,
                        border: BorderMode|
         -> Vec<[f32; 4]> {
            let ledger = GpuVramLedger::new();
            let sb = gpu
                .upload_storage_bytes(
                    &ledger,
                    "s",
                    bytemuck::cast_slice(&src),
                    wgpu::BufferUsages::empty(),
                    &budget,
                )
                .unwrap();
            let mb = gpu
                .alloc_buffer(
                    &ledger,
                    "m",
                    bytes,
                    storage_handle_usage(false),
                    BufAllocOpts::STORAGE,
                    &budget,
                )
                .unwrap();
            let db = gpu
                .alloc_buffer(
                    &ledger,
                    "d",
                    bytes,
                    storage_handle_usage(false),
                    BufAllocOpts::STORAGE,
                    &budget,
                )
                .unwrap();
            let wb = gpu
                .upload_storage_bytes(
                    &ledger,
                    "w",
                    bytemuck::cast_slice(weights),
                    wgpu::BufferUsages::empty(),
                    &budget,
                )
                .unwrap();
            let rb = gpu
                .alloc_buffer(
                    &ledger,
                    "r",
                    bytes,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    BufAllocOpts::HOST_OR_UNIFORM,
                    &budget,
                )
                .unwrap();
            let chunks = gpu.dispatch_2d_chunks(w, h);
            let mode = border_mode_code(border);
            let cu = gpu
                .upload_chunk_uniforms(&ledger, "u", &chunks, &budget, |ox, oy| {
                    encode_dims_offset_uniform([w, h, radius, mode], ox, oy)
                })
                .unwrap();
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("c") });
            let mut ts = TimestampCursor {
                query_set: None,
                pass_idx: 0,
                total_passes: 0,
            };
            gpu.dispatch_convolve_chunks(
                &mut enc,
                &ledger,
                (ph, "h"),
                (&sb.buffer, &mb.buffer, &wb.buffer),
                &cu,
                &mut ts,
            );
            gpu.dispatch_convolve_chunks(
                &mut enc,
                &ledger,
                (pv, "v"),
                (&mb.buffer, &db.buffer, &wb.buffer),
                &cu,
                &mut ts,
            );
            enc.copy_buffer_to_buffer(&db.buffer, 0, &rb.buffer, 0, bytes);
            gpu.queue.submit(Some(enc.finish()));
            gpu.map_read_rgba_f32_vec(&ledger, &rb.buffer, bytes, (w * h) as usize)
                .unwrap()
        };

        for radius in [1u32, 4, 12, 20, 21] {
            let taps = (radius * 2 + 1) as usize;
            let weights: Vec<f32> = (0..taps)
                .map(|k| ((k + 1) as f32) / ((taps * (taps + 1) / 2) as f32))
                .collect();
            for border in [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect] {
                let a = run_pair(&tiled_h, &tiled_v, &weights, radius, border);
                let b = run_pair(&direct_h, &direct_v, &weights, radius, border);
                for (i, (pa, pb)) in a.iter().zip(&b).enumerate() {
                    for c in 0..4 {
                        assert!(
                            (pa[c] - pb[c]).abs() <= 1e-6,
                            "r={radius} {border:?} px={i} c={c}: {} vs {}",
                            pa[c],
                            pb[c]
                        );
                    }
                }
            }
        }

        // Running a single ToneMap graph initializes only `tonemap`.
        let mut g = GpuGraph::new();
        g.tone_map(ToneMapParams::default()).unwrap();
        let _ = gpu.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
        assert!(gpu.tonemap.get().is_some());
        assert!(gpu.convolve_h.get().is_none());
        assert!(gpu.bayer_demosaic.get().is_none());
        assert!(gpu.cfa_denoise.get().is_none());
        assert!(gpu.xtrans_demosaic.get().is_none());
        assert!(gpu.raw_denoise.get().is_none());
        assert!(gpu.ltm_prep.get().is_none());
        assert!(gpu.ltm_box_h.get().is_none());
        assert!(gpu.ltm_box_v.get().is_none());
        assert!(gpu.ltm_apply.get().is_none());
    }

    #[test]
    fn gpu_tuning_validation_staging_ring_and_xtrans_pattern() {
        let def = GpuTuning::default();
        def.validate().unwrap();
        assert!(
            GpuTuning {
                workgroup_2d: [0, 16],
                ..def
            }
            .validate()
            .is_err()
        );
        assert!(
            GpuTuning {
                workgroup_2d: [64, 64],
                ..def
            }
            .validate()
            .is_err()
        );
        assert!(
            GpuTuning {
                staging_alignment_bytes: 100,
                ..def
            }
            .validate()
            .is_err()
        );
        let unified_t = GpuTuning {
            staging_mode: GpuStagingMode::ZeroCopy,
            staging_ring_bytes: 4 * 1024 * 1024,
            staging_alignment_bytes: 16_384,
            ..def
        };
        assert_eq!(
            unified_t
                .staging_capacity_for(100, GpuMemoryArchitecture::Unified, true)
                .unwrap(),
            16_384
        );
        let disc_t = GpuTuning {
            staging_mode: GpuStagingMode::Staged,
            staging_ring_bytes: 64 * 1024,
            staging_alignment_bytes: 256,
            ..def
        };
        assert_eq!(
            disc_t
                .staging_capacity_for(100, GpuMemoryArchitecture::Discrete, false)
                .unwrap(),
            64 * 1024
        );

        // GpuXTransPattern rejects reserved upper bits, invalid channel index, and missing primary.
        GpuXTransPattern::STANDARD.validate().unwrap();
        let mut bad_bits = GpuXTransPattern::STANDARD;
        bad_bits.bits[2] |= 0x100;
        assert!(bad_bits.validate().is_err());
        let mut bad_ch = GpuXTransPattern::STANDARD.to_rgb_indices();
        bad_ch[0] = 3;
        assert!(GpuXTransPattern::from_rgb_indices(bad_ch).is_err());
        assert!(GpuXTransPattern::from_rgb_indices([1u8; 36]).is_err());

        // Format-mismatch checks in GpuGraph::plan.
        let budget = ResourceBudget::default();
        let mut g_cfa = GpuGraph::new();
        g_cfa.cfa_denoise(GpuCfaDenoiseParams::new(CfaPattern::Rggb));
        assert!(g_cfa.plan(8, 8, GpuImageFormat::RgbaF32, &budget).is_err());
        let mut g_xt = GpuGraph::new();
        g_xt.xtrans_demosaic(GpuXTransDemosaicParams::new(GpuXTransPattern::STANDARD));
        assert!(g_xt.plan(8, 8, GpuImageFormat::RgbaF32, &budget).is_err());
        let mut g_rd = GpuGraph::new();
        g_rd.raw_denoise(GpuRawDenoiseParams::default());
        assert!(g_rd.plan(8, 8, GpuImageFormat::BayerF32, &budget).is_err());

        // Live backend: PinnedStagingRing::for_tuning, workgroup specialization, and budget clamp.
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let adapter_t = GpuTuning::for_adapter(gpu.adapter_info());
        adapter_t.validate().unwrap();
        let ring = PinnedStagingRing::for_tuning(&gpu, &disc_t, 512, 512, &budget).unwrap();
        assert_eq!(ring.upload_capacity, 64 * 1024);
        assert_eq!(ring.readback_capacity, 64 * 1024);
        drop(ring);

        let (w, h) = (19u32, 17u32);
        let src = sample_rgba(w, h);
        let mut g = GpuGraph::new();
        g.color_matrix_3x3([[1.1, -0.05, -0.05], [0.0, 1.0, 0.0], [-0.1, 0.0, 1.1]])
            .tone_map_rolloff(ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::AgXSoft,
                ..ToneMapRolloffParams::default()
            })
            .unwrap();
        let base_out = gpu.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
        let gpu = gpu
            .with_gpu_tuning(GpuTuning {
                workgroup_2d: [8, 8],
                ..def
            })
            .unwrap();
        assert_eq!(gpu.effective_pointwise_workgroup_2d(), [8, 8]);
        let tuned_out = gpu.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
        for (a, b) in base_out.pixels.iter().zip(&tuned_out.pixels) {
            for c in 0..4 {
                assert!((a[c] - b[c]).abs() <= 1e-6);
            }
        }
        let gpu = gpu
            .with_gpu_tuning(GpuTuning {
                workgroup_2d: [16, 16],
                memory_budget_bytes: Some(1024),
                ..def
            })
            .unwrap();
        assert_eq!(gpu.effective_pointwise_workgroup_2d(), [16, 16]);
        assert!(matches!(
            gpu.run_graph_rgba_f32(w, h, &src, &g, &budget),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }

    #[test]
    fn smartraw_graph_plan_exact_vram_budget_and_stage_chain() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let (w, h) = (18u32, 14u32);
        let cfa: Vec<f32> = (0..(w * h))
            .map(|i| ((i * 29) % 101) as f32 / 100.0)
            .collect();

        let mut g = GpuGraph::new();
        g.cfa_denoise(GpuCfaDenoiseParams {
            pattern: CfaPattern::XTrans6x6,
            xtrans: Some(GpuXTransPattern::STANDARD),
            impulse_threshold: 0.25,
            green_equilibration: 0.05, // ignored on X-Trans
            luma_strength: 0.3,
            detail_preserve: 0.4,
        })
        .xtrans_demosaic(GpuXTransDemosaicParams::new(GpuXTransPattern::STANDARD))
        .raw_denoise(GpuRawDenoiseParams {
            luma_strength: 0.2,
            chroma_strength: 0.3,
            detail_preserve: 0.5,
            chroma_balance: 0.1,
        })
        .local_tone_map_rolloff(LocalToneMapRolloffParams {
            radius: 4,
            shadows: 0.2,
            highlights: -0.3,
            ..LocalToneMapRolloffParams::default()
        })
        .unwrap();

        let plan = gpu
            .plan_graph(w, h, GpuImageFormat::BayerF32, &g, &budget)
            .unwrap();
        // 2 CFA passes (impulse + luma) + 1 xtrans + 1 raw_denoise + 7 LTM = 11.
        assert_eq!(plan.kernel_steps, 11);
        let rb_extra = if gpu.uses_zero_copy_staging() {
            0
        } else {
            plan.output_bytes
        };
        let run_total = plan.estimated_total_bytes + rb_extra;
        let peak_short = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes - 1,
            max_total_bytes: run_total,
            ..budget
        };
        assert!(matches!(
            gpu.run_graph_bayer_f32(w, h, &cfa, &g, &peak_short),
            Err(ImgError::BudgetExceeded { .. })
        ));
        let total_short = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes,
            max_total_bytes: run_total - 1,
            ..budget
        };
        assert!(matches!(
            gpu.run_graph_bayer_f32(w, h, &cfa, &g, &total_short),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::TotalBytes,
                ..
            })
        ));
        let exact = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes,
            max_total_bytes: run_total,
            ..budget
        };
        let out = gpu.run_graph_bayer_f32(w, h, &cfa, &g, &exact).unwrap();
        assert_eq!(out.telemetry.transfer.readback_count, 1);
        assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
        assert_eq!(
            out.telemetry.transfer.vram_peak_bytes,
            plan.estimated_peak_bytes
        );

        // Pinned-staging graph execution matches pageable output across consecutive
        // calls (verifying upload re-arm, single readback, and zero residual VRAM).
        let up_bytes = (cfa.len() * 4) as u64;
        let mut ring =
            PinnedStagingRing::for_tuning(&gpu, gpu.tuning(), up_bytes, plan.output_bytes, &budget)
                .unwrap();
        for _ in 0..2 {
            let pin_out = gpu
                .run_graph_bayer_f32_pinned(&mut ring, w, h, &cfa, &g, &budget)
                .unwrap();
            assert_eq!(pin_out.pixels, out.pixels);
            assert_eq!(pin_out.telemetry.transfer.readback_count, 1);
            assert_eq!(pin_out.telemetry.transfer.d2h_bytes, plan.output_bytes);
            assert_eq!(pin_out.telemetry.transfer.vram_live_bytes, 0);
            assert!(!pin_out.telemetry.used_zero_copy);
        }
        ring.destroy();

        // `GpuTuning::for_adapter` leaves aggregate `memory_budget_bytes` unset so
        // multi-buffer graphs exceeding single-buffer `max_buffer_size` still plan
        // when every individual buffer fits `max_storage_buffer_binding_size`.
        let adapter_tuning = GpuTuning::for_adapter(gpu.adapter_info());
        assert_eq!(adapter_tuning.memory_budget_bytes, None);
        let single_lim = gpu
            .limits
            .max_buffer_size
            .min(gpu.limits.max_storage_buffer_binding_size);
        let big_budget = ResourceBudget {
            max_width: 65_536,
            max_height: 65_536,
            max_pixels: 512_000_000,
            max_live_bytes: 8 * 1024 * 1024 * 1024,
            max_total_bytes: 16 * 1024 * 1024 * 1024,
            ..budget
        };
        assert_eq!(
            adapter_tuning.effective_budget(&big_budget).max_live_bytes,
            big_budget.max_live_bytes
        );
        // Pick the largest frame whose single RGBA f32 buffer fits `single_lim` while
        // its multi-buffer SmartRAW peak strictly exceeds `single_lim` (e.g. 3408x2272
        // on 128 MiB-SSBO Lavapipe, or 8256x6192 on >= 1 GiB-SSBO Metal/discrete GPUs).
        if single_lim >= 8256u64 * 6192 * 16 {
            let big_plan = gpu
                .plan_graph(8256, 6192, GpuImageFormat::BayerF32, &g, &big_budget)
                .unwrap();
            assert!(big_plan.max_stage_bytes <= single_lim);
            assert!(big_plan.estimated_peak_bytes > 2 * 1024 * 1024 * 1024);
        } else if single_lim >= 3408u64 * 2272 * 16 {
            let mid_plan = gpu
                .plan_graph(3408, 2272, GpuImageFormat::BayerF32, &g, &big_budget)
                .unwrap();
            assert!(mid_plan.max_stage_bytes <= single_lim);
            assert!(mid_plan.estimated_peak_bytes > single_lim);
            assert!(matches!(
                gpu.plan_graph(8256, 6192, GpuImageFormat::BayerF32, &g, &big_budget),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::LiveBytes,
                    limit,
                    ..
                }) if limit == single_lim
            ));
        }

        // No-op LocalToneMap allocates 0 LTM scratch and runs in 1 step.
        let mut g_noop = GpuGraph::new();
        g_noop
            .local_tone_map(LocalToneMapParams::default())
            .unwrap();
        let noop_plan = g_noop.plan(w, h, GpuImageFormat::RgbaF32, &budget).unwrap();
        assert_eq!(noop_plan.kernel_steps, 1);

        // GpuStage chain execution matches GpuGraph for RawDenoise + LocalToneMap + ToneMapRolloff.
        let src = sample_rgba(w, h);
        let rd = GpuRawDenoiseParams {
            luma_strength: 0.25,
            chroma_strength: 0.35,
            detail_preserve: 0.3,
            chroma_balance: -0.2,
        };
        let ltm = LocalToneMapParams {
            radius: 3,
            shadows: 0.3,
            highlights: -0.2,
            ..LocalToneMapParams::default()
        };
        let ro = ToneMapRolloffParams {
            curve: ToneMapRolloffCurve::FilmicShoulder,
            ..ToneMapRolloffParams::default()
        };
        let stages = [
            GpuStage::raw_denoise(rd).unwrap(),
            GpuStage::local_tone_map(ltm).unwrap(),
            GpuStage::tone_map_rolloff(ro).unwrap(),
        ];
        let chain_out = gpu
            .execute_chain_rgba_f32(w, h, &src, &stages, &budget)
            .unwrap();
        let mut gs = GpuGraph::new();
        for s in stages {
            gs.push_stage(s);
        }
        let graph_out = gpu.run_graph_rgba_f32(w, h, &src, &gs, &budget).unwrap();
        for (a, b) in chain_out.data.iter().zip(&graph_out.pixels) {
            for c in 0..4 {
                assert!((a[c] - b[c]).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn required_halo_rejects_non_finite_defringe_and_step_down_no_overflow() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.05, -0.05] {
            let mut g_red = GpuGraph::new();
            g_red.defringe(GpuDefringeParams {
                lateral_ca_red: bad,
                ..GpuDefringeParams::default()
            });
            assert!(g_red.required_halo(1024, 768).is_err());

            let mut g_blue = GpuGraph::new();
            g_blue.defringe(GpuDefringeParams {
                lateral_ca_blue: bad,
                ..GpuDefringeParams::default()
            });
            assert!(g_blue.required_halo(1024, 768).is_err());
        }
        let mut g_strength = GpuGraph::new();
        g_strength.defringe(GpuDefringeParams {
            strength: f32::NAN,
            ..GpuDefringeParams::default()
        });
        assert!(g_strength.required_halo(1024, 768).is_err());

        let mut g_ok = GpuGraph::new();
        g_ok.defringe(GpuDefringeParams::default());
        assert_eq!(g_ok.required_halo(1024, 768).unwrap(), 0);

        assert_eq!(step_down_tile_units(1), 1);
        assert_eq!(step_down_tile_units(100), 75);
        assert_eq!(step_down_tile_units(u32::MAX), 3_221_225_471);

        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let lut_lin = GpuHsvLut {
            hue_divs: 2,
            sat_divs: 2,
            val_divs: 1,
            encoding: GpuHsvLutEncoding::Linear,
            data: vec![[0.0, 1.0, 1.0]; 4],
        };
        let mut dcp = GpuDcpParams {
            cam_wb_to_srgb: id,
            cam_wb_to_prophoto: id,
            prophoto_to_srgb: id,
            exposure_gain: 1.0,
            illuminant2_weight: 0.5,
            hue_sat_map_1: Some(lut_lin.clone()),
            hue_sat_map_2: Some(lut_lin.clone()),
            look_table: None,
            tone_curve_lut: None,
            clamp_output: false,
        };
        assert!(dcp.validate().is_ok());
        dcp.hue_sat_map_2 = Some(GpuHsvLut {
            encoding: GpuHsvLutEncoding::Srgb,
            ..lut_lin.clone()
        });
        assert!(dcp.validate().is_err());
        dcp.hue_sat_map_2 = Some(GpuHsvLut {
            hue_divs: 3,
            data: vec![[0.0, 1.0, 1.0]; 6],
            ..lut_lin
        });
        assert!(dcp.validate().is_err());
    }

    #[test]
    fn partition_graph_segments_splits_at_storage_cap_and_tracks_pong() {
        let op = GpuGraphOp::OpChain(GpuOpChainParams::default()); // 40 words = 160 B
        let tm = GpuGraphOp::ToneMap(PreparedToneMap::new(ToneMapParams::default())); // 11 words = 44 B
        let sp = GpuSharpenParams::unsharp_mask(1.5, 0.5, 0.0).unwrap();
        let sh = GpuGraphOp::Sharpen(sp);
        let sh_taps_bytes = (u64::from(sp.halo_radius()) * 2 + 1) * 4;

        let pw_ops = vec![op.clone(), tm.clone(), op.clone()];
        let full = partition_graph_segments(&pw_ops, MAX_MEGA_DATA_BYTES);
        assert_eq!(
            full,
            vec![GraphSegment::FusedPointwise {
                start: 0,
                end: 3,
                data_bytes: 160 + 44 + 160,
            }]
        );
        assert!(!segments_need_pong(&pw_ops, &full, 1));

        // Cap fits OpChain + ToneMap (204 B) but not the trailing OpChain (364 B).
        let split = partition_graph_segments(&pw_ops, 204);
        assert_eq!(
            split,
            vec![
                GraphSegment::FusedPointwise {
                    start: 0,
                    end: 2,
                    data_bytes: 204,
                },
                GraphSegment::Single(2),
            ]
        );
        assert!(segments_need_pong(&pw_ops, &split, 2));

        // Cap below any pair emits all singles.
        let singles = partition_graph_segments(&pw_ops, 203);
        assert_eq!(
            singles,
            vec![
                GraphSegment::Single(0),
                GraphSegment::Single(1),
                GraphSegment::Single(2),
            ]
        );

        // Sharpen + trailing pointwise fuses into 1 segment (2 passes, no pong).
        let sh_ops = vec![sh.clone(), op.clone(), tm.clone()];
        let sh_fused = partition_graph_segments(&sh_ops, MAX_MEGA_DATA_BYTES);
        assert_eq!(
            sh_fused,
            vec![GraphSegment::FusedSharpen {
                sharpen_idx: 0,
                end: 3,
                data_bytes: sh_taps_bytes + 160 + 44,
            }]
        );
        assert!(!segments_need_pong(&sh_ops, &sh_fused, 2));

        // Tight cap prevents fusing the trailing ToneMap -> needs pong.
        let sh_split = partition_graph_segments(&sh_ops, sh_taps_bytes + 160);
        assert_eq!(
            sh_split,
            vec![
                GraphSegment::FusedSharpen {
                    sharpen_idx: 0,
                    end: 2,
                    data_bytes: sh_taps_bytes + 160,
                },
                GraphSegment::Single(2),
            ]
        );
        assert!(segments_need_pong(&sh_ops, &sh_split, 3));

        // SeparableConvolve alone still requires pong.
        let conv_ops = vec![GpuGraphOp::SeparableConvolve {
            weights: vec![0.25, 0.5, 0.25],
            border: BorderMode::Clamp,
        }];
        assert!(graph_needs_pong(&conv_ops, 2, MAX_MEGA_DATA_BYTES));
    }

    #[test]
    fn sharpen_mega_shared_workgroup_matches_direct_with_roi() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let bgl = [
            bgl_uniform(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, true),
            bgl_storage(4, true),
        ];
        let sh_shared = compile_pipeline(&gpu.device, "t-sh-shared", SHARPEN_WGSL, "sharpen", &bgl);
        let sh_direct = compile_pipeline(
            &gpu.device,
            "t-sh-direct",
            SHARPEN_DIRECT_WGSL,
            "sharpen",
            &bgl,
        );
        let sm_shared = compile_pipeline(
            &gpu.device,
            "t-sm-shared",
            SHARPEN_MEGA_WGSL,
            "sharpen_mega",
            &bgl,
        );
        let sm_direct = compile_pipeline(
            &gpu.device,
            "t-sm-direct",
            SHARPEN_MEGA_DIRECT_WGSL,
            "sharpen_mega",
            &bgl,
        );

        let (w, h) = (53u32, 41u32);
        let roi = [5u32, 7, 37, 23];
        let src = sample_rgba(w, h);
        let op = GpuOpChainParams {
            gain_bias: Some(([1.15, 0.92, 1.08, 1.0], [0.02, -0.01, 0.03, 0.0])),
            clamp: Some(([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])),
            ..GpuOpChainParams::default()
        };
        let tm = PreparedToneMap::new(ToneMapParams::default());

        // Exercise both shared-memory path (sigma=1.5 -> r=5 <= 20, sigma=6.5 -> r=20)
        // and direct global-memory fallback (sigma=8.0 -> r=24 > 20).
        for (sigma, border, mode) in [
            (1.5f32, BorderMode::Clamp, GpuSharpenMode::OutputLuma),
            (6.5f32, BorderMode::Reflect, GpuSharpenMode::UnsharpMask),
            (8.0f32, BorderMode::Zero, GpuSharpenMode::Clarity),
        ] {
            let sp = GpuSharpenParams {
                mode,
                sigma,
                amount: 0.75,
                threshold: 0.01,
                halo_limit: Some(0.2),
                clamp_output: true,
                border,
            };
            let ops = [
                GpuGraphOp::Sharpen(sp),
                GpuGraphOp::OpChain(op),
                GpuGraphOp::ToneMap(tm),
            ];
            let run_pair =
                |h_pipe: &CompiledPipeline, v_pipe: &CompiledPipeline| -> Vec<[f32; 4]> {
                    let ledger = GpuVramLedger::new();
                    let src_b = gpu
                        .upload_storage_bytes(
                            &ledger,
                            "t-src",
                            bytemuck::cast_slice(&src),
                            wgpu::BufferUsages::empty(),
                            &budget,
                        )
                        .unwrap();
                    let full_bytes = u64::from(w) * u64::from(h) * 16;
                    let out_bytes = u64::from(roi[2]) * u64::from(roi[3]) * 16;
                    let blur_b = gpu
                        .alloc_buffer(
                            &ledger,
                            "t-blur",
                            full_bytes,
                            wgpu::BufferUsages::STORAGE,
                            BufAllocOpts::STORAGE,
                            &budget,
                        )
                        .unwrap();
                    let dst_b = gpu
                        .alloc_buffer(
                            &ledger,
                            "t-dst",
                            out_bytes,
                            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                            BufAllocOpts::STORAGE,
                            &budget,
                        )
                        .unwrap();
                    let rb_b = gpu
                        .alloc_buffer(
                            &ledger,
                            "t-rb",
                            out_bytes,
                            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                            BufAllocOpts::HOST_OR_UNIFORM,
                            &budget,
                        )
                        .unwrap();
                    let (mega, h_chunks, v_chunks) = gpu
                        .prepare_fused_sharpen(&ledger, (w, h, roi), &ops, None, &budget)
                        .unwrap();
                    let mut enc = gpu
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                    let mut ts = TimestampCursor {
                        query_set: None,
                        pass_idx: 0,
                        total_passes: 0,
                    };
                    gpu.dispatch_resample_chunks(
                        &mut enc,
                        &ledger,
                        (h_pipe, "t-h"),
                        (
                            &src_b.buffer,
                            &blur_b.buffer,
                            &src_b.buffer,
                            &mega.buf.buffer,
                        ),
                        &h_chunks,
                        &mut ts,
                    );
                    gpu.dispatch_resample_chunks(
                        &mut enc,
                        &ledger,
                        (v_pipe, "t-v"),
                        (
                            &src_b.buffer,
                            &dst_b.buffer,
                            &blur_b.buffer,
                            &mega.buf.buffer,
                        ),
                        &v_chunks,
                        &mut ts,
                    );
                    enc.copy_buffer_to_buffer(&dst_b.buffer, 0, &rb_b.buffer, 0, out_bytes);
                    gpu.queue.submit(Some(enc.finish()));
                    let raw = gpu
                        .map_read_vec(&ledger, &rb_b.buffer, out_bytes, out_bytes as usize)
                        .unwrap();
                    bytes_to_rgba_f32_vec(&raw, (roi[2] * roi[3]) as usize).unwrap()
                };
            let a = run_pair(&sh_shared, &sm_shared);
            let b = run_pair(&sh_direct, &sm_direct);
            assert_eq!(a.len(), b.len());
            let mut max_diff = 0.0f32;
            for (pa, pb) in a.iter().zip(&b) {
                for c in 0..4 {
                    max_diff = max_diff.max((pa[c] - pb[c]).abs());
                }
            }
            assert_eq!(
                max_diff, 0.0,
                "shared vs direct sharpen_mega mismatch for sigma={sigma} border={border:?} mode={mode:?}"
            );
        }
    }
}
