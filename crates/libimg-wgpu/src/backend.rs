//! Safe `wgpu` compute pipeline runner, GPU-resident ping-pong executor, persistent pinned
//! staging ring, and 3-number + `T_chain(K)` timing & transfer telemetry.

use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::{Duration, Instant};

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_ir::mask::AlphaSlab;
use libimg_ir::opchain::CompiledStage;
use libimg_ir::{CompiledOpChain, MASK_TILE_EDGE, Mask, Op, OpChain, TileState};
use libimg_ops::BorderMode;
use serde::{Deserialize, Serialize};

use crate::shaders::{
    CONVOLVE_H_WGSL, CONVOLVE_V_WGSL, MASKED_LERP_RGBA_F32_WGSL, OPCHAIN_WGSL, RGBA_F32_TO_U8_WGSL,
    RGBA_U8_TO_F32_WGSL, WORKGROUP_EDGE_2D, validate_all_shaders,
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
struct DeviceLease {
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

/// Maximum pixel count addressable by 32-bit packed byte/word shader indices (`<= 2^28 - 1`).
const MAX_GPU_PIXELS: u64 = (1u64 << 28) - 1;

const COPY_ALIGN: u64 = wgpu::COPY_BUFFER_ALIGNMENT;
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
}

impl Default for WgpuConfig {
    fn default() -> Self {
        Self {
            backends: GpuBackendSelection::Primary,
            allow_fallback_adapter: true,
            enable_timestamp_query: true,
        }
    }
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
    /// Currently executes over the persistent host-visible `MAP_WRITE`/`MAP_READ` ring with
    /// explicit `wgpu` staging copies (portable across all WebGPU backends without requiring
    /// non-standard `MAPPABLE_PRIMARY_BUFFERS`).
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

/// GPU-resident compute stage executed over ping-pong `vec4<f32>` `STORAGE` buffers without host
/// readbacks.
#[derive(Debug, Clone, PartialEq)]
pub enum GpuStage {
    /// Fused pointwise `opchain` dispatch.
    OpChain(GpuOpChainParams),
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

    /// Number of compute kernel dispatches contributed by this stage (`2` for separable `H+V`,
    /// `1` for pointwise or non-empty sparse mask).
    pub const fn kernel_count(&self) -> usize {
        match self {
            Self::OpChain(_) | Self::MaskedLerp { .. } => 1,
            Self::SeparableConvolve { .. } => 2,
        }
    }

    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::OpChain(p) => p.validate(),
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
struct GpuVramLedger {
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    total_bytes: AtomicU64,
    h2d_bytes: AtomicU64,
    d2h_bytes: AtomicU64,
    dispatches: AtomicU64,
    readbacks: AtomicU64,
}

impl GpuVramLedger {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn record_alloc(&self, size: u64, budget: &ResourceBudget) -> ImgResult<()> {
        let mut live = self.live_bytes.load(Ordering::Relaxed);
        let next_live = loop {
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
                Ok(_) => break candidate,
                Err(observed) => live = observed,
            }
        };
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

    fn record_free(&self, size: u64) {
        self.live_bytes.fetch_sub(size, Ordering::Relaxed);
    }

    fn record_h2d(&self, bytes: u64) {
        self.h2d_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    fn record_d2h(&self, bytes: u64) {
        self.d2h_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.readbacks.fetch_add(1, Ordering::Relaxed);
    }

    fn record_dispatch(&self) {
        self.dispatches.fetch_add(1, Ordering::Relaxed);
    }

    fn snapshot(&self) -> GpuTransferStats {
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
struct TrackedGpuBuffer {
    buffer: wgpu::Buffer,
    size: u64,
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

struct CompiledPipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

/// Safe `wgpu` compute backend owning a validated device, queue, and pre-compiled WGSL compute
/// pipelines for `libimg`.
pub struct WgpuBackend {
    backend_id: u64,
    adapter_info: GpuAdapterInfo,
    limits: wgpu::Limits,
    cold_init_ns: u64,
    timestamp_query_enabled: bool,
    timestamp_period_ns: f32,
    u8_to_f32: CompiledPipeline,
    opchain: CompiledPipeline,
    masked_lerp: CompiledPipeline,
    convolve_h: CompiledPipeline,
    convolve_v: CompiledPipeline,
    f32_to_u8: CompiledPipeline,
    queue: wgpu::Queue,
    device: wgpu::Device,
    // Must stay last (struct fields drop in declaration order) so every pipeline, queue, and
    // device clone drops before `DeviceLease::drop` acquires `WGPU_LOADER_LIFECYCLE_LOCK` for
    // final device/instance teardown.
    device_lease: Arc<DeviceLease>,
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
        let validate_elapsed = t_validate.elapsed();

        let (adapter_info, timestamp_query_enabled, raw_handles, t_init) = {
            // Declared first so `adapter` (and `instance` on early `Err`) drops under the lock.
            let _loader_guard = lock_loader_lifecycle();
            let t_init = Instant::now();

            let instance = create_instance(config.backends);
            let (adapter, is_fallback) = select_adapter(&instance, config.allow_fallback_adapter)?;
            let adapter_info = build_adapter_info(&adapter, is_fallback);

            let timestamp_query_enabled =
                config.enable_timestamp_query && adapter_info.supports_timestamp_query;
            let required_features = if timestamp_query_enabled {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            };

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

        // Compile all 6 validated compute pipelines inside the cold-init window.
        let u8_to_f32 = compile_pipeline(
            &device,
            "libimg-rgba-u8-to-f32",
            RGBA_U8_TO_F32_WGSL,
            "rgba_u8_to_f32",
            &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
        );
        let opchain = compile_pipeline(
            &device,
            "libimg-opchain",
            OPCHAIN_WGSL,
            "opchain",
            &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
        );
        let masked_lerp = compile_pipeline(
            &device,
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
        );
        let convolve_h = compile_pipeline(
            &device,
            "libimg-convolve-h",
            CONVOLVE_H_WGSL,
            "convolve_h",
            &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, true),
            ],
        );
        let convolve_v = compile_pipeline(
            &device,
            "libimg-convolve-v",
            CONVOLVE_V_WGSL,
            "convolve_v",
            &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, true),
            ],
        );
        let f32_to_u8 = compile_pipeline(
            &device,
            "libimg-rgba-f32-to-u8",
            RGBA_F32_TO_U8_WGSL,
            "rgba_f32_to_u8",
            &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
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
            u8_to_f32,
            opchain,
            masked_lerp,
            convolve_h,
            convolve_v,
            f32_to_u8,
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
            let uni_out = self.execute_chain_packed_u8_pinned(
                &mut ring,
                packed_in,
                req.kernel_stages,
                req.budget,
            )?;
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
        budget.validate()?;
        let pixels = budget.check_dimensions(width, height)?;
        if pixels > MAX_GPU_PIXELS {
            return Err(ImgError::budget_exceeded(
                BudgetKind::Pixels,
                MAX_GPU_PIXELS,
                pixels,
            ));
        }
        let f32_bytes = checked_rgba_f32_bytes(pixels)?;
        self.check_storage_limit(f32_bytes)?;
        Ok(pixels)
    }

    fn check_storage_limit(&self, size: u64) -> ImgResult<()> {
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

    fn alloc_buffer(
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

    fn upload_uniform_bytes(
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

    fn map_read_with<T>(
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

    fn poll_wait(&self) -> ImgResult<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| {
                ImgError::unsupported(format!("wgpu device poll failed: {err}"), None)
            })?;
        Ok(())
    }

    fn dispatch_2d_chunks(&self, width: u32, height: u32) -> Vec<(u32, u32, u32, u32)> {
        let max_wg = self.limits.max_compute_workgroups_per_dimension.max(1);
        let max_px = max_wg
            .saturating_mul(WORKGROUP_EDGE_2D)
            .max(WORKGROUP_EDGE_2D);
        let mut chunks = Vec::new();
        let mut oy = 0u32;
        while oy < height {
            let rem_y = height - oy;
            let span_y = rem_y.min(max_px);
            let wg_y = span_y.div_ceil(WORKGROUP_EDGE_2D);
            let mut ox = 0u32;
            while ox < width {
                let rem_x = width - ox;
                let span_x = rem_x.min(max_px);
                let wg_x = span_x.div_ceil(WORKGROUP_EDGE_2D);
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
        let mut out = Vec::with_capacity(stages.len());
        for stage in stages {
            match stage {
                GpuStage::OpChain(params) => {
                    let mut chunk_uniforms = Vec::with_capacity(chunks_2d.len());
                    for &(ox, oy, wg_x, wg_y) in &chunks_2d {
                        let raw = params.encode_uniform(width, height, ox, oy);
                        let ubuf =
                            self.upload_uniform_bytes(ledger, "libimg-opchain-u", &raw, budget)?;
                        chunk_uniforms.push((ubuf, wg_x, wg_y));
                    }
                    out.push(PreparedStage::OpChain { chunk_uniforms });
                }
                GpuStage::SeparableConvolve { weights, border } => {
                    let radius = validate_convolve_weights(weights)?;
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
                GpuStage::MaskedLerp { mask } => {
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
                    // Horizontal pass: cur -> mid (remains GPU-resident).
                    let mid = 1 - cur;
                    for (ubuf, wg_x, wg_y) in chunk_uniforms {
                        let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("libimg-convolve-h-bg"),
                            layout: &self.convolve_h.layout,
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
                        pass.set_pipeline(&self.convolve_h.pipeline);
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
                            layout: &self.convolve_v.layout,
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
                        pass.set_pipeline(&self.convolve_v.pipeline);
                        pass.set_bind_group(0, &bg_v, &[]);
                        pass.dispatch_workgroups(*wg_x, *wg_y, 1);
                        drop(pass);
                        ledger.record_dispatch();
                    }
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
        let (cols, rows) = mask.grid_dims();
        let total_tiles_u64 = u64::from(cols) * u64::from(rows);
        let total_tiles = u32::try_from(total_tiles_u64).map_err(|_| {
            ImgError::overflow("gpu_mask_total_tiles_u32", Some(total_tiles_u64), None)
        })?;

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
        let active_bytes = u64::from(active_count).checked_mul(16).ok_or_else(|| {
            ImgError::overflow(
                "gpu_mask_active_bytes",
                Some(u64::from(active_count)),
                Some(16),
            )
        })?;
        self.check_storage_limit(active_bytes)?;
        if active_bytes > budget.max_live_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                active_bytes,
            ));
        }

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
        self.check_storage_limit(bin_bytes)?;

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
        self.check_storage_limit(alpha_bytes)?;
        let total_mask_bytes = active_bytes
            .checked_add(bin_bytes)
            .and_then(|v| v.checked_add(alpha_bytes))
            .ok_or_else(|| ImgError::overflow("gpu_mask_total_bytes", Some(active_bytes), None))?;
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

        let max_wg_z = self.limits.max_compute_workgroups_per_dimension.max(1);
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

        for (ubuf, chunk_count) in &prep.chunk_uniforms {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("libimg-masked-lerp-bg"),
                layout: &self.masked_lerp.layout,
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
            pass.set_pipeline(&self.masked_lerp.pipeline);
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
struct BufAllocOpts {
    mapped_at_creation: bool,
    is_storage: bool,
}

impl BufAllocOpts {
    const STORAGE: Self = Self {
        mapped_at_creation: false,
        is_storage: true,
    };
    const HOST_OR_UNIFORM: Self = Self {
        mapped_at_creation: false,
        is_storage: false,
    };
    const MAPPED_STAGING: Self = Self {
        mapped_at_creation: true,
        is_storage: false,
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

enum PreparedStage {
    OpChain {
        chunk_uniforms: Vec<(TrackedGpuBuffer, u32, u32)>,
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
            Self::OpChain { chunk_uniforms } => chunk_uniforms.len(),
            Self::SeparableConvolve { chunk_uniforms, .. } => chunk_uniforms.len() * 2,
            Self::MaskedLerp(m) => m.chunk_uniforms.len(),
        }
    }

    fn collect_buffers(self, dst: &mut Vec<TrackedGpuBuffer>) {
        match self {
            Self::OpChain { chunk_uniforms } => {
                for (u, _, _) in chunk_uniforms {
                    dst.push(u);
                }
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
    let supports_timestamp_query = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);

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

fn compile_pipeline(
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

const fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

const fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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
fn align_up_copy(bytes: u64) -> ImgResult<u64> {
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
