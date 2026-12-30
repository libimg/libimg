//! M26 Wave 3 fused GPU compute kernels ([`M26_POINTWISE_GRADE_WGSL`],
//! [`M26_BLEND_MASK_WGSL`], [`M26_SPATIAL_FX_WGSL`]) and double-buffered
//! CPU+GPU batch overlap ([`BatchDoubleBuffer`]) for [`WgpuBackend`].

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::sync_channel;

use libimg_core::AlphaMode;
use libimg_ops::{
    BilateralFilter, BlendOptions, GuidedFilter, HUE_BAND_COUNT, HighPass, LiftGammaGain,
    MASK_SUMMARY_TILE_SIZE, MaskTileSummary, PointwiseGradeChain, PreparedGradeChain, PreparedMask,
    TileMaskCoverage, UnsharpMask, gaussian_kernel_1d, sanitize_mask_coverage,
    sanitize_spatial_sample,
};

use super::*;

const M26_GRADE_HEADER_WORDS: usize = 96;
const M26_GRADE_FLAG_MATRIX: u32 = 1;
const M26_GRADE_FLAG_ZONED: u32 = 2;
const M26_GRADE_FLAG_ZONED_GAMMA: u32 = 4;
const M26_GRADE_FLAG_GLOBAL: u32 = 8;
const M26_GRADE_FLAG_GLOBAL_GAMMA: u32 = 16;
const M26_GRADE_FLAG_HUE_BANDS: u32 = 32;
const M26_GRADE_FLAG_CURVES_SRGB: u32 = 64;
const M26_GRADE_FLAG_LUT: u32 = 128;

const M26_BLEND_FLAG_SMOOTHSTEP: u32 = 32;
const M26_BLEND_FLAG_INVERT: u32 = 64;
const M26_BLEND_FLAG_USE_HUE: u32 = 128;
const M26_BLEND_FLAG_MASK_FROM_SRC: u32 = 256;
const M26_BLEND_FLAG_SPARSE_TILES: u32 = 512;

const M26_SFX_GAUSS_H: u32 = 0;
const M26_SFX_GAUSS_V_USM: u32 = 1;
const M26_SFX_GAUSS_V_HP: u32 = 2;
const M26_SFX_BILATERAL: u32 = 3;
const M26_SFX_GUIDED_H_MOM: u32 = 4;
const M26_SFX_GUIDED_V_AB: u32 = 5;
const M26_SFX_GUIDED_H_AB: u32 = 6;
const M26_SFX_GUIDED_V_APPLY: u32 = 7;

const M26_SFX_FLAG_EXACT_ONLY: u32 = 1;
const M26_SFX_FLAG_EXT_GUIDE: u32 = 2;

// Keeps `d2 * neg_k` strictly finite in `f32` for opposing `±65504` samples
// (`max d2 = 3 * (2 * 65504)^2 ≈ 5.15e10`, `5.15e10 * 1e26 < f32::MAX`).
const BILATERAL_MIN_NEG_LOG2_SCALE: f64 = -1.0e26;
const BILATERAL_EXP2_CUTOFF: f64 = -151.0;
const BILATERAL_MAX_D2_CAP: f32 = 1.0e12;
const DUMMY_VEC4_BYTES: u64 = 16;
const HIGH_PASS_NEUTRAL: f32 = 0.5;

// ============================================================================
// Public parameter & output types
// ============================================================================

/// Pre-packed, immutable GPU parameter payload for [`M26_POINTWISE_GRADE_WGSL`],
/// reusable across frames and [`BatchDoubleBuffer`] runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPointwiseGradeParams {
    is_identity: bool,
    flags: u32,
    curve_off: [u32; 3],
    curve_len: [u32; 3],
    lut_off: u32,
    lut_size: u32,
    lut_flags: u32,
    words: Vec<u32>,
}

impl GpuPointwiseGradeParams {
    /// Compile and pack a [`PointwiseGradeChain`] under `budget`.
    pub fn from_chain(chain: &PointwiseGradeChain, budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let prepared = chain.prepare_with_budget(budget)?;
        Self::from_prepared(&prepared, budget)
    }

    /// Pack an already-validated [`PreparedGradeChain`] under `budget`.
    pub fn from_prepared(
        prepared: &PreparedGradeChain,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        let view = prepared.as_view();
        if view.is_identity {
            return Ok(Self {
                is_identity: true,
                flags: 0,
                curve_off: [0; 3],
                curve_len: [0; 3],
                lut_off: 0,
                lut_size: 0,
                lut_flags: 0,
                words: Vec::new(),
            });
        }

        let mut total_words = M26_GRADE_HEADER_WORDS;
        let mut curve_off = [0u32; 3];
        let mut curve_len = [0u32; 3];
        for c in 0..3 {
            let len = view.curves[c].len();
            if len > 0 {
                curve_off[c] = u32::try_from(total_words).map_err(|_| {
                    ImgError::overflow("m26_grade_curve_off", Some(total_words as u64), None)
                })?;
                curve_len[c] = u32::try_from(len).map_err(|_| {
                    ImgError::overflow("m26_grade_curve_len", Some(len as u64), None)
                })?;
                total_words = total_words.checked_add(len).ok_or_else(|| {
                    ImgError::overflow("m26_grade_words", Some(total_words as u64), None)
                })?;
            }
        }

        let mut lut_off = 0u32;
        let mut lut_size = 0u32;
        let mut lut_flags = 0u32;
        if let Some(lut) = view.lut {
            lut.validate()?;
            view.lut_options.validate()?;
            let lut_words = lut.entries().len().checked_mul(3).ok_or_else(|| {
                ImgError::overflow(
                    "m26_grade_lut_words",
                    Some(lut.entries().len() as u64),
                    Some(3),
                )
            })?;
            lut_off = u32::try_from(total_words).map_err(|_| {
                ImgError::overflow("m26_grade_lut_off", Some(total_words as u64), None)
            })?;
            lut_size = u32::try_from(lut.size()).map_err(|_| {
                ImgError::overflow("m26_grade_lut_size", Some(lut.size() as u64), None)
            })?;
            total_words = total_words.checked_add(lut_words).ok_or_else(|| {
                ImgError::overflow("m26_grade_words", Some(total_words as u64), None)
            })?;
            let dmin = lut.domain_min();
            let dmax = lut.domain_max();
            let unit = dmin == [0.0; 3] && dmax == [1.0; 3];
            lut_flags = u32::from(lut.kind() == CubeLutKind::ThreeD)
                | (u32::from(view.lut_options.interpolation == ClutInterpolation::Trilinear) << 1)
                | (u32::from(view.lut_options.color_space == LutColorSpace::Srgb) << 2)
                | (u32::from(unit) << 3);
        }
        let _ = u32::try_from(total_words).map_err(|_| {
            ImgError::overflow("m26_grade_words_u32", Some(total_words as u64), None)
        })?;
        let byte_len = (total_words as u64)
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("m26_grade_bytes", Some(total_words as u64), None))?;
        budget.check_alloc_bytes(byte_len)?;

        let mut words = Vec::new();
        words.try_reserve_exact(total_words).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, byte_len)
        })?;
        words.resize(M26_GRADE_HEADER_WORDS, 0);

        let mut flags = 0u32;
        if let Some(m) = view.matrix {
            flags |= M26_GRADE_FLAG_MATRIX;
            for (r, row) in m.iter().enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    words[r * 3 + c] = v.to_bits();
                }
            }
        }
        if let Some(z) = view.zones {
            if z.has_zoned {
                flags |= M26_GRADE_FLAG_ZONED;
            }
            if z.has_zoned_gamma {
                flags |= M26_GRADE_FLAG_ZONED_GAMMA;
            }
            if z.has_global {
                flags |= M26_GRADE_FLAG_GLOBAL;
            }
            if z.has_global_gamma {
                flags |= M26_GRADE_FLAG_GLOBAL_GAMMA;
            }
            words[9] = z.shadow_edge0.to_bits();
            words[10] = z.highlight_edge0.to_bits();
            words[11] = z.inv_span.to_bits();
            words[12] = z.balance_shift.to_bits();
            pack_lgg(&mut words[13..25], &z.shadows);
            pack_lgg(&mut words[25..37], &z.midtones);
            pack_lgg(&mut words[37..49], &z.highlights);
            pack_lgg(&mut words[49..61], &z.global);
        }
        if let Some(hb) = view.hue_bands {
            flags |= M26_GRADE_FLAG_HUE_BANDS;
            for k in 0..HUE_BAND_COUNT {
                words[61 + k] = hb.hue_shift_rad[k].to_bits();
                words[69 + k] = hb.sat_scale[k].to_bits();
                words[77 + k] = hb.luma_shift[k].to_bits();
            }
            words[85] = hb.inv_chroma_gate.to_bits();
        }
        if view.curves_srgb {
            flags |= M26_GRADE_FLAG_CURVES_SRGB;
        }
        if let Some(lut) = view.lut {
            flags |= M26_GRADE_FLAG_LUT;
            let dmin = lut.domain_min();
            let dmax = lut.domain_max();
            words[86] = dmin[0].to_bits();
            words[87] = dmin[1].to_bits();
            words[88] = dmin[2].to_bits();
            words[89] = view.lut_options.strength.to_bits();
            words[90] = dmax[0].to_bits();
            words[91] = dmax[1].to_bits();
            words[92] = dmax[2].to_bits();
        }
        for curve in &view.curves {
            for &v in *curve {
                words.push(v.to_bits());
            }
        }
        if let Some(lut) = view.lut {
            for &rgb in lut.entries() {
                words.push(rgb[0].to_bits());
                words.push(rgb[1].to_bits());
                words.push(rgb[2].to_bits());
            }
        }

        Ok(Self {
            is_identity: false,
            flags,
            curve_off,
            curve_len,
            lut_off,
            lut_size,
            lut_flags,
            words,
        })
    }

    /// Returns `true` when the packed chain is an exact identity bypass.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.is_identity
    }

    /// Packed parameter storage-buffer size in bytes (`0` when identity).
    #[inline]
    pub fn data_bytes(&self) -> u64 {
        (self.words.len() as u64) * 4
    }

    fn encode_uniform(&self, dims: (u32, u32), ox: u32, oy: u32) -> [u8; 64] {
        let mut buf = [0u8; 64];
        write_vec4_u32(&mut buf, 0, [dims.0, dims.1, self.flags, self.lut_off]);
        write_vec4_u32(&mut buf, 16, [ox, oy, self.lut_size, self.lut_flags]);
        write_vec4_u32(
            &mut buf,
            32,
            [self.curve_off[0], self.curve_off[1], self.curve_off[2], 0],
        );
        write_vec4_u32(
            &mut buf,
            48,
            [self.curve_len[0], self.curve_len[1], self.curve_len[2], 0],
        );
        buf
    }
}

fn pack_lgg(dst: &mut [u32], lgg: &LiftGammaGain) {
    for c in 0..3 {
        dst[c] = lgg.lift[c].to_bits();
        dst[3 + c] = lgg.gain[c].to_bits();
        dst[6 + c] = lgg.offset[c].to_bits();
        dst[9 + c] = lgg.gamma[c].to_bits();
    }
}

/// Which input image supplies RGB samples to image-dependent
/// [`PreparedMask::Luminosity`] / [`PreparedMask::ColorRange`] masks inside
/// [`M26_BLEND_MASK_WGSL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuMaskImageSource {
    /// Sample the backdrop `dst` image (default).
    #[default]
    Dst,
    /// Sample the foreground `src` image.
    Src,
}

/// Mask input for [`GpuBlendMaskRequest`].
#[derive(Debug, Clone, Copy, Default)]
pub enum GpuBlendMask<'a> {
    /// Unmasked (`coverage = 1.0`, or per-tile `Uniform` when `tile_summary`
    /// has zero `Partial` tiles).
    #[default]
    None,
    /// Precomputed analytical or range mask evaluated inline in the shader.
    Prepared {
        /// Validated mask primitive.
        mask: PreparedMask,
        /// Reference image used for `Luminosity` and `ColorRange` masks.
        image_source: GpuMaskImageSource,
    },
    /// Per-pixel `f32` mask buffer of length `width * height`.
    Buffer(&'a [f32]),
}

/// Request descriptor for [`WgpuBackend::apply_blend_mask_rgba_f32`].
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuBlendMaskRequest<'a> {
    /// Blend mode, opacity, and alpha mode.
    pub options: BlendOptions,
    /// Optional inline analytical/range or per-pixel buffer mask.
    pub mask: GpuBlendMask<'a>,
    /// Optional `256×256` tile-skip summary. `Empty` tiles are omitted from the
    /// GPU dispatch; `Uniform(u)` tiles fold `opacity * u` without evaluating
    /// or reading the mask; `Partial` tiles require `mask != None`.
    pub tile_summary: Option<&'a MaskTileSummary>,
}

/// Output image, telemetry, and `256×256` tile-skip counters from
/// [`WgpuBackend::apply_blend_mask_rgba_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct GpuBlendOutput {
    /// Composited `RGBA_F32` image and GPU stage telemetry.
    pub output: GpuGraphOutput,
    /// Total `256×256` tiles in the image grid.
    pub total_tiles: usize,
    /// Active `256×256` tiles dispatched (`0` when bypassed).
    pub active_tiles: usize,
    /// `Empty` (or bypassed) `256×256` tiles skipped without GPU dispatch.
    pub skipped_tiles: usize,
}

/// GPU-accelerated spatial primitives executed by [`M26_SPATIAL_FX_WGSL`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "gpu_spatial_fx", rename_all = "snake_case")]
pub enum GpuSpatialFx {
    /// 4-pass separable shifted-variance [`GuidedFilter`].
    Guided(GuidedFilter),
    /// 2-pass workgroup-tiled separable [`UnsharpMask`].
    UnsharpMask(UnsharpMask),
    /// 2-pass workgroup-tiled separable [`HighPass`].
    HighPass(HighPass),
    /// 1-pass workgroup-tiled [`BilateralFilter`].
    Bilateral(BilateralFilter),
}

impl GpuSpatialFx {
    /// Validate the contained spatial primitive's parameters.
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Guided(p) => p.validate(),
            Self::UnsharpMask(p) => p.validate(),
            Self::HighPass(p) => p.validate(),
            Self::Bilateral(p) => p.validate(),
        }
    }

    fn bypass_kind(&self) -> Option<SpatialBypass> {
        match self {
            Self::Guided(p) if p.is_identity() => Some(SpatialBypass::SanitizeIdentity),
            Self::UnsharpMask(p) if p.is_identity() => Some(SpatialBypass::SanitizeIdentity),
            Self::Bilateral(p) if p.is_identity() => Some(SpatialBypass::SanitizeIdentity),
            Self::HighPass(p) if p.is_neutral() => Some(SpatialBypass::NeutralGray),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
enum SpatialBypass {
    SanitizeIdentity,
    NeutralGray,
}

/// Operation executed across every frame of a [`BatchDoubleBuffer::run_op`] call.
#[derive(Debug, Clone, Copy)]
pub enum BatchGpuOp<'a> {
    /// Single-pass fused pointwise grade (`M26_POINTWISE_GRADE_WGSL`).
    PointwiseGrade(&'a GpuPointwiseGradeParams),
    /// Self-guided / classical spatial filter (`M26_SPATIAL_FX_WGSL`).
    SpatialFx(GpuSpatialFx),
}

/// Scheduling mode for [`BatchDoubleBuffer::run_op`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchMode {
    /// Overlap CPU preparation of frame `N + 1` on a scoped producer thread
    /// with GPU upload, execution, readback, and consumption of frame `N`
    /// (falls back to sequential if `frame_count < 2` or thread spawn fails).
    #[default]
    Overlapped,
    /// Run `prepare -> GPU -> consume` strictly sequentially on the caller
    /// thread using the same persistent buffers (useful for A/B baselines).
    Sequential,
}

/// Timing and transfer summary returned by [`BatchDoubleBuffer::run_op`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BatchReport {
    /// Number of frames prepared, executed, and consumed in order.
    pub frames_processed: usize,
    /// `true` when the scoped CPU producer thread ran concurrently with GPU work.
    pub overlapped: bool,
    /// End-to-end wall-clock duration of the batch in nanoseconds.
    pub total_wall_ns: u64,
    /// Sum of CPU `prepare` callback durations across all frames (ns).
    pub cpu_prep_ns: u64,
    /// Sum of GPU upload + encode + submit + wait + readback durations (ns).
    pub gpu_exec_ns: u64,
    /// Sum of CPU `consume` callback durations across all frames (ns).
    pub cpu_consume_ns: u64,
    /// Time the GPU consumer thread spent waiting for the next prepared slot (ns).
    pub prep_wait_ns: u64,
    /// `(cpu_prep_ns + gpu_exec_ns + cpu_consume_ns).saturating_sub(total_wall_ns)`.
    pub overlap_saved_ns: u64,
    /// Per-batch transfer counters (`vram_live_bytes` equals
    /// [`BatchDoubleBuffer::retained_vram_bytes`] once transient op buffers drop).
    pub transfer: GpuTransferStats,
}

// ============================================================================
// Internal helpers
// ============================================================================

fn check_slice_len(len: usize, expected: usize, label: &str) -> ImgResult<()> {
    if len != expected {
        return Err(ImgError::malformed_bounds(
            format!("{label} slice length does not match image dimensions"),
            None,
            expected as u64,
            len as u64,
        ));
    }
    Ok(())
}

fn try_alloc_rgba(
    pixels: usize,
    budget: &ResourceBudget,
    requested: u64,
) -> ImgResult<Vec<[f32; 4]>> {
    let mut v = Vec::new();
    v.try_reserve_exact(pixels).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, requested)
    })?;
    v.resize(pixels, [0.0; 4]);
    Ok(v)
}

fn try_clone_rgba(
    src: &[[f32; 4]],
    budget: &ResourceBudget,
    bytes: u64,
) -> ImgResult<Vec<[f32; 4]>> {
    budget.check_alloc_bytes(bytes)?;
    let mut v = Vec::new();
    v.try_reserve_exact(src.len()).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
    })?;
    v.extend_from_slice(src);
    Ok(v)
}

fn subtract_budget(budget: &ResourceBudget, reserved: u64) -> ImgResult<ResourceBudget> {
    budget.check_alloc_bytes(reserved)?;
    let mut sub = budget.clone();
    sub.max_live_bytes = sub.max_live_bytes.saturating_sub(reserved);
    sub.max_total_bytes = sub.max_total_bytes.saturating_sub(reserved);
    Ok(sub)
}

fn apply_spatial_bypass_into(kind: SpatialBypass, src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
    match kind {
        SpatialBypass::SanitizeIdentity => {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = [
                    sanitize_spatial_sample(s[0]),
                    sanitize_spatial_sample(s[1]),
                    sanitize_spatial_sample(s[2]),
                    s[3],
                ];
            }
        }
        SpatialBypass::NeutralGray => {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = [
                    HIGH_PASS_NEUTRAL,
                    HIGH_PASS_NEUTRAL,
                    HIGH_PASS_NEUTRAL,
                    s[3],
                ];
            }
        }
    }
}

fn copy_le_bytes_into_rgba(raw: &[u8], dst: &mut [[f32; 4]]) -> ImgResult<()> {
    let expected = dst
        .len()
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("m26_readback_bytes", Some(dst.len() as u64), None))?;
    if raw.len() != expected {
        return Err(ImgError::malformed_bounds(
            "m26 GPU readback byte length mismatch",
            None,
            expected as u64,
            raw.len() as u64,
        ));
    }
    #[cfg(target_endian = "little")]
    {
        bytemuck::cast_slice_mut::<[f32; 4], u8>(dst).copy_from_slice(raw);
    }
    #[cfg(target_endian = "big")]
    {
        for (px, chunk) in dst.iter_mut().zip(raw.chunks_exact(16)) {
            for (c, b) in px.iter_mut().zip(chunk.chunks_exact(4)) {
                *c = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
    }
    Ok(())
}

fn encode_spatial_uniform(
    dims: (u32, u32),
    mode: u32,
    flags: u32,
    radius: u32,
    coeffs: [f32; 4],
    offset: (u32, u32),
) -> [u8; 64] {
    let mut buf = [0u8; 64];
    write_vec4_u32(&mut buf, 0, [dims.0, dims.1, mode, flags]);
    write_vec4_u32(&mut buf, 16, [offset.0, offset.1, 0, 0]);
    write_vec4_u32(&mut buf, 32, [radius, 2 * radius + 1, 0, 0]);
    write_vec4_f32(&mut buf, 48, coeffs);
    buf
}

fn build_bilateral_weights(p: BilateralFilter) -> (Vec<f32>, f32, f32, bool) {
    let r = p.radius as usize;
    let side = 2 * r + 1;
    let ss = f64::from(p.sigma_spatial);
    let inv_two_ss2 = 1.0 / (2.0 * ss * ss);
    let mut ws = Vec::with_capacity(side * side);
    for dy in 0..side {
        let fy = (dy as f64) - (r as f64);
        for dx in 0..side {
            let fx = (dx as f64) - (r as f64);
            let d2 = fx * fx + fy * fy;
            let w = if d2 == 0.0 {
                1.0
            } else if inv_two_ss2.is_finite() {
                (-d2 * inv_two_ss2).exp() as f32
            } else {
                0.0
            };
            ws.push(w);
        }
    }
    let sr = f64::from(p.sigma_range);
    let neg_k_f64 = -core::f64::consts::LOG2_E / (2.0 * sr * sr);
    let exact_only = !neg_k_f64.is_finite() || neg_k_f64 < BILATERAL_MIN_NEG_LOG2_SCALE;
    let neg_k = if exact_only { 0.0f32 } else { neg_k_f64 as f32 };
    let max_d2 = if exact_only {
        0.0f32
    } else if neg_k_f64 < BILATERAL_EXP2_CUTOFF / f64::from(BILATERAL_MAX_D2_CAP) {
        (BILATERAL_EXP2_CUTOFF / neg_k_f64) as f32
    } else {
        BILATERAL_MAX_D2_CAP
    };
    (ws, neg_k, max_d2, exact_only)
}

struct PreparedGradeGpu {
    data: TrackedGpuBuffer,
    chunks: ChunkUniforms,
}

enum PreparedSpatialGpu {
    Bilateral {
        weights: TrackedGpuBuffer,
        dummy_ro: TrackedGpuBuffer,
        dummy_rw: TrackedGpuBuffer,
        chunks: ChunkUniforms,
    },
    Gauss {
        weights: TrackedGpuBuffer,
        horiz: TrackedGpuBuffer,
        dummy_ro: TrackedGpuBuffer,
        dummy_rw: TrackedGpuBuffer,
        chunks_h: ChunkUniforms,
        chunks_v: ChunkUniforms,
    },
    Guided {
        m_h: TrackedGpuBuffer,
        c_h: TrackedGpuBuffer,
        b_buf: TrackedGpuBuffer,
        dummy_ro: TrackedGpuBuffer,
        dummy_rw: TrackedGpuBuffer,
        chunks_hm: ChunkUniforms,
        chunks_vab: ChunkUniforms,
        chunks_hab: ChunkUniforms,
        chunks_vap: ChunkUniforms,
    },
}

enum PreparedBatchOp {
    CopyIdentity,
    SpatialBypass(SpatialBypass),
    Grade(PreparedGradeGpu),
    Spatial(Box<PreparedSpatialGpu>),
}

struct SpatialBindings<'a> {
    src_a: &'a wgpu::Buffer,
    src_b: &'a wgpu::Buffer,
    src_c: &'a wgpu::Buffer,
    weights: &'a wgpu::Buffer,
    dst_a: &'a wgpu::Buffer,
    dst_b: &'a wgpu::Buffer,
}

struct BlendUniformBase {
    dims: (u32, u32),
    mode: u32,
    flags: u32,
    opacity: f32,
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
}

impl BlendUniformBase {
    fn encode(&self, ox: u32, oy: u32, tile_base: u32, active_count: u32) -> [u8; 96] {
        let mut buf = [0u8; 96];
        write_vec4_u32(
            &mut buf,
            0,
            [self.dims.0, self.dims.1, self.mode, self.flags],
        );
        write_vec4_u32(&mut buf, 16, [ox, oy, tile_base, active_count]);
        write_vec4_f32(&mut buf, 32, [self.opacity, 0.0, 0.0, 0.0]);
        write_vec4_f32(&mut buf, 48, self.p0);
        write_vec4_f32(&mut buf, 64, self.p1);
        write_vec4_f32(&mut buf, 80, self.p2);
        buf
    }
}

fn encode_blend_mask_fields(
    req: &GpuBlendMaskRequest<'_>,
    sparse: bool,
) -> (u32, [f32; 4], [f32; 4], [f32; 4]) {
    let alpha_bits = match req.options.alpha_mode {
        AlphaMode::Straight => 0u32,
        AlphaMode::Premultiplied => 1u32,
        AlphaMode::Opaque => 2u32,
    };
    let mut flags = alpha_bits;
    if sparse {
        flags |= M26_BLEND_FLAG_SPARSE_TILES;
    }
    let mut p0 = [0.0f32; 4];
    let mut p1 = [0.0f32; 4];
    let mut p2 = [0.0f32; 4];
    let kind = match req.mask {
        GpuBlendMask::None => 0u32,
        GpuBlendMask::Buffer(_) => 1u32,
        GpuBlendMask::Prepared { mask, image_source } => {
            if image_source == GpuMaskImageSource::Src {
                flags |= M26_BLEND_FLAG_MASK_FROM_SRC;
            }
            match mask {
                PreparedMask::Linear(m) => {
                    if m.smoothstep {
                        flags |= M26_BLEND_FLAG_SMOOTHSTEP;
                    }
                    if m.invert {
                        flags |= M26_BLEND_FLAG_INVERT;
                    }
                    p0 = [m.start_x, m.start_y, m.dir_x, m.dir_y];
                    p1 = [m.edge0, m.inv_feather, 0.0, 0.0];
                    2u32
                }
                PreparedMask::Radial(m) => {
                    if m.smoothstep {
                        flags |= M26_BLEND_FLAG_SMOOTHSTEP;
                    }
                    if m.invert {
                        flags |= M26_BLEND_FLAG_INVERT;
                    }
                    p0 = [m.center_x, m.center_y, m.m00, m.m01];
                    p1 = [m.m10, m.m11, m.inner, m.inv_feather];
                    3u32
                }
                PreparedMask::Luminosity(m) => {
                    if m.invert {
                        flags |= M26_BLEND_FLAG_INVERT;
                    }
                    p0 = [m.lo, m.hi, m.inv_feather, 0.0];
                    4u32
                }
                PreparedMask::ColorRange(m) => {
                    if m.invert {
                        flags |= M26_BLEND_FLAG_INVERT;
                    }
                    if m.use_hue {
                        flags |= M26_BLEND_FLAG_USE_HUE;
                    }
                    p0 = [m.target_l, m.target_a, m.target_b, m.target_chroma];
                    p1 = [m.target_oct, m.dist_tol, m.chroma_tol, m.hue_tol_oct];
                    p2 = [m.inv_smooth, m.inv_hue_smooth_oct, 0.0, 0.0];
                    5u32
                }
            }
        }
    };
    flags |= kind << 2;
    (flags, p0, p1, p2)
}

// ============================================================================
// WgpuBackend M26 entry points
// ============================================================================

impl WgpuBackend {
    fn prepare_m26_grade(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        params: &GpuPointwiseGradeParams,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedGradeGpu> {
        let _ = self.m26_pointwise_grade_pipeline();
        let data = self.upload_storage_bytes(
            ledger,
            "libimg-m26-grade-data",
            bytemuck::cast_slice(&params.words),
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        let grid = self.dispatch_2d_chunks_for_wg(dims.0, dims.1, self.pointwise_wg);
        let chunks =
            self.upload_chunk_uniforms(ledger, "libimg-m26-grade-u", &grid, budget, |ox, oy| {
                params.encode_uniform(dims, ox, oy)
            })?;
        Ok(PreparedGradeGpu { data, chunks })
    }

    fn encode_m26_grade(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &GpuVramLedger,
        prep: &PreparedGradeGpu,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
    ) {
        let pipe = self.m26_pointwise_grade_pipeline();
        for (ubuf, wg_x, wg_y) in &prep.chunks {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("libimg-m26-grade-bg"),
                layout: &pipe.layout,
                entries: &[
                    bg_entry(0, &ubuf.buffer),
                    bg_entry(1, src),
                    bg_entry(2, dst),
                    bg_entry(3, &prep.data.buffer),
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("libimg-m26-grade-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(*wg_x, *wg_y, 1);
            ledger.record_dispatch();
        }
    }

    fn alloc_m26_dummy(
        &self,
        ledger: &Arc<GpuVramLedger>,
        label: &str,
        budget: &ResourceBudget,
    ) -> ImgResult<TrackedGpuBuffer> {
        self.alloc_buffer(
            ledger,
            label,
            DUMMY_VEC4_BYTES,
            wgpu::BufferUsages::STORAGE,
            BufAllocOpts::STORAGE,
            budget,
        )
    }

    fn prepare_m26_spatial(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        frame_bytes: u64,
        fx: GpuSpatialFx,
        has_ext_guide: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedSpatialGpu> {
        let _ = self.m26_spatial_fx_pipeline();
        let grid = self.dispatch_2d_chunks(dims.0, dims.1);
        let dummy_ro = self.alloc_m26_dummy(ledger, "libimg-m26-sfx-dro", budget)?;
        let dummy_rw = self.alloc_m26_dummy(ledger, "libimg-m26-sfx-drw", budget)?;
        match fx {
            GpuSpatialFx::Bilateral(p) => {
                let (ws, neg_k, max_d2, exact_only) = build_bilateral_weights(p);
                let weights = self.upload_storage_bytes(
                    ledger,
                    "libimg-m26-bilat-w",
                    bytemuck::cast_slice(&ws),
                    wgpu::BufferUsages::empty(),
                    budget,
                )?;
                let flags = if exact_only {
                    M26_SFX_FLAG_EXACT_ONLY
                } else {
                    0
                };
                let chunks = self.upload_chunk_uniforms(
                    ledger,
                    "libimg-m26-bilat-u",
                    &grid,
                    budget,
                    |ox, oy| {
                        encode_spatial_uniform(
                            dims,
                            M26_SFX_BILATERAL,
                            flags,
                            p.radius,
                            [neg_k, max_d2, 0.0, 0.0],
                            (ox, oy),
                        )
                    },
                )?;
                Ok(PreparedSpatialGpu::Bilateral {
                    weights,
                    dummy_ro,
                    dummy_rw,
                    chunks,
                })
            }
            GpuSpatialFx::UnsharpMask(p) => self.prepare_m26_gauss(
                ledger,
                (dims, frame_bytes),
                &grid,
                (
                    p.radius,
                    M26_SFX_GAUSS_V_USM,
                    [p.amount, p.threshold, 0.0, 0.0],
                ),
                (dummy_ro, dummy_rw),
                budget,
            ),
            GpuSpatialFx::HighPass(p) => self.prepare_m26_gauss(
                ledger,
                (dims, frame_bytes),
                &grid,
                (p.radius, M26_SFX_GAUSS_V_HP, [p.contrast, 0.0, 0.0, 0.0]),
                (dummy_ro, dummy_rw),
                budget,
            ),
            GpuSpatialFx::Guided(p) => {
                let m_h = self.alloc_buffer(
                    ledger,
                    "libimg-m26-guided-mh",
                    frame_bytes,
                    wgpu::BufferUsages::STORAGE,
                    BufAllocOpts::STORAGE,
                    budget,
                )?;
                let c_h = self.alloc_buffer(
                    ledger,
                    "libimg-m26-guided-ch",
                    frame_bytes,
                    wgpu::BufferUsages::STORAGE,
                    BufAllocOpts::STORAGE,
                    budget,
                )?;
                let b_buf = self.alloc_buffer(
                    ledger,
                    "libimg-m26-guided-b",
                    frame_bytes,
                    wgpu::BufferUsages::STORAGE,
                    BufAllocOpts::STORAGE,
                    budget,
                )?;
                let vap_flags = if has_ext_guide {
                    M26_SFX_FLAG_EXT_GUIDE
                } else {
                    0
                };
                let chunks_hm = self.upload_chunk_uniforms(
                    ledger,
                    "libimg-m26-guided-hm-u",
                    &grid,
                    budget,
                    |ox, oy| {
                        encode_spatial_uniform(
                            dims,
                            M26_SFX_GUIDED_H_MOM,
                            0,
                            p.radius,
                            [0.0; 4],
                            (ox, oy),
                        )
                    },
                )?;
                let chunks_vab = self.upload_chunk_uniforms(
                    ledger,
                    "libimg-m26-guided-vab-u",
                    &grid,
                    budget,
                    |ox, oy| {
                        encode_spatial_uniform(
                            dims,
                            M26_SFX_GUIDED_V_AB,
                            0,
                            p.radius,
                            [p.eps, 0.0, 0.0, 0.0],
                            (ox, oy),
                        )
                    },
                )?;
                let chunks_hab = self.upload_chunk_uniforms(
                    ledger,
                    "libimg-m26-guided-hab-u",
                    &grid,
                    budget,
                    |ox, oy| {
                        encode_spatial_uniform(
                            dims,
                            M26_SFX_GUIDED_H_AB,
                            0,
                            p.radius,
                            [0.0; 4],
                            (ox, oy),
                        )
                    },
                )?;
                let chunks_vap = self.upload_chunk_uniforms(
                    ledger,
                    "libimg-m26-guided-vap-u",
                    &grid,
                    budget,
                    |ox, oy| {
                        encode_spatial_uniform(
                            dims,
                            M26_SFX_GUIDED_V_APPLY,
                            vap_flags,
                            p.radius,
                            [p.detail_gain, 0.0, 0.0, 0.0],
                            (ox, oy),
                        )
                    },
                )?;
                Ok(PreparedSpatialGpu::Guided {
                    m_h,
                    c_h,
                    b_buf,
                    dummy_ro,
                    dummy_rw,
                    chunks_hm,
                    chunks_vab,
                    chunks_hab,
                    chunks_vap,
                })
            }
        }
    }

    fn prepare_m26_gauss(
        &self,
        ledger: &Arc<GpuVramLedger>,
        geom: ((u32, u32), u64),
        grid: &[(u32, u32, u32, u32)],
        spec: (f32, u32, [f32; 4]),
        dummies: (TrackedGpuBuffer, TrackedGpuBuffer),
        budget: &ResourceBudget,
    ) -> ImgResult<PreparedSpatialGpu> {
        let (dims, frame_bytes) = geom;
        let (sigma, v_mode, coeffs) = spec;
        let (dummy_ro, dummy_rw) = dummies;
        let full = gaussian_kernel_1d(sigma);
        let r = full.len() / 2;
        let half = &full[r..];
        let r_u32 = r as u32;
        let weights = self.upload_storage_bytes(
            ledger,
            "libimg-m26-gauss-w",
            bytemuck::cast_slice(half),
            wgpu::BufferUsages::empty(),
            budget,
        )?;
        let horiz = self.alloc_buffer(
            ledger,
            "libimg-m26-gauss-h",
            frame_bytes,
            wgpu::BufferUsages::STORAGE,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let chunks_h =
            self.upload_chunk_uniforms(ledger, "libimg-m26-gauss-hu", grid, budget, |ox, oy| {
                encode_spatial_uniform(dims, M26_SFX_GAUSS_H, 0, r_u32, [0.0; 4], (ox, oy))
            })?;
        let chunks_v =
            self.upload_chunk_uniforms(ledger, "libimg-m26-gauss-vu", grid, budget, |ox, oy| {
                encode_spatial_uniform(dims, v_mode, 0, r_u32, coeffs, (ox, oy))
            })?;
        Ok(PreparedSpatialGpu::Gauss {
            weights,
            horiz,
            dummy_ro,
            dummy_rw,
            chunks_h,
            chunks_v,
        })
    }

    fn dispatch_m26_spatial_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &GpuVramLedger,
        label: &str,
        chunks: &[(TrackedGpuBuffer, u32, u32)],
        b: SpatialBindings<'_>,
    ) {
        let pipe = self.m26_spatial_fx_pipeline();
        for (ubuf, wg_x, wg_y) in chunks {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipe.layout,
                entries: &[
                    bg_entry(0, &ubuf.buffer),
                    bg_entry(1, b.src_a),
                    bg_entry(2, b.src_b),
                    bg_entry(3, b.src_c),
                    bg_entry(4, b.weights),
                    bg_entry(5, b.dst_a),
                    bg_entry(6, b.dst_b),
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(*wg_x, *wg_y, 1);
            ledger.record_dispatch();
        }
    }

    fn encode_m26_spatial(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &GpuVramLedger,
        prep: &PreparedSpatialGpu,
        src: &wgpu::Buffer,
        ext_guide: Option<&wgpu::Buffer>,
        dst: &wgpu::Buffer,
    ) {
        match prep {
            PreparedSpatialGpu::Bilateral {
                weights,
                dummy_ro,
                dummy_rw,
                chunks,
            } => {
                self.dispatch_m26_spatial_pass(
                    encoder,
                    ledger,
                    "libimg-m26-bilateral",
                    chunks,
                    SpatialBindings {
                        src_a: src,
                        src_b: &dummy_ro.buffer,
                        src_c: &dummy_ro.buffer,
                        weights: &weights.buffer,
                        dst_a: dst,
                        dst_b: &dummy_rw.buffer,
                    },
                );
            }
            PreparedSpatialGpu::Gauss {
                weights,
                horiz,
                dummy_ro,
                dummy_rw,
                chunks_h,
                chunks_v,
            } => {
                self.dispatch_m26_spatial_pass(
                    encoder,
                    ledger,
                    "libimg-m26-gauss-h",
                    chunks_h,
                    SpatialBindings {
                        src_a: src,
                        src_b: &dummy_ro.buffer,
                        src_c: &dummy_ro.buffer,
                        weights: &weights.buffer,
                        dst_a: &horiz.buffer,
                        dst_b: &dummy_rw.buffer,
                    },
                );
                self.dispatch_m26_spatial_pass(
                    encoder,
                    ledger,
                    "libimg-m26-gauss-v-apply",
                    chunks_v,
                    SpatialBindings {
                        src_a: &horiz.buffer,
                        src_b: src,
                        src_c: &dummy_ro.buffer,
                        weights: &weights.buffer,
                        dst_a: dst,
                        dst_b: &dummy_rw.buffer,
                    },
                );
            }
            PreparedSpatialGpu::Guided {
                m_h,
                c_h,
                b_buf,
                dummy_ro,
                dummy_rw,
                chunks_hm,
                chunks_vab,
                chunks_hab,
                chunks_vap,
            } => {
                let guide_buf = ext_guide.unwrap_or(src);
                self.dispatch_m26_spatial_pass(
                    encoder,
                    ledger,
                    "libimg-m26-guided-h-mom",
                    chunks_hm,
                    SpatialBindings {
                        src_a: src,
                        src_b: guide_buf,
                        src_c: &dummy_ro.buffer,
                        weights: &dummy_ro.buffer,
                        dst_a: &m_h.buffer,
                        dst_b: &c_h.buffer,
                    },
                );
                // Reuse `dst` as the intermediate `a` buffer (disjoint from
                // `m_h`/`c_h` in V_AB and H_AB, then overwritten in V_APPLY).
                self.dispatch_m26_spatial_pass(
                    encoder,
                    ledger,
                    "libimg-m26-guided-v-ab",
                    chunks_vab,
                    SpatialBindings {
                        src_a: &m_h.buffer,
                        src_b: &c_h.buffer,
                        src_c: &dummy_ro.buffer,
                        weights: &dummy_ro.buffer,
                        dst_a: dst,
                        dst_b: &b_buf.buffer,
                    },
                );
                self.dispatch_m26_spatial_pass(
                    encoder,
                    ledger,
                    "libimg-m26-guided-h-ab",
                    chunks_hab,
                    SpatialBindings {
                        src_a: dst,
                        src_b: &b_buf.buffer,
                        src_c: &dummy_ro.buffer,
                        weights: &dummy_ro.buffer,
                        dst_a: &m_h.buffer,
                        dst_b: &c_h.buffer,
                    },
                );
                self.dispatch_m26_spatial_pass(
                    encoder,
                    ledger,
                    "libimg-m26-guided-v-apply",
                    chunks_vap,
                    SpatialBindings {
                        src_a: &m_h.buffer,
                        src_b: &c_h.buffer,
                        src_c: src,
                        weights: ext_guide.unwrap_or(&dummy_ro.buffer),
                        dst_a: dst,
                        dst_b: &dummy_rw.buffer,
                    },
                );
            }
        }
    }

    fn finish_m26_readback(
        &self,
        ledger: &GpuVramLedger,
        mut encoder: wgpu::CommandEncoder,
        dst: &wgpu::Buffer,
        rb: &wgpu::Buffer,
        frame_bytes: u64,
        pixels: usize,
    ) -> ImgResult<(Vec<[f32; 4]>, u64, u64)> {
        let t_sh = Instant::now();
        encoder.copy_buffer_to_buffer(dst, 0, rb, 0, frame_bytes);
        self.queue.submit(Some(encoder.finish()));
        let (tx, rx) = mpsc::channel();
        rb.slice(..frame_bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        if let Err(err) = self.poll_wait() {
            rb.unmap();
            return Err(err);
        }
        let t_shader_ns = elapsed_ns_nonzero(t_sh.elapsed());
        let t_rb = Instant::now();
        if let Err(err) = recv_map_result(&rx, "m26 readback map_async") {
            rb.unmap();
            return Err(err);
        }
        let byte_len = pixels.checked_mul(16).ok_or_else(|| {
            ImgError::overflow("m26_readback_usize", Some(pixels as u64), Some(16))
        })?;
        let out = match rb.slice(..frame_bytes).get_mapped_range() {
            Ok(view) => {
                let res = bytes_to_rgba_f32_vec(&view[..byte_len], pixels);
                drop(view);
                rb.unmap();
                res?
            }
            Err(err) => {
                rb.unmap();
                return Err(ImgError::unsupported(
                    format!("wgpu get_mapped_range failed: {err}"),
                    None,
                ));
            }
        };
        ledger.record_d2h(frame_bytes);
        let t_readback_ns = elapsed_ns_nonzero(t_rb.elapsed());
        Ok((out, t_shader_ns, t_readback_ns))
    }

    fn zero_telemetry(&self) -> GpuStageTelemetry {
        GpuStageTelemetry {
            memory_architecture: self.memory_architecture(),
            ..GpuStageTelemetry::default()
        }
    }

    fn validate_m26_frame(
        &self,
        dims: (u32, u32),
        budget: &ResourceBudget,
    ) -> ImgResult<(ResourceBudget, usize, u64)> {
        budget.validate()?;
        let eff = self.effective_budget(budget);
        let px_u64 = self.validate_frame_dims(dims.0, dims.1, &eff)?;
        let px = usize::try_from(px_u64)
            .map_err(|_| ImgError::overflow("m26_pixels_usize", Some(px_u64), None))?;
        let frame_bytes = align_up_copy(checked_rgba_f32_bytes(px_u64)?.max(COPY_ALIGN))?;
        Ok((eff, px, frame_bytes))
    }

    /// Apply a [`PreparedGradeChain`] on the GPU in a single fused
    /// [`M26_POINTWISE_GRADE_WGSL`] compute pass (`0` intermediate passes,
    /// `vram_live_bytes == 0` on return).
    pub fn apply_pointwise_grade_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        chain: &PreparedGradeChain,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        budget.validate()?;
        let eff = self.effective_budget(budget);
        let params = GpuPointwiseGradeParams::from_prepared(chain, &eff)?;
        self.apply_pointwise_grade_params_rgba_f32(dims, src, &params, budget)
    }

    /// Apply pre-packed [`GpuPointwiseGradeParams`] on the GPU in a single
    /// fused [`M26_POINTWISE_GRADE_WGSL`] compute pass (`0` intermediate passes,
    /// `vram_live_bytes == 0` on return; identity chains bypass with `0`
    /// dispatches and preserve `src` bit-identically).
    pub fn apply_pointwise_grade_params_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        params: &GpuPointwiseGradeParams,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        let (eff, px, frame_bytes) = self.validate_m26_frame(dims, budget)?;
        check_slice_len(src.len(), px, "m26 grade src")?;
        if params.is_identity {
            let pixels = try_clone_rgba(src, &eff, frame_bytes)?;
            return Ok(GpuGraphOutput {
                width: dims.0,
                height: dims.1,
                pixels,
                telemetry: self.zero_telemetry(),
            });
        }

        let ledger = GpuVramLedger::new();
        let t_up = Instant::now();
        let prep = self.prepare_m26_grade(&ledger, dims, params, &eff)?;
        let src_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-m26-grade-src",
            bytemuck::cast_slice(src),
            wgpu::BufferUsages::empty(),
            &eff,
        )?;
        let dst_buf = self.alloc_buffer(
            &ledger,
            "libimg-m26-grade-dst",
            frame_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            &eff,
        )?;
        let rb_buf = self.alloc_buffer(
            &ledger,
            "libimg-m26-grade-rb",
            frame_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            &eff,
        )?;
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-m26-grade-enc"),
            });
        self.encode_m26_grade(&mut enc, &ledger, &prep, &src_buf.buffer, &dst_buf.buffer);
        let (pixels, t_shader_ns, t_readback_ns) = self.finish_m26_readback(
            &ledger,
            enc,
            &dst_buf.buffer,
            &rb_buf.buffer,
            frame_bytes,
            px,
        )?;
        drop(rb_buf);
        drop(dst_buf);
        drop(src_buf);
        drop(prep);

        Ok(GpuGraphOutput {
            width: dims.0,
            height: dims.1,
            pixels,
            telemetry: GpuStageTelemetry {
                t_upload_ns,
                t_shader_ns,
                t_gpu_ns: None,
                t_readback_ns,
                used_timestamp_query: false,
                used_zero_copy: false,
                memory_architecture: self.memory_architecture(),
                transfer: ledger.snapshot(),
            },
        })
    }

    /// Composite `src` over `dst` on the GPU in a single in-place
    /// [`M26_BLEND_MASK_WGSL`] compute pass (`0` intermediate passes,
    /// `vram_live_bytes == 0` on return).
    pub fn apply_blend_mask_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        dst: &[[f32; 4]],
        req: &GpuBlendMaskRequest<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuBlendOutput> {
        req.options.validate()?;
        let (eff, px, frame_bytes) = self.validate_m26_frame(dims, budget)?;
        check_slice_len(src.len(), px, "m26 blend src")?;
        check_slice_len(dst.len(), px, "m26 blend dst")?;
        if let GpuBlendMask::Buffer(m) = req.mask {
            check_slice_len(m.len(), px, "m26 blend mask")?;
        }
        let total_tiles = if let Some(summary) = req.tile_summary {
            if summary.width() != dims.0 || summary.height() != dims.1 {
                return Err(ImgError::malformed(
                    format!(
                        "m26 blend tile_summary dimensions {}x{} do not match {}x{}",
                        summary.width(),
                        summary.height(),
                        dims.0,
                        dims.1
                    ),
                    None,
                ));
            }
            if summary.partial_tiles() > 0 && matches!(req.mask, GpuBlendMask::None) {
                return Err(ImgError::malformed(
                    "m26 blend tile_summary contains Partial tiles, so a mask is required",
                    None,
                ));
            }
            summary.tile_count()
        } else {
            let cols = dims.0.div_ceil(MASK_SUMMARY_TILE_SIZE) as usize;
            let rows = dims.1.div_ceil(MASK_SUMMARY_TILE_SIZE) as usize;
            cols.saturating_mul(rows)
        };

        let opacity = sanitize_mask_coverage(req.options.opacity);
        let all_empty = req.tile_summary.is_some_and(MaskTileSummary::is_empty);
        if opacity <= 0.0 || all_empty {
            let pixels = try_clone_rgba(dst, &eff, frame_bytes)?;
            return Ok(GpuBlendOutput {
                output: GpuGraphOutput {
                    width: dims.0,
                    height: dims.1,
                    pixels,
                    telemetry: self.zero_telemetry(),
                },
                total_tiles,
                active_tiles: 0,
                skipped_tiles: total_tiles,
            });
        }

        let _ = self.m26_blend_mask_pipeline();
        let ledger = GpuVramLedger::new();
        let t_up = Instant::now();
        let src_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-m26-blend-src",
            bytemuck::cast_slice(src),
            wgpu::BufferUsages::empty(),
            &eff,
        )?;
        let dst_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-m26-blend-dst",
            bytemuck::cast_slice(dst),
            wgpu::BufferUsages::COPY_SRC,
            &eff,
        )?;
        let need_mask_buf = match (req.mask, req.tile_summary) {
            (GpuBlendMask::Buffer(m), Some(s)) if s.partial_tiles() > 0 => Some(m),
            (GpuBlendMask::Buffer(m), None) => Some(m),
            _ => None,
        };
        let mask_buf = match need_mask_buf {
            Some(m) => self.upload_storage_bytes(
                &ledger,
                "libimg-m26-blend-mask",
                bytemuck::cast_slice(m),
                wgpu::BufferUsages::empty(),
                &eff,
            )?,
            None => self.alloc_m26_dummy(&ledger, "libimg-m26-blend-mask-d", &eff)?,
        };

        let sparse = req.tile_summary.is_some();
        let (flags, p0, p1, p2) = encode_blend_mask_fields(req, sparse);
        let ubase = BlendUniformBase {
            dims,
            mode: req.options.mode as u32,
            flags,
            opacity,
            p0,
            p1,
            p2,
        };

        let (tile_buf, dispatches, active_tiles) = if let Some(summary) = req.tile_summary {
            let active = summary.active_tiles();
            let active_u32 = u32::try_from(active).map_err(|_| {
                ImgError::overflow("m26_blend_active_tiles", Some(active as u64), None)
            })?;
            let meta_bytes = (active as u64)
                .checked_mul(16)
                .ok_or_else(|| ImgError::overflow("m26_blend_meta", Some(active as u64), None))?;
            eff.check_alloc_bytes(meta_bytes)?;
            let mut meta: Vec<[u32; 4]> = Vec::new();
            meta.try_reserve_exact(active).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, eff.max_live_bytes, meta_bytes)
            })?;
            for ty in 0..summary.rows() {
                for tx in 0..summary.cols() {
                    let Some(cov) = summary.get(tx, ty) else {
                        continue;
                    };
                    let (kind, bits) = match cov {
                        TileMaskCoverage::Empty => continue,
                        TileMaskCoverage::Uniform(u) => (1u32, u.to_bits()),
                        TileMaskCoverage::Partial => (2u32, 0u32),
                    };
                    meta.push([
                        tx * MASK_SUMMARY_TILE_SIZE,
                        ty * MASK_SUMMARY_TILE_SIZE,
                        kind,
                        bits,
                    ]);
                }
            }
            let tbuf = self.upload_storage_bytes(
                &ledger,
                "libimg-m26-blend-tiles",
                bytemuck::cast_slice(&meta),
                wgpu::BufferUsages::empty(),
                &eff,
            )?;
            let tile_grid = self.dispatch_2d_chunks_for_wg(
                MASK_SUMMARY_TILE_SIZE.min(dims.0),
                MASK_SUMMARY_TILE_SIZE.min(dims.1),
                self.pointwise_wg,
            );
            let max_z = self.limits.max_compute_workgroups_per_dimension.max(1);
            let mut list = Vec::new();
            let mut base = 0u32;
            while base < active_u32 {
                let count = (active_u32 - base).min(max_z);
                for &(ox, oy, wg_x, wg_y) in &tile_grid {
                    let raw = ubase.encode(ox, oy, base, active_u32);
                    let ub =
                        self.upload_uniform_bytes(&ledger, "libimg-m26-blend-u", &raw, &eff)?;
                    list.push((ub, wg_x, wg_y, count));
                }
                base += count;
            }
            (tbuf, list, active)
        } else {
            let tbuf = self.alloc_m26_dummy(&ledger, "libimg-m26-blend-tiles-d", &eff)?;
            let grid = self.dispatch_2d_chunks_for_wg(dims.0, dims.1, self.pointwise_wg);
            let mut list = Vec::with_capacity(grid.len());
            for (ox, oy, wg_x, wg_y) in grid {
                let raw = ubase.encode(ox, oy, 0, 0);
                let ub = self.upload_uniform_bytes(&ledger, "libimg-m26-blend-u", &raw, &eff)?;
                list.push((ub, wg_x, wg_y, 1u32));
            }
            (tbuf, list, total_tiles)
        };

        let rb_buf = self.alloc_buffer(
            &ledger,
            "libimg-m26-blend-rb",
            frame_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            &eff,
        )?;
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());

        let pipe = self.m26_blend_mask_pipeline();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-m26-blend-enc"),
            });
        for (ubuf, wg_x, wg_y, wg_z) in &dispatches {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("libimg-m26-blend-bg"),
                layout: &pipe.layout,
                entries: &[
                    bg_entry(0, &ubuf.buffer),
                    bg_entry(1, &src_buf.buffer),
                    bg_entry(2, &dst_buf.buffer),
                    bg_entry(3, &mask_buf.buffer),
                    bg_entry(4, &tile_buf.buffer),
                ],
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("libimg-m26-blend-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(*wg_x, *wg_y, *wg_z);
            ledger.record_dispatch();
        }
        let (pixels, t_shader_ns, t_readback_ns) = self.finish_m26_readback(
            &ledger,
            enc,
            &dst_buf.buffer,
            &rb_buf.buffer,
            frame_bytes,
            px,
        )?;
        drop(rb_buf);
        drop(dispatches);
        drop(tile_buf);
        drop(mask_buf);
        drop(dst_buf);
        drop(src_buf);

        Ok(GpuBlendOutput {
            output: GpuGraphOutput {
                width: dims.0,
                height: dims.1,
                pixels,
                telemetry: GpuStageTelemetry {
                    t_upload_ns,
                    t_shader_ns,
                    t_gpu_ns: None,
                    t_readback_ns,
                    used_timestamp_query: false,
                    used_zero_copy: false,
                    memory_architecture: self.memory_architecture(),
                    transfer: ledger.snapshot(),
                },
            },
            total_tiles,
            active_tiles,
            skipped_tiles: total_tiles.saturating_sub(active_tiles),
        })
    }

    /// Apply a [`GpuSpatialFx`] primitive on the GPU via [`M26_SPATIAL_FX_WGSL`]
    /// in a single command-buffer submission (`0` intermediate CPU readbacks,
    /// `vram_live_bytes == 0` on return).
    ///
    /// `guide` is accepted only for [`GpuSpatialFx::Guided`] (pass `None` for
    /// self-guided filtering and all other variants).
    pub fn apply_spatial_fx_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        guide: Option<&[[f32; 4]]>,
        fx: GpuSpatialFx,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        fx.validate()?;
        let (eff, px, frame_bytes) = self.validate_m26_frame(dims, budget)?;
        check_slice_len(src.len(), px, "m26 spatial src")?;
        if let Some(g) = guide {
            if !matches!(fx, GpuSpatialFx::Guided(_)) {
                return Err(ImgError::malformed(
                    "external guide image is only valid for GpuSpatialFx::Guided",
                    None,
                ));
            }
            check_slice_len(g.len(), px, "m26 spatial guide")?;
            if (px as u64) > u64::from(u32::MAX / 4) {
                return Err(ImgError::overflow(
                    "m26_guided_ext_index",
                    Some(px as u64),
                    Some(u64::from(u32::MAX / 4)),
                ));
            }
        }
        if let Some(bypass) = fx.bypass_kind() {
            eff.check_alloc_bytes(frame_bytes)?;
            let mut pixels = try_alloc_rgba(px, &eff, frame_bytes)?;
            apply_spatial_bypass_into(bypass, src, &mut pixels);
            return Ok(GpuGraphOutput {
                width: dims.0,
                height: dims.1,
                pixels,
                telemetry: self.zero_telemetry(),
            });
        }

        let ledger = GpuVramLedger::new();
        let t_up = Instant::now();
        let src_buf = self.upload_storage_bytes(
            &ledger,
            "libimg-m26-sfx-src",
            bytemuck::cast_slice(src),
            wgpu::BufferUsages::empty(),
            &eff,
        )?;
        let guide_buf = match guide {
            Some(g) => Some(self.upload_storage_bytes(
                &ledger,
                "libimg-m26-sfx-guide",
                bytemuck::cast_slice(g),
                wgpu::BufferUsages::empty(),
                &eff,
            )?),
            None => None,
        };
        let dst_buf = self.alloc_buffer(
            &ledger,
            "libimg-m26-sfx-dst",
            frame_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            &eff,
        )?;
        let prep =
            self.prepare_m26_spatial(&ledger, dims, frame_bytes, fx, guide_buf.is_some(), &eff)?;
        let rb_buf = self.alloc_buffer(
            &ledger,
            "libimg-m26-sfx-rb",
            frame_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            &eff,
        )?;
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-m26-sfx-enc"),
            });
        self.encode_m26_spatial(
            &mut enc,
            &ledger,
            &prep,
            &src_buf.buffer,
            guide_buf.as_ref().map(|b| &b.buffer),
            &dst_buf.buffer,
        );
        let (pixels, t_shader_ns, t_readback_ns) = self.finish_m26_readback(
            &ledger,
            enc,
            &dst_buf.buffer,
            &rb_buf.buffer,
            frame_bytes,
            px,
        )?;
        drop(rb_buf);
        drop(prep);
        drop(dst_buf);
        drop(guide_buf);
        drop(src_buf);

        Ok(GpuGraphOutput {
            width: dims.0,
            height: dims.1,
            pixels,
            telemetry: GpuStageTelemetry {
                t_upload_ns,
                t_shader_ns,
                t_gpu_ns: None,
                t_readback_ns,
                used_timestamp_query: false,
                used_zero_copy: false,
                memory_architecture: self.memory_architecture(),
                transfer: ledger.snapshot(),
            },
        })
    }
}

// ============================================================================
// BatchDoubleBuffer: double-buffered CPU+GPU batch overlap
// ============================================================================

struct BatchGpuSlot {
    gpu_in: TrackedGpuBuffer,
    gpu_out: TrackedGpuBuffer,
    readback: TrackedGpuBuffer,
}

/// Persistent two-slot CPU+GPU double-buffering harness for fixed-dimension
/// `RGBA_F32` batches.
///
/// Owns two disjoint reusable host input buffers, one reusable host output
/// buffer, and two persistent GPU `(input, output, readback)` buffer triplets
/// tracked under a single VRAM ledger (zero per-frame GPU or host buffer
/// allocations). In [`BatchMode::Overlapped`], a scoped producer thread
/// prepares/decodes frame `N + 1` into the alternate host slot while the
/// calling thread uploads, executes, reads back, and consumes frame `N`.
///
/// Call [`Self::into_stats`] to destroy all retained GPU buffers and inspect
/// the final [`GpuTransferStats`] (`vram_live_bytes == 0`).
pub struct BatchDoubleBuffer {
    owner_backend_id: u64,
    width: u32,
    height: u32,
    pixels: usize,
    frame_bytes: u64,
    host_bytes: u64,
    retained_vram_bytes: u64,
    host_slots: [Vec<[f32; 4]>; 2],
    host_out: Vec<[f32; 4]>,
    gpu_slots: [BatchGpuSlot; 2],
    ledger: Arc<GpuVramLedger>,
    // Must stay last so all `TrackedGpuBuffer`s drop before `DeviceLease::drop`
    // acquires `WGPU_LOADER_LIFECYCLE_LOCK` if this outlives `WgpuBackend`.
    _device_lease: Arc<DeviceLease>,
}

impl std::fmt::Debug for BatchDoubleBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchDoubleBuffer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("retained_vram_bytes", &self.retained_vram_bytes)
            .field("host_bytes", &self.host_bytes)
            .finish_non_exhaustive()
    }
}

impl BatchDoubleBuffer {
    /// Allocate a persistent 2-slot double buffer for `width × height`
    /// `RGBA_F32` frames, enforcing `budget` jointly across all 3 host buffers
    /// and 6 GPU buffers (`9 * frame_bytes`).
    pub fn new(
        backend: &WgpuBackend,
        width: u32,
        height: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let (eff, pixels, frame_bytes) = backend.validate_m26_frame((width, height), budget)?;
        let host_bytes = frame_bytes
            .checked_mul(3)
            .ok_or_else(|| ImgError::overflow("m26_batch_host_bytes", Some(frame_bytes), None))?;
        let vram_bytes = frame_bytes
            .checked_mul(6)
            .ok_or_else(|| ImgError::overflow("m26_batch_vram_bytes", Some(frame_bytes), None))?;
        let total_bytes = host_bytes
            .checked_add(vram_bytes)
            .ok_or_else(|| ImgError::overflow("m26_batch_total_bytes", Some(vram_bytes), None))?;
        eff.check_alloc_bytes(total_bytes)?;

        let gpu_budget = subtract_budget(&eff, host_bytes)?;
        let ledger = GpuVramLedger::new();
        let alloc_slot = |idx: usize| -> ImgResult<BatchGpuSlot> {
            let in_lbl = if idx == 0 {
                "libimg-m26-batch-in0"
            } else {
                "libimg-m26-batch-in1"
            };
            let out_lbl = if idx == 0 {
                "libimg-m26-batch-out0"
            } else {
                "libimg-m26-batch-out1"
            };
            let rb_lbl = if idx == 0 {
                "libimg-m26-batch-rb0"
            } else {
                "libimg-m26-batch-rb1"
            };
            Ok(BatchGpuSlot {
                gpu_in: backend.alloc_buffer(
                    &ledger,
                    in_lbl,
                    frame_bytes,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    BufAllocOpts::STORAGE,
                    &gpu_budget,
                )?,
                gpu_out: backend.alloc_buffer(
                    &ledger,
                    out_lbl,
                    frame_bytes,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    BufAllocOpts::STORAGE,
                    &gpu_budget,
                )?,
                readback: backend.alloc_buffer(
                    &ledger,
                    rb_lbl,
                    frame_bytes,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    BufAllocOpts::HOST_OR_UNIFORM,
                    &gpu_budget,
                )?,
            })
        };
        let gpu_slots = [alloc_slot(0)?, alloc_slot(1)?];
        let retained_vram_bytes = ledger.snapshot().vram_live_bytes;
        let host_slots = [
            try_alloc_rgba(pixels, &eff, total_bytes)?,
            try_alloc_rgba(pixels, &eff, total_bytes)?,
        ];
        let host_out = try_alloc_rgba(pixels, &eff, total_bytes)?;

        Ok(Self {
            owner_backend_id: backend.backend_id,
            width,
            height,
            pixels,
            frame_bytes,
            host_bytes,
            retained_vram_bytes,
            host_slots,
            host_out,
            gpu_slots,
            ledger,
            _device_lease: Arc::clone(&backend.device_lease),
        })
    }

    /// Configured frame dimensions `(width, height)`.
    #[inline]
    pub const fn dims(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Persistent GPU VRAM retained at rest by the two slots (`6 * frame_bytes`).
    #[inline]
    pub const fn retained_vram_bytes(&self) -> u64 {
        self.retained_vram_bytes
    }

    /// Persistent host buffer footprint (`3 * frame_bytes`).
    #[inline]
    pub const fn host_bytes(&self) -> u64 {
        self.host_bytes
    }

    /// Current cumulative VRAM and transfer snapshot.
    #[inline]
    pub fn stats(&self) -> GpuTransferStats {
        self.ledger.snapshot()
    }

    /// Destroy all persistent GPU buffers immediately and return the final
    /// transfer snapshot (`vram_live_bytes == 0`).
    pub fn into_stats(self) -> GpuTransferStats {
        let Self {
            gpu_slots,
            ledger,
            _device_lease,
            ..
        } = self;
        drop(gpu_slots);
        let snap = ledger.snapshot();
        drop(_device_lease);
        snap
    }

    /// Execute `op` across `frame_count` frames in strict order `0..frame_count`.
    ///
    /// - `prepare(idx, dst)` fills a reusable `width * height` host input slot.
    /// - `consume(idx, out)` observes the completed `width * height` output
    ///   slice for frame `idx` before the next frame overwrites it.
    /// - Transient parameter/scratch GPU buffers are allocated once per batch
    ///   and destroyed before returning (so `self.stats().vram_live_bytes ==
    ///   self.retained_vram_bytes()`).
    pub fn run_op<P, C>(
        &mut self,
        backend: &WgpuBackend,
        frame_count: usize,
        op: BatchGpuOp<'_>,
        mode: BatchMode,
        budget: &ResourceBudget,
        callbacks: (P, C),
    ) -> ImgResult<BatchReport>
    where
        P: FnMut(usize, &mut [[f32; 4]]) -> ImgResult<()> + Send,
        C: FnMut(usize, &[[f32; 4]]) -> ImgResult<()>,
    {
        if self.owner_backend_id != backend.backend_id {
            return Err(ImgError::malformed(
                "BatchDoubleBuffer was created on a different WgpuBackend instance",
                None,
            ));
        }
        budget.validate()?;
        if let BatchGpuOp::SpatialFx(fx) = op {
            fx.validate()?;
        }
        let eff = backend.effective_budget(budget);
        let gpu_budget = subtract_budget(&eff, self.host_bytes)?;
        let before = self.ledger.snapshot();
        if frame_count == 0 {
            return Ok(BatchReport {
                transfer: GpuTransferStats {
                    vram_peak_bytes: before.vram_live_bytes,
                    vram_live_bytes: before.vram_live_bytes,
                    ..GpuTransferStats::default()
                },
                ..BatchReport::default()
            });
        }
        for slot in &mut self.host_slots {
            if slot.len() != self.pixels {
                *slot = try_alloc_rgba(self.pixels, &eff, self.host_bytes)?;
            }
        }

        let dims = (self.width, self.height);
        let t_wall = Instant::now();
        let prep_op =
            match op {
                BatchGpuOp::PointwiseGrade(p) if p.is_identity() => PreparedBatchOp::CopyIdentity,
                BatchGpuOp::PointwiseGrade(p) => PreparedBatchOp::Grade(
                    backend.prepare_m26_grade(&self.ledger, dims, p, &gpu_budget)?,
                ),
                BatchGpuOp::SpatialFx(fx) => match fx.bypass_kind() {
                    Some(b) => PreparedBatchOp::SpatialBypass(b),
                    None => PreparedBatchOp::Spatial(Box::new(backend.prepare_m26_spatial(
                        &self.ledger,
                        dims,
                        self.frame_bytes,
                        fx,
                        false,
                        &gpu_budget,
                    )?)),
                },
            };
        let batch_peak = self.ledger.snapshot().vram_live_bytes;

        let (prepare, consume) = callbacks;
        let run_res = if mode == BatchMode::Overlapped && frame_count >= 2 {
            self.run_overlapped_inner(backend, frame_count, &prep_op, prepare, consume)
        } else {
            self.run_sequential_inner(backend, frame_count, &prep_op, prepare, consume)
        };
        drop(prep_op);
        let timings = run_res?;
        let total_wall_ns = elapsed_ns_nonzero(t_wall.elapsed());
        let after = self.ledger.snapshot();
        let sum_ns = timings
            .cpu_prep_ns
            .saturating_add(timings.gpu_exec_ns)
            .saturating_add(timings.cpu_consume_ns);

        Ok(BatchReport {
            frames_processed: frame_count,
            overlapped: timings.overlapped,
            total_wall_ns,
            cpu_prep_ns: timings.cpu_prep_ns,
            gpu_exec_ns: timings.gpu_exec_ns,
            cpu_consume_ns: timings.cpu_consume_ns,
            prep_wait_ns: timings.prep_wait_ns,
            overlap_saved_ns: sum_ns.saturating_sub(total_wall_ns),
            transfer: GpuTransferStats {
                vram_peak_bytes: batch_peak,
                vram_live_bytes: after.vram_live_bytes,
                h2d_bytes: after.h2d_bytes.saturating_sub(before.h2d_bytes),
                d2h_bytes: after.d2h_bytes.saturating_sub(before.d2h_bytes),
                compute_dispatches: after
                    .compute_dispatches
                    .saturating_sub(before.compute_dispatches),
                readback_count: after.readback_count.saturating_sub(before.readback_count),
            },
        })
    }

    fn exec_uploaded_frame(
        backend: &WgpuBackend,
        ledger: &GpuVramLedger,
        slot: &BatchGpuSlot,
        prep_op: &PreparedBatchOp,
        frame_bytes: u64,
        host_out: &mut [[f32; 4]],
    ) -> ImgResult<()> {
        let mut enc = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-m26-batch-enc"),
            });
        match prep_op {
            PreparedBatchOp::Grade(g) => {
                backend.encode_m26_grade(
                    &mut enc,
                    ledger,
                    g,
                    &slot.gpu_in.buffer,
                    &slot.gpu_out.buffer,
                );
            }
            PreparedBatchOp::Spatial(s) => {
                backend.encode_m26_spatial(
                    &mut enc,
                    ledger,
                    s,
                    &slot.gpu_in.buffer,
                    None,
                    &slot.gpu_out.buffer,
                );
            }
            PreparedBatchOp::CopyIdentity | PreparedBatchOp::SpatialBypass(_) => return Ok(()),
        }
        enc.copy_buffer_to_buffer(
            &slot.gpu_out.buffer,
            0,
            &slot.readback.buffer,
            0,
            frame_bytes,
        );
        backend.queue.submit(Some(enc.finish()));
        let byte_len = host_out.len().checked_mul(16).ok_or_else(|| {
            ImgError::overflow("m26_batch_rb_len", Some(host_out.len() as u64), Some(16))
        })?;
        backend.map_read_with(
            ledger,
            &slot.readback.buffer,
            frame_bytes,
            byte_len,
            |raw| copy_le_bytes_into_rgba(raw, host_out),
        )
    }

    fn run_sequential_inner<P, C>(
        &mut self,
        backend: &WgpuBackend,
        frame_count: usize,
        prep_op: &PreparedBatchOp,
        mut prepare: P,
        mut consume: C,
    ) -> ImgResult<BatchTimings>
    where
        P: FnMut(usize, &mut [[f32; 4]]) -> ImgResult<()>,
        C: FnMut(usize, &[[f32; 4]]) -> ImgResult<()>,
    {
        let mut t = BatchTimings::default();
        for idx in 0..frame_count {
            let sid = idx & 1;
            let tp = Instant::now();
            prepare(idx, &mut self.host_slots[sid])?;
            t.cpu_prep_ns = t
                .cpu_prep_ns
                .saturating_add(elapsed_ns_nonzero(tp.elapsed()));

            let tg = Instant::now();
            match prep_op {
                PreparedBatchOp::CopyIdentity => {
                    self.host_out.copy_from_slice(&self.host_slots[sid]);
                }
                PreparedBatchOp::SpatialBypass(b) => {
                    apply_spatial_bypass_into(*b, &self.host_slots[sid], &mut self.host_out);
                }
                PreparedBatchOp::Grade(_) | PreparedBatchOp::Spatial(_) => {
                    backend.queue.write_buffer(
                        &self.gpu_slots[sid].gpu_in.buffer,
                        0,
                        bytemuck::cast_slice(&self.host_slots[sid]),
                    );
                    self.ledger.record_h2d(self.frame_bytes);
                    Self::exec_uploaded_frame(
                        backend,
                        &self.ledger,
                        &self.gpu_slots[sid],
                        prep_op,
                        self.frame_bytes,
                        &mut self.host_out,
                    )?;
                }
            }
            t.gpu_exec_ns = t
                .gpu_exec_ns
                .saturating_add(elapsed_ns_nonzero(tg.elapsed()));

            let tc = Instant::now();
            consume(idx, &self.host_out)?;
            t.cpu_consume_ns = t
                .cpu_consume_ns
                .saturating_add(elapsed_ns_nonzero(tc.elapsed()));
        }
        Ok(t)
    }

    fn run_overlapped_inner<P, C>(
        &mut self,
        backend: &WgpuBackend,
        frame_count: usize,
        prep_op: &PreparedBatchOp,
        prepare: P,
        mut consume: C,
    ) -> ImgResult<BatchTimings>
    where
        P: FnMut(usize, &mut [[f32; 4]]) -> ImgResult<()> + Send,
        C: FnMut(usize, &[[f32; 4]]) -> ImgResult<()>,
    {
        type SlotBuf = (usize, Vec<[f32; 4]>);
        type ReadyMsg = (usize, usize, Vec<[f32; 4]>, ImgResult<()>);

        let (free_tx, free_rx) = sync_channel::<SlotBuf>(2);
        let (ready_tx, ready_rx) = sync_channel::<ReadyMsg>(2);
        let b0 = core::mem::take(&mut self.host_slots[0]);
        let b1 = core::mem::take(&mut self.host_slots[1]);
        if let Err(e) = free_tx.send((0, b0)) {
            self.host_slots[0] = e.0.1;
        }
        if let Err(e) = free_tx.send((1, b1)) {
            self.host_slots[1] = e.0.1;
        }

        // Moved once into the producer thread (or reclaimed on spawn failure);
        // never contended during frame execution.
        let prod_args = Mutex::new(Some((prepare, free_rx, ready_tx)));
        let stop = AtomicBool::new(false);
        let stop_ref = &stop;
        let args_ref = &prod_args;

        let mut recovered: [Option<Vec<[f32; 4]>>; 2] = [None, None];
        let mut fallback_needed = false;
        let mut timings = BatchTimings::default();
        let mut first_err: Option<ImgError> = None;

        let gpu_slots = &self.gpu_slots;
        let ledger = &self.ledger;
        let frame_bytes = self.frame_bytes;
        let host_out = &mut self.host_out;

        std::thread::scope(|scope| {
            let spawn_res = std::thread::Builder::new()
                .name(String::from("libimg-batch-prep"))
                .spawn_scoped(scope, move || {
                    let mut prep_ns = 0u64;
                    let mut held: [Option<Vec<[f32; 4]>>; 2] = [None, None];
                    let Some((mut prep_fn, rx, tx)) =
                        args_ref.lock().ok().and_then(|mut g| g.take())
                    else {
                        return (prep_ns, held);
                    };
                    for idx in 0..frame_count {
                        if stop_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let Ok((sid, mut buf)) = rx.recv() else {
                            break;
                        };
                        if stop_ref.load(Ordering::Acquire) {
                            held[sid & 1] = Some(buf);
                            break;
                        }
                        let tp = Instant::now();
                        let res = prep_fn(idx, &mut buf);
                        prep_ns = prep_ns.saturating_add(elapsed_ns_nonzero(tp.elapsed()));
                        let failed = res.is_err();
                        if let Err(e) = tx.send((idx, sid, buf, res)) {
                            held[e.0.1 & 1] = Some(e.0.2);
                            break;
                        }
                        if failed {
                            break;
                        }
                    }
                    drop(tx);
                    while let Ok((sid, buf)) = rx.recv() {
                        held[sid & 1] = Some(buf);
                    }
                    (prep_ns, held)
                });

            let Ok(handle) = spawn_res else {
                fallback_needed = true;
                drop(free_tx);
                return;
            };

            timings.overlapped = true;
            let mut producer_disconnected = false;
            for expected_idx in 0..frame_count {
                let tw = Instant::now();
                let msg = ready_rx.recv();
                timings.prep_wait_ns = timings
                    .prep_wait_ns
                    .saturating_add(tw.elapsed().as_nanos() as u64);
                let Ok((idx, sid, buf, prep_res)) = msg else {
                    producer_disconnected = true;
                    break;
                };
                if let Err(err) = prep_res {
                    recovered[sid & 1] = Some(buf);
                    first_err = Some(err);
                    break;
                }
                if idx != expected_idx {
                    recovered[sid & 1] = Some(buf);
                    first_err = Some(ImgError::malformed(
                        "BatchDoubleBuffer received out-of-order frame",
                        None,
                    ));
                    break;
                }

                let tg = Instant::now();
                let exec_res = match prep_op {
                    PreparedBatchOp::CopyIdentity => {
                        host_out.copy_from_slice(&buf);
                        if let Err(e) = free_tx.send((sid, buf)) {
                            recovered[e.0.0 & 1] = Some(e.0.1);
                        }
                        Ok(())
                    }
                    PreparedBatchOp::SpatialBypass(b) => {
                        apply_spatial_bypass_into(*b, &buf, host_out);
                        if let Err(e) = free_tx.send((sid, buf)) {
                            recovered[e.0.0 & 1] = Some(e.0.1);
                        }
                        Ok(())
                    }
                    PreparedBatchOp::Grade(_) | PreparedBatchOp::Spatial(_) => {
                        backend.queue.write_buffer(
                            &gpu_slots[sid & 1].gpu_in.buffer,
                            0,
                            bytemuck::cast_slice(&buf),
                        );
                        ledger.record_h2d(frame_bytes);
                        // Release the host slot right after staging so the
                        // producer can keep filling while the GPU executes.
                        if let Err(e) = free_tx.send((sid, buf)) {
                            recovered[e.0.0 & 1] = Some(e.0.1);
                        }
                        Self::exec_uploaded_frame(
                            backend,
                            ledger,
                            &gpu_slots[sid & 1],
                            prep_op,
                            frame_bytes,
                            host_out,
                        )
                    }
                };
                timings.gpu_exec_ns = timings
                    .gpu_exec_ns
                    .saturating_add(elapsed_ns_nonzero(tg.elapsed()));
                if let Err(err) = exec_res {
                    first_err = Some(err);
                    break;
                }

                let tc = Instant::now();
                let c_res = consume(idx, host_out);
                timings.cpu_consume_ns = timings
                    .cpu_consume_ns
                    .saturating_add(elapsed_ns_nonzero(tc.elapsed()));
                if let Err(err) = c_res {
                    first_err = Some(err);
                    break;
                }
            }

            stop_ref.store(true, Ordering::Release);
            drop(free_tx);
            while let Ok((_, sid, buf, _)) = ready_rx.recv() {
                recovered[sid & 1] = Some(buf);
            }
            if let Ok((prep_ns, held)) = handle.join() {
                timings.cpu_prep_ns = prep_ns;
                for (i, slot) in held.into_iter().enumerate() {
                    if let Some(buf) = slot {
                        recovered[i] = Some(buf);
                    }
                }
                if first_err.is_none() && producer_disconnected {
                    first_err = Some(ImgError::malformed(
                        "BatchDoubleBuffer producer disconnected unexpectedly",
                        None,
                    ));
                }
            } else if first_err.is_none() {
                first_err = Some(ImgError::malformed(
                    "BatchDoubleBuffer producer thread panicked",
                    None,
                ));
            }
        });

        for (i, slot) in recovered.into_iter().enumerate() {
            if let Some(buf) = slot {
                self.host_slots[i] = buf;
            }
        }

        if fallback_needed {
            let Some((prep_fn, rx, _tx)) = prod_args.into_inner().ok().flatten() else {
                return Err(ImgError::malformed(
                    "BatchDoubleBuffer failed to recover producer after spawn failure",
                    None,
                ));
            };
            while let Ok((sid, buf)) = rx.recv() {
                self.host_slots[sid & 1] = buf;
            }
            return self.run_sequential_inner(backend, frame_count, prep_op, prep_fn, consume);
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(timings)
    }
}

#[derive(Default)]
struct BatchTimings {
    overlapped: bool,
    cpu_prep_ns: u64,
    gpu_exec_ns: u64,
    cpu_consume_ns: u64,
    prep_wait_ns: u64,
}
