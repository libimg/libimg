//! Deterministic, `ResourceBudget`-checked, pure-image multi-frame Burst HDR and
//! denoise RAW mosaic merge for 2×2 Bayer and 6×6 X-Trans sensors.
//!
//! Operates directly on pre-white-balance CFA mosaics (zero catalog, project, or
//! document state):
//! 1. Per-frame black/white linearization and exposure-EV normalization into the
//!    reference frame's scene-referred linear radiance scale (`1.0` = reference
//!    white level; `> 1.0` = recovered HDR highlights).
//! 2. Optional CFA-phase-preserving global integer `(dx, dy)` alignment
//!    (multiples of `2` for Bayer, `6` for X-Trans) via truncated-L1 matching.
//! 3. Noise-model-scaled (`read_noise`, `shot_noise`, plus quantization floor)
//!    bilinearly-smoothed block and per-pixel robust ghost rejection.
//! 4. Soft-feathered saturation weighting, inverse-variance SNR stacking for
//!    shadow/midtone denoising (evaluated at the reference-predicted signal to
//!    avoid downward variance bias), and ghost-consistent clipped-highlight
//!    replacement from shorter-EV unclipped frames.

use libimg_core::{
    BitDepth, CfaPattern, DecodeCapabilities, ImgError, ImgResult, ResourceBudget, SeekTier,
};
use serde::{Deserialize, Serialize};

use crate::demosaic::{DevelopParams, develop_linear_cfa_f32_pixels};
use crate::dng::DngFloatMosaic;
use crate::unpack::{
    RawMosaicBuffer, XTransPattern, bayer_phase_index, try_alloc_vec_cap, try_alloc_vec_filled,
    validate_cfa_pattern,
};

/// Maximum number of input frames accepted by a single burst merge call.
pub const MAX_BURST_FRAMES: usize = 64;

/// Maximum absolute `exposure_ev` accepted per frame (in stops, `±16 EV`).
pub const MAX_BURST_EV_ABS: f32 = 16.0;

/// Maximum global integer alignment search radius in pixels.
pub const MAX_BURST_ALIGN_RADIUS: u32 = 24;

/// Maximum spatial block edge (in pixels) for block-level ghost scoring.
pub const MAX_BURST_BLOCK_SIZE: u32 = 64;

const MAX_BURST_SAMPLE: f64 = 1.0e12;
const CLIP_FEATHER_FRAC: f64 = 0.08;
const MIN_ALIGN_PAIRS: u32 = 16;
const ALIGN_L1_CAP: f64 = 0.15;
const ALIGN_TARGET_GRID: u32 = 64;
const ALIGN_SCORE_SCALE: f64 = 1_000_000.0;
const SUBPIXEL_IMPROVE_EPS: f64 = 1.0e-6;
const GHOST_REJECT_REPORT_THRESH: f64 = 0.1;

const fn default_clip_threshold() -> f32 {
    0.98
}

const fn default_ghost_rejection() -> f32 {
    1.0
}

const fn default_read_noise() -> f32 {
    0.005
}

const fn default_shot_noise() -> f32 {
    0.001
}

const fn default_block_size() -> u32 {
    8
}

/// One integer `u16` CFA mosaic frame in a multi-frame RAW burst.
#[derive(Debug, Clone, Copy)]
pub struct BurstFrame<'a> {
    /// Source Bayer or 6×6 X-Trans mosaic.
    pub mosaic: &'a RawMosaicBuffer,
    /// Relative exposure in EV stops (higher = brighter/longer exposure, e.g.
    /// `-2.0`, `0.0`, `+2.0`). Must be finite and in `[-16.0, 16.0]`.
    pub exposure_ev: f32,
    /// Per-phase black level matching [`DevelopParams::black_level`].
    pub black_level: [f32; 4],
    /// Per-phase white level matching [`DevelopParams::white_level`].
    pub white_level: [f32; 4],
}

impl<'a> BurstFrame<'a> {
    /// Construct a frame with zero black level and full-scale white level
    /// derived from `mosaic`'s bit depth (`(1 << bits) - 1`).
    #[must_use]
    pub fn new(mosaic: &'a RawMosaicBuffer, exposure_ev: f32) -> Self {
        let bits = u32::from(mosaic.spec.format.bit_depth.bits().clamp(1, 16));
        let white = ((1u32 << bits) - 1) as f32;
        Self {
            mosaic,
            exposure_ev,
            black_level: [0.0; 4],
            white_level: [white; 4],
        }
    }

    /// Construct a frame copying `black_level` and `white_level` from `params`.
    #[must_use]
    pub const fn from_params(
        mosaic: &'a RawMosaicBuffer,
        exposure_ev: f32,
        params: &DevelopParams,
    ) -> Self {
        Self {
            mosaic,
            exposure_ev,
            black_level: params.black_level,
            white_level: params.white_level,
        }
    }

    /// Override per-phase black and white levels.
    #[must_use]
    pub const fn with_levels(mut self, black_level: [f32; 4], white_level: [f32; 4]) -> Self {
        self.black_level = black_level;
        self.white_level = white_level;
        self
    }
}

/// One pre-linearized, pre-white-balance `f32` CFA frame in a RAW burst.
///
/// Non-finite sample values are handled safely without propagating `NaN`/`Inf`:
/// `NaN` samples are treated as missing/invalid, negative and `-Inf` samples
/// clamp to `0.0`, and `+Inf` samples are treated as clipped at `clip_level`.
#[derive(Debug, Clone, Copy)]
pub struct BurstFrameF32<'a> {
    /// Row-major `f32` CFA samples (`width * height`).
    pub samples: &'a [f32],
    /// Relative exposure in EV stops (`[-16.0, 16.0]`).
    pub exposure_ev: f32,
    /// Sensor saturation level in the frame's own linear units (typically `1.0`).
    /// Must be finite and strictly positive (`<= 1.0e12`).
    pub clip_level: f32,
}

impl<'a> BurstFrameF32<'a> {
    /// Construct a pre-linearized frame with `clip_level = 1.0`.
    #[must_use]
    pub const fn new(samples: &'a [f32], exposure_ev: f32) -> Self {
        Self {
            samples,
            exposure_ev,
            clip_level: 1.0,
        }
    }

    /// Override the frame's linear saturation level.
    #[must_use]
    pub const fn with_clip_level(mut self, clip_level: f32) -> Self {
        self.clip_level = clip_level;
        self
    }
}

/// Configuration for [`merge_raw_burst`] and [`merge_raw_burst_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BurstMergeOptions {
    /// Index of the reference frame defining output geometry, ghost-rejection
    /// anchor, and `1.0` exposure scale (default `0`).
    #[serde(default)]
    pub reference_index: usize,
    /// Normalized saturation threshold in `(0.0, 1.0]` (default `0.98`).
    /// Samples at or above this fraction of white/clip level are treated as
    /// clipped; weights feather smoothly starting `8%` below this threshold.
    #[serde(default = "default_clip_threshold")]
    pub clip_threshold: f32,
    /// Robust motion/ghost rejection strength in `[0.0, 4.0]` (`0.0` disables
    /// ghost rejection; `1.0` is balanced; higher is stricter).
    #[serde(default = "default_ghost_rejection")]
    pub ghost_rejection: f32,
    /// Normalized sensor read-noise standard deviation in `[0.0, 1.0]`
    /// (default `0.005`).
    #[serde(default = "default_read_noise")]
    pub read_noise: f32,
    /// Normalized Poisson shot-noise variance coefficient in `[0.0, 1.0]`
    /// (`Var(y) = read_noise^2 + shot_noise * y`; default `0.001`).
    #[serde(default = "default_shot_noise")]
    pub shot_noise: f32,
    /// Spatial block edge in pixels (`1..=64`, default `8`) used to compute
    /// bilinearly-smoothed local block ghost-consistency weights.
    #[serde(default = "default_block_size")]
    pub block_size: u32,
    /// Optional global alignment search radius in pixels (`0..=24`, default `0`
    /// = disabled). When `subpixel_align` is `false`, shifts are restricted to
    /// CFA-phase-preserving multiples of `2` (Bayer) or `6` (X-Trans).
    #[serde(default)]
    pub max_align_shift: u32,
    /// When `true` and `max_align_shift > 0`, refine global translation
    /// alignment to quarter-pixel (`0.25 px`) precision using same-phase
    /// bilinear (Bayer) or same-channel local-linear (X-Trans) CFA resampling.
    /// Defaults to `false`, preserving bit-exact integer alignment and
    /// single-frame identity.
    #[serde(default)]
    pub subpixel_align: bool,
}

impl Default for BurstMergeOptions {
    fn default() -> Self {
        Self {
            reference_index: 0,
            clip_threshold: default_clip_threshold(),
            ghost_rejection: default_ghost_rejection(),
            read_noise: default_read_noise(),
            shot_noise: default_shot_noise(),
            block_size: default_block_size(),
            max_align_shift: 0,
            subpixel_align: false,
        }
    }
}

impl BurstMergeOptions {
    /// Validate all option bounds at the API boundary.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.clip_threshold.is_finite()
            || self.clip_threshold <= 0.0
            || self.clip_threshold > 1.0
        {
            return Err(ImgError::malformed(
                "burst clip_threshold must be finite and in (0.0, 1.0]",
                None,
            ));
        }
        if !self.ghost_rejection.is_finite() || !(0.0..=4.0).contains(&self.ghost_rejection) {
            return Err(ImgError::malformed(
                "burst ghost_rejection must be finite and in [0.0, 4.0]",
                None,
            ));
        }
        for (name, v) in [
            ("read_noise", self.read_noise),
            ("shot_noise", self.shot_noise),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("burst {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        if !(1..=MAX_BURST_BLOCK_SIZE).contains(&self.block_size) {
            return Err(ImgError::malformed_bounds(
                "burst block_size must be in 1..=64",
                None,
                u64::from(MAX_BURST_BLOCK_SIZE),
                u64::from(self.block_size),
            ));
        }
        if self.max_align_shift > MAX_BURST_ALIGN_RADIUS {
            return Err(ImgError::malformed_bounds(
                "burst max_align_shift exceeds maximum radius",
                None,
                u64::from(MAX_BURST_ALIGN_RADIUS),
                u64::from(self.max_align_shift),
            ));
        }
        Ok(())
    }
}

/// Deterministic summary counters returned alongside a merged burst mosaic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BurstMergeStats {
    /// Number of input frames merged.
    pub frame_count: usize,
    /// Reference frame index used as the exposure and geometry anchor.
    pub reference_index: usize,
    /// Reference frame `exposure_ev`.
    pub reference_ev: f32,
    /// Maximum finite linear sample value in the merged output.
    pub max_scene_value: f32,
    /// Number of pixels where the reference frame was clipped (`>= clip_threshold`).
    pub clipped_ref_pixels: u64,
    /// Number of clipped reference pixels recovered from at least one valid
    /// unclipped, ghost-consistent alternate frame.
    pub recovered_highlight_pixels: u64,
    /// Number of unclipped alternate-frame pixel samples whose combined robust
    /// ghost weight fell below `0.1`.
    pub ghost_rejected_samples: u64,
    /// Applied integer `(dx, dy)` translation per input frame (alternate sample
    /// read at `(x + dx, y + dy)`; rounded from [`Self::frame_shifts_f32`] when
    /// `subpixel_align` is `true`).
    pub frame_shifts: Vec<(i32, i32)>,
    /// Applied `(dx, dy)` translation in pixels per input frame (quarter-pixel
    /// quantized when `subpixel_align` is `true`; exact integer values
    /// matching [`Self::frame_shifts`] when `false`).
    #[serde(default)]
    pub frame_shifts_f32: Vec<(f32, f32)>,
}

/// Scene-referred linear pre-white-balance CFA mosaic produced by
/// [`merge_raw_burst`] or [`merge_raw_burst_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct BurstMergeOutput {
    pub width: u32,
    pub height: u32,
    pub pattern: CfaPattern,
    pub xtrans_pattern: Option<XTransPattern>,
    pub capabilities: DecodeCapabilities,
    /// Row-major finite, non-negative linear CFA samples (`width * height`) in
    /// the reference frame's exposure scale (`> 1.0` preserves HDR highlights).
    ///
    /// Multi-frame merges (and `f32` inputs) clamp extreme outputs to `1.0e12`,
    /// whereas a single-frame `u16` merge clamps overflowing linearized values
    /// to `f32::MAX` to match `normalize_mosaic_rect_f32_into` bit-for-bit.
    pub samples: Vec<f32>,
    pub stats: BurstMergeStats,
}

impl BurstMergeOutput {
    /// Develop this merged scene-referred `f32` CFA mosaic into RGBA `f32`
    /// pixels (preserving `> 1.0` HDR highlights into tone mapping or when
    /// `params.clamp_output == false`).
    ///
    /// Because `samples` are already linearized, `params.black_level` and
    /// `params.white_level` are validated but not re-applied.
    pub fn develop_pixels(
        &self,
        params: &DevelopParams,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<[f32; 4]>> {
        self.develop_pixels_with_simd(params, false, budget)
    }

    /// Same as [`Self::develop_pixels`], optionally enabling SIMD demosaic
    /// kernels when compiled with `feature = "simd"`.
    pub fn develop_pixels_with_simd(
        &self,
        params: &DevelopParams,
        simd_enabled: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<[f32; 4]>> {
        develop_linear_cfa_f32_pixels(
            (self.width, self.height),
            self.pattern,
            self.xtrans_pattern,
            &self.samples,
            params,
            simd_enabled,
            budget,
        )
    }

    /// Copy this merged mosaic into a 32-bit floating-point [`DngFloatMosaic`]
    /// under `budget`.
    pub fn to_float_mosaic(&self, budget: &ResourceBudget) -> ImgResult<DngFloatMosaic> {
        budget.validate()?;
        validate_cfa_pattern(self.pattern)?;
        let px_u64 = budget.check_dimensions(self.width, self.height)?;
        if self.samples.len() as u64 != px_u64 {
            return Err(ImgError::malformed_bounds(
                "burst output sample length mismatch",
                None,
                px_u64,
                self.samples.len() as u64,
            ));
        }
        let bytes = px_u64
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("burst_float_mosaic_bytes", Some(px_u64), Some(4)))?;
        budget.check_alloc_bytes(bytes)?;
        let mut copy = try_alloc_vec_cap::<f32>(self.samples.len(), budget)?;
        for &s in &self.samples {
            copy.push(sanitize_out_f32(s));
        }
        Ok(DngFloatMosaic {
            width: self.width,
            height: self.height,
            pattern: self.pattern,
            bit_depth: BitDepth::new(32)?,
            capabilities: self.capabilities,
            samples: copy,
        })
    }

    /// Quantize this merged mosaic into an integer [`RawMosaicBuffer`] of
    /// `bit_depth` (`8..=16`) after scaling by `2^exposure_ev` and clamping to
    /// `[0.0, 1.0]`, preserving any 6×6 X-Trans tile phase.
    pub fn to_u16_mosaic(
        &self,
        bit_depth: BitDepth,
        exposure_ev: f32,
        budget: &ResourceBudget,
    ) -> ImgResult<RawMosaicBuffer> {
        budget.validate()?;
        validate_cfa_pattern(self.pattern)?;
        if !(8..=16).contains(&bit_depth.bits()) {
            return Err(ImgError::malformed_bounds(
                "RAW mosaic bit depth must be in 8..=16",
                None,
                16,
                u64::from(bit_depth.bits()),
            ));
        }
        if !exposure_ev.is_finite() || exposure_ev.abs() > MAX_BURST_EV_ABS {
            return Err(ImgError::malformed(
                "burst to_u16_mosaic exposure_ev must be finite and in [-16.0, 16.0]",
                None,
            ));
        }
        let px_u64 = budget.check_dimensions(self.width, self.height)?;
        if self.samples.len() as u64 != px_u64 {
            return Err(ImgError::malformed_bounds(
                "burst output sample length mismatch",
                None,
                px_u64,
                self.samples.len() as u64,
            ));
        }
        let bytes = px_u64
            .checked_mul(2)
            .ok_or_else(|| ImgError::overflow("burst_u16_mosaic_bytes", Some(px_u64), Some(2)))?;
        budget.check_alloc_bytes(bytes)?;
        let scale = 2.0f64.powf(f64::from(exposure_ev));
        let max_code = f64::from((1u32 << bit_depth.bits()) - 1);
        let mut out = try_alloc_vec_cap::<u16>(self.samples.len(), budget)?;
        for &s in &self.samples {
            let v = if s.is_nan() || s <= 0.0 {
                0.0
            } else if s.is_infinite() {
                max_code
            } else {
                (f64::from(s) * scale).clamp(0.0, 1.0) * max_code
            };
            out.push(v.round() as u16);
        }
        if self.pattern == CfaPattern::XTrans6x6 {
            let xp = self.xtrans_pattern.unwrap_or(XTransPattern::STANDARD);
            RawMosaicBuffer::new_xtrans(self.width, self.height, xp, bit_depth, out)
        } else {
            RawMosaicBuffer::new(self.width, self.height, self.pattern, bit_depth, out)
        }
    }
}

#[derive(Clone, Copy)]
enum FrameData<'a> {
    U16 {
        samples: &'a [u16],
        black: [f32; 4],
        inv_span: [f32; 4],
    },
    F32 {
        samples: &'a [f32],
        clip_level: f64,
        inv_clip: f64,
    },
}

#[derive(Clone, Copy)]
struct PreparedFrame<'a> {
    data: FrameData<'a>,
    gain: f64,
    inv_gain: f64,
    inv_gain_sq: f64,
    clip_level: f64,
    quant_var: f64,
    dx: i32,
    dy: i32,
    qx: i32,
    qy: i32,
    use_subpixel: bool,
}

#[derive(Clone, Copy)]
struct MergeGeom {
    w: usize,
    h: usize,
    pattern: CfaPattern,
    xtrans: Option<XTransPattern>,
    phase_lut: [u8; 36],
}

impl MergeGeom {
    fn new(w: usize, h: usize, pattern: CfaPattern, xtrans: Option<XTransPattern>) -> Self {
        let mut phase_lut = [0u8; 36];
        if let Some(xp) = xtrans {
            for py in 0..6usize {
                let g_phase = (1 + (py & 1)) as u8;
                for px in 0..6usize {
                    phase_lut[py * 6 + px] = match xp.rgb_index_at(px, py) {
                        0 => 0,
                        1 => g_phase,
                        _ => 3,
                    };
                }
            }
        }
        Self {
            w,
            h,
            pattern,
            xtrans,
            phase_lut,
        }
    }

    #[inline(always)]
    fn phase_at(&self, x: usize, y: usize) -> usize {
        if self.xtrans.is_some() {
            self.phase_lut[(y % 6) * 6 + (x % 6)] as usize
        } else {
            bayer_phase_index(x as u32, y as u32)
        }
    }
}

#[derive(Clone, Copy)]
struct SampleRead {
    /// Sensor-normalized value (`raw_lin / clip_level`, `>= 0.0`).
    y_norm: f64,
    /// Scene-referred radiance in reference-EV units (`raw_lin * inv_gain`).
    e_scene: f64,
    /// False only for `NaN` or out-of-bounds shifted reads.
    valid: bool,
}

impl SampleRead {
    const INVALID: Self = Self {
        y_norm: 0.0,
        e_scene: 0.0,
        valid: false,
    };
}

impl PreparedFrame<'_> {
    #[inline(always)]
    fn read_at(&self, idx: usize, phase: usize) -> SampleRead {
        match self.data {
            FrameData::U16 {
                samples,
                black,
                inv_span,
            } => {
                let lin = ((f32::from(samples[idx]) - black[phase]) * inv_span[phase]).max(0.0);
                let y = if lin.is_finite() {
                    f64::from(lin).min(MAX_BURST_SAMPLE)
                } else {
                    MAX_BURST_SAMPLE
                };
                SampleRead {
                    y_norm: y,
                    e_scene: (y * self.inv_gain).min(MAX_BURST_SAMPLE),
                    valid: true,
                }
            }
            FrameData::F32 {
                samples,
                clip_level,
                inv_clip,
            } => {
                let s = samples[idx];
                if s.is_nan() {
                    return SampleRead::INVALID;
                }
                let lin = if s <= 0.0 {
                    0.0
                } else if s.is_infinite() {
                    clip_level
                } else {
                    f64::from(s).min(MAX_BURST_SAMPLE)
                };
                SampleRead {
                    y_norm: (lin * inv_clip).min(MAX_BURST_SAMPLE),
                    e_scene: (lin * self.inv_gain).min(MAX_BURST_SAMPLE),
                    valid: true,
                }
            }
        }
    }

    #[inline(always)]
    fn read_shifted(&self, gm: &MergeGeom, x: usize, y: usize, phase: usize) -> SampleRead {
        if self.use_subpixel {
            return self.read_shifted_q(gm, (x, y), phase, (self.qx, self.qy));
        }
        let sx = x as isize + self.dx as isize;
        let sy = y as isize + self.dy as isize;
        if sx < 0 || sy < 0 || sx >= gm.w as isize || sy >= gm.h as isize {
            return SampleRead::INVALID;
        }
        // `(dx, dy)` is always a multiple of the CFA period, so `phase` is preserved.
        self.read_at((sy as usize) * gm.w + (sx as usize), phase)
    }

    #[inline(always)]
    fn read_checked(&self, gm: &MergeGeom, sx: isize, sy: isize, phase: usize) -> SampleRead {
        if sx < 0 || sy < 0 || sx >= gm.w as isize || sy >= gm.h as isize {
            return SampleRead::INVALID;
        }
        self.read_at((sy as usize) * gm.w + (sx as usize), phase)
    }

    /// Sample this alternate frame at `(x + qx / 4, y + qy / 4)` without mixing CFA channels.
    ///
    /// Uses exact 1-tap lookup when `(qx, qy)` is a multiple of the CFA period,
    /// same-phase bilinear interpolation for 2×2 Bayer, and a clamped local
    /// weighted-linear fit over same-channel neighbors (`r <= 2.5`) for 6×6 X-Trans.
    /// Saturation `y_norm` takes the maximum across contributing taps so clipped
    /// neighbors cannot masquerade as unclipped radiance.
    fn read_shifted_q(
        &self,
        gm: &MergeGeom,
        pos: (usize, usize),
        phase: usize,
        qshift: (i32, i32),
    ) -> SampleRead {
        let (x, y) = pos;
        let (qx, qy) = qshift;
        if gm.xtrans.is_none() {
            let rx = qx.rem_euclid(8);
            let ry = qy.rem_euclid(8);
            let x0 = x as isize + ((qx - rx) / 4) as isize;
            let y0 = y as isize + ((qy - ry) / 4) as isize;
            let s00 = self.read_checked(gm, x0, y0, phase);
            if !s00.valid {
                return SampleRead::INVALID;
            }
            if rx == 0 && ry == 0 {
                return s00;
            }
            let fx = f64::from(rx) * 0.125;
            let fy = f64::from(ry) * 0.125;
            if ry == 0 {
                let s10 = self.read_checked(gm, x0 + 2, y0, phase);
                if !s10.valid {
                    return SampleRead::INVALID;
                }
                return SampleRead {
                    y_norm: s00.y_norm.max(s10.y_norm),
                    e_scene: (s00.e_scene + (s10.e_scene - s00.e_scene) * fx)
                        .clamp(0.0, MAX_BURST_SAMPLE),
                    valid: true,
                };
            }
            if rx == 0 {
                let s01 = self.read_checked(gm, x0, y0 + 2, phase);
                if !s01.valid {
                    return SampleRead::INVALID;
                }
                return SampleRead {
                    y_norm: s00.y_norm.max(s01.y_norm),
                    e_scene: (s00.e_scene + (s01.e_scene - s00.e_scene) * fy)
                        .clamp(0.0, MAX_BURST_SAMPLE),
                    valid: true,
                };
            }
            let s10 = self.read_checked(gm, x0 + 2, y0, phase);
            let s01 = self.read_checked(gm, x0, y0 + 2, phase);
            let s11 = self.read_checked(gm, x0 + 2, y0 + 2, phase);
            if !s10.valid || !s01.valid || !s11.valid {
                return SampleRead::INVALID;
            }
            let top = s00.e_scene + (s10.e_scene - s00.e_scene) * fx;
            let bot = s01.e_scene + (s11.e_scene - s01.e_scene) * fx;
            return SampleRead {
                y_norm: s00.y_norm.max(s10.y_norm).max(s01.y_norm).max(s11.y_norm),
                e_scene: (top + (bot - top) * fy).clamp(0.0, MAX_BURST_SAMPLE),
                valid: true,
            };
        }

        if qx.rem_euclid(24) == 0 && qy.rem_euclid(24) == 0 {
            return self.read_checked(
                gm,
                x as isize + (qx / 4) as isize,
                y as isize + (qy / 4) as isize,
                phase,
            );
        }
        let rx = qx.rem_euclid(4);
        let ry = qy.rem_euclid(4);
        let bx = x as isize + ((qx - rx) / 4) as isize;
        let by = y as isize + ((qy - ry) / 4) as isize;
        let wi = gm.w as isize;
        let hi = gm.h as isize;
        if bx < 0 || by < 0 || bx + isize::from(rx != 0) >= wi || by + isize::from(ry != 0) >= hi {
            return SampleRead::INVALID;
        }
        let target_ch = xtrans_phase_to_ch(phase);
        if rx == 0 && ry == 0 {
            let bp = gm.phase_at(bx as usize, by as usize);
            if xtrans_phase_to_ch(bp) == target_ch {
                return self.read_at((by as usize) * gm.w + (bx as usize), bp);
            }
        }
        let fx = f64::from(rx) * 0.25;
        let fy = f64::from(ry) * 0.25;
        let (mut s0, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
        let (mut sxx, mut sxy, mut syy) = (0.0f64, 0.0f64, 0.0f64);
        let (mut se, mut sxe, mut sye) = (0.0f64, 0.0f64, 0.0f64);
        let (mut e_base, mut e_min, mut e_max, mut y_max) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut cnt = 0u32;
        for oy in -2isize..=3 {
            let ny = by + oy;
            if ny < 0 || ny >= hi {
                continue;
            }
            let uy = (oy as f64) - fy;
            for ox in -2isize..=3 {
                let ux = (ox as f64) - fx;
                let d2 = ux * ux + uy * uy;
                if d2 > 6.25 {
                    continue;
                }
                let nx = bx + ox;
                if nx < 0 || nx >= wi {
                    continue;
                }
                let np = gm.phase_at(nx as usize, ny as usize);
                if xtrans_phase_to_ch(np) != target_ch {
                    continue;
                }
                let s = self.read_at((ny as usize) * gm.w + (nx as usize), np);
                if !s.valid {
                    continue;
                }
                if cnt == 0 {
                    e_base = s.e_scene;
                    e_min = s.e_scene;
                    e_max = s.e_scene;
                    y_max = s.y_norm;
                } else {
                    e_min = e_min.min(s.e_scene);
                    e_max = e_max.max(s.e_scene);
                    y_max = y_max.max(s.y_norm);
                }
                let wt = 1.0 / (0.25 + d2 * d2);
                let de = s.e_scene - e_base;
                s0 += wt;
                sx += wt * ux;
                sy += wt * uy;
                sxx += wt * ux * ux;
                sxy += wt * ux * uy;
                syy += wt * uy * uy;
                se += wt * de;
                sxe += wt * ux * de;
                sye += wt * uy * de;
                cnt += 1;
            }
        }
        if cnt == 0 || s0 <= 0.0 {
            return SampleRead::INVALID;
        }
        let c00 = sxx * syy - sxy * sxy;
        let c01 = sy * sxy - sx * syy;
        let c02 = sx * sxy - sy * sxx;
        let det = s0 * c00 + sx * c01 + sy * c02;
        let tr = sxx + syy;
        let delta = if cnt >= 3 && det > 1.0e-4 * s0 * tr * tr {
            (c00 * se + c01 * sxe + c02 * sye) / det
        } else {
            se / s0
        };
        let est = if delta.is_finite() {
            (e_base + delta).clamp(e_min, e_max)
        } else {
            e_base
        };
        SampleRead {
            y_norm: y_max,
            e_scene: est.clamp(0.0, MAX_BURST_SAMPLE),
            valid: true,
        }
    }

    #[inline(always)]
    fn scene_var(&self, y_norm_est: f64, read_var: f64, shot_k: f64) -> f64 {
        let y = y_norm_est.clamp(0.0, 1.0);
        let var_norm = (read_var + shot_k * y + self.quant_var).max(1.0e-10);
        let var_lin = var_norm * self.clip_level * self.clip_level;
        (var_lin * self.inv_gain_sq).clamp(1.0e-24, 1.0e30)
    }
}

#[derive(Clone, Copy)]
struct MergeParams {
    t_lo: f64,
    t_hi: f64,
    ghost: f64,
    read_var: f64,
    shot_k: f64,
    bs: usize,
    blk_e0: f64,
    blk_e1: f64,
    px_e0: f64,
    px_e1: f64,
    hl_e0: f64,
    hl_e1: f64,
}

impl MergeParams {
    fn from_options(opts: &BurstMergeOptions) -> Self {
        let t_hi = f64::from(opts.clip_threshold);
        let t_lo = (t_hi * (1.0 - CLIP_FEATHER_FRAC)).min(t_hi);
        let ghost = f64::from(opts.ghost_rejection);
        let inv_g = if ghost > 0.0 { 1.0 / ghost } else { 1.0 };
        let rn = f64::from(opts.read_noise);
        Self {
            t_lo,
            t_hi,
            ghost,
            read_var: rn * rn,
            shot_k: f64::from(opts.shot_noise),
            bs: opts.block_size as usize,
            blk_e0: 1.8 * inv_g,
            blk_e1: 3.6 * inv_g,
            px_e0: 3.0 * inv_g,
            px_e1: 6.0 * inv_g,
            hl_e0: 2.5 * inv_g,
            hl_e1: 5.0 * inv_g,
        }
    }

    #[inline(always)]
    fn sat_weight(&self, y_norm: f64) -> f64 {
        if y_norm <= self.t_lo {
            1.0
        } else if y_norm >= self.t_hi {
            0.0
        } else {
            1.0 - smoothstep_f64(self.t_lo, self.t_hi, y_norm)
        }
    }
}

#[inline(always)]
fn smoothstep_f64(e0: f64, e1: f64, x: f64) -> f64 {
    if e1 <= e0 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn sanitize_out_f32(v: f32) -> f32 {
    if v.is_nan() || v <= 0.0 {
        0.0
    } else if v.is_infinite() {
        MAX_BURST_SAMPLE as f32
    } else {
        v.min(MAX_BURST_SAMPLE as f32)
    }
}

fn validate_frame_count(count: usize, ref_idx: usize, budget: &ResourceBudget) -> ImgResult<()> {
    if count == 0 {
        return Err(ImgError::malformed(
            "burst must contain at least 1 frame",
            None,
        ));
    }
    if count > MAX_BURST_FRAMES {
        return Err(ImgError::malformed_bounds(
            "burst exceeds MAX_BURST_FRAMES",
            None,
            MAX_BURST_FRAMES as u64,
            count as u64,
        ));
    }
    budget.check_frames(count as u32)?;
    if ref_idx >= count {
        return Err(ImgError::malformed_bounds(
            "burst reference_index out of range",
            None,
            count as u64,
            ref_idx as u64,
        ));
    }
    Ok(())
}

fn validate_ev(idx: usize, ev: f32) -> ImgResult<()> {
    if !ev.is_finite() || ev.abs() > MAX_BURST_EV_ABS {
        return Err(ImgError::malformed(
            format!("burst frame {idx} exposure_ev must be finite and in [-16.0, 16.0]"),
            None,
        ));
    }
    Ok(())
}

fn validate_levels(idx: usize, black: [f32; 4], white: [f32; 4]) -> ImgResult<([f32; 4], f64)> {
    let mut inv_span = [0.0f32; 4];
    let mut max_inv = 0.0f64;
    for p in 0..4 {
        let b = black[p];
        let w = white[p];
        if !b.is_finite() || !w.is_finite() || w <= b {
            return Err(ImgError::malformed(
                format!("burst frame {idx} phase {p} requires finite white_level > black_level"),
                None,
            ));
        }
        let span = w - b;
        let inv = 1.0 / span;
        if !span.is_finite() || !inv.is_finite() || inv <= 0.0 {
            return Err(ImgError::malformed(
                format!("burst frame {idx} phase {p} white/black span is non-finite"),
                None,
            ));
        }
        inv_span[p] = inv;
        max_inv = max_inv.max(f64::from(inv));
    }
    let half_lsb = (0.5 * max_inv).min(1.0);
    Ok((inv_span, half_lsb * half_lsb))
}

fn estimate_global_shift(
    gm: &MergeGeom,
    rf: &PreparedFrame<'_>,
    alt: &PreparedFrame<'_>,
    t_hi: f64,
    max_shift: u32,
) -> (i32, i32) {
    let period = if gm.pattern == CfaPattern::XTrans6x6 {
        6i32
    } else {
        2i32
    };
    let max_steps = (max_shift as i32) / period;
    if max_steps <= 0 || gm.w <= period as usize || gm.h <= period as usize {
        return (0, 0);
    }
    let step_x = (gm.w / ALIGN_TARGET_GRID as usize).max(1);
    let step_y = (gm.h / ALIGN_TARGET_GRID as usize).max(1);
    let inv_ref_clip = 1.0 / rf.clip_level;

    let score_shift = |dx: i32, dy: i32| -> Option<f64> {
        let mut sum = 0.0f64;
        let mut cnt = 0u32;
        let mut y = 0usize;
        while y < gm.h {
            let sy = y as isize + dy as isize;
            if sy >= 0 && sy < gm.h as isize {
                let r_row = y * gm.w;
                let a_row = (sy as usize) * gm.w;
                let mut x = 0usize;
                while x < gm.w {
                    let sx = x as isize + dx as isize;
                    if sx >= 0 && sx < gm.w as isize {
                        let phase = gm.phase_at(x, y);
                        let rs = rf.read_at(r_row + x, phase);
                        if rs.valid && rs.y_norm < t_hi {
                            let als = alt.read_at(a_row + (sx as usize), phase);
                            if als.valid && als.y_norm < t_hi {
                                let d = ((als.e_scene - rs.e_scene) * inv_ref_clip).abs();
                                sum += d.min(ALIGN_L1_CAP);
                                cnt += 1;
                            }
                        }
                    }
                    x += step_x;
                }
            }
            y += step_y;
        }
        (cnt >= MIN_ALIGN_PAIRS).then(|| sum / f64::from(cnt))
    };

    let mut best_shift = (0i32, 0i32);
    let mut best_score = score_shift(0, 0).unwrap_or(f64::INFINITY);
    for sy in -max_steps..=max_steps {
        let dy = sy * period;
        for sx in -max_steps..=max_steps {
            let dx = sx * period;
            if dx == 0 && dy == 0 {
                continue;
            }
            if let Some(sc) = score_shift(dx, dy)
                && sc < best_score
            {
                best_score = sc;
                best_shift = (dx, dy);
            }
        }
    }
    best_shift
}

#[inline(always)]
const fn xtrans_phase_to_ch(phase: usize) -> u8 {
    match phase {
        0 => 0,
        3 => 2,
        _ => 1,
    }
}

fn score_shift_q(
    gm: &MergeGeom,
    rf: &PreparedFrame<'_>,
    alt: &PreparedFrame<'_>,
    t_hi: f64,
    qshift: (i32, i32),
) -> Option<f64> {
    let step_x = (gm.w / ALIGN_TARGET_GRID as usize).max(1);
    let step_y = (gm.h / ALIGN_TARGET_GRID as usize).max(1);
    let inv_ref_clip = 1.0 / rf.clip_level;
    let mut sum_q = 0u64;
    let mut cnt = 0u32;
    let mut y = 0usize;
    while y < gm.h {
        let r_row = y * gm.w;
        let mut x = 0usize;
        while x < gm.w {
            let phase = gm.phase_at(x, y);
            let rs = rf.read_at(r_row + x, phase);
            if rs.valid && rs.y_norm < t_hi {
                let als = alt.read_shifted_q(gm, (x, y), phase, qshift);
                if als.valid && als.y_norm < t_hi {
                    let d = ((als.e_scene - rs.e_scene) * inv_ref_clip)
                        .abs()
                        .min(ALIGN_L1_CAP);
                    sum_q += (d * ALIGN_SCORE_SCALE + 0.5).floor() as u64;
                    cnt += 1;
                }
            }
            x += step_x;
        }
        y += step_y;
    }
    (cnt >= MIN_ALIGN_PAIRS).then(|| (sum_q as f64) / (f64::from(cnt) * ALIGN_SCORE_SCALE))
}

fn estimate_global_shift_subpixel(
    gm: &MergeGeom,
    rf: &PreparedFrame<'_>,
    alt: &PreparedFrame<'_>,
    t_hi: f64,
    max_shift: u32,
) -> (i32, i32) {
    if max_shift == 0 || gm.w <= 2 || gm.h <= 2 {
        return (0, 0);
    }
    let (cdx, cdy) = estimate_global_shift(gm, rf, alt, t_hi, max_shift);
    let mut best_q = (cdx * 4, cdy * 4);
    let mut best_score = score_shift_q(gm, rf, alt, t_hi, best_q).unwrap_or(f64::INFINITY);
    let limit_q = (max_shift as i32) * 4;
    let stages: &[(i32, i32)] = if gm.pattern == CfaPattern::XTrans6x6 {
        &[(8, 2), (4, 1), (2, 1), (1, 1)]
    } else {
        &[(4, 1), (2, 1), (1, 1)]
    };
    for &(step_q, rad) in stages {
        let (cx, cy) = best_q;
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
                if let Some(sc) = score_shift_q(gm, rf, alt, t_hi, (qx, qy))
                    && sc + SUBPIXEL_IMPROVE_EPS < best_score
                {
                    best_score = sc;
                    best_q = (qx, qy);
                }
            }
        }
    }
    best_q
}

fn compute_block_score(
    gm: &MergeGeom,
    mp: &MergeParams,
    rf: &PreparedFrame<'_>,
    alt: &PreparedFrame<'_>,
    bx: usize,
    by: usize,
) -> [f32; 2] {
    let x0 = bx * mp.bs;
    let y0 = by * mp.bs;
    let x1 = (x0 + mp.bs).min(gm.w);
    let y1 = (y0 + mp.bs).min(gm.h);
    let inv_alt_clip = 1.0 / alt.clip_level;
    let mut z_sum = 0.0f64;
    let mut cnt = 0u32;
    for y in y0..y1 {
        let row = y * gm.w;
        for x in x0..x1 {
            let phase = gm.phase_at(x, y);
            let rs = rf.read_at(row + x, phase);
            if !rs.valid || rs.y_norm >= mp.t_hi {
                continue;
            }
            let als = alt.read_shifted(gm, x, y, phase);
            if !als.valid || als.y_norm >= mp.t_hi {
                continue;
            }
            let vr = rf.scene_var(rs.y_norm, mp.read_var, mp.shot_k);
            let y_exp = rs.e_scene * alt.gain * inv_alt_clip;
            let va = alt.scene_var(y_exp, mp.read_var, mp.shot_k);
            let rel = 0.002 * rs.e_scene;
            let sigma = (vr + va + rel * rel).sqrt().max(1.0e-12);
            z_sum += (als.e_scene - rs.e_scene).abs() / sigma;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return [1.0, 1.0];
    }
    let z_mean = z_sum / f64::from(cnt);
    let r_blk = (1.0 - smoothstep_f64(mp.blk_e0, mp.blk_e1, z_mean)) as f32;
    // Require at least 4 mutually-unclipped pixels before letting a block score
    // suppress clipped-highlight recovery, so fully-blown highlights still recover.
    let r_hl = if cnt >= 4 { r_blk } else { 1.0 };
    [r_blk, r_hl]
}

fn fill_block_row(
    gm: &MergeGeom,
    mp: &MergeParams,
    frames: &[PreparedFrame<'_>],
    ref_idx: usize,
    by: usize,
    bw: usize,
    dst: &mut [[f32; 2]],
) {
    let rf = &frames[ref_idx];
    let mut alt_slot = 0usize;
    for (fi, alt) in frames.iter().enumerate() {
        if fi == ref_idx {
            continue;
        }
        let base = alt_slot * bw;
        for bx in 0..bw {
            dst[base + bx] = compute_block_score(gm, mp, rf, alt, bx, by);
        }
        alt_slot += 1;
    }
}

#[inline(always)]
fn sample_block_bilinear(
    row0: &[[f32; 2]],
    row1: &[[f32; 2]],
    bx0: usize,
    bx1: usize,
    tx: f64,
    ty: f64,
) -> (f64, f64) {
    let p00 = row0[bx0];
    let p10 = row0[bx1];
    let p01 = row1[bx0];
    let p11 = row1[bx1];
    let t0 = f64::from(p00[0]) + (f64::from(p10[0]) - f64::from(p00[0])) * tx;
    let b0 = f64::from(p01[0]) + (f64::from(p11[0]) - f64::from(p01[0])) * tx;
    let t1 = f64::from(p00[1]) + (f64::from(p10[1]) - f64::from(p00[1])) * tx;
    let b1 = f64::from(p01[1]) + (f64::from(p11[1]) - f64::from(p01[1])) * tx;
    (t0 + (b0 - t0) * ty, t1 + (b1 - t1) * ty)
}

fn merge_prepared(
    gm: MergeGeom,
    caps: DecodeCapabilities,
    mut frames: Vec<PreparedFrame<'_>>,
    ref_ev: f32,
    opts: &BurstMergeOptions,
    budget: &ResourceBudget,
) -> ImgResult<BurstMergeOutput> {
    let n = frames.len();
    let ref_idx = opts.reference_index;
    let px =
        gm.w.checked_mul(gm.h)
            .ok_or_else(|| ImgError::overflow("burst_pixels", None, None))?;
    let out_bytes = (px as u64)
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("burst_out_bytes", Some(px as u64), Some(4)))?;
    let mp = MergeParams::from_options(opts);
    let use_blocks = n > 1 && mp.ghost > 0.0 && mp.bs >= 2;
    let bw = if use_blocks { gm.w.div_ceil(mp.bs) } else { 0 };
    let bh = if use_blocks { gm.h.div_ceil(mp.bs) } else { 0 };
    let n_alt = n - 1;
    let row_elems = if use_blocks {
        bw.checked_mul(n_alt)
            .ok_or_else(|| ImgError::overflow("burst_blk_row", None, None))?
    } else {
        0
    };
    let blk_bytes = (row_elems as u64)
        .checked_mul(2 * 8)
        .ok_or_else(|| ImgError::overflow("burst_blk_bytes", None, None))?;
    let meta_bytes =
        (n as u64).saturating_mul((core::mem::size_of::<PreparedFrame<'_>>() + 16) as u64);
    let total_live = out_bytes
        .checked_add(blk_bytes)
        .and_then(|b| b.checked_add(meta_bytes))
        .ok_or_else(|| ImgError::overflow("burst_live_bytes", None, None))?;
    budget.check_alloc_bytes(total_live)?;

    let mut shifts = try_alloc_vec_filled(n, (0i32, 0i32), budget)?;
    let mut shifts_f32 = try_alloc_vec_filled(n, (0.0f32, 0.0f32), budget)?;
    if n > 1 && opts.max_align_shift > 0 {
        let rf = frames[ref_idx];
        let period_q = if gm.pattern == CfaPattern::XTrans6x6 {
            24
        } else {
            8
        };
        for (fi, alt) in frames.iter_mut().enumerate() {
            if fi == ref_idx {
                continue;
            }
            if opts.subpixel_align {
                let (qx, qy) =
                    estimate_global_shift_subpixel(&gm, &rf, alt, mp.t_hi, opts.max_align_shift);
                let fx = (qx as f32) * 0.25;
                let fy = (qy as f32) * 0.25;
                let exact_phase = qx.rem_euclid(period_q) == 0 && qy.rem_euclid(period_q) == 0;
                alt.qx = qx;
                alt.qy = qy;
                alt.dx = if exact_phase {
                    qx / 4
                } else {
                    fx.round() as i32
                };
                alt.dy = if exact_phase {
                    qy / 4
                } else {
                    fy.round() as i32
                };
                alt.use_subpixel = !exact_phase;
                shifts[fi] = (alt.dx, alt.dy);
                shifts_f32[fi] = (fx, fy);
            } else {
                let (dx, dy) = estimate_global_shift(&gm, &rf, alt, mp.t_hi, opts.max_align_shift);
                alt.dx = dx;
                alt.dy = dy;
                alt.qx = dx * 4;
                alt.qy = dy * 4;
                alt.use_subpixel = false;
                shifts[fi] = (dx, dy);
                shifts_f32[fi] = (dx as f32, dy as f32);
            }
        }
    }

    let mut out = try_alloc_vec_cap::<f32>(px, budget)?;
    let mut max_scene = 0.0f32;
    let mut clipped_ref_pixels = 0u64;
    let mut recovered_highlight_pixels = 0u64;
    let mut ghost_rejected_samples = 0u64;

    // Exact single-frame identity (matches `normalize_mosaic_f32` bit-for-bit for U16).
    if n == 1 {
        let rf = &frames[0];
        for y in 0..gm.h {
            let row = y * gm.w;
            for x in 0..gm.w {
                let idx = row + x;
                let phase = gm.phase_at(x, y);
                let (v, is_clip) = match rf.data {
                    FrameData::U16 {
                        samples,
                        black,
                        inv_span,
                    } => {
                        let lin =
                            ((f32::from(samples[idx]) - black[phase]) * inv_span[phase]).max(0.0);
                        let vf = if lin.is_finite() { lin } else { f32::MAX };
                        (vf, f64::from(vf) >= mp.t_hi)
                    }
                    FrameData::F32 { .. } => {
                        let rs = rf.read_at(idx, phase);
                        if rs.valid {
                            (rs.e_scene as f32, rs.y_norm >= mp.t_hi)
                        } else {
                            (0.0, false)
                        }
                    }
                };
                if is_clip {
                    clipped_ref_pixels += 1;
                }
                if v > max_scene {
                    max_scene = v;
                }
                out.push(v);
            }
        }
        return Ok(BurstMergeOutput {
            width: gm.w as u32,
            height: gm.h as u32,
            pattern: gm.pattern,
            xtrans_pattern: gm.xtrans,
            capabilities: caps,
            samples: out,
            stats: BurstMergeStats {
                frame_count: 1,
                reference_index: 0,
                reference_ev: ref_ev,
                max_scene_value: max_scene,
                clipped_ref_pixels,
                recovered_highlight_pixels: 0,
                ghost_rejected_samples: 0,
                frame_shifts: shifts,
                frame_shifts_f32: shifts_f32,
            },
        });
    }

    // Two-row sliding cache of `[r_blk, r_blk_hl]` scores for bilinear smoothing.
    let mut blk_row0 = try_alloc_vec_filled(row_elems, [1.0f32, 1.0f32], budget)?;
    let mut blk_row1 = try_alloc_vec_filled(row_elems, [1.0f32, 1.0f32], budget)?;
    let mut cached_by0 = usize::MAX;
    let mut cached_by1 = usize::MAX;
    let inv_bs = 1.0 / (mp.bs as f64);
    let rf = frames[ref_idx];
    let e_clip_ref = mp.t_hi * rf.clip_level;

    for y in 0..gm.h {
        let (by0, by1, ty) = if use_blocks {
            let fy = ((y as f64 + 0.5) * inv_bs - 0.5).clamp(0.0, (bh - 1) as f64);
            let b0 = fy.floor() as usize;
            let b1 = (b0 + 1).min(bh - 1);
            (b0, b1, fy - b0 as f64)
        } else {
            (0, 0, 0.0)
        };
        if use_blocks {
            if by0 != cached_by0 {
                if by0 == cached_by1 {
                    core::mem::swap(&mut blk_row0, &mut blk_row1);
                    cached_by0 = cached_by1;
                    cached_by1 = usize::MAX;
                } else {
                    fill_block_row(&gm, &mp, &frames, ref_idx, by0, bw, &mut blk_row0);
                    cached_by0 = by0;
                }
            }
            if by1 != by0 && by1 != cached_by1 {
                fill_block_row(&gm, &mp, &frames, ref_idx, by1, bw, &mut blk_row1);
                cached_by1 = by1;
            }
        }
        let r0_slice = &blk_row0[..];
        let r1_slice = if by1 == by0 {
            &blk_row0[..]
        } else {
            &blk_row1[..]
        };

        let row = y * gm.w;
        for x in 0..gm.w {
            let phase = gm.phase_at(x, y);
            let rs = rf.read_at(row + x, phase);
            let (bx0, bx1, tx) = if use_blocks {
                let fx = ((x as f64 + 0.5) * inv_bs - 0.5).clamp(0.0, (bw - 1) as f64);
                let b0 = fx.floor() as usize;
                let b1 = (b0 + 1).min(bw - 1);
                (b0, b1, fx - b0 as f64)
            } else {
                (0, 0, 0.0)
            };

            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            let mut hl_conf = 0.0f64;
            let ref_clipped = rs.valid && rs.y_norm >= mp.t_hi;
            let mut max_clip_e = if rs.valid { rs.e_scene } else { 0.0 };
            let vr = if rs.valid && !ref_clipped {
                let v = rf.scene_var(rs.y_norm, mp.read_var, mp.shot_k);
                let sw = mp.sat_weight(rs.y_norm);
                let w = sw / v;
                acc += w * rs.e_scene;
                wsum += w;
                v
            } else {
                0.0
            };
            if ref_clipped {
                clipped_ref_pixels += 1;
            }

            let mut alt_slot = 0usize;
            for (fi, alt) in frames.iter().enumerate() {
                if fi == ref_idx {
                    continue;
                }
                let slot = alt_slot;
                alt_slot += 1;
                let als = alt.read_shifted(&gm, x, y, phase);
                if !als.valid {
                    continue;
                }
                let (r_blk, r_blk_hl) = if use_blocks {
                    let base = slot * bw;
                    sample_block_bilinear(
                        &r0_slice[base..base + bw],
                        &r1_slice[base..base + bw],
                        bx0,
                        bx1,
                        tx,
                        ty,
                    )
                } else {
                    (1.0, 1.0)
                };

                let sw = mp.sat_weight(als.y_norm);
                if sw <= 0.0 {
                    // Track highest lower-bound radiance when every frame is clipped.
                    let raise_clip = !rs.valid || (ref_clipped && alt.gain < 1.0 && r_blk_hl > 0.5);
                    if raise_clip && als.e_scene > max_clip_e {
                        max_clip_e = als.e_scene;
                    }
                    continue;
                }

                if !rs.valid {
                    let va = alt.scene_var(als.y_norm, mp.read_var, mp.shot_k);
                    let w = sw / va;
                    acc += w * als.e_scene;
                    wsum += w;
                } else if ref_clipped {
                    let va = alt.scene_var(als.y_norm, mp.read_var, mp.shot_k);
                    let robust = if mp.ghost > 0.0 {
                        let rel = 0.002 * e_clip_ref;
                        let sigma = (va + rel * rel).sqrt().max(1.0e-12);
                        let z_under = (e_clip_ref - als.e_scene).max(0.0) / sigma;
                        let r_under = 1.0 - smoothstep_f64(mp.hl_e0, mp.hl_e1, z_under);
                        r_under * r_blk_hl
                    } else {
                        1.0
                    };
                    if mp.ghost > 0.0 && robust < GHOST_REJECT_REPORT_THRESH {
                        ghost_rejected_samples += 1;
                    }
                    let w = (sw * robust) / va;
                    if w > 0.0 {
                        acc += w * als.e_scene;
                        wsum += w;
                        hl_conf = hl_conf.max(robust);
                    }
                } else {
                    let y_exp = (rs.e_scene * alt.gain) / alt.clip_level;
                    let va = alt.scene_var(y_exp, mp.read_var, mp.shot_k);
                    let robust = if mp.ghost > 0.0 {
                        let rel = 0.002 * rs.e_scene;
                        let sigma = (vr + va + rel * rel).sqrt().max(1.0e-12);
                        let z_px = (als.e_scene - rs.e_scene).abs() / sigma;
                        let r_px = 1.0 - smoothstep_f64(mp.px_e0, mp.px_e1, z_px);
                        r_px * r_blk
                    } else {
                        1.0
                    };
                    if mp.ghost > 0.0 && robust < GHOST_REJECT_REPORT_THRESH {
                        ghost_rejected_samples += 1;
                    }
                    let w = (sw * robust) / va;
                    if w > 0.0 {
                        acc += w * als.e_scene;
                        wsum += w;
                    }
                }
            }

            let merged = if wsum > 0.0 && acc.is_finite() && wsum.is_finite() {
                let est = (acc / wsum).clamp(0.0, MAX_BURST_SAMPLE);
                if ref_clipped {
                    let c = hl_conf.clamp(0.0, 1.0);
                    if c >= GHOST_REJECT_REPORT_THRESH {
                        recovered_highlight_pixels += 1;
                    }
                    let fb = max_clip_e.clamp(0.0, MAX_BURST_SAMPLE);
                    (fb + (est - fb) * c).clamp(0.0, MAX_BURST_SAMPLE)
                } else {
                    est
                }
            } else {
                max_clip_e.clamp(0.0, MAX_BURST_SAMPLE)
            };
            let vf = if merged.is_finite() {
                merged as f32
            } else {
                0.0
            };
            if vf > max_scene {
                max_scene = vf;
            }
            out.push(vf);
        }
    }

    Ok(BurstMergeOutput {
        width: gm.w as u32,
        height: gm.h as u32,
        pattern: gm.pattern,
        xtrans_pattern: gm.xtrans,
        capabilities: caps,
        samples: out,
        stats: BurstMergeStats {
            frame_count: n,
            reference_index: ref_idx,
            reference_ev: ref_ev,
            max_scene_value: max_scene,
            clipped_ref_pixels,
            recovered_highlight_pixels,
            ghost_rejected_samples,
            frame_shifts: shifts,
            frame_shifts_f32: shifts_f32,
        },
    })
}

/// Merge a burst of integer Bayer or 6×6 X-Trans [`RawMosaicBuffer`] frames into
/// a single scene-referred linear `f32` CFA mosaic under `budget`.
///
/// All frames must share identical dimensions, [`CfaPattern`], and (for
/// X-Trans) exact 6×6 [`XTransPattern`] phase. A single-frame burst returns the
/// exact linearized reference mosaic (bit-exact with
/// [`crate::normalize_mosaic_f32`]).
pub fn merge_raw_burst(
    frames: &[BurstFrame<'_>],
    options: &BurstMergeOptions,
    budget: &ResourceBudget,
) -> ImgResult<BurstMergeOutput> {
    budget.validate()?;
    options.validate()?;
    validate_frame_count(frames.len(), options.reference_index, budget)?;

    let ref_frame = &frames[options.reference_index];
    validate_ev(options.reference_index, ref_frame.exposure_ev)?;
    let w = ref_frame.mosaic.width();
    let h = ref_frame.mosaic.height();
    let pattern = ref_frame.mosaic.pattern()?;
    validate_cfa_pattern(pattern)?;
    let xtrans = ref_frame.mosaic.xtrans_pattern();
    let px_u64 = budget.check_dimensions(w, h)?;
    let ref_ev = ref_frame.exposure_ev;

    let mut prepared = try_alloc_vec_cap::<PreparedFrame<'_>>(frames.len(), budget)?;
    for (idx, f) in frames.iter().enumerate() {
        validate_ev(idx, f.exposure_ev)?;
        if f.mosaic.width() != w || f.mosaic.height() != h {
            return Err(ImgError::malformed(
                format!(
                    "burst frame {idx} dimensions {}x{} mismatch reference {w}x{h}",
                    f.mosaic.width(),
                    f.mosaic.height()
                ),
                None,
            ));
        }
        let fp = f.mosaic.pattern()?;
        if fp != pattern {
            return Err(ImgError::malformed(
                format!("burst frame {idx} CFA pattern {fp:?} mismatch reference {pattern:?}"),
                None,
            ));
        }
        if f.mosaic.xtrans_pattern() != xtrans {
            return Err(ImgError::malformed(
                format!("burst frame {idx} X-Trans 6x6 phase mismatch reference"),
                None,
            ));
        }
        if f.mosaic.samples.len() as u64 != px_u64 {
            return Err(ImgError::malformed_bounds(
                format!("burst frame {idx} mosaic sample length mismatch"),
                None,
                px_u64,
                f.mosaic.samples.len() as u64,
            ));
        }
        let (inv_span, quant_var) = validate_levels(idx, f.black_level, f.white_level)?;
        let gain = 2.0f64.powf(f64::from(f.exposure_ev) - f64::from(ref_ev));
        let inv_gain = 1.0 / gain;
        prepared.push(PreparedFrame {
            data: FrameData::U16 {
                samples: &f.mosaic.samples,
                black: f.black_level,
                inv_span,
            },
            gain,
            inv_gain,
            inv_gain_sq: inv_gain * inv_gain,
            clip_level: 1.0,
            quant_var,
            dx: 0,
            dy: 0,
            qx: 0,
            qy: 0,
            use_subpixel: false,
        });
    }

    let gm = MergeGeom::new(w as usize, h as usize, pattern, xtrans);
    merge_prepared(
        gm,
        ref_frame.mosaic.capabilities,
        prepared,
        ref_ev,
        options,
        budget,
    )
}

/// Merge a burst of pre-linearized, pre-white-balance `f32` Bayer or 6×6
/// X-Trans CFA frames into a single scene-referred linear `f32` CFA mosaic
/// under `budget`.
///
/// `NaN` samples are skipped as invalid (falling back to `0.0` if no frame is
/// valid), negative/`-Inf` samples clamp to `0.0`, and `+Inf` samples are
/// treated as clipped at each frame's `clip_level`.
pub fn merge_raw_burst_f32(
    dims: (u32, u32),
    pattern: CfaPattern,
    xtrans: Option<&XTransPattern>,
    frames: &[BurstFrameF32<'_>],
    options: &BurstMergeOptions,
    budget: &ResourceBudget,
) -> ImgResult<BurstMergeOutput> {
    budget.validate()?;
    options.validate()?;
    validate_cfa_pattern(pattern)?;
    let resolved_xtrans = if pattern == CfaPattern::XTrans6x6 {
        let xp = xtrans.copied().unwrap_or(XTransPattern::STANDARD);
        xp.validate()?;
        Some(xp)
    } else {
        if xtrans.is_some() {
            return Err(ImgError::malformed(
                "xtrans pattern must be None for non-X-Trans CFA burst",
                None,
            ));
        }
        None
    };
    validate_frame_count(frames.len(), options.reference_index, budget)?;
    let (w, h) = dims;
    let px_u64 = budget.check_dimensions(w, h)?;
    let ref_ev = frames[options.reference_index].exposure_ev;
    validate_ev(options.reference_index, ref_ev)?;

    let mut prepared = try_alloc_vec_cap::<PreparedFrame<'_>>(frames.len(), budget)?;
    for (idx, f) in frames.iter().enumerate() {
        validate_ev(idx, f.exposure_ev)?;
        if !f.clip_level.is_finite()
            || f.clip_level <= 0.0
            || f64::from(f.clip_level) > MAX_BURST_SAMPLE
        {
            return Err(ImgError::malformed(
                format!("burst frame {idx} clip_level must be finite and in (0.0, 1.0e12]"),
                None,
            ));
        }
        if f.samples.len() as u64 != px_u64 {
            return Err(ImgError::malformed_bounds(
                format!("burst frame {idx} sample length mismatch"),
                None,
                px_u64,
                f.samples.len() as u64,
            ));
        }
        let clip_level = f64::from(f.clip_level);
        let gain = 2.0f64.powf(f64::from(f.exposure_ev) - f64::from(ref_ev));
        let inv_gain = 1.0 / gain;
        prepared.push(PreparedFrame {
            data: FrameData::F32 {
                samples: f.samples,
                clip_level,
                inv_clip: 1.0 / clip_level,
            },
            gain,
            inv_gain,
            inv_gain_sq: inv_gain * inv_gain,
            clip_level,
            quant_var: 1.0e-12,
            dx: 0,
            dy: 0,
            qx: 0,
            qy: 0,
            use_subpixel: false,
        });
    }

    let caps = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        supports_roi: true,
        supports_streaming: true,
        max_bit_depth: 32,
        min_working_set_bytes: u64::from(w).saturating_mul(4),
        ..DecodeCapabilities::default()
    };
    let gm = MergeGeom::new(w as usize, h as usize, pattern, resolved_xtrans);
    merge_prepared(gm, caps, prepared, ref_ev, options, budget)
}
