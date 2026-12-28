use libimg_core::{
    AlphaMode, CfaPattern, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    PixelFormat, Primaries, ResourceBudget, TransferFn,
};
use libimg_ops::point::{
    eval_color_matrix_3x3, eval_white_balance, validate_color_matrix_3x3, validate_white_balance,
};
use serde::{Deserialize, Serialize};

use crate::camera::{CameraProfile, det_3x3};
use crate::dcp::{DngCameraProfile, ProfileToneCurve, xy_to_camera_neutral};
use crate::dng::{DngFloatMosaic, DngLinearBuffer, DngLinearSamples, DngMetadata, DngSampleFormat};
use crate::dng_opcodes::{
    DngOpcodeLists, MAX_OPCODE_SAMPLE, OpcodeImage, apply_opcode_list_rgba_f32_with_simd,
    apply_opcode_list_with_simd,
};
use crate::formats::{CameraRawMetadata, RawF32BandExecutor};
use crate::smartraw::{
    SmartRawOptions, SmartRawPreset, defringe_rgba_f32, denoise_cfa_plane, denoise_rgba_f32,
    recover_highlights_rgba_f32_with_budget, suppress_hot_pixels_cfa,
};
use crate::unpack::{
    CfaChannel, RawMosaicBuffer, XTransPattern, bayer_channel_at, bayer_phase_index,
    shift_bayer_pattern, try_alloc_vec_cap, try_alloc_vec_filled, validate_bayer_pattern,
    validate_cfa_pattern,
};

/// CFA demosaicing algorithm selection (2×2 Bayer and 6×6 X-Trans).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DemosaicAlgorithm {
    /// Bilinear 2x2 Bayer neighborhood interpolation.
    Bilinear,
    /// Malvar-He-Cutler (2004) 5x5 gradient-corrected linear Bayer interpolation.
    #[default]
    MalvarHeCutler,
    /// Clean-room Ratio Corrected Demosaicing (RCD) for 2x2 Bayer mosaics:
    /// directional V/H and diagonal P/Q discrimination with bounded color-ratio correction.
    Rcd,
    /// Clean-room Aliasing-Minimization and Zipper-Elimination (AMaZE) for 2x2 Bayer mosaics:
    /// tiled gradient-weighted Hamilton-Adams directional color differences, Zhang-Wu LMMSE
    /// shrinkage, Nyquist-aware green refinement, and edge-directed chroma interpolation.
    Amaze,
    /// Clean-room gradient/texture-adaptive dual Bayer demosaicing blending [`Self::Rcd`]
    /// on crisp isolated high-contrast edges with [`Self::Amaze`] on smooth and fine-detail
    /// / high-frequency regions.
    DualRcdAmaze,
    /// Clean-room inverse-distance-weighted neighborhood interpolation for 6x6 X-Trans mosaics.
    XTransBilinear,
    /// Clean-room two-pass directional green + edge-aware ratio-corrected chroma interpolation
    /// for 6x6 X-Trans mosaics.
    XTransDirectional,
    /// Clean-room three-pass Markesteijn-style (AHD) demosaicing for 6x6 X-Trans mosaics:
    /// 4-direction candidate green + initial chroma, chroma-guided perceptual homogeneity
    /// green refinement, and iterative color-difference + 3x3 median false-color suppression.
    XTransMarkesteijn,
}

impl DemosaicAlgorithm {
    /// Default demosaicing algorithm for `pattern`.
    #[inline]
    pub const fn default_for_pattern(pattern: CfaPattern) -> Self {
        match pattern {
            CfaPattern::XTrans6x6 => Self::XTransDirectional,
            _ => Self::MalvarHeCutler,
        }
    }

    /// Extra scratch bytes per pixel beyond the 4 B/px normalized plane and 16 B/px RGBA output.
    #[inline]
    const fn extra_scratch_bytes_per_pixel(self) -> u64 {
        match self {
            Self::Rcd | Self::DualRcdAmaze => 4, // `vh_dir` f32 plane
            Self::Bilinear
            | Self::MalvarHeCutler
            | Self::Amaze
            | Self::XTransBilinear
            | Self::XTransDirectional
            | Self::XTransMarkesteijn => 0,
        }
    }

    /// Bounded extra scratch bytes beyond the 4 B/px normalized plane and 16 B/px RGBA output
    /// for a `w × h` image (accounting for fixed-cap L2 tile buffers on tiled algorithms).
    #[inline]
    fn extra_scratch_bytes(self, w: u32, h: u32, px_u64: u64) -> ImgResult<u64> {
        let bpp = self.extra_scratch_bytes_per_pixel();
        let per_px = px_u64.checked_mul(bpp).ok_or_else(|| {
            ImgError::overflow("demosaic_extra_scratch_bytes", Some(px_u64), Some(bpp))
        })?;
        let tile = match self {
            Self::Amaze | Self::DualRcdAmaze if w >= 2 && h >= 2 => {
                amaze_tile_scratch_bytes(w as usize, h as usize)
            }
            Self::XTransMarkesteijn => markesteijn_tile_scratch_bytes(w as usize, h as usize),
            _ => 0,
        };
        // `DualRcdAmaze` frees RCD's `vh_dir` before allocating the AMaZE tile.
        Ok(per_px.max(tile))
    }

    /// Validate that this algorithm is compatible with `pattern`.
    pub fn validate_for_pattern(self, pattern: CfaPattern) -> ImgResult<()> {
        validate_cfa_pattern(pattern)?;
        match (pattern, self) {
            (
                CfaPattern::Rggb | CfaPattern::Bggr | CfaPattern::Grbg | CfaPattern::Gbrg,
                Self::Bilinear
                | Self::MalvarHeCutler
                | Self::Rcd
                | Self::Amaze
                | Self::DualRcdAmaze,
            )
            | (
                CfaPattern::XTrans6x6,
                Self::XTransBilinear | Self::XTransDirectional | Self::XTransMarkesteijn,
            ) => Ok(()),
            _ => Err(ImgError::unsupported(
                format!("demosaic algorithm {self:?} is incompatible with CFA pattern {pattern:?}"),
                None,
            )),
        }
    }
}

/// Parameters controlling sensor linearization, white balance, demosaicing, color transform,
/// and opt-in SmartRAW ISP stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevelopParams {
    pub algorithm: DemosaicAlgorithm,
    pub black_level: [f32; 4],
    pub white_level: [f32; 4],
    pub as_shot_neutral: [f32; 3],
    pub color_matrix_1: [[f32; 3]; 3],
    pub clamp_output: bool,
    /// Opt-in SmartRAW ISP, DNG opcode, dual-illuminant DCP, LCP, and tone-mapping options.
    #[serde(default, skip_serializing_if = "SmartRawOptions::is_default")]
    pub smart_raw: SmartRawOptions,
}

impl Default for DevelopParams {
    fn default() -> Self {
        Self {
            algorithm: DemosaicAlgorithm::MalvarHeCutler,
            black_level: [0.0; 4],
            white_level: [65535.0; 4],
            as_shot_neutral: [1.0, 1.0, 1.0],
            color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            clamp_output: true,
            smart_raw: SmartRawOptions::default(),
        }
    }
}

impl DevelopParams {
    /// Build neutral linear develop parameters sized to `mosaic.bit_depth()`.
    pub fn from_mosaic(mosaic: &RawMosaicBuffer) -> Self {
        let max_val = ((1u32 << mosaic.bit_depth().bits().min(16)) - 1) as f32;
        let algorithm = mosaic
            .pattern()
            .map(DemosaicAlgorithm::default_for_pattern)
            .unwrap_or(DemosaicAlgorithm::MalvarHeCutler);
        Self {
            algorithm,
            black_level: [0.0; 4],
            white_level: [max_val; 4],
            as_shot_neutral: [1.0, 1.0, 1.0],
            color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            clamp_output: true,
            smart_raw: SmartRawOptions::default(),
        }
    }

    /// Build develop parameters from a validated [`CameraProfile`].
    pub fn from_camera_profile(profile: &CameraProfile) -> ImgResult<Self> {
        profile.validate()?;
        Ok(Self {
            algorithm: DemosaicAlgorithm::default_for_pattern(profile.cfa_pattern),
            black_level: profile.black_level,
            white_level: profile.white_level,
            as_shot_neutral: profile.as_shot_neutral,
            color_matrix_1: profile.color_matrix_1,
            clamp_output: true,
            smart_raw: SmartRawOptions::default(),
        })
    }

    /// Build develop parameters from decoded [`DngMetadata`], filling missing tags from `fallback` or bit-depth defaults.
    pub fn from_dng_metadata(
        meta: &DngMetadata,
        fallback: Option<&CameraProfile>,
    ) -> ImgResult<Self> {
        let default_white = if meta.sample_format == DngSampleFormat::IeeeFloat {
            1.0
        } else {
            ((1u32 << meta.bit_depth.bits().min(16)) - 1) as f32
        };
        let level_fallback = fallback.filter(|_| meta.sample_format == DngSampleFormat::Uint);
        let black_level = meta
            .black_level
            .or_else(|| level_fallback.map(|p| p.black_level))
            .unwrap_or([0.0; 4]);
        let white_level = meta
            .white_level
            .or_else(|| level_fallback.map(|p| p.white_level))
            .unwrap_or([default_white; 4]);
        let color_matrix_1 = meta
            .color_matrix_1
            .or_else(|| fallback.map(|p| p.color_matrix_1))
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let as_shot_neutral = meta
            .as_shot_neutral
            .or_else(|| {
                meta.as_shot_white_xy
                    .and_then(|xy| xy_to_camera_neutral(xy, &color_matrix_1))
            })
            .or_else(|| fallback.map(|p| p.as_shot_neutral))
            .unwrap_or([1.0, 1.0, 1.0]);
        let params = Self {
            algorithm: DemosaicAlgorithm::default_for_pattern(meta.cfa_pattern),
            black_level,
            white_level,
            as_shot_neutral,
            color_matrix_1,
            clamp_output: true,
            smart_raw: SmartRawOptions::default(),
        };
        params.validate()?;
        Ok(params)
    }

    /// Same as [`Self::from_dng_metadata`], additionally enabling any embedded
    /// dual-illuminant [`DngCameraProfile`] carried on `meta`.
    pub fn from_dng_metadata_with_dcp(
        meta: &DngMetadata,
        fallback: Option<&CameraProfile>,
    ) -> ImgResult<Self> {
        let mut params = Self::from_dng_metadata(meta, fallback)?;
        params.smart_raw.use_embedded_dcp = true;
        params.smart_raw.dcp_profile = meta.camera_profile.clone();
        params.validate()?;
        Ok(params)
    }

    /// Replace the [`SmartRawOptions`] on this parameter set.
    #[must_use]
    pub fn with_smart_raw(mut self, smart_raw: SmartRawOptions) -> Self {
        self.smart_raw = smart_raw;
        self
    }

    /// Replace the [`SmartRawOptions`] on this parameter set using a [`SmartRawPreset`].
    #[must_use]
    pub fn with_smart_raw_preset(mut self, preset: SmartRawPreset) -> Self {
        self.smart_raw = preset.options();
        self
    }

    /// Build develop parameters from decoded [`CameraRawMetadata`], filling missing tags from
    /// `fallback` (applying profile black/white levels when `fallback.bit_depth` matches
    /// `meta.bit_depth`) or bit-depth defaults.
    pub fn from_camera_raw_metadata(
        meta: &CameraRawMetadata,
        fallback: Option<&CameraProfile>,
    ) -> ImgResult<Self> {
        let bits = meta.bit_depth.bits().min(16);
        let default_white = ((1u32 << bits) - 1) as f32;
        let same_depth_fallback = fallback.filter(|p| p.bit_depth == bits);
        let black_level = meta
            .black_level
            .or_else(|| same_depth_fallback.map(|p| p.black_level))
            .unwrap_or([0.0; 4]);
        let white_level = meta
            .white_level
            .or_else(|| same_depth_fallback.map(|p| p.white_level))
            .unwrap_or([default_white; 4]);
        let as_shot_neutral = meta
            .as_shot_neutral
            .or_else(|| fallback.map(|p| p.as_shot_neutral))
            .unwrap_or([1.0, 1.0, 1.0]);
        let color_matrix_1 = meta
            .color_matrix_1
            .or_else(|| fallback.map(|p| p.color_matrix_1))
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let params = Self {
            algorithm: DemosaicAlgorithm::default_for_pattern(meta.cfa_pattern),
            black_level,
            white_level,
            as_shot_neutral,
            color_matrix_1,
            clamp_output: true,
            smart_raw: SmartRawOptions::default(),
        };
        params.validate()?;
        Ok(params)
    }

    /// Validate all numeric invariants (rejecting `white_level <= black_level`, zero/negative WB, or singular matrix).
    pub fn validate(&self) -> ImgResult<()> {
        for i in 0..4 {
            let b = self.black_level[i];
            let w = self.white_level[i];
            if !b.is_finite() || !w.is_finite() {
                return Err(ImgError::malformed(
                    format!("black/white level[{i}] must be finite"),
                    None,
                ));
            }
            if w <= b {
                return Err(ImgError::malformed_bounds(
                    format!(
                        "white_level[{i}] ({w}) must be strictly greater than black_level[{i}] ({b})"
                    ),
                    None,
                    0,
                    0,
                ));
            }
            let span = w - b;
            if !span.is_finite() || !(1.0 / span).is_finite() {
                return Err(ImgError::malformed(
                    format!("white_level[{i}] - black_level[{i}] has invalid reciprocal"),
                    None,
                ));
            }
        }
        validate_white_balance(self.as_shot_neutral)?;
        for (i, &n) in self.as_shot_neutral.iter().enumerate() {
            if n <= 0.0 {
                return Err(ImgError::malformed(
                    format!("as_shot_neutral[{i}] must be strictly positive, got {n}"),
                    None,
                ));
            }
        }
        validate_color_matrix_3x3(&self.color_matrix_1)?;
        let det = det_3x3(&self.color_matrix_1);
        if !det.is_finite() || det.abs() < 1e-9 {
            return Err(ImgError::malformed(
                "color_matrix_1 is singular (determinant near zero)",
                None,
            ));
        }
        self.smart_raw.validate()?;
        Ok(())
    }
}

/// Demosaic a 2×2 Bayer [`RawMosaicBuffer`] directly into linear sensor-space `[R, G, B, 1.0]`
/// `f32` pixels (normalized to `[0.0, 1.0]` against `2^bit_depth - 1`, without white-balance
/// scaling or XYZ/sRGB color matrix conversion). Use [`develop_raw_pixels`] or [`develop_raw`]
/// for full camera-to-sRGB development.
pub fn demosaic_bayer(
    mosaic: &RawMosaicBuffer,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
) -> ImgResult<Vec<[f32; 4]>> {
    demosaic_bayer_with_simd(mosaic, algorithm, budget, false)
}

/// Same as [`demosaic_bayer`], optionally dispatching [`DemosaicAlgorithm::Rcd`],
/// [`DemosaicAlgorithm::Amaze`], and [`DemosaicAlgorithm::DualRcdAmaze`] interior
/// rows to isolated `libimg-simd` kernels when `simd_enabled` is `true` and
/// `libimg-raw` is compiled with `feature = "simd"`. Output is bit-exact with
/// [`demosaic_bayer`].
pub fn demosaic_bayer_with_simd(
    mosaic: &RawMosaicBuffer,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<Vec<[f32; 4]>> {
    validate_bayer_pattern(mosaic.pattern()?)?;
    demosaic_cfa_inner(mosaic, algorithm, budget, simd_enabled, 1, None)
}

/// Demosaic a 6×6 X-Trans [`RawMosaicBuffer`] directly into linear sensor-space `[R, G, B, 1.0]`
/// `f32` pixels (normalized to `[0.0, 1.0]` against `2^bit_depth - 1`).
pub fn demosaic_xtrans(
    mosaic: &RawMosaicBuffer,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
) -> ImgResult<Vec<[f32; 4]>> {
    demosaic_xtrans_with_bands(mosaic, algorithm, budget, false, 1, None)
}

/// Same as [`demosaic_xtrans`], with explicit runtime SIMD opt-in (when `libimg-raw` is compiled
/// with `feature = "simd"`) and optional budget-capped parallel row-band dispatch through
/// `executor`. Output is deterministic and bit-exact with [`demosaic_xtrans`].
pub fn demosaic_xtrans_with_bands(
    mosaic: &RawMosaicBuffer,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
    simd_enabled: bool,
    max_workers: usize,
    executor: Option<&RawF32BandExecutor<'_>>,
) -> ImgResult<Vec<[f32; 4]>> {
    let pattern = mosaic.pattern()?;
    if pattern != CfaPattern::XTrans6x6 {
        return Err(ImgError::unsupported(
            format!("X-Trans 6x6 CFA pattern required, got {pattern:?}"),
            None,
        ));
    }
    demosaic_cfa_inner(
        mosaic,
        algorithm,
        budget,
        simd_enabled,
        max_workers.max(1),
        executor,
    )
}

/// Demosaic a 2×2 Bayer or 6×6 X-Trans [`RawMosaicBuffer`] directly into linear sensor-space
/// `[R, G, B, 1.0]` `f32` pixels (normalized to `[0.0, 1.0]` against `2^bit_depth - 1`).
pub fn demosaic_cfa(
    mosaic: &RawMosaicBuffer,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
) -> ImgResult<Vec<[f32; 4]>> {
    demosaic_cfa_inner(mosaic, algorithm, budget, false, 1, None)
}

fn demosaic_cfa_inner(
    mosaic: &RawMosaicBuffer,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
    simd_enabled: bool,
    max_workers: usize,
    executor: Option<&RawF32BandExecutor<'_>>,
) -> ImgResult<Vec<[f32; 4]>> {
    budget.validate()?;
    let w = mosaic.width();
    let h = mosaic.height();
    let pattern = mosaic.pattern()?;
    algorithm.validate_for_pattern(pattern)?;
    let px_u64 = budget.check_dimensions(w, h)?;
    let base_norm = px_u64
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("demosaic_norm_bytes", Some(px_u64), Some(4)))?;
    let extra = algorithm.extra_scratch_bytes(w, h, px_u64)?;
    let norm_bytes = base_norm
        .checked_add(extra)
        .ok_or_else(|| ImgError::overflow("demosaic_norm_bytes", Some(base_norm), Some(extra)))?;
    let out_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("demosaic_out_bytes", Some(px_u64), Some(16)))?;
    let total_live = norm_bytes.checked_add(out_bytes).ok_or_else(|| {
        ImgError::overflow("demosaic_total_live", Some(norm_bytes), Some(out_bytes))
    })?;
    budget.check_alloc_bytes(total_live)?;

    let expected_px = usize::try_from(px_u64)
        .map_err(|_| ImgError::overflow("demosaic_px_usize", Some(px_u64), None))?;
    if mosaic.samples.len() != expected_px {
        return Err(ImgError::malformed_bounds(
            "mosaic sample length mismatch",
            None,
            expected_px as u64,
            mosaic.samples.len() as u64,
        ));
    }

    let max_val = ((1u32 << mosaic.bit_depth().bits().min(16)) - 1) as f32;
    let inv_scale = 1.0f32 / max_val;
    let mut norm = try_alloc_vec_cap::<f32>(expected_px, budget)?;
    for &s in &mosaic.samples {
        norm.push((f32::from(s) * inv_scale).clamp(0.0, 1.0));
    }

    let mut out = try_alloc_vec_filled(expected_px, [0.0f32, 0.0, 0.0, 1.0], budget)?;
    if pattern == CfaPattern::XTrans6x6 {
        let xp = mosaic.xtrans_pattern().unwrap_or(XTransPattern::STANDARD);
        let avail_scratch = budget
            .max_live_bytes
            .min(budget.max_total_bytes)
            .saturating_sub(base_norm.saturating_add(out_bytes));
        demosaic_xtrans_plane(
            &norm,
            w as usize,
            h as usize,
            &xp,
            algorithm,
            XTransExec {
                simd_enabled,
                max_workers,
                avail_scratch,
                executor,
                budget,
            },
            &mut out,
        )?;
    } else {
        demosaic_normalized_plane(
            &norm,
            (w as usize, h as usize),
            pattern,
            algorithm,
            simd_enabled,
            budget,
            &mut out,
        )?;
    }
    Ok(out)
}

/// Develop a [`RawMosaicBuffer`] through black/white normalization, white balance,
/// Bayer or X-Trans demosaicing, and DNG `ColorMatrix1` + Bradford chromatic adaptation into a
/// linear `RGBA_F32` pixel buffer (`ChannelLayout::Rgba`, `SampleType::F32`).
pub fn develop_raw_pixels(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    budget: &ResourceBudget,
) -> ImgResult<Vec<[f32; 4]>> {
    develop_raw_pixels_with_simd(mosaic, params, budget, false)
}

/// Same as [`develop_raw_pixels`], optionally dispatching Bayer normalization and fused
/// Malvar-He-Cutler + 3×3 color-matrix rows to isolated `libimg-simd` kernels when
/// `simd_enabled` is `true` and `libimg-raw` is compiled with the `simd` feature.
pub fn develop_raw_pixels_with_simd(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<Vec<[f32; 4]>> {
    budget.validate()?;
    params.validate()?;
    let pattern = mosaic.pattern()?;
    params.algorithm.validate_for_pattern(pattern)?;

    let w = mosaic.width();
    let h = mosaic.height();
    let px_u64 = budget.check_dimensions(w, h)?;
    let rgba_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("develop_raw_rgba_bytes", Some(px_u64), Some(16)))?;
    let expected_px = usize::try_from(px_u64)
        .map_err(|_| ImgError::overflow("develop_raw_px_usize", Some(px_u64), None))?;
    let w_usize = w as usize;
    let h_usize = h as usize;

    if !params.smart_raw.is_isp_noop() {
        let extras = DngDevelopExtras {
            simd_enabled,
            ..DngDevelopExtras::default()
        };
        let (_ow, _oh, px) = develop_raw_pixels_extended(mosaic, params, extras, budget)?;
        return Ok(px);
    }

    if can_stream_bayer(w_usize, h_usize, pattern, params.algorithm) {
        let stream_scratch = streaming_bayer_scratch_bytes(w, h, params.algorithm)?;
        let stream_live = rgba_bytes.checked_add(stream_scratch).ok_or_else(|| {
            ImgError::overflow(
                "develop_raw_live_bytes",
                Some(rgba_bytes),
                Some(stream_scratch),
            )
        })?;
        let full_scratch = px_u64.saturating_mul(4);
        if stream_scratch <= full_scratch || budget.check_alloc_bytes(stream_live).is_ok() {
            budget.check_alloc_bytes(stream_live)?;
            if mosaic.samples.len() != expected_px {
                return Err(ImgError::malformed_bounds(
                    "mosaic sample length mismatch",
                    None,
                    expected_px as u64,
                    mosaic.samples.len() as u64,
                ));
            }
            let prep = PreparedBayerDevelop::new(pattern, params, simd_enabled)?;
            let mut ring = StreamingBayerRing::new(w_usize, h_usize, prep, budget)?;
            let mut row_px =
                try_alloc_vec_filled(w_usize.min(STREAM_TILE_PX), [0.0f32; 4], budget)?;
            let mut out = try_alloc_vec_cap::<[f32; 4]>(expected_px, budget)?;
            for y in 0..h_usize {
                let src_row = &mosaic.samples[y * w_usize..(y + 1) * w_usize];
                ring.push_row_pixels(src_row, &mut row_px, &mut out);
            }
            debug_assert_eq!(out.len(), expected_px);
            return Ok(out);
        }
    }

    // Account for normalized scratch plane (4 B/px) + algorithm scratch + output RGBA f32 (16 B/px).
    let base_norm = px_u64
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("develop_raw_scratch_bytes", Some(px_u64), Some(4)))?;
    let extra = params.algorithm.extra_scratch_bytes(w, h, px_u64)?;
    let scratch_bytes = base_norm.checked_add(extra).ok_or_else(|| {
        ImgError::overflow("develop_raw_scratch_bytes", Some(base_norm), Some(extra))
    })?;
    let total_live = rgba_bytes.checked_add(scratch_bytes).ok_or_else(|| {
        ImgError::overflow(
            "develop_raw_live_bytes",
            Some(rgba_bytes),
            Some(scratch_bytes),
        )
    })?;
    budget.check_alloc_bytes(total_live)?;

    if mosaic.samples.len() != expected_px {
        return Err(ImgError::malformed_bounds(
            "mosaic sample length mismatch",
            None,
            expected_px as u64,
            mosaic.samples.len() as u64,
        ));
    }

    let DevelopCoeffs {
        wb_gains,
        inv_span,
        cam_wb_to_srgb,
    } = compute_develop_coeffs(params)?;

    let mut norm = try_alloc_vec_cap::<f32>(expected_px, budget)?;
    let xtrans = mosaic.xtrans_pattern();
    for y in 0..h {
        let row_off = (y as usize) * w_usize;
        for x in 0..w {
            let (phase, ch) = if let Some(xp) = xtrans {
                let ch = xp.channel_at(x, y);
                let phase = match ch.rgb_index() {
                    0 => 0,
                    1 => 1 + (y & 1) as usize,
                    _ => 3,
                };
                (phase, ch)
            } else {
                (bayer_phase_index(x, y), bayer_channel_at(pattern, x, y)?)
            };
            let raw = f32::from(mosaic.samples[row_off + (x as usize)]);
            let lin = ((raw - params.black_level[phase]) * inv_span[phase]).max(0.0);
            let wb_px = eval_white_balance(wb_gains, [lin, lin, lin, 1.0]);
            let val = wb_px[ch.rgb_index()];
            norm.push(if val.is_finite() {
                val.max(0.0)
            } else {
                f32::MAX
            });
        }
    }

    let mut out = try_alloc_vec_filled(expected_px, [0.0f32, 0.0, 0.0, 1.0], budget)?;
    if pattern == CfaPattern::XTrans6x6 {
        let xp = xtrans.unwrap_or(XTransPattern::STANDARD);
        let avail_scratch = budget
            .max_live_bytes
            .min(budget.max_total_bytes)
            .saturating_sub(base_norm.saturating_add(rgba_bytes));
        demosaic_xtrans_plane(
            &norm,
            w_usize,
            h_usize,
            &xp,
            params.algorithm,
            XTransExec {
                simd_enabled,
                max_workers: 1,
                avail_scratch,
                executor: None,
                budget,
            },
            &mut out,
        )?;
    } else {
        demosaic_normalized_plane(
            &norm,
            (w_usize, h_usize),
            pattern,
            params.algorithm,
            simd_enabled,
            budget,
            &mut out,
        )?;
    }

    for px in &mut out {
        // Exact neutral preservation: camera_wb_to_linear_srgb maps [1, 1, 1] -> [1, 1, 1]
        // by Bradford chromatic adaptation, so avoiding f32 matrix-row rounding preserves R == G == B.
        let mut rgb = if px[0] == px[1] && px[1] == px[2] {
            [px[0], px[0], px[0], 1.0]
        } else {
            eval_color_matrix_3x3(&cam_wb_to_srgb, *px)
        };
        if params.clamp_output {
            rgb[0] = rgb[0].clamp(0.0, 1.0);
            rgb[1] = rgb[1].clamp(0.0, 1.0);
            rgb[2] = rgb[2].clamp(0.0, 1.0);
        }
        rgb[3] = 1.0;
        *px = rgb;
    }

    Ok(out)
}

pub(crate) fn linear_srgb_rgba_f32_spec(width: u32, height: u32) -> ImgResult<ImageSpec> {
    let mut spec = ImageSpec::new(width, height, PixelFormat::RGBA_F32)?;
    spec.color = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Linear,
        alpha: AlphaMode::Opaque,
        cicp: None,
        icc_profile: None,
    };
    Ok(spec)
}

/// Develop a [`RawMosaicBuffer`] into linear `RGBA_F32` image bytes paired with [`ImageSpec`].
pub fn develop_raw(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    develop_raw_with_simd(mosaic, params, budget, false)
}

/// Same as [`develop_raw`], optionally dispatching Bayer normalization and fused
/// Malvar-He-Cutler + 3×3 color-matrix rows to isolated `libimg-simd` kernels when
/// `simd_enabled` is `true` and `libimg-raw` is compiled with the `simd` feature.
pub fn develop_raw_with_simd(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    budget.validate()?;
    let w = mosaic.width();
    let h = mosaic.height();
    let px_u64 = budget.check_dimensions(w, h)?;
    let w_usize = w as usize;
    let h_usize = h as usize;
    let pattern = mosaic.pattern()?;
    let rgba_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("develop_raw_rgba_bytes", Some(px_u64), Some(16)))?;

    if params.smart_raw.is_isp_noop()
        && can_stream_bayer(w_usize, h_usize, pattern, params.algorithm)
    {
        let stream_scratch = streaming_bayer_scratch_bytes(w, h, params.algorithm)?;
        if stream_scratch <= rgba_bytes {
            let peak_bytes = rgba_bytes.checked_add(stream_scratch).ok_or_else(|| {
                ImgError::overflow(
                    "develop_raw_peak_bytes",
                    Some(rgba_bytes),
                    Some(stream_scratch),
                )
            })?;
            budget.check_alloc_bytes(peak_bytes)?;
            params.validate()?;
            let expected_px = usize::try_from(px_u64)
                .map_err(|_| ImgError::overflow("develop_raw_px_usize", Some(px_u64), None))?;
            if mosaic.samples.len() != expected_px {
                return Err(ImgError::malformed_bounds(
                    "mosaic sample length mismatch",
                    None,
                    expected_px as u64,
                    mosaic.samples.len() as u64,
                ));
            }
            let out_len = usize::try_from(rgba_bytes).map_err(|_| {
                ImgError::overflow("develop_raw_bytes_usize", Some(rgba_bytes), None)
            })?;
            let prep = PreparedBayerDevelop::new(pattern, params, simd_enabled)?;
            let mut dev = StreamingBayerDeveloper::new(w_usize, h_usize, prep, budget)?;
            let mut bytes = try_alloc_vec_cap::<u8>(out_len, budget)?;
            for y in 0..h_usize {
                let src_row = &mosaic.samples[y * w_usize..(y + 1) * w_usize];
                dev.push_row(src_row, &mut bytes);
            }
            debug_assert_eq!(bytes.len(), out_len);
            let spec = linear_srgb_rgba_f32_spec(w, h)?;
            let mut caps = mosaic.capabilities;
            caps.max_bit_depth = 32;
            return Ok((spec, caps, bytes));
        }
    }

    let peak_bytes = px_u64
        .checked_mul(32)
        .ok_or_else(|| ImgError::overflow("develop_raw_peak_bytes", Some(px_u64), Some(32)))?;
    budget.check_alloc_bytes(peak_bytes)?;

    let pixels = develop_raw_pixels_with_simd(mosaic, params, budget, simd_enabled)?;
    pack_developed_rgba(mosaic, w, h, &pixels, budget)
}

fn pack_developed_rgba(
    mosaic: &RawMosaicBuffer,
    w: u32,
    h: u32,
    pixels: &[[f32; 4]],
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    pack_developed_rgba_caps(mosaic.capabilities, w, h, pixels, budget)
}

fn pack_developed_rgba_caps(
    mut caps: DecodeCapabilities,
    w: u32,
    h: u32,
    pixels: &[[f32; 4]],
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    let spec = linear_srgb_rgba_f32_spec(w, h)?;
    let mut bytes = try_alloc_vec_cap::<u8>(pixels.len() * 16, budget)?;
    let mut tile = [0u8; 64 * 16];
    for chunk in pixels.chunks(64) {
        let dst = &mut tile[..chunk.len() * 16];
        for (slot, px) in dst.as_chunks_mut::<16>().0.iter_mut().zip(chunk) {
            write_rgba_ne(slot, *px);
        }
        bytes.extend_from_slice(dst);
    }
    caps.max_bit_depth = 32;
    Ok((spec, caps, bytes))
}

fn pack_developed_checked(
    caps: DecodeCapabilities,
    ow: u32,
    oh: u32,
    pixels: &[[f32; 4]],
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    let out_px = budget.check_dimensions(ow, oh)?;
    let peak_bytes = out_px
        .checked_mul(32)
        .ok_or_else(|| ImgError::overflow("develop_raw_peak_bytes", Some(out_px), Some(32)))?;
    budget.check_alloc_bytes(peak_bytes)?;
    pack_developed_rgba_caps(caps, ow, oh, pixels, budget)
}

/// Optional DNG container attachments and runtime SIMD flag for extended development.
#[derive(Clone, Copy, Default)]
pub(crate) struct DngDevelopExtras<'a> {
    pub opcodes: Option<&'a DngOpcodeLists>,
    pub embedded_dcp: Option<&'a DngCameraProfile>,
    pub embedded_tone_curve: Option<&'a ProfileToneCurve>,
    pub default_crop: Option<[u32; 4]>,
    pub simd_enabled: bool,
}

fn validate_crop_against(crop: [u32; 4], w: u32, h: u32) -> ImgResult<[u32; 4]> {
    let [cx, cy, cw, ch] = crop;
    let xe = cx.checked_add(cw);
    let ye = cy.checked_add(ch);
    if cw == 0 || ch == 0 || xe.is_none_or(|v| v > w) || ye.is_none_or(|v| v > h) {
        return Err(ImgError::malformed_bounds(
            format!("DNG DefaultCrop [{cx}, {cy}, {cw}, {ch}] exceeds developed {w}x{h}"),
            None,
            u64::from(w.max(h)),
            u64::from(cx.saturating_add(cw).max(cy.saturating_add(ch))),
        ));
    }
    Ok(crop)
}

fn crop_rect_in_place<T: Copy>(
    buf: &mut Vec<T>,
    w: u32,
    h: u32,
    stride_elems: usize,
    crop: [u32; 4],
) -> ImgResult<(u32, u32)> {
    let [cx, cy, cw, ch] = validate_crop_against(crop, w, h)?;
    if cx == 0 && cy == 0 && cw == w && ch == h {
        return Ok((w, h));
    }
    let src_row_elems = (w as usize) * stride_elems;
    let dst_row_elems = (cw as usize) * stride_elems;
    let x_off = (cx as usize) * stride_elems;
    for dy in 0..(ch as usize) {
        let src_start = (cy as usize + dy) * src_row_elems + x_off;
        let dst_start = dy * dst_row_elems;
        if src_start != dst_start {
            buf.copy_within(src_start..src_start + dst_row_elems, dst_start);
        }
    }
    buf.truncate(dst_row_elems * (ch as usize));
    Ok((cw, ch))
}

#[inline]
fn sanitize_linear_f32(raw: f32, black: f32, inv_span: f32) -> f32 {
    if raw.is_nan() {
        return 0.0;
    }
    let lin = (raw - black) * inv_span;
    if lin.is_nan() || lin <= 0.0 {
        0.0
    } else {
        lin.min(MAX_OPCODE_SAMPLE)
    }
}

/// Full SmartRAW + DNG `OpcodeList2`/`OpcodeList3` + optional embedded DCP /
/// `ProfileToneCurve` / `DefaultCrop` development path (`OpcodeList1` is applied
/// to raw `u16` samples prior to `ActiveArea` cropping in `dng.rs`).
pub(crate) fn develop_raw_with_opcodes(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    extras: DngDevelopExtras<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    let w = mosaic.width();
    let h = mosaic.height();
    let policy = params.smart_raw.opcode_policy;
    let active_dcp = params.smart_raw.dcp_profile.as_deref().or_else(|| {
        params
            .smart_raw
            .use_embedded_dcp
            .then_some(extras.embedded_dcp)
            .flatten()
    });
    let uses_tone_curve = params.smart_raw.apply_profile_tone_curve
        && extras
            .embedded_tone_curve
            .is_some_and(|tc| !tc.is_identity());
    let opcodes_noop = !params.smart_raw.apply_opcodes
        || extras.opcodes.is_none_or(|lists| {
            lists.list2.is_identity_for(w, h, 1, policy)
                && lists.list3.is_identity_for(w, h, 3, policy)
        });
    if params.smart_raw.is_isp_noop() && active_dcp.is_none() && !uses_tone_curve && opcodes_noop {
        let (spec, caps, mut bytes) =
            develop_raw_with_simd(mosaic, params, budget, extras.simd_enabled)?;
        if params.smart_raw.apply_default_crop
            && let Some(crop) = extras.default_crop
        {
            let (cw, ch) = crop_rect_in_place(&mut bytes, spec.width, spec.height, 16, crop)?;
            return Ok((linear_srgb_rgba_f32_spec(cw, ch)?, caps, bytes));
        }
        return Ok((spec, caps, bytes));
    }
    let (ow, oh, pixels) = develop_raw_pixels_extended(mosaic, params, extras, budget)?;
    pack_developed_checked(mosaic.capabilities, ow, oh, &pixels, budget)
}

/// Develop a decoded floating-point Bayer CFA DNG mosaic into linear sRGB `RGBA_F32` bytes,
/// sanitizing `NaN`/`±Inf` samples safely before demosaicing.
pub(crate) fn develop_cfa_f32_with_opcodes(
    mosaic: DngFloatMosaic,
    params: &DevelopParams,
    extras: DngDevelopExtras<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    budget.validate()?;
    params.validate()?;
    params.algorithm.validate_for_pattern(mosaic.pattern)?;
    let w = mosaic.width;
    let h = mosaic.height;
    let px_u64 = budget.check_dimensions(w, h)?;
    let expected_px = usize::try_from(px_u64)
        .map_err(|_| ImgError::overflow("develop_f32_px_usize", Some(px_u64), None))?;
    if mosaic.samples.len() != expected_px {
        return Err(ImgError::malformed_bounds(
            "float mosaic sample length mismatch",
            None,
            expected_px as u64,
            mosaic.samples.len() as u64,
        ));
    }
    check_cfa_develop_live_bytes(w, h, px_u64, params.algorithm, budget)?;
    let coeffs = compute_develop_coeffs(params)?;
    let mut norm = mosaic.samples;
    let w0 = w as usize;
    for y in 0..h {
        let row_off = (y as usize) * w0;
        for x in 0..w {
            let phase = bayer_phase_index(x, y);
            let slot = &mut norm[row_off + (x as usize)];
            *slot = sanitize_linear_f32(*slot, params.black_level[phase], coeffs.inv_span[phase]);
        }
    }
    let (ow, oh, pixels) = develop_normalized_cfa_pixels(
        (w, h),
        mosaic.pattern,
        None,
        norm,
        params,
        (&coeffs, extras),
        budget,
    )?;
    pack_developed_checked(mosaic.capabilities, ow, oh, &pixels, budget)
}

/// Develop a decoded 1-channel monochrome or 3-channel RGB `LinearRaw` DNG buffer directly
/// into linear sRGB `RGBA_F32` bytes without CFA demosaicing.
pub(crate) fn develop_linear_with_opcodes(
    linear: DngLinearBuffer,
    params: &DevelopParams,
    extras: DngDevelopExtras<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    budget.validate()?;
    params.validate()?;
    let ch = usize::from(linear.channels);
    if !matches!(ch, 1 | 3) {
        return Err(ImgError::unsupported(
            format!("LinearRaw DNG requires 1 or 3 channels, got {ch}"),
            None,
        ));
    }
    let mut w = linear.width;
    let mut h = linear.height;
    let px_u64 = budget.check_dimensions(w, h)?;
    let sample_count_u64 = px_u64.checked_mul(ch as u64).ok_or_else(|| {
        ImgError::overflow("develop_linear_samples", Some(px_u64), Some(ch as u64))
    })?;
    let expected = usize::try_from(sample_count_u64)
        .map_err(|_| ImgError::overflow("develop_linear_usize", Some(sample_count_u64), None))?;
    let norm_bytes = sample_count_u64.checked_mul(4).ok_or_else(|| {
        ImgError::overflow("develop_linear_norm_bytes", Some(sample_count_u64), Some(4))
    })?;
    let rgba_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("develop_linear_rgba_bytes", Some(px_u64), Some(16)))?;
    let total_live = rgba_bytes.checked_add(norm_bytes).ok_or_else(|| {
        ImgError::overflow(
            "develop_linear_live_bytes",
            Some(rgba_bytes),
            Some(norm_bytes),
        )
    })?;
    budget.check_alloc_bytes(total_live)?;

    let coeffs = compute_develop_coeffs(params)?;
    let caps = linear.capabilities;
    let mut norm = match linear.samples {
        DngLinearSamples::U16(raw) => {
            if raw.len() != expected {
                return Err(ImgError::malformed_bounds(
                    "LinearRaw u16 sample length mismatch",
                    None,
                    expected as u64,
                    raw.len() as u64,
                ));
            }
            let mut out = try_alloc_vec_cap::<f32>(expected, budget)?;
            for (i, &s) in raw.iter().enumerate() {
                let c = if ch == 1 { 0 } else { i % 3 };
                out.push(sanitize_linear_f32(
                    f32::from(s),
                    params.black_level[c],
                    coeffs.inv_span[c],
                ));
            }
            out
        }
        DngLinearSamples::F32(mut raw) => {
            if raw.len() != expected {
                return Err(ImgError::malformed_bounds(
                    "LinearRaw f32 sample length mismatch",
                    None,
                    expected as u64,
                    raw.len() as u64,
                ));
            }
            for (i, slot) in raw.iter_mut().enumerate() {
                let c = if ch == 1 { 0 } else { i % 3 };
                *slot = sanitize_linear_f32(*slot, params.black_level[c], coeffs.inv_span[c]);
            }
            raw
        }
    };

    // OpcodeList2 (post-linearization, pre-WB) on 1- or 3-plane LinearRaw.
    let policy = params.smart_raw.opcode_policy;
    let planes = ch as u32;
    if params.smart_raw.apply_opcodes
        && let Some(lists) = extras.opcodes
        && !lists.list2.is_identity_for(w, h, planes, policy)
    {
        let mut img = OpcodeImage::new(w, h, planes, norm)?;
        apply_opcode_list_with_simd(&mut img, &lists.list2, policy, budget, extras.simd_enabled)?;
        w = img.width;
        h = img.height;
        norm = img.data;
    }

    let out_px = (w as usize) * (h as usize);
    let mut out = try_alloc_vec_cap::<[f32; 4]>(out_px, budget)?;
    let eff_coeffs = if ch == 1 {
        for &v in &norm {
            out.push([v, v, v, 1.0]);
        }
        DevelopCoeffs {
            wb_gains: [1.0, 1.0, 1.0],
            inv_span: coeffs.inv_span,
            cam_wb_to_srgb: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    } else {
        for rgb in norm.as_chunks::<3>().0 {
            let wb = eval_white_balance(coeffs.wb_gains, [rgb[0], rgb[1], rgb[2], 1.0]);
            out.push([
                sanitize_linear_f32(wb[0], 0.0, 1.0),
                sanitize_linear_f32(wb[1], 0.0, 1.0),
                sanitize_linear_f32(wb[2], 0.0, 1.0),
                1.0,
            ]);
        }
        coeffs
    };
    drop(norm);

    let eff_extras = if ch == 1 {
        DngDevelopExtras {
            embedded_dcp: None,
            ..extras
        }
    } else {
        extras
    };
    let (ow, oh, pixels) =
        finish_developed_rgba_pixels(w, h, out, params, &eff_coeffs, eff_extras, budget)?;
    pack_developed_checked(caps, ow, oh, &pixels, budget)
}

fn check_cfa_develop_live_bytes(
    w: u32,
    h: u32,
    px_u64: u64,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let rgba_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("develop_raw_rgba_bytes", Some(px_u64), Some(16)))?;
    let base_norm = px_u64
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("develop_raw_scratch_bytes", Some(px_u64), Some(4)))?;
    let extra = algorithm.extra_scratch_bytes(w, h, px_u64)?;
    let scratch_bytes = base_norm.checked_add(extra).ok_or_else(|| {
        ImgError::overflow("develop_raw_scratch_bytes", Some(base_norm), Some(extra))
    })?;
    let total_live = rgba_bytes.checked_add(scratch_bytes).ok_or_else(|| {
        ImgError::overflow(
            "develop_raw_live_bytes",
            Some(rgba_bytes),
            Some(scratch_bytes),
        )
    })?;
    budget.check_alloc_bytes(total_live)
}

/// Linearize a Bayer or 6×6 X-Trans [`RawMosaicBuffer`] into a pre-white-balance,
/// sensor-normalized `[0, 1+]` single-plane `f32` CFA buffer using
/// `params.black_level` and `params.white_level` (identical to stage 1 of
/// [`develop_raw_pixels`]).
pub fn normalize_mosaic_f32(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    budget: &ResourceBudget,
) -> ImgResult<Vec<f32>> {
    budget.validate()?;
    params.validate()?;
    let pattern = mosaic.pattern()?;
    params.algorithm.validate_for_pattern(pattern)?;
    let w = mosaic.width();
    let h = mosaic.height();
    let px_u64 = budget.check_dimensions(w, h)?;
    let expected_px = usize::try_from(px_u64)
        .map_err(|_| ImgError::overflow("normalize_mosaic_px_usize", Some(px_u64), None))?;
    if mosaic.samples.len() != expected_px {
        return Err(ImgError::malformed_bounds(
            "mosaic sample length mismatch",
            None,
            expected_px as u64,
            mosaic.samples.len() as u64,
        ));
    }
    let out_bytes = px_u64
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("normalize_mosaic_bytes", Some(px_u64), Some(4)))?;
    budget.check_alloc_bytes(out_bytes)?;
    let coeffs = compute_develop_coeffs(params)?;
    linearize_mosaic_samples(
        mosaic,
        expected_px,
        params.black_level,
        coeffs.inv_span,
        budget,
    )
}

fn linearize_mosaic_samples(
    mosaic: &RawMosaicBuffer,
    expected_px: usize,
    black_level: [f32; 4],
    inv_span: [f32; 4],
    budget: &ResourceBudget,
) -> ImgResult<Vec<f32>> {
    let w = mosaic.width();
    let h = mosaic.height();
    let mut norm = try_alloc_vec_cap::<f32>(expected_px, budget)?;
    let xtrans = mosaic.xtrans_pattern();
    let w0 = w as usize;
    for y in 0..h {
        let row_off = (y as usize) * w0;
        for x in 0..w {
            let phase = if let Some(xp) = xtrans {
                match xp.channel_at(x, y).rgb_index() {
                    0 => 0,
                    1 => 1 + (y & 1) as usize,
                    _ => 3,
                }
            } else {
                bayer_phase_index(x, y)
            };
            let raw = f32::from(mosaic.samples[row_off + (x as usize)]);
            let lin = ((raw - black_level[phase]) * inv_span[phase]).max(0.0);
            norm.push(if lin.is_finite() { lin } else { f32::MAX });
        }
    }
    Ok(norm)
}

fn develop_raw_pixels_extended(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    extras: DngDevelopExtras<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
    budget.validate()?;
    params.validate()?;
    let pattern = mosaic.pattern()?;
    params.algorithm.validate_for_pattern(pattern)?;

    let w = mosaic.width();
    let h = mosaic.height();
    let px_u64 = budget.check_dimensions(w, h)?;
    let expected_px = usize::try_from(px_u64)
        .map_err(|_| ImgError::overflow("develop_raw_px_usize", Some(px_u64), None))?;
    if mosaic.samples.len() != expected_px {
        return Err(ImgError::malformed_bounds(
            "mosaic sample length mismatch",
            None,
            expected_px as u64,
            mosaic.samples.len() as u64,
        ));
    }

    check_cfa_develop_live_bytes(w, h, px_u64, params.algorithm, budget)?;
    let coeffs = compute_develop_coeffs(params)?;

    // 1. Black/white linearization into sensor-space `[0, 1+]` CFA plane.
    let xtrans = mosaic.xtrans_pattern();
    let norm = linearize_mosaic_samples(
        mosaic,
        expected_px,
        params.black_level,
        coeffs.inv_span,
        budget,
    )?;

    develop_normalized_cfa_pixels(
        (w, h),
        pattern,
        xtrans,
        norm,
        params,
        (&coeffs, extras),
        budget,
    )
}

fn develop_normalized_cfa_pixels(
    dims: (u32, u32),
    mut pattern: CfaPattern,
    mut xtrans: Option<XTransPattern>,
    mut norm: Vec<f32>,
    params: &DevelopParams,
    ctx: (&DevelopCoeffs, DngDevelopExtras<'_>),
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
    let (mut w, mut h) = dims;
    let (coeffs, extras) = ctx;
    let wb_gains = coeffs.wb_gains;

    // 2. DNG OpcodeList2 (post-linearization, pre-WB/demosaic).
    let policy = params.smart_raw.opcode_policy;
    if params.smart_raw.apply_opcodes
        && let Some(lists) = extras.opcodes
        && !lists.list2.is_identity_for(w, h, 1, policy)
    {
        let mut img = OpcodeImage::new(w, h, 1, norm)?;
        apply_opcode_list_with_simd(&mut img, &lists.list2, policy, budget, extras.simd_enabled)?;
        let (trim_top, trim_left) = img.trim_origin;
        if trim_top != 0 || trim_left != 0 {
            if let Some(xp) = xtrans {
                xtrans = Some(xp.shifted(trim_left, trim_top));
            } else {
                pattern = shift_bayer_pattern(pattern, trim_left, trim_top)?;
            }
        }
        w = img.width;
        h = img.height;
        norm = img.data;
    }

    // 3. Pre-demosaic adaptive hot/dead-pixel suppression and CFA-aware denoising.
    if !params.smart_raw.hot_pixel.is_off() {
        suppress_hot_pixels_cfa(
            w,
            h,
            pattern,
            xtrans.as_ref(),
            &mut norm,
            params.smart_raw.hot_pixel,
            budget,
        )?;
    }
    if params.smart_raw.denoise.has_cfa_stage() {
        denoise_cfa_plane(
            w,
            h,
            pattern,
            xtrans.as_ref(),
            &mut norm,
            params.smart_raw.denoise,
            budget,
        )?;
    }

    // 4. White balance scaling.
    let w_usize = w as usize;
    let h_usize = h as usize;
    for y in 0..h {
        let row_off = (y as usize) * w_usize;
        for x in 0..w {
            let ch = if let Some(xp) = xtrans {
                xp.channel_at(x, y)
            } else {
                bayer_channel_at(pattern, x, y)?
            };
            let lin = norm[row_off + (x as usize)];
            let wb_px = eval_white_balance(wb_gains, [lin, lin, lin, 1.0]);
            let val = wb_px[ch.rgb_index()];
            norm[row_off + (x as usize)] = if val.is_finite() {
                val.max(0.0)
            } else {
                f32::MAX
            };
        }
    }

    // 5. Demosaic into WB-linear camera RGBA f32 and release the CFA plane.
    let mut out = try_alloc_vec_filled(w_usize * h_usize, [0.0f32, 0.0, 0.0, 1.0], budget)?;
    if pattern == CfaPattern::XTrans6x6 {
        let xp = xtrans.unwrap_or(XTransPattern::STANDARD);
        let live_now = (w_usize as u64)
            .saturating_mul(h_usize as u64)
            .saturating_mul(20);
        let avail_scratch = budget
            .max_live_bytes
            .min(budget.max_total_bytes)
            .saturating_sub(live_now);
        demosaic_xtrans_plane(
            &norm,
            w_usize,
            h_usize,
            &xp,
            params.algorithm,
            XTransExec {
                simd_enabled: extras.simd_enabled,
                max_workers: 1,
                avail_scratch,
                executor: None,
                budget,
            },
            &mut out,
        )?;
    } else {
        demosaic_normalized_plane(
            &norm,
            (w_usize, h_usize),
            pattern,
            params.algorithm,
            extras.simd_enabled,
            budget,
            &mut out,
        )?;
    }
    drop(norm);

    finish_developed_rgba_pixels(w, h, out, params, coeffs, extras, budget)
}

fn finish_developed_rgba_pixels(
    mut w: u32,
    mut h: u32,
    mut out: Vec<[f32; 4]>,
    params: &DevelopParams,
    coeffs: &DevelopCoeffs,
    extras: DngDevelopExtras<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
    let policy = params.smart_raw.opcode_policy;
    let apply_tc = params.smart_raw.apply_profile_tone_curve;
    let active_dcp = params.smart_raw.dcp_profile.as_deref().or_else(|| {
        params
            .smart_raw
            .use_embedded_dcp
            .then_some(extras.embedded_dcp)
            .flatten()
    });
    let resolved_dcp = match active_dcp {
        Some(dcp) => Some(dcp.resolve_transform_with_tone_curve(params.as_shot_neutral, apply_tc)?),
        None => None,
    };
    let dcp_has_tc = active_dcp.is_some_and(|d| d.tone_curve.is_some());
    let standalone_tc = if apply_tc && !dcp_has_tc {
        extras
            .embedded_tone_curve
            .filter(|tc| !tc.is_identity())
            .map(ProfileToneCurve::build_lut)
            .transpose()?
    } else {
        None
    };

    // 6. Clipped-channel highlight reconstruction in WB-linear camera RGB.
    if !params.smart_raw.highlight_recovery.is_off() {
        recover_highlights_rgba_f32_with_budget(
            w,
            h,
            &mut out,
            coeffs.wb_gains,
            params.smart_raw.highlight_recovery,
            budget,
        )?;
    }

    // 7. DNG OpcodeList3 (post-demosaic 3-plane linear RGB).
    if params.smart_raw.apply_opcodes
        && let Some(lists) = extras.opcodes
        && !lists.list3.is_identity_for(w, h, 3, policy)
    {
        let (nw, nh, _, _) = apply_opcode_list_rgba_f32_with_simd(
            w,
            h,
            &mut out,
            &lists.list3,
            policy,
            budget,
            extras.simd_enabled,
        )?;
        w = nw;
        h = nh;
    }

    // 8. Optional LCP lens correction (distortion, R/B TCA, vignette).
    if let Some(lcp) = &params.smart_raw.lens_profile {
        lcp.apply_rgba_f32(w, h, &mut out, budget)?;
    }

    // 9. Color transform (dual-illuminant DCP or single-illuminant ColorMatrix1).
    if let Some(ref xform) = resolved_dcp {
        for px in &mut out {
            *px = xform.apply_pixel(*px);
        }
    } else {
        for px in &mut out {
            let mut rgb = if px[0] == px[1] && px[1] == px[2] {
                [px[0], px[0], px[0], 1.0]
            } else {
                eval_color_matrix_3x3(&coeffs.cam_wb_to_srgb, *px)
            };
            rgb[3] = 1.0;
            *px = rgb;
        }
    }
    if let Some(ref tc) = standalone_tc {
        for px in &mut out {
            let mapped = tc.apply_rgb([px[0], px[1], px[2]]);
            *px = [mapped[0], mapped[1], mapped[2], 1.0];
        }
    }

    // 10. Optional lateral CA / purple-green defringe and post-demosaic luma/chroma denoise.
    if !params.smart_raw.defringe.is_off() {
        defringe_rgba_f32(w, h, &mut out, params.smart_raw.defringe, budget)?;
    }
    if params.smart_raw.denoise.has_rgba_stage() {
        denoise_rgba_f32(w, h, &mut out, params.smart_raw.denoise, budget)?;
    }

    // 11. Optional scene-referred global or edge-aware local tone mapping.
    if let Some(ref tm) = params.smart_raw.tone_map {
        tm.apply_rgba_f32(w, h, &mut out, budget)?;
    }

    // 12. Optional post-demosaic DefaultCrop.
    if params.smart_raw.apply_default_crop
        && let Some(crop) = extras.default_crop
    {
        let (cw, ch) = crop_rect_in_place(&mut out, w, h, 1, crop)?;
        w = cw;
        h = ch;
    }

    // 13. Final output clamp.
    if params.clamp_output {
        for px in &mut out {
            px[0] = px[0].clamp(0.0, 1.0);
            px[1] = px[1].clamp(0.0, 1.0);
            px[2] = px[2].clamp(0.0, 1.0);
            px[3] = 1.0;
        }
    }

    Ok((w, h, out))
}

struct DevelopCoeffs {
    wb_gains: [f32; 3],
    inv_span: [f32; 4],
    cam_wb_to_srgb: [[f32; 3]; 3],
}

fn compute_develop_coeffs(params: &DevelopParams) -> ImgResult<DevelopCoeffs> {
    let wb_gains = [
        params.as_shot_neutral[1] / params.as_shot_neutral[0],
        1.0f32,
        params.as_shot_neutral[1] / params.as_shot_neutral[2],
    ];
    validate_white_balance(wb_gains)?;
    let inv_span = [
        1.0f32 / (params.white_level[0] - params.black_level[0]),
        1.0f32 / (params.white_level[1] - params.black_level[1]),
        1.0f32 / (params.white_level[2] - params.black_level[2]),
        1.0f32 / (params.white_level[3] - params.black_level[3]),
    ];
    for &s in &inv_span {
        if !s.is_finite() {
            return Err(ImgError::malformed(
                "white_level - black_level inverse span is non-finite",
                None,
            ));
        }
    }
    let cam_wb_to_srgb = camera_wb_to_linear_srgb(&params.color_matrix_1, params.as_shot_neutral)?;
    Ok(DevelopCoeffs {
        wb_gains,
        inv_span,
        cam_wb_to_srgb,
    })
}

#[inline]
pub(crate) const fn can_stream_bayer(
    w: usize,
    h: usize,
    pattern: CfaPattern,
    algorithm: DemosaicAlgorithm,
) -> bool {
    w >= 2
        && h >= 2
        && matches!(
            pattern,
            CfaPattern::Rggb | CfaPattern::Bggr | CfaPattern::Grbg | CfaPattern::Gbrg
        )
        && matches!(
            algorithm,
            DemosaicAlgorithm::Bilinear | DemosaicAlgorithm::MalvarHeCutler
        )
}

#[inline]
const fn streaming_ring_rows(h: usize, algorithm: DemosaicAlgorithm) -> usize {
    let cap = match algorithm {
        DemosaicAlgorithm::Bilinear => 3,
        _ => 5,
    };
    if h < cap { h } else { cap }
}

/// Even horizontal tile width (in pixels) for [`StreamingBayerDeveloper`]'s reusable
/// `RGBA_F32` byte buffer (`256 * 16 = 4 KiB`), keeping both the output tile and the
/// active 5-row Bayer ring slice (`5 * ~1 KiB`) hot in L1D while cutting heap scratch
/// from `w * 16` to at most 4 KiB.
const STREAM_TILE_PX: usize = 256;

/// Heap scratch bytes required by [`StreamingBayerDeveloper`] (padded `f32` ring + output tile).
pub(crate) fn streaming_bayer_scratch_bytes(
    w: u32,
    h: u32,
    algorithm: DemosaicAlgorithm,
) -> ImgResult<u64> {
    let rows = streaming_ring_rows(h as usize, algorithm) as u64;
    let stride = u64::from(w) + 4;
    let ring_bytes = rows
        .checked_mul(stride)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| ImgError::overflow("develop_raw_ring_bytes", Some(rows), Some(stride)))?;
    let row_out_bytes = u64::from(w)
        .min(STREAM_TILE_PX as u64)
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("develop_raw_row_bytes", Some(u64::from(w)), Some(16)))?;
    ring_bytes.checked_add(row_out_bytes).ok_or_else(|| {
        ImgError::overflow(
            "develop_raw_stream_scratch",
            Some(ring_bytes),
            Some(row_out_bytes),
        )
    })
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedBayerDevelop {
    black: [[f32; 2]; 2],
    inv_span: [[f32; 2]; 2],
    wb: [[f32; 2]; 2],
    all_finite: bool,
    row_flags: [(bool, bool); 2],
    matrix: [[f32; 3]; 3],
    clamp_output: bool,
    algorithm: DemosaicAlgorithm,
    #[cfg(feature = "simd")]
    simd_enabled: bool,
}

impl PreparedBayerDevelop {
    pub(crate) fn new(
        pattern: CfaPattern,
        params: &DevelopParams,
        simd_enabled: bool,
    ) -> ImgResult<Self> {
        let DevelopCoeffs {
            wb_gains,
            inv_span: inv_span_flat,
            cam_wb_to_srgb: matrix,
        } = compute_develop_coeffs(params)?;
        let mut black = [[0.0f32; 2]; 2];
        let mut inv_span = [[0.0f32; 2]; 2];
        let mut wb = [[0.0f32; 2]; 2];
        let mut row_flags = [(true, true); 2];
        let mut all_finite = true;
        for ry in 0..2usize {
            let ch0 = bayer_channel_at(pattern, 0, ry as u32)?;
            row_flags[ry] = match ch0 {
                CfaChannel::Red => (true, true),
                CfaChannel::GreenOnRedRow => (true, false),
                CfaChannel::Blue => (false, true),
                CfaChannel::GreenOnBlueRow => (false, false),
            };
            for rx in 0..2usize {
                let phase = bayer_phase_index(rx as u32, ry as u32);
                let ch = bayer_channel_at(pattern, rx as u32, ry as u32)?;
                let b = params.black_level[phase];
                let inv = inv_span_flat[phase];
                let g = wb_gains[ch.rgb_index()];
                black[ry][rx] = b;
                inv_span[ry][rx] = inv;
                wb[ry][rx] = g;
                let max_val = ((f32::from(u16::MAX) - b) * inv).max(0.0) * g;
                if !max_val.is_finite() {
                    all_finite = false;
                }
            }
        }
        #[cfg(not(feature = "simd"))]
        let _ = simd_enabled;
        Ok(Self {
            black,
            inv_span,
            wb,
            all_finite,
            row_flags,
            matrix,
            clamp_output: params.clamp_output,
            algorithm: params.algorithm,
            #[cfg(feature = "simd")]
            simd_enabled,
        })
    }

    #[inline]
    fn normalize_row_padded(&self, y: usize, src: &[u16], dst_padded: &mut [f32]) {
        let w = src.len();
        debug_assert!(w >= 2 && dst_padded.len() == w + 4);
        let ry = y & 1;
        let black = self.black[ry];
        let inv = self.inv_span[ry];
        let wb = self.wb[ry];
        let dst = &mut dst_padded[2..w + 2];

        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::bayer_normalize_row_u16_to_f32(src, dst, black, inv, wb);
            dst_padded[0] = dst_padded[2];
            dst_padded[1] = dst_padded[3];
            dst_padded[w + 2] = dst_padded[w];
            dst_padded[w + 3] = dst_padded[w + 1];
            return;
        }

        let (src2, src_tail) = src.as_chunks::<2>();
        let (dst2, dst_tail) = dst.as_chunks_mut::<2>();
        if self.all_finite {
            let [b0, b1] = black;
            let [i0, i1] = inv;
            let [g0, g1] = wb;
            for (s, d) in src2.iter().zip(dst2.iter_mut()) {
                d[0] = ((f32::from(s[0]) - b0) * i0).max(0.0) * g0;
                d[1] = ((f32::from(s[1]) - b1) * i1).max(0.0) * g1;
            }
            if let (Some(&s), Some(d)) = (src_tail.first(), dst_tail.first_mut()) {
                *d = ((f32::from(s) - b0) * i0).max(0.0) * g0;
            }
        } else {
            for (s, d) in src2.iter().zip(dst2.iter_mut()) {
                let v0 = ((f32::from(s[0]) - black[0]) * inv[0]).max(0.0) * wb[0];
                let v1 = ((f32::from(s[1]) - black[1]) * inv[1]).max(0.0) * wb[1];
                d[0] = if v0.is_finite() {
                    v0.max(0.0)
                } else {
                    f32::MAX
                };
                d[1] = if v1.is_finite() {
                    v1.max(0.0)
                } else {
                    f32::MAX
                };
            }
            if let (Some(&s), Some(d)) = (src_tail.first(), dst_tail.first_mut()) {
                let v0 = ((f32::from(s) - black[0]) * inv[0]).max(0.0) * wb[0];
                *d = if v0.is_finite() {
                    v0.max(0.0)
                } else {
                    f32::MAX
                };
            }
        }
        // `mirror2` horizontal padding: -2 -> 0, -1 -> 1, w -> w - 2, w + 1 -> w - 1.
        dst_padded[0] = dst_padded[2];
        dst_padded[1] = dst_padded[3];
        dst_padded[w + 2] = dst_padded[w];
        dst_padded[w + 3] = dst_padded[w + 1];
    }
}

#[cfg(feature = "simd")]
#[inline]
const fn to_simd_row_phase(row_is_red: bool, even_is_chroma: bool) -> libimg_simd::BayerRowPhase {
    match (row_is_red, even_is_chroma) {
        (true, true) => libimg_simd::BayerRowPhase::Rg,
        (true, false) => libimg_simd::BayerRowPhase::Gr,
        (false, true) => libimg_simd::BayerRowPhase::Bg,
        (false, false) => libimg_simd::BayerRowPhase::Gb,
    }
}

struct StreamingBayerRing {
    w: usize,
    h: usize,
    stride: usize,
    ring_rows: usize,
    radius: usize,
    ring: Vec<f32>,
    prep: PreparedBayerDevelop,
    rows_pushed: usize,
    rows_emitted: usize,
}

impl StreamingBayerRing {
    fn new(
        w: usize,
        h: usize,
        prep: PreparedBayerDevelop,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let stride = w + 4;
        let ring_rows = streaming_ring_rows(h, prep.algorithm);
        let radius = if prep.algorithm == DemosaicAlgorithm::Bilinear {
            1
        } else {
            2
        };
        let ring = try_alloc_vec_filled(ring_rows * stride, 0.0f32, budget)?;
        Ok(Self {
            w,
            h,
            stride,
            ring_rows,
            radius,
            ring,
            prep,
            rows_pushed: 0,
            rows_emitted: 0,
        })
    }

    #[inline]
    fn row_slice(&self, sy: usize) -> &[f32] {
        let slot = sy % self.ring_rows;
        let off = slot * self.stride;
        &self.ring[off..off + self.stride]
    }

    #[inline]
    fn ingest_row(&mut self, src_row: &[u16]) {
        debug_assert_eq!(src_row.len(), self.w);
        let y_in = self.rows_pushed;
        self.rows_pushed += 1;
        let slot = y_in % self.ring_rows;
        let off = slot * self.stride;
        self.prep
            .normalize_row_padded(y_in, src_row, &mut self.ring[off..off + self.stride]);
    }

    fn push_row_pixels(
        &mut self,
        src_row: &[u16],
        row_px: &mut [[f32; 4]],
        out: &mut Vec<[f32; 4]>,
    ) {
        self.ingest_row(src_row);
        while self.rows_emitted < self.h
            && (self.rows_emitted + self.radius).min(self.h - 1) < self.rows_pushed
        {
            let y = self.rows_emitted;
            self.rows_emitted += 1;
            self.emit_row_pixels_tiled(y, row_px, out);
        }
    }

    fn push_row_bytes(&mut self, src_row: &[u16], tile_bytes: &mut [u8], out: &mut Vec<u8>) {
        self.ingest_row(src_row);
        while self.rows_emitted < self.h
            && (self.rows_emitted + self.radius).min(self.h - 1) < self.rows_pushed
        {
            let y = self.rows_emitted;
            self.rows_emitted += 1;
            self.emit_row_bytes_tiled(y, tile_bytes, out);
        }
    }

    #[inline]
    fn emit_row_pixels_tiled(&self, y: usize, tile: &mut [[f32; 4]], out: &mut Vec<[f32; 4]>) {
        let (row_is_red, even_is_chroma) = self.prep.row_flags[y & 1];
        let yi = y as isize;
        let rm1 = self.row_slice(mirror2(yi - 1, self.h));
        let r0 = self.row_slice(y);
        let rp1 = self.row_slice(mirror2(yi + 1, self.h));
        if self.prep.algorithm == DemosaicAlgorithm::Bilinear {
            let mut x = 0usize;
            while x < self.w {
                let n = (self.w - x).min(STREAM_TILE_PX);
                let dst = &mut tile[..n];
                bilinear_develop_row_pixels(
                    [&rm1[x..x + n + 4], &r0[x..x + n + 4], &rp1[x..x + n + 4]],
                    dst,
                    row_is_red,
                    even_is_chroma,
                    &self.prep.matrix,
                    self.prep.clamp_output,
                );
                out.extend_from_slice(dst);
                x += n;
            }
            return;
        }
        let rm2 = self.row_slice(mirror2(yi - 2, self.h));
        let rp2 = self.row_slice(mirror2(yi + 2, self.h));
        let mut x = 0usize;
        while x < self.w {
            let n = (self.w - x).min(STREAM_TILE_PX);
            let dst = &mut tile[..n];
            let rows = [
                &rm2[x..x + n + 4],
                &rm1[x..x + n + 4],
                &r0[x..x + n + 4],
                &rp1[x..x + n + 4],
                &rp2[x..x + n + 4],
            ];
            #[cfg(feature = "simd")]
            if self.prep.simd_enabled {
                libimg_simd::bayer_mhc_develop_row_rgba_f32(
                    rows,
                    dst,
                    to_simd_row_phase(row_is_red, even_is_chroma),
                    self.prep.matrix,
                    self.prep.clamp_output,
                );
                out.extend_from_slice(dst);
                x += n;
                continue;
            }
            mhc_develop_row_dispatch(
                rows,
                dst,
                row_is_red,
                even_is_chroma,
                &self.prep.matrix,
                self.prep.clamp_output,
            );
            out.extend_from_slice(dst);
            x += n;
        }
    }

    #[inline]
    fn emit_row_bytes_tiled(&self, y: usize, tile: &mut [u8], out: &mut Vec<u8>) {
        let (row_is_red, even_is_chroma) = self.prep.row_flags[y & 1];
        let yi = y as isize;
        let rm1 = self.row_slice(mirror2(yi - 1, self.h));
        let r0 = self.row_slice(y);
        let rp1 = self.row_slice(mirror2(yi + 1, self.h));
        if self.prep.algorithm == DemosaicAlgorithm::Bilinear {
            let mut x = 0usize;
            while x < self.w {
                let n = (self.w - x).min(STREAM_TILE_PX);
                let dst = &mut tile[..n * 16];
                let (chunks, _) = dst.as_chunks_mut::<16>();
                bilinear_develop_row_pixels(
                    [&rm1[x..x + n + 4], &r0[x..x + n + 4], &rp1[x..x + n + 4]],
                    chunks,
                    row_is_red,
                    even_is_chroma,
                    &self.prep.matrix,
                    self.prep.clamp_output,
                );
                out.extend_from_slice(dst);
                x += n;
            }
            return;
        }
        let rm2 = self.row_slice(mirror2(yi - 2, self.h));
        let rp2 = self.row_slice(mirror2(yi + 2, self.h));
        let mut x = 0usize;
        while x < self.w {
            let n = (self.w - x).min(STREAM_TILE_PX);
            let dst = &mut tile[..n * 16];
            let rows = [
                &rm2[x..x + n + 4],
                &rm1[x..x + n + 4],
                &r0[x..x + n + 4],
                &rp1[x..x + n + 4],
                &rp2[x..x + n + 4],
            ];
            #[cfg(feature = "simd")]
            if self.prep.simd_enabled {
                libimg_simd::bayer_mhc_develop_row_rgba_f32_bytes(
                    rows,
                    dst,
                    to_simd_row_phase(row_is_red, even_is_chroma),
                    self.prep.matrix,
                    self.prep.clamp_output,
                );
                out.extend_from_slice(dst);
                x += n;
                continue;
            }
            let (chunks, _) = dst.as_chunks_mut::<16>();
            mhc_develop_row_dispatch(
                rows,
                chunks,
                row_is_red,
                even_is_chroma,
                &self.prep.matrix,
                self.prep.clamp_output,
            );
            out.extend_from_slice(dst);
            x += n;
        }
    }
}

/// Row-streaming Bayer developer emitting native-endian linear `RGBA_F32` bytes using only a
/// 3- or 5-row padded `f32` ring buffer plus one reusable output row.
pub(crate) struct StreamingBayerDeveloper {
    ring: StreamingBayerRing,
    row_bytes: Vec<u8>,
}

impl StreamingBayerDeveloper {
    pub(crate) fn new(
        w: usize,
        h: usize,
        prep: PreparedBayerDevelop,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let ring = StreamingBayerRing::new(w, h, prep, budget)?;
        let row_bytes = try_alloc_vec_filled(w.min(STREAM_TILE_PX) * 16, 0u8, budget)?;
        Ok(Self { ring, row_bytes })
    }

    #[inline]
    pub(crate) fn push_row(&mut self, src_row: &[u16], out: &mut Vec<u8>) {
        self.ring.push_row_bytes(src_row, &mut self.row_bytes, out);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn write_rgba_ne(dst: &mut [u8; 16], px: [f32; 4]) {
    dst[0..4].copy_from_slice(&px[0].to_ne_bytes());
    dst[4..8].copy_from_slice(&px[1].to_ne_bytes());
    dst[8..12].copy_from_slice(&px[2].to_ne_bytes());
    dst[12..16].copy_from_slice(&px[3].to_ne_bytes());
}

trait RgbaSink {
    fn store(&mut self, px: [f32; 4]);
}

impl RgbaSink for [f32; 4] {
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn store(&mut self, px: [f32; 4]) {
        *self = px;
    }
}

impl RgbaSink for [u8; 16] {
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn store(&mut self, px: [f32; 4]) {
        write_rgba_ne(self, px);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn apply_matrix_clamp<const CLAMP: bool>(r: f32, g: f32, b: f32, m: &[[f32; 3]; 3]) -> [f32; 4] {
    let (mut or, mut og, mut ob) = if r == g && g == b {
        (r, r, r)
    } else {
        (
            m[0][0] * r + m[0][1] * g + m[0][2] * b,
            m[1][0] * r + m[1][1] * g + m[1][2] * b,
            m[2][0] * r + m[2][1] * g + m[2][2] * b,
        )
    };
    if CLAMP {
        or = or.clamp(0.0, 1.0);
        og = og.clamp(0.0, 1.0);
        ob = ob.clamp(0.0, 1.0);
    }
    [or, og, ob, 1.0]
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn mhc_pixel_scalar<const ROW_IS_RED: bool, const IS_CHROMA: bool, const CLAMP: bool>(
    rm2: &[f32],
    rm1: &[f32],
    r0: &[f32],
    rp1: &[f32],
    rp2: &[f32],
    x: usize,
    m: &[[f32; 3]; 3],
) -> [f32; 4] {
    let c = r0[x + 2];
    let hm2 = r0[x];
    let hm1 = r0[x + 1];
    let hp1 = r0[x + 3];
    let hp2 = r0[x + 4];
    let vm2 = rm2[x + 2];
    let vm1 = rm1[x + 2];
    let vp1 = rp1[x + 2];
    let vp2 = rp2[x + 2];
    let d_ul = rm1[x + 1];
    let d_ur = rm1[x + 3];
    let d_dl = rp1[x + 1];
    let d_dr = rp1[x + 3];
    let h_avg = 0.5 * (hm1 + hp1);
    let v_avg = 0.5 * (vm1 + vp1);
    let (r, g, b) = if IS_CHROMA {
        let g_bilin = 0.5 * (h_avg + v_avg);
        let lap = (c - hm2) + (c - hp2) + (c - vm2) + (c - vp2);
        let g = g_bilin + 0.125 * lap;
        let opp_bilin = 0.5 * (0.5 * (d_ul + d_ur) + 0.5 * (d_dl + d_dr));
        let opp = opp_bilin + 0.1875 * lap;
        if ROW_IS_RED { (c, g, opp) } else { (opp, g, c) }
    } else {
        let diag_diff = (c - d_ul) + (c - d_ur) + (c - d_dl) + (c - d_dr);
        let h_diff = (c - hm2) + (c - hp2);
        let v_diff = (c - vm2) + (c - vp2);
        let same = h_avg + 0.125 * (h_diff + diag_diff - 0.5 * v_diff);
        let opp = v_avg + 0.125 * (v_diff + diag_diff - 0.5 * h_diff);
        if ROW_IS_RED {
            (same, c, opp)
        } else {
            (opp, c, same)
        }
    };
    apply_matrix_clamp::<CLAMP>(r, g, b, m)
}

fn mhc_develop_row_core<
    S: RgbaSink,
    const ROW_IS_RED: bool,
    const EVEN_IS_CHROMA: bool,
    const CLAMP: bool,
>(
    rows: [&[f32]; 5],
    dst: &mut [S],
    m: &[[f32; 3]; 3],
) {
    let w = dst.len();
    let rm2 = &rows[0][..w + 4];
    let rm1 = &rows[1][..w + 4];
    let r0 = &rows[2][..w + 4];
    let rp1 = &rows[3][..w + 4];
    let rp2 = &rows[4][..w + 4];
    let (pairs, tail) = dst.as_chunks_mut::<2>();
    for (i, pair) in pairs.iter_mut().enumerate() {
        let x = i * 2;
        if EVEN_IS_CHROMA {
            pair[0].store(mhc_pixel_scalar::<ROW_IS_RED, true, CLAMP>(
                rm2, rm1, r0, rp1, rp2, x, m,
            ));
            pair[1].store(mhc_pixel_scalar::<ROW_IS_RED, false, CLAMP>(
                rm2,
                rm1,
                r0,
                rp1,
                rp2,
                x + 1,
                m,
            ));
        } else {
            pair[0].store(mhc_pixel_scalar::<ROW_IS_RED, false, CLAMP>(
                rm2, rm1, r0, rp1, rp2, x, m,
            ));
            pair[1].store(mhc_pixel_scalar::<ROW_IS_RED, true, CLAMP>(
                rm2,
                rm1,
                r0,
                rp1,
                rp2,
                x + 1,
                m,
            ));
        }
    }
    if let Some(last) = tail.first_mut() {
        let x = pairs.len() * 2;
        last.store(mhc_pixel_scalar::<ROW_IS_RED, EVEN_IS_CHROMA, CLAMP>(
            rm2, rm1, r0, rp1, rp2, x, m,
        ));
    }
}

fn mhc_develop_row_dispatch<S: RgbaSink>(
    rows: [&[f32]; 5],
    dst: &mut [S],
    row_is_red: bool,
    even_is_chroma: bool,
    m: &[[f32; 3]; 3],
    clamp_output: bool,
) {
    match (row_is_red, even_is_chroma, clamp_output) {
        (true, true, true) => mhc_develop_row_core::<S, true, true, true>(rows, dst, m),
        (true, true, false) => mhc_develop_row_core::<S, true, true, false>(rows, dst, m),
        (true, false, true) => mhc_develop_row_core::<S, true, false, true>(rows, dst, m),
        (true, false, false) => mhc_develop_row_core::<S, true, false, false>(rows, dst, m),
        (false, true, true) => mhc_develop_row_core::<S, false, true, true>(rows, dst, m),
        (false, true, false) => mhc_develop_row_core::<S, false, true, false>(rows, dst, m),
        (false, false, true) => mhc_develop_row_core::<S, false, false, true>(rows, dst, m),
        (false, false, false) => mhc_develop_row_core::<S, false, false, false>(rows, dst, m),
    }
}

fn bilinear_develop_row_pixels<S: RgbaSink>(
    rows: [&[f32]; 3],
    dst: &mut [S],
    row_is_red: bool,
    even_is_chroma: bool,
    m: &[[f32; 3]; 3],
    clamp_output: bool,
) {
    let w = dst.len();
    let rm1 = &rows[0][..w + 4];
    let r0 = &rows[1][..w + 4];
    let rp1 = &rows[2][..w + 4];
    for (x, slot) in dst.iter_mut().enumerate() {
        let c = r0[x + 2];
        let h_avg = 0.5 * (r0[x + 1] + r0[x + 3]);
        let v_avg = 0.5 * (rm1[x + 2] + rp1[x + 2]);
        let is_chroma = even_is_chroma ^ ((x & 1) != 0);
        let (r, g, b) = if is_chroma {
            let g = 0.5 * (h_avg + v_avg);
            let opp = 0.5 * (0.5 * (rm1[x + 1] + rm1[x + 3]) + 0.5 * (rp1[x + 1] + rp1[x + 3]));
            if row_is_red { (c, g, opp) } else { (opp, g, c) }
        } else if row_is_red {
            (h_avg, c, v_avg)
        } else {
            (v_avg, c, h_avg)
        };
        let px = if clamp_output {
            apply_matrix_clamp::<true>(r, g, b, m)
        } else {
            apply_matrix_clamp::<false>(r, g, b, m)
        };
        slot.store(px);
    }
}

#[inline]
fn mirror2(idx: isize, len: usize) -> usize {
    debug_assert!(len >= 2);
    if idx < 0 {
        (idx + 2) as usize
    } else if idx >= len as isize {
        (idx - 2) as usize
    } else {
        idx as usize
    }
}

fn demosaic_normalized_plane(
    plane: &[f32],
    dims: (usize, usize),
    pattern: CfaPattern,
    algorithm: DemosaicAlgorithm,
    simd_enabled: bool,
    budget: &ResourceBudget,
    out: &mut [[f32; 4]],
) -> ImgResult<()> {
    let (w, h) = dims;
    algorithm.validate_for_pattern(pattern)?;
    validate_bayer_pattern(pattern)?;

    if w == 1 && h == 1 {
        let v = plane[0];
        out[0] = [v, v, v, 1.0];
        return Ok(());
    }

    if w == 1 || h == 1 {
        for y in 0..h {
            for x in 0..w {
                let ch = bayer_channel_at(pattern, x as u32, y as u32)?;
                let center = plane[y * w + x];
                let neighbor = if w == 1 {
                    let ym = if y == 0 { 1 } else { y - 1 };
                    let yp = if y + 1 >= h { y - 1 } else { y + 1 };
                    0.5 * (plane[ym] + plane[yp])
                } else {
                    let xm = if x == 0 { 1 } else { x - 1 };
                    let xp = if x + 1 >= w { x - 1 } else { x + 1 };
                    0.5 * (plane[xm] + plane[xp])
                };
                let (r, g, b) = match ch {
                    CfaChannel::Red => (center, neighbor, neighbor),
                    CfaChannel::Blue => (neighbor, neighbor, center),
                    CfaChannel::GreenOnRedRow => {
                        if w == 1 {
                            (center, center, neighbor)
                        } else {
                            (neighbor, center, center)
                        }
                    }
                    CfaChannel::GreenOnBlueRow => {
                        if w == 1 {
                            (neighbor, center, center)
                        } else {
                            (center, center, neighbor)
                        }
                    }
                };
                out[y * w + x] = [r, g, b, 1.0];
            }
        }
        return Ok(());
    }

    match algorithm {
        DemosaicAlgorithm::Rcd => {
            return demosaic_rcd(plane, (w, h), pattern, simd_enabled, budget, out);
        }
        DemosaicAlgorithm::Amaze => {
            return demosaic_amaze(plane, (w, h), pattern, simd_enabled, false, budget, out);
        }
        DemosaicAlgorithm::DualRcdAmaze => {
            demosaic_rcd(plane, (w, h), pattern, simd_enabled, budget, out)?;
            return demosaic_amaze(plane, (w, h), pattern, simd_enabled, true, budget, out);
        }
        _ => {}
    }

    let tap = |cx: usize, cy: usize, dx: isize, dy: isize| -> f32 {
        let sx = mirror2(cx as isize + dx, w);
        let sy = mirror2(cy as isize + dy, h);
        plane[sy * w + sx]
    };

    for y in 0..h {
        for x in 0..w {
            let ch = bayer_channel_at(pattern, x as u32, y as u32)?;
            let c = plane[y * w + x];
            let rgb = match algorithm {
                DemosaicAlgorithm::Bilinear => match ch {
                    CfaChannel::Red => {
                        let g = 0.5
                            * (0.5 * (tap(x, y, -1, 0) + tap(x, y, 1, 0))
                                + 0.5 * (tap(x, y, 0, -1) + tap(x, y, 0, 1)));
                        let b = 0.5
                            * (0.5 * (tap(x, y, -1, -1) + tap(x, y, 1, -1))
                                + 0.5 * (tap(x, y, -1, 1) + tap(x, y, 1, 1)));
                        [c, g, b]
                    }
                    CfaChannel::Blue => {
                        let g = 0.5
                            * (0.5 * (tap(x, y, -1, 0) + tap(x, y, 1, 0))
                                + 0.5 * (tap(x, y, 0, -1) + tap(x, y, 0, 1)));
                        let r = 0.5
                            * (0.5 * (tap(x, y, -1, -1) + tap(x, y, 1, -1))
                                + 0.5 * (tap(x, y, -1, 1) + tap(x, y, 1, 1)));
                        [r, g, c]
                    }
                    CfaChannel::GreenOnRedRow => {
                        let r = 0.5 * (tap(x, y, -1, 0) + tap(x, y, 1, 0));
                        let b = 0.5 * (tap(x, y, 0, -1) + tap(x, y, 0, 1));
                        [r, c, b]
                    }
                    CfaChannel::GreenOnBlueRow => {
                        let r = 0.5 * (tap(x, y, 0, -1) + tap(x, y, 0, 1));
                        let b = 0.5 * (tap(x, y, -1, 0) + tap(x, y, 1, 0));
                        [r, c, b]
                    }
                },
                DemosaicAlgorithm::MalvarHeCutler => match ch {
                    CfaChannel::Red => {
                        let g_bilin = 0.5
                            * (0.5 * (tap(x, y, -1, 0) + tap(x, y, 1, 0))
                                + 0.5 * (tap(x, y, 0, -1) + tap(x, y, 0, 1)));
                        let lap = (c - tap(x, y, -2, 0))
                            + (c - tap(x, y, 2, 0))
                            + (c - tap(x, y, 0, -2))
                            + (c - tap(x, y, 0, 2));
                        let g = g_bilin + 0.125 * lap;
                        let b_bilin = 0.5
                            * (0.5 * (tap(x, y, -1, -1) + tap(x, y, 1, -1))
                                + 0.5 * (tap(x, y, -1, 1) + tap(x, y, 1, 1)));
                        let b = b_bilin + 0.1875 * lap;
                        [c, g, b]
                    }
                    CfaChannel::Blue => {
                        let g_bilin = 0.5
                            * (0.5 * (tap(x, y, -1, 0) + tap(x, y, 1, 0))
                                + 0.5 * (tap(x, y, 0, -1) + tap(x, y, 0, 1)));
                        let lap = (c - tap(x, y, -2, 0))
                            + (c - tap(x, y, 2, 0))
                            + (c - tap(x, y, 0, -2))
                            + (c - tap(x, y, 0, 2));
                        let g = g_bilin + 0.125 * lap;
                        let r_bilin = 0.5
                            * (0.5 * (tap(x, y, -1, -1) + tap(x, y, 1, -1))
                                + 0.5 * (tap(x, y, -1, 1) + tap(x, y, 1, 1)));
                        let r = r_bilin + 0.1875 * lap;
                        [r, g, c]
                    }
                    CfaChannel::GreenOnRedRow => {
                        let diag_diff = (c - tap(x, y, -1, -1))
                            + (c - tap(x, y, 1, -1))
                            + (c - tap(x, y, -1, 1))
                            + (c - tap(x, y, 1, 1));
                        let h_diff = (c - tap(x, y, -2, 0)) + (c - tap(x, y, 2, 0));
                        let v_diff = (c - tap(x, y, 0, -2)) + (c - tap(x, y, 0, 2));
                        let r = 0.5 * (tap(x, y, -1, 0) + tap(x, y, 1, 0))
                            + 0.125 * (h_diff + diag_diff - 0.5 * v_diff);
                        let b = 0.5 * (tap(x, y, 0, -1) + tap(x, y, 0, 1))
                            + 0.125 * (v_diff + diag_diff - 0.5 * h_diff);
                        [r, c, b]
                    }
                    CfaChannel::GreenOnBlueRow => {
                        let diag_diff = (c - tap(x, y, -1, -1))
                            + (c - tap(x, y, 1, -1))
                            + (c - tap(x, y, -1, 1))
                            + (c - tap(x, y, 1, 1));
                        let h_diff = (c - tap(x, y, -2, 0)) + (c - tap(x, y, 2, 0));
                        let v_diff = (c - tap(x, y, 0, -2)) + (c - tap(x, y, 0, 2));
                        let r = 0.5 * (tap(x, y, 0, -1) + tap(x, y, 0, 1))
                            + 0.125 * (v_diff + diag_diff - 0.5 * h_diff);
                        let b = 0.5 * (tap(x, y, -1, 0) + tap(x, y, 1, 0))
                            + 0.125 * (h_diff + diag_diff - 0.5 * v_diff);
                        [r, c, b]
                    }
                },
                DemosaicAlgorithm::Rcd
                | DemosaicAlgorithm::Amaze
                | DemosaicAlgorithm::DualRcdAmaze
                | DemosaicAlgorithm::XTransBilinear
                | DemosaicAlgorithm::XTransDirectional
                | DemosaicAlgorithm::XTransMarkesteijn => {
                    return Err(ImgError::unsupported(
                        format!(
                            "demosaic algorithm {algorithm:?} is incompatible with CFA pattern {pattern:?}"
                        ),
                        None,
                    ));
                }
            };
            out[y * w + x] = [rgb[0], rgb[1], rgb[2], 1.0];
        }
    }
    Ok(())
}

/// Parity-preserving reflection into `0..len` for arbitrary offsets (`len >= 2`).
///
/// Both `-idx` and `2 * (len - 1) - idx` preserve `idx mod 2`, so every reflected
/// tap stays on the same 2×2 Bayer CFA channel.
#[inline]
fn mirror_bayer(mut idx: isize, len: usize) -> usize {
    debug_assert!(len >= 2);
    let last = (len - 1) as isize;
    while idx < 0 || idx > last {
        if idx < 0 {
            idx = -idx;
        } else {
            idx = 2 * last - idx;
        }
    }
    idx as usize
}

#[inline]
fn safe_disc(a: f64, b: f64) -> f64 {
    const EPS_SQ: f64 = 1e-12;
    let sum = a + b;
    if !sum.is_finite() || sum <= EPS_SQ {
        0.5
    } else {
        (a / sum).clamp(0.0, 1.0)
    }
}

#[inline]
fn lerp_exact(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
fn rcd_green_ratio_est(g_n: f64, c: f64, c_2: f64) -> f64 {
    const EPS: f64 = 1e-5;
    if c == c_2 {
        g_n
    } else {
        let ratio = (2.0 * (c + EPS)) / (c + c_2 + 2.0 * EPS);
        g_n * ratio
    }
}

/// Scale-invariant bounded color-ratio chroma estimate from a neighbor `(c_n, g_n)` to `g_c`.
///
/// Preserves exact flat colors (`g_c == g_n`) and proportional linear ramps while capping
/// division blow-up when `g_n` approaches zero next to a bright green region.
#[inline]
fn rcd_chroma_est(c_n: f64, g_n: f64, g_c: f64) -> f64 {
    const EPS: f64 = 1e-5;
    if g_c == g_n {
        return c_n;
    }
    let ratio = c_n * (g_c + EPS) / (g_n + EPS);
    let cap = c_n + 2.0 * (g_c - g_n).max(0.0);
    if ratio.is_finite() {
        ratio.clamp(0.0, cap)
    } else {
        cap
    }
}

#[inline]
fn clamp_finite_f32(v: f64) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, f64::from(f32::MAX)) as f32
    } else {
        0.0
    }
}

/// Clean-room Ratio Corrected Demosaicing (RCD) for 2×2 Bayer planes (`w >= 2, h >= 2`).
///
/// 1. Compute V/H directional discrimination `vh_dir` (`0` = interpolate vertically,
///    `1` = interpolate horizontally) from same-color gradients/Laplacians plus a symmetric
///    cross-color tie-breaker for 1-pixel achromatic gratings.
/// 2. Reconstruct the full green plane in `out[*][1]` using one-sided cardinal gradient
///    weights and bounded `2 * C(0) / (C(0) + C(±2))` color-ratio correction.
/// 3. Reconstruct R at B and B at R along P (`NW-SE`) and Q (`NE-SW`) diagonals using
///    the complete green plane and bounded color-ratio correction.
/// 4. Reconstruct R and B at G sites from the four populated cardinal R/B neighbors.
fn bayer_row_chroma_phase(pattern: CfaPattern, y: usize) -> (bool, usize) {
    // Returns `(row_is_red, chroma_x_parity)` for a validated 2×2 Bayer pattern.
    let odd_y = (y & 1) != 0;
    match pattern {
        CfaPattern::Rggb => (!odd_y, usize::from(odd_y)),
        CfaPattern::Bggr => (odd_y, usize::from(odd_y)),
        CfaPattern::Grbg => (!odd_y, usize::from(!odd_y)),
        CfaPattern::Gbrg => (odd_y, usize::from(!odd_y)),
        _ => (true, 0),
    }
}

fn demosaic_rcd(
    plane: &[f32],
    dims: (usize, usize),
    pattern: CfaPattern,
    simd_enabled: bool,
    budget: &ResourceBudget,
    out: &mut [[f32; 4]],
) -> ImgResult<()> {
    const EPS: f64 = 1e-5;
    let (w, h) = dims;
    let _ = simd_enabled;
    let px = w
        .checked_mul(h)
        .ok_or_else(|| ImgError::overflow("rcd_pixels", None, None))?;
    let tap = |cx: usize, cy: usize, dx: isize, dy: isize| -> f64 {
        let sx = mirror_bayer(cx as isize + dx, w);
        let sy = mirror_bayer(cy as isize + dy, h);
        f64::from(plane[sy * w + sx])
    };

    // Pass 1: directional V/H discrimination map (0.0 = vertical, 1.0 = horizontal).
    let mut vh_dir = try_alloc_vec_filled(px, 0.5f32, budget)?;
    let rcd_vh_px = |x: usize, y: usize| -> f32 {
        let c = f64::from(plane[y * w + x]);
        let n1 = tap(x, y, 0, -1);
        let s1 = tap(x, y, 0, 1);
        let w1 = tap(x, y, -1, 0);
        let e1 = tap(x, y, 1, 0);
        let n2 = tap(x, y, 0, -2);
        let s2 = tap(x, y, 0, 2);
        let w2 = tap(x, y, -2, 0);
        let e2 = tap(x, y, 2, 0);
        let nw = tap(x, y, -1, -1);
        let ne = tap(x, y, 1, -1);
        let sw = tap(x, y, -1, 1);
        let se = tap(x, y, 1, 1);

        let v_diff =
            (n1 - s1).abs() + (2.0 * c - n2 - s2).abs() + 0.5 * ((nw - sw).abs() + (ne - se).abs());
        let h_diff =
            (w1 - e1).abs() + (2.0 * c - w2 - e2).abs() + 0.5 * ((nw - ne).abs() + (sw - se).abs());
        let v_x = (c - 0.5 * (n1 + s1)).abs();
        let h_x = (c - 0.5 * (w1 + e1)).abs();
        let v_tie = (v_x - h_x).max(0.0);
        let h_tie = (h_x - v_x).max(0.0);
        let v_stat = v_diff * v_diff + 0.0625 * v_tie * v_tie;
        let h_stat = h_diff * h_diff + 0.0625 * h_tie * h_tie;
        safe_disc(v_stat, h_stat) as f32
    };
    for y in 0..h {
        if w > 4 {
            let ym2 = mirror_bayer(y as isize - 2, h) * w;
            let ym1 = mirror_bayer(y as isize - 1, h) * w;
            let y0 = y * w;
            let yp1 = mirror_bayer(y as isize + 1, h) * w;
            let yp2 = mirror_bayer(y as isize + 2, h) * w;
            vh_dir[y0] = rcd_vh_px(0, y);
            vh_dir[y0 + 1] = rcd_vh_px(1, y);
            #[cfg(feature = "simd")]
            let did_simd = if simd_enabled {
                libimg_simd::bayer_rcd_vh_dir_row_f32(
                    [
                        &plane[ym2..ym2 + w],
                        &plane[ym1..ym1 + w],
                        &plane[y0..y0 + w],
                        &plane[yp1..yp1 + w],
                        &plane[yp2..yp2 + w],
                    ],
                    &mut vh_dir[y0 + 2..y0 + w - 2],
                );
                true
            } else {
                false
            };
            #[cfg(not(feature = "simd"))]
            let did_simd = false;
            if !did_simd {
                let rm2 = &plane[ym2..ym2 + w];
                let rm1 = &plane[ym1..ym1 + w];
                let r0 = &plane[y0..y0 + w];
                let rp1 = &plane[yp1..yp1 + w];
                let rp2 = &plane[yp2..yp2 + w];
                let dst = &mut vh_dir[y0..y0 + w];
                for x in 2..w - 2 {
                    let c = f64::from(r0[x]);
                    let n1 = f64::from(rm1[x]);
                    let s1 = f64::from(rp1[x]);
                    let w1 = f64::from(r0[x - 1]);
                    let e1 = f64::from(r0[x + 1]);
                    let n2 = f64::from(rm2[x]);
                    let s2 = f64::from(rp2[x]);
                    let w2 = f64::from(r0[x - 2]);
                    let e2 = f64::from(r0[x + 2]);
                    let nw = f64::from(rm1[x - 1]);
                    let ne = f64::from(rm1[x + 1]);
                    let sw = f64::from(rp1[x - 1]);
                    let se = f64::from(rp1[x + 1]);
                    let v_diff = (n1 - s1).abs()
                        + (2.0 * c - n2 - s2).abs()
                        + 0.5 * ((nw - sw).abs() + (ne - se).abs());
                    let h_diff = (w1 - e1).abs()
                        + (2.0 * c - w2 - e2).abs()
                        + 0.5 * ((nw - ne).abs() + (sw - se).abs());
                    let v_x = (c - 0.5 * (n1 + s1)).abs();
                    let h_x = (c - 0.5 * (w1 + e1)).abs();
                    let v_tie = (v_x - h_x).max(0.0);
                    let h_tie = (h_x - v_x).max(0.0);
                    let v_stat = v_diff * v_diff + 0.0625 * v_tie * v_tie;
                    let h_stat = h_diff * h_diff + 0.0625 * h_tie * h_tie;
                    dst[x] = safe_disc(v_stat, h_stat) as f32;
                }
            }
            vh_dir[y0 + w - 2] = rcd_vh_px(w - 2, y);
            vh_dir[y0 + w - 1] = rcd_vh_px(w - 1, y);
        } else {
            for x in 0..w {
                vh_dir[y * w + x] = rcd_vh_px(x, y);
            }
        }
    }

    let tap_vh = |cx: usize, cy: usize, dx: isize, dy: isize| -> f64 {
        let sx = mirror_bayer(cx as isize + dx, w);
        let sy = mirror_bayer(cy as isize + dy, h);
        f64::from(vh_dir[sy * w + sx])
    };

    // Pass 2: seed native channels and interpolate green at R/B sites.
    let rcd_green_px = |x: usize, y: usize, raw: f32| -> f32 {
        let c = f64::from(raw);
        let g_n = tap(x, y, 0, -1);
        let g_s = tap(x, y, 0, 1);
        let g_w = tap(x, y, -1, 0);
        let g_e = tap(x, y, 1, 0);
        let c_n2 = tap(x, y, 0, -2);
        let c_s2 = tap(x, y, 0, 2);
        let c_w2 = tap(x, y, -2, 0);
        let c_e2 = tap(x, y, 2, 0);
        let g_n3 = tap(x, y, 0, -3);
        let g_s3 = tap(x, y, 0, 3);
        let g_w3 = tap(x, y, -3, 0);
        let g_e3 = tap(x, y, 3, 0);

        let ns_mid = 0.5 * (g_n - g_s).abs();
        let we_mid = 0.5 * (g_w - g_e).abs();
        let n_grad = EPS + (c - c_n2).abs() + (g_n - g_n3).abs() + ns_mid;
        let s_grad = EPS + (c - c_s2).abs() + (g_s - g_s3).abs() + ns_mid;
        let w_grad = EPS + (c - c_w2).abs() + (g_w - g_w3).abs() + we_mid;
        let e_grad = EPS + (c - c_e2).abs() + (g_e - g_e3).abs() + we_mid;

        let n_est = rcd_green_ratio_est(g_n, c, c_n2);
        let s_est = rcd_green_ratio_est(g_s, c, c_s2);
        let w_est = rcd_green_ratio_est(g_w, c, c_w2);
        let e_est = rcd_green_ratio_est(g_e, c, c_e2);

        let v_est = lerp_exact(n_est, s_est, safe_disc(n_grad, s_grad));
        let h_est = lerp_exact(w_est, e_est, safe_disc(w_grad, e_grad));

        let vh = 0.5 * f64::from(vh_dir[y * w + x])
            + 0.125
                * (tap_vh(x, y, 0, -1)
                    + tap_vh(x, y, 0, 1)
                    + tap_vh(x, y, -1, 0)
                    + tap_vh(x, y, 1, 0));
        clamp_finite_f32(lerp_exact(v_est, h_est, vh))
    };
    #[cfg(feature = "simd")]
    let mut g_buf = [0.0f32; 256];
    for y in 0..h {
        let (row_is_red, c_par) = bayer_row_chroma_phase(pattern, y);
        let y0 = y * w;
        let g_par = c_par ^ 1;
        let mut gx = g_par;
        while gx < w {
            out[y0 + gx] = [0.0, plane[y0 + gx], 0.0, 1.0];
            gx += 2;
        }
        let mut cx = c_par;
        while cx < w.min(3) {
            let raw = plane[y0 + cx];
            let g = rcd_green_px(cx, y, raw);
            out[y0 + cx] = if row_is_red {
                [raw, g, 0.0, 1.0]
            } else {
                [0.0, g, raw, 1.0]
            };
            cx += 2;
        }
        if w > 6 && cx <= w - 4 {
            let ym3 = mirror_bayer(y as isize - 3, h) * w;
            let ym2 = mirror_bayer(y as isize - 2, h) * w;
            let ym1 = mirror_bayer(y as isize - 1, h) * w;
            let yp1 = mirror_bayer(y as isize + 1, h) * w;
            let yp2 = mirror_bayer(y as isize + 2, h) * w;
            let yp3 = mirror_bayer(y as isize + 3, h) * w;
            #[cfg(feature = "simd")]
            if simd_enabled {
                let mut rem = (w - 4 - cx) / 2 + 1;
                while rem > 0 {
                    let chunk = rem.min(g_buf.len());
                    let r_off = cx - 3;
                    let v_off = cx - 1;
                    libimg_simd::bayer_rcd_green_row_f32(
                        [
                            &plane[ym3 + r_off..ym3 + w],
                            &plane[ym2 + r_off..ym2 + w],
                            &plane[ym1 + r_off..ym1 + w],
                            &plane[y0 + r_off..y0 + w],
                            &plane[yp1 + r_off..yp1 + w],
                            &plane[yp2 + r_off..yp2 + w],
                            &plane[yp3 + r_off..yp3 + w],
                        ],
                        [
                            &vh_dir[ym1 + v_off..ym1 + w],
                            &vh_dir[y0 + v_off..y0 + w],
                            &vh_dir[yp1 + v_off..yp1 + w],
                        ],
                        &mut g_buf[..chunk],
                    );
                    if row_is_red {
                        for &g in &g_buf[..chunk] {
                            out[y0 + cx] = [plane[y0 + cx], g, 0.0, 1.0];
                            cx += 2;
                        }
                    } else {
                        for &g in &g_buf[..chunk] {
                            out[y0 + cx] = [0.0, g, plane[y0 + cx], 1.0];
                            cx += 2;
                        }
                    }
                    rem -= chunk;
                }
            }
            let rm3 = &plane[ym3..ym3 + w];
            let rm2 = &plane[ym2..ym2 + w];
            let rm1 = &plane[ym1..ym1 + w];
            let r0 = &plane[y0..y0 + w];
            let rp1 = &plane[yp1..yp1 + w];
            let rp2 = &plane[yp2..yp2 + w];
            let rp3 = &plane[yp3..yp3 + w];
            let vm1 = &vh_dir[ym1..ym1 + w];
            let v0 = &vh_dir[y0..y0 + w];
            let vp1 = &vh_dir[yp1..yp1 + w];
            while cx <= w - 4 {
                let raw = r0[cx];
                let c = f64::from(raw);
                let g_n = f64::from(rm1[cx]);
                let g_s = f64::from(rp1[cx]);
                let g_w = f64::from(r0[cx - 1]);
                let g_e = f64::from(r0[cx + 1]);
                let c_n2 = f64::from(rm2[cx]);
                let c_s2 = f64::from(rp2[cx]);
                let c_w2 = f64::from(r0[cx - 2]);
                let c_e2 = f64::from(r0[cx + 2]);
                let g_n3 = f64::from(rm3[cx]);
                let g_s3 = f64::from(rp3[cx]);
                let g_w3 = f64::from(r0[cx - 3]);
                let g_e3 = f64::from(r0[cx + 3]);
                let ns_mid = 0.5 * (g_n - g_s).abs();
                let we_mid = 0.5 * (g_w - g_e).abs();
                let n_grad = EPS + (c - c_n2).abs() + (g_n - g_n3).abs() + ns_mid;
                let s_grad = EPS + (c - c_s2).abs() + (g_s - g_s3).abs() + ns_mid;
                let w_grad = EPS + (c - c_w2).abs() + (g_w - g_w3).abs() + we_mid;
                let e_grad = EPS + (c - c_e2).abs() + (g_e - g_e3).abs() + we_mid;
                let v_est = lerp_exact(
                    rcd_green_ratio_est(g_n, c, c_n2),
                    rcd_green_ratio_est(g_s, c, c_s2),
                    safe_disc(n_grad, s_grad),
                );
                let h_est = lerp_exact(
                    rcd_green_ratio_est(g_w, c, c_w2),
                    rcd_green_ratio_est(g_e, c, c_e2),
                    safe_disc(w_grad, e_grad),
                );
                let vh = 0.5 * f64::from(v0[cx])
                    + 0.125
                        * (f64::from(vm1[cx])
                            + f64::from(vp1[cx])
                            + f64::from(v0[cx - 1])
                            + f64::from(v0[cx + 1]));
                let g = clamp_finite_f32(lerp_exact(v_est, h_est, vh));
                out[y0 + cx] = if row_is_red {
                    [raw, g, 0.0, 1.0]
                } else {
                    [0.0, g, raw, 1.0]
                };
                cx += 2;
            }
        }
        while cx < w {
            let raw = plane[y0 + cx];
            let g = rcd_green_px(cx, y, raw);
            out[y0 + cx] = if row_is_red {
                [raw, g, 0.0, 1.0]
            } else {
                [0.0, g, raw, 1.0]
            };
            cx += 2;
        }
    }
    drop(vh_dir);

    // Pass 3: interpolate B at R sites and R at B sites along P (NW-SE) / Q (NE-SW) diagonals.
    for y in 0..h {
        let (row_is_red, c_par) = bayer_row_chroma_phase(pattern, y);
        let target = if row_is_red { 2usize } else { 0usize };
        let ym2 = mirror_bayer(y as isize - 2, h) * w;
        let ym1 = mirror_bayer(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp1 = mirror_bayer(y as isize + 1, h) * w;
        let yp2 = mirror_bayer(y as isize + 2, h) * w;
        let mut x = c_par;
        while x < w {
            let (xm2, xm1, xp1, xp2) = if x >= 2 && x + 2 < w {
                (x - 2, x - 1, x + 1, x + 2)
            } else {
                (
                    mirror_bayer(x as isize - 2, w),
                    mirror_bayer(x as isize - 1, w),
                    mirror_bayer(x as isize + 1, w),
                    mirror_bayer(x as isize + 2, w),
                )
            };
            let idx = y0 + x;
            let g_c = f64::from(out[idx][1]);
            let (c_nw, g_nw) = (f64::from(plane[ym1 + xm1]), f64::from(out[ym1 + xm1][1]));
            let (c_se, g_se) = (f64::from(plane[yp1 + xp1]), f64::from(out[yp1 + xp1][1]));
            let (c_ne, g_ne) = (f64::from(plane[ym1 + xp1]), f64::from(out[ym1 + xp1][1]));
            let (c_sw, g_sw) = (f64::from(plane[yp1 + xm1]), f64::from(out[yp1 + xm1][1]));

            let p_mid = 0.5 * (c_nw - c_se).abs();
            let q_mid = 0.5 * (c_ne - c_sw).abs();
            let nw_grad =
                EPS + (g_c - g_nw).abs() + (g_nw - f64::from(out[ym2 + xm2][1])).abs() + p_mid;
            let se_grad =
                EPS + (g_c - g_se).abs() + (g_se - f64::from(out[yp2 + xp2][1])).abs() + p_mid;
            let ne_grad =
                EPS + (g_c - g_ne).abs() + (g_ne - f64::from(out[ym2 + xp2][1])).abs() + q_mid;
            let sw_grad =
                EPS + (g_c - g_sw).abs() + (g_sw - f64::from(out[yp2 + xm2][1])).abs() + q_mid;

            let p_diff =
                (g_nw - g_se).abs() + (c_nw - c_se).abs() + (2.0 * g_c - g_nw - g_se).abs();
            let q_diff =
                (g_ne - g_sw).abs() + (c_ne - c_sw).abs() + (2.0 * g_c - g_ne - g_sw).abs();
            let pq = safe_disc(p_diff * p_diff, q_diff * q_diff);

            let p_est = lerp_exact(
                rcd_chroma_est(c_nw, g_nw, g_c),
                rcd_chroma_est(c_se, g_se, g_c),
                safe_disc(nw_grad, se_grad),
            );
            let q_est = lerp_exact(
                rcd_chroma_est(c_ne, g_ne, g_c),
                rcd_chroma_est(c_sw, g_sw, g_c),
                safe_disc(ne_grad, sw_grad),
            );
            out[idx][target] = clamp_finite_f32(lerp_exact(p_est, q_est, pq));
            x += 2;
        }
    }

    // Pass 4: interpolate R and B at G sites from the four populated cardinal R/B neighbors.
    // All four cardinal neighbors have opposite (x + y) parity, so reads and writes are disjoint.
    for y in 0..h {
        let (_, c_par) = bayer_row_chroma_phase(pattern, y);
        let ym1 = mirror_bayer(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp1 = mirror_bayer(y as isize + 1, h) * w;
        let mut x = c_par ^ 1;
        while x < w {
            let idx = y0 + x;
            let in_idx = ym1 + x;
            let is_idx = yp1 + x;
            let iw_idx = y0 + if x > 0 { x - 1 } else { 1 };
            let ie_idx = y0 + if x + 1 < w { x + 1 } else { w - 2 };

            let g_c = f64::from(out[idx][1]);
            let g_n = f64::from(out[in_idx][1]);
            let g_s = f64::from(out[is_idx][1]);
            let g_w = f64::from(out[iw_idx][1]);
            let g_e = f64::from(out[ie_idx][1]);

            let ns_g = (g_n - g_s).abs();
            let we_g = (g_w - g_e).abs();
            let n_grad = EPS + (g_c - g_n).abs() + 0.5 * ns_g;
            let s_grad = EPS + (g_c - g_s).abs() + 0.5 * ns_g;
            let w_grad = EPS + (g_c - g_w).abs() + 0.5 * we_g;
            let e_grad = EPS + (g_c - g_e).abs() + 0.5 * we_g;
            let v_t = safe_disc(n_grad, s_grad);
            let h_t = safe_disc(w_grad, e_grad);
            let v_g_diff = ns_g + (2.0 * g_c - g_n - g_s).abs();
            let h_g_diff = we_g + (2.0 * g_c - g_w - g_e).abs();

            for target in [0usize, 2usize] {
                let c_n = f64::from(out[in_idx][target]);
                let c_s = f64::from(out[is_idx][target]);
                let c_w = f64::from(out[iw_idx][target]);
                let c_e = f64::from(out[ie_idx][target]);
                let v_diff = v_g_diff + (c_n - c_s).abs();
                let h_diff = h_g_diff + (c_w - c_e).abs();
                let vh = safe_disc(v_diff * v_diff, h_diff * h_diff);
                let v_est = lerp_exact(
                    rcd_chroma_est(c_n, g_n, g_c),
                    rcd_chroma_est(c_s, g_s, g_c),
                    v_t,
                );
                let h_est = lerp_exact(
                    rcd_chroma_est(c_w, g_w, g_c),
                    rcd_chroma_est(c_e, g_e, g_c),
                    h_t,
                );
                out[idx][target] = clamp_finite_f32(lerp_exact(v_est, h_est, vh));
            }
            x += 2;
        }
    }
    Ok(())
}

const AMAZE_INNER: usize = 108;
const AMAZE_HALO: usize = 10;
const AMAZE_PLANES: usize = 12;
const DEMOSAIC_MAX_SAMPLE: f32 = 1.0e12;

#[inline]
const fn amaze_tile_scratch_bytes(w: usize, h: usize) -> u64 {
    let iw = if w < AMAZE_INNER { w } else { AMAZE_INNER };
    let ih = if h < AMAZE_INNER { h } else { AMAZE_INNER };
    let tw = (iw + 2 * AMAZE_HALO) as u64;
    let th = (ih + 2 * AMAZE_HALO) as u64;
    tw * th * (AMAZE_PLANES as u64) * 4
}

#[inline]
fn sanitize_demosaic_f32(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, DEMOSAIC_MAX_SAMPLE)
    } else {
        0.0
    }
}

#[inline]
fn safe_disc_f32(a: f32, b: f32) -> f32 {
    let sum = a + b;
    if sum > 1.0e-12 && sum <= f32::MAX {
        (a / sum).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

#[inline]
fn sum3x3_weighted(buf: &[f32], idx: usize, stride: usize) -> f32 {
    let u = idx - stride;
    let d = idx + stride;
    2.0 * buf[idx]
        + (buf[idx - 1] + buf[idx + 1] + buf[u] + buf[d])
        + 0.5 * (buf[u - 1] + buf[u + 1] + buf[d - 1] + buf[d + 1])
}

#[inline]
fn amaze_hv_row_scalar(
    rows: [&[f32]; 7],
    first_is_chroma: bool,
    cd_h: &mut [f32],
    cd_v: &mut [f32],
    dh: &mut [f32],
    dv: &mut [f32],
) {
    const EPS: f32 = 1.0e-5;
    let [rm3, rm2, rm1, r0, rp1, rp2, rp3] = rows;
    let mut sign = if first_is_chroma { 1.0f32 } else { -1.0f32 };
    for i in 0..cd_h.len() {
        let x = i + 3;
        let c = r0[x];
        let (w3, w2, w1, e1, e2, e3) = (
            r0[x - 3],
            r0[x - 2],
            r0[x - 1],
            r0[x + 1],
            r0[x + 2],
            r0[x + 3],
        );
        let (n3, n2, n1, s1, s2, s3) = (rm3[x], rm2[x], rm1[x], rp1[x], rp2[x], rp3[x]);
        let we_abs = (w1 - e1).abs();
        let we_mid = 0.5 * we_abs;
        let gw = EPS + (c - w2).abs() + (w1 - w3).abs() + we_mid;
        let ge = EPS + (c - e2).abs() + (e1 - e3).abs() + we_mid;
        let t_h = safe_disc_f32(gw, ge);
        let est_w = w1 + 0.5 * (c - w2);
        let est_e = e1 + 0.5 * (c - e2);
        let ha_h = est_w + (est_e - est_w) * t_h;
        cd_h[i] = sign * (ha_h - c);
        dh[i] = we_abs + (c - 0.5 * (w2 + e2)).abs();

        let ns_abs = (n1 - s1).abs();
        let ns_mid = 0.5 * ns_abs;
        let gn = EPS + (c - n2).abs() + (n1 - n3).abs() + ns_mid;
        let gs = EPS + (c - s2).abs() + (s1 - s3).abs() + ns_mid;
        let t_v = safe_disc_f32(gn, gs);
        let est_n = n1 + 0.5 * (c - n2);
        let est_s = s1 + 0.5 * (c - s2);
        let ha_v = est_n + (est_s - est_n) * t_v;
        cd_v[i] = sign * (ha_v - c);
        dv[i] = ns_abs + (c - 0.5 * (n2 + s2)).abs();
        sign = -sign;
    }
}

#[inline]
fn amaze_var_row_scalar(
    cd_h_row: &[f32],
    cd_v_rows: [&[f32]; 5],
    eh: &mut [f32],
    ev: &mut [f32],
    mu_h: &mut [f32],
    mu_v: &mut [f32],
) {
    let [vm2, vm1, v0, vp1, vp2] = cd_v_rows;
    for i in 0..eh.len() {
        let (hm2, hm1, h0, hp1, hp2) = (
            cd_h_row[i],
            cd_h_row[i + 1],
            cd_h_row[i + 2],
            cd_h_row[i + 3],
            cd_h_row[i + 4],
        );
        mu_h[i] = 0.0625 * (hm2 + hp2) + 0.25 * (hm1 + hp1) + 0.375 * h0;
        eh[i] = (h0 - hm1).abs() + (h0 - hp1).abs() + 0.5 * ((hm1 - hm2).abs() + (hp1 - hp2).abs());
        let (a, b, c, d, e) = (vm2[i], vm1[i], v0[i], vp1[i], vp2[i]);
        mu_v[i] = 0.0625 * (a + e) + 0.25 * (b + d) + 0.375 * c;
        ev[i] = (c - b).abs() + (c - d).abs() + 0.5 * ((b - a).abs() + (d - e).abs());
    }
}

#[inline]
fn amaze_lmmse_1d(cd_m: f32, cd_0: f32, cd_p: f32, mu_m: f32, mu_0: f32, mu_p: f32) -> (f32, f32) {
    let dm = mu_m - mu_0;
    let dp = mu_p - mu_0;
    let dmp = mu_p - mu_m;
    let sig = dm * dm + dp * dp + 0.5 * (dmp * dmp);
    let em = cd_m - mu_m;
    let e0 = cd_0 - mu_0;
    let ep = cd_p - mu_p;
    let err = em * em + e0 * e0 + ep * ep;
    let den = err + sig + 1.0e-8;
    let k = if den.is_finite() && den > 0.0 {
        (err / den).clamp(0.0, 1.0)
    } else {
        0.5
    };
    (cd_0 + k * (mu_0 - cd_0), k)
}

#[inline]
fn amaze_write_pixel(
    slot: &mut [f32; 4],
    amaze: [f32; 3],
    blend_with_rcd: bool,
    g_taps: [f32; 5],
    nyq: f32,
) {
    if !blend_with_rcd {
        *slot = [amaze[0], amaze[1], amaze[2], 1.0];
        return;
    }
    let [gc, gw, ge, gn, gs] = g_taps;
    let inv = 1.0 / (gc + 0.25);
    let grad = ((ge - gw).abs() + (gs - gn).abs()) * inv;
    let hf = ((2.0 * gc - gw - ge).abs() + (2.0 * gc - gn - gs).abs()) * inv;
    let edge_score = (grad - 0.5 * hf).max(0.0);
    let t = ((edge_score - 0.12) / (0.55 - 0.12)).clamp(0.0, 1.0);
    let rcd_w = (t * t * (3.0 - 2.0 * t)) * (1.0 - 0.85 * nyq.clamp(0.0, 1.0));
    let rcd = *slot;
    let mix = |a: f32, r: f32| {
        let rs = if r.is_finite() { r.max(0.0) } else { a };
        let v = a + (rs - a) * rcd_w;
        if v.is_finite() { v.max(0.0) } else { 0.0 }
    };
    *slot = [
        mix(amaze[0], rcd[0]),
        mix(amaze[1], rcd[1]),
        mix(amaze[2], rcd[2]),
        1.0,
    ];
}

/// Clean-room tiled AMaZE (and `DualRcdAmaze` when `blend_with_rcd` is `true`)
/// for 2×2 Bayer planes (`w >= 2, h >= 2`).
///
/// Uses an even `108×108` inner tile with an even `10`-pixel parity-preserving
/// reflected halo so every pass stays strictly inside the preceding pass's valid
/// region (zero tile seams) and fits inside a single bounded `<= 768 KiB` L2 buffer.
fn demosaic_amaze(
    plane: &[f32],
    dims: (usize, usize),
    pattern: CfaPattern,
    simd_enabled: bool,
    blend_with_rcd: bool,
    budget: &ResourceBudget,
    out: &mut [[f32; 4]],
) -> ImgResult<()> {
    const EPS: f32 = 1.0e-5;
    let (w, h) = dims;
    let _ = simd_enabled;
    let max_tw = w.min(AMAZE_INNER) + 2 * AMAZE_HALO;
    let max_th = h.min(AMAZE_INNER) + 2 * AMAZE_HALO;
    let cap = max_tw * max_th;
    let tile_bytes = (cap as u64) * (AMAZE_PLANES as u64) * 4;
    let live = (plane.len() as u64)
        .checked_mul(20)
        .and_then(|b| b.checked_add(tile_bytes))
        .ok_or_else(|| ImgError::overflow("amaze_live_bytes", None, None))?;
    budget.check_alloc_bytes(live)?;

    let mut cfa = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut cd_h = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut cd_v = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut dh = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut dv = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut eh = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut ev = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut mu_h = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut mu_v = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut g = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut cd = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut nyq = try_alloc_vec_filled(cap, 0.0f32, budget)?;

    let mut ty0 = 0usize;
    while ty0 < h {
        let ih = (h - ty0).min(AMAZE_INNER);
        let th = ih + 2 * AMAZE_HALO;
        let mut tx0 = 0usize;
        while tx0 < w {
            let iw = (w - tx0).min(AMAZE_INNER);
            let tw = iw + 2 * AMAZE_HALO;

            // Load parity-preserving reflected, sanitized CFA tile.
            let x_interior = tx0 >= AMAZE_HALO && tx0 + iw + AMAZE_HALO <= w;
            for ly in 0..th {
                let sy = mirror_bayer(ty0 as isize + ly as isize - AMAZE_HALO as isize, h);
                let src_row = &plane[sy * w..sy * w + w];
                let dst_row = &mut cfa[ly * tw..ly * tw + tw];
                if x_interior {
                    let sx0 = tx0 - AMAZE_HALO;
                    for (d, &s) in dst_row.iter_mut().zip(&src_row[sx0..sx0 + tw]) {
                        *d = sanitize_demosaic_f32(s);
                    }
                } else {
                    for (lx, d) in dst_row.iter_mut().enumerate() {
                        let sx = mirror_bayer(tx0 as isize + lx as isize - AMAZE_HALO as isize, w);
                        *d = sanitize_demosaic_f32(src_row[sx]);
                    }
                }
            }

            // Pass 1: directional H/V Hamilton-Adams color differences (valid 3..t-3).
            for ly in 3..th - 3 {
                let (_, c_par) = bayer_row_chroma_phase(pattern, ly);
                let first_is_chroma = (3 & 1) == c_par;
                let r7 = [
                    &cfa[(ly - 3) * tw..(ly - 2) * tw],
                    &cfa[(ly - 2) * tw..(ly - 1) * tw],
                    &cfa[(ly - 1) * tw..ly * tw],
                    &cfa[ly * tw..(ly + 1) * tw],
                    &cfa[(ly + 1) * tw..(ly + 2) * tw],
                    &cfa[(ly + 2) * tw..(ly + 3) * tw],
                    &cfa[(ly + 3) * tw..(ly + 4) * tw],
                ];
                let lo = ly * tw + 3;
                let hi = ly * tw + tw - 3;
                #[cfg(feature = "simd")]
                if simd_enabled {
                    libimg_simd::bayer_amaze_hv_row_f32(
                        r7,
                        first_is_chroma,
                        &mut cd_h[lo..hi],
                        &mut cd_v[lo..hi],
                        &mut dh[lo..hi],
                        &mut dv[lo..hi],
                    );
                    continue;
                }
                amaze_hv_row_scalar(
                    r7,
                    first_is_chroma,
                    &mut cd_h[lo..hi],
                    &mut cd_v[lo..hi],
                    &mut dh[lo..hi],
                    &mut dv[lo..hi],
                );
            }

            // Pass 2a: 5-tap binomial mean & L1 color-difference variation (valid 5..t-5).
            for ly in 5..th - 5 {
                let h_row = &cd_h[ly * tw + 3..ly * tw + tw - 3];
                let v5 = [
                    &cd_v[(ly - 2) * tw + 5..(ly - 2) * tw + tw - 5],
                    &cd_v[(ly - 1) * tw + 5..(ly - 1) * tw + tw - 5],
                    &cd_v[ly * tw + 5..ly * tw + tw - 5],
                    &cd_v[(ly + 1) * tw + 5..(ly + 1) * tw + tw - 5],
                    &cd_v[(ly + 2) * tw + 5..(ly + 2) * tw + tw - 5],
                ];
                let lo = ly * tw + 5;
                let hi = ly * tw + tw - 5;
                #[cfg(feature = "simd")]
                if simd_enabled {
                    libimg_simd::bayer_amaze_var_row_f32(
                        h_row,
                        v5,
                        &mut eh[lo..hi],
                        &mut ev[lo..hi],
                        &mut mu_h[lo..hi],
                        &mut mu_v[lo..hi],
                    );
                    continue;
                }
                amaze_var_row_scalar(
                    h_row,
                    v5,
                    &mut eh[lo..hi],
                    &mut ev[lo..hi],
                    &mut mu_h[lo..hi],
                    &mut mu_v[lo..hi],
                );
            }

            // Pass 2b: Zhang-Wu LMMSE shrinkage + 4th-power H/V discrimination (valid 6..t-6).
            for ly in 6..th - 6 {
                let (_, c_par) = bayer_row_chroma_phase(pattern, ly);
                let row = ly * tw;
                for lx in 6..tw - 6 {
                    let i = row + lx;
                    if (lx & 1) != c_par {
                        g[i] = cfa[i];
                        cd[i] = 0.0;
                        nyq[i] = 0.0;
                        continue;
                    }
                    let ah = sum3x3_weighted(&eh, i, tw) + 0.25 * sum3x3_weighted(&dh, i, tw);
                    let av = sum3x3_weighted(&ev, i, tw) + 0.25 * sum3x3_weighted(&dv, i, tw);
                    let (cd_hf, kh) = amaze_lmmse_1d(
                        cd_h[i - 1],
                        cd_h[i],
                        cd_h[i + 1],
                        mu_h[i - 1],
                        mu_h[i],
                        mu_h[i + 1],
                    );
                    let (cd_vf, kv) = amaze_lmmse_1d(
                        cd_v[i - tw],
                        cd_v[i],
                        cd_v[i + tw],
                        mu_v[i - tw],
                        mu_v[i],
                        mu_v[i + tw],
                    );
                    let s = ah + av;
                    let w_h = if s > 1.0e-6 && s.is_finite() {
                        let rh = ah / s;
                        let rv = av / s;
                        let h2 = rh * rh;
                        let v2 = rv * rv;
                        let h4 = h2 * h2;
                        let v4 = v2 * v2;
                        safe_disc_f32(v4, h4)
                    } else {
                        0.5
                    };
                    let osc_h = (cd_h[i] - mu_h[i]).abs();
                    let osc_v = (cd_v[i] - mu_v[i]).abs();
                    let osc_min = osc_h.min(osc_v);
                    let osc_max = osc_h.max(osc_v);
                    nyq[i] = if osc_min > 1.0e-3 {
                        (osc_min / (osc_max + EPS)) * kh.min(kv)
                    } else {
                        0.0
                    };
                    let d = cd_vf + (cd_hf - cd_vf) * w_h;
                    cd[i] = d;
                    g[i] = (cfa[i] + d).max(0.0);
                }
            }

            // Pass 3: Nyquist-gated green refinement at R/B sites (valid 8..t-8, reusing `dh`).
            let cd_ref = &mut dh;
            for ly in 8..th - 8 {
                let (_, c_par) = bayer_row_chroma_phase(pattern, ly);
                let row = ly * tw;
                let mut lx = 8 + c_par;
                while lx < tw - 8 {
                    let i = row + lx;
                    let nq = nyq[i];
                    if nq > 1.0e-4 {
                        let cc = cfa[i];
                        let gc = g[i];
                        let wn =
                            1.0 / (1.0e-4 + (cc - cfa[i - 2 * tw]).abs() + (gc - g[i - tw]).abs());
                        let ws =
                            1.0 / (1.0e-4 + (cc - cfa[i + 2 * tw]).abs() + (gc - g[i + tw]).abs());
                        let ww = 1.0 / (1.0e-4 + (cc - cfa[i - 2]).abs() + (gc - g[i - 1]).abs());
                        let we = 1.0 / (1.0e-4 + (cc - cfa[i + 2]).abs() + (gc - g[i + 1]).abs());
                        let wsum = wn + ws + ww + we;
                        let avg = if wsum > 0.0 && wsum.is_finite() {
                            (wn * cd[i - 2 * tw]
                                + ws * cd[i + 2 * tw]
                                + ww * cd[i - 2]
                                + we * cd[i + 2])
                                / wsum
                        } else {
                            cd[i]
                        };
                        cd_ref[i] = cd[i] + 0.5 * nq * (avg - cd[i]);
                    } else {
                        cd_ref[i] = cd[i];
                    }
                    lx += 2;
                }
            }
            for ly in 8..th - 8 {
                let (_, c_par) = bayer_row_chroma_phase(pattern, ly);
                let row = ly * tw;
                let mut lx = 8 + c_par;
                while lx < tw - 8 {
                    let i = row + lx;
                    let d = cd_ref[i];
                    cd[i] = d;
                    g[i] = (cfa[i] + d).max(0.0);
                    lx += 2;
                }
            }

            // Pass 4: diagonal R@B and B@R color differences (valid 9..t-9, reusing `cd_h`/`cd_v`
            // as `cd_r`/`cd_b`). Reads `g`/`cd` strictly at `±1` and immutable `cfa` at `±2`.
            let cd_r = &mut cd_h;
            let cd_b = &mut cd_v;
            for ly in 9..th - 9 {
                let (row_is_red, c_par) = bayer_row_chroma_phase(pattern, ly);
                let row = ly * tw;
                let mut lx = 9 + ((9 ^ c_par) & 1);
                while lx < tw - 9 {
                    let i = row + lx;
                    let gc = g[i];
                    let cc = cfa[i];
                    let (inw, ise, ine, isw) = (i - tw - 1, i + tw + 1, i - tw + 1, i + tw - 1);
                    let (gnw, gse, gne, gsw) = (g[inw], g[ise], g[ine], g[isw]);
                    let (dnw, dse, dne, dsw) = (cd[inw], cd[ise], cd[ine], cd[isw]);
                    let p_cd = (dnw - dse).abs();
                    let q_cd = (dne - dsw).abs();
                    let nw_g =
                        EPS + (gc - gnw).abs() + (cc - cfa[i - 2 * tw - 2]).abs() + 0.5 * p_cd;
                    let se_g =
                        EPS + (gc - gse).abs() + (cc - cfa[i + 2 * tw + 2]).abs() + 0.5 * p_cd;
                    let ne_g =
                        EPS + (gc - gne).abs() + (cc - cfa[i - 2 * tw + 2]).abs() + 0.5 * q_cd;
                    let sw_g =
                        EPS + (gc - gsw).abs() + (cc - cfa[i + 2 * tw - 2]).abs() + 0.5 * q_cd;
                    let p_diff = p_cd + (gnw - gse).abs() + (2.0 * gc - gnw - gse).abs();
                    let q_diff = q_cd + (gne - gsw).abs() + (2.0 * gc - gne - gsw).abs();
                    let ps = p_diff + q_diff;
                    let pq = if ps > 1.0e-6 && ps.is_finite() {
                        let rp = p_diff / ps;
                        let rq = q_diff / ps;
                        safe_disc_f32(rp * rp, rq * rq)
                    } else {
                        0.5
                    };
                    let p_est = dnw + (dse - dnw) * safe_disc_f32(nw_g, se_g);
                    let q_est = dne + (dsw - dne) * safe_disc_f32(ne_g, sw_g);
                    let d_opp = p_est + (q_est - p_est) * pq;
                    if row_is_red {
                        cd_r[i] = cd[i];
                        cd_b[i] = d_opp;
                    } else {
                        cd_r[i] = d_opp;
                        cd_b[i] = cd[i];
                    }
                    lx += 2;
                }
            }

            // Pass 5: cardinal R/B@G and emit inner tile (valid 10..t-10).
            for oy in 0..ih {
                let ly = oy + AMAZE_HALO;
                let (row_is_red, c_par) = bayer_row_chroma_phase(pattern, ly);
                let row = ly * tw;
                let out_row = &mut out[(ty0 + oy) * w + tx0..(ty0 + oy) * w + tx0 + iw];
                for (ox, slot) in out_row.iter_mut().enumerate() {
                    let lx = ox + AMAZE_HALO;
                    let i = row + lx;
                    let gc = g[i];
                    let (gn, gs, gw, ge) = (g[i - tw], g[i + tw], g[i - 1], g[i + 1]);
                    if (lx & 1) == c_par {
                        let rgb = if row_is_red {
                            [cfa[i], gc, (gc - cd_b[i]).max(0.0)]
                        } else {
                            [(gc - cd_r[i]).max(0.0), gc, cfa[i]]
                        };
                        amaze_write_pixel(slot, rgb, blend_with_rcd, [gc, gw, ge, gn, gs], nyq[i]);
                    } else {
                        let ns_g = (gn - gs).abs();
                        let we_g = (gw - ge).abs();
                        let ng = EPS + (gc - gn).abs() + 0.5 * ns_g;
                        let sg = EPS + (gc - gs).abs() + 0.5 * ns_g;
                        let wg = EPS + (gc - gw).abs() + 0.5 * we_g;
                        let eg = EPS + (gc - ge).abs() + 0.5 * we_g;
                        let vt = safe_disc_f32(ng, sg);
                        let ht = safe_disc_f32(wg, eg);
                        let vg = ns_g + (2.0 * gc - gn - gs).abs();
                        let hg = we_g + (2.0 * gc - gw - ge).abs();
                        let interp_cd = |buf: &[f32]| -> f32 {
                            let (dn, ds, dw, de) =
                                (buf[i - tw], buf[i + tw], buf[i - 1], buf[i + 1]);
                            let vd = vg + (dn - ds).abs();
                            let hd = hg + (dw - de).abs();
                            let s = vd + hd;
                            let vh = if s > 1.0e-6 && s.is_finite() {
                                let rv = vd / s;
                                let rh = hd / s;
                                safe_disc_f32(rv * rv, rh * rh)
                            } else {
                                0.5
                            };
                            let ve = dn + (ds - dn) * vt;
                            let he = dw + (de - dw) * ht;
                            (gc - (ve + (he - ve) * vh)).max(0.0)
                        };
                        let r = interp_cd(cd_r);
                        let b = interp_cd(cd_b);
                        let nq = if blend_with_rcd {
                            0.25 * (nyq[i - tw] + nyq[i + tw] + nyq[i - 1] + nyq[i + 1])
                        } else {
                            0.0
                        };
                        amaze_write_pixel(
                            slot,
                            [r, gc, b],
                            blend_with_rcd,
                            [gc, gw, ge, gn, gs],
                            nq,
                        );
                    }
                }
            }

            tx0 += AMAZE_INNER;
        }
        ty0 += AMAZE_INNER;
    }
    Ok(())
}

/// Flat-preserving weighted accumulator (`base + sum(w * (v - base)) / sum(w)`).
#[derive(Default)]
struct WeightedAcc {
    base: Option<f64>,
    diff_sum: f64,
    w_sum: f64,
}

impl WeightedAcc {
    #[inline]
    fn push(&mut self, val: f64, weight: f64) {
        if !val.is_finite() || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let base = *self.base.get_or_insert(val);
        self.diff_sum += weight * (val - base);
        self.w_sum += weight;
    }

    #[inline]
    fn finish(&self) -> Option<f32> {
        let base = self.base?;
        if self.w_sum <= 0.0 || !self.w_sum.is_finite() {
            return Some(clamp_finite_f32(base));
        }
        Some(clamp_finite_f32(base + self.diff_sum / self.w_sum))
    }
}

fn xtrans_idw_sample(
    plane: &[f32],
    w: usize,
    h: usize,
    xtrans: &XTransPattern,
    x: usize,
    y: usize,
    ch: usize,
) -> f32 {
    for radius in [2usize, 5usize] {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        let x0 = x.saturating_sub(radius);
        let x1 = (x + radius + 1).min(w);
        let mut acc = WeightedAcc::default();
        for ny in y0..y1 {
            let dy = ny.abs_diff(y);
            for nx in x0..x1 {
                if xtrans.rgb_index_at(nx, ny) != ch {
                    continue;
                }
                let dx = nx.abs_diff(x);
                let d2 = dx * dx + dy * dy;
                if d2 == 0 {
                    return plane[ny * w + nx];
                }
                acc.push(f64::from(plane[ny * w + nx]), 1.0 / (d2 as f64));
            }
        }
        if let Some(v) = acc.finish() {
            return v;
        }
    }
    plane[y * w + x]
}

#[derive(Clone, Copy)]
struct XTransExec<'a> {
    simd_enabled: bool,
    max_workers: usize,
    avail_scratch: u64,
    executor: Option<&'a RawF32BandExecutor<'a>>,
    budget: &'a ResourceBudget,
}

const XTRANS_EPS_SQ: f64 = 1e-8;
const XTRANS_CHROMA_EPS_SQ: f64 = 1e-6;
const XTRANS_RING_ROWS: usize = 5;
const XTRANS_MIN_ROWS_PER_BAND: usize = 16;
const XTRANS_DIRS: [(isize, isize, f64); 4] = [
    (1, 0, 1.0),
    (0, 1, 1.0),
    (1, 1, std::f64::consts::SQRT_2),
    (1, -1, std::f64::consts::SQRT_2),
];

#[derive(Clone, Copy)]
struct XTransGreenPhase {
    native: u8,
    n_dirs: u8,
    dirs: [[f64; 5]; 4],
    dir_offs: [[isize; 4]; 4],
}

#[derive(Clone, Copy)]
struct XTransChromaPhase {
    len: u8,
    dy: [i8; 24],
    dx: [i8; 24],
    d2: [u8; 24],
    p_off: [isize; 24],
}

struct XTransStencil {
    green: [XTransGreenPhase; 36],
    chroma: [[XTransChromaPhase; 2]; 36],
}

impl XTransStencil {
    fn build(xtrans: &XTransPattern, w: usize) -> Self {
        let wi = w as isize;
        let mut green = [XTransGreenPhase {
            native: 1,
            n_dirs: 0,
            dirs: [[0.0; 5]; 4],
            dir_offs: [[0; 4]; 4],
        }; 36];
        let mut chroma = [[XTransChromaPhase {
            len: 0,
            dy: [0; 24],
            dx: [0; 24],
            d2: [0; 24],
            p_off: [0; 24],
        }; 2]; 36];

        let find_phase = |px: usize, py: usize, dx: isize, dy: isize, ch: usize, max_s: isize| {
            for step in 1..=max_s {
                let nx = (px as isize + 6 + dx * step) as usize % 6;
                let ny = (py as isize + 6 + dy * step) as usize % 6;
                if xtrans.rgb_index_at(nx, ny) == ch {
                    return Some((step as f64, dy * step * wi + dx * step));
                }
            }
            None
        };

        for py in 0..6usize {
            for px in 0..6usize {
                let slot = py * 6 + px;
                let native = xtrans.rgb_index_at(px, py);
                green[slot].native = native as u8;
                if native != 1 {
                    let mut n = 0usize;
                    for &(dx, dy, step_len) in &XTRANS_DIRS {
                        let (Some((s_neg, o_neg)), Some((s_pos, o_pos))) = (
                            find_phase(px, py, -dx, -dy, 1, 2),
                            find_phase(px, py, dx, dy, 1, 2),
                        ) else {
                            continue;
                        };
                        let span = s_neg + s_pos;
                        let (cn_step, o_cn) = match find_phase(px, py, -dx, -dy, native, 3) {
                            Some((sc, off)) => (sc * step_len, off),
                            None => (0.0, 0),
                        };
                        let (cp_step, o_cp) = match find_phase(px, py, dx, dy, native, 3) {
                            Some((sc, off)) => (sc * step_len, off),
                            None => (0.0, 0),
                        };
                        green[slot].dirs[n] = [
                            s_neg / span,
                            span * step_len,
                            0.5 * span * step_len,
                            cn_step,
                            cp_step,
                        ];
                        green[slot].dir_offs[n] = [o_neg, o_pos, o_cn, o_cp];
                        n += 1;
                    }
                    green[slot].n_dirs = n as u8;
                }
                for (ci, ch) in [0usize, 2usize].into_iter().enumerate() {
                    if ch == native {
                        continue;
                    }
                    let cp = &mut chroma[slot][ci];
                    let mut n = 0usize;
                    for dy in -2isize..=2 {
                        let ny = (py as isize + 6 + dy) as usize % 6;
                        for dx in -2isize..=2 {
                            let nx = (px as isize + 6 + dx) as usize % 6;
                            if xtrans.rgb_index_at(nx, ny) != ch {
                                continue;
                            }
                            cp.dy[n] = dy as i8;
                            cp.dx[n] = dx as i8;
                            cp.d2[n] = (dx * dx + dy * dy) as u8;
                            cp.p_off[n] = dy * wi + dx;
                            n += 1;
                        }
                    }
                    cp.len = n as u8;
                }
            }
        }
        Self { green, chroma }
    }
}

fn split_f32_row_bands(
    mut flat: &mut [f32],
    row_floats: usize,
    h: usize,
    n_bands: usize,
) -> (Vec<(usize, usize)>, Vec<&mut [f32]>) {
    let mut ranges = Vec::with_capacity(n_bands);
    let mut bands = Vec::with_capacity(n_bands);
    let base_h = h / n_bands;
    let rem = h % n_bands;
    let mut y0 = 0usize;
    for b in 0..n_bands {
        let bh = base_h + usize::from(b < rem);
        let (head, tail) = flat.split_at_mut(bh * row_floats);
        ranges.push((y0, y0 + bh));
        bands.push(head);
        flat = tail;
        y0 += bh;
    }
    (ranges, bands)
}

fn demosaic_xtrans_bilinear_band(
    plane: &[f32],
    w: usize,
    h: usize,
    xtrans: &XTransPattern,
    y0: usize,
    y1: usize,
    band: &mut [f32],
) {
    for y in y0..y1 {
        let row_out = &mut band[(y - y0) * w * 4..(y - y0 + 1) * w * 4];
        for x in 0..w {
            let idx = y * w + x;
            let native = xtrans.rgb_index_at(x, y);
            let dst = &mut row_out[x * 4..x * 4 + 4];
            for (ch, slot) in dst[..3].iter_mut().enumerate() {
                *slot = if ch == native {
                    plane[idx]
                } else {
                    xtrans_idw_sample(plane, w, h, xtrans, x, y, ch)
                };
            }
            dst[3] = 1.0;
        }
    }
}

fn demosaic_xtrans_bilinear(
    plane: &[f32],
    w: usize,
    h: usize,
    xtrans: &XTransPattern,
    out: &mut [[f32; 4]],
) {
    demosaic_xtrans_bilinear_band(plane, w, h, xtrans, 0, h, out.as_flattened_mut());
}

#[inline]
fn xtrans_green_pixel(
    plane: &[f32],
    w: usize,
    h: usize,
    xtrans: &XTransPattern,
    x: usize,
    y: usize,
) -> f32 {
    let native = xtrans.rgb_index_at(x, y);
    let raw = plane[y * w + x];
    if native == 1 {
        return raw;
    }
    let find_along = |dx: isize, dy: isize, ch: usize, max_step: isize| {
        for step in 1..=max_step {
            let nx = x as isize + dx * step;
            let ny = y as isize + dy * step;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                break;
            }
            let (ux, uy) = (nx as usize, ny as usize);
            if xtrans.rgb_index_at(ux, uy) == ch {
                return Some((step as f64, f64::from(plane[uy * w + ux])));
            }
        }
        None
    };
    let c = f64::from(raw);
    let mut acc = WeightedAcc::default();
    for &(dx, dy, step_len) in &XTRANS_DIRS {
        let (Some((s_neg, g_neg)), Some((s_pos, g_pos))) =
            (find_along(-dx, -dy, 1, 2), find_along(dx, dy, 1, 2))
        else {
            continue;
        };
        let span = s_neg + s_pos;
        let g_est = lerp_exact(g_neg, g_pos, s_neg / span);
        let mut grad = (g_pos - g_neg).abs() / (span * step_len);
        if let Some((sc, cn)) = find_along(-dx, -dy, native, 3) {
            grad += 0.5 * (c - cn).abs() / (sc * step_len);
        }
        if let Some((sc, cp)) = find_along(dx, dy, native, 3) {
            grad += 0.5 * (c - cp).abs() / (sc * step_len);
        }
        let dist_penalty = 0.5 * span * step_len;
        let weight = 1.0 / (dist_penalty * (grad * grad + XTRANS_EPS_SQ));
        acc.push(g_est, weight);
    }
    acc.finish()
        .unwrap_or_else(|| xtrans_idw_sample(plane, w, h, xtrans, x, y, 1))
}

#[inline]
fn xtrans_green_stencil_pixel(plane: &[f32], idx: usize, gp: &XTransGreenPhase) -> Option<f32> {
    let c = f64::from(plane[idx]);
    let mut acc = WeightedAcc::default();
    let n = usize::from(gp.n_dirs);
    for di in 0..n {
        let [t, span_step, dist_penalty, cn_step, cp_step] = gp.dirs[di];
        let o = gp.dir_offs[di];
        let g_neg = f64::from(plane[idx.wrapping_add_signed(o[0])]);
        let g_pos = f64::from(plane[idx.wrapping_add_signed(o[1])]);
        let g_est = lerp_exact(g_neg, g_pos, t);
        let mut grad = (g_pos - g_neg).abs() / span_step;
        if cn_step != 0.0 {
            let cn = f64::from(plane[idx.wrapping_add_signed(o[2])]);
            grad += 0.5 * (c - cn).abs() / cn_step;
        }
        if cp_step != 0.0 {
            let cp = f64::from(plane[idx.wrapping_add_signed(o[3])]);
            grad += 0.5 * (c - cp).abs() / cp_step;
        }
        let weight = 1.0 / (dist_penalty * (grad * grad + XTRANS_EPS_SQ));
        acc.push(g_est, weight);
    }
    acc.finish()
}

#[inline]
fn xtrans_chroma_pixel<G: Fn(usize, usize) -> f32>(
    plane: &[f32],
    dims: (usize, usize),
    xtrans: &XTransPattern,
    pos: (usize, usize),
    ch: usize,
    g_c_f32: f32,
    green_at: G,
) -> f32 {
    let (w, h) = dims;
    let (x, y) = pos;
    let g_c = f64::from(g_c_f32);
    for radius in [2usize, 5usize] {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        let x0 = x.saturating_sub(radius);
        let x1 = (x + radius + 1).min(w);
        let mut acc = WeightedAcc::default();
        for ny in y0..y1 {
            let dy = ny.abs_diff(y);
            for nx in x0..x1 {
                if xtrans.rgb_index_at(nx, ny) != ch {
                    continue;
                }
                let dx = nx.abs_diff(x);
                let d2 = (dx * dx + dy * dy) as f64;
                let c_n = f64::from(plane[ny * w + nx]);
                let g_n = f64::from(green_at(nx, ny));
                let g_diff = (g_c - g_n).abs();
                let est = rcd_chroma_est(c_n, g_n, g_c);
                let weight = 1.0 / (d2 * (g_diff * g_diff + XTRANS_CHROMA_EPS_SQ));
                acc.push(est, weight);
            }
        }
        if let Some(v) = acc.finish() {
            return v;
        }
    }
    g_c_f32
}

fn xtrans_fill_green_row(
    plane: &[f32],
    dims: (usize, usize),
    xtrans: &XTransPattern,
    stencil: &XTransStencil,
    y: usize,
    simd_enabled: bool,
    dst: &mut [f32],
) {
    let (w, h) = dims;
    if y < 3 || y + 3 >= h || w < 7 {
        for (x, slot) in dst.iter_mut().enumerate() {
            *slot = xtrans_green_pixel(plane, w, h, xtrans, x, y);
        }
        return;
    }
    for (x, slot) in dst[..3].iter_mut().enumerate() {
        *slot = xtrans_green_pixel(plane, w, h, xtrans, x, y);
    }
    for (x, slot) in dst.iter_mut().enumerate().take(w).skip(w - 3) {
        *slot = xtrans_green_pixel(plane, w, h, xtrans, x, y);
    }
    let row_off = y * w;
    let py = y % 6;
    let x_end = w - 3;
    #[cfg(feature = "simd")]
    if simd_enabled {
        for phase in 0..6usize {
            let x0 = 3 + phase;
            if x0 >= x_end {
                break;
            }
            let count = (x_end - 1 - x0) / 6 + 1;
            let gp = &stencil.green[py * 6 + (x0 % 6)];
            if gp.native == 1 {
                for i in 0..count {
                    let x = x0 + i * 6;
                    dst[x] = plane[row_off + x];
                }
            } else {
                let n = usize::from(gp.n_dirs);
                let ok = n > 0
                    && libimg_simd::xtrans_green_phase_f32(
                        plane,
                        row_off + x0,
                        count,
                        &gp.dirs[..n],
                        &gp.dir_offs[..n],
                        &mut dst[x0..],
                        6,
                    );
                if !ok {
                    for i in 0..count {
                        let x = x0 + i * 6;
                        dst[x] = xtrans_green_pixel(plane, w, h, xtrans, x, y);
                    }
                }
            }
        }
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = simd_enabled;

    let mut px = 3usize;
    for (x, slot) in dst[3..x_end].iter_mut().enumerate() {
        let x = x + 3;
        let idx = row_off + x;
        let gp = &stencil.green[py * 6 + px];
        *slot = if gp.native == 1 {
            plane[idx]
        } else {
            xtrans_green_stencil_pixel(plane, idx, gp)
                .unwrap_or_else(|| xtrans_idw_sample(plane, w, h, xtrans, x, y, 1))
        };
        px += 1;
        if px == 6 {
            px = 0;
        }
    }
}

fn xtrans_directional_band_ring(
    plane: &[f32],
    dims: (usize, usize),
    xtrans: &XTransPattern,
    stencil: &XTransStencil,
    y_range: (usize, usize),
    simd_enabled: bool,
    band: &mut [f32],
) {
    let (w, h) = dims;
    let (y0, y1) = y_range;
    if y0 >= y1 {
        return;
    }
    let mut ring = vec![0.0f32; XTRANS_RING_ROWS * w];
    let init_lo = y0.saturating_sub(2);
    let init_hi = (y0 + 2).min(h - 1);
    for ry in init_lo..=init_hi {
        let s = (ry % XTRANS_RING_ROWS) * w;
        xtrans_fill_green_row(
            plane,
            dims,
            xtrans,
            stencil,
            ry,
            simd_enabled,
            &mut ring[s..s + w],
        );
    }
    let mut filled_hi = init_hi;

    for y in y0..y1 {
        let need_hi = (y + 2).min(h - 1);
        while filled_hi < need_hi {
            filled_hi += 1;
            let s = (filled_hi % XTRANS_RING_ROWS) * w;
            xtrans_fill_green_row(
                plane,
                dims,
                xtrans,
                stencil,
                filled_hi,
                simd_enabled,
                &mut ring[s..s + w],
            );
        }
        let row_out = &mut band[(y - y0) * w * 4..(y - y0 + 1) * w * 4];
        let row_off = y * w;
        let g_row_off = (y % XTRANS_RING_ROWS) * w;
        let ring_lo = y.saturating_sub(2);
        let ring_hi = need_hi;
        let green_at = |nx: usize, ny: usize| -> f32 {
            if ny >= ring_lo && ny <= ring_hi {
                ring[(ny % XTRANS_RING_ROWS) * w + nx]
            } else {
                xtrans_green_pixel(plane, w, h, xtrans, nx, ny)
            }
        };
        let fill_border_px = |x: usize, row_out: &mut [f32]| {
            let native = xtrans.rgb_index_at(x, y);
            let raw = plane[row_off + x];
            let g_c = ring[g_row_off + x];
            let r = if native == 0 {
                raw
            } else {
                xtrans_chroma_pixel(plane, dims, xtrans, (x, y), 0, g_c, green_at)
            };
            let b = if native == 2 {
                raw
            } else {
                xtrans_chroma_pixel(plane, dims, xtrans, (x, y), 2, g_c, green_at)
            };
            let dst = &mut row_out[x * 4..x * 4 + 4];
            dst[0] = r;
            dst[1] = g_c;
            dst[2] = b;
            dst[3] = 1.0;
        };

        if y < 2 || y + 2 >= h || w < 5 {
            for x in 0..w {
                fill_border_px(x, row_out);
            }
            continue;
        }
        fill_border_px(0, row_out);
        fill_border_px(1, row_out);
        fill_border_px(w - 2, row_out);
        fill_border_px(w - 1, row_out);

        let py = y % 6;
        let x_end = w - 2;
        let mut ring_row_base = [0usize; 5];
        for (k, slot) in ring_row_base.iter_mut().enumerate() {
            *slot = ((y + k - 2) % XTRANS_RING_ROWS) * w;
        }

        #[cfg(feature = "simd")]
        if simd_enabled {
            for phase in 0..6usize {
                let x0 = 2 + phase;
                if x0 >= x_end {
                    break;
                }
                let count = (x_end - 1 - x0) / 6 + 1;
                let slot = py * 6 + (x0 % 6);
                let native = usize::from(stencil.green[slot].native);
                for i in 0..count {
                    let x = x0 + i * 6;
                    let dst = &mut row_out[x * 4..x * 4 + 4];
                    dst[1] = ring[g_row_off + x];
                    dst[3] = 1.0;
                    if native != 1 {
                        dst[native] = plane[row_off + x];
                    }
                }
                for (ci, ch) in [0usize, 2usize].into_iter().enumerate() {
                    if ch == native {
                        continue;
                    }
                    let cp = &stencil.chroma[slot][ci];
                    let n = usize::from(cp.len);
                    let mut tap_offs = [[0isize; 2]; 24];
                    let mut tap_d2 = [0.0_f64; 24];
                    for ti in 0..n {
                        let rb = ring_row_base[(isize::from(cp.dy[ti]) + 2) as usize] as isize;
                        let go = rb - (g_row_off as isize) + isize::from(cp.dx[ti]);
                        tap_offs[ti] = [cp.p_off[ti], go];
                        tap_d2[ti] = f64::from(cp.d2[ti]);
                    }
                    let ok = n > 0
                        && libimg_simd::xtrans_chroma_phase_f32(
                            plane,
                            &ring,
                            &[row_off + x0, g_row_off + x0, count, 24],
                            &tap_offs[..n],
                            &tap_d2[..n],
                            &mut row_out[x0 * 4 + ch..],
                        );
                    if !ok {
                        for i in 0..count {
                            let x = x0 + i * 6;
                            row_out[x * 4 + ch] = xtrans_chroma_pixel(
                                plane,
                                dims,
                                xtrans,
                                (x, y),
                                ch,
                                ring[g_row_off + x],
                                green_at,
                            );
                        }
                    }
                }
            }
            continue;
        }

        let mut px = 2usize;
        for x in 2..x_end {
            let slot = py * 6 + px;
            let native = usize::from(stencil.green[slot].native);
            let p_idx = row_off + x;
            let raw = plane[p_idx];
            let g_c_f32 = ring[g_row_off + x];
            let g_c = f64::from(g_c_f32);
            let dst = &mut row_out[x * 4..x * 4 + 4];
            dst[1] = g_c_f32;
            dst[3] = 1.0;
            for (ci, ch) in [0usize, 2usize].into_iter().enumerate() {
                if ch == native {
                    dst[ch] = raw;
                    continue;
                }
                let cp = &stencil.chroma[slot][ci];
                let n = usize::from(cp.len);
                let mut acc = WeightedAcc::default();
                for ti in 0..n {
                    let c_n = f64::from(plane[p_idx.wrapping_add_signed(cp.p_off[ti])]);
                    let rb = ring_row_base[(isize::from(cp.dy[ti]) + 2) as usize];
                    let g_n = f64::from(ring[rb + x.wrapping_add_signed(isize::from(cp.dx[ti]))]);
                    let g_diff = (g_c - g_n).abs();
                    let est = rcd_chroma_est(c_n, g_n, g_c);
                    let weight =
                        1.0 / (f64::from(cp.d2[ti]) * (g_diff * g_diff + XTRANS_CHROMA_EPS_SQ));
                    acc.push(est, weight);
                }
                dst[ch] = acc.finish().unwrap_or_else(|| {
                    xtrans_chroma_pixel(plane, dims, xtrans, (x, y), ch, g_c_f32, green_at)
                });
            }
            px += 1;
            if px == 6 {
                px = 0;
            }
        }
    }
}

fn demosaic_xtrans_plane(
    plane: &[f32],
    w: usize,
    h: usize,
    xtrans: &XTransPattern,
    algorithm: DemosaicAlgorithm,
    exec: XTransExec<'_>,
    out: &mut [[f32; 4]],
) -> ImgResult<()> {
    match algorithm {
        DemosaicAlgorithm::XTransBilinear => {
            let max_bands = h.div_ceil(XTRANS_MIN_ROWS_PER_BAND).max(1);
            let workers = if exec.executor.is_some() && exec.max_workers > 1 {
                exec.max_workers.min(max_bands)
            } else {
                1
            };
            if workers > 1
                && let Some(run) = exec.executor
            {
                let (ranges, mut bands) =
                    split_f32_row_bands(out.as_flattened_mut(), w * 4, h, workers);
                run(&mut bands, &|i, band| {
                    let (y0, y1) = ranges[i];
                    demosaic_xtrans_bilinear_band(plane, w, h, xtrans, y0, y1, band);
                    Ok(())
                })?;
            } else {
                demosaic_xtrans_bilinear(plane, w, h, xtrans, out);
            }
            Ok(())
        }
        DemosaicAlgorithm::XTransDirectional => {
            let ring_bytes = (w as u64).saturating_mul((XTRANS_RING_ROWS * 4) as u64);
            if w >= 7 && h >= 7 && ring_bytes > 0 && exec.avail_scratch >= ring_bytes {
                let stencil = XTransStencil::build(xtrans, w);
                let budget_cap =
                    usize::try_from(exec.avail_scratch / ring_bytes).unwrap_or(usize::MAX);
                let max_bands = h.div_ceil(XTRANS_MIN_ROWS_PER_BAND).max(1);
                let workers = if exec.executor.is_some() && exec.max_workers > 1 {
                    exec.max_workers.min(budget_cap).min(max_bands).max(1)
                } else {
                    1
                };
                if workers > 1
                    && let Some(run) = exec.executor
                {
                    let (ranges, mut bands) =
                        split_f32_row_bands(out.as_flattened_mut(), w * 4, h, workers);
                    run(&mut bands, &|i, band| {
                        xtrans_directional_band_ring(
                            plane,
                            (w, h),
                            xtrans,
                            &stencil,
                            ranges[i],
                            exec.simd_enabled,
                            band,
                        );
                        Ok(())
                    })?;
                } else {
                    xtrans_directional_band_ring(
                        plane,
                        (w, h),
                        xtrans,
                        &stencil,
                        (0, h),
                        exec.simd_enabled,
                        out.as_flattened_mut(),
                    );
                }
            } else {
                demosaic_xtrans_directional(plane, w, h, xtrans, out);
            }
            Ok(())
        }
        DemosaicAlgorithm::XTransMarkesteijn => {
            let tile_bytes = markesteijn_tile_scratch_bytes(w, h);
            let live = (plane.len() as u64)
                .checked_mul(20)
                .and_then(|b| b.checked_add(tile_bytes))
                .ok_or_else(|| ImgError::overflow("markesteijn_live_bytes", None, None))?;
            exec.budget.check_alloc_bytes(live)?;
            let budget_cap = exec
                .avail_scratch
                .checked_div(tile_bytes)
                .map_or(1, |q| usize::try_from(q).unwrap_or(usize::MAX));
            let max_bands = h.div_ceil(MARKESTEIJN_INNER).max(1);
            let workers = if exec.executor.is_some() && exec.max_workers > 1 {
                exec.max_workers.min(budget_cap).min(max_bands).max(1)
            } else {
                1
            };
            if workers > 1
                && let Some(run) = exec.executor
            {
                let (ranges, mut bands) =
                    split_f32_row_bands(out.as_flattened_mut(), w * 4, h, workers);
                run(&mut bands, &|i, band| {
                    demosaic_xtrans_markesteijn_band(
                        plane,
                        (w, h),
                        xtrans,
                        ranges[i],
                        exec.budget,
                        band,
                    )
                })
            } else {
                demosaic_xtrans_markesteijn_band(
                    plane,
                    (w, h),
                    xtrans,
                    (0, h),
                    exec.budget,
                    out.as_flattened_mut(),
                )
            }
        }
        _ => Err(ImgError::unsupported(
            format!("demosaic algorithm {algorithm:?} requires a 2x2 Bayer pattern"),
            None,
        )),
    }
}

const MARKESTEIJN_INNER: usize = 64;
const MARKESTEIJN_HALO: usize = 16;
const MARKESTEIJN_DIRS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];

#[inline]
const fn markesteijn_tile_scratch_bytes(w: usize, h: usize) -> u64 {
    let iw = if w < MARKESTEIJN_INNER {
        w
    } else {
        MARKESTEIJN_INNER
    };
    let ih = if h < MARKESTEIJN_INNER {
        h
    } else {
        MARKESTEIJN_INNER
    };
    let tw = (iw + 2 * MARKESTEIJN_HALO) as u64;
    let th = (ih + 2 * MARKESTEIJN_HALO) as u64;
    // cfa (4) + ch (1) + g_dir (16) + e_dir (16) + rgb (12) + rgb2 (12) = 61 B/tile-px.
    tw * th * 61
}

#[inline]
fn median_small_f32(buf: &mut [f32]) -> f32 {
    let n = buf.len();
    for i in 1..n {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1].total_cmp(&key).is_gt() {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
    }
    if (n & 1) == 1 {
        buf[n / 2]
    } else {
        0.5 * (buf[n / 2 - 1] + buf[n / 2])
    }
}

#[inline]
fn markesteijn_interp_chroma(
    cfa: &[f32],
    ch: &[u8],
    rgb: &mut [[f32; 3]],
    tw: usize,
    th: usize,
    margin: usize,
) {
    for ly in margin..th - margin {
        for lx in margin..tw - margin {
            let i = ly * tw + lx;
            let ci = ch[i];
            if ci == 255 {
                continue;
            }
            let gc = rgb[i][1];
            for target in [0u8, 2u8] {
                if ci == target {
                    rgb[i][target as usize] = cfa[i];
                    continue;
                }
                let mut acc = 0.0f64;
                let mut wsum = 0.0f64;
                for dy in -3isize..=3 {
                    let ny = (ly as isize + dy) as usize;
                    let nrow = ny * tw;
                    for dx in -3isize..=3 {
                        let d2 = dx * dx + dy * dy;
                        if d2 == 0 || d2 > 10 {
                            continue;
                        }
                        let ni = nrow + (lx as isize + dx) as usize;
                        if ch[ni] != target {
                            continue;
                        }
                        let gn = f64::from(rgb[ni][1]);
                        let cn = f64::from(cfa[ni]);
                        let dg = (f64::from(gc) - gn).abs();
                        let wt = 1.0 / ((d2 as f64) * (1.0e-4 + dg * dg + 0.02 * dg));
                        acc += (gn - cn) * wt;
                        wsum += wt;
                    }
                }
                rgb[i][target as usize] = if wsum > 0.0 && acc.is_finite() {
                    ((f64::from(gc) - acc / wsum).clamp(0.0, f64::from(DEMOSAIC_MAX_SAMPLE))) as f32
                } else {
                    gc
                };
            }
        }
    }
}

/// Clean-room tiled 3-pass Markesteijn-style (AHD) demosaicing for 6×6 X-Trans mosaics.
///
/// Strictly nested valid margins inside a `16`-pixel halo (`3 -> 4 -> 7 -> 9 -> 10 -> 13
/// -> 14 -> 16`) make every output pixel independent of tile/band boundaries, guaranteeing
/// bit-exact 1T and multi-band parallel parity.
fn demosaic_xtrans_markesteijn_band(
    plane: &[f32],
    dims: (usize, usize),
    xtrans: &XTransPattern,
    y_range: (usize, usize),
    budget: &ResourceBudget,
    band: &mut [f32],
) -> ImgResult<()> {
    let (w, h) = dims;
    let (y_start, y_end) = y_range;
    if y_start >= y_end || w == 0 {
        return Ok(());
    }
    let bh = y_end - y_start;
    let max_tw = w.min(MARKESTEIJN_INNER) + 2 * MARKESTEIJN_HALO;
    let max_th = bh.min(MARKESTEIJN_INNER) + 2 * MARKESTEIJN_HALO;
    let cap = max_tw * max_th;

    let mut cfa = try_alloc_vec_filled(cap, 0.0f32, budget)?;
    let mut ch = try_alloc_vec_filled(cap, 255u8, budget)?;
    let mut g_dir = try_alloc_vec_filled(cap, [0.0f32; 4], budget)?;
    let mut e_dir = try_alloc_vec_filled(cap, [0.0f32; 4], budget)?;
    let mut rgb = try_alloc_vec_filled(cap, [0.0f32; 3], budget)?;
    let mut rgb2 = try_alloc_vec_filled(cap, [0.0f32; 3], budget)?;

    let mut ty0 = y_start;
    while ty0 < y_end {
        let ih = (y_end - ty0).min(MARKESTEIJN_INNER);
        let th = ih + 2 * MARKESTEIJN_HALO;
        let mut tx0 = 0usize;
        while tx0 < w {
            let iw = (w - tx0).min(MARKESTEIJN_INNER);
            let tw = iw + 2 * MARKESTEIJN_HALO;

            // Load tile with explicit OOB sentinel (`ch = 255`) and sanitized samples.
            for ly in 0..th {
                let sy = ty0 as isize + ly as isize - MARKESTEIJN_HALO as isize;
                let row = ly * tw;
                if sy < 0 || sy >= h as isize {
                    ch[row..row + tw].fill(255);
                    cfa[row..row + tw].fill(0.0);
                    continue;
                }
                let syu = sy as usize;
                let src = &plane[syu * w..syu * w + w];
                for lx in 0..tw {
                    let sx = tx0 as isize + lx as isize - MARKESTEIJN_HALO as isize;
                    if sx < 0 || sx >= w as isize {
                        ch[row + lx] = 255;
                        cfa[row + lx] = 0.0;
                    } else {
                        let sxu = sx as usize;
                        ch[row + lx] = xtrans.channel_at(sxu as u32, syu as u32).rgb_index() as u8;
                        cfa[row + lx] = sanitize_demosaic_f32(src[sxu]);
                    }
                }
            }

            // Pass 1a: 4-direction candidate green & gradient energy (valid 3..t-3).
            for ly in 3..th - 3 {
                for lx in 3..tw - 3 {
                    let i = ly * tw + lx;
                    let ci = ch[i];
                    if ci == 255 {
                        continue;
                    }
                    let c = cfa[i];
                    if ci == 1 {
                        g_dir[i] = [c; 4];
                        let mut es = [-1.0f32; 4];
                        for (d, &(dx, dy)) in MARKESTEIJN_DIRS.iter().enumerate() {
                            let mut gm = None;
                            let mut gp = None;
                            for k in 1..=3isize {
                                if gm.is_none() {
                                    let ni = (ly as isize - k * dy) as usize * tw
                                        + (lx as isize - k * dx) as usize;
                                    if ch[ni] == 1 {
                                        gm = Some((cfa[ni], k as f32));
                                    }
                                }
                                if gp.is_none() {
                                    let ni = (ly as isize + k * dy) as usize * tw
                                        + (lx as isize + k * dx) as usize;
                                    if ch[ni] == 1 {
                                        gp = Some((cfa[ni], k as f32));
                                    }
                                }
                            }
                            if let (Some((vm, km)), Some((vp, kp))) = (gm, gp) {
                                es[d] = (c - vm).abs() / km + (c - vp).abs() / kp;
                            }
                        }
                        e_dir[i] = es;
                        continue;
                    }
                    let mut gs = [c; 4];
                    let mut es = [-1.0f32; 4];
                    for (d, &(dx, dy)) in MARKESTEIJN_DIRS.iter().enumerate() {
                        let mut gm = None;
                        let mut gp = None;
                        let mut cm = None;
                        let mut cp = None;
                        for k in 1..=3isize {
                            let nm = (ly as isize - k * dy) as usize * tw
                                + (lx as isize - k * dx) as usize;
                            let np = (ly as isize + k * dy) as usize * tw
                                + (lx as isize + k * dx) as usize;
                            if gm.is_none() && ch[nm] == 1 {
                                gm = Some((cfa[nm], k as f32));
                            }
                            if gp.is_none() && ch[np] == 1 {
                                gp = Some((cfa[np], k as f32));
                            }
                            if cm.is_none() && ch[nm] == ci {
                                cm = Some((cfa[nm], k as f32));
                            }
                            if cp.is_none() && ch[np] == ci {
                                cp = Some((cfa[np], k as f32));
                            }
                        }
                        match (gm, gp) {
                            (Some((vm, km)), Some((vp, kp))) => {
                                let span = km + kp;
                                let mut est = (vm * kp + vp * km) / span;
                                let mut grad = (vp - vm).abs() / (0.5 * span);
                                if let (Some((cvm, ckm)), Some((cvp, ckp))) = (cm, cp) {
                                    let c_lin = (cvm * ckp + cvp * ckm) / (ckm + ckp);
                                    let lap = c - c_lin;
                                    // Scale Laplacian by relative green/chroma span.
                                    let scale = (span / (ckm + ckp)).min(1.0) * 0.5;
                                    est += scale * lap;
                                    grad += 0.5 * lap.abs() + 0.25 * (cvp - cvm).abs();
                                }
                                gs[d] = est.clamp(0.0, DEMOSAIC_MAX_SAMPLE);
                                es[d] = grad * (0.75 + 0.125 * span);
                            }
                            (Some((v, k)), None) | (None, Some((v, k))) => {
                                gs[d] = v;
                                es[d] = 10.0 * k;
                            }
                            (None, None) => {}
                        }
                    }
                    g_dir[i] = gs;
                    e_dir[i] = es;
                }
            }

            // Pass 1b: 3×3 neighborhood-smoothed directional green selection (valid 4..t-4).
            for ly in 4..th - 4 {
                for lx in 4..tw - 4 {
                    let i = ly * tw + lx;
                    let ci = ch[i];
                    if ci == 255 {
                        continue;
                    }
                    if ci == 1 {
                        rgb[i][1] = cfa[i];
                        continue;
                    }
                    let mut acc = 0.0f64;
                    let mut wsum = 0.0f64;
                    for d in 0..4 {
                        if e_dir[i][d] < 0.0 {
                            continue;
                        }
                        let mut esum = 2.0 * f64::from(e_dir[i][d]);
                        let mut ecnt = 2.0f64;
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let ni =
                                    (ly as isize + dy) as usize * tw + (lx as isize + dx) as usize;
                                if ch[ni] != 255 && e_dir[ni][d] >= 0.0 {
                                    esum += f64::from(e_dir[ni][d]);
                                    ecnt += 1.0;
                                }
                            }
                        }
                        let e = esum / ecnt;
                        let wt = 1.0 / (1.0e-8 + e * e * (e * e + 1.0e-4));
                        acc += f64::from(g_dir[i][d]) * wt;
                        wsum += wt;
                    }
                    rgb[i][1] = if wsum > 0.0 && acc.is_finite() {
                        (acc / wsum).clamp(0.0, f64::from(DEMOSAIC_MAX_SAMPLE)) as f32
                    } else {
                        cfa[i]
                    };
                }
            }

            // Pass 1c: initial edge-aware R/B chroma (valid 7..t-7).
            markesteijn_interp_chroma(&cfa, &ch, &mut rgb, tw, th, 7);

            // Pass 2a: chroma-guided 4-direction green + perceptual homogeneity (valid 9..t-9).
            for ly in 9..th - 9 {
                for lx in 9..tw - 9 {
                    let i = ly * tw + lx;
                    let ci = ch[i];
                    if ci == 255 {
                        continue;
                    }
                    let c = cfa[i];
                    let p0 = rgb[i];
                    if ci == 1 {
                        g_dir[i] = [c; 4];
                        let l0 = (0.2126 * p0[0] + 0.7152 * p0[1] + 0.0722 * p0[2]).sqrt();
                        let cr0 = p0[0].sqrt() - p0[1].sqrt();
                        let cb0 = p0[2].sqrt() - p0[1].sqrt();
                        let mut es = [-1.0f32; 4];
                        for (d, &(dx, dy)) in MARKESTEIJN_DIRS.iter().enumerate() {
                            let nm = (ly as isize - dy) as usize * tw + (lx as isize - dx) as usize;
                            let np = (ly as isize + dy) as usize * tw + (lx as isize + dx) as usize;
                            if ch[nm] != 255 && ch[np] != 255 {
                                let pm = rgb[nm];
                                let pp = rgb[np];
                                let lm = (0.2126 * pm[0] + 0.7152 * pm[1] + 0.0722 * pm[2]).sqrt();
                                let lp = (0.2126 * pp[0] + 0.7152 * pp[1] + 0.0722 * pp[2]).sqrt();
                                let dl = (l0 - lm).abs() + (l0 - lp).abs();
                                let dc = (cr0 - (pm[0].sqrt() - pm[1].sqrt())).abs()
                                    + (cr0 - (pp[0].sqrt() - pp[1].sqrt())).abs()
                                    + (cb0 - (pm[2].sqrt() - pm[1].sqrt())).abs()
                                    + (cb0 - (pp[2].sqrt() - pp[1].sqrt())).abs();
                                es[d] = dl + 1.5 * dc;
                            }
                        }
                        e_dir[i] = es;
                        continue;
                    }
                    let cidx = ci as usize;
                    let mut gs = [p0[1]; 4];
                    let mut es = [-1.0f32; 4];
                    for (d, &(dx, dy)) in MARKESTEIJN_DIRS.iter().enumerate() {
                        let nm = (ly as isize - dy) as usize * tw + (lx as isize - dx) as usize;
                        let np = (ly as isize + dy) as usize * tw + (lx as isize + dx) as usize;
                        if ch[nm] == 255 || ch[np] == 255 {
                            continue;
                        }
                        let pm = rgb[nm];
                        let pp = rgb[np];
                        let nm2 =
                            (ly as isize - 2 * dy) as usize * tw + (lx as isize - 2 * dx) as usize;
                        let np2 =
                            (ly as isize + 2 * dy) as usize * tw + (lx as isize + 2 * dx) as usize;
                        let dm = pm[1] - pm[cidx];
                        let dp = pp[1] - pp[cidx];
                        let gm_w = 1.0e-4
                            + (c - pm[cidx]).abs()
                            + if ch[nm2] != 255 {
                                (pm[1] - rgb[nm2][1]).abs()
                            } else {
                                0.0
                            };
                        let gp_w = 1.0e-4
                            + (c - pp[cidx]).abs()
                            + if ch[np2] != 255 {
                                (pp[1] - rgb[np2][1]).abs()
                            } else {
                                0.0
                            };
                        let t = safe_disc_f32(gm_w, gp_w);
                        let g_est = (c + dm + (dp - dm) * t).clamp(0.0, DEMOSAIC_MAX_SAMPLE);
                        let sg = g_est.sqrt();
                        let sc = c.sqrt();
                        let sgm = pm[1].sqrt();
                        let sgp = pp[1].sqrt();
                        let dl = (sg - sgm).abs() + (sg - sgp).abs();
                        let dc = ((sc - sg) - (pm[cidx].sqrt() - sgm)).abs()
                            + ((sc - sg) - (pp[cidx].sqrt() - sgp)).abs();
                        gs[d] = g_est;
                        es[d] = dl + 2.0 * dc;
                    }
                    g_dir[i] = gs;
                    e_dir[i] = es;
                }
            }

            // Pass 2b: 3×3 AHD perceptual homogeneity vote for refined green (valid 10..t-10).
            for ly in 10..th - 10 {
                for lx in 10..tw - 10 {
                    let i = ly * tw + lx;
                    let ci = ch[i];
                    if ci == 255 {
                        continue;
                    }
                    if ci == 1 {
                        rgb2[i][1] = cfa[i];
                        continue;
                    }
                    let mut acc = 0.0f64;
                    let mut wsum = 0.0f64;
                    for d in 0..4 {
                        if e_dir[i][d] < 0.0 {
                            continue;
                        }
                        let mut esum = 2.0 * f64::from(e_dir[i][d]);
                        let mut ecnt = 2.0f64;
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let ni =
                                    (ly as isize + dy) as usize * tw + (lx as isize + dx) as usize;
                                if ch[ni] != 255 && e_dir[ni][d] >= 0.0 {
                                    esum += f64::from(e_dir[ni][d]);
                                    ecnt += 1.0;
                                }
                            }
                        }
                        let e = esum / ecnt;
                        let wt = 1.0 / (1.0e-8 + e * e * (e * e + 1.0e-4));
                        acc += f64::from(g_dir[i][d]) * wt;
                        wsum += wt;
                    }
                    rgb2[i][1] = if wsum > 0.0 && acc.is_finite() {
                        (acc / wsum).clamp(0.0, f64::from(DEMOSAIC_MAX_SAMPLE)) as f32
                    } else {
                        rgb[i][1]
                    };
                }
            }

            // Pass 2c: re-interpolate R/B chroma guided by refined `g2` (valid 13..t-13).
            markesteijn_interp_chroma(&cfa, &ch, &mut rgb2, tw, th, 13);

            // Pass 3a: iterative color-difference green polish at R/B sites (valid 14..t-14).
            for ly in 14..th - 14 {
                for lx in 14..tw - 14 {
                    let i = ly * tw + lx;
                    let ci = ch[i];
                    if ci == 255 {
                        continue;
                    }
                    let mut p = rgb2[i];
                    if ci != 1 {
                        let cidx = ci as usize;
                        let mut acc = 0.0f64;
                        let mut wsum = 0.0f64;
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let ni =
                                    (ly as isize + dy) as usize * tw + (lx as isize + dx) as usize;
                                if ch[ni] == 1 {
                                    let pn = rgb2[ni];
                                    let dg = f64::from((p[1] - pn[1]).abs());
                                    let dc = f64::from((p[cidx] - pn[cidx]).abs());
                                    let wt = 1.0 / (1.0e-4 + dg * dg + dc * dc);
                                    acc += f64::from(pn[1] - pn[cidx]) * wt;
                                    wsum += wt;
                                }
                            }
                        }
                        if wsum > 0.0 && acc.is_finite() {
                            let g_ref = (f64::from(cfa[i]) + acc / wsum)
                                .clamp(0.0, f64::from(DEMOSAIC_MAX_SAMPLE))
                                as f32;
                            p[1] = 0.5 * (p[1] + g_ref);
                        }
                    }
                    rgb[i] = p;
                }
            }

            // Pass 3b: 3×3 median false-color suppression on (R - G, B - G), preserving
            // each pixel's native sensor sample (valid 16..t-16).
            let mut dr_buf = [0.0f32; 9];
            let mut db_buf = [0.0f32; 9];
            for oy in 0..ih {
                let ly = oy + MARKESTEIJN_HALO;
                let band_row = ((ty0 - y_start + oy) * w + tx0) * 4;
                for ox in 0..iw {
                    let lx = ox + MARKESTEIJN_HALO;
                    let i = ly * tw + lx;
                    let ci = ch[i];
                    let p = rgb[i];
                    let mut n = 0usize;
                    for dy in -1isize..=1 {
                        let nrow = (ly as isize + dy) as usize * tw;
                        for dx in -1isize..=1 {
                            let ni = nrow + (lx as isize + dx) as usize;
                            if ch[ni] != 255 {
                                let pn = rgb[ni];
                                dr_buf[n] = pn[0] - pn[1];
                                db_buf[n] = pn[2] - pn[1];
                                n += 1;
                            }
                        }
                    }
                    let (r, g, b) = if n >= 3 {
                        let mr = median_small_f32(&mut dr_buf[..n]);
                        let mb = median_small_f32(&mut db_buf[..n]);
                        match ci {
                            0 => {
                                let g_m = (p[0] - mr).clamp(0.0, DEMOSAIC_MAX_SAMPLE);
                                let g_out = 0.5 * (p[1] + g_m);
                                let b_out = (g_out + mb).clamp(0.0, DEMOSAIC_MAX_SAMPLE);
                                (cfa[i], g_out, b_out)
                            }
                            2 => {
                                let g_m = (p[2] - mb).clamp(0.0, DEMOSAIC_MAX_SAMPLE);
                                let g_out = 0.5 * (p[1] + g_m);
                                let r_out = (g_out + mr).clamp(0.0, DEMOSAIC_MAX_SAMPLE);
                                (r_out, g_out, cfa[i])
                            }
                            _ => (
                                (cfa[i] + mr).clamp(0.0, DEMOSAIC_MAX_SAMPLE),
                                cfa[i],
                                (cfa[i] + mb).clamp(0.0, DEMOSAIC_MAX_SAMPLE),
                            ),
                        }
                    } else {
                        (p[0], p[1], p[2])
                    };
                    let o = band_row + ox * 4;
                    band[o] = r;
                    band[o + 1] = g;
                    band[o + 2] = b;
                    band[o + 3] = 1.0;
                }
            }

            tx0 += MARKESTEIJN_INNER;
        }
        ty0 += MARKESTEIJN_INNER;
    }
    Ok(())
}

fn demosaic_xtrans_directional(
    plane: &[f32],
    w: usize,
    h: usize,
    xtrans: &XTransPattern,
    out: &mut [[f32; 4]],
) {
    let use_stencil = w >= 7 && h >= 7;
    let stencil = use_stencil.then(|| XTransStencil::build(xtrans, w));

    // Pass 1: directional green reconstruction into `out[*][1]` (zero extra heap allocation).
    for y in 0..h {
        let interior_y = use_stencil && y >= 3 && y + 3 < h;
        let py = y % 6;
        for x in 0..w {
            let idx = y * w + x;
            let raw = plane[idx];
            if interior_y
                && x >= 3
                && x + 3 < w
                && let Some(st) = &stencil
            {
                let gp = &st.green[py * 6 + (x % 6)];
                if gp.native == 1 {
                    out[idx] = [0.0, raw, 0.0, 1.0];
                } else {
                    let g = xtrans_green_stencil_pixel(plane, idx, gp)
                        .unwrap_or_else(|| xtrans_idw_sample(plane, w, h, xtrans, x, y, 1));
                    out[idx] = if gp.native == 0 {
                        [raw, g, 0.0, 1.0]
                    } else {
                        [0.0, g, raw, 1.0]
                    };
                }
                continue;
            }
            let native = xtrans.rgb_index_at(x, y);
            if native == 1 {
                out[idx] = [0.0, raw, 0.0, 1.0];
            } else {
                let g = xtrans_green_pixel(plane, w, h, xtrans, x, y);
                out[idx] = if native == 0 {
                    [raw, g, 0.0, 1.0]
                } else {
                    [0.0, g, raw, 1.0]
                };
            }
        }
    }

    // Pass 2: edge-aware ratio-corrected R and B using the complete green plane.
    for y in 0..h {
        let interior_y = use_stencil && y >= 2 && y + 2 < h;
        let py = y % 6;
        for x in 0..w {
            let idx = y * w + x;
            let native = xtrans.rgb_index_at(x, y);
            let g_c_f32 = out[idx][1];
            let g_c = f64::from(g_c_f32);
            for (ci, ch) in [0usize, 2usize].into_iter().enumerate() {
                if ch == native {
                    continue;
                }
                if interior_y
                    && x >= 2
                    && x + 2 < w
                    && let Some(st) = &stencil
                {
                    let cp = &st.chroma[py * 6 + (x % 6)][ci];
                    let n = usize::from(cp.len);
                    let mut acc = WeightedAcc::default();
                    for ti in 0..n {
                        let n_idx = idx.wrapping_add_signed(cp.p_off[ti]);
                        let c_n = f64::from(plane[n_idx]);
                        let g_n = f64::from(out[n_idx][1]);
                        let g_diff = (g_c - g_n).abs();
                        let est = rcd_chroma_est(c_n, g_n, g_c);
                        let weight =
                            1.0 / (f64::from(cp.d2[ti]) * (g_diff * g_diff + XTRANS_CHROMA_EPS_SQ));
                        acc.push(est, weight);
                    }
                    if let Some(v) = acc.finish() {
                        out[idx][ch] = v;
                        continue;
                    }
                }
                out[idx][ch] =
                    xtrans_chroma_pixel(plane, (w, h), xtrans, (x, y), ch, g_c_f32, |nx, ny| {
                        out[ny * w + nx][1]
                    });
            }
        }
    }
}

/// Derive linear `WB-camera -> linear sRGB (D65)` 3x3 matrix from DNG `ColorMatrix1` and `AsShotNeutral`
/// using Bradford chromatic adaptation to IEC 61966-2-1 D65 white.
pub fn camera_wb_to_linear_srgb(
    color_matrix_1: &[[f32; 3]; 3],
    as_shot_neutral: [f32; 3],
) -> ImgResult<[[f32; 3]; 3]> {
    let cm = [
        [
            f64::from(color_matrix_1[0][0]),
            f64::from(color_matrix_1[0][1]),
            f64::from(color_matrix_1[0][2]),
        ],
        [
            f64::from(color_matrix_1[1][0]),
            f64::from(color_matrix_1[1][1]),
            f64::from(color_matrix_1[1][2]),
        ],
        [
            f64::from(color_matrix_1[2][0]),
            f64::from(color_matrix_1[2][1]),
            f64::from(color_matrix_1[2][2]),
        ],
    ];
    let cam_to_xyz = invert_3x3_f64(&cm)?;
    let neutral = [
        f64::from(as_shot_neutral[0]),
        f64::from(as_shot_neutral[1]),
        f64::from(as_shot_neutral[2]),
    ];
    let xyz_n = mul_mat_vec(&cam_to_xyz, neutral);

    let cat = bradford_cat(xyz_n, D65_XYZ)?;

    // Exact IEC 61966-2-1 sRGB -> XYZ(D65) derived from primaries (0.64,0.33), (0.30,0.60), (0.15,0.06) and D65.
    let srgb_to_xyz = derive_srgb_to_xyz_d65()?;
    let xyz_to_srgb = invert_3x3_f64(&srgb_to_xyz)?;

    let diag_neutral = [
        [neutral[0], 0.0, 0.0],
        [0.0, neutral[1], 0.0],
        [0.0, 0.0, neutral[2]],
    ];
    let combined = mul_mat_mat(
        &xyz_to_srgb,
        &mul_mat_mat(&cat, &mul_mat_mat(&cam_to_xyz, &diag_neutral)),
    );

    let out = [
        [
            combined[0][0] as f32,
            combined[0][1] as f32,
            combined[0][2] as f32,
        ],
        [
            combined[1][0] as f32,
            combined[1][1] as f32,
            combined[1][2] as f32,
        ],
        [
            combined[2][0] as f32,
            combined[2][1] as f32,
            combined[2][2] as f32,
        ],
    ];
    validate_color_matrix_3x3(&out)?;
    Ok(out)
}

/// Exact IEC 61966-2-1 D65 white point (`x=0.3127, y=0.3290, Y=1.0`).
pub(crate) const D65_XYZ: [f64; 3] = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];

/// Compute the 3×3 Bradford chromatic adaptation matrix mapping `src_xyz` to `dst_xyz`.
pub(crate) fn bradford_cat(src_xyz: [f64; 3], dst_xyz: [f64; 3]) -> ImgResult<[[f64; 3]; 3]> {
    const BRADFORD: [[f64; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let bradford_inv = invert_3x3_f64(&BRADFORD)?;
    let cone_src = mul_mat_vec(&BRADFORD, src_xyz);
    let cone_dst = mul_mat_vec(&BRADFORD, dst_xyz);
    for (i, &c) in cone_src.iter().enumerate() {
        if !c.is_finite() || c.abs() < 1e-9 {
            return Err(ImgError::malformed(
                format!(
                    "degenerate white point cone response[{i}] from ColorMatrix1 + AsShotNeutral"
                ),
                None,
            ));
        }
    }
    let scale = [
        [cone_dst[0] / cone_src[0], 0.0, 0.0],
        [0.0, cone_dst[1] / cone_src[1], 0.0],
        [0.0, 0.0, cone_dst[2] / cone_src[2]],
    ];
    Ok(mul_mat_mat(&bradford_inv, &mul_mat_mat(&scale, &BRADFORD)))
}

pub(crate) fn derive_srgb_to_xyz_d65() -> ImgResult<[[f64; 3]; 3]> {
    derive_rgb_to_xyz((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), D65_XYZ)
}

pub(crate) fn derive_rgb_to_xyz(
    r: (f64, f64),
    g: (f64, f64),
    b: (f64, f64),
    white_xyz: [f64; 3],
) -> ImgResult<[[f64; 3]; 3]> {
    let (xr, yr) = r;
    let (xg, yg) = g;
    let (xb, yb) = b;
    let primaries = [
        [xr / yr, xg / yg, xb / yb],
        [1.0, 1.0, 1.0],
        [
            (1.0 - xr - yr) / yr,
            (1.0 - xg - yg) / yg,
            (1.0 - xb - yb) / yb,
        ],
    ];
    let inv_p = invert_3x3_f64(&primaries)?;
    let s = mul_mat_vec(&inv_p, white_xyz);
    Ok([
        [
            primaries[0][0] * s[0],
            primaries[0][1] * s[1],
            primaries[0][2] * s[2],
        ],
        [
            primaries[1][0] * s[0],
            primaries[1][1] * s[1],
            primaries[1][2] * s[2],
        ],
        [
            primaries[2][0] * s[0],
            primaries[2][1] * s[1],
            primaries[2][2] * s[2],
        ],
    ])
}

pub(crate) fn invert_3x3_f64(m: &[[f64; 3]; 3]) -> ImgResult<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-12 {
        return Err(ImgError::malformed("3x3 color matrix is singular", None));
    }
    let inv_det = 1.0 / det;
    Ok([
        [
            c00 * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            c01 * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            c02 * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ])
}

pub(crate) fn mul_mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(crate) fn mul_mat_mat(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_bayer_tiled_matches_untiled_and_caps_scratch() {
        let s256 =
            streaming_bayer_scratch_bytes(256, 8, DemosaicAlgorithm::MalvarHeCutler).unwrap();
        let s2048 =
            streaming_bayer_scratch_bytes(2048, 8, DemosaicAlgorithm::MalvarHeCutler).unwrap();
        // Only the 5-row f32 ring grows past STREAM_TILE_PX (256); output tile stays 4 KiB.
        assert_eq!(s2048 - s256, (2048 - 256) * 5 * 4);

        let budget = ResourceBudget::default();
        let h = 6usize;
        for alg in [
            DemosaicAlgorithm::MalvarHeCutler,
            DemosaicAlgorithm::Bilinear,
        ] {
            let params = DevelopParams {
                algorithm: alg,
                black_level: [64.0, 64.0, 64.0, 64.0],
                white_level: [65535.0; 4],
                as_shot_neutral: [0.5, 1.0, 0.7],
                color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                clamp_output: true,
                smart_raw: SmartRawOptions::default(),
            };
            for w in [2usize, 3, 4, 5, 255, 256, 257, 511, 512, 513] {
                let samples: Vec<u16> = (0..w * h)
                    .map(|i| ((i.wrapping_mul(2654435761) >> 16) & 0xFFFF) as u16)
                    .collect();
                let prep = PreparedBayerDevelop::new(CfaPattern::Rggb, &params, false).unwrap();
                let mut dev = StreamingBayerDeveloper::new(w, h, prep, &budget).unwrap();
                let mut out_bytes = Vec::with_capacity(w * h * 16);
                for y in 0..h {
                    dev.push_row(&samples[y * w..(y + 1) * w], &mut out_bytes);
                }
                assert_eq!(out_bytes.len(), w * h * 16);

                let prep2 = PreparedBayerDevelop::new(CfaPattern::Rggb, &params, false).unwrap();
                let mut ring = StreamingBayerRing::new(w, h, prep2, &budget).unwrap();
                let mut tile_px = vec![[0.0f32; 4]; w.min(STREAM_TILE_PX)];
                let mut out_px = Vec::with_capacity(w * h);
                for y in 0..h {
                    ring.push_row_pixels(&samples[y * w..(y + 1) * w], &mut tile_px, &mut out_px);
                }
                assert_eq!(out_px.len(), w * h);
                for (i, px) in out_px.iter().enumerate() {
                    let mut exp = [0u8; 16];
                    write_rgba_ne(&mut exp, *px);
                    assert_eq!(&out_bytes[i * 16..i * 16 + 16], &exp, "w={w} i={i}");
                }

                // Compare a still-resident interior row (MHC keeps 5 rows 1..=5; Bilinear keeps 3 rows 3..=5).
                let y = if alg == DemosaicAlgorithm::Bilinear {
                    4usize
                } else {
                    3usize
                };
                let (row_is_red, even_is_chroma) = ring.prep.row_flags[y & 1];
                let mut untiled = vec![[0.0f32; 4]; w];
                if alg == DemosaicAlgorithm::Bilinear {
                    bilinear_develop_row_pixels(
                        [ring.row_slice(3), ring.row_slice(4), ring.row_slice(5)],
                        &mut untiled,
                        row_is_red,
                        even_is_chroma,
                        &ring.prep.matrix,
                        ring.prep.clamp_output,
                    );
                } else {
                    mhc_develop_row_dispatch(
                        [
                            ring.row_slice(1),
                            ring.row_slice(2),
                            ring.row_slice(3),
                            ring.row_slice(4),
                            ring.row_slice(5),
                        ],
                        &mut untiled,
                        row_is_red,
                        even_is_chroma,
                        &ring.prep.matrix,
                        ring.prep.clamp_output,
                    );
                }
                for x in 0..w {
                    assert_eq!(
                        out_px[y * w + x].map(f32::to_bits),
                        untiled[x].map(f32::to_bits),
                        "alg={alg:?} w={w} x={x}"
                    );
                }
            }
        }
    }
}
