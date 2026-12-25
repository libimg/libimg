use libimg_core::{
    AlphaMode, CfaPattern, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    PixelFormat, Primaries, ResourceBudget, TransferFn,
};
use libimg_ops::point::{
    eval_color_matrix_3x3, eval_white_balance, validate_color_matrix_3x3, validate_white_balance,
};
use serde::{Deserialize, Serialize};

use crate::camera::{CameraProfile, det_3x3};
use crate::dng::DngMetadata;
use crate::formats::CameraRawMetadata;
use crate::unpack::{
    CfaChannel, RawMosaicBuffer, XTransPattern, bayer_channel_at, bayer_phase_index,
    validate_bayer_pattern, validate_cfa_pattern,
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
    /// Clean-room inverse-distance-weighted neighborhood interpolation for 6x6 X-Trans mosaics.
    XTransBilinear,
    /// Clean-room two-pass directional green + edge-aware ratio-corrected chroma interpolation
    /// for 6x6 X-Trans mosaics.
    XTransDirectional,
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
            Self::Rcd => 4, // `vh_dir` f32 plane
            Self::Bilinear
            | Self::MalvarHeCutler
            | Self::XTransBilinear
            | Self::XTransDirectional => 0,
        }
    }

    /// Validate that this algorithm is compatible with `pattern`.
    pub fn validate_for_pattern(self, pattern: CfaPattern) -> ImgResult<()> {
        validate_cfa_pattern(pattern)?;
        match (pattern, self) {
            (
                CfaPattern::Rggb | CfaPattern::Bggr | CfaPattern::Grbg | CfaPattern::Gbrg,
                Self::Bilinear | Self::MalvarHeCutler | Self::Rcd,
            )
            | (CfaPattern::XTrans6x6, Self::XTransBilinear | Self::XTransDirectional) => Ok(()),
            _ => Err(ImgError::unsupported(
                format!("demosaic algorithm {self:?} is incompatible with CFA pattern {pattern:?}"),
                None,
            )),
        }
    }
}

/// Parameters controlling sensor linearization, white balance, demosaicing, and color transform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevelopParams {
    pub algorithm: DemosaicAlgorithm,
    pub black_level: [f32; 4],
    pub white_level: [f32; 4],
    pub as_shot_neutral: [f32; 3],
    pub color_matrix_1: [[f32; 3]; 3],
    pub clamp_output: bool,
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
        })
    }

    /// Build develop parameters from decoded [`DngMetadata`], filling missing tags from `fallback` or bit-depth defaults.
    pub fn from_dng_metadata(
        meta: &DngMetadata,
        fallback: Option<&CameraProfile>,
    ) -> ImgResult<Self> {
        let default_white = ((1u32 << meta.bit_depth.bits().min(16)) - 1) as f32;
        let black_level = meta
            .black_level
            .or_else(|| fallback.map(|p| p.black_level))
            .unwrap_or([0.0; 4]);
        let white_level = meta
            .white_level
            .or_else(|| fallback.map(|p| p.white_level))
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
            algorithm: DemosaicAlgorithm::MalvarHeCutler,
            black_level,
            white_level,
            as_shot_neutral,
            color_matrix_1,
            clamp_output: true,
        };
        params.validate()?;
        Ok(params)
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
    validate_bayer_pattern(mosaic.pattern()?)?;
    demosaic_cfa(mosaic, algorithm, budget)
}

/// Demosaic a 6×6 X-Trans [`RawMosaicBuffer`] directly into linear sensor-space `[R, G, B, 1.0]`
/// `f32` pixels (normalized to `[0.0, 1.0]` against `2^bit_depth - 1`).
pub fn demosaic_xtrans(
    mosaic: &RawMosaicBuffer,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
) -> ImgResult<Vec<[f32; 4]>> {
    let pattern = mosaic.pattern()?;
    if pattern != CfaPattern::XTrans6x6 {
        return Err(ImgError::unsupported(
            format!("X-Trans 6x6 CFA pattern required, got {pattern:?}"),
            None,
        ));
    }
    demosaic_cfa(mosaic, algorithm, budget)
}

/// Demosaic a 2×2 Bayer or 6×6 X-Trans [`RawMosaicBuffer`] directly into linear sensor-space
/// `[R, G, B, 1.0]` `f32` pixels (normalized to `[0.0, 1.0]` against `2^bit_depth - 1`).
pub fn demosaic_cfa(
    mosaic: &RawMosaicBuffer,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
) -> ImgResult<Vec<[f32; 4]>> {
    budget.validate()?;
    let w = mosaic.width();
    let h = mosaic.height();
    let pattern = mosaic.pattern()?;
    algorithm.validate_for_pattern(pattern)?;
    let px_u64 = budget.check_dimensions(w, h)?;
    let scratch_bpp = 4u64 + algorithm.extra_scratch_bytes_per_pixel();
    let norm_bytes = px_u64.checked_mul(scratch_bpp).ok_or_else(|| {
        ImgError::overflow("demosaic_norm_bytes", Some(px_u64), Some(scratch_bpp))
    })?;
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
    let mut norm = Vec::with_capacity(expected_px);
    for &s in &mosaic.samples {
        norm.push((f32::from(s) * inv_scale).clamp(0.0, 1.0));
    }

    let mut out = vec![[0.0f32, 0.0, 0.0, 1.0]; expected_px];
    demosaic_normalized_plane(
        &norm,
        w as usize,
        h as usize,
        pattern,
        mosaic.xtrans_pattern(),
        algorithm,
        &mut out,
    )?;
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
    // Account for normalized scratch plane (4 B/px) + algorithm scratch + output RGBA f32 (16 B/px).
    let scratch_bpp = 4u64 + params.algorithm.extra_scratch_bytes_per_pixel();
    let scratch_bytes = px_u64.checked_mul(scratch_bpp).ok_or_else(|| {
        ImgError::overflow("develop_raw_scratch_bytes", Some(px_u64), Some(scratch_bpp))
    })?;
    let total_live = rgba_bytes.checked_add(scratch_bytes).ok_or_else(|| {
        ImgError::overflow(
            "develop_raw_live_bytes",
            Some(rgba_bytes),
            Some(scratch_bytes),
        )
    })?;
    budget.check_alloc_bytes(total_live)?;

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

    let mut norm = Vec::with_capacity(expected_px);
    let w_usize = w as usize;
    let h_usize = h as usize;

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

    let mut out = vec![[0.0f32, 0.0, 0.0, 1.0]; expected_px];
    demosaic_normalized_plane(
        &norm,
        w_usize,
        h_usize,
        pattern,
        xtrans,
        params.algorithm,
        &mut out,
    )?;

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

/// Develop a [`RawMosaicBuffer`] into linear `RGBA_F32` image bytes paired with [`ImageSpec`].
pub fn develop_raw(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    let px_u64 = budget.check_dimensions(mosaic.width(), mosaic.height())?;
    let peak_bytes = px_u64
        .checked_mul(32)
        .ok_or_else(|| ImgError::overflow("develop_raw_peak_bytes", Some(px_u64), Some(32)))?;
    budget.check_alloc_bytes(peak_bytes)?;

    let pixels = develop_raw_pixels(mosaic, params, budget)?;
    let mut spec = ImageSpec::new(mosaic.width(), mosaic.height(), PixelFormat::RGBA_F32)?;
    spec.color = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Linear,
        alpha: AlphaMode::Opaque,
        cicp: None,
        icc_profile: None,
    };
    let mut bytes = Vec::with_capacity(pixels.len() * 16);
    for px in pixels {
        for ch in px {
            bytes.extend_from_slice(&ch.to_ne_bytes());
        }
    }
    let mut caps = mosaic.capabilities;
    caps.max_bit_depth = 32;
    Ok((spec, caps, bytes))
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
    w: usize,
    h: usize,
    pattern: CfaPattern,
    xtrans: Option<XTransPattern>,
    algorithm: DemosaicAlgorithm,
    out: &mut [[f32; 4]],
) -> ImgResult<()> {
    algorithm.validate_for_pattern(pattern)?;
    if pattern == CfaPattern::XTrans6x6 {
        let xp = xtrans.unwrap_or(XTransPattern::STANDARD);
        match algorithm {
            DemosaicAlgorithm::XTransBilinear => demosaic_xtrans_bilinear(plane, w, h, &xp, out),
            DemosaicAlgorithm::XTransDirectional => {
                demosaic_xtrans_directional(plane, w, h, &xp, out)
            }
            _ => {
                return Err(ImgError::unsupported(
                    format!("demosaic algorithm {algorithm:?} requires a 2x2 Bayer pattern"),
                    None,
                ));
            }
        }
        return Ok(());
    }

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

    if algorithm == DemosaicAlgorithm::Rcd {
        return demosaic_rcd(plane, w, h, pattern, out);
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
                | DemosaicAlgorithm::XTransBilinear
                | DemosaicAlgorithm::XTransDirectional => {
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
fn demosaic_rcd(
    plane: &[f32],
    w: usize,
    h: usize,
    pattern: CfaPattern,
    out: &mut [[f32; 4]],
) -> ImgResult<()> {
    const EPS: f64 = 1e-5;
    let tap = |cx: usize, cy: usize, dx: isize, dy: isize| -> f64 {
        let sx = mirror_bayer(cx as isize + dx, w);
        let sy = mirror_bayer(cy as isize + dy, h);
        f64::from(plane[sy * w + sx])
    };

    // Pass 1: directional V/H discrimination map (0.0 = vertical, 1.0 = horizontal).
    let mut vh_dir = vec![0.5f32; w * h];
    for y in 0..h {
        for x in 0..w {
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
            vh_dir[y * w + x] = safe_disc(v_stat, h_stat) as f32;
        }
    }

    let tap_vh = |cx: usize, cy: usize, dx: isize, dy: isize| -> f64 {
        let sx = mirror_bayer(cx as isize + dx, w);
        let sy = mirror_bayer(cy as isize + dy, h);
        f64::from(vh_dir[sy * w + sx])
    };

    // Pass 2: seed native channels and interpolate green at R/B sites.
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let ch = bayer_channel_at(pattern, x as u32, y as u32)?;
            let raw = plane[idx];
            match ch {
                CfaChannel::GreenOnRedRow | CfaChannel::GreenOnBlueRow => {
                    out[idx] = [0.0, raw, 0.0, 1.0];
                }
                CfaChannel::Red | CfaChannel::Blue => {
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

                    let vh = 0.5 * f64::from(vh_dir[idx])
                        + 0.125
                            * (tap_vh(x, y, 0, -1)
                                + tap_vh(x, y, 0, 1)
                                + tap_vh(x, y, -1, 0)
                                + tap_vh(x, y, 1, 0));
                    let g = clamp_finite_f32(lerp_exact(v_est, h_est, vh));
                    out[idx] = if ch == CfaChannel::Red {
                        [raw, g, 0.0, 1.0]
                    } else {
                        [0.0, g, raw, 1.0]
                    };
                }
            }
        }
    }

    // Pass 3: interpolate B at R sites and R at B sites along P (NW-SE) / Q (NE-SW) diagonals.
    for y in 0..h {
        for x in 0..w {
            let ch = bayer_channel_at(pattern, x as u32, y as u32)?;
            let target = match ch {
                CfaChannel::Red => 2usize,
                CfaChannel::Blue => 0usize,
                CfaChannel::GreenOnRedRow | CfaChannel::GreenOnBlueRow => continue,
            };
            let idx = y * w + x;
            let g_at = |dx: isize, dy: isize| -> f64 {
                let sx = mirror_bayer(x as isize + dx, w);
                let sy = mirror_bayer(y as isize + dy, h);
                f64::from(out[sy * w + sx][1])
            };
            let g_c = f64::from(out[idx][1]);
            let (c_nw, g_nw) = (tap(x, y, -1, -1), g_at(-1, -1));
            let (c_se, g_se) = (tap(x, y, 1, 1), g_at(1, 1));
            let (c_ne, g_ne) = (tap(x, y, 1, -1), g_at(1, -1));
            let (c_sw, g_sw) = (tap(x, y, -1, 1), g_at(-1, 1));

            let p_mid = 0.5 * (c_nw - c_se).abs();
            let q_mid = 0.5 * (c_ne - c_sw).abs();
            let nw_grad = EPS + (g_c - g_nw).abs() + (g_nw - g_at(-2, -2)).abs() + p_mid;
            let se_grad = EPS + (g_c - g_se).abs() + (g_se - g_at(2, 2)).abs() + p_mid;
            let ne_grad = EPS + (g_c - g_ne).abs() + (g_ne - g_at(2, -2)).abs() + q_mid;
            let sw_grad = EPS + (g_c - g_sw).abs() + (g_sw - g_at(-2, 2)).abs() + q_mid;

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
        }
    }

    // Pass 4: interpolate R and B at G sites from the four populated cardinal R/B neighbors.
    // All four cardinal neighbors have opposite (x + y) parity, so reads and writes are disjoint.
    for y in 0..h {
        for x in 0..w {
            let ch = bayer_channel_at(pattern, x as u32, y as u32)?;
            if !matches!(ch, CfaChannel::GreenOnRedRow | CfaChannel::GreenOnBlueRow) {
                continue;
            }
            let idx = y * w + x;
            let in_idx = mirror_bayer(y as isize - 1, h) * w + x;
            let is_idx = mirror_bayer(y as isize + 1, h) * w + x;
            let iw_idx = y * w + mirror_bayer(x as isize - 1, w);
            let ie_idx = y * w + mirror_bayer(x as isize + 1, w);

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
        }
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

fn demosaic_xtrans_bilinear(
    plane: &[f32],
    w: usize,
    h: usize,
    xtrans: &XTransPattern,
    out: &mut [[f32; 4]],
) {
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let native = xtrans.rgb_index_at(x, y);
            let mut rgb = [0.0f32; 3];
            for (ch, dst) in rgb.iter_mut().enumerate() {
                *dst = if ch == native {
                    plane[idx]
                } else {
                    xtrans_idw_sample(plane, w, h, xtrans, x, y, ch)
                };
            }
            out[idx] = [rgb[0], rgb[1], rgb[2], 1.0];
        }
    }
}

fn demosaic_xtrans_directional(
    plane: &[f32],
    w: usize,
    h: usize,
    xtrans: &XTransPattern,
    out: &mut [[f32; 4]],
) {
    const EPS_SQ: f64 = 1e-8;
    const CHROMA_EPS_SQ: f64 = 1e-6;
    const DIRS: [(isize, isize, f64); 4] = [
        (1, 0, 1.0),
        (0, 1, 1.0),
        (1, 1, std::f64::consts::SQRT_2),
        (1, -1, std::f64::consts::SQRT_2),
    ];

    let find_along = |x: usize, y: usize, dx: isize, dy: isize, ch: usize, max_step: isize| {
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

    // Pass 1: directional green reconstruction into `out[*][1]`.
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let native = xtrans.rgb_index_at(x, y);
            let raw = plane[idx];
            if native == 1 {
                out[idx] = [0.0, raw, 0.0, 1.0];
                continue;
            }
            let c = f64::from(raw);
            let mut acc = WeightedAcc::default();
            for &(dx, dy, step_len) in &DIRS {
                let (Some((s_neg, g_neg)), Some((s_pos, g_pos))) = (
                    find_along(x, y, -dx, -dy, 1, 2),
                    find_along(x, y, dx, dy, 1, 2),
                ) else {
                    continue;
                };
                let span = s_neg + s_pos;
                let g_est = lerp_exact(g_neg, g_pos, s_neg / span);
                let mut grad = (g_pos - g_neg).abs() / (span * step_len);
                if let Some((sc, cn)) = find_along(x, y, -dx, -dy, native, 3) {
                    grad += 0.5 * (c - cn).abs() / (sc * step_len);
                }
                if let Some((sc, cp)) = find_along(x, y, dx, dy, native, 3) {
                    grad += 0.5 * (c - cp).abs() / (sc * step_len);
                }
                let dist_penalty = 0.5 * span * step_len;
                let weight = 1.0 / (dist_penalty * (grad * grad + EPS_SQ));
                acc.push(g_est, weight);
            }
            let g = acc
                .finish()
                .unwrap_or_else(|| xtrans_idw_sample(plane, w, h, xtrans, x, y, 1));
            out[idx] = if native == 0 {
                [raw, g, 0.0, 1.0]
            } else {
                [0.0, g, raw, 1.0]
            };
        }
    }

    // Pass 2: edge-aware ratio-corrected R and B using the complete green plane.
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let native = xtrans.rgb_index_at(x, y);
            let g_c = f64::from(out[idx][1]);
            for ch in [0usize, 2usize] {
                if ch == native {
                    continue;
                }
                let mut resolved = None;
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
                            let n_idx = ny * w + nx;
                            let c_n = f64::from(plane[n_idx]);
                            let g_n = f64::from(out[n_idx][1]);
                            let g_diff = (g_c - g_n).abs();
                            let est = rcd_chroma_est(c_n, g_n, g_c);
                            let weight = 1.0 / (d2 * (g_diff * g_diff + CHROMA_EPS_SQ));
                            acc.push(est, weight);
                        }
                    }
                    if let Some(v) = acc.finish() {
                        resolved = Some(v);
                        break;
                    }
                }
                out[idx][ch] = resolved.unwrap_or(out[idx][1]);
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

    // Bradford cone response matrix and its inverse.
    const BRADFORD: [[f64; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let bradford_inv = invert_3x3_f64(&BRADFORD)?;

    // Exact IEC 61966-2-1 D65 white point (x=0.3127, y=0.3290, Y=1.0).
    const D65_XYZ: [f64; 3] = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
    let cone_src = mul_mat_vec(&BRADFORD, xyz_n);
    let cone_dst = mul_mat_vec(&BRADFORD, D65_XYZ);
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
    let cat = mul_mat_mat(&bradford_inv, &mul_mat_mat(&scale, &BRADFORD));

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

fn derive_srgb_to_xyz_d65() -> ImgResult<[[f64; 3]; 3]> {
    const XR: f64 = 0.64;
    const YR: f64 = 0.33;
    const XG: f64 = 0.30;
    const YG: f64 = 0.60;
    const XB: f64 = 0.15;
    const YB: f64 = 0.06;
    const D65: [f64; 3] = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];

    let primaries = [
        [XR / YR, XG / YG, XB / YB],
        [1.0, 1.0, 1.0],
        [
            (1.0 - XR - YR) / YR,
            (1.0 - XG - YG) / YG,
            (1.0 - XB - YB) / YB,
        ],
    ];
    let inv_p = invert_3x3_f64(&primaries)?;
    let s = mul_mat_vec(&inv_p, D65);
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

fn invert_3x3_f64(m: &[[f64; 3]; 3]) -> ImgResult<[[f64; 3]; 3]> {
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

fn mul_mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mul_mat_mat(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}
