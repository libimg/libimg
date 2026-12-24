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
use crate::unpack::{
    CfaChannel, RawMosaicBuffer, bayer_channel_at, bayer_phase_index, validate_bayer_pattern,
};

/// Bayer CFA demosaicing algorithm selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DemosaicAlgorithm {
    /// Bilinear 2x2 neighborhood interpolation.
    Bilinear,
    /// Malvar-He-Cutler (2004) 5x5 gradient-corrected linear interpolation.
    #[default]
    MalvarHeCutler,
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
        Self {
            algorithm: DemosaicAlgorithm::MalvarHeCutler,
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
            algorithm: DemosaicAlgorithm::MalvarHeCutler,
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

/// Demosaic a [`RawMosaicBuffer`] directly into linear sensor-space `[R, G, B, 1.0]` `f32`
/// pixels (normalized to `[0.0, 1.0]` against `2^bit_depth - 1`, without white-balance scaling or
/// XYZ/sRGB color matrix conversion). Use [`develop_raw_pixels`] or [`develop_raw`] for full
/// camera-to-sRGB development.
pub fn demosaic_bayer(
    mosaic: &RawMosaicBuffer,
    algorithm: DemosaicAlgorithm,
    budget: &ResourceBudget,
) -> ImgResult<Vec<[f32; 4]>> {
    budget.validate()?;
    let w = mosaic.width();
    let h = mosaic.height();
    let pattern = mosaic.pattern()?;
    let px_u64 = budget.check_dimensions(w, h)?;
    let norm_bytes = px_u64
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("demosaic_norm_bytes", Some(px_u64), Some(4)))?;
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
    demosaic_normalized_plane(&norm, w as usize, h as usize, pattern, algorithm, &mut out)?;
    Ok(out)
}

/// Develop a [`RawMosaicBuffer`] through black/white normalization, white balance,
/// Bayer demosaicing, and DNG `ColorMatrix1` + Bradford chromatic adaptation into a
/// linear `RGBA_F32` pixel buffer (`ChannelLayout::Rgba`, `SampleType::F32`).
pub fn develop_raw_pixels(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    budget: &ResourceBudget,
) -> ImgResult<Vec<[f32; 4]>> {
    budget.validate()?;
    params.validate()?;
    let pattern = mosaic.pattern()?;
    validate_bayer_pattern(pattern)?;

    let w = mosaic.width();
    let h = mosaic.height();
    let px_u64 = budget.check_dimensions(w, h)?;
    let rgba_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("develop_raw_rgba_bytes", Some(px_u64), Some(16)))?;
    // Account for normalized scratch plane (4 bytes/px) + output RGBA f32 (16 bytes/px).
    let scratch_bytes = px_u64
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("develop_raw_scratch_bytes", Some(px_u64), Some(4)))?;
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

    for y in 0..h {
        let row_off = (y as usize) * w_usize;
        for x in 0..w {
            let phase = bayer_phase_index(x, y);
            let ch = bayer_channel_at(pattern, x, y)?;
            let raw = f32::from(mosaic.samples[row_off + (x as usize)]);
            let lin = ((raw - params.black_level[phase]) * inv_span[phase]).max(0.0);
            let wb_px = eval_white_balance(wb_gains, [lin, lin, lin, 1.0]);
            norm.push(wb_px[ch.rgb_index()]);
        }
    }

    let mut out = vec![[0.0f32, 0.0, 0.0, 1.0]; expected_px];
    demosaic_normalized_plane(&norm, w_usize, h_usize, pattern, params.algorithm, &mut out)?;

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
    algorithm: DemosaicAlgorithm,
    out: &mut [[f32; 4]],
) -> ImgResult<()> {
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
            };
            out[y * w + x] = [rgb[0], rgb[1], rgb[2], 1.0];
        }
    }
    Ok(())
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
