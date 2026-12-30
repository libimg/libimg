#![forbid(unsafe_code)]

//! Modular, zero-unsafe image operators for `libimg`:
//! - [`point`]: exposure, white balance, color matrices, levels, gamma, FMA, clamp, invert, threshold, 1D LUT
//! - [`color`]: sRGB/linear EOTF, Rec.709 luma, premul/unpremul, swizzle, depth convert, dither
//! - [`spatial`]: box blur, separable Gaussian, Sobel, 3x3 convolution, flip, rotate90, crop, bilinear/bicubic/Lanczos-3 resize
//! - [`compose`]: mask lerp and premultiplied Porter-Duff compositing (`Over`, `In`, `Out`, `Screen`, `Multiply`)
//! - [`tonemap`]: scene-referred global (`Reinhard`, `Aces`, `AgX`, `Filmic`) and edge-aware local tone mapping
//! - [`registry`]: built-in operator registration for [`OpRegistry`](libimg_core::OpRegistry)

pub mod color;
pub mod compose;
pub mod icc;
pub mod point;
pub mod registry;
pub mod spatial;
pub mod tonemap;

pub use compose::PorterDuff;
pub use icc::{
    ClutInterpolation, ColorOp, ColorProfile, ColorTransform, ColorTransformOptions,
    ProfileColorSpace, RenderingIntent, apply_color_op_rgba_f32,
    estimate_color_transform_scratch_bytes,
};
pub use point::Lut1D;
pub use registry::register_builtin_ops;
pub use spatial::{
    BorderMode, ResampleFilter, ResampleTable, SpatialOp, ZERO_TAP_INDEX, crop_rgba_f32_in_place,
    gaussian_kernel_1d,
};
pub use tonemap::{
    DEFAULT_TONE_MAP_CHROMA_PRESERVE, DEFAULT_TONE_MAP_WHITE_POINT, LocalToneMapParams,
    MAX_LOCAL_TONE_MAP_RADIUS, PreparedToneMap, ToneMapCurve, ToneMapParams,
    apply_local_tone_map_rgba_f32, apply_tone_map_rgba_f32, eval_tone_map, validate_tone_map,
};

use libimg_core::{ImgError, ImgResult, SampleType};
use serde::{Deserialize, Serialize};

/// High-level operator category metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    Point,
    Color,
    Spatial,
    Compose,
}

/// Typed, zero-DSL image pixel operation (pointwise, color, or single-image mask blend).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    Add {
        value: [f32; 4],
    },
    Mul {
        value: [f32; 4],
    },
    Fma {
        mul: [f32; 4],
        add: [f32; 4],
    },
    Clamp {
        min: [f32; 4],
        max: [f32; 4],
    },
    Gamma {
        gamma: [f32; 4],
    },
    Levels {
        in_min: [f32; 4],
        in_max: [f32; 4],
        gamma: [f32; 4],
        out_min: [f32; 4],
        out_max: [f32; 4],
    },
    Exposure {
        ev: f32,
    },
    WhiteBalance {
        scales: [f32; 3],
    },
    ColorMatrix3x3 {
        matrix: [[f32; 3]; 3],
    },
    ColorMatrix4x4 {
        matrix: [[f32; 4]; 4],
    },
    Invert,
    Threshold {
        threshold: [f32; 4],
        low: [f32; 4],
        high: [f32; 4],
        #[serde(default)]
        preserve_alpha: bool,
    },
    Lut1D {
        table: Vec<f32>,
    },
    SrgbToLinear,
    LinearToSrgb,
    RgbToLuma,
    Premul,
    Unpremul,
    Swizzle {
        order: [u8; 4],
    },
    DepthConvert {
        from: SampleType,
        to: SampleType,
    },
    Dither {
        levels: u16,
        seed: u64,
    },
    ToneMap {
        #[serde(default)]
        curve: ToneMapCurve,
        #[serde(default)]
        exposure_ev: f32,
        #[serde(default = "tonemap::default_white_point")]
        white_point: f32,
        #[serde(default = "tonemap::default_chroma_preserve")]
        chroma_preserve: f32,
    },
    MaskLerp {
        target: [f32; 4],
        amount: f32,
    },
}

impl Op {
    /// Convenience constructor for a uniform binary RGB threshold preserving alpha.
    pub const fn threshold_scalar(threshold: f32) -> Self {
        Self::Threshold {
            threshold: [threshold, threshold, threshold, 0.0],
            low: [0.0, 0.0, 0.0, 0.0],
            high: [1.0, 1.0, 1.0, 1.0],
            preserve_alpha: true,
        }
    }

    /// Convenience constructor for a scene-referred [`Op::ToneMap`] from [`ToneMapParams`].
    pub const fn tone_map(params: ToneMapParams) -> Self {
        Self::ToneMap {
            curve: params.curve,
            exposure_ev: params.exposure_ev,
            white_point: params.white_point,
            chroma_preserve: params.chroma_preserve,
        }
    }

    /// Operator category metadata.
    #[inline]
    pub const fn kind(&self) -> OpKind {
        match self {
            Self::Add { .. }
            | Self::Mul { .. }
            | Self::Fma { .. }
            | Self::Clamp { .. }
            | Self::Gamma { .. }
            | Self::Levels { .. }
            | Self::Exposure { .. }
            | Self::WhiteBalance { .. }
            | Self::ColorMatrix3x3 { .. }
            | Self::ColorMatrix4x4 { .. }
            | Self::Invert
            | Self::Threshold { .. }
            | Self::Lut1D { .. } => OpKind::Point,
            Self::SrgbToLinear
            | Self::LinearToSrgb
            | Self::RgbToLuma
            | Self::Premul
            | Self::Unpremul
            | Self::Swizzle { .. }
            | Self::DepthConvert { .. }
            | Self::Dither { .. }
            | Self::ToneMap { .. } => OpKind::Color,
            Self::MaskLerp { .. } => OpKind::Compose,
        }
    }

    /// Canonical registry identifier for this operator.
    #[inline]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::Add { .. } => "add",
            Self::Mul { .. } => "mul",
            Self::Fma { .. } => "fma",
            Self::Clamp { .. } => "clamp",
            Self::Gamma { .. } => "gamma",
            Self::Levels { .. } => "levels",
            Self::Exposure { .. } => "exposure",
            Self::WhiteBalance { .. } => "white_balance",
            Self::ColorMatrix3x3 { .. } => "color_matrix_3x3",
            Self::ColorMatrix4x4 { .. } => "color_matrix_4x4",
            Self::Invert => "invert",
            Self::Threshold { .. } => "threshold",
            Self::Lut1D { .. } => "lut_1d",
            Self::SrgbToLinear => "srgb_to_linear",
            Self::LinearToSrgb => "linear_to_srgb",
            Self::RgbToLuma => "rgb_to_luma",
            Self::Premul => "premul",
            Self::Unpremul => "unpremul",
            Self::Swizzle { .. } => "swizzle",
            Self::DepthConvert { .. } => "depth_convert",
            Self::Dither { .. } => "dither",
            Self::ToneMap { .. } => "tone_map",
            Self::MaskLerp { .. } => "mask_lerp",
        }
    }

    /// Spatial halo radius `(rx, ry)` required by this operator (`(0, 0)` for all pointwise ops).
    #[inline]
    pub const fn halo_radius(&self) -> (u32, u32) {
        (0, 0)
    }

    /// Validate op parameters at boundary construction/compilation time.
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Add { value } | Self::Mul { value } => point::check_finite_4(*value, "op_vec4"),
            Self::Gamma { gamma } => point::validate_gamma(*gamma),
            Self::Fma { mul, add } => {
                point::check_finite_4(*mul, "fma_mul")?;
                point::check_finite_4(*add, "fma_add")
            }
            Self::Clamp { min, max } => point::validate_clamp(*min, *max),
            Self::Levels {
                in_min,
                in_max,
                gamma,
                out_min,
                out_max,
            } => point::validate_levels(*in_min, *in_max, *gamma, *out_min, *out_max),
            Self::Exposure { ev } => point::validate_exposure(*ev),
            Self::WhiteBalance { scales } => point::validate_white_balance(*scales),
            Self::ColorMatrix3x3 { matrix } => point::validate_color_matrix_3x3(matrix),
            Self::ColorMatrix4x4 { matrix } => point::validate_color_matrix_4x4(matrix),
            Self::Threshold {
                threshold,
                low,
                high,
                ..
            } => point::validate_threshold(*threshold, *low, *high),
            Self::Lut1D { table } => point::validate_lut1d(table),
            Self::Invert
            | Self::SrgbToLinear
            | Self::LinearToSrgb
            | Self::RgbToLuma
            | Self::Premul
            | Self::Unpremul
            | Self::DepthConvert { .. } => Ok(()),
            Self::Swizzle { order } => color::validate_swizzle(*order),
            Self::Dither { levels, .. } => color::validate_dither(*levels),
            Self::ToneMap {
                curve,
                exposure_ev,
                white_point,
                chroma_preserve,
            } => tonemap::validate_tone_map(ToneMapParams {
                curve: *curve,
                exposure_ev: *exposure_ev,
                white_point: *white_point,
                chroma_preserve: *chroma_preserve,
            }),
            Self::MaskLerp { target, amount } => compose::validate_mask_lerp(*target, *amount),
        }
    }

    /// Evaluate a single RGBA `f32` pixel at `(x, y)` with zero heap allocations.
    #[inline]
    pub fn eval_pixel(&self, x: u32, y: u32, px: [f32; 4]) -> [f32; 4] {
        match self {
            Self::Add { value } => point::eval_add(*value, px),
            Self::Mul { value } => point::eval_mul(*value, px),
            Self::Fma { mul, add } => point::eval_fma(*mul, *add, px),
            Self::Clamp { min, max } => point::eval_clamp(*min, *max, px),
            Self::Gamma { gamma } => point::eval_gamma(*gamma, px),
            Self::Levels {
                in_min,
                in_max,
                gamma,
                out_min,
                out_max,
            } => point::eval_levels(*in_min, *in_max, *gamma, *out_min, *out_max, px),
            Self::Exposure { ev } => point::eval_exposure(*ev, px),
            Self::WhiteBalance { scales } => point::eval_white_balance(*scales, px),
            Self::ColorMatrix3x3 { matrix } => point::eval_color_matrix_3x3(matrix, px),
            Self::ColorMatrix4x4 { matrix } => point::eval_color_matrix_4x4(matrix, px),
            Self::Invert => point::eval_invert(px),
            Self::Threshold {
                threshold,
                low,
                high,
                preserve_alpha,
            } => point::eval_threshold(*threshold, *low, *high, *preserve_alpha, px),
            Self::Lut1D { table } => point::eval_lut1d(table, px),
            Self::SrgbToLinear => color::eval_srgb_to_linear(px),
            Self::LinearToSrgb => color::eval_linear_to_srgb(px),
            Self::RgbToLuma => color::eval_rgb_to_luma(px),
            Self::Premul => color::eval_premul(px),
            Self::Unpremul => color::eval_unpremul(px),
            Self::Swizzle { order } => color::eval_swizzle(*order, px),
            Self::DepthConvert { from, to } => color::eval_depth_convert(*from, *to, px),
            Self::Dither { levels, seed } => color::eval_dither(x, y, *levels, *seed, px),
            Self::ToneMap {
                curve,
                exposure_ev,
                white_point,
                chroma_preserve,
            } => tonemap::eval_tone_map(
                ToneMapParams {
                    curve: *curve,
                    exposure_ev: *exposure_ev,
                    white_point: *white_point,
                    chroma_preserve: *chroma_preserve,
                },
                px,
            ),
            Self::MaskLerp { target, amount } => compose::eval_mask_lerp(px, *target, *amount),
        }
    }

    /// Evaluate this op in-place over a horizontal span starting at `(x_start, y)` with zero heap allocations.
    #[inline]
    pub fn eval_span_inplace(&self, y: u32, x_start: u32, rgba: &mut [[f32; 4]]) {
        match self {
            Self::Exposure { ev } => {
                let s = 2.0f32.powf(*ev);
                for px in rgba.iter_mut() {
                    *px = [px[0] * s, px[1] * s, px[2] * s, px[3]];
                }
            }
            Self::Levels {
                in_min,
                in_max,
                gamma,
                out_min,
                out_max,
            } => {
                let inv_in_range = [
                    1.0 / (in_max[0] - in_min[0]),
                    1.0 / (in_max[1] - in_min[1]),
                    1.0 / (in_max[2] - in_min[2]),
                    1.0 / (in_max[3] - in_min[3]),
                ];
                let out_range = [
                    out_max[0] - out_min[0],
                    out_max[1] - out_min[1],
                    out_max[2] - out_min[2],
                    out_max[3] - out_min[3],
                ];
                for px in rgba.iter_mut() {
                    *px = point::eval_levels_precomputed(
                        *in_min,
                        inv_in_range,
                        *gamma,
                        *out_min,
                        out_range,
                        *px,
                    );
                }
            }
            Self::ToneMap {
                curve,
                exposure_ev,
                white_point,
                chroma_preserve,
            } => {
                PreparedToneMap::new(ToneMapParams {
                    curve: *curve,
                    exposure_ev: *exposure_ev,
                    white_point: *white_point,
                    chroma_preserve: *chroma_preserve,
                })
                .eval_span_inplace(rgba);
            }
            _ => {
                for (i, px) in rgba.iter_mut().enumerate() {
                    *px = self.eval_pixel(x_start.wrapping_add(i as u32), y, *px);
                }
            }
        }
    }

    /// Execute this op in-place over a dense `width x height` RGBA `f32` image buffer.
    pub fn apply_rgba_f32(
        &self,
        width: u32,
        height: u32,
        pixels: &mut [[f32; 4]],
    ) -> ImgResult<()> {
        self.validate()?;
        let _ = check_rgba_slice(width, height, pixels.len(), "op")?;
        let w = width as usize;
        for y in 0..height {
            let start = (y as usize) * w;
            self.eval_span_inplace(y, 0, &mut pixels[start..start + w]);
        }
        Ok(())
    }

    /// Execute this op in-place over a strided tile (`tile_w x tile_h`) anchored at `(tile_x0, tile_y0)`
    /// with zero heap allocations.
    pub fn apply_tile(
        &self,
        tile_x0: u32,
        tile_y0: u32,
        tile_w: u32,
        tile_h: u32,
        row_stride_px: usize,
        pixels: &mut [[f32; 4]],
    ) -> ImgResult<()> {
        self.validate()?;
        if tile_w == 0 || tile_h == 0 {
            return Err(ImgError::malformed(
                "tile dimensions must be strictly positive",
                None,
            ));
        }
        let w = tile_w as usize;
        let h = tile_h as usize;
        if row_stride_px < w {
            return Err(ImgError::malformed(
                format!("tile row_stride_px {row_stride_px} < tile_w {w}"),
                None,
            ));
        }
        let needed = checked_tile_needed(w, h, row_stride_px, "op_apply_tile")?;
        if pixels.len() < needed {
            return Err(ImgError::malformed_bounds(
                "tile buffer shorter than required stride * height",
                None,
                needed as u64,
                pixels.len() as u64,
            ));
        }
        for ly in 0..h {
            let off = ly * row_stride_px;
            self.eval_span_inplace(
                tile_y0.wrapping_add(ly as u32),
                tile_x0,
                &mut pixels[off..off + w],
            );
        }
        Ok(())
    }
}

/// Linearly interpolate between `a` and `b` for `t` in `[0.0, 1.0]` without overflowing
/// or emitting `NaN` when `b - a` overflows `f32` (e.g. opposite-sign `±f32::MAX`).
/// Preserves bit-identical `t.mul_add(b - a, a)` whenever `b - a` is finite.
#[inline]
pub(crate) fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    let diff = b - a;
    if diff.is_finite() {
        t.mul_add(diff, a)
    } else {
        (1.0 - t).mul_add(a, t * b)
    }
}

pub(crate) fn checked_tile_needed(
    w: usize,
    h: usize,
    stride: usize,
    label: &'static str,
) -> ImgResult<usize> {
    (h - 1)
        .checked_mul(stride)
        .and_then(|base| base.checked_add(w))
        .ok_or_else(|| ImgError::overflow(label, Some(h as u64), Some(stride as u64)))
}

/// Checked `width * height` returning `ImgError` on zero or overflow.
pub(crate) fn checked_pixel_count(width: u32, height: u32) -> ImgResult<usize> {
    if width == 0 || height == 0 {
        return Err(ImgError::malformed(
            "image dimensions must be strictly positive",
            None,
        ));
    }
    let total = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            ImgError::overflow(
                "ops_pixel_count",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    usize::try_from(total)
        .map_err(|_| ImgError::overflow("ops_pixel_count_usize", Some(total), None))
}

pub(crate) fn check_rgba_slice(
    width: u32,
    height: u32,
    len: usize,
    label: &str,
) -> ImgResult<usize> {
    let expected = checked_pixel_count(width, height)?;
    if len != expected {
        return Err(ImgError::malformed_bounds(
            format!("{label} RGBA f32 slice length does not match {width}x{height}"),
            None,
            expected as u64,
            len as u64,
        ));
    }
    Ok(expected)
}

pub use tonemap::{
    DEFAULT_TONE_MAP_SHOULDER, LocalToneMapRolloffParams, PreparedToneMapRolloff,
    ToneMapRolloffCurve, ToneMapRolloffParams, apply_local_tone_map_rolloff_rgba_f32,
    apply_tone_map_rolloff_rgba_f32, eval_tone_map_rolloff, validate_tone_map_rolloff,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_metadata_and_standalone_apply_rgba_and_tile() {
        let op = Op::Exposure { ev: 1.0 };
        assert_eq!(op.kind(), OpKind::Point);
        assert_eq!(op.id(), "exposure");
        assert_eq!(op.halo_radius(), (0, 0));

        let mut img = vec![[0.25, 0.5, 0.1, 1.0]; 4];
        op.apply_rgba_f32(2, 2, &mut img).unwrap();
        assert_eq!(img[0], [0.5, 1.0, 0.2, 1.0]);
        assert!(op.apply_rgba_f32(0, 0, &mut []).is_err());

        let mut strided = vec![[0.2, 0.4, 0.6, 0.5]; 8];
        Op::Invert.apply_tile(0, 0, 2, 2, 4, &mut strided).unwrap();
        assert!((strided[0][0] - 0.8).abs() < 1e-6);
        assert!((strided[1][1] - 0.6).abs() < 1e-6);
        assert_eq!(strided[2], [0.2, 0.4, 0.6, 0.5]);
        assert!((strided[4][2] - 0.4).abs() < 1e-6);
        assert_eq!(strided[6], [0.2, 0.4, 0.6, 0.5]);

        // Huge stride must return overflow error without wrapping/panicking; u32::MAX coords wrap safely.
        assert!(
            Op::Invert
                .apply_tile(0, 0, 2, 2, usize::MAX, &mut strided)
                .is_err()
        );
        Op::Dither {
            levels: 16,
            seed: 7,
        }
        .apply_tile(u32::MAX, u32::MAX, 2, 2, 4, &mut strided)
        .unwrap();

        let thresh = Op::threshold_scalar(0.5);
        assert_eq!(
            thresh.eval_pixel(0, 0, [0.8, 0.2, 0.5, 0.0]),
            [1.0, 0.0, 1.0, 0.0]
        );
        assert_eq!(
            thresh.eval_pixel(0, 0, [0.8, 0.2, 0.5, 0.37]),
            [1.0, 0.0, 1.0, 0.37]
        );

        let mut tile = [[0.2, 0.4, 0.6, 0.5]; 4];
        Op::Invert.apply_tile(0, 0, 2, 2, 2, &mut tile).unwrap();
        assert!((tile[0][0] - 0.8).abs() < 1e-6);
        assert!((tile[0][1] - 0.6).abs() < 1e-6);
        assert_eq!(tile[0][3], 0.5);

        assert_eq!(Op::SrgbToLinear.kind(), OpKind::Color);
        assert_eq!(
            Op::MaskLerp {
                target: [1.0; 4],
                amount: 0.5
            }
            .kind(),
            OpKind::Compose
        );
    }
}

// Appended at EOF so `wasm32` panic-location line numbers in `minimal` and
// `web_default` builds remain byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
pub mod cull;
#[cfg(not(target_arch = "wasm32"))]
pub mod look;
#[cfg(not(target_arch = "wasm32"))]
pub use cull::{
    CULL_GRID_SIZE, CullOptions, CullTelemetry, ExposureTelemetry, HashCluster, LumaPercentiles,
    MAX_CLUSTER_HASHES, MotionBlurTelemetry, SharpnessTelemetry, cluster_hashes_hamming,
    compute_cull_telemetry, hamming_distance,
};
#[cfg(not(target_arch = "wasm32"))]
pub use icc::{
    DEFAULT_GAMUT_DELTA_E_THRESHOLD, MAX_OUTPUT_PPI, MAX_VIEWING_DISTANCE_IN, MIN_OUTPUT_PPI,
    MIN_VIEWING_DISTANCE_IN, OutputSharpenOptions, PrintMedia, SharpenAmount, SoftProofOptions,
    SoftProofReport, SoftProofTransform, sharpen_for_output_rgba_f32,
};
#[cfg(not(target_arch = "wasm32"))]
pub use look::{
    ChromaticEnvelope, CreativeLutRef, EditDelta, LOOK_HUE_SECTORS, LOOK_PROFILE_VERSION,
    LOOK_QUANTILE_COUNT, LookBounds, LookProfile, OutlierReason, SceneKey, SkinCorridor,
    SolveResult, SolveStatus, TemporalSmoothOptions, TonalEnvelope, apply_edit_delta_rgba_f32,
    apply_look_profile_rgba_f32, extract_look_profile, extract_look_profile_from_refs,
    linear_srgb_to_oklab, oklab_to_linear_srgb, smooth_edit_deltas, solve_look_profile,
    solve_look_profile_with_lut,
};
#[cfg(not(target_arch = "wasm32"))]
pub mod contact_sheet;
#[cfg(not(target_arch = "wasm32"))]
pub mod lut;
#[cfg(not(target_arch = "wasm32"))]
pub use contact_sheet::{
    ContactSheet, ContactSheetCellLayout, ContactSheetCellMode, ContactSheetItem, ContactSheetSpec,
    MAX_CONTACT_SHEET_BORDER_PX, MAX_CONTACT_SHEET_ITEMS, MAX_CONTACT_SHEET_PADDING_PX, SheetRect,
    compose_contact_sheet,
};
#[cfg(not(target_arch = "wasm32"))]
pub use icc::{IccSummary, inspect_icc_profile};
#[cfg(not(target_arch = "wasm32"))]
pub use icc::{
    MAX_SOFTPROOF_PROGRAM_BYTES, SOFTPROOF_PROGRAM_VERSION, SOFTPROOF_STAGE_NONE, SoftProofProgram,
};
#[cfg(not(target_arch = "wasm32"))]
pub use lut::{
    CubeLut, CubeLutKind, CubeWriteOptions, LutApplyOptions, LutColorSpace, MAX_CUBE_1D_SIZE,
    MAX_CUBE_3D_SIZE, MAX_CUBE_LINE_BYTES, MAX_CUBE_LUT_BYTES, MAX_CUBE_TITLE_BYTES,
    MIN_CUBE_LUT_SIZE, apply_cube_lut_rgba_f32, parse_cube_comments, parse_cube_lut,
};
#[cfg(not(target_arch = "wasm32"))]
pub mod color_match;
#[cfg(not(target_arch = "wasm32"))]
pub use color_match::{
    AdaptiveApplyMode, AlignedImagePair, CIE_D50_XYZ, CIE_D65_XYZ, COLORCHECKER_CLASSIC_24,
    COLORCHECKER_CLASSIC_COLS, COLORCHECKER_CLASSIC_ROWS, ChartGeometry, ChartSampleOptions,
    ClarityStage, ColorCheckerPatch, ColorGradeStage, ColorMatchOptions, ColorMatchReport,
    DEFAULT_FIT_LUT_SIZE, FittedLook, GrainStage, HalationStage, HeadroomStats,
    HighlightCompression, LookApplyReport, LookFitOptions, LookStageApply, MAX_CHART_GRID_DIM,
    MAX_CLARITY_EDGE_EPS, MAX_CLARITY_RADIUS, MAX_FIT_LUT_SIZE, MAX_HALATION_RADIUS,
    MAX_HALATION_THRESHOLD, MAX_SHARPEN_RADIUS, MAX_TONE_CURVE_KNOTS, MAX_TOTAL_FIT_SAMPLES,
    MIN_FIT_LUT_SIZE, MIN_TONE_CURVE_KNOTS, PatchRejection, RawEditStage, SampledPatch,
    SensorFitOptions, SensorMatrixFit, SensorPatchPair, SharpenStage, SpatialStages,
    StyleApplyOptions, TonalEnvelopeDelta, ToneCurve1D, VignetteStage, apply_clarity_rgba_f32,
    apply_grain_rgba_f32, apply_halation_rgba_f32, apply_look_stages_rgba_f32,
    apply_sharpen_rgba_f32, apply_style_stages_rgba_f32, apply_vignette_rgba_f32,
    bake_combined_look_lut, delta_e_2000_lab, delta_e_2000_rgb, evaluate_color_match,
    evaluate_color_match_rgba_f32, fit_detail_stages_from_pair, fit_look_from_pairs,
    fit_look_from_patches, fit_sensor_matrix, fit_spatial_stages_from_pair, lab_to_xyz,
    linear_srgb_to_lab_d65, linear_srgb_to_xyz_d50, linear_srgb_to_xyz_d65,
    measure_headroom_rgba_f32, sample_chart_patches, srgb_to_lab_d65, xyz_to_lab,
};
#[cfg(not(target_arch = "wasm32"))]
pub mod geometry;
#[cfg(not(target_arch = "wasm32"))]
pub use color_match::{
    ResolvedStyleStage2, edit_delta_linear_gains, resolve_style_stage2_rgba_f32,
};
#[cfg(not(target_arch = "wasm32"))]
pub use geometry::GeometryWarpParams;
#[cfg(not(target_arch = "wasm32"))]
pub use geometry::{
    CropRect, CropSpec, DEFAULT_KEYSTONE_FOCAL, GeometryOutput, GeometryPlan, GeometryTransform,
    Homography, Keystone, MAX_DISTORTION_COEFF, MAX_GEOMETRY_SCALE, MAX_KEYSTONE_FOCAL,
    MAX_KEYSTONE_TILT_DEG, MIN_GEOMETRY_SCALE, MIN_HOMOGRAPHY_DET, MIN_KEYSTONE_FOCAL,
    MIN_PROJECTIVE_W, RadialDistortion, apply_crop_rgba_f32, apply_crop_rgba_f32_in_place,
    apply_geometry_plan_rgba_f32_into, apply_geometry_rgba_f32, compute_auto_crop, plan_geometry,
    resolve_crop,
};
#[cfg(not(target_arch = "wasm32"))]
pub mod grade;
#[cfg(not(target_arch = "wasm32"))]
pub use grade::{
    ChannelCurves, ColorGradeParams, Curve1D, DEFAULT_GRADE_PARALLEL_THRESHOLD_PX,
    DEFAULT_GRADE_WORKERS, DEFAULT_HUE_CHROMA_GATE, GRADE_CURVE_LUT_SIZE, HUE_BAND_COUNT,
    HueBandAdjust, HueBandDelta, IDENTITY_MATRIX_3X3, LiftGammaGain, MAX_GRADE_WORKERS,
    MAX_HUE_CHROMA_GATE, MAX_HUE_LUMA_SHIFT, MAX_HUE_SAT_SCALE, MAX_HUE_SHIFT_DEG, MAX_ZONE_GAIN,
    MAX_ZONE_GAMMA, MAX_ZONE_OFFSET, MIN_GRADE_CHUNK_PX, MIN_ZONE_FEATHER, MIN_ZONE_GAMMA,
    PointwiseGradeChain, PreparedGradeChain, PreparedGradeView, PreparedHueBands,
    PreparedZoneGrade, ZoneGrade, apply_pointwise_grade_rgba_f32,
    apply_pointwise_grade_rgba_f32_parallel, default_grade_workers, for_each_rgba_chunk_parallel,
};
#[cfg(not(target_arch = "wasm32"))]
pub use lut::{
    DEFAULT_BAKE_LUT_SIZE, Lut3dlOptions, LutBakeOptions, LutChainStage, LutShaper1D,
    MAX_3DL_BIT_DEPTH, MAX_BAKE_LUT_SIZE, MAX_CSP_METADATA_BYTES, MAX_CSP_PRELUT_LINE_BYTES,
    MAX_CSP_PRELUT_SIZE, MAX_LUT_CHAIN_STAGES, MIN_3DL_BIT_DEPTH, MIN_BAKE_LUT_SIZE, ShapedLut,
    bake_lut_chain, bake_lut_chain_with_options, parse_3dl_lut, parse_3dl_lut_with_options,
    parse_3dl_shaped_lut, parse_3dl_shaped_lut_with_options, parse_csp_lut, validate_lut_chain,
};
#[cfg(not(target_arch = "wasm32"))]
pub mod mask;
#[cfg(not(target_arch = "wasm32"))]
pub use compose::{
    BlendMode, BlendOptions, blend_rgba_f32, blend_rgba_f32_parallel,
    blend_rgba_f32_sparse_parallel, blend_span_rgba_f32, blend_tile_rgba_f32,
};
#[cfg(not(target_arch = "wasm32"))]
pub use mask::{
    ColorRangeMask, GuidedEdgeRefine, HaloTileJob, HaloTileRect, LinearGradientMask,
    LuminosityRangeMask, MASK_SUMMARY_TILE_SIZE, MAX_COLOR_RANGE_AB, MAX_COLOR_RANGE_HUE_DEG,
    MAX_COLOR_RANGE_TOLERANCE, MAX_GUIDED_REFINE_EPS, MAX_GUIDED_REFINE_RADIUS, MAX_MASK_COORD,
    MAX_MASK_RANGE_LUMA, MAX_MASK_ROTATION_RAD, MIN_GUIDED_REFINE_EPS, MIN_MASK_SPAN, MaskFalloff,
    MaskSpec, MaskTileRect, MaskTileSummary, PreparedColorRange, PreparedLinearGradient,
    PreparedLuminosityRange, PreparedMask, PreparedRadialGradient, RadialGradientMask,
    SparseHaloConfig, SparseTileMut, SparseTileStats, TileMaskCoverage,
    for_each_indexed_chunk_parallel, for_each_sparse_tile_strip_parallel, sanitize_mask_coverage,
    try_for_each_sparse_halo_tile_parallel, try_for_each_sparse_halo_tile_with_scratch,
};
#[cfg(not(target_arch = "wasm32"))]
pub mod spatial_fx;
#[cfg(not(target_arch = "wasm32"))]
pub use spatial_fx::{
    BandpassDetail, BilateralFilter, ConvolveSymHFn, ConvolveSymVFn, GuidedFilter,
    GuidedSeparation, HighPass, MAX_BANDPASS_CONTRAST, MAX_BILATERAL_RADIUS,
    MAX_BILATERAL_SIGMA_RANGE, MAX_BLUR_ANGLE_RAD, MAX_GUIDED_FILTER_EPS, MAX_GUIDED_FILTER_RADIUS,
    MAX_MEDIAN_RADIUS, MAX_MOTION_BLUR_DISTANCE, MAX_RADIAL_BLUR_STEPS, MAX_RADIAL_CENTER,
    MAX_RADIAL_SPIN_RAD, MAX_RADIAL_ZOOM, MAX_SPATIAL_DETAIL_GAIN, MAX_SPATIAL_SAMPLE,
    MAX_SPATIAL_SIGMA, MIN_GUIDED_FILTER_EPS, Median3x3RowFn, MedianFilter, MotionBlur, RadialBlur,
    SpatialFx, SpatialFxKernels, SpatialFxOptions, UnsharpMask, apply_spatial_fx_rgba_f32,
    apply_spatial_fx_rgba_f32_into, apply_spatial_fx_rgba_f32_into_with_kernels,
    apply_spatial_fx_rgba_f32_with_kernels, convolve_sym_h_rgba_f32_safe,
    convolve_sym_v_rgba_f32_safe, gaussian_support_radius, median3x3_row_rgba_f32_safe,
    sanitize_spatial_sample,
};
