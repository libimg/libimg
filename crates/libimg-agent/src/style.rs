//! Pure-image `StyleProfile` fitting, single-image style application with
//! per-photo editorial overrides, and single-pass editorial geometry/crop
//! helpers shared across the `libimg` CLI, `libimg.dag@v1`, and MCP server.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, PREFLIGHT_HEADER_WINDOW,
    check_container_prefix_preflight,
};
use libimg_core::{
    AlphaMode, BudgetKind, CodecOrigin, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    OpDescriptor, OpParameterKind, OpParameterSchema, OpRegistry, PixelFormat, Primaries,
    ResourceBudget, SampleType, TransferFn,
};
use libimg_io::{ByteSource, FileSource, IoSnapshot, MeteredSource};
use libimg_ops::color::{linear_to_srgb_span_inplace, srgb_to_linear_span_inplace};
use libimg_ops::{
    AdaptiveApplyMode, BorderMode, ClarityStage, ClutInterpolation, ColorMatchOptions,
    ColorProfile, ColorTransform, CropRect, CropSpec, CubeLut, CubeWriteOptions,
    DEFAULT_FIT_LUT_SIZE, DEFAULT_KEYSTONE_FOCAL, EditDelta, GeometryPlan, GeometryTransform,
    GrainStage, HalationStage, HeadroomStats, Homography, Keystone, LookFitOptions,
    LutApplyOptions, LutColorSpace, MAX_CUBE_LUT_BYTES, MAX_DISTORTION_COEFF, MAX_FIT_LUT_SIZE,
    MAX_GEOMETRY_SCALE, MAX_KEYSTONE_FOCAL, MAX_KEYSTONE_TILT_DEG, MIN_FIT_LUT_SIZE,
    MIN_GEOMETRY_SCALE, MIN_KEYSTONE_FOCAL, RadialDistortion, ResampleFilter, SharpenStage,
    SpatialStages, StyleApplyOptions, VignetteStage, apply_clarity_rgba_f32,
    apply_crop_rgba_f32_in_place, apply_cube_lut_rgba_f32, apply_edit_delta_rgba_f32,
    apply_grain_rgba_f32, apply_halation_rgba_f32, apply_sharpen_rgba_f32, apply_vignette_rgba_f32,
    evaluate_color_match_rgba_f32, measure_headroom_rgba_f32, parse_cube_lut, plan_geometry,
};
use libimg_raw::{
    CameraProfile, DevelopParams, DngCameraProfile, DngMetadata, FittedStyleProfile,
    HighlightRecoveryMode, MAX_DCP_BYTES, RawMosaicBuffer, RawStyleApply, RawStylePair,
    StyleProfile, decode_camera_raw_source_with_simd, decode_dng_source_with_simd,
    develop_raw_pixels_with_simd, develop_raw_with_style_with_simd,
    fit_style_from_raw_pairs_with_simd, looks_like_camera_raw, looks_like_dng,
};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::config::AgentContext;
use crate::error::{AgentError, AgentResult};
use crate::export::lexical_normalize_path;
use crate::runner::{adapt_for_encode, check_wall_timeout, resolve_output_format, sha256_bytes};

/// Schema version emitted by [`FitStyleReport`].
pub const STYLE_FIT_SCHEMA_VERSION: &str = "libimg.style_fit@v1";
/// Schema version emitted by [`ApplyStyleReport`].
pub const STYLE_APPLY_SCHEMA_VERSION: &str = "libimg.style_apply@v1";
/// Maximum serialized `StyleProfile` (`.toml`/`.json`) file size accepted (`16 MiB`).
pub const MAX_STYLE_PROFILE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum aligned `(RAW, target)` exemplar pairs accepted by a single `fit-style` call.
pub const MAX_STYLE_FIT_PAIRS: usize = 64;
/// Maximum absolute exposure override (and combined `ev_delta`) in stops.
pub const MAX_EDITORIAL_EV: f32 = 16.0;
/// Maximum absolute white-balance temperature shift (and combined delta) in Kelvin.
pub const MAX_EDITORIAL_WB_TEMP_K: f32 = 8_000.0;
/// Maximum absolute white-balance green-magenta tint shift (and combined delta).
pub const MAX_EDITORIAL_WB_TINT: f32 = 250.0;
/// Maximum absolute rotation angle in degrees accepted by [`GeometrySpec`].
pub const MAX_ROTATE_DEG: f64 = 360.0;
/// Default Gaussian radius (px) assigned when `--halation > 0` overrides a stage with radius `0`.
pub const DEFAULT_OVERRIDE_HALATION_RADIUS: f32 = 5.0;

const DEFAULT_CLIP_THRESHOLD: f32 = 0.995;
const MAX_HEADROOM_SAMPLES_U64: u64 = 65_536;

/// Serialization format for a persisted [`StyleProfile`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, clap::ValueEnum,
)]
#[serde(rename_all = "snake_case")]
pub enum StyleProfileFormat {
    Toml,
    Json,
}

impl StyleProfileFormat {
    /// Resolve from an explicit format override or file extension (`.toml` / `.json`).
    pub fn resolve(explicit: Option<Self>, path: &Path) -> AgentResult<Self> {
        if let Some(fmt) = explicit {
            return Ok(fmt);
        }
        match path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("toml") => Ok(Self::Toml),
            Some("json") => Ok(Self::Json),
            other => Err(AgentError::invalid_input(
                format!(
                    "cannot infer StyleProfile format from `{}` (extension: {:?})",
                    path.display(),
                    other
                ),
                Some(
                    "Use a `.toml` or `.json` extension, or pass `--profile-format toml|json`."
                        .to_owned(),
                ),
            )),
        }
    }
}

/// Stage 2 adaptation mode exposed on CLI, DAG, and MCP surfaces.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, clap::ValueEnum,
)]
#[serde(rename_all = "snake_case")]
pub enum ApplyModeArg {
    Static,
    HighlightsOnly,
    SceneAdaptive,
}

impl From<ApplyModeArg> for AdaptiveApplyMode {
    fn from(mode: ApplyModeArg) -> Self {
        match mode {
            ApplyModeArg::Static => Self::Static,
            ApplyModeArg::HighlightsOnly => Self::HighlightsOnly,
            ApplyModeArg::SceneAdaptive => Self::SceneAdaptive,
        }
    }
}

impl From<AdaptiveApplyMode> for ApplyModeArg {
    fn from(mode: AdaptiveApplyMode) -> Self {
        match mode {
            AdaptiveApplyMode::Static => Self::Static,
            AdaptiveApplyMode::HighlightsOnly => Self::HighlightsOnly,
            AdaptiveApplyMode::SceneAdaptive => Self::SceneAdaptive,
        }
    }
}

/// Resampling kernel for single-pass editorial geometry warps.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, clap::ValueEnum,
)]
#[serde(rename_all = "snake_case")]
pub enum GeometryFilterArg {
    Bilinear,
    Bicubic,
    Lanczos3,
}

impl From<GeometryFilterArg> for ResampleFilter {
    fn from(filter: GeometryFilterArg) -> Self {
        match filter {
            GeometryFilterArg::Bilinear => Self::Bilinear,
            GeometryFilterArg::Bicubic => Self::Bicubic,
            GeometryFilterArg::Lanczos3 => Self::Lanczos3,
        }
    }
}

/// Boundary policy for single-pass editorial geometry warps.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, clap::ValueEnum,
)]
#[serde(rename_all = "snake_case")]
pub enum GeometryBorderArg {
    Zero,
    Clamp,
    Reflect,
}

impl From<GeometryBorderArg> for BorderMode {
    fn from(border: GeometryBorderArg) -> Self {
        match border {
            GeometryBorderArg::Zero => Self::Zero,
            GeometryBorderArg::Clamp => Self::Clamp,
            GeometryBorderArg::Reflect => Self::Reflect,
        }
    }
}

/// Schema-bound editorial crop specification mirroring [`libimg_ops::CropSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DagCropSpec {
    /// Exact integer pixel rectangle within the active frame.
    Pixels {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    /// Normalized rectangle in `[0.0, 1.0]` within the active frame.
    Normalized {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    /// Largest integer-pixel rectangle matching `aspect_w : aspect_h`.
    Aspect {
        aspect_w: u32,
        aspect_h: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        anchor: Option<[f64; 2]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        offset: Option<[f64; 2]>,
    },
}

impl DagCropSpec {
    /// Convert into a validated [`CropSpec`].
    pub fn to_crop_spec(self) -> AgentResult<CropSpec> {
        let spec = match self {
            Self::Pixels {
                x,
                y,
                width,
                height,
            } => CropSpec::Pixels(CropRect::new(x, y, width, height)),
            Self::Normalized {
                x,
                y,
                width,
                height,
            } => CropSpec::Normalized {
                x,
                y,
                width,
                height,
            },
            Self::Aspect {
                aspect_w,
                aspect_h,
                anchor,
                offset,
            } => CropSpec::Aspect {
                aspect_w,
                aspect_h,
                anchor: anchor.unwrap_or([0.5, 0.5]),
                offset: offset.unwrap_or([0.0, 0.0]),
            },
        };
        spec.validate().map_err(|e| {
            AgentError::invalid_input(
                e.to_string(),
                Some(
                    "Check crop bounds (pixels > 0, normalized in [0, 1], aspect >= 1, anchor in [0, 1], offset in [-1, 1])."
                        .to_owned(),
                ),
            )
        })?;
        Ok(spec)
    }
}

/// Shared single-image editorial geometry and crop parameters for CLI, DAG, and MCP.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GeometrySpec {
    /// Vertical keystone tilt correction in degrees (`[-60, 60]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keystone_v: Option<f64>,
    /// Horizontal keystone tilt correction in degrees (`[-60, 60]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keystone_h: Option<f64>,
    /// Normalized keystone focal length (`[0.25, 16]`, default `1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal: Option<f64>,
    /// Optional row-major `3x3` forward (`src -> canvas`) projective homography.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homography: Option<[[f64; 3]; 3]>,
    /// Clockwise rotation angle in degrees around canvas center (`[-360, 360]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotate_deg: Option<f64>,
    /// Uniform zoom factor around canvas center (`[0.05, 20]`, default `1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// Brown-Conrady radial distortion coefficient `k1` (`[-2, 2]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k1: Option<f64>,
    /// Brown-Conrady radial distortion coefficient `k2` (`[-2, 2]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k2: Option<f64>,
    /// Normalized radial distortion center `[cx, cy]` in `[0, 1]` (default `[0.5, 0.5]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distortion_center: Option<[f64; 2]>,
    /// Optional destination canvas `[width, height]` in pixels before cropping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_size: Option<[u32; 2]>,
    /// Automatically crop to an inscribed rectangle containing only valid source pixels.
    #[serde(default, skip_serializing_if = "is_false")]
    pub auto_crop: bool,
    /// Structured editorial crop (mutually exclusive with `aspect`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<DagCropSpec>,
    /// Aspect-ratio crop shorthand `"W:H"` (e.g. `"4:5"`, mutually exclusive with `crop`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aspect: Option<String>,
    /// Aspect-crop anchor `[ax, ay]` in `[0, 1]` (requires `aspect`, default `[0.5, 0.5]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor: Option<[f64; 2]>,
    /// Aspect-crop frame-fraction offset `[ox, oy]` in `[-1, 1]` (requires `aspect`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<[f64; 2]>,
    /// Resampling kernel (default `bicubic`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<GeometryFilterArg>,
    /// Boundary fill policy (default `zero`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub border: Option<GeometryBorderArg>,
}

const fn is_false(v: &bool) -> bool {
    !*v
}

impl GeometrySpec {
    /// Canonical list of allowed JSON parameter keys for strict DAG/MCP validation.
    pub const FIELD_NAMES: &'static [&'static str] = &[
        "keystone_v",
        "keystone_h",
        "focal",
        "homography",
        "rotate_deg",
        "scale",
        "k1",
        "k2",
        "distortion_center",
        "output_size",
        "auto_crop",
        "crop",
        "aspect",
        "anchor",
        "offset",
        "filter",
        "border",
    ];

    /// Return `true` when no geometry or crop field was specified.
    pub fn is_empty(&self) -> bool {
        self.keystone_v.is_none()
            && self.keystone_h.is_none()
            && self.focal.is_none()
            && self.homography.is_none()
            && self.rotate_deg.is_none()
            && self.scale.is_none()
            && self.k1.is_none()
            && self.k2.is_none()
            && self.distortion_center.is_none()
            && self.output_size.is_none()
            && !self.auto_crop
            && self.crop.is_none()
            && self.aspect.is_none()
            && self.anchor.is_none()
            && self.offset.is_none()
            && self.filter.is_none()
            && self.border.is_none()
    }

    /// Validate and convert into a [`GeometryTransform`].
    pub fn to_transform(&self) -> AgentResult<GeometryTransform> {
        if self.crop.is_some() && self.aspect.is_some() {
            return Err(AgentError::invalid_input(
                "`crop` and `aspect` are mutually exclusive",
                Some("Pass either `crop` or `aspect` (not both).".to_owned()),
            ));
        }
        if self.aspect.is_none() && (self.anchor.is_some() || self.offset.is_some()) {
            return Err(AgentError::invalid_input(
                "`anchor` and `offset` require `aspect`",
                Some(
                    "Pass `--aspect W:H` alongside `--anchor`/`--offset`, or embed them in a `kind: \"aspect\"` crop object."
                        .to_owned(),
                ),
            ));
        }
        let rotate_deg = self.rotate_deg.unwrap_or(0.0);
        check_range_f64("rotate_deg", rotate_deg, -MAX_ROTATE_DEG, MAX_ROTATE_DEG)?;
        let vertical_deg = self.keystone_v.unwrap_or(0.0);
        check_range_f64(
            "keystone_v",
            vertical_deg,
            -MAX_KEYSTONE_TILT_DEG,
            MAX_KEYSTONE_TILT_DEG,
        )?;
        let horizontal_deg = self.keystone_h.unwrap_or(0.0);
        check_range_f64(
            "keystone_h",
            horizontal_deg,
            -MAX_KEYSTONE_TILT_DEG,
            MAX_KEYSTONE_TILT_DEG,
        )?;
        let focal = self.focal.unwrap_or(DEFAULT_KEYSTONE_FOCAL);
        check_range_f64("focal", focal, MIN_KEYSTONE_FOCAL, MAX_KEYSTONE_FOCAL)?;
        let scale = self.scale.unwrap_or(1.0);
        check_range_f64("scale", scale, MIN_GEOMETRY_SCALE, MAX_GEOMETRY_SCALE)?;
        let k1 = self.k1.unwrap_or(0.0);
        check_range_f64("k1", k1, -MAX_DISTORTION_COEFF, MAX_DISTORTION_COEFF)?;
        let k2 = self.k2.unwrap_or(0.0);
        check_range_f64("k2", k2, -MAX_DISTORTION_COEFF, MAX_DISTORTION_COEFF)?;
        let center = self.distortion_center.unwrap_or([0.5, 0.5]);
        check_range_f64("distortion_center[0]", center[0], 0.0, 1.0)?;
        check_range_f64("distortion_center[1]", center[1], 0.0, 1.0)?;

        let homography = match self.homography {
            Some(m) => Some(Homography::new(m).map_err(|e| {
                AgentError::invalid_input(
                    format!("invalid homography: {e}"),
                    Some("Provide a finite, non-singular 3x3 row-major matrix.".to_owned()),
                )
            })?),
            None => None,
        };

        let output_size = match self.output_size {
            Some([w, h]) => {
                if w == 0 || h == 0 {
                    return Err(AgentError::invalid_input(
                        "output_size width and height must be >= 1",
                        None,
                    ));
                }
                Some((w, h))
            }
            None => None,
        };

        let crop = if let Some(c) = self.crop {
            Some(c.to_crop_spec()?)
        } else if let Some(ref aspect_raw) = self.aspect {
            let (aspect_w, aspect_h) = parse_aspect_cli(aspect_raw)?;
            let anchor = self.anchor.unwrap_or([0.5, 0.5]);
            let offset = self.offset.unwrap_or([0.0, 0.0]);
            check_range_f64("anchor[0]", anchor[0], 0.0, 1.0)?;
            check_range_f64("anchor[1]", anchor[1], 0.0, 1.0)?;
            check_range_f64("offset[0]", offset[0], -1.0, 1.0)?;
            check_range_f64("offset[1]", offset[1], -1.0, 1.0)?;
            Some(
                DagCropSpec::Aspect {
                    aspect_w,
                    aspect_h,
                    anchor: Some(anchor),
                    offset: Some(offset),
                }
                .to_crop_spec()?,
            )
        } else {
            None
        };

        let tf = GeometryTransform {
            distortion: RadialDistortion { k1, k2, center },
            keystone: Keystone {
                vertical_deg,
                horizontal_deg,
                focal,
            },
            homography,
            rotate_deg,
            scale,
            output_size,
            auto_crop: self.auto_crop,
            crop,
            filter: self
                .filter
                .map_or(ResampleFilter::Bicubic, ResampleFilter::from),
            border: self.border.map_or(BorderMode::Zero, BorderMode::from),
        };
        tf.validate()
            .map_err(|e| AgentError::invalid_input(format!("invalid geometry: {e}"), None))?;
        Ok(tf)
    }
}

/// Per-photo editorial overrides applied on top of a [`StyleProfile`] (or standalone).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StyleOverrides {
    /// Additive exposure adjustment in stops (`[-16, 16]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ev: Option<f32>,
    /// Additive white-balance temperature shift in Kelvin (`[-8000, 8000]`; positive warms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wb_temp: Option<f32>,
    /// Additive white-balance green-magenta tint shift (`[-250, 250]`; positive shifts magenta).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wb_tint: Option<f32>,
    /// Stage 3a radial vignette `k2` override (`[-2, 2]`; negative darkens corners, `0` disables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vignette: Option<f32>,
    /// Stage 3b halation strength override (`[0, 2]`; `0` disables Stage 3b bloom & halation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halation: Option<f32>,
    /// Stage 5a edge-preserving clarity amount override (`[-1, 2]`; `0` disables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clarity: Option<f32>,
    /// Stage 5b sharpening/acutance amount override (`[-1, 3]`; `0` disables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sharpen: Option<f32>,
    /// Stage 6 deterministic film-grain strength override (`[0, 1]`; `0` disables).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<f32>,
    /// Optional deterministic Stage 6 film-grain PRNG seed override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain_seed: Option<u32>,
}

impl StyleOverrides {
    /// Canonical list of allowed JSON parameter keys for strict DAG/MCP validation.
    pub const FIELD_NAMES: &'static [&'static str] = &[
        "ev",
        "wb_temp",
        "wb_tint",
        "vignette",
        "halation",
        "clarity",
        "sharpen",
        "grain",
        "grain_seed",
    ];

    /// Validate all present override bounds independently of any profile.
    pub fn validate(&self) -> AgentResult<()> {
        if let Some(v) = self.ev {
            check_range_f32("ev", v, -MAX_EDITORIAL_EV, MAX_EDITORIAL_EV)?;
        }
        if let Some(v) = self.wb_temp {
            check_range_f32(
                "wb_temp",
                v,
                -MAX_EDITORIAL_WB_TEMP_K,
                MAX_EDITORIAL_WB_TEMP_K,
            )?;
        }
        if let Some(v) = self.wb_tint {
            check_range_f32("wb_tint", v, -MAX_EDITORIAL_WB_TINT, MAX_EDITORIAL_WB_TINT)?;
        }
        if let Some(v) = self.vignette {
            check_range_f32("vignette", v, -2.0, 2.0)?;
        }
        if let Some(v) = self.halation {
            check_range_f32("halation", v, 0.0, 2.0)?;
        }
        if let Some(v) = self.clarity {
            check_range_f32("clarity", v, -1.0, 2.0)?;
        }
        if let Some(v) = self.sharpen {
            check_range_f32("sharpen", v, -1.0, 3.0)?;
        }
        if let Some(v) = self.grain {
            check_range_f32("grain", v, 0.0, 1.0)?;
        }
        Ok(())
    }

    fn apply_to_spatial(&self, spatial: &mut SpatialStages) {
        if let Some(k2) = self.vignette {
            spatial.vignette = if k2 == 0.0 {
                None
            } else {
                Some(match spatial.vignette {
                    Some(s) => VignetteStage { k2, ..s },
                    None => VignetteStage {
                        k2,
                        ..VignetteStage::default()
                    },
                })
            };
        }
        if let Some(strength) = self.halation {
            spatial.halation = if strength == 0.0 {
                None
            } else {
                Some(match spatial.halation {
                    Some(s) => HalationStage {
                        halation_strength: strength,
                        halation_radius: if s.halation_radius == 0.0 {
                            DEFAULT_OVERRIDE_HALATION_RADIUS
                        } else {
                            s.halation_radius
                        },
                        ..s
                    },
                    None => HalationStage {
                        halation_strength: strength,
                        halation_radius: DEFAULT_OVERRIDE_HALATION_RADIUS,
                        ..HalationStage::default()
                    },
                })
            };
        }
        if let Some(amount) = self.clarity {
            spatial.clarity = if amount == 0.0 {
                None
            } else {
                let def = ClarityStage::default();
                Some(match spatial.clarity {
                    Some(s) => ClarityStage {
                        amount,
                        radius: if s.radius == 0.0 {
                            def.radius
                        } else {
                            s.radius
                        },
                        ..s
                    },
                    None => ClarityStage { amount, ..def },
                })
            };
        }
        if let Some(amount) = self.sharpen {
            spatial.sharpen = if amount == 0.0 {
                None
            } else {
                let def = SharpenStage::default();
                Some(match spatial.sharpen {
                    Some(s) => SharpenStage {
                        amount,
                        radius: if s.radius == 0.0 {
                            def.radius
                        } else {
                            s.radius
                        },
                        ..s
                    },
                    None => SharpenStage { amount, ..def },
                })
            };
        }
        if let Some(strength) = self.grain {
            spatial.grain = if strength == 0.0 {
                None
            } else {
                Some(match spatial.grain {
                    Some(s) => GrainStage { strength, ..s },
                    None => GrainStage {
                        strength,
                        ..GrainStage::default()
                    },
                })
            };
        }
    }

    /// Fold overrides onto `profile` and re-validate all combined bounds.
    pub fn apply_to_profile(&self, profile: &mut StyleProfile) -> AgentResult<()> {
        self.validate()?;
        let delta = &mut profile.raw_edit.edit_delta;
        if let Some(ev) = self.ev {
            let sum = delta.ev_delta + ev;
            check_range_f32(
                "combined ev_delta",
                sum,
                -MAX_EDITORIAL_EV,
                MAX_EDITORIAL_EV,
            )?;
            delta.ev_delta = sum;
        }
        if let Some(temp) = self.wb_temp {
            let sum = delta.wb_temp_delta + temp;
            check_range_f32(
                "combined wb_temp_delta",
                sum,
                -MAX_EDITORIAL_WB_TEMP_K,
                MAX_EDITORIAL_WB_TEMP_K,
            )?;
            delta.wb_temp_delta = sum;
        }
        if let Some(tint) = self.wb_tint {
            let sum = delta.wb_tint_delta + tint;
            check_range_f32(
                "combined wb_tint_delta",
                sum,
                -MAX_EDITORIAL_WB_TINT,
                MAX_EDITORIAL_WB_TINT,
            )?;
            delta.wb_tint_delta = sum;
        }
        let mut spatial = profile.spatial_stages();
        self.apply_to_spatial(&mut spatial);
        profile.vignette = spatial.vignette;
        profile.halation = spatial.halation;
        profile.clarity = spatial.clarity;
        profile.sharpen = spatial.sharpen;
        profile.grain = spatial.grain;
        profile
            .validate()
            .map_err(|e| AgentError::invalid_input(format!("invalid StyleProfile: {e}"), None))
    }

    /// Build validated standalone `(EditDelta, SpatialStages)` when no profile is loaded.
    pub fn to_standalone_parts(&self) -> AgentResult<(EditDelta, SpatialStages)> {
        self.validate()?;
        let delta = EditDelta {
            ev_delta: self.ev.unwrap_or(0.0),
            wb_temp_delta: self.wb_temp.unwrap_or(0.0),
            wb_tint_delta: self.wb_tint.unwrap_or(0.0),
            ..EditDelta::identity()
        };
        delta
            .validate()
            .map_err(|e| AgentError::invalid_input(format!("invalid edit delta: {e}"), None))?;
        let mut spatial = SpatialStages::default();
        self.apply_to_spatial(&mut spatial);
        spatial
            .validate()
            .map_err(|e| AgentError::invalid_input(format!("invalid spatial stage: {e}"), None))?;
        Ok((delta, spatial))
    }
}

/// Validated, path-free, content-addressed `apply_style` DAG operator payload.
#[derive(Debug, Clone, PartialEq)]
pub struct DagApplyStyleOp {
    profile: Option<StyleProfile>,
    standalone_delta: EditDelta,
    spatial: SpatialStages,
    options: StyleApplyOptions,
}

impl DagApplyStyleOp {
    /// Canonical list of allowed JSON parameter keys for the `apply_style` DAG op.
    pub const FIELD_NAMES: &'static [&'static str] = &[
        "profile",
        "mode",
        "ev",
        "wb_temp",
        "wb_tint",
        "vignette",
        "halation",
        "clarity",
        "sharpen",
        "grain",
        "grain_seed",
    ];

    /// Parse and validate `apply_style` DAG node parameters (strictly zero filesystem I/O).
    pub(crate) fn from_dag_params(
        node_id: &str,
        params: &BTreeMap<String, Value>,
    ) -> AgentResult<Self> {
        let mode: Option<ApplyModeArg> = match params.get("mode") {
            Some(v) => Some(serde_json::from_value(v.clone()).map_err(|e| {
                AgentError::schema_invalid(
                    format!("node `{node_id}` invalid `mode`: {e}"),
                    Some(node_id.to_owned()),
                    Some("Use one of: static, highlights_only, scene_adaptive.".to_owned()),
                )
            })?),
            None => None,
        };

        let mut ov_map = Map::new();
        for &key in StyleOverrides::FIELD_NAMES {
            if let Some(v) = params.get(key) {
                if v.is_null() {
                    return Err(AgentError::schema_invalid(
                        format!("node `{node_id}` parameter `{key}` must not be null"),
                        Some(node_id.to_owned()),
                        Some(format!("Omit `{key}` to use its default value.")),
                    ));
                }
                ov_map.insert(key.to_owned(), v.clone());
            }
        }
        let overrides: StyleOverrides =
            serde_json::from_value(Value::Object(ov_map)).map_err(|e| {
                AgentError::schema_invalid(
                    format!("node `{node_id}` invalid style override: {e}"),
                    Some(node_id.to_owned()),
                    None,
                )
            })?;
        overrides.validate().map_err(|e| e.with_node_id(node_id))?;

        let options = StyleApplyOptions {
            mode: mode.map(AdaptiveApplyMode::from),
            grain_seed: overrides.grain_seed,
            ..StyleApplyOptions::default()
        };
        options
            .validate()
            .map_err(|e| AgentError::from(e).with_node_id(node_id))?;

        if let Some(prof_val) = params.get("profile") {
            if !prof_val.is_object() {
                return Err(AgentError::schema_invalid(
                    format!("node `{node_id}` parameter `profile` must be an inline StyleProfile JSON object"),
                    Some(node_id.to_owned()),
                    Some(
                        "DAG `apply_style` is path-free; pass an inline StyleProfile object or use `libimg apply-style --profile <path>`."
                            .to_owned(),
                    ),
                ));
            }
            let mut profile: StyleProfile =
                serde_json::from_value(prof_val.clone()).map_err(|e| {
                    AgentError::schema_invalid(
                        format!("node `{node_id}` invalid inline StyleProfile: {e}"),
                        Some(node_id.to_owned()),
                        None,
                    )
                })?;
            profile
                .validate()
                .map_err(|e| AgentError::from(e).with_node_id(node_id))?;
            if profile.color_grade.residual_lut.is_some() || profile.residual_lut_path.is_some() {
                return Err(AgentError::schema_invalid(
                    format!(
                        "node `{node_id}` inline StyleProfile references an external residual LUT"
                    ),
                    Some(node_id.to_owned()),
                    Some(
                        "Use `libimg apply-style --profile <path> --cube <lut.cube>` (or MCP `apply_style`) for profiles with an external `.cube` LUT, or fit without `--cube`."
                            .to_owned(),
                    ),
                ));
            }
            overrides
                .apply_to_profile(&mut profile)
                .map_err(|e| e.with_node_id(node_id))?;
            let spatial = profile.spatial_stages();
            Ok(Self {
                profile: Some(profile),
                standalone_delta: EditDelta::identity(),
                spatial,
                options,
            })
        } else {
            validate_standalone_mode(mode).map_err(|e| e.with_node_id(node_id))?;
            let (standalone_delta, spatial) = overrides
                .to_standalone_parts()
                .map_err(|e| e.with_node_id(node_id))?;
            Ok(Self {
                profile: None,
                standalone_delta,
                spatial,
                options,
            })
        }
    }

    /// Exact peak transient scratch bytes beyond the single `RGBA_F32` working buffer.
    pub fn peak_scratch_bytes(&self, width: u32, height: u32) -> AgentResult<u64> {
        let spatial = self
            .spatial
            .peak_scratch_bytes(width, height)
            .map_err(AgentError::from)?;
        let headroom = if self.profile.is_some() {
            u64::from(width)
                .saturating_mul(u64::from(height))
                .min(MAX_HEADROOM_SAMPLES_U64)
                .saturating_mul(8)
        } else {
            0
        };
        Ok(spatial.max(headroom))
    }

    /// Execute this style op on a decoded image in linear sRGB under `budget`,
    /// preserving dimensions and pixel format (and clearing `has_gain_map`).
    pub(crate) fn apply_to_image(
        &self,
        img: DecodedImage,
        budget: &ResourceBudget,
    ) -> AgentResult<DecodedImage> {
        let w = img.spec.width;
        let h = img.spec.height;
        let px = budget.check_dimensions(w, h).map_err(AgentError::from)?;
        let f32_bytes = px
            .checked_mul(16)
            .ok_or_else(|| AgentError::from(ImgError::overflow("apply_style_f32", None, None)))?;
        let raster_bytes = img.spec.buffer_bytes_u64().map_err(AgentError::from)?;
        let scratch = self.peak_scratch_bytes(w, h)?;
        let peak = f32_bytes
            .checked_add(scratch.max(raster_bytes))
            .ok_or_else(|| AgentError::from(ImgError::overflow("apply_style_peak", None, None)))?;
        budget.check_alloc_bytes(peak).map_err(AgentError::from)?;

        let mut out_spec = img.spec.clone();
        out_spec.has_gain_map = false;
        let caps = img.capabilities;
        let keep_linear = out_spec.color.transfer == TransferFn::Linear;
        let rem = remaining_budget(budget, f32_bytes, 0)?;

        let mut rgba = img.to_rgba_f32().map_err(AgentError::from)?;
        drop(img);
        convert_rgba_to_linear_srgb_in_place(&mut rgba, &out_spec.color, &rem)?;

        if let Some(ref profile) = self.profile {
            let _ = profile
                .apply_rgba_f32(w, h, &mut rgba, None, &self.options, &rem)
                .map_err(AgentError::from)?;
        } else {
            apply_standalone_stages(
                w,
                h,
                &mut rgba,
                &self.standalone_delta,
                &self.spatial,
                (None, self.options.grain_seed),
                &rem,
            )?;
        }

        if keep_linear {
            out_spec.color.primaries = Primaries::Srgb;
            out_spec.color.transfer = TransferFn::Linear;
        } else {
            linear_to_srgb_span_inplace(&mut rgba);
            out_spec.color.primaries = Primaries::Srgb;
            out_spec.color.transfer = TransferFn::Srgb;
        }
        out_spec.color.cicp = None;
        out_spec.color.icc_profile = None;
        DecodedImage::from_rgba_f32(out_spec, caps, &rgba).map_err(AgentError::from)
    }
}

/// One aligned `(RAW, target)` exemplar path pair for [`fit_style_paths`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitStylePair {
    /// Path to a CFA RAW or DNG source image.
    pub raw: PathBuf,
    /// Path to the aligned reference target image (e.g. JPEG, PNG, TIFF, EXR).
    pub target: PathBuf,
}

/// Request parameters for [`fit_style_paths`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitStyleRequest {
    pub pairs: Vec<FitStylePair>,
    pub output: PathBuf,
    pub profile_format: Option<StyleProfileFormat>,
    pub cube: Option<PathBuf>,
    pub dcp: Option<PathBuf>,
    pub camera_profile: Option<String>,
    pub name: Option<String>,
    pub lut_size: usize,
    pub fit_spatial: bool,
    pub grain_seed: u32,
    pub mode: Option<ApplyModeArg>,
}

/// Request parameters for [`apply_style_path`].
#[derive(Debug, Clone, PartialEq)]
pub struct ApplyStyleRequest {
    pub input: PathBuf,
    pub output: PathBuf,
    pub out_format: Option<String>,
    pub profile: Option<PathBuf>,
    pub cube: Option<PathBuf>,
    pub dcp: Option<PathBuf>,
    pub camera_profile: Option<String>,
    pub mode: Option<ApplyModeArg>,
    pub overrides: StyleOverrides,
    pub geometry: GeometrySpec,
}

/// Compact linear sRGB headroom summary serialized in style reports.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HeadroomSummary {
    pub luma_p01: f32,
    pub luma_p05: f32,
    pub luma_p50: f32,
    pub luma_p95: f32,
    pub luma_p99: f32,
    pub peak_p99: f32,
    pub peak_p999: f32,
    pub peak_max: f32,
    pub clipped_fraction: f32,
    pub over_unit_fraction: f32,
    pub valid_pixels: u64,
}

impl From<HeadroomStats> for HeadroomSummary {
    fn from(h: HeadroomStats) -> Self {
        Self {
            luma_p01: h.luma_p01,
            luma_p05: h.luma_p05,
            luma_p50: h.luma_p50,
            luma_p95: h.luma_p95,
            luma_p99: h.luma_p99,
            peak_p99: h.peak_p99,
            peak_p999: h.peak_p999,
            peak_max: h.peak_max,
            clipped_fraction: h.clipped_fraction,
            over_unit_fraction: h.over_unit_fraction,
            valid_pixels: h.valid_pixels,
        }
    }
}

/// Per-pair accuracy metrics in [`FitStyleReport`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PairFitMetrics {
    pub index: usize,
    pub width: u32,
    pub height: u32,
    pub sample_count: usize,
    pub mean_de2000: f64,
    pub p95_de2000: f64,
    pub max_de2000: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psnr_db: Option<f64>,
    pub predicted_clip_fraction: f64,
    pub target_clip_fraction: f64,
    pub raw_clipped_fraction: f32,
}

/// Summary of learned stages stored in a fitted [`StyleProfile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StyleStagesSummary {
    pub sensor_dcp: bool,
    pub highlight_recovery: String,
    pub highlight_compression_active: bool,
    pub lut_size: usize,
    pub lut_color_space: String,
    pub covered_cell_fraction: f32,
    pub sample_count: u64,
    pub residual_lut: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vignette: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halation: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clarity: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sharpen: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<Value>,
}

/// Structured report returned by `libimg fit-style` / MCP `fit_style`.
///
/// Accuracy metrics (`mean_de2000`, `p95_de2000`, `max_de2000`, `psnr_db`) are
/// evaluated using the emitted profile's Stages 1–5 (including the Stage 4
/// residual LUT when `--cube` is written; stochastic Stage 6 grain is omitted
/// during scoring to avoid double-counting uncorrelated noise variance). For
/// multi-pair fits, `mean_de2000` is sample-weighted, `p95_de2000` is the
/// worst-pair 95th percentile, `max_de2000` is the global maximum, and
/// `psnr_db` is pooled from sample-weighted sRGB MSE (`None` when MSE is `0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FitStyleReport {
    pub schema_version: String,
    pub profile_path: String,
    pub profile_format: StyleProfileFormat,
    pub profile_bytes: usize,
    pub profile_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cube_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cube_bytes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cube_sha256: Option<String>,
    /// `true` when `profile.residual_lut_path` records a safe relative path under `profile_path`'s directory.
    pub residual_lut_linked: bool,
    pub pair_count: usize,
    pub default_apply_mode: ApplyModeArg,
    pub mean_de2000: f64,
    /// 95th-percentile CIEDE2000 error (worst-pair p95 across `pairs` for multi-pair fits).
    pub p95_de2000: f64,
    pub max_de2000: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psnr_db: Option<f64>,
    pub learned_ev_delta: f32,
    pub learned_wb_temp_delta: f32,
    pub learned_wb_tint_delta: f32,
    pub target_highlight_ceiling: f32,
    pub edit_delta: Value,
    pub reference_source_headroom: HeadroomSummary,
    pub target_headroom: HeadroomSummary,
    pub stages: StyleStagesSummary,
    pub pairs: Vec<PairFitMetrics>,
    pub total_bytes_read: u64,
    pub elapsed_ms: u64,
}

/// Active stage flags after folding per-photo editorial overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ActiveStagesSummary {
    pub vignette: bool,
    pub halation: bool,
    pub residual_lut: bool,
    pub clarity: bool,
    pub sharpen: bool,
    pub grain: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain_seed: Option<u32>,
}

/// Pixel rectangle serialized in geometry reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CropRectReport {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl From<CropRect> for CropRectReport {
    fn from(r: CropRect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }
    }
}

/// Resolved single-pass geometry plan metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GeometryPlanSummary {
    pub canvas_width: u32,
    pub canvas_height: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_crop_rect: Option<CropRectReport>,
    pub output_rect: CropRectReport,
    pub is_identity_warp: bool,
}

impl From<&GeometryPlan> for GeometryPlanSummary {
    fn from(plan: &GeometryPlan) -> Self {
        let (canvas_width, canvas_height) = plan.canvas_dims();
        Self {
            canvas_width,
            canvas_height,
            auto_crop_rect: plan.auto_crop_rect().map(CropRectReport::from),
            output_rect: CropRectReport::from(plan.output_rect()),
            is_identity_warp: plan.is_identity_warp(),
        }
    }
}

/// Structured report returned by `libimg apply-style` / MCP `apply_style`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ApplyStyleReport {
    pub schema_version: String,
    pub input_is_raw: bool,
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub output_format: String,
    pub output_transfer: String,
    pub output_path: String,
    pub output_bytes: usize,
    pub output_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cube_path: Option<String>,
    pub mode: ApplyModeArg,
    pub adaptive_ev_offset: f32,
    pub raw_clipped_fraction: f32,
    pub highlight_recovery_used: String,
    pub applied_ev_delta: f32,
    pub applied_wb_temp_delta: f32,
    pub applied_wb_tint_delta: f32,
    pub source_headroom: HeadroomSummary,
    pub output_headroom: HeadroomSummary,
    pub active_stages: ActiveStagesSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<GeometryPlanSummary>,
    pub total_bytes_read: u64,
    pub elapsed_ms: u64,
}

/// Structured report returned by `libimg geometry` / MCP `geometry`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GeometryReport {
    #[schemars(with = "crate::schema::ImageSpecSchema")]
    pub input_spec: ImageSpec,
    #[schemars(with = "crate::schema::ImageSpecSchema")]
    pub output_spec: ImageSpec,
    pub plan: GeometryPlanSummary,
    pub output_format: String,
    pub output_path: String,
    pub output_bytes: usize,
    pub output_sha256: String,
    #[schemars(with = "crate::schema::IoSnapshotSchema")]
    pub io_snapshot: IoSnapshot,
    pub elapsed_ms: u64,
}

// ============================================================================
// OpRegistry registration & Draft 2020-12 schema enrichment
// ============================================================================

fn float_param(
    name: &str,
    description: &str,
    min: f64,
    max: f64,
    default: f64,
) -> OpParameterSchema {
    OpParameterSchema {
        name: name.to_owned(),
        description: description.to_owned(),
        required: false,
        kind: OpParameterKind::Float { min, max, default },
    }
}

fn enum_param(
    name: &str,
    description: &str,
    variants: &[&str],
    default: &str,
) -> OpParameterSchema {
    OpParameterSchema {
        name: name.to_owned(),
        description: description.to_owned(),
        required: false,
        kind: OpParameterKind::Enum {
            variants: variants.iter().map(|&s| s.to_owned()).collect(),
            default: default.to_owned(),
        },
    }
}

/// Register the pure-image `geometry` and `apply_style` DAG operators on an
/// [`AgentContext`]'s [`OpRegistry`] (leaving `libimg_ops::register_builtin_ops`
/// and `wasm32` targets untouched).
pub(crate) fn register_agent_style_ops(registry: &mut OpRegistry) -> AgentResult<()> {
    let geometry_desc = OpDescriptor {
        id: "geometry".to_owned(),
        category: "spatial".to_owned(),
        description: "Single-pass composed radial undistort, keystone, homography, rotate, scale, auto-crop, and editorial crop".to_owned(),
        halo_radius: 3,
        is_fusible: false,
        supports_sparse_mask: false,
        origin: CodecOrigin::Builtin,
        parameters: Vec::from([
            float_param("keystone_v", "Vertical keystone tilt in degrees", -MAX_KEYSTONE_TILT_DEG, MAX_KEYSTONE_TILT_DEG, 0.0),
            float_param("keystone_h", "Horizontal keystone tilt in degrees", -MAX_KEYSTONE_TILT_DEG, MAX_KEYSTONE_TILT_DEG, 0.0),
            float_param("focal", "Normalized keystone focal length", MIN_KEYSTONE_FOCAL, MAX_KEYSTONE_FOCAL, DEFAULT_KEYSTONE_FOCAL),
            float_param("rotate_deg", "Clockwise rotation in degrees", -MAX_ROTATE_DEG, MAX_ROTATE_DEG, 0.0),
            float_param("scale", "Uniform zoom factor around canvas center", MIN_GEOMETRY_SCALE, MAX_GEOMETRY_SCALE, 1.0),
            float_param("k1", "Brown-Conrady radial distortion k1", -MAX_DISTORTION_COEFF, MAX_DISTORTION_COEFF, 0.0),
            float_param("k2", "Brown-Conrady radial distortion k2", -MAX_DISTORTION_COEFF, MAX_DISTORTION_COEFF, 0.0),
            OpParameterSchema {
                name: "auto_crop".to_owned(),
                description: "Crop to inscribed rectangle of valid source pixels".to_owned(),
                required: false,
                kind: OpParameterKind::Bool { default: false },
            },
            enum_param("filter", "Resampling kernel", &["bilinear", "bicubic", "lanczos3"], "bicubic"),
            enum_param("border", "Boundary fill policy", &["zero", "clamp", "reflect"], "zero"),
        ]),
    };

    let apply_style_desc = OpDescriptor {
        id: "apply_style".to_owned(),
        category: "style".to_owned(),
        description: "Path-free single-image StyleProfile (inline JSON, optional) and per-photo editorial overrides in linear sRGB".to_owned(),
        halo_radius: 0,
        is_fusible: false,
        supports_sparse_mask: false,
        origin: CodecOrigin::Builtin,
        parameters: Vec::from([
            enum_param("mode", "Stage 2 adaptation mode", &["static", "highlights_only", "scene_adaptive"], "static"),
            float_param("ev", "Additive exposure adjustment in stops", f64::from(-MAX_EDITORIAL_EV), f64::from(MAX_EDITORIAL_EV), 0.0),
            float_param("wb_temp", "Additive WB temperature shift in Kelvin", f64::from(-MAX_EDITORIAL_WB_TEMP_K), f64::from(MAX_EDITORIAL_WB_TEMP_K), 0.0),
            float_param("wb_tint", "Additive WB green-magenta tint shift", f64::from(-MAX_EDITORIAL_WB_TINT), f64::from(MAX_EDITORIAL_WB_TINT), 0.0),
            float_param("vignette", "Stage 3a vignette k2 override (0 disables)", -2.0, 2.0, 0.0),
            float_param("halation", "Stage 3b halation strength override (0 disables)", 0.0, 2.0, 0.0),
            float_param("clarity", "Stage 5a clarity amount override (0 disables)", -1.0, 2.0, 0.0),
            float_param("sharpen", "Stage 5b sharpen amount override (0 disables)", -1.0, 3.0, 0.0),
            float_param("grain", "Stage 6 film grain strength override (0 disables)", 0.0, 1.0, 0.0),
            OpParameterSchema {
                name: "grain_seed".to_owned(),
                description: "Deterministic Stage 6 film grain PRNG seed".to_owned(),
                required: false,
                kind: OpParameterKind::Int {
                    min: 0,
                    max: i64::from(u32::MAX),
                    default: 0,
                },
            },
        ]),
    };

    registry.register(geometry_desc).map_err(AgentError::from)?;
    registry
        .register(apply_style_desc)
        .map_err(AgentError::from)?;
    Ok(())
}

/// Add non-scalar structured parameter schemas (`homography`, `crop`, `profile`,
/// etc.) to `ops_schema` so `additionalProperties: false` matches the exact
/// `libimg.dag@v1` parser contract.
pub(crate) fn enrich_ops_json_schema(ops_schema: &mut Value, root_defs: &mut Map<String, Value>) {
    let mut crop_schema = serde_json::to_value(schema_for!(DagCropSpec))
        .unwrap_or_else(|_| json!({"type": "object"}));
    if let Some(obj) = crop_schema.as_object_mut() {
        obj.remove("$schema");
        if let Some(Value::Object(defs)) = obj.remove("$defs") {
            for (k, mut v) in defs {
                if let Some(vo) = v.as_object_mut() {
                    vo.remove("$schema");
                }
                root_defs.insert(k, v);
            }
        }
    }
    root_defs.insert("DagCropSpec".to_owned(), crop_schema);

    if let Some(props) = ops_schema
        .pointer_mut("/properties/geometry/properties")
        .and_then(Value::as_object_mut)
    {
        props.insert(
            "homography".to_owned(),
            json!({
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": { "type": "array", "minItems": 3, "maxItems": 3, "items": { "type": "number" } },
                "description": "Row-major 3x3 forward projective homography (finite, non-singular)"
            }),
        );
        props.insert(
            "distortion_center".to_owned(),
            json!({
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                "description": "Normalized radial distortion center [cx, cy]"
            }),
        );
        props.insert(
            "output_size".to_owned(),
            json!({
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": { "type": "integer", "minimum": 1, "maximum": u32::MAX },
                "description": "Destination canvas [width, height] in pixels before cropping"
            }),
        );
        props.insert("crop".to_owned(), json!({ "$ref": "#/$defs/DagCropSpec" }));
        props.insert(
            "aspect".to_owned(),
            json!({
                "type": "string",
                "minLength": 3,
                "description": "Optional aspect-ratio crop shorthand W:H of positive integers (e.g. 4:5)"
            }),
        );
        props.insert(
            "anchor".to_owned(),
            json!({
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                "description": "Aspect-crop anchor [ax, ay] (requires aspect)"
            }),
        );
        props.insert(
            "offset".to_owned(),
            json!({
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
                "description": "Aspect-crop frame-fraction offset [ox, oy] (requires aspect)"
            }),
        );
    }

    if let Some(props) = ops_schema
        .pointer_mut("/properties/apply_style/properties")
        .and_then(Value::as_object_mut)
    {
        props.insert(
            "profile".to_owned(),
            json!({
                "type": "object",
                "description": "Optional inline serialized StyleProfile JSON object (without external residual_lut or residual_lut_path reference)"
            }),
        );
    }
}

/// Parse and validate `geometry` DAG node parameters into a [`GeometryTransform`].
pub(crate) fn parse_geometry_dag_params(
    node_id: &str,
    params: &BTreeMap<String, Value>,
) -> AgentResult<GeometryTransform> {
    let mut map = Map::new();
    for (k, v) in params {
        if v.is_null() {
            return Err(AgentError::schema_invalid(
                format!("node `{node_id}` parameter `{k}` must not be null"),
                Some(node_id.to_owned()),
                Some(format!("Omit `{k}` to use its default value.")),
            ));
        }
        map.insert(k.clone(), v.clone());
    }
    let spec: GeometrySpec = serde_json::from_value(Value::Object(map)).map_err(|e| {
        AgentError::schema_invalid(
            format!("node `{node_id}` invalid geometry parameters: {e}"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    spec.to_transform().map_err(|e| e.with_node_id(node_id))
}

// ============================================================================
// CLI string parsers
// ============================================================================

/// Parse `--crop` as integer pixels `x,y,w,h` or normalized `norm:x,y,w,h`.
pub fn parse_crop_cli(raw: &str) -> AgentResult<DagCropSpec> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("norm:") {
        let parts: Vec<&str> = rest.split(',').collect();
        if parts.len() != 4 {
            return Err(AgentError::invalid_input(
                format!("invalid normalized crop `{raw}`: expected 4 comma-separated floats"),
                Some(
                    "Use `norm:x,y,w,h` with values in [0, 1], e.g. `norm:0.1,0.1,0.8,0.8`."
                        .to_owned(),
                ),
            ));
        }
        let x = parse_finite_f64(parts[0], "crop.x")?;
        let y = parse_finite_f64(parts[1], "crop.y")?;
        let width = parse_finite_f64(parts[2], "crop.width")?;
        let height = parse_finite_f64(parts[3], "crop.height")?;
        let spec = DagCropSpec::Normalized {
            x,
            y,
            width,
            height,
        };
        let _ = spec.to_crop_spec()?;
        return Ok(spec);
    }

    let parts: Vec<&str> = trimmed.split(',').collect();
    if parts.len() != 4 {
        return Err(AgentError::invalid_input(
            format!("invalid crop `{raw}`: expected `x,y,w,h` or `norm:x,y,w,h`"),
            Some(
                "Use integer pixels `10,20,800,600` or normalized `norm:0.1,0.1,0.8,0.8`."
                    .to_owned(),
            ),
        ));
    }
    let parse_u = |s: &str, field: &str| -> AgentResult<u32> {
        s.trim().parse::<u32>().map_err(|e| {
            AgentError::invalid_input(
                format!("invalid pixel crop {field} `{s}` in `{raw}`: {e}"),
                Some("Use non-negative integer pixels `x,y,w,h`, or prefix with `norm:` for [0, 1] floats.".to_owned()),
            )
        })
    };
    let spec = DagCropSpec::Pixels {
        x: parse_u(parts[0], "x")?,
        y: parse_u(parts[1], "y")?,
        width: parse_u(parts[2], "width")?,
        height: parse_u(parts[3], "height")?,
    };
    let _ = spec.to_crop_spec()?;
    Ok(spec)
}

/// Parse `--aspect` (`W:H`, e.g. `4:5`, `16:9`, `3:2`).
pub fn parse_aspect_cli(raw: &str) -> AgentResult<(u32, u32)> {
    let trimmed = raw.trim();
    let Some((ws, hs)) = trimmed.split_once(':') else {
        return Err(AgentError::invalid_input(
            format!("invalid aspect ratio `{raw}`: expected `W:H`"),
            Some("Pass positive integers separated by `:`, e.g. `4:5` or `16:9`.".to_owned()),
        ));
    };
    let w = ws.trim().parse::<u32>().map_err(|e| {
        AgentError::invalid_input(format!("invalid aspect width `{ws}` in `{raw}`: {e}"), None)
    })?;
    let h = hs.trim().parse::<u32>().map_err(|e| {
        AgentError::invalid_input(
            format!("invalid aspect height `{hs}` in `{raw}`: {e}"),
            None,
        )
    })?;
    if w == 0 || h == 0 {
        return Err(AgentError::invalid_input(
            format!("aspect ratio `{raw}` must have width and height >= 1"),
            None,
        ));
    }
    Ok((w, h))
}

/// Parse `--anchor` as a named position or `ax,ay` in `[0, 1]`.
pub fn parse_anchor_cli(raw: &str) -> AgentResult<[f64; 2]> {
    let lower = raw.trim().to_ascii_lowercase();
    let named = match lower.as_str() {
        "center" => Some([0.5, 0.5]),
        "top" => Some([0.5, 0.0]),
        "bottom" => Some([0.5, 1.0]),
        "left" => Some([0.0, 0.5]),
        "right" => Some([1.0, 0.5]),
        "top-left" | "top_left" => Some([0.0, 0.0]),
        "top-right" | "top_right" => Some([1.0, 0.0]),
        "bottom-left" | "bottom_left" => Some([0.0, 1.0]),
        "bottom-right" | "bottom_right" => Some([1.0, 1.0]),
        _ => None,
    };
    if let Some(pt) = named {
        return Ok(pt);
    }
    let pt = parse_pair_f64_cli(raw, "anchor")?;
    check_range_f64("anchor[0]", pt[0], 0.0, 1.0)?;
    check_range_f64("anchor[1]", pt[1], 0.0, 1.0)?;
    Ok(pt)
}

/// Parse a comma-separated pair of finite `f64` values (`a,b`).
pub fn parse_pair_f64_cli(raw: &str, label: &str) -> AgentResult<[f64; 2]> {
    let parts: Vec<&str> = raw.trim().split(',').collect();
    if parts.len() != 2 {
        return Err(AgentError::invalid_input(
            format!("invalid {label} `{raw}`: expected two comma-separated numbers `x,y`"),
            None,
        ));
    }
    Ok([
        parse_finite_f64(parts[0], label)?,
        parse_finite_f64(parts[1], label)?,
    ])
}

/// Parse `--output-size` (`WxH`, e.g. `1920x1080`).
pub fn parse_output_size_cli(raw: &str) -> AgentResult<[u32; 2]> {
    let trimmed = raw.trim();
    let Some((ws, hs)) = trimmed.split_once(['x', 'X']) else {
        return Err(AgentError::invalid_input(
            format!("invalid output size `{raw}`: expected `WxH`"),
            Some("Pass positive pixel dimensions such as `1920x1080`.".to_owned()),
        ));
    };
    let w = ws.trim().parse::<u32>().map_err(|e| {
        AgentError::invalid_input(format!("invalid output width `{ws}` in `{raw}`: {e}"), None)
    })?;
    let h = hs.trim().parse::<u32>().map_err(|e| {
        AgentError::invalid_input(
            format!("invalid output height `{hs}` in `{raw}`: {e}"),
            None,
        )
    })?;
    if w == 0 || h == 0 {
        return Err(AgentError::invalid_input(
            format!("output size `{raw}` must have width and height >= 1"),
            None,
        ));
    }
    Ok([w, h])
}

/// Parse `--homography` as 9 comma-separated row-major finite `f64` entries.
pub fn parse_homography_cli(raw: &str) -> AgentResult<[[f64; 3]; 3]> {
    let parts: Vec<&str> = raw.trim().split(',').collect();
    if parts.len() != 9 {
        return Err(AgentError::invalid_input(
            format!(
                "invalid homography `{raw}`: expected 9 comma-separated row-major numbers, got {}",
                parts.len()
            ),
            Some("Pass `h00,h01,h02,h10,h11,h12,h20,h21,h22`.".to_owned()),
        ));
    }
    let mut m = [[0.0f64; 3]; 3];
    for (idx, part) in parts.iter().enumerate() {
        m[idx / 3][idx % 3] = parse_finite_f64(part, "homography")?;
    }
    Ok(m)
}

// ============================================================================
// Public execution entrypoints: fit_style_paths, apply_style_path, geometry_path
// ============================================================================

struct LoadedFitPair {
    mosaic: RawMosaicBuffer,
    develop: DevelopParams,
    target_linear: Vec<[f32; 4]>,
    live_bytes: u64,
}

/// Fit a 6-stage [`StyleProfile`] from `1..=MAX_STYLE_FIT_PAIRS` aligned
/// `(RAW, target)` image pairs under `ctx.budget()`, writing `.toml`/`.json`
/// and an optional SHA-256-linked Stage 4 residual `.cube` 3D LUT.
///
/// When `req.cube` is `None`, `profile.color_grade.residual_lut` is cleared so
/// the written profile remains self-contained and directly applicable without a
/// dangling external LUT reference.
pub fn fit_style_paths(req: &FitStyleRequest, ctx: &AgentContext) -> AgentResult<FitStyleReport> {
    let started = Instant::now();
    let budget = ctx.budget();
    budget.validate().map_err(AgentError::from)?;

    if req.pairs.is_empty() {
        return Err(AgentError::invalid_input(
            "fit-style requires at least one `(RAW, target)` pair",
            Some("Pass `--pair <raw> <target>` one or more times.".to_owned()),
        ));
    }
    if req.pairs.len() > MAX_STYLE_FIT_PAIRS {
        return Err(AgentError::budget_exceeded(
            BudgetKind::Frames,
            MAX_STYLE_FIT_PAIRS as u64,
            req.pairs.len() as u64,
            None,
            format!(
                "fit-style accepts at most {MAX_STYLE_FIT_PAIRS} pairs per call, got {}",
                req.pairs.len()
            ),
        ));
    }
    if !(MIN_FIT_LUT_SIZE..=MAX_FIT_LUT_SIZE).contains(&req.lut_size) {
        return Err(AgentError::invalid_input(
            format!(
                "lut_size {} is outside [{MIN_FIT_LUT_SIZE}, {MAX_FIT_LUT_SIZE}]",
                req.lut_size
            ),
            Some(format!(
                "Choose a LUT size in {MIN_FIT_LUT_SIZE}..={MAX_FIT_LUT_SIZE} (default {DEFAULT_FIT_LUT_SIZE})."
            )),
        ));
    }

    validate_output_path(&req.output, "output")?;
    let profile_format = StyleProfileFormat::resolve(req.profile_format, &req.output)?;
    if let Some(ref cube_path) = req.cube {
        validate_output_path(cube_path, "cube")?;
        if paths_collide(&req.output, cube_path) {
            return Err(AgentError::invalid_input(
                "profile `output` and `cube` must be distinct paths",
                Some("Choose separate filenames, e.g. `look.toml` and `look.cube`.".to_owned()),
            ));
        }
    }
    if let Some(ref dcp_path) = req.dcp {
        validate_path_arg(dcp_path, "dcp")?;
        reject_output_collision(&req.output, "output", dcp_path, "dcp")?;
        if let Some(ref cube_path) = req.cube {
            reject_output_collision(cube_path, "cube", dcp_path, "dcp")?;
        }
    }
    for pair in &req.pairs {
        validate_path_arg(&pair.raw, "raw")?;
        validate_path_arg(&pair.target, "target")?;
        reject_output_collision(&req.output, "output", &pair.raw, "raw input")?;
        reject_output_collision(&req.output, "output", &pair.target, "target input")?;
        if let Some(ref cube_path) = req.cube {
            reject_output_collision(cube_path, "cube", &pair.raw, "raw input")?;
            reject_output_collision(cube_path, "cube", &pair.target, "target input")?;
        }
    }

    let explicit_cam = resolve_camera_profile(req.camera_profile.as_deref(), ctx)?;

    let mut opts = if req.pairs.len() == 1 {
        LookFitOptions::single_pair()
    } else {
        LookFitOptions::multi_pair()
    };
    opts.lut_size = req.lut_size;
    opts.fit_spatial = req.fit_spatial;
    opts.grain_seed = req.grain_seed;
    opts.validate()
        .map_err(|e| AgentError::invalid_input(format!("invalid fit options: {e}"), None))?;

    let mut total_bytes_read = 0u64;
    let mut retained_live = 0u64;

    let dcp = match req.dcp {
        Some(ref p) => {
            let (profile, n_read) = load_dcp_file(p, budget)?;
            total_bytes_read = add_bytes_read(total_bytes_read, n_read, budget)?;
            Some(profile)
        }
        None => None,
    };
    check_wall_timeout(started, budget)?;

    let simd = ctx.img().simd_enabled();
    let mut loaded = try_alloc_cap::<LoadedFitPair>(req.pairs.len())?;
    for (idx, pair) in req.pairs.iter().enumerate() {
        let raw_budget = remaining_budget(budget, retained_live, total_bytes_read)?;
        let (mosaic, develop, raw_io) =
            load_raw_required(&pair.raw, explicit_cam, ctx, &raw_budget, simd)?;
        total_bytes_read = add_bytes_read(total_bytes_read, raw_io.bytes_read, budget)?;
        let mosaic_bytes = (mosaic.samples.len() as u64)
            .checked_mul(2)
            .ok_or_else(|| AgentError::from(ImgError::overflow("fit_mosaic_bytes", None, None)))?;
        retained_live = add_live_bytes(retained_live, mosaic_bytes, budget)?;
        check_wall_timeout(started, budget)?;

        let tgt_budget = remaining_budget(budget, retained_live, total_bytes_read)?;
        let tgt_ctx = ctx.with_budget(tgt_budget.clone())?;
        let (target_linear, tw, th, tgt_io) =
            load_decoded_linear_srgb(&pair.target, &tgt_ctx, &tgt_budget)?;
        total_bytes_read = add_bytes_read(total_bytes_read, tgt_io.bytes_read, budget)?;

        let rw = mosaic.width();
        let rh = mosaic.height();
        if (tw, th) != (rw, rh) {
            return Err(AgentError::invalid_input(
                format!(
                    "pair {idx} dimension mismatch: RAW `{}` is {rw}x{rh}, target `{}` is {tw}x{th}",
                    pair.raw.display(),
                    pair.target.display()
                ),
                Some(
                    "Supply pixel-aligned RAW and target images with identical width and height."
                        .to_owned(),
                ),
            ));
        }

        let tgt_bytes = (target_linear.len() as u64)
            .checked_mul(16)
            .ok_or_else(|| AgentError::from(ImgError::overflow("fit_target_bytes", None, None)))?;
        retained_live = add_live_bytes(retained_live, tgt_bytes, budget)?;
        loaded.push(LoadedFitPair {
            mosaic,
            develop,
            target_linear,
            live_bytes: mosaic_bytes.saturating_add(tgt_bytes),
        });
        check_wall_timeout(started, budget)?;
    }

    let mut raw_pairs = try_alloc_cap::<RawStylePair<'_>>(loaded.len())?;
    for item in &loaded {
        raw_pairs.push(RawStylePair {
            mosaic: &item.mosaic,
            develop: &item.develop,
            target_rgba: &item.target_linear,
            target_color_space: LutColorSpace::LinearSrgb,
        });
    }
    let fit_budget = remaining_budget(budget, retained_live, 0)?;
    let FittedStyleProfile {
        profile: mut fitted_profile,
        residual_lut,
    } = fit_style_from_raw_pairs_with_simd(&raw_pairs, dcp.as_ref(), &opts, &fit_budget, simd)
        .map_err(AgentError::from)?;
    drop(raw_pairs);
    check_wall_timeout(started, budget)?;

    fitted_profile.name = req.name.clone();
    if let Some(mode) = req.mode {
        fitted_profile.default_apply_mode = mode.into();
    }

    let lut_live_bytes = (residual_lut.entries().len() as u64).saturating_mul(12);
    let (cube_payload, cube_sha_hex, residual_lut_linked, kept_lut) = if let Some(ref cube_path) =
        req.cube
    {
        let ser_budget = remaining_budget(budget, retained_live.saturating_add(lut_live_bytes), 0)?;
        let cube_opts = CubeWriteOptions {
            color_space: Some(fitted_profile.color_grade.lut_color_space),
            comments: &[],
        };
        let bytes = residual_lut
            .to_cube_bytes_with_options(&cube_opts, &ser_budget)
            .map_err(AgentError::from)?;
        let digest = sha256_digest(&bytes);
        let hex_str = hex::encode(digest);
        if let Some(ref mut lut_ref) = fitted_profile.color_grade.residual_lut {
            lut_ref.digest = Some(digest);
        }
        let rel_hint = compute_safe_relative_hint(&req.output, cube_path);
        let linked = rel_hint.is_some();
        fitted_profile.residual_lut_path = rel_hint;
        (Some(bytes), Some(hex_str), linked, Some(residual_lut))
    } else {
        // Release the residual 3D LUT before the eval loop so live memory matches
        // `fixed_lut_live == 0` when `--cube` is omitted.
        drop(residual_lut);
        fitted_profile.color_grade.residual_lut = None;
        fitted_profile.residual_lut_path = None;
        (None, None, false, None)
    };
    fitted_profile.validate().map_err(AgentError::from)?;

    let mut eval_profile = fitted_profile.clone();
    eval_profile.grain = None;
    let eval_lut = kept_lut.as_ref();
    let eval_apply = RawStyleApply {
        profile: &eval_profile,
        residual_lut: eval_lut,
        dcp_override: None,
        options: StyleApplyOptions::with_mode(fitted_profile.default_apply_mode),
    };
    let fixed_lut_live = if eval_lut.is_some() {
        lut_live_bytes
    } else {
        0
    }
    .saturating_add(cube_payload.as_ref().map_or(0, |b| b.len() as u64));

    let pair_count = loaded.len();
    let mut pair_metrics = try_alloc_cap::<PairFitMetrics>(pair_count)?;
    let mut total_samples = 0u64;
    let mut weighted_de = 0.0f64;
    let mut weighted_mse = 0.0f64;
    let mut worst_p95 = 0.0f64;
    let mut global_max_de = 0.0f64;

    for (index, item) in loaded.into_iter().enumerate() {
        let w = item.mosaic.width();
        let h = item.mosaic.height();
        let dev_budget = remaining_budget(budget, retained_live.saturating_add(fixed_lut_live), 0)?;
        let (pred, apply_rep) = develop_raw_with_style_with_simd(
            &item.mosaic,
            &item.develop,
            &eval_apply,
            &dev_budget,
            simd,
        )
        .map_err(AgentError::from)?;
        let pred_bytes = (pred.len() as u64).saturating_mul(16);
        let eval_budget = remaining_budget(
            budget,
            retained_live
                .saturating_add(fixed_lut_live)
                .saturating_add(pred_bytes),
            0,
        )?;
        let cm = evaluate_color_match_rgba_f32(
            w,
            h,
            &pred,
            &item.target_linear,
            ColorMatchOptions {
                color_space: LutColorSpace::LinearSrgb,
                include_residuals: false,
                clip_threshold: opts.clip_threshold,
            },
            &eval_budget,
        )
        .map_err(AgentError::from)?;
        drop(pred);
        retained_live = retained_live.saturating_sub(item.live_bytes);
        drop(item);

        let n = cm.sample_count as u64;
        if n > 0 {
            let nf = n as f64;
            total_samples = total_samples.saturating_add(n);
            weighted_de += cm.mean_de2000 * nf;
            if let Some(psnr) = cm.psnr_db {
                weighted_mse += 10.0f64.powf(-psnr / 10.0) * nf;
            }
        }
        worst_p95 = worst_p95.max(cm.p95_de2000);
        global_max_de = global_max_de.max(cm.max_de2000);
        pair_metrics.push(PairFitMetrics {
            index,
            width: w,
            height: h,
            sample_count: cm.sample_count,
            mean_de2000: cm.mean_de2000,
            p95_de2000: cm.p95_de2000,
            max_de2000: cm.max_de2000,
            psnr_db: cm.psnr_db,
            predicted_clip_fraction: cm.predicted_clip_fraction,
            target_clip_fraction: cm.target_clip_fraction,
            raw_clipped_fraction: apply_rep.raw_clipped_fraction,
        });
        check_wall_timeout(started, budget)?;
    }

    let (mean_de2000, psnr_db) = if pair_metrics.len() == 1 {
        (pair_metrics[0].mean_de2000, pair_metrics[0].psnr_db)
    } else if total_samples > 0 {
        let inv = 1.0 / (total_samples as f64);
        let pooled_mse = weighted_mse * inv;
        let psnr = if pooled_mse > 0.0 && pooled_mse.is_finite() {
            Some(-10.0 * pooled_mse.log10())
        } else {
            None
        };
        (weighted_de * inv, psnr)
    } else {
        (0.0, None)
    };

    drop(kept_lut);
    let profile_text = serialize_style_profile(&fitted_profile, profile_format)?;
    let profile_bytes_slice = profile_text.as_bytes();
    budget
        .check_alloc_bytes(profile_bytes_slice.len() as u64)
        .map_err(AgentError::from)?;
    let profile_sha256 = sha256_bytes(profile_bytes_slice);

    let cube_bytes_len = cube_payload.as_ref().map(Vec::len);
    if let (Some(cube_path), Some(bytes)) = (&req.cube, &cube_payload) {
        write_output_file(cube_path, bytes)?;
    }
    write_output_file(&req.output, profile_bytes_slice)?;

    let p = &fitted_profile;
    let edit_delta_val = serde_json::to_value(p.raw_edit.edit_delta)
        .map_err(|e| AgentError::internal(format!("failed to serialize edit_delta: {e}")))?;
    let stages = StyleStagesSummary {
        sensor_dcp: p.sensor_dcp.is_some(),
        highlight_recovery: enum_label(&p.highlight_recovery.mode),
        highlight_compression_active: !p.raw_edit.highlight_compression.is_off(),
        lut_size: p.color_grade.lut_size,
        lut_color_space: enum_label(&p.color_grade.lut_color_space),
        covered_cell_fraction: p.color_grade.covered_cell_fraction,
        sample_count: p.color_grade.sample_count,
        residual_lut: p.color_grade.residual_lut.is_some(),
        vignette: opt_to_value(p.vignette.as_ref())?,
        halation: opt_to_value(p.halation.as_ref())?,
        clarity: opt_to_value(p.clarity.as_ref())?,
        sharpen: opt_to_value(p.sharpen.as_ref())?,
        grain: opt_to_value(p.grain.as_ref())?,
    };

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(FitStyleReport {
        schema_version: STYLE_FIT_SCHEMA_VERSION.to_owned(),
        profile_path: req.output.display().to_string(),
        profile_format,
        profile_bytes: profile_bytes_slice.len(),
        profile_sha256,
        cube_path: req.cube.as_ref().map(|c| c.display().to_string()),
        cube_bytes: cube_bytes_len,
        cube_sha256: cube_sha_hex,
        residual_lut_linked,
        pair_count,
        default_apply_mode: p.default_apply_mode.into(),
        mean_de2000,
        p95_de2000: worst_p95,
        max_de2000: global_max_de,
        psnr_db,
        learned_ev_delta: p.raw_edit.edit_delta.ev_delta,
        learned_wb_temp_delta: p.raw_edit.edit_delta.wb_temp_delta,
        learned_wb_tint_delta: p.raw_edit.edit_delta.wb_tint_delta,
        target_highlight_ceiling: p.raw_edit.target_highlight_ceiling,
        edit_delta: edit_delta_val,
        reference_source_headroom: p.raw_edit.reference_source_headroom.into(),
        target_headroom: p.raw_edit.target_headroom.into(),
        stages,
        pairs: pair_metrics,
        total_bytes_read,
        elapsed_ms,
    })
}

/// Apply an optional [`StyleProfile`] (`.toml`/`.json`), optional `.cube` LUT,
/// per-photo editorial overrides, and optional single-pass geometry/crop to a
/// single RAW/DNG or decoded image under `ctx.budget()`.
pub fn apply_style_path(
    req: &ApplyStyleRequest,
    ctx: &AgentContext,
) -> AgentResult<ApplyStyleReport> {
    let started = Instant::now();
    let budget = ctx.budget();
    budget.validate().map_err(AgentError::from)?;

    validate_path_arg(&req.input, "input")?;
    validate_output_path(&req.output, "output")?;
    reject_output_collision(&req.output, "output", &req.input, "input")?;
    if let Some(ref p) = req.profile {
        validate_path_arg(p, "profile")?;
        reject_output_collision(&req.output, "output", p, "profile")?;
    }
    if let Some(ref c) = req.cube {
        validate_path_arg(c, "cube")?;
        reject_output_collision(&req.output, "output", c, "cube")?;
    }
    if let Some(ref d) = req.dcp {
        validate_path_arg(d, "dcp")?;
        reject_output_collision(&req.output, "output", d, "dcp")?;
    }

    req.overrides.validate()?;
    let geom_tf = if req.geometry.is_empty() {
        None
    } else {
        Some(req.geometry.to_transform()?)
    };
    let target_fmt = resolve_output_format(
        req.out_format.as_deref(),
        None,
        Some(&req.output),
        CodecFormat::Png,
    )?;
    if matches!(target_fmt, CodecFormat::Raw | CodecFormat::Dng) {
        return Err(AgentError::unsupported(
            format!(
                "apply-style cannot encode output format `{}`",
                target_fmt.id()
            ),
            Some(
                "Choose an image output format such as png, jpeg, webp, tiff, exr, or hdr."
                    .to_owned(),
            ),
        ));
    }
    let explicit_cam = resolve_camera_profile(req.camera_profile.as_deref(), ctx)?;

    let mut total_bytes_read = 0u64;
    let mut profile = match req.profile {
        Some(ref p) => {
            let (mut prof, n_read) = load_style_profile_file(p, budget)?;
            total_bytes_read = add_bytes_read(total_bytes_read, n_read, budget)?;
            req.overrides.apply_to_profile(&mut prof)?;
            Some(prof)
        }
        None => {
            validate_standalone_mode(req.mode)?;
            None
        }
    };

    let (loaded_lut, resolved_cube_path) = resolve_and_load_cube(
        req.profile.as_deref(),
        profile.as_ref(),
        req.cube.as_deref(),
        budget,
        &mut total_bytes_read,
    )?;
    if let Some(ref cp) = resolved_cube_path {
        reject_output_collision(&req.output, "output", cp, "cube")?;
    }
    let lut_live_bytes = loaded_lut
        .as_ref()
        .map_or(0u64, |l| (l.entries().len() as u64).saturating_mul(12));

    let dcp = match req.dcp {
        Some(ref p) => {
            let dcp_budget = remaining_budget(budget, lut_live_bytes, total_bytes_read)?;
            let (d, n_read) = load_dcp_file(p, &dcp_budget)?;
            total_bytes_read = add_bytes_read(total_bytes_read, n_read, budget)?;
            Some(d)
        }
        None => None,
    };
    check_wall_timeout(started, budget)?;

    let apply_opts = StyleApplyOptions {
        mode: req.mode.map(AdaptiveApplyMode::from),
        grain_seed: req.overrides.grain_seed,
        ..StyleApplyOptions::default()
    };
    apply_opts.validate().map_err(AgentError::from)?;

    let simd = ctx.img().simd_enabled();
    let in_budget = remaining_budget(budget, lut_live_bytes, total_bytes_read)?;
    let opened = open_raw_or_decoded(&req.input, explicit_cam, ctx, &in_budget, simd)?;
    total_bytes_read = add_bytes_read(total_bytes_read, opened.bytes_read, budget)?;
    check_wall_timeout(started, budget)?;

    let (in_w, in_h) = match &opened.kind {
        OpenedInputKind::Raw { mosaic, .. } => (mosaic.width(), mosaic.height()),
        OpenedInputKind::Decoded(img) => (img.spec.width, img.spec.height),
    };
    let geom_plan = match geom_tf {
        Some(ref tf) => Some(plan_geometry(in_w, in_h, tf, budget).map_err(AgentError::from)?),
        None => None,
    };

    let styled = execute_style_on_input(
        opened,
        profile.take(),
        loaded_lut.as_ref(),
        dcp.as_ref(),
        (&req.overrides, &apply_opts),
        (budget, lut_live_bytes, simd),
    )?;
    drop(loaded_lut);
    drop(dcp);
    check_wall_timeout(started, budget)?;

    let mut rgba = styled.rgba;
    let mut out_w = styled.width;
    let mut out_h = styled.height;
    let mut out_has_alpha = styled.has_alpha;
    let mut geom_summary = None;

    if let (Some(tf), Some(plan)) = (&geom_tf, &geom_plan) {
        geom_summary = Some(GeometryPlanSummary::from(plan));
        let (gw, gh) = plan.output_dims();
        let rect = plan.output_rect();
        if plan.is_identity_warp() && rect.fits_in(out_w, out_h) {
            if (rect.x, rect.y, rect.width, rect.height) != (0, 0, out_w, out_h) {
                apply_crop_rgba_f32_in_place(out_w, out_h, &mut rgba, &CropSpec::Pixels(rect))
                    .map_err(AgentError::from)?;
            }
        } else {
            let src_bytes = (rgba.len() as u64).saturating_mul(16);
            let warp_budget = remaining_budget(budget, src_bytes, 0)?;
            let warped = plan
                .apply_rgba_f32(&rgba, &warp_budget)
                .map_err(AgentError::from)?;
            rgba = warped.pixels;
            if tf.border == BorderMode::Zero && !tf.auto_crop {
                out_has_alpha = true;
            }
        }
        out_w = gw;
        out_h = gh;
        check_wall_timeout(started, budget)?;
    }

    let (encode_ready, output_transfer) = pack_linear_srgb_for_encode(
        out_w,
        out_h,
        &mut rgba,
        target_fmt,
        out_has_alpha,
        styled.prefer_u16,
        budget,
    )?;
    drop(rgba);

    let encoded = ctx
        .img()
        .encode_bytes(&encode_ready, target_fmt)
        .map_err(AgentError::from)?;
    check_wall_timeout(started, budget)?;
    let output_sha256 = sha256_bytes(&encoded);
    let output_bytes = encoded.len();
    write_output_file(&req.output, &encoded)?;

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(ApplyStyleReport {
        schema_version: STYLE_APPLY_SCHEMA_VERSION.to_owned(),
        input_is_raw: styled.input_is_raw,
        input_width: styled.width,
        input_height: styled.height,
        output_width: out_w,
        output_height: out_h,
        output_format: target_fmt.id().to_owned(),
        output_transfer: output_transfer.to_owned(),
        output_path: req.output.display().to_string(),
        output_bytes,
        output_sha256,
        profile_path: req.profile.as_ref().map(|p| p.display().to_string()),
        cube_path: resolved_cube_path.map(|p| p.display().to_string()),
        mode: styled.mode,
        adaptive_ev_offset: styled.adaptive_ev_offset,
        raw_clipped_fraction: styled.raw_clipped_fraction,
        highlight_recovery_used: styled.highlight_recovery_used,
        applied_ev_delta: styled.applied_delta.ev_delta,
        applied_wb_temp_delta: styled.applied_delta.wb_temp_delta,
        applied_wb_tint_delta: styled.applied_delta.wb_tint_delta,
        source_headroom: styled.source_headroom,
        output_headroom: styled.output_headroom,
        active_stages: styled.active_stages,
        geometry: geom_summary,
        total_bytes_read,
        elapsed_ms,
    })
}

/// Execute a single-pass editorial geometry/perspective/crop transform on one
/// image file under `ctx.budget()`.
pub fn geometry_path(
    input: &Path,
    output: &Path,
    format_override: Option<&str>,
    spec: &GeometrySpec,
    ctx: &AgentContext,
) -> AgentResult<GeometryReport> {
    let started = Instant::now();
    let budget = ctx.budget();
    budget.validate().map_err(AgentError::from)?;

    validate_path_arg(input, "input")?;
    validate_output_path(output, "output")?;
    reject_output_collision(output, "output", input, "input")?;
    let transform = spec.to_transform()?;
    let target_fmt = resolve_output_format(format_override, None, Some(output), CodecFormat::Png)?;

    ensure_regular_file(input, "input")?;
    let source = FileSource::open(input)
        .map_err(|e| AgentError::io(format!("failed to open `{}`: {e}", input.display()), false))?;
    let (decoded, io_snapshot) = ctx.img().decode_source(&source).map_err(AgentError::from)?;
    check_wall_timeout(started, budget)?;

    let input_spec = decoded.spec.clone();
    let (transformed, plan) = ctx
        .img()
        .apply_geometry(&decoded, &transform)
        .map_err(AgentError::from)?;
    drop(decoded);
    check_wall_timeout(started, budget)?;

    let encode_ready = adapt_for_encode(&transformed, target_fmt, budget)?;
    drop(transformed);
    let encoded = ctx
        .img()
        .encode_bytes(&encode_ready, target_fmt)
        .map_err(AgentError::from)?;
    check_wall_timeout(started, budget)?;

    let output_sha256 = sha256_bytes(&encoded);
    let output_bytes = encoded.len();
    write_output_file(output, &encoded)?;

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(GeometryReport {
        input_spec,
        output_spec: encode_ready.spec,
        plan: GeometryPlanSummary::from(&plan),
        output_format: target_fmt.id().to_owned(),
        output_path: output.display().to_string(),
        output_bytes,
        output_sha256,
        io_snapshot,
        elapsed_ms,
    })
}

// ============================================================================
// Internal helpers: decoding, color conversion, style execution, path safety
// ============================================================================

enum RawKind {
    CameraRaw,
    Dng,
    Other(ContainerKind),
}

enum OpenedInputKind {
    Raw {
        mosaic: RawMosaicBuffer,
        develop: Box<DevelopParams>,
    },
    Decoded(DecodedImage),
}

struct OpenedInput {
    kind: OpenedInputKind,
    bytes_read: u64,
}

struct StyledPixels {
    rgba: Vec<[f32; 4]>,
    width: u32,
    height: u32,
    input_is_raw: bool,
    has_alpha: bool,
    prefer_u16: bool,
    mode: ApplyModeArg,
    adaptive_ev_offset: f32,
    raw_clipped_fraction: f32,
    highlight_recovery_used: String,
    applied_delta: EditDelta,
    source_headroom: HeadroomSummary,
    output_headroom: HeadroomSummary,
    active_stages: ActiveStagesSummary,
}

fn execute_style_on_input(
    opened: OpenedInput,
    profile: Option<StyleProfile>,
    lut: Option<&CubeLut>,
    dcp: Option<&DngCameraProfile>,
    (overrides, apply_opts): (&StyleOverrides, &StyleApplyOptions),
    (budget, lut_live_bytes, simd): (&ResourceBudget, u64, bool),
) -> AgentResult<StyledPixels> {
    match opened.kind {
        OpenedInputKind::Raw { mosaic, develop } => {
            let w = mosaic.width();
            let h = mosaic.height();
            let mosaic_bytes = (mosaic.samples.len() as u64).saturating_mul(2);
            let dev_budget =
                remaining_budget(budget, lut_live_bytes.saturating_add(mosaic_bytes), 0)?;
            if let Some(ref prof) = profile {
                let apply = RawStyleApply {
                    profile: prof,
                    residual_lut: lut,
                    dcp_override: dcp,
                    options: *apply_opts,
                };
                let (rgba, rep) =
                    develop_raw_with_style_with_simd(&mosaic, &develop, &apply, &dev_budget, simd)
                        .map_err(AgentError::from)?;
                let active_stages = summarize_active_stages(
                    &prof.spatial_stages(),
                    lut.is_some(),
                    apply_opts.grain_seed,
                );
                Ok(StyledPixels {
                    rgba,
                    width: w,
                    height: h,
                    input_is_raw: true,
                    has_alpha: false,
                    prefer_u16: false,
                    mode: rep.look.mode.into(),
                    adaptive_ev_offset: rep.look.adaptive_ev_offset,
                    raw_clipped_fraction: rep.raw_clipped_fraction,
                    highlight_recovery_used: enum_label(&rep.highlight_recovery_used),
                    applied_delta: rep.look.applied_edit_delta,
                    source_headroom: rep.look.source_headroom.into(),
                    output_headroom: rep.look.output_headroom.into(),
                    active_stages,
                })
            } else {
                let (delta, spatial) = overrides.to_standalone_parts()?;
                let mut dev = *develop;
                dev.clamp_output = false;
                if let Some(d) = dcp {
                    dev.smart_raw.dcp_profile = Some(Box::new(d.clone()));
                }
                let mut rgba = develop_raw_pixels_with_simd(&mosaic, &dev, &dev_budget, simd)
                    .map_err(AgentError::from)?;
                drop(mosaic);
                let frame_bytes = (rgba.len() as u64).saturating_mul(16);
                let rem = remaining_budget(budget, lut_live_bytes.saturating_add(frame_bytes), 0)?;
                let src_h = measure_headroom_rgba_f32(w, h, &rgba, DEFAULT_CLIP_THRESHOLD, &rem)
                    .map_err(AgentError::from)?;
                apply_standalone_stages(
                    w,
                    h,
                    &mut rgba,
                    &delta,
                    &spatial,
                    (lut, apply_opts.grain_seed),
                    &rem,
                )?;
                let out_h = measure_headroom_rgba_f32(w, h, &rgba, DEFAULT_CLIP_THRESHOLD, &rem)
                    .map_err(AgentError::from)?;
                Ok(StyledPixels {
                    rgba,
                    width: w,
                    height: h,
                    input_is_raw: true,
                    has_alpha: false,
                    prefer_u16: false,
                    mode: ApplyModeArg::Static,
                    adaptive_ev_offset: 0.0,
                    raw_clipped_fraction: 0.0,
                    highlight_recovery_used: enum_label(&HighlightRecoveryMode::None),
                    applied_delta: delta,
                    source_headroom: src_h.into(),
                    output_headroom: out_h.into(),
                    active_stages: summarize_active_stages(
                        &spatial,
                        lut.is_some(),
                        apply_opts.grain_seed,
                    ),
                })
            }
        }
        OpenedInputKind::Decoded(img) => {
            if dcp.is_some() {
                return Err(AgentError::invalid_input(
                    "`--dcp` applies only to RAW/DNG inputs",
                    Some(
                        "Omit `--dcp` when applying a style to an already-decoded image."
                            .to_owned(),
                    ),
                ));
            }
            let w = img.spec.width;
            let h = img.spec.height;
            let px = budget.check_dimensions(w, h).map_err(AgentError::from)?;
            let frame_bytes = px.checked_mul(16).ok_or_else(|| {
                AgentError::from(ImgError::overflow("apply_style_frame_bytes", None, None))
            })?;
            let img_bytes = img.spec.buffer_bytes_u64().map_err(AgentError::from)?;
            budget
                .check_alloc_bytes(
                    lut_live_bytes
                        .saturating_add(img_bytes)
                        .saturating_add(frame_bytes),
                )
                .map_err(AgentError::from)?;
            let has_alpha =
                img.spec.format.layout.has_alpha() && img.spec.color.alpha != AlphaMode::Opaque;
            let prefer_u16 = img.spec.format.sample_type == SampleType::U16;
            let color = img.spec.color.clone();
            let mut rgba = img.to_rgba_f32().map_err(AgentError::from)?;
            drop(img);

            let rem = remaining_budget(budget, lut_live_bytes.saturating_add(frame_bytes), 0)?;
            convert_rgba_to_linear_srgb_in_place(&mut rgba, &color, &rem)?;

            if let Some(ref prof) = profile {
                let rep = prof
                    .apply_rgba_f32(w, h, &mut rgba, lut, apply_opts, &rem)
                    .map_err(AgentError::from)?;
                Ok(StyledPixels {
                    rgba,
                    width: w,
                    height: h,
                    input_is_raw: false,
                    has_alpha,
                    prefer_u16,
                    mode: rep.look.mode.into(),
                    adaptive_ev_offset: rep.look.adaptive_ev_offset,
                    raw_clipped_fraction: 0.0,
                    highlight_recovery_used: enum_label(&HighlightRecoveryMode::None),
                    applied_delta: rep.look.applied_edit_delta,
                    source_headroom: rep.look.source_headroom.into(),
                    output_headroom: rep.look.output_headroom.into(),
                    active_stages: summarize_active_stages(
                        &prof.spatial_stages(),
                        lut.is_some(),
                        apply_opts.grain_seed,
                    ),
                })
            } else {
                let (delta, spatial) = overrides.to_standalone_parts()?;
                let src_h = measure_headroom_rgba_f32(w, h, &rgba, DEFAULT_CLIP_THRESHOLD, &rem)
                    .map_err(AgentError::from)?;
                apply_standalone_stages(
                    w,
                    h,
                    &mut rgba,
                    &delta,
                    &spatial,
                    (lut, apply_opts.grain_seed),
                    &rem,
                )?;
                let out_h = measure_headroom_rgba_f32(w, h, &rgba, DEFAULT_CLIP_THRESHOLD, &rem)
                    .map_err(AgentError::from)?;
                Ok(StyledPixels {
                    rgba,
                    width: w,
                    height: h,
                    input_is_raw: false,
                    has_alpha,
                    prefer_u16,
                    mode: ApplyModeArg::Static,
                    adaptive_ev_offset: 0.0,
                    raw_clipped_fraction: 0.0,
                    highlight_recovery_used: enum_label(&HighlightRecoveryMode::None),
                    applied_delta: delta,
                    source_headroom: src_h.into(),
                    output_headroom: out_h.into(),
                    active_stages: summarize_active_stages(
                        &spatial,
                        lut.is_some(),
                        apply_opts.grain_seed,
                    ),
                })
            }
        }
    }
}

fn apply_standalone_stages(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    delta: &EditDelta,
    spatial: &SpatialStages,
    (lut, grain_seed): (Option<&CubeLut>, Option<u32>),
    budget: &ResourceBudget,
) -> AgentResult<()> {
    let scratch = spatial
        .peak_scratch_bytes(width, height)
        .map_err(AgentError::from)?;
    if scratch > 0 {
        budget
            .check_alloc_bytes(scratch)
            .map_err(AgentError::from)?;
    }
    if *delta != EditDelta::identity() {
        apply_edit_delta_rgba_f32(rgba, delta).map_err(AgentError::from)?;
    }
    if let Some(ref vig) = spatial.vignette.filter(|v| !v.is_identity()) {
        apply_vignette_rgba_f32(width, height, rgba, vig, budget).map_err(AgentError::from)?;
    }
    if let Some(ref hal) = spatial.halation.filter(|h| !h.is_identity()) {
        apply_halation_rgba_f32(width, height, rgba, hal, budget).map_err(AgentError::from)?;
    }
    if let Some(cube) = lut {
        let opts = LutApplyOptions {
            interpolation: ClutInterpolation::Tetrahedral,
            color_space: cube.color_space().unwrap_or(LutColorSpace::LinearSrgb),
            strength: 1.0,
        };
        apply_cube_lut_rgba_f32(rgba, cube, opts).map_err(AgentError::from)?;
    }
    if let Some(ref cl) = spatial.clarity.filter(|c| !c.is_identity()) {
        apply_clarity_rgba_f32(width, height, rgba, cl, budget).map_err(AgentError::from)?;
    }
    if let Some(ref sh) = spatial.sharpen.filter(|s| !s.is_identity()) {
        apply_sharpen_rgba_f32(width, height, rgba, sh, budget).map_err(AgentError::from)?;
    }
    if let Some(ref gr) = spatial.grain.filter(|g| !g.is_identity()) {
        apply_grain_rgba_f32(width, height, rgba, gr, grain_seed, budget)
            .map_err(AgentError::from)?;
    }
    Ok(())
}

fn summarize_active_stages(
    spatial: &SpatialStages,
    has_lut: bool,
    seed_override: Option<u32>,
) -> ActiveStagesSummary {
    let active_grain = spatial.grain.filter(|g| !g.is_identity());
    ActiveStagesSummary {
        vignette: spatial.vignette.is_some_and(|v| !v.is_identity()),
        halation: spatial.halation.is_some_and(|h| !h.is_identity()),
        residual_lut: has_lut,
        clarity: spatial.clarity.is_some_and(|c| !c.is_identity()),
        sharpen: spatial.sharpen.is_some_and(|s| !s.is_identity()),
        grain: active_grain.is_some(),
        grain_seed: active_grain.map(|g| seed_override.unwrap_or(g.seed)),
    }
}

fn sniff_raw_kind(
    metered: &MeteredSource<FileSource>,
    budget: &ResourceBudget,
) -> AgentResult<RawKind> {
    let source_len = metered.len();
    if let Some(total) = source_len {
        if total == 0 {
            return Err(ImgError::malformed("empty byte source", Some(0)).into());
        }
        budget.check_bytes_read(total).map_err(AgentError::from)?;
    }
    let window_cap = usize::try_from(budget.max_bytes_read.min(PREFLIGHT_HEADER_WINDOW as u64))
        .unwrap_or(PREFLIGHT_HEADER_WINDOW);
    let to_read = source_len.map_or(window_cap, |n| {
        usize::try_from(n).unwrap_or(window_cap).min(window_cap)
    });
    let mut head = try_alloc_zeroed(to_read, budget)?;
    let mut filled = 0usize;
    while filled < head.len() {
        let n = metered
            .read_at(filled as u64, &mut head[filled..])
            .map_err(AgentError::from)?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    head.truncate(filled);
    let is_complete =
        filled < window_cap || source_len.is_some_and(|total| (filled as u64) >= total);
    let preflight =
        check_container_prefix_preflight(&head, is_complete, budget).map_err(AgentError::from)?;
    let is_camera_raw = preflight.container == ContainerKind::Raw
        || (matches!(
            preflight.container,
            ContainerKind::Tiff | ContainerKind::Isobmff
        ) && looks_like_camera_raw(&head));
    if is_camera_raw {
        return Ok(RawKind::CameraRaw);
    }
    if preflight.container == ContainerKind::Tiff && looks_like_dng(&head) {
        return Ok(RawKind::Dng);
    }
    Ok(RawKind::Other(preflight.container))
}

fn decode_raw_from_metered(
    kind: RawKind,
    metered: &MeteredSource<FileSource>,
    explicit_cam: Option<&CameraProfile>,
    ctx: &AgentContext,
    budget: &ResourceBudget,
    simd: bool,
) -> AgentResult<(RawMosaicBuffer, DevelopParams)> {
    match kind {
        RawKind::CameraRaw => {
            let raw = decode_camera_raw_source_with_simd(metered, budget, simd)
                .map_err(AgentError::from)?;
            let fallback = explicit_cam.or_else(|| ctx.cameras().lookup_for_raw(&raw.metadata));
            let params = DevelopParams::from_camera_raw_metadata(&raw.metadata, fallback)
                .map_err(AgentError::from)?;
            Ok((raw.mosaic, params))
        }
        RawKind::Dng => {
            let dng =
                decode_dng_source_with_simd(metered, budget, simd).map_err(AgentError::from)?;
            let fallback = explicit_cam.or_else(|| lookup_dng_camera(&dng.metadata, ctx));
            let params = DevelopParams::from_dng_metadata(&dng.metadata, fallback)
                .map_err(AgentError::from)?;
            Ok((dng.mosaic, params))
        }
        RawKind::Other(container) => Err(AgentError::invalid_input(
            format!("expected a CFA RAW or DNG source image, got {container:?}"),
            Some(
                "Pass a DNG or supported camera RAW file as the first argument of `--pair`."
                    .to_owned(),
            ),
        )),
    }
}

fn load_raw_required(
    path: &Path,
    explicit_cam: Option<&CameraProfile>,
    ctx: &AgentContext,
    budget: &ResourceBudget,
    simd: bool,
) -> AgentResult<(RawMosaicBuffer, DevelopParams, IoSnapshot)> {
    ensure_regular_file(path, "raw")?;
    let source = FileSource::open(path)
        .map_err(|e| AgentError::io(format!("failed to open `{}`: {e}", path.display()), false))?;
    let metered = MeteredSource::with_budget(source, budget.clone());
    let kind = sniff_raw_kind(&metered, budget)?;
    let (mosaic, params) =
        decode_raw_from_metered(kind, &metered, explicit_cam, ctx, budget, simd)?;
    Ok((mosaic, params, metered.meter().snapshot()))
}

fn open_raw_or_decoded(
    path: &Path,
    explicit_cam: Option<&CameraProfile>,
    ctx: &AgentContext,
    budget: &ResourceBudget,
    simd: bool,
) -> AgentResult<OpenedInput> {
    ensure_regular_file(path, "input")?;
    let source = FileSource::open(path)
        .map_err(|e| AgentError::io(format!("failed to open `{}`: {e}", path.display()), false))?;
    let metered = MeteredSource::with_budget(source, budget.clone());
    let kind = sniff_raw_kind(&metered, budget)?;
    match kind {
        RawKind::CameraRaw | RawKind::Dng => {
            let (mosaic, params) =
                decode_raw_from_metered(kind, &metered, explicit_cam, ctx, budget, simd)?;
            Ok(OpenedInput {
                kind: OpenedInputKind::Raw {
                    mosaic,
                    develop: Box::new(params),
                },
                bytes_read: metered.meter().snapshot().bytes_read,
            })
        }
        RawKind::Other(_) => {
            if explicit_cam.is_some() {
                return Err(AgentError::invalid_input(
                    "`--camera-profile` applies only to RAW/DNG inputs",
                    Some(
                        "Omit `--camera-profile` when applying a style to an already-decoded image."
                            .to_owned(),
                    ),
                ));
            }
            let dec_ctx = ctx.with_budget(budget.clone())?;
            let (decoded, _snap) = dec_ctx
                .img()
                .decode_source(&metered)
                .map_err(AgentError::from)?;
            Ok(OpenedInput {
                kind: OpenedInputKind::Decoded(decoded),
                bytes_read: metered.meter().snapshot().bytes_read,
            })
        }
    }
}

fn load_decoded_linear_srgb(
    path: &Path,
    ctx: &AgentContext,
    budget: &ResourceBudget,
) -> AgentResult<(Vec<[f32; 4]>, u32, u32, IoSnapshot)> {
    ensure_regular_file(path, "target")?;
    let source = FileSource::open(path)
        .map_err(|e| AgentError::io(format!("failed to open `{}`: {e}", path.display()), false))?;
    let (decoded, io_snap) = ctx.img().decode_source(&source).map_err(AgentError::from)?;
    let w = decoded.spec.width;
    let h = decoded.spec.height;
    let px = budget.check_dimensions(w, h).map_err(AgentError::from)?;
    let f32_bytes = px
        .checked_mul(16)
        .ok_or_else(|| AgentError::from(ImgError::overflow("target_rgba_f32", None, None)))?;
    let dec_bytes = decoded.spec.buffer_bytes_u64().map_err(AgentError::from)?;
    budget
        .check_alloc_bytes(dec_bytes.saturating_add(f32_bytes))
        .map_err(AgentError::from)?;
    let color = decoded.spec.color.clone();
    let mut rgba = decoded.to_rgba_f32().map_err(AgentError::from)?;
    drop(decoded);
    let rem = remaining_budget(budget, f32_bytes, 0)?;
    convert_rgba_to_linear_srgb_in_place(&mut rgba, &color, &rem)?;
    Ok((rgba, w, h, io_snap))
}

fn convert_rgba_to_linear_srgb_in_place(
    rgba: &mut [[f32; 4]],
    color: &ColorInfo,
    budget: &ResourceBudget,
) -> AgentResult<()> {
    if color.icc_profile.is_none()
        && color.cicp.is_none()
        && matches!(color.primaries, Primaries::Srgb | Primaries::Unspecified)
    {
        match color.transfer {
            TransferFn::Linear => return Ok(()),
            TransferFn::Srgb | TransferFn::Unspecified => {
                srgb_to_linear_span_inplace(rgba);
                return Ok(());
            }
            _ => {}
        }
    }
    let linear_srgb_info = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Linear,
        alpha: color.alpha,
        cicp: None,
        icc_profile: None,
    };
    let src_prof = ColorProfile::from_color_info(color, budget).map_err(AgentError::from)?;
    let dst_prof =
        ColorProfile::from_color_info(&linear_srgb_info, budget).map_err(AgentError::from)?;
    if !src_prof.is_equivalent_to(&dst_prof) {
        let xform = ColorTransform::new(&src_prof, &dst_prof, budget).map_err(AgentError::from)?;
        xform
            .apply_rgba_f32_in_place(rgba, color.alpha)
            .map_err(AgentError::from)?;
    }
    Ok(())
}

fn pack_linear_srgb_for_encode(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    target_fmt: CodecFormat,
    has_alpha: bool,
    prefer_u16: bool,
    budget: &ResourceBudget,
) -> AgentResult<(DecodedImage, &'static str)> {
    let policy = target_fmt.as_descriptor().encode_policy;
    let keep_linear = matches!(target_fmt, CodecFormat::Exr | CodecFormat::Hdr);
    let (pixel_fmt, transfer, transfer_label) = if keep_linear {
        let fmt = if policy.accepts(PixelFormat::RGBA_F32) {
            PixelFormat::RGBA_F32
        } else {
            policy.fallback_format(PixelFormat::RGBA_F32)
        };
        (fmt, TransferFn::Linear, "linear")
    } else {
        linear_to_srgb_span_inplace(rgba);
        let preferred = if prefer_u16 && policy.accepts(PixelFormat::RGBA16) {
            PixelFormat::RGBA16
        } else if !has_alpha && policy.accepts(PixelFormat::RGB8) {
            PixelFormat::RGB8
        } else if policy.accepts(PixelFormat::RGBA8) {
            PixelFormat::RGBA8
        } else {
            policy.fallback_format(PixelFormat::RGBA8)
        };
        (preferred, TransferFn::Srgb, "srgb")
    };

    let mut spec = ImageSpec::new(width, height, pixel_fmt).map_err(AgentError::from)?;
    spec.color = ColorInfo {
        primaries: Primaries::Srgb,
        transfer,
        alpha: if has_alpha && pixel_fmt.layout.has_alpha() {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        cicp: None,
        icc_profile: None,
    };
    spec.frame_count = 1;
    let out_bytes = spec.buffer_bytes_u64().map_err(AgentError::from)?;
    let f32_bytes = (rgba.len() as u64).saturating_mul(16);
    budget
        .check_alloc_bytes(f32_bytes.saturating_add(out_bytes))
        .map_err(AgentError::from)?;
    let img = DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), rgba)
        .map_err(AgentError::from)?;
    Ok((img, transfer_label))
}

fn lookup_dng_camera<'a>(meta: &DngMetadata, ctx: &'a AgentContext) -> Option<&'a CameraProfile> {
    if let Some(unique) = meta.unique_camera_model.as_deref()
        && let Some(cam) = ctx.cameras().lookup_unique_model(unique)
    {
        return Some(cam);
    }
    if let (Some(make), Some(model)) = (meta.make.as_deref(), meta.model.as_deref()) {
        return ctx.cameras().lookup_make_model(make, model);
    }
    None
}

fn resolve_camera_profile<'a>(
    id: Option<&str>,
    ctx: &'a AgentContext,
) -> AgentResult<Option<&'a CameraProfile>> {
    let Some(cam_id) = id else {
        return Ok(None);
    };
    ctx.cameras().get(cam_id).map(Some).ok_or_else(|| {
        AgentError::invalid_input(
            format!("unknown camera profile `{cam_id}`"),
            Some(
                "Run `libimg ops` to list registered camera profiles or load one with `--config`."
                    .to_owned(),
            ),
        )
    })
}

fn load_style_profile_file(
    path: &Path,
    budget: &ResourceBudget,
) -> AgentResult<(StyleProfile, u64)> {
    let bytes = read_file_bytes_capped(path, MAX_STYLE_PROFILE_BYTES, budget, "StyleProfile")?;
    let n_read = bytes.len() as u64;
    let text = String::from_utf8(bytes).map_err(|e| {
        AgentError::invalid_input(
            format!("StyleProfile `{}` is not valid UTF-8: {e}", path.display()),
            None,
        )
    })?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);
    let profile = match ext.as_deref() {
        Some("json") => parse_style_profile_json(&text)?,
        Some("toml") => StyleProfile::from_toml_str(&text).map_err(AgentError::from)?,
        _ => {
            if text.trim_start().starts_with('{') {
                parse_style_profile_json(&text)?
            } else {
                StyleProfile::from_toml_str(&text).map_err(AgentError::from)?
            }
        }
    };
    Ok((profile, n_read))
}

fn parse_style_profile_json(text: &str) -> AgentResult<StyleProfile> {
    let profile: StyleProfile = serde_json::from_str(text).map_err(|e| {
        AgentError::schema_invalid(
            format!("invalid StyleProfile JSON: {e}"),
            None,
            Some("Provide a valid StyleProfile JSON written by `libimg fit-style`.".to_owned()),
        )
    })?;
    profile.validate().map_err(AgentError::from)?;
    Ok(profile)
}

fn serialize_style_profile(
    profile: &StyleProfile,
    format: StyleProfileFormat,
) -> AgentResult<String> {
    match format {
        StyleProfileFormat::Toml => profile.to_toml_string().map_err(AgentError::from),
        StyleProfileFormat::Json => {
            profile.validate().map_err(AgentError::from)?;
            let mut s = serde_json::to_string_pretty(profile).map_err(|e| {
                AgentError::internal(format!("failed to serialize StyleProfile JSON: {e}"))
            })?;
            s.push('\n');
            Ok(s)
        }
    }
}

fn load_dcp_file(path: &Path, budget: &ResourceBudget) -> AgentResult<(DngCameraProfile, u64)> {
    let cap = MAX_DCP_BYTES.min(budget.max_metadata_bytes);
    let bytes = read_file_bytes_capped(path, cap, budget, "DCP profile")?;
    let n_read = bytes.len() as u64;
    let dcp = DngCameraProfile::from_dcp_bytes(&bytes, budget).map_err(AgentError::from)?;
    Ok((dcp, n_read))
}

fn resolve_and_load_cube(
    profile_path: Option<&Path>,
    profile: Option<&StyleProfile>,
    explicit_cube: Option<&Path>,
    budget: &ResourceBudget,
    total_bytes_read: &mut u64,
) -> AgentResult<(Option<CubeLut>, Option<PathBuf>)> {
    let cube_path = if let Some(p) = explicit_cube {
        Some(p.to_path_buf())
    } else if let (Some(pp), Some(prof)) = (profile_path, profile) {
        if prof.color_grade.residual_lut.is_some() {
            if let Some(ref hint) = prof.residual_lut_path {
                Some(resolve_profile_relative_hint(
                    pp,
                    hint,
                    "residual_lut_path",
                )?)
            } else {
                return Err(AgentError::invalid_input(
                    format!(
                        "StyleProfile `{}` references a residual 3D LUT, but no `--cube` path was supplied",
                        pp.display()
                    ),
                    Some(
                        "Pass `--cube <path/to/lut.cube>` matching the profile's residual LUT."
                            .to_owned(),
                    ),
                ));
            }
        } else if prof.residual_lut_path.is_some() {
            return Err(AgentError::invalid_input(
                format!(
                    "StyleProfile `{}` sets `residual_lut_path` without a `color_grade.residual_lut` reference",
                    pp.display()
                ),
                Some(
                    "Pass `--cube <path/to/lut.cube>` explicitly, or remove `residual_lut_path` from the profile."
                        .to_owned(),
                ),
            ));
        } else {
            None
        }
    } else {
        None
    };

    let Some(path) = cube_path else {
        return Ok((None, None));
    };

    let read_budget = remaining_budget(budget, 0, *total_bytes_read)?;
    let bytes = read_file_bytes_capped(&path, MAX_CUBE_LUT_BYTES, &read_budget, ".cube LUT")?;
    *total_bytes_read = add_bytes_read(*total_bytes_read, bytes.len() as u64, budget)?;

    if let Some(lut_ref) = profile.and_then(|p| p.color_grade.residual_lut) {
        let actual = sha256_digest(&bytes);
        if !lut_ref.matches_digest(&actual) {
            return Err(AgentError::invalid_input(
                format!(
                    "residual .cube LUT `{}` SHA-256 digest ({}) does not match StyleProfile",
                    path.display(),
                    hex::encode(actual)
                ),
                Some(
                    "Supply the exact `.cube` file emitted alongside this StyleProfile.".to_owned(),
                ),
            ));
        }
    }

    let parse_budget = remaining_budget(budget, bytes.len() as u64, 0)?;
    let lut = parse_cube_lut(&bytes, &parse_budget).map_err(AgentError::from)?;
    Ok((Some(lut), Some(path)))
}

/// Resolve an untrusted `StyleProfile` relative path hint strictly inside
/// `profile_path`'s parent directory, rejecting absolute paths, `..`, `.`,
/// backslashes, NUL bytes, Windows drive prefixes, and symlinks.
fn resolve_profile_relative_hint(
    profile_path: &Path,
    hint: &str,
    field: &str,
) -> AgentResult<PathBuf> {
    if hint.is_empty()
        || hint.contains('\0')
        || hint.contains('\\')
        || hint
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(AgentError::invalid_input(
            format!("rejected StyleProfile `{field}` `{hint}`"),
            Some("Use a plain relative filename inside the profile directory, or pass `--cube` explicitly.".to_owned()),
        ));
    }
    let hint_path = Path::new(hint);
    let mut seg_count = 0usize;
    for comp in hint_path.components() {
        match comp {
            Component::Normal(seg) => {
                if seg_count == 0 && seg.to_str().is_some_and(|s| s.contains(':')) {
                    return Err(AgentError::invalid_input(
                        format!(
                            "rejected StyleProfile `{field}` `{hint}` (colon/drive prefix rejected)"
                        ),
                        Some("Pass `--cube <path>` explicitly instead.".to_owned()),
                    ));
                }
                seg_count += 1;
            }
            _ => {
                return Err(AgentError::invalid_input(
                    format!(
                        "rejected StyleProfile `{field}` `{hint}` (must be strictly relative without `.` or `..`)"
                    ),
                    Some("Pass `--cube <path>` explicitly instead.".to_owned()),
                ));
            }
        }
    }
    if seg_count == 0 {
        return Err(AgentError::invalid_input(
            format!("empty StyleProfile `{field}`"),
            None,
        ));
    }

    let base_dir = match profile_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let canon_base = std::fs::canonicalize(base_dir).map_err(|e| {
        AgentError::io(
            format!(
                "failed to resolve profile directory `{}`: {e}",
                base_dir.display()
            ),
            false,
        )
    })?;

    let mut cur = canon_base.clone();
    for comp in hint_path.components() {
        cur.push(comp.as_os_str());
        let meta = std::fs::symlink_metadata(&cur).map_err(|e| {
            AgentError::io(
                format!(
                    "failed to inspect referenced `{field}` `{}`: {e}",
                    cur.display()
                ),
                false,
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err(AgentError::invalid_input(
                format!("refusing symlink in StyleProfile `{field}` `{hint}`"),
                Some(
                    "Pass `--cube <path>` explicitly if you intend to follow a symlink.".to_owned(),
                ),
            ));
        }
    }
    let canon_target = std::fs::canonicalize(&cur).map_err(|e| {
        AgentError::io(
            format!(
                "failed to resolve referenced `{field}` `{}`: {e}",
                cur.display()
            ),
            false,
        )
    })?;
    if !canon_target.starts_with(&canon_base) {
        return Err(AgentError::invalid_input(
            format!("StyleProfile `{field}` `{hint}` escapes the profile directory"),
            Some("Pass `--cube <path>` explicitly instead.".to_owned()),
        ));
    }
    ensure_regular_file(&canon_target, field)?;
    Ok(canon_target)
}

/// Record a safe relative `residual_lut_path` hint only when `cube_path` lies
/// strictly beneath `profile_path`'s parent directory using plain UTF-8 segments.
fn compute_safe_relative_hint(profile_path: &Path, cube_path: &Path) -> Option<String> {
    let prof_abs = absolutize_lexical(profile_path)?;
    let cube_abs = absolutize_lexical(cube_path)?;
    let prof_dir = prof_abs.parent()?;
    let rel = cube_abs.strip_prefix(prof_dir).ok()?;
    let mut parts = Vec::new();
    for (idx, comp) in rel.components().enumerate() {
        let Component::Normal(seg) = comp else {
            return None;
        };
        let s = seg.to_str()?;
        if s.is_empty() || s.contains('\0') || s.contains('\\') || (idx == 0 && s.contains(':')) {
            return None;
        }
        parts.push(s);
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn absolutize_lexical(path: &Path) -> Option<PathBuf> {
    if path.is_absolute() {
        Some(lexical_normalize_path(path))
    } else {
        let cwd = std::env::current_dir().ok()?;
        Some(lexical_normalize_path(&cwd.join(path)))
    }
}

fn paths_collide(a: &Path, b: &Path) -> bool {
    if lexical_normalize_path(a) == lexical_normalize_path(b) {
        return true;
    }
    if let (Some(aa), Some(bb)) = (absolutize_lexical(a), absolutize_lexical(b))
        && aa == bb
    {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b))
        && ca == cb
    {
        return true;
    }
    if let (Some(pa), Some(pb)) = (
        canonicalize_parent_plus_name(a),
        canonicalize_parent_plus_name(b),
    ) && pa == pb
    {
        return true;
    }
    false
}

fn canonicalize_parent_plus_name(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    Some(std::fs::canonicalize(parent).ok()?.join(name))
}

fn reject_output_collision(
    out: &Path,
    out_label: &str,
    inp: &Path,
    inp_label: &str,
) -> AgentResult<()> {
    if paths_collide(out, inp) {
        return Err(AgentError::invalid_input(
            format!(
                "`{out_label}` path `{}` must not overwrite `{inp_label}` `{}`",
                out.display(),
                inp.display()
            ),
            Some(
                "Write to a distinct output path so source files are never overwritten in place."
                    .to_owned(),
            ),
        ));
    }
    Ok(())
}

fn validate_path_arg(path: &Path, label: &str) -> AgentResult<()> {
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(AgentError::invalid_input(
            format!("`{label}` path cannot be empty"),
            None,
        ));
    }
    if raw.contains(&0) {
        return Err(AgentError::invalid_input(
            format!("`{label}` path must not contain NUL bytes"),
            None,
        ));
    }
    Ok(())
}

fn validate_output_path(path: &Path, label: &str) -> AgentResult<()> {
    validate_path_arg(path, label)?;
    if path.file_name().is_none() {
        return Err(AgentError::invalid_input(
            format!("`{label}` path `{}` must name a file", path.display()),
            None,
        ));
    }
    if let Ok(meta) = std::fs::metadata(path)
        && !meta.is_file()
    {
        return Err(AgentError::invalid_input(
            format!(
                "`{label}` path `{}` exists and is not a regular file",
                path.display()
            ),
            Some("Pass a regular file path (not a directory or special device).".to_owned()),
        ));
    }
    Ok(())
}

fn ensure_regular_file(path: &Path, label: &str) -> AgentResult<()> {
    let meta = std::fs::metadata(path).map_err(|e| {
        AgentError::io(
            format!("failed to stat {label} `{}`: {e}", path.display()),
            false,
        )
    })?;
    if !meta.is_file() {
        return Err(AgentError::invalid_input(
            format!("{label} `{}` is not a regular file", path.display()),
            Some(
                "Provide a path to a regular file (not a directory or special device).".to_owned(),
            ),
        ));
    }
    Ok(())
}

fn read_file_bytes_capped(
    path: &Path,
    cap: u64,
    budget: &ResourceBudget,
    label: &str,
) -> AgentResult<Vec<u8>> {
    ensure_regular_file(path, label)?;
    let file = std::fs::File::open(path).map_err(|e| {
        AgentError::io(
            format!("failed to open {label} `{}`: {e}", path.display()),
            false,
        )
    })?;
    let meta = file.metadata().map_err(|e| {
        AgentError::io(
            format!("failed to stat {label} `{}`: {e}", path.display()),
            false,
        )
    })?;
    if !meta.is_file() {
        return Err(AgentError::invalid_input(
            format!("{label} `{}` is not a regular file", path.display()),
            Some("Provide a path to a regular file.".to_owned()),
        ));
    }
    let read_cap = cap.min(budget.max_bytes_read);
    if meta.len() > read_cap {
        return Err(AgentError::budget_exceeded(
            BudgetKind::BytesRead,
            read_cap,
            meta.len(),
            None,
            format!(
                "{label} `{}` size {} B exceeds read cap {read_cap} B",
                path.display(),
                meta.len()
            ),
        ));
    }
    budget
        .check_alloc_bytes(meta.len())
        .map_err(AgentError::from)?;
    let effective_cap = read_cap.min(budget.max_live_bytes);
    let reserve = usize::try_from(meta.len().min(effective_cap)).map_err(|_| {
        AgentError::from(ImgError::overflow(
            "read_file_reserve",
            Some(meta.len()),
            None,
        ))
    })?;
    let mut buf = try_alloc_cap::<u8>(reserve)?;
    file.take(effective_cap.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| {
            AgentError::io(
                format!("failed to read {label} `{}`: {e}", path.display()),
                false,
            )
        })?;
    let len = buf.len() as u64;
    if len > effective_cap {
        let kind = if len > read_cap {
            BudgetKind::BytesRead
        } else {
            BudgetKind::LiveBytes
        };
        return Err(AgentError::budget_exceeded(
            kind,
            effective_cap,
            len,
            None,
            format!("{label} `{}` exceeds cap {effective_cap} B", path.display()),
        ));
    }
    Ok(buf)
}

fn write_output_file(path: &Path, bytes: &[u8]) -> AgentResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            AgentError::io(
                format!(
                    "failed to create output directory `{}`: {e}",
                    parent.display()
                ),
                false,
            )
        })?;
    }
    std::fs::write(path, bytes)
        .map_err(|e| AgentError::io(format!("failed to write `{}`: {e}", path.display()), false))
}

fn remaining_budget(
    budget: &ResourceBudget,
    reserved_live: u64,
    used_bytes_read: u64,
) -> AgentResult<ResourceBudget> {
    let rem_live = budget.max_live_bytes.saturating_sub(reserved_live);
    if rem_live == 0 {
        return Err(AgentError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            reserved_live.saturating_add(1),
            None,
            format!(
                "retained live memory ({reserved_live} B) exhausts max_live_bytes ({} B)",
                budget.max_live_bytes
            ),
        ));
    }
    let rem_total = budget.max_total_bytes.saturating_sub(reserved_live);
    if rem_total == 0 {
        return Err(AgentError::budget_exceeded(
            BudgetKind::TotalBytes,
            budget.max_total_bytes,
            reserved_live.saturating_add(1),
            None,
            format!(
                "retained memory ({reserved_live} B) exhausts max_total_bytes ({} B)",
                budget.max_total_bytes
            ),
        ));
    }
    let rem_read = budget.max_bytes_read.saturating_sub(used_bytes_read);
    if used_bytes_read > 0 && rem_read == 0 {
        return Err(AgentError::budget_exceeded(
            BudgetKind::BytesRead,
            budget.max_bytes_read,
            used_bytes_read.saturating_add(1),
            None,
            format!(
                "cumulative bytes read ({used_bytes_read} B) exhausts max_bytes_read ({} B)",
                budget.max_bytes_read
            ),
        ));
    }
    Ok(ResourceBudget {
        max_live_bytes: rem_live,
        max_total_bytes: rem_total.max(rem_live),
        max_bytes_read: rem_read,
        ..*budget
    })
}

fn add_bytes_read(cur: u64, delta: u64, budget: &ResourceBudget) -> AgentResult<u64> {
    let next = cur.saturating_add(delta);
    budget.check_bytes_read(next).map_err(AgentError::from)?;
    Ok(next)
}

fn add_live_bytes(cur: u64, delta: u64, budget: &ResourceBudget) -> AgentResult<u64> {
    let next = cur.saturating_add(delta);
    budget.check_alloc_bytes(next).map_err(AgentError::from)?;
    Ok(next)
}

fn try_alloc_cap<T>(cap: usize) -> AgentResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap).map_err(|_| {
        AgentError::from(ImgError::overflow(
            "try_reserve_exact",
            Some(cap as u64),
            Some(core::mem::size_of::<T>() as u64),
        ))
    })?;
    Ok(v)
}

fn try_alloc_zeroed(len: usize, budget: &ResourceBudget) -> AgentResult<Vec<u8>> {
    budget
        .check_alloc_bytes(len as u64)
        .map_err(AgentError::from)?;
    let mut v = try_alloc_cap::<u8>(len)?;
    v.resize(len, 0);
    Ok(v)
}

fn validate_standalone_mode(mode: Option<ApplyModeArg>) -> AgentResult<()> {
    if let Some(m) = mode
        && m != ApplyModeArg::Static
    {
        return Err(AgentError::invalid_input(
            format!(
                "adaptation mode `{}` requires a StyleProfile",
                enum_label(&m)
            ),
            Some("Pass `--profile <path>` or use `--mode static` for standalone edits.".to_owned()),
        ));
    }
    Ok(())
}

fn check_range_f32(name: &str, v: f32, min: f32, max: f32) -> AgentResult<()> {
    if !v.is_finite() || v < min || v > max {
        return Err(AgentError::invalid_input(
            format!("`{name}` ({v}) must be finite in [{min}, {max}]"),
            Some(format!("Provide `{name}` within [{min}, {max}].")),
        ));
    }
    Ok(())
}

fn check_range_f64(name: &str, v: f64, min: f64, max: f64) -> AgentResult<()> {
    if !v.is_finite() || v < min || v > max {
        return Err(AgentError::invalid_input(
            format!("`{name}` ({v}) must be finite in [{min}, {max}]"),
            Some(format!("Provide `{name}` within [{min}, {max}].")),
        ));
    }
    Ok(())
}

fn parse_finite_f64(raw: &str, label: &str) -> AgentResult<f64> {
    let v = raw.trim().parse::<f64>().map_err(|e| {
        AgentError::invalid_input(format!("invalid {label} number `{raw}`: {e}"), None)
    })?;
    if !v.is_finite() {
        return Err(AgentError::invalid_input(
            format!("{label} value `{raw}` must be finite"),
            None,
        ));
    }
    Ok(v)
}

fn sha256_digest(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

fn enum_label<T: Serialize>(v: &T) -> String {
    match serde_json::to_value(v) {
        Ok(Value::String(s)) => s,
        Ok(other) => other.to_string(),
        Err(_) => String::new(),
    }
}

fn opt_to_value<T: Serialize>(v: Option<&T>) -> AgentResult<Option<Value>> {
    match v {
        Some(inner) => serde_json::to_value(inner)
            .map(Some)
            .map_err(|e| AgentError::internal(format!("failed to serialize stage: {e}"))),
        None => Ok(None),
    }
}
