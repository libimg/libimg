//! Clean-room, pure-safe Stage 1 (`T1`) dual-illuminant DCP fitting, 6-stage
//! sequential-peel [`StyleProfile`] recipe container (TOML + `serde` JSON), and
//! scene-adaptive RAW-domain style fitting/application (non-`wasm32`).
//!
//! Pipeline order (physical ISP order):
//! 1. **Sensor calibration (`T1`):** [`fit_sensor_dcp`] → [`DngCameraProfile`]
//!    (`ColorMatrix1/2` + `ForwardMatrix1/2`, serializable via `to_dcp_bytes`).
//! 2. **Scene-adaptive RAW edit:** [`HighlightRecoveryParams`] (via
//!    [`SmartRawOptions`] with `clamp_output = false`) + [`RawEditStage`]
//!    (exposure, WB/tint, blacks/shadows/highlights/contrast/chroma, and smooth
//!    `C1` adaptive highlight compression).
//! 3. **Optical character:** optional radial [`VignetteStage`] and thresholded
//!    linear-light bloom / [`HalationStage`].
//! 4. **Global color & tone grade (`T2`):** [`ColorGradeStage`] (monotonic
//!    [`ToneCurve1D`] + smoothly identity-regularized residual 3D [`CubeLut`]).
//! 5. **Local contrast & acutance:** optional edge-preserving `OKLab`-`L`
//!    [`ClarityStage`] and thresholded [`SharpenStage`].
//! 6. **Film grain / texture:** optional deterministic luminance-keyed
//!    [`GrainStage`] (seed overridable via [`StyleApplyOptions::grain_seed`]).

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_ops::color::srgb_to_linear_channel;
use libimg_ops::color_match::{
    AdaptiveApplyMode, AlignedImagePair, CIE_D50_XYZ, CIE_D65_XYZ, ColorGradeStage, FittedLook,
    LookApplyReport, LookFitOptions, LookStageApply, MAX_TOTAL_FIT_SAMPLES, RawEditStage,
    SensorFitOptions, SensorMatrixFit, SensorPatchPair, SpatialStages, StyleApplyOptions,
    ToneCurve1D, apply_halation_rgba_f32, apply_style_stages_rgba_f32, apply_vignette_rgba_f32,
    bake_combined_look_lut, fit_detail_stages_from_pair, fit_look_from_pairs,
    fit_look_from_patches, fit_sensor_matrix, fit_spatial_stages_from_pair,
};
pub use libimg_ops::color_match::{
    ClarityStage, GrainStage, HalationStage, MAX_CLARITY_EDGE_EPS, MAX_CLARITY_RADIUS,
    MAX_HALATION_RADIUS, MAX_HALATION_THRESHOLD, MAX_SHARPEN_RADIUS, SharpenStage, VignetteStage,
};
use libimg_ops::lut::{CubeLut, LutColorSpace};
use libimg_ops::point::validate_exposure;
use serde::{Deserialize, Serialize};

use crate::dcp::{DngCameraProfile, ProfileToneCurve, illuminant_cct_kelvin};
use crate::demosaic::{
    DevelopParams, bradford_cat, develop_raw_pixels_with_simd, invert_3x3_f64, mul_mat_mat,
};
use crate::smartraw::{HighlightRecoveryMode, HighlightRecoveryParams, SmartRawOptions};
use crate::unpack::{RawMosaicBuffer, bayer_phase_index, try_alloc_vec_cap};
use crate::xmp::{MAX_CRS_CCT_KELVIN, MIN_CRS_CCT_KELVIN, cct_tint_to_xy};

/// Schema version for [`StyleProfile`].
pub const STYLE_PROFILE_VERSION: u32 = 1;

/// Standard EXIF `LightSource` codes considered when mapping a custom CCT to a
/// DNG `CalibrationIlluminant` tag for mired interpolation.
const STANDARD_ILLUMINANT_CODES: [u16; 13] = [17, 16, 24, 15, 2, 14, 18, 23, 20, 12, 21, 19, 22];

// ============================================================================
// Stage 1 (T1): Single- and Dual-Illuminant DNG Camera Profile Solver
// ============================================================================

/// Calibration illuminant specification for [`fit_sensor_dcp`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CalibrationIlluminant {
    /// CIE Standard Illuminant A (`2856 K`, EXIF code `17`).
    StdA,
    /// CIE D50 (`5003 K`, EXIF code `23`).
    D50,
    /// CIE D55 (`5500 K`, EXIF code `20`).
    D55,
    /// CIE D65 (`6504 K`, EXIF code `21`).
    D65,
    /// CIE D75 (`7500 K`, EXIF code `22`).
    D75,
    /// Explicit EXIF/DNG `LightSource` code supported by [`illuminant_cct_kelvin`].
    Code { code: u16 },
    /// Custom correlated color temperature (`1500..=50000 K`) on the Planckian
    /// locus, with an optional explicit EXIF `LightSource` tag (defaults to the
    /// nearest standard code in mireds).
    CustomCct {
        kelvin: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<u16>,
    },
}

fn xy_to_xyz(x: f64, y: f64) -> ImgResult<[f64; 3]> {
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y <= 1.0e-9 || x + y >= 1.0 {
        return Err(ImgError::malformed(
            "illuminant chromaticity is outside valid CIE 1931 bounds",
            None,
        ));
    }
    Ok([x / y, 1.0, (1.0 - x - y) / y])
}

fn nearest_illuminant_code(kelvin: f64) -> u16 {
    let target_m = 1.0 / kelvin;
    let mut best_code = 21u16;
    let mut best_dist = f64::MAX;
    for code in STANDARD_ILLUMINANT_CODES {
        if let Some(cct) = illuminant_cct_kelvin(code) {
            let d = (1.0 / cct - target_m).abs();
            if d < best_dist {
                best_dist = d;
                best_code = code;
            }
        }
    }
    best_code
}

fn code_white_xyz(code: u16, cct: f64) -> ImgResult<[f64; 3]> {
    match code {
        3 | 17 => xy_to_xyz(0.447_57, 0.407_45), // CIE Standard Illuminant A
        18 => xy_to_xyz(0.348_42, 0.351_61),     // CIE Standard Illuminant B
        19 => xy_to_xyz(0.310_06, 0.316_16),     // CIE Standard Illuminant C
        1 | 4 | 9 | 20 => xy_to_xyz(0.332_42, 0.347_43), // CIE D55
        10 | 21 => Ok(CIE_D65_XYZ),              // CIE D65
        11 | 22 => xy_to_xyz(0.299_02, 0.314_85), // CIE D75
        23 => Ok(CIE_D50_XYZ),                   // ICC/DNG D50
        _ => {
            let xy = cct_tint_to_xy(cct as f32, 0.0)?;
            xy_to_xyz(f64::from(xy[0]), f64::from(xy[1]))
        }
    }
}

impl CalibrationIlluminant {
    /// Resolve to `(exif_code, tag_cct_kelvin, white_xyz)`.
    fn resolve(self) -> ImgResult<(u16, f64, [f64; 3])> {
        match self {
            Self::StdA => Ok((17, 2856.0, code_white_xyz(17, 2856.0)?)),
            Self::D50 => Ok((23, 5003.0, CIE_D50_XYZ)),
            Self::D55 => Ok((20, 5500.0, code_white_xyz(20, 5500.0)?)),
            Self::D65 => Ok((21, 6504.0, CIE_D65_XYZ)),
            Self::D75 => Ok((22, 7500.0, code_white_xyz(22, 7500.0)?)),
            Self::Code { code } => {
                let cct = illuminant_cct_kelvin(code).ok_or_else(|| {
                    ImgError::unsupported(
                        format!("unsupported DNG CalibrationIlluminant code {code}"),
                        None,
                    )
                })?;
                Ok((code, cct, code_white_xyz(code, cct)?))
            }
            Self::CustomCct { kelvin, code } => {
                if !kelvin.is_finite()
                    || !(MIN_CRS_CCT_KELVIN..=MAX_CRS_CCT_KELVIN).contains(&kelvin)
                {
                    return Err(ImgError::malformed(
                        "CalibrationIlluminant::CustomCct kelvin must lie in [1500, 50000]",
                        None,
                    ));
                }
                let exif_code = code.unwrap_or_else(|| nearest_illuminant_code(kelvin));
                let tag_cct = illuminant_cct_kelvin(exif_code).ok_or_else(|| {
                    ImgError::unsupported(
                        format!("unsupported DNG CalibrationIlluminant code {exif_code}"),
                        None,
                    )
                })?;
                let xy = cct_tint_to_xy(kelvin as f32, 0.0)?;
                Ok((
                    exif_code,
                    tag_cct,
                    xy_to_xyz(f64::from(xy[0]), f64::from(xy[1]))?,
                ))
            }
        }
    }
}

/// Paired chart measurements captured under a single calibration illuminant.
#[derive(Debug, Clone, Copy)]
pub struct IlluminantCalibration<'a> {
    pub illuminant: CalibrationIlluminant,
    pub patches: &'a [SensorPatchPair],
    /// Optional known pre-WB camera neutral (`AsShotNeutral`). When `None`,
    /// estimated automatically from `patches`.
    pub camera_neutral: Option<[f32; 3]>,
}

/// Options controlling [`fit_sensor_dcp`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SensorDcpOptions<'a> {
    /// Optional `ProfileName` (tag `50936`).
    pub name: Option<&'a str>,
    /// Optional `UniqueCameraModel` (tag `50708`).
    pub unique_camera_model: Option<&'a str>,
    /// `BaselineExposure` in stops (tag `50730`, default `0.0`).
    pub baseline_exposure: f32,
    /// Underlying `ForwardMatrix` ridge-regression options.
    pub matrix: SensorFitOptions,
}

/// Output of [`fit_sensor_dcp`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedSensorDcp {
    /// Validated single- or dual-illuminant [`DngCameraProfile`] ready for
    /// [`DngCameraProfile::to_dcp_bytes`] and [`SmartRawOptions::dcp_profile`].
    pub profile: DngCameraProfile,
    /// Per-illuminant fit metrics for illuminant 1.
    pub illuminant1: SensorMatrixFit,
    /// Per-illuminant fit metrics for illuminant 2 (when dual-illuminant).
    pub illuminant2: Option<SensorMatrixFit>,
}

fn check_srational_mat3(m: &[[f32; 3]; 3], label: &str) -> ImgResult<()> {
    for row in m {
        for &v in row {
            let scaled = (f64::from(v) * 10_000.0).round();
            if !scaled.is_finite() || scaled < f64::from(i32::MIN) || scaled > f64::from(i32::MAX) {
                return Err(ImgError::malformed(
                    format!("fitted {label} exceeds DCP SRATIONAL encoding range"),
                    None,
                ));
            }
        }
    }
    Ok(())
}

/// Derive a DNG `XYZ -> camera` `ColorMatrix` algebraically consistent with
/// `ForwardMatrix` and `camera_neutral` under `white_xyz`:
/// `CM = diag(neutral) * FM^-1 * Bradford(white_xyz -> D50)`.
///
/// When `FM * [1, 1, 1] = D50`, `CM^-1 * neutral = white_xyz`, so
/// [`DngCameraProfile::resolve_transform`] recovers the exact calibration CCT
/// and the `ColorMatrix`-only fallback matches `ForwardMatrix`.
fn derive_color_matrix(
    fm: &[[f32; 3]; 3],
    neutral: [f32; 3],
    white_xyz: [f64; 3],
) -> ImgResult<[[f32; 3]; 3]> {
    let fm64 = [
        [
            f64::from(fm[0][0]),
            f64::from(fm[0][1]),
            f64::from(fm[0][2]),
        ],
        [
            f64::from(fm[1][0]),
            f64::from(fm[1][1]),
            f64::from(fm[1][2]),
        ],
        [
            f64::from(fm[2][0]),
            f64::from(fm[2][1]),
            f64::from(fm[2][2]),
        ],
    ];
    let fm_inv = invert_3x3_f64(&fm64)?;
    let cat = bradford_cat(white_xyz, CIE_D50_XYZ)?;
    let diag_n = [
        [f64::from(neutral[0]), 0.0, 0.0],
        [0.0, f64::from(neutral[1]), 0.0],
        [0.0, 0.0, f64::from(neutral[2])],
    ];
    let cm64 = mul_mat_mat(&diag_n, &mul_mat_mat(&fm_inv, &cat));
    let cm = [
        [cm64[0][0] as f32, cm64[0][1] as f32, cm64[0][2] as f32],
        [cm64[1][0] as f32, cm64[1][1] as f32, cm64[1][2] as f32],
        [cm64[2][0] as f32, cm64[2][1] as f32, cm64[2][2] as f32],
    ];
    check_srational_mat3(&cm, "ColorMatrix")?;
    Ok(cm)
}

/// Fit a single- or dual-illuminant Stage 1 (`T1`) [`DngCameraProfile`] from
/// paired linear camera RGB and CIE XYZ D50 chart measurements.
pub fn fit_sensor_dcp(
    primary: &IlluminantCalibration<'_>,
    secondary: Option<&IlluminantCalibration<'_>>,
    opts: &SensorDcpOptions<'_>,
) -> ImgResult<FittedSensorDcp> {
    validate_exposure(opts.baseline_exposure)?;
    opts.matrix.validate()?;

    let (code1, cct1, white1) = primary.illuminant.resolve()?;
    let fit1 = fit_sensor_matrix(primary.patches, primary.camera_neutral, &opts.matrix)?;
    check_srational_mat3(&fit1.forward_matrix, "ForwardMatrix1")?;
    let cm1 = derive_color_matrix(&fit1.forward_matrix, fit1.camera_neutral, white1)?;

    let (code2, cm2, fm2, fit2) = if let Some(sec) = secondary {
        let (c2, cct2, white2) = sec.illuminant.resolve()?;
        if (cct1 - cct2).abs() < 1.0 {
            return Err(ImgError::malformed(
                format!(
                    "dual-illuminant DCP requires distinct calibration CCTs (got {cct1} K and {cct2} K)"
                ),
                None,
            ));
        }
        let f2 = fit_sensor_matrix(sec.patches, sec.camera_neutral, &opts.matrix)?;
        check_srational_mat3(&f2.forward_matrix, "ForwardMatrix2")?;
        let m2 = derive_color_matrix(&f2.forward_matrix, f2.camera_neutral, white2)?;
        (Some(c2), Some(m2), Some(f2.forward_matrix), Some(f2))
    } else {
        (None, None, None, None)
    };

    let profile = DngCameraProfile {
        name: opts.name.map(str::to_owned),
        unique_camera_model: opts.unique_camera_model.map(str::to_owned),
        calibration_illuminant1: code1,
        calibration_illuminant2: code2,
        color_matrix_1: cm1,
        color_matrix_2: cm2,
        forward_matrix_1: Some(fit1.forward_matrix),
        forward_matrix_2: fm2,
        baseline_exposure: opts.baseline_exposure,
        ..DngCameraProfile::default()
    };
    profile.validate()?;

    Ok(FittedSensorDcp {
        profile,
        illuminant1: fit1,
        illuminant2: fit2,
    })
}

/// Convert a [`ToneCurve1D`] into a linear-domain DNG [`ProfileToneCurve`]
/// (tag `50940`), matching [`DngCameraProfile`]'s linear evaluation contract.
pub fn tone_curve_to_profile_tone_curve(curve: &ToneCurve1D) -> ImgResult<ProfileToneCurve> {
    curve.validate()?;
    let mut pts: Vec<[f32; 2]> = Vec::with_capacity(curve.points.len());
    for &[x, y] in &curve.points {
        let (lx, ly) = match curve.color_space {
            LutColorSpace::LinearSrgb => (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)),
            LutColorSpace::Srgb => (
                srgb_to_linear_channel(x).clamp(0.0, 1.0),
                srgb_to_linear_channel(y).clamp(0.0, 1.0),
            ),
        };
        if let Some(last) = pts.last_mut()
            && lx <= last[0]
        {
            last[1] = last[1].max(ly);
            continue;
        }
        pts.push([lx, ly]);
    }
    ProfileToneCurve::new(pts)
}

// ============================================================================
// 6-Stage StyleProfile Container & RAW-Domain Fit / Apply
// ============================================================================

/// Inspectable, versioned 6-stage pure-image style recipe (`TOML` via
/// [`Self::to_toml_string`] / [`Self::from_toml_str`], and `JSON` via `serde`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StyleProfile {
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Optional external `.dcp` filename hint for Stage 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensor_dcp_path: Option<String>,
    /// Optional external `.cube` filename hint for the Stage 4 residual LUT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_lut_path: Option<String>,
    /// Default Stage 2 adaptation mode when [`StyleApplyOptions::mode`] is `None`.
    #[serde(default)]
    pub default_apply_mode: AdaptiveApplyMode,
    /// Stage 2 RAW-domain clipped-channel highlight reconstruction settings.
    #[serde(default)]
    pub highlight_recovery: HighlightRecoveryParams,
    /// Stage 1: optional embedded dual-illuminant [`DngCameraProfile`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensor_dcp: Option<DngCameraProfile>,
    /// Stage 2: parametric scene-linear edit, highlight shoulder & envelopes.
    pub raw_edit: RawEditStage,
    /// Stage 3a: optional radial optical vignette.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vignette: Option<VignetteStage>,
    /// Stage 3b: optional linear bloom / halation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halation: Option<HalationStage>,
    /// Stage 4: monotonic 1D tone curve & residual 3D LUT reference.
    pub color_grade: ColorGradeStage,
    /// Stage 5a: optional edge-preserving Clarity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clarity: Option<ClarityStage>,
    /// Stage 5b: optional acutance / sharpening.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sharpen: Option<SharpenStage>,
    /// Stage 6: optional deterministic luminance-keyed film grain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<GrainStage>,
}

impl StyleProfile {
    /// Construct a [`StyleProfile`] from a [`FittedLook`] (Stages 2–6).
    pub fn from_fitted_look(
        fitted: &FittedLook,
        highlight_recovery: HighlightRecoveryParams,
        default_apply_mode: AdaptiveApplyMode,
    ) -> Self {
        Self {
            version: STYLE_PROFILE_VERSION,
            name: None,
            sensor_dcp_path: None,
            residual_lut_path: None,
            default_apply_mode,
            highlight_recovery,
            sensor_dcp: None,
            raw_edit: fitted.raw_edit,
            vignette: fitted.spatial.vignette,
            halation: fitted.spatial.halation,
            color_grade: fitted.color_grade.clone(),
            clarity: fitted.spatial.clarity,
            sharpen: fitted.spatial.sharpen,
            grain: fitted.spatial.grain,
        }
    }

    /// Return this profile's optional Stage 3, 5 & 6 spatial stages.
    #[inline]
    pub const fn spatial_stages(&self) -> SpatialStages {
        SpatialStages {
            vignette: self.vignette,
            halation: self.halation,
            clarity: self.clarity,
            sharpen: self.sharpen,
            grain: self.grain,
        }
    }

    /// Validate schema version and every present stage.
    pub fn validate(&self) -> ImgResult<()> {
        if self.version != STYLE_PROFILE_VERSION {
            return Err(ImgError::unsupported(
                format!("unsupported StyleProfile version {}", self.version),
                None,
            ));
        }
        self.highlight_recovery.validate()?;
        if let Some(ref dcp) = self.sensor_dcp {
            dcp.validate()?;
        }
        self.raw_edit.validate()?;
        self.color_grade.validate()?;
        self.spatial_stages().validate()
    }

    /// Serialize this [`StyleProfile`] to pretty-printed TOML after validation.
    pub fn to_toml_string(&self) -> ImgResult<String> {
        self.validate()?;
        toml::to_string_pretty(self).map_err(|e| {
            ImgError::malformed(format!("failed to serialize StyleProfile TOML: {e}"), None)
        })
    }

    /// Parse and validate a [`StyleProfile`] from TOML text.
    pub fn from_toml_str(src: &str) -> ImgResult<Self> {
        let profile: Self = toml::from_str(src)
            .map_err(|e| ImgError::malformed(format!("invalid StyleProfile TOML: {e}"), None))?;
        profile.validate()?;
        Ok(profile)
    }

    /// Export Stage 4's monotonic 1D tone curve as a linear-domain DNG
    /// [`ProfileToneCurve`] suitable for embedding in [`DngCameraProfile`].
    pub fn to_profile_tone_curve(&self) -> ImgResult<ProfileToneCurve> {
        tone_curve_to_profile_tone_curve(&self.color_grade.tone_curve)
    }

    /// Configure `smart_raw` for Stage 1 + RAW-domain Stage 2 highlight
    /// reconstruction before applying [`Self::apply_rgba_f32`].
    pub fn configure_smart_raw(
        &self,
        smart_raw: &mut SmartRawOptions,
        dcp_override: Option<&DngCameraProfile>,
    ) {
        if let Some(dcp) = dcp_override.or(self.sensor_dcp.as_ref()) {
            smart_raw.dcp_profile = Some(Box::new(dcp.clone()));
        }
        smart_raw.apply_profile_tone_curve = false;
        smart_raw.tone_map = None;
        if smart_raw.highlight_recovery.is_off() && !self.highlight_recovery.is_off() {
            smart_raw.highlight_recovery = self.highlight_recovery;
        }
    }

    /// Apply this profile (Stages 2–6) in place to a linear sRGB `RGBA_F32`
    /// image under `budget`, preserving alpha.
    ///
    /// Validates all stages, LUT presence, and peak spatial scratch budget
    /// before mutating `rgba`.
    pub fn apply_rgba_f32(
        &self,
        width: u32,
        height: u32,
        rgba: &mut [[f32; 4]],
        residual_lut: Option<&CubeLut>,
        opts: &StyleApplyOptions,
        budget: &ResourceBudget,
    ) -> ImgResult<StyleApplyReport> {
        self.validate()?;
        let look = apply_style_stages_rgba_f32(
            width,
            height,
            rgba,
            &LookStageApply {
                raw_edit: &self.raw_edit,
                color_grade: &self.color_grade,
                residual_lut,
                default_mode: self.default_apply_mode,
                options: *opts,
            },
            &self.spatial_stages(),
            budget,
        )?;
        Ok(StyleApplyReport {
            raw_clipped_fraction: 0.0,
            highlight_recovery_used: HighlightRecoveryMode::None,
            look,
        })
    }
}

/// Diagnostics returned by [`StyleProfile::apply_rgba_f32`] and
/// [`develop_raw_with_style`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StyleApplyReport {
    /// Fraction of pre-WB CFA sensor samples at or above the highlight-recovery
    /// saturation threshold (`0.0` when applied directly to `RGBA_F32`).
    pub raw_clipped_fraction: f32,
    /// RAW-domain [`HighlightRecoveryMode`] executed during demosaicing.
    pub highlight_recovery_used: HighlightRecoveryMode,
    /// Stage 2–6 headroom and adaptation diagnostics.
    pub look: LookApplyReport,
}

/// One aligned `(RAW mosaic, target image)` pair for [`fit_style_from_raw_pairs`].
#[derive(Debug, Clone, Copy)]
pub struct RawStylePair<'a> {
    pub mosaic: &'a RawMosaicBuffer,
    pub develop: &'a DevelopParams,
    pub target_rgba: &'a [[f32; 4]],
    pub target_color_space: LutColorSpace,
}

/// Output of [`fit_style_from_raw_pairs`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedStyleProfile {
    pub profile: StyleProfile,
    pub residual_lut: CubeLut,
}

impl FittedStyleProfile {
    /// Bake static Stage 2 + Stage 4 into a standalone 3D [`CubeLut`].
    pub fn bake_combined_lut(&self, size: usize, budget: &ResourceBudget) -> ImgResult<CubeLut> {
        bake_combined_look_lut(
            &self.profile.raw_edit,
            &self.profile.color_grade,
            &self.residual_lut,
            size,
            budget,
        )
    }
}

/// Bundled inputs for [`develop_raw_with_style`].
#[derive(Debug, Clone, Copy)]
pub struct RawStyleApply<'a> {
    pub profile: &'a StyleProfile,
    pub residual_lut: Option<&'a CubeLut>,
    /// Optional Stage 1 `T1` `.dcp` override (e.g. Camera A's sensor profile
    /// when applying a look fitted from Camera B).
    pub dcp_override: Option<&'a DngCameraProfile>,
    pub options: StyleApplyOptions,
}

fn remaining_budget(budget: &ResourceBudget, reserved: u64) -> ImgResult<ResourceBudget> {
    let rem_live = budget.max_live_bytes.saturating_sub(reserved);
    if rem_live == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            reserved.saturating_add(1),
        ));
    }
    let rem_total = budget.max_total_bytes.saturating_sub(reserved);
    if rem_total == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TotalBytes,
            budget.max_total_bytes,
            reserved.saturating_add(1),
        ));
    }
    Ok(ResourceBudget {
        max_live_bytes: rem_live,
        max_total_bytes: rem_total,
        ..*budget
    })
}

fn default_style_highlight_recovery() -> HighlightRecoveryParams {
    HighlightRecoveryParams {
        mode: HighlightRecoveryMode::Lch,
        threshold: 0.98,
        strength: 1.0,
    }
}

fn measure_raw_clipped_fraction(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    threshold: f32,
) -> f32 {
    let w = mosaic.width();
    let h = mosaic.height();
    let w_usize = w as usize;
    let total = mosaic.samples.len();
    if total == 0 || total != w_usize.saturating_mul(h as usize) {
        return 0.0;
    }
    let mut cut = [f32::MAX; 4];
    for (i, slot) in cut.iter_mut().enumerate() {
        let span = params.white_level[i] - params.black_level[i];
        if span.is_finite() && span > 0.0 {
            *slot = params.black_level[i] + span * threshold;
        }
    }
    let xtrans = mosaic.xtrans_pattern();
    let mut clipped = 0u64;
    for y in 0..h {
        let row = &mosaic.samples[(y as usize) * w_usize..(y as usize + 1) * w_usize];
        for (x, &sample) in row.iter().enumerate() {
            let phase = if let Some(xp) = xtrans {
                match xp.channel_at(x as u32, y).rgb_index() {
                    0 => 0,
                    1 => 1 + (y & 1) as usize,
                    _ => 3,
                }
            } else {
                bayer_phase_index(x as u32, y)
            };
            if f32::from(sample) >= cut[phase] {
                clipped += 1;
            }
        }
    }
    ((clipped as f64) / (total as f64)) as f32
}

fn prepare_raw_develop_params(
    base: &DevelopParams,
    dcp: Option<&DngCameraProfile>,
    fallback_hr: HighlightRecoveryParams,
) -> DevelopParams {
    let mut p = base.clone();
    p.clamp_output = false;
    if let Some(d) = dcp {
        p.smart_raw.dcp_profile = Some(Box::new(d.clone()));
    }
    p.smart_raw.apply_profile_tone_curve = false;
    p.smart_raw.tone_map = None;
    if p.smart_raw.highlight_recovery.is_off() && !fallback_hr.is_off() {
        p.smart_raw.highlight_recovery = fallback_hr;
    }
    p
}

fn append_strided_samples(
    src_lin: &[[f32; 4]],
    pair: &RawStylePair<'_>,
    per_pair_cap: usize,
    total_cap: usize,
    src_samples: &mut Vec<[f32; 3]>,
    tgt_samples: &mut Vec<[f32; 3]>,
) {
    let stride = src_lin.len().div_ceil(per_pair_cap).max(1);
    for (s, t) in src_lin.iter().zip(pair.target_rgba.iter()).step_by(stride) {
        if src_samples.len() >= total_cap {
            break;
        }
        if !s[0].is_finite()
            || !s[1].is_finite()
            || !s[2].is_finite()
            || !t[0].is_finite()
            || !t[1].is_finite()
            || !t[2].is_finite()
        {
            continue;
        }
        let tl = match pair.target_color_space {
            LutColorSpace::LinearSrgb => [t[0], t[1], t[2]],
            LutColorSpace::Srgb => [
                srgb_to_linear_channel(t[0].clamp(0.0, 1.0)),
                srgb_to_linear_channel(t[1].clamp(0.0, 1.0)),
                srgb_to_linear_channel(t[2].clamp(0.0, 1.0)),
            ],
        };
        src_samples.push([s[0], s[1], s[2]]);
        tgt_samples.push(tl);
    }
}

struct MultiPairStreamCtx<'a> {
    pairs: &'a [RawStylePair<'a>],
    dcp: Option<&'a DngCameraProfile>,
    hr: HighlightRecoveryParams,
    opts: &'a LookFitOptions,
    per_pair_cap: usize,
    total_cap: usize,
    max_frame_bytes: u64,
    simd_enabled: bool,
}

fn fit_multi_pair_streaming(
    ctx: &MultiPairStreamCtx<'_>,
    budget: &ResourceBudget,
) -> ImgResult<FittedLook> {
    // Stream one RAW frame at a time so multi-EV sweeps stay O(1 frame) in RAM.
    let sample_bytes = (ctx.total_cap as u64)
        .checked_mul(24)
        .ok_or_else(|| ImgError::overflow("fit_style_sample_bytes", None, None))?;
    budget.check_alloc_bytes(sample_bytes.saturating_add(ctx.max_frame_bytes))?;
    let mut fitted = {
        let mut src_samples = try_alloc_vec_cap::<[f32; 3]>(ctx.total_cap, budget)?;
        let mut tgt_samples = try_alloc_vec_cap::<[f32; 3]>(ctx.total_cap, budget)?;
        let rem_budget = remaining_budget(budget, sample_bytes)?;
        for pair in ctx.pairs {
            if src_samples.len() >= ctx.total_cap {
                break;
            }
            let dev = prepare_raw_develop_params(pair.develop, ctx.dcp, ctx.hr);
            let src_lin =
                develop_raw_pixels_with_simd(pair.mosaic, &dev, &rem_budget, ctx.simd_enabled)?;
            append_strided_samples(
                &src_lin,
                pair,
                ctx.per_pair_cap,
                ctx.total_cap,
                &mut src_samples,
                &mut tgt_samples,
            );
        }
        fit_look_from_patches(
            &src_samples,
            &tgt_samples,
            LutColorSpace::LinearSrgb,
            ctx.opts,
            &rem_budget,
        )?
    };
    if !ctx.opts.fit_spatial {
        return Ok(fitted);
    }

    let lut_bytes = (fitted.residual_lut.entries().len() as u64) * 12;
    let est_bytes = (ctx.pairs.len() as u64)
        .checked_mul(core::mem::size_of::<SpatialStages>() as u64)
        .ok_or_else(|| ImgError::overflow("fit_style_est_bytes", None, None))?;
    let after_lut = remaining_budget(budget, lut_bytes)?;
    let mut ests = try_alloc_vec_cap::<SpatialStages>(ctx.pairs.len(), &after_lut)?;
    let work_budget = remaining_budget(&after_lut, est_bytes)?;

    for pair in ctx.pairs {
        let dev = prepare_raw_develop_params(pair.develop, ctx.dcp, ctx.hr);
        let src_lin =
            develop_raw_pixels_with_simd(pair.mosaic, &dev, &work_budget, ctx.simd_enabled)?;
        let fb = (src_lin.len() as u64) * 16;
        let frame_rem = remaining_budget(&work_budget, fb)?;
        let aligned = AlignedImagePair {
            width: pair.mosaic.width(),
            height: pair.mosaic.height(),
            source_linear: &src_lin,
            target: pair.target_rgba,
            target_color_space: pair.target_color_space,
        };
        ests.push(fit_spatial_stages_from_pair(
            &aligned,
            &fitted,
            ctx.opts.grain_seed,
            &frame_rem,
        )?);
    }
    let merged = SpatialStages::merge_estimates(&ests, ctx.opts.grain_seed);
    if merged.vignette.is_none() && merged.halation.is_none() {
        fitted.spatial = merged;
        return Ok(fitted);
    }

    // Re-fit Stage 2 (if vignetted & parametric) and Stage 4 on Stage-3-peeled
    // samples while keeping O(1 frame) RAM.
    fitted.spatial.vignette = merged.vignette;
    fitted.spatial.halation = merged.halation;
    work_budget.check_alloc_bytes(sample_bytes.saturating_add(ctx.max_frame_bytes))?;
    if let Some(ref vig) = fitted.spatial.vignette
        && ctx.opts.fit_parametric
    {
        let mut src_samples = try_alloc_vec_cap::<[f32; 3]>(ctx.total_cap, &work_budget)?;
        let mut tgt_samples = try_alloc_vec_cap::<[f32; 3]>(ctx.total_cap, &work_budget)?;
        let rem_budget = remaining_budget(&work_budget, sample_bytes)?;
        for pair in ctx.pairs {
            if src_samples.len() >= ctx.total_cap {
                break;
            }
            let dev = prepare_raw_develop_params(pair.develop, ctx.dcp, ctx.hr);
            let mut src_lin =
                develop_raw_pixels_with_simd(pair.mosaic, &dev, &rem_budget, ctx.simd_enabled)?;
            let fb = (src_lin.len() as u64) * 16;
            let frame_rem = remaining_budget(&rem_budget, fb)?;
            apply_vignette_rgba_f32(
                pair.mosaic.width(),
                pair.mosaic.height(),
                &mut src_lin,
                vig,
                &frame_rem,
            )?;
            append_strided_samples(
                &src_lin,
                pair,
                ctx.per_pair_cap,
                ctx.total_cap,
                &mut src_samples,
                &mut tgt_samples,
            );
        }
        let refit_p = fit_look_from_patches(
            &src_samples,
            &tgt_samples,
            LutColorSpace::LinearSrgb,
            &LookFitOptions {
                lut_size: ctx.opts.lut_size.min(17),
                fit_spatial: false,
                ..*ctx.opts
            },
            &rem_budget,
        )?;
        fitted.raw_edit.edit_delta = refit_p.raw_edit.edit_delta;
        fitted.raw_edit.highlight_compression = refit_p.raw_edit.highlight_compression;
    }

    {
        let mut src_samples = try_alloc_vec_cap::<[f32; 3]>(ctx.total_cap, &work_budget)?;
        let mut tgt_samples = try_alloc_vec_cap::<[f32; 3]>(ctx.total_cap, &work_budget)?;
        let rem_budget = remaining_budget(&work_budget, sample_bytes)?;
        for pair in ctx.pairs {
            if src_samples.len() >= ctx.total_cap {
                break;
            }
            let dev = prepare_raw_develop_params(pair.develop, ctx.dcp, ctx.hr);
            let mut s3 =
                develop_raw_pixels_with_simd(pair.mosaic, &dev, &rem_budget, ctx.simd_enabled)?;
            let fb = (s3.len() as u64) * 16;
            let frame_rem = remaining_budget(&rem_budget, fb)?;
            fitted.raw_edit.apply_static_rgba_f32(&mut s3)?;
            let (w, h) = (pair.mosaic.width(), pair.mosaic.height());
            if let Some(ref vig) = fitted.spatial.vignette {
                apply_vignette_rgba_f32(w, h, &mut s3, vig, &frame_rem)?;
            }
            if let Some(ref hal) = fitted.spatial.halation {
                apply_halation_rgba_f32(w, h, &mut s3, hal, &frame_rem)?;
            }
            append_strided_samples(
                &s3,
                pair,
                ctx.per_pair_cap,
                ctx.total_cap,
                &mut src_samples,
                &mut tgt_samples,
            );
        }
        let s4_fit = fit_look_from_patches(
            &src_samples,
            &tgt_samples,
            LutColorSpace::LinearSrgb,
            &LookFitOptions {
                fit_parametric: false,
                fit_spatial: false,
                ..*ctx.opts
            },
            &rem_budget,
        )?;
        fitted.color_grade = s4_fit.color_grade;
        fitted.residual_lut = s4_fit.residual_lut;
    }

    ests.clear();
    for pair in ctx.pairs {
        let dev = prepare_raw_develop_params(pair.develop, ctx.dcp, ctx.hr);
        let src_lin =
            develop_raw_pixels_with_simd(pair.mosaic, &dev, &work_budget, ctx.simd_enabled)?;
        let fb = (src_lin.len() as u64) * 16;
        let frame_rem = remaining_budget(&work_budget, fb)?;
        let aligned = AlignedImagePair {
            width: pair.mosaic.width(),
            height: pair.mosaic.height(),
            source_linear: &src_lin,
            target: pair.target_rgba,
            target_color_space: pair.target_color_space,
        };
        ests.push(fit_detail_stages_from_pair(
            &aligned,
            &fitted,
            ctx.opts.grain_seed,
            &frame_rem,
        )?);
    }
    let detail = SpatialStages::merge_estimates(&ests, ctx.opts.grain_seed);
    fitted.spatial.clarity = detail.clarity;
    fitted.spatial.sharpen = detail.sharpen;
    fitted.spatial.grain = detail.grain;
    Ok(fitted)
}

/// Fit a 6-stage [`StyleProfile`] (Stages 2–6 when
/// [`LookFitOptions::fit_spatial`] is enabled, or Stages 2 & 4 when disabled,
/// plus optional embedded Stage 1 `.dcp`) from `1` or more aligned
/// `(RAW mosaic, target image)` pairs.
///
/// Defaults `default_apply_mode` to [`AdaptiveApplyMode::SceneAdaptive`] for a
/// single reference pair and [`AdaptiveApplyMode::Static`] for multi-pair
/// sweeps.
pub fn fit_style_from_raw_pairs(
    pairs: &[RawStylePair<'_>],
    dcp: Option<&DngCameraProfile>,
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<FittedStyleProfile> {
    fit_style_from_raw_pairs_with_simd(pairs, dcp, opts, budget, false)
}

/// Same as [`fit_style_from_raw_pairs`], optionally dispatching RAW development
/// to SIMD kernels when `simd_enabled` is `true`.
pub fn fit_style_from_raw_pairs_with_simd(
    pairs: &[RawStylePair<'_>],
    dcp: Option<&DngCameraProfile>,
    opts: &LookFitOptions,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<FittedStyleProfile> {
    budget.validate()?;
    opts.validate()?;
    if let Some(d) = dcp {
        d.validate()?;
    }
    if pairs.is_empty() {
        return Err(ImgError::malformed(
            "fit_style_from_raw_pairs requires at least one RAW/target pair",
            None,
        ));
    }

    let per_pair_cap = opts
        .max_samples_per_pair
        .min((MAX_TOTAL_FIT_SAMPLES / pairs.len()).max(1));
    let mut total_cap = 0usize;
    let mut max_frame_bytes = 0u64;
    for pair in pairs {
        let w = pair.mosaic.width();
        let h = pair.mosaic.height();
        let px_u64 = budget.check_dimensions(w, h)?;
        if pair.target_rgba.len() as u64 != px_u64 {
            return Err(ImgError::malformed_bounds(
                "RawStylePair target_rgba length does not match RAW mosaic dimensions",
                None,
                px_u64,
                pair.target_rgba.len() as u64,
            ));
        }
        let fb = px_u64
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("fit_style_frame_bytes", Some(px_u64), Some(16)))?;
        max_frame_bytes = max_frame_bytes.max(fb);
        let n = pair.target_rgba.len();
        let stride = n.div_ceil(per_pair_cap).max(1);
        total_cap = total_cap.saturating_add(n.div_ceil(stride));
    }
    total_cap = total_cap.min(MAX_TOTAL_FIT_SAMPLES);

    let hr = default_style_highlight_recovery();
    let fitted = if pairs.len() == 1 {
        let pair = pairs[0];
        let dev = prepare_raw_develop_params(pair.develop, dcp, hr);
        let src_lin = develop_raw_pixels_with_simd(pair.mosaic, &dev, budget, simd_enabled)?;
        let aligned = AlignedImagePair {
            width: pair.mosaic.width(),
            height: pair.mosaic.height(),
            source_linear: &src_lin,
            target: pair.target_rgba,
            target_color_space: pair.target_color_space,
        };
        let rem_budget = remaining_budget(budget, max_frame_bytes)?;
        fit_look_from_pairs(&[aligned], opts, &rem_budget)?
    } else {
        fit_multi_pair_streaming(
            &MultiPairStreamCtx {
                pairs,
                dcp,
                hr,
                opts,
                per_pair_cap,
                total_cap,
                max_frame_bytes,
                simd_enabled,
            },
            budget,
        )?
    };

    let default_mode = if pairs.len() == 1 {
        AdaptiveApplyMode::SceneAdaptive
    } else {
        AdaptiveApplyMode::Static
    };
    let mut profile = StyleProfile::from_fitted_look(&fitted, hr, default_mode);
    profile.sensor_dcp = dcp.cloned();
    profile.validate()?;

    Ok(FittedStyleProfile {
        profile,
        residual_lut: fitted.residual_lut,
    })
}

/// Develop a CFA [`RawMosaicBuffer`] through Stage 1 (`T1` `.dcp` + WB +
/// RAW-domain highlight reconstruction with `clamp_output = false`), Stage 2
/// (scene-adaptive parametric edit + active highlight compression), Stage 3
/// (optional vignette + linear bloom/halation), Stage 4 (monotonic 1D tone
/// curve + residual 3D [`CubeLut`]), Stage 5 (optional clarity + sharpen), and
/// Stage 6 (optional deterministic luminance-keyed film grain) into linear sRGB
/// `RGBA_F32` pixels.
pub fn develop_raw_with_style(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    apply: &RawStyleApply<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(Vec<[f32; 4]>, StyleApplyReport)> {
    develop_raw_with_style_with_simd(mosaic, params, apply, budget, false)
}

/// Same as [`develop_raw_with_style`], optionally dispatching RAW development
/// to SIMD kernels when `simd_enabled` is `true`.
pub fn develop_raw_with_style_with_simd(
    mosaic: &RawMosaicBuffer,
    params: &DevelopParams,
    apply: &RawStyleApply<'_>,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<(Vec<[f32; 4]>, StyleApplyReport)> {
    budget.validate()?;
    apply.profile.validate()?;
    apply.options.validate()?;
    if apply.profile.color_grade.residual_lut.is_some() && apply.residual_lut.is_none() {
        return Err(ImgError::malformed(
            "StyleProfile references a residual LUT, but no CubeLut was supplied",
            None,
        ));
    }
    if let Some(dcp) = apply.dcp_override {
        dcp.validate()?;
    }

    let w = mosaic.width();
    let h = mosaic.height();
    let px_u64 = budget.check_dimensions(w, h)?;
    let frame_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("develop_raw_style_bytes", Some(px_u64), Some(16)))?;

    let mut dev_params = params.clone();
    dev_params.clamp_output = false;
    apply
        .profile
        .configure_smart_raw(&mut dev_params.smart_raw, apply.dcp_override);
    let hr = dev_params.smart_raw.highlight_recovery;
    let hr_used = if hr.is_off() {
        HighlightRecoveryMode::None
    } else {
        hr.mode
    };
    let raw_clipped_fraction = measure_raw_clipped_fraction(mosaic, &dev_params, hr.threshold);

    let mut pixels = develop_raw_pixels_with_simd(mosaic, &dev_params, budget, simd_enabled)?;
    let rem_budget = remaining_budget(budget, frame_bytes)?;
    let mut report = apply.profile.apply_rgba_f32(
        w,
        h,
        &mut pixels,
        apply.residual_lut,
        &apply.options,
        &rem_budget,
    )?;
    report.raw_clipped_fraction = raw_clipped_fraction;
    report.highlight_recovery_used = hr_used;
    Ok((pixels, report))
}
