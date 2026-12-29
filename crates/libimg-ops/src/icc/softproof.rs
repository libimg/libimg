//! Clean-room ICC v2/v4 print soft-proofing (ISO 18619 black-point compensation,
//! paper-white simulation, out-of-gamut mask & `ΔE*ab` telemetry) and
//! output-PPI / viewing-distance / media-tuned sharpening (`Matte` / `Glossy`).

use std::sync::Arc;

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::spatial::gaussian_kernel_1d;

use super::math::{D50_XYZ, sanitize_unit, xyz_to_lab_v4_norm};
use super::transform::{PcsForward, PcsInverse, compute_abs_xyz_scale};
use super::{
    ClutInterpolation, ColorProfile, LiveBudget, ProfileColorSpace, ProfileOrigin, RenderingIntent,
    repremul_rgb, unpremul_rgb,
};

/// Minimum accepted output resolution in pixels per inch.
pub const MIN_OUTPUT_PPI: f32 = 36.0;
/// Maximum accepted output resolution in pixels per inch.
pub const MAX_OUTPUT_PPI: f32 = 2_400.0;
/// Minimum accepted viewing distance in inches.
pub const MIN_VIEWING_DISTANCE_IN: f32 = 4.0;
/// Maximum accepted viewing distance in inches.
pub const MAX_VIEWING_DISTANCE_IN: f32 = 240.0;
/// Default CIE76 `ΔE*ab` threshold for out-of-gamut classification.
pub const DEFAULT_GAMUT_DELTA_E_THRESHOLD: f32 = 2.0;

const MAX_BPC_BLACK_Y: f64 = 0.9;
const MATRIX_GAMUT_EPS: f32 = 1e-4;

/// Options controlling [`SoftProofTransform`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftProofOptions {
    /// Rendering intent for the `source -> proof` conversion
    /// (`Perceptual`, `RelativeColorimetric`, `Saturation`, or `AbsoluteColorimetric`).
    pub intent: RenderingIntent,
    /// Enable ISO 18619 linear-XYZ black-point compensation on `source -> proof`
    /// (automatically inactive when `intent == AbsoluteColorimetric`).
    pub black_point_compensation: bool,
    /// Simulate the proofing profile's paper white (and ink black) on the
    /// `proof -> display` leg via ICC-absolute colorimetric `wtpt_proof / wtpt_display`
    /// scaling. When `false`, `proof -> display` uses media-relative colorimetric.
    pub simulate_paper_white: bool,
    /// CIE76 `ΔE*ab` (D50 Lab) round-trip threshold above which a pixel is
    /// marked out of gamut (default [`DEFAULT_GAMUT_DELTA_E_THRESHOLD`] = `2.0`).
    /// For RGB matrix-shaper proofing profiles, `0.0` flags any linear channel
    /// outside `[-1e-4, 1 + 1e-4]`.
    pub gamut_delta_e_threshold: f32,
    /// CLUT interpolation method for LUT-based ICC profiles.
    pub interpolation: ClutInterpolation,
    /// When `true` (default), allocate and populate [`SoftProofReport::out_of_gamut_mask`].
    pub emit_mask: bool,
}

impl Default for SoftProofOptions {
    fn default() -> Self {
        Self {
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: true,
            simulate_paper_white: false,
            gamut_delta_e_threshold: DEFAULT_GAMUT_DELTA_E_THRESHOLD,
            interpolation: ClutInterpolation::Tetrahedral,
            emit_mask: true,
        }
    }
}

impl SoftProofOptions {
    /// Validate that `gamut_delta_e_threshold` is finite and non-negative.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.gamut_delta_e_threshold.is_finite() || self.gamut_delta_e_threshold < 0.0 {
            return Err(ImgError::malformed(
                format!(
                    "SoftProofOptions.gamut_delta_e_threshold must be finite and >= 0, got {}",
                    self.gamut_delta_e_threshold
                ),
                None,
            ));
        }
        Ok(())
    }
}

/// Out-of-gamut mask and telemetry returned by [`SoftProofTransform::apply_rgba_f32`]
/// and [`SoftProofTransform::apply_rgba_f32_in_place`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoftProofReport {
    /// Per-pixel mask (`0` = in gamut, `255` = out of gamut), or empty when
    /// `SoftProofOptions::emit_mask == false`.
    pub out_of_gamut_mask: Vec<u8>,
    /// Total number of pixels evaluated.
    pub total_pixels: u64,
    /// Number of pixels flagged out of gamut.
    pub out_of_gamut_pixels: u64,
    /// Percentage (`0..=100`) of pixels flagged out of gamut.
    pub out_of_gamut_pct: f32,
    /// Maximum CIE76 `ΔE*ab` gamut round-trip error across all pixels.
    pub max_gamut_delta_e: f32,
    /// Mean CIE76 `ΔE*ab` gamut round-trip error across all pixels.
    pub mean_gamut_delta_e: f32,
    /// Detected source profile media-relative black-point luminance `Y` (D50).
    pub src_black_point_y: f32,
    /// Detected proofing profile media-relative black-point luminance `Y` (D50).
    pub proof_black_point_y: f32,
}

#[derive(Debug, Clone, Copy)]
struct BpcMap {
    scale: f32,
    offset: [f32; 3],
}

#[inline]
fn sanitize_black_y(y: f64) -> f64 {
    if y.is_finite() {
        y.clamp(0.0, MAX_BPC_BLACK_Y)
    } else {
        0.0
    }
}

impl BpcMap {
    fn from_black_y(src_y: f64, dst_y: f64) -> Option<Self> {
        if !src_y.is_finite() || !dst_y.is_finite() {
            return None;
        }
        let s = src_y.clamp(0.0, MAX_BPC_BLACK_Y);
        let d = dst_y.clamp(0.0, MAX_BPC_BLACK_Y);
        if (s - d).abs() <= 1e-7 {
            return None;
        }
        // ISO 18619 §5: maps (s * D50) -> (d * D50) and D50 -> D50 monotonically.
        let scale = (1.0 - d) / (1.0 - s);
        let om = 1.0 - scale;
        Some(Self {
            scale: scale as f32,
            offset: [
                (om * D50_XYZ[0]) as f32,
                (om * D50_XYZ[1]) as f32,
                (om * D50_XYZ[2]) as f32,
            ],
        })
    }

    #[inline]
    fn apply(self, xyz: [f32; 3]) -> [f32; 3] {
        [
            (xyz[0] * self.scale + self.offset[0]).max(0.0),
            (xyz[1] * self.scale + self.offset[1]).max(0.0),
            (xyz[2] * self.scale + self.offset[2]).max(0.0),
        ]
    }
}

#[inline]
fn delta_e_76_xyz_d50(a: [f32; 3], b: [f32; 3]) -> f32 {
    let la = xyz_to_lab_v4_norm(a);
    let lb = xyz_to_lab_v4_norm(b);
    let dl = (la[0] - lb[0]) * 100.0;
    let da = (la[1] - lb[1]) * 255.0;
    let db = (la[2] - lb[2]) * 255.0;
    let de = (dl * dl + da * da + db * db).sqrt();
    if de.is_finite() { de } else { 0.0 }
}

/// Compiled `source -> proof -> display` ICC v2/v4 soft-proofing transform.
///
/// Supports `Rgb` and `Gray` source/display profiles and `Rgb`, `Gray`, or
/// `Cmyk` (with both `B2A*` and `A2B*` LUT tags) proofing profiles.
#[derive(Debug, Clone)]
pub struct SoftProofTransform {
    src_fwd: PcsForward,
    src_to_proof_abs: Option<[f32; 3]>,
    bpc: Option<BpcMap>,
    proof_inv: PcsInverse,
    proof_fwd_rel: PcsForward,
    proof_inv_rel: Option<PcsInverse>,
    proof_to_disp_scale: Option<[f32; 3]>,
    disp_inv: PcsInverse,
    disp_is_gray: bool,
    proof_space: ProfileColorSpace,
    proof_icc: Option<Arc<[u8]>>,
    src_black_y: f32,
    proof_black_y: f32,
    options: SoftProofOptions,
}

impl SoftProofTransform {
    /// Compile a soft-proofing transform from `src` through `proof` onto
    /// `display` under `budget`.
    pub fn new(
        src: &ColorProfile,
        proof: &ColorProfile,
        display: &ColorProfile,
        options: SoftProofOptions,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        options.validate()?;
        if src.space == ProfileColorSpace::Cmyk {
            return Err(ImgError::unsupported(
                "SoftProofTransform RGBA source profile must be RGB or Gray",
                None,
            ));
        }
        if display.space == ProfileColorSpace::Cmyk {
            return Err(ImgError::unsupported(
                "SoftProofTransform display profile must be RGB or Gray",
                None,
            ));
        }

        let mut live = LiveBudget::new(budget);
        let interp = options.interpolation;
        let src_fwd = PcsForward::compile(&src.inner, options.intent, interp, &mut live)?;
        let proof_inv = PcsInverse::compile(&proof.inner, options.intent, interp, &mut live)?;
        let proof_fwd_rel = PcsForward::compile(
            &proof.inner,
            RenderingIntent::RelativeColorimetric,
            interp,
            &mut live,
        )?;
        let proof_inv_rel = if matches!(
            options.intent,
            RenderingIntent::RelativeColorimetric | RenderingIntent::AbsoluteColorimetric
        ) {
            None
        } else {
            Some(PcsInverse::compile(
                &proof.inner,
                RenderingIntent::RelativeColorimetric,
                interp,
                &mut live,
            )?)
        };
        let disp_inv = PcsInverse::compile(
            &display.inner,
            RenderingIntent::RelativeColorimetric,
            interp,
            &mut live,
        )?;

        // ISO 18619 black-point detection via device black / PCS-zero round-trip.
        let src_bp_raw = f64::from(src_fwd.eval_xyz([0.0, 0.0, 0.0, 0.0])[1]);
        let proof_black_dev = proof_inv.eval_device([0.0, 0.0, 0.0]);
        let proof_bp_raw = f64::from(proof_fwd_rel.eval_xyz(proof_black_dev)[1]);
        let src_bp_y = sanitize_black_y(src_bp_raw);
        let proof_bp_y = sanitize_black_y(proof_bp_raw);

        let src_to_proof_abs = if options.intent == RenderingIntent::AbsoluteColorimetric {
            let s = compute_abs_xyz_scale(&src.inner, &proof.inner)?;
            (s != [1.0, 1.0, 1.0]).then_some(s)
        } else {
            None
        };

        let bpc = if options.black_point_compensation
            && options.intent != RenderingIntent::AbsoluteColorimetric
        {
            BpcMap::from_black_y(src_bp_raw, proof_bp_raw)
        } else {
            None
        };

        let proof_to_disp_scale = if options.simulate_paper_white {
            let s = compute_abs_xyz_scale(&proof.inner, &display.inner)?;
            (s != [1.0, 1.0, 1.0]).then_some(s)
        } else {
            None
        };

        let proof_icc = match &proof.origin {
            ProfileOrigin::Icc(bytes) => Some(Arc::clone(bytes)),
            _ => None,
        };

        Ok(Self {
            src_fwd,
            src_to_proof_abs,
            bpc,
            proof_inv,
            proof_fwd_rel,
            proof_inv_rel,
            proof_to_disp_scale,
            disp_inv,
            disp_is_gray: display.space == ProfileColorSpace::Gray,
            proof_space: proof.space,
            proof_icc,
            src_black_y: src_bp_y as f32,
            proof_black_y: proof_bp_y as f32,
            options,
        })
    }

    /// Detected source profile media-relative black-point luminance `Y`.
    #[inline]
    pub const fn src_black_point_y(&self) -> f32 {
        self.src_black_y
    }

    /// Detected proofing profile media-relative black-point luminance `Y`.
    #[inline]
    pub const fn proof_black_point_y(&self) -> f32 {
        self.proof_black_y
    }

    /// Color space of the compiled proofing profile.
    #[inline]
    pub const fn proof_color_space(&self) -> ProfileColorSpace {
        self.proof_space
    }

    /// Shared raw ICC profile bytes of the proofing profile when constructed
    /// from an embedded ICC blob (zero-copy `Arc` clone for TIFF embedding).
    #[inline]
    pub fn proof_icc_profile(&self) -> Option<Arc<[u8]>> {
        self.proof_icc.as_ref().map(Arc::clone)
    }

    #[inline]
    fn eval_proof_pcs_and_device(&self, px: [f32; 4], premultiplied: bool) -> ([f32; 3], [f32; 4]) {
        let (r, g, b) = unpremul_rgb(px, premultiplied);
        let mut xyz = self.src_fwd.eval_xyz([r, g, b, 0.0]);
        if let Some(s) = self.src_to_proof_abs {
            xyz = [xyz[0] * s[0], xyz[1] * s[1], xyz[2] * s[2]];
        }
        if let Some(bpc) = self.bpc {
            xyz = bpc.apply(xyz);
        }
        let proof_dev = self.proof_inv.eval_device(xyz);
        (xyz, proof_dev)
    }

    /// Convert `src_rgba` through the compiled `source -> proof` leg (honoring
    /// rendering intent and optional ISO 18619 BPC) into interleaved 8-bit CMYK
    /// bytes (`4` bytes/pixel, ready for `PixelFormat::CMYK8` TIFF encoding).
    pub fn convert_to_cmyk_u8(
        &self,
        src_rgba: &[[f32; 4]],
        premultiplied: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        budget.validate()?;
        if self.proof_space != ProfileColorSpace::Cmyk {
            return Err(ImgError::unsupported(
                format!(
                    "SoftProofTransform::convert_to_cmyk_u8 requires a CMYK proof profile, got {:?}",
                    self.proof_space
                ),
                None,
            ));
        }
        let out_bytes = (src_rgba.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("softproof_cmyk_u8_bytes", None, None))?;
        budget.check_alloc_bytes(out_bytes)?;
        let len = out_bytes as usize;
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, out_bytes)
        })?;
        for &px in src_rgba {
            let (_, dev) = self.eval_proof_pcs_and_device(px, premultiplied);
            out.extend_from_slice(&[
                (sanitize_unit(dev[0]) * 255.0).round() as u8,
                (sanitize_unit(dev[1]) * 255.0).round() as u8,
                (sanitize_unit(dev[2]) * 255.0).round() as u8,
                (sanitize_unit(dev[3]) * 255.0).round() as u8,
            ]);
        }
        Ok(out)
    }

    /// Convert `src_rgba` through the compiled `source -> proof` leg (honoring
    /// rendering intent and optional ISO 18619 BPC) into native-endian
    /// interleaved 16-bit CMYK bytes (`8` bytes/pixel, ready for
    /// `PixelFormat::CMYK16` TIFF encoding).
    pub fn convert_to_cmyk_u16(
        &self,
        src_rgba: &[[f32; 4]],
        premultiplied: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        budget.validate()?;
        if self.proof_space != ProfileColorSpace::Cmyk {
            return Err(ImgError::unsupported(
                format!(
                    "SoftProofTransform::convert_to_cmyk_u16 requires a CMYK proof profile, got {:?}",
                    self.proof_space
                ),
                None,
            ));
        }
        let out_bytes = (src_rgba.len() as u64)
            .checked_mul(8)
            .ok_or_else(|| ImgError::overflow("softproof_cmyk_u16_bytes", None, None))?;
        budget.check_alloc_bytes(out_bytes)?;
        let len = out_bytes as usize;
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, out_bytes)
        })?;
        for &px in src_rgba {
            let (_, dev) = self.eval_proof_pcs_and_device(px, premultiplied);
            for ch in dev {
                let s = (sanitize_unit(ch) * 65_535.0).round() as u16;
                out.extend_from_slice(&s.to_ne_bytes());
            }
        }
        Ok(out)
    }

    #[inline]
    fn eval_pixel(&self, px: [f32; 4], premultiplied: bool) -> ([f32; 4], f32, bool) {
        let alpha = sanitize_unit(px[3]);
        // Forward soft-proof leg: PCS -> proof device -> proof media-relative PCS.
        let (xyz, proof_dev) = self.eval_proof_pcs_and_device(px, premultiplied);
        let mut proof_xyz = self.proof_fwd_rel.eval_xyz(proof_dev);

        // Out-of-gamut check via relative-colorimetric round-trip.
        let rel_inv = self.proof_inv_rel.as_ref().unwrap_or(&self.proof_inv);
        let (de, oog) = if let Some(lin) = rel_inv.eval_unclipped_rgb_linear(xyz) {
            let outside = lin.iter().any(|&v| {
                !v.is_finite() || !(-MATRIX_GAMUT_EPS..=1.0 + MATRIX_GAMUT_EPS).contains(&v)
            });
            if !outside && self.proof_black_y <= 1e-5 {
                (0.0, false)
            } else {
                let rt_xyz = match &self.proof_inv_rel {
                    None => proof_xyz,
                    Some(inv) => self.proof_fwd_rel.eval_xyz(inv.eval_device(xyz)),
                };
                let d = delta_e_76_xyz_d50(xyz, rt_xyz);
                let flag = if self.options.gamut_delta_e_threshold == 0.0 {
                    outside || d > 1e-3
                } else {
                    d > self.options.gamut_delta_e_threshold
                };
                (d, flag)
            }
        } else {
            let rt_xyz = match &self.proof_inv_rel {
                None => proof_xyz,
                Some(inv) => self.proof_fwd_rel.eval_xyz(inv.eval_device(xyz)),
            };
            let d = delta_e_76_xyz_d50(xyz, rt_xyz);
            (d, d > self.options.gamut_delta_e_threshold)
        };

        // Optional paper-white simulation (ICC-absolute scaling onto display).
        if let Some(s) = self.proof_to_disp_scale {
            proof_xyz = [
                proof_xyz[0] * s[0],
                proof_xyz[1] * s[1],
                proof_xyz[2] * s[2],
            ];
        }
        let disp = self.disp_inv.eval_device(proof_xyz);
        let (dr, dg, db) = if self.disp_is_gray {
            (disp[0], disp[0], disp[0])
        } else {
            (disp[0], disp[1], disp[2])
        };
        let (or, og, ob) = repremul_rgb(dr, dg, db, alpha, premultiplied);
        (
            [
                sanitize_unit(or),
                sanitize_unit(og),
                sanitize_unit(ob),
                alpha,
            ],
            de,
            oog,
        )
    }

    fn alloc_mask(&self, len: usize, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
        if !self.options.emit_mask {
            return Ok(Vec::new());
        }
        let bytes = len as u64;
        budget.check_alloc_bytes(bytes)?;
        let mut mask = Vec::new();
        mask.try_reserve_exact(len).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
        })?;
        mask.resize(len, 0);
        Ok(mask)
    }

    /// Soft-proof `src_rgba` into `dst_rgba` (outputs clamped strictly to `[0, 1]`)
    /// and return out-of-gamut telemetry under `budget`.
    pub fn apply_rgba_f32(
        &self,
        src_rgba: &[[f32; 4]],
        dst_rgba: &mut [[f32; 4]],
        premultiplied: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<SoftProofReport> {
        budget.validate()?;
        if src_rgba.len() != dst_rgba.len() {
            return Err(ImgError::malformed_bounds(
                "SoftProofTransform src/dst buffer length mismatch",
                None,
                src_rgba.len() as u64,
                dst_rgba.len() as u64,
            ));
        }
        let mut mask = self.alloc_mask(src_rgba.len(), budget)?;
        let mut oog_count = 0u64;
        let mut max_de = 0.0f32;
        let mut sum_de = 0.0f64;
        for (i, (&s, d)) in src_rgba.iter().zip(dst_rgba.iter_mut()).enumerate() {
            let (out, de, oog) = self.eval_pixel(s, premultiplied);
            *d = out;
            max_de = max_de.max(de);
            sum_de += f64::from(de);
            if oog {
                oog_count += 1;
                if let Some(slot) = mask.get_mut(i) {
                    *slot = 255;
                }
            }
        }
        Ok(self.finish_report(mask, src_rgba.len() as u64, oog_count, max_de, sum_de))
    }

    /// Soft-proof `rgba` in place (outputs clamped strictly to `[0, 1]`) and
    /// return out-of-gamut telemetry under `budget`.
    pub fn apply_rgba_f32_in_place(
        &self,
        rgba: &mut [[f32; 4]],
        premultiplied: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<SoftProofReport> {
        budget.validate()?;
        let mut mask = self.alloc_mask(rgba.len(), budget)?;
        let mut oog_count = 0u64;
        let mut max_de = 0.0f32;
        let mut sum_de = 0.0f64;
        for (i, px) in rgba.iter_mut().enumerate() {
            let (out, de, oog) = self.eval_pixel(*px, premultiplied);
            *px = out;
            max_de = max_de.max(de);
            sum_de += f64::from(de);
            if oog {
                oog_count += 1;
                if let Some(slot) = mask.get_mut(i) {
                    *slot = 255;
                }
            }
        }
        Ok(self.finish_report(mask, rgba.len() as u64, oog_count, max_de, sum_de))
    }

    fn finish_report(
        &self,
        out_of_gamut_mask: Vec<u8>,
        total_pixels: u64,
        out_of_gamut_pixels: u64,
        max_gamut_delta_e: f32,
        sum_de: f64,
    ) -> SoftProofReport {
        let (pct, mean_de) = if total_pixels == 0 {
            (0.0, 0.0)
        } else {
            let denom = total_pixels as f64;
            (
                (((out_of_gamut_pixels as f64) * 100.0) / denom).clamp(0.0, 100.0) as f32,
                (sum_de / denom) as f32,
            )
        };
        SoftProofReport {
            out_of_gamut_mask,
            total_pixels,
            out_of_gamut_pixels,
            out_of_gamut_pct: pct,
            max_gamut_delta_e,
            mean_gamut_delta_e: mean_de,
            src_black_point_y: self.src_black_y,
            proof_black_point_y: self.proof_black_y,
        }
    }
}

// ============================================================================
// Output-PPI / viewing-distance / media-tuned sharpening
// ============================================================================

/// Target print paper surface for [`sharpen_for_output_rgba_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrintMedia {
    /// Uncoated / fine-art matte paper (wider radius & stronger gain for dot gain).
    Matte,
    /// Coated glossy / luster / baryta paper (tighter radius & gentler gain).
    #[default]
    Glossy,
}

/// Qualitative output sharpening strength preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharpenAmount {
    Low,
    #[default]
    Standard,
    High,
}

/// Options controlling [`sharpen_for_output_rgba_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OutputSharpenOptions {
    /// Print media surface (`Matte` or `Glossy`).
    pub media: PrintMedia,
    /// Target print resolution in pixels per inch (`36..=2400`, default `300.0`).
    pub target_ppi: f32,
    /// Expected viewing distance in inches (`4..=240`, default `14.0`).
    pub viewing_distance_in: f32,
    /// Sharpening strength preset (default `Standard`).
    pub amount: SharpenAmount,
    /// Soft luminance-difference threshold suppressing flat-area noise (`0..=1`, default `0.008`).
    pub threshold: f32,
    /// Maximum absolute per-pixel luminance delta to suppress edge halos (`0..=1`, default `0.25`).
    pub halo_limit: f32,
}

impl Default for OutputSharpenOptions {
    fn default() -> Self {
        Self {
            media: PrintMedia::Glossy,
            target_ppi: 300.0,
            viewing_distance_in: 14.0,
            amount: SharpenAmount::Standard,
            threshold: 0.008,
            halo_limit: 0.25,
        }
    }
}

impl OutputSharpenOptions {
    /// Validate PPI, viewing distance, threshold, and halo limit.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.target_ppi.is_finite()
            || !(MIN_OUTPUT_PPI..=MAX_OUTPUT_PPI).contains(&self.target_ppi)
        {
            return Err(ImgError::malformed(
                format!(
                    "target_ppi must be finite in {MIN_OUTPUT_PPI}..={MAX_OUTPUT_PPI}, got {}",
                    self.target_ppi
                ),
                None,
            ));
        }
        if !self.viewing_distance_in.is_finite()
            || !(MIN_VIEWING_DISTANCE_IN..=MAX_VIEWING_DISTANCE_IN)
                .contains(&self.viewing_distance_in)
        {
            return Err(ImgError::malformed(
                format!(
                    "viewing_distance_in must be finite in {MIN_VIEWING_DISTANCE_IN}..={MAX_VIEWING_DISTANCE_IN}, got {}",
                    self.viewing_distance_in
                ),
                None,
            ));
        }
        if !self.threshold.is_finite()
            || !(0.0..=1.0).contains(&self.threshold)
            || !self.halo_limit.is_finite()
            || !(0.0..=1.0).contains(&self.halo_limit)
        {
            return Err(ImgError::malformed(
                "OutputSharpenOptions threshold and halo_limit must be finite in 0..=1",
                None,
            ));
        }
        Ok(())
    }

    /// Resolve effective `(sigma_px, strength)` for the configured media, PPI,
    /// viewing distance, and amount preset.
    pub fn resolved_kernel_params(&self) -> (f32, f32) {
        let (base_sigma, base_gain) = match self.media {
            PrintMedia::Matte => (1.05f32, 0.90f32),
            PrintMedia::Glossy => (0.75f32, 0.55f32),
        };
        let amt = match self.amount {
            SharpenAmount::Low => 0.60f32,
            SharpenAmount::Standard => 1.00f32,
            SharpenAmount::High => 1.45f32,
        };
        let ppi_scale = (self.target_ppi / 300.0).clamp(0.25, 6.0);
        let dist_scale = (self.viewing_distance_in / 14.0).max(0.1).sqrt();
        let sigma = (base_sigma * ppi_scale * dist_scale).clamp(0.35, 6.0);
        let strength = base_gain * amt;
        (sigma, strength)
    }
}

/// Apply luminance-only, halo-limited, separable Gaussian output sharpening
/// tuned for print PPI, viewing distance, and media (`Matte` / `Glossy`).
///
/// Uses a bounded `(2 * radius + 1)`-row streaming ring buffer (`O(width * radius)`
/// scratch RAM), preserves alpha, avoids chroma ringing, and clamps RGB outputs
/// strictly to `[0, 1]`.
pub fn sharpen_for_output_rgba_f32(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    options: &OutputSharpenOptions,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    options.validate()?;
    let px_u64 = budget.check_dimensions(width, height)?;
    if rgba.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "sharpen_for_output_rgba_f32 pixel buffer length mismatch",
            None,
            px_u64,
            rgba.len() as u64,
        ));
    }
    let (sigma, strength) = options.resolved_kernel_params();
    let kernel = gaussian_kernel_1d(sigma);
    let taps = kernel.len();
    let rad = taps / 2;
    let w = width as usize;
    let h = height as usize;

    // Ring of `taps` horizontally blurred luma rows + 1 raw luma row.
    let ring_elems = (taps + 1)
        .checked_mul(w)
        .ok_or_else(|| ImgError::overflow("sharpen_ring_elems", None, None))?;
    let scratch_bytes = (ring_elems as u64)
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("sharpen_ring_bytes", None, None))?;
    budget.check_alloc_bytes(scratch_bytes)?;
    let mut scratch = Vec::new();
    scratch.try_reserve_exact(ring_elems).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, scratch_bytes)
    })?;
    scratch.resize(ring_elems, 0.0f32);
    let (ring, raw_row) = scratch.split_at_mut(taps * w);

    let fill_h_row =
        |src_y: usize, slot: usize, img: &[[f32; 4]], raw: &mut [f32], ring_buf: &mut [f32]| {
            let row = &img[src_y * w..(src_y + 1) * w];
            for (px, out) in row.iter().zip(raw.iter_mut()) {
                let r = sanitize_unit(px[0]);
                let g = sanitize_unit(px[1]);
                let b = sanitize_unit(px[2]);
                *out = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            }
            let dst = &mut ring_buf[slot * w..(slot + 1) * w];
            let max_x = w - 1;
            for (x, d) in dst.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (k, &wt) in kernel.iter().enumerate() {
                    let sx = (x + k).saturating_sub(rad).min(max_x);
                    acc += raw[sx] * wt;
                }
                *d = acc;
            }
        };

    // Prime the ring with clamped rows `0..=rad` before modifying row 0.
    let mut loaded_up_to = 0usize;
    let init_end = rad.min(h - 1);
    for sy in 0..=init_end {
        fill_h_row(sy, sy % taps, rgba, raw_row, ring);
        loaded_up_to = sy;
    }

    let thresh = options.threshold;
    let halo = options.halo_limit;
    for y in 0..h {
        let need_y = (y + rad).min(h - 1);
        while loaded_up_to < need_y {
            loaded_up_to += 1;
            fill_h_row(loaded_up_to, loaded_up_to % taps, rgba, raw_row, ring);
        }
        let row = &mut rgba[y * w..(y + 1) * w];
        for (x, px) in row.iter_mut().enumerate() {
            let r = sanitize_unit(px[0]);
            let g = sanitize_unit(px[1]);
            let b = sanitize_unit(px[2]);
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let mut blur = 0.0f32;
            for (k, &wt) in kernel.iter().enumerate() {
                let sy = (y + k).saturating_sub(rad).min(h - 1);
                blur += ring[(sy % taps) * w + x] * wt;
            }
            let diff = luma - blur;
            let ad = diff.abs();
            let delta = if ad > thresh {
                let excess = (ad - thresh) * strength;
                excess.min(halo).copysign(diff)
            } else {
                0.0
            };
            px[0] = (r + delta).clamp(0.0, 1.0);
            px[1] = (g + delta).clamp(0.0, 1.0);
            px[2] = (b + delta).clamp(0.0, 1.0);
        }
    }
    Ok(())
}

// ============================================================================
// Flattened, budget-bounded program export for GPU evaluation (non-wasm32)
// ============================================================================

/// Wire-format version stored at word `0` of [`SoftProofProgram::words`].
pub const SOFTPROOF_PROGRAM_VERSION: u32 = 1;
/// Maximum byte length of an exported [`SoftProofProgram`] (`64 MiB`).
pub const MAX_SOFTPROOF_PROGRAM_BYTES: u64 = 64 * 1024 * 1024;
/// Sentinel offset stored in `stage_offsets[3]` when no separate relative-colorimetric
/// proof inverse stage is present.
pub const SOFTPROOF_STAGE_NONE: u32 = u32::MAX;

/// Budget-checked builder for the flat `u32` word stream in [`SoftProofProgram`].
///
/// Word `0` holds [`SOFTPROOF_PROGRAM_VERSION`], so curve offset `0` always
/// denotes the identity curve.
pub(super) struct ProgramWriter<'a> {
    words: Vec<u32>,
    /// Deduplication cache keyed by `(tag, ptr_addr, offset, len) -> word_off`.
    cache: Vec<((u8, usize, usize, usize), u32)>,
    budget: &'a ResourceBudget,
    cap_bytes: u64,
}

impl<'a> ProgramWriter<'a> {
    fn new(budget: &'a ResourceBudget) -> ImgResult<Self> {
        let cap_bytes = budget.max_live_bytes.min(MAX_SOFTPROOF_PROGRAM_BYTES);
        let mut w = Self {
            words: Vec::new(),
            cache: Vec::new(),
            budget,
            cap_bytes,
        };
        w.reserve(1)?;
        w.words.push(SOFTPROOF_PROGRAM_VERSION);
        Ok(w)
    }

    pub(super) fn lookup(&self, key: (u8, usize, usize, usize)) -> Option<u32> {
        self.cache.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }

    pub(super) fn record(&mut self, key: (u8, usize, usize, usize), off: u32) {
        self.cache.push((key, off));
    }

    pub(super) fn reserve(&mut self, extra_words: usize) -> ImgResult<u32> {
        let cur = self.words.len();
        let next = cur
            .checked_add(extra_words)
            .ok_or_else(|| ImgError::overflow("softproof_program_words", None, None))?;
        let next_bytes = (next as u64)
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("softproof_program_bytes", None, None))?;
        if next_bytes > self.cap_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.cap_bytes,
                next_bytes,
            ));
        }
        self.budget.check_alloc_bytes(next_bytes)?;
        if next > self.words.capacity() {
            let max_bytes = self.cap_bytes.min(self.budget.max_total_bytes);
            let max_words = usize::try_from(max_bytes / 4).unwrap_or(usize::MAX);
            let doubled = self.words.capacity().saturating_mul(2).max(next);
            let target = doubled.min(max_words).max(next);
            self.words.try_reserve_exact(target - cur).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, self.cap_bytes, next_bytes)
            })?;
        }
        u32::try_from(cur)
            .map_err(|_| ImgError::overflow("softproof_program_offset", Some(cur as u64), None))
    }

    #[inline]
    pub(super) fn push(&mut self, word: u32) {
        self.words.push(word);
    }

    #[inline]
    pub(super) fn extend_slice(&mut self, slice: &[u32]) {
        self.words.extend_from_slice(slice);
    }

    fn finish(self) -> Vec<u32> {
        self.words
    }
}

/// Validated, immutable, flat `u32` representation of a compiled
/// [`SoftProofTransform`] for exact GPU compute evaluation (non-`wasm32` only).
///
/// Preserves every ICC v2/v4 stage (`RgbMatrix`, `GrayShaper`, legacy
/// `lut8`/`lut16`, `mAB`/`mBA` multi-LUT, 1D/3D/4D CMYK CLUTs packed as
/// `u8x4`/`u16x2`, uniform/fine/`sqrt`-indexed 1D curves with exact steep-knee
/// analytic fallbacks), ISO 18619 BPC, and ICC-absolute white-point scaling.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftProofProgram {
    words: Vec<u32>,
    stage_offsets: [u32; 5],
    src_to_proof_abs: Option<[f32; 3]>,
    bpc: Option<(f32, [f32; 3])>,
    proof_to_disp_scale: Option<[f32; 3]>,
    disp_is_gray: bool,
    src_black_y: f32,
    proof_black_y: f32,
    options: SoftProofOptions,
}

impl SoftProofProgram {
    /// Borrow the packed `u32` stage/curve/CLUT word buffer.
    #[inline]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Byte size of [`Self::words`].
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.words.len() * core::mem::size_of::<u32>()
    }

    /// Word offsets for `[src_fwd, proof_inv, proof_fwd_rel, proof_inv_rel, disp_inv]`.
    /// Entry `3` is [`SOFTPROOF_STAGE_NONE`] when `proof_inv` is reused for gamut checks.
    #[inline]
    pub const fn stage_offsets(&self) -> [u32; 5] {
        self.stage_offsets
    }

    /// Optional diagonal ICC-absolute XYZ scale on `source -> proof`.
    #[inline]
    pub const fn src_to_proof_abs(&self) -> Option<[f32; 3]> {
        self.src_to_proof_abs
    }

    /// Optional ISO 18619 `(scale, offset_xyz)` black-point compensation map.
    #[inline]
    pub const fn bpc(&self) -> Option<(f32, [f32; 3])> {
        self.bpc
    }

    /// Optional diagonal paper-white XYZ scale on `proof -> display`.
    #[inline]
    pub const fn proof_to_disp_scale(&self) -> Option<[f32; 3]> {
        self.proof_to_disp_scale
    }

    /// Whether the display profile is grayscale (replicates channel 0 to RGB).
    #[inline]
    pub const fn disp_is_gray(&self) -> bool {
        self.disp_is_gray
    }

    /// Detected source profile media-relative black-point luminance `Y` (D50).
    #[inline]
    pub const fn src_black_point_y(&self) -> f32 {
        self.src_black_y
    }

    /// Detected proofing profile media-relative black-point luminance `Y` (D50).
    #[inline]
    pub const fn proof_black_point_y(&self) -> f32 {
        self.proof_black_y
    }

    /// Validated [`SoftProofOptions`] captured from the source transform.
    #[inline]
    pub const fn options(&self) -> SoftProofOptions {
        self.options
    }
}

impl SoftProofTransform {
    /// Export this compiled transform into a flat, deduplicated
    /// [`SoftProofProgram`] under `budget` (capped at
    /// [`MAX_SOFTPROOF_PROGRAM_BYTES`]).
    pub fn export_program(&self, budget: &ResourceBudget) -> ImgResult<SoftProofProgram> {
        budget.validate()?;
        let mut w = ProgramWriter::new(budget)?;
        let s0 = self.src_fwd.append_program_stage(&mut w)?;
        let s1 = self.proof_inv.append_program_stage(&mut w)?;
        let s2 = self.proof_fwd_rel.append_program_stage(&mut w)?;
        let s3 = match &self.proof_inv_rel {
            Some(inv) => inv.append_program_stage(&mut w)?,
            None => SOFTPROOF_STAGE_NONE,
        };
        let s4 = self.disp_inv.append_program_stage(&mut w)?;
        Ok(SoftProofProgram {
            words: w.finish(),
            stage_offsets: [s0, s1, s2, s3, s4],
            src_to_proof_abs: self.src_to_proof_abs,
            bpc: self.bpc.map(|b| (b.scale, b.offset)),
            proof_to_disp_scale: self.proof_to_disp_scale,
            disp_is_gray: self.disp_is_gray,
            src_black_y: self.src_black_y,
            proof_black_y: self.proof_black_y,
            options: self.options,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{BpcMap, sanitize_black_y};

    #[test]
    fn bpc_map_rejects_non_finite_black_points() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(BpcMap::from_black_y(bad, 0.02).is_none());
            assert!(BpcMap::from_black_y(0.0, bad).is_none());
            assert!(BpcMap::from_black_y(bad, bad).is_none());
            assert_eq!(sanitize_black_y(bad), 0.0);
        }
        assert!(BpcMap::from_black_y(0.0, 0.05).is_some());
        assert!(BpcMap::from_black_y(0.02, 0.02).is_none());
    }

    #[test]
    fn program_writer_reserve_caps_backing_capacity_at_budget() {
        use super::{ProgramWriter, SoftProofOptions, SoftProofTransform};
        use crate::icc::ColorProfile;
        use libimg_core::{ImgError, ResourceBudget};

        // Non-multiple-of-4 cap (10 words = 40 B, +3 trailing bytes): crossing
        // cap_bytes / 2 must never double backing capacity past cap_bytes / 4.
        let small = ResourceBudget {
            max_live_bytes: 43,
            ..ResourceBudget::default()
        };
        let mut w = ProgramWriter::new(&small).expect("init writer");
        assert!(w.words.capacity() <= 10);
        for chunk in [1usize, 2, 2, 2, 2] {
            w.reserve(chunk).expect("reserve within cap");
            assert!(
                w.words.capacity() <= 10,
                "capacity {} exceeded cap_bytes / 4 = 10",
                w.words.capacity()
            );
            for _ in 0..chunk {
                w.push(0xDEAD_BEEF);
            }
        }
        assert_eq!(w.words.len(), 10);
        assert_eq!(w.words.capacity(), 10);
        assert!(matches!(w.reserve(1), Err(ImgError::BudgetExceeded { .. })));

        // Also respect max_total_bytes when tighter than max_live_bytes.
        let total_tight = ResourceBudget {
            max_live_bytes: 1024,
            max_total_bytes: 28, // 7 words
            ..ResourceBudget::default()
        };
        let mut wt = ProgramWriter::new(&total_tight).expect("init writer");
        wt.reserve(4).expect("reserve 4");
        assert!(wt.words.capacity() <= 7);
        wt.extend_slice(&[1, 2, 3, 4]);
        wt.reserve(2).expect("reserve 2");
        assert_eq!(wt.words.capacity(), 7);
        assert!(matches!(
            wt.reserve(3),
            Err(ImgError::BudgetExceeded { .. })
        ));

        // Full SoftProofTransform::export_program under exact byte budget keeps
        // Vec::capacity() * 4 <= prog.byte_len().
        let budget = ResourceBudget::default();
        let p3 = ColorProfile::display_p3();
        let srgb = ColorProfile::srgb();
        let tf = SoftProofTransform::new(&p3, &srgb, &srgb, SoftProofOptions::default(), &budget)
            .expect("compile softproof");
        let full = tf.export_program(&budget).expect("export full");
        let mut exact = budget;
        exact.max_live_bytes = full.byte_len() as u64;
        let capped = tf.export_program(&exact).expect("export exact");
        assert_eq!(capped, full);
        assert_eq!(capped.words.capacity() * 4, full.byte_len());
    }
}
