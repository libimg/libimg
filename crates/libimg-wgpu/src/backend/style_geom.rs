//! GPU-resident `StyleProfile` (Stages 2–6), single-pass editorial
//! `GeometryTransform` / `Crop`, and zero-readback `Bgra8UnormSrgb` /
//! `Rgba16Float` display/swapchain texture export helpers for [`WgpuBackend`].

use super::*;

#[cfg(not(target_arch = "wasm32"))]
use libimg_ops::{
    AdaptiveApplyMode, ColorGradeStage, CropRect, CropSpec, EditDelta, GeometryPlan,
    GeometryTransform, HighlightCompression, LookStageApply, ResolvedStyleStage2, SpatialStages,
    ToneCurve1D, edit_delta_linear_gains, gaussian_kernel_1d, plan_geometry,
    resolve_style_stage2_rgba_f32,
};

#[cfg(not(target_arch = "wasm32"))]
pub(super) const STYLE_PW_UNIFORM_BYTES: u64 = 64;
#[cfg(not(target_arch = "wasm32"))]
pub(super) const STYLE_SP_UNIFORM_BYTES: u64 = 80;
#[cfg(not(target_arch = "wasm32"))]
pub(super) const GEOMETRY_UNIFORM_BYTES: u64 = 176;
pub(super) const DISPLAY_EXPORT_UNIFORM_BYTES: u64 = 48;

/// Maximum finite IEEE-754 binary16 (`f16`) magnitude accepted by
/// [`GpuDisplayExportOptions::max_hdr_value`].
pub const MAX_GPU_DISPLAY_F16_VALUE: f32 = 65_504.0;

#[cfg(not(target_arch = "wasm32"))]
const STYLE_HEADER_WORDS: usize = 44;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_FLAG_STAGE2: u32 = 1;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_FLAG_VIGNETTE: u32 = 2;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_FLAG_STAGE4: u32 = 4;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_FLAG_GRAIN: u32 = 8;

#[cfg(not(target_arch = "wasm32"))]
const STYLE_SP_HALATION_H: u32 = 0;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_SP_HALATION_V_APPLY: u32 = 1;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_SP_OKLAB_L_PREP: u32 = 2;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_SP_BLUR_H_XY: u32 = 3;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_SP_CLARITY_V_AB: u32 = 4;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_SP_CLARITY_V_APPLY: u32 = 5;
#[cfg(not(target_arch = "wasm32"))]
const STYLE_SP_SHARPEN_V_APPLY: u32 = 6;

#[cfg(not(target_arch = "wasm32"))]
const GEOM_FLAG_IDENTITY_COPY: u32 = 1;
#[cfg(not(target_arch = "wasm32"))]
const GEOM_FLAG_IS_IDENTITY: u32 = 2;
#[cfg(not(target_arch = "wasm32"))]
const GEOM_FLAG_HAS_DISTORTION: u32 = 4;
#[cfg(not(target_arch = "wasm32"))]
const GEOM_FLAG_HAS_MAX_R2: u32 = 8;

const DISP_FLAG_RGBA16F: u32 = 1;
const DISP_FLAG_DISPLAY_P3: u32 = 2;
const DISP_FLAG_PREMULTIPLY: u32 = 4;
const DISP_FLAG_HAS_MAX_HDR: u32 = 8;

// ============================================================================
// GPU StyleProfile (Stages 2–6, non-wasm32)
// ============================================================================

/// Validated, pre-resolved Stages 2–6 `StyleProfile` parameters for
/// [`GpuGraphOp::StyleProfile`] (non-`wasm32` only).
///
/// Mirrors `libimg_ops::apply_style_stages_rgba_f32` in physical ISP order:
/// Stage 2 (`edit_delta` + `highlight_compression`) -> Stage 3a (radial
/// vignette) -> Stage 3b (separable dual-radius bloom/halation) -> Stage 4
/// (`tone_curve` + optional 1D/3D `residual_lut`) -> Stage 5a (OKLab-L Gaussian
/// self-guided clarity) -> Stage 5b (OKLab-L thresholded sharpen/soften) ->
/// Stage 6 (deterministic luminance-keyed film grain).
///
/// When no spatial blur stage (halation, clarity, sharpen) is active, all
/// pointwise stages (2, 3a, 4, 6) fuse automatically into a single
/// `style_pointwise` dispatch (`kernel_steps == 1`, zero `pong` or scratch
/// buffers). Stage 2 adaptive modes (`SceneAdaptive` / `HighlightsOnly`) are
/// resolved ahead of GPU submission via [`Self::from_look_stages_for_rgba_f32`]
/// or [`Self::from_resolved`] so GPU execution stays strictly zero-readback.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq)]
pub struct GpuStyleProfileParams {
    /// Resolved Stage 2 parametric edit (EV, WB/tint, OKLab tonal shaping, chroma).
    pub edit_delta: EditDelta,
    /// Resolved Stage 2 smooth `C1` highlight compression shoulder.
    pub highlight_compression: HighlightCompression,
    /// Stage 4 monotonic 1D tone curve.
    pub tone_curve: ToneCurve1D,
    /// Optional Stage 4 residual 1D/3D `.cube` LUT (shared via `Arc<CubeLut>`).
    pub residual_lut: Option<GpuCubeLutParams>,
    /// Optional Stage 3, 5, and 6 spatial/texture stages.
    pub spatial: SpatialStages,
    /// Optional deterministic PRNG seed override for Stage 6 grain.
    pub grain_seed: Option<u32>,
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_gpu_stage4_lut(
    color_grade: &ColorGradeStage,
    residual_lut: Option<Arc<CubeLut>>,
) -> ImgResult<Option<GpuCubeLutParams>> {
    match (color_grade.residual_lut, residual_lut) {
        (Some(_), None) => Err(ImgError::malformed(
            "ColorGradeStage references a residual LUT, but no CubeLut was supplied",
            None,
        )),
        (Some(r), Some(lut)) => {
            let p = GpuCubeLutParams::from_arc(lut, r.to_apply_options());
            p.validate()?;
            Ok(Some(p))
        }
        (None, Some(lut)) => {
            let p = GpuCubeLutParams::from_arc(
                lut,
                LutApplyOptions {
                    interpolation: ClutInterpolation::Tetrahedral,
                    color_space: color_grade.lut_color_space,
                    strength: 1.0,
                },
            );
            p.validate()?;
            Ok(Some(p))
        }
        (None, None) => Ok(None),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn style_gaussian_radius(sigma: f32) -> u32 {
    if !sigma.is_finite() || sigma <= 0.0 {
        return 0;
    }
    let denom = 2.0 * sigma * sigma;
    if !denom.is_finite() || denom <= 0.0 {
        return 0;
    }
    (sigma * 3.0).ceil().clamp(1.0, 64.0) as u32
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn style_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Default)]
pub(super) struct StyleDataLayout {
    pub(super) tc_off: u32,
    pub(super) lut_off: u32,
    pub(super) bloom_off: u32,
    pub(super) bloom_rad: u32,
    pub(super) hal_off: u32,
    pub(super) hal_rad: u32,
    pub(super) hal_flags: u32,
    pub(super) clarity_off: u32,
    pub(super) clarity_rad: u32,
    pub(super) sharpen_off: u32,
    pub(super) sharpen_rad: u32,
    pub(super) total_words: u64,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub(super) struct StylePassCounts {
    pub(super) pw_passes: u64,
    pub(super) sp_pw_passes: u64,
    pub(super) sp_h_passes: u64,
    pub(super) needs_scratch_a: bool,
    pub(super) needs_scratch_b: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl StylePassCounts {
    #[inline]
    pub(super) const fn total(self) -> usize {
        (self.pw_passes + self.sp_pw_passes + self.sp_h_passes) as usize
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl GpuStyleProfileParams {
    /// Construct and validate explicit resolved Stages 2–6 parameters.
    pub fn new(
        edit_delta: EditDelta,
        highlight_compression: HighlightCompression,
        tone_curve: ToneCurve1D,
        residual_lut: Option<GpuCubeLutParams>,
        spatial: SpatialStages,
        grain_seed: Option<u32>,
    ) -> ImgResult<Self> {
        let params = Self {
            edit_delta,
            highlight_compression,
            tone_curve,
            residual_lut,
            spatial,
            grain_seed,
        };
        params.validate()?;
        Ok(params)
    }

    /// Build GPU parameters from a [`LookStageApply`] in
    /// [`AdaptiveApplyMode::Static`] mode (cloning any supplied `CubeLut` into
    /// an `Arc`; use [`Self::from_resolved`] to share an existing `Arc<CubeLut>`
    /// across warm [`GpuGraphWorkspace`] calls).
    ///
    /// Fails closed with [`ImgError::UnsupportedFeature`] when the effective
    /// mode is `SceneAdaptive` or `HighlightsOnly` (use
    /// [`Self::from_look_stages_for_rgba_f32`] or [`Self::from_resolved`] so
    /// adaptive headroom is resolved without an intermediate GPU readback).
    pub fn from_look_stages_static(
        apply: &LookStageApply<'_>,
        spatial: SpatialStages,
    ) -> ImgResult<Self> {
        apply.raw_edit.validate()?;
        apply.color_grade.validate()?;
        apply.options.validate()?;
        spatial.validate()?;
        let mode = apply.options.mode.unwrap_or(apply.default_mode);
        if mode != AdaptiveApplyMode::Static {
            return Err(ImgError::unsupported(
                format!(
                    "zero-readback static GPU StyleProfile requires AdaptiveApplyMode::Static (got {mode:?}); resolve Stage 2 headroom first via from_look_stages_for_rgba_f32 or from_resolved"
                ),
                None,
            ));
        }
        let lut = resolve_gpu_stage4_lut(
            apply.color_grade,
            apply.residual_lut.map(|l| Arc::new(l.clone())),
        )?;
        Self::new(
            apply.raw_edit.edit_delta,
            apply.raw_edit.highlight_compression,
            apply.color_grade.tone_curve.clone(),
            lut,
            spatial,
            apply.options.grain_seed,
        )
    }

    /// Build GPU parameters from a pre-resolved [`ResolvedStyleStage2`],
    /// [`ColorGradeStage`], optional shared `Arc<CubeLut>`, and
    /// [`SpatialStages`].
    pub fn from_resolved(
        resolved: &ResolvedStyleStage2,
        color_grade: &ColorGradeStage,
        residual_lut: Option<Arc<CubeLut>>,
        spatial: SpatialStages,
        grain_seed: Option<u32>,
    ) -> ImgResult<Self> {
        color_grade.validate()?;
        spatial.validate()?;
        let lut = resolve_gpu_stage4_lut(color_grade, residual_lut)?;
        Self::new(
            resolved.edit_delta,
            resolved.highlight_compression,
            color_grade.tone_curve.clone(),
            lut,
            spatial,
            grain_seed,
        )
    }

    /// Resolve Stage 2 (`Static`, `HighlightsOnly`, or `SceneAdaptive`) against
    /// `rgba` without mutating or copying it, returning ready-to-dispatch GPU
    /// parameters plus the [`ResolvedStyleStage2`] diagnostics.
    pub fn from_look_stages_for_rgba_f32(
        dims: (u32, u32),
        rgba: &[[f32; 4]],
        apply: &LookStageApply<'_>,
        spatial: SpatialStages,
        budget: &ResourceBudget,
    ) -> ImgResult<(Self, ResolvedStyleStage2)> {
        apply.color_grade.validate()?;
        spatial.validate()?;
        if apply.color_grade.residual_lut.is_some() && apply.residual_lut.is_none() {
            return Err(ImgError::malformed(
                "ColorGradeStage references a residual LUT, but no CubeLut was supplied",
                None,
            ));
        }
        let resolved = resolve_style_stage2_rgba_f32(
            dims.0,
            dims.1,
            rgba,
            apply.raw_edit,
            apply.default_mode,
            &apply.options,
            budget,
        )?;
        let params = Self::from_resolved(
            &resolved,
            apply.color_grade,
            apply.residual_lut.map(|l| Arc::new(l.clone())),
            spatial,
            apply.options.grain_seed,
        )?;
        Ok((params, resolved))
    }

    /// Validate all nested Stage 2–6 parameters and packed buffer offsets.
    pub fn validate(&self) -> ImgResult<()> {
        self.edit_delta.validate()?;
        let gains = edit_delta_linear_gains(&self.edit_delta);
        if gains.iter().any(|g| !g.is_finite() || *g < 0.0) {
            return Err(ImgError::malformed(
                "GpuStyleProfileParams Stage 2 linear gains must be finite and non-negative",
                None,
            ));
        }
        self.highlight_compression.validate()?;
        self.tone_curve.validate()?;
        if let Some(ref lut) = self.residual_lut {
            lut.validate()?;
        }
        self.spatial.validate()?;
        let _ = self.data_layout()?;
        Ok(())
    }

    /// True when any separable spatial blur stage (halation, clarity, or
    /// sharpen) is active.
    #[inline]
    #[must_use]
    pub fn has_spatial_blur(&self) -> bool {
        self.spatial.halation.is_some_and(|h| !h.is_identity())
            || self.spatial.clarity.is_some_and(|c| !c.is_identity())
            || self.spatial.sharpen.is_some_and(|s| !s.is_identity())
    }

    /// True when prepared uniforms do not depend on global tile origin or
    /// full-frame dimensions (neither vignette nor grain is active).
    #[inline]
    #[must_use]
    pub fn is_origin_invariant(&self) -> bool {
        self.spatial.vignette.is_none_or(|v| v.is_identity())
            && self.spatial.grain.is_none_or(|g| g.is_identity())
    }

    /// Exact cumulative per-side overlap halo (in pixels) required for
    /// zero-seam 2D-tiled execution (`max(bloom_r, hal_r) + 2 * clarity_r + sharpen_r`).
    #[must_use]
    pub fn halo_radius(&self) -> u32 {
        let hal_r = match self.spatial.halation.filter(|h| !h.is_identity()) {
            Some(h) => {
                let br = if h.bloom_strength > 0.0 && h.bloom_radius > 0.0 {
                    style_gaussian_radius(h.bloom_radius)
                } else {
                    0
                };
                let hr = if h.halation_strength > 0.0 && h.halation_radius > 0.0 {
                    style_gaussian_radius(h.halation_radius)
                } else {
                    0
                };
                br.max(hr)
            }
            None => 0,
        };
        let cla_r = self
            .spatial
            .clarity
            .filter(|c| !c.is_identity())
            .map_or(0, |c| style_gaussian_radius(c.radius).saturating_mul(2));
        let shp_r = self
            .spatial
            .sharpen
            .filter(|s| !s.is_identity())
            .map_or(0, |s| style_gaussian_radius(s.radius));
        hal_r.saturating_add(cla_r).saturating_add(shp_r)
    }

    pub(super) fn pass_counts(&self) -> StylePassCounts {
        let has_hal = self.spatial.halation.is_some_and(|h| !h.is_identity());
        let has_cla = self.spatial.clarity.is_some_and(|c| !c.is_identity());
        let has_shp = self.spatial.sharpen.is_some_and(|s| !s.is_identity());
        let has_grn = self.spatial.grain.is_some_and(|g| !g.is_identity());

        let mut pw_passes = 1u64;
        let mut sp_pw_passes = 0u64;
        let mut sp_h_passes = 0u64;
        if has_hal {
            sp_h_passes += 1; // HALATION_H
            sp_pw_passes += 1; // HALATION_V_APPLY
            pw_passes += 1; // STAGE4 (+ GRAIN if no clarity/sharpen)
        }
        if has_cla {
            sp_pw_passes += 3; // OKLAB_L_PREP, CLARITY_V_AB, CLARITY_V_APPLY
            sp_h_passes += 2; // BLUR_H_XY (L/L^2, a/b)
        }
        if has_shp {
            sp_pw_passes += 2; // OKLAB_L_PREP, SHARPEN_V_APPLY
            sp_h_passes += 1; // BLUR_H_XY (L)
        }
        if has_grn && (has_cla || has_shp) {
            pw_passes += 1; // GRAIN
        }
        StylePassCounts {
            pw_passes,
            sp_pw_passes,
            sp_h_passes,
            needs_scratch_a: has_hal || has_cla || has_shp,
            needs_scratch_b: has_cla || has_shp,
        }
    }

    /// Number of logical fused GPU compute passes emitted for this profile
    /// (`1` when pointwise-only, up to `13` when all spatial stages + grain are active).
    #[inline]
    #[must_use]
    pub fn kernel_steps(&self) -> usize {
        self.pass_counts().total()
    }

    pub(super) fn data_layout(&self) -> ImgResult<StyleDataLayout> {
        let mut layout = StyleDataLayout::default();
        let mut cursor = STYLE_HEADER_WORDS as u64;
        let push = |cursor: &mut u64, words: u64| -> ImgResult<u32> {
            let off = u32::try_from(*cursor)
                .map_err(|_| ImgError::overflow("gpu_style_data_offset", Some(*cursor), None))?;
            *cursor = cursor.checked_add(words).ok_or_else(|| {
                ImgError::overflow("gpu_style_data_words", Some(*cursor), Some(words))
            })?;
            if *cursor > u64::from(u32::MAX) {
                return Err(ImgError::overflow(
                    "gpu_style_data_words",
                    Some(*cursor),
                    None,
                ));
            }
            Ok(off)
        };

        let tc_words = (self.tone_curve.points.len() as u64)
            .checked_mul(2)
            .ok_or_else(|| ImgError::overflow("gpu_style_tc_words", None, None))?;
        layout.tc_off = push(&mut cursor, tc_words)?;

        if let Some(ref lut) = self.residual_lut {
            let lut_words = (lut.lut.entries().len() as u64)
                .checked_mul(3)
                .ok_or_else(|| ImgError::overflow("gpu_style_lut_words", None, None))?;
            layout.lut_off = push(&mut cursor, lut_words)?;
        }

        if let Some(h) = self.spatial.halation.filter(|h| !h.is_identity()) {
            let ba = h.bloom_strength > 0.0 && h.bloom_radius > 0.0;
            let ha = h.halation_strength > 0.0 && h.halation_radius > 0.0;
            let shared = ba && ha && h.bloom_radius == h.halation_radius;
            layout.hal_flags = u32::from(ba) | (u32::from(ha) << 1) | (u32::from(shared) << 2);
            if ba {
                layout.bloom_rad = style_gaussian_radius(h.bloom_radius);
                layout.bloom_off = push(&mut cursor, u64::from(layout.bloom_rad) * 2 + 1)?;
            }
            if ha && !shared {
                layout.hal_rad = style_gaussian_radius(h.halation_radius);
                layout.hal_off = push(&mut cursor, u64::from(layout.hal_rad) * 2 + 1)?;
            }
        }

        if let Some(c) = self.spatial.clarity.filter(|c| !c.is_identity()) {
            layout.clarity_rad = style_gaussian_radius(c.radius);
            layout.clarity_off = push(&mut cursor, u64::from(layout.clarity_rad) * 2 + 1)?;
        }

        if let Some(s) = self.spatial.sharpen.filter(|s| !s.is_identity()) {
            layout.sharpen_rad = style_gaussian_radius(s.radius);
            layout.sharpen_off = push(&mut cursor, u64::from(layout.sharpen_rad) * 2 + 1)?;
        }

        layout.total_words = cursor;
        Ok(layout)
    }

    pub(super) fn data_bytes(&self) -> ImgResult<u64> {
        let words = self.data_layout()?.total_words;
        let raw = words
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("gpu_style_data_bytes", Some(words), Some(4)))?;
        align_up_copy(raw.max(COPY_ALIGN))
    }

    pub(super) fn pack_data(
        &self,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<u32>, StyleDataLayout)> {
        let layout = self.data_layout()?;
        let byte_len = layout
            .total_words
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("gpu_style_data_bytes", None, None))?;
        budget.check_alloc_bytes(byte_len)?;
        let cap = usize::try_from(layout.total_words).map_err(|_| {
            ImgError::overflow("gpu_style_data_cap", Some(layout.total_words), None)
        })?;
        let mut words = Vec::new();
        words.try_reserve_exact(cap).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, byte_len)
        })?;
        words.resize(STYLE_HEADER_WORDS, 0u32);

        let gains = edit_delta_linear_gains(&self.edit_delta);
        words[0] = gains[0].to_bits();
        words[1] = gains[1].to_bits();
        words[2] = gains[2].to_bits();
        words[3] = self.edit_delta.chroma_scale.to_bits();
        words[4] = self.edit_delta.black_lift.to_bits();
        words[5] = self.edit_delta.shadow_lift.to_bits();
        words[6] = self.edit_delta.highlight_protect.to_bits();
        words[7] = self.edit_delta.contrast_delta.to_bits();

        words[8] = self.highlight_compression.knee.to_bits();
        words[9] = self.highlight_compression.ceiling.to_bits();
        words[10] = self.highlight_compression.rolloff.to_bits();
        words[11] = self.highlight_compression.chroma_preserve.to_bits();

        if let Some(v) = self.spatial.vignette.filter(|v| !v.is_identity()) {
            words[12] = v.k2.to_bits();
            words[13] = v.k4.to_bits();
        }
        words[14] = layout.tc_off;
        words[15] = self.tone_curve.points.len() as u32;
        words[16] = u32::from(self.tone_curve.color_space == LutColorSpace::Srgb);

        if let Some(ref lut) = self.residual_lut {
            // Reuse the standalone CubeLut uniform serializer for flags/domain parity.
            let lu = encode_cube_lut_uniform(lut, (0, 0), 0, 0);
            let read_u32 =
                |off: usize| u32::from_le_bytes([lu[off], lu[off + 1], lu[off + 2], lu[off + 3]]);
            words[17] = layout.lut_off;
            words[18] = read_u32(8); // size
            words[19] = read_u32(12); // flags
            words[20] = read_u32(32); // dmin.x
            words[21] = read_u32(36); // dmin.y
            words[22] = read_u32(40); // dmin.z
            words[23] = read_u32(44); // strength
            words[24] = read_u32(48); // dmax.x
            words[25] = read_u32(52); // dmax.y
            words[26] = read_u32(56); // dmax.z
        }

        if let Some(g) = self.spatial.grain.filter(|g| !g.is_identity()) {
            let cw = g.chroma_ratio.clamp(0.0, 1.0);
            let lw = (1.0 - cw * cw).max(0.0).sqrt();
            let size_is_one = g.size == 1.0;
            let inv_q = if size_is_one {
                1u64 << 60
            } else {
                // `size in [0.25, 16.0]` => `inv_size in [0.0625, 4.0]`, fits Q4.60 (`<= 2^62`).
                ((1.0 / f64::from(g.size)) * ((1u64 << 60) as f64)).round() as u64
            };
            words[27] = g.strength.to_bits();
            words[28] = g.shadow_weight.to_bits();
            words[29] = g.midtone_weight.to_bits();
            words[30] = g.highlight_weight.to_bits();
            words[31] = cw.to_bits();
            words[32] = lw.to_bits();
            words[33] = inv_q as u32;
            words[34] = (inv_q >> 32) as u32;
            words[35] = u32::from(size_is_one);
            let seed = u64::from(self.grain_seed.unwrap_or(g.seed));
            let ch_seeds = [
                style_splitmix64(seed),
                style_splitmix64(seed ^ 0xD1B5_4A32_D192_ED03),
                style_splitmix64(seed ^ 0x94D0_49BB_1331_11EB),
                style_splitmix64(seed ^ 0xBF58_476D_1CE4_E5B9),
            ];
            for (i, &cs) in ch_seeds.iter().enumerate() {
                words[36 + i * 2] = cs as u32;
                words[36 + i * 2 + 1] = (cs >> 32) as u32;
            }
        }

        for &[x, y] in &self.tone_curve.points {
            words.push(x.to_bits());
            words.push(y.to_bits());
        }
        if let Some(ref lut) = self.residual_lut {
            for &[r, g, b] in lut.lut.entries() {
                words.push(r.to_bits());
                words.push(g.to_bits());
                words.push(b.to_bits());
            }
        }
        let push_kernel = |words: &mut Vec<u32>, sigma: f32, expected_rad: u32| -> ImgResult<()> {
            let k = gaussian_kernel_1d(sigma);
            if k.len() != (expected_rad as usize) * 2 + 1 {
                return Err(ImgError::malformed(
                    "internal GPU style Gaussian kernel length mismatch",
                    None,
                ));
            }
            for w in k {
                words.push(w.to_bits());
            }
            Ok(())
        };
        if let Some(h) = self.spatial.halation.filter(|h| !h.is_identity()) {
            let ba = (layout.hal_flags & 1) != 0;
            let ha = (layout.hal_flags & 2) != 0;
            let shared = (layout.hal_flags & 4) != 0;
            if ba {
                push_kernel(&mut words, h.bloom_radius, layout.bloom_rad)?;
            }
            if ha && !shared {
                push_kernel(&mut words, h.halation_radius, layout.hal_rad)?;
            }
        }
        if let Some(c) = self.spatial.clarity.filter(|c| !c.is_identity()) {
            push_kernel(&mut words, c.radius, layout.clarity_rad)?;
        }
        if let Some(s) = self.spatial.sharpen.filter(|s| !s.is_identity()) {
            push_kernel(&mut words, s.radius, layout.sharpen_rad)?;
        }
        debug_assert_eq!(words.len(), cap);
        Ok((words, layout))
    }

    pub(super) fn workspace_eq(&self, other: &Self) -> bool {
        let Self {
            edit_delta: x_ed,
            highlight_compression: x_hc,
            tone_curve: x_tc,
            residual_lut: x_lut,
            spatial: x_sp,
            grain_seed: x_seed,
        } = self;
        let Self {
            edit_delta: y_ed,
            highlight_compression: y_hc,
            tone_curve: y_tc,
            residual_lut: y_lut,
            spatial: y_sp,
            grain_seed: y_seed,
        } = other;
        let lut_eq = match (x_lut, y_lut) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                let GpuCubeLutParams {
                    lut: al,
                    options: ao,
                } = a;
                let GpuCubeLutParams {
                    lut: bl,
                    options: bo,
                } = b;
                ao == bo && (Arc::ptr_eq(al, bl) || al == bl)
            }
            _ => false,
        };
        x_ed == y_ed && x_hc == y_hc && x_sp == y_sp && x_seed == y_seed && x_tc == y_tc && lut_eq
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
pub(super) struct CachedStyleBuf {
    pub(super) buffer: Arc<TrackedGpuBuffer>,
    pub(super) layout: StyleDataLayout,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub(super) enum StylePassRoute {
    /// `style_pointwise`: `cur -> next` (advances `cur`).
    Pointwise,
    /// `style_spatial` (horiz): `src=cur, dst=sa, aux=cur`.
    CurToSaHoriz,
    /// `style_spatial` (pointwise): `src=cur, dst=sa, aux=cur`.
    CurToSa,
    /// `style_spatial` (horiz): `src=sa, dst=sb, aux=sa`.
    SaToSbHoriz,
    /// `style_spatial` (pointwise): `src=sb, dst=sa, aux=sb`.
    SbToSa,
    /// `style_spatial` (pointwise): `src=cur, dst=next, aux=sa` (advances `cur`).
    ApplyFromSa,
    /// `style_spatial` (pointwise): `src=cur, dst=next, aux=sb` (advances `cur`).
    ApplyFromSb,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct PreparedStylePass {
    pub(super) route: StylePassRoute,
    pub(super) label: &'static str,
    pub(super) chunks: Vec<(TrackedGpuBuffer, u32, u32)>,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct PreparedStyleProfile {
    pub(super) data: Arc<TrackedGpuBuffer>,
    pub(super) passes: Vec<PreparedStylePass>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PreparedStyleProfile {
    pub(super) fn pass_count(&self) -> usize {
        self.passes.iter().map(|p| p.chunks.len()).sum()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_style_pw_uniform(
    dims: (u32, u32),
    mask: u32,
    offset: (u32, u32),
    origin: (u32, u32),
    roi: [u32; 4],
    vig_geom: [f32; 4],
) -> [u8; 64] {
    let mut buf = [0u8; 64];
    write_vec4_u32(&mut buf, 0, [dims.0, dims.1, mask, 0]);
    write_vec4_u32(&mut buf, 16, [offset.0, offset.1, origin.0, origin.1]);
    write_vec4_u32(&mut buf, 32, roi);
    write_vec4_f32(&mut buf, 48, vig_geom);
    buf
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_style_sp_uniform(
    dims_mode_flags: [u32; 4],
    offset: (u32, u32),
    roi: [u32; 4],
    kern: [u32; 4],
    coeffs: [f32; 4],
) -> [u8; 80] {
    let mut buf = [0u8; 80];
    write_vec4_u32(&mut buf, 0, dims_mode_flags);
    write_vec4_u32(&mut buf, 16, [offset.0, offset.1, 0, 0]);
    write_vec4_u32(&mut buf, 32, roi);
    write_vec4_u32(&mut buf, 48, kern);
    write_vec4_f32(&mut buf, 64, coeffs);
    buf
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct StylePrepCtx<'a> {
    pub(super) ledger: &'a Arc<GpuVramLedger>,
    pub(super) dims: (u32, u32),
    pub(super) tctx: TileExecCtx,
    pub(super) final_roi: Option<[u32; 4]>,
    pub(super) budget: &'a ResourceBudget,
    pub(super) cached: Option<CachedStyleBuf>,
}

#[cfg(not(target_arch = "wasm32"))]
enum StylePassSpec {
    Pw {
        label: &'static str,
        mask: u32,
    },
    Sp {
        route: StylePassRoute,
        label: &'static str,
        mode: u32,
        flags: u32,
        kern: [u32; 4],
        coeffs: [f32; 4],
    },
}

#[cfg(not(target_arch = "wasm32"))]
impl WgpuBackend {
    pub(super) fn prepare_style_op(
        &self,
        params: &GpuStyleProfileParams,
        ctx: StylePrepCtx<'_>,
    ) -> ImgResult<(PreparedStyleProfile, CachedStyleBuf)> {
        let cached = match ctx.cached {
            Some(c) => c,
            None => {
                let (words, layout) = params.pack_data(ctx.budget)?;
                let buf = self.upload_storage_bytes(
                    ctx.ledger,
                    "libimg-graph-style-data",
                    bytemuck::cast_slice(&words),
                    wgpu::BufferUsages::empty(),
                    ctx.budget,
                )?;
                CachedStyleBuf {
                    buffer: Arc::new(buf),
                    layout,
                }
            }
        };
        let layout = cached.layout;
        let (w, h) = ctx.dims;
        let (full_w, full_h, origin_x, origin_y) = if ctx.tctx.is_tiled {
            (
                ctx.tctx.full_w,
                ctx.tctx.full_h,
                ctx.tctx.origin_x,
                ctx.tctx.origin_y,
            )
        } else {
            (w, h, 0, 0)
        };
        let vig = params.spatial.vignette.filter(|v| !v.is_identity());
        let vig_geom = match vig {
            Some(v) => {
                let wf = f64::from(full_w);
                let hf = f64::from(full_h);
                let half_diag = 0.5 * (wf * wf + hf * hf).sqrt();
                let inv_hd = if half_diag > 0.0 {
                    (1.0 / half_diag) as f32
                } else {
                    0.0
                };
                [
                    (f64::from(v.center[0]) * wf) as f32,
                    (f64::from(v.center[1]) * hf) as f32,
                    inv_hd,
                    0.0,
                ]
            }
            None => [0.0; 4],
        };

        let hal = params.spatial.halation.filter(|hl| !hl.is_identity());
        let cla = params.spatial.clarity.filter(|c| !c.is_identity());
        let shp = params.spatial.sharpen.filter(|s| !s.is_identity());
        let has_grn = params.spatial.grain.is_some_and(|g| !g.is_identity());
        let has_post = cla.is_some() || shp.is_some();

        let mut specs = Vec::with_capacity(params.kernel_steps());
        let mut first_mask = STYLE_FLAG_STAGE2;
        if vig.is_some() {
            first_mask |= STYLE_FLAG_VIGNETTE;
        }
        if hal.is_none() {
            first_mask |= STYLE_FLAG_STAGE4;
            if !has_post && has_grn {
                first_mask |= STYLE_FLAG_GRAIN;
            }
        }
        specs.push(StylePassSpec::Pw {
            label: "libimg-style-pw-head",
            mask: first_mask,
        });

        if let Some(hl) = hal {
            let kern = [
                layout.bloom_off,
                layout.bloom_rad,
                layout.hal_off,
                layout.hal_rad,
            ];
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::CurToSaHoriz,
                label: "libimg-style-halation-h",
                mode: STYLE_SP_HALATION_H,
                flags: layout.hal_flags,
                kern,
                coeffs: [hl.threshold, 0.0, 0.0, 0.0],
            });
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::ApplyFromSa,
                label: "libimg-style-halation-v",
                mode: STYLE_SP_HALATION_V_APPLY,
                flags: layout.hal_flags,
                kern,
                coeffs: [
                    hl.bloom_strength,
                    hl.halation_strength * hl.tint[0],
                    hl.halation_strength * hl.tint[1],
                    hl.halation_strength * hl.tint[2],
                ],
            });
            let mut s4_mask = STYLE_FLAG_STAGE4;
            if !has_post && has_grn {
                s4_mask |= STYLE_FLAG_GRAIN;
            }
            specs.push(StylePassSpec::Pw {
                label: "libimg-style-pw-grade",
                mask: s4_mask,
            });
        }

        if let Some(c) = cla {
            let kern = [layout.clarity_off, layout.clarity_rad, 0, 0];
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::CurToSa,
                label: "libimg-style-clarity-prep",
                mode: STYLE_SP_OKLAB_L_PREP,
                flags: 0,
                kern: [0; 4],
                coeffs: [0.0; 4],
            });
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::SaToSbHoriz,
                label: "libimg-style-clarity-lh",
                mode: STYLE_SP_BLUR_H_XY,
                flags: 0,
                kern,
                coeffs: [0.0; 4],
            });
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::SbToSa,
                label: "libimg-style-clarity-vab",
                mode: STYLE_SP_CLARITY_V_AB,
                flags: 0,
                kern,
                coeffs: [c.edge_eps, 0.0, 0.0, 0.0],
            });
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::SaToSbHoriz,
                label: "libimg-style-clarity-abh",
                mode: STYLE_SP_BLUR_H_XY,
                flags: 0,
                kern,
                coeffs: [0.0; 4],
            });
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::ApplyFromSb,
                label: "libimg-style-clarity-apply",
                mode: STYLE_SP_CLARITY_V_APPLY,
                flags: 0,
                kern,
                coeffs: [c.amount, 0.0, 0.0, 0.0],
            });
        }

        if let Some(s) = shp {
            let kern = [layout.sharpen_off, layout.sharpen_rad, 0, 0];
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::CurToSa,
                label: "libimg-style-sharpen-prep",
                mode: STYLE_SP_OKLAB_L_PREP,
                flags: 0,
                kern: [0; 4],
                coeffs: [0.0; 4],
            });
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::SaToSbHoriz,
                label: "libimg-style-sharpen-h",
                mode: STYLE_SP_BLUR_H_XY,
                flags: 1,
                kern,
                coeffs: [0.0; 4],
            });
            specs.push(StylePassSpec::Sp {
                route: StylePassRoute::ApplyFromSb,
                label: "libimg-style-sharpen-apply",
                mode: STYLE_SP_SHARPEN_V_APPLY,
                flags: 0,
                kern,
                coeffs: [s.amount, s.threshold, 0.0, 0.0],
            });
        }

        if has_grn && has_post {
            specs.push(StylePassSpec::Pw {
                label: "libimg-style-pw-grain",
                mask: STYLE_FLAG_GRAIN,
            });
        }

        let full_roi = [0, 0, w, h];
        let full_pw_chunks = self.dispatch_2d_chunks_for_wg(w, h, self.pointwise_wg);
        let full_h_chunks = if params.has_spatial_blur() {
            self.dispatch_2d_chunks_for_wg(w, h, self.horiz_wg)
        } else {
            Vec::new()
        };
        let last_idx = specs.len().saturating_sub(1);
        let mut passes = Vec::with_capacity(specs.len());
        for (i, spec) in specs.into_iter().enumerate() {
            let roi = if i == last_idx {
                ctx.final_roi.unwrap_or(full_roi)
            } else {
                full_roi
            };
            let is_compact = roi[2] != w || roi[3] != h;
            match spec {
                StylePassSpec::Pw { label, mask } => {
                    let roi_chunks;
                    let grid = if is_compact {
                        roi_chunks =
                            self.dispatch_2d_chunks_for_wg(roi[2], roi[3], self.pointwise_wg);
                        &roi_chunks
                    } else {
                        &full_pw_chunks
                    };
                    let chunks = self.upload_chunk_uniforms(
                        ctx.ledger,
                        "libimg-style-pw-u",
                        grid,
                        ctx.budget,
                        |ox, oy| {
                            encode_style_pw_uniform(
                                (w, h),
                                mask,
                                (ox, oy),
                                (origin_x, origin_y),
                                roi,
                                vig_geom,
                            )
                        },
                    )?;
                    passes.push(PreparedStylePass {
                        route: StylePassRoute::Pointwise,
                        label,
                        chunks,
                    });
                }
                StylePassSpec::Sp {
                    route,
                    label,
                    mode,
                    flags,
                    kern,
                    coeffs,
                } => {
                    let is_horiz = matches!(
                        route,
                        StylePassRoute::CurToSaHoriz | StylePassRoute::SaToSbHoriz
                    );
                    let roi_chunks;
                    let grid = if is_horiz {
                        &full_h_chunks
                    } else if is_compact {
                        roi_chunks =
                            self.dispatch_2d_chunks_for_wg(roi[2], roi[3], self.pointwise_wg);
                        &roi_chunks
                    } else {
                        &full_pw_chunks
                    };
                    let chunks = self.upload_chunk_uniforms(
                        ctx.ledger,
                        "libimg-style-sp-u",
                        grid,
                        ctx.budget,
                        |ox, oy| {
                            encode_style_sp_uniform(
                                [w, h, mode, flags],
                                (ox, oy),
                                roi,
                                kern,
                                coeffs,
                            )
                        },
                    )?;
                    passes.push(PreparedStylePass {
                        route,
                        label,
                        chunks,
                    });
                }
            }
        }
        Ok((
            PreparedStyleProfile {
                data: Arc::clone(&cached.buffer),
                passes,
            },
            cached,
        ))
    }

    pub(super) fn encode_style_op<'q>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ledger: &Arc<GpuVramLedger>,
        bufs: &GraphBuffers<'_>,
        mut cur: GraphSlot,
        prep: &PreparedStyleProfile,
        ts_cursor: &mut TimestampCursor<'q>,
    ) -> ImgResult<GraphSlot> {
        let resolve = |slot: GraphSlot| -> ImgResult<&wgpu::Buffer> {
            match slot {
                GraphSlot::Input => Ok(bufs.input),
                GraphSlot::Ping => Ok(bufs.ping),
                GraphSlot::Pong => bufs.pong.ok_or_else(|| {
                    ImgError::malformed("internal GpuGraph missing pong buffer", None)
                }),
            }
        };
        let next_slot = |slot: GraphSlot| match slot {
            GraphSlot::Input | GraphSlot::Pong => GraphSlot::Ping,
            GraphSlot::Ping => GraphSlot::Pong,
        };
        let need_sa = || {
            bufs.scratch.a.ok_or_else(|| {
                ImgError::malformed("internal GpuGraph missing style scratch.a buffer", None)
            })
        };
        let need_sb = || {
            bufs.scratch.b.ok_or_else(|| {
                ImgError::malformed("internal GpuGraph missing style scratch.b buffer", None)
            })
        };
        let data_b = &prep.data.buffer;
        for pass in &prep.passes {
            match pass.route {
                StylePassRoute::Pointwise => {
                    let dst_slot = next_slot(cur);
                    self.dispatch_convolve_chunks(
                        encoder,
                        ledger,
                        (self.style_pointwise_pipeline(), pass.label),
                        (resolve(cur)?, resolve(dst_slot)?, data_b),
                        &pass.chunks,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
                StylePassRoute::CurToSaHoriz | StylePassRoute::CurToSa => {
                    let src_b = resolve(cur)?;
                    let sa = need_sa()?;
                    let pipe = if matches!(pass.route, StylePassRoute::CurToSaHoriz) {
                        self.style_spatial_horiz_pipeline()
                    } else {
                        self.style_spatial_pipeline()
                    };
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (pipe, pass.label),
                        (src_b, sa, src_b, data_b),
                        &pass.chunks,
                        ts_cursor,
                    );
                }
                StylePassRoute::SaToSbHoriz => {
                    let sa = need_sa()?;
                    let sb = need_sb()?;
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (self.style_spatial_horiz_pipeline(), pass.label),
                        (sa, sb, sa, data_b),
                        &pass.chunks,
                        ts_cursor,
                    );
                }
                StylePassRoute::SbToSa => {
                    let sa = need_sa()?;
                    let sb = need_sb()?;
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (self.style_spatial_pipeline(), pass.label),
                        (sb, sa, sb, data_b),
                        &pass.chunks,
                        ts_cursor,
                    );
                }
                StylePassRoute::ApplyFromSa | StylePassRoute::ApplyFromSb => {
                    let aux = if matches!(pass.route, StylePassRoute::ApplyFromSa) {
                        need_sa()?
                    } else {
                        need_sb()?
                    };
                    let src_b = resolve(cur)?;
                    let dst_slot = next_slot(cur);
                    self.dispatch_resample_chunks(
                        encoder,
                        ledger,
                        (self.style_spatial_pipeline(), pass.label),
                        (src_b, resolve(dst_slot)?, aux, data_b),
                        &pass.chunks,
                        ts_cursor,
                    );
                    cur = dst_slot;
                }
            }
        }
        Ok(cur)
    }

    /// Execute a single-pass editorial [`GeometryTransform`] on `src` via
    /// [`GpuGraphOp::Geometry`] (`1` upload, `1` readback, `0` intermediate
    /// roundtrips).
    pub fn apply_geometry_rgba_f32(
        &self,
        width: u32,
        height: u32,
        src: &[[f32; 4]],
        transform: &GeometryTransform,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        let mut graph = GpuGraph::new();
        graph.geometry(*transform);
        self.run_graph_rgba_f32(width, height, src, &graph, budget)
    }

    /// Execute a resolved [`GpuStyleProfileParams`] (Stages 2–6) on `src` via
    /// [`GpuGraphOp::StyleProfile`] (`1` upload, `1` readback, `0` intermediate
    /// roundtrips).
    pub fn apply_style_profile_rgba_f32(
        &self,
        width: u32,
        height: u32,
        src: &[[f32; 4]],
        params: GpuStyleProfileParams,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuGraphOutput> {
        let mut graph = GpuGraph::new();
        graph.style_profile(params);
        self.run_graph_rgba_f32(width, height, src, &graph, budget)
    }
}

// ============================================================================
// Single-Pass Editorial Geometry & Crop (non-wasm32)
// ============================================================================

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn split_f64_to_ds(v: f64, label: &'static str) -> ImgResult<(f32, f32)> {
    let hi = v as f32;
    if !v.is_finite() || !hi.is_finite() {
        return Err(ImgError::unsupported(
            format!("GPU geometry {label} exceeds finite f32 range"),
            None,
        ));
    }
    let lo = (v - f64::from(hi)) as f32;
    Ok((hi, if lo.is_finite() { lo } else { 0.0 }))
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn plan_gpu_geometry(
    src_w: u32,
    src_h: u32,
    transform: &GeometryTransform,
    budget: &ResourceBudget,
) -> ImgResult<(GeometryPlan, [u8; 176])> {
    let plan = plan_geometry(src_w, src_h, transform, budget)?;
    let (dst_w, dst_h) = plan.output_dims();
    let _ = check_gpu_frame_dims(dst_w, dst_h, budget)?;
    let base_u = encode_geometry_uniform(&plan, 0, 0)?;
    Ok((plan, base_u))
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn encode_geometry_uniform(
    plan: &GeometryPlan,
    ox: u32,
    oy: u32,
) -> ImgResult<[u8; 176]> {
    let (sw, sh) = plan.src_dims();
    let rect = plan.output_rect();
    let wp = plan.warp_params();
    let fits_in = u64::from(rect.x) + u64::from(rect.width) <= u64::from(sw)
        && u64::from(rect.y) + u64::from(rect.height) <= u64::from(sh);
    let mut flags = 0u32;
    if wp.is_identity {
        flags |= GEOM_FLAG_IS_IDENTITY;
        if fits_in {
            flags |= GEOM_FLAG_IDENTITY_COPY;
        }
    }
    if wp.has_distortion {
        flags |= GEOM_FLAG_HAS_DISTORTION;
    }
    let (max_r2_hi, max_r2_lo) = match wp.max_r2 {
        Some(limit) if wp.has_distortion => {
            if limit > f64::from(f32::MAX) {
                // Beyond finite f32 `r2`, the shader's `!g_is_finite(r2.x)` guard rejects it.
                (0.0, 0.0)
            } else {
                flags |= GEOM_FLAG_HAS_MAX_R2;
                split_f64_to_ds(limit, "max_r2")?
            }
        }
        _ => (0.0, 0.0),
    };
    let filter_id = match wp.filter {
        ResampleFilter::Bilinear => 0u32,
        ResampleFilter::Bicubic => 1u32,
        ResampleFilter::Lanczos3 => 2u32,
    };
    let border_id = match wp.border {
        BorderMode::Zero => 0u32,
        BorderMode::Clamp => 1u32,
        BorderMode::Reflect => 2u32,
    };
    let (k1_hi, k1_lo) = split_f64_to_ds(wp.k1, "k1")?;
    let (k2_hi, k2_lo) = split_f64_to_ds(wp.k2, "k2")?;
    let (irn_hi, irn_lo) = split_f64_to_ds(wp.inv_r_norm_sq, "inv_r_norm_sq")?;
    let (dcx_hi, dcx_lo) = split_f64_to_ds(wp.dist_center[0], "dist_center.x")?;
    let (dcy_hi, dcy_lo) = split_f64_to_ds(wp.dist_center[1], "dist_center.y")?;
    let extra_hi = [k1_hi, k2_hi, irn_hi];
    let extra_lo = [k1_lo, k2_lo, irn_lo];

    let mut buf = [0u8; 176];
    write_vec4_u32(&mut buf, 0, [sw, sh, rect.width, rect.height]);
    write_vec4_u32(&mut buf, 16, [ox, oy, rect.x, rect.y]);
    write_vec4_u32(&mut buf, 32, [filter_id, border_id, flags, 0]);
    for r in 0..3 {
        let (h0, l0) = split_f64_to_ds(wp.inv_homography[r][0], "inv_homography")?;
        let (h1, l1) = split_f64_to_ds(wp.inv_homography[r][1], "inv_homography")?;
        let (h2, l2) = split_f64_to_ds(wp.inv_homography[r][2], "inv_homography")?;
        write_vec4_f32(&mut buf, 48 + r * 16, [h0, h1, h2, extra_hi[r]]);
        write_vec4_f32(&mut buf, 96 + r * 16, [l0, l1, l2, extra_lo[r]]);
    }
    write_vec4_f32(&mut buf, 144, [dcx_hi, dcy_hi, max_r2_hi, 0.0]);
    write_vec4_f32(&mut buf, 160, [dcx_lo, dcy_lo, max_r2_lo, 0.0]);
    Ok(buf)
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn crop_rect_transform(rect: CropRect) -> GeometryTransform {
    GeometryTransform {
        crop: Some(CropSpec::Pixels(rect)),
        ..GeometryTransform::default()
    }
}

// ============================================================================
// Display / Swapchain Texture Export (Bgra8UnormSrgb / Rgba16Float P3/HDR)
// ============================================================================

/// Swapchain- and surface-ready `wgpu::TextureFormat` targets supported by
/// [`WgpuBackend::export_display_texture`] and
/// [`WgpuBackend::export_display_into_texture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuDisplayFormat {
    /// 8-bit sRGB-encoded BGRA (`4` B/px, `wgpu::TextureFormat::Bgra8UnormSrgb`).
    /// Standard SDR Metal/Vulkan/DX12/WebGPU swapchain format (also encodes
    /// 8-bit Display P3 when paired with [`GpuDisplayColorSpace::DisplayP3`]).
    Bgra8UnormSrgb,
    /// 16-bit IEEE-754 float linear RGBA (`8` B/px, `wgpu::TextureFormat::Rgba16Float`).
    /// Extended-range HDR/EDR surface format (e.g. Metal `extendedLinearSRGB` /
    /// `extendedLinearDisplayP3` and Vulkan/DX12 scRGB).
    Rgba16Float,
}

impl GpuDisplayFormat {
    /// Corresponding `wgpu::TextureFormat`.
    #[inline]
    #[must_use]
    pub const fn to_wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
            Self::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        }
    }

    /// Tightly packed bytes per pixel (`4` or `8`).
    #[inline]
    #[must_use]
    pub const fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::Bgra8UnormSrgb => 4,
            Self::Rgba16Float => 8,
        }
    }

    /// True when this format preserves extended-range linear HDR values (`> 1.0`).
    #[inline]
    #[must_use]
    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::Rgba16Float)
    }

    /// Row stride in bytes aligned up to `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT` (`256`).
    pub fn aligned_bytes_per_row(self, width: u32) -> ImgResult<u32> {
        if width == 0 {
            return Err(ImgError::malformed(
                "display texture width must be >= 1",
                None,
            ));
        }
        let raw = u64::from(width)
            .checked_mul(self.bytes_per_pixel())
            .ok_or_else(|| ImgError::overflow("gpu_display_row_bytes", None, None))?;
        let aligned = align_up_pow2(raw, u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))?;
        u32::try_from(aligned)
            .map_err(|_| ImgError::overflow("gpu_display_bytes_per_row", Some(aligned), None))
    }
}

/// Target display gamut for [`GpuDisplayExportOptions`] (assuming linear sRGB
/// D65 input in the source [`GpuImageHandle`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuDisplayColorSpace {
    /// IEC 61966-2-1 sRGB / ITU-R BT.709 (D65) primaries.
    #[default]
    Srgb,
    /// SMPTE EG 432-1 Display P3 (D65) primaries.
    DisplayP3,
}

/// Options controlling zero-readback GPU-resident display texture export.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuDisplayExportOptions {
    /// Target surface/texture pixel format.
    pub format: GpuDisplayFormat,
    /// Target display primaries (linear sRGB D65 input is converted when
    /// [`GpuDisplayColorSpace::DisplayP3`] is selected).
    #[serde(default)]
    pub color_space: GpuDisplayColorSpace,
    /// Premultiply RGB by clamped alpha in linear light (before sRGB OETF on
    /// [`GpuDisplayFormat::Bgra8UnormSrgb`]).
    #[serde(default)]
    pub premultiply_alpha: bool,
    /// Optional upper HDR/EDR headroom clamp in `(0.0, 65504.0]` applied to
    /// [`GpuDisplayFormat::Rgba16Float`] outputs (e.g. Metal
    /// `maximumExtendedDynamicRangeColorComponentValue`). Must be `None` for
    /// [`GpuDisplayFormat::Bgra8UnormSrgb`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_hdr_value: Option<f32>,
}

impl Default for GpuDisplayExportOptions {
    fn default() -> Self {
        Self {
            format: GpuDisplayFormat::Bgra8UnormSrgb,
            color_space: GpuDisplayColorSpace::Srgb,
            premultiply_alpha: false,
            max_hdr_value: None,
        }
    }
}

impl GpuDisplayExportOptions {
    /// Validate option bounds and format compatibility.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some(max_hdr) = self.max_hdr_value {
            if self.format != GpuDisplayFormat::Rgba16Float {
                return Err(ImgError::malformed(
                    "GpuDisplayExportOptions.max_hdr_value is only valid for Rgba16Float",
                    None,
                ));
            }
            if !max_hdr.is_finite() || max_hdr <= 0.0 || max_hdr > MAX_GPU_DISPLAY_F16_VALUE {
                return Err(ImgError::malformed(
                    format!(
                        "GpuDisplayExportOptions.max_hdr_value must be finite in (0.0, {MAX_GPU_DISPLAY_F16_VALUE}], got {max_hdr}"
                    ),
                    None,
                ));
            }
        }
        Ok(())
    }
}

struct TrackedGpuTexture {
    texture: wgpu::Texture,
    size: u64,
    ledger: Arc<GpuVramLedger>,
}

impl Drop for TrackedGpuTexture {
    fn drop(&mut self) {
        self.texture.destroy();
        self.ledger.record_free(self.size);
    }
}

/// RAII handle owning a GPU-resident, sampleable 2D display `wgpu::Texture`
/// (`Bgra8UnormSrgb` or `Rgba16Float`, `TEXTURE_BINDING | COPY_DST | COPY_SRC`)
/// exported from a [`GpuImageHandle`] with zero CPU readback.
pub struct GpuTextureHandle {
    owner_backend_id: u64,
    width: u32,
    height: u32,
    format: GpuDisplayFormat,
    color_space: GpuDisplayColorSpace,
    byte_len: u64,
    texture: TrackedGpuTexture,
    // Must stay last so `texture` drops before `DeviceLease` acquires the loader lock.
    _device_lease: Arc<DeviceLease>,
}

impl std::fmt::Debug for GpuTextureHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTextureHandle")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("color_space", &self.color_space)
            .field("byte_len", &self.byte_len)
            .finish_non_exhaustive()
    }
}

impl GpuTextureHandle {
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    #[must_use]
    pub const fn dims(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    #[must_use]
    pub const fn format(&self) -> GpuDisplayFormat {
        self.format
    }

    #[inline]
    #[must_use]
    pub const fn color_space(&self) -> GpuDisplayColorSpace {
        self.color_space
    }

    /// Tightly packed texture footprint in bytes (`width * height * bpp`).
    #[inline]
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Borrow the underlying `wgpu::Texture` (e.g. for `egui-wgpu` / swapchain
    /// blits or [`WgpuBackend::export_display_into_texture`]).
    #[inline]
    #[must_use]
    pub const fn texture(&self) -> &wgpu::Texture {
        &self.texture.texture
    }

    /// Create a default `wgpu::TextureView` over this 2D display texture.
    #[must_use]
    pub fn create_view(&self) -> wgpu::TextureView {
        self.texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Immediately destroy the underlying `wgpu::Texture` and release its VRAM accounting.
    pub fn destroy(self) {
        drop(self);
    }
}

fn encode_display_export_uniform(
    dims: (u32, u32),
    words_per_row: u32,
    opts: GpuDisplayExportOptions,
    ox: u32,
    oy: u32,
) -> [u8; 48] {
    let mut flags = 0u32;
    if opts.format == GpuDisplayFormat::Rgba16Float {
        flags |= DISP_FLAG_RGBA16F;
    }
    if opts.color_space == GpuDisplayColorSpace::DisplayP3 {
        flags |= DISP_FLAG_DISPLAY_P3;
    }
    if opts.premultiply_alpha {
        flags |= DISP_FLAG_PREMULTIPLY;
    }
    if opts.max_hdr_value.is_some() {
        flags |= DISP_FLAG_HAS_MAX_HDR;
    }
    let mut buf = [0u8; 48];
    write_vec4_u32(&mut buf, 0, [dims.0, dims.1, words_per_row, flags]);
    write_vec4_u32(&mut buf, 16, [ox, oy, 0, 0]);
    write_vec4_f32(
        &mut buf,
        32,
        [opts.max_hdr_value.unwrap_or(0.0), 0.0, 0.0, 0.0],
    );
    buf
}

impl WgpuBackend {
    /// Borrow the underlying `wgpu::Device` for in-process shared-device UI
    /// rendering. Callers should drop any cloned device/queue/resource handles
    /// before dropping the last `WgpuBackend` / handle to preserve serialized
    /// Vulkan loader teardown.
    #[inline]
    #[must_use]
    pub const fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Borrow the underlying `wgpu::Queue` for in-process shared-device UI
    /// submission (see [`Self::device`] for teardown ordering).
    #[inline]
    #[must_use]
    pub const fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    fn validate_display_dims(
        &self,
        width: u32,
        height: u32,
        format: GpuDisplayFormat,
        budget: &ResourceBudget,
    ) -> ImgResult<(u64, u32, u64)> {
        let px = self.validate_frame_dims(width, height, budget)?;
        let max_dim = self.limits.max_texture_dimension_2d;
        if width > max_dim || height > max_dim {
            return Err(ImgError::unsupported(
                format!(
                    "display texture dimensions {width}x{height} exceed adapter max_texture_dimension_2d ({max_dim})"
                ),
                None,
            ));
        }
        let tex_bytes = px
            .checked_mul(format.bytes_per_pixel())
            .ok_or_else(|| ImgError::overflow("gpu_display_tex_bytes", None, None))?;
        let bpr = format.aligned_bytes_per_row(width)?;
        let packed_bytes = u64::from(bpr)
            .checked_mul(u64::from(height))
            .ok_or_else(|| ImgError::overflow("gpu_display_packed_bytes", None, None))?;
        Ok((tex_bytes, bpr, packed_bytes))
    }

    fn alloc_display_texture_on_ledger(
        &self,
        ledger: &Arc<GpuVramLedger>,
        dims: (u32, u32),
        format: GpuDisplayFormat,
        color_space: GpuDisplayColorSpace,
        tex_bytes: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuTextureHandle> {
        ledger.record_alloc(tex_bytes, budget)?;
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("libimg-display-texture"),
            size: wgpu::Extent3d {
                width: dims.0,
                height: dims.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: format.to_wgpu_format(),
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        Ok(GpuTextureHandle {
            owner_backend_id: self.backend_id,
            width: dims.0,
            height: dims.1,
            format,
            color_space,
            byte_len: tex_bytes,
            texture: TrackedGpuTexture {
                texture,
                size: tex_bytes,
                ledger: Arc::clone(ledger),
            },
            _device_lease: Arc::clone(&self.device_lease),
        })
    }

    /// Allocate a reusable, sampleable 2D [`GpuTextureHandle`] (`TEXTURE_BINDING
    /// | COPY_DST | COPY_SRC`) for repeated [`Self::export_display_into_texture`]
    /// updates under `budget`.
    pub fn create_display_texture(
        &self,
        width: u32,
        height: u32,
        format: GpuDisplayFormat,
        color_space: GpuDisplayColorSpace,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuTextureHandle> {
        budget.validate()?;
        let eff = self.effective_budget(budget);
        let (tex_bytes, _, _) = self.validate_display_dims(width, height, format, &eff)?;
        let ledger = GpuVramLedger::new();
        self.alloc_display_texture_on_ledger(
            &ledger,
            (width, height),
            format,
            color_space,
            tex_bytes,
            &eff,
        )
    }

    fn export_display_into_inner(
        &self,
        ledger: &Arc<GpuVramLedger>,
        handle: &GpuImageHandle,
        dst: &wgpu::Texture,
        opts: GpuDisplayExportOptions,
        layout: (u32, u64),
        budget: &ResourceBudget,
    ) -> ImgResult<GpuStageTelemetry> {
        let (bpr, packed_bytes) = layout;
        let (w, h) = handle.dims();
        let max_st = self.max_storage_buffer_bytes();
        if packed_bytes > max_st {
            return Err(ImgError::unsupported(
                format!(
                    "display export packed buffer ({packed_bytes} B) exceeds adapter max storage buffer ({max_st} B)"
                ),
                None,
            ));
        }
        let words_per_row = bpr / 4;
        let _ = self.display_export_pipeline();
        let _guard = handle.lock_gpu_read();
        let t_up = Instant::now();
        let packed = self.alloc_buffer(
            ledger,
            "libimg-display-packed",
            packed_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            BufAllocOpts::STORAGE,
            budget,
        )?;
        let grid = self.dispatch_2d_chunks_for_wg(w, h, self.pointwise_wg);
        let chunks =
            self.upload_chunk_uniforms(ledger, "libimg-display-u", &grid, budget, |ox, oy| {
                encode_display_export_uniform((w, h), words_per_row, opts, ox, oy)
            })?;
        let t_upload_ns = elapsed_ns_nonzero(t_up.elapsed());

        let t_sh = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-display-export"),
            });
        let mut ts = TimestampCursor::none();
        self.dispatch_unary_chunks(
            &mut encoder,
            ledger,
            (self.display_export_pipeline(), "libimg-display-export-pass"),
            (&handle.buffer.buffer, &packed.buffer),
            &chunks,
            &mut ts,
        );
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &packed.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: dst,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        self.poll_wait()?;
        let t_shader_ns = elapsed_ns_nonzero(t_sh.elapsed());
        drop(chunks);
        drop(packed);

        Ok(GpuStageTelemetry {
            t_upload_ns,
            t_shader_ns,
            t_gpu_ns: None,
            t_readback_ns: 0,
            used_timestamp_query: false,
            used_zero_copy: false,
            memory_architecture: self.memory_architecture(),
            transfer: ledger.snapshot(),
        })
    }

    /// Export a GPU-resident `RgbaF32` [`GpuImageHandle`] into a newly allocated
    /// [`GpuTextureHandle`] (`Bgra8UnormSrgb` or `Rgba16Float`, sRGB or Display
    /// P3/HDR) in one GPU submission with zero CPU readback (`readback_count == 0`).
    ///
    /// Returned `telemetry.transfer.vram_live_bytes` equals `tex.byte_len()`
    /// (all transient packing/uniform buffers are destroyed before return).
    pub fn export_display_texture(
        &self,
        handle: &GpuImageHandle,
        opts: GpuDisplayExportOptions,
        budget: &ResourceBudget,
    ) -> ImgResult<(GpuTextureHandle, GpuStageTelemetry)> {
        self.check_handle_owner(handle)?;
        if handle.format != GpuImageFormat::RgbaF32 {
            return Err(ImgError::malformed(
                "export_display_texture requires an RgbaF32 GpuImageHandle",
                None,
            ));
        }
        opts.validate()?;
        budget.validate()?;
        let eff = self.effective_budget(budget);
        let (w, h) = handle.dims();
        let (tex_bytes, bpr, packed_bytes) = self.validate_display_dims(w, h, opts.format, &eff)?;
        let u_bytes = chunk_uniform_bytes_2d_for_wg(
            w,
            h,
            self.limits.max_compute_workgroups_per_dimension,
            self.pointwise_wg,
            DISPLAY_EXPORT_UNIFORM_BYTES,
        )?;
        let peak = handle
            .byte_len
            .checked_add(tex_bytes)
            .and_then(|v| v.checked_add(packed_bytes))
            .and_then(|v| v.checked_add(u_bytes))
            .ok_or_else(|| ImgError::overflow("gpu_display_export_peak", None, None))?;
        eff.check_alloc_bytes(peak)?;
        if peak > eff.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                eff.max_total_bytes,
                peak,
            ));
        }

        let max_st = self.max_storage_buffer_bytes();
        if packed_bytes > max_st {
            return Err(ImgError::unsupported(
                format!(
                    "display export packed buffer ({packed_bytes} B) exceeds adapter max storage buffer ({max_st} B)"
                ),
                None,
            ));
        }

        let ledger = GpuVramLedger::new();
        let src_res = LedgerReservation::acquire(&ledger, handle.byte_len, &eff)?;
        let tex = self.alloc_display_texture_on_ledger(
            &ledger,
            (w, h),
            opts.format,
            opts.color_space,
            tex_bytes,
            &eff,
        )?;
        let mut telemetry = self.export_display_into_inner(
            &ledger,
            handle,
            tex.texture(),
            opts,
            (bpr, packed_bytes),
            &eff,
        )?;
        drop(src_res);
        telemetry.transfer = ledger.snapshot();
        Ok((tex, telemetry))
    }

    /// Export a GPU-resident `RgbaF32` [`GpuImageHandle`] directly into a
    /// caller-owned single-layer 2D `wgpu::Texture` (`depth_or_array_layers == 1`,
    /// writing mip level `0`, such as a swapchain/surface texture or reusable
    /// [`GpuTextureHandle::texture`]) created on this backend's device, with
    /// zero CPU readback (`readback_count == 0`).
    pub fn export_display_into_texture(
        &self,
        handle: &GpuImageHandle,
        dst: &wgpu::Texture,
        opts: GpuDisplayExportOptions,
        budget: &ResourceBudget,
    ) -> ImgResult<GpuStageTelemetry> {
        self.check_handle_owner(handle)?;
        if handle.format != GpuImageFormat::RgbaF32 {
            return Err(ImgError::malformed(
                "export_display_into_texture requires an RgbaF32 GpuImageHandle",
                None,
            ));
        }
        opts.validate()?;
        budget.validate()?;
        let eff = self.effective_budget(budget);
        let (w, h) = handle.dims();
        let (tex_bytes, bpr, packed_bytes) = self.validate_display_dims(w, h, opts.format, &eff)?;
        if dst.dimension() != wgpu::TextureDimension::D2 {
            return Err(ImgError::malformed(
                format!(
                    "display export destination texture must be 2D, got {:?}",
                    dst.dimension()
                ),
                None,
            ));
        }
        if dst.sample_count() != 1 {
            return Err(ImgError::malformed(
                format!(
                    "display export destination texture must have sample_count == 1, got {}",
                    dst.sample_count()
                ),
                None,
            ));
        }
        let expected_fmt = opts.format.to_wgpu_format();
        if dst.format() != expected_fmt {
            return Err(ImgError::malformed(
                format!(
                    "display export destination format {:?} does not match expected {expected_fmt:?}",
                    dst.format()
                ),
                None,
            ));
        }
        let sz = dst.size();
        if sz.width != w || sz.height != h {
            return Err(ImgError::malformed(
                format!(
                    "display export destination size {}x{} does not match handle {w}x{h}",
                    sz.width, sz.height
                ),
                None,
            ));
        }
        if sz.depth_or_array_layers != 1 {
            return Err(ImgError::malformed(
                format!(
                    "display export destination texture must have depth_or_array_layers == 1, got {}",
                    sz.depth_or_array_layers
                ),
                None,
            ));
        }
        if !dst.usage().contains(wgpu::TextureUsages::COPY_DST) {
            return Err(ImgError::malformed(
                "display export destination texture is missing TextureUsages::COPY_DST",
                None,
            ));
        }
        let u_bytes = chunk_uniform_bytes_2d_for_wg(
            w,
            h,
            self.limits.max_compute_workgroups_per_dimension,
            self.pointwise_wg,
            DISPLAY_EXPORT_UNIFORM_BYTES,
        )?;
        let peak = handle
            .byte_len
            .checked_add(tex_bytes)
            .and_then(|v| v.checked_add(packed_bytes))
            .and_then(|v| v.checked_add(u_bytes))
            .ok_or_else(|| ImgError::overflow("gpu_display_export_peak", None, None))?;
        eff.check_alloc_bytes(peak)?;
        if peak > eff.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                eff.max_total_bytes,
                peak,
            ));
        }

        let ledger = GpuVramLedger::new();
        let src_res = LedgerReservation::acquire(&ledger, handle.byte_len, &eff)?;
        let dst_res = LedgerReservation::acquire(&ledger, tex_bytes, &eff)?;
        let mut telemetry =
            self.export_display_into_inner(&ledger, handle, dst, opts, (bpr, packed_bytes), &eff)?;
        drop(dst_res);
        drop(src_res);
        telemetry.transfer = ledger.snapshot();
        Ok(telemetry)
    }

    /// Read back a [`GpuTextureHandle`] into tightly packed `width * height * bpp`
    /// host bytes (stripping 256-byte GPU row-alignment padding) under `budget`.
    pub fn readback_display_texture(
        &self,
        tex: &GpuTextureHandle,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        if tex.owner_backend_id != self.backend_id {
            return Err(ImgError::unsupported(
                "GpuTextureHandle was created on a different WgpuBackend device",
                None,
            ));
        }
        budget.validate()?;
        let eff = self.effective_budget(budget);
        let (tex_bytes, bpr, packed_bytes) =
            self.validate_display_dims(tex.width, tex.height, tex.format, &eff)?;
        let peak = tex_bytes
            .checked_add(packed_bytes)
            .ok_or_else(|| ImgError::overflow("gpu_display_readback_peak", None, None))?;
        eff.check_alloc_bytes(peak)?;
        let packed_len = usize::try_from(packed_bytes).map_err(|_| {
            ImgError::overflow("gpu_display_readback_len", Some(packed_bytes), None)
        })?;
        let tight_len = usize::try_from(tex_bytes)
            .map_err(|_| ImgError::overflow("gpu_display_tight_len", Some(tex_bytes), None))?;

        let ledger = GpuVramLedger::new();
        let _tex_res = LedgerReservation::acquire(&ledger, tex_bytes, &eff)?;
        let rb = self.alloc_buffer(
            &ledger,
            "libimg-display-rb",
            packed_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            BufAllocOpts::HOST_OR_UNIFORM,
            &eff,
        )?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libimg-display-readback"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &rb.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(tex.height),
                },
            },
            wgpu::Extent3d {
                width: tex.width,
                height: tex.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let row_bytes = (tex.width as usize) * (tex.format.bytes_per_pixel() as usize);
        let stride = bpr as usize;
        self.map_read_with(&ledger, &rb.buffer, packed_bytes, packed_len, |mapped| {
            let mut out = Vec::new();
            out.try_reserve_exact(tight_len).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, eff.max_live_bytes, tex_bytes)
            })?;
            for y in 0..(tex.height as usize) {
                let start = y * stride;
                out.extend_from_slice(&mapped[start..start + row_bytes]);
            }
            Ok(out)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_display_texture_prechecks_max_storage_buffer() {
        let Ok(mut gpu) = WgpuBackend::new() else {
            return;
        };
        let budget = ResourceBudget::default();
        let px = vec![[0.2f32, 0.4, 0.6, 1.0]; 16];
        let (handle, _) = gpu.upload_rgba_f32(4, 4, &px, &budget).unwrap();
        // 4x4 RgbaF32 frame is 256 B, while 256 B-aligned packed BGRA8 is 1024 B.
        gpu.limits.max_storage_buffer_binding_size = 512;
        let err = gpu
            .export_display_texture(&handle, GpuDisplayExportOptions::default(), &budget)
            .unwrap_err();
        assert!(
            matches!(err, ImgError::UnsupportedFeature { .. }),
            "expected UnsupportedFeature, got {err:?}"
        );
    }
}
