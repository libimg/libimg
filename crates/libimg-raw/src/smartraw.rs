//! Clean-room, pure-image SmartRAW ISP stages for `libimg-raw`.
//!
//! All stages are strictly opt-in via [`SmartRawOptions`] on
//! [`crate::DevelopParams`] so default RAW/DNG development remains bit-exact
//! and retains the streaming Bayer fast path. No catalog, document, or UI
//! abstractions live here — only bounded pixel-domain image transforms:
//!
//! - **Highlight reconstruction** ([`HighlightRecoveryMode`],
//!   [`recover_highlights_rgba_f32`]): neutral clip, neighbor-guided
//!   color-ratio, and LCH-guided clipped-channel recovery in white-balanced
//!   linear camera RGB using calibrated per-channel WB clip thresholds to
//!   eliminate pink/magenta casts.
//! - **CFA-aware raw denoise** ([`RawDenoiseParams`],
//!   [`denoise_cfa_plane`], [`denoise_chroma_rgba_f32`]): pre-demosaic
//!   same-channel impulse (hot/dead pixel) rejection, Bayer `Gr`/`Gb` green
//!   equilibration, same-channel edge-preserving luma smoothing, and
//!   post-demosaic luma-guided opponent chroma denoising.
//! - **Scene-referred tone mapping** ([`RawToneMap`]): delegates directly to
//!   [`libimg_ops::tonemap`] (global `Reinhard`/`Aces`/`AgX`/`Filmic` or
//!   `O(N)` guided-filter local tone mapping).

use libimg_core::{CfaPattern, ImgError, ImgResult, ResourceBudget};
use libimg_ops::tonemap::{
    LocalToneMapParams, ToneMapParams, apply_local_tone_map_rgba_f32, apply_tone_map_rgba_f32,
};
use serde::{Deserialize, Serialize};

use crate::dcp::{DngCameraProfile, LensCorrectionProfile};
use crate::dng_opcodes::OpcodePolicy;
use crate::unpack::{XTransPattern, bayer_channel_at, try_alloc_vec_filled, validate_cfa_pattern};

const fn default_true() -> bool {
    true
}

const fn default_hl_threshold() -> f32 {
    0.99
}

const fn default_one() -> f32 {
    1.0
}

/// Clipped-channel highlight reconstruction algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HighlightRecoveryMode {
    /// Disabled (default; preserves unrecovered WB-linear highlights).
    #[default]
    None,
    /// Clamp every WB-linear channel to the lowest clipped channel threshold
    /// (`min_c(wb_gains[c] * threshold)`), yielding neutral highlights without cast.
    Clip,
    /// Reconstruct clipped channel(s) from unclipped channels using ratios
    /// gathered from nearby fully-unclipped pixels (falling back to neutral WB
    /// ratio `1.0` when no unclipped neighbor exists).
    ColorRatio,
    /// Reconstruct clipped luminance via color-ratio estimation while smoothly
    /// attenuating opponent LCH chroma toward neutral as saturation rises.
    Lch,
}

/// Parameters controlling clipped-channel highlight reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HighlightRecoveryParams {
    #[serde(default)]
    pub mode: HighlightRecoveryMode,
    /// Normalized pre-WB sensor saturation threshold in `(0.0, 1.0]` (default `0.99`).
    #[serde(default = "default_hl_threshold")]
    pub threshold: f32,
    /// Blend strength in `[0.0, 1.0]` between original (`0.0`) and recovered (`1.0`).
    #[serde(default = "default_one")]
    pub strength: f32,
}

impl Default for HighlightRecoveryParams {
    fn default() -> Self {
        Self {
            mode: HighlightRecoveryMode::None,
            threshold: default_hl_threshold(),
            strength: default_one(),
        }
    }
}

impl HighlightRecoveryParams {
    #[inline]
    pub const fn is_off(&self) -> bool {
        matches!(self.mode, HighlightRecoveryMode::None) || self.strength == 0.0
    }

    pub fn validate(&self) -> ImgResult<()> {
        if !self.threshold.is_finite() || self.threshold <= 0.0 || self.threshold > 1.0 {
            return Err(ImgError::malformed(
                "highlight_recovery threshold must be finite and in (0.0, 1.0]",
                None,
            ));
        }
        if !self.strength.is_finite() || !(0.0..=1.0).contains(&self.strength) {
            return Err(ImgError::malformed(
                "highlight_recovery strength must be finite and in [0.0, 1.0]",
                None,
            ));
        }
        Ok(())
    }
}

/// Parameters for CFA-aware pre-demosaic and luma-preserving chroma denoising.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawDenoiseParams {
    /// Same-channel impulse (hot/dead pixel) rejection threshold in `[0.0, 1.0]`
    /// (`0.0` = disabled). When `> 0.0`, isolated outliers outside the neighbor
    /// `[min, max]` band with `|v - median| > threshold * (median + 0.05)` are
    /// replaced with the same-channel median.
    #[serde(default)]
    pub impulse_threshold: f32,
    /// Bayer `Gr`/`Gb` green-equilibration relative threshold in `[0.0, 1.0]`
    /// (`0.0` = disabled). Ignored on non-Bayer (X-Trans) mosaics.
    #[serde(default)]
    pub green_equilibration: f32,
    /// Pre-demosaic same-channel edge-preserving smoothing strength in `[0.0, 1.0]`
    /// (`0.0` = disabled).
    #[serde(default)]
    pub luma_strength: f32,
    /// Post-demosaic luma-guided opponent chroma denoise strength in `[0.0, 1.0]`
    /// (`0.0` = disabled). Preserves Rec.709 luminance.
    #[serde(default)]
    pub chroma_strength: f32,
}

impl RawDenoiseParams {
    #[inline]
    pub const fn has_cfa_stage(&self) -> bool {
        self.impulse_threshold > 0.0 || self.green_equilibration > 0.0 || self.luma_strength > 0.0
    }

    #[inline]
    pub const fn is_off(&self) -> bool {
        !self.has_cfa_stage() && self.chroma_strength == 0.0
    }

    pub fn validate(&self) -> ImgResult<()> {
        for (name, v) in [
            ("impulse_threshold", self.impulse_threshold),
            ("green_equilibration", self.green_equilibration),
            ("luma_strength", self.luma_strength),
            ("chroma_strength", self.chroma_strength),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("raw denoise {name} must be finite and in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        Ok(())
    }
}

/// Scene-referred tone-mapping stage selection for [`SmartRawOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum RawToneMap {
    /// Global pointwise tone mapping (ACES, AgX, Reinhard, Filmic).
    Global(ToneMapParams),
    /// Edge-aware guided-filter local tone mapping followed by a global curve.
    Local(LocalToneMapParams),
}

impl RawToneMap {
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Global(p) => p.validate(),
            Self::Local(p) => p.validate(),
        }
    }

    /// Apply this tone-mapping stage in place to a `width × height` linear sRGB RGBA `f32` buffer.
    pub fn apply_rgba_f32(
        &self,
        width: u32,
        height: u32,
        pixels: &mut [[f32; 4]],
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        match *self {
            Self::Global(p) => apply_tone_map_rgba_f32(width, height, pixels, p),
            Self::Local(p) => apply_local_tone_map_rgba_f32(width, height, pixels, p, budget),
        }
    }
}

/// Opt-in SmartRAW ISP, DNG opcode, DCP, and LCP configuration attached to
/// [`crate::DevelopParams`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmartRawOptions {
    /// Automatically apply DNG `OpcodeList1/2/3` in
    /// [`crate::decode_and_develop_dng`] when present in the DNG IFDs (default `true`).
    #[serde(default = "default_true")]
    pub apply_opcodes: bool,
    /// Policy for optional/unknown/preview DNG opcodes.
    #[serde(default)]
    pub opcode_policy: OpcodePolicy,
    /// When `true` and `dcp_profile` is `None`, use the DNG container's embedded
    /// dual-illuminant [`DngCameraProfile`] (default `false` to preserve
    /// bit-exact `ColorMatrix1` baseline output).
    #[serde(default)]
    pub use_embedded_dcp: bool,
    /// When `true`, apply the DNG/DCP `ProfileToneCurve` (`50940`) when present
    /// (default `false` to preserve bit-exact baseline output).
    #[serde(default)]
    pub apply_profile_tone_curve: bool,
    /// When `true`, crop developed DNG output to `DefaultCropOrigin`/`DefaultCropSize`
    /// (`50719`/`50720`) after demosaicing when present (default `false`).
    #[serde(default)]
    pub apply_default_crop: bool,
    /// When `true`, refine per-phase/per-channel black levels from DNG `MaskedAreas`
    /// (`50830`) optical-black strips when present and strictly below `white_level`
    /// (default `false`).
    #[serde(default)]
    pub refine_black_from_masked_areas: bool,
    /// Explicit dual-illuminant DNG/DCP camera color profile override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dcp_profile: Option<Box<DngCameraProfile>>,
    /// Optional pure-image lens correction profile (distortion, vignette, TCA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_profile: Option<Box<LensCorrectionProfile>>,
    /// Clipped-channel highlight reconstruction settings (off by default).
    #[serde(default)]
    pub highlight_recovery: HighlightRecoveryParams,
    /// CFA-aware impulse/green-equilibration/luma and chroma denoise (off by default).
    #[serde(default)]
    pub denoise: RawDenoiseParams,
    /// Optional scene-referred global or local tone-mapping stage (off by default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone_map: Option<RawToneMap>,
}

impl Default for SmartRawOptions {
    fn default() -> Self {
        Self {
            apply_opcodes: true,
            opcode_policy: OpcodePolicy::default(),
            use_embedded_dcp: false,
            apply_profile_tone_curve: false,
            apply_default_crop: false,
            refine_black_from_masked_areas: false,
            dcp_profile: None,
            lens_profile: None,
            highlight_recovery: HighlightRecoveryParams::default(),
            denoise: RawDenoiseParams::default(),
            tone_map: None,
        }
    }
}

impl SmartRawOptions {
    /// Return `true` when equal to [`SmartRawOptions::default()`].
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Return `true` when no SmartRAW ISP, DCP, LCP, or tone-map stage is active
    /// (allowing the streaming Bayer fast path when opcodes are absent/identity).
    #[inline]
    pub fn is_isp_noop(&self) -> bool {
        self.dcp_profile.is_none()
            && self
                .lens_profile
                .as_deref()
                .is_none_or(LensCorrectionProfile::is_identity)
            && self.highlight_recovery.is_off()
            && self.denoise.is_off()
            && self.tone_map.is_none()
    }

    /// Validate all nested SmartRAW parameters, profiles, and tone-map options.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some(dcp) = &self.dcp_profile {
            dcp.validate()?;
        }
        if let Some(lcp) = &self.lens_profile {
            lcp.validate()?;
        }
        self.highlight_recovery.validate()?;
        self.denoise.validate()?;
        if let Some(tm) = &self.tone_map {
            tm.validate()?;
        }
        Ok(())
    }
}

/// Reconstruct clipped highlight channels in place on a demosaiced,
/// white-balanced linear camera `[R, G, B, A]` `f32` image.
///
/// `wb_gains` are the per-channel white-balance multipliers applied to `[0, 1]`
/// sensor-normalized samples, so channel `c` is treated as saturated when
/// `px[c] >= wb_gains[c] * params.threshold`.
pub fn recover_highlights_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    wb_gains: [f32; 3],
    params: HighlightRecoveryParams,
) -> ImgResult<()> {
    params.validate()?;
    for (i, &g) in wb_gains.iter().enumerate() {
        if !g.is_finite() || g <= 0.0 {
            return Err(ImgError::malformed(
                format!("highlight_recovery wb_gains[{i}] must be finite and > 0"),
                None,
            ));
        }
    }
    let expected = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| ImgError::overflow("highlight_recovery_pixels", None, None))?;
    if width == 0 || height == 0 || pixels.len() as u64 != expected {
        return Err(ImgError::malformed_bounds(
            "highlight_recovery RGBA f32 slice length mismatch",
            None,
            expected,
            pixels.len() as u64,
        ));
    }
    if params.is_off() {
        return Ok(());
    }

    let clip = [
        wb_gains[0] * params.threshold,
        wb_gains[1] * params.threshold,
        wb_gains[2] * params.threshold,
    ];
    let min_clip = clip[0].min(clip[1]).min(clip[2]);
    let max_clip = clip[0].max(clip[1]).max(clip[2]);
    let strength = params.strength;
    let inv_s = 1.0 - strength;
    let w = width as usize;
    let h = height as usize;

    if params.mode == HighlightRecoveryMode::Clip {
        for px in pixels.iter_mut() {
            let orig = [px[0].max(0.0), px[1].max(0.0), px[2].max(0.0)];
            if orig[0] >= min_clip || orig[1] >= min_clip || orig[2] >= min_clip {
                for (c, &o) in orig.iter().enumerate() {
                    let rec = o.min(min_clip);
                    px[c] = if strength >= 1.0 || !o.is_finite() {
                        rec
                    } else {
                        o * inv_s + rec * strength
                    };
                }
            }
        }
        return Ok(());
    }

    // Only fully-unclipped neighbors (`n[c] < clip[c]` for all `c`) are sampled,
    // and reconstructed clipped pixels stay `>= clip[c]` on their clipped channel,
    // so in-place iteration is strictly order-independent with zero extra memory.
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let raw = pixels[idx];
            let orig = [
                sanitize_nonneg(raw[0]),
                sanitize_nonneg(raw[1]),
                sanitize_nonneg(raw[2]),
            ];
            let is_clip = [orig[0] >= clip[0], orig[1] >= clip[1], orig[2] >= clip[2]];
            let n_clip =
                usize::from(is_clip[0]) + usize::from(is_clip[1]) + usize::from(is_clip[2]);
            if n_clip == 0 {
                continue;
            }

            let ratio_rec = if n_clip == 3 {
                let white = max_clip.max(orig[0]).max(orig[1]).max(orig[2]);
                [white, white, white]
            } else {
                estimate_color_ratio(pixels, w, h, (x, y), orig, clip, is_clip)
            };

            let rec = match params.mode {
                HighlightRecoveryMode::ColorRatio => ratio_rec,
                HighlightRecoveryMode::Lch => {
                    let l_rec = rec709_luma(ratio_rec);
                    let cr = ratio_rec[0] - l_rec;
                    let cb = ratio_rec[2] - l_rec;
                    let chroma = (cr * cr + cb * cb).sqrt();
                    if chroma <= 1.0e-9 || n_clip == 3 {
                        [l_rec, l_rec, l_rec]
                    } else {
                        let span = (max_clip - min_clip).max(1.0e-4);
                        let sat_frac = ((l_rec - min_clip) / span).clamp(0.0, 1.0);
                        let chan_factor = ((3 - n_clip) as f32) / 3.0;
                        let fade = (1.0 - 0.85 * sat_frac) * chan_factor;
                        // Preserve hue angle `H = atan2(cb, cr)` while scaling chroma `C`.
                        let r = (l_rec + cr * fade).max(0.0);
                        let b = (l_rec + cb * fade).max(0.0);
                        let g = ((l_rec - 0.2126 * r - 0.0722 * b) / 0.7152).max(0.0);
                        // Keep at least one clipped channel >= clip so later neighbors ignore it.
                        [
                            if is_clip[0] { r.max(clip[0]) } else { r },
                            if is_clip[1] { g.max(clip[1]) } else { g },
                            if is_clip[2] { b.max(clip[2]) } else { b },
                        ]
                    }
                }
                HighlightRecoveryMode::None | HighlightRecoveryMode::Clip => orig,
            };

            let blend = |c: usize| {
                let v = orig[c] * inv_s + rec[c] * strength;
                if is_clip[c] { v.max(clip[c]) } else { v }
            };
            pixels[idx] = [blend(0), blend(1), blend(2), raw[3]];
        }
    }
    Ok(())
}

fn estimate_color_ratio(
    pixels: &[[f32; 4]],
    w: usize,
    h: usize,
    pos: (usize, usize),
    orig: [f32; 3],
    clip: [f32; 3],
    is_clip: [bool; 3],
) -> [f32; 3] {
    let (x, y) = pos;
    let y0 = y.saturating_sub(2);
    let y1 = (y + 3).min(h);
    let x0 = x.saturating_sub(2);
    let x1 = (x + 3).min(w);

    // Accumulate luminance-weighted unclipped neighbor RGB to infer local color ratio.
    let mut sum = [0.0f32; 3];
    let mut weight_sum = 0.0f32;
    for ny in y0..y1 {
        let row = &pixels[ny * w..ny * w + w];
        for np in &row[x0..x1] {
            let nr = np[0];
            let ng = np[1];
            let nb = np[2];
            if nr.is_finite()
                && ng.is_finite()
                && nb.is_finite()
                && nr > 1.0e-4
                && ng > 1.0e-4
                && nb > 1.0e-4
                && nr < clip[0]
                && ng < clip[1]
                && nb < clip[2]
            {
                let wt = rec709_luma([nr, ng, nb]);
                sum[0] += nr * wt;
                sum[1] += ng * wt;
                sum[2] += nb * wt;
                weight_sum += wt;
            }
        }
    }

    let mut max_unclipped = 0.0f32;
    let mut unclip_sum = 0.0f32;
    let mut unclip_cnt = 0.0f32;
    for c in 0..3 {
        if !is_clip[c] {
            max_unclipped = max_unclipped.max(orig[c]);
            unclip_sum += orig[c];
            unclip_cnt += 1.0;
        }
    }
    let unclip_mean = if unclip_cnt > 0.0 {
        unclip_sum / unclip_cnt
    } else {
        0.0
    };

    let mut out = orig;
    for c in 0..3 {
        if !is_clip[c] {
            continue;
        }
        let est = if weight_sum > 1.0e-6 {
            let mut acc = 0.0f32;
            let mut cnt = 0.0f32;
            for u in 0..3 {
                if !is_clip[u] && sum[u] > 1.0e-6 {
                    let ratio = (sum[c] / sum[u]).clamp(0.25, 4.0);
                    acc += orig[u] * ratio;
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 { acc / cnt } else { unclip_mean }
        } else {
            unclip_mean
        };
        let cap = (max_unclipped * 2.0).max(clip[c]);
        out[c] = est.clamp(clip[c], cap);
    }
    out
}

/// Apply pre-demosaic CFA-aware impulse rejection, Bayer green equilibration,
/// and edge-preserving same-channel luma smoothing in place on a normalized
/// single-plane CFA `f32` buffer.
pub fn denoise_cfa_plane(
    width: u32,
    height: u32,
    pattern: CfaPattern,
    xtrans: Option<&XTransPattern>,
    plane: &mut [f32],
    params: RawDenoiseParams,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    params.validate()?;
    validate_cfa_pattern(pattern)?;
    let px_u64 = budget.check_dimensions(width, height)?;
    if plane.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "CFA denoise plane length mismatch",
            None,
            px_u64,
            plane.len() as u64,
        ));
    }
    if !params.has_cfa_stage() {
        return Ok(());
    }

    let live = px_u64
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("cfa_denoise_live_bytes", Some(px_u64), Some(8)))?;
    budget.check_alloc_bytes(live)?;
    let mut scratch = try_alloc_vec_filled(plane.len(), 0.0f32, budget)?;
    let w = width as usize;
    let h = height as usize;

    let resolved_xtrans = if pattern == CfaPattern::XTrans6x6 {
        Some(xtrans.unwrap_or(&XTransPattern::STANDARD))
    } else {
        xtrans
    };
    let ch_at = |x: usize, y: usize| -> usize {
        if let Some(xp) = resolved_xtrans {
            xp.channel_at(x as u32, y as u32).rgb_index()
        } else {
            bayer_channel_at(pattern, x as u32, y as u32).map_or(1, |c| c.rgb_index())
        }
    };

    if params.impulse_threshold > 0.0 {
        let mut nbrs = [0.0f32; 24];
        for y in 0..h {
            let y0 = y.saturating_sub(2);
            let y1 = (y + 3).min(h);
            for x in 0..w {
                let x0 = x.saturating_sub(2);
                let x1 = (x + 3).min(w);
                let v = plane[y * w + x];
                let ch = ch_at(x, y);
                let mut n = 0usize;
                for ny in y0..y1 {
                    for nx in x0..x1 {
                        if (nx != x || ny != y) && ch_at(nx, ny) == ch {
                            nbrs[n] = plane[ny * w + nx];
                            n += 1;
                        }
                    }
                }
                if n >= 2 {
                    insertion_sort_f32(&mut nbrs[..n]);
                    let med = if n.is_multiple_of(2) {
                        0.5 * (nbrs[n / 2 - 1] + nbrs[n / 2])
                    } else {
                        nbrs[n / 2]
                    };
                    let outside = v < nbrs[0] || v > nbrs[n - 1];
                    let thresh = params.impulse_threshold * (med.max(0.0) + 0.05);
                    scratch[y * w + x] = if outside && (v - med).abs() > thresh {
                        med
                    } else {
                        v
                    };
                } else {
                    scratch[y * w + x] = v;
                }
            }
        }
        plane.copy_from_slice(&scratch);
    }

    if params.green_equilibration > 0.0 && pattern != CfaPattern::XTrans6x6 {
        let eq = params.green_equilibration;
        for y in 0..h {
            for x in 0..w {
                let v = plane[y * w + x];
                if ch_at(x, y) != 1 {
                    scratch[y * w + x] = v;
                    continue;
                }
                let mut sum = 0.0f32;
                let mut cnt = 0u32;
                for (dy, dx) in [(-1isize, -1isize), (-1, 1), (1, -1), (1, 1)] {
                    let ny = y as isize + dy;
                    let nx = x as isize + dx;
                    if ny >= 0 && ny < h as isize && nx >= 0 && nx < w as isize {
                        sum += plane[(ny as usize) * w + (nx as usize)];
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let g_diag = sum / (cnt as f32);
                    let diff = (v - g_diag).abs();
                    let mid = 0.5 * (v + g_diag);
                    let thresh = eq * (mid.max(0.0) + 0.01);
                    if diff < thresh && thresh > 0.0 {
                        let w_blend = 1.0 - diff / thresh;
                        scratch[y * w + x] = v + w_blend * (mid - v);
                    } else {
                        scratch[y * w + x] = v;
                    }
                } else {
                    scratch[y * w + x] = v;
                }
            }
        }
        plane.copy_from_slice(&scratch);
    }

    if params.luma_strength > 0.0 {
        let sigma_r = (params.luma_strength * 0.15).max(1.0e-4);
        let inv_2sr2 = 0.5 / (sigma_r * sigma_r);
        for y in 0..h {
            let y0 = y.saturating_sub(2);
            let y1 = (y + 3).min(h);
            for x in 0..w {
                let x0 = x.saturating_sub(2);
                let x1 = (x + 3).min(w);
                let v = plane[y * w + x];
                let ch = ch_at(x, y);
                let mut acc = v;
                let mut wsum = 1.0f32;
                for ny in y0..y1 {
                    let dy = (ny as isize - y as isize) as f32;
                    for nx in x0..x1 {
                        if (nx == x && ny == y) || ch_at(nx, ny) != ch {
                            continue;
                        }
                        let dx = (nx as isize - x as isize) as f32;
                        let nv = plane[ny * w + nx];
                        let dv = nv - v;
                        let wt = (-0.125 * (dx * dx + dy * dy) - dv * dv * inv_2sr2).exp();
                        acc += nv * wt;
                        wsum += wt;
                    }
                }
                scratch[y * w + x] = acc / wsum;
            }
        }
        plane.copy_from_slice(&scratch);
    }

    Ok(())
}

/// Apply post-demosaic 5×5 luma-guided opponent chroma denoising in place on a
/// linear RGB `[R, G, B, A]` `f32` image, preserving Rec.709 luminance and alpha.
pub fn denoise_chroma_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut [[f32; 4]],
    strength: f32,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err(ImgError::malformed(
            "chroma denoise strength must be finite and in [0.0, 1.0]",
            None,
        ));
    }
    let px_u64 = budget.check_dimensions(width, height)?;
    if pixels.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "chroma denoise RGBA f32 slice length mismatch",
            None,
            px_u64,
            pixels.len() as u64,
        ));
    }
    if strength == 0.0 {
        return Ok(());
    }

    // Store `[Y, Cr, Cb]` (12 B/px) alongside caller's 16 B/px RGBA buffer.
    let live = px_u64
        .checked_mul(28)
        .ok_or_else(|| ImgError::overflow("chroma_denoise_live_bytes", Some(px_u64), Some(28)))?;
    budget.check_alloc_bytes(live)?;
    let mut ycc = try_alloc_vec_filled(pixels.len(), [0.0f32; 3], budget)?;
    for (dst, px) in ycc.iter_mut().zip(pixels.iter()) {
        let y = rec709_luma([px[0], px[1], px[2]]);
        *dst = [y, px[0] - y, px[2] - y];
    }

    let w = width as usize;
    let h = height as usize;
    let sigma_y = (0.04 + 0.16 * strength).max(1.0e-4);
    let sigma_c = (0.05 + 0.35 * strength).max(1.0e-4);
    let inv_2sy2 = 0.5 / (sigma_y * sigma_y);
    let inv_2sc2 = 0.5 / (sigma_c * sigma_c);
    let inv_s = 1.0 - strength;

    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 3).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 3).min(w);
            let idx = y * w + x;
            let [yc, crc, cbc] = ycc[idx];
            let mut cr_acc = crc;
            let mut cb_acc = cbc;
            let mut wsum = 1.0f32;
            for ny in y0..y1 {
                let dy = (ny as isize - y as isize) as f32;
                let row = &ycc[ny * w..ny * w + w];
                for (nx, &[yn, crn, cbn]) in row.iter().enumerate().take(x1).skip(x0) {
                    if nx == x && ny == y {
                        continue;
                    }
                    let dx = (nx as isize - x as isize) as f32;
                    let d_y = yn - yc;
                    let d_cr = crn - crc;
                    let d_cb = cbn - cbc;
                    let wt = (-0.125 * (dx * dx + dy * dy)
                        - d_y * d_y * inv_2sy2
                        - (d_cr * d_cr + d_cb * d_cb) * inv_2sc2)
                        .exp();
                    cr_acc += crn * wt;
                    cb_acc += cbn * wt;
                    wsum += wt;
                }
            }
            let cr_f = crc * inv_s + (cr_acc / wsum) * strength;
            let cb_f = cbc * inv_s + (cb_acc / wsum) * strength;
            let r = yc + cr_f;
            let b = yc + cb_f;
            let g = (yc - 0.2126 * r - 0.0722 * b) / 0.7152;
            pixels[idx] = [r, g, b, pixels[idx][3]];
        }
    }
    Ok(())
}

#[inline]
fn insertion_sort_f32(slice: &mut [f32]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1].total_cmp(&key).is_gt() {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}

#[inline]
fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

#[inline]
fn rec709_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}
