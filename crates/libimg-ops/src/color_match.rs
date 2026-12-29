//! Clean-room, pure-safe, `ResourceBudget`-bounded camera color-profile
//! matching primitives (non-`wasm32`).
//!
//! Covers:
//! - **Colorimetry & CIEDE2000:** CIE 1976 `L*a*b*` conversions, exact
//!   Sharma, Wu & Dalal (2005) [`delta_e_2000_lab`] / [`delta_e_2000_rgb`], and
//!   [`evaluate_color_match`] / [`evaluate_color_match_rgba_f32`] reporting
//!   `mean`/`p95`/`max` `ΔE2000`, JSON-safe `psnr_db`, highlight-clipping
//!   fractions, and [`TonalEnvelopeDelta`].
//! - **Chart reference & extraction:** Built-in 24-patch ColorChecker Classic
//!   (post-Nov 2014, CIE D50 / 2°) [`COLORCHECKER_CLASSIC_24`] and
//!   [`sample_chart_patches`] supporting axis-aligned grids and
//!   projective-homography 4-corner quads with trimmed-mean/median sampling and
//!   per-patch clipping/degeneracy rejection.
//! - **Stage 1 (`T1`) matrix math:** White-point-preserving, ridge-regularized
//!   `3×3` `ForwardMatrix` solver ([`fit_sensor_matrix`]) mapping
//!   white-balanced linear camera RGB to CIE XYZ D50.
//! - **Stage 2 (scene-adaptive edit):** [`measure_headroom_rgba_f32`], paired
//!   [`EditDelta`] fitting (reusing [`crate::look`]), and smooth `C1`
//!   monotonic [`HighlightCompression`] with [`AdaptiveApplyMode`].
//! - **Stage 3 (optical character):** Radial optical [`VignetteStage`] and
//!   thresholded linear-light highlight bloom / [`HalationStage`]
//!   ([`apply_vignette_rgba_f32`], [`apply_halation_rgba_f32`]).
//! - **Stage 4 (`T2` global color & tone grade):** Monotonic PAVA
//!   [`ToneCurve1D`] and coarse-to-fine 3D Laplacian / identity-regularized
//!   residual [`CubeLut`] fitting ([`fit_look_from_patches`],
//!   [`fit_look_from_pairs`]) plus [`apply_look_stages_rgba_f32`],
//!   [`apply_style_stages_rgba_f32`], and [`FittedLook::bake_combined_lut`].
//! - **Stage 5 (local contrast & acutance):** Edge-preserving `OKLab`-`L`
//!   Gaussian self-guided [`ClarityStage`] and thresholded unsharp/soften
//!   [`SharpenStage`] ([`apply_clarity_rgba_f32`], [`apply_sharpen_rgba_f32`]).
//! - **Stage 6 (film grain / texture):** Deterministic luminance-keyed,
//!   spatially correlated [`GrainStage`] ([`apply_grain_rgba_f32`]), bundled
//!   with Stages 3 & 5 in [`SpatialStages`] and estimated from aligned pairs via
//!   [`fit_look_from_pairs`], [`fit_spatial_stages_from_pair`], and
//!   [`fit_detail_stages_from_pair`].

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::check_rgba_slice;
use crate::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use crate::icc::{ClutInterpolation, color_math, tetra_weights_3d};
use crate::look::{
    CreativeLutRef, EditDelta, LOOK_QUANTILE_COUNT, LookProfile, QUANTILE_PROBS, TonalEnvelope,
    apply_delta_pixel, extract_look_profile_from_refs, linear_srgb_to_oklab,
    look_profile_from_rgb_samples, oklab_to_linear_srgb, sorted_quantile, tonal_from_percentiles,
    wb_gains,
};
use crate::lut::{CubeLut, LutApplyOptions, LutColorSpace, MAX_CUBE_1D_SIZE, MIN_CUBE_LUT_SIZE};
use crate::spatial::{
    BorderMode, MAX_STACK_TAPS, convolve_h_row_safe, convolve_v_row_safe, gaussian_kernel_1d,
    resolve_border_coord,
};

/// ICC / DNG standard CIE D50 white point (`Y = 1.0`).
pub const CIE_D50_XYZ: [f64; 3] = color_math::D50_XYZ;
/// IEC 61966-2-1 / CIE D65 white point (`x = 0.3127, y = 0.3290, Y = 1.0`).
pub const CIE_D65_XYZ: [f64; 3] = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];

/// Row count of a standard 24-patch ColorChecker Classic chart.
pub const COLORCHECKER_CLASSIC_ROWS: usize = 4;
/// Column count of a standard 24-patch ColorChecker Classic chart.
pub const COLORCHECKER_CLASSIC_COLS: usize = 6;
/// Maximum chart rows or columns accepted by [`sample_chart_patches`].
pub const MAX_CHART_GRID_DIM: usize = 64;
/// Maximum pixel samples retained per patch during [`sample_chart_patches`].
const MAX_PATCH_SAMPLES: usize = 4_096;

/// Minimum 3D LUT axis size accepted by [`LookFitOptions`].
pub const MIN_FIT_LUT_SIZE: usize = 17;
/// Maximum 3D LUT axis size accepted by [`LookFitOptions`].
pub const MAX_FIT_LUT_SIZE: usize = 65;
/// Default 3D LUT axis size used by [`LookFitOptions`].
pub const DEFAULT_FIT_LUT_SIZE: usize = 33;
/// Minimum knot count for a fitted [`ToneCurve1D`].
pub const MIN_TONE_CURVE_KNOTS: usize = 9;
/// Maximum knot count for a fitted [`ToneCurve1D`].
pub const MAX_TONE_CURVE_KNOTS: usize = 257;
/// Maximum total paired samples retained across all frames during look fitting.
pub const MAX_TOTAL_FIT_SAMPLES: usize = 524_288;

const MAX_HEADROOM_SAMPLES: usize = 65_536;
const MAX_LOOK_PROFILE_SAMPLES: usize = 4_096;
const MAX_LINEAR_SRC: f32 = 64.0;
const MAX_APPLY_LINEAR: f32 = 1_024.0;
const DEFAULT_CLIP_THRESHOLD: f32 = 0.995;

/// Maximum Gaussian `sigma` (in pixels) accepted for
/// [`HalationStage::bloom_radius`] and [`HalationStage::halation_radius`].
/// Note that [`gaussian_kernel_1d`] clamps the kernel half-width to `1..=64`.
pub const MAX_HALATION_RADIUS: f32 = 64.0;
/// Maximum linear-light highlight threshold accepted for
/// [`HalationStage::threshold`].
pub const MAX_HALATION_THRESHOLD: f32 = 64.0;
/// Maximum Gaussian `sigma` (in pixels) accepted for [`ClarityStage::radius`].
/// Note that [`gaussian_kernel_1d`] clamps the kernel half-width to `1..=64`.
pub const MAX_CLARITY_RADIUS: f32 = 64.0;
/// Maximum edge-preserving variance regularization accepted for
/// [`ClarityStage::edge_eps`].
pub const MAX_CLARITY_EDGE_EPS: f32 = 16.0;
/// Maximum Gaussian `sigma` (in pixels) accepted for [`SharpenStage::radius`].
pub const MAX_SHARPEN_RADIUS: f32 = 16.0;

const MAX_VIGNETTE_GAIN: f64 = 5.0;
const VIGNETTE_PROXY_MAX_EDGE: usize = 128;
const SPATIAL_FIT_MAX_EDGE: usize = 256;
const GRAIN_BLOCK_SIZE: usize = 8;
const GRAIN_BLOCK_MARGIN: usize = 2;
const MAX_GRAIN_BLOCKS: usize = 1_024;
const MIN_GRAIN_STRENGTH: f64 = 0.005;

const LAB_EPSILON: f64 = 216.0 / 24_389.0;
const LAB_KAPPA: f64 = 24_389.0 / 27.0;
const LAB_DELTA: f64 = 6.0 / 29.0;

// Exact IEC 61966-2-1 sRGB -> XYZ D65 and Bradford-adapted sRGB -> XYZ D50
// derived at compile time from primaries (0.64,0.33), (0.30,0.60), (0.15,0.06),
// D65 (0.3127,0.3290), ICC D50 [0.9642, 1.0, 0.8249], and ICC.1 Annex E Bradford.
const fn const_inv3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let inv_det = 1.0 / (m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02);
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]
}

const fn const_mv3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

const fn const_mm3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    let mut r = 0;
    while r < 3 {
        let mut c = 0;
        while c < 3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            c += 1;
        }
        r += 1;
    }
    out
}

const fn derive_srgb_to_xyz_d65_const() -> [[f64; 3]; 3] {
    let r = [0.64 / 0.33, 1.0, (1.0 - 0.64 - 0.33) / 0.33];
    let g = [0.30 / 0.60, 1.0, (1.0 - 0.30 - 0.60) / 0.60];
    let b = [0.15 / 0.06, 1.0, (1.0 - 0.15 - 0.06) / 0.06];
    let p = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    let s = const_mv3(const_inv3(p), CIE_D65_XYZ);
    [
        [r[0] * s[0], g[0] * s[1], b[0] * s[2]],
        [r[1] * s[0], g[1] * s[1], b[1] * s[2]],
        [r[2] * s[0], g[2] * s[1], b[2] * s[2]],
    ]
}

const fn derive_srgb_to_xyz_d50_const() -> [[f64; 3]; 3] {
    let bfd = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let sc = const_mv3(bfd, CIE_D65_XYZ);
    let dc = const_mv3(bfd, CIE_D50_XYZ);
    let diag = [
        [dc[0] / sc[0], 0.0, 0.0],
        [0.0, dc[1] / sc[1], 0.0],
        [0.0, 0.0, dc[2] / sc[2]],
    ];
    let cat = const_mm3(const_inv3(bfd), const_mm3(diag, bfd));
    const_mm3(cat, SRGB_TO_XYZ_D65)
}

const SRGB_TO_XYZ_D65: [[f64; 3]; 3] = derive_srgb_to_xyz_d65_const();
const SRGB_TO_XYZ_D50: [[f64; 3]; 3] = derive_srgb_to_xyz_d50_const();

const fn lab_f_inv_const(t: f64) -> f64 {
    if t > LAB_DELTA {
        t * t * t
    } else {
        (116.0 * t - 16.0) / LAB_KAPPA
    }
}

const fn lab_to_xyz_d50_const(lab: [f64; 3]) -> [f64; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let yr = if lab[0] > LAB_KAPPA * LAB_EPSILON {
        fy * fy * fy
    } else {
        lab[0] / LAB_KAPPA
    };
    [
        lab_f_inv_const(fx) * CIE_D50_XYZ[0],
        yr * CIE_D50_XYZ[1],
        lab_f_inv_const(fz) * CIE_D50_XYZ[2],
    ]
}

fn try_alloc_cap<T>(count: usize, budget: &ResourceBudget) -> ImgResult<Vec<T>> {
    let bytes = (count as u64)
        .checked_mul(core::mem::size_of::<T>() as u64)
        .ok_or_else(|| ImgError::overflow("color_match_alloc_bytes", Some(count as u64), None))?;
    budget.check_alloc_bytes(bytes)?;
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
    })?;
    Ok(v)
}

pub(crate) fn try_alloc_filled<T: Clone>(
    count: usize,
    val: T,
    budget: &ResourceBudget,
) -> ImgResult<Vec<T>> {
    let mut v = try_alloc_cap(count, budget)?;
    v.resize(count, val);
    Ok(v)
}

#[inline]
fn sanitize_nonneg_f64(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn sanitize_nonneg_f32(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn rec709_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn safe_hypot(a: f64, b: f64) -> f64 {
    let ax = a.abs();
    let bx = b.abs();
    let hi = ax.max(bx);
    if hi == 0.0 {
        return 0.0;
    }
    let r = ax.min(bx) / hi;
    hi * (1.0 + r * r).sqrt()
}

#[inline]
fn srgb_to_linear_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        0.0
    } else if x <= 0.040_45 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        0.0
    } else if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn encode_rgb(rgb: [f32; 3], cs: LutColorSpace) -> [f32; 3] {
    match cs {
        LutColorSpace::LinearSrgb => rgb,
        LutColorSpace::Srgb => [
            linear_to_srgb_channel(rgb[0]),
            linear_to_srgb_channel(rgb[1]),
            linear_to_srgb_channel(rgb[2]),
        ],
    }
}

#[inline]
fn decode_rgb(rgb: [f32; 3], cs: LutColorSpace) -> [f32; 3] {
    match cs {
        LutColorSpace::LinearSrgb => rgb,
        LutColorSpace::Srgb => [
            srgb_to_linear_channel(rgb[0]),
            srgb_to_linear_channel(rgb[1]),
            srgb_to_linear_channel(rgb[2]),
        ],
    }
}

fn sorted_quantile_f64(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(sorted.len() - 1);
    let t = pos - (i0 as f64);
    sorted[i0] * (1.0 - t) + sorted[i1] * t
}

// ============================================================================
// Colorimetry & CIEDE2000 (Sharma, Wu & Dalal 2005)
// ============================================================================

#[inline]
fn lab_f(t: f64) -> f64 {
    if t > LAB_EPSILON {
        t.cbrt()
    } else {
        (LAB_KAPPA * t + 16.0) / 116.0
    }
}

/// Convert CIE XYZ to CIE 1976 `L*a*b*` relative to `white_xyz`.
///
/// Negative and non-finite XYZ components are clamped to `0.0`; non-positive or
/// non-finite white-point components return `[0.0; 3]`.
#[inline]
pub fn xyz_to_lab(xyz: [f64; 3], white_xyz: [f64; 3]) -> [f64; 3] {
    if white_xyz.iter().any(|&w| !w.is_finite() || w <= 0.0) {
        return [0.0; 3];
    }
    let fx = lab_f(sanitize_nonneg_f64(xyz[0] / white_xyz[0]));
    let fy = lab_f(sanitize_nonneg_f64(xyz[1] / white_xyz[1]));
    let fz = lab_f(sanitize_nonneg_f64(xyz[2] / white_xyz[2]));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Convert CIE 1976 `L*a*b*` to CIE XYZ relative to `white_xyz`.
///
/// Non-finite inputs return `[0.0; 3]`; negative output components clamp to `0.0`.
#[inline]
pub fn lab_to_xyz(lab: [f64; 3], white_xyz: [f64; 3]) -> [f64; 3] {
    if lab.iter().any(|v| !v.is_finite()) || white_xyz.iter().any(|&w| !w.is_finite() || w <= 0.0) {
        return [0.0; 3];
    }
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let yr = if lab[0] > LAB_KAPPA * LAB_EPSILON {
        fy * fy * fy
    } else {
        lab[0] / LAB_KAPPA
    };
    [
        sanitize_nonneg_f64(lab_f_inv_const(fx) * white_xyz[0]),
        sanitize_nonneg_f64(yr * white_xyz[1]),
        sanitize_nonneg_f64(lab_f_inv_const(fz) * white_xyz[2]),
    ]
}

/// Convert linear sRGB (D65) to CIE XYZ (D65) using IEC 61966-2-1 primaries.
#[inline]
pub fn linear_srgb_to_xyz_d65(rgb: [f64; 3]) -> [f64; 3] {
    color_math::mul_mat3_vec(&SRGB_TO_XYZ_D65, rgb)
}

/// Convert linear sRGB (D65) to Bradford-adapted CIE XYZ (ICC D50).
#[inline]
pub fn linear_srgb_to_xyz_d50(rgb: [f64; 3]) -> [f64; 3] {
    color_math::mul_mat3_vec(&SRGB_TO_XYZ_D50, rgb)
}

/// Convert linear sRGB (D65) to CIE 1976 `L*a*b*` (D65).
#[inline]
pub fn linear_srgb_to_lab_d65(rgb: [f32; 3]) -> [f64; 3] {
    let lin = [
        sanitize_nonneg_f64(f64::from(rgb[0])),
        sanitize_nonneg_f64(f64::from(rgb[1])),
        sanitize_nonneg_f64(f64::from(rgb[2])),
    ];
    xyz_to_lab(linear_srgb_to_xyz_d65(lin), CIE_D65_XYZ)
}

/// Convert IEC 61966-2-1 encoded sRGB to CIE 1976 `L*a*b*` (D65).
#[inline]
pub fn srgb_to_lab_d65(rgb: [f32; 3]) -> [f64; 3] {
    let lin = [
        srgb_to_linear_f64(f64::from(rgb[0])),
        srgb_to_linear_f64(f64::from(rgb[1])),
        srgb_to_linear_f64(f64::from(rgb[2])),
    ];
    xyz_to_lab(linear_srgb_to_xyz_d65(lin), CIE_D65_XYZ)
}

#[inline]
fn chroma_pow7_ratio(c: f64) -> f64 {
    if c <= 0.0 {
        return 0.0;
    }
    let r = c / 25.0;
    if r > 1.0e10 {
        return 1.0;
    }
    let r2 = r * r;
    let r4 = r2 * r2;
    let r7 = r4 * r2 * r;
    (r7 / (r7 + 1.0)).sqrt()
}

#[inline]
fn hue_angle_deg(ap: f64, b: f64) -> f64 {
    if ap == 0.0 && b == 0.0 {
        return 0.0;
    }
    let deg = b.atan2(ap).to_degrees();
    if deg < 0.0 { deg + 360.0 } else { deg }
}

/// Compute the exact CIEDE2000 color difference (`ΔE00`, `k_L = k_C = k_H = 1`)
/// between two CIE 1976 `L*a*b*` coordinates following Sharma, Wu & Dalal
/// (2005), *Color Research & Application* 30(1):21–30, Equations (1)–(22).
///
/// Non-finite input components are sanitized to `0.0` and extreme finite
/// outputs clamp to `f64::MAX` so the return value is always finite and `>= 0`.
pub fn delta_e_2000_lab(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
    let (l1, a1, b1) = (fin(lab1[0]), fin(lab1[1]), fin(lab1[2]));
    let (l2, a2, b2) = (fin(lab2[0]), fin(lab2[1]), fin(lab2[2]));

    let c1 = safe_hypot(a1, b1);
    let c2 = safe_hypot(a2, b2);
    let c_bar = 0.5 * c1 + 0.5 * c2;
    let g = 0.5 * (1.0 - chroma_pow7_ratio(c_bar));

    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = safe_hypot(a1p, b1);
    let c2p = safe_hypot(a2p, b2);
    if !c1p.is_finite() || !c2p.is_finite() {
        return f64::MAX;
    }

    let h1p = hue_angle_deg(a1p, b1);
    let h2p = hue_angle_deg(a2p, b2);

    let dl_p = l2 - l1;
    let dc_p = c2p - c1p;
    let zero_chroma = c1p == 0.0 || c2p == 0.0;
    let dh_p = if zero_chroma {
        0.0
    } else {
        let diff = h2p - h1p;
        if diff.abs() <= 180.0 {
            diff
        } else if diff > 180.0 {
            diff - 360.0
        } else {
            diff + 360.0
        }
    };
    let d_big_h_p = 2.0 * (c1p.sqrt() * c2p.sqrt()) * (0.5 * dh_p).to_radians().sin();

    let l_bar_p = 0.5 * l1 + 0.5 * l2;
    let c_bar_p = 0.5 * c1p + 0.5 * c2p;
    let h_sum = h1p + h2p;
    let h_bar_p = if zero_chroma {
        h_sum
    } else if (h1p - h2p).abs() <= 180.0 {
        0.5 * h_sum
    } else if h_sum < 360.0 {
        0.5 * (h_sum + 360.0)
    } else {
        0.5 * (h_sum - 360.0)
    };

    let t = 1.0 - 0.17 * (h_bar_p - 30.0).to_radians().cos()
        + 0.24 * (2.0 * h_bar_p).to_radians().cos()
        + 0.32 * (3.0 * h_bar_p + 6.0).to_radians().cos()
        - 0.20 * (4.0 * h_bar_p - 63.0).to_radians().cos();
    let d_theta_arg = (h_bar_p - 275.0) / 25.0;
    let d_theta = 30.0 * (-(d_theta_arg * d_theta_arg)).exp();
    let r_c = 2.0 * chroma_pow7_ratio(c_bar_p);

    let l50 = (l_bar_p - 50.0).abs();
    let s_l = if l50 > 1.0e150 {
        1.0 + 0.015 * l50
    } else {
        let l50_sq = l50 * l50;
        1.0 + (0.015 * l50_sq) / (20.0 + l50_sq).sqrt()
    };
    let s_c = 1.0 + 0.045 * c_bar_p;
    let s_h = 1.0 + 0.015 * c_bar_p * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;

    let tl = dl_p / s_l;
    let tc = dc_p / s_c;
    let th = d_big_h_p / s_h;
    let sq = tl * tl + tc * tc + th * th + r_t * tc * th;
    if !sq.is_finite() {
        f64::MAX
    } else {
        sq.max(0.0).sqrt()
    }
}

/// Compute CIEDE2000 (D65 `L*a*b*`) between two RGB triplets in `color_space`.
#[inline]
pub fn delta_e_2000_rgb(rgb1: [f32; 3], rgb2: [f32; 3], color_space: LutColorSpace) -> f64 {
    match color_space {
        LutColorSpace::LinearSrgb => {
            delta_e_2000_lab(linear_srgb_to_lab_d65(rgb1), linear_srgb_to_lab_d65(rgb2))
        }
        LutColorSpace::Srgb => delta_e_2000_lab(srgb_to_lab_d65(rgb1), srgb_to_lab_d65(rgb2)),
    }
}

/// Options controlling [`evaluate_color_match`] and [`evaluate_color_match_rgba_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorMatchOptions {
    /// Encoding of the input `predicted` and `target` RGB samples.
    #[serde(default)]
    pub color_space: LutColorSpace,
    /// When `true`, store per-valid-sample `ΔE2000` residuals in the report.
    #[serde(default)]
    pub include_residuals: bool,
    /// Linear sRGB max-channel threshold at or above which a sample is counted
    /// as highlight-clipped (default `0.995`, valid `(0.0, 64.0]`).
    pub clip_threshold: f32,
}

impl Default for ColorMatchOptions {
    fn default() -> Self {
        Self {
            color_space: LutColorSpace::LinearSrgb,
            include_residuals: false,
            clip_threshold: DEFAULT_CLIP_THRESHOLD,
        }
    }
}

impl ColorMatchOptions {
    /// Validate option bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.clip_threshold.is_finite()
            || self.clip_threshold <= 0.0
            || self.clip_threshold > MAX_LINEAR_SRC
        {
            return Err(ImgError::malformed(
                "ColorMatchOptions.clip_threshold must be finite in (0, 64]",
                None,
            ));
        }
        Ok(())
    }
}

/// Comparison between predicted and target `OKLab` [`TonalEnvelope`]s.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TonalEnvelopeDelta {
    /// `predicted.percentiles[i] - target.percentiles[i]`.
    pub percentile_delta: [f32; LOOK_QUANTILE_COUNT],
    /// Unweighted RMS `OKLab` lightness difference across the 9 quantiles.
    pub rms_l_delta: f32,
    /// `predicted.midtone_slope - target.midtone_slope`.
    pub midtone_slope_delta: f32,
    /// `predicted.black_point - target.black_point`.
    pub black_point_delta: f32,
    /// `predicted.highlight_headroom - target.highlight_headroom`.
    pub highlight_headroom_delta: f32,
    /// Predicted `OKLab` tonal envelope.
    pub predicted: TonalEnvelope,
    /// Target `OKLab` tonal envelope.
    pub target: TonalEnvelope,
}

/// Holdout color-accuracy, PSNR, clipping, and tonal-envelope report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorMatchReport {
    /// Number of valid (all-finite) paired samples evaluated.
    pub sample_count: usize,
    /// Number of skipped pairs containing at least one non-finite component.
    pub skipped_non_finite: usize,
    /// Mean CIEDE2000 (D65 `L*a*b*`) across valid pairs.
    pub mean_de2000: f64,
    /// 95th-percentile CIEDE2000 across valid pairs.
    pub p95_de2000: f64,
    /// Maximum CIEDE2000 across valid pairs.
    pub max_de2000: f64,
    /// Peak signal-to-noise ratio (dB, peak `1.0`) measured in `[0, 1]`-clamped
    /// IEC 61966-2-1 sRGB; `None` when MSE is identically `0.0` (JSON-safe).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psnr_db: Option<f64>,
    /// Fraction of valid predicted samples with linear `max(R, G, B) >= clip_threshold`.
    pub predicted_clip_fraction: f64,
    /// Fraction of valid target samples with linear `max(R, G, B) >= clip_threshold`.
    pub target_clip_fraction: f64,
    /// 99th-percentile linear sRGB `max(R, G, B)` of predicted samples.
    pub predicted_highlight_p99: f32,
    /// 99th-percentile linear sRGB `max(R, G, B)` of target samples.
    pub target_highlight_p99: f32,
    /// Optional per-valid-sample `ΔE2000` residuals in input order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residuals: Option<Vec<f64>>,
    /// `OKLab` tonal-envelope comparison (`predicted` vs `target`).
    pub tonal_delta: TonalEnvelopeDelta,
}

fn evaluate_color_match_iter<I>(
    len: usize,
    pairs: I,
    opts: ColorMatchOptions,
    budget: &ResourceBudget,
) -> ImgResult<ColorMatchReport>
where
    I: Iterator<Item = ([f32; 3], [f32; 3])>,
{
    budget.validate()?;
    opts.validate()?;
    if len == 0 {
        return Err(ImgError::malformed(
            "evaluate_color_match requires at least one sample pair",
            None,
        ));
    }
    let q_stride = len.div_ceil(MAX_HEADROOM_SAMPLES).max(1);
    let q_cap = len.div_ceil(q_stride);
    let de_bytes = (len as u64)
        .checked_mul(if opts.include_residuals { 16 } else { 8 })
        .ok_or_else(|| ImgError::overflow("color_match_eval_bytes", Some(len as u64), None))?;
    // 4 f32 quantile buffers: pred_l, tgt_l, pred_peak, tgt_peak.
    let q_bytes = (q_cap as u64)
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("color_match_eval_q_bytes", Some(q_cap as u64), None))?;
    let total_bytes = de_bytes
        .checked_add(q_bytes)
        .ok_or_else(|| ImgError::overflow("color_match_eval_total", None, None))?;
    budget.check_alloc_bytes(total_bytes)?;

    let mut de_vals = try_alloc_cap::<f64>(len, budget)?;
    let mut pred_l = try_alloc_cap::<f32>(q_cap, budget)?;
    let mut tgt_l = try_alloc_cap::<f32>(q_cap, budget)?;
    let mut pred_pk = try_alloc_cap::<f32>(q_cap, budget)?;
    let mut tgt_pk = try_alloc_cap::<f32>(q_cap, budget)?;

    let mut sum_de = 0.0f64;
    let mut max_de = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut pred_clip = 0u64;
    let mut tgt_clip = 0u64;
    let mut skipped = 0usize;
    let mut valid = 0usize;

    for (p, t) in pairs {
        if p.iter().any(|v| !v.is_finite()) || t.iter().any(|v| !v.is_finite()) {
            skipped += 1;
            continue;
        }
        let (p_lin, t_lin, p_srgb, t_srgb) = match opts.color_space {
            LutColorSpace::LinearSrgb => {
                let pl = [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)];
                let tl = [t[0].max(0.0), t[1].max(0.0), t[2].max(0.0)];
                let ps = [
                    linear_to_srgb_f64(f64::from(pl[0])).clamp(0.0, 1.0),
                    linear_to_srgb_f64(f64::from(pl[1])).clamp(0.0, 1.0),
                    linear_to_srgb_f64(f64::from(pl[2])).clamp(0.0, 1.0),
                ];
                let ts = [
                    linear_to_srgb_f64(f64::from(tl[0])).clamp(0.0, 1.0),
                    linear_to_srgb_f64(f64::from(tl[1])).clamp(0.0, 1.0),
                    linear_to_srgb_f64(f64::from(tl[2])).clamp(0.0, 1.0),
                ];
                (pl, tl, ps, ts)
            }
            LutColorSpace::Srgb => {
                let ps = [
                    f64::from(p[0]).clamp(0.0, 1.0),
                    f64::from(p[1]).clamp(0.0, 1.0),
                    f64::from(p[2]).clamp(0.0, 1.0),
                ];
                let ts = [
                    f64::from(t[0]).clamp(0.0, 1.0),
                    f64::from(t[1]).clamp(0.0, 1.0),
                    f64::from(t[2]).clamp(0.0, 1.0),
                ];
                let pl = [
                    srgb_to_linear_f64(f64::from(p[0])).min(f64::from(f32::MAX)) as f32,
                    srgb_to_linear_f64(f64::from(p[1])).min(f64::from(f32::MAX)) as f32,
                    srgb_to_linear_f64(f64::from(p[2])).min(f64::from(f32::MAX)) as f32,
                ];
                let tl = [
                    srgb_to_linear_f64(f64::from(t[0])).min(f64::from(f32::MAX)) as f32,
                    srgb_to_linear_f64(f64::from(t[1])).min(f64::from(f32::MAX)) as f32,
                    srgb_to_linear_f64(f64::from(t[2])).min(f64::from(f32::MAX)) as f32,
                ];
                (pl, tl, ps, ts)
            }
        };

        let de = delta_e_2000_rgb(p, t, opts.color_space);
        de_vals.push(de);
        sum_de += de;
        if de > max_de {
            max_de = de;
        }
        for c in 0..3 {
            let d = p_srgb[c] - t_srgb[c];
            sum_sq += d * d;
        }
        let pp = p_lin[0].max(p_lin[1]).max(p_lin[2]);
        let tp = t_lin[0].max(t_lin[1]).max(t_lin[2]);
        if pp >= opts.clip_threshold {
            pred_clip += 1;
        }
        if tp >= opts.clip_threshold {
            tgt_clip += 1;
        }
        if valid.is_multiple_of(q_stride) {
            pred_l.push(
                linear_srgb_to_oklab([
                    p_lin[0].min(MAX_LINEAR_SRC),
                    p_lin[1].min(MAX_LINEAR_SRC),
                    p_lin[2].min(MAX_LINEAR_SRC),
                ])[0],
            );
            tgt_l.push(
                linear_srgb_to_oklab([
                    t_lin[0].min(MAX_LINEAR_SRC),
                    t_lin[1].min(MAX_LINEAR_SRC),
                    t_lin[2].min(MAX_LINEAR_SRC),
                ])[0],
            );
            pred_pk.push(pp);
            tgt_pk.push(tp);
        }
        valid += 1;
    }

    if valid == 0 {
        return Err(ImgError::malformed(
            "evaluate_color_match found zero valid finite sample pairs",
            None,
        ));
    }

    let residuals = if opts.include_residuals {
        let mut copy = try_alloc_cap::<f64>(de_vals.len(), budget)?;
        copy.extend_from_slice(&de_vals);
        Some(copy)
    } else {
        None
    };

    de_vals.sort_unstable_by(f64::total_cmp);
    pred_l.sort_unstable_by(f32::total_cmp);
    tgt_l.sort_unstable_by(f32::total_cmp);
    pred_pk.sort_unstable_by(f32::total_cmp);
    tgt_pk.sort_unstable_by(f32::total_cmp);

    let mut pp_q = [0.0f32; LOOK_QUANTILE_COUNT];
    let mut tp_q = [0.0f32; LOOK_QUANTILE_COUNT];
    let mut dq = [0.0f32; LOOK_QUANTILE_COUNT];
    let mut dq_sq = 0.0f64;
    for i in 0..LOOK_QUANTILE_COUNT {
        pp_q[i] = sorted_quantile(&pred_l, QUANTILE_PROBS[i]);
        tp_q[i] = sorted_quantile(&tgt_l, QUANTILE_PROBS[i]);
        dq[i] = pp_q[i] - tp_q[i];
        dq_sq += f64::from(dq[i]) * f64::from(dq[i]);
    }
    let pred_env = tonal_from_percentiles(pp_q);
    let tgt_env = tonal_from_percentiles(tp_q);

    let denom = valid as f64;
    let mse = sum_sq / (denom * 3.0);
    let psnr_db = if mse == 0.0 {
        None
    } else if !mse.is_finite() {
        Some(0.0)
    } else {
        Some(10.0 * (1.0 / mse).log10())
    };
    let mean_de = if sum_de.is_finite() {
        sum_de / denom
    } else {
        f64::MAX
    };

    Ok(ColorMatchReport {
        sample_count: valid,
        skipped_non_finite: skipped,
        mean_de2000: mean_de,
        p95_de2000: sorted_quantile_f64(&de_vals, 0.95),
        max_de2000: max_de,
        psnr_db,
        predicted_clip_fraction: (pred_clip as f64) / denom,
        target_clip_fraction: (tgt_clip as f64) / denom,
        predicted_highlight_p99: sorted_quantile(&pred_pk, 0.99),
        target_highlight_p99: sorted_quantile(&tgt_pk, 0.99),
        residuals,
        tonal_delta: TonalEnvelopeDelta {
            percentile_delta: dq,
            rms_l_delta: (dq_sq / (LOOK_QUANTILE_COUNT as f64)).sqrt() as f32,
            midtone_slope_delta: pred_env.midtone_slope - tgt_env.midtone_slope,
            black_point_delta: pred_env.black_point - tgt_env.black_point,
            highlight_headroom_delta: pred_env.highlight_headroom - tgt_env.highlight_headroom,
            predicted: pred_env,
            target: tgt_env,
        },
    })
}

/// Evaluate CIEDE2000, PSNR, clipping, and tonal-envelope accuracy between
/// paired RGB patch slices under `budget`.
pub fn evaluate_color_match(
    predicted: &[[f32; 3]],
    target: &[[f32; 3]],
    opts: ColorMatchOptions,
    budget: &ResourceBudget,
) -> ImgResult<ColorMatchReport> {
    if predicted.len() != target.len() {
        return Err(ImgError::malformed_bounds(
            "evaluate_color_match predicted and target lengths differ",
            None,
            target.len() as u64,
            predicted.len() as u64,
        ));
    }
    evaluate_color_match_iter(
        predicted.len(),
        predicted.iter().copied().zip(target.iter().copied()),
        opts,
        budget,
    )
}

/// Evaluate CIEDE2000, PSNR, clipping, and tonal-envelope accuracy between two
/// aligned `width × height` `RGBA_F32` images under `budget`.
pub fn evaluate_color_match_rgba_f32(
    width: u32,
    height: u32,
    predicted: &[[f32; 4]],
    target: &[[f32; 4]],
    opts: ColorMatchOptions,
    budget: &ResourceBudget,
) -> ImgResult<ColorMatchReport> {
    budget.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let n = check_rgba_slice(width, height, predicted.len(), "evaluate_color_match pred")?;
    let _ = check_rgba_slice(width, height, target.len(), "evaluate_color_match target")?;
    evaluate_color_match_iter(
        n,
        predicted
            .iter()
            .zip(target.iter())
            .map(|(p, t)| ([p[0], p[1], p[2]], [t[0], t[1], t[2]])),
        opts,
        budget,
    )
}

// ============================================================================
// ColorChecker Classic 24-Patch Reference & Chart Patch Extractor
// ============================================================================

/// Reference colorimetric entry for one ColorChecker Classic patch (D50 / 2°).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorCheckerPatch {
    /// 1-based canonical patch index (`1..=24`, row-major `4 × 6`).
    pub index: u8,
    /// Canonical patch name.
    pub name: &'static str,
    /// Published CIE 1976 `L*a*b*` (CIE D50, 2° standard observer, M0).
    pub lab_d50: [f64; 3],
    /// CIE XYZ relative to [`CIE_D50_XYZ`] (`Y = 1.0`), derived from `lab_d50`.
    pub xyz_d50: [f64; 3],
}

const fn cc_patch(index: u8, name: &'static str, lab_d50: [f64; 3]) -> ColorCheckerPatch {
    ColorCheckerPatch {
        index,
        name,
        lab_d50,
        xyz_d50: lab_to_xyz_d50_const(lab_d50),
    }
}

/// Published 24-patch ColorChecker Classic reference values (X-Rite post-Nov
/// 2014 specification, M0, CIE D50 / 2° observer), ordered row-major across
/// `4` rows × `6` columns (`1` = Dark Skin .. `24` = Black 2).
pub const COLORCHECKER_CLASSIC_24: [ColorCheckerPatch; 24] = [
    cc_patch(1, "Dark Skin", [37.54, 14.37, 14.92]),
    cc_patch(2, "Light Skin", [64.66, 19.27, 17.50]),
    cc_patch(3, "Blue Sky", [49.32, -3.82, -22.54]),
    cc_patch(4, "Foliage", [43.46, -12.74, 22.72]),
    cc_patch(5, "Blue Flower", [54.94, 9.61, -24.79]),
    cc_patch(6, "Bluish Green", [70.48, -32.26, -0.37]),
    cc_patch(7, "Orange", [62.73, 35.83, 56.50]),
    cc_patch(8, "Purplish Blue", [39.43, 10.75, -45.17]),
    cc_patch(9, "Moderate Red", [50.57, 48.64, 16.67]),
    cc_patch(10, "Purple", [30.10, 22.54, -20.87]),
    cc_patch(11, "Yellow Green", [71.77, -24.13, 58.19]),
    cc_patch(12, "Orange Yellow", [71.51, 18.24, 67.37]),
    cc_patch(13, "Blue", [28.37, 15.42, -49.80]),
    cc_patch(14, "Green", [54.38, -39.72, 32.27]),
    cc_patch(15, "Red", [42.43, 51.05, 28.62]),
    cc_patch(16, "Yellow", [81.80, 2.67, 80.41]),
    cc_patch(17, "Magenta", [50.63, 51.28, -14.12]),
    cc_patch(18, "Cyan", [49.57, -29.71, -28.32]),
    cc_patch(19, "White 9.5", [95.19, -1.03, 2.93]),
    cc_patch(20, "Neutral 8", [81.29, -0.57, 0.44]),
    cc_patch(21, "Neutral 6.5", [66.89, -0.75, -0.06]),
    cc_patch(22, "Neutral 5", [50.76, -0.13, 0.14]),
    cc_patch(23, "Neutral 3.5", [35.63, -0.46, -0.48]),
    cc_patch(24, "Black 2", [20.64, 0.07, -0.46]),
];

/// Chart placement in image pixel coordinates (`[0, width] × [0, height]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChartGeometry {
    /// Axis-aligned rectangle spanning `[x, x + width] × [y, y + height]`.
    Grid {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    },
    /// Strictly convex quadrilateral ordered `[top_left, top_right,
    /// bottom_right, bottom_left]`, mapped via a 2D projective homography.
    Corners { corners: [[f32; 2]; 4] },
}

impl ChartGeometry {
    /// Construct an axis-aligned grid covering the entire `width × height` image.
    #[inline]
    pub const fn full_image(width: u32, height: u32) -> Self {
        Self::Grid {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
        }
    }
}

/// Options controlling [`sample_chart_patches`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChartSampleOptions {
    /// Number of patch rows (`1..=MAX_CHART_GRID_DIM`, default `4`).
    pub rows: usize,
    /// Number of patch columns (`1..=MAX_CHART_GRID_DIM`, default `6`).
    pub cols: usize,
    /// Chart bounds in pixel coordinates.
    pub geometry: ChartGeometry,
    /// Fractional inset trimmed from each side of every cell (`[0.0, 0.45]`, default `0.25`).
    pub margin: f32,
    /// Symmetric per-channel trimmed-mean fraction (`[0.0, 0.5]`, default `0.20`;
    /// `0.5` selects the exact median).
    pub trim_fraction: f32,
    /// Lower clipping bound; samples with any channel `< clip_low` count as clipped.
    pub clip_low: f32,
    /// Upper clipping bound; samples with any channel `>= clip_high` count as clipped.
    pub clip_high: f32,
    /// Maximum allowed clipped fraction per patch (`[0.0, 1.0]`, default `0.10`).
    pub max_clipped_fraction: f32,
    /// Minimum valid unclipped pixels required per patch (`>= 1`, default `4`).
    pub min_samples_per_patch: usize,
}

impl ChartSampleOptions {
    /// Construct default 24-patch (`4 × 6`) sampling options for `geometry`.
    pub const fn colorchecker_classic(geometry: ChartGeometry) -> Self {
        Self {
            rows: COLORCHECKER_CLASSIC_ROWS,
            cols: COLORCHECKER_CLASSIC_COLS,
            geometry,
            margin: 0.25,
            trim_fraction: 0.20,
            clip_low: 0.0,
            clip_high: 0.98,
            max_clipped_fraction: 0.10,
            min_samples_per_patch: 4,
        }
    }

    /// Validate grid dimensions, margins, trim fraction, and clipping bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if !(1..=MAX_CHART_GRID_DIM).contains(&self.rows)
            || !(1..=MAX_CHART_GRID_DIM).contains(&self.cols)
        {
            return Err(ImgError::malformed(
                format!("chart rows and cols must lie in 1..={MAX_CHART_GRID_DIM}"),
                None,
            ));
        }
        if !self.margin.is_finite() || !(0.0..=0.45).contains(&self.margin) {
            return Err(ImgError::malformed(
                "ChartSampleOptions.margin must be finite in [0.0, 0.45]",
                None,
            ));
        }
        if !self.trim_fraction.is_finite() || !(0.0..=0.5).contains(&self.trim_fraction) {
            return Err(ImgError::malformed(
                "ChartSampleOptions.trim_fraction must be finite in [0.0, 0.5]",
                None,
            ));
        }
        if !self.clip_low.is_finite()
            || !self.clip_high.is_finite()
            || self.clip_low >= self.clip_high
        {
            return Err(ImgError::malformed(
                "ChartSampleOptions requires finite clip_low < clip_high",
                None,
            ));
        }
        if !self.max_clipped_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.max_clipped_fraction)
        {
            return Err(ImgError::malformed(
                "ChartSampleOptions.max_clipped_fraction must be finite in [0.0, 1.0]",
                None,
            ));
        }
        if self.min_samples_per_patch == 0 || self.min_samples_per_patch > MAX_PATCH_SAMPLES {
            return Err(ImgError::malformed(
                format!(
                    "ChartSampleOptions.min_samples_per_patch must lie in 1..={MAX_PATCH_SAMPLES}"
                ),
                None,
            ));
        }
        Ok(())
    }
}

/// Reason a sampled chart patch was marked invalid by [`sample_chart_patches`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchRejection {
    /// The inset patch region fell completely outside the image bounds.
    OutOfBounds,
    /// Every sampled pixel inside the patch contained a non-finite component.
    NonFinite,
    /// The fraction of clipped samples exceeded `max_clipped_fraction`.
    Clipped,
    /// Fewer than `min_samples_per_patch` valid unclipped samples were found.
    InsufficientSamples,
}

/// One extracted chart patch returned by [`sample_chart_patches`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SampledPatch {
    pub row: usize,
    pub col: usize,
    /// Trimmed-mean (or median) RGB of unclipped samples (`[0.0; 3]` when rejected).
    pub rgb: [f32; 3],
    /// Number of valid unclipped pixels contributing to `rgb`.
    pub sample_count: usize,
    /// Fraction of finite sampled pixels flagged as clipped (`[0.0, 1.0]`).
    pub clipped_fraction: f32,
    /// `None` when valid; otherwise the structured rejection reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection: Option<PatchRejection>,
}

impl SampledPatch {
    /// Return `true` when this patch passed all sampling and clipping checks.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.rejection.is_none()
    }
}

struct QuadHomography {
    fwd: [[f64; 3]; 3],
    inv: [[f64; 3]; 3],
}

impl QuadHomography {
    /// Closed-form unit-square-to-quad projective homography (Heckbert 1989).
    fn from_corners(corners: [[f32; 2]; 4]) -> ImgResult<Self> {
        let mut p = [[0.0f64; 2]; 4];
        for (dst, src) in p.iter_mut().zip(corners.iter()) {
            *dst = [f64::from(src[0]), f64::from(src[1])];
        }
        let fwd = crate::geometry::unit_square_to_quad(p, 1.0, "chart corner")?;
        let inv = color_math::invert_mat3(&fwd)
            .ok_or_else(|| ImgError::malformed("chart corner homography is singular", None))?;
        Ok(Self { fwd, inv })
    }

    #[inline]
    fn project(m: &[[f64; 3]; 3], x: f64, y: f64) -> Option<[f64; 2]> {
        let v = color_math::mul_mat3_vec(m, [x, y, 1.0]);
        if !v[2].is_finite() || v[2] <= 1.0e-9 {
            return None;
        }
        let px = v[0] / v[2];
        let py = v[1] / v[2];
        (px.is_finite() && py.is_finite()).then_some([px, py])
    }
}

fn trimmed_mean_in_place(vals: &mut [f32], trim: f32) -> f32 {
    vals.sort_unstable_by(f32::total_cmp);
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let cut = ((n as f64) * f64::from(trim)).floor() as usize;
    if cut * 2 >= n {
        return if n.is_multiple_of(2) {
            (0.5 * (f64::from(vals[n / 2 - 1]) + f64::from(vals[n / 2]))) as f32
        } else {
            vals[n / 2]
        };
    }
    let slice = &vals[cut..n - cut];
    let mut sum = 0.0f64;
    for &v in slice {
        sum += f64::from(v);
    }
    (sum / (slice.len() as f64)) as f32
}

/// Extract row-major chart patch RGBs from a `width × height` `RGBA_F32` image
/// using trimmed-mean or median sampling under `budget`.
///
/// Degenerate, concave, or completely out-of-bounds chart geometry returns an
/// error. Individual clipped, non-finite, or undersampled patches are returned
/// with [`SampledPatch::rejection`] set so multi-EV sweeps retain valid
/// neighboring patches.
pub fn sample_chart_patches(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    opts: &ChartSampleOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<SampledPatch>> {
    budget.validate()?;
    opts.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let _ = check_rgba_slice(width, height, rgba.len(), "sample_chart_patches")?;

    let w = width as usize;
    let h = height as usize;
    let wf = f64::from(width);
    let hf = f64::from(height);

    let homography = match opts.geometry {
        ChartGeometry::Grid {
            x,
            y,
            width: gw,
            height: gh,
        } => {
            if !x.is_finite() || !y.is_finite() || !gw.is_finite() || !gh.is_finite() {
                return Err(ImgError::malformed(
                    "chart grid geometry must be finite",
                    None,
                ));
            }
            if gw <= 0.0 || gh <= 0.0 || f64::from(gw) * f64::from(gh) < 1.0 {
                return Err(ImgError::malformed(
                    "chart grid width and height must be positive with area >= 1",
                    None,
                ));
            }
            let (x0, y0) = (f64::from(x), f64::from(y));
            if x0 + f64::from(gw) <= 0.0 || y0 + f64::from(gh) <= 0.0 || x0 >= wf || y0 >= hf {
                return Err(ImgError::malformed(
                    "chart grid lies completely outside image bounds",
                    None,
                ));
            }
            None
        }
        ChartGeometry::Corners { corners } => {
            let qh = QuadHomography::from_corners(corners)?;
            let min_x = corners.iter().fold(f64::MAX, |a, c| a.min(f64::from(c[0])));
            let max_x = corners.iter().fold(f64::MIN, |a, c| a.max(f64::from(c[0])));
            let min_y = corners.iter().fold(f64::MAX, |a, c| a.min(f64::from(c[1])));
            let max_y = corners.iter().fold(f64::MIN, |a, c| a.max(f64::from(c[1])));
            if max_x <= 0.0 || max_y <= 0.0 || min_x >= wf || min_y >= hf {
                return Err(ImgError::malformed(
                    "chart corner quad lies completely outside image bounds",
                    None,
                ));
            }
            Some(qh)
        }
    };

    let patch_count = opts.rows * opts.cols;
    let out_bytes = (patch_count as u64) * (core::mem::size_of::<SampledPatch>() as u64);
    let scratch_bytes = (MAX_PATCH_SAMPLES as u64) * 3 * 4;
    budget.check_alloc_bytes(out_bytes.saturating_add(scratch_bytes))?;

    let mut out = try_alloc_cap::<SampledPatch>(patch_count, budget)?;
    let mut rs = try_alloc_cap::<f32>(MAX_PATCH_SAMPLES, budget)?;
    let mut gs = try_alloc_cap::<f32>(MAX_PATCH_SAMPLES, budget)?;
    let mut bs = try_alloc_cap::<f32>(MAX_PATCH_SAMPLES, budget)?;

    let margin = f64::from(opts.margin);
    let inv_cols = 1.0 / (opts.cols as f64);
    let inv_rows = 1.0 / (opts.rows as f64);

    for row in 0..opts.rows {
        let v0 = ((row as f64) + margin) * inv_rows;
        let v1 = ((row as f64) + 1.0 - margin) * inv_rows;
        for col in 0..opts.cols {
            let u0 = ((col as f64) + margin) * inv_cols;
            let u1 = ((col as f64) + 1.0 - margin) * inv_cols;

            let bbox = match (&homography, opts.geometry) {
                (
                    None,
                    ChartGeometry::Grid {
                        x,
                        y,
                        width: gw,
                        height: gh,
                    },
                ) => Some((
                    f64::from(x) + u0 * f64::from(gw),
                    f64::from(x) + u1 * f64::from(gw),
                    f64::from(y) + v0 * f64::from(gh),
                    f64::from(y) + v1 * f64::from(gh),
                )),
                (Some(qh), _) => {
                    let mut bx0 = f64::MAX;
                    let mut bx1 = f64::MIN;
                    let mut by0 = f64::MAX;
                    let mut by1 = f64::MIN;
                    let mut ok = true;
                    for (u, v) in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)] {
                        if let Some(pt) = QuadHomography::project(&qh.fwd, u, v) {
                            bx0 = bx0.min(pt[0]);
                            bx1 = bx1.max(pt[0]);
                            by0 = by0.min(pt[1]);
                            by1 = by1.max(pt[1]);
                        } else {
                            ok = false;
                        }
                    }
                    ok.then_some((bx0, bx1, by0, by1))
                }
                _ => None,
            };

            let reject = |reason: PatchRejection, clipped_fraction: f32| SampledPatch {
                row,
                col,
                rgb: [0.0; 3],
                sample_count: 0,
                clipped_fraction,
                rejection: Some(reason),
            };

            let Some((bx0, bx1, by0, by1)) = bbox else {
                out.push(reject(PatchRejection::OutOfBounds, 0.0));
                continue;
            };
            if bx1 <= 0.0 || by1 <= 0.0 || bx0 >= wf || by0 >= hf {
                out.push(reject(PatchRejection::OutOfBounds, 0.0));
                continue;
            }
            let ix0 = (bx0.floor().max(0.0) as usize).min(w);
            let ix1 = (bx1.ceil().max(0.0).min(wf) as usize).min(w);
            let iy0 = (by0.floor().max(0.0) as usize).min(h);
            let iy1 = (by1.ceil().max(0.0).min(hf) as usize).min(h);
            if ix0 >= ix1 || iy0 >= iy1 {
                out.push(reject(PatchRejection::InsufficientSamples, 0.0));
                continue;
            }

            let bw = ix1 - ix0;
            let bh = iy1 - iy0;
            let area_px = (bw as u64).saturating_mul(bh as u64);
            let mut stride = 1usize;
            if area_px > MAX_PATCH_SAMPLES as u64 {
                stride = (((area_px as f64) / (MAX_PATCH_SAMPLES as f64))
                    .sqrt()
                    .ceil() as usize)
                    .max(1);
                while bw.div_ceil(stride).saturating_mul(bh.div_ceil(stride)) > MAX_PATCH_SAMPLES {
                    stride += 1;
                }
            }

            rs.clear();
            gs.clear();
            bs.clear();
            let mut seen_any = 0usize;
            let mut finite_cnt = 0usize;
            let mut clipped_cnt = 0usize;

            let mut py = iy0;
            while py < iy1 {
                let cy = (py as f64) + 0.5;
                let row_slice = &rgba[py * w..(py + 1) * w];
                let mut px = ix0;
                while px < ix1 {
                    let cx = (px as f64) + 0.5;
                    let inside = match &homography {
                        None => cx >= bx0 && cx <= bx1 && cy >= by0 && cy <= by1,
                        Some(qh) => QuadHomography::project(&qh.inv, cx, cy).is_some_and(|uv| {
                            uv[0] >= u0 && uv[0] <= u1 && uv[1] >= v0 && uv[1] <= v1
                        }),
                    };
                    if inside {
                        seen_any += 1;
                        let p = row_slice[px];
                        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                            finite_cnt += 1;
                            let is_clip = p[0] < opts.clip_low
                                || p[1] < opts.clip_low
                                || p[2] < opts.clip_low
                                || p[0] >= opts.clip_high
                                || p[1] >= opts.clip_high
                                || p[2] >= opts.clip_high;
                            if is_clip {
                                clipped_cnt += 1;
                            } else if rs.len() < MAX_PATCH_SAMPLES {
                                rs.push(p[0]);
                                gs.push(p[1]);
                                bs.push(p[2]);
                            }
                        }
                    }
                    px += stride;
                }
                py += stride;
            }

            if seen_any == 0 {
                out.push(reject(PatchRejection::InsufficientSamples, 0.0));
                continue;
            }
            if finite_cnt == 0 {
                out.push(reject(PatchRejection::NonFinite, 0.0));
                continue;
            }
            let clipped_frac = ((clipped_cnt as f64) / (finite_cnt as f64)) as f32;
            if clipped_frac > opts.max_clipped_fraction {
                out.push(reject(PatchRejection::Clipped, clipped_frac));
                continue;
            }
            if rs.len() < opts.min_samples_per_patch {
                out.push(reject(PatchRejection::InsufficientSamples, clipped_frac));
                continue;
            }

            let rgb = [
                trimmed_mean_in_place(&mut rs, opts.trim_fraction),
                trimmed_mean_in_place(&mut gs, opts.trim_fraction),
                trimmed_mean_in_place(&mut bs, opts.trim_fraction),
            ];
            out.push(SampledPatch {
                row,
                col,
                rgb,
                sample_count: rs.len(),
                clipped_fraction: clipped_frac,
                rejection: None,
            });
        }
    }
    Ok(out)
}

// ============================================================================
// Stage 1 (T1): Ridge-Regularized White-Point-Preserving ForwardMatrix Solver
// ============================================================================

/// One paired linear camera RGB measurement and CIE XYZ D50 reference patch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorPatchPair {
    /// Linear (black-subtracted, pre-WB or WB) camera RGB measurement.
    pub camera_rgb: [f32; 3],
    /// Target CIE XYZ relative to [`CIE_D50_XYZ`] (`Y = 1.0`).
    pub ref_xyz_d50: [f64; 3],
    /// Positive sample weight (default `1.0`).
    pub weight: f32,
}

impl SensorPatchPair {
    /// Construct a unit-weight paired sensor patch.
    #[inline]
    pub const fn new(camera_rgb: [f32; 3], ref_xyz_d50: [f64; 3]) -> Self {
        Self {
            camera_rgb,
            ref_xyz_d50,
            weight: 1.0,
        }
    }
}

/// Options controlling [`fit_sensor_matrix`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorFitOptions {
    /// Dimensionless ridge penalty pulling `ForwardMatrix` toward the
    /// Bradford-adapted sRGB-to-XYZ-D50 prior (`[0.0, 1e6]`, default `1e-4`).
    pub ridge: f64,
    /// Enforce exact DNG white-point preservation `FM * [1, 1, 1] = CIE_D50_XYZ`.
    pub preserve_white_point: bool,
    /// Jointly solve a positive scalar exposure factor aligning the chart
    /// measurement level to `ref_xyz_d50`.
    pub auto_exposure: bool,
    /// Optional upper clipping threshold; patches with any `camera_rgb[c] >= t`
    /// are excluded before fitting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_high: Option<f32>,
}

impl Default for SensorFitOptions {
    fn default() -> Self {
        Self {
            ridge: 1.0e-4,
            preserve_white_point: true,
            auto_exposure: true,
            clip_high: None,
        }
    }
}

impl SensorFitOptions {
    /// Validate solver options.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.ridge.is_finite() || !(0.0..=1.0e6).contains(&self.ridge) {
            return Err(ImgError::malformed(
                "SensorFitOptions.ridge must be finite in [0.0, 1e6]",
                None,
            ));
        }
        if let Some(ch) = self.clip_high
            && (!ch.is_finite() || ch <= 0.0)
        {
            return Err(ImgError::malformed(
                "SensorFitOptions.clip_high must be finite and > 0",
                None,
            ));
        }
        Ok(())
    }
}

/// Output of [`fit_sensor_matrix`] for a single calibration illuminant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorMatrixFit {
    /// Fitted `3×3` DNG `ForwardMatrix` mapping white-balanced camera RGB to
    /// CIE XYZ D50 (`FM * [1, 1, 1] == CIE_D50_XYZ` when `preserve_white_point`).
    pub forward_matrix: [[f32; 3]; 3],
    /// Camera-neutral RGB triplet normalized so `max(camera_neutral) == 1.0`.
    pub camera_neutral: [f32; 3],
    /// Scalar exposure factor applied to white-balanced camera RGB during fitting.
    pub exposure_scale: f64,
    /// Number of valid patches used in the fit.
    pub valid_patches: usize,
    /// Mean in-sample CIEDE2000 in CIE `L*a*b*` (D50).
    pub mean_de2000: f64,
    /// 95th-percentile in-sample CIEDE2000 in CIE `L*a*b*` (D50).
    pub p95_de2000: f64,
    /// Maximum in-sample CIEDE2000 in CIE `L*a*b*` (D50).
    pub max_de2000: f64,
}

fn solve_ridge_mat3(
    xs: &[[f64; 3]],
    ys: &[[f64; 3]],
    ws: &[f64],
    scale_x: f64,
    ridge: f64,
    prior: Option<&[[f64; 3]; 3]>,
    preserve_wp: bool,
) -> Option<[[f64; 3]; 3]> {
    let mut xtx = [[0.0f64; 3]; 3];
    let mut xty = [[0.0f64; 3]; 3]; // row r = X^T W y_r
    for ((x, y), &w) in xs.iter().zip(ys.iter()).zip(ws.iter()) {
        let sx = [x[0] * scale_x, x[1] * scale_x, x[2] * scale_x];
        for i in 0..3 {
            let wxi = w * sx[i];
            for j in 0..3 {
                xtx[i][j] += wxi * sx[j];
            }
            for r in 0..3 {
                xty[r][i] += wxi * y[r];
            }
        }
    }
    let trace_avg = (xtx[0][0] + xtx[1][1] + xtx[2][2]) / 3.0;
    if !trace_avg.is_finite() || trace_avg <= 1.0e-18 {
        return None;
    }
    let lambda = ridge * trace_avg;
    let mut a = xtx;
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += lambda;
    }
    // Scale-normalize `a` before inverting so `invert_mat3`'s `1e-12` threshold
    // stays dimensionless even for very dim or very bright inputs.
    let norm = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    if !norm.is_finite() || norm <= 1.0e-30 {
        return None;
    }
    let inv_norm = 1.0 / norm;
    let mut a_n = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a_n[i][j] = a[i][j] * inv_norm;
        }
    }
    let a_n_inv = color_math::invert_mat3(&a_n)?;
    let ones_v = color_math::mul_mat3_vec(&a_n_inv, [1.0, 1.0, 1.0]);
    let ones_dot = ones_v[0] + ones_v[1] + ones_v[2];
    if preserve_wp && (!ones_dot.is_finite() || ones_dot.abs() <= 1.0e-12) {
        return None;
    }

    let mut fm = [[0.0f64; 3]; 3];
    for r in 0..3 {
        let mut rhs = [
            xty[r][0] * inv_norm,
            xty[r][1] * inv_norm,
            xty[r][2] * inv_norm,
        ];
        if let Some(p) = prior {
            let lp = lambda * inv_norm;
            rhs[0] += lp * p[r][0];
            rhs[1] += lp * p[r][1];
            rhs[2] += lp * p[r][2];
        }
        let mut m = color_math::mul_mat3_vec(&a_n_inv, rhs);
        if preserve_wp {
            let nu = (m[0] + m[1] + m[2] - CIE_D50_XYZ[r]) / ones_dot;
            m[0] -= nu * ones_v[0];
            m[1] -= nu * ones_v[1];
            m[2] -= nu * ones_v[2];
        }
        if m.iter().any(|v| !v.is_finite()) {
            return None;
        }
        fm[r] = m;
    }
    Some(fm)
}

fn normalize_neutral(n: [f64; 3]) -> Option<[f64; 3]> {
    if n.iter().any(|&v| !v.is_finite() || v <= 1.0e-12) {
        return None;
    }
    let mx = n[0].max(n[1]).max(n[2]);
    let out = [n[0] / mx, n[1] / mx, n[2] / mx];
    out.iter()
        .all(|&v| v.is_finite() && v > 1.0e-6)
        .then_some(out)
}

/// Fit a ridge-regularized `3×3` DNG `ForwardMatrix` from paired linear camera
/// RGB and CIE XYZ D50 chart measurements.
///
/// When `camera_neutral` is `None`, estimates the camera neutral from the
/// unconstrained `cam -> XYZ D50` inverse of [`CIE_D50_XYZ`], falling back to
/// low-chroma (`C*ab <= 4.0`, `Y >= 0.05`) reference patches.
pub fn fit_sensor_matrix(
    patches: &[SensorPatchPair],
    camera_neutral: Option<[f32; 3]>,
    opts: &SensorFitOptions,
) -> ImgResult<SensorMatrixFit> {
    opts.validate()?;
    if patches.len() > MAX_TOTAL_FIT_SAMPLES {
        return Err(ImgError::malformed_bounds(
            "fit_sensor_matrix patch count exceeds MAX_TOTAL_FIT_SAMPLES",
            None,
            MAX_TOTAL_FIT_SAMPLES as u64,
            patches.len() as u64,
        ));
    }
    let mut cams = Vec::new();
    let mut refs = Vec::new();
    let mut ws = Vec::new();
    for p in patches {
        if p.camera_rgb.iter().any(|&v| !v.is_finite() || v < 0.0)
            || p.ref_xyz_d50.iter().any(|&v| !v.is_finite() || v < 0.0)
            || !p.weight.is_finite()
            || p.weight <= 0.0
        {
            continue;
        }
        if let Some(ch) = opts.clip_high
            && p.camera_rgb.iter().any(|&v| v >= ch)
        {
            continue;
        }
        // Gentle inverse-luminance weighting keeps bright white patches from
        // drowning out darker saturated patches while staying exact on linear data.
        let w = f64::from(p.weight) / (p.ref_xyz_d50[1] + 0.1);
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        cams.push([
            f64::from(p.camera_rgb[0]),
            f64::from(p.camera_rgb[1]),
            f64::from(p.camera_rgb[2]),
        ]);
        refs.push(p.ref_xyz_d50);
        ws.push(w);
    }
    if cams.len() < 3 {
        return Err(ImgError::malformed_bounds(
            "fit_sensor_matrix requires at least 3 valid patches",
            None,
            3,
            cams.len() as u64,
        ));
    }

    let neutral = match camera_neutral {
        Some(cn) => normalize_neutral([f64::from(cn[0]), f64::from(cn[1]), f64::from(cn[2])])
            .ok_or_else(|| {
                ImgError::malformed("camera_neutral must be finite and strictly positive", None)
            })?,
        None => {
            let from_ls = solve_ridge_mat3(&cams, &refs, &ws, 1.0, 1.0e-8, None, false)
                .and_then(|m| color_math::invert_mat3(&m))
                .map(|inv| color_math::mul_mat3_vec(&inv, CIE_D50_XYZ))
                .and_then(normalize_neutral);
            if let Some(n) = from_ls {
                n
            } else {
                let mut acc = [0.0f64; 3];
                let mut wsum = 0.0f64;
                for ((c, y), &w) in cams.iter().zip(refs.iter()).zip(ws.iter()) {
                    if y[1] < 0.05 {
                        continue;
                    }
                    let lab = xyz_to_lab(*y, CIE_D50_XYZ);
                    let chroma = safe_hypot(lab[1], lab[2]);
                    if chroma <= 4.0 {
                        let nw = w / (0.25 + chroma * chroma);
                        acc[0] += nw * (c[0] / y[1]);
                        acc[1] += nw * (c[1] / y[1]);
                        acc[2] += nw * (c[2] / y[1]);
                        wsum += nw;
                    }
                }
                if wsum <= 0.0 {
                    return Err(ImgError::malformed(
                        "unable to estimate positive camera_neutral from degenerate patches",
                        None,
                    ));
                }
                normalize_neutral([acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]).ok_or_else(
                    || {
                        ImgError::malformed(
                            "estimated camera_neutral is non-positive or degenerate",
                            None,
                        )
                    },
                )?
            }
        }
    };

    let mut wbs = Vec::with_capacity(cams.len());
    for c in &cams {
        let wb = [c[0] / neutral[0], c[1] / neutral[1], c[2] / neutral[2]];
        if wb.iter().any(|v| !v.is_finite()) {
            return Err(ImgError::malformed(
                "white-balanced sensor patch overflowed f64",
                None,
            ));
        }
        wbs.push(wb);
    }

    let mut exp_scale = 1.0f64;
    if opts.auto_exposure {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for ((wb, y), &w) in wbs.iter().zip(refs.iter()).zip(ws.iter()) {
            let m = (wb[0] + wb[1] + wb[2]) / 3.0;
            num += w * m * y[1];
            den += w * m * m;
        }
        if !num.is_finite() || !den.is_finite() {
            return Err(ImgError::malformed(
                "sensor matrix exposure scale overflowed f64",
                None,
            ));
        }
        if den > 1.0e-18 && num > 1.0e-18 {
            let cand = num / den;
            if !cand.is_finite() || cand <= 0.0 {
                return Err(ImgError::malformed(
                    "sensor matrix exposure scale overflowed f64",
                    None,
                ));
            }
            exp_scale = cand;
        }
    }

    let iters = if opts.auto_exposure { 6 } else { 1 };
    let mut fm = SRGB_TO_XYZ_D50;
    for _ in 0..iters {
        fm = solve_ridge_mat3(
            &wbs,
            &refs,
            &ws,
            exp_scale,
            opts.ridge,
            Some(&SRGB_TO_XYZ_D50),
            opts.preserve_white_point,
        )
        .ok_or_else(|| {
            ImgError::malformed(
                "sensor matrix normal equations are singular (increase ridge or patch diversity)",
                None,
            )
        })?;
        if opts.auto_exposure {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for ((wb, y), &w) in wbs.iter().zip(refs.iter()).zip(ws.iter()) {
                let p = color_math::mul_mat3_vec(&fm, *wb);
                for c in 0..3 {
                    num += w * p[c] * y[c];
                    den += w * p[c] * p[c];
                }
            }
            if !num.is_finite() || !den.is_finite() {
                return Err(ImgError::malformed(
                    "sensor matrix exposure scale overflowed f64",
                    None,
                ));
            }
            if den > 1.0e-18 && num > 1.0e-18 {
                let next = num / den;
                if !next.is_finite() || next <= 0.0 {
                    return Err(ImgError::malformed(
                        "sensor matrix exposure scale overflowed f64",
                        None,
                    ));
                }
                if (next - exp_scale).abs() <= 1.0e-12 * exp_scale {
                    exp_scale = next;
                    break;
                }
                exp_scale = next;
            }
        }
    }

    if color_math::invert_mat3(&fm).is_none() {
        return Err(ImgError::malformed(
            "fitted ForwardMatrix is singular (increase ridge or patch diversity)",
            None,
        ));
    }
    let fm_f32 = color_math::mat3_to_f32(&fm);
    if fm_f32.iter().any(|row| row.iter().any(|v| !v.is_finite())) {
        return Err(ImgError::malformed(
            "fitted ForwardMatrix overflowed f32",
            None,
        ));
    }

    let mut des = Vec::with_capacity(wbs.len());
    let mut sum_de = 0.0f64;
    let mut max_de = 0.0f64;
    for (wb, y) in wbs.iter().zip(refs.iter()) {
        let sx = [wb[0] * exp_scale, wb[1] * exp_scale, wb[2] * exp_scale];
        let pred = color_math::mul_mat3_vec(&fm, sx);
        if sx.iter().any(|v| !v.is_finite()) || pred.iter().any(|v| !v.is_finite()) {
            return Err(ImgError::malformed(
                "sensor matrix predicted XYZ overflowed f64",
                None,
            ));
        }
        let de = delta_e_2000_lab(xyz_to_lab(pred, CIE_D50_XYZ), xyz_to_lab(*y, CIE_D50_XYZ));
        if !de.is_finite() {
            return Err(ImgError::malformed(
                "sensor matrix residual delta-E overflowed f64",
                None,
            ));
        }
        des.push(de);
        sum_de += de;
        if de > max_de {
            max_de = de;
        }
    }
    if !sum_de.is_finite() {
        return Err(ImgError::malformed(
            "sensor matrix residual delta-E overflowed f64",
            None,
        ));
    }
    des.sort_unstable_by(f64::total_cmp);
    let mean_de2000 = sum_de / (wbs.len() as f64);
    let p95_de2000 = sorted_quantile_f64(&des, 0.95);
    if !mean_de2000.is_finite() || !p95_de2000.is_finite() {
        return Err(ImgError::malformed(
            "sensor matrix residual delta-E overflowed f64",
            None,
        ));
    }

    Ok(SensorMatrixFit {
        forward_matrix: fm_f32,
        camera_neutral: [neutral[0] as f32, neutral[1] as f32, neutral[2] as f32],
        exposure_scale: exp_scale,
        valid_patches: wbs.len(),
        mean_de2000,
        p95_de2000,
        max_de2000: max_de,
    })
}

// ============================================================================
// Stage 2: Scene-Adaptive Edit, Headroom & C1 Highlight Compression
// ============================================================================

/// Linear sRGB luminance and max-channel highlight headroom statistics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeadroomStats {
    pub luma_p01: f32,
    pub luma_p05: f32,
    pub luma_p50: f32,
    pub luma_p95: f32,
    pub luma_p99: f32,
    pub luma_p999: f32,
    pub peak_p95: f32,
    pub peak_p99: f32,
    pub peak_p999: f32,
    pub peak_max: f32,
    /// Fraction of valid pixels with `max(R, G, B) >= clip_threshold`.
    pub clipped_fraction: f32,
    /// Fraction of valid pixels with `max(R, G, B) > 1.0`.
    pub over_unit_fraction: f32,
    pub valid_pixels: u64,
}

impl HeadroomStats {
    /// Validate finiteness and non-negativity of all stored statistics.
    pub fn validate(&self) -> ImgResult<()> {
        let vals = [
            self.luma_p01,
            self.luma_p05,
            self.luma_p50,
            self.luma_p95,
            self.luma_p99,
            self.luma_p999,
            self.peak_p95,
            self.peak_p99,
            self.peak_p999,
            self.peak_max,
            self.clipped_fraction,
            self.over_unit_fraction,
        ];
        if vals.iter().any(|&v| !v.is_finite() || v < 0.0)
            || self.clipped_fraction > 1.0
            || self.over_unit_fraction > 1.0
        {
            return Err(ImgError::malformed(
                "HeadroomStats contains non-finite or out-of-range value",
                None,
            ));
        }
        Ok(())
    }
}

fn measure_headroom_iter<I>(
    len: usize,
    pixels: I,
    clip_threshold: f32,
    budget: &ResourceBudget,
) -> ImgResult<HeadroomStats>
where
    I: Iterator<Item = [f32; 3]>,
{
    budget.validate()?;
    if !clip_threshold.is_finite() || clip_threshold <= 0.0 {
        return Err(ImgError::malformed(
            "clip_threshold must be finite and > 0",
            None,
        ));
    }
    if len == 0 {
        return Err(ImgError::malformed(
            "measure_headroom requires at least one pixel",
            None,
        ));
    }
    let stride = len.div_ceil(MAX_HEADROOM_SAMPLES).max(1);
    let cap = len.div_ceil(stride);
    budget.check_alloc_bytes((cap as u64).saturating_mul(8))?;
    let mut lumas = try_alloc_cap::<f32>(cap, budget)?;
    let mut peaks = try_alloc_cap::<f32>(cap, budget)?;

    let mut valid = 0u64;
    let mut clipped = 0u64;
    let mut over_unit = 0u64;
    let mut peak_max = 0.0f32;

    for rgb in pixels {
        if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
            continue;
        }
        let c = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
        let pk = c[0].max(c[1]).max(c[2]);
        if pk > peak_max {
            peak_max = pk;
        }
        if pk >= clip_threshold {
            clipped += 1;
        }
        if pk > 1.0 {
            over_unit += 1;
        }
        if (valid as usize).is_multiple_of(stride) {
            lumas.push(rec709_luma(c).min(f32::MAX));
            peaks.push(pk);
        }
        valid += 1;
    }

    if valid == 0 {
        return Err(ImgError::malformed(
            "measure_headroom found zero valid finite pixels",
            None,
        ));
    }

    lumas.sort_unstable_by(f32::total_cmp);
    peaks.sort_unstable_by(f32::total_cmp);
    let denom = valid as f64;
    Ok(HeadroomStats {
        luma_p01: sorted_quantile(&lumas, 0.01),
        luma_p05: sorted_quantile(&lumas, 0.05),
        luma_p50: sorted_quantile(&lumas, 0.50),
        luma_p95: sorted_quantile(&lumas, 0.95),
        luma_p99: sorted_quantile(&lumas, 0.99),
        luma_p999: sorted_quantile(&lumas, 0.999),
        peak_p95: sorted_quantile(&peaks, 0.95),
        peak_p99: sorted_quantile(&peaks, 0.99),
        peak_p999: sorted_quantile(&peaks, 0.999),
        peak_max,
        clipped_fraction: ((clipped as f64) / denom) as f32,
        over_unit_fraction: ((over_unit as f64) / denom) as f32,
        valid_pixels: valid,
    })
}

/// Measure linear sRGB luminance quantiles and highlight headroom on a
/// `width × height` `RGBA_F32` image under `budget`.
pub fn measure_headroom_rgba_f32(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    clip_threshold: f32,
    budget: &ResourceBudget,
) -> ImgResult<HeadroomStats> {
    budget.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let n = check_rgba_slice(width, height, rgba.len(), "measure_headroom")?;
    measure_headroom_iter(
        n,
        rgba.iter().map(|p| [p[0], p[1], p[2]]),
        clip_threshold,
        budget,
    )
}

/// Smooth `C1`, strictly monotonic linear-light highlight shoulder.
///
/// For `x <= knee` (or when `rolloff == 0.0`), acts as identity. For
/// `x > knee`, maps `u = (x - knee) / (ceiling - knee)` via
/// `knee + (ceiling - knee) * u / (1 + u^p)^(1/p)` with `p = rolloff`, which
/// has unit slope at `knee` and stays strictly below `ceiling` analytically
/// (`<= ceiling` in `f32`, saturating at `ceiling` when `ceiling - knee <= 1e-6`,
/// `u > 1e6`, or due to `f32` rounding).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HighlightCompression {
    /// Linear threshold below which pixels remain untouched (`[0.05, 1.0]`).
    pub knee: f32,
    /// Asymptotic linear highlight ceiling (`[0.1, 1.0]`, `>= knee`).
    pub ceiling: f32,
    /// Shoulder exponent (`0.0` = disabled, otherwise `[0.5, 4.0]`).
    pub rolloff: f32,
    /// Blend in `[0.0, 1.0]` between per-channel roll-off (`0.0`, filmic
    /// desaturation) and max-channel ratio scaling (`1.0`, exact hue ratio).
    pub chroma_preserve: f32,
}

impl Default for HighlightCompression {
    fn default() -> Self {
        Self {
            knee: 0.75,
            ceiling: 1.0,
            rolloff: 0.0,
            chroma_preserve: 0.65,
        }
    }
}

impl HighlightCompression {
    /// Return `true` when highlight compression is disabled.
    #[inline]
    pub const fn is_off(&self) -> bool {
        self.rolloff == 0.0
    }

    /// Validate bounds and ordering.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.knee.is_finite()
            || !self.ceiling.is_finite()
            || !self.rolloff.is_finite()
            || !self.chroma_preserve.is_finite()
        {
            return Err(ImgError::malformed(
                "HighlightCompression parameters must be finite",
                None,
            ));
        }
        if !(0.05..=1.0).contains(&self.knee)
            || !(0.1..=1.0).contains(&self.ceiling)
            || self.knee > self.ceiling
        {
            return Err(ImgError::malformed(
                "HighlightCompression requires 0.05 <= knee <= ceiling <= 1.0 (ceiling >= 0.1)",
                None,
            ));
        }
        if self.rolloff != 0.0 && !(0.5..=4.0).contains(&self.rolloff) {
            return Err(ImgError::malformed(
                "HighlightCompression.rolloff must be 0.0 or in [0.5, 4.0]",
                None,
            ));
        }
        if !(0.0..=1.0).contains(&self.chroma_preserve) {
            return Err(ImgError::malformed(
                "HighlightCompression.chroma_preserve must lie in [0.0, 1.0]",
                None,
            ));
        }
        Ok(())
    }

    /// Compress a single non-negative linear scalar.
    #[inline]
    pub fn apply_scalar(&self, x: f32) -> f32 {
        let v = sanitize_nonneg_f32(x);
        if self.rolloff == 0.0 || v <= self.knee {
            return v;
        }
        let head = self.ceiling - self.knee;
        if head <= 1.0e-6 {
            return self.ceiling;
        }
        let u = f64::from(v - self.knee) / f64::from(head);
        let p = f64::from(self.rolloff);
        let frac = if (p - 1.0).abs() < 1.0e-6 {
            u / (1.0 + u)
        } else if u > 1.0e6 {
            1.0
        } else {
            u / (1.0 + u.powf(p)).powf(1.0 / p)
        };
        let out = f64::from(self.knee) + f64::from(head) * frac.clamp(0.0, 1.0);
        (out as f32).min(self.ceiling)
    }

    /// Compress a linear sRGB triplet while keeping every channel `<= ceiling`.
    #[inline]
    pub fn apply_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let c = [
            sanitize_nonneg_f32(rgb[0]),
            sanitize_nonneg_f32(rgb[1]),
            sanitize_nonneg_f32(rgb[2]),
        ];
        if self.rolloff == 0.0 {
            return c;
        }
        let mx = c[0].max(c[1]).max(c[2]);
        if mx <= self.knee {
            return c;
        }
        let mx_c = self.apply_scalar(mx);
        let scale = mx_c / mx;
        let cp = self.chroma_preserve;
        let om = 1.0 - cp;
        [
            (om * self.apply_scalar(c[0]) + cp * (c[0] * scale)).min(self.ceiling),
            (om * self.apply_scalar(c[1]) + cp * (c[1] * scale)).min(self.ceiling),
            (om * self.apply_scalar(c[2]) + cp * (c[2] * scale)).min(self.ceiling),
        ]
    }
}

/// Stage 2 of the 6-stage sequential-peel style pipeline: low-DOF parametric
/// scene-linear edit, highlight shoulder, and reference/target envelopes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RawEditStage {
    /// Target linear sRGB highlight ceiling used for adaptive roll-off.
    pub target_highlight_ceiling: f32,
    /// Fitted parametric edit delta (exposure, WB/tint, blacks, shadows,
    /// highlights, contrast, chroma).
    pub edit_delta: EditDelta,
    /// Fitted smooth `C1` highlight compression shoulder.
    pub highlight_compression: HighlightCompression,
    /// Target `OKLab` [`LookProfile`] extracted from the reference target(s).
    pub target_look: LookProfile,
    /// Headroom statistics of the reference linear source input(s).
    pub reference_source_headroom: HeadroomStats,
    /// Headroom statistics of the reference target image(s).
    pub target_headroom: HeadroomStats,
}

impl RawEditStage {
    /// Validate all nested Stage 2 fields.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.target_highlight_ceiling.is_finite()
            || !(0.1..=1.0).contains(&self.target_highlight_ceiling)
        {
            return Err(ImgError::malformed(
                "RawEditStage.target_highlight_ceiling must be finite in [0.1, 1.0]",
                None,
            ));
        }
        self.edit_delta.validate()?;
        self.highlight_compression.validate()?;
        self.target_look.validate()?;
        self.reference_source_headroom.validate()?;
        self.target_headroom.validate()
    }

    #[inline]
    fn static_gains(&self) -> [f32; 3] {
        let ev = self.edit_delta.ev_delta.exp2();
        let wb = wb_gains(self.edit_delta.wb_temp_delta, self.edit_delta.wb_tint_delta);
        [wb[0] * ev, wb[1] * ev, wb[2] * ev]
    }

    #[inline]
    fn apply_static_rgb(&self, rgb: [f32; 3], gains: [f32; 3], max_in: f32) -> [f32; 3] {
        let src = [
            sanitize_nonneg_f32(rgb[0]).min(max_in),
            sanitize_nonneg_f32(rgb[1]).min(max_in),
            sanitize_nonneg_f32(rgb[2]).min(max_in),
        ];
        self.highlight_compression
            .apply_rgb(apply_delta_pixel(src, gains, &self.edit_delta))
    }

    /// Apply static Stage 2 (`edit_delta` + `highlight_compression`, without
    /// per-image headroom adaptation) in place to linear sRGB `RGBA_F32`
    /// pixels, preserving alpha.
    pub fn apply_static_rgba_f32(&self, rgba: &mut [[f32; 4]]) -> ImgResult<()> {
        self.validate()?;
        let gains = self.static_gains();
        for px in rgba.iter_mut() {
            let s2 = self.apply_static_rgb([px[0], px[1], px[2]], gains, MAX_APPLY_LINEAR);
            px[0] = s2[0];
            px[1] = s2[1];
            px[2] = s2[2];
        }
        Ok(())
    }
}

/// How Stage 2 adapts to a new target image's measured headroom at apply time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveApplyMode {
    /// Replay the exact fitted `edit_delta` and `highlight_compression` without
    /// per-image adaptation (ideal for calibrated multi-EV / fixed film-sim use).
    Static,
    /// Keep the fitted exposure and shadows, but actively compress highlights
    /// exceeding `target_highlight_ceiling` using the target image's headroom.
    HighlightsOnly,
    /// Adaptively normalize exposure and shadows toward the reference envelope
    /// AND actively compress hot highlights into `target_highlight_ceiling`.
    #[default]
    SceneAdaptive,
}

/// Options controlling [`apply_look_stages_rgba_f32`] and RAW style application.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StyleApplyOptions {
    /// Optional override for the profile's default [`AdaptiveApplyMode`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<AdaptiveApplyMode>,
    /// Exposure adaptation blend in `[0.0, 1.0]` (used in `SceneAdaptive`, default `0.75`).
    pub exposure_adapt_strength: f32,
    /// Maximum adaptive exposure shift in stops (`[0.0, 6.0]`, default `2.5`).
    pub max_adaptive_ev: f32,
    /// Shadow-lift adaptation blend in `[0.0, 1.0]` (used in `SceneAdaptive`, default `0.5`).
    pub shadow_adapt_strength: f32,
    /// Highlight-shoulder adaptation strength in `[0.0, 1.0]` (default `1.0`).
    pub highlight_adapt_strength: f32,
    /// Clipping threshold used for input/output [`HeadroomStats`] (default `0.995`).
    pub clip_threshold: f32,
    /// Optional deterministic PRNG seed override for Stage 6 [`GrainStage`].
    /// When `None`, uses [`GrainStage::seed`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain_seed: Option<u32>,
}

impl Default for StyleApplyOptions {
    fn default() -> Self {
        Self {
            mode: None,
            exposure_adapt_strength: 0.75,
            max_adaptive_ev: 2.5,
            shadow_adapt_strength: 0.5,
            highlight_adapt_strength: 1.0,
            clip_threshold: DEFAULT_CLIP_THRESHOLD,
            grain_seed: None,
        }
    }
}

impl StyleApplyOptions {
    /// Construct options pinning a specific [`AdaptiveApplyMode`].
    #[inline]
    pub fn with_mode(mode: AdaptiveApplyMode) -> Self {
        Self {
            mode: Some(mode),
            ..Self::default()
        }
    }

    /// Validate option bounds.
    pub fn validate(&self) -> ImgResult<()> {
        for (name, v) in [
            ("exposure_adapt_strength", self.exposure_adapt_strength),
            ("shadow_adapt_strength", self.shadow_adapt_strength),
            ("highlight_adapt_strength", self.highlight_adapt_strength),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(ImgError::malformed(
                    format!("StyleApplyOptions.{name} must be finite in [0.0, 1.0]"),
                    None,
                ));
            }
        }
        if !self.max_adaptive_ev.is_finite() || !(0.0..=6.0).contains(&self.max_adaptive_ev) {
            return Err(ImgError::malformed(
                "StyleApplyOptions.max_adaptive_ev must be finite in [0.0, 6.0]",
                None,
            ));
        }
        if !self.clip_threshold.is_finite()
            || self.clip_threshold <= 0.0
            || self.clip_threshold > MAX_LINEAR_SRC
        {
            return Err(ImgError::malformed(
                "StyleApplyOptions.clip_threshold must be finite in (0, 64]",
                None,
            ));
        }
        Ok(())
    }
}

/// Diagnostics returned after applying Stage 2 + Stage 4 to an image.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookApplyReport {
    pub mode: AdaptiveApplyMode,
    pub adaptive_ev_offset: f32,
    pub source_headroom: HeadroomStats,
    pub applied_edit_delta: EditDelta,
    pub applied_highlight_compression: HighlightCompression,
    pub output_headroom: HeadroomStats,
}

// ============================================================================
// Stage 4 (T2): Monotonic 1D Tone Curve & Regularized Residual 3D CubeLut
// ============================================================================

/// Monotonic 1D tone curve over `[0.0, 1.0]` with strictly increasing `x` and
/// non-decreasing `y` in `[0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToneCurve1D {
    /// Working color encoding in which `points` are evaluated.
    #[serde(default)]
    pub color_space: LutColorSpace,
    /// Control points `[x, y]` (`2..=MAX_TONE_CURVE_KNOTS`).
    pub points: Vec<[f32; 2]>,
}

impl ToneCurve1D {
    /// Construct a 2-point identity tone curve in `color_space`.
    pub fn identity(color_space: LutColorSpace) -> Self {
        Self {
            color_space,
            points: vec![[0.0, 0.0], [1.0, 1.0]],
        }
    }

    /// Validate point count, `[0, 1]` bounds, strict `x` order, and monotonic `y`.
    pub fn validate(&self) -> ImgResult<()> {
        let n = self.points.len();
        if !(2..=MAX_TONE_CURVE_KNOTS).contains(&n) {
            return Err(ImgError::malformed_bounds(
                "ToneCurve1D point count out of range",
                None,
                MAX_TONE_CURVE_KNOTS as u64,
                n as u64,
            ));
        }
        let mut prev: Option<[f32; 2]> = None;
        for (i, &[x, y]) in self.points.iter().enumerate() {
            if !x.is_finite()
                || !y.is_finite()
                || !(0.0..=1.0).contains(&x)
                || !(0.0..=1.0).contains(&y)
            {
                return Err(ImgError::malformed(
                    format!("ToneCurve1D point {i} must be finite in [0, 1]"),
                    None,
                ));
            }
            if let Some([px, py]) = prev {
                if x <= px {
                    return Err(ImgError::malformed(
                        format!("ToneCurve1D x must be strictly increasing at index {i}"),
                        None,
                    ));
                }
                if y + 1.0e-7 < py {
                    return Err(ImgError::malformed(
                        format!("ToneCurve1D y must be non-decreasing at index {i}"),
                        None,
                    ));
                }
            }
            prev = Some([x, y]);
        }
        Ok(())
    }

    /// Evaluate the curve on a single scalar in `self.color_space` via linear
    /// interpolation, clamping inputs to `[0, 1]`.
    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        let v = if x.is_finite() {
            x.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pts = &self.points;
        let n = pts.len();
        if n < 2 {
            return v;
        }
        if v <= pts[0][0] {
            return pts[0][1];
        }
        if v >= pts[n - 1][0] {
            return pts[n - 1][1];
        }
        let idx = pts.partition_point(|p| p[0] <= v).clamp(1, n - 1);
        let [x0, y0] = pts[idx - 1];
        let [x1, y1] = pts[idx];
        let span = x1 - x0;
        if span <= 0.0 {
            return y0;
        }
        let t = ((v - x0) / span).clamp(0.0, 1.0);
        y0 * (1.0 - t) + y1 * t
    }

    /// Pseudo-inverse of this non-decreasing curve in `self.color_space`,
    /// mapping `y in [0, 1]` back to `x in [0, 1]`.
    #[inline]
    fn eval_inv(&self, y: f32) -> f32 {
        let v = if y.is_finite() {
            y.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pts = &self.points;
        let n = pts.len();
        if n < 2 {
            return v;
        }
        if v <= pts[0][1] {
            return pts[0][0];
        }
        if v >= pts[n - 1][1] {
            return pts[n - 1][0];
        }
        let idx = pts.partition_point(|p| p[1] <= v).clamp(1, n - 1);
        let [x0, y0] = pts[idx - 1];
        let [x1, y1] = pts[idx];
        let span = y1 - y0;
        if span <= 1.0e-7 {
            return 0.5 * (x0 + x1);
        }
        let t = ((v - y0) / span).clamp(0.0, 1.0);
        x0 * (1.0 - t) + x1 * t
    }

    /// Export this curve as a uniform 1D [`CubeLut`] of `size` entries under `budget`.
    pub fn to_cube_lut_1d(&self, size: usize, budget: &ResourceBudget) -> ImgResult<CubeLut> {
        budget.validate()?;
        self.validate()?;
        if !(MIN_CUBE_LUT_SIZE..=MAX_CUBE_1D_SIZE).contains(&size) {
            return Err(ImgError::malformed_bounds(
                "ToneCurve1D::to_cube_lut_1d size must lie in MIN_CUBE_LUT_SIZE..=MAX_CUBE_1D_SIZE",
                None,
                MAX_CUBE_1D_SIZE as u64,
                size as u64,
            ));
        }
        let mut entries = try_alloc_cap::<[f32; 3]>(size, budget)?;
        let inv = 1.0 / ((size - 1) as f64);
        for i in 0..size {
            let y = self.eval(((i as f64) * inv) as f32);
            entries.push([y, y, y]);
        }
        Ok(CubeLut::from_1d(size, [0.0; 3], [1.0; 3], entries, budget)?
            .with_color_space(Some(self.color_space)))
    }
}

/// Stage 4 of the 6-stage sequential-peel style pipeline: monotonic 1D tone
/// curve plus metadata/reference for the residual 3D [`CubeLut`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorGradeStage {
    /// Axis size of the fitted residual 3D LUT (`17..=65`).
    pub lut_size: usize,
    /// Working color encoding of the residual 3D LUT.
    #[serde(default)]
    pub lut_color_space: LutColorSpace,
    /// Fraction of finest-level 3D LUT lattice nodes touched by training data.
    pub covered_cell_fraction: f32,
    /// Number of valid paired samples used to fit Stage 4.
    pub sample_count: u64,
    /// Monotonic 1D tone curve applied before the residual 3D LUT.
    pub tone_curve: ToneCurve1D,
    /// Optional reference to the residual 3D `.cube` LUT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_lut: Option<CreativeLutRef>,
}

impl ColorGradeStage {
    /// Validate Stage 4 metadata and tone curve.
    pub fn validate(&self) -> ImgResult<()> {
        if !(MIN_FIT_LUT_SIZE..=MAX_FIT_LUT_SIZE).contains(&self.lut_size) {
            return Err(ImgError::malformed(
                format!(
                    "ColorGradeStage.lut_size must lie in {MIN_FIT_LUT_SIZE}..={MAX_FIT_LUT_SIZE}"
                ),
                None,
            ));
        }
        if !self.covered_cell_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.covered_cell_fraction)
        {
            return Err(ImgError::malformed(
                "ColorGradeStage.covered_cell_fraction must be finite in [0.0, 1.0]",
                None,
            ));
        }
        self.tone_curve.validate()?;
        if let Some(ref r) = self.residual_lut {
            r.validate()?;
        }
        Ok(())
    }
}

/// One aligned `(source, target)` `RGBA_F32` frame pair for [`fit_look_from_pairs`].
#[derive(Debug, Clone, Copy)]
pub struct AlignedImagePair<'a> {
    pub width: u32,
    pub height: u32,
    /// Linear sRGB source image (e.g. developed RAW with `clamp_output = false`).
    pub source_linear: &'a [[f32; 4]],
    /// Target image (e.g. decoded reference JPEG) in `target_color_space`.
    pub target: &'a [[f32; 4]],
    /// Encoding of `target`.
    pub target_color_space: LutColorSpace,
}

/// Options controlling [`fit_look_from_patches`] and [`fit_look_from_pairs`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookFitOptions {
    /// Residual 3D LUT axis size (`17..=65`, default `33`).
    pub lut_size: usize,
    /// Working color encoding for Stage 4 tone curve & 3D LUT (default `Srgb`).
    pub color_space: LutColorSpace,
    /// Fit low-DOF Stage 2 parametric [`EditDelta`] and [`HighlightCompression`]
    /// before Stage 4 (default `true`).
    pub fit_parametric: bool,
    /// 3D graph-Laplacian smoothness weight (`[0.0, 100.0]`, default `0.25`).
    pub smoothness: f64,
    /// Identity-pull regularization weight on the 3D LUT residual
    /// (`[1e-6, 100.0]`, default `0.01`). Higher values pull unseen hues back
    /// to the parametric + tone-curve baseline more rapidly.
    pub identity_weight: f64,
    /// Enforce per-channel same-axis monotonicity (`∂C_out/∂C_in >= 0`) on the
    /// fitted 3D LUT via PAVA (default `true`).
    pub enforce_monotonic: bool,
    /// Uniform knot count for the fitted [`ToneCurve1D`] (`9..=257`, default `33`).
    pub tone_curve_knots: usize,
    /// Minimum valid finite paired samples required (`>= 1`, default `8`).
    pub min_samples: usize,
    /// Maximum deterministically sampled pixels retained per frame pair.
    pub max_samples_per_pair: usize,
    /// Clipping threshold recorded in [`HeadroomStats`] (default `0.995`).
    pub clip_threshold: f32,
    /// Estimate spatial and texture stages (Stages 3, 5 & 6: vignette,
    /// bloom/halation, clarity, sharpening, and luminance-keyed film grain)
    /// when fitting from aligned image/RAW pairs (default `true`). Ignored by
    /// [`fit_look_from_patches`].
    #[serde(default = "default_true")]
    pub fit_spatial: bool,
    /// Deterministic PRNG seed recorded on a fitted Stage 6 [`GrainStage`]
    /// (default `0`).
    #[serde(default)]
    pub grain_seed: u32,
}

impl Default for LookFitOptions {
    fn default() -> Self {
        Self {
            lut_size: DEFAULT_FIT_LUT_SIZE,
            color_space: LutColorSpace::Srgb,
            fit_parametric: true,
            smoothness: 0.25,
            identity_weight: 0.01,
            enforce_monotonic: true,
            tone_curve_knots: 33,
            min_samples: 8,
            max_samples_per_pair: 131_072,
            clip_threshold: DEFAULT_CLIP_THRESHOLD,
            fit_spatial: true,
            grain_seed: 0,
        }
    }
}

impl LookFitOptions {
    /// Preset tuned for a single `(RAW, JPEG)` reference pair: stronger
    /// smoothness and identity pull so unseen hues fall back cleanly to the
    /// parametric Stage 2 + 1D tone-curve transform without banding.
    pub fn single_pair() -> Self {
        Self {
            smoothness: 0.6,
            identity_weight: 0.08,
            ..Self::default()
        }
    }

    /// Preset tuned for multi-pair, multi-EV, or color-cube sweeps with broad
    /// gamut coverage.
    pub fn multi_pair() -> Self {
        Self {
            smoothness: 0.15,
            identity_weight: 0.000_5,
            ..Self::default()
        }
    }

    /// Validate all solver options.
    pub fn validate(&self) -> ImgResult<()> {
        if !(MIN_FIT_LUT_SIZE..=MAX_FIT_LUT_SIZE).contains(&self.lut_size) {
            return Err(ImgError::malformed(
                format!(
                    "LookFitOptions.lut_size must lie in {MIN_FIT_LUT_SIZE}..={MAX_FIT_LUT_SIZE}"
                ),
                None,
            ));
        }
        if !self.smoothness.is_finite() || !(0.0..=100.0).contains(&self.smoothness) {
            return Err(ImgError::malformed(
                "LookFitOptions.smoothness must be finite in [0.0, 100.0]",
                None,
            ));
        }
        if !self.identity_weight.is_finite() || !(1.0e-6..=100.0).contains(&self.identity_weight) {
            return Err(ImgError::malformed(
                "LookFitOptions.identity_weight must be finite in [1e-6, 100.0]",
                None,
            ));
        }
        if !(MIN_TONE_CURVE_KNOTS..=MAX_TONE_CURVE_KNOTS).contains(&self.tone_curve_knots) {
            return Err(ImgError::malformed(
                format!(
                    "LookFitOptions.tone_curve_knots must lie in {MIN_TONE_CURVE_KNOTS}..={MAX_TONE_CURVE_KNOTS}"
                ),
                None,
            ));
        }
        if self.min_samples == 0 || self.min_samples > MAX_TOTAL_FIT_SAMPLES {
            return Err(ImgError::malformed(
                format!("LookFitOptions.min_samples must lie in 1..={MAX_TOTAL_FIT_SAMPLES}"),
                None,
            ));
        }
        if self.max_samples_per_pair == 0 || self.max_samples_per_pair > MAX_TOTAL_FIT_SAMPLES {
            return Err(ImgError::malformed(
                format!(
                    "LookFitOptions.max_samples_per_pair must lie in 1..={MAX_TOTAL_FIT_SAMPLES}"
                ),
                None,
            ));
        }
        if !self.clip_threshold.is_finite()
            || self.clip_threshold <= 0.0
            || self.clip_threshold > MAX_LINEAR_SRC
        {
            return Err(ImgError::malformed(
                "LookFitOptions.clip_threshold must be finite in (0, 64]",
                None,
            ));
        }
        Ok(())
    }
}

/// Fitted Stage 2–6 look returned by [`fit_look_from_patches`] (Stages 2 & 4)
/// and [`fit_look_from_pairs`] (Stages 2–6 when [`LookFitOptions::fit_spatial`]
/// is enabled).
#[derive(Debug, Clone, PartialEq)]
pub struct FittedLook {
    pub raw_edit: RawEditStage,
    pub color_grade: ColorGradeStage,
    /// Smoothly identity-regularized Stage 4b residual 3D [`CubeLut`].
    pub residual_lut: CubeLut,
    /// Optional fitted spatial and texture stages (Stages 3, 5 & 6).
    pub spatial: SpatialStages,
}

impl FittedLook {
    /// Bake static Stage 2 + Stage 4a tone curve + Stage 4b residual LUT into a
    /// single standalone 3D [`CubeLut`] over `[0, 1]^3` in
    /// `self.color_grade.lut_color_space`.
    pub fn bake_combined_lut(&self, size: usize, budget: &ResourceBudget) -> ImgResult<CubeLut> {
        bake_combined_look_lut(
            &self.raw_edit,
            &self.color_grade,
            &self.residual_lut,
            size,
            budget,
        )
    }
}

/// Bake static Stage 2 + Stage 4 (`tone_curve` + `residual_lut`) into a single
/// standalone 3D [`CubeLut`] over `[0, 1]^3` in `color_grade.lut_color_space`.
pub fn bake_combined_look_lut(
    raw_edit: &RawEditStage,
    color_grade: &ColorGradeStage,
    residual_lut: &CubeLut,
    size: usize,
    budget: &ResourceBudget,
) -> ImgResult<CubeLut> {
    budget.validate()?;
    raw_edit.validate()?;
    color_grade.validate()?;
    if !(MIN_FIT_LUT_SIZE..=MAX_FIT_LUT_SIZE).contains(&size) {
        return Err(ImgError::malformed(
            format!("baked LUT size must lie in {MIN_FIT_LUT_SIZE}..={MAX_FIT_LUT_SIZE}"),
            None,
        ));
    }
    let count = size * size * size;
    let mut entries = try_alloc_cap::<[f32; 3]>(count, budget)?;
    let cs = color_grade.lut_color_space;
    let lut_opts = color_grade
        .residual_lut
        .map(CreativeLutRef::to_apply_options)
        .unwrap_or(LutApplyOptions {
            interpolation: ClutInterpolation::Tetrahedral,
            color_space: cs,
            strength: 1.0,
        });
    let ev = raw_edit.edit_delta.ev_delta.exp2();
    let wb = wb_gains(
        raw_edit.edit_delta.wb_temp_delta,
        raw_edit.edit_delta.wb_tint_delta,
    );
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    let inv = 1.0 / ((size - 1) as f64);

    for ib in 0..size {
        let bf = ((ib as f64) * inv) as f32;
        for ig in 0..size {
            let gf = ((ig as f64) * inv) as f32;
            for ir in 0..size {
                let rf = ((ir as f64) * inv) as f32;
                let lin_in = decode_rgb([rf, gf, bf], cs);
                let s2 = raw_edit.highlight_compression.apply_rgb(apply_delta_pixel(
                    lin_in,
                    gains,
                    &raw_edit.edit_delta,
                ));
                let lin_out =
                    apply_stage4_pixel(s2, &color_grade.tone_curve, Some((residual_lut, lut_opts)));
                let enc = encode_rgb(lin_out, cs);
                entries.push([
                    enc[0].clamp(0.0, 1.0),
                    enc[1].clamp(0.0, 1.0),
                    enc[2].clamp(0.0, 1.0),
                ]);
            }
        }
    }
    Ok(CubeLut::from_3d(size, [0.0; 3], [1.0; 3], entries, budget)?.with_color_space(Some(cs)))
}

#[inline]
fn apply_tone_curve_linear(lin: [f32; 3], curve: &ToneCurve1D) -> [f32; 3] {
    let enc = encode_rgb(
        [
            lin[0].clamp(0.0, 1.0),
            lin[1].clamp(0.0, 1.0),
            lin[2].clamp(0.0, 1.0),
        ],
        curve.color_space,
    );
    let mapped = [curve.eval(enc[0]), curve.eval(enc[1]), curve.eval(enc[2])];
    decode_rgb(mapped, curve.color_space)
}

#[inline]
fn apply_stage4_pixel(
    lin: [f32; 3],
    curve: &ToneCurve1D,
    lut: Option<(&CubeLut, LutApplyOptions)>,
) -> [f32; 3] {
    let clamped = [
        lin[0].clamp(0.0, 1.0),
        lin[1].clamp(0.0, 1.0),
        lin[2].clamp(0.0, 1.0),
    ];
    let Some((lut, opts)) = lut else {
        let out = apply_tone_curve_linear(clamped, curve);
        return [
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
        ];
    };
    if curve.color_space == opts.color_space && opts.strength == 1.0 {
        let enc = encode_rgb(clamped, curve.color_space);
        let tc = [curve.eval(enc[0]), curve.eval(enc[1]), curve.eval(enc[2])];
        let mapped = lut.eval_rgb(tc, opts.interpolation);
        let out = decode_rgb(mapped, opts.color_space);
        [
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
        ]
    } else {
        let tc_lin = apply_tone_curve_linear(clamped, curve);
        let out = lut.eval_rgb_with_opts_unchecked(tc_lin, opts);
        [
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
        ]
    }
}

fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        if !best.is_finite() || best < 1.0e-12 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv = 1.0 / a[col][col];
        for cell in a[col].iter_mut().skip(col) {
            *cell *= inv;
        }
        b[col] *= inv;
        let piv_row = a[col];
        let piv_b = b[col];
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            for (dst, &pv) in a[r][col..].iter_mut().zip(&piv_row[col..]) {
                *dst -= f * pv;
            }
            b[r] -= f * piv_b;
        }
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

#[inline]
fn oklab_shape_basis(l_in: f64) -> [f64; 4] {
    let l = l_in.max(0.0);
    let u = l.min(1.0);
    let om = 1.0 - u;
    let w_black = om * om * om;
    let w_shadow = 9.481_482 * u * om * om * om;
    let w_hl = if l <= 1.0 {
        u * u * u * (1.0 - 0.5 * u) * 2.0
    } else {
        1.0
    };
    let w_contrast = (u - 0.5) * 4.0 * u * om;
    [w_black, w_shadow, -w_hl, w_contrast]
}

fn shape_is_monotonic(c: [f64; 4]) -> bool {
    let mut prev = -1.0f64;
    for i in 0..=64 {
        let l = (i as f64) / 64.0;
        let b = oklab_shape_basis(l);
        let y = (l + c[0] * b[0] + c[1] * b[1] + c[2] * b[2] + c[3] * b[3]).max(0.0);
        if y + 1.0e-7 < prev {
            return false;
        }
        prev = y;
    }
    true
}

fn fit_parametric_edit(
    samples: &[([f32; 3], [f32; 3])],
    target_ceiling: f32,
    budget: &ResourceBudget,
) -> ImgResult<(EditDelta, HighlightCompression)> {
    // 1. WB temp/tint from paired low-chroma midtone samples.
    let mut lr_sum = 0.0f64;
    let mut lg_sum = 0.0f64;
    let mut lb_sum = 0.0f64;
    let mut n_neut = 0.0f64;
    for &(s, t) in samples {
        let sy = rec709_luma(s);
        let ty = rec709_luma(t);
        if !(0.02..=0.85).contains(&sy) || !(0.02..=0.90).contains(&ty) {
            continue;
        }
        if s[0] <= 1.0e-4
            || s[1] <= 1.0e-4
            || s[2] <= 1.0e-4
            || t[0] <= 1.0e-4
            || t[1] <= 1.0e-4
            || t[2] <= 1.0e-4
        {
            continue;
        }
        let slab = linear_srgb_to_oklab(s);
        let sc = (slab[1] * slab[1] + slab[2] * slab[2]).sqrt();
        if sc <= 0.08 {
            let w = f64::from(1.0 - sc / 0.08);
            lr_sum += w * (f64::from(t[0]) / f64::from(s[0])).log2();
            lg_sum += w * (f64::from(t[1]) / f64::from(s[1])).log2();
            lb_sum += w * (f64::from(t[2]) / f64::from(s[2])).log2();
            n_neut += w;
        }
    }
    let (wb_temp_delta, wb_tint_delta) = if n_neut > 1.0e-6 {
        let lr = lr_sum / n_neut;
        let lg = lg_sum / n_neut;
        let lb = lb_sum / n_neut;
        let conf = n_neut / (n_neut + 4.0);
        let t_stop = 0.5 * (lr - lb) * conf;
        let m_stop = (0.5 * (lr + lb) - lg) * conf;
        (
            (t_stop / 0.000_25).clamp(-2_000.0, 2_000.0) as f32,
            (m_stop / 0.006).clamp(-50.0, 50.0) as f32,
        )
    } else {
        (0.0, 0.0)
    };
    let wb = wb_gains(wb_temp_delta, wb_tint_delta);

    // 2. Median log2 exposure shift on midtones (bounded scratch).
    let ev_stride = samples.len().div_ceil(MAX_HEADROOM_SAMPLES).max(1);
    let mut ev_ratios = try_alloc_cap::<f32>(samples.len().div_ceil(ev_stride), budget)?;
    for &(s, t) in samples.iter().step_by(ev_stride) {
        let sy = rec709_luma([s[0] * wb[0], s[1] * wb[1], s[2] * wb[2]]);
        let ty = rec709_luma(t);
        if (0.02..=0.70).contains(&sy) && (0.02..=0.85).contains(&ty) {
            ev_ratios.push((ty / sy).log2());
        }
    }
    let ev_delta = if ev_ratios.len() >= 4 {
        ev_ratios.sort_unstable_by(f32::total_cmp);
        sorted_quantile(&ev_ratios, 0.5).clamp(-2.5, 2.5)
    } else {
        0.0
    };
    drop(ev_ratios);

    // 3. 4x4 ridge regression for OKLab lightness shaping + paired chroma scale.
    let ev = ev_delta.exp2();
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    let mut ata = [[0.0f64; 4]; 4];
    let mut atb = [0.0f64; 4];
    let mut l_cnt = 0.0f64;
    let mut cs_ct = 0.0f64;
    let mut cs_cs = 0.0f64;
    for &(s, t) in samples {
        let slab = linear_srgb_to_oklab([s[0] * gains[0], s[1] * gains[1], s[2] * gains[2]]);
        let tlab = linear_srgb_to_oklab(t);
        if slab[0] <= 1.05 {
            let basis = oklab_shape_basis(f64::from(slab[0]));
            let diff = f64::from(tlab[0] - slab[0]);
            for i in 0..4 {
                for j in 0..4 {
                    ata[i][j] += basis[i] * basis[j];
                }
                atb[i] += basis[i] * diff;
            }
            l_cnt += 1.0;
        }
        if (0.1..=0.9).contains(&slab[0]) {
            let cs = f64::from((slab[1] * slab[1] + slab[2] * slab[2]).sqrt());
            let ct = f64::from((tlab[1] * tlab[1] + tlab[2] * tlab[2]).sqrt());
            if cs >= 0.02 {
                cs_ct += cs * ct;
                cs_cs += cs * cs;
            }
        }
    }
    let mut shape = [0.0f64; 4];
    if l_cnt >= 4.0 {
        let reg = (0.02 * l_cnt).max(0.5);
        for (i, row) in ata.iter_mut().enumerate() {
            row[i] += reg;
        }
        if let Some(sol) = solve_4x4(ata, atb) {
            shape = [
                sol[0].clamp(-0.12, 0.15),
                sol[1].clamp(-0.20, 0.20),
                sol[2].clamp(-0.20, 0.25),
                sol[3].clamp(-0.40, 0.40),
            ];
            let mut shrink = 0;
            while !shape_is_monotonic(shape) && shrink < 16 {
                for v in &mut shape {
                    *v *= 0.8;
                }
                shrink += 1;
            }
            if !shape_is_monotonic(shape) {
                shape = [0.0; 4];
            }
        }
    }
    let c_reg = (0.002 * (samples.len() as f64)).max(0.05);
    let chroma_scale = (((cs_ct + c_reg) / (cs_cs + c_reg)) as f32).clamp(0.5, 1.6);

    let delta = EditDelta {
        ev_delta,
        wb_temp_delta,
        wb_tint_delta,
        black_lift: shape[0] as f32,
        shadow_lift: shape[1] as f32,
        highlight_protect: shape[2] as f32,
        contrast_delta: shape[3] as f32,
        chroma_scale,
    };

    // 4. Fit C1 highlight compression shoulder on bright post-edit samples.
    let ceiling = target_ceiling.clamp(0.25, 1.0);
    let hl_stride = samples.len().div_ceil(8_192).max(1);
    let mut bright =
        try_alloc_cap::<([f32; 3], [f32; 3])>(samples.len().div_ceil(hl_stride), budget)?;
    let mut has_excess = false;
    let thresh = 0.4 * ceiling;
    for &(s, t) in samples.iter().step_by(hl_stride) {
        let pe = apply_delta_pixel(s, gains, &delta);
        let pk = pe[0].max(pe[1]).max(pe[2]);
        if pk > ceiling + 0.01 || pk > 1.0 {
            has_excess = true;
        }
        if pk > thresh {
            bright.push((pe, t));
        }
    }

    let hc = if has_excess && !bright.is_empty() {
        let mut best_hc = HighlightCompression {
            knee: (0.72 * ceiling).clamp(0.05, ceiling - 0.02),
            ceiling,
            rolloff: 1.0,
            chroma_preserve: 0.65,
        };
        let mut best_err = f64::MAX;
        for kf in [0.45f32, 0.55, 0.65, 0.75, 0.85, 0.92] {
            let knee = (kf * ceiling).clamp(0.05, ceiling - 0.02);
            for rolloff in [0.75f32, 1.0, 1.5, 2.5] {
                let cand = HighlightCompression {
                    knee,
                    ceiling,
                    rolloff,
                    chroma_preserve: 0.65,
                };
                let mut err = 0.0f64;
                for &(pe, t) in &bright {
                    let c = cand.apply_rgb(pe);
                    for k in 0..3 {
                        let d = f64::from(c[k] - t[k]);
                        err += d * d;
                    }
                }
                if err < best_err {
                    best_err = err;
                    best_hc = cand;
                }
            }
        }
        best_hc
    } else {
        HighlightCompression {
            knee: (0.75 * ceiling).clamp(0.05, ceiling),
            ceiling,
            rolloff: 0.0,
            chroma_preserve: 0.65,
        }
    };

    Ok((delta, hc))
}

/// Weighted Pool Adjacent Violators Algorithm (isotonic non-decreasing fit).
fn pava_nondecreasing(vals: &mut [f64], weights: &[f64]) {
    let n = vals.len();
    if n <= 1 {
        return;
    }
    let mut blocks: Vec<(usize, f64, f64)> = Vec::with_capacity(n); // (len, w_sum, wy_sum)
    for (&v, &w) in vals.iter().zip(weights.iter()) {
        let wt = w.max(1.0e-12);
        blocks.push((1, wt, wt * v));
        while blocks.len() >= 2 {
            let m = blocks.len();
            let (l1, w1, s1) = blocks[m - 2];
            let (l2, w2, s2) = blocks[m - 1];
            if s1 / w1 <= s2 / w2 {
                break;
            }
            blocks[m - 2] = (l1 + l2, w1 + w2, s1 + s2);
            blocks.pop();
        }
    }
    let mut idx = 0;
    for (len, w, s) in blocks {
        let avg = s / w;
        for slot in &mut vals[idx..idx + len] {
            *slot = avg;
        }
        idx += len;
    }
}

/// Unweighted fixed-stack PAVA for a single 3D LUT scanline (`len <= MAX_FIT_LUT_SIZE`).
fn pava_line_f32(line: &mut [f32]) {
    let n = line.len();
    if n <= 1 {
        return;
    }
    let mut already_ok = true;
    for i in 1..n {
        if line[i] < line[i - 1] {
            already_ok = false;
            break;
        }
    }
    if already_ok {
        return;
    }
    let mut lens = [0usize; MAX_FIT_LUT_SIZE];
    let mut sums = [0.0f64; MAX_FIT_LUT_SIZE];
    let mut top = 0usize;
    for &v in line.iter() {
        lens[top] = 1;
        sums[top] = f64::from(v);
        top += 1;
        while top >= 2 {
            let a = sums[top - 2] / (lens[top - 2] as f64);
            let b = sums[top - 1] / (lens[top - 1] as f64);
            if a <= b {
                break;
            }
            lens[top - 2] += lens[top - 1];
            sums[top - 2] += sums[top - 1];
            top -= 1;
        }
    }
    let mut idx = 0;
    let mut prev = 0.0f32;
    for b in 0..top {
        let avg = ((sums[b] / (lens[b] as f64)) as f32)
            .clamp(0.0, 1.0)
            .max(prev);
        for slot in &mut line[idx..idx + lens[b]] {
            *slot = avg;
        }
        prev = avg;
        idx += lens[b];
    }
}

fn fit_tone_curve_1d(
    enc_pairs: &[([f32; 3], [f32; 3])],
    knots: usize,
    color_space: LutColorSpace,
    identity_weight: f64,
) -> ToneCurve1D {
    let last = knots - 1;
    let mut w_sum = vec![0.0f64; knots];
    let mut r_sum = vec![0.0f64; knots];
    for &(u, v) in enc_pairs {
        let yu = f64::from(rec709_luma(u).clamp(0.0, 1.0));
        let yv = f64::from(rec709_luma(v).clamp(0.0, 1.0));
        let chroma = f64::from(u[0].max(u[1]).max(u[2]) - u[0].min(u[1]).min(u[2]));
        let sw = 1.0 / (1.0 + 4.0 * chroma);
        let pos = yu * (last as f64);
        let i0 = (pos.floor() as usize).min(last - 1);
        let t = (pos - (i0 as f64)).clamp(0.0, 1.0);
        let d = yv - yu;
        w_sum[i0] += sw * (1.0 - t);
        r_sum[i0] += sw * (1.0 - t) * d;
        w_sum[i0 + 1] += sw * t;
        r_sum[i0 + 1] += sw * t * d;
    }

    let mut occ = 0usize;
    let mut w_tot = 0.0f64;
    for &w in &w_sum {
        if w > 1.0e-9 {
            occ += 1;
            w_tot += w;
        }
    }
    if occ == 0 {
        return ToneCurve1D::identity(color_space);
    }
    let w_mean = (w_tot / (occ as f64)).max(1.0e-9);
    let lam_s = 0.5 * ((last as f64) / 32.0);
    let lam_id = (identity_weight * 0.5).clamp(1.0e-4, 10.0);

    // Tridiagonal Thomas solve: (diag(c + lam_id) + lam_s * L_1d) r = c * d_bar.
    let mut c_wt = vec![0.0f64; knots];
    let mut diag = vec![0.0f64; knots];
    let mut rhs = vec![0.0f64; knots];
    for i in 0..knots {
        if w_sum[i] > 1.0e-9 {
            let ci = (w_sum[i] / w_mean).min(8.0);
            c_wt[i] = ci;
            rhs[i] = ci * (r_sum[i] / w_sum[i]);
        }
        let deg = if i == 0 || i == last { 1.0 } else { 2.0 };
        diag[i] = c_wt[i] + lam_id + deg * lam_s;
    }
    let mut cp = vec![0.0f64; knots];
    let mut dp = vec![0.0f64; knots];
    cp[0] = -lam_s / diag[0];
    dp[0] = rhs[0] / diag[0];
    for i in 1..knots {
        let denom = diag[i] - (-lam_s) * cp[i - 1];
        cp[i] = if i < last { -lam_s / denom } else { 0.0 };
        dp[i] = (rhs[i] - (-lam_s) * dp[i - 1]) / denom;
    }
    let mut res = vec![0.0f64; knots];
    res[last] = dp[last];
    for i in (0..last).rev() {
        res[i] = dp[i] - cp[i] * res[i + 1];
    }

    let mut ys = vec![0.0f64; knots];
    let mut pw = vec![0.0f64; knots];
    let inv = 1.0 / (last as f64);
    for i in 0..knots {
        let x = (i as f64) * inv;
        ys[i] = (x + res[i]).clamp(0.0, 1.0);
        pw[i] = c_wt[i] + lam_id;
    }
    pava_nondecreasing(&mut ys, &pw);

    let mut points = Vec::with_capacity(knots);
    let mut prev_y = 0.0f32;
    for (i, &y) in ys.iter().enumerate() {
        let x = ((i as f64) * inv) as f32;
        let yf = (y as f32).clamp(0.0, 1.0).max(prev_y);
        points.push([x, yf]);
        prev_y = yf;
    }
    ToneCurve1D {
        color_space,
        points,
    }
}

#[inline]
fn split_grid(u: f32, last: usize) -> (usize, f32) {
    let s = u.clamp(0.0, 1.0) * (last as f32);
    let i = s as usize;
    if i >= last {
        (last - 1, 1.0)
    } else {
        (i, (s - (i as f32)).clamp(0.0, 1.0))
    }
}

#[inline]
fn sample_grid_trilinear(grid: &[[f32; 3]], n: usize, u: [f32; 3]) -> [f32; 3] {
    let last = n - 1;
    let (ir, dr) = split_grid(u[0], last);
    let (ig, dg) = split_grid(u[1], last);
    let (ib, db) = split_grid(u[2], last);
    let oy = n;
    let oz = n * n;
    let base = ir + ig * oy + ib * oz;
    let c000 = grid[base];
    let c100 = grid[base + 1];
    let c010 = grid[base + oy];
    let c110 = grid[base + 1 + oy];
    let c001 = grid[base + oz];
    let c101 = grid[base + 1 + oz];
    let c011 = grid[base + oy + oz];
    let c111 = grid[base + 1 + oy + oz];
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let c00 = c000[k] * (1.0 - dr) + c100[k] * dr;
        let c10 = c010[k] * (1.0 - dr) + c110[k] * dr;
        let c01 = c001[k] * (1.0 - dr) + c101[k] * dr;
        let c11 = c011[k] * (1.0 - dr) + c111[k] * dr;
        let c0 = c00 * (1.0 - dg) + c10 * dg;
        let c1 = c01 * (1.0 - dg) + c11 * dg;
        out[k] = c0 * (1.0 - db) + c1 * db;
    }
    out
}

fn sor_sweep_3d(
    n: usize,
    c_wt: &[f32],
    rhs: &[[f32; 3]],
    delta: &mut [[f32; 3]],
    lam_s: f32,
    lam_id: f32,
    omega: f32,
) -> f32 {
    let oy = n;
    let oz = n * n;
    let last = n - 1;
    let om = 1.0 - omega;
    let mut max_diff = 0.0f32;
    for b in 0..n {
        for g in 0..n {
            let row_base = g * oy + b * oz;
            for r in 0..n {
                let idx = row_base + r;
                let mut nb = [0.0f32; 3];
                let mut deg = 0u32;
                if r > 0 {
                    let v = delta[idx - 1];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if r < last {
                    let v = delta[idx + 1];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if g > 0 {
                    let v = delta[idx - oy];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if g < last {
                    let v = delta[idx + oy];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if b > 0 {
                    let v = delta[idx - oz];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                if b < last {
                    let v = delta[idx + oz];
                    nb[0] += v[0];
                    nb[1] += v[1];
                    nb[2] += v[2];
                    deg += 1;
                }
                let inv_d = 1.0 / (c_wt[idx] + lam_id + (deg as f32) * lam_s);
                let cur = delta[idx];
                let rh = rhs[idx];
                let mut next = [0.0f32; 3];
                for k in 0..3 {
                    let gs = (rh[k] + lam_s * nb[k]) * inv_d;
                    let nv = om * cur[k] + omega * gs;
                    let diff = (nv - cur[k]).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    next[k] = nv;
                }
                delta[idx] = next;
            }
        }
    }
    max_diff
}

fn fit_look_aux_peak_bytes(lut_size: usize, sample_count: usize) -> u64 {
    let lut = lut_solver_peak_bytes(lut_size);
    let headroom = (sample_count.min(MAX_HEADROOM_SAMPLES) as u64) * 8;
    let bright = (sample_count.min(8_192) as u64) * 24;
    let look_proxy = (sample_count.min(MAX_LOOK_PROFILE_SAMPLES) as u64) * 32;
    let tone = (MAX_TONE_CURVE_KNOTS as u64) * 112;
    lut.max(headroom).max(bright).max(look_proxy).max(tone)
}

fn lut_solver_peak_bytes(lut_size: usize) -> u64 {
    let fine = (lut_size as u64) * (lut_size as u64) * (lut_size as u64);
    // `w_sum` (4) + `rhs` (12) + `delta` (12) + previous coarse grid (<= 12) = 40 B/node.
    fine * 40
}

fn fit_residual_lut_3d(
    pairs: &[([f32; 3], [f32; 3])],
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<(CubeLut, f32)> {
    let target_n = opts.lut_size;
    let mut levels = Vec::with_capacity(4);
    let mut m = 9usize;
    while m < target_n {
        levels.push(m);
        m = 2 * (m - 1) + 1;
    }
    levels.push(target_n);

    let mut prev_grid: Option<(usize, Vec<[f32; 3]>)> = None;
    let mut covered_frac = 0.0f32;

    for &n in &levels {
        let count = n * n * n;
        let last = n - 1;
        let oy = n;
        let oz = n * n;
        let mut w_sum = try_alloc_filled::<f32>(count, 0.0, budget)?;
        let mut d_sum = try_alloc_filled::<[f32; 3]>(count, [0.0; 3], budget)?;

        for &(u, v) in pairs {
            let base_r = match &prev_grid {
                Some((pn, pg)) => sample_grid_trilinear(pg, *pn, u),
                None => [0.0; 3],
            };
            let d = [
                (v[0] - u[0]) - base_r[0],
                (v[1] - u[1]) - base_r[1],
                (v[2] - u[2]) - base_r[2],
            ];
            let (ir, dr) = split_grid(u[0], last);
            let (ig, dg) = split_grid(u[1], last);
            let (ib, db) = split_grid(u[2], last);
            let base = ir + ig * oy + ib * oz;
            let (i1, i2, w0, w1, w2, w3) = tetra_weights_3d(1, oy, oz, dr, dg, db);
            for (idx, wt) in [
                (base, w0),
                (base + i1, w1),
                (base + i2, w2),
                (base + 1 + oy + oz, w3),
            ] {
                if wt > 0.0 {
                    w_sum[idx] += wt;
                    d_sum[idx][0] += wt * d[0];
                    d_sum[idx][1] += wt * d[1];
                    d_sum[idx][2] += wt * d[2];
                }
            }
        }

        let mut occ = 0usize;
        let mut w_tot = 0.0f64;
        for &w in &w_sum {
            if w > 1.0e-6 {
                occ += 1;
                w_tot += f64::from(w);
            }
        }
        if n == target_n {
            covered_frac = ((occ as f64) / (count as f64)) as f32;
        }

        let mut delta = try_alloc_filled::<[f32; 3]>(count, [0.0; 3], budget)?;
        if occ > 0 {
            let w_mean = (w_tot / (occ as f64)).max(1.0e-6) as f32;
            let mut min_d = [0.0f32; 3];
            let mut max_d = [0.0f32; 3];
            for i in 0..count {
                let w = w_sum[i];
                if w > 1.0e-6 {
                    let ci = (w / w_mean).min(8.0);
                    let inv_w = 1.0 / w;
                    let mean = [
                        d_sum[i][0] * inv_w,
                        d_sum[i][1] * inv_w,
                        d_sum[i][2] * inv_w,
                    ];
                    for k in 0..3 {
                        min_d[k] = min_d[k].min(mean[k]);
                        max_d[k] = max_d[k].max(mean[k]);
                    }
                    w_sum[i] = ci;
                    d_sum[i] = [ci * mean[0], ci * mean[1], ci * mean[2]];
                } else {
                    w_sum[i] = 0.0;
                    d_sum[i] = [0.0; 3];
                }
            }

            // Scale Laplacian & identity weights so physical correlation length
            // `h * sqrt(lam_s / lam_id)` stays invariant across grid levels.
            let scale = (last as f64) / 32.0;
            let lam_s = (opts.smoothness * scale) as f32;
            let lam_id = (opts.identity_weight / scale).max(1.0e-6) as f32;
            let max_iters = if n <= 17 { 120 } else { 90 };
            for _ in 0..max_iters {
                let diff = sor_sweep_3d(n, &w_sum, &d_sum, &mut delta, lam_s, lam_id, 1.45);
                if diff < 1.0e-5 {
                    break;
                }
            }
            // Two pure Gauss-Seidel sweeps + discrete-maximum-principle clamp
            // guarantee zero overshoot even if SOR terminates early.
            for _ in 0..2 {
                let _ = sor_sweep_3d(n, &w_sum, &d_sum, &mut delta, lam_s, lam_id, 1.0);
            }
            for cell in &mut delta {
                for k in 0..3 {
                    let v = cell[k];
                    cell[k] = if v.is_finite() {
                        v.clamp(min_d[k], max_d[k])
                    } else {
                        0.0
                    };
                }
            }
        }

        if let Some((pn, pg)) = prev_grid.take() {
            let inv = 1.0 / (last as f64);
            for b in 0..n {
                let bf = ((b as f64) * inv) as f32;
                for g in 0..n {
                    let gf = ((g as f64) * inv) as f32;
                    let row_base = g * oy + b * oz;
                    for r in 0..n {
                        let rf = ((r as f64) * inv) as f32;
                        let up = sample_grid_trilinear(&pg, pn, [rf, gf, bf]);
                        let cell = &mut delta[row_base + r];
                        cell[0] += up[0];
                        cell[1] += up[1];
                        cell[2] += up[2];
                    }
                }
            }
        }
        prev_grid = Some((n, delta));
    }

    let Some((n, mut entries)) = prev_grid else {
        return Err(ImgError::malformed(
            "residual LUT solver produced no grid",
            None,
        ));
    };
    let inv = 1.0 / ((n - 1) as f64);
    let oy = n;
    let oz = n * n;
    for b in 0..n {
        let bf = ((b as f64) * inv) as f32;
        for g in 0..n {
            let gf = ((g as f64) * inv) as f32;
            let row_base = g * oy + b * oz;
            for r in 0..n {
                let rf = ((r as f64) * inv) as f32;
                let cell = &mut entries[row_base + r];
                let r_out = (rf + cell[0]).clamp(0.0, 1.0);
                let g_out = (gf + cell[1]).clamp(0.0, 1.0);
                let b_out = (bf + cell[2]).clamp(0.0, 1.0);
                *cell = [
                    if r_out == 0.0 { 0.0 } else { r_out },
                    if g_out == 0.0 { 0.0 } else { g_out },
                    if b_out == 0.0 { 0.0 } else { b_out },
                ];
            }
        }
    }

    if opts.enforce_monotonic {
        let mut line = [0.0f32; MAX_FIT_LUT_SIZE];
        // R monotonic along r axis.
        for b in 0..n {
            for g in 0..n {
                let base = g * oy + b * oz;
                for r in 0..n {
                    line[r] = entries[base + r][0];
                }
                pava_line_f32(&mut line[..n]);
                for r in 0..n {
                    entries[base + r][0] = line[r];
                }
            }
        }
        // G monotonic along g axis.
        for b in 0..n {
            for r in 0..n {
                let base = r + b * oz;
                for g in 0..n {
                    line[g] = entries[base + g * oy][1];
                }
                pava_line_f32(&mut line[..n]);
                for g in 0..n {
                    entries[base + g * oy][1] = line[g];
                }
            }
        }
        // B monotonic along b axis.
        for g in 0..n {
            for r in 0..n {
                let base = r + g * oy;
                for b in 0..n {
                    line[b] = entries[base + b * oz][2];
                }
                pava_line_f32(&mut line[..n]);
                for b in 0..n {
                    entries[base + b * oz][2] = line[b];
                }
            }
        }
    }

    let lut = CubeLut::from_3d(n, [0.0; 3], [1.0; 3], entries, budget)?
        .with_color_space(Some(opts.color_space));
    Ok((lut, covered_frac))
}

fn fit_look_from_linear_samples(
    mut samples: Vec<([f32; 3], [f32; 3])>,
    target_look_override: Option<LookProfile>,
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<FittedLook> {
    if samples.len() < opts.min_samples {
        return Err(ImgError::malformed_bounds(
            "insufficient valid paired samples to fit look profile",
            None,
            opts.min_samples as u64,
            samples.len() as u64,
        ));
    }

    let sample_bytes = (samples.len() as u64) * 24;
    let peak_bytes = sample_bytes
        .checked_add(fit_look_aux_peak_bytes(opts.lut_size, samples.len()))
        .ok_or_else(|| ImgError::overflow("fit_look_peak_bytes", None, None))?;
    budget.check_alloc_bytes(peak_bytes)?;

    let src_headroom = measure_headroom_iter(
        samples.len(),
        samples.iter().map(|p| p.0),
        opts.clip_threshold,
        budget,
    )?;
    let tgt_headroom = measure_headroom_iter(
        samples.len(),
        samples.iter().map(|p| p.1),
        opts.clip_threshold,
        budget,
    )?;

    let lut_ref = CreativeLutRef {
        digest: None,
        color_space: opts.color_space,
        interpolation: ClutInterpolation::Tetrahedral,
        strength: 1.0,
    };

    let target_look = match target_look_override {
        Some(lp) => lp,
        None => {
            let stride = samples.len().div_ceil(MAX_LOOK_PROFILE_SAMPLES).max(1);
            let cap = samples.len().div_ceil(stride);
            budget.check_alloc_bytes(sample_bytes.saturating_add((cap as u64) * 32))?;
            let mut proxy = try_alloc_cap::<[f32; 3]>(cap, budget)?;
            for &(_, t) in samples.iter().step_by(stride) {
                proxy.push(t);
            }
            look_profile_from_rgb_samples(&proxy)
        }
    }
    .with_creative_lut(Some(lut_ref));

    let target_ceiling = tgt_headroom.peak_p999.clamp(0.25, 1.0);
    let (edit_delta, highlight_compression) = if opts.fit_parametric {
        fit_parametric_edit(&samples, target_ceiling, budget)?
    } else {
        (
            EditDelta::identity(),
            HighlightCompression {
                knee: (0.75 * target_ceiling).clamp(0.05, target_ceiling),
                ceiling: target_ceiling,
                rolloff: 0.0,
                chroma_preserve: 0.65,
            },
        )
    };

    // Peel Stage 2 in place and convert both sides into Stage 4 working space.
    let ev = edit_delta.ev_delta.exp2();
    let wb = wb_gains(edit_delta.wb_temp_delta, edit_delta.wb_tint_delta);
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    for (s, t) in &mut samples {
        let s2 = highlight_compression.apply_rgb(apply_delta_pixel(*s, gains, &edit_delta));
        let se = encode_rgb(
            [
                s2[0].clamp(0.0, 1.0),
                s2[1].clamp(0.0, 1.0),
                s2[2].clamp(0.0, 1.0),
            ],
            opts.color_space,
        );
        let te = encode_rgb(*t, opts.color_space);
        *s = [
            se[0].clamp(0.0, 1.0),
            se[1].clamp(0.0, 1.0),
            se[2].clamp(0.0, 1.0),
        ];
        *t = [
            te[0].clamp(0.0, 1.0),
            te[1].clamp(0.0, 1.0),
            te[2].clamp(0.0, 1.0),
        ];
    }

    // Peel Stage 4a: monotonic 1D tone curve.
    let tone_curve = fit_tone_curve_1d(
        &samples,
        opts.tone_curve_knots,
        opts.color_space,
        opts.identity_weight,
    );
    for (s, _) in &mut samples {
        *s = [
            tone_curve.eval(s[0]),
            tone_curve.eval(s[1]),
            tone_curve.eval(s[2]),
        ];
    }

    // Fit Stage 4b: coarse-to-fine regularized residual 3D CubeLut.
    let sample_count = samples.len() as u64;
    let (residual_lut, covered_cell_fraction) = fit_residual_lut_3d(&samples, opts, budget)?;

    let raw_edit = RawEditStage {
        target_highlight_ceiling: target_ceiling,
        edit_delta,
        highlight_compression,
        target_look,
        reference_source_headroom: src_headroom,
        target_headroom: tgt_headroom,
    };
    let color_grade = ColorGradeStage {
        lut_size: opts.lut_size,
        lut_color_space: opts.color_space,
        covered_cell_fraction,
        sample_count,
        tone_curve,
        residual_lut: Some(lut_ref),
    };
    raw_edit.validate()?;
    color_grade.validate()?;

    Ok(FittedLook {
        raw_edit,
        color_grade,
        residual_lut,
        spatial: SpatialStages::default(),
    })
}

#[inline]
fn sanitize_fit_pair(
    src_lin: [f32; 3],
    tgt: [f32; 3],
    tgt_cs: LutColorSpace,
) -> Option<([f32; 3], [f32; 3])> {
    if src_lin.iter().any(|v| !v.is_finite()) || tgt.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let s = [
        src_lin[0].clamp(0.0, MAX_LINEAR_SRC),
        src_lin[1].clamp(0.0, MAX_LINEAR_SRC),
        src_lin[2].clamp(0.0, MAX_LINEAR_SRC),
    ];
    let td = decode_rgb(
        [
            tgt[0].clamp(0.0, 1.0),
            tgt[1].clamp(0.0, 1.0),
            tgt[2].clamp(0.0, 1.0),
        ],
        tgt_cs,
    );
    let t = [
        td[0].clamp(0.0, 1.0),
        td[1].clamp(0.0, 1.0),
        td[2].clamp(0.0, 1.0),
    ];
    Some((s, t))
}

/// Fit a factored Stage 2 + Stage 4 look from paired linear-sRGB source patches
/// and target RGB patches (e.g. chart sweeps or color-cube samples).
pub fn fit_look_from_patches(
    source_linear: &[[f32; 3]],
    target: &[[f32; 3]],
    target_color_space: LutColorSpace,
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<FittedLook> {
    budget.validate()?;
    opts.validate()?;
    if source_linear.len() != target.len() {
        return Err(ImgError::malformed_bounds(
            "fit_look_from_patches source and target lengths differ",
            None,
            target.len() as u64,
            source_linear.len() as u64,
        ));
    }
    if source_linear.len() < opts.min_samples {
        return Err(ImgError::malformed_bounds(
            "insufficient paired patches to fit look profile",
            None,
            opts.min_samples as u64,
            source_linear.len() as u64,
        ));
    }
    let stride = source_linear.len().div_ceil(MAX_TOTAL_FIT_SAMPLES).max(1);
    let cap = source_linear.len().div_ceil(stride);
    let peak = (cap as u64)
        .checked_mul(24)
        .and_then(|b| b.checked_add(fit_look_aux_peak_bytes(opts.lut_size, cap)))
        .ok_or_else(|| ImgError::overflow("fit_look_patch_bytes", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let mut samples = try_alloc_cap::<([f32; 3], [f32; 3])>(cap, budget)?;
    for (&s, &t) in source_linear.iter().zip(target.iter()).step_by(stride) {
        if let Some(pair) = sanitize_fit_pair(s, t, target_color_space) {
            samples.push(pair);
        }
    }
    fit_look_from_linear_samples(samples, None, opts, budget)
}

/// Fit a factored Stage 2 + Stage 4 look from `1` or more aligned
/// `(source_linear, target)` `RGBA_F32` image pairs (single-pair reference,
/// multi-EV sweep, or color-cube captures).
pub fn fit_look_from_pairs(
    pairs: &[AlignedImagePair<'_>],
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<FittedLook> {
    budget.validate()?;
    opts.validate()?;
    if pairs.is_empty() {
        return Err(ImgError::malformed(
            "fit_look_from_pairs requires at least one image pair",
            None,
        ));
    }
    let per_pair_cap = opts
        .max_samples_per_pair
        .min((MAX_TOTAL_FIT_SAMPLES / pairs.len()).max(1));
    let mut total_cap = 0usize;
    let mut all_linear_targets = true;
    for pair in pairs {
        let _ = budget.check_dimensions(pair.width, pair.height)?;
        let n = check_rgba_slice(
            pair.width,
            pair.height,
            pair.source_linear.len(),
            "fit_look source",
        )?;
        let _ = check_rgba_slice(
            pair.width,
            pair.height,
            pair.target.len(),
            "fit_look target",
        )?;
        let stride = n.div_ceil(per_pair_cap).max(1);
        total_cap = total_cap.saturating_add(n.div_ceil(stride));
        if pair.target_color_space != LutColorSpace::LinearSrgb {
            all_linear_targets = false;
        }
    }
    total_cap = total_cap.min(MAX_TOTAL_FIT_SAMPLES);
    let peak = (total_cap as u64)
        .checked_mul(24)
        .and_then(|b| b.checked_add(fit_look_aux_peak_bytes(opts.lut_size, total_cap)))
        .ok_or_else(|| ImgError::overflow("fit_look_pair_bytes", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let target_look_override = if all_linear_targets {
        let mut refs = try_alloc_cap::<(u32, u32, &[[f32; 4]])>(pairs.len(), budget)?;
        for p in pairs {
            refs.push((p.width, p.height, p.target));
        }
        Some(extract_look_profile_from_refs(&refs, budget)?)
    } else {
        None
    };

    let mut samples = try_alloc_cap::<([f32; 3], [f32; 3])>(total_cap, budget)?;
    for pair in pairs {
        let n = pair.source_linear.len();
        let stride = n.div_ceil(per_pair_cap).max(1);
        for (s, t) in pair
            .source_linear
            .iter()
            .zip(pair.target.iter())
            .step_by(stride)
        {
            if samples.len() >= total_cap {
                break;
            }
            if let Some(sp) = sanitize_fit_pair(
                [s[0], s[1], s[2]],
                [t[0], t[1], t[2]],
                pair.target_color_space,
            ) {
                samples.push(sp);
            }
        }
    }
    let mut fitted = fit_look_from_linear_samples(samples, target_look_override, opts, budget)?;
    if opts.fit_spatial {
        peel_spatial_stages_for_pairs(pairs, &mut fitted, opts, per_pair_cap, total_cap, budget)?;
    }
    Ok(fitted)
}

fn resolve_adaptive_delta(
    raw_edit: &RawEditStage,
    src_headroom: &HeadroomStats,
    mode: AdaptiveApplyMode,
    opts: &StyleApplyOptions,
) -> (EditDelta, f32) {
    let mut delta = raw_edit.edit_delta;
    if mode != AdaptiveApplyMode::SceneAdaptive {
        return (delta, 0.0);
    }
    let ref_h = &raw_edit.reference_source_headroom;
    let mut adapt_ev = 0.0f32;
    if ref_h.luma_p50 > 1.0e-4 && src_headroom.luma_p50 > 1.0e-4 {
        let raw_shift = ref_h.luma_p50.log2() - src_headroom.luma_p50.log2();
        if raw_shift.is_finite() {
            adapt_ev = (raw_shift * opts.exposure_adapt_strength)
                .clamp(-opts.max_adaptive_ev, opts.max_adaptive_ev);
            delta.ev_delta = (delta.ev_delta + adapt_ev).clamp(-12.0, 12.0);
        }
    }
    let shifted_p05 = f64::from(src_headroom.luma_p05.max(0.0)) * f64::from(adapt_ev).exp2();
    let ref_p05 = f64::from(ref_h.luma_p05.max(0.0));
    let sh_diff = (ref_p05.cbrt() - shifted_p05.cbrt()) * f64::from(opts.shadow_adapt_strength);
    let mut sh_step = if sh_diff.is_finite() {
        sh_diff.clamp(-0.15, 0.20) as f32
    } else {
        0.0
    };
    for _ in 0..8 {
        let cand = (raw_edit.edit_delta.shadow_lift + sh_step).clamp(-0.25, 0.25);
        if shape_is_monotonic([
            f64::from(delta.black_lift),
            f64::from(cand),
            f64::from(delta.highlight_protect),
            f64::from(delta.contrast_delta),
        ]) {
            delta.shadow_lift = cand;
            break;
        }
        sh_step *= 0.5;
    }
    (delta, adapt_ev)
}

fn resolve_adaptive_compression(
    raw_edit: &RawEditStage,
    post_peak_p999: f32,
    post_peak_max: f32,
    mode: AdaptiveApplyMode,
    opts: &StyleApplyOptions,
) -> HighlightCompression {
    let base = raw_edit.highlight_compression;
    if mode == AdaptiveApplyMode::Static {
        return base;
    }
    let ceiling = raw_edit.target_highlight_ceiling.clamp(0.1, 1.0);
    if post_peak_max <= ceiling && base.is_off() {
        return base;
    }
    let strength = opts.highlight_adapt_strength;
    let excess_ev = if post_peak_p999 > ceiling && post_peak_p999.is_finite() {
        (post_peak_p999.log2() - ceiling.log2()).clamp(0.0, 3.0)
    } else {
        0.0
    };
    let max_knee = (ceiling - 0.02).max(0.05);
    let base_knee = if base.is_off() {
        (ceiling * 0.72).clamp(0.05, max_knee)
    } else {
        base.knee.clamp(0.05, max_knee)
    };
    let base_rolloff = if base.is_off() { 1.25 } else { base.rolloff };
    let knee = (base_knee * (1.0 - 0.18 * excess_ev * strength)).clamp(0.05, max_knee);
    let rolloff = (base_rolloff / (1.0 + 0.25 * excess_ev * strength)).clamp(0.5, 4.0);
    HighlightCompression {
        knee,
        ceiling,
        rolloff,
        chroma_preserve: base.chroma_preserve,
    }
}

/// Bundled Stage 2 + Stage 4 inputs for [`apply_look_stages_rgba_f32`] and
/// [`apply_style_stages_rgba_f32`].
#[derive(Debug, Clone, Copy)]
pub struct LookStageApply<'a> {
    pub raw_edit: &'a RawEditStage,
    pub color_grade: &'a ColorGradeStage,
    pub residual_lut: Option<&'a CubeLut>,
    pub default_mode: AdaptiveApplyMode,
    pub options: StyleApplyOptions,
}

fn resolve_stage4_lut<'a>(
    color_grade: &ColorGradeStage,
    residual_lut: Option<&'a CubeLut>,
) -> ImgResult<Option<(&'a CubeLut, LutApplyOptions)>> {
    match (color_grade.residual_lut, residual_lut) {
        (Some(_), None) => Err(ImgError::malformed(
            "ColorGradeStage references a residual LUT, but no CubeLut was supplied",
            None,
        )),
        (Some(r), Some(lut)) => {
            let opts = r.to_apply_options();
            opts.validate()?;
            Ok(Some((lut, opts)))
        }
        (None, Some(lut)) => Ok(Some((
            lut,
            LutApplyOptions {
                interpolation: ClutInterpolation::Tetrahedral,
                color_space: color_grade.lut_color_space,
                strength: 1.0,
            },
        ))),
        (None, None) => Ok(None),
    }
}

/// Apply Stage 2 (parametric edit + optional scene-adaptive highlight
/// compression) and Stage 4 (monotonic 1D tone curve + residual 3D [`CubeLut`])
/// in place to a linear sRGB `RGBA_F32` image, preserving alpha.
///
/// Validates all inputs and LUT presence before mutating `rgba`. Does not
/// verify [`CreativeLutRef::digest`]; callers should check it beforehand via
/// [`CreativeLutRef::matches_digest`].
pub fn apply_look_stages_rgba_f32(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    apply: &LookStageApply<'_>,
    budget: &ResourceBudget,
) -> ImgResult<LookApplyReport> {
    apply_style_stages_rgba_f32(
        width,
        height,
        rgba,
        apply,
        &SpatialStages::default(),
        budget,
    )
}

/// Apply Stages 2–6 in physical ISP order in place to a linear sRGB `RGBA_F32`
/// image, preserving alpha:
/// Stage 2 (`raw_edit` + adaptive highlight compression) → Stage 3a
/// ([`VignetteStage`]) → Stage 3b ([`HalationStage`]) → Stage 4
/// (`color_grade` tone curve + residual 3D [`CubeLut`]) → Stage 5a
/// ([`ClarityStage`]) → Stage 5b ([`SharpenStage`]) → Stage 6 ([`GrainStage`]).
///
/// Validates all inputs, LUT presence, and peak spatial scratch budget before
/// mutating `rgba`. Does not verify [`CreativeLutRef::digest`]; callers should
/// check it beforehand via [`CreativeLutRef::matches_digest`].
pub fn apply_style_stages_rgba_f32(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    apply: &LookStageApply<'_>,
    spatial: &SpatialStages,
    budget: &ResourceBudget,
) -> ImgResult<LookApplyReport> {
    budget.validate()?;
    apply.raw_edit.validate()?;
    apply.color_grade.validate()?;
    apply.options.validate()?;
    spatial.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let _ = check_rgba_slice(width, height, rgba.len(), "apply_look_stages")?;

    let active_lut = resolve_stage4_lut(apply.color_grade, apply.residual_lut)?;
    let w = width as usize;
    let h = height as usize;
    let spatial_peak = spatial_apply_peak_scratch_bytes(w, h, spatial)?;
    if spatial_peak > 0 {
        budget.check_alloc_bytes(spatial_peak)?;
    }

    let mode = apply.options.mode.unwrap_or(apply.default_mode);
    let clip_t = apply.options.clip_threshold;
    let source_headroom = measure_headroom_rgba_f32(width, height, rgba, clip_t, budget)?;
    let (delta, adapt_ev) =
        resolve_adaptive_delta(apply.raw_edit, &source_headroom, mode, &apply.options);

    let ev = delta.ev_delta.exp2();
    let wb = wb_gains(delta.wb_temp_delta, delta.wb_tint_delta);
    let gains = [wb[0] * ev, wb[1] * ev, wb[2] * ev];
    for px in rgba.iter_mut() {
        let src = [
            sanitize_nonneg_f32(px[0]).min(MAX_APPLY_LINEAR),
            sanitize_nonneg_f32(px[1]).min(MAX_APPLY_LINEAR),
            sanitize_nonneg_f32(px[2]).min(MAX_APPLY_LINEAR),
        ];
        let ed = apply_delta_pixel(src, gains, &delta);
        px[0] = ed[0];
        px[1] = ed[1];
        px[2] = ed[2];
    }

    let hc = if mode == AdaptiveApplyMode::Static {
        apply.raw_edit.highlight_compression
    } else {
        let post_h = measure_headroom_rgba_f32(width, height, rgba, clip_t, budget)?;
        resolve_adaptive_compression(
            apply.raw_edit,
            post_h.peak_p999,
            post_h.peak_max,
            mode,
            &apply.options,
        )
    };

    let active_vig = spatial.vignette.filter(|v| !v.is_identity());
    let active_hal = spatial.halation.filter(|hl| !hl.is_identity());
    if active_vig.is_none() && active_hal.is_none() {
        for px in rgba.iter_mut() {
            let s2 = hc.apply_rgb([px[0], px[1], px[2]]);
            let out = apply_stage4_pixel(s2, &apply.color_grade.tone_curve, active_lut);
            px[0] = out[0];
            px[1] = out[1];
            px[2] = out[2];
        }
    } else {
        for px in rgba.iter_mut() {
            let s2 = hc.apply_rgb([px[0], px[1], px[2]]);
            px[0] = s2[0];
            px[1] = s2[1];
            px[2] = s2[2];
        }
        if let Some(ref vig) = active_vig {
            apply_vignette_unchecked(w, h, rgba, vig);
        }
        if let Some(ref hal) = active_hal {
            apply_halation_unchecked(w, h, rgba, hal, budget)?;
        }
        for px in rgba.iter_mut() {
            let out = apply_stage4_pixel(
                [px[0], px[1], px[2]],
                &apply.color_grade.tone_curve,
                active_lut,
            );
            px[0] = out[0];
            px[1] = out[1];
            px[2] = out[2];
        }
    }

    if let Some(ref clarity) = spatial.clarity.filter(|c| !c.is_identity()) {
        apply_clarity_unchecked(w, h, rgba, clarity, budget)?;
    }
    if let Some(ref sharpen) = spatial.sharpen.filter(|s| !s.is_identity()) {
        apply_sharpen_unchecked(w, h, rgba, sharpen, budget)?;
    }
    if let Some(ref grain) = spatial.grain.filter(|g| !g.is_identity()) {
        apply_grain_unchecked(w, h, rgba, grain, apply.options.grain_seed);
    }

    let output_headroom = measure_headroom_rgba_f32(width, height, rgba, clip_t, budget)?;
    Ok(LookApplyReport {
        mode,
        adaptive_ev_offset: adapt_ev,
        source_headroom,
        applied_edit_delta: delta,
        applied_highlight_compression: hc,
        output_headroom,
    })
}

// ============================================================================
// Stages 3, 5 & 6: Spatial & Texture Stage Schemas & Streaming Operators
// ============================================================================

const fn default_true() -> bool {
    true
}

const fn default_center_f32() -> [f32; 2] {
    [0.5, 0.5]
}

const fn default_halation_tint() -> [f32; 3] {
    [1.0, 0.25, 0.05]
}

const fn default_one_f32() -> f32 {
    1.0
}

const fn default_clarity_radius() -> f32 {
    8.0
}

const fn default_clarity_eps() -> f32 {
    0.04
}

const fn default_bloom_threshold() -> f32 {
    0.85
}

/// Stage 3a: radial optical vignette parameters (`1 + k2 * r^2 + k4 * r^4`),
/// applied in linear sRGB where `r` is the isotropic distance from `center`
/// normalized by the frame half-diagonal (`r = 1` at the corners for
/// `center = [0.5, 0.5]`). The resulting gain is clamped to `[0.0, 5.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VignetteStage {
    #[serde(default)]
    pub k2: f32,
    #[serde(default)]
    pub k4: f32,
    #[serde(default = "default_center_f32")]
    pub center: [f32; 2],
}

impl Default for VignetteStage {
    fn default() -> Self {
        Self {
            k2: 0.0,
            k4: 0.0,
            center: default_center_f32(),
        }
    }
}

impl VignetteStage {
    /// Return `true` when this stage is an exact no-op.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.k2 == 0.0 && self.k4 == 0.0
    }

    /// Validate finiteness and parameter bounds (`k2, k4 in [-2, 2]`,
    /// `center in [0, 1]`).
    pub fn validate(&self) -> ImgResult<()> {
        if !self.k2.is_finite()
            || !self.k4.is_finite()
            || !self.center[0].is_finite()
            || !self.center[1].is_finite()
            || !(-2.0..=2.0).contains(&self.k2)
            || !(-2.0..=2.0).contains(&self.k4)
            || !(0.0..=1.0).contains(&self.center[0])
            || !(0.0..=1.0).contains(&self.center[1])
        {
            return Err(ImgError::malformed(
                "VignetteStage parameters must be finite (k2/k4 in [-2, 2], center in [0, 1])",
                None,
            ));
        }
        Ok(())
    }

    #[inline]
    fn gain_at_r2(&self, r2: f64) -> f32 {
        let g = 1.0 + r2 * (f64::from(self.k2) + r2 * f64::from(self.k4));
        if g.is_finite() {
            g.clamp(0.0, MAX_VIGNETTE_GAIN) as f32
        } else {
            1.0
        }
    }
}

/// Stage 3b: thresholded linear-light highlight bloom and halation parameters.
///
/// Radii are Gaussian standard deviations in pixels (`0..=MAX_HALATION_RADIUS`,
/// evaluated with [`gaussian_kernel_1d`], which clamps kernel half-width to
/// `1..=64`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HalationStage {
    #[serde(default = "default_bloom_threshold")]
    pub threshold: f32,
    #[serde(default)]
    pub bloom_strength: f32,
    #[serde(default)]
    pub bloom_radius: f32,
    #[serde(default)]
    pub halation_strength: f32,
    #[serde(default)]
    pub halation_radius: f32,
    #[serde(default = "default_halation_tint")]
    pub tint: [f32; 3],
}

impl Default for HalationStage {
    fn default() -> Self {
        Self {
            threshold: default_bloom_threshold(),
            bloom_strength: 0.0,
            bloom_radius: 0.0,
            halation_strength: 0.0,
            halation_radius: 0.0,
            tint: default_halation_tint(),
        }
    }
}

impl HalationStage {
    /// Return `true` when both bloom and halation are disabled.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        (self.bloom_strength == 0.0 || self.bloom_radius == 0.0)
            && (self.halation_strength == 0.0 || self.halation_radius == 0.0)
    }

    #[inline]
    const fn bloom_active(&self) -> bool {
        self.bloom_strength > 0.0 && self.bloom_radius > 0.0
    }

    #[inline]
    const fn halation_active(&self) -> bool {
        self.halation_strength > 0.0 && self.halation_radius > 0.0
    }

    /// Validate finiteness and bounds (`threshold in [0, MAX_HALATION_THRESHOLD]`,
    /// strengths in `[0, 2]`, radii in `[0, MAX_HALATION_RADIUS]`, `tint` in
    /// `[0, 4]`).
    pub fn validate(&self) -> ImgResult<()> {
        let vals = [
            self.threshold,
            self.bloom_strength,
            self.bloom_radius,
            self.halation_strength,
            self.halation_radius,
            self.tint[0],
            self.tint[1],
            self.tint[2],
        ];
        if vals.iter().any(|&v| !v.is_finite() || v < 0.0)
            || self.threshold > MAX_HALATION_THRESHOLD
            || self.bloom_strength > 2.0
            || self.halation_strength > 2.0
            || self.bloom_radius > MAX_HALATION_RADIUS
            || self.halation_radius > MAX_HALATION_RADIUS
            || self.tint.iter().any(|&v| v > 4.0)
        {
            return Err(ImgError::malformed(
                "HalationStage parameters must be finite and within valid bounds (threshold in [0, 64], strengths in [0, 2], radii in [0, 64], tint in [0, 4])",
                None,
            ));
        }
        Ok(())
    }
}

/// Stage 5a: edge-preserving mid-frequency local contrast (Clarity) parameters,
/// applied as a Gaussian-weighted self-guided filter on `OKLab` lightness `L`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClarityStage {
    #[serde(default)]
    pub amount: f32,
    #[serde(default = "default_clarity_radius")]
    pub radius: f32,
    #[serde(default = "default_clarity_eps")]
    pub edge_eps: f32,
}

impl Default for ClarityStage {
    fn default() -> Self {
        Self {
            amount: 0.0,
            radius: default_clarity_radius(),
            edge_eps: default_clarity_eps(),
        }
    }
}

impl ClarityStage {
    /// Return `true` when this stage is an exact no-op.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.amount == 0.0 || self.radius == 0.0
    }

    /// Validate finiteness and bounds (`amount in [-1, 2]`,
    /// `radius in [0, MAX_CLARITY_RADIUS]`, `edge_eps in (0, MAX_CLARITY_EDGE_EPS]`).
    pub fn validate(&self) -> ImgResult<()> {
        if !self.amount.is_finite()
            || !(-1.0..=2.0).contains(&self.amount)
            || !self.radius.is_finite()
            || !(0.0..=MAX_CLARITY_RADIUS).contains(&self.radius)
            || !self.edge_eps.is_finite()
            || self.edge_eps <= 0.0
            || self.edge_eps > MAX_CLARITY_EDGE_EPS
        {
            return Err(ImgError::malformed(
                "ClarityStage requires amount in [-1, 2], radius in [0, 64], and edge_eps in (0, 16]",
                None,
            ));
        }
        Ok(())
    }
}

/// Stage 5b: high-frequency acutance / sharpening (or softness) parameters,
/// applied as a thresholded separable Gaussian unsharp mask on `OKLab`
/// lightness `L`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SharpenStage {
    #[serde(default)]
    pub amount: f32,
    #[serde(default = "default_one_f32")]
    pub radius: f32,
    #[serde(default)]
    pub threshold: f32,
}

impl Default for SharpenStage {
    fn default() -> Self {
        Self {
            amount: 0.0,
            radius: 1.0,
            threshold: 0.0,
        }
    }
}

impl SharpenStage {
    /// Return `true` when this stage is an exact no-op.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.amount == 0.0 || self.radius == 0.0
    }

    /// Validate finiteness and bounds (`amount in [-1, 3]`,
    /// `radius in [0, MAX_SHARPEN_RADIUS]`, `threshold in [0, 1]`).
    pub fn validate(&self) -> ImgResult<()> {
        if !self.amount.is_finite()
            || !(-1.0..=3.0).contains(&self.amount)
            || !self.radius.is_finite()
            || !(0.0..=MAX_SHARPEN_RADIUS).contains(&self.radius)
            || !self.threshold.is_finite()
            || !(0.0..=1.0).contains(&self.threshold)
        {
            return Err(ImgError::malformed(
                "SharpenStage requires amount in [-1, 3], radius in [0, 16], and threshold in [0, 1]",
                None,
            ));
        }
        Ok(())
    }
}

/// Stage 6: deterministic luminance-keyed film grain / texture parameters,
/// applied in perceptual sRGB `[0, 1]` using a smooth quadratic Bernstein
/// envelope `(1-y)^2 * shadow_weight + 2*y*(1-y) * midtone_weight + y^2 * highlight_weight`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrainStage {
    #[serde(default)]
    pub strength: f32,
    #[serde(default = "default_one_f32")]
    pub size: f32,
    #[serde(default = "default_one_f32")]
    pub shadow_weight: f32,
    #[serde(default = "default_one_f32")]
    pub midtone_weight: f32,
    #[serde(default = "default_one_f32")]
    pub highlight_weight: f32,
    #[serde(default)]
    pub chroma_ratio: f32,
    /// Deterministic PRNG seed (`u32` for lossless TOML `i64` and JSON parity).
    #[serde(default)]
    pub seed: u32,
}

impl Default for GrainStage {
    fn default() -> Self {
        Self {
            strength: 0.0,
            size: 1.0,
            shadow_weight: 1.0,
            midtone_weight: 1.0,
            highlight_weight: 1.0,
            chroma_ratio: 0.0,
            seed: 0,
        }
    }
}

impl GrainStage {
    /// Return `true` when this stage is an exact no-op.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.strength == 0.0
    }

    /// Validate finiteness and parameter bounds.
    pub fn validate(&self) -> ImgResult<()> {
        let weights = [
            self.shadow_weight,
            self.midtone_weight,
            self.highlight_weight,
        ];
        if !self.strength.is_finite()
            || !(0.0..=1.0).contains(&self.strength)
            || !self.size.is_finite()
            || !(0.25..=16.0).contains(&self.size)
            || !self.chroma_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.chroma_ratio)
            || weights
                .iter()
                .any(|&w| !w.is_finite() || !(0.0..=4.0).contains(&w))
        {
            return Err(ImgError::malformed(
                "GrainStage parameters must be finite and within valid bounds",
                None,
            ));
        }
        Ok(())
    }

    #[inline]
    fn sigma_at_luma(&self, y: f32) -> f32 {
        let [ws, wm, wh] = grain_luma_basis(f64::from(y.clamp(0.0, 1.0)));
        let env = ws * f64::from(self.shadow_weight)
            + wm * f64::from(self.midtone_weight)
            + wh * f64::from(self.highlight_weight);
        (f64::from(self.strength) * env) as f32
    }
}

/// Optional spatial and texture stages (Stages 3, 5 & 6) of the 6-stage
/// sequential-peel style pipeline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SpatialStages {
    /// Stage 3a: radial optical vignette.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vignette: Option<VignetteStage>,
    /// Stage 3b: thresholded linear-light bloom and halation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halation: Option<HalationStage>,
    /// Stage 5a: edge-preserving mid-frequency local contrast.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clarity: Option<ClarityStage>,
    /// Stage 5b: high-frequency acutance / sharpening (or softness).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sharpen: Option<SharpenStage>,
    /// Stage 6: deterministic luminance-keyed film grain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<GrainStage>,
}

impl SpatialStages {
    /// Return `true` when every spatial stage is absent or identity.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.vignette.is_none_or(|v| v.is_identity())
            && self.halation.is_none_or(|h| h.is_identity())
            && self.clarity.is_none_or(|c| c.is_identity())
            && self.sharpen.is_none_or(|s| s.is_identity())
            && self.grain.is_none_or(|g| g.is_identity())
    }

    /// Validate every present spatial stage.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some(ref v) = self.vignette {
            v.validate()?;
        }
        if let Some(ref h) = self.halation {
            h.validate()?;
        }
        if let Some(ref c) = self.clarity {
            c.validate()?;
        }
        if let Some(ref s) = self.sharpen {
            s.validate()?;
        }
        if let Some(ref g) = self.grain {
            g.validate()?;
        }
        Ok(())
    }

    /// Return the exact peak transient heap scratch bytes required to apply
    /// these validated spatial stages (Stages 3, 5 & 6) in place to a
    /// `width × height` `RGBA_F32` image.
    pub fn peak_scratch_bytes(&self, width: u32, height: u32) -> ImgResult<u64> {
        self.validate()?;
        spatial_apply_peak_scratch_bytes(width as usize, height as usize, self)
    }

    /// Deterministically combine per-pair fitted [`SpatialStages`] estimates
    /// from a multi-pair calibration sweep, assigning `grain_seed` when grain
    /// is present.
    ///
    /// Invalid (non-finite or out-of-bounds) per-pair stage entries failing
    /// `validate()` are ignored so the returned [`SpatialStages`] always
    /// satisfies [`Self::validate`].
    pub fn merge_estimates(estimates: &[Self], grain_seed: u32) -> Self {
        if estimates.is_empty() {
            return Self::default();
        }
        if estimates.len() == 1 {
            let e = estimates[0];
            let mut grain = e.grain.filter(|g| g.validate().is_ok());
            if let Some(ref mut g) = grain {
                g.seed = grain_seed;
            }
            return Self {
                vignette: e.vignette.filter(|v| v.validate().is_ok()),
                halation: e.halation.filter(|h| h.validate().is_ok()),
                clarity: e.clarity.filter(|c| c.validate().is_ok()),
                sharpen: e.sharpen.filter(|s| s.validate().is_ok()),
                grain,
            };
        }
        Self {
            vignette: merge_vignette(estimates),
            halation: merge_halation(estimates),
            clarity: merge_clarity(estimates),
            sharpen: merge_sharpen(estimates),
            grain: merge_grain(estimates, grain_seed),
        }
    }
}

fn sub_budget(budget: &ResourceBudget, reserved: u64) -> ImgResult<ResourceBudget> {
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

#[inline]
fn gaussian_kernel_taps(sigma: f32) -> usize {
    if !sigma.is_finite() || sigma <= 0.0 {
        return 1;
    }
    let denom = 2.0 * sigma * sigma;
    if !denom.is_finite() || denom <= 0.0 {
        return 1;
    }
    let rad = (sigma * 3.0).ceil().clamp(1.0, 64.0) as usize;
    2 * rad + 1
}

#[inline]
fn checked_add_bytes(a: u64, b: u64, label: &'static str) -> ImgResult<u64> {
    a.checked_add(b)
        .ok_or_else(|| ImgError::overflow(label, Some(a), Some(b)))
}

#[inline]
fn checked_mul_bytes(a: u64, b: u64, label: &'static str) -> ImgResult<u64> {
    a.checked_mul(b)
        .ok_or_else(|| ImgError::overflow(label, Some(a), Some(b)))
}

fn ring_scratch_bytes(w: usize, h: usize, sigma: f32, elem_bytes: u64) -> ImgResult<u64> {
    let taps = gaussian_kernel_taps(sigma);
    let ring_rows = taps.min(h);
    let k_bytes = (taps as u64) * 4;
    let elems = checked_mul_bytes(ring_rows as u64, w as u64, "spatial_ring_elems")?;
    let r_bytes = checked_mul_bytes(elems, elem_bytes, "spatial_ring_bytes")?;
    checked_add_bytes(k_bytes, r_bytes, "spatial_ring_total")
}

/// Streaming separable 2D Gaussian ring buffer over `[f32; 4]` rows reusing
/// [`gaussian_kernel_1d`], [`convolve_h_row_safe`], and [`convolve_v_row_safe`].
struct GaussianRing4 {
    w: usize,
    h: usize,
    ring_rows: usize,
    kernel: Vec<f32>,
    ring: Vec<[f32; 4]>,
    next_y: usize,
}

impl GaussianRing4 {
    fn new(w: usize, h: usize, sigma: f32, budget: &ResourceBudget) -> ImgResult<Self> {
        let total = ring_scratch_bytes(w, h, sigma, 16)?;
        budget.check_alloc_bytes(total)?;
        let kernel = gaussian_kernel_1d(sigma);
        let ring_rows = kernel.len().min(h);
        let ring_len = ring_rows
            .checked_mul(w)
            .ok_or_else(|| ImgError::overflow("gaussian_ring4_len", None, None))?;
        let ring = try_alloc_filled(ring_len, [0.0f32; 4], budget)?;
        Ok(Self {
            w,
            h,
            ring_rows,
            kernel,
            ring,
            next_y: 0,
        })
    }

    #[inline]
    fn rad(&self) -> usize {
        self.kernel.len() / 2
    }

    fn push_next(&mut self, raw_row: &[[f32; 4]]) {
        let slot = self.next_y % self.ring_rows;
        let dst = &mut self.ring[slot * self.w..(slot + 1) * self.w];
        convolve_h_row_safe(raw_row, dst, &self.kernel, BorderMode::Clamp);
        self.next_y += 1;
    }

    fn eval_row(&self, y: usize, out_row: &mut [[f32; 4]]) {
        let r_is = (self.kernel.len() / 2) as isize;
        let mut refs: [&[[f32; 4]]; MAX_STACK_TAPS] = [&[]; MAX_STACK_TAPS];
        let mut ws = [0.0f32; MAX_STACK_TAPS];
        let mut active = 0usize;
        for (ki, &wt) in self.kernel.iter().enumerate().take(MAX_STACK_TAPS) {
            if let Some(sy) = resolve_border_coord(
                (y as isize) + (ki as isize) - r_is,
                self.h,
                BorderMode::Clamp,
            ) {
                let slot = sy % self.ring_rows;
                refs[active] = &self.ring[slot * self.w..(slot + 1) * self.w];
                ws[active] = wt;
                active += 1;
            }
        }
        convolve_v_row_safe(&refs[..active], out_row, &ws[..active]);
    }
}

/// Streaming separable 2D Gaussian ring buffer over scalar `f32` rows reusing
/// [`gaussian_kernel_1d`] and [`resolve_border_coord`].
struct GaussianRing1 {
    w: usize,
    h: usize,
    ring_rows: usize,
    kernel: Vec<f32>,
    ring: Vec<f32>,
    next_y: usize,
}

impl GaussianRing1 {
    fn new(w: usize, h: usize, sigma: f32, budget: &ResourceBudget) -> ImgResult<Self> {
        let total = ring_scratch_bytes(w, h, sigma, 4)?;
        budget.check_alloc_bytes(total)?;
        let kernel = gaussian_kernel_1d(sigma);
        let ring_rows = kernel.len().min(h);
        let ring_len = ring_rows
            .checked_mul(w)
            .ok_or_else(|| ImgError::overflow("gaussian_ring1_len", None, None))?;
        let ring = try_alloc_filled(ring_len, 0.0f32, budget)?;
        Ok(Self {
            w,
            h,
            ring_rows,
            kernel,
            ring,
            next_y: 0,
        })
    }

    #[inline]
    fn rad(&self) -> usize {
        self.kernel.len() / 2
    }

    fn push_next(&mut self, raw_row: &[f32]) {
        let slot = self.next_y % self.ring_rows;
        let dst = &mut self.ring[slot * self.w..(slot + 1) * self.w];
        let rad = self.kernel.len() / 2;
        let r_is = rad as isize;
        let w = self.w;
        let w0 = self.kernel[rad];
        for (x, out) in dst.iter_mut().enumerate() {
            if x >= rad && x + rad < w {
                let mut acc = w0 * raw_row[x];
                for d in 1..=rad {
                    acc += self.kernel[rad - d] * (raw_row[x - d] + raw_row[x + d]);
                }
                *out = acc;
            } else {
                let mut acc = 0.0f32;
                let xi = x as isize;
                for (ki, &wt) in self.kernel.iter().enumerate() {
                    if let Some(sx) =
                        resolve_border_coord(xi + (ki as isize) - r_is, w, BorderMode::Clamp)
                    {
                        acc += wt * raw_row[sx];
                    }
                }
                *out = acc;
            }
        }
        self.next_y += 1;
    }

    fn eval_row(&self, y: usize, out_row: &mut [f32]) {
        let r_is = (self.kernel.len() / 2) as isize;
        let mut refs: [&[f32]; MAX_STACK_TAPS] = [&[]; MAX_STACK_TAPS];
        let mut ws = [0.0f32; MAX_STACK_TAPS];
        let mut active = 0usize;
        for (ki, &wt) in self.kernel.iter().enumerate().take(MAX_STACK_TAPS) {
            if let Some(sy) = resolve_border_coord(
                (y as isize) + (ki as isize) - r_is,
                self.h,
                BorderMode::Clamp,
            ) {
                let slot = sy % self.ring_rows;
                refs[active] = &self.ring[slot * self.w..(slot + 1) * self.w];
                ws[active] = wt;
                active += 1;
            }
        }
        out_row.fill(0.0);
        for (row, &wt) in refs[..active].iter().zip(&ws[..active]) {
            for (d, &s) in out_row.iter_mut().zip(row.iter()) {
                *d += wt * s;
            }
        }
    }
}

fn halation_scratch_bytes(w: usize, h: usize, stage: &HalationStage) -> ImgResult<u64> {
    let ba = stage.bloom_active();
    let ha = stage.halation_active();
    if (!ba && !ha) || w == 0 || h == 0 {
        return Ok(0);
    }
    let row4 = checked_mul_bytes(w as u64, 16, "halation_row4")?;
    let row1 = checked_mul_bytes(w as u64, 4, "halation_row1")?;
    let mut total = 0u64;
    if ba {
        total = checked_add_bytes(
            total,
            ring_scratch_bytes(w, h, stage.bloom_radius, 16)?,
            "halation_scratch",
        )?;
        total = checked_add_bytes(
            total,
            checked_mul_bytes(row4, 2, "halation_rows")?,
            "halation_scratch",
        )?;
    }
    if ha && !(ba && stage.bloom_radius == stage.halation_radius) {
        total = checked_add_bytes(
            total,
            ring_scratch_bytes(w, h, stage.halation_radius, 4)?,
            "halation_scratch",
        )?;
        total = checked_add_bytes(
            total,
            checked_mul_bytes(row1, 2, "halation_rows")?,
            "halation_scratch",
        )?;
    }
    Ok(total)
}

fn clarity_scratch_bytes(w: usize, h: usize, stage: &ClarityStage) -> ImgResult<u64> {
    if stage.is_identity() || w == 0 || h == 0 {
        return Ok(0);
    }
    let one_ring = ring_scratch_bytes(w, h, stage.radius, 16)?;
    let two_rings = checked_mul_bytes(one_ring, 2, "clarity_rings")?;
    let rows = checked_mul_bytes(w as u64, 32, "clarity_rows")?;
    checked_add_bytes(two_rings, rows, "clarity_scratch")
}

fn sharpen_scratch_bytes(w: usize, h: usize, stage: &SharpenStage) -> ImgResult<u64> {
    if stage.is_identity() || w == 0 || h == 0 {
        return Ok(0);
    }
    let ring = ring_scratch_bytes(w, h, stage.radius, 4)?;
    let rows = checked_mul_bytes(w as u64, 8, "sharpen_rows")?;
    checked_add_bytes(ring, rows, "sharpen_scratch")
}

fn spatial_apply_peak_scratch_bytes(w: usize, h: usize, spatial: &SpatialStages) -> ImgResult<u64> {
    let mut peak = 0u64;
    if let Some(ref hal) = spatial.halation {
        peak = peak.max(halation_scratch_bytes(w, h, hal)?);
    }
    if let Some(ref cl) = spatial.clarity {
        peak = peak.max(clarity_scratch_bytes(w, h, cl)?);
    }
    if let Some(ref sh) = spatial.sharpen {
        peak = peak.max(sharpen_scratch_bytes(w, h, sh)?);
    }
    Ok(peak)
}

#[derive(Clone, Copy)]
struct VignetteGeom {
    cx: f64,
    cy: f64,
    inv_half_diag_sq: f64,
}

impl VignetteGeom {
    #[inline]
    fn new(w: usize, h: usize, center: [f32; 2]) -> Self {
        let wf = w as f64;
        let hf = h as f64;
        let half_diag_sq = 0.25 * (wf * wf + hf * hf);
        Self {
            cx: f64::from(center[0]) * wf,
            cy: f64::from(center[1]) * hf,
            inv_half_diag_sq: if half_diag_sq > 0.0 {
                1.0 / half_diag_sq
            } else {
                0.0
            },
        }
    }

    #[inline]
    fn r2_at(&self, px: f64, py: f64) -> f64 {
        let dx = px - self.cx;
        let dy = py - self.cy;
        (dx * dx + dy * dy) * self.inv_half_diag_sq
    }
}

fn apply_vignette_unchecked(w: usize, h: usize, rgba: &mut [[f32; 4]], stage: &VignetteStage) {
    if stage.is_identity() || w == 0 || h == 0 {
        return;
    }
    let geom = VignetteGeom::new(w, h, stage.center);
    for y in 0..h {
        let py = (y as f64) + 0.5;
        let row = &mut rgba[y * w..(y + 1) * w];
        for (x, px) in row.iter_mut().enumerate() {
            let gain = stage.gain_at_r2(geom.r2_at((x as f64) + 0.5, py));
            px[0] = (sanitize_nonneg_f32(px[0]).min(MAX_APPLY_LINEAR) * gain).min(MAX_APPLY_LINEAR);
            px[1] = (sanitize_nonneg_f32(px[1]).min(MAX_APPLY_LINEAR) * gain).min(MAX_APPLY_LINEAR);
            px[2] = (sanitize_nonneg_f32(px[2]).min(MAX_APPLY_LINEAR) * gain).min(MAX_APPLY_LINEAR);
        }
    }
}

/// Apply Stage 3a radial optical [`VignetteStage`] in place to a linear sRGB
/// `RGBA_F32` image, preserving alpha (zero heap scratch).
pub fn apply_vignette_rgba_f32(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    stage: &VignetteStage,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    stage.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let _ = check_rgba_slice(width, height, rgba.len(), "apply_vignette")?;
    apply_vignette_unchecked(width as usize, height as usize, rgba, stage);
    Ok(())
}

#[inline]
fn highlight_excess(rgb: [f32; 3], threshold: f32) -> [f32; 4] {
    let r = sanitize_nonneg_f32(rgb[0]).min(MAX_APPLY_LINEAR);
    let g = sanitize_nonneg_f32(rgb[1]).min(MAX_APPLY_LINEAR);
    let b = sanitize_nonneg_f32(rgb[2]).min(MAX_APPLY_LINEAR);
    let peak = r.max(g).max(b);
    if peak > threshold {
        let ex = peak - threshold;
        let s = ex / peak;
        [r * s, g * s, b * s, ex]
    } else {
        [0.0; 4]
    }
}

struct BloomStream {
    ring: GaussianRing4,
    raw: Vec<[f32; 4]>,
    out: Vec<[f32; 4]>,
}

struct HalationStreamer {
    h: usize,
    stage: HalationStage,
    shared: bool,
    bloom: Option<BloomStream>,
    hal: Option<(GaussianRing1, Vec<f32>, Vec<f32>)>,
}

impl HalationStreamer {
    fn new(w: usize, h: usize, stage: &HalationStage, budget: &ResourceBudget) -> ImgResult<Self> {
        let scratch = halation_scratch_bytes(w, h, stage)?;
        if scratch > 0 {
            budget.check_alloc_bytes(scratch)?;
        }
        let ba = stage.bloom_active();
        let ha = stage.halation_active();
        let shared = ba && ha && stage.bloom_radius == stage.halation_radius;
        let bloom = if ba {
            Some(BloomStream {
                ring: GaussianRing4::new(w, h, stage.bloom_radius, budget)?,
                raw: try_alloc_filled(w, [0.0f32; 4], budget)?,
                out: try_alloc_filled(w, [0.0f32; 4], budget)?,
            })
        } else {
            None
        };
        let hal = if ha && !shared {
            Some((
                GaussianRing1::new(w, h, stage.halation_radius, budget)?,
                try_alloc_filled(w, 0.0f32, budget)?,
                try_alloc_filled(w, 0.0f32, budget)?,
            ))
        } else {
            None
        };
        Ok(Self {
            h,
            stage: *stage,
            shared,
            bloom,
            hal,
        })
    }

    fn prepare_row<F>(&mut self, y: usize, mut pixel_at: F)
    where
        F: FnMut(usize, usize) -> [f32; 3],
    {
        let thresh = self.stage.threshold;
        if let Some(ref mut bs) = self.bloom {
            let need = (y + bs.ring.rad()).min(self.h - 1);
            while bs.ring.next_y <= need {
                let sy = bs.ring.next_y;
                for (x, slot) in bs.raw.iter_mut().enumerate() {
                    *slot = highlight_excess(pixel_at(x, sy), thresh);
                }
                bs.ring.push_next(&bs.raw);
            }
            bs.ring.eval_row(y, &mut bs.out);
        }
        if let Some((ref mut ring, ref mut raw, ref mut out)) = self.hal {
            let need = (y + ring.rad()).min(self.h - 1);
            while ring.next_y <= need {
                let sy = ring.next_y;
                for (x, slot) in raw.iter_mut().enumerate() {
                    *slot = highlight_excess(pixel_at(x, sy), thresh)[3];
                }
                ring.push_next(raw);
            }
            ring.eval_row(y, out);
        }
    }

    #[inline]
    fn add_glow(&self, x: usize, orig: [f32; 3]) -> [f32; 3] {
        let mut r = sanitize_nonneg_f32(orig[0]).min(MAX_APPLY_LINEAR);
        let mut g = sanitize_nonneg_f32(orig[1]).min(MAX_APPLY_LINEAR);
        let mut b = sanitize_nonneg_f32(orig[2]).min(MAX_APPLY_LINEAR);
        let mut hal_l = 0.0f32;
        if let Some(ref bloom) = self.bloom {
            let bv = bloom.out[x];
            let bs = self.stage.bloom_strength;
            r += bs * bv[0];
            g += bs * bv[1];
            b += bs * bv[2];
            if self.shared {
                hal_l = bv[3];
            }
        }
        if let Some((_, _, ref out)) = self.hal {
            hal_l = out[x];
        }
        if hal_l > 0.0 && self.stage.halation_active() {
            let hs = self.stage.halation_strength * hal_l;
            r += hs * self.stage.tint[0];
            g += hs * self.stage.tint[1];
            b += hs * self.stage.tint[2];
        }
        [
            r.clamp(0.0, MAX_APPLY_LINEAR),
            g.clamp(0.0, MAX_APPLY_LINEAR),
            b.clamp(0.0, MAX_APPLY_LINEAR),
        ]
    }
}

fn apply_halation_unchecked(
    w: usize,
    h: usize,
    rgba: &mut [[f32; 4]],
    stage: &HalationStage,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if stage.is_identity() || w == 0 || h == 0 {
        return Ok(());
    }
    let mut streamer = HalationStreamer::new(w, h, stage, budget)?;
    for y in 0..h {
        streamer.prepare_row(y, |x, sy| {
            let p = rgba[sy * w + x];
            [p[0], p[1], p[2]]
        });
        let row = &mut rgba[y * w..(y + 1) * w];
        for (x, px) in row.iter_mut().enumerate() {
            let out = streamer.add_glow(x, [px[0], px[1], px[2]]);
            px[0] = out[0];
            px[1] = out[1];
            px[2] = out[2];
        }
    }
    Ok(())
}

/// Apply Stage 3b thresholded linear-light bloom and [`HalationStage`] in place
/// to a linear sRGB `RGBA_F32` image using `O(width * min(taps, height))`
/// streaming ring scratch, preserving alpha.
pub fn apply_halation_rgba_f32(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    stage: &HalationStage,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    stage.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let _ = check_rgba_slice(width, height, rgba.len(), "apply_halation")?;
    apply_halation_unchecked(width as usize, height as usize, rgba, stage, budget)
}

#[inline]
fn clamp_unit_rgb(px: [f32; 4]) -> [f32; 3] {
    [
        sanitize_nonneg_f32(px[0]).min(1.0),
        sanitize_nonneg_f32(px[1]).min(1.0),
        sanitize_nonneg_f32(px[2]).min(1.0),
    ]
}

fn apply_clarity_unchecked(
    w: usize,
    h: usize,
    rgba: &mut [[f32; 4]],
    stage: &ClarityStage,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if stage.is_identity() || w == 0 || h == 0 {
        return Ok(());
    }
    let scratch = clarity_scratch_bytes(w, h, stage)?;
    budget.check_alloc_bytes(scratch)?;
    let mut l_ring = GaussianRing4::new(w, h, stage.radius, budget)?;
    let mut ab_ring = GaussianRing4::new(w, h, stage.radius, budget)?;
    let mut raw_row = try_alloc_filled(w, [0.0f32; 4], budget)?;
    let mut tmp_row = try_alloc_filled(w, [0.0f32; 4], budget)?;
    let rad = l_ring.rad();
    let eps = f64::from(stage.edge_eps);
    let amount = stage.amount;

    for y in 0..h {
        let need_ab = (y + rad).min(h - 1);
        while ab_ring.next_y <= need_ab {
            let sy = ab_ring.next_y;
            let need_l = (sy + rad).min(h - 1);
            while l_ring.next_y <= need_l {
                let ly = l_ring.next_y;
                let src = &rgba[ly * w..(ly + 1) * w];
                for (px, slot) in src.iter().zip(raw_row.iter_mut()) {
                    let l = linear_srgb_to_oklab(clamp_unit_rgb(*px))[0].clamp(0.0, 1.0);
                    *slot = [l, l * l, 0.0, 0.0];
                }
                l_ring.push_next(&raw_row);
            }
            l_ring.eval_row(sy, &mut tmp_row);
            for (m, slot) in tmp_row.iter().zip(raw_row.iter_mut()) {
                let mean_l = f64::from(m[0]);
                let var_l = (f64::from(m[1]) - mean_l * mean_l).max(0.0);
                let a = var_l / (var_l + eps);
                let b = (1.0 - a) * mean_l;
                *slot = [a as f32, b as f32, 0.0, 0.0];
            }
            ab_ring.push_next(&raw_row);
        }
        ab_ring.eval_row(y, &mut tmp_row);
        let row = &mut rgba[y * w..(y + 1) * w];
        for (px, ab) in row.iter_mut().zip(tmp_row.iter()) {
            let rgb = clamp_unit_rgb(*px);
            let lab = linear_srgb_to_oklab(rgb);
            let l = lab[0].clamp(0.0, 1.0);
            let base = (ab[0] * l + ab[1]).clamp(0.0, 1.0);
            let detail = l - base;
            if detail.abs() > 1.0e-7 {
                let l_new = (l + amount * detail).clamp(0.0, 1.0);
                let out = oklab_to_linear_srgb([l_new, lab[1], lab[2]]);
                px[0] = out[0].clamp(0.0, 1.0);
                px[1] = out[1].clamp(0.0, 1.0);
                px[2] = out[2].clamp(0.0, 1.0);
            } else {
                px[0] = rgb[0];
                px[1] = rgb[1];
                px[2] = rgb[2];
            }
        }
    }
    Ok(())
}

/// Apply Stage 5a edge-preserving [`ClarityStage`] (Gaussian self-guided filter
/// on `OKLab` lightness `L`) in place to a linear sRGB `RGBA_F32` image using
/// `O(width * min(taps, height))` streaming ring scratch, preserving alpha and
/// clamping RGB to `[0, 1]`.
pub fn apply_clarity_rgba_f32(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    stage: &ClarityStage,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    stage.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let _ = check_rgba_slice(width, height, rgba.len(), "apply_clarity")?;
    apply_clarity_unchecked(width as usize, height as usize, rgba, stage, budget)
}

fn apply_sharpen_unchecked(
    w: usize,
    h: usize,
    rgba: &mut [[f32; 4]],
    stage: &SharpenStage,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if stage.is_identity() || w == 0 || h == 0 {
        return Ok(());
    }
    let scratch = sharpen_scratch_bytes(w, h, stage)?;
    budget.check_alloc_bytes(scratch)?;
    let mut ring = GaussianRing1::new(w, h, stage.radius, budget)?;
    let mut raw_row = try_alloc_filled(w, 0.0f32, budget)?;
    let mut blur_row = try_alloc_filled(w, 0.0f32, budget)?;
    let rad = ring.rad();
    let thresh = stage.threshold;
    let amount = stage.amount;

    for y in 0..h {
        let need = (y + rad).min(h - 1);
        while ring.next_y <= need {
            let sy = ring.next_y;
            let src = &rgba[sy * w..(sy + 1) * w];
            for (px, slot) in src.iter().zip(raw_row.iter_mut()) {
                *slot = linear_srgb_to_oklab(clamp_unit_rgb(*px))[0].clamp(0.0, 1.0);
            }
            ring.push_next(&raw_row);
        }
        ring.eval_row(y, &mut blur_row);
        let row = &mut rgba[y * w..(y + 1) * w];
        for (px, &blur) in row.iter_mut().zip(blur_row.iter()) {
            let rgb = clamp_unit_rgb(*px);
            let lab = linear_srgb_to_oklab(rgb);
            let l = lab[0].clamp(0.0, 1.0);
            let diff = l - blur;
            let ad = diff.abs();
            if ad > thresh && ad > 1.0e-7 {
                let delta = diff.signum() * (ad - thresh) * amount;
                let l_new = (l + delta).clamp(0.0, 1.0);
                let out = oklab_to_linear_srgb([l_new, lab[1], lab[2]]);
                px[0] = out[0].clamp(0.0, 1.0);
                px[1] = out[1].clamp(0.0, 1.0);
                px[2] = out[2].clamp(0.0, 1.0);
            } else {
                px[0] = rgb[0];
                px[1] = rgb[1];
                px[2] = rgb[2];
            }
        }
    }
    Ok(())
}

/// Apply Stage 5b thresholded Gaussian [`SharpenStage`] (or softness when
/// `amount < 0`) on `OKLab` lightness `L` in place to a linear sRGB `RGBA_F32`
/// image using `O(width * min(taps, height))` streaming ring scratch, preserving
/// alpha and clamping RGB to `[0, 1]`.
pub fn apply_sharpen_rgba_f32(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    stage: &SharpenStage,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    stage.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let _ = check_rgba_slice(width, height, rgba.len(), "apply_sharpen")?;
    apply_sharpen_unchecked(width as usize, height as usize, rgba, stage, budget)
}

#[inline]
fn grain_luma_basis(y: f64) -> [f64; 3] {
    let om = 1.0 - y;
    [om * om, 2.0 * y * om, y * y]
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic, zero-mean, unit-variance Irwin-Hall (n = 4) lattice sample
/// (transcendental-free and FMA-free for cross-architecture reproducibility).
#[inline]
fn lattice_grain(ix: u64, iy: u64, ch_seed: u64) -> f64 {
    const SQRT_3: f64 = 1.732_050_807_568_877_2;
    let h = splitmix64(
        ch_seed.wrapping_add(ix.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ splitmix64(iy.wrapping_add(ch_seed.rotate_left(17))),
    );
    let s0 = (h & 0xFFFF) as u32;
    let s1 = ((h >> 16) & 0xFFFF) as u32;
    let s2 = ((h >> 32) & 0xFFFF) as u32;
    let s3 = ((h >> 48) & 0xFFFF) as u32;
    let sum = (f64::from(s0 + s1 + s2 + s3) + 2.0) * (1.0 / 65_536.0) - 2.0;
    sum * SQRT_3
}

#[inline]
fn sample_grain_2d(x: usize, y: usize, ch_seed: u64, inv_size: f64) -> f32 {
    if inv_size == 1.0 {
        return lattice_grain(x as u64, y as u64, ch_seed) as f32;
    }
    let gx = (x as f64) * inv_size;
    let gy = (y as f64) * inv_size;
    let ix = gx.floor() as u64;
    let iy = gy.floor() as u64;
    let fx = gx - (ix as f64);
    let fy = gy - (iy as f64);
    let wx0 = 1.0 - fx;
    let wx1 = fx;
    let wy0 = 1.0 - fy;
    let wy1 = fy;
    let g00 = lattice_grain(ix, iy, ch_seed);
    let g10 = lattice_grain(ix.wrapping_add(1), iy, ch_seed);
    let g01 = lattice_grain(ix, iy.wrapping_add(1), ch_seed);
    let g11 = lattice_grain(ix.wrapping_add(1), iy.wrapping_add(1), ch_seed);
    let norm = ((wx0 * wx0 + wx1 * wx1) * (wy0 * wy0 + wy1 * wy1)).sqrt();
    let v = (wx0 * wy0 * g00 + wx1 * wy0 * g10 + wx0 * wy1 * g01 + wx1 * wy1 * g11) / norm;
    v as f32
}

fn apply_grain_unchecked(
    w: usize,
    h: usize,
    rgba: &mut [[f32; 4]],
    stage: &GrainStage,
    seed_override: Option<u32>,
) {
    if stage.is_identity() || w == 0 || h == 0 {
        return;
    }
    let seed = u64::from(seed_override.unwrap_or(stage.seed));
    let ch_seeds = [
        splitmix64(seed),
        splitmix64(seed ^ 0xD1B5_4A32_D192_ED03),
        splitmix64(seed ^ 0x94D0_49BB_1331_11EB),
        splitmix64(seed ^ 0xBF58_476D_1CE4_E5B9),
    ];
    let inv_size = if stage.size == 1.0 {
        1.0
    } else {
        1.0 / f64::from(stage.size)
    };
    let cw = stage.chroma_ratio.clamp(0.0, 1.0);
    let lw = (1.0 - cw * cw).max(0.0).sqrt();

    for y in 0..h {
        let row = &mut rgba[y * w..(y + 1) * w];
        for (x, px) in row.iter_mut().enumerate() {
            let rgb = clamp_unit_rgb(*px);
            let s = [
                linear_to_srgb_channel(rgb[0]).clamp(0.0, 1.0),
                linear_to_srgb_channel(rgb[1]).clamp(0.0, 1.0),
                linear_to_srgb_channel(rgb[2]).clamp(0.0, 1.0),
            ];
            let sigma = stage.sigma_at_luma(rec709_luma(s));
            if sigma <= 0.0 {
                px[0] = rgb[0];
                px[1] = rgb[1];
                px[2] = rgb[2];
                continue;
            }
            let nl = sample_grain_2d(x, y, ch_seeds[0], inv_size);
            let (dr, dg, db) = if cw == 0.0 {
                (nl, nl, nl)
            } else {
                (
                    lw * nl + cw * sample_grain_2d(x, y, ch_seeds[1], inv_size),
                    lw * nl + cw * sample_grain_2d(x, y, ch_seeds[2], inv_size),
                    lw * nl + cw * sample_grain_2d(x, y, ch_seeds[3], inv_size),
                )
            };
            px[0] = srgb_to_linear_channel((s[0] + sigma * dr).clamp(0.0, 1.0));
            px[1] = srgb_to_linear_channel((s[1] + sigma * dg).clamp(0.0, 1.0));
            px[2] = srgb_to_linear_channel((s[2] + sigma * db).clamp(0.0, 1.0));
        }
    }
}

/// Apply Stage 6 deterministic luminance-keyed [`GrainStage`] in place to a
/// linear sRGB `RGBA_F32` image (zero heap scratch), preserving alpha and
/// clamping RGB to `[0, 1]`. When `seed_override` is `None`, uses
/// [`GrainStage::seed`].
pub fn apply_grain_rgba_f32(
    width: u32,
    height: u32,
    rgba: &mut [[f32; 4]],
    stage: &GrainStage,
    seed_override: Option<u32>,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    stage.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let _ = check_rgba_slice(width, height, rgba.len(), "apply_grain")?;
    apply_grain_unchecked(width as usize, height as usize, rgba, stage, seed_override);
    Ok(())
}

// ============================================================================
// Stages 3, 5 & 6: Bounded Sequential-Peel Estimators
// ============================================================================

fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let a4 = [
        [a[0][0], a[0][1], a[0][2], 0.0],
        [a[1][0], a[1][1], a[1][2], 0.0],
        [a[2][0], a[2][1], a[2][2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let x = solve_4x4(a4, [b[0], b[1], b[2], 0.0])?;
    if x[0].is_finite() && x[1].is_finite() && x[2].is_finite() {
        Some([x[0], x[1], x[2]])
    } else {
        None
    }
}

#[inline]
fn inv_tone_curve_linear(lin: [f32; 3], curve: &ToneCurve1D) -> [f32; 3] {
    let enc = encode_rgb(
        [
            lin[0].clamp(0.0, 1.0),
            lin[1].clamp(0.0, 1.0),
            lin[2].clamp(0.0, 1.0),
        ],
        curve.color_space,
    );
    let inv = [
        curve.eval_inv(enc[0]),
        curve.eval_inv(enc[1]),
        curve.eval_inv(enc[2]),
    ];
    let out = decode_rgb(inv, curve.color_space);
    [
        out[0].clamp(0.0, 1.0),
        out[1].clamp(0.0, 1.0),
        out[2].clamp(0.0, 1.0),
    ]
}

#[inline]
fn linear_rgb_to_srgb_unit(rgb: [f32; 3]) -> [f32; 3] {
    [
        linear_to_srgb_channel(rgb[0].clamp(0.0, 1.0)).clamp(0.0, 1.0),
        linear_to_srgb_channel(rgb[1].clamp(0.0, 1.0)).clamp(0.0, 1.0),
        linear_to_srgb_channel(rgb[2].clamp(0.0, 1.0)).clamp(0.0, 1.0),
    ]
}

fn blur_plane_f32(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    sigma: f32,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let mut ring = GaussianRing1::new(w, h, sigma, budget)?;
    let rad = ring.rad();
    for y in 0..h {
        let need = (y + rad).min(h - 1);
        while ring.next_y <= need {
            let sy = ring.next_y;
            ring.push_next(&src[sy * w..(sy + 1) * w]);
        }
        ring.eval_row(y, &mut dst[y * w..(y + 1) * w]);
    }
    Ok(())
}

fn validate_aligned_pair(pair: &AlignedImagePair<'_>, budget: &ResourceBudget) -> ImgResult<()> {
    let _ = budget.check_dimensions(pair.width, pair.height)?;
    let _ = check_rgba_slice(
        pair.width,
        pair.height,
        pair.source_linear.len(),
        "spatial_fit source",
    )?;
    let _ = check_rgba_slice(
        pair.width,
        pair.height,
        pair.target.len(),
        "spatial_fit target",
    )?;
    Ok(())
}

fn clamp_vignette_coeffs(mut k2: f64, mut k4: f64) -> (f64, f64) {
    let max_abs = k2.abs().max(k4.abs());
    if max_abs > 2.0 {
        let s = 2.0 / max_abs;
        k2 *= s;
        k4 *= s;
    }
    let mut scale = 1.0f64;
    let mut check_r2 = |r2: f64| {
        let d = r2 * (k2 + r2 * k4);
        if d < -0.95 {
            scale = scale.min(-0.95 / d);
        } else if d > 3.0 {
            scale = scale.min(3.0 / d);
        }
    };
    check_r2(1.0);
    if k4.abs() > 1.0e-12 {
        let rv = -k2 / (2.0 * k4);
        if rv > 0.0 && rv < 1.0 {
            check_r2(rv);
        }
    }
    (k2 * scale, k4 * scale)
}

fn vignette_max_dev(k2: f64, k4: f64) -> f64 {
    let mut m = 0.0f64;
    for r2 in [0.25, 0.5, 0.75, 1.0] {
        m = m.max((r2 * (k2 + r2 * k4)).abs());
    }
    m
}

#[derive(Clone, Copy)]
struct Stage4Eval<'a> {
    curve: &'a ToneCurve1D,
    lut: Option<(&'a CubeLut, LutApplyOptions)>,
}

impl Stage4Eval<'_> {
    #[inline]
    fn apply(&self, lin: [f32; 3]) -> [f32; 3] {
        apply_stage4_pixel(lin, self.curve, self.lut)
    }

    fn invert_luma_gain(&self, s2: [f32; 3], y_tgt: f32) -> Option<f64> {
        let peak = s2[0].max(s2[1]).max(s2[2]);
        if peak <= 1.0e-4 {
            return None;
        }
        let mut lo = 0.08f32;
        let mut hi = (0.99 / peak).min(4.0);
        if hi <= lo + 0.05 {
            return None;
        }
        let y_lo = rec709_luma(self.apply([s2[0] * lo, s2[1] * lo, s2[2] * lo]));
        let y_hi = rec709_luma(self.apply([s2[0] * hi, s2[1] * hi, s2[2] * hi]));
        if y_hi - y_lo < 0.02 || y_tgt < y_lo || y_tgt > y_hi {
            return None;
        }
        for _ in 0..12 {
            let mid = 0.5 * (lo + hi);
            let ym = rec709_luma(self.apply([s2[0] * mid, s2[1] * mid, s2[2] * mid]));
            if ym < y_tgt {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(f64::from(0.5 * (lo + hi)))
    }
}

/// Estimate Stage 3a radial optical vignette (or residual vignette on top of
/// `prior_vig`) and the center gain factor `a0` relative to the current global
/// `stage4` fit.
fn fit_vignette_inner(
    pair: &AlignedImagePair<'_>,
    raw_edit: &RawEditStage,
    prior_vig: Option<VignetteStage>,
    s4: Stage4Eval<'_>,
    budget: &ResourceBudget,
) -> ImgResult<Option<(VignetteStage, f32)>> {
    let w = pair.width as usize;
    let h = pair.height as usize;
    if w < 16 || h < 16 {
        return Ok(None);
    }
    let mut ds = w.max(h).div_ceil(64).max(1);
    if w / ds < 16 || h / ds < 16 {
        ds = (w / 16).min(h / 16).max(1);
    }
    ds = ds.max(w.max(h).div_ceil(VIGNETTE_PROXY_MAX_EDGE));
    let pw = w.div_ceil(ds);
    let ph = h.div_ceil(ds);
    if pw < 8 || ph < 8 {
        return Ok(None);
    }
    let pn = pw * ph;
    // `s2_proxy` (16) + `t_proxy` (16) + `obs` (16) = 48 B/proxy pixel.
    budget.check_alloc_bytes((pn as u64) * 48)?;
    let mut s2_proxy = try_alloc_filled(pn, [0.0f32; 4], budget)?;
    let mut t_proxy = try_alloc_filled(pn, [0.0f32; 4], budget)?;
    let gains = raw_edit.static_gains();
    let prior_geom = prior_vig.map(|v| VignetteGeom::new(w, h, v.center));

    for py in 0..ph {
        let y0 = py * ds;
        let y1 = (y0 + ds).min(h);
        for px in 0..pw {
            let x0 = px * ds;
            let x1 = (x0 + ds).min(w);
            let mut sum_s = [0.0f64; 3];
            let mut sum_t = [0.0f64; 3];
            let mut min_y = f32::MAX;
            let mut max_y = 0.0f32;
            let mut max_pk = 0.0f32;
            let mut cnt = 0u32;
            for y in y0..y1 {
                let row_off = y * w;
                let yf = (y as f64) + 0.5;
                for x in x0..x1 {
                    let sp = pair.source_linear[row_off + x];
                    let tp = pair.target[row_off + x];
                    let Some((sl, tl)) = sanitize_fit_pair(
                        [sp[0], sp[1], sp[2]],
                        [tp[0], tp[1], tp[2]],
                        pair.target_color_space,
                    ) else {
                        continue;
                    };
                    let mut s2 = raw_edit.apply_static_rgb(sl, gains, MAX_LINEAR_SRC);
                    if let (Some(ref pv), Some(ref pg)) = (prior_vig, prior_geom) {
                        let vg = pv.gain_at_r2(pg.r2_at((x as f64) + 0.5, yf));
                        s2 = [s2[0] * vg, s2[1] * vg, s2[2] * vg];
                    }
                    let ys = rec709_luma(s2);
                    min_y = min_y.min(ys);
                    max_y = max_y.max(ys);
                    max_pk = max_pk.max(s2[0].max(s2[1]).max(s2[2]));
                    for c in 0..3 {
                        sum_s[c] += f64::from(s2[c]);
                        sum_t[c] += f64::from(tl[c]);
                    }
                    cnt += 1;
                }
            }
            let idx = py * pw + px;
            if cnt > 0 {
                let inv = 1.0 / f64::from(cnt);
                // Store box max peak in `s2_proxy[3]` (for halo exclusion) and
                // validity (non-edge) flag in `t_proxy[3]`.
                s2_proxy[idx] = [
                    (sum_s[0] * inv) as f32,
                    (sum_s[1] * inv) as f32,
                    (sum_s[2] * inv) as f32,
                    max_pk,
                ];
                let ok = if max_y - min_y <= 0.20 { 1.0 } else { 0.0 };
                t_proxy[idx] = [
                    (sum_t[0] * inv) as f32,
                    (sum_t[1] * inv) as f32,
                    (sum_t[2] * inv) as f32,
                    ok,
                ];
            }
        }
    }

    let geom = VignetteGeom::new(w, h, default_center_f32());
    let mut obs = try_alloc_cap::<(f64, f64)>(pn, budget)?;
    let mut r2_min = f64::MAX;
    let mut r2_max = 0.0f64;
    let mut rad_bins = [0usize; 4];
    let mut quads = [0usize; 4];

    for py in 1..ph - 1 {
        let cy = 0.5 * ((py * ds) as f64 + ((py * ds + ds).min(h)) as f64);
        let ny0 = py.saturating_sub(2);
        let ny1 = (py + 2).min(ph - 1);
        for px in 1..pw - 1 {
            let idx = py * pw + px;
            let tp = t_proxy[idx];
            if tp[3] <= 0.0 {
                continue;
            }
            let sp = s2_proxy[idx];
            let s2 = [sp[0], sp[1], sp[2]];
            let tl = [tp[0], tp[1], tp[2]];
            let ys = rec709_luma(s2);
            let yt = rec709_luma(tl);
            let pk_s = s2[0].max(s2[1]).max(s2[2]);
            let pk_t = tl[0].max(tl[1]).max(tl[2]);
            if !(0.025..=0.88).contains(&ys)
                || pk_s > 0.90
                || !(0.008..=0.92).contains(&yt)
                || pk_t > 0.95
            {
                continue;
            }
            let nx0 = px.saturating_sub(2);
            let nx1 = (px + 2).min(pw - 1);
            let mut local_pk = 0.0f32;
            for ny in ny0..=ny1 {
                for nx in nx0..=nx1 {
                    local_pk = local_pk.max(s2_proxy[ny * pw + nx][3]);
                }
            }
            if local_pk > 0.60 && local_pk > 1.8 * ys {
                continue;
            }
            let Some(g) = s4.invert_luma_gain(s2, yt) else {
                continue;
            };
            let cx = 0.5 * ((px * ds) as f64 + ((px * ds + ds).min(w)) as f64);
            let r2 = geom.r2_at(cx, cy).clamp(0.0, 1.0);
            r2_min = r2_min.min(r2);
            r2_max = r2_max.max(r2);
            let rb = if r2 < 0.20 {
                0
            } else if r2 < 0.45 {
                1
            } else if r2 < 0.70 {
                2
            } else {
                3
            };
            rad_bins[rb] += 1;
            let q = usize::from(cx >= geom.cx) + 2 * usize::from(cy >= geom.cy);
            quads[q] += 1;
            obs.push((r2, g));
        }
    }

    if obs.len() < 64
        || r2_min > 0.18
        || r2_max < 0.50
        || rad_bins.iter().filter(|&&c| c >= 8).count() < 3
        || quads.iter().filter(|&&c| c >= 8).count() < 3
    {
        return Ok(None);
    }

    // Robust Huber IRLS for `g ≈ a0 + a2 * r^2 + a4 * r^4`.
    let mut coeff = [1.0f64, 0.0, 0.0];
    let huber_delta = 0.08f64;
    for iter in 0..6 {
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        let mut w_sum = 0.0f64;
        for &(r2, g) in &obs {
            let r4 = r2 * r2;
            let wt = if iter == 0 {
                1.0
            } else {
                let err = (g - (coeff[0] + coeff[1] * r2 + coeff[2] * r4)).abs();
                if err <= huber_delta {
                    1.0
                } else {
                    huber_delta / err
                }
            };
            let phi = [1.0, r2, r4];
            for i in 0..3 {
                atb[i] += wt * phi[i] * g;
                for j in 0..3 {
                    ata[i][j] += wt * phi[i] * phi[j];
                }
            }
            w_sum += wt;
        }
        if w_sum <= 1.0e-6 {
            return Ok(None);
        }
        ata[1][1] += 1.0e-3 * w_sum;
        ata[2][2] += 1.5e-2 * w_sum;
        let Some(next) = solve_3x3(ata, atb) else {
            return Ok(None);
        };
        coeff = next;
    }

    let a0 = coeff[0];
    if !a0.is_finite() || !(0.25..=4.0).contains(&a0) {
        return Ok(None);
    }
    let (k2, k4) = clamp_vignette_coeffs(coeff[1] / a0, coeff[2] / a0);
    let min_dev = if prior_vig.is_some() { 0.02 } else { 0.04 };
    if vignette_max_dev(k2, k4) < min_dev {
        return Ok(None);
    }

    let mut w_sum = 0.0f64;
    let mut wg_sum = 0.0f64;
    let mut sse_fit = 0.0f64;
    for &(r2, g) in &obs {
        let pred = a0 * (1.0 + r2 * (k2 + r2 * k4));
        let err = g - pred;
        let ae = err.abs();
        let wt = if ae <= huber_delta {
            1.0
        } else {
            huber_delta / ae
        };
        w_sum += wt;
        wg_sum += wt * g;
        sse_fit += wt * err * err;
    }
    if w_sum <= 1.0e-6 {
        return Ok(None);
    }
    let g_mean = wg_sum / w_sum;
    let mut sse_tot = 0.0f64;
    for &(r2, g) in &obs {
        let pred = a0 * (1.0 + r2 * (k2 + r2 * k4));
        let ae = (g - pred).abs();
        let wt = if ae <= huber_delta {
            1.0
        } else {
            huber_delta / ae
        };
        let d = g - g_mean;
        sse_tot += wt * d * d;
    }
    if sse_tot <= 1.0e-9 || (1.0 - sse_fit / sse_tot) < 0.20 {
        return Ok(None);
    }

    let stage = VignetteStage {
        k2: k2 as f32,
        k4: k4 as f32,
        center: default_center_f32(),
    };
    stage.validate()?;
    Ok(Some((stage, a0 as f32)))
}

struct HalationProxy {
    pw: usize,
    ph: usize,
    ds: usize,
    peak_max: f32,
    s3a: Vec<[f32; 4]>,
    res: Vec<[f32; 4]>,
    res_sm: Vec<[f32; 3]>,
    adj_peak: Vec<f32>,
}

fn build_halation_proxy(
    pair: &AlignedImagePair<'_>,
    raw_edit: &RawEditStage,
    vig: Option<(VignetteStage, f32)>,
    clarity: Option<ClarityStage>,
    s4: Stage4Eval<'_>,
    budget: &ResourceBudget,
) -> ImgResult<Option<HalationProxy>> {
    let w = pair.width as usize;
    let h = pair.height as usize;
    if w < 16 || h < 16 {
        return Ok(None);
    }
    let ds = w.max(h).div_ceil(SPATIAL_FIT_MAX_EDGE).max(1);
    let pw = w.div_ceil(ds);
    let ph = h.div_ceil(ds);
    if pw < 16 || ph < 16 {
        return Ok(None);
    }
    let pn = pw * ph;
    // Peak is 48 B/px: `s3a` (16) + `res` (16) + `pred` (16), and `pred` is
    // dropped before allocating `res_sm` (12) + `adj_peak` (4).
    let base_bytes = (pn as u64) * 48;
    budget.check_alloc_bytes(base_bytes)?;
    let mut s3a = try_alloc_filled(pn, [0.0f32; 4], budget)?;
    let mut res = try_alloc_filled(pn, [0.0f32; 4], budget)?;
    let mut pred = try_alloc_filled(pn, [0.0f32; 4], budget)?;
    let gains = raw_edit.static_gains();
    let vig_geom = vig.map(|(v, _)| VignetteGeom::new(w, h, v.center));
    let mut peak_max = 0.0f32;

    for py in 0..ph {
        let y0 = py * ds;
        let y1 = (y0 + ds).min(h);
        for px in 0..pw {
            let x0 = px * ds;
            let x1 = (x0 + ds).min(w);
            let mut sum_s = [0.0f64; 3];
            let mut sum_t = [0.0f64; 3];
            let mut cnt = 0u32;
            for y in y0..y1 {
                let row_off = y * w;
                let yf = (y as f64) + 0.5;
                for x in x0..x1 {
                    let sp = pair.source_linear[row_off + x];
                    let tp = pair.target[row_off + x];
                    let Some((sl, tl)) = sanitize_fit_pair(
                        [sp[0], sp[1], sp[2]],
                        [tp[0], tp[1], tp[2]],
                        pair.target_color_space,
                    ) else {
                        continue;
                    };
                    let mut sv = raw_edit.apply_static_rgb(sl, gains, MAX_LINEAR_SRC);
                    if let (Some((ref v, scale)), Some(ref g)) = (vig, vig_geom) {
                        let vg = v.gain_at_r2(g.r2_at((x as f64) + 0.5, yf)) * scale;
                        sv = [sv[0] * vg, sv[1] * vg, sv[2] * vg];
                    }
                    for c in 0..3 {
                        sum_s[c] += f64::from(sv[c]);
                        sum_t[c] += f64::from(tl[c]);
                    }
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let inv = 1.0 / f64::from(cnt);
                let sv = [
                    (sum_s[0] * inv) as f32,
                    (sum_s[1] * inv) as f32,
                    (sum_s[2] * inv) as f32,
                ];
                let tv = [
                    (sum_t[0] * inv) as f32,
                    (sum_t[1] * inv) as f32,
                    (sum_t[2] * inv) as f32,
                ];
                let pk_s = sv[0].max(sv[1]).max(sv[2]);
                peak_max = peak_max.max(pk_s);
                let pv = s4.apply(sv);
                let idx = py * pw + px;
                s3a[idx] = [sv[0], sv[1], sv[2], pk_s];
                pred[idx] = [pv[0], pv[1], pv[2], 1.0];
                res[idx] = [tv[0], tv[1], tv[2], 1.0];
            }
        }
    }

    if peak_max < 0.35 {
        return Ok(None);
    }

    // Account for already-estimated Stage 5a clarity so its dark undershoot
    // around bright edges does not cancel linear bloom/halation.
    if let Some(cl) = clarity.filter(|c| !c.is_identity()) {
        let scaled = ClarityStage {
            radius: cl.radius / (ds as f32),
            ..cl
        };
        if scaled.radius >= 0.5 {
            let cl_budget = sub_budget(budget, base_bytes)?;
            apply_clarity_unchecked(pw, ph, &mut pred, &scaled, &cl_budget)?;
        }
    }

    for i in 0..pn {
        let tv4 = res[i];
        if tv4[3] <= 0.0 {
            continue;
        }
        let tv = [tv4[0], tv4[1], tv4[2]];
        let pv = [pred[i][0], pred[i][1], pred[i][2]];
        let pk_s = s3a[i][3];
        let pk_t = tv[0].max(tv[1]).max(tv[2]);
        let pk_p = pv[0].max(pv[1]).max(pv[2]);
        if pk_t < 0.98 && pk_p < 0.95 && pk_s < 0.98 {
            let it = inv_tone_curve_linear(tv, s4.curve);
            let ip = inv_tone_curve_linear(pv, s4.curve);
            res[i] = [
                (it[0] - ip[0]).clamp(-1.5, 1.5),
                (it[1] - ip[1]).clamp(-1.5, 1.5),
                (it[2] - ip[2]).clamp(-1.5, 1.5),
                1.0,
            ];
        } else {
            res[i] = [0.0; 4];
        }
    }
    drop(pred);

    let mut res_sm = try_alloc_filled(pn, [0.0f32; 3], budget)?;
    let mut adj_peak = try_alloc_filled(pn, 0.0f32, budget)?;
    for py in 0..ph {
        let ny0 = py.saturating_sub(1);
        let ny1 = (py + 1).min(ph - 1);
        for px in 0..pw {
            let nx0 = px.saturating_sub(1);
            let nx1 = (px + 1).min(pw - 1);
            let mut mp = 0.0f32;
            let mut sr = [0.0f32; 3];
            let mut sc = 0u32;
            for ny in ny0..=ny1 {
                for nx in nx0..=nx1 {
                    let ni = ny * pw + nx;
                    mp = mp.max(s3a[ni][3]);
                    let rv = res[ni];
                    if rv[3] > 0.0 {
                        sr[0] += rv[0];
                        sr[1] += rv[1];
                        sr[2] += rv[2];
                        sc += 1;
                    }
                }
            }
            let idx = py * pw + px;
            adj_peak[idx] = mp;
            if sc > 0 {
                let inv = 1.0 / (sc as f32);
                res_sm[idx] = [sr[0] * inv, sr[1] * inv, sr[2] * inv];
            }
        }
    }

    Ok(Some(HalationProxy {
        pw,
        ph,
        ds,
        peak_max,
        s3a,
        res,
        res_sm,
        adj_peak,
    }))
}

fn stream_proxy_excess_blur<F>(
    proxy: &HalationProxy,
    threshold: f32,
    radius: f32,
    budget: &ResourceBudget,
    mut visit_row: F,
) -> ImgResult<()>
where
    F: FnMut(usize, &[[f32; 4]]),
{
    let (pw, ph) = (proxy.pw, proxy.ph);
    let scratch = checked_add_bytes(
        ring_scratch_bytes(pw, ph, radius, 16)?,
        checked_mul_bytes(pw as u64, 32, "hal_fit_rows")?,
        "hal_fit_blur",
    )?;
    budget.check_alloc_bytes(scratch)?;
    let mut ring = GaussianRing4::new(pw, ph, radius, budget)?;
    let mut raw = try_alloc_filled(pw, [0.0f32; 4], budget)?;
    let mut out = try_alloc_filled(pw, [0.0f32; 4], budget)?;
    let rad = ring.rad();
    for y in 0..ph {
        let need = (y + rad).min(ph - 1);
        while ring.next_y <= need {
            let sy = ring.next_y;
            let row = &proxy.s3a[sy * pw..(sy + 1) * pw];
            for (p, slot) in row.iter().zip(raw.iter_mut()) {
                *slot = highlight_excess([p[0], p[1], p[2]], threshold);
            }
            ring.push_next(&raw);
        }
        ring.eval_row(y, &mut out);
        visit_row(y, &out);
    }
    Ok(())
}

fn fit_halation_for_threshold(
    proxy: &HalationProxy,
    threshold: f32,
    score_cut: f32,
    radii: &[f32],
    rem: &mut [[f32; 3]],
    budget: &ResourceBudget,
) -> ImgResult<Option<(HalationStage, f64)>> {
    let (pw, ph) = (proxy.pw, proxy.ph);
    let fit_cut = threshold * 0.90;
    let is_fit_px = |idx: usize| -> bool {
        proxy.res[idx][3] > 0.0 && proxy.s3a[idx][3] < fit_cut && proxy.adj_peak[idx] < threshold
    };

    // Step A: common (source-colored) bloom, scored on the limiting channel so
    // warm chromatic halation at a different radius cannot hijack `bloom_radius`.
    let mut best_bloom: Option<(f32, f64, f64)> = None; // (radius, strength, score)
    for &r in radii {
        let mut num = [0.0f64; 3];
        let mut den = [0.0f64; 3];
        let mut max_b = 0.0f32;
        stream_proxy_excess_blur(proxy, threshold, r, budget, |y, row| {
            if y == 0 || y + 1 >= ph {
                return;
            }
            for (x, bv) in row.iter().enumerate().skip(1).take(pw - 2) {
                let idx = y * pw + x;
                if !is_fit_px(idx) || bv[3] <= 1.0e-5 {
                    continue;
                }
                let rv = proxy.res[idx];
                for c in 0..3 {
                    let bc = f64::from(bv[c]);
                    num[c] += bc * f64::from(rv[c]);
                    den[c] += bc * bc;
                    max_b = max_b.max(bv[c]);
                }
            }
        })?;
        let max_den = den[0].max(den[1]).max(den[2]);
        if max_den <= 1.0e-6 {
            continue;
        }
        let mut min_gain = f64::MAX;
        let mut min_ch = 0usize;
        for c in 0..3 {
            if den[c] >= 0.10 * max_den {
                let gc = (num[c] / (den[c] + 1.0e-6)).max(0.0);
                if gc < min_gain {
                    min_gain = gc;
                    min_ch = c;
                }
            }
        }
        if !min_gain.is_finite() {
            continue;
        }
        let sb = min_gain.clamp(0.0, 2.0);
        if sb < 0.025 || sb * f64::from(max_b) < 0.006 {
            continue;
        }
        let score = 2.0 * sb * num[min_ch] - sb * sb * den[min_ch];
        if score > 0.0 && best_bloom.is_none_or(|b| score > b.2) {
            best_bloom = Some((r, sb, score));
        }
    }

    for (dst, rv) in rem.iter_mut().zip(proxy.res.iter()) {
        *dst = [rv[0], rv[1], rv[2]];
    }
    let (bloom_r, bloom_s) = if let Some((rb, sb, _)) = best_bloom {
        let sbf = sb as f32;
        stream_proxy_excess_blur(proxy, threshold, rb, budget, |y, row| {
            let r_slice = &mut rem[y * pw..(y + 1) * pw];
            for (dst, bv) in r_slice.iter_mut().zip(row.iter()) {
                dst[0] -= sbf * bv[0];
                dst[1] -= sbf * bv[1];
                dst[2] -= sbf * bv[2];
            }
        })?;
        (rb, sbf)
    } else {
        (0.0, 0.0)
    };

    // Step B: residual tinted halation on `rem`.
    let mut best_hal: Option<(f32, f32, [f32; 3], f64)> = None;
    for &r in radii {
        let mut num = [0.0f64; 3];
        let mut den = 0.0f64;
        let mut max_l = 0.0f32;
        stream_proxy_excess_blur(proxy, threshold, r, budget, |y, row| {
            if y == 0 || y + 1 >= ph {
                return;
            }
            for (x, bv) in row.iter().enumerate().skip(1).take(pw - 2) {
                let idx = y * pw + x;
                if !is_fit_px(idx) || bv[3] <= 1.0e-5 {
                    continue;
                }
                let bl = f64::from(bv[3]);
                let rv = rem[idx];
                num[0] += bl * f64::from(rv[0]);
                num[1] += bl * f64::from(rv[1]);
                num[2] += bl * f64::from(rv[2]);
                den += bl * bl;
                max_l = max_l.max(bv[3]);
            }
        })?;
        if den <= 1.0e-6 {
            continue;
        }
        let hc = [
            (num[0] / (den + 1.0e-6)).clamp(0.0, 2.0),
            (num[1] / (den + 1.0e-6)).clamp(0.0, 2.0),
            (num[2] / (den + 1.0e-6)).clamp(0.0, 2.0),
        ];
        let h_max = hc[0].max(hc[1]).max(hc[2]);
        if h_max < 0.025 || h_max * f64::from(max_l) < 0.006 {
            continue;
        }
        let mut score = 0.0f64;
        for c in 0..3 {
            score += 2.0 * hc[c] * num[c] - hc[c] * hc[c] * den;
        }
        if score > 0.0 && best_hal.is_none_or(|h| score > h.3) {
            let tint = [
                (hc[0] / h_max).clamp(0.0, 1.0) as f32,
                (hc[1] / h_max).clamp(0.0, 1.0) as f32,
                (hc[2] / h_max).clamp(0.0, 1.0) as f32,
            ];
            best_hal = Some((r, h_max as f32, tint, score));
        }
    }

    let (hal_r, hal_s, tint) = match best_hal {
        Some((rh, sh, t, _)) => (rh, sh, t),
        None => (0.0, 0.0, default_halation_tint()),
    };
    if bloom_s == 0.0 && hal_s == 0.0 {
        return Ok(None);
    }

    // Score candidate on the common unclipped receiver mask (and verify
    // grain-robust R^2 on 3x3-smoothed residuals inside the active halo).
    let proxy_stage = HalationStage {
        threshold,
        bloom_strength: bloom_s,
        bloom_radius: bloom_r,
        halation_strength: hal_s,
        halation_radius: hal_r,
        tint,
    };
    let mut streamer = HalationStreamer::new(pw, ph, &proxy_stage, budget)?;
    let mut delta_sse = 0.0f64;
    let mut halo_yy = 0.0f64;
    let mut halo_err = 0.0f64;
    let mut halo_count = 0usize;
    let mut max_glow = 0.0f32;
    let score_adj = score_cut / 0.90;
    for y in 0..ph {
        streamer.prepare_row(y, |x, sy| {
            let p = proxy.s3a[sy * pw + x];
            [p[0], p[1], p[2]]
        });
        if y == 0 || y + 1 >= ph {
            continue;
        }
        for x in 1..pw - 1 {
            let idx = y * pw + x;
            if proxy.res[idx][3] <= 0.0
                || proxy.s3a[idx][3] >= score_cut
                || proxy.adj_peak[idx] >= score_adj
            {
                continue;
            }
            let glow = streamer.add_glow(x, [0.0; 3]);
            let g_pk = glow[0].max(glow[1]).max(glow[2]);
            if g_pk <= 1.0e-5 {
                continue;
            }
            let rv = proxy.res[idx];
            for c in 0..3 {
                let gc = f64::from(glow[c]);
                let rc = f64::from(rv[c]);
                delta_sse += 2.0 * gc * rc - gc * gc;
            }
            if is_fit_px(idx) {
                max_glow = max_glow.max(g_pk);
                if g_pk >= 0.005 {
                    let rs = proxy.res_sm[idx];
                    for c in 0..3 {
                        let rc = f64::from(rs[c]);
                        let ec = rc - f64::from(glow[c]);
                        halo_yy += rc * rc;
                        halo_err += ec * ec;
                    }
                    halo_count += 1;
                }
            }
        }
    }

    if delta_sse <= 0.0 || halo_count < 16 || max_glow < 0.008 || halo_yy <= 1.0e-9 {
        return Ok(None);
    }
    let r2_halo = 1.0 - halo_err / halo_yy;
    if r2_halo < 0.15 {
        return Ok(None);
    }

    let dsf = proxy.ds as f32;
    let stage = HalationStage {
        threshold: threshold.clamp(0.0, MAX_HALATION_THRESHOLD),
        bloom_strength: bloom_s,
        bloom_radius: (bloom_r * dsf).min(MAX_HALATION_RADIUS),
        halation_strength: hal_s,
        halation_radius: (hal_r * dsf).min(MAX_HALATION_RADIUS),
        tint,
    };
    stage.validate()?;
    Ok(Some((stage, delta_sse)))
}

fn fit_halation_inner(
    pair: &AlignedImagePair<'_>,
    raw_edit: &RawEditStage,
    vig: Option<(VignetteStage, f32)>,
    clarity: Option<ClarityStage>,
    s4: Stage4Eval<'_>,
    budget: &ResourceBudget,
) -> ImgResult<Option<HalationStage>> {
    let Some(proxy) = build_halation_proxy(pair, raw_edit, vig, clarity, s4, budget)? else {
        return Ok(None);
    };
    let pn = proxy.pw * proxy.ph;
    let dsf = proxy.ds as f32;
    let max_r = (0.25 * (proxy.pw.min(proxy.ph) as f32)).min(MAX_HALATION_RADIUS / dsf);
    let mut radii = [0.0f32; 6];
    let mut nr = 0usize;
    if proxy.ds >= 2 && 1.0 <= max_r {
        radii[nr] = 1.0;
        nr += 1;
    }
    for r in [2.0f32, 4.0, 6.0, 10.0, 16.0] {
        if r <= max_r {
            radii[nr] = r;
            nr += 1;
        }
    }
    if nr == 0 {
        return Ok(None);
    }

    // Use p99.9 of valid proxy peaks (rather than a single outlier/overshoot
    // pixel) to anchor candidate highlight thresholds.
    let rem_budget_base = sub_budget(budget, (pn as u64) * 48)?;
    let peak_ref = {
        let mut pks = try_alloc_cap::<f32>(pn, &rem_budget_base)?;
        for p in &proxy.s3a {
            if p[3].is_finite() {
                pks.push(p[3]);
            }
        }
        pks.sort_unstable_by(f32::total_cmp);
        sorted_quantile(&pks, 0.999).min(proxy.peak_max)
    };
    if !peak_ref.is_finite() || peak_ref < 0.35 {
        return Ok(None);
    }

    let t_hi = (peak_ref * 0.95).min(MAX_HALATION_THRESHOLD);
    let mut thresholds = [0.0f32; 4];
    let mut nt = 0usize;
    let mut prev_t: Option<f32> = None;
    for frac in [0.50f32, 0.65, 0.78, 0.88] {
        let t = (frac * peak_ref).clamp(0.25, t_hi);
        if prev_t == Some(t) || (nt > 0 && (t - thresholds[nt - 1]).abs() < 0.03) {
            continue;
        }
        prev_t = Some(t);
        let bright = proxy.s3a.iter().filter(|p| p[3] > t).count();
        let bfrac = (bright as f64) / (pn as f64);
        if bright >= 4 && (0.0005..=0.35).contains(&bfrac) {
            thresholds[nt] = t;
            nt += 1;
        }
    }
    if nt == 0 {
        return Ok(None);
    }

    // Reserve proxy (48 B/px) + `rem` (12 B/px) = 60 B/px before streaming blurs.
    let mut rem = try_alloc_filled(pn, [0.0f32; 3], &rem_budget_base)?;
    let blur_budget = sub_budget(budget, (pn as u64) * 60)?;
    let score_cut = thresholds[nt - 1] * 0.90;

    let mut best: Option<(HalationStage, f64)> = None;
    for &t in &thresholds[..nt] {
        if let Some(cand) =
            fit_halation_for_threshold(&proxy, t, score_cut, &radii[..nr], &mut rem, &blur_budget)?
            && best.is_none_or(|b| cand.1 > b.1)
        {
            best = Some(cand);
        }
    }
    Ok(best.map(|b| b.0))
}

struct GuidedScratch<'a> {
    l_s: &'a [f32],
    mean_l: &'a [f32],
    mean_l2: &'a [f32],
    tmp_a: &'a mut [f32],
    tmp_b: &'a mut [f32],
    detail: &'a mut [f32],
}

fn compute_guided_detail(
    sc: &mut GuidedScratch<'_>,
    w: usize,
    h: usize,
    radius: f32,
    edge_eps: f32,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let eps = f64::from(edge_eps);
    for i in 0..sc.l_s.len() {
        let ml = f64::from(sc.mean_l[i]);
        let var = (f64::from(sc.mean_l2[i]) - ml * ml).max(0.0);
        let a = var / (var + eps);
        sc.tmp_a[i] = a as f32;
        sc.tmp_b[i] = ((1.0 - a) * ml) as f32;
    }
    blur_plane_f32(sc.tmp_a, sc.detail, w, h, radius, budget)?;
    blur_plane_f32(sc.tmp_b, sc.tmp_a, w, h, radius, budget)?;
    for i in 0..sc.l_s.len() {
        let l = sc.l_s[i];
        let base = (sc.detail[i] * l + sc.tmp_a[i]).clamp(0.0, 1.0);
        sc.detail[i] = l - base;
    }
    Ok(())
}

fn fit_clarity_and_sharpen(
    l_s: &mut [f32],
    l_t: &[f32],
    valid: &[u8],
    rw: usize,
    rh: usize,
    budget: &ResourceBudget,
) -> ImgResult<(Option<ClarityStage>, Option<SharpenStage>)> {
    if rw < 8 || rh < 8 {
        return Ok((None, None));
    }
    let n = rw * rh;
    let border = 2usize;

    let clarity = if rw >= 16 && rh >= 16 {
        // 7 f32 planes: diff_lp, h_lp, mean_l, mean_l2, tmp_a, tmp_b, detail = 28 B/px.
        let planes_bytes = (n as u64) * 28;
        budget.check_alloc_bytes(planes_bytes)?;
        let mut diff_lp = try_alloc_filled(n, 0.0f32, budget)?;
        let mut h_lp = try_alloc_filled(n, 0.0f32, budget)?;
        let mut mean_l = try_alloc_filled(n, 0.0f32, budget)?;
        let mut mean_l2 = try_alloc_filled(n, 0.0f32, budget)?;
        let mut tmp_a = try_alloc_filled(n, 0.0f32, budget)?;
        let mut tmp_b = try_alloc_filled(n, 0.0f32, budget)?;
        let mut detail = try_alloc_filled(n, 0.0f32, budget)?;
        let blur_budget = sub_budget(budget, planes_bytes)?;

        let sigma_lp = 2.0f32;
        for i in 0..n {
            tmp_a[i] = if valid[i] != 0 { l_t[i] - l_s[i] } else { 0.0 };
        }
        blur_plane_f32(&tmp_a, &mut diff_lp, rw, rh, sigma_lp, &blur_budget)?;

        // High-frequency nuisance regressor so Stage 5b sharpening does not leak
        // into the Stage 5a clarity estimate.
        blur_plane_f32(l_s, &mut tmp_a, rw, rh, 1.2, &blur_budget)?;
        for i in 0..n {
            tmp_b[i] = l_s[i] - tmp_a[i];
        }
        blur_plane_f32(&tmp_b, &mut h_lp, rw, rh, sigma_lp, &blur_budget)?;

        let max_r = 0.25 * (rw.min(rh) as f32);
        let mut best: Option<(ClarityStage, f64)> = None;
        for r in [4.0f32, 8.0, 14.0, 22.0] {
            if r > max_r {
                continue;
            }
            blur_plane_f32(l_s, &mut mean_l, rw, rh, r, &blur_budget)?;
            for i in 0..n {
                tmp_a[i] = l_s[i] * l_s[i];
            }
            blur_plane_f32(&tmp_a, &mut mean_l2, rw, rh, r, &blur_budget)?;

            for eps in [0.01f32, 0.04, 0.12] {
                let mut sc = GuidedScratch {
                    l_s,
                    mean_l: &mean_l,
                    mean_l2: &mean_l2,
                    tmp_a: &mut tmp_a,
                    tmp_b: &mut tmp_b,
                    detail: &mut detail,
                };
                compute_guided_detail(&mut sc, rw, rh, r, eps, &blur_budget)?;
                blur_plane_f32(&detail, &mut tmp_b, rw, rh, sigma_lp, &blur_budget)?;

                let (mut s_dd, mut s_hh, mut s_dh, mut s_dy, mut s_hy) =
                    (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
                let mut cnt = 0usize;
                for y in border..rh - border {
                    for x in border..rw - border {
                        let i = y * rw + x;
                        if valid[i] == 0 {
                            continue;
                        }
                        let d = f64::from(tmp_b[i]);
                        let hv = f64::from(h_lp[i]);
                        let yv = f64::from(diff_lp[i]);
                        s_dd += d * d;
                        s_hh += hv * hv;
                        s_dh += d * hv;
                        s_dy += d * yv;
                        s_hy += hv * yv;
                        cnt += 1;
                    }
                }
                if cnt < 64 {
                    continue;
                }
                let reg_d = 1.0e-6 * (cnt as f64) + 1.0e-4 * s_dd;
                let reg_h = 1.0e-6 * (cnt as f64) + 1.0e-4 * s_hh;
                let a00 = s_dd + reg_d;
                let a11 = s_hh + reg_h;
                let det = a00 * a11 - s_dh * s_dh;
                if det <= 1.0e-18 {
                    continue;
                }
                let amount = ((a11 * s_dy - s_dh * s_hy) / det).clamp(-1.0, 2.0);
                let beta = ((a00 * s_hy - s_dh * s_dy) / det).clamp(-2.0, 4.0);
                let beta0 = (s_hy / a11).clamp(-2.0, 4.0);
                if amount.abs() < 0.05 {
                    continue;
                }
                let red_dh = 2.0 * (amount * s_dy + beta * s_hy)
                    - (amount * amount * s_dd + 2.0 * amount * beta * s_dh + beta * beta * s_hh);
                let red_h = 2.0 * beta0 * s_hy - beta0 * beta0 * s_hh;
                let inc_sse = red_dh - red_h;
                if inc_sse <= 0.0 {
                    continue;
                }

                // Evaluate R^2 and t^2 on active mid-frequency pixels so large
                // flat grainy regions do not dilute localized texture patches.
                let (mut act_cnt, mut act_dd, mut act_sse_h, mut act_sse_dh) =
                    (0usize, 0.0f64, 0.0f64, 0.0f64);
                for y in border..rh - border {
                    for x in border..rw - border {
                        let i = y * rw + x;
                        if valid[i] == 0 {
                            continue;
                        }
                        let d = f64::from(tmp_b[i]);
                        if d.abs() < 0.012 {
                            continue;
                        }
                        let hv = f64::from(h_lp[i]);
                        let yv = f64::from(diff_lp[i]);
                        let eh = yv - beta0 * hv;
                        let edh = yv - amount * d - beta * hv;
                        act_cnt += 1;
                        act_dd += d * d;
                        act_sse_h += eh * eh;
                        act_sse_dh += edh * edh;
                    }
                }
                if act_cnt < 32 || act_sse_h <= 1.0e-10 {
                    continue;
                }
                let act_rms = (act_dd / (act_cnt as f64)).sqrt();
                let act_inc = act_sse_h - act_sse_dh;
                let r2 = act_inc / act_sse_h;
                let t2 = act_inc / (act_sse_dh.max(1.0e-12) / (act_cnt as f64));
                if act_rms < 0.008 || amount.abs() * act_rms < 0.0025 || r2 < 0.15 || t2 < 25.0 {
                    continue;
                }
                let cand = ClarityStage {
                    amount: amount as f32,
                    radius: r,
                    edge_eps: eps,
                };
                if best.is_none_or(|b| inc_sse > b.1) {
                    best = Some((cand, inc_sse));
                }
            }
        }

        if let Some((cl, _)) = best {
            blur_plane_f32(l_s, &mut mean_l, rw, rh, cl.radius, &blur_budget)?;
            for i in 0..n {
                tmp_a[i] = l_s[i] * l_s[i];
            }
            blur_plane_f32(&tmp_a, &mut mean_l2, rw, rh, cl.radius, &blur_budget)?;
            let mut sc = GuidedScratch {
                l_s,
                mean_l: &mean_l,
                mean_l2: &mean_l2,
                tmp_a: &mut tmp_a,
                tmp_b: &mut tmp_b,
                detail: &mut detail,
            };
            compute_guided_detail(&mut sc, rw, rh, cl.radius, cl.edge_eps, &blur_budget)?;
            for i in 0..n {
                l_s[i] = (l_s[i] + cl.amount * detail[i]).clamp(0.0, 1.0);
            }
            Some(cl)
        } else {
            None
        }
    } else {
        None
    };

    // Stage 5b: thresholded Gaussian unsharp mask / softness on `l_s` (post-clarity).
    let blur_bytes = (n as u64) * 4;
    let mut blur = try_alloc_filled(n, 0.0f32, budget)?;
    let ring_budget = sub_budget(budget, blur_bytes)?;
    let max_sr = (0.25 * (rw.min(rh) as f32)).min(MAX_SHARPEN_RADIUS);
    let mut best_sh: Option<(SharpenStage, f64)> = None;
    for r in [0.6f32, 1.0, 1.5, 2.2, 3.5] {
        if r > max_sr {
            continue;
        }
        blur_plane_f32(l_s, &mut blur, rw, rh, r, &ring_budget)?;
        for thresh in [0.0f32, 0.01, 0.02, 0.04] {
            let (mut num, mut den, mut active_cnt) = (0.0f64, 0.0f64, 0usize);
            let (mut e_num, mut e_den, mut e_yy, mut e_cnt) = (0.0f64, 0.0f64, 0.0f64, 0usize);
            for y in border..rh - border {
                for x in border..rw - border {
                    let i = y * rw + x;
                    if valid[i] == 0 {
                        continue;
                    }
                    let u = l_s[i] - blur[i];
                    let au = u.abs();
                    if au <= thresh {
                        continue;
                    }
                    let f = f64::from(u.signum() * (au - thresh));
                    let dv = f64::from(l_t[i] - l_s[i]);
                    num += f * dv;
                    den += f * f;
                    active_cnt += 1;
                    if f.abs() > 0.008 {
                        e_num += f * dv;
                        e_den += f * f;
                        e_yy += dv * dv;
                        e_cnt += 1;
                    }
                }
            }
            if e_cnt < 16 || den <= 1.0e-10 || e_yy <= 1.0e-10 {
                continue;
            }
            let amount = (num / (den + 1.0e-6 * (active_cnt as f64))).clamp(-1.0, 3.0);
            if amount.abs() < 0.06 {
                continue;
            }
            let delta_sse = 2.0 * amount * num - amount * amount * den;
            let e_delta = 2.0 * amount * e_num - amount * amount * e_den;
            let e_rms = (e_den / (e_cnt as f64)).sqrt();
            let r2_edge = e_delta / e_yy;
            let e_resid = (e_yy - e_delta).max(1.0e-12);
            let t2 = e_delta / (e_resid / (e_cnt as f64));
            if delta_sse <= 0.0
                || e_rms < 0.01
                || amount.abs() * e_rms < 0.004
                || r2_edge < 0.12
                || t2 < 25.0
            {
                continue;
            }
            let cand = SharpenStage {
                amount: amount as f32,
                radius: r,
                threshold: thresh,
            };
            if best_sh.is_none_or(|b| delta_sse > b.1) {
                best_sh = Some((cand, delta_sse));
            }
        }
    }

    Ok((clarity, best_sh.map(|b| b.0)))
}

fn grain_corr_1d(lag: usize, size: f64) -> f64 {
    if lag == 0 {
        return 1.0;
    }
    let delta = (lag as f64) / size;
    if delta >= 2.0 {
        return 0.0;
    }
    const STEPS: usize = 32;
    let mut sum = 0.0f64;
    for k in 0..STEPS {
        let u = ((k as f64) + 0.5) / (STEPS as f64);
        let v = u + delta;
        let iv = v.floor() as i32;
        let fv = v - (iv as f64);
        let dot = if iv == 0 {
            (1.0 - u) * (1.0 - fv) + u * fv
        } else if iv == 1 {
            u * (1.0 - fv)
        } else {
            0.0
        };
        let nu = ((1.0 - u) * (1.0 - u) + u * u).sqrt();
        let nv = ((1.0 - fv) * (1.0 - fv) + fv * fv).sqrt();
        sum += dot / (nu * nv);
    }
    sum / (STEPS as f64)
}

fn grain_block_stats_for_size(size: f64) -> (f64, f64) {
    let b = GRAIN_BLOCK_SIZE;
    let bf = b as f64;
    let mut r1 = 0.0f64;
    let mut m1 = bf; // lag 0 contributes `b` pairs of 1.0
    for d in 1..b {
        let cd = grain_corr_1d(d, size);
        if d == 1 {
            r1 = cd;
        }
        m1 += 2.0 * ((b - d) as f64) * cd;
    }
    m1 /= bf * bf;
    let c_mean = m1 * m1;
    let var_factor = (1.0 - c_mean).max(0.25);
    let rho1 = (r1 - c_mean) / (1.0 - c_mean).max(1.0e-6);
    (var_factor, rho1)
}

fn invert_grain_size(rho1_obs: f64) -> (f32, f64) {
    let white_vf = 1.0 - 1.0 / ((GRAIN_BLOCK_SIZE * GRAIN_BLOCK_SIZE) as f64);
    if !rho1_obs.is_finite() || rho1_obs <= 0.18 {
        return (1.0, white_vf);
    }
    let mut lo = 1.0f64;
    let mut hi = 8.0f64;
    let (_, r_lo) = grain_block_stats_for_size(lo);
    if rho1_obs <= r_lo {
        // `sample_grain_2d` evaluates `size == 1.0` directly on integer lattice
        // points (`rho1 = 0`), so pair `size = 1.0` with `white_vf` rather than
        // the phase-averaged `size -> 1+` variance factor.
        return (1.0, white_vf);
    }
    let (vf_hi, r_hi) = grain_block_stats_for_size(hi);
    if rho1_obs >= r_hi {
        return (hi as f32, vf_hi);
    }
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        let (_, rm) = grain_block_stats_for_size(mid);
        if rm < rho1_obs {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s = 0.5 * (lo + hi);
    let sf = s as f32;
    if sf <= 1.0 {
        return (1.0, white_vf);
    }
    let (vf, _) = grain_block_stats_for_size(f64::from(sf));
    (sf, vf)
}

#[derive(Clone, Copy)]
struct GrainBlockObs {
    y_mean: f64,
    excess_var: f64,
    excess_diff: f64,
    var_r: f64,
    cov1_r: f64,
}

fn measure_grain_block(
    s_blk: &[[f32; 3]; GRAIN_BLOCK_SIZE * GRAIN_BLOCK_SIZE],
    t_blk: &[[f32; 3]; GRAIN_BLOCK_SIZE * GRAIN_BLOCK_SIZE],
) -> Option<GrainBlockObs> {
    let b = GRAIN_BLOCK_SIZE;
    let n = (b * b) as f64;
    let inv_n = 1.0 / n;
    let mut ms = [0.0f64; 3];
    let mut mt = [0.0f64; 3];
    for (s, t) in s_blk.iter().zip(t_blk.iter()) {
        for c in 0..3 {
            ms[c] += f64::from(s[c]);
            mt[c] += f64::from(t[c]);
        }
    }
    for c in 0..3 {
        ms[c] *= inv_n;
        mt[c] *= inv_n;
        if !(0.04..=0.96).contains(&ms[c]) {
            return None;
        }
    }
    let y_mean = 0.2126 * ms[0] + 0.7152 * ms[1] + 0.0722 * ms[2];
    if !(0.06..=0.94).contains(&y_mean) {
        return None;
    }

    let mr = [mt[0] - ms[0], mt[1] - ms[1], mt[2] - ms[2]];
    let mut r_blk = [[0.0f64; 3]; GRAIN_BLOCK_SIZE * GRAIN_BLOCK_SIZE];
    let (mut vs, mut vt, mut vr, mut vds, mut vdt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut sx_num, mut sy_num, mut s_den) = (0.0f64, 0.0f64, 0.0f64);
    let half = 0.5 * ((b - 1) as f64);
    for by in 0..b {
        let dy = (by as f64) - half;
        for bx in 0..b {
            let dx = (bx as f64) - half;
            let i = by * b + bx;
            let ds = [
                f64::from(s_blk[i][0]) - ms[0],
                f64::from(s_blk[i][1]) - ms[1],
                f64::from(s_blk[i][2]) - ms[2],
            ];
            let dt = [
                f64::from(t_blk[i][0]) - mt[0],
                f64::from(t_blk[i][1]) - mt[1],
                f64::from(t_blk[i][2]) - mt[2],
            ];
            let dr = [
                f64::from(t_blk[i][0] - s_blk[i][0]) - mr[0],
                f64::from(t_blk[i][1] - s_blk[i][1]) - mr[1],
                f64::from(t_blk[i][2] - s_blk[i][2]) - mr[2],
            ];
            r_blk[i] = dr;
            for c in 0..3 {
                vs += ds[c] * ds[c];
                vt += dt[c] * dt[c];
                vr += dr[c] * dr[c];
            }
            let (srg, srb, sgb) = (ds[0] - ds[1], ds[0] - ds[2], ds[1] - ds[2]);
            let (trg, trb, tgb) = (dt[0] - dt[1], dt[0] - dt[2], dt[1] - dt[2]);
            vds += srg * srg + srb * srb + sgb * sgb;
            vdt += trg * trg + trb * trb + tgb * tgb;
            let rl = 0.2126 * dr[0] + 0.7152 * dr[1] + 0.0722 * dr[2];
            sx_num += dx * rl;
            sy_num += dy * rl;
            s_den += dx * dx;
        }
    }
    // Reject blocks carrying a strong residual gradient (e.g. unmodeled halo).
    if s_den > 0.0 && ((sx_num / s_den).abs() > 0.02 || (sy_num / s_den).abs() > 0.02) {
        return None;
    }
    let inv_3n = inv_n / 3.0;
    let var_s = vs * inv_3n;
    let var_t = vt * inv_3n;
    let var_r = vr * inv_3n;
    let excess_var = (var_t - var_s).max(0.0).min(var_r);
    let excess_diff = (vdt - vds).max(0.0) * inv_3n;

    let mut cov = 0.0f64;
    let mut pairs = 0usize;
    for by in 0..b {
        for bx in 0..b {
            let a = r_blk[by * b + bx];
            if bx + 1 < b {
                let nb = r_blk[by * b + bx + 1];
                cov += a[0] * nb[0] + a[1] * nb[1] + a[2] * nb[2];
                pairs += 1;
            }
            if by + 1 < b {
                let nb = r_blk[(by + 1) * b + bx];
                cov += a[0] * nb[0] + a[1] * nb[1] + a[2] * nb[2];
                pairs += 1;
            }
        }
    }
    let cov1_r = cov / ((pairs * 3) as f64);
    Some(GrainBlockObs {
        y_mean,
        excess_var,
        excess_diff,
        var_r,
        cov1_r,
    })
}

#[derive(Clone, Copy)]
struct DetailFitCtx<'a> {
    raw_edit: &'a RawEditStage,
    spatial: &'a SpatialStages,
    s4: Stage4Eval<'a>,
    grain_seed: u32,
}

fn fit_grain_inner(
    pair: &AlignedImagePair<'_>,
    ctx: DetailFitCtx<'_>,
    s4_full: Option<&[[f32; 4]]>,
    budget: &ResourceBudget,
) -> ImgResult<Option<GrainStage>> {
    let w = pair.width as usize;
    let h = pair.height as usize;
    let b = GRAIN_BLOCK_SIZE;
    let m = GRAIN_BLOCK_MARGIN;
    if w < 16 || h < 16 || w < b + 2 * m || h < b + 2 * m {
        return Ok(None);
    }
    let nx = (w - 2 * m) / b;
    let ny = (h - 2 * m) / b;
    let total_blocks = nx * ny;
    let step = total_blocks.div_ceil(MAX_GRAIN_BLOCKS).max(1);
    let cap = total_blocks.div_ceil(step).min(MAX_GRAIN_BLOCKS);
    let obs_bytes = (cap as u64) * (core::mem::size_of::<GrainBlockObs>() as u64);
    let scratch_bytes = obs_bytes + (cap as u64) * 16;
    budget.check_alloc_bytes(scratch_bytes)?;
    let mut blocks = try_alloc_cap::<GrainBlockObs>(cap, budget)?;

    let gains = ctx.raw_edit.static_gains();
    let vig = ctx.spatial.vignette.filter(|v| !v.is_identity());
    let vig_geom = vig.map(|v| VignetteGeom::new(w, h, v.center));
    let hal_cut = ctx
        .spatial
        .halation
        .filter(|hl| !hl.is_identity())
        .map(|hl| hl.threshold * 0.90);

    let mut s_blk = [[0.0f32; 3]; GRAIN_BLOCK_SIZE * GRAIN_BLOCK_SIZE];
    let mut t_blk = [[0.0f32; 3]; GRAIN_BLOCK_SIZE * GRAIN_BLOCK_SIZE];
    for bi in (0..total_blocks).step_by(step) {
        if blocks.len() >= cap {
            break;
        }
        let bx0 = m + (bi % nx) * b;
        let by0 = m + (bi / nx) * b;
        let mut min_l = f32::MAX;
        let mut max_l = 0.0f32;
        let mut flat_ok = true;
        'blk: for y in (by0 - m)..(by0 + b + m) {
            let row_off = y * w;
            let yf = (y as f64) + 0.5;
            for x in (bx0 - m)..(bx0 + b + m) {
                let idx = row_off + x;
                let sp = pair.source_linear[idx];
                let tp = pair.target[idx];
                let Some((sl, tl)) = sanitize_fit_pair(
                    [sp[0], sp[1], sp[2]],
                    [tp[0], tp[1], tp[2]],
                    pair.target_color_space,
                ) else {
                    flat_ok = false;
                    break 'blk;
                };
                let s4_lin = if let Some(full) = s4_full {
                    let p = full[idx];
                    [p[0], p[1], p[2]]
                } else {
                    let mut sv = ctx.raw_edit.apply_static_rgb(sl, gains, MAX_LINEAR_SRC);
                    if let (Some(ref v), Some(ref g)) = (vig, vig_geom) {
                        let vg = v.gain_at_r2(g.r2_at((x as f64) + 0.5, yf));
                        sv = [sv[0] * vg, sv[1] * vg, sv[2] * vg];
                    }
                    if let Some(hc) = hal_cut
                        && sv[0].max(sv[1]).max(sv[2]) >= hc
                    {
                        flat_ok = false;
                        break 'blk;
                    }
                    ctx.s4.apply(sv)
                };
                let ss = linear_rgb_to_srgb_unit(s4_lin);
                let l = rec709_luma(ss);
                min_l = min_l.min(l);
                max_l = max_l.max(l);
                if max_l - min_l > 0.04 {
                    flat_ok = false;
                    break 'blk;
                }
                if x >= bx0 && x < bx0 + b && y >= by0 && y < by0 + b {
                    let li = (y - by0) * b + (x - bx0);
                    s_blk[li] = ss;
                    t_blk[li] = linear_rgb_to_srgb_unit(tl);
                }
            }
        }
        if flat_ok && let Some(obs) = measure_grain_block(&s_blk, &t_blk) {
            blocks.push(obs);
        }
    }

    if blocks.len() < 3 {
        return Ok(None);
    }

    let var_floor = 0.5 * MIN_GRAIN_STRENGTH * MIN_GRAIN_STRENGTH;
    let (mut sum_cov, mut sum_vr, mut sum_ev, mut sum_ed) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for o in &blocks {
        if o.excess_var >= var_floor {
            sum_cov += o.cov1_r;
            sum_vr += o.var_r;
            sum_ev += o.excess_var;
            sum_ed += o.excess_diff;
        }
    }
    let rho1_obs = if sum_vr > 1.0e-12 {
        sum_cov / sum_vr
    } else {
        0.0
    };
    let (size, var_factor) = invert_grain_size(rho1_obs);

    const BINS: usize = 6;
    let mut bin_y = try_alloc_cap::<f64>(blocks.len(), budget)?;
    let mut bin_s = try_alloc_cap::<f64>(blocks.len(), budget)?;
    let mut pts = [(0.0f64, 0.0f64); BINS];
    let mut n_bins = 0usize;
    let mut max_bin_s = 0.0f64;
    let mut sum_bin_s = 0.0f64;
    for k in 0..BINS {
        bin_y.clear();
        bin_s.clear();
        for o in &blocks {
            let bk = ((o.y_mean * (BINS as f64)).floor() as usize).min(BINS - 1);
            if bk == k {
                bin_y.push(o.y_mean);
                bin_s.push((o.excess_var / var_factor).sqrt());
            }
        }
        if !bin_s.is_empty() {
            bin_y.sort_unstable_by(f64::total_cmp);
            bin_s.sort_unstable_by(f64::total_cmp);
            let ym = sorted_quantile_f64(&bin_y, 0.5);
            let sm = sorted_quantile_f64(&bin_s, 0.5);
            pts[n_bins] = (ym, sm);
            n_bins += 1;
            max_bin_s = max_bin_s.max(sm);
            sum_bin_s += sm;
        }
    }
    if n_bins == 0 {
        return Ok(None);
    }
    let sigma_bar = sum_bin_s / (n_bins as f64);
    if sigma_bar.max(0.5 * max_bin_s) < MIN_GRAIN_STRENGTH {
        return Ok(None);
    }

    // Non-negative regularized Bernstein fit via projected coordinate descent.
    let mut ata = [[0.0f64; 3]; 3];
    let mut atb = [0.0f64; 3];
    for &(ym, sm) in &pts[..n_bins] {
        let phi = grain_luma_basis(ym);
        for i in 0..3 {
            atb[i] += phi[i] * sm;
            for j in 0..3 {
                ata[i][j] += phi[i] * phi[j];
            }
        }
    }
    let lambda = 0.002f64;
    for i in 0..3 {
        ata[i][i] += lambda;
        atb[i] += lambda * sigma_bar;
    }
    let mut a = [sigma_bar; 3];
    for _ in 0..48 {
        for i in 0..3 {
            let mut rhs = atb[i];
            for (j, &aj) in a.iter().enumerate() {
                if j != i {
                    rhs -= ata[i][j] * aj;
                }
            }
            a[i] = (rhs / ata[i][i]).max(0.0);
        }
    }

    let a_max = a[0].max(a[1]).max(a[2]);
    let mut strength = ((a[0] + a[1] + a[2]) / 3.0).max(a_max * 0.25);
    if strength < MIN_GRAIN_STRENGTH {
        return Ok(None);
    }
    strength = strength.min(1.0);
    let mut chroma_ratio = if sum_ev > 1.0e-12 {
        (sum_ed / (2.0 * sum_ev)).clamp(0.0, 1.0).sqrt() as f32
    } else {
        0.0
    };
    if chroma_ratio < 0.03 {
        chroma_ratio = 0.0;
    }

    let stage = GrainStage {
        strength: strength as f32,
        size: size.clamp(0.25, 16.0),
        shadow_weight: (a[0] / strength).clamp(0.0, 4.0) as f32,
        midtone_weight: (a[1] / strength).clamp(0.0, 4.0) as f32,
        highlight_weight: (a[2] / strength).clamp(0.0, 4.0) as f32,
        chroma_ratio,
        seed: ctx.grain_seed,
    };
    stage.validate()?;
    Ok(Some(stage))
}

#[inline]
fn detail_roi_luma(px: [f32; 4], tgt: [f32; 4]) -> Option<f32> {
    if !px[0].is_finite()
        || !px[1].is_finite()
        || !px[2].is_finite()
        || !tgt[0].is_finite()
        || !tgt[1].is_finite()
        || !tgt[2].is_finite()
    {
        return None;
    }
    let l = rec709_luma([
        px[0].clamp(0.0, MAX_LINEAR_SRC),
        px[1].clamp(0.0, MAX_LINEAR_SRC),
        px[2].clamp(0.0, MAX_LINEAR_SRC),
    ]);
    // Compress HDR range so a single bright outlier cannot outweigh rich
    // midtone edge/texture detail, and skip crushed/near-saturated extremes.
    let p = (l / (1.0 + l)).sqrt();
    (p.is_finite() && (0.02..=0.98).contains(&p)).then_some(p)
}

fn score_detail_roi(
    pair: &AlignedImagePair<'_>,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
) -> f64 {
    const STEP: usize = 8;
    let w = pair.width as usize;
    let mut score = 0.0f64;
    let y_end = rh.saturating_sub(1);
    let x_end = rw.saturating_sub(1);
    for ry in (0..y_end).step_by(STEP) {
        let sy = y0 + ry;
        let row = sy * w;
        let row1 = (sy + 1) * w;
        let has_ys = ry + STEP < rh;
        let rows = if has_ys { (sy + STEP) * w } else { 0 };
        for rx in (0..x_end).step_by(STEP) {
            let sx = x0 + rx;
            let i0 = row + sx;
            let Some(l0) = detail_roi_luma(pair.source_linear[i0], pair.target[i0]) else {
                continue;
            };
            if let Some(lx) = detail_roi_luma(pair.source_linear[i0 + 1], pair.target[i0 + 1]) {
                score += f64::from((lx - l0).abs());
            }
            if let Some(ly) = detail_roi_luma(pair.source_linear[row1 + sx], pair.target[row1 + sx])
            {
                score += f64::from((ly - l0).abs());
            }
            // Also probe stride-`STEP` differences so off-phase step edges and
            // mid-frequency clarity texture are captured without a full scan.
            if rx + STEP < rw
                && let Some(lxs) =
                    detail_roi_luma(pair.source_linear[i0 + STEP], pair.target[i0 + STEP])
            {
                score += f64::from((lxs - l0).abs());
            }
            if has_ys
                && let Some(lys) =
                    detail_roi_luma(pair.source_linear[rows + sx], pair.target[rows + sx])
            {
                score += f64::from((lys - l0).abs());
            }
        }
    }
    score
}

/// Pick a high-gradient `rw × rh` ROI origin on a bounded `<= 5×5` candidate
/// grid with zero heap allocation, keeping the center ROI on ties/near-ties.
fn select_detail_roi(pair: &AlignedImagePair<'_>, rw: usize, rh: usize) -> (usize, usize) {
    const GRID: usize = 5;
    let w = pair.width as usize;
    let h = pair.height as usize;
    if rw >= w && rh >= h {
        return (0, 0);
    }
    let max_x = w - rw;
    let max_y = h - rh;
    let cx = max_x / 2;
    let cy = max_y / 2;
    let mut best = (cx, cy);
    let center_score = score_detail_roi(pair, cx, cy, rw, rh);
    let min_beat = center_score * 1.05;
    let mut best_score = center_score;
    let nx = if max_x == 0 { 1 } else { GRID };
    let ny = if max_y == 0 { 1 } else { GRID };
    for iy in 0..ny {
        let y0 = if ny == 1 { 0 } else { (max_y * iy) / (ny - 1) };
        for ix in 0..nx {
            let x0 = if nx == 1 { 0 } else { (max_x * ix) / (nx - 1) };
            if (x0, y0) == (cx, cy) {
                continue;
            }
            let s = score_detail_roi(pair, x0, y0, rw, rh);
            if s > 0.0 && s > min_beat && s > best_score {
                best_score = s;
                best = (x0, y0);
            }
        }
    }
    best
}

fn fit_detail_inner(
    pair: &AlignedImagePair<'_>,
    ctx: DetailFitCtx<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(
    Option<ClarityStage>,
    Option<SharpenStage>,
    Option<GrainStage>,
)> {
    let w = pair.width as usize;
    let h = pair.height as usize;
    if w < 8 || h < 8 {
        return Ok((None, None, None));
    }
    let rw = w.min(SPATIAL_FIT_MAX_EDGE);
    let rh = h.min(SPATIAL_FIT_MAX_EDGE);
    let (x0, y0) = select_detail_roi(pair, rw, rh);
    let rn = rw * rh;
    // `s4_roi` (16) + `l_s` (4) + `l_t` (4) + `valid` (1) = 25 B/px.
    let roi_bytes = (rn as u64) * 16;
    let mut s4_roi = try_alloc_filled(rn, [0.0f32; 4], budget)?;
    let gains = ctx.raw_edit.static_gains();
    let vig = ctx.spatial.vignette.filter(|v| !v.is_identity());
    let vig_geom = vig.map(|v| VignetteGeom::new(w, h, v.center));
    for ry in 0..rh {
        let sy = y0 + ry;
        let yf = (sy as f64) + 0.5;
        for rx in 0..rw {
            let sx = x0 + rx;
            let sp = pair.source_linear[sy * w + sx];
            let mut sv =
                ctx.raw_edit
                    .apply_static_rgb([sp[0], sp[1], sp[2]], gains, MAX_LINEAR_SRC);
            if let (Some(ref v), Some(ref g)) = (vig, vig_geom) {
                let vg = v.gain_at_r2(g.r2_at((sx as f64) + 0.5, yf));
                sv = [sv[0] * vg, sv[1] * vg, sv[2] * vg];
            }
            s4_roi[ry * rw + rx] = [sv[0], sv[1], sv[2], 1.0];
        }
    }
    let after_roi = sub_budget(budget, roi_bytes)?;
    if let Some(ref hal) = ctx.spatial.halation.filter(|hl| !hl.is_identity()) {
        apply_halation_unchecked(rw, rh, &mut s4_roi, hal, &after_roi)?;
    }
    for px in &mut s4_roi {
        let out = ctx.s4.apply([px[0], px[1], px[2]]);
        px[0] = out[0];
        px[1] = out[1];
        px[2] = out[2];
    }

    let s4_full = if rw == w && rh == h {
        Some(s4_roi.as_slice())
    } else {
        None
    };
    // Estimate grain on pre-Stage-5 `s4_full` before dropping `s4_roi` so peak
    // scratch stays `<= 37 B/px` and matches the `rw < w || rh < h` path (on
    // mildly noisy sources with `max_l - min_l <= 0.04` and strong positive
    // sharpening, sharpened source noise can slightly inflate `excess_var`).
    let grain = fit_grain_inner(pair, ctx, s4_full, &after_roi)?;

    let luma_bytes = (rn as u64) * 9;
    after_roi.check_alloc_bytes(luma_bytes)?;
    let mut l_s = try_alloc_filled(rn, 0.0f32, &after_roi)?;
    let mut l_t = try_alloc_filled(rn, 0.0f32, &after_roi)?;
    let mut valid = try_alloc_filled(rn, 0u8, &after_roi)?;
    for ry in 0..rh {
        let sy = y0 + ry;
        for rx in 0..rw {
            let sx = x0 + rx;
            let ri = ry * rw + rx;
            let p = s4_roi[ri];
            let ls = linear_srgb_to_oklab([p[0], p[1], p[2]])[0].clamp(0.0, 1.0);
            l_s[ri] = ls;
            let sp = pair.source_linear[sy * w + sx];
            let tp = pair.target[sy * w + sx];
            if let Some((_, tl)) = sanitize_fit_pair(
                [sp[0], sp[1], sp[2]],
                [tp[0], tp[1], tp[2]],
                pair.target_color_space,
            ) {
                let lt = linear_srgb_to_oklab(tl)[0].clamp(0.0, 1.0);
                l_t[ri] = lt;
                if (0.03..=0.97).contains(&ls) && (0.01..=0.99).contains(&lt) {
                    valid[ri] = 1;
                }
            }
        }
    }
    drop(s4_roi);
    let cs_budget = sub_budget(budget, luma_bytes)?;
    let (clarity, sharpen) = fit_clarity_and_sharpen(&mut l_s, &l_t, &valid, rw, rh, &cs_budget)?;
    Ok((clarity, sharpen, grain))
}

/// Estimate Stage 3 (vignette, bloom/halation), Stage 5 (clarity, sharpen), and
/// Stage 6 (luminance-keyed film grain) from a single aligned `(source, target)`
/// pair relative to an already-fitted global [`FittedLook`].
///
/// Stages whose signal falls below significance thresholds (or on frames
/// smaller than `8×8` / `16×16`) are returned as `None`.
pub fn fit_spatial_stages_from_pair(
    pair: &AlignedImagePair<'_>,
    look: &FittedLook,
    grain_seed: u32,
    budget: &ResourceBudget,
) -> ImgResult<SpatialStages> {
    budget.validate()?;
    look.raw_edit.validate()?;
    look.color_grade.validate()?;
    look.spatial.validate()?;
    validate_aligned_pair(pair, budget)?;
    let lut = resolve_stage4_lut(&look.color_grade, Some(&look.residual_lut))?;
    let s4 = Stage4Eval {
        curve: &look.color_grade.tone_curve,
        lut,
    };
    let vig_fit = fit_vignette_inner(pair, &look.raw_edit, None, s4, budget)?;
    let hal = fit_halation_inner(pair, &look.raw_edit, vig_fit, None, s4, budget)?;
    let vignette = vig_fit.map(|v| v.0);
    let mut detail_raw_edit = look.raw_edit;
    if let Some((_, a0)) = vig_fit {
        detail_raw_edit.edit_delta.ev_delta =
            (detail_raw_edit.edit_delta.ev_delta + a0.log2()).clamp(-12.0, 12.0);
    }
    let optical = SpatialStages {
        vignette,
        halation: hal,
        ..SpatialStages::default()
    };
    let ctx = DetailFitCtx {
        raw_edit: &detail_raw_edit,
        spatial: &optical,
        s4,
        grain_seed,
    };
    let (clarity, sharpen, grain) = fit_detail_inner(pair, ctx, budget)?;
    Ok(SpatialStages {
        vignette,
        halation: hal,
        clarity,
        sharpen,
        grain,
    })
}

/// Estimate Stage 5 (clarity, sharpen) and Stage 6 (luminance-keyed film grain)
/// from a single aligned pair while holding `look.spatial`'s Stage 3 optical
/// stages (`vignette`, `halation`) fixed.
pub fn fit_detail_stages_from_pair(
    pair: &AlignedImagePair<'_>,
    look: &FittedLook,
    grain_seed: u32,
    budget: &ResourceBudget,
) -> ImgResult<SpatialStages> {
    budget.validate()?;
    look.raw_edit.validate()?;
    look.color_grade.validate()?;
    look.spatial.validate()?;
    validate_aligned_pair(pair, budget)?;
    let lut = resolve_stage4_lut(&look.color_grade, Some(&look.residual_lut))?;
    let s4 = Stage4Eval {
        curve: &look.color_grade.tone_curve,
        lut,
    };
    let ctx = DetailFitCtx {
        raw_edit: &look.raw_edit,
        spatial: &look.spatial,
        s4,
        grain_seed,
    };
    let (clarity, sharpen, grain) = fit_detail_inner(pair, ctx, budget)?;
    Ok(SpatialStages {
        vignette: look.spatial.vignette,
        halation: look.spatial.halation,
        clarity,
        sharpen,
        grain,
    })
}

fn merge_vignette(estimates: &[SpatialStages]) -> Option<VignetteStage> {
    let (mut sk2, mut sk4, mut scx, mut scy, mut n_some) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    for e in estimates {
        if let Some(v) = e
            .vignette
            .filter(|v| v.validate().is_ok() && !v.is_identity())
        {
            sk2 += f64::from(v.k2);
            sk4 += f64::from(v.k4);
            scx += f64::from(v.center[0]);
            scy += f64::from(v.center[1]);
            n_some += 1;
        }
    }
    if n_some == 0 {
        return None;
    }
    let inv_some = 1.0 / (n_some as f64);
    let (k2, k4) = clamp_vignette_coeffs(sk2 * inv_some, sk4 * inv_some);
    let dev = vignette_max_dev(k2, k4);
    if !dev.is_finite() || dev < 0.04 {
        return None;
    }
    let out = VignetteStage {
        k2: k2 as f32,
        k4: k4 as f32,
        center: [
            (scx * inv_some).clamp(0.0, 1.0) as f32,
            (scy * inv_some).clamp(0.0, 1.0) as f32,
        ],
    };
    (out.validate().is_ok() && !out.is_identity()).then_some(out)
}

fn merge_halation(estimates: &[SpatialStages]) -> Option<HalationStage> {
    let (mut st, mut n_all) = (0.0f64, 0usize);
    let (mut sbs, mut sbr, mut nb) = (0.0f64, 0.0f64, 0usize);
    let (mut shs, mut shr, mut nh) = (0.0f64, 0.0f64, 0usize);
    let mut stint = [0.0f64; 3];
    for e in estimates {
        if let Some(h) = e
            .halation
            .filter(|h| h.validate().is_ok() && !h.is_identity())
        {
            st += f64::from(h.threshold);
            n_all += 1;
            if h.bloom_active() {
                sbs += f64::from(h.bloom_strength);
                sbr += f64::from(h.bloom_radius);
                nb += 1;
            }
            if h.halation_active() {
                shs += f64::from(h.halation_strength);
                shr += f64::from(h.halation_radius);
                for (dst, &t) in stint.iter_mut().zip(&h.tint) {
                    *dst += f64::from(t);
                }
                nh += 1;
            }
        }
    }
    if n_all == 0 {
        return None;
    }
    let inv_all = 1.0 / (n_all as f64);
    let (bloom_strength, bloom_radius) = if nb > 0 {
        (
            (sbs * inv_all).clamp(0.0, 2.0) as f32,
            (sbr / (nb as f64)).clamp(0.0, f64::from(MAX_HALATION_RADIUS)) as f32,
        )
    } else {
        (0.0, 0.0)
    };
    let (halation_strength, halation_radius, tint) = if nh > 0 {
        let inv_h = 1.0 / (nh as f64);
        (
            (shs * inv_all).clamp(0.0, 2.0) as f32,
            (shr * inv_h).clamp(0.0, f64::from(MAX_HALATION_RADIUS)) as f32,
            [
                (stint[0] * inv_h).clamp(0.0, 4.0) as f32,
                (stint[1] * inv_h).clamp(0.0, 4.0) as f32,
                (stint[2] * inv_h).clamp(0.0, 4.0) as f32,
            ],
        )
    } else {
        (0.0, 0.0, default_halation_tint())
    };
    let out = HalationStage {
        threshold: (st * inv_all).clamp(0.0, f64::from(MAX_HALATION_THRESHOLD)) as f32,
        bloom_strength,
        bloom_radius,
        halation_strength,
        halation_radius,
        tint,
    };
    (out.validate().is_ok() && !out.is_identity()).then_some(out)
}

fn merge_clarity(estimates: &[SpatialStages]) -> Option<ClarityStage> {
    let (mut sa, mut sr, mut se, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for e in estimates {
        if let Some(c) = e
            .clarity
            .filter(|c| c.validate().is_ok() && !c.is_identity())
        {
            sa += f64::from(c.amount);
            sr += f64::from(c.radius);
            se += f64::from(c.edge_eps);
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let inv = 1.0 / (n as f64);
    let amount = (sa * inv).clamp(-1.0, 2.0);
    if !amount.is_finite() || amount.abs() < 0.05 {
        return None;
    }
    let out = ClarityStage {
        amount: amount as f32,
        radius: (sr * inv).clamp(0.0, f64::from(MAX_CLARITY_RADIUS)) as f32,
        edge_eps: (se * inv).clamp(1.0e-6, f64::from(MAX_CLARITY_EDGE_EPS)) as f32,
    };
    (out.validate().is_ok() && !out.is_identity()).then_some(out)
}

fn merge_sharpen(estimates: &[SpatialStages]) -> Option<SharpenStage> {
    let (mut sa, mut sr, mut st, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for e in estimates {
        if let Some(s) = e
            .sharpen
            .filter(|s| s.validate().is_ok() && !s.is_identity())
        {
            sa += f64::from(s.amount);
            sr += f64::from(s.radius);
            st += f64::from(s.threshold);
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let inv = 1.0 / (n as f64);
    let amount = (sa * inv).clamp(-1.0, 3.0);
    if !amount.is_finite() || amount.abs() < 0.06 {
        return None;
    }
    let out = SharpenStage {
        amount: amount as f32,
        radius: (sr * inv).clamp(0.0, f64::from(MAX_SHARPEN_RADIUS)) as f32,
        threshold: (st * inv).clamp(0.0, 1.0) as f32,
    };
    (out.validate().is_ok() && !out.is_identity()).then_some(out)
}

fn merge_grain(estimates: &[SpatialStages], seed: u32) -> Option<GrainStage> {
    let (mut ss, mut ssz, mut sws, mut swm, mut swh, mut sc, mut n) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    for e in estimates {
        if let Some(g) = e.grain.filter(|g| g.validate().is_ok() && !g.is_identity()) {
            ss += f64::from(g.strength);
            ssz += f64::from(g.size);
            sws += f64::from(g.shadow_weight);
            swm += f64::from(g.midtone_weight);
            swh += f64::from(g.highlight_weight);
            sc += f64::from(g.chroma_ratio);
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let inv = 1.0 / (n as f64);
    let strength = (ss * inv).clamp(0.0, 1.0);
    if !strength.is_finite() || strength < MIN_GRAIN_STRENGTH {
        return None;
    }
    let out = GrainStage {
        strength: strength as f32,
        size: (ssz * inv).clamp(0.25, 16.0) as f32,
        shadow_weight: (sws * inv).clamp(0.0, 4.0) as f32,
        midtone_weight: (swm * inv).clamp(0.0, 4.0) as f32,
        highlight_weight: (swh * inv).clamp(0.0, 4.0) as f32,
        chroma_ratio: (sc * inv).clamp(0.0, 1.0) as f32,
        seed,
    };
    (out.validate().is_ok() && !out.is_identity()).then_some(out)
}

fn compose_vignette(a: VignetteStage, b: VignetteStage) -> VignetteStage {
    let (mut s22, mut s24, mut s44, mut s2y, mut s4y) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 1..=16 {
        let r2 = (i as f64) / 16.0;
        let r4 = r2 * r2;
        let ga = 1.0 + r2 * (f64::from(a.k2) + r2 * f64::from(a.k4));
        let gb = 1.0 + r2 * (f64::from(b.k2) + r2 * f64::from(b.k4));
        let y = ga * gb - 1.0;
        s22 += r2 * r2;
        s24 += r2 * r4;
        s44 += r4 * r4;
        s2y += r2 * y;
        s4y += r4 * y;
    }
    let det = s22 * s44 - s24 * s24;
    let (rk2, rk4) = if det > 1.0e-12 {
        ((s44 * s2y - s24 * s4y) / det, (s22 * s4y - s24 * s2y) / det)
    } else {
        (
            f64::from(a.k2) + f64::from(b.k2),
            f64::from(a.k4) + f64::from(b.k4),
        )
    };
    let (k2, k4) = clamp_vignette_coeffs(rk2, rk4);
    VignetteStage {
        k2: k2 as f32,
        k4: k4 as f32,
        center: a.center,
    }
}

#[inline]
fn src_srgb_luma(px: [f32; 4]) -> f32 {
    let y = rec709_luma([
        sanitize_nonneg_f32(px[0]).min(1.0),
        sanitize_nonneg_f32(px[1]).min(1.0),
        sanitize_nonneg_f32(px[2]).min(1.0),
    ]);
    linear_to_srgb_channel(y)
}

/// Return `true` when `(x, y)` sits on a flat region or smooth linear ramp
/// (small multi-scale Laplacian at `d = 1, 2, 4`), so Stage 5 clarity and
/// sharpening are negligible and will not bias global Stage 2/4 tone fitting.
fn is_low_curvature_pixel(src: &[[f32; 4]], w: usize, h: usize, x: usize, y: usize) -> bool {
    let c = src_srgb_luma(src[y * w + x]);
    for (d, tol) in [(1usize, 0.015f32), (2, 0.018), (4, 0.022)] {
        if x >= d && x + d < w {
            let avg_x =
                0.5 * (src_srgb_luma(src[y * w + x - d]) + src_srgb_luma(src[y * w + x + d]));
            if (c - avg_x).abs() > tol {
                return false;
            }
        }
        if y >= d && y + d < h {
            let avg_y =
                0.5 * (src_srgb_luma(src[(y - d) * w + x]) + src_srgb_luma(src[(y + d) * w + x]));
            if (c - avg_y).abs() > tol {
                return false;
            }
        }
    }
    true
}

fn should_filter_low_curvature(
    pairs: &[AlignedImagePair<'_>],
    per_pair_cap: usize,
    min_samples: usize,
) -> bool {
    let mut total = 0usize;
    let mut smooth = 0usize;
    for pair in pairs {
        let w = pair.width as usize;
        let h = pair.height as usize;
        if w < 16 || h < 16 {
            return false;
        }
        let n = pair.source_linear.len();
        let stride = n.div_ceil(per_pair_cap).max(1);
        for idx in (0..n).step_by(stride) {
            let sp = pair.source_linear[idx];
            let tp = pair.target[idx];
            if sanitize_fit_pair(
                [sp[0], sp[1], sp[2]],
                [tp[0], tp[1], tp[2]],
                pair.target_color_space,
            )
            .is_none()
            {
                continue;
            }
            total += 1;
            if is_low_curvature_pixel(pair.source_linear, w, h, idx % w, idx / w) {
                smooth += 1;
            }
        }
    }
    smooth >= min_samples
        && smooth.saturating_mul(10) >= total.saturating_mul(4)
        && (total - smooth).saturating_mul(50) >= total
}

#[derive(Clone, Copy)]
struct SamplePlan {
    per_pair_cap: usize,
    total_cap: usize,
    smooth_only: bool,
}

fn collect_stage3_samples(
    pairs: &[AlignedImagePair<'_>],
    raw_edit: &RawEditStage,
    spatial: &SpatialStages,
    plan: SamplePlan,
    budget: &ResourceBudget,
) -> ImgResult<Vec<([f32; 3], [f32; 3])>> {
    let mut samples = try_alloc_cap::<([f32; 3], [f32; 3])>(plan.total_cap, budget)?;
    let sample_bytes = (plan.total_cap as u64) * 24;
    let gains = raw_edit.static_gains();
    let vig = spatial.vignette.filter(|v| !v.is_identity());
    let hal = spatial.halation.filter(|h| !h.is_identity());
    for pair in pairs {
        if samples.len() >= plan.total_cap {
            break;
        }
        let w = pair.width as usize;
        let h = pair.height as usize;
        let n = pair.source_linear.len();
        let stride = n.div_ceil(plan.per_pair_cap).max(1);
        let vig_geom = vig.map(|v| VignetteGeom::new(w, h, v.center));
        let s3a_at = |x: usize, y: usize| -> [f32; 3] {
            let sp = pair.source_linear[y * w + x];
            let mut sv = raw_edit.apply_static_rgb([sp[0], sp[1], sp[2]], gains, MAX_LINEAR_SRC);
            if let (Some(ref v), Some(ref g)) = (vig, vig_geom) {
                let vg = v.gain_at_r2(g.r2_at((x as f64) + 0.5, (y as f64) + 0.5));
                sv = [sv[0] * vg, sv[1] * vg, sv[2] * vg];
            }
            sv
        };
        if let Some(ref hl) = hal {
            let stream_budget = sub_budget(budget, sample_bytes)?;
            let mut streamer = HalationStreamer::new(w, h, hl, &stream_budget)?;
            for y in 0..h {
                if samples.len() >= plan.total_cap {
                    break;
                }
                streamer.prepare_row(y, s3a_at);
                let row_start = y * w;
                let rem = row_start % stride;
                let first_x = if rem == 0 { 0 } else { stride - rem };
                for x in (first_x..w).step_by(stride) {
                    if samples.len() >= plan.total_cap {
                        break;
                    }
                    if plan.smooth_only && !is_low_curvature_pixel(pair.source_linear, w, h, x, y) {
                        continue;
                    }
                    let idx = row_start + x;
                    let sp = pair.source_linear[idx];
                    let tp = pair.target[idx];
                    if let Some((_, tl)) = sanitize_fit_pair(
                        [sp[0], sp[1], sp[2]],
                        [tp[0], tp[1], tp[2]],
                        pair.target_color_space,
                    ) {
                        let s3b = streamer.add_glow(x, s3a_at(x, y));
                        samples.push((s3b, tl));
                    }
                }
            }
        } else {
            for idx in (0..n).step_by(stride) {
                if samples.len() >= plan.total_cap {
                    break;
                }
                let (x, y) = (idx % w, idx / w);
                if plan.smooth_only && !is_low_curvature_pixel(pair.source_linear, w, h, x, y) {
                    continue;
                }
                let sp = pair.source_linear[idx];
                let tp = pair.target[idx];
                if let Some((_, tl)) = sanitize_fit_pair(
                    [sp[0], sp[1], sp[2]],
                    [tp[0], tp[1], tp[2]],
                    pair.target_color_space,
                ) {
                    samples.push((s3a_at(x, y), tl));
                }
            }
        }
    }
    Ok(samples)
}

fn refit_stage4_from_samples(
    mut samples: Vec<([f32; 3], [f32; 3])>,
    opts: &LookFitOptions,
    budget: &ResourceBudget,
) -> ImgResult<(ColorGradeStage, CubeLut)> {
    let sample_bytes = (samples.capacity() as u64) * 24;
    let peak = checked_add_bytes(
        sample_bytes,
        fit_look_aux_peak_bytes(opts.lut_size, samples.len()),
        "refit_stage4_peak",
    )?;
    budget.check_alloc_bytes(peak)?;
    for (s, t) in &mut samples {
        let se = encode_rgb(
            [
                s[0].clamp(0.0, 1.0),
                s[1].clamp(0.0, 1.0),
                s[2].clamp(0.0, 1.0),
            ],
            opts.color_space,
        );
        let te = encode_rgb(*t, opts.color_space);
        *s = [
            se[0].clamp(0.0, 1.0),
            se[1].clamp(0.0, 1.0),
            se[2].clamp(0.0, 1.0),
        ];
        *t = [
            te[0].clamp(0.0, 1.0),
            te[1].clamp(0.0, 1.0),
            te[2].clamp(0.0, 1.0),
        ];
    }
    let tone_curve = fit_tone_curve_1d(
        &samples,
        opts.tone_curve_knots,
        opts.color_space,
        opts.identity_weight,
    );
    for (s, _) in &mut samples {
        *s = [
            tone_curve.eval(s[0]),
            tone_curve.eval(s[1]),
            tone_curve.eval(s[2]),
        ];
    }
    let sample_count = samples.len() as u64;
    let (residual_lut, covered_cell_fraction) = fit_residual_lut_3d(&samples, opts, budget)?;
    let color_grade = ColorGradeStage {
        lut_size: opts.lut_size,
        lut_color_space: opts.color_space,
        covered_cell_fraction,
        sample_count,
        tone_curve,
        residual_lut: Some(CreativeLutRef {
            digest: None,
            color_space: opts.color_space,
            interpolation: ClutInterpolation::Tetrahedral,
            strength: 1.0,
        }),
    };
    color_grade.validate()?;
    Ok((color_grade, residual_lut))
}

fn refit_parametric_with_vignette(
    pairs: &[AlignedImagePair<'_>],
    vig: Option<&VignetteStage>,
    target_ceiling: f32,
    plan: SamplePlan,
    budget: &ResourceBudget,
) -> ImgResult<(EditDelta, HighlightCompression)> {
    let mut samples = try_alloc_cap::<([f32; 3], [f32; 3])>(plan.total_cap, budget)?;
    for pair in pairs {
        if samples.len() >= plan.total_cap {
            break;
        }
        let w = pair.width as usize;
        let h = pair.height as usize;
        let n = pair.source_linear.len();
        let stride = n.div_ceil(plan.per_pair_cap).max(1);
        let geom = vig.map(|v| VignetteGeom::new(w, h, v.center));
        for idx in (0..n).step_by(stride) {
            if samples.len() >= plan.total_cap {
                break;
            }
            let (ix, iy) = (idx % w, idx / w);
            if plan.smooth_only && !is_low_curvature_pixel(pair.source_linear, w, h, ix, iy) {
                continue;
            }
            let sp = pair.source_linear[idx];
            let tp = pair.target[idx];
            if let Some((sl, tl)) = sanitize_fit_pair(
                [sp[0], sp[1], sp[2]],
                [tp[0], tp[1], tp[2]],
                pair.target_color_space,
            ) {
                let g = if let (Some(v), Some(ref gm)) = (vig, geom) {
                    v.gain_at_r2(gm.r2_at((ix as f64) + 0.5, (iy as f64) + 0.5))
                } else {
                    1.0
                };
                samples.push((
                    [
                        (sl[0] * g).min(MAX_LINEAR_SRC),
                        (sl[1] * g).min(MAX_LINEAR_SRC),
                        (sl[2] * g).min(MAX_LINEAR_SRC),
                    ],
                    tl,
                ));
            }
        }
    }
    let rem = sub_budget(budget, (samples.capacity() as u64) * 24)?;
    fit_parametric_edit(&samples, target_ceiling, &rem)
}

fn peel_spatial_stages_for_pairs(
    pairs: &[AlignedImagePair<'_>],
    fitted: &mut FittedLook,
    opts: &LookFitOptions,
    per_pair_cap: usize,
    total_cap: usize,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let lut_bytes = (fitted.residual_lut.entries().len() as u64) * 12;
    let est_bytes = checked_mul_bytes(
        pairs.len() as u64,
        core::mem::size_of::<SpatialStages>() as u64,
        "spatial_est_bytes",
    )?;
    let rem_base = sub_budget(budget, lut_bytes)?;
    let mut ests = try_alloc_filled(pairs.len(), SpatialStages::default(), &rem_base)?;
    let work_budget = sub_budget(&rem_base, est_bytes)?;
    let smooth_only = should_filter_low_curvature(pairs, per_pair_cap, opts.min_samples);
    let plan = SamplePlan {
        per_pair_cap,
        total_cap,
        smooth_only,
    };

    // If the scene mixes smooth areas and edges/texture, refit Stage 2/4 on
    // low-curvature pixels so clarity/sharpening are not absorbed into the
    // global tone curve (reverted to all-pixel sampling if neither clarity nor
    // sharpen is detected).
    let mut used_smooth_refit = false;
    if smooth_only {
        if opts.fit_parametric {
            let (ed, hc) = refit_parametric_with_vignette(
                pairs,
                None,
                fitted.raw_edit.target_highlight_ceiling,
                plan,
                &work_budget,
            )?;
            fitted.raw_edit.edit_delta = ed;
            fitted.raw_edit.highlight_compression = hc;
            fitted.raw_edit.validate()?;
        }
        let s2_samples =
            collect_stage3_samples(pairs, &fitted.raw_edit, &fitted.spatial, plan, &work_budget)?;
        let (cg, rlut) = refit_stage4_from_samples(s2_samples, opts, &work_budget)?;
        fitted.color_grade = cg;
        fitted.residual_lut = rlut;
        used_smooth_refit = true;
    }

    // Stage 3a: radial optical vignette (up to 2 alternating passes so global
    // tone-curve slope changes cannot leave residual radial falloff).
    for _ in 0..2 {
        {
            let lut = resolve_stage4_lut(&fitted.color_grade, Some(&fitted.residual_lut))?;
            let s4 = Stage4Eval {
                curve: &fitted.color_grade.tone_curve,
                lut,
            };
            for (pair, slot) in pairs.iter().zip(ests.iter_mut()) {
                slot.vignette = fit_vignette_inner(
                    pair,
                    &fitted.raw_edit,
                    fitted.spatial.vignette,
                    s4,
                    &work_budget,
                )?
                .map(|v| v.0);
            }
        }
        let Some(dv) = (if fitted.spatial.vignette.is_some() && ests.len() == 1 {
            ests[0].vignette
        } else {
            merge_vignette(&ests)
        }) else {
            break;
        };
        let next_v = match fitted.spatial.vignette {
            Some(prev) => compose_vignette(prev, dv),
            None => dv,
        };
        fitted.spatial.vignette = Some(next_v);
        if opts.fit_parametric {
            let (ed, hc) = refit_parametric_with_vignette(
                pairs,
                Some(&next_v),
                fitted.raw_edit.target_highlight_ceiling,
                plan,
                &work_budget,
            )?;
            fitted.raw_edit.edit_delta = ed;
            fitted.raw_edit.highlight_compression = hc;
            fitted.raw_edit.validate()?;
        }
        let s3a_samples =
            collect_stage3_samples(pairs, &fitted.raw_edit, &fitted.spatial, plan, &work_budget)?;
        let (cg, rlut) = refit_stage4_from_samples(s3a_samples, opts, &work_budget)?;
        fitted.color_grade = cg;
        fitted.residual_lut = rlut;
    }

    // Stage 3b: linear highlight bloom & halation (after vignette peel).
    {
        let lut = resolve_stage4_lut(&fitted.color_grade, Some(&fitted.residual_lut))?;
        let s4 = Stage4Eval {
            curve: &fitted.color_grade.tone_curve,
            lut,
        };
        let vig_arg = fitted.spatial.vignette.map(|v| (v, 1.0));
        for (pair, slot) in pairs.iter().zip(ests.iter_mut()) {
            slot.halation =
                fit_halation_inner(pair, &fitted.raw_edit, vig_arg, None, s4, &work_budget)?;
        }
    }
    let hal = merge_halation(&ests);
    if let Some(h) = hal {
        fitted.spatial.halation = Some(h);
        let s3b_samples =
            collect_stage3_samples(pairs, &fitted.raw_edit, &fitted.spatial, plan, &work_budget)?;
        let (cg, rlut) = refit_stage4_from_samples(s3b_samples, opts, &work_budget)?;
        fitted.color_grade = cg;
        fitted.residual_lut = rlut;
    }

    // Stages 5a, 5b & 6: clarity, sharpen, and luminance-keyed film grain.
    let run_detail =
        |fitted: &FittedLook, ests: &mut [SpatialStages]| -> ImgResult<SpatialStages> {
            let lut = resolve_stage4_lut(&fitted.color_grade, Some(&fitted.residual_lut))?;
            let s4 = Stage4Eval {
                curve: &fitted.color_grade.tone_curve,
                lut,
            };
            let ctx = DetailFitCtx {
                raw_edit: &fitted.raw_edit,
                spatial: &fitted.spatial,
                s4,
                grain_seed: opts.grain_seed,
            };
            for (pair, slot) in pairs.iter().zip(ests.iter_mut()) {
                let (cl, sh, gr) = fit_detail_inner(pair, ctx, &work_budget)?;
                slot.clarity = cl;
                slot.sharpen = sh;
                slot.grain = gr;
            }
            Ok(SpatialStages::merge_estimates(ests, opts.grain_seed))
        };
    let mut merged = run_detail(fitted, &mut ests)?;

    // When Stage 5a clarity is active, its dark edge undershoot around bright
    // highlights can mask Stage 3b bloom/halation; refine halation once against
    // the clarity-adjusted prediction (and refresh Stage 4/5/6 if it changes).
    if merged.clarity.is_some() {
        {
            let lut = resolve_stage4_lut(&fitted.color_grade, Some(&fitted.residual_lut))?;
            let s4 = Stage4Eval {
                curve: &fitted.color_grade.tone_curve,
                lut,
            };
            let vig_arg = fitted.spatial.vignette.map(|v| (v, 1.0));
            for (pair, slot) in pairs.iter().zip(ests.iter_mut()) {
                slot.halation = fit_halation_inner(
                    pair,
                    &fitted.raw_edit,
                    vig_arg,
                    merged.clarity,
                    s4,
                    &work_budget,
                )?;
            }
        }
        let hal2 = merge_halation(&ests);
        if hal2 != fitted.spatial.halation {
            fitted.spatial.halation = hal2;
            let s3b_samples = collect_stage3_samples(
                pairs,
                &fitted.raw_edit,
                &fitted.spatial,
                plan,
                &work_budget,
            )?;
            let (cg, rlut) = refit_stage4_from_samples(s3b_samples, opts, &work_budget)?;
            fitted.color_grade = cg;
            fitted.residual_lut = rlut;
            merged = run_detail(fitted, &mut ests)?;
        }
    }
    fitted.spatial.clarity = merged.clarity;
    fitted.spatial.sharpen = merged.sharpen;
    fitted.spatial.grain = merged.grain;
    if used_smooth_refit && fitted.spatial.clarity.is_none() && fitted.spatial.sharpen.is_none() {
        let full_plan = SamplePlan {
            smooth_only: false,
            ..plan
        };
        if opts.fit_parametric {
            let (ed, hc) = refit_parametric_with_vignette(
                pairs,
                fitted.spatial.vignette.as_ref(),
                fitted.raw_edit.target_highlight_ceiling,
                full_plan,
                &work_budget,
            )?;
            fitted.raw_edit.edit_delta = ed;
            fitted.raw_edit.highlight_compression = hc;
            fitted.raw_edit.validate()?;
        }
        let all_samples = collect_stage3_samples(
            pairs,
            &fitted.raw_edit,
            &fitted.spatial,
            full_plan,
            &work_budget,
        )?;
        let (cg, rlut) = refit_stage4_from_samples(all_samples, opts, &work_budget)?;
        fitted.color_grade = cg;
        fitted.residual_lut = rlut;
    }
    fitted.spatial.validate()?;
    Ok(())
}

/// Pre-resolved Stage 2 parametric edit and highlight shoulder produced by
/// [`resolve_style_stage2_rgba_f32`] or [`resolve_style_stage2_from_headroom`]
/// so zero-readback backends (e.g. `libimg-wgpu`) match
/// [`apply_style_stages_rgba_f32`] across all [`AdaptiveApplyMode`]s.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResolvedStyleStage2 {
    /// Effective Stage 2 adaptation mode.
    pub mode: AdaptiveApplyMode,
    /// Adaptive exposure offset in stops applied on top of `raw_edit.edit_delta`.
    pub adaptive_ev_offset: f32,
    /// Resolved parametric [`EditDelta`].
    pub edit_delta: EditDelta,
    /// Resolved smooth `C1` [`HighlightCompression`] shoulder.
    pub highlight_compression: HighlightCompression,
    /// Measured input linear sRGB [`HeadroomStats`].
    pub source_headroom: HeadroomStats,
}

/// Compute the combined linear sRGB exposure × luminance-preserving white-balance
/// gains `[r, g, b]` used by Stage 2 for `delta`.
#[inline]
pub fn edit_delta_linear_gains(delta: &EditDelta) -> [f32; 3] {
    let ev = delta.ev_delta.exp2();
    let wb = wb_gains(delta.wb_temp_delta, delta.wb_tint_delta);
    [wb[0] * ev, wb[1] * ev, wb[2] * ev]
}

/// Resolve Stage 2 (`edit_delta` + `highlight_compression`) from pre-measured
/// source and (for non-[`AdaptiveApplyMode::Static`] modes) post-`edit_delta`
/// [`HeadroomStats`].
pub fn resolve_style_stage2_from_headroom(
    raw_edit: &RawEditStage,
    source_headroom: &HeadroomStats,
    post_edit_headroom: Option<&HeadroomStats>,
    mode: AdaptiveApplyMode,
    opts: &StyleApplyOptions,
) -> ImgResult<ResolvedStyleStage2> {
    raw_edit.validate()?;
    source_headroom.validate()?;
    opts.validate()?;
    let (edit_delta, adaptive_ev_offset) =
        resolve_adaptive_delta(raw_edit, source_headroom, mode, opts);
    let highlight_compression = if mode == AdaptiveApplyMode::Static {
        raw_edit.highlight_compression
    } else {
        let post_h = post_edit_headroom.ok_or_else(|| {
            ImgError::malformed(
                "adaptive Stage 2 resolution requires post-edit HeadroomStats",
                None,
            )
        })?;
        post_h.validate()?;
        resolve_adaptive_compression(raw_edit, post_h.peak_p999, post_h.peak_max, mode, opts)
    };
    Ok(ResolvedStyleStage2 {
        mode,
        adaptive_ev_offset,
        edit_delta,
        highlight_compression,
        source_headroom: *source_headroom,
    })
}

/// Resolve Stage 2 (`edit_delta` + `highlight_compression`) for a linear sRGB
/// `RGBA_F32` image without mutating or copying `rgba`, matching
/// [`apply_style_stages_rgba_f32`] identically.
pub fn resolve_style_stage2_rgba_f32(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    raw_edit: &RawEditStage,
    default_mode: AdaptiveApplyMode,
    opts: &StyleApplyOptions,
    budget: &ResourceBudget,
) -> ImgResult<ResolvedStyleStage2> {
    budget.validate()?;
    raw_edit.validate()?;
    opts.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let n = check_rgba_slice(width, height, rgba.len(), "resolve_style_stage2")?;
    let mode = opts.mode.unwrap_or(default_mode);
    let clip_t = opts.clip_threshold;
    let source_headroom = measure_headroom_rgba_f32(width, height, rgba, clip_t, budget)?;
    let (edit_delta, adaptive_ev_offset) =
        resolve_adaptive_delta(raw_edit, &source_headroom, mode, opts);
    let highlight_compression = if mode == AdaptiveApplyMode::Static {
        raw_edit.highlight_compression
    } else {
        let gains = edit_delta_linear_gains(&edit_delta);
        let post_h = measure_headroom_iter(
            n,
            rgba.iter().map(|px| {
                let src = [
                    sanitize_nonneg_f32(px[0]).min(MAX_APPLY_LINEAR),
                    sanitize_nonneg_f32(px[1]).min(MAX_APPLY_LINEAR),
                    sanitize_nonneg_f32(px[2]).min(MAX_APPLY_LINEAR),
                ];
                apply_delta_pixel(src, gains, &edit_delta)
            }),
            clip_t,
            budget,
        )?;
        resolve_adaptive_compression(raw_edit, post_h.peak_p999, post_h.peak_max, mode, opts)
    };
    Ok(ResolvedStyleStage2 {
        mode,
        adaptive_ev_offset,
        edit_delta,
        highlight_compression,
        source_headroom,
    })
}

#[cfg(test)]
mod tests {
    use super::{GRAIN_BLOCK_SIZE, grain_block_stats_for_size, invert_grain_size};

    #[test]
    fn invert_grain_size_pairs_unit_size_with_white_variance_factor() {
        let white_vf = 1.0 - 1.0 / ((GRAIN_BLOCK_SIZE * GRAIN_BLOCK_SIZE) as f64);
        let (vf_lo, r_lo) = grain_block_stats_for_size(1.0);
        assert!(r_lo > 0.18 && vf_lo < white_vf);
        for rho in [f64::NAN, -0.1, 0.0, 0.18, 0.5 * (0.18 + r_lo), r_lo] {
            assert_eq!(invert_grain_size(rho), (1.0, white_vf));
        }
        let (sz, vf) = invert_grain_size(0.5);
        assert!(sz > 1.0 && vf < white_vf);
    }
}
