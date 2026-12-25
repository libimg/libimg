use libimg_core::{ImgError, ImgResult, SampleType};

/// Validate channel swizzle indices (`0..4`).
pub fn validate_swizzle(order: [u8; 4]) -> ImgResult<()> {
    for &idx in &order {
        if idx >= 4 {
            return Err(ImgError::malformed_bounds(
                "swizzle index must be in 0..4",
                None,
                3,
                u64::from(idx),
            ));
        }
    }
    Ok(())
}

/// Validate dither quantization levels (`>= 2`).
pub fn validate_dither(levels: u16) -> ImgResult<()> {
    if levels < 2 {
        return Err(ImgError::malformed("dither levels must be >= 2", None));
    }
    Ok(())
}

/// Clean-room degree-7 Remez minimax polynomial coefficients (ascending powers of `t`) for
/// `t^0.8 / 1.055^2.4` on `t = sqrt(x + 0.055)`, `x in [0.04045, 1.0]`, so
/// `((x + 0.055) / 1.055)^2.4 ≈ u * u * P(sqrt(u))` with max abs error `< 6e-7` in `f32`.
const S2L_POLY: [f32; 8] = [
    2.522_545_3e-2,
    1.250_356_8,
    -1.077_798_2,
    1.645_711_1,
    -1.852_807_3,
    1.353_664_5,
    -5.691_079e-1,
    1.041_707_7e-1,
];

/// Clean-room degree-7 Remez minimax polynomial coefficients (ascending powers of `t`) for
/// `1.055 * t^(5/3) - 0.055` on `t = sqrt(sqrt(x))`, `x in [0.0031308, 1.0]`, with max abs
/// error `< 6e-7` in `f32`.
const L2S_POLY: [f32; 8] = [
    -5.844_659e-2,
    1.235_758_7e-1,
    1.461_525_9,
    -1.155_896_4,
    1.209_151_7,
    -8.984_146e-1,
    3.947_142_4e-1,
    -7.621_052e-2,
];

#[inline]
fn horner8(t: f32, c: &[f32; 8]) -> f32 {
    let mut acc = c[7];
    acc = acc * t + c[6];
    acc = acc * t + c[5];
    acc = acc * t + c[4];
    acc = acc * t + c[3];
    acc = acc * t + c[2];
    acc = acc * t + c[1];
    acc * t + c[0]
}

/// IEC 61966-2-1 sRGB EOTF (sRGB -> linear) for a single channel.
///
/// Uses a `powf`-free minimax polynomial on `(0.04045, 1.0]` (max abs error `< 1e-6` vs exact
/// `powf`), maps non-finite and `<= 0.0` inputs to `+0.0`, and falls back to exact `powf` for
/// finite HDR inputs `> 1.0`.
#[inline]
pub fn srgb_to_linear_channel(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    if x <= 0.04045 {
        x * (1.0 / 12.92)
    } else if x <= 1.0 {
        let u = x + 0.055;
        let t = u.sqrt();
        (u * u * horner8(t, &S2L_POLY)).min(1.0)
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 inverse sRGB EOTF (linear -> sRGB) for a single channel.
///
/// Uses a `powf`-free minimax polynomial on `(0.0031308, 1.0]` (max abs error `< 1e-6` vs exact
/// `powf`), maps non-finite and `<= 0.0` inputs to `+0.0`, and falls back to exact `powf` for
/// finite HDR inputs `> 1.0`.
#[inline]
pub fn linear_to_srgb_channel(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    if x <= 0.003_130_8 {
        x * 12.92
    } else if x <= 1.0 {
        let t = x.sqrt().sqrt();
        horner8(t, &L2S_POLY).min(1.0)
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Convert RGB from sRGB to linear light, preserving alpha.
#[inline]
pub fn eval_srgb_to_linear(px: [f32; 4]) -> [f32; 4] {
    [
        srgb_to_linear_channel(px[0]),
        srgb_to_linear_channel(px[1]),
        srgb_to_linear_channel(px[2]),
        px[3],
    ]
}

/// Convert RGB from linear light to sRGB, preserving alpha.
#[inline]
pub fn eval_linear_to_srgb(px: [f32; 4]) -> [f32; 4] {
    [
        linear_to_srgb_channel(px[0]),
        linear_to_srgb_channel(px[1]),
        linear_to_srgb_channel(px[2]),
        px[3],
    ]
}

/// Convert an RGBA `f32` span from sRGB to linear light in place, preserving alpha verbatim.
#[inline]
pub fn srgb_to_linear_span_inplace(pixels: &mut [[f32; 4]]) {
    for px in pixels.iter_mut() {
        *px = eval_srgb_to_linear(*px);
    }
}

/// Convert an RGBA `f32` span from linear light to sRGB in place, preserving alpha verbatim.
#[inline]
pub fn linear_to_srgb_span_inplace(pixels: &mut [[f32; 4]]) {
    for px in pixels.iter_mut() {
        *px = eval_linear_to_srgb(*px);
    }
}

/// Compute Rec.709 relative luminance `Y = 0.2126 R + 0.7152 G + 0.0722 B` across RGB, preserving alpha.
#[inline]
pub fn eval_rgb_to_luma(px: [f32; 4]) -> [f32; 4] {
    let y = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
    [y, y, y, px[3]]
}

/// Premultiply RGB by alpha.
#[inline]
pub fn eval_premul(px: [f32; 4]) -> [f32; 4] {
    let a = px[3];
    [px[0] * a, px[1] * a, px[2] * a, a]
}

/// Unpremultiply RGB by alpha, yielding `0.0` RGB when `alpha <= 1e-7` or non-finite (no `NaN`).
#[inline]
pub fn eval_unpremul(px: [f32; 4]) -> [f32; 4] {
    let a = px[3];
    if a.is_finite() && a > 1e-7 {
        let inv = 1.0 / a;
        [px[0] * inv, px[1] * inv, px[2] * inv, a]
    } else {
        [0.0, 0.0, 0.0, if a.is_finite() { a } else { 0.0 }]
    }
}

/// Permute RGBA channels according to `order`.
#[inline]
pub fn eval_swizzle(order: [u8; 4], px: [f32; 4]) -> [f32; 4] {
    [
        px[order[0] as usize],
        px[order[1] as usize],
        px[order[2] as usize],
        px[order[3] as usize],
    ]
}

/// Quantize/convert sample representation precision cleanly in normalized `[0.0, 1.0]` space.
#[inline]
pub fn eval_depth_convert(from: SampleType, to: SampleType, px: [f32; 4]) -> [f32; 4] {
    if from == to {
        return px;
    }
    match to {
        SampleType::U8 => {
            let mut out = [0.0f32; 4];
            for c in 0..4 {
                out[c] = (px[c].clamp(0.0, 1.0) * 255.0).round() / 255.0;
            }
            out
        }
        SampleType::U16 => {
            let mut out = [0.0f32; 4];
            for c in 0..4 {
                out[c] = (px[c].clamp(0.0, 1.0) * 65535.0).round() / 65535.0;
            }
            out
        }
        SampleType::F16 | SampleType::F32 => px,
    }
}

/// Deterministic spatial hash dither over `levels` quantization steps (`levels < 2` is a no-op).
#[inline]
pub fn eval_dither(x: u32, y: u32, levels: u16, seed: u64, px: [f32; 4]) -> [f32; 4] {
    if levels < 2 {
        return px;
    }
    let scale = f32::from(levels - 1);
    let inv_scale = 1.0 / scale;
    let mut h = seed
        ^ (u64::from(x).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (u64::from(y).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    let u = ((h & 0xFFFF) as f32) / 65535.0 - 0.5;
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let rounded = (px[c].clamp(0.0, 1.0) * scale + u).round();
        out[c] = crate::point::clamp_f32(rounded, 0.0, scale) * inv_scale;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_linear_roundtrip_and_non_finite_safety() {
        for i in 0..=20 {
            let v = (i as f32) / 20.0;
            let px = [v, v * 0.5, 1.0 - v, 0.6];
            let lin = eval_srgb_to_linear(px);
            let back = eval_linear_to_srgb(lin);
            for c in 0..3 {
                assert!(
                    (px[c] - back[c]).abs() < 1e-5,
                    "sRGB roundtrip mismatch at {v}: {} vs {}",
                    px[c],
                    back[c]
                );
            }
            assert_eq!(back[3], 0.6);
        }
        assert_eq!(
            eval_srgb_to_linear([f32::NAN, -0.5, f32::INFINITY, 1.0]),
            [0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            eval_linear_to_srgb([f32::NAN, -0.5, f32::NEG_INFINITY, 0.25]),
            [0.0, 0.0, 0.0, 0.25]
        );
    }

    #[test]
    fn premul_unpremul_zero_alpha_yields_zero_no_nan() {
        let zero_a = eval_unpremul([0.5, 0.25, 1.0, 0.0]);
        assert_eq!(zero_a, [0.0, 0.0, 0.0, 0.0]);
        assert!(zero_a.iter().all(|v| v.is_finite()));

        let neg_zero = eval_unpremul([0.5, 0.25, 1.0, -0.0]);
        assert!(neg_zero[..3].iter().all(|&v| v == 0.0));
        assert!(neg_zero.iter().all(|v| v.is_finite()));

        let nan_a = eval_unpremul([0.5, 0.25, 1.0, f32::NAN]);
        assert_eq!(nan_a, [0.0, 0.0, 0.0, 0.0]);

        let p = eval_premul([0.8, 0.4, 0.2, 0.5]);
        assert_eq!(p, [0.4, 0.2, 0.1, 0.5]);
        let u = eval_unpremul(p);
        assert!((u[0] - 0.8).abs() < 1e-6);
        assert!((u[1] - 0.4).abs() < 1e-6);
        assert!((u[2] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn luma_swizzle_depth_and_dither() {
        let luma = eval_rgb_to_luma([1.0, 0.0, 0.0, 0.7]);
        assert!((luma[0] - 0.2126).abs() < 1e-6);
        assert_eq!(luma[3], 0.7);

        assert_eq!(
            eval_swizzle([2, 1, 0, 3], [0.1, 0.2, 0.3, 0.4]),
            [0.3, 0.2, 0.1, 0.4]
        );
        assert!(validate_swizzle([0, 1, 2, 4]).is_err());

        let q8 = eval_depth_convert(SampleType::F32, SampleType::U8, [0.5, 1.5, -0.5, 1.0]);
        assert!((q8[0] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(q8[1], 1.0);
        assert_eq!(q8[2], 0.0);

        let d1 = eval_dither(3, 5, 256, 42, [0.5; 4]);
        let d2 = eval_dither(3, 5, 256, 42, [0.5; 4]);
        assert_eq!(d1, d2);
        assert!(d1.iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert_eq!(eval_dither(0, 0, 0, 1, [0.5; 4]), [0.5; 4]);
        assert_eq!(eval_dither(0, 0, 1, 1, [0.5; 4]), [0.5; 4]);
        assert!(validate_dither(1).is_err());
    }
}
