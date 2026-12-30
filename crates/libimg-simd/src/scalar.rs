//! Portable `#![forbid(unsafe_code)]` scalar reference implementations of every `libimg-simd`
//! kernel, used as fallback on non-SIMD hosts, for sub-vector tail lanes, and as the
//! differential parity oracle in unit tests.

#![forbid(unsafe_code)]

use crate::{
    Av1CdefParams, Av1InvTxParams, Av1LpfParams, Av1SmoothMode, Av1Tx1d, Av1Yuv8Params,
    JxlEpfRowParams, JxlXybParams, SimdBorder,
};

/// Reciprocal `1.0 / 255.0` in IEEE-754 `f32` (`0.0 * INV_255 == 0.0`, `255.0 * INV_255 == 1.0`).
pub(crate) const INV_255: f32 = 1.0 / 255.0;

/// IEC 61966-2-1 sRGB EOTF linear-segment knee and reciprocal slope.
pub(crate) const SRGB_TO_LINEAR_KNEE: f32 = 0.04045;
pub(crate) const LINEAR_TO_SRGB_KNEE: f32 = 0.003_130_8;
pub(crate) const SRGB_SLOPE: f32 = 12.92;
pub(crate) const INV_SRGB_SLOPE: f32 = 1.0 / 12.92;
pub(crate) const SRGB_OFFSET: f32 = 0.055;

/// Clean-room degree-7 Remez minimax polynomial coefficients (ascending powers of `t`) for
/// `t^0.8 / 1.055^2.4` on `t = sqrt(x + 0.055)`, `x in [0.04045, 1.0]`, so
/// `((x + 0.055) / 1.055)^2.4 ≈ u * u * P(sqrt(u))` with max abs error `< 6e-7` in `f32`.
pub(crate) const S2L_POLY: [f32; 8] = [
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
pub(crate) const L2S_POLY: [f32; 8] = [
    -5.844_659e-2,
    1.235_758_7e-1,
    1.461_525_9,
    -1.155_896_4,
    1.209_151_7,
    -8.984_146e-1,
    3.947_142_4e-1,
    -7.621_052e-2,
];

/// Quantize a single normalized `f32` sample to `u8` with `[0.0, 1.0]` clamping,
/// `NaN -> 0`, and ties-away-from-zero rounding (`f32::round`).
#[inline]
pub(crate) fn quantize_unorm8(v: f32) -> u8 {
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= 1.0 {
        255
    } else {
        (v * 255.0).round() as u8
    }
}

/// Convert packed RGBA `u8` pixels (`4 * n` bytes) into normalized `[0.0, 1.0]` RGBA `f32` pixels,
/// where `n = dst.len().min(src.len() / 4)`.
#[inline]
pub fn rgba_u8_to_f32(src: &[u8], dst: &mut [[f32; 4]]) {
    let n = dst.len().min(src.len() / 4);
    for (chunk, out) in src[..n * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst[..n].iter_mut())
    {
        *out = [
            f32::from(chunk[0]) * INV_255,
            f32::from(chunk[1]) * INV_255,
            f32::from(chunk[2]) * INV_255,
            f32::from(chunk[3]) * INV_255,
        ];
    }
}

/// Expand packed RGB `u8` pixels (`3 * n` bytes) into normalized `[0.0, 1.0]` RGBA `f32` pixels
/// with opaque alpha `1.0`, where `n = dst.len().min(src.len() / 3)`.
#[inline]
pub fn rgb_u8_to_rgba_f32(src: &[u8], dst: &mut [[f32; 4]]) {
    let n = dst.len().min(src.len() / 3);
    for (chunk, out) in src[..n * 3]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst[..n].iter_mut())
    {
        *out = [
            f32::from(chunk[0]) * INV_255,
            f32::from(chunk[1]) * INV_255,
            f32::from(chunk[2]) * INV_255,
            1.0,
        ];
    }
}

/// Quantize normalized RGBA `f32` pixels into packed RGBA `u8` bytes (`4 * n` bytes),
/// clamping to `[0.0, 1.0]` (with `NaN -> 0`) and rounding ties away from zero,
/// where `n = src.len().min(dst.len() / 4)`.
#[inline]
pub fn rgba_f32_to_u8(src: &[[f32; 4]], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 4);
    for (px, out) in src[..n].iter().zip(dst[..n * 4].as_chunks_mut::<4>().0) {
        out[0] = quantize_unorm8(px[0]);
        out[1] = quantize_unorm8(px[1]);
        out[2] = quantize_unorm8(px[2]);
        out[3] = quantize_unorm8(px[3]);
    }
}

/// Quantize normalized RGBA `f32` pixels into packed RGB `u8` bytes (`3 * n` bytes, dropping alpha),
/// clamping to `[0.0, 1.0]` (with `NaN -> 0`) and rounding ties away from zero,
/// where `n = src.len().min(dst.len() / 3)`.
#[inline]
pub fn rgba_f32_to_rgb_u8(src: &[[f32; 4]], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 3);
    for (px, out) in src[..n].iter().zip(dst[..n * 3].as_chunks_mut::<3>().0) {
        out[0] = quantize_unorm8(px[0]);
        out[1] = quantize_unorm8(px[1]);
        out[2] = quantize_unorm8(px[2]);
    }
}

/// Apply per-channel gain and bias `p[c] = p[c] * gain[c] + bias[c]` in place.
#[inline]
pub fn gain_bias_rgba_f32(pixels: &mut [[f32; 4]], gain: [f32; 4], bias: [f32; 4]) {
    for px in pixels.iter_mut() {
        px[0] = px[0] * gain[0] + bias[0];
        px[1] = px[1] * gain[1] + bias[1];
        px[2] = px[2] * gain[2] + bias[2];
        px[3] = px[3] * gain[3] + bias[3];
    }
}

/// Apply a row-major `3x3` color matrix to RGB channels in place, preserving alpha bit-identically.
#[inline]
pub fn color_matrix_3x3_rgba_f32(pixels: &mut [[f32; 4]], matrix: [[f32; 3]; 3]) {
    let [r0, r1, r2] = matrix;
    for px in pixels.iter_mut() {
        let [r, g, b, a] = *px;
        let nr = r * r0[0] + g * r0[1] + b * r0[2];
        let ng = r * r1[0] + g * r1[1] + b * r1[2];
        let nb = r * r2[0] + g * r2[1] + b * r2[2];
        *px = [nr, ng, nb, a];
    }
}

/// Apply a row-major `4x4` affine transform `out = matrix * px + bias` in place.
#[inline]
pub fn affine_4x4_rgba_f32(pixels: &mut [[f32; 4]], matrix: [[f32; 4]; 4], bias: [f32; 4]) {
    for px in pixels.iter_mut() {
        let [r, g, b, a] = *px;
        let mut out = [0.0f32; 4];
        for row in 0..4 {
            let m = matrix[row];
            out[row] = bias[row] + r * m[0] + g * m[1] + b * m[2] + a * m[3];
        }
        *px = out;
    }
}

/// Blend `src` into `dst` controlled by per-pixel coverage `alpha` over
/// `n = dst.len().min(src.len()).min(alpha.len())` pixels, preserving exact endpoints:
/// - `alpha[i] <= 0.0` (or `NaN`): `dst[i]` is unchanged bit-for-bit (even if `src[i]` is `NaN`/`Inf`).
/// - `alpha[i] >= 1.0`: `dst[i] = src[i]` bit-for-bit (even if `dst[i]` is `NaN`/`Inf`).
/// - `0.0 < alpha[i] < 1.0`: `dst[i][c] = dst[i][c] + alpha[i] * (src[i][c] - dst[i][c])`.
#[inline]
pub fn masked_lerp_rgba_f32(dst: &mut [[f32; 4]], src: &[[f32; 4]], alpha: &[f32]) {
    let n = dst.len().min(src.len()).min(alpha.len());
    for i in 0..n {
        let a = alpha[i];
        if a.is_nan() || a <= 0.0 {
            continue;
        }
        if a >= 1.0 {
            dst[i] = src[i];
        } else {
            let d = dst[i];
            let s = src[i];
            dst[i] = [
                d[0] + a * (s[0] - d[0]),
                d[1] + a * (s[1] - d[1]),
                d[2] + a * (s[2] - d[2]),
                d[3] + a * (s[3] - d[3]),
            ];
        }
    }
}

/// Convert `n = src.len().min(dst.len())` alpha `u8` samples into normalized `[0.0, 1.0]` `f32`
/// values in `dst[..n]` and return `(all_zero, all_max)`.
///
/// For `n == 0`, returns `(true, true)`.
#[inline]
pub fn alpha_u8_to_f32_scan(src: &[u8], dst: &mut [f32]) -> (bool, bool) {
    let n = src.len().min(dst.len());
    let mut or_acc = 0u8;
    let mut and_acc = u8::MAX;
    for (&a, out) in src[..n].iter().zip(dst[..n].iter_mut()) {
        or_acc |= a;
        and_acc &= a;
        *out = f32::from(a) * INV_255;
    }
    (or_acc == 0, and_acc == u8::MAX)
}

/// Apply clamped-border 1D horizontal convolution with `kernel` (centered at `kernel.len() / 2`)
/// across `n = src_row.len().min(dst_row.len())` RGBA `f32` pixels.
///
/// Out-of-bounds horizontal taps clamp to `[0, src_row.len() - 1]`. An empty `kernel` writes zeros.
#[inline]
pub fn convolve_h_rgba_f32(src_row: &[[f32; 4]], dst_row: &mut [[f32; 4]], kernel: &[f32]) {
    let n = src_row.len().min(dst_row.len());
    if n == 0 {
        return;
    }
    if kernel.is_empty() {
        dst_row[..n].fill([0.0; 4]);
        return;
    }
    let radius = (kernel.len() / 2) as isize;
    let max_x = (src_row.len() - 1) as isize;
    for (x, out) in dst_row[..n].iter_mut().enumerate() {
        let mut acc = [0.0f32; 4];
        let xi = x as isize;
        for (ki, &w) in kernel.iter().enumerate() {
            let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
            let px = src_row[sx];
            acc[0] += px[0] * w;
            acc[1] += px[1] * w;
            acc[2] += px[2] * w;
            acc[3] += px[3] * w;
        }
        *out = acc;
    }
}

/// Combine `taps = src_rows.len().min(kernel.len())` horizontal RGBA `f32` rows weighted by
/// `kernel[..taps]` into `dst_row[..n]`, where `n` is the minimum of `dst_row.len()` and each
/// participating source row's length. An empty `kernel` or `src_rows` writes zeros to `dst_row`.
#[inline]
pub fn convolve_v_row_rgba_f32(src_rows: &[&[[f32; 4]]], dst_row: &mut [[f32; 4]], kernel: &[f32]) {
    let taps = src_rows.len().min(kernel.len());
    if dst_row.is_empty() {
        return;
    }
    if taps == 0 {
        dst_row.fill([0.0; 4]);
        return;
    }
    let mut n = dst_row.len();
    for row in &src_rows[..taps] {
        n = n.min(row.len());
    }
    for (x, out) in dst_row[..n].iter_mut().enumerate() {
        let mut acc = [0.0f32; 4];
        for k in 0..taps {
            let w = kernel[k];
            let px = src_rows[k][x];
            acc[0] += px[0] * w;
            acc[1] += px[1] * w;
            acc[2] += px[2] * w;
            acc[3] += px[3] * w;
        }
        *out = acc;
    }
}

/// Returns `true` when `kernel` has odd length `>= 3` and every tap is finite, non-zero (for
/// outer symmetric pairs), and bit-exact symmetric around its center. Requiring `kernel[i] != 0.0`
/// avoids collapsing `0.0 * (+Inf) + 0.0 * (-Inf)` differently on extreme inputs while keeping
/// every positive Gaussian and box-blur kernel on the folded fast path.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[inline]
pub(crate) fn is_symmetric_odd(kernel: &[f32]) -> bool {
    let len = kernel.len();
    if len < 3 || (len & 1) == 0 {
        return false;
    }
    let half = len / 2;
    if !kernel[half].is_finite() {
        return false;
    }
    let mut i = 0usize;
    while i < half {
        let a = kernel[i];
        let b = kernel[len - 1 - i];
        if !a.is_finite() || a == 0.0 || a.to_bits() != b.to_bits() {
            return false;
        }
        i += 1;
    }
    true
}

/// Map signed coordinate `i` into `0..len` according to [`SimdBorder`].
#[inline]
pub(crate) fn resolve_border_coord(i: isize, len: usize, border: SimdBorder) -> Option<usize> {
    if len == 0 {
        return None;
    }
    if i >= 0 && (i as usize) < len {
        return Some(i as usize);
    }
    match border {
        SimdBorder::Zero => None,
        SimdBorder::Clamp => Some(if i < 0 { 0 } else { len - 1 }),
        SimdBorder::Reflect => {
            if len == 1 {
                return Some(0);
            }
            let p = (len - 1) as i128;
            let two_p = 2 * p;
            let mut idx = (i as i128).rem_euclid(two_p);
            if idx >= len as i128 {
                idx = two_p - idx;
            }
            Some(idx as usize)
        }
    }
}

#[inline]
pub(crate) fn convolve_h_border_range(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    kernel: &[f32],
    border: SimdBorder,
    start: usize,
    end: usize,
) {
    let src_len = src_row.len();
    let radius = (kernel.len() / 2) as isize;
    for (off, out) in dst_row[start..end].iter_mut().enumerate() {
        let xi = (start + off) as isize;
        let mut acc = [0.0f32; 4];
        for (ki, &w) in kernel.iter().enumerate() {
            if let Some(sx) = resolve_border_coord(xi + (ki as isize) - radius, src_len, border) {
                let px = src_row[sx];
                acc[0] += px[0] * w;
                acc[1] += px[1] * w;
                acc[2] += px[2] * w;
                acc[3] += px[3] * w;
            }
        }
        *out = acc;
    }
}

/// Shared helper executing a SIMD clamped-border horizontal pass for the interior and fixing only
/// the `0..left` and `interior_end..n` edge pixels for non-clamped [`SimdBorder`] modes.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
#[inline]
pub(crate) fn convolve_h_border_with_clamped<F>(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    kernel: &[f32],
    border: SimdBorder,
    clamped_fn: F,
) where
    F: FnOnce(&[[f32; 4]], &mut [[f32; 4]], &[f32]),
{
    if border == SimdBorder::Clamp {
        clamped_fn(src_row, dst_row, kernel);
        return;
    }
    let src_len = src_row.len();
    let n = src_len.min(dst_row.len());
    if n == 0 {
        return;
    }
    let klen = kernel.len();
    if klen == 0 {
        dst_row[..n].fill([0.0; 4]);
        return;
    }
    let left = klen / 2;
    let right = klen - 1 - left;
    if src_len < klen || n <= left {
        convolve_h_border_range(src_row, dst_row, kernel, border, 0, n);
        return;
    }
    let interior_end = n.min(src_len - right);
    clamped_fn(src_row, dst_row, kernel);
    convolve_h_border_range(src_row, dst_row, kernel, border, 0, left);
    convolve_h_border_range(src_row, dst_row, kernel, border, interior_end, n);
}

/// Apply border-aware 1D horizontal convolution with `kernel` (centered at `kernel.len() / 2`)
/// across `n = src_row.len().min(dst_row.len())` RGBA `f32` pixels.
///
/// An empty `kernel` writes zeros to `dst_row[..n]`.
#[inline]
pub fn convolve_h_border_rgba_f32(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    kernel: &[f32],
    border: SimdBorder,
) {
    if border == SimdBorder::Clamp {
        convolve_h_rgba_f32(src_row, dst_row, kernel);
        return;
    }
    let n = src_row.len().min(dst_row.len());
    if n == 0 {
        return;
    }
    if kernel.is_empty() {
        dst_row[..n].fill([0.0; 4]);
        return;
    }
    convolve_h_border_range(src_row, dst_row, kernel, border, 0, n);
}

/// Horizontally resample an RGBA `f32` row using a precomputed fixed-stride tap table.
///
/// Any tap index `>= src_row.len()` (such as [`crate::ZERO_TAP_INDEX`]) contributes `[0.0; 4]`
/// without reading `src_row`. If `taps_per_pixel == 0`, fills `dst_row` with zeros.
#[inline]
pub fn resample_h_rgba_f32(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    tap_indices: &[u32],
    tap_weights: &[f32],
    taps_per_pixel: usize,
) {
    if dst_row.is_empty() {
        return;
    }
    if taps_per_pixel == 0 {
        dst_row.fill([0.0; 4]);
        return;
    }
    let n = dst_row
        .len()
        .min(tap_indices.len() / taps_per_pixel)
        .min(tap_weights.len() / taps_per_pixel);
    if n == 0 {
        return;
    }
    let src_len = src_row.len();
    if src_len == 0 {
        dst_row[..n].fill([0.0; 4]);
        return;
    }
    for (x, out) in dst_row[..n].iter_mut().enumerate() {
        let base = x * taps_per_pixel;
        let mut acc = [0.0f32; 4];
        for k in 0..taps_per_pixel {
            let idx = tap_indices[base + k] as usize;
            if idx < src_len {
                let w = tap_weights[base + k];
                let px = src_row[idx];
                acc[0] += px[0] * w;
                acc[1] += px[1] * w;
                acc[2] += px[2] * w;
                acc[3] += px[3] * w;
            }
        }
        *out = acc;
    }
}

/// Vertically combine `taps = src_rows.len().min(weights.len())` RGBA `f32` rows weighted by
/// `weights[..taps]` into `dst_row[..n]`, where `n` is the minimum of `dst_row.len()` and each
/// participating source row's length. If `taps == 0`, fills `dst_row` with zeros.
#[inline]
pub fn resample_v_row_rgba_f32(
    src_rows: &[&[[f32; 4]]],
    dst_row: &mut [[f32; 4]],
    weights: &[f32],
) {
    convolve_v_row_rgba_f32(src_rows, dst_row, weights);
}

#[inline]
fn srgb_to_linear_channel_exact(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_channel_exact(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Exact IEC 61966-2-1 sRGB-to-linear reference conversion in place, preserving alpha (`[3]`)
/// bit-identically and mapping non-finite or `<= 0.0` RGB lanes to `+0.0`.
#[inline]
pub fn srgb_to_linear_rgba_f32(pixels: &mut [[f32; 4]]) {
    for px in pixels.iter_mut() {
        px[0] = srgb_to_linear_channel_exact(px[0]);
        px[1] = srgb_to_linear_channel_exact(px[1]);
        px[2] = srgb_to_linear_channel_exact(px[2]);
    }
}

/// Exact IEC 61966-2-1 linear-to-sRGB reference conversion in place, preserving alpha (`[3]`)
/// bit-identically and mapping non-finite or `<= 0.0` RGB lanes to `+0.0`.
#[inline]
pub fn linear_to_srgb_rgba_f32(pixels: &mut [[f32; 4]]) {
    for px in pixels.iter_mut() {
        px[0] = linear_to_srgb_channel_exact(px[0]);
        px[1] = linear_to_srgb_channel_exact(px[1]);
        px[2] = linear_to_srgb_channel_exact(px[2]);
    }
}

/// Scalar reference for [`crate::bayer_unpack_12be_u16`].
#[inline]
pub fn bayer_unpack_12be_u16(src: &[u8], dst: &mut [u16]) {
    let max_src_px = (src.len() / 3) * 2 + usize::from(src.len() % 3 >= 2);
    let n = dst.len().min(max_src_px);
    let dst = &mut dst[..n];
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let bytes8 = dst8.len() * 12;
    let (src12, _) = src[..bytes8].as_chunks::<12>();
    for (b, out) in src12.iter().zip(dst8.iter_mut()) {
        let hi = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let lo = u64::from_be_bytes([b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11]]);
        *out = [
            (hi >> 52) as u16,
            ((hi >> 40) & 0x0FFF) as u16,
            ((hi >> 28) & 0x0FFF) as u16,
            ((hi >> 16) & 0x0FFF) as u16,
            ((lo >> 36) & 0x0FFF) as u16,
            ((lo >> 24) & 0x0FFF) as u16,
            ((lo >> 12) & 0x0FFF) as u16,
            (lo & 0x0FFF) as u16,
        ];
    }
    let src_rem = &src[bytes8..];
    let (dst2, dst_tail) = dst_rem.as_chunks_mut::<2>();
    let bytes2 = dst2.len() * 3;
    let (src3, _) = src_rem[..bytes2].as_chunks::<3>();
    for (b, out) in src3.iter().zip(dst2.iter_mut()) {
        let b0 = u16::from(b[0]);
        let b1 = u16::from(b[1]);
        let b2 = u16::from(b[2]);
        *out = [(b0 << 4) | (b1 >> 4), ((b1 & 0x0F) << 8) | b2];
    }
    if let Some(last) = dst_tail.first_mut() {
        let b0 = u16::from(src_rem[bytes2]);
        let b1 = u16::from(src_rem[bytes2 + 1]);
        *last = (b0 << 4) | (b1 >> 4);
    }
}

#[inline]
fn eval_arw2_tone_curve(val11: u16, knees: [u16; 4], mask: u16) -> u16 {
    let x = u32::from(val11) << 1;
    let bounds = [
        0u32,
        u32::from(knees[0]),
        u32::from(knees[1]),
        u32::from(knees[2]),
        u32::from(knees[3]),
        4096u32,
    ];
    let mut y = 0u32;
    for seg in 0..5usize {
        let lo = bounds[seg];
        let hi = bounds[seg + 1];
        if x <= lo {
            break;
        }
        let span = x.min(hi).saturating_sub(lo);
        y = y.saturating_add(span << seg);
    }
    y.min(u32::from(mask)) as u16
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
pub(crate) fn arw2_knees_monotonic(knees: [u16; 4]) -> bool {
    knees[0] <= knees[1] && knees[1] <= knees[2] && knees[2] <= knees[3] && knees[3] <= 4096
}

#[inline]
pub(crate) fn parse_arw2_header(block: &[u8; 16]) -> Option<(u16, u16, u8, u8, u32)> {
    let hdr = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    let max_v = (hdr & 0x7FF) as u16;
    let min_v = ((hdr >> 11) & 0x7FF) as u16;
    let imax = ((hdr >> 22) & 0x0F) as u8;
    let imin = ((hdr >> 26) & 0x0F) as u8;
    if max_v < min_v || (imax == imin && max_v != min_v) {
        return None;
    }
    let span = max_v - min_v;
    let sh = 16 - (span >> 7).leading_zeros();
    Some((max_v, min_v, imax, imin, sh))
}

/// Scalar reference for [`crate::arw2_unpack_row_u16`].
pub fn arw2_unpack_row_u16(
    src: &[u8],
    dst: &mut [u16],
    shift_up: u8,
    tone_knees: Option<[u16; 4]>,
) -> Result<(), usize> {
    let sh_up = shift_up.min(5);
    let mask = u16::MAX >> (16 - (11 + sh_up));
    let groups = (src.len() / 32).min(dst.len() / 32);
    let (src32, _) = src[..groups * 32].as_chunks::<32>();
    let (dst32, _) = dst[..groups * 32].as_chunks_mut::<32>();
    for (g_idx, (group, out)) in src32.iter().zip(dst32.iter_mut()).enumerate() {
        let base = g_idx * 32;
        let (blocks, _) = group.as_chunks::<16>();
        let h0 = parse_arw2_header(&blocks[0]).ok_or(base)?;
        let h1 = parse_arw2_header(&blocks[1]).ok_or(base + 16)?;
        for (parity, (block, (max_v, min_v, imax, imin, sh))) in
            [(&blocks[0], h0), (&blocks[1], h1)].into_iter().enumerate()
        {
            let bits = u128::from_le_bytes(*block);
            let imax = usize::from(imax);
            let imin = usize::from(imin);
            let mut bit_pos = 30u32;
            for i in 0..16usize {
                let val11 = if i == imax {
                    max_v
                } else if i == imin || imax == imin {
                    min_v
                } else {
                    let delta = ((bits >> bit_pos) & 0x7F) as u16;
                    bit_pos += 7;
                    (delta << sh).saturating_add(min_v).min(0x7FF)
                };
                out[i * 2 + parity] = if let Some(knees) = tone_knees {
                    eval_arw2_tone_curve(val11, knees, mask)
                } else {
                    (val11 << sh_up) & mask
                };
            }
        }
    }
    Ok(())
}

/// Scalar reference for [`crate::bayer_normalize_row_u16_to_f32`].
#[inline]
pub fn bayer_normalize_row_u16_to_f32(
    src: &[u16],
    dst: &mut [f32],
    black: [f32; 2],
    inv_span: [f32; 2],
    wb: [f32; 2],
) {
    let n = src.len().min(dst.len());
    for (x, (&s, out)) in src[..n].iter().zip(dst[..n].iter_mut()).enumerate() {
        let p = x & 1;
        let lin = ((f32::from(s) - black[p]) * inv_span[p]).max(0.0);
        let val = lin * wb[p];
        *out = if val.is_finite() {
            val.max(0.0)
        } else {
            f32::MAX
        };
    }
}

#[inline]
pub(crate) fn bayer_mhc_min_width(rows: [&[f32]; 5]) -> usize {
    rows[0]
        .len()
        .min(rows[1].len())
        .min(rows[2].len())
        .min(rows[3].len())
        .min(rows[4].len())
        .saturating_sub(4)
}

#[inline]
fn bayer_mhc_pixel(
    rows: [&[f32]; 5],
    x: usize,
    row_is_red: bool,
    is_chroma: bool,
    matrix: &[[f32; 3]; 3],
    clamp_output: bool,
) -> [f32; 4] {
    let [rm2, rm1, r0, rp1, rp2] = rows;
    let c = r0[x + 2];
    let hm2 = r0[x];
    let hm1 = r0[x + 1];
    let hp1 = r0[x + 3];
    let hp2 = r0[x + 4];
    let vm2 = rm2[x + 2];
    let vm1 = rm1[x + 2];
    let vp1 = rp1[x + 2];
    let vp2 = rp2[x + 2];
    let d_ul = rm1[x + 1];
    let d_ur = rm1[x + 3];
    let d_dl = rp1[x + 1];
    let d_dr = rp1[x + 3];

    let h_avg = 0.5 * (hm1 + hp1);
    let v_avg = 0.5 * (vm1 + vp1);
    let (r, g, b) = if is_chroma {
        let g_bilin = 0.5 * (h_avg + v_avg);
        let lap = (c - hm2) + (c - hp2) + (c - vm2) + (c - vp2);
        let g = g_bilin + 0.125 * lap;
        let opp_bilin = 0.5 * (0.5 * (d_ul + d_ur) + 0.5 * (d_dl + d_dr));
        let opp = opp_bilin + 0.1875 * lap;
        if row_is_red { (c, g, opp) } else { (opp, g, c) }
    } else {
        let diag_diff = (c - d_ul) + (c - d_ur) + (c - d_dl) + (c - d_dr);
        let h_diff = (c - hm2) + (c - hp2);
        let v_diff = (c - vm2) + (c - vp2);
        let same = h_avg + 0.125 * (h_diff + diag_diff - 0.5 * v_diff);
        let opp = v_avg + 0.125 * (v_diff + diag_diff - 0.5 * h_diff);
        if row_is_red {
            (same, c, opp)
        } else {
            (opp, c, same)
        }
    };

    let (mut or, mut og, mut ob) = if r == g && g == b {
        (r, r, r)
    } else {
        (
            matrix[0][0] * r + matrix[0][1] * g + matrix[0][2] * b,
            matrix[1][0] * r + matrix[1][1] * g + matrix[1][2] * b,
            matrix[2][0] * r + matrix[2][1] * g + matrix[2][2] * b,
        )
    };
    if clamp_output {
        or = or.clamp(0.0, 1.0);
        og = og.clamp(0.0, 1.0);
        ob = ob.clamp(0.0, 1.0);
    }
    [or, og, ob, 1.0]
}

#[inline]
const fn bayer_phase_flags(phase: crate::BayerRowPhase) -> (bool, bool) {
    match phase {
        crate::BayerRowPhase::Rg => (true, true),
        crate::BayerRowPhase::Gr => (true, false),
        crate::BayerRowPhase::Bg => (false, true),
        crate::BayerRowPhase::Gb => (false, false),
    }
}

/// Scalar reference for [`crate::bayer_mhc_develop_row_rgba_f32`].
#[inline]
pub fn bayer_mhc_develop_row_rgba_f32(
    rows: [&[f32]; 5],
    dst: &mut [[f32; 4]],
    phase: crate::BayerRowPhase,
    matrix: [[f32; 3]; 3],
    clamp_output: bool,
) {
    let n = dst.len().min(bayer_mhc_min_width(rows));
    let (row_is_red, even_is_chroma) = bayer_phase_flags(phase);
    for (x, out) in dst[..n].iter_mut().enumerate() {
        let is_chroma = even_is_chroma ^ ((x & 1) != 0);
        *out = bayer_mhc_pixel(rows, x, row_is_red, is_chroma, &matrix, clamp_output);
    }
}

/// Scalar reference for [`crate::bayer_mhc_develop_row_rgba_f32_bytes`].
#[inline]
pub fn bayer_mhc_develop_row_rgba_f32_bytes(
    rows: [&[f32]; 5],
    dst: &mut [u8],
    phase: crate::BayerRowPhase,
    matrix: [[f32; 3]; 3],
    clamp_output: bool,
) {
    let n = (dst.len() / 16).min(bayer_mhc_min_width(rows));
    let (row_is_red, even_is_chroma) = bayer_phase_flags(phase);
    let (chunks, _) = dst[..n * 16].as_chunks_mut::<16>();
    for (x, out) in chunks.iter_mut().enumerate() {
        let is_chroma = even_is_chroma ^ ((x & 1) != 0);
        let px = bayer_mhc_pixel(rows, x, row_is_red, is_chroma, &matrix, clamp_output);
        out[0..4].copy_from_slice(&px[0].to_ne_bytes());
        out[4..8].copy_from_slice(&px[1].to_ne_bytes());
        out[8..12].copy_from_slice(&px[2].to_ne_bytes());
        out[12..16].copy_from_slice(&px[3].to_ne_bytes());
    }
}

pub(crate) const ADLER_MOD: u32 = 65_521;
pub(crate) const ADLER_NMAX: usize = 5_552;
const CRC32_POLY: u32 = 0xEDB8_8320;

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ CRC32_POLY
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC32_TABLE: [u32; 256] = make_crc32_table();

/// Update a running RFC 1950 Adler-32 digest `(s2 << 16) | s1` with `data` (scalar fallback).
///
/// Reduces both incoming 16-bit halves modulo `65,521` so arbitrary caller-supplied digests cannot
/// overflow the `NMAX = 5,552` deferred-modulo accumulator.
#[inline]
pub fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    let mut s1 = (adler & 0xFFFF) % ADLER_MOD;
    let mut s2 = (adler >> 16) % ADLER_MOD;
    for chunk in data.chunks(ADLER_NMAX) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= ADLER_MOD;
        s2 %= ADLER_MOD;
    }
    (s2 << 16) | s1
}

/// Update a running RFC 1952 / ISO 3309 (IEEE 802.3) CRC-32 digest with `data` (scalar fallback).
#[inline]
pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut state = !crc;
    for &b in data {
        state = (state >> 8) ^ CRC32_TABLE[((state as u8) ^ b) as usize];
    }
    !state
}

/// Convert big-endian `u16` sample pairs in `buf` to native endianness in place (scalar fallback).
///
/// Any trailing odd byte is left untouched.
#[inline]
pub fn swap_u16_be_ne(buf: &mut [u8]) {
    #[cfg(target_endian = "little")]
    {
        let (chunks, rem) = buf.as_chunks_mut::<8>();
        for chunk in chunks {
            let v = u64::from_ne_bytes(*chunk);
            let swapped = ((v & 0x00FF_00FF_00FF_00FF) << 8) | ((v & 0xFF00_FF00_FF00_FF00) >> 8);
            *chunk = swapped.to_ne_bytes();
        }
        for pair in rem.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    #[cfg(target_endian = "big")]
    {
        let _ = buf;
    }
}

/// ISO/IEC 15948 §9.4 Paeth predictor with exact tie-breaking (`a`, then `b`, then `c`).
#[inline(always)]
pub(crate) fn paeth_predict(a: u8, b: u8, c: u8) -> u8 {
    let ai = i16::from(a);
    let bi = i16::from(b);
    let ci = i16::from(c);
    let da = bi - ci;
    let db = ai - ci;
    let pa = da.abs();
    let pb = db.abs();
    let pc = (da + db).abs();
    let mut out = c;
    let mut best = pc;
    if pb <= best {
        out = b;
        best = pb;
    }
    if pa <= best {
        out = a;
    }
    out
}

/// Unfilter a PNG `Sub` scanline in place (scalar fallback). No-op when `bpp == 0`.
#[inline]
pub fn png_unfilter_sub(row: &mut [u8], bpp: usize) {
    if bpp == 0 {
        return;
    }
    for i in bpp..row.len() {
        row[i] = row[i].wrapping_add(row[i - bpp]);
    }
}

/// Unfilter a PNG `Up` scanline in place over `row.len().min(prev.len())` bytes (scalar fallback).
#[inline]
pub fn png_unfilter_up(row: &mut [u8], prev: &[u8]) {
    for (cur, &above) in row.iter_mut().zip(prev.iter()) {
        *cur = cur.wrapping_add(above);
    }
}

/// Unfilter a PNG `Average` scanline in place over `row.len().min(prev.len())` bytes
/// (scalar fallback). No-op when `bpp == 0`.
#[inline]
pub fn png_unfilter_avg(row: &mut [u8], prev: &[u8], bpp: usize) {
    if bpp == 0 {
        return;
    }
    let n = row.len().min(prev.len());
    for i in 0..n {
        let a = if i >= bpp { row[i - bpp] } else { 0 };
        let avg = ((u16::from(a) + u16::from(prev[i])) >> 1) as u8;
        row[i] = row[i].wrapping_add(avg);
    }
}

/// Unfilter a PNG `Paeth` scanline in place over `row.len().min(prev.len())` bytes
/// (scalar fallback). No-op when `bpp == 0`.
#[inline]
pub fn png_unfilter_paeth(row: &mut [u8], prev: &[u8], bpp: usize) {
    if bpp == 0 {
        return;
    }
    let n = row.len().min(prev.len());
    for i in 0..n {
        let (a, c) = if i >= bpp {
            (row[i - bpp], prev[i - bpp])
        } else {
            (0, 0)
        };
        row[i] = row[i].wrapping_add(paeth_predict(a, prev[i], c));
    }
}

// Exact nearest-`f32` Loeffler-Ligtenberg-Moschytz (1989) 8-point IDCT constants
// where `c(k) = sqrt(2) * cos(k * pi / 16)`.
pub(crate) const JPEG_F32_C6: f32 = f32::from_bits(0x3f0a_8bd4);
pub(crate) const JPEG_F32_NC2_NC6: f32 = f32::from_bits(0xbfec_835e);
pub(crate) const JPEG_F32_C2_NC6: f32 = f32::from_bits(0x3f43_ef15);
pub(crate) const JPEG_F32_Z1: f32 = f32::from_bits(0xbf66_64d7);
pub(crate) const JPEG_F32_Z2: f32 = f32::from_bits(0xc024_06cf);
pub(crate) const JPEG_F32_Z3: f32 = f32::from_bits(0xbffb_14be);
pub(crate) const JPEG_F32_Z4: f32 = f32::from_bits(0xbec7_c5c2);
pub(crate) const JPEG_F32_Z5: f32 = f32::from_bits(0x3f96_8317);
pub(crate) const JPEG_F32_T0: f32 = f32::from_bits(0x3e98_e635);
pub(crate) const JPEG_F32_T1: f32 = f32::from_bits(0x4003_6651);
pub(crate) const JPEG_F32_T2: f32 = f32::from_bits(0x4044_a74c);
pub(crate) const JPEG_F32_T3: f32 = f32::from_bits(0x3fc0_2b4a);

#[inline(always)]
fn jpeg_idct_1d_f32(x: [f32; 8], scale: f32, bias: f32) -> [f32; 8] {
    let ze = (x[2] + x[6]) * (JPEG_F32_C6 * scale);
    let t2 = ze + x[6] * (JPEG_F32_NC2_NC6 * scale);
    let t3 = ze + x[2] * (JPEG_F32_C2_NC6 * scale);
    let t0 = (x[0] + x[4]) * scale + bias;
    let t1 = (x[0] - x[4]) * scale + bias;
    let e0 = t0 + t3;
    let e3 = t0 - t3;
    let e1 = t1 + t2;
    let e2 = t1 - t2;

    let z1s = x[7] + x[1];
    let z2s = x[5] + x[3];
    let z3s = x[7] + x[3];
    let z4s = x[5] + x[1];
    let z5 = (z3s + z4s) * (JPEG_F32_Z5 * scale);
    let z1 = z1s * (JPEG_F32_Z1 * scale);
    let z2 = z2s * (JPEG_F32_Z2 * scale);
    let z3 = z3s * (JPEG_F32_Z3 * scale) + z5;
    let z4 = z4s * (JPEG_F32_Z4 * scale) + z5;
    let o0 = x[7] * (JPEG_F32_T0 * scale) + (z1 + z3);
    let o1 = x[5] * (JPEG_F32_T1 * scale) + (z2 + z4);
    let o2 = x[3] * (JPEG_F32_T2 * scale) + (z2 + z3);
    let o3 = x[1] * (JPEG_F32_T3 * scale) + (z1 + z4);

    [
        e0 + o3,
        e1 + o2,
        e2 + o1,
        e3 + o0,
        e3 - o0,
        e2 - o1,
        e1 - o2,
        e0 - o3,
    ]
}

#[inline(always)]
fn clamp_f32_to_u8(v: f32) -> u8 {
    let v = if v > -128.0 { v } else { -128.0 };
    let v = if v < 127.0 { v } else { 127.0 };
    ((v + 384.5).to_bits() >> 15) as u8
}

/// Compute an 8x8 ITU-T T.81 LLM `f32` inverse DCT on a transposed `block_t[col][row]`
/// and write level-shifted `u8` samples into `out` with row stride `stride`
/// (scalar fallback). No-op when `stride < 8` or `out.len() < 7 * stride + 8`.
pub fn jpeg_idct_8x8_t(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    let Some(need) = stride.checked_mul(7).and_then(|v| v.checked_add(8)) else {
        return;
    };
    if stride < 8 || out.len() < need {
        return;
    }
    let mut ws = [[0.0f32; 8]; 8];
    for (r, ws_row) in ws.iter_mut().enumerate() {
        let row = [
            block_t[0][r] as f32,
            block_t[1][r] as f32,
            block_t[2][r] as f32,
            block_t[3][r] as f32,
            block_t[4][r] as f32,
            block_t[5][r] as f32,
            block_t[6][r] as f32,
            block_t[7][r] as f32,
        ];
        *ws_row = jpeg_idct_1d_f32(row, 1.0, 0.0);
    }
    for c in 0..8 {
        let col = [
            ws[0][c], ws[1][c], ws[2][c], ws[3][c], ws[4][c], ws[5][c], ws[6][c], ws[7][c],
        ];
        let res = jpeg_idct_1d_f32(col, 0.125, 0.0);
        for (r, &v) in res.iter().enumerate() {
            out[r * stride + c] = clamp_f32_to_u8(v);
        }
    }
}

/// Same as [`jpeg_idct_8x8_t`], reading only the top-left `block_t[0..4][0..4]`
/// quadrant and treating all other coefficients as zero (scalar fallback).
pub fn jpeg_idct_8x8_t_low4(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    let mut masked = [[0i32; 8]; 8];
    for c in 0..4 {
        masked[c][..4].copy_from_slice(&block_t[c][..4]);
    }
    jpeg_idct_8x8_t(&masked, out, stride);
}

/// Convert `n = min(y.len(), cb.len(), cr.len(), out.len() / 3)` planar ITU-T T.871
/// YCbCr samples to interleaved RGB8 using exact Q16 fixed-point rounding
/// (scalar fallback).
#[inline]
pub fn jpeg_ycbcr_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
    let n = y.len().min(cb.len()).min(cr.len()).min(out.len() / 3);
    let dst = out[..n * 3].as_chunks_mut::<3>().0;
    for (((&yv, &cbv), &crv), px) in y[..n].iter().zip(&cb[..n]).zip(&cr[..n]).zip(dst) {
        let ys = (i32::from(yv) << 16) + 32_768;
        let cbs = i32::from(cbv) - 128;
        let crs = i32::from(crv) - 128;
        *px = [
            ((ys + 91_881 * crs) >> 16).clamp(0, 255) as u8,
            ((ys - 22_553 * cbs - 46_802 * crs) >> 16).clamp(0, 255) as u8,
            ((ys + 116_130 * cbs) >> 16).clamp(0, 255) as u8,
        ];
    }
}

/// Centered 2x2 (`9:3:3:1` triangle) chroma upsampling of
/// `in_w = min(near.len(), far.len(), out.len() / 2)` samples into `out[..in_w * 2]`
/// (scalar fallback). No-op when `in_w == 0`.
#[inline]
pub fn jpeg_upsample_h2v2(near: &[u8], far: &[u8], out: &mut [u8]) {
    let in_w = near.len().min(far.len()).min(out.len() / 2);
    if in_w == 0 {
        return;
    }
    let t0 = 3 * u16::from(near[0]) + u16::from(far[0]);
    if in_w == 1 {
        let v = ((t0 + 2) >> 2) as u8;
        out[0] = v;
        out[1] = v;
        return;
    }
    out[0] = ((t0 + 2) >> 2) as u8;
    let pairs = in_w - 1;
    let mid = out[1..1 + pairs * 2].as_chunks_mut::<2>().0;
    for ((((&nl, &nr), &fl), &fr), dst) in near[..pairs]
        .iter()
        .zip(&near[1..in_w])
        .zip(&far[..pairs])
        .zip(&far[1..in_w])
        .zip(mid)
    {
        let a = 3 * u16::from(nl) + u16::from(fl);
        let b = 3 * u16::from(nr) + u16::from(fr);
        *dst = [((3 * a + b + 8) >> 4) as u8, ((a + 3 * b + 8) >> 4) as u8];
    }
    let t_last = 3 * u16::from(near[in_w - 1]) + u16::from(far[in_w - 1]);
    out[in_w * 2 - 1] = ((t_last + 2) >> 2) as u8;
}

/// Apply RFC 9649 §3.5.3 VP8L inverse `SubtractGreen` transform in place on RGBA8 pixels
/// (scalar fallback).
#[inline]
pub fn vp8l_subtract_green(px: &mut [[u8; 4]]) {
    for p in px {
        let g = p[1];
        p[0] = p[0].wrapping_add(g);
        p[2] = p[2].wrapping_add(g);
    }
}

/// Apply RFC 9649 §3.5.2 VP8L inverse `Color` transform with constant deltas
/// `(r2b, g2b, g2r)` in place on RGBA8 pixels (scalar fallback).
#[inline]
pub fn vp8l_inverse_color_run(px: &mut [[u8; 4]], r2b: i8, g2b: i8, g2r: i8) {
    let r2b = i16::from(r2b);
    let g2b = i16::from(g2b);
    let g2r = i16::from(g2r);
    for p in px {
        let g = i16::from(p[1] as i8);
        let nr = p[0].wrapping_add(((g2r * g) >> 5) as u8);
        let nb = p[2]
            .wrapping_add(((g2b * g) >> 5) as u8)
            .wrapping_add(((r2b * i16::from(nr as i8)) >> 5) as u8);
        p[0] = nr;
        p[2] = nb;
    }
}

#[inline(always)]
fn vp8l_add(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    [
        a[0].wrapping_add(b[0]),
        a[1].wrapping_add(b[1]),
        a[2].wrapping_add(b[2]),
        a[3].wrapping_add(b[3]),
    ]
}

#[inline(always)]
fn vp8l_avg2(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    [
        ((u16::from(a[0]) + u16::from(b[0])) >> 1) as u8,
        ((u16::from(a[1]) + u16::from(b[1])) >> 1) as u8,
        ((u16::from(a[2]) + u16::from(b[2])) >> 1) as u8,
        ((u16::from(a[3]) + u16::from(b[3])) >> 1) as u8,
    ]
}

#[inline(always)]
pub(crate) fn vp8l_predict_px(
    mode: u8,
    l: [u8; 4],
    t: [u8; 4],
    tl: [u8; 4],
    tr: [u8; 4],
) -> [u8; 4] {
    match mode {
        0 => [0, 0, 0, 255],
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => vp8l_avg2(vp8l_avg2(l, tr), t),
        6 => vp8l_avg2(l, tl),
        7 => vp8l_avg2(l, t),
        8 => vp8l_avg2(tl, t),
        9 => vp8l_avg2(t, tr),
        10 => vp8l_avg2(vp8l_avg2(l, tl), vp8l_avg2(t, tr)),
        11 => {
            let pl = u16::from(t[0].abs_diff(tl[0]))
                + u16::from(t[1].abs_diff(tl[1]))
                + u16::from(t[2].abs_diff(tl[2]))
                + u16::from(t[3].abs_diff(tl[3]));
            let pt = u16::from(l[0].abs_diff(tl[0]))
                + u16::from(l[1].abs_diff(tl[1]))
                + u16::from(l[2].abs_diff(tl[2]))
                + u16::from(l[3].abs_diff(tl[3]));
            if pl < pt { l } else { t }
        }
        12 => [
            (i32::from(l[0]) + i32::from(t[0]) - i32::from(tl[0])).clamp(0, 255) as u8,
            (i32::from(l[1]) + i32::from(t[1]) - i32::from(tl[1])).clamp(0, 255) as u8,
            (i32::from(l[2]) + i32::from(t[2]) - i32::from(tl[2])).clamp(0, 255) as u8,
            (i32::from(l[3]) + i32::from(t[3]) - i32::from(tl[3])).clamp(0, 255) as u8,
        ],
        _ => {
            let a = vp8l_avg2(l, t);
            let f = |x: u8, y: u8| {
                let ix = i32::from(x);
                (ix + (ix - i32::from(y)) / 2).clamp(0, 255) as u8
            };
            [
                f(a[0], tl[0]),
                f(a[1], tl[1]),
                f(a[2], tl[2]),
                f(a[3], tl[3]),
            ]
        }
    }
}

/// Apply one RFC 9649 §3.5.1 VP8L inverse predictor mode (`0..=13`; values `>= 13`
/// select mode 13) over `n = min(cur.len(), prev_win.len().saturating_sub(2))` pixels,
/// where `prev_win[i] = TL`, `prev_win[i + 1] = T`, `prev_win[i + 2] = TR`, returning
/// the final reconstructed pixel (or `left` when `n == 0`) (scalar fallback).
pub fn vp8l_predictor_run(
    mode: u8,
    prev_win: &[[u8; 4]],
    cur: &mut [[u8; 4]],
    mut left: [u8; 4],
) -> [u8; 4] {
    let n = cur.len().min(prev_win.len().saturating_sub(2));
    for i in 0..n {
        let p = vp8l_predict_px(mode, left, prev_win[i + 1], prev_win[i], prev_win[i + 2]);
        left = vp8l_add(cur[i], p);
        cur[i] = left;
    }
    left
}

/// Compact `n = buf.len() / 4` interleaved RGBA8 pixels in place into `buf[..n * 3]`
/// and return `n * 3` (scalar fallback). Bytes in `buf[n * 3..]` are unspecified.
#[inline]
pub fn rgba_to_rgb_compact(buf: &mut [u8]) -> usize {
    let n = buf.len() / 4;
    for i in 0..n {
        let s = i * 4;
        let d = i * 3;
        let (r, g, b) = (buf[s], buf[s + 1], buf[s + 2]);
        buf[d] = r;
        buf[d + 1] = g;
        buf[d + 2] = b;
    }
    n * 3
}

/// Convert `n = min(src.len(), dst.len())` IEEE 754 binary16 bit patterns to binary32
/// bit patterns, preserving `-0.0`, subnormals, `±Inf`, and exact `NaN` payloads
/// (scalar fallback).
#[inline]
pub fn exr_f16_to_f32_bits(src: &[u16], dst: &mut [u32]) {
    let n = src.len().min(dst.len());
    let magic = f32::from_bits(0x3880_0000);
    for (&h, out) in src[..n].iter().zip(&mut dst[..n]) {
        let sign = u32::from(h & 0x8000) << 16;
        let abs = u32::from(h & 0x7fff);
        let m = abs << 13;
        *out = if abs.wrapping_sub(0x0400) < 0x7800 {
            sign | (m + 0x3800_0000)
        } else if abs < 0x0400 {
            sign | (f32::from_bits(0x3880_0000 | m) - magic).to_bits()
        } else {
            sign | (m + 0x7000_0000)
        };
    }
}

/// Convert `n = min(src.len(), dst.len())` IEEE 754 binary32 values to binary16 bit
/// patterns using round-to-nearest-ties-to-even (scalar fallback).
#[inline]
pub fn exr_f32_to_f16_bits(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    for (&f, out) in src[..n].iter().zip(&mut dst[..n]) {
        let bits = f.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let abs = bits & 0x7fff_ffff;
        *out = if abs.wrapping_sub(0x3880_0000) < (0x4780_0000 - 0x3880_0000) {
            let odd = (abs >> 13) & 1;
            let rounded = abs + 0x0000_0fff + odd;
            sign | (((rounded - 0x3800_0000) >> 13) as u16)
        } else if abs < 0x3880_0000 {
            if abs < 0x3300_0000 {
                sign
            } else {
                let exp = abs >> 23;
                let mant = (abs & 0x007f_ffff) | 0x0080_0000;
                let shift = (113 - exp) + 13;
                let round_bit = 1u32 << (shift - 1);
                let odd = (mant >> shift) & 1;
                let rounded = (mant + round_bit - 1 + odd) >> shift;
                sign | (rounded as u16)
            }
        } else if abs > 0x7f80_0000 {
            let payload = ((abs >> 13) & 0x03ff) as u16;
            sign | 0x7e00 | payload
        } else {
            sign | 0x7c00
        };
    }
}

pub(crate) const DWA_IDCT_A: f32 = f32::from_bits(0x3eb5_04fb);
pub(crate) const DWA_IDCT_B: f32 = f32::from_bits(0x3efb_14bf);
pub(crate) const DWA_IDCT_C: f32 = f32::from_bits(0x3eec_8361);
pub(crate) const DWA_IDCT_D: f32 = f32::from_bits(0x3ed4_db36);
pub(crate) const DWA_IDCT_E: f32 = f32::from_bits(0x3e8e_39e5);
pub(crate) const DWA_IDCT_F: f32 = f32::from_bits(0x3e43_ef34);
pub(crate) const DWA_IDCT_G: f32 = f32::from_bits(0x3dc7_c60e);

#[inline(always)]
fn dwa_idct_1d(y: [f32; 8]) -> [f32; 8] {
    let t0 = DWA_IDCT_A * (y[0] + y[4]);
    let t3 = DWA_IDCT_A * (y[0] - y[4]);
    let t1 = DWA_IDCT_C * y[2] + DWA_IDCT_F * y[6];
    let t2 = DWA_IDCT_F * y[2] - DWA_IDCT_C * y[6];
    let g0 = t0 + t1;
    let g1 = t3 + t2;
    let g2 = t3 - t2;
    let g3 = t0 - t1;
    let b0 = DWA_IDCT_B * y[1] + DWA_IDCT_D * y[3] + DWA_IDCT_E * y[5] + DWA_IDCT_G * y[7];
    let b1 = DWA_IDCT_D * y[1] - DWA_IDCT_G * y[3] - DWA_IDCT_B * y[5] - DWA_IDCT_E * y[7];
    let b2 = DWA_IDCT_E * y[1] - DWA_IDCT_B * y[3] + DWA_IDCT_G * y[5] + DWA_IDCT_D * y[7];
    let b3 = DWA_IDCT_G * y[1] - DWA_IDCT_E * y[3] + DWA_IDCT_D * y[5] - DWA_IDCT_B * y[7];
    [
        g0 + b0,
        g1 + b1,
        g2 + b2,
        g3 + b3,
        g3 - b3,
        g2 - b2,
        g1 - b1,
        g0 - b0,
    ]
}

/// Convert an 8x8 row-major binary16 OpenEXR DWA coefficient block to `f32` and run
/// the 2D OpenEXR DWA inverse DCT (row pass on all 8 rows, then column pass on all 8
/// columns) in exact non-FMA IEEE-754 order (scalar fallback).
pub fn exr_dwa_idct_8x8_f16(src: &[u16; 64], dst: &mut [f32; 64]) {
    let mut bits = [0u32; 64];
    exr_f16_to_f32_bits(src, &mut bits);
    for (d, &b) in dst.iter_mut().zip(&bits) {
        *d = f32::from_bits(b);
    }
    for row in dst.as_chunks_mut::<8>().0 {
        *row = dwa_idct_1d(*row);
    }
    for col in 0..8 {
        let inp = [
            dst[col],
            dst[8 + col],
            dst[16 + col],
            dst[24 + col],
            dst[32 + col],
            dst[40 + col],
            dst[48 + col],
            dst[56 + col],
        ];
        let out = dwa_idct_1d(inp);
        for (r, &v) in out.iter().enumerate() {
            dst[r * 8 + col] = v;
        }
    }
}

pub(crate) const VP8_COSPI8SQRT2MINUS1: i32 = 20_091;
pub(crate) const VP8_SINPI8SQRT2: i32 = 35_468;
pub(crate) const VP8_Y_COEFF: i32 = 19_077;
pub(crate) const VP8_VR_COEFF: i32 = 26_149;
pub(crate) const VP8_UG_COEFF: i32 = 6_419;
pub(crate) const VP8_VG_COEFF: i32 = 13_320;
pub(crate) const VP8_UB_COEFF: i32 = 33_050;
pub(crate) const VP8_Y_BIAS: i32 = VP8_Y_COEFF * -16 + 8_192;
pub(crate) const VP8_R_BIAS: i32 = VP8_Y_BIAS - VP8_VR_COEFF * 128;
pub(crate) const VP8_G_BIAS: i32 = VP8_Y_BIAS + VP8_UG_COEFF * 128 + VP8_VG_COEFF * 128;
pub(crate) const VP8_B_BIAS: i32 = VP8_Y_BIAS - VP8_UB_COEFF * 128;

/// Apply RFC 6386 §14.4 VP8 4x4 inverse DCT and saturating add onto `dst` (`stride` bytes
/// per row; no-op when `stride < 4` or `dst.len() < 3 * stride + 4`) (scalar fallback).
pub fn vp8_idct_4x4_add(dst: &mut [u8], stride: usize, coeffs: &[i32; 16]) {
    let Some(need) = stride.checked_mul(3).and_then(|v| v.checked_add(4)) else {
        return;
    };
    if stride < 4 || dst.len() < need {
        return;
    }
    let cos = i64::from(VP8_COSPI8SQRT2MINUS1);
    let sin = i64::from(VP8_SINPI8SQRT2);
    let mut tmp = [0i64; 16];
    for i in 0..4 {
        let c0 = i64::from(coeffs[i]);
        let c1 = i64::from(coeffs[i + 4]);
        let c2 = i64::from(coeffs[i + 8]);
        let c3 = i64::from(coeffs[i + 12]);
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let c = ((c1 * sin) >> 16) - (c3 + ((c3 * cos) >> 16));
        let d = (c1 + ((c1 * cos) >> 16)) + ((c3 * sin) >> 16);
        tmp[i] = a1 + d;
        tmp[i + 4] = b1 + c;
        tmp[i + 8] = b1 - c;
        tmp[i + 12] = a1 - d;
    }
    for r in 0..4 {
        let base = r * 4;
        let c0 = tmp[base];
        let c1 = tmp[base + 1];
        let c2 = tmp[base + 2];
        let c3 = tmp[base + 3];
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let c = ((c1 * sin) >> 16) - (c3 + ((c3 * cos) >> 16));
        let d = (c1 + ((c1 * cos) >> 16)) + ((c3 * sin) >> 16);
        let row = &mut dst[r * stride..r * stride + 4];
        row[0] = (i64::from(row[0]) + ((a1 + d + 4) >> 3)).clamp(0, 255) as u8;
        row[1] = (i64::from(row[1]) + ((b1 + c + 4) >> 3)).clamp(0, 255) as u8;
        row[2] = (i64::from(row[2]) + ((b1 - c + 4) >> 3)).clamp(0, 255) as u8;
        row[3] = (i64::from(row[3]) + ((a1 - d + 4) >> 3)).clamp(0, 255) as u8;
    }
}

#[inline(always)]
pub(crate) fn vp8_yuv_to_rgb_px(y: u8, u: u8, v: u8) -> [u8; 3] {
    let yy = VP8_Y_COEFF * i32::from(y);
    let ui = i32::from(u);
    let vi = i32::from(v);
    [
        ((yy + VP8_VR_COEFF * vi + VP8_R_BIAS) >> 14).clamp(0, 255) as u8,
        ((yy - VP8_UG_COEFF * ui - VP8_VG_COEFF * vi + VP8_G_BIAS) >> 14).clamp(0, 255) as u8,
        ((yy + VP8_UB_COEFF * ui + VP8_B_BIAS) >> 14).clamp(0, 255) as u8,
    ]
}

#[inline(always)]
fn vp8_upsample_yuv_row_impl<const BPP: usize>(
    y: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    out: &mut [u8],
    preserve_alpha: bool,
) {
    let width = y.len();
    if width == 0 {
        return;
    }
    let uv_w = width.div_ceil(2);
    if u_near.len() < uv_w
        || u_far.len() < uv_w
        || v_near.len() < uv_w
        || v_far.len() < uv_w
        || out.len() / BPP < width
    {
        return;
    }
    let write_px = |dst: &mut [u8], yv: u8, uv: u8, vv: u8| {
        let [r, g, b] = vp8_yuv_to_rgb_px(yv, uv, vv);
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        if BPP == 4 && !preserve_alpha {
            dst[3] = 255;
        }
    };
    let mut uc0 = 3 * u16::from(u_near[0]) + u16::from(u_far[0]);
    let mut vc0 = 3 * u16::from(v_near[0]) + u16::from(v_far[0]);
    write_px(
        &mut out[..BPP],
        y[0],
        ((uc0 + 2) >> 2) as u8,
        ((vc0 + 2) >> 2) as u8,
    );
    for k in 0..uv_w - 1 {
        let uc1 = 3 * u16::from(u_near[k + 1]) + u16::from(u_far[k + 1]);
        let vc1 = 3 * u16::from(v_near[k + 1]) + u16::from(v_far[k + 1]);
        let x1 = 2 * k + 1;
        let o1 = x1 * BPP;
        write_px(
            &mut out[o1..o1 + BPP],
            y[x1],
            ((3 * uc0 + uc1 + 8) >> 4) as u8,
            ((3 * vc0 + vc1 + 8) >> 4) as u8,
        );
        let o2 = o1 + BPP;
        write_px(
            &mut out[o2..o2 + BPP],
            y[x1 + 1],
            ((3 * uc1 + uc0 + 8) >> 4) as u8,
            ((3 * vc1 + vc0 + 8) >> 4) as u8,
        );
        uc0 = uc1;
        vc0 = vc1;
    }
    if width.is_multiple_of(2) {
        let last_x = width - 1;
        let o = last_x * BPP;
        write_px(
            &mut out[o..o + BPP],
            y[last_x],
            ((uc0 + 2) >> 2) as u8,
            ((vc0 + 2) >> 2) as u8,
        );
    }
}

/// Upsample one VP8 YUV420 row (centered 9:3:3:1 triangle filter, 3:1 borders) and convert
/// to interleaved RGB8 using 14-bit ITU-R BT.601 limited-range fixed-point (scalar fallback).
/// No-op when `y` is empty, any chroma slice is shorter than `y.len().div_ceil(2)`, or
/// `out.len() < y.len() * 3`.
pub fn vp8_upsample_yuv_row_rgb(
    y: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    out: &mut [u8],
) {
    vp8_upsample_yuv_row_impl::<3>(y, u_near, u_far, v_near, v_far, out, false);
}

/// Same as [`vp8_upsample_yuv_row_rgb`], writing interleaved RGBA8 (`255` alpha unless
/// `preserve_alpha` is `true`, in which case existing alpha bytes are kept) (scalar fallback).
pub fn vp8_upsample_yuv_row_rgba(
    y: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    out: &mut [u8],
    preserve_alpha: bool,
) {
    vp8_upsample_yuv_row_impl::<4>(y, u_near, u_far, v_near, v_far, out, preserve_alpha);
}

pub(crate) const DWA_IDCT_DC_SCALE: f32 = 3.535_536e-01 * 3.535_536e-01;
pub(crate) const DWA_CSC_CR_R: f32 = 1.5747;
pub(crate) const DWA_CSC_CB_G: f32 = 0.1873;
pub(crate) const DWA_CSC_CR_G: f32 = 0.4682;
pub(crate) const DWA_CSC_CB_B: f32 = 1.8556;

#[inline(always)]
fn piz_wdec14_quad(p00: u16, p01: u16, p10: u16, p11: u16) -> (u16, u16, u16, u16) {
    // For every `i16` `h`, `(h & 1) + (h >> 1) == h - (h >> 1)` in exact integers, so
    // `b = l - (h >> 1)` and `a = b + h` in wrapping `i16` match `wdec14` bit-for-bit.
    let (a, b, c, d) = (p00 as i16, p10 as i16, p01 as i16, p11 as i16);
    let i10 = a.wrapping_sub(b >> 1);
    let i00 = i10.wrapping_add(b);
    let i11 = c.wrapping_sub(d >> 1);
    let i01 = i11.wrapping_add(d);
    let o01 = i00.wrapping_sub(i01 >> 1);
    let o00 = o01.wrapping_add(i01);
    let o11 = i10.wrapping_sub(i11 >> 1);
    let o10 = o11.wrapping_add(i11);
    (o00 as u16, o01 as u16, o10 as u16, o11 as u16)
}

/// Apply the OpenEXR PIZ 14-bit inverse 2D Haar wavelet step across all complete
/// contiguous `2x2` quads (`ox1 = 1, ox2 = 2`) in `row0` and `row1` (scalar fallback).
pub fn exr_piz_wdec14_rows_p1(row0: &mut [u16], row1: &mut [u16]) {
    let n = row0.len().min(row1.len());
    for (a, b) in row0[..n]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(row1[..n].as_chunks_mut::<2>().0)
    {
        let (o00, o01, o10, o11) = piz_wdec14_quad(a[0], a[1], b[0], b[1]);
        *a = [o00, o01];
        *b = [o10, o11];
    }
}

/// Apply the OpenEXR PIZ 14-bit inverse 2D Haar wavelet step across all complete
/// stride-2 quads (`ox1 = 2, ox2 = 4`, indices `0` and `2` of each 4-word group)
/// in `row0` and `row1`, leaving odd indices untouched (scalar fallback).
pub fn exr_piz_wdec14_rows_p2(row0: &mut [u16], row1: &mut [u16]) {
    let n = row0.len().min(row1.len());
    for (a, b) in row0[..n]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(row1[..n].as_chunks_mut::<4>().0)
    {
        let (o00, o01, o10, o11) = piz_wdec14_quad(a[0], a[2], b[0], b[2]);
        a[0] = o00;
        a[2] = o01;
        b[0] = o10;
        b[2] = o11;
    }
}

/// Map `n = min(r.len(), g.len(), b.len(), dst.len())` planar `u16` indices through
/// `lut_f32` (out-of-range indices map to `0`) and pack native-endian `RGBA_F32` with
/// alpha `1.0` (scalar fallback).
pub fn exr_piz_pack_rgb_lut_f32(
    r: &[u16],
    g: &[u16],
    b: &[u16],
    lut_f32: &[u32],
    dst: &mut [[u8; 16]],
) {
    let n = r.len().min(g.len()).min(b.len()).min(dst.len());
    let one = 1.0_f32.to_ne_bytes();
    let get = |v: u16| -> [u8; 4] {
        let i = v as usize;
        if i < lut_f32.len() {
            lut_f32[i].to_ne_bytes()
        } else {
            [0; 4]
        }
    };
    for (((px, &rv), &gv), &bv) in dst[..n].iter_mut().zip(&r[..n]).zip(&g[..n]).zip(&b[..n]) {
        let (rb, gb, bb) = (get(rv), get(gv), get(bv));
        *px = [
            rb[0], rb[1], rb[2], rb[3], gb[0], gb[1], gb[2], gb[3], bb[0], bb[1], bb[2], bb[3],
            one[0], one[1], one[2], one[3],
        ];
    }
}

/// Run OpenEXR DWA 8x8 inverse DCT (or DC-only scale where `is_dc[c]` is `true`) on a
/// 3-channel Y'CbCr binary16 block, apply inverse BT.709 CSC, round to binary16, map
/// through `lut` (binary16→binary16), convert to binary32, and store interleaved
/// native-endian `RGBA_F32` (alpha `1.0`) into `dst` (`dst_stride` bytes per row; no-op
/// when `dst_stride < 128` or `dst.len() < 7 * dst_stride + 128`) (scalar fallback).
pub fn exr_dwa_idct_csc_lut_rgba_8x8(
    raw: &[[u16; 64]; 3],
    is_dc: [bool; 3],
    lut: &[u16; 65536],
    dst: &mut [u8],
    dst_stride: usize,
) {
    let Some(need) = dst_stride.checked_mul(7).and_then(|v| v.checked_add(128)) else {
        return;
    };
    if dst_stride < 128 || dst.len() < need {
        return;
    }
    let mut blocks = [[0.0f32; 64]; 3];
    for c in 0..3 {
        if is_dc[c] {
            let mut dc_bits = [0u32; 1];
            exr_f16_to_f32_bits(&raw[c][..1], &mut dc_bits);
            blocks[c].fill(f32::from_bits(dc_bits[0]) * DWA_IDCT_DC_SCALE);
        } else {
            exr_dwa_idct_8x8_f16(&raw[c], &mut blocks[c]);
        }
    }
    let one = 1.0_f32.to_ne_bytes();
    for dy in 0..8 {
        let off = dy * 8;
        let mut rf = [0.0f32; 8];
        let mut gf = [0.0f32; 8];
        let mut bf = [0.0f32; 8];
        for i in 0..8 {
            let y = blocks[0][off + i];
            let cb = blocks[1][off + i];
            let cr = blocks[2][off + i];
            rf[i] = y + DWA_CSC_CR_R * cr;
            gf[i] = y - DWA_CSC_CB_G * cb - DWA_CSC_CR_G * cr;
            bf[i] = y + DWA_CSC_CB_B * cb;
        }
        let (mut rh, mut gh, mut bh) = ([0u16; 8], [0u16; 8], [0u16; 8]);
        exr_f32_to_f16_bits(&rf, &mut rh);
        exr_f32_to_f16_bits(&gf, &mut gh);
        exr_f32_to_f16_bits(&bf, &mut bh);
        for i in 0..8 {
            rh[i] = lut[rh[i] as usize];
            gh[i] = lut[gh[i] as usize];
            bh[i] = lut[bh[i] as usize];
        }
        let (mut rb, mut gb, mut bb) = ([0u32; 8], [0u32; 8], [0u32; 8]);
        exr_f16_to_f32_bits(&rh, &mut rb);
        exr_f16_to_f32_bits(&gh, &mut gb);
        exr_f16_to_f32_bits(&bh, &mut bb);
        let row = dst[dy * dst_stride..dy * dst_stride + 128]
            .as_chunks_mut::<16>()
            .0;
        for i in 0..8 {
            let (r4, g4, b4) = (
                rb[i].to_ne_bytes(),
                gb[i].to_ne_bytes(),
                bb[i].to_ne_bytes(),
            );
            row[i] = [
                r4[0], r4[1], r4[2], r4[3], g4[0], g4[1], g4[2], g4[3], b4[0], b4[1], b4[2], b4[3],
                one[0], one[1], one[2], one[3],
            ];
        }
    }
}

// ============================================================================
// AV1 / AVIF 8-bit scalar reference kernels
// ============================================================================

const AV1_COS128_LOOKUP: [i16; 65] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
    3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
    2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
    1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401, 301, 201, 101, 0,
];

pub(crate) const AV1_COS128_FULL: [i16; 256] = {
    let mut t = [0i16; 256];
    let mut a2 = 0usize;
    while a2 < 256 {
        t[a2] = if a2 <= 64 {
            AV1_COS128_LOOKUP[a2]
        } else if a2 <= 128 {
            -AV1_COS128_LOOKUP[128 - a2]
        } else if a2 <= 192 {
            -AV1_COS128_LOOKUP[a2 - 128]
        } else {
            AV1_COS128_LOOKUP[256 - a2]
        };
        a2 += 1;
    }
    t
};

pub(crate) const AV1_BREV6: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        t[i] = (i as u8).reverse_bits() >> 2;
        i += 1;
    }
    t
};

#[inline(always)]
pub(crate) const fn av1_cos128(angle: i32) -> i16 {
    AV1_COS128_FULL[(angle & 255) as usize]
}

#[inline(always)]
pub(crate) const fn av1_sin128(angle: i32) -> i16 {
    AV1_COS128_FULL[((angle - 64) & 255) as usize]
}

#[inline(always)]
pub(crate) const fn av1_brev(num_bits: usize, x: usize) -> usize {
    (AV1_BREV6[x & 63] >> (6 - num_bits)) as usize
}

#[inline]
pub(crate) fn av1_rect_fits(len: usize, stride: usize, w: usize, h: usize) -> bool {
    w > 0
        && h > 0
        && stride >= w
        && (h - 1)
            .checked_mul(stride)
            .and_then(|o| o.checked_add(w))
            .is_some_and(|need| need <= len)
}

#[inline(always)]
fn av1_tx_kind_valid(kind: Av1Tx1d, log2: u8) -> bool {
    const MAX_LOG2: [u8; 3] = [6, 4, 5];
    log2 >= 2 && log2 <= MAX_LOG2[kind as usize]
}

#[inline(always)]
pub(crate) fn av1_tx_valid(
    coeffs_len: usize,
    dst_len: usize,
    stride: usize,
    p: Av1InvTxParams,
) -> Option<(usize, usize, usize, usize, usize)> {
    if !av1_tx_kind_valid(p.row_kind, p.log2_w)
        || !av1_tx_kind_valid(p.col_kind, p.log2_h)
        || p.row_shift > 2
    {
        return None;
    }
    let w = 1usize << p.log2_w;
    let h = 1usize << p.log2_h;
    let tw = w.min(32);
    let th = h.min(32);
    let nr = usize::from(p.max_nz_row);
    let nc = usize::from(p.max_nz_col);
    if nr.wrapping_sub(1) >= th || nc.wrapping_sub(1) >= tw || coeffs_len < nr * tw {
        return None;
    }
    if stride < w || (stride > (usize::MAX >> 6)) || (h - 1) * stride + w > dst_len {
        return None;
    }
    Some((w, h, tw, nr, nc))
}

#[inline(always)]
fn av1_round2(x: i32, n: u32) -> i32 {
    if n == 0 { x } else { (x + (1 << (n - 1))) >> n }
}

#[inline(always)]
fn av1_clamp16(x: i32) -> i32 {
    x.clamp(-32768, 32767)
}

#[inline(always)]
fn av1_bf16(buf: &mut [i32], a: usize, b: usize, angle: i32, flip: bool) {
    let ta = buf[a];
    let tb = buf[b];
    let c = i32::from(av1_cos128(angle));
    let s = i32::from(av1_sin128(angle));
    let x = av1_clamp16((ta * c - tb * s + 2048) >> 12);
    let y = av1_clamp16((ta * s + tb * c + 2048) >> 12);
    if flip {
        buf[a] = y;
        buf[b] = x;
    } else {
        buf[a] = x;
        buf[b] = y;
    }
}

#[inline(always)]
fn av1_hd16(buf: &mut [i32], a: usize, b: usize, flip: bool) {
    let (i, j) = if flip { (b, a) } else { (a, b) };
    let x = buf[i];
    let y = buf[j];
    buf[i] = av1_clamp16(x + y);
    buf[j] = av1_clamp16(x - y);
}

pub(crate) fn av1_idct_1d_i16(out: &mut [i32], n: usize) {
    let len = 1usize << n;
    let mut work = [0i32; 64];
    for (i, &v) in out[..len].iter().enumerate() {
        work[av1_brev(n, i) & 63] = v;
    }
    let buf = &mut work;
    if n == 6 {
        for i in 0..16 {
            av1_bf16(buf, 32 + i, 63 - i, 63 - 4 * (av1_brev(4, i) as i32), false);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            av1_bf16(
                buf,
                16 + i,
                31 - i,
                6 + ((av1_brev(3, 7 - i) as i32) << 3),
                false,
            );
        }
    }
    if n == 6 {
        for i in 0..16 {
            av1_hd16(buf, 32 + i * 2, 33 + i * 2, (i & 1) != 0);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            av1_bf16(
                buf,
                8 + i,
                15 - i,
                12 + ((av1_brev(2, 3 - i) as i32) << 4),
                false,
            );
        }
    }
    if n >= 5 {
        for i in 0..8 {
            av1_hd16(buf, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                av1_bf16(
                    buf,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * (av1_brev(2, i) as i32) + 64 * (j as i32),
                    true,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..2 {
            av1_bf16(buf, 4 + i, 7 - i, 56 - 32 * (i as i32), false);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            av1_hd16(buf, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                av1_bf16(
                    buf,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + ((j as i32) << 6) + (((1 - i) as i32) << 5),
                    true,
                );
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                av1_hd16(buf, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0);
            }
        }
    }
    for i in 0..2 {
        av1_bf16(buf, 2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0);
    }
    if n >= 3 {
        for i in 0..2 {
            av1_hd16(buf, 4 + 2 * i, 5 + 2 * i, i != 0);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            av1_bf16(buf, 14 - i, 9 + i, 48 + 64 * (i as i32), true);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                av1_hd16(buf, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                av1_bf16(
                    buf,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - (i as i32) * 32 + ((j >> 1) as i32) * 64,
                    true,
                );
            }
        }
    }
    for i in 0..2 {
        av1_hd16(buf, i, 3 - i, false);
    }
    if n >= 3 {
        av1_bf16(buf, 6, 5, 32, true);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                av1_hd16(buf, 8 + 4 * i + j, 11 + 4 * i - j, i != 0);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            av1_bf16(buf, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                av1_hd16(buf, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            av1_hd16(buf, i, 7 - i, false);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            av1_bf16(buf, 13 - i, 10 + i, 32, true);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                av1_hd16(buf, 16 + i * 8 + j, 23 + i * 8 - j, i != 0);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            av1_bf16(buf, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            av1_hd16(buf, i, 15 - i, false);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            av1_bf16(buf, 27 - i, 20 + i, 32, true);
        }
    }
    if n == 6 {
        for i in 0..8 {
            av1_hd16(buf, 32 + i, 47 - i, false);
            av1_hd16(buf, 48 + i, 63 - i, true);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            av1_hd16(buf, i, 31 - i, false);
        }
    }
    if n == 6 {
        for i in 0..8 {
            av1_bf16(buf, 55 - i, 40 + i, 32, true);
        }
        for i in 0..32 {
            av1_hd16(buf, i, 63 - i, false);
        }
    }
    out[..len].copy_from_slice(&buf[..len]);
}

pub(crate) const AV1_IADST8_OUT: [u8; 8] = [0, 4, 6, 2, 3, 7, 5, 1];
pub(crate) const AV1_IADST16_OUT: [u8; 16] = [0, 8, 12, 4, 6, 14, 10, 2, 3, 11, 15, 7, 5, 13, 9, 1];

fn av1_iadst_1d_i16(buf: &mut [i32], n: usize) {
    match n {
        2 => {
            let (t0, t1, t2, t3) = (buf[0], buf[1], buf[2], buf[3]);
            let s0 = 1321 * t0 + 3803 * t2 + 2482 * t3;
            let s1 = 2482 * t0 - 1321 * t2 - 3803 * t3;
            let s2 = 3344 * (t0 - t2 + t3);
            let s3 = 3344 * t1;
            buf[0] = av1_clamp16((s0 + s3 + 2048) >> 12);
            buf[1] = av1_clamp16((s1 + s3 + 2048) >> 12);
            buf[2] = av1_clamp16((s2 + 2048) >> 12);
            buf[3] = av1_clamp16((s0 + s1 - s3 + 2048) >> 12);
        }
        3 => {
            let mut b = [
                buf[7], buf[0], buf[5], buf[2], buf[3], buf[4], buf[1], buf[6],
            ];
            for i in 0..4 {
                av1_bf16(&mut b, 2 * i, 2 * i + 1, 60 - 16 * (i as i32), true);
            }
            for i in 0..4 {
                av1_hd16(&mut b, i, 4 + i, false);
            }
            for i in 0..2 {
                av1_bf16(&mut b, 4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true);
            }
            for i in 0..2 {
                for j in 0..2 {
                    av1_hd16(&mut b, 4 * j + i, 2 + 4 * j + i, false);
                }
            }
            for i in 0..2 {
                av1_bf16(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true);
            }
            for (i, &idx) in AV1_IADST8_OUT.iter().enumerate() {
                let v = b[usize::from(idx)];
                buf[i] = if (i & 1) != 0 { -v } else { v };
            }
        }
        _ => {
            let mut b = [0i32; 16];
            for (i, cell) in b.iter_mut().enumerate() {
                *cell = buf[if (i & 1) != 0 { i - 1 } else { 15 - i }];
            }
            for i in 0..8 {
                av1_bf16(&mut b, 2 * i, 2 * i + 1, 62 - 8 * (i as i32), true);
            }
            for i in 0..8 {
                av1_hd16(&mut b, i, 8 + i, false);
            }
            for i in 0..2 {
                av1_bf16(&mut b, 8 + 2 * i, 9 + 2 * i, 56 - 32 * (i as i32), true);
                av1_bf16(&mut b, 13 + 2 * i, 12 + 2 * i, 8 + 32 * (i as i32), true);
            }
            for i in 0..4 {
                for j in 0..2 {
                    av1_hd16(&mut b, 8 * j + i, 4 + 8 * j + i, false);
                }
            }
            for i in 0..2 {
                for j in 0..2 {
                    av1_bf16(
                        &mut b,
                        4 + 8 * j + 3 * i,
                        5 + 8 * j + i,
                        48 - 32 * (i as i32),
                        true,
                    );
                }
            }
            for i in 0..2 {
                for j in 0..4 {
                    av1_hd16(&mut b, 4 * j + i, 2 + 4 * j + i, false);
                }
            }
            for i in 0..4 {
                av1_bf16(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true);
            }
            for (i, &idx) in AV1_IADST16_OUT.iter().enumerate() {
                let v = b[usize::from(idx)];
                buf[i] = if (i & 1) != 0 { -v } else { v };
            }
        }
    }
}

#[inline(always)]
pub(crate) fn av1_iidtx_elem(v: i32, n: usize) -> i32 {
    match n {
        2 => (v * 5793 + 2048) >> 12,
        3 => v * 2,
        4 => (v * 11586 + 2048) >> 12,
        _ => v * 4,
    }
}

pub(crate) fn av1_inv_1d_i16(buf: &mut [i32], kind: Av1Tx1d, n: usize, nz_len: usize) {
    match kind {
        Av1Tx1d::Dct => {
            if nz_len <= 1 {
                let v = (buf[0] * 2896 + 2048) >> 12;
                buf[..1usize << n].fill(v);
            } else {
                av1_idct_1d_i16(buf, n);
            }
        }
        Av1Tx1d::Adst => av1_iadst_1d_i16(buf, n),
        Av1Tx1d::Idtx => {
            for v in &mut buf[..nz_len.min(1usize << n)] {
                *v = av1_iidtx_elem(*v, n);
            }
        }
    }
}

/// Scalar reference for [`crate::av1_add_dc_u8`].
pub fn av1_add_dc_u8(dst: &mut [u8], stride: usize, w: usize, h: usize, dc: i16) {
    if dc == 0 || !av1_rect_fits(dst.len(), stride, w, h) {
        return;
    }
    let r = i32::from(dc);
    for i in 0..h {
        for px in &mut dst[i * stride..i * stride + w] {
            *px = (i32::from(*px) + r).clamp(0, 255) as u8;
        }
    }
}

/// Scalar reference for [`crate::av1_inv_tx_2d_add_u8`].
pub fn av1_inv_tx_2d_add_u8(
    coeffs: &[i16],
    scratch: &mut [i16; 4096],
    dst: &mut [u8],
    stride: usize,
    p: Av1InvTxParams,
) {
    let Some((w, h, tw, nr, nc)) = av1_tx_valid(coeffs.len(), dst.len(), stride, p) else {
        return;
    };
    let lw = usize::from(p.log2_w);
    let lh = usize::from(p.log2_h);
    let rs = u32::from(p.row_shift);
    let mut line = [0i32; 64];
    for i in 0..nr {
        let src = &coeffs[i * tw..i * tw + nc];
        for (d, &s) in line[..nc].iter_mut().zip(src) {
            *d = i32::from(s);
        }
        line[nc..w].fill(0);
        av1_inv_1d_i16(&mut line[..w], p.row_kind, lw, nc);
        let out = &mut scratch[i * w..(i + 1) * w];
        for (d, &v) in out.iter_mut().zip(&line[..w]) {
            *d = av1_clamp16(av1_round2(v, rs)) as i16;
        }
    }
    for j in 0..w {
        for i in 0..nr {
            line[i] = i32::from(scratch[i * w + j]);
        }
        line[nr..h].fill(0);
        av1_inv_1d_i16(&mut line[..h], p.col_kind, lh, nr);
        let xx = if p.flip_lr { w - j - 1 } else { j };
        for (i, &v) in line[..h].iter().enumerate() {
            let yy = if p.flip_ud { h - i - 1 } else { i };
            let idx = yy * stride + xx;
            let r = (v + 8) >> 4;
            dst[idx] = (i32::from(dst[idx]) + r).clamp(0, 255) as u8;
        }
    }
}

#[inline(always)]
fn av1_yuv_to_u8(v: f32) -> u8 {
    let c = if v > 0.0 { v } else { 0.0 };
    let c = if c < 1.0 { c } else { 1.0 };
    let s = c * 255.0;
    if s < 0.5 { 0 } else { (s + 0.5) as u8 }
}

/// Scalar reference for [`crate::av1_yuv8_to_rgb_row`].
pub fn av1_yuv8_to_rgb_row(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    out: &mut [[u8; 3]],
    sx1: bool,
    p: &Av1Yuv8Params,
) {
    let uv_len = u.len().min(v.len());
    let max_n = if sx1 {
        uv_len.saturating_mul(2)
    } else {
        uv_len
    };
    let n = y.len().min(out.len()).min(max_n);
    for i in 0..n {
        let ci = if sx1 { i >> 1 } else { i };
        let yn = (f32::from(y[i]) - p.y_off) * p.y_scale;
        let cb = (f32::from(u[ci]) - p.c_mid) * p.c_scale;
        let cr = (f32::from(v[ci]) - p.c_mid) * p.c_scale;
        let r = yn + p.k_rcr * cr;
        let g = yn - p.k_gcb * cb - p.k_gcr * cr;
        let b = yn + p.k_bcb * cb;
        out[i] = [av1_yuv_to_u8(r), av1_yuv_to_u8(g), av1_yuv_to_u8(b)];
    }
}

#[inline]
pub(crate) fn av1_lpf_radius(filter_len: u8) -> Option<(usize, usize)> {
    match filter_len {
        4 => Some((2, 1)),
        6 => Some((3, 2)),
        8 => Some((4, 3)),
        16 => Some((7, 6)),
        _ => None,
    }
}

#[inline]
pub(crate) fn av1_lpf_sample_u8(plane: &mut [u8], base: usize, step: usize, p: Av1LpfParams) {
    let p1 = i32::from(plane[base - 2 * step]);
    let p0 = i32::from(plane[base - step]);
    let q0 = i32::from(plane[base]);
    let q1 = i32::from(plane[base + step]);
    let limit = i32::from(p.limit);
    let blimit = i32::from(p.blimit);
    if (p1 - p0).abs() > limit
        || (q1 - q0).abs() > limit
        || (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) > blimit
    {
        return;
    }
    let fl = p.filter_len;
    let (mut p2, mut q2, mut p3, mut q3) = (0, 0, 0, 0);
    if fl >= 6 {
        p2 = i32::from(plane[base - 3 * step]);
        q2 = i32::from(plane[base + 2 * step]);
        if (p2 - p1).abs() > limit || (q2 - q1).abs() > limit {
            return;
        }
    }
    if fl >= 8 {
        p3 = i32::from(plane[base - 4 * step]);
        q3 = i32::from(plane[base + 3 * step]);
        if (p3 - p2).abs() > limit || (q3 - q2).abs() > limit {
            return;
        }
    }
    let flat1 = if fl >= 6 {
        let ok = (p1 - p0).abs() <= 1
            && (q1 - q0).abs() <= 1
            && (p2 - p0).abs() <= 1
            && (q2 - q0).abs() <= 1;
        if ok && fl >= 8 {
            (p3 - p0).abs() <= 1 && (q3 - q0).abs() <= 1
        } else {
            ok
        }
    } else {
        false
    };
    if !flat1 {
        let thresh = i32::from(p.thresh);
        let hev = (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh;
        let f0 = if hev { (p1 - q1).clamp(-128, 127) } else { 0 };
        let f = (f0 + 3 * (q0 - p0)).clamp(-128, 127);
        let f1 = (f + 4).clamp(-128, 127) >> 3;
        let f2 = (f + 3).clamp(-128, 127) >> 3;
        plane[base] = (q0 - f1).clamp(0, 255) as u8;
        plane[base - step] = (p0 + f2).clamp(0, 255) as u8;
        if !hev {
            let fh = (f1 + 1) >> 1;
            plane[base + step] = (q1 - fh).clamp(0, 255) as u8;
            plane[base - 2 * step] = (p1 + fh).clamp(0, 255) as u8;
        }
        return;
    }
    if fl == 6 {
        plane[base - 2 * step] = ((3 * p2 + 2 * p1 + 2 * p0 + q0 + 4) >> 3) as u8;
        plane[base - step] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
        plane[base] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
        plane[base + step] = ((p0 + 2 * q0 + 2 * q1 + 3 * q2 + 4) >> 3) as u8;
        return;
    }
    if fl == 16 {
        let p4 = i32::from(plane[base - 5 * step]);
        let p5 = i32::from(plane[base - 6 * step]);
        let p6 = i32::from(plane[base - 7 * step]);
        let q4 = i32::from(plane[base + 4 * step]);
        let q5 = i32::from(plane[base + 5 * step]);
        let q6 = i32::from(plane[base + 6 * step]);
        if (p6 - p0).abs() <= 1
            && (q6 - q0).abs() <= 1
            && (p5 - p0).abs() <= 1
            && (q5 - q0).abs() <= 1
            && (p4 - p0).abs() <= 1
            && (q4 - q0).abs() <= 1
        {
            let pad = [
                p6, p6, p6, p6, p6, p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, q6, q6,
                q6, q6, q6,
            ];
            let mut win = 6 * p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0;
            for k in 0..12 {
                let center = pad[k + 5] + pad[k + 6] + pad[k + 7];
                let idx = if k < 6 {
                    base - (6 - k) * step
                } else {
                    base + (k - 6) * step
                };
                plane[idx] = ((win + center + 8) >> 4) as u8;
                if k < 11 {
                    win += pad[k + 13] - pad[k];
                }
            }
            return;
        }
    }
    let s0 = p3 + p2 + p1 + p0 + q0;
    let s1 = p2 + p1 + p0 + q0 + q1 + q2 + q3;
    plane[base - 3 * step] = ((2 * p3 + s0 + p2 + 4) >> 3) as u8;
    plane[base - 2 * step] = ((p3 + s0 + q1 + p1 + 4) >> 3) as u8;
    plane[base - step] = ((s0 + q1 + q2 + p0 + 4) >> 3) as u8;
    plane[base] = ((s1 + q0 + 4) >> 3) as u8;
    plane[base + step] = ((s1 - p2 + q3 + q1 + 4) >> 3) as u8;
    plane[base + 2 * step] = ((s1 - p2 - p1 + 2 * q3 + q2 + 4) >> 3) as u8;
}

/// Scalar reference for [`crate::av1_lpf_h_edge_u8`].
pub fn av1_lpf_h_edge_u8(
    plane: &mut [u8],
    base: usize,
    stride: usize,
    count: usize,
    p: Av1LpfParams,
) {
    let Some((pre, post)) = av1_lpf_radius(p.filter_len) else {
        return;
    };
    if count == 0 || stride < count {
        return;
    }
    let Some(pre_off) = pre.checked_mul(stride) else {
        return;
    };
    let Some(end) = post
        .checked_mul(stride)
        .and_then(|o| base.checked_add(o))
        .and_then(|o| o.checked_add(count))
    else {
        return;
    };
    if base < pre_off || end > plane.len() {
        return;
    }
    for k in 0..count {
        av1_lpf_sample_u8(plane, base + k, stride, p);
    }
}

/// Scalar reference for [`crate::av1_lpf_v_edge_u8`].
pub fn av1_lpf_v_edge_u8(
    plane: &mut [u8],
    base: usize,
    stride: usize,
    count: usize,
    p: Av1LpfParams,
) {
    let Some((pre, post)) = av1_lpf_radius(p.filter_len) else {
        return;
    };
    if count == 0 || stride < pre + post + 1 || base < pre {
        return;
    }
    let Some(end) = (count - 1)
        .checked_mul(stride)
        .and_then(|o| base.checked_add(o))
        .and_then(|o| o.checked_add(post + 1))
    else {
        return;
    };
    if end > plane.len() {
        return;
    }
    for k in 0..count {
        av1_lpf_sample_u8(plane, base + k * stride, 1, p);
    }
}

#[inline]
pub(crate) fn av1_cdef_valid(
    src_len: usize,
    dst_len: usize,
    stride: usize,
    base: usize,
    p: &Av1CdefParams,
) -> bool {
    let w = usize::from(p.w);
    let h = usize::from(p.h);
    if !matches!(w, 4 | 8) || !matches!(h, 4 | 8) || stride < w + 4 {
        return false;
    }
    let off_ok = |(dy, dx): (i8, i8)| (-2..=2).contains(&dy) && (-2..=2).contains(&dx);
    if !p.pri_offs.iter().copied().all(off_ok) || !p.sec_offs.iter().flatten().copied().all(off_ok)
    {
        return false;
    }
    let Some(pre) = stride.checked_mul(2).and_then(|o| o.checked_add(2)) else {
        return false;
    };
    let Some(src_end) = (h + 1)
        .checked_mul(stride)
        .and_then(|o| base.checked_add(o))
        .and_then(|o| o.checked_add(w + 2))
    else {
        return false;
    };
    let Some(dst_end) = (h - 1)
        .checked_mul(stride)
        .and_then(|o| base.checked_add(o))
        .and_then(|o| o.checked_add(w))
    else {
        return false;
    };
    base >= pre && src_end <= src_len && dst_end <= dst_len
}

#[inline(always)]
fn av1_cdef_constrain(diff: i32, thr: i32, adj: u32) -> i32 {
    let ad = diff.abs();
    let mag = (thr - (ad >> adj)).clamp(0, ad);
    if diff < 0 { -mag } else { mag }
}

/// Scalar reference for [`crate::av1_cdef_filter_interior_u8`].
pub fn av1_cdef_filter_interior_u8(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    base: usize,
    p: &Av1CdefParams,
) {
    if (p.pri_str == 0 && p.sec_str == 0) || !av1_cdef_valid(src.len(), dst.len(), stride, base, p)
    {
        return;
    }
    let w = usize::from(p.w);
    let h = usize::from(p.h);
    let st = stride as isize;
    let pri_str = i32::from(p.pri_str);
    let sec_str = i32::from(p.sec_str);
    let pri_adj = u32::from(p.pri_adj.min(31));
    let sec_adj = u32::from(p.sec_adj.min(31));
    let po = [
        isize::from(p.pri_offs[0].0) * st + isize::from(p.pri_offs[0].1),
        isize::from(p.pri_offs[1].0) * st + isize::from(p.pri_offs[1].1),
    ];
    let so = [
        [
            isize::from(p.sec_offs[0][0].0) * st + isize::from(p.sec_offs[0][0].1),
            isize::from(p.sec_offs[0][1].0) * st + isize::from(p.sec_offs[0][1].1),
        ],
        [
            isize::from(p.sec_offs[1][0].0) * st + isize::from(p.sec_offs[1][0].1),
            isize::from(p.sec_offs[1][1].0) * st + isize::from(p.sec_offs[1][1].1),
        ],
    ];
    for i in 0..h {
        let rb = base + i * stride;
        for j in 0..w {
            let c = (rb + j) as isize;
            let x = i32::from(src[rb + j]);
            let mut sum = 0i32;
            let mut mx = x;
            let mut mn = x;
            for k in 0..2 {
                let p0 = i32::from(src[(c - po[k]) as usize]);
                let p1 = i32::from(src[(c + po[k]) as usize]);
                mx = mx.max(p0).max(p1);
                mn = mn.min(p0).min(p1);
                if pri_str != 0 {
                    sum += i32::from(p.pri_taps[k])
                        * (av1_cdef_constrain(p0 - x, pri_str, pri_adj)
                            + av1_cdef_constrain(p1 - x, pri_str, pri_adj));
                }
                for o in so[k] {
                    let s0 = i32::from(src[(c - o) as usize]);
                    let s1 = i32::from(src[(c + o) as usize]);
                    mx = mx.max(s0).max(s1);
                    mn = mn.min(s0).min(s1);
                    if sec_str != 0 {
                        sum += i32::from(p.sec_taps[k])
                            * (av1_cdef_constrain(s0 - x, sec_str, sec_adj)
                                + av1_cdef_constrain(s1 - x, sec_str, sec_adj));
                    }
                }
            }
            dst[rb + j] = (x + ((8 + sum - i32::from(sum < 0)) >> 4)).clamp(mn, mx) as u8;
        }
    }
}

/// Scalar reference for [`crate::av1_intra_smooth_u8`].
pub fn av1_intra_smooth_u8(
    dst: &mut [u8],
    stride: usize,
    above: &[u8],
    left: &[u8],
    wx: &[u8],
    wy: &[u8],
    mode: Av1SmoothMode,
) {
    let w = above.len();
    let h = left.len();
    if !av1_rect_fits(dst.len(), stride, w, h) {
        return;
    }
    let bl = i32::from(left[h - 1]);
    let tr = i32::from(above[w - 1]);
    match mode {
        Av1SmoothMode::Both => {
            if wx.len() < w || wy.len() < h {
                return;
            }
            for i in 0..h {
                let sy = i32::from(wy[i]);
                let isy_bl = (256 - sy) * bl + 256;
                let li = i32::from(left[i]);
                let row = &mut dst[i * stride..i * stride + w];
                for j in 0..w {
                    let sx = i32::from(wx[j]);
                    row[j] = ((sy * i32::from(above[j]) + isy_bl + sx * li + (256 - sx) * tr) >> 9)
                        as u8;
                }
            }
        }
        Av1SmoothMode::Vert => {
            if wy.len() < h {
                return;
            }
            for i in 0..h {
                let sy = i32::from(wy[i]);
                let isy_bl = (256 - sy) * bl + 128;
                let row = &mut dst[i * stride..i * stride + w];
                for j in 0..w {
                    row[j] = ((sy * i32::from(above[j]) + isy_bl) >> 8) as u8;
                }
            }
        }
        Av1SmoothMode::Horiz => {
            if wx.len() < w {
                return;
            }
            for i in 0..h {
                let li = i32::from(left[i]);
                let row = &mut dst[i * stride..i * stride + w];
                for j in 0..w {
                    let sx = i32::from(wx[j]);
                    row[j] = ((sx * li + (256 - sx) * tr + 128) >> 8) as u8;
                }
            }
        }
    }
}

/// Scalar reference for [`crate::av1_intra_paeth_u8`].
pub fn av1_intra_paeth_u8(dst: &mut [u8], stride: usize, above: &[u8], left: &[u8], tl: u8) {
    let w = above.len();
    let h = left.len();
    if !av1_rect_fits(dst.len(), stride, w, h) {
        return;
    }
    let tli = i32::from(tl);
    for (i, &lu) in left.iter().enumerate() {
        let li = i32::from(lu);
        let pt = (li - tli).abs();
        let row = &mut dst[i * stride..i * stride + w];
        for (d, &au) in row.iter_mut().zip(above) {
            let ai = i32::from(au);
            let pl = (ai - tli).abs();
            let ptl = (ai + li - 2 * tli).abs();
            *d = if pl <= pt && pl <= ptl {
                lu
            } else if pt <= ptl {
                au
            } else {
                tl
            };
        }
    }
}

/// Scalar reference for [`crate::av1_cdf4_step`].
#[inline]
pub fn av1_cdf4_step<const UPDATE: bool>(
    cdf: &mut [u16; 5],
    range: u32,
    val: u32,
) -> (usize, u32, u32) {
    let rng = range & 0xFFFF;
    let v_in = val & 0xFFFF;
    let r = rng >> 8;
    let mut prev = rng;
    let mut cur = 0u32;
    let mut sym = 3usize;
    for (i, &ci) in cdf[..3].iter().enumerate() {
        let f = 32768u32.saturating_sub(u32::from(ci));
        let v = ((r * (f >> 6)) >> 1) + 4 * ((3 - i) as u32);
        if v_in >= v {
            cur = v;
            sym = i;
            break;
        }
        prev = v;
    }
    if UPDATE {
        let count = cdf[4];
        let rate = 5 + u32::from(count.min(32) >> 4);
        for (i, entry) in cdf[..3].iter_mut().enumerate() {
            let c = u32::from(*entry);
            *entry = if i < sym {
                c - (c >> rate)
            } else {
                c + (32768u32.saturating_sub(c) >> rate)
            } as u16;
        }
        cdf[4] = count + u16::from(count < 32);
    }
    (sym, prev, cur)
}

/// Scalar reference for [`crate::av1_cdf_step`].
#[inline]
pub fn av1_cdf_step(cdf: &mut [u16], range: u32, val: u32, update: bool) -> (usize, u32, u32) {
    let rng = range & 0xFFFF;
    if cdf.len() < 3 {
        return (0, rng, 0);
    }
    let v_in = val & 0xFFFF;
    let n = cdf.len() - 1;
    let m = n - 1;
    let r = rng >> 8;
    let mut prev = rng;
    let mut cur = 0u32;
    let mut sym = m;
    for (i, &ci) in cdf[..m].iter().enumerate() {
        let f = 32768u32.saturating_sub(u32::from(ci));
        let v = ((r * (f >> 6)) >> 1).saturating_add(4u32.saturating_mul((m - i) as u32));
        if v_in >= v {
            cur = v;
            sym = i;
            break;
        }
        prev = v;
    }
    if update {
        let count = cdf[n];
        let rate = 4 + u32::from(count.min(32) >> 4) + u32::from(n >= 4);
        let (lo, hi) = cdf[..m].split_at_mut(sym);
        for entry in lo {
            let c = u32::from(*entry);
            *entry = (c - (c >> rate)) as u16;
        }
        for entry in hi {
            let c = u32::from(*entry);
            *entry = (c + (32768u32.saturating_sub(c) >> rate)) as u16;
        }
        cdf[n] = count + u16::from(count < 32);
    }
    (sym, prev, cur)
}

/// Scalar reference for [`crate::tiff_unpredict_horizontal_row`].
pub fn tiff_unpredict_horizontal_row(
    row: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    if stride_samples == 0 {
        return;
    }
    match bytes_per_sample {
        1 => {
            for i in stride_samples..row.len() {
                row[i] = row[i].wrapping_add(row[i - stride_samples]);
            }
        }
        2 => {
            let samples = row.as_chunks_mut::<2>().0;
            for i in stride_samples..samples.len() {
                let prev = u16::from_ne_bytes(samples[i - stride_samples]);
                let cur = u16::from_ne_bytes(samples[i]);
                samples[i] = cur.wrapping_add(prev).to_ne_bytes();
            }
        }
        4 => {
            let samples = row.as_chunks_mut::<4>().0;
            for i in stride_samples..samples.len() {
                let prev = u32::from_ne_bytes(samples[i - stride_samples]);
                let cur = u32::from_ne_bytes(samples[i]);
                samples[i] = cur.wrapping_add(prev).to_ne_bytes();
            }
        }
        _ => {}
    }
}

/// Scalar reference for [`crate::tiff_predict_horizontal_row`].
pub fn tiff_predict_horizontal_row(row: &mut [u8], bytes_per_sample: usize, stride_samples: usize) {
    if stride_samples == 0 {
        return;
    }
    match bytes_per_sample {
        1 => {
            for i in (stride_samples..row.len()).rev() {
                row[i] = row[i].wrapping_sub(row[i - stride_samples]);
            }
        }
        2 => {
            let samples = row.as_chunks_mut::<2>().0;
            for i in (stride_samples..samples.len()).rev() {
                let prev = u16::from_ne_bytes(samples[i - stride_samples]);
                let cur = u16::from_ne_bytes(samples[i]);
                samples[i] = cur.wrapping_sub(prev).to_ne_bytes();
            }
        }
        4 => {
            let samples = row.as_chunks_mut::<4>().0;
            for i in (stride_samples..samples.len()).rev() {
                let prev = u32::from_ne_bytes(samples[i - stride_samples]);
                let cur = u32::from_ne_bytes(samples[i]);
                samples[i] = cur.wrapping_sub(prev).to_ne_bytes();
            }
        }
        _ => {}
    }
}

/// Scalar reference for [`crate::tiff_unpredict_fp_row`].
pub fn tiff_unpredict_fp_row(
    row: &mut [u8],
    scratch: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    let n = row.len();
    if stride_samples == 0
        || n == 0
        || !matches!(bytes_per_sample, 2..=4)
        || !n.is_multiple_of(bytes_per_sample)
        || scratch.len() < n
    {
        return;
    }
    let tmp = &mut scratch[..n];
    tmp.copy_from_slice(row);
    tiff_unpredict_horizontal_row(tmp, 1, stride_samples);
    let row_samples = n / bytes_per_sample;
    match bytes_per_sample {
        2 => {
            let p0 = &tmp[..row_samples];
            let p1 = &tmp[row_samples..n];
            for (s, dst) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                *dst = u16::from_be_bytes([p0[s], p1[s]]).to_ne_bytes();
            }
        }
        3 => {
            let p0 = &tmp[..row_samples];
            let p1 = &tmp[row_samples..2 * row_samples];
            let p2 = &tmp[2 * row_samples..n];
            for (s, dst) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *dst = if cfg!(target_endian = "big") {
                    [p0[s], p1[s], p2[s]]
                } else {
                    [p2[s], p1[s], p0[s]]
                };
            }
        }
        4 => {
            let p0 = &tmp[..row_samples];
            let p1 = &tmp[row_samples..2 * row_samples];
            let p2 = &tmp[2 * row_samples..3 * row_samples];
            let p3 = &tmp[3 * row_samples..n];
            for (s, dst) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *dst = u32::from_be_bytes([p0[s], p1[s], p2[s], p3[s]]).to_ne_bytes();
            }
        }
        _ => {}
    }
}

/// Scalar reference for [`crate::tiff_predict_fp_row`].
pub fn tiff_predict_fp_row(
    row: &mut [u8],
    scratch: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    let n = row.len();
    if stride_samples == 0
        || n == 0
        || !matches!(bytes_per_sample, 2..=4)
        || !n.is_multiple_of(bytes_per_sample)
        || scratch.len() < n
    {
        return;
    }
    let tmp = &mut scratch[..n];
    let row_samples = n / bytes_per_sample;
    match bytes_per_sample {
        2 => {
            let (p0, p1) = tmp.split_at_mut(row_samples);
            for (s, src) in row.as_chunks::<2>().0.iter().enumerate() {
                let be = u16::from_ne_bytes(*src).to_be_bytes();
                p0[s] = be[0];
                p1[s] = be[1];
            }
        }
        3 => {
            let (p0, rest) = tmp.split_at_mut(row_samples);
            let (p1, p2) = rest.split_at_mut(row_samples);
            for (s, src) in row.as_chunks::<3>().0.iter().enumerate() {
                if cfg!(target_endian = "big") {
                    p0[s] = src[0];
                    p1[s] = src[1];
                    p2[s] = src[2];
                } else {
                    p0[s] = src[2];
                    p1[s] = src[1];
                    p2[s] = src[0];
                }
            }
        }
        4 => {
            let (p0, rest) = tmp.split_at_mut(row_samples);
            let (p1, rest) = rest.split_at_mut(row_samples);
            let (p2, p3) = rest.split_at_mut(row_samples);
            for (s, src) in row.as_chunks::<4>().0.iter().enumerate() {
                let be = u32::from_ne_bytes(*src).to_be_bytes();
                p0[s] = be[0];
                p1[s] = be[1];
                p2[s] = be[2];
                p3[s] = be[3];
            }
        }
        _ => {}
    }
    let head = stride_samples.min(n);
    row[..head].copy_from_slice(&tmp[..head]);
    for i in head..n {
        row[i] = tmp[i].wrapping_sub(tmp[i - stride_samples]);
    }
}

#[inline]
pub(crate) fn dng_clamp_finite_f32(v: f32, max_sample: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, max_sample)
    }
}

/// Scalar reference for [`crate::dng_fix_vignette_radial_row_f32`].
pub fn dng_fix_vignette_radial_row_f32(
    row: &mut [f32],
    dx2: &[f64],
    dy2: f64,
    coeffs: &[f64; 5],
    planes: usize,
    max_sample: f32,
) {
    if planes == 0 || max_sample.is_nan() || max_sample < 0.0 {
        return;
    }
    let n = dx2.len().min(row.len() / planes);
    let max_f64 = f64::from(max_sample);
    for (x, &dx2_x) in dx2[..n].iter().enumerate() {
        let r2 = dx2_x + dy2;
        let g64 = 1.0
            + r2 * (coeffs[0]
                + r2 * (coeffs[1] + r2 * (coeffs[2] + r2 * (coeffs[3] + r2 * coeffs[4]))));
        let g = if g64.is_finite() {
            g64.clamp(0.0, max_f64) as f32
        } else if g64.is_sign_positive() {
            max_sample
        } else {
            0.0
        };
        let px = &mut row[x * planes..(x + 1) * planes];
        for v in px {
            *v = dng_clamp_finite_f32(*v * g, max_sample);
        }
    }
}

/// Scalar reference for [`crate::dng_gain_map_span_f32`].
pub fn dng_gain_map_span_f32(row: &mut [f32], fx: &[f32], params: &[f32; 6], stride: usize) {
    let [g00, dg0, g01, dg1, fy, max_sample] = *params;
    if stride == 0 || row.is_empty() || max_sample.is_nan() || max_sample < 0.0 {
        return;
    }
    let max_n = (row.len() - 1) / stride + 1;
    let n = fx.len().min(max_n);
    for (i, &f) in fx[..n].iter().enumerate() {
        let top = g00 + f * dg0;
        let bot = g01 + f * dg1;
        let gain = top + fy * (bot - top);
        let v = &mut row[i * stride];
        *v = dng_clamp_finite_f32(*v * gain, max_sample);
    }
}

#[inline]
fn xtrans_clamp_finite_f32(v: f64) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, f64::from(f32::MAX)) as f32
    } else {
        0.0
    }
}

#[inline]
fn xtrans_offset_in_bounds(len: usize, start: usize, last: usize, off: isize) -> bool {
    start.checked_add_signed(off).is_some_and(|i| i < len)
        && last.checked_add_signed(off).is_some_and(|i| i < len)
}

pub(crate) fn xtrans_green_bounds_ok(
    plane_len: usize,
    start: usize,
    count: usize,
    dirs: &[[f64; 5]],
    dir_offs: &[[isize; 4]],
    out_len: usize,
    out_stride: usize,
) -> bool {
    if count == 0 || out_stride == 0 || dirs.is_empty() || dirs.len() != dir_offs.len() {
        return false;
    }
    let Some(span) = (count - 1).checked_mul(6) else {
        return false;
    };
    let Some(last) = start.checked_add(span) else {
        return false;
    };
    if last >= plane_len {
        return false;
    }
    let Some(out_last) = (count - 1).checked_mul(out_stride) else {
        return false;
    };
    if out_last >= out_len {
        return false;
    }
    for (d, o) in dirs.iter().zip(dir_offs) {
        if !xtrans_offset_in_bounds(plane_len, start, last, o[0])
            || !xtrans_offset_in_bounds(plane_len, start, last, o[1])
        {
            return false;
        }
        if d[3] != 0.0 && !xtrans_offset_in_bounds(plane_len, start, last, o[2]) {
            return false;
        }
        if d[4] != 0.0 && !xtrans_offset_in_bounds(plane_len, start, last, o[3]) {
            return false;
        }
    }
    true
}

pub(crate) fn xtrans_chroma_bounds_ok(
    plane_len: usize,
    green_len: usize,
    layout: &[usize; 4],
    tap_offs: &[[isize; 2]],
    tap_d2: &[f64],
    out_len: usize,
) -> bool {
    let [plane_start, green_start, count, out_stride] = *layout;
    if count == 0 || out_stride == 0 || tap_offs.is_empty() || tap_offs.len() != tap_d2.len() {
        return false;
    }
    let Some(span) = (count - 1).checked_mul(6) else {
        return false;
    };
    let Some(p_last) = plane_start.checked_add(span) else {
        return false;
    };
    let Some(g_last) = green_start.checked_add(span) else {
        return false;
    };
    if p_last >= plane_len || g_last >= green_len {
        return false;
    }
    let Some(out_last) = (count - 1).checked_mul(out_stride) else {
        return false;
    };
    if out_last >= out_len {
        return false;
    }
    for &[po, go] in tap_offs {
        if !xtrans_offset_in_bounds(plane_len, plane_start, p_last, po)
            || !xtrans_offset_in_bounds(green_len, green_start, g_last, go)
        {
            return false;
        }
    }
    true
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
pub(crate) fn xtrans_green_params_fast(dirs: &[[f64; 5]]) -> bool {
    dirs.len() <= 64
        && dirs.iter().all(|&[t, span_step, dist_pen, cn, cp]| {
            (0.0..=1.0).contains(&t)
                && (1e-3..=1e6).contains(&span_step)
                && (1e-3..=1e6).contains(&dist_pen)
                && (cn == 0.0 || (1e-3..=1e6).contains(&cn))
                && (cp == 0.0 || (1e-3..=1e6).contains(&cp))
        })
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
pub(crate) fn xtrans_chroma_params_fast(tap_d2: &[f64]) -> bool {
    tap_d2.len() <= 64 && tap_d2.iter().all(|&d2| (1e-3..=1e6).contains(&d2))
}

#[inline]
fn xtrans_rcd_chroma_est(c_n: f64, g_n: f64, g_c: f64) -> f64 {
    const EPS: f64 = 1e-5;
    if g_c == g_n {
        return c_n;
    }
    let ratio = c_n * (g_c + EPS) / (g_n + EPS);
    let cap = c_n + 2.0 * (g_c - g_n).max(0.0);
    if !cap.is_finite() {
        return cap;
    }
    if cap < 0.0 {
        return 0.0;
    }
    if ratio.is_finite() {
        ratio.clamp(0.0, cap)
    } else {
        cap
    }
}

/// Scalar reference for [`crate::xtrans_green_phase_f32`].
pub fn xtrans_green_phase_f32(
    plane: &[f32],
    start: usize,
    count: usize,
    dirs: &[[f64; 5]],
    dir_offs: &[[isize; 4]],
    out: &mut [f32],
    out_stride: usize,
) -> bool {
    const EPS_SQ: f64 = 1e-8;
    if count == 0 {
        return true;
    }
    if !xtrans_green_bounds_ok(
        plane.len(),
        start,
        count,
        dirs,
        dir_offs,
        out.len(),
        out_stride,
    ) {
        return false;
    }
    let mut all_resolved = true;
    for i in 0..count {
        let idx = start + i * 6;
        let c = f64::from(plane[idx]);
        let mut base: Option<f64> = None;
        let mut diff_sum = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for (d, o) in dirs.iter().zip(dir_offs) {
            let [t, span_step, dist_penalty, cn_step, cp_step] = *d;
            let g_neg = f64::from(plane[idx.wrapping_add_signed(o[0])]);
            let g_pos = f64::from(plane[idx.wrapping_add_signed(o[1])]);
            let g_est = g_neg + (g_pos - g_neg) * t;
            let mut grad = (g_pos - g_neg).abs() / span_step;
            if cn_step != 0.0 {
                let cn = f64::from(plane[idx.wrapping_add_signed(o[2])]);
                grad += 0.5 * (c - cn).abs() / cn_step;
            }
            if cp_step != 0.0 {
                let cp = f64::from(plane[idx.wrapping_add_signed(o[3])]);
                grad += 0.5 * (c - cp).abs() / cp_step;
            }
            let weight = 1.0 / (dist_penalty * (grad * grad + EPS_SQ));
            if !g_est.is_finite() || !weight.is_finite() || weight <= 0.0 {
                continue;
            }
            let b = *base.get_or_insert(g_est);
            diff_sum += weight * (g_est - b);
            w_sum += weight;
        }
        if let Some(b) = base {
            out[i * out_stride] = if w_sum <= 0.0 || !w_sum.is_finite() {
                xtrans_clamp_finite_f32(b)
            } else {
                xtrans_clamp_finite_f32(b + diff_sum / w_sum)
            };
        } else {
            all_resolved = false;
        }
    }
    all_resolved
}

/// Scalar reference for [`crate::xtrans_chroma_phase_f32`].
pub fn xtrans_chroma_phase_f32(
    plane: &[f32],
    green: &[f32],
    layout: &[usize; 4],
    tap_offs: &[[isize; 2]],
    tap_d2: &[f64],
    out: &mut [f32],
) -> bool {
    const CHROMA_EPS_SQ: f64 = 1e-6;
    let [plane_start, green_start, count, out_stride] = *layout;
    if count == 0 {
        return true;
    }
    if !xtrans_chroma_bounds_ok(
        plane.len(),
        green.len(),
        layout,
        tap_offs,
        tap_d2,
        out.len(),
    ) {
        return false;
    }
    let mut all_resolved = true;
    for i in 0..count {
        let p_idx = plane_start + i * 6;
        let g_idx = green_start + i * 6;
        let g_c = f64::from(green[g_idx]);
        let mut base: Option<f64> = None;
        let mut diff_sum = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for (&[po, go], &d2) in tap_offs.iter().zip(tap_d2) {
            let c_n = f64::from(plane[p_idx.wrapping_add_signed(po)]);
            let g_n = f64::from(green[g_idx.wrapping_add_signed(go)]);
            let g_diff = (g_c - g_n).abs();
            let est = xtrans_rcd_chroma_est(c_n, g_n, g_c);
            let weight = 1.0 / (d2 * (g_diff * g_diff + CHROMA_EPS_SQ));
            if !est.is_finite() || !weight.is_finite() || weight <= 0.0 {
                continue;
            }
            let b = *base.get_or_insert(est);
            diff_sum += weight * (est - b);
            w_sum += weight;
        }
        if let Some(b) = base {
            out[i * out_stride] = if w_sum <= 0.0 || !w_sum.is_finite() {
                xtrans_clamp_finite_f32(b)
            } else {
                xtrans_clamp_finite_f32(b + diff_sum / w_sum)
            };
        } else {
            all_resolved = false;
        }
    }
    all_resolved
}

pub(crate) const AV1_PCDF4_G_MASK: u64 = 0x3FF | (0x3FF << 20) | (0x3FF << 40);
pub(crate) const AV1_PCDF4_MIN_P2: u64 = 24 | (16 << 20) | (8 << 40);
pub(crate) const AV1_PCDF4_D_MASK: u64 = 0x7FF | (0x7FF << 20) | (0x7FF << 40);
pub(crate) const AV1_PCDF4_TOP_ALL: u64 = 0x8000 | (0x8000 << 20) | (0x8000 << 40);
pub(crate) static AV1_PCDF4_SYM_MASK: [u64; 4] = [0, (1 << 20) - 1, (1 << 40) - 1, (1 << 60) - 1];

#[cold]
#[inline(never)]
pub(crate) fn av1_msac_refill_slow(
    data: &[u8],
    byte_pos: &mut usize,
    eof_bits: &mut i64,
    dif: u64,
    cnt: i32,
) -> (u64, i32) {
    let shift = (48 - cnt).clamp(0, 63) as u32;
    let nbytes = (shift >> 3) as usize;
    let mut acc = 0u64;
    for _ in 0..nbytes {
        let b = if let Some(&raw) = data.get(*byte_pos) {
            *byte_pos += 1;
            !raw
        } else {
            *eof_bits = eof_bits.saturating_add(8);
            0xFF
        };
        acc = (acc << 8) | u64::from(b);
    }
    let take = (nbytes as u32) * 8;
    (dif | acc.wrapping_shl(shift - take), cnt + take as i32)
}

#[cold]
#[inline(never)]
pub(crate) fn av1_msac_refill(
    data: &[u8],
    byte_pos: &mut usize,
    eof_bits: &mut i64,
    dif: u64,
    cnt: i32,
) -> (u64, i32) {
    let shift = (48 - cnt) as u32;
    if shift <= 63
        && let Some(chunk) = data.get(*byte_pos..).and_then(|s| s.first_chunk::<8>())
    {
        let w = u64::from_be_bytes(*chunk);
        let nbytes = (shift >> 3) as usize;
        let take = (nbytes as u32) * 8;
        let inv = (!w) & u64::MAX.wrapping_shl(64 - take);
        *byte_pos += nbytes;
        (dif | inv.wrapping_shr(64 - shift), cnt + take as i32)
    } else {
        av1_msac_refill_slow(data, byte_pos, eof_bits, dif, cnt)
    }
}

#[inline(always)]
pub(crate) fn av1_sum_dc_ctx_scalar(src: &[u8]) -> i32 {
    match src.len() {
        1 => i32::from((src[0] as i8) >> 6),
        2 => i32::from((src[0] as i8) >> 6) + i32::from((src[1] as i8) >> 6),
        4 => {
            let w = u32::from_ne_bytes([src[0], src[1], src[2], src[3]]);
            let biased = ((w >> 6) & 0x0303_0303) ^ 0x0202_0202;
            ((biased.wrapping_mul(0x0101_0101) >> 24) as i32) - 8
        }
        8 => {
            let w = u64::from_ne_bytes([
                src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
            ]);
            let biased = ((w >> 6) & 0x0303_0303_0303_0303) ^ 0x0202_0202_0202_0202;
            ((biased.wrapping_mul(0x0101_0101_0101_0101) >> 56) as i32) - 16
        }
        _ => {
            let mut ds = 0i32;
            for &b in src {
                ds += i32::from((b as i8) >> 6);
            }
            ds
        }
    }
}

#[inline(always)]
pub(crate) fn av1_step_bool(dif: &mut u64, rng: &mut u32, cnt: &mut i32) -> bool {
    let s2 = (*rng & !0xFF).wrapping_add(8);
    let split64 = u64::from(s2) << 47;
    let d = *dif;
    let bit = d < split64;
    let nr = core::hint::select_unpredictable(bit, s2, (*rng << 1).wrapping_sub(s2));
    let nd = core::hint::select_unpredictable(bit, d, d.wrapping_sub(split64));
    if nr.wrapping_sub(32768) < 32768 {
        *rng = nr;
        *dif = nd << 1;
        *cnt -= 1;
    } else if nr < 32768 {
        *rng = nr << 1;
        *dif = nd << 2;
        *cnt -= 2;
    } else {
        *rng = nr >> 1;
        *dif = nd;
    }
    bit
}

#[inline(always)]
pub(crate) fn av1_step_packed4_scalar<const UPDATE: bool>(
    cdf: &mut u64,
    dif: &mut u64,
    rng: &mut u32,
    cnt: &mut i32,
) -> usize {
    use core::hint::select_unpredictable;
    let raw = *cdf;
    let r0 = *rng;
    let val = (*dif >> 48) as u32;
    let g = (raw >> 6) & AV1_PCDF4_G_MASK;
    let p = g
        .wrapping_mul(u64::from(r0 >> 8))
        .wrapping_add(AV1_PCDF4_MIN_P2);
    let v0 = ((p >> 1) as u32) & 0xFFFF;
    let v1 = ((p >> 21) as u32) & 0xFFFF;
    let v2 = ((p >> 41) as u32) & 0xFFFF;
    let b0 = val < v0;
    let b1 = val < v1;
    let b2 = val < v2;
    let p01 = select_unpredictable(b0, v0, r0);
    let c01 = select_unpredictable(b0, v1, v0);
    let p23 = select_unpredictable(b2, v2, v1);
    let c23 = select_unpredictable(b2, 0, v2);
    let prev = select_unpredictable(b1, p23, p01);
    let cur = select_unpredictable(b1, c23, c01);
    let nr = prev.wrapping_sub(cur);
    let bits = (nr.leading_zeros() ^ 16) & 15;
    *rng = nr.wrapping_shl(bits);
    *dif = dif.wrapping_sub(u64::from(cur) << 48).wrapping_shl(bits);
    *cnt -= bits as i32;
    let sym = usize::from(b0) + usize::from(b1) + usize::from(b2);
    if UPDATE {
        let rate = 5 + ((raw >> 62) as u32);
        let d_hi = raw.wrapping_shr(rate) & AV1_PCDF4_D_MASK;
        let d_lo = AV1_PCDF4_TOP_ALL.wrapping_sub(raw).wrapping_shr(rate) & AV1_PCDF4_D_MASK;
        let inc = ((!raw) & (1u64 << 63)) >> 5;
        let upd_hi = raw.wrapping_sub(d_hi).wrapping_add(inc);
        let delta = d_hi.wrapping_add(d_lo);
        *cdf = upd_hi.wrapping_add(delta & AV1_PCDF4_SYM_MASK[sym & 3]);
    }
    sym
}

#[cold]
#[inline(never)]
pub(crate) fn av1_read_golomb(msac: &mut crate::Av1MsacState, data: &[u8]) -> Option<i32> {
    let mut length = 0u32;
    loop {
        length += 1;
        let b = av1_step_bool(&mut msac.dif, &mut msac.range, &mut msac.cnt);
        if msac.cnt < 0 {
            let (d, c) = av1_msac_refill(
                data,
                &mut msac.byte_pos,
                &mut msac.eof_bits,
                msac.dif,
                msac.cnt,
            );
            msac.dif = d;
            msac.cnt = c;
        }
        if b {
            break;
        }
        if length >= 20 {
            return None;
        }
    }
    let mut x = 1i32;
    for _ in 0..(length - 1) {
        let b = av1_step_bool(&mut msac.dif, &mut msac.range, &mut msac.cnt);
        if msac.cnt < 0 {
            let (d, c) = av1_msac_refill(
                data,
                &mut msac.byte_pos,
                &mut msac.eof_bits,
                msac.dif,
                msac.cnt,
            );
            msac.dif = d;
            msac.cnt = c;
        }
        x = (x << 1) | i32::from(b);
    }
    Some(x + 14)
}

#[inline(always)]
pub(crate) fn av1_coeffs_2d_valid(
    msac: &crate::Av1MsacState,
    scan: &[u32],
    p: crate::Av1Coeffs2dParams,
) -> bool {
    !scan.is_empty()
        && scan.len() <= 1024
        && (32768..=65535).contains(&msac.range)
        && (0..=48).contains(&msac.cnt)
        && p.dc_q <= 2048
        && p.ac_q <= 2048
        && p.dq_shift <= 31
}

/// Map two packed 4-bit-per-row anti-diagonals (`d1 = d + 1`, `d2 = d + 2`, each nibble
/// `level.min(3) in 0..=3`) to `m = ((sum + 1) >> 1).min(4)` for all 16 rows of diagonal `d`.
#[inline(always)]
pub(crate) fn av1_diag_m_u64(d1: u64, d2: u64) -> u64 {
    // Max nibble sum is `5 * 3 = 15 <= 0xF`, so no carry crosses a 4-bit lane.
    let s = d1
        .wrapping_add(d1 >> 4)
        .wrapping_add(d2)
        .wrapping_add(d2 >> 4)
        .wrapping_add(d2 >> 8);
    let hi = s & 0x8888_8888_8888_8888;
    let mask = hi - (hi >> 3);
    let cl = (s | mask) & 0x7777_7777_7777_7777;
    ((cl + 0x1111_1111_1111_1111) >> 1) & 0x7777_7777_7777_7777
}

#[cold]
#[inline(never)]
pub(crate) fn av1_read_br_cold<const UPDATE: bool>(
    data: &[u8],
    pos: &mut (usize, i64),
    mut dif: u64,
    mut rng: u32,
    mut cnt: i32,
    cdf: &mut u64,
) -> (u64, u64) {
    let mut add = 0i32;
    for _ in 0..4 {
        let br = av1_step_packed4_scalar::<UPDATE>(cdf, &mut dif, &mut rng, &mut cnt) as i32;
        if cnt < 0 {
            let (nd, nc) = av1_msac_refill(data, &mut pos.0, &mut pos.1, dif, cnt);
            dif = nd;
            cnt = nc;
        }
        add += br;
        if br < 3 {
            break;
        }
    }
    let meta = u64::from(rng & 0xFFFF) | (u64::from(cnt as u16) << 16) | ((add as u64) << 32);
    (dif, meta)
}

#[inline(always)]
pub(crate) fn av1_step_bin<const UPDATE: bool>(
    cdf: &mut [u16; 3],
    dif: &mut u64,
    rng: &mut u32,
    cnt: &mut i32,
) -> bool {
    use core::hint::select_unpredictable;
    let cur_p = u32::from(cdf[0]);
    let f = 32768u32.wrapping_sub(cur_p);
    let split = (((*rng >> 8).wrapping_mul(f >> 6)) >> 1) + 4;
    let split64 = u64::from(split) << 48;
    let d = *dif;
    let bit = d < split64;
    let nr = select_unpredictable(bit, split, rng.wrapping_sub(split));
    let nd = select_unpredictable(bit, d, d.wrapping_sub(split64));
    let bits = (nr.leading_zeros() ^ 16) & 15;
    *rng = nr.wrapping_shl(bits);
    *dif = nd.wrapping_shl(bits);
    *cnt -= bits as i32;
    if UPDATE {
        let count = cdf[2];
        let rate = 4 + u32::from(count >> 4).min(2);
        cdf[0] = select_unpredictable(
            bit,
            cur_p.wrapping_sub(cur_p >> rate),
            cur_p.wrapping_add(f >> rate),
        ) as u16;
        cdf[2] = count + u16::from(count < 32);
    }
    bit
}

#[cold]
#[inline(never)]
fn av1_rollback_ac<const DIAG: bool>(
    levels: &mut [u8; 36 * 64],
    coeffs16: &mut [i16; 1024],
    nz: &[u32; 1024],
    k: usize,
    ac_end: usize,
    dc_clear: Option<usize>,
) {
    if !DIAG {
        for &rw in &nz[..k] {
            levels[((rw >> 10) as usize) & 0x7FF] = 0;
        }
    }
    for &rw in &nz[k + 1..ac_end] {
        coeffs16[(rw & 0x3FF) as usize] = 0;
    }
    if let Some(dc_pos) = dc_clear {
        coeffs16[dc_pos] = 0;
    }
}

#[inline(always)]
pub(crate) fn av1_decode_coeffs_2d_core<const UPDATE: bool, const DIAG: bool, F, S, C>(
    msac: &mut crate::Av1MsacState,
    data: &[u8],
    cdfs: crate::Av1Coeffs2dCdfs<'_>,
    bufs: crate::Av1Coeffs2dBufs<'_>,
    scan: &[u32],
    p: crate::Av1Coeffs2dParams,
    (mut step4, sum_dc, cdf_step): (F, S, C),
) -> Option<crate::Av1Coeffs2dOut>
where
    F: FnMut(&mut u64, &mut u64, &mut u32, &mut i32) -> usize,
    S: Fn(&[u8]) -> i32,
    C: Fn(&mut [u16], u32, u32, bool) -> (usize, u32, u32),
{
    use core::hint::select_unpredictable;
    if !(3..=12).contains(&cdfs.eob_pt.len()) {
        return None;
    }
    let mut dif = msac.dif;
    let mut rng = msac.range;
    let mut cnt = msac.cnt;
    let mut pos_st = (msac.byte_pos, msac.eof_bits);
    let area = scan.len();
    let levels = bufs.levels;
    let nz = bufs.nz;
    let coeffs16 = bufs.coeffs16;

    macro_rules! maybe_refill {
        () => {
            if cnt < 0 {
                let (nd, nc) = av1_msac_refill(data, &mut pos_st.0, &mut pos_st.1, dif, cnt);
                dif = nd;
                cnt = nc;
            }
        };
    }

    macro_rules! read_br {
        ($cdf:expr) => {{
            let (nd, meta) = av1_read_br_cold::<UPDATE>(data, &mut pos_st, dif, rng, cnt, $cdf);
            dif = nd;
            rng = (meta as u32) & 0xFFFF;
            cnt = i32::from((meta >> 16) as i16);
            (meta >> 32) as i32
        }};
    }

    // Decode `eob_pt`, `eob_extra`, and trailing literal bits.
    let eob_pt = {
        let (sym, prev, cur) = cdf_step(cdfs.eob_pt, rng, (dif >> 48) as u32, UPDATE);
        let nr = prev.wrapping_sub(cur);
        let bits = (nr.leading_zeros() ^ 16) & 15;
        rng = nr.wrapping_shl(bits);
        dif = dif.wrapping_sub(u64::from(cur) << 48).wrapping_shl(bits);
        cnt -= bits as i32;
        maybe_refill!();
        1 + sym
    };
    let mut eob = if eob_pt < 2 {
        eob_pt
    } else {
        (1usize << (eob_pt - 2)) + 1
    };
    if eob_pt >= 3 {
        let sh0 = eob_pt - 3;
        if sh0 >= 9 {
            return None;
        }
        let b0 = av1_step_bin::<UPDATE>(&mut cdfs.eob_extra[sh0], &mut dif, &mut rng, &mut cnt);
        maybe_refill!();
        eob += usize::from(b0) << sh0;
        let mut lit = 0usize;
        for _ in 0..sh0 {
            let b = av1_step_bool(&mut dif, &mut rng, &mut cnt);
            maybe_refill!();
            lit = (lit << 1) | usize::from(b);
        }
        eob += lit;
    }
    if eob == 0 || eob > area {
        return None;
    }

    // `c == eob - 1` (3-symbol `coeff_base_eob`).
    let c_last = eob - 1;
    let eob_base_ctx = usize::from(c_last != 0)
        + usize::from(c_last > (area >> 3))
        + usize::from(c_last > (area >> 2));
    let eob_entry = scan[c_last];
    let mut eob_level = {
        let cdf = &mut cdfs.eob_base[eob_base_ctx];
        let r = rng >> 8;
        let val = (dif >> 48) as u32;
        let c0 = u32::from(cdf[0]);
        let c1 = u32::from(cdf[1]);
        let f0 = 32768u32.wrapping_sub(c0);
        let f1 = 32768u32.wrapping_sub(c1);
        let v0 = ((r.wrapping_mul(f0 >> 6)) >> 1) + 8;
        let v1 = ((r.wrapping_mul(f1 >> 6)) >> 1) + 4;
        let b0 = val < v0;
        let b1 = val < v1;
        let r0 = select_unpredictable(b0, v0.wrapping_sub(v1), rng.wrapping_sub(v0));
        let c0v = select_unpredictable(b0, v1, v0);
        let nr = select_unpredictable(b1, v1, r0);
        let cur = select_unpredictable(b1, 0, c0v);
        let bits = (nr.leading_zeros() ^ 16) & 15;
        rng = nr.wrapping_shl(bits);
        dif = dif.wrapping_sub(u64::from(cur) << 48).wrapping_shl(bits);
        cnt -= bits as i32;
        if UPDATE {
            let count = cdf[3];
            let rate = 4 + u32::from(count >> 4).min(2);
            cdf[0] =
                select_unpredictable(b0, c0.wrapping_sub(c0 >> rate), c0.wrapping_add(f0 >> rate))
                    as u16;
            cdf[1] =
                select_unpredictable(b1, c1.wrapping_sub(c1 >> rate), c1.wrapping_add(f1 >> rate))
                    as u16;
            cdf[3] = count + u16::from(count < 32);
        }
        maybe_refill!();
        (i32::from(b0) + i32::from(b1)) + 1
    };
    if eob_level > 2 {
        let br_ctx = if (eob_entry & 0x3FF) == 0 {
            0
        } else if (eob_entry & (1 << 29)) != 0 {
            14
        } else {
            7
        };
        eob_level += read_br!(&mut cdfs.br[br_ctx]);
    }

    let mut ac_end = 0usize;
    let dc_level: i32 = if eob == 1 {
        eob_level
    } else if DIAG {
        // Register-only anti-diagonal SWAR context (`row < 16`, 4 bits per row).
        // `d*` hold `level.min(3)`; `e*` hold `(level - 3).max(0)` (touched only on `sym == 3`).
        let eob_r4 = (eob_entry >> 14) & 0x3C;
        let mut d0 = (eob_level.min(3) as u64) << eob_r4;
        let mut d1 = 0u64;
        let mut d2 = 0u64;
        let mut e0 = ((eob_level - 3).max(0) as u64) << eob_r4;
        let mut e1 = 0u64;
        let mut e2 = 0u64;
        let mut m_all = 0u64;
        nz[0] = (eob_entry & 0x1F_FFFF) | ((eob_level as u32) << 24);
        ac_end = 1;
        {
            for &entry in scan[1..c_last].iter().rev() {
                if (entry & (1 << 30)) != 0 {
                    d2 = d1;
                    d1 = d0;
                    d0 = 0;
                    e2 = e1;
                    e1 = e0;
                    e0 = 0;
                    m_all = av1_diag_m_u64(d1, d2);
                }
                let r4 = (entry >> 14) & 0x3C;
                let ctx = (((entry >> 21) as usize) & 31) + (((m_all >> r4) as usize) & 7);
                let sym = step4(&mut cdfs.base[ctx], &mut dif, &mut rng, &mut cnt) & 3;
                maybe_refill!();
                d0 |= (sym as u64) << r4;
                let mut level = sym as i32;
                if sym > 2 {
                    let b1 = d1 + e1;
                    let b2 = d2 + e2;
                    let bs =
                        ((b1 >> r4) & 0xF) + (((b1 >> 4) >> r4) & 0xF) + (((b2 >> 4) >> r4) & 0xF);
                    let bm = (((bs + 1) >> 1) as usize).min(6);
                    let br_base = if (entry & (1 << 29)) != 0 { 14 } else { 7 };
                    let add = read_br!(&mut cdfs.br[bm + br_base]);
                    e0 |= (add as u64) << r4;
                    level += add;
                }
                nz[ac_end & 1023] = (entry & 0x1F_FFFF) | ((level as u32) << 24);
                ac_end += usize::from(sym != 0);
            }
        }
        let mut dc = step4(&mut cdfs.base[0], &mut dif, &mut rng, &mut cnt) as i32;
        maybe_refill!();
        if dc > 2 {
            let (b1, b2) = if (scan[0] & (1 << 30)) != 0 {
                (d0 + e0, d1 + e1)
            } else {
                (d1 + e1, d2 + e2)
            };
            let bs = (b1 & 0xF) + ((b1 >> 4) & 0xF) + ((b2 >> 4) & 0xF);
            let bm = (((bs + 1) >> 1) as usize).min(6);
            dc += read_br!(&mut cdfs.br[bm]);
        }
        dc
    } else {
        let eob_lp = ((eob_entry >> 10) as usize) & 0x7FF;
        levels[eob_lp] = ((eob_level as u8) << 4) | (eob_level.min(3) as u8);
        nz[0] = (eob_entry & 0x1F_FFFF) | ((eob_level as u32) << 24);
        ac_end = 1;
        for &entry in scan[1..c_last].iter().rev() {
            let lp = ((entry >> 10) as usize) & 0x7FF;
            let s_far = u32::from(levels[lp + 2])
                + u32::from(levels[lp + 128])
                + u32::from(levels[lp + 65]);
            let s = s_far + (u32::from(levels[lp + 1]) + u32::from(levels[lp + 64]));
            let m = ((((s & 0x0F) + 1) >> 1) as usize).min(4);
            let ctx = (((entry >> 21) as usize) & 31) + m;
            let mut level = step4(&mut cdfs.base[ctx], &mut dif, &mut rng, &mut cnt) as i32;
            maybe_refill!();
            let packed = if level > 2 {
                let bs = u32::from(levels[lp + 1])
                    + u32::from(levels[lp + 64])
                    + u32::from(levels[lp + 65]);
                let bm = ((((bs >> 4) + 1) >> 1) as usize).min(6);
                let br_base = if (entry & (1 << 29)) != 0 { 14 } else { 7 };
                level += read_br!(&mut cdfs.br[bm + br_base]);
                ((level as u8) << 4) | 3
            } else {
                let lv = level as u8;
                (lv << 4) | lv
            };
            levels[lp] = packed;
            nz[ac_end & 1023] = (entry & 0x1F_FFFF) | ((level as u32) << 24);
            ac_end += usize::from(level != 0);
        }
        let mut dc = step4(&mut cdfs.base[0], &mut dif, &mut rng, &mut cnt) as i32;
        maybe_refill!();
        if dc > 2 {
            let bs = u32::from(levels[1]) + u32::from(levels[64]) + u32::from(levels[65]);
            let bm = ((((bs >> 4) + 1) >> 1) as usize).min(6);
            dc += read_br!(&mut cdfs.br[bm]);
        }
        dc
    };

    let dc_pos = (scan[0] & 0x3FF) as usize;
    let dq_shift = u32::from(p.dq_shift);
    let dc_q = i32::from(p.dc_q);
    let ac_q = i32::from(p.ac_q);
    let rect = p.rect_scale;
    let mut cul_level = 0i32;
    let mut dc_bits = 0u8;
    let has_dc = dc_level != 0;

    if has_dc {
        let ds = sum_dc(cdfs.above_ctx) + sum_dc(cdfs.left_ctx);
        let ctx = usize::from(ds < 0) + (usize::from(ds > 0) << 1);
        let sign = av1_step_bin::<UPDATE>(&mut cdfs.dc_sign[ctx], &mut dif, &mut rng, &mut cnt);
        maybe_refill!();
        let mut q = dc_level;
        let mut dq = if q > 14 {
            *msac = crate::Av1MsacState {
                dif,
                range: rng,
                cnt,
                byte_pos: pos_st.0,
                eof_bits: pos_st.1,
            };
            let Some(v) = av1_read_golomb(msac, data) else {
                if !DIAG {
                    for &w in &nz[..ac_end] {
                        levels[((w >> 10) as usize) & 0x7FF] = 0;
                    }
                }
                return None;
            };
            dif = msac.dif;
            rng = msac.range;
            cnt = msac.cnt;
            pos_st = (msac.byte_pos, msac.eof_bits);
            if dc_pos == 0 && v > 0 {
                dc_bits = if sign { 0xC0 } else { 0x40 };
            }
            q = v & 0xFFFFF;
            let mag = (((q as u32) * (dc_q as u32)) & 0xFF_FFFF) >> dq_shift;
            (if sign { -(mag as i32) } else { mag as i32 }).clamp(-32768, 32767)
        } else {
            if dc_pos == 0 {
                dc_bits = if sign { 0xC0 } else { 0x40 };
            }
            let mag = (q * dc_q) >> dq_shift;
            select_unpredictable(sign, -mag, mag)
        };
        if rect {
            dq = (dq * 2896 + 2048) >> 12;
        }
        coeffs16[dc_pos] = dq as i16;
        cul_level = q;
    }

    let mut max_lp = 0usize;
    let mut max_c = 0usize;
    macro_rules! ac_signs {
        ($rect:expr) => {
            for k in (0..ac_end).rev() {
                let w = nz[k];
                let pos = (w & 0x3FF) as usize;
                let lp = ((w >> 10) as usize) & 0x7FF;
                let mut q = (w >> 24) as i32;
                if !DIAG {
                    levels[lp] = 0;
                }
                max_lp = max_lp.max(lp);
                max_c = max_c.max(lp & 31);
                let sign = av1_step_bool(&mut dif, &mut rng, &mut cnt);
                maybe_refill!();
                let mut dq = if q > 14 {
                    *msac = crate::Av1MsacState {
                        dif,
                        range: rng,
                        cnt,
                        byte_pos: pos_st.0,
                        eof_bits: pos_st.1,
                    };
                    let Some(v) = av1_read_golomb(msac, data) else {
                        av1_rollback_ac::<DIAG>(
                            levels,
                            coeffs16,
                            nz,
                            k,
                            ac_end,
                            has_dc.then_some(dc_pos),
                        );
                        return None;
                    };
                    dif = msac.dif;
                    rng = msac.range;
                    cnt = msac.cnt;
                    pos_st = (msac.byte_pos, msac.eof_bits);
                    q = v & 0xFFFFF;
                    let mag = (((q as u32) * (ac_q as u32)) & 0xFF_FFFF) >> dq_shift;
                    (if sign { -(mag as i32) } else { mag as i32 }).clamp(-32768, 32767)
                } else {
                    let mag = (q * ac_q) >> dq_shift;
                    select_unpredictable(sign, -mag, mag)
                };
                if $rect {
                    dq = (dq * 2896 + 2048) >> 12;
                }
                coeffs16[pos] = dq as i16;
                cul_level += q;
            }
        };
    }
    if rect {
        ac_signs!(true);
    } else {
        ac_signs!(false);
    }

    *msac = crate::Av1MsacState {
        dif,
        range: rng,
        cnt,
        byte_pos: pos_st.0,
        eof_bits: pos_st.1,
    };
    Some(crate::Av1Coeffs2dOut {
        ac_cnt: ac_end as u16,
        has_dc,
        max_nz_row: ((max_lp >> 6) + 1) as u8,
        max_nz_col: (max_c + 1) as u8,
        ctx_byte: (cul_level.min(63) as u8) | dc_bits,
    })
}

/// Scalar reference implementation of [`crate::av1_decode_coeffs_2d`].
pub fn av1_decode_coeffs_2d(
    msac: &mut crate::Av1MsacState,
    data: &[u8],
    cdfs: crate::Av1Coeffs2dCdfs<'_>,
    bufs: crate::Av1Coeffs2dBufs<'_>,
    scan: &[u32],
    p: crate::Av1Coeffs2dParams,
) -> Option<crate::Av1Coeffs2dOut> {
    if !av1_coeffs_2d_valid(msac, scan, p) {
        return None;
    }
    let ops_u = (
        av1_step_packed4_scalar::<true>,
        av1_sum_dc_ctx_scalar,
        av1_cdf_step,
    );
    let ops_n = (
        av1_step_packed4_scalar::<false>,
        av1_sum_dc_ctx_scalar,
        av1_cdf_step,
    );
    match (p.update_cdf, p.diag_h16) {
        (true, true) => {
            av1_decode_coeffs_2d_core::<true, true, _, _, _>(msac, data, cdfs, bufs, scan, p, ops_u)
        }
        (true, false) => av1_decode_coeffs_2d_core::<true, false, _, _, _>(
            msac, data, cdfs, bufs, scan, p, ops_u,
        ),
        (false, true) => av1_decode_coeffs_2d_core::<false, true, _, _, _>(
            msac, data, cdfs, bufs, scan, p, ops_n,
        ),
        (false, false) => av1_decode_coeffs_2d_core::<false, false, _, _, _>(
            msac, data, cdfs, bufs, scan, p, ops_n,
        ),
    }
}

#[inline(always)]
pub(crate) fn av1_txb_sq_valid(
    msac: &crate::Av1MsacState,
    eob_pt_len: usize,
    plane_len: usize,
    scan: &[u32],
    p: crate::Av1TxbSqParams,
) -> bool {
    let (n, area, elen) = match p.log2 {
        3 => (8usize, 64usize, 8usize),
        4 => (16usize, 256usize, 10usize),
        _ => return false,
    };
    if scan.len() != area
        || eob_pt_len != elen
        || !(32768..=65535).contains(&msac.range)
        || !(0..=48).contains(&msac.cnt)
        || p.dc_q[0] > 2048
        || p.ac_q[0] > 2048
        || (p.pair_off != 0 && (p.dc_q[1] > 2048 || p.ac_q[1] > 2048))
        || p.stride < n
        || p.stride > (usize::MAX >> 6)
    {
        return false;
    }
    if p.fast_dc && p.off < p.stride {
        return false;
    }
    let last_off = match p.off.checked_add(p.pair_off) {
        Some(v) => v,
        None => return false,
    };
    let span = (n - 1) * p.stride + n;
    last_off
        .checked_add(span)
        .is_some_and(|end| end <= plane_len)
}

#[inline]
fn av1_decode_txb_sq_u8_impl<const USE_DISPATCH: bool>(
    msac: &mut crate::Av1MsacState,
    data: &[u8],
    cdfs: crate::Av1TxbSqCdfs<'_>,
    (nz, coeffs16): (&mut [u32; 1024], &mut [i16; 1024]),
    plane: &mut [u8],
    scan: &[u32],
    p: crate::Av1TxbSqParams,
) -> Option<(u8, u8)> {
    if !av1_txb_sq_valid(msac, cdfs.eob_pt.len(), plane.len(), scan, p) {
        return None;
    }
    let n = 1usize << p.log2;
    let ctx_len = n >> 2;
    let row_shift = p.log2 - 2; // 1 for 8x8, 2 for 16x16
    let count = if p.pair_off != 0 { 2usize } else { 1usize };
    let mut levels = [0u8; 36 * 64];
    let mut res16 = [0i16; 4096];
    let mut ctx_out = [0u8; 2];
    let dc_val = |buf: &[u8], off: usize| -> u8 {
        let mut sum = 0u32;
        for &b in &buf[off - p.stride..off - p.stride + n] {
            sum += u32::from(b);
        }
        for r in 0..n {
            sum += u32::from(buf[off + r * p.stride - 1]);
        }
        ((sum + n as u32) >> (p.log2 + 1)) as u8
    };
    for (idx, ctx_slot) in ctx_out.iter_mut().enumerate().take(count) {
        let off = p.off + if idx == 1 { p.pair_off } else { 0 };
        let ab = p.above[idx].to_le_bytes();
        let lb = p.left[idx].to_le_bytes();
        let a_sl = &ab[..ctx_len];
        let l_sl = &lb[..ctx_len];
        if p.read_skip {
            let a_nz = a_sl.iter().any(|&b| b != 0);
            let l_nz = l_sl.iter().any(|&b| b != 0);
            let az = 7 + usize::from(a_nz) + usize::from(l_nz);
            let skip = if p.update_cdf {
                av1_step_bin::<true>(
                    &mut cdfs.txb_skip[az],
                    &mut msac.dif,
                    &mut msac.range,
                    &mut msac.cnt,
                )
            } else {
                av1_step_bin::<false>(
                    &mut cdfs.txb_skip[az],
                    &mut msac.dif,
                    &mut msac.range,
                    &mut msac.cnt,
                )
            };
            if msac.cnt < 0 {
                let (nd, nc) = av1_msac_refill(
                    data,
                    &mut msac.byte_pos,
                    &mut msac.eof_bits,
                    msac.dif,
                    msac.cnt,
                );
                msac.dif = nd;
                msac.cnt = nc;
            }
            if skip {
                if p.fast_dc {
                    let v = dc_val(plane, off);
                    for r in 0..n {
                        plane[off + r * p.stride..off + r * p.stride + n].fill(v);
                    }
                }
                *ctx_slot = 0;
                continue;
            }
        }
        let cc = crate::Av1Coeffs2dCdfs {
            eob_pt: cdfs.eob_pt,
            eob_extra: cdfs.eob_extra,
            eob_base: cdfs.eob_base,
            base: cdfs.base,
            br: cdfs.br,
            dc_sign: cdfs.dc_sign,
            above_ctx: a_sl,
            left_ctx: l_sl,
        };
        let cb = crate::Av1Coeffs2dBufs {
            levels: &mut levels,
            nz,
            coeffs16,
        };
        let cp = crate::Av1Coeffs2dParams {
            dc_q: p.dc_q[idx],
            ac_q: p.ac_q[idx],
            dq_shift: 0,
            rect_scale: false,
            update_cdf: p.update_cdf,
            diag_h16: true,
        };
        let out = if USE_DISPATCH {
            crate::av1_decode_coeffs_2d(msac, data, cc, cb, scan, cp)?
        } else {
            av1_decode_coeffs_2d(msac, data, cc, cb, scan, cp)?
        };
        *ctx_slot = out.ctx_byte;
        let nr = usize::from(out.max_nz_row);
        let nc = usize::from(out.max_nz_col);
        if nr == 1 && nc == 1 {
            let v = i32::from(coeffs16[0]);
            coeffs16[0] = 0;
            let r0 = (v * 2896 + 2048) >> 12;
            let r1 = (r0 + (1 << (row_shift - 1))) >> row_shift;
            let dc = (((r1 * 2896 + 2048) >> 12) + 8) >> 4;
            if p.fast_dc {
                let val = (i32::from(dc_val(plane, off)) + dc).clamp(0, 255) as u8;
                for r in 0..n {
                    plane[off + r * p.stride..off + r * p.stride + n].fill(val);
                }
            } else if dc != 0 {
                av1_add_dc_u8(&mut plane[off..], p.stride, n, n, dc as i16);
            }
        } else {
            let tp = Av1InvTxParams {
                log2_w: p.log2,
                log2_h: p.log2,
                row_kind: Av1Tx1d::Dct,
                col_kind: Av1Tx1d::Dct,
                flip_ud: false,
                flip_lr: false,
                row_shift,
                max_nz_row: out.max_nz_row,
                max_nz_col: out.max_nz_col,
            };
            let span = nr * n;
            if p.fast_dc {
                let base = dc_val(plane, off);
                if USE_DISPATCH {
                    crate::av1_inv_tx_2d_dc_u8(
                        &coeffs16[..span],
                        &mut res16,
                        &mut plane[off..],
                        p.stride,
                        tp,
                        base,
                    );
                } else {
                    for r in 0..n {
                        plane[off + r * p.stride..off + r * p.stride + n].fill(base);
                    }
                    av1_inv_tx_2d_add_u8(
                        &coeffs16[..span],
                        &mut res16,
                        &mut plane[off..],
                        p.stride,
                        tp,
                    );
                }
            } else if USE_DISPATCH {
                crate::av1_inv_tx_2d_add_u8(
                    &coeffs16[..span],
                    &mut res16,
                    &mut plane[off..],
                    p.stride,
                    tp,
                );
            } else {
                av1_inv_tx_2d_add_u8(
                    &coeffs16[..span],
                    &mut res16,
                    &mut plane[off..],
                    p.stride,
                    tp,
                );
            }
            coeffs16[..n * n].fill(0);
        }
    }
    Some((ctx_out[0], ctx_out[1]))
}

/// Scalar reference implementation of [`crate::av1_decode_txb_sq_u8`].
pub fn av1_decode_txb_sq_u8(
    msac: &mut crate::Av1MsacState,
    data: &[u8],
    cdfs: crate::Av1TxbSqCdfs<'_>,
    scratch: (&mut [u32; 1024], &mut [i16; 1024]),
    plane: &mut [u8],
    scan: &[u32],
    p: crate::Av1TxbSqParams,
) -> Option<(u8, u8)> {
    av1_decode_txb_sq_u8_impl::<false>(msac, data, cdfs, scratch, plane, scan, p)
}

#[inline(never)]
pub(crate) fn av1_decode_txb_sq_u8_dispatch(
    msac: &mut crate::Av1MsacState,
    data: &[u8],
    cdfs: crate::Av1TxbSqCdfs<'_>,
    scratch: (&mut [u32; 1024], &mut [i16; 1024]),
    plane: &mut [u8],
    scan: &[u32],
    p: crate::Av1TxbSqParams,
) -> Option<(u8, u8)> {
    av1_decode_txb_sq_u8_impl::<true>(msac, data, cdfs, scratch, plane, scan, p)
}

/// Standard JPEG-LS 32-entry run-length exponent table used by CRX LL/HP subbands.
pub(crate) const CRX_J_TABLE: [u8; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];
pub(crate) const CRX_ESC_ZEROS: u32 = 41;
pub(crate) const CRX_ESC_BITS: u32 = 21;

#[inline(always)]
pub(crate) fn crx_inv53_even_at(l: &[i32], h: &[i32], has_left: bool, i: usize) -> i32 {
    let h_off = usize::from(has_left);
    let h_last = h.len() - 1;
    let hp = if has_left {
        h[i.min(h_last)]
    } else if i > 0 {
        h[(i - 1).min(h_last)]
    } else {
        h[0]
    };
    let hc = h[(i + h_off).min(h_last)];
    let d = (i64::from(hp) + i64::from(hc) + 2) >> 2;
    (i64::from(l[i]) - d).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

#[inline(always)]
pub(crate) fn crx_inv53_odd_sat(hi: i32, e0: i32, e1: i32) -> i32 {
    let avg = (i64::from(e0) + i64::from(e1)) >> 1;
    (i64::from(hi) + avg).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Scalar reference for [`crate::crx_inv53_h_i32`].
pub fn crx_inv53_h_i32(l: &[i32], h: &[i32], has_left: bool, out: &mut [i32]) {
    let n = out.len();
    let nl = n.div_ceil(2);
    if n == 0 || l.len() < nl {
        return;
    }
    if h.is_empty() {
        out[0] = l[0];
        return;
    }
    let h_off = usize::from(has_left);
    let nh = n / 2;
    let h_last = h.len() - 1;
    for i in 0..nl {
        out[2 * i] = crx_inv53_even_at(l, h, has_left, i);
    }
    let extra_e =
        (n.is_multiple_of(2) && l.len() > nl).then(|| crx_inv53_even_at(l, h, has_left, nl));
    for i in 0..nh {
        let e0 = out[2 * i];
        let e1 = if 2 * i + 2 < n {
            out[2 * i + 2]
        } else {
            extra_e.unwrap_or(e0)
        };
        let hi = h[(i + h_off).min(h_last)];
        out[2 * i + 1] = crx_inv53_odd_sat(hi, e0, e1);
    }
}

/// Scalar reference for [`crate::crx_inv53_v_even_i32`].
pub fn crx_inv53_v_even_i32(lo: &[i32], hp: &[i32], hc: &[i32], dst: &mut [i32]) {
    let n = lo.len().min(hp.len()).min(hc.len()).min(dst.len());
    for x in 0..n {
        let dv = (i64::from(hp[x]) + i64::from(hc[x]) + 2) >> 2;
        dst[x] = (i64::from(lo[x]) - dv).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    }
}

/// Scalar reference for [`crate::crx_inv53_v_odd_i32`].
pub fn crx_inv53_v_odd_i32(hi: &[i32], e0: &[i32], e1: &[i32], dst: &mut [i32]) {
    let n = hi.len().min(e0.len()).min(e1.len()).min(dst.len());
    for x in 0..n {
        dst[x] = crx_inv53_odd_sat(hi[x], e0[x], e1[x]);
    }
}

/// Scalar reference for [`crate::crx_dequant_row_i32`].
pub fn crx_dequant_row_i32(row: &mut [i32], step: i32) {
    if step == 1 {
        return;
    }
    if step == 0 {
        row.fill(0);
        return;
    }
    for v in row.iter_mut() {
        *v = v.saturating_mul(step);
    }
}

/// Scalar reference for [`crate::crx_dequant_qp_row_i32`].
pub fn crx_dequant_qp_row_i32(row: &mut [i32], steps: &[i32], x_shift: u32) {
    if steps.is_empty() {
        return;
    }
    let sh = x_shift.min(31);
    let last = steps.len() - 1;
    for (x, v) in row.iter_mut().enumerate() {
        *v = v.saturating_mul(steps[(x >> sh).min(last)]);
    }
}

/// Scalar reference for [`crate::crx_clamp_i32_to_u16`].
pub fn crx_clamp_i32_to_u16(src: &[i32], dst: &mut [u16], max_val: u16) -> bool {
    let n = src.len().min(dst.len());
    let mv = i32::from(max_val);
    let mut ok = true;
    for (d, &v) in dst[..n].iter_mut().zip(src[..n].iter()) {
        ok &= (v as u32) <= (mv as u32);
        *d = v.clamp(0, mv) as u16;
    }
    ok
}

#[inline(always)]
pub(crate) fn crx_mask_buf(buf: u64, bits_left: u32) -> u64 {
    if bits_left == 0 {
        0
    } else {
        buf & (!0u64 << (64 - bits_left))
    }
}

#[inline(always)]
pub(crate) fn crx_pk_u64(k: u32, u: u64) -> u32 {
    let dec = u32::from(u < ((1u64 << k) >> 1));
    let q = u >> k;
    let nk = k - dec + u32::from(q > 2) + u32::from(q > 5);
    nk.min(15)
}

#[inline(always)]
pub(crate) fn crx_zz(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

#[inline(always)]
pub(crate) fn crx_med(a: i32, b: i32, c: i32) -> i32 {
    let lo = a.min(b);
    let hi = a.max(b);
    lo.wrapping_add(hi).wrapping_sub(c.clamp(lo, hi))
}

#[inline(always)]
pub(crate) fn crx_refill_exact(src: &[u8], pos: &mut usize, buf: &mut u64, bl: &mut u32) {
    if *bl <= 56 {
        if let Some(chunk) = src.get(*pos..*pos + 8) {
            let word = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let take = (64 - *bl) >> 3;
            let added = take * 8;
            let masked = word & (!0u64 << (64 - added));
            *buf |= masked >> *bl;
            *pos += take as usize;
            *bl += added;
            return;
        }
        while *bl <= 56 && *pos < src.len() {
            *buf |= u64::from(src[*pos]) << (56 - *bl);
            *pos += 1;
            *bl += 8;
        }
    }
}

#[inline(always)]
pub(crate) fn crx_read_bits_exact(
    src: &[u8],
    pos: &mut usize,
    buf: &mut u64,
    bl: &mut u32,
    n: u32,
) -> Option<u32> {
    if n == 0 {
        return Some(0);
    }
    if *bl < n {
        crx_refill_exact(src, pos, buf, bl);
        if *bl < n {
            return None;
        }
    }
    let v = (*buf >> (64 - n)) as u32;
    *buf <<= n;
    *bl -= n;
    Some(v)
}

#[cold]
#[inline(never)]
pub(crate) fn crx_read_gr_slow(
    src: &[u8],
    pos: &mut usize,
    buf: &mut u64,
    bl: &mut u32,
    k: u32,
) -> Option<u32> {
    *buf = crx_mask_buf(*buf, *bl);
    let mut z = buf.leading_zeros();
    if z >= *bl && *bl <= CRX_ESC_ZEROS {
        crx_refill_exact(src, pos, buf, bl);
        z = buf.leading_zeros();
    }
    if z > CRX_ESC_ZEROS || z >= *bl {
        return None;
    }
    let take = z + 1;
    *buf <<= take;
    *bl -= take;
    if z == CRX_ESC_ZEROS {
        crx_read_bits_exact(src, pos, buf, bl, CRX_ESC_BITS)
    } else {
        let rem = crx_read_bits_exact(src, pos, buf, bl, k)?;
        Some((z << k) | rem)
    }
}

#[inline(always)]
pub(crate) fn crx_read_run_exact(
    src: &[u8],
    pos: &mut usize,
    buf: &mut u64,
    bl: &mut u32,
    x: usize,
    pw: usize,
    sp: &mut u32,
) -> Option<usize> {
    if crx_read_bits_exact(src, pos, buf, bl, 1)? == 0 {
        return Some(0);
    }
    let mut run = 1usize;
    while x + run < pw {
        if crx_read_bits_exact(src, pos, buf, bl, 1)? != 0 {
            run += 1usize << CRX_J_TABLE[*sp as usize];
            if x + run <= pw && *sp < 31 {
                *sp += 1;
            }
            if x + run >= pw {
                return Some(pw - x);
            }
        } else {
            let jb = u32::from(CRX_J_TABLE[*sp as usize]);
            if jb > 0 {
                run += crx_read_bits_exact(src, pos, buf, bl, jb)? as usize;
            }
            if *sp > 0 {
                *sp -= 1;
            }
            break;
        }
    }
    if x + run > pw { None } else { Some(run) }
}

#[inline(always)]
pub(crate) fn crx_state_valid(src: &[u8], st: &crate::CrxBitState) -> bool {
    st.pos <= src.len() && st.bits_left <= 64 && st.k <= 15 && st.sp < 32
}

/// Finish decoding one CRX LL row starting at column `start_x` using exact masked bit reads.
pub(crate) fn crx_decode_ll_row_tail(
    src: &[u8],
    st: &mut crate::CrxBitState,
    prev: Option<&[i32]>,
    out: &mut [i32],
    init: i32,
    start_x: usize,
) -> bool {
    let pw = out.len();
    let mut pos = st.pos;
    let mut bl = st.bits_left;
    let mut buf = crx_mask_buf(st.buf, bl);
    let mut k = st.k;
    let mut u = st.u;
    let mut sp = st.sp;
    let mut x = start_x;
    let mut ended_in_run = false;
    while x < pw {
        let (l, t, nw, ne) = if x == 0 {
            let t0 = prev.map_or(init, |r| r[0]);
            let ne0 = match prev {
                Some(r) if pw > 1 => r[1],
                _ => t0,
            };
            (t0, t0, t0, ne0)
        } else {
            let l = out[x - 1];
            match prev {
                Some(r) => {
                    let t = r[x];
                    let nw = r[x - 1];
                    let ne = if x + 1 < pw { r[x + 1] } else { t };
                    let mix = u64::from(u >> 1) + u64::from(t.abs_diff(nw));
                    k = crx_pk_u64(k, mix);
                    (l, t, nw, ne)
                }
                None => {
                    k = crx_pk_u64(k, u64::from(u));
                    (l, init, init, init)
                }
            }
        };
        let run = if l == t && t == ne && x + 1 < pw {
            let Some(r) = crx_read_run_exact(src, &mut pos, &mut buf, &mut bl, x, pw, &mut sp)
            else {
                return false;
            };
            r
        } else {
            0
        };
        let pr = if run > 0 {
            out[x..x + run].fill(l);
            x += run;
            if x >= pw {
                ended_in_run = true;
                break;
            }
            prev.map_or(init, |r| r[x])
        } else {
            crx_med(l, t, nw)
        };
        let Some(uv) = crx_read_gr_slow(src, &mut pos, &mut buf, &mut bl, k) else {
            return false;
        };
        u = uv;
        out[x] = pr.saturating_add(crx_zz(u));
        x += 1;
    }
    if !ended_in_run {
        k = crx_pk_u64(k, u64::from(u));
    }
    *st = crate::CrxBitState {
        pos,
        buf: crx_mask_buf(buf, bl),
        bits_left: bl,
        k,
        u,
        sp,
    };
    true
}

/// Scalar reference for [`crate::crx_decode_ll_row`].
pub fn crx_decode_ll_row(
    src: &[u8],
    st: &mut crate::CrxBitState,
    prev: &[i32],
    out: &mut [i32],
    init: i32,
) -> bool {
    let pw = out.len();
    if !crx_state_valid(src, st) || (!prev.is_empty() && prev.len() < pw) {
        return false;
    }
    let r0 = (!prev.is_empty()).then(|| &prev[..pw]);
    crx_decode_ll_row_tail(src, st, r0, out, init, 0)
}

/// Scalar reference for [`crate::crx_decode_ll_row_pair`].
pub fn crx_decode_ll_row_pair(
    a: crate::CrxLlRowStream<'_>,
    b: crate::CrxLlRowStream<'_>,
    init: i32,
) -> bool {
    crx_decode_ll_row(a.src, a.state, a.prev, a.out, init)
        && crx_decode_ll_row(b.src, b.state, b.prev, b.out, init)
}

/// Finish decoding one CRX HP row starting at column `start_x` using exact masked bit reads.
pub(crate) fn crx_decode_hp_row_tail(
    src: &[u8],
    st: &mut crate::CrxBitState,
    ctx_prev: Option<&[u8]>,
    ctx_cur: &mut [u8],
    out: &mut [i32],
    start_x: usize,
) -> bool {
    let pw = out.len();
    let mut pos = st.pos;
    let mut bl = st.bits_left;
    let mut buf = crx_mask_buf(st.buf, bl);
    let mut k = st.k;
    let mut sp = st.sp;
    let mut x = start_x;
    while x < pw {
        let nz = if x == 0 {
            match ctx_prev {
                Some(cp) => cp[0] | if pw > 1 { cp[1] } else { cp[0] },
                None => 0,
            }
        } else {
            let l_nz = ctx_cur[x - 1];
            match ctx_prev {
                Some(cp) => l_nz | cp[x] | if x + 1 < pw { cp[x + 1] } else { cp[x] },
                None => l_nz,
            }
        };
        let in_rle = (nz & 0x80) == 0 && x + 1 < pw;
        if in_rle {
            let Some(run) = crx_read_run_exact(src, &mut pos, &mut buf, &mut bl, x, pw, &mut sp)
            else {
                return false;
            };
            if run > 0 {
                out[x..x + run].fill(0);
                ctx_cur[x..x + run].fill(0);
                x += run;
                if x >= pw {
                    break;
                }
            }
        }
        let Some(ur) = crx_read_gr_slow(src, &mut pos, &mut buf, &mut bl, k) else {
            return false;
        };
        let v = crx_zz(ur.saturating_add(u32::from(in_rle)));
        out[x] = v;
        k = crx_pk_u64(k, u64::from(ur));
        if let Some(cp) = ctx_prev
            && x + 1 < pw
        {
            k += u32::from(u32::from(cp[x + 1] & 0x0F) >= k + 2);
        }
        ctx_cur[x] = (k as u8) | (u8::from(v != 0) << 7);
        x += 1;
    }
    *st = crate::CrxBitState {
        pos,
        buf: crx_mask_buf(buf, bl),
        bits_left: bl,
        k,
        u: st.u,
        sp,
    };
    true
}

/// Scalar reference for [`crate::crx_decode_hp_row`].
pub fn crx_decode_hp_row(
    src: &[u8],
    st: &mut crate::CrxBitState,
    ctx_prev: &[u8],
    ctx_cur: &mut [u8],
    out: &mut [i32],
    has_prev: bool,
) -> bool {
    let pw = out.len();
    if !crx_state_valid(src, st) || ctx_cur.len() < pw || (has_prev && ctx_prev.len() < pw) {
        return false;
    }
    let cp = has_prev.then(|| &ctx_prev[..pw]);
    crx_decode_hp_row_tail(src, st, cp, &mut ctx_cur[..pw], out, 0)
}

/// Scalar reference for [`crate::rw2_unpack_lsb14_9_u16`].
pub fn rw2_unpack_lsb14_9_u16(src: &[u8], dst: &mut [u16]) -> usize {
    let (in_blks, _) = src.as_chunks::<16>();
    let (out_blks, _) = dst.as_chunks_mut::<9>();
    let n = in_blks.len().min(out_blks.len());
    for (inp, out) in in_blks[..n].iter().zip(out_blks[..n].iter_mut()) {
        let w = u128::from_le_bytes(*inp);
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = ((w >> (14 * i)) & 0x3FFF) as u16;
        }
    }
    n
}

#[inline]
fn rcd_safe_disc_f64(a: f64, b: f64) -> f64 {
    const EPS_SQ: f64 = 1e-12;
    let sum = a + b;
    if !sum.is_finite() || sum <= EPS_SQ {
        0.5
    } else {
        (a / sum).clamp(0.0, 1.0)
    }
}

#[inline]
fn rcd_green_ratio_f64(g_n: f64, c: f64, c_2: f64) -> f64 {
    const EPS: f64 = 1e-5;
    if c == c_2 {
        g_n
    } else {
        let ratio = (2.0 * (c + EPS)) / (c + c_2 + 2.0 * EPS);
        g_n * ratio
    }
}

/// Scalar reference for [`crate::bayer_rcd_vh_dir_row_f32`].
pub fn bayer_rcd_vh_dir_row_f32(rows: [&[f32]; 5], out: &mut [f32]) {
    let min_row = rows.iter().map(|r| r.len()).min().unwrap_or(0);
    let n = out.len().min(min_row.saturating_sub(4));
    let [rm2, rm1, r0, rp1, rp2] = rows;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        let x = i + 2;
        let c = f64::from(r0[x]);
        let n1 = f64::from(rm1[x]);
        let s1 = f64::from(rp1[x]);
        let w1 = f64::from(r0[x - 1]);
        let e1 = f64::from(r0[x + 1]);
        let n2 = f64::from(rm2[x]);
        let s2 = f64::from(rp2[x]);
        let w2 = f64::from(r0[x - 2]);
        let e2 = f64::from(r0[x + 2]);
        let nw = f64::from(rm1[x - 1]);
        let ne = f64::from(rm1[x + 1]);
        let sw = f64::from(rp1[x - 1]);
        let se = f64::from(rp1[x + 1]);

        let v_diff =
            (n1 - s1).abs() + (2.0 * c - n2 - s2).abs() + 0.5 * ((nw - sw).abs() + (ne - se).abs());
        let h_diff =
            (w1 - e1).abs() + (2.0 * c - w2 - e2).abs() + 0.5 * ((nw - ne).abs() + (sw - se).abs());
        let v_x = (c - 0.5 * (n1 + s1)).abs();
        let h_x = (c - 0.5 * (w1 + e1)).abs();
        let v_tie = (v_x - h_x).max(0.0);
        let h_tie = (h_x - v_x).max(0.0);
        let v_stat = v_diff * v_diff + 0.0625 * v_tie * v_tie;
        let h_stat = h_diff * h_diff + 0.0625 * h_tie * h_tie;
        *dst = rcd_safe_disc_f64(v_stat, h_stat) as f32;
    }
}

/// Scalar reference for [`crate::bayer_rcd_green_row_f32`].
pub fn bayer_rcd_green_row_f32(rows: [&[f32]; 7], vh_rows: [&[f32]; 3], out: &mut [f32]) {
    const EPS: f64 = 1e-5;
    let min_row = rows.iter().map(|r| r.len()).min().unwrap_or(0);
    let min_vh = vh_rows.iter().map(|r| r.len()).min().unwrap_or(0);
    let max_r = min_row.saturating_sub(5) / 2;
    let max_v = min_vh.saturating_sub(1) / 2;
    let n = out.len().min(max_r).min(max_v);
    let [rm3, rm2, rm1, r0, rp1, rp2, rp3] = rows;
    let [vm1, v0, vp1] = vh_rows;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        let x = 2 * i + 3;
        let vx = 2 * i + 1;
        let c = f64::from(r0[x]);
        let g_n = f64::from(rm1[x]);
        let g_s = f64::from(rp1[x]);
        let g_w = f64::from(r0[x - 1]);
        let g_e = f64::from(r0[x + 1]);
        let c_n2 = f64::from(rm2[x]);
        let c_s2 = f64::from(rp2[x]);
        let c_w2 = f64::from(r0[x - 2]);
        let c_e2 = f64::from(r0[x + 2]);
        let g_n3 = f64::from(rm3[x]);
        let g_s3 = f64::from(rp3[x]);
        let g_w3 = f64::from(r0[x - 3]);
        let g_e3 = f64::from(r0[x + 3]);

        let ns_mid = 0.5 * (g_n - g_s).abs();
        let we_mid = 0.5 * (g_w - g_e).abs();
        let n_grad = EPS + (c - c_n2).abs() + (g_n - g_n3).abs() + ns_mid;
        let s_grad = EPS + (c - c_s2).abs() + (g_s - g_s3).abs() + ns_mid;
        let w_grad = EPS + (c - c_w2).abs() + (g_w - g_w3).abs() + we_mid;
        let e_grad = EPS + (c - c_e2).abs() + (g_e - g_e3).abs() + we_mid;

        let n_est = rcd_green_ratio_f64(g_n, c, c_n2);
        let s_est = rcd_green_ratio_f64(g_s, c, c_s2);
        let w_est = rcd_green_ratio_f64(g_w, c, c_w2);
        let e_est = rcd_green_ratio_f64(g_e, c, c_e2);

        let v_est = n_est + (s_est - n_est) * rcd_safe_disc_f64(n_grad, s_grad);
        let h_est = w_est + (e_est - w_est) * rcd_safe_disc_f64(w_grad, e_grad);

        let vh = 0.5 * f64::from(v0[vx])
            + 0.125
                * (f64::from(vm1[vx])
                    + f64::from(vp1[vx])
                    + f64::from(v0[vx - 1])
                    + f64::from(v0[vx + 1]));
        let g = v_est + (h_est - v_est) * vh;
        *dst = if g.is_finite() {
            g.clamp(0.0, f64::from(f32::MAX)) as f32
        } else {
            0.0
        };
    }
}

/// Scalar reference for [`crate::bayer_amaze_hv_row_f32`].
pub fn bayer_amaze_hv_row_f32(
    rows: [&[f32]; 7],
    first_is_chroma: bool,
    cd_h: &mut [f32],
    cd_v: &mut [f32],
    dh: &mut [f32],
    dv: &mut [f32],
) {
    const EPS: f32 = 1.0e-5;
    const EPS_SQ: f32 = 1.0e-12;
    let min_row = rows.iter().map(|r| r.len()).min().unwrap_or(0);
    let n = cd_h
        .len()
        .min(cd_v.len())
        .min(dh.len())
        .min(dv.len())
        .min(min_row.saturating_sub(6));
    let [rm3, rm2, rm1, r0, rp1, rp2, rp3] = rows;
    let mut sign = if first_is_chroma { 1.0f32 } else { -1.0f32 };
    for i in 0..n {
        let x = i + 3;
        let c = r0[x];
        let w1 = r0[x - 1];
        let e1 = r0[x + 1];
        let w2 = r0[x - 2];
        let e2 = r0[x + 2];
        let w3 = r0[x - 3];
        let e3 = r0[x + 3];
        let n1 = rm1[x];
        let s1 = rp1[x];
        let n2 = rm2[x];
        let s2 = rp2[x];
        let n3 = rm3[x];
        let s3 = rp3[x];

        let we_abs = (w1 - e1).abs();
        let we_mid = 0.5 * we_abs;
        let gw = EPS + (c - w2).abs() + (w1 - w3).abs() + we_mid;
        let ge = EPS + (c - e2).abs() + (e1 - e3).abs() + we_mid;
        let sum_h = gw + ge;
        let t_h = if sum_h > EPS_SQ && sum_h <= f32::MAX {
            (gw / sum_h).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let est_w = w1 + 0.5 * (c - w2);
        let est_e = e1 + 0.5 * (c - e2);
        let ha_h = est_w + (est_e - est_w) * t_h;
        cd_h[i] = sign * (ha_h - c);
        dh[i] = we_abs + (c - 0.5 * (w2 + e2)).abs();

        let ns_abs = (n1 - s1).abs();
        let ns_mid = 0.5 * ns_abs;
        let gn = EPS + (c - n2).abs() + (n1 - n3).abs() + ns_mid;
        let gs = EPS + (c - s2).abs() + (s1 - s3).abs() + ns_mid;
        let sum_v = gn + gs;
        let t_v = if sum_v > EPS_SQ && sum_v <= f32::MAX {
            (gn / sum_v).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let est_n = n1 + 0.5 * (c - n2);
        let est_s = s1 + 0.5 * (c - s2);
        let ha_v = est_n + (est_s - est_n) * t_v;
        cd_v[i] = sign * (ha_v - c);
        dv[i] = ns_abs + (c - 0.5 * (n2 + s2)).abs();

        sign = -sign;
    }
}

/// Scalar reference for [`crate::bayer_amaze_var_row_f32`].
pub fn bayer_amaze_var_row_f32(
    cd_h_row: &[f32],
    cd_v_rows: [&[f32]; 5],
    eh: &mut [f32],
    ev: &mut [f32],
    mu_h: &mut [f32],
    mu_v: &mut [f32],
) {
    let min_v = cd_v_rows.iter().map(|r| r.len()).min().unwrap_or(0);
    let n = eh
        .len()
        .min(ev.len())
        .min(mu_h.len())
        .min(mu_v.len())
        .min(cd_h_row.len().saturating_sub(4))
        .min(min_v);
    let [vm2, vm1, v0, vp1, vp2] = cd_v_rows;
    for i in 0..n {
        let hm2 = cd_h_row[i];
        let hm1 = cd_h_row[i + 1];
        let h0 = cd_h_row[i + 2];
        let hp1 = cd_h_row[i + 3];
        let hp2 = cd_h_row[i + 4];
        mu_h[i] = 0.0625 * (hm2 + hp2) + 0.25 * (hm1 + hp1) + 0.375 * h0;
        eh[i] = (h0 - hm1).abs() + (h0 - hp1).abs() + 0.5 * ((hm1 - hm2).abs() + (hp1 - hp2).abs());

        let a = vm2[i];
        let b = vm1[i];
        let c = v0[i];
        let d = vp1[i];
        let e = vp2[i];
        mu_v[i] = 0.0625 * (a + e) + 0.25 * (b + d) + 0.375 * c;
        ev[i] = (c - b).abs() + (c - d).abs() + 0.5 * ((b - a).abs() + (d - e).abs());
    }
}

// ============================================================================
// Clean-room ISO/IEC 18181-1 JXL VarDCT kernels (FMA-free, bit-exact across ISAs)
// ============================================================================

/// Lee (1984) IDCT twiddles `0.5 / cos((i + 0.5) * pi / 4)`.
pub(crate) const JXL_INV_2COS_4: [f32; 2] = [0.541_196_1, 1.306_563];
/// Lee (1984) IDCT twiddles `0.5 / cos((i + 0.5) * pi / 8)`.
pub(crate) const JXL_INV_2COS_8: [f32; 4] = [0.509_795_6, 0.601_344_9, 0.899_976_2, 2.562_915_6];
/// Lee (1984) IDCT twiddles `0.5 / cos((i + 0.5) * pi / 16)`.
pub(crate) const JXL_INV_2COS_16: [f32; 8] = [
    0.502_419_3,
    0.522_498_6,
    0.566_944_06,
    0.646_821_8,
    0.788_154_6,
    1.060_677_7,
    1.722_447_1,
    5.101_148_6,
];
/// Lee (1984) IDCT twiddles `0.5 / cos((i + 0.5) * pi / 32)`.
pub(crate) const JXL_INV_2COS_32: [f32; 16] = [
    0.500_603,
    0.505_470_96,
    0.515_447_3,
    0.531_042_6,
    0.553_103_9,
    0.582_935,
    0.622_504_1,
    0.674_808_3,
    0.744_536_3,
    0.839_349_6,
    0.972_568_2,
    1.169_439_9,
    1.484_164_6,
    2.057_781,
    3.407_608_4,
    10.190_008,
];

/// ISO/IEC 18181-1 §J.2 EPF minimum active sigma threshold.
pub(crate) const JXL_EPF_MIN_SIGMA: f32 = 0.3;
/// ISO/IEC 18181-1 §J.2 EPF numerator `1.65 * (4 - 2 * sqrt(2))`.
pub(crate) const JXL_EPF_INV_SIGMA_NUM: f32 = 1.933_095_2;
/// ISO/IEC 18181-1 §J.2 4-neighbor cross offsets `(dy, dx)`.
pub(crate) const JXL_EPF_CROSS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
/// ISO/IEC 18181-1 §J.2 12-neighbor diamond offsets `(dy, dx)`.
pub(crate) const JXL_EPF_DIAMOND12: [(isize, isize); 12] = [
    (-2, 0),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -2),
    (0, -1),
    (0, 1),
    (0, 2),
    (1, -1),
    (1, 0),
    (1, 1),
    (2, 0),
];

#[inline]
fn jxl_idct_lee_4(x: [f32; 4]) -> [f32; 4] {
    let k = core::f32::consts::FRAC_1_SQRT_2;
    let eb = x[2] * k;
    let ev0 = x[0] + eb;
    let ev1 = x[0] - eb;
    let ob = (x[1] + x[3]) * k;
    let od0 = (x[1] + ob) * JXL_INV_2COS_4[0];
    let od1 = (x[1] - ob) * JXL_INV_2COS_4[1];
    [ev0 + od0, ev1 + od1, ev1 - od1, ev0 - od0]
}

#[inline]
fn jxl_idct_lee_8(x: [f32; 8]) -> [f32; 8] {
    let ev = jxl_idct_lee_4([x[0], x[2], x[4], x[6]]);
    let od = jxl_idct_lee_4([x[1], x[1] + x[3], x[3] + x[5], x[5] + x[7]]);
    let o0 = od[0] * JXL_INV_2COS_8[0];
    let o1 = od[1] * JXL_INV_2COS_8[1];
    let o2 = od[2] * JXL_INV_2COS_8[2];
    let o3 = od[3] * JXL_INV_2COS_8[3];
    [
        ev[0] + o0,
        ev[1] + o1,
        ev[2] + o2,
        ev[3] + o3,
        ev[3] - o3,
        ev[2] - o2,
        ev[1] - o1,
        ev[0] - o0,
    ]
}

#[inline]
fn jxl_idct_lee_16(x: [f32; 16]) -> [f32; 16] {
    let ev = jxl_idct_lee_8([x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14]]);
    let od = jxl_idct_lee_8([
        x[1],
        x[1] + x[3],
        x[3] + x[5],
        x[5] + x[7],
        x[7] + x[9],
        x[9] + x[11],
        x[11] + x[13],
        x[13] + x[15],
    ]);
    let mut out = [0.0f32; 16];
    for i in 0..8 {
        let o = od[i] * JXL_INV_2COS_16[i];
        out[i] = ev[i] + o;
        out[15 - i] = ev[i] - o;
    }
    out
}

#[inline]
fn jxl_idct_lee_32(x: [f32; 32]) -> [f32; 32] {
    let mut ev_in = [0.0f32; 16];
    let mut od_in = [0.0f32; 16];
    ev_in[0] = x[0];
    od_in[0] = x[1];
    for i in 1..16 {
        ev_in[i] = x[2 * i];
        od_in[i] = x[2 * i - 1] + x[2 * i + 1];
    }
    let ev = jxl_idct_lee_16(ev_in);
    let od = jxl_idct_lee_16(od_in);
    let mut out = [0.0f32; 32];
    for i in 0..16 {
        let o = od[i] * JXL_INV_2COS_32[i];
        out[i] = ev[i] + o;
        out[31 - i] = ev[i] - o;
    }
    out
}

#[inline]
fn jxl_idct_1d_8(v: [f32; 8]) -> [f32; 8] {
    let s = core::f32::consts::SQRT_2;
    jxl_idct_lee_8([
        v[0],
        v[1] * s,
        v[2] * s,
        v[3] * s,
        v[4] * s,
        v[5] * s,
        v[6] * s,
        v[7] * s,
    ])
}

#[inline]
fn jxl_idct_1d_16(mut v: [f32; 16]) -> [f32; 16] {
    let s = core::f32::consts::SQRT_2;
    for slot in &mut v[1..] {
        *slot *= s;
    }
    jxl_idct_lee_16(v)
}

#[inline]
fn jxl_idct_1d_32(mut v: [f32; 32]) -> [f32; 32] {
    let s = core::f32::consts::SQRT_2;
    for slot in &mut v[1..] {
        *slot *= s;
    }
    jxl_idct_lee_32(v)
}

/// Scalar reference for [`crate::jxl_idct_8x8_f32`].
pub fn jxl_idct_8x8_f32(block: &mut [f32; 64]) {
    for c in 0..8 {
        let col = jxl_idct_1d_8([
            block[c],
            block[8 + c],
            block[16 + c],
            block[24 + c],
            block[32 + c],
            block[40 + c],
            block[48 + c],
            block[56 + c],
        ]);
        for (r, &val) in col.iter().enumerate() {
            block[r * 8 + c] = val;
        }
    }
    for r in 0..8 {
        let base = r * 8;
        let row = jxl_idct_1d_8([
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
            block[base + 4],
            block[base + 5],
            block[base + 6],
            block[base + 7],
        ]);
        block[base..base + 8].copy_from_slice(&row);
    }
}

#[inline]
pub(crate) fn jxl_idct_dims_valid(len: usize, rows: usize, cols: usize) -> bool {
    matches!(rows, 8 | 16 | 32) && matches!(cols, 8 | 16 | 32) && len >= rows * cols
}

/// Scalar reference for [`crate::jxl_idct_2d_f32`].
pub fn jxl_idct_2d_f32(block: &mut [f32], rows: usize, cols: usize) {
    if !jxl_idct_dims_valid(block.len(), rows, cols) {
        return;
    }
    if rows == 8
        && cols == 8
        && let Ok(arr) = <&mut [f32; 64]>::try_from(&mut block[..64])
    {
        jxl_idct_8x8_f32(arr);
        return;
    }
    match rows {
        8 => {
            for c in 0..cols {
                let mut v = [0.0f32; 8];
                for (r, slot) in v.iter_mut().enumerate() {
                    *slot = block[r * cols + c];
                }
                let out = jxl_idct_1d_8(v);
                for (r, &val) in out.iter().enumerate() {
                    block[r * cols + c] = val;
                }
            }
        }
        16 => {
            for c in 0..cols {
                let mut v = [0.0f32; 16];
                for (r, slot) in v.iter_mut().enumerate() {
                    *slot = block[r * cols + c];
                }
                let out = jxl_idct_1d_16(v);
                for (r, &val) in out.iter().enumerate() {
                    block[r * cols + c] = val;
                }
            }
        }
        _ => {
            for c in 0..cols {
                let mut v = [0.0f32; 32];
                for (r, slot) in v.iter_mut().enumerate() {
                    *slot = block[r * cols + c];
                }
                let out = jxl_idct_1d_32(v);
                for (r, &val) in out.iter().enumerate() {
                    block[r * cols + c] = val;
                }
            }
        }
    }
    match cols {
        8 => {
            for r in 0..rows {
                let row = &mut block[r * 8..r * 8 + 8];
                let mut v = [0.0f32; 8];
                v.copy_from_slice(row);
                row.copy_from_slice(&jxl_idct_1d_8(v));
            }
        }
        16 => {
            for r in 0..rows {
                let row = &mut block[r * 16..r * 16 + 16];
                let mut v = [0.0f32; 16];
                v.copy_from_slice(row);
                row.copy_from_slice(&jxl_idct_1d_16(v));
            }
        }
        _ => {
            for r in 0..rows {
                let row = &mut block[r * 32..r * 32 + 32];
                let mut v = [0.0f32; 32];
                v.copy_from_slice(row);
                row.copy_from_slice(&jxl_idct_1d_32(v));
            }
        }
    }
}

/// Scalar reference for [`crate::jxl_dequant_block_f32`].
pub fn jxl_dequant_block_f32(
    q: &[i32],
    dq: &[f32],
    dst: &mut [f32],
    bias1: f32,
    bias_num: f32,
    inv_q: f32,
) {
    let n = q.len().min(dq.len()).min(dst.len());
    for i in 0..n {
        let qv = q[i];
        dst[i] = match qv {
            0 => 0.0,
            1 => (bias1 * dq[i]) * inv_q,
            -1 => ((-bias1) * dq[i]) * inv_q,
            _ => {
                let qf = qv as f32;
                ((qf - bias_num / qf) * dq[i]) * inv_q
            }
        };
    }
}

/// Scalar reference for [`crate::jxl_cfl_add_f32`].
pub fn jxl_cfl_add_f32(dy: &[f32], dx: &mut [f32], db: &mut [f32], ytox: f32, ytob: f32) {
    let n = dy.len().min(dx.len()).min(db.len());
    if !ytox.is_finite() || !ytob.is_finite() {
        for i in 0..n {
            let yv = dy[i];
            if yv != 0.0 {
                if ytox != 0.0 {
                    dx[i] += ytox * yv;
                }
                if ytob != 0.0 {
                    db[i] += ytob * yv;
                }
            }
        }
        return;
    }
    match (ytox != 0.0, ytob != 0.0) {
        (false, false) => {}
        (true, false) => {
            for i in 0..n {
                dx[i] += ytox * dy[i];
            }
        }
        (false, true) => {
            for i in 0..n {
                db[i] += ytob * dy[i];
            }
        }
        (true, true) => {
            for i in 0..n {
                let yv = dy[i];
                dx[i] += ytox * yv;
                db[i] += ytob * yv;
            }
        }
    }
}

#[inline]
fn jxl_linear_to_srgb_u8(v: f32) -> u8 {
    let pos = if v > 0.0 { v } else { 0.0 };
    let c = if pos < 1.0 { pos } else { 1.0 };
    let s = if c <= LINEAR_TO_SRGB_KNEE {
        c * SRGB_SLOPE
    } else {
        let t = c.sqrt().sqrt();
        let mut acc = L2S_POLY[7];
        acc = acc * t + L2S_POLY[6];
        acc = acc * t + L2S_POLY[5];
        acc = acc * t + L2S_POLY[4];
        acc = acc * t + L2S_POLY[3];
        acc = acc * t + L2S_POLY[2];
        acc = acc * t + L2S_POLY[1];
        acc = acc * t + L2S_POLY[0];
        if acc < 1.0 { acc } else { 1.0 }
    };
    (s * 255.0 + 0.5) as u8
}

/// Scalar reference for [`crate::jxl_xyb_to_srgb_u8`].
pub fn jxl_xyb_to_srgb_u8(
    x: &[f32],
    y: &[f32],
    b: &[f32],
    params: &JxlXybParams,
    out_rgb: &mut [u8],
) {
    let n = x.len().min(y.len()).min(b.len()).min(out_rgb.len() / 3);
    let bc = params.bias_cbrt;
    let ob = params.opsin_biases;
    let m = params.mat;
    for i in 0..n {
        let xv = x[i];
        let yv = y[i];
        let bv = b[i];
        let gl = (yv + xv) - bc[0];
        let gm = (yv - xv) - bc[1];
        let gs = bv - bc[2];
        let ml = (gl * gl) * gl + ob[0];
        let mm = (gm * gm) * gm + ob[1];
        let ms = (gs * gs) * gs + ob[2];
        let r = (m[0][0] * ml + m[0][1] * mm) + m[0][2] * ms;
        let g = (m[1][0] * ml + m[1][1] * mm) + m[1][2] * ms;
        let bl = (m[2][0] * ml + m[2][1] * mm) + m[2][2] * ms;
        let base = i * 3;
        out_rgb[base] = jxl_linear_to_srgb_u8(r);
        out_rgb[base + 1] = jxl_linear_to_srgb_u8(g);
        out_rgb[base + 2] = jxl_linear_to_srgb_u8(bl);
    }
}

#[inline]
pub(crate) fn jxl_epf_validate(
    src: &[&[f32]; 3],
    dst_lens: [usize; 3],
    sigma_len: usize,
    params: &JxlEpfRowParams,
) -> Option<(usize, usize)> {
    let margin = match params.pass_kind {
        0 => 3usize,
        1 => 2usize,
        _ => 1usize,
    };
    let w = params.width;
    if w == 0 || params.row_y < margin {
        return None;
    }
    let need_rows = params.row_y.checked_add(margin)?.checked_add(1)?;
    let need_len = need_rows.checked_mul(w)?;
    if src[0].len() < need_len
        || src[1].len() < need_len
        || src[2].len() < need_len
        || dst_lens[0] < w
        || dst_lens[1] < w
        || dst_lens[2] < w
    {
        return None;
    }
    let bx_end = (w.saturating_sub(margin) / 8).min(sigma_len);
    if bx_end <= 1 {
        return None;
    }
    Some((margin, bx_end))
}

#[inline]
fn jxl_sanitize_f32(v: f32) -> f32 {
    if v.abs() <= f32::MAX { v } else { 0.0 }
}

/// Scalar reference for [`crate::jxl_epf_row_f32`].
pub fn jxl_epf_row_f32(
    src: [&[f32]; 3],
    dst: [&mut [f32]; 3],
    sigma_row: &[f32],
    params: &JxlEpfRowParams,
) {
    let Some((_margin, bx_end)) = jxl_epf_validate(
        &src,
        [dst[0].len(), dst[1].len(), dst[2].len()],
        sigma_row.len(),
        params,
    ) else {
        return;
    };
    let w = params.width;
    let y = params.row_y;
    let row = y * w;
    let y_border = (y & 7) == 0 || (y & 7) == 7;
    let (offsets, use_plus): (&[(isize, isize)], bool) = match params.pass_kind {
        0 => (&JXL_EPF_DIAMOND12, true),
        1 => (&JXL_EPF_CROSS4, true),
        _ => (&JXL_EPF_CROSS4, false),
    };
    let [s0, s1, s2] = src;
    let [d0, d1, d2] = dst;
    let cs = params.channel_scale;
    let scale_ok = params.sigma_scale > 0.0 && params.sigma_scale.is_finite();
    let num_base = JXL_EPF_INV_SIGMA_NUM * params.sigma_scale;
    let num_border = num_base * params.border_sad_mul;

    for (bx, &sig) in sigma_row.iter().enumerate().take(bx_end).skip(1) {
        let x0 = bx * 8;
        if !(scale_ok && sig >= JXL_EPF_MIN_SIGMA && sig.is_finite()) {
            d0[x0..x0 + 8].copy_from_slice(&s0[row + x0..row + x0 + 8]);
            d1[x0..x0 + 8].copy_from_slice(&s1[row + x0..row + x0 + 8]);
            d2[x0..x0 + 8].copy_from_slice(&s2[row + x0..row + x0 + 8]);
            continue;
        }
        let inv_b = num_border / sig;
        let inv_i = if y_border { inv_b } else { num_base / sig };
        let inv_s = [inv_b, inv_i, inv_i, inv_i, inv_i, inv_i, inv_i, inv_b];
        let mut sum0 = [0.0f32; 8];
        let mut sum1 = [0.0f32; 8];
        let mut sum2 = [0.0f32; 8];
        sum0.copy_from_slice(&s0[row + x0..row + x0 + 8]);
        sum1.copy_from_slice(&s1[row + x0..row + x0 + 8]);
        sum2.copy_from_slice(&s2[row + x0..row + x0 + 8]);
        let mut wsum = [1.0f32; 8];

        for &(dy, dx) in offsets {
            let ny = y.wrapping_add_signed(dy);
            let nx0 = x0.wrapping_add_signed(dx);
            let nrow = ny * w;
            for k in 0..8 {
                let ci = row + x0 + k;
                let ni = nrow + nx0 + k;
                let n0 = s0[ni];
                let n1 = s1[ni];
                let n2 = s2[ni];
                let sad = if use_plus {
                    let sc0 = (((s0[ci] - n0).abs() + (s0[ci - w] - s0[ni - w]).abs())
                        + ((s0[ci + w] - s0[ni + w]).abs() + (s0[ci - 1] - s0[ni - 1]).abs()))
                        + (s0[ci + 1] - s0[ni + 1]).abs();
                    let sc1 = (((s1[ci] - n1).abs() + (s1[ci - w] - s1[ni - w]).abs())
                        + ((s1[ci + w] - s1[ni + w]).abs() + (s1[ci - 1] - s1[ni - 1]).abs()))
                        + (s1[ci + 1] - s1[ni + 1]).abs();
                    let sc2 = (((s2[ci] - n2).abs() + (s2[ci - w] - s2[ni - w]).abs())
                        + ((s2[ci + w] - s2[ni + w]).abs() + (s2[ci - 1] - s2[ni - 1]).abs()))
                        + (s2[ci + 1] - s2[ni + 1]).abs();
                    (sc0 * cs[0] + sc1 * cs[1]) + sc2 * cs[2]
                } else {
                    ((s0[ci] - n0).abs() * cs[0] + (s1[ci] - n1).abs() * cs[1])
                        + (s2[ci] - n2).abs() * cs[2]
                };
                let raw_w = 1.0 - sad * inv_s[k];
                let pos = raw_w > 0.0;
                let wt = if pos { raw_w } else { 0.0 };
                sum0[k] += if pos { wt * n0 } else { 0.0 };
                sum1[k] += if pos { wt * n1 } else { 0.0 };
                sum2[k] += if pos { wt * n2 } else { 0.0 };
                wsum[k] += wt;
            }
        }
        for k in 0..8 {
            let inv_w = 1.0 / wsum[k];
            d0[x0 + k] = jxl_sanitize_f32(sum0[k] * inv_w);
            d1[x0 + k] = jxl_sanitize_f32(sum1[k] * inv_w);
            d2[x0 + k] = jxl_sanitize_f32(sum2[k] * inv_w);
        }
    }
}

#[inline]
pub(crate) fn jxl_rect_valid(len: usize, stride: usize, w: usize, h: usize) -> bool {
    w > 0
        && h > 0
        && stride >= w
        && (h - 1)
            .checked_mul(stride)
            .and_then(|off| off.checked_add(w))
            .is_some_and(|need| need <= len)
}

/// Scalar reference for [`crate::jxl_gaborish_row_f32`] (ISO/IEC 18181-1 §J.1).
pub fn jxl_gaborish_row_f32(
    rm: &[f32],
    r0: &[f32],
    rp: &[f32],
    k0: f32,
    k1: f32,
    k2: f32,
    dst: &mut [f32],
) {
    let n = rm.len().min(r0.len()).min(rp.len()).min(dst.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        let adj = ((rm[0] + rp[0]) + r0[0]) + r0[0];
        let diag = ((rm[0] + rm[0]) + rp[0]) + rp[0];
        dst[0] = (r0[0] * k0 + adj * k1) + diag * k2;
        return;
    }
    let last = n - 1;
    let adj0 = ((rm[0] + rp[0]) + r0[0]) + r0[1];
    let diag0 = ((rm[0] + rm[1]) + rp[0]) + rp[1];
    dst[0] = (r0[0] * k0 + adj0 * k1) + diag0 * k2;
    let adj_l = ((rm[last] + rp[last]) + r0[last - 1]) + r0[last];
    let diag_l = ((rm[last - 1] + rm[last]) + rp[last - 1]) + rp[last];
    dst[last] = (r0[last] * k0 + adj_l * k1) + diag_l * k2;
    for x in 1..last {
        let adj = ((rm[x] + rp[x]) + r0[x - 1]) + r0[x + 1];
        let diag = ((rm[x - 1] + rm[x + 1]) + rp[x - 1]) + rp[x + 1];
        dst[x] = (r0[x] * k0 + adj * k1) + diag * k2;
    }
}

/// Scalar reference for [`crate::jxl_idct_8x8_store_f32`].
pub fn jxl_idct_8x8_store_f32(block: &[f32; 64], dst: &mut [f32], dst_stride: usize) {
    if !jxl_rect_valid(dst.len(), dst_stride, 8, 8) {
        return;
    }
    let mut tmp = *block;
    jxl_idct_8x8_f32(&mut tmp);
    for y in 0..8 {
        let drow = &mut dst[y * dst_stride..y * dst_stride + 8];
        let srow = &tmp[y * 8..y * 8 + 8];
        for (d, &s) in drow.iter_mut().zip(srow) {
            *d = jxl_sanitize_f32(s);
        }
    }
}

/// Scalar reference for [`crate::jxl_sanitize_store_f32`].
pub fn jxl_sanitize_store_f32(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    dst_stride: usize,
    dims: (usize, usize),
    transposed: bool,
) {
    let (pw, ph) = dims;
    let (sw, sh) = if transposed { (ph, pw) } else { (pw, ph) };
    if !jxl_rect_valid(src.len(), src_stride, sw, sh)
        || !jxl_rect_valid(dst.len(), dst_stride, pw, ph)
    {
        return;
    }
    if transposed {
        for y in 0..ph {
            let drow = &mut dst[y * dst_stride..y * dst_stride + pw];
            for (x, d) in drow.iter_mut().enumerate() {
                *d = jxl_sanitize_f32(src[x * src_stride + y]);
            }
        }
    } else {
        for y in 0..ph {
            let srow = &src[y * src_stride..y * src_stride + pw];
            let drow = &mut dst[y * dst_stride..y * dst_stride + pw];
            for (d, &s) in drow.iter_mut().zip(srow) {
                *d = jxl_sanitize_f32(s);
            }
        }
    }
}

// ============================================================================
// JPEG, WebP VP8, and PNG encode scalar reference kernels
// ============================================================================

/// Arai–Agui–Nakajima (1988) 1D output scale factors: `1.0` for `k = 0`,
/// `cos(k * pi / 16) * sqrt(2)` for `k = 1..=7`.
pub(crate) const JPEG_AAN_SCALE: [f64; 8] = [
    1.0,
    1.387_039_845_322_147_5,
    1.306_562_964_876_376_6,
    1.175_875_602_419_358_8,
    1.0,
    0.785_694_958_387_102_3,
    0.541_196_100_146_197_1,
    0.275_899_379_282_943_1,
];

pub(crate) const JPEG_AAN_C4: f32 = core::f32::consts::FRAC_1_SQRT_2;
pub(crate) const JPEG_AAN_C6: f32 = 0.382_683_43;
pub(crate) const JPEG_AAN_C2_M_C6: f32 = 0.541_196_1;
pub(crate) const JPEG_AAN_C2_P_C6: f32 = 1.306_563;

/// ITU-T T.81 Figure A.6 zigzag scan in natural `row * 8 + col` order.
#[rustfmt::skip]
const JPEG_ZIGZAG: [u8; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Maps transposed index `u * 8 + v` to ITU-T T.81 zigzag index `zi` (`JPEG_ZIGZAG[zi] = v*8+u`).
pub(crate) const JPEG_INV_ZIGZAG_T: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut zi = 0usize;
    while zi < 64 {
        let ri = JPEG_ZIGZAG[zi] as usize;
        let v = ri >> 3;
        let u = ri & 7;
        t[u * 8 + v] = zi as u8;
        zi += 1;
    }
    t
};

/// RFC 6386 §13.3 4×4 zigzag scan in natural `row * 4 + col` order.
pub(crate) const VP8_ZIGZAG: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// `round(sqrt(2) * cos(pi / 8) * 16384)` and `round(sqrt(2) * sin(pi / 8) * 16384)`.
pub(crate) const VP8_FDCT_C: i32 = 21_407;
pub(crate) const VP8_FDCT_S: i32 = 8_867;

#[inline]
pub(crate) fn enc_rect_valid(len: usize, stride: usize, row_bytes: usize, rows: usize) -> bool {
    if stride < row_bytes || rows == 0 {
        return false;
    }
    (rows - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(row_bytes))
        .is_some_and(|need| len >= need)
}

#[inline]
fn jpeg_y_q4(r: i32, g: i32, b: i32) -> i16 {
    (((9_798 * r + 19_235 * g + 3_735 * b + 1_024) >> 11) - 2_048) as i16
}

/// Scalar reference for [`crate::jpeg_rgb_to_ycbcr_444_8x8`].
pub fn jpeg_rgb_to_ycbcr_444_8x8(
    src: &[u8],
    stride: usize,
    channels: usize,
    y: &mut [i16; 64],
    cb: &mut [i16; 64],
    cr: &mut [i16; 64],
) {
    if (channels != 3 && channels != 4) || !enc_rect_valid(src.len(), stride, 8 * channels, 8) {
        return;
    }
    for py in 0..8 {
        let row = &src[py * stride..py * stride + 8 * channels];
        for px in 0..8 {
            let off = px * channels;
            let r = i32::from(row[off]);
            let g = i32::from(row[off + 1]);
            let b = i32::from(row[off + 2]);
            let idx = py * 8 + px;
            y[idx] = jpeg_y_q4(r, g, b);
            cb[idx] = ((-5_529 * r - 10_855 * g + 16_384 * b + 1_024) >> 11) as i16;
            cr[idx] = ((16_384 * r - 13_720 * g - 2_664 * b + 1_024) >> 11) as i16;
        }
    }
}

/// Scalar reference for [`crate::jpeg_rgb_to_ycbcr_420_16x16`].
pub fn jpeg_rgb_to_ycbcr_420_16x16(
    src: &[u8],
    stride: usize,
    channels: usize,
    y: &mut [[i16; 64]; 4],
    cb: &mut [i16; 64],
    cr: &mut [i16; 64],
) {
    if (channels != 3 && channels != 4) || !enc_rect_valid(src.len(), stride, 16 * channels, 16) {
        return;
    }
    for cy in 0..8 {
        let r0 = &src[(cy * 2) * stride..(cy * 2) * stride + 16 * channels];
        let r1 = &src[(cy * 2 + 1) * stride..(cy * 2 + 1) * stride + 16 * channels];
        let by = cy >> 2;
        let ly = (cy & 3) * 2;
        for cx in 0..8 {
            let o0 = (cx * 2) * channels;
            let o1 = o0 + channels;
            let (r00, g00, b00) = (
                i32::from(r0[o0]),
                i32::from(r0[o0 + 1]),
                i32::from(r0[o0 + 2]),
            );
            let (r01, g01, b01) = (
                i32::from(r0[o1]),
                i32::from(r0[o1 + 1]),
                i32::from(r0[o1 + 2]),
            );
            let (r10, g10, b10) = (
                i32::from(r1[o0]),
                i32::from(r1[o0 + 1]),
                i32::from(r1[o0 + 2]),
            );
            let (r11, g11, b11) = (
                i32::from(r1[o1]),
                i32::from(r1[o1 + 1]),
                i32::from(r1[o1 + 2]),
            );
            let bx = cx >> 2;
            let lx = (cx & 3) * 2;
            let blk = &mut y[by * 2 + bx];
            blk[ly * 8 + lx] = jpeg_y_q4(r00, g00, b00);
            blk[ly * 8 + lx + 1] = jpeg_y_q4(r01, g01, b01);
            blk[(ly + 1) * 8 + lx] = jpeg_y_q4(r10, g10, b10);
            blk[(ly + 1) * 8 + lx + 1] = jpeg_y_q4(r11, g11, b11);
            let rs = r00 + r01 + r10 + r11;
            let gs = g00 + g01 + g10 + g11;
            let bs = b00 + b01 + b10 + b11;
            cb[cy * 8 + cx] = ((-5_529 * rs - 10_855 * gs + 16_384 * bs + 4_096) >> 13) as i16;
            cr[cy * 8 + cx] = ((16_384 * rs - 13_720 * gs - 2_664 * bs + 4_096) >> 13) as i16;
        }
    }
}

#[inline]
fn jpeg_aan_1d_f32(x: [f32; 8]) -> [f32; 8] {
    let t0 = x[0] + x[7];
    let t7 = x[0] - x[7];
    let t1 = x[1] + x[6];
    let t6 = x[1] - x[6];
    let t2 = x[2] + x[5];
    let t5 = x[2] - x[5];
    let t3 = x[3] + x[4];
    let t4 = x[3] - x[4];

    let t10 = t0 + t3;
    let t13 = t0 - t3;
    let t11 = t1 + t2;
    let t12 = t1 - t2;
    let y0 = t10 + t11;
    let y4 = t10 - t11;
    let z1 = (t12 + t13) * JPEG_AAN_C4;
    let y2 = t13 + z1;
    let y6 = t13 - z1;

    let t10o = t4 + t5;
    let t11o = t5 + t6;
    let t12o = t6 + t7;
    let z5 = (t10o - t12o) * JPEG_AAN_C6;
    let z2 = JPEG_AAN_C2_M_C6 * t10o + z5;
    let z4 = JPEG_AAN_C2_P_C6 * t12o + z5;
    let z3 = t11o * JPEG_AAN_C4;
    let z11 = t7 + z3;
    let z13 = t7 - z3;
    [y0, z11 + z4, y2, z13 - z2, y4, z13 + z2, y6, z11 - z4]
}

/// Scalar reference for [`crate::jpeg_fdct_quant_8x8`].
pub fn jpeg_fdct_quant_8x8(
    block: &[i16; 64],
    qt: &crate::JpegQuantTable,
    out_zz: &mut [i16; 64],
) -> u64 {
    let mut col = [[0.0f32; 8]; 8];
    for x in 0..8 {
        let c = jpeg_aan_1d_f32([
            f32::from(block[x]),
            f32::from(block[8 + x]),
            f32::from(block[16 + x]),
            f32::from(block[24 + x]),
            f32::from(block[32 + x]),
            f32::from(block[40 + x]),
            f32::from(block[48 + x]),
            f32::from(block[56 + x]),
        ]);
        for v in 0..8 {
            col[v][x] = c[v];
        }
    }
    let mut mask = 0u64;
    for (v, row) in col.iter().enumerate() {
        let r = jpeg_aan_1d_f32(*row);
        for (u, &val) in r.iter().enumerate() {
            let ti = u * 8 + v;
            let qv = (val * qt.inv_q_t[ti]).round_ties_even() as i32;
            let lo = if ti == 0 { -1024 } else { -1023 };
            let clamped = qv.clamp(lo, 1023) as i16;
            let zi = usize::from(JPEG_INV_ZIGZAG_T[ti]);
            out_zz[zi] = clamped;
            if clamped != 0 {
                mask |= 1u64 << zi;
            }
        }
    }
    mask
}

#[inline]
fn vp8_y_u8(r: i32, g: i32, b: i32) -> u8 {
    ((8_414 * r + 16_519 * g + 3_208 * b + (16 << 15) + 16_384) >> 15) as u8
}

/// Scalar reference for [`crate::vp8_rgb_to_yuv420_16x16`].
pub fn vp8_rgb_to_yuv420_16x16(
    src: &[u8],
    stride: usize,
    channels: usize,
    y: &mut [u8; 256],
    u: &mut [u8; 64],
    v: &mut [u8; 64],
) {
    if (channels != 3 && channels != 4) || !enc_rect_valid(src.len(), stride, 16 * channels, 16) {
        return;
    }
    for cy in 0..8 {
        let r0 = &src[(cy * 2) * stride..(cy * 2) * stride + 16 * channels];
        let r1 = &src[(cy * 2 + 1) * stride..(cy * 2 + 1) * stride + 16 * channels];
        let y0 = cy * 32;
        let y1 = y0 + 16;
        for cx in 0..8 {
            let o0 = (cx * 2) * channels;
            let o1 = o0 + channels;
            let (r00, g00, b00) = (
                i32::from(r0[o0]),
                i32::from(r0[o0 + 1]),
                i32::from(r0[o0 + 2]),
            );
            let (r01, g01, b01) = (
                i32::from(r0[o1]),
                i32::from(r0[o1 + 1]),
                i32::from(r0[o1 + 2]),
            );
            let (r10, g10, b10) = (
                i32::from(r1[o0]),
                i32::from(r1[o0 + 1]),
                i32::from(r1[o0 + 2]),
            );
            let (r11, g11, b11) = (
                i32::from(r1[o1]),
                i32::from(r1[o1 + 1]),
                i32::from(r1[o1 + 2]),
            );
            y[y0 + cx * 2] = vp8_y_u8(r00, g00, b00);
            y[y0 + cx * 2 + 1] = vp8_y_u8(r01, g01, b01);
            y[y1 + cx * 2] = vp8_y_u8(r10, g10, b10);
            y[y1 + cx * 2 + 1] = vp8_y_u8(r11, g11, b11);
            let rs = r00 + r01 + r10 + r11;
            let gs = g00 + g01 + g10 + g11;
            let bs = b00 + b01 + b10 + b11;
            u[cy * 8 + cx] =
                ((-4_857 * rs - 9_535 * gs + 14_392 * bs + (128 << 17) + 65_536) >> 17) as u8;
            v[cy * 8 + cx] =
                ((14_392 * rs - 12_052 * gs - 2_340 * bs + (128 << 17) + 65_536) >> 17) as u8;
        }
    }
}

/// Scalar reference for [`crate::vp8_pick_intra16_sad`].
pub fn vp8_pick_intra16_sad(
    src: &[u8; 256],
    top: &[u8; 16],
    left: &[u8; 16],
    top_left: u8,
    dc: u8,
    best_pred: &mut [u8; 256],
) -> (u8, u32) {
    let mut sads = [0u32; 4];
    let tl = i32::from(top_left);
    for r in 0..16 {
        let lv = left[r];
        let lr = i32::from(lv) - tl;
        let srow = &src[r * 16..r * 16 + 16];
        for c in 0..16 {
            let s = srow[c];
            let tv = top[c];
            let tm = (lr + i32::from(tv)).clamp(0, 255) as u8;
            sads[0] += u32::from(s.abs_diff(dc));
            sads[1] += u32::from(s.abs_diff(tv));
            sads[2] += u32::from(s.abs_diff(lv));
            sads[3] += u32::from(s.abs_diff(tm));
        }
    }
    let mut best_mode = 0u8;
    let mut best_sad = sads[0];
    for (m, &sad) in sads.iter().enumerate().skip(1) {
        if sad < best_sad {
            best_sad = sad;
            best_mode = m as u8;
        }
    }
    match best_mode {
        0 => best_pred.fill(dc),
        1 => {
            for r in 0..16 {
                best_pred[r * 16..r * 16 + 16].copy_from_slice(top);
            }
        }
        2 => {
            for (r, &lv) in left.iter().enumerate() {
                best_pred[r * 16..r * 16 + 16].fill(lv);
            }
        }
        _ => {
            for (r, &lv) in left.iter().enumerate() {
                let lr = i32::from(lv) - tl;
                let drow = &mut best_pred[r * 16..r * 16 + 16];
                for (d, &tv) in drow.iter_mut().zip(top.iter()) {
                    *d = (lr + i32::from(tv)).clamp(0, 255) as u8;
                }
            }
        }
    }
    (best_mode, best_sad)
}

/// Scalar reference for [`crate::vp8_fdct_4x4`].
pub fn vp8_fdct_4x4(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
    out: &mut [i16; 16],
) {
    if !enc_rect_valid(src.len(), src_stride, 4, 4)
        || !enc_rect_valid(pred.len(), pred_stride, 4, 4)
    {
        return;
    }
    let mut tmp = [0i32; 16];
    for c in 0..4 {
        let d0 = i32::from(src[c]) - i32::from(pred[c]);
        let d1 = i32::from(src[src_stride + c]) - i32::from(pred[pred_stride + c]);
        let d2 = i32::from(src[2 * src_stride + c]) - i32::from(pred[2 * pred_stride + c]);
        let d3 = i32::from(src[3 * src_stride + c]) - i32::from(pred[3 * pred_stride + c]);
        let a0 = d0 + d3;
        let a1 = d1 + d2;
        let a2 = d1 - d2;
        let a3 = d0 - d3;
        tmp[c] = (a0 + a1) << 3;
        tmp[4 + c] = (a3 * VP8_FDCT_C + a2 * VP8_FDCT_S + 1_024) >> 11;
        tmp[8 + c] = (a0 - a1) << 3;
        tmp[12 + c] = (a3 * VP8_FDCT_S - a2 * VP8_FDCT_C + 1_024) >> 11;
    }
    for r in 0..4 {
        let b = r * 4;
        let b0 = tmp[b] + tmp[b + 3];
        let b1 = tmp[b + 1] + tmp[b + 2];
        let b2 = tmp[b + 1] - tmp[b + 2];
        let b3 = tmp[b] - tmp[b + 3];
        out[b] = ((b0 + b1 + 8) >> 4) as i16;
        out[b + 1] = ((b3 * VP8_FDCT_C + b2 * VP8_FDCT_S + 131_072) >> 18) as i16;
        out[b + 2] = ((b0 - b1 + 8) >> 4) as i16;
        out[b + 3] = ((b3 * VP8_FDCT_S - b2 * VP8_FDCT_C + 131_072) >> 18) as i16;
    }
}

/// Scalar reference for [`crate::vp8_fdct_4x4_16x16`].
pub fn vp8_fdct_4x4_16x16(src: &[u8; 256], pred: &[u8; 256], out: &mut [[i16; 16]; 16]) {
    for by in 0..4 {
        for bx in 0..4 {
            let off = by * 64 + bx * 4;
            vp8_fdct_4x4(&src[off..], 16, &pred[off..], 16, &mut out[by * 4 + bx]);
        }
    }
}

/// Scalar reference for [`crate::vp8_fwht_4x4`].
pub fn vp8_fwht_4x4(input: &[i16; 16], out: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let x0 = i32::from(input[i]);
        let x1 = i32::from(input[i + 4]);
        let x2 = i32::from(input[i + 8]);
        let x3 = i32::from(input[i + 12]);
        let a0 = x0 + x3;
        let a1 = x1 + x2;
        let a2 = x1 - x2;
        let a3 = x0 - x3;
        tmp[i] = a0 + a1;
        tmp[i + 4] = a3 + a2;
        tmp[i + 8] = a0 - a1;
        tmp[i + 12] = a3 - a2;
    }
    for r in 0..4 {
        let b = r * 4;
        let a0 = tmp[b] + tmp[b + 3];
        let a1 = tmp[b + 1] + tmp[b + 2];
        let a2 = tmp[b + 1] - tmp[b + 2];
        let a3 = tmp[b] - tmp[b + 3];
        out[b] = (a0 + a1 + 1) >> 1;
        out[b + 1] = (a3 + a2 + 1) >> 1;
        out[b + 2] = (a0 - a1 + 1) >> 1;
        out[b + 3] = (a3 - a2 + 1) >> 1;
    }
}

/// Scalar reference for [`crate::vp8_quantize_4x4`].
pub fn vp8_quantize_4x4(
    coeffs: &[i16; 16],
    q: &crate::Vp8QuantParams,
    skip_dc: bool,
    levels_zz: &mut [i16; 16],
    dequant: &mut [i32; 16],
) -> u16 {
    let mut levels = [0i16; 16];
    for i in 0..16 {
        if i == 0 && skip_dc {
            dequant[0] = 0;
            continue;
        }
        let (qv, iq, bias) = if i == 0 {
            (i32::from(q.dc_q), q.dc_iq, q.dc_bias)
        } else {
            (i32::from(q.ac_q), q.ac_iq, q.ac_bias)
        };
        let c = i32::from(coeffs[i]);
        let abs = c.unsigned_abs();
        let mag = ((abs * iq + bias) >> 16).min(2_047) as i32;
        let signed = if c < 0 { -mag } else { mag };
        levels[i] = signed as i16;
        dequant[i] = signed * qv;
    }
    let mut mask = 0u16;
    for (zi, &ri) in VP8_ZIGZAG.iter().enumerate() {
        let lv = levels[usize::from(ri)];
        levels_zz[zi] = lv;
        if lv != 0 {
            mask |= 1u16 << zi;
        }
    }
    mask
}

/// Scalar reference for [`crate::png_filter_row_adaptive`].
pub fn png_filter_row_adaptive(row: &[u8], prev: Option<&[u8]>, bpp: usize, out: &mut [u8]) -> u8 {
    let n = row.len();
    if n == 0 || bpp == 0 || out.len() < n {
        return 0;
    }
    let prev = prev.filter(|p| p.len() >= n);
    let head = bpp.min(n);
    let mut s0 = 0u64;
    let mut s1 = 0u64;
    if let Some(pr) = prev {
        let mut s2 = 0u64;
        let mut s3 = 0u64;
        let mut s4 = 0u64;
        for i in 0..head {
            let x = row[i];
            let b = pr[i];
            let ax = u64::from((x as i8).unsigned_abs());
            let au = u64::from((x.wrapping_sub(b) as i8).unsigned_abs());
            s0 += ax;
            s1 += ax;
            s2 += au;
            s3 += u64::from((x.wrapping_sub(b >> 1) as i8).unsigned_abs());
            s4 += au;
        }
        for i in head..n {
            let x = row[i];
            let a = row[i - bpp];
            let b = pr[i];
            let c = pr[i - bpp];
            let avg = ((u16::from(a) + u16::from(b)) >> 1) as u8;
            s0 += u64::from((x as i8).unsigned_abs());
            s1 += u64::from((x.wrapping_sub(a) as i8).unsigned_abs());
            s2 += u64::from((x.wrapping_sub(b) as i8).unsigned_abs());
            s3 += u64::from((x.wrapping_sub(avg) as i8).unsigned_abs());
            s4 += u64::from((x.wrapping_sub(paeth_predict(a, b, c)) as i8).unsigned_abs());
        }
        let scores = [s0, s1, s2, s3, s4];
        let mut best_f = 0u8;
        let mut best_s = s0;
        for (f, &s) in scores.iter().enumerate().skip(1) {
            if s < best_s {
                best_s = s;
                best_f = f as u8;
            }
        }
        match best_f {
            0 => {}
            1 => {
                out[..head].copy_from_slice(&row[..head]);
                for i in head..n {
                    out[i] = row[i].wrapping_sub(row[i - bpp]);
                }
            }
            2 => {
                for i in 0..n {
                    out[i] = row[i].wrapping_sub(pr[i]);
                }
            }
            3 => {
                for i in 0..head {
                    out[i] = row[i].wrapping_sub(pr[i] >> 1);
                }
                for i in head..n {
                    let avg = ((u16::from(row[i - bpp]) + u16::from(pr[i])) >> 1) as u8;
                    out[i] = row[i].wrapping_sub(avg);
                }
            }
            _ => {
                for i in 0..head {
                    out[i] = row[i].wrapping_sub(pr[i]);
                }
                for i in head..n {
                    out[i] = row[i].wrapping_sub(paeth_predict(row[i - bpp], pr[i], pr[i - bpp]));
                }
            }
        }
        best_f
    } else {
        for &x in &row[..head] {
            let ax = u64::from((x as i8).unsigned_abs());
            s0 += ax;
            s1 += ax;
        }
        for i in head..n {
            let x = row[i];
            s0 += u64::from((x as i8).unsigned_abs());
            s1 += u64::from((x.wrapping_sub(row[i - bpp]) as i8).unsigned_abs());
        }
        if s1 < s0 {
            out[..head].copy_from_slice(&row[..head]);
            for i in head..n {
                out[i] = row[i].wrapping_sub(row[i - bpp]);
            }
            1
        } else {
            0
        }
    }
}

// ============================================================================
// OpenEXR DWA sparse/CSC/RGBA-f16 & AV1 10/12-bit scalar references (M24 W3)
// ============================================================================

/// Scalar reference for [`crate::exr_dwa_idct_csc_lut_rgba_8x8_t`].
pub fn exr_dwa_idct_csc_lut_rgba_8x8_t(
    raw_t: &[[u16; 64]; 3],
    last_nz: [u8; 3],
    lut: &[u16; 65536],
    dst: &mut [u8],
    dst_stride: usize,
) {
    let Some(need) = dst_stride.checked_mul(7).and_then(|v| v.checked_add(128)) else {
        return;
    };
    if dst_stride < 128 || dst.len() < need {
        return;
    }
    let mut raw = [[0u16; 64]; 3];
    let mut is_dc = [false; 3];
    for c in 0..3 {
        let lnz = last_nz[c];
        if lnz == 0 {
            raw[c][0] = raw_t[c][0];
            is_dc[c] = true;
        } else {
            let (cols, rows) = if lnz < 10 {
                (4, 4)
            } else if lnz < 14 {
                (4, 8)
            } else {
                (8, 8)
            };
            for col in 0..cols {
                for row in 0..rows {
                    raw[c][row * 8 + col] = raw_t[c][col * 8 + row];
                }
            }
        }
    }
    exr_dwa_idct_csc_lut_rgba_8x8(&raw, is_dc, lut, dst, dst_stride);
}

/// Scalar reference for [`crate::exr_dwa_csc709_inv_8x8`].
pub fn exr_dwa_csc709_inv_8x8(y: &mut [f32; 64], cb: &mut [f32; 64], cr: &mut [f32; 64]) {
    for ((c0, c1), c2) in y.iter_mut().zip(cb.iter_mut()).zip(cr.iter_mut()) {
        let (yv, cbv, crv) = (*c0, *c1, *c2);
        *c0 = yv + DWA_CSC_CR_R * crv;
        *c1 = yv - DWA_CSC_CB_G * cbv - DWA_CSC_CR_G * crv;
        *c2 = yv + DWA_CSC_CB_B * cbv;
    }
}

/// Scalar reference for [`crate::exr_unpack_rgba_f16_le_to_f32`].
pub fn exr_unpack_rgba_f16_le_to_f32(r: &[u8], g: &[u8], b: &[u8], a: &[u8], dst: &mut [[u8; 16]]) {
    let n = (r.len() / 2)
        .min(g.len() / 2)
        .min(b.len() / 2)
        .min(a.len() / 2)
        .min(dst.len());
    let rc = &r.as_chunks::<2>().0[..n];
    let gc = &g.as_chunks::<2>().0[..n];
    let bc = &b.as_chunks::<2>().0[..n];
    let ac = &a.as_chunks::<2>().0[..n];
    for ((((px, &rv), &gv), &bv), &av) in dst[..n].iter_mut().zip(rc).zip(gc).zip(bc).zip(ac) {
        let h = [
            u16::from_le_bytes(rv),
            u16::from_le_bytes(gv),
            u16::from_le_bytes(bv),
            u16::from_le_bytes(av),
        ];
        let mut bits = [0u32; 4];
        exr_f16_to_f32_bits(&h, &mut bits);
        let (r4, g4, b4, a4) = (
            bits[0].to_ne_bytes(),
            bits[1].to_ne_bytes(),
            bits[2].to_ne_bytes(),
            bits[3].to_ne_bytes(),
        );
        *px = [
            r4[0], r4[1], r4[2], r4[3], g4[0], g4[1], g4[2], g4[3], b4[0], b4[1], b4[2], b4[3],
            a4[0], a4[1], a4[2], a4[3],
        ];
    }
}

/// Scalar reference for [`crate::av1_add_dc_u16`].
pub fn av1_add_dc_u16(dst: &mut [u16], stride: usize, w: usize, h: usize, dc: i32, max_val: u16) {
    if dc == 0 || !av1_rect_fits(dst.len(), stride, w, h) {
        return;
    }
    let mv = i32::from(max_val);
    for i in 0..h {
        let row = &mut dst[i * stride..i * stride + w];
        for px in row {
            *px = i32::from(*px).saturating_add(dc).clamp(0, mv) as u16;
        }
    }
}

#[inline(always)]
fn av1_clamp_r(v: i64, lo: i64, hi: i64) -> i32 {
    v.clamp(lo, hi) as i32
}

#[inline(always)]
fn av1_bf_r(buf: &mut [i32], a: usize, b: usize, angle: i32, flip: bool, (lo, hi): (i64, i64)) {
    let ta = i64::from(buf[a]);
    let tb = i64::from(buf[b]);
    let c = i64::from(av1_cos128(angle));
    let s = i64::from(av1_sin128(angle));
    let x = av1_clamp_r((ta * c - tb * s + 2048) >> 12, lo, hi);
    let y = av1_clamp_r((ta * s + tb * c + 2048) >> 12, lo, hi);
    if flip {
        buf[a] = y;
        buf[b] = x;
    } else {
        buf[a] = x;
        buf[b] = y;
    }
}

#[inline(always)]
fn av1_hd_r(buf: &mut [i32], a: usize, b: usize, flip: bool, (lo, hi): (i64, i64)) {
    let (i, j) = if flip { (b, a) } else { (a, b) };
    let x = i64::from(buf[i]);
    let y = i64::from(buf[j]);
    buf[i] = av1_clamp_r(x + y, lo, hi);
    buf[j] = av1_clamp_r(x - y, lo, hi);
}

fn av1_idct_1d_r(out: &mut [i32], n: usize, lim: (i64, i64)) {
    let len = 1usize << n;
    let mut work = [0i32; 64];
    for (i, &v) in out[..len].iter().enumerate() {
        work[av1_brev(n, i) & 63] = v;
    }
    let buf = &mut work;
    if n == 6 {
        for i in 0..16 {
            av1_bf_r(
                buf,
                32 + i,
                63 - i,
                63 - 4 * (av1_brev(4, i) as i32),
                false,
                lim,
            );
        }
    }
    if n >= 5 {
        for i in 0..8 {
            av1_bf_r(
                buf,
                16 + i,
                31 - i,
                6 + ((av1_brev(3, 7 - i) as i32) << 3),
                false,
                lim,
            );
        }
    }
    if n == 6 {
        for i in 0..16 {
            av1_hd_r(buf, 32 + i * 2, 33 + i * 2, (i & 1) != 0, lim);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            av1_bf_r(
                buf,
                8 + i,
                15 - i,
                12 + ((av1_brev(2, 3 - i) as i32) << 4),
                false,
                lim,
            );
        }
    }
    if n >= 5 {
        for i in 0..8 {
            av1_hd_r(buf, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0, lim);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                av1_bf_r(
                    buf,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * (av1_brev(2, i) as i32) + 64 * (j as i32),
                    true,
                    lim,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..2 {
            av1_bf_r(buf, 4 + i, 7 - i, 56 - 32 * (i as i32), false, lim);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            av1_hd_r(buf, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0, lim);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                av1_bf_r(
                    buf,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + ((j as i32) << 6) + (((1 - i) as i32) << 5),
                    true,
                    lim,
                );
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                av1_hd_r(buf, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0, lim);
            }
        }
    }
    for i in 0..2 {
        av1_bf_r(buf, 2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0, lim);
    }
    if n >= 3 {
        for i in 0..2 {
            av1_hd_r(buf, 4 + 2 * i, 5 + 2 * i, i != 0, lim);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            av1_bf_r(buf, 14 - i, 9 + i, 48 + 64 * (i as i32), true, lim);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                av1_hd_r(buf, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0, lim);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                av1_bf_r(
                    buf,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - (i as i32) * 32 + ((j >> 1) as i32) * 64,
                    true,
                    lim,
                );
            }
        }
    }
    for i in 0..2 {
        av1_hd_r(buf, i, 3 - i, false, lim);
    }
    if n >= 3 {
        av1_bf_r(buf, 6, 5, 32, true, lim);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                av1_hd_r(buf, 8 + 4 * i + j, 11 + 4 * i - j, i != 0, lim);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            av1_bf_r(buf, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true, lim);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                av1_hd_r(buf, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0, lim);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            av1_hd_r(buf, i, 7 - i, false, lim);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            av1_bf_r(buf, 13 - i, 10 + i, 32, true, lim);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                av1_hd_r(buf, 16 + i * 8 + j, 23 + i * 8 - j, i != 0, lim);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            av1_bf_r(buf, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true, lim);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            av1_hd_r(buf, i, 15 - i, false, lim);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            av1_bf_r(buf, 27 - i, 20 + i, 32, true, lim);
        }
    }
    if n == 6 {
        for i in 0..8 {
            av1_hd_r(buf, 32 + i, 47 - i, false, lim);
            av1_hd_r(buf, 48 + i, 63 - i, true, lim);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            av1_hd_r(buf, i, 31 - i, false, lim);
        }
    }
    if n == 6 {
        for i in 0..8 {
            av1_bf_r(buf, 55 - i, 40 + i, 32, true, lim);
        }
        for i in 0..32 {
            av1_hd_r(buf, i, 63 - i, false, lim);
        }
    }
    out[..len].copy_from_slice(&buf[..len]);
}

fn av1_iadst_1d_r(buf: &mut [i32], n: usize, lim: (i64, i64)) {
    match n {
        2 => {
            let (t0, t1, t2, t3) = (
                i64::from(buf[0]),
                i64::from(buf[1]),
                i64::from(buf[2]),
                i64::from(buf[3]),
            );
            let s0 = 1321 * t0 + 3803 * t2 + 2482 * t3;
            let s1 = 2482 * t0 - 1321 * t2 - 3803 * t3;
            let s2 = 3344 * (t0 - t2 + t3);
            let s3 = 3344 * t1;
            buf[0] = av1_clamp_r((s0 + s3 + 2048) >> 12, lim.0, lim.1);
            buf[1] = av1_clamp_r((s1 + s3 + 2048) >> 12, lim.0, lim.1);
            buf[2] = av1_clamp_r((s2 + 2048) >> 12, lim.0, lim.1);
            buf[3] = av1_clamp_r((s0 + s1 - s3 + 2048) >> 12, lim.0, lim.1);
        }
        3 => {
            let mut b = [
                buf[7], buf[0], buf[5], buf[2], buf[3], buf[4], buf[1], buf[6],
            ];
            for i in 0..4 {
                av1_bf_r(&mut b, 2 * i, 2 * i + 1, 60 - 16 * (i as i32), true, lim);
            }
            for i in 0..4 {
                av1_hd_r(&mut b, i, 4 + i, false, lim);
            }
            for i in 0..2 {
                av1_bf_r(&mut b, 4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true, lim);
            }
            for i in 0..2 {
                for j in 0..2 {
                    av1_hd_r(&mut b, 4 * j + i, 2 + 4 * j + i, false, lim);
                }
            }
            for i in 0..2 {
                av1_bf_r(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true, lim);
            }
            for (i, &idx) in AV1_IADST8_OUT.iter().enumerate() {
                let v = b[usize::from(idx)];
                buf[i] = if (i & 1) != 0 { -v } else { v };
            }
        }
        _ => {
            let mut b = [0i32; 16];
            for (i, cell) in b.iter_mut().enumerate() {
                *cell = buf[if (i & 1) != 0 { i - 1 } else { 15 - i }];
            }
            for i in 0..8 {
                av1_bf_r(&mut b, 2 * i, 2 * i + 1, 62 - 8 * (i as i32), true, lim);
            }
            for i in 0..8 {
                av1_hd_r(&mut b, i, 8 + i, false, lim);
            }
            for i in 0..2 {
                av1_bf_r(
                    &mut b,
                    8 + 2 * i,
                    9 + 2 * i,
                    56 - 32 * (i as i32),
                    true,
                    lim,
                );
                av1_bf_r(
                    &mut b,
                    13 + 2 * i,
                    12 + 2 * i,
                    8 + 32 * (i as i32),
                    true,
                    lim,
                );
            }
            for i in 0..4 {
                for j in 0..2 {
                    av1_hd_r(&mut b, 8 * j + i, 4 + 8 * j + i, false, lim);
                }
            }
            for i in 0..2 {
                for j in 0..2 {
                    av1_bf_r(
                        &mut b,
                        4 + 8 * j + 3 * i,
                        5 + 8 * j + i,
                        48 - 32 * (i as i32),
                        true,
                        lim,
                    );
                }
            }
            for i in 0..2 {
                for j in 0..4 {
                    av1_hd_r(&mut b, 4 * j + i, 2 + 4 * j + i, false, lim);
                }
            }
            for i in 0..4 {
                av1_bf_r(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true, lim);
            }
            for (i, &idx) in AV1_IADST16_OUT.iter().enumerate() {
                let v = b[usize::from(idx)];
                buf[i] = if (i & 1) != 0 { -v } else { v };
            }
        }
    }
}

#[inline(always)]
fn av1_iidtx_elem_r(v: i32, n: usize) -> i32 {
    match n {
        2 => ((i64::from(v) * 5793 + 2048) >> 12) as i32,
        3 => v.saturating_mul(2),
        4 => ((i64::from(v) * 11586 + 2048) >> 12) as i32,
        _ => v.saturating_mul(4),
    }
}

pub(crate) fn av1_inv_1d_r(buf: &mut [i32], kind: Av1Tx1d, n: usize, r: u32, nz_len: usize) {
    let hi = (1i64 << (r - 1)) - 1;
    let lo = -(1i64 << (r - 1));
    match kind {
        Av1Tx1d::Dct => {
            if nz_len <= 1 {
                let v = av1_clamp_r((i64::from(buf[0]) * 2896 + 2048) >> 12, lo, hi);
                buf[..1usize << n].fill(v);
            } else {
                av1_idct_1d_r(buf, n, (lo, hi));
            }
        }
        Av1Tx1d::Adst => av1_iadst_1d_r(buf, n, (lo, hi)),
        Av1Tx1d::Idtx => {
            for v in &mut buf[..nz_len.min(1usize << n)] {
                *v = av1_iidtx_elem_r(*v, n);
            }
        }
    }
}

/// Scalar reference for [`crate::av1_inv_tx_2d_add_u16`].
pub fn av1_inv_tx_2d_add_u16(
    coeffs: &[i32],
    res: &mut [i32; 2048],
    dst: &mut [u16],
    stride: usize,
    p: Av1InvTxParams,
    bit_depth: u8,
) {
    if !matches!(bit_depth, 10 | 12) {
        return;
    }
    let Some((w, h, tw, nr, nc)) = av1_tx_valid(coeffs.len(), dst.len(), stride, p) else {
        return;
    };
    let bd = u32::from(bit_depth);
    let row_r = bd + 8;
    let col_r = (bd + 6).max(16);
    let row_lo = -(1i32 << (row_r - 1));
    let row_hi = (1i32 << (row_r - 1)) - 1;
    let col_lo = -(1i32 << (col_r - 1));
    let col_hi = (1i32 << (col_r - 1)) - 1;
    let max_v = (1i32 << bd) - 1;
    let rs = u32::from(p.row_shift);
    let lw = usize::from(p.log2_w);
    let lh = usize::from(p.log2_h);

    for i in 0..nr {
        let src = &coeffs[i * tw..i * tw + nc];
        let out_row = &mut res[i * w..(i + 1) * w];
        let mut rlen = 0usize;
        for (j, &c) in src.iter().enumerate() {
            let v = c.clamp(row_lo, row_hi);
            out_row[j] = v;
            if v != 0 {
                rlen = j + 1;
            }
        }
        if rlen == 0 {
            out_row[..w].fill(0);
            continue;
        }
        out_row[rlen..w].fill(0);
        av1_inv_1d_r(out_row, p.row_kind, lw, row_r, rlen);
        for d in out_row.iter_mut() {
            *d = av1_round2(*d, rs).clamp(col_lo, col_hi);
        }
    }

    let mut line = [0i32; 64];
    for j in 0..w {
        let mut clen = 0usize;
        for (i, slot) in line[..nr].iter_mut().enumerate() {
            let v = res[i * w + j];
            *slot = v;
            if v != 0 {
                clen = i + 1;
            }
        }
        if clen == 0 {
            continue;
        }
        line[nr..h].fill(0);
        av1_inv_1d_r(&mut line[..h], p.col_kind, lh, col_r, clen);
        let xx = if p.flip_lr { w - j - 1 } else { j };
        for (i, &v) in line[..h].iter().enumerate() {
            let yy = if p.flip_ud { h - i - 1 } else { i };
            let idx = yy * stride + xx;
            let rv = (v + 8) >> 4;
            dst[idx] = (i32::from(dst[idx]) + rv).clamp(0, max_v) as u16;
        }
    }
}

/// Scalar reference for [`crate::av1_cdef_filter_interior_u16`].
pub fn av1_cdef_filter_interior_u16(
    src: &[u16],
    dst: &mut [u16],
    stride: usize,
    base: usize,
    p: &Av1CdefParams,
) {
    if (p.pri_str == 0 && p.sec_str == 0) || !av1_cdef_valid(src.len(), dst.len(), stride, base, p)
    {
        return;
    }
    let w = usize::from(p.w);
    let h = usize::from(p.h);
    let st = stride as isize;
    let pri_str = i32::from(p.pri_str);
    let sec_str = i32::from(p.sec_str);
    let pri_adj = u32::from(p.pri_adj.min(31));
    let sec_adj = u32::from(p.sec_adj.min(31));
    let pt = [i32::from(p.pri_taps[0]), i32::from(p.pri_taps[1])];
    let stp = [i32::from(p.sec_taps[0]), i32::from(p.sec_taps[1])];
    let po = [
        isize::from(p.pri_offs[0].0) * st + isize::from(p.pri_offs[0].1),
        isize::from(p.pri_offs[1].0) * st + isize::from(p.pri_offs[1].1),
    ];
    let so = [
        [
            isize::from(p.sec_offs[0][0].0) * st + isize::from(p.sec_offs[0][0].1),
            isize::from(p.sec_offs[0][1].0) * st + isize::from(p.sec_offs[0][1].1),
        ],
        [
            isize::from(p.sec_offs[1][0].0) * st + isize::from(p.sec_offs[1][0].1),
            isize::from(p.sec_offs[1][1].0) * st + isize::from(p.sec_offs[1][1].1),
        ],
    ];
    for i in 0..h {
        let rb = base + i * stride;
        for j in 0..w {
            let c = (rb + j) as isize;
            let x = i32::from(src[rb + j]);
            let mut sum = 0i32;
            let mut mx = x;
            let mut mn = x;
            for k in 0..2 {
                let p0 = i32::from(src[(c - po[k]) as usize]);
                let p1 = i32::from(src[(c + po[k]) as usize]);
                mx = mx.max(p0).max(p1);
                mn = mn.min(p0).min(p1);
                if pri_str != 0 {
                    sum += pt[k]
                        * (av1_cdef_constrain(p0 - x, pri_str, pri_adj)
                            + av1_cdef_constrain(p1 - x, pri_str, pri_adj));
                }
                for o in so[k] {
                    let s0 = i32::from(src[(c - o) as usize]);
                    let s1 = i32::from(src[(c + o) as usize]);
                    mx = mx.max(s0).max(s1);
                    mn = mn.min(s0).min(s1);
                    if sec_str != 0 {
                        sum += stp[k]
                            * (av1_cdef_constrain(s0 - x, sec_str, sec_adj)
                                + av1_cdef_constrain(s1 - x, sec_str, sec_adj));
                    }
                }
            }
            dst[rb + j] = (x + ((8 + sum - i32::from(sum < 0)) >> 4)).clamp(mn, mx) as u16;
        }
    }
}

#[inline]
pub(crate) fn av1_lpf_sample_u16(
    plane: &mut [u16],
    base: usize,
    step: usize,
    p: Av1LpfParams,
    bit_depth: u8,
) {
    let bd_shift = u32::from(bit_depth - 8);
    let p1 = i32::from(plane[base - 2 * step]);
    let p0 = i32::from(plane[base - step]);
    let q0 = i32::from(plane[base]);
    let q1 = i32::from(plane[base + step]);
    let limit = i32::from(p.limit) << bd_shift;
    let blimit = i32::from(p.blimit) << bd_shift;
    if (p1 - p0).abs() > limit
        || (q1 - q0).abs() > limit
        || (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) > blimit
    {
        return;
    }
    let fl = p.filter_len;
    let (mut p2, mut q2, mut p3, mut q3) = (0, 0, 0, 0);
    if fl >= 6 {
        p2 = i32::from(plane[base - 3 * step]);
        q2 = i32::from(plane[base + 2 * step]);
        if (p2 - p1).abs() > limit || (q2 - q1).abs() > limit {
            return;
        }
    }
    if fl >= 8 {
        p3 = i32::from(plane[base - 4 * step]);
        q3 = i32::from(plane[base + 3 * step]);
        if (p3 - p2).abs() > limit || (q3 - q2).abs() > limit {
            return;
        }
    }
    let flat_thr = 1i32 << bd_shift;
    let flat1 = if fl >= 6 {
        let mut ok = (p1 - p0).abs() <= flat_thr
            && (q1 - q0).abs() <= flat_thr
            && (p2 - p0).abs() <= flat_thr
            && (q2 - q0).abs() <= flat_thr;
        if ok && fl >= 8 {
            ok = (p3 - p0).abs() <= flat_thr && (q3 - q0).abs() <= flat_thr;
        }
        ok
    } else {
        false
    };
    if fl == 4 || !flat1 {
        let thresh = i32::from(p.thresh) << bd_shift;
        let hev = (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh;
        let mid = 0x80i32 << bd_shift;
        let lo = -(1i32 << (bit_depth - 1));
        let hi = (1i32 << (bit_depth - 1)) - 1;
        let ps1 = p1 - mid;
        let ps0 = p0 - mid;
        let qs0 = q0 - mid;
        let qs1 = q1 - mid;
        let f0 = if hev { (ps1 - qs1).clamp(lo, hi) } else { 0 };
        let f = (f0 + 3 * (qs0 - ps0)).clamp(lo, hi);
        let f1 = (f + 4).clamp(lo, hi) >> 3;
        let f2 = (f + 3).clamp(lo, hi) >> 3;
        plane[base] = ((qs0 - f1).clamp(lo, hi) + mid) as u16;
        plane[base - step] = ((ps0 + f2).clamp(lo, hi) + mid) as u16;
        if !hev {
            let fh = (f1 + 1) >> 1;
            plane[base + step] = ((qs1 - fh).clamp(lo, hi) + mid) as u16;
            plane[base - 2 * step] = ((ps1 + fh).clamp(lo, hi) + mid) as u16;
        }
        return;
    }
    let (mut p4, mut p5, mut p6, mut q4, mut q5, mut q6) = (0, 0, 0, 0, 0, 0);
    let flat2 = if fl == 16 {
        p6 = i32::from(plane[base - 7 * step]);
        q6 = i32::from(plane[base + 6 * step]);
        p5 = i32::from(plane[base - 6 * step]);
        q5 = i32::from(plane[base + 5 * step]);
        p4 = i32::from(plane[base - 5 * step]);
        q4 = i32::from(plane[base + 4 * step]);
        (p6 - p0).abs() <= flat_thr
            && (q6 - q0).abs() <= flat_thr
            && (p5 - p0).abs() <= flat_thr
            && (q5 - q0).abs() <= flat_thr
            && (p4 - p0).abs() <= flat_thr
            && (q4 - q0).abs() <= flat_thr
    } else {
        false
    };
    if fl == 6 {
        plane[base - 2 * step] = ((3 * p2 + 2 * p1 + 2 * p0 + q0 + 4) >> 3) as u16;
        plane[base - step] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u16;
        plane[base] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u16;
        plane[base + step] = ((p0 + 2 * q0 + 2 * q1 + 3 * q2 + 4) >> 3) as u16;
    } else if fl == 8 || !flat2 {
        let s0 = p3 + p2 + p1 + p0 + q0;
        plane[base - 3 * step] = ((2 * p3 + s0 + p2 + 4) >> 3) as u16;
        plane[base - 2 * step] = ((p3 + s0 + q1 + p1 + 4) >> 3) as u16;
        plane[base - step] = ((s0 + q1 + q2 + p0 + 4) >> 3) as u16;
        let s1 = p2 + p1 + p0 + q0 + q1 + q2 + q3;
        plane[base] = ((s1 + q0 + 4) >> 3) as u16;
        plane[base + step] = ((s1 - p2 + q3 + q1 + 4) >> 3) as u16;
        plane[base + 2 * step] = ((s1 - p2 - p1 + 2 * q3 + q2 + 4) >> 3) as u16;
    } else {
        let pad = [
            p6, p6, p6, p6, p6, p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, q6, q6, q6,
            q6, q6,
        ];
        let mut win = 6 * p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0;
        for k in 0..12 {
            let center = pad[k + 5] + pad[k + 6] + pad[k + 7];
            let v = ((win + center + 8) >> 4) as u16;
            if k < 6 {
                plane[base - (6 - k) * step] = v;
            } else {
                plane[base + (k - 6) * step] = v;
            }
            if k < 11 {
                win += pad[k + 13] - pad[k];
            }
        }
    }
}

#[inline]
pub(crate) fn av1_lpf_h_valid(
    len: usize,
    base: usize,
    stride: usize,
    count: usize,
    filter_len: u8,
) -> bool {
    let Some((pre, post)) = av1_lpf_radius(filter_len) else {
        return false;
    };
    if count == 0 || stride < count {
        return false;
    }
    let Some(pre_off) = pre.checked_mul(stride) else {
        return false;
    };
    let Some(end) = post
        .checked_mul(stride)
        .and_then(|o| base.checked_add(o))
        .and_then(|o| o.checked_add(count))
    else {
        return false;
    };
    base >= pre_off && end <= len
}

#[inline]
pub(crate) fn av1_lpf_v_valid(
    len: usize,
    base: usize,
    stride: usize,
    count: usize,
    filter_len: u8,
) -> bool {
    let Some((pre, post)) = av1_lpf_radius(filter_len) else {
        return false;
    };
    if count == 0 || stride < pre + post + 1 || base < pre {
        return false;
    }
    let Some(end) = (count - 1)
        .checked_mul(stride)
        .and_then(|o| base.checked_add(o))
        .and_then(|o| o.checked_add(post + 1))
    else {
        return false;
    };
    end <= len
}

/// Scalar reference for [`crate::av1_lpf_h_edge_u16`].
pub fn av1_lpf_h_edge_u16(
    plane: &mut [u16],
    base: usize,
    stride: usize,
    count: usize,
    p: Av1LpfParams,
    bit_depth: u8,
) {
    if !matches!(bit_depth, 10 | 12)
        || !av1_lpf_h_valid(plane.len(), base, stride, count, p.filter_len)
    {
        return;
    }
    for k in 0..count {
        av1_lpf_sample_u16(plane, base + k, stride, p, bit_depth);
    }
}

/// Scalar reference for [`crate::av1_lpf_v_edge_u16`].
pub fn av1_lpf_v_edge_u16(
    plane: &mut [u16],
    base: usize,
    stride: usize,
    count: usize,
    p: Av1LpfParams,
    bit_depth: u8,
) {
    if !matches!(bit_depth, 10 | 12)
        || !av1_lpf_v_valid(plane.len(), base, stride, count, p.filter_len)
    {
        return;
    }
    for k in 0..count {
        av1_lpf_sample_u16(plane, base + k * stride, 1, p, bit_depth);
    }
}

/// Scalar reference for [`crate::av1_wiener_chunk_u16`].
pub fn av1_wiener_chunk_u16(
    pad: &[[u16; 38]],
    dst: &mut [u16],
    stride: usize,
    dims: (usize, usize),
    wiener: [[i8; 3]; 2],
    bit_depth: u8,
) {
    let (w, h) = dims;
    if !matches!(bit_depth, 10 | 12)
        || w == 0
        || h == 0
        || w > 32
        || h > 32
        || pad.len() < h + 6
        || !av1_rect_fits(dst.len(), stride, w, h)
    {
        return;
    }
    let (r0, r1) = if bit_depth == 12 {
        (5u32, 9u32)
    } else {
        (3u32, 11u32)
    };
    let bd = u32::from(bit_depth);
    let offset = 1i32 << (bd + 7 - r0 - 1);
    let lo = -offset;
    let hi = ((1i32 << (bd + 8 - r0)) - 1) - offset;
    let max_v = (1i32 << bd) - 1;
    let (v0, v1, v2) = (
        i32::from(wiener[0][0]),
        i32::from(wiener[0][1]),
        i32::from(wiener[0][2]),
    );
    let v3 = 128 - 2 * (v0 + v1 + v2);
    let (h0, h1, h2) = (
        i32::from(wiener[1][0]),
        i32::from(wiener[1][1]),
        i32::from(wiener[1][2]),
    );
    let h3 = 128 - 2 * (h0 + h1 + h2);
    let rnd0 = 1i32 << (r0 - 1);
    let rnd1 = 1i32 << (r1 - 1);

    let mut inter = [[0i32; 32]; 38];
    for (r, irow) in inter[..h + 6].iter_mut().enumerate() {
        let pr = &pad[r];
        for (c, cell) in irow[..w].iter_mut().enumerate() {
            let s = h0 * (i32::from(pr[c]) + i32::from(pr[c + 6]))
                + h1 * (i32::from(pr[c + 1]) + i32::from(pr[c + 5]))
                + h2 * (i32::from(pr[c + 2]) + i32::from(pr[c + 4]))
                + h3 * i32::from(pr[c + 3]);
            *cell = ((s + rnd0) >> r0).clamp(lo, hi);
        }
    }
    for r in 0..h {
        let out = &mut dst[r * stride..r * stride + w];
        for (c, cell) in out.iter_mut().enumerate() {
            let s = v0 * (inter[r][c] + inter[r + 6][c])
                + v1 * (inter[r + 1][c] + inter[r + 5][c])
                + v2 * (inter[r + 2][c] + inter[r + 4][c])
                + v3 * inter[r + 3][c];
            *cell = ((s + rnd1) >> r1).clamp(0, max_v) as u16;
        }
    }
}

#[inline(always)]
fn av1_yuv_to_u16(v: f32, max_f: f32) -> u16 {
    (v.clamp(0.0, 1.0) * max_f).round() as u16
}

/// Scalar reference for [`crate::av1_yuv16_to_rgb_row`].
pub fn av1_yuv16_to_rgb_row(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    out: &mut [[u16; 3]],
    sx1: bool,
    p: &Av1Yuv8Params,
    max_val: u16,
) {
    let uv_len = u.len().min(v.len());
    let max_n = if sx1 {
        uv_len.saturating_mul(2)
    } else {
        uv_len
    };
    let n = y.len().min(out.len()).min(max_n);
    let max_f = f32::from(max_val);
    for i in 0..n {
        let ci = if sx1 { i >> 1 } else { i };
        let yn = (f32::from(y[i]) - p.y_off) * p.y_scale;
        let cb = (f32::from(u[ci]) - p.c_mid) * p.c_scale;
        let cr = (f32::from(v[ci]) - p.c_mid) * p.c_scale;
        let r = yn + p.k_rcr * cr;
        let g = yn - p.k_gcb * cb - p.k_gcr * cr;
        let b = yn + p.k_bcb * cb;
        out[i] = [
            av1_yuv_to_u16(r, max_f),
            av1_yuv_to_u16(g, max_f),
            av1_yuv_to_u16(b, max_f),
        ];
    }
}

// ============================================================================
// AV1 / AVIF encode & animated-sequence RGBA/GIF scalar references & helpers
// ============================================================================

/// Shared AV1 §7.13.2 inverse DCT butterfly stages (`$n` in `2..=5`).
macro_rules! av1_dct_inv_stages {
    ($n:expr, $rot:expr, $had:expr) => {{
        if $n >= 5 {
            for i in 0..8 {
                $rot(
                    16 + i,
                    31 - i,
                    6 + (($crate::scalar::av1_brev(3, 7 - i) as i32) << 3),
                    false,
                );
            }
        }
        if $n >= 4 {
            for i in 0..4 {
                $rot(
                    8 + i,
                    15 - i,
                    12 + (($crate::scalar::av1_brev(2, 3 - i) as i32) << 4),
                    false,
                );
            }
        }
        if $n >= 5 {
            for i in 0..8 {
                $had(16 + 2 * i, 17 + 2 * i, (i & 1) != 0);
            }
        }
        if $n >= 3 {
            for i in 0..2 {
                $rot(4 + i, 7 - i, 56 - 32 * (i as i32), false);
            }
        }
        if $n >= 4 {
            for i in 0..4 {
                $had(8 + 2 * i, 9 + 2 * i, (i & 1) != 0);
            }
        }
        if $n >= 5 {
            for i in 0..2 {
                for j in 0..2 {
                    let ang = 24 + ((j as i32) << 6) + (((1 - i) as i32) << 5);
                    $rot(30 - 4 * i - j, 17 + 4 * i + j, ang, true);
                }
            }
        }
        for i in 0..2 {
            $rot(2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0);
        }
        if $n >= 3 {
            for i in 0..2 {
                $had(4 + 2 * i, 5 + 2 * i, i != 0);
            }
        }
        if $n >= 4 {
            for i in 0..2 {
                $rot(14 - i, 9 + i, 48 + 64 * (i as i32), true);
            }
        }
        if $n >= 5 {
            for i in 0..4 {
                for j in 0..2 {
                    $had(16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0);
                }
            }
        }
        for i in 0..2 {
            $had(i, 3 - i, false);
        }
        if $n >= 3 {
            $rot(6, 5, 32, true);
        }
        if $n >= 4 {
            for i in 0..2 {
                for j in 0..2 {
                    $had(8 + 4 * i + j, 11 + 4 * i - j, i != 0);
                }
            }
        }
        if $n >= 5 {
            for i in 0..4 {
                $rot(29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true);
            }
        }
        if $n >= 3 {
            for i in 0..4 {
                $had(i, 7 - i, false);
            }
        }
        if $n >= 4 {
            for i in 0..2 {
                $rot(13 - i, 10 + i, 32, true);
            }
        }
        if $n >= 5 {
            for i in 0..2 {
                for j in 0..4 {
                    $had(16 + i * 8 + j, 23 + i * 8 - j, i != 0);
                }
            }
        }
        if $n >= 4 {
            for i in 0..8 {
                $had(i, 15 - i, false);
            }
        }
        if $n >= 5 {
            for i in 0..4 {
                $rot(27 - i, 20 + i, 32, true);
            }
            for i in 0..16 {
                $had(i, 31 - i, false);
            }
        }
    }};
}

/// Exact reverse of [`av1_dct_inv_stages!`] for forward DCT (`$n` in `2..=5`).
macro_rules! av1_dct_fwd_stages {
    ($n:expr, $rot:expr, $had:expr) => {{
        if $n >= 5 {
            for i in (0..16).rev() {
                $had(i, 31 - i, false);
            }
            for i in (0..4).rev() {
                $rot(27 - i, 20 + i, 32, true);
            }
        }
        if $n >= 4 {
            for i in (0..8).rev() {
                $had(i, 15 - i, false);
            }
        }
        if $n >= 5 {
            for i in (0..2).rev() {
                for j in (0..4).rev() {
                    $had(16 + i * 8 + j, 23 + i * 8 - j, i != 0);
                }
            }
        }
        if $n >= 4 {
            for i in (0..2).rev() {
                $rot(13 - i, 10 + i, 32, true);
            }
        }
        if $n >= 3 {
            for i in (0..4).rev() {
                $had(i, 7 - i, false);
            }
        }
        if $n >= 5 {
            for i in (0..4).rev() {
                $rot(29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true);
            }
        }
        if $n >= 4 {
            for i in (0..2).rev() {
                for j in (0..2).rev() {
                    $had(8 + 4 * i + j, 11 + 4 * i - j, i != 0);
                }
            }
        }
        if $n >= 3 {
            $rot(6, 5, 32, true);
        }
        for i in (0..2).rev() {
            $had(i, 3 - i, false);
        }
        if $n >= 5 {
            for i in (0..4).rev() {
                for j in (0..2).rev() {
                    $had(16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0);
                }
            }
        }
        if $n >= 4 {
            for i in (0..2).rev() {
                $rot(14 - i, 9 + i, 48 + 64 * (i as i32), true);
            }
        }
        if $n >= 3 {
            for i in (0..2).rev() {
                $had(4 + 2 * i, 5 + 2 * i, i != 0);
            }
        }
        for i in (0..2).rev() {
            $rot(2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0);
        }
        if $n >= 5 {
            for i in (0..2).rev() {
                for j in (0..2).rev() {
                    let ang = 24 + ((j as i32) << 6) + (((1 - i) as i32) << 5);
                    $rot(30 - 4 * i - j, 17 + 4 * i + j, ang, true);
                }
            }
        }
        if $n >= 4 {
            for i in (0..4).rev() {
                $had(8 + 2 * i, 9 + 2 * i, (i & 1) != 0);
            }
        }
        if $n >= 3 {
            for i in (0..2).rev() {
                $rot(4 + i, 7 - i, 56 - 32 * (i as i32), false);
            }
        }
        if $n >= 5 {
            for i in (0..8).rev() {
                $had(16 + 2 * i, 17 + 2 * i, (i & 1) != 0);
            }
        }
        if $n >= 4 {
            for i in (0..4).rev() {
                $rot(
                    8 + i,
                    15 - i,
                    12 + (($crate::scalar::av1_brev(2, 3 - i) as i32) << 4),
                    false,
                );
            }
        }
        if $n >= 5 {
            for i in (0..8).rev() {
                $rot(
                    16 + i,
                    31 - i,
                    6 + (($crate::scalar::av1_brev(3, 7 - i) as i32) << 3),
                    false,
                );
            }
        }
    }};
}

/// Shared AV1 §7.13.2 inverse ADST-8 butterfly stages.
macro_rules! av1_adst8_inv_stages {
    ($rot:expr, $had:expr) => {{
        for i in 0..4 {
            $rot(2 * i, 2 * i + 1, 60 - 16 * (i as i32), true);
        }
        for i in 0..4 {
            $had(i, 4 + i, false);
        }
        for i in 0..2 {
            $rot(4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true);
        }
        for i in 0..2 {
            for j in 0..2 {
                $had(4 * j + i, 2 + 4 * j + i, false);
            }
        }
        for i in 0..2 {
            $rot(2 + 4 * i, 3 + 4 * i, 32, true);
        }
    }};
}

/// Exact reverse of [`av1_adst8_inv_stages!`] for forward ADST-8.
macro_rules! av1_adst8_fwd_stages {
    ($rot:expr, $had:expr) => {{
        for i in (0..2).rev() {
            $rot(2 + 4 * i, 3 + 4 * i, 32, true);
        }
        for i in (0..2).rev() {
            for j in (0..2).rev() {
                $had(4 * j + i, 2 + 4 * j + i, false);
            }
        }
        for i in (0..2).rev() {
            $rot(4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true);
        }
        for i in (0..4).rev() {
            $had(i, 4 + i, false);
        }
        for i in (0..4).rev() {
            $rot(2 * i, 2 * i + 1, 60 - 16 * (i as i32), true);
        }
    }};
}

/// Shared AV1 §7.13.2 inverse ADST-16 butterfly stages.
macro_rules! av1_adst16_inv_stages {
    ($rot:expr, $had:expr) => {{
        for i in 0..8 {
            $rot(2 * i, 2 * i + 1, 62 - 8 * (i as i32), true);
        }
        for i in 0..8 {
            $had(i, 8 + i, false);
        }
        for i in 0..2 {
            $rot(8 + 2 * i, 9 + 2 * i, 56 - 32 * (i as i32), true);
            $rot(13 + 2 * i, 12 + 2 * i, 8 + 32 * (i as i32), true);
        }
        for i in 0..4 {
            for j in 0..2 {
                $had(8 * j + i, 4 + 8 * j + i, false);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                $rot(4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * (i as i32), true);
            }
        }
        for i in 0..2 {
            for j in 0..4 {
                $had(4 * j + i, 2 + 4 * j + i, false);
            }
        }
        for i in 0..4 {
            $rot(2 + 4 * i, 3 + 4 * i, 32, true);
        }
    }};
}

/// Exact reverse of [`av1_adst16_inv_stages!`] for forward ADST-16.
macro_rules! av1_adst16_fwd_stages {
    ($rot:expr, $had:expr) => {{
        for i in (0..4).rev() {
            $rot(2 + 4 * i, 3 + 4 * i, 32, true);
        }
        for i in (0..2).rev() {
            for j in (0..4).rev() {
                $had(4 * j + i, 2 + 4 * j + i, false);
            }
        }
        for i in (0..2).rev() {
            for j in (0..2).rev() {
                $rot(4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * (i as i32), true);
            }
        }
        for i in (0..4).rev() {
            for j in (0..2).rev() {
                $had(8 * j + i, 4 + 8 * j + i, false);
            }
        }
        for i in (0..2).rev() {
            $rot(13 + 2 * i, 12 + 2 * i, 8 + 32 * (i as i32), true);
            $rot(8 + 2 * i, 9 + 2 * i, 56 - 32 * (i as i32), true);
        }
        for i in (0..8).rev() {
            $had(i, 8 + i, false);
        }
        for i in (0..8).rev() {
            $rot(2 * i, 2 * i + 1, 62 - 8 * (i as i32), true);
        }
    }};
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) use {
    av1_adst8_fwd_stages, av1_adst8_inv_stages, av1_adst16_fwd_stages, av1_adst16_inv_stages,
    av1_dct_fwd_stages, av1_dct_inv_stages,
};

#[inline(always)]
pub(crate) const fn av1_adst_out_idx(log2_n: usize, i: usize) -> usize {
    let a = (i >> 3) & 1;
    let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
    let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
    let d = (i & 1) ^ ((i >> 1) & 1);
    ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - log2_n)
}

#[inline(always)]
pub(crate) fn av1_enc_tx_valid(
    log2_n: u8,
    col_kind: Av1Tx1d,
    row_kind: Av1Tx1d,
    bit_depth: u8,
    in_len: usize,
    out_len: usize,
) -> bool {
    if !(2..=5).contains(&log2_n) || !matches!(bit_depth, 8 | 10 | 12) {
        return false;
    }
    if !av1_tx_kind_valid(col_kind, log2_n) || !av1_tx_kind_valid(row_kind, log2_n) {
        return false;
    }
    let n = 1usize << log2_n;
    let count = n * n;
    in_len >= count && out_len >= count
}

#[inline(always)]
pub(crate) fn av1_quant_valid(p: &crate::Av1QuantParams) -> bool {
    p.dc_q > 0
        && p.ac_q > 0
        && matches!(p.dq_denom, 1 | 2)
        && matches!(p.bit_depth, 8 | 10 | 12)
        && (0..=8).contains(&p.round_num_dc)
        && (0..=8).contains(&p.round_num_ac)
}

/// Exact unsigned reciprocal multiplier `(mul, shift_minus_32)` for non-power-of-two
/// `q` in `3..=65535`, satisfying `((num as u64 * mul as u64) >> (32 + k)) == num / q`
/// for every `0 <= num < 2^31`. Returns `None` when `q` is a power of two.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) const fn av1_recip_div_u32(q: u32) -> Option<(u32, u32)> {
    if q.is_power_of_two() {
        return None;
    }
    let k = 31 - q.leading_zeros();
    let mul = (1u64 << (32 + k)).div_ceil(q as u64) as u32;
    Some((mul, k))
}

#[inline(always)]
fn av1_enc_round2_i64(x: i64, n: u32) -> i32 {
    if n == 0 {
        x as i32
    } else {
        ((x + (1i64 << (n - 1))) >> n) as i32
    }
}

#[inline(always)]
fn av1_enc_round2_i32(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        x.wrapping_add(1i32 << (n - 1)) >> n
    }
}

#[inline(always)]
fn av1_enc_rot_fwd(t: &mut [i32], a: usize, b: usize, angle: i32, flip: bool) {
    let (ta, tb) = if flip {
        (i64::from(t[b]), i64::from(t[a]))
    } else {
        (i64::from(t[a]), i64::from(t[b]))
    };
    let c = i64::from(av1_cos128(-angle));
    let sn = i64::from(av1_sin128(-angle));
    t[a] = av1_enc_round2_i64(ta * c - tb * sn, 12);
    t[b] = av1_enc_round2_i64(ta * sn + tb * c, 12);
}

#[inline(always)]
fn av1_enc_had_fwd(t: &mut [i32], a: usize, b: usize, flip: bool) {
    let (ia, ib) = if flip { (b, a) } else { (a, b) };
    let x = t[ia];
    let y = t[ib];
    t[ia] = x.wrapping_add(y);
    t[ib] = x.wrapping_sub(y);
}

#[inline(always)]
fn av1_enc_rot_inv(
    t: &mut [i32],
    a: usize,
    b: usize,
    angle: i32,
    flip: bool,
    (lo, hi): (i32, i32),
    overflow: &mut bool,
) {
    let c = i64::from(av1_cos128(angle));
    let sn = i64::from(av1_sin128(angle));
    let ta = i64::from(t[a]);
    let tb = i64::from(t[b]);
    let x = av1_enc_round2_i64(ta * c - tb * sn, 12);
    let y = av1_enc_round2_i64(ta * sn + tb * c, 12);
    if x < lo || x > hi || y < lo || y > hi {
        *overflow = true;
    }
    if flip {
        t[a] = y;
        t[b] = x;
    } else {
        t[a] = x;
        t[b] = y;
    }
}

#[inline(always)]
fn av1_enc_had_inv(t: &mut [i32], a: usize, b: usize, flip: bool, (lo, hi): (i32, i32)) {
    let (ia, ib) = if flip { (b, a) } else { (a, b) };
    let x = t[ia];
    let y = t[ib];
    t[ia] = x.wrapping_add(y).clamp(lo, hi);
    t[ib] = x.wrapping_sub(y).clamp(lo, hi);
}

#[inline(always)]
fn av1_enc_idtx_1d(t: &mut [i32], log2_n: usize) {
    let n = 1usize << log2_n;
    match log2_n {
        2 => {
            for v in &mut t[..n] {
                *v = av1_enc_round2_i64(i64::from(*v) * 5793, 12);
            }
        }
        3 => {
            for v in &mut t[..n] {
                *v = v.wrapping_mul(2);
            }
        }
        4 => {
            for v in &mut t[..n] {
                *v = av1_enc_round2_i64(i64::from(*v) * 11_586, 12);
            }
        }
        _ => {
            for v in &mut t[..n] {
                *v = v.wrapping_mul(4);
            }
        }
    }
}

fn av1_enc_fwd_1d(t: &mut [i32], kind: Av1Tx1d, log2_n: usize) {
    let n = 1usize << log2_n;
    match kind {
        Av1Tx1d::Dct => {
            av1_dct_fwd_stages!(
                log2_n,
                |a, b, ang, fl| av1_enc_rot_fwd(t, a, b, ang, fl),
                |a, b, fl| av1_enc_had_fwd(t, a, b, fl)
            );
            let mut cp = [0i32; 32];
            cp[..n].copy_from_slice(&t[..n]);
            for (i, slot) in t[..n].iter_mut().enumerate() {
                *slot = cp[av1_brev(log2_n, i)];
            }
        }
        Av1Tx1d::Adst => {
            if log2_n == 2 {
                let (x0, x1, x2, x3) = (
                    i64::from(t[0]),
                    i64::from(t[1]),
                    i64::from(t[2]),
                    i64::from(t[3]),
                );
                let s0 = x0 + x3;
                let s1 = x1 + x3;
                let s3 = x0 + x1 - x3;
                t[0] = av1_enc_round2_i64(1321 * s0 + 2482 * s1 + 3344 * x2, 12);
                t[1] = av1_enc_round2_i64(3344 * s3, 12);
                t[2] = av1_enc_round2_i64(3803 * s0 - 1321 * s1 - 3344 * x2, 12);
                t[3] = av1_enc_round2_i64(2482 * s0 - 3803 * s1 + 3344 * x2, 12);
                return;
            }
            let mut cp = [0i32; 16];
            for (i, &v) in t[..n].iter().enumerate() {
                cp[av1_adst_out_idx(log2_n, i)] = if (i & 1) != 0 { v.wrapping_neg() } else { v };
            }
            if log2_n == 3 {
                av1_adst8_fwd_stages!(
                    |a, b, ang, fl| av1_enc_rot_fwd(&mut cp, a, b, ang, fl),
                    |a, b, fl| av1_enc_had_fwd(&mut cp, a, b, fl)
                );
            } else {
                av1_adst16_fwd_stages!(
                    |a, b, ang, fl| av1_enc_rot_fwd(&mut cp, a, b, ang, fl),
                    |a, b, fl| av1_enc_had_fwd(&mut cp, a, b, fl)
                );
            }
            for (i, &v) in cp[..n].iter().enumerate() {
                let idx = if (i & 1) != 0 { i - 1 } else { n - i - 1 };
                t[idx] = v;
            }
        }
        Av1Tx1d::Idtx => av1_enc_idtx_1d(t, log2_n),
    }
}

#[inline(always)]
fn av1_in_signed_bits(v: i64, bits: u32) -> bool {
    let lim = 1i64 << (bits - 1);
    v >= -lim && v < lim
}

fn av1_enc_inv_1d(
    t: &mut [i32],
    kind: Av1Tx1d,
    log2_n: usize,
    range_bits: u32,
    overflow: &mut bool,
) {
    let n = 1usize << log2_n;
    let lim = (-(1i32 << (range_bits - 1)), (1i32 << (range_bits - 1)) - 1);
    match kind {
        Av1Tx1d::Dct => {
            let mut cp = [0i32; 32];
            cp[..n].copy_from_slice(&t[..n]);
            for (i, slot) in t[..n].iter_mut().enumerate() {
                *slot = cp[av1_brev(log2_n, i)];
            }
            av1_dct_inv_stages!(
                log2_n,
                |a, b, ang, fl| av1_enc_rot_inv(t, a, b, ang, fl, lim, overflow),
                |a, b, fl| av1_enc_had_inv(t, a, b, fl, lim)
            );
        }
        Av1Tx1d::Adst => {
            if log2_n == 2 {
                let (t0, t1, t2, t3) = (
                    i64::from(t[0]),
                    i64::from(t[1]),
                    i64::from(t[2]),
                    i64::from(t[3]),
                );
                let r12 = range_bits + 12;
                let s0a = 1321 * t0;
                let s1a = 2482 * t0;
                let s3 = 3344 * t1;
                let s3a = 3803 * t2;
                let s4 = 1321 * t2;
                let s5 = 2482 * t3;
                let s6 = 3803 * t3;
                let a7 = t0 - t2;
                let b7 = a7 + t3;
                let s0b = s0a + s3a;
                let s1b = s1a - s4;
                let s2 = 3344 * b7;
                let s0 = s0b + s5;
                let s1 = s1b - s6;
                let x0 = s0 + s3;
                let x1 = s1 + s3;
                let x2 = s2;
                let x3a = s0 + s1;
                let x3 = x3a - s3;
                if !av1_in_signed_bits(a7, range_bits + 1)
                    || !av1_in_signed_bits(b7, range_bits)
                    || [
                        s0a, s1a, s3, s3a, s4, s5, s6, s0b, s1b, s2, s0, s1, x0, x1, x3a, x3,
                    ]
                    .iter()
                    .any(|&v| !av1_in_signed_bits(v, r12))
                {
                    *overflow = true;
                }
                t[0] = av1_enc_round2_i64(x0, 12);
                t[1] = av1_enc_round2_i64(x1, 12);
                t[2] = av1_enc_round2_i64(x2, 12);
                t[3] = av1_enc_round2_i64(x3, 12);
                return;
            }
            let mut cp = [0i32; 16];
            cp[..n].copy_from_slice(&t[..n]);
            for (i, slot) in t[..n].iter_mut().enumerate() {
                let idx = if (i & 1) != 0 { i - 1 } else { n - i - 1 };
                *slot = cp[idx];
            }
            if log2_n == 3 {
                av1_adst8_inv_stages!(
                    |a, b, ang, fl| av1_enc_rot_inv(t, a, b, ang, fl, lim, overflow),
                    |a, b, fl| av1_enc_had_inv(t, a, b, fl, lim)
                );
            } else {
                av1_adst16_inv_stages!(
                    |a, b, ang, fl| av1_enc_rot_inv(t, a, b, ang, fl, lim, overflow),
                    |a, b, fl| av1_enc_had_inv(t, a, b, fl, lim)
                );
            }
            cp[..n].copy_from_slice(&t[..n]);
            for (i, slot) in t[..n].iter_mut().enumerate() {
                let v = cp[av1_adst_out_idx(log2_n, i)];
                *slot = if (i & 1) != 0 { v.wrapping_neg() } else { v };
            }
        }
        Av1Tx1d::Idtx => av1_enc_idtx_1d(t, log2_n),
    }
}

/// Scalar reference for [`crate::av1_fwd_tx_2d`].
pub fn av1_fwd_tx_2d(
    res: &[i32],
    coeff: &mut [i32],
    log2_n: u8,
    col_kind: Av1Tx1d,
    row_kind: Av1Tx1d,
    bit_depth: u8,
) {
    if !av1_enc_tx_valid(
        log2_n,
        col_kind,
        row_kind,
        bit_depth,
        res.len(),
        coeff.len(),
    ) {
        return;
    }
    let ln = usize::from(log2_n);
    let n = 1usize << ln;
    let (mid_shift, post_shift) = match log2_n {
        2 => (0u32, 0u32),
        3 => (1, 0),
        4 => (2, 0),
        _ => (2, 2),
    };
    let mut line = [0i32; 32];
    for j in 0..n {
        for i in 0..n {
            line[i] = res[i * n + j].wrapping_shl(2);
        }
        av1_enc_fwd_1d(&mut line[..n], col_kind, ln);
        for i in 0..n {
            coeff[i * n + j] = av1_enc_round2_i32(line[i], mid_shift);
        }
    }
    let dq_lim = 1i32 << (7 + u32::from(bit_depth));
    for i in 0..n {
        let row = &mut coeff[i * n..(i + 1) * n];
        line[..n].copy_from_slice(row);
        av1_enc_fwd_1d(&mut line[..n], row_kind, ln);
        for j in 0..n {
            row[j] = av1_enc_round2_i32(line[j], post_shift).clamp(-dq_lim, dq_lim - 1);
        }
    }
}

/// Scalar reference for [`crate::av1_inv_tx_2d_checked`].
pub fn av1_inv_tx_2d_checked(
    dequant: &[i32],
    res_out: &mut [i32],
    log2_n: u8,
    col_kind: Av1Tx1d,
    row_kind: Av1Tx1d,
    bit_depth: u8,
) -> bool {
    if !av1_enc_tx_valid(
        log2_n,
        col_kind,
        row_kind,
        bit_depth,
        dequant.len(),
        res_out.len(),
    ) {
        return false;
    }
    let ln = usize::from(log2_n);
    let n = 1usize << ln;
    let row_shift = match log2_n {
        2 => 0u32,
        3 => 1,
        _ => 2,
    };
    let row_r = u32::from(bit_depth) + 8;
    let col_r = (u32::from(bit_depth) + 6).max(16);
    let col_lo = -(1i32 << (col_r - 1));
    let col_hi = (1i32 << (col_r - 1)) - 1;
    let mut overflow = false;
    let mut line = [0i32; 32];

    for i in 0..n {
        let src = &dequant[i * n..(i + 1) * n];
        let dst = &mut res_out[i * n..(i + 1) * n];
        if src.iter().all(|&v| v == 0) {
            dst.fill(0);
            continue;
        }
        line[..n].copy_from_slice(src);
        av1_enc_inv_1d(&mut line[..n], row_kind, ln, row_r, &mut overflow);
        for j in 0..n {
            dst[j] = av1_enc_round2_i32(line[j], row_shift).clamp(col_lo, col_hi);
        }
    }
    for j in 0..n {
        for i in 0..n {
            line[i] = res_out[i * n + j];
        }
        av1_enc_inv_1d(&mut line[..n], col_kind, ln, col_r, &mut overflow);
        for i in 0..n {
            res_out[i * n + j] = av1_enc_round2_i32(line[i], 4);
        }
    }
    !overflow
}

/// Scalar reference for [`crate::av1_quantize_block`].
pub fn av1_quantize_block(
    coeff: &[i32],
    quant: &mut [i32],
    iscan: &[u16],
    p: &crate::Av1QuantParams,
) -> usize {
    let count = coeff.len().min(quant.len()).min(iscan.len());
    if count == 0 || !av1_quant_valid(p) {
        return 0;
    }
    let denom = i64::from(p.dq_denom);
    let dq_hi = (1i64 << (7 + u32::from(p.bit_depth))) - 1;
    let max_prod = (dq_hi * denom).min(0x00FF_FFFF);
    let dc_q = i64::from(p.dc_q);
    let ac_q = i64::from(p.ac_q);
    let max_q_dc = (max_prod / dc_q).min(0x000F_FFFF);
    let max_q_ac = (max_prod / ac_q).min(0x000F_FFFF);
    let dc_bias = (dc_q * i64::from(p.round_num_dc)) >> 3;
    let ac_bias = (ac_q * i64::from(p.round_num_ac)) >> 3;

    let mut eob = 0usize;
    let c0 = coeff[0];
    let a0 = i64::from(c0.unsigned_abs()) * denom;
    let q0 = ((a0 + dc_bias) / dc_q).min(max_q_dc) as i32;
    quant[0] = if c0 < 0 { -q0 } else { q0 };
    if q0 != 0 {
        eob = usize::from(iscan[0]) + 1;
    }
    for i in 1..count {
        let c = coeff[i];
        let a = i64::from(c.unsigned_abs()) * denom;
        let q = ((a + ac_bias) / ac_q).min(max_q_ac) as i32;
        quant[i] = if c < 0 { -q } else { q };
        if q != 0 {
            eob = eob.max(usize::from(iscan[i]) + 1);
        }
    }
    eob
}

/// Scalar reference for [`crate::av1_sad_u16`].
pub fn av1_sad_u16(src: &[u16], src_stride: usize, pred: &[u16], n: usize) -> u64 {
    if n == 0
        || !av1_rect_fits(src.len(), src_stride, n, n)
        || n.checked_mul(n).is_none_or(|c| pred.len() < c)
    {
        return 0;
    }
    let mut acc = 0u64;
    for r in 0..n {
        let srow = &src[r * src_stride..r * src_stride + n];
        let prow = &pred[r * n..(r + 1) * n];
        for (&s, &p) in srow.iter().zip(prow.iter()) {
            acc += u64::from(s.abs_diff(p));
        }
    }
    acc
}

/// Scalar reference for [`crate::av1_satd_u16`].
pub fn av1_satd_u16(src: &[u16], src_stride: usize, pred: &[u16], n: usize) -> u64 {
    if n == 0
        || (n & 3) != 0
        || !av1_rect_fits(src.len(), src_stride, n, n)
        || n.checked_mul(n).is_none_or(|c| pred.len() < c)
    {
        return 0;
    }
    let mut total = 0u64;
    let mut by = 0usize;
    while by < n {
        let mut bx = 0usize;
        while bx < n {
            let mut m = [0i32; 16];
            for r in 0..4 {
                let si = (by + r) * src_stride + bx;
                let pi = (by + r) * n + bx;
                let d0 = i32::from(src[si]) - i32::from(pred[pi]);
                let d1 = i32::from(src[si + 1]) - i32::from(pred[pi + 1]);
                let d2 = i32::from(src[si + 2]) - i32::from(pred[pi + 2]);
                let d3 = i32::from(src[si + 3]) - i32::from(pred[pi + 3]);
                let s0 = d0 + d1;
                let s1 = d0 - d1;
                let s2 = d2 + d3;
                let s3 = d2 - d3;
                m[r * 4] = s0 + s2;
                m[r * 4 + 1] = s0 - s2;
                m[r * 4 + 2] = s1 + s3;
                m[r * 4 + 3] = s1 - s3;
            }
            let mut blk = 0u32;
            for c in 0..4 {
                let s0 = m[c] + m[4 + c];
                let s1 = m[c] - m[4 + c];
                let s2 = m[8 + c] + m[12 + c];
                let s3 = m[8 + c] - m[12 + c];
                blk += (s0 + s2).unsigned_abs()
                    + (s0 - s2).unsigned_abs()
                    + (s1 + s3).unsigned_abs()
                    + (s1 - s3).unsigned_abs();
            }
            total += u64::from(blk);
            bx += 4;
        }
        by += 4;
    }
    (total + 1) >> 1
}

/// Scalar reference for [`crate::av1_sse_i32`].
pub fn av1_sse_i32(a: &[i32], b: &[i32]) -> u64 {
    let mut acc = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = u64::from(x.abs_diff(y));
        acc = acc.wrapping_add(d * d);
    }
    acc
}

#[inline(always)]
fn av1_clamp_round_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0).round() as u8
}

/// Scalar reference for [`crate::av1_rgb8_to_yuv444_row`].
pub fn av1_rgb8_to_yuv444_row(
    src: &[u8],
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    p: &crate::Av1RgbToYuvParams,
) {
    let ch = usize::from(p.channels);
    if ch != 3 && ch != 4 {
        return;
    }
    let n = (src.len() / ch).min(y.len()).min(u.len()).min(v.len());
    for i in 0..n {
        let off = i * ch;
        let r = f32::from(src[off]);
        let g = f32::from(src[off + 1]);
        let b = f32::from(src[off + 2]);
        let yf = p.kr * r + p.kg * g + p.kb * b;
        let cb = (b - yf) / p.cb_denom + p.c_mid;
        let cr = (r - yf) / p.cr_denom + p.c_mid;
        y[i] = av1_clamp_round_u8(yf);
        u[i] = av1_clamp_round_u8(cb);
        v[i] = av1_clamp_round_u8(cr);
    }
}

#[inline(always)]
pub(crate) fn av1_yuv420_pair_width(
    row0_len: usize,
    row1_len: usize,
    y0_len: usize,
    y1_len: usize,
    u_len: usize,
    v_len: usize,
    ch: usize,
) -> usize {
    let max_uv_w = u_len.min(v_len).saturating_mul(2);
    (row0_len / ch)
        .min(row1_len / ch)
        .min(y0_len)
        .min(y1_len)
        .min(max_uv_w)
}

/// Scalar reference for [`crate::av1_rgb8_to_yuv420_pair`].
pub fn av1_rgb8_to_yuv420_pair(
    row0: &[u8],
    row1: &[u8],
    y0: &mut [u8],
    y1: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    p: &crate::Av1RgbToYuvParams,
) {
    let ch = usize::from(p.channels);
    if ch != 3 && ch != 4 {
        return;
    }
    let w = av1_yuv420_pair_width(
        row0.len(),
        row1.len(),
        y0.len(),
        y1.len(),
        u.len(),
        v.len(),
        ch,
    );
    let weight_alpha = ch == 4 && p.weight_alpha;
    for (row, yout) in [(row0, y0), (row1, y1)] {
        for (x, slot) in yout[..w].iter_mut().enumerate() {
            let off = x * ch;
            let yf = p.kr * f32::from(row[off])
                + p.kg * f32::from(row[off + 1])
                + p.kb * f32::from(row[off + 2]);
            *slot = av1_clamp_round_u8(yf);
        }
    }
    let uv_w = w.div_ceil(2);
    for cx in 0..uv_w {
        let x0 = cx * 2;
        let x_end = (x0 + 2).min(w);
        let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
        let (mut ar, mut ag, mut ab, mut acnt) = (0u32, 0u32, 0u32, 0u32);
        for row in [row0, row1] {
            for px in x0..x_end {
                let off = px * ch;
                let r = u32::from(row[off]);
                let g = u32::from(row[off + 1]);
                let b = u32::from(row[off + 2]);
                ar += r;
                ag += g;
                ab += b;
                acnt += 1;
                if !weight_alpha || row[off + 3] > 0 {
                    sr += r;
                    sg += g;
                    sb += b;
                    cnt += 1;
                }
            }
        }
        let (tr, tg, tb, n) = if cnt > 0 {
            (sr, sg, sb, cnt)
        } else {
            (ar, ag, ab, acnt)
        };
        let inv = 1.0f32 / (n as f32);
        let rf = (tr as f32) * inv;
        let gf = (tg as f32) * inv;
        let bf = (tb as f32) * inv;
        let yf = p.kr * rf + p.kg * gf + p.kb * bf;
        u[cx] = av1_clamp_round_u8((bf - yf) / p.cb_denom + p.c_mid);
        v[cx] = av1_clamp_round_u8((rf - yf) / p.cr_denom + p.c_mid);
    }
}

/// Scalar reference for [`crate::rgba_blend_over_u8`].
pub fn rgba_blend_over_u8(dst: &mut [[u8; 4]], src: &[[u8; 4]]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let sa = u32::from(s[3]);
        if sa == 0 {
            continue;
        }
        let da = u32::from(d[3]);
        if sa == 255 || da == 0 {
            *d = s;
            continue;
        }
        let sa_255 = sa * 255;
        let da_inv = da * (255 - sa);
        let out_a_255 = sa_255 + da_inv;
        let half = out_a_255 / 2;
        d[0] = ((u32::from(s[0]) * sa_255 + u32::from(d[0]) * da_inv + half) / out_a_255) as u8;
        d[1] = ((u32::from(s[1]) * sa_255 + u32::from(d[1]) * da_inv + half) / out_a_255) as u8;
        d[2] = ((u32::from(s[2]) * sa_255 + u32::from(d[2]) * da_inv + half) / out_a_255) as u8;
        d[3] = ((out_a_255 + 127) / 255) as u8;
    }
}

/// Scalar reference for [`crate::rgba_diff_bounds_u8`].
pub fn rgba_diff_bounds_u8(a: &[[u8; 4]], b: &[[u8; 4]]) -> Option<(usize, usize)> {
    let n = a.len().min(b.len());
    let first = (0..n).find(|&i| a[i] != b[i])?;
    let last = (first..n).rfind(|&i| a[i] != b[i]).unwrap_or(first);
    Some((first, last + 1))
}

/// Scalar reference for [`crate::rgba_to_rgb_copy`].
pub fn rgba_to_rgb_copy(src: &[[u8; 4]], dst: &mut [u8]) {
    let dst_px = dst.as_chunks_mut::<3>().0;
    for (d, s) in dst_px.iter_mut().zip(src.iter()) {
        *d = [s[0], s[1], s[2]];
    }
}

/// Scalar reference for [`crate::gif_composite_indexed_row`].
pub fn gif_composite_indexed_row(
    dst: &mut [[u8; 4]],
    indices: &[u8],
    lut: &[[u8; 4]; 256],
    transparent: Option<u8>,
) {
    let skip = transparent.filter(|&t| lut[usize::from(t)][3] == 0);
    if let Some(t) = skip {
        for (d, &idx) in dst.iter_mut().zip(indices.iter()) {
            if idx == t {
                continue;
            }
            let px = lut[usize::from(idx)];
            if px[3] != 0 {
                *d = px;
            }
        }
    } else {
        for (d, &idx) in dst.iter_mut().zip(indices.iter()) {
            let px = lut[usize::from(idx)];
            if px[3] != 0 {
                *d = px;
            }
        }
    }
}

// ============================================================================
// Fused pointwise color grading & 3D tetrahedral LUT (strictly FMA-free)
// ============================================================================

pub(crate) const GRADE_MAX_LUT_SIZE: usize = 1024;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const GRADE_MAX_SIMD_CURVE_LEN: usize = 1 << 24;
pub(crate) const GRADE_LUMA_R: f32 = 0.2126;
pub(crate) const GRADE_LUMA_G: f32 = 0.7152;
pub(crate) const GRADE_LUMA_B: f32 = 0.0722;
pub(crate) const GRADE_HUE_NEUTRAL_EPS: f32 = 1.0e-6;
pub(crate) const GRADE_CBRT_SMALL: f32 = 1.0e-12;
pub(crate) const GRADE_CBRT_MAGIC: u32 = 0x2a51_7d3c;
pub(crate) const GRADE_TWO_POW_24: f32 = f32::from_bits((127 + 24) << 23);
pub(crate) const GRADE_TWO_POW_120: f32 = f32::from_bits((127 + 120) << 23);
pub(crate) const GRADE_TWO_POW_NEG_40: f32 = f32::from_bits((127 - 40) << 23);
pub(crate) const GRADE_SQRT_HALF_BITS: u32 = 0x3f35_04f3;
pub(crate) const GRADE_LOG2_BIAS_BITS: u32 = 0x3f80_0000 - GRADE_SQRT_HALF_BITS;
pub(crate) const GRADE_INV_THREE: f32 = 1.0 / 3.0;

pub(crate) const GRADE_LOG2_POLY: [f32; 4] = [2.885_39, 0.961_798_85, 0.576_713_86, 0.431_748_2];
pub(crate) const GRADE_EXP2_POLY: [f32; 7] = [
    1.0,
    core::f32::consts::LN_2,
    0.240_226_5,
    0.055_503_57,
    0.009_618_031,
    0.001_339_086_7,
    0.000_154_697_18,
];
pub(crate) const GRADE_ATAN_OCT_POLY: [f32; 7] = [
    1.273_238_8,
    -0.424_332_7,
    0.253_213_05,
    -0.172_041_57,
    0.107_401_386,
    -0.047_672_46,
    0.010_194_224,
];
pub(crate) const GRADE_SIN_POLY: [f32; 5] = [
    1.0,
    -0.166_666_66,
    0.008_333_242_5,
    -0.000_198_227_83,
    2.634_874_6e-6,
];
pub(crate) const GRADE_COS_POLY: [f32; 5] = [
    1.0,
    -0.499_999_9,
    0.041_665_673,
    -0.001_386_866_7,
    2.347_761e-5,
];

#[inline(always)]
pub(crate) fn grade_lut_valid(lut: &crate::SimdCubeLut3D<'_>) -> bool {
    if !(2..=GRADE_MAX_LUT_SIZE).contains(&lut.size) || !lut.strength.is_finite() {
        return false;
    }
    let Some(needed) = lut
        .size
        .checked_mul(lut.size)
        .and_then(|v| v.checked_mul(lut.size))
    else {
        return false;
    };
    lut.entries.len() >= needed
}

#[inline(always)]
pub(crate) fn grade_active_lut<'a>(
    params: &crate::SimdGradeParams<'a>,
) -> Option<&'a crate::SimdCubeLut3D<'a>> {
    params
        .lut
        .filter(|l| grade_lut_valid(l) && l.strength != 0.0)
}

#[inline(always)]
pub(crate) fn grade_params_is_noop(params: &crate::SimdGradeParams<'_>) -> bool {
    params.matrix.is_none()
        && params.zones.is_none()
        && params.hue_bands.is_none()
        && params.curves[0].len() < 2
        && params.curves[1].len() < 2
        && params.curves[2].len() < 2
        && grade_active_lut(params).is_none()
}

#[inline(always)]
fn grade_sanitize_finite(v: f32) -> f32 {
    if (v.to_bits() & 0x7fff_ffff) <= 0x7f7f_ffff {
        v
    } else {
        0.0
    }
}

#[inline(always)]
pub(crate) fn grade_clamp_finite(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else if v.is_nan() {
        0.0
    } else if v.is_sign_positive() {
        f32::MAX
    } else {
        f32::MIN
    }
}

#[inline(always)]
fn grade_max0_pos(v: f32) -> f32 {
    if v > 0.0 { v } else { 0.0 }
}

#[inline(always)]
fn grade_clamp01_pos(v: f32) -> f32 {
    if v > 0.0 {
        if v < 1.0 { v } else { 1.0 }
    } else {
        0.0
    }
}

#[inline(always)]
fn grade_smoothstep01(t: f32) -> f32 {
    let u = grade_clamp01_pos(t);
    (u * u) * (3.0 - 2.0 * u)
}

#[inline(always)]
fn grade_horner4(x: f32, c: &[f32; 4]) -> f32 {
    let mut acc = c[3];
    acc = acc * x + c[2];
    acc = acc * x + c[1];
    acc * x + c[0]
}

#[inline(always)]
fn grade_horner5(x: f32, c: &[f32; 5]) -> f32 {
    let mut acc = c[4];
    acc = acc * x + c[3];
    acc = acc * x + c[2];
    acc = acc * x + c[1];
    acc * x + c[0]
}

#[inline(always)]
fn grade_horner7(x: f32, c: &[f32; 7]) -> f32 {
    let mut acc = c[6];
    acc = acc * x + c[5];
    acc = acc * x + c[4];
    acc = acc * x + c[3];
    acc = acc * x + c[2];
    acc = acc * x + c[1];
    acc * x + c[0]
}

#[inline(always)]
fn grade_horner8(x: f32, c: &[f32; 8]) -> f32 {
    let mut acc = c[7];
    acc = acc * x + c[6];
    acc = acc * x + c[5];
    acc = acc * x + c[4];
    acc = acc * x + c[3];
    acc = acc * x + c[2];
    acc = acc * x + c[1];
    acc * x + c[0]
}

#[inline(always)]
pub(crate) fn grade_srgb_to_linear(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    if x <= SRGB_TO_LINEAR_KNEE {
        x * INV_SRGB_SLOPE
    } else if x <= 1.0 {
        let u = x + SRGB_OFFSET;
        let t = u.sqrt();
        (u * u * grade_horner8(t, &S2L_POLY)).min(1.0)
    } else {
        ((x + SRGB_OFFSET) / 1.055).powf(2.4)
    }
}

#[inline(always)]
pub(crate) fn grade_linear_to_srgb(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    if x <= LINEAR_TO_SRGB_KNEE {
        x * SRGB_SLOPE
    } else if x <= 1.0 {
        let t = x.sqrt().sqrt();
        grade_horner8(t, &L2S_POLY).min(1.0)
    } else {
        1.055 * x.powf(1.0 / 2.4) - SRGB_OFFSET
    }
}

#[inline(always)]
fn grade_split_coord(u: f32, last: usize) -> (usize, f32) {
    let u_pos = if u > 0.0 { u } else { 0.0 };
    let scaled = u_pos * (last as f32);
    let idx = scaled as usize;
    if idx >= last {
        (last - 1, 1.0)
    } else {
        (idx, grade_clamp01_pos(scaled - (idx as f32)))
    }
}

#[inline(always)]
pub(crate) fn grade_normalize_lut_channel(v: f32, c: usize, lut: &crate::SimdCubeLut3D<'_>) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    if lut.unit_domain {
        return grade_clamp01_pos(v);
    }
    let u = (f64::from(v) - f64::from(lut.domain_min[c])) * lut.inv_span[c];
    if u.is_finite() {
        grade_clamp01_pos(u.clamp(0.0, 1.0) as f32)
    } else if v >= lut.domain_max[c] {
        1.0
    } else {
        0.0
    }
}

#[inline(always)]
fn grade_eval_lut1d(table: &[f32], x: f32) -> f32 {
    let u = grade_clamp01_pos(grade_sanitize_finite(x));
    let (idx, frac) = grade_split_coord(u, table.len() - 1);
    grade_clamp_finite(table[idx] * (1.0 - frac) + table[idx + 1] * frac)
}

#[inline(always)]
fn grade_eval_lut3d_native(rgb: [f32; 3], lut: &crate::SimdCubeLut3D<'_>) -> [f32; 3] {
    let ur = grade_normalize_lut_channel(rgb[0], 0, lut);
    let ug = grade_normalize_lut_channel(rgb[1], 1, lut);
    let ub = grade_normalize_lut_channel(rgb[2], 2, lut);
    let n = lut.size;
    let last = n - 1;
    let (ir, dx) = grade_split_coord(ur, last);
    let (ig, dy) = grade_split_coord(ug, last);
    let (ib, dz) = grade_split_coord(ub, last);
    let ox = 1usize;
    let oy = n;
    let oz = n * n;
    let base = ir + ig * oy + ib * oz;
    let (i1, i2, w0, w1, w2, w3) = if dx >= dy {
        if dy >= dz {
            (ox, ox + oy, 1.0 - dx, dx - dy, dy - dz, dz)
        } else if dx >= dz {
            (ox, ox + oz, 1.0 - dx, dx - dz, dz - dy, dy)
        } else {
            (oz, ox + oz, 1.0 - dz, dz - dx, dx - dy, dy)
        }
    } else if dx >= dz {
        (oy, ox + oy, 1.0 - dy, dy - dx, dx - dz, dz)
    } else if dy >= dz {
        (oy, oy + oz, 1.0 - dy, dy - dz, dz - dx, dx)
    } else {
        (oz, oy + oz, 1.0 - dz, dz - dy, dy - dx, dx)
    };
    let e = lut.entries;
    let a = e[base];
    let b = e[base + i1];
    let c = e[base + i2];
    let d = e[base + ox + oy + oz];
    [
        grade_clamp_finite(((w0 * a[0] + w1 * b[0]) + w2 * c[0]) + w3 * d[0]),
        grade_clamp_finite(((w0 * a[1] + w1 * b[1]) + w2 * c[1]) + w3 * d[1]),
        grade_clamp_finite(((w0 * a[2] + w1 * b[2]) + w2 * c[2]) + w3 * d[2]),
    ]
}

#[inline(always)]
fn grade_eval_lut3d_rgb(rgb: [f32; 3], lut: &crate::SimdCubeLut3D<'_>) -> [f32; 3] {
    let src = [
        grade_sanitize_finite(rgb[0]),
        grade_sanitize_finite(rgb[1]),
        grade_sanitize_finite(rgb[2]),
    ];
    if lut.strength == 0.0 {
        return src;
    }
    let mapped = if lut.srgb {
        let enc = [
            grade_linear_to_srgb(src[0]),
            grade_linear_to_srgb(src[1]),
            grade_linear_to_srgb(src[2]),
        ];
        let out = grade_eval_lut3d_native(enc, lut);
        [
            grade_clamp_finite(grade_srgb_to_linear(out[0])),
            grade_clamp_finite(grade_srgb_to_linear(out[1])),
            grade_clamp_finite(grade_srgb_to_linear(out[2])),
        ]
    } else {
        grade_eval_lut3d_native(src, lut)
    };
    if lut.strength == 1.0 {
        mapped
    } else {
        let s = lut.strength;
        let oms = 1.0 - s;
        [
            grade_clamp_finite(src[0] * oms + mapped[0] * s),
            grade_clamp_finite(src[1] * oms + mapped[1] * s),
            grade_clamp_finite(src[2] * oms + mapped[2] * s),
        ]
    }
}

#[inline(always)]
fn grade_fast_pow_pos(x: f32, p: f32) -> f32 {
    if x <= 0.0 || x.is_nan() || p == 1.0 {
        return x;
    }
    let sub = x < f32::MIN_POSITIVE;
    let xn = if sub { x * GRADE_TWO_POW_24 } else { x };
    let e_bias = if sub { -24i32 } else { 0i32 };
    let adj = xn.to_bits().wrapping_add(GRADE_LOG2_BIAS_BITS);
    let e = ((adj >> 23) as i32) - 127 + e_bias;
    let m = f32::from_bits((adj & 0x007f_ffff) + GRADE_SQRT_HALF_BITS);
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let l2 = (e as f32) + u * grade_horner4(u2, &GRADE_LOG2_POLY);
    let y = p * l2;
    if y >= 128.0 {
        return f32::MAX;
    }
    if y.is_nan() || y < -150.0 {
        return 0.0;
    }
    let kf = (y + 0.5).floor();
    let r = y - kf;
    let poly = grade_horner7(r, &GRADE_EXP2_POLY);
    let k = kf as i32;
    let k_hi = k >> 1;
    let k_lo = k - k_hi;
    let s_hi = f32::from_bits(((k_hi + 127) as u32) << 23);
    let s_lo = f32::from_bits(((k_lo + 127) as u32) << 23);
    grade_clamp_finite((poly * s_hi) * s_lo)
}

#[inline(always)]
fn grade_fast_cbrt_nonneg(x: f32) -> f32 {
    if x <= 0.0 || x.is_nan() {
        return 0.0;
    }
    let small = x < GRADE_CBRT_SMALL;
    let xs = if small { x * GRADE_TWO_POW_120 } else { x };
    let mut y = f32::from_bits(xs.to_bits() / 3 + GRADE_CBRT_MAGIC);
    y = (2.0 * y + xs / (y * y)) * GRADE_INV_THREE;
    y = (2.0 * y + xs / (y * y)) * GRADE_INV_THREE;
    if small { y * GRADE_TWO_POW_NEG_40 } else { y }
}

#[inline(always)]
fn grade_atan2_octants(b: f32, a: f32) -> f32 {
    let ax = f32::from_bits(a.to_bits() & 0x7fff_ffff);
    let ay = f32::from_bits(b.to_bits() & 0x7fff_ffff);
    let swap = ay > ax;
    let mn = if swap { ax } else { ay };
    let mx = if swap { ay } else { ax };
    let z = if mx > 0.0 { mn / mx } else { 0.0 };
    let z2 = z * z;
    let mut t = grade_clamp01_pos(z * grade_horner7(z2, &GRADE_ATAN_OCT_POLY));
    if swap {
        t = 2.0 - t;
    }
    if a < 0.0 {
        t = 4.0 - t;
    }
    if b < 0.0 {
        t = 8.0 - t;
    }
    if t >= 8.0 { 0.0 } else { t }
}

#[inline(always)]
fn grade_sincos_poly(angle: f32) -> (f32, f32) {
    let abs_a = f32::from_bits(angle.to_bits() & 0x7fff_ffff);
    let flip = abs_a > core::f32::consts::FRAC_PI_2;
    let signed_pi =
        f32::from_bits(core::f32::consts::PI.to_bits() | (angle.to_bits() & 0x8000_0000));
    let r = if flip { signed_pi - angle } else { angle };
    let r2 = r * r;
    let s = r * grade_horner5(r2, &GRADE_SIN_POLY);
    let c0 = grade_horner5(r2, &GRADE_COS_POLY);
    let c = if flip { -c0 } else { c0 };
    (s, c)
}

#[inline(always)]
fn grade_apply_lgg(x: f32, lift: f32, gain: f32, offset: f32, gamma: f32, do_gamma: bool) -> f32 {
    let lifted = x + lift * (1.0 - grade_clamp01_pos(x));
    let x1 = grade_clamp_finite(gain * lifted + offset);
    if do_gamma {
        grade_fast_pow_pos(x1, gamma)
    } else {
        x1
    }
}

/// Scalar reference for [`crate::cube_lut_3d_tetra_rgba_f32`].
pub fn cube_lut_3d_tetra_rgba_f32(pixels: &mut [[f32; 4]], lut: &crate::SimdCubeLut3D<'_>) {
    if pixels.is_empty() || !grade_lut_valid(lut) {
        return;
    }
    if !lut.srgb && lut.strength == 1.0 {
        for px in pixels.iter_mut() {
            let out = grade_eval_lut3d_native([px[0], px[1], px[2]], lut);
            px[0] = out[0];
            px[1] = out[1];
            px[2] = out[2];
        }
        return;
    }
    for px in pixels.iter_mut() {
        let out = grade_eval_lut3d_rgb([px[0], px[1], px[2]], lut);
        px[0] = out[0];
        px[1] = out[1];
        px[2] = out[2];
    }
}

/// Scalar reference for [`crate::pointwise_grade_rgba_f32`].
pub fn pointwise_grade_rgba_f32(pixels: &mut [[f32; 4]], params: &crate::SimdGradeParams<'_>) {
    if pixels.is_empty() || grade_params_is_noop(params) {
        return;
    }
    let active_lut = grade_active_lut(params);
    for px in pixels.iter_mut() {
        let mut v = [
            grade_sanitize_finite(px[0]),
            grade_sanitize_finite(px[1]),
            grade_sanitize_finite(px[2]),
        ];
        if let Some(m) = params.matrix {
            let [r, g, b] = v;
            v = [
                grade_clamp_finite((m[0][0] * r + m[0][1] * g) + m[0][2] * b),
                grade_clamp_finite((m[1][0] * r + m[1][1] * g) + m[1][2] * b),
                grade_clamp_finite((m[2][0] * r + m[2][1] * g) + m[2][2] * b),
            ];
        }
        if let Some(z) = params.zones {
            if z.has_zoned {
                let y = (GRADE_LUMA_R * v[0] + GRADE_LUMA_G * v[1]) + GRADE_LUMA_B * v[2];
                let yc = grade_clamp01_pos(y);
                let yb = grade_clamp01_pos(yc + z.balance_shift);
                let mut ws = 1.0 - grade_smoothstep01((yb - z.shadow_edge0) * z.inv_span);
                let mut wh = grade_smoothstep01((yb - z.highlight_edge0) * z.inv_span);
                let sh = ws + wh;
                let wm = if sh > 1.0 {
                    let inv = 1.0 / sh;
                    ws *= inv;
                    wh *= inv;
                    0.0
                } else {
                    1.0 - sh
                };
                for (c, ch) in v.iter_mut().enumerate() {
                    let lift = (ws * z.shadows.lift[c] + wm * z.midtones.lift[c])
                        + wh * z.highlights.lift[c];
                    let gain = (ws * z.shadows.gain[c] + wm * z.midtones.gain[c])
                        + wh * z.highlights.gain[c];
                    let off = (ws * z.shadows.offset[c] + wm * z.midtones.offset[c])
                        + wh * z.highlights.offset[c];
                    let gamma = if z.has_zoned_gamma {
                        (ws * z.shadows.gamma[c] + wm * z.midtones.gamma[c])
                            + wh * z.highlights.gamma[c]
                    } else {
                        1.0
                    };
                    *ch = grade_apply_lgg(*ch, lift, gain, off, gamma, z.has_zoned_gamma);
                }
            }
            if z.has_global {
                for (c, ch) in v.iter_mut().enumerate() {
                    *ch = grade_apply_lgg(
                        *ch,
                        z.global.lift[c],
                        z.global.gain[c],
                        z.global.offset[c],
                        z.global.gamma[c],
                        z.has_global_gamma,
                    );
                }
            }
        }
        if let Some(hb) = params.hue_bands {
            let r = grade_max0_pos(v[0]);
            let g = grade_max0_pos(v[1]);
            let b = grade_max0_pos(v[2]);
            let l = grade_clamp_finite((0.412_221_46 * r + 0.536_332_55 * g) + 0.051_445_995 * b);
            let m = grade_clamp_finite((0.211_903_5 * r + 0.680_699_5 * g) + 0.107_396_96 * b);
            let s = grade_clamp_finite((0.088_302_46 * r + 0.281_718_85 * g) + 0.629_978_7 * b);
            let l_ = grade_fast_cbrt_nonneg(l);
            let m_ = grade_fast_cbrt_nonneg(m);
            let s_ = grade_fast_cbrt_nonneg(s);
            let ok_l = (0.210_454_26 * l_ + 0.793_617_8 * m_) - 0.004_072_047 * s_;
            let ok_a = (1.977_998_5 * l_ - 2.428_592_2 * m_) + 0.450_593_7 * s_;
            let ok_b = (0.025_904_037 * l_ + 0.782_771_77 * m_) - 0.808_675_77 * s_;
            let chroma = (ok_a * ok_a + ok_b * ok_b).sqrt();
            let (nl, na, nb) = if chroma > GRADE_HUE_NEUTRAL_EPS {
                let oct = grade_atan2_octants(ok_b, ok_a);
                let kf = oct.floor();
                let k0 = (kf as usize) & 7;
                let k1 = (k0 + 1) & 7;
                let frac = oct - kf;
                let sr = (frac - 0.5) * core::f32::consts::PI;
                let sr2 = sr * sr;
                let w1 = grade_clamp01_pos(0.5 + 0.5 * (sr * grade_horner5(sr2, &GRADE_SIN_POLY)));
                let w0 = 1.0 - w1;
                let dh = hb.hue_shift_rad[k0] * w0 + hb.hue_shift_rad[k1] * w1;
                let sat = hb.sat_scale[k0] * w0 + hb.sat_scale[k1] * w1;
                let dl = hb.luma_shift[k0] * w0 + hb.luma_shift[k1] * w1;
                let gate = if hb.inv_chroma_gate > 0.0 {
                    grade_smoothstep01(chroma * hb.inv_chroma_gate)
                } else {
                    1.0
                };
                let (sin_dh, cos_dh) = grade_sincos_poly(dh);
                let ra = (ok_a * cos_dh - ok_b * sin_dh) * sat;
                let rb = (ok_a * sin_dh + ok_b * cos_dh) * sat;
                let rl = grade_max0_pos(ok_l + dl * gate);
                (rl, ra, rb)
            } else {
                (ok_l, ok_a, ok_b)
            };
            let il_ = grade_max0_pos((nl + 0.396_337_78 * na) + 0.215_803_76 * nb);
            let im_ = grade_max0_pos((nl - 0.105_561_346 * na) - 0.063_854_17 * nb);
            let is_ = grade_max0_pos((nl - 0.089_484_18 * na) - 1.291_485_5 * nb);
            let il = grade_clamp_finite((il_ * il_) * il_);
            let im = grade_clamp_finite((im_ * im_) * im_);
            let is = grade_clamp_finite((is_ * is_) * is_);
            v = [
                grade_max0_pos(grade_clamp_finite(
                    (4.076_741_7 * il - 3.307_711_6 * im) + 0.230_969_94 * is,
                )),
                grade_max0_pos(grade_clamp_finite(
                    (-1.268_438 * il + 2.609_757_4 * im) - 0.341_319_38 * is,
                )),
                grade_max0_pos(grade_clamp_finite(
                    (-0.004_196_086_3 * il - 0.703_418_6 * im) + 1.707_614_7 * is,
                )),
            ];
        }
        for (c, ch) in v.iter_mut().enumerate() {
            let tbl = params.curves[c];
            if tbl.len() >= 2 {
                let u = grade_clamp01_pos(*ch);
                *ch = if params.curves_srgb {
                    let enc = grade_linear_to_srgb(u);
                    let mapped = grade_eval_lut1d(tbl, enc);
                    grade_clamp_finite(grade_srgb_to_linear(mapped))
                } else {
                    grade_eval_lut1d(tbl, u)
                };
            }
        }
        if let Some(lut) = active_lut {
            v = grade_eval_lut3d_rgb(v, lut);
        }
        px[0] = v[0];
        px[1] = v[1];
        px[2] = v[2];
    }
}

// ============================================================================
// M26 Wave 2: strictly FMA-free blend-mode composition & mask evaluation
// ============================================================================

pub(crate) const BLEND_W3C_LUM_R: f32 = 0.3;
pub(crate) const BLEND_W3C_LUM_G: f32 = 0.59;
pub(crate) const BLEND_W3C_LUM_B: f32 = 0.11;

#[inline(always)]
pub(crate) fn blend_sanitize_unit(v: f32) -> f32 {
    grade_clamp01_pos(grade_sanitize_finite(v))
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn mask_x_fits_i32(x0: u32, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    u64::from(x0).saturating_add((len - 1) as u64) <= i32::MAX as u64
}

#[inline(always)]
fn blend_abs(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & 0x7fff_ffff)
}

#[inline(always)]
fn blend_min2(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn blend_max2(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
fn blend_screen(cb: f32, cs: f32) -> f32 {
    grade_clamp01_pos((cb + cs) - cb * cs)
}

#[inline(always)]
fn blend_color_dodge(cb: f32, cs: f32) -> f32 {
    if cb == 0.0 {
        0.0
    } else if cs == 1.0 {
        1.0
    } else {
        grade_clamp01_pos(cb / (1.0 - cs))
    }
}

#[inline(always)]
fn blend_color_burn(cb: f32, cs: f32) -> f32 {
    if cb == 1.0 {
        1.0
    } else if cs == 0.0 {
        0.0
    } else {
        grade_clamp01_pos(1.0 - grade_clamp01_pos((1.0 - cb) / cs))
    }
}

#[inline(always)]
fn blend_hard_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        cb * (2.0 * cs)
    } else {
        blend_screen(cb, 2.0 * cs - 1.0)
    }
}

#[inline(always)]
fn blend_soft_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        grade_clamp01_pos(cb - ((1.0 - 2.0 * cs) * cb) * (1.0 - cb))
    } else {
        let d = if cb <= 0.25 {
            ((16.0 * cb - 12.0) * cb + 4.0) * cb
        } else {
            cb.sqrt()
        };
        grade_clamp01_pos(cb + (2.0 * cs - 1.0) * (d - cb))
    }
}

#[inline(always)]
fn blend_vivid_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        blend_color_burn(cb, 2.0 * cs)
    } else {
        blend_color_dodge(cb, 2.0 * cs - 1.0)
    }
}

#[inline(always)]
fn blend_pin_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        blend_min2(cb, 2.0 * cs)
    } else {
        blend_max2(cb, 2.0 * cs - 1.0)
    }
}

#[inline(always)]
fn blend_divide(cb: f32, cs: f32) -> f32 {
    if cb == 0.0 {
        0.0
    } else if cs == 0.0 {
        1.0
    } else {
        grade_clamp01_pos(cb / cs)
    }
}

#[inline(always)]
fn blend_w3c_lum(c: [f32; 3]) -> f32 {
    (BLEND_W3C_LUM_R * c[0] + BLEND_W3C_LUM_G * c[1]) + BLEND_W3C_LUM_B * c[2]
}

#[inline(always)]
fn blend_w3c_sat(c: [f32; 3]) -> f32 {
    let mn = blend_min2(blend_min2(c[0], c[1]), c[2]);
    let mx = blend_max2(blend_max2(c[0], c[1]), c[2]);
    mx - mn
}

#[inline(always)]
fn blend_w3c_clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = blend_w3c_lum(c);
    let n = blend_min2(blend_min2(c[0], c[1]), c[2]);
    let x = blend_max2(blend_max2(c[0], c[1]), c[2]);
    if n < 0.0 {
        let denom = l - n;
        if denom > 0.0 {
            c[0] = l + ((c[0] - l) * l) / denom;
            c[1] = l + ((c[1] - l) * l) / denom;
            c[2] = l + ((c[2] - l) * l) / denom;
        } else {
            c = [0.0, 0.0, 0.0];
        }
    }
    if x > 1.0 {
        let denom = x - l;
        if denom > 0.0 {
            let one_m_l = 1.0 - l;
            c[0] = l + ((c[0] - l) * one_m_l) / denom;
            c[1] = l + ((c[1] - l) * one_m_l) / denom;
            c[2] = l + ((c[2] - l) * one_m_l) / denom;
        } else {
            c = [1.0, 1.0, 1.0];
        }
    }
    [
        grade_clamp01_pos(c[0]),
        grade_clamp01_pos(c[1]),
        grade_clamp01_pos(c[2]),
    ]
}

#[inline(always)]
fn blend_w3c_set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - blend_w3c_lum(c);
    blend_w3c_clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline(always)]
fn blend_w3c_set_sat_ch(v: f32, mn: f32, mx: f32, span: f32, s: f32) -> f32 {
    if v == mn {
        0.0
    } else if v == mx {
        s
    } else {
        ((v - mn) * s) / span
    }
}

#[inline(always)]
fn blend_w3c_set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mn = blend_min2(blend_min2(c[0], c[1]), c[2]);
    let mx = blend_max2(blend_max2(c[0], c[1]), c[2]);
    if mx > mn {
        let span = mx - mn;
        [
            blend_w3c_set_sat_ch(c[0], mn, mx, span, s),
            blend_w3c_set_sat_ch(c[1], mn, mx, span, s),
            blend_w3c_set_sat_ch(c[2], mn, mx, span, s),
        ]
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[inline(always)]
fn blend_map3(cb: [f32; 3], cs: [f32; 3], f: impl Fn(f32, f32) -> f32) -> [f32; 3] {
    [f(cb[0], cs[0]), f(cb[1], cs[1]), f(cb[2], cs[2])]
}

#[inline(always)]
fn blend_rgb_unit(mode: crate::SimdBlendMode, cb: [f32; 3], cs: [f32; 3]) -> [f32; 3] {
    use crate::SimdBlendMode as M;
    match mode {
        M::Normal => cs,
        M::Multiply => blend_map3(cb, cs, |b, s| b * s),
        M::Screen => blend_map3(cb, cs, blend_screen),
        M::Overlay => blend_map3(cb, cs, |b, s| blend_hard_light(s, b)),
        M::Darken => blend_map3(cb, cs, blend_min2),
        M::Lighten => blend_map3(cb, cs, blend_max2),
        M::ColorDodge => blend_map3(cb, cs, blend_color_dodge),
        M::ColorBurn => blend_map3(cb, cs, blend_color_burn),
        M::HardLight => blend_map3(cb, cs, blend_hard_light),
        M::SoftLight => blend_map3(cb, cs, blend_soft_light),
        M::Difference => blend_map3(cb, cs, |b, s| blend_abs(b - s)),
        M::Exclusion => blend_map3(cb, cs, |b, s| grade_clamp01_pos((b + s) - (2.0 * b) * s)),
        M::LinearDodge => blend_map3(cb, cs, |b, s| grade_clamp01_pos(b + s)),
        M::LinearBurn => blend_map3(cb, cs, |b, s| grade_clamp01_pos((b + s) - 1.0)),
        M::VividLight => blend_map3(cb, cs, blend_vivid_light),
        M::LinearLight => blend_map3(cb, cs, |b, s| grade_clamp01_pos(b + (2.0 * s - 1.0))),
        M::PinLight => blend_map3(cb, cs, blend_pin_light),
        M::HardMix => blend_map3(cb, cs, |b, s| if b + s >= 1.0 { 1.0 } else { 0.0 }),
        M::Subtract => blend_map3(cb, cs, |b, s| grade_clamp01_pos(b - s)),
        M::Divide => blend_map3(cb, cs, blend_divide),
        M::Hue => blend_w3c_set_lum(blend_w3c_set_sat(cs, blend_w3c_sat(cb)), blend_w3c_lum(cb)),
        M::Saturation => {
            blend_w3c_set_lum(blend_w3c_set_sat(cb, blend_w3c_sat(cs)), blend_w3c_lum(cb))
        }
        M::Color => blend_w3c_set_lum(cs, blend_w3c_lum(cb)),
        M::Luminosity => blend_w3c_set_lum(cb, blend_w3c_lum(cs)),
    }
}

#[inline(always)]
fn blend_pixel_eff(
    mode: crate::SimdBlendMode,
    alpha: crate::SimdBlendAlpha,
    src: [f32; 4],
    dst: [f32; 4],
    eff: f32,
) -> [f32; 4] {
    if eff <= 0.0 {
        return dst;
    }
    if alpha == crate::SimdBlendAlpha::Opaque {
        let cb = [
            blend_sanitize_unit(dst[0]),
            blend_sanitize_unit(dst[1]),
            blend_sanitize_unit(dst[2]),
        ];
        let cs = [
            blend_sanitize_unit(src[0]),
            blend_sanitize_unit(src[1]),
            blend_sanitize_unit(src[2]),
        ];
        let bm = blend_rgb_unit(mode, cb, cs);
        let inv = 1.0 - eff;
        return [
            grade_clamp01_pos(inv * cb[0] + eff * bm[0]),
            grade_clamp01_pos(inv * cb[1] + eff * bm[1]),
            grade_clamp01_pos(inv * cb[2] + eff * bm[2]),
            1.0,
        ];
    }

    let as_raw = blend_sanitize_unit(src[3]);
    let as_eff = as_raw * eff;
    if as_eff <= 0.0 {
        return dst;
    }
    let ab = blend_sanitize_unit(dst[3]);
    let (cb, cs) = if alpha == crate::SimdBlendAlpha::Premultiplied {
        let cb = if ab > 0.0 {
            [
                grade_clamp01_pos(blend_sanitize_unit(dst[0]) / ab),
                grade_clamp01_pos(blend_sanitize_unit(dst[1]) / ab),
                grade_clamp01_pos(blend_sanitize_unit(dst[2]) / ab),
            ]
        } else {
            [0.0, 0.0, 0.0]
        };
        let cs = [
            grade_clamp01_pos(blend_sanitize_unit(src[0]) / as_raw),
            grade_clamp01_pos(blend_sanitize_unit(src[1]) / as_raw),
            grade_clamp01_pos(blend_sanitize_unit(src[2]) / as_raw),
        ];
        (cb, cs)
    } else {
        (
            [
                blend_sanitize_unit(dst[0]),
                blend_sanitize_unit(dst[1]),
                blend_sanitize_unit(dst[2]),
            ],
            [
                blend_sanitize_unit(src[0]),
                blend_sanitize_unit(src[1]),
                blend_sanitize_unit(src[2]),
            ],
        )
    };

    let bm = blend_rgb_unit(mode, cb, cs);
    let inv_ab = 1.0 - ab;
    let inv_as = 1.0 - as_eff;
    let w_b = inv_as * ab;
    let w_s = as_eff * inv_ab;
    let w_m = as_eff * ab;
    let ao = grade_clamp01_pos(as_eff + w_b);
    let p0 = (w_b * cb[0] + w_s * cs[0]) + w_m * bm[0];
    let p1 = (w_b * cb[1] + w_s * cs[1]) + w_m * bm[1];
    let p2 = (w_b * cb[2] + w_s * cs[2]) + w_m * bm[2];

    if alpha == crate::SimdBlendAlpha::Premultiplied {
        [
            blend_min2(grade_clamp01_pos(p0), ao),
            blend_min2(grade_clamp01_pos(p1), ao),
            blend_min2(grade_clamp01_pos(p2), ao),
            ao,
        ]
    } else if ao > 0.0 {
        [
            grade_clamp01_pos(p0 / ao),
            grade_clamp01_pos(p1 / ao),
            grade_clamp01_pos(p2 / ao),
            ao,
        ]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}

/// Safe, strictly FMA-free scalar reference for [`crate::blend_mode_rgba_f32`].
pub fn blend_mode_rgba_f32(
    dst: &mut [[f32; 4]],
    src: &[[f32; 4]],
    mask: Option<&[f32]>,
    params: &crate::SimdBlendParams,
) {
    let mut n = dst.len().min(src.len());
    if let Some(m) = mask {
        n = n.min(m.len());
    }
    let op = blend_sanitize_unit(params.opacity);
    if n == 0 || op <= 0.0 {
        return;
    }
    let mode = params.mode;
    let alpha = params.alpha;
    match mask {
        Some(cov) => {
            for ((d, &s), &m) in dst[..n]
                .iter_mut()
                .zip(src[..n].iter())
                .zip(cov[..n].iter())
            {
                let eff = op * blend_sanitize_unit(m);
                if eff > 0.0 {
                    *d = blend_pixel_eff(mode, alpha, s, *d, eff);
                }
            }
        }
        None => {
            for (d, &s) in dst[..n].iter_mut().zip(src[..n].iter()) {
                *d = blend_pixel_eff(mode, alpha, s, *d, op);
            }
        }
    }
}

#[inline(always)]
fn mask_falloff_ramp(
    coord: f32,
    edge0: f32,
    inv_feather: f32,
    smoothstep: bool,
    invert: bool,
) -> f32 {
    let f = if inv_feather.is_finite() && inv_feather > 0.0 {
        let t = (coord - edge0) * inv_feather;
        if smoothstep {
            grade_smoothstep01(t)
        } else {
            grade_clamp01_pos(t)
        }
    } else if coord <= edge0 {
        0.0
    } else {
        1.0
    };
    if invert { f } else { 1.0 - f }
}

#[inline(always)]
fn mask_ramp_out(dist: f32, tol: f32, inv_smooth: f32) -> f32 {
    if inv_smooth.is_finite() && inv_smooth > 0.0 {
        1.0 - grade_smoothstep01((dist - tol) * inv_smooth)
    } else if dist <= tol {
        1.0
    } else {
        0.0
    }
}

/// Safe, strictly FMA-free scalar reference for [`crate::mask_eval_f32`].
pub fn mask_eval_f32(out: &mut [f32], params: &crate::SimdMaskParams<'_>) {
    if out.is_empty() {
        return;
    }
    match *params {
        crate::SimdMaskParams::Linear {
            x0,
            y,
            start_x,
            start_y,
            dir_x,
            dir_y,
            edge0,
            inv_feather,
            smoothstep,
            invert,
        } => {
            let y_term = (((y as f32) + 0.5) - start_y) * dir_y;
            for (i, slot) in out.iter_mut().enumerate() {
                let px = (x0.wrapping_add(i as u32) as f32) + 0.5;
                let t = (px - start_x) * dir_x + y_term;
                *slot = mask_falloff_ramp(t, edge0, inv_feather, smoothstep, invert);
            }
        }
        crate::SimdMaskParams::Radial {
            x0,
            y,
            center_x,
            center_y,
            m00,
            m01,
            m10,
            m11,
            inner,
            inv_feather,
            smoothstep,
            invert,
        } => {
            let dy = ((y as f32) + 0.5) - center_y;
            let uy = dy * m01;
            let vy = dy * m11;
            for (i, slot) in out.iter_mut().enumerate() {
                let dx = ((x0.wrapping_add(i as u32) as f32) + 0.5) - center_x;
                let u = dx * m00 + uy;
                let v = dx * m10 + vy;
                let r = (u * u + v * v).sqrt();
                *slot = mask_falloff_ramp(r, inner, inv_feather, smoothstep, invert);
            }
        }
        crate::SimdMaskParams::Luminosity {
            rgba,
            lo,
            hi,
            inv_feather,
            invert,
        } => {
            let feathered = inv_feather.is_finite() && inv_feather > 0.0;
            for (slot, &px) in out.iter_mut().zip(rgba.iter()) {
                let r = grade_sanitize_finite(px[0]);
                let g = grade_sanitize_finite(px[1]);
                let b = grade_sanitize_finite(px[2]);
                let y = grade_max0_pos(grade_clamp_finite(
                    (GRADE_LUMA_R * r + GRADE_LUMA_G * g) + GRADE_LUMA_B * b,
                ));
                let v = if feathered {
                    let w_lo = 1.0 - grade_smoothstep01((lo - y) * inv_feather);
                    let w_hi = 1.0 - grade_smoothstep01((y - hi) * inv_feather);
                    w_lo * w_hi
                } else if y >= lo && y <= hi {
                    1.0
                } else {
                    0.0
                };
                *slot = if invert { 1.0 - v } else { v };
            }
        }
        crate::SimdMaskParams::ColorRange {
            rgba,
            target_l,
            target_a,
            target_b,
            target_chroma,
            target_oct,
            dist_tol,
            chroma_tol,
            hue_tol_oct,
            inv_smooth,
            inv_hue_smooth_oct,
            use_hue,
            invert,
        } => {
            for (slot, &px) in out.iter_mut().zip(rgba.iter()) {
                let r = grade_max0_pos(grade_sanitize_finite(px[0]));
                let g = grade_max0_pos(grade_sanitize_finite(px[1]));
                let b = grade_max0_pos(grade_sanitize_finite(px[2]));
                let l =
                    grade_clamp_finite((0.412_221_46 * r + 0.536_332_55 * g) + 0.051_445_995 * b);
                let m = grade_clamp_finite((0.211_903_5 * r + 0.680_699_5 * g) + 0.107_396_96 * b);
                let s = grade_clamp_finite((0.088_302_46 * r + 0.281_718_85 * g) + 0.629_978_7 * b);
                let l_ = grade_fast_cbrt_nonneg(l);
                let m_ = grade_fast_cbrt_nonneg(m);
                let s_ = grade_fast_cbrt_nonneg(s);
                let ok_l = (0.210_454_26 * l_ + 0.793_617_8 * m_) - 0.004_072_047 * s_;
                let ok_a = (1.977_998_5 * l_ - 2.428_592_2 * m_) + 0.450_593_7 * s_;
                let ok_b = (0.025_904_037 * l_ + 0.782_771_77 * m_) - 0.808_675_77 * s_;
                let dl = ok_l - target_l;
                let da = ok_a - target_a;
                let db = ok_b - target_b;
                let dist = ((dl * dl + da * da) + db * db).sqrt();
                let chroma = (ok_a * ok_a + ok_b * ok_b).sqrt();
                let dc = blend_abs(chroma - target_chroma);
                let w_dist = mask_ramp_out(dist, dist_tol, inv_smooth);
                let w_chroma = mask_ramp_out(dc, chroma_tol, inv_smooth);
                let w_hue = if use_hue {
                    if chroma > GRADE_HUE_NEUTRAL_EPS {
                        let oct = grade_atan2_octants(ok_b, ok_a);
                        let raw = blend_abs(oct - target_oct);
                        let dh = if raw > 4.0 { 8.0 - raw } else { raw };
                        mask_ramp_out(dh, hue_tol_oct, inv_hue_smooth_oct)
                    } else {
                        0.0
                    }
                } else {
                    1.0
                };
                let v = (w_dist * w_chroma) * w_hue;
                *slot = if invert { 1.0 - v } else { v };
            }
        }
    }
}

#[inline(always)]
fn sfx_canon_finite(v: f32) -> f32 {
    let abs_bits = v.to_bits() & 0x7fff_ffff;
    if abs_bits == 0 || abs_bits > 0x7f7f_ffff {
        0.0
    } else {
        v
    }
}

#[inline(always)]
fn sfx_cs2(a: f32, b: f32) -> (f32, f32) {
    (blend_min2(a, b), blend_max2(a, b))
}

#[inline(always)]
fn sfx_median9(p: [f32; 9]) -> f32 {
    let (a0, a1) = sfx_cs2(p[0], p[1]);
    let (a1, a2) = sfx_cs2(a1, p[2]);
    let (a0, a1) = sfx_cs2(a0, a1);

    let (b0, b1) = sfx_cs2(p[3], p[4]);
    let (b1, b2) = sfx_cs2(b1, p[5]);
    let (b0, b1) = sfx_cs2(b0, b1);

    let (c0, c1) = sfx_cs2(p[6], p[7]);
    let (c1, c2) = sfx_cs2(c1, p[8]);
    let (c0, c1) = sfx_cs2(c0, c1);

    let m0 = blend_max2(blend_max2(a0, b0), c0);
    let m2 = blend_min2(blend_min2(a2, b2), c2);
    let (d0, d1) = sfx_cs2(a1, b1);
    let d1 = blend_min2(d1, c1);
    let m1 = blend_max2(d0, d1);

    let (e0, e1) = sfx_cs2(m0, m1);
    let e1 = blend_min2(e1, m2);
    blend_max2(e0, e1)
}

/// Scalar reference for [`crate::convolve_sym_h_rgba_f32`] (strictly FMA-free).
pub fn convolve_sym_h_rgba_f32(
    padded_src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
    half_weights: &[f32],
) {
    if dst.is_empty() {
        return;
    }
    let Some((&w0, tail_w)) = half_weights.split_first() else {
        dst.fill([0.0; 4]);
        return;
    };
    let r = tail_w.len();
    let Some(span) = r.checked_mul(2) else {
        return;
    };
    let Some(avail) = padded_src.len().checked_sub(span) else {
        return;
    };
    let n = dst.len().min(avail);
    for (x, out) in dst[..n].iter_mut().enumerate() {
        let win = &padded_src[x..x + span + 1];
        let c = win[r];
        let mut a0 = c[0] * w0;
        let mut a1 = c[1] * w0;
        let mut a2 = c[2] * w0;
        let mut a3 = c[3] * w0;
        for (k, &w) in tail_w.iter().enumerate() {
            let d = k + 1;
            let lo = win[r - d];
            let hi = win[r + d];
            a0 += (lo[0] + hi[0]) * w;
            a1 += (lo[1] + hi[1]) * w;
            a2 += (lo[2] + hi[2]) * w;
            a3 += (lo[3] + hi[3]) * w;
        }
        *out = [a0, a1, a2, a3];
    }
}

/// Scalar reference for [`crate::convolve_sym_v_rgba_f32`] (strictly FMA-free).
pub fn convolve_sym_v_rgba_f32(
    rows: &[[f32; 4]],
    stride: usize,
    dst: &mut [[f32; 4]],
    half_weights: &[f32],
) {
    if dst.is_empty() {
        return;
    }
    let Some((&w0, tail_w)) = half_weights.split_first() else {
        dst.fill([0.0; 4]);
        return;
    };
    let r = tail_w.len();
    let n0 = dst.len().min(stride);
    if n0 == 0 {
        return;
    }
    let Some(last_off) = r.checked_mul(2).and_then(|t| t.checked_mul(stride)) else {
        return;
    };
    let Some(rem) = rows.len().checked_sub(last_off) else {
        return;
    };
    let n = n0.min(rem);
    if n == 0 {
        return;
    }
    let center = &rows[r * stride..r * stride + n];
    for (out, &c) in dst[..n].iter_mut().zip(center.iter()) {
        *out = [c[0] * w0, c[1] * w0, c[2] * w0, c[3] * w0];
    }
    for (k, &w) in tail_w.iter().enumerate() {
        let d = k + 1;
        let lo_row = &rows[(r - d) * stride..(r - d) * stride + n];
        let hi_row = &rows[(r + d) * stride..(r + d) * stride + n];
        for ((out, &lo), &hi) in dst[..n].iter_mut().zip(lo_row.iter()).zip(hi_row.iter()) {
            out[0] += (lo[0] + hi[0]) * w;
            out[1] += (lo[1] + hi[1]) * w;
            out[2] += (lo[2] + hi[2]) * w;
            out[3] += (lo[3] + hi[3]) * w;
        }
    }
}

/// Scalar reference for [`crate::median3x3_row_rgba_f32`] (strictly FMA-free).
pub fn median3x3_row_rgba_f32(
    r0: &[[f32; 4]],
    r1: &[[f32; 4]],
    r2: &[[f32; 4]],
    dst: &mut [[f32; 4]],
) {
    let min_len = r0.len().min(r1.len()).min(r2.len());
    let Some(avail) = min_len.checked_sub(2) else {
        return;
    };
    let n = dst.len().min(avail);
    for (x, out) in dst[..n].iter_mut().enumerate() {
        let w0 = &r0[x..x + 3];
        let w1 = &r1[x..x + 3];
        let w2 = &r2[x..x + 3];
        let mut rgb = [0.0f32; 3];
        for (c, slot) in rgb.iter_mut().enumerate() {
            *slot = sfx_median9([
                sfx_canon_finite(w0[0][c]),
                sfx_canon_finite(w0[1][c]),
                sfx_canon_finite(w0[2][c]),
                sfx_canon_finite(w1[0][c]),
                sfx_canon_finite(w1[1][c]),
                sfx_canon_finite(w1[2][c]),
                sfx_canon_finite(w2[0][c]),
                sfx_canon_finite(w2[1][c]),
                sfx_canon_finite(w2[2][c]),
            ]);
        }
        *out = [rgb[0], rgb[1], rgb[2], w1[1][3]];
    }
}

/// Canonical quiet-NaN bit pattern emitted by [`dot_f32`] and
/// [`cosine_dot_f32_batch`] whenever a dot product evaluates to `NaN`, keeping
/// `f32::to_bits()` identical across scalar, AVX2, NEON, and `wasm32` `simd128`.
const DOT_CANON_NAN_BITS: u32 = 0x7fc0_0000;

#[inline]
pub(crate) fn dot_canon_nan(v: f32) -> f32 {
    if v.is_nan() {
        f32::from_bits(DOT_CANON_NAN_BITS)
    } else {
        v
    }
}

/// Compute the strictly FMA-free dot product of `a[..n]` and `b[..n]` where
/// `n = a.len().min(b.len())`.
///
/// Uses a fixed 16-lane separate-multiply/add accumulator tree (four 4-lane
/// groups folded `16 -> 8`, optional 8-element remainder, folded `8 -> 4`,
/// `(s[0] + s[1]) + (s[2] + s[3])`, then sequential `0..7` scalar tail) and
/// canonicalizes any `NaN` result to `0x7fc0_0000` so every SIMD backend is
/// 0-ULP bit-exact with this reference. Returns `+0.0` when `n == 0`.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a16, a_rem) = a[..n].as_chunks::<16>();
    let (b16, b_rem) = b[..n].as_chunks::<16>();

    let mut acc0 = [0.0f32; 4];
    let mut acc1 = [0.0f32; 4];
    let mut acc2 = [0.0f32; 4];
    let mut acc3 = [0.0f32; 4];

    for (x, y) in a16.iter().zip(b16.iter()) {
        for k in 0..4 {
            acc0[k] += x[k] * y[k];
        }
        for k in 0..4 {
            acc1[k] += x[4 + k] * y[4 + k];
        }
        for k in 0..4 {
            acc2[k] += x[8 + k] * y[8 + k];
        }
        for k in 0..4 {
            acc3[k] += x[12 + k] * y[12 + k];
        }
    }

    let mut s0 = [
        acc0[0] + acc2[0],
        acc0[1] + acc2[1],
        acc0[2] + acc2[2],
        acc0[3] + acc2[3],
    ];
    let mut s1 = [
        acc1[0] + acc3[0],
        acc1[1] + acc3[1],
        acc1[2] + acc3[2],
        acc1[3] + acc3[3],
    ];

    let (a_tail, b_tail) = if a_rem.len() >= 8 {
        for k in 0..4 {
            s0[k] += a_rem[k] * b_rem[k];
        }
        for k in 0..4 {
            s1[k] += a_rem[4 + k] * b_rem[4 + k];
        }
        (&a_rem[8..], &b_rem[8..])
    } else {
        (a_rem, b_rem)
    };

    let s = [s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]];
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
        sum += x * y;
    }
    dot_canon_nan(sum)
}

/// Compute strictly FMA-free dot products between `query` (length `dim`) and
/// each contiguous row of row-major `matrix`, writing
/// `rows = out.len().min(matrix.len() / dim)` results into `out[..rows]` and
/// leaving `out[rows..]` untouched.
///
/// When `query` is empty (`dim == 0`), fills `out` with `+0.0`. For
/// L2-normalized inputs each output equals the cosine similarity. Every entry
/// is 0-ULP bit-exact with [`dot_f32`].
pub fn cosine_dot_f32_batch(query: &[f32], matrix: &[f32], out: &mut [f32]) {
    if out.is_empty() {
        return;
    }
    let dim = query.len();
    if dim == 0 {
        out.fill(0.0);
        return;
    }
    let rows = out.len().min(matrix.len() / dim);
    for (row, dst) in matrix
        .chunks_exact(dim)
        .take(rows)
        .zip(out[..rows].iter_mut())
    {
        *dst = dot_f32(query, row);
    }
}
