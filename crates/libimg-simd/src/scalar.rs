//! Portable `#![forbid(unsafe_code)]` scalar reference implementations of every `libimg-simd`
//! kernel, used as fallback on non-SIMD hosts, for sub-vector tail lanes, and as the
//! differential parity oracle in unit tests.

#![forbid(unsafe_code)]

use crate::SimdBorder;

/// Reciprocal `1.0 / 255.0` in IEEE-754 `f32` (`0.0 * INV_255 == 0.0`, `255.0 * INV_255 == 1.0`).
pub(crate) const INV_255: f32 = 1.0 / 255.0;

/// IEC 61966-2-1 sRGB EOTF linear-segment knee and reciprocal slope.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const SRGB_TO_LINEAR_KNEE: f32 = 0.04045;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const LINEAR_TO_SRGB_KNEE: f32 = 0.003_130_8;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const SRGB_SLOPE: f32 = 12.92;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const INV_SRGB_SLOPE: f32 = 1.0 / 12.92;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
pub(crate) const SRGB_OFFSET: f32 = 0.055;

/// Clean-room degree-7 Remez minimax polynomial coefficients (ascending powers of `t`) for
/// `t^0.8 / 1.055^2.4` on `t = sqrt(x + 0.055)`, `x in [0.04045, 1.0]`, so
/// `((x + 0.055) / 1.055)^2.4 ≈ u * u * P(sqrt(u))` with max abs error `< 6e-7` in `f32`.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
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
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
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

const ADLER_MOD: u32 = 65_521;
const ADLER_NMAX: usize = 5_552;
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
