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
