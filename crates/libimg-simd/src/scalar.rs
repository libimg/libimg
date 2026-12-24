//! Portable `#![forbid(unsafe_code)]` scalar reference implementations of every `libimg-simd`
//! kernel, used as fallback on non-SIMD hosts, for sub-vector tail lanes, and as the
//! differential parity oracle in unit tests.

#![forbid(unsafe_code)]

/// Reciprocal `1.0 / 255.0` in IEEE-754 `f32` (`0.0 * INV_255 == 0.0`, `255.0 * INV_255 == 1.0`).
pub(crate) const INV_255: f32 = 1.0 / 255.0;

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
    for (chunk, out) in src[..n * 4].chunks_exact(4).zip(dst[..n].iter_mut()) {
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
    for (chunk, out) in src[..n * 3].chunks_exact(3).zip(dst[..n].iter_mut()) {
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
    for (px, out) in src[..n].iter().zip(dst[..n * 4].chunks_exact_mut(4)) {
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
    for (px, out) in src[..n].iter().zip(dst[..n * 3].chunks_exact_mut(3)) {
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
