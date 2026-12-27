#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_docs)]
#![forbid(clippy::undocumented_unsafe_blocks)]

//! Isolated, zero-allocation, zero-I/O, zero-parsing SIMD pixel, mask, and separable stencil
//! kernels for `libimg`.
//!
//! # Safety Boundary
//! Every public entry point in this crate is completely safe and validates all memory accesses
//! strictly against the provided Rust slice lengths before dispatching to:
//! - `x86_64`: runtime-detected AVX2+FMA, then SSE4.2 (`std::arch::is_x86_feature_detected!`),
//! - `aarch64`: runtime-detected NEON (`std::arch::is_aarch64_feature_detected!`),
//! - `wasm32`: compile-time `simd128` (`#[cfg(target_feature = "simd128")]`),
//! - all other targets and sub-vector tails: `#![forbid(unsafe_code)]` [`scalar`] fallback.

#[cfg(target_arch = "aarch64")]
mod aarch64;
pub mod scalar;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm32;
#[cfg(target_arch = "x86_64")]
mod x86_64;

/// Sentinel tap index representing an out-of-bounds zero-contributing tap (`[0.0; 4]`) in
/// [`resample_h_rgba_f32`]. Any index `>= src_row.len()` is likewise treated as `[0.0; 4]`
/// without reading `src_row`.
pub const ZERO_TAP_INDEX: u32 = u32::MAX;

/// Boundary sampling mode for [`convolve_h_border_rgba_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SimdBorder {
    /// Clamp out-of-bounds coordinates to `[0, len - 1]`.
    #[default]
    Clamp,
    /// Treat out-of-bounds coordinates as `[0.0; 4]` without reading `src_row`.
    Zero,
    /// Mirror around border pixels (`reflect-101`), safe even when `len == 1`.
    Reflect,
}

/// SIMD instruction-set backend selected by [`active_isa`] on the current host/target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdIsa {
    /// Portable `#![forbid(unsafe_code)]` scalar fallback.
    Scalar,
    /// `x86_64` SSE4.2 (128-bit).
    Sse42,
    /// `x86_64` AVX2 + FMA (256-bit).
    Avx2Fma,
    /// `aarch64` NEON (128-bit).
    Neon,
    /// `wasm32` `simd128` (128-bit).
    WasmSimd128,
}

/// Report the highest-priority SIMD kernel backend active on the current host/target.
#[inline]
pub fn active_isa() -> SimdIsa {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return SimdIsa::Avx2Fma;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return SimdIsa::Sse42;
        }
        SimdIsa::Scalar
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return SimdIsa::Neon;
        }
        SimdIsa::Scalar
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        SimdIsa::WasmSimd128
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )))]
    {
        SimdIsa::Scalar
    }
}

/// Convert packed RGBA `u8` pixels (`4 * n` bytes) into normalized `[0.0, 1.0]` RGBA `f32`
/// pixels, where `n = dst.len().min(src.len() / 4)`.
#[inline]
pub fn rgba_u8_to_f32(src: &[u8], dst: &mut [[f32; 4]]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::rgba_u8_to_f32(src, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::rgba_u8_to_f32(src, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::rgba_u8_to_f32(src, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::rgba_u8_to_f32(src, dst);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::rgba_u8_to_f32(src, dst);
}

/// Expand packed RGB `u8` pixels (`3 * n` bytes) into normalized `[0.0, 1.0]` RGBA `f32` pixels
/// with opaque alpha `1.0`, where `n = dst.len().min(src.len() / 3)`.
#[inline]
pub fn rgb_u8_to_rgba_f32(src: &[u8], dst: &mut [[f32; 4]]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::rgb_u8_to_rgba_f32(src, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::rgb_u8_to_rgba_f32(src, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::rgb_u8_to_rgba_f32(src, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::rgb_u8_to_rgba_f32(src, dst);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::rgb_u8_to_rgba_f32(src, dst);
}

/// Quantize normalized RGBA `f32` pixels into packed RGBA `u8` bytes (`4 * n` bytes), clamping to
/// `[0.0, 1.0]` (`NaN -> 0`) and rounding ties away from zero (`f32::round`), where
/// `n = src.len().min(dst.len() / 4)`.
#[inline]
pub fn rgba_f32_to_u8(src: &[[f32; 4]], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::rgba_f32_to_u8(src, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::rgba_f32_to_u8(src, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::rgba_f32_to_u8(src, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::rgba_f32_to_u8(src, dst);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::rgba_f32_to_u8(src, dst);
}

/// Quantize normalized RGBA `f32` pixels into packed RGB `u8` bytes (`3 * n` bytes, dropping
/// alpha), clamping to `[0.0, 1.0]` (`NaN -> 0`) and rounding ties away from zero (`f32::round`),
/// where `n = src.len().min(dst.len() / 3)`.
#[inline]
pub fn rgba_f32_to_rgb_u8(src: &[[f32; 4]], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::rgba_f32_to_rgb_u8(src, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::rgba_f32_to_rgb_u8(src, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::rgba_f32_to_rgb_u8(src, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::rgba_f32_to_rgb_u8(src, dst);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::rgba_f32_to_rgb_u8(src, dst);
}

/// Apply per-channel gain and bias `p[c] = p[c] * gain[c] + bias[c]` in place over `pixels`.
#[inline]
pub fn gain_bias_rgba_f32(pixels: &mut [[f32; 4]], gain: [f32; 4], bias: [f32; 4]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::gain_bias_rgba_f32(pixels, gain, bias) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::gain_bias_rgba_f32(pixels, gain, bias) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::gain_bias_rgba_f32(pixels, gain, bias) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::gain_bias_rgba_f32(pixels, gain, bias);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::gain_bias_rgba_f32(pixels, gain, bias);
}

/// Apply a row-major `3x3` color matrix to RGB channels in place, preserving alpha bit-identically.
#[inline]
pub fn color_matrix_3x3_rgba_f32(pixels: &mut [[f32; 4]], matrix: [[f32; 3]; 3]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::color_matrix_3x3_rgba_f32(pixels, matrix) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::color_matrix_3x3_rgba_f32(pixels, matrix) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::color_matrix_3x3_rgba_f32(pixels, matrix) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::color_matrix_3x3_rgba_f32(pixels, matrix);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::color_matrix_3x3_rgba_f32(pixels, matrix);
}

/// Apply a row-major `4x4` affine transform `out = matrix * px + bias` in place over `pixels`.
#[inline]
pub fn affine_4x4_rgba_f32(pixels: &mut [[f32; 4]], matrix: [[f32; 4]; 4], bias: [f32; 4]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::affine_4x4_rgba_f32(pixels, matrix, bias) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::affine_4x4_rgba_f32(pixels, matrix, bias) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::affine_4x4_rgba_f32(pixels, matrix, bias) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::affine_4x4_rgba_f32(pixels, matrix, bias);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::affine_4x4_rgba_f32(pixels, matrix, bias);
}

/// Blend `src` into `dst` weighted by per-pixel coverage `alpha` over
/// `n = dst.len().min(src.len()).min(alpha.len())` pixels, preserving exact endpoints:
/// - `alpha[i] <= 0.0` (or `NaN`): `dst[i]` is unchanged bit-for-bit (even if `src[i]` is `NaN`/`Inf`).
/// - `alpha[i] >= 1.0`: `dst[i] = src[i]` bit-for-bit (even if `dst[i]` is `NaN`/`Inf`).
/// - `0.0 < alpha[i] < 1.0`: `dst[i] = dst[i] + alpha[i] * (src[i] - dst[i])`.
#[inline]
pub fn masked_lerp_rgba_f32(dst: &mut [[f32; 4]], src: &[[f32; 4]], alpha: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::masked_lerp_rgba_f32(dst, src, alpha) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::masked_lerp_rgba_f32(dst, src, alpha) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::masked_lerp_rgba_f32(dst, src, alpha) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::masked_lerp_rgba_f32(dst, src, alpha);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::masked_lerp_rgba_f32(dst, src, alpha);
}

/// Convert `n = src.len().min(dst.len())` `u8` mask alpha bytes into normalized `[0.0, 1.0]` `f32`
/// coverages and return `(all_zero, all_max)` (`(true, true)` when `n == 0`).
#[inline]
pub fn alpha_u8_to_f32_scan(src: &[u8], dst: &mut [f32]) -> (bool, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            return unsafe { x86_64::avx2::alpha_u8_to_f32_scan(src, dst) };
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            return unsafe { x86_64::sse42::alpha_u8_to_f32_scan(src, dst) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::alpha_u8_to_f32_scan(src, dst) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::alpha_u8_to_f32_scan(src, dst)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::alpha_u8_to_f32_scan(src, dst)
}

/// Apply clamped-border 1D horizontal convolution with `kernel` (centered at `kernel.len() / 2`)
/// across `n = src_row.len().min(dst_row.len())` RGBA `f32` pixels.
///
/// Out-of-bounds horizontal coordinates clamp to `[0, src_row.len() - 1]`. Empty `kernel` fills
/// `dst_row[..n]` with `[0.0; 4]`.
#[inline]
pub fn convolve_h_rgba_f32(src_row: &[[f32; 4]], dst_row: &mut [[f32; 4]], kernel: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::convolve_h_rgba_f32(src_row, dst_row, kernel) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::convolve_h_rgba_f32(src_row, dst_row, kernel) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::convolve_h_rgba_f32(src_row, dst_row, kernel) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::convolve_h_rgba_f32(src_row, dst_row, kernel);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::convolve_h_rgba_f32(src_row, dst_row, kernel);
}

/// Combine `taps = src_rows.len().min(kernel.len())` horizontal RGBA `f32` rows weighted by
/// `kernel[..taps]` into `dst_row[..n]`, where `n` is the minimum of `dst_row.len()` and each
/// source row's length (vertical separable convolution pass, zero heap allocation).
#[inline]
pub fn convolve_v_row_rgba_f32(src_rows: &[&[[f32; 4]]], dst_row: &mut [[f32; 4]], kernel: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::convolve_v_row_rgba_f32(src_rows, dst_row, kernel) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::convolve_v_row_rgba_f32(src_rows, dst_row, kernel) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::convolve_v_row_rgba_f32(src_rows, dst_row, kernel) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::convolve_v_row_rgba_f32(src_rows, dst_row, kernel);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::convolve_v_row_rgba_f32(src_rows, dst_row, kernel);
}

/// Apply border-aware 1D horizontal convolution with `kernel` (centered at `kernel.len() / 2`)
/// across `n = src_row.len().min(dst_row.len())` RGBA `f32` pixels using [`SimdBorder`].
///
/// The branch-free interior runs through the active SIMD [`convolve_h_rgba_f32`] path (including
/// symmetric-odd tap folding for Gaussian/box blurs), while only out-of-bounds edge lanes apply
/// `border`. An empty `kernel` writes zeros to `dst_row[..n]`.
#[inline]
pub fn convolve_h_border_rgba_f32(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    kernel: &[f32],
    border: SimdBorder,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::convolve_h_border_rgba_f32(src_row, dst_row, kernel, border) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::convolve_h_border_rgba_f32(src_row, dst_row, kernel, border) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::convolve_h_border_rgba_f32(src_row, dst_row, kernel, border) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::convolve_h_border_rgba_f32(src_row, dst_row, kernel, border);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::convolve_h_border_rgba_f32(src_row, dst_row, kernel, border);
}

/// Horizontally resample an RGBA `f32` row using a precomputed fixed-stride tap table
/// (`taps_per_pixel` entries per output pixel, supporting bilinear, bicubic, Lanczos-3, and
/// widened anti-aliased downsampling kernels) with zero heap allocation.
///
/// Writes `n = dst_row.len().min(tap_indices.len() / taps_per_pixel).min(tap_weights.len() / taps_per_pixel)`
/// pixels (leaving `dst_row[n..]` untouched). If `taps_per_pixel == 0`, fills `dst_row` with
/// zeros; if `src_row` is empty, fills `dst_row[..n]` with zeros. Any tap index
/// `>= src_row.len()` (such as [`ZERO_TAP_INDEX`]) contributes `[0.0; 4]` without reading
/// `src_row`.
#[inline]
pub fn resample_h_rgba_f32(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    tap_indices: &[u32],
    tap_weights: &[f32],
    taps_per_pixel: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe {
                x86_64::avx2::resample_h_rgba_f32(
                    src_row,
                    dst_row,
                    tap_indices,
                    tap_weights,
                    taps_per_pixel,
                )
            };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe {
                x86_64::sse42::resample_h_rgba_f32(
                    src_row,
                    dst_row,
                    tap_indices,
                    tap_weights,
                    taps_per_pixel,
                )
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::resample_h_rgba_f32(
                    src_row,
                    dst_row,
                    tap_indices,
                    tap_weights,
                    taps_per_pixel,
                )
            };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::resample_h_rgba_f32(src_row, dst_row, tap_indices, tap_weights, taps_per_pixel);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::resample_h_rgba_f32(src_row, dst_row, tap_indices, tap_weights, taps_per_pixel);
}

/// Vertically combine `taps = src_rows.len().min(weights.len())` RGBA `f32` rows weighted by
/// `weights[..taps]` into `dst_row[..n]`, where `n` is the minimum of `dst_row.len()` and each
/// participating source row's length (zero heap allocation).
///
/// Specializes common separable resampling tap counts (`1`, `2` bilinear, `4` bicubic,
/// `6` Lanczos-3) and handles arbitrary widened tap counts via [`convolve_v_row_rgba_f32`].
/// If `taps == 0`, fills `dst_row` with zeros.
#[inline]
pub fn resample_v_row_rgba_f32(
    src_rows: &[&[[f32; 4]]],
    dst_row: &mut [[f32; 4]],
    weights: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::resample_v_row_rgba_f32(src_rows, dst_row, weights) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::resample_v_row_rgba_f32(src_rows, dst_row, weights) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::resample_v_row_rgba_f32(src_rows, dst_row, weights) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::resample_v_row_rgba_f32(src_rows, dst_row, weights);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::resample_v_row_rgba_f32(src_rows, dst_row, weights);
}

/// Convert RGB channels from IEC 61966-2-1 sRGB to linear light in place, preserving alpha (`[3]`)
/// bit-identically.
///
/// Non-finite and `<= 0.0` RGB lanes map to `+0.0`, `[0.0, 1.0]` lanes use a `powf`-free minimax
/// polynomial accurate to `< 1e-6` (well within `1e-5`) against [`scalar::srgb_to_linear_rgba_f32`],
/// and finite HDR lanes `> 1.0` fall back to exact `powf(2.4)`.
#[inline]
pub fn srgb_to_linear_rgba_f32(pixels: &mut [[f32; 4]]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::srgb_to_linear_rgba_f32(pixels) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::srgb_to_linear_rgba_f32(pixels) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::srgb_to_linear_rgba_f32(pixels) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::srgb_to_linear_rgba_f32(pixels);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::srgb_to_linear_rgba_f32(pixels);
}

/// Convert RGB channels from linear light to IEC 61966-2-1 sRGB in place, preserving alpha (`[3]`)
/// bit-identically.
///
/// Non-finite and `<= 0.0` RGB lanes map to `+0.0`, `[0.0, 1.0]` lanes use a `powf`-free minimax
/// polynomial accurate to `< 1e-6` (well within `1e-5`) against [`scalar::linear_to_srgb_rgba_f32`],
/// and finite HDR lanes `> 1.0` fall back to exact `powf(1.0 / 2.4)`.
#[inline]
pub fn linear_to_srgb_rgba_f32(pixels: &mut [[f32; 4]]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::linear_to_srgb_rgba_f32(pixels) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 runtime availability checked immediately above.
            unsafe { x86_64::sse42::linear_to_srgb_rgba_f32(pixels) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::linear_to_srgb_rgba_f32(pixels) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::linear_to_srgb_rgba_f32(pixels);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::linear_to_srgb_rgba_f32(pixels);
}

/// Alternating two-channel phase of a single 2×2 Bayer CFA row starting at column `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BayerRowPhase {
    /// Even columns are red (`R`), odd columns are green-on-red-row (`Gr`).
    Rg,
    /// Even columns are green-on-red-row (`Gr`), odd columns are red (`R`).
    Gr,
    /// Even columns are blue (`B`), odd columns are green-on-blue-row (`Gb`).
    Bg,
    /// Even columns are green-on-blue-row (`Gb`), odd columns are blue (`B`).
    Gb,
}

/// Unpack tight MSB-first 12-bit packed Bayer samples (`3` bytes per `2` pixels) into `dst`,
/// writing `n = dst.len().min((src.len() / 3) * 2 + usize::from(src.len() % 3 >= 2))` samples.
///
/// Dispatches to AVX2 on `x86_64` when AVX2+FMA are available and falls back to [`scalar`]
/// otherwise.
#[inline]
pub fn bayer_unpack_12be_u16(src: &[u8], dst: &mut [u16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe { x86_64::avx2::bayer_unpack_12be_u16(src, dst) };
            return;
        }
    }
    scalar::bayer_unpack_12be_u16(src, dst);
}

/// Normalize and white-balance one alternating-phase Bayer row of `u16` sensor samples into `dst`,
/// writing `n = src.len().min(dst.len())` values.
///
/// Even columns use index `0` and odd columns use index `1` of `black`, `inv_span`, and `wb`:
/// `lin = ((f32::from(s) - black[p]) * inv_span[p]).max(0.0)`, `val = lin * wb[p]`, saturating
/// non-finite results to [`f32::MAX`] and clamping finite results to `>= 0.0`.
///
/// Dispatches to AVX2+FMA on `x86_64` when available and falls back to [`scalar`] otherwise.
#[inline]
pub fn bayer_normalize_row_u16_to_f32(
    src: &[u16],
    dst: &mut [f32],
    black: [f32; 2],
    inv_span: [f32; 2],
    wb: [f32; 2],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe {
                x86_64::avx2::bayer_normalize_row_u16_to_f32(src, dst, black, inv_span, wb);
            }
            return;
        }
    }
    scalar::bayer_normalize_row_u16_to_f32(src, dst, black, inv_span, wb);
}

/// Fused Malvar-He-Cutler (2004) 5×5 Bayer demosaic, 3×3 color matrix (with exact `R == G == B`
/// neutral preservation), and optional `[0.0, 1.0]` clamp into opaque `[R, G, B, 1.0]` pixels.
///
/// Each slice in `rows` (`[y - 2, y - 1, y, y + 1, y + 2]`) must include 2 mirrored border samples
/// on both ends so output pixel `x` is centered at `rows[k][x + 2]`. Writes
/// `n = dst.len().min(min_k(rows[k].len().saturating_sub(4)))` pixels and leaves any trailing
/// elements of `dst` untouched.
///
/// Dispatches to AVX2+FMA on `x86_64` when available and falls back to [`scalar`] otherwise.
#[inline]
pub fn bayer_mhc_develop_row_rgba_f32(
    rows: [&[f32]; 5],
    dst: &mut [[f32; 4]],
    phase: BayerRowPhase,
    matrix: [[f32; 3]; 3],
    clamp_output: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe {
                x86_64::avx2::bayer_mhc_develop_row_rgba_f32(
                    rows,
                    dst,
                    phase,
                    matrix,
                    clamp_output,
                );
            }
            return;
        }
    }
    scalar::bayer_mhc_develop_row_rgba_f32(rows, dst, phase, matrix, clamp_output);
}

/// Fused Malvar-He-Cutler (2004) 5×5 Bayer demosaic, 3×3 color matrix (with exact `R == G == B`
/// neutral preservation), and optional `[0.0, 1.0]` clamp written directly as native-endian
/// `RGBA_F32` bytes (`16` bytes per pixel, no alignment required on `dst`).
///
/// Writes `n = (dst.len() / 16).min(min_k(rows[k].len().saturating_sub(4)))` pixels with the same
/// 2-sample horizontal padding contract as [`bayer_mhc_develop_row_rgba_f32`].
///
/// Dispatches to AVX2+FMA on `x86_64` when available and falls back to [`scalar`] otherwise.
#[inline]
pub fn bayer_mhc_develop_row_rgba_f32_bytes(
    rows: [&[f32]; 5],
    dst: &mut [u8],
    phase: BayerRowPhase,
    matrix: [[f32; 3]; 3],
    clamp_output: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA runtime availability checked immediately above.
            unsafe {
                x86_64::avx2::bayer_mhc_develop_row_rgba_f32_bytes(
                    rows,
                    dst,
                    phase,
                    matrix,
                    clamp_output,
                );
            }
            return;
        }
    }
    scalar::bayer_mhc_develop_row_rgba_f32_bytes(rows, dst, phase, matrix, clamp_output);
}

/// Return `true` when [`adler32_update`] dispatches to a hardware SIMD kernel on this host
/// rather than the portable [`scalar`] fallback.
#[inline]
pub fn has_hw_adler32() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Return `true` when [`crc32_update`] dispatches to a hardware carryless-multiplication kernel
/// (for inputs of at least 64 bytes) on this host rather than the portable [`scalar`] fallback.
#[inline]
pub fn has_hw_crc32() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("sse4.1")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Return `true` when [`png_unfilter_sub`], [`png_unfilter_up`], [`png_unfilter_avg`],
/// [`png_unfilter_paeth`] (for supported `bpp`), and [`swap_u16_be_ne`] dispatch to hardware SIMD
/// kernels on this host rather than the portable [`scalar`] fallback.
#[inline]
pub fn has_hw_png_unfilter() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Update a running RFC 1950 Adler-32 digest `(s2 << 16) | s1` with `data`.
///
/// Dispatches to AVX2 on `x86_64` when available and falls back to [`scalar`] otherwise.
/// Both incoming 16-bit halves are reduced modulo `65,521` before accumulation.
#[inline]
pub fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::png_kernels::adler32_update_avx2(adler, data) };
        }
    }
    scalar::adler32_update(adler, data)
}

/// Update a running RFC 1952 / ISO 3309 (IEEE 802.3) CRC-32 digest with `data`.
///
/// Dispatches to 4-way carryless-multiplication folding (`AVX+PCLMULQDQ+SSE4.1`, then
/// `PCLMULQDQ+SSE4.1`) on `x86_64` when available and falls back to [`scalar`] otherwise.
#[inline]
pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if data.len() >= 64
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            if std::arch::is_x86_feature_detected!("avx") {
                // SAFETY: AVX, PCLMULQDQ, and SSE4.1 runtime availability checked above.
                return unsafe { x86_64::png_kernels::crc32_update_pclmul_avx(crc, data) };
            }
            // SAFETY: PCLMULQDQ and SSE4.1 runtime availability checked above.
            return unsafe { x86_64::png_kernels::crc32_update_pclmul(crc, data) };
        }
    }
    scalar::crc32_update(crc, data)
}

/// Convert big-endian `u16` sample pairs in `buf` to native endianness in place, leaving any
/// trailing odd byte untouched.
///
/// Dispatches to AVX2 on `x86_64` when available and falls back to [`scalar`] otherwise.
#[inline]
pub fn swap_u16_be_ne(buf: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::png_kernels::swap_u16_be_ne_avx2(buf) };
            return;
        }
    }
    scalar::swap_u16_be_ne(buf);
}

/// Unfilter an ISO/IEC 15948 PNG `Sub` scanline in place (no-op when `bpp == 0`).
///
/// Dispatches to AVX2 prefix-sum kernels for `bpp` in `{3, 4, 6, 8}` on `x86_64` when
/// available and falls back to [`scalar`] otherwise.
#[inline]
pub fn png_unfilter_sub(row: &mut [u8], bpp: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(bpp, 3 | 4 | 6 | 8) && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::png_kernels::unfilter_sub_avx2(row, bpp) };
            return;
        }
    }
    scalar::png_unfilter_sub(row, bpp);
}

/// Unfilter an ISO/IEC 15948 PNG `Up` scanline in place over `row.len().min(prev.len())` bytes.
///
/// Dispatches to AVX2 on `x86_64` when available and falls back to [`scalar`] otherwise.
#[inline]
pub fn png_unfilter_up(row: &mut [u8], prev: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::png_kernels::unfilter_up_avx2(row, prev) };
            return;
        }
    }
    scalar::png_unfilter_up(row, prev);
}

/// Unfilter an ISO/IEC 15948 PNG `Average` scanline in place over `row.len().min(prev.len())`
/// bytes (no-op when `bpp == 0`).
///
/// Dispatches to AVX2 for `bpp` in `{3, 4, 6, 8}` on `x86_64` when available and falls back to
/// [`scalar`] otherwise.
#[inline]
pub fn png_unfilter_avg(row: &mut [u8], prev: &[u8], bpp: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(bpp, 3 | 4 | 6 | 8) && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::png_kernels::unfilter_avg_avx2(row, prev, bpp) };
            return;
        }
    }
    scalar::png_unfilter_avg(row, prev, bpp);
}

/// Unfilter an ISO/IEC 15948 PNG `Paeth` scanline in place over `row.len().min(prev.len())`
/// bytes with exact tie-breaking (`a`, then `b`, then `c`; no-op when `bpp == 0`).
///
/// Dispatches to AVX2 for `bpp` in `{3, 4, 6, 8}` on `x86_64` when available and falls back to
/// [`scalar`] otherwise.
#[inline]
pub fn png_unfilter_paeth(row: &mut [u8], prev: &[u8], bpp: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(bpp, 3 | 4 | 6 | 8) && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::png_kernels::unfilter_paeth_avx2(row, prev, bpp) };
            return;
        }
    }
    scalar::png_unfilter_paeth(row, prev, bpp);
}

/// Return `true` when the JPEG kernels ([`jpeg_idct_8x8_t`], [`jpeg_idct_8x8_t_low4`],
/// [`jpeg_ycbcr_to_rgb`], [`jpeg_upsample_h2v2`]) dispatch to hardware SIMD (AVX2) on this host.
#[inline]
pub fn has_hw_jpeg() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Compute an 8x8 ITU-T T.81 LLM `f32` inverse DCT on a transposed `block_t[col][row]`
/// and write level-shifted `u8` samples into `out` with row stride `stride`.
///
/// No-op when `stride < 8` or `out.len() < 7 * stride + 8`. Dispatches to AVX2 on `x86_64`
/// (without FMA contraction, preserving exact IEEE-754 parity with [`scalar`]).
#[inline]
pub fn jpeg_idct_8x8_t(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::jpeg_idct_8x8_t_avx2(block_t, out, stride) };
            return;
        }
    }
    scalar::jpeg_idct_8x8_t(block_t, out, stride);
}

/// Same as [`jpeg_idct_8x8_t`], reading only the top-left `block_t[0..4][0..4]` quadrant
/// and treating all other coefficients as zero.
#[inline]
pub fn jpeg_idct_8x8_t_low4(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::jpeg_idct_8x8_t_low4_avx2(block_t, out, stride) };
            return;
        }
    }
    scalar::jpeg_idct_8x8_t_low4(block_t, out, stride);
}

/// Convert `n = min(y.len(), cb.len(), cr.len(), out.len() / 3)` planar ITU-T T.871
/// YCbCr samples to interleaved RGB8 using exact Q16 fixed-point rounding.
///
/// Dispatches to AVX2 on `x86_64` when available and falls back to [`scalar`] otherwise.
#[inline]
pub fn jpeg_ycbcr_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::jpeg_ycbcr_to_rgb_avx2(y, cb, cr, out) };
            return;
        }
    }
    scalar::jpeg_ycbcr_to_rgb(y, cb, cr, out);
}

/// Centered 2x2 (`9:3:3:1` triangle) chroma upsampling of
/// `in_w = min(near.len(), far.len(), out.len() / 2)` samples into `out[..in_w * 2]`.
///
/// Dispatches to AVX2 on `x86_64` when available and falls back to [`scalar`] otherwise.
#[inline]
pub fn jpeg_upsample_h2v2(near: &[u8], far: &[u8], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::jpeg_upsample_h2v2_avx2(near, far, out) };
            return;
        }
    }
    scalar::jpeg_upsample_h2v2(near, far, out);
}

/// Return `true` when the WebP VP8L kernels ([`vp8l_subtract_green`],
/// [`vp8l_inverse_color_run`], [`vp8l_predictor_run`], [`rgba_to_rgb_compact`]) dispatch
/// to hardware SIMD (AVX2) on this host.
#[inline]
pub fn has_hw_webp() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Apply RFC 9649 §3.5.3 VP8L inverse `SubtractGreen` transform in place on RGBA8 pixels.
#[inline]
pub fn vp8l_subtract_green(px: &mut [[u8; 4]]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::vp8l_subtract_green_avx2(px) };
            return;
        }
    }
    scalar::vp8l_subtract_green(px);
}

/// Apply RFC 9649 §3.5.2 VP8L inverse `Color` transform with constant deltas
/// `(r2b, g2b, g2r)` in place on RGBA8 pixels.
#[inline]
pub fn vp8l_inverse_color_run(px: &mut [[u8; 4]], r2b: i8, g2b: i8, g2r: i8) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::vp8l_inverse_color_run_avx2(px, r2b, g2b, g2r) };
            return;
        }
    }
    scalar::vp8l_inverse_color_run(px, r2b, g2b, g2r);
}

/// Apply one RFC 9649 §3.5.1 VP8L inverse predictor mode (`0..=13`; values `>= 13`
/// select mode 13) over `n = min(cur.len(), prev_win.len().saturating_sub(2))` pixels,
/// returning the final reconstructed pixel (or `left` when `n == 0`).
#[inline]
pub fn vp8l_predictor_run(
    mode: u8,
    prev_win: &[[u8; 4]],
    cur: &mut [[u8; 4]],
    left: [u8; 4],
) -> [u8; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe {
                x86_64::codec_kernels::vp8l_predictor_run_avx2(mode, prev_win, cur, left)
            };
        }
    }
    scalar::vp8l_predictor_run(mode, prev_win, cur, left)
}

/// Compact `n = buf.len() / 4` interleaved RGBA8 pixels in place into `buf[..n * 3]`
/// and return `n * 3`. Bytes in `buf[n * 3..]` are unspecified.
#[inline]
pub fn rgba_to_rgb_compact(buf: &mut [u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::codec_kernels::rgba_to_rgb_compact_avx2(buf) };
        }
    }
    scalar::rgba_to_rgb_compact(buf)
}

/// Return `true` when the OpenEXR binary16/DWA kernels ([`exr_f16_to_f32_bits`],
/// [`exr_f32_to_f16_bits`], [`exr_dwa_idct_8x8_f16`]) dispatch to hardware SIMD
/// (AVX2 + F16C) on this host.
#[inline]
pub fn has_hw_exr_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Convert `n = min(src.len(), dst.len())` IEEE 754 binary16 bit patterns to binary32
/// bit patterns, preserving `-0.0`, subnormals, `±Inf`, and exact `NaN` payloads.
#[inline]
pub fn exr_f16_to_f32_bits(src: &[u16], dst: &mut [u32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::exr_f16_to_f32_bits_f16c(src, dst) };
            return;
        }
    }
    scalar::exr_f16_to_f32_bits(src, dst);
}

/// Convert `n = min(src.len(), dst.len())` IEEE 754 binary32 values to binary16 bit
/// patterns using round-to-nearest-ties-to-even.
#[inline]
pub fn exr_f32_to_f16_bits(src: &[f32], dst: &mut [u16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::exr_f32_to_f16_bits_f16c(src, dst) };
            return;
        }
    }
    scalar::exr_f32_to_f16_bits(src, dst);
}

/// Convert an 8x8 row-major binary16 OpenEXR DWA coefficient block to `f32` and run
/// the 2D OpenEXR DWA inverse DCT in exact non-FMA IEEE-754 order.
#[inline]
pub fn exr_dwa_idct_8x8_f16(src: &[u16; 64], dst: &mut [f32; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::exr_dwa_idct_8x8_f16_avx2(src, dst) };
            return;
        }
    }
    scalar::exr_dwa_idct_8x8_f16(src, dst);
}
