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
//! - `aarch64`: runtime-detected NEON, ARMv8.2 `fp16` / `dotprod`, and ARMv8 CRC32 (`std::arch::is_aarch64_feature_detected!`),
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::bayer_unpack_12be_u16(src, dst) };
            return;
        }
    }
    scalar::bayer_unpack_12be_u16(src, dst);
}

/// Unpack Sony ARW2 32-byte / 32-pixel delta-packed groups (two interleaved 16-byte LSB-first
/// blocks per 32 columns: even parity then odd parity) into `dst`, processing
/// `groups = (src.len() / 32).min(dst.len() / 32)` groups and leaving any trailing elements
/// untouched.
///
/// Each 16-byte block stores `max` (11b), `min` (11b), `imax` (4b), `imin` (4b), and 14 × 7-bit
/// deltas with shift `sh in 0..=4` such that `(0x80 << sh) > max - min`. Output 11-bit samples
/// are mapped either through the 5-segment piecewise-linear `tone_knees` curve (slopes
/// `1, 2, 4, 8, 16` over `val11 << 1`, clamped to `(1 << (11 + shift_up.min(5))) - 1`) or
/// left-shifted by `shift_up.min(5)`. Returns `Err(block_byte_offset)` on the first invalid
/// 16-byte block (`max < min` or `imax == imin && max != min`) before writing that group.
///
/// Dispatches to AVX2 on `x86_64` and NEON on `aarch64` when available at runtime, falling back
/// to [`scalar`] otherwise.
#[inline]
pub fn arw2_unpack_row_u16(
    src: &[u8],
    dst: &mut [u16],
    shift_up: u8,
    tone_knees: Option<[u16; 4]>,
) -> Result<(), usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::avx2::arw2_unpack_row_u16(src, dst, shift_up, tone_knees) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::arw2_unpack_row_u16(src, dst, shift_up, tone_knees) };
        }
    }
    scalar::arw2_unpack_row_u16(src, dst, shift_up, tone_knees)
}

/// Undo TIFF 6.0 horizontal differencing (`Predictor = 2`) in place on one scanline of
/// native-endian samples (`bytes_per_sample` in `{1, 2, 4}`, `stride_samples >= 1`).
///
/// No-op when `stride_samples == 0` or `bytes_per_sample` is not in `{1, 2, 4}`; any trailing
/// bytes beyond a whole multiple of `bytes_per_sample` are left untouched. Dispatches to AVX2 on
/// `x86_64` and NEON on `aarch64` when available at runtime, falling back to [`scalar`].
#[inline]
pub fn tiff_unpredict_horizontal_row(
    row: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::tiff_dng_kernels::tiff_unpredict_horizontal_row(
                    row,
                    bytes_per_sample,
                    stride_samples,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::tiff_unpredict_horizontal_row(row, bytes_per_sample, stride_samples);
            }
            return;
        }
    }
    scalar::tiff_unpredict_horizontal_row(row, bytes_per_sample, stride_samples);
}

/// Apply TIFF 6.0 horizontal differencing (`Predictor = 2`) in place on one scanline of
/// native-endian samples (`bytes_per_sample` in `{1, 2, 4}`, `stride_samples >= 1`).
///
/// Exact inverse of [`tiff_unpredict_horizontal_row`]. Dispatches to AVX2 on `x86_64` and NEON
/// on `aarch64` when available at runtime, falling back to [`scalar`].
#[inline]
pub fn tiff_predict_horizontal_row(row: &mut [u8], bytes_per_sample: usize, stride_samples: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::tiff_dng_kernels::tiff_predict_horizontal_row(
                    row,
                    bytes_per_sample,
                    stride_samples,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::tiff_predict_horizontal_row(row, bytes_per_sample, stride_samples);
            }
            return;
        }
    }
    scalar::tiff_predict_horizontal_row(row, bytes_per_sample, stride_samples);
}

/// Undo the Adobe TIFF Technical Note 3 floating-point predictor (`Predictor = 3`) in place on
/// one scanline (`bytes_per_sample` in `{2, 3, 4}`), using `scratch` (`scratch.len() >= row.len()`).
///
/// Performs byte-wise horizontal prefix summation with stride `stride_samples`, then unshuffles
/// the big-endian byte planes into native-endian interleaved samples. No-op when inputs are empty,
/// `stride_samples == 0`, `bytes_per_sample` is outside `2..=4`, `row.len()` is not divisible by
/// `bytes_per_sample`, or `scratch.len() < row.len()`. Dispatches to AVX2 on `x86_64` and NEON
/// on `aarch64` when available at runtime, falling back to [`scalar`].
#[inline]
pub fn tiff_unpredict_fp_row(
    row: &mut [u8],
    scratch: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::tiff_dng_kernels::tiff_unpredict_fp_row(
                    row,
                    scratch,
                    bytes_per_sample,
                    stride_samples,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::tiff_unpredict_fp_row(row, scratch, bytes_per_sample, stride_samples);
            }
            return;
        }
    }
    scalar::tiff_unpredict_fp_row(row, scratch, bytes_per_sample, stride_samples);
}

/// Apply the Adobe TIFF Technical Note 3 floating-point predictor (`Predictor = 3`) in place on
/// one scanline of native-endian samples (`bytes_per_sample` in `{2, 3, 4}`), using `scratch`
/// (`scratch.len() >= row.len()`).
///
/// Exact inverse of [`tiff_unpredict_fp_row`]: shuffles native-endian samples into big-endian byte
/// planes and applies byte-wise horizontal differencing with stride `stride_samples`. Dispatches
/// to AVX2 on `x86_64` and NEON on `aarch64` when available at runtime, falling back to [`scalar`].
#[inline]
pub fn tiff_predict_fp_row(
    row: &mut [u8],
    scratch: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::tiff_dng_kernels::tiff_predict_fp_row(
                    row,
                    scratch,
                    bytes_per_sample,
                    stride_samples,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::tiff_predict_fp_row(row, scratch, bytes_per_sample, stride_samples);
            }
            return;
        }
    }
    scalar::tiff_predict_fp_row(row, scratch, bytes_per_sample, stride_samples);
}

/// Apply DNG opcode 3 (`FixVignetteRadial`) to one row of `n = dx2.len().min(row.len() / planes)`
/// interleaved `f32` pixels using precomputed normalized `dx2[x] = dx * dx` and `dy2 = dy * dy`.
///
/// Evaluates the degree-5 `r^2` Horner polynomial in IEEE-754 `f64` with separate multiply and
/// add (no FMA) for bit-exact parity with [`scalar`], clamping gains and output samples to
/// `[0.0, max_sample]` (mapping output `NaN` to `0.0`). No-op when `planes == 0` or
/// `!(max_sample >= 0.0)`. Dispatches to AVX2 on `x86_64` and NEON on `aarch64`.
#[inline]
pub fn dng_fix_vignette_radial_row_f32(
    row: &mut [f32],
    dx2: &[f64],
    dy2: f64,
    coeffs: &[f64; 5],
    planes: usize,
    max_sample: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::tiff_dng_kernels::dng_fix_vignette_radial_row_f32(
                    row, dx2, dy2, coeffs, planes, max_sample,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::dng_fix_vignette_radial_row_f32(row, dx2, dy2, coeffs, planes, max_sample);
            }
            return;
        }
    }
    scalar::dng_fix_vignette_radial_row_f32(row, dx2, dy2, coeffs, planes, max_sample);
}

/// Apply DNG opcode 9 (`GainMap`) bilinear interpolation across a horizontal span sharing one
/// `(h0, h1)` grid cell, updating `row[i * stride]` for `i` in `0..n` without modifying
/// intervening lanes.
///
/// `params` is `[g00, dg0, g01, dg1, fy, max_sample]` where `dg0 = g10 - g00` and
/// `dg1 = g11 - g01`. Uses separate `f32` multiply and add (no FMA) for bit-exact parity with
/// [`scalar`], clamping outputs to `[0.0, max_sample]` (mapping `NaN` to `0.0`). No-op when
/// `stride == 0`, `row.is_empty()`, or `!(max_sample >= 0.0)`. Dispatches to AVX2 on `x86_64`
/// and NEON on `aarch64`.
#[inline]
pub fn dng_gain_map_span_f32(row: &mut [f32], fx: &[f32], params: &[f32; 6], stride: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::tiff_dng_kernels::dng_gain_map_span_f32(row, fx, params, stride);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::dng_gain_map_span_f32(row, fx, params, stride);
            }
            return;
        }
    }
    scalar::dng_gain_map_span_f32(row, fx, params, stride);
}

/// Evaluate directional X-Trans 6×6 green reconstruction across `count` same-phase pixels at
/// stride `6` (`plane[start + 6 * i]`), writing results to `out[i * out_stride]`.
///
/// Each entry in `dirs` holds `[t, span_step, dist_penalty, cn_step, cp_step]` (`cn_step == 0.0`
/// or `cp_step == 0.0` marks an absent same-color tap) paired with `dir_offs`
/// `[g_neg_off, g_pos_off, cn_off, cp_off]`. Uses separate `f64` multiply, add, and divide
/// (no FMA) in exact tap order for bit-exact parity with [`scalar::xtrans_green_phase_f32`].
/// Returns `false` without panicking if bounds are invalid or any pixel had zero valid
/// directional weights (so the caller can invoke its fallback). Dispatches to AVX2 on `x86_64`
/// and NEON on `aarch64`.
#[inline]
pub fn xtrans_green_phase_f32(
    plane: &[f32],
    start: usize,
    count: usize,
    dirs: &[[f64; 5]],
    dir_offs: &[[isize; 4]],
    out: &mut [f32],
    out_stride: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe {
                x86_64::tiff_dng_kernels::xtrans_green_phase_f32(
                    plane, start, count, dirs, dir_offs, out, out_stride,
                )
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe {
                aarch64::xtrans_green_phase_f32(
                    plane, start, count, dirs, dir_offs, out, out_stride,
                )
            };
        }
    }
    scalar::xtrans_green_phase_f32(plane, start, count, dirs, dir_offs, out, out_stride)
}

/// Evaluate edge-aware ratio-corrected X-Trans 6×6 chroma reconstruction across `count`
/// same-phase pixels at stride `6`, where `layout = [plane_start, green_start, count, out_stride]`,
/// `tap_offs` holds `[plane_off, green_off]` pairs, and `tap_d2` holds squared tap distances.
///
/// Uses separate `f64` multiply, add, and divide (no FMA) in exact tap order for bit-exact parity
/// with [`scalar::xtrans_chroma_phase_f32`]. Returns `false` without panicking if bounds are
/// invalid or any pixel had zero valid neighbor weights. Dispatches to AVX2 on `x86_64` and NEON
/// on `aarch64`.
#[inline]
pub fn xtrans_chroma_phase_f32(
    plane: &[f32],
    green: &[f32],
    layout: &[usize; 4],
    tap_offs: &[[isize; 2]],
    tap_d2: &[f64],
    out: &mut [f32],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe {
                x86_64::tiff_dng_kernels::xtrans_chroma_phase_f32(
                    plane, green, layout, tap_offs, tap_d2, out,
                )
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe {
                aarch64::xtrans_chroma_phase_f32(plane, green, layout, tap_offs, tap_d2, out)
            };
        }
    }
    scalar::xtrans_chroma_phase_f32(plane, green, layout, tap_offs, tap_d2, out)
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::bayer_normalize_row_u16_to_f32(src, dst, black, inv_span, wb) };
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::bayer_mhc_develop_row_rgba_f32(rows, dst, phase, matrix, clamp_output)
            };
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::bayer_mhc_develop_row_rgba_f32_bytes(
                    rows,
                    dst,
                    phase,
                    matrix,
                    clamp_output,
                )
            };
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
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        true
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )))]
    {
        false
    }
}

/// Return `true` when [`crc32_update`] dispatches to a hardware CRC-32 kernel
/// (carryless-multiplication folding for `>= 64` bytes on `x86_64`, or ARMv8 `crc` on `aarch64`)
/// on this host rather than the portable [`scalar`] fallback.
#[inline]
pub fn has_hw_crc32() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("sse4.1")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("crc")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        true
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )))]
    {
        false
    }
}

/// Update a running RFC 1950 Adler-32 digest `(s2 << 16) | s1` with `data`.
///
/// Dispatches to AVX2 on `x86_64`, NEON+`dotprod` (then NEON) on `aarch64`, or `simd128` on
/// `wasm32` when available and falls back to [`scalar`] otherwise. Both incoming 16-bit halves
/// are reduced modulo `65,521` before accumulation.
#[inline]
pub fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::png_kernels::adler32_update_avx2(adler, data) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: NEON and dotprod runtime availability checked immediately above.
                return unsafe { aarch64::adler32_update_dotprod(adler, data) };
            }
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::adler32_update(adler, data) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::adler32_update(adler, data)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::adler32_update(adler, data)
    }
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: ARMv8 CRC32 runtime availability checked immediately above.
            return unsafe { aarch64::crc32_update(crc, data) };
        }
    }
    scalar::crc32_update(crc, data)
}

/// Convert big-endian `u16` sample pairs in `buf` to native endianness in place, leaving any
/// trailing odd byte untouched.
///
/// Dispatches to AVX2 on `x86_64` or `simd128` on `wasm32` when available and falls back to
/// [`scalar`] otherwise.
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::swap_u16_be_ne(buf) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::swap_u16_be_ne(buf);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::swap_u16_be_ne(buf);
    }
}

/// Unfilter an ISO/IEC 15948 PNG `Sub` scanline in place (no-op when `bpp == 0`).
///
/// Dispatches to AVX2 (`x86_64`) or `simd128` (`wasm32`) prefix-sum kernels for `bpp` in
/// `{3, 4, 6, 8}` when available and falls back to [`scalar`] otherwise.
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::png_unfilter_sub(row, bpp) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::png_unfilter_sub(row, bpp);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::png_unfilter_sub(row, bpp);
    }
}

/// Unfilter an ISO/IEC 15948 PNG `Up` scanline in place over `row.len().min(prev.len())` bytes.
///
/// Dispatches to AVX2 on `x86_64` or `simd128` on `wasm32` when available and falls back to
/// [`scalar`] otherwise.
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::png_unfilter_up(row, prev) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::png_unfilter_up(row, prev);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::png_unfilter_up(row, prev);
    }
}

/// Unfilter an ISO/IEC 15948 PNG `Average` scanline in place over `row.len().min(prev.len())`
/// bytes (no-op when `bpp == 0`).
///
/// Dispatches to AVX2 (`x86_64`) or `simd128` (`wasm32`) for `bpp` in `{3, 4, 6, 8}` when
/// available and falls back to [`scalar`] otherwise.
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::png_unfilter_avg(row, prev, bpp) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::png_unfilter_avg(row, prev, bpp);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::png_unfilter_avg(row, prev, bpp);
    }
}

/// Unfilter an ISO/IEC 15948 PNG `Paeth` scanline in place over `row.len().min(prev.len())`
/// bytes with exact tie-breaking (`a`, then `b`, then `c`; no-op when `bpp == 0`).
///
/// Dispatches to AVX2 (`x86_64`) or `simd128` (`wasm32`) for `bpp` in `{3, 4, 6, 8}` when
/// available and falls back to [`scalar`] otherwise.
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::png_unfilter_paeth(row, prev, bpp) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::png_unfilter_paeth(row, prev, bpp);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::png_unfilter_paeth(row, prev, bpp);
    }
}

/// Return `true` when the JPEG kernels ([`jpeg_idct_8x8_t`], [`jpeg_idct_8x8_t_low4`],
/// [`jpeg_ycbcr_to_rgb`], [`jpeg_upsample_h2v2`]) dispatch to hardware SIMD (AVX2 on `x86_64`
/// or `simd128` on `wasm32`) on this host.
#[inline]
pub fn has_hw_jpeg() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        true
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )))]
    {
        false
    }
}

/// Compute an 8x8 ITU-T T.81 LLM `f32` inverse DCT on a transposed `block_t[col][row]`
/// and write level-shifted `u8` samples into `out` with row stride `stride`.
///
/// No-op when `stride < 8` or `out.len() < 7 * stride + 8`. Dispatches to AVX2 on `x86_64`
/// or `simd128` on `wasm32` (without FMA contraction, preserving exact IEEE-754 parity with
/// [`scalar`]).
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jpeg_idct_8x8_t(block_t, out, stride) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::jpeg_idct_8x8_t(block_t, out, stride);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::jpeg_idct_8x8_t(block_t, out, stride);
    }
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jpeg_idct_8x8_t_low4(block_t, out, stride) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::jpeg_idct_8x8_t_low4(block_t, out, stride);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::jpeg_idct_8x8_t_low4(block_t, out, stride);
    }
}

/// Convert `n = min(y.len(), cb.len(), cr.len(), out.len() / 3)` planar ITU-T T.871
/// YCbCr samples to interleaved RGB8 using exact Q16 fixed-point rounding.
///
/// Dispatches to AVX2 on `x86_64` or `simd128` on `wasm32` when available and falls back to
/// [`scalar`] otherwise.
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jpeg_ycbcr_to_rgb(y, cb, cr, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::jpeg_ycbcr_to_rgb(y, cb, cr, out);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::jpeg_ycbcr_to_rgb(y, cb, cr, out);
    }
}

/// Centered 2x2 (`9:3:3:1` triangle) chroma upsampling of
/// `in_w = min(near.len(), far.len(), out.len() / 2)` samples into `out[..in_w * 2]`.
///
/// Dispatches to AVX2 on `x86_64` or `simd128` on `wasm32` when available and falls back to
/// [`scalar`] otherwise.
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jpeg_upsample_h2v2(near, far, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::jpeg_upsample_h2v2(near, far, out);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::jpeg_upsample_h2v2(near, far, out);
    }
}

/// Return `true` when the WebP VP8/VP8L kernels ([`vp8l_subtract_green`],
/// [`vp8l_inverse_color_run`], [`vp8l_predictor_run`], [`rgba_to_rgb_compact`],
/// [`vp8_idct_4x4_add`], [`vp8_upsample_yuv_row_rgb`], [`vp8_upsample_yuv_row_rgba`]) dispatch
/// to hardware SIMD (AVX2 on `x86_64`, NEON on `aarch64`, or `simd128` on `wasm32`) on this host.
#[inline]
pub fn has_hw_webp() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        true
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )))]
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::vp8l_subtract_green(px) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::vp8l_subtract_green(px);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::vp8l_subtract_green(px);
    }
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::vp8l_inverse_color_run(px, r2b, g2b, g2r) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::vp8l_inverse_color_run(px, r2b, g2b, g2r);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::vp8l_inverse_color_run(px, r2b, g2b, g2r);
    }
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::vp8l_predictor_run(mode, prev_win, cur, left) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::vp8l_predictor_run(mode, prev_win, cur, left)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::vp8l_predictor_run(mode, prev_win, cur, left)
    }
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::rgba_to_rgb_compact(buf) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::rgba_to_rgb_compact(buf)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::rgba_to_rgb_compact(buf)
    }
}

/// Return `true` when the OpenEXR binary16/DWA/PIZ kernels ([`exr_f16_to_f32_bits`],
/// [`exr_f32_to_f16_bits`], [`exr_dwa_idct_8x8_f16`]) dispatch to hardware SIMD
/// (AVX2 + F16C on `x86_64`, or NEON on `aarch64`) on this host.
#[inline]
pub fn has_hw_exr_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            if std::arch::is_aarch64_feature_detected!("fp16") {
                // SAFETY: NEON and fp16 runtime availability checked immediately above.
                unsafe { aarch64::exr_f16_to_f32_bits_fp16(src, dst) };
                return;
            }
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::exr_f16_to_f32_bits(src, dst) };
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            if std::arch::is_aarch64_feature_detected!("fp16") {
                // SAFETY: NEON and fp16 runtime availability checked immediately above.
                unsafe { aarch64::exr_f32_to_f16_bits_fp16(src, dst) };
                return;
            }
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::exr_f32_to_f16_bits(src, dst) };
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            if std::arch::is_aarch64_feature_detected!("fp16") {
                // SAFETY: NEON and fp16 runtime availability checked immediately above.
                unsafe { aarch64::exr_dwa_idct_8x8_f16_fp16(src, dst) };
                return;
            }
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::exr_dwa_idct_8x8_f16(src, dst) };
            return;
        }
    }
    scalar::exr_dwa_idct_8x8_f16(src, dst);
}

/// Apply RFC 6386 §14.4 VP8 4x4 inverse DCT and saturating add onto `dst` (`stride` bytes
/// per row; no-op when `stride < 4` or `dst.len() < 3 * stride + 4`).
#[inline]
pub fn vp8_idct_4x4_add(dst: &mut [u8], stride: usize, coeffs: &[i32; 16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::vp8_idct_4x4_add_avx2(dst, stride, coeffs) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::vp8_idct_4x4_add(dst, stride, coeffs) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::vp8_idct_4x4_add(dst, stride, coeffs);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::vp8_idct_4x4_add(dst, stride, coeffs);
    }
}

/// Upsample one VP8 YUV420 row (centered 9:3:3:1 triangle filter, 3:1 borders) and convert
/// to interleaved RGB8 using 14-bit ITU-R BT.601 limited-range fixed-point.
/// No-op when `y` is empty, any chroma slice is shorter than `y.len().div_ceil(2)`, or
/// `out.len() < y.len() * 3`.
#[inline]
pub fn vp8_upsample_yuv_row_rgb(
    y: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    out: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::vp8_upsample_yuv_row_avx2::<3>(
                    y, u_near, u_far, v_near, v_far, out, false,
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
                aarch64::vp8_upsample_yuv_row::<3>(y, u_near, u_far, v_near, v_far, out, false)
            };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::vp8_upsample_yuv_row::<3>(y, u_near, u_far, v_near, v_far, out, false);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::vp8_upsample_yuv_row_rgb(y, u_near, u_far, v_near, v_far, out);
    }
}

/// Same as [`vp8_upsample_yuv_row_rgb`], writing interleaved RGBA8 (`255` alpha unless
/// `preserve_alpha` is `true`, in which case existing alpha bytes are kept).
#[inline]
pub fn vp8_upsample_yuv_row_rgba(
    y: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    out: &mut [u8],
    preserve_alpha: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::vp8_upsample_yuv_row_avx2::<4>(
                    y,
                    u_near,
                    u_far,
                    v_near,
                    v_far,
                    out,
                    preserve_alpha,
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
                aarch64::vp8_upsample_yuv_row::<4>(
                    y,
                    u_near,
                    u_far,
                    v_near,
                    v_far,
                    out,
                    preserve_alpha,
                )
            };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::vp8_upsample_yuv_row::<4>(y, u_near, u_far, v_near, v_far, out, preserve_alpha);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::vp8_upsample_yuv_row_rgba(y, u_near, u_far, v_near, v_far, out, preserve_alpha);
    }
}

/// Apply the OpenEXR PIZ 14-bit inverse 2D Haar wavelet step across all complete
/// contiguous `2x2` quads (`ox1 = 1, ox2 = 2`) in `row0` and `row1`.
#[inline]
pub fn exr_piz_wdec14_rows_p1(row0: &mut [u16], row1: &mut [u16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::exr_piz_wdec14_rows_p1_avx2(row0, row1) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::exr_piz_wdec14_rows_p1(row0, row1) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::exr_piz_wdec14_rows_p1(row0, row1);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::exr_piz_wdec14_rows_p1(row0, row1);
    }
}

/// Apply the OpenEXR PIZ 14-bit inverse 2D Haar wavelet step across all complete
/// stride-2 quads (`ox1 = 2, ox2 = 4`, indices `0` and `2` of each 4-word group)
/// in `row0` and `row1`, leaving odd indices untouched.
#[inline]
pub fn exr_piz_wdec14_rows_p2(row0: &mut [u16], row1: &mut [u16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::exr_piz_wdec14_rows_p2_avx2(row0, row1) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::exr_piz_wdec14_rows_p2(row0, row1) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::exr_piz_wdec14_rows_p2(row0, row1);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::exr_piz_wdec14_rows_p2(row0, row1);
    }
}

/// Map `n = min(r.len(), g.len(), b.len(), dst.len())` planar `u16` indices through
/// `lut_f32` (out-of-range indices map to `0`) and pack native-endian `RGBA_F32` with
/// alpha `1.0`.
#[inline]
pub fn exr_piz_pack_rgb_lut_f32(
    r: &[u16],
    g: &[u16],
    b: &[u16],
    lut_f32: &[u32],
    dst: &mut [[u8; 16]],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::exr_piz_pack_rgb_lut_f32_avx2(r, g, b, lut_f32, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::exr_piz_pack_rgb_lut_f32(r, g, b, lut_f32, dst) };
            return;
        }
    }
    scalar::exr_piz_pack_rgb_lut_f32(r, g, b, lut_f32, dst);
}

/// Run OpenEXR DWA 8x8 inverse DCT (or DC-only scale where `is_dc[c]` is `true`) on a
/// 3-channel Y'CbCr binary16 block, apply inverse BT.709 CSC, round to binary16, map
/// through `lut` (binary16→binary16), convert to binary32, and store interleaved
/// native-endian `RGBA_F32` (alpha `1.0`) into `dst` (`dst_stride` bytes per row; no-op
/// when `dst_stride < 128` or `dst.len() < 7 * dst_stride + 128`).
#[inline]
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
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        let has_simd = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c");
        #[cfg(target_arch = "aarch64")]
        let has_simd = std::arch::is_aarch64_feature_detected!("neon");
        if has_simd {
            let mut raw_t = [[0u16; 64]; 3];
            let mut last_nz = [0u8; 3];
            for c in 0..3 {
                if is_dc[c] {
                    raw_t[c][0] = raw[c][0];
                } else {
                    last_nz[c] = 63;
                    for row in 0..8 {
                        for col in 0..8 {
                            raw_t[c][col * 8 + row] = raw[c][row * 8 + col];
                        }
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            // SAFETY: AVX2 and F16C runtime availability checked via `has_simd` above.
            unsafe {
                x86_64::codec_kernels::exr_dwa_idct_csc_lut_rgba_8x8_t_avx2(
                    &raw_t, last_nz, lut, dst, dst_stride,
                );
            }
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("fp16") {
                // SAFETY: NEON checked via `has_simd` above; fp16 checked immediately above.
                unsafe {
                    aarch64::hbd_dwa_kernels::exr_dwa_idct_csc_lut_rgba_8x8_t_fp16(
                        &raw_t, last_nz, lut, dst, dst_stride,
                    );
                }
            } else {
                // SAFETY: NEON runtime availability checked via `has_simd` above.
                unsafe {
                    aarch64::hbd_dwa_kernels::exr_dwa_idct_csc_lut_rgba_8x8_t(
                        &raw_t, last_nz, lut, dst, dst_stride,
                    );
                }
            }
            return;
        }
    }
    scalar::exr_dwa_idct_csc_lut_rgba_8x8(raw, is_dc, lut, dst, dst_stride);
}

// ============================================================================
// AV1 / AVIF 8-bit decode kernels (AVX2 + bit-exact scalar fallback)
// ============================================================================

/// 1D inverse transform kind for 8-bit AV1 §7.13 transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av1Tx1d {
    /// Inverse DCT (`log2` in `2..=6`).
    Dct,
    /// Inverse ADST (`log2` in `2..=4`).
    Adst,
    /// Inverse identity transform (`log2` in `2..=5`).
    Idtx,
}

/// Parameters for [`av1_inv_tx_2d_add_u8`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1InvTxParams {
    /// `log2(width)` in `2..=6`.
    pub log2_w: u8,
    /// `log2(height)` in `2..=6`.
    pub log2_h: u8,
    /// Horizontal (row) 1D inverse transform kind.
    pub row_kind: Av1Tx1d,
    /// Vertical (column) 1D inverse transform kind.
    pub col_kind: Av1Tx1d,
    /// Flip reconstructed residuals vertically (`FLIPADST` column).
    pub flip_ud: bool,
    /// Flip reconstructed residuals horizontally (`FLIPADST` row).
    pub flip_lr: bool,
    /// AV1 `Transform_Row_Shift` (`0`, `1`, or `2`).
    pub row_shift: u8,
    /// One past the highest non-zero coefficient row (`0..=min(32, h)`).
    pub max_nz_row: u8,
    /// One past the highest non-zero coefficient column (`0..=min(32, w)`).
    pub max_nz_col: u8,
}

/// Matrix and range coefficients for bit-exact 8-bit AV1 Y'CbCr → RGB conversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Av1Yuv8Params {
    /// Luma offset (`0.0` full range, `16.0` limited range).
    pub y_off: f32,
    /// Luma scale (`1.0 / 255.0` or `1.0 / 219.0`).
    pub y_scale: f32,
    /// Chroma midpoint (`128.0`).
    pub c_mid: f32,
    /// Chroma scale (`1.0 / 255.0` or `1.0 / 224.0`).
    pub c_scale: f32,
    /// `2.0 * (1.0 - kr)`.
    pub k_rcr: f32,
    /// `2.0 * (1.0 - kb)`.
    pub k_bcb: f32,
    /// `2.0 * kb * (1.0 - kb) / kg`.
    pub k_gcb: f32,
    /// `2.0 * kr * (1.0 - kr) / kg`.
    pub k_gcr: f32,
}

/// Parameters for 8-bit AV1 §7.14 deblocking loop-filter edge kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1LpfParams {
    /// Interior difference limit.
    pub limit: u8,
    /// Boundary difference limit.
    pub blimit: u8,
    /// High-edge-variance threshold.
    pub thresh: u8,
    /// Effective filter length: `4`, `6` (chroma wide), `8`, or `16`.
    pub filter_len: u8,
}

/// Parameters for [`av1_cdef_filter_interior_u8`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1CdefParams {
    /// Block width (`4` or `8`).
    pub w: u8,
    /// Block height (`4` or `8`).
    pub h: u8,
    /// Primary filter strength (`0..=255`).
    pub pri_str: u8,
    /// Secondary filter strength (`0..=255`).
    pub sec_str: u8,
    /// Primary damping shift (`max(0, damping - floor_log2(pri_str))`).
    pub pri_adj: u8,
    /// Secondary damping shift (`max(0, damping - floor_log2(sec_str))`).
    pub sec_adj: u8,
    /// Primary tap weights (`CDEF_PRI_TAPS[tap_set]`).
    pub pri_taps: [i8; 2],
    /// Secondary tap weights (`CDEF_SEC_TAPS[tap_set]`).
    pub sec_taps: [i8; 2],
    /// Primary `(dy, dx)` offsets with `|dy|, |dx| <= 2`.
    pub pri_offs: [(i8, i8); 2],
    /// Secondary `(dy, dx)` offsets (`[k][0..2]`) with `|dy|, |dx| <= 2`.
    pub sec_offs: [[(i8, i8); 2]; 2],
}

/// Smooth intra-prediction variant for [`av1_intra_smooth_u8`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av1SmoothMode {
    /// `SMOOTH_PRED` (both horizontal and vertical weights).
    Both,
    /// `SMOOTH_V_PRED` (vertical weights only).
    Vert,
    /// `SMOOTH_H_PRED` (horizontal weights only).
    Horiz,
}

/// Returns `true` when runtime-detected hardware SIMD (AVX2 on `x86_64`, or NEON on `aarch64`)
/// is available for the full 8-bit AV1 decode kernel set.
#[inline]
#[must_use]
pub fn has_hw_av1() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// Add a constant signed residual `dc` (saturated to `0..=255`) to a `w × h` 8-bit block
/// in `dst` (`stride` bytes per row). No-op if `w == 0`, `h == 0`, `dc == 0`, or bounds
/// are insufficient.
#[inline]
pub fn av1_add_dc_u8(dst: &mut [u8], stride: usize, w: usize, h: usize, dc: i16) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::av1_add_dc_u8_avx2(dst, stride, w, h, dc) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_add_dc_u8(dst, stride, w, h, dc) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_add_dc_u8(dst, stride, w, h, dc);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::av1_add_dc_u8(dst, stride, w, h, dc);
    }
}

/// Run an 8-bit AV1 §7.13 2D inverse transform on row-major dequantized (and already
/// rectangular-scaled) `i16` coefficients (`max_nz_row × min(32, w)`) and add the
/// rounded residuals `(v + 8) >> 4` (clamped to `0..=255`) into `dst`.
///
/// No-op on invalid transform parameters or insufficient slice bounds.
#[inline]
pub fn av1_inv_tx_2d_add_u8(
    coeffs: &[i16],
    scratch: &mut [i16; 4096],
    dst: &mut [u8],
    stride: usize,
    p: Av1InvTxParams,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_inv_tx_2d_add_u8_avx2(coeffs, scratch, dst, stride, p)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_inv_tx_2d_add_u8(coeffs, scratch, dst, stride, p) };
            return;
        }
    }
    scalar::av1_inv_tx_2d_add_u8(coeffs, scratch, dst, stride, p);
}

/// Same as [`av1_inv_tx_2d_add_u8`], except each destination pixel starts from
/// the constant prediction `dc_pred` instead of its prior value in `dst`.
///
/// No-op on invalid transform parameters or insufficient slice bounds.
#[inline]
pub fn av1_inv_tx_2d_dc_u8(
    coeffs: &[i16],
    scratch: &mut [i16; 4096],
    dst: &mut [u8],
    stride: usize,
    p: Av1InvTxParams,
    dc_pred: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_inv_tx_2d_dc_u8_avx2(
                    coeffs, scratch, dst, stride, p, dc_pred,
                )
            };
            return;
        }
    }
    let Some((w, h, _, _, _)) = scalar::av1_tx_valid(coeffs.len(), dst.len(), stride, p) else {
        return;
    };
    for r in 0..h {
        dst[r * stride..r * stride + w].fill(dc_pred);
    }
    av1_inv_tx_2d_add_u8(coeffs, scratch, dst, stride, p);
}

/// Convert one row of 8-bit planar Y'CbCr to interleaved `RGB8` using exact non-FMA
/// IEEE-754 `f32` arithmetic matching `(v.clamp(0.0, 1.0) * 255.0).round() as u8`.
///
/// When `sx1` is `true`, chroma is horizontally subsampled 2:1 (`u[x >> 1]`, `v[x >> 1]`).
#[inline]
pub fn av1_yuv8_to_rgb_row(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    out: &mut [[u8; 3]],
    sx1: bool,
    p: &Av1Yuv8Params,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::av1_yuv8_to_rgb_row_avx2(y, u, v, out, sx1, p) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_yuv8_to_rgb_row(y, u, v, out, sx1, p) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_yuv8_to_rgb_row(y, u, v, out, sx1, p);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::av1_yuv8_to_rgb_row(y, u, v, out, sx1, p);
    }
}

/// Apply the 8-bit AV1 §7.14 deblocking loop filter along `count` contiguous pixels of a
/// horizontal edge (`q0` at `base + k`, `step = stride`). No-op on invalid `filter_len`
/// or insufficient slice bounds.
#[inline]
pub fn av1_lpf_h_edge_u8(
    plane: &mut [u8],
    base: usize,
    stride: usize,
    count: usize,
    p: Av1LpfParams,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::av1_lpf_h_edge_u8_avx2(plane, base, stride, count, p) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_lpf_h_edge_u8(plane, base, stride, count, p) };
            return;
        }
    }
    scalar::av1_lpf_h_edge_u8(plane, base, stride, count, p);
}

/// Apply the 8-bit AV1 §7.14 deblocking loop filter along `count` contiguous rows of a
/// vertical edge (`q0` at `base + k * stride`, `step = 1`). No-op on invalid `filter_len`
/// or insufficient slice bounds.
#[inline]
pub fn av1_lpf_v_edge_u8(
    plane: &mut [u8],
    base: usize,
    stride: usize,
    count: usize,
    p: Av1LpfParams,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::av1_lpf_v_edge_u8_avx2(plane, base, stride, count, p) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_lpf_v_edge_u8(plane, base, stride, count, p) };
            return;
        }
    }
    scalar::av1_lpf_v_edge_u8(plane, base, stride, count, p);
}

/// Apply the 8-bit AV1 §7.15 CDEF filter to an interior `w × h` block (`w, h` in `{4, 8}`)
/// whose 2-pixel border on all four sides lies within `src`. No-op on invalid parameters
/// or insufficient slice bounds.
#[inline]
pub fn av1_cdef_filter_interior_u8(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    base: usize,
    p: &Av1CdefParams,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_cdef_filter_interior_u8_avx2(src, dst, stride, base, p)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_cdef_filter_interior_u8(src, dst, stride, base, p) };
            return;
        }
    }
    scalar::av1_cdef_filter_interior_u8(src, dst, stride, base, p);
}

/// Compute 8-bit AV1 §7.11.2.6 smooth intra prediction (`above.len() × left.len()`) into
/// `dst`. No-op on empty slices, mismatched weight lengths, or insufficient `dst` bounds.
#[inline]
pub fn av1_intra_smooth_u8(
    dst: &mut [u8],
    stride: usize,
    above: &[u8],
    left: &[u8],
    wx: &[u8],
    wy: &[u8],
    mode: Av1SmoothMode,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_intra_smooth_u8_avx2(
                    dst, stride, above, left, wx, wy, mode,
                )
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_intra_smooth_u8(dst, stride, above, left, wx, wy, mode) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_intra_smooth_u8(dst, stride, above, left, wx, wy, mode);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::av1_intra_smooth_u8(dst, stride, above, left, wx, wy, mode);
    }
}

/// Compute 8-bit AV1 §7.11.2.2 Paeth intra prediction (`above.len() × left.len()`) into
/// `dst`. No-op on empty slices or insufficient `dst` bounds.
#[inline]
pub fn av1_intra_paeth_u8(dst: &mut [u8], stride: usize, above: &[u8], left: &[u8], tl: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::av1_intra_paeth_u8_avx2(dst, stride, above, left, tl) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_intra_paeth_u8(dst, stride, above, left, tl) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_intra_paeth_u8(dst, stride, above, left, tl);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::av1_intra_paeth_u8(dst, stride, above, left, tl);
    }
}

/// Evaluate one 4-symbol AV1 §8.2.6 CDF lookup (`[c0, c1, c2, c3, count]`) against the
/// low 16 bits of `range` and `val`, returning `(sym, prev, cur)`, and adapt `cdf[0..3]`
/// and `cdf[4]` when `UPDATE` is `true` (leaving `cdf[3]` untouched).
///
/// Uses compile-time baseline SSE2 on `x86_64` (`#[cfg(target_feature = "sse2")]`) so the
/// caller can inline the 4-lane arithmetic without a cross-target-feature call; performs
/// no bitstream reading or allocation.
#[inline(always)]
pub fn av1_cdf4_step<const UPDATE: bool>(
    cdf: &mut [u16; 5],
    range: u32,
    val: u32,
) -> (usize, u32, u32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        x86_64::codec_kernels::av1_cdf4_step_sse2::<UPDATE>(cdf, range, val)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::av1_cdf4_step::<UPDATE>(cdf, range, val) };
        }
        scalar::av1_cdf4_step::<UPDATE>(cdf, range, val)
    }
}

/// Evaluate one AV1 §8.2.6 `N`-symbol CDF lookup (`cdf.len() == N + 1`, `N >= 2`) and
/// optional in-place adaptation, returning `(sym, prev, cur)`.
///
/// Returns `(0, range & 0xFFFF, 0)` without modifying `cdf` when `cdf.len() < 3`.
/// Uses compile-time baseline SSE2 on `x86_64` (`#[cfg(target_feature = "sse2")]`) for
/// `5..=17`-symbol CDFs with `range & 0x8000 != 0` and falls back to
/// [`scalar::av1_cdf_step`] otherwise; performs no bitstream reading or allocation.
#[inline]
pub fn av1_cdf_step(cdf: &mut [u16], range: u32, val: u32, update: bool) -> (usize, u32, u32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        if cdf.len() >= 11 && has_x86_avx2_bmi_lzcnt() {
            // SAFETY: AVX2, BMI1, and BMI2 runtime availability checked immediately above.
            return unsafe { x86_64::codec_kernels::av1_cdf_step_avx2(cdf, range, val, update) };
        }
        x86_64::codec_kernels::av1_cdf_step_sse2(cdf, range, val, update)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::av1_cdf_step(cdf, range, val, update) };
        }
        scalar::av1_cdf_step(cdf, range, val, update)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_x86_avx2_bmi_lzcnt() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let ok = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt");
        CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
        ok
    }
    let v = CACHED.load(Ordering::Relaxed);
    if v != 0 { v == 2 } else { init() }
}

/// Snapshot of an AV1 §8.2 64-bit inverted-window range decoder (`dif >> 48` holds
/// the 16-bit `SymbolValue`, `range in 32768..=65535`, `cnt in 0..=48`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Av1MsacState {
    /// 64-bit inverted bit window (`dif >> 48` is `SymbolValue`).
    pub dif: u64,
    /// Current range in `32768..=65535`.
    pub range: u32,
    /// Buffered inverted bits below bit 48 (`0..=48` on entry/exit).
    pub cnt: i32,
    /// Next byte offset to read from the tile payload slice.
    pub byte_pos: usize,
    /// Synthetic 1-padding bits consumed past the end of the tile payload.
    pub eof_bits: i64,
}

/// Mutable CDF tables and DC-sign neighbor context slices for [`av1_decode_coeffs_2d`].
pub struct Av1Coeffs2dCdfs<'a> {
    /// `eob_pt` CDF slice for this transform size (`len in 3..=12`).
    pub eob_pt: &'a mut [u16],
    /// `eob_extra` 2-symbol CDFs indexed by `eob_pt - 3` (`0..=8`).
    pub eob_extra: &'a mut [[u16; 3]; 9],
    /// 3-symbol `coeff_base_eob` CDFs indexed by `0..=3`.
    pub eob_base: &'a mut [[u16; 4]; 4],
    /// Packed 4-symbol `coeff_base` CDFs (`f0 | f1<<20 | f2<<40 | count<<58`).
    pub base: &'a mut [u64; 42],
    /// Packed 4-symbol `coeff_br` CDFs (same 20-bit-lane layout as `base`).
    pub br: &'a mut [u64; 21],
    /// 2-symbol `dc_sign` CDFs indexed by `0` (zero), `1` (neg), `2` (pos).
    pub dc_sign: &'a mut [[u16; 3]; 3],
    /// Above packed 4×4 context bytes (`(b as i8) >> 6` is the DC sign tag).
    pub above_ctx: &'a [u8],
    /// Left packed 4×4 context bytes (`(b as i8) >> 6` is the DC sign tag).
    pub left_ctx: &'a [u8],
}

/// Caller-owned scratch and output buffers for [`av1_decode_coeffs_2d`].
pub struct Av1Coeffs2dBufs<'a> {
    /// Padded `36 × 64` level grid, all-zero on entry and restored to all-zero on exit.
    pub levels: &'a mut [u8; 36 * 64],
    /// Scratch recording packed `(pos | lp<<10 | level<<24)` for the `ac_cnt` AC entries.
    pub nz: &'a mut [u32; 1024],
    /// Pre-zeroed dequantized `i16` coefficient output buffer (8-bit, no qmatrix).
    pub coeffs16: &'a mut [i16; 1024],
}

/// Quantization and adaptation parameters for [`av1_decode_coeffs_2d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1Coeffs2dParams {
    /// DC quantizer step (`0..=2048`).
    pub dc_q: u16,
    /// AC quantizer step (`0..=2048`).
    pub ac_q: u16,
    /// Transform dequantization right shift (`0..=31`).
    pub dq_shift: u8,
    /// Apply AV1 rectangular `round2(dq * 2896, 12)` scaling.
    pub rect_scale: bool,
    /// Adapt CDF tables in place.
    pub update_cdf: bool,
    /// `true` when `scan` has `row < 16` and is in monotonic anti-diagonal order
    /// (`d = row + col` advancing by `0` or `1`) with bit 30 set on `scan[i]` iff
    /// `d(i + 1) == d(i) + 1`, enabling register-only diagonal SWAR context tracking
    /// without touching `bufs.levels`.
    pub diag_h16: bool,
}

/// Summary returned by [`av1_decode_coeffs_2d`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Av1Coeffs2dOut {
    /// Number of non-zero AC entries recorded in `bufs.nz[..ac_cnt]`.
    pub ac_cnt: u16,
    /// Whether the `c == 0` (DC) coefficient was non-zero.
    pub has_dc: bool,
    /// `1 + max(row)` over non-zero coefficients (`1..=32`).
    pub max_nz_row: u8,
    /// `1 + max(col)` over non-zero coefficients (`1..=32`).
    pub max_nz_col: u8,
    /// Packed `cul_level.min(63) | dc_sign_bits` (`0x00`, `0x40`, or `0xC0`).
    pub ctx_byte: u8,
}

/// Decode `eob`, coefficients, signs, and dequantized `i16` values for one 8-bit
/// non-lossless, non-qmatrix AV1 `TX_CLASS_2D` transform block (`scan.len() == area`
/// in `1..=1024`), clearing all touched entries of `bufs.levels` before returning.
///
/// Each `scan` entry packs `pos` (`0..10`), `lp = (row << 6) | col` (`10..21`),
/// `base_off` (`21..26`), `br_base` (`26..30`, bit 29 set for `14` else `7`), and
/// optional anti-diagonal boundary flag (bit 30, used when `p.diag_h16` is `true`).
/// Returns `None` on invalid parameters, `eob > scan.len()`, or when an Exp-Golomb
/// length reaches `20` (after clearing all `levels` and `coeffs16` entries written
/// during the call).
#[inline(always)]
pub fn av1_decode_coeffs_2d(
    msac: &mut Av1MsacState,
    data: &[u8],
    cdfs: Av1Coeffs2dCdfs<'_>,
    bufs: Av1Coeffs2dBufs<'_>,
    scan: &[u32],
    p: Av1Coeffs2dParams,
) -> Option<Av1Coeffs2dOut> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_x86_avx2_bmi_lzcnt() {
            if p.update_cdf && p.diag_h16 {
                // SAFETY: AVX2, BMI1, BMI2, and LZCNT availability checked immediately above.
                return unsafe {
                    x86_64::codec_kernels::av1_decode_coeffs_2d_avx2_diag_u(
                        msac, data, cdfs, bufs, scan, p,
                    )
                };
            }
            // SAFETY: AVX2, BMI1, BMI2, and LZCNT availability checked immediately above.
            return unsafe {
                x86_64::codec_kernels::av1_decode_coeffs_2d_avx2(msac, data, cdfs, bufs, scan, p)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::av1_decode_coeffs_2d(msac, data, cdfs, bufs, scan, p) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_decode_coeffs_2d(msac, data, cdfs, bufs, scan, p)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        scalar::av1_decode_coeffs_2d(msac, data, cdfs, bufs, scan, p)
    }
}

/// Mutable CDF bundle for [`av1_decode_txb_sq_u8`] (`8×8` or `16×16` `DCT_DCT`).
pub struct Av1TxbSqCdfs<'a> {
    /// `txb_skip` 2-symbol CDFs for this `tx_sz_ctx` (used when `read_skip` is `true`).
    pub txb_skip: &'a mut [[u16; 3]; 13],
    /// `eob_pt` CDF (`len == 8` for `8×8`, `len == 10` for `16×16`).
    pub eob_pt: &'a mut [u16],
    /// `eob_extra` 2-symbol CDFs indexed by `eob_pt - 3` (`0..=8`).
    pub eob_extra: &'a mut [[u16; 3]; 9],
    /// 3-symbol `coeff_base_eob` CDFs indexed by `0..=3`.
    pub eob_base: &'a mut [[u16; 4]; 4],
    /// Packed 4-symbol `coeff_base` CDFs (`f0 | f1<<20 | f2<<40 | count<<58`).
    pub base: &'a mut [u64; 42],
    /// Packed 4-symbol `coeff_br` CDFs (same 20-bit-lane layout as `base`).
    pub br: &'a mut [u64; 21],
    /// 2-symbol `dc_sign` CDFs indexed by `0` (zero), `1` (neg), `2` (pos).
    pub dc_sign: &'a mut [[u16; 3]; 3],
}

/// Parameters for [`av1_decode_txb_sq_u8`].
#[derive(Clone, Copy, Debug)]
pub struct Av1TxbSqParams {
    /// Transform log2 size: `3` (`8×8`, `row_shift = 1`) or `4` (`16×16`, `row_shift = 2`).
    pub log2: u8,
    /// When `true`, read `txb_skip[7 + (above != 0) + (left != 0)]` before each plane.
    pub read_skip: bool,
    /// When `true`, compute interior `DC_PRED` from `plane[off - stride..]` and `plane[off - 1 + r*stride]`.
    pub fast_dc: bool,
    /// Whether to adapt CDFs in place.
    pub update_cdf: bool,
    /// DC dequantizers (`<= 2048`) for plane 0 and optional paired plane 1.
    pub dc_q: [u16; 2],
    /// AC dequantizers (`<= 2048`) for plane 0 and optional paired plane 1.
    pub ac_q: [u16; 2],
    /// Little-endian packed `above_level` bytes (low 2 bytes for `8×8`, 4 bytes for `16×16`).
    pub above: [u32; 2],
    /// Little-endian packed `left_level` bytes (low 2 bytes for `8×8`, 4 bytes for `16×16`).
    pub left: [u32; 2],
    /// Row stride of `plane` in bytes.
    pub stride: usize,
    /// Byte offset `y * stride + x` of plane 0 inside `plane`.
    pub off: usize,
    /// When non-zero, also decode a second plane (e.g. V paired with U) at `off + pair_off`.
    pub pair_off: usize,
}

/// Fused 8-bit full-block `8×8` or `16×16` `DCT_DCT` decode + optional interior
/// `DC_PRED` + 2D inverse DCT + `coeffs16` clear (for 1 plane, or 2 paired planes
/// at `off` and `off + pair_off` sharing the same CDFs, such as row-interleaved U+V).
///
/// Requires `coeffs16[..n * n]` to be zeroed on entry (and leaves it zeroed on exit),
/// and `scan` to be the anti-diagonal packed 2D scan of length `n * n` (`64` or `256`)
/// with `scan[0] & 0x3FF == 0` and bit 30 marking anti-diagonal boundaries.
/// Returns `Some((ctx0, ctx1))` (`ctx1 == 0` when `pair_off == 0`), or `None` on
/// invalid parameters or Exp-Golomb length `>= 20`.
#[inline(always)]
pub fn av1_decode_txb_sq_u8(
    msac: &mut Av1MsacState,
    data: &[u8],
    cdfs: Av1TxbSqCdfs<'_>,
    scratch: (&mut [u32; 1024], &mut [i16; 1024]),
    plane: &mut [u8],
    scan: &[u32],
    p: Av1TxbSqParams,
) -> Option<(u8, u8)> {
    #[cfg(target_arch = "x86_64")]
    {
        if p.update_cdf && has_x86_avx2_bmi_lzcnt() {
            // SAFETY: AVX2, BMI1, BMI2, and LZCNT availability checked immediately above.
            return unsafe {
                x86_64::codec_kernels::av1_decode_txb_sq_u8_avx2(
                    msac, data, cdfs, scratch, plane, scan, p,
                )
            };
        }
    }
    scalar::av1_decode_txb_sq_u8_dispatch(msac, data, cdfs, scratch, plane, scan, p)
}

/// Snapshot of a left-aligned MSB-first CRX adaptive Golomb-Rice / JPEG-LS RLE bitstream state.
///
/// On entry and exit of [`crx_decode_ll_row`], [`crx_decode_ll_row_pair`], and
/// [`crx_decode_hp_row`], the top `bits_left` bits of `buf` are valid and the remaining
/// `64 - bits_left` low bits are zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrxBitState {
    /// Next unread byte offset in the subband payload slice.
    pub pos: usize,
    /// Left-aligned MSB-first 64-bit buffer (`64 - bits_left` low bits zero on entry/exit).
    pub buf: u64,
    /// Number of valid bits currently buffered in `buf` (`0..=64`).
    pub bits_left: u32,
    /// Adaptive Golomb-Rice parameter (`0..=15`).
    pub k: u32,
    /// Previous unsigned zigzag-coded residual (used by LL subbands).
    pub u: u32,
    /// JPEG-LS run-length exponent index (`0..=31`).
    pub sp: u32,
}

/// One independent CRX LL row stream passed to [`crx_decode_ll_row_pair`].
pub struct CrxLlRowStream<'a> {
    /// Subband bitstream bytes.
    pub src: &'a [u8],
    /// Mutable bitstream and adaptive Golomb-Rice state.
    pub state: &'a mut CrxBitState,
    /// Previous decoded row (empty for row 0, otherwise length `>= out.len()`).
    pub prev: &'a [i32],
    /// Output row buffer receiving decoded `i32` samples.
    pub out: &'a mut [i32],
}

/// 1D inverse LeGall 5/3 lifting transform with optional left `h[-1]` (`has_left`) and right
/// `(l, h)` overlap samples, saturating identically to `i64` arithmetic clamped to `i32`.
///
/// Does nothing when `out` is empty or `l.len() < out.len().div_ceil(2)`.
#[inline]
pub fn crx_inv53_h_i32(l: &[i32], h: &[i32], has_left: bool, out: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::raw_kernels::crx_inv53_h_i32_avx2(l, h, has_left, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::crx_inv53_h_i32(l, h, has_left, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::crx_inv53_h_i32(l, h, has_left, out);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::crx_inv53_h_i32(l, h, has_left, out);
}

/// Vertical even-row inverse LeGall 5/3 update:
/// `dst[x] = clamp_i32(lo[x] - ((hp[x] + hc[x] + 2) >> 2))` over the minimum shared length.
#[inline]
pub fn crx_inv53_v_even_i32(lo: &[i32], hp: &[i32], hc: &[i32], dst: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::raw_kernels::crx_inv53_v_even_i32_avx2(lo, hp, hc, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::crx_inv53_v_even_i32(lo, hp, hc, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::crx_inv53_v_even_i32(lo, hp, hc, dst);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::crx_inv53_v_even_i32(lo, hp, hc, dst);
}

/// Vertical odd-row inverse LeGall 5/3 predict:
/// `dst[x] = clamp_i32(hi[x] + ((e0[x] + e1[x]) >> 1))` over the minimum shared length.
#[inline]
pub fn crx_inv53_v_odd_i32(hi: &[i32], e0: &[i32], e1: &[i32], dst: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::raw_kernels::crx_inv53_v_odd_i32_avx2(hi, e0, e1, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::crx_inv53_v_odd_i32(hi, e0, e1, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::crx_inv53_v_odd_i32(hi, e0, e1, dst);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::crx_inv53_v_odd_i32(hi, e0, e1, dst);
}

/// In-place saturating uniform dequantization `row[x] = row[x].saturating_mul(step)`.
#[inline]
pub fn crx_dequant_row_i32(row: &mut [i32], step: i32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::raw_kernels::crx_dequant_row_i32_avx2(row, step) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::crx_dequant_row_i32(row, step) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::crx_dequant_row_i32(row, step);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::crx_dequant_row_i32(row, step);
}

/// In-place saturating per-block QP dequantization:
/// `row[x] = row[x].saturating_mul(steps[(x >> x_shift).min(steps.len() - 1)])`.
///
/// Does nothing when `steps` is empty; `x_shift` is clamped to `0..=31`.
#[inline]
pub fn crx_dequant_qp_row_i32(row: &mut [i32], steps: &[i32], x_shift: u32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::raw_kernels::crx_dequant_qp_row_i32_avx2(row, steps, x_shift) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::crx_dequant_qp_row_i32(row, steps, x_shift) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::crx_dequant_qp_row_i32(row, steps, x_shift);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::crx_dequant_qp_row_i32(row, steps, x_shift);
}

/// Clamp `src[..n]` into `0..=max_val` and store as `u16` in `dst[..n]`
/// (`n = src.len().min(dst.len())`). Returns `true` iff every element of `src[..n]` was
/// already within `0..=i32::from(max_val)`.
#[inline]
pub fn crx_clamp_i32_to_u16(src: &[i32], dst: &mut [u16], max_val: u16) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::raw_kernels::crx_clamp_i32_to_u16_avx2(src, dst, max_val) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::crx_clamp_i32_to_u16(src, dst, max_val) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::crx_clamp_i32_to_u16(src, dst, max_val)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::crx_clamp_i32_to_u16(src, dst, max_val)
}

/// Decode one CRX LL subband row (`esc = 41`, `esc_bits = 21`, JPEG-LS RLE + 2D MED + adaptive
/// Golomb-Rice). Pass an empty `prev` slice for row 0 (seeded with `init`). Returns `false` on
/// invalid state/lengths, truncation, zero-run `> 41`, or run-length overflow past `out.len()`.
#[inline]
pub fn crx_decode_ll_row(
    src: &[u8],
    st: &mut CrxBitState,
    prev: &[i32],
    out: &mut [i32],
    init: i32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if has_x86_avx2_bmi_lzcnt() {
            // SAFETY: AVX2, BMI1, BMI2, and LZCNT availability checked immediately above.
            return unsafe {
                x86_64::raw_kernels::crx_decode_ll_row_bmi2(src, st, prev, out, init)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::crx_decode_ll_row(src, st, prev, out, init) };
        }
    }
    scalar::crx_decode_ll_row(src, st, prev, out, init)
}

/// Decode two independent CRX LL subband rows (using 2-way lockstep ILP when both have equal
/// width and a non-empty previous row). Returns `true` iff both rows decode cleanly.
#[inline]
pub fn crx_decode_ll_row_pair(a: CrxLlRowStream<'_>, b: CrxLlRowStream<'_>, init: i32) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if has_x86_avx2_bmi_lzcnt() {
            // SAFETY: AVX2, BMI1, BMI2, and LZCNT availability checked immediately above.
            return unsafe { x86_64::raw_kernels::crx_decode_ll_row_pair_bmi2(a, b, init) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::crx_decode_ll_row_pair(a, b, init) };
        }
    }
    scalar::crx_decode_ll_row_pair(a, b, init)
}

/// Decode one CRX high-pass (HL/LH/HH) subband row (`esc = 41`, `esc_bits = 21`, JPEG-LS RLE +
/// adaptive Golomb-Rice). Each byte of `ctx_prev`/`ctx_cur` packs `(k & 0x0F)` in the low nibble
/// and `0x80` when the corresponding un-dequantized coefficient is non-zero (`0` on zero runs).
#[inline]
pub fn crx_decode_hp_row(
    src: &[u8],
    st: &mut CrxBitState,
    ctx_prev: &[u8],
    ctx_cur: &mut [u8],
    out: &mut [i32],
    has_prev: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if has_x86_avx2_bmi_lzcnt() {
            // SAFETY: AVX2, BMI1, BMI2, and LZCNT availability checked immediately above.
            return unsafe {
                x86_64::raw_kernels::crx_decode_hp_row_bmi2(
                    src, st, ctx_prev, ctx_cur, out, has_prev,
                )
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe {
                aarch64::crx_decode_hp_row(src, st, ctx_prev, ctx_cur, out, has_prev)
            };
        }
    }
    scalar::crx_decode_hp_row(src, st, ctx_prev, ctx_cur, out, has_prev)
}

/// Unpack `n = (src.len() / 16).min(dst.len() / 9)` contiguous 16-byte little-endian packets,
/// each holding 9 LSB-packed 14-bit unsigned samples (`((w >> (14 * i)) & 0x3FFF) as u16`,
/// Panasonic RW2 V5-14/V7 layout), returning the number of packets unpacked.
#[inline]
pub fn rw2_unpack_lsb14_9_u16(src: &[u8], dst: &mut [u16]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::raw_kernels::rw2_unpack_lsb14_9_u16_avx2(src, dst) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::rw2_unpack_lsb14_9_u16(src, dst) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::rw2_unpack_lsb14_9_u16(src, dst)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::rw2_unpack_lsb14_9_u16(src, dst)
}

/// Compute Bayer RCD Pass-1 vertical/horizontal directional discrimination (`vh_dir`)
/// for `min(out.len(), min_row_len - 4)` interior pixels centered at `rows[2][i + 2]`,
/// where `rows = [y - 2, y - 1, y, y + 1, y + 2]`.
///
/// Uses separate `f64` multiply, add, subtract, and divide in exact operand order for
/// bit-exact parity with [`scalar::bayer_rcd_vh_dir_row_f32`].
#[inline]
pub fn bayer_rcd_vh_dir_row_f32(rows: [&[f32]; 5], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::demosaic_kernels::bayer_rcd_vh_dir_row_f32(rows, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::demosaic_kernels::bayer_rcd_vh_dir_row_f32(rows, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::demosaic_kernels::bayer_rcd_vh_dir_row_f32(rows, out);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::bayer_rcd_vh_dir_row_f32(rows, out);
}

/// Compute Bayer RCD Pass-2 ratio-corrected green estimates for same-parity R/B sites
/// at stride `2`, centered at `rows[3][2 * i + 3]` and `vh_rows[1][2 * i + 1]`.
///
/// Uses separate `f64` multiply, add, subtract, and divide in exact operand order for
/// bit-exact parity with [`scalar::bayer_rcd_green_row_f32`].
#[inline]
pub fn bayer_rcd_green_row_f32(rows: [&[f32]; 7], vh_rows: [&[f32]; 3], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::demosaic_kernels::bayer_rcd_green_row_f32(rows, vh_rows, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::demosaic_kernels::bayer_rcd_green_row_f32(rows, vh_rows, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::demosaic_kernels::bayer_rcd_green_row_f32(rows, vh_rows, out);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::bayer_rcd_green_row_f32(rows, vh_rows, out);
}

/// Compute Bayer AMaZE Pass-1 gradient-weighted one-sided Hamilton-Adams directional
/// `G - C` color differences (`cd_h`, `cd_v`) and gradients (`dh`, `dv`) centered at
/// `rows[3][i + 3]`, where `first_is_chroma` indicates whether `i = 0` is an R/B site.
///
/// Uses separate `f32` multiply, add, subtract, and divide in exact operand order for
/// bit-exact parity with [`scalar::bayer_amaze_hv_row_f32`].
#[inline]
pub fn bayer_amaze_hv_row_f32(
    rows: [&[f32]; 7],
    first_is_chroma: bool,
    cd_h: &mut [f32],
    cd_v: &mut [f32],
    dh: &mut [f32],
    dv: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::demosaic_kernels::bayer_amaze_hv_row_f32(
                    rows,
                    first_is_chroma,
                    cd_h,
                    cd_v,
                    dh,
                    dv,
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
                aarch64::demosaic_kernels::bayer_amaze_hv_row_f32(
                    rows,
                    first_is_chroma,
                    cd_h,
                    cd_v,
                    dh,
                    dv,
                )
            };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::demosaic_kernels::bayer_amaze_hv_row_f32(rows, first_is_chroma, cd_h, cd_v, dh, dv);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::bayer_amaze_hv_row_f32(rows, first_is_chroma, cd_h, cd_v, dh, dv);
}

/// Compute Bayer AMaZE Pass-2a 5-tap binomial-smoothed directional color differences
/// (`mu_h`, `mu_v`) and local L1 color-difference variations (`eh`, `ev`) centered at
/// `cd_h_row[i + 2]` and `cd_v_rows[2][i]`.
///
/// Uses separate `f32` multiply, add, and subtract in exact operand order for
/// bit-exact parity with [`scalar::bayer_amaze_var_row_f32`].
#[inline]
pub fn bayer_amaze_var_row_f32(
    cd_h_row: &[f32],
    cd_v_rows: [&[f32]; 5],
    eh: &mut [f32],
    ev: &mut [f32],
    mu_h: &mut [f32],
    mu_v: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::demosaic_kernels::bayer_amaze_var_row_f32(
                    cd_h_row, cd_v_rows, eh, ev, mu_h, mu_v,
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
                aarch64::demosaic_kernels::bayer_amaze_var_row_f32(
                    cd_h_row, cd_v_rows, eh, ev, mu_h, mu_v,
                )
            };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::demosaic_kernels::bayer_amaze_var_row_f32(cd_h_row, cd_v_rows, eh, ev, mu_h, mu_v);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::bayer_amaze_var_row_f32(cd_h_row, cd_v_rows, eh, ev, mu_h, mu_v);
}

/// Precomputed ISO/IEC 18181-1 §L.2 XYB-to-linear-RGB parameters for [`jxl_xyb_to_srgb_u8`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JxlXybParams {
    /// Cube roots of the three `OpsinInverseMatrix` biases.
    pub bias_cbrt: [f32; 3],
    /// Raw `OpsinInverseMatrix` biases added after cubing.
    pub opsin_biases: [f32; 3],
    /// Fused 3×3 inverse-opsin (plus optional gamut-conversion and `opsin_scale`) matrix.
    pub mat: [[f32; 3]; 3],
}

/// Parameters for one interior row of ISO/IEC 18181-1 §J.2 EPF in [`jxl_epf_row_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JxlEpfRowParams {
    /// Plane width in pixels.
    pub width: usize,
    /// Target row index within `src` (must satisfy `row_y >= margin`).
    pub row_y: usize,
    /// EPF pass selector: `0` (12-tap diamond + plus), `1` (4-tap cross + plus), else `2` (4-tap cross).
    pub pass_kind: u8,
    /// Pass-specific sigma multiplier (`epf_pass0_sigma_scale`, `1.0`, or `epf_pass2_sigma_scale`).
    pub sigma_scale: f32,
    /// SAD multiplier applied on 8×8 block boundary pixels (`(x & 7)` or `(y & 7)` in `{0, 7}`).
    pub border_sad_mul: f32,
    /// Per-channel `[X, Y, B]` SAD weights.
    pub channel_scale: [f32; 3],
}

/// In-place FMA-free 8×8 separable inverse DCT-II for JXL VarDCT (`x[n] = X[0] + sqrt(2) * sum
/// X[u] cos((n + 0.5) * u * pi / 8)`), column pass then row pass, matching
/// [`scalar::jxl_idct_8x8_f32`] bit-for-bit on all non-NaN lanes.
#[inline]
pub fn jxl_idct_8x8_f32(block: &mut [f32; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::jxl_kernels::jxl_idct_8x8_f32(block) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jxl_kernels::jxl_idct_8x8_f32(block) };
            return;
        }
    }
    scalar::jxl_idct_8x8_f32(block);
}

/// In-place FMA-free separable 2D inverse DCT-II for JXL VarDCT blocks with `rows, cols` in
/// `{8, 16, 32}`. No-op if `rows`/`cols` are outside `{8, 16, 32}` or `block.len() < rows * cols`.
#[inline]
pub fn jxl_idct_2d_f32(block: &mut [f32], rows: usize, cols: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::jxl_kernels::jxl_idct_2d_f32(block, rows, cols) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jxl_kernels::jxl_idct_2d_f32(block, rows, cols) };
            return;
        }
    }
    scalar::jxl_idct_2d_f32(block, rows, cols);
}

/// ISO/IEC 18181-1 §G.2.2 quantization-bias adjustment and dequantization over
/// `n = q.len().min(dq.len()).min(dst.len())` coefficients, writing `+0.0` for `q[i] == 0`.
#[inline]
pub fn jxl_dequant_block_f32(
    q: &[i32],
    dq: &[f32],
    dst: &mut [f32],
    bias1: f32,
    bias_num: f32,
    inv_q: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::jxl_kernels::jxl_dequant_block_f32(q, dq, dst, bias1, bias_num, inv_q)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::jxl_kernels::jxl_dequant_block_f32(q, dq, dst, bias1, bias_num, inv_q)
            };
            return;
        }
    }
    scalar::jxl_dequant_block_f32(q, dq, dst, bias1, bias_num, inv_q);
}

/// Apply JXL VarDCT HF chroma-from-luma (`dx += ytox * dy`, `db += ytob * dy`) over
/// `n = dy.len().min(dx.len()).min(db.len())` coefficients (FMA-free, skipping zero factors).
#[inline]
pub fn jxl_cfl_add_f32(dy: &[f32], dx: &mut [f32], db: &mut [f32], ytox: f32, ytob: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::jxl_kernels::jxl_cfl_add_f32(dy, dx, db, ytox, ytob) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jxl_kernels::jxl_cfl_add_f32(dy, dx, db, ytox, ytob) };
            return;
        }
    }
    scalar::jxl_cfl_add_f32(dy, dx, db, ytox, ytob);
}

/// Convert planar JXL XYB `f32` samples to interleaved 8-bit sRGB-transfer RGB using the
/// FMA-free degree-7 Remez sRGB OETF polynomial (`< 6e-7` max error), mapping `NaN` and `<= 0`
/// to `0` and `>= 1` to `255`, over `n = min(x.len(), y.len(), b.len(), out_rgb.len() / 3)`.
#[inline]
pub fn jxl_xyb_to_srgb_u8(
    x: &[f32],
    y: &[f32],
    b: &[f32],
    params: &JxlXybParams,
    out_rgb: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::jxl_kernels::jxl_xyb_to_srgb_u8(x, y, b, params, out_rgb) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jxl_kernels::jxl_xyb_to_srgb_u8(x, y, b, params, out_rgb) };
            return;
        }
    }
    scalar::jxl_xyb_to_srgb_u8(x, y, b, params, out_rgb);
}

/// Filter all fully-interior 8-pixel-aligned blocks (`bx in 1..bx_end` where
/// `bx * 8 + 8 + margin <= width`) of one interior row `params.row_y` for ISO/IEC 18181-1 §J.2
/// EPF, leaving border pixels (`0..8` and `bx_end * 8..width`) untouched for mirror-padded
/// handling. No-op when `src`/`dst` lack the required halo or `bx_end <= 1`.
#[inline]
pub fn jxl_epf_row_f32(
    src: [&[f32]; 3],
    dst: [&mut [f32]; 3],
    sigma_row: &[f32],
    params: &JxlEpfRowParams,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::jxl_kernels::jxl_epf_row_f32(src, dst, sigma_row, params) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jxl_kernels::jxl_epf_row_f32(src, dst, sigma_row, params) };
            return;
        }
    }
    scalar::jxl_epf_row_f32(src, dst, sigma_row, params);
}

/// Apply one mirror-padded 3×3 ISO/IEC 18181-1 §J.1 Gaborish deblocking row filter
/// (`(r0 * k0 + adj * k1) + diag * k2`) over `min(rm, r0, rp, dst)` elements.
///
/// FMA-free and bit-exact with [`scalar::jxl_gaborish_row_f32`].
#[inline]
pub fn jxl_gaborish_row_f32(
    rm: &[f32],
    r0: &[f32],
    rp: &[f32],
    k0: f32,
    k1: f32,
    k2: f32,
    dst: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::jxl_kernels::jxl_gaborish_row_f32(rm, r0, rp, k0, k1, k2, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jxl_kernels::jxl_gaborish_row_f32(rm, r0, rp, k0, k1, k2, dst) };
            return;
        }
    }
    scalar::jxl_gaborish_row_f32(rm, r0, rp, k0, k1, k2, dst);
}

/// Compute an 8×8 separable inverse DCT-II of `block`, replace non-finite outputs with `+0.0`,
/// and store the 8×8 result into `dst` at row stride `dst_stride`.
///
/// No-op when `dst_stride < 8` or `dst` cannot hold `7 * dst_stride + 8` elements.
/// FMA-free and bit-exact with [`scalar::jxl_idct_8x8_store_f32`].
#[inline]
pub fn jxl_idct_8x8_store_f32(block: &[f32; 64], dst: &mut [f32], dst_stride: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::jxl_kernels::jxl_idct_8x8_store_f32(block, dst, dst_stride) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::jxl_kernels::jxl_idct_8x8_store_f32(block, dst, dst_stride) };
            return;
        }
    }
    scalar::jxl_idct_8x8_store_f32(block, dst, dst_stride);
}

/// Copy a `dims = (width, height)` `f32` block from `src` (stride `src_stride`) into `dst`
/// (stride `dst_stride`), optionally transposing (`src[x * src_stride + y]`), replacing any
/// non-finite sample with `+0.0`.
///
/// No-op when either dimension is zero or either buffer/stride is out of bounds.
/// Bit-exact with [`scalar::jxl_sanitize_store_f32`].
#[inline]
pub fn jxl_sanitize_store_f32(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    dst_stride: usize,
    dims: (usize, usize),
    transposed: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::jxl_kernels::jxl_sanitize_store_f32(
                    src, src_stride, dst, dst_stride, dims, transposed,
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
                aarch64::jxl_kernels::jxl_sanitize_store_f32(
                    src, src_stride, dst, dst_stride, dims, transposed,
                )
            };
            return;
        }
    }
    scalar::jxl_sanitize_store_f32(src, src_stride, dst, dst_stride, dims, transposed);
}

// ============================================================================
// JPEG, WebP VP8, and PNG encode kernels (bit-exact scalar / AVX2 / NEON)
// ============================================================================

/// Precomputed, guaranteed-finite transposed AAN inverse quantization table for
/// [`jpeg_fdct_quant_8x8`], constructed from an ITU-T T.81 natural-order `8×8` quantization table.
///
/// Any zero entry in `qt` is clamped to `1` so every reciprocal is strictly finite and
/// `|dct * inv_q_t| <= 16_400` for all `i16` Q4 inputs (preventing `NaN`, `Inf`, and `i32`
/// conversion overflow by construction).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JpegQuantTable {
    pub(crate) inv_q_t: [f32; 64],
}

impl JpegQuantTable {
    /// Build a transposed AAN inverse quantization table for Q4 (`1/16` LSB) level-shifted `i16`
    /// blocks from a natural-order (`row * 8 + col`) 8-bit JPEG quantization table.
    pub fn from_qtable(qt: &[u8; 64]) -> Self {
        let mut inv_q_t = [0.0f32; 64];
        for u in 0..8 {
            for v in 0..8 {
                let q = f64::from(qt[v * 8 + u].max(1));
                inv_q_t[u * 8 + v] = (1.0
                    / (q * scalar::JPEG_AAN_SCALE[u] * scalar::JPEG_AAN_SCALE[v] * 128.0))
                    as f32;
            }
        }
        Self { inv_q_t }
    }
}

/// Precomputed integer reciprocal-multiply quantization parameters for [`vp8_quantize_4x4`].
///
/// Uses Q16 fixed-point reciprocals (`iq = ((1 << 16) + q / 2) / q.max(1)`) and deadzone rounding
/// biases (`bias_q16 = (bias_256.min(255) << 16) >> 8`), guaranteeing zero `u32` overflow for all
/// `i16` coefficients (`32_768 * 65_536 + 65_280 < u32::MAX`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp8QuantParams {
    pub(crate) dc_q: u16,
    pub(crate) ac_q: u16,
    pub(crate) dc_iq: u32,
    pub(crate) ac_iq: u32,
    pub(crate) dc_bias: u32,
    pub(crate) ac_bias: u32,
}

impl Vp8QuantParams {
    /// Construct quantization parameters from RFC 6386 DC/AC step sizes (clamped to `>= 1`) and
    /// fractional rounding biases in `0..=255` (units of `1/256` of a quantization step; `128` is
    /// half-step rounding, smaller values widen the zero deadzone).
    pub const fn new(dc_q: u16, ac_q: u16, dc_bias_256: u8, ac_bias_256: u8) -> Self {
        let dq = if dc_q == 0 { 1 } else { dc_q };
        let aq = if ac_q == 0 { 1 } else { ac_q };
        let dq32 = dq as u32;
        let aq32 = aq as u32;
        Self {
            dc_q: dq,
            ac_q: aq,
            dc_iq: ((1u32 << 16) + (dq32 >> 1)) / dq32,
            ac_iq: ((1u32 << 16) + (aq32 >> 1)) / aq32,
            dc_bias: (dc_bias_256 as u32) << 8,
            ac_bias: (ac_bias_256 as u32) << 8,
        }
    }
}

/// Convert an `8×8` interleaved RGB (`channels == 3`) or RGBA (`channels == 4`, alpha ignored)
/// block into ITU-T T.871 level-shifted Q4 (`1/16` LSB) `i16` `Y`, `Cb`, and `Cr` blocks using
/// exact 15-bit fixed-point arithmetic.
///
/// No-op when `channels` is not `3` or `4`, `stride < 8 * channels`, or `src` is shorter than
/// `7 * stride + 8 * channels`. Matches [`scalar::jpeg_rgb_to_ycbcr_444_8x8`] bit-for-bit.
#[inline]
pub fn jpeg_rgb_to_ycbcr_444_8x8(
    src: &[u8],
    stride: usize,
    channels: usize,
    y: &mut [i16; 64],
    cb: &mut [i16; 64],
    cr: &mut [i16; 64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::enc_kernels::jpeg_rgb_to_ycbcr_444_8x8(src, stride, channels, y, cb, cr)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::enc_kernels::jpeg_rgb_to_ycbcr_444_8x8(src, stride, channels, y, cb, cr)
            };
            return;
        }
    }
    scalar::jpeg_rgb_to_ycbcr_444_8x8(src, stride, channels, y, cb, cr);
}

/// Convert a `16×16` interleaved RGB (`channels == 3`) or RGBA (`channels == 4`, alpha ignored)
/// MCU into four `8×8` level-shifted Q4 `Y` blocks (`[TL, TR, BL, BR]`) and `2×2` box-averaged
/// `8×8` Q4 `Cb`/`Cr` blocks using exact 15-bit ITU-T T.871 fixed-point arithmetic.
///
/// No-op when `channels` is not `3` or `4`, `stride < 16 * channels`, or `src` is shorter than
/// `15 * stride + 16 * channels`. Matches [`scalar::jpeg_rgb_to_ycbcr_420_16x16`] bit-for-bit.
#[inline]
pub fn jpeg_rgb_to_ycbcr_420_16x16(
    src: &[u8],
    stride: usize,
    channels: usize,
    y: &mut [[i16; 64]; 4],
    cb: &mut [i16; 64],
    cr: &mut [i16; 64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::enc_kernels::jpeg_rgb_to_ycbcr_420_16x16(src, stride, channels, y, cb, cr)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::enc_kernels::jpeg_rgb_to_ycbcr_420_16x16(src, stride, channels, y, cb, cr)
            };
            return;
        }
    }
    scalar::jpeg_rgb_to_ycbcr_420_16x16(src, stride, channels, y, cb, cr);
}

/// FMA-free `8×8` Arai–Agui–Nakajima (1988) `f32` forward DCT-II (column pass then row pass),
/// round-ties-to-even quantization, baseline clamping (DC `[-1024, 1023]`, AC `[-1023, 1023]`),
/// and ITU-T T.81 zigzag reorder on a Q4 `i16` block.
///
/// Returns a 64-bit mask where bit `k` is set iff `out_zz[k] != 0`. Matches
/// [`scalar::jpeg_fdct_quant_8x8`] bit-for-bit.
#[inline]
pub fn jpeg_fdct_quant_8x8(block: &[i16; 64], qt: &JpegQuantTable, out_zz: &mut [i16; 64]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::enc_kernels::jpeg_fdct_quant_8x8(block, qt, out_zz) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::enc_kernels::jpeg_fdct_quant_8x8(block, qt, out_zz) };
        }
    }
    scalar::jpeg_fdct_quant_8x8(block, qt, out_zz)
}

/// Convert a `16×16` interleaved RGB (`channels == 3`) or RGBA (`channels == 4`, alpha ignored)
/// macroblock into ITU-R BT.601 limited-range YUV420 (`Y` in `16..=235`, `2×2`-averaged `U`/`V`
/// in `16..=240`) using exact 15-bit fixed-point arithmetic for RFC 6386 VP8 encoding.
///
/// No-op when `channels` is not `3` or `4`, `stride < 16 * channels`, or `src` is shorter than
/// `15 * stride + 16 * channels`. Matches [`scalar::vp8_rgb_to_yuv420_16x16`] bit-for-bit.
#[inline]
pub fn vp8_rgb_to_yuv420_16x16(
    src: &[u8],
    stride: usize,
    channels: usize,
    y: &mut [u8; 256],
    u: &mut [u8; 64],
    v: &mut [u8; 64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::enc_kernels::vp8_rgb_to_yuv420_16x16(src, stride, channels, y, u, v) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::enc_kernels::vp8_rgb_to_yuv420_16x16(src, stride, channels, y, u, v)
            };
            return;
        }
    }
    scalar::vp8_rgb_to_yuv420_16x16(src, stride, channels, y, u, v);
}

/// Evaluate all four RFC 6386 §12.2 `16×16` intra prediction modes (`0 = DC`, `1 = V`, `2 = H`,
/// `3 = TM`) against `src` by sum of absolute differences (SAD), breaking ties toward the lowest
/// mode index, write the winning prediction into `best_pred`, and return `(mode, sad)`.
///
/// Matches [`scalar::vp8_pick_intra16_sad`] bit-for-bit.
#[inline]
pub fn vp8_pick_intra16_sad(
    src: &[u8; 256],
    top: &[u8; 16],
    left: &[u8; 16],
    top_left: u8,
    dc: u8,
    best_pred: &mut [u8; 256],
) -> (u8, u32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe {
                x86_64::enc_kernels::vp8_pick_intra16_sad(src, top, left, top_left, dc, best_pred)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe {
                aarch64::enc_kernels::vp8_pick_intra16_sad(src, top, left, top_left, dc, best_pred)
            };
        }
    }
    scalar::vp8_pick_intra16_sad(src, top, left, top_left, dc, best_pred)
}

/// Compute the integer `4×4` forward DCT (inverse of RFC 6386 §14.4 IDCT, column pass then row
/// pass) of the residual `src - pred` into natural-order `out`.
///
/// No-op when either stride is `< 4` or either slice is shorter than `3 * stride + 4`. Matches
/// [`scalar::vp8_fdct_4x4`] bit-for-bit.
#[inline]
pub fn vp8_fdct_4x4(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
    out: &mut [i16; 16],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::enc_kernels::vp8_fdct_4x4(src, src_stride, pred, pred_stride, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::enc_kernels::vp8_fdct_4x4(src, src_stride, pred, pred_stride, out) };
            return;
        }
    }
    scalar::vp8_fdct_4x4(src, src_stride, pred, pred_stride, out);
}

/// Compute all sixteen `4×4` forward DCTs (in raster subblock order `by * 4 + bx`) of the
/// `16×16` residual `src - pred`, matching sixteen calls to [`vp8_fdct_4x4`] and
/// [`scalar::vp8_fdct_4x4_16x16`] bit-for-bit.
#[inline]
pub fn vp8_fdct_4x4_16x16(src: &[u8; 256], pred: &[u8; 256], out: &mut [[i16; 16]; 16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::enc_kernels::vp8_fdct_4x4_16x16(src, pred, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::enc_kernels::vp8_fdct_4x4_16x16(src, pred, out) };
            return;
        }
    }
    scalar::vp8_fdct_4x4_16x16(src, pred, out);
}

/// Compute the integer `4×4` forward Walsh–Hadamard transform (inverse of RFC 6386 §14.3 IWHT)
/// over sixteen Y2 DC coefficients into `out`, matching [`scalar::vp8_fwht_4x4`] bit-for-bit.
#[inline]
pub fn vp8_fwht_4x4(input: &[i16; 16], out: &mut [i32; 16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::enc_kernels::vp8_fwht_4x4(input, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::enc_kernels::vp8_fwht_4x4(input, out) };
            return;
        }
    }
    scalar::vp8_fwht_4x4(input, out);
}

/// Quantize and dequantize one natural-order `4×4` VP8 coefficient block using `q`, clamping
/// quantized magnitudes to `2047`, writing RFC 6386 zigzag-ordered levels to `levels_zz` and
/// natural-order reconstructed coefficients to `dequant`.
///
/// When `skip_dc` is `true`, `levels_zz[0]` and `dequant[0]` are set to `0` and bit `0` of the
/// returned mask is cleared. Returns a 16-bit mask where bit `k` is set iff `levels_zz[k] != 0`.
/// Matches [`scalar::vp8_quantize_4x4`] bit-for-bit.
#[inline]
pub fn vp8_quantize_4x4(
    coeffs: &[i16; 16],
    q: &Vp8QuantParams,
    skip_dc: bool,
    levels_zz: &mut [i16; 16],
    dequant: &mut [i32; 16],
) -> u16 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe {
                x86_64::enc_kernels::vp8_quantize_4x4(coeffs, q, skip_dc, levels_zz, dequant)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe {
                aarch64::enc_kernels::vp8_quantize_4x4(coeffs, q, skip_dc, levels_zz, dequant)
            };
        }
    }
    scalar::vp8_quantize_4x4(coeffs, q, skip_dc, levels_zz, dequant)
}

/// Select the ISO/IEC 15948 PNG row filter (`0 = None`, `1 = Sub`, `2 = Up`, `3 = Avg`,
/// `4 = Paeth`) minimizing the sum of absolute signed residuals (`(b as i8).unsigned_abs()`),
/// breaking ties toward the lowest filter index.
///
/// When `0` is returned, `out` is untouched and the caller emits `row` directly; otherwise
/// `out[..row.len()]` holds the filtered scanline. Returns `0` when `row` is empty, `bpp == 0`,
/// or `out.len() < row.len()`; ignores `prev` when `prev.len() < row.len()`. Matches
/// [`scalar::png_filter_row_adaptive`] bit-for-bit.
#[inline]
pub fn png_filter_row_adaptive(row: &[u8], prev: Option<&[u8]>, bpp: usize, out: &mut [u8]) -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::enc_kernels::png_filter_row_adaptive(row, prev, bpp, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::enc_kernels::png_filter_row_adaptive(row, prev, bpp, out) };
        }
    }
    scalar::png_filter_row_adaptive(row, prev, bpp, out)
}

// ============================================================================
// OpenEXR DWA sparse/CSC/RGBA-f16 & AV1 10/12-bit kernels (FMA-free, bit-exact)
// ============================================================================

/// Run OpenEXR DWA 8x8 inverse DCT on column-major (transposed) binary16 blocks
/// `raw_t[c][col * 8 + row]` with per-component zigzag `last_nz[c]` sparsity
/// (`0` = DC-only, `< 10` = 4x4 low-frequency, `< 14` = cols `0..4`, `>= 14` = full),
/// apply inverse BT.709 CSC, round to binary16, map through `lut`, convert to binary32,
/// and store interleaved native-endian `RGBA_F32` (alpha `1.0`) into `dst`
/// (`dst_stride` bytes per row; no-op when `dst_stride < 128` or
/// `dst.len() < 7 * dst_stride + 128`). Matches [`scalar::exr_dwa_idct_csc_lut_rgba_8x8_t`]
/// in exact non-FMA IEEE-754 order.
#[inline]
pub fn exr_dwa_idct_csc_lut_rgba_8x8_t(
    raw_t: &[[u16; 64]; 3],
    last_nz: [u8; 3],
    lut: &[u16; 65536],
    dst: &mut [u8],
    dst_stride: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::exr_dwa_idct_csc_lut_rgba_8x8_t_avx2(
                    raw_t, last_nz, lut, dst, dst_stride,
                )
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            if std::arch::is_aarch64_feature_detected!("fp16") {
                // SAFETY: NEON and fp16 runtime availability checked immediately above.
                unsafe {
                    aarch64::hbd_dwa_kernels::exr_dwa_idct_csc_lut_rgba_8x8_t_fp16(
                        raw_t, last_nz, lut, dst, dst_stride,
                    )
                };
                return;
            }
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::hbd_dwa_kernels::exr_dwa_idct_csc_lut_rgba_8x8_t(
                    raw_t, last_nz, lut, dst, dst_stride,
                )
            };
            return;
        }
    }
    scalar::exr_dwa_idct_csc_lut_rgba_8x8_t(raw_t, last_nz, lut, dst, dst_stride);
}

/// Apply OpenEXR DWA inverse BT.709 `Y'CbCr -> R'G'B'` CSC in place across an
/// 8x8 `f32` block in exact non-FMA IEEE-754 order.
#[inline]
pub fn exr_dwa_csc709_inv_8x8(y: &mut [f32; 64], cb: &mut [f32; 64], cr: &mut [f32; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::exr_dwa_csc709_inv_8x8_avx2(y, cb, cr) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::hbd_dwa_kernels::exr_dwa_csc709_inv_8x8(y, cb, cr) };
            return;
        }
    }
    scalar::exr_dwa_csc709_inv_8x8(y, cb, cr);
}

/// Unpack `n = min(r.len()/2, g.len()/2, b.len()/2, a.len()/2, dst.len())` planar
/// little-endian IEEE 754 binary16 samples into interleaved native-endian `RGBA_F32`,
/// preserving `-0.0`, subnormals, `±Inf`, and exact `NaN` payloads.
#[inline]
pub fn exr_unpack_rgba_f16_le_to_f32(r: &[u8], g: &[u8], b: &[u8], a: &[u8], dst: &mut [[u8; 16]]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::exr_unpack_rgba_f16_le_to_f32_avx2(r, g, b, a, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            if std::arch::is_aarch64_feature_detected!("fp16") {
                // SAFETY: NEON and fp16 runtime availability checked immediately above.
                unsafe {
                    aarch64::hbd_dwa_kernels::exr_unpack_rgba_f16_le_to_f32_fp16(r, g, b, a, dst)
                };
                return;
            }
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::hbd_dwa_kernels::exr_unpack_rgba_f16_le_to_f32(r, g, b, a, dst) };
            return;
        }
    }
    scalar::exr_unpack_rgba_f16_le_to_f32(r, g, b, a, dst);
}

/// Add a constant signed residual `dc` (clamped to `0..=max_val`) to a `w × h`
/// 10/12-bit `u16` block in `dst` (`stride` samples per row). No-op if `dc == 0`
/// or bounds are insufficient.
#[inline]
pub fn av1_add_dc_u16(dst: &mut [u16], stride: usize, w: usize, h: usize, dc: i32, max_val: u16) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::codec_kernels::av1_add_dc_u16_avx2(dst, stride, w, h, dc, max_val) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::hbd_dwa_kernels::av1_add_dc_u16(dst, stride, w, h, dc, max_val) };
            return;
        }
    }
    scalar::av1_add_dc_u16(dst, stride, w, h, dc, max_val);
}

/// Run an AV1 §7.13 2D inverse transform for 10- or 12-bit dequantized `i32`
/// coefficients (each clamped to signed `bit_depth + 8` bits) using caller-owned
/// `res` scratch, and add clamped residuals (`0..=(1 << bit_depth) - 1`) into `dst`.
/// No-op when `bit_depth` is not `10` or `12` or `params`/bounds are invalid.
/// Matches [`scalar::av1_inv_tx_2d_add_u16`] bit-for-bit.
#[inline]
pub fn av1_inv_tx_2d_add_u16(
    coeffs: &[i32],
    res: &mut [i32; 2048],
    dst: &mut [u16],
    stride: usize,
    params: Av1InvTxParams,
    bit_depth: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_inv_tx_2d_add_u16_avx2(
                    coeffs, res, dst, stride, params, bit_depth,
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
                aarch64::hbd_dwa_kernels::av1_inv_tx_2d_add_u16(
                    coeffs, res, dst, stride, params, bit_depth,
                )
            };
            return;
        }
    }
    scalar::av1_inv_tx_2d_add_u16(coeffs, res, dst, stride, params, bit_depth);
}

/// Run AV1 §7.15 CDEF filtering on an interior 10/12-bit `u16` block (`w, h` in
/// `{4, 8}`) with a full 2-sample border available in `src`. Matches
/// [`scalar::av1_cdef_filter_interior_u16`] bit-for-bit.
#[inline]
pub fn av1_cdef_filter_interior_u16(
    src: &[u16],
    dst: &mut [u16],
    stride: usize,
    base: usize,
    p: &Av1CdefParams,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_cdef_filter_interior_u16_avx2(src, dst, stride, base, p)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::hbd_dwa_kernels::av1_cdef_filter_interior_u16(src, dst, stride, base, p)
            };
            return;
        }
    }
    scalar::av1_cdef_filter_interior_u16(src, dst, stride, base, p);
}

/// Apply AV1 §7.14 horizontal-edge deblocking (filtering vertically across rows,
/// `step = stride`) for `count` contiguous 10/12-bit `u16` samples starting at `base`.
/// No-op when `bit_depth` is not `10` or `12` or bounds are insufficient.
#[inline]
pub fn av1_lpf_h_edge_u16(
    plane: &mut [u16],
    base: usize,
    stride: usize,
    count: usize,
    p: Av1LpfParams,
    bit_depth: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_lpf_h_edge_u16_avx2(
                    plane, base, stride, count, p, bit_depth,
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
                aarch64::hbd_dwa_kernels::av1_lpf_h_edge_u16(
                    plane, base, stride, count, p, bit_depth,
                )
            };
            return;
        }
    }
    scalar::av1_lpf_h_edge_u16(plane, base, stride, count, p, bit_depth);
}

/// Apply AV1 §7.14 vertical-edge deblocking (filtering horizontally across columns,
/// `step = 1`) for `count` contiguous 10/12-bit `u16` rows starting at `base`.
/// No-op when `bit_depth` is not `10` or `12` or bounds are insufficient.
#[inline]
pub fn av1_lpf_v_edge_u16(
    plane: &mut [u16],
    base: usize,
    stride: usize,
    count: usize,
    p: Av1LpfParams,
    bit_depth: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_lpf_v_edge_u16_avx2(
                    plane, base, stride, count, p, bit_depth,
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
                aarch64::hbd_dwa_kernels::av1_lpf_v_edge_u16(
                    plane, base, stride, count, p, bit_depth,
                )
            };
            return;
        }
    }
    scalar::av1_lpf_v_edge_u16(plane, base, stride, count, p, bit_depth);
}

/// Run the AV1 §7.17.4 7-tap separable Wiener loop-restoration filter for a
/// 10- or 12-bit chunk of `dims = (w, h)` (`1..=32`) from a pre-padded
/// `(h + 6) × (w + 6)` `pad` tile into `dst` (`stride` samples per row).
/// `wiener[0]` holds vertical `[c0, c1, c2]` and `wiener[1]` holds horizontal.
/// Matches [`scalar::av1_wiener_chunk_u16`] bit-for-bit.
#[inline]
pub fn av1_wiener_chunk_u16(
    pad: &[[u16; 38]],
    dst: &mut [u16],
    stride: usize,
    dims: (usize, usize),
    wiener: [[i8; 3]; 2],
    bit_depth: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_wiener_chunk_u16_avx2(
                    pad, dst, stride, dims, wiener, bit_depth,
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
                aarch64::hbd_dwa_kernels::av1_wiener_chunk_u16(
                    pad, dst, stride, dims, wiener, bit_depth,
                )
            };
            return;
        }
    }
    scalar::av1_wiener_chunk_u16(pad, dst, stride, dims, wiener, bit_depth);
}

/// Convert a row of 10/12-bit (or general `u16`) AV1 `Y'CbCr` samples to
/// interleaved `[u16; 3]` RGB in `0..=max_val` using exact non-FMA `f32` math
/// and round-to-nearest-ties-away-from-zero (`sx1 = true` duplicates each chroma
/// sample horizontally for 4:2:0/4:2:2). Matches [`scalar::av1_yuv16_to_rgb_row`]
/// bit-for-bit.
#[inline]
pub fn av1_yuv16_to_rgb_row(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    out: &mut [[u16; 3]],
    sx1: bool,
    p: &Av1Yuv8Params,
    max_val: u16,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::codec_kernels::av1_yuv16_to_rgb_row_avx2(y, u, v, out, sx1, p, max_val)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::hbd_dwa_kernels::av1_yuv16_to_rgb_row(y, u, v, out, sx1, p, max_val)
            };
            return;
        }
    }
    scalar::av1_yuv16_to_rgb_row(y, u, v, out, sx1, p, max_val);
}

// ============================================================================
// AV1 / AVIF encode & animated-sequence RGBA/GIF kernels (AVX2 + NEON + scalar)
// ============================================================================

/// Parameters for [`av1_quantize_block`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1QuantParams {
    /// DC dequantization step (`> 0`).
    pub dc_q: i32,
    /// AC dequantization step (`> 0`).
    pub ac_q: i32,
    /// AV1 §7.12.3 `dqDenom` (`1` for `4/8/16`, `2` for `32×32`).
    pub dq_denom: i32,
    /// Coded bit depth (`8`, `10`, or `12`).
    pub bit_depth: u8,
    /// DC dead-zone rounding numerator out of 8 (`0..=8`).
    pub round_num_dc: i32,
    /// AC dead-zone rounding numerator out of 8 (`0..=8`).
    pub round_num_ac: i32,
}

/// Matrix and layout parameters for exact non-FMA 8-bit `KrKb` RGB(A) → Y'CbCr
/// conversion ([`av1_rgb8_to_yuv444_row`] and [`av1_rgb8_to_yuv420_pair`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Av1RgbToYuvParams {
    /// Red luma weight `Kr`.
    pub kr: f32,
    /// Green luma weight `Kg` (`1.0 - kr - kb`).
    pub kg: f32,
    /// Blue luma weight `Kb`.
    pub kb: f32,
    /// `Cb` denominator `2.0 * (1.0 - kb)`.
    pub cb_denom: f32,
    /// `Cr` denominator `2.0 * (1.0 - kr)`.
    pub cr_denom: f32,
    /// Chroma midpoint (typically `128.0`).
    pub c_mid: f32,
    /// Interleaved input bytes per pixel (`3` for RGB, `4` for RGBA).
    pub channels: u8,
    /// When `true` and `channels == 4`, exclude `alpha == 0` pixels from 2×2
    /// 4:2:0 chroma averages unless all pixels in the quad have `alpha == 0`.
    pub weight_alpha: bool,
}

/// Exact-transpose 2D forward AV1 square transform (`log2_n` in `2..=5`,
/// `DCT`/`ADST`/`IDTX`, `ADST` for `log2_n <= 4`, `bit_depth` in `{8, 10, 12}`)
/// outputting coefficients in AV1 `Dequant` scale clamped to
/// `[-(1 << (7 + bit_depth)), (1 << (7 + bit_depth)) - 1]`.
///
/// No-op on invalid parameters or short slices. Matches [`scalar::av1_fwd_tx_2d`]
/// bit-for-bit.
#[inline]
pub fn av1_fwd_tx_2d(
    res: &[i32],
    coeff: &mut [i32],
    log2_n: u8,
    col_kind: Av1Tx1d,
    row_kind: Av1Tx1d,
    bit_depth: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::av1_enc_seq_kernels::av1_fwd_tx_2d(
                    res, coeff, log2_n, col_kind, row_kind, bit_depth,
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
                aarch64::av1_enc_seq_kernels::av1_fwd_tx_2d(
                    res, coeff, log2_n, col_kind, row_kind, bit_depth,
                )
            };
            return;
        }
    }
    scalar::av1_fwd_tx_2d(res, coeff, log2_n, col_kind, row_kind, bit_depth);
}

/// Exact AV1 §7.13.3 2D inverse square transform (`log2_n` in `2..=5`,
/// `bit_depth` in `{8, 10, 12}`) returning `true` iff every intermediate
/// rotation butterfly and `iadst4` product satisfied the normative signed
/// bit-width conformance bound (`false` on overflow, invalid params, or short
/// slices). Matches [`scalar::av1_inv_tx_2d_checked`] bit-for-bit.
#[inline]
pub fn av1_inv_tx_2d_checked(
    dequant: &[i32],
    res_out: &mut [i32],
    log2_n: u8,
    col_kind: Av1Tx1d,
    row_kind: Av1Tx1d,
    bit_depth: u8,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe {
                x86_64::av1_enc_seq_kernels::av1_inv_tx_2d_checked(
                    dequant, res_out, log2_n, col_kind, row_kind, bit_depth,
                )
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe {
                aarch64::av1_enc_seq_kernels::av1_inv_tx_2d_checked(
                    dequant, res_out, log2_n, col_kind, row_kind, bit_depth,
                )
            };
        }
    }
    scalar::av1_inv_tx_2d_checked(dequant, res_out, log2_n, col_kind, row_kind, bit_depth)
}

/// Dead-zone quantize `coeff` (in AV1 `Dequant` scale) into `quant` over
/// `count = min(coeff.len(), quant.len(), iscan.len())` and return
/// `eob = max(iscan[i] + 1)` across all non-zero `quant[i]` (`0` when all zero
/// or on invalid parameters). Matches [`scalar::av1_quantize_block`] bit-for-bit.
#[inline]
pub fn av1_quantize_block(
    coeff: &[i32],
    quant: &mut [i32],
    iscan: &[u16],
    p: &Av1QuantParams,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe {
                x86_64::av1_enc_seq_kernels::av1_quantize_block(coeff, quant, iscan, p)
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe {
                aarch64::av1_enc_seq_kernels::av1_quantize_block(coeff, quant, iscan, p)
            };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::av1_quantize_block(coeff, quant, iscan, p)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::av1_quantize_block(coeff, quant, iscan, p)
}

/// Sum of absolute differences between an `n × n` region of `src` (row stride
/// `src_stride`) and tightly packed `pred` (row stride `n`). Returns `0` when
/// `n == 0` or either slice is too short. Matches [`scalar::av1_sad_u16`].
#[inline]
pub fn av1_sad_u16(src: &[u16], src_stride: usize, pred: &[u16], n: usize) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::av1_enc_seq_kernels::av1_sad_u16(src, src_stride, pred, n) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::av1_enc_seq_kernels::av1_sad_u16(src, src_stride, pred, n) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::av1_sad_u16(src, src_stride, pred, n)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::av1_sad_u16(src, src_stride, pred, n)
}

/// Sum of 4×4 Hadamard-transformed absolute differences (SATD, normalized via
/// `(total + 1) >> 1`) between an `n × n` region of `src` (row stride
/// `src_stride`) and tightly packed `pred` (`n` a positive multiple of 4).
/// Returns `0` on invalid `n` or short slices. Matches [`scalar::av1_satd_u16`].
#[inline]
pub fn av1_satd_u16(src: &[u16], src_stride: usize, pred: &[u16], n: usize) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::av1_enc_seq_kernels::av1_satd_u16(src, src_stride, pred, n) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::av1_enc_seq_kernels::av1_satd_u16(src, src_stride, pred, n) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::av1_satd_u16(src, src_stride, pred, n)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::av1_satd_u16(src, src_stride, pred, n)
}

/// Wrapping `u64` sum of squared differences `(a[i] - b[i])^2` (computed via
/// lossless `u32` `abs_diff` widened to `u64`) over `min(a.len(), b.len())`.
/// Matches [`scalar::av1_sse_i32`].
#[inline]
pub fn av1_sse_i32(a: &[i32], b: &[i32]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::av1_enc_seq_kernels::av1_sse_i32(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::av1_enc_seq_kernels::av1_sse_i32(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::av1_sse_i32(a, b)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::av1_sse_i32(a, b)
}

/// Convert interleaved 8-bit RGB (`channels = 3`) or RGBA (`channels = 4`)
/// samples to planar 8-bit 4:4:4 `Y'CbCr` using exact non-FMA IEEE-754 `f32`
/// arithmetic (including exact division by `cb_denom`/`cr_denom`) and
/// round-to-nearest-ties-away-from-zero. Matches
/// [`scalar::av1_rgb8_to_yuv444_row`] bit-for-bit.
#[inline]
pub fn av1_rgb8_to_yuv444_row(
    src: &[u8],
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    p: &Av1RgbToYuvParams,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::av1_enc_seq_kernels::av1_rgb8_to_yuv444_row(src, y, u, v, p) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_enc_seq_kernels::av1_rgb8_to_yuv444_row(src, y, u, v, p) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::av1_rgb8_to_yuv444_row(src, y, u, v, p);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::av1_rgb8_to_yuv444_row(src, y, u, v, p);
}

/// Convert a pair of interleaved 8-bit RGB/RGBA rows (`row0`, `row1`) to two
/// luma rows (`y0`, `y1`) and one 2×2-averaged 4:2:0 chroma row (`u`, `v`),
/// honoring `p.weight_alpha` and odd trailing widths, using exact non-FMA
/// IEEE-754 `f32` arithmetic and round-to-nearest-ties-away-from-zero. Matches
/// [`scalar::av1_rgb8_to_yuv420_pair`] bit-for-bit.
#[inline]
pub fn av1_rgb8_to_yuv420_pair(
    row0: &[u8],
    row1: &[u8],
    y0: &mut [u8],
    y1: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    p: &Av1RgbToYuvParams,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::av1_enc_seq_kernels::av1_rgb8_to_yuv420_pair(row0, row1, y0, y1, u, v, p)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::av1_enc_seq_kernels::av1_rgb8_to_yuv420_pair(row0, row1, y0, y1, u, v, p)
            };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::av1_rgb8_to_yuv420_pair(row0, row1, y0, y1, u, v, p);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::av1_rgb8_to_yuv420_pair(row0, row1, y0, y1, u, v, p);
}

/// Composite straight-alpha `src` over `dst` in place using exact RFC 9649
/// §2.7.1.1 rounded integer Porter-Duff source-over arithmetic over
/// `min(dst.len(), src.len())` pixels. Matches [`scalar::rgba_blend_over_u8`]
/// bit-for-bit.
#[inline]
pub fn rgba_blend_over_u8(dst: &mut [[u8; 4]], src: &[[u8; 4]]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::av1_enc_seq_kernels::rgba_blend_over_u8(dst, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_enc_seq_kernels::rgba_blend_over_u8(dst, src) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::rgba_blend_over_u8(dst, src);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::rgba_blend_over_u8(dst, src);
}

/// Return the tight half-open pixel span `Some((first, last_excl))` of
/// differing RGBA8 pixels across `0..min(a.len(), b.len())`, or `None` when
/// the compared prefix is identical. Matches [`scalar::rgba_diff_bounds_u8`].
#[inline]
pub fn rgba_diff_bounds_u8(a: &[[u8; 4]], b: &[[u8; 4]]) -> Option<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::av1_enc_seq_kernels::rgba_diff_bounds_u8(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::av1_enc_seq_kernels::rgba_diff_bounds_u8(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::rgba_diff_bounds_u8(a, b)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::rgba_diff_bounds_u8(a, b)
}

/// Copy `min(src.len(), dst.len() / 3)` RGBA8 pixels into tightly packed RGB8
/// bytes in `dst`, discarding alpha. Matches [`scalar::rgba_to_rgb_copy`].
#[inline]
pub fn rgba_to_rgb_copy(src: &[[u8; 4]], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::av1_enc_seq_kernels::rgba_to_rgb_copy(src, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::av1_enc_seq_kernels::rgba_to_rgb_copy(src, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::rgba_to_rgb_copy(src, dst);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::rgba_to_rgb_copy(src, dst);
}

/// Composite a row of 8-bit palette `indices` through `lut` onto `dst`,
/// writing `lut[idx]` wherever `lut[idx][3] != 0` and leaving `dst` unchanged
/// otherwise. `transparent` is an optional fast-skip hint (ignored unless
/// `lut[t][3] == 0`). Matches [`scalar::gif_composite_indexed_row`].
#[inline]
pub fn gif_composite_indexed_row(
    dst: &mut [[u8; 4]],
    indices: &[u8],
    lut: &[[u8; 4]; 256],
    transparent: Option<u8>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::av1_enc_seq_kernels::gif_composite_indexed_row(
                    dst,
                    indices,
                    lut,
                    transparent,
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
                aarch64::av1_enc_seq_kernels::gif_composite_indexed_row(
                    dst,
                    indices,
                    lut,
                    transparent,
                )
            };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::av1_enc_seq_kernels::gif_composite_indexed_row(dst, indices, lut, transparent);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::gif_composite_indexed_row(dst, indices, lut, transparent);
}

/// Per-channel lift, gamma, gain, and additive RGB offset for [`SimdZoneGrade`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimdLiftGammaGain {
    /// Black-point lift applied as `x + lift * (1.0 - clamp01(x))`.
    pub lift: [f32; 3],
    /// Power exponent applied to strictly positive values (`1.0` = identity).
    pub gamma: [f32; 3],
    /// Multiplicative gain (`1.0` = identity).
    pub gain: [f32; 3],
    /// Additive RGB offset (`0.0` = identity).
    pub offset: [f32; 3],
}

/// Precomputed 3-zone (shadow / midtone / highlight) plus global grading
/// parameters for [`pointwise_grade_rgba_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimdZoneGrade {
    /// Whether any of `shadows`, `midtones`, or `highlights` is active.
    pub has_zoned: bool,
    /// Whether any of `shadows`, `midtones`, or `highlights` has `gamma != 1.0`.
    pub has_zoned_gamma: bool,
    /// Whether `global` is active.
    pub has_global: bool,
    /// Whether `global` has `gamma != 1.0`.
    pub has_global_gamma: bool,
    /// Lower edge of the shadow-to-midtone smoothstep (`shadow_crossover - feather`).
    pub shadow_edge0: f32,
    /// Lower edge of the midtone-to-highlight smoothstep (`highlight_crossover - feather`).
    pub highlight_edge0: f32,
    /// Reciprocal transition width (`0.5 / feather`).
    pub inv_span: f32,
    /// Luminance pivot shift (`0.5 * balance`).
    pub balance_shift: f32,
    /// Shadow-zone parameters.
    pub shadows: SimdLiftGammaGain,
    /// Midtone-zone parameters.
    pub midtones: SimdLiftGammaGain,
    /// Highlight-zone parameters.
    pub highlights: SimdLiftGammaGain,
    /// Global parameters applied after the 3-zone blend.
    pub global: SimdLiftGammaGain,
}

/// Precomputed 8-sector OKLCh raised-cosine hue/saturation/lightness band
/// parameters for [`pointwise_grade_rgba_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimdHueBands {
    /// Per-sector hue rotation in radians (expected in `[-PI, PI]`).
    pub hue_shift_rad: [f32; 8],
    /// Per-sector multiplicative OKLCh chroma scale.
    pub sat_scale: [f32; 8],
    /// Per-sector additive OKLab lightness (`L`) delta.
    pub luma_shift: [f32; 8],
    /// `1.0 / chroma_gate` when `chroma_gate > 1e-6`, else `0.0`.
    pub inv_chroma_gate: f32,
}

/// Borrowed 3D RGB lookup table (red fastest, green middle, blue slowest) for
/// [`cube_lut_3d_tetra_rgba_f32`] and [`pointwise_grade_rgba_f32`].
#[derive(Debug, Clone, Copy)]
pub struct SimdCubeLut3D<'a> {
    /// Grid size per axis (`N`); valid when `2 <= N <= 1024` and
    /// `entries.len() >= N * N * N`.
    pub size: usize,
    /// Red-fastest RGB lattice entries (`idx = r + N * (g + N * b)`).
    pub entries: &'a [[f32; 3]],
    /// Lower input domain bound per channel.
    pub domain_min: [f32; 3],
    /// Upper input domain bound per channel.
    pub domain_max: [f32; 3],
    /// Precomputed `1.0 / (domain_max[c] - domain_min[c])` in `f64`.
    pub inv_span: [f64; 3],
    /// `true` when `domain_min == [0.0; 3]` and `domain_max == [1.0; 3]`.
    pub unit_domain: bool,
    /// When `true`, wrap lookup in IEC 61966-2-1 linear↔sRGB conversion.
    pub srgb: bool,
    /// Blend strength in `[0.0, 1.0]` (`0.0` = sanitize-only bypass, `1.0` = full).
    pub strength: f32,
}

/// Borrowed, zero-allocation parameter bundle for [`pointwise_grade_rgba_f32`].
#[derive(Debug, Clone, Copy)]
pub struct SimdGradeParams<'a> {
    /// Optional fused row-major `2^exposure_ev * matrix_3x3`.
    pub matrix: Option<&'a [[f32; 3]; 3]>,
    /// Optional 3-zone + global lift/gamma/gain/offset stage.
    pub zones: Option<&'a SimdZoneGrade>,
    /// Optional 8-sector OKLCh hue/saturation/lightness stage.
    pub hue_bands: Option<&'a SimdHueBands>,
    /// When `true`, wrap each active (`len >= 2`) curve channel in linear↔sRGB.
    pub curves_srgb: bool,
    /// Per-channel uniform `[0, 1]` 1D LUTs (`len < 2` bypasses that channel).
    pub curves: [&'a [f32]; 3],
    /// Optional trailing 3D tetrahedral LUT (skipped when `strength == 0.0` or invalid).
    pub lut: Option<&'a SimdCubeLut3D<'a>>,
}

/// Evaluate a 3D RGB lookup table with 6-simplex tetrahedral interpolation in
/// place over `pixels`, preserving alpha (`[3]`) bit-identically.
///
/// Strictly FMA-free and bit-exact with [`scalar::cube_lut_3d_tetra_rgba_f32`]
/// across `x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`. When
/// `!lut.srgb && lut.strength == 1.0`, non-finite RGB channels skip
/// pre-sanitization and normalize directly to `u = 0.0` (`domain_min`),
/// matching native full-strength `CubeLut` evaluation (including when
/// `domain_min[c] < 0.0`); otherwise non-finite RGB channels are sanitized to
/// `0.0` before sRGB encoding and blending. Returns without modifying `pixels`
/// when `lut.size` is outside `2..=1024`, `lut.entries.len() < size^3`, or
/// `lut.strength` is non-finite.
#[inline]
pub fn cube_lut_3d_tetra_rgba_f32(pixels: &mut [[f32; 4]], lut: &SimdCubeLut3D<'_>) {
    if pixels.is_empty() || !scalar::grade_lut_valid(lut) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above and
            // `grade_lut_valid(lut)` guarantees `2 <= size <= 1024` and `entries.len() >= size^3`.
            unsafe { x86_64::grade_kernels::cube_lut_3d_tetra_rgba_f32(pixels, lut) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above and
            // `grade_lut_valid(lut)` guarantees `2 <= size <= 1024` and `entries.len() >= size^3`.
            unsafe { aarch64::grade_kernels::cube_lut_3d_tetra_rgba_f32(pixels, lut) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::grade_kernels::cube_lut_3d_tetra_rgba_f32(pixels, lut);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::cube_lut_3d_tetra_rgba_f32(pixels, lut);
}

/// Execute a fused single-pass pointwise color-grading chain (3×3 matrix →
/// 3-zone + global lift/gamma/gain → 8-sector OKLCh hue bands → per-channel 1D
/// curves → optional 3D tetrahedral LUT) in place over `pixels` with zero heap
/// allocations, preserving alpha (`[3]`) bit-identically.
///
/// Strictly FMA-free and bit-exact with [`scalar::pointwise_grade_rgba_f32`]
/// across `x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`. When no stage
/// is active, returns immediately in `O(1)` without modifying `pixels`.
#[inline]
pub fn pointwise_grade_rgba_f32(pixels: &mut [[f32; 4]], params: &SimdGradeParams<'_>) {
    if pixels.is_empty() || scalar::grade_params_is_noop(params) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::grade_kernels::pointwise_grade_rgba_f32(pixels, params) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::grade_kernels::pointwise_grade_rgba_f32(pixels, params) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::grade_kernels::pointwise_grade_rgba_f32(pixels, params);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::pointwise_grade_rgba_f32(pixels, params);
}

/// Mathematical RGB blend mode selector for [`blend_mode_rgba_f32`]
/// (20 separable + 4 non-separable W3C/PDF HSL modes).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdBlendMode {
    /// `Cs`.
    Normal = 0,
    /// `Cb * Cs`.
    Multiply = 1,
    /// `Cb + Cs - Cb * Cs`.
    Screen = 2,
    /// `HardLight(Cs, Cb)`.
    Overlay = 3,
    /// `min(Cb, Cs)`.
    Darken = 4,
    /// `max(Cb, Cs)`.
    Lighten = 5,
    /// W3C color dodge.
    ColorDodge = 6,
    /// W3C color burn.
    ColorBurn = 7,
    /// W3C hard light.
    HardLight = 8,
    /// W3C piecewise-exact soft light.
    SoftLight = 9,
    /// `|Cb - Cs|`.
    Difference = 10,
    /// `Cb + Cs - 2 * Cb * Cs`.
    Exclusion = 11,
    /// `min(1, Cb + Cs)` (additive).
    LinearDodge = 12,
    /// `max(0, Cb + Cs - 1)`.
    LinearBurn = 13,
    /// `ColorBurn(Cb, 2 * Cs)` for `Cs <= 0.5`, else `ColorDodge(Cb, 2 * Cs - 1)`.
    VividLight = 14,
    /// `clamp(Cb + (2 * Cs - 1), 0, 1)`.
    LinearLight = 15,
    /// `min(Cb, 2 * Cs)` for `Cs <= 0.5`, else `max(Cb, 2 * Cs - 1)`.
    PinLight = 16,
    /// `1.0` if `Cb + Cs >= 1.0`, else `0.0`.
    HardMix = 17,
    /// `max(0, Cb - Cs)`.
    Subtract = 18,
    /// `Cb == 0 -> 0`, `Cs == 0 -> 1`, else `min(1, Cb / Cs)`.
    Divide = 19,
    /// W3C non-separable hue.
    Hue = 20,
    /// W3C non-separable saturation.
    Saturation = 21,
    /// W3C non-separable color.
    Color = 22,
    /// W3C non-separable luminosity.
    Luminosity = 23,
}

/// Alpha interpretation for [`blend_mode_rgba_f32`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdBlendAlpha {
    /// Unpremultiplied RGBA with W3C source-over compositing.
    Straight = 0,
    /// Premultiplied RGBA with W3C source-over compositing.
    Premultiplied = 1,
    /// Treat both input alphas as `1.0` and emit `alpha = 1.0` when `eff > 0.0`.
    Opaque = 2,
}

/// Parameter bundle for [`blend_mode_rgba_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimdBlendParams {
    /// Blend operator.
    pub mode: SimdBlendMode,
    /// Alpha interpretation.
    pub alpha: SimdBlendAlpha,
    /// Global source opacity (sanitized into `[+0.0, 1.0]`).
    pub opacity: f32,
}

/// Borrowed, zero-allocation parameter bundle for [`mask_eval_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SimdMaskParams<'a> {
    /// Analytical linear gradient row starting at pixel `(x0, y)` (centers `(x + 0.5, y + 0.5)`).
    Linear {
        /// Starting pixel X coordinate.
        x0: u32,
        /// Pixel Y coordinate.
        y: u32,
        /// Segment start X.
        start_x: f32,
        /// Segment start Y.
        start_y: f32,
        /// `dx / (dx^2 + dy^2)`.
        dir_x: f32,
        /// `dy / (dx^2 + dy^2)`.
        dir_y: f32,
        /// Lower transition edge `0.5 - 0.5 * feather`.
        edge0: f32,
        /// Finite `1.0 / feather` when feathered, or `<= 0.0`/non-finite for hard step.
        inv_feather: f32,
        /// `true` for cubic-Hermite smoothstep, `false` for linear ramp.
        smoothstep: bool,
        /// Invert output coverage.
        invert: bool,
    },
    /// Analytical rotated elliptical radial gradient row starting at pixel `(x0, y)`.
    Radial {
        /// Starting pixel X coordinate.
        x0: u32,
        /// Pixel Y coordinate.
        y: u32,
        /// Ellipse center X.
        center_x: f32,
        /// Ellipse center Y.
        center_y: f32,
        /// `cos(rotation_rad) / rx`.
        m00: f32,
        /// `sin(rotation_rad) / rx`.
        m01: f32,
        /// `-sin(rotation_rad) / ry`.
        m10: f32,
        /// `cos(rotation_rad) / ry`.
        m11: f32,
        /// Inner normalized radius `1.0 - feather`.
        inner: f32,
        /// Finite `1.0 / feather` when feathered, or `<= 0.0`/non-finite for hard step.
        inv_feather: f32,
        /// `true` for cubic-Hermite smoothstep, `false` for linear ramp.
        smoothstep: bool,
        /// Invert output coverage.
        invert: bool,
    },
    /// Rec.709 linear-sRGB luminosity range mask over `rgba`.
    Luminosity {
        /// Input linear-sRGB pixels (processes `min(out.len(), rgba.len())`).
        rgba: &'a [[f32; 4]],
        /// Lower bound of full-coverage interval.
        lo: f32,
        /// Upper bound of full-coverage interval.
        hi: f32,
        /// Finite `1.0 / feather` when feathered, or `<= 0.0`/non-finite for hard range.
        inv_feather: f32,
        /// Invert output coverage.
        invert: bool,
    },
    /// OKLab distance + chroma + optional wrapped hue-angle range mask over `rgba`.
    ColorRange {
        /// Input linear-sRGB pixels (processes `min(out.len(), rgba.len())`).
        rgba: &'a [[f32; 4]],
        /// Target OKLab `L`.
        target_l: f32,
        /// Target OKLab `a`.
        target_a: f32,
        /// Target OKLab `b`.
        target_b: f32,
        /// Target OKLab chroma `sqrt(a^2 + b^2)`.
        target_chroma: f32,
        /// Target hue angle in octants `[0, 8)`.
        target_oct: f32,
        /// Euclidean OKLab distance tolerance.
        dist_tol: f32,
        /// Absolute OKLab chroma tolerance.
        chroma_tol: f32,
        /// Hue tolerance in octants (`deg / 45.0`).
        hue_tol_oct: f32,
        /// Finite `1.0 / smoothness` when feathered, or `<= 0.0`/non-finite for hard cutoff.
        inv_smooth: f32,
        /// Finite `1.0 / (4.0 * smoothness)` when feathered, or `<= 0.0`/non-finite for hard cutoff.
        inv_hue_smooth_oct: f32,
        /// Whether angular hue gating is active.
        use_hue: bool,
        /// Invert output coverage.
        invert: bool,
    },
}

/// Composite `src` onto `dst` in place using W3C source-over blending with
/// `params` and optional per-pixel `mask` coverage, processing
/// `min(dst.len(), src.len(), mask.len())` pixels with zero heap allocations.
///
/// Strictly FMA-free and bit-exact with [`scalar::blend_mode_rgba_f32`] across
/// `x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`. Non-finite
/// (`NaN`/`±Inf`) and non-positive values sanitize to `+0.0`; finite values
/// `>= 1.0` clamp to `1.0`. Lanes whose effective source alpha is `<= 0.0`
/// preserve `dst` bit-identically (and all-zero mask vectors skip loading and
/// storing `src`/`dst`).
#[inline]
pub fn blend_mode_rgba_f32(
    dst: &mut [[f32; 4]],
    src: &[[f32; 4]],
    mask: Option<&[f32]>,
    params: &SimdBlendParams,
) {
    let mut n = dst.len().min(src.len());
    if let Some(m) = mask {
        n = n.min(m.len());
    }
    if n == 0 || scalar::blend_sanitize_unit(params.opacity) <= 0.0 {
        return;
    }
    let dst = &mut dst[..n];
    let src = &src[..n];
    let mask = mask.map(|m| &m[..n]);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above and
            // `dst`, `src`, and `mask` (if `Some`) all have equal length `n`.
            unsafe { x86_64::grade_kernels::blend_mode_rgba_f32(dst, src, mask, params) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above and
            // `dst`, `src`, and `mask` (if `Some`) all have equal length `n`.
            unsafe { aarch64::grade_kernels::blend_mode_rgba_f32(dst, src, mask, params) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::grade_kernels::blend_mode_rgba_f32(dst, src, mask, params);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::blend_mode_rgba_f32(dst, src, mask, params);
}

/// Evaluate a precomputed analytical or range mask row into `out` with zero
/// heap allocations (outputs always finite in `[+0.0, 1.0]`).
///
/// Strictly FMA-free and bit-exact with [`scalar::mask_eval_f32`] across
/// `x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`.
#[inline]
pub fn mask_eval_f32(out: &mut [f32], params: &SimdMaskParams<'_>) {
    if out.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::grade_kernels::mask_eval_f32(out, params) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::grade_kernels::mask_eval_f32(out, params) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::grade_kernels::mask_eval_f32(out, params);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::mask_eval_f32(out, params);
}

/// Apply strictly FMA-free symmetric-odd 1D horizontal convolution over a
/// pre-padded RGBA `f32` row using `half_weights = [w_0, w_1, ..., w_r]`
/// (`r = half_weights.len() - 1`), processing
/// `min(dst.len(), padded_src.len() - 2 * r)` pixels with zero heap allocation.
///
/// Empty `half_weights` fills `dst` with `[0.0; 4]`; if
/// `padded_src.len() < 2 * r`, `dst` is left unchanged. Bit-exact (0 ULP) with
/// [`scalar::convolve_sym_h_rgba_f32`] across `x86_64` AVX2, `aarch64` NEON,
/// and `wasm32` `simd128`.
#[inline]
pub fn convolve_sym_h_rgba_f32(
    padded_src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
    half_weights: &[f32],
) {
    if dst.is_empty() {
        return;
    }
    if half_weights.is_empty() {
        dst.fill([0.0; 4]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::spatial_fx_kernels::convolve_sym_h_rgba_f32(padded_src, dst, half_weights)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::spatial_fx_kernels::convolve_sym_h_rgba_f32(padded_src, dst, half_weights)
            };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::spatial_fx_kernels::convolve_sym_h_rgba_f32(padded_src, dst, half_weights);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::convolve_sym_h_rgba_f32(padded_src, dst, half_weights);
}

/// Apply strictly FMA-free symmetric-odd 1D vertical convolution over
/// `2 * r + 1` contiguous strided RGBA `f32` rows using
/// `half_weights = [w_0, w_1, ..., w_r]`, processing
/// `min(dst.len(), stride, rows.len() - 2 * r * stride)` pixels with zero heap
/// allocation.
///
/// Empty `half_weights` fills `dst` with `[0.0; 4]`. Bit-exact (0 ULP) with
/// [`scalar::convolve_sym_v_rgba_f32`] across `x86_64` AVX2, `aarch64` NEON,
/// and `wasm32` `simd128`.
#[inline]
pub fn convolve_sym_v_rgba_f32(
    rows: &[[f32; 4]],
    stride: usize,
    dst: &mut [[f32; 4]],
    half_weights: &[f32],
) {
    if dst.is_empty() {
        return;
    }
    if half_weights.is_empty() {
        dst.fill([0.0; 4]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe {
                x86_64::spatial_fx_kernels::convolve_sym_v_rgba_f32(rows, stride, dst, half_weights)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe {
                aarch64::spatial_fx_kernels::convolve_sym_v_rgba_f32(
                    rows,
                    stride,
                    dst,
                    half_weights,
                )
            };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::spatial_fx_kernels::convolve_sym_v_rgba_f32(rows, stride, dst, half_weights);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::convolve_sym_v_rgba_f32(rows, stride, dst, half_weights);
}

/// Compute the exact `3×3` per-channel RGB median over three pre-padded RGBA
/// `f32` rows (`r0`, `r1`, `r2`) using a 19-comparator sorting network,
/// processing `min(dst.len(), min(r0.len(), r1.len(), r2.len()) - 2)` pixels
/// with zero heap allocation.
///
/// Non-finite (`NaN`/`±Inf`) and `-0.0` RGB inputs canonicalize to `+0.0`;
/// center alpha `r1[x + 1][3]` is preserved bit-identically. Strictly FMA-free
/// and bit-exact (0 ULP) with [`scalar::median3x3_row_rgba_f32`] across
/// `x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`.
#[inline]
pub fn median3x3_row_rgba_f32(
    r0: &[[f32; 4]],
    r1: &[[f32; 4]],
    r2: &[[f32; 4]],
    dst: &mut [[f32; 4]],
) {
    if dst.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::spatial_fx_kernels::median3x3_row_rgba_f32(r0, r1, r2, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::spatial_fx_kernels::median3x3_row_rgba_f32(r0, r1, r2, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::spatial_fx_kernels::median3x3_row_rgba_f32(r0, r1, r2, dst);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::median3x3_row_rgba_f32(r0, r1, r2, dst);
}

/// Compute the strictly FMA-free dot product of `a[..n]` and `b[..n]` where
/// `n = a.len().min(b.len())`, with zero heap allocation.
///
/// Uses a fixed 16-lane separate-multiply/add reduction tree and canonicalizes
/// any `NaN` output to `0x7fc0_0000`. Bit-exact (0 ULP) with
/// [`scalar::dot_f32`] across `x86_64` AVX2, `aarch64` NEON, and `wasm32`
/// `simd128`. Returns `+0.0` when `n == 0`.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            return unsafe { x86_64::vector_kernels::dot_f32(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            return unsafe { aarch64::vector_kernels::dot_f32(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::vector_kernels::dot_f32(a, b)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::dot_f32(a, b)
}

/// Compute strictly FMA-free dot products between `query` (length `dim`) and
/// each contiguous row of row-major `matrix`, writing
/// `rows = out.len().min(matrix.len() / dim)` results into `out[..rows]` and
/// leaving `out[rows..]` untouched, with zero heap allocation.
///
/// When `query` is empty (`dim == 0`), fills `out` with `+0.0`. For
/// L2-normalized inputs each output equals the cosine similarity. Bit-exact
/// (0 ULP) with [`scalar::cosine_dot_f32_batch`] and [`dot_f32`] across
/// `x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`.
#[inline]
pub fn cosine_dot_f32_batch(query: &[f32], matrix: &[f32], out: &mut [f32]) {
    if out.is_empty() {
        return;
    }
    if query.is_empty() {
        out.fill(0.0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime availability checked immediately above.
            unsafe { x86_64::vector_kernels::cosine_dot_f32_batch(query, matrix, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON runtime availability checked immediately above.
            unsafe { aarch64::vector_kernels::cosine_dot_f32_batch(query, matrix, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::vector_kernels::cosine_dot_f32_batch(query, matrix, out);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar::cosine_dot_f32_batch(query, matrix, out);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod crx_fast {
    use crate::scalar::{
        CRX_ESC_ZEROS, CRX_J_TABLE, crx_decode_hp_row_tail, crx_decode_ll_row_tail, crx_mask_buf,
        crx_med, crx_pk_u64, crx_read_bits_exact, crx_read_gr_slow, crx_read_run_exact,
        crx_state_valid, crx_zz,
    };
    use crate::{CrxBitState, CrxLlRowStream};

    /// Branchless 64-bit MSB-first refill guaranteeing `56 <= *bl <= 63`.
    ///
    /// # Safety
    /// Caller must ensure `*pos + 8` bytes starting at `ptr` are valid for reads and `*bl <= 63`.
    #[inline(always)]
    unsafe fn refill_56(ptr: *const u8, pos: &mut usize, buf: &mut u64, bl: &mut u32) {
        debug_assert!(*bl <= 63);
        // SAFETY: Caller guarantees `ptr.add(*pos..*pos + 8)` is in bounds; unaligned load.
        let word = unsafe { u64::from_be(ptr.add(*pos).cast::<u64>().read_unaligned()) };
        *buf |= word >> *bl;
        *pos += ((63 - *bl) >> 3) as usize;
        *bl |= 56;
    }

    /// Decode a single CRX LL column (plus any RLE run starting at `x`) using exact masked reads.
    /// Returns `Some((next_x, ended_in_run))` or `None` on malformed/truncated input.
    #[cold]
    #[inline(never)]
    fn ll_step_slow(
        src: &[u8],
        st: &mut CrxBitState,
        prev: &[i32],
        out: &mut [i32],
        mut x: usize,
    ) -> Option<(usize, bool)> {
        let pw = out.len();
        st.buf = crx_mask_buf(st.buf, st.bits_left);
        let (l, t, nw, ne) = if x == 0 {
            let t0 = prev[0];
            let ne0 = if pw > 1 { prev[1] } else { t0 };
            (t0, t0, t0, ne0)
        } else {
            let l = out[x - 1];
            let t = prev[x];
            let nw = prev[x - 1];
            let ne = if x + 1 < pw { prev[x + 1] } else { t };
            let mix = u64::from(st.u >> 1) + u64::from(t.abs_diff(nw));
            st.k = crx_pk_u64(st.k, mix);
            (l, t, nw, ne)
        };
        let run = if l == t && t == ne && x + 1 < pw {
            crx_read_run_exact(
                src,
                &mut st.pos,
                &mut st.buf,
                &mut st.bits_left,
                x,
                pw,
                &mut st.sp,
            )?
        } else {
            0
        };
        let pr = if run > 0 {
            out[x..x + run].fill(l);
            x += run;
            if x >= pw {
                return Some((pw, true));
            }
            prev[x]
        } else {
            crx_med(l, t, nw)
        };
        let u = crx_read_gr_slow(src, &mut st.pos, &mut st.buf, &mut st.bits_left, st.k)?;
        st.u = u;
        out[x] = pr.saturating_add(crx_zz(u));
        Some((x + 1, false))
    }

    /// Equivalent to `crx_pk_u64(k, u64::from(u_half) + u64::from(d))` for `1 <= k <= 13`,
    /// `u_half <= u32::MAX >> 1`, and `d < 0x1000_0000`. Avoids `i64` widening, three
    /// threshold shifts, and `0..=15` clamping on the `u -> k` loop-carried path.
    #[inline(always)]
    fn crx_pk_mid(k: u32, u_half: u32, d: u32) -> u32 {
        debug_assert!((1..=13).contains(&k) && u_half <= (u32::MAX >> 1) && d < 0x1000_0000);
        let q = (u_half + d) >> (k - 1);
        let lo = k - u32::from(q == 0);
        let hi = u32::from(q >= 6) + u32::from(q >= 12);
        lo + hi
    }

    #[cfg(test)]
    #[test]
    fn crx_pk_mid_matches_scalar_reference() {
        for k in 1..=13u32 {
            let half = 1u32 << (k - 1);
            let t3 = 3u32 << k;
            let t6 = 6u32 << k;
            let ds = [0, 1, half, t3 - 1, t3, t6, t6 + 1, 0x0FFF_FFFF];
            for d in ds {
                let mut us = vec![0u32, 1, 2, 3, u32::MAX - 1, u32::MAX];
                for base in [half, t3, t6] {
                    let rem = base.saturating_sub(d).saturating_mul(2);
                    for off in [0u32, 1, 2] {
                        us.push(rem.saturating_sub(off));
                        us.push(rem.saturating_add(off));
                    }
                }
                for u in us {
                    let want = crx_pk_u64(k, u64::from(u >> 1) + u64::from(d));
                    assert_eq!(crx_pk_mid(k, u >> 1, d), want, "k={k} u={u} d={d}");
                }
            }
        }
    }

    #[inline(always)]
    fn ll_row_from(
        src: &[u8],
        st: &mut CrxBitState,
        prev: &[i32],
        out: &mut [i32],
        init: i32,
        mut x: usize,
    ) -> bool {
        let pw = out.len();
        if src.len() < 8 || pw < 2 {
            return crx_decode_ll_row_tail(src, st, Some(prev), out, init, x);
        }
        let safe_end = src.len() - 8;
        let lim = pw - 1;
        let sp_ptr = src.as_ptr();
        let pp = prev.as_ptr();

        let mut pos = st.pos;
        let mut bl = st.bits_left;
        let mut buf = crx_mask_buf(st.buf, bl);
        let mut k = st.k;
        let mut u = st.u;
        let mut sp = st.sp;

        if bl < 56 && pos <= safe_end {
            // SAFETY: `pos <= safe_end == src.len() - 8` and `bl < 56 <= 63`.
            unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
        }

        if x == 0 {
            let t0 = prev[0];
            let ne0 = prev[1];
            if t0 != ne0 && bl >= 56 && pos <= safe_end {
                let z = buf.leading_zeros();
                if z < CRX_ESC_ZEROS {
                    let s = buf << z;
                    let u_hi = (s >> (63 - k)) as u32;
                    u = (z.wrapping_sub(1) << k).wrapping_add(u_hi);
                    let need = z + 1 + k;
                    buf <<= need;
                    bl -= need;
                    // SAFETY: `pos <= safe_end` and `need >= 1` ensures `bl <= 63`.
                    unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
                    out[0] = t0.saturating_add(crx_zz(u));
                    x = 1;
                }
            }
            if x == 0 {
                let mut tmp = CrxBitState {
                    pos,
                    buf,
                    bits_left: bl,
                    k,
                    u,
                    sp,
                };
                let Some((nx, ended)) = ll_step_slow(src, &mut tmp, prev, out, 0) else {
                    return false;
                };
                if ended {
                    *st = tmp;
                    return true;
                }
                (pos, buf, bl, k, u, sp, x) =
                    (tmp.pos, tmp.buf, tmp.bits_left, tmp.k, tmp.u, tmp.sp, nx);
                if bl < 56 && pos <= safe_end {
                    // SAFETY: `pos <= safe_end` and `bl < 56 <= 63`.
                    unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
                }
            }
        }

        let mut op = out.as_mut_ptr();
        if x < lim && pos <= safe_end && bl >= 56 {
            // SAFETY: `1 <= x < lim == pw - 1`, `prev.len() >= pw`, `out.len() == pw`.
            let (mut l, mut nw, mut t) = unsafe { (*op.add(x - 1), *pp.add(x - 1), *pp.add(x)) };
            while x < lim && pos <= safe_end {
                // Two-pixel-per-refill fast path for the common `1 <= k <= 13`, `z < 12`,
                // non-RLE, `0 <= l, t, nw < 2^28` interior. Each symbol consumes `1..=27` bits
                // (`<= 54 <= 56` per pair) and each refill advances `cur_p` by `<= 7 <= 8` bytes.
                let fast_lim = lim.min(x + (safe_end - pos) / 4);
                if x + 1 < fast_lim {
                    // SAFETY: `pos <= safe_end < src.len()`.
                    let mut cur_p = unsafe { sp_ptr.add(pos) };
                    let mut u_half = u >> 1;
                    while x + 1 < fast_lim {
                        // SAFETY: `x + 1 < fast_lim <= lim == pw - 1`, so `x + 2 < pw <= prev.len()`.
                        let ne0 = unsafe { *pp.add(x + 1) };
                        let z0 = buf.leading_zeros();
                        if ((t ^ ne0) | (l ^ t)) == 0
                            || z0 >= 12
                            || k.wrapping_sub(1) > 12
                            || ((l | t | nw) as u32) >= 0x1000_0000
                        {
                            break;
                        }
                        k = crx_pk_mid(k, u_half, (t - nw).unsigned_abs());
                        let s0 = buf << z0;
                        let u0_hi = (s0 >> (63 - k)) as u32;
                        u = (z0.wrapping_sub(1) << k).wrapping_add(u0_hi);
                        u_half = u >> 1;
                        let kp1 = k + 1;
                        buf = s0 << kp1;
                        bl -= z0 + kp1;
                        let zz0 = (u_half as i32) ^ -((u & 1) as i32);
                        l = crx_med(l, t, nw).wrapping_add(zz0);
                        // SAFETY: `x < fast_lim < out.len()`.
                        unsafe { *op.add(x) = l };
                        nw = t;
                        t = ne0;
                        x += 1;

                        // SAFETY: `x < fast_lim <= lim == pw - 1`, so `x + 1 < pw <= prev.len()`.
                        let ne1 = unsafe { *pp.add(x + 1) };
                        let z1 = buf.leading_zeros();
                        if ((t ^ ne1) | (l ^ t)) == 0
                            || z1 >= 12
                            || k.wrapping_sub(1) > 12
                            || ((l | t) as u32) >= 0x1000_0000
                        {
                            // SAFETY: `cur_p <= sp_ptr + safe_end` and `29 <= bl <= 63`
                            // (`st.bits_left` may be `64` on entry, consuming `>= 1` bit).
                            unsafe {
                                let word = u64::from_be(cur_p.cast::<u64>().read_unaligned());
                                buf |= word >> bl;
                                cur_p = cur_p.add(((63 - bl) >> 3) as usize);
                                bl |= 56;
                            }
                            break;
                        }
                        k = crx_pk_mid(k, u_half, (t - nw).unsigned_abs());
                        let s1 = buf << z1;
                        let u1_hi = (s1 >> (63 - k)) as u32;
                        u = (z1.wrapping_sub(1) << k).wrapping_add(u1_hi);
                        u_half = u >> 1;
                        let kp1 = k + 1;
                        buf = s1 << kp1;
                        bl -= z1 + kp1;
                        // SAFETY: `cur_p <= sp_ptr + safe_end` and `2 <= bl <= 62`; advancing by
                        // `<= 7 <= 8` bytes keeps `cur_p <= sp_ptr + safe_end` for `x + 1 < fast_lim`.
                        unsafe {
                            let word = u64::from_be(cur_p.cast::<u64>().read_unaligned());
                            buf |= word >> bl;
                            cur_p = cur_p.add(((63 - bl) >> 3) as usize);
                            bl |= 56;
                        }
                        let zz1 = (u_half as i32) ^ -((u & 1) as i32);
                        l = crx_med(l, t, nw).wrapping_add(zz1);
                        // SAFETY: `x < fast_lim < out.len()`.
                        unsafe { *op.add(x) = l };
                        nw = t;
                        t = ne1;
                        x += 1;
                    }
                    // SAFETY: `cur_p` stayed within `sp_ptr..=sp_ptr.add(safe_end)`.
                    pos = unsafe { cur_p.offset_from(sp_ptr) as usize };
                    if x >= lim || pos > safe_end {
                        break;
                    }
                }
                // SAFETY: `x < pw - 1`, so `x + 1 < pw <= prev.len()`.
                let ne = unsafe { *pp.add(x + 1) };
                let z = buf.leading_zeros();
                if (t == ne && l == t) || z >= CRX_ESC_ZEROS {
                    let mut tmp = CrxBitState {
                        pos,
                        buf,
                        bits_left: bl,
                        k,
                        u,
                        sp,
                    };
                    let Some((nx, ended)) = ll_step_slow(src, &mut tmp, prev, out, x) else {
                        return false;
                    };
                    if ended {
                        *st = tmp;
                        return true;
                    }
                    (pos, buf, bl, k, u, sp, x) =
                        (tmp.pos, tmp.buf, tmp.bits_left, tmp.k, tmp.u, tmp.sp, nx);
                    op = out.as_mut_ptr();
                    if x >= lim || pos > safe_end {
                        break;
                    }
                    if bl < 56 {
                        // SAFETY: `pos <= safe_end` and `bl < 56 <= 63`.
                        unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
                    }
                    // SAFETY: `1 <= x < pw - 1`.
                    unsafe {
                        l = *op.add(x - 1);
                        nw = *pp.add(x - 1);
                        t = *pp.add(x);
                    }
                    continue;
                }
                let mix = u64::from(u >> 1) + u64::from(t.abs_diff(nw));
                k = crx_pk_u64(k, mix);
                let s = buf << z;
                let u_hi = (s >> (63 - k)) as u32;
                u = (z.wrapping_sub(1) << k).wrapping_add(u_hi);
                let kp1 = k + 1;
                buf = s << kp1;
                bl -= z + kp1;
                // SAFETY: `pos <= safe_end`, `bl` was `>= 56`, `1 <= z + kp1 <= 56` so `bl <= 63`.
                unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
                let pr = crx_med(l, t, nw);
                l = pr.saturating_add(crx_zz(u));
                // SAFETY: `x < pw == out.len()`.
                unsafe { *op.add(x) = l };
                nw = t;
                t = ne;
                x += 1;
            }
        }

        // Fast final column `x == pw - 1` (never enters RLE).
        if x == lim && bl >= 56 && pos <= safe_end {
            let z = buf.leading_zeros();
            if z < CRX_ESC_ZEROS {
                // SAFETY: `1 <= lim == pw - 1 < pw`.
                let (l, nw, t) = unsafe { (*op.add(lim - 1), *pp.add(lim - 1), *pp.add(lim)) };
                let mix = u64::from(u >> 1) + u64::from(t.abs_diff(nw));
                k = crx_pk_u64(k, mix);
                let s = buf << z;
                let u_hi = (s >> (63 - k)) as u32;
                u = (z.wrapping_sub(1) << k).wrapping_add(u_hi);
                let need = z + 1 + k;
                buf <<= need;
                bl -= need;
                // SAFETY: `lim < pw == out.len()`.
                unsafe { *op.add(lim) = crx_med(l, t, nw).saturating_add(crx_zz(u)) };
                k = crx_pk_u64(k, u64::from(u));
                *st = CrxBitState {
                    pos,
                    buf: crx_mask_buf(buf, bl),
                    bits_left: bl,
                    k,
                    u,
                    sp,
                };
                return true;
            }
        }

        *st = CrxBitState {
            pos,
            buf: crx_mask_buf(buf, bl),
            bits_left: bl,
            k,
            u,
            sp,
        };
        crx_decode_ll_row_tail(src, st, Some(prev), out, init, x)
    }

    #[inline(always)]
    pub(crate) fn decode_ll_row(
        src: &[u8],
        st: &mut CrxBitState,
        prev: &[i32],
        out: &mut [i32],
        init: i32,
    ) -> bool {
        let pw = out.len();
        if !crx_state_valid(src, st) || (!prev.is_empty() && prev.len() < pw) {
            return false;
        }
        if prev.is_empty() {
            return crx_decode_ll_row_tail(src, st, None, out, init, 0);
        }
        ll_row_from(src, st, &prev[..pw], out, init, 0)
    }

    #[inline(always)]
    pub(crate) fn decode_ll_row_pair(
        a: CrxLlRowStream<'_>,
        b: CrxLlRowStream<'_>,
        init: i32,
    ) -> bool {
        let pw = a.out.len();
        if pw != b.out.len()
            || pw < 4
            || a.prev.len() < pw
            || b.prev.len() < pw
            || a.src.len() < 8
            || b.src.len() < 8
            || !crx_state_valid(a.src, a.state)
            || !crx_state_valid(b.src, b.state)
        {
            return decode_ll_row(a.src, a.state, a.prev, a.out, init)
                && decode_ll_row(b.src, b.state, b.prev, b.out, init);
        }
        let prev0 = &a.prev[..pw];
        let prev1 = &b.prev[..pw];
        let Some((mut x0, mut end0)) = ll_step_slow(a.src, a.state, prev0, a.out, 0) else {
            return false;
        };
        let Some((mut x1, mut end1)) = ll_step_slow(b.src, b.state, prev1, b.out, 0) else {
            return false;
        };

        let lim = pw - 1;
        let safe0 = a.src.len() - 8;
        let safe1 = b.src.len() - 8;
        let (sp0, pp0, mut op0) = (a.src.as_ptr(), prev0.as_ptr(), a.out.as_mut_ptr());
        let (sp1, pp1, mut op1) = (b.src.as_ptr(), prev1.as_ptr(), b.out.as_mut_ptr());

        let (mut pos0, mut buf0, mut bl0, mut k0, mut u0, mut r0) = (
            a.state.pos,
            a.state.buf,
            a.state.bits_left,
            a.state.k,
            a.state.u,
            a.state.sp,
        );
        let (mut pos1, mut buf1, mut bl1, mut k1, mut u1, mut r1) = (
            b.state.pos,
            b.state.buf,
            b.state.bits_left,
            b.state.k,
            b.state.u,
            b.state.sp,
        );

        if bl0 < 56 && pos0 <= safe0 {
            // SAFETY: `pos0 <= safe0 == a.src.len() - 8` and `bl0 < 56 <= 63`.
            unsafe { refill_56(sp0, &mut pos0, &mut buf0, &mut bl0) };
        }
        if bl1 < 56 && pos1 <= safe1 {
            // SAFETY: `pos1 <= safe1 == b.src.len() - 8` and `bl1 < 56 <= 63`.
            unsafe { refill_56(sp1, &mut pos1, &mut buf1, &mut bl1) };
        }

        if x0 < lim && x1 < lim && pos0 <= safe0 && pos1 <= safe1 && bl0 >= 56 && bl1 >= 56 {
            // SAFETY: `1 <= x0, x1 < lim == pw - 1`.
            let (mut l0, mut nw0, mut t0) =
                unsafe { (*op0.add(x0 - 1), *pp0.add(x0 - 1), *pp0.add(x0)) };
            // SAFETY: `1 <= x1 < lim == pw - 1`.
            let (mut l1, mut nw1, mut t1) =
                unsafe { (*op1.add(x1 - 1), *pp1.add(x1 - 1), *pp1.add(x1)) };

            while x0 < lim && x1 < lim && pos0 <= safe0 && pos1 <= safe1 {
                // SAFETY: `x0, x1 < pw - 1`, so `x0 + 1, x1 + 1 < pw`.
                let (ne0, ne1) = unsafe { (*pp0.add(x0 + 1), *pp1.add(x1 + 1)) };
                let z0 = buf0.leading_zeros();
                let z1 = buf1.leading_zeros();
                let slow0 = (t0 == ne0 && l0 == t0) || z0 >= CRX_ESC_ZEROS;
                let slow1 = (t1 == ne1 && l1 == t1) || z1 >= CRX_ESC_ZEROS;
                if slow0 || slow1 {
                    if slow0 {
                        let mut tmp = CrxBitState {
                            pos: pos0,
                            buf: buf0,
                            bits_left: bl0,
                            k: k0,
                            u: u0,
                            sp: r0,
                        };
                        let Some((nx, e)) = ll_step_slow(a.src, &mut tmp, prev0, a.out, x0) else {
                            return false;
                        };
                        (pos0, buf0, bl0, k0, u0, r0, x0, end0) =
                            (tmp.pos, tmp.buf, tmp.bits_left, tmp.k, tmp.u, tmp.sp, nx, e);
                        op0 = a.out.as_mut_ptr();
                        if x0 < lim && pos0 <= safe0 {
                            if bl0 < 56 {
                                // SAFETY: `pos0 <= safe0` and `bl0 < 56 <= 63`.
                                unsafe { refill_56(sp0, &mut pos0, &mut buf0, &mut bl0) };
                            }
                            // SAFETY: `1 <= x0 < pw - 1`.
                            unsafe {
                                l0 = *op0.add(x0 - 1);
                                nw0 = *pp0.add(x0 - 1);
                                t0 = *pp0.add(x0);
                            }
                        }
                    }
                    if slow1 {
                        let mut tmp = CrxBitState {
                            pos: pos1,
                            buf: buf1,
                            bits_left: bl1,
                            k: k1,
                            u: u1,
                            sp: r1,
                        };
                        let Some((nx, e)) = ll_step_slow(b.src, &mut tmp, prev1, b.out, x1) else {
                            return false;
                        };
                        (pos1, buf1, bl1, k1, u1, r1, x1, end1) =
                            (tmp.pos, tmp.buf, tmp.bits_left, tmp.k, tmp.u, tmp.sp, nx, e);
                        op1 = b.out.as_mut_ptr();
                        if x1 < lim && pos1 <= safe1 {
                            if bl1 < 56 {
                                // SAFETY: `pos1 <= safe1` and `bl1 < 56 <= 63`.
                                unsafe { refill_56(sp1, &mut pos1, &mut buf1, &mut bl1) };
                            }
                            // SAFETY: `1 <= x1 < pw - 1`.
                            unsafe {
                                l1 = *op1.add(x1 - 1);
                                nw1 = *pp1.add(x1 - 1);
                                t1 = *pp1.add(x1);
                            }
                        }
                    }
                    continue;
                }

                // Interleave two independent Golomb-Rice + MED + refill chains for ILP.
                let mix0 = u64::from(u0 >> 1) + u64::from(t0.abs_diff(nw0));
                let mix1 = u64::from(u1 >> 1) + u64::from(t1.abs_diff(nw1));
                k0 = crx_pk_u64(k0, mix0);
                k1 = crx_pk_u64(k1, mix1);
                let s0 = buf0 << z0;
                let s1 = buf1 << z1;
                u0 = (z0.wrapping_sub(1) << k0).wrapping_add((s0 >> (63 - k0)) as u32);
                u1 = (z1.wrapping_sub(1) << k1).wrapping_add((s1 >> (63 - k1)) as u32);
                let need0 = z0 + 1 + k0;
                let need1 = z1 + 1 + k1;
                buf0 <<= need0;
                buf1 <<= need1;
                bl0 -= need0;
                bl1 -= need1;
                // SAFETY: `pos0 <= safe0`, `pos1 <= safe1`, `1 <= need0, need1 <= 56`, `bl <= 63`.
                unsafe {
                    refill_56(sp0, &mut pos0, &mut buf0, &mut bl0);
                    refill_56(sp1, &mut pos1, &mut buf1, &mut bl1);
                }
                l0 = crx_med(l0, t0, nw0).saturating_add(crx_zz(u0));
                l1 = crx_med(l1, t1, nw1).saturating_add(crx_zz(u1));
                // SAFETY: `x0, x1 < pw`.
                unsafe {
                    *op0.add(x0) = l0;
                    *op1.add(x1) = l1;
                }
                nw0 = t0;
                t0 = ne0;
                nw1 = t1;
                t1 = ne1;
                x0 += 1;
                x1 += 1;
            }
        }

        *a.state = CrxBitState {
            pos: pos0,
            buf: crx_mask_buf(buf0, bl0),
            bits_left: bl0,
            k: k0,
            u: u0,
            sp: r0,
        };
        *b.state = CrxBitState {
            pos: pos1,
            buf: crx_mask_buf(buf1, bl1),
            bits_left: bl1,
            k: k1,
            u: u1,
            sp: r1,
        };
        let ok0 = end0 || ll_row_from(a.src, a.state, prev0, a.out, init, x0);
        ok0 && (end1 || ll_row_from(b.src, b.state, prev1, b.out, init, x1))
    }

    #[inline(always)]
    fn read_run_fast(
        src: &[u8],
        safe_end: usize,
        bs: &mut (usize, u64, u32),
        x: usize,
        pw: usize,
        sp: &mut u32,
    ) -> Option<usize> {
        let (pos, buf, bl) = bs;
        let ptr = src.as_ptr();
        // Caller guarantees `*bl >= 56` on entry.
        let b0 = *buf >> 63;
        *buf <<= 1;
        *bl -= 1;
        if b0 == 0 {
            return Some(0);
        }
        let mut run = 1usize;
        while x + run < pw {
            if *bl < 16 {
                if *pos <= safe_end {
                    // SAFETY: `*pos <= safe_end == src.len() - 8` and `*bl < 16 <= 63`.
                    unsafe { refill_56(ptr, pos, buf, bl) };
                } else {
                    *buf = crx_mask_buf(*buf, *bl);
                    let bit = crx_read_bits_exact(src, pos, buf, bl, 1)?;
                    if bit != 0 {
                        run += 1usize << CRX_J_TABLE[*sp as usize];
                        if x + run <= pw && *sp < 31 {
                            *sp += 1;
                        }
                        if x + run >= pw {
                            return Some(pw - x);
                        }
                        continue;
                    }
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
            let bit = *buf >> 63;
            *buf <<= 1;
            *bl -= 1;
            if bit != 0 {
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
                    run += (*buf >> (64 - jb)) as usize;
                    *buf <<= jb;
                    *bl -= jb;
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
    pub(crate) fn decode_hp_row(
        src: &[u8],
        st: &mut CrxBitState,
        ctx_prev: &[u8],
        ctx_cur: &mut [u8],
        out: &mut [i32],
        has_prev: bool,
    ) -> bool {
        let pw = out.len();
        if !crx_state_valid(src, st) || ctx_cur.len() < pw || (has_prev && ctx_prev.len() < pw) {
            return false;
        }
        if !has_prev || pw < 2 || src.len() < 8 {
            let cp = has_prev.then(|| &ctx_prev[..pw]);
            return crx_decode_hp_row_tail(src, st, cp, &mut ctx_cur[..pw], out, 0);
        }

        let cp_slice = &ctx_prev[..pw];
        let cc_slice = &mut ctx_cur[..pw];
        let safe_end = src.len() - 8;
        let lim = pw - 1;
        let sp_ptr = src.as_ptr();
        let cpp = cp_slice.as_ptr();
        let ccp = cc_slice.as_mut_ptr();
        let op = out.as_mut_ptr();

        let mut pos = st.pos;
        let mut bl = st.bits_left;
        let mut buf = crx_mask_buf(st.buf, bl);
        let mut k = st.k;
        let mut sp = st.sp;

        if bl < 56 && pos <= safe_end {
            // SAFETY: `pos <= safe_end == src.len() - 8` and `bl < 56 <= 63`.
            unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
        }

        let mut x = 0usize;
        // At `x == 0`, `l == t == prev[0]`, so seeding `prev_nz = cp[0]` matches `x == 0` RLE.
        let mut c_t = cp_slice[0];
        let mut prev_nz = c_t;

        while x < lim && pos <= safe_end && bl >= 56 {
            // SAFETY: `x < lim == pw - 1`, so `x + 1 < pw == cp_slice.len()`.
            let c_ne = unsafe { *cpp.add(x + 1) };
            if ((prev_nz | c_t | c_ne) & 0x80) != 0 {
                let z = buf.leading_zeros();
                if z < CRX_ESC_ZEROS {
                    let s = buf << z;
                    let ur = (z.wrapping_sub(1) << k).wrapping_add((s >> (63 - k)) as u32);
                    // `ur < ((1 << k) >> 1)` iff `z == 0 && k != 0 && bit 62 of buf == 0`.
                    let dec = u32::from(((buf >> 62) == 2) & (k != 0));
                    let inc = u32::from(z > 2) + u32::from(z > 5);
                    let need = z + 1 + k;
                    buf <<= need;
                    bl -= need;
                    // SAFETY: `pos <= safe_end`, `bl` was `>= 56`, `1 <= need <= 56` so `bl <= 63`.
                    unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
                    let nk = (k - dec + inc).min(15);
                    k = nk + u32::from(u32::from(c_ne & 0x0F) >= nk + 2);
                    prev_nz = u8::from(ur != 0) << 7;
                    // SAFETY: `x < pw`.
                    unsafe {
                        *op.add(x) = crx_zz(ur);
                        *ccp.add(x) = (k as u8) | prev_nz;
                    }
                    c_t = c_ne;
                    x += 1;
                    continue;
                }
                let Some(ur) = crx_read_gr_slow(src, &mut pos, &mut buf, &mut bl, k) else {
                    return false;
                };
                if bl < 56 && pos <= safe_end {
                    // SAFETY: `pos <= safe_end` and `bl < 56 <= 63`.
                    unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
                }
                let nk = crx_pk_u64(k, u64::from(ur));
                k = nk + u32::from(u32::from(c_ne & 0x0F) >= nk + 2);
                prev_nz = u8::from(ur != 0) << 7;
                // SAFETY: `x < pw`.
                unsafe {
                    *op.add(x) = crx_zz(ur);
                    *ccp.add(x) = (k as u8) | prev_nz;
                }
                c_t = c_ne;
                x += 1;
                continue;
            }

            // RLE mode (`l == 0 && t == 0 && ne == 0 && x + 1 < pw`).
            let mut bs = (pos, buf, bl);
            let Some(run) = read_run_fast(src, safe_end, &mut bs, x, pw, &mut sp) else {
                return false;
            };
            (pos, buf, bl) = bs;
            if run > 0 {
                // SAFETY: `read_run_fast` guarantees `x + run <= pw`.
                unsafe {
                    core::ptr::write_bytes(op.add(x), 0, run);
                    core::ptr::write_bytes(ccp.add(x), 0, run);
                }
                x += run;
                if x >= pw {
                    break;
                }
            }
            if bl < 56 && pos <= safe_end {
                // SAFETY: `pos <= safe_end` and `bl < 56 <= 63`.
                unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
            }
            let z = buf.leading_zeros();
            let (ur, nk) = if bl >= 56 && z < CRX_ESC_ZEROS {
                let s = buf << z;
                let ur = (z.wrapping_sub(1) << k).wrapping_add((s >> (63 - k)) as u32);
                let dec = u32::from(((buf >> 62) == 2) & (k != 0));
                let inc = u32::from(z > 2) + u32::from(z > 5);
                let need = z + 1 + k;
                buf <<= need;
                bl -= need;
                if pos <= safe_end {
                    // SAFETY: `pos <= safe_end` and `1 <= need <= 56` ensures `bl <= 63`.
                    unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
                }
                (ur, (k - dec + inc).min(15))
            } else {
                let Some(ur) = crx_read_gr_slow(src, &mut pos, &mut buf, &mut bl, k) else {
                    return false;
                };
                if bl < 56 && pos <= safe_end {
                    // SAFETY: `pos <= safe_end` and `bl < 56 <= 63`.
                    unsafe { refill_56(sp_ptr, &mut pos, &mut buf, &mut bl) };
                }
                (ur, crx_pk_u64(k, u64::from(ur)))
            };
            if x + 1 < pw {
                // SAFETY: `x + 1 < pw == cp_slice.len()`.
                let next_c = unsafe { *cpp.add(x + 1) };
                k = nk + u32::from(u32::from(next_c & 0x0F) >= nk + 2);
                c_t = next_c;
            } else {
                k = nk;
            }
            // `ur < (1 << 21)`, so `ur + 1 >= 1` and `crx_zz(ur + 1) != 0`.
            prev_nz = 0x80;
            // SAFETY: `x < pw`.
            unsafe {
                *op.add(x) = crx_zz(ur + 1);
                *ccp.add(x) = (k as u8) | 0x80;
            }
            x += 1;
        }

        // Fast final column `x == pw - 1` (never enters RLE, no `kt[x + 1]` bump).
        if x == lim && bl >= 56 {
            let z = buf.leading_zeros();
            if z < CRX_ESC_ZEROS {
                let s = buf << z;
                let ur = (z.wrapping_sub(1) << k).wrapping_add((s >> (63 - k)) as u32);
                let dec = u32::from(((buf >> 62) == 2) & (k != 0));
                let inc = u32::from(z > 2) + u32::from(z > 5);
                let need = z + 1 + k;
                buf <<= need;
                bl -= need;
                k = (k - dec + inc).min(15);
                // SAFETY: `lim < pw`.
                unsafe {
                    *op.add(lim) = crx_zz(ur);
                    *ccp.add(lim) = (k as u8) | (u8::from(ur != 0) << 7);
                }
                x = pw;
            }
        }

        *st = CrxBitState {
            pos,
            buf: crx_mask_buf(buf, bl),
            bits_left: bl,
            k,
            u: st.u,
            sp,
        };
        if x >= pw {
            true
        } else {
            crx_decode_hp_row_tail(src, st, Some(cp_slice), cc_slice, out, x)
        }
    }
}
