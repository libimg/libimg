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
