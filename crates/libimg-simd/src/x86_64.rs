//! `x86_64` AVX2+FMA and SSE4.2 SIMD kernels.
//!
//! Callers must verify runtime CPU support (`is_x86_feature_detected!`) before entering the
//! `#[target_feature]` functions in [`avx2`] and [`sse42`]. Every pointer operation uses
//! unaligned loads/stores (`loadu`/`storeu`) with explicit bounds proofs against slice lengths.

use crate::SimdBorder;
use crate::scalar::{
    self, INV_255, INV_SRGB_SLOPE, L2S_POLY, LINEAR_TO_SRGB_KNEE, S2L_POLY, SRGB_OFFSET,
    SRGB_SLOPE, SRGB_TO_LINEAR_KNEE, is_symmetric_odd,
};

/// `x86_64` AVX2 + FMA kernels (256-bit `ymm` registers).
pub(crate) mod avx2 {
    use core::arch::x86_64::*;

    use super::{
        INV_255, INV_SRGB_SLOPE, L2S_POLY, LINEAR_TO_SRGB_KNEE, S2L_POLY, SRGB_OFFSET, SRGB_SLOPE,
        SRGB_TO_LINEAR_KNEE, SimdBorder, is_symmetric_odd, scalar,
    };

    /// Quantize 8 `f32` lanes into 8 `i32` lanes in `0..=255` with `[0.0, 1.0]` clamping,
    /// `NaN -> 0`, and exact ties-away-from-zero rounding (`f32::round`).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn quantize_unorm8_x8(v: __m256) -> __m256i {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let scale = _mm256_set1_ps(255.0);
        let half = _mm256_set1_ps(0.5);
        // `maxps(v, 0.0)` selects second operand `0.0` when `v` is NaN or `<= 0.0` (incl. `-0.0`).
        let clamped = _mm256_min_ps(_mm256_max_ps(v, zero), one);
        let scaled = _mm256_mul_ps(clamped, scale);
        let floored = _mm256_floor_ps(scaled);
        // Exact by Sterbenz's lemma for all `scaled` in `[0.0, 255.0]`.
        let frac = _mm256_sub_ps(scaled, floored);
        let round_up = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(frac, half));
        _mm256_sub_epi32(_mm256_cvttps_epi32(floored), round_up)
    }

    /// Pack 4 vectors of 8 `i32` in `0..=255` (8 RGBA pixels = 32 channels) into 32 `u8` lanes
    /// in original pixel order.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn pack_u32_to_u8_x32(q0: __m256i, q1: __m256i, q2: __m256i, q3: __m256i) -> __m256i {
        let p01 = _mm256_packus_epi32(q0, q1);
        let p23 = _mm256_packus_epi32(q2, q3);
        let packed = _mm256_packus_epi16(p01, p23);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        _mm256_permutevar8x32_epi32(packed, perm)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rgba_u8_to_f32(src: &[u8], dst: &mut [[f32; 4]]) {
        let n = dst.len().min(src.len() / 4);
        let inv = _mm256_set1_ps(INV_255);
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= src.len() / 4` and `n <= dst.len()`, so `src` has at least
            // 32 readable bytes at `i * 4` and `dst` has at least 32 writable `f32`s at `i * 4`.
            // All loads and stores are unaligned (`loadu`/`storeu`).
            unsafe {
                let b0 = _mm_loadu_si128(src_ptr.add(i * 4).cast::<__m128i>());
                let b1 = _mm_loadu_si128(src_ptr.add(i * 4 + 16).cast::<__m128i>());

                let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b0)), inv);
                let f1 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(b0))),
                    inv,
                );
                let f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b1)), inv);
                let f3 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(b1))),
                    inv,
                );

                let out = dst_ptr.add(i * 4);
                _mm256_storeu_ps(out, f0);
                _mm256_storeu_ps(out.add(8), f1);
                _mm256_storeu_ps(out.add(16), f2);
                _mm256_storeu_ps(out.add(24), f3);
            }
            i += 8;
        }

        while i + 2 <= n {
            // SAFETY: `i + 2 <= n`, so `src` has 8 readable bytes at `i * 4` and `dst` has 8
            // writable `f32`s at `i * 4`. `_mm_loadl_epi64` reads exactly 8 bytes unaligned.
            unsafe {
                let b = _mm_loadl_epi64(src_ptr.add(i * 4).cast::<__m128i>());
                let f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)), inv);
                _mm256_storeu_ps(dst_ptr.add(i * 4), f);
            }
            i += 2;
        }

        if i < n {
            scalar::rgba_u8_to_f32(&src[i * 4..n * 4], &mut dst[i..n]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rgb_u8_to_rgba_f32(src: &[u8], dst: &mut [[f32; 4]]) {
        let n = dst.len().min(src.len() / 3);
        let inv = _mm256_set1_ps(INV_255);
        let shuf = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        let alpha_ff = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;

        // Two 16-byte loads at `i * 3` and `i * 3 + 12` span `28` bytes; `i + 10 <= n` guarantees
        // `i * 3 + 28 <= (n - 10) * 3 + 28 = n * 3 - 2 < n * 3 <= src.len()` (zero over-read).
        while i + 10 <= n {
            // SAFETY: `i * 3 + 28 <= n * 3 <= src.len()` and `i + 8 < n <= dst.len()`, so both
            // 16-byte unaligned loads stay strictly within `src` and all four 8-`f32` unaligned
            // stores stay within `dst`.
            unsafe {
                let raw0 = _mm_loadu_si128(src_ptr.add(i * 3).cast::<__m128i>());
                let raw1 = _mm_loadu_si128(src_ptr.add(i * 3 + 12).cast::<__m128i>());
                let rgba0 = _mm_or_si128(_mm_shuffle_epi8(raw0, shuf), alpha_ff);
                let rgba1 = _mm_or_si128(_mm_shuffle_epi8(raw1, shuf), alpha_ff);

                let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(rgba0)), inv);
                let f1 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(rgba0))),
                    inv,
                );
                let f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(rgba1)), inv);
                let f3 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(rgba1))),
                    inv,
                );

                let out = dst_ptr.add(i * 4);
                _mm256_storeu_ps(out, f0);
                _mm256_storeu_ps(out.add(8), f1);
                _mm256_storeu_ps(out.add(16), f2);
                _mm256_storeu_ps(out.add(24), f3);
            }
            i += 8;
        }

        if i < n {
            scalar::rgb_u8_to_rgba_f32(&src[i * 3..n * 3], &mut dst[i..n]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rgba_f32_to_u8(src: &[[f32; 4]], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 4);
        let src_ptr = src.as_ptr().cast::<f32>();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= src.len()` and `n <= dst.len() / 4`, so 32 readable `f32`s
            // exist at `src_ptr + i * 4` and 32 writable bytes exist at `dst_ptr + i * 4`.
            unsafe {
                let inp = src_ptr.add(i * 4);
                let q0 = quantize_unorm8_x8(_mm256_loadu_ps(inp));
                let q1 = quantize_unorm8_x8(_mm256_loadu_ps(inp.add(8)));
                let q2 = quantize_unorm8_x8(_mm256_loadu_ps(inp.add(16)));
                let q3 = quantize_unorm8_x8(_mm256_loadu_ps(inp.add(24)));
                let bytes = pack_u32_to_u8_x32(q0, q1, q2, q3);
                _mm256_storeu_si256(dst_ptr.add(i * 4).cast::<__m256i>(), bytes);
            }
            i += 8;
        }

        while i + 2 <= n {
            // SAFETY: `i + 2 <= n`, so 8 readable `f32`s exist at `src_ptr + i * 4` and 8
            // writable bytes exist at `dst_ptr + i * 4`. `_mm_storel_epi64` writes 8 bytes.
            unsafe {
                let q = quantize_unorm8_x8(_mm256_loadu_ps(src_ptr.add(i * 4)));
                let lo = _mm256_castsi256_si128(q);
                let hi = _mm256_extracti128_si256::<1>(q);
                let u16s = _mm_packus_epi32(lo, hi);
                let u8s = _mm_packus_epi16(u16s, u16s);
                _mm_storel_epi64(dst_ptr.add(i * 4).cast::<__m128i>(), u8s);
            }
            i += 2;
        }

        if i < n {
            scalar::rgba_f32_to_u8(&src[i..n], &mut dst[i * 4..n * 4]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rgba_f32_to_rgb_u8(src: &[[f32; 4]], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 3);
        let src_ptr = src.as_ptr().cast::<f32>();
        let dst_ptr = dst.as_mut_ptr();
        let shuf = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, //
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
        );
        let mut i = 0usize;

        // Writing two overlapping 16-byte stores at `i * 3` and `i * 3 + 12` touches 28 bytes;
        // `i + 10 <= n` guarantees `i * 3 + 28 <= n * 3 - 2 < n * 3 <= dst.len()`, and the 4
        // trailing scratch bytes at `i * 3 + 24..i * 3 + 28` are overwritten by the next step
        // or the scalar tail.
        while i + 10 <= n {
            // SAFETY: `i + 8 < n <= src.len()` (32 readable `f32`s) and `i * 3 + 28 <= n * 3 <=
            // dst.len()` (both 16-byte unaligned stores strictly within `dst[..n * 3]`).
            unsafe {
                let inp = src_ptr.add(i * 4);
                let q0 = quantize_unorm8_x8(_mm256_loadu_ps(inp));
                let q1 = quantize_unorm8_x8(_mm256_loadu_ps(inp.add(8)));
                let q2 = quantize_unorm8_x8(_mm256_loadu_ps(inp.add(16)));
                let q3 = quantize_unorm8_x8(_mm256_loadu_ps(inp.add(24)));
                let rgba = pack_u32_to_u8_x32(q0, q1, q2, q3);
                let rgb = _mm256_shuffle_epi8(rgba, shuf);
                let lo = _mm256_castsi256_si128(rgb);
                let hi = _mm256_extracti128_si256::<1>(rgb);
                _mm_storeu_si128(dst_ptr.add(i * 3).cast::<__m128i>(), lo);
                _mm_storeu_si128(dst_ptr.add(i * 3 + 12).cast::<__m128i>(), hi);
            }
            i += 8;
        }

        if i < n {
            scalar::rgba_f32_to_rgb_u8(&src[i..n], &mut dst[i * 3..n * 3]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gain_bias_rgba_f32(
        pixels: &mut [[f32; 4]],
        gain: [f32; 4],
        bias: [f32; 4],
    ) {
        let n = pixels.len();
        let g = _mm256_setr_ps(
            gain[0], gain[1], gain[2], gain[3], gain[0], gain[1], gain[2], gain[3],
        );
        let b = _mm256_setr_ps(
            bias[0], bias[1], bias[2], bias[3], bias[0], bias[1], bias[2], bias[3],
        );
        let ptr = pixels.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n == pixels.len()`, so 32 contiguous `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                _mm256_storeu_ps(p, _mm256_fmadd_ps(_mm256_loadu_ps(p), g, b));
                _mm256_storeu_ps(p.add(8), _mm256_fmadd_ps(_mm256_loadu_ps(p.add(8)), g, b));
                _mm256_storeu_ps(p.add(16), _mm256_fmadd_ps(_mm256_loadu_ps(p.add(16)), g, b));
                _mm256_storeu_ps(p.add(24), _mm256_fmadd_ps(_mm256_loadu_ps(p.add(24)), g, b));
            }
            i += 8;
        }

        while i + 2 <= n {
            // SAFETY: `i + 2 <= n == pixels.len()`, so 8 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                _mm256_storeu_ps(p, _mm256_fmadd_ps(_mm256_loadu_ps(p), g, b));
            }
            i += 2;
        }

        if i < n {
            let g128 = _mm256_castps256_ps128(g);
            let b128 = _mm256_castps256_ps128(b);
            // SAFETY: `i < n` with `i + 1 == n`, so 4 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                _mm_storeu_ps(p, _mm_fmadd_ps(_mm_loadu_ps(p), g128, b128));
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn color_matrix_3x3_rgba_f32(pixels: &mut [[f32; 4]], matrix: [[f32; 3]; 3]) {
        let n = pixels.len();
        let c0 = _mm256_setr_ps(
            matrix[0][0],
            matrix[1][0],
            matrix[2][0],
            0.0,
            matrix[0][0],
            matrix[1][0],
            matrix[2][0],
            0.0,
        );
        let c1 = _mm256_setr_ps(
            matrix[0][1],
            matrix[1][1],
            matrix[2][1],
            0.0,
            matrix[0][1],
            matrix[1][1],
            matrix[2][1],
            0.0,
        );
        let c2 = _mm256_setr_ps(
            matrix[0][2],
            matrix[1][2],
            matrix[2][2],
            0.0,
            matrix[0][2],
            matrix[1][2],
            matrix[2][2],
            0.0,
        );
        let ptr = pixels.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n == pixels.len()`, so 16 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                let v0 = _mm256_loadu_ps(p);
                let v1 = _mm256_loadu_ps(p.add(8));

                let r0 = _mm256_permute_ps::<0x00>(v0);
                let g0 = _mm256_permute_ps::<0x55>(v0);
                let b0 = _mm256_permute_ps::<0xAA>(v0);
                let rgb0 = _mm256_fmadd_ps(b0, c2, _mm256_fmadd_ps(g0, c1, _mm256_mul_ps(r0, c0)));
                _mm256_storeu_ps(p, _mm256_blend_ps::<0b1000_1000>(rgb0, v0));

                let r1 = _mm256_permute_ps::<0x00>(v1);
                let g1 = _mm256_permute_ps::<0x55>(v1);
                let b1 = _mm256_permute_ps::<0xAA>(v1);
                let rgb1 = _mm256_fmadd_ps(b1, c2, _mm256_fmadd_ps(g1, c1, _mm256_mul_ps(r1, c0)));
                _mm256_storeu_ps(p.add(8), _mm256_blend_ps::<0b1000_1000>(rgb1, v1));
            }
            i += 4;
        }

        while i + 2 <= n {
            // SAFETY: `i + 2 <= n == pixels.len()`, so 8 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                let v = _mm256_loadu_ps(p);
                let r = _mm256_permute_ps::<0x00>(v);
                let g = _mm256_permute_ps::<0x55>(v);
                let b = _mm256_permute_ps::<0xAA>(v);
                let rgb = _mm256_fmadd_ps(b, c2, _mm256_fmadd_ps(g, c1, _mm256_mul_ps(r, c0)));
                _mm256_storeu_ps(p, _mm256_blend_ps::<0b1000_1000>(rgb, v));
            }
            i += 2;
        }

        if i < n {
            scalar::color_matrix_3x3_rgba_f32(&mut pixels[i..n], matrix);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn affine_4x4_rgba_f32(
        pixels: &mut [[f32; 4]],
        matrix: [[f32; 4]; 4],
        bias: [f32; 4],
    ) {
        let n = pixels.len();
        let c0 = _mm256_setr_ps(
            matrix[0][0],
            matrix[1][0],
            matrix[2][0],
            matrix[3][0],
            matrix[0][0],
            matrix[1][0],
            matrix[2][0],
            matrix[3][0],
        );
        let c1 = _mm256_setr_ps(
            matrix[0][1],
            matrix[1][1],
            matrix[2][1],
            matrix[3][1],
            matrix[0][1],
            matrix[1][1],
            matrix[2][1],
            matrix[3][1],
        );
        let c2 = _mm256_setr_ps(
            matrix[0][2],
            matrix[1][2],
            matrix[2][2],
            matrix[3][2],
            matrix[0][2],
            matrix[1][2],
            matrix[2][2],
            matrix[3][2],
        );
        let c3 = _mm256_setr_ps(
            matrix[0][3],
            matrix[1][3],
            matrix[2][3],
            matrix[3][3],
            matrix[0][3],
            matrix[1][3],
            matrix[2][3],
            matrix[3][3],
        );
        let bv = _mm256_setr_ps(
            bias[0], bias[1], bias[2], bias[3], bias[0], bias[1], bias[2], bias[3],
        );
        let ptr = pixels.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n == pixels.len()`, so 16 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                let v0 = _mm256_loadu_ps(p);
                let v1 = _mm256_loadu_ps(p.add(8));

                let acc0 = _mm256_fmadd_ps(_mm256_permute_ps::<0x00>(v0), c0, bv);
                let acc0 = _mm256_fmadd_ps(_mm256_permute_ps::<0x55>(v0), c1, acc0);
                let acc0 = _mm256_fmadd_ps(_mm256_permute_ps::<0xAA>(v0), c2, acc0);
                let acc0 = _mm256_fmadd_ps(_mm256_permute_ps::<0xFF>(v0), c3, acc0);
                _mm256_storeu_ps(p, acc0);

                let acc1 = _mm256_fmadd_ps(_mm256_permute_ps::<0x00>(v1), c0, bv);
                let acc1 = _mm256_fmadd_ps(_mm256_permute_ps::<0x55>(v1), c1, acc1);
                let acc1 = _mm256_fmadd_ps(_mm256_permute_ps::<0xAA>(v1), c2, acc1);
                let acc1 = _mm256_fmadd_ps(_mm256_permute_ps::<0xFF>(v1), c3, acc1);
                _mm256_storeu_ps(p.add(8), acc1);
            }
            i += 4;
        }

        while i + 2 <= n {
            // SAFETY: `i + 2 <= n == pixels.len()`, so 8 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                let v = _mm256_loadu_ps(p);
                let acc = _mm256_fmadd_ps(_mm256_permute_ps::<0x00>(v), c0, bv);
                let acc = _mm256_fmadd_ps(_mm256_permute_ps::<0x55>(v), c1, acc);
                let acc = _mm256_fmadd_ps(_mm256_permute_ps::<0xAA>(v), c2, acc);
                let acc = _mm256_fmadd_ps(_mm256_permute_ps::<0xFF>(v), c3, acc);
                _mm256_storeu_ps(p, acc);
            }
            i += 2;
        }

        if i < n {
            scalar::affine_4x4_rgba_f32(&mut pixels[i..n], matrix, bias);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn masked_lerp_rgba_f32(
        dst: &mut [[f32; 4]],
        src: &[[f32; 4]],
        alpha: &[f32],
    ) {
        let n = dst.len().min(src.len()).min(alpha.len());
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let dst_ptr = dst.as_mut_ptr().cast::<f32>();
        let src_ptr = src.as_ptr().cast::<f32>();
        let mut i = 0usize;

        while i + 2 <= n {
            let a = _mm256_set_m128(_mm_set1_ps(alpha[i + 1]), _mm_set1_ps(alpha[i]));
            // SAFETY: `i + 2 <= n <= dst.len().min(src.len())`, so 8 `f32`s are in bounds in
            // both `dst` and `src` at offset `i * 4`.
            unsafe {
                let dp = dst_ptr.add(i * 4);
                let sp = src_ptr.add(i * 4);
                let d = _mm256_loadu_ps(dp);
                let s = _mm256_loadu_ps(sp);
                let lerp = _mm256_fmadd_ps(a, _mm256_sub_ps(s, d), d);
                // Exact endpoint preservation: `take_src` selects `s` bit-identically on `a >= 1.0`,
                // and `keep_dst` selects `d` bit-identically on `a <= 0.0` or `a.is_nan()` even
                // when the unselected operand contains `NaN`/`+-Inf`.
                let take_src = _mm256_cmp_ps::<_CMP_GE_OQ>(a, one);
                let keep_dst = _mm256_cmp_ps::<_CMP_NGT_UQ>(a, zero);
                let out = _mm256_blendv_ps(_mm256_blendv_ps(lerp, s, take_src), d, keep_dst);
                _mm256_storeu_ps(dp, out);
            }
            i += 2;
        }

        if i < n {
            scalar::masked_lerp_rgba_f32(&mut dst[i..n], &src[i..n], &alpha[i..n]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn alpha_u8_to_f32_scan(src: &[u8], dst: &mut [f32]) -> (bool, bool) {
        let n = src.len().min(dst.len());
        let inv = _mm256_set1_ps(INV_255);
        let mut or_vec = _mm_setzero_si128();
        let mut and_vec = _mm_set1_epi8(-1);
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n <= src.len().min(dst.len())`, so 16 readable bytes exist at
            // `src_ptr + i` and 16 writable `f32`s exist at `dst_ptr + i`.
            unsafe {
                let b = _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>());
                or_vec = _mm_or_si128(or_vec, b);
                and_vec = _mm_and_si128(and_vec, b);

                let lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)), inv);
                let hi = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(b))),
                    inv,
                );
                _mm256_storeu_ps(dst_ptr.add(i), lo);
                _mm256_storeu_ps(dst_ptr.add(i + 8), hi);
            }
            i += 16;
        }

        let mut all_zero = _mm_testz_si128(or_vec, or_vec) != 0;
        let mut all_max = _mm_testc_si128(and_vec, _mm_set1_epi8(-1)) != 0;

        if i < n {
            let (tz, tm) = scalar::alpha_u8_to_f32_scan(&src[i..n], &mut dst[i..n]);
            all_zero &= tz;
            all_max &= tm;
        }
        (all_zero, all_max)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn convolve_h_clamped_one(
        src_ptr: *const f32,
        src_len: usize,
        x: usize,
        radius: isize,
        kernel: &[f32],
    ) -> __m128 {
        let max_x = (src_len - 1) as isize;
        let xi = x as isize;
        let mut acc = _mm_setzero_ps();
        for (ki, &w) in kernel.iter().enumerate() {
            let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
            // SAFETY: `sx` is clamped to `0..src_len`, so 4 `f32`s at `src_ptr + sx * 4` are valid.
            let px = unsafe { _mm_loadu_ps(src_ptr.add(sx * 4)) };
            acc = _mm_fmadd_ps(px, _mm_set1_ps(w), acc);
        }
        acc
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn convolve_h_rgba_f32(
        src_row: &[[f32; 4]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
    ) {
        let n = src_row.len().min(dst_row.len());
        if n == 0 {
            return;
        }
        if kernel.is_empty() {
            dst_row[..n].fill([0.0; 4]);
            return;
        }

        let klen = kernel.len();
        let left = klen / 2;
        let right = klen - 1 - left;
        let radius = left as isize;
        let src_len = src_row.len();
        let src_ptr = src_row.as_ptr().cast::<f32>();
        let dst_ptr = dst_row.as_mut_ptr().cast::<f32>();

        // If the row is too narrow for any unclamped interior pixel, evaluate every pixel with clamping.
        if src_len <= left + right || n <= left {
            for x in 0..n {
                // SAFETY: `src_ptr` covers `src_len >= n > 0` pixels and `x < n <= dst_row.len()`.
                unsafe {
                    let acc = convolve_h_clamped_one(src_ptr, src_len, x, radius, kernel);
                    _mm_storeu_ps(dst_ptr.add(x * 4), acc);
                }
            }
            return;
        }

        let interior_end = n.min(src_len - right);

        for x in 0..left {
            // SAFETY: `x < left < n <= dst_row.len()` and `src_len > 0`.
            unsafe {
                let acc = convolve_h_clamped_one(src_ptr, src_len, x, radius, kernel);
                _mm_storeu_ps(dst_ptr.add(x * 4), acc);
            }
        }

        let mut x = left;
        if is_symmetric_odd(kernel) {
            let center_w = _mm256_set1_ps(kernel[left]);
            while x + 4 <= interior_end {
                // SAFETY: For all `k in 0..left`, `base = x - left >= 0`, and the highest tap
                // accesses `(x - left + (klen - 1)) + 3 = x + right + 3 < interior_end + right
                // <= src_len`, so both 8-`f32` loads are strictly in bounds of `src_row`; `x + 4
                // <= n <= dst_row.len()` keeps both 8-`f32` stores in bounds of `dst_row`.
                unsafe {
                    let c_ptr = src_ptr.add(x * 4);
                    let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(c_ptr), center_w);
                    let mut acc1 = _mm256_mul_ps(_mm256_loadu_ps(c_ptr.add(8)), center_w);
                    let base = x - left;
                    for (k, &wk) in kernel[..left].iter().enumerate() {
                        let w = _mm256_set1_ps(wk);
                        let lp = src_ptr.add((base + k) * 4);
                        let rp = src_ptr.add((base + (klen - 1 - k)) * 4);
                        let s0 = _mm256_add_ps(_mm256_loadu_ps(lp), _mm256_loadu_ps(rp));
                        let s1 =
                            _mm256_add_ps(_mm256_loadu_ps(lp.add(8)), _mm256_loadu_ps(rp.add(8)));
                        acc0 = _mm256_fmadd_ps(s0, w, acc0);
                        acc1 = _mm256_fmadd_ps(s1, w, acc1);
                    }
                    let dp = dst_ptr.add(x * 4);
                    _mm256_storeu_ps(dp, acc0);
                    _mm256_storeu_ps(dp.add(8), acc1);
                }
                x += 4;
            }
            while x + 2 <= interior_end {
                // SAFETY: `x >= left` and `x + 1 + right < interior_end + right <= src_len`;
                // `x + 2 <= n <= dst_row.len()`.
                unsafe {
                    let mut acc = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(x * 4)), center_w);
                    let base = x - left;
                    for (k, &wk) in kernel[..left].iter().enumerate() {
                        let w = _mm256_set1_ps(wk);
                        let lp = src_ptr.add((base + k) * 4);
                        let rp = src_ptr.add((base + (klen - 1 - k)) * 4);
                        let sum = _mm256_add_ps(_mm256_loadu_ps(lp), _mm256_loadu_ps(rp));
                        acc = _mm256_fmadd_ps(sum, w, acc);
                    }
                    _mm256_storeu_ps(dst_ptr.add(x * 4), acc);
                }
                x += 2;
            }
        } else {
            while x + 4 <= interior_end {
                // SAFETY: `x >= left` and `x + 3 + right < interior_end + right <= src_len`;
                // `x + 4 <= n <= dst_row.len()`.
                unsafe {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let base = x - left;
                    for (ki, &wk) in kernel.iter().enumerate() {
                        let w = _mm256_set1_ps(wk);
                        let sp = src_ptr.add((base + ki) * 4);
                        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(sp), w, acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(8)), w, acc1);
                    }
                    let dp = dst_ptr.add(x * 4);
                    _mm256_storeu_ps(dp, acc0);
                    _mm256_storeu_ps(dp.add(8), acc1);
                }
                x += 4;
            }
            while x + 2 <= interior_end {
                // SAFETY: `x >= left` and `x + 1 + right < interior_end + right <= src_len`;
                // `x + 2 <= n <= dst_row.len()`.
                unsafe {
                    let mut acc = _mm256_setzero_ps();
                    let base = x - left;
                    for (ki, &wk) in kernel.iter().enumerate() {
                        let w = _mm256_set1_ps(wk);
                        let sp = src_ptr.add((base + ki) * 4);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(sp), w, acc);
                    }
                    _mm256_storeu_ps(dst_ptr.add(x * 4), acc);
                }
                x += 2;
            }
        }

        while x < interior_end {
            // SAFETY: `x >= left` and `x + right < interior_end + right <= src_len`;
            // `x < n <= dst_row.len()`.
            unsafe {
                let mut acc = _mm_setzero_ps();
                let base = x - left;
                for (ki, &wk) in kernel.iter().enumerate() {
                    let px = _mm_loadu_ps(src_ptr.add((base + ki) * 4));
                    acc = _mm_fmadd_ps(px, _mm_set1_ps(wk), acc);
                }
                _mm_storeu_ps(dst_ptr.add(x * 4), acc);
            }
            x += 1;
        }

        for xr in interior_end..n {
            // SAFETY: `xr < n <= dst_row.len()` and `src_len > 0`.
            unsafe {
                let acc = convolve_h_clamped_one(src_ptr, src_len, xr, radius, kernel);
                _mm_storeu_ps(dst_ptr.add(xr * 4), acc);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn convolve_v_row_rgba_f32(
        src_rows: &[&[[f32; 4]]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
    ) {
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
        let kslice = &kernel[..taps];
        let dst_ptr = dst_row.as_mut_ptr().cast::<f32>();
        let mut x = 0usize;

        if is_symmetric_odd(kslice) {
            let mid = taps / 2;
            let cw = _mm256_set1_ps(kslice[mid]);
            let mid_ptr = src_rows[mid].as_ptr().cast::<f32>();
            while x + 4 <= n {
                let off = x * 4;
                // SAFETY: `x + 4 <= n`, and `n <= row.len()` for every `row` in `src_rows[..taps]`
                // as well as `n <= dst_row.len()`, so 16 `f32`s are readable/writable at `off`.
                unsafe {
                    let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(mid_ptr.add(off)), cw);
                    let mut acc1 = _mm256_mul_ps(_mm256_loadu_ps(mid_ptr.add(off + 8)), cw);
                    for k in 0..mid {
                        let w = _mm256_set1_ps(kslice[k]);
                        let tp = src_rows[k].as_ptr().cast::<f32>().add(off);
                        let bp = src_rows[taps - 1 - k].as_ptr().cast::<f32>().add(off);
                        let s0 = _mm256_add_ps(_mm256_loadu_ps(tp), _mm256_loadu_ps(bp));
                        let s1 =
                            _mm256_add_ps(_mm256_loadu_ps(tp.add(8)), _mm256_loadu_ps(bp.add(8)));
                        acc0 = _mm256_fmadd_ps(s0, w, acc0);
                        acc1 = _mm256_fmadd_ps(s1, w, acc1);
                    }
                    _mm256_storeu_ps(dst_ptr.add(off), acc0);
                    _mm256_storeu_ps(dst_ptr.add(off + 8), acc1);
                }
                x += 4;
            }
            while x + 2 <= n {
                let off = x * 4;
                // SAFETY: `x + 2 <= n`, so 8 `f32`s are valid at `off` in all rows and `dst_row`.
                unsafe {
                    let mut acc = _mm256_mul_ps(_mm256_loadu_ps(mid_ptr.add(off)), cw);
                    for k in 0..mid {
                        let w = _mm256_set1_ps(kslice[k]);
                        let tp = src_rows[k].as_ptr().cast::<f32>().add(off);
                        let bp = src_rows[taps - 1 - k].as_ptr().cast::<f32>().add(off);
                        acc = _mm256_fmadd_ps(
                            _mm256_add_ps(_mm256_loadu_ps(tp), _mm256_loadu_ps(bp)),
                            w,
                            acc,
                        );
                    }
                    _mm256_storeu_ps(dst_ptr.add(off), acc);
                }
                x += 2;
            }
        } else {
            while x + 4 <= n {
                let off = x * 4;
                // SAFETY: `x + 4 <= n`, so 16 `f32`s are valid at `off` in all rows and `dst_row`.
                unsafe {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    for (k, &wk) in kslice.iter().enumerate() {
                        let w = _mm256_set1_ps(wk);
                        let rp = src_rows[k].as_ptr().cast::<f32>().add(off);
                        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(rp), w, acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(8)), w, acc1);
                    }
                    _mm256_storeu_ps(dst_ptr.add(off), acc0);
                    _mm256_storeu_ps(dst_ptr.add(off + 8), acc1);
                }
                x += 4;
            }
            while x + 2 <= n {
                let off = x * 4;
                // SAFETY: `x + 2 <= n`, so 8 `f32`s are valid at `off` in all rows and `dst_row`.
                unsafe {
                    let mut acc = _mm256_setzero_ps();
                    for (k, &wk) in kslice.iter().enumerate() {
                        let w = _mm256_set1_ps(wk);
                        let rp = src_rows[k].as_ptr().cast::<f32>().add(off);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(rp), w, acc);
                    }
                    _mm256_storeu_ps(dst_ptr.add(off), acc);
                }
                x += 2;
            }
        }

        while x < n {
            let off = x * 4;
            // SAFETY: `x < n`, so 4 `f32`s are valid at `off` in all rows and `dst_row`.
            unsafe {
                let mut acc = _mm_setzero_ps();
                for (k, &wk) in kslice.iter().enumerate() {
                    let rp = src_rows[k].as_ptr().cast::<f32>().add(off);
                    acc = _mm_fmadd_ps(_mm_loadu_ps(rp), _mm_set1_ps(wk), acc);
                }
                _mm_storeu_ps(dst_ptr.add(off), acc);
            }
            x += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn convolve_h_border_rgba_f32(
        src_row: &[[f32; 4]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
        border: SimdBorder,
    ) {
        scalar::convolve_h_border_with_clamped(src_row, dst_row, kernel, border, |s, d, k| {
            // SAFETY: Caller of `convolve_h_border_rgba_f32` guarantees AVX2 and FMA support.
            unsafe { convolve_h_rgba_f32(s, d, k) };
        });
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn accum_tap(
        acc: __m128,
        src_ptr: *const f32,
        src_len: usize,
        idx: u32,
        w: f32,
    ) -> __m128 {
        let i = idx as usize;
        if i < src_len {
            // SAFETY: `i < src_len`, so 4 readable `f32`s exist at `src_ptr + i * 4`.
            let px = unsafe { _mm_loadu_ps(src_ptr.add(i * 4)) };
            _mm_fmadd_ps(px, _mm_set1_ps(w), acc)
        } else {
            acc
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn resample_h_rgba_f32(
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
        let src_ptr = src_row.as_ptr().cast::<f32>();
        let dst_ptr = dst_row.as_mut_ptr().cast::<f32>();
        let total = n * taps_per_pixel;
        let idxs = &tap_indices[..total];
        let ws = &tap_weights[..total];

        match taps_per_pixel {
            2 => {
                let mut x = 0usize;
                while x + 2 <= n {
                    let b = x * 2;
                    let i0 = idxs[b] as usize;
                    let i1 = idxs[b + 1] as usize;
                    let i2 = idxs[b + 2] as usize;
                    let i3 = idxs[b + 3] as usize;
                    if i0 < src_len && i1 < src_len && i2 < src_len && i3 < src_len {
                        // SAFETY: `i0..i3 < src_len` and `x + 2 <= n <= dst_row.len()`, so each
                        // 4-`f32` load and both 4-`f32` stores are strictly in bounds.
                        unsafe {
                            let p0 = _mm_loadu_ps(src_ptr.add(i0 * 4));
                            let p1 = _mm_loadu_ps(src_ptr.add(i1 * 4));
                            let p2 = _mm_loadu_ps(src_ptr.add(i2 * 4));
                            let p3 = _mm_loadu_ps(src_ptr.add(i3 * 4));
                            let o0 = _mm_fmadd_ps(
                                p1,
                                _mm_set1_ps(ws[b + 1]),
                                _mm_mul_ps(p0, _mm_set1_ps(ws[b])),
                            );
                            let o1 = _mm_fmadd_ps(
                                p3,
                                _mm_set1_ps(ws[b + 3]),
                                _mm_mul_ps(p2, _mm_set1_ps(ws[b + 2])),
                            );
                            _mm_storeu_ps(dst_ptr.add(x * 4), o0);
                            _mm_storeu_ps(dst_ptr.add((x + 1) * 4), o1);
                        }
                    } else {
                        for dx in 0..2 {
                            let bd = (x + dx) * 2;
                            // SAFETY: `src_ptr` covers `src_len` pixels and `x + dx < n`.
                            unsafe {
                                let acc =
                                    accum_tap(_mm_setzero_ps(), src_ptr, src_len, idxs[bd], ws[bd]);
                                let acc =
                                    accum_tap(acc, src_ptr, src_len, idxs[bd + 1], ws[bd + 1]);
                                _mm_storeu_ps(dst_ptr.add((x + dx) * 4), acc);
                            }
                        }
                    }
                    x += 2;
                }
                if x < n {
                    let b = x * 2;
                    // SAFETY: `src_ptr` covers `src_len` pixels and `x < n <= dst_row.len()`.
                    unsafe {
                        let acc = accum_tap(_mm_setzero_ps(), src_ptr, src_len, idxs[b], ws[b]);
                        let acc = accum_tap(acc, src_ptr, src_len, idxs[b + 1], ws[b + 1]);
                        _mm_storeu_ps(dst_ptr.add(x * 4), acc);
                    }
                }
            }
            4 => {
                for x in 0..n {
                    let b = x * 4;
                    let i0 = idxs[b] as usize;
                    let i1 = idxs[b + 1] as usize;
                    let i2 = idxs[b + 2] as usize;
                    let i3 = idxs[b + 3] as usize;
                    if i0 < src_len && i1 < src_len && i2 < src_len && i3 < src_len {
                        // SAFETY: `i0..i3 < src_len` and `x < n <= dst_row.len()`.
                        unsafe {
                            let a0 = _mm_fmadd_ps(
                                _mm_loadu_ps(src_ptr.add(i1 * 4)),
                                _mm_set1_ps(ws[b + 1]),
                                _mm_mul_ps(_mm_loadu_ps(src_ptr.add(i0 * 4)), _mm_set1_ps(ws[b])),
                            );
                            let a1 = _mm_fmadd_ps(
                                _mm_loadu_ps(src_ptr.add(i3 * 4)),
                                _mm_set1_ps(ws[b + 3]),
                                _mm_mul_ps(
                                    _mm_loadu_ps(src_ptr.add(i2 * 4)),
                                    _mm_set1_ps(ws[b + 2]),
                                ),
                            );
                            _mm_storeu_ps(dst_ptr.add(x * 4), _mm_add_ps(a0, a1));
                        }
                    } else {
                        let mut acc = _mm_setzero_ps();
                        for k in 0..4 {
                            // SAFETY: `accum_tap` bounds-checks `idx` against `src_len`.
                            acc =
                                unsafe { accum_tap(acc, src_ptr, src_len, idxs[b + k], ws[b + k]) };
                        }
                        // SAFETY: `x < n <= dst_row.len()`.
                        unsafe { _mm_storeu_ps(dst_ptr.add(x * 4), acc) };
                    }
                }
            }
            6 => {
                for x in 0..n {
                    let b = x * 6;
                    let mut a0 = _mm_setzero_ps();
                    let mut a1 = _mm_setzero_ps();
                    // SAFETY: `accum_tap` bounds-checks every tap against `src_len`, and
                    // `x < n <= dst_row.len()`.
                    unsafe {
                        a0 = accum_tap(a0, src_ptr, src_len, idxs[b], ws[b]);
                        a0 = accum_tap(a0, src_ptr, src_len, idxs[b + 1], ws[b + 1]);
                        a0 = accum_tap(a0, src_ptr, src_len, idxs[b + 2], ws[b + 2]);
                        a1 = accum_tap(a1, src_ptr, src_len, idxs[b + 3], ws[b + 3]);
                        a1 = accum_tap(a1, src_ptr, src_len, idxs[b + 4], ws[b + 4]);
                        a1 = accum_tap(a1, src_ptr, src_len, idxs[b + 5], ws[b + 5]);
                        _mm_storeu_ps(dst_ptr.add(x * 4), _mm_add_ps(a0, a1));
                    }
                }
            }
            _ => {
                for x in 0..n {
                    let b = x * taps_per_pixel;
                    let mut acc = _mm_setzero_ps();
                    for k in 0..taps_per_pixel {
                        let idx = idxs[b + k] as usize;
                        if idx < src_len {
                            // SAFETY: `idx < src_len`, so 4 `f32`s are readable at `idx * 4`.
                            let px = unsafe { _mm_loadu_ps(src_ptr.add(idx * 4)) };
                            acc = _mm_fmadd_ps(px, _mm_set1_ps(ws[b + k]), acc);
                        }
                    }
                    // SAFETY: `x < n <= dst_row.len()`, so 4 `f32`s are writable at `x * 4`.
                    unsafe { _mm_storeu_ps(dst_ptr.add(x * 4), acc) };
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn resample_v_fixed<const T: usize>(
        ptrs: [*const f32; T],
        ws: [f32; T],
        dst_ptr: *mut f32,
        n: usize,
    ) {
        let mut wv = [_mm256_setzero_ps(); T];
        for k in 0..T {
            wv[k] = _mm256_set1_ps(ws[k]);
        }
        let mut x = 0usize;
        while x + 4 <= n {
            let off = x * 4;
            // SAFETY: Caller guarantees every `ptrs[k]` and `dst_ptr` has at least `n * 4` valid
            // `f32`s, and `x + 4 <= n`.
            unsafe {
                let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(ptrs[0].add(off)), wv[0]);
                let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(ptrs[0].add(off + 8)), wv[0]);
                for k in 1..T {
                    let rp = ptrs[k].add(off);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(rp), wv[k], a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(8)), wv[k], a1);
                }
                _mm256_storeu_ps(dst_ptr.add(off), a0);
                _mm256_storeu_ps(dst_ptr.add(off + 8), a1);
            }
            x += 4;
        }
        while x + 2 <= n {
            let off = x * 4;
            // SAFETY: `x + 2 <= n`, so 8 `f32`s are valid at `off` in all rows and `dst_ptr`.
            unsafe {
                let mut a = _mm256_mul_ps(_mm256_loadu_ps(ptrs[0].add(off)), wv[0]);
                for k in 1..T {
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(ptrs[k].add(off)), wv[k], a);
                }
                _mm256_storeu_ps(dst_ptr.add(off), a);
            }
            x += 2;
        }
        if x < n {
            let off = x * 4;
            // SAFETY: `x < n`, so 4 `f32`s are valid at `off` in all rows and `dst_ptr`.
            unsafe {
                let mut a = _mm_mul_ps(_mm_loadu_ps(ptrs[0].add(off)), _mm_set1_ps(ws[0]));
                for k in 1..T {
                    a = _mm_fmadd_ps(_mm_loadu_ps(ptrs[k].add(off)), _mm_set1_ps(ws[k]), a);
                }
                _mm_storeu_ps(dst_ptr.add(off), a);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn resample_v_row_rgba_f32(
        src_rows: &[&[[f32; 4]]],
        dst_row: &mut [[f32; 4]],
        weights: &[f32],
    ) {
        let taps = src_rows.len().min(weights.len());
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
        if n == 0 {
            return;
        }
        let dst_ptr = dst_row.as_mut_ptr().cast::<f32>();
        let rp = |k: usize| src_rows[k].as_ptr().cast::<f32>();
        match taps {
            1 => {
                // SAFETY: `n <= src_rows[0].len()` and `n <= dst_row.len()`.
                unsafe { resample_v_fixed([rp(0)], [weights[0]], dst_ptr, n) };
            }
            2 => {
                // SAFETY: `n <= src_rows[0..2]` lengths and `n <= dst_row.len()`.
                unsafe { resample_v_fixed([rp(0), rp(1)], [weights[0], weights[1]], dst_ptr, n) };
            }
            4 => {
                // SAFETY: `n <= src_rows[0..4]` lengths and `n <= dst_row.len()`.
                unsafe {
                    resample_v_fixed(
                        [rp(0), rp(1), rp(2), rp(3)],
                        [weights[0], weights[1], weights[2], weights[3]],
                        dst_ptr,
                        n,
                    )
                };
            }
            6 => {
                // SAFETY: `n <= src_rows[0..6]` lengths and `n <= dst_row.len()`.
                unsafe {
                    resample_v_fixed(
                        [rp(0), rp(1), rp(2), rp(3), rp(4), rp(5)],
                        [
                            weights[0], weights[1], weights[2], weights[3], weights[4], weights[5],
                        ],
                        dst_ptr,
                        n,
                    )
                };
            }
            _ => {
                // SAFETY: Caller guarantees AVX2 and FMA support.
                unsafe { convolve_v_row_rgba_f32(src_rows, dst_row, weights) };
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn horner8_x8(t: __m256, c: &[__m256; 8]) -> __m256 {
        let mut acc = c[7];
        acc = _mm256_fmadd_ps(acc, t, c[6]);
        acc = _mm256_fmadd_ps(acc, t, c[5]);
        acc = _mm256_fmadd_ps(acc, t, c[4]);
        acc = _mm256_fmadd_ps(acc, t, c[3]);
        acc = _mm256_fmadd_ps(acc, t, c[2]);
        acc = _mm256_fmadd_ps(acc, t, c[1]);
        _mm256_fmadd_ps(acc, t, c[0])
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn srgb_to_linear_rgba_f32(pixels: &mut [[f32; 4]]) {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let knee = _mm256_set1_ps(SRGB_TO_LINEAR_KNEE);
        let inv_slope = _mm256_set1_ps(INV_SRGB_SLOPE);
        let offset = _mm256_set1_ps(SRGB_OFFSET);
        let c = S2L_POLY.map(|v| _mm256_set1_ps(v));

        let (chunks, tail) = pixels.as_chunks_mut::<2>();
        for chunk in chunks {
            let p = chunk.as_mut_ptr().cast::<f32>();
            // SAFETY: `chunk` is `&mut [[f32; 4]; 2]`, so 8 `f32`s are valid at `p`.
            let v = unsafe { _mm256_loadu_ps(p) };
            // Ordered `> 1.0` catches finite HDR and `+Inf` on RGB lanes (bits 0..2, 4..6).
            if (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, one)) & 0b0111_0111) != 0 {
                scalar::srgb_to_linear_rgba_f32(chunk);
                continue;
            }
            // `maxps(v, 0.0)` maps `NaN`, `-Inf`, `-0.0`, and `<= 0.0` to `+0.0`.
            let pos = _mm256_max_ps(v, zero);
            let lin = _mm256_mul_ps(pos, inv_slope);
            let u = _mm256_add_ps(pos, offset);
            let t = _mm256_sqrt_ps(u);
            let curve = _mm256_min_ps(_mm256_mul_ps(_mm256_mul_ps(u, u), horner8_x8(t, &c)), one);
            let rgb = _mm256_blendv_ps(curve, lin, _mm256_cmp_ps::<_CMP_LE_OQ>(pos, knee));
            let out = _mm256_blend_ps::<0b1000_1000>(rgb, v);
            // SAFETY: `chunk` has 8 writable `f32`s at `p` and was not reborrowed on this branch.
            unsafe { _mm256_storeu_ps(p, out) };
        }
        if !tail.is_empty() {
            scalar::srgb_to_linear_rgba_f32(tail);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn linear_to_srgb_rgba_f32(pixels: &mut [[f32; 4]]) {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let knee = _mm256_set1_ps(LINEAR_TO_SRGB_KNEE);
        let slope = _mm256_set1_ps(SRGB_SLOPE);
        let c = L2S_POLY.map(|v| _mm256_set1_ps(v));

        let (chunks, tail) = pixels.as_chunks_mut::<2>();
        for chunk in chunks {
            let p = chunk.as_mut_ptr().cast::<f32>();
            // SAFETY: `chunk` is `&mut [[f32; 4]; 2]`, so 8 `f32`s are valid at `p`.
            let v = unsafe { _mm256_loadu_ps(p) };
            if (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, one)) & 0b0111_0111) != 0 {
                scalar::linear_to_srgb_rgba_f32(chunk);
                continue;
            }
            let pos = _mm256_max_ps(v, zero);
            let lin = _mm256_mul_ps(pos, slope);
            let t = _mm256_sqrt_ps(_mm256_sqrt_ps(pos));
            let curve = _mm256_min_ps(horner8_x8(t, &c), one);
            let rgb = _mm256_blendv_ps(curve, lin, _mm256_cmp_ps::<_CMP_LE_OQ>(pos, knee));
            let out = _mm256_blend_ps::<0b1000_1000>(rgb, v);
            // SAFETY: `chunk` has 8 writable `f32`s at `p` and was not reborrowed on this branch.
            unsafe { _mm256_storeu_ps(p, out) };
        }
        if !tail.is_empty() {
            scalar::linear_to_srgb_rgba_f32(tail);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn bayer_unpack_12be_u16(src: &[u8], dst: &mut [u16]) {
        let max_src_px = (src.len() / 3) * 2 + usize::from(src.len() % 3 >= 2);
        let n = dst.len().min(max_src_px);
        let shuf = _mm256_setr_epi8(
            1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10, 1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7,
            10, 9, 11, 10,
        );
        let mask12 = _mm256_set1_epi16(0x0FFF);
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        let mut src_off = 0usize;

        while i + 16 <= n && src_off + 28 <= src.len() {
            // SAFETY: `src_off + 28 <= src.len()` guarantees `src[src_off..src_off + 16]` and
            // `src[src_off + 12..src_off + 28]` are readable; `i + 16 <= n <= dst.len()` guarantees
            // `dst[i..i + 16]` (32 bytes) is writable. All loads/stores are unaligned.
            unsafe {
                let lo = _mm_loadu_si128(src_ptr.add(src_off).cast::<__m128i>());
                let hi = _mm_loadu_si128(src_ptr.add(src_off + 12).cast::<__m128i>());
                let raw = _mm256_set_m128i(hi, lo);
                let v = _mm256_shuffle_epi8(raw, shuf);
                let even = _mm256_srli_epi16::<4>(v);
                let odd = _mm256_and_si256(v, mask12);
                let out = _mm256_blend_epi16::<0xAA>(even, odd);
                _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), out);
            }
            i += 16;
            src_off += 24;
        }

        if i < n {
            scalar::bayer_unpack_12be_u16(&src[src_off..], &mut dst[i..n]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn bayer_normalize_row_u16_to_f32(
        src: &[u16],
        dst: &mut [f32],
        black: [f32; 2],
        inv_span: [f32; 2],
        wb: [f32; 2],
    ) {
        if !(wb[0] >= 0.0 && wb[0].is_sign_positive() && wb[1] >= 0.0 && wb[1].is_sign_positive()) {
            scalar::bayer_normalize_row_u16_to_f32(src, dst, black, inv_span, wb);
            return;
        }
        let n = src.len().min(dst.len());
        let vb = _mm256_setr_ps(
            black[0], black[1], black[0], black[1], black[0], black[1], black[0], black[1],
        );
        let vi = _mm256_setr_ps(
            inv_span[0],
            inv_span[1],
            inv_span[0],
            inv_span[1],
            inv_span[0],
            inv_span[1],
            inv_span[0],
            inv_span[1],
        );
        let vw = _mm256_setr_ps(wb[0], wb[1], wb[0], wb[1], wb[0], wb[1], wb[0], wb[1]);
        let zero = _mm256_setzero_ps();
        let fmax = _mm256_set1_ps(f32::MAX);
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;

        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= min(src.len(), dst.len())`, so `src` has 16 readable bytes at
            // `i` and `dst` has 8 writable `f32`s (32 bytes) at `i`. Loads/stores are unaligned.
            unsafe {
                let s = _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>());
                let raw = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(s));
                // `maxps(x, 0.0)` maps `<= 0.0` (incl. `-0.0`) and `NaN` to `+0.0`.
                let lin = _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(raw, vb), vi), zero);
                // With `lin >= 0.0` and `wb >= 0.0`, `val` is finite `>= 0.0`, `+Inf`, or `NaN`;
                // `minps(val, f32::MAX)` returns `f32::MAX` for both `+Inf` and `NaN`.
                let val = _mm256_min_ps(_mm256_mul_ps(lin, vw), fmax);
                _mm256_storeu_ps(dst_ptr.add(i), val);
            }
            i += 8;
        }

        if i < n {
            // `i` is a multiple of 8, so the even/odd phase alignment is preserved.
            scalar::bayer_normalize_row_u16_to_f32(&src[i..n], &mut dst[i..n], black, inv_span, wb);
        }
    }

    /// # Safety
    /// - Caller must ensure AVX2 and FMA are enabled.
    /// - `n_vec` must be a multiple of 8 with `rows[k].len() >= n_vec + 4` for all `k in 0..5`.
    /// - `dst_bytes` must be valid for unaligned writes of `n_vec * 16` bytes and non-overlapping
    ///   with every slice in `rows`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bayer_mhc_develop_row_core<
        const ROW_IS_RED: bool,
        const EVEN_IS_CHROMA: bool,
        const CLAMP: bool,
    >(
        rows: [&[f32]; 5],
        dst_bytes: *mut u8,
        n_vec: usize,
        matrix: [[f32; 3]; 3],
    ) {
        let pm2 = rows[0].as_ptr();
        let pm1 = rows[1].as_ptr();
        let p0 = rows[2].as_ptr();
        let pp1 = rows[3].as_ptr();
        let pp2 = rows[4].as_ptr();

        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let half = _mm256_set1_ps(0.5);
        let c_0125 = _mm256_set1_ps(0.125);
        let c_01875 = _mm256_set1_ps(0.1875);

        let m00 = _mm256_set1_ps(matrix[0][0]);
        let m01 = _mm256_set1_ps(matrix[0][1]);
        let m02 = _mm256_set1_ps(matrix[0][2]);
        let m10 = _mm256_set1_ps(matrix[1][0]);
        let m11 = _mm256_set1_ps(matrix[1][1]);
        let m12 = _mm256_set1_ps(matrix[1][2]);
        let m20 = _mm256_set1_ps(matrix[2][0]);
        let m21 = _mm256_set1_ps(matrix[2][1]);
        let m22 = _mm256_set1_ps(matrix[2][2]);

        let mut x = 0usize;
        while x < n_vec {
            // SAFETY: `x + 8 <= n_vec` and `rows[k].len() >= n_vec + 4`, so offsets `x..x + 12`
            // are in bounds for every row slice; all loads are unaligned.
            let (hm2, hm1, c, hp1, hp2, vm2, vm1, vp1, vp2, d_ul, d_ur, d_dl, d_dr) = unsafe {
                (
                    _mm256_loadu_ps(p0.add(x)),
                    _mm256_loadu_ps(p0.add(x + 1)),
                    _mm256_loadu_ps(p0.add(x + 2)),
                    _mm256_loadu_ps(p0.add(x + 3)),
                    _mm256_loadu_ps(p0.add(x + 4)),
                    _mm256_loadu_ps(pm2.add(x + 2)),
                    _mm256_loadu_ps(pm1.add(x + 2)),
                    _mm256_loadu_ps(pp1.add(x + 2)),
                    _mm256_loadu_ps(pp2.add(x + 2)),
                    _mm256_loadu_ps(pm1.add(x + 1)),
                    _mm256_loadu_ps(pm1.add(x + 3)),
                    _mm256_loadu_ps(pp1.add(x + 1)),
                    _mm256_loadu_ps(pp1.add(x + 3)),
                )
            };

            let h_avg = _mm256_mul_ps(half, _mm256_add_ps(hm1, hp1));
            let v_avg = _mm256_mul_ps(half, _mm256_add_ps(vm1, vp1));
            let h_diff = _mm256_add_ps(_mm256_sub_ps(c, hm2), _mm256_sub_ps(c, hp2));
            let v_diff = _mm256_add_ps(_mm256_sub_ps(c, vm2), _mm256_sub_ps(c, vp2));
            let lap = _mm256_add_ps(h_diff, v_diff);

            let g_at_c = _mm256_fmadd_ps(
                c_0125,
                lap,
                _mm256_mul_ps(half, _mm256_add_ps(h_avg, v_avg)),
            );
            let d_top = _mm256_mul_ps(half, _mm256_add_ps(d_ul, d_ur));
            let d_bot = _mm256_mul_ps(half, _mm256_add_ps(d_dl, d_dr));
            let opp_at_c = _mm256_fmadd_ps(
                c_01875,
                lap,
                _mm256_mul_ps(half, _mm256_add_ps(d_top, d_bot)),
            );

            let diag_diff = _mm256_add_ps(
                _mm256_add_ps(_mm256_sub_ps(c, d_ul), _mm256_sub_ps(c, d_ur)),
                _mm256_add_ps(_mm256_sub_ps(c, d_dl), _mm256_sub_ps(c, d_dr)),
            );
            let same_at_g = _mm256_fmadd_ps(
                c_0125,
                _mm256_fnmadd_ps(half, v_diff, _mm256_add_ps(h_diff, diag_diff)),
                h_avg,
            );
            let opp_at_g = _mm256_fmadd_ps(
                c_0125,
                _mm256_fnmadd_ps(half, h_diff, _mm256_add_ps(v_diff, diag_diff)),
                v_avg,
            );

            let (same, g, opp) = if EVEN_IS_CHROMA {
                (
                    _mm256_blend_ps::<0xAA>(c, same_at_g),
                    _mm256_blend_ps::<0xAA>(g_at_c, c),
                    _mm256_blend_ps::<0xAA>(opp_at_c, opp_at_g),
                )
            } else {
                (
                    _mm256_blend_ps::<0xAA>(same_at_g, c),
                    _mm256_blend_ps::<0xAA>(c, g_at_c),
                    _mm256_blend_ps::<0xAA>(opp_at_g, opp_at_c),
                )
            };
            let (r, b) = if ROW_IS_RED { (same, opp) } else { (opp, same) };

            let mr = _mm256_fmadd_ps(m02, b, _mm256_fmadd_ps(m01, g, _mm256_mul_ps(m00, r)));
            let mg = _mm256_fmadd_ps(m12, b, _mm256_fmadd_ps(m11, g, _mm256_mul_ps(m10, r)));
            let mb = _mm256_fmadd_ps(m22, b, _mm256_fmadd_ps(m21, g, _mm256_mul_ps(m20, r)));

            let is_neutral = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_EQ_OQ>(r, g),
                _mm256_cmp_ps::<_CMP_EQ_OQ>(g, b),
            );
            let mut or = _mm256_blendv_ps(mr, r, is_neutral);
            let mut og = _mm256_blendv_ps(mg, r, is_neutral);
            let mut ob = _mm256_blendv_ps(mb, r, is_neutral);

            if CLAMP {
                // `minps(1.0, maxps(0.0, v))` preserves `-0.0` and `NaN`, matching `f32::clamp`.
                or = _mm256_min_ps(one, _mm256_max_ps(zero, or));
                og = _mm256_min_ps(one, _mm256_max_ps(zero, og));
                ob = _mm256_min_ps(one, _mm256_max_ps(zero, ob));
            }

            // Transpose 8 SoA `(r, g, b, 1.0)` lanes into 8 interleaved AoS RGBA pixels.
            let rg_lo = _mm256_unpacklo_ps(or, og);
            let rg_hi = _mm256_unpackhi_ps(or, og);
            let ba_lo = _mm256_unpacklo_ps(ob, one);
            let ba_hi = _mm256_unpackhi_ps(ob, one);
            let p0_4 = _mm256_castpd_ps(_mm256_unpacklo_pd(
                _mm256_castps_pd(rg_lo),
                _mm256_castps_pd(ba_lo),
            ));
            let p1_5 = _mm256_castpd_ps(_mm256_unpackhi_pd(
                _mm256_castps_pd(rg_lo),
                _mm256_castps_pd(ba_lo),
            ));
            let p2_6 = _mm256_castpd_ps(_mm256_unpacklo_pd(
                _mm256_castps_pd(rg_hi),
                _mm256_castps_pd(ba_hi),
            ));
            let p3_7 = _mm256_castpd_ps(_mm256_unpackhi_pd(
                _mm256_castps_pd(rg_hi),
                _mm256_castps_pd(ba_hi),
            ));
            let out01 = _mm256_permute2f128_ps::<0x20>(p0_4, p1_5);
            let out23 = _mm256_permute2f128_ps::<0x20>(p2_6, p3_7);
            let out45 = _mm256_permute2f128_ps::<0x31>(p0_4, p1_5);
            let out67 = _mm256_permute2f128_ps::<0x31>(p2_6, p3_7);

            // SAFETY: `x + 8 <= n_vec`, so `dst_bytes[x * 16 .. x * 16 + 128]` is valid for
            // unaligned writes and disjoint from `rows`.
            unsafe {
                let out = dst_bytes.add(x * 16);
                _mm256_storeu_si256(out.cast::<__m256i>(), _mm256_castps_si256(out01));
                _mm256_storeu_si256(out.add(32).cast::<__m256i>(), _mm256_castps_si256(out23));
                _mm256_storeu_si256(out.add(64).cast::<__m256i>(), _mm256_castps_si256(out45));
                _mm256_storeu_si256(out.add(96).cast::<__m256i>(), _mm256_castps_si256(out67));
            }
            x += 8;
        }
    }

    /// # Safety
    /// Same preconditions as [`bayer_mhc_develop_row_core`].
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bayer_mhc_develop_row_dispatch(
        rows: [&[f32]; 5],
        dst_bytes: *mut u8,
        n_vec: usize,
        phase: crate::BayerRowPhase,
        matrix: [[f32; 3]; 3],
        clamp_output: bool,
    ) {
        use crate::BayerRowPhase as P;
        // SAFETY: All preconditions are forwarded directly from the caller.
        unsafe {
            match (phase, clamp_output) {
                (P::Rg, true) => {
                    bayer_mhc_develop_row_core::<true, true, true>(rows, dst_bytes, n_vec, matrix)
                }
                (P::Rg, false) => {
                    bayer_mhc_develop_row_core::<true, true, false>(rows, dst_bytes, n_vec, matrix)
                }
                (P::Gr, true) => {
                    bayer_mhc_develop_row_core::<true, false, true>(rows, dst_bytes, n_vec, matrix)
                }
                (P::Gr, false) => {
                    bayer_mhc_develop_row_core::<true, false, false>(rows, dst_bytes, n_vec, matrix)
                }
                (P::Bg, true) => {
                    bayer_mhc_develop_row_core::<false, true, true>(rows, dst_bytes, n_vec, matrix)
                }
                (P::Bg, false) => {
                    bayer_mhc_develop_row_core::<false, true, false>(rows, dst_bytes, n_vec, matrix)
                }
                (P::Gb, true) => {
                    bayer_mhc_develop_row_core::<false, false, true>(rows, dst_bytes, n_vec, matrix)
                }
                (P::Gb, false) => bayer_mhc_develop_row_core::<false, false, false>(
                    rows, dst_bytes, n_vec, matrix,
                ),
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn bayer_mhc_develop_row_rgba_f32(
        rows: [&[f32]; 5],
        dst: &mut [[f32; 4]],
        phase: crate::BayerRowPhase,
        matrix: [[f32; 3]; 3],
        clamp_output: bool,
    ) {
        let n = dst.len().min(scalar::bayer_mhc_min_width(rows));
        let n_vec = n & !7;
        if n_vec > 0 {
            // SAFETY: `n_vec` is a multiple of 8, `n_vec <= n <= rows[k].len() - 4`, and `dst` is
            // exclusively borrowed with `n_vec * size_of::<[f32; 4]>() == n_vec * 16` writable bytes.
            unsafe {
                bayer_mhc_develop_row_dispatch(
                    rows,
                    dst.as_mut_ptr().cast::<u8>(),
                    n_vec,
                    phase,
                    matrix,
                    clamp_output,
                );
            }
        }
        if n_vec < n {
            // `n_vec` is a multiple of 8, so the Bayer row phase at `n_vec` equals `phase`.
            let tail_rows = [
                &rows[0][n_vec..],
                &rows[1][n_vec..],
                &rows[2][n_vec..],
                &rows[3][n_vec..],
                &rows[4][n_vec..],
            ];
            scalar::bayer_mhc_develop_row_rgba_f32(
                tail_rows,
                &mut dst[n_vec..n],
                phase,
                matrix,
                clamp_output,
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn bayer_mhc_develop_row_rgba_f32_bytes(
        rows: [&[f32]; 5],
        dst: &mut [u8],
        phase: crate::BayerRowPhase,
        matrix: [[f32; 3]; 3],
        clamp_output: bool,
    ) {
        let n = (dst.len() / 16).min(scalar::bayer_mhc_min_width(rows));
        let n_vec = n & !7;
        if n_vec > 0 {
            // SAFETY: `n_vec` is a multiple of 8, `n_vec <= n <= rows[k].len() - 4`, and `dst` is
            // exclusively borrowed with at least `n_vec * 16` writable bytes.
            unsafe {
                bayer_mhc_develop_row_dispatch(
                    rows,
                    dst.as_mut_ptr(),
                    n_vec,
                    phase,
                    matrix,
                    clamp_output,
                );
            }
        }
        if n_vec < n {
            let tail_rows = [
                &rows[0][n_vec..],
                &rows[1][n_vec..],
                &rows[2][n_vec..],
                &rows[3][n_vec..],
                &rows[4][n_vec..],
            ];
            scalar::bayer_mhc_develop_row_rgba_f32_bytes(
                tail_rows,
                &mut dst[n_vec * 16..n * 16],
                phase,
                matrix,
                clamp_output,
            );
        }
    }
}

/// `x86_64` SSE4.2 kernels (128-bit `xmm` registers, no FMA requirement).
pub(crate) mod sse42 {
    use core::arch::x86_64::*;

    use super::{
        INV_255, INV_SRGB_SLOPE, L2S_POLY, LINEAR_TO_SRGB_KNEE, S2L_POLY, SRGB_OFFSET, SRGB_SLOPE,
        SRGB_TO_LINEAR_KNEE, SimdBorder, scalar,
    };

    #[target_feature(enable = "sse4.2")]
    #[inline]
    fn quantize_unorm8_x4(v: __m128) -> __m128i {
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let scale = _mm_set1_ps(255.0);
        let half = _mm_set1_ps(0.5);
        // `maxps(v, 0.0)` turns NaN and `<= 0.0` (incl. `-0.0`) into `+0.0`.
        let clamped = _mm_min_ps(_mm_max_ps(v, zero), one);
        let scaled = _mm_mul_ps(clamped, scale);
        let floored = _mm_floor_ps(scaled);
        // Exact by Sterbenz's lemma for `scaled` in `[0.0, 255.0]`.
        let frac = _mm_sub_ps(scaled, floored);
        let round_up = _mm_castps_si128(_mm_cmpge_ps(frac, half));
        _mm_sub_epi32(_mm_cvttps_epi32(floored), round_up)
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn rgba_u8_to_f32(src: &[u8], dst: &mut [[f32; 4]]) {
        let n = dst.len().min(src.len() / 4);
        let inv = _mm_set1_ps(INV_255);
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n <= src.len() / 4` and `n <= dst.len()`, so 16 readable bytes
            // exist at `src_ptr + i * 4` and 16 writable `f32`s exist at `dst_ptr + i * 4`.
            unsafe {
                let b = _mm_loadu_si128(src_ptr.add(i * 4).cast::<__m128i>());
                let out = dst_ptr.add(i * 4);
                _mm_storeu_ps(out, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(b)), inv));
                _mm_storeu_ps(
                    out.add(4),
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(b))),
                        inv,
                    ),
                );
                _mm_storeu_ps(
                    out.add(8),
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(b))),
                        inv,
                    ),
                );
                _mm_storeu_ps(
                    out.add(12),
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(b))),
                        inv,
                    ),
                );
            }
            i += 4;
        }

        if i < n {
            scalar::rgba_u8_to_f32(&src[i * 4..n * 4], &mut dst[i..n]);
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn rgb_u8_to_rgba_f32(src: &[u8], dst: &mut [[f32; 4]]) {
        let n = dst.len().min(src.len() / 3);
        let inv = _mm_set1_ps(INV_255);
        let shuf = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        let alpha_ff = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;

        // `i + 6 <= n` ensures `i * 3 + 16 <= (n - 6) * 3 + 16 = n * 3 - 2 < n * 3 <= src.len()`.
        while i + 6 <= n {
            // SAFETY: `i * 3 + 16 <= n * 3 <= src.len()` and `i + 4 < n <= dst.len()`.
            unsafe {
                let raw = _mm_loadu_si128(src_ptr.add(i * 3).cast::<__m128i>());
                let rgba = _mm_or_si128(_mm_shuffle_epi8(raw, shuf), alpha_ff);
                let out = dst_ptr.add(i * 4);
                _mm_storeu_ps(
                    out,
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(rgba)), inv),
                );
                _mm_storeu_ps(
                    out.add(4),
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(rgba))),
                        inv,
                    ),
                );
                _mm_storeu_ps(
                    out.add(8),
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(rgba))),
                        inv,
                    ),
                );
                _mm_storeu_ps(
                    out.add(12),
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(rgba))),
                        inv,
                    ),
                );
            }
            i += 4;
        }

        if i < n {
            scalar::rgb_u8_to_rgba_f32(&src[i * 3..n * 3], &mut dst[i..n]);
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn rgba_f32_to_u8(src: &[[f32; 4]], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 4);
        let src_ptr = src.as_ptr().cast::<f32>();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n <= src.len()` and `n <= dst.len() / 4`, so 16 readable `f32`s
            // and 16 writable bytes exist at offset `i * 4`.
            unsafe {
                let inp = src_ptr.add(i * 4);
                let q0 = quantize_unorm8_x4(_mm_loadu_ps(inp));
                let q1 = quantize_unorm8_x4(_mm_loadu_ps(inp.add(4)));
                let q2 = quantize_unorm8_x4(_mm_loadu_ps(inp.add(8)));
                let q3 = quantize_unorm8_x4(_mm_loadu_ps(inp.add(12)));
                let p01 = _mm_packus_epi32(q0, q1);
                let p23 = _mm_packus_epi32(q2, q3);
                let bytes = _mm_packus_epi16(p01, p23);
                _mm_storeu_si128(dst_ptr.add(i * 4).cast::<__m128i>(), bytes);
            }
            i += 4;
        }

        if i < n {
            scalar::rgba_f32_to_u8(&src[i..n], &mut dst[i * 4..n * 4]);
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn rgba_f32_to_rgb_u8(src: &[[f32; 4]], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 3);
        let src_ptr = src.as_ptr().cast::<f32>();
        let dst_ptr = dst.as_mut_ptr();
        let shuf = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        let mut i = 0usize;

        // `i + 6 <= n` guarantees `i * 3 + 16 <= n * 3 - 2 < n * 3 <= dst.len()`.
        while i + 6 <= n {
            // SAFETY: `i + 4 < n <= src.len()` and `i * 3 + 16 <= n * 3 <= dst.len()`.
            unsafe {
                let inp = src_ptr.add(i * 4);
                let q0 = quantize_unorm8_x4(_mm_loadu_ps(inp));
                let q1 = quantize_unorm8_x4(_mm_loadu_ps(inp.add(4)));
                let q2 = quantize_unorm8_x4(_mm_loadu_ps(inp.add(8)));
                let q3 = quantize_unorm8_x4(_mm_loadu_ps(inp.add(12)));
                let rgba = _mm_packus_epi16(_mm_packus_epi32(q0, q1), _mm_packus_epi32(q2, q3));
                let rgb = _mm_shuffle_epi8(rgba, shuf);
                _mm_storeu_si128(dst_ptr.add(i * 3).cast::<__m128i>(), rgb);
            }
            i += 4;
        }

        if i < n {
            scalar::rgba_f32_to_rgb_u8(&src[i..n], &mut dst[i * 3..n * 3]);
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn gain_bias_rgba_f32(
        pixels: &mut [[f32; 4]],
        gain: [f32; 4],
        bias: [f32; 4],
    ) {
        let g = _mm_setr_ps(gain[0], gain[1], gain[2], gain[3]);
        let b = _mm_setr_ps(bias[0], bias[1], bias[2], bias[3]);
        let ptr = pixels.as_mut_ptr().cast::<f32>();
        let n = pixels.len();
        let mut i = 0usize;

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n == pixels.len()`, so 16 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                _mm_storeu_ps(p, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(p), g), b));
                _mm_storeu_ps(
                    p.add(4),
                    _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(p.add(4)), g), b),
                );
                _mm_storeu_ps(
                    p.add(8),
                    _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(p.add(8)), g), b),
                );
                _mm_storeu_ps(
                    p.add(12),
                    _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(p.add(12)), g), b),
                );
            }
            i += 4;
        }

        while i < n {
            // SAFETY: `i < n == pixels.len()`, so 4 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                _mm_storeu_ps(p, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(p), g), b));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn color_matrix_3x3_rgba_f32(pixels: &mut [[f32; 4]], matrix: [[f32; 3]; 3]) {
        let c0 = _mm_setr_ps(matrix[0][0], matrix[1][0], matrix[2][0], 0.0);
        let c1 = _mm_setr_ps(matrix[0][1], matrix[1][1], matrix[2][1], 0.0);
        let c2 = _mm_setr_ps(matrix[0][2], matrix[1][2], matrix[2][2], 0.0);
        let ptr = pixels.as_mut_ptr().cast::<f32>();
        for i in 0..pixels.len() {
            // SAFETY: `i < pixels.len()`, so 4 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                let v = _mm_loadu_ps(p);
                let r = _mm_shuffle_ps::<0x00>(v, v);
                let g = _mm_shuffle_ps::<0x55>(v, v);
                let b = _mm_shuffle_ps::<0xAA>(v, v);
                let rgb = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(r, c0), _mm_mul_ps(g, c1)),
                    _mm_mul_ps(b, c2),
                );
                _mm_storeu_ps(p, _mm_blend_ps::<0b1000>(rgb, v));
            }
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn affine_4x4_rgba_f32(
        pixels: &mut [[f32; 4]],
        matrix: [[f32; 4]; 4],
        bias: [f32; 4],
    ) {
        let c0 = _mm_setr_ps(matrix[0][0], matrix[1][0], matrix[2][0], matrix[3][0]);
        let c1 = _mm_setr_ps(matrix[0][1], matrix[1][1], matrix[2][1], matrix[3][1]);
        let c2 = _mm_setr_ps(matrix[0][2], matrix[1][2], matrix[2][2], matrix[3][2]);
        let c3 = _mm_setr_ps(matrix[0][3], matrix[1][3], matrix[2][3], matrix[3][3]);
        let bv = _mm_setr_ps(bias[0], bias[1], bias[2], bias[3]);
        let ptr = pixels.as_mut_ptr().cast::<f32>();
        for i in 0..pixels.len() {
            // SAFETY: `i < pixels.len()`, so 4 `f32`s are in bounds at `ptr + i * 4`.
            unsafe {
                let p = ptr.add(i * 4);
                let v = _mm_loadu_ps(p);
                let acc = _mm_add_ps(bv, _mm_mul_ps(_mm_shuffle_ps::<0x00>(v, v), c0));
                let acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps::<0x55>(v, v), c1));
                let acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps::<0xAA>(v, v), c2));
                let acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps::<0xFF>(v, v), c3));
                _mm_storeu_ps(p, acc);
            }
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn masked_lerp_rgba_f32(
        dst: &mut [[f32; 4]],
        src: &[[f32; 4]],
        alpha: &[f32],
    ) {
        let n = dst.len().min(src.len()).min(alpha.len());
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let dst_ptr = dst.as_mut_ptr().cast::<f32>();
        let src_ptr = src.as_ptr().cast::<f32>();

        for (i, &av) in alpha[..n].iter().enumerate() {
            let a = _mm_set1_ps(av);
            // SAFETY: `i < n <= dst.len().min(src.len())`, so 4 `f32`s are in bounds at `i * 4`.
            unsafe {
                let dp = dst_ptr.add(i * 4);
                let sp = src_ptr.add(i * 4);
                let d = _mm_loadu_ps(dp);
                let s = _mm_loadu_ps(sp);
                let lerp = _mm_add_ps(d, _mm_mul_ps(a, _mm_sub_ps(s, d)));
                let take_src = _mm_cmpge_ps(a, one);
                let keep_dst = _mm_cmpngt_ps(a, zero);
                let out = _mm_blendv_ps(_mm_blendv_ps(lerp, s, take_src), d, keep_dst);
                _mm_storeu_ps(dp, out);
            }
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn alpha_u8_to_f32_scan(src: &[u8], dst: &mut [f32]) -> (bool, bool) {
        let n = src.len().min(dst.len());
        let inv = _mm_set1_ps(INV_255);
        let mut or_vec = _mm_setzero_si128();
        let mut and_vec = _mm_set1_epi8(-1);
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;

        while i + 16 <= n {
            // SAFETY: `i + 16 <= n <= src.len().min(dst.len())`, so 16 readable bytes and 16
            // writable `f32`s are in bounds at `i`.
            unsafe {
                let b = _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>());
                or_vec = _mm_or_si128(or_vec, b);
                and_vec = _mm_and_si128(and_vec, b);

                let out = dst_ptr.add(i);
                _mm_storeu_ps(out, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(b)), inv));
                _mm_storeu_ps(
                    out.add(4),
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128::<4>(b))),
                        inv,
                    ),
                );
                _mm_storeu_ps(
                    out.add(8),
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128::<8>(b))),
                        inv,
                    ),
                );
                _mm_storeu_ps(
                    out.add(12),
                    _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128::<12>(b))),
                        inv,
                    ),
                );
            }
            i += 16;
        }

        let mut all_zero = _mm_testz_si128(or_vec, or_vec) != 0;
        let mut all_max = _mm_testc_si128(and_vec, _mm_set1_epi8(-1)) != 0;

        if i < n {
            let (tz, tm) = scalar::alpha_u8_to_f32_scan(&src[i..n], &mut dst[i..n]);
            all_zero &= tz;
            all_max &= tm;
        }
        (all_zero, all_max)
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn convolve_h_rgba_f32(
        src_row: &[[f32; 4]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
    ) {
        let n = src_row.len().min(dst_row.len());
        if n == 0 {
            return;
        }
        if kernel.is_empty() {
            dst_row[..n].fill([0.0; 4]);
            return;
        }

        let klen = kernel.len();
        let left = klen / 2;
        let right = klen - 1 - left;
        let radius = left as isize;
        let src_len = src_row.len();
        let max_x = (src_len - 1) as isize;
        let src_ptr = src_row.as_ptr().cast::<f32>();
        let dst_ptr = dst_row.as_mut_ptr().cast::<f32>();

        if src_len <= left + right || n <= left {
            for x in 0..n {
                let mut acc = _mm_setzero_ps();
                let xi = x as isize;
                for (ki, &wk) in kernel.iter().enumerate() {
                    let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
                    // SAFETY: `sx < src_len`, so 4 `f32`s are readable at `sx * 4`.
                    let px = unsafe { _mm_loadu_ps(src_ptr.add(sx * 4)) };
                    acc = _mm_add_ps(acc, _mm_mul_ps(px, _mm_set1_ps(wk)));
                }
                // SAFETY: `x < n <= dst_row.len()`, so 4 `f32`s are writable at `x * 4`.
                unsafe { _mm_storeu_ps(dst_ptr.add(x * 4), acc) };
            }
            return;
        }

        let interior_end = n.min(src_len - right);

        for x in 0..left {
            let mut acc = _mm_setzero_ps();
            let xi = x as isize;
            for (ki, &wk) in kernel.iter().enumerate() {
                let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
                // SAFETY: `sx < src_len`.
                let px = unsafe { _mm_loadu_ps(src_ptr.add(sx * 4)) };
                acc = _mm_add_ps(acc, _mm_mul_ps(px, _mm_set1_ps(wk)));
            }
            // SAFETY: `x < left < n <= dst_row.len()`.
            unsafe { _mm_storeu_ps(dst_ptr.add(x * 4), acc) };
        }

        for x in left..interior_end {
            let mut acc = _mm_setzero_ps();
            let base = x - left;
            for (ki, &wk) in kernel.iter().enumerate() {
                // SAFETY: `base + ki <= x + right < interior_end + right <= src_len`.
                let px = unsafe { _mm_loadu_ps(src_ptr.add((base + ki) * 4)) };
                acc = _mm_add_ps(acc, _mm_mul_ps(px, _mm_set1_ps(wk)));
            }
            // SAFETY: `x < interior_end <= n <= dst_row.len()`.
            unsafe { _mm_storeu_ps(dst_ptr.add(x * 4), acc) };
        }

        for x in interior_end..n {
            let mut acc = _mm_setzero_ps();
            let xi = x as isize;
            for (ki, &wk) in kernel.iter().enumerate() {
                let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
                // SAFETY: `sx < src_len`.
                let px = unsafe { _mm_loadu_ps(src_ptr.add(sx * 4)) };
                acc = _mm_add_ps(acc, _mm_mul_ps(px, _mm_set1_ps(wk)));
            }
            // SAFETY: `x < n <= dst_row.len()`.
            unsafe { _mm_storeu_ps(dst_ptr.add(x * 4), acc) };
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn convolve_v_row_rgba_f32(
        src_rows: &[&[[f32; 4]]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
    ) {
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
        let dst_ptr = dst_row.as_mut_ptr().cast::<f32>();
        for x in 0..n {
            let off = x * 4;
            let mut acc = _mm_setzero_ps();
            for (k, &wk) in kernel[..taps].iter().enumerate() {
                // SAFETY: `x < n <= src_rows[k].len()`, so 4 `f32`s are readable at `off`.
                let px = unsafe { _mm_loadu_ps(src_rows[k].as_ptr().cast::<f32>().add(off)) };
                acc = _mm_add_ps(acc, _mm_mul_ps(px, _mm_set1_ps(wk)));
            }
            // SAFETY: `x < n <= dst_row.len()`, so 4 `f32`s are writable at `off`.
            unsafe { _mm_storeu_ps(dst_ptr.add(off), acc) };
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn convolve_h_border_rgba_f32(
        src_row: &[[f32; 4]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
        border: SimdBorder,
    ) {
        scalar::convolve_h_border_with_clamped(src_row, dst_row, kernel, border, |s, d, k| {
            // SAFETY: Caller guarantees SSE4.2 support.
            unsafe { convolve_h_rgba_f32(s, d, k) };
        });
    }

    #[target_feature(enable = "sse4.2")]
    #[inline]
    unsafe fn accum_tap(
        acc: __m128,
        src_ptr: *const f32,
        src_len: usize,
        idx: u32,
        w: f32,
    ) -> __m128 {
        let i = idx as usize;
        if i < src_len {
            // SAFETY: `i < src_len`, so 4 readable `f32`s exist at `src_ptr + i * 4`.
            let px = unsafe { _mm_loadu_ps(src_ptr.add(i * 4)) };
            _mm_add_ps(acc, _mm_mul_ps(px, _mm_set1_ps(w)))
        } else {
            acc
        }
    }

    #[target_feature(enable = "sse4.2")]
    #[inline]
    unsafe fn resample_h_fixed<const T: usize>(
        src_ptr: *const f32,
        src_len: usize,
        dst_ptr: *mut f32,
        idxs: &[u32],
        ws: &[f32],
        n: usize,
    ) {
        for x in 0..n {
            let b = x * T;
            let mut acc = _mm_setzero_ps();
            for k in 0..T {
                // SAFETY: `src_ptr` covers `src_len` pixels and `accum_tap` bounds-checks `idx`.
                acc = unsafe { accum_tap(acc, src_ptr, src_len, idxs[b + k], ws[b + k]) };
            }
            // SAFETY: `x < n` and caller guarantees `dst_ptr` has at least `n * 4` writable `f32`s.
            unsafe { _mm_storeu_ps(dst_ptr.add(x * 4), acc) };
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn resample_h_rgba_f32(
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
        let src_ptr = src_row.as_ptr().cast::<f32>();
        let dst_ptr = dst_row.as_mut_ptr().cast::<f32>();
        let total = n * taps_per_pixel;
        let idxs = &tap_indices[..total];
        let ws = &tap_weights[..total];

        match taps_per_pixel {
            2 => {
                // SAFETY: `src_ptr` covers `src_len`, `dst_ptr` covers `n`, `idxs`/`ws` have `2*n`.
                unsafe { resample_h_fixed::<2>(src_ptr, src_len, dst_ptr, idxs, ws, n) };
            }
            4 => {
                // SAFETY: `src_ptr` covers `src_len`, `dst_ptr` covers `n`, `idxs`/`ws` have `4*n`.
                unsafe { resample_h_fixed::<4>(src_ptr, src_len, dst_ptr, idxs, ws, n) };
            }
            6 => {
                // SAFETY: `src_ptr` covers `src_len`, `dst_ptr` covers `n`, `idxs`/`ws` have `6*n`.
                unsafe { resample_h_fixed::<6>(src_ptr, src_len, dst_ptr, idxs, ws, n) };
            }
            _ => {
                for x in 0..n {
                    let b = x * taps_per_pixel;
                    let mut acc = _mm_setzero_ps();
                    for k in 0..taps_per_pixel {
                        // SAFETY: `src_ptr` covers `src_len` and `accum_tap` checks `idx`.
                        acc = unsafe { accum_tap(acc, src_ptr, src_len, idxs[b + k], ws[b + k]) };
                    }
                    // SAFETY: `x < n <= dst_row.len()`.
                    unsafe { _mm_storeu_ps(dst_ptr.add(x * 4), acc) };
                }
            }
        }
    }

    #[target_feature(enable = "sse4.2")]
    #[inline]
    unsafe fn resample_v_fixed<const T: usize>(
        ptrs: [*const f32; T],
        ws: [f32; T],
        dst_ptr: *mut f32,
        n: usize,
    ) {
        let mut wv = [_mm_setzero_ps(); T];
        for k in 0..T {
            wv[k] = _mm_set1_ps(ws[k]);
        }
        let mut x = 0usize;
        while x + 2 <= n {
            let o0 = x * 4;
            let o1 = o0 + 4;
            // SAFETY: Caller guarantees every `ptrs[k]` and `dst_ptr` has at least `n * 4` valid
            // `f32`s, and `x + 2 <= n`.
            unsafe {
                let mut a0 = _mm_mul_ps(_mm_loadu_ps(ptrs[0].add(o0)), wv[0]);
                let mut a1 = _mm_mul_ps(_mm_loadu_ps(ptrs[0].add(o1)), wv[0]);
                for k in 1..T {
                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(ptrs[k].add(o0)), wv[k]));
                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(ptrs[k].add(o1)), wv[k]));
                }
                _mm_storeu_ps(dst_ptr.add(o0), a0);
                _mm_storeu_ps(dst_ptr.add(o1), a1);
            }
            x += 2;
        }
        if x < n {
            let off = x * 4;
            // SAFETY: `x < n`, so 4 `f32`s are valid at `off` in all rows and `dst_ptr`.
            unsafe {
                let mut a = _mm_mul_ps(_mm_loadu_ps(ptrs[0].add(off)), wv[0]);
                for k in 1..T {
                    a = _mm_add_ps(a, _mm_mul_ps(_mm_loadu_ps(ptrs[k].add(off)), wv[k]));
                }
                _mm_storeu_ps(dst_ptr.add(off), a);
            }
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn resample_v_row_rgba_f32(
        src_rows: &[&[[f32; 4]]],
        dst_row: &mut [[f32; 4]],
        weights: &[f32],
    ) {
        let taps = src_rows.len().min(weights.len());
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
        if n == 0 {
            return;
        }
        let dst_ptr = dst_row.as_mut_ptr().cast::<f32>();
        let rp = |k: usize| src_rows[k].as_ptr().cast::<f32>();
        match taps {
            1 => {
                // SAFETY: `n <= src_rows[0].len()` and `n <= dst_row.len()`.
                unsafe { resample_v_fixed([rp(0)], [weights[0]], dst_ptr, n) };
            }
            2 => {
                // SAFETY: `n <= src_rows[0..2]` lengths and `n <= dst_row.len()`.
                unsafe { resample_v_fixed([rp(0), rp(1)], [weights[0], weights[1]], dst_ptr, n) };
            }
            4 => {
                // SAFETY: `n <= src_rows[0..4]` lengths and `n <= dst_row.len()`.
                unsafe {
                    resample_v_fixed(
                        [rp(0), rp(1), rp(2), rp(3)],
                        [weights[0], weights[1], weights[2], weights[3]],
                        dst_ptr,
                        n,
                    )
                };
            }
            6 => {
                // SAFETY: `n <= src_rows[0..6]` lengths and `n <= dst_row.len()`.
                unsafe {
                    resample_v_fixed(
                        [rp(0), rp(1), rp(2), rp(3), rp(4), rp(5)],
                        [
                            weights[0], weights[1], weights[2], weights[3], weights[4], weights[5],
                        ],
                        dst_ptr,
                        n,
                    )
                };
            }
            _ => {
                // SAFETY: Caller guarantees SSE4.2 support.
                unsafe { convolve_v_row_rgba_f32(src_rows, dst_row, weights) };
            }
        }
    }

    #[target_feature(enable = "sse4.2")]
    #[inline]
    fn horner8_x4(t: __m128, c: &[__m128; 8]) -> __m128 {
        let mut acc = c[7];
        acc = _mm_add_ps(_mm_mul_ps(acc, t), c[6]);
        acc = _mm_add_ps(_mm_mul_ps(acc, t), c[5]);
        acc = _mm_add_ps(_mm_mul_ps(acc, t), c[4]);
        acc = _mm_add_ps(_mm_mul_ps(acc, t), c[3]);
        acc = _mm_add_ps(_mm_mul_ps(acc, t), c[2]);
        acc = _mm_add_ps(_mm_mul_ps(acc, t), c[1]);
        _mm_add_ps(_mm_mul_ps(acc, t), c[0])
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn srgb_to_linear_rgba_f32(pixels: &mut [[f32; 4]]) {
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let knee = _mm_set1_ps(SRGB_TO_LINEAR_KNEE);
        let inv_slope = _mm_set1_ps(INV_SRGB_SLOPE);
        let offset = _mm_set1_ps(SRGB_OFFSET);
        let c = S2L_POLY.map(|v| _mm_set1_ps(v));

        for px in pixels.iter_mut() {
            let p = px.as_mut_ptr();
            // SAFETY: `px` is `&mut [f32; 4]`, so 4 `f32`s are valid at `p`.
            let v = unsafe { _mm_loadu_ps(p) };
            // Ordered `> 1.0` catches finite HDR and `+Inf` on RGB lanes (bits 0..2).
            if (_mm_movemask_ps(_mm_cmpgt_ps(v, one)) & 0b0111) != 0 {
                scalar::srgb_to_linear_rgba_f32(core::slice::from_mut(px));
                continue;
            }
            // `maxps(v, 0.0)` maps `NaN`, `-Inf`, `-0.0`, and `<= 0.0` to `+0.0`.
            let pos = _mm_max_ps(v, zero);
            let lin = _mm_mul_ps(pos, inv_slope);
            let u = _mm_add_ps(pos, offset);
            let t = _mm_sqrt_ps(u);
            let curve = _mm_min_ps(_mm_mul_ps(_mm_mul_ps(u, u), horner8_x4(t, &c)), one);
            let rgb = _mm_blendv_ps(curve, lin, _mm_cmple_ps(pos, knee));
            let out = _mm_blend_ps::<0b1000>(rgb, v);
            // SAFETY: `px` has 4 writable `f32`s at `p` and was not reborrowed on this branch.
            unsafe { _mm_storeu_ps(p, out) };
        }
    }

    #[target_feature(enable = "sse4.2")]
    pub(crate) unsafe fn linear_to_srgb_rgba_f32(pixels: &mut [[f32; 4]]) {
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let knee = _mm_set1_ps(LINEAR_TO_SRGB_KNEE);
        let slope = _mm_set1_ps(SRGB_SLOPE);
        let c = L2S_POLY.map(|v| _mm_set1_ps(v));

        for px in pixels.iter_mut() {
            let p = px.as_mut_ptr();
            // SAFETY: `px` is `&mut [f32; 4]`, so 4 `f32`s are valid at `p`.
            let v = unsafe { _mm_loadu_ps(p) };
            if (_mm_movemask_ps(_mm_cmpgt_ps(v, one)) & 0b0111) != 0 {
                scalar::linear_to_srgb_rgba_f32(core::slice::from_mut(px));
                continue;
            }
            let pos = _mm_max_ps(v, zero);
            let lin = _mm_mul_ps(pos, slope);
            let t = _mm_sqrt_ps(_mm_sqrt_ps(pos));
            let curve = _mm_min_ps(horner8_x4(t, &c), one);
            let rgb = _mm_blendv_ps(curve, lin, _mm_cmple_ps(pos, knee));
            let out = _mm_blend_ps::<0b1000>(rgb, v);
            // SAFETY: `px` has 4 writable `f32`s at `p` and was not reborrowed on this branch.
            unsafe { _mm_storeu_ps(p, out) };
        }
    }
}

/// Zero-allocation, zero-I/O `x86_64` SIMD kernels for RFC 1950 Adler-32, RFC 1952 CRC-32,
/// 16-bit BE→NE byte swapping, and ISO/IEC 15948 PNG scanline unfiltering.
pub(crate) mod png_kernels {
    use core::arch::x86_64::*;

    use crate::scalar;

    const ADLER_MOD: u32 = 65_521;
    const ADLER_NMAX: usize = 5_552;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_epu32_avx2(v: __m256i) -> u32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_srli_si128::<8>(s));
        let s = _mm_add_epi32(s, _mm_srli_si128::<4>(s));
        _mm_cvtsi128_si32(s) as u32
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn adler32_update_avx2(adler: u32, data: &[u8]) -> u32 {
        let mut s1 = (adler & 0xFFFF) % ADLER_MOD;
        let mut s2 = (adler >> 16) % ADLER_MOD;
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let weights = _mm256_setr_epi8(
            32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11,
            10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        );

        for chunk in data.chunks(ADLER_NMAX) {
            let (blocks, tail) = chunk.as_chunks::<32>();
            if !blocks.is_empty() {
                // `blocks.len() <= 5552 / 32 = 173`:
                // - each `vpsadbw` lane accumulates `<= 173 * 8 * 255 = 352,920` (fits in `u32`,
                //   upper 32 bits of each `u64` stay 0),
                // - each `v_s1_acc` lane accumulates `<= 173 * 172 / 2 * 2,040 = 30.3M < u32::MAX`,
                // - each `vpmaddubsw` lane is `<= 255 * (32 + 31) = 16,065`, so summing two blocks
                //   stays `<= 32,130 <= i16::MAX` before widening via `vpmaddwd`.
                let mut v_s1 = zero;
                let mut v_s1_acc = zero;
                let mut v_s2 = zero;
                let (pairs, odd) = blocks.as_chunks::<2>();
                for pair in pairs {
                    // SAFETY: `pair[0]` and `pair[1]` are each 32-byte initialized slices.
                    let (b0, b1) = unsafe {
                        (
                            _mm256_loadu_si256(pair[0].as_ptr().cast()),
                            _mm256_loadu_si256(pair[1].as_ptr().cast()),
                        )
                    };
                    v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
                    v_s1 = _mm256_add_epi32(v_s1, _mm256_sad_epu8(b0, zero));
                    v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
                    v_s1 = _mm256_add_epi32(v_s1, _mm256_sad_epu8(b1, zero));
                    let m0 = _mm256_maddubs_epi16(b0, weights);
                    let m1 = _mm256_maddubs_epi16(b1, weights);
                    let m = _mm256_add_epi16(m0, m1);
                    v_s2 = _mm256_add_epi32(v_s2, _mm256_madd_epi16(m, ones));
                }
                for blk in odd {
                    // SAFETY: `blk` is a 32-byte initialized array reference.
                    let b0 = unsafe { _mm256_loadu_si256(blk.as_ptr().cast()) };
                    v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
                    v_s1 = _mm256_add_epi32(v_s1, _mm256_sad_epu8(b0, zero));
                    let m0 = _mm256_maddubs_epi16(b0, weights);
                    v_s2 = _mm256_add_epi32(v_s2, _mm256_madd_epi16(m0, ones));
                }
                let sum1 = hsum_epu32_avx2(v_s1);
                let sum1_acc = hsum_epu32_avx2(v_s1_acc);
                let sum2 = hsum_epu32_avx2(v_s2);
                s2 += (s1 * (blocks.len() as u32) + sum1_acc) * 32 + sum2;
                s1 += sum1;
            }
            for &b in tail {
                s1 += u32::from(b);
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }
        (s2 << 16) | s1
    }

    // Reflected IEEE 802.3 CRC-32 (`P(x) = 0x1_04C1_1DB7`) GF(2) folding constants:
    // `K(n) = bitrev32(x^n mod P(x)) << 1`, plus 33-bit reflected Barrett constants
    // `mu = bitrev33(floor(x^64 / P(x)))` and `p = bitrev33(P(x))`.
    const CRC_K1_544: i64 = 0x0000_0001_5444_2bd4;
    const CRC_K2_480: i64 = 0x0000_0001_c6e4_1596;
    const CRC_K3_160: i64 = 0x0000_0001_7519_97d0;
    const CRC_K4_96: i64 = 0x0000_0000_ccaa_009e;
    const CRC_K6_64: i64 = 0x0000_0001_63cd_6124;
    const CRC_MU_REF: i64 = 0x0000_0001_f701_1641;
    const CRC_P_REF: i64 = 0x0000_0001_db71_0641;

    macro_rules! define_crc32_pclmul {
        ($name:ident, $features:literal) => {
            #[target_feature(enable = $features)]
            pub(crate) fn $name(crc: u32, data: &[u8]) -> u32 {
                if data.len() < 64 {
                    return scalar::crc32_update(crc, data);
                }
                let ptr = data.as_ptr();
                let len = data.len();
                let k1k2 = _mm_set_epi64x(CRC_K2_480, CRC_K1_544);
                let k3k4 = _mm_set_epi64x(CRC_K4_96, CRC_K3_160);
                let k5k6 = _mm_set_epi64x(CRC_K6_64, CRC_K4_96);
                let barrett = _mm_set_epi64x(CRC_P_REF, CRC_MU_REF);
                let mask32 = _mm_set_epi64x(0, 0xFFFF_FFFF);

                // SAFETY: `len >= 64` guarantees `[0..64)` is in bounds and initialized.
                let (mut x0, mut x1, mut x2, mut x3) = unsafe {
                    (
                        _mm_loadu_si128(ptr.cast()),
                        _mm_loadu_si128(ptr.add(16).cast()),
                        _mm_loadu_si128(ptr.add(32).cast()),
                        _mm_loadu_si128(ptr.add(48).cast()),
                    )
                };
                x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128((!crc) as i32));

                let mut i = 64usize;
                while i + 64 <= len {
                    // SAFETY: `i + 64 <= len` guarantees `[i..i + 64)` is in bounds.
                    let (d0, d1, d2, d3) = unsafe {
                        (
                            _mm_loadu_si128(ptr.add(i).cast()),
                            _mm_loadu_si128(ptr.add(i + 16).cast()),
                            _mm_loadu_si128(ptr.add(i + 32).cast()),
                            _mm_loadu_si128(ptr.add(i + 48).cast()),
                        )
                    };
                    x0 = _mm_xor_si128(
                        _mm_xor_si128(
                            _mm_clmulepi64_si128::<0x00>(x0, k1k2),
                            _mm_clmulepi64_si128::<0x11>(x0, k1k2),
                        ),
                        d0,
                    );
                    x1 = _mm_xor_si128(
                        _mm_xor_si128(
                            _mm_clmulepi64_si128::<0x00>(x1, k1k2),
                            _mm_clmulepi64_si128::<0x11>(x1, k1k2),
                        ),
                        d1,
                    );
                    x2 = _mm_xor_si128(
                        _mm_xor_si128(
                            _mm_clmulepi64_si128::<0x00>(x2, k1k2),
                            _mm_clmulepi64_si128::<0x11>(x2, k1k2),
                        ),
                        d2,
                    );
                    x3 = _mm_xor_si128(
                        _mm_xor_si128(
                            _mm_clmulepi64_si128::<0x00>(x3, k1k2),
                            _mm_clmulepi64_si128::<0x11>(x3, k1k2),
                        ),
                        d3,
                    );
                    i += 64;
                }

                // Fold 512 -> 128 bits.
                let mut x = _mm_xor_si128(
                    _mm_xor_si128(
                        _mm_clmulepi64_si128::<0x00>(x0, k3k4),
                        _mm_clmulepi64_si128::<0x11>(x0, k3k4),
                    ),
                    x1,
                );
                x = _mm_xor_si128(
                    _mm_xor_si128(
                        _mm_clmulepi64_si128::<0x00>(x, k3k4),
                        _mm_clmulepi64_si128::<0x11>(x, k3k4),
                    ),
                    x2,
                );
                x = _mm_xor_si128(
                    _mm_xor_si128(
                        _mm_clmulepi64_si128::<0x00>(x, k3k4),
                        _mm_clmulepi64_si128::<0x11>(x, k3k4),
                    ),
                    x3,
                );

                while i + 16 <= len {
                    // SAFETY: `i + 16 <= len` guarantees `[i..i + 16)` is in bounds.
                    let d = unsafe { _mm_loadu_si128(ptr.add(i).cast()) };
                    x = _mm_xor_si128(
                        _mm_xor_si128(
                            _mm_clmulepi64_si128::<0x00>(x, k3k4),
                            _mm_clmulepi64_si128::<0x11>(x, k3k4),
                        ),
                        d,
                    );
                    i += 16;
                }

                // Fold 128 -> 96 -> 64 bits, then Barrett-reduce 64 -> 32 bits.
                let r = _mm_xor_si128(
                    _mm_clmulepi64_si128::<0x00>(x, k5k6),
                    _mm_srli_si128::<8>(x),
                );
                let r = _mm_xor_si128(
                    _mm_clmulepi64_si128::<0x10>(_mm_and_si128(r, mask32), k5k6),
                    _mm_srli_si128::<4>(r),
                );
                let t1 = _mm_clmulepi64_si128::<0x00>(_mm_and_si128(r, mask32), barrett);
                let t2 = _mm_clmulepi64_si128::<0x10>(_mm_and_si128(t1, mask32), barrett);
                let folded = !(_mm_extract_epi32::<1>(_mm_xor_si128(r, t2)) as u32);
                scalar::crc32_update(folded, &data[i..])
            }
        };
    }

    define_crc32_pclmul!(crc32_update_pclmul_avx, "avx,pclmulqdq,sse4.1");
    define_crc32_pclmul!(crc32_update_pclmul, "pclmulqdq,sse4.1");

    #[target_feature(enable = "avx2")]
    pub(crate) fn swap_u16_be_ne_avx2(buf: &mut [u8]) {
        let mask = _mm256_setr_epi8(
            1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11,
            10, 13, 12, 15, 14,
        );
        let (chunks, rem) = buf.as_chunks_mut::<32>();
        for chunk in chunks {
            let p = chunk.as_mut_ptr().cast();
            // SAFETY: `chunk` is `&mut [u8; 32]`, valid for unaligned 32-byte read and write.
            unsafe {
                let v = _mm256_loadu_si256(p);
                _mm256_storeu_si256(p, _mm256_shuffle_epi8(v, mask));
            }
        }
        scalar::swap_u16_be_ne(rem);
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn unfilter_up_avx2(row: &mut [u8], prev: &[u8]) {
        let n = row.len().min(prev.len());
        let (r_chunks, r_rem) = row[..n].as_chunks_mut::<64>();
        let (p_chunks, p_rem) = prev[..n].as_chunks::<64>();
        for (rc, pc) in r_chunks.iter_mut().zip(p_chunks.iter()) {
            let rp = rc.as_mut_ptr();
            let pp = pc.as_ptr();
            // SAFETY: `rc` and `pc` are disjoint 64-byte arrays.
            unsafe {
                let r0 = _mm256_loadu_si256(rp.cast());
                let p0 = _mm256_loadu_si256(pp.cast());
                let r1 = _mm256_loadu_si256(rp.add(32).cast());
                let p1 = _mm256_loadu_si256(pp.add(32).cast());
                _mm256_storeu_si256(rp.cast(), _mm256_add_epi8(r0, p0));
                _mm256_storeu_si256(rp.add(32).cast(), _mm256_add_epi8(r1, p1));
            }
        }
        scalar::png_unfilter_up(r_rem, p_rem);
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn unfilter_sub_avx2(row: &mut [u8], bpp: usize) {
        let n = row.len();
        let ptr = row.as_mut_ptr();
        let mut prev = _mm_setzero_si128();
        let mut i = 0usize;
        match bpp {
            3 => {
                let bcast =
                    _mm_setr_epi8(9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, -1, -1, -1, -1);
                while i + 16 <= n {
                    // SAFETY: `i + 16 <= n` guarantees 16 readable and 12 writable bytes at `ptr+i`.
                    unsafe {
                        let p = ptr.add(i);
                        let mut v = _mm_loadu_si128(p.cast());
                        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
                        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
                        v = _mm_add_epi8(v, prev);
                        _mm_storel_epi64(p.cast(), v);
                        p.add(8)
                            .cast::<i32>()
                            .write_unaligned(_mm_extract_epi32::<2>(v));
                        prev = _mm_shuffle_epi8(v, bcast);
                    }
                    i += 12;
                }
            }
            4 => {
                while i + 16 <= n {
                    // SAFETY: `i + 16 <= n` guarantees 16 readable/writable bytes at `ptr + i`.
                    unsafe {
                        let p = ptr.add(i).cast();
                        let mut v = _mm_loadu_si128(p);
                        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
                        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
                        v = _mm_add_epi8(v, prev);
                        _mm_storeu_si128(p, v);
                        prev = _mm_shuffle_epi32::<0xFF>(v);
                    }
                    i += 16;
                }
            }
            6 => {
                let bcast = _mm_setr_epi8(6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11, -1, -1, -1, -1);
                while i + 16 <= n {
                    // SAFETY: `i + 16 <= n` guarantees 16 readable and 12 writable bytes at `ptr+i`.
                    unsafe {
                        let p = ptr.add(i);
                        let mut v = _mm_loadu_si128(p.cast());
                        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
                        v = _mm_add_epi8(v, prev);
                        _mm_storel_epi64(p.cast(), v);
                        p.add(8)
                            .cast::<i32>()
                            .write_unaligned(_mm_extract_epi32::<2>(v));
                        prev = _mm_shuffle_epi8(v, bcast);
                    }
                    i += 12;
                }
            }
            8 => {
                while i + 16 <= n {
                    // SAFETY: `i + 16 <= n` guarantees 16 readable/writable bytes at `ptr + i`.
                    unsafe {
                        let p = ptr.add(i).cast();
                        let mut v = _mm_loadu_si128(p);
                        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
                        v = _mm_add_epi8(v, prev);
                        _mm_storeu_si128(p, v);
                        prev = _mm_unpackhi_epi64(v, v);
                    }
                    i += 16;
                }
            }
            _ => {
                scalar::png_unfilter_sub(row, bpp);
                return;
            }
        }
        for j in i.max(bpp)..n {
            row[j] = row[j].wrapping_add(row[j - bpp]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn unfilter_avg_avx2(row: &mut [u8], prev: &[u8], bpp: usize) {
        let n = row.len().min(prev.len());
        let rp = row.as_mut_ptr();
        let pp = prev.as_ptr();
        let ones = _mm_set1_epi8(-1);
        // Track `na = !a`: `floor((a + b) / 2) == !pavgb(!a, !b)`, so `na_next = pavgb(na, !b) - x`
        // gives a 2-instruction loop-carried recurrence (`vpavgb` -> `vpsubb`).
        let mut na = ones;
        let mut i = 0usize;
        match bpp {
            3 => {
                while i + 4 <= n {
                    // SAFETY: `i + 4 <= n` guarantees 4 readable bytes in `row`/`prev` and 3
                    // writable bytes in `row` at offset `i` (disjoint slices).
                    unsafe {
                        let x = _mm_cvtsi32_si128(rp.add(i).cast::<i32>().read_unaligned());
                        let b = _mm_cvtsi32_si128(pp.add(i).cast::<i32>().read_unaligned());
                        let nb = _mm_xor_si128(b, ones);
                        na = _mm_sub_epi8(_mm_avg_epu8(na, nb), x);
                        let out = !(_mm_cvtsi128_si32(na) as u32);
                        rp.add(i).cast::<u16>().write_unaligned(out as u16);
                        rp.add(i + 2).write((out >> 16) as u8);
                    }
                    i += 3;
                }
            }
            4 => {
                while i + 4 <= n {
                    // SAFETY: `i + 4 <= n` guarantees 4 readable/writable bytes at offset `i`.
                    unsafe {
                        let x = _mm_cvtsi32_si128(rp.add(i).cast::<i32>().read_unaligned());
                        let b = _mm_cvtsi32_si128(pp.add(i).cast::<i32>().read_unaligned());
                        let nb = _mm_xor_si128(b, ones);
                        na = _mm_sub_epi8(_mm_avg_epu8(na, nb), x);
                        let out = _mm_cvtsi128_si32(_mm_xor_si128(na, ones));
                        rp.add(i).cast::<i32>().write_unaligned(out);
                    }
                    i += 4;
                }
            }
            6 => {
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n` guarantees 8 readable bytes in `row`/`prev` and 6
                    // writable bytes in `row` at offset `i` (disjoint slices).
                    unsafe {
                        let x = _mm_loadl_epi64(rp.add(i).cast());
                        let b = _mm_loadl_epi64(pp.add(i).cast());
                        let nb = _mm_xor_si128(b, ones);
                        na = _mm_sub_epi8(_mm_avg_epu8(na, nb), x);
                        let out = !(_mm_cvtsi128_si64(na) as u64);
                        rp.add(i).cast::<u32>().write_unaligned(out as u32);
                        rp.add(i + 4)
                            .cast::<u16>()
                            .write_unaligned((out >> 32) as u16);
                    }
                    i += 6;
                }
            }
            8 => {
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n` guarantees 8 readable/writable bytes at offset `i`.
                    unsafe {
                        let x = _mm_loadl_epi64(rp.add(i).cast());
                        let b = _mm_loadl_epi64(pp.add(i).cast());
                        let nb = _mm_xor_si128(b, ones);
                        na = _mm_sub_epi8(_mm_avg_epu8(na, nb), x);
                        _mm_storel_epi64(rp.add(i).cast(), _mm_xor_si128(na, ones));
                    }
                    i += 8;
                }
            }
            _ => {
                scalar::png_unfilter_avg(row, prev, bpp);
                return;
            }
        }
        for j in i..n {
            let a = if j >= bpp { row[j - bpp] } else { 0 };
            let avg = ((u16::from(a) + u16::from(prev[j])) >> 1) as u8;
            row[j] = row[j].wrapping_add(avg);
        }
    }

    const PAETH_TILE: usize = 96;
    const PAETH_TILE_PAD: usize = PAETH_TILE + 8;

    struct PaethTile {
        x: [u8; PAETH_TILE_PAD],
        lo: [u8; PAETH_TILE_PAD],
        len_s: [u8; PAETH_TILE_PAD],
        mid_s: [u8; PAETH_TILE_PAD],
        vlo_s: [u8; PAETH_TILE_PAD],
        vhi_s: [u8; PAETH_TILE_PAD],
        out: [u8; PAETH_TILE_PAD],
    }

    /// Compute the 3-threshold Paeth interval for 16 `i16`-widened `(b, c)` lanes:
    /// returns `(lo, len, mid_raw, mid_neg_mask)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn paeth_thresh_16(b: __m256i, c: __m256i) -> (__m256i, __m256i, __m256i, __m256i) {
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi16(1);
        let c256 = _mm256_set1_epi16(256);
        let d = _mm256_sub_epi16(b, c);
        let q = _mm256_sub_epi16(c, _mm256_slli_epi16::<1>(d));
        let lo = _mm256_max_epi16(_mm256_add_epi16(_mm256_min_epi16(b, q), one), zero);
        let hi = _mm256_min_epi16(_mm256_max_epi16(b, q), c256);
        let len = _mm256_sub_epi16(hi, lo);
        // `cmpgt(b, c)` is `-1` when `b > c`, so `c - b + cmpgt == c - b - (b > c)`.
        let gt = _mm256_cmpgt_epi16(b, c);
        let mid_raw = _mm256_add_epi16(
            c,
            _mm256_srai_epi16::<1>(_mm256_add_epi16(_mm256_sub_epi16(c, b), gt)),
        );
        let mid_neg = _mm256_cmpgt_epi16(zero, mid_raw);
        (lo, len, mid_raw, mid_neg)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn precompute_paeth_tile_avx2(
        x_src: &[u8; PAETH_TILE],
        b_src: &[u8; PAETH_TILE],
        c_src: &[u8; PAETH_TILE],
        tile: &mut PaethTile,
    ) {
        let zero = _mm256_setzero_si256();
        let bias = _mm256_set1_epi8(-128);
        let mut off = 0usize;
        while off < PAETH_TILE {
            // SAFETY: `PAETH_TILE == 96` is a multiple of 32 and `off < PAETH_TILE`, so
            // `[off..off + 32)` is in bounds for all three inputs and every `tile` array.
            unsafe {
                let x = _mm256_loadu_si256(x_src.as_ptr().add(off).cast());
                let b = _mm256_loadu_si256(b_src.as_ptr().add(off).cast());
                let c = _mm256_loadu_si256(c_src.as_ptr().add(off).cast());

                // In-lane unpack pairs match in-lane `packuswb`/`packsswb` without cross-lane
                // permutes.
                let b_lo = _mm256_unpacklo_epi8(b, zero);
                let b_hi = _mm256_unpackhi_epi8(b, zero);
                let c_lo = _mm256_unpacklo_epi8(c, zero);
                let c_hi = _mm256_unpackhi_epi8(c, zero);

                let (lo0, len0, mid0, neg0) = paeth_thresh_16(b_lo, c_lo);
                let (lo1, len1, mid1, neg1) = paeth_thresh_16(b_hi, c_hi);

                // When `lo == 256`, `len <= 0` saturates to `0`, so saturating `lo` to `255` is
                // harmless (the interval is empty).
                let lo = _mm256_packus_epi16(lo0, lo1);
                let len_s = _mm256_xor_si256(_mm256_packus_epi16(len0, len1), bias);
                let mid_s = _mm256_xor_si256(_mm256_packus_epi16(mid0, mid1), bias);
                let neg = _mm256_packs_epi16(neg0, neg1);

                let v_min = _mm256_min_epu8(b, c);
                let v_max = _mm256_max_epu8(b, c);
                let vlo = _mm256_blendv_epi8(v_min, v_max, neg);
                let vlo_s = _mm256_xor_si256(_mm256_add_epi8(vlo, x), bias);
                let vhi_s = _mm256_xor_si256(_mm256_add_epi8(v_max, x), bias);

                _mm256_storeu_si256(tile.x.as_mut_ptr().add(off).cast(), x);
                _mm256_storeu_si256(tile.lo.as_mut_ptr().add(off).cast(), lo);
                _mm256_storeu_si256(tile.len_s.as_mut_ptr().add(off).cast(), len_s);
                _mm256_storeu_si256(tile.mid_s.as_mut_ptr().add(off).cast(), mid_s);
                _mm256_storeu_si256(tile.vlo_s.as_mut_ptr().add(off).cast(), vlo_s);
                _mm256_storeu_si256(tile.vhi_s.as_mut_ptr().add(off).cast(), vhi_s);
            }
            off += 32;
        }
    }

    #[target_feature(enable = "avx2")]
    fn unfilter_paeth_bpp_avx2<const BPP: usize>(row: &mut [u8], prev: &[u8]) {
        let n = row.len().min(prev.len());
        if n < BPP {
            scalar::png_unfilter_paeth(row, prev, BPP);
            return;
        }
        let mut init = [0x80u8; 8];
        for i in 0..BPP {
            let v = row[i].wrapping_add(prev[i]);
            row[i] = v;
            init[i] = v ^ 0x80;
        }
        // SAFETY: `init` is an initialized 8-byte array.
        let mut a_s = unsafe { _mm_loadl_epi64(init.as_ptr().cast()) };
        let bias = _mm256_set1_epi8(-128);

        let mut pos = BPP;
        if n - pos >= PAETH_TILE {
            let mut tile = PaethTile {
                x: [0; PAETH_TILE_PAD],
                lo: [0; PAETH_TILE_PAD],
                len_s: [0; PAETH_TILE_PAD],
                mid_s: [0; PAETH_TILE_PAD],
                vlo_s: [0; PAETH_TILE_PAD],
                vhi_s: [0; PAETH_TILE_PAD],
                out: [0; PAETH_TILE_PAD],
            };
            while pos + PAETH_TILE <= n {
                let (Some(x_src), Some(b_src), Some(c_src)) = (
                    row[pos..].first_chunk::<PAETH_TILE>(),
                    prev[pos..].first_chunk::<PAETH_TILE>(),
                    prev[pos - BPP..].first_chunk::<PAETH_TILE>(),
                ) else {
                    break;
                };
                precompute_paeth_tile_avx2(x_src, b_src, c_src, &mut tile);

                let mut k = 0usize;
                while k < PAETH_TILE {
                    // SAFETY: `k < PAETH_TILE` and every `tile` array has length
                    // `PAETH_TILE + 8`, so `[k..k + 8)` is always in bounds.
                    unsafe {
                        let lo = _mm_loadl_epi64(tile.lo.as_ptr().add(k).cast());
                        let x = _mm_loadl_epi64(tile.x.as_ptr().add(k).cast());
                        let mid = _mm_loadl_epi64(tile.mid_s.as_ptr().add(k).cast());
                        let len_s = _mm_loadl_epi64(tile.len_s.as_ptr().add(k).cast());
                        let vlo = _mm_loadl_epi64(tile.vlo_s.as_ptr().add(k).cast());
                        let vhi = _mm_loadl_epi64(tile.vhi_s.as_ptr().add(k).cast());

                        // 3-cycle `a_s` recurrence: (sub/add/cmpgt) -> (cmpgt/blendv) -> blendv.
                        let t = _mm_sub_epi8(a_s, lo);
                        let ax = _mm_add_epi8(a_s, x);
                        let m_hi = _mm_cmpgt_epi8(a_s, mid);
                        let m_in = _mm_cmpgt_epi8(len_s, t);
                        let bc = _mm_blendv_epi8(vlo, vhi, m_hi);
                        a_s = _mm_blendv_epi8(ax, bc, m_in);

                        _mm_storel_epi64(tile.out.as_mut_ptr().add(k).cast(), a_s);
                    }
                    k += BPP;
                }

                let dst = &mut row[pos..pos + PAETH_TILE];
                let mut off = 0usize;
                while off < PAETH_TILE {
                    // SAFETY: `off < 96` (multiple of 32), so `[off..off + 32)` is in bounds for
                    // both `tile.out` and `dst`.
                    unsafe {
                        let v = _mm256_loadu_si256(tile.out.as_ptr().add(off).cast());
                        _mm256_storeu_si256(
                            dst.as_mut_ptr().add(off).cast(),
                            _mm256_xor_si256(v, bias),
                        );
                    }
                    off += 32;
                }
                pos += PAETH_TILE;
            }
        }

        for j in pos..n {
            row[j] =
                row[j].wrapping_add(scalar::paeth_predict(row[j - BPP], prev[j], prev[j - BPP]));
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn unfilter_paeth_avx2(row: &mut [u8], prev: &[u8], bpp: usize) {
        match bpp {
            3 => unfilter_paeth_bpp_avx2::<3>(row, prev),
            4 => unfilter_paeth_bpp_avx2::<4>(row, prev),
            6 => unfilter_paeth_bpp_avx2::<6>(row, prev),
            8 => unfilter_paeth_bpp_avx2::<8>(row, prev),
            _ => scalar::png_unfilter_paeth(row, prev, bpp),
        }
    }
}

pub(crate) mod codec_kernels {
    use crate::scalar::{
        self, JPEG_F32_C2_NC6, JPEG_F32_C6, JPEG_F32_NC2_NC6, JPEG_F32_T0, JPEG_F32_T1,
        JPEG_F32_T2, JPEG_F32_T3, JPEG_F32_Z1, JPEG_F32_Z2, JPEG_F32_Z3, JPEG_F32_Z4, JPEG_F32_Z5,
    };
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn jpeg_idct_1d_avx2<const PASS2: bool>(x: [__m256; 8]) -> [__m256; 8] {
        let s = if PASS2 { 0.125 } else { 1.0 };
        let ze = _mm256_mul_ps(_mm256_add_ps(x[2], x[6]), _mm256_set1_ps(JPEG_F32_C6 * s));
        let t2 = _mm256_add_ps(
            ze,
            _mm256_mul_ps(x[6], _mm256_set1_ps(JPEG_F32_NC2_NC6 * s)),
        );
        let t3 = _mm256_add_ps(ze, _mm256_mul_ps(x[2], _mm256_set1_ps(JPEG_F32_C2_NC6 * s)));
        let (t0, t1) = if PASS2 {
            let vs = _mm256_set1_ps(0.125);
            (
                _mm256_mul_ps(_mm256_add_ps(x[0], x[4]), vs),
                _mm256_mul_ps(_mm256_sub_ps(x[0], x[4]), vs),
            )
        } else {
            (_mm256_add_ps(x[0], x[4]), _mm256_sub_ps(x[0], x[4]))
        };
        let e0 = _mm256_add_ps(t0, t3);
        let e3 = _mm256_sub_ps(t0, t3);
        let e1 = _mm256_add_ps(t1, t2);
        let e2 = _mm256_sub_ps(t1, t2);

        let z1s = _mm256_add_ps(x[7], x[1]);
        let z2s = _mm256_add_ps(x[5], x[3]);
        let z3s = _mm256_add_ps(x[7], x[3]);
        let z4s = _mm256_add_ps(x[5], x[1]);
        let z5 = _mm256_mul_ps(_mm256_add_ps(z3s, z4s), _mm256_set1_ps(JPEG_F32_Z5 * s));
        let z1 = _mm256_mul_ps(z1s, _mm256_set1_ps(JPEG_F32_Z1 * s));
        let z2 = _mm256_mul_ps(z2s, _mm256_set1_ps(JPEG_F32_Z2 * s));
        let z3 = _mm256_add_ps(_mm256_mul_ps(z3s, _mm256_set1_ps(JPEG_F32_Z3 * s)), z5);
        let z4 = _mm256_add_ps(_mm256_mul_ps(z4s, _mm256_set1_ps(JPEG_F32_Z4 * s)), z5);
        let o0 = _mm256_add_ps(
            _mm256_mul_ps(x[7], _mm256_set1_ps(JPEG_F32_T0 * s)),
            _mm256_add_ps(z1, z3),
        );
        let o1 = _mm256_add_ps(
            _mm256_mul_ps(x[5], _mm256_set1_ps(JPEG_F32_T1 * s)),
            _mm256_add_ps(z2, z4),
        );
        let o2 = _mm256_add_ps(
            _mm256_mul_ps(x[3], _mm256_set1_ps(JPEG_F32_T2 * s)),
            _mm256_add_ps(z2, z3),
        );
        let o3 = _mm256_add_ps(
            _mm256_mul_ps(x[1], _mm256_set1_ps(JPEG_F32_T3 * s)),
            _mm256_add_ps(z1, z4),
        );

        [
            _mm256_add_ps(e0, o3),
            _mm256_add_ps(e1, o2),
            _mm256_add_ps(e2, o1),
            _mm256_add_ps(e3, o0),
            _mm256_sub_ps(e3, o0),
            _mm256_sub_ps(e2, o1),
            _mm256_sub_ps(e1, o2),
            _mm256_sub_ps(e0, o3),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn pack_store_8x8_u8(rows: [__m256; 8], out: &mut [u8], stride: usize) {
        let min_v = _mm256_set1_ps(-128.0);
        let max_v = _mm256_set1_ps(127.0);
        let magic = _mm256_set1_ps(384.5);
        let mask = _mm256_set1_epi32(0xFF);
        let ptr = out.as_mut_ptr();
        for pair in 0..4 {
            let r0 = _mm256_add_ps(
                _mm256_min_ps(_mm256_max_ps(rows[pair * 2], min_v), max_v),
                magic,
            );
            let r1 = _mm256_add_ps(
                _mm256_min_ps(_mm256_max_ps(rows[pair * 2 + 1], min_v), max_v),
                magic,
            );
            let i0 = _mm256_and_si256(_mm256_srli_epi32::<15>(_mm256_castps_si256(r0)), mask);
            let i1 = _mm256_and_si256(_mm256_srli_epi32::<15>(_mm256_castps_si256(r1)), mask);
            let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i0, i1));
            let b = _mm_packus_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
            let lo = _mm_cvtsi128_si64(b) as u64;
            let hi = _mm_extract_epi64::<1>(b) as u64;
            // SAFETY: callers validate `stride >= 8` and `out.len() >= 7 * stride + 8`,
            // so both `(2*pair)*stride..+8` and `(2*pair+1)*stride..+8` are in bounds.
            unsafe {
                ptr.add(pair * 2 * stride).cast::<u64>().write_unaligned(lo);
                ptr.add((pair * 2 + 1) * stride)
                    .cast::<u64>()
                    .write_unaligned(hi);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jpeg_idct_8x8_t_avx2(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
        let Some(need) = stride.checked_mul(7).and_then(|v| v.checked_add(8)) else {
            return;
        };
        if stride < 8 || out.len() < need {
            return;
        }
        let bp = block_t.as_ptr().cast::<i32>();
        // SAFETY: `block_t` is 64 contiguous `i32`s (8 rows of 32 bytes); unaligned loads.
        let inp = unsafe {
            [
                _mm256_cvtepi32_ps(_mm256_loadu_si256(bp.cast())),
                _mm256_cvtepi32_ps(_mm256_loadu_si256(bp.add(8).cast())),
                _mm256_cvtepi32_ps(_mm256_loadu_si256(bp.add(16).cast())),
                _mm256_cvtepi32_ps(_mm256_loadu_si256(bp.add(24).cast())),
                _mm256_cvtepi32_ps(_mm256_loadu_si256(bp.add(32).cast())),
                _mm256_cvtepi32_ps(_mm256_loadu_si256(bp.add(40).cast())),
                _mm256_cvtepi32_ps(_mm256_loadu_si256(bp.add(48).cast())),
                _mm256_cvtepi32_ps(_mm256_loadu_si256(bp.add(56).cast())),
            ]
        };
        let p = jpeg_idct_1d_avx2::<false>(inp);
        let t0 = _mm256_unpacklo_ps(p[0], p[1]);
        let t1 = _mm256_unpackhi_ps(p[0], p[1]);
        let t2 = _mm256_unpacklo_ps(p[2], p[3]);
        let t3 = _mm256_unpackhi_ps(p[2], p[3]);
        let t4 = _mm256_unpacklo_ps(p[4], p[5]);
        let t5 = _mm256_unpackhi_ps(p[4], p[5]);
        let t6 = _mm256_unpacklo_ps(p[6], p[7]);
        let t7 = _mm256_unpackhi_ps(p[6], p[7]);
        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        let ws = [
            _mm256_permute2f128_ps::<0x20>(s0, s4),
            _mm256_permute2f128_ps::<0x20>(s1, s5),
            _mm256_permute2f128_ps::<0x20>(s2, s6),
            _mm256_permute2f128_ps::<0x20>(s3, s7),
            _mm256_permute2f128_ps::<0x31>(s0, s4),
            _mm256_permute2f128_ps::<0x31>(s1, s5),
            _mm256_permute2f128_ps::<0x31>(s2, s6),
            _mm256_permute2f128_ps::<0x31>(s3, s7),
        ];
        let res = jpeg_idct_1d_avx2::<true>(ws);
        pack_store_8x8_u8(res, out, stride);
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jpeg_idct_8x8_t_low4_avx2(
        block_t: &[[i32; 8]; 8],
        out: &mut [u8],
        stride: usize,
    ) {
        let Some(need) = stride.checked_mul(7).and_then(|v| v.checked_add(8)) else {
            return;
        };
        if stride < 8 || out.len() < need {
            return;
        }
        let bp = block_t.as_ptr().cast::<i32>();
        // SAFETY: `block_t` is 64 contiguous `i32`s; reads 16 bytes from rows 0..4.
        let (x0, x1, x2, x3) = unsafe {
            (
                _mm_cvtepi32_ps(_mm_loadu_si128(bp.cast())),
                _mm_cvtepi32_ps(_mm_loadu_si128(bp.add(8).cast())),
                _mm_cvtepi32_ps(_mm_loadu_si128(bp.add(16).cast())),
                _mm_cvtepi32_ps(_mm_loadu_si128(bp.add(24).cast())),
            )
        };
        let t2 = _mm_mul_ps(x2, _mm_set1_ps(JPEG_F32_C6));
        let t3 = _mm_add_ps(t2, _mm_mul_ps(x2, _mm_set1_ps(JPEG_F32_C2_NC6)));
        let e0 = _mm_add_ps(x0, t3);
        let e3 = _mm_sub_ps(x0, t3);
        let e1 = _mm_add_ps(x0, t2);
        let e2 = _mm_sub_ps(x0, t2);
        let z5 = _mm_mul_ps(_mm_add_ps(x3, x1), _mm_set1_ps(JPEG_F32_Z5));
        let z1 = _mm_mul_ps(x1, _mm_set1_ps(JPEG_F32_Z1));
        let z2 = _mm_mul_ps(x3, _mm_set1_ps(JPEG_F32_Z2));
        let z3 = _mm_add_ps(_mm_mul_ps(x3, _mm_set1_ps(JPEG_F32_Z3)), z5);
        let z4 = _mm_add_ps(_mm_mul_ps(x1, _mm_set1_ps(JPEG_F32_Z4)), z5);
        let o0 = _mm_add_ps(z1, z3);
        let o1 = _mm_add_ps(z2, z4);
        let o2 = _mm_add_ps(_mm_mul_ps(x3, _mm_set1_ps(JPEG_F32_T2)), _mm_add_ps(z2, z3));
        let o3 = _mm_add_ps(_mm_mul_ps(x1, _mm_set1_ps(JPEG_F32_T3)), _mm_add_ps(z1, z4));

        let q0 = _mm256_set_m128(_mm_sub_ps(e3, o0), _mm_add_ps(e0, o3));
        let q1 = _mm256_set_m128(_mm_sub_ps(e2, o1), _mm_add_ps(e1, o2));
        let q2 = _mm256_set_m128(_mm_sub_ps(e1, o2), _mm_add_ps(e2, o1));
        let q3 = _mm256_set_m128(_mm_sub_ps(e0, o3), _mm_add_ps(e3, o0));
        let u0 = _mm256_unpacklo_ps(q0, q1);
        let u1 = _mm256_unpackhi_ps(q0, q1);
        let u2 = _mm256_unpacklo_ps(q2, q3);
        let u3 = _mm256_unpackhi_ps(q2, q3);
        let w0 = _mm256_shuffle_ps::<0x44>(u0, u2);
        let w1 = _mm256_shuffle_ps::<0xEE>(u0, u2);
        let w2 = _mm256_shuffle_ps::<0x44>(u1, u3);
        let w3 = _mm256_shuffle_ps::<0xEE>(u1, u3);

        let pt2 = _mm256_mul_ps(w2, _mm256_set1_ps(JPEG_F32_C6 * 0.125));
        let pt3 = _mm256_add_ps(
            pt2,
            _mm256_mul_ps(w2, _mm256_set1_ps(JPEG_F32_C2_NC6 * 0.125)),
        );
        let pt0 = _mm256_mul_ps(w0, _mm256_set1_ps(0.125));
        let pe0 = _mm256_add_ps(pt0, pt3);
        let pe3 = _mm256_sub_ps(pt0, pt3);
        let pe1 = _mm256_add_ps(pt0, pt2);
        let pe2 = _mm256_sub_ps(pt0, pt2);
        let pz5 = _mm256_mul_ps(_mm256_add_ps(w3, w1), _mm256_set1_ps(JPEG_F32_Z5 * 0.125));
        let pz1 = _mm256_mul_ps(w1, _mm256_set1_ps(JPEG_F32_Z1 * 0.125));
        let pz2 = _mm256_mul_ps(w3, _mm256_set1_ps(JPEG_F32_Z2 * 0.125));
        let pz3 = _mm256_add_ps(_mm256_mul_ps(w3, _mm256_set1_ps(JPEG_F32_Z3 * 0.125)), pz5);
        let pz4 = _mm256_add_ps(_mm256_mul_ps(w1, _mm256_set1_ps(JPEG_F32_Z4 * 0.125)), pz5);
        let po0 = _mm256_add_ps(pz1, pz3);
        let po1 = _mm256_add_ps(pz2, pz4);
        let po2 = _mm256_add_ps(
            _mm256_mul_ps(w3, _mm256_set1_ps(JPEG_F32_T2 * 0.125)),
            _mm256_add_ps(pz2, pz3),
        );
        let po3 = _mm256_add_ps(
            _mm256_mul_ps(w1, _mm256_set1_ps(JPEG_F32_T3 * 0.125)),
            _mm256_add_ps(pz1, pz4),
        );
        pack_store_8x8_u8(
            [
                _mm256_add_ps(pe0, po3),
                _mm256_add_ps(pe1, po2),
                _mm256_add_ps(pe2, po1),
                _mm256_add_ps(pe3, po0),
                _mm256_sub_ps(pe3, po0),
                _mm256_sub_ps(pe2, po1),
                _mm256_sub_ps(pe1, po2),
                _mm256_sub_ps(pe0, po3),
            ],
            out,
            stride,
        );
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jpeg_ycbcr_to_rgb_avx2(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
        let n = y.len().min(cb.len()).min(cr.len()).min(out.len() / 3);
        let c128 = _mm256_set1_epi16(128);
        let cr_r = _mm256_set1_epi16(26_345);
        let cb_b = _mm256_set1_epi16(-14_942);
        let c46 = _mm256_set1_epi16(46);
        let c25 = _mm256_set1_epi16(25);
        let c88 = _mm256_set1_epi16(88);
        let c73 = _mm256_set1_epi16(73);

        // Interleave masks mapping 16 planar (r, g, b) bytes into 3x16 RGB24 bytes.
        let mr0 = _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
        let mg0 = _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
        let mb0 = _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);
        let mr1 = _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1);
        let mg1 = _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10);
        let mb1 = _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1);
        let mr2 = _mm_setr_epi8(
            -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1,
        );
        let mg2 = _mm_setr_epi8(
            -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1,
        );
        let mb2 = _mm_setr_epi8(
            10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15,
        );

        let yp = y.as_ptr();
        let cbp = cb.as_ptr();
        let crp = cr.as_ptr();
        let op = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n <= min(y.len(), cb.len(), cr.len())`; unaligned 16-byte loads.
            let (yi, cbi, cri) = unsafe {
                (
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(yp.add(i).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(cbp.add(i).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(crp.add(i).cast())),
                )
            };
            let cbs = _mm256_sub_epi16(cbi, c128);
            let crs = _mm256_sub_epi16(cri, c128);
            let r_hi = _mm256_mulhi_epi16(_mm256_slli_epi16::<8>(crs), cr_r);
            let r = _mm256_add_epi16(
                _mm256_add_epi16(yi, crs),
                _mm256_srai_epi16::<8>(_mm256_add_epi16(r_hi, c128)),
            );
            let b_hi = _mm256_mulhi_epi16(_mm256_slli_epi16::<8>(cbs), cb_b);
            let b = _mm256_add_epi16(
                _mm256_add_epi16(yi, _mm256_slli_epi16::<1>(cbs)),
                _mm256_srai_epi16::<8>(_mm256_add_epi16(b_hi, c128)),
            );
            let g_lo = _mm256_srai_epi16::<8>(_mm256_sub_epi16(
                _mm256_mullo_epi16(crs, c46),
                _mm256_mullo_epi16(cbs, c25),
            ));
            let g_hi = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_sub_epi16(c128, _mm256_mullo_epi16(cbs, c88)),
                    _mm256_mullo_epi16(crs, c73),
                ),
                g_lo,
            );
            let g = _mm256_add_epi16(_mm256_sub_epi16(yi, crs), _mm256_srai_epi16::<8>(g_hi));

            let r8 = _mm_packus_epi16(_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r));
            let g8 = _mm_packus_epi16(_mm256_castsi256_si128(g), _mm256_extracti128_si256::<1>(g));
            let b8 = _mm_packus_epi16(_mm256_castsi256_si128(b), _mm256_extracti128_si256::<1>(b));

            let o0 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(r8, mr0), _mm_shuffle_epi8(g8, mg0)),
                _mm_shuffle_epi8(b8, mb0),
            );
            let o1 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(r8, mr1), _mm_shuffle_epi8(g8, mg1)),
                _mm_shuffle_epi8(b8, mb1),
            );
            let o2 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(r8, mr2), _mm_shuffle_epi8(g8, mg2)),
                _mm_shuffle_epi8(b8, mb2),
            );
            // SAFETY: `(i + 16) * 3 <= n * 3 <= out.len()`; three unaligned 16-byte stores.
            unsafe {
                let d = op.add(i * 3);
                _mm_storeu_si128(d.cast(), o0);
                _mm_storeu_si128(d.add(16).cast(), o1);
                _mm_storeu_si128(d.add(32).cast(), o2);
            }
            i += 16;
        }
        if i < n {
            scalar::jpeg_ycbcr_to_rgb(&y[i..n], &cb[i..n], &cr[i..n], &mut out[i * 3..n * 3]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jpeg_upsample_h2v2_avx2(near: &[u8], far: &[u8], out: &mut [u8]) {
        let in_w = near.len().min(far.len()).min(out.len() / 2);
        if in_w < 17 {
            scalar::jpeg_upsample_h2v2(near, far, out);
            return;
        }
        let t0 = 3 * u16::from(near[0]) + u16::from(far[0]);
        out[0] = ((t0 + 2) >> 2) as u8;

        let pairs = in_w - 1;
        let c8 = _mm256_set1_epi16(8);
        let np = near.as_ptr();
        let fp = far.as_ptr();
        let op = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= pairs {
            // SAFETY: `i + 17 <= pairs + 1 == in_w <= min(near.len(), far.len())`.
            let (nl, nr, fl, fr) = unsafe {
                (
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(np.add(i).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(np.add(i + 1).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(fp.add(i).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(fp.add(i + 1).cast())),
                )
            };
            let a = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16::<1>(nl), nl), fl);
            let b = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16::<1>(nr), nr), fr);
            let s = _mm256_add_epi16(_mm256_add_epi16(a, b), c8);
            // Max `s + 2*a = 4 * 1020 + 8 = 4088`, so `>> 4` lies in `0..=255`.
            let lo = _mm256_srli_epi16::<4>(_mm256_add_epi16(s, _mm256_slli_epi16::<1>(a)));
            let hi = _mm256_srli_epi16::<4>(_mm256_add_epi16(s, _mm256_slli_epi16::<1>(b)));
            let packed = _mm256_or_si256(lo, _mm256_slli_epi16::<8>(hi));
            // SAFETY: `1 + i * 2 + 32 <= 1 + pairs * 2 == in_w * 2 - 1 < out.len()`.
            unsafe {
                _mm256_storeu_si256(op.add(1 + i * 2).cast(), packed);
            }
            i += 16;
        }
        for j in i..pairs {
            let a = 3 * u16::from(near[j]) + u16::from(far[j]);
            let b = 3 * u16::from(near[j + 1]) + u16::from(far[j + 1]);
            out[1 + j * 2] = ((3 * a + b + 8) >> 4) as u8;
            out[2 + j * 2] = ((a + 3 * b + 8) >> 4) as u8;
        }
        let t_last = 3 * u16::from(near[in_w - 1]) + u16::from(far[in_w - 1]);
        out[in_w * 2 - 1] = ((t_last + 2) >> 2) as u8;
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8l_subtract_green_avx2(px: &mut [[u8; 4]]) {
        let n = px.len();
        let shuf = _mm256_setr_epi8(
            1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1,
            9, -1, 9, -1, 13, -1, 13, -1,
        );
        let ptr = px.as_mut_ptr().cast::<u8>();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `(i + 8) * 4 <= n * 4 == px` byte length; unaligned 32-byte load/store.
            unsafe {
                let p = ptr.add(i * 4).cast::<__m256i>();
                let v = _mm256_loadu_si256(p);
                _mm256_storeu_si256(p, _mm256_add_epi8(v, _mm256_shuffle_epi8(v, shuf)));
            }
            i += 8;
        }
        if i < n {
            scalar::vp8l_subtract_green(&mut px[i..]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8l_inverse_color_run_avx2(px: &mut [[u8; 4]], r2b: i8, g2b: i8, g2r: i8) {
        let n = px.len();
        if n == 0 || (r2b == 0 && g2b == 0 && g2r == 0) {
            return;
        }
        let vr2b = _mm256_set1_epi16(i16::from(r2b));
        let vg2b = _mm256_set1_epi16(i16::from(g2b));
        let vg2r = _mm256_set1_epi16(i16::from(g2r));
        let lo_mask = _mm256_set1_epi32(0xFF);
        let ptr = px.as_mut_ptr().cast::<u8>();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `(i + 8) * 4 <= n * 4 == px` byte length; unaligned 32-byte load/store.
            unsafe {
                let p = ptr.add(i * 4).cast::<__m256i>();
                let v = _mm256_loadu_si256(p);
                // Even i16 lane of each RGBA u32 holds `g` sign-extended to i16.
                let g = _mm256_srai_epi16::<8>(v);
                let dr =
                    _mm256_and_si256(_mm256_srai_epi16::<5>(_mm256_mullo_epi16(g, vg2r)), lo_mask);
                let v = _mm256_add_epi8(v, dr);
                // Even i16 lane now holds updated `nr` sign-extended to i16.
                let nr = _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(v));
                let db1 = _mm256_srai_epi16::<5>(_mm256_mullo_epi16(g, vg2b));
                let db2 = _mm256_srai_epi16::<5>(_mm256_mullo_epi16(nr, vr2b));
                let db =
                    _mm256_slli_epi32::<16>(_mm256_and_si256(_mm256_add_epi8(db1, db2), lo_mask));
                _mm256_storeu_si256(p, _mm256_add_epi8(v, db));
            }
            i += 8;
        }
        if i < n {
            scalar::vp8l_inverse_color_run(&mut px[i..], r2b, g2b, g2r);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn floor_avg_u8(a: __m128i, b: __m128i, ones: __m128i) -> __m128i {
        // `(a + b) >> 1 == !pavgb(!a, !b)` for all `a, b in 0..=255`.
        _mm_xor_si128(
            _mm_avg_epu8(_mm_xor_si128(a, ones), _mm_xor_si128(b, ones)),
            ones,
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn floor_avg_u8_256(a: __m256i, b: __m256i, ones: __m256i) -> __m256i {
        _mm256_xor_si256(
            _mm256_avg_epu8(_mm256_xor_si256(a, ones), _mm256_xor_si256(b, ones)),
            ones,
        )
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8l_predictor_run_avx2(
        mode: u8,
        prev_win: &[[u8; 4]],
        cur: &mut [[u8; 4]],
        left: [u8; 4],
    ) -> [u8; 4] {
        let n = cur.len().min(prev_win.len().saturating_sub(2));
        if n == 0 {
            return left;
        }
        let cur = &mut cur[..n];
        let pp = prev_win.as_ptr().cast::<u8>();
        let cp = cur.as_mut_ptr().cast::<u8>();
        let ones = _mm_set1_epi8(-1);
        let mut l = _mm_cvtsi32_si128(i32::from_ne_bytes(left));

        match mode {
            0 => {
                let add = _mm256_set1_epi32(i32::from_ne_bytes([0, 0, 0, 255]));
                let mut i = 0usize;
                while i + 8 <= n {
                    // SAFETY: `(i + 8) * 4 <= n * 4 == cur` byte length.
                    unsafe {
                        let p = cp.add(i * 4).cast::<__m256i>();
                        _mm256_storeu_si256(p, _mm256_add_epi8(_mm256_loadu_si256(p), add));
                    }
                    i += 8;
                }
                for px in &mut cur[i..] {
                    px[3] = px[3].wrapping_add(255);
                }
                return cur[n - 1];
            }
            1 => {
                cur[0] = [
                    cur[0][0].wrapping_add(left[0]),
                    cur[0][1].wrapping_add(left[1]),
                    cur[0][2].wrapping_add(left[2]),
                    cur[0][3].wrapping_add(left[3]),
                ];
                super::png_kernels::unfilter_sub_avx2(cur.as_flattened_mut(), 4);
                return cur[n - 1];
            }
            2..=4 => {
                let off = match mode {
                    2 => 1,
                    3 => 2,
                    _ => 0,
                };
                super::png_kernels::unfilter_up_avx2(
                    cur.as_flattened_mut(),
                    prev_win[off..off + n].as_flattened(),
                );
                return cur[n - 1];
            }
            8 | 9 => {
                let off = if mode == 8 { 0 } else { 1 };
                let ones256 = _mm256_set1_epi8(-1);
                let mut i = 0usize;
                while i + 8 <= n {
                    // SAFETY: `off + i + 9 <= n + 2 <= prev_win.len()` and `i + 8 <= n`.
                    unsafe {
                        let a = _mm256_loadu_si256(pp.add((off + i) * 4).cast());
                        let b = _mm256_loadu_si256(pp.add((off + i + 1) * 4).cast());
                        let dp = cp.add(i * 4).cast::<__m256i>();
                        let d = _mm256_loadu_si256(dp);
                        _mm256_storeu_si256(
                            dp,
                            _mm256_add_epi8(d, floor_avg_u8_256(a, b, ones256)),
                        );
                    }
                    i += 8;
                }
                if i < n {
                    return scalar::vp8l_predictor_run(
                        mode,
                        &prev_win[i..n + 2],
                        &mut cur[i..],
                        left,
                    );
                }
                return cur[n - 1];
            }
            5 => {
                for i in 0..n {
                    let t = _mm_cvtsi32_si128(i32::from_ne_bytes(prev_win[i + 1]));
                    let tr = _mm_cvtsi32_si128(i32::from_ne_bytes(prev_win[i + 2]));
                    let d = _mm_cvtsi32_si128(i32::from_ne_bytes(cur[i]));
                    let p = floor_avg_u8(floor_avg_u8(l, tr, ones), t, ones);
                    l = _mm_add_epi8(d, p);
                    cur[i] = _mm_cvtsi128_si32(l).to_ne_bytes();
                }
            }
            6 | 7 => {
                let off = if mode == 6 { 0 } else { 1 };
                for (d_px, &p_px) in cur.iter_mut().zip(&prev_win[off..off + n]) {
                    let b = _mm_cvtsi32_si128(i32::from_ne_bytes(p_px));
                    let d = _mm_cvtsi32_si128(i32::from_ne_bytes(*d_px));
                    l = _mm_add_epi8(d, floor_avg_u8(l, b, ones));
                    *d_px = _mm_cvtsi128_si32(l).to_ne_bytes();
                }
            }
            10 => {
                for i in 0..n {
                    let tl = _mm_cvtsi32_si128(i32::from_ne_bytes(prev_win[i]));
                    let t = _mm_cvtsi32_si128(i32::from_ne_bytes(prev_win[i + 1]));
                    let tr = _mm_cvtsi32_si128(i32::from_ne_bytes(prev_win[i + 2]));
                    let d = _mm_cvtsi32_si128(i32::from_ne_bytes(cur[i]));
                    let p =
                        floor_avg_u8(floor_avg_u8(l, tl, ones), floor_avg_u8(t, tr, ones), ones);
                    l = _mm_add_epi8(d, p);
                    cur[i] = _mm_cvtsi128_si32(l).to_ne_bytes();
                }
            }
            11 => {
                // Upper 12 bytes of `l`, `t`, `tl`, `d` remain strictly zero so `psadbw`
                // sums only the 4 RGBA channels.
                let zero_shuf = _mm_setzero_si128();
                for (d_px, (&tl_px, &t_px)) in cur
                    .iter_mut()
                    .zip(prev_win[..n].iter().zip(&prev_win[1..n + 1]))
                {
                    let tl = _mm_cvtsi32_si128(i32::from_ne_bytes(tl_px));
                    let t = _mm_cvtsi32_si128(i32::from_ne_bytes(t_px));
                    let d = _mm_cvtsi32_si128(i32::from_ne_bytes(*d_px));
                    let pl = _mm_sad_epu8(t, tl);
                    let pt = _mm_sad_epu8(l, tl);
                    let take_l = _mm_shuffle_epi8(_mm_cmpgt_epi16(pt, pl), zero_shuf);
                    let p = _mm_blendv_epi8(t, l, take_l);
                    l = _mm_add_epi8(d, p);
                    *d_px = _mm_cvtsi128_si32(l).to_ne_bytes();
                }
            }
            12 => {
                // `clamp(l + t - tl, 0, 255) == psubusb(paddusb(l, sat(t-tl)), sat(tl-t))`.
                for (d_px, (&tl_px, &t_px)) in cur
                    .iter_mut()
                    .zip(prev_win[..n].iter().zip(&prev_win[1..n + 1]))
                {
                    let tl = _mm_cvtsi32_si128(i32::from_ne_bytes(tl_px));
                    let t = _mm_cvtsi32_si128(i32::from_ne_bytes(t_px));
                    let d = _mm_cvtsi32_si128(i32::from_ne_bytes(*d_px));
                    let pos = _mm_subs_epu8(t, tl);
                    let neg = _mm_subs_epu8(tl, t);
                    let p = _mm_subs_epu8(_mm_adds_epu8(l, pos), neg);
                    l = _mm_add_epi8(d, p);
                    *d_px = _mm_cvtsi128_si32(l).to_ne_bytes();
                }
            }
            _ => {
                // Mode 13: `a = floor_avg(l, t)`, `clamp(a + trunc((a - tl) / 2), 0, 255)`.
                let m7f = _mm_set1_epi8(0x7F);
                for (d_px, (&tl_px, &t_px)) in cur
                    .iter_mut()
                    .zip(prev_win[..n].iter().zip(&prev_win[1..n + 1]))
                {
                    let tl = _mm_cvtsi32_si128(i32::from_ne_bytes(tl_px));
                    let t = _mm_cvtsi32_si128(i32::from_ne_bytes(t_px));
                    let d = _mm_cvtsi32_si128(i32::from_ne_bytes(*d_px));
                    let a = floor_avg_u8(l, t, ones);
                    let pos = _mm_and_si128(_mm_srli_epi16::<1>(_mm_subs_epu8(a, tl)), m7f);
                    let neg = _mm_and_si128(_mm_srli_epi16::<1>(_mm_subs_epu8(tl, a)), m7f);
                    let p = _mm_subs_epu8(_mm_adds_epu8(a, pos), neg);
                    l = _mm_add_epi8(d, p);
                    *d_px = _mm_cvtsi128_si32(l).to_ne_bytes();
                }
            }
        }
        _mm_cvtsi128_si32(l).to_ne_bytes()
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn rgba_to_rgb_compact_avx2(buf: &mut [u8]) -> usize {
        let n = buf.len() / 4;
        let shuf = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        let ptr = buf.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i * 4 + 16 <= n * 4 <= buf.len()`, and `i * 3 + 16 <= i * 4 + 16`,
            // so the 16-byte store stays strictly within already-read bytes and `buf`.
            unsafe {
                let v = _mm_loadu_si128(ptr.add(i * 4).cast());
                _mm_storeu_si128(ptr.add(i * 3).cast(), _mm_shuffle_epi8(v, shuf));
            }
            i += 4;
        }
        for j in i..n {
            let s = j * 4;
            let d = j * 3;
            let (r, g, b) = (buf[s], buf[s + 1], buf[s + 2]);
            buf[d] = r;
            buf[d + 1] = g;
            buf[d + 2] = b;
        }
        n * 3
    }

    #[target_feature(enable = "avx2,f16c")]
    pub(crate) fn exr_f16_to_f32_bits_f16c(src: &[u16], dst: &mut [u32]) {
        let n = src.len().min(dst.len());
        let abs_mask = _mm_set1_epi16(0x7fff);
        let inf = _mm_set1_epi16(0x7c00);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= min(src.len(), dst.len())`; unaligned 16-byte load.
            let h = unsafe { _mm_loadu_si128(sp.add(i).cast()) };
            // `vcvtph2ps` quiets signaling NaNs; route any NaN-containing lane group to
            // scalar so exact binary16 NaN payloads are preserved bit-for-bit.
            let is_nan = _mm_cmpgt_epi16(_mm_and_si128(h, abs_mask), inf);
            if _mm_testz_si128(is_nan, is_nan) != 0 {
                let f = _mm256_castps_si256(_mm256_cvtph_ps(h));
                // SAFETY: `i + 8 <= n <= dst.len()`; unaligned 32-byte store.
                unsafe { _mm256_storeu_si256(dp.add(i).cast(), f) };
            } else {
                scalar::exr_f16_to_f32_bits(&src[i..i + 8], &mut dst[i..i + 8]);
            }
            i += 8;
        }
        if i < n {
            scalar::exr_f16_to_f32_bits(&src[i..n], &mut dst[i..n]);
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    pub(crate) fn exr_f32_to_f16_bits_f16c(src: &[f32], dst: &mut [u16]) {
        let n = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= min(src.len(), dst.len())`; unaligned 32B load / 16B store.
            unsafe {
                let v = _mm256_loadu_ps(sp.add(i));
                let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
                _mm_storeu_si128(dp.add(i).cast(), h);
            }
            i += 8;
        }
        if i < n {
            scalar::exr_f32_to_f16_bits(&src[i..n], &mut dst[i..n]);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_8x8_ps(p: [__m256; 8]) -> [__m256; 8] {
        let t0 = _mm256_unpacklo_ps(p[0], p[1]);
        let t1 = _mm256_unpackhi_ps(p[0], p[1]);
        let t2 = _mm256_unpacklo_ps(p[2], p[3]);
        let t3 = _mm256_unpackhi_ps(p[2], p[3]);
        let t4 = _mm256_unpacklo_ps(p[4], p[5]);
        let t5 = _mm256_unpackhi_ps(p[4], p[5]);
        let t6 = _mm256_unpacklo_ps(p[6], p[7]);
        let t7 = _mm256_unpackhi_ps(p[6], p[7]);
        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        [
            _mm256_permute2f128_ps::<0x20>(s0, s4),
            _mm256_permute2f128_ps::<0x20>(s1, s5),
            _mm256_permute2f128_ps::<0x20>(s2, s6),
            _mm256_permute2f128_ps::<0x20>(s3, s7),
            _mm256_permute2f128_ps::<0x31>(s0, s4),
            _mm256_permute2f128_ps::<0x31>(s1, s5),
            _mm256_permute2f128_ps::<0x31>(s2, s6),
            _mm256_permute2f128_ps::<0x31>(s3, s7),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn dwa_idct_1d_avx2(y: [__m256; 8]) -> [__m256; 8] {
        let a = _mm256_set1_ps(scalar::DWA_IDCT_A);
        let b = _mm256_set1_ps(scalar::DWA_IDCT_B);
        let c = _mm256_set1_ps(scalar::DWA_IDCT_C);
        let d = _mm256_set1_ps(scalar::DWA_IDCT_D);
        let e = _mm256_set1_ps(scalar::DWA_IDCT_E);
        let f = _mm256_set1_ps(scalar::DWA_IDCT_F);
        let g = _mm256_set1_ps(scalar::DWA_IDCT_G);

        let t0 = _mm256_mul_ps(a, _mm256_add_ps(y[0], y[4]));
        let t3 = _mm256_mul_ps(a, _mm256_sub_ps(y[0], y[4]));
        let t1 = _mm256_add_ps(_mm256_mul_ps(c, y[2]), _mm256_mul_ps(f, y[6]));
        let t2 = _mm256_sub_ps(_mm256_mul_ps(f, y[2]), _mm256_mul_ps(c, y[6]));
        let g0 = _mm256_add_ps(t0, t1);
        let g1 = _mm256_add_ps(t3, t2);
        let g2 = _mm256_sub_ps(t3, t2);
        let g3 = _mm256_sub_ps(t0, t1);

        let b0 = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(b, y[1]), _mm256_mul_ps(d, y[3])),
                _mm256_mul_ps(e, y[5]),
            ),
            _mm256_mul_ps(g, y[7]),
        );
        let b1 = _mm256_sub_ps(
            _mm256_sub_ps(
                _mm256_sub_ps(_mm256_mul_ps(d, y[1]), _mm256_mul_ps(g, y[3])),
                _mm256_mul_ps(b, y[5]),
            ),
            _mm256_mul_ps(e, y[7]),
        );
        let b2 = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_sub_ps(_mm256_mul_ps(e, y[1]), _mm256_mul_ps(b, y[3])),
                _mm256_mul_ps(g, y[5]),
            ),
            _mm256_mul_ps(d, y[7]),
        );
        let b3 = _mm256_sub_ps(
            _mm256_add_ps(
                _mm256_sub_ps(_mm256_mul_ps(g, y[1]), _mm256_mul_ps(e, y[3])),
                _mm256_mul_ps(d, y[5]),
            ),
            _mm256_mul_ps(b, y[7]),
        );
        [
            _mm256_add_ps(g0, b0),
            _mm256_add_ps(g1, b1),
            _mm256_add_ps(g2, b2),
            _mm256_add_ps(g3, b3),
            _mm256_sub_ps(g3, b3),
            _mm256_sub_ps(g2, b2),
            _mm256_sub_ps(g1, b1),
            _mm256_sub_ps(g0, b0),
        ]
    }

    #[target_feature(enable = "avx2,f16c")]
    pub(crate) fn exr_dwa_idct_8x8_f16_avx2(src: &[u16; 64], dst: &mut [f32; 64]) {
        let sp = src.as_ptr();
        // SAFETY: `src` is 64 contiguous `u16`s (8 rows of 16 bytes); unaligned loads.
        let rows = unsafe {
            [
                _mm256_cvtph_ps(_mm_loadu_si128(sp.cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(sp.add(8).cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(sp.add(16).cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(sp.add(24).cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(sp.add(32).cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(sp.add(40).cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(sp.add(48).cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(sp.add(56).cast())),
            ]
        };
        let p1 = transpose_8x8_ps(dwa_idct_1d_avx2(transpose_8x8_ps(rows)));
        let p2 = dwa_idct_1d_avx2(p1);
        let dp = dst.as_mut_ptr();
        // SAFETY: `dst` is 64 contiguous `f32`s (8 rows of 32 bytes); unaligned stores.
        unsafe {
            for (r, v) in p2.into_iter().enumerate() {
                _mm256_storeu_ps(dp.add(r * 8), v);
            }
        }
    }
}
