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

    /// L1-tiled 1D vertical convolution using a 2-pair (or 4-tap) tap-outer loop
    /// so at most 5–6 row streams share any L1D cache set simultaneously, avoiding
    /// 8-way set thrashing on power-of-two (`4,096 B`-multiple) row strides.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn convolve_v_row_rgba_f32(
        src_rows: &[&[[f32; 4]]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
    ) {
        const TILE_X: usize = 128;
        let taps = src_rows.len().min(kernel.len());
        if dst_row.is_empty() {
            return;
        }
        if taps == 0 {
            dst_row.fill([0.0; 4]);
            return;
        }
        let rows = &src_rows[..taps];
        let kslice = &kernel[..taps];
        let mut n = dst_row.len();
        for row in rows {
            n = n.min(row.len());
        }
        if n == 0 {
            return;
        }
        let dst = &mut dst_row[..n];

        if is_symmetric_odd(kslice) {
            let mid = taps / 2;
            let wc = kslice[mid];
            let crow = &rows[mid][..n];
            for (ti, dst_tile) in dst.chunks_mut(TILE_X).enumerate() {
                let base = ti * TILE_X;
                let end = base + dst_tile.len();
                let df = dst_tile.as_flattened_mut();
                let len_f = df.len();
                let dp = df.as_mut_ptr();
                let cp = crow[base..end].as_ptr().cast::<f32>();
                let cw = _mm256_set1_ps(wc);
                let cw4 = _mm_set1_ps(wc);
                let mut ki = 0usize;

                if mid >= 2 {
                    let a0 = rows[0][base..end].as_ptr().cast::<f32>();
                    let b0 = rows[taps - 1][base..end].as_ptr().cast::<f32>();
                    let a1 = rows[1][base..end].as_ptr().cast::<f32>();
                    let b1 = rows[taps - 2][base..end].as_ptr().cast::<f32>();
                    let w0 = _mm256_set1_ps(kslice[0]);
                    let w1 = _mm256_set1_ps(kslice[1]);
                    let mut off = 0usize;
                    // SAFETY: `df` and every `rows[..][base..end]` slice contain `len_f`
                    // `f32`s (`len_f % 4 == 0`), and `off + width <= len_f` on each branch.
                    unsafe {
                        while off + 16 <= len_f {
                            let c0 = _mm256_mul_ps(_mm256_loadu_ps(cp.add(off)), cw);
                            let c1 = _mm256_mul_ps(_mm256_loadu_ps(cp.add(off + 8)), cw);
                            let s00 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off)),
                                _mm256_loadu_ps(b0.add(off)),
                            );
                            let s01 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off + 8)),
                                _mm256_loadu_ps(b0.add(off + 8)),
                            );
                            let r0 = _mm256_fmadd_ps(s00, w0, c0);
                            let r1 = _mm256_fmadd_ps(s01, w0, c1);
                            let s10 = _mm256_add_ps(
                                _mm256_loadu_ps(a1.add(off)),
                                _mm256_loadu_ps(b1.add(off)),
                            );
                            let s11 = _mm256_add_ps(
                                _mm256_loadu_ps(a1.add(off + 8)),
                                _mm256_loadu_ps(b1.add(off + 8)),
                            );
                            _mm256_storeu_ps(dp.add(off), _mm256_fmadd_ps(s10, w1, r0));
                            _mm256_storeu_ps(dp.add(off + 8), _mm256_fmadd_ps(s11, w1, r1));
                            off += 16;
                        }
                        if off + 8 <= len_f {
                            let c0 = _mm256_mul_ps(_mm256_loadu_ps(cp.add(off)), cw);
                            let s0 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off)),
                                _mm256_loadu_ps(b0.add(off)),
                            );
                            let s1 = _mm256_add_ps(
                                _mm256_loadu_ps(a1.add(off)),
                                _mm256_loadu_ps(b1.add(off)),
                            );
                            let r = _mm256_fmadd_ps(s0, w0, c0);
                            _mm256_storeu_ps(dp.add(off), _mm256_fmadd_ps(s1, w1, r));
                            off += 8;
                        }
                        if off + 4 <= len_f {
                            let c0 = _mm_mul_ps(_mm_loadu_ps(cp.add(off)), cw4);
                            let s0 =
                                _mm_add_ps(_mm_loadu_ps(a0.add(off)), _mm_loadu_ps(b0.add(off)));
                            let s1 =
                                _mm_add_ps(_mm_loadu_ps(a1.add(off)), _mm_loadu_ps(b1.add(off)));
                            let r = _mm_fmadd_ps(s0, _mm_set1_ps(kslice[0]), c0);
                            _mm_storeu_ps(dp.add(off), _mm_fmadd_ps(s1, _mm_set1_ps(kslice[1]), r));
                        }
                    }
                    ki = 2;
                } else if mid == 1 {
                    let a0 = rows[0][base..end].as_ptr().cast::<f32>();
                    let b0 = rows[taps - 1][base..end].as_ptr().cast::<f32>();
                    let w0 = _mm256_set1_ps(kslice[0]);
                    let mut off = 0usize;
                    // SAFETY: `df`, `cp`, `a0`, `b0` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 16 <= len_f {
                            let c0 = _mm256_mul_ps(_mm256_loadu_ps(cp.add(off)), cw);
                            let c1 = _mm256_mul_ps(_mm256_loadu_ps(cp.add(off + 8)), cw);
                            let s0 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off)),
                                _mm256_loadu_ps(b0.add(off)),
                            );
                            let s1 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off + 8)),
                                _mm256_loadu_ps(b0.add(off + 8)),
                            );
                            _mm256_storeu_ps(dp.add(off), _mm256_fmadd_ps(s0, w0, c0));
                            _mm256_storeu_ps(dp.add(off + 8), _mm256_fmadd_ps(s1, w0, c1));
                            off += 16;
                        }
                        if off + 8 <= len_f {
                            let c0 = _mm256_mul_ps(_mm256_loadu_ps(cp.add(off)), cw);
                            let s0 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off)),
                                _mm256_loadu_ps(b0.add(off)),
                            );
                            _mm256_storeu_ps(dp.add(off), _mm256_fmadd_ps(s0, w0, c0));
                            off += 8;
                        }
                        if off + 4 <= len_f {
                            let c0 = _mm_mul_ps(_mm_loadu_ps(cp.add(off)), cw4);
                            let s0 =
                                _mm_add_ps(_mm_loadu_ps(a0.add(off)), _mm_loadu_ps(b0.add(off)));
                            _mm_storeu_ps(
                                dp.add(off),
                                _mm_fmadd_ps(s0, _mm_set1_ps(kslice[0]), c0),
                            );
                        }
                    }
                    ki = 1;
                } else {
                    let mut off = 0usize;
                    // SAFETY: `df` and `cp` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 8 <= len_f {
                            _mm256_storeu_ps(
                                dp.add(off),
                                _mm256_mul_ps(_mm256_loadu_ps(cp.add(off)), cw),
                            );
                            off += 8;
                        }
                        if off + 4 <= len_f {
                            _mm_storeu_ps(dp.add(off), _mm_mul_ps(_mm_loadu_ps(cp.add(off)), cw4));
                        }
                    }
                }

                while ki + 1 < mid {
                    let a0 = rows[ki][base..end].as_ptr().cast::<f32>();
                    let b0 = rows[taps - 1 - ki][base..end].as_ptr().cast::<f32>();
                    let a1 = rows[ki + 1][base..end].as_ptr().cast::<f32>();
                    let b1 = rows[taps - 2 - ki][base..end].as_ptr().cast::<f32>();
                    let w0 = _mm256_set1_ps(kslice[ki]);
                    let w1 = _mm256_set1_ps(kslice[ki + 1]);
                    let mut off = 0usize;
                    // SAFETY: `df`, `a0`, `b0`, `a1`, `b1` each cover `len_f` `f32`s
                    // (`len_f % 4 == 0`), and `off + width <= len_f` on each branch.
                    unsafe {
                        while off + 16 <= len_f {
                            let d0 = _mm256_loadu_ps(dp.add(off));
                            let d1 = _mm256_loadu_ps(dp.add(off + 8));
                            let s00 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off)),
                                _mm256_loadu_ps(b0.add(off)),
                            );
                            let s01 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off + 8)),
                                _mm256_loadu_ps(b0.add(off + 8)),
                            );
                            let r0 = _mm256_fmadd_ps(s00, w0, d0);
                            let r1 = _mm256_fmadd_ps(s01, w0, d1);
                            let s10 = _mm256_add_ps(
                                _mm256_loadu_ps(a1.add(off)),
                                _mm256_loadu_ps(b1.add(off)),
                            );
                            let s11 = _mm256_add_ps(
                                _mm256_loadu_ps(a1.add(off + 8)),
                                _mm256_loadu_ps(b1.add(off + 8)),
                            );
                            _mm256_storeu_ps(dp.add(off), _mm256_fmadd_ps(s10, w1, r0));
                            _mm256_storeu_ps(dp.add(off + 8), _mm256_fmadd_ps(s11, w1, r1));
                            off += 16;
                        }
                        if off + 8 <= len_f {
                            let d0 = _mm256_loadu_ps(dp.add(off));
                            let s0 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off)),
                                _mm256_loadu_ps(b0.add(off)),
                            );
                            let s1 = _mm256_add_ps(
                                _mm256_loadu_ps(a1.add(off)),
                                _mm256_loadu_ps(b1.add(off)),
                            );
                            let r = _mm256_fmadd_ps(s0, w0, d0);
                            _mm256_storeu_ps(dp.add(off), _mm256_fmadd_ps(s1, w1, r));
                            off += 8;
                        }
                        if off + 4 <= len_f {
                            let d0 = _mm_loadu_ps(dp.add(off));
                            let s0 =
                                _mm_add_ps(_mm_loadu_ps(a0.add(off)), _mm_loadu_ps(b0.add(off)));
                            let s1 =
                                _mm_add_ps(_mm_loadu_ps(a1.add(off)), _mm_loadu_ps(b1.add(off)));
                            let r = _mm_fmadd_ps(s0, _mm_set1_ps(kslice[ki]), d0);
                            _mm_storeu_ps(
                                dp.add(off),
                                _mm_fmadd_ps(s1, _mm_set1_ps(kslice[ki + 1]), r),
                            );
                        }
                    }
                    ki += 2;
                }

                if ki < mid {
                    let a0 = rows[ki][base..end].as_ptr().cast::<f32>();
                    let b0 = rows[taps - 1 - ki][base..end].as_ptr().cast::<f32>();
                    let w0 = _mm256_set1_ps(kslice[ki]);
                    let mut off = 0usize;
                    // SAFETY: `df`, `a0`, `b0` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 16 <= len_f {
                            let d0 = _mm256_loadu_ps(dp.add(off));
                            let d1 = _mm256_loadu_ps(dp.add(off + 8));
                            let s0 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off)),
                                _mm256_loadu_ps(b0.add(off)),
                            );
                            let s1 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off + 8)),
                                _mm256_loadu_ps(b0.add(off + 8)),
                            );
                            _mm256_storeu_ps(dp.add(off), _mm256_fmadd_ps(s0, w0, d0));
                            _mm256_storeu_ps(dp.add(off + 8), _mm256_fmadd_ps(s1, w0, d1));
                            off += 16;
                        }
                        if off + 8 <= len_f {
                            let d0 = _mm256_loadu_ps(dp.add(off));
                            let s0 = _mm256_add_ps(
                                _mm256_loadu_ps(a0.add(off)),
                                _mm256_loadu_ps(b0.add(off)),
                            );
                            _mm256_storeu_ps(dp.add(off), _mm256_fmadd_ps(s0, w0, d0));
                            off += 8;
                        }
                        if off + 4 <= len_f {
                            let d0 = _mm_loadu_ps(dp.add(off));
                            let s0 =
                                _mm_add_ps(_mm_loadu_ps(a0.add(off)), _mm_loadu_ps(b0.add(off)));
                            _mm_storeu_ps(
                                dp.add(off),
                                _mm_fmadd_ps(s0, _mm_set1_ps(kslice[ki]), d0),
                            );
                        }
                    }
                }
            }
        } else {
            for (ti, dst_tile) in dst.chunks_mut(TILE_X).enumerate() {
                let base = ti * TILE_X;
                let end = base + dst_tile.len();
                let df = dst_tile.as_flattened_mut();
                let len_f = df.len();
                let dp = df.as_mut_ptr();
                let mut ki = 0usize;
                let mut initialized = false;

                while ki + 4 <= taps {
                    let r0 = rows[ki][base..end].as_ptr().cast::<f32>();
                    let r1 = rows[ki + 1][base..end].as_ptr().cast::<f32>();
                    let r2 = rows[ki + 2][base..end].as_ptr().cast::<f32>();
                    let r3 = rows[ki + 3][base..end].as_ptr().cast::<f32>();
                    let w0 = _mm256_set1_ps(kslice[ki]);
                    let w1 = _mm256_set1_ps(kslice[ki + 1]);
                    let w2 = _mm256_set1_ps(kslice[ki + 2]);
                    let w3 = _mm256_set1_ps(kslice[ki + 3]);
                    let mut off = 0usize;
                    // SAFETY: `df` and `r0..r3` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 16 <= len_f {
                            let (mut a0, mut a1) = if initialized {
                                (
                                    _mm256_loadu_ps(dp.add(off)),
                                    _mm256_loadu_ps(dp.add(off + 8)),
                                )
                            } else {
                                (_mm256_setzero_ps(), _mm256_setzero_ps())
                            };
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(off)), w0, a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(off + 8)), w0, a1);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(off)), w1, a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(off + 8)), w1, a1);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(off)), w2, a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(off + 8)), w2, a1);
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(off)), w3, a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(off + 8)), w3, a1);
                            _mm256_storeu_ps(dp.add(off), a0);
                            _mm256_storeu_ps(dp.add(off + 8), a1);
                            off += 16;
                        }
                        if off + 8 <= len_f {
                            let mut a = if initialized {
                                _mm256_loadu_ps(dp.add(off))
                            } else {
                                _mm256_setzero_ps()
                            };
                            a = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(off)), w0, a);
                            a = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(off)), w1, a);
                            a = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(off)), w2, a);
                            a = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(off)), w3, a);
                            _mm256_storeu_ps(dp.add(off), a);
                            off += 8;
                        }
                        if off + 4 <= len_f {
                            let mut a = if initialized {
                                _mm_loadu_ps(dp.add(off))
                            } else {
                                _mm_setzero_ps()
                            };
                            a = _mm_fmadd_ps(_mm_loadu_ps(r0.add(off)), _mm_set1_ps(kslice[ki]), a);
                            a = _mm_fmadd_ps(
                                _mm_loadu_ps(r1.add(off)),
                                _mm_set1_ps(kslice[ki + 1]),
                                a,
                            );
                            a = _mm_fmadd_ps(
                                _mm_loadu_ps(r2.add(off)),
                                _mm_set1_ps(kslice[ki + 2]),
                                a,
                            );
                            a = _mm_fmadd_ps(
                                _mm_loadu_ps(r3.add(off)),
                                _mm_set1_ps(kslice[ki + 3]),
                                a,
                            );
                            _mm_storeu_ps(dp.add(off), a);
                        }
                    }
                    initialized = true;
                    ki += 4;
                }

                while ki < taps {
                    let rp = rows[ki][base..end].as_ptr().cast::<f32>();
                    let w = _mm256_set1_ps(kslice[ki]);
                    let w4 = _mm_set1_ps(kslice[ki]);
                    let mut off = 0usize;
                    // SAFETY: `df` and `rp` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 8 <= len_f {
                            let a = if initialized {
                                _mm256_loadu_ps(dp.add(off))
                            } else {
                                _mm256_setzero_ps()
                            };
                            _mm256_storeu_ps(
                                dp.add(off),
                                _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(off)), w, a),
                            );
                            off += 8;
                        }
                        if off + 4 <= len_f {
                            let a = if initialized {
                                _mm_loadu_ps(dp.add(off))
                            } else {
                                _mm_setzero_ps()
                            };
                            _mm_storeu_ps(
                                dp.add(off),
                                _mm_fmadd_ps(_mm_loadu_ps(rp.add(off)), w4, a),
                            );
                        }
                    }
                    initialized = true;
                    ki += 1;
                }
            }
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

    struct Arw2Avx2Consts {
        shuf: __m256i,
        mul: __m256i,
        idx8: __m128i,
        idx16: __m256i,
        max11: __m256i,
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn arw2_decode_block_avx2(
        block: &[u8; 16],
        hdr: (u16, u16, u8, u8, u32),
        c: &Arw2Avx2Consts,
    ) -> __m256i {
        let (max_v, min_v, imax, imin, sh) = hdr;
        let min_vec = _mm256_set1_epi16(min_v as i16);
        if imax == imin {
            return min_vec;
        }
        // SAFETY: `block` is 16 readable bytes; `_mm_loadu_si128` is unaligned.
        let raw128 = unsafe { _mm_loadu_si128(block.as_ptr().cast::<__m128i>()) };
        let raw256 = _mm256_broadcastsi128_si256(raw128);
        let pairs = _mm256_shuffle_epi8(raw256, c.shuf);
        // Shift each 7-bit delta into bits 9..16, then logically shift right by 9 (no mask needed).
        let d16 = _mm256_srli_epi16::<9>(_mm256_mullo_epi16(pairs, c.mul));
        let d_lo = _mm256_castsi256_si128(d16);
        let d_hi = _mm256_extracti128_si256::<1>(d16);
        let d8 = _mm_packus_epi16(d_lo, d_hi);

        let gt_max = _mm_cmpgt_epi8(c.idx8, _mm_set1_epi8(imax as i8));
        let gt_min = _mm_cmpgt_epi8(c.idx8, _mm_set1_epi8(imin as i8));
        let perm = _mm_add_epi8(c.idx8, _mm_add_epi8(gt_max, gt_min));
        let placed8 = _mm_shuffle_epi8(d8, perm);

        let placed16 = _mm256_cvtepu8_epi16(placed8);
        let scaled = _mm256_sll_epi16(placed16, _mm_cvtsi32_si128(sh as i32));
        // `127 * 16 + 2047 = 4079 <= u16::MAX`, so addition cannot overflow before clamping.
        let mut vals = _mm256_min_epu16(_mm256_add_epi16(scaled, min_vec), c.max11);
        let eq_min = _mm256_cmpeq_epi16(c.idx16, _mm256_set1_epi16(i16::from(imin)));
        let eq_max = _mm256_cmpeq_epi16(c.idx16, _mm256_set1_epi16(i16::from(imax)));
        vals = _mm256_blendv_epi8(vals, min_vec, eq_min);
        _mm256_blendv_epi8(vals, _mm256_set1_epi16(max_v as i16), eq_max)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn arw2_apply_tone_avx2(val11: __m256i, k: &[__m256i; 4], mask: __m256i) -> __m256i {
        // `x = val11 << 1 <= 4094`; for monotonic knees in `0..=4096`, the 5-segment curve
        // with slopes 1, 2, 4, 8, 16 equals `x + sum_j (max(x - k_j, 0) << j) <= 65504`.
        let x = _mm256_slli_epi16::<1>(val11);
        let s0 = _mm256_subs_epu16(x, k[0]);
        let s1 = _mm256_slli_epi16::<1>(_mm256_subs_epu16(x, k[1]));
        let s2 = _mm256_slli_epi16::<2>(_mm256_subs_epu16(x, k[2]));
        let s3 = _mm256_slli_epi16::<3>(_mm256_subs_epu16(x, k[3]));
        let y01 = _mm256_adds_epu16(x, _mm256_adds_epu16(s0, s1));
        let y = _mm256_adds_epu16(y01, _mm256_adds_epu16(s2, s3));
        _mm256_min_epu16(y, mask)
    }

    /// # Safety
    /// Caller must ensure `avx2` is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn arw2_unpack_row_u16(
        src: &[u8],
        dst: &mut [u16],
        shift_up: u8,
        tone_knees: Option<[u16; 4]>,
    ) -> Result<(), usize> {
        if let Some(knees) = tone_knees
            && !scalar::arw2_knees_monotonic(knees)
        {
            return scalar::arw2_unpack_row_u16(src, dst, shift_up, tone_knees);
        }
        let sh_up = shift_up.min(5);
        let mask = u16::MAX >> (16 - (11 + sh_up));
        let mask_vec = _mm256_set1_epi16(mask as i16);
        let sh_up_vec = _mm_cvtsi32_si128(i32::from(sh_up));
        let knee_vecs = tone_knees.map(|k| {
            [
                _mm256_set1_epi16(k[0] as i16),
                _mm256_set1_epi16(k[1] as i16),
                _mm256_set1_epi16(k[2] as i16),
                _mm256_set1_epi16(k[3] as i16),
            ]
        });
        let c = Arw2Avx2Consts {
            shuf: _mm256_setr_epi8(
                3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14,
                14, 15, 15, -1, -1, -1, -1, -1,
            ),
            mul: _mm256_setr_epi16(
                8, 16, 32, 64, 128, 256, 512, 4, 8, 16, 32, 64, 128, 256, 0, 0,
            ),
            idx8: _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
            idx16: _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
            max11: _mm256_set1_epi16(0x7FF),
        };
        for (g_idx, (group, out)) in src
            .as_chunks::<32>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<32>().0.iter_mut())
            .enumerate()
        {
            let base = g_idx * 32;
            let (blocks, _) = group.as_chunks::<16>();
            let h0 = scalar::parse_arw2_header(&blocks[0]).ok_or(base)?;
            let h1 = scalar::parse_arw2_header(&blocks[1]).ok_or(base + 16)?;
            // SAFETY: Caller guarantees `avx2`; `out` is 32 writable `u16`s (64 bytes).
            unsafe {
                let even = arw2_decode_block_avx2(&blocks[0], h0, &c);
                let odd = arw2_decode_block_avx2(&blocks[1], h1, &c);
                let lo = _mm256_unpacklo_epi16(even, odd);
                let hi = _mm256_unpackhi_epi16(even, odd);
                let mut out0 = _mm256_permute2x128_si256::<0x20>(lo, hi);
                let mut out1 = _mm256_permute2x128_si256::<0x31>(lo, hi);
                if let Some(ref kv) = knee_vecs {
                    out0 = arw2_apply_tone_avx2(out0, kv, mask_vec);
                    out1 = arw2_apply_tone_avx2(out1, kv, mask_vec);
                } else if sh_up != 0 {
                    out0 = _mm256_and_si256(_mm256_sll_epi16(out0, sh_up_vec), mask_vec);
                    out1 = _mm256_and_si256(_mm256_sll_epi16(out1, sh_up_vec), mask_vec);
                }
                let dp = out.as_mut_ptr();
                _mm256_storeu_si256(dp.cast::<__m256i>(), out0);
                _mm256_storeu_si256(dp.add(16).cast::<__m256i>(), out1);
            }
        }
        Ok(())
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
        const TILE_X: usize = 128;
        let taps = src_rows.len().min(kernel.len());
        if dst_row.is_empty() {
            return;
        }
        if taps == 0 {
            dst_row.fill([0.0; 4]);
            return;
        }
        let rows = &src_rows[..taps];
        let kslice = &kernel[..taps];
        let mut n = dst_row.len();
        for row in rows {
            n = n.min(row.len());
        }
        if n == 0 {
            return;
        }
        let dst = &mut dst_row[..n];
        if scalar::is_symmetric_odd(kslice) {
            let mid = taps / 2;
            let cw = _mm_set1_ps(kslice[mid]);
            let crow = &rows[mid][..n];
            for (ti, dst_tile) in dst.chunks_mut(TILE_X).enumerate() {
                let base = ti * TILE_X;
                let end = base + dst_tile.len();
                let df = dst_tile.as_flattened_mut();
                let len_f = df.len();
                let dp = df.as_mut_ptr();
                let cp = crow[base..end].as_ptr().cast::<f32>();
                let mut ki = 0usize;
                if mid >= 1 {
                    let a0 = rows[0][base..end].as_ptr().cast::<f32>();
                    let b0 = rows[taps - 1][base..end].as_ptr().cast::<f32>();
                    let w0 = _mm_set1_ps(kslice[0]);
                    let mut off = 0usize;
                    // SAFETY: `df`, `cp`, `a0`, `b0` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 4 <= len_f {
                            let c = _mm_mul_ps(_mm_loadu_ps(cp.add(off)), cw);
                            let s =
                                _mm_add_ps(_mm_loadu_ps(a0.add(off)), _mm_loadu_ps(b0.add(off)));
                            _mm_storeu_ps(dp.add(off), _mm_add_ps(c, _mm_mul_ps(s, w0)));
                            off += 4;
                        }
                    }
                    ki = 1;
                } else {
                    let mut off = 0usize;
                    // SAFETY: `df` and `cp` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 4 <= len_f {
                            _mm_storeu_ps(dp.add(off), _mm_mul_ps(_mm_loadu_ps(cp.add(off)), cw));
                            off += 4;
                        }
                    }
                }
                while ki + 1 < mid {
                    let a0 = rows[ki][base..end].as_ptr().cast::<f32>();
                    let b0 = rows[taps - 1 - ki][base..end].as_ptr().cast::<f32>();
                    let a1 = rows[ki + 1][base..end].as_ptr().cast::<f32>();
                    let b1 = rows[taps - 2 - ki][base..end].as_ptr().cast::<f32>();
                    let w0 = _mm_set1_ps(kslice[ki]);
                    let w1 = _mm_set1_ps(kslice[ki + 1]);
                    let mut off = 0usize;
                    // SAFETY: `df`, `a0`, `b0`, `a1`, `b1` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 4 <= len_f {
                            let d = _mm_loadu_ps(dp.add(off));
                            let s0 =
                                _mm_add_ps(_mm_loadu_ps(a0.add(off)), _mm_loadu_ps(b0.add(off)));
                            let s1 =
                                _mm_add_ps(_mm_loadu_ps(a1.add(off)), _mm_loadu_ps(b1.add(off)));
                            let r = _mm_add_ps(d, _mm_mul_ps(s0, w0));
                            _mm_storeu_ps(dp.add(off), _mm_add_ps(r, _mm_mul_ps(s1, w1)));
                            off += 4;
                        }
                    }
                    ki += 2;
                }
                if ki < mid {
                    let a0 = rows[ki][base..end].as_ptr().cast::<f32>();
                    let b0 = rows[taps - 1 - ki][base..end].as_ptr().cast::<f32>();
                    let w0 = _mm_set1_ps(kslice[ki]);
                    let mut off = 0usize;
                    // SAFETY: `df`, `a0`, `b0` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 4 <= len_f {
                            let d = _mm_loadu_ps(dp.add(off));
                            let s =
                                _mm_add_ps(_mm_loadu_ps(a0.add(off)), _mm_loadu_ps(b0.add(off)));
                            _mm_storeu_ps(dp.add(off), _mm_add_ps(d, _mm_mul_ps(s, w0)));
                            off += 4;
                        }
                    }
                }
            }
        } else {
            for (ti, dst_tile) in dst.chunks_mut(TILE_X).enumerate() {
                let base = ti * TILE_X;
                let end = base + dst_tile.len();
                let df = dst_tile.as_flattened_mut();
                let len_f = df.len();
                let dp = df.as_mut_ptr();
                let mut ki = 0usize;
                let mut initialized = false;
                while ki + 4 <= taps {
                    let r0 = rows[ki][base..end].as_ptr().cast::<f32>();
                    let r1 = rows[ki + 1][base..end].as_ptr().cast::<f32>();
                    let r2 = rows[ki + 2][base..end].as_ptr().cast::<f32>();
                    let r3 = rows[ki + 3][base..end].as_ptr().cast::<f32>();
                    let w0 = _mm_set1_ps(kslice[ki]);
                    let w1 = _mm_set1_ps(kslice[ki + 1]);
                    let w2 = _mm_set1_ps(kslice[ki + 2]);
                    let w3 = _mm_set1_ps(kslice[ki + 3]);
                    let mut off = 0usize;
                    // SAFETY: `df` and `r0..r3` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 4 <= len_f {
                            let mut a = if initialized {
                                _mm_loadu_ps(dp.add(off))
                            } else {
                                _mm_setzero_ps()
                            };
                            a = _mm_add_ps(a, _mm_mul_ps(_mm_loadu_ps(r0.add(off)), w0));
                            a = _mm_add_ps(a, _mm_mul_ps(_mm_loadu_ps(r1.add(off)), w1));
                            a = _mm_add_ps(a, _mm_mul_ps(_mm_loadu_ps(r2.add(off)), w2));
                            a = _mm_add_ps(a, _mm_mul_ps(_mm_loadu_ps(r3.add(off)), w3));
                            _mm_storeu_ps(dp.add(off), a);
                            off += 4;
                        }
                    }
                    initialized = true;
                    ki += 4;
                }
                while ki < taps {
                    let rp = rows[ki][base..end].as_ptr().cast::<f32>();
                    let w = _mm_set1_ps(kslice[ki]);
                    let mut off = 0usize;
                    // SAFETY: `df` and `rp` each cover `len_f` `f32`s (`len_f % 4 == 0`).
                    unsafe {
                        while off + 4 <= len_f {
                            let a = if initialized {
                                _mm_loadu_ps(dp.add(off))
                            } else {
                                _mm_setzero_ps()
                            };
                            _mm_storeu_ps(
                                dp.add(off),
                                _mm_add_ps(a, _mm_mul_ps(_mm_loadu_ps(rp.add(off)), w)),
                            );
                            off += 4;
                        }
                    }
                    initialized = true;
                    ki += 1;
                }
            }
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
        self, AV1_IADST8_OUT, AV1_IADST16_OUT, JPEG_F32_C2_NC6, JPEG_F32_C6, JPEG_F32_NC2_NC6,
        JPEG_F32_T0, JPEG_F32_T1, JPEG_F32_T2, JPEG_F32_T3, JPEG_F32_Z1, JPEG_F32_Z2, JPEG_F32_Z3,
        JPEG_F32_Z4, JPEG_F32_Z5, av1_brev, av1_cos128, av1_sin128,
    };
    use crate::{
        Av1CdefParams, Av1InvTxParams, Av1LpfParams, Av1SmoothMode, Av1Tx1d, Av1Yuv8Params,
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

    /// # Safety
    /// Caller must ensure `stride >= 8` and `out.len() >= 7 * stride + 8`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pack_store_8x8_u8(rows: [__m256; 8], out: &mut [u8], stride: usize) {
        // IDCT of `i32` inputs is strictly finite (never `NaN`). Adding `384.5` maps
        // `[-128.0, 127.0]` into `[256.5, 511.5]` (`0x4380_4000..=0x43FF_C000`);
        // `(bits as i32 >> 15) - 0x8700` maps `< -128.0` (including negative `f32`)
        // to `<= 0` and `> 127.0` to `>= 255`, saturated by `packssdw` + `packuswb`
        // without `max_ps`, `min_ps`, or cross-lane `vpermq`.
        let magic = _mm256_set1_ps(384.5);
        let bias = _mm256_set1_epi32(0x8700);
        let ptr = out.as_mut_ptr();
        for q in 0..2 {
            let b0 = q * 4;
            let cvt = |r: __m256| {
                let s = _mm256_castps_si256(_mm256_add_ps(r, magic));
                _mm256_sub_epi32(_mm256_srai_epi32::<15>(s), bias)
            };
            let p01 = _mm256_packs_epi32(cvt(rows[b0]), cvt(rows[b0 + 1]));
            let p23 = _mm256_packs_epi32(cvt(rows[b0 + 2]), cvt(rows[b0 + 3]));
            let b = _mm256_packus_epi16(p01, p23);
            let lo = _mm256_castsi256_si128(b);
            let hi = _mm256_extracti128_si256::<1>(b);
            let r01 = _mm_unpacklo_epi32(lo, hi);
            let r23 = _mm_unpackhi_epi32(lo, hi);
            // SAFETY: callers validate `stride >= 8` and `out.len() >= 7 * stride + 8`,
            // so all four `(b0 + k) * stride..+8` unaligned 8-byte stores are in bounds.
            unsafe {
                _mm_storel_epi64(ptr.add(b0 * stride).cast(), r01);
                ptr.add((b0 + 1) * stride)
                    .cast::<u64>()
                    .write_unaligned(_mm_extract_epi64::<1>(r01) as u64);
                _mm_storel_epi64(ptr.add((b0 + 2) * stride).cast(), r23);
                ptr.add((b0 + 3) * stride)
                    .cast::<u64>()
                    .write_unaligned(_mm_extract_epi64::<1>(r23) as u64);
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
        let ws = transpose_8x8_ps(jpeg_idct_1d_avx2::<false>(inp));
        let res = jpeg_idct_1d_avx2::<true>(ws);
        // SAFETY: validated `stride >= 8` and `out.len() >= 7 * stride + 8` above.
        unsafe { pack_store_8x8_u8(res, out, stride) };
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
        let res = [
            _mm256_add_ps(pe0, po3),
            _mm256_add_ps(pe1, po2),
            _mm256_add_ps(pe2, po1),
            _mm256_add_ps(pe3, po0),
            _mm256_sub_ps(pe3, po0),
            _mm256_sub_ps(pe2, po1),
            _mm256_sub_ps(pe1, po2),
            _mm256_sub_ps(pe0, po3),
        ];
        // SAFETY: validated `stride >= 8` and `out.len() >= 7 * stride + 8` above.
        unsafe { pack_store_8x8_u8(res, out, stride) };
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jpeg_ycbcr_to_rgb_avx2(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
        let n = y.len().min(cb.len()).min(cr.len()).min(out.len() / 3);
        if n < 16 {
            scalar::jpeg_ycbcr_to_rgb(&y[..n], &cb[..n], &cr[..n], &mut out[..n * 3]);
            return;
        }
        // Exhaustively exact vs Q16 for all 65,536 `(cb, cr)` pairs:
        //   `((crs * 26_345 + 32_768) >> 16) == mulhrs(crs, 13_173)`
        //   `((cbs * -14_942 + 32_768) >> 16) == mulhrs(cbs, -7_471)`
        //   `-22_553*(cb-128) + 18_734*(cr-128) + 32_768`
        //     `= (-88*cb + 73*cr + 2037)*256 + (-25*cb + 46*cr + 128)` (no `i16` saturation).
        let c128 = _mm256_set1_epi16(128);
        let cr_r = _mm256_set1_epi16(13_173);
        let cb_b = _mm256_set1_epi16(-7_471);
        let g_lo_k = _mm256_set1_epi16(i16::from_le_bytes([-25i8 as u8, 46u8]));
        let g_hi_k = _mm256_set1_epi16(i16::from_le_bytes([-88i8 as u8, 73u8]));
        let g_bias = _mm256_set1_epi16(2037);
        let m0 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, -1, -1, -1, -1,
        ));
        let m1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 4, 12, 1, 5, 13, 2, 6, 14, 3, 7, 15, -1, -1, -1, -1,
        ));

        // SAFETY: `n >= 16` and `n <= min(y.len(), cb.len(), cr.len(), out.len() / 3)`.
        // Every iteration has `idx + 16 <= n`; the overlapping 16-byte store at `d + 36`
        // runs only while `idx + 18 <= n` (`idx * 3 + 52 <= n * 3`) and its trailing 4
        // bytes are overwritten by the subsequent iteration, while the final iteration
        // writes an exact 12-byte tail at `d + 36..d + 48`.
        unsafe {
            let yp = y.as_ptr();
            let cbp = cb.as_ptr();
            let crp = cr.as_ptr();
            let op = out.as_mut_ptr();
            let last = n - 16;
            let mut idx = 0usize;
            loop {
                let yi = _mm256_cvtepu8_epi16(_mm_loadu_si128(yp.add(idx).cast()));
                let cb8 = _mm_loadu_si128(cbp.add(idx).cast());
                let cr8 = _mm_loadu_si128(crp.add(idx).cast());
                let cbi = _mm256_cvtepu8_epi16(cb8);
                let cri = _mm256_cvtepu8_epi16(cr8);
                let cbs = _mm256_sub_epi16(cbi, c128);
                let crs = _mm256_sub_epi16(cri, c128);
                let r = _mm256_add_epi16(_mm256_add_epi16(yi, crs), _mm256_mulhrs_epi16(crs, cr_r));
                let b = _mm256_add_epi16(
                    _mm256_add_epi16(yi, _mm256_slli_epi16::<1>(cbs)),
                    _mm256_mulhrs_epi16(cbs, cb_b),
                );
                let cbcr = _mm256_or_si256(cbi, _mm256_slli_epi16::<8>(cri));
                let g_lo = _mm256_srai_epi16::<8>(_mm256_add_epi16(
                    _mm256_maddubs_epi16(cbcr, g_lo_k),
                    c128,
                ));
                let g_hi = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(cbcr, g_hi_k), g_bias),
                    g_lo,
                );
                let g = _mm256_add_epi16(_mm256_sub_epi16(yi, crs), _mm256_srai_epi16::<8>(g_hi));

                let rg = _mm256_shuffle_epi32::<0xD8>(_mm256_packus_epi16(r, g));
                let bb = _mm256_packus_epi16(b, b);
                let s0 = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(rg, bb), m0);
                let s1 = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(rg, bb), m1);
                let d = op.add(idx * 3);
                _mm_storeu_si128(d.cast(), _mm256_castsi256_si128(s0));
                _mm_storeu_si128(d.add(12).cast(), _mm256_castsi256_si128(s1));
                _mm_storeu_si128(d.add(24).cast(), _mm256_extracti128_si256::<1>(s0));
                let tail = _mm256_extracti128_si256::<1>(s1);
                if idx + 18 <= n {
                    _mm_storeu_si128(d.add(36).cast(), tail);
                    idx = (idx + 16).min(last);
                } else {
                    _mm_storel_epi64(d.add(36).cast(), tail);
                    core::ptr::write_unaligned(
                        d.add(44).cast::<i32>(),
                        _mm_extract_epi32::<2>(tail),
                    );
                    if idx == last {
                        return;
                    }
                    idx = last;
                }
            }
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
        let (src_chunks, src_rem) = src[..n].as_chunks::<8>();
        let (dst_chunks, dst_rem) = dst[..n].as_chunks_mut::<8>();
        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            // SAFETY: `sc` is `&[u16; 8]` (16 contiguous bytes); unaligned 16-byte load.
            let h = unsafe { _mm_loadu_si128(sc.as_ptr().cast()) };
            // `vcvtph2ps` quiets signaling NaNs; route any NaN-containing lane group to
            // scalar so exact binary16 NaN payloads are preserved bit-for-bit.
            let is_nan = _mm_cmpgt_epi16(_mm_and_si128(h, abs_mask), inf);
            if _mm_testz_si128(is_nan, is_nan) != 0 {
                let f = _mm256_castps_si256(_mm256_cvtph_ps(h));
                // SAFETY: `dc` is `&mut [u32; 8]` (32 contiguous bytes); unaligned 32-byte store.
                unsafe { _mm256_storeu_si256(dc.as_mut_ptr().cast(), f) };
            } else {
                scalar::exr_f16_to_f32_bits(sc, dc);
            }
        }
        if !src_rem.is_empty() {
            scalar::exr_f16_to_f32_bits(src_rem, dst_rem);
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
    pub(super) fn transpose_8x8_ps(p: [__m256; 8]) -> [__m256; 8] {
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
        let p2 = dwa_idct_8x8_regs_avx2(src);
        let dp = dst.as_mut_ptr();
        // SAFETY: `dst` is 64 contiguous `f32`s (8 rows of 32 bytes); unaligned stores.
        unsafe {
            for (r, v) in p2.into_iter().enumerate() {
                _mm256_storeu_ps(dp.add(r * 8), v);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn pack_i32x16_to_u8(lo: __m256i, hi: __m256i) -> __m128i {
        let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(lo, hi));
        _mm_packus_epi16(
            _mm256_castsi256_si128(p16),
            _mm256_extracti128_si256::<1>(p16),
        )
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8_idct_4x4_add_avx2(dst: &mut [u8], stride: usize, coeffs: &[i32; 16]) {
        let Some(need) = stride.checked_mul(3).and_then(|v| v.checked_add(4)) else {
            return;
        };
        if stride < 4 || dst.len() < need {
            return;
        }
        let cp = coeffs.as_ptr();
        // SAFETY: `coeffs` is 16 contiguous `i32`s (64 bytes); unaligned 32-byte loads.
        let (v01, v23) = unsafe {
            (
                _mm256_loadu_si256(cp.cast()),
                _mm256_loadu_si256(cp.add(8).cast()),
            )
        };
        // For |c| <= 10_000, pass-1 outputs stay within [-38_478, 38_478], so pass-2
        // `38_478 * 35_468 = 1_364_737_704` cannot overflow signed `i32`.
        const VP8_IDCT_I32_SAFE_MAX: i32 = 10_000;
        let lim = _mm256_set1_epi32(VP8_IDCT_I32_SAFE_MAX);
        let nlim = _mm256_set1_epi32(-VP8_IDCT_I32_SAFE_MAX);
        let oob = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpgt_epi32(v01, lim), _mm256_cmpgt_epi32(nlim, v01)),
            _mm256_or_si256(_mm256_cmpgt_epi32(v23, lim), _mm256_cmpgt_epi32(nlim, v23)),
        );
        if _mm256_testz_si256(oob, oob) == 0 {
            scalar::vp8_idct_4x4_add(dst, stride, coeffs);
            return;
        }

        let cos = _mm_set1_epi32(scalar::VP8_COSPI8SQRT2MINUS1);
        let sin = _mm_set1_epi32(scalar::VP8_SINPI8SQRT2);
        let c0 = _mm256_castsi256_si128(v01);
        let c1 = _mm256_extracti128_si256::<1>(v01);
        let c2 = _mm256_castsi256_si128(v23);
        let c3 = _mm256_extracti128_si256::<1>(v23);

        // Column pass (4 columns in parallel).
        let a1 = _mm_add_epi32(c0, c2);
        let b1 = _mm_sub_epi32(c0, c2);
        let t1 = _mm_srai_epi32::<16>(_mm_mullo_epi32(c1, sin));
        let t2 = _mm_add_epi32(c3, _mm_srai_epi32::<16>(_mm_mullo_epi32(c3, cos)));
        let t3 = _mm_add_epi32(c1, _mm_srai_epi32::<16>(_mm_mullo_epi32(c1, cos)));
        let t4 = _mm_srai_epi32::<16>(_mm_mullo_epi32(c3, sin));
        let c = _mm_sub_epi32(t1, t2);
        let d = _mm_add_epi32(t3, t4);
        let r0 = _mm_add_epi32(a1, d);
        let r1 = _mm_add_epi32(b1, c);
        let r2 = _mm_sub_epi32(b1, c);
        let r3 = _mm_sub_epi32(a1, d);

        // 4x4 i32 transpose.
        let u0 = _mm_unpacklo_epi32(r0, r1);
        let u1 = _mm_unpackhi_epi32(r0, r1);
        let u2 = _mm_unpacklo_epi32(r2, r3);
        let u3 = _mm_unpackhi_epi32(r2, r3);
        let c0 = _mm_unpacklo_epi64(u0, u2);
        let c1 = _mm_unpackhi_epi64(u0, u2);
        let c2 = _mm_unpacklo_epi64(u1, u3);
        let c3 = _mm_unpackhi_epi64(u1, u3);

        // Row pass (4 rows in parallel), rounded `(x + 4) >> 3`.
        let four = _mm_set1_epi32(4);
        let c0 = _mm_add_epi32(c0, four);
        let a1 = _mm_add_epi32(c0, c2);
        let b1 = _mm_sub_epi32(c0, c2);
        let t1 = _mm_srai_epi32::<16>(_mm_mullo_epi32(c1, sin));
        let t2 = _mm_add_epi32(c3, _mm_srai_epi32::<16>(_mm_mullo_epi32(c3, cos)));
        let t3 = _mm_add_epi32(c1, _mm_srai_epi32::<16>(_mm_mullo_epi32(c1, cos)));
        let t4 = _mm_srai_epi32::<16>(_mm_mullo_epi32(c3, sin));
        let c = _mm_sub_epi32(t1, t2);
        let d = _mm_add_epi32(t3, t4);
        let o0 = _mm_srai_epi32::<3>(_mm_add_epi32(a1, d));
        let o1 = _mm_srai_epi32::<3>(_mm_add_epi32(b1, c));
        let o2 = _mm_srai_epi32::<3>(_mm_sub_epi32(b1, c));
        let o3 = _mm_srai_epi32::<3>(_mm_sub_epi32(a1, d));

        // `|o_k| <= 18_509` fits in `i16`; pack and transpose 4x4 `i16` back to row-major.
        let p02 = _mm_packs_epi32(o0, o2);
        let p13 = _mm_packs_epi32(o1, o3);
        let q01 = _mm_unpacklo_epi16(p02, p13); // [r0c0,r0c1, r1c0,r1c1, r2c0,r2c1, r3c0,r3c1]
        let q23 = _mm_unpackhi_epi16(p02, p13); // [r0c2,r0c3, r1c2,r1c3, r2c2,r2c3, r3c2,r3c3]
        let res01 = _mm_unpacklo_epi32(q01, q23);
        let res23 = _mm_unpackhi_epi32(q01, q23);

        let dp = dst.as_mut_ptr();
        // SAFETY: `stride >= 4` and `dst.len() >= 3 * stride + 4`, so the four 4-byte rows
        // at offsets `0, stride, 2*stride, 3*stride` are disjoint and in bounds.
        unsafe {
            let d0 = core::ptr::read_unaligned(dp.cast::<i32>());
            let d1 = core::ptr::read_unaligned(dp.add(stride).cast::<i32>());
            let d2 = core::ptr::read_unaligned(dp.add(2 * stride).cast::<i32>());
            let d3 = core::ptr::read_unaligned(dp.add(3 * stride).cast::<i32>());
            let d01 = _mm_cvtepu8_epi16(_mm_setr_epi32(d0, d1, 0, 0));
            let d23 = _mm_cvtepu8_epi16(_mm_setr_epi32(d2, d3, 0, 0));
            let s01 = _mm_adds_epi16(d01, res01);
            let s23 = _mm_adds_epi16(d23, res23);
            let out = _mm_packus_epi16(s01, s23);
            core::ptr::write_unaligned(dp.cast::<i32>(), _mm_cvtsi128_si32(out));
            core::ptr::write_unaligned(dp.add(stride).cast::<i32>(), _mm_extract_epi32::<1>(out));
            core::ptr::write_unaligned(
                dp.add(2 * stride).cast::<i32>(),
                _mm_extract_epi32::<2>(out),
            );
            core::ptr::write_unaligned(
                dp.add(3 * stride).cast::<i32>(),
                _mm_extract_epi32::<3>(out),
            );
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn vp8_yuv8_to_rgb_i32(y: __m256i, u: __m256i, v: __m256i) -> (__m256i, __m256i, __m256i) {
        let yy = _mm256_mullo_epi32(y, _mm256_set1_epi32(scalar::VP8_Y_COEFF));
        let r = _mm256_srai_epi32::<14>(_mm256_add_epi32(
            _mm256_add_epi32(
                yy,
                _mm256_mullo_epi32(v, _mm256_set1_epi32(scalar::VP8_VR_COEFF)),
            ),
            _mm256_set1_epi32(scalar::VP8_R_BIAS),
        ));
        let g = _mm256_srai_epi32::<14>(_mm256_add_epi32(
            _mm256_sub_epi32(
                _mm256_sub_epi32(
                    yy,
                    _mm256_mullo_epi32(u, _mm256_set1_epi32(scalar::VP8_UG_COEFF)),
                ),
                _mm256_mullo_epi32(v, _mm256_set1_epi32(scalar::VP8_VG_COEFF)),
            ),
            _mm256_set1_epi32(scalar::VP8_G_BIAS),
        ));
        let b = _mm256_srai_epi32::<14>(_mm256_add_epi32(
            _mm256_add_epi32(
                yy,
                _mm256_mullo_epi32(u, _mm256_set1_epi32(scalar::VP8_UB_COEFF)),
            ),
            _mm256_set1_epi32(scalar::VP8_B_BIAS),
        ));
        (r, g, b)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8_upsample_yuv_row_avx2<const BPP: usize>(
        y: &[u8],
        u_near: &[u8],
        u_far: &[u8],
        v_near: &[u8],
        v_far: &[u8],
        out: &mut [u8],
        preserve_alpha: bool,
    ) {
        const { assert!(BPP == 3 || BPP == 4) };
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
            let [r, g, b] = scalar::vp8_yuv_to_rgb_px(yv, uv, vv);
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
            if BPP == 4 && !preserve_alpha {
                dst[3] = 255;
            }
        };
        let u0 = ((3 * u16::from(u_near[0]) + u16::from(u_far[0]) + 2) >> 2) as u8;
        let v0 = ((3 * u16::from(v_near[0]) + u16::from(v_far[0]) + 2) >> 2) as u8;
        write_px(&mut out[..BPP], y[0], u0, v0);

        let pairs = uv_w - 1;
        let mut k = 0usize;
        let c3 = _mm_set1_epi16(3);
        let c8 = _mm_set1_epi16(8);
        let alpha_ff = _mm_set1_epi8(-1);
        let alpha_mask = _mm_set1_epi32(0xFF00_0000u32 as i32);
        let rgb_mask = _mm_set1_epi32(0x00FF_FFFF);
        {
            let yp = y.as_ptr();
            let unp = u_near.as_ptr();
            let ufp = u_far.as_ptr();
            let vnp = v_near.as_ptr();
            let vfp = v_far.as_ptr();
            let op = out.as_mut_ptr();
            while k + 8 <= pairs {
                let x1 = 2 * k + 1;
                // SAFETY: `k + 8 <= uv_w - 1` implies `k + 9 <= uv_w` (so 8-byte loads at `k`
                // and `k + 1` stay within all four chroma slices) and `x1 + 16 = 2*k + 17 <=
                // 2*uv_w - 1 <= width` (so 16-byte load from `y` and `16 * BPP`-byte access
                // to `out` stay strictly in bounds).
                let (un0, un1, uf0, uf1, vn0, vn1, vf0, vf1, yv) = unsafe {
                    (
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(unp.add(k).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(unp.add(k + 1).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(ufp.add(k).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(ufp.add(k + 1).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(vnp.add(k).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(vnp.add(k + 1).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(vfp.add(k).cast())),
                        _mm_cvtepu8_epi16(_mm_loadl_epi64(vfp.add(k + 1).cast())),
                        _mm_loadu_si128(yp.add(x1).cast()),
                    )
                };
                let ua = _mm_add_epi16(_mm_mullo_epi16(un0, c3), uf0);
                let ub = _mm_add_epi16(_mm_mullo_epi16(un1, c3), uf1);
                let u_odd = _mm_srli_epi16::<4>(_mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(ua, c3), ub),
                    c8,
                ));
                let u_evn = _mm_srli_epi16::<4>(_mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(ub, c3), ua),
                    c8,
                ));
                let va = _mm_add_epi16(_mm_mullo_epi16(vn0, c3), vf0);
                let vb = _mm_add_epi16(_mm_mullo_epi16(vn1, c3), vf1);
                let v_odd = _mm_srli_epi16::<4>(_mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(va, c3), vb),
                    c8,
                ));
                let v_evn = _mm_srli_epi16::<4>(_mm_add_epi16(
                    _mm_add_epi16(_mm_mullo_epi16(vb, c3), va),
                    c8,
                ));

                let y_lo = _mm256_cvtepu8_epi32(yv);
                let y_hi = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(yv));
                let u_lo = _mm256_cvtepu16_epi32(_mm_unpacklo_epi16(u_odd, u_evn));
                let u_hi = _mm256_cvtepu16_epi32(_mm_unpackhi_epi16(u_odd, u_evn));
                let v_lo = _mm256_cvtepu16_epi32(_mm_unpacklo_epi16(v_odd, v_evn));
                let v_hi = _mm256_cvtepu16_epi32(_mm_unpackhi_epi16(v_odd, v_evn));

                let (r_lo, g_lo, b_lo) = vp8_yuv8_to_rgb_i32(y_lo, u_lo, v_lo);
                let (r_hi, g_hi, b_hi) = vp8_yuv8_to_rgb_i32(y_hi, u_hi, v_hi);

                if BPP == 3 {
                    let shuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                        0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, -1, -1, -1, -1,
                    ));
                    let (a0, a1) = pack_rgb8_i32x8(r_lo, g_lo, b_lo, shuf);
                    let (b0, b1) = pack_rgb8_i32x8(r_hi, g_hi, b_hi, shuf);
                    // SAFETY: `x1 * 3 + 48 <= width * 3 <= out.len()`; overlapping 16-byte
                    // stores at `0, 12, 24` plus exact 12-byte store at `36..48` stay in bounds.
                    unsafe {
                        let dst_p = op.add(x1 * 3);
                        _mm_storeu_si128(dst_p.cast(), a0);
                        _mm_storeu_si128(dst_p.add(12).cast(), a1);
                        _mm_storeu_si128(dst_p.add(24).cast(), b0);
                        _mm_storel_epi64(dst_p.add(36).cast(), b1);
                        core::ptr::write_unaligned(
                            dst_p.add(44).cast::<i32>(),
                            _mm_extract_epi32::<2>(b1),
                        );
                    }
                } else {
                    let r8 = pack_i32x16_to_u8(r_lo, r_hi);
                    let g8 = pack_i32x16_to_u8(g_lo, g_hi);
                    let b8 = pack_i32x16_to_u8(b_lo, b_hi);
                    let rg_lo = _mm_unpacklo_epi8(r8, g8);
                    let rg_hi = _mm_unpackhi_epi8(r8, g8);
                    let ba_lo = _mm_unpacklo_epi8(b8, alpha_ff);
                    let ba_hi = _mm_unpackhi_epi8(b8, alpha_ff);
                    let pxs = [
                        _mm_unpacklo_epi16(rg_lo, ba_lo),
                        _mm_unpackhi_epi16(rg_lo, ba_lo),
                        _mm_unpacklo_epi16(rg_hi, ba_hi),
                        _mm_unpackhi_epi16(rg_hi, ba_hi),
                    ];
                    // SAFETY: `x1 * 4 + 64 <= width * 4 <= out.len()`.
                    unsafe {
                        let dst_p = op.add(x1 * 4);
                        for (j, px) in pxs.into_iter().enumerate() {
                            let slot = dst_p.add(j * 16).cast();
                            if preserve_alpha {
                                let old = _mm_loadu_si128(slot);
                                let merged = _mm_or_si128(
                                    _mm_and_si128(px, rgb_mask),
                                    _mm_and_si128(old, alpha_mask),
                                );
                                _mm_storeu_si128(slot, merged);
                            } else {
                                _mm_storeu_si128(slot, px);
                            }
                        }
                    }
                }
                k += 8;
                if k < pairs && k + 8 > pairs {
                    // Idempotent overlapping final 8-pair vector avoids a scalar tail
                    // for all `width >= 17` (including `preserve_alpha`, which keeps `old.a`).
                    k = pairs - 8;
                }
            }
        }

        let mut uc0 = 3 * u16::from(u_near[k]) + u16::from(u_far[k]);
        let mut vc0 = 3 * u16::from(v_near[k]) + u16::from(v_far[k]);
        while k < pairs {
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
            k += 1;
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

    #[target_feature(enable = "avx2")]
    pub(crate) fn exr_piz_wdec14_rows_p1_avx2(row0: &mut [u16], row1: &mut [u16]) {
        let n = row0.len().min(row1.len());
        let (c0, t0) = row0[..n].as_chunks_mut::<16>();
        let (c1, t1) = row1[..n].as_chunks_mut::<16>();
        for (a, b) in c0.iter_mut().zip(c1.iter_mut()) {
            // SAFETY: `a` and `b` are disjoint `&mut [u16; 16]` (32 contiguous bytes each).
            let (r0, r1) = unsafe {
                (
                    _mm256_loadu_si256(a.as_ptr().cast()),
                    _mm256_loadu_si256(b.as_ptr().cast()),
                )
            };
            // Vertical inverse Haar: `i1 = r0 - (r1 >> 1)`, `i0 = i1 + r1` (wrapping `i16`).
            let i1 = _mm256_sub_epi16(r0, _mm256_srai_epi16::<1>(r1));
            let i0 = _mm256_add_epi16(i1, r1);
            // Horizontal inverse Haar on adjacent `(even, odd)` `i16` pairs.
            let h0 = _mm256_srai_epi32::<16>(i0);
            let o0_odd = _mm256_sub_epi16(i0, _mm256_srai_epi16::<1>(h0));
            let o0_evn = _mm256_add_epi16(o0_odd, h0);
            let out0 = _mm256_blend_epi16::<0xAA>(o0_evn, _mm256_slli_epi32::<16>(o0_odd));

            let h1 = _mm256_srai_epi32::<16>(i1);
            let o1_odd = _mm256_sub_epi16(i1, _mm256_srai_epi16::<1>(h1));
            let o1_evn = _mm256_add_epi16(o1_odd, h1);
            let out1 = _mm256_blend_epi16::<0xAA>(o1_evn, _mm256_slli_epi32::<16>(o1_odd));
            // SAFETY: `a` and `b` are `&mut [u16; 16]` (32 contiguous bytes each).
            unsafe {
                _mm256_storeu_si256(a.as_mut_ptr().cast(), out0);
                _mm256_storeu_si256(b.as_mut_ptr().cast(), out1);
            }
        }
        if !t0.is_empty() {
            scalar::exr_piz_wdec14_rows_p1(t0, t1);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn exr_piz_wdec14_rows_p2_avx2(row0: &mut [u16], row1: &mut [u16]) {
        let n = row0.len().min(row1.len());
        let (c0, t0) = row0[..n].as_chunks_mut::<16>();
        let (c1, t1) = row1[..n].as_chunks_mut::<16>();
        for (a, b) in c0.iter_mut().zip(c1.iter_mut()) {
            // SAFETY: `a` and `b` are disjoint `&mut [u16; 16]` (32 contiguous bytes each).
            let (r0, r1) = unsafe {
                (
                    _mm256_loadu_si256(a.as_ptr().cast()),
                    _mm256_loadu_si256(b.as_ptr().cast()),
                )
            };
            let i1 = _mm256_sub_epi16(r0, _mm256_srai_epi16::<1>(r1));
            let i0 = _mm256_add_epi16(i1, r1);

            let h0 = _mm256_srli_epi64::<32>(i0);
            let o0_hi = _mm256_sub_epi16(i0, _mm256_srai_epi16::<1>(h0));
            let o0_lo = _mm256_add_epi16(o0_hi, h0);
            let out0 = _mm256_blend_epi16::<0x44>(
                _mm256_blend_epi16::<0x11>(r0, o0_lo),
                _mm256_slli_epi64::<32>(o0_hi),
            );

            let h1 = _mm256_srli_epi64::<32>(i1);
            let o1_hi = _mm256_sub_epi16(i1, _mm256_srai_epi16::<1>(h1));
            let o1_lo = _mm256_add_epi16(o1_hi, h1);
            let out1 = _mm256_blend_epi16::<0x44>(
                _mm256_blend_epi16::<0x11>(r1, o1_lo),
                _mm256_slli_epi64::<32>(o1_hi),
            );
            // SAFETY: `a` and `b` are `&mut [u16; 16]` (32 contiguous bytes each).
            unsafe {
                _mm256_storeu_si256(a.as_mut_ptr().cast(), out0);
                _mm256_storeu_si256(b.as_mut_ptr().cast(), out1);
            }
        }
        if !t0.is_empty() {
            scalar::exr_piz_wdec14_rows_p2(t0, t1);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn exr_piz_pack_rgb_lut_f32_avx2(
        r: &[u16],
        g: &[u16],
        b: &[u16],
        lut_f32: &[u32],
        dst: &mut [[u8; 16]],
    ) {
        let n = r.len().min(g.len()).min(b.len()).min(dst.len());
        if lut_f32.is_empty() {
            scalar::exr_piz_pack_rgb_lut_f32(&r[..n], &g[..n], &b[..n], lut_f32, &mut dst[..n]);
            return;
        }
        let max_valid = (lut_f32.len() - 1).min(u16::MAX as usize) as u16;
        let max_v = _mm_set1_epi16(max_valid as i16);
        let one_hi = u64::from(1.0_f32.to_bits()) << 32;
        let lp = lut_f32.as_ptr();
        let (rc, rt) = r[..n].as_chunks::<8>();
        let (gc, gt) = g[..n].as_chunks::<8>();
        let (bc, bt) = b[..n].as_chunks::<8>();
        let (dc, dt) = dst[..n].as_chunks_mut::<8>();
        for (((d8, r8), g8), b8) in dc.iter_mut().zip(rc).zip(gc).zip(bc) {
            // SAFETY: `r8`, `g8`, `b8` are `&[u16; 8]` (16 contiguous bytes each).
            let (rv, gv, bv) = unsafe {
                (
                    _mm_loadu_si128(r8.as_ptr().cast()),
                    _mm_loadu_si128(g8.as_ptr().cast()),
                    _mm_loadu_si128(b8.as_ptr().cast()),
                )
            };
            let mx = _mm_max_epu16(_mm_max_epu16(rv, gv), bv);
            let over = _mm_subs_epu16(mx, max_v);
            if _mm_testz_si128(over, over) != 0 {
                let dp = d8.as_mut_ptr().cast::<u8>();
                // SAFETY: `subs_epu16(max(r, g, b), max_valid) == 0` guarantees every lane in
                // `r8`, `g8`, `b8` is `<= max_valid < lut_f32.len()`; `d8` is 128 contiguous
                // bytes (8 x 16-byte RGBA_F32 pixels) on little-endian x86_64.
                unsafe {
                    for i in 0..8 {
                        let rf = u64::from(*lp.add(r8[i] as usize));
                        let gf = u64::from(*lp.add(g8[i] as usize));
                        let bf = u64::from(*lp.add(b8[i] as usize));
                        let p = dp.add(i * 16);
                        core::ptr::write_unaligned(p.cast::<u64>(), rf | (gf << 32));
                        core::ptr::write_unaligned(p.add(8).cast::<u64>(), bf | one_hi);
                    }
                }
            } else {
                scalar::exr_piz_pack_rgb_lut_f32(r8, g8, b8, lut_f32, d8);
            }
        }
        if !rt.is_empty() {
            scalar::exr_piz_pack_rgb_lut_f32(rt, gt, bt, lut_f32, dt);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn dwa_idct_8x8_regs_avx2(src: &[u16; 64]) -> [__m256; 8] {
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
        dwa_idct_1d_avx2(p1)
    }

    // ========================================================================
    // AV1 / AVIF 8-bit AVX2 decode kernels (bit-exact with `scalar.rs`)
    // ========================================================================

    #[inline(always)]
    const fn pack_i16_pair(lo: i16, hi: i16) -> i32 {
        ((lo as u16 as u32) | ((hi as u16 as u32) << 16)) as i32
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_u8x4_i16(s: &[u8]) -> __m128i {
        let v = u32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
        _mm_cvtepu8_epi16(_mm_cvtsi32_si128(v as i32))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_u8x8_i16(s: &[u8]) -> __m128i {
        let b: &[u8; 8] = s[..8].try_into().unwrap();
        let v = i64::from_ne_bytes(*b);
        _mm_cvtepu8_epi16(_mm_cvtsi64_si128(v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_i16_u8x4(d: &mut [u8], v: __m128i) {
        let p = _mm_packus_epi16(v, v);
        let bytes = (_mm_cvtsi128_si32(p) as u32).to_ne_bytes();
        d[..4].copy_from_slice(&bytes);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_i16_u8x8(d: &mut [u8], v: __m128i) {
        let p = _mm_packus_epi16(v, v);
        let bytes = _mm_cvtsi128_si64(p).to_ne_bytes();
        d[..8].copy_from_slice(&bytes);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_i16x4(s: &[i16]) -> __m128i {
        let s4 = &s[..4];
        // SAFETY: `s4` has exactly 4 `i16` elements (8 bytes); unaligned read is valid.
        let v = unsafe { core::ptr::read_unaligned(s4.as_ptr().cast::<i64>()) };
        _mm_cvtsi64_si128(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_i16x4(d: &mut [i16], v: __m128i) {
        let d4 = &mut d[..4];
        let raw = _mm_cvtsi128_si64(v);
        // SAFETY: `d4` has exactly 4 `i16` elements (8 bytes); unaligned write is valid.
        unsafe { core::ptr::write_unaligned(d4.as_mut_ptr().cast::<i64>(), raw) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_i16x8(s: &[i16]) -> __m128i {
        let s8 = &s[..8];
        // SAFETY: `s8` has exactly 8 `i16` elements (16 bytes); `_mm_loadu_si128` is unaligned.
        unsafe { _mm_loadu_si128(s8.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_i16x8(d: &mut [i16], v: __m128i) {
        let d8 = &mut d[..8];
        // SAFETY: `d8` has exactly 8 `i16` elements (16 bytes); `_mm_storeu_si128` is unaligned.
        unsafe { _mm_storeu_si128(d8.as_mut_ptr().cast(), v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_4x4_i16(r: [__m128i; 4]) -> [__m128i; 4] {
        let t0 = _mm_unpacklo_epi16(r[0], r[1]);
        let t1 = _mm_unpacklo_epi16(r[2], r[3]);
        let a = _mm_unpacklo_epi32(t0, t1);
        let b = _mm_unpackhi_epi32(t0, t1);
        [a, _mm_srli_si128::<8>(a), b, _mm_srli_si128::<8>(b)]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_8x8_i16(r: [__m128i; 8]) -> [__m128i; 8] {
        let a0 = _mm_unpacklo_epi16(r[0], r[1]);
        let a1 = _mm_unpackhi_epi16(r[0], r[1]);
        let a2 = _mm_unpacklo_epi16(r[2], r[3]);
        let a3 = _mm_unpackhi_epi16(r[2], r[3]);
        let a4 = _mm_unpacklo_epi16(r[4], r[5]);
        let a5 = _mm_unpackhi_epi16(r[4], r[5]);
        let a6 = _mm_unpacklo_epi16(r[6], r[7]);
        let a7 = _mm_unpackhi_epi16(r[6], r[7]);

        let b0 = _mm_unpacklo_epi32(a0, a2);
        let b1 = _mm_unpackhi_epi32(a0, a2);
        let b2 = _mm_unpacklo_epi32(a1, a3);
        let b3 = _mm_unpackhi_epi32(a1, a3);
        let b4 = _mm_unpacklo_epi32(a4, a6);
        let b5 = _mm_unpackhi_epi32(a4, a6);
        let b6 = _mm_unpacklo_epi32(a5, a7);
        let b7 = _mm_unpackhi_epi32(a5, a7);

        [
            _mm_unpacklo_epi64(b0, b4),
            _mm_unpackhi_epi64(b0, b4),
            _mm_unpacklo_epi64(b1, b5),
            _mm_unpackhi_epi64(b1, b5),
            _mm_unpacklo_epi64(b2, b6),
            _mm_unpackhi_epi64(b2, b6),
            _mm_unpacklo_epi64(b3, b7),
            _mm_unpackhi_epi64(b3, b7),
        ]
    }

    /// Transpose two independent `8×8` `i16` blocks (low and high 128-bit lanes) in parallel.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_8x8_i16_x2(r: [__m256i; 8]) -> [__m256i; 8] {
        let a0 = _mm256_unpacklo_epi16(r[0], r[1]);
        let a1 = _mm256_unpackhi_epi16(r[0], r[1]);
        let a2 = _mm256_unpacklo_epi16(r[2], r[3]);
        let a3 = _mm256_unpackhi_epi16(r[2], r[3]);
        let a4 = _mm256_unpacklo_epi16(r[4], r[5]);
        let a5 = _mm256_unpackhi_epi16(r[4], r[5]);
        let a6 = _mm256_unpacklo_epi16(r[6], r[7]);
        let a7 = _mm256_unpackhi_epi16(r[6], r[7]);
        let b0 = _mm256_unpacklo_epi32(a0, a2);
        let b1 = _mm256_unpackhi_epi32(a0, a2);
        let b2 = _mm256_unpacklo_epi32(a1, a3);
        let b3 = _mm256_unpackhi_epi32(a1, a3);
        let b4 = _mm256_unpacklo_epi32(a4, a6);
        let b5 = _mm256_unpackhi_epi32(a4, a6);
        let b6 = _mm256_unpacklo_epi32(a5, a7);
        let b7 = _mm256_unpackhi_epi32(a5, a7);
        [
            _mm256_unpacklo_epi64(b0, b4),
            _mm256_unpackhi_epi64(b0, b4),
            _mm256_unpacklo_epi64(b1, b5),
            _mm256_unpackhi_epi64(b1, b5),
            _mm256_unpacklo_epi64(b2, b6),
            _mm256_unpackhi_epi64(b2, b6),
            _mm256_unpacklo_epi64(b3, b7),
            _mm256_unpackhi_epi64(b3, b7),
        ]
    }

    /// 4-lane (low 64 bits) AV1 `idct4` using single-half `vpmaddwd` (or `vpmulhrsw` for `nz <= 2`).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_idct4_x4(buf: &mut [__m128i; 4], nz_len: usize) {
        if nz_len <= 1 {
            let dc = _mm_mulhrs_epi16(buf[0], _mm_set1_epi16(23168));
            *buf = [dc; 4];
            return;
        }
        let (b0, b1, b2, b3) = if nz_len == 2 {
            let d = _mm_mulhrs_epi16(buf[0], _mm_set1_epi16(23168));
            let c48 = _mm_set1_epi16(av1_cos128(48) << 3);
            let s48 = _mm_set1_epi16(av1_sin128(48) << 3);
            (
                d,
                d,
                _mm_mulhrs_epi16(buf[1], c48),
                _mm_mulhrs_epi16(buf[1], s48),
            )
        } else {
            let rnd = _mm_set1_epi32(2048);
            let p0 = _mm_unpacklo_epi16(buf[0], buf[2]);
            let p1 = _mm_unpacklo_epi16(buf[1], buf[3]);
            let c32 = av1_cos128(32);
            let c48 = av1_cos128(48);
            let s48 = av1_sin128(48);
            let x0 = _mm_srai_epi32::<12>(_mm_add_epi32(
                _mm_madd_epi16(p0, _mm_set1_epi32(pack_i16_pair(c32, -c32))),
                rnd,
            ));
            let y0 = _mm_srai_epi32::<12>(_mm_add_epi32(
                _mm_madd_epi16(p0, _mm_set1_epi32(pack_i16_pair(c32, c32))),
                rnd,
            ));
            let x1 = _mm_srai_epi32::<12>(_mm_add_epi32(
                _mm_madd_epi16(p1, _mm_set1_epi32(pack_i16_pair(c48, -s48))),
                rnd,
            ));
            let y1 = _mm_srai_epi32::<12>(_mm_add_epi32(
                _mm_madd_epi16(p1, _mm_set1_epi32(pack_i16_pair(s48, c48))),
                rnd,
            ));
            // Pack `(y0, x0)` and `(y1, x1)` together so only 2 `vpackssdw` + 2 `vpaddsw/subsw` run.
            let yx0 = _mm_packs_epi32(y0, x0);
            let yx1 = _mm_packs_epi32(y1, x1);
            let s01 = _mm_adds_epi16(yx0, yx1);
            let d32 = _mm_subs_epi16(yx0, yx1);
            *buf = [s01, _mm_srli_si128::<8>(s01), _mm_srli_si128::<8>(d32), d32];
            return;
        };
        *buf = [
            _mm_adds_epi16(b0, b3),
            _mm_adds_epi16(b1, b2),
            _mm_subs_epi16(b1, b2),
            _mm_subs_epi16(b0, b3),
        ];
    }

    macro_rules! define_av1_tx_1d {
        (
            $mod_name:ident, $vec:ty,
            $zero:ident, $set1_16:ident, $set1_32:ident,
            $adds16:ident, $subs16:ident, $mulhrs16:ident,
            $unpcklo16:ident, $unpckhi16:ident, $madd16:ident,
            $add32:ident, $srai32:ident, $packs32:ident
        ) => {
            mod $mod_name {
                use super::*;

                #[inline]
                #[target_feature(enable = "avx2")]
                fn bf(buf: &mut [$vec], a: usize, b: usize, angle: i32, flip: bool) {
                    let va = buf[a];
                    let vb = buf[b];
                    let c = av1_cos128(angle);
                    let s = av1_sin128(angle);
                    let lo = $unpcklo16(va, vb);
                    let hi = $unpckhi16(va, vb);
                    let cs_x = $set1_32(pack_i16_pair(c, -s));
                    let cs_y = $set1_32(pack_i16_pair(s, c));
                    let rnd = $set1_32(2048);
                    let xl = $srai32::<12>($add32($madd16(lo, cs_x), rnd));
                    let xh = $srai32::<12>($add32($madd16(hi, cs_x), rnd));
                    let yl = $srai32::<12>($add32($madd16(lo, cs_y), rnd));
                    let yh = $srai32::<12>($add32($madd16(hi, cs_y), rnd));
                    let x = $packs32(xl, xh);
                    let y = $packs32(yl, yh);
                    if flip {
                        buf[a] = y;
                        buf[b] = x;
                    } else {
                        buf[a] = x;
                        buf[b] = y;
                    }
                }

                #[inline]
                #[target_feature(enable = "avx2")]
                fn hd(buf: &mut [$vec], a: usize, b: usize, flip: bool) {
                    let (i, j) = if flip { (b, a) } else { (a, b) };
                    let x = buf[i];
                    let y = buf[j];
                    buf[i] = $adds16(x, y);
                    buf[j] = $subs16(x, y);
                }

                #[inline]
                #[target_feature(enable = "avx2")]
                pub(super) fn idct4(buf: &mut [$vec; 4]) {
                    let mut b = [buf[0], buf[2], buf[1], buf[3]];
                    bf(&mut b, 0, 1, 32, true);
                    bf(&mut b, 2, 3, 48, false);
                    hd(&mut b, 0, 3, false);
                    hd(&mut b, 1, 2, false);
                    *buf = b;
                }

                /// Exact `bf(va, 0, angle, false)` for `|cos|, |sin| <= 4095` (`(v * c + 2048) >> 12`).
                #[inline]
                #[target_feature(enable = "avx2")]
                fn bf_b0(va: $vec, angle: i32) -> ($vec, $vec) {
                    let c = $set1_16((av1_cos128(angle) << 3) as i16);
                    let s = $set1_16((av1_sin128(angle) << 3) as i16);
                    ($mulhrs16(va, c), $mulhrs16(va, s))
                }

                /// Exact `bf(0, vb, angle, false)` for `|cos|, |sin| <= 4095`.
                #[inline]
                #[target_feature(enable = "avx2")]
                fn bf_a0(vb: $vec, angle: i32) -> ($vec, $vec) {
                    let ns = $set1_16(((-av1_sin128(angle)) << 3) as i16);
                    let c = $set1_16((av1_cos128(angle) << 3) as i16);
                    ($mulhrs16(vb, ns), $mulhrs16(vb, c))
                }

                #[inline]
                #[target_feature(enable = "avx2")]
                pub(super) fn idct8_low4(buf: &mut [$vec; 8]) {
                    let (b4, b7) = bf_b0(buf[1], 56);
                    let (b5, b6) = bf_a0(buf[3], 24);
                    let d0 = $mulhrs16(buf[0], $set1_16(23168));
                    let (b2, b3) = bf_b0(buf[2], 48);
                    let mut b = [d0, d0, b2, b3, b4, b5, b6, b7];
                    hd(&mut b, 4, 5, false);
                    hd(&mut b, 6, 7, true);
                    hd(&mut b, 0, 3, false);
                    hd(&mut b, 1, 2, false);
                    bf(&mut b, 6, 5, 32, true);
                    hd(&mut b, 0, 7, false);
                    hd(&mut b, 1, 6, false);
                    hd(&mut b, 2, 5, false);
                    hd(&mut b, 3, 4, false);
                    *buf = b;
                }

                #[inline]
                #[target_feature(enable = "avx2")]
                pub(super) fn idct8_nz(buf: &mut [$vec; 8], nz_len: usize) {
                    if nz_len <= 1 {
                        *buf = [$mulhrs16(buf[0], $set1_16(23168)); 8];
                    } else if nz_len <= 4 {
                        idct8_low4(buf);
                    } else {
                        idct8(buf);
                    }
                }

                /// Unrolled `idct16`; requires `buf[nz_len..16]` (or `buf[nz_len..8]` when
                /// `nz_len <= 8`) to be zero.
                #[inline]
                #[target_feature(enable = "avx2")]
                pub(super) fn idct16_nz(buf: &mut [$vec; 16], nz_len: usize) {
                    if nz_len <= 1 {
                        *buf = [$mulhrs16(buf[0], $set1_16(23168)); 16];
                        return;
                    }
                    let mut b = if nz_len <= 8 {
                        let (b8, b15) = bf_b0(buf[1], 60);
                        let (b9, b14) = bf_a0(buf[7], 28);
                        let (b10, b13) = bf_b0(buf[5], 44);
                        let (b11, b12) = bf_a0(buf[3], 12);
                        let (b4, b7) = bf_b0(buf[2], 56);
                        let (b5, b6) = bf_a0(buf[6], 24);
                        let d0 = $mulhrs16(buf[0], $set1_16(23168));
                        let (b2, b3) = bf_b0(buf[4], 48);
                        [
                            d0, d0, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15,
                        ]
                    } else {
                        let mut t = [
                            buf[0], buf[8], buf[4], buf[12], buf[2], buf[10], buf[6], buf[14],
                            buf[1], buf[9], buf[5], buf[13], buf[3], buf[11], buf[7], buf[15],
                        ];
                        bf(&mut t, 8, 15, 60, false);
                        bf(&mut t, 9, 14, 28, false);
                        bf(&mut t, 10, 13, 44, false);
                        bf(&mut t, 11, 12, 12, false);
                        bf(&mut t, 4, 7, 56, false);
                        bf(&mut t, 5, 6, 24, false);
                        bf(&mut t, 0, 1, 32, true);
                        bf(&mut t, 2, 3, 48, false);
                        t
                    };
                    hd(&mut b, 8, 9, false);
                    hd(&mut b, 10, 11, true);
                    hd(&mut b, 12, 13, false);
                    hd(&mut b, 14, 15, true);
                    hd(&mut b, 4, 5, false);
                    hd(&mut b, 6, 7, true);
                    bf(&mut b, 14, 9, 48, true);
                    bf(&mut b, 13, 10, 112, true);
                    hd(&mut b, 0, 3, false);
                    hd(&mut b, 1, 2, false);
                    bf(&mut b, 6, 5, 32, true);
                    hd(&mut b, 8, 11, false);
                    hd(&mut b, 9, 10, false);
                    hd(&mut b, 12, 15, true);
                    hd(&mut b, 13, 14, true);
                    hd(&mut b, 0, 7, false);
                    hd(&mut b, 1, 6, false);
                    hd(&mut b, 2, 5, false);
                    hd(&mut b, 3, 4, false);
                    bf(&mut b, 13, 10, 32, true);
                    bf(&mut b, 12, 11, 32, true);
                    for i in 0..8 {
                        hd(&mut b, i, 15 - i, false);
                    }
                    *buf = b;
                }

                #[inline]
                #[target_feature(enable = "avx2")]
                pub(super) fn idct8(buf: &mut [$vec; 8]) {
                    let mut b = [
                        buf[0], buf[4], buf[2], buf[6], buf[1], buf[5], buf[3], buf[7],
                    ];
                    bf(&mut b, 4, 7, 56, false);
                    bf(&mut b, 5, 6, 24, false);
                    bf(&mut b, 0, 1, 32, true);
                    bf(&mut b, 2, 3, 48, false);
                    hd(&mut b, 4, 5, false);
                    hd(&mut b, 6, 7, true);
                    hd(&mut b, 0, 3, false);
                    hd(&mut b, 1, 2, false);
                    bf(&mut b, 6, 5, 32, true);
                    hd(&mut b, 0, 7, false);
                    hd(&mut b, 1, 6, false);
                    hd(&mut b, 2, 5, false);
                    hd(&mut b, 3, 4, false);
                    *buf = b;
                }

                #[target_feature(enable = "avx2")]
                fn idct_n<const N: usize, const LEN: usize>(out: &mut [$vec], nz_len: usize) {
                    let len = LEN;
                    let mut work = [$zero(); LEN];
                    for (i, &v) in out[..nz_len.min(LEN)].iter().enumerate() {
                        work[av1_brev(N, i) & (LEN - 1)] = v;
                    }
                    let buf = &mut work;
                    if N == 6 {
                        for i in 0..16 {
                            bf(buf, 32 + i, 63 - i, 63 - 4 * (av1_brev(4, i) as i32), false);
                        }
                    }
                    if N >= 5 {
                        for i in 0..8 {
                            bf(
                                buf,
                                16 + i,
                                31 - i,
                                6 + ((av1_brev(3, 7 - i) as i32) << 3),
                                false,
                            );
                        }
                    }
                    if N == 6 {
                        for i in 0..16 {
                            hd(buf, 32 + i * 2, 33 + i * 2, (i & 1) != 0);
                        }
                    }
                    if N >= 4 {
                        for i in 0..4 {
                            bf(
                                buf,
                                8 + i,
                                15 - i,
                                12 + ((av1_brev(2, 3 - i) as i32) << 4),
                                false,
                            );
                        }
                    }
                    if N >= 5 {
                        for i in 0..8 {
                            hd(buf, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0);
                        }
                    }
                    if N == 6 {
                        for i in 0..4 {
                            for j in 0..2 {
                                bf(
                                    buf,
                                    62 - i * 4 - j,
                                    33 + i * 4 + j,
                                    60 - 16 * (av1_brev(2, i) as i32) + 64 * (j as i32),
                                    true,
                                );
                            }
                        }
                    }
                    bf(buf, 4, 7, 56, false);
                    bf(buf, 5, 6, 24, false);
                    if N >= 4 {
                        for i in 0..4 {
                            hd(buf, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0);
                        }
                    }
                    if N >= 5 {
                        for i in 0..2 {
                            for j in 0..2 {
                                bf(
                                    buf,
                                    30 - 4 * i - j,
                                    17 + 4 * i + j,
                                    24 + ((j as i32) << 6) + (((1 - i) as i32) << 5),
                                    true,
                                );
                            }
                        }
                    }
                    if N == 6 {
                        for i in 0..8 {
                            for j in 0..2 {
                                hd(buf, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0);
                            }
                        }
                    }
                    bf(buf, 0, 1, 32, true);
                    bf(buf, 2, 3, 48, false);
                    hd(buf, 4, 5, false);
                    hd(buf, 6, 7, true);
                    if N >= 4 {
                        bf(buf, 14, 9, 48, true);
                        bf(buf, 13, 10, 112, true);
                    }
                    if N >= 5 {
                        for i in 0..4 {
                            for j in 0..2 {
                                hd(buf, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0);
                            }
                        }
                    }
                    if N == 6 {
                        for i in 0..2 {
                            for j in 0..4 {
                                bf(
                                    buf,
                                    61 - i * 8 - j,
                                    34 + i * 8 + j,
                                    56 - (i as i32) * 32 + ((j >> 1) as i32) * 64,
                                    true,
                                );
                            }
                        }
                    }
                    hd(buf, 0, 3, false);
                    hd(buf, 1, 2, false);
                    bf(buf, 6, 5, 32, true);
                    if N >= 4 {
                        for i in 0..2 {
                            for j in 0..2 {
                                hd(buf, 8 + 4 * i + j, 11 + 4 * i - j, i != 0);
                            }
                        }
                    }
                    if N >= 5 {
                        for i in 0..4 {
                            bf(buf, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true);
                        }
                    }
                    if N == 6 {
                        for i in 0..4 {
                            for j in 0..4 {
                                hd(buf, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0);
                            }
                        }
                    }
                    for i in 0..4 {
                        hd(buf, i, 7 - i, false);
                    }
                    if N >= 4 {
                        bf(buf, 13, 10, 32, true);
                        bf(buf, 12, 11, 32, true);
                    }
                    if N >= 5 {
                        for i in 0..2 {
                            for j in 0..4 {
                                hd(buf, 16 + i * 8 + j, 23 + i * 8 - j, i != 0);
                            }
                        }
                    }
                    if N == 6 {
                        for i in 0..8 {
                            bf(buf, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
                        }
                    }
                    if N >= 4 {
                        for i in 0..8 {
                            hd(buf, i, 15 - i, false);
                        }
                    }
                    if N >= 5 {
                        for i in 0..4 {
                            bf(buf, 27 - i, 20 + i, 32, true);
                        }
                    }
                    if N == 6 {
                        for i in 0..8 {
                            hd(buf, 32 + i, 47 - i, false);
                            hd(buf, 48 + i, 63 - i, true);
                        }
                    }
                    if N >= 5 {
                        for i in 0..16 {
                            hd(buf, i, 31 - i, false);
                        }
                    }
                    if N == 6 {
                        for i in 0..8 {
                            bf(buf, 55 - i, 40 + i, 32, true);
                        }
                        for i in 0..32 {
                            hd(buf, i, 63 - i, false);
                        }
                    }
                    out[..len].copy_from_slice(&buf[..len]);
                }

                #[inline]
                #[target_feature(enable = "avx2")]
                pub(super) fn iadst4(buf: &mut [$vec; 4]) {
                    let p02_l = $unpcklo16(buf[0], buf[2]);
                    let p02_h = $unpckhi16(buf[0], buf[2]);
                    let p31_l = $unpcklo16(buf[3], buf[1]);
                    let p31_h = $unpckhi16(buf[3], buf[1]);
                    let rnd = $set1_32(2048);
                    let dot = |k02: i32, k31: i32| -> $vec {
                        let a = $set1_32(k02);
                        let b = $set1_32(k31);
                        let l = $srai32::<12>($add32(
                            $add32($madd16(p02_l, a), $madd16(p31_l, b)),
                            rnd,
                        ));
                        let h = $srai32::<12>($add32(
                            $add32($madd16(p02_h, a), $madd16(p31_h, b)),
                            rnd,
                        ));
                        $packs32(l, h)
                    };
                    buf[0] = dot(pack_i16_pair(1321, 3803), pack_i16_pair(2482, 3344));
                    buf[1] = dot(pack_i16_pair(2482, -1321), pack_i16_pair(-3803, 3344));
                    buf[2] = dot(pack_i16_pair(3344, -3344), pack_i16_pair(3344, 0));
                    buf[3] = dot(pack_i16_pair(3803, 2482), pack_i16_pair(-1321, -3344));
                }

                #[inline]
                #[target_feature(enable = "avx2")]
                pub(super) fn iadst8(buf: &mut [$vec; 8]) {
                    let mut b = [
                        buf[7], buf[0], buf[5], buf[2], buf[3], buf[4], buf[1], buf[6],
                    ];
                    for i in 0..4 {
                        bf(&mut b, 2 * i, 2 * i + 1, 60 - 16 * (i as i32), true);
                    }
                    for i in 0..4 {
                        hd(&mut b, i, 4 + i, false);
                    }
                    bf(&mut b, 4, 5, 48, true);
                    bf(&mut b, 7, 6, 16, true);
                    for i in 0..2 {
                        for j in 0..2 {
                            hd(&mut b, 4 * j + i, 2 + 4 * j + i, false);
                        }
                    }
                    bf(&mut b, 2, 3, 32, true);
                    bf(&mut b, 6, 7, 32, true);
                    // Saturating `-(-32768) = 32767` is bit-identical to `32768` after
                    // `round2(v, s).clamp(-32768, 32767)` for all `s in {0, 1, 2, 4}`.
                    let z = $zero();
                    for (i, &idx) in AV1_IADST8_OUT.iter().enumerate() {
                        let v = b[usize::from(idx)];
                        buf[i] = if (i & 1) != 0 { $subs16(z, v) } else { v };
                    }
                }

                #[target_feature(enable = "avx2")]
                fn iadst16(buf: &mut [$vec]) {
                    let z = $zero();
                    let mut b = [z; 16];
                    for (i, cell) in b.iter_mut().enumerate() {
                        *cell = buf[if (i & 1) != 0 { i - 1 } else { 15 - i }];
                    }
                    for i in 0..8 {
                        bf(&mut b, 2 * i, 2 * i + 1, 62 - 8 * (i as i32), true);
                    }
                    for i in 0..8 {
                        hd(&mut b, i, 8 + i, false);
                    }
                    for i in 0..2 {
                        bf(&mut b, 8 + 2 * i, 9 + 2 * i, 56 - 32 * (i as i32), true);
                        bf(&mut b, 13 + 2 * i, 12 + 2 * i, 8 + 32 * (i as i32), true);
                    }
                    for i in 0..4 {
                        for j in 0..2 {
                            hd(&mut b, 8 * j + i, 4 + 8 * j + i, false);
                        }
                    }
                    for i in 0..2 {
                        for j in 0..2 {
                            bf(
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
                            hd(&mut b, 4 * j + i, 2 + 4 * j + i, false);
                        }
                    }
                    for i in 0..4 {
                        bf(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true);
                    }
                    for (i, &idx) in AV1_IADST16_OUT.iter().enumerate() {
                        let v = b[usize::from(idx)];
                        buf[i] = if (i & 1) != 0 { $subs16(z, v) } else { v };
                    }
                }

                #[inline]
                #[target_feature(enable = "avx2")]
                pub(super) fn inv_da(buf: &mut [$vec], kind: Av1Tx1d, n: usize, nz_len: usize) {
                    if kind == Av1Tx1d::Dct {
                        if nz_len <= 1 {
                            let dc = $mulhrs16(buf[0], $set1_16(23168));
                            buf[..1usize << n].fill(dc);
                            return;
                        }
                        match n {
                            2 => idct4((&mut buf[..4]).try_into().unwrap()),
                            3 => {
                                if let Some(b8) = buf.first_chunk_mut::<8>() {
                                    idct8_nz(b8, nz_len);
                                }
                            }
                            4 => {
                                if let Some(b16) = buf.first_chunk_mut::<16>() {
                                    let lim = if nz_len <= 8 { 8 } else { 16 };
                                    for slot in &mut b16[nz_len.min(lim)..lim] {
                                        *slot = $zero();
                                    }
                                    idct16_nz(b16, nz_len);
                                }
                            }
                            5 => idct_n::<5, 32>(buf, nz_len),
                            _ => idct_n::<6, 64>(buf, nz_len),
                        }
                    } else {
                        match n {
                            2 => iadst4((&mut buf[..4]).try_into().unwrap()),
                            3 => iadst8((&mut buf[..8]).try_into().unwrap()),
                            _ => iadst16(buf),
                        }
                    }
                }
            }
        };
    }

    define_av1_tx_1d!(
        av1_tx_x8,
        __m128i,
        _mm_setzero_si128,
        _mm_set1_epi16,
        _mm_set1_epi32,
        _mm_adds_epi16,
        _mm_subs_epi16,
        _mm_mulhrs_epi16,
        _mm_unpacklo_epi16,
        _mm_unpackhi_epi16,
        _mm_madd_epi16,
        _mm_add_epi32,
        _mm_srai_epi32,
        _mm_packs_epi32
    );

    define_av1_tx_1d!(
        av1_tx_x16,
        __m256i,
        _mm256_setzero_si256,
        _mm256_set1_epi16,
        _mm256_set1_epi32,
        _mm256_adds_epi16,
        _mm256_subs_epi16,
        _mm256_mulhrs_epi16,
        _mm256_unpacklo_epi16,
        _mm256_unpackhi_epi16,
        _mm256_madd_epi16,
        _mm256_add_epi32,
        _mm256_srai_epi32,
        _mm256_packs_epi32
    );

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_add_res_u8x16(d: &mut [u8], r: __m256i) {
        let d16 = &mut d[..16];
        // SAFETY: `d16` has exactly 16 bytes; unaligned 128-bit load/store is valid.
        unsafe {
            let cur = _mm256_cvtepu8_epi16(_mm_loadu_si128(d16.as_ptr().cast()));
            let sum = _mm256_adds_epi16(cur, r);
            let out = _mm_packus_epi16(
                _mm256_castsi256_si128(sum),
                _mm256_extracti128_si256::<1>(sum),
            );
            _mm_storeu_si128(d16.as_mut_ptr().cast(), out);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_rev_i16x8(v: __m128i) -> __m128i {
        let m = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
        _mm_shuffle_epi8(v, m)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_rev_i16x16(v: __m256i) -> __m256i {
        let m = _mm256_setr_epi8(
            14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6,
            7, 4, 5, 2, 3, 0, 1,
        );
        _mm256_permute2x128_si256::<0x01>(_mm256_shuffle_epi8(v, m), _mm256_shuffle_epi8(v, m))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_add_dc_u8_inner<const POS: bool>(
        dst: &mut [u8],
        stride: usize,
        w: usize,
        h: usize,
        mag: u8,
    ) {
        if !scalar::av1_rect_fits(dst.len(), stride, w, h) {
            return;
        }
        let d128 = _mm_set1_epi8(mag as i8);
        let op128 = |v: __m128i| {
            if POS {
                _mm_adds_epu8(v, d128)
            } else {
                _mm_subs_epu8(v, d128)
            }
        };
        let d256 = _mm256_set1_epi8(mag as i8);
        let op256 = |v: __m256i| {
            if POS {
                _mm256_adds_epu8(v, d256)
            } else {
                _mm256_subs_epu8(v, d256)
            }
        };
        // SAFETY: Caller verified `scalar::av1_rect_fits(dst.len(), stride, w, h)`, so for
        // every `i in 0..h`, `ptr.add(i * stride)` covers `w` valid writable bytes inside `dst`.
        // All loads/stores are unaligned and no `&mut` reborrow of `dst` occurs in this block.
        unsafe {
            let base = dst.as_mut_ptr();
            match w {
                4 => {
                    for i in 0..h {
                        let p = base.add(i * stride);
                        let v = _mm_cvtsi32_si128(core::ptr::read_unaligned(p.cast::<i32>()));
                        core::ptr::write_unaligned(p.cast::<i32>(), _mm_cvtsi128_si32(op128(v)));
                    }
                    return;
                }
                8 => {
                    for i in 0..h {
                        let p = base.add(i * stride);
                        let v = _mm_loadl_epi64(p.cast());
                        _mm_storel_epi64(p.cast(), op128(v));
                    }
                    return;
                }
                16 => {
                    for i in 0..h {
                        let p = base.add(i * stride);
                        let v = _mm_loadu_si128(p.cast());
                        _mm_storeu_si128(p.cast(), op128(v));
                    }
                    return;
                }
                32 => {
                    for i in 0..h {
                        let p = base.add(i * stride);
                        let v = _mm256_loadu_si256(p.cast());
                        _mm256_storeu_si256(p.cast(), op256(v));
                    }
                    return;
                }
                64 => {
                    for i in 0..h {
                        let p = base.add(i * stride);
                        let v0 = _mm256_loadu_si256(p.cast());
                        let v1 = _mm256_loadu_si256(p.add(32).cast());
                        _mm256_storeu_si256(p.cast(), op256(v0));
                        _mm256_storeu_si256(p.add(32).cast(), op256(v1));
                    }
                    return;
                }
                _ => {}
            }
        }
        for i in 0..h {
            let row = &mut dst[i * stride..i * stride + w];
            let mut x = 0usize;
            while x + 32 <= w {
                let s = &mut row[x..x + 32];
                // SAFETY: `s` has exactly 32 bytes; unaligned 256-bit load/store is valid.
                unsafe {
                    let p = s.as_mut_ptr();
                    _mm256_storeu_si256(p.cast(), op256(_mm256_loadu_si256(p.cast())));
                }
                x += 32;
            }
            if x + 16 <= w {
                let s = &mut row[x..x + 16];
                // SAFETY: `s` has exactly 16 bytes; unaligned 128-bit load/store is valid.
                unsafe {
                    let p = s.as_mut_ptr();
                    _mm_storeu_si128(p.cast(), op128(_mm_loadu_si128(p.cast())));
                }
                x += 16;
            }
            if x + 8 <= w {
                let b: [u8; 8] = row[x..x + 8].try_into().unwrap();
                let o = op128(_mm_cvtsi64_si128(i64::from_ne_bytes(b)));
                row[x..x + 8].copy_from_slice(&_mm_cvtsi128_si64(o).to_ne_bytes());
                x += 8;
            }
            if x + 4 <= w {
                let b: [u8; 4] = row[x..x + 4].try_into().unwrap();
                let o = op128(_mm_cvtsi32_si128(i32::from_ne_bytes(b)));
                row[x..x + 4].copy_from_slice(&_mm_cvtsi128_si32(o).to_ne_bytes());
                x += 4;
            }
            for px in &mut row[x..] {
                *px = if POS {
                    px.saturating_add(mag)
                } else {
                    px.saturating_sub(mag)
                };
            }
        }
    }

    /// AVX2 implementation of [`crate::av1_add_dc_u8`].
    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_add_dc_u8_avx2(dst: &mut [u8], stride: usize, w: usize, h: usize, dc: i16) {
        if dc == 0 {
            return;
        }
        let mag = dc.unsigned_abs().min(255) as u8;
        if dc > 0 {
            av1_add_dc_u8_inner::<true>(dst, stride, w, h, mag);
        } else {
            av1_add_dc_u8_inner::<false>(dst, stride, w, h, mag);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_row_shift_x8(v: __m128i, rs: u8) -> __m128i {
        match rs {
            1 => _mm_mulhrs_epi16(v, _mm_set1_epi16(16384)),
            2 => _mm_mulhrs_epi16(v, _mm_set1_epi16(8192)),
            _ => v,
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_row_shift_x16(v: __m256i, rs: u8) -> __m256i {
        match rs {
            1 => _mm256_mulhrs_epi16(v, _mm256_set1_epi16(16384)),
            2 => _mm256_mulhrs_epi16(v, _mm256_set1_epi16(8192)),
            _ => v,
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_load_strip_8x8(
        coeffs: &[i16],
        tw: usize,
        r0: usize,
        rn: usize,
        c0: usize,
    ) -> [__m128i; 8] {
        let mut blk = [_mm_setzero_si128(); 8];
        if tw - c0 >= 8 {
            for (k, slot) in blk[..rn].iter_mut().enumerate() {
                *slot = load_i16x8(&coeffs[(r0 + k) * tw + c0..]);
            }
        } else {
            for (k, slot) in blk[..rn].iter_mut().enumerate() {
                *slot = load_i16x4(&coeffs[(r0 + k) * tw + c0..]);
            }
        }
        transpose_8x8_i16(blk)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn av1_fill_rect_u8_avx2(dst: *mut u8, stride: usize, w: usize, h: usize, val: u8) {
        // SAFETY: caller verified `av1_tx_valid` so `dst[0..(h-1)*stride + w]` is valid
        // and `w in {4, 8, 16, 32, 64}`; indexing `dst.add(r * stride)` stays in bounds.
        unsafe {
            match w {
                4 => {
                    let v = u32::from_ne_bytes([val; 4]);
                    for r in 0..h {
                        dst.add(r * stride).cast::<u32>().write_unaligned(v);
                    }
                }
                8 => {
                    let v = u64::from_ne_bytes([val; 8]);
                    for r in 0..h {
                        dst.add(r * stride).cast::<u64>().write_unaligned(v);
                    }
                }
                16 => {
                    let v = _mm_set1_epi8(val as i8);
                    for r in 0..h {
                        _mm_storeu_si128(dst.add(r * stride).cast(), v);
                    }
                }
                32 => {
                    let v = _mm256_set1_epi8(val as i8);
                    for r in 0..h {
                        _mm256_storeu_si256(dst.add(r * stride).cast(), v);
                    }
                }
                _ => {
                    let v = _mm256_set1_epi8(val as i8);
                    for r in 0..h {
                        let p = dst.add(r * stride);
                        _mm256_storeu_si256(p.cast(), v);
                        _mm256_storeu_si256(p.add(32).cast(), v);
                    }
                }
            }
        }
    }

    /// AVX2 implementation of [`crate::av1_inv_tx_2d_dc_u8`]: fuses a constant `dc_pred`
    /// prediction directly into the `4×4`, `8×8`, and DC-only stores (skipping both the
    /// prior `fill_rect` store and the `dst` reload + STLF stall).
    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_inv_tx_2d_dc_u8_avx2(
        coeffs: &[i16],
        scratch: &mut [i16; 4096],
        dst: &mut [u8],
        stride: usize,
        p: Av1InvTxParams,
        dc_pred: u8,
    ) {
        av1_inv_tx_2d_u8_avx2_impl::<true>(coeffs, scratch, dst, stride, p, dc_pred);
    }

    /// AVX2 implementation of [`crate::av1_inv_tx_2d_add_u8`].
    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_inv_tx_2d_add_u8_avx2(
        coeffs: &[i16],
        scratch: &mut [i16; 4096],
        dst: &mut [u8],
        stride: usize,
        p: Av1InvTxParams,
    ) {
        av1_inv_tx_2d_u8_avx2_impl::<false>(coeffs, scratch, dst, stride, p, 0);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_inv_tx_2d_u8_avx2_impl<const DC_PRED: bool>(
        coeffs: &[i16],
        scratch: &mut [i16; 4096],
        dst: &mut [u8],
        stride: usize,
        p: Av1InvTxParams,
        dc_pred: u8,
    ) {
        let Some((w, h, tw, nr, nc)) = scalar::av1_tx_valid(coeffs.len(), dst.len(), stride, p)
        else {
            return;
        };
        let lw = usize::from(p.log2_w);
        let lh = usize::from(p.log2_h);
        let rs = p.row_shift;

        // Whole-block DC-only DCT_DCT fast path.
        if nr == 1 && nc == 1 && p.row_kind == Av1Tx1d::Dct && p.col_kind == Av1Tx1d::Dct {
            let r0 = (i32::from(coeffs[0]) * 2896 + 2048) >> 12;
            let r1 = if rs == 0 {
                r0
            } else {
                (r0 + (1 << (rs - 1))) >> rs
            };
            let dc = (((r1 * 2896 + 2048) >> 12) + 8) >> 4;
            if DC_PRED {
                let v = (i32::from(dc_pred) + dc).clamp(0, 255) as u8;
                // SAFETY: `av1_tx_valid` verified `dst`, `stride`, `w`, `h` above.
                unsafe { av1_fill_rect_u8_avx2(dst.as_mut_ptr(), stride, w, h, v) };
            } else {
                av1_add_dc_u8_avx2(dst, stride, w, h, dc as i16);
            }
            return;
        }

        // Pure in-register 4x4 DCT/ADST fast path.
        if lw == 2 && lh == 2 && p.row_kind != Av1Tx1d::Idtx && p.col_kind != Av1Tx1d::Idtx {
            let z = _mm_setzero_si128();
            let mut rows = [z; 4];
            for (i, slot) in rows[..nr].iter_mut().enumerate() {
                *slot = load_i16x4(&coeffs[i * 4..]);
            }
            let mut v = transpose_4x4_i16(rows);
            if nc < 4 {
                v[3] = z;
                if nc < 3 {
                    v[2] = z;
                    if nc < 2 {
                        v[1] = z;
                    }
                }
            }
            if p.row_kind == Av1Tx1d::Dct {
                av1_idct4_x4(&mut v, nc);
            } else {
                av1_tx_x8::iadst4(&mut v);
            }
            if rs != 0 {
                for slot in &mut v {
                    *slot = av1_row_shift_x8(*slot, rs);
                }
            }
            let mut c = transpose_4x4_i16(v);
            if p.col_kind == Av1Tx1d::Dct {
                av1_idct4_x4(&mut c, nr);
            } else {
                av1_tx_x8::iadst4(&mut c);
            }
            let sh4 = _mm_set1_epi16(2048);
            let dcv = _mm_set1_epi16(i16::from(dc_pred));
            if !p.flip_lr && !p.flip_ud {
                // SAFETY: `av1_tx_valid` verified `3 * stride + 4 <= dst.len()`.
                unsafe {
                    let dp = dst.as_mut_ptr();
                    for (i, &cv) in c.iter().enumerate() {
                        let r = _mm_mulhrs_epi16(cv, sh4);
                        let rp = dp.add(i * stride);
                        let cur = if DC_PRED {
                            dcv
                        } else {
                            _mm_cvtepu8_epi16(_mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()))
                        };
                        let pk = _mm_packus_epi16(_mm_adds_epi16(cur, r), z);
                        rp.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(pk));
                    }
                }
            } else {
                for (i, &cv) in c.iter().enumerate() {
                    let mut r = _mm_mulhrs_epi16(cv, sh4);
                    if p.flip_lr {
                        r = _mm_shufflelo_epi16::<0x1B>(r);
                    }
                    let yy = if p.flip_ud { 3 - i } else { i };
                    let row = &mut dst[yy * stride..yy * stride + 4];
                    let cur = if DC_PRED { dcv } else { load_u8x4_i16(row) };
                    store_i16_u8x4(row, _mm_adds_epi16(cur, r));
                }
            }
            return;
        }

        // Pure in-register 8x8 DCT/ADST fast path.
        if lw == 3 && lh == 3 && p.row_kind != Av1Tx1d::Idtx && p.col_kind != Av1Tx1d::Idtx {
            macro_rules! tr8x8 {
                ($r:expr) => {{
                    let [r0, r1, r2, r3, r4, r5, r6, r7] = $r;
                    let a0 = _mm_unpacklo_epi16(r0, r1);
                    let a1 = _mm_unpackhi_epi16(r0, r1);
                    let a2 = _mm_unpacklo_epi16(r2, r3);
                    let a3 = _mm_unpackhi_epi16(r2, r3);
                    let a4 = _mm_unpacklo_epi16(r4, r5);
                    let a5 = _mm_unpackhi_epi16(r4, r5);
                    let a6 = _mm_unpacklo_epi16(r6, r7);
                    let a7 = _mm_unpackhi_epi16(r6, r7);
                    let b0 = _mm_unpacklo_epi32(a0, a2);
                    let b1 = _mm_unpackhi_epi32(a0, a2);
                    let b2 = _mm_unpacklo_epi32(a1, a3);
                    let b3 = _mm_unpackhi_epi32(a1, a3);
                    let b4 = _mm_unpacklo_epi32(a4, a6);
                    let b5 = _mm_unpackhi_epi32(a4, a6);
                    let b6 = _mm_unpacklo_epi32(a5, a7);
                    let b7 = _mm_unpackhi_epi32(a5, a7);
                    [
                        _mm_unpacklo_epi64(b0, b4),
                        _mm_unpackhi_epi64(b0, b4),
                        _mm_unpacklo_epi64(b1, b5),
                        _mm_unpackhi_epi64(b1, b5),
                        _mm_unpacklo_epi64(b2, b6),
                        _mm_unpackhi_epi64(b2, b6),
                        _mm_unpacklo_epi64(b3, b7),
                        _mm_unpackhi_epi64(b3, b7),
                    ]
                }};
            }
            let z = _mm_setzero_si128();
            // SAFETY: `av1_tx_valid` verified `1 <= nr <= 8` and `coeffs.len() >= nr * 8`.
            let rows = unsafe {
                let cp = coeffs.as_ptr();
                [
                    _mm_loadu_si128(cp.cast()),
                    if nr > 1 {
                        _mm_loadu_si128(cp.add(8).cast())
                    } else {
                        z
                    },
                    if nr > 2 {
                        _mm_loadu_si128(cp.add(16).cast())
                    } else {
                        z
                    },
                    if nr > 3 {
                        _mm_loadu_si128(cp.add(24).cast())
                    } else {
                        z
                    },
                    if nr > 4 {
                        _mm_loadu_si128(cp.add(32).cast())
                    } else {
                        z
                    },
                    if nr > 5 {
                        _mm_loadu_si128(cp.add(40).cast())
                    } else {
                        z
                    },
                    if nr > 6 {
                        _mm_loadu_si128(cp.add(48).cast())
                    } else {
                        z
                    },
                    if nr > 7 {
                        _mm_loadu_si128(cp.add(56).cast())
                    } else {
                        z
                    },
                ]
            };
            let mut v = tr8x8!(rows);
            if nc < 8 {
                if nc == 0 {
                    v[0] = z;
                }
                if nc <= 1 {
                    v[1] = z;
                }
                if nc <= 2 {
                    v[2] = z;
                }
                if nc <= 3 {
                    v[3] = z;
                }
                if nc <= 4 {
                    v[4] = z;
                }
                if nc <= 5 {
                    v[5] = z;
                }
                if nc <= 6 {
                    v[6] = z;
                }
                v[7] = z;
            }
            if p.row_kind == Av1Tx1d::Dct {
                av1_tx_x8::idct8_nz(&mut v, nc);
            } else {
                av1_tx_x8::iadst8(&mut v);
            }
            if rs != 0 {
                for slot in &mut v {
                    *slot = av1_row_shift_x8(*slot, rs);
                }
            }
            let mut c = tr8x8!(v);
            if p.col_kind == Av1Tx1d::Dct {
                av1_tx_x8::idct8_nz(&mut c, nr);
            } else {
                av1_tx_x8::iadst8(&mut c);
            }
            let sh4 = _mm_set1_epi16(2048);
            let dcv = _mm_set1_epi16(i16::from(dc_pred));
            if !p.flip_lr && !p.flip_ud {
                // SAFETY: `av1_tx_valid` verified `7 * stride + 8 <= dst.len()`.
                unsafe {
                    let dp = dst.as_mut_ptr();
                    for k in 0..4 {
                        let i0 = k * 2;
                        let rp0 = dp.add(i0 * stride);
                        let rp1 = rp0.add(stride);
                        let r0 = _mm_mulhrs_epi16(c[i0], sh4);
                        let r1 = _mm_mulhrs_epi16(c[i0 + 1], sh4);
                        let (cur0, cur1) = if DC_PRED {
                            (dcv, dcv)
                        } else {
                            (
                                _mm_cvtepu8_epi16(_mm_loadl_epi64(rp0.cast())),
                                _mm_cvtepu8_epi16(_mm_loadl_epi64(rp1.cast())),
                            )
                        };
                        let pk =
                            _mm_packus_epi16(_mm_adds_epi16(cur0, r0), _mm_adds_epi16(cur1, r1));
                        _mm_storel_epi64(rp0.cast(), pk);
                        _mm_storel_epi64(rp1.cast(), _mm_srli_si128::<8>(pk));
                    }
                }
            } else {
                for (i, &cv) in c.iter().enumerate() {
                    let mut r = _mm_mulhrs_epi16(cv, sh4);
                    if p.flip_lr {
                        r = av1_rev_i16x8(r);
                    }
                    let yy = if p.flip_ud { 7 - i } else { i };
                    let row = &mut dst[yy * stride..yy * stride + 8];
                    let cur = if DC_PRED { dcv } else { load_u8x8_i16(row) };
                    store_i16_u8x8(row, _mm_adds_epi16(cur, r));
                }
            }
            return;
        }

        // Pure in-register 4x8, 8x4, 8x16, and 16x{4,8,16} DCT/ADST fast paths (no scratch STLF).
        if lw <= 4
            && lh <= 4
            && (lw >= 3 || lh == 3)
            && p.row_kind != Av1Tx1d::Idtx
            && p.col_kind != Av1Tx1d::Idtx
        {
            av1_inv_tx_med_avx2(
                coeffs,
                dst,
                stride,
                p,
                (nr, nc),
                if DC_PRED { Some(dc_pred) } else { None },
            );
            return;
        }

        if DC_PRED {
            // SAFETY: `av1_tx_valid` verified `dst`, `stride`, `w`, `h` above.
            unsafe { av1_fill_rect_u8_avx2(dst.as_mut_ptr(), stride, w, h, dc_pred) };
        }
        av1_inv_tx_general_avx2(coeffs, scratch, dst, stride, p, (w, h, tw, nr, nc));
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn av1_inv_tx_med_avx2(
        coeffs: &[i16],
        dst: &mut [u8],
        stride: usize,
        p: Av1InvTxParams,
        (nr, nc): (usize, usize),
        dc_pred: Option<u8>,
    ) {
        let lw = usize::from(p.log2_w);
        let lh = usize::from(p.log2_h);
        if lw != 4
            && let Some(dc) = dc_pred
        {
            // SAFETY: `av1_tx_valid` verified `dst`, `stride`, `1 << lw`, `1 << lh`.
            unsafe { av1_fill_rect_u8_avx2(dst.as_mut_ptr(), stride, 1 << lw, 1 << lh, dc) };
        }
        let rs = p.row_shift;
        let z8 = _mm_setzero_si128();
        let sh4_8 = _mm_set1_epi16(2048);

        if lw == 2 && lh == 3 {
            // 4x8
            let mut rows = [z8; 8];
            for (i, slot) in rows[..nr].iter_mut().enumerate() {
                *slot = load_i16x4(&coeffs[i * 4..]);
            }
            let t = transpose_8x8_i16(rows);
            let mut v = [t[0], t[1], t[2], t[3]];
            for slot in &mut v[nc..4] {
                *slot = z8;
            }
            if p.row_kind == Av1Tx1d::Dct {
                if nc == 1 {
                    v = [_mm_mulhrs_epi16(v[0], _mm_set1_epi16(23168)); 4];
                } else {
                    av1_tx_x8::idct4(&mut v);
                }
            } else {
                av1_tx_x8::iadst4(&mut v);
            }
            if rs != 0 {
                for slot in &mut v {
                    *slot = av1_row_shift_x8(*slot, rs);
                }
            }
            let mut c = transpose_8x8_i16([v[0], v[1], v[2], v[3], z8, z8, z8, z8]);
            if p.col_kind == Av1Tx1d::Dct {
                av1_tx_x8::idct8_nz(&mut c, nr);
            } else {
                av1_tx_x8::iadst8(&mut c);
            }
            for (i, &cv) in c.iter().enumerate() {
                let mut r = _mm_mulhrs_epi16(cv, sh4_8);
                if p.flip_lr {
                    r = _mm_shufflelo_epi16::<0x1B>(r);
                }
                let yy = if p.flip_ud { 7 - i } else { i };
                let row = &mut dst[yy * stride..yy * stride + 4];
                store_i16_u8x4(row, _mm_adds_epi16(load_u8x4_i16(row), r));
            }
            return;
        }

        if lw == 3 && lh == 2 {
            // 8x4
            let mut rows = [z8; 8];
            for (i, slot) in rows[..nr].iter_mut().enumerate() {
                *slot = load_i16x8(&coeffs[i * 8..]);
            }
            let mut v = transpose_8x8_i16(rows);
            for slot in &mut v[nc..8] {
                *slot = z8;
            }
            if p.row_kind == Av1Tx1d::Dct {
                av1_tx_x8::idct8_nz(&mut v, nc);
            } else {
                av1_tx_x8::iadst8(&mut v);
            }
            if rs != 0 {
                for slot in &mut v {
                    *slot = av1_row_shift_x8(*slot, rs);
                }
            }
            let t = transpose_8x8_i16(v);
            let mut c = [t[0], t[1], t[2], t[3]];
            if p.col_kind == Av1Tx1d::Dct {
                if nr == 1 {
                    c = [_mm_mulhrs_epi16(c[0], _mm_set1_epi16(23168)); 4];
                } else {
                    av1_tx_x8::idct4(&mut c);
                }
            } else {
                av1_tx_x8::iadst4(&mut c);
            }
            for (i, &cv) in c.iter().enumerate() {
                let mut r = _mm_mulhrs_epi16(cv, sh4_8);
                if p.flip_lr {
                    r = av1_rev_i16x8(r);
                }
                let yy = if p.flip_ud { 3 - i } else { i };
                let row = &mut dst[yy * stride..yy * stride + 8];
                store_i16_u8x8(row, _mm_adds_epi16(load_u8x8_i16(row), r));
            }
            return;
        }

        if lw == 3 {
            // 8x16
            let mut c = [z8; 16];
            if nr <= 8 {
                let mut v = av1_load_strip_8x8(coeffs, 8, 0, nr, 0);
                for slot in &mut v[nc..8] {
                    *slot = z8;
                }
                if p.row_kind == Av1Tx1d::Dct {
                    av1_tx_x8::idct8_nz(&mut v, nc);
                } else {
                    av1_tx_x8::iadst8(&mut v);
                }
                if rs != 0 {
                    for slot in &mut v {
                        *slot = av1_row_shift_x8(*slot, rs);
                    }
                }
                let t = transpose_8x8_i16(v);
                c[..8].copy_from_slice(&t);
            } else {
                let z16 = _mm256_setzero_si256();
                let mut blk = [z16; 8];
                let rn_hi = nr - 8;
                for (k, slot) in blk.iter_mut().enumerate() {
                    let lo = load_i16x8(&coeffs[k * 8..]);
                    let hi = if k < rn_hi {
                        load_i16x8(&coeffs[(8 + k) * 8..])
                    } else {
                        z8
                    };
                    *slot = _mm256_set_m128i(hi, lo);
                }
                let mut v = transpose_8x8_i16_x2(blk);
                for slot in &mut v[nc..8] {
                    *slot = z16;
                }
                if p.row_kind == Av1Tx1d::Dct {
                    av1_tx_x16::idct8_nz(&mut v, nc);
                } else {
                    av1_tx_x16::iadst8(&mut v);
                }
                if rs != 0 {
                    for slot in &mut v {
                        *slot = av1_row_shift_x16(*slot, rs);
                    }
                }
                let t = transpose_8x8_i16_x2(v);
                for k in 0..8 {
                    c[k] = _mm256_castsi256_si128(t[k]);
                    c[8 + k] = _mm256_extracti128_si256::<1>(t[k]);
                }
            }
            if p.col_kind == Av1Tx1d::Dct {
                av1_tx_x8::idct16_nz(&mut c, nr);
            } else {
                av1_tx_x8::inv_da(&mut c, Av1Tx1d::Adst, 4, nr);
            }
            for (i, &cv) in c.iter().enumerate() {
                let mut r = _mm_mulhrs_epi16(cv, sh4_8);
                if p.flip_lr {
                    r = av1_rev_i16x8(r);
                }
                let yy = if p.flip_ud { 15 - i } else { i };
                let row = &mut dst[yy * stride..yy * stride + 8];
                store_i16_u8x8(row, _mm_adds_epi16(load_u8x8_i16(row), r));
            }
            return;
        }

        // 16x{4, 8, 16}: keep all 16-wide rows directly in `__m256i` (no 16B->32B STLF stall).
        let z16 = _mm256_setzero_si256();
        let mut c = [z16; 16];
        if nr <= 8 {
            let mut v = [z8; 16];
            if nc <= 8 {
                let t0 = av1_load_strip_8x8(coeffs, 16, 0, nr, 0);
                v[..nc].copy_from_slice(&t0[..nc]);
            } else {
                let mut blk = [z16; 8];
                for (k, slot) in blk[..nr].iter_mut().enumerate() {
                    let s16 = &coeffs[k * 16..k * 16 + 16];
                    // SAFETY: `s16` has 16 `i16` elements (32 bytes); unaligned load is valid.
                    *slot = unsafe { _mm256_loadu_si256(s16.as_ptr().cast()) };
                }
                let t = transpose_8x8_i16_x2(blk);
                for k in 0..8 {
                    v[k] = _mm256_castsi256_si128(t[k]);
                }
                for k in 0..(nc - 8) {
                    v[8 + k] = _mm256_extracti128_si256::<1>(t[k]);
                }
            }
            if p.row_kind == Av1Tx1d::Dct {
                av1_tx_x8::idct16_nz(&mut v, nc);
            } else {
                av1_tx_x8::inv_da(&mut v, Av1Tx1d::Adst, 4, nc);
            }
            let mut pair: [__m256i; 8] = core::array::from_fn(|k| _mm256_set_m128i(v[8 + k], v[k]));
            if rs != 0 {
                for slot in &mut pair {
                    *slot = av1_row_shift_x16(*slot, rs);
                }
            }
            let t = transpose_8x8_i16_x2(pair);
            c[..8].copy_from_slice(&t);
        } else {
            let rn_hi = nr - 8;
            let mut v = [z16; 16];
            let mut b0 = [z16; 8];
            for (k, slot) in b0.iter_mut().enumerate() {
                let lo = load_i16x8(&coeffs[k * 16..]);
                let hi = if k < rn_hi {
                    load_i16x8(&coeffs[(8 + k) * 16..])
                } else {
                    z8
                };
                *slot = _mm256_set_m128i(hi, lo);
            }
            let t0 = transpose_8x8_i16_x2(b0);
            let cn0 = nc.min(8);
            v[..cn0].copy_from_slice(&t0[..cn0]);
            if nc > 8 {
                let mut b1 = [z16; 8];
                for (k, slot) in b1.iter_mut().enumerate() {
                    let lo = load_i16x8(&coeffs[k * 16 + 8..]);
                    let hi = if k < rn_hi {
                        load_i16x8(&coeffs[(8 + k) * 16 + 8..])
                    } else {
                        z8
                    };
                    *slot = _mm256_set_m128i(hi, lo);
                }
                let t1 = transpose_8x8_i16_x2(b1);
                let cn1 = nc - 8;
                v[8..8 + cn1].copy_from_slice(&t1[..cn1]);
            }
            if p.row_kind == Av1Tx1d::Dct {
                av1_tx_x16::idct16_nz(&mut v, nc);
            } else {
                av1_tx_x16::inv_da(&mut v, Av1Tx1d::Adst, 4, nc);
            }
            if rs != 0 {
                for slot in &mut v {
                    *slot = av1_row_shift_x16(*slot, rs);
                }
            }
            let o0 = transpose_8x8_i16_x2([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
            let o1 = transpose_8x8_i16_x2([v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]]);
            for k in 0..8 {
                c[k] = _mm256_permute2x128_si256::<0x20>(o0[k], o1[k]);
                c[8 + k] = _mm256_permute2x128_si256::<0x31>(o0[k], o1[k]);
            }
        }
        let h = 1usize << lh;
        if lh == 4 && p.col_kind == Av1Tx1d::Dct {
            av1_tx_x16::idct16_nz(&mut c, nr);
        } else {
            av1_tx_x16::inv_da(&mut c[..h], p.col_kind, lh, nr);
        }
        let sh4 = _mm256_set1_epi16(2048);
        if let Some(dc) = dc_pred {
            let dcv = _mm256_set1_epi16(i16::from(dc));
            let z16 = _mm256_setzero_si256();
            // SAFETY: `av1_tx_valid` verified `(h - 1) * stride + 16 <= dst.len()`.
            unsafe {
                let dp = dst.as_mut_ptr();
                for (i, &cv) in c[..h].iter().enumerate() {
                    let mut r = _mm256_mulhrs_epi16(cv, sh4);
                    if p.flip_lr {
                        r = av1_rev_i16x16(r);
                    }
                    let yy = if p.flip_ud { h - 1 - i } else { i };
                    let s = _mm256_adds_epi16(dcv, r);
                    let pk = _mm256_packus_epi16(s, z16);
                    let out = _mm_unpacklo_epi64(
                        _mm256_castsi256_si128(pk),
                        _mm256_extracti128_si256::<1>(pk),
                    );
                    _mm_storeu_si128(dp.add(yy * stride).cast(), out);
                }
            }
        } else {
            for (i, &cv) in c[..h].iter().enumerate() {
                let mut r = _mm256_mulhrs_epi16(cv, sh4);
                if p.flip_lr {
                    r = av1_rev_i16x16(r);
                }
                let yy = if p.flip_ud { h - 1 - i } else { i };
                av1_add_res_u8x16(&mut dst[yy * stride..], r);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn av1_inv_tx_general_avx2(
        coeffs: &[i16],
        scratch: &mut [i16; 4096],
        dst: &mut [u8],
        stride: usize,
        p: Av1InvTxParams,
        dims: (usize, usize, usize, usize, usize),
    ) {
        let (w, h, tw, nr, nc) = dims;
        let lw = usize::from(p.log2_w);
        let lh = usize::from(p.log2_h);
        let rs = p.row_shift;

        // General row pass -> row-major `scratch[0..nr * w]`.
        if p.row_kind == Av1Tx1d::Idtx {
            let rsu = u32::from(rs);
            for i in 0..nr {
                let src = &coeffs[i * tw..i * tw + nc];
                let out = &mut scratch[i * w..(i + 1) * w];
                for (d, &s) in out[..nc].iter_mut().zip(src) {
                    let v = scalar::av1_iidtx_elem(i32::from(s), lw);
                    let rv = if rsu == 0 {
                        v
                    } else {
                        (v + (1 << (rsu - 1))) >> rsu
                    };
                    *d = rv.clamp(-32768, 32767) as i16;
                }
                out[nc..w].fill(0);
            }
        } else if nr == 1 {
            let mut line = [0i32; 64];
            for (d, &s) in line[..nc].iter_mut().zip(&coeffs[..nc]) {
                *d = i32::from(s);
            }
            scalar::av1_inv_1d_i16(&mut line[..w], p.row_kind, lw, nc);
            let rsu = u32::from(rs);
            for (d, &v) in scratch[..w].iter_mut().zip(&line[..w]) {
                let rv = if rsu == 0 {
                    v
                } else {
                    (v + (1 << (rsu - 1))) >> rsu
                };
                *d = rv.clamp(-32768, 32767) as i16;
            }
        } else {
            let mut r0 = 0usize;
            while r0 + 8 < nr {
                let rn = (nr - r0).min(16);
                let rn_hi = rn - 8;
                let z = _mm256_setzero_si256();
                let mut v = [z; 64];
                let mut c0 = 0usize;
                while c0 < nc {
                    let lo = av1_load_strip_8x8(coeffs, tw, r0, 8, c0);
                    let hi = av1_load_strip_8x8(coeffs, tw, r0 + 8, rn_hi, c0);
                    let cn = (nc - c0).min(8);
                    for k in 0..cn {
                        v[c0 + k] = _mm256_set_m128i(hi[k], lo[k]);
                    }
                    c0 += 8;
                }
                av1_tx_x16::inv_da(&mut v[..w], p.row_kind, lw, nc);
                if rs != 0 {
                    for slot in &mut v[..w] {
                        *slot = av1_row_shift_x16(*slot, rs);
                    }
                }
                if w == 4 {
                    let z8 = _mm_setzero_si128();
                    let lo = transpose_8x8_i16([
                        _mm256_castsi256_si128(v[0]),
                        _mm256_castsi256_si128(v[1]),
                        _mm256_castsi256_si128(v[2]),
                        _mm256_castsi256_si128(v[3]),
                        z8,
                        z8,
                        z8,
                        z8,
                    ]);
                    let hi = transpose_8x8_i16([
                        _mm256_extracti128_si256::<1>(v[0]),
                        _mm256_extracti128_si256::<1>(v[1]),
                        _mm256_extracti128_si256::<1>(v[2]),
                        _mm256_extracti128_si256::<1>(v[3]),
                        z8,
                        z8,
                        z8,
                        z8,
                    ]);
                    for (k, &rv) in lo.iter().enumerate() {
                        store_i16x4(&mut scratch[(r0 + k) * 4..], rv);
                    }
                    for (k, &rv) in hi[..rn_hi].iter().enumerate() {
                        store_i16x4(&mut scratch[(r0 + 8 + k) * 4..], rv);
                    }
                } else if w >= 16 {
                    for c0 in (0..w).step_by(16) {
                        let t0 = transpose_8x8_i16_x2(core::array::from_fn(|k| v[c0 + k]));
                        let t1 = transpose_8x8_i16_x2(core::array::from_fn(|k| v[c0 + 8 + k]));
                        for k in 0..8 {
                            let s16 = &mut scratch[(r0 + k) * w + c0..(r0 + k) * w + c0 + 16];
                            let row = _mm256_permute2x128_si256::<0x20>(t0[k], t1[k]);
                            // SAFETY: `s16` has 16 `i16` elements (32 bytes); unaligned store.
                            unsafe { _mm256_storeu_si256(s16.as_mut_ptr().cast(), row) };
                        }
                        for k in 0..rn_hi {
                            let s16 =
                                &mut scratch[(r0 + 8 + k) * w + c0..(r0 + 8 + k) * w + c0 + 16];
                            let row = _mm256_permute2x128_si256::<0x31>(t0[k], t1[k]);
                            // SAFETY: `s16` has 16 `i16` elements (32 bytes); unaligned store.
                            unsafe { _mm256_storeu_si256(s16.as_mut_ptr().cast(), row) };
                        }
                    }
                } else {
                    let t = transpose_8x8_i16_x2(core::array::from_fn(|k| v[k]));
                    for (k, &rv) in t.iter().enumerate() {
                        store_i16x8(&mut scratch[(r0 + k) * w..], _mm256_castsi256_si128(rv));
                    }
                    for (k, &rv) in t[..rn_hi].iter().enumerate() {
                        store_i16x8(
                            &mut scratch[(r0 + 8 + k) * w..],
                            _mm256_extracti128_si256::<1>(rv),
                        );
                    }
                }
                r0 += rn;
            }
            if r0 < nr {
                let rn = nr - r0;
                let z = _mm_setzero_si128();
                let run_x8 = |v: &mut [__m128i], scratch: &mut [i16; 4096]| {
                    let mut c0 = 0usize;
                    while c0 < nc {
                        let t = av1_load_strip_8x8(coeffs, tw, r0, rn, c0);
                        let cn = (nc - c0).min(8);
                        v[c0..c0 + cn].copy_from_slice(&t[..cn]);
                        c0 += 8;
                    }
                    av1_tx_x8::inv_da(&mut v[..w], p.row_kind, lw, nc);
                    if rs != 0 {
                        for slot in &mut v[..w] {
                            *slot = av1_row_shift_x8(*slot, rs);
                        }
                    }
                    if w == 4 {
                        let t = transpose_8x8_i16([v[0], v[1], v[2], v[3], z, z, z, z]);
                        for (k, &rv) in t[..rn].iter().enumerate() {
                            store_i16x4(&mut scratch[(r0 + k) * 4..], rv);
                        }
                    } else if w >= 16 {
                        for c0 in (0..w).step_by(16) {
                            let pair = core::array::from_fn(|k| {
                                _mm256_set_m128i(v[c0 + 8 + k], v[c0 + k])
                            });
                            let t = transpose_8x8_i16_x2(pair);
                            for (k, &rv) in t[..rn].iter().enumerate() {
                                let s16 = &mut scratch[(r0 + k) * w + c0..(r0 + k) * w + c0 + 16];
                                // SAFETY: `s16` has 16 `i16` elements (32 bytes); unaligned store.
                                unsafe { _mm256_storeu_si256(s16.as_mut_ptr().cast(), rv) };
                            }
                        }
                    } else {
                        let t = transpose_8x8_i16(core::array::from_fn(|k| v[k]));
                        for (k, &rv) in t[..rn].iter().enumerate() {
                            store_i16x8(&mut scratch[(r0 + k) * w..], rv);
                        }
                    }
                };
                if w <= 16 {
                    let mut v = [z; 16];
                    run_x8(&mut v, scratch);
                } else {
                    let mut v = [z; 64];
                    run_x8(&mut v, scratch);
                }
            }
        }

        // General column pass directly from row-major `scratch[0..nr * w]` -> `dst`.
        if p.col_kind == Av1Tx1d::Idtx {
            for i in 0..nr {
                let yy = if p.flip_ud { h - i - 1 } else { i };
                let src = &scratch[i * w..(i + 1) * w];
                let row = &mut dst[yy * stride..yy * stride + w];
                for (j, &s) in src.iter().enumerate() {
                    let r = (scalar::av1_iidtx_elem(i32::from(s), lh) + 8) >> 4;
                    let xx = if p.flip_lr { w - j - 1 } else { j };
                    row[xx] = (i32::from(row[xx]) + r).clamp(0, 255) as u8;
                }
            }
            return;
        }

        if w >= 16 {
            let z = _mm256_setzero_si256();
            let sh4 = _mm256_set1_epi16(2048);
            if nr == 1 && p.col_kind == Av1Tx1d::Dct {
                for j0 in (0..w).step_by(16) {
                    let xx = if p.flip_lr { w - j0 - 16 } else { j0 };
                    let s16 = &scratch[j0..j0 + 16];
                    // SAFETY: `s16` has 16 `i16` elements (32 bytes); unaligned load is valid.
                    let c0 = unsafe { _mm256_loadu_si256(s16.as_ptr().cast()) };
                    let mut r =
                        _mm256_mulhrs_epi16(_mm256_mulhrs_epi16(c0, _mm256_set1_epi16(23168)), sh4);
                    if p.flip_lr {
                        r = av1_rev_i16x16(r);
                    }
                    for i in 0..h {
                        av1_add_res_u8x16(&mut dst[i * stride + xx..], r);
                    }
                }
                return;
            }
            if h <= 16 {
                let mut v = [z; 16];
                for j0 in (0..w).step_by(16) {
                    let xx = if p.flip_lr { w - j0 - 16 } else { j0 };
                    for (i, slot) in v[..nr].iter_mut().enumerate() {
                        let s16 = &scratch[i * w + j0..i * w + j0 + 16];
                        // SAFETY: `s16` has 16 `i16` elements (32 bytes); unaligned load is valid.
                        *slot = unsafe { _mm256_loadu_si256(s16.as_ptr().cast()) };
                    }
                    if p.col_kind == Av1Tx1d::Adst || lh <= 3 {
                        for slot in &mut v[nr..h] {
                            *slot = z;
                        }
                    }
                    av1_tx_x16::inv_da(&mut v[..h], p.col_kind, lh, nr);
                    for (i, &cv) in v[..h].iter().enumerate() {
                        let mut r = _mm256_mulhrs_epi16(cv, sh4);
                        if p.flip_lr {
                            r = av1_rev_i16x16(r);
                        }
                        let yy = if p.flip_ud { h - i - 1 } else { i };
                        av1_add_res_u8x16(&mut dst[yy * stride + xx..], r);
                    }
                }
                return;
            }
            macro_rules! cols_x16 {
                ($cap:expr) => {{
                    let mut v = [z; $cap];
                    for j0 in (0..w).step_by(16) {
                        let xx = if p.flip_lr { w - j0 - 16 } else { j0 };
                        for (i, slot) in v[..nr].iter_mut().enumerate() {
                            let s16 = &scratch[i * w + j0..i * w + j0 + 16];
                            // SAFETY: `s16` has 16 `i16` elements (32 bytes); unaligned load is valid.
                            *slot = unsafe { _mm256_loadu_si256(s16.as_ptr().cast()) };
                        }
                        av1_tx_x16::inv_da(&mut v[..h], p.col_kind, lh, nr);
                        for (i, &cv) in v[..h].iter().enumerate() {
                            let mut r = _mm256_mulhrs_epi16(cv, sh4);
                            if p.flip_lr {
                                r = av1_rev_i16x16(r);
                            }
                            let yy = if p.flip_ud { h - i - 1 } else { i };
                            av1_add_res_u8x16(&mut dst[yy * stride + xx..], r);
                        }
                    }
                }};
            }
            if h <= 32 {
                cols_x16!(32);
            } else {
                cols_x16!(64);
            }
        } else {
            let z = _mm_setzero_si128();
            let sh4 = _mm_set1_epi16(2048);
            macro_rules! cols_x8 {
                ($cap:expr) => {{
                    let mut v = [z; $cap];
                    if w == 8 {
                        for (i, slot) in v[..nr].iter_mut().enumerate() {
                            *slot = load_i16x8(&scratch[i * 8..]);
                        }
                        av1_tx_x8::inv_da(&mut v[..h], p.col_kind, lh, nr);
                        for (i, &cv) in v[..h].iter().enumerate() {
                            let mut r = _mm_mulhrs_epi16(cv, sh4);
                            if p.flip_lr {
                                r = av1_rev_i16x8(r);
                            }
                            let yy = if p.flip_ud { h - i - 1 } else { i };
                            let row = &mut dst[yy * stride..yy * stride + 8];
                            store_i16_u8x8(row, _mm_adds_epi16(load_u8x8_i16(row), r));
                        }
                    } else {
                        for (i, slot) in v[..nr].iter_mut().enumerate() {
                            *slot = load_i16x4(&scratch[i * 4..]);
                        }
                        av1_tx_x8::inv_da(&mut v[..h], p.col_kind, lh, nr);
                        for (i, &cv) in v[..h].iter().enumerate() {
                            let mut r = _mm_mulhrs_epi16(cv, sh4);
                            if p.flip_lr {
                                r = _mm_shufflelo_epi16::<0x1B>(r);
                            }
                            let yy = if p.flip_ud { h - i - 1 } else { i };
                            let row = &mut dst[yy * stride..yy * stride + 4];
                            store_i16_u8x4(row, _mm_adds_epi16(load_u8x4_i16(row), r));
                        }
                    }
                }};
            }
            if h <= 16 {
                cols_x8!(16);
            } else {
                cols_x8!(64);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_yuv_to_i32x8<const BOUNDED: bool>(v: __m256, s255: __m256, half: __m256) -> __m256i {
        // For `v in [0.0, 1.0]`, `v * 255.0` matches `v.clamp(0.0, 1.0) * 255.0` identically.
        // `_CMP_GE_OQ` maps `NaN`, `-inf`, and `s < 0.5` (including `0.5 - 1 ULP`) to `0.0`.
        // When `BOUNDED`, `|s| < 1e7 < i32::MAX`, so `packssdw` + `packuswb` saturate `>= 255`
        // without `min_ps`.
        let s = _mm256_mul_ps(v, s255);
        let ge = _mm256_cmp_ps::<_CMP_GE_OQ>(s, half);
        if BOUNDED {
            let iv = _mm256_cvttps_epi32(_mm256_add_ps(s, half));
            _mm256_and_si256(iv, _mm256_castps_si256(ge))
        } else {
            let s_cl = _mm256_min_ps(_mm256_and_ps(s, ge), s255);
            _mm256_cvttps_epi32(_mm256_add_ps(s_cl, half))
        }
    }

    /// Pack 8 `(r, g, b)` `i32` lanes into two 12-byte RGB4 halves (one `vpshufb`,
    /// zero cross-lane `vpermq`).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pack_rgb8_i32x8(r: __m256i, g: __m256i, b: __m256i, shuf: __m256i) -> (__m128i, __m128i) {
        let rg16 = _mm256_packs_epi32(r, g);
        let b16 = _mm256_packs_epi32(b, b);
        let rgb8 = _mm256_packus_epi16(rg16, b16);
        let p = _mm256_shuffle_epi8(rgb8, shuf);
        (_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p))
    }

    /// Bit-exact 16-wide `i16`/Q23 AVX2 fast path for full-range BT.601 (`kr=0.299, kb=0.114`)
    /// 4:4:4 YUV8 -> RGB8. Exhaustively verified across all `256^3` triples against
    /// `scalar::av1_yuv8_to_rgb_row`: `R` has 0 diffs via `vpmulhrsw(13173)`, `B` differs only
    /// at `u == 3` (`d == -125`), and `G` uses Q23 `(madd(-11277,-23401)+16384)<<8 + madd(88,46)`
    /// which differs only at `(u, v) == (78, 178)` (covered by the symmetric superset guard
    /// `min(u, v) == 78 && max(u, v) == 178`, 2/65536 = 0.003% hit rate).
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn av1_yuv8_bt601_pc_444_avx2(
        y: &[u8],
        u: &[u8],
        v: &[u8],
        out: &mut [[u8; 3]],
        p: &Av1Yuv8Params,
    ) {
        let n = out.len().min(y.len()).min(u.len()).min(v.len());
        let c128_16 = _mm256_set1_epi16(128);
        let c_r = _mm256_set1_epi16(13173);
        let c_b = _mm256_set1_epi16(25297);
        let c_g_hi = _mm256_set1_epi32(pack_i16_pair(-11277, -23401));
        let c_g_lo = _mm256_set1_epi32(pack_i16_pair(88, 46));
        let c_half = _mm256_set1_epi32(16384);
        let c_u3 = _mm_set1_epi8(3);
        let c_78 = _mm_set1_epi8(78);
        let c_178 = _mm_set1_epi8(178u8 as i8);
        let sh_rgb = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, -1, -1, -1, -1,
        ));
        let mut i = 0usize;
        while i + 18 <= n {
            // SAFETY: `i + 18 <= n`, so `out[i..i+18]` is `54 >= 36 + 16 = 52` bytes;
            // the 4 overlapping 16B stores at `+0, +12, +24, +36` write `out[i..i+16]`
            // and 4 scratch bytes inside `out[i+16..i+18]` overwritten by the next step.
            let any_bad = unsafe {
                let yb = _mm_loadu_si128(y.as_ptr().add(i).cast());
                let ub = _mm_loadu_si128(u.as_ptr().add(i).cast());
                let vb = _mm_loadu_si128(v.as_ptr().add(i).cast());
                let y16 = _mm256_cvtepu8_epi16(yb);
                let du = _mm256_sub_epi16(_mm256_cvtepu8_epi16(ub), c128_16);
                let dv = _mm256_sub_epi16(_mm256_cvtepu8_epi16(vb), c128_16);
                let r16 = _mm256_add_epi16(y16, _mm256_add_epi16(dv, _mm256_mulhrs_epi16(dv, c_r)));
                let b16 = _mm256_add_epi16(y16, _mm256_add_epi16(du, _mm256_mulhrs_epi16(du, c_b)));
                let uv_lo = _mm256_unpacklo_epi16(du, dv);
                let uv_hi = _mm256_unpackhi_epi16(du, dv);
                let gl = _mm256_add_epi32(
                    _mm256_slli_epi32::<8>(_mm256_add_epi32(
                        _mm256_madd_epi16(uv_lo, c_g_hi),
                        c_half,
                    )),
                    _mm256_madd_epi16(uv_lo, c_g_lo),
                );
                let gh = _mm256_add_epi32(
                    _mm256_slli_epi32::<8>(_mm256_add_epi32(
                        _mm256_madd_epi16(uv_hi, c_g_hi),
                        c_half,
                    )),
                    _mm256_madd_epi16(uv_hi, c_g_lo),
                );
                let go =
                    _mm256_packs_epi32(_mm256_srai_epi32::<23>(gl), _mm256_srai_epi32::<23>(gh));
                let g16 = _mm256_add_epi16(y16, go);
                let rg8 = _mm256_packus_epi16(r16, g16);
                let bb8 = _mm256_packus_epi16(b16, b16);
                let q02 = _mm256_shuffle_epi8(
                    _mm256_unpacklo_epi64(_mm256_shuffle_epi32::<0x88>(rg8), bb8),
                    sh_rgb,
                );
                let q13 = _mm256_shuffle_epi8(
                    _mm256_unpacklo_epi64(
                        _mm256_shuffle_epi32::<0xDD>(rg8),
                        _mm256_srli_si256::<4>(bb8),
                    ),
                    sh_rgb,
                );
                let dp = out.as_mut_ptr().add(i).cast::<u8>();
                _mm_storeu_si128(dp.cast(), _mm256_castsi256_si128(q02));
                _mm_storeu_si128(dp.add(12).cast(), _mm256_castsi256_si128(q13));
                _mm_storeu_si128(dp.add(24).cast(), _mm256_extracti128_si256::<1>(q02));
                _mm_storeu_si128(dp.add(36).cast(), _mm256_extracti128_si256::<1>(q13));
                let gbad = _mm_and_si128(
                    _mm_cmpeq_epi8(_mm_min_epu8(ub, vb), c_78),
                    _mm_cmpeq_epi8(_mm_max_epu8(ub, vb), c_178),
                );
                let bad = _mm_or_si128(_mm_cmpeq_epi8(ub, c_u3), gbad);
                _mm_testz_si128(bad, bad) == 0
            };
            if any_bad {
                scalar::av1_yuv8_to_rgb_row(
                    &y[i..i + 16],
                    &u[i..i + 16],
                    &v[i..i + 16],
                    &mut out[i..i + 16],
                    false,
                    p,
                );
            }
            i += 16;
        }
        if i < n {
            scalar::av1_yuv8_to_rgb_row(&y[i..n], &u[i..n], &v[i..n], &mut out[i..n], false, p);
        }
    }

    /// AVX2 (non-FMA, bit-exact) implementation of [`crate::av1_yuv8_to_rgb_row`].
    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_yuv8_to_rgb_row_avx2(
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
        if n < 8 {
            scalar::av1_yuv8_to_rgb_row(&y[..n], u, v, &mut out[..n], sx1, p);
            return;
        }
        if !sx1 && n >= 16 {
            const KR: f32 = 0.299;
            const KB: f32 = 0.114;
            const KG: f32 = 1.0 - KR - KB;
            const INV: f32 = 1.0 / 255.0;
            const K_RCR: f32 = 2.0 * (1.0 - KR);
            const K_BCB: f32 = 2.0 * (1.0 - KB);
            const K_GCB: f32 = 2.0 * KB * (1.0 - KB) / KG;
            const K_GCR: f32 = 2.0 * KR * (1.0 - KR) / KG;
            if p.y_off == 0.0
                && p.c_mid == 128.0
                && p.y_scale.to_bits() == INV.to_bits()
                && p.c_scale.to_bits() == INV.to_bits()
                && p.k_rcr.to_bits() == K_RCR.to_bits()
                && p.k_bcb.to_bits() == K_BCB.to_bits()
                && p.k_gcb.to_bits() == K_GCB.to_bits()
                && p.k_gcr.to_bits() == K_GCR.to_bits()
            {
                av1_yuv8_bt601_pc_444_avx2(&y[..n], &u[..n], &v[..n], &mut out[..n], p);
                return;
            }
        }
        let bounded = p.y_off.abs() <= 256.0
            && p.c_mid.abs() <= 256.0
            && p.y_scale.abs() <= 1.0
            && p.c_scale.abs() <= 1.0
            && p.k_rcr.abs() <= 4.0
            && p.k_bcb.abs() <= 4.0
            && p.k_gcb.abs() <= 4.0
            && p.k_gcr.abs() <= 4.0;
        let y_off = _mm256_set1_ps(p.y_off);
        let y_scale = _mm256_set1_ps(p.y_scale);
        let c_mid = _mm256_set1_ps(p.c_mid);
        let c_scale = _mm256_set1_ps(p.c_scale);
        let k_rcr = _mm256_set1_ps(p.k_rcr);
        let k_bcb = _mm256_set1_ps(p.k_bcb);
        let k_gcb = _mm256_set1_ps(p.k_gcb);
        let k_gcr = _mm256_set1_ps(p.k_gcr);
        let s255 = _mm256_set1_ps(255.0);
        let half = _mm256_set1_ps(0.5);
        let shuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, -1, -1, -1, -1,
        ));

        macro_rules! conv8 {
            ($yb:expr, $ub:expr, $vb:expr, $bnd:expr) => {{
                let yf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32($yb));
                let uf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32($ub));
                let vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32($vb));
                let yn = _mm256_mul_ps(_mm256_sub_ps(yf, y_off), y_scale);
                let cb = _mm256_mul_ps(_mm256_sub_ps(uf, c_mid), c_scale);
                let cr = _mm256_mul_ps(_mm256_sub_ps(vf, c_mid), c_scale);
                let r = _mm256_add_ps(yn, _mm256_mul_ps(k_rcr, cr));
                let g = _mm256_sub_ps(
                    _mm256_sub_ps(yn, _mm256_mul_ps(k_gcb, cb)),
                    _mm256_mul_ps(k_gcr, cr),
                );
                let b = _mm256_add_ps(yn, _mm256_mul_ps(k_bcb, cb));
                pack_rgb8_i32x8(
                    av1_yuv_to_i32x8::<$bnd>(r, s255, half),
                    av1_yuv_to_i32x8::<$bnd>(g, s255, half),
                    av1_yuv_to_i32x8::<$bnd>(b, s255, half),
                    shuf,
                )
            }};
        }

        macro_rules! store24_exact {
            ($dp:expr, $lo:expr, $hi:expr) => {{
                _mm_storeu_si128($dp.cast(), $lo);
                _mm_storel_epi64($dp.add(12).cast(), $hi);
                core::ptr::write_unaligned($dp.add(20).cast::<i32>(), _mm_extract_epi32::<2>($hi));
            }};
        }

        let mut i = 0usize;
        if sx1 {
            // SAFETY: `n <= min(y.len(), out.len(), 2 * min(u.len(), v.len()))`. For `i + 8 <= n`,
            // `y[i..i+8]`, `u[i/2..i/2+4]`, `v[i/2..i/2+4]`, and `out[i..i+8]` (24 bytes) are in
            // bounds; when `i + 16 <= n`, `i * 3 + 28 < n * 3` and bytes `24..28` are overwritten
            // by the next iteration. All accesses are unaligned with no slice reborrow.
            unsafe {
                let yp = y.as_ptr();
                let up = u.as_ptr();
                let vp = v.as_ptr();
                let op = out.as_mut_ptr().cast::<u8>();
                while i + 16 <= n {
                    let ci = i >> 1;
                    let yv = _mm_loadl_epi64(yp.add(i).cast());
                    let u4 = _mm_cvtsi32_si128(core::ptr::read_unaligned(up.add(ci).cast::<i32>()));
                    let v4 = _mm_cvtsi32_si128(core::ptr::read_unaligned(vp.add(ci).cast::<i32>()));
                    let (lo, hi) = conv8!(
                        yv,
                        _mm_unpacklo_epi8(u4, u4),
                        _mm_unpacklo_epi8(v4, v4),
                        false
                    );
                    let dp = op.add(i * 3);
                    _mm_storeu_si128(dp.cast(), lo);
                    _mm_storeu_si128(dp.add(12).cast(), hi);
                    i += 8;
                }
                if i + 8 <= n {
                    let ci = i >> 1;
                    let yv = _mm_loadl_epi64(yp.add(i).cast());
                    let u4 = _mm_cvtsi32_si128(core::ptr::read_unaligned(up.add(ci).cast::<i32>()));
                    let v4 = _mm_cvtsi32_si128(core::ptr::read_unaligned(vp.add(ci).cast::<i32>()));
                    let (lo, hi) = conv8!(
                        yv,
                        _mm_unpacklo_epi8(u4, u4),
                        _mm_unpacklo_epi8(v4, v4),
                        false
                    );
                    store24_exact!(op.add(i * 3), lo, hi);
                    i += 8;
                }
            }
        } else {
            macro_rules! run_444 {
                ($bnd:expr) => {{
                    // SAFETY: `n >= 8` and `n <= min(y.len(), u.len(), v.len(), out.len())`.
                    // While `idx + 16 <= n`, `idx * 3 + 28 < n * 3` and the trailing 4 bytes
                    // are overwritten by the next `idx + 8` write; the final 1–2 exact 24-byte
                    // stores cover `idx..n` without crossing `n * 3`.
                    unsafe {
                        let yp = y.as_ptr();
                        let up = u.as_ptr();
                        let vp = v.as_ptr();
                        let op = out.as_mut_ptr().cast::<u8>();
                        let mut idx = 0usize;
                        while idx + 16 <= n {
                            let (lo, hi) = conv8!(
                                _mm_loadl_epi64(yp.add(idx).cast()),
                                _mm_loadl_epi64(up.add(idx).cast()),
                                _mm_loadl_epi64(vp.add(idx).cast()),
                                $bnd
                            );
                            let dp = op.add(idx * 3);
                            _mm_storeu_si128(dp.cast(), lo);
                            _mm_storeu_si128(dp.add(12).cast(), hi);
                            idx += 8;
                        }
                        if idx + 8 < n {
                            let (lo, hi) = conv8!(
                                _mm_loadl_epi64(yp.add(idx).cast()),
                                _mm_loadl_epi64(up.add(idx).cast()),
                                _mm_loadl_epi64(vp.add(idx).cast()),
                                $bnd
                            );
                            store24_exact!(op.add(idx * 3), lo, hi);
                        }
                        let last = n - 8;
                        let (lo, hi) = conv8!(
                            _mm_loadl_epi64(yp.add(last).cast()),
                            _mm_loadl_epi64(up.add(last).cast()),
                            _mm_loadl_epi64(vp.add(last).cast()),
                            $bnd
                        );
                        store24_exact!(op.add(last * 3), lo, hi);
                    }
                }};
            }
            if bounded {
                run_444!(true);
            } else {
                run_444!(false);
            }
            return;
        }
        if i < n {
            let ci = if sx1 { i >> 1 } else { i };
            scalar::av1_yuv8_to_rgb_row(&y[i..n], &u[ci..], &v[ci..], &mut out[i..n], sx1, p);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_narrow_x8(
        p1: __m128i,
        p0: __m128i,
        q0: __m128i,
        q1: __m128i,
        mask: __m128i,
        thresh: u8,
    ) -> [__m128i; 4] {
        let lo = _mm_set1_epi16(-128);
        let hi = _mm_set1_epi16(127);
        let clamp_s8 = |x: __m128i| _mm_min_epi16(_mm_max_epi16(x, lo), hi);
        let thr = _mm_set1_epi16(i16::from(thresh));
        let d_p10 = _mm_abs_epi16(_mm_sub_epi16(p1, p0));
        let d_q10 = _mm_abs_epi16(_mm_sub_epi16(q1, q0));
        let hev = _mm_cmpgt_epi16(_mm_max_epi16(d_p10, d_q10), thr);
        let f0 = _mm_and_si128(hev, clamp_s8(_mm_sub_epi16(p1, q1)));
        let q0_p0 = _mm_sub_epi16(q0, p0);
        let f = clamp_s8(_mm_add_epi16(
            f0,
            _mm_add_epi16(_mm_slli_epi16::<1>(q0_p0), q0_p0),
        ));
        let f1 = _mm_and_si128(
            mask,
            _mm_srai_epi16::<3>(clamp_s8(_mm_add_epi16(f, _mm_set1_epi16(4)))),
        );
        let f2 = _mm_and_si128(
            mask,
            _mm_srai_epi16::<3>(clamp_s8(_mm_add_epi16(f, _mm_set1_epi16(3)))),
        );
        let fh = _mm_andnot_si128(
            hev,
            _mm_srai_epi16::<1>(_mm_add_epi16(f1, _mm_set1_epi16(1))),
        );
        [
            _mm_add_epi16(p1, fh),
            _mm_add_epi16(p0, f2),
            _mm_sub_epi16(q0, f1),
            _mm_sub_epi16(q1, fh),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_mask4_x8(
        p1: __m128i,
        p0: __m128i,
        q0: __m128i,
        q1: __m128i,
        limit: __m128i,
        blimit: __m128i,
        lane_mask: __m128i,
    ) -> __m128i {
        let d_p10 = _mm_abs_epi16(_mm_sub_epi16(p1, p0));
        let d_q10 = _mm_abs_epi16(_mm_sub_epi16(q1, q0));
        let d_pq0 = _mm_abs_epi16(_mm_sub_epi16(p0, q0));
        let d_pq1 = _mm_abs_epi16(_mm_sub_epi16(p1, q1));
        let bnd = _mm_add_epi16(_mm_slli_epi16::<1>(d_pq0), _mm_srli_epi16::<1>(d_pq1));
        let fail = _mm_or_si128(
            _mm_cmpgt_epi16(_mm_max_epi16(d_p10, d_q10), limit),
            _mm_cmpgt_epi16(bnd, blimit),
        );
        _mm_andnot_si128(fail, lane_mask)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_wide6_x8(s: [__m128i; 6], narrow: [__m128i; 4], flat1: __m128i) -> [__m128i; 4] {
        let [p2, p1, p0, q0, q1, q2] = s;
        let c4 = _mm_set1_epi16(4);
        let p2_2 = _mm_slli_epi16::<1>(p2);
        let p1_2 = _mm_slli_epi16::<1>(p1);
        let p0_2 = _mm_slli_epi16::<1>(p0);
        let q0_2 = _mm_slli_epi16::<1>(q0);
        let q1_2 = _mm_slli_epi16::<1>(q1);
        let q2_2 = _mm_slli_epi16::<1>(q2);
        let o0 = _mm_srai_epi16::<3>(_mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(p2_2, p2), _mm_add_epi16(p1_2, p0_2)),
            _mm_add_epi16(q0, c4),
        ));
        let o1 = _mm_srai_epi16::<3>(_mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(p2, p1_2), _mm_add_epi16(p0_2, q0_2)),
            _mm_add_epi16(q1, c4),
        ));
        let o2 = _mm_srai_epi16::<3>(_mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(p1, p0_2), _mm_add_epi16(q0_2, q1_2)),
            _mm_add_epi16(q2, c4),
        ));
        let o3 = _mm_srai_epi16::<3>(_mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(p0, q0_2), _mm_add_epi16(q1_2, q2_2)),
            _mm_add_epi16(q2, c4),
        ));
        [
            _mm_blendv_epi8(narrow[0], o0, flat1),
            _mm_blendv_epi8(narrow[1], o1, flat1),
            _mm_blendv_epi8(narrow[2], o2, flat1),
            _mm_blendv_epi8(narrow[3], o3, flat1),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_wide8_x8(s: [__m128i; 8], narrow: [__m128i; 4], flat1: __m128i) -> [__m128i; 6] {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
        let c4 = _mm_set1_epi16(4);
        let s0 = _mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(p3, p2), _mm_add_epi16(p1, p0)),
            _mm_add_epi16(q0, c4),
        );
        let o0 = _mm_srai_epi16::<3>(_mm_add_epi16(
            s0,
            _mm_add_epi16(_mm_slli_epi16::<1>(p3), p2),
        ));
        let o1 = _mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(s0, p3), _mm_add_epi16(q1, p1)));
        let o2 = _mm_srai_epi16::<3>(_mm_add_epi16(_mm_add_epi16(s0, p0), _mm_add_epi16(q1, q2)));
        let s1 = _mm_add_epi16(
            _mm_sub_epi16(s0, p3),
            _mm_add_epi16(_mm_add_epi16(q1, q2), q3),
        );
        let o3 = _mm_srai_epi16::<3>(_mm_add_epi16(s1, q0));
        let s1_m_p2 = _mm_sub_epi16(s1, p2);
        let o4 = _mm_srai_epi16::<3>(_mm_add_epi16(s1_m_p2, _mm_add_epi16(q3, q1)));
        let o5 = _mm_srai_epi16::<3>(_mm_add_epi16(
            _mm_sub_epi16(s1_m_p2, p1),
            _mm_add_epi16(_mm_slli_epi16::<1>(q3), q2),
        ));
        [
            _mm_blendv_epi8(p2, o0, flat1),
            _mm_blendv_epi8(narrow[0], o1, flat1),
            _mm_blendv_epi8(narrow[1], o2, flat1),
            _mm_blendv_epi8(narrow[2], o3, flat1),
            _mm_blendv_epi8(narrow[3], o4, flat1),
            _mm_blendv_epi8(q2, o5, flat1),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_h_chunk<const W8: bool>(
        plane: &mut [u8],
        base: usize,
        stride: usize,
        p: Av1LpfParams,
    ) {
        let ld = |pl: &[u8], off: usize| {
            if W8 {
                load_u8x8_i16(&pl[off..])
            } else {
                load_u8x4_i16(&pl[off..])
            }
        };
        let st = |pl: &mut [u8], off: usize, v: __m128i| {
            if W8 {
                store_i16_u8x8(&mut pl[off..], v);
            } else {
                store_i16_u8x4(&mut pl[off..], v);
            }
        };
        let lane_mask = if W8 {
            _mm_set1_epi16(-1)
        } else {
            _mm_setr_epi16(-1, -1, -1, -1, 0, 0, 0, 0)
        };
        let limit = _mm_set1_epi16(i16::from(p.limit));
        let blimit = _mm_set1_epi16(i16::from(p.blimit));
        let p1 = ld(plane, base - 2 * stride);
        let p0 = ld(plane, base - stride);
        let q0 = ld(plane, base);
        let q1 = ld(plane, base + stride);
        let mut mask = av1_lpf_mask4_x8(p1, p0, q0, q1, limit, blimit, lane_mask);
        if _mm_testz_si128(mask, mask) != 0 {
            return;
        }
        let fl = p.filter_len;
        if fl == 4 {
            let out = av1_lpf_narrow_x8(p1, p0, q0, q1, mask, p.thresh);
            st(plane, base - 2 * stride, out[0]);
            st(plane, base - stride, out[1]);
            st(plane, base, out[2]);
            st(plane, base + stride, out[3]);
            return;
        }
        let p2 = ld(plane, base - 3 * stride);
        let q2 = ld(plane, base + 2 * stride);
        let d2 = _mm_max_epi16(
            _mm_abs_epi16(_mm_sub_epi16(p2, p1)),
            _mm_abs_epi16(_mm_sub_epi16(q2, q1)),
        );
        mask = _mm_andnot_si128(_mm_cmpgt_epi16(d2, limit), mask);
        if _mm_testz_si128(mask, mask) != 0 {
            return;
        }
        let one = _mm_set1_epi16(1);
        let mut fmax = _mm_max_epi16(
            _mm_max_epi16(
                _mm_abs_epi16(_mm_sub_epi16(p1, p0)),
                _mm_abs_epi16(_mm_sub_epi16(q1, q0)),
            ),
            _mm_max_epi16(
                _mm_abs_epi16(_mm_sub_epi16(p2, p0)),
                _mm_abs_epi16(_mm_sub_epi16(q2, q0)),
            ),
        );
        if fl == 6 {
            let flat1 = _mm_andnot_si128(_mm_cmpgt_epi16(fmax, one), mask);
            let mut out = av1_lpf_narrow_x8(p1, p0, q0, q1, mask, p.thresh);
            if _mm_testz_si128(flat1, flat1) == 0 {
                out = av1_lpf_wide6_x8([p2, p1, p0, q0, q1, q2], out, flat1);
            }
            st(plane, base - 2 * stride, out[0]);
            st(plane, base - stride, out[1]);
            st(plane, base, out[2]);
            st(plane, base + stride, out[3]);
            return;
        }
        let p3 = ld(plane, base - 4 * stride);
        let q3 = ld(plane, base + 3 * stride);
        let d3 = _mm_max_epi16(
            _mm_abs_epi16(_mm_sub_epi16(p3, p2)),
            _mm_abs_epi16(_mm_sub_epi16(q3, q2)),
        );
        mask = _mm_andnot_si128(_mm_cmpgt_epi16(d3, limit), mask);
        if _mm_testz_si128(mask, mask) != 0 {
            return;
        }
        fmax = _mm_max_epi16(
            fmax,
            _mm_max_epi16(
                _mm_abs_epi16(_mm_sub_epi16(p3, p0)),
                _mm_abs_epi16(_mm_sub_epi16(q3, q0)),
            ),
        );
        let flat1 = _mm_andnot_si128(_mm_cmpgt_epi16(fmax, one), mask);
        let narrow = av1_lpf_narrow_x8(p1, p0, q0, q1, mask, p.thresh);
        if _mm_testz_si128(flat1, flat1) != 0 {
            st(plane, base - 2 * stride, narrow[0]);
            st(plane, base - stride, narrow[1]);
            st(plane, base, narrow[2]);
            st(plane, base + stride, narrow[3]);
            return;
        }
        let w8 = av1_lpf_wide8_x8([p3, p2, p1, p0, q0, q1, q2, q3], narrow, flat1);
        if fl == 16 {
            let p4 = ld(plane, base - 5 * stride);
            let p5 = ld(plane, base - 6 * stride);
            let p6 = ld(plane, base - 7 * stride);
            let q4 = ld(plane, base + 4 * stride);
            let q5 = ld(plane, base + 5 * stride);
            let q6 = ld(plane, base + 6 * stride);
            let f2max = _mm_max_epi16(
                _mm_max_epi16(
                    _mm_max_epi16(
                        _mm_abs_epi16(_mm_sub_epi16(p4, p0)),
                        _mm_abs_epi16(_mm_sub_epi16(q4, q0)),
                    ),
                    _mm_max_epi16(
                        _mm_abs_epi16(_mm_sub_epi16(p5, p0)),
                        _mm_abs_epi16(_mm_sub_epi16(q5, q0)),
                    ),
                ),
                _mm_max_epi16(
                    _mm_abs_epi16(_mm_sub_epi16(p6, p0)),
                    _mm_abs_epi16(_mm_sub_epi16(q6, q0)),
                ),
            );
            let flat2 = _mm_andnot_si128(_mm_cmpgt_epi16(f2max, one), flat1);
            if _mm_testz_si128(flat2, flat2) == 0 {
                let pad = [
                    p6, p6, p6, p6, p6, p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, q6,
                    q6, q6, q6, q6,
                ];
                let prev = [
                    p5, p4, p3, w8[0], w8[1], w8[2], w8[3], w8[4], w8[5], q3, q4, q5,
                ];
                let mut win = _mm_add_epi16(
                    _mm_mullo_epi16(p6, _mm_set1_epi16(6)),
                    _mm_add_epi16(
                        _mm_add_epi16(_mm_add_epi16(p5, p4), _mm_add_epi16(p3, p2)),
                        _mm_add_epi16(_mm_add_epi16(p1, p0), q0),
                    ),
                );
                let c8 = _mm_set1_epi16(8);
                for (k, &pv) in prev.iter().enumerate() {
                    let ctr = _mm_add_epi16(_mm_add_epi16(pad[k + 5], pad[k + 6]), pad[k + 7]);
                    let wv = _mm_srai_epi16::<4>(_mm_add_epi16(_mm_add_epi16(win, ctr), c8));
                    let off = if k < 6 {
                        base - (6 - k) * stride
                    } else {
                        base + (k - 6) * stride
                    };
                    st(plane, off, _mm_blendv_epi8(pv, wv, flat2));
                    if k < 11 {
                        win = _mm_sub_epi16(_mm_add_epi16(win, pad[k + 13]), pad[k]);
                    }
                }
                return;
            }
        }
        st(plane, base - 3 * stride, w8[0]);
        st(plane, base - 2 * stride, w8[1]);
        st(plane, base - stride, w8[2]);
        st(plane, base, w8[3]);
        st(plane, base + stride, w8[4]);
        st(plane, base + 2 * stride, w8[5]);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_narrow_x16(
        p1: __m256i,
        p0: __m256i,
        q0: __m256i,
        q1: __m256i,
        d1_max: __m256i,
        mask: __m256i,
        thresh: u8,
    ) -> [__m256i; 4] {
        let lo = _mm256_set1_epi16(-128);
        let hi = _mm256_set1_epi16(127);
        let clamp_s8 = |x: __m256i| _mm256_min_epi16(_mm256_max_epi16(x, lo), hi);
        let hev = _mm256_cmpgt_epi16(d1_max, _mm256_set1_epi16(i16::from(thresh)));
        let f0 = _mm256_and_si256(hev, clamp_s8(_mm256_sub_epi16(p1, q1)));
        let q0_p0 = _mm256_sub_epi16(q0, p0);
        let f = clamp_s8(_mm256_add_epi16(
            f0,
            _mm256_add_epi16(_mm256_slli_epi16::<1>(q0_p0), q0_p0),
        ));
        let f1 = _mm256_and_si256(
            mask,
            _mm256_srai_epi16::<3>(_mm256_min_epi16(
                _mm256_add_epi16(f, _mm256_set1_epi16(4)),
                hi,
            )),
        );
        let f2 = _mm256_and_si256(
            mask,
            _mm256_srai_epi16::<3>(_mm256_min_epi16(
                _mm256_add_epi16(f, _mm256_set1_epi16(3)),
                hi,
            )),
        );
        let fh = _mm256_andnot_si256(
            hev,
            _mm256_srai_epi16::<1>(_mm256_add_epi16(f1, _mm256_set1_epi16(1))),
        );
        [
            _mm256_add_epi16(p1, fh),
            _mm256_add_epi16(p0, f2),
            _mm256_sub_epi16(q0, f1),
            _mm256_sub_epi16(q1, fh),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_h_chunk_x16(plane: &mut [u8], base: usize, stride: usize, p: Av1LpfParams) {
        let ld = |pl: &[u8], off: usize| -> __m256i {
            let s = &pl[off..off + 16];
            // SAFETY: `s` has 16 bytes; unaligned 128-bit load is valid.
            unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(s.as_ptr().cast())) }
        };
        let st = |pl: &mut [u8], off: usize, v: __m256i| {
            let s = &mut pl[off..off + 16];
            let pk = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            // SAFETY: `s` has 16 bytes; unaligned 128-bit store is valid.
            unsafe { _mm_storeu_si128(s.as_mut_ptr().cast(), pk) };
        };
        let limit = _mm256_set1_epi16(i16::from(p.limit));
        let blimit = _mm256_set1_epi16(i16::from(p.blimit));
        let p1 = ld(plane, base - 2 * stride);
        let p0 = ld(plane, base - stride);
        let q0 = ld(plane, base);
        let q1 = ld(plane, base + stride);
        let d1_max = _mm256_max_epi16(
            _mm256_abs_epi16(_mm256_sub_epi16(p1, p0)),
            _mm256_abs_epi16(_mm256_sub_epi16(q1, q0)),
        );
        let d_pq0 = _mm256_abs_epi16(_mm256_sub_epi16(p0, q0));
        let d_pq1 = _mm256_abs_epi16(_mm256_sub_epi16(p1, q1));
        let bnd = _mm256_add_epi16(_mm256_slli_epi16::<1>(d_pq0), _mm256_srli_epi16::<1>(d_pq1));
        let mut fail = _mm256_or_si256(
            _mm256_cmpgt_epi16(d1_max, limit),
            _mm256_cmpgt_epi16(bnd, blimit),
        );
        let all = _mm256_set1_epi16(-1);
        if _mm256_testc_si256(fail, all) != 0 {
            return;
        }
        let fl = p.filter_len;
        if fl == 4 {
            let mask = _mm256_xor_si256(fail, all);
            let out = av1_lpf_narrow_x16(p1, p0, q0, q1, d1_max, mask, p.thresh);
            st(plane, base - 2 * stride, out[0]);
            st(plane, base - stride, out[1]);
            st(plane, base, out[2]);
            st(plane, base + stride, out[3]);
            return;
        }
        let p2 = ld(plane, base - 3 * stride);
        let q2 = ld(plane, base + 2 * stride);
        let d2 = _mm256_max_epi16(
            _mm256_abs_epi16(_mm256_sub_epi16(p2, p1)),
            _mm256_abs_epi16(_mm256_sub_epi16(q2, q1)),
        );
        fail = _mm256_or_si256(fail, _mm256_cmpgt_epi16(d2, limit));
        if _mm256_testc_si256(fail, all) != 0 {
            return;
        }
        let one = _mm256_set1_epi16(1);
        let mut fmax = _mm256_max_epi16(
            d1_max,
            _mm256_max_epi16(
                _mm256_abs_epi16(_mm256_sub_epi16(p2, p0)),
                _mm256_abs_epi16(_mm256_sub_epi16(q2, q0)),
            ),
        );
        if fl == 6 {
            let mask = _mm256_xor_si256(fail, all);
            let flat1 = _mm256_andnot_si256(_mm256_cmpgt_epi16(fmax, one), mask);
            let mut out = av1_lpf_narrow_x16(p1, p0, q0, q1, d1_max, mask, p.thresh);
            if _mm256_testz_si256(flat1, flat1) == 0 {
                let c4 = _mm256_set1_epi16(4);
                let p1_2 = _mm256_slli_epi16::<1>(p1);
                let p0_2 = _mm256_slli_epi16::<1>(p0);
                let q0_2 = _mm256_slli_epi16::<1>(q0);
                let q1_2 = _mm256_slli_epi16::<1>(q1);
                let p2_3 = _mm256_add_epi16(_mm256_slli_epi16::<1>(p2), p2);
                let q2_3 = _mm256_add_epi16(_mm256_slli_epi16::<1>(q2), q2);
                let mid = _mm256_add_epi16(_mm256_add_epi16(p0_2, q0_2), c4);
                let wp1 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                    _mm256_add_epi16(p2_3, p1_2),
                    _mm256_add_epi16(_mm256_add_epi16(p0_2, q0), c4),
                ));
                let wp0 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                    mid,
                    _mm256_add_epi16(_mm256_add_epi16(p2, p1_2), q1),
                ));
                let wq0 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                    mid,
                    _mm256_add_epi16(_mm256_add_epi16(p1, q1_2), q2),
                ));
                let wq1 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                    _mm256_add_epi16(q2_3, q1_2),
                    _mm256_add_epi16(_mm256_add_epi16(q0_2, p0), c4),
                ));
                out = [
                    _mm256_blendv_epi8(out[0], wp1, flat1),
                    _mm256_blendv_epi8(out[1], wp0, flat1),
                    _mm256_blendv_epi8(out[2], wq0, flat1),
                    _mm256_blendv_epi8(out[3], wq1, flat1),
                ];
            }
            st(plane, base - 2 * stride, out[0]);
            st(plane, base - stride, out[1]);
            st(plane, base, out[2]);
            st(plane, base + stride, out[3]);
            return;
        }
        let p3 = ld(plane, base - 4 * stride);
        let q3 = ld(plane, base + 3 * stride);
        let d3 = _mm256_max_epi16(
            _mm256_abs_epi16(_mm256_sub_epi16(p3, p2)),
            _mm256_abs_epi16(_mm256_sub_epi16(q3, q2)),
        );
        fail = _mm256_or_si256(fail, _mm256_cmpgt_epi16(d3, limit));
        if _mm256_testc_si256(fail, all) != 0 {
            return;
        }
        fmax = _mm256_max_epi16(
            fmax,
            _mm256_max_epi16(
                _mm256_abs_epi16(_mm256_sub_epi16(p3, p0)),
                _mm256_abs_epi16(_mm256_sub_epi16(q3, q0)),
            ),
        );
        let mask = _mm256_xor_si256(fail, all);
        let flat1 = _mm256_andnot_si256(_mm256_cmpgt_epi16(fmax, one), mask);
        if _mm256_testz_si256(flat1, flat1) != 0 {
            let out = av1_lpf_narrow_x16(p1, p0, q0, q1, d1_max, mask, p.thresh);
            st(plane, base - 2 * stride, out[0]);
            st(plane, base - stride, out[1]);
            st(plane, base, out[2]);
            st(plane, base + stride, out[3]);
            return;
        }
        if fl == 8 {
            let n = av1_lpf_narrow_x16(p1, p0, q0, q1, d1_max, mask, p.thresh);
            let s_mid = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_add_epi16(p1, p0), q0),
                _mm256_set1_epi16(4),
            );
            let s_p = _mm256_add_epi16(s_mid, _mm256_add_epi16(p3, p2));
            let s_q = _mm256_add_epi16(s_mid, _mm256_add_epi16(q1, q2));
            let wp2 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_p,
                _mm256_add_epi16(_mm256_slli_epi16::<1>(p3), p2),
            ));
            let wp1 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_p,
                _mm256_add_epi16(_mm256_add_epi16(p3, p1), q1),
            ));
            let wp0 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_p,
                _mm256_add_epi16(_mm256_add_epi16(p0, q1), q2),
            ));
            let wq0 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_q,
                _mm256_add_epi16(_mm256_add_epi16(p2, q0), q3),
            ));
            let wq1 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_q,
                _mm256_add_epi16(q1, _mm256_slli_epi16::<1>(q3)),
            ));
            let wq2 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                _mm256_sub_epi16(s_q, p1),
                _mm256_add_epi16(q2, _mm256_add_epi16(_mm256_slli_epi16::<1>(q3), q3)),
            ));
            st(plane, base - 3 * stride, _mm256_blendv_epi8(p2, wp2, flat1));
            st(
                plane,
                base - 2 * stride,
                _mm256_blendv_epi8(n[0], wp1, flat1),
            );
            st(plane, base - stride, _mm256_blendv_epi8(n[1], wp0, flat1));
            st(plane, base, _mm256_blendv_epi8(n[2], wq0, flat1));
            st(plane, base + stride, _mm256_blendv_epi8(n[3], wq1, flat1));
            st(plane, base + 2 * stride, _mm256_blendv_epi8(q2, wq2, flat1));
            return;
        }
        av1_lpf_h_chunk::<true>(plane, base, stride, p);
        av1_lpf_h_chunk::<true>(plane, base + 8, stride, p);
    }

    /// AVX2 implementation of [`crate::av1_lpf_h_edge_u8`].
    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_lpf_h_edge_u8_avx2(
        plane: &mut [u8],
        base: usize,
        stride: usize,
        count: usize,
        p: Av1LpfParams,
    ) {
        let Some((pre, post)) = scalar::av1_lpf_radius(p.filter_len) else {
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
        let mut k = 0usize;
        while k + 16 <= count {
            av1_lpf_h_chunk_x16(plane, base + k, stride, p);
            k += 16;
        }
        if k + 8 <= count {
            av1_lpf_h_chunk::<true>(plane, base + k, stride, p);
            k += 8;
        }
        if k + 4 <= count {
            av1_lpf_h_chunk::<false>(plane, base + k, stride, p);
            k += 4;
        }
        while k < count {
            scalar::av1_lpf_sample_u8(plane, base + k, stride, p);
            k += 1;
        }
    }

    /// Transpose 8 rows of 4 `u8`s (low 32 bits of each `r[i]`) into 4 `i16x8` columns.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_8x4_u8_to_i16(r: [__m128i; 8]) -> [__m128i; 4] {
        let z = _mm_setzero_si128();
        let a0 = _mm_unpacklo_epi8(r[0], r[1]);
        let a1 = _mm_unpacklo_epi8(r[2], r[3]);
        let a2 = _mm_unpacklo_epi8(r[4], r[5]);
        let a3 = _mm_unpacklo_epi8(r[6], r[7]);
        let b0 = _mm_unpacklo_epi16(a0, a1); // c0[0..4], c1[0..4], c2[0..4], c3[0..4]
        let b1 = _mm_unpacklo_epi16(a2, a3); // c0[4..8], c1[4..8], c2[4..8], c3[4..8]
        let c01 = _mm_unpacklo_epi32(b0, b1);
        let c23 = _mm_unpackhi_epi32(b0, b1);
        [
            _mm_unpacklo_epi8(c01, z),
            _mm_unpackhi_epi8(c01, z),
            _mm_unpacklo_epi8(c23, z),
            _mm_unpackhi_epi8(c23, z),
        ]
    }

    /// Pack 4 `i16x8` columns to `u8` and transpose into 2 `u8x16` holding rows 0..4 and 4..8.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_4x8_i16_to_u8(c: [__m128i; 4]) -> (__m128i, __m128i) {
        let c01 = _mm_packus_epi16(c[0], c[1]);
        let c23 = _mm_packus_epi16(c[2], c[3]);
        let c1 = _mm_srli_si128::<8>(c01);
        let c3 = _mm_srli_si128::<8>(c23);
        let p01 = _mm_unpacklo_epi8(c01, c1);
        let p23 = _mm_unpacklo_epi8(c23, c3);
        (_mm_unpacklo_epi16(p01, p23), _mm_unpackhi_epi16(p01, p23))
    }

    /// Transpose 8 rows of 8 `u8`s (low 64 bits of each `r[i]`) into 8 `i16x8` columns.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_8x8_u8_to_i16(r: [__m128i; 8]) -> [__m128i; 8] {
        let z = _mm_setzero_si128();
        let a0 = _mm_unpacklo_epi8(r[0], r[1]);
        let a1 = _mm_unpacklo_epi8(r[2], r[3]);
        let a2 = _mm_unpacklo_epi8(r[4], r[5]);
        let a3 = _mm_unpacklo_epi8(r[6], r[7]);
        let b0 = _mm_unpacklo_epi16(a0, a1);
        let b1 = _mm_unpackhi_epi16(a0, a1);
        let b2 = _mm_unpacklo_epi16(a2, a3);
        let b3 = _mm_unpackhi_epi16(a2, a3);
        let c01 = _mm_unpacklo_epi32(b0, b2);
        let c23 = _mm_unpackhi_epi32(b0, b2);
        let c45 = _mm_unpacklo_epi32(b1, b3);
        let c67 = _mm_unpackhi_epi32(b1, b3);
        [
            _mm_unpacklo_epi8(c01, z),
            _mm_unpackhi_epi8(c01, z),
            _mm_unpacklo_epi8(c23, z),
            _mm_unpackhi_epi8(c23, z),
            _mm_unpacklo_epi8(c45, z),
            _mm_unpackhi_epi8(c45, z),
            _mm_unpacklo_epi8(c67, z),
            _mm_unpackhi_epi8(c67, z),
        ]
    }

    /// Store 4 `i16x8` columns as `h` (`4` or `8`) rows of 4 `u8`s at `plane[start + r * stride..]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_4xh_i16_u8<const H8: bool>(
        plane: &mut [u8],
        start: usize,
        stride: usize,
        c: [__m128i; 4],
    ) {
        let rows_m1: usize = if H8 { 7 } else { 3 };
        let Some(end) = rows_m1
            .checked_mul(stride)
            .and_then(|o| start.checked_add(o))
            .and_then(|o| o.checked_add(4))
        else {
            return;
        };
        if end > plane.len() {
            return;
        }
        let (r03, r47) = transpose_4x8_i16_to_u8(c);
        // SAFETY: `start + rows_m1 * stride + 4 <= plane.len()` verified above; all 4-byte
        // stores are unaligned and no slice reborrow occurs inside this block.
        unsafe {
            let p = plane.as_mut_ptr().add(start);
            core::ptr::write_unaligned(p.cast::<i32>(), _mm_cvtsi128_si32(r03));
            core::ptr::write_unaligned(p.add(stride).cast::<i32>(), _mm_extract_epi32::<1>(r03));
            core::ptr::write_unaligned(
                p.add(2 * stride).cast::<i32>(),
                _mm_extract_epi32::<2>(r03),
            );
            core::ptr::write_unaligned(
                p.add(3 * stride).cast::<i32>(),
                _mm_extract_epi32::<3>(r03),
            );
            if H8 {
                core::ptr::write_unaligned(p.add(4 * stride).cast::<i32>(), _mm_cvtsi128_si32(r47));
                core::ptr::write_unaligned(
                    p.add(5 * stride).cast::<i32>(),
                    _mm_extract_epi32::<1>(r47),
                );
                core::ptr::write_unaligned(
                    p.add(6 * stride).cast::<i32>(),
                    _mm_extract_epi32::<2>(r47),
                );
                core::ptr::write_unaligned(
                    p.add(7 * stride).cast::<i32>(),
                    _mm_extract_epi32::<3>(r47),
                );
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_v_chunk<const H8: bool>(
        plane: &mut [u8],
        base: usize,
        stride: usize,
        p: Av1LpfParams,
    ) {
        let h = if H8 { 8 } else { 4 };
        let z = _mm_setzero_si128();
        let lane_mask = if H8 {
            _mm_set1_epi16(-1)
        } else {
            _mm_setr_epi16(-1, -1, -1, -1, 0, 0, 0, 0)
        };
        let limit = _mm_set1_epi16(i16::from(p.limit));
        let blimit = _mm_set1_epi16(i16::from(p.blimit));
        let fl = p.filter_len;

        if fl == 4 {
            let mut rows = [z; 8];
            let start = base - 2;
            if start + (h - 1) * stride + 4 > plane.len() {
                return;
            }
            // SAFETY: Caller verified `(h - 1) * stride + base + 2 <= plane.len()` without
            // overflow and `base >= 2`; `start + (h - 1) * stride + 4 <= plane.len()`.
            unsafe {
                let ptr = plane.as_ptr().add(start);
                for (r, slot) in rows[..h].iter_mut().enumerate() {
                    *slot = _mm_cvtsi32_si128(core::ptr::read_unaligned(
                        ptr.add(r * stride).cast::<i32>(),
                    ));
                }
            }
            let [p1, p0, q0, q1] = transpose_8x4_u8_to_i16(rows);
            let mask = av1_lpf_mask4_x8(p1, p0, q0, q1, limit, blimit, lane_mask);
            if _mm_testz_si128(mask, mask) != 0 {
                return;
            }
            let n = av1_lpf_narrow_x8(p1, p0, q0, q1, mask, p.thresh);
            store_4xh_i16_u8::<H8>(plane, base - 2, stride, n);
            return;
        }

        let mut rows = [z; 8];
        if base >= 4 && base + (h - 1) * stride + 4 <= plane.len() {
            // SAFETY: `base >= 4` and `base + (h - 1) * stride + 4 <= plane.len()` (caller
            // checked `(h - 1) * stride + base + 3 <= plane.len()` without overflow, so `+ 4`
            // cannot overflow `usize` since `plane.len() <= isize::MAX`).
            unsafe {
                let ptr = plane.as_ptr().add(base - 4);
                for (r, slot) in rows[..h].iter_mut().enumerate() {
                    *slot = _mm_loadl_epi64(ptr.add(r * stride).cast());
                }
            }
        } else {
            for (r, slot) in rows[..h].iter_mut().enumerate() {
                let s = &plane[base + r * stride - 3..base + r * stride + 3];
                let b = [0, s[0], s[1], s[2], s[3], s[4], s[5], 0];
                *slot = _mm_cvtsi64_si128(i64::from_ne_bytes(b));
            }
        }
        let [p3, p2, p1, p0, q0, q1, q2, q3] = transpose_8x8_u8_to_i16(rows);
        let mut mask = av1_lpf_mask4_x8(p1, p0, q0, q1, limit, blimit, lane_mask);
        let d2 = _mm_max_epi16(
            _mm_abs_epi16(_mm_sub_epi16(p2, p1)),
            _mm_abs_epi16(_mm_sub_epi16(q2, q1)),
        );
        mask = _mm_andnot_si128(_mm_cmpgt_epi16(d2, limit), mask);
        if fl >= 8 {
            let d3 = _mm_max_epi16(
                _mm_abs_epi16(_mm_sub_epi16(p3, p2)),
                _mm_abs_epi16(_mm_sub_epi16(q3, q2)),
            );
            mask = _mm_andnot_si128(_mm_cmpgt_epi16(d3, limit), mask);
        }
        if _mm_testz_si128(mask, mask) != 0 {
            return;
        }
        let one = _mm_set1_epi16(1);
        let mut fmax = _mm_max_epi16(
            _mm_max_epi16(
                _mm_abs_epi16(_mm_sub_epi16(p1, p0)),
                _mm_abs_epi16(_mm_sub_epi16(q1, q0)),
            ),
            _mm_max_epi16(
                _mm_abs_epi16(_mm_sub_epi16(p2, p0)),
                _mm_abs_epi16(_mm_sub_epi16(q2, q0)),
            ),
        );
        if fl >= 8 {
            fmax = _mm_max_epi16(
                fmax,
                _mm_max_epi16(
                    _mm_abs_epi16(_mm_sub_epi16(p3, p0)),
                    _mm_abs_epi16(_mm_sub_epi16(q3, q0)),
                ),
            );
        }
        let flat1 = _mm_andnot_si128(_mm_cmpgt_epi16(fmax, one), mask);
        let narrow = av1_lpf_narrow_x8(p1, p0, q0, q1, mask, p.thresh);
        if fl == 6 || _mm_testz_si128(flat1, flat1) != 0 {
            let n = if fl == 6 && _mm_testz_si128(flat1, flat1) == 0 {
                av1_lpf_wide6_x8([p2, p1, p0, q0, q1, q2], narrow, flat1)
            } else {
                narrow
            };
            store_4xh_i16_u8::<H8>(plane, base - 2, stride, n);
            return;
        }
        let w8 = av1_lpf_wide8_x8([p3, p2, p1, p0, q0, q1, q2, q3], narrow, flat1);
        if fl == 16 {
            let mut rl = [z; 8];
            let mut rr = [z; 8];
            for r in 0..h {
                let bl: [u8; 4] = plane[base + r * stride - 7..base + r * stride - 3]
                    .try_into()
                    .unwrap();
                let br: [u8; 4] = plane[base + r * stride + 3..base + r * stride + 7]
                    .try_into()
                    .unwrap();
                rl[r] = _mm_cvtsi32_si128(i32::from_ne_bytes(bl));
                rr[r] = _mm_cvtsi32_si128(i32::from_ne_bytes(br));
            }
            let [p6, p5, p4, _] = transpose_8x4_u8_to_i16(rl);
            let [_, q4, q5, q6] = transpose_8x4_u8_to_i16(rr);
            let f2max = _mm_max_epi16(
                _mm_max_epi16(
                    _mm_max_epi16(
                        _mm_abs_epi16(_mm_sub_epi16(p4, p0)),
                        _mm_abs_epi16(_mm_sub_epi16(q4, q0)),
                    ),
                    _mm_max_epi16(
                        _mm_abs_epi16(_mm_sub_epi16(p5, p0)),
                        _mm_abs_epi16(_mm_sub_epi16(q5, q0)),
                    ),
                ),
                _mm_max_epi16(
                    _mm_abs_epi16(_mm_sub_epi16(p6, p0)),
                    _mm_abs_epi16(_mm_sub_epi16(q6, q0)),
                ),
            );
            let flat2 = _mm_andnot_si128(_mm_cmpgt_epi16(f2max, one), flat1);
            if _mm_testz_si128(flat2, flat2) == 0 {
                let pad = [
                    p6, p6, p6, p6, p6, p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, q6,
                    q6, q6, q6, q6,
                ];
                let prev = [
                    p5, p4, p3, w8[0], w8[1], w8[2], w8[3], w8[4], w8[5], q3, q4, q5,
                ];
                let mut win = _mm_add_epi16(
                    _mm_mullo_epi16(p6, _mm_set1_epi16(6)),
                    _mm_add_epi16(
                        _mm_add_epi16(_mm_add_epi16(p5, p4), _mm_add_epi16(p3, p2)),
                        _mm_add_epi16(_mm_add_epi16(p1, p0), q0),
                    ),
                );
                let c8 = _mm_set1_epi16(8);
                let mut res = [z; 12];
                for (k, &pv) in prev.iter().enumerate() {
                    let ctr = _mm_add_epi16(_mm_add_epi16(pad[k + 5], pad[k + 6]), pad[k + 7]);
                    let wv = _mm_srai_epi16::<4>(_mm_add_epi16(_mm_add_epi16(win, ctr), c8));
                    res[k] = _mm_blendv_epi8(pv, wv, flat2);
                    if k < 11 {
                        win = _mm_sub_epi16(_mm_add_epi16(win, pad[k + 13]), pad[k]);
                    }
                }
                store_4xh_i16_u8::<H8>(plane, base - 6, stride, [res[0], res[1], res[2], res[3]]);
                store_4xh_i16_u8::<H8>(plane, base - 2, stride, [res[4], res[5], res[6], res[7]]);
                store_4xh_i16_u8::<H8>(plane, base + 2, stride, [res[8], res[9], res[10], res[11]]);
                return;
            }
        }
        store_4xh_i16_u8::<H8>(plane, base - 4, stride, [p3, w8[0], w8[1], w8[2]]);
        store_4xh_i16_u8::<H8>(plane, base, stride, [w8[3], w8[4], w8[5], q3]);
    }

    /// Store 4 `i16x16` columns (low lane = rows `0..8`, high lane = rows `8..16`) as 16 rows of 4 `u8`s.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_4x16_i16_u8(ptr: *mut u8, stride: usize, c: [__m256i; 4]) {
        let c01 = _mm256_packus_epi16(c[0], c[1]);
        let c23 = _mm256_packus_epi16(c[2], c[3]);
        let p01 = _mm256_unpacklo_epi8(c01, _mm256_srli_si256::<8>(c01));
        let p23 = _mm256_unpacklo_epi8(c23, _mm256_srli_si256::<8>(c23));
        let lo = _mm256_unpacklo_epi16(p01, p23);
        let hi = _mm256_unpackhi_epi16(p01, p23);
        let r03 = _mm256_castsi256_si128(lo);
        let r47 = _mm256_castsi256_si128(hi);
        let r8b = _mm256_extracti128_si256::<1>(lo);
        let rcf = _mm256_extracti128_si256::<1>(hi);
        // SAFETY: Caller guarantees `ptr.add(r * stride)` is valid for 4 writable bytes for `r in 0..16`.
        unsafe {
            for (g, v) in [(0usize, r03), (4, r47), (8, r8b), (12, rcf)] {
                let gp = ptr.add(g * stride);
                core::ptr::write_unaligned(gp.cast::<i32>(), _mm_cvtsi128_si32(v));
                core::ptr::write_unaligned(gp.add(stride).cast::<i32>(), _mm_extract_epi32::<1>(v));
                core::ptr::write_unaligned(
                    gp.add(2 * stride).cast::<i32>(),
                    _mm_extract_epi32::<2>(v),
                );
                core::ptr::write_unaligned(
                    gp.add(3 * stride).cast::<i32>(),
                    _mm_extract_epi32::<3>(v),
                );
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_v_chunk_x16(plane: &mut [u8], base: usize, stride: usize, p: Av1LpfParams) {
        let fl = p.filter_len;
        let z = _mm256_setzero_si256();
        let all = _mm256_set1_epi16(-1);
        let limit = _mm256_set1_epi16(i16::from(p.limit));
        let blimit = _mm256_set1_epi16(i16::from(p.blimit));
        if fl == 4 {
            let start = base - 2;
            if start + 15 * stride + 4 > plane.len() {
                return;
            }
            // SAFETY: `start + 15 * stride + 4 <= plane.len()` verified (caller checked no overflow).
            let rows: [__m256i; 8] = unsafe {
                let ptr = plane.as_ptr().add(start);
                let ptr8 = ptr.add(8 * stride);
                core::array::from_fn(|r| {
                    let lo =
                        _mm_cvtsi32_si128(core::ptr::read_unaligned(ptr.add(r * stride).cast()));
                    let hi =
                        _mm_cvtsi32_si128(core::ptr::read_unaligned(ptr8.add(r * stride).cast()));
                    _mm256_set_m128i(hi, lo)
                })
            };
            let a0 = _mm256_unpacklo_epi8(rows[0], rows[1]);
            let a1 = _mm256_unpacklo_epi8(rows[2], rows[3]);
            let a2 = _mm256_unpacklo_epi8(rows[4], rows[5]);
            let a3 = _mm256_unpacklo_epi8(rows[6], rows[7]);
            let b0 = _mm256_unpacklo_epi16(a0, a1);
            let b1 = _mm256_unpacklo_epi16(a2, a3);
            let c01 = _mm256_unpacklo_epi32(b0, b1);
            let c23 = _mm256_unpackhi_epi32(b0, b1);
            let p1 = _mm256_unpacklo_epi8(c01, z);
            let p0 = _mm256_unpackhi_epi8(c01, z);
            let q0 = _mm256_unpacklo_epi8(c23, z);
            let q1 = _mm256_unpackhi_epi8(c23, z);
            let d1_max = _mm256_max_epi16(
                _mm256_abs_epi16(_mm256_sub_epi16(p1, p0)),
                _mm256_abs_epi16(_mm256_sub_epi16(q1, q0)),
            );
            let bnd = _mm256_add_epi16(
                _mm256_slli_epi16::<1>(_mm256_abs_epi16(_mm256_sub_epi16(p0, q0))),
                _mm256_srli_epi16::<1>(_mm256_abs_epi16(_mm256_sub_epi16(p1, q1))),
            );
            let fail = _mm256_or_si256(
                _mm256_cmpgt_epi16(d1_max, limit),
                _mm256_cmpgt_epi16(bnd, blimit),
            );
            if _mm256_testc_si256(fail, all) != 0 {
                return;
            }
            let out = av1_lpf_narrow_x16(
                p1,
                p0,
                q0,
                q1,
                d1_max,
                _mm256_xor_si256(fail, all),
                p.thresh,
            );
            // SAFETY: `start + 15 * stride + 4 <= plane.len()` verified above.
            unsafe { store_4x16_i16_u8(plane.as_mut_ptr().add(start), stride, out) };
            return;
        }
        if base < 4 || base + 15 * stride + 4 > plane.len() {
            av1_lpf_v_chunk::<true>(plane, base, stride, p);
            av1_lpf_v_chunk::<true>(plane, base + 8 * stride, stride, p);
            return;
        }
        // SAFETY: `base >= 4` and `base + 15 * stride + 4 <= plane.len()` verified above.
        // Pair rows in 128-bit before merging into `__m256i` (4 `vinserti128` instead of 8).
        let (a0, a1, a2, a3) = unsafe {
            let ptr = plane.as_ptr().add(base - 4);
            let ptr8 = ptr.add(8 * stride);
            let ld_pair = |r: usize| {
                let l0 = _mm_loadl_epi64(ptr.add(r * stride).cast());
                let l1 = _mm_loadl_epi64(ptr.add((r + 1) * stride).cast());
                let h0 = _mm_loadl_epi64(ptr8.add(r * stride).cast());
                let h1 = _mm_loadl_epi64(ptr8.add((r + 1) * stride).cast());
                _mm256_set_m128i(_mm_unpacklo_epi8(h0, h1), _mm_unpacklo_epi8(l0, l1))
            };
            (ld_pair(0), ld_pair(2), ld_pair(4), ld_pair(6))
        };
        let b0 = _mm256_unpacklo_epi16(a0, a1);
        let b1 = _mm256_unpackhi_epi16(a0, a1);
        let b2 = _mm256_unpacklo_epi16(a2, a3);
        let b3 = _mm256_unpackhi_epi16(a2, a3);
        let c01 = _mm256_unpacklo_epi32(b0, b2);
        let c23 = _mm256_unpackhi_epi32(b0, b2);
        let c45 = _mm256_unpacklo_epi32(b1, b3);
        let c67 = _mm256_unpackhi_epi32(b1, b3);
        let p3 = _mm256_unpacklo_epi8(c01, z);
        let p2 = _mm256_unpackhi_epi8(c01, z);
        let p1 = _mm256_unpacklo_epi8(c23, z);
        let p0 = _mm256_unpackhi_epi8(c23, z);
        let q0 = _mm256_unpacklo_epi8(c45, z);
        let q1 = _mm256_unpackhi_epi8(c45, z);
        let q2 = _mm256_unpacklo_epi8(c67, z);
        let q3 = _mm256_unpackhi_epi8(c67, z);
        let d1_max = _mm256_max_epi16(
            _mm256_abs_epi16(_mm256_sub_epi16(p1, p0)),
            _mm256_abs_epi16(_mm256_sub_epi16(q1, q0)),
        );
        let mut dmax = _mm256_max_epi16(
            d1_max,
            _mm256_max_epi16(
                _mm256_abs_epi16(_mm256_sub_epi16(p2, p1)),
                _mm256_abs_epi16(_mm256_sub_epi16(q2, q1)),
            ),
        );
        if fl >= 8 {
            dmax = _mm256_max_epi16(
                dmax,
                _mm256_max_epi16(
                    _mm256_abs_epi16(_mm256_sub_epi16(p3, p2)),
                    _mm256_abs_epi16(_mm256_sub_epi16(q3, q2)),
                ),
            );
        }
        let bnd = _mm256_add_epi16(
            _mm256_slli_epi16::<1>(_mm256_abs_epi16(_mm256_sub_epi16(p0, q0))),
            _mm256_srli_epi16::<1>(_mm256_abs_epi16(_mm256_sub_epi16(p1, q1))),
        );
        let fail = _mm256_or_si256(
            _mm256_cmpgt_epi16(dmax, limit),
            _mm256_cmpgt_epi16(bnd, blimit),
        );
        if _mm256_testc_si256(fail, all) != 0 {
            return;
        }
        let mask = _mm256_xor_si256(fail, all);
        let one = _mm256_set1_epi16(1);
        let mut fmax = _mm256_max_epi16(
            d1_max,
            _mm256_max_epi16(
                _mm256_abs_epi16(_mm256_sub_epi16(p2, p0)),
                _mm256_abs_epi16(_mm256_sub_epi16(q2, q0)),
            ),
        );
        if fl >= 8 {
            fmax = _mm256_max_epi16(
                fmax,
                _mm256_max_epi16(
                    _mm256_abs_epi16(_mm256_sub_epi16(p3, p0)),
                    _mm256_abs_epi16(_mm256_sub_epi16(q3, q0)),
                ),
            );
        }
        let flat1 = _mm256_andnot_si256(_mm256_cmpgt_epi16(fmax, one), mask);
        if _mm256_testz_si256(flat1, flat1) != 0 {
            let out = av1_lpf_narrow_x16(p1, p0, q0, q1, d1_max, mask, p.thresh);
            // SAFETY: `base - 2 + 15 * stride + 4 <= base + 15 * stride + 4 <= plane.len()`.
            unsafe { store_4x16_i16_u8(plane.as_mut_ptr().add(base - 2), stride, out) };
            return;
        }
        if fl == 6 {
            let n = av1_lpf_narrow_x16(p1, p0, q0, q1, d1_max, mask, p.thresh);
            let c4 = _mm256_set1_epi16(4);
            let p1_2 = _mm256_slli_epi16::<1>(p1);
            let p0_2 = _mm256_slli_epi16::<1>(p0);
            let q0_2 = _mm256_slli_epi16::<1>(q0);
            let q1_2 = _mm256_slli_epi16::<1>(q1);
            let p2_3 = _mm256_add_epi16(_mm256_slli_epi16::<1>(p2), p2);
            let q2_3 = _mm256_add_epi16(_mm256_slli_epi16::<1>(q2), q2);
            let mid = _mm256_add_epi16(_mm256_add_epi16(p0_2, q0_2), c4);
            let out = [
                _mm256_blendv_epi8(
                    n[0],
                    _mm256_srai_epi16::<3>(_mm256_add_epi16(
                        _mm256_add_epi16(p2_3, p1_2),
                        _mm256_add_epi16(_mm256_add_epi16(p0_2, q0), c4),
                    )),
                    flat1,
                ),
                _mm256_blendv_epi8(
                    n[1],
                    _mm256_srai_epi16::<3>(_mm256_add_epi16(
                        mid,
                        _mm256_add_epi16(_mm256_add_epi16(p2, p1_2), q1),
                    )),
                    flat1,
                ),
                _mm256_blendv_epi8(
                    n[2],
                    _mm256_srai_epi16::<3>(_mm256_add_epi16(
                        mid,
                        _mm256_add_epi16(_mm256_add_epi16(p1, q1_2), q2),
                    )),
                    flat1,
                ),
                _mm256_blendv_epi8(
                    n[3],
                    _mm256_srai_epi16::<3>(_mm256_add_epi16(
                        _mm256_add_epi16(q2_3, q1_2),
                        _mm256_add_epi16(_mm256_add_epi16(q0_2, p0), c4),
                    )),
                    flat1,
                ),
            ];
            // SAFETY: `base - 2 + 15 * stride + 4 <= plane.len()`.
            unsafe { store_4x16_i16_u8(plane.as_mut_ptr().add(base - 2), stride, out) };
            return;
        }
        if fl == 8 {
            let n = av1_lpf_narrow_x16(p1, p0, q0, q1, d1_max, mask, p.thresh);
            let s_mid = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_add_epi16(p1, p0), q0),
                _mm256_set1_epi16(4),
            );
            let s_p = _mm256_add_epi16(s_mid, _mm256_add_epi16(p3, p2));
            let s_q = _mm256_add_epi16(s_mid, _mm256_add_epi16(q1, q2));
            let wp2 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_p,
                _mm256_add_epi16(_mm256_slli_epi16::<1>(p3), p2),
            ));
            let wp1 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_p,
                _mm256_add_epi16(_mm256_add_epi16(p3, p1), q1),
            ));
            let wp0 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_p,
                _mm256_add_epi16(_mm256_add_epi16(p0, q1), q2),
            ));
            let wq0 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_q,
                _mm256_add_epi16(_mm256_add_epi16(p2, q0), q3),
            ));
            let wq1 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                s_q,
                _mm256_add_epi16(q1, _mm256_slli_epi16::<1>(q3)),
            ));
            let wq2 = _mm256_srai_epi16::<3>(_mm256_add_epi16(
                _mm256_sub_epi16(s_q, p1),
                _mm256_add_epi16(q2, _mm256_add_epi16(_mm256_slli_epi16::<1>(q3), q3)),
            ));
            // SAFETY: `base >= 4` and `base + 15 * stride + 4 <= plane.len()`.
            unsafe {
                let bp = plane.as_mut_ptr();
                store_4x16_i16_u8(
                    bp.add(base - 4),
                    stride,
                    [
                        p3,
                        _mm256_blendv_epi8(p2, wp2, flat1),
                        _mm256_blendv_epi8(n[0], wp1, flat1),
                        _mm256_blendv_epi8(n[1], wp0, flat1),
                    ],
                );
                store_4x16_i16_u8(
                    bp.add(base),
                    stride,
                    [
                        _mm256_blendv_epi8(n[2], wq0, flat1),
                        _mm256_blendv_epi8(n[3], wq1, flat1),
                        _mm256_blendv_epi8(q2, wq2, flat1),
                        q3,
                    ],
                );
            }
            return;
        }
        av1_lpf_v_chunk::<true>(plane, base, stride, p);
        av1_lpf_v_chunk::<true>(plane, base + 8 * stride, stride, p);
    }

    /// AVX2 implementation of [`crate::av1_lpf_v_edge_u8`].
    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_lpf_v_edge_u8_avx2(
        plane: &mut [u8],
        base: usize,
        stride: usize,
        count: usize,
        p: Av1LpfParams,
    ) {
        let Some((pre, post)) = scalar::av1_lpf_radius(p.filter_len) else {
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
        let mut k = 0usize;
        while k + 16 <= count {
            av1_lpf_v_chunk_x16(plane, base + k * stride, stride, p);
            k += 16;
        }
        if k + 8 <= count {
            av1_lpf_v_chunk::<true>(plane, base + k * stride, stride, p);
            k += 8;
        }
        if k + 4 <= count {
            av1_lpf_v_chunk::<false>(plane, base + k * stride, stride, p);
            k += 4;
        }
        while k < count {
            scalar::av1_lpf_sample_u8(plane, base + k * stride, 1, p);
            k += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_cdef_constrain_x8(diff: __m128i, thr: __m128i, adj: __m128i) -> __m128i {
        let ad = _mm_abs_epi16(diff);
        let sh = _mm_sra_epi16(ad, adj);
        let mag = _mm_min_epi16(
            _mm_max_epi16(_mm_sub_epi16(thr, sh), _mm_setzero_si128()),
            ad,
        );
        _mm_sign_epi16(mag, diff)
    }

    /// AVX2 implementation of [`crate::av1_cdef_filter_interior_u8`].
    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_cdef_filter_interior_u8_avx2(
        src: &[u8],
        dst: &mut [u8],
        stride: usize,
        base: usize,
        p: &Av1CdefParams,
    ) {
        if (p.pri_str == 0 && p.sec_str == 0)
            || !scalar::av1_cdef_valid(src.len(), dst.len(), stride, base, p)
        {
            return;
        }
        // Keep `i16` accumulator strictly overflow-free (`12 * 8 * 255 = 24480 < 32767`).
        if p.pri_taps.iter().any(|t| t.unsigned_abs() > 8)
            || p.sec_taps.iter().any(|t| t.unsigned_abs() > 8)
        {
            scalar::av1_cdef_filter_interior_u8(src, dst, stride, base, p);
            return;
        }
        let w8 = p.w == 8;
        let h = usize::from(p.h);
        let st = stride as isize;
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
        let pri_thr = _mm_set1_epi16(i16::from(p.pri_str));
        let sec_thr = _mm_set1_epi16(i16::from(p.sec_str));
        let pri_adj = _mm_cvtsi32_si128(i32::from(p.pri_adj.min(15)));
        let sec_adj = _mm_cvtsi32_si128(i32::from(p.sec_adj.min(15)));
        let pt = [
            _mm_set1_epi16(i16::from(p.pri_taps[0])),
            _mm_set1_epi16(i16::from(p.pri_taps[1])),
        ];
        let stp = [
            _mm_set1_epi16(i16::from(p.sec_taps[0])),
            _mm_set1_epi16(i16::from(p.sec_taps[1])),
        ];
        let z = _mm_setzero_si128();
        let c8 = _mm_set1_epi16(8);
        let ld = |off: usize| {
            if w8 {
                load_u8x8_i16(&src[off..])
            } else {
                load_u8x4_i16(&src[off..])
            }
        };
        for i in 0..h {
            let rb = base + i * stride;
            let c = rb as isize;
            let x = ld(rb);
            let mut sum = z;
            let mut mx = x;
            let mut mn = x;
            for k in 0..2 {
                let p0 = ld((c - po[k]) as usize);
                let p1 = ld((c + po[k]) as usize);
                mx = _mm_max_epi16(mx, _mm_max_epi16(p0, p1));
                mn = _mm_min_epi16(mn, _mm_min_epi16(p0, p1));
                if p.pri_str != 0 {
                    let cp = _mm_add_epi16(
                        av1_cdef_constrain_x8(_mm_sub_epi16(p0, x), pri_thr, pri_adj),
                        av1_cdef_constrain_x8(_mm_sub_epi16(p1, x), pri_thr, pri_adj),
                    );
                    sum = _mm_add_epi16(sum, _mm_mullo_epi16(pt[k], cp));
                }
                for o in so[k] {
                    let s0 = ld((c - o) as usize);
                    let s1 = ld((c + o) as usize);
                    mx = _mm_max_epi16(mx, _mm_max_epi16(s0, s1));
                    mn = _mm_min_epi16(mn, _mm_min_epi16(s0, s1));
                    if p.sec_str != 0 {
                        let cs = _mm_add_epi16(
                            av1_cdef_constrain_x8(_mm_sub_epi16(s0, x), sec_thr, sec_adj),
                            av1_cdef_constrain_x8(_mm_sub_epi16(s1, x), sec_thr, sec_adj),
                        );
                        sum = _mm_add_epi16(sum, _mm_mullo_epi16(stp[k], cs));
                    }
                }
            }
            let bias = _mm_add_epi16(c8, _mm_cmpgt_epi16(z, sum));
            let delta = _mm_srai_epi16::<4>(_mm_add_epi16(sum, bias));
            let out = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(x, delta), mn), mx);
            if w8 {
                store_i16_u8x8(&mut dst[rb..], out);
            } else {
                store_i16_u8x4(&mut dst[rb..], out);
            }
        }
    }

    /// AVX2 implementation of [`crate::av1_intra_smooth_u8`].
    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_intra_smooth_u8_avx2(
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
        if !scalar::av1_rect_fits(dst.len(), stride, w, h) {
            return;
        }
        if w < 8 || (w & 7) != 0 {
            scalar::av1_intra_smooth_u8(dst, stride, above, left, wx, wy, mode);
            return;
        }
        let bl = i32::from(left[h - 1]);
        let tr = i32::from(above[w - 1]);
        let c256 = _mm256_set1_epi32(256);
        let tr_v = _mm256_set1_epi32(tr);
        let ld8 = |s: &[u8]| {
            let b: [u8; 8] = s[..8].try_into().unwrap();
            _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_ne_bytes(b)))
        };
        let st8 = |d: &mut [u8], v: __m256i| {
            let p16 = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            store_i16_u8x8(d, p16);
        };
        match mode {
            Av1SmoothMode::Both => {
                if wx.len() < w || wy.len() < h {
                    return;
                }
                for j in (0..w).step_by(8) {
                    let av = ld8(&above[j..]);
                    let sx = ld8(&wx[j..]);
                    let isx_tr = _mm256_mullo_epi32(_mm256_sub_epi32(c256, sx), tr_v);
                    for i in 0..h {
                        let sy = i32::from(wy[i]);
                        let base =
                            _mm256_add_epi32(isx_tr, _mm256_set1_epi32((256 - sy) * bl + 256));
                        let sp = _mm256_add_epi32(
                            base,
                            _mm256_add_epi32(
                                _mm256_mullo_epi32(av, _mm256_set1_epi32(sy)),
                                _mm256_mullo_epi32(sx, _mm256_set1_epi32(i32::from(left[i]))),
                            ),
                        );
                        st8(&mut dst[i * stride + j..], _mm256_srli_epi32::<9>(sp));
                    }
                }
            }
            Av1SmoothMode::Vert => {
                if wy.len() < h {
                    return;
                }
                for j in (0..w).step_by(8) {
                    let av = ld8(&above[j..]);
                    for (i, &wyi) in wy[..h].iter().enumerate() {
                        let sy = i32::from(wyi);
                        let sp = _mm256_add_epi32(
                            _mm256_mullo_epi32(av, _mm256_set1_epi32(sy)),
                            _mm256_set1_epi32((256 - sy) * bl + 128),
                        );
                        st8(&mut dst[i * stride + j..], _mm256_srli_epi32::<8>(sp));
                    }
                }
            }
            Av1SmoothMode::Horiz => {
                if wx.len() < w {
                    return;
                }
                for j in (0..w).step_by(8) {
                    let sx = ld8(&wx[j..]);
                    let isx_tr = _mm256_add_epi32(
                        _mm256_mullo_epi32(_mm256_sub_epi32(c256, sx), tr_v),
                        _mm256_set1_epi32(128),
                    );
                    for (i, &lv) in left.iter().enumerate() {
                        let sp = _mm256_add_epi32(
                            isx_tr,
                            _mm256_mullo_epi32(sx, _mm256_set1_epi32(i32::from(lv))),
                        );
                        st8(&mut dst[i * stride + j..], _mm256_srli_epi32::<8>(sp));
                    }
                }
            }
        }
    }

    /// AVX2 implementation of [`crate::av1_intra_paeth_u8`].
    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_intra_paeth_u8_avx2(
        dst: &mut [u8],
        stride: usize,
        above: &[u8],
        left: &[u8],
        tl: u8,
    ) {
        let w = above.len();
        let h = left.len();
        if !scalar::av1_rect_fits(dst.len(), stride, w, h) {
            return;
        }
        if w < 8 || (w & 7) != 0 {
            scalar::av1_intra_paeth_u8(dst, stride, above, left, tl);
            return;
        }
        let tli = i16::from(tl);
        let tl_v = _mm_set1_epi16(tli);
        for j in (0..w).step_by(8) {
            let av = load_u8x8_i16(&above[j..]);
            let a_minus_tl = _mm_sub_epi16(av, tl_v);
            let pl = _mm_abs_epi16(a_minus_tl);
            for (i, &lu) in left.iter().enumerate() {
                let li = i16::from(lu);
                let l_minus_tl = li - tli;
                let lv = _mm_set1_epi16(li);
                let pt = _mm_set1_epi16(l_minus_tl.abs());
                let ptl = _mm_abs_epi16(_mm_add_epi16(a_minus_tl, _mm_set1_epi16(l_minus_tl)));
                let not_l = _mm_or_si128(_mm_cmpgt_epi16(pl, pt), _mm_cmpgt_epi16(pl, ptl));
                let not_t = _mm_cmpgt_epi16(pt, ptl);
                let t_or_tl = _mm_blendv_epi8(av, tl_v, not_t);
                let out = _mm_blendv_epi8(lv, t_or_tl, not_l);
                store_i16_u8x8(&mut dst[i * stride + j..], out);
            }
        }
    }

    #[cfg(target_feature = "sse2")]
    #[cold]
    #[inline(never)]
    fn av1_cdf4_step_cold<const UPDATE: bool>(
        cdf: &mut [u16; 5],
        range: u32,
        val: u32,
    ) -> (usize, u32, u32) {
        scalar::av1_cdf4_step::<UPDATE>(cdf, range, val)
    }

    /// Inline SSE2 implementation of [`crate::av1_cdf4_step`].
    #[cfg(target_feature = "sse2")]
    #[inline(always)]
    pub(crate) fn av1_cdf4_step_sse2<const UPDATE: bool>(
        cdf: &mut [u16; 5],
        range: u32,
        val: u32,
    ) -> (usize, u32, u32) {
        let rng = range & 0xFFFF;
        if (rng & 0x8000) == 0 {
            return av1_cdf4_step_cold::<UPDATE>(cdf, range, val);
        }
        let v_in = val & 0xFFFF;
        // SAFETY: This function is compiled only under `#[cfg(target_feature = "sse2")]`,
        // so all SSE2 intrinsics are guaranteed available. `cdf` has 5 `u16` elements
        // (10 bytes), so unaligned 8-byte `_mm_loadl_epi64`/`_mm_storel_epi64` stay in
        // bounds, and lane 3 of both `df` and `lt_p` is zero so `cdf[3]` is preserved.
        unsafe {
            let top = _mm_set1_epi16(i16::MIN);
            let c = _mm_loadl_epi64(cdf.as_ptr().cast());
            let f = _mm_subs_epu16(top, c);
            // `a = (f >> 6) << 6` in `0..=0x8000` for lanes 0..3, zero in lanes 3..8.
            // With `r = rng >> 8 = 128 + r_lo` (`r_lo in 0..=127`),
            // `((r * g) >> 1) = 64 * g + ((r_lo * g) >> 1) = a + mulhi(a, r_lo << 9)`,
            // exact for all `g in 0..=512` (including `c == 0`) with no wrap fixup.
            let a = _mm_and_si128(f, _mm_setr_epi16(-64, -64, -64, 0, 0, 0, 0, 0));
            let r_lo9 = _mm_shufflelo_epi16::<0>(_mm_cvtsi32_si128(((rng & 0x7F00) << 1) as i32));
            let hi = _mm_mulhi_epu16(a, r_lo9);
            // Fold `^ 0x8000` and `+ min_p` into `a` in parallel with `pmulhuw`; lanes 3..8
            // hold `i16::MIN` so `cmpgt(v_signed, v_in_s)` is guaranteed 0 there.
            let base_s = _mm_add_epi16(
                a,
                _mm_setr_epi16(
                    i16::MIN + 12,
                    i16::MIN + 8,
                    i16::MIN + 4,
                    i16::MIN,
                    i16::MIN,
                    i16::MIN,
                    i16::MIN,
                    i16::MIN,
                ),
            );
            let v_signed = _mm_add_epi16(hi, base_s);
            let v_in_s = _mm_shufflelo_epi16::<0>(_mm_cvtsi32_si128((v_in ^ 0x8000) as i32));
            let lt = _mm_cmpgt_epi16(v_signed, v_in_s);
            let mask = _mm_movemask_epi8(lt) as u32;
            let tz = (mask + 1).trailing_zeros();
            let sym = (tz >> 1) as usize;
            let v = _mm_xor_si128(v_signed, top);
            // `pq = [rng, v0, v1, v2]`; logical right shift by `tz * 8` (0/16/32/48) places
            // `prev` in bits 0..16 and `cur` in bits 16..32 (0 when `sym == 3`).
            let pq = ((_mm_cvtsi128_si64(v) as u64) << 16) | u64::from(rng);
            let pair = (pq >> (tz << 3)) as u32;
            let prev = pair & 0xFFFF;
            let cur = pair >> 16;
            if UPDATE {
                let keep3 = _mm_setr_epi16(-1, -1, -1, 0, 0, 0, 0, 0);
                let count = cdf[4];
                let rate = 5 + i32::from(count.min(32) >> 4);
                let rv = _mm_cvtsi32_si128(rate);
                let c_lo = _mm_sub_epi16(c, _mm_srl_epi16(c, rv));
                let df = _mm_and_si128(_mm_srl_epi16(f, rv), keep3);
                let c_hi = _mm_add_epi16(c, df);
                let diff = _mm_xor_si128(c_lo, c_hi);
                // Prefix-AND lanes 0..3 in XMM (lane 3 stays 0) so non-monotonic CDFs also
                // match `i < sym` without a GPR->table->XMM round-trip.
                let lt_p = _mm_and_si128(
                    _mm_and_si128(lt, _mm_shufflelo_epi16::<0b11_01_00_00>(lt)),
                    _mm_shufflelo_epi16::<0b11_00_00_00>(lt),
                );
                let cn = _mm_xor_si128(c_hi, _mm_and_si128(diff, lt_p));
                _mm_storel_epi64(cdf.as_mut_ptr().cast(), cn);
                cdf[4] = count + u16::from(count < 32);
            }
            (sym, prev, cur)
        }
    }

    /// Branchless SSE2 implementation of [`crate::av1_cdf_step`] for `5..=17`-symbol CDFs.
    #[cfg(target_feature = "sse2")]
    #[inline]
    pub(crate) fn av1_cdf_step_sse2(
        cdf: &mut [u16],
        range: u32,
        val: u32,
        update: bool,
    ) -> (usize, u32, u32) {
        const PREFIX_MASK: [[i16; 8]; 9] = [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [-1, 0, 0, 0, 0, 0, 0, 0],
            [-1, -1, 0, 0, 0, 0, 0, 0],
            [-1, -1, -1, 0, 0, 0, 0, 0],
            [-1, -1, -1, -1, 0, 0, 0, 0],
            [-1, -1, -1, -1, -1, 0, 0, 0],
            [-1, -1, -1, -1, -1, -1, 0, 0],
            [-1, -1, -1, -1, -1, -1, -1, 0],
            [-1, -1, -1, -1, -1, -1, -1, -1],
        ];
        #[inline(always)]
        fn extract_pair(lo: u64, hi: u64, prev0: u32, sym: usize, lim: usize) -> (u32, u32) {
            use core::hint::select_unpredictable;
            let pq0 = (lo << 16) | u64::from(prev0);
            let pq1 = (hi << 16) | (lo >> 48);
            let sh = ((sym & 3) * 16) as u32;
            let p_q = select_unpredictable(sym >= 4, pq1, pq0);
            let c_q = select_unpredictable(sym >= 4, hi, lo);
            let prev =
                select_unpredictable(sym == 8, (hi >> 48) as u32, ((p_q >> sh) as u32) & 0xFFFF);
            let cur = select_unpredictable(sym == lim, 0, ((c_q >> sh) as u32) & 0xFFFF);
            (prev, cur)
        }
        let len = cdf.len();
        let rng = range & 0xFFFF;
        if !(6..=18).contains(&len) || (rng & 0x8000) == 0 {
            return scalar::av1_cdf_step(cdf, range, val, update);
        }
        let n = len - 1;
        let m = n - 1; // 4..=16
        let v_in = val & 0xFFFF;
        // SAFETY: Compiled only under `#[cfg(target_feature = "sse2")]`. Every `_mm_loadu_si128`
        // / `_mm_storeu_si128` targets `PREFIX_MASK` (16 bytes) or a `cdf` range guarded by
        // `len >= 8` (offset 0) or `len >= 16` (offset 8). Every `_mm_loadl_epi64` /
        // `_mm_storel_epi64` is guarded by `len >= 6` (offset 0) or `len >= 12` (offset 8).
        // Raw pointers are derived fresh per access with no aliasing slice reborrow, and
        // `cdf[n]` is written after vector stores.
        unsafe {
            let top = _mm_set1_epi16(i16::MIN);
            let qmask = _mm_set1_epi16(-64);
            let r_lo9 = _mm_set1_epi16(((rng & 0x7F00) << 1) as i16);
            let v_in_s = _mm_set1_epi16((v_in ^ 0x8000) as i16);
            let step = _mm_setr_epi16(0, 4, 8, 12, 16, 20, 24, 28);
            let min_s0 = _mm_sub_epi16(_mm_set1_epi16(i16::MIN + (4 * m) as i16), step);

            let c0 = if len >= 8 {
                _mm_loadu_si128(cdf.as_ptr().cast())
            } else {
                let base = _mm_loadl_epi64(cdf.as_ptr().cast());
                if m == 5 {
                    _mm_insert_epi16::<4>(base, i32::from(cdf[4]))
                } else {
                    base
                }
            };
            let f0 = _mm_subs_epu16(top, c0);
            let a0 = _mm_and_si128(f0, qmask);
            let vs0 = _mm_add_epi16(_mm_mulhi_epu16(a0, r_lo9), _mm_add_epi16(a0, min_s0));
            let m0 = _mm_movemask_epi8(_mm_cmpgt_epi16(vs0, v_in_s)) as u32;

            if m <= 8 {
                let mask = m0 & ((1u32 << (2 * m)) - 1);
                let sym = ((mask + 1).trailing_zeros() >> 1) as usize;
                let v0 = _mm_xor_si128(vs0, top);
                let lo = _mm_cvtsi128_si64(v0) as u64;
                let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(v0)) as u64;
                let (prev, cur) = extract_pair(lo, hi, rng, sym, m);
                if update {
                    let count = cdf[n];
                    let rate = 5 + i32::from(count.min(32) >> 4);
                    let rv = _mm_cvtsi32_si128(rate);
                    let c_lo = _mm_sub_epi16(c0, _mm_srl_epi16(c0, rv));
                    let c_hi = _mm_add_epi16(c0, _mm_srl_epi16(f0, rv));
                    let lt_m = _mm_loadu_si128(PREFIX_MASK[sym].as_ptr().cast());
                    let upd = _mm_xor_si128(c_hi, _mm_and_si128(_mm_xor_si128(c_lo, c_hi), lt_m));
                    let new_count = count + u16::from(count < 32);
                    if len >= 8 {
                        let keep = _mm_loadu_si128(PREFIX_MASK[m].as_ptr().cast());
                        let mut cn = _mm_xor_si128(c0, _mm_and_si128(_mm_xor_si128(upd, c0), keep));
                        if len == 8 {
                            cn = _mm_insert_epi16::<7>(cn, i32::from(new_count));
                            _mm_storeu_si128(cdf.as_mut_ptr().cast(), cn);
                        } else {
                            _mm_storeu_si128(cdf.as_mut_ptr().cast(), cn);
                            cdf[n] = new_count;
                        }
                    } else {
                        _mm_storel_epi64(cdf.as_mut_ptr().cast(), upd);
                        if m == 5 {
                            cdf[4] = _mm_extract_epi16::<4>(upd) as u16;
                        }
                        cdf[n] = new_count;
                    }
                }
                return (sym, prev, cur);
            }

            // `m in 9..=16`, so `len >= 11` and `m_hi in 1..=8`.
            let m_hi = m - 8;
            let c1 = if len >= 16 {
                _mm_loadu_si128(cdf.as_ptr().add(8).cast())
            } else if len >= 12 {
                let base = _mm_loadl_epi64(cdf.as_ptr().add(8).cast());
                if m_hi == 5 {
                    _mm_insert_epi16::<4>(base, i32::from(cdf[12]))
                } else {
                    base
                }
            } else {
                _mm_cvtsi32_si128(i32::from(cdf[8]))
            };
            let f1 = _mm_subs_epu16(top, c1);
            let (sym, prev, cur) = if m0 != 0xFFFF {
                let s = ((m0 + 1).trailing_zeros() >> 1) as usize;
                let v0 = _mm_xor_si128(vs0, top);
                let lo = _mm_cvtsi128_si64(v0) as u64;
                let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(v0)) as u64;
                let (p, c) = extract_pair(lo, hi, rng, s, 8);
                (s, p, c)
            } else {
                let a1 = _mm_and_si128(f1, qmask);
                let min_s1 = _mm_sub_epi16(_mm_set1_epi16(i16::MIN + (4 * m_hi) as i16), step);
                let vs1 = _mm_add_epi16(_mm_mulhi_epu16(a1, r_lo9), _mm_add_epi16(a1, min_s1));
                let m1 = (_mm_movemask_epi8(_mm_cmpgt_epi16(vs1, v_in_s)) as u32)
                    & ((1u32 << (2 * m_hi)) - 1);
                let s_hi = ((m1 + 1).trailing_zeros() >> 1) as usize;
                let v0_7 = (_mm_extract_epi16::<7>(vs0) as u32) ^ 0x8000;
                let v1 = _mm_xor_si128(vs1, top);
                let lo = _mm_cvtsi128_si64(v1) as u64;
                let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(v1)) as u64;
                let (p, c) = extract_pair(lo, hi, v0_7, s_hi, m_hi);
                (8 + s_hi, p, c)
            };
            if update {
                let count = cdf[n];
                let rate = 5 + i32::from(count.min(32) >> 4);
                let rv = _mm_cvtsi32_si128(rate);
                let lo0 = _mm_sub_epi16(c0, _mm_srl_epi16(c0, rv));
                let hi1 = _mm_add_epi16(c1, _mm_srl_epi16(f1, rv));
                let (cn0, upd1) = if sym < 8 {
                    let lt0 = _mm_loadu_si128(PREFIX_MASK[sym].as_ptr().cast());
                    let hi0 = _mm_add_epi16(c0, _mm_srl_epi16(f0, rv));
                    (
                        _mm_xor_si128(hi0, _mm_and_si128(_mm_xor_si128(lo0, hi0), lt0)),
                        hi1,
                    )
                } else {
                    let lt1 = _mm_loadu_si128(PREFIX_MASK[sym - 8].as_ptr().cast());
                    let lo1 = _mm_sub_epi16(c1, _mm_srl_epi16(c1, rv));
                    (
                        lo0,
                        _mm_xor_si128(hi1, _mm_and_si128(_mm_xor_si128(lo1, hi1), lt1)),
                    )
                };
                _mm_storeu_si128(cdf.as_mut_ptr().cast(), cn0);
                if len >= 16 {
                    let keep1 = _mm_loadu_si128(PREFIX_MASK[m_hi].as_ptr().cast());
                    let cn1 = _mm_xor_si128(c1, _mm_and_si128(_mm_xor_si128(upd1, c1), keep1));
                    _mm_storeu_si128(cdf.as_mut_ptr().add(8).cast(), cn1);
                } else if len >= 12 {
                    let keep1 = _mm_loadu_si128(PREFIX_MASK[m_hi].as_ptr().cast());
                    let cn1 = _mm_xor_si128(c1, _mm_and_si128(_mm_xor_si128(upd1, c1), keep1));
                    _mm_storel_epi64(cdf.as_mut_ptr().add(8).cast(), cn1);
                    if m_hi == 5 {
                        cdf[12] = _mm_extract_epi16::<4>(upd1) as u16;
                    }
                } else {
                    cdf[8] = _mm_extract_epi16::<0>(upd1) as u16;
                }
                cdf[n] = count + u16::from(count < 32);
            }
            (sym, prev, cur)
        }
    }

    /// AVX2+BMI1 implementation of [`crate::av1_cdf_step`]: single-pass `__m256i`
    /// comparison and `vpblendvb` adaptation for `9..=16` entries (no `m0 != 0xFFFF`
    /// branch), `tzcnt` scan, and fused count store for `len == 8` / `len == 16`
    /// (avoiding partial-store STLF stalls on the next load).
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    pub(crate) fn av1_cdf_step_avx2(
        cdf: &mut [u16],
        range: u32,
        val: u32,
        update: bool,
    ) -> (usize, u32, u32) {
        use core::hint::select_unpredictable;
        // 16 `-1`s followed by 16 `0`s; slice starting at `16 - k` has `k` leading `-1`s.
        static PREFIX_SLIDE: [i16; 32] = [
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
        ];
        #[inline(always)]
        fn extract_pair(lo: u64, hi: u64, prev0: u32, sym: usize, lim: usize) -> (u32, u32) {
            let pq0 = (lo << 16) | u64::from(prev0);
            let pq1 = (hi << 16) | (lo >> 48);
            let sh = ((sym & 3) * 16) as u32;
            let p_q = select_unpredictable(sym >= 4, pq1, pq0);
            let c_q = select_unpredictable(sym >= 4, hi, lo);
            let prev =
                select_unpredictable(sym == 8, (hi >> 48) as u32, ((p_q >> sh) as u32) & 0xFFFF);
            let cur = select_unpredictable(sym == lim, 0, ((c_q >> sh) as u32) & 0xFFFF);
            (prev, cur)
        }
        let len = cdf.len();
        let rng = range & 0xFFFF;
        if !(6..=18).contains(&len) || (rng & 0x8000) == 0 {
            return scalar::av1_cdf_step(cdf, range, val, update);
        }
        let n = len - 1;
        let m = n - 1; // 4..=16
        let v_in = val & 0xFFFF;
        // SAFETY: `avx2` and `bmi1` are enabled on this function. All `PREFIX_SLIDE` loads
        // read `16` or `32` bytes at offset `16 - k` for `k in 0..=16` (within 32 `i16`s).
        // Every `cdf` load/store is guarded by `len` (`>= 6`, `>= 8`, `>= 12`, or `>= 16`),
        // unaligned, with fresh pointers and no aliasing slice reborrow.
        unsafe {
            if m <= 8 {
                let top = _mm_set1_epi16(i16::MIN);
                let qmask = _mm_set1_epi16(-64);
                let r_lo9 = _mm_set1_epi16(((rng & 0x7F00) << 1) as i16);
                let v_in_s = _mm_set1_epi16((v_in ^ 0x8000) as i16);
                let step = _mm_setr_epi16(0, 4, 8, 12, 16, 20, 24, 28);
                let min_s = _mm_sub_epi16(_mm_set1_epi16(i16::MIN + (4 * m) as i16), step);
                let c0 = if len >= 8 {
                    _mm_loadu_si128(cdf.as_ptr().cast())
                } else {
                    let base = _mm_loadl_epi64(cdf.as_ptr().cast());
                    if m == 5 {
                        _mm_insert_epi16::<4>(base, i32::from(cdf[4]))
                    } else {
                        base
                    }
                };
                let f0 = _mm_subs_epu16(top, c0);
                let a0 = _mm_and_si128(f0, qmask);
                let vs0 = _mm_add_epi16(_mm_mulhi_epu16(a0, r_lo9), _mm_add_epi16(a0, min_s));
                let m0 = _mm_movemask_epi8(_mm_cmpgt_epi16(vs0, v_in_s)) as u32;
                let mask = m0 & ((1u32 << (2 * m)) - 1);
                let sym = (_tzcnt_u32(!mask) >> 1) as usize;
                let v0 = _mm_xor_si128(vs0, top);
                let lo = _mm_cvtsi128_si64(v0) as u64;
                let hi = _mm_extract_epi64::<1>(v0) as u64;
                let (prev, cur) = extract_pair(lo, hi, rng, sym, m);
                if update {
                    let count = cdf[n];
                    let new_count = count + u16::from(count < 32);
                    let rv = _mm_cvtsi32_si128(5 + i32::from(count.min(32) >> 4));
                    let c_lo = _mm_sub_epi16(c0, _mm_srl_epi16(c0, rv));
                    let c_hi = _mm_add_epi16(c0, _mm_srl_epi16(f0, rv));
                    let lt_m = _mm_loadu_si128(PREFIX_SLIDE.as_ptr().add(16 - sym).cast());
                    let upd = _mm_blendv_epi8(c_hi, c_lo, lt_m);
                    if len >= 8 {
                        let keep = _mm_loadu_si128(PREFIX_SLIDE.as_ptr().add(16 - m).cast());
                        let mut cn = _mm_blendv_epi8(c0, upd, keep);
                        if len == 8 {
                            cn = _mm_insert_epi16::<7>(cn, i32::from(new_count));
                            _mm_storeu_si128(cdf.as_mut_ptr().cast(), cn);
                        } else {
                            _mm_storeu_si128(cdf.as_mut_ptr().cast(), cn);
                            cdf[n] = new_count;
                        }
                    } else {
                        _mm_storel_epi64(cdf.as_mut_ptr().cast(), upd);
                        if m == 5 {
                            cdf[4] = _mm_extract_epi16::<4>(upd) as u16;
                        }
                        cdf[n] = new_count;
                    }
                }
                return (sym, prev, cur);
            }

            // `m in 9..=16`, `len in 11..=18`.
            let m_hi = m - 8;
            let c = if len >= 16 {
                _mm256_loadu_si256(cdf.as_ptr().cast())
            } else {
                let c0 = _mm_loadu_si128(cdf.as_ptr().cast());
                let c1 = if len >= 12 {
                    let base = _mm_loadl_epi64(cdf.as_ptr().add(8).cast());
                    if m_hi == 5 {
                        _mm_insert_epi16::<4>(base, i32::from(cdf[12]))
                    } else {
                        base
                    }
                } else {
                    _mm_cvtsi32_si128(i32::from(cdf[8]))
                };
                _mm256_set_m128i(c1, c0)
            };
            let top = _mm256_set1_epi16(i16::MIN);
            let qmask = _mm256_set1_epi16(-64);
            let r_lo9 = _mm256_set1_epi16(((rng & 0x7F00) << 1) as i16);
            let v_in_s = _mm256_set1_epi16((v_in ^ 0x8000) as i16);
            let step =
                _mm256_setr_epi16(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
            let min_s = _mm256_sub_epi16(_mm256_set1_epi16(i16::MIN + (4 * m) as i16), step);
            let f = _mm256_subs_epu16(top, c);
            let a = _mm256_and_si256(f, qmask);
            let vs = _mm256_add_epi16(_mm256_mulhi_epu16(a, r_lo9), _mm256_add_epi16(a, min_s));
            let raw_m = _mm256_movemask_epi8(_mm256_cmpgt_epi16(vs, v_in_s)) as u32;
            let mask = raw_m & (u32::MAX >> (32 - 2 * m));
            let sym = (_tzcnt_u32(!mask) >> 1) as usize;
            let v = _mm256_xor_si256(vs, top);
            let v0 = _mm256_castsi256_si128(v);
            let v1 = _mm256_extracti128_si256::<1>(v);
            let lo0 = _mm_cvtsi128_si64(v0) as u64;
            let hi0 = _mm_extract_epi64::<1>(v0) as u64;
            let lo1 = _mm_cvtsi128_si64(v1) as u64;
            let hi1 = _mm_extract_epi64::<1>(v1) as u64;
            let in_hi = sym >= 8;
            let lo = select_unpredictable(in_hi, lo1, lo0);
            let hi = select_unpredictable(in_hi, hi1, hi0);
            let p0 = select_unpredictable(in_hi, (hi0 >> 48) as u32, rng);
            let s_loc = select_unpredictable(in_hi, sym.wrapping_sub(8), sym);
            let lim = select_unpredictable(in_hi, m_hi, 8);
            let (prev, cur) = extract_pair(lo, hi, p0, s_loc, lim);
            if update {
                let count = cdf[n];
                let new_count = count + u16::from(count < 32);
                let rv = _mm_cvtsi32_si128(5 + i32::from(count.min(32) >> 4));
                let c_lo = _mm256_sub_epi16(c, _mm256_srl_epi16(c, rv));
                let c_hi = _mm256_add_epi16(c, _mm256_srl_epi16(f, rv));
                let lt_m = _mm256_loadu_si256(PREFIX_SLIDE.as_ptr().add(16 - sym).cast());
                let upd = _mm256_blendv_epi8(c_hi, c_lo, lt_m);
                let keep = _mm256_loadu_si256(PREFIX_SLIDE.as_ptr().add(16 - m).cast());
                let mut cn = _mm256_blendv_epi8(c, upd, keep);
                if len >= 16 {
                    if len == 16 {
                        cn = _mm256_insert_epi16::<15>(cn, new_count as i16);
                        _mm256_storeu_si256(cdf.as_mut_ptr().cast(), cn);
                    } else {
                        _mm256_storeu_si256(cdf.as_mut_ptr().cast(), cn);
                        cdf[n] = new_count;
                    }
                } else {
                    _mm_storeu_si128(cdf.as_mut_ptr().cast(), _mm256_castsi256_si128(cn));
                    let cn1 = _mm256_extracti128_si256::<1>(cn);
                    if len >= 12 {
                        _mm_storel_epi64(cdf.as_mut_ptr().add(8).cast(), cn1);
                        if m_hi == 5 {
                            cdf[12] = _mm_extract_epi16::<4>(cn1) as u16;
                        }
                    } else {
                        cdf[8] = _mm_extract_epi16::<0>(cn1) as u16;
                    }
                    cdf[n] = new_count;
                }
            }
            (sym, prev, cur)
        }
    }

    /// Hybrid GPR+XMM 4-symbol packed-CDF step: keeps the `range`/`dif` critical path on
    /// GPRs with BMI1 `bextr`, `lzcnt`, and BMI2 `shlx`/`bzhi`, while pinning the dual-lane
    /// `[raw, top - raw]` CDF adaptation in XMM registers (via `pure, nomem` `asm!` so LLVM
    /// does not scalarize it back onto GPRs and spill in the AC loop).
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn av1_step_packed4_avx2<const UPDATE: bool>(
        cdf: &mut u64,
        dif: &mut u64,
        rng: &mut u32,
        cnt: &mut i32,
        consts: (__m128i, __m128i, __m128i, __m128i),
    ) -> usize {
        use core::hint::select_unpredictable;
        let raw = *cdf;
        let (upd0, delta) = if UPDATE {
            let (xd, xt, xi, x5) = consts;
            let u0: u64;
            let dl: u64;
            // SAFETY: Pure register-only AVX integer instructions (no memory access, no
            // stack use, flags preserved); `avx2` is enabled on this function.
            unsafe {
                core::arch::asm!(
                    "vmovq {r}, {raw}",
                    "vpsrlq {rt}, {r}, 62",
                    "vpaddq {rt}, {rt}, {x5}",
                    "vpsubq {p}, {xt}, {r}",
                    "vpunpcklqdq {p}, {r}, {p}",
                    "vpsrlq {p}, {p}, {rt}",
                    "vpand {p}, {p}, {xd}",
                    "vpsrldq {rt}, {p}, 8",
                    "vpaddq {rt}, {rt}, {p}",
                    "vpsubq {p}, {r}, {p}",
                    "vpsrlq {r}, {r}, 5",
                    "vpandn {r}, {r}, {xi}",
                    "vpaddq {p}, {p}, {r}",
                    "vmovq {u0}, {p}",
                    "vmovq {dl}, {rt}",
                    raw = in(reg) raw,
                    xd = in(xmm_reg) xd,
                    xt = in(xmm_reg) xt,
                    xi = in(xmm_reg) xi,
                    x5 = in(xmm_reg) x5,
                    r = out(xmm_reg) _,
                    rt = out(xmm_reg) _,
                    p = out(xmm_reg) _,
                    u0 = lateout(reg) u0,
                    dl = lateout(reg) dl,
                    options(pure, nomem, nostack, preserves_flags)
                );
            }
            (u0, dl)
        } else {
            (0, 0)
        };
        let r0 = *rng;
        let val = (*dif >> 48) as u32;
        let g = (raw >> 6) & scalar::AV1_PCDF4_G_MASK;
        let p = g
            .wrapping_mul(u64::from(r0 >> 8))
            .wrapping_add(scalar::AV1_PCDF4_MIN_P2);
        let v0 = _bextr_u64(p, 1, 16) as u32;
        let v1 = _bextr_u64(p, 21, 16) as u32;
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
        let bits = (_lzcnt_u32(nr) ^ 16) & 15;
        *rng = nr.wrapping_shl(bits);
        *dif = dif.wrapping_sub(u64::from(cur) << 48).wrapping_shl(bits);
        *cnt -= bits as i32;
        let sym = u32::from(b0) + u32::from(b1) + u32::from(b2);
        if UPDATE {
            *cdf = upd0.wrapping_add(_bzhi_u64(delta, sym * 20));
        }
        sym as usize
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn av1_decode_coeffs_2d_avx2_inner<const UPDATE: bool, const DIAG: bool>(
        msac: &mut crate::Av1MsacState,
        data: &[u8],
        cdfs: crate::Av1Coeffs2dCdfs<'_>,
        bufs: crate::Av1Coeffs2dBufs<'_>,
        scan: &[u32],
        p: crate::Av1Coeffs2dParams,
    ) -> Option<crate::Av1Coeffs2dOut> {
        let consts = (
            _mm_set1_epi64x(scalar::AV1_PCDF4_D_MASK as i64),
            _mm_set1_epi64x(scalar::AV1_PCDF4_TOP_ALL as i64),
            _mm_set1_epi64x((1u64 << 58) as i64),
            _mm_set1_epi64x(5),
        );
        let step = |c: &mut u64, d: &mut u64, r: &mut u32, n: &mut i32| {
            av1_step_packed4_avx2::<UPDATE>(c, d, r, n, consts)
        };
        let sum_dc = |s: &[u8]| scalar::av1_sum_dc_ctx_scalar(s);
        let cdf_step = |c: &mut [u16], r: u32, v: u32, u: bool| av1_cdf_step_avx2(c, r, v, u);
        scalar::av1_decode_coeffs_2d_core::<UPDATE, DIAG, _, _, _>(
            msac,
            data,
            cdfs,
            bufs,
            scan,
            p,
            (step, sum_dc, cdf_step),
        )
    }

    #[repr(C, align(64))]
    struct Av1AcConsts {
        g_mask: u64,
        min_p2: u64,
        zero: u64,
        m8: u64,
        m7: u64,
        m1: u64,
        d_mask: u64,
        top_all: u64,
        inc_bit: u64,
        five: u64,
    }

    static AV1_AC_CONSTS: Av1AcConsts = Av1AcConsts {
        g_mask: scalar::AV1_PCDF4_G_MASK,
        min_p2: scalar::AV1_PCDF4_MIN_P2,
        zero: 0,
        m8: 0x8888_8888_8888_8888,
        m7: 0x7777_7777_7777_7777,
        m1: 0x1111_1111_1111_1111,
        d_mask: scalar::AV1_PCDF4_D_MASK,
        top_all: scalar::AV1_PCDF4_TOP_ALL,
        inc_bit: 1u64 << 58,
        five: 5,
    };

    /// # Safety
    /// Caller must ensure `(6..=10).contains(&cdf.len())`.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn av1_cdf_step_le8_u_avx2(cdf: &mut [u16], rng: u32, val: u32) -> (usize, u32, u32) {
        use core::hint::select_unpredictable;
        static PREFIX_SLIDE: [i16; 24] = [
            -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        static MIN_S_SLIDE: [i16; 16] = [
            i16::MIN + 32,
            i16::MIN + 28,
            i16::MIN + 24,
            i16::MIN + 20,
            i16::MIN + 16,
            i16::MIN + 12,
            i16::MIN + 8,
            i16::MIN + 4,
            i16::MIN,
            i16::MIN,
            i16::MIN,
            i16::MIN,
            i16::MIN,
            i16::MIN,
            i16::MIN,
            i16::MIN,
        ];
        let len = cdf.len();
        let n = len - 1;
        let m = n - 1; // 4..=8
        // SAFETY: caller checked `len in 6..=10` so `m in 4..=8` and `8 - m in 0..=4`;
        // all `PREFIX_SLIDE`/`MIN_S_SLIDE` 16B loads stay in bounds; `cdf` loads/stores
        // are unaligned and guarded by `len >= 8` or `len >= 6`.
        unsafe {
            let ptr = cdf.as_mut_ptr();
            let top = _mm_set1_epi16(i16::MIN);
            let qmask = _mm_set1_epi16(-64);
            let r_lo9 = _mm_set1_epi16(((rng & 0x7F00) << 1) as i16);
            let v_in_s = _mm_set1_epi16(((val & 0xFFFF) ^ 0x8000) as i16);
            let min_s = _mm_loadu_si128(MIN_S_SLIDE.as_ptr().add(8 - m).cast());
            let c0 = if len >= 8 {
                _mm_loadu_si128(ptr.cast())
            } else {
                let base = _mm_loadl_epi64(ptr.cast());
                if m == 5 {
                    _mm_insert_epi16::<4>(base, i32::from(*ptr.add(4)))
                } else {
                    base
                }
            };
            let f0 = _mm_subs_epu16(top, c0);
            let a0 = _mm_and_si128(f0, qmask);
            let vs0 = _mm_add_epi16(_mm_mulhi_epu16(a0, r_lo9), _mm_add_epi16(a0, min_s));
            let m0 = _mm_movemask_epi8(_mm_cmpgt_epi16(vs0, v_in_s)) as u32;
            let mask = m0 & ((1u32 << (2 * m)) - 1);
            let sym = (_tzcnt_u32(!mask) >> 1) as usize;
            let v0 = _mm_xor_si128(vs0, top);
            let lo = _mm_cvtsi128_si64(v0) as u64;
            let hi = _mm_extract_epi64::<1>(v0) as u64;
            let pq0 = (lo << 16) | u64::from(rng);
            let pq1 = (hi << 16) | (lo >> 48);
            let sh = ((sym & 3) * 16) as u32;
            let p_q = select_unpredictable(sym >= 4, pq1, pq0);
            let c_q = select_unpredictable(sym >= 4, hi, lo);
            let prev =
                select_unpredictable(sym == 8, (hi >> 48) as u32, ((p_q >> sh) as u32) & 0xFFFF);
            let cur = select_unpredictable(sym == m, 0, ((c_q >> sh) as u32) & 0xFFFF);
            let count = *ptr.add(n);
            let new_count = count + u16::from(count < 32);
            let rv = _mm_cvtsi32_si128(5 + i32::from(count.min(32) >> 4));
            let c_lo = _mm_sub_epi16(c0, _mm_srl_epi16(c0, rv));
            let c_hi = _mm_add_epi16(c0, _mm_srl_epi16(f0, rv));
            let lt_m = _mm_loadu_si128(PREFIX_SLIDE.as_ptr().add(8 - sym).cast());
            let upd = _mm_blendv_epi8(c_hi, c_lo, lt_m);
            if len >= 8 {
                let keep = _mm_loadu_si128(PREFIX_SLIDE.as_ptr().add(8 - m).cast());
                let mut cn = _mm_blendv_epi8(c0, upd, keep);
                if len == 8 {
                    cn = _mm_insert_epi16::<7>(cn, i32::from(new_count));
                    _mm_storeu_si128(ptr.cast(), cn);
                } else {
                    _mm_storeu_si128(ptr.cast(), cn);
                    *ptr.add(n) = new_count;
                }
            } else {
                _mm_storel_epi64(ptr.cast(), upd);
                if m == 5 {
                    *ptr.add(4) = _mm_extract_epi16::<4>(upd) as u16;
                }
                *ptr.add(n) = new_count;
            }
            (sym, prev, cur)
        }
    }

    #[repr(C)]
    struct Av1AcDiagState {
        br_cdfs: *mut u64,
        data_ptr: *const u8,
        data_end: *const u8,
        eof_bits: i64,
        scan0_diag: u64,
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn av1_diag_golomb_ac_cold(
        msac: &mut crate::Av1MsacState,
        data: &[u8],
        coeffs16: &mut [i16; 1024],
        nz_done: &[u32],
        pos_mask: usize,
        dc_clear: Option<usize>,
        (sign, ac_q, dq_shift): (bool, i32, u32),
    ) -> Option<(i32, i32)> {
        let Some(v) = scalar::av1_read_golomb(msac, data) else {
            let mask = pos_mask & 0x3FF;
            for &rw in nz_done {
                coeffs16[(rw as usize) & mask] = 0;
            }
            if let Some(dc_pos) = dc_clear {
                coeffs16[dc_pos & 0x3FF] = 0;
            }
            return None;
        };
        let q = v & 0xFFFFF;
        let mag = (((q as u32) * (ac_q as u32)) & 0xFF_FFFF) >> dq_shift;
        let dq = (if sign { -(mag as i32) } else { mag as i32 }).clamp(-32768, 32767);
        Some((q, dq))
    }

    macro_rules! av1_ac_dc_diag_asm {
        ($st_ptr:expr, $dc_out:expr, $base_ptr:expr, $scan_ptr:expr, $scan_end:expr,
         $d0_init:expr, $e0_init:expr, $dif:expr, $rng:expr, $cnt:expr, $nz_ptr:expr) => {
                core::arch::asm!(
                    "push rbx",
                    "push rbp",
                    "push rdx",
                    "vmovq xmm15, rax",
                    "mov rbx, rcx",
                    "xor ebp, ebp",
                    "shl r13d, 16",
                    "vpxor xmm8, xmm8, xmm8",
                    "vmovq xmm9, r8",
                    "vpxor xmm10, xmm10, xmm10",
                    "vmovq xmm4, qword ptr [rip + {k} + 48]",
                    "vmovq xmm5, qword ptr [rip + {k} + 56]",
                    "vmovq xmm6, qword ptr [rip + {k} + 64]",
                    "vmovq xmm7, qword ptr [rip + {k} + 72]",
                    "cmp rbx, [rsp]",
                    "je 9f",
                    ".p2align 4",
                    "2:",
                    "sub rbx, 4",
                    "mov r8d, [rbx]",
                    "test r8d, 0x40000000",
                    "jnz 5f",
                    "3:",
                    "mov ecx, r8d",
                    "shr ecx, 14",
                    "and ecx, 0x3c",
                    "shrx rax, rbp, rcx",
                    "and eax, 7",
                    "mov edx, r8d",
                    "shr edx, 21",
                    "and edx, 31",
                    "add eax, edx",
                    // Single GPR load + vmovq (no cross-domain STLF, no false cmove dep).
                    "mov r10, [rdi + rax*8]",
                    "vmovq xmm0, r10",
                    "vmovd xmm11, r8d",
                    "vmovd xmm12, ecx",
                    "shr r10, 6",
                    "and r10, qword ptr [rip + {k}]",
                    "mov ecx, r13d",
                    "shr ecx, 24",
                    "imul r10, rcx",
                    "vpsrlq xmm1, xmm0, 62",
                    "vpaddq xmm1, xmm1, xmm7",
                    "vpsubq xmm2, xmm5, xmm0",
                    "vpsrlq xmm2, xmm2, xmm1",
                    "vpsrlq xmm3, xmm0, xmm1",
                    "vpand xmm2, xmm2, xmm4",
                    "vpand xmm3, xmm3, xmm4",
                    "vpaddq xmm2, xmm2, xmm3",
                    "vpsubq xmm3, xmm0, xmm3",
                    "vpsrlq xmm0, xmm0, 5",
                    "vpandn xmm0, xmm0, xmm6",
                    "vpaddq xmm3, xmm3, xmm0",
                    "add r10, qword ptr [rip + {k} + 8]",
                    "mov r9d, r13d",
                    "shr r9d, 16",
                    "mov ecx, 0x1001",
                    "bextr rdx, r10, rcx",
                    "mov ecx, 0x1015",
                    "bextr r8, r10, rcx",
                    "shr r10, 41",
                    "movzx r10d, r10w",
                    "mov rcx, r12",
                    "shr rcx, 48",
                    "sub r9d, edx",
                    "mov r13d, edx",
                    "sub r13d, r8d",
                    "xor r11d, r11d",
                    "cmp ecx, edx",
                    "cmovb r9d, r13d",
                    "cmovb edx, r8d",
                    "setb r11b",
                    "mov r13d, r8d",
                    "sub r13d, r10d",
                    "cmp ecx, r10d",
                    "cmovb r13d, r10d",
                    "cmovb r10d, dword ptr [rip + {k} + 16]",
                    "adc r11d, 0",
                    "cmp ecx, r8d",
                    "cmovae r13d, r9d",
                    "cmovb edx, r10d",
                    "adc r11d, 0",
                    "lzcnt ecx, r13d",
                    "shlx r13d, r13d, ecx",
                    "lea r8d, [r11 + r11*4]",
                    "shl r8d, 2",
                    "vmovq r9, xmm2",
                    "vmovq r10, xmm3",
                    "bzhi r9, r9, r8",
                    "add r10, r9",
                    "mov [rdi + rax*8], r10",
                    "and ecx, 15",
                    "shl rdx, 48",
                    "sub r12, rdx",
                    "shlx r12, r12, rcx",
                    "sub r14d, ecx",
                    "vmovd ecx, xmm12",
                    "vmovd r8d, xmm11",
                    "shlx rdx, r11, rcx",
                    "or rsi, rdx",
                    "test r14d, r14d",
                    "js 6f",
                    "7:",
                    "cmp r11d, 3",
                    "je 4f",
                    "8:",
                    "and r8d, 0x1fffff",
                    "mov edx, r11d",
                    "shl edx, 24",
                    "or r8d, edx",
                    "mov [r15], r8d",
                    "cmp r11d, 1",
                    "sbb rdx, rdx",
                    "lea r15, [r15 + rdx*4 + 4]",
                    "cmp rbx, [rsp]",
                    "jne 2b",
                    // Fused DC decode (base[0]) + optional DC coeff_br.
                    "9:",
                    "mov r10, [rdi]",
                    "vmovq xmm0, r10",
                    "shr r10, 6",
                    "and r10, qword ptr [rip + {k}]",
                    "mov ecx, r13d",
                    "shr ecx, 24",
                    "imul r10, rcx",
                    "vpsrlq xmm1, xmm0, 62",
                    "vpaddq xmm1, xmm1, xmm7",
                    "vpsubq xmm2, xmm5, xmm0",
                    "vpsrlq xmm2, xmm2, xmm1",
                    "vpsrlq xmm3, xmm0, xmm1",
                    "vpand xmm2, xmm2, xmm4",
                    "vpand xmm3, xmm3, xmm4",
                    "vpaddq xmm2, xmm2, xmm3",
                    "vpsubq xmm3, xmm0, xmm3",
                    "vpsrlq xmm0, xmm0, 5",
                    "vpandn xmm0, xmm0, xmm6",
                    "vpaddq xmm3, xmm3, xmm0",
                    "add r10, qword ptr [rip + {k} + 8]",
                    "mov r9d, r13d",
                    "shr r9d, 16",
                    "mov ecx, 0x1001",
                    "bextr rdx, r10, rcx",
                    "mov ecx, 0x1015",
                    "bextr r8, r10, rcx",
                    "shr r10, 41",
                    "movzx r10d, r10w",
                    "mov rcx, r12",
                    "shr rcx, 48",
                    "sub r9d, edx",
                    "mov r13d, edx",
                    "sub r13d, r8d",
                    "xor r11d, r11d",
                    "cmp ecx, edx",
                    "cmovb r9d, r13d",
                    "cmovb edx, r8d",
                    "setb r11b",
                    "mov r13d, r8d",
                    "sub r13d, r10d",
                    "cmp ecx, r10d",
                    "cmovb r13d, r10d",
                    "cmovb r10d, dword ptr [rip + {k} + 16]",
                    "adc r11d, 0",
                    "cmp ecx, r8d",
                    "cmovae r13d, r9d",
                    "cmovb edx, r10d",
                    "adc r11d, 0",
                    "lzcnt ecx, r13d",
                    "shlx r13d, r13d, ecx",
                    "lea r8d, [r11 + r11*4]",
                    "shl r8d, 2",
                    "vmovq r9, xmm2",
                    "vmovq r10, xmm3",
                    "bzhi r9, r9, r8",
                    "add r10, r9",
                    "mov [rdi], r10",
                    "and ecx, 15",
                    "shl rdx, 48",
                    "sub r12, rdx",
                    "shlx r12, r12, rcx",
                    "sub r14d, ecx",
                    "test r14d, r14d",
                    "jns 92f",
                    "call 20f",
                    "92:",
                    "cmp r11d, 3",
                    "jne 95f",
                    "vmovq r9, xmm15",
                    "test dword ptr [r9 + 32], 1",
                    "jz 93f",
                    "vmovq rax, xmm9",
                    "add rax, rsi",
                    "vpextrq rdx, xmm9, 1",
                    "jmp 94f",
                    "93:",
                    "vpextrq rax, xmm9, 1",
                    "vmovq rdx, xmm10",
                    "94:",
                    "mov ecx, eax",
                    "and ecx, 0xf",
                    "shr eax, 4",
                    "and eax, 0xf",
                    "add ecx, eax",
                    "shr edx, 4",
                    "and edx, 0xf",
                    "add ecx, edx",
                    "inc ecx",
                    "shr ecx, 1",
                    "cmp ecx, 6",
                    "mov eax, 6",
                    "cmovae ecx, eax",
                    "mov rax, [r9]",
                    "lea rax, [rax + rcx*8]",
                    "call 40f",
                    "lea r11d, [rax + 3]",
                    "95:",
                    "mov eax, r11d",
                    "shr r13d, 16",
                    "add rsp, 8",
                    "pop rbp",
                    "pop rbx",
                    "jmp 99f",
                    // Out-of-line diagonal advance (preserves r8d).
                    "5:",
                    "vmovq rdx, xmm8",
                    "vmovq xmm0, rsi",
                    "vpunpcklqdq xmm8, xmm0, xmm8",
                    "vpsrldq xmm10, xmm9, 8",
                    "vpaddq xmm0, xmm0, xmm9",
                    "vpslldq xmm9, xmm0, 8",
                    "lea rbp, [rsi + rdx]",
                    "mov r9, rbp",
                    "shr r9, 4",
                    "add rbp, r9",
                    "shr rdx, 8",
                    "add rbp, rdx",
                    "mov r9, rbp",
                    "and r9, qword ptr [rip + {k} + 24]",
                    "mov rcx, r9",
                    "shr rcx, 3",
                    "sub r9, rcx",
                    "or rbp, r9",
                    "mov rcx, qword ptr [rip + {k} + 32]",
                    "and rbp, rcx",
                    "add rbp, qword ptr [rip + {k} + 40]",
                    "shr rbp, 1",
                    "and rbp, rcx",
                    "xor esi, esi",
                    "jmp 3b",
                    // Out-of-line hot-loop refill trampoline (20f preserves r8d, r11d).
                    "6:",
                    "call 20f",
                    "jmp 7b",
                    // Out-of-line AC coeff_br.
                    "4:",
                    "vpextrq rax, xmm9, 1",
                    "vmovq rdx, xmm10",
                    "vmovd ecx, xmm12",
                    "shrx rax, rax, rcx",
                    "mov r9d, eax",
                    "and r9d, 0xf",
                    "shr eax, 4",
                    "and eax, 0xf",
                    "add r9d, eax",
                    "shrx rdx, rdx, rcx",
                    "shr edx, 4",
                    "and edx, 0xf",
                    "add r9d, edx",
                    "inc r9d",
                    "shr r9d, 1",
                    "cmp r9d, 6",
                    "mov eax, 6",
                    "cmovae r9d, eax",
                    "test r8d, 0x20000000",
                    "mov eax, 7",
                    "mov edx, 14",
                    "cmovne eax, edx",
                    "add eax, r9d",
                    "vmovq r9, xmm15",
                    "mov r9, [r9]",
                    "lea rax, [r9 + rax*8]",
                    "call 40f",
                    "cmp eax, 12",
                    "jne 45f",
                    "vmovq r9, xmm15",
                    "or byte ptr [r9 + 32], 2",
                    "45:",
                    "vmovd ecx, xmm12",
                    "shlx rdx, rax, rcx",
                    "vmovq xmm0, rdx",
                    "vpor xmm9, xmm9, xmm0",
                    "lea r11d, [rax + 3]",
                    "vmovd r8d, xmm11",
                    "jmp 8b",
                    // Shared coeff_br subroutine: rax = br_ptr -> eax = add (0..=12).
                    "40:",
                    "vmovq xmm13, rax",
                    "mov r10, [rax]",
                    "xor eax, eax",
                    "42:",
                    "vmovq xmm0, r10",
                    "shr r10, 6",
                    "and r10, qword ptr [rip + {k}]",
                    "mov ecx, r13d",
                    "shr ecx, 24",
                    "imul r10, rcx",
                    "vpsrlq xmm1, xmm0, 62",
                    "vpaddq xmm1, xmm1, xmm7",
                    "vpsubq xmm2, xmm5, xmm0",
                    "vpsrlq xmm2, xmm2, xmm1",
                    "vpsrlq xmm3, xmm0, xmm1",
                    "vpand xmm2, xmm2, xmm4",
                    "vpand xmm3, xmm3, xmm4",
                    "vpaddq xmm2, xmm2, xmm3",
                    "vpsubq xmm3, xmm0, xmm3",
                    "vpsrlq xmm0, xmm0, 5",
                    "vpandn xmm0, xmm0, xmm6",
                    "vpaddq xmm3, xmm3, xmm0",
                    "add r10, qword ptr [rip + {k} + 8]",
                    "mov r9d, r13d",
                    "shr r9d, 16",
                    "mov ecx, 0x1001",
                    "bextr rdx, r10, rcx",
                    "mov ecx, 0x1015",
                    "bextr r8, r10, rcx",
                    "shr r10, 41",
                    "movzx r10d, r10w",
                    "mov rcx, r12",
                    "shr rcx, 48",
                    "sub r9d, edx",
                    "mov r13d, edx",
                    "sub r13d, r8d",
                    "xor r11d, r11d",
                    "cmp ecx, edx",
                    "cmovb r9d, r13d",
                    "cmovb edx, r8d",
                    "setb r11b",
                    "mov r13d, r8d",
                    "sub r13d, r10d",
                    "cmp ecx, r10d",
                    "cmovb r13d, r10d",
                    "cmovb r10d, dword ptr [rip + {k} + 16]",
                    "adc r11d, 0",
                    "cmp ecx, r8d",
                    "cmovae r13d, r9d",
                    "cmovb edx, r10d",
                    "adc r11d, 0",
                    "lzcnt ecx, r13d",
                    "shlx r13d, r13d, ecx",
                    "lea r8d, [r11 + r11*4]",
                    "shl r8d, 2",
                    "vmovq r9, xmm2",
                    "vmovq r10, xmm3",
                    "bzhi r9, r9, r8",
                    "add r10, r9",
                    "and ecx, 15",
                    "shl rdx, 48",
                    "sub r12, rdx",
                    "shlx r12, r12, rcx",
                    "sub r14d, ecx",
                    "add eax, r11d",
                    "test r14d, r14d",
                    "jns 43f",
                    "push rax",
                    "push r10",
                    "call 20f",
                    "pop r10",
                    "pop rax",
                    "43:",
                    "cmp r11d, 3",
                    "jne 44f",
                    "cmp eax, 12",
                    "jb 42b",
                    "44:",
                    "vmovq rdx, xmm13",
                    "mov [rdx], r10",
                    "ret",
                    // Refill subroutine (cnt in -15..=-1); clobbers rax, rcx, rdx, r9, r10.
                    "20:",
                    "vmovq r9, xmm15",
                    "mov ecx, 48",
                    "sub ecx, r14d",
                    "mov rax, [r9 + 8]",
                    "mov rdx, [r9 + 16]",
                    "sub rdx, rax",
                    "cmp rdx, 8",
                    "jb 21f",
                    "mov r10, [rax]",
                    "bswap r10",
                    "not r10",
                    "mov edx, ecx",
                    "shr edx, 3",
                    "add rax, rdx",
                    "mov [r9 + 8], rax",
                    "shl edx, 3",
                    "add r14d, edx",
                    "mov eax, 64",
                    "sub eax, edx",
                    "mov rdx, -1",
                    "shlx rdx, rdx, rax",
                    "and r10, rdx",
                    "mov eax, 64",
                    "sub eax, ecx",
                    "shrx r10, r10, rax",
                    "or r12, r10",
                    "ret",
                    "21:",
                    "mov edx, ecx",
                    "shr edx, 3",
                    "xor r10d, r10d",
                    "push rdx",
                    "push rcx",
                    "22:",
                    "test edx, edx",
                    "jz 23f",
                    "shl r10, 8",
                    "cmp rax, [r9 + 16]",
                    "jae 24f",
                    "movzx ecx, byte ptr [rax]",
                    "not cl",
                    "or r10, rcx",
                    "inc rax",
                    "jmp 25f",
                    "24:",
                    "add qword ptr [r9 + 24], 8",
                    "or r10, 0xff",
                    "25:",
                    "dec edx",
                    "jmp 22b",
                    "23:",
                    "pop rcx",
                    "pop rdx",
                    "mov [r9 + 8], rax",
                    "shl edx, 3",
                    "add r14d, edx",
                    "sub ecx, edx",
                    "shlx r10, r10, rcx",
                    "or r12, r10",
                    "ret",
                    "99:",
                    k = sym AV1_AC_CONSTS,
                    in("rax") $st_ptr,
                    lateout("eax") $dc_out,
                    in("rdi") $base_ptr,
                    inout("rcx") $scan_ptr => _,
                    inout("rdx") $scan_end => _,
                    inout("rsi") $d0_init => _,
                    inout("r8") $e0_init => _,
                    inout("r12") $dif,
                    inout("r13d") $rng,
                    inout("r14d") $cnt,
                    inout("r15") $nz_ptr,
                    out("r9") _,
                    out("r10") _,
                    out("r11") _,
                    out("xmm0") _,
                    out("xmm1") _,
                    out("xmm2") _,
                    out("xmm3") _,
                    out("xmm4") _,
                    out("xmm5") _,
                    out("xmm6") _,
                    out("xmm7") _,
                    out("xmm8") _,
                    out("xmm9") _,
                    out("xmm10") _,
                    out("xmm11") _,
                    out("xmm12") _,
                    out("xmm13") _,
                    out("xmm15") _,
                );
        };
    }

    /// Direct AVX2+BMI1+BMI2+LZCNT entry for the hot `update_cdf && diag_h16` case.
    ///
    /// Uses a single zero-spill inline-asm AC+DC loop with:
    /// - single GPR CDF load + `vmovq` (no cross-domain STLF, no false `cmove` dep),
    ///   pre-subtracted `nr0/nr1/nr2` in parallel with `cmp`, and early CDF store before `dif` renorm;
    /// - `rng << 16` kept in `r13d` so `lzcnt` + `shlx` drops `and ecx, 15` off the
    ///   `rng` critical path;
    /// - inline `coeff_br` (shared between AC and DC) and inline refill (with EOF tail),
    ///   plus fused DC decode returning `dc_level` directly in `eax`.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(crate) fn av1_decode_coeffs_2d_avx2_diag_u(
        msac: &mut crate::Av1MsacState,
        data: &[u8],
        cdfs: crate::Av1Coeffs2dCdfs<'_>,
        bufs: crate::Av1Coeffs2dBufs<'_>,
        scan: &[u32],
        p: crate::Av1Coeffs2dParams,
    ) -> Option<crate::Av1Coeffs2dOut> {
        use core::hint::select_unpredictable;
        if !scalar::av1_coeffs_2d_valid(msac, scan, p) || !(3..=12).contains(&cdfs.eob_pt.len()) {
            return None;
        }
        if msac.byte_pos > data.len() || msac.eof_bits > i64::MAX - (1 << 20) {
            return av1_decode_coeffs_2d_avx2_inner::<true, true>(msac, data, cdfs, bufs, scan, p);
        }
        let mut dif = msac.dif;
        let mut rng = msac.range;
        let mut cnt = msac.cnt;
        let mut byte_pos = msac.byte_pos;
        let mut eof_bits = msac.eof_bits;
        let area = scan.len();
        let nz = bufs.nz;
        let coeffs16 = bufs.coeffs16;

        macro_rules! maybe_refill {
            () => {
                if cnt < 0 {
                    let (nd, nc) =
                        scalar::av1_msac_refill(data, &mut byte_pos, &mut eof_bits, dif, cnt);
                    dif = nd;
                    cnt = nc;
                }
            };
        }

        // Decode `eob_pt`, `eob_extra`, and trailing literal bits.
        let eob_pt = {
            let (sym, prev, cur) = if (6..=10).contains(&cdfs.eob_pt.len()) {
                // SAFETY: `cdfs.eob_pt.len()` was just verified to be in `6..=10`.
                unsafe { av1_cdf_step_le8_u_avx2(cdfs.eob_pt, rng, (dif >> 48) as u32) }
            } else {
                av1_cdf_step_avx2(cdfs.eob_pt, rng, (dif >> 48) as u32, true)
            };
            let nr = prev.wrapping_sub(cur);
            let bits = (_lzcnt_u32(nr) ^ 16) & 15;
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
            let b0 = scalar::av1_step_bin::<true>(
                &mut cdfs.eob_extra[sh0],
                &mut dif,
                &mut rng,
                &mut cnt,
            );
            maybe_refill!();
            eob += usize::from(b0) << sh0;
            let mut lit = 0usize;
            for _ in 0..sh0 {
                let b = scalar::av1_step_bool(&mut dif, &mut rng, &mut cnt);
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
            let bits = (_lzcnt_u32(nr) ^ 16) & 15;
            rng = nr.wrapping_shl(bits);
            dif = dif.wrapping_sub(u64::from(cur) << 48).wrapping_shl(bits);
            cnt -= bits as i32;
            let count = cdf[3];
            let rate = 4 + u32::from(count >> 4).min(2);
            cdf[0] =
                select_unpredictable(b0, c0.wrapping_sub(c0 >> rate), c0.wrapping_add(f0 >> rate))
                    as u16;
            cdf[1] =
                select_unpredictable(b1, c1.wrapping_sub(c1 >> rate), c1.wrapping_add(f1 >> rate))
                    as u16;
            cdf[3] = count + u16::from(count < 32);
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
            let consts = (
                _mm_set1_epi64x(scalar::AV1_PCDF4_D_MASK as i64),
                _mm_set1_epi64x(scalar::AV1_PCDF4_TOP_ALL as i64),
                _mm_set1_epi64x((1u64 << 58) as i64),
                _mm_set1_epi64x(5),
            );
            let cdf = &mut cdfs.br[br_ctx];
            for _ in 0..4 {
                let br =
                    av1_step_packed4_avx2::<true>(cdf, &mut dif, &mut rng, &mut cnt, consts) as i32;
                maybe_refill!();
                eob_level += br;
                if br < 3 {
                    break;
                }
            }
        }

        let ac_end: usize;
        let dc_level: i32;
        let mut ac_has_golomb = false;
        let scan0 = scan[0];
        if eob == 1 {
            ac_end = 0;
            dc_level = eob_level;
        } else {
            ac_has_golomb = eob_level > 14;
            let eob_r4 = (eob_entry >> 14) & 0x3C;
            let d0_init = (eob_level.min(3) as u64) << eob_r4;
            let e0_init = ((eob_level - 3).max(0) as u64) << eob_r4;
            nz[0] = (eob_entry & 0x1F_FFFF) | ((eob_level as u32) << 24);
            // SAFETY: `1 <= c_last < area <= 1024`, so `scan[1..c_last]` has length `0..=1022`,
            // `nz.add(1)` + at most 1022 iterations only writes `nz[1..=1022]` and ends at
            // `<= nz.add(1023)`. `byte_pos <= data.len()` and `eof_bits <= i64::MAX - (1 << 20)`
            // (prior steps consume < 256 bits; this block consumes < 77_000 bits).
            // `ctx = (m & 7) + (bo & 31) <= 38 < 42` (and `0` for DC / initial `prev_ctx`)
            // indexes `cdfs.base: &mut [u64; 42]`; `br_ctx = min(bm, 6) + (0 | 7 | 14) <= 20 < 21`
            // indexes `cdfs.br: &mut [u64; 21]`. `data_ptr` is read only when
            // `data_end - data_ptr >= 8` (8B) or `< data_end` (1B). `rbx`, `rbp`, and `rsp`
            // are restored symmetrically on exit.
            unsafe {
                let scan_end = scan.as_ptr().add(1);
                let scan_ptr = scan.as_ptr().add(c_last);
                let data_base = data.as_ptr();
                let mut st = Av1AcDiagState {
                    br_cdfs: cdfs.br.as_mut_ptr(),
                    data_ptr: data_base.add(byte_pos),
                    data_end: data_base.add(data.len()),
                    eof_bits,
                    scan0_diag: u64::from((scan0 >> 30) & 1),
                };
                let nz_base = nz.as_mut_ptr();
                let mut nz_ptr = nz_base.add(1);
                let base_ptr = cdfs.base.as_mut_ptr();
                let st_ptr: *mut Av1AcDiagState = &mut st;
                let dc_out: u32;
                av1_ac_dc_diag_asm!(
                    st_ptr, dc_out, base_ptr, scan_ptr, scan_end, d0_init, e0_init, dif, rng, cnt,
                    nz_ptr
                );
                byte_pos = st.data_ptr.offset_from(data_base) as usize;
                eof_bits = st.eof_bits;
                ac_end = nz_ptr.offset_from(nz_base) as usize;
                dc_level = dc_out as i32;
                ac_has_golomb |= (st.scan0_diag & 2) != 0;
            }
        }

        let dc_pos = (scan0 & 0x3FF) as usize;
        let dq_shift = u32::from(p.dq_shift);
        let dc_q = i32::from(p.dc_q);
        let ac_q = i32::from(p.ac_q);
        let rect = p.rect_scale;
        let mut cul_level = 0i32;
        let mut dc_bits = 0u8;
        let has_dc = dc_level != 0;

        if has_dc {
            let ds = scalar::av1_sum_dc_ctx_scalar(cdfs.above_ctx)
                + scalar::av1_sum_dc_ctx_scalar(cdfs.left_ctx);
            let ctx = usize::from(ds < 0) + (usize::from(ds > 0) << 1);
            let sign =
                scalar::av1_step_bin::<true>(&mut cdfs.dc_sign[ctx], &mut dif, &mut rng, &mut cnt);
            maybe_refill!();
            let mut q = dc_level;
            let mut dq = if q > 14 {
                *msac = crate::Av1MsacState {
                    dif,
                    range: rng,
                    cnt,
                    byte_pos,
                    eof_bits,
                };
                let v = scalar::av1_read_golomb(msac, data)?;
                dif = msac.dif;
                rng = msac.range;
                cnt = msac.cnt;
                byte_pos = msac.byte_pos;
                eof_bits = msac.eof_bits;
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
                    max_lp = max_lp.max(lp);
                    max_c = max_c.max(lp & 31);
                    let sign = scalar::av1_step_bool(&mut dif, &mut rng, &mut cnt);
                    maybe_refill!();
                    let mut dq = if q > 14 {
                        *msac = crate::Av1MsacState {
                            dif,
                            range: rng,
                            cnt,
                            byte_pos,
                            eof_bits,
                        };
                        let (nq, ndq) = av1_diag_golomb_ac_cold(
                            msac,
                            data,
                            coeffs16,
                            &nz[k + 1..ac_end],
                            0x3FF,
                            has_dc.then_some(dc_pos),
                            (sign, ac_q, dq_shift),
                        )?;
                        dif = msac.dif;
                        rng = msac.range;
                        cnt = msac.cnt;
                        byte_pos = msac.byte_pos;
                        eof_bits = msac.eof_bits;
                        q = nq;
                        ndq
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
        if !ac_has_golomb && !rect && dq_shift == 0 {
            // Fast path: all AC levels <= 14, non-rect-scaled, dq_shift == 0 (no golomb call).
            // When `cnt >= 2 * ac_end`, `av1_step_bool` (<= 2 bits/sym) cannot go negative,
            // preserving exact `cnt < 0` refill timing and `Av1MsacState` parity with scalar.
            if cnt >= (ac_end * 2) as i32 {
                for &w in nz[..ac_end].iter().rev() {
                    let pos = (w & 0x3FF) as usize;
                    let lp = ((w >> 10) as usize) & 0x7FF;
                    let q = (w >> 24) as i32;
                    max_lp = max_lp.max(lp);
                    max_c = max_c.max(lp & 31);
                    let sign = scalar::av1_step_bool(&mut dif, &mut rng, &mut cnt);
                    let mag = q * ac_q;
                    coeffs16[pos] = select_unpredictable(sign, -mag, mag) as i16;
                    cul_level += q;
                }
            } else {
                for &w in nz[..ac_end].iter().rev() {
                    let pos = (w & 0x3FF) as usize;
                    let lp = ((w >> 10) as usize) & 0x7FF;
                    let q = (w >> 24) as i32;
                    max_lp = max_lp.max(lp);
                    max_c = max_c.max(lp & 31);
                    let sign = scalar::av1_step_bool(&mut dif, &mut rng, &mut cnt);
                    maybe_refill!();
                    let mag = q * ac_q;
                    coeffs16[pos] = select_unpredictable(sign, -mag, mag) as i16;
                    cul_level += q;
                }
            }
        } else if rect {
            ac_signs!(true);
        } else {
            ac_signs!(false);
        }

        *msac = crate::Av1MsacState {
            dif,
            range: rng,
            cnt,
            byte_pos,
            eof_bits,
        };
        Some(crate::Av1Coeffs2dOut {
            ac_cnt: ac_end as u16,
            has_dc,
            max_nz_row: ((max_lp >> 6) + 1) as u8,
            max_nz_col: (max_c + 1) as u8,
            ctx_byte: (cul_level.min(63) as u8) | dc_bits,
        })
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn av1_dc_pred_sq_avx2<const N: usize>(dp: *const u8, stride: usize) -> u8 {
        // SAFETY: caller verified `dp - stride .. dp - stride + N` and
        // `dp + r * stride - 1` for `r in 0..N` are in bounds; `N` is 8 or 16.
        unsafe {
            let z = _mm_setzero_si128();
            let mut sum = if N == 8 {
                let a = _mm_loadl_epi64(dp.sub(stride).cast());
                _mm_cvtsi128_si32(_mm_sad_epu8(a, z)) as u32
            } else {
                let a = _mm_loadu_si128(dp.sub(stride).cast());
                let s = _mm_sad_epu8(a, z);
                (_mm_cvtsi128_si32(s) + _mm_extract_epi32::<2>(s)) as u32
            };
            let lp = dp.sub(1);
            if N == 8 {
                sum += u32::from(*lp)
                    + u32::from(*lp.add(stride))
                    + u32::from(*lp.add(2 * stride))
                    + u32::from(*lp.add(3 * stride))
                    + u32::from(*lp.add(4 * stride))
                    + u32::from(*lp.add(5 * stride))
                    + u32::from(*lp.add(6 * stride))
                    + u32::from(*lp.add(7 * stride));
                ((sum + 8) >> 4) as u8
            } else {
                for g in 0..4 {
                    let gp = lp.add(g * 4 * stride);
                    sum += u32::from(*gp)
                        + u32::from(*gp.add(stride))
                        + u32::from(*gp.add(2 * stride))
                        + u32::from(*gp.add(3 * stride));
                }
                ((sum + 16) >> 5) as u8
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn av1_idct8x8_dct_clear_avx2(
        cp: *mut i16,
        dp: *mut u8,
        stride: usize,
        nr: usize,
        nc: usize,
        dc_pred: Option<u8>,
    ) {
        macro_rules! tr8x8 {
            ($r:expr) => {{
                let [r0, r1, r2, r3, r4, r5, r6, r7] = $r;
                let a0 = _mm_unpacklo_epi16(r0, r1);
                let a1 = _mm_unpackhi_epi16(r0, r1);
                let a2 = _mm_unpacklo_epi16(r2, r3);
                let a3 = _mm_unpackhi_epi16(r2, r3);
                let a4 = _mm_unpacklo_epi16(r4, r5);
                let a5 = _mm_unpackhi_epi16(r4, r5);
                let a6 = _mm_unpacklo_epi16(r6, r7);
                let a7 = _mm_unpackhi_epi16(r6, r7);
                let b0 = _mm_unpacklo_epi32(a0, a2);
                let b1 = _mm_unpackhi_epi32(a0, a2);
                let b2 = _mm_unpacklo_epi32(a1, a3);
                let b3 = _mm_unpackhi_epi32(a1, a3);
                let b4 = _mm_unpacklo_epi32(a4, a6);
                let b5 = _mm_unpackhi_epi32(a4, a6);
                let b6 = _mm_unpacklo_epi32(a5, a7);
                let b7 = _mm_unpackhi_epi32(a5, a7);
                [
                    _mm_unpacklo_epi64(b0, b4),
                    _mm_unpackhi_epi64(b0, b4),
                    _mm_unpacklo_epi64(b1, b5),
                    _mm_unpackhi_epi64(b1, b5),
                    _mm_unpacklo_epi64(b2, b6),
                    _mm_unpackhi_epi64(b2, b6),
                    _mm_unpacklo_epi64(b3, b7),
                    _mm_unpackhi_epi64(b3, b7),
                ]
            }};
        }
        // SAFETY: `cp[0..64]` is valid (and zeroed outside `nr × nc`), and
        // `dp[0..7 * stride + 8]` is valid.
        unsafe {
            let z = _mm_setzero_si128();
            let z2 = _mm256_setzero_si256();
            let r0 = _mm_loadu_si128(cp.cast());
            let r1 = _mm_loadu_si128(cp.add(8).cast());
            let r2 = _mm_loadu_si128(cp.add(16).cast());
            let r3 = _mm_loadu_si128(cp.add(24).cast());
            _mm256_storeu_si256(cp.cast(), z2);
            _mm256_storeu_si256(cp.add(16).cast(), z2);
            let (r4, r5, r6, r7) = if nr > 4 {
                let a = _mm_loadu_si128(cp.add(32).cast());
                let b = _mm_loadu_si128(cp.add(40).cast());
                let c = _mm_loadu_si128(cp.add(48).cast());
                let d = _mm_loadu_si128(cp.add(56).cast());
                _mm256_storeu_si256(cp.add(32).cast(), z2);
                _mm256_storeu_si256(cp.add(48).cast(), z2);
                (a, b, c, d)
            } else {
                (z, z, z, z)
            };
            let mut v = tr8x8!([r0, r1, r2, r3, r4, r5, r6, r7]);
            av1_tx_x8::idct8_nz(&mut v, nc);
            let sh1 = _mm_set1_epi16(16384);
            for slot in &mut v {
                *slot = _mm_mulhrs_epi16(*slot, sh1);
            }
            let mut c = tr8x8!(v);
            av1_tx_x8::idct8_nz(&mut c, nr);
            let sh4 = _mm_set1_epi16(2048);
            if let Some(dc) = dc_pred {
                let dcv = _mm_set1_epi16(i16::from(dc));
                for k in 0..4 {
                    let rp0 = dp.add(k * 2 * stride);
                    let rp1 = rp0.add(stride);
                    let s0 = _mm_adds_epi16(dcv, _mm_mulhrs_epi16(c[k * 2], sh4));
                    let s1 = _mm_adds_epi16(dcv, _mm_mulhrs_epi16(c[k * 2 + 1], sh4));
                    let pk = _mm_packus_epi16(s0, s1);
                    _mm_storel_epi64(rp0.cast(), pk);
                    _mm_storel_epi64(rp1.cast(), _mm_srli_si128::<8>(pk));
                }
            } else {
                for k in 0..4 {
                    let rp0 = dp.add(k * 2 * stride);
                    let rp1 = rp0.add(stride);
                    let c0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(rp0.cast()));
                    let c1 = _mm_cvtepu8_epi16(_mm_loadl_epi64(rp1.cast()));
                    let s0 = _mm_adds_epi16(c0, _mm_mulhrs_epi16(c[k * 2], sh4));
                    let s1 = _mm_adds_epi16(c1, _mm_mulhrs_epi16(c[k * 2 + 1], sh4));
                    let pk = _mm_packus_epi16(s0, s1);
                    _mm_storel_epi64(rp0.cast(), pk);
                    _mm_storel_epi64(rp1.cast(), _mm_srli_si128::<8>(pk));
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn av1_idct16x16_dct_clear_avx2(
        cp: *mut i16,
        dp: *mut u8,
        stride: usize,
        nr: usize,
        nc: usize,
        dc_pred: Option<u8>,
    ) {
        // SAFETY: `cp[0..256]` is valid (and zeroed outside `nr × nc`), and
        // `dp[0..15 * stride + 16]` is valid.
        unsafe {
            let z16 = _mm256_setzero_si256();
            let z8 = _mm_setzero_si128();
            let sh2 = _mm256_set1_epi16(8192);
            let mut c = [z16; 16];
            if nr <= 8 {
                let mut v = [z8; 16];
                if nc <= 8 {
                    let mut b0 = [z8; 8];
                    for (k, slot) in b0.iter_mut().enumerate() {
                        let rp = cp.add(k * 16);
                        *slot = _mm_loadu_si128(rp.cast());
                        _mm_storeu_si128(rp.cast(), z8);
                    }
                    let t0 = transpose_8x8_i16(b0);
                    v[..8].copy_from_slice(&t0);
                } else {
                    let mut blk = [z16; 8];
                    for (k, slot) in blk.iter_mut().enumerate() {
                        let rp = cp.add(k * 16);
                        *slot = _mm256_loadu_si256(rp.cast());
                        _mm256_storeu_si256(rp.cast(), z16);
                    }
                    let t = transpose_8x8_i16_x2(blk);
                    for k in 0..8 {
                        v[k] = _mm256_castsi256_si128(t[k]);
                        v[8 + k] = _mm256_extracti128_si256::<1>(t[k]);
                    }
                }
                av1_tx_x8::idct16_nz(&mut v, nc);
                let pair: [__m256i; 8] = core::array::from_fn(|k| {
                    _mm256_mulhrs_epi16(_mm256_set_m128i(v[8 + k], v[k]), sh2)
                });
                let t = transpose_8x8_i16_x2(pair);
                c[..8].copy_from_slice(&t);
            } else {
                let mut v = [z16; 16];
                if nc <= 8 {
                    let mut b0 = [z16; 8];
                    for (k, slot) in b0.iter_mut().enumerate() {
                        let p0 = cp.add(k * 16);
                        let p1 = cp.add((8 + k) * 16);
                        let lo = _mm_loadu_si128(p0.cast());
                        let hi = _mm_loadu_si128(p1.cast());
                        _mm_storeu_si128(p0.cast(), z8);
                        _mm_storeu_si128(p1.cast(), z8);
                        *slot = _mm256_set_m128i(hi, lo);
                    }
                    v[..8].copy_from_slice(&transpose_8x8_i16_x2(b0));
                } else {
                    let mut b0 = [z16; 8];
                    let mut b1 = [z16; 8];
                    for k in 0..8 {
                        let p0 = cp.add(k * 16);
                        let p1 = cp.add((8 + k) * 16);
                        let r0 = _mm256_loadu_si256(p0.cast());
                        let r1 = _mm256_loadu_si256(p1.cast());
                        _mm256_storeu_si256(p0.cast(), z16);
                        _mm256_storeu_si256(p1.cast(), z16);
                        b0[k] = _mm256_permute2x128_si256::<0x20>(r0, r1);
                        b1[k] = _mm256_permute2x128_si256::<0x31>(r0, r1);
                    }
                    v[..8].copy_from_slice(&transpose_8x8_i16_x2(b0));
                    v[8..16].copy_from_slice(&transpose_8x8_i16_x2(b1));
                }
                av1_tx_x16::idct16_nz(&mut v, nc);
                for slot in &mut v {
                    *slot = _mm256_mulhrs_epi16(*slot, sh2);
                }
                let o0 = transpose_8x8_i16_x2([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
                let o1 =
                    transpose_8x8_i16_x2([v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]]);
                for k in 0..8 {
                    c[k] = _mm256_permute2x128_si256::<0x20>(o0[k], o1[k]);
                    c[8 + k] = _mm256_permute2x128_si256::<0x31>(o0[k], o1[k]);
                }
            }
            av1_tx_x16::idct16_nz(&mut c, nr);
            let sh4 = _mm256_set1_epi16(2048);
            if let Some(dc) = dc_pred {
                let dcv = _mm256_set1_epi16(i16::from(dc));
                for (i, &cv) in c.iter().enumerate() {
                    let s = _mm256_adds_epi16(dcv, _mm256_mulhrs_epi16(cv, sh4));
                    let pk = _mm256_packus_epi16(s, z16);
                    let out = _mm_unpacklo_epi64(
                        _mm256_castsi256_si128(pk),
                        _mm256_extracti128_si256::<1>(pk),
                    );
                    _mm_storeu_si128(dp.add(i * stride).cast(), out);
                }
            } else {
                for (i, &cv) in c.iter().enumerate() {
                    let rp = dp.add(i * stride);
                    let cur = _mm256_cvtepu8_epi16(_mm_loadu_si128(rp.cast()));
                    let s = _mm256_adds_epi16(cur, _mm256_mulhrs_epi16(cv, sh4));
                    let pk = _mm256_packus_epi16(s, z16);
                    let out = _mm_unpacklo_epi64(
                        _mm256_castsi256_si128(pk),
                        _mm256_extracti128_si256::<1>(pk),
                    );
                    _mm_storeu_si128(rp.cast(), out);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn av1_eob_pt_sq_avx2<const IS16: bool>(
        ptr: *mut u16,
        rng: u32,
        val: u32,
    ) -> (usize, u32, u32) {
        use core::hint::select_unpredictable;
        static PREFIX_SLIDE: [i16; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
        let m: usize = if IS16 { 8 } else { 6 };
        // SAFETY: `ptr` points to 8 (`!IS16`) or 10 (`IS16`) writable `u16`s; `sym <= m <= 8`.
        unsafe {
            let top = _mm_set1_epi16(i16::MIN);
            let qmask = _mm_set1_epi16(-64);
            let r_lo9 = _mm_set1_epi16(((rng & 0x7F00) << 1) as i16);
            let v_in_s = _mm_set1_epi16(((val & 0xFFFF) ^ 0x8000) as i16);
            let min_s = if IS16 {
                _mm_setr_epi16(
                    i16::MIN + 32,
                    i16::MIN + 28,
                    i16::MIN + 24,
                    i16::MIN + 20,
                    i16::MIN + 16,
                    i16::MIN + 12,
                    i16::MIN + 8,
                    i16::MIN + 4,
                )
            } else {
                _mm_setr_epi16(
                    i16::MIN + 24,
                    i16::MIN + 20,
                    i16::MIN + 16,
                    i16::MIN + 12,
                    i16::MIN + 8,
                    i16::MIN + 4,
                    i16::MIN,
                    i16::MIN,
                )
            };
            let c0 = _mm_loadu_si128(ptr.cast());
            let f0 = _mm_subs_epu16(top, c0);
            let a0 = _mm_and_si128(f0, qmask);
            let vs0 = _mm_add_epi16(_mm_mulhi_epu16(a0, r_lo9), _mm_add_epi16(a0, min_s));
            let m0 = _mm_movemask_epi8(_mm_cmpgt_epi16(vs0, v_in_s)) as u32;
            let mask = if IS16 { m0 } else { m0 & 0x0FFF };
            let sym = (_tzcnt_u32(!mask) >> 1) as usize;
            let v0 = _mm_xor_si128(vs0, top);
            let lo = _mm_cvtsi128_si64(v0) as u64;
            let hi = _mm_extract_epi64::<1>(v0) as u64;
            let pq0 = (lo << 16) | u64::from(rng);
            let pq1 = (hi << 16) | (lo >> 48);
            let sh = ((sym & 3) * 16) as u32;
            let p_q = select_unpredictable(sym >= 4, pq1, pq0);
            let c_q = select_unpredictable(sym >= 4, hi, lo);
            let prev = if IS16 {
                select_unpredictable(sym == 8, (hi >> 48) as u32, ((p_q >> sh) as u32) & 0xFFFF)
            } else {
                ((p_q >> sh) as u32) & 0xFFFF
            };
            let cur = select_unpredictable(sym == m, 0, ((c_q >> sh) as u32) & 0xFFFF);
            let count = if IS16 {
                *ptr.add(9)
            } else {
                _mm_extract_epi16::<7>(c0) as u16
            };
            let new_count = count + u16::from(count < 32);
            let rv = _mm_cvtsi32_si128(5 + i32::from(count.min(32) >> 4));
            let c_lo = _mm_sub_epi16(c0, _mm_srl_epi16(c0, rv));
            let c_hi = _mm_add_epi16(c0, _mm_srl_epi16(f0, rv));
            let lt_m = _mm_loadu_si128(PREFIX_SLIDE.as_ptr().add(8 - sym).cast());
            let upd = _mm_blendv_epi8(c_hi, c_lo, lt_m);
            if IS16 {
                _mm_storeu_si128(ptr.cast(), upd);
                *ptr.add(9) = new_count;
            } else {
                let cn = _mm_blend_epi16::<0xC0>(upd, c0);
                let cn = _mm_insert_epi16::<7>(cn, i32::from(new_count));
                _mm_storeu_si128(ptr.cast(), cn);
            }
            (sym, prev, cur)
        }
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(crate) fn av1_decode_txb_sq_u8_avx2(
        msac: &mut crate::Av1MsacState,
        data: &[u8],
        cdfs: crate::Av1TxbSqCdfs<'_>,
        (nz, coeffs16): (&mut [u32; 1024], &mut [i16; 1024]),
        plane: &mut [u8],
        scan: &[u32],
        p: crate::Av1TxbSqParams,
    ) -> Option<(u8, u8)> {
        use core::hint::select_unpredictable;
        if !scalar::av1_txb_sq_valid(msac, cdfs.eob_pt.len(), plane.len(), scan, p) {
            return None;
        }
        if msac.byte_pos > data.len() || msac.eof_bits > i64::MAX - (1 << 21) {
            return scalar::av1_decode_txb_sq_u8_dispatch(
                msac,
                data,
                cdfs,
                (nz, coeffs16),
                plane,
                scan,
                p,
            );
        }
        let is16 = p.log2 == 4;
        let area: usize = if is16 { 256 } else { 64 };
        let pos_mask: usize = area - 1;
        let ctx_mask: u32 = if is16 { u32::MAX } else { 0xFFFF };
        let count: usize = if p.pair_off != 0 { 2 } else { 1 };
        let mut dif = msac.dif;
        let mut rng = msac.range;
        let mut cnt = msac.cnt;
        let mut byte_pos = msac.byte_pos;
        let mut eof_bits = msac.eof_bits;
        let mut ctx_out = [0u8; 2];
        let stride = p.stride;
        let data_base = data.as_ptr();
        // SAFETY: one-past-the-end pointer of `data`.
        let data_end = unsafe { data_base.add(data.len()) };
        let scan0_diag = u64::from((scan[0] >> 30) & 1);
        let plane_base = plane.as_mut_ptr();
        let eob_pt_ptr = cdfs.eob_pt.as_mut_ptr();
        let base_ptr = cdfs.base.as_mut_ptr();
        let br_ptr = cdfs.br.as_mut_ptr();
        let nz_base = nz.as_mut_ptr();
        let cp_base = coeffs16.as_mut_ptr();

        macro_rules! maybe_refill {
            () => {
                if cnt < 0 {
                    let (nd, nc) =
                        scalar::av1_msac_refill(data, &mut byte_pos, &mut eof_bits, dif, cnt);
                    dif = nd;
                    cnt = nc;
                }
            };
        }

        for (idx, ctx_slot) in ctx_out.iter_mut().enumerate().take(count) {
            let off = p.off + if idx == 1 { p.pair_off } else { 0 };
            // SAFETY: `av1_txb_sq_valid` checked `off + (n-1)*stride + n <= plane.len()`
            // and `off >= stride` when `p.fast_dc`.
            let dp = unsafe { plane_base.add(off) };
            let a_w = p.above[idx] & ctx_mask;
            let l_w = p.left[idx] & ctx_mask;
            if p.read_skip {
                let az = 7 + usize::from(a_w != 0) + usize::from(l_w != 0);
                let skip = scalar::av1_step_bin::<true>(
                    &mut cdfs.txb_skip[az],
                    &mut dif,
                    &mut rng,
                    &mut cnt,
                );
                maybe_refill!();
                if skip {
                    if p.fast_dc {
                        // SAFETY: bounds checked by `av1_txb_sq_valid`.
                        unsafe {
                            if is16 {
                                let v = av1_dc_pred_sq_avx2::<16>(dp, stride);
                                av1_fill_rect_u8_avx2(dp, stride, 16, 16, v);
                            } else {
                                let v = av1_dc_pred_sq_avx2::<8>(dp, stride);
                                av1_fill_rect_u8_avx2(dp, stride, 8, 8, v);
                            }
                        }
                    }
                    *ctx_slot = 0;
                    continue;
                }
            }

            // `eob_pt` (fixed len 8 for 8x8, 10 for 16x16).
            let eob_pt = {
                // SAFETY: `av1_txb_sq_valid` verified `eob_pt.len() == 8` or `10`.
                let (sym, prev, cur) = unsafe {
                    if is16 {
                        av1_eob_pt_sq_avx2::<true>(eob_pt_ptr, rng, (dif >> 48) as u32)
                    } else {
                        av1_eob_pt_sq_avx2::<false>(eob_pt_ptr, rng, (dif >> 48) as u32)
                    }
                };
                let nr = prev.wrapping_sub(cur);
                let bits = (_lzcnt_u32(nr) ^ 16) & 15;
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
                let sh0 = eob_pt - 3; // <= 6 since eob_pt <= 9
                let b0 = scalar::av1_step_bin::<true>(
                    &mut cdfs.eob_extra[sh0],
                    &mut dif,
                    &mut rng,
                    &mut cnt,
                );
                maybe_refill!();
                eob += usize::from(b0) << sh0;
                let mut lit = 0usize;
                for _ in 0..sh0 {
                    let b = scalar::av1_step_bool(&mut dif, &mut rng, &mut cnt);
                    maybe_refill!();
                    lit = (lit << 1) | usize::from(b);
                }
                eob += lit;
            }
            if eob == 0 || eob > area {
                return None;
            }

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
                let bits = (_lzcnt_u32(nr) ^ 16) & 15;
                rng = nr.wrapping_shl(bits);
                dif = dif.wrapping_sub(u64::from(cur) << 48).wrapping_shl(bits);
                cnt -= bits as i32;
                let count_c = cdf[3];
                let rate = 4 + u32::from(count_c >> 4).min(2);
                cdf[0] = select_unpredictable(
                    b0,
                    c0.wrapping_sub(c0 >> rate),
                    c0.wrapping_add(f0 >> rate),
                ) as u16;
                cdf[1] = select_unpredictable(
                    b1,
                    c1.wrapping_sub(c1 >> rate),
                    c1.wrapping_add(f1 >> rate),
                ) as u16;
                cdf[3] = count_c + u16::from(count_c < 32);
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
                let consts = (
                    _mm_set1_epi64x(scalar::AV1_PCDF4_D_MASK as i64),
                    _mm_set1_epi64x(scalar::AV1_PCDF4_TOP_ALL as i64),
                    _mm_set1_epi64x((1u64 << 58) as i64),
                    _mm_set1_epi64x(5),
                );
                // SAFETY: `br_ctx in {0, 7, 14} < 21`.
                let cdf = unsafe { &mut *br_ptr.add(br_ctx) };
                for _ in 0..4 {
                    let br =
                        av1_step_packed4_avx2::<true>(cdf, &mut dif, &mut rng, &mut cnt, consts)
                            as i32;
                    maybe_refill!();
                    eob_level += br;
                    if br < 3 {
                        break;
                    }
                }
            }

            let dc_q = i32::from(p.dc_q[idx]);
            let ac_q = i32::from(p.ac_q[idx]);
            // Branchless SWAR `dc_sign` context over packed `above` + `left` bytes
            // (zeroed upper bytes for 8x8 contribute `0` after subtracting 16).
            let dc_sign_ctx = || -> usize {
                let w = u64::from(a_w) | (u64::from(l_w) << 32);
                let biased = ((w >> 6) & 0x0303_0303_0303_0303) ^ 0x0202_0202_0202_0202;
                let ds = ((biased.wrapping_mul(0x0101_0101_0101_0101) >> 56) as i32) - 16;
                usize::from(ds < 0) + (usize::from(ds > 0) << 1)
            };

            if eob == 1 {
                let sign = scalar::av1_step_bin::<true>(
                    &mut cdfs.dc_sign[dc_sign_ctx()],
                    &mut dif,
                    &mut rng,
                    &mut cnt,
                );
                maybe_refill!();
                let mut q = eob_level;
                let mut dc_bits = 0u8;
                let dq = if q > 14 {
                    *msac = crate::Av1MsacState {
                        dif,
                        range: rng,
                        cnt,
                        byte_pos,
                        eof_bits,
                    };
                    let v = scalar::av1_read_golomb(msac, data)?;
                    dif = msac.dif;
                    rng = msac.range;
                    cnt = msac.cnt;
                    byte_pos = msac.byte_pos;
                    eof_bits = msac.eof_bits;
                    if v > 0 {
                        dc_bits = if sign { 0xC0 } else { 0x40 };
                    }
                    q = v & 0xFFFFF;
                    let mag = ((q as u32) * (dc_q as u32)) & 0xFF_FFFF;
                    (if sign { -(mag as i32) } else { mag as i32 }).clamp(-32768, 32767)
                } else {
                    dc_bits = if sign { 0xC0 } else { 0x40 };
                    let mag = q * dc_q;
                    select_unpredictable(sign, -mag, mag)
                };
                *ctx_slot = (q.min(63) as u8) | dc_bits;
                let r0 = (dq * 2896 + 2048) >> 12;
                let r1 = if is16 { (r0 + 2) >> 2 } else { (r0 + 1) >> 1 };
                let dc = (((r1 * 2896 + 2048) >> 12) + 8) >> 4;
                // SAFETY: bounds checked by `av1_txb_sq_valid`.
                unsafe {
                    if p.fast_dc {
                        if is16 {
                            let b = av1_dc_pred_sq_avx2::<16>(dp, stride);
                            av1_fill_rect_u8_avx2(
                                dp,
                                stride,
                                16,
                                16,
                                (i32::from(b) + dc).clamp(0, 255) as u8,
                            );
                        } else {
                            let b = av1_dc_pred_sq_avx2::<8>(dp, stride);
                            av1_fill_rect_u8_avx2(
                                dp,
                                stride,
                                8,
                                8,
                                (i32::from(b) + dc).clamp(0, 255) as u8,
                            );
                        }
                    } else if dc != 0 {
                        let n = if is16 { 16 } else { 8 };
                        let sl = core::slice::from_raw_parts_mut(dp, (n - 1) * stride + n);
                        av1_add_dc_u8_avx2(sl, stride, n, n, dc as i16);
                    }
                }
                continue;
            }

            let mut ac_has_golomb = eob_level > 14;
            let eob_r4 = (eob_entry >> 14) & 0x3C;
            let d0_init = (eob_level.min(3) as u64) << eob_r4;
            let e0_init = ((eob_level - 3).max(0) as u64) << eob_r4;
            let ac_end: usize;
            let dc_level: i32;
            // SAFETY: `1 <= c_last < area <= 256`, `byte_pos <= data.len()`,
            // `eof_bits <= i64::MAX - (1 << 21)` (2 planes consume < 160_000 bits),
            // `nz` has len 1024, `base` len 42, `br` len 21; same invariants as
            // `av1_decode_coeffs_2d_avx2_diag_u`.
            unsafe {
                *nz_base = (eob_entry & 0x1F_FFFF) | ((eob_level as u32) << 24);
                let scan_end = scan.as_ptr().add(1);
                let scan_ptr = scan.as_ptr().add(c_last);
                let mut st = Av1AcDiagState {
                    br_cdfs: br_ptr,
                    data_ptr: data_base.add(byte_pos),
                    data_end,
                    eof_bits,
                    scan0_diag,
                };
                let mut nz_ptr = nz_base.add(1);
                let st_ptr: *mut Av1AcDiagState = &mut st;
                let dc_out: u32;
                av1_ac_dc_diag_asm!(
                    st_ptr, dc_out, base_ptr, scan_ptr, scan_end, d0_init, e0_init, dif, rng, cnt,
                    nz_ptr
                );
                byte_pos = st.data_ptr.offset_from(data_base) as usize;
                eof_bits = st.eof_bits;
                ac_end = nz_ptr.offset_from(nz_base) as usize;
                dc_level = dc_out as i32;
                ac_has_golomb |= (st.scan0_diag & 2) != 0;
            }

            let mut cul_level = 0i32;
            let mut dc_bits = 0u8;
            let has_dc = dc_level != 0;
            if has_dc {
                let sign = scalar::av1_step_bin::<true>(
                    &mut cdfs.dc_sign[dc_sign_ctx()],
                    &mut dif,
                    &mut rng,
                    &mut cnt,
                );
                maybe_refill!();
                let mut q = dc_level;
                let dq = if q > 14 {
                    *msac = crate::Av1MsacState {
                        dif,
                        range: rng,
                        cnt,
                        byte_pos,
                        eof_bits,
                    };
                    let v = scalar::av1_read_golomb(msac, data)?;
                    dif = msac.dif;
                    rng = msac.range;
                    cnt = msac.cnt;
                    byte_pos = msac.byte_pos;
                    eof_bits = msac.eof_bits;
                    if v > 0 {
                        dc_bits = if sign { 0xC0 } else { 0x40 };
                    }
                    q = v & 0xFFFFF;
                    let mag = ((q as u32) * (dc_q as u32)) & 0xFF_FFFF;
                    (if sign { -(mag as i32) } else { mag as i32 }).clamp(-32768, 32767)
                } else {
                    dc_bits = if sign { 0xC0 } else { 0x40 };
                    let mag = q * dc_q;
                    select_unpredictable(sign, -mag, mag)
                };
                // SAFETY: `coeffs16` has length 1024.
                unsafe { *cp_base = dq as i16 };
                cul_level = q;
            }

            // Single `or_w |= w` replaces 2 `max` chains: `idct8_nz`/`idct16_nz` only
            // branch on power-of-two thresholds (1, 4, 8), and `OR(x) < 2^k <=> max(x) < 2^k`.
            let mut or_w = 0u32;
            if !ac_has_golomb {
                // SAFETY: `ac_end <= 255 < 1024` and `pos & pos_mask < area <= 256 < 1024`.
                let nz_sl = unsafe { core::slice::from_raw_parts(nz_base, ac_end) };
                if cnt >= (ac_end * 2) as i32 {
                    for &w in nz_sl.iter().rev() {
                        or_w |= w;
                        let pos = (w as usize) & pos_mask;
                        let q = (w >> 24) as i32;
                        let sign = scalar::av1_step_bool(&mut dif, &mut rng, &mut cnt);
                        let mag = q * ac_q;
                        // SAFETY: `pos < 256 < 1024`.
                        unsafe { *cp_base.add(pos) = select_unpredictable(sign, -mag, mag) as i16 };
                        cul_level += q;
                    }
                } else {
                    for &w in nz_sl.iter().rev() {
                        or_w |= w;
                        let pos = (w as usize) & pos_mask;
                        let q = (w >> 24) as i32;
                        let sign = scalar::av1_step_bool(&mut dif, &mut rng, &mut cnt);
                        maybe_refill!();
                        let mag = q * ac_q;
                        // SAFETY: `pos < 256 < 1024`.
                        unsafe { *cp_base.add(pos) = select_unpredictable(sign, -mag, mag) as i16 };
                        cul_level += q;
                    }
                }
            } else {
                // SAFETY: `ac_end <= 255 < 1024`; no overlapping borrow with `cp_base`.
                let nz_sl = unsafe { core::slice::from_raw_parts(nz_base, ac_end) };
                // SAFETY: `cp_base` came from `coeffs16: &mut [i16; 1024]` and is disjoint from `nz_sl`.
                let c_arr = unsafe { &mut *cp_base.cast::<[i16; 1024]>() };
                for k in (0..ac_end).rev() {
                    let w = nz_sl[k];
                    or_w |= w;
                    let pos = (w as usize) & pos_mask;
                    let mut q = (w >> 24) as i32;
                    let sign = scalar::av1_step_bool(&mut dif, &mut rng, &mut cnt);
                    maybe_refill!();
                    let dq = if q > 14 {
                        *msac = crate::Av1MsacState {
                            dif,
                            range: rng,
                            cnt,
                            byte_pos,
                            eof_bits,
                        };
                        let (nq, ndq) = av1_diag_golomb_ac_cold(
                            msac,
                            data,
                            c_arr,
                            &nz_sl[k + 1..ac_end],
                            pos_mask,
                            has_dc.then_some(0),
                            (sign, ac_q, 0),
                        )?;
                        dif = msac.dif;
                        rng = msac.range;
                        cnt = msac.cnt;
                        byte_pos = msac.byte_pos;
                        eof_bits = msac.eof_bits;
                        q = nq;
                        ndq
                    } else {
                        let mag = q * ac_q;
                        select_unpredictable(sign, -mag, mag)
                    };
                    c_arr[pos] = dq as i16;
                    cul_level += q;
                }
            }

            *ctx_slot = (cul_level.min(63) as u8) | dc_bits;
            // SAFETY: `cp_base[0..area]` is zeroed outside written `pos` (`nr`/`nc` bound
            // every written row/col by `OR(pos)`), and `dp` bounds were verified above.
            unsafe {
                if is16 {
                    let nr = (((or_w >> 4) & 15) + 1) as usize;
                    let nc = ((or_w & 15) + 1) as usize;
                    let dcp = p.fast_dc.then(|| av1_dc_pred_sq_avx2::<16>(dp, stride));
                    av1_idct16x16_dct_clear_avx2(cp_base, dp, stride, nr, nc, dcp);
                } else {
                    let nr = (((or_w >> 3) & 7) + 1) as usize;
                    let nc = ((or_w & 7) + 1) as usize;
                    let dcp = p.fast_dc.then(|| av1_dc_pred_sq_avx2::<8>(dp, stride));
                    av1_idct8x8_dct_clear_avx2(cp_base, dp, stride, nr, nc, dcp);
                }
            }
        }

        *msac = crate::Av1MsacState {
            dif,
            range: rng,
            cnt,
            byte_pos,
            eof_bits,
        };
        Some((ctx_out[0], ctx_out[1]))
    }

    /// AVX2+BMI1+BMI2+LZCNT implementation of [`crate::av1_decode_coeffs_2d`] (zero FMA).
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(crate) fn av1_decode_coeffs_2d_avx2(
        msac: &mut crate::Av1MsacState,
        data: &[u8],
        cdfs: crate::Av1Coeffs2dCdfs<'_>,
        bufs: crate::Av1Coeffs2dBufs<'_>,
        scan: &[u32],
        p: crate::Av1Coeffs2dParams,
    ) -> Option<crate::Av1Coeffs2dOut> {
        if !scalar::av1_coeffs_2d_valid(msac, scan, p) {
            return None;
        }
        match (p.update_cdf, p.diag_h16) {
            (true, true) => {
                av1_decode_coeffs_2d_avx2_inner::<true, true>(msac, data, cdfs, bufs, scan, p)
            }
            (true, false) => {
                av1_decode_coeffs_2d_avx2_inner::<true, false>(msac, data, cdfs, bufs, scan, p)
            }
            (false, true) => {
                av1_decode_coeffs_2d_avx2_inner::<false, true>(msac, data, cdfs, bufs, scan, p)
            }
            (false, false) => {
                av1_decode_coeffs_2d_avx2_inner::<false, false>(msac, data, cdfs, bufs, scan, p)
            }
        }
    }

    // ========================================================================
    // OpenEXR DWA sparse/CSC/RGBA-f16 & AV1 10/12-bit AVX2 kernels (FMA-free)
    // ========================================================================

    #[inline]
    #[target_feature(enable = "avx2")]
    fn dwa_idct_1d_low4_avx2(y: [__m256; 4]) -> [__m256; 8] {
        let z = _mm256_setzero_ps();
        let a = _mm256_set1_ps(scalar::DWA_IDCT_A);
        let b = _mm256_set1_ps(scalar::DWA_IDCT_B);
        let c = _mm256_set1_ps(scalar::DWA_IDCT_C);
        let d = _mm256_set1_ps(scalar::DWA_IDCT_D);
        let e = _mm256_set1_ps(scalar::DWA_IDCT_E);
        let f = _mm256_set1_ps(scalar::DWA_IDCT_F);
        let g = _mm256_set1_ps(scalar::DWA_IDCT_G);

        // Explicit `+ 0.0` preserves exact IEEE-754 signed-zero parity with full 8-point IDCT.
        let t0 = _mm256_mul_ps(a, _mm256_add_ps(y[0], z));
        let t3 = _mm256_mul_ps(a, y[0]);
        let t1 = _mm256_add_ps(_mm256_mul_ps(c, y[2]), z);
        let t2 = _mm256_mul_ps(f, y[2]);
        let g0 = _mm256_add_ps(t0, t1);
        let g1 = _mm256_add_ps(t3, t2);
        let g2 = _mm256_sub_ps(t3, t2);
        let g3 = _mm256_sub_ps(t0, t1);

        let b0 = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(b, y[1]), _mm256_mul_ps(d, y[3])),
            z,
        );
        let b1 = _mm256_sub_ps(_mm256_mul_ps(d, y[1]), _mm256_mul_ps(g, y[3]));
        let b2 = _mm256_add_ps(
            _mm256_sub_ps(_mm256_mul_ps(e, y[1]), _mm256_mul_ps(b, y[3])),
            z,
        );
        let b3 = _mm256_add_ps(
            _mm256_sub_ps(_mm256_mul_ps(g, y[1]), _mm256_mul_ps(e, y[3])),
            z,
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

    #[inline]
    #[target_feature(enable = "avx2")]
    fn dwa_idct_1d_low4_x4(y: [__m128; 4]) -> [__m128; 8] {
        let z = _mm_setzero_ps();
        let a = _mm_set1_ps(scalar::DWA_IDCT_A);
        let b = _mm_set1_ps(scalar::DWA_IDCT_B);
        let c = _mm_set1_ps(scalar::DWA_IDCT_C);
        let d = _mm_set1_ps(scalar::DWA_IDCT_D);
        let e = _mm_set1_ps(scalar::DWA_IDCT_E);
        let f = _mm_set1_ps(scalar::DWA_IDCT_F);
        let g = _mm_set1_ps(scalar::DWA_IDCT_G);

        let t0 = _mm_mul_ps(a, _mm_add_ps(y[0], z));
        let t3 = _mm_mul_ps(a, y[0]);
        let t1 = _mm_add_ps(_mm_mul_ps(c, y[2]), z);
        let t2 = _mm_mul_ps(f, y[2]);
        let g0 = _mm_add_ps(t0, t1);
        let g1 = _mm_add_ps(t3, t2);
        let g2 = _mm_sub_ps(t3, t2);
        let g3 = _mm_sub_ps(t0, t1);

        let b0 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(b, y[1]), _mm_mul_ps(d, y[3])), z);
        let b1 = _mm_sub_ps(_mm_mul_ps(d, y[1]), _mm_mul_ps(g, y[3]));
        let b2 = _mm_add_ps(_mm_sub_ps(_mm_mul_ps(e, y[1]), _mm_mul_ps(b, y[3])), z);
        let b3 = _mm_add_ps(_mm_sub_ps(_mm_mul_ps(g, y[1]), _mm_mul_ps(e, y[3])), z);
        [
            _mm_add_ps(g0, b0),
            _mm_add_ps(g1, b1),
            _mm_add_ps(g2, b2),
            _mm_add_ps(g3, b3),
            _mm_sub_ps(g3, b3),
            _mm_sub_ps(g2, b2),
            _mm_sub_ps(g1, b1),
            _mm_sub_ps(g0, b0),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_rgba_f32x8_avx2(row: &mut [u8], rf: __m256, gf: __m256, bf: __m256, af: __m256) {
        debug_assert!(row.len() >= 128);
        let rg_lo = _mm256_unpacklo_ps(rf, gf);
        let rg_hi = _mm256_unpackhi_ps(rf, gf);
        let ba_lo = _mm256_unpacklo_ps(bf, af);
        let ba_hi = _mm256_unpackhi_ps(bf, af);
        let p04 = _mm256_shuffle_ps::<0x44>(rg_lo, ba_lo);
        let p15 = _mm256_shuffle_ps::<0xEE>(rg_lo, ba_lo);
        let p26 = _mm256_shuffle_ps::<0x44>(rg_hi, ba_hi);
        let p37 = _mm256_shuffle_ps::<0xEE>(rg_hi, ba_hi);
        let rp = row[..128].as_mut_ptr();
        // SAFETY: `row[..128]` guarantees 128 contiguous writable bytes (4 x 32 B unaligned).
        unsafe {
            _mm256_storeu_ps(rp.cast(), _mm256_permute2f128_ps::<0x20>(p04, p15));
            _mm256_storeu_ps(rp.add(32).cast(), _mm256_permute2f128_ps::<0x20>(p26, p37));
            _mm256_storeu_ps(rp.add(64).cast(), _mm256_permute2f128_ps::<0x31>(p04, p15));
            _mm256_storeu_ps(rp.add(96).cast(), _mm256_permute2f128_ps::<0x31>(p26, p37));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn dwa_idct_8x8_t_regs_avx2(raw_t: &[u16; 64], lnz: u8) -> [__m256; 8] {
        let sp = raw_t.as_ptr();
        if lnz < 10 {
            // SAFETY: `raw_t` has 64 `u16`s; loading 8 bytes at offsets 0, 8, 16, 24 is in bounds.
            let cols = unsafe {
                [
                    _mm_cvtph_ps(_mm_loadl_epi64(sp.cast())),
                    _mm_cvtph_ps(_mm_loadl_epi64(sp.add(8).cast())),
                    _mm_cvtph_ps(_mm_loadl_epi64(sp.add(16).cast())),
                    _mm_cvtph_ps(_mm_loadl_epi64(sp.add(24).cast())),
                ]
            };
            let o = dwa_idct_1d_low4_x4(cols);
            let q0 = _mm256_set_m128(o[4], o[0]);
            let q1 = _mm256_set_m128(o[5], o[1]);
            let q2 = _mm256_set_m128(o[6], o[2]);
            let q3 = _mm256_set_m128(o[7], o[3]);
            let t0 = _mm256_unpacklo_ps(q0, q1);
            let t1 = _mm256_unpackhi_ps(q0, q1);
            let t2 = _mm256_unpacklo_ps(q2, q3);
            let t3 = _mm256_unpackhi_ps(q2, q3);
            let p1 = [
                _mm256_shuffle_ps::<0x44>(t0, t2),
                _mm256_shuffle_ps::<0xEE>(t0, t2),
                _mm256_shuffle_ps::<0x44>(t1, t3),
                _mm256_shuffle_ps::<0xEE>(t1, t3),
            ];
            dwa_idct_1d_low4_avx2(p1)
        } else if lnz < 14 {
            // SAFETY: `raw_t` has 64 `u16`s; loading 16 bytes at offsets 0, 8, 16, 24 is in bounds.
            let cols = unsafe {
                [
                    _mm256_cvtph_ps(_mm_loadu_si128(sp.cast())),
                    _mm256_cvtph_ps(_mm_loadu_si128(sp.add(8).cast())),
                    _mm256_cvtph_ps(_mm_loadu_si128(sp.add(16).cast())),
                    _mm256_cvtph_ps(_mm_loadu_si128(sp.add(24).cast())),
                ]
            };
            dwa_idct_1d_avx2(transpose_8x8_ps(dwa_idct_1d_low4_avx2(cols)))
        } else {
            // SAFETY: `raw_t` has 64 `u16`s (8 columns of 16 bytes); unaligned loads.
            let cols = unsafe {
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
            dwa_idct_1d_avx2(transpose_8x8_ps(dwa_idct_1d_avx2(cols)))
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    pub(crate) fn exr_dwa_idct_csc_lut_rgba_8x8_t_avx2(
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
        let mut blocks = [[_mm256_setzero_ps(); 8]; 3];
        for c in 0..3 {
            blocks[c] = if last_nz[c] == 0 {
                let mut dc_bits = [0u32; 1];
                scalar::exr_f16_to_f32_bits(&raw_t[c][..1], &mut dc_bits);
                [_mm256_set1_ps(f32::from_bits(dc_bits[0]) * scalar::DWA_IDCT_DC_SCALE); 8]
            } else {
                dwa_idct_8x8_t_regs_avx2(&raw_t[c], last_nz[c])
            };
        }
        let k_cr_r = _mm256_set1_ps(scalar::DWA_CSC_CR_R);
        let k_cb_g = _mm256_set1_ps(scalar::DWA_CSC_CB_G);
        let k_cr_g = _mm256_set1_ps(scalar::DWA_CSC_CR_G);
        let k_cb_b = _mm256_set1_ps(scalar::DWA_CSC_CB_B);

        // Stage all 8 rows of CSC -> f16 before scalar LUT reads and before reloading
        // 16-byte vectors so store-to-load forwarding stalls drain across rows.
        let mut rh = [0u16; 64];
        let mut gh = [0u16; 64];
        let mut bh = [0u16; 64];
        for (dy, ((&y, &cb), &cr)) in blocks[0].iter().zip(&blocks[1]).zip(&blocks[2]).enumerate() {
            let r = _mm256_add_ps(y, _mm256_mul_ps(k_cr_r, cr));
            let g = _mm256_sub_ps(
                _mm256_sub_ps(y, _mm256_mul_ps(k_cb_g, cb)),
                _mm256_mul_ps(k_cr_g, cr),
            );
            let b = _mm256_add_ps(y, _mm256_mul_ps(k_cb_b, cb));
            let off = dy * 8;
            // SAFETY: `off + 8 <= 64` in each stack `[u16; 64]`.
            unsafe {
                _mm_storeu_si128(
                    rh.as_mut_ptr().add(off).cast(),
                    _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r),
                );
                _mm_storeu_si128(
                    gh.as_mut_ptr().add(off).cast(),
                    _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(g),
                );
                _mm_storeu_si128(
                    bh.as_mut_ptr().add(off).cast(),
                    _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(b),
                );
            }
        }
        for i in 0..64 {
            rh[i] = lut[rh[i] as usize];
            gh[i] = lut[gh[i] as usize];
            bh[i] = lut[bh[i] as usize];
        }
        let one_ps = _mm256_set1_ps(1.0);
        let abs_mask = _mm_set1_epi16(0x7fff);
        let inf = _mm_set1_epi16(0x7c00);
        let one_ne = 1.0_f32.to_ne_bytes();
        for dy in 0..8 {
            let off = dy * 8;
            // SAFETY: `off + 8 <= 64` in each stack `[u16; 64]`.
            let (rv, gv, bv) = unsafe {
                (
                    _mm_loadu_si128(rh.as_ptr().add(off).cast()),
                    _mm_loadu_si128(gh.as_ptr().add(off).cast()),
                    _mm_loadu_si128(bh.as_ptr().add(off).cast()),
                )
            };
            let is_nan = _mm_or_si128(
                _mm_or_si128(
                    _mm_cmpgt_epi16(_mm_and_si128(rv, abs_mask), inf),
                    _mm_cmpgt_epi16(_mm_and_si128(gv, abs_mask), inf),
                ),
                _mm_cmpgt_epi16(_mm_and_si128(bv, abs_mask), inf),
            );
            let row = &mut dst[dy * dst_stride..dy * dst_stride + 128];
            if _mm_testz_si128(is_nan, is_nan) != 0 {
                store_rgba_f32x8_avx2(
                    row,
                    _mm256_cvtph_ps(rv),
                    _mm256_cvtph_ps(gv),
                    _mm256_cvtph_ps(bv),
                    one_ps,
                );
            } else {
                let (mut rb, mut gb, mut bb) = ([0u32; 8], [0u32; 8], [0u32; 8]);
                scalar::exr_f16_to_f32_bits(&rh[off..off + 8], &mut rb);
                scalar::exr_f16_to_f32_bits(&gh[off..off + 8], &mut gb);
                scalar::exr_f16_to_f32_bits(&bh[off..off + 8], &mut bb);
                for (i, px) in row.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    let (r4, g4, b4) = (
                        rb[i].to_ne_bytes(),
                        gb[i].to_ne_bytes(),
                        bb[i].to_ne_bytes(),
                    );
                    *px = [
                        r4[0], r4[1], r4[2], r4[3], g4[0], g4[1], g4[2], g4[3], b4[0], b4[1],
                        b4[2], b4[3], one_ne[0], one_ne[1], one_ne[2], one_ne[3],
                    ];
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn exr_dwa_csc709_inv_8x8_avx2(
        y: &mut [f32; 64],
        cb: &mut [f32; 64],
        cr: &mut [f32; 64],
    ) {
        let k_cr_r = _mm256_set1_ps(scalar::DWA_CSC_CR_R);
        let k_cb_g = _mm256_set1_ps(scalar::DWA_CSC_CB_G);
        let k_cr_g = _mm256_set1_ps(scalar::DWA_CSC_CR_G);
        let k_cb_b = _mm256_set1_ps(scalar::DWA_CSC_CB_B);
        let (yp, cbp, crp) = (y.as_mut_ptr(), cb.as_mut_ptr(), cr.as_mut_ptr());
        for row in 0..8 {
            let off = row * 8;
            // SAFETY: `off + 8 <= 64` in each disjoint `[f32; 64]`; unaligned loads/stores.
            unsafe {
                let yv = _mm256_loadu_ps(yp.add(off));
                let cbv = _mm256_loadu_ps(cbp.add(off));
                let crv = _mm256_loadu_ps(crp.add(off));
                let r = _mm256_add_ps(yv, _mm256_mul_ps(k_cr_r, crv));
                let g = _mm256_sub_ps(
                    _mm256_sub_ps(yv, _mm256_mul_ps(k_cb_g, cbv)),
                    _mm256_mul_ps(k_cr_g, crv),
                );
                let b = _mm256_add_ps(yv, _mm256_mul_ps(k_cb_b, cbv));
                _mm256_storeu_ps(yp.add(off), r);
                _mm256_storeu_ps(cbp.add(off), g);
                _mm256_storeu_ps(crp.add(off), b);
            }
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    pub(crate) fn exr_unpack_rgba_f16_le_to_f32_avx2(
        r: &[u8],
        g: &[u8],
        b: &[u8],
        a: &[u8],
        dst: &mut [[u8; 16]],
    ) {
        let n = (r.len() / 2)
            .min(g.len() / 2)
            .min(b.len() / 2)
            .min(a.len() / 2)
            .min(dst.len());
        let abs_mask = _mm_set1_epi16(0x7fff);
        let inf = _mm_set1_epi16(0x7c00);
        let mut i = 0usize;
        while i + 8 <= n {
            let bo = i * 2;
            // SAFETY: `bo + 16 <= 2 * n <= min(r, g, b, a).len()`; x86_64 is little-endian.
            let (rv, gv, bv, av) = unsafe {
                (
                    _mm_loadu_si128(r.as_ptr().add(bo).cast()),
                    _mm_loadu_si128(g.as_ptr().add(bo).cast()),
                    _mm_loadu_si128(b.as_ptr().add(bo).cast()),
                    _mm_loadu_si128(a.as_ptr().add(bo).cast()),
                )
            };
            let m0 = _mm_max_epi16(_mm_and_si128(rv, abs_mask), _mm_and_si128(gv, abs_mask));
            let m1 = _mm_max_epi16(_mm_and_si128(bv, abs_mask), _mm_and_si128(av, abs_mask));
            let is_nan = _mm_cmpgt_epi16(_mm_max_epi16(m0, m1), inf);
            if _mm_testz_si128(is_nan, is_nan) != 0 {
                store_rgba_f32x8_avx2(
                    dst[i..i + 8].as_flattened_mut(),
                    _mm256_cvtph_ps(rv),
                    _mm256_cvtph_ps(gv),
                    _mm256_cvtph_ps(bv),
                    _mm256_cvtph_ps(av),
                );
            } else {
                scalar::exr_unpack_rgba_f16_le_to_f32(
                    &r[bo..bo + 16],
                    &g[bo..bo + 16],
                    &b[bo..bo + 16],
                    &a[bo..bo + 16],
                    &mut dst[i..i + 8],
                );
            }
            i += 8;
        }
        if i < n {
            let bo = i * 2;
            let be = n * 2;
            scalar::exr_unpack_rgba_f16_le_to_f32(
                &r[bo..be],
                &g[bo..be],
                &b[bo..be],
                &a[bo..be],
                &mut dst[i..n],
            );
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_add_dc_u16_avx2(
        dst: &mut [u16],
        stride: usize,
        w: usize,
        h: usize,
        dc: i32,
        max_val: u16,
    ) {
        if dc == 0 || !scalar::av1_rect_fits(dst.len(), stride, w, h) {
            return;
        }
        let pos = dc > 0;
        let mag = dc.unsigned_abs().min(u32::from(u16::MAX)) as u16;
        let d256 = _mm256_set1_epi16(mag as i16);
        let m256 = _mm256_set1_epi16(max_val as i16);
        let d128 = _mm_set1_epi16(mag as i16);
        let m128 = _mm_set1_epi16(max_val as i16);
        for i in 0..h {
            let row = &mut dst[i * stride..i * stride + w];
            let rp = row.as_mut_ptr();
            let mut j = 0usize;
            while j + 16 <= w {
                // SAFETY: `j + 16 <= w == row.len()`; unaligned 32-byte load/store.
                unsafe {
                    let x = _mm256_loadu_si256(rp.add(j).cast());
                    let s = if pos {
                        _mm256_adds_epu16(x, d256)
                    } else {
                        _mm256_subs_epu16(x, d256)
                    };
                    _mm256_storeu_si256(rp.add(j).cast(), _mm256_min_epu16(s, m256));
                }
                j += 16;
            }
            if j + 8 <= w {
                // SAFETY: `j + 8 <= w == row.len()`; unaligned 16-byte load/store.
                unsafe {
                    let x = _mm_loadu_si128(rp.add(j).cast());
                    let s = if pos {
                        _mm_adds_epu16(x, d128)
                    } else {
                        _mm_subs_epu16(x, d128)
                    };
                    _mm_storeu_si128(rp.add(j).cast(), _mm_min_epu16(s, m128));
                }
                j += 8;
            }
            if j + 4 <= w {
                // SAFETY: `j + 4 <= w == row.len()`; unaligned 8-byte load/store.
                unsafe {
                    let x = _mm_loadl_epi64(rp.add(j).cast());
                    let s = if pos {
                        _mm_adds_epu16(x, d128)
                    } else {
                        _mm_subs_epu16(x, d128)
                    };
                    _mm_storel_epi64(rp.add(j).cast(), _mm_min_epu16(s, m128));
                }
                j += 4;
            }
            for px in &mut row[j..] {
                let s = if pos {
                    px.saturating_add(mag)
                } else {
                    px.saturating_sub(mag)
                };
                *px = s.min(max_val);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_8x8_epi32(p: [__m256i; 8]) -> [__m256i; 8] {
        transpose_8x8_ps(p.map(|v| _mm256_castsi256_ps(v))).map(|v| _mm256_castps_si256(v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp_i32x8(v: __m256i, lo: __m256i, hi: __m256i) -> __m256i {
        _mm256_min_epi32(_mm256_max_epi32(v, lo), hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn pack_i32x8_to_u16x8(v: __m256i) -> __m128i {
        _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
    }

    /// Pack `(ev >> 12)` and `(od >> 12)` (signed 64-bit, `|val| < 2^43`) into 8 `i32` lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn narrow_shr12_i64_pair(ev: __m256i, od: __m256i) -> __m256i {
        _mm256_blend_epi32::<0xAA>(_mm256_srli_epi64::<12>(ev), _mm256_slli_epi64::<20>(od))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn mul_rshr12_i32x8<const WIDE: bool>(v: __m256i, k: i32) -> __m256i {
        let kv = _mm256_set1_epi32(k);
        if WIDE {
            let r = _mm256_set1_epi64x(2048);
            let ev = _mm256_add_epi64(_mm256_mul_epi32(v, kv), r);
            let od = _mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64::<32>(v), kv), r);
            narrow_shr12_i64_pair(ev, od)
        } else {
            _mm256_srai_epi32::<12>(_mm256_add_epi32(
                _mm256_mullo_epi32(v, kv),
                _mm256_set1_epi32(2048),
            ))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_bf_i32x8<const WIDE: bool>(
        buf: &mut [__m256i],
        a: usize,
        b: usize,
        angle: i32,
        flip: bool,
        (lo, hi): (__m256i, __m256i),
    ) {
        let ta = buf[a];
        let tb = buf[b];
        let c = _mm256_set1_epi32(i32::from(scalar::av1_cos128(angle)));
        let s = _mm256_set1_epi32(i32::from(scalar::av1_sin128(angle)));
        let (x, y) = if WIDE {
            let r = _mm256_set1_epi64x(2048);
            let ta_o = _mm256_srli_epi64::<32>(ta);
            let tb_o = _mm256_srli_epi64::<32>(tb);
            let xe = _mm256_add_epi64(
                _mm256_sub_epi64(_mm256_mul_epi32(ta, c), _mm256_mul_epi32(tb, s)),
                r,
            );
            let xo = _mm256_add_epi64(
                _mm256_sub_epi64(_mm256_mul_epi32(ta_o, c), _mm256_mul_epi32(tb_o, s)),
                r,
            );
            let ye = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epi32(ta, s), _mm256_mul_epi32(tb, c)),
                r,
            );
            let yo = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epi32(ta_o, s), _mm256_mul_epi32(tb_o, c)),
                r,
            );
            (
                clamp_i32x8(narrow_shr12_i64_pair(xe, xo), lo, hi),
                clamp_i32x8(narrow_shr12_i64_pair(ye, yo), lo, hi),
            )
        } else {
            let r = _mm256_set1_epi32(2048);
            let xv = _mm256_srai_epi32::<12>(_mm256_add_epi32(
                _mm256_sub_epi32(_mm256_mullo_epi32(ta, c), _mm256_mullo_epi32(tb, s)),
                r,
            ));
            let yv = _mm256_srai_epi32::<12>(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(ta, s), _mm256_mullo_epi32(tb, c)),
                r,
            ));
            (clamp_i32x8(xv, lo, hi), clamp_i32x8(yv, lo, hi))
        };
        if flip {
            buf[a] = y;
            buf[b] = x;
        } else {
            buf[a] = x;
            buf[b] = y;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_hd_i32x8(
        buf: &mut [__m256i],
        a: usize,
        b: usize,
        flip: bool,
        (lo, hi): (__m256i, __m256i),
    ) {
        let (i, j) = if flip { (b, a) } else { (a, b) };
        let x = buf[i];
        let y = buf[j];
        buf[i] = clamp_i32x8(_mm256_add_epi32(x, y), lo, hi);
        buf[j] = clamp_i32x8(_mm256_sub_epi32(x, y), lo, hi);
    }

    #[target_feature(enable = "avx2")]
    fn av1_idct_1d_i32x8<const WIDE: bool>(
        out: &mut [__m256i; 64],
        n: usize,
        lim: (__m256i, __m256i),
    ) {
        if n == 2 {
            let mut b = [out[0], out[2], out[1], out[3]];
            av1_bf_i32x8::<WIDE>(&mut b, 0, 1, 32, true, lim);
            av1_bf_i32x8::<WIDE>(&mut b, 2, 3, 48, false, lim);
            av1_hd_i32x8(&mut b, 0, 3, false, lim);
            av1_hd_i32x8(&mut b, 1, 2, false, lim);
            out[..4].copy_from_slice(&b);
            return;
        }
        if n == 3 {
            let mut b = [
                out[0], out[4], out[2], out[6], out[1], out[5], out[3], out[7],
            ];
            av1_bf_i32x8::<WIDE>(&mut b, 4, 7, 56, false, lim);
            av1_bf_i32x8::<WIDE>(&mut b, 5, 6, 24, false, lim);
            av1_bf_i32x8::<WIDE>(&mut b, 0, 1, 32, true, lim);
            av1_bf_i32x8::<WIDE>(&mut b, 2, 3, 48, false, lim);
            av1_hd_i32x8(&mut b, 4, 5, false, lim);
            av1_hd_i32x8(&mut b, 6, 7, true, lim);
            av1_hd_i32x8(&mut b, 0, 3, false, lim);
            av1_hd_i32x8(&mut b, 1, 2, false, lim);
            av1_bf_i32x8::<WIDE>(&mut b, 6, 5, 32, true, lim);
            av1_hd_i32x8(&mut b, 0, 7, false, lim);
            av1_hd_i32x8(&mut b, 1, 6, false, lim);
            av1_hd_i32x8(&mut b, 2, 5, false, lim);
            av1_hd_i32x8(&mut b, 3, 4, false, lim);
            out[..8].copy_from_slice(&b);
            return;
        }
        let len = 1usize << n;
        let mut work = [_mm256_setzero_si256(); 64];
        for (i, &v) in out[..len].iter().enumerate() {
            work[scalar::av1_brev(n, i) & 63] = v;
        }
        let buf = &mut work;
        if n == 6 {
            for i in 0..16 {
                av1_bf_i32x8::<WIDE>(
                    buf,
                    32 + i,
                    63 - i,
                    63 - 4 * (scalar::av1_brev(4, i) as i32),
                    false,
                    lim,
                );
            }
        }
        if n >= 5 {
            for i in 0..8 {
                av1_bf_i32x8::<WIDE>(
                    buf,
                    16 + i,
                    31 - i,
                    6 + ((scalar::av1_brev(3, 7 - i) as i32) << 3),
                    false,
                    lim,
                );
            }
        }
        if n == 6 {
            for i in 0..16 {
                av1_hd_i32x8(buf, 32 + i * 2, 33 + i * 2, (i & 1) != 0, lim);
            }
        }
        for i in 0..4 {
            av1_bf_i32x8::<WIDE>(
                buf,
                8 + i,
                15 - i,
                12 + ((scalar::av1_brev(2, 3 - i) as i32) << 4),
                false,
                lim,
            );
        }
        if n >= 5 {
            for i in 0..8 {
                av1_hd_i32x8(buf, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0, lim);
            }
        }
        if n == 6 {
            for i in 0..4 {
                for j in 0..2 {
                    av1_bf_i32x8::<WIDE>(
                        buf,
                        62 - i * 4 - j,
                        33 + i * 4 + j,
                        60 - 16 * (scalar::av1_brev(2, i) as i32) + 64 * (j as i32),
                        true,
                        lim,
                    );
                }
            }
        }
        for i in 0..2 {
            av1_bf_i32x8::<WIDE>(buf, 4 + i, 7 - i, 56 - 32 * (i as i32), false, lim);
        }
        for i in 0..4 {
            av1_hd_i32x8(buf, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0, lim);
        }
        if n >= 5 {
            for i in 0..2 {
                for j in 0..2 {
                    av1_bf_i32x8::<WIDE>(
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
                    av1_hd_i32x8(buf, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0, lim);
                }
            }
        }
        for i in 0..2 {
            av1_bf_i32x8::<WIDE>(buf, 2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0, lim);
        }
        for i in 0..2 {
            av1_hd_i32x8(buf, 4 + 2 * i, 5 + 2 * i, i != 0, lim);
        }
        for i in 0..2 {
            av1_bf_i32x8::<WIDE>(buf, 14 - i, 9 + i, 48 + 64 * (i as i32), true, lim);
        }
        if n >= 5 {
            for i in 0..4 {
                for j in 0..2 {
                    av1_hd_i32x8(buf, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0, lim);
                }
            }
        }
        if n == 6 {
            for i in 0..2 {
                for j in 0..4 {
                    av1_bf_i32x8::<WIDE>(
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
            av1_hd_i32x8(buf, i, 3 - i, false, lim);
        }
        av1_bf_i32x8::<WIDE>(buf, 6, 5, 32, true, lim);
        for i in 0..2 {
            for j in 0..2 {
                av1_hd_i32x8(buf, 8 + 4 * i + j, 11 + 4 * i - j, i != 0, lim);
            }
        }
        if n >= 5 {
            for i in 0..4 {
                av1_bf_i32x8::<WIDE>(buf, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true, lim);
            }
        }
        if n == 6 {
            for i in 0..4 {
                for j in 0..4 {
                    av1_hd_i32x8(buf, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0, lim);
                }
            }
        }
        for i in 0..4 {
            av1_hd_i32x8(buf, i, 7 - i, false, lim);
        }
        for i in 0..2 {
            av1_bf_i32x8::<WIDE>(buf, 13 - i, 10 + i, 32, true, lim);
        }
        if n >= 5 {
            for i in 0..2 {
                for j in 0..4 {
                    av1_hd_i32x8(buf, 16 + i * 8 + j, 23 + i * 8 - j, i != 0, lim);
                }
            }
        }
        if n == 6 {
            for i in 0..8 {
                av1_bf_i32x8::<WIDE>(buf, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true, lim);
            }
        }
        for i in 0..8 {
            av1_hd_i32x8(buf, i, 15 - i, false, lim);
        }
        if n >= 5 {
            for i in 0..4 {
                av1_bf_i32x8::<WIDE>(buf, 27 - i, 20 + i, 32, true, lim);
            }
        }
        if n == 6 {
            for i in 0..8 {
                av1_hd_i32x8(buf, 32 + i, 47 - i, false, lim);
                av1_hd_i32x8(buf, 48 + i, 63 - i, true, lim);
            }
        }
        if n >= 5 {
            for i in 0..16 {
                av1_hd_i32x8(buf, i, 31 - i, false, lim);
            }
        }
        if n == 6 {
            for i in 0..8 {
                av1_bf_i32x8::<WIDE>(buf, 55 - i, 40 + i, 32, true, lim);
            }
            for i in 0..32 {
                av1_hd_i32x8(buf, i, 63 - i, false, lim);
            }
        }
        out[..len].copy_from_slice(&buf[..len]);
    }

    #[target_feature(enable = "avx2")]
    fn av1_iadst_1d_i32x8<const WIDE: bool>(
        buf: &mut [__m256i; 64],
        n: usize,
        lim: (__m256i, __m256i),
    ) {
        let z = _mm256_setzero_si256();
        match n {
            2 => {
                let (t0, t1, t2, t3) = (buf[0], buf[1], buf[2], buf[3]);
                let k1 = _mm256_set1_epi32(1321);
                let k2 = _mm256_set1_epi32(2482);
                let k3 = _mm256_set1_epi32(3344);
                let k4 = _mm256_set1_epi32(3803);
                let b7 = _mm256_add_epi32(_mm256_sub_epi32(t0, t2), t3);
                if WIDE {
                    let r = _mm256_set1_epi64x(2048);
                    let half = |a0, a1, a2, a3, ab7| {
                        let s0 = _mm256_add_epi64(
                            _mm256_add_epi64(_mm256_mul_epi32(a0, k1), _mm256_mul_epi32(a2, k4)),
                            _mm256_mul_epi32(a3, k2),
                        );
                        let s1 = _mm256_sub_epi64(
                            _mm256_sub_epi64(_mm256_mul_epi32(a0, k2), _mm256_mul_epi32(a2, k1)),
                            _mm256_mul_epi32(a3, k4),
                        );
                        let s2 = _mm256_mul_epi32(ab7, k3);
                        let s3 = _mm256_mul_epi32(a1, k3);
                        [
                            _mm256_add_epi64(_mm256_add_epi64(s0, s3), r),
                            _mm256_add_epi64(_mm256_add_epi64(s1, s3), r),
                            _mm256_add_epi64(s2, r),
                            _mm256_add_epi64(_mm256_sub_epi64(_mm256_add_epi64(s0, s1), s3), r),
                        ]
                    };
                    let ev = half(t0, t1, t2, t3, b7);
                    let od = half(
                        _mm256_srli_epi64::<32>(t0),
                        _mm256_srli_epi64::<32>(t1),
                        _mm256_srli_epi64::<32>(t2),
                        _mm256_srli_epi64::<32>(t3),
                        _mm256_srli_epi64::<32>(b7),
                    );
                    for i in 0..4 {
                        buf[i] = clamp_i32x8(narrow_shr12_i64_pair(ev[i], od[i]), lim.0, lim.1);
                    }
                } else {
                    let r = _mm256_set1_epi32(2048);
                    let s0 = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_mullo_epi32(t0, k1), _mm256_mullo_epi32(t2, k4)),
                        _mm256_mullo_epi32(t3, k2),
                    );
                    let s1 = _mm256_sub_epi32(
                        _mm256_sub_epi32(_mm256_mullo_epi32(t0, k2), _mm256_mullo_epi32(t2, k1)),
                        _mm256_mullo_epi32(t3, k4),
                    );
                    let s2 = _mm256_mullo_epi32(b7, k3);
                    let s3 = _mm256_mullo_epi32(t1, k3);
                    let fin = |x| {
                        clamp_i32x8(
                            _mm256_srai_epi32::<12>(_mm256_add_epi32(x, r)),
                            lim.0,
                            lim.1,
                        )
                    };
                    buf[0] = fin(_mm256_add_epi32(s0, s3));
                    buf[1] = fin(_mm256_add_epi32(s1, s3));
                    buf[2] = fin(s2);
                    buf[3] = fin(_mm256_sub_epi32(_mm256_add_epi32(s0, s1), s3));
                }
            }
            3 => {
                let mut b = [
                    buf[7], buf[0], buf[5], buf[2], buf[3], buf[4], buf[1], buf[6],
                ];
                for i in 0..4 {
                    av1_bf_i32x8::<WIDE>(&mut b, 2 * i, 2 * i + 1, 60 - 16 * (i as i32), true, lim);
                }
                for i in 0..4 {
                    av1_hd_i32x8(&mut b, i, 4 + i, false, lim);
                }
                for i in 0..2 {
                    av1_bf_i32x8::<WIDE>(&mut b, 4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true, lim);
                }
                for i in 0..2 {
                    for j in 0..2 {
                        av1_hd_i32x8(&mut b, 4 * j + i, 2 + 4 * j + i, false, lim);
                    }
                }
                for i in 0..2 {
                    av1_bf_i32x8::<WIDE>(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true, lim);
                }
                for (i, &idx) in scalar::AV1_IADST8_OUT.iter().enumerate() {
                    let v = b[usize::from(idx)];
                    buf[i] = if (i & 1) != 0 {
                        _mm256_sub_epi32(z, v)
                    } else {
                        v
                    };
                }
            }
            _ => {
                let mut b = [z; 16];
                for (i, cell) in b.iter_mut().enumerate() {
                    *cell = buf[if (i & 1) != 0 { i - 1 } else { 15 - i }];
                }
                for i in 0..8 {
                    av1_bf_i32x8::<WIDE>(&mut b, 2 * i, 2 * i + 1, 62 - 8 * (i as i32), true, lim);
                }
                for i in 0..8 {
                    av1_hd_i32x8(&mut b, i, 8 + i, false, lim);
                }
                for i in 0..2 {
                    av1_bf_i32x8::<WIDE>(
                        &mut b,
                        8 + 2 * i,
                        9 + 2 * i,
                        56 - 32 * (i as i32),
                        true,
                        lim,
                    );
                    av1_bf_i32x8::<WIDE>(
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
                        av1_hd_i32x8(&mut b, 8 * j + i, 4 + 8 * j + i, false, lim);
                    }
                }
                for i in 0..2 {
                    for j in 0..2 {
                        av1_bf_i32x8::<WIDE>(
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
                        av1_hd_i32x8(&mut b, 4 * j + i, 2 + 4 * j + i, false, lim);
                    }
                }
                for i in 0..4 {
                    av1_bf_i32x8::<WIDE>(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true, lim);
                }
                for (i, &idx) in scalar::AV1_IADST16_OUT.iter().enumerate() {
                    let v = b[usize::from(idx)];
                    buf[i] = if (i & 1) != 0 {
                        _mm256_sub_epi32(z, v)
                    } else {
                        v
                    };
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_inv_1d_i32x8<const WIDE: bool>(
        buf: &mut [__m256i; 64],
        kind: Av1Tx1d,
        n: usize,
        nz_len: usize,
        lim: (__m256i, __m256i),
    ) {
        match kind {
            Av1Tx1d::Dct => {
                if nz_len <= 1 {
                    let v = clamp_i32x8(mul_rshr12_i32x8::<WIDE>(buf[0], 2896), lim.0, lim.1);
                    buf[..1usize << n].fill(v);
                } else {
                    av1_idct_1d_i32x8::<WIDE>(buf, n, lim);
                }
            }
            Av1Tx1d::Adst => av1_iadst_1d_i32x8::<WIDE>(buf, n, lim),
            Av1Tx1d::Idtx => {
                let end = nz_len.min(1usize << n);
                match n {
                    2 => {
                        for v in &mut buf[..end] {
                            *v = mul_rshr12_i32x8::<WIDE>(*v, 5793);
                        }
                    }
                    3 => {
                        for v in &mut buf[..end] {
                            *v = _mm256_slli_epi32::<1>(*v);
                        }
                    }
                    4 => {
                        for v in &mut buf[..end] {
                            *v = mul_rshr12_i32x8::<WIDE>(*v, 11586);
                        }
                    }
                    _ => {
                        for v in &mut buf[..end] {
                            *v = _mm256_slli_epi32::<2>(*v);
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn av1_inv_tx_rows_i32x8<const WIDE: bool>(
        coeffs: &[i32],
        res: &mut [i32; 2048],
        dims: (usize, usize, usize, usize),
        p: Av1InvTxParams,
        row_lim: (__m256i, __m256i),
        col_lim: (__m256i, __m256i),
    ) {
        let (w, tw, nr, nc) = dims;
        let lw = usize::from(p.log2_w);
        let rs = p.row_shift;
        let z = _mm256_setzero_si256();
        let shift_clamp = |v: __m256i| -> __m256i {
            let s = match rs {
                0 => v,
                1 => _mm256_srai_epi32::<1>(_mm256_add_epi32(v, _mm256_set1_epi32(1))),
                _ => _mm256_srai_epi32::<2>(_mm256_add_epi32(v, _mm256_set1_epi32(2))),
            };
            clamp_i32x8(s, col_lim.0, col_lim.1)
        };
        let mut buf = [z; 64];
        let mut r0 = 0usize;
        while r0 < nr {
            let cnt = (nr - r0).min(8);
            let mut rlen = 0usize;
            if w == 4 {
                let mut tile = [z; 8];
                for (k, slot) in tile[..cnt].iter_mut().enumerate() {
                    let src = &coeffs[(r0 + k) * tw..(r0 + k) * tw + 4];
                    // SAFETY: `src` has 4 contiguous `i32`s (16 bytes).
                    let lo = unsafe { _mm_loadu_si128(src.as_ptr().cast()) };
                    *slot = clamp_i32x8(_mm256_zextsi128_si256(lo), row_lim.0, row_lim.1);
                }
                let tr = transpose_8x8_epi32(tile);
                for c in 0..4 {
                    let v = if c < nc { tr[c] } else { z };
                    buf[c] = v;
                    if _mm256_testz_si256(v, v) == 0 {
                        rlen = c + 1;
                    }
                }
                if rlen == 0 {
                    res[r0 * 4..(r0 + cnt) * 4].fill(0);
                    r0 += cnt;
                    continue;
                }
                av1_inv_1d_i32x8::<WIDE>(&mut buf, p.row_kind, 2, rlen, row_lim);
                let out_t = transpose_8x8_epi32([
                    shift_clamp(buf[0]),
                    shift_clamp(buf[1]),
                    shift_clamp(buf[2]),
                    shift_clamp(buf[3]),
                    z,
                    z,
                    z,
                    z,
                ]);
                for (k, &ov) in out_t[..cnt].iter().enumerate() {
                    let dr = &mut res[(r0 + k) * 4..(r0 + k) * 4 + 4];
                    // SAFETY: `dr` has 4 contiguous `i32`s (16 bytes).
                    unsafe { _mm_storeu_si128(dr.as_mut_ptr().cast(), _mm256_castsi256_si128(ov)) };
                }
            } else {
                let nc_chunks = nc.div_ceil(8);
                for ch in 0..nc_chunks {
                    let c0 = ch * 8;
                    let mut tile = [z; 8];
                    for (k, slot) in tile[..cnt].iter_mut().enumerate() {
                        let src = &coeffs[(r0 + k) * tw + c0..(r0 + k) * tw + c0 + 8];
                        // SAFETY: `src` has 8 contiguous `i32`s (32 bytes); `tw` is a multiple of 8.
                        let v = unsafe { _mm256_loadu_si256(src.as_ptr().cast()) };
                        *slot = clamp_i32x8(v, row_lim.0, row_lim.1);
                    }
                    let tr = transpose_8x8_epi32(tile);
                    for (d, &tv) in tr.iter().enumerate() {
                        let c = c0 + d;
                        let v = if c < nc { tv } else { z };
                        buf[c] = v;
                        if _mm256_testz_si256(v, v) == 0 {
                            rlen = c + 1;
                        }
                    }
                }
                if rlen == 0 {
                    res[r0 * w..(r0 + cnt) * w].fill(0);
                    r0 += cnt;
                    continue;
                }
                buf[nc_chunks * 8..w].fill(z);
                av1_inv_1d_i32x8::<WIDE>(&mut buf, p.row_kind, lw, rlen, row_lim);
                for c0 in (0..w).step_by(8) {
                    let out_t = transpose_8x8_epi32([
                        shift_clamp(buf[c0]),
                        shift_clamp(buf[c0 + 1]),
                        shift_clamp(buf[c0 + 2]),
                        shift_clamp(buf[c0 + 3]),
                        shift_clamp(buf[c0 + 4]),
                        shift_clamp(buf[c0 + 5]),
                        shift_clamp(buf[c0 + 6]),
                        shift_clamp(buf[c0 + 7]),
                    ]);
                    for (k, &ov) in out_t[..cnt].iter().enumerate() {
                        let dr = &mut res[(r0 + k) * w + c0..(r0 + k) * w + c0 + 8];
                        // SAFETY: `dr` has 8 contiguous `i32`s (32 bytes).
                        unsafe { _mm256_storeu_si256(dr.as_mut_ptr().cast(), ov) };
                    }
                }
            }
            r0 += cnt;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_inv_tx_2d_add_u16_avx2(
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
        let Some((w, h, tw, nr, nc)) = scalar::av1_tx_valid(coeffs.len(), dst.len(), stride, p)
        else {
            return;
        };
        let bd = u32::from(bit_depth);
        let row_r = bd + 8;
        let col_r = (bd + 6).max(16);
        let row_lo_s = -(1i32 << (row_r - 1));
        let row_hi_s = (1i32 << (row_r - 1)) - 1;
        let col_lo_s = -(1i32 << (col_r - 1));
        let col_hi_s = (1i32 << (col_r - 1)) - 1;
        let row_lim = (_mm256_set1_epi32(row_lo_s), _mm256_set1_epi32(row_hi_s));
        let col_lim = (_mm256_set1_epi32(col_lo_s), _mm256_set1_epi32(col_hi_s));
        let z = _mm256_setzero_si256();
        let max_v = _mm256_set1_epi32((1i32 << bd) - 1);
        let c8 = _mm256_set1_epi32(8);
        let lh = usize::from(p.log2_h);

        if nr == 1 {
            let src = &coeffs[..nc];
            let out_row = &mut res[..w];
            let mut rlen = 0usize;
            for (j, &c) in src.iter().enumerate() {
                let v = c.clamp(row_lo_s, row_hi_s);
                out_row[j] = v;
                if v != 0 {
                    rlen = j + 1;
                }
            }
            if rlen == 0 {
                return;
            }
            out_row[rlen..w].fill(0);
            scalar::av1_inv_1d_r(out_row, p.row_kind, usize::from(p.log2_w), row_r, rlen);
            let rs = u32::from(p.row_shift);
            if rs == 0 {
                for d in out_row.iter_mut() {
                    *d = (*d).clamp(col_lo_s, col_hi_s);
                }
            } else {
                let rnd = 1i32 << (rs - 1);
                for d in out_row.iter_mut() {
                    *d = ((*d + rnd) >> rs).clamp(col_lo_s, col_hi_s);
                }
            }
        } else if bit_depth == 12 {
            av1_inv_tx_rows_i32x8::<true>(coeffs, res, (w, tw, nr, nc), p, row_lim, col_lim);
        } else {
            av1_inv_tx_rows_i32x8::<false>(coeffs, res, (w, tw, nr, nc), p, row_lim, col_lim);
        }

        // Column pass: `col_r` is 16 (10-bit) or BD=12 -> 18, so `i32` never overflows.
        let mut buf = [z; 64];
        if w == 4 {
            let mut clen = 0usize;
            let mut col_or = z;
            for (i, slot) in buf[..nr].iter_mut().enumerate() {
                let sr = &res[i * 4..i * 4 + 4];
                // SAFETY: `sr` has 4 contiguous `i32`s (16 bytes).
                let v = _mm256_zextsi128_si256(unsafe { _mm_loadu_si128(sr.as_ptr().cast()) });
                *slot = v;
                if _mm256_testz_si256(v, v) == 0 {
                    clen = i + 1;
                    col_or = _mm256_or_si256(col_or, v);
                }
            }
            if clen == 0 {
                return;
            }
            buf[nr..h].fill(z);
            av1_inv_1d_i32x8::<false>(&mut buf, p.col_kind, lh, clen, col_lim);
            let mut zmask = _mm_cmpeq_epi32(_mm256_castsi256_si128(col_or), _mm_setzero_si128());
            if p.flip_lr {
                zmask = _mm_shuffle_epi32::<0x1B>(zmask);
            }
            let z128 = _mm_setzero_si128();
            let mv128 = _mm256_castsi256_si128(max_v);
            let c8_128 = _mm_set1_epi32(8);
            for (i, &bv) in buf[..h].iter().enumerate() {
                let mut rv = _mm_srai_epi32::<4>(_mm_add_epi32(_mm256_castsi256_si128(bv), c8_128));
                if p.flip_lr {
                    rv = _mm_shuffle_epi32::<0x1B>(rv);
                }
                let yy = if p.flip_ud { h - i - 1 } else { i };
                let dr = &mut dst[yy * stride..yy * stride + 4];
                // SAFETY: `dr` has 4 contiguous `u16`s (8 bytes).
                unsafe {
                    let cur = _mm_cvtepu16_epi32(_mm_loadl_epi64(dr.as_ptr().cast()));
                    let upd = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(cur, rv), z128), mv128);
                    let out = _mm_blendv_epi8(upd, cur, zmask);
                    _mm_storel_epi64(dr.as_mut_ptr().cast(), _mm_packus_epi32(out, z128));
                }
            }
            return;
        }

        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        for j0 in (0..w).step_by(8) {
            let mut clen = 0usize;
            let mut col_or = z;
            for (i, slot) in buf[..nr].iter_mut().enumerate() {
                let sr = &res[i * w + j0..i * w + j0 + 8];
                // SAFETY: `sr` has 8 contiguous `i32`s (32 bytes).
                let v = unsafe { _mm256_loadu_si256(sr.as_ptr().cast()) };
                *slot = v;
                if _mm256_testz_si256(v, v) == 0 {
                    clen = i + 1;
                    col_or = _mm256_or_si256(col_or, v);
                }
            }
            if clen == 0 {
                continue;
            }
            buf[nr..h].fill(z);
            av1_inv_1d_i32x8::<false>(&mut buf, p.col_kind, lh, clen, col_lim);
            let mut zmask = _mm256_cmpeq_epi32(col_or, z);
            let x0 = if p.flip_lr {
                zmask = _mm256_permutevar8x32_epi32(zmask, rev);
                w - j0 - 8
            } else {
                j0
            };
            for (i, &bv) in buf[..h].iter().enumerate() {
                let mut rv = _mm256_srai_epi32::<4>(_mm256_add_epi32(bv, c8));
                if p.flip_lr {
                    rv = _mm256_permutevar8x32_epi32(rv, rev);
                }
                let yy = if p.flip_ud { h - i - 1 } else { i };
                let dr = &mut dst[yy * stride + x0..yy * stride + x0 + 8];
                // SAFETY: `dr` has 8 contiguous `u16`s (16 bytes).
                unsafe {
                    let cur = _mm256_cvtepu16_epi32(_mm_loadu_si128(dr.as_ptr().cast()));
                    let upd = clamp_i32x8(_mm256_add_epi32(cur, rv), z, max_v);
                    let out = _mm256_blendv_epi8(upd, cur, zmask);
                    _mm_storeu_si128(dr.as_mut_ptr().cast(), pack_i32x8_to_u16x8(out));
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_cdef_constrain_x16(diff: __m256i, thr: __m256i, adj: __m128i) -> __m256i {
        let ad = _mm256_abs_epi16(diff);
        let sh = _mm256_sra_epi16(ad, adj);
        let mag = _mm256_min_epi16(
            _mm256_max_epi16(_mm256_sub_epi16(thr, sh), _mm256_setzero_si256()),
            ad,
        );
        _mm256_sign_epi16(mag, diff)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_cdef_filter_interior_u16_avx2(
        src: &[u16],
        dst: &mut [u16],
        stride: usize,
        base: usize,
        p: &Av1CdefParams,
    ) {
        if (p.pri_str == 0 && p.sec_str == 0)
            || !scalar::av1_cdef_valid(src.len(), dst.len(), stride, base, p)
        {
            return;
        }
        // Keep `i16` accumulator strictly overflow-free (`12 * 8 * 255 = 24480 < 32767`).
        if p.pri_taps.iter().any(|t| t.unsigned_abs() > 8)
            || p.sec_taps.iter().any(|t| t.unsigned_abs() > 8)
        {
            scalar::av1_cdef_filter_interior_u16(src, dst, stride, base, p);
            return;
        }
        let w8 = p.w == 8;
        let h = usize::from(p.h);
        let st = stride as isize;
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
        let pri_adj = _mm_cvtsi32_si128(i32::from(p.pri_adj.min(15)));
        let sec_adj = _mm_cvtsi32_si128(i32::from(p.sec_adj.min(15)));
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        if w8 {
            let pri_thr = _mm256_set1_epi16(i16::from(p.pri_str));
            let sec_thr = _mm256_set1_epi16(i16::from(p.sec_str));
            let pt = [
                _mm256_set1_epi16(i16::from(p.pri_taps[0])),
                _mm256_set1_epi16(i16::from(p.pri_taps[1])),
            ];
            let stp = [
                _mm256_set1_epi16(i16::from(p.sec_taps[0])),
                _mm256_set1_epi16(i16::from(p.sec_taps[1])),
            ];
            let z = _mm256_setzero_si256();
            let c8 = _mm256_set1_epi16(8);
            let mut any_bits = z;
            let ld2 = |off: usize| -> __m256i {
                // SAFETY: `av1_cdef_valid` guarantees `[off..off+8]` and
                // `[off+stride..off+stride+8]` lie within `src` for `|dy|,|dx| <= 2`.
                unsafe {
                    _mm256_set_m128i(
                        _mm_loadu_si128(sp.add(off + stride).cast()),
                        _mm_loadu_si128(sp.add(off).cast()),
                    )
                }
            };
            for i in (0..h).step_by(2) {
                let rb = base + i * stride;
                let c = rb as isize;
                let x = ld2(rb);
                any_bits = _mm256_or_si256(any_bits, x);
                let mut sum = z;
                let mut mx = x;
                let mut mn = x;
                for k in 0..2 {
                    let p0 = ld2((c - po[k]) as usize);
                    let p1 = ld2((c + po[k]) as usize);
                    any_bits = _mm256_or_si256(any_bits, _mm256_or_si256(p0, p1));
                    mx = _mm256_max_epi16(mx, _mm256_max_epi16(p0, p1));
                    mn = _mm256_min_epi16(mn, _mm256_min_epi16(p0, p1));
                    if p.pri_str != 0 {
                        let cp = _mm256_add_epi16(
                            av1_cdef_constrain_x16(_mm256_sub_epi16(p0, x), pri_thr, pri_adj),
                            av1_cdef_constrain_x16(_mm256_sub_epi16(p1, x), pri_thr, pri_adj),
                        );
                        sum = _mm256_add_epi16(sum, _mm256_mullo_epi16(pt[k], cp));
                    }
                    for o in so[k] {
                        let s0 = ld2((c - o) as usize);
                        let s1 = ld2((c + o) as usize);
                        any_bits = _mm256_or_si256(any_bits, _mm256_or_si256(s0, s1));
                        mx = _mm256_max_epi16(mx, _mm256_max_epi16(s0, s1));
                        mn = _mm256_min_epi16(mn, _mm256_min_epi16(s0, s1));
                        if p.sec_str != 0 {
                            let cs = _mm256_add_epi16(
                                av1_cdef_constrain_x16(_mm256_sub_epi16(s0, x), sec_thr, sec_adj),
                                av1_cdef_constrain_x16(_mm256_sub_epi16(s1, x), sec_thr, sec_adj),
                            );
                            sum = _mm256_add_epi16(sum, _mm256_mullo_epi16(stp[k], cs));
                        }
                    }
                }
                let bias = _mm256_add_epi16(c8, _mm256_cmpgt_epi16(z, sum));
                let delta = _mm256_srai_epi16::<4>(_mm256_add_epi16(sum, bias));
                let out = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(x, delta), mn), mx);
                // SAFETY: `av1_cdef_valid` guarantees rows `i` and `i + 1` (8 `u16`s each) fit `dst`.
                unsafe {
                    _mm_storeu_si128(dp.add(rb).cast(), _mm256_castsi256_si128(out));
                    _mm_storeu_si128(
                        dp.add(rb + stride).cast(),
                        _mm256_extracti128_si256::<1>(out),
                    );
                }
            }
            if _mm256_testz_si256(any_bits, _mm256_set1_epi16(0xC000u16 as i16)) == 0 {
                scalar::av1_cdef_filter_interior_u16(src, dst, stride, base, p);
            }
        } else {
            let pri_thr = _mm_set1_epi16(i16::from(p.pri_str));
            let sec_thr = _mm_set1_epi16(i16::from(p.sec_str));
            let pt = [
                _mm_set1_epi16(i16::from(p.pri_taps[0])),
                _mm_set1_epi16(i16::from(p.pri_taps[1])),
            ];
            let stp = [
                _mm_set1_epi16(i16::from(p.sec_taps[0])),
                _mm_set1_epi16(i16::from(p.sec_taps[1])),
            ];
            let z = _mm_setzero_si128();
            let c8 = _mm_set1_epi16(8);
            let mut any_bits = z;
            let ld2 = |off: usize| -> __m128i {
                // SAFETY: `av1_cdef_valid` guarantees `[off..off+4]` and
                // `[off+stride..off+stride+4]` lie within `src` for `|dy|,|dx| <= 2`.
                unsafe {
                    _mm_unpacklo_epi64(
                        _mm_loadl_epi64(sp.add(off).cast()),
                        _mm_loadl_epi64(sp.add(off + stride).cast()),
                    )
                }
            };
            for i in (0..h).step_by(2) {
                let rb = base + i * stride;
                let c = rb as isize;
                let x = ld2(rb);
                any_bits = _mm_or_si128(any_bits, x);
                let mut sum = z;
                let mut mx = x;
                let mut mn = x;
                for k in 0..2 {
                    let p0 = ld2((c - po[k]) as usize);
                    let p1 = ld2((c + po[k]) as usize);
                    any_bits = _mm_or_si128(any_bits, _mm_or_si128(p0, p1));
                    mx = _mm_max_epi16(mx, _mm_max_epi16(p0, p1));
                    mn = _mm_min_epi16(mn, _mm_min_epi16(p0, p1));
                    if p.pri_str != 0 {
                        let cp = _mm_add_epi16(
                            av1_cdef_constrain_x8(_mm_sub_epi16(p0, x), pri_thr, pri_adj),
                            av1_cdef_constrain_x8(_mm_sub_epi16(p1, x), pri_thr, pri_adj),
                        );
                        sum = _mm_add_epi16(sum, _mm_mullo_epi16(pt[k], cp));
                    }
                    for o in so[k] {
                        let s0 = ld2((c - o) as usize);
                        let s1 = ld2((c + o) as usize);
                        any_bits = _mm_or_si128(any_bits, _mm_or_si128(s0, s1));
                        mx = _mm_max_epi16(mx, _mm_max_epi16(s0, s1));
                        mn = _mm_min_epi16(mn, _mm_min_epi16(s0, s1));
                        if p.sec_str != 0 {
                            let cs = _mm_add_epi16(
                                av1_cdef_constrain_x8(_mm_sub_epi16(s0, x), sec_thr, sec_adj),
                                av1_cdef_constrain_x8(_mm_sub_epi16(s1, x), sec_thr, sec_adj),
                            );
                            sum = _mm_add_epi16(sum, _mm_mullo_epi16(stp[k], cs));
                        }
                    }
                }
                let bias = _mm_add_epi16(c8, _mm_cmpgt_epi16(z, sum));
                let delta = _mm_srai_epi16::<4>(_mm_add_epi16(sum, bias));
                let out = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(x, delta), mn), mx);
                // SAFETY: `av1_cdef_valid` guarantees rows `i` and `i + 1` (4 `u16`s each) fit `dst`.
                unsafe {
                    _mm_storel_epi64(dp.add(rb).cast(), out);
                    _mm_storel_epi64(dp.add(rb + stride).cast(), _mm_srli_si128::<8>(out));
                }
            }
            if _mm_testz_si128(any_bits, _mm_set1_epi16(0xC000u16 as i16)) == 0 {
                scalar::av1_cdef_filter_interior_u16(src, dst, stride, base, p);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_lpf_core_i32x8(t: &mut [__m256i; 14], p: Av1LpfParams, bit_depth: u8) -> bool {
        let bd_shift = u32::from(bit_depth - 8);
        let fl = p.filter_len;
        let ones = _mm256_set1_epi32(-1);
        let limit = _mm256_set1_epi32(i32::from(p.limit) << bd_shift);
        let blimit = _mm256_set1_epi32(i32::from(p.blimit) << bd_shift);
        let (p3, p2, p1, p0, q0, q1, q2, q3) = (t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10]);
        let dp10 = _mm256_abs_epi32(_mm256_sub_epi32(p1, p0));
        let dq10 = _mm256_abs_epi32(_mm256_sub_epi32(q1, q0));
        let dpq0 = _mm256_abs_epi32(_mm256_sub_epi32(p0, q0));
        let dpq1 = _mm256_abs_epi32(_mm256_sub_epi32(p1, q1));
        let mut max_d = _mm256_max_epi32(dp10, dq10);
        if fl >= 6 {
            max_d = _mm256_max_epi32(
                max_d,
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(p2, p1)),
                    _mm256_abs_epi32(_mm256_sub_epi32(q2, q1)),
                ),
            );
        }
        if fl >= 8 {
            max_d = _mm256_max_epi32(
                max_d,
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(p3, p2)),
                    _mm256_abs_epi32(_mm256_sub_epi32(q3, q2)),
                ),
            );
        }
        let bval = _mm256_add_epi32(_mm256_slli_epi32::<1>(dpq0), _mm256_srai_epi32::<1>(dpq1));
        let bad = _mm256_or_si256(
            _mm256_cmpgt_epi32(max_d, limit),
            _mm256_cmpgt_epi32(bval, blimit),
        );
        let mask = _mm256_andnot_si256(bad, ones);
        if _mm256_testz_si256(mask, mask) != 0 {
            return false;
        }

        // Narrow 4-tap filter.
        let thresh = _mm256_set1_epi32(i32::from(p.thresh) << bd_shift);
        let hev = _mm256_cmpgt_epi32(_mm256_max_epi32(dp10, dq10), thresh);
        let mid = _mm256_set1_epi32(0x80i32 << bd_shift);
        let lo = _mm256_set1_epi32(-(1i32 << (bit_depth - 1)));
        let hi = _mm256_set1_epi32((1i32 << (bit_depth - 1)) - 1);
        let ps1 = _mm256_sub_epi32(p1, mid);
        let ps0 = _mm256_sub_epi32(p0, mid);
        let qs0 = _mm256_sub_epi32(q0, mid);
        let qs1 = _mm256_sub_epi32(q1, mid);
        let f0 = _mm256_and_si256(hev, clamp_i32x8(_mm256_sub_epi32(ps1, qs1), lo, hi));
        let d0 = _mm256_sub_epi32(qs0, ps0);
        let d0_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(d0), d0);
        let f = clamp_i32x8(_mm256_add_epi32(f0, d0_3), lo, hi);
        let c4 = _mm256_set1_epi32(4);
        let f1 = _mm256_srai_epi32::<3>(clamp_i32x8(_mm256_add_epi32(f, c4), lo, hi));
        let f2 = _mm256_srai_epi32::<3>(clamp_i32x8(
            _mm256_add_epi32(f, _mm256_set1_epi32(3)),
            lo,
            hi,
        ));
        let nq0 = _mm256_add_epi32(clamp_i32x8(_mm256_sub_epi32(qs0, f1), lo, hi), mid);
        let np0 = _mm256_add_epi32(clamp_i32x8(_mm256_add_epi32(ps0, f2), lo, hi), mid);
        let fh = _mm256_srai_epi32::<1>(_mm256_add_epi32(f1, _mm256_set1_epi32(1)));
        let nq1 = _mm256_add_epi32(clamp_i32x8(_mm256_sub_epi32(qs1, fh), lo, hi), mid);
        let np1 = _mm256_add_epi32(clamp_i32x8(_mm256_add_epi32(ps1, fh), lo, hi), mid);
        let m_no_hev = _mm256_andnot_si256(hev, mask);
        t[5] = _mm256_blendv_epi8(p1, np1, m_no_hev);
        t[6] = _mm256_blendv_epi8(p0, np0, mask);
        t[7] = _mm256_blendv_epi8(q0, nq0, mask);
        t[8] = _mm256_blendv_epi8(q1, nq1, m_no_hev);
        if fl == 4 {
            return true;
        }

        let flat_thr = _mm256_set1_epi32(1i32 << bd_shift);
        let mut mf1 = _mm256_max_epi32(
            _mm256_max_epi32(dp10, dq10),
            _mm256_max_epi32(
                _mm256_abs_epi32(_mm256_sub_epi32(p2, p0)),
                _mm256_abs_epi32(_mm256_sub_epi32(q2, q0)),
            ),
        );
        if fl >= 8 {
            mf1 = _mm256_max_epi32(
                mf1,
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(p3, p0)),
                    _mm256_abs_epi32(_mm256_sub_epi32(q3, q0)),
                ),
            );
        }
        let flat1 = _mm256_andnot_si256(_mm256_cmpgt_epi32(mf1, flat_thr), mask);
        if _mm256_testz_si256(flat1, flat1) != 0 {
            return true;
        }
        if fl == 6 {
            let p1_2 = _mm256_slli_epi32::<1>(p1);
            let p0_2 = _mm256_slli_epi32::<1>(p0);
            let q0_2 = _mm256_slli_epi32::<1>(q0);
            let q1_2 = _mm256_slli_epi32::<1>(q1);
            let p2_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(p2), p2);
            let q2_3 = _mm256_add_epi32(_mm256_slli_epi32::<1>(q2), q2);
            let r3 = |x| _mm256_srai_epi32::<3>(_mm256_add_epi32(x, c4));
            let o0 = r3(_mm256_add_epi32(
                _mm256_add_epi32(p2_3, p1_2),
                _mm256_add_epi32(p0_2, q0),
            ));
            let o1 = r3(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(p2, p1_2), _mm256_add_epi32(p0_2, q0_2)),
                q1,
            ));
            let o2 = r3(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(p1, p0_2), _mm256_add_epi32(q0_2, q1_2)),
                q2,
            ));
            let o3 = r3(_mm256_add_epi32(
                _mm256_add_epi32(p0, q0_2),
                _mm256_add_epi32(q1_2, q2_3),
            ));
            t[5] = _mm256_blendv_epi8(t[5], o0, flat1);
            t[6] = _mm256_blendv_epi8(t[6], o1, flat1);
            t[7] = _mm256_blendv_epi8(t[7], o2, flat1);
            t[8] = _mm256_blendv_epi8(t[8], o3, flat1);
            return true;
        }

        let r3 = |x| _mm256_srai_epi32::<3>(_mm256_add_epi32(x, c4));
        let s0 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_add_epi32(p3, p2), _mm256_add_epi32(p1, p0)),
            q0,
        );
        let o0 = r3(_mm256_add_epi32(
            _mm256_add_epi32(_mm256_slli_epi32::<1>(p3), s0),
            p2,
        ));
        let o1 = r3(_mm256_add_epi32(
            _mm256_add_epi32(p3, s0),
            _mm256_add_epi32(q1, p1),
        ));
        let o2 = r3(_mm256_add_epi32(
            _mm256_add_epi32(s0, q1),
            _mm256_add_epi32(q2, p0),
        ));
        let s1 = _mm256_add_epi32(
            _mm256_sub_epi32(s0, p3),
            _mm256_add_epi32(_mm256_add_epi32(q1, q2), q3),
        );
        let o3 = r3(_mm256_add_epi32(s1, q0));
        let o4 = r3(_mm256_add_epi32(
            _mm256_sub_epi32(s1, p2),
            _mm256_add_epi32(q3, q1),
        ));
        let o5 = r3(_mm256_add_epi32(
            _mm256_sub_epi32(_mm256_sub_epi32(s1, p2), p1),
            _mm256_add_epi32(_mm256_slli_epi32::<1>(q3), q2),
        ));
        t[4] = _mm256_blendv_epi8(t[4], o0, flat1);
        t[5] = _mm256_blendv_epi8(t[5], o1, flat1);
        t[6] = _mm256_blendv_epi8(t[6], o2, flat1);
        t[7] = _mm256_blendv_epi8(t[7], o3, flat1);
        t[8] = _mm256_blendv_epi8(t[8], o4, flat1);
        t[9] = _mm256_blendv_epi8(t[9], o5, flat1);
        if fl != 16 {
            return true;
        }

        let (p6, p5, p4, q4, q5, q6) = (t[0], t[1], t[2], t[11], t[12], t[13]);
        let mf2 = _mm256_max_epi32(
            _mm256_max_epi32(
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(p6, p0)),
                    _mm256_abs_epi32(_mm256_sub_epi32(q6, q0)),
                ),
                _mm256_max_epi32(
                    _mm256_abs_epi32(_mm256_sub_epi32(p5, p0)),
                    _mm256_abs_epi32(_mm256_sub_epi32(q5, q0)),
                ),
            ),
            _mm256_max_epi32(
                _mm256_abs_epi32(_mm256_sub_epi32(p4, p0)),
                _mm256_abs_epi32(_mm256_sub_epi32(q4, q0)),
            ),
        );
        let flat2 = _mm256_andnot_si256(_mm256_cmpgt_epi32(mf2, flat_thr), flat1);
        if _mm256_testz_si256(flat2, flat2) != 0 {
            return true;
        }
        let pad = [
            p6, p6, p6, p6, p6, p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, q6, q6, q6,
            q6, q6,
        ];
        let mut win = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(p6, _mm256_set1_epi32(6)), s0),
            _mm256_add_epi32(p5, p4),
        );
        let c8 = _mm256_set1_epi32(8);
        for k in 0..12 {
            let center = _mm256_add_epi32(_mm256_add_epi32(pad[k + 5], pad[k + 6]), pad[k + 7]);
            let nv = _mm256_srai_epi32::<4>(_mm256_add_epi32(_mm256_add_epi32(win, center), c8));
            t[1 + k] = _mm256_blendv_epi8(t[1 + k], nv, flat2);
            if k < 11 {
                win = _mm256_sub_epi32(_mm256_add_epi32(win, pad[k + 13]), pad[k]);
            }
        }
        true
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_lpf_h_edge_u16_avx2(
        plane: &mut [u16],
        base: usize,
        stride: usize,
        count: usize,
        p: Av1LpfParams,
        bit_depth: u8,
    ) {
        if !matches!(bit_depth, 10 | 12)
            || !scalar::av1_lpf_h_valid(plane.len(), base, stride, count, p.filter_len)
        {
            return;
        }
        let (r_lo, r_hi, w_lo, w_hi) = match p.filter_len {
            4 => (5usize, 9usize, 5usize, 9usize),
            6 => (4, 10, 5, 9),
            8 => (3, 11, 4, 10),
            _ => (0, 14, 1, 13),
        };
        let z = _mm256_setzero_si256();
        let pp = plane.as_mut_ptr();
        let row_off = |b: usize, idx: usize| -> usize {
            if idx < 7 {
                b - (7 - idx) * stride
            } else {
                b + (idx - 7) * stride
            }
        };
        let mut k = 0usize;
        while k + 8 <= count {
            let b = base + k;
            let mut t = [z; 14];
            for (idx, slot) in t[r_lo..r_hi].iter_mut().enumerate() {
                let off = row_off(b, r_lo + idx);
                // SAFETY: `av1_lpf_h_valid` ensures `[off..off+8]` lies within `plane`.
                *slot = unsafe { _mm256_cvtepu16_epi32(_mm_loadu_si128(pp.add(off).cast())) };
            }
            if av1_lpf_core_i32x8(&mut t, p, bit_depth) {
                for (idx, &tv) in t[w_lo..w_hi].iter().enumerate() {
                    let off = row_off(b, w_lo + idx);
                    // SAFETY: `av1_lpf_h_valid` ensures `[off..off+8]` lies within `plane`.
                    unsafe { _mm_storeu_si128(pp.add(off).cast(), pack_i32x8_to_u16x8(tv)) };
                }
            }
            k += 8;
        }
        if k + 4 <= count {
            let b = base + k;
            let mut t = [z; 14];
            for (idx, slot) in t[r_lo..r_hi].iter_mut().enumerate() {
                let off = row_off(b, r_lo + idx);
                // SAFETY: `av1_lpf_h_valid` ensures `[off..off+4]` lies within `plane`.
                *slot = unsafe { _mm256_cvtepu16_epi32(_mm_loadl_epi64(pp.add(off).cast())) };
            }
            if av1_lpf_core_i32x8(&mut t, p, bit_depth) {
                for (idx, &tv) in t[w_lo..w_hi].iter().enumerate() {
                    let off = row_off(b, w_lo + idx);
                    // SAFETY: `av1_lpf_h_valid` ensures `[off..off+4]` lies within `plane`.
                    unsafe { _mm_storel_epi64(pp.add(off).cast(), pack_i32x8_to_u16x8(tv)) };
                }
            }
            k += 4;
        }
        for j in k..count {
            scalar::av1_lpf_sample_u16(plane, base + j, stride, p, bit_depth);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_lpf_v_edge_u16_avx2(
        plane: &mut [u16],
        base: usize,
        stride: usize,
        count: usize,
        p: Av1LpfParams,
        bit_depth: u8,
    ) {
        if !matches!(bit_depth, 10 | 12)
            || !scalar::av1_lpf_v_valid(plane.len(), base, stride, count, p.filter_len)
        {
            return;
        }
        let z = _mm256_setzero_si256();
        let pp = plane.as_mut_ptr();
        let mut k = 0usize;
        while k + 4 <= count {
            let cnt = (count - k).min(8);
            let mut t = [z; 14];
            match p.filter_len {
                4 => {
                    let mut rows = [z; 8];
                    for (r, slot) in rows[..cnt].iter_mut().enumerate() {
                        let off = base + (k + r) * stride - 2;
                        // SAFETY: `av1_lpf_v_valid` guarantees `[off..off+4]` is in `plane`.
                        *slot =
                            unsafe { _mm256_cvtepu16_epi32(_mm_loadl_epi64(pp.add(off).cast())) };
                    }
                    let tr = transpose_8x8_epi32(rows);
                    t[5..9].copy_from_slice(&tr[..4]);
                    if av1_lpf_core_i32x8(&mut t, p, bit_depth) {
                        let out = transpose_8x8_epi32([t[5], t[6], t[7], t[8], z, z, z, z]);
                        for (r, &ov) in out[..cnt].iter().enumerate() {
                            let off = base + (k + r) * stride - 2;
                            // SAFETY: `av1_lpf_v_valid` guarantees `[off..off+4]` is in `plane`.
                            unsafe {
                                _mm_storel_epi64(pp.add(off).cast(), pack_i32x8_to_u16x8(ov));
                            }
                        }
                    }
                }
                6 => {
                    let mut rows = [z; 8];
                    for (r, slot) in rows[..cnt].iter_mut().enumerate() {
                        let off = base + (k + r) * stride - 3;
                        let mut tmp = [0u16; 8];
                        // SAFETY: `av1_lpf_v_valid` guarantees `[off..off+6]` is in `plane`,
                        // disjoint from stack `tmp` (8 `u16`s).
                        unsafe {
                            core::ptr::copy_nonoverlapping(pp.add(off), tmp.as_mut_ptr(), 6);
                            *slot = _mm256_cvtepu16_epi32(_mm_loadu_si128(tmp.as_ptr().cast()));
                        }
                    }
                    let tr = transpose_8x8_epi32(rows);
                    t[4..10].copy_from_slice(&tr[..6]);
                    if av1_lpf_core_i32x8(&mut t, p, bit_depth) {
                        let out = transpose_8x8_epi32([t[5], t[6], t[7], t[8], z, z, z, z]);
                        for (r, &ov) in out[..cnt].iter().enumerate() {
                            let off = base + (k + r) * stride - 2;
                            // SAFETY: `av1_lpf_v_valid` guarantees `[off..off+4]` is in `plane`.
                            unsafe {
                                _mm_storel_epi64(pp.add(off).cast(), pack_i32x8_to_u16x8(ov));
                            }
                        }
                    }
                }
                8 => {
                    let mut rows = [z; 8];
                    for (r, slot) in rows[..cnt].iter_mut().enumerate() {
                        let off = base + (k + r) * stride - 4;
                        // SAFETY: `av1_lpf_v_valid` guarantees `[off..off+8]` is in `plane`.
                        *slot =
                            unsafe { _mm256_cvtepu16_epi32(_mm_loadu_si128(pp.add(off).cast())) };
                    }
                    let tr = transpose_8x8_epi32(rows);
                    t[3..11].copy_from_slice(&tr);
                    if av1_lpf_core_i32x8(&mut t, p, bit_depth) {
                        let out =
                            transpose_8x8_epi32([t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10]]);
                        for (r, &ov) in out[..cnt].iter().enumerate() {
                            let off = base + (k + r) * stride - 4;
                            // SAFETY: `av1_lpf_v_valid` guarantees `[off..off+8]` is in `plane`.
                            unsafe {
                                _mm_storeu_si128(pp.add(off).cast(), pack_i32x8_to_u16x8(ov));
                            }
                        }
                    }
                }
                _ => {
                    let mut r_lo = [z; 8];
                    let mut r_hi = [z; 8];
                    for r in 0..cnt {
                        let b = base + (k + r) * stride;
                        // SAFETY: `av1_lpf_v_valid` guarantees `[b-7..b+7]` (14 `u16`s) is in `plane`.
                        unsafe {
                            r_lo[r] = _mm256_cvtepu16_epi32(_mm_loadu_si128(pp.add(b - 7).cast()));
                            r_hi[r] = _mm256_cvtepu16_epi32(_mm_loadu_si128(pp.add(b - 1).cast()));
                        }
                    }
                    let tl = transpose_8x8_epi32(r_lo);
                    let th = transpose_8x8_epi32(r_hi);
                    t[0..8].copy_from_slice(&tl);
                    t[8..14].copy_from_slice(&th[2..8]);
                    if av1_lpf_core_i32x8(&mut t, p, bit_depth) {
                        let ol =
                            transpose_8x8_epi32([t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]]);
                        let oh = transpose_8x8_epi32([t[9], t[10], t[11], t[12], z, z, z, z]);
                        for r in 0..cnt {
                            let b = base + (k + r) * stride;
                            // SAFETY: `[b-6..b+6]` (12 `u16`s) lies strictly inside `[b-7..b+7]`.
                            unsafe {
                                _mm_storeu_si128(pp.add(b - 6).cast(), pack_i32x8_to_u16x8(ol[r]));
                                _mm_storel_epi64(pp.add(b + 2).cast(), pack_i32x8_to_u16x8(oh[r]));
                            }
                        }
                    }
                }
            }
            k += cnt;
        }
        for j in k..count {
            scalar::av1_lpf_sample_u16(plane, base + j * stride, 1, p, bit_depth);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_wiener_chunk_u16_avx2(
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
            || !scalar::av1_rect_fits(dst.len(), stride, w, h)
        {
            return;
        }
        let bd12 = bit_depth == 12;
        let r0 = if bd12 { 5u32 } else { 3u32 };
        let r1 = if bd12 { 9u32 } else { 11u32 };
        let bd = u32::from(bit_depth);
        let offset = 1i32 << (bd + 7 - r0 - 1);
        let lo = _mm256_set1_epi32(-offset);
        let hi = _mm256_set1_epi32(((1i32 << (bd + 8 - r0)) - 1) - offset);
        let z = _mm256_setzero_si256();
        let max_v = _mm256_set1_epi32((1i32 << bd) - 1);
        let (vs0, vs1, vs2) = (
            i32::from(wiener[0][0]),
            i32::from(wiener[0][1]),
            i32::from(wiener[0][2]),
        );
        let (hs0, hs1, hs2) = (
            i32::from(wiener[1][0]),
            i32::from(wiener[1][1]),
            i32::from(wiener[1][2]),
        );
        let (h0, h1, h2, h3) = (
            _mm256_set1_epi32(hs0),
            _mm256_set1_epi32(hs1),
            _mm256_set1_epi32(hs2),
            _mm256_set1_epi32(128 - 2 * (hs0 + hs1 + hs2)),
        );
        let (v0, v1, v2, v3) = (
            _mm256_set1_epi32(vs0),
            _mm256_set1_epi32(vs1),
            _mm256_set1_epi32(vs2),
            _mm256_set1_epi32(128 - 2 * (vs0 + vs1 + vs2)),
        );
        let rnd0 = _mm256_set1_epi32(1i32 << (r0 - 1));
        let rnd1 = _mm256_set1_epi32(1i32 << (r1 - 1));
        let sh0 = _mm_cvtsi32_si128(r0 as i32);
        let sh1 = _mm_cvtsi32_si128(r1 as i32);

        let mut inter = [[0i32; 32]; 38];
        for (r, irow) in inter[..h + 6].iter_mut().enumerate() {
            let pr = pad[r].as_ptr();
            let ip = irow.as_mut_ptr();
            for c in (0..w).step_by(8) {
                // SAFETY: `w <= 32` implies `c <= 24`, so `c + 6 + 8 <= 38 == pad[r].len()`
                // and `c + 8 <= 32 == irow.len()`.
                unsafe {
                    let ld =
                        |d: usize| _mm256_cvtepu16_epi32(_mm_loadu_si128(pr.add(c + d).cast()));
                    let s0 = _mm256_mullo_epi32(h0, _mm256_add_epi32(ld(0), ld(6)));
                    let s1 = _mm256_mullo_epi32(h1, _mm256_add_epi32(ld(1), ld(5)));
                    let s2 = _mm256_mullo_epi32(h2, _mm256_add_epi32(ld(2), ld(4)));
                    let s3 = _mm256_mullo_epi32(h3, ld(3));
                    let sum = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                        rnd0,
                    );
                    _mm256_storeu_si256(
                        ip.add(c).cast(),
                        clamp_i32x8(_mm256_sra_epi32(sum, sh0), lo, hi),
                    );
                }
            }
        }
        for r in 0..h {
            let out = &mut dst[r * stride..r * stride + w];
            for c in (0..w).step_by(8) {
                // SAFETY: `r + 6 < h + 6 <= 38` and `c + 8 <= 32`.
                let packed = unsafe {
                    let ld = |d: usize| _mm256_loadu_si256(inter[r + d].as_ptr().add(c).cast());
                    let s0 = _mm256_mullo_epi32(v0, _mm256_add_epi32(ld(0), ld(6)));
                    let s1 = _mm256_mullo_epi32(v1, _mm256_add_epi32(ld(1), ld(5)));
                    let s2 = _mm256_mullo_epi32(v2, _mm256_add_epi32(ld(2), ld(4)));
                    let s3 = _mm256_mullo_epi32(v3, ld(3));
                    let sum = _mm256_add_epi32(
                        _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                        rnd1,
                    );
                    pack_i32x8_to_u16x8(clamp_i32x8(_mm256_sra_epi32(sum, sh1), z, max_v))
                };
                if c + 8 <= w {
                    // SAFETY: `c + 8 <= w == out.len()`.
                    unsafe { _mm_storeu_si128(out.as_mut_ptr().add(c).cast(), packed) };
                } else {
                    let mut tmp = [0u16; 8];
                    // SAFETY: `tmp` is 8 contiguous `u16`s (16 bytes).
                    unsafe { _mm_storeu_si128(tmp.as_mut_ptr().cast(), packed) };
                    out[c..w].copy_from_slice(&tmp[..w - c]);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn av1_yuv_to_u16x8_avx2(v: __m256, max_f: __m256) -> __m128i {
        // `_mm256_max_ps(NaN, 0.0)` yields `0.0`, matching `NaN.clamp(0.0, 1.0) as u16 == 0`.
        let c = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(1.0));
        let s = _mm256_mul_ps(c, max_f);
        let ti = _mm256_cvttps_epi32(s);
        let frac = _mm256_sub_ps(s, _mm256_cvtepi32_ps(ti));
        let ge_half = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(frac, _mm256_set1_ps(0.5)));
        pack_i32x8_to_u16x8(_mm256_sub_epi32(ti, ge_half))
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_yuv16_to_rgb_row_avx2(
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
        let y_off = _mm256_set1_ps(p.y_off);
        let y_scale = _mm256_set1_ps(p.y_scale);
        let c_mid = _mm256_set1_ps(p.c_mid);
        let c_scale = _mm256_set1_ps(p.c_scale);
        let k_rcr = _mm256_set1_ps(p.k_rcr);
        let k_bcb = _mm256_set1_ps(p.k_bcb);
        let k_gcb = _mm256_set1_ps(p.k_gcb);
        let k_gcr = _mm256_set1_ps(p.k_gcr);
        let max_f = _mm256_set1_ps(f32::from(max_val));
        // Shuffle 2 x RGBA16 (16 B) -> 2 x RGB16 (12 B) and pack 4 pixels (24 B) cleanly.
        let sh_rgb2 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1);
        let z128 = _mm_setzero_si128();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= y.len()`; chroma reads 4 (when `sx1`) or 8 `u16`s `<= uv_len`.
            let (yv, uv, vv) = unsafe {
                let y8 = _mm_loadu_si128(y.as_ptr().add(i).cast());
                if sx1 {
                    let ui = i >> 1;
                    let u4 = _mm_loadl_epi64(u.as_ptr().add(ui).cast());
                    let v4 = _mm_loadl_epi64(v.as_ptr().add(ui).cast());
                    (y8, _mm_unpacklo_epi16(u4, u4), _mm_unpacklo_epi16(v4, v4))
                } else {
                    (
                        y8,
                        _mm_loadu_si128(u.as_ptr().add(i).cast()),
                        _mm_loadu_si128(v.as_ptr().add(i).cast()),
                    )
                }
            };
            let yf = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(yv));
            let uf = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(uv));
            let vf = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(vv));
            let yn = _mm256_mul_ps(_mm256_sub_ps(yf, y_off), y_scale);
            let cb = _mm256_mul_ps(_mm256_sub_ps(uf, c_mid), c_scale);
            let cr = _mm256_mul_ps(_mm256_sub_ps(vf, c_mid), c_scale);
            let r = _mm256_add_ps(yn, _mm256_mul_ps(k_rcr, cr));
            let g = _mm256_sub_ps(
                _mm256_sub_ps(yn, _mm256_mul_ps(k_gcb, cb)),
                _mm256_mul_ps(k_gcr, cr),
            );
            let b = _mm256_add_ps(yn, _mm256_mul_ps(k_bcb, cb));
            let r16 = av1_yuv_to_u16x8_avx2(r, max_f);
            let g16 = av1_yuv_to_u16x8_avx2(g, max_f);
            let b16 = av1_yuv_to_u16x8_avx2(b, max_f);

            let rg0 = _mm_unpacklo_epi16(r16, g16);
            let rg1 = _mm_unpackhi_epi16(r16, g16);
            let bz0 = _mm_unpacklo_epi16(b16, z128);
            let bz1 = _mm_unpackhi_epi16(b16, z128);
            let p01 = _mm_shuffle_epi8(_mm_unpacklo_epi32(rg0, bz0), sh_rgb2);
            let p23 = _mm_shuffle_epi8(_mm_unpackhi_epi32(rg0, bz0), sh_rgb2);
            let p45 = _mm_shuffle_epi8(_mm_unpacklo_epi32(rg1, bz1), sh_rgb2);
            let p67 = _mm_shuffle_epi8(_mm_unpackhi_epi32(rg1, bz1), sh_rgb2);
            let w0 = _mm_or_si128(p01, _mm_slli_si128::<12>(p23));
            let w1 = _mm_or_si128(_mm_srli_si128::<4>(p23), _mm_slli_si128::<8>(p45));
            let w2 = _mm_or_si128(_mm_srli_si128::<8>(p45), _mm_slli_si128::<4>(p67));
            let op = out[i..i + 8].as_mut_ptr().cast::<u8>();
            // SAFETY: `out[i..i + 8]` is 8 x `[u16; 3]` = 48 contiguous writable bytes.
            unsafe {
                _mm_storeu_si128(op.cast(), w0);
                _mm_storeu_si128(op.add(16).cast(), w1);
                _mm_storeu_si128(op.add(32).cast(), w2);
            }
            i += 8;
        }
        if i < n {
            let ui = if sx1 { i >> 1 } else { i };
            scalar::av1_yuv16_to_rgb_row(
                &y[i..n],
                &u[ui..],
                &v[ui..],
                &mut out[i..n],
                sx1,
                p,
                max_val,
            );
        }
    }
}

pub(crate) mod tiff_dng_kernels {
    use core::arch::x86_64::*;

    use crate::scalar;

    /// Store the low 12 bytes of `v` into `dst` (unaligned).
    ///
    /// # Safety
    /// Caller must ensure `avx2` is enabled and `dst` is valid for 12 writable bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_u8x12(dst: *mut u8, v: __m128i) {
        // SAFETY: Caller guarantees `dst..dst+12` is writable; both stores are unaligned.
        unsafe {
            _mm_storel_epi64(dst.cast(), v);
            let w2 = _mm_extract_epi32::<2>(v) as u32;
            core::ptr::write_unaligned(dst.add(8).cast::<u32>(), w2);
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn tiff_unpredict_horizontal_row(
        row: &mut [u8],
        bytes_per_sample: usize,
        stride_samples: usize,
    ) {
        if stride_samples == 0 {
            return;
        }
        match bytes_per_sample {
            1 => {
                if matches!(stride_samples, 3 | 4 | 6 | 8) {
                    super::png_kernels::unfilter_sub_avx2(row, stride_samples);
                    return;
                }
                let len = row.len();
                let mut i = 0usize;
                match stride_samples {
                    1 => {
                        let bcast = _mm_set1_epi8(15);
                        let mut carry = _mm_setzero_si128();
                        let ptr = row.as_mut_ptr();
                        while i + 16 <= len {
                            // SAFETY: `i + 16 <= len`; unaligned 16-byte load/store.
                            unsafe {
                                let p = ptr.add(i).cast::<__m128i>();
                                let mut v = _mm_loadu_si128(p);
                                v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
                                v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
                                v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
                                v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
                                v = _mm_add_epi8(v, carry);
                                _mm_storeu_si128(p, v);
                                carry = _mm_shuffle_epi8(v, bcast);
                            }
                            i += 16;
                        }
                    }
                    2 => {
                        let bcast = _mm_setr_epi8(
                            14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
                        );
                        let mut carry = _mm_setzero_si128();
                        let ptr = row.as_mut_ptr();
                        while i + 16 <= len {
                            // SAFETY: `i + 16 <= len`; unaligned 16-byte load/store.
                            unsafe {
                                let p = ptr.add(i).cast::<__m128i>();
                                let mut v = _mm_loadu_si128(p);
                                v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
                                v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
                                v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
                                v = _mm_add_epi8(v, carry);
                                _mm_storeu_si128(p, v);
                                carry = _mm_shuffle_epi8(v, bcast);
                            }
                            i += 16;
                        }
                    }
                    _ => {}
                }
                for j in i.max(stride_samples)..len {
                    row[j] = row[j].wrapping_add(row[j - stride_samples]);
                }
            }
            2 => {
                let usable = (row.len() / 2) * 2;
                let mut i = 0usize;
                let ptr = row.as_mut_ptr();
                match stride_samples {
                    1 => {
                        let bcast = _mm_setr_epi8(
                            14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
                        );
                        let mut carry = _mm_setzero_si128();
                        while i + 16 <= usable {
                            // SAFETY: `i + 16 <= usable <= row.len()`; unaligned 16-byte access.
                            unsafe {
                                let p = ptr.add(i).cast::<__m128i>();
                                let mut v = _mm_loadu_si128(p);
                                v = _mm_add_epi16(v, _mm_slli_si128::<2>(v));
                                v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
                                v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
                                v = _mm_add_epi16(v, carry);
                                _mm_storeu_si128(p, v);
                                carry = _mm_shuffle_epi8(v, bcast);
                            }
                            i += 16;
                        }
                    }
                    2 => {
                        let mut carry = _mm_setzero_si128();
                        while i + 16 <= usable {
                            // SAFETY: `i + 16 <= usable <= row.len()`; unaligned 16-byte access.
                            unsafe {
                                let p = ptr.add(i).cast::<__m128i>();
                                let mut v = _mm_loadu_si128(p);
                                v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
                                v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
                                v = _mm_add_epi16(v, carry);
                                _mm_storeu_si128(p, v);
                                carry = _mm_shuffle_epi32::<0xFF>(v);
                            }
                            i += 16;
                        }
                    }
                    3 => {
                        let bcast =
                            _mm_setr_epi8(6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11, -1, -1, -1, -1);
                        let mut carry = _mm_setzero_si128();
                        while i + 16 <= usable {
                            // SAFETY: `i + 16 <= usable <= row.len()`; loads 16 bytes, stores 12.
                            unsafe {
                                let p = ptr.add(i);
                                let mut v = _mm_loadu_si128(p.cast());
                                v = _mm_add_epi16(v, _mm_slli_si128::<6>(v));
                                v = _mm_add_epi16(v, carry);
                                store_u8x12(p, v);
                                carry = _mm_shuffle_epi8(v, bcast);
                            }
                            i += 12;
                        }
                    }
                    4 => {
                        let mut carry = _mm_setzero_si128();
                        while i + 16 <= usable {
                            // SAFETY: `i + 16 <= usable <= row.len()`; unaligned 16-byte access.
                            unsafe {
                                let p = ptr.add(i).cast::<__m128i>();
                                let mut v = _mm_loadu_si128(p);
                                v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
                                v = _mm_add_epi16(v, carry);
                                _mm_storeu_si128(p, v);
                                carry = _mm_unpackhi_epi64(v, v);
                            }
                            i += 16;
                        }
                    }
                    _ => {}
                }
                let samples = row.as_chunks_mut::<2>().0;
                for j in (i / 2).max(stride_samples)..samples.len() {
                    let prev = u16::from_ne_bytes(samples[j - stride_samples]);
                    let cur = u16::from_ne_bytes(samples[j]);
                    samples[j] = cur.wrapping_add(prev).to_ne_bytes();
                }
            }
            4 => {
                let usable = (row.len() / 4) * 4;
                let mut i = 0usize;
                let ptr = row.as_mut_ptr();
                match stride_samples {
                    1 => {
                        let mut carry = _mm_setzero_si128();
                        while i + 16 <= usable {
                            // SAFETY: `i + 16 <= usable <= row.len()`; unaligned 16-byte access.
                            unsafe {
                                let p = ptr.add(i).cast::<__m128i>();
                                let mut v = _mm_loadu_si128(p);
                                v = _mm_add_epi32(v, _mm_slli_si128::<4>(v));
                                v = _mm_add_epi32(v, _mm_slli_si128::<8>(v));
                                v = _mm_add_epi32(v, carry);
                                _mm_storeu_si128(p, v);
                                carry = _mm_shuffle_epi32::<0xFF>(v);
                            }
                            i += 16;
                        }
                    }
                    2 => {
                        let mut carry = _mm_setzero_si128();
                        while i + 16 <= usable {
                            // SAFETY: `i + 16 <= usable <= row.len()`; unaligned 16-byte access.
                            unsafe {
                                let p = ptr.add(i).cast::<__m128i>();
                                let mut v = _mm_loadu_si128(p);
                                v = _mm_add_epi32(v, _mm_slli_si128::<8>(v));
                                v = _mm_add_epi32(v, carry);
                                _mm_storeu_si128(p, v);
                                carry = _mm_unpackhi_epi64(v, v);
                            }
                            i += 16;
                        }
                    }
                    3 => {
                        let mut carry = _mm_setzero_si128();
                        while i + 16 <= usable {
                            // SAFETY: `i + 16 <= usable <= row.len()`; loads 16 bytes, stores 12.
                            unsafe {
                                let p = ptr.add(i);
                                let v = _mm_add_epi32(_mm_loadu_si128(p.cast()), carry);
                                store_u8x12(p, v);
                                carry = v;
                            }
                            i += 12;
                        }
                    }
                    4 => {
                        let mut carry = _mm_setzero_si128();
                        while i + 16 <= usable {
                            // SAFETY: `i + 16 <= usable <= row.len()`; unaligned 16-byte access.
                            unsafe {
                                let p = ptr.add(i).cast::<__m128i>();
                                carry = _mm_add_epi32(_mm_loadu_si128(p), carry);
                                _mm_storeu_si128(p, carry);
                            }
                            i += 16;
                        }
                    }
                    _ => {}
                }
                let samples = row.as_chunks_mut::<4>().0;
                for j in (i / 4).max(stride_samples)..samples.len() {
                    let prev = u32::from_ne_bytes(samples[j - stride_samples]);
                    let cur = u32::from_ne_bytes(samples[j]);
                    samples[j] = cur.wrapping_add(prev).to_ne_bytes();
                }
            }
            _ => {}
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn tiff_predict_horizontal_row(
        row: &mut [u8],
        bytes_per_sample: usize,
        stride_samples: usize,
    ) {
        if stride_samples == 0 || !matches!(bytes_per_sample, 1 | 2 | 4) {
            return;
        }
        let Some(step) = stride_samples.checked_mul(bytes_per_sample) else {
            return;
        };
        let mut end = (row.len() / bytes_per_sample) * bytes_per_sample;
        if step >= end {
            return;
        }
        let ptr = row.as_mut_ptr();
        while end - step >= 32 {
            let pos = end - 32;
            // SAFETY: `step <= pos` and `pos + 32 == end <= row.len()`. Both loads complete
            // before storing to `pos..pos+32`, and reverse traversal leaves `< pos` unmodified.
            unsafe {
                let cur = _mm256_loadu_si256(ptr.add(pos).cast());
                let prev = _mm256_loadu_si256(ptr.add(pos - step).cast());
                let diff = match bytes_per_sample {
                    1 => _mm256_sub_epi8(cur, prev),
                    2 => _mm256_sub_epi16(cur, prev),
                    _ => _mm256_sub_epi32(cur, prev),
                };
                _mm256_storeu_si256(ptr.add(pos).cast(), diff);
            }
            end = pos;
        }
        scalar::tiff_predict_horizontal_row(&mut row[..end], bytes_per_sample, stride_samples);
    }

    /// # Safety
    /// Caller must ensure `avx2` is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn tiff_unpredict_fp_row(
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
        // SAFETY: Caller guarantees `avx2`.
        unsafe { tiff_unpredict_horizontal_row(tmp, 1, stride_samples) };
        let row_samples = n / bytes_per_sample;
        let mut s = 0usize;
        match bytes_per_sample {
            2 => {
                let p0 = &tmp[..row_samples];
                let p1 = &tmp[row_samples..n];
                let dst = row.as_mut_ptr();
                while s + 32 <= row_samples {
                    // SAFETY: `s + 32 <= row_samples` and `2 * (s + 32) <= n == row.len()`.
                    unsafe {
                        let lo_b = _mm256_loadu_si256(p1.as_ptr().add(s).cast());
                        let hi_b = _mm256_loadu_si256(p0.as_ptr().add(s).cast());
                        let u0 = _mm256_unpacklo_epi8(lo_b, hi_b);
                        let u1 = _mm256_unpackhi_epi8(lo_b, hi_b);
                        _mm256_storeu_si256(
                            dst.add(s * 2).cast(),
                            _mm256_permute2x128_si256::<0x20>(u0, u1),
                        );
                        _mm256_storeu_si256(
                            dst.add(s * 2 + 32).cast(),
                            _mm256_permute2x128_si256::<0x31>(u0, u1),
                        );
                    }
                    s += 32;
                }
                for (i, out) in row.as_chunks_mut::<2>().0[s..].iter_mut().enumerate() {
                    let k = s + i;
                    *out = [p1[k], p0[k]];
                }
            }
            3 => {
                let p0 = &tmp[..row_samples];
                let p1 = &tmp[row_samples..2 * row_samples];
                let p2 = &tmp[2 * row_samples..n];
                let m0_2 = _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
                let m0_1 = _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
                let m0_0 = _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);
                let m1_2 =
                    _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1);
                let m1_1 = _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10);
                let m1_0 = _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1);
                let m2_2 = _mm_setr_epi8(
                    -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1,
                );
                let m2_1 = _mm_setr_epi8(
                    -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1,
                );
                let m2_0 = _mm_setr_epi8(
                    10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15,
                );
                let dst = row.as_mut_ptr();
                while s + 16 <= row_samples {
                    // SAFETY: `s + 16 <= row_samples` and `3 * (s + 16) <= n == row.len()`.
                    unsafe {
                        let b0 = _mm_loadu_si128(p0.as_ptr().add(s).cast());
                        let b1 = _mm_loadu_si128(p1.as_ptr().add(s).cast());
                        let b2 = _mm_loadu_si128(p2.as_ptr().add(s).cast());
                        let o0 = _mm_or_si128(
                            _mm_or_si128(_mm_shuffle_epi8(b2, m0_2), _mm_shuffle_epi8(b1, m0_1)),
                            _mm_shuffle_epi8(b0, m0_0),
                        );
                        let o1 = _mm_or_si128(
                            _mm_or_si128(_mm_shuffle_epi8(b2, m1_2), _mm_shuffle_epi8(b1, m1_1)),
                            _mm_shuffle_epi8(b0, m1_0),
                        );
                        let o2 = _mm_or_si128(
                            _mm_or_si128(_mm_shuffle_epi8(b2, m2_2), _mm_shuffle_epi8(b1, m2_1)),
                            _mm_shuffle_epi8(b0, m2_0),
                        );
                        let d = dst.add(s * 3);
                        _mm_storeu_si128(d.cast(), o0);
                        _mm_storeu_si128(d.add(16).cast(), o1);
                        _mm_storeu_si128(d.add(32).cast(), o2);
                    }
                    s += 16;
                }
                for (i, out) in row.as_chunks_mut::<3>().0[s..].iter_mut().enumerate() {
                    let k = s + i;
                    *out = [p2[k], p1[k], p0[k]];
                }
            }
            4 => {
                let p0 = &tmp[..row_samples];
                let p1 = &tmp[row_samples..2 * row_samples];
                let p2 = &tmp[2 * row_samples..3 * row_samples];
                let p3 = &tmp[3 * row_samples..n];
                let dst = row.as_mut_ptr();
                while s + 16 <= row_samples {
                    // SAFETY: `s + 16 <= row_samples` and `4 * (s + 16) <= n == row.len()`.
                    unsafe {
                        let b3 = _mm_loadu_si128(p3.as_ptr().add(s).cast());
                        let b2 = _mm_loadu_si128(p2.as_ptr().add(s).cast());
                        let b1 = _mm_loadu_si128(p1.as_ptr().add(s).cast());
                        let b0 = _mm_loadu_si128(p0.as_ptr().add(s).cast());
                        let lo32 = _mm_unpacklo_epi8(b3, b2);
                        let hi32 = _mm_unpackhi_epi8(b3, b2);
                        let lo10 = _mm_unpacklo_epi8(b1, b0);
                        let hi10 = _mm_unpackhi_epi8(b1, b0);
                        let d = dst.add(s * 4);
                        _mm_storeu_si128(d.cast(), _mm_unpacklo_epi16(lo32, lo10));
                        _mm_storeu_si128(d.add(16).cast(), _mm_unpackhi_epi16(lo32, lo10));
                        _mm_storeu_si128(d.add(32).cast(), _mm_unpacklo_epi16(hi32, hi10));
                        _mm_storeu_si128(d.add(48).cast(), _mm_unpackhi_epi16(hi32, hi10));
                    }
                    s += 16;
                }
                for (i, out) in row.as_chunks_mut::<4>().0[s..].iter_mut().enumerate() {
                    let k = s + i;
                    *out = [p3[k], p2[k], p1[k], p0[k]];
                }
            }
            _ => {}
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn tiff_predict_fp_row(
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
        let mut s = 0usize;
        match bytes_per_sample {
            2 => {
                let (p0, p1) = tmp.split_at_mut(row_samples);
                let deint = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
                let src = row.as_ptr();
                while s + 16 <= row_samples {
                    // SAFETY: `s + 16 <= row_samples` and `2 * (s + 16) <= n == row.len()`.
                    unsafe {
                        let v0 = _mm_shuffle_epi8(_mm_loadu_si128(src.add(s * 2).cast()), deint);
                        let v1 =
                            _mm_shuffle_epi8(_mm_loadu_si128(src.add(s * 2 + 16).cast()), deint);
                        _mm_storeu_si128(p1.as_mut_ptr().add(s).cast(), _mm_unpacklo_epi64(v0, v1));
                        _mm_storeu_si128(p0.as_mut_ptr().add(s).cast(), _mm_unpackhi_epi64(v0, v1));
                    }
                    s += 16;
                }
                for (i, inp) in row.as_chunks::<2>().0[s..].iter().enumerate() {
                    let k = s + i;
                    p0[k] = inp[1];
                    p1[k] = inp[0];
                }
            }
            3 => {
                let (p0, rest) = tmp.split_at_mut(row_samples);
                let (p1, p2) = rest.split_at_mut(row_samples);
                let d2_0 =
                    _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                let d2_1 =
                    _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
                let d2_2 =
                    _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);
                let d1_0 =
                    _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                let d1_1 =
                    _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
                let d1_2 =
                    _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);
                let d0_0 =
                    _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                let d0_1 =
                    _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
                let d0_2 =
                    _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);
                let src = row.as_ptr();
                while s + 16 <= row_samples {
                    // SAFETY: `s + 16 <= row_samples` and `3 * (s + 16) <= n == row.len()`.
                    unsafe {
                        let sp = src.add(s * 3);
                        let v0 = _mm_loadu_si128(sp.cast());
                        let v1 = _mm_loadu_si128(sp.add(16).cast());
                        let v2 = _mm_loadu_si128(sp.add(32).cast());
                        let b2 = _mm_or_si128(
                            _mm_or_si128(_mm_shuffle_epi8(v0, d2_0), _mm_shuffle_epi8(v1, d2_1)),
                            _mm_shuffle_epi8(v2, d2_2),
                        );
                        let b1 = _mm_or_si128(
                            _mm_or_si128(_mm_shuffle_epi8(v0, d1_0), _mm_shuffle_epi8(v1, d1_1)),
                            _mm_shuffle_epi8(v2, d1_2),
                        );
                        let b0 = _mm_or_si128(
                            _mm_or_si128(_mm_shuffle_epi8(v0, d0_0), _mm_shuffle_epi8(v1, d0_1)),
                            _mm_shuffle_epi8(v2, d0_2),
                        );
                        _mm_storeu_si128(p2.as_mut_ptr().add(s).cast(), b2);
                        _mm_storeu_si128(p1.as_mut_ptr().add(s).cast(), b1);
                        _mm_storeu_si128(p0.as_mut_ptr().add(s).cast(), b0);
                    }
                    s += 16;
                }
                for (i, inp) in row.as_chunks::<3>().0[s..].iter().enumerate() {
                    let k = s + i;
                    p0[k] = inp[2];
                    p1[k] = inp[1];
                    p2[k] = inp[0];
                }
            }
            4 => {
                let (p0, rest) = tmp.split_at_mut(row_samples);
                let (p1, rest) = rest.split_at_mut(row_samples);
                let (p2, p3) = rest.split_at_mut(row_samples);
                let deint = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                let src = row.as_ptr();
                while s + 16 <= row_samples {
                    // SAFETY: `s + 16 <= row_samples` and `4 * (s + 16) <= n == row.len()`.
                    unsafe {
                        let sp = src.add(s * 4);
                        let v0 = _mm_shuffle_epi8(_mm_loadu_si128(sp.cast()), deint);
                        let v1 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(16).cast()), deint);
                        let v2 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(32).cast()), deint);
                        let v3 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(48).cast()), deint);
                        let t0 = _mm_unpacklo_epi32(v0, v1);
                        let t1 = _mm_unpackhi_epi32(v0, v1);
                        let t2 = _mm_unpacklo_epi32(v2, v3);
                        let t3 = _mm_unpackhi_epi32(v2, v3);
                        _mm_storeu_si128(p3.as_mut_ptr().add(s).cast(), _mm_unpacklo_epi64(t0, t2));
                        _mm_storeu_si128(p2.as_mut_ptr().add(s).cast(), _mm_unpackhi_epi64(t0, t2));
                        _mm_storeu_si128(p1.as_mut_ptr().add(s).cast(), _mm_unpacklo_epi64(t1, t3));
                        _mm_storeu_si128(p0.as_mut_ptr().add(s).cast(), _mm_unpackhi_epi64(t1, t3));
                    }
                    s += 16;
                }
                for (i, inp) in row.as_chunks::<4>().0[s..].iter().enumerate() {
                    let k = s + i;
                    p0[k] = inp[3];
                    p1[k] = inp[2];
                    p2[k] = inp[1];
                    p3[k] = inp[0];
                }
            }
            _ => {}
        }
        let head = stride_samples.min(n);
        row[..head].copy_from_slice(&tmp[..head]);
        let mut i = head;
        while i + 32 <= n {
            // SAFETY: `stride_samples <= i` (when `head < n`) and `i + 32 <= n`.
            unsafe {
                let cur = _mm256_loadu_si256(tmp.as_ptr().add(i).cast());
                let prev = _mm256_loadu_si256(tmp.as_ptr().add(i - stride_samples).cast());
                _mm256_storeu_si256(row.as_mut_ptr().add(i).cast(), _mm256_sub_epi8(cur, prev));
            }
            i += 32;
        }
        for j in i..n {
            row[j] = tmp[j].wrapping_sub(tmp[j - stride_samples]);
        }
    }

    /// Bit-exact `if v.is_nan() { 0.0 } else { v.clamp(0.0, max) }` (preserves `-0.0`).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp_finite_ps128(v: __m128, zero: __m128, max_v: __m128) -> __m128 {
        let ord = _mm_cmp_ps::<_CMP_ORD_Q>(v, v);
        let c = _mm_min_ps(max_v, _mm_max_ps(zero, v));
        _mm_and_ps(c, ord)
    }

    /// Bit-exact 8-wide `if v.is_nan() { 0.0 } else { v.clamp(0.0, max) }` (preserves `-0.0`).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp_finite_ps256(v: __m256, zero: __m256, max_v: __m256) -> __m256 {
        let ord = _mm256_cmp_ps::<_CMP_ORD_Q>(v, v);
        let c = _mm256_min_ps(max_v, _mm256_max_ps(zero, v));
        _mm256_and_ps(c, ord)
    }

    /// # Safety
    /// Caller must ensure `avx2` is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn dng_fix_vignette_radial_row_f32(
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
        if !matches!(planes, 1 | 3) {
            scalar::dng_fix_vignette_radial_row_f32(row, dx2, dy2, coeffs, planes, max_sample);
            return;
        }
        let n = dx2.len().min(row.len() / planes);
        let dy2_v = _mm256_set1_pd(dy2);
        let one = _mm256_set1_pd(1.0);
        let c0 = _mm256_set1_pd(coeffs[0]);
        let c1 = _mm256_set1_pd(coeffs[1]);
        let c2 = _mm256_set1_pd(coeffs[2]);
        let c3 = _mm256_set1_pd(coeffs[3]);
        let c4 = _mm256_set1_pd(coeffs[4]);
        let abs_mask = _mm256_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
        let f64_max = _mm256_set1_pd(f64::MAX);
        let zero_pd = _mm256_setzero_pd();
        let max_pd = _mm256_set1_pd(f64::from(max_sample));
        let zero_ps = _mm_setzero_ps();
        let max_ps = _mm_set1_ps(max_sample);

        let mut x = 0usize;
        while x + 4 <= n {
            // SAFETY: `x + 4 <= n <= dx2.len()`; unaligned 4-lane `f64` load.
            let dx2_v = unsafe { _mm256_loadu_pd(dx2.as_ptr().add(x)) };
            let r2 = _mm256_add_pd(dx2_v, dy2_v);
            let mut g64 = _mm256_add_pd(c3, _mm256_mul_pd(r2, c4));
            g64 = _mm256_add_pd(c2, _mm256_mul_pd(r2, g64));
            g64 = _mm256_add_pd(c1, _mm256_mul_pd(r2, g64));
            g64 = _mm256_add_pd(c0, _mm256_mul_pd(r2, g64));
            g64 = _mm256_add_pd(one, _mm256_mul_pd(r2, g64));
            let fin = _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_and_pd(g64, abs_mask), f64_max);
            if _mm256_movemask_pd(fin) != 0xF {
                scalar::dng_fix_vignette_radial_row_f32(
                    &mut row[x * planes..(x + 4) * planes],
                    &dx2[x..x + 4],
                    dy2,
                    coeffs,
                    planes,
                    max_sample,
                );
                x += 4;
                continue;
            }
            let g64 = _mm256_min_pd(max_pd, _mm256_max_pd(zero_pd, g64));
            let g = _mm256_cvtpd_ps(g64);
            if planes == 1 {
                // SAFETY: `x + 4 <= n <= row.len()`; unaligned 4-lane `f32` load/store.
                unsafe {
                    let p = row.as_mut_ptr().add(x);
                    let v = _mm_mul_ps(_mm_loadu_ps(p), g);
                    _mm_storeu_ps(p, clamp_finite_ps128(v, zero_ps, max_ps));
                }
            } else {
                let ga = _mm_shuffle_ps::<0b01_00_00_00>(g, g);
                let gb = _mm_shuffle_ps::<0b10_10_01_01>(g, g);
                let gc = _mm_shuffle_ps::<0b11_11_11_10>(g, g);
                // SAFETY: `(x + 4) * 3 <= n * 3 <= row.len()`; unaligned 12-float load/store.
                unsafe {
                    let p = row.as_mut_ptr().add(x * 3);
                    let v0 = _mm_mul_ps(_mm_loadu_ps(p), ga);
                    let v1 = _mm_mul_ps(_mm_loadu_ps(p.add(4)), gb);
                    let v2 = _mm_mul_ps(_mm_loadu_ps(p.add(8)), gc);
                    _mm_storeu_ps(p, clamp_finite_ps128(v0, zero_ps, max_ps));
                    _mm_storeu_ps(p.add(4), clamp_finite_ps128(v1, zero_ps, max_ps));
                    _mm_storeu_ps(p.add(8), clamp_finite_ps128(v2, zero_ps, max_ps));
                }
            }
            x += 4;
        }
        if x < n {
            scalar::dng_fix_vignette_radial_row_f32(
                &mut row[x * planes..n * planes],
                &dx2[x..n],
                dy2,
                coeffs,
                planes,
                max_sample,
            );
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn dng_gain_map_span_f32(
        row: &mut [f32],
        fx: &[f32],
        params: &[f32; 6],
        stride: usize,
    ) {
        let [g00, dg0, g01, dg1, fy, max_sample] = *params;
        if stride == 0 || row.is_empty() || max_sample.is_nan() || max_sample < 0.0 {
            return;
        }
        if !matches!(stride, 1..=3) {
            scalar::dng_gain_map_span_f32(row, fx, params, stride);
            return;
        }
        let max_n = (row.len() - 1) / stride + 1;
        let n = fx.len().min(max_n);
        let g00_v = _mm256_set1_ps(g00);
        let dg0_v = _mm256_set1_ps(dg0);
        let g01_v = _mm256_set1_ps(g01);
        let dg1_v = _mm256_set1_ps(dg1);
        let fy_v = _mm256_set1_ps(fy);
        let zero = _mm256_setzero_ps();
        let max_v = _mm256_set1_ps(max_sample);

        let mut i = 0usize;
        match stride {
            1 => {
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n <= fx.len().min(row.len())`.
                    unsafe {
                        let f = _mm256_loadu_ps(fx.as_ptr().add(i));
                        let top = _mm256_add_ps(g00_v, _mm256_mul_ps(f, dg0_v));
                        let bot = _mm256_add_ps(g01_v, _mm256_mul_ps(f, dg1_v));
                        let gain = _mm256_add_ps(top, _mm256_mul_ps(fy_v, _mm256_sub_ps(bot, top)));
                        let p = row.as_mut_ptr().add(i);
                        let v = _mm256_mul_ps(_mm256_loadu_ps(p), gain);
                        _mm256_storeu_ps(p, clamp_finite_ps256(v, zero, max_v));
                    }
                    i += 8;
                }
            }
            2 => {
                while i + 8 <= n && i * 2 + 16 <= row.len() {
                    // SAFETY: `i + 8 <= fx.len()` and `i * 2 + 16 <= row.len()`.
                    unsafe {
                        let f = _mm256_loadu_ps(fx.as_ptr().add(i));
                        let top = _mm256_add_ps(g00_v, _mm256_mul_ps(f, dg0_v));
                        let bot = _mm256_add_ps(g01_v, _mm256_mul_ps(f, dg1_v));
                        let gain = _mm256_add_ps(top, _mm256_mul_ps(fy_v, _mm256_sub_ps(bot, top)));
                        let lo = _mm256_unpacklo_ps(gain, gain);
                        let hi = _mm256_unpackhi_ps(gain, gain);
                        let g0 = _mm256_permute2f128_ps::<0x20>(lo, hi);
                        let g1 = _mm256_permute2f128_ps::<0x31>(lo, hi);
                        let p = row.as_mut_ptr().add(i * 2);
                        let r0 = _mm256_loadu_ps(p);
                        let r1 = _mm256_loadu_ps(p.add(8));
                        let c0 = clamp_finite_ps256(_mm256_mul_ps(r0, g0), zero, max_v);
                        let c1 = clamp_finite_ps256(_mm256_mul_ps(r1, g1), zero, max_v);
                        _mm256_storeu_ps(p, _mm256_blend_ps::<0x55>(r0, c0));
                        _mm256_storeu_ps(p.add(8), _mm256_blend_ps::<0x55>(r1, c1));
                    }
                    i += 8;
                }
            }
            3 => {
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n <= fx.len()` and `(i + 7) * 3 < row.len()`.
                    unsafe {
                        let f = _mm256_loadu_ps(fx.as_ptr().add(i));
                        let top = _mm256_add_ps(g00_v, _mm256_mul_ps(f, dg0_v));
                        let bot = _mm256_add_ps(g01_v, _mm256_mul_ps(f, dg1_v));
                        let gain = _mm256_add_ps(top, _mm256_mul_ps(fy_v, _mm256_sub_ps(bot, top)));
                        let p = row.as_mut_ptr().add(i * 3);
                        let vals = _mm256_setr_ps(
                            *p,
                            *p.add(3),
                            *p.add(6),
                            *p.add(9),
                            *p.add(12),
                            *p.add(15),
                            *p.add(18),
                            *p.add(21),
                        );
                        let res = clamp_finite_ps256(_mm256_mul_ps(vals, gain), zero, max_v);
                        let mut out = [0.0f32; 8];
                        _mm256_storeu_ps(out.as_mut_ptr(), res);
                        *p = out[0];
                        *p.add(3) = out[1];
                        *p.add(6) = out[2];
                        *p.add(9) = out[3];
                        *p.add(12) = out[4];
                        *p.add(15) = out[5];
                        *p.add(18) = out[6];
                        *p.add(21) = out[7];
                    }
                    i += 8;
                }
            }
            _ => {}
        }
        if i < n {
            scalar::dng_gain_map_span_f32(&mut row[i * stride..], &fx[i..n], params, stride);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_stride6_pd4(ptr: *const f32, max_bits: &mut u32) -> __m256d {
        // SAFETY: caller verified `ptr + {0, 6, 12, 18}` are all within the source slice.
        let (a, b, c, d) = unsafe { (*ptr, *ptr.add(6), *ptr.add(12), *ptr.add(18)) };
        *max_bits = (*max_bits)
            .max(a.to_bits())
            .max(b.to_bits())
            .max(c.to_bits())
            .max(d.to_bits());
        _mm256_cvtps_pd(_mm_setr_ps(a, b, c, d))
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn xtrans_green_phase_f32(
        plane: &[f32],
        start: usize,
        count: usize,
        dirs: &[[f64; 5]],
        dir_offs: &[[isize; 4]],
        out: &mut [f32],
        out_stride: usize,
    ) -> bool {
        if count == 0 {
            return true;
        }
        if !scalar::xtrans_green_bounds_ok(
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
        if !scalar::xtrans_green_params_fast(dirs) {
            return scalar::xtrans_green_phase_f32(
                plane, start, count, dirs, dir_offs, out, out_stride,
            );
        }

        const F32_MAX_BITS: u32 = 0x7f7f_ffff;
        let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MAX));
        let zero = _mm256_setzero_pd();
        let half = _mm256_set1_pd(0.5);
        let one = _mm256_set1_pd(1.0);
        let eps_sq = _mm256_set1_pd(1e-8);
        let f32_max = _mm256_set1_pd(f64::from(f32::MAX));
        let p_base = plane.as_ptr();

        let mut all_ok = true;
        let mut i = 0usize;
        while i + 4 <= count {
            let idx = start + i * 6;
            let mut max_bits = 0u32;
            // SAFETY: `xtrans_green_bounds_ok` guarantees `idx + {0,6,12,18}` and every active
            // tap offset from them lie strictly inside `0..plane.len()`.
            let c = unsafe { load_stride6_pd4(p_base.add(idx), &mut max_bits) };
            let mut base = zero;
            let mut diff_sum = zero;
            let mut w_sum = zero;
            for (di, (d, o)) in dirs.iter().zip(dir_offs).enumerate() {
                let [t, span_step, dist_penalty, cn_step, cp_step] = *d;
                // SAFETY: `o[0]` and `o[1]` verified in bounds for `[start, last]` above.
                let (g_neg, g_pos) = unsafe {
                    (
                        load_stride6_pd4(p_base.add(idx.wrapping_add_signed(o[0])), &mut max_bits),
                        load_stride6_pd4(p_base.add(idx.wrapping_add_signed(o[1])), &mut max_bits),
                    )
                };
                let delta = _mm256_sub_pd(g_pos, g_neg);
                let g_est = _mm256_add_pd(g_neg, _mm256_mul_pd(delta, _mm256_set1_pd(t)));
                let mut grad =
                    _mm256_div_pd(_mm256_and_pd(delta, abs_mask), _mm256_set1_pd(span_step));
                if cn_step != 0.0 {
                    // SAFETY: `o[2]` verified in bounds when `cn_step != 0.0`.
                    let cn = unsafe {
                        load_stride6_pd4(p_base.add(idx.wrapping_add_signed(o[2])), &mut max_bits)
                    };
                    let term = _mm256_div_pd(
                        _mm256_mul_pd(half, _mm256_and_pd(_mm256_sub_pd(c, cn), abs_mask)),
                        _mm256_set1_pd(cn_step),
                    );
                    grad = _mm256_add_pd(grad, term);
                }
                if cp_step != 0.0 {
                    // SAFETY: `o[3]` verified in bounds when `cp_step != 0.0`.
                    let cp = unsafe {
                        load_stride6_pd4(p_base.add(idx.wrapping_add_signed(o[3])), &mut max_bits)
                    };
                    let term = _mm256_div_pd(
                        _mm256_mul_pd(half, _mm256_and_pd(_mm256_sub_pd(c, cp), abs_mask)),
                        _mm256_set1_pd(cp_step),
                    );
                    grad = _mm256_add_pd(grad, term);
                }
                let denom = _mm256_mul_pd(
                    _mm256_set1_pd(dist_penalty),
                    _mm256_add_pd(_mm256_mul_pd(grad, grad), eps_sq),
                );
                let weight = _mm256_div_pd(one, denom);
                if di == 0 {
                    base = g_est;
                    w_sum = weight;
                } else {
                    diff_sum =
                        _mm256_add_pd(diff_sum, _mm256_mul_pd(weight, _mm256_sub_pd(g_est, base)));
                    w_sum = _mm256_add_pd(w_sum, weight);
                }
            }
            if max_bits <= F32_MAX_BITS {
                let res = _mm256_add_pd(base, _mm256_div_pd(diff_sum, w_sum));
                let clamped = _mm256_min_pd(f32_max, _mm256_max_pd(zero, res));
                let narrow = _mm256_cvtpd_ps(clamped);
                let mut tmp = [0.0f32; 4];
                // SAFETY: `tmp` is 4 `f32`s and `(i + 3) * out_stride < out.len()`.
                unsafe {
                    _mm_storeu_ps(tmp.as_mut_ptr(), narrow);
                    let dst = out.as_mut_ptr().add(i * out_stride);
                    *dst = tmp[0];
                    *dst.add(out_stride) = tmp[1];
                    *dst.add(2 * out_stride) = tmp[2];
                    *dst.add(3 * out_stride) = tmp[3];
                }
            } else {
                all_ok &= scalar::xtrans_green_phase_f32(
                    plane,
                    idx,
                    4,
                    dirs,
                    dir_offs,
                    &mut out[i * out_stride..],
                    out_stride,
                );
            }
            i += 4;
        }
        if i < count {
            all_ok &= scalar::xtrans_green_phase_f32(
                plane,
                start + i * 6,
                count - i,
                dirs,
                dir_offs,
                &mut out[i * out_stride..],
                out_stride,
            );
        }
        all_ok
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn xtrans_chroma_phase_f32(
        plane: &[f32],
        green: &[f32],
        layout: &[usize; 4],
        tap_offs: &[[isize; 2]],
        tap_d2: &[f64],
        out: &mut [f32],
    ) -> bool {
        let [plane_start, green_start, count, out_stride] = *layout;
        if count == 0 {
            return true;
        }
        if !scalar::xtrans_chroma_bounds_ok(
            plane.len(),
            green.len(),
            layout,
            tap_offs,
            tap_d2,
            out.len(),
        ) {
            return false;
        }
        if !scalar::xtrans_chroma_params_fast(tap_d2) {
            return scalar::xtrans_chroma_phase_f32(plane, green, layout, tap_offs, tap_d2, out);
        }

        const F32_MAX_BITS: u32 = 0x7f7f_ffff;
        let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MAX));
        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.0);
        let two = _mm256_set1_pd(2.0);
        let eps = _mm256_set1_pd(1e-5);
        let eps_sq = _mm256_set1_pd(1e-6);
        let f32_max = _mm256_set1_pd(f64::from(f32::MAX));
        let p_base = plane.as_ptr();
        let g_base = green.as_ptr();

        let mut all_ok = true;
        let mut i = 0usize;
        while i + 4 <= count {
            let p_idx = plane_start + i * 6;
            let g_idx = green_start + i * 6;
            let mut max_bits = 0u32;
            // SAFETY: `xtrans_chroma_bounds_ok` guarantees `g_idx + {0,6,12,18} < green.len()`.
            let g_c = unsafe { load_stride6_pd4(g_base.add(g_idx), &mut max_bits) };
            let g_c_eps = _mm256_add_pd(g_c, eps);
            let mut base = zero;
            let mut diff_sum = zero;
            let mut w_sum = zero;
            for (ti, (&[po, go], &d2)) in tap_offs.iter().zip(tap_d2).enumerate() {
                // SAFETY: `po` and `go` verified in bounds for `[start, last]` above.
                let (c_n, g_n) = unsafe {
                    (
                        load_stride6_pd4(p_base.add(p_idx.wrapping_add_signed(po)), &mut max_bits),
                        load_stride6_pd4(g_base.add(g_idx.wrapping_add_signed(go)), &mut max_bits),
                    )
                };
                let dg = _mm256_sub_pd(g_c, g_n);
                let g_diff = _mm256_and_pd(dg, abs_mask);
                let ratio = _mm256_div_pd(_mm256_mul_pd(c_n, g_c_eps), _mm256_add_pd(g_n, eps));
                let cap = _mm256_add_pd(c_n, _mm256_mul_pd(two, _mm256_max_pd(dg, zero)));
                let clamped_ratio = _mm256_min_pd(cap, _mm256_max_pd(zero, ratio));
                let eq = _mm256_cmp_pd::<_CMP_EQ_OQ>(g_c, g_n);
                let est = _mm256_blendv_pd(clamped_ratio, c_n, eq);
                let denom = _mm256_mul_pd(
                    _mm256_set1_pd(d2),
                    _mm256_add_pd(_mm256_mul_pd(g_diff, g_diff), eps_sq),
                );
                let weight = _mm256_div_pd(one, denom);
                if ti == 0 {
                    base = est;
                    w_sum = weight;
                } else {
                    diff_sum =
                        _mm256_add_pd(diff_sum, _mm256_mul_pd(weight, _mm256_sub_pd(est, base)));
                    w_sum = _mm256_add_pd(w_sum, weight);
                }
            }
            if max_bits <= F32_MAX_BITS {
                let res = _mm256_add_pd(base, _mm256_div_pd(diff_sum, w_sum));
                let clamped = _mm256_min_pd(f32_max, _mm256_max_pd(zero, res));
                let narrow = _mm256_cvtpd_ps(clamped);
                let mut tmp = [0.0f32; 4];
                // SAFETY: `tmp` is 4 `f32`s and `(i + 3) * out_stride < out.len()`.
                unsafe {
                    _mm_storeu_ps(tmp.as_mut_ptr(), narrow);
                    let dst = out.as_mut_ptr().add(i * out_stride);
                    *dst = tmp[0];
                    *dst.add(out_stride) = tmp[1];
                    *dst.add(2 * out_stride) = tmp[2];
                    *dst.add(3 * out_stride) = tmp[3];
                }
            } else {
                all_ok &= scalar::xtrans_chroma_phase_f32(
                    plane,
                    green,
                    &[p_idx, g_idx, 4, out_stride],
                    tap_offs,
                    tap_d2,
                    &mut out[i * out_stride..],
                );
            }
            i += 4;
        }
        if i < count {
            all_ok &= scalar::xtrans_chroma_phase_f32(
                plane,
                green,
                &[
                    plane_start + i * 6,
                    green_start + i * 6,
                    count - i,
                    out_stride,
                ],
                tap_offs,
                tap_d2,
                &mut out[i * out_stride..],
            );
        }
        all_ok
    }
}

pub(crate) mod raw_kernels {
    use core::arch::x86_64::*;

    use crate::scalar::{self, crx_inv53_even_at, crx_inv53_odd_sat};
    use crate::{CrxBitState, CrxLlRowStream, crx_fast};

    const INV53_OVF_MASK: i32 = !0x1FFF_FFFF;
    const DQ_VAL_OVF_MASK: i32 = !0x0003_FFFF;
    const DQ_STEP_MAX: u32 = 4096;

    /// # Safety
    /// Caller must ensure `avx2` CPU support is available at runtime.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fold_abs(v: __m256i) -> __m256i {
        _mm256_xor_si256(v, _mm256_srai_epi32(v, 31))
    }

    /// # Safety
    /// Caller must ensure `avx2` CPU support is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn crx_inv53_h_i32_avx2(
        l: &[i32],
        h: &[i32],
        has_left: bool,
        out: &mut [i32],
    ) {
        let n = out.len();
        let nl = n.div_ceil(2);
        let h_off = usize::from(has_left);
        if n < 36 || l.len() < nl || h.len() < 18 + h_off {
            scalar::crx_inv53_h_i32(l, h, has_left, out);
            return;
        }
        let end = nl.min(h.len() - h_off);
        let lp = l.as_ptr();
        let hp_base = h.as_ptr();
        let op = out.as_mut_ptr();
        let two = _mm256_set1_epi32(2);
        let mut ovf = _mm256_setzero_si256();

        // SAFETY: `end >= 17`, so `l[1..9]`, `h[h_off..h_off+8]`, and `h[1+h_off..9+h_off]` fit.
        let (mut e_cur, mut hc_cur) = unsafe {
            let lv = _mm256_loadu_si256(lp.add(1).cast());
            let hp = _mm256_loadu_si256(hp_base.add(h_off).cast());
            let hc = _mm256_loadu_si256(hp_base.add(1 + h_off).cast());
            ovf = _mm256_or_si256(ovf, fold_abs(lv));
            ovf = _mm256_or_si256(ovf, fold_abs(hp));
            ovf = _mm256_or_si256(ovf, fold_abs(hc));
            let d = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(hp, hc), two), 2);
            (_mm256_sub_epi32(lv, d), hc)
        };

        let mut i = 1usize;
        while i + 16 <= end {
            // SAFETY: `i + 16 <= end <= min(nl, h.len() - h_off)` and `2*i + 16 < 2*(i+15) < n`.
            unsafe {
                let j = i + 8;
                let lv = _mm256_loadu_si256(lp.add(j).cast());
                let hp = _mm256_loadu_si256(hp_base.add(j + h_off - 1).cast());
                let hc_next = _mm256_loadu_si256(hp_base.add(j + h_off).cast());
                ovf = _mm256_or_si256(ovf, fold_abs(lv));
                ovf = _mm256_or_si256(ovf, fold_abs(hc_next));
                let d = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(hp, hc_next), two), 2);
                let e_next = _mm256_sub_epi32(lv, d);

                let hi = _mm256_permute2x128_si256(e_cur, e_next, 0x21);
                let e1 = _mm256_alignr_epi8(hi, e_cur, 4);
                let avg = _mm256_srai_epi32(_mm256_add_epi32(e_cur, e1), 1);
                let o = _mm256_add_epi32(hc_cur, avg);

                let u_lo = _mm256_unpacklo_epi32(e_cur, o);
                let u_hi = _mm256_unpackhi_epi32(e_cur, o);
                let p0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
                let p1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
                _mm256_storeu_si256(op.add(2 * i).cast(), p0);
                _mm256_storeu_si256(op.add(2 * i + 8).cast(), p1);

                e_cur = e_next;
                hc_cur = hc_next;
            }
            i += 8;
        }

        if _mm256_testz_si256(ovf, _mm256_set1_epi32(INV53_OVF_MASK)) == 0 {
            scalar::crx_inv53_h_i32(l, h, has_left, out);
            return;
        }

        let nh = n / 2;
        let h_last = h.len() - 1;
        for j in i..nl {
            out[2 * j] = crx_inv53_even_at(l, h, has_left, j);
        }
        let extra_e =
            (n.is_multiple_of(2) && l.len() > nl).then(|| crx_inv53_even_at(l, h, has_left, nl));
        for j in i..nh {
            let e0 = out[2 * j];
            let e1 = if 2 * j + 2 < n {
                out[2 * j + 2]
            } else {
                extra_e.unwrap_or(e0)
            };
            out[2 * j + 1] = crx_inv53_odd_sat(h[(j + h_off).min(h_last)], e0, e1);
        }
        out[0] = crx_inv53_even_at(l, h, has_left, 0);
        out[1] = crx_inv53_odd_sat(h[h_off], out[0], out[2]);
    }

    /// # Safety
    /// Caller must ensure `avx2` CPU support is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn crx_inv53_v_even_i32_avx2(
        lo: &[i32],
        hp: &[i32],
        hc: &[i32],
        dst: &mut [i32],
    ) {
        let n = lo.len().min(hp.len()).min(hc.len()).min(dst.len());
        let two = _mm256_set1_epi32(2);
        let mut ovf = _mm256_setzero_si256();
        let mut x = 0usize;
        while x + 8 <= n {
            // SAFETY: `x + 8 <= n <= min(lo, hp, hc, dst).len()`.
            unsafe {
                let vl = _mm256_loadu_si256(lo.as_ptr().add(x).cast());
                let vp = _mm256_loadu_si256(hp.as_ptr().add(x).cast());
                let vc = _mm256_loadu_si256(hc.as_ptr().add(x).cast());
                ovf = _mm256_or_si256(ovf, fold_abs(vl));
                ovf = _mm256_or_si256(ovf, fold_abs(vp));
                ovf = _mm256_or_si256(ovf, fold_abs(vc));
                let dv = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(vp, vc), two), 2);
                _mm256_storeu_si256(dst.as_mut_ptr().add(x).cast(), _mm256_sub_epi32(vl, dv));
            }
            x += 8;
        }
        if _mm256_testz_si256(ovf, _mm256_set1_epi32(INV53_OVF_MASK)) == 0 {
            scalar::crx_inv53_v_even_i32(lo, hp, hc, dst);
            return;
        }
        if x < n {
            scalar::crx_inv53_v_even_i32(&lo[x..n], &hp[x..n], &hc[x..n], &mut dst[x..n]);
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` CPU support is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn crx_inv53_v_odd_i32_avx2(
        hi: &[i32],
        e0: &[i32],
        e1: &[i32],
        dst: &mut [i32],
    ) {
        let n = hi.len().min(e0.len()).min(e1.len()).min(dst.len());
        let mut ovf = _mm256_setzero_si256();
        let mut x = 0usize;
        while x + 8 <= n {
            // SAFETY: `x + 8 <= n <= min(hi, e0, e1, dst).len()`.
            unsafe {
                let vh = _mm256_loadu_si256(hi.as_ptr().add(x).cast());
                let v0 = _mm256_loadu_si256(e0.as_ptr().add(x).cast());
                let v1 = _mm256_loadu_si256(e1.as_ptr().add(x).cast());
                ovf = _mm256_or_si256(ovf, fold_abs(vh));
                ovf = _mm256_or_si256(ovf, fold_abs(v0));
                ovf = _mm256_or_si256(ovf, fold_abs(v1));
                let avg = _mm256_srai_epi32(_mm256_add_epi32(v0, v1), 1);
                _mm256_storeu_si256(dst.as_mut_ptr().add(x).cast(), _mm256_add_epi32(vh, avg));
            }
            x += 8;
        }
        if _mm256_testz_si256(ovf, _mm256_set1_epi32(INV53_OVF_MASK)) == 0 {
            scalar::crx_inv53_v_odd_i32(hi, e0, e1, dst);
            return;
        }
        if x < n {
            scalar::crx_inv53_v_odd_i32(&hi[x..n], &e0[x..n], &e1[x..n], &mut dst[x..n]);
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` CPU support is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn crx_dequant_row_i32_avx2(row: &mut [i32], step: i32) {
        if step == 1 {
            return;
        }
        if step == 0 {
            row.fill(0);
            return;
        }
        if step.unsigned_abs() > DQ_STEP_MAX {
            scalar::crx_dequant_row_i32(row, step);
            return;
        }
        let n = row.len();
        let vs = _mm256_set1_epi32(step);
        let mask = _mm256_set1_epi32(DQ_VAL_OVF_MASK);
        let mut x = 0usize;
        while x + 8 <= n {
            // SAFETY: `x + 8 <= row.len()`.
            let v = unsafe { _mm256_loadu_si256(row.as_ptr().add(x).cast()) };
            // SAFETY: AVX2 enabled by caller function attribute.
            let av = unsafe { fold_abs(v) };
            if _mm256_testz_si256(av, mask) != 0 {
                // SAFETY: `x + 8 <= row.len()`; `|v| <= 2^18` and `|step| <= 4096` => `|v*s| <= 2^30`.
                unsafe {
                    _mm256_storeu_si256(row.as_mut_ptr().add(x).cast(), _mm256_mullo_epi32(v, vs));
                }
            } else {
                for slot in &mut row[x..x + 8] {
                    *slot = slot.saturating_mul(step);
                }
            }
            x += 8;
        }
        for slot in &mut row[x..n] {
            *slot = slot.saturating_mul(step);
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` CPU support is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn crx_dequant_qp_row_i32_avx2(row: &mut [i32], steps: &[i32], x_shift: u32) {
        if steps.is_empty() {
            return;
        }
        if x_shift > 2 {
            scalar::crx_dequant_qp_row_i32(row, steps, x_shift);
            return;
        }
        let n = row.len();
        let last = steps.len() - 1;
        let mask = _mm256_set1_epi32(DQ_VAL_OVF_MASK);
        let smask = _mm256_set1_epi32(!0x0FFF);
        let mut x = 0usize;
        while x + 8 <= n {
            let vs = match x_shift {
                2 => {
                    let s0 = steps[(x >> 2).min(last)];
                    let s1 = steps[((x >> 2) + 1).min(last)];
                    _mm256_set_m128i(_mm_set1_epi32(s1), _mm_set1_epi32(s0))
                }
                1 => {
                    let q = x >> 1;
                    let s0 = steps[q.min(last)];
                    let s1 = steps[(q + 1).min(last)];
                    let s2 = steps[(q + 2).min(last)];
                    let s3 = steps[(q + 3).min(last)];
                    _mm256_setr_epi32(s0, s0, s1, s1, s2, s2, s3, s3)
                }
                _ => {
                    if x + 8 <= steps.len() {
                        // SAFETY: `x + 8 <= steps.len()`.
                        unsafe { _mm256_loadu_si256(steps.as_ptr().add(x).cast()) }
                    } else {
                        break;
                    }
                }
            };
            // SAFETY: `x + 8 <= row.len()`.
            let v = unsafe { _mm256_loadu_si256(row.as_ptr().add(x).cast()) };
            // SAFETY: AVX2 enabled by caller function attribute.
            let (av, as_) = unsafe { (fold_abs(v), fold_abs(vs)) };
            if _mm256_testz_si256(av, mask) != 0 && _mm256_testz_si256(as_, smask) != 0 {
                // SAFETY: `x + 8 <= row.len()`; `|v| <= 2^18` and `|s| <= 4096` => `|v*s| <= 2^30`.
                unsafe {
                    _mm256_storeu_si256(row.as_mut_ptr().add(x).cast(), _mm256_mullo_epi32(v, vs));
                }
            } else {
                for (dx, slot) in row[x..x + 8].iter_mut().enumerate() {
                    *slot = slot.saturating_mul(steps[((x + dx) >> x_shift).min(last)]);
                }
            }
            x += 8;
        }
        for (dx, slot) in row[x..n].iter_mut().enumerate() {
            *slot = slot.saturating_mul(steps[((x + dx) >> x_shift).min(last)]);
        }
    }

    /// # Safety
    /// Caller must ensure `avx2` CPU support is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn crx_clamp_i32_to_u16_avx2(
        src: &[i32],
        dst: &mut [u16],
        max_val: u16,
    ) -> bool {
        let n = src.len().min(dst.len());
        let zero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(i32::from(max_val));
        let mut bad = _mm256_setzero_si256();
        let mut x = 0usize;
        while x + 16 <= n {
            // SAFETY: `x + 16 <= n <= min(src.len(), dst.len())`.
            unsafe {
                let v0 = _mm256_loadu_si256(src.as_ptr().add(x).cast());
                let v1 = _mm256_loadu_si256(src.as_ptr().add(x + 8).cast());
                bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(zero, v0));
                bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(v0, vmax));
                bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(zero, v1));
                bad = _mm256_or_si256(bad, _mm256_cmpgt_epi32(v1, vmax));
                let c0 = _mm256_min_epi32(v0, vmax);
                let c1 = _mm256_min_epi32(v1, vmax);
                let pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(c0, c1), 0xD8);
                _mm256_storeu_si256(dst.as_mut_ptr().add(x).cast(), pk);
            }
            x += 16;
        }
        let mut ok = _mm256_testz_si256(bad, bad) != 0;
        if x < n {
            ok &= scalar::crx_clamp_i32_to_u16(&src[x..n], &mut dst[x..n], max_val);
        }
        ok
    }

    /// # Safety
    /// Caller must ensure `avx2,bmi1,bmi2,lzcnt` CPU support is available at runtime.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(crate) unsafe fn crx_decode_ll_row_bmi2(
        src: &[u8],
        st: &mut CrxBitState,
        prev: &[i32],
        out: &mut [i32],
        init: i32,
    ) -> bool {
        crx_fast::decode_ll_row(src, st, prev, out, init)
    }

    /// # Safety
    /// Caller must ensure `avx2,bmi1,bmi2,lzcnt` CPU support is available at runtime.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(crate) unsafe fn crx_decode_ll_row_pair_bmi2(
        a: CrxLlRowStream<'_>,
        b: CrxLlRowStream<'_>,
        init: i32,
    ) -> bool {
        crx_fast::decode_ll_row_pair(a, b, init)
    }

    /// # Safety
    /// Caller must ensure `avx2,bmi1,bmi2,lzcnt` CPU support is available at runtime.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(crate) unsafe fn crx_decode_hp_row_bmi2(
        src: &[u8],
        st: &mut CrxBitState,
        ctx_prev: &[u8],
        ctx_cur: &mut [u8],
        out: &mut [i32],
        has_prev: bool,
    ) -> bool {
        crx_fast::decode_hp_row(src, st, ctx_prev, ctx_cur, out, has_prev)
    }

    /// # Safety
    /// Caller must ensure `avx2` CPU support is available at runtime.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn rw2_unpack_lsb14_9_u16_avx2(src: &[u8], dst: &mut [u16]) -> usize {
        let n = (src.len() / 16).min(dst.len() / 9);
        let shuf = _mm256_setr_epi8(
            0, 1, -1, -1, 1, 2, 3, -1, 3, 4, 5, -1, 5, 6, -1, -1, // samples 0..4
            7, 8, -1, -1, 8, 9, 10, -1, 10, 11, 12, -1, 12, 13, -1, -1, // samples 4..8
        );
        let shifts = _mm256_setr_epi32(0, 6, 4, 2, 0, 6, 4, 2);
        let mask = _mm256_set1_epi32(0x3FFF);
        let mut sp = src.as_ptr();
        let mut dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 2 <= n {
            // SAFETY: `i + 2 <= n`, so `sp[0..32]` and `dp[0..18]` are in bounds.
            unsafe {
                let v0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(sp.cast()));
                let v1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(sp.add(16).cast()));
                let m0 = _mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_shuffle_epi8(v0, shuf), shifts),
                    mask,
                );
                let m1 = _mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_shuffle_epi8(v1, shuf), shifts),
                    mask,
                );
                let p0 =
                    _mm_packus_epi32(_mm256_castsi256_si128(m0), _mm256_extracti128_si256(m0, 1));
                let p1 =
                    _mm_packus_epi32(_mm256_castsi256_si128(m1), _mm256_extracti128_si256(m1, 1));
                _mm_storeu_si128(dp.cast(), p0);
                *dp.add(8) = u16::from_le(sp.add(14).cast::<u16>().read_unaligned()) & 0x3FFF;
                _mm_storeu_si128(dp.add(9).cast(), p1);
                *dp.add(17) = u16::from_le(sp.add(30).cast::<u16>().read_unaligned()) & 0x3FFF;
                sp = sp.add(32);
                dp = dp.add(18);
            }
            i += 2;
        }
        if i < n {
            // SAFETY: `i < n`, so `sp[0..16]` and `dp[0..9]` are in bounds.
            unsafe {
                let v0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(sp.cast()));
                let m0 = _mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_shuffle_epi8(v0, shuf), shifts),
                    mask,
                );
                let p0 =
                    _mm_packus_epi32(_mm256_castsi256_si128(m0), _mm256_extracti128_si256(m0, 1));
                _mm_storeu_si128(dp.cast(), p0);
                *dp.add(8) = u16::from_le(sp.add(14).cast::<u16>().read_unaligned()) & 0x3FFF;
            }
        }
        n
    }
}

pub(crate) mod demosaic_kernels {
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn abs_pd(v: __m256d) -> __m256d {
        let mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MAX));
        _mm256_and_pd(v, mask)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn abs_ps(v: __m256) -> __m256 {
        let mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
        _mm256_and_ps(v, mask)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn safe_disc_pd(a: __m256d, b: __m256d) -> __m256d {
        let sum = _mm256_add_pd(a, b);
        let gt = _mm256_cmp_pd(sum, _mm256_set1_pd(1e-12), _CMP_GT_OQ);
        let le = _mm256_cmp_pd(sum, _mm256_set1_pd(f64::MAX), _CMP_LE_OQ);
        let ok = _mm256_and_pd(gt, le);
        let q = _mm256_div_pd(a, sum);
        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.0);
        let q = _mm256_blendv_pd(q, zero, _mm256_cmp_pd(q, zero, _CMP_LT_OQ));
        let q = _mm256_blendv_pd(q, one, _mm256_cmp_pd(q, one, _CMP_GT_OQ));
        _mm256_blendv_pd(_mm256_set1_pd(0.5), q, ok)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn safe_disc_ps(a: __m256, b: __m256) -> __m256 {
        let sum = _mm256_add_ps(a, b);
        let gt = _mm256_cmp_ps(sum, _mm256_set1_ps(1.0e-12), _CMP_GT_OQ);
        let le = _mm256_cmp_ps(sum, _mm256_set1_ps(f32::MAX), _CMP_LE_OQ);
        let ok = _mm256_and_ps(gt, le);
        let q = _mm256_div_ps(a, sum);
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let q = _mm256_blendv_ps(q, zero, _mm256_cmp_ps(q, zero, _CMP_LT_OQ));
        let q = _mm256_blendv_ps(q, one, _mm256_cmp_ps(q, one, _CMP_GT_OQ));
        _mm256_blendv_ps(_mm256_set1_ps(0.5), q, ok)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn green_ratio_pd(g_n: __m256d, c: __m256d, c_2: __m256d) -> __m256d {
        let eps = _mm256_set1_pd(1e-5);
        let two = _mm256_set1_pd(2.0);
        let two_eps = _mm256_set1_pd(2.0 * 1e-5);
        let eq = _mm256_cmp_pd(c, c_2, _CMP_EQ_OQ);
        let num = _mm256_mul_pd(two, _mm256_add_pd(c, eps));
        let den = _mm256_add_pd(_mm256_add_pd(c, c_2), two_eps);
        let est = _mm256_mul_pd(g_n, _mm256_div_pd(num, den));
        _mm256_blendv_pd(est, g_n, eq)
    }

    /// # Safety
    /// `ptr[0..8]` must be valid for unaligned `f32` reads; returns `(even, odd)` as `f64x4`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_even_odd_pd(ptr: *const f32) -> (__m256d, __m256d) {
        // SAFETY: Caller guarantees `ptr[0..8]` is valid for reads.
        let (lo, hi) = unsafe { (_mm_loadu_ps(ptr), _mm_loadu_ps(ptr.add(4))) };
        let ev = _mm_shuffle_ps(lo, hi, 0b10_00_10_00);
        let od = _mm_shuffle_ps(lo, hi, 0b11_01_11_01);
        (_mm256_cvtps_pd(ev), _mm256_cvtps_pd(od))
    }

    /// # Safety
    /// `ptr[0..7]` must be valid for `f32` reads; loads indices `0, 2, 4, 6` as `f64x4`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_stride2_pd(ptr: *const f32) -> __m256d {
        // SAFETY: Caller guarantees `ptr[0..7]` is valid for reads.
        let (lo, v4, v6) = unsafe { (_mm_loadu_ps(ptr), *ptr.add(4), *ptr.add(6)) };
        let hi = _mm_set_ps(0.0, v6, 0.0, v4);
        _mm256_cvtps_pd(_mm_shuffle_ps(lo, hi, 0b10_00_10_00))
    }

    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn bayer_rcd_vh_dir_row_f32(rows: [&[f32]; 5], out: &mut [f32]) {
        let min_row = rows.iter().map(|r| r.len()).min().unwrap_or(0);
        let n = out.len().min(min_row.saturating_sub(4));
        let [rm2, rm1, r0, rp1, rp2] = rows;
        let two = _mm256_set1_pd(2.0);
        let half = _mm256_set1_pd(0.5);
        let k16 = _mm256_set1_pd(0.0625);
        let zero = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n <= min_row - 4`, so offsets `i..i+8` fit in every row
            // and `i..i+4` fits in `out`.
            let (c, n1, s1, w1, e1, n2, s2, w2, e2, nw, ne, sw, se) = unsafe {
                let p0 = r0.as_ptr().add(i);
                let pm1 = rm1.as_ptr().add(i);
                let pp1 = rp1.as_ptr().add(i);
                (
                    _mm256_cvtps_pd(_mm_loadu_ps(p0.add(2))),
                    _mm256_cvtps_pd(_mm_loadu_ps(pm1.add(2))),
                    _mm256_cvtps_pd(_mm_loadu_ps(pp1.add(2))),
                    _mm256_cvtps_pd(_mm_loadu_ps(p0.add(1))),
                    _mm256_cvtps_pd(_mm_loadu_ps(p0.add(3))),
                    _mm256_cvtps_pd(_mm_loadu_ps(rm2.as_ptr().add(i + 2))),
                    _mm256_cvtps_pd(_mm_loadu_ps(rp2.as_ptr().add(i + 2))),
                    _mm256_cvtps_pd(_mm_loadu_ps(p0)),
                    _mm256_cvtps_pd(_mm_loadu_ps(p0.add(4))),
                    _mm256_cvtps_pd(_mm_loadu_ps(pm1.add(1))),
                    _mm256_cvtps_pd(_mm_loadu_ps(pm1.add(3))),
                    _mm256_cvtps_pd(_mm_loadu_ps(pp1.add(1))),
                    _mm256_cvtps_pd(_mm_loadu_ps(pp1.add(3))),
                )
            };
            let c2 = _mm256_mul_pd(two, c);
            let v_diff = _mm256_add_pd(
                _mm256_add_pd(
                    abs_pd(_mm256_sub_pd(n1, s1)),
                    abs_pd(_mm256_sub_pd(_mm256_sub_pd(c2, n2), s2)),
                ),
                _mm256_mul_pd(
                    half,
                    _mm256_add_pd(abs_pd(_mm256_sub_pd(nw, sw)), abs_pd(_mm256_sub_pd(ne, se))),
                ),
            );
            let h_diff = _mm256_add_pd(
                _mm256_add_pd(
                    abs_pd(_mm256_sub_pd(w1, e1)),
                    abs_pd(_mm256_sub_pd(_mm256_sub_pd(c2, w2), e2)),
                ),
                _mm256_mul_pd(
                    half,
                    _mm256_add_pd(abs_pd(_mm256_sub_pd(nw, ne)), abs_pd(_mm256_sub_pd(sw, se))),
                ),
            );
            let v_x = abs_pd(_mm256_sub_pd(c, _mm256_mul_pd(half, _mm256_add_pd(n1, s1))));
            let h_x = abs_pd(_mm256_sub_pd(c, _mm256_mul_pd(half, _mm256_add_pd(w1, e1))));
            let dv = _mm256_sub_pd(v_x, h_x);
            let dh = _mm256_sub_pd(h_x, v_x);
            let v_tie = _mm256_blendv_pd(zero, dv, _mm256_cmp_pd(dv, zero, _CMP_GT_OQ));
            let h_tie = _mm256_blendv_pd(zero, dh, _mm256_cmp_pd(dh, zero, _CMP_GT_OQ));
            let v_stat = _mm256_add_pd(
                _mm256_mul_pd(v_diff, v_diff),
                _mm256_mul_pd(_mm256_mul_pd(k16, v_tie), v_tie),
            );
            let h_stat = _mm256_add_pd(
                _mm256_mul_pd(h_diff, h_diff),
                _mm256_mul_pd(_mm256_mul_pd(k16, h_tie), h_tie),
            );
            let res = _mm256_cvtpd_ps(safe_disc_pd(v_stat, h_stat));
            // SAFETY: `i + 4 <= n <= out.len()`.
            unsafe { _mm_storeu_ps(out.as_mut_ptr().add(i), res) };
            i += 4;
        }
        if i < n {
            crate::scalar::bayer_rcd_vh_dir_row_f32(
                [&rm2[i..], &rm1[i..], &r0[i..], &rp1[i..], &rp2[i..]],
                &mut out[i..n],
            );
        }
    }

    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn bayer_rcd_green_row_f32(
        rows: [&[f32]; 7],
        vh_rows: [&[f32]; 3],
        out: &mut [f32],
    ) {
        let min_row = rows.iter().map(|r| r.len()).min().unwrap_or(0);
        let min_vh = vh_rows.iter().map(|r| r.len()).min().unwrap_or(0);
        let n = out
            .len()
            .min(min_row.saturating_sub(5) / 2)
            .min(min_vh.saturating_sub(1) / 2);
        let [rm3, rm2, rm1, r0, rp1, rp2, rp3] = rows;
        let [vm1, v0, vp1] = vh_rows;
        let eps = _mm256_set1_pd(1e-5);
        let half = _mm256_set1_pd(0.5);
        let eighth = _mm256_set1_pd(0.125);
        let zero = _mm256_setzero_pd();
        let fmax = _mm256_set1_pd(f64::from(f32::MAX));
        let dmax = _mm256_set1_pd(f64::MAX);
        let mut i = 0usize;
        while i + 4 <= n {
            let b = 2 * i;
            // SAFETY: `i + 4 <= n` implies `b + 13 <= min_row` and `b + 9 <= min_vh`.
            // All `load_even_odd_pd` reads cover `8` floats (`<= b + 12` / `b + 8`) and
            // `load_stride2_pd` reads cover `7` floats (`<= b + 13` / `b + 9`).
            let (
                g_w3,
                c_w2,
                g_w,
                c,
                g_e,
                c_e2,
                g_e3,
                g_n,
                g_s,
                c_n2,
                c_s2,
                g_n3,
                g_s3,
                vh_w,
                vh_c,
                vh_e,
                vh_n,
                vh_s,
            ) = unsafe {
                let p0 = r0.as_ptr().add(b);
                let (gw3, cw2) = load_even_odd_pd(p0);
                let (gw, cc) = load_even_odd_pd(p0.add(2));
                let (ge, ce2) = load_even_odd_pd(p0.add(4));
                let ge3 = load_stride2_pd(p0.add(6));
                let pv0 = v0.as_ptr().add(b);
                let (vw, vc) = load_even_odd_pd(pv0);
                let ve = load_stride2_pd(pv0.add(2));
                (
                    gw3,
                    cw2,
                    gw,
                    cc,
                    ge,
                    ce2,
                    ge3,
                    load_stride2_pd(rm1.as_ptr().add(b + 3)),
                    load_stride2_pd(rp1.as_ptr().add(b + 3)),
                    load_stride2_pd(rm2.as_ptr().add(b + 3)),
                    load_stride2_pd(rp2.as_ptr().add(b + 3)),
                    load_stride2_pd(rm3.as_ptr().add(b + 3)),
                    load_stride2_pd(rp3.as_ptr().add(b + 3)),
                    vw,
                    vc,
                    ve,
                    load_stride2_pd(vm1.as_ptr().add(b + 1)),
                    load_stride2_pd(vp1.as_ptr().add(b + 1)),
                )
            };
            let ns_mid = _mm256_mul_pd(half, abs_pd(_mm256_sub_pd(g_n, g_s)));
            let we_mid = _mm256_mul_pd(half, abs_pd(_mm256_sub_pd(g_w, g_e)));
            let n_grad = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(eps, abs_pd(_mm256_sub_pd(c, c_n2))),
                    abs_pd(_mm256_sub_pd(g_n, g_n3)),
                ),
                ns_mid,
            );
            let s_grad = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(eps, abs_pd(_mm256_sub_pd(c, c_s2))),
                    abs_pd(_mm256_sub_pd(g_s, g_s3)),
                ),
                ns_mid,
            );
            let w_grad = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(eps, abs_pd(_mm256_sub_pd(c, c_w2))),
                    abs_pd(_mm256_sub_pd(g_w, g_w3)),
                ),
                we_mid,
            );
            let e_grad = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(eps, abs_pd(_mm256_sub_pd(c, c_e2))),
                    abs_pd(_mm256_sub_pd(g_e, g_e3)),
                ),
                we_mid,
            );
            let n_est = green_ratio_pd(g_n, c, c_n2);
            let s_est = green_ratio_pd(g_s, c, c_s2);
            let w_est = green_ratio_pd(g_w, c, c_w2);
            let e_est = green_ratio_pd(g_e, c, c_e2);
            let v_est = _mm256_add_pd(
                n_est,
                _mm256_mul_pd(_mm256_sub_pd(s_est, n_est), safe_disc_pd(n_grad, s_grad)),
            );
            let h_est = _mm256_add_pd(
                w_est,
                _mm256_mul_pd(_mm256_sub_pd(e_est, w_est), safe_disc_pd(w_grad, e_grad)),
            );
            let vh_sum = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vh_n, vh_s), vh_w), vh_e);
            let vh = _mm256_add_pd(_mm256_mul_pd(half, vh_c), _mm256_mul_pd(eighth, vh_sum));
            let g = _mm256_add_pd(v_est, _mm256_mul_pd(_mm256_sub_pd(h_est, v_est), vh));
            let fin = _mm256_cmp_pd(abs_pd(g), dmax, _CMP_LE_OQ);
            let gc = _mm256_blendv_pd(g, zero, _mm256_cmp_pd(g, zero, _CMP_LT_OQ));
            let gc = _mm256_blendv_pd(gc, fmax, _mm256_cmp_pd(gc, fmax, _CMP_GT_OQ));
            let res = _mm256_cvtpd_ps(_mm256_blendv_pd(zero, gc, fin));
            // SAFETY: `i + 4 <= n <= out.len()`.
            unsafe { _mm_storeu_ps(out.as_mut_ptr().add(i), res) };
            i += 4;
        }
        if i < n {
            let b = 2 * i;
            crate::scalar::bayer_rcd_green_row_f32(
                [
                    &rm3[b..],
                    &rm2[b..],
                    &rm1[b..],
                    &r0[b..],
                    &rp1[b..],
                    &rp2[b..],
                    &rp3[b..],
                ],
                [&vm1[b..], &v0[b..], &vp1[b..]],
                &mut out[i..n],
            );
        }
    }

    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn bayer_amaze_hv_row_f32(
        rows: [&[f32]; 7],
        first_is_chroma: bool,
        cd_h: &mut [f32],
        cd_v: &mut [f32],
        dh: &mut [f32],
        dv: &mut [f32],
    ) {
        let min_row = rows.iter().map(|r| r.len()).min().unwrap_or(0);
        let n = cd_h
            .len()
            .min(cd_v.len())
            .min(dh.len())
            .min(dv.len())
            .min(min_row.saturating_sub(6));
        let [rm3, rm2, rm1, r0, rp1, rp2, rp3] = rows;
        let eps = _mm256_set1_ps(1.0e-5);
        let half = _mm256_set1_ps(0.5);
        let (s0, s1) = if first_is_chroma {
            (1.0f32, -1.0f32)
        } else {
            (-1.0f32, 1.0f32)
        };
        let sign = _mm256_setr_ps(s0, s1, s0, s1, s0, s1, s0, s1);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= min_row - 6`, so offsets `i..i+14` fit in every row.
            let (w3, w2, w1, c, e1, e2, e3, n3, n2, n1, s1v, s2, s3) = unsafe {
                let p0 = r0.as_ptr().add(i);
                (
                    _mm256_loadu_ps(p0),
                    _mm256_loadu_ps(p0.add(1)),
                    _mm256_loadu_ps(p0.add(2)),
                    _mm256_loadu_ps(p0.add(3)),
                    _mm256_loadu_ps(p0.add(4)),
                    _mm256_loadu_ps(p0.add(5)),
                    _mm256_loadu_ps(p0.add(6)),
                    _mm256_loadu_ps(rm3.as_ptr().add(i + 3)),
                    _mm256_loadu_ps(rm2.as_ptr().add(i + 3)),
                    _mm256_loadu_ps(rm1.as_ptr().add(i + 3)),
                    _mm256_loadu_ps(rp1.as_ptr().add(i + 3)),
                    _mm256_loadu_ps(rp2.as_ptr().add(i + 3)),
                    _mm256_loadu_ps(rp3.as_ptr().add(i + 3)),
                )
            };
            let we_abs = abs_ps(_mm256_sub_ps(w1, e1));
            let we_mid = _mm256_mul_ps(half, we_abs);
            let cw2 = _mm256_sub_ps(c, w2);
            let ce2 = _mm256_sub_ps(c, e2);
            let gw = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(eps, abs_ps(cw2)),
                    abs_ps(_mm256_sub_ps(w1, w3)),
                ),
                we_mid,
            );
            let ge = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(eps, abs_ps(ce2)),
                    abs_ps(_mm256_sub_ps(e1, e3)),
                ),
                we_mid,
            );
            let t_h = safe_disc_ps(gw, ge);
            let est_w = _mm256_add_ps(w1, _mm256_mul_ps(half, cw2));
            let est_e = _mm256_add_ps(e1, _mm256_mul_ps(half, ce2));
            let ha_h = _mm256_add_ps(est_w, _mm256_mul_ps(_mm256_sub_ps(est_e, est_w), t_h));
            let out_cd_h = _mm256_mul_ps(sign, _mm256_sub_ps(ha_h, c));
            let out_dh = _mm256_add_ps(
                we_abs,
                abs_ps(_mm256_sub_ps(c, _mm256_mul_ps(half, _mm256_add_ps(w2, e2)))),
            );

            let ns_abs = abs_ps(_mm256_sub_ps(n1, s1v));
            let ns_mid = _mm256_mul_ps(half, ns_abs);
            let cn2 = _mm256_sub_ps(c, n2);
            let cs2 = _mm256_sub_ps(c, s2);
            let gn = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(eps, abs_ps(cn2)),
                    abs_ps(_mm256_sub_ps(n1, n3)),
                ),
                ns_mid,
            );
            let gs = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(eps, abs_ps(cs2)),
                    abs_ps(_mm256_sub_ps(s1v, s3)),
                ),
                ns_mid,
            );
            let t_v = safe_disc_ps(gn, gs);
            let est_n = _mm256_add_ps(n1, _mm256_mul_ps(half, cn2));
            let est_s = _mm256_add_ps(s1v, _mm256_mul_ps(half, cs2));
            let ha_v = _mm256_add_ps(est_n, _mm256_mul_ps(_mm256_sub_ps(est_s, est_n), t_v));
            let out_cd_v = _mm256_mul_ps(sign, _mm256_sub_ps(ha_v, c));
            let out_dv = _mm256_add_ps(
                ns_abs,
                abs_ps(_mm256_sub_ps(c, _mm256_mul_ps(half, _mm256_add_ps(n2, s2)))),
            );
            // SAFETY: `i + 8 <= n` fits in all four output slices.
            unsafe {
                _mm256_storeu_ps(cd_h.as_mut_ptr().add(i), out_cd_h);
                _mm256_storeu_ps(cd_v.as_mut_ptr().add(i), out_cd_v);
                _mm256_storeu_ps(dh.as_mut_ptr().add(i), out_dh);
                _mm256_storeu_ps(dv.as_mut_ptr().add(i), out_dv);
            }
            i += 8;
        }
        if i < n {
            crate::scalar::bayer_amaze_hv_row_f32(
                [
                    &rm3[i..],
                    &rm2[i..],
                    &rm1[i..],
                    &r0[i..],
                    &rp1[i..],
                    &rp2[i..],
                    &rp3[i..],
                ],
                first_is_chroma,
                &mut cd_h[i..n],
                &mut cd_v[i..n],
                &mut dh[i..n],
                &mut dv[i..n],
            );
        }
    }

    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn bayer_amaze_var_row_f32(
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
        let k1 = _mm256_set1_ps(0.0625);
        let k4 = _mm256_set1_ps(0.25);
        let k6 = _mm256_set1_ps(0.375);
        let half = _mm256_set1_ps(0.5);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`, so `cd_h_row[i..i+12]` and `cd_v_rows[*][i..i+8]` fit.
            let (hm2, hm1, h0, hp1, hp2, a, b, c, d, e) = unsafe {
                let ph = cd_h_row.as_ptr().add(i);
                (
                    _mm256_loadu_ps(ph),
                    _mm256_loadu_ps(ph.add(1)),
                    _mm256_loadu_ps(ph.add(2)),
                    _mm256_loadu_ps(ph.add(3)),
                    _mm256_loadu_ps(ph.add(4)),
                    _mm256_loadu_ps(vm2.as_ptr().add(i)),
                    _mm256_loadu_ps(vm1.as_ptr().add(i)),
                    _mm256_loadu_ps(v0.as_ptr().add(i)),
                    _mm256_loadu_ps(vp1.as_ptr().add(i)),
                    _mm256_loadu_ps(vp2.as_ptr().add(i)),
                )
            };
            let mh = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(k1, _mm256_add_ps(hm2, hp2)),
                    _mm256_mul_ps(k4, _mm256_add_ps(hm1, hp1)),
                ),
                _mm256_mul_ps(k6, h0),
            );
            let ehv = _mm256_add_ps(
                _mm256_add_ps(
                    abs_ps(_mm256_sub_ps(h0, hm1)),
                    abs_ps(_mm256_sub_ps(h0, hp1)),
                ),
                _mm256_mul_ps(
                    half,
                    _mm256_add_ps(
                        abs_ps(_mm256_sub_ps(hm1, hm2)),
                        abs_ps(_mm256_sub_ps(hp1, hp2)),
                    ),
                ),
            );
            let mv = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(k1, _mm256_add_ps(a, e)),
                    _mm256_mul_ps(k4, _mm256_add_ps(b, d)),
                ),
                _mm256_mul_ps(k6, c),
            );
            let evv = _mm256_add_ps(
                _mm256_add_ps(abs_ps(_mm256_sub_ps(c, b)), abs_ps(_mm256_sub_ps(c, d))),
                _mm256_mul_ps(
                    half,
                    _mm256_add_ps(abs_ps(_mm256_sub_ps(b, a)), abs_ps(_mm256_sub_ps(d, e))),
                ),
            );
            // SAFETY: `i + 8 <= n` fits in all four output slices.
            unsafe {
                _mm256_storeu_ps(eh.as_mut_ptr().add(i), ehv);
                _mm256_storeu_ps(ev.as_mut_ptr().add(i), evv);
                _mm256_storeu_ps(mu_h.as_mut_ptr().add(i), mh);
                _mm256_storeu_ps(mu_v.as_mut_ptr().add(i), mv);
            }
            i += 8;
        }
        if i < n {
            crate::scalar::bayer_amaze_var_row_f32(
                &cd_h_row[i..],
                [&vm2[i..], &vm1[i..], &v0[i..], &vp1[i..], &vp2[i..]],
                &mut eh[i..n],
                &mut ev[i..n],
                &mut mu_h[i..n],
                &mut mu_v[i..n],
            );
        }
    }
}

pub(crate) mod jxl_kernels {
    use core::arch::x86_64::*;

    use super::codec_kernels::transpose_8x8_ps;
    use crate::scalar::{
        self, JXL_EPF_CROSS4, JXL_EPF_DIAMOND12, JXL_EPF_INV_SIGMA_NUM, JXL_EPF_MIN_SIGMA,
        JXL_INV_2COS_4, JXL_INV_2COS_8, JXL_INV_2COS_16, JXL_INV_2COS_32, L2S_POLY,
        LINEAR_TO_SRGB_KNEE, SRGB_SLOPE,
    };
    use crate::{JxlEpfRowParams, JxlXybParams};

    #[inline]
    #[target_feature(enable = "avx2")]
    fn idct_lee_4(x: [__m256; 4]) -> [__m256; 4] {
        let k = _mm256_set1_ps(core::f32::consts::FRAC_1_SQRT_2);
        let eb = _mm256_mul_ps(x[2], k);
        let ev0 = _mm256_add_ps(x[0], eb);
        let ev1 = _mm256_sub_ps(x[0], eb);
        let ob = _mm256_mul_ps(_mm256_add_ps(x[1], x[3]), k);
        let od0 = _mm256_mul_ps(_mm256_add_ps(x[1], ob), _mm256_set1_ps(JXL_INV_2COS_4[0]));
        let od1 = _mm256_mul_ps(_mm256_sub_ps(x[1], ob), _mm256_set1_ps(JXL_INV_2COS_4[1]));
        [
            _mm256_add_ps(ev0, od0),
            _mm256_add_ps(ev1, od1),
            _mm256_sub_ps(ev1, od1),
            _mm256_sub_ps(ev0, od0),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn idct_lee_8(x: [__m256; 8]) -> [__m256; 8] {
        let ev = idct_lee_4([x[0], x[2], x[4], x[6]]);
        let od = idct_lee_4([
            x[1],
            _mm256_add_ps(x[1], x[3]),
            _mm256_add_ps(x[3], x[5]),
            _mm256_add_ps(x[5], x[7]),
        ]);
        let o0 = _mm256_mul_ps(od[0], _mm256_set1_ps(JXL_INV_2COS_8[0]));
        let o1 = _mm256_mul_ps(od[1], _mm256_set1_ps(JXL_INV_2COS_8[1]));
        let o2 = _mm256_mul_ps(od[2], _mm256_set1_ps(JXL_INV_2COS_8[2]));
        let o3 = _mm256_mul_ps(od[3], _mm256_set1_ps(JXL_INV_2COS_8[3]));
        [
            _mm256_add_ps(ev[0], o0),
            _mm256_add_ps(ev[1], o1),
            _mm256_add_ps(ev[2], o2),
            _mm256_add_ps(ev[3], o3),
            _mm256_sub_ps(ev[3], o3),
            _mm256_sub_ps(ev[2], o2),
            _mm256_sub_ps(ev[1], o1),
            _mm256_sub_ps(ev[0], o0),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn idct_lee_16(x: [__m256; 16]) -> [__m256; 16] {
        let ev = idct_lee_8([x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14]]);
        let od = idct_lee_8([
            x[1],
            _mm256_add_ps(x[1], x[3]),
            _mm256_add_ps(x[3], x[5]),
            _mm256_add_ps(x[5], x[7]),
            _mm256_add_ps(x[7], x[9]),
            _mm256_add_ps(x[9], x[11]),
            _mm256_add_ps(x[11], x[13]),
            _mm256_add_ps(x[13], x[15]),
        ]);
        let mut out = [_mm256_setzero_ps(); 16];
        for i in 0..8 {
            let o = _mm256_mul_ps(od[i], _mm256_set1_ps(JXL_INV_2COS_16[i]));
            out[i] = _mm256_add_ps(ev[i], o);
            out[15 - i] = _mm256_sub_ps(ev[i], o);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn idct_lee_32(x: [__m256; 32]) -> [__m256; 32] {
        let mut ev_in = [_mm256_setzero_ps(); 16];
        let mut od_in = [_mm256_setzero_ps(); 16];
        ev_in[0] = x[0];
        od_in[0] = x[1];
        for i in 1..16 {
            ev_in[i] = x[2 * i];
            od_in[i] = _mm256_add_ps(x[2 * i - 1], x[2 * i + 1]);
        }
        let ev = idct_lee_16(ev_in);
        let od = idct_lee_16(od_in);
        let mut out = [_mm256_setzero_ps(); 32];
        for i in 0..16 {
            let o = _mm256_mul_ps(od[i], _mm256_set1_ps(JXL_INV_2COS_32[i]));
            out[i] = _mm256_add_ps(ev[i], o);
            out[31 - i] = _mm256_sub_ps(ev[i], o);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn idct_1d_8(v: [__m256; 8]) -> [__m256; 8] {
        let s = _mm256_set1_ps(core::f32::consts::SQRT_2);
        idct_lee_8([
            v[0],
            _mm256_mul_ps(v[1], s),
            _mm256_mul_ps(v[2], s),
            _mm256_mul_ps(v[3], s),
            _mm256_mul_ps(v[4], s),
            _mm256_mul_ps(v[5], s),
            _mm256_mul_ps(v[6], s),
            _mm256_mul_ps(v[7], s),
        ])
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn idct_1d_16(mut v: [__m256; 16]) -> [__m256; 16] {
        let s = _mm256_set1_ps(core::f32::consts::SQRT_2);
        for slot in &mut v[1..] {
            *slot = _mm256_mul_ps(*slot, s);
        }
        idct_lee_16(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn idct_1d_32(mut v: [__m256; 32]) -> [__m256; 32] {
        let s = _mm256_set1_ps(core::f32::consts::SQRT_2);
        for slot in &mut v[1..] {
            *slot = _mm256_mul_ps(*slot, s);
        }
        idct_lee_32(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_tile_8x8(p: *const f32, stride: usize) -> [__m256; 8] {
        // SAFETY: caller ensures 8 rows of 8 `f32`s at `p + r * stride` are readable.
        unsafe {
            [
                _mm256_loadu_ps(p),
                _mm256_loadu_ps(p.add(stride)),
                _mm256_loadu_ps(p.add(2 * stride)),
                _mm256_loadu_ps(p.add(3 * stride)),
                _mm256_loadu_ps(p.add(4 * stride)),
                _mm256_loadu_ps(p.add(5 * stride)),
                _mm256_loadu_ps(p.add(6 * stride)),
                _mm256_loadu_ps(p.add(7 * stride)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_tile_8x8(p: *mut f32, stride: usize, v: [__m256; 8]) {
        // SAFETY: caller ensures 8 rows of 8 `f32`s at `p + r * stride` are writable.
        unsafe {
            for (r, row) in v.into_iter().enumerate() {
                _mm256_storeu_ps(p.add(r * stride), row);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jxl_idct_8x8_f32(block: &mut [f32; 64]) {
        let p = block.as_mut_ptr();
        // SAFETY: `block` is 64 contiguous `f32`s (8 rows of stride 8).
        let r = unsafe { load_tile_8x8(p, 8) };
        let c = idct_1d_8(r);
        let t = transpose_8x8_ps(c);
        let out = transpose_8x8_ps(idct_1d_8(t));
        // SAFETY: `block` is 64 contiguous writable `f32`s.
        unsafe { store_tile_8x8(p, 8, out) };
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jxl_idct_2d_f32(block: &mut [f32], rows: usize, cols: usize) {
        if !scalar::jxl_idct_dims_valid(block.len(), rows, cols) {
            return;
        }
        if rows == 8
            && cols == 8
            && let Ok(arr) = <&mut [f32; 64]>::try_from(&mut block[..64])
        {
            jxl_idct_8x8_f32(arr);
            return;
        }
        let p = block.as_mut_ptr();
        // Column pass in 8-column strips (`rows, cols in {8, 16, 32}`).
        for c0 in (0..cols).step_by(8) {
            // SAFETY: `c0 + 8 <= cols` and `block.len() >= rows * cols`.
            unsafe {
                let cp = p.add(c0);
                match rows {
                    8 => {
                        let out = idct_1d_8(load_tile_8x8(cp, cols));
                        store_tile_8x8(cp, cols, out);
                    }
                    16 => {
                        let mut v = [_mm256_setzero_ps(); 16];
                        for (r, slot) in v.iter_mut().enumerate() {
                            *slot = _mm256_loadu_ps(cp.add(r * cols));
                        }
                        let out = idct_1d_16(v);
                        for (r, row) in out.into_iter().enumerate() {
                            _mm256_storeu_ps(cp.add(r * cols), row);
                        }
                    }
                    _ => {
                        let mut v = [_mm256_setzero_ps(); 32];
                        for (r, slot) in v.iter_mut().enumerate() {
                            *slot = _mm256_loadu_ps(cp.add(r * cols));
                        }
                        let out = idct_1d_32(v);
                        for (r, row) in out.into_iter().enumerate() {
                            _mm256_storeu_ps(cp.add(r * cols), row);
                        }
                    }
                }
            }
        }
        // Row pass in 8-row strips using 8×8 register transposes.
        for r0 in (0..rows).step_by(8) {
            // SAFETY: `r0 + 8 <= rows` and `block.len() >= rows * cols`.
            unsafe {
                let rp = p.add(r0 * cols);
                match cols {
                    8 => {
                        let t = transpose_8x8_ps(load_tile_8x8(rp, 8));
                        store_tile_8x8(rp, 8, transpose_8x8_ps(idct_1d_8(t)));
                    }
                    16 => {
                        let mut v = [_mm256_setzero_ps(); 16];
                        v[0..8].copy_from_slice(&transpose_8x8_ps(load_tile_8x8(rp, 16)));
                        v[8..16].copy_from_slice(&transpose_8x8_ps(load_tile_8x8(rp.add(8), 16)));
                        let out = idct_1d_16(v);
                        for t in 0..2 {
                            let b = t * 8;
                            let tile = [
                                out[b],
                                out[b + 1],
                                out[b + 2],
                                out[b + 3],
                                out[b + 4],
                                out[b + 5],
                                out[b + 6],
                                out[b + 7],
                            ];
                            store_tile_8x8(rp.add(b), 16, transpose_8x8_ps(tile));
                        }
                    }
                    _ => {
                        let mut v = [_mm256_setzero_ps(); 32];
                        for t in 0..4 {
                            let b = t * 8;
                            v[b..b + 8]
                                .copy_from_slice(&transpose_8x8_ps(load_tile_8x8(rp.add(b), 32)));
                        }
                        let out = idct_1d_32(v);
                        for t in 0..4 {
                            let b = t * 8;
                            let tile = [
                                out[b],
                                out[b + 1],
                                out[b + 2],
                                out[b + 3],
                                out[b + 4],
                                out[b + 5],
                                out[b + 6],
                                out[b + 7],
                            ];
                            store_tile_8x8(rp.add(b), 32, transpose_8x8_ps(tile));
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jxl_dequant_block_f32(
        q: &[i32],
        dq: &[f32],
        dst: &mut [f32],
        bias1: f32,
        bias_num: f32,
        inv_q: f32,
    ) {
        let n = q.len().min(dq.len()).min(dst.len());
        let zero_i = _mm256_setzero_si256();
        let zero_f = _mm256_setzero_ps();
        let p1_i = _mm256_set1_epi32(1);
        let m1_i = _mm256_set1_epi32(-1);
        let bp1 = _mm256_set1_ps(bias1);
        let bm1 = _mm256_set1_ps(-bias1);
        let bnum = _mm256_set1_ps(bias_num);
        let iq = _mm256_set1_ps(inv_q);
        let qp = q.as_ptr();
        let dqp = dq.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= min(q.len(), dq.len(), dst.len())`.
            unsafe {
                let qv = _mm256_loadu_si256(qp.add(i).cast::<__m256i>());
                if _mm256_testz_si256(qv, qv) != 0 {
                    _mm256_storeu_ps(dp.add(i), zero_f);
                } else {
                    let is_z = _mm256_cmpeq_epi32(qv, zero_i);
                    let is_p1 = _mm256_cmpeq_epi32(qv, p1_i);
                    let is_m1 = _mm256_cmpeq_epi32(qv, m1_i);
                    let small = _mm256_or_si256(is_z, _mm256_or_si256(is_p1, is_m1));
                    let base = if _mm256_movemask_epi8(small) == -1 {
                        zero_f
                    } else {
                        let qf = _mm256_cvtepi32_ps(qv);
                        _mm256_sub_ps(qf, _mm256_div_ps(bnum, qf))
                    };
                    let adj = _mm256_blendv_ps(base, bp1, _mm256_castsi256_ps(is_p1));
                    let adj = _mm256_blendv_ps(adj, bm1, _mm256_castsi256_ps(is_m1));
                    let dqv = _mm256_loadu_ps(dqp.add(i));
                    let val = _mm256_mul_ps(_mm256_mul_ps(adj, dqv), iq);
                    let out = _mm256_andnot_ps(_mm256_castsi256_ps(is_z), val);
                    _mm256_storeu_ps(dp.add(i), out);
                }
            }
            i += 8;
        }
        if i < n {
            scalar::jxl_dequant_block_f32(
                &q[i..n],
                &dq[i..n],
                &mut dst[i..n],
                bias1,
                bias_num,
                inv_q,
            );
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jxl_cfl_add_f32(
        dy: &[f32],
        dx: &mut [f32],
        db: &mut [f32],
        ytox: f32,
        ytob: f32,
    ) {
        if !ytox.is_finite() || !ytob.is_finite() || (ytox == 0.0 && ytob == 0.0) {
            scalar::jxl_cfl_add_f32(dy, dx, db, ytox, ytob);
            return;
        }
        let n = dy.len().min(dx.len()).min(db.len());
        let yp = dy.as_ptr();
        let xp = dx.as_mut_ptr();
        let bp = db.as_mut_ptr();
        let vx = _mm256_set1_ps(ytox);
        let vb = _mm256_set1_ps(ytob);
        let mut i = 0usize;
        match (ytox != 0.0, ytob != 0.0) {
            (true, true) => {
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n <= min(dy.len(), dx.len(), db.len())`.
                    unsafe {
                        let yv = _mm256_loadu_ps(yp.add(i));
                        let xv = _mm256_loadu_ps(xp.add(i));
                        let bv = _mm256_loadu_ps(bp.add(i));
                        _mm256_storeu_ps(xp.add(i), _mm256_add_ps(xv, _mm256_mul_ps(vx, yv)));
                        _mm256_storeu_ps(bp.add(i), _mm256_add_ps(bv, _mm256_mul_ps(vb, yv)));
                    }
                    i += 8;
                }
            }
            (false, true) => {
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n <= min(dy.len(), db.len())`.
                    unsafe {
                        let yv = _mm256_loadu_ps(yp.add(i));
                        let bv = _mm256_loadu_ps(bp.add(i));
                        _mm256_storeu_ps(bp.add(i), _mm256_add_ps(bv, _mm256_mul_ps(vb, yv)));
                    }
                    i += 8;
                }
            }
            (true, false) => {
                while i + 8 <= n {
                    // SAFETY: `i + 8 <= n <= min(dy.len(), dx.len())`.
                    unsafe {
                        let yv = _mm256_loadu_ps(yp.add(i));
                        let xv = _mm256_loadu_ps(xp.add(i));
                        _mm256_storeu_ps(xp.add(i), _mm256_add_ps(xv, _mm256_mul_ps(vx, yv)));
                    }
                    i += 8;
                }
            }
            (false, false) => return,
        }
        if i < n {
            scalar::jxl_cfl_add_f32(&dy[i..n], &mut dx[i..n], &mut db[i..n], ytox, ytob);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn linear_to_srgb_i32_x8(
        v: __m256,
        poly: &[__m256; 8],
        zero: __m256,
        one: __m256,
        knee: __m256,
        slope: __m256,
    ) -> __m256i {
        // x86 `vmaxps(v, 0.0)` maps `NaN` and `<= 0.0` to `+0.0`; `vminps` clamps `> 1.0` to `1.0`.
        let c = _mm256_min_ps(_mm256_max_ps(v, zero), one);
        let lin = _mm256_mul_ps(c, slope);
        let t = _mm256_sqrt_ps(_mm256_sqrt_ps(c));
        let mut acc = poly[7];
        acc = _mm256_add_ps(_mm256_mul_ps(acc, t), poly[6]);
        acc = _mm256_add_ps(_mm256_mul_ps(acc, t), poly[5]);
        acc = _mm256_add_ps(_mm256_mul_ps(acc, t), poly[4]);
        acc = _mm256_add_ps(_mm256_mul_ps(acc, t), poly[3]);
        acc = _mm256_add_ps(_mm256_mul_ps(acc, t), poly[2]);
        acc = _mm256_add_ps(_mm256_mul_ps(acc, t), poly[1]);
        acc = _mm256_add_ps(_mm256_mul_ps(acc, t), poly[0]);
        let curve = _mm256_min_ps(acc, one);
        let s = _mm256_blendv_ps(curve, lin, _mm256_cmp_ps::<_CMP_LE_OQ>(c, knee));
        let scaled = _mm256_add_ps(_mm256_mul_ps(s, _mm256_set1_ps(255.0)), _mm256_set1_ps(0.5));
        _mm256_cvttps_epi32(scaled)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jxl_xyb_to_srgb_u8(
        x: &[f32],
        y: &[f32],
        b: &[f32],
        params: &JxlXybParams,
        out_rgb: &mut [u8],
    ) {
        let n = x.len().min(y.len()).min(b.len()).min(out_rgb.len() / 3);
        let bc0 = _mm256_set1_ps(params.bias_cbrt[0]);
        let bc1 = _mm256_set1_ps(params.bias_cbrt[1]);
        let bc2 = _mm256_set1_ps(params.bias_cbrt[2]);
        let ob0 = _mm256_set1_ps(params.opsin_biases[0]);
        let ob1 = _mm256_set1_ps(params.opsin_biases[1]);
        let ob2 = _mm256_set1_ps(params.opsin_biases[2]);
        let m0 = params.mat[0].map(|v| _mm256_set1_ps(v));
        let m1 = params.mat[1].map(|v| _mm256_set1_ps(v));
        let m2 = params.mat[2].map(|v| _mm256_set1_ps(v));
        let poly = L2S_POLY.map(|v| _mm256_set1_ps(v));
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let knee = _mm256_set1_ps(LINEAR_TO_SRGB_KNEE);
        let slope = _mm256_set1_ps(SRGB_SLOPE);
        // Pack 4 `0x00BBGGRR` lanes into 12 contiguous `RGB` bytes.
        let shuf_rgb = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);

        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let bp = b.as_ptr();
        let op = out_rgb.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`, so `x/y/b[i..i+8]` and `out_rgb[3*i..3*i+24]` are valid.
            unsafe {
                let xv = _mm256_loadu_ps(xp.add(i));
                let yv = _mm256_loadu_ps(yp.add(i));
                let bv = _mm256_loadu_ps(bp.add(i));
                let gl = _mm256_sub_ps(_mm256_add_ps(yv, xv), bc0);
                let gm = _mm256_sub_ps(_mm256_sub_ps(yv, xv), bc1);
                let gs = _mm256_sub_ps(bv, bc2);
                let ml = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(gl, gl), gl), ob0);
                let mm = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(gm, gm), gm), ob1);
                let ms = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(gs, gs), gs), ob2);
                let r = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(m0[0], ml), _mm256_mul_ps(m0[1], mm)),
                    _mm256_mul_ps(m0[2], ms),
                );
                let g = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(m1[0], ml), _mm256_mul_ps(m1[1], mm)),
                    _mm256_mul_ps(m1[2], ms),
                );
                let bl = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(m2[0], ml), _mm256_mul_ps(m2[1], mm)),
                    _mm256_mul_ps(m2[2], ms),
                );
                let ri = linear_to_srgb_i32_x8(r, &poly, zero, one, knee, slope);
                let gi = linear_to_srgb_i32_x8(g, &poly, zero, one, knee, slope);
                let bi = linear_to_srgb_i32_x8(bl, &poly, zero, one, knee, slope);
                let packed = _mm256_or_si256(
                    ri,
                    _mm256_or_si256(_mm256_slli_epi32::<8>(gi), _mm256_slli_epi32::<16>(bi)),
                );
                let lo = _mm_shuffle_epi8(_mm256_castsi256_si128(packed), shuf_rgb);
                let hi = _mm_shuffle_epi8(_mm256_extracti128_si256::<1>(packed), shuf_rgb);
                let dst = op.add(i * 3);
                // Store 16 bytes of `lo` (bytes 12..16 overwritten below, within 24 B),
                // then 8 + 4 = 12 bytes of `hi` at `dst + 12..24`.
                _mm_storeu_si128(dst.cast::<__m128i>(), lo);
                dst.add(12)
                    .cast::<i64>()
                    .write_unaligned(_mm_cvtsi128_si64(hi));
                dst.add(20)
                    .cast::<i32>()
                    .write_unaligned(_mm_extract_epi32::<2>(hi));
            }
            i += 8;
        }
        if i < n {
            scalar::jxl_xyb_to_srgb_u8(
                &x[i..n],
                &y[i..n],
                &b[i..n],
                params,
                &mut out_rgb[i * 3..n * 3],
            );
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn abs_diff_ps(a: __m256, b: __m256, abs_mask: __m256) -> __m256 {
        _mm256_and_ps(_mm256_sub_ps(a, b), abs_mask)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn plus_sad_ps(
        c: &[__m256; 5],
        np: *const f32,
        w: usize,
        abs_mask: __m256,
    ) -> (__m256, __m256) {
        // SAFETY: caller ensures `np` is an interior 8-lane slice with 1-pixel halo in `w`.
        unsafe {
            let n0 = _mm256_loadu_ps(np);
            let d0 = abs_diff_ps(c[0], n0, abs_mask);
            let d1 = abs_diff_ps(c[1], _mm256_loadu_ps(np.sub(w)), abs_mask);
            let d2 = abs_diff_ps(c[2], _mm256_loadu_ps(np.add(w)), abs_mask);
            let d3 = abs_diff_ps(c[3], _mm256_loadu_ps(np.sub(1)), abs_mask);
            let d4 = abs_diff_ps(c[4], _mm256_loadu_ps(np.add(1)), abs_mask);
            let s = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3)),
                d4,
            );
            (s, n0)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_plus_ps(cp: *const f32, w: usize) -> [__m256; 5] {
        // SAFETY: caller ensures `cp` has a valid 1-pixel halo around its 8 lanes.
        unsafe {
            [
                _mm256_loadu_ps(cp),
                _mm256_loadu_ps(cp.sub(w)),
                _mm256_loadu_ps(cp.add(w)),
                _mm256_loadu_ps(cp.sub(1)),
                _mm256_loadu_ps(cp.add(1)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn sanitize_ps(v: __m256, abs_mask: __m256, fmax: __m256) -> __m256 {
        let fin = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_and_ps(v, abs_mask), fmax);
        _mm256_and_ps(v, fin)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn cross4_plus_sad_ps(cp: *const f32, w: usize, abs_mask: __m256) -> [__m256; 4] {
        // SAFETY: caller ensures `cp` has a valid 2-pixel halo around its 8 lanes in stride `w`.
        unsafe {
            let c0 = _mm256_loadu_ps(cp);
            let cu = _mm256_loadu_ps(cp.sub(w));
            let cd = _mm256_loadu_ps(cp.add(w));
            let cl = _mm256_loadu_ps(cp.sub(1));
            let cr = _mm256_loadu_ps(cp.add(1));
            let d_cu = abs_diff_ps(c0, cu, abs_mask);
            let d_cd = abs_diff_ps(cd, c0, abs_mask);
            let d_cl = abs_diff_ps(c0, cl, abs_mask);
            let d_cr = abs_diff_ps(cr, c0, abs_mask);
            let cul = _mm256_loadu_ps(cp.sub(w + 1));
            let cur = _mm256_loadu_ps(cp.sub(w - 1));
            let su = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(
                        d_cu,
                        abs_diff_ps(cu, _mm256_loadu_ps(cp.sub(2 * w)), abs_mask),
                    ),
                    _mm256_add_ps(d_cd, abs_diff_ps(cl, cul, abs_mask)),
                ),
                abs_diff_ps(cr, cur, abs_mask),
            );
            let cdl = _mm256_loadu_ps(cp.add(w - 1));
            let cdr = _mm256_loadu_ps(cp.add(w + 1));
            let sd = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(d_cd, d_cu),
                    _mm256_add_ps(
                        abs_diff_ps(cd, _mm256_loadu_ps(cp.add(2 * w)), abs_mask),
                        abs_diff_ps(cl, cdl, abs_mask),
                    ),
                ),
                abs_diff_ps(cr, cdr, abs_mask),
            );
            let sl = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(d_cl, abs_diff_ps(cu, cul, abs_mask)),
                    _mm256_add_ps(
                        abs_diff_ps(cd, cdl, abs_mask),
                        abs_diff_ps(cl, _mm256_loadu_ps(cp.sub(2)), abs_mask),
                    ),
                ),
                d_cr,
            );
            let sr = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(d_cr, abs_diff_ps(cu, cur, abs_mask)),
                    _mm256_add_ps(abs_diff_ps(cd, cdr, abs_mask), d_cl),
                ),
                abs_diff_ps(cr, _mm256_loadu_ps(cp.add(2)), abs_mask),
            );
            [su, sd, sl, sr]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn cross4_blend_ps(
        cp: *const f32,
        w: usize,
        wt: &[__m256; 4],
        pos: &[__m256; 4],
    ) -> __m256 {
        // SAFETY: caller ensures `cp` has a valid 1-pixel halo around its 8 lanes in stride `w`.
        unsafe {
            let mut a = _mm256_loadu_ps(cp);
            a = _mm256_add_ps(
                a,
                _mm256_and_ps(_mm256_mul_ps(wt[0], _mm256_loadu_ps(cp.sub(w))), pos[0]),
            );
            a = _mm256_add_ps(
                a,
                _mm256_and_ps(_mm256_mul_ps(wt[1], _mm256_loadu_ps(cp.add(w))), pos[1]),
            );
            a = _mm256_add_ps(
                a,
                _mm256_and_ps(_mm256_mul_ps(wt[2], _mm256_loadu_ps(cp.sub(1))), pos[2]),
            );
            _mm256_add_ps(
                a,
                _mm256_and_ps(_mm256_mul_ps(wt[3], _mm256_loadu_ps(cp.add(1))), pos[3]),
            )
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jxl_epf_row_f32(
        src: [&[f32]; 3],
        dst: [&mut [f32]; 3],
        sigma_row: &[f32],
        params: &JxlEpfRowParams,
    ) {
        let Some((_margin, bx_end)) = scalar::jxl_epf_validate(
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
        let [s0, s1, s2] = [src[0].as_ptr(), src[1].as_ptr(), src[2].as_ptr()];
        let [d0, d1, d2] = [
            dst[0].as_mut_ptr(),
            dst[1].as_mut_ptr(),
            dst[2].as_mut_ptr(),
        ];
        let cs0 = _mm256_set1_ps(params.channel_scale[0]);
        let cs1 = _mm256_set1_ps(params.channel_scale[1]);
        let cs2 = _mm256_set1_ps(params.channel_scale[2]);
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        let fmax = _mm256_set1_ps(f32::MAX);
        let scale_ok = params.sigma_scale > 0.0 && params.sigma_scale.is_finite();
        let num_base = JXL_EPF_INV_SIGMA_NUM * params.sigma_scale;
        let num_border = num_base * params.border_sad_mul;
        let num_i = if y_border { num_border } else { num_base };
        let num_vec = _mm256_setr_ps(
            num_border, num_i, num_i, num_i, num_i, num_i, num_i, num_border,
        );

        if params.pass_kind == 1 {
            for (bx, &sig) in sigma_row.iter().enumerate().take(bx_end).skip(1) {
                let x0 = bx * 8;
                let ci = row + x0;
                // SAFETY: `jxl_epf_validate` guarantees `y >= 2`, `src[c].len() >= (y + 3) * w`,
                // `dst[c].len() >= w`, `x0 >= 8`, and `x0 + 10 <= w` (so `w >= 18` and the full
                // 2-pixel halo around each 8-lane load stays in bounds).
                unsafe {
                    if !(scale_ok && sig >= JXL_EPF_MIN_SIGMA && sig.is_finite()) {
                        _mm256_storeu_ps(d0.add(x0), _mm256_loadu_ps(s0.add(ci)));
                        _mm256_storeu_ps(d1.add(x0), _mm256_loadu_ps(s1.add(ci)));
                        _mm256_storeu_ps(d2.add(x0), _mm256_loadu_ps(s2.add(ci)));
                        continue;
                    }
                    let inv_s = _mm256_div_ps(num_vec, _mm256_set1_ps(sig));
                    let p0 = s0.add(ci);
                    let p1 = s1.add(ci);
                    let p2 = s2.add(ci);
                    let q0 = cross4_plus_sad_ps(p0, w, abs_mask);
                    let mut sad = [
                        _mm256_mul_ps(q0[0], cs0),
                        _mm256_mul_ps(q0[1], cs0),
                        _mm256_mul_ps(q0[2], cs0),
                        _mm256_mul_ps(q0[3], cs0),
                    ];
                    let q1 = cross4_plus_sad_ps(p1, w, abs_mask);
                    for k in 0..4 {
                        sad[k] = _mm256_add_ps(sad[k], _mm256_mul_ps(q1[k], cs1));
                    }
                    let q2 = cross4_plus_sad_ps(p2, w, abs_mask);
                    let mut wt = [zero; 4];
                    let mut pos = [zero; 4];
                    let mut wsum = one;
                    for k in 0..4 {
                        let sk = _mm256_add_ps(sad[k], _mm256_mul_ps(q2[k], cs2));
                        let raw_w = _mm256_sub_ps(one, _mm256_mul_ps(sk, inv_s));
                        let pk = _mm256_cmp_ps::<_CMP_GT_OQ>(raw_w, zero);
                        let wk = _mm256_and_ps(raw_w, pk);
                        pos[k] = pk;
                        wt[k] = wk;
                        wsum = _mm256_add_ps(wsum, wk);
                    }
                    let inv_w = _mm256_div_ps(one, wsum);
                    let a0 = cross4_blend_ps(p0, w, &wt, &pos);
                    let a1 = cross4_blend_ps(p1, w, &wt, &pos);
                    let a2 = cross4_blend_ps(p2, w, &wt, &pos);
                    _mm256_storeu_ps(
                        d0.add(x0),
                        sanitize_ps(_mm256_mul_ps(a0, inv_w), abs_mask, fmax),
                    );
                    _mm256_storeu_ps(
                        d1.add(x0),
                        sanitize_ps(_mm256_mul_ps(a1, inv_w), abs_mask, fmax),
                    );
                    _mm256_storeu_ps(
                        d2.add(x0),
                        sanitize_ps(_mm256_mul_ps(a2, inv_w), abs_mask, fmax),
                    );
                }
            }
            return;
        }

        let (offsets, use_plus): (&[(isize, isize)], bool) = match params.pass_kind {
            0 => (&JXL_EPF_DIAMOND12, true),
            _ => (&JXL_EPF_CROSS4, false),
        };

        for (bx, &sig) in sigma_row.iter().enumerate().take(bx_end).skip(1) {
            let x0 = bx * 8;
            let ci = row + x0;
            // SAFETY: `jxl_epf_validate` guarantees `y >= margin`, `src[c].len() >=
            // (y + margin + 1) * w`, `dst[c].len() >= w`, `x0 >= 8 >= margin`, and
            // `x0 + 8 + margin <= w`, so every 8-lane load and its halo stay in bounds.
            unsafe {
                if !(scale_ok && sig >= JXL_EPF_MIN_SIGMA && sig.is_finite()) {
                    _mm256_storeu_ps(d0.add(x0), _mm256_loadu_ps(s0.add(ci)));
                    _mm256_storeu_ps(d1.add(x0), _mm256_loadu_ps(s1.add(ci)));
                    _mm256_storeu_ps(d2.add(x0), _mm256_loadu_ps(s2.add(ci)));
                    continue;
                }
                let inv_s = _mm256_div_ps(num_vec, _mm256_set1_ps(sig));
                let mut wsum = one;
                let (mut sum0, mut sum1, mut sum2) = if use_plus {
                    let cp0 = load_plus_ps(s0.add(ci), w);
                    let cp1 = load_plus_ps(s1.add(ci), w);
                    let cp2 = load_plus_ps(s2.add(ci), w);
                    let (mut a0, mut a1, mut a2) = (cp0[0], cp1[0], cp2[0]);
                    for &(dy, dx) in offsets {
                        let ni = y.wrapping_add_signed(dy) * w + x0.wrapping_add_signed(dx);
                        let (sc0, n0) = plus_sad_ps(&cp0, s0.add(ni), w, abs_mask);
                        let (sc1, n1) = plus_sad_ps(&cp1, s1.add(ni), w, abs_mask);
                        let (sc2, n2) = plus_sad_ps(&cp2, s2.add(ni), w, abs_mask);
                        let sad = _mm256_add_ps(
                            _mm256_add_ps(_mm256_mul_ps(sc0, cs0), _mm256_mul_ps(sc1, cs1)),
                            _mm256_mul_ps(sc2, cs2),
                        );
                        let raw_w = _mm256_sub_ps(one, _mm256_mul_ps(sad, inv_s));
                        let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(raw_w, zero);
                        let wt = _mm256_and_ps(raw_w, pos);
                        a0 = _mm256_add_ps(a0, _mm256_and_ps(_mm256_mul_ps(wt, n0), pos));
                        a1 = _mm256_add_ps(a1, _mm256_and_ps(_mm256_mul_ps(wt, n1), pos));
                        a2 = _mm256_add_ps(a2, _mm256_and_ps(_mm256_mul_ps(wt, n2), pos));
                        wsum = _mm256_add_ps(wsum, wt);
                    }
                    (a0, a1, a2)
                } else {
                    let c0 = _mm256_loadu_ps(s0.add(ci));
                    let c1 = _mm256_loadu_ps(s1.add(ci));
                    let c2 = _mm256_loadu_ps(s2.add(ci));
                    let (mut a0, mut a1, mut a2) = (c0, c1, c2);
                    for &(dy, dx) in offsets {
                        let ni = y.wrapping_add_signed(dy) * w + x0.wrapping_add_signed(dx);
                        let n0 = _mm256_loadu_ps(s0.add(ni));
                        let n1 = _mm256_loadu_ps(s1.add(ni));
                        let n2 = _mm256_loadu_ps(s2.add(ni));
                        let sad = _mm256_add_ps(
                            _mm256_add_ps(
                                _mm256_mul_ps(abs_diff_ps(c0, n0, abs_mask), cs0),
                                _mm256_mul_ps(abs_diff_ps(c1, n1, abs_mask), cs1),
                            ),
                            _mm256_mul_ps(abs_diff_ps(c2, n2, abs_mask), cs2),
                        );
                        let raw_w = _mm256_sub_ps(one, _mm256_mul_ps(sad, inv_s));
                        let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(raw_w, zero);
                        let wt = _mm256_and_ps(raw_w, pos);
                        a0 = _mm256_add_ps(a0, _mm256_and_ps(_mm256_mul_ps(wt, n0), pos));
                        a1 = _mm256_add_ps(a1, _mm256_and_ps(_mm256_mul_ps(wt, n1), pos));
                        a2 = _mm256_add_ps(a2, _mm256_and_ps(_mm256_mul_ps(wt, n2), pos));
                        wsum = _mm256_add_ps(wsum, wt);
                    }
                    (a0, a1, a2)
                };
                let inv_w = _mm256_div_ps(one, wsum);
                sum0 = sanitize_ps(_mm256_mul_ps(sum0, inv_w), abs_mask, fmax);
                sum1 = sanitize_ps(_mm256_mul_ps(sum1, inv_w), abs_mask, fmax);
                sum2 = sanitize_ps(_mm256_mul_ps(sum2, inv_w), abs_mask, fmax);
                _mm256_storeu_ps(d0.add(x0), sum0);
                _mm256_storeu_ps(d1.add(x0), sum1);
                _mm256_storeu_ps(d2.add(x0), sum2);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jxl_gaborish_row_f32(
        rm: &[f32],
        r0: &[f32],
        rp: &[f32],
        k0: f32,
        k1: f32,
        k2: f32,
        dst: &mut [f32],
    ) {
        let n = rm.len().min(r0.len()).min(rp.len()).min(dst.len());
        if n < 10 {
            scalar::jxl_gaborish_row_f32(rm, r0, rp, k0, k1, k2, dst);
            return;
        }
        let last = n - 1;
        let adj0 = ((rm[0] + rp[0]) + r0[0]) + r0[1];
        let diag0 = ((rm[0] + rm[1]) + rp[0]) + rp[1];
        dst[0] = (r0[0] * k0 + adj0 * k1) + diag0 * k2;
        let adj_l = ((rm[last] + rp[last]) + r0[last - 1]) + r0[last];
        let diag_l = ((rm[last - 1] + rm[last]) + rp[last - 1]) + rp[last];
        dst[last] = (r0[last] * k0 + adj_l * k1) + diag_l * k2;

        let vk0 = _mm256_set1_ps(k0);
        let vk1 = _mm256_set1_ps(k1);
        let vk2 = _mm256_set1_ps(k2);
        let mp = rm.as_ptr();
        let cp = r0.as_ptr();
        let pp = rp.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut x = 1usize;
        while x + 8 <= last {
            // SAFETY: `x >= 1` and `x + 8 <= last == n - 1`, so `[x - 1..x + 9]` is inside `0..n`
            // for `rm`, `r0`, `rp`, and `[x..x + 8]` is inside `1..last` for `dst`.
            unsafe {
                let adj = _mm256_add_ps(
                    _mm256_add_ps(
                        _mm256_add_ps(_mm256_loadu_ps(mp.add(x)), _mm256_loadu_ps(pp.add(x))),
                        _mm256_loadu_ps(cp.add(x - 1)),
                    ),
                    _mm256_loadu_ps(cp.add(x + 1)),
                );
                let diag = _mm256_add_ps(
                    _mm256_add_ps(
                        _mm256_add_ps(
                            _mm256_loadu_ps(mp.add(x - 1)),
                            _mm256_loadu_ps(mp.add(x + 1)),
                        ),
                        _mm256_loadu_ps(pp.add(x - 1)),
                    ),
                    _mm256_loadu_ps(pp.add(x + 1)),
                );
                let out = _mm256_add_ps(
                    _mm256_add_ps(
                        _mm256_mul_ps(_mm256_loadu_ps(cp.add(x)), vk0),
                        _mm256_mul_ps(adj, vk1),
                    ),
                    _mm256_mul_ps(diag, vk2),
                );
                _mm256_storeu_ps(dp.add(x), out);
            }
            x += 8;
        }
        while x < last {
            let adj = ((rm[x] + rp[x]) + r0[x - 1]) + r0[x + 1];
            let diag = ((rm[x - 1] + rm[x + 1]) + rp[x - 1]) + rp[x + 1];
            dst[x] = (r0[x] * k0 + adj * k1) + diag * k2;
            x += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jxl_idct_8x8_store_f32(block: &[f32; 64], dst: &mut [f32], dst_stride: usize) {
        if !scalar::jxl_rect_valid(dst.len(), dst_stride, 8, 8) {
            return;
        }
        // SAFETY: `block` is 64 contiguous `f32`s (8 rows of stride 8).
        let r = unsafe { load_tile_8x8(block.as_ptr(), 8) };
        let c = idct_1d_8(r);
        let t = transpose_8x8_ps(c);
        let out = transpose_8x8_ps(idct_1d_8(t));
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        let fmax = _mm256_set1_ps(f32::MAX);
        let dp = dst.as_mut_ptr();
        for (y, row) in out.into_iter().enumerate() {
            // SAFETY: `jxl_rect_valid` ensures `7 * dst_stride + 8 <= dst.len()`.
            unsafe {
                _mm256_storeu_ps(dp.add(y * dst_stride), sanitize_ps(row, abs_mask, fmax));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jxl_sanitize_store_f32(
        src: &[f32],
        src_stride: usize,
        dst: &mut [f32],
        dst_stride: usize,
        dims: (usize, usize),
        transposed: bool,
    ) {
        let (pw, ph) = dims;
        let (sw, sh) = if transposed { (ph, pw) } else { (pw, ph) };
        if !scalar::jxl_rect_valid(src.len(), src_stride, sw, sh)
            || !scalar::jxl_rect_valid(dst.len(), dst_stride, pw, ph)
        {
            return;
        }
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        let fmax = _mm256_set1_ps(f32::MAX);
        if transposed {
            let pw8 = pw & !7;
            let ph8 = ph & !7;
            {
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let mut y = 0usize;
                while y < ph8 {
                    let mut x = 0usize;
                    while x < pw8 {
                        // SAFETY: `x + 8 <= pw == sh` and `y + 8 <= ph == sw`, both validated by
                        // `jxl_rect_valid` for `src` and `dst`.
                        unsafe {
                            let tile = load_tile_8x8(sp.add(x * src_stride + y), src_stride);
                            let tr = transpose_8x8_ps(tile);
                            for (r, row) in tr.into_iter().enumerate() {
                                _mm256_storeu_ps(
                                    dp.add((y + r) * dst_stride + x),
                                    sanitize_ps(row, abs_mask, fmax),
                                );
                            }
                        }
                        x += 8;
                    }
                    y += 8;
                }
            }
            if pw8 < pw {
                for y in 0..ph8 {
                    let drow = &mut dst[y * dst_stride..y * dst_stride + pw];
                    for (x, d) in drow.iter_mut().enumerate().skip(pw8) {
                        let v = src[x * src_stride + y];
                        *d = if v.is_finite() { v } else { 0.0 };
                    }
                }
            }
            for y in ph8..ph {
                let drow = &mut dst[y * dst_stride..y * dst_stride + pw];
                for (x, d) in drow.iter_mut().enumerate() {
                    let v = src[x * src_stride + y];
                    *d = if v.is_finite() { v } else { 0.0 };
                }
            }
        } else {
            let pw8 = pw & !7;
            for y in 0..ph {
                let srow = &src[y * src_stride..y * src_stride + pw];
                let drow = &mut dst[y * dst_stride..y * dst_stride + pw];
                let sp = srow.as_ptr();
                let dp = drow.as_mut_ptr();
                let mut x = 0usize;
                while x < pw8 {
                    // SAFETY: `x + 8 <= pw8 <= pw == srow.len() == drow.len()`.
                    unsafe {
                        let v = _mm256_loadu_ps(sp.add(x));
                        _mm256_storeu_ps(dp.add(x), sanitize_ps(v, abs_mask, fmax));
                    }
                    x += 8;
                }
                for (d, &v) in drow[pw8..].iter_mut().zip(&srow[pw8..]) {
                    *d = if v.is_finite() { v } else { 0.0 };
                }
            }
        }
    }
}

pub(crate) mod enc_kernels {
    use core::arch::x86_64::*;

    use super::codec_kernels::transpose_8x8_ps;
    use crate::scalar::{
        JPEG_AAN_C2_M_C6, JPEG_AAN_C2_P_C6, JPEG_AAN_C4, JPEG_AAN_C6, JPEG_INV_ZIGZAG_T,
        VP8_FDCT_C, VP8_FDCT_S, VP8_ZIGZAG, enc_rect_valid, paeth_predict,
    };
    use crate::{JpegQuantTable, Vp8QuantParams};

    /// Maps each bit `b in 0..64` of the unpermuted AVX2 `packs_epi32` + `packs_epi16`
    /// `movemask_epi8` pair to `(raw_i16_idx, zigzag_idx)`, avoiding six cross-lane `vpermq`s.
    const JPEG_PACKED_BIT_TO_RAW_ZZ: [(u8, u8); 64] = {
        let mut out = [(0u8, 0u8); 64];
        let mut b = 0usize;
        while b < 64 {
            let half = b >> 5; // 0: p01/p23, 1: p45/p67
            let in_half = b & 31;
            // `packs_epi16(pa, pb)` yields `[pa[0..8], pb[0..8], pa[8..16], pb[8..16]]`.
            let (pair_off, in_pair) = match in_half >> 3 {
                0 => (0usize, in_half),
                1 => (1usize, in_half - 8),
                2 => (0usize, in_half - 8),
                _ => (1usize, in_half - 16),
            };
            let pair = half * 2 + pair_off; // 0..4
            let raw_idx = pair * 16 + in_pair;
            // `packs_epi32(q_even, q_odd)` yields `[qe[0..4], qo[0..4], qe[4..8], qo[4..8]]`.
            let (u_off, v) = match in_pair >> 2 {
                0 => (0usize, in_pair),
                1 => (1usize, in_pair - 4),
                2 => (0usize, in_pair - 4),
                _ => (1usize, in_pair - 8),
            };
            let u = pair * 2 + u_off;
            out[b] = (raw_idx as u8, JPEG_INV_ZIGZAG_T[u * 8 + v]);
            b += 1;
        }
        out
    };

    #[inline]
    const fn pack_i16_pair(lo: i16, hi: i16) -> i32 {
        ((lo as u16 as u32) | ((hi as u16 as u32) << 16)) as i32
    }

    /// Load 8 interleaved RGB (`CH == 3`, 24 B) or RGBA (`CH == 4`, 32 B) pixels into two
    /// `__m256i` registers whose 8 `i32` lanes hold `i16` pairs `(r, g)` and `(b, 0)`.
    ///
    /// # Safety
    /// Caller must ensure `ptr` is valid for reading `8 * CH` bytes (`24` for `CH == 3`, `32` for
    /// `CH == 4`) and `CH` is `3` or `4`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_rgb8_rg_b0<const CH: usize>(
        ptr: *const u8,
        rg_mask: __m256i,
        b0_mask: __m256i,
    ) -> (__m256i, __m256i) {
        let v = if CH == 3 {
            // SAFETY: Two overlapping 16-byte unaligned loads cover `[0..16]` and `[8..24]`,
            // strictly within the caller-guaranteed 24 valid bytes.
            unsafe {
                let lo = _mm_loadu_si128(ptr.cast());
                let hi = _mm_loadu_si128(ptr.add(8).cast());
                _mm256_set_m128i(hi, lo)
            }
        } else {
            // SAFETY: Single 32-byte unaligned load covers `[0..32]` (`CH == 4`).
            unsafe { _mm256_loadu_si256(ptr.cast()) }
        };
        (
            _mm256_shuffle_epi8(v, rg_mask),
            _mm256_shuffle_epi8(v, b0_mask),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rgb8_masks<const CH: usize>() -> (__m256i, __m256i) {
        if CH == 3 {
            let rg = _mm256_setr_epi8(
                0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, 4, -1, 5, -1, 7, -1, 8,
                -1, 10, -1, 11, -1, 13, -1, 14, -1,
            );
            let b0 = _mm256_setr_epi8(
                2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, 6, -1, -1, -1, 9, -1,
                -1, -1, 12, -1, -1, -1, 15, -1, -1, -1,
            );
            (rg, b0)
        } else {
            let rg = _mm256_setr_epi8(
                0, -1, 1, -1, 4, -1, 5, -1, 8, -1, 9, -1, 12, -1, 13, -1, 0, -1, 1, -1, 4, -1, 5,
                -1, 8, -1, 9, -1, 12, -1, 13, -1,
            );
            let b0 = _mm256_setr_epi8(
                2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, -1, 2, -1, -1, -1, 6, -1,
                -1, -1, 10, -1, -1, -1, 14, -1, -1, -1,
            );
            (rg, b0)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn dot_rgb8(rg: __m256i, b0: __m256i, c_rg: __m256i, c_b0: __m256i, bias: __m256i) -> __m256i {
        _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(rg, c_rg), _mm256_madd_epi16(b0, c_b0)),
            bias,
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn pack_i32x8_to_i16x8(v: __m256i) -> __m128i {
        _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
    }

    /// Horizontally sum adjacent `i16`-pair 32-bit lanes across left (`l`) and right (`r`) 8-pixel
    /// vectors into 8 ordered `i16`-pair sums `[l0+l1, l2+l3, l4+l5, l6+l7, r0+r1, ..., r6+r7]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_pairs_i16(l: __m256i, r: __m256i) -> __m256i {
        let lf = _mm256_castsi256_ps(l);
        let rf = _mm256_castsi256_ps(r);
        let ev = _mm256_castps_si256(_mm256_shuffle_ps::<0b10_00_10_00>(lf, rf));
        let od = _mm256_castps_si256(_mm256_shuffle_ps::<0b11_01_11_01>(lf, rf));
        _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_add_epi16(ev, od))
    }

    #[target_feature(enable = "avx2")]
    fn jpeg_444_inner<const CH: usize>(
        src: &[u8],
        stride: usize,
        y: &mut [i16; 64],
        cb: &mut [i16; 64],
        cr: &mut [i16; 64],
    ) {
        let (rg_mask, b0_mask) = rgb8_masks::<CH>();
        let y_rg = _mm256_set1_epi32(pack_i16_pair(9_798, 19_235));
        let y_b0 = _mm256_set1_epi32(pack_i16_pair(3_735, 0));
        let cb_rg = _mm256_set1_epi32(pack_i16_pair(-5_529, -10_855));
        let cb_b0 = _mm256_set1_epi32(pack_i16_pair(16_384, 0));
        let cr_rg = _mm256_set1_epi32(pack_i16_pair(16_384, -13_720));
        let cr_b0 = _mm256_set1_epi32(pack_i16_pair(-2_664, 0));
        let y_bias = _mm256_set1_epi32(1_024 - (2_048 << 11));
        let c_bias = _mm256_set1_epi32(1_024);

        let sp = src.as_ptr();
        let yp = y.as_mut_ptr();
        let cbp = cb.as_mut_ptr();
        let crp = cr.as_mut_ptr();
        for py in 0..8 {
            // SAFETY: Caller verified `enc_rect_valid(src.len(), stride, 8 * CH, 8)`, so
            // `py * stride + 8 * CH <= src.len()` for `py in 0..8`.
            let (rg, b0) = unsafe { load_rgb8_rg_b0::<CH>(sp.add(py * stride), rg_mask, b0_mask) };
            let yv = pack_i32x8_to_i16x8(_mm256_srai_epi32::<11>(dot_rgb8(
                rg, b0, y_rg, y_b0, y_bias,
            )));
            let cbv = pack_i32x8_to_i16x8(_mm256_srai_epi32::<11>(dot_rgb8(
                rg, b0, cb_rg, cb_b0, c_bias,
            )));
            let crv = pack_i32x8_to_i16x8(_mm256_srai_epi32::<11>(dot_rgb8(
                rg, b0, cr_rg, cr_b0, c_bias,
            )));
            // SAFETY: `py * 8 + 8 <= 64` for all three `[i16; 64]` outputs; unaligned 16-byte stores.
            unsafe {
                _mm_storeu_si128(yp.add(py * 8).cast(), yv);
                _mm_storeu_si128(cbp.add(py * 8).cast(), cbv);
                _mm_storeu_si128(crp.add(py * 8).cast(), crv);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jpeg_rgb_to_ycbcr_444_8x8(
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
        if channels == 3 {
            jpeg_444_inner::<3>(src, stride, y, cb, cr);
        } else {
            jpeg_444_inner::<4>(src, stride, y, cb, cr);
        }
    }

    #[target_feature(enable = "avx2")]
    fn jpeg_420_inner<const CH: usize>(
        src: &[u8],
        stride: usize,
        y: &mut [[i16; 64]; 4],
        cb: &mut [i16; 64],
        cr: &mut [i16; 64],
    ) {
        let (rg_mask, b0_mask) = rgb8_masks::<CH>();
        let y_rg = _mm256_set1_epi32(pack_i16_pair(9_798, 19_235));
        let y_b0 = _mm256_set1_epi32(pack_i16_pair(3_735, 0));
        let cb_rg = _mm256_set1_epi32(pack_i16_pair(-5_529, -10_855));
        let cb_b0 = _mm256_set1_epi32(pack_i16_pair(16_384, 0));
        let cr_rg = _mm256_set1_epi32(pack_i16_pair(16_384, -13_720));
        let cr_b0 = _mm256_set1_epi32(pack_i16_pair(-2_664, 0));
        let y_bias = _mm256_set1_epi32(1_024 - (2_048 << 11));
        let c_bias = _mm256_set1_epi32(4_096);

        let sp = src.as_ptr();
        let cbp = cb.as_mut_ptr();
        let crp = cr.as_mut_ptr();
        let half_row = 8 * CH;
        for cy in 0..8 {
            let r0_off = (cy * 2) * stride;
            let r1_off = r0_off + stride;
            // SAFETY: Caller verified `enc_rect_valid(src.len(), stride, 16 * CH, 16)`, so both
            // rows `cy*2` and `cy*2+1` have `16 * CH` valid bytes (`[0..8*CH]` and `[8*CH..16*CH]`).
            let ((rg0l, b0l), (rg0r, b0r), (rg1l, b1l), (rg1r, b1r)) = unsafe {
                (
                    load_rgb8_rg_b0::<CH>(sp.add(r0_off), rg_mask, b0_mask),
                    load_rgb8_rg_b0::<CH>(sp.add(r0_off + half_row), rg_mask, b0_mask),
                    load_rgb8_rg_b0::<CH>(sp.add(r1_off), rg_mask, b0_mask),
                    load_rgb8_rg_b0::<CH>(sp.add(r1_off + half_row), rg_mask, b0_mask),
                )
            };
            let y0l = pack_i32x8_to_i16x8(_mm256_srai_epi32::<11>(dot_rgb8(
                rg0l, b0l, y_rg, y_b0, y_bias,
            )));
            let y1l = pack_i32x8_to_i16x8(_mm256_srai_epi32::<11>(dot_rgb8(
                rg1l, b1l, y_rg, y_b0, y_bias,
            )));
            let y0r = pack_i32x8_to_i16x8(_mm256_srai_epi32::<11>(dot_rgb8(
                rg0r, b0r, y_rg, y_b0, y_bias,
            )));
            let y1r = pack_i32x8_to_i16x8(_mm256_srai_epi32::<11>(dot_rgb8(
                rg1r, b1r, y_rg, y_b0, y_bias,
            )));

            let rgs = hsum_pairs_i16(_mm256_add_epi16(rg0l, rg1l), _mm256_add_epi16(rg0r, rg1r));
            let bs = hsum_pairs_i16(_mm256_add_epi16(b0l, b1l), _mm256_add_epi16(b0r, b1r));
            let cbv = pack_i32x8_to_i16x8(_mm256_srai_epi32::<13>(dot_rgb8(
                rgs, bs, cb_rg, cb_b0, c_bias,
            )));
            let crv = pack_i32x8_to_i16x8(_mm256_srai_epi32::<13>(dot_rgb8(
                rgs, bs, cr_rg, cr_b0, c_bias,
            )));

            let b_row = (cy >> 2) * 2;
            let ly = (cy & 3) * 16;
            let yl_ptr = y[b_row].as_mut_ptr();
            let yr_ptr = y[b_row + 1].as_mut_ptr();
            // SAFETY: `ly` is in `{0, 16, 32, 48}` so `ly + 16 <= 64` in each `[i16; 64]` block;
            // `cy * 8 + 8 <= 64` in `cb`/`cr`.
            unsafe {
                _mm_storeu_si128(yl_ptr.add(ly).cast(), y0l);
                _mm_storeu_si128(yl_ptr.add(ly + 8).cast(), y1l);
                _mm_storeu_si128(yr_ptr.add(ly).cast(), y0r);
                _mm_storeu_si128(yr_ptr.add(ly + 8).cast(), y1r);
                _mm_storeu_si128(cbp.add(cy * 8).cast(), cbv);
                _mm_storeu_si128(crp.add(cy * 8).cast(), crv);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jpeg_rgb_to_ycbcr_420_16x16(
        src: &[u8],
        stride: usize,
        channels: usize,
        y: &mut [[i16; 64]; 4],
        cb: &mut [i16; 64],
        cr: &mut [i16; 64],
    ) {
        if (channels != 3 && channels != 4) || !enc_rect_valid(src.len(), stride, 16 * channels, 16)
        {
            return;
        }
        if channels == 3 {
            jpeg_420_inner::<3>(src, stride, y, cb, cr);
        } else {
            jpeg_420_inner::<4>(src, stride, y, cb, cr);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn aan_1d_ps(x: [__m256; 8]) -> [__m256; 8] {
        let c4 = _mm256_set1_ps(JPEG_AAN_C4);
        let c6 = _mm256_set1_ps(JPEG_AAN_C6);
        let c2m6 = _mm256_set1_ps(JPEG_AAN_C2_M_C6);
        let c2p6 = _mm256_set1_ps(JPEG_AAN_C2_P_C6);

        let t0 = _mm256_add_ps(x[0], x[7]);
        let t7 = _mm256_sub_ps(x[0], x[7]);
        let t1 = _mm256_add_ps(x[1], x[6]);
        let t6 = _mm256_sub_ps(x[1], x[6]);
        let t2 = _mm256_add_ps(x[2], x[5]);
        let t5 = _mm256_sub_ps(x[2], x[5]);
        let t3 = _mm256_add_ps(x[3], x[4]);
        let t4 = _mm256_sub_ps(x[3], x[4]);

        let t10 = _mm256_add_ps(t0, t3);
        let t13 = _mm256_sub_ps(t0, t3);
        let t11 = _mm256_add_ps(t1, t2);
        let t12 = _mm256_sub_ps(t1, t2);
        let y0 = _mm256_add_ps(t10, t11);
        let y4 = _mm256_sub_ps(t10, t11);
        let z1 = _mm256_mul_ps(_mm256_add_ps(t12, t13), c4);
        let y2 = _mm256_add_ps(t13, z1);
        let y6 = _mm256_sub_ps(t13, z1);

        let t10o = _mm256_add_ps(t4, t5);
        let t11o = _mm256_add_ps(t5, t6);
        let t12o = _mm256_add_ps(t6, t7);
        let z5 = _mm256_mul_ps(_mm256_sub_ps(t10o, t12o), c6);
        let z2 = _mm256_add_ps(_mm256_mul_ps(c2m6, t10o), z5);
        let z4 = _mm256_add_ps(_mm256_mul_ps(c2p6, t12o), z5);
        let z3 = _mm256_mul_ps(t11o, c4);
        let z11 = _mm256_add_ps(t7, z3);
        let z13 = _mm256_sub_ps(t7, z3);
        [
            y0,
            _mm256_add_ps(z11, z4),
            y2,
            _mm256_sub_ps(z13, z2),
            y4,
            _mm256_add_ps(z13, z2),
            y6,
            _mm256_sub_ps(z11, z4),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn jpeg_fdct_quant_8x8(
        block: &[i16; 64],
        qt: &JpegQuantTable,
        out_zz: &mut [i16; 64],
    ) -> u64 {
        let bp = block.as_ptr();
        // SAFETY: `block` has 64 `i16`s; each `r * 8 + 8 <= 64` (16-byte unaligned load).
        let rows: [__m256; 8] = unsafe {
            [
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bp.cast()))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bp.add(8).cast()))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bp.add(16).cast()))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bp.add(24).cast()))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bp.add(32).cast()))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bp.add(40).cast()))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bp.add(48).cast()))),
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bp.add(56).cast()))),
            ]
        };
        let col = aan_1d_ps(rows);
        let tr = transpose_8x8_ps(col);
        let dct_t = aan_1d_ps(tr);

        let qp = qt.inv_q_t.as_ptr();
        // SAFETY: `qt.inv_q_t` has 64 finite `f32`s; `|dct_t * inv_q_t| <= 16_400` for all `i16`
        // inputs, so `_mm256_cvtps_epi32` (round-ties-to-even) cannot overflow `i32`.
        let q: [__m256i; 8] = unsafe {
            [
                _mm256_cvtps_epi32(_mm256_mul_ps(dct_t[0], _mm256_loadu_ps(qp))),
                _mm256_cvtps_epi32(_mm256_mul_ps(dct_t[1], _mm256_loadu_ps(qp.add(8)))),
                _mm256_cvtps_epi32(_mm256_mul_ps(dct_t[2], _mm256_loadu_ps(qp.add(16)))),
                _mm256_cvtps_epi32(_mm256_mul_ps(dct_t[3], _mm256_loadu_ps(qp.add(24)))),
                _mm256_cvtps_epi32(_mm256_mul_ps(dct_t[4], _mm256_loadu_ps(qp.add(32)))),
                _mm256_cvtps_epi32(_mm256_mul_ps(dct_t[5], _mm256_loadu_ps(qp.add(40)))),
                _mm256_cvtps_epi32(_mm256_mul_ps(dct_t[6], _mm256_loadu_ps(qp.add(48)))),
                _mm256_cvtps_epi32(_mm256_mul_ps(dct_t[7], _mm256_loadu_ps(qp.add(56)))),
            ]
        };

        let hi = _mm256_set1_epi16(1023);
        let lo_ac = _mm256_set1_epi16(-1023);
        let lo_dc = _mm256_setr_epi16(
            -1024, -1023, -1023, -1023, -1023, -1023, -1023, -1023, -1023, -1023, -1023, -1023,
            -1023, -1023, -1023, -1023,
        );
        let p01 = _mm256_max_epi16(_mm256_min_epi16(_mm256_packs_epi32(q[0], q[1]), hi), lo_dc);
        let p23 = _mm256_max_epi16(_mm256_min_epi16(_mm256_packs_epi32(q[2], q[3]), hi), lo_ac);
        let p45 = _mm256_max_epi16(_mm256_min_epi16(_mm256_packs_epi32(q[4], q[5]), hi), lo_ac);
        let p67 = _mm256_max_epi16(_mm256_min_epi16(_mm256_packs_epi32(q[6], q[7]), hi), lo_ac);

        let zero = _mm256_setzero_si256();
        let b03 = _mm256_packs_epi16(_mm256_cmpeq_epi16(p01, zero), _mm256_cmpeq_epi16(p23, zero));
        let b47 = _mm256_packs_epi16(_mm256_cmpeq_epi16(p45, zero), _mm256_cmpeq_epi16(p67, zero));
        let m_lo = !(_mm256_movemask_epi8(b03) as u32);
        let m_hi = !(_mm256_movemask_epi8(b47) as u32);
        let mut raw_nz = u64::from(m_lo) | (u64::from(m_hi) << 32);

        let op = out_zz.as_mut_ptr();
        // SAFETY: `out_zz` has 64 `i16`s (128 bytes); four 32-byte unaligned stores cover it.
        unsafe {
            _mm256_storeu_si256(op.cast(), zero);
            _mm256_storeu_si256(op.add(16).cast(), zero);
            _mm256_storeu_si256(op.add(32).cast(), zero);
            _mm256_storeu_si256(op.add(48).cast(), zero);
        }
        if raw_nz == 0 {
            return 0;
        }
        if raw_nz == 1 {
            out_zz[0] = _mm_cvtsi128_si32(_mm256_castsi256_si128(p01)) as i16;
            return 1;
        }

        let mut raw = [0i16; 64];
        let rp = raw.as_mut_ptr();
        // SAFETY: `raw` has 64 `i16`s (128 bytes); four 32-byte unaligned stores cover it.
        unsafe {
            _mm256_storeu_si256(rp.cast(), p01);
            _mm256_storeu_si256(rp.add(16).cast(), p23);
            _mm256_storeu_si256(rp.add(32).cast(), p45);
            _mm256_storeu_si256(rp.add(48).cast(), p67);
        }
        let mut zz_mask = 0u64;
        while raw_nz != 0 {
            let b = raw_nz.trailing_zeros() as usize;
            raw_nz &= raw_nz - 1;
            let (ri, zi) = JPEG_PACKED_BIT_TO_RAW_ZZ[b];
            let zi_u = usize::from(zi);
            out_zz[zi_u] = raw[usize::from(ri)];
            zz_mask |= 1u64 << zi_u;
        }
        zz_mask
    }

    #[target_feature(enable = "avx2")]
    fn vp8_yuv420_inner<const CH: usize>(
        src: &[u8],
        stride: usize,
        y: &mut [u8; 256],
        u: &mut [u8; 64],
        v: &mut [u8; 64],
    ) {
        let (rg_mask, b0_mask) = rgb8_masks::<CH>();
        let y_rg = _mm256_set1_epi32(pack_i16_pair(8_414, 16_519));
        let y_b0 = _mm256_set1_epi32(pack_i16_pair(3_208, 0));
        let u_rg = _mm256_set1_epi32(pack_i16_pair(-4_857, -9_535));
        let u_b0 = _mm256_set1_epi32(pack_i16_pair(14_392, 0));
        let v_rg = _mm256_set1_epi32(pack_i16_pair(14_392, -12_052));
        let v_b0 = _mm256_set1_epi32(pack_i16_pair(-2_340, 0));
        let y_bias = _mm256_set1_epi32((16 << 15) + 16_384);
        let c_bias = _mm256_set1_epi32((128 << 17) + 65_536);

        let sp = src.as_ptr();
        let yp = y.as_mut_ptr();
        let up = u.as_mut_ptr();
        let vp = v.as_mut_ptr();
        let half_row = 8 * CH;
        for cy in 0..8 {
            let r0_off = (cy * 2) * stride;
            let r1_off = r0_off + stride;
            // SAFETY: Caller verified `enc_rect_valid(src.len(), stride, 16 * CH, 16)`.
            let ((rg0l, b0l), (rg0r, b0r), (rg1l, b1l), (rg1r, b1r)) = unsafe {
                (
                    load_rgb8_rg_b0::<CH>(sp.add(r0_off), rg_mask, b0_mask),
                    load_rgb8_rg_b0::<CH>(sp.add(r0_off + half_row), rg_mask, b0_mask),
                    load_rgb8_rg_b0::<CH>(sp.add(r1_off), rg_mask, b0_mask),
                    load_rgb8_rg_b0::<CH>(sp.add(r1_off + half_row), rg_mask, b0_mask),
                )
            };
            let y0l = pack_i32x8_to_i16x8(_mm256_srai_epi32::<15>(dot_rgb8(
                rg0l, b0l, y_rg, y_b0, y_bias,
            )));
            let y0r = pack_i32x8_to_i16x8(_mm256_srai_epi32::<15>(dot_rgb8(
                rg0r, b0r, y_rg, y_b0, y_bias,
            )));
            let y1l = pack_i32x8_to_i16x8(_mm256_srai_epi32::<15>(dot_rgb8(
                rg1l, b1l, y_rg, y_b0, y_bias,
            )));
            let y1r = pack_i32x8_to_i16x8(_mm256_srai_epi32::<15>(dot_rgb8(
                rg1r, b1r, y_rg, y_b0, y_bias,
            )));
            let y0 = _mm_packus_epi16(y0l, y0r);
            let y1 = _mm_packus_epi16(y1l, y1r);

            let rgs = hsum_pairs_i16(_mm256_add_epi16(rg0l, rg1l), _mm256_add_epi16(rg0r, rg1r));
            let bs = hsum_pairs_i16(_mm256_add_epi16(b0l, b1l), _mm256_add_epi16(b0r, b1r));
            let u16v = pack_i32x8_to_i16x8(_mm256_srai_epi32::<17>(dot_rgb8(
                rgs, bs, u_rg, u_b0, c_bias,
            )));
            let v16v = pack_i32x8_to_i16x8(_mm256_srai_epi32::<17>(dot_rgb8(
                rgs, bs, v_rg, v_b0, c_bias,
            )));
            let uv = _mm_packus_epi16(u16v, v16v);
            // SAFETY: `cy * 32 + 32 <= 256` for `y`; `cy * 8 + 8 <= 64` for `u` and `v`.
            unsafe {
                _mm_storeu_si128(yp.add(cy * 32).cast(), y0);
                _mm_storeu_si128(yp.add(cy * 32 + 16).cast(), y1);
                _mm_storeu_si64(up.add(cy * 8), uv);
                _mm_storeu_si64(vp.add(cy * 8), _mm_srli_si128::<8>(uv));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8_rgb_to_yuv420_16x16(
        src: &[u8],
        stride: usize,
        channels: usize,
        y: &mut [u8; 256],
        u: &mut [u8; 64],
        v: &mut [u8; 64],
    ) {
        if (channels != 3 && channels != 4) || !enc_rect_valid(src.len(), stride, 16 * channels, 16)
        {
            return;
        }
        if channels == 3 {
            vp8_yuv420_inner::<3>(src, stride, y, u, v);
        } else {
            vp8_yuv420_inner::<4>(src, stride, y, u, v);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_sad_128(v: __m128i) -> u32 {
        (_mm_cvtsi128_si64(v) as u64 + _mm_extract_epi64::<1>(v) as u64) as u32
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_u64_256(v: __m256i) -> u64 {
        let s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        (_mm_cvtsi128_si64(s) as u64) + (_mm_extract_epi64::<1>(s) as u64)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8_pick_intra16_sad(
        src: &[u8; 256],
        top: &[u8; 16],
        left: &[u8; 16],
        top_left: u8,
        dc: u8,
        best_pred: &mut [u8; 256],
    ) -> (u8, u32) {
        // SAFETY: `top` is 16 bytes; unaligned 16-byte load.
        let top_v = unsafe { _mm_loadu_si128(top.as_ptr().cast()) };
        let zero128 = _mm_setzero_si128();
        let top_lo = _mm_unpacklo_epi8(top_v, zero128);
        let top_hi = _mm_unpackhi_epi8(top_v, zero128);
        let dc_v = _mm_set1_epi8(dc as i8);
        let tl = i16::from(top_left);

        let mut acc_dc = zero128;
        let mut acc_v = zero128;
        let mut acc_h = zero128;
        let mut acc_tm = zero128;
        let sp = src.as_ptr();
        let dp = best_pred.as_mut_ptr();
        // Store TM speculatively into `best_pred` so winning TM costs zero recomputation.
        for (r, &lv) in left.iter().enumerate() {
            // SAFETY: `r < 16`, so `r * 16 + 16 <= 256` for `src` and `best_pred`.
            let s = unsafe { _mm_loadu_si128(sp.add(r * 16).cast()) };
            let hv = _mm_set1_epi8(lv as i8);
            let lr = _mm_set1_epi16(i16::from(lv) - tl);
            let tm = _mm_packus_epi16(_mm_add_epi16(top_lo, lr), _mm_add_epi16(top_hi, lr));
            // SAFETY: `r * 16 + 16 <= 256`.
            unsafe { _mm_storeu_si128(dp.add(r * 16).cast(), tm) };
            acc_dc = _mm_add_epi64(acc_dc, _mm_sad_epu8(s, dc_v));
            acc_v = _mm_add_epi64(acc_v, _mm_sad_epu8(s, top_v));
            acc_h = _mm_add_epi64(acc_h, _mm_sad_epu8(s, hv));
            acc_tm = _mm_add_epi64(acc_tm, _mm_sad_epu8(s, tm));
        }
        let sads = [
            hsum_sad_128(acc_dc),
            hsum_sad_128(acc_v),
            hsum_sad_128(acc_h),
            hsum_sad_128(acc_tm),
        ];
        let mut best_mode = 0u8;
        let mut best_sad = sads[0];
        for (m, &sad) in sads.iter().enumerate().skip(1) {
            if sad < best_sad {
                best_sad = sad;
                best_mode = m as u8;
            }
        }
        match best_mode {
            0 => {
                let v = _mm256_set1_epi8(dc as i8);
                for k in 0..8 {
                    // SAFETY: `k * 32 + 32 <= 256`.
                    unsafe { _mm256_storeu_si256(dp.add(k * 32).cast(), v) };
                }
            }
            1 => {
                let v = _mm256_set_m128i(top_v, top_v);
                for k in 0..8 {
                    // SAFETY: `k * 32 + 32 <= 256`.
                    unsafe { _mm256_storeu_si256(dp.add(k * 32).cast(), v) };
                }
            }
            2 => {
                for (r, &lv) in left.iter().enumerate() {
                    // SAFETY: `r * 16 + 16 <= 256`.
                    unsafe { _mm_storeu_si128(dp.add(r * 16).cast(), _mm_set1_epi8(lv as i8)) };
                }
            }
            _ => {}
        }
        (best_mode, best_sad)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_4x4_i32(r: [__m128i; 4]) -> [__m128i; 4] {
        let t0 = _mm_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm_unpacklo_epi32(r[2], r[3]);
        let t2 = _mm_unpackhi_epi32(r[0], r[1]);
        let t3 = _mm_unpackhi_epi32(r[2], r[3]);
        [
            _mm_unpacklo_epi64(t0, t1),
            _mm_unpackhi_epi64(t0, t1),
            _mm_unpacklo_epi64(t2, t3),
            _mm_unpackhi_epi64(t2, t3),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8_fdct_4x4(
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
        let sp = src.as_ptr();
        let pp = pred.as_ptr();
        // SAFETY: `enc_rect_valid` guarantees `r * stride + 4 <= len` for `r in 0..4`.
        let (d0, d1, d2, d3) = unsafe {
            let load_diff = |r: usize| {
                let s = _mm_cvtepu8_epi32(_mm_loadu_si32(sp.add(r * src_stride)));
                let p = _mm_cvtepu8_epi32(_mm_loadu_si32(pp.add(r * pred_stride)));
                _mm_sub_epi32(s, p)
            };
            (load_diff(0), load_diff(1), load_diff(2), load_diff(3))
        };
        let kc = _mm_set1_epi32(VP8_FDCT_C);
        let ks = _mm_set1_epi32(VP8_FDCT_S);
        let r1 = _mm_set1_epi32(1_024);
        let a0 = _mm_add_epi32(d0, d3);
        let a1 = _mm_add_epi32(d1, d2);
        let a2 = _mm_sub_epi32(d1, d2);
        let a3 = _mm_sub_epi32(d0, d3);
        let t0 = _mm_slli_epi32::<3>(_mm_add_epi32(a0, a1));
        let t2 = _mm_slli_epi32::<3>(_mm_sub_epi32(a0, a1));
        let t1 = _mm_srai_epi32::<11>(_mm_add_epi32(
            _mm_add_epi32(_mm_mullo_epi32(a3, kc), _mm_mullo_epi32(a2, ks)),
            r1,
        ));
        let t3 = _mm_srai_epi32::<11>(_mm_add_epi32(
            _mm_sub_epi32(_mm_mullo_epi32(a3, ks), _mm_mullo_epi32(a2, kc)),
            r1,
        ));

        let [x0, x1, x2, x3] = transpose_4x4_i32([t0, t1, t2, t3]);
        let b0 = _mm_add_epi32(x0, x3);
        let b1 = _mm_add_epi32(x1, x2);
        let b2 = _mm_sub_epi32(x1, x2);
        let b3 = _mm_sub_epi32(x0, x3);
        let r_ev = _mm_set1_epi32(8);
        let r_od = _mm_set1_epi32(131_072);
        let c0 = _mm_srai_epi32::<4>(_mm_add_epi32(_mm_add_epi32(b0, b1), r_ev));
        let c2 = _mm_srai_epi32::<4>(_mm_add_epi32(_mm_sub_epi32(b0, b1), r_ev));
        let c1 = _mm_srai_epi32::<18>(_mm_add_epi32(
            _mm_add_epi32(_mm_mullo_epi32(b3, kc), _mm_mullo_epi32(b2, ks)),
            r_od,
        ));
        let c3 = _mm_srai_epi32::<18>(_mm_add_epi32(
            _mm_sub_epi32(_mm_mullo_epi32(b3, ks), _mm_mullo_epi32(b2, kc)),
            r_od,
        ));

        let [o0, o1, o2, o3] = transpose_4x4_i32([c0, c1, c2, c3]);
        let op = out.as_mut_ptr();
        // SAFETY: `out` has 16 `i16`s (32 bytes); two 16-byte unaligned stores cover it.
        unsafe {
            _mm_storeu_si128(op.cast(), _mm_packs_epi32(o0, o1));
            _mm_storeu_si128(op.add(8).cast(), _mm_packs_epi32(o2, o3));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn vp8_rot_i16x16<const SHIFT: i32>(
        a3: __m256i,
        a2: __m256i,
        k1: __m256i,
        k3: __m256i,
        bias: __m256i,
    ) -> (__m256i, __m256i) {
        let lo = _mm256_unpacklo_epi16(a3, a2);
        let hi = _mm256_unpackhi_epi16(a3, a2);
        let o1 = _mm256_packs_epi32(
            _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(_mm256_madd_epi16(lo, k1), bias)),
            _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(_mm256_madd_epi16(hi, k1), bias)),
        );
        let o3 = _mm256_packs_epi32(
            _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(_mm256_madd_epi16(lo, k3), bias)),
            _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(_mm256_madd_epi16(hi, k3), bias)),
        );
        (o1, o3)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8_fdct_4x4_16x16(src: &[u8; 256], pred: &[u8; 256], out: &mut [[i16; 16]; 16]) {
        let k1 = _mm256_set1_epi32(pack_i16_pair(VP8_FDCT_C as i16, VP8_FDCT_S as i16));
        let k3 = _mm256_set1_epi32(pack_i16_pair(VP8_FDCT_S as i16, -(VP8_FDCT_C as i16)));
        let r1 = _mm256_set1_epi32(1_024);
        let r_ev = _mm256_set1_epi16(8);
        let r_od = _mm256_set1_epi32(131_072);
        let sp = src.as_ptr();
        let pp = pred.as_ptr();

        for by in 0..4 {
            let base = by * 64;
            // SAFETY: `base + 64 <= 256` for `by in 0..4`; four 16-byte unaligned loads each.
            let (d0, d1, d2, d3) = unsafe {
                let ld = |r: usize| {
                    let s = _mm256_cvtepu8_epi16(_mm_loadu_si128(sp.add(base + r * 16).cast()));
                    let p = _mm256_cvtepu8_epi16(_mm_loadu_si128(pp.add(base + r * 16).cast()));
                    _mm256_sub_epi16(s, p)
                };
                (ld(0), ld(1), ld(2), ld(3))
            };
            // Pass 1 (columns): `|d| <= 255`, `|t0|, |t2| <= 8160`, `|t1|, |t3| <= 7539`.
            let a0 = _mm256_add_epi16(d0, d3);
            let a1 = _mm256_add_epi16(d1, d2);
            let a2 = _mm256_sub_epi16(d1, d2);
            let a3 = _mm256_sub_epi16(d0, d3);
            let t0 = _mm256_slli_epi16::<3>(_mm256_add_epi16(a0, a1));
            let t2 = _mm256_slli_epi16::<3>(_mm256_sub_epi16(a0, a1));
            let (t1, t3) = vp8_rot_i16x16::<11>(a3, a2, k1, k3, r1);

            // Transpose four 4x4 blocks `[A B || C D]` in place.
            let u0 = _mm256_unpacklo_epi16(t0, t1);
            let u1 = _mm256_unpacklo_epi16(t2, t3);
            let u2 = _mm256_unpackhi_epi16(t0, t1);
            let u3 = _mm256_unpackhi_epi16(t2, t3);
            let ac01 = _mm256_unpacklo_epi32(u0, u1);
            let ac23 = _mm256_unpackhi_epi32(u0, u1);
            let bd01 = _mm256_unpacklo_epi32(u2, u3);
            let bd23 = _mm256_unpackhi_epi32(u2, u3);
            let x0 = _mm256_unpacklo_epi64(ac01, bd01);
            let x1 = _mm256_unpackhi_epi64(ac01, bd01);
            let x2 = _mm256_unpacklo_epi64(ac23, bd23);
            let x3 = _mm256_unpackhi_epi64(ac23, bd23);

            // Pass 2 (rows): `|b0|, |b1| <= 16320`, `|b0 ± b1| + 8 <= 32648 <= i16::MAX`.
            let b0 = _mm256_add_epi16(x0, x3);
            let b1 = _mm256_add_epi16(x1, x2);
            let b2 = _mm256_sub_epi16(x1, x2);
            let b3 = _mm256_sub_epi16(x0, x3);
            let c0 = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(b0, b1), r_ev));
            let c2 = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_sub_epi16(b0, b1), r_ev));
            let (c1, c3) = vp8_rot_i16x16::<18>(b3, b2, k1, k3, r_od);

            // Transpose columns back into contiguous 4x4 row-major subblocks A, B, C, D.
            let v0 = _mm256_unpacklo_epi16(c0, c1);
            let v1 = _mm256_unpacklo_epi16(c2, c3);
            let v2 = _mm256_unpackhi_epi16(c0, c1);
            let v3 = _mm256_unpackhi_epi16(c2, c3);
            let o_ac01 = _mm256_unpacklo_epi32(v0, v1);
            let o_ac23 = _mm256_unpackhi_epi32(v0, v1);
            let o_bd01 = _mm256_unpacklo_epi32(v2, v3);
            let o_bd23 = _mm256_unpackhi_epi32(v2, v3);

            let ob = by * 4;
            let p0 = out[ob].as_mut_ptr();
            let p1 = out[ob + 1].as_mut_ptr();
            let p2 = out[ob + 2].as_mut_ptr();
            let p3 = out[ob + 3].as_mut_ptr();
            // SAFETY: Each `out[ob + k]` is `[i16; 16]` (32 bytes); unaligned 16-byte stores.
            unsafe {
                _mm_storeu_si128(p0.cast(), _mm256_castsi256_si128(o_ac01));
                _mm_storeu_si128(p0.add(8).cast(), _mm256_castsi256_si128(o_ac23));
                _mm_storeu_si128(p1.cast(), _mm256_castsi256_si128(o_bd01));
                _mm_storeu_si128(p1.add(8).cast(), _mm256_castsi256_si128(o_bd23));
                _mm_storeu_si128(p2.cast(), _mm256_extracti128_si256::<1>(o_ac01));
                _mm_storeu_si128(p2.add(8).cast(), _mm256_extracti128_si256::<1>(o_ac23));
                _mm_storeu_si128(p3.cast(), _mm256_extracti128_si256::<1>(o_bd01));
                _mm_storeu_si128(p3.add(8).cast(), _mm256_extracti128_si256::<1>(o_bd23));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8_fwht_4x4(input: &[i16; 16], out: &mut [i32; 16]) {
        let ip = input.as_ptr();
        // SAFETY: `input` has 16 `i16`s (32 bytes); four 8-byte unaligned loads cover it.
        let (x0, x1, x2, x3) = unsafe {
            (
                _mm_cvtepi16_epi32(_mm_loadu_si64(ip.cast())),
                _mm_cvtepi16_epi32(_mm_loadu_si64(ip.add(4).cast())),
                _mm_cvtepi16_epi32(_mm_loadu_si64(ip.add(8).cast())),
                _mm_cvtepi16_epi32(_mm_loadu_si64(ip.add(12).cast())),
            )
        };
        let a0 = _mm_add_epi32(x0, x3);
        let a1 = _mm_add_epi32(x1, x2);
        let a2 = _mm_sub_epi32(x1, x2);
        let a3 = _mm_sub_epi32(x0, x3);
        let [y0, y1, y2, y3] = transpose_4x4_i32([
            _mm_add_epi32(a0, a1),
            _mm_add_epi32(a3, a2),
            _mm_sub_epi32(a0, a1),
            _mm_sub_epi32(a3, a2),
        ]);
        let b0 = _mm_add_epi32(y0, y3);
        let b1 = _mm_add_epi32(y1, y2);
        let b2 = _mm_sub_epi32(y1, y2);
        let b3 = _mm_sub_epi32(y0, y3);
        let one = _mm_set1_epi32(1);
        let [o0, o1, o2, o3] = transpose_4x4_i32([
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_add_epi32(b0, b1), one)),
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_add_epi32(b3, b2), one)),
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_sub_epi32(b0, b1), one)),
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_sub_epi32(b3, b2), one)),
        ]);
        let op = out.as_mut_ptr();
        // SAFETY: `out` has 16 `i32`s (64 bytes); four 16-byte unaligned stores cover it.
        unsafe {
            _mm_storeu_si128(op.cast(), o0);
            _mm_storeu_si128(op.add(4).cast(), o1);
            _mm_storeu_si128(op.add(8).cast(), o2);
            _mm_storeu_si128(op.add(12).cast(), o3);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn vp8_quantize_4x4(
        coeffs: &[i16; 16],
        q: &Vp8QuantParams,
        skip_dc: bool,
        levels_zz: &mut [i16; 16],
        dequant: &mut [i32; 16],
    ) -> u16 {
        let cp = coeffs.as_ptr();
        // SAFETY: `coeffs` has 16 `i16`s (32 bytes); two 16-byte unaligned loads cover it.
        let (c_lo, c_hi) = unsafe {
            (
                _mm256_cvtepi16_epi32(_mm_loadu_si128(cp.cast())),
                _mm256_cvtepi16_epi32(_mm_loadu_si128(cp.add(8).cast())),
            )
        };
        let ac_iq = q.ac_iq as i32;
        let ac_bias = q.ac_bias as i32;
        let ac_q = i32::from(q.ac_q);
        let (dc_iq, dc_bias, dc_q) = if skip_dc {
            (0, 0, 0)
        } else {
            (q.dc_iq as i32, q.dc_bias as i32, i32::from(q.dc_q))
        };
        let iq_lo = _mm256_setr_epi32(dc_iq, ac_iq, ac_iq, ac_iq, ac_iq, ac_iq, ac_iq, ac_iq);
        let iq_hi = _mm256_set1_epi32(ac_iq);
        let bias_lo = _mm256_setr_epi32(
            dc_bias, ac_bias, ac_bias, ac_bias, ac_bias, ac_bias, ac_bias, ac_bias,
        );
        let bias_hi = _mm256_set1_epi32(ac_bias);
        let q_lo = _mm256_setr_epi32(dc_q, ac_q, ac_q, ac_q, ac_q, ac_q, ac_q, ac_q);
        let q_hi = _mm256_set1_epi32(ac_q);
        let max_lv = _mm256_set1_epi32(2_047);

        let mag_lo = _mm256_min_epu32(
            _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_mullo_epi32(_mm256_abs_epi32(c_lo), iq_lo),
                bias_lo,
            )),
            max_lv,
        );
        let mag_hi = _mm256_min_epu32(
            _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_mullo_epi32(_mm256_abs_epi32(c_hi), iq_hi),
                bias_hi,
            )),
            max_lv,
        );
        let any = _mm256_or_si256(mag_lo, mag_hi);
        let dp = dequant.as_mut_ptr();
        let lp = levels_zz.as_mut_ptr();
        if _mm256_testz_si256(any, any) != 0 {
            let z = _mm256_setzero_si256();
            // SAFETY: `levels_zz` is 32 bytes; `dequant` is 64 bytes.
            unsafe {
                _mm256_storeu_si256(lp.cast(), z);
                _mm256_storeu_si256(dp.cast(), z);
                _mm256_storeu_si256(dp.add(8).cast(), z);
            }
            return 0;
        }
        let s_lo = _mm256_sign_epi32(mag_lo, c_lo);
        let s_hi = _mm256_sign_epi32(mag_hi, c_hi);
        // SAFETY: `dequant` is 64 bytes (two 32-byte unaligned stores).
        unsafe {
            _mm256_storeu_si256(dp.cast(), _mm256_mullo_epi32(s_lo, q_lo));
            _mm256_storeu_si256(dp.add(8).cast(), _mm256_mullo_epi32(s_hi, q_hi));
        }
        let mut levels = [0i16; 16];
        // SAFETY: `levels` is 32 bytes (two 16-byte unaligned stores).
        unsafe {
            _mm_storeu_si128(levels.as_mut_ptr().cast(), pack_i32x8_to_i16x8(s_lo));
            _mm_storeu_si128(levels.as_mut_ptr().add(8).cast(), pack_i32x8_to_i16x8(s_hi));
        }
        let mut mask = 0u16;
        for (zi, &ri) in VP8_ZIGZAG.iter().enumerate() {
            let lv = levels[usize::from(ri)];
            levels_zz[zi] = lv;
            mask |= u16::from(lv != 0) << zi;
        }
        mask
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn paeth_i16x16(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        let da = _mm256_sub_epi16(b, c);
        let db = _mm256_sub_epi16(a, c);
        let pa = _mm256_abs_epi16(da);
        let pb = _mm256_abs_epi16(db);
        let pc = _mm256_abs_epi16(_mm256_add_epi16(da, db));
        let bc = _mm256_blendv_epi8(b, c, _mm256_cmpgt_epi16(pb, pc));
        _mm256_blendv_epi8(a, bc, _mm256_cmpgt_epi16(pa, _mm256_min_epi16(pb, pc)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn paeth_u8x32(a: __m256i, b: __m256i, c: __m256i, zero: __m256i) -> __m256i {
        let lo = paeth_i16x16(
            _mm256_unpacklo_epi8(a, zero),
            _mm256_unpacklo_epi8(b, zero),
            _mm256_unpacklo_epi8(c, zero),
        );
        let hi = paeth_i16x16(
            _mm256_unpackhi_epi8(a, zero),
            _mm256_unpackhi_epi8(b, zero),
            _mm256_unpackhi_epi8(c, zero),
        );
        _mm256_packus_epi16(lo, hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn avg_floor_u8x32(a: __m256i, b: __m256i, ones: __m256i) -> __m256i {
        _mm256_sub_epi8(
            _mm256_avg_epu8(a, b),
            _mm256_and_si256(_mm256_xor_si256(a, b), ones),
        )
    }

    #[target_feature(enable = "avx2")]
    fn apply_sub(row: &[u8], bpp: usize, out: &mut [u8]) {
        let n = row.len();
        let head = bpp.min(n);
        out[..head].copy_from_slice(&row[..head]);
        let rp = row.as_ptr();
        let op = out.as_mut_ptr();
        let mut i = head;
        while i + 32 <= n {
            // SAFETY: `i >= head == bpp` and `i + 32 <= n <= out.len()`.
            unsafe {
                let x = _mm256_loadu_si256(rp.add(i).cast());
                let a = _mm256_loadu_si256(rp.add(i - bpp).cast());
                _mm256_storeu_si256(op.add(i).cast(), _mm256_sub_epi8(x, a));
            }
            i += 32;
        }
        while i < n {
            out[i] = row[i].wrapping_sub(row[i - bpp]);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn png_filter_row_adaptive(
        row: &[u8],
        prev: Option<&[u8]>,
        bpp: usize,
        out: &mut [u8],
    ) -> u8 {
        let n = row.len();
        if n == 0 || bpp == 0 || out.len() < n {
            return 0;
        }
        let prev = prev.filter(|p| p.len() >= n);
        let head = bpp.min(n);
        let zero = _mm256_setzero_si256();
        let rp = row.as_ptr();

        let Some(pr) = prev else {
            let mut s0 = 0u64;
            let mut s1 = 0u64;
            for &x in &row[..head] {
                let ax = u64::from((x as i8).unsigned_abs());
                s0 += ax;
                s1 += ax;
            }
            let mut a0 = zero;
            let mut a1 = zero;
            let mut i = head;
            while i + 32 <= n {
                // SAFETY: `i >= head == bpp` and `i + 32 <= n`.
                let (x, a) = unsafe {
                    (
                        _mm256_loadu_si256(rp.add(i).cast()),
                        _mm256_loadu_si256(rp.add(i - bpp).cast()),
                    )
                };
                a0 = _mm256_add_epi64(a0, _mm256_sad_epu8(_mm256_abs_epi8(x), zero));
                a1 = _mm256_add_epi64(
                    a1,
                    _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(x, a)), zero),
                );
                i += 32;
            }
            s0 += hsum_u64_256(a0);
            s1 += hsum_u64_256(a1);
            while i < n {
                let x = row[i];
                s0 += u64::from((x as i8).unsigned_abs());
                s1 += u64::from((x.wrapping_sub(row[i - bpp]) as i8).unsigned_abs());
                i += 1;
            }
            return if s1 < s0 {
                apply_sub(row, bpp, out);
                1
            } else {
                0
            };
        };

        let mut s0 = 0u64;
        let mut s1 = 0u64;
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
        let ones = _mm256_set1_epi8(1);
        let pp = pr.as_ptr();
        let mut a0 = zero;
        let mut a1 = zero;
        let mut a2 = zero;
        let mut a3 = zero;
        let mut a4 = zero;
        let mut i = head;
        while i + 32 <= n {
            // SAFETY: `i >= head == bpp` and `i + 32 <= n <= pr.len()`.
            let (x, a, b, c) = unsafe {
                (
                    _mm256_loadu_si256(rp.add(i).cast()),
                    _mm256_loadu_si256(rp.add(i - bpp).cast()),
                    _mm256_loadu_si256(pp.add(i).cast()),
                    _mm256_loadu_si256(pp.add(i - bpp).cast()),
                )
            };
            // `_mm256_abs_epi8(-128) == 0x80 == 128u8`, matching `i8::unsigned_abs`.
            a0 = _mm256_add_epi64(a0, _mm256_sad_epu8(_mm256_abs_epi8(x), zero));
            a1 = _mm256_add_epi64(
                a1,
                _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(x, a)), zero),
            );
            a2 = _mm256_add_epi64(
                a2,
                _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(x, b)), zero),
            );
            let avg = avg_floor_u8x32(a, b, ones);
            a3 = _mm256_add_epi64(
                a3,
                _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(x, avg)), zero),
            );
            let pa = paeth_u8x32(a, b, c, zero);
            a4 = _mm256_add_epi64(
                a4,
                _mm256_sad_epu8(_mm256_abs_epi8(_mm256_sub_epi8(x, pa)), zero),
            );
            i += 32;
        }
        s0 += hsum_u64_256(a0);
        s1 += hsum_u64_256(a1);
        s2 += hsum_u64_256(a2);
        s3 += hsum_u64_256(a3);
        s4 += hsum_u64_256(a4);
        while i < n {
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
            i += 1;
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
            1 => apply_sub(row, bpp, out),
            2 => {
                let op = out.as_mut_ptr();
                let mut j = 0usize;
                while j + 32 <= n {
                    // SAFETY: `j + 32 <= n <= pr.len()` and `n <= out.len()`.
                    unsafe {
                        let x = _mm256_loadu_si256(rp.add(j).cast());
                        let b = _mm256_loadu_si256(pp.add(j).cast());
                        _mm256_storeu_si256(op.add(j).cast(), _mm256_sub_epi8(x, b));
                    }
                    j += 32;
                }
                while j < n {
                    out[j] = row[j].wrapping_sub(pr[j]);
                    j += 1;
                }
            }
            3 => {
                for j in 0..head {
                    out[j] = row[j].wrapping_sub(pr[j] >> 1);
                }
                let op = out.as_mut_ptr();
                let mut j = head;
                while j + 32 <= n {
                    // SAFETY: `j >= head == bpp` and `j + 32 <= n <= pr.len()`, `n <= out.len()`.
                    unsafe {
                        let x = _mm256_loadu_si256(rp.add(j).cast());
                        let a = _mm256_loadu_si256(rp.add(j - bpp).cast());
                        let b = _mm256_loadu_si256(pp.add(j).cast());
                        _mm256_storeu_si256(
                            op.add(j).cast(),
                            _mm256_sub_epi8(x, avg_floor_u8x32(a, b, ones)),
                        );
                    }
                    j += 32;
                }
                while j < n {
                    let avg = ((u16::from(row[j - bpp]) + u16::from(pr[j])) >> 1) as u8;
                    out[j] = row[j].wrapping_sub(avg);
                    j += 1;
                }
            }
            _ => {
                for j in 0..head {
                    out[j] = row[j].wrapping_sub(pr[j]);
                }
                let op = out.as_mut_ptr();
                let mut j = head;
                while j + 32 <= n {
                    // SAFETY: `j >= head == bpp` and `j + 32 <= n <= pr.len()`, `n <= out.len()`.
                    unsafe {
                        let x = _mm256_loadu_si256(rp.add(j).cast());
                        let a = _mm256_loadu_si256(rp.add(j - bpp).cast());
                        let b = _mm256_loadu_si256(pp.add(j).cast());
                        let c = _mm256_loadu_si256(pp.add(j - bpp).cast());
                        _mm256_storeu_si256(
                            op.add(j).cast(),
                            _mm256_sub_epi8(x, paeth_u8x32(a, b, c, zero)),
                        );
                    }
                    j += 32;
                }
                while j < n {
                    out[j] = row[j].wrapping_sub(paeth_predict(row[j - bpp], pr[j], pr[j - bpp]));
                    j += 1;
                }
            }
        }
        best_f
    }
}

pub(crate) mod av1_enc_seq_kernels {
    use core::arch::x86_64::*;

    use crate::scalar::{
        self, av1_adst_out_idx, av1_adst8_fwd_stages, av1_adst8_inv_stages, av1_adst16_fwd_stages,
        av1_adst16_inv_stages, av1_brev, av1_cos128, av1_dct_fwd_stages, av1_dct_inv_stages,
        av1_enc_tx_valid, av1_quant_valid, av1_recip_div_u32, av1_rect_fits, av1_sin128,
        av1_yuv420_pair_width,
    };
    use crate::{Av1QuantParams, Av1RgbToYuvParams, Av1Tx1d};

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_4x4_i32(r: [__m128i; 4]) -> [__m128i; 4] {
        let t0 = _mm_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm_unpackhi_epi32(r[2], r[3]);
        [
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_8x8_i32(r: [__m256i; 8]) -> [__m256i; 8] {
        let p = r.map(|v| _mm256_castsi256_ps(v));
        super::codec_kernels::transpose_8x8_ps(p).map(|v| _mm256_castps_si256(v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn round2_12_x4(v: __m128i) -> __m128i {
        _mm_srai_epi32::<12>(_mm_add_epi32(v, _mm_set1_epi32(2048)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn round2_12_x8(v: __m256i) -> __m256i {
        _mm256_srai_epi32::<12>(_mm256_add_epi32(v, _mm256_set1_epi32(2048)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn round2_x8<const S: i32>(v: __m256i) -> __m256i {
        if S == 0 {
            v
        } else {
            _mm256_srai_epi32::<S>(_mm256_add_epi32(v, _mm256_set1_epi32(1 << (S - 1))))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn oor_x4(v: __m128i, lo: __m128i, hi: __m128i) -> __m128i {
        _mm_or_si128(_mm_cmpgt_epi32(lo, v), _mm_cmpgt_epi32(v, hi))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn oor_x8(v: __m256i, lo: __m256i, hi: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_cmpgt_epi32(lo, v), _mm256_cmpgt_epi32(v, hi))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp_x4(v: __m128i, lo: __m128i, hi: __m128i) -> __m128i {
        _mm_min_epi32(_mm_max_epi32(v, lo), hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp_x8(v: __m256i, lo: __m256i, hi: __m256i) -> __m256i {
        _mm256_min_epi32(_mm256_max_epi32(v, lo), hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rot_fwd_x4(t: &mut [__m128i; 4], a: usize, b: usize, angle: i32, flip: bool) {
        let (ta, tb) = if flip { (t[b], t[a]) } else { (t[a], t[b]) };
        let c = _mm_set1_epi32(i32::from(av1_cos128(-angle)));
        let sn = _mm_set1_epi32(i32::from(av1_sin128(-angle)));
        t[a] = round2_12_x4(_mm_sub_epi32(
            _mm_mullo_epi32(ta, c),
            _mm_mullo_epi32(tb, sn),
        ));
        t[b] = round2_12_x4(_mm_add_epi32(
            _mm_mullo_epi32(ta, sn),
            _mm_mullo_epi32(tb, c),
        ));
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn had_fwd_x4(t: &mut [__m128i; 4], a: usize, b: usize, flip: bool) {
        let (ia, ib) = if flip { (b, a) } else { (a, b) };
        let (x, y) = (t[ia], t[ib]);
        t[ia] = _mm_add_epi32(x, y);
        t[ib] = _mm_sub_epi32(x, y);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rot_fwd_x8(t: &mut [__m256i], a: usize, b: usize, angle: i32, flip: bool) {
        let (ta, tb) = if flip { (t[b], t[a]) } else { (t[a], t[b]) };
        let c = _mm256_set1_epi32(i32::from(av1_cos128(-angle)));
        let sn = _mm256_set1_epi32(i32::from(av1_sin128(-angle)));
        t[a] = round2_12_x8(_mm256_sub_epi32(
            _mm256_mullo_epi32(ta, c),
            _mm256_mullo_epi32(tb, sn),
        ));
        t[b] = round2_12_x8(_mm256_add_epi32(
            _mm256_mullo_epi32(ta, sn),
            _mm256_mullo_epi32(tb, c),
        ));
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn had_fwd_x8(t: &mut [__m256i], a: usize, b: usize, flip: bool) {
        let (ia, ib) = if flip { (b, a) } else { (a, b) };
        let (x, y) = (t[ia], t[ib]);
        t[ia] = _mm256_add_epi32(x, y);
        t[ib] = _mm256_sub_epi32(x, y);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rot_inv_x4(
        t: &mut [__m128i; 4],
        a: usize,
        b: usize,
        angle: i32,
        flip: bool,
        (lo, hi): (__m128i, __m128i),
        ovf: &mut __m128i,
    ) {
        let (ta, tb) = (t[a], t[b]);
        let c = _mm_set1_epi32(i32::from(av1_cos128(angle)));
        let sn = _mm_set1_epi32(i32::from(av1_sin128(angle)));
        let x = round2_12_x4(_mm_sub_epi32(
            _mm_mullo_epi32(ta, c),
            _mm_mullo_epi32(tb, sn),
        ));
        let y = round2_12_x4(_mm_add_epi32(
            _mm_mullo_epi32(ta, sn),
            _mm_mullo_epi32(tb, c),
        ));
        *ovf = _mm_or_si128(*ovf, _mm_or_si128(oor_x4(x, lo, hi), oor_x4(y, lo, hi)));
        let xc = clamp_x4(x, lo, hi);
        let yc = clamp_x4(y, lo, hi);
        if flip {
            t[a] = yc;
            t[b] = xc;
        } else {
            t[a] = xc;
            t[b] = yc;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn had_inv_x4(
        t: &mut [__m128i; 4],
        a: usize,
        b: usize,
        flip: bool,
        (lo, hi): (__m128i, __m128i),
    ) {
        let (ia, ib) = if flip { (b, a) } else { (a, b) };
        let (x, y) = (t[ia], t[ib]);
        t[ia] = clamp_x4(_mm_add_epi32(x, y), lo, hi);
        t[ib] = clamp_x4(_mm_sub_epi32(x, y), lo, hi);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rot_inv_x8(
        t: &mut [__m256i],
        a: usize,
        b: usize,
        angle: i32,
        flip: bool,
        (lo, hi): (__m256i, __m256i),
        ovf: &mut __m256i,
    ) {
        let (ta, tb) = (t[a], t[b]);
        let c = _mm256_set1_epi32(i32::from(av1_cos128(angle)));
        let sn = _mm256_set1_epi32(i32::from(av1_sin128(angle)));
        let x = round2_12_x8(_mm256_sub_epi32(
            _mm256_mullo_epi32(ta, c),
            _mm256_mullo_epi32(tb, sn),
        ));
        let y = round2_12_x8(_mm256_add_epi32(
            _mm256_mullo_epi32(ta, sn),
            _mm256_mullo_epi32(tb, c),
        ));
        *ovf = _mm256_or_si256(*ovf, _mm256_or_si256(oor_x8(x, lo, hi), oor_x8(y, lo, hi)));
        let xc = clamp_x8(x, lo, hi);
        let yc = clamp_x8(y, lo, hi);
        if flip {
            t[a] = yc;
            t[b] = xc;
        } else {
            t[a] = xc;
            t[b] = yc;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn had_inv_x8(t: &mut [__m256i], a: usize, b: usize, flip: bool, (lo, hi): (__m256i, __m256i)) {
        let (ia, ib) = if flip { (b, a) } else { (a, b) };
        let (x, y) = (t[ia], t[ib]);
        t[ia] = clamp_x8(_mm256_add_epi32(x, y), lo, hi);
        t[ib] = clamp_x8(_mm256_sub_epi32(x, y), lo, hi);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn fwd_1d_4x4(t: &mut [__m128i; 4], kind: Av1Tx1d) {
        match kind {
            Av1Tx1d::Dct => {
                av1_dct_fwd_stages!(
                    2usize,
                    |a, b, ang, fl| rot_fwd_x4(t, a, b, ang, fl),
                    |a, b, fl| had_fwd_x4(t, a, b, fl)
                );
                t.swap(1, 2);
            }
            Av1Tx1d::Adst => {
                let [x0, x1, x2, x3] = *t;
                let s0 = _mm_add_epi32(x0, x3);
                let s1 = _mm_add_epi32(x1, x3);
                let s3 = _mm_sub_epi32(_mm_add_epi32(x0, x1), x3);
                let c1 = _mm_set1_epi32(1321);
                let c2 = _mm_set1_epi32(2482);
                let c3 = _mm_set1_epi32(3344);
                let c4 = _mm_set1_epi32(3803);
                let c3x2 = _mm_mullo_epi32(c3, x2);
                t[0] = round2_12_x4(_mm_add_epi32(
                    _mm_add_epi32(_mm_mullo_epi32(c1, s0), _mm_mullo_epi32(c2, s1)),
                    c3x2,
                ));
                t[1] = round2_12_x4(_mm_mullo_epi32(c3, s3));
                t[2] = round2_12_x4(_mm_sub_epi32(
                    _mm_sub_epi32(_mm_mullo_epi32(c4, s0), _mm_mullo_epi32(c1, s1)),
                    c3x2,
                ));
                t[3] = round2_12_x4(_mm_add_epi32(
                    _mm_sub_epi32(_mm_mullo_epi32(c2, s0), _mm_mullo_epi32(c4, s1)),
                    c3x2,
                ));
            }
            Av1Tx1d::Idtx => {
                let k = _mm_set1_epi32(5793);
                for v in t.iter_mut() {
                    *v = round2_12_x4(_mm_mullo_epi32(*v, k));
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn inv_1d_4x4(t: &mut [__m128i; 4], kind: Av1Tx1d, range_bits: u32, ovf: &mut __m128i) {
        let lo = _mm_set1_epi32(-(1i32 << (range_bits - 1)));
        let hi = _mm_set1_epi32((1i32 << (range_bits - 1)) - 1);
        match kind {
            Av1Tx1d::Dct => {
                t.swap(1, 2);
                av1_dct_inv_stages!(
                    2usize,
                    |a, b, ang, fl| rot_inv_x4(t, a, b, ang, fl, (lo, hi), ovf),
                    |a, b, fl| had_inv_x4(t, a, b, fl, (lo, hi))
                );
            }
            Av1Tx1d::Adst => {
                let [t0, t1, t2, t3] = *t;
                let c1 = _mm_set1_epi32(1321);
                let c2 = _mm_set1_epi32(2482);
                let c3 = _mm_set1_epi32(3344);
                let c4 = _mm_set1_epi32(3803);
                let s0a = _mm_mullo_epi32(c1, t0);
                let s1a = _mm_mullo_epi32(c2, t0);
                let s3 = _mm_mullo_epi32(c3, t1);
                let s3a = _mm_mullo_epi32(c4, t2);
                let s4 = _mm_mullo_epi32(c1, t2);
                let s5 = _mm_mullo_epi32(c2, t3);
                let s6 = _mm_mullo_epi32(c4, t3);
                let a7 = _mm_sub_epi32(t0, t2);
                let b7 = _mm_add_epi32(a7, t3);
                let s0b = _mm_add_epi32(s0a, s3a);
                let s1b = _mm_sub_epi32(s1a, s4);
                let s2 = _mm_mullo_epi32(c3, b7);
                let s0 = _mm_add_epi32(s0b, s5);
                let s1 = _mm_sub_epi32(s1b, s6);
                let x0 = _mm_add_epi32(s0, s3);
                let x1 = _mm_add_epi32(s1, s3);
                let x2 = s2;
                let x3a = _mm_add_epi32(s0, s1);
                let lo1 = _mm_set1_epi32(-(1i32 << range_bits));
                let hi1 = _mm_set1_epi32((1i32 << range_bits) - 1);
                let lo12 = _mm_set1_epi32(-(1i32 << (range_bits + 11)));
                let hi12 = _mm_set1_epi32((1i32 << (range_bits + 11)) - 1);
                let mut o = _mm_or_si128(oor_x4(a7, lo1, hi1), oor_x4(b7, lo, hi));
                // Clamp `x3a` after checking so `x3 = x3a - s3` cannot wrap `i32` at `r = 18`.
                let x3a_c = clamp_x4(x3a, lo12, hi12);
                let x3 = _mm_sub_epi32(x3a_c, s3);
                let mut mn = s0a;
                let mut mx = s0a;
                for v in [
                    s1a, s3, s3a, s4, s5, s6, s0b, s1b, s2, s0, s1, x0, x1, x3a, x3,
                ] {
                    mn = _mm_min_epi32(mn, v);
                    mx = _mm_max_epi32(mx, v);
                }
                o = _mm_or_si128(
                    o,
                    _mm_or_si128(_mm_cmpgt_epi32(lo12, mn), _mm_cmpgt_epi32(mx, hi12)),
                );
                *ovf = _mm_or_si128(*ovf, o);
                t[0] = round2_12_x4(x0);
                t[1] = round2_12_x4(x1);
                t[2] = round2_12_x4(x2);
                t[3] = round2_12_x4(x3);
            }
            Av1Tx1d::Idtx => {
                let k = _mm_set1_epi32(5793);
                for v in t.iter_mut() {
                    *v = round2_12_x4(_mm_mullo_epi32(*v, k));
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn idtx_1d_x8<const LN: usize, const N: usize>(t: &mut [__m256i; N]) {
        if LN == 3 {
            for v in t.iter_mut() {
                *v = _mm256_slli_epi32::<1>(*v);
            }
        } else if LN == 4 {
            let k = _mm256_set1_epi32(11_586);
            for v in t.iter_mut() {
                *v = round2_12_x8(_mm256_mullo_epi32(*v, k));
            }
        } else {
            for v in t.iter_mut() {
                *v = _mm256_slli_epi32::<2>(*v);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn fwd_1d_x8<const LN: usize, const N: usize>(t: &mut [__m256i; N], kind: Av1Tx1d) {
        match kind {
            Av1Tx1d::Dct => {
                av1_dct_fwd_stages!(
                    LN,
                    |a, b, ang, fl| rot_fwd_x8(t, a, b, ang, fl),
                    |a, b, fl| had_fwd_x8(t, a, b, fl)
                );
                let cp = *t;
                for (i, slot) in t.iter_mut().enumerate() {
                    *slot = cp[av1_brev(LN, i)];
                }
            }
            Av1Tx1d::Adst => {
                let z = _mm256_setzero_si256();
                let mut cp = [z; N];
                for (i, &v) in t.iter().enumerate() {
                    cp[av1_adst_out_idx(LN, i)] = if (i & 1) != 0 {
                        _mm256_sub_epi32(z, v)
                    } else {
                        v
                    };
                }
                if LN == 3 {
                    av1_adst8_fwd_stages!(
                        |a, b, ang, fl| rot_fwd_x8(&mut cp, a, b, ang, fl),
                        |a, b, fl| had_fwd_x8(&mut cp, a, b, fl)
                    );
                } else {
                    av1_adst16_fwd_stages!(
                        |a, b, ang, fl| rot_fwd_x8(&mut cp, a, b, ang, fl),
                        |a, b, fl| had_fwd_x8(&mut cp, a, b, fl)
                    );
                }
                for (i, &v) in cp.iter().enumerate() {
                    let idx = if (i & 1) != 0 { i - 1 } else { N - i - 1 };
                    t[idx] = v;
                }
            }
            Av1Tx1d::Idtx => idtx_1d_x8::<LN, N>(t),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn inv_1d_x8<const LN: usize, const N: usize>(
        t: &mut [__m256i; N],
        kind: Av1Tx1d,
        lim: (__m256i, __m256i),
        ovf: &mut __m256i,
    ) {
        match kind {
            Av1Tx1d::Dct => {
                let cp = *t;
                for (i, slot) in t.iter_mut().enumerate() {
                    *slot = cp[av1_brev(LN, i)];
                }
                av1_dct_inv_stages!(
                    LN,
                    |a, b, ang, fl| rot_inv_x8(t, a, b, ang, fl, lim, ovf),
                    |a, b, fl| had_inv_x8(t, a, b, fl, lim)
                );
            }
            Av1Tx1d::Adst => {
                let cp = *t;
                for (i, slot) in t.iter_mut().enumerate() {
                    let idx = if (i & 1) != 0 { i - 1 } else { N - i - 1 };
                    *slot = cp[idx];
                }
                if LN == 3 {
                    av1_adst8_inv_stages!(
                        |a, b, ang, fl| rot_inv_x8(t, a, b, ang, fl, lim, ovf),
                        |a, b, fl| had_inv_x8(t, a, b, fl, lim)
                    );
                } else {
                    av1_adst16_inv_stages!(
                        |a, b, ang, fl| rot_inv_x8(t, a, b, ang, fl, lim, ovf),
                        |a, b, fl| had_inv_x8(t, a, b, fl, lim)
                    );
                }
                let cp2 = *t;
                let z = _mm256_setzero_si256();
                for (i, slot) in t.iter_mut().enumerate() {
                    let v = cp2[av1_adst_out_idx(LN, i)];
                    *slot = if (i & 1) != 0 {
                        _mm256_sub_epi32(z, v)
                    } else {
                        v
                    };
                }
            }
            Av1Tx1d::Idtx => idtx_1d_x8::<LN, N>(t),
        }
    }

    #[target_feature(enable = "avx2")]
    fn fwd_tx_large<const LN: usize, const N: usize, const MID: i32, const POST: i32>(
        res: &[i32],
        coeff: &mut [i32],
        col_kind: Av1Tx1d,
        row_kind: Av1Tx1d,
        dq_lim: i32,
        in_lim: i32,
    ) -> bool {
        let z = _mm256_setzero_si256();
        let in_lo = _mm256_set1_epi32(-in_lim);
        let in_hi = _mm256_set1_epi32(in_lim);
        let mut oob = z;
        let rp = res.as_ptr();
        let cp = coeff.as_mut_ptr();
        let mut c0 = 0usize;
        while c0 < N {
            let mut t = [z; N];
            for (r, slot) in t.iter_mut().enumerate() {
                // SAFETY: caller validated `res.len() >= N * N`; `r < N`, `c0 + 8 <= N`.
                let v = unsafe { _mm256_loadu_si256(rp.add(r * N + c0).cast()) };
                oob = _mm256_or_si256(oob, oor_x8(v, in_lo, in_hi));
                *slot = _mm256_slli_epi32::<2>(v);
            }
            if _mm256_testz_si256(oob, oob) == 0 {
                return false;
            }
            fwd_1d_x8::<LN, N>(&mut t, col_kind);
            for (r, &v) in t.iter().enumerate() {
                // SAFETY: caller validated `coeff.len() >= N * N`; `r < N`, `c0 + 8 <= N`.
                unsafe { _mm256_storeu_si256(cp.add(r * N + c0).cast(), round2_x8::<MID>(v)) };
            }
            c0 += 8;
        }
        let dq_lo = _mm256_set1_epi32(-dq_lim);
        let dq_hi = _mm256_set1_epi32(dq_lim - 1);
        let mut r0 = 0usize;
        while r0 < N {
            let mut t = [z; N];
            let mut k = 0usize;
            while k < N {
                let mut blk = [z; 8];
                for (i, slot) in blk.iter_mut().enumerate() {
                    // SAFETY: `r0 + i < N` and `k + 8 <= N` within `coeff[..N * N]`.
                    *slot = unsafe { _mm256_loadu_si256(cp.add((r0 + i) * N + k).cast()) };
                }
                t[k..k + 8].copy_from_slice(&transpose_8x8_i32(blk));
                k += 8;
            }
            fwd_1d_x8::<LN, N>(&mut t, row_kind);
            let mut k = 0usize;
            while k < N {
                let mut blk = [z; 8];
                for (i, slot) in blk.iter_mut().enumerate() {
                    *slot = clamp_x8(round2_x8::<POST>(t[k + i]), dq_lo, dq_hi);
                }
                let tr = transpose_8x8_i32(blk);
                for (i, &v) in tr.iter().enumerate() {
                    // SAFETY: `r0 + i < N` and `k + 8 <= N` within `coeff[..N * N]`.
                    unsafe { _mm256_storeu_si256(cp.add((r0 + i) * N + k).cast(), v) };
                }
                k += 8;
            }
            r0 += 8;
        }
        true
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_fwd_tx_2d(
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
        let dq_lim = 1i32 << (7 + u32::from(bit_depth));
        let ok = match log2_n {
            2 => {
                let in_lo = _mm_set1_epi32(-1023);
                let in_hi = _mm_set1_epi32(1023);
                let mut oob = _mm_setzero_si128();
                let mut t = [_mm_setzero_si128(); 4];
                for (r, slot) in t.iter_mut().enumerate() {
                    // SAFETY: `res.len() >= 16`; `r * 4 + 4 <= 16`.
                    let v = unsafe { _mm_loadu_si128(res.as_ptr().add(r * 4).cast()) };
                    oob = _mm_or_si128(oob, oor_x4(v, in_lo, in_hi));
                    *slot = _mm_slli_epi32::<2>(v);
                }
                if _mm_testz_si128(oob, oob) != 0 {
                    fwd_1d_4x4(&mut t, col_kind);
                    t = transpose_4x4_i32(t);
                    fwd_1d_4x4(&mut t, row_kind);
                    let dq_lo = _mm_set1_epi32(-dq_lim);
                    let dq_hi = _mm_set1_epi32(dq_lim - 1);
                    t = transpose_4x4_i32(t.map(|v| clamp_x4(v, dq_lo, dq_hi)));
                    for (r, &v) in t.iter().enumerate() {
                        // SAFETY: `coeff.len() >= 16`; `r * 4 + 4 <= 16`.
                        unsafe { _mm_storeu_si128(coeff.as_mut_ptr().add(r * 4).cast(), v) };
                    }
                    true
                } else {
                    false
                }
            }
            3 => {
                let z = _mm256_setzero_si256();
                let in_lo = _mm256_set1_epi32(-1023);
                let in_hi = _mm256_set1_epi32(1023);
                let mut oob = z;
                let mut t = [z; 8];
                for (r, slot) in t.iter_mut().enumerate() {
                    // SAFETY: `res.len() >= 64`; `r * 8 + 8 <= 64`.
                    let v = unsafe { _mm256_loadu_si256(res.as_ptr().add(r * 8).cast()) };
                    oob = _mm256_or_si256(oob, oor_x8(v, in_lo, in_hi));
                    *slot = _mm256_slli_epi32::<2>(v);
                }
                if _mm256_testz_si256(oob, oob) != 0 {
                    fwd_1d_x8::<3, 8>(&mut t, col_kind);
                    t = transpose_8x8_i32(t.map(|v| round2_x8::<1>(v)));
                    fwd_1d_x8::<3, 8>(&mut t, row_kind);
                    let dq_lo = _mm256_set1_epi32(-dq_lim);
                    let dq_hi = _mm256_set1_epi32(dq_lim - 1);
                    t = transpose_8x8_i32(t.map(|v| clamp_x8(v, dq_lo, dq_hi)));
                    for (r, &v) in t.iter().enumerate() {
                        // SAFETY: `coeff.len() >= 64`; `r * 8 + 8 <= 64`.
                        unsafe { _mm256_storeu_si256(coeff.as_mut_ptr().add(r * 8).cast(), v) };
                    }
                    true
                } else {
                    false
                }
            }
            4 => fwd_tx_large::<4, 16, 2, 0>(res, coeff, col_kind, row_kind, dq_lim, 1023),
            _ => fwd_tx_large::<5, 32, 2, 2>(res, coeff, col_kind, row_kind, dq_lim, 1000),
        };
        if !ok {
            scalar::av1_fwd_tx_2d(res, coeff, log2_n, col_kind, row_kind, bit_depth);
        }
    }

    #[target_feature(enable = "avx2")]
    fn inv_tx_large<const LN: usize, const N: usize, const RS: i32>(
        dequant: &[i32],
        res_out: &mut [i32],
        col_kind: Av1Tx1d,
        row_kind: Av1Tx1d,
        row_r: u32,
    ) -> bool {
        let z = _mm256_setzero_si256();
        let row_lim = (
            _mm256_set1_epi32(-(1i32 << (row_r - 1))),
            _mm256_set1_epi32((1i32 << (row_r - 1)) - 1),
        );
        let col_lim = (_mm256_set1_epi32(-32_768), _mm256_set1_epi32(32_767));
        let mut ovf = z;
        let dp = dequant.as_ptr();
        let op = res_out.as_mut_ptr();
        let mut r0 = 0usize;
        while r0 < N {
            let mut t = [z; N];
            let mut any = z;
            let mut k = 0usize;
            while k < N {
                let mut blk = [z; 8];
                for (i, slot) in blk.iter_mut().enumerate() {
                    // SAFETY: caller validated `dequant.len() >= N * N`; `r0 + i < N`, `k + 8 <= N`.
                    let v = unsafe { _mm256_loadu_si256(dp.add((r0 + i) * N + k).cast()) };
                    any = _mm256_or_si256(any, v);
                    ovf = _mm256_or_si256(ovf, oor_x8(v, row_lim.0, row_lim.1));
                    *slot = clamp_x8(v, row_lim.0, row_lim.1);
                }
                t[k..k + 8].copy_from_slice(&transpose_8x8_i32(blk));
                k += 8;
            }
            if _mm256_testz_si256(any, any) != 0 {
                // SAFETY: `r0 + 8 <= N`, so `8 * N` `i32`s from `op.add(r0 * N)` lie in `res_out`.
                unsafe { core::ptr::write_bytes(op.add(r0 * N), 0, 8 * N) };
                r0 += 8;
                continue;
            }
            inv_1d_x8::<LN, N>(&mut t, row_kind, row_lim, &mut ovf);
            if _mm256_testz_si256(ovf, ovf) == 0 {
                return false;
            }
            let mut k = 0usize;
            while k < N {
                let mut blk = [z; 8];
                for (i, slot) in blk.iter_mut().enumerate() {
                    *slot = clamp_x8(round2_x8::<RS>(t[k + i]), col_lim.0, col_lim.1);
                }
                let tr = transpose_8x8_i32(blk);
                for (i, &v) in tr.iter().enumerate() {
                    // SAFETY: caller validated `res_out.len() >= N * N`; `r0 + i < N`, `k + 8 <= N`.
                    unsafe { _mm256_storeu_si256(op.add((r0 + i) * N + k).cast(), v) };
                }
                k += 8;
            }
            r0 += 8;
        }
        let mut c0 = 0usize;
        while c0 < N {
            let mut t = [z; N];
            let mut any = z;
            for (r, slot) in t.iter_mut().enumerate() {
                // SAFETY: `r < N` and `c0 + 8 <= N` within `res_out[..N * N]`.
                let v = unsafe { _mm256_loadu_si256(op.add(r * N + c0).cast()) };
                any = _mm256_or_si256(any, v);
                *slot = v;
            }
            if _mm256_testz_si256(any, any) != 0 {
                c0 += 8;
                continue;
            }
            inv_1d_x8::<LN, N>(&mut t, col_kind, col_lim, &mut ovf);
            if _mm256_testz_si256(ovf, ovf) == 0 {
                return false;
            }
            for (r, &v) in t.iter().enumerate() {
                // SAFETY: `r < N` and `c0 + 8 <= N` within `res_out[..N * N]`.
                unsafe { _mm256_storeu_si256(op.add(r * N + c0).cast(), round2_x8::<4>(v)) };
            }
            c0 += 8;
        }
        true
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_inv_tx_2d_checked(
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
        if bit_depth > 10 {
            return scalar::av1_inv_tx_2d_checked(
                dequant, res_out, log2_n, col_kind, row_kind, bit_depth,
            );
        }
        let row_r = u32::from(bit_depth) + 8;
        let ok = match log2_n {
            2 => {
                let z = _mm_setzero_si128();
                let rlo = _mm_set1_epi32(-(1i32 << (row_r - 1)));
                let rhi = _mm_set1_epi32((1i32 << (row_r - 1)) - 1);
                let clo = _mm_set1_epi32(-32_768);
                let chi = _mm_set1_epi32(32_767);
                let mut ovf = z;
                let mut t = [z; 4];
                for (r, slot) in t.iter_mut().enumerate() {
                    // SAFETY: `dequant.len() >= 16`; `r * 4 + 4 <= 16`.
                    let v = unsafe { _mm_loadu_si128(dequant.as_ptr().add(r * 4).cast()) };
                    ovf = _mm_or_si128(ovf, oor_x4(v, rlo, rhi));
                    *slot = clamp_x4(v, rlo, rhi);
                }
                t = transpose_4x4_i32(t);
                inv_1d_4x4(&mut t, row_kind, row_r, &mut ovf);
                t = transpose_4x4_i32(t.map(|v| clamp_x4(v, clo, chi)));
                inv_1d_4x4(&mut t, col_kind, 16, &mut ovf);
                if _mm_testz_si128(ovf, ovf) != 0 {
                    let b = _mm_set1_epi32(8);
                    for (r, &v) in t.iter().enumerate() {
                        let out = _mm_srai_epi32::<4>(_mm_add_epi32(v, b));
                        // SAFETY: `res_out.len() >= 16`; `r * 4 + 4 <= 16`.
                        unsafe { _mm_storeu_si128(res_out.as_mut_ptr().add(r * 4).cast(), out) };
                    }
                    true
                } else {
                    false
                }
            }
            3 => {
                let z = _mm256_setzero_si256();
                let row_lim = (
                    _mm256_set1_epi32(-(1i32 << (row_r - 1))),
                    _mm256_set1_epi32((1i32 << (row_r - 1)) - 1),
                );
                let col_lim = (_mm256_set1_epi32(-32_768), _mm256_set1_epi32(32_767));
                let mut ovf = z;
                let mut t = [z; 8];
                for (r, slot) in t.iter_mut().enumerate() {
                    // SAFETY: `dequant.len() >= 64`; `r * 8 + 8 <= 64`.
                    let v = unsafe { _mm256_loadu_si256(dequant.as_ptr().add(r * 8).cast()) };
                    ovf = _mm256_or_si256(ovf, oor_x8(v, row_lim.0, row_lim.1));
                    *slot = clamp_x8(v, row_lim.0, row_lim.1);
                }
                t = transpose_8x8_i32(t);
                inv_1d_x8::<3, 8>(&mut t, row_kind, row_lim, &mut ovf);
                t = transpose_8x8_i32(t.map(|v| clamp_x8(round2_x8::<1>(v), col_lim.0, col_lim.1)));
                inv_1d_x8::<3, 8>(&mut t, col_kind, col_lim, &mut ovf);
                if _mm256_testz_si256(ovf, ovf) != 0 {
                    for (r, &v) in t.iter().enumerate() {
                        // SAFETY: `res_out.len() >= 64`; `r * 8 + 8 <= 64`.
                        unsafe {
                            _mm256_storeu_si256(
                                res_out.as_mut_ptr().add(r * 8).cast(),
                                round2_x8::<4>(v),
                            )
                        };
                    }
                    true
                } else {
                    false
                }
            }
            4 => inv_tx_large::<4, 16, 2>(dequant, res_out, col_kind, row_kind, row_r),
            _ => inv_tx_large::<5, 32, 2>(dequant, res_out, col_kind, row_kind, row_r),
        };
        if ok {
            true
        } else {
            scalar::av1_inv_tx_2d_checked(dequant, res_out, log2_n, col_kind, row_kind, bit_depth)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hmax_i32_x8(v: __m256i) -> i32 {
        let m4 = _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let m2 = _mm_max_epi32(m4, _mm_srli_si128::<8>(m4));
        let m1 = _mm_max_epi32(m2, _mm_srli_si128::<4>(m2));
        _mm_cvtsi128_si32(m1)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_u32_x8(v: __m256i) -> u64 {
        let z = _mm256_setzero_si256();
        let s = _mm256_add_epi64(_mm256_unpacklo_epi32(v, z), _mm256_unpackhi_epi32(v, z));
        hsum_u64_x4(s)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_u64_x4(v: __m256i) -> u64 {
        let s2 = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s1 = _mm_add_epi64(s2, _mm_srli_si128::<8>(s2));
        _mm_cvtsi128_si64(s1) as u64
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_quantize_block(
        coeff: &[i32],
        quant: &mut [i32],
        iscan: &[u16],
        p: &Av1QuantParams,
    ) -> usize {
        let count = coeff.len().min(quant.len()).min(iscan.len());
        if count == 0 || !av1_quant_valid(p) {
            return 0;
        }
        if count < 8 || p.ac_q > 65_535 || p.dc_q > 65_535 {
            return scalar::av1_quantize_block(coeff, quant, iscan, p);
        }
        let denom = p.dq_denom;
        let dq_hi = (1i32 << (7 + u32::from(p.bit_depth))) - 1;
        let max_prod = (dq_hi * denom).min(0x00FF_FFFF);
        let max_q_dc = (max_prod / p.dc_q).min(0x000F_FFFF);
        let max_q_ac = (max_prod / p.ac_q).min(0x000F_FFFF);
        let dc_bias = (p.dc_q * p.round_num_dc) >> 3;
        let ac_bias = (p.ac_q * p.round_num_ac) >> 3;

        let z = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let lim_lo = _mm256_set1_epi32(-(1 << 28));
        let lim_hi = _mm256_set1_epi32(1 << 28);
        let v_bias = _mm256_set1_epi32(ac_bias);
        let v_qm1 = _mm256_set1_epi32(p.ac_q - 1);
        let v_max_q = _mm256_set1_epi32(max_q_ac);
        let skip_lane0 = _mm256_setr_epi32(0, -1, -1, -1, -1, -1, -1, -1);
        let ac_u = p.ac_q as u32;
        let recip = av1_recip_div_u32(ac_u);
        let (v_mul, v_sh) = match recip {
            Some((mul, k)) => (_mm256_set1_epi32(mul as i32), _mm_cvtsi32_si128(k as i32)),
            None => (z, _mm_cvtsi32_si128(ac_u.trailing_zeros() as i32)),
        };
        let is_pow2 = recip.is_none();
        let mut max_eob = z;
        let mut i = 0usize;
        let cp = coeff.as_ptr();
        let qp = quant.as_mut_ptr();
        let ip = iscan.as_ptr();
        while i + 8 <= count {
            // SAFETY: `i + 8 <= count <= coeff.len()`.
            let c = unsafe { _mm256_loadu_si256(cp.add(i).cast()) };
            if _mm256_testz_si256(oor_x8(c, lim_lo, lim_hi), _mm256_set1_epi32(-1)) == 0 {
                return scalar::av1_quantize_block(coeff, quant, iscan, p);
            }
            let a = _mm256_abs_epi32(c);
            let ad = if denom == 2 {
                _mm256_slli_epi32::<1>(a)
            } else {
                a
            };
            let num = _mm256_add_epi32(ad, v_bias);
            let nz = _mm256_cmpgt_epi32(num, v_qm1);
            if _mm256_testz_si256(nz, nz) != 0 {
                // SAFETY: `i + 8 <= count <= quant.len()`.
                unsafe { _mm256_storeu_si256(qp.add(i).cast(), z) };
                i += 8;
                continue;
            }
            let q_raw = if is_pow2 {
                _mm256_srl_epi32(num, v_sh)
            } else {
                let ev = _mm256_srli_epi64::<32>(_mm256_mul_epu32(num, v_mul));
                let od = _mm256_mul_epu32(_mm256_srli_epi64::<32>(num), v_mul);
                let hi = _mm256_blend_epi32::<0xAA>(ev, od);
                _mm256_srl_epi32(hi, v_sh)
            };
            let q = _mm256_min_epi32(q_raw, v_max_q);
            let neg = _mm256_srai_epi32::<31>(c);
            let qs = _mm256_sub_epi32(_mm256_xor_si256(q, neg), neg);
            // SAFETY: `i + 8 <= count <= quant.len()`.
            unsafe { _mm256_storeu_si256(qp.add(i).cast(), qs) };
            let mut q_nz = _mm256_cmpgt_epi32(q, z);
            if i == 0 {
                q_nz = _mm256_and_si256(q_nz, skip_lane0);
            }
            // SAFETY: `i + 8 <= count <= iscan.len()`.
            let sc = unsafe { _mm256_cvtepu16_epi32(_mm_loadu_si128(ip.add(i).cast())) };
            max_eob = _mm256_max_epi32(max_eob, _mm256_and_si256(_mm256_add_epi32(sc, one), q_nz));
            i += 8;
        }
        let mut eob = hmax_i32_x8(max_eob) as usize;
        let c0 = coeff[0];
        let a0 = i64::from(c0.unsigned_abs()) * i64::from(denom);
        let q0 = ((a0 + i64::from(dc_bias)) / i64::from(p.dc_q)).min(i64::from(max_q_dc)) as i32;
        quant[0] = if c0 < 0 { -q0 } else { q0 };
        if q0 != 0 {
            eob = eob.max(usize::from(iscan[0]) + 1);
        }
        while i < count {
            let c = coeff[i];
            let a = i64::from(c.unsigned_abs()) * i64::from(denom);
            let q = ((a + i64::from(ac_bias)) / i64::from(p.ac_q)).min(i64::from(max_q_ac)) as i32;
            quant[i] = if c < 0 { -q } else { q };
            if q != 0 {
                eob = eob.max(usize::from(iscan[i]) + 1);
            }
            i += 1;
        }
        eob
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_sad_u16(src: &[u16], src_stride: usize, pred: &[u16], n: usize) -> u64 {
        if n == 0
            || !av1_rect_fits(src.len(), src_stride, n, n)
            || n.checked_mul(n).is_none_or(|c| pred.len() < c)
        {
            return 0;
        }
        if n > 256 {
            return scalar::av1_sad_u16(src, src_stride, pred, n);
        }
        let sp = src.as_ptr();
        let pp = pred.as_ptr();
        let z = _mm256_setzero_si256();
        let mut acc = z;
        if n == 4 {
            let z4 = _mm_setzero_si128();
            let mut a4 = z4;
            for r in 0..4 {
                // SAFETY: `av1_rect_fits` and `pred.len() >= 16` verified above.
                let (s, p) = unsafe {
                    (
                        _mm_loadl_epi64(sp.add(r * src_stride).cast()),
                        _mm_loadl_epi64(pp.add(r * 4).cast()),
                    )
                };
                let d = _mm_sub_epi16(_mm_max_epu16(s, p), _mm_min_epu16(s, p));
                a4 = _mm_add_epi32(a4, _mm_cvtepu16_epi32(d));
            }
            let s2 = _mm_add_epi32(a4, _mm_srli_si128::<8>(a4));
            let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
            return u64::from(_mm_cvtsi128_si32(s1) as u32);
        }
        if n == 8 {
            for r in 0..8 {
                // SAFETY: `av1_rect_fits` and `pred.len() >= 64` verified above.
                let (s, p) = unsafe {
                    (
                        _mm_loadu_si128(sp.add(r * src_stride).cast()),
                        _mm_loadu_si128(pp.add(r * 8).cast()),
                    )
                };
                let d = _mm_sub_epi16(_mm_max_epu16(s, p), _mm_min_epu16(s, p));
                acc = _mm256_add_epi32(acc, _mm256_cvtepu16_epi32(d));
            }
            return hsum_u32_x8(acc);
        }
        let mut tail = 0u64;
        for r in 0..n {
            let sr = r * src_stride;
            let pr = r * n;
            let mut c = 0usize;
            while c + 16 <= n {
                // SAFETY: `r < n`, `c + 16 <= n` within validated `src` and `pred`.
                let (s, p) = unsafe {
                    (
                        _mm256_loadu_si256(sp.add(sr + c).cast()),
                        _mm256_loadu_si256(pp.add(pr + c).cast()),
                    )
                };
                let d = _mm256_sub_epi16(_mm256_max_epu16(s, p), _mm256_min_epu16(s, p));
                acc = _mm256_add_epi32(acc, _mm256_unpacklo_epi16(d, z));
                acc = _mm256_add_epi32(acc, _mm256_unpackhi_epi16(d, z));
                c += 16;
            }
            while c < n {
                tail += u64::from(src[sr + c].abs_diff(pred[pr + c]));
                c += 1;
            }
        }
        hsum_u32_x8(acc) + tail
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_satd_u16(src: &[u16], src_stride: usize, pred: &[u16], n: usize) -> u64 {
        if n == 0
            || (n & 3) != 0
            || !av1_rect_fits(src.len(), src_stride, n, n)
            || n.checked_mul(n).is_none_or(|c| pred.len() < c)
        {
            return 0;
        }
        if n > 256 {
            return scalar::av1_satd_u16(src, src_stride, pred, n);
        }
        let sp = src.as_ptr();
        let pp = pred.as_ptr();
        let mut total = 0u64;
        let mut by = 0usize;
        while by < n {
            let mut acc = _mm256_setzero_si256();
            let mut bx = 0usize;
            while bx + 8 <= n {
                let mut d = [_mm256_setzero_si256(); 4];
                for (r, slot) in d.iter_mut().enumerate() {
                    // SAFETY: `by + r < n` and `bx + 8 <= n` within validated `src` and `pred`.
                    let (s, p) = unsafe {
                        (
                            _mm_loadu_si128(sp.add((by + r) * src_stride + bx).cast()),
                            _mm_loadu_si128(pp.add((by + r) * n + bx).cast()),
                        )
                    };
                    *slot = _mm256_sub_epi32(_mm256_cvtepu16_epi32(s), _mm256_cvtepu16_epi32(p));
                }
                let s0 = _mm256_add_epi32(d[0], d[1]);
                let s1 = _mm256_sub_epi32(d[0], d[1]);
                let s2 = _mm256_add_epi32(d[2], d[3]);
                let s3 = _mm256_sub_epi32(d[2], d[3]);
                let v0 = _mm256_add_epi32(s0, s2);
                let v1 = _mm256_sub_epi32(s0, s2);
                let v2 = _mm256_add_epi32(s1, s3);
                let v3 = _mm256_sub_epi32(s1, s3);
                let t0 = _mm256_unpacklo_epi32(v0, v1);
                let t1 = _mm256_unpackhi_epi32(v0, v1);
                let t2 = _mm256_unpacklo_epi32(v2, v3);
                let t3 = _mm256_unpackhi_epi32(v2, v3);
                let c0 = _mm256_unpacklo_epi64(t0, t2);
                let c1 = _mm256_unpackhi_epi64(t0, t2);
                let c2 = _mm256_unpacklo_epi64(t1, t3);
                let c3 = _mm256_unpackhi_epi64(t1, t3);
                let h0 = _mm256_add_epi32(c0, c1);
                let h1 = _mm256_sub_epi32(c0, c1);
                let h2 = _mm256_add_epi32(c2, c3);
                let h3 = _mm256_sub_epi32(c2, c3);
                let a0 = _mm256_add_epi32(
                    _mm256_abs_epi32(_mm256_add_epi32(h0, h2)),
                    _mm256_abs_epi32(_mm256_sub_epi32(h0, h2)),
                );
                let a1 = _mm256_add_epi32(
                    _mm256_abs_epi32(_mm256_add_epi32(h1, h3)),
                    _mm256_abs_epi32(_mm256_sub_epi32(h1, h3)),
                );
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(a0, a1));
                bx += 8;
            }
            if bx < n {
                let mut d = [_mm_setzero_si128(); 4];
                for (r, slot) in d.iter_mut().enumerate() {
                    // SAFETY: `n` is a multiple of 4, so `bx + 4 <= n` and `by + r < n`.
                    let (s, p) = unsafe {
                        (
                            _mm_loadl_epi64(sp.add((by + r) * src_stride + bx).cast()),
                            _mm_loadl_epi64(pp.add((by + r) * n + bx).cast()),
                        )
                    };
                    *slot = _mm_sub_epi32(_mm_cvtepu16_epi32(s), _mm_cvtepu16_epi32(p));
                }
                let s0 = _mm_add_epi32(d[0], d[1]);
                let s1 = _mm_sub_epi32(d[0], d[1]);
                let s2 = _mm_add_epi32(d[2], d[3]);
                let s3 = _mm_sub_epi32(d[2], d[3]);
                let c = transpose_4x4_i32([
                    _mm_add_epi32(s0, s2),
                    _mm_sub_epi32(s0, s2),
                    _mm_add_epi32(s1, s3),
                    _mm_sub_epi32(s1, s3),
                ]);
                let h0 = _mm_add_epi32(c[0], c[1]);
                let h1 = _mm_sub_epi32(c[0], c[1]);
                let h2 = _mm_add_epi32(c[2], c[3]);
                let h3 = _mm_sub_epi32(c[2], c[3]);
                let sum = _mm_add_epi32(
                    _mm_add_epi32(
                        _mm_abs_epi32(_mm_add_epi32(h0, h2)),
                        _mm_abs_epi32(_mm_sub_epi32(h0, h2)),
                    ),
                    _mm_add_epi32(
                        _mm_abs_epi32(_mm_add_epi32(h1, h3)),
                        _mm_abs_epi32(_mm_sub_epi32(h1, h3)),
                    ),
                );
                acc = _mm256_add_epi32(acc, _mm256_zextsi128_si256(sum));
            }
            total += hsum_u32_x8(acc);
            by += 4;
        }
        (total + 1) >> 1
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_sse_i32(a: &[i32], b: &[i32]) -> u64 {
        let n = a.len().min(b.len());
        let (ac, ar) = a[..n].as_chunks::<8>();
        let (bc, br) = b[..n].as_chunks::<8>();
        let mut acc = _mm256_setzero_si256();
        for (x8, y8) in ac.iter().zip(bc.iter()) {
            // SAFETY: `x8` and `y8` are 8-element `i32` arrays (32 bytes each).
            let (x, y) = unsafe {
                (
                    _mm256_loadu_si256(x8.as_ptr().cast()),
                    _mm256_loadu_si256(y8.as_ptr().cast()),
                )
            };
            let d = _mm256_sub_epi32(_mm256_max_epi32(x, y), _mm256_min_epi32(x, y));
            let dh = _mm256_srli_epi64::<32>(d);
            acc = _mm256_add_epi64(acc, _mm256_mul_epu32(d, d));
            acc = _mm256_add_epi64(acc, _mm256_mul_epu32(dh, dh));
        }
        hsum_u64_x4(acc).wrapping_add(scalar::av1_sse_i32(ar, br))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp_round_u8x8(v: __m256) -> __m128i {
        // `_mm256_max_ps(NaN, 0.0)` returns `0.0`, matching `NaN.clamp(0.0, 255.0) as u8 == 0`.
        let c = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(255.0));
        let ti = _mm256_cvttps_epi32(c);
        let frac = _mm256_sub_ps(c, _mm256_cvtepi32_ps(ti));
        let ge = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(frac, _mm256_set1_ps(0.5)));
        let ri = _mm256_sub_epi32(ti, ge);
        let p16 = _mm_packus_epi32(
            _mm256_castsi256_si128(ri),
            _mm256_extracti128_si256::<1>(ri),
        );
        _mm_packus_epi16(p16, p16)
    }

    /// Load 8 RGB8 pixels (24 bytes) starting at `ptr` into `(r, g, b)` `i32` lanes.
    ///
    /// # Safety
    /// At least 24 bytes starting at `ptr` must be valid for reads.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_rgb8_x8(ptr: *const u8) -> (__m256i, __m256i, __m256i) {
        // SAFETY: caller guarantees 24 readable bytes; `0..16` and `8..24` stay in bounds.
        let (lo, hi_raw) = unsafe {
            (
                _mm_loadu_si128(ptr.cast()),
                _mm_loadu_si128(ptr.add(8).cast()),
            )
        };
        let hi = _mm_srli_si128::<4>(hi_raw);
        let m_r = _mm_setr_epi8(0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1);
        let m_g = _mm_setr_epi8(1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1);
        let m_b = _mm_setr_epi8(2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1);
        (
            _mm256_set_m128i(_mm_shuffle_epi8(hi, m_r), _mm_shuffle_epi8(lo, m_r)),
            _mm256_set_m128i(_mm_shuffle_epi8(hi, m_g), _mm_shuffle_epi8(lo, m_g)),
            _mm256_set_m128i(_mm_shuffle_epi8(hi, m_b), _mm_shuffle_epi8(lo, m_b)),
        )
    }

    /// Load 8 RGBA8 pixels (32 bytes) starting at `ptr` into `(r, g, b, a)` `i32` lanes.
    ///
    /// # Safety
    /// At least 32 bytes starting at `ptr` must be valid for reads.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_rgba8_x8(ptr: *const u8) -> (__m256i, __m256i, __m256i, __m256i) {
        // SAFETY: caller guarantees 32 readable bytes.
        let v = unsafe { _mm256_loadu_si256(ptr.cast()) };
        let ff = _mm256_set1_epi32(0xFF);
        (
            _mm256_and_si256(v, ff),
            _mm256_and_si256(_mm256_srli_epi32::<8>(v), ff),
            _mm256_and_si256(_mm256_srli_epi32::<16>(v), ff),
            _mm256_srli_epi32::<24>(v),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn eval_y_ps(r: __m256, g: __m256, b: __m256, kr: __m256, kg: __m256, kb: __m256) -> __m256 {
        _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(kr, r), _mm256_mul_ps(kg, g)),
            _mm256_mul_ps(kb, b),
        )
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_rgb8_to_yuv444_row(
        src: &[u8],
        y: &mut [u8],
        u: &mut [u8],
        v: &mut [u8],
        p: &Av1RgbToYuvParams,
    ) {
        let ch = usize::from(p.channels);
        if ch != 3 && ch != 4 {
            return;
        }
        let n = (src.len() / ch).min(y.len()).min(u.len()).min(v.len());
        let kr = _mm256_set1_ps(p.kr);
        let kg = _mm256_set1_ps(p.kg);
        let kb = _mm256_set1_ps(p.kb);
        let cbd = _mm256_set1_ps(p.cb_denom);
        let crd = _mm256_set1_ps(p.cr_denom);
        let mid = _mm256_set1_ps(p.c_mid);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `(i + 8) * ch <= src.len()`.
            let (ri, gi, bi) = unsafe {
                let ptr = src.as_ptr().add(i * ch);
                if ch == 3 {
                    load_rgb8_x8(ptr)
                } else {
                    let (r, g, b, _) = load_rgba8_x8(ptr);
                    (r, g, b)
                }
            };
            let rf = _mm256_cvtepi32_ps(ri);
            let gf = _mm256_cvtepi32_ps(gi);
            let bf = _mm256_cvtepi32_ps(bi);
            let yf = eval_y_ps(rf, gf, bf, kr, kg, kb);
            let cb = _mm256_add_ps(_mm256_div_ps(_mm256_sub_ps(bf, yf), cbd), mid);
            let cr = _mm256_add_ps(_mm256_div_ps(_mm256_sub_ps(rf, yf), crd), mid);
            // SAFETY: `i + 8 <= n <= min(y.len(), u.len(), v.len())`.
            unsafe {
                _mm_storel_epi64(y.as_mut_ptr().add(i).cast(), clamp_round_u8x8(yf));
                _mm_storel_epi64(u.as_mut_ptr().add(i).cast(), clamp_round_u8x8(cb));
                _mm_storel_epi64(v.as_mut_ptr().add(i).cast(), clamp_round_u8x8(cr));
            }
            i += 8;
        }
        if i < n {
            scalar::av1_rgb8_to_yuv444_row(
                &src[i * ch..n * ch],
                &mut y[i..n],
                &mut u[i..n],
                &mut v[i..n],
                p,
            );
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn pair_sum_x16(lo: __m256i, hi: __m256i) -> __m256i {
        _mm256_permute4x64_epi64::<0xD8>(_mm256_hadd_epi32(lo, hi))
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn av1_rgb8_to_yuv420_pair(
        row0: &[u8],
        row1: &[u8],
        y0: &mut [u8],
        y1: &mut [u8],
        u: &mut [u8],
        v: &mut [u8],
        p: &Av1RgbToYuvParams,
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
        let kr = _mm256_set1_ps(p.kr);
        let kg = _mm256_set1_ps(p.kg);
        let kb = _mm256_set1_ps(p.kb);
        let cbd = _mm256_set1_ps(p.cb_denom);
        let crd = _mm256_set1_ps(p.cr_denom);
        let mid = _mm256_set1_ps(p.c_mid);
        let qtr = _mm256_set1_ps(0.25);
        let z = _mm256_setzero_si256();
        let weight_alpha = ch == 4 && p.weight_alpha;
        let mut x = 0usize;
        while x + 16 <= w {
            let mut has_zero_a = false;
            // SAFETY: `(x + 16) * ch <= min(row0.len(), row1.len())`.
            let (r0l, g0l, b0l, r0h, g0h, b0h, r1l, g1l, b1l, r1h, g1h, b1h) = unsafe {
                let p0 = row0.as_ptr().add(x * ch);
                let p1 = row1.as_ptr().add(x * ch);
                if ch == 3 {
                    let (a, b, c) = load_rgb8_x8(p0);
                    let (d, e, f) = load_rgb8_x8(p0.add(24));
                    let (g, h, i) = load_rgb8_x8(p1);
                    let (j, k, l) = load_rgb8_x8(p1.add(24));
                    (a, b, c, d, e, f, g, h, i, j, k, l)
                } else {
                    let (a, b, c, a0) = load_rgba8_x8(p0);
                    let (d, e, f, a1) = load_rgba8_x8(p0.add(32));
                    let (g, h, i, a2) = load_rgba8_x8(p1);
                    let (j, k, l, a3) = load_rgba8_x8(p1.add(32));
                    if weight_alpha {
                        let min_a =
                            _mm256_min_epi32(_mm256_min_epi32(a0, a1), _mm256_min_epi32(a2, a3));
                        let za = _mm256_cmpeq_epi32(min_a, z);
                        has_zero_a = _mm256_testz_si256(za, za) == 0;
                    }
                    (a, b, c, d, e, f, g, h, i, j, k, l)
                }
            };
            let cx = x >> 1;
            if has_zero_a {
                scalar::av1_rgb8_to_yuv420_pair(
                    &row0[x * 4..(x + 16) * 4],
                    &row1[x * 4..(x + 16) * 4],
                    &mut y0[x..x + 16],
                    &mut y1[x..x + 16],
                    &mut u[cx..cx + 8],
                    &mut v[cx..cx + 8],
                    p,
                );
                x += 16;
                continue;
            }
            let y0l = clamp_round_u8x8(eval_y_ps(
                _mm256_cvtepi32_ps(r0l),
                _mm256_cvtepi32_ps(g0l),
                _mm256_cvtepi32_ps(b0l),
                kr,
                kg,
                kb,
            ));
            let y0h = clamp_round_u8x8(eval_y_ps(
                _mm256_cvtepi32_ps(r0h),
                _mm256_cvtepi32_ps(g0h),
                _mm256_cvtepi32_ps(b0h),
                kr,
                kg,
                kb,
            ));
            let y1l = clamp_round_u8x8(eval_y_ps(
                _mm256_cvtepi32_ps(r1l),
                _mm256_cvtepi32_ps(g1l),
                _mm256_cvtepi32_ps(b1l),
                kr,
                kg,
                kb,
            ));
            let y1h = clamp_round_u8x8(eval_y_ps(
                _mm256_cvtepi32_ps(r1h),
                _mm256_cvtepi32_ps(g1h),
                _mm256_cvtepi32_ps(b1h),
                kr,
                kg,
                kb,
            ));
            let sr = pair_sum_x16(_mm256_add_epi32(r0l, r1l), _mm256_add_epi32(r0h, r1h));
            let sg = pair_sum_x16(_mm256_add_epi32(g0l, g1l), _mm256_add_epi32(g0h, g1h));
            let sb = pair_sum_x16(_mm256_add_epi32(b0l, b1l), _mm256_add_epi32(b0h, b1h));
            let rf = _mm256_mul_ps(_mm256_cvtepi32_ps(sr), qtr);
            let gf = _mm256_mul_ps(_mm256_cvtepi32_ps(sg), qtr);
            let bf = _mm256_mul_ps(_mm256_cvtepi32_ps(sb), qtr);
            let yf = eval_y_ps(rf, gf, bf, kr, kg, kb);
            let cb = _mm256_add_ps(_mm256_div_ps(_mm256_sub_ps(bf, yf), cbd), mid);
            let cr = _mm256_add_ps(_mm256_div_ps(_mm256_sub_ps(rf, yf), crd), mid);
            // SAFETY: `x + 16 <= w <= min(y0.len(), y1.len())` and `cx + 8 <= min(u.len(), v.len())`.
            unsafe {
                _mm_storel_epi64(y0.as_mut_ptr().add(x).cast(), y0l);
                _mm_storel_epi64(y0.as_mut_ptr().add(x + 8).cast(), y0h);
                _mm_storel_epi64(y1.as_mut_ptr().add(x).cast(), y1l);
                _mm_storel_epi64(y1.as_mut_ptr().add(x + 8).cast(), y1h);
                _mm_storel_epi64(u.as_mut_ptr().add(cx).cast(), clamp_round_u8x8(cb));
                _mm_storel_epi64(v.as_mut_ptr().add(cx).cast(), clamp_round_u8x8(cr));
            }
            x += 16;
        }
        if x < w {
            let cx = x >> 1;
            let uv_w = w.div_ceil(2);
            scalar::av1_rgb8_to_yuv420_pair(
                &row0[x * ch..w * ch],
                &row1[x * ch..w * ch],
                &mut y0[x..w],
                &mut y1[x..w],
                &mut u[cx..uv_w],
                &mut v[cx..uv_w],
                p,
            );
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn div255_round_x8(x: __m256i) -> __m256i {
        let t = _mm256_add_epi32(x, _mm256_set1_epi32(127));
        _mm256_srli_epi32::<8>(_mm256_add_epi32(
            _mm256_add_epi32(t, _mm256_set1_epi32(1)),
            _mm256_srli_epi32::<8>(t),
        ))
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn rgba_blend_over_u8(dst: &mut [[u8; 4]], src: &[[u8; 4]]) {
        let n = dst.len().min(src.len());
        let (dc, dr) = dst[..n].as_chunks_mut::<8>();
        let (sc, sr) = src[..n].as_chunks::<8>();
        let z = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let c255 = _mm256_set1_epi32(255);
        for (d8, s8) in dc.iter_mut().zip(sc.iter()) {
            // SAFETY: `s8` is 8 x `[u8; 4]` = 32 bytes; unaligned load.
            let sv = unsafe { _mm256_loadu_si256(s8.as_ptr().cast()) };
            let sa = _mm256_srli_epi32::<24>(sv);
            if _mm256_testz_si256(sa, sa) != 0 {
                continue;
            }
            let sa_op = _mm256_cmpeq_epi32(sa, c255);
            if _mm256_movemask_epi8(sa_op) == -1 {
                // SAFETY: `d8` is 32 writable bytes; unaligned store.
                unsafe { _mm256_storeu_si256(d8.as_mut_ptr().cast(), sv) };
                continue;
            }
            // SAFETY: `d8` is 32 readable bytes; unaligned load.
            let dv = unsafe { _mm256_loadu_si256(d8.as_ptr().cast()) };
            let sa_z = _mm256_cmpeq_epi32(sa, z);
            let da = _mm256_srli_epi32::<24>(dv);
            let da_z = _mm256_cmpeq_epi32(da, z);
            let copy_src = _mm256_or_si256(sa_op, da_z);
            let trivial = _mm256_or_si256(sa_z, copy_src);
            if _mm256_movemask_epi8(trivial) == -1 {
                let out = _mm256_blendv_epi8(sv, dv, sa_z);
                // SAFETY: `d8` is 32 writable bytes; unaligned store.
                unsafe { _mm256_storeu_si256(d8.as_mut_ptr().cast(), out) };
                continue;
            }
            let inv_sa = _mm256_sub_epi32(c255, sa);
            let sr_c = _mm256_and_si256(sv, c255);
            let sg_c = _mm256_and_si256(_mm256_srli_epi32::<8>(sv), c255);
            let sb_c = _mm256_and_si256(_mm256_srli_epi32::<16>(sv), c255);
            let dr_c = _mm256_and_si256(dv, c255);
            let dg_c = _mm256_and_si256(_mm256_srli_epi32::<8>(dv), c255);
            let db_c = _mm256_and_si256(_mm256_srli_epi32::<16>(dv), c255);
            let da_op = _mm256_cmpeq_epi32(da, c255);
            let blended = if _mm256_movemask_epi8(da_op) == -1 {
                let or_c = div255_round_x8(_mm256_add_epi32(
                    _mm256_mullo_epi32(sr_c, sa),
                    _mm256_mullo_epi32(dr_c, inv_sa),
                ));
                let og_c = div255_round_x8(_mm256_add_epi32(
                    _mm256_mullo_epi32(sg_c, sa),
                    _mm256_mullo_epi32(dg_c, inv_sa),
                ));
                let ob_c = div255_round_x8(_mm256_add_epi32(
                    _mm256_mullo_epi32(sb_c, sa),
                    _mm256_mullo_epi32(db_c, inv_sa),
                ));
                _mm256_or_si256(
                    _mm256_or_si256(or_c, _mm256_slli_epi32::<8>(og_c)),
                    _mm256_or_si256(_mm256_slli_epi32::<16>(ob_c), _mm256_slli_epi32::<24>(c255)),
                )
            } else {
                // `num <= 16_613_887 < 2^24` and `den <= 65_025 < 131_072 = 1 / (0.5 ulp(255))`,
                // so exact IEEE-754 `f32` division + truncation equals integer `num / den`.
                let sa_255 = _mm256_mullo_epi32(sa, c255);
                let da_inv = _mm256_mullo_epi32(da, inv_sa);
                let out_a_255 = _mm256_add_epi32(sa_255, da_inv);
                let half = _mm256_srli_epi32::<1>(out_a_255);
                let den_f = _mm256_cvtepi32_ps(_mm256_max_epi32(out_a_255, one));
                let ch_div = |sc_v: __m256i, dc_v: __m256i| {
                    let num = _mm256_add_epi32(
                        _mm256_add_epi32(
                            _mm256_mullo_epi32(sc_v, sa_255),
                            _mm256_mullo_epi32(dc_v, da_inv),
                        ),
                        half,
                    );
                    _mm256_cvttps_epi32(_mm256_div_ps(_mm256_cvtepi32_ps(num), den_f))
                };
                let or_c = ch_div(sr_c, dr_c);
                let og_c = ch_div(sg_c, dg_c);
                let ob_c = ch_div(sb_c, db_c);
                let oa_c = div255_round_x8(out_a_255);
                let packed = _mm256_or_si256(
                    _mm256_or_si256(or_c, _mm256_slli_epi32::<8>(og_c)),
                    _mm256_or_si256(_mm256_slli_epi32::<16>(ob_c), _mm256_slli_epi32::<24>(oa_c)),
                );
                _mm256_blendv_epi8(packed, sv, copy_src)
            };
            let out = _mm256_blendv_epi8(blended, dv, sa_z);
            // SAFETY: `d8` is 32 writable bytes; unaligned store.
            unsafe { _mm256_storeu_si256(d8.as_mut_ptr().cast(), out) };
        }
        if !dr.is_empty() {
            scalar::rgba_blend_over_u8(dr, sr);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn rgba_diff_bounds_u8(a: &[[u8; 4]], b: &[[u8; 4]]) -> Option<(usize, usize)> {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut i = 0usize;
        let mut first = None;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`, so 32 bytes from `ap.add(i)` and `bp.add(i)` are readable.
            let (va, vb) = unsafe {
                (
                    _mm256_loadu_si256(ap.add(i).cast()),
                    _mm256_loadu_si256(bp.add(i).cast()),
                )
            };
            let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(va, vb))) as u32;
            let neq = (!eq) & 0xFF;
            if neq != 0 {
                first = Some(i + neq.trailing_zeros() as usize);
                break;
            }
            i += 8;
        }
        let first = match first {
            Some(f) => f,
            None => (i..n).find(|&k| a[k] != b[k])?,
        };
        let mut end = n;
        while end >= first + 8 {
            let base = end - 8;
            // SAFETY: `base + 8 == end <= n`, so 32 bytes are readable.
            let (va, vb) = unsafe {
                (
                    _mm256_loadu_si256(ap.add(base).cast()),
                    _mm256_loadu_si256(bp.add(base).cast()),
                )
            };
            let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(va, vb))) as u32;
            let neq = (!eq) & 0xFF;
            if neq != 0 {
                return Some((first, base + (32 - neq.leading_zeros() as usize)));
            }
            end = base;
        }
        let last = (first..end).rfind(|&k| a[k] != b[k]).unwrap_or(first);
        Some((first, last + 1))
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn rgba_to_rgb_copy(src: &[[u8; 4]], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 3);
        let shuf = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, 0, 1, 2, 4, 5, 6, 8, 9, 10, 12,
            13, 14, -1, -1, -1, -1,
        );
        let perm = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 7, 7);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`, so 32 src bytes and 24 dst bytes are in bounds.
            unsafe {
                let v = _mm256_loadu_si256(sp.add(i).cast());
                let p = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v, shuf), perm);
                let out = dp.add(i * 3);
                _mm_storeu_si128(out.cast(), _mm256_castsi256_si128(p));
                _mm_storel_epi64(out.add(16).cast(), _mm256_extracti128_si256::<1>(p));
            }
            i += 8;
        }
        if i < n {
            scalar::rgba_to_rgb_copy(&src[i..n], &mut dst[i * 3..n * 3]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn gif_composite_indexed_row(
        dst: &mut [[u8; 4]],
        indices: &[u8],
        lut: &[[u8; 4]; 256],
        transparent: Option<u8>,
    ) {
        let n = dst.len().min(indices.len());
        let skip = transparent.filter(|&t| lut[usize::from(t)][3] == 0);
        let z = _mm256_setzero_si256();
        let a_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);
        let lut_aligned = (lut.as_ptr() as usize) & 3 == 0;
        let dp = dst.as_mut_ptr();
        let ip = indices.as_ptr();
        let mut i = 0usize;
        if let Some(t) = skip {
            let vt32 = _mm256_set1_epi8(t as i8);
            let vt8 = _mm_set1_epi8(t as i8);
            while i + 8 <= n {
                if i + 32 <= n {
                    // SAFETY: `i + 32 <= n <= indices.len()`.
                    let idx32 = unsafe { _mm256_loadu_si256(ip.add(i).cast()) };
                    if _mm256_movemask_epi8(_mm256_cmpeq_epi8(idx32, vt32)) == -1 {
                        i += 32;
                        continue;
                    }
                }
                // SAFETY: `i + 8 <= n <= indices.len()`.
                let idx8 = unsafe { _mm_loadl_epi64(ip.add(i).cast()) };
                if (_mm_movemask_epi8(_mm_cmpeq_epi8(idx8, vt8)) & 0xFF) == 0xFF {
                    i += 8;
                    continue;
                }
                let px = gather_lut_x8(indices, i, idx8, lut, lut_aligned);
                let is_zero_a = _mm256_cmpeq_epi32(_mm256_and_si256(px, a_mask), z);
                let mask = _mm256_movemask_epi8(is_zero_a);
                if mask == 0 {
                    // SAFETY: `i + 8 <= n <= dst.len()`.
                    unsafe { _mm256_storeu_si256(dp.add(i).cast(), px) };
                } else if mask != -1 {
                    // SAFETY: `i + 8 <= n <= dst.len()`.
                    unsafe {
                        let cur = _mm256_loadu_si256(dp.add(i).cast());
                        _mm256_storeu_si256(
                            dp.add(i).cast(),
                            _mm256_blendv_epi8(px, cur, is_zero_a),
                        );
                    }
                }
                i += 8;
            }
        } else {
            while i + 8 <= n {
                // SAFETY: `i + 8 <= n <= indices.len()`.
                let idx8 = unsafe { _mm_loadl_epi64(ip.add(i).cast()) };
                let px = gather_lut_x8(indices, i, idx8, lut, lut_aligned);
                let is_zero_a = _mm256_cmpeq_epi32(_mm256_and_si256(px, a_mask), z);
                let mask = _mm256_movemask_epi8(is_zero_a);
                if mask == 0 {
                    // SAFETY: `i + 8 <= n <= dst.len()`.
                    unsafe { _mm256_storeu_si256(dp.add(i).cast(), px) };
                } else if mask != -1 {
                    // SAFETY: `i + 8 <= n <= dst.len()`.
                    unsafe {
                        let cur = _mm256_loadu_si256(dp.add(i).cast());
                        _mm256_storeu_si256(
                            dp.add(i).cast(),
                            _mm256_blendv_epi8(px, cur, is_zero_a),
                        );
                    }
                }
                i += 8;
            }
        }
        if i < n {
            scalar::gif_composite_indexed_row(&mut dst[i..n], &indices[i..n], lut, skip);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn gather_lut_x8(
        indices: &[u8],
        i: usize,
        idx8: __m128i,
        lut: &[[u8; 4]; 256],
        lut_aligned: bool,
    ) -> __m256i {
        if lut_aligned {
            let vi = _mm256_cvtepu8_epi32(idx8);
            // SAFETY: `lut` has 256 4-byte entries, is 4-byte aligned, and every lane of `vi` is in `0..=255`.
            unsafe { _mm256_i32gather_epi32::<4>(lut.as_ptr().cast::<i32>(), vi) }
        } else {
            let s = &indices[i..i + 8];
            _mm256_setr_epi32(
                i32::from_ne_bytes(lut[usize::from(s[0])]),
                i32::from_ne_bytes(lut[usize::from(s[1])]),
                i32::from_ne_bytes(lut[usize::from(s[2])]),
                i32::from_ne_bytes(lut[usize::from(s[3])]),
                i32::from_ne_bytes(lut[usize::from(s[4])]),
                i32::from_ne_bytes(lut[usize::from(s[5])]),
                i32::from_ne_bytes(lut[usize::from(s[6])]),
                i32::from_ne_bytes(lut[usize::from(s[7])]),
            )
        }
    }
}

/// Strictly FMA-free 8-wide AVX2 kernels for fused pointwise color grading and
/// 3D tetrahedral LUT evaluation (0-ULP bit-exact with [`crate::scalar`]).
pub(crate) mod grade_kernels {
    use core::arch::x86_64::*;
    use core::f32::consts::{FRAC_PI_2, PI};

    use crate::scalar::{
        self, GRADE_ATAN_OCT_POLY, GRADE_CBRT_MAGIC, GRADE_CBRT_SMALL, GRADE_COS_POLY,
        GRADE_EXP2_POLY, GRADE_HUE_NEUTRAL_EPS, GRADE_INV_THREE, GRADE_LOG2_BIAS_BITS,
        GRADE_LOG2_POLY, GRADE_LUMA_B, GRADE_LUMA_G, GRADE_LUMA_R, GRADE_MAX_SIMD_CURVE_LEN,
        GRADE_SIN_POLY, GRADE_SQRT_HALF_BITS, GRADE_TWO_POW_24, GRADE_TWO_POW_120,
        GRADE_TWO_POW_NEG_40, INV_SRGB_SLOPE, L2S_POLY, LINEAR_TO_SRGB_KNEE, S2L_POLY, SRGB_OFFSET,
        SRGB_SLOPE, SRGB_TO_LINEAR_KNEE,
    };
    use crate::{SimdCubeLut3D, SimdGradeParams, SimdHueBands, SimdZoneGrade};

    #[inline]
    #[target_feature(enable = "avx2")]
    fn sanitize_finite_x8(v: __m256) -> __m256 {
        let bits = _mm256_castps_si256(v);
        let abs_b = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff_ffff));
        let nonfin = _mm256_cmpgt_epi32(abs_b, _mm256_set1_epi32(0x7f7f_ffff));
        _mm256_castsi256_ps(_mm256_andnot_si256(nonfin, bits))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp_finite_x8(v: __m256) -> __m256 {
        let bits = _mm256_castps_si256(v);
        let max_b = _mm256_set1_epi32(0x7f7f_ffff);
        let abs_b = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff_ffff));
        let nonfin = _mm256_cmpgt_epi32(abs_b, max_b);
        let is_inf = _mm256_cmpeq_epi32(abs_b, _mm256_set1_epi32(0x7f80_0000));
        let sign = _mm256_and_si256(bits, _mm256_set1_epi32(i32::MIN));
        let sat = _mm256_and_si256(is_inf, _mm256_or_si256(sign, max_b));
        _mm256_blendv_ps(v, _mm256_castsi256_ps(sat), _mm256_castsi256_ps(nonfin))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn max0_pos_x8(v: __m256) -> __m256 {
        let gt0 = _mm256_cmp_ps::<_CMP_GT_OQ>(v, _mm256_setzero_ps());
        _mm256_and_ps(v, gt0)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp01_pos_x8(v: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let gt0 = _mm256_cmp_ps::<_CMP_GT_OQ>(v, _mm256_setzero_ps());
        let lt1 = _mm256_cmp_ps::<_CMP_LT_OQ>(v, one);
        let hi = _mm256_blendv_ps(one, v, lt1);
        _mm256_and_ps(hi, gt0)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn smoothstep01_x8(t: __m256) -> __m256 {
        let u = clamp01_pos_x8(t);
        let u2 = _mm256_mul_ps(u, u);
        let k = _mm256_sub_ps(_mm256_set1_ps(3.0), _mm256_mul_ps(_mm256_set1_ps(2.0), u));
        _mm256_mul_ps(u2, k)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn mul_add_sep(a: __m256, b: __m256, c: __m256) -> __m256 {
        _mm256_add_ps(_mm256_mul_ps(a, b), c)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn horner4_x8(x: __m256, c: &[f32; 4]) -> __m256 {
        let mut acc = _mm256_set1_ps(c[3]);
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[2]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[1]));
        mul_add_sep(acc, x, _mm256_set1_ps(c[0]))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn horner5_x8(x: __m256, c: &[f32; 5]) -> __m256 {
        let mut acc = _mm256_set1_ps(c[4]);
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[3]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[2]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[1]));
        mul_add_sep(acc, x, _mm256_set1_ps(c[0]))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn horner7_x8(x: __m256, c: &[f32; 7]) -> __m256 {
        let mut acc = _mm256_set1_ps(c[6]);
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[5]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[4]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[3]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[2]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[1]));
        mul_add_sep(acc, x, _mm256_set1_ps(c[0]))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn horner8_x8(x: __m256, c: &[f32; 8]) -> __m256 {
        let mut acc = _mm256_set1_ps(c[7]);
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[6]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[5]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[4]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[3]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[2]));
        acc = mul_add_sep(acc, x, _mm256_set1_ps(c[1]));
        mul_add_sep(acc, x, _mm256_set1_ps(c[0]))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose_4x4_dual(v0: __m256, v1: __m256, v2: __m256, v3: __m256) -> [__m256; 4] {
        let t0 = _mm256_unpacklo_ps(v0, v1);
        let t1 = _mm256_unpackhi_ps(v0, v1);
        let t2 = _mm256_unpacklo_ps(v2, v3);
        let t3 = _mm256_unpackhi_ps(v2, v3);
        [
            _mm256_shuffle_ps::<0x44>(t0, t2),
            _mm256_shuffle_ps::<0xEE>(t0, t2),
            _mm256_shuffle_ps::<0x44>(t1, t3),
            _mm256_shuffle_ps::<0xEE>(t1, t3),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_rgba_soa_x8(chunk: &[[f32; 4]; 8]) -> [__m256; 4] {
        let p = chunk.as_ptr().cast::<f32>();
        // SAFETY: `chunk` holds 8 contiguous `[f32; 4]` pixels (32 readable `f32`s).
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_set_m128(_mm_loadu_ps(p.add(16)), _mm_loadu_ps(p)),
                _mm256_set_m128(_mm_loadu_ps(p.add(20)), _mm_loadu_ps(p.add(4))),
                _mm256_set_m128(_mm_loadu_ps(p.add(24)), _mm_loadu_ps(p.add(8))),
                _mm256_set_m128(_mm_loadu_ps(p.add(28)), _mm_loadu_ps(p.add(12))),
            )
        };
        transpose_4x4_dual(v0, v1, v2, v3)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_rgba_soa_x8(chunk: &mut [[f32; 4]; 8], r: __m256, g: __m256, b: __m256, a: __m256) {
        let [p04, p15, p26, p37] = transpose_4x4_dual(r, g, b, a);
        let p01 = _mm256_permute2f128_ps::<0x20>(p04, p15);
        let p23 = _mm256_permute2f128_ps::<0x20>(p26, p37);
        let p45 = _mm256_permute2f128_ps::<0x31>(p04, p15);
        let p67 = _mm256_permute2f128_ps::<0x31>(p26, p37);
        let p = chunk.as_mut_ptr().cast::<f32>();
        // SAFETY: `chunk` holds 8 contiguous `[f32; 4]` pixels (32 writable `f32`s).
        unsafe {
            _mm256_storeu_ps(p, p01);
            _mm256_storeu_ps(p.add(8), p23);
            _mm256_storeu_ps(p.add(16), p45);
            _mm256_storeu_ps(p.add(24), p67);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn linear_to_srgb_unit_x8(v: __m256) -> __m256 {
        let pos = max0_pos_x8(v);
        let lin = _mm256_mul_ps(pos, _mm256_set1_ps(SRGB_SLOPE));
        let t = _mm256_sqrt_ps(_mm256_sqrt_ps(pos));
        let curve = _mm256_min_ps(horner8_x8(t, &L2S_POLY), _mm256_set1_ps(1.0));
        let is_lin = _mm256_cmp_ps::<_CMP_LE_OQ>(pos, _mm256_set1_ps(LINEAR_TO_SRGB_KNEE));
        _mm256_blendv_ps(curve, lin, is_lin)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn srgb_to_linear_unit_x8(v: __m256) -> __m256 {
        let pos = max0_pos_x8(v);
        let lin = _mm256_mul_ps(pos, _mm256_set1_ps(INV_SRGB_SLOPE));
        let u = _mm256_add_ps(pos, _mm256_set1_ps(SRGB_OFFSET));
        let t = _mm256_sqrt_ps(u);
        let curve = _mm256_min_ps(
            _mm256_mul_ps(_mm256_mul_ps(u, u), horner8_x8(t, &S2L_POLY)),
            _mm256_set1_ps(1.0),
        );
        let is_lin = _mm256_cmp_ps::<_CMP_LE_OQ>(pos, _mm256_set1_ps(SRGB_TO_LINEAR_KNEE));
        _mm256_blendv_ps(curve, lin, is_lin)
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn linear_to_srgb_slow_x8(v: __m256) -> __m256 {
        let mut arr = [0.0f32; 8];
        // SAFETY: `arr` has 8 writable `f32`s.
        unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), v) };
        for x in &mut arr {
            *x = scalar::grade_linear_to_srgb(*x);
        }
        // SAFETY: `arr` has 8 readable `f32`s.
        unsafe { _mm256_loadu_ps(arr.as_ptr()) }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn srgb_to_linear_clamped_slow_x8(v: __m256) -> __m256 {
        let mut arr = [0.0f32; 8];
        // SAFETY: `arr` has 8 writable `f32`s.
        unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), v) };
        for x in &mut arr {
            *x = scalar::grade_clamp_finite(scalar::grade_srgb_to_linear(*x));
        }
        // SAFETY: `arr` has 8 readable `f32`s.
        unsafe { _mm256_loadu_ps(arr.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn linear_to_srgb_x8(v: __m256) -> __m256 {
        if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, _mm256_set1_ps(1.0))) != 0 {
            return linear_to_srgb_slow_x8(v);
        }
        linear_to_srgb_unit_x8(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn srgb_to_linear_clamped_x8(v: __m256, lane_mask: i32) -> __m256 {
        if (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, _mm256_set1_ps(1.0))) & lane_mask)
            != 0
        {
            return srgb_to_linear_clamped_slow_x8(v);
        }
        srgb_to_linear_unit_x8(v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn fast_pow_pos_x8(x: __m256, p: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_setzero_ps());
        let ne1 = _mm256_cmp_ps::<_CMP_NEQ_UQ>(p, one);
        let active = _mm256_and_ps(pos, ne1);
        let xs = _mm256_blendv_ps(one, x, pos);

        let sub = _mm256_cmp_ps::<_CMP_LT_OQ>(xs, _mm256_set1_ps(f32::MIN_POSITIVE));
        let xn = _mm256_blendv_ps(xs, _mm256_mul_ps(xs, _mm256_set1_ps(GRADE_TWO_POW_24)), sub);
        let e_bias = _mm256_and_si256(_mm256_castps_si256(sub), _mm256_set1_epi32(-24));

        let adj = _mm256_add_epi32(
            _mm256_castps_si256(xn),
            _mm256_set1_epi32(GRADE_LOG2_BIAS_BITS as i32),
        );
        let bias127 = _mm256_set1_epi32(127);
        let e = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_srli_epi32::<23>(adj), bias127),
            e_bias,
        );
        let m = _mm256_castsi256_ps(_mm256_add_epi32(
            _mm256_and_si256(adj, _mm256_set1_epi32(0x007f_ffff)),
            _mm256_set1_epi32(GRADE_SQRT_HALF_BITS as i32),
        ));
        let u = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
        let u2 = _mm256_mul_ps(u, u);
        let l2 = _mm256_add_ps(
            _mm256_cvtepi32_ps(e),
            _mm256_mul_ps(u, horner4_x8(u2, &GRADE_LOG2_POLY)),
        );
        let y = _mm256_mul_ps(p, l2);

        let lo = _mm256_set1_ps(-150.0);
        let hi = _mm256_set1_ps(128.0);
        let ge_lo = _mm256_cmp_ps::<_CMP_GE_OQ>(y, lo);
        let ge_hi = _mm256_cmp_ps::<_CMP_GE_OQ>(y, hi);
        let yc = _mm256_blendv_ps(_mm256_blendv_ps(lo, y, ge_lo), hi, ge_hi);

        let kf = _mm256_floor_ps(_mm256_add_ps(yc, _mm256_set1_ps(0.5)));
        let r = _mm256_sub_ps(yc, kf);
        let poly = horner7_x8(r, &GRADE_EXP2_POLY);
        let k = _mm256_cvttps_epi32(kf);
        let k_hi = _mm256_srai_epi32::<1>(k);
        let k_lo = _mm256_sub_epi32(k, k_hi);
        let s_hi = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(k_hi, bias127)));
        let s_lo = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(k_lo, bias127)));
        let res = clamp_finite_x8(_mm256_mul_ps(_mm256_mul_ps(poly, s_hi), s_lo));
        let res = _mm256_and_ps(res, ge_lo);
        let res = _mm256_blendv_ps(res, _mm256_set1_ps(f32::MAX), ge_hi);
        _mm256_blendv_ps(x, res, active)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn div3_u32_x8(u: __m256i) -> __m256i {
        let magic = _mm256_set1_epi32(0xAAAA_AAABu32 as i32);
        let even = _mm256_srli_epi64::<33>(_mm256_mul_epu32(u, magic));
        let odd_in = _mm256_srli_epi64::<32>(u);
        let odd = _mm256_srli_epi64::<1>(_mm256_mul_epu32(odd_in, magic));
        _mm256_blend_epi32::<0b1010_1010>(even, odd)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn fast_cbrt_nonneg_x8(x: __m256) -> __m256 {
        let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_setzero_ps());
        let xp = _mm256_and_ps(x, pos);
        let small = _mm256_cmp_ps::<_CMP_LT_OQ>(xp, _mm256_set1_ps(GRADE_CBRT_SMALL));
        let xs = _mm256_blendv_ps(
            xp,
            _mm256_mul_ps(xp, _mm256_set1_ps(GRADE_TWO_POW_120)),
            small,
        );
        let mut y = _mm256_castsi256_ps(_mm256_add_epi32(
            div3_u32_x8(_mm256_castps_si256(xs)),
            _mm256_set1_epi32(GRADE_CBRT_MAGIC as i32),
        ));
        let two = _mm256_set1_ps(2.0);
        let inv3 = _mm256_set1_ps(GRADE_INV_THREE);
        y = _mm256_mul_ps(
            _mm256_add_ps(
                _mm256_mul_ps(two, y),
                _mm256_div_ps(xs, _mm256_mul_ps(y, y)),
            ),
            inv3,
        );
        y = _mm256_mul_ps(
            _mm256_add_ps(
                _mm256_mul_ps(two, y),
                _mm256_div_ps(xs, _mm256_mul_ps(y, y)),
            ),
            inv3,
        );
        let ys = _mm256_blendv_ps(
            y,
            _mm256_mul_ps(y, _mm256_set1_ps(GRADE_TWO_POW_NEG_40)),
            small,
        );
        _mm256_and_ps(ys, pos)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn atan2_octants_x8(b: __m256, a: __m256) -> __m256 {
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let zero = _mm256_setzero_ps();
        let ax = _mm256_and_ps(a, abs_mask);
        let ay = _mm256_and_ps(b, abs_mask);
        let swap = _mm256_cmp_ps::<_CMP_GT_OQ>(ay, ax);
        let mn = _mm256_blendv_ps(ay, ax, swap);
        let mx = _mm256_blendv_ps(ax, ay, swap);
        let mx_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(mx, zero);
        let denom = _mm256_blendv_ps(_mm256_set1_ps(1.0), mx, mx_pos);
        let z = _mm256_and_ps(_mm256_div_ps(mn, denom), mx_pos);
        let z2 = _mm256_mul_ps(z, z);
        let mut t = clamp01_pos_x8(_mm256_mul_ps(z, horner7_x8(z2, &GRADE_ATAN_OCT_POLY)));
        t = _mm256_blendv_ps(t, _mm256_sub_ps(_mm256_set1_ps(2.0), t), swap);
        t = _mm256_blendv_ps(
            t,
            _mm256_sub_ps(_mm256_set1_ps(4.0), t),
            _mm256_cmp_ps::<_CMP_LT_OQ>(a, zero),
        );
        let eight = _mm256_set1_ps(8.0);
        t = _mm256_blendv_ps(
            t,
            _mm256_sub_ps(eight, t),
            _mm256_cmp_ps::<_CMP_LT_OQ>(b, zero),
        );
        _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(t, eight), t)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn sincos_poly_x8(angle: __m256) -> (__m256, __m256) {
        let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
        let abs_a = _mm256_andnot_ps(sign_mask, angle);
        let flip = _mm256_cmp_ps::<_CMP_GT_OQ>(abs_a, _mm256_set1_ps(FRAC_PI_2));
        let signed_pi = _mm256_or_ps(_mm256_set1_ps(PI), _mm256_and_ps(angle, sign_mask));
        let r = _mm256_blendv_ps(angle, _mm256_sub_ps(signed_pi, angle), flip);
        let r2 = _mm256_mul_ps(r, r);
        let s = _mm256_mul_ps(r, horner5_x8(r2, &GRADE_SIN_POLY));
        let c0 = horner5_x8(r2, &GRADE_COS_POLY);
        let c = _mm256_xor_ps(c0, _mm256_and_ps(flip, sign_mask));
        (s, c)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn apply_lgg_x8(
        x: __m256,
        lift: __m256,
        gain: __m256,
        offset: __m256,
        gamma: __m256,
        do_gamma: bool,
    ) -> __m256 {
        let omx = _mm256_sub_ps(_mm256_set1_ps(1.0), clamp01_pos_x8(x));
        let lifted = _mm256_add_ps(x, _mm256_mul_ps(lift, omx));
        let x1 = clamp_finite_x8(_mm256_add_ps(_mm256_mul_ps(gain, lifted), offset));
        if do_gamma {
            fast_pow_pos_x8(x1, gamma)
        } else {
            x1
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn blend3_x8(ws: __m256, wm: __m256, wh: __m256, s: f32, m: f32, h: f32) -> __m256 {
        _mm256_add_ps(
            _mm256_add_ps(
                _mm256_mul_ps(ws, _mm256_set1_ps(s)),
                _mm256_mul_ps(wm, _mm256_set1_ps(m)),
            ),
            _mm256_mul_ps(wh, _mm256_set1_ps(h)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn eval_zones_x8(mut rgb: [__m256; 3], z: &SimdZoneGrade) -> [__m256; 3] {
        let one = _mm256_set1_ps(1.0);
        if z.has_zoned {
            let y = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(_mm256_set1_ps(GRADE_LUMA_R), rgb[0]),
                    _mm256_mul_ps(_mm256_set1_ps(GRADE_LUMA_G), rgb[1]),
                ),
                _mm256_mul_ps(_mm256_set1_ps(GRADE_LUMA_B), rgb[2]),
            );
            let yc = clamp01_pos_x8(y);
            let yb = clamp01_pos_x8(_mm256_add_ps(yc, _mm256_set1_ps(z.balance_shift)));
            let inv_span = _mm256_set1_ps(z.inv_span);
            let ws0 = _mm256_sub_ps(
                one,
                smoothstep01_x8(_mm256_mul_ps(
                    _mm256_sub_ps(yb, _mm256_set1_ps(z.shadow_edge0)),
                    inv_span,
                )),
            );
            let wh0 = smoothstep01_x8(_mm256_mul_ps(
                _mm256_sub_ps(yb, _mm256_set1_ps(z.highlight_edge0)),
                inv_span,
            ));
            let sh = _mm256_add_ps(ws0, wh0);
            let over = _mm256_cmp_ps::<_CMP_GT_OQ>(sh, one);
            let (ws, wm, wh) = if _mm256_movemask_ps(over) != 0 {
                let inv = _mm256_div_ps(one, _mm256_blendv_ps(one, sh, over));
                (
                    _mm256_blendv_ps(ws0, _mm256_mul_ps(ws0, inv), over),
                    _mm256_andnot_ps(over, _mm256_sub_ps(one, sh)),
                    _mm256_blendv_ps(wh0, _mm256_mul_ps(wh0, inv), over),
                )
            } else {
                (ws0, _mm256_sub_ps(one, sh), wh0)
            };
            for (c, ch) in rgb.iter_mut().enumerate() {
                let lift = blend3_x8(
                    ws,
                    wm,
                    wh,
                    z.shadows.lift[c],
                    z.midtones.lift[c],
                    z.highlights.lift[c],
                );
                let gain = blend3_x8(
                    ws,
                    wm,
                    wh,
                    z.shadows.gain[c],
                    z.midtones.gain[c],
                    z.highlights.gain[c],
                );
                let off = blend3_x8(
                    ws,
                    wm,
                    wh,
                    z.shadows.offset[c],
                    z.midtones.offset[c],
                    z.highlights.offset[c],
                );
                let gamma = if z.has_zoned_gamma {
                    blend3_x8(
                        ws,
                        wm,
                        wh,
                        z.shadows.gamma[c],
                        z.midtones.gamma[c],
                        z.highlights.gamma[c],
                    )
                } else {
                    one
                };
                *ch = apply_lgg_x8(*ch, lift, gain, off, gamma, z.has_zoned_gamma);
            }
        }
        if z.has_global {
            for (c, ch) in rgb.iter_mut().enumerate() {
                *ch = apply_lgg_x8(
                    *ch,
                    _mm256_set1_ps(z.global.lift[c]),
                    _mm256_set1_ps(z.global.gain[c]),
                    _mm256_set1_ps(z.global.offset[c]),
                    _mm256_set1_ps(z.global.gamma[c]),
                    z.has_global_gamma && z.global.gamma[c] != 1.0,
                );
            }
        }
        rgb
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn linear_srgb_to_oklab_x8(rgb: [__m256; 3]) -> [__m256; 3] {
        let r = max0_pos_x8(rgb[0]);
        let g = max0_pos_x8(rgb[1]);
        let b = max0_pos_x8(rgb[2]);

        let l = clamp_finite_x8(blend3_x8(
            r,
            g,
            b,
            0.412_221_46,
            0.536_332_55,
            0.051_445_995,
        ));
        let m = clamp_finite_x8(blend3_x8(r, g, b, 0.211_903_5, 0.680_699_5, 0.107_396_96));
        let s = clamp_finite_x8(blend3_x8(r, g, b, 0.088_302_46, 0.281_718_85, 0.629_978_7));

        let l_ = fast_cbrt_nonneg_x8(l);
        let m_ = fast_cbrt_nonneg_x8(m);
        let s_ = fast_cbrt_nonneg_x8(s);

        let ok_l = _mm256_sub_ps(
            _mm256_add_ps(
                _mm256_mul_ps(_mm256_set1_ps(0.210_454_26), l_),
                _mm256_mul_ps(_mm256_set1_ps(0.793_617_8), m_),
            ),
            _mm256_mul_ps(_mm256_set1_ps(0.004_072_047), s_),
        );
        let ok_a = _mm256_add_ps(
            _mm256_sub_ps(
                _mm256_mul_ps(_mm256_set1_ps(1.977_998_5), l_),
                _mm256_mul_ps(_mm256_set1_ps(2.428_592_2), m_),
            ),
            _mm256_mul_ps(_mm256_set1_ps(0.450_593_7), s_),
        );
        let ok_b = _mm256_sub_ps(
            _mm256_add_ps(
                _mm256_mul_ps(_mm256_set1_ps(0.025_904_037), l_),
                _mm256_mul_ps(_mm256_set1_ps(0.782_771_77), m_),
            ),
            _mm256_mul_ps(_mm256_set1_ps(0.808_675_77), s_),
        );
        [ok_l, ok_a, ok_b]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn eval_hue_bands_x8(rgb: [__m256; 3], hb: &SimdHueBands) -> [__m256; 3] {
        let [ok_l, ok_a, ok_b] = linear_srgb_to_oklab_x8(rgb);

        let chroma = _mm256_sqrt_ps(_mm256_add_ps(
            _mm256_mul_ps(ok_a, ok_a),
            _mm256_mul_ps(ok_b, ok_b),
        ));
        let active = _mm256_cmp_ps::<_CMP_GT_OQ>(chroma, _mm256_set1_ps(GRADE_HUE_NEUTRAL_EPS));

        let oct = atan2_octants_x8(ok_b, ok_a);
        let kf = _mm256_floor_ps(oct);
        let mask7 = _mm256_set1_epi32(7);
        let k0 = _mm256_and_si256(_mm256_cvttps_epi32(kf), mask7);
        let k1 = _mm256_and_si256(_mm256_add_epi32(k0, _mm256_set1_epi32(1)), mask7);
        let frac = _mm256_sub_ps(oct, kf);
        let half = _mm256_set1_ps(0.5);
        let sr = _mm256_mul_ps(_mm256_sub_ps(frac, half), _mm256_set1_ps(PI));
        let sr2 = _mm256_mul_ps(sr, sr);
        let w1 = clamp01_pos_x8(_mm256_add_ps(
            half,
            _mm256_mul_ps(half, _mm256_mul_ps(sr, horner5_x8(sr2, &GRADE_SIN_POLY))),
        ));
        let one = _mm256_set1_ps(1.0);
        let w0 = _mm256_sub_ps(one, w1);

        // SAFETY: each field of `SimdHueBands` is a fixed `[f32; 8]` array.
        let (h_tbl, s_tbl, l_tbl) = unsafe {
            (
                _mm256_loadu_ps(hb.hue_shift_rad.as_ptr()),
                _mm256_loadu_ps(hb.sat_scale.as_ptr()),
                _mm256_loadu_ps(hb.luma_shift.as_ptr()),
            )
        };
        let dh = _mm256_add_ps(
            _mm256_mul_ps(_mm256_permutevar8x32_ps(h_tbl, k0), w0),
            _mm256_mul_ps(_mm256_permutevar8x32_ps(h_tbl, k1), w1),
        );
        let sat = _mm256_add_ps(
            _mm256_mul_ps(_mm256_permutevar8x32_ps(s_tbl, k0), w0),
            _mm256_mul_ps(_mm256_permutevar8x32_ps(s_tbl, k1), w1),
        );
        let dl = _mm256_add_ps(
            _mm256_mul_ps(_mm256_permutevar8x32_ps(l_tbl, k0), w0),
            _mm256_mul_ps(_mm256_permutevar8x32_ps(l_tbl, k1), w1),
        );

        let gate = if hb.inv_chroma_gate > 0.0 {
            smoothstep01_x8(_mm256_mul_ps(chroma, _mm256_set1_ps(hb.inv_chroma_gate)))
        } else {
            one
        };
        let (sin_dh, cos_dh) = sincos_poly_x8(dh);
        let ra = _mm256_mul_ps(
            _mm256_sub_ps(_mm256_mul_ps(ok_a, cos_dh), _mm256_mul_ps(ok_b, sin_dh)),
            sat,
        );
        let rb = _mm256_mul_ps(
            _mm256_add_ps(_mm256_mul_ps(ok_a, sin_dh), _mm256_mul_ps(ok_b, cos_dh)),
            sat,
        );
        let rl = max0_pos_x8(_mm256_add_ps(ok_l, _mm256_mul_ps(dl, gate)));

        let nl = _mm256_blendv_ps(ok_l, rl, active);
        let na = _mm256_blendv_ps(ok_a, ra, active);
        let nb = _mm256_blendv_ps(ok_b, rb, active);

        let il_ = max0_pos_x8(_mm256_add_ps(
            _mm256_add_ps(nl, _mm256_mul_ps(_mm256_set1_ps(0.396_337_78), na)),
            _mm256_mul_ps(_mm256_set1_ps(0.215_803_76), nb),
        ));
        let im_ = max0_pos_x8(_mm256_sub_ps(
            _mm256_sub_ps(nl, _mm256_mul_ps(_mm256_set1_ps(0.105_561_346), na)),
            _mm256_mul_ps(_mm256_set1_ps(0.063_854_17), nb),
        ));
        let is_ = max0_pos_x8(_mm256_sub_ps(
            _mm256_sub_ps(nl, _mm256_mul_ps(_mm256_set1_ps(0.089_484_18), na)),
            _mm256_mul_ps(_mm256_set1_ps(1.291_485_5), nb),
        ));

        let il = clamp_finite_x8(_mm256_mul_ps(_mm256_mul_ps(il_, il_), il_));
        let im = clamp_finite_x8(_mm256_mul_ps(_mm256_mul_ps(im_, im_), im_));
        let is = clamp_finite_x8(_mm256_mul_ps(_mm256_mul_ps(is_, is_), is_));

        [
            max0_pos_x8(clamp_finite_x8(_mm256_add_ps(
                _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_set1_ps(4.076_741_7), il),
                    _mm256_mul_ps(_mm256_set1_ps(3.307_711_6), im),
                ),
                _mm256_mul_ps(_mm256_set1_ps(0.230_969_94), is),
            ))),
            max0_pos_x8(clamp_finite_x8(_mm256_sub_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(_mm256_set1_ps(-1.268_438), il),
                    _mm256_mul_ps(_mm256_set1_ps(2.609_757_4), im),
                ),
                _mm256_mul_ps(_mm256_set1_ps(0.341_319_38), is),
            ))),
            max0_pos_x8(clamp_finite_x8(_mm256_add_ps(
                _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_set1_ps(-0.004_196_086_3), il),
                    _mm256_mul_ps(_mm256_set1_ps(0.703_418_6), im),
                ),
                _mm256_mul_ps(_mm256_set1_ps(1.707_614_7), is),
            ))),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn split_coord_x8(u: __m256, last: i32) -> (__m256i, __m256) {
        let scaled = _mm256_mul_ps(u, _mm256_set1_ps(last as f32));
        let idx_raw = _mm256_cvttps_epi32(scaled);
        let last_m1 = _mm256_set1_epi32(last - 1);
        let at_end = _mm256_cmpgt_epi32(idx_raw, last_m1);
        let idx = _mm256_min_epi32(idx_raw, last_m1);
        let frac_raw = clamp01_pos_x8(_mm256_sub_ps(scaled, _mm256_cvtepi32_ps(idx_raw)));
        let frac = _mm256_blendv_ps(frac_raw, _mm256_set1_ps(1.0), _mm256_castsi256_ps(at_end));
        (idx, frac)
    }

    /// Evaluate a uniform `[0, 1]` 1D lookup table with convex linear interpolation.
    ///
    /// # Safety
    /// Caller must ensure `2 <= table.len() <= GRADE_MAX_SIMD_CURVE_LEN` and AVX2 is enabled.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_lut1d_x8(table: &[f32], x: __m256) -> __m256 {
        let last = (table.len() - 1) as i32;
        let u = clamp01_pos_x8(sanitize_finite_x8(x));
        let (idx_v, frac) = split_coord_x8(u, last);
        let mut idxs = [0i32; 8];
        // SAFETY: `idxs` has 8 writable `i32`s.
        unsafe { _mm256_storeu_si256(idxs.as_mut_ptr().cast::<__m256i>(), idx_v) };
        let mut lo = [0.0f32; 8];
        let mut hi = [0.0f32; 8];
        let tp = table.as_ptr();
        for k in 0..8 {
            let i = idxs[k] as usize;
            // SAFETY: `u` is in `[0.0, 1.0]` and `1 <= last < 2^24`, so
            // `0 <= i <= last - 1` and `i + 1 < table.len()`.
            unsafe {
                lo[k] = *tp.add(i);
                hi[k] = *tp.add(i + 1);
            }
        }
        // SAFETY: `lo` and `hi` each hold 8 readable `f32`s.
        let (lo_v, hi_v) = unsafe { (_mm256_loadu_ps(lo.as_ptr()), _mm256_loadu_ps(hi.as_ptr())) };
        let omf = _mm256_sub_ps(_mm256_set1_ps(1.0), frac);
        clamp_finite_x8(_mm256_add_ps(
            _mm256_mul_ps(lo_v, omf),
            _mm256_mul_ps(hi_v, frac),
        ))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn normalize_lut_channel_x8(v: __m256, c: usize, lut: &SimdCubeLut3D<'_>) -> __m256 {
        if lut.unit_domain {
            return clamp01_pos_x8(sanitize_finite_x8(v));
        }
        let mut arr = [0.0f32; 8];
        // SAFETY: `arr` has 8 writable `f32`s.
        unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), v) };
        for x in &mut arr {
            *x = scalar::grade_normalize_lut_channel(*x, c, lut);
        }
        // SAFETY: `arr` has 8 readable `f32`s.
        unsafe { _mm256_loadu_ps(arr.as_ptr()) }
    }

    /// Load `entries[idx]` into lanes `0..3` of `__m128` (lane 3 is discarded).
    ///
    /// # Safety
    /// `idx + 1 < entries_len` and `ep` points to `entries_len * 3` readable `f32`s.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_rgb3_interior(ep: *const f32, idx: usize) -> __m128 {
        // SAFETY: `idx <= entries_len - 2`, so `idx * 3 + 4 <= entries_len * 3 - 2`.
        unsafe { _mm_loadu_ps(ep.add(idx * 3)) }
    }

    /// Load `entries[idx]` into lanes `0..3` of `__m128`, safe at the final entry.
    ///
    /// # Safety
    /// `idx < entries_len` and `ep` points to `entries_len * 3` readable `f32`s.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_rgb3_any(ep: *const f32, entries_len: usize, idx: usize) -> __m128 {
        if idx + 1 < entries_len {
            // SAFETY: `idx + 1 < entries_len`, so `idx * 3 + 4 <= entries_len * 3 - 2`.
            unsafe { _mm_loadu_ps(ep.add(idx * 3)) }
        } else {
            // SAFETY: `idx < entries_len`, so `idx * 3 + 0..3` are in bounds.
            unsafe {
                let p = ep.add(idx * 3);
                _mm_setr_ps(*p, *p.add(1), *p.add(2), 0.0)
            }
        }
    }

    /// Evaluate a validated 3D tetrahedral LUT on 8 SoA pixels `(r, g, b)` with
    /// original alpha `a`, storing AoS directly into `chunk`. Callers must
    /// pre-sanitize `(r, g, b)` when `lut.srgb || lut.strength != 1.0`; when
    /// `!lut.srgb && lut.strength == 1.0`, raw non-finite lanes are allowed and
    /// normalize directly to `u = 0.0` (`domain_min`).
    ///
    /// # Safety
    /// `scalar::grade_lut_valid(lut)` must hold and AVX2 must be enabled.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_lut3d_store_x8(
        chunk: &mut [[f32; 4]; 8],
        r: __m256,
        g: __m256,
        b: __m256,
        a: __m256,
        lut: &SimdCubeLut3D<'_>,
    ) {
        if lut.strength == 0.0 {
            store_rgba_soa_x8(chunk, r, g, b, a);
            return;
        }
        let (er, eg, eb) = if lut.srgb {
            (
                linear_to_srgb_x8(r),
                linear_to_srgb_x8(g),
                linear_to_srgb_x8(b),
            )
        } else {
            (r, g, b)
        };
        let ur = normalize_lut_channel_x8(er, 0, lut);
        let ug = normalize_lut_channel_x8(eg, 1, lut);
        let ub = normalize_lut_channel_x8(eb, 2, lut);

        let n = lut.size as i32;
        let n2 = n * n;
        let last = n - 1;
        let (ir, dx) = split_coord_x8(ur, last);
        let (ig, dy) = split_coord_x8(ug, last);
        let (ib, dz) = split_coord_x8(ub, last);

        let ox = _mm256_set1_epi32(1);
        let oy = _mm256_set1_epi32(n);
        let oz = _mm256_set1_epi32(n2);
        let base_v = _mm256_add_epi32(
            _mm256_add_epi32(ir, _mm256_mullo_epi32(ig, oy)),
            _mm256_mullo_epi32(ib, oz),
        );

        let c_xy = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(dx, dy));
        let c_yz = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(dy, dz));
        let c_xz = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(dx, dz));
        let ones = _mm256_set1_epi32(-1);
        let n_xy = _mm256_xor_si256(c_xy, ones);
        let n_yz = _mm256_xor_si256(c_yz, ones);
        let n_xz = _mm256_xor_si256(c_xz, ones);

        let i1_v = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_and_si256(_mm256_and_si256(c_xy, c_xz), ox),
                _mm256_and_si256(_mm256_and_si256(n_xy, c_yz), oy),
            ),
            _mm256_and_si256(_mm256_and_si256(n_xz, n_yz), oz),
        );
        let i2_v = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_and_si256(_mm256_or_si256(c_xy, c_xz), ox),
                _mm256_and_si256(_mm256_or_si256(n_xy, c_yz), oy),
            ),
            _mm256_and_si256(_mm256_or_si256(n_xz, n_yz), oz),
        );

        // `dx, dy, dz` are finite in `[+0.0, 1.0]` (never `-0.0`), so this
        // 3-element sorting network matches `scalar`'s 6-simplex weights exactly.
        let hi_xy = _mm256_max_ps(dx, dy);
        let lo_xy = _mm256_min_ps(dx, dy);
        let d_max = _mm256_max_ps(hi_xy, dz);
        let d_mid = _mm256_max_ps(lo_xy, _mm256_min_ps(hi_xy, dz));
        let d_min = _mm256_min_ps(lo_xy, dz);

        let w0_v = _mm256_sub_ps(_mm256_set1_ps(1.0), d_max);
        let w1_v = _mm256_sub_ps(d_max, d_mid);
        let w2_v = _mm256_sub_ps(d_mid, d_min);
        let w3_v = d_min;

        let mut base_a = [0i32; 8];
        let mut i1_a = [0i32; 8];
        let mut i2_a = [0i32; 8];
        let mut w0_a = [0.0f32; 8];
        let mut w1_a = [0.0f32; 8];
        let mut w2_a = [0.0f32; 8];
        let mut w3_a = [0.0f32; 8];
        let mut alpha_a = [0.0f32; 8];
        // SAFETY: every stack array holds 8 elements of matching width.
        unsafe {
            _mm256_storeu_si256(base_a.as_mut_ptr().cast::<__m256i>(), base_v);
            _mm256_storeu_si256(i1_a.as_mut_ptr().cast::<__m256i>(), i1_v);
            _mm256_storeu_si256(i2_a.as_mut_ptr().cast::<__m256i>(), i2_v);
            _mm256_storeu_ps(w0_a.as_mut_ptr(), w0_v);
            _mm256_storeu_ps(w1_a.as_mut_ptr(), w1_v);
            _mm256_storeu_ps(w2_a.as_mut_ptr(), w2_v);
            _mm256_storeu_ps(w3_a.as_mut_ptr(), w3_v);
            _mm256_storeu_ps(alpha_a.as_mut_ptr(), a);
        }

        let need_blend = lut.strength != 1.0;
        let src_pairs = if need_blend {
            let [p04, p15, p26, p37] = transpose_4x4_dual(r, g, b, a);
            [
                _mm256_permute2f128_ps::<0x20>(p04, p15),
                _mm256_permute2f128_ps::<0x20>(p26, p37),
                _mm256_permute2f128_ps::<0x31>(p04, p15),
                _mm256_permute2f128_ps::<0x31>(p26, p37),
            ]
        } else {
            [_mm256_setzero_ps(); 4]
        };
        let s_v = _mm256_set1_ps(lut.strength);
        let oms_v = _mm256_set1_ps(1.0 - lut.strength);

        let ep = lut.entries.as_ptr().cast::<f32>();
        let elen = lut.entries.len();
        let o111 = 1 + lut.size + lut.size * lut.size;
        let dp = chunk.as_mut_ptr().cast::<f32>();

        for (pair, &src_pair) in src_pairs.iter().enumerate() {
            let k0 = pair * 2;
            let k1 = k0 + 1;
            let b0 = base_a[k0] as usize;
            let b1 = base_a[k1] as usize;
            // SAFETY: `ir, ig, ib <= n - 2`, so `base + o111 <= n^3 - 1 < elen`,
            // while `i1 <= n^2` and `i2 <= n + n^2 = o111 - 1`, guaranteeing
            // `base`, `base + i1`, and `base + i2` are all `<= elen - 2`.
            let (va, vb, vc, vd) = unsafe {
                (
                    _mm256_set_m128(load_rgb3_interior(ep, b1), load_rgb3_interior(ep, b0)),
                    _mm256_set_m128(
                        load_rgb3_interior(ep, b1 + i1_a[k1] as usize),
                        load_rgb3_interior(ep, b0 + i1_a[k0] as usize),
                    ),
                    _mm256_set_m128(
                        load_rgb3_interior(ep, b1 + i2_a[k1] as usize),
                        load_rgb3_interior(ep, b0 + i2_a[k0] as usize),
                    ),
                    _mm256_set_m128(
                        load_rgb3_any(ep, elen, b1 + o111),
                        load_rgb3_any(ep, elen, b0 + o111),
                    ),
                )
            };
            let pw0 = _mm256_set_m128(_mm_set1_ps(w0_a[k1]), _mm_set1_ps(w0_a[k0]));
            let pw1 = _mm256_set_m128(_mm_set1_ps(w1_a[k1]), _mm_set1_ps(w1_a[k0]));
            let pw2 = _mm256_set_m128(_mm_set1_ps(w2_a[k1]), _mm_set1_ps(w2_a[k0]));
            let pw3 = _mm256_set_m128(_mm_set1_ps(w3_a[k1]), _mm_set1_ps(w3_a[k0]));

            let sum = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(pw0, va), _mm256_mul_ps(pw1, vb)),
                    _mm256_mul_ps(pw2, vc),
                ),
                _mm256_mul_ps(pw3, vd),
            );
            let mut out = clamp_finite_x8(sum);
            if lut.srgb {
                out = srgb_to_linear_clamped_x8(out, 0b0111_0111);
            }
            if need_blend {
                out = clamp_finite_x8(_mm256_add_ps(
                    _mm256_mul_ps(src_pair, oms_v),
                    _mm256_mul_ps(out, s_v),
                ));
            }
            let av = _mm256_set_m128(_mm_set1_ps(alpha_a[k1]), _mm_set1_ps(alpha_a[k0]));
            let merged = _mm256_blend_ps::<0b1000_1000>(out, av);
            // SAFETY: `pair < 4`, so `pair * 8 + 8 <= 32` writable `f32`s in `chunk`.
            unsafe { _mm256_storeu_ps(dp.add(pair * 8), merged) };
        }
    }

    /// AVX2 implementation of [`crate::cube_lut_3d_tetra_rgba_f32`].
    ///
    /// # Safety
    /// Caller must ensure AVX2 is supported and `scalar::grade_lut_valid(lut)` holds.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn cube_lut_3d_tetra_rgba_f32(
        pixels: &mut [[f32; 4]],
        lut: &SimdCubeLut3D<'_>,
    ) {
        let pre_sanitize = lut.srgb || lut.strength != 1.0;
        let (chunks, tail) = pixels.as_chunks_mut::<8>();
        for chunk in chunks {
            let [r0, g0, b0, a] = load_rgba_soa_x8(chunk);
            let (r, g, b) = if pre_sanitize {
                (
                    sanitize_finite_x8(r0),
                    sanitize_finite_x8(g0),
                    sanitize_finite_x8(b0),
                )
            } else {
                (r0, g0, b0)
            };
            // SAFETY: AVX2 is enabled and caller verified `grade_lut_valid(lut)`.
            unsafe { eval_lut3d_store_x8(chunk, r, g, b, a, lut) };
        }
        if !tail.is_empty() {
            scalar::cube_lut_3d_tetra_rgba_f32(tail, lut);
        }
    }

    /// AVX2 implementation of [`crate::pointwise_grade_rgba_f32`].
    ///
    /// # Safety
    /// Caller must ensure AVX2 is supported.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn pointwise_grade_rgba_f32(
        pixels: &mut [[f32; 4]],
        params: &SimdGradeParams<'_>,
    ) {
        if params
            .curves
            .iter()
            .any(|c| c.len() > GRADE_MAX_SIMD_CURVE_LEN)
        {
            scalar::pointwise_grade_rgba_f32(pixels, params);
            return;
        }
        let active_lut = scalar::grade_active_lut(params);
        let (chunks, tail) = pixels.as_chunks_mut::<8>();
        for chunk in chunks {
            let [r0, g0, b0, a] = load_rgba_soa_x8(chunk);
            let mut rgb = [
                sanitize_finite_x8(r0),
                sanitize_finite_x8(g0),
                sanitize_finite_x8(b0),
            ];
            if let Some(m) = params.matrix {
                let [r, g, b] = rgb;
                rgb = [
                    clamp_finite_x8(blend3_x8(r, g, b, m[0][0], m[0][1], m[0][2])),
                    clamp_finite_x8(blend3_x8(r, g, b, m[1][0], m[1][1], m[1][2])),
                    clamp_finite_x8(blend3_x8(r, g, b, m[2][0], m[2][1], m[2][2])),
                ];
            }
            if let Some(z) = params.zones {
                rgb = eval_zones_x8(rgb, z);
            }
            if let Some(hb) = params.hue_bands {
                rgb = eval_hue_bands_x8(rgb, hb);
            }
            for (c, ch) in rgb.iter_mut().enumerate() {
                let tbl = params.curves[c];
                if tbl.len() >= 2 {
                    let u = clamp01_pos_x8(*ch);
                    *ch = if params.curves_srgb {
                        let enc = linear_to_srgb_unit_x8(u);
                        // SAFETY: `2 <= tbl.len() <= GRADE_MAX_SIMD_CURVE_LEN` checked above/on entry.
                        let mapped = unsafe { eval_lut1d_x8(tbl, enc) };
                        srgb_to_linear_clamped_x8(mapped, 0xff)
                    } else {
                        // SAFETY: `2 <= tbl.len() <= GRADE_MAX_SIMD_CURVE_LEN` checked above/on entry.
                        unsafe { eval_lut1d_x8(tbl, u) }
                    };
                }
            }
            if let Some(lut) = active_lut {
                // SAFETY: AVX2 is enabled and `grade_active_lut` verified `grade_lut_valid(lut)`.
                unsafe { eval_lut3d_store_x8(chunk, rgb[0], rgb[1], rgb[2], a, lut) };
            } else {
                store_rgba_soa_x8(chunk, rgb[0], rgb[1], rgb[2], a);
            }
        }
        if !tail.is_empty() {
            scalar::pointwise_grade_rgba_f32(tail, params);
        }
    }

    // ------------------------------------------------------------------------
    // M26 Wave 2: strictly FMA-free AVX2 blend_mode_rgba_f32 & mask_eval_f32
    // ------------------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "avx2")]
    fn sel_x8(cond: __m256, if_true: __m256, if_false: __m256) -> __m256 {
        _mm256_blendv_ps(if_false, if_true, cond)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn sanitize_unit_x8(v: __m256) -> __m256 {
        clamp01_pos_x8(sanitize_finite_x8(v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn abs_x8(v: __m256) -> __m256 {
        _mm256_and_ps(v, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn min2_x8(a: __m256, b: __m256) -> __m256 {
        sel_x8(_mm256_cmp_ps::<_CMP_LT_OQ>(a, b), a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn max2_x8(a: __m256, b: __m256) -> __m256 {
        sel_x8(_mm256_cmp_ps::<_CMP_GT_OQ>(a, b), a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn screen_x8(cb: __m256, cs: __m256) -> __m256 {
        clamp01_pos_x8(_mm256_sub_ps(_mm256_add_ps(cb, cs), _mm256_mul_ps(cb, cs)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn color_dodge_x8(cb: __m256, cs: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let cb_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(cb, zero);
        let cs_one = _mm256_cmp_ps::<_CMP_EQ_OQ>(cs, one);
        let denom = sel_x8(cs_one, one, _mm256_sub_ps(one, cs));
        let q = clamp01_pos_x8(_mm256_div_ps(cb, denom));
        sel_x8(cb_zero, zero, sel_x8(cs_one, one, q))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn color_burn_x8(cb: __m256, cs: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let cb_one = _mm256_cmp_ps::<_CMP_EQ_OQ>(cb, one);
        let cs_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(cs, zero);
        let denom = sel_x8(cs_zero, one, cs);
        let q = clamp01_pos_x8(_mm256_div_ps(_mm256_sub_ps(one, cb), denom));
        let r = clamp01_pos_x8(_mm256_sub_ps(one, q));
        sel_x8(cb_one, one, sel_x8(cs_zero, zero, r))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hard_light_x8(cb: __m256, cs: __m256) -> __m256 {
        let two_s = _mm256_mul_ps(_mm256_set1_ps(2.0), cs);
        let lo = _mm256_mul_ps(cb, two_s);
        let hi = screen_x8(cb, _mm256_sub_ps(two_s, _mm256_set1_ps(1.0)));
        sel_x8(_mm256_cmp_ps::<_CMP_LE_OQ>(cs, _mm256_set1_ps(0.5)), lo, hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn soft_light_x8(cb: __m256, cs: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let two_s = _mm256_mul_ps(_mm256_set1_ps(2.0), cs);
        let lo_term = _mm256_mul_ps(
            _mm256_mul_ps(_mm256_sub_ps(one, two_s), cb),
            _mm256_sub_ps(one, cb),
        );
        let lo = clamp01_pos_x8(_mm256_sub_ps(cb, lo_term));
        let c1 = _mm256_sub_ps(
            _mm256_mul_ps(_mm256_set1_ps(16.0), cb),
            _mm256_set1_ps(12.0),
        );
        let c2 = _mm256_add_ps(_mm256_mul_ps(c1, cb), _mm256_set1_ps(4.0));
        let d_lo = _mm256_mul_ps(c2, cb);
        let d_hi = _mm256_sqrt_ps(cb);
        let d = sel_x8(
            _mm256_cmp_ps::<_CMP_LE_OQ>(cb, _mm256_set1_ps(0.25)),
            d_lo,
            d_hi,
        );
        let hi = clamp01_pos_x8(_mm256_add_ps(
            cb,
            _mm256_mul_ps(_mm256_sub_ps(two_s, one), _mm256_sub_ps(d, cb)),
        ));
        sel_x8(_mm256_cmp_ps::<_CMP_LE_OQ>(cs, _mm256_set1_ps(0.5)), lo, hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn vivid_light_x8(cb: __m256, cs: __m256) -> __m256 {
        let two_s = _mm256_mul_ps(_mm256_set1_ps(2.0), cs);
        let lo = color_burn_x8(cb, two_s);
        let hi = color_dodge_x8(cb, _mm256_sub_ps(two_s, _mm256_set1_ps(1.0)));
        sel_x8(_mm256_cmp_ps::<_CMP_LE_OQ>(cs, _mm256_set1_ps(0.5)), lo, hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn pin_light_x8(cb: __m256, cs: __m256) -> __m256 {
        let two_s = _mm256_mul_ps(_mm256_set1_ps(2.0), cs);
        let lo = min2_x8(cb, two_s);
        let hi = max2_x8(cb, _mm256_sub_ps(two_s, _mm256_set1_ps(1.0)));
        sel_x8(_mm256_cmp_ps::<_CMP_LE_OQ>(cs, _mm256_set1_ps(0.5)), lo, hi)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn divide_x8(cb: __m256, cs: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let cb_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(cb, zero);
        let cs_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(cs, zero);
        let denom = sel_x8(cs_zero, one, cs);
        let q = clamp01_pos_x8(_mm256_div_ps(cb, denom));
        sel_x8(cb_zero, zero, sel_x8(cs_zero, one, q))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn w3c_lum_x8(c: [__m256; 3]) -> __m256 {
        blend3_x8(
            c[0],
            c[1],
            c[2],
            scalar::BLEND_W3C_LUM_R,
            scalar::BLEND_W3C_LUM_G,
            scalar::BLEND_W3C_LUM_B,
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn w3c_sat_x8(c: [__m256; 3]) -> __m256 {
        let mn = min2_x8(min2_x8(c[0], c[1]), c[2]);
        let mx = max2_x8(max2_x8(c[0], c[1]), c[2]);
        _mm256_sub_ps(mx, mn)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn w3c_clip_color_x8(mut c: [__m256; 3]) -> [__m256; 3] {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let l = w3c_lum_x8(c);
        let n = min2_x8(min2_x8(c[0], c[1]), c[2]);
        let x = max2_x8(max2_x8(c[0], c[1]), c[2]);

        let n_lt0 = _mm256_cmp_ps::<_CMP_LT_OQ>(n, zero);
        if _mm256_movemask_ps(n_lt0) != 0 {
            let denom = _mm256_sub_ps(l, n);
            let d_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(denom, zero);
            let safe_d = sel_x8(d_pos, denom, one);
            for ch in &mut c {
                let adj = _mm256_add_ps(
                    l,
                    _mm256_div_ps(_mm256_mul_ps(_mm256_sub_ps(*ch, l), l), safe_d),
                );
                *ch = sel_x8(n_lt0, sel_x8(d_pos, adj, zero), *ch);
            }
        }

        let x_gt1 = _mm256_cmp_ps::<_CMP_GT_OQ>(x, one);
        if _mm256_movemask_ps(x_gt1) != 0 {
            let denom = _mm256_sub_ps(x, l);
            let d_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(denom, zero);
            let safe_d = sel_x8(d_pos, denom, one);
            let one_m_l = _mm256_sub_ps(one, l);
            for ch in &mut c {
                let adj = _mm256_add_ps(
                    l,
                    _mm256_div_ps(_mm256_mul_ps(_mm256_sub_ps(*ch, l), one_m_l), safe_d),
                );
                *ch = sel_x8(x_gt1, sel_x8(d_pos, adj, one), *ch);
            }
        }

        [
            clamp01_pos_x8(c[0]),
            clamp01_pos_x8(c[1]),
            clamp01_pos_x8(c[2]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn w3c_set_lum_x8(c: [__m256; 3], l: __m256) -> [__m256; 3] {
        let d = _mm256_sub_ps(l, w3c_lum_x8(c));
        w3c_clip_color_x8([
            _mm256_add_ps(c[0], d),
            _mm256_add_ps(c[1], d),
            _mm256_add_ps(c[2], d),
        ])
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn w3c_set_sat_ch_x8(
        v: __m256,
        mn: __m256,
        mx: __m256,
        safe_span: __m256,
        s: __m256,
        active: __m256,
    ) -> __m256 {
        let zero = _mm256_setzero_ps();
        let mid = _mm256_div_ps(_mm256_mul_ps(_mm256_sub_ps(v, mn), s), safe_span);
        let r = sel_x8(_mm256_cmp_ps::<_CMP_EQ_OQ>(v, mx), s, mid);
        let r = sel_x8(_mm256_cmp_ps::<_CMP_EQ_OQ>(v, mn), zero, r);
        sel_x8(active, r, zero)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn w3c_set_sat_x8(c: [__m256; 3], s: __m256) -> [__m256; 3] {
        let mn = min2_x8(min2_x8(c[0], c[1]), c[2]);
        let mx = max2_x8(max2_x8(c[0], c[1]), c[2]);
        let active = _mm256_cmp_ps::<_CMP_GT_OQ>(mx, mn);
        let safe_span = sel_x8(active, _mm256_sub_ps(mx, mn), _mm256_set1_ps(1.0));
        [
            w3c_set_sat_ch_x8(c[0], mn, mx, safe_span, s, active),
            w3c_set_sat_ch_x8(c[1], mn, mx, safe_span, s, active),
            w3c_set_sat_ch_x8(c[2], mn, mx, safe_span, s, active),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn blend_sep_ch_x8<const MODE: u8>(b: __m256, s: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let two = _mm256_set1_ps(2.0);
        match MODE {
            0 => s,
            1 => _mm256_mul_ps(b, s),
            2 => screen_x8(b, s),
            3 => hard_light_x8(s, b),
            4 => min2_x8(b, s),
            5 => max2_x8(b, s),
            6 => color_dodge_x8(b, s),
            7 => color_burn_x8(b, s),
            8 => hard_light_x8(b, s),
            9 => soft_light_x8(b, s),
            10 => abs_x8(_mm256_sub_ps(b, s)),
            11 => clamp01_pos_x8(_mm256_sub_ps(
                _mm256_add_ps(b, s),
                _mm256_mul_ps(_mm256_mul_ps(two, b), s),
            )),
            12 => clamp01_pos_x8(_mm256_add_ps(b, s)),
            13 => clamp01_pos_x8(_mm256_sub_ps(_mm256_add_ps(b, s), one)),
            14 => vivid_light_x8(b, s),
            15 => clamp01_pos_x8(_mm256_add_ps(b, _mm256_sub_ps(_mm256_mul_ps(two, s), one))),
            16 => pin_light_x8(b, s),
            17 => sel_x8(
                _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_add_ps(b, s), one),
                one,
                _mm256_setzero_ps(),
            ),
            18 => clamp01_pos_x8(_mm256_sub_ps(b, s)),
            _ => divide_x8(b, s),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn blend_rgb_x8<const MODE: u8>(cb: [__m256; 3], cs: [__m256; 3]) -> [__m256; 3] {
        match MODE {
            20 => w3c_set_lum_x8(w3c_set_sat_x8(cs, w3c_sat_x8(cb)), w3c_lum_x8(cb)),
            21 => w3c_set_lum_x8(w3c_set_sat_x8(cb, w3c_sat_x8(cs)), w3c_lum_x8(cb)),
            22 => w3c_set_lum_x8(cs, w3c_lum_x8(cb)),
            23 => w3c_set_lum_x8(cb, w3c_lum_x8(cs)),
            _ => [
                blend_sep_ch_x8::<MODE>(cb[0], cs[0]),
                blend_sep_ch_x8::<MODE>(cb[1], cs[1]),
                blend_sep_ch_x8::<MODE>(cb[2], cs[2]),
            ],
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn blend_chunk_x8<const MODE: u8>(
        d_chunk: &mut [[f32; 4]; 8],
        s_chunk: &[[f32; 4]; 8],
        eff: __m256,
        eff_pos: __m256,
        alpha: crate::SimdBlendAlpha,
    ) {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let [sr, sg, sb, sa] = load_rgba_soa_x8(s_chunk);

        if alpha == crate::SimdBlendAlpha::Opaque {
            let [dr, dg, db, da] = load_rgba_soa_x8(d_chunk);
            let cb = [
                sanitize_unit_x8(dr),
                sanitize_unit_x8(dg),
                sanitize_unit_x8(db),
            ];
            let cs = [
                sanitize_unit_x8(sr),
                sanitize_unit_x8(sg),
                sanitize_unit_x8(sb),
            ];
            let bm = blend_rgb_x8::<MODE>(cb, cs);
            let inv = _mm256_sub_ps(one, eff);
            let o0 = clamp01_pos_x8(_mm256_add_ps(
                _mm256_mul_ps(inv, cb[0]),
                _mm256_mul_ps(eff, bm[0]),
            ));
            let o1 = clamp01_pos_x8(_mm256_add_ps(
                _mm256_mul_ps(inv, cb[1]),
                _mm256_mul_ps(eff, bm[1]),
            ));
            let o2 = clamp01_pos_x8(_mm256_add_ps(
                _mm256_mul_ps(inv, cb[2]),
                _mm256_mul_ps(eff, bm[2]),
            ));
            store_rgba_soa_x8(
                d_chunk,
                sel_x8(eff_pos, o0, dr),
                sel_x8(eff_pos, o1, dg),
                sel_x8(eff_pos, o2, db),
                sel_x8(eff_pos, one, da),
            );
            return;
        }

        let as_raw = sanitize_unit_x8(sa);
        let as_eff = _mm256_mul_ps(as_raw, eff);
        let active = _mm256_cmp_ps::<_CMP_GT_OQ>(as_eff, zero);
        if _mm256_movemask_ps(active) == 0 {
            return;
        }

        let [dr, dg, db, da] = load_rgba_soa_x8(d_chunk);
        let ab = sanitize_unit_x8(da);
        let mut cb = [
            sanitize_unit_x8(dr),
            sanitize_unit_x8(dg),
            sanitize_unit_x8(db),
        ];
        let mut cs = [
            sanitize_unit_x8(sr),
            sanitize_unit_x8(sg),
            sanitize_unit_x8(sb),
        ];
        if alpha == crate::SimdBlendAlpha::Premultiplied {
            if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(ab, one)) != 0xff {
                let ab_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(ab, zero);
                let safe_ab = sel_x8(ab_pos, ab, one);
                cb = [
                    sel_x8(ab_pos, clamp01_pos_x8(_mm256_div_ps(cb[0], safe_ab)), zero),
                    sel_x8(ab_pos, clamp01_pos_x8(_mm256_div_ps(cb[1], safe_ab)), zero),
                    sel_x8(ab_pos, clamp01_pos_x8(_mm256_div_ps(cb[2], safe_ab)), zero),
                ];
            }
            if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(as_raw, one)) != 0xff {
                let as_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(as_raw, zero);
                let safe_as = sel_x8(as_pos, as_raw, one);
                cs = [
                    clamp01_pos_x8(_mm256_div_ps(cs[0], safe_as)),
                    clamp01_pos_x8(_mm256_div_ps(cs[1], safe_as)),
                    clamp01_pos_x8(_mm256_div_ps(cs[2], safe_as)),
                ];
            }
        }

        let bm = blend_rgb_x8::<MODE>(cb, cs);
        let inv_ab = _mm256_sub_ps(one, ab);
        let inv_as = _mm256_sub_ps(one, as_eff);
        let w_b = _mm256_mul_ps(inv_as, ab);
        let w_s = _mm256_mul_ps(as_eff, inv_ab);
        let w_m = _mm256_mul_ps(as_eff, ab);
        let ao = clamp01_pos_x8(_mm256_add_ps(as_eff, w_b));
        let p0 = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(w_b, cb[0]), _mm256_mul_ps(w_s, cs[0])),
            _mm256_mul_ps(w_m, bm[0]),
        );
        let p1 = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(w_b, cb[1]), _mm256_mul_ps(w_s, cs[1])),
            _mm256_mul_ps(w_m, bm[1]),
        );
        let p2 = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(w_b, cb[2]), _mm256_mul_ps(w_s, cs[2])),
            _mm256_mul_ps(w_m, bm[2]),
        );

        let (o0, o1, o2, oa) = if alpha == crate::SimdBlendAlpha::Premultiplied {
            (
                min2_x8(clamp01_pos_x8(p0), ao),
                min2_x8(clamp01_pos_x8(p1), ao),
                min2_x8(clamp01_pos_x8(p2), ao),
                ao,
            )
        } else if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(ao, one)) == 0xff {
            (
                clamp01_pos_x8(p0),
                clamp01_pos_x8(p1),
                clamp01_pos_x8(p2),
                ao,
            )
        } else {
            let ao_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(ao, zero);
            let safe_ao = sel_x8(ao_pos, ao, one);
            (
                sel_x8(ao_pos, clamp01_pos_x8(_mm256_div_ps(p0, safe_ao)), zero),
                sel_x8(ao_pos, clamp01_pos_x8(_mm256_div_ps(p1, safe_ao)), zero),
                sel_x8(ao_pos, clamp01_pos_x8(_mm256_div_ps(p2, safe_ao)), zero),
                sel_x8(ao_pos, ao, zero),
            )
        };

        store_rgba_soa_x8(
            d_chunk,
            sel_x8(active, o0, dr),
            sel_x8(active, o1, dg),
            sel_x8(active, o2, db),
            sel_x8(active, oa, da),
        );
    }

    #[target_feature(enable = "avx2")]
    fn blend_loop_x8<const MODE: u8>(
        d_chunks: &mut [[[f32; 4]; 8]],
        s_chunks: &[[[f32; 4]; 8]],
        m_chunks: Option<&[[f32; 8]]>,
        op: f32,
        alpha: crate::SimdBlendAlpha,
    ) {
        let op_v = _mm256_set1_ps(op);
        let zero = _mm256_setzero_ps();
        match m_chunks {
            Some(mc) => {
                for ((dc, sc), m) in d_chunks.iter_mut().zip(s_chunks.iter()).zip(mc.iter()) {
                    // SAFETY: `m` holds 8 contiguous readable `f32`s.
                    let mv = unsafe { _mm256_loadu_ps(m.as_ptr()) };
                    let eff = _mm256_mul_ps(op_v, sanitize_unit_x8(mv));
                    let eff_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(eff, zero);
                    if _mm256_movemask_ps(eff_pos) == 0 {
                        continue;
                    }
                    blend_chunk_x8::<MODE>(dc, sc, eff, eff_pos, alpha);
                }
            }
            None => {
                let all_on = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
                for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                    blend_chunk_x8::<MODE>(dc, sc, op_v, all_on, alpha);
                }
            }
        }
    }

    /// AVX2 implementation of [`crate::blend_mode_rgba_f32`].
    ///
    /// # Safety
    /// Caller must ensure AVX2 is supported.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn blend_mode_rgba_f32(
        dst: &mut [[f32; 4]],
        src: &[[f32; 4]],
        mask: Option<&[f32]>,
        params: &crate::SimdBlendParams,
    ) {
        use crate::SimdBlendMode as M;
        let mut n = dst.len().min(src.len());
        if let Some(m) = mask {
            n = n.min(m.len());
        }
        let op = scalar::blend_sanitize_unit(params.opacity);
        if n == 0 || op <= 0.0 {
            return;
        }
        let (dc, d_tail) = dst[..n].as_chunks_mut::<8>();
        let (sc, s_tail) = src[..n].as_chunks::<8>();
        let (mc, m_tail) = match mask {
            Some(m) => {
                let (c, t) = m[..n].as_chunks::<8>();
                (Some(c), Some(t))
            }
            None => (None, None),
        };
        let a = params.alpha;
        match params.mode {
            M::Normal => blend_loop_x8::<0>(dc, sc, mc, op, a),
            M::Multiply => blend_loop_x8::<1>(dc, sc, mc, op, a),
            M::Screen => blend_loop_x8::<2>(dc, sc, mc, op, a),
            M::Overlay => blend_loop_x8::<3>(dc, sc, mc, op, a),
            M::Darken => blend_loop_x8::<4>(dc, sc, mc, op, a),
            M::Lighten => blend_loop_x8::<5>(dc, sc, mc, op, a),
            M::ColorDodge => blend_loop_x8::<6>(dc, sc, mc, op, a),
            M::ColorBurn => blend_loop_x8::<7>(dc, sc, mc, op, a),
            M::HardLight => blend_loop_x8::<8>(dc, sc, mc, op, a),
            M::SoftLight => blend_loop_x8::<9>(dc, sc, mc, op, a),
            M::Difference => blend_loop_x8::<10>(dc, sc, mc, op, a),
            M::Exclusion => blend_loop_x8::<11>(dc, sc, mc, op, a),
            M::LinearDodge => blend_loop_x8::<12>(dc, sc, mc, op, a),
            M::LinearBurn => blend_loop_x8::<13>(dc, sc, mc, op, a),
            M::VividLight => blend_loop_x8::<14>(dc, sc, mc, op, a),
            M::LinearLight => blend_loop_x8::<15>(dc, sc, mc, op, a),
            M::PinLight => blend_loop_x8::<16>(dc, sc, mc, op, a),
            M::HardMix => blend_loop_x8::<17>(dc, sc, mc, op, a),
            M::Subtract => blend_loop_x8::<18>(dc, sc, mc, op, a),
            M::Divide => blend_loop_x8::<19>(dc, sc, mc, op, a),
            M::Hue => blend_loop_x8::<20>(dc, sc, mc, op, a),
            M::Saturation => blend_loop_x8::<21>(dc, sc, mc, op, a),
            M::Color => blend_loop_x8::<22>(dc, sc, mc, op, a),
            M::Luminosity => blend_loop_x8::<23>(dc, sc, mc, op, a),
        }
        if !d_tail.is_empty() {
            scalar::blend_mode_rgba_f32(d_tail, s_tail, m_tail, params);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn mask_falloff_x8(
        coord: __m256,
        edge0: __m256,
        inv_f: __m256,
        feathered: bool,
        smoothstep: bool,
        invert: bool,
    ) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let f = if feathered {
            let t = _mm256_mul_ps(_mm256_sub_ps(coord, edge0), inv_f);
            if smoothstep {
                smoothstep01_x8(t)
            } else {
                clamp01_pos_x8(t)
            }
        } else {
            sel_x8(
                _mm256_cmp_ps::<_CMP_LE_OQ>(coord, edge0),
                _mm256_setzero_ps(),
                one,
            )
        };
        if invert { f } else { _mm256_sub_ps(one, f) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn mask_ramp_out_x8(dist: __m256, tol: __m256, inv_s: __m256, feathered: bool) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        if feathered {
            _mm256_sub_ps(
                one,
                smoothstep01_x8(_mm256_mul_ps(_mm256_sub_ps(dist, tol), inv_s)),
            )
        } else {
            sel_x8(
                _mm256_cmp_ps::<_CMP_LE_OQ>(dist, tol),
                one,
                _mm256_setzero_ps(),
            )
        }
    }

    /// AVX2 implementation of [`crate::mask_eval_f32`].
    ///
    /// # Safety
    /// Caller must ensure AVX2 is supported.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn mask_eval_f32(out: &mut [f32], params: &crate::SimdMaskParams<'_>) {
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
                if !scalar::mask_x_fits_i32(x0, out.len()) {
                    scalar::mask_eval_f32(out, params);
                    return;
                }
                let (chunks, tail) = out.as_chunks_mut::<8>();
                let done = chunks.len() * 8;
                let half = _mm256_set1_ps(0.5);
                let sx = _mm256_set1_ps(start_x);
                let dx_v = _mm256_set1_ps(dir_x);
                let y_term = _mm256_set1_ps((((y as f32) + 0.5) - start_y) * dir_y);
                let e0 = _mm256_set1_ps(edge0);
                let feathered = inv_feather.is_finite() && inv_feather > 0.0;
                let inv_f = _mm256_set1_ps(inv_feather);
                let mut xi = _mm256_add_epi32(
                    _mm256_set1_epi32(x0 as i32),
                    _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                );
                let step = _mm256_set1_epi32(8);
                for chunk in chunks {
                    let px = _mm256_add_ps(_mm256_cvtepi32_ps(xi), half);
                    let t = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(px, sx), dx_v), y_term);
                    let v = mask_falloff_x8(t, e0, inv_f, feathered, smoothstep, invert);
                    // SAFETY: `chunk` holds 8 contiguous writable `f32`s.
                    unsafe { _mm256_storeu_ps(chunk.as_mut_ptr(), v) };
                    xi = _mm256_add_epi32(xi, step);
                }
                if !tail.is_empty() {
                    let tp = crate::SimdMaskParams::Linear {
                        x0: x0.wrapping_add(done as u32),
                        y,
                        start_x,
                        start_y,
                        dir_x,
                        dir_y,
                        edge0,
                        inv_feather,
                        smoothstep,
                        invert,
                    };
                    scalar::mask_eval_f32(tail, &tp);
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
                if !scalar::mask_x_fits_i32(x0, out.len()) {
                    scalar::mask_eval_f32(out, params);
                    return;
                }
                let (chunks, tail) = out.as_chunks_mut::<8>();
                let done = chunks.len() * 8;
                let half = _mm256_set1_ps(0.5);
                let cx = _mm256_set1_ps(center_x);
                let dy = ((y as f32) + 0.5) - center_y;
                let m00_v = _mm256_set1_ps(m00);
                let m10_v = _mm256_set1_ps(m10);
                let uy = _mm256_set1_ps(dy * m01);
                let vy = _mm256_set1_ps(dy * m11);
                let inner_v = _mm256_set1_ps(inner);
                let feathered = inv_feather.is_finite() && inv_feather > 0.0;
                let inv_f = _mm256_set1_ps(inv_feather);
                let mut xi = _mm256_add_epi32(
                    _mm256_set1_epi32(x0 as i32),
                    _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                );
                let step = _mm256_set1_epi32(8);
                for chunk in chunks {
                    let dx = _mm256_sub_ps(_mm256_add_ps(_mm256_cvtepi32_ps(xi), half), cx);
                    let u = _mm256_add_ps(_mm256_mul_ps(dx, m00_v), uy);
                    let v = _mm256_add_ps(_mm256_mul_ps(dx, m10_v), vy);
                    let r = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(u, u), _mm256_mul_ps(v, v)));
                    let out_v = mask_falloff_x8(r, inner_v, inv_f, feathered, smoothstep, invert);
                    // SAFETY: `chunk` holds 8 contiguous writable `f32`s.
                    unsafe { _mm256_storeu_ps(chunk.as_mut_ptr(), out_v) };
                    xi = _mm256_add_epi32(xi, step);
                }
                if !tail.is_empty() {
                    let tp = crate::SimdMaskParams::Radial {
                        x0: x0.wrapping_add(done as u32),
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
                    };
                    scalar::mask_eval_f32(tail, &tp);
                }
            }
            crate::SimdMaskParams::Luminosity {
                rgba,
                lo,
                hi,
                inv_feather,
                invert,
            } => {
                let n = out.len().min(rgba.len());
                let (o_chunks, o_tail) = out[..n].as_chunks_mut::<8>();
                let (s_chunks, s_tail) = rgba[..n].as_chunks::<8>();
                let lo_v = _mm256_set1_ps(lo);
                let hi_v = _mm256_set1_ps(hi);
                let feathered = inv_feather.is_finite() && inv_feather > 0.0;
                let inv_f = _mm256_set1_ps(inv_feather);
                let one = _mm256_set1_ps(1.0);
                let zero = _mm256_setzero_ps();
                for (oc, sc) in o_chunks.iter_mut().zip(s_chunks.iter()) {
                    let [r, g, b, _] = load_rgba_soa_x8(sc);
                    let y = max0_pos_x8(clamp_finite_x8(blend3_x8(
                        sanitize_finite_x8(r),
                        sanitize_finite_x8(g),
                        sanitize_finite_x8(b),
                        GRADE_LUMA_R,
                        GRADE_LUMA_G,
                        GRADE_LUMA_B,
                    )));
                    let v = if feathered {
                        let w_lo = _mm256_sub_ps(
                            one,
                            smoothstep01_x8(_mm256_mul_ps(_mm256_sub_ps(lo_v, y), inv_f)),
                        );
                        let w_hi = _mm256_sub_ps(
                            one,
                            smoothstep01_x8(_mm256_mul_ps(_mm256_sub_ps(y, hi_v), inv_f)),
                        );
                        _mm256_mul_ps(w_lo, w_hi)
                    } else {
                        let inside = _mm256_and_ps(
                            _mm256_cmp_ps::<_CMP_GE_OQ>(y, lo_v),
                            _mm256_cmp_ps::<_CMP_LE_OQ>(y, hi_v),
                        );
                        sel_x8(inside, one, zero)
                    };
                    let out_v = if invert { _mm256_sub_ps(one, v) } else { v };
                    // SAFETY: `oc` holds 8 contiguous writable `f32`s.
                    unsafe { _mm256_storeu_ps(oc.as_mut_ptr(), out_v) };
                }
                if !o_tail.is_empty() {
                    let tp = crate::SimdMaskParams::Luminosity {
                        rgba: s_tail,
                        lo,
                        hi,
                        inv_feather,
                        invert,
                    };
                    scalar::mask_eval_f32(o_tail, &tp);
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
                let n = out.len().min(rgba.len());
                let (o_chunks, o_tail) = out[..n].as_chunks_mut::<8>();
                let (s_chunks, s_tail) = rgba[..n].as_chunks::<8>();
                let tl = _mm256_set1_ps(target_l);
                let ta = _mm256_set1_ps(target_a);
                let tb = _mm256_set1_ps(target_b);
                let tc = _mm256_set1_ps(target_chroma);
                let toct = _mm256_set1_ps(target_oct);
                let dtol = _mm256_set1_ps(dist_tol);
                let ctol = _mm256_set1_ps(chroma_tol);
                let htol = _mm256_set1_ps(hue_tol_oct);
                let s_feath = inv_smooth.is_finite() && inv_smooth > 0.0;
                let h_feath = inv_hue_smooth_oct.is_finite() && inv_hue_smooth_oct > 0.0;
                let inv_s = _mm256_set1_ps(inv_smooth);
                let inv_hs = _mm256_set1_ps(inv_hue_smooth_oct);
                let one = _mm256_set1_ps(1.0);
                let zero = _mm256_setzero_ps();
                let four = _mm256_set1_ps(4.0);
                let eight = _mm256_set1_ps(8.0);
                let eps = _mm256_set1_ps(GRADE_HUE_NEUTRAL_EPS);
                for (oc, sc) in o_chunks.iter_mut().zip(s_chunks.iter()) {
                    let [r, g, b, _] = load_rgba_soa_x8(sc);
                    let [ok_l, ok_a, ok_b] = linear_srgb_to_oklab_x8([
                        sanitize_finite_x8(r),
                        sanitize_finite_x8(g),
                        sanitize_finite_x8(b),
                    ]);
                    let dl = _mm256_sub_ps(ok_l, tl);
                    let da = _mm256_sub_ps(ok_a, ta);
                    let db = _mm256_sub_ps(ok_b, tb);
                    let dist = _mm256_sqrt_ps(_mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(dl, dl), _mm256_mul_ps(da, da)),
                        _mm256_mul_ps(db, db),
                    ));
                    let chroma = _mm256_sqrt_ps(_mm256_add_ps(
                        _mm256_mul_ps(ok_a, ok_a),
                        _mm256_mul_ps(ok_b, ok_b),
                    ));
                    let dc = abs_x8(_mm256_sub_ps(chroma, tc));
                    let w_dist = mask_ramp_out_x8(dist, dtol, inv_s, s_feath);
                    let w_chroma = mask_ramp_out_x8(dc, ctol, inv_s, s_feath);
                    let w_hue = if use_hue {
                        let oct = atan2_octants_x8(ok_b, ok_a);
                        let raw = abs_x8(_mm256_sub_ps(oct, toct));
                        let dh = sel_x8(
                            _mm256_cmp_ps::<_CMP_GT_OQ>(raw, four),
                            _mm256_sub_ps(eight, raw),
                            raw,
                        );
                        let wh = mask_ramp_out_x8(dh, htol, inv_hs, h_feath);
                        sel_x8(_mm256_cmp_ps::<_CMP_GT_OQ>(chroma, eps), wh, zero)
                    } else {
                        one
                    };
                    let v = _mm256_mul_ps(_mm256_mul_ps(w_dist, w_chroma), w_hue);
                    let out_v = if invert { _mm256_sub_ps(one, v) } else { v };
                    // SAFETY: `oc` holds 8 contiguous writable `f32`s.
                    unsafe { _mm256_storeu_ps(oc.as_mut_ptr(), out_v) };
                }
                if !o_tail.is_empty() {
                    let tp = crate::SimdMaskParams::ColorRange {
                        rgba: s_tail,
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
                    };
                    scalar::mask_eval_f32(o_tail, &tp);
                }
            }
        }
    }
}

/// Strictly FMA-free AVX2 spatial row kernels (0-ULP bit-exact with `scalar`).
pub(crate) mod spatial_fx_kernels {
    use core::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_and_si256, _mm256_andnot_si256, _mm256_blend_ps,
        _mm256_castps_si256, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32,
        _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_or_si256,
        _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_si256, _mm256_storeu_ps,
    };

    use crate::scalar;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_px2(pair: &[[f32; 4]; 2]) -> __m256 {
        // SAFETY: `pair` is a valid reference to 8 contiguous `f32`s (32 bytes);
        // `_mm256_loadu_ps` permits arbitrary alignment.
        unsafe { _mm256_loadu_ps(pair.as_ptr().cast::<f32>()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_px2(pair: &mut [[f32; 4]; 2], v: __m256) {
        // SAFETY: `pair` is a valid exclusive reference to 8 contiguous `f32`s
        // (32 bytes); `_mm256_storeu_ps` permits arbitrary alignment.
        unsafe { _mm256_storeu_ps(pair.as_mut_ptr().cast::<f32>(), v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn canon_finite_x8(v: __m256) -> __m256 {
        let bits = _mm256_castps_si256(v);
        let abs = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff_ffff));
        let non_fin = _mm256_cmpgt_epi32(abs, _mm256_set1_epi32(0x7f7f_ffff));
        let is_zero = _mm256_cmpeq_epi32(abs, _mm256_setzero_si256());
        let bad = _mm256_or_si256(non_fin, is_zero);
        _mm256_castsi256_ps(_mm256_andnot_si256(bad, bits))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn cs_x8(a: __m256, b: __m256) -> (__m256, __m256) {
        (_mm256_min_ps(a, b), _mm256_max_ps(a, b))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn accum_sym_x8(acc: __m256, lo: __m256, hi: __m256, w: __m256) -> __m256 {
        _mm256_add_ps(acc, _mm256_mul_ps(_mm256_add_ps(lo, hi), w))
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn convolve_sym_h_rgba_f32(
        padded_src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        half_weights: &[f32],
    ) {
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
        if n == 0 {
            return;
        }
        let vw0 = _mm256_set1_ps(w0);
        let (dst_pairs, dst_tail) = dst[..n].as_chunks_mut::<2>();
        let (dst_quads, rem_pairs) = dst_pairs.as_chunks_mut::<4>();
        for (qi, out_q) in dst_quads.iter_mut().enumerate() {
            let x = qi * 8;
            let (cq, _) = padded_src[x + r..x + r + 8].as_chunks::<2>();
            let mut a0 = _mm256_mul_ps(load_px2(&cq[0]), vw0);
            let mut a1 = _mm256_mul_ps(load_px2(&cq[1]), vw0);
            let mut a2 = _mm256_mul_ps(load_px2(&cq[2]), vw0);
            let mut a3 = _mm256_mul_ps(load_px2(&cq[3]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = _mm256_set1_ps(w);
                let (lq, _) = padded_src[x + r - d..x + r - d + 8].as_chunks::<2>();
                let (hq, _) = padded_src[x + r + d..x + r + d + 8].as_chunks::<2>();
                a0 = accum_sym_x8(a0, load_px2(&lq[0]), load_px2(&hq[0]), vw);
                a1 = accum_sym_x8(a1, load_px2(&lq[1]), load_px2(&hq[1]), vw);
                a2 = accum_sym_x8(a2, load_px2(&lq[2]), load_px2(&hq[2]), vw);
                a3 = accum_sym_x8(a3, load_px2(&lq[3]), load_px2(&hq[3]), vw);
            }
            store_px2(&mut out_q[0], a0);
            store_px2(&mut out_q[1], a1);
            store_px2(&mut out_q[2], a2);
            store_px2(&mut out_q[3], a3);
        }
        let base_rem = dst_quads.len() * 8;
        for (pi, out_p) in rem_pairs.iter_mut().enumerate() {
            let x = base_rem + pi * 2;
            let (cp, _) = padded_src[x + r..x + r + 2].as_chunks::<2>();
            let mut acc = _mm256_mul_ps(load_px2(&cp[0]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = _mm256_set1_ps(w);
                let (lp, _) = padded_src[x + r - d..x + r - d + 2].as_chunks::<2>();
                let (hp, _) = padded_src[x + r + d..x + r + d + 2].as_chunks::<2>();
                acc = accum_sym_x8(acc, load_px2(&lp[0]), load_px2(&hp[0]), vw);
            }
            store_px2(out_p, acc);
        }
        if !dst_tail.is_empty() {
            let done = n - dst_tail.len();
            scalar::convolve_sym_h_rgba_f32(&padded_src[done..], dst_tail, half_weights);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn convolve_sym_v_rgba_f32(
        rows: &[[f32; 4]],
        stride: usize,
        dst: &mut [[f32; 4]],
        half_weights: &[f32],
    ) {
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
        let vw0 = _mm256_set1_ps(w0);
        let (dst_pairs, dst_tail) = dst[..n].as_chunks_mut::<2>();
        let (dst_quads, rem_pairs) = dst_pairs.as_chunks_mut::<4>();
        for (qi, out_q) in dst_quads.iter_mut().enumerate() {
            let x = qi * 8;
            let co = r * stride + x;
            let (cq, _) = rows[co..co + 8].as_chunks::<2>();
            let mut a0 = _mm256_mul_ps(load_px2(&cq[0]), vw0);
            let mut a1 = _mm256_mul_ps(load_px2(&cq[1]), vw0);
            let mut a2 = _mm256_mul_ps(load_px2(&cq[2]), vw0);
            let mut a3 = _mm256_mul_ps(load_px2(&cq[3]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = _mm256_set1_ps(w);
                let lo_o = (r - d) * stride + x;
                let hi_o = (r + d) * stride + x;
                let (lq, _) = rows[lo_o..lo_o + 8].as_chunks::<2>();
                let (hq, _) = rows[hi_o..hi_o + 8].as_chunks::<2>();
                a0 = accum_sym_x8(a0, load_px2(&lq[0]), load_px2(&hq[0]), vw);
                a1 = accum_sym_x8(a1, load_px2(&lq[1]), load_px2(&hq[1]), vw);
                a2 = accum_sym_x8(a2, load_px2(&lq[2]), load_px2(&hq[2]), vw);
                a3 = accum_sym_x8(a3, load_px2(&lq[3]), load_px2(&hq[3]), vw);
            }
            store_px2(&mut out_q[0], a0);
            store_px2(&mut out_q[1], a1);
            store_px2(&mut out_q[2], a2);
            store_px2(&mut out_q[3], a3);
        }
        let base_rem = dst_quads.len() * 8;
        for (pi, out_p) in rem_pairs.iter_mut().enumerate() {
            let x = base_rem + pi * 2;
            let co = r * stride + x;
            let (cp, _) = rows[co..co + 2].as_chunks::<2>();
            let mut acc = _mm256_mul_ps(load_px2(&cp[0]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = _mm256_set1_ps(w);
                let lo_o = (r - d) * stride + x;
                let hi_o = (r + d) * stride + x;
                let (lp, _) = rows[lo_o..lo_o + 2].as_chunks::<2>();
                let (hp, _) = rows[hi_o..hi_o + 2].as_chunks::<2>();
                acc = accum_sym_x8(acc, load_px2(&lp[0]), load_px2(&hp[0]), vw);
            }
            store_px2(out_p, acc);
        }
        if !dst_tail.is_empty() {
            let done = n - dst_tail.len();
            scalar::convolve_sym_v_rgba_f32(&rows[done..], stride, dst_tail, half_weights);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn median3x3_row_rgba_f32(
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
        if n == 0 {
            return;
        }
        let (dst_pairs, dst_tail) = dst[..n].as_chunks_mut::<2>();
        let np = dst_pairs.len() * 2;
        let (p00, _) = r0[..np].as_chunks::<2>();
        let (p01, _) = r0[1..1 + np].as_chunks::<2>();
        let (p02, _) = r0[2..2 + np].as_chunks::<2>();
        let (p10, _) = r1[..np].as_chunks::<2>();
        let (p11, _) = r1[1..1 + np].as_chunks::<2>();
        let (p12, _) = r1[2..2 + np].as_chunks::<2>();
        let (p20, _) = r2[..np].as_chunks::<2>();
        let (p21, _) = r2[1..1 + np].as_chunks::<2>();
        let (p22, _) = r2[2..2 + np].as_chunks::<2>();

        for (i, out_p) in dst_pairs.iter_mut().enumerate() {
            let center_raw = load_px2(&p11[i]);
            let (a0, a1) = cs_x8(
                canon_finite_x8(load_px2(&p00[i])),
                canon_finite_x8(load_px2(&p01[i])),
            );
            let (a1, a2) = cs_x8(a1, canon_finite_x8(load_px2(&p02[i])));
            let (a0, a1) = cs_x8(a0, a1);

            let (b0, b1) = cs_x8(
                canon_finite_x8(load_px2(&p10[i])),
                canon_finite_x8(center_raw),
            );
            let (b1, b2) = cs_x8(b1, canon_finite_x8(load_px2(&p12[i])));
            let (b0, b1) = cs_x8(b0, b1);

            let (c0, c1) = cs_x8(
                canon_finite_x8(load_px2(&p20[i])),
                canon_finite_x8(load_px2(&p21[i])),
            );
            let (c1, c2) = cs_x8(c1, canon_finite_x8(load_px2(&p22[i])));
            let (c0, c1) = cs_x8(c0, c1);

            let m0 = _mm256_max_ps(_mm256_max_ps(a0, b0), c0);
            let m2 = _mm256_min_ps(_mm256_min_ps(a2, b2), c2);
            let (d0, d1) = cs_x8(a1, b1);
            let d1 = _mm256_min_ps(d1, c1);
            let m1 = _mm256_max_ps(d0, d1);

            let (e0, e1) = cs_x8(m0, m1);
            let e1 = _mm256_min_ps(e1, m2);
            let med = _mm256_max_ps(e0, e1);
            store_px2(out_p, _mm256_blend_ps::<0b1000_1000>(med, center_raw));
        }
        if !dst_tail.is_empty() {
            scalar::median3x3_row_rgba_f32(&r0[np..], &r1[np..], &r2[np..], dst_tail);
        }
    }
}

/// Strictly FMA-free AVX2 vector dot-product kernels (0-ULP bit-exact with `scalar`).
pub(crate) mod vector_kernels {
    use core::arch::x86_64::{
        __m256, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps,
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_setzero_ps,
    };

    use crate::scalar::dot_canon_nan;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_f32x8(chunk: &[f32; 8]) -> __m256 {
        // SAFETY: `chunk` references 8 contiguous valid `f32`s (32 bytes);
        // `_mm256_loadu_ps` permits arbitrary alignment.
        unsafe { _mm256_loadu_ps(chunk.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_f32x16(chunk: &[f32; 16]) -> (__m256, __m256) {
        let ptr = chunk.as_ptr();
        // SAFETY: `chunk` references 16 contiguous valid `f32`s (64 bytes), so
        // `ptr` and `ptr.add(8)` each cover 8 in-bounds `f32`s; `_mm256_loadu_ps`
        // permits arbitrary alignment.
        unsafe { (_mm256_loadu_ps(ptr), _mm256_loadu_ps(ptr.add(8))) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn finish_dot_x8(s8: __m256, a_tail: &[f32], b_tail: &[f32]) -> f32 {
        let lo = _mm256_castps256_ps128(s8);
        let hi = _mm256_extractf128_ps::<1>(s8);
        let s4 = _mm_add_ps(lo, hi);
        // Exact `(s[0] + s[1]) + (s[2] + s[3])` ordering.
        let shuf = _mm_movehdup_ps(s4);
        let pairs = _mm_add_ps(s4, shuf);
        let upper = _mm_movehl_ps(shuf, pairs);
        let mut sum = _mm_cvtss_f32(_mm_add_ss(pairs, upper));
        for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
            sum += x * y;
        }
        dot_canon_nan(sum)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (a16, a_rem) = a[..n].as_chunks::<16>();
        let (b16, b_rem) = b[..n].as_chunks::<16>();

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        for (x, y) in a16.iter().zip(b16.iter()) {
            let (x0, x1) = load_f32x16(x);
            let (y0, y1) = load_f32x16(y);
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(x0, y0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(x1, y1));
        }

        let mut s8 = _mm256_add_ps(acc0, acc1);
        let (a8, a_tail) = a_rem.as_chunks::<8>();
        let (b8, b_tail) = b_rem.as_chunks::<8>();
        if let (Some(x), Some(y)) = (a8.first(), b8.first()) {
            s8 = _mm256_add_ps(s8, _mm256_mul_ps(load_f32x8(x), load_f32x8(y)));
        }
        finish_dot_x8(s8, a_tail, b_tail)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn cosine_dot_f32_batch(query: &[f32], matrix: &[f32], out: &mut [f32]) {
        if out.is_empty() {
            return;
        }
        let dim = query.len();
        if dim == 0 {
            out.fill(0.0);
            return;
        }
        let rows = out.len().min(matrix.len() / dim);
        let (q16, q_rem) = query.as_chunks::<16>();
        let (q8, q_tail) = q_rem.as_chunks::<8>();
        let q8_first = q8.first().map(|c| load_f32x8(c));
        let n16 = q16.len();

        let (out4, out_tail) = out[..rows].as_chunks_mut::<4>();
        let stride4 = dim * 4;
        for (gi, dst4) in out4.iter_mut().enumerate() {
            let base = gi * stride4;
            let (r0_16, r0_rem) = matrix[base..base + dim].as_chunks::<16>();
            let (r1_16, r1_rem) = matrix[base + dim..base + 2 * dim].as_chunks::<16>();
            let (r2_16, r2_rem) = matrix[base + 2 * dim..base + 3 * dim].as_chunks::<16>();
            let (r3_16, r3_rem) = matrix[base + 3 * dim..base + stride4].as_chunks::<16>();

            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a30 = _mm256_setzero_ps();
            let mut a31 = _mm256_setzero_ps();

            for i in 0..n16 {
                let (q0, q1) = load_f32x16(&q16[i]);
                let (x00, x01) = load_f32x16(&r0_16[i]);
                let (x10, x11) = load_f32x16(&r1_16[i]);
                let (x20, x21) = load_f32x16(&r2_16[i]);
                let (x30, x31) = load_f32x16(&r3_16[i]);
                a00 = _mm256_add_ps(a00, _mm256_mul_ps(q0, x00));
                a01 = _mm256_add_ps(a01, _mm256_mul_ps(q1, x01));
                a10 = _mm256_add_ps(a10, _mm256_mul_ps(q0, x10));
                a11 = _mm256_add_ps(a11, _mm256_mul_ps(q1, x11));
                a20 = _mm256_add_ps(a20, _mm256_mul_ps(q0, x20));
                a21 = _mm256_add_ps(a21, _mm256_mul_ps(q1, x21));
                a30 = _mm256_add_ps(a30, _mm256_mul_ps(q0, x30));
                a31 = _mm256_add_ps(a31, _mm256_mul_ps(q1, x31));
            }

            let mut s0 = _mm256_add_ps(a00, a01);
            let mut s1 = _mm256_add_ps(a10, a11);
            let mut s2 = _mm256_add_ps(a20, a21);
            let mut s3 = _mm256_add_ps(a30, a31);

            let (r0_8, r0_t) = r0_rem.as_chunks::<8>();
            let (r1_8, r1_t) = r1_rem.as_chunks::<8>();
            let (r2_8, r2_t) = r2_rem.as_chunks::<8>();
            let (r3_8, r3_t) = r3_rem.as_chunks::<8>();
            if let (Some(qv), Some(y0), Some(y1), Some(y2), Some(y3)) = (
                q8_first,
                r0_8.first(),
                r1_8.first(),
                r2_8.first(),
                r3_8.first(),
            ) {
                s0 = _mm256_add_ps(s0, _mm256_mul_ps(qv, load_f32x8(y0)));
                s1 = _mm256_add_ps(s1, _mm256_mul_ps(qv, load_f32x8(y1)));
                s2 = _mm256_add_ps(s2, _mm256_mul_ps(qv, load_f32x8(y2)));
                s3 = _mm256_add_ps(s3, _mm256_mul_ps(qv, load_f32x8(y3)));
            }

            dst4[0] = finish_dot_x8(s0, q_tail, r0_t);
            dst4[1] = finish_dot_x8(s1, q_tail, r1_t);
            dst4[2] = finish_dot_x8(s2, q_tail, r2_t);
            dst4[3] = finish_dot_x8(s3, q_tail, r3_t);
        }

        let tail_base = out4.len() * stride4;
        for (ri, dst) in out_tail.iter_mut().enumerate() {
            let start = tail_base + ri * dim;
            // SAFETY: caller guarantees AVX2 is enabled (same `#[target_feature]`).
            *dst = unsafe { dot_f32(query, &matrix[start..start + dim]) };
        }
    }
}
