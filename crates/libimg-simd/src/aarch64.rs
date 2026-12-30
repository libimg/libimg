//! `aarch64` NEON 128-bit SIMD, ARMv8.2 `fp16` / `dotprod`, and ARMv8 CRC-32 kernels.
//!
//! Callers verify runtime feature availability via `std::arch::is_aarch64_feature_detected!`
//! before entering each tier:
//! - `"neon"` for baseline `#[target_feature(enable = "neon")]` routines (tuned with 4-wide
//!   ILP and 128-byte cacheline unrolling for wide out-of-order `aarch64` cores),
//! - `"neon"` + `"fp16"` for `exr_f16_to_f32_bits_fp16`, `exr_f32_to_f16_bits_fp16`, and
//!   `exr_dwa_idct_8x8_f16_fp16` (`fcvtl`/`fcvtl2`/`fcvtn`/`fcvtn2` via `core::arch::asm!`
//!   because `stdarch_neon_f16` is unstable prior to Rust 1.94+ and workspace MSRV is 1.90),
//! - `"neon"` + `"dotprod"` for `adler32_update_dotprod` (`udot` via `core::arch::asm!`
//!   because `stdarch_neon_dotprod` is unstable on Rust 1.90–1.93),
//! - `"crc"` for `crc32_update` (`#[target_feature(enable = "crc")]`).

use core::arch::aarch64::*;

use crate::scalar::{
    self, ADLER_MOD, ADLER_NMAX, AV1_IADST8_OUT, AV1_IADST16_OUT, DWA_CSC_CB_B, DWA_CSC_CB_G,
    DWA_CSC_CR_G, DWA_CSC_CR_R, DWA_IDCT_A, DWA_IDCT_B, DWA_IDCT_C, DWA_IDCT_D, DWA_IDCT_DC_SCALE,
    DWA_IDCT_E, DWA_IDCT_F, DWA_IDCT_G, INV_255, INV_SRGB_SLOPE, JPEG_F32_C2_NC6, JPEG_F32_C6,
    JPEG_F32_NC2_NC6, JPEG_F32_T0, JPEG_F32_T1, JPEG_F32_T2, JPEG_F32_T3, JPEG_F32_Z1, JPEG_F32_Z2,
    JPEG_F32_Z3, JPEG_F32_Z4, JPEG_F32_Z5, L2S_POLY, LINEAR_TO_SRGB_KNEE, S2L_POLY, SRGB_OFFSET,
    SRGB_SLOPE, SRGB_TO_LINEAR_KNEE, VP8_B_BIAS, VP8_COSPI8SQRT2MINUS1, VP8_G_BIAS, VP8_R_BIAS,
    VP8_SINPI8SQRT2, VP8_UB_COEFF, VP8_UG_COEFF, VP8_VG_COEFF, VP8_VR_COEFF, VP8_Y_COEFF, av1_brev,
    av1_cdef_valid, av1_cos128, av1_inv_1d_i16, av1_lpf_radius, av1_lpf_sample_u8, av1_rect_fits,
    av1_sin128, av1_tx_valid, bayer_mhc_min_width, is_symmetric_odd, paeth_predict,
    vp8_yuv_to_rgb_px,
};
use crate::{
    Av1CdefParams, Av1InvTxParams, Av1LpfParams, Av1SmoothMode, Av1Tx1d, Av1Yuv8Params,
    BayerRowPhase, SimdBorder,
};

/// Quantize 4 `f32` lanes into 4 `u32` lanes in `0..=255` with `[0.0, 1.0]` clamping,
/// `NaN -> 0`, and ties-away-from-zero rounding (`vcvtaq_u32_f32`).
#[target_feature(enable = "neon")]
#[inline]
fn quantize_unorm8_x4(v: float32x4_t) -> uint32x4_t {
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    // Ordered `vcgtq_f32` (`FCMGT`) is false for quiet NaN, signaling NaN, and `<= 0.0`,
    // mapping all of them to `0.0` before clamping the upper bound to `1.0` (whereas
    // `vmaxnmq_f32` quiet-propagates sNaN and would let outer `vminnmq_f32` return `1.0`).
    let clamped = vminq_f32(vbslq_f32(vcgtq_f32(v, zero), v, zero), one);
    let scaled = vmulq_n_f32(clamped, 255.0);
    vcvtaq_u32_f32(scaled)
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn rgba_u8_to_f32(src: &[u8], dst: &mut [[f32; 4]]) {
    let n = dst.len().min(src.len() / 4);
    let inv = vdupq_n_f32(INV_255);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    let mut i = 0usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= src.len() / 4` and `n <= dst.len()`, so 16 readable bytes exist
        // at `src_ptr + i * 4` and 16 writable `f32`s exist at `dst_ptr + i * 4`.
        unsafe {
            let b = vld1q_u8(src_ptr.add(i * 4));
            let lo16 = vmovl_u8(vget_low_u8(b));
            let hi16 = vmovl_u8(vget_high_u8(b));
            let out = dst_ptr.add(i * 4);
            vst1q_f32(
                out,
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), inv),
            );
            vst1q_f32(
                out.add(4),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), inv),
            );
            vst1q_f32(
                out.add(8),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), inv),
            );
            vst1q_f32(
                out.add(12),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), inv),
            );
        }
        i += 4;
    }

    if i < n {
        scalar::rgba_u8_to_f32(&src[i * 4..n * 4], &mut dst[i..n]);
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn rgb_u8_to_rgba_f32(src: &[u8], dst: &mut [[f32; 4]]) {
    let n = dst.len().min(src.len() / 3);
    let inv = vdupq_n_f32(INV_255);
    let one = vdupq_n_f32(1.0);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= src.len() / 3` and `n <= dst.len()`, so `vld3_u8` reads exactly
        // 24 in-bounds bytes at `src_ptr + i * 3` and each `vst4q_f32` writes 16 in-bounds `f32`s.
        unsafe {
            let rgb = vld3_u8(src_ptr.add(i * 3));
            let r16 = vmovl_u8(rgb.0);
            let g16 = vmovl_u8(rgb.1);
            let b16 = vmovl_u8(rgb.2);

            let lo = float32x4x4_t(
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), inv),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), inv),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), inv),
                one,
            );
            let hi = float32x4x4_t(
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), inv),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), inv),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), inv),
                one,
            );

            let out = dst_ptr.add(i * 4);
            vst4q_f32(out, lo);
            vst4q_f32(out.add(16), hi);
        }
        i += 8;
    }

    if i < n {
        scalar::rgb_u8_to_rgba_f32(&src[i * 3..n * 3], &mut dst[i..n]);
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn rgba_f32_to_u8(src: &[[f32; 4]], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 4);
    let src_ptr = src.as_ptr().cast::<f32>();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= src.len()` and `n <= dst.len() / 4`, so 16 readable `f32`s and
        // 16 writable bytes exist at offset `i * 4`.
        unsafe {
            let inp = src_ptr.add(i * 4);
            let q0 = quantize_unorm8_x4(vld1q_f32(inp));
            let q1 = quantize_unorm8_x4(vld1q_f32(inp.add(4)));
            let q2 = quantize_unorm8_x4(vld1q_f32(inp.add(8)));
            let q3 = quantize_unorm8_x4(vld1q_f32(inp.add(12)));
            let p01 = vcombine_u16(vqmovn_u32(q0), vqmovn_u32(q1));
            let p23 = vcombine_u16(vqmovn_u32(q2), vqmovn_u32(q3));
            let bytes = vcombine_u8(vqmovn_u16(p01), vqmovn_u16(p23));
            vst1q_u8(dst_ptr.add(i * 4), bytes);
        }
        i += 4;
    }

    if i < n {
        scalar::rgba_f32_to_u8(&src[i..n], &mut dst[i * 4..n * 4]);
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn rgba_f32_to_rgb_u8(src: &[[f32; 4]], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 3);
    let src_ptr = src.as_ptr().cast::<f32>();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= src.len()` and `n <= dst.len() / 3`, so 32 readable `f32`s exist
        // at `src_ptr + i * 4` and `vst3_u8` writes exactly 24 in-bounds bytes at `dst_ptr + i * 3`.
        unsafe {
            let lo = vld4q_f32(src_ptr.add(i * 4));
            let hi = vld4q_f32(src_ptr.add(i * 4 + 16));
            let r16 = vcombine_u16(
                vqmovn_u32(quantize_unorm8_x4(lo.0)),
                vqmovn_u32(quantize_unorm8_x4(hi.0)),
            );
            let g16 = vcombine_u16(
                vqmovn_u32(quantize_unorm8_x4(lo.1)),
                vqmovn_u32(quantize_unorm8_x4(hi.1)),
            );
            let b16 = vcombine_u16(
                vqmovn_u32(quantize_unorm8_x4(lo.2)),
                vqmovn_u32(quantize_unorm8_x4(hi.2)),
            );
            let rgb = uint8x8x3_t(vqmovn_u16(r16), vqmovn_u16(g16), vqmovn_u16(b16));
            vst3_u8(dst_ptr.add(i * 3), rgb);
        }
        i += 8;
    }

    if i < n {
        scalar::rgba_f32_to_rgb_u8(&src[i..n], &mut dst[i * 3..n * 3]);
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn gain_bias_rgba_f32(pixels: &mut [[f32; 4]], gain: [f32; 4], bias: [f32; 4]) {
    // SAFETY: `gain` and `bias` are stack arrays of exactly 4 `f32`s.
    let (g, b) = unsafe { (vld1q_f32(gain.as_ptr()), vld1q_f32(bias.as_ptr())) };
    let ptr = pixels.as_mut_ptr().cast::<f32>();
    let n = pixels.len();
    let mut i = 0usize;

    // 8 RGBA f32 pixels = 128 bytes (one full Apple Silicon cacheline, 4-wide NEON ILP).
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n == pixels.len()`, so 32 `f32`s are in bounds at `ptr + i * 4`.
        unsafe {
            let p = ptr.add(i * 4);
            let v0 = vld1q_f32(p);
            let v1 = vld1q_f32(p.add(4));
            let v2 = vld1q_f32(p.add(8));
            let v3 = vld1q_f32(p.add(12));
            let v4 = vld1q_f32(p.add(16));
            let v5 = vld1q_f32(p.add(20));
            let v6 = vld1q_f32(p.add(24));
            let v7 = vld1q_f32(p.add(28));
            vst1q_f32(p, vfmaq_f32(b, v0, g));
            vst1q_f32(p.add(4), vfmaq_f32(b, v1, g));
            vst1q_f32(p.add(8), vfmaq_f32(b, v2, g));
            vst1q_f32(p.add(12), vfmaq_f32(b, v3, g));
            vst1q_f32(p.add(16), vfmaq_f32(b, v4, g));
            vst1q_f32(p.add(20), vfmaq_f32(b, v5, g));
            vst1q_f32(p.add(24), vfmaq_f32(b, v6, g));
            vst1q_f32(p.add(28), vfmaq_f32(b, v7, g));
        }
        i += 8;
    }

    if i + 4 <= n {
        // SAFETY: `i + 4 <= n == pixels.len()`, so 16 `f32`s are in bounds at `ptr + i * 4`.
        unsafe {
            let p = ptr.add(i * 4);
            vst1q_f32(p, vfmaq_f32(b, vld1q_f32(p), g));
            vst1q_f32(p.add(4), vfmaq_f32(b, vld1q_f32(p.add(4)), g));
            vst1q_f32(p.add(8), vfmaq_f32(b, vld1q_f32(p.add(8)), g));
            vst1q_f32(p.add(12), vfmaq_f32(b, vld1q_f32(p.add(12)), g));
        }
        i += 4;
    }

    while i < n {
        // SAFETY: `i < n == pixels.len()`, so 4 `f32`s are in bounds at `ptr + i * 4`.
        unsafe {
            let p = ptr.add(i * 4);
            vst1q_f32(p, vfmaq_f32(b, vld1q_f32(p), g));
        }
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn color_matrix_3x3_rgba_f32(pixels: &mut [[f32; 4]], matrix: [[f32; 3]; 3]) {
    let col0_arr = [matrix[0][0], matrix[1][0], matrix[2][0], 0.0];
    let col1_arr = [matrix[0][1], matrix[1][1], matrix[2][1], 0.0];
    let col2_arr = [matrix[0][2], matrix[1][2], matrix[2][2], 0.0];
    // SAFETY: Each `col*_arr` is a stack array of 4 `f32`s.
    let (c0, c1, c2) = unsafe {
        (
            vld1q_f32(col0_arr.as_ptr()),
            vld1q_f32(col1_arr.as_ptr()),
            vld1q_f32(col2_arr.as_ptr()),
        )
    };
    let ptr = pixels.as_mut_ptr().cast::<f32>();
    let n = pixels.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n == pixels.len()`, so 16 `f32`s are in bounds at `ptr + i * 4`.
        unsafe {
            let p = ptr.add(i * 4);
            let v0 = vld1q_f32(p);
            let v1 = vld1q_f32(p.add(4));
            let v2 = vld1q_f32(p.add(8));
            let v3 = vld1q_f32(p.add(12));
            let a0 = vmulq_laneq_f32::<0>(c0, v0);
            let a1 = vmulq_laneq_f32::<0>(c0, v1);
            let a2 = vmulq_laneq_f32::<0>(c0, v2);
            let a3 = vmulq_laneq_f32::<0>(c0, v3);
            let a0 = vfmaq_laneq_f32::<1>(a0, c1, v0);
            let a1 = vfmaq_laneq_f32::<1>(a1, c1, v1);
            let a2 = vfmaq_laneq_f32::<1>(a2, c1, v2);
            let a3 = vfmaq_laneq_f32::<1>(a3, c1, v3);
            let a0 = vfmaq_laneq_f32::<2>(a0, c2, v0);
            let a1 = vfmaq_laneq_f32::<2>(a1, c2, v1);
            let a2 = vfmaq_laneq_f32::<2>(a2, c2, v2);
            let a3 = vfmaq_laneq_f32::<2>(a3, c2, v3);
            vst1q_f32(p, vcopyq_laneq_f32::<3, 3>(a0, v0));
            vst1q_f32(p.add(4), vcopyq_laneq_f32::<3, 3>(a1, v1));
            vst1q_f32(p.add(8), vcopyq_laneq_f32::<3, 3>(a2, v2));
            vst1q_f32(p.add(12), vcopyq_laneq_f32::<3, 3>(a3, v3));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n == pixels.len()`, so 4 `f32`s are in bounds at `ptr + i * 4`.
        unsafe {
            let p = ptr.add(i * 4);
            let v = vld1q_f32(p);
            let rgb = vfmaq_laneq_f32::<2>(
                vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(c0, v), c1, v),
                c2,
                v,
            );
            vst1q_f32(p, vcopyq_laneq_f32::<3, 3>(rgb, v));
        }
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn affine_4x4_rgba_f32(
    pixels: &mut [[f32; 4]],
    matrix: [[f32; 4]; 4],
    bias: [f32; 4],
) {
    let col0_arr = [matrix[0][0], matrix[1][0], matrix[2][0], matrix[3][0]];
    let col1_arr = [matrix[0][1], matrix[1][1], matrix[2][1], matrix[3][1]];
    let col2_arr = [matrix[0][2], matrix[1][2], matrix[2][2], matrix[3][2]];
    let col3_arr = [matrix[0][3], matrix[1][3], matrix[2][3], matrix[3][3]];
    // SAFETY: Each `col*_arr` and `bias` holds 4 `f32`s.
    let (c0, c1, c2, c3, bv) = unsafe {
        (
            vld1q_f32(col0_arr.as_ptr()),
            vld1q_f32(col1_arr.as_ptr()),
            vld1q_f32(col2_arr.as_ptr()),
            vld1q_f32(col3_arr.as_ptr()),
            vld1q_f32(bias.as_ptr()),
        )
    };
    let ptr = pixels.as_mut_ptr().cast::<f32>();
    let n = pixels.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n == pixels.len()`, so 16 `f32`s are in bounds at `ptr + i * 4`.
        unsafe {
            let p = ptr.add(i * 4);
            let v0 = vld1q_f32(p);
            let v1 = vld1q_f32(p.add(4));
            let v2 = vld1q_f32(p.add(8));
            let v3 = vld1q_f32(p.add(12));
            let a0 = vfmaq_laneq_f32::<0>(bv, c0, v0);
            let a1 = vfmaq_laneq_f32::<0>(bv, c0, v1);
            let a2 = vfmaq_laneq_f32::<0>(bv, c0, v2);
            let a3 = vfmaq_laneq_f32::<0>(bv, c0, v3);
            let a0 = vfmaq_laneq_f32::<1>(a0, c1, v0);
            let a1 = vfmaq_laneq_f32::<1>(a1, c1, v1);
            let a2 = vfmaq_laneq_f32::<1>(a2, c1, v2);
            let a3 = vfmaq_laneq_f32::<1>(a3, c1, v3);
            let a0 = vfmaq_laneq_f32::<2>(a0, c2, v0);
            let a1 = vfmaq_laneq_f32::<2>(a1, c2, v1);
            let a2 = vfmaq_laneq_f32::<2>(a2, c2, v2);
            let a3 = vfmaq_laneq_f32::<2>(a3, c2, v3);
            vst1q_f32(p, vfmaq_laneq_f32::<3>(a0, c3, v0));
            vst1q_f32(p.add(4), vfmaq_laneq_f32::<3>(a1, c3, v1));
            vst1q_f32(p.add(8), vfmaq_laneq_f32::<3>(a2, c3, v2));
            vst1q_f32(p.add(12), vfmaq_laneq_f32::<3>(a3, c3, v3));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n == pixels.len()`, so 4 `f32`s are in bounds at `ptr + i * 4`.
        unsafe {
            let p = ptr.add(i * 4);
            let v = vld1q_f32(p);
            let acc = vfmaq_laneq_f32::<0>(bv, c0, v);
            let acc = vfmaq_laneq_f32::<1>(acc, c1, v);
            let acc = vfmaq_laneq_f32::<2>(acc, c2, v);
            let acc = vfmaq_laneq_f32::<3>(acc, c3, v);
            vst1q_f32(p, acc);
        }
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn masked_lerp_rgba_f32(dst: &mut [[f32; 4]], src: &[[f32; 4]], alpha: &[f32]) {
    let n = dst.len().min(src.len()).min(alpha.len());
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    let src_ptr = src.as_ptr().cast::<f32>();
    let alpha_ptr = alpha.as_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= min(dst.len(), src.len(), alpha.len())`, so 4 `f32`s in `alpha`
        // and 16 `f32`s in `dst`/`src` are in bounds.
        unsafe {
            let av = vld1q_f32(alpha_ptr.add(i));
            let take_src = vcgeq_f32(av, one);
            // `vcgtq_f32(av, 0.0)` is all-1s iff `a > 0.0` (false on `<= 0.0` and NaN), keeping
            // `d` bit-identically on `a <= 0.0` and NaN.
            let gt_zero = vcgtq_f32(av, zero);
            let dp = dst_ptr.add(i * 4);
            let sp = src_ptr.add(i * 4);
            let (d0, s0) = (vld1q_f32(dp), vld1q_f32(sp));
            let (d1, s1) = (vld1q_f32(dp.add(4)), vld1q_f32(sp.add(4)));
            let (d2, s2) = (vld1q_f32(dp.add(8)), vld1q_f32(sp.add(8)));
            let (d3, s3) = (vld1q_f32(dp.add(12)), vld1q_f32(sp.add(12)));
            let l0 = vfmaq_laneq_f32::<0>(d0, vsubq_f32(s0, d0), av);
            let l1 = vfmaq_laneq_f32::<1>(d1, vsubq_f32(s1, d1), av);
            let l2 = vfmaq_laneq_f32::<2>(d2, vsubq_f32(s2, d2), av);
            let l3 = vfmaq_laneq_f32::<3>(d3, vsubq_f32(s3, d3), av);
            let o0 = vbslq_f32(
                vdupq_laneq_u32::<0>(gt_zero),
                vbslq_f32(vdupq_laneq_u32::<0>(take_src), s0, l0),
                d0,
            );
            let o1 = vbslq_f32(
                vdupq_laneq_u32::<1>(gt_zero),
                vbslq_f32(vdupq_laneq_u32::<1>(take_src), s1, l1),
                d1,
            );
            let o2 = vbslq_f32(
                vdupq_laneq_u32::<2>(gt_zero),
                vbslq_f32(vdupq_laneq_u32::<2>(take_src), s2, l2),
                d2,
            );
            let o3 = vbslq_f32(
                vdupq_laneq_u32::<3>(gt_zero),
                vbslq_f32(vdupq_laneq_u32::<3>(take_src), s3, l3),
                d3,
            );
            vst1q_f32(dp, o0);
            vst1q_f32(dp.add(4), o1);
            vst1q_f32(dp.add(8), o2);
            vst1q_f32(dp.add(12), o3);
        }
        i += 4;
    }

    for (j, &av) in alpha[i..n].iter().enumerate() {
        let idx = i + j;
        let a = vdupq_n_f32(av);
        // SAFETY: `idx < n <= dst.len().min(src.len())`, so 4 `f32`s are in bounds at `idx * 4`.
        unsafe {
            let dp = dst_ptr.add(idx * 4);
            let sp = src_ptr.add(idx * 4);
            let d = vld1q_f32(dp);
            let s = vld1q_f32(sp);
            let lerp = vfmaq_f32(d, a, vsubq_f32(s, d));
            let take_src = vcgeq_f32(a, one);
            let gt_zero = vcgtq_f32(a, zero);
            let out = vbslq_f32(gt_zero, vbslq_f32(take_src, s, lerp), d);
            vst1q_f32(dp, out);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn alpha_u8_to_f32_scan(src: &[u8], dst: &mut [f32]) -> (bool, bool) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return (true, true);
    }
    let inv = vdupq_n_f32(INV_255);
    let mut or_vec = vdupq_n_u8(0);
    let mut and_vec = vdupq_n_u8(u8::MAX);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= src.len().min(dst.len())`, so 16 readable bytes and 16
        // writable `f32`s are in bounds at `i`.
        unsafe {
            let b = vld1q_u8(src_ptr.add(i));
            or_vec = vorrq_u8(or_vec, b);
            and_vec = vandq_u8(and_vec, b);

            let lo16 = vmovl_u8(vget_low_u8(b));
            let hi16 = vmovl_u8(vget_high_u8(b));
            let out = dst_ptr.add(i);
            vst1q_f32(
                out,
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), inv),
            );
            vst1q_f32(
                out.add(4),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), inv),
            );
            vst1q_f32(
                out.add(8),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), inv),
            );
            vst1q_f32(
                out.add(12),
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), inv),
            );
        }
        i += 16;
    }

    let mut all_zero = vmaxvq_u8(or_vec) == 0;
    let mut all_max = vminvq_u8(and_vec) == u8::MAX;

    if i < n {
        let (tz, tm) = scalar::alpha_u8_to_f32_scan(&src[i..n], &mut dst[i..n]);
        all_zero &= tz;
        all_max &= tm;
    }
    (all_zero, all_max)
}

#[target_feature(enable = "neon")]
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
            let mut acc = vdupq_n_f32(0.0);
            let xi = x as isize;
            for (ki, &wk) in kernel.iter().enumerate() {
                let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
                // SAFETY: `sx < src_len`.
                let px = unsafe { vld1q_f32(src_ptr.add(sx * 4)) };
                acc = vfmaq_n_f32(acc, px, wk);
            }
            // SAFETY: `x < n <= dst_row.len()`.
            unsafe { vst1q_f32(dst_ptr.add(x * 4), acc) };
        }
        return;
    }

    let interior_end = n.min(src_len - right);

    for x in 0..left {
        let mut acc = vdupq_n_f32(0.0);
        let xi = x as isize;
        for (ki, &wk) in kernel.iter().enumerate() {
            let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
            // SAFETY: `sx < src_len`.
            let px = unsafe { vld1q_f32(src_ptr.add(sx * 4)) };
            acc = vfmaq_n_f32(acc, px, wk);
        }
        // SAFETY: `x < left < n <= dst_row.len()`.
        unsafe { vst1q_f32(dst_ptr.add(x * 4), acc) };
    }

    if is_symmetric_odd(kernel) {
        let cw = kernel[left];
        let mut x = left;
        while x + 4 <= interior_end {
            // SAFETY: `x >= left` and `x + 3 + right < interior_end + right <= src_len`;
            // `x + 4 <= interior_end <= n <= dst_row.len()`.
            unsafe {
                let cp = src_ptr.add(x * 4);
                let mut a0 = vmulq_n_f32(vld1q_f32(cp), cw);
                let mut a1 = vmulq_n_f32(vld1q_f32(cp.add(4)), cw);
                let mut a2 = vmulq_n_f32(vld1q_f32(cp.add(8)), cw);
                let mut a3 = vmulq_n_f32(vld1q_f32(cp.add(12)), cw);
                let base = x - left;
                for (k, &wk) in kernel[..left].iter().enumerate() {
                    let lp = src_ptr.add((base + k) * 4);
                    let rp = src_ptr.add((base + (klen - 1 - k)) * 4);
                    a0 = vfmaq_n_f32(a0, vaddq_f32(vld1q_f32(lp), vld1q_f32(rp)), wk);
                    a1 = vfmaq_n_f32(
                        a1,
                        vaddq_f32(vld1q_f32(lp.add(4)), vld1q_f32(rp.add(4))),
                        wk,
                    );
                    a2 = vfmaq_n_f32(
                        a2,
                        vaddq_f32(vld1q_f32(lp.add(8)), vld1q_f32(rp.add(8))),
                        wk,
                    );
                    a3 = vfmaq_n_f32(
                        a3,
                        vaddq_f32(vld1q_f32(lp.add(12)), vld1q_f32(rp.add(12))),
                        wk,
                    );
                }
                let dp = dst_ptr.add(x * 4);
                vst1q_f32(dp, a0);
                vst1q_f32(dp.add(4), a1);
                vst1q_f32(dp.add(8), a2);
                vst1q_f32(dp.add(12), a3);
            }
            x += 4;
        }
        while x < interior_end {
            // SAFETY: `x >= left` and `x + right < interior_end + right <= src_len`; `x < n`.
            unsafe {
                let mut acc = vmulq_n_f32(vld1q_f32(src_ptr.add(x * 4)), cw);
                let base = x - left;
                for (k, &wk) in kernel[..left].iter().enumerate() {
                    let sum = vaddq_f32(
                        vld1q_f32(src_ptr.add((base + k) * 4)),
                        vld1q_f32(src_ptr.add((base + (klen - 1 - k)) * 4)),
                    );
                    acc = vfmaq_n_f32(acc, sum, wk);
                }
                vst1q_f32(dst_ptr.add(x * 4), acc);
            }
            x += 1;
        }
    } else {
        let mut x = left;
        while x + 4 <= interior_end {
            // SAFETY: `x >= left` and `x + 3 + right < interior_end + right <= src_len`;
            // `x + 4 <= interior_end <= n <= dst_row.len()`.
            unsafe {
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let base = x - left;
                for (ki, &wk) in kernel.iter().enumerate() {
                    let sp = src_ptr.add((base + ki) * 4);
                    a0 = vfmaq_n_f32(a0, vld1q_f32(sp), wk);
                    a1 = vfmaq_n_f32(a1, vld1q_f32(sp.add(4)), wk);
                    a2 = vfmaq_n_f32(a2, vld1q_f32(sp.add(8)), wk);
                    a3 = vfmaq_n_f32(a3, vld1q_f32(sp.add(12)), wk);
                }
                let dp = dst_ptr.add(x * 4);
                vst1q_f32(dp, a0);
                vst1q_f32(dp.add(4), a1);
                vst1q_f32(dp.add(8), a2);
                vst1q_f32(dp.add(12), a3);
            }
            x += 4;
        }
        while x < interior_end {
            let mut acc = vdupq_n_f32(0.0);
            let base = x - left;
            for (ki, &wk) in kernel.iter().enumerate() {
                // SAFETY: `base + ki <= x + right < src_len`.
                let px = unsafe { vld1q_f32(src_ptr.add((base + ki) * 4)) };
                acc = vfmaq_n_f32(acc, px, wk);
            }
            // SAFETY: `x < interior_end <= n <= dst_row.len()`.
            unsafe { vst1q_f32(dst_ptr.add(x * 4), acc) };
            x += 1;
        }
    }

    for x in interior_end..n {
        let mut acc = vdupq_n_f32(0.0);
        let xi = x as isize;
        for (ki, &wk) in kernel.iter().enumerate() {
            let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
            // SAFETY: `sx < src_len`.
            let px = unsafe { vld1q_f32(src_ptr.add(sx * 4)) };
            acc = vfmaq_n_f32(acc, px, wk);
        }
        // SAFETY: `x < n <= dst_row.len()`.
        unsafe { vst1q_f32(dst_ptr.add(x * 4), acc) };
    }
}

#[target_feature(enable = "neon")]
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

    // Step 8 RGBA f32 pixels (128 B = one full cacheline per row) to amortize row-pointer
    // and weight loads across 8 independent FMA chains while preserving exact per-pixel order.
    if is_symmetric_odd(kslice) {
        let mid = taps / 2;
        let cw = kslice[mid];
        let mid_ptr = src_rows[mid].as_ptr().cast::<f32>();
        let mut x = 0usize;
        while x + 8 <= n {
            let off = x * 4;
            // SAFETY: `x + 8 <= n <= row.len()` for all rows in `0..taps` and `n <= dst_row.len()`.
            unsafe {
                let mp = mid_ptr.add(off);
                let mut a0 = vmulq_n_f32(vld1q_f32(mp), cw);
                let mut a1 = vmulq_n_f32(vld1q_f32(mp.add(4)), cw);
                let mut a2 = vmulq_n_f32(vld1q_f32(mp.add(8)), cw);
                let mut a3 = vmulq_n_f32(vld1q_f32(mp.add(12)), cw);
                let mut a4 = vmulq_n_f32(vld1q_f32(mp.add(16)), cw);
                let mut a5 = vmulq_n_f32(vld1q_f32(mp.add(20)), cw);
                let mut a6 = vmulq_n_f32(vld1q_f32(mp.add(24)), cw);
                let mut a7 = vmulq_n_f32(vld1q_f32(mp.add(28)), cw);
                for (k, &wk) in kslice[..mid].iter().enumerate() {
                    let tp = src_rows[k].as_ptr().cast::<f32>().add(off);
                    let bp = src_rows[taps - 1 - k].as_ptr().cast::<f32>().add(off);
                    a0 = vfmaq_n_f32(a0, vaddq_f32(vld1q_f32(tp), vld1q_f32(bp)), wk);
                    a1 = vfmaq_n_f32(
                        a1,
                        vaddq_f32(vld1q_f32(tp.add(4)), vld1q_f32(bp.add(4))),
                        wk,
                    );
                    a2 = vfmaq_n_f32(
                        a2,
                        vaddq_f32(vld1q_f32(tp.add(8)), vld1q_f32(bp.add(8))),
                        wk,
                    );
                    a3 = vfmaq_n_f32(
                        a3,
                        vaddq_f32(vld1q_f32(tp.add(12)), vld1q_f32(bp.add(12))),
                        wk,
                    );
                    a4 = vfmaq_n_f32(
                        a4,
                        vaddq_f32(vld1q_f32(tp.add(16)), vld1q_f32(bp.add(16))),
                        wk,
                    );
                    a5 = vfmaq_n_f32(
                        a5,
                        vaddq_f32(vld1q_f32(tp.add(20)), vld1q_f32(bp.add(20))),
                        wk,
                    );
                    a6 = vfmaq_n_f32(
                        a6,
                        vaddq_f32(vld1q_f32(tp.add(24)), vld1q_f32(bp.add(24))),
                        wk,
                    );
                    a7 = vfmaq_n_f32(
                        a7,
                        vaddq_f32(vld1q_f32(tp.add(28)), vld1q_f32(bp.add(28))),
                        wk,
                    );
                }
                let dp = dst_ptr.add(off);
                vst1q_f32(dp, a0);
                vst1q_f32(dp.add(4), a1);
                vst1q_f32(dp.add(8), a2);
                vst1q_f32(dp.add(12), a3);
                vst1q_f32(dp.add(16), a4);
                vst1q_f32(dp.add(20), a5);
                vst1q_f32(dp.add(24), a6);
                vst1q_f32(dp.add(28), a7);
            }
            x += 8;
        }
        while x < n {
            let off = x * 4;
            // SAFETY: `x < n <= row.len()` for all rows and `n <= dst_row.len()`.
            unsafe {
                let mut acc = vmulq_n_f32(vld1q_f32(mid_ptr.add(off)), cw);
                for (k, &wk) in kslice[..mid].iter().enumerate() {
                    let sum = vaddq_f32(
                        vld1q_f32(src_rows[k].as_ptr().cast::<f32>().add(off)),
                        vld1q_f32(src_rows[taps - 1 - k].as_ptr().cast::<f32>().add(off)),
                    );
                    acc = vfmaq_n_f32(acc, sum, wk);
                }
                vst1q_f32(dst_ptr.add(off), acc);
            }
            x += 1;
        }
    } else {
        let mut x = 0usize;
        while x + 8 <= n {
            let off = x * 4;
            // SAFETY: `x + 8 <= n <= row.len()` for all rows in `0..taps` and `n <= dst_row.len()`.
            unsafe {
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut a4 = vdupq_n_f32(0.0);
                let mut a5 = vdupq_n_f32(0.0);
                let mut a6 = vdupq_n_f32(0.0);
                let mut a7 = vdupq_n_f32(0.0);
                for (k, &wk) in kslice.iter().enumerate() {
                    let rp = src_rows[k].as_ptr().cast::<f32>().add(off);
                    a0 = vfmaq_n_f32(a0, vld1q_f32(rp), wk);
                    a1 = vfmaq_n_f32(a1, vld1q_f32(rp.add(4)), wk);
                    a2 = vfmaq_n_f32(a2, vld1q_f32(rp.add(8)), wk);
                    a3 = vfmaq_n_f32(a3, vld1q_f32(rp.add(12)), wk);
                    a4 = vfmaq_n_f32(a4, vld1q_f32(rp.add(16)), wk);
                    a5 = vfmaq_n_f32(a5, vld1q_f32(rp.add(20)), wk);
                    a6 = vfmaq_n_f32(a6, vld1q_f32(rp.add(24)), wk);
                    a7 = vfmaq_n_f32(a7, vld1q_f32(rp.add(28)), wk);
                }
                let dp = dst_ptr.add(off);
                vst1q_f32(dp, a0);
                vst1q_f32(dp.add(4), a1);
                vst1q_f32(dp.add(8), a2);
                vst1q_f32(dp.add(12), a3);
                vst1q_f32(dp.add(16), a4);
                vst1q_f32(dp.add(20), a5);
                vst1q_f32(dp.add(24), a6);
                vst1q_f32(dp.add(28), a7);
            }
            x += 8;
        }
        while x < n {
            let off = x * 4;
            let mut acc = vdupq_n_f32(0.0);
            for (k, &wk) in kslice.iter().enumerate() {
                // SAFETY: `x < n <= src_rows[k].len()`.
                let px = unsafe { vld1q_f32(src_rows[k].as_ptr().cast::<f32>().add(off)) };
                acc = vfmaq_n_f32(acc, px, wk);
            }
            // SAFETY: `x < n <= dst_row.len()`.
            unsafe { vst1q_f32(dst_ptr.add(off), acc) };
            x += 1;
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn convolve_h_border_rgba_f32(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    kernel: &[f32],
    border: SimdBorder,
) {
    scalar::convolve_h_border_with_clamped(src_row, dst_row, kernel, border, |s, d, k| {
        // SAFETY: Caller of `convolve_h_border_rgba_f32` guarantees NEON support.
        unsafe { convolve_h_rgba_f32(s, d, k) };
    });
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn accum_tap(
    acc: float32x4_t,
    src_ptr: *const f32,
    src_len: usize,
    idx: u32,
    w: f32,
) -> float32x4_t {
    let i = idx as usize;
    if i < src_len {
        // SAFETY: `i < src_len`, so 4 readable `f32`s exist at `src_ptr + i * 4`.
        let px = unsafe { vld1q_f32(src_ptr.add(i * 4)) };
        vfmaq_n_f32(acc, px, w)
    } else {
        acc
    }
}

#[target_feature(enable = "neon")]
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
        let mut acc = vdupq_n_f32(0.0);
        for k in 0..T {
            // SAFETY: `src_ptr` covers `src_len` pixels and `accum_tap` bounds-checks `idx`.
            acc = unsafe { accum_tap(acc, src_ptr, src_len, idxs[b + k], ws[b + k]) };
        }
        // SAFETY: `x < n` and caller guarantees `dst_ptr` has at least `n * 4` writable `f32`s.
        unsafe { vst1q_f32(dst_ptr.add(x * 4), acc) };
    }
}

#[target_feature(enable = "neon")]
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
            // SAFETY: `src_ptr` covers `src_len` pixels, `dst_ptr` covers `n`, `idxs`/`ws` have `2*n`.
            unsafe { resample_h_fixed::<2>(src_ptr, src_len, dst_ptr, idxs, ws, n) };
        }
        4 => {
            // SAFETY: `src_ptr` covers `src_len` pixels, `dst_ptr` covers `n`, `idxs`/`ws` have `4*n`.
            unsafe { resample_h_fixed::<4>(src_ptr, src_len, dst_ptr, idxs, ws, n) };
        }
        6 => {
            // SAFETY: `src_ptr` covers `src_len` pixels, `dst_ptr` covers `n`, `idxs`/`ws` have `6*n`.
            unsafe { resample_h_fixed::<6>(src_ptr, src_len, dst_ptr, idxs, ws, n) };
        }
        _ => {
            for x in 0..n {
                let b = x * taps_per_pixel;
                let mut acc = vdupq_n_f32(0.0);
                for k in 0..taps_per_pixel {
                    // SAFETY: `src_ptr` covers `src_len` pixels and `accum_tap` checks `idx`.
                    acc = unsafe { accum_tap(acc, src_ptr, src_len, idxs[b + k], ws[b + k]) };
                }
                // SAFETY: `x < n <= dst_row.len()`.
                unsafe { vst1q_f32(dst_ptr.add(x * 4), acc) };
            }
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn resample_v_fixed<const T: usize>(
    ptrs: [*const f32; T],
    ws: [f32; T],
    dst_ptr: *mut f32,
    n: usize,
) {
    let mut x = 0usize;
    while x + 8 <= n {
        let off = x * 4;
        // SAFETY: Caller guarantees every `ptrs[k]` and `dst_ptr` has at least `n * 4` valid
        // `f32`s, and `x + 8 <= n` (128 B per row).
        unsafe {
            let r0 = ptrs[0].add(off);
            let mut a0 = vmulq_n_f32(vld1q_f32(r0), ws[0]);
            let mut a1 = vmulq_n_f32(vld1q_f32(r0.add(4)), ws[0]);
            let mut a2 = vmulq_n_f32(vld1q_f32(r0.add(8)), ws[0]);
            let mut a3 = vmulq_n_f32(vld1q_f32(r0.add(12)), ws[0]);
            let mut a4 = vmulq_n_f32(vld1q_f32(r0.add(16)), ws[0]);
            let mut a5 = vmulq_n_f32(vld1q_f32(r0.add(20)), ws[0]);
            let mut a6 = vmulq_n_f32(vld1q_f32(r0.add(24)), ws[0]);
            let mut a7 = vmulq_n_f32(vld1q_f32(r0.add(28)), ws[0]);
            for k in 1..T {
                let rp = ptrs[k].add(off);
                let wk = ws[k];
                a0 = vfmaq_n_f32(a0, vld1q_f32(rp), wk);
                a1 = vfmaq_n_f32(a1, vld1q_f32(rp.add(4)), wk);
                a2 = vfmaq_n_f32(a2, vld1q_f32(rp.add(8)), wk);
                a3 = vfmaq_n_f32(a3, vld1q_f32(rp.add(12)), wk);
                a4 = vfmaq_n_f32(a4, vld1q_f32(rp.add(16)), wk);
                a5 = vfmaq_n_f32(a5, vld1q_f32(rp.add(20)), wk);
                a6 = vfmaq_n_f32(a6, vld1q_f32(rp.add(24)), wk);
                a7 = vfmaq_n_f32(a7, vld1q_f32(rp.add(28)), wk);
            }
            let dp = dst_ptr.add(off);
            vst1q_f32(dp, a0);
            vst1q_f32(dp.add(4), a1);
            vst1q_f32(dp.add(8), a2);
            vst1q_f32(dp.add(12), a3);
            vst1q_f32(dp.add(16), a4);
            vst1q_f32(dp.add(20), a5);
            vst1q_f32(dp.add(24), a6);
            vst1q_f32(dp.add(28), a7);
        }
        x += 8;
    }
    while x + 2 <= n {
        let off = x * 4;
        // SAFETY: Caller guarantees every `ptrs[k]` and `dst_ptr` has at least `n * 4` valid
        // `f32`s, and `x + 2 <= n`.
        unsafe {
            let mut a0 = vmulq_n_f32(vld1q_f32(ptrs[0].add(off)), ws[0]);
            let mut a1 = vmulq_n_f32(vld1q_f32(ptrs[0].add(off + 4)), ws[0]);
            for k in 1..T {
                let rp = ptrs[k].add(off);
                a0 = vfmaq_n_f32(a0, vld1q_f32(rp), ws[k]);
                a1 = vfmaq_n_f32(a1, vld1q_f32(rp.add(4)), ws[k]);
            }
            vst1q_f32(dst_ptr.add(off), a0);
            vst1q_f32(dst_ptr.add(off + 4), a1);
        }
        x += 2;
    }
    if x < n {
        let off = x * 4;
        // SAFETY: `x < n`, so 4 `f32`s are valid at `off` in all rows and `dst_ptr`.
        unsafe {
            let mut a = vmulq_n_f32(vld1q_f32(ptrs[0].add(off)), ws[0]);
            for k in 1..T {
                a = vfmaq_n_f32(a, vld1q_f32(ptrs[k].add(off)), ws[k]);
            }
            vst1q_f32(dst_ptr.add(off), a);
        }
    }
}

#[target_feature(enable = "neon")]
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
            // SAFETY: Caller guarantees NEON support.
            unsafe { convolve_v_row_rgba_f32(src_rows, dst_row, weights) };
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn horner8_x4(t: float32x4_t, c: &[float32x4_t; 8]) -> float32x4_t {
    // Note: `vfmaq_f32(a, b, c)` computes `a + b * c`.
    let mut acc = c[7];
    acc = vfmaq_f32(c[6], acc, t);
    acc = vfmaq_f32(c[5], acc, t);
    acc = vfmaq_f32(c[4], acc, t);
    acc = vfmaq_f32(c[3], acc, t);
    acc = vfmaq_f32(c[2], acc, t);
    acc = vfmaq_f32(c[1], acc, t);
    vfmaq_f32(c[0], acc, t)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn srgb_to_linear_hdr_fallback(pixels: &mut [[f32; 4]]) {
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let knee = vdupq_n_f32(SRGB_TO_LINEAR_KNEE);
    let inv_slope = vdupq_n_f32(INV_SRGB_SLOPE);
    let offset = vdupq_n_f32(SRGB_OFFSET);
    let c = S2L_POLY.map(|v| vdupq_n_f32(v));
    for px in pixels.iter_mut() {
        let p = px.as_mut_ptr();
        // SAFETY: `px` is `&mut [f32; 4]`.
        let v = unsafe { vld1q_f32(p) };
        if vmaxvq_u32(vsetq_lane_u32::<3>(0, vcgtq_f32(v, one))) != 0 {
            scalar::srgb_to_linear_rgba_f32(core::slice::from_mut(px));
        } else {
            let pos = vbslq_f32(vcgtq_f32(v, zero), v, zero);
            let lin = vmulq_f32(pos, inv_slope);
            let u = vaddq_f32(pos, offset);
            let t = vsqrtq_f32(u);
            let curve = vminq_f32(vmulq_f32(vmulq_f32(u, u), horner8_x4(t, &c)), one);
            let rgb = vbslq_f32(vcleq_f32(pos, knee), lin, curve);
            // SAFETY: `px` has 4 writable `f32`s at `p`.
            unsafe { vst1q_f32(p, vcopyq_laneq_f32::<3, 3>(rgb, v)) };
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn linear_to_srgb_hdr_fallback(pixels: &mut [[f32; 4]]) {
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let knee = vdupq_n_f32(LINEAR_TO_SRGB_KNEE);
    let slope = vdupq_n_f32(SRGB_SLOPE);
    let c = L2S_POLY.map(|v| vdupq_n_f32(v));
    for px in pixels.iter_mut() {
        let p = px.as_mut_ptr();
        // SAFETY: `px` is `&mut [f32; 4]`.
        let v = unsafe { vld1q_f32(p) };
        if vmaxvq_u32(vsetq_lane_u32::<3>(0, vcgtq_f32(v, one))) != 0 {
            scalar::linear_to_srgb_rgba_f32(core::slice::from_mut(px));
        } else {
            let pos = vbslq_f32(vcgtq_f32(v, zero), v, zero);
            let lin = vmulq_f32(pos, slope);
            let t = vsqrtq_f32(vsqrtq_f32(pos));
            let curve = vminq_f32(horner8_x4(t, &c), one);
            let rgb = vbslq_f32(vcleq_f32(pos, knee), lin, curve);
            // SAFETY: `px` has 4 writable `f32`s at `p`.
            unsafe { vst1q_f32(p, vcopyq_laneq_f32::<3, 3>(rgb, v)) };
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn srgb_to_linear_rgba_f32(pixels: &mut [[f32; 4]]) {
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let knee = vdupq_n_f32(SRGB_TO_LINEAR_KNEE);
    let inv_slope = vdupq_n_f32(INV_SRGB_SLOPE);
    let offset = vdupq_n_f32(SRGB_OFFSET);
    let c = S2L_POLY.map(|v| vdupq_n_f32(v));

    let eval1 = |v: float32x4_t| -> float32x4_t {
        let pos = vbslq_f32(vcgtq_f32(v, zero), v, zero);
        let lin = vmulq_f32(pos, inv_slope);
        let u = vaddq_f32(pos, offset);
        let t = vsqrtq_f32(u);
        let curve = vminq_f32(vmulq_f32(vmulq_f32(u, u), horner8_x4(t, &c)), one);
        let rgb = vbslq_f32(vcleq_f32(pos, knee), lin, curve);
        vcopyq_laneq_f32::<3, 3>(rgb, v)
    };

    let (quads, rem) = pixels.as_chunks_mut::<4>();
    for q in quads {
        let p = q.as_mut_ptr().cast::<f32>();
        // SAFETY: `q` is `&mut [[f32; 4]; 4]`, so 16 aligned `f32`s are readable at `p`.
        let (v0, v1, v2, v3) = unsafe {
            (
                vld1q_f32(p),
                vld1q_f32(p.add(4)),
                vld1q_f32(p.add(8)),
                vld1q_f32(p.add(12)),
            )
        };
        let any_gt = vorrq_u32(
            vorrq_u32(vcgtq_f32(v0, one), vcgtq_f32(v1, one)),
            vorrq_u32(vcgtq_f32(v2, one), vcgtq_f32(v3, one)),
        );
        if vmaxvq_u32(vsetq_lane_u32::<3>(0, any_gt)) != 0 {
            // SAFETY: `neon` is enabled on this function.
            unsafe { srgb_to_linear_hdr_fallback(q) };
            continue;
        }
        // SAFETY: `q` has 16 writable `f32`s at `p` and was not reborrowed on this branch.
        unsafe {
            vst1q_f32(p, eval1(v0));
            vst1q_f32(p.add(4), eval1(v1));
            vst1q_f32(p.add(8), eval1(v2));
            vst1q_f32(p.add(12), eval1(v3));
        }
    }
    for px in rem.iter_mut() {
        let p = px.as_mut_ptr();
        // SAFETY: `px` is `&mut [f32; 4]`, so 4 `f32`s are valid at `p`.
        let v = unsafe { vld1q_f32(p) };
        if vmaxvq_u32(vsetq_lane_u32::<3>(0, vcgtq_f32(v, one))) != 0 {
            // SAFETY: `neon` is enabled on this function.
            unsafe { srgb_to_linear_hdr_fallback(core::slice::from_mut(px)) };
            continue;
        }
        // SAFETY: `px` has 4 writable `f32`s at `p` and was not reborrowed on this branch.
        unsafe { vst1q_f32(p, eval1(v)) };
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn linear_to_srgb_rgba_f32(pixels: &mut [[f32; 4]]) {
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let knee = vdupq_n_f32(LINEAR_TO_SRGB_KNEE);
    let slope = vdupq_n_f32(SRGB_SLOPE);
    let c = L2S_POLY.map(|v| vdupq_n_f32(v));
    let eval1 = |v: float32x4_t| -> float32x4_t {
        let pos = vbslq_f32(vcgtq_f32(v, zero), v, zero);
        let lin = vmulq_f32(pos, slope);
        let t = vsqrtq_f32(vsqrtq_f32(pos));
        let curve = vminq_f32(horner8_x4(t, &c), one);
        let rgb = vbslq_f32(vcleq_f32(pos, knee), lin, curve);
        vcopyq_laneq_f32::<3, 3>(rgb, v)
    };

    let (quads, rem) = pixels.as_chunks_mut::<4>();
    for q in quads {
        let p = q.as_mut_ptr().cast::<f32>();
        // SAFETY: `q` is `&mut [[f32; 4]; 4]`, so 16 aligned `f32`s are readable at `p`.
        let (v0, v1, v2, v3) = unsafe {
            (
                vld1q_f32(p),
                vld1q_f32(p.add(4)),
                vld1q_f32(p.add(8)),
                vld1q_f32(p.add(12)),
            )
        };
        let any_gt = vorrq_u32(
            vorrq_u32(vcgtq_f32(v0, one), vcgtq_f32(v1, one)),
            vorrq_u32(vcgtq_f32(v2, one), vcgtq_f32(v3, one)),
        );
        if vmaxvq_u32(vsetq_lane_u32::<3>(0, any_gt)) != 0 {
            // SAFETY: `neon` is enabled on this function.
            unsafe { linear_to_srgb_hdr_fallback(q) };
            continue;
        }
        // SAFETY: `q` has 16 writable `f32`s at `p` and was not reborrowed on this branch.
        unsafe {
            vst1q_f32(p, eval1(v0));
            vst1q_f32(p.add(4), eval1(v1));
            vst1q_f32(p.add(8), eval1(v2));
            vst1q_f32(p.add(12), eval1(v3));
        }
    }
    for px in rem.iter_mut() {
        let p = px.as_mut_ptr();
        // SAFETY: `px` is `&mut [f32; 4]`, so 4 `f32`s are valid at `p`.
        let v = unsafe { vld1q_f32(p) };
        if vmaxvq_u32(vsetq_lane_u32::<3>(0, vcgtq_f32(v, one))) != 0 {
            // SAFETY: `neon` is enabled on this function.
            unsafe { linear_to_srgb_hdr_fallback(core::slice::from_mut(px)) };
            continue;
        }
        // SAFETY: `px` has 4 writable `f32`s at `p` and was not reborrowed on this branch.
        unsafe { vst1q_f32(p, eval1(v)) };
    }
}

// ============================================================================
// Shared NEON helpers (transposes & unaligned lane helpers)
// ============================================================================

#[target_feature(enable = "neon")]
#[inline]
fn transpose_4x4_f32(r: [float32x4_t; 4]) -> [float32x4_t; 4] {
    let t0 = vtrn1q_f32(r[0], r[1]);
    let t1 = vtrn2q_f32(r[0], r[1]);
    let t2 = vtrn1q_f32(r[2], r[3]);
    let t3 = vtrn2q_f32(r[2], r[3]);
    [
        vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)),
        vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)),
        vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)),
        vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
fn transpose_4x4_s32(r: [int32x4_t; 4]) -> [int32x4_t; 4] {
    let t0 = vtrn1q_s32(r[0], r[1]);
    let t1 = vtrn2q_s32(r[0], r[1]);
    let t2 = vtrn1q_s32(r[2], r[3]);
    let t3 = vtrn2q_s32(r[2], r[3]);
    [
        vcombine_s32(vget_low_s32(t0), vget_low_s32(t2)),
        vcombine_s32(vget_low_s32(t1), vget_low_s32(t3)),
        vcombine_s32(vget_high_s32(t0), vget_high_s32(t2)),
        vcombine_s32(vget_high_s32(t1), vget_high_s32(t3)),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
fn transpose_4x4_u32(r: [uint32x4_t; 4]) -> [uint32x4_t; 4] {
    let t0 = vtrn1q_u32(r[0], r[1]);
    let t1 = vtrn2q_u32(r[0], r[1]);
    let t2 = vtrn1q_u32(r[2], r[3]);
    let t3 = vtrn2q_u32(r[2], r[3]);
    [
        vcombine_u32(vget_low_u32(t0), vget_low_u32(t2)),
        vcombine_u32(vget_low_u32(t1), vget_low_u32(t3)),
        vcombine_u32(vget_high_u32(t0), vget_high_u32(t2)),
        vcombine_u32(vget_high_u32(t1), vget_high_u32(t3)),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
fn transpose_8x8_u8(r: [uint8x8_t; 8]) -> [uint8x8_t; 8] {
    let a0 = vtrn_u8(r[0], r[1]);
    let a1 = vtrn_u8(r[2], r[3]);
    let a2 = vtrn_u8(r[4], r[5]);
    let a3 = vtrn_u8(r[6], r[7]);
    let b0 = vtrn_u16(vreinterpret_u16_u8(a0.0), vreinterpret_u16_u8(a1.0));
    let b1 = vtrn_u16(vreinterpret_u16_u8(a0.1), vreinterpret_u16_u8(a1.1));
    let b2 = vtrn_u16(vreinterpret_u16_u8(a2.0), vreinterpret_u16_u8(a3.0));
    let b3 = vtrn_u16(vreinterpret_u16_u8(a2.1), vreinterpret_u16_u8(a3.1));
    let c0 = vtrn_u32(vreinterpret_u32_u16(b0.0), vreinterpret_u32_u16(b2.0));
    let c1 = vtrn_u32(vreinterpret_u32_u16(b1.0), vreinterpret_u32_u16(b3.0));
    let c2 = vtrn_u32(vreinterpret_u32_u16(b0.1), vreinterpret_u32_u16(b2.1));
    let c3 = vtrn_u32(vreinterpret_u32_u16(b1.1), vreinterpret_u32_u16(b3.1));
    [
        vreinterpret_u8_u32(c0.0),
        vreinterpret_u8_u32(c1.0),
        vreinterpret_u8_u32(c2.0),
        vreinterpret_u8_u32(c3.0),
        vreinterpret_u8_u32(c0.1),
        vreinterpret_u8_u32(c1.1),
        vreinterpret_u8_u32(c2.1),
        vreinterpret_u8_u32(c3.1),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
fn transpose_8x8_s16(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let a0 = vtrnq_s16(r[0], r[1]);
    let a1 = vtrnq_s16(r[2], r[3]);
    let a2 = vtrnq_s16(r[4], r[5]);
    let a3 = vtrnq_s16(r[6], r[7]);
    let b0 = vtrnq_s32(vreinterpretq_s32_s16(a0.0), vreinterpretq_s32_s16(a1.0));
    let b1 = vtrnq_s32(vreinterpretq_s32_s16(a0.1), vreinterpretq_s32_s16(a1.1));
    let b2 = vtrnq_s32(vreinterpretq_s32_s16(a2.0), vreinterpretq_s32_s16(a3.0));
    let b3 = vtrnq_s32(vreinterpretq_s32_s16(a2.1), vreinterpretq_s32_s16(a3.1));
    let join = |x: int32x4_t, y: int32x4_t| {
        let xs = vreinterpretq_s16_s32(x);
        let ys = vreinterpretq_s16_s32(y);
        (
            vcombine_s16(vget_low_s16(xs), vget_low_s16(ys)),
            vcombine_s16(vget_high_s16(xs), vget_high_s16(ys)),
        )
    };
    let (o0, o4) = join(b0.0, b2.0);
    let (o1, o5) = join(b1.0, b3.0);
    let (o2, o6) = join(b0.1, b2.1);
    let (o3, o7) = join(b1.1, b3.1);
    [o0, o1, o2, o3, o4, o5, o6, o7]
}

#[target_feature(enable = "neon")]
#[inline]
fn load_u8x4_zero(bytes: [u8; 4]) -> uint8x8_t {
    let buf = [bytes[0], bytes[1], bytes[2], bytes[3], 0, 0, 0, 0];
    // SAFETY: `buf` is an 8-byte stack array with alignment 1.
    unsafe { vld1_u8(buf.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn store_u8x4_low(v: uint8x8_t) -> [u8; 4] {
    let mut buf = [0u8; 8];
    // SAFETY: `buf` is an 8-byte writable stack array with alignment 1.
    unsafe { vst1_u8(buf.as_mut_ptr(), v) };
    [buf[0], buf[1], buf[2], buf[3]]
}

#[target_feature(enable = "neon")]
#[inline]
fn load_u8x8_arr(bytes: &[u8; 8]) -> uint8x8_t {
    // SAFETY: `bytes` is an 8-byte array with alignment 1.
    unsafe { vld1_u8(bytes.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn store_u8x8_arr(v: uint8x8_t) -> [u8; 8] {
    let mut buf = [0u8; 8];
    // SAFETY: `buf` is an 8-byte writable stack array with alignment 1.
    unsafe { vst1_u8(buf.as_mut_ptr(), v) };
    buf
}

#[target_feature(enable = "neon")]
#[inline]
fn load_f32x4_arr(vals: &[f32; 4]) -> float32x4_t {
    // SAFETY: `vals` is a properly aligned 4-element `f32` array.
    unsafe { vld1q_f32(vals.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn load_u32x4_arr(vals: &[u32; 4]) -> uint32x4_t {
    // SAFETY: `vals` is a properly aligned 4-element `u32` array.
    unsafe { vld1q_u32(vals.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn load_u16x4_arr(vals: &[u16; 4]) -> uint16x4_t {
    // SAFETY: `vals` is a properly aligned 4-element `u16` array.
    unsafe { vld1_u16(vals.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn store_u16x4_arr(v: uint16x4_t) -> [u16; 4] {
    let mut buf = [0u16; 4];
    // SAFETY: `buf` is a properly aligned 4-element writable `u16` array.
    unsafe { vst1_u16(buf.as_mut_ptr(), v) };
    buf
}

#[target_feature(enable = "neon")]
#[inline]
fn load_u16x8_arr(vals: &[u16; 8]) -> uint16x8_t {
    // SAFETY: `vals` is a properly aligned 8-element `u16` array.
    unsafe { vld1q_u16(vals.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn store_u16x8_arr(v: uint16x8_t) -> [u16; 8] {
    let mut buf = [0u16; 8];
    // SAFETY: `buf` is a properly aligned 8-element writable `u16` array.
    unsafe { vst1q_u16(buf.as_mut_ptr(), v) };
    buf
}

#[target_feature(enable = "neon")]
#[inline]
fn load_s16x8_arr(vals: &[i16; 8]) -> int16x8_t {
    // SAFETY: `vals` is a properly aligned 8-element `i16` array.
    unsafe { vld1q_s16(vals.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn store_s16x8_arr(v: int16x8_t) -> [i16; 8] {
    let mut buf = [0i16; 8];
    // SAFETY: `buf` is a properly aligned 8-element writable `i16` array.
    unsafe { vst1q_s16(buf.as_mut_ptr(), v) };
    buf
}

/// Store one `uint32x4_t` vector into 16 arbitrary-alignment bytes in native endianness.
///
/// # Safety
/// `dst` must be valid for writing 16 bytes (no alignment requirement).
#[target_feature(enable = "neon")]
#[inline]
unsafe fn store_u32x4_ne_bytes(dst: *mut u8, v: uint32x4_t) {
    #[cfg(target_endian = "little")]
    // SAFETY: Caller guarantees 16 writable bytes at `dst`; `vst1q_u8` requires alignment 1.
    unsafe {
        vst1q_u8(dst, vreinterpretq_u8_u32(v));
    }
    #[cfg(target_endian = "big")]
    {
        let mut tmp = [0u32; 4];
        // SAFETY: `tmp` is aligned for 4 `u32`s; caller guarantees 16 writable bytes at `dst`.
        unsafe {
            vst1q_u32(tmp.as_mut_ptr(), v);
            core::ptr::copy_nonoverlapping(tmp.as_ptr().cast::<u8>(), dst, 16);
        }
    }
}

// ============================================================================
// RAW / Bayer NEON kernels
// ============================================================================

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn bayer_unpack_12be_u16(src: &[u8], dst: &mut [u16]) {
    let max_src_px = (src.len() / 3) * 2 + usize::from(src.len() % 3 >= 2);
    let n = dst.len().min(max_src_px);
    let (dst16, dst_rem) = dst[..n].as_chunks_mut::<16>();
    let bytes24 = dst16.len() * 24;
    let (src24, _) = src[..bytes24].as_chunks::<24>();
    let mask_lo = vdup_n_u8(0x0F);
    for (s, d) in src24.iter().zip(dst16.iter_mut()) {
        // SAFETY: `s` is 24 readable bytes (align 1) and `d` is 16 aligned writable `u16`s.
        unsafe {
            let tri = vld3_u8(s.as_ptr());
            let even = vorrq_u16(vshll_n_u8::<4>(tri.0), vmovl_u8(vshr_n_u8::<4>(tri.1)));
            let odd = vorrq_u16(vshll_n_u8::<8>(vand_u8(tri.1, mask_lo)), vmovl_u8(tri.2));
            vst2q_u16(d.as_mut_ptr(), uint16x8x2_t(even, odd));
        }
    }
    if !dst_rem.is_empty() {
        scalar::bayer_unpack_12be_u16(&src[bytes24..], dst_rem);
    }
}

struct Arw2NeonConsts {
    shuf_lo: uint8x16_t,
    shuf_hi: uint8x16_t,
    shift_lo: int16x8_t,
    shift_hi: int16x8_t,
    mask7f: uint16x8_t,
    idx8: uint8x16_t,
    idx16_lo: uint16x8_t,
    idx16_hi: uint16x8_t,
    max11: uint16x8_t,
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn arw2_decode_block_neon(
    block: &[u8; 16],
    hdr: (u16, u16, u8, u8, u32),
    c: &Arw2NeonConsts,
) -> (uint16x8_t, uint16x8_t) {
    let (max_v, min_v, imax, imin, sh) = hdr;
    let min_vec = vdupq_n_u16(min_v);
    if imax == imin {
        return (min_vec, min_vec);
    }
    // SAFETY: `block` is 16 readable bytes (align 1).
    let raw = unsafe { vld1q_u8(block.as_ptr()) };
    let p_lo = vreinterpretq_u16_u8(vqtbl1q_u8(raw, c.shuf_lo));
    let p_hi = vreinterpretq_u16_u8(vqtbl1q_u8(raw, c.shuf_hi));
    let d_lo = vandq_u16(vshlq_u16(p_lo, c.shift_lo), c.mask7f);
    let d_hi = vandq_u16(vshlq_u16(p_hi, c.shift_hi), c.mask7f);
    let d8 = vcombine_u8(vmovn_u16(d_lo), vmovn_u16(d_hi));

    // `vcgtq_u8` produces `0xFF` (`-1` mod 256) for lanes past `imax`/`imin`.
    let gt_max = vcgtq_u8(c.idx8, vdupq_n_u8(imax));
    let gt_min = vcgtq_u8(c.idx8, vdupq_n_u8(imin));
    let perm = vaddq_u8(c.idx8, vaddq_u8(gt_max, gt_min));
    let placed = vqtbl1q_u8(d8, perm);

    let sh_vec = vdupq_n_s16(sh as i16);
    let max_vec = vdupq_n_u16(max_v);
    let imin_vec = vdupq_n_u16(u16::from(imin));
    let imax_vec = vdupq_n_u16(u16::from(imax));

    let mut v_lo = vshlq_u16(vmovl_u8(vget_low_u8(placed)), sh_vec);
    let mut v_hi = vshlq_u16(vmovl_high_u8(placed), sh_vec);
    v_lo = vminq_u16(vaddq_u16(v_lo, min_vec), c.max11);
    v_hi = vminq_u16(vaddq_u16(v_hi, min_vec), c.max11);
    v_lo = vbslq_u16(vceqq_u16(c.idx16_lo, imin_vec), min_vec, v_lo);
    v_hi = vbslq_u16(vceqq_u16(c.idx16_hi, imin_vec), min_vec, v_hi);
    v_lo = vbslq_u16(vceqq_u16(c.idx16_lo, imax_vec), max_vec, v_lo);
    v_hi = vbslq_u16(vceqq_u16(c.idx16_hi, imax_vec), max_vec, v_hi);
    (v_lo, v_hi)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn arw2_apply_tone_neon(
    val11: uint16x8_t,
    k: &[uint16x8_t; 4],
    mask: uint16x8_t,
) -> uint16x8_t {
    let x = vshlq_n_u16::<1>(val11);
    let s0 = vqsubq_u16(x, k[0]);
    let s1 = vshlq_n_u16::<1>(vqsubq_u16(x, k[1]));
    let s2 = vshlq_n_u16::<2>(vqsubq_u16(x, k[2]));
    let s3 = vshlq_n_u16::<3>(vqsubq_u16(x, k[3]));
    let y01 = vqaddq_u16(x, vqaddq_u16(s0, s1));
    let y = vqaddq_u16(y01, vqaddq_u16(s2, s3));
    vminq_u16(y, mask)
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn arw2_unpack_row_u16(
    src: &[u8],
    dst: &mut [u16],
    shift_up: u8,
    tone_knees: Option<[u16; 4]>,
) -> Result<(), usize> {
    if cfg!(target_endian = "big") || tone_knees.is_some_and(|k| !scalar::arw2_knees_monotonic(k)) {
        return scalar::arw2_unpack_row_u16(src, dst, shift_up, tone_knees);
    }
    const SHUF_LO: [u8; 16] = [3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 9, 10];
    const SHUF_HI: [u8; 16] = [
        10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    ];
    const SHIFT_LO: [i16; 8] = [-6, -5, -4, -3, -2, -1, 0, -7];
    const SHIFT_HI: [i16; 8] = [-6, -5, -4, -3, -2, -1, 0, 0];
    const IDX8: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    const IDX16_LO: [u16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    const IDX16_HI: [u16; 8] = [8, 9, 10, 11, 12, 13, 14, 15];

    // SAFETY: All constant arrays are properly aligned and match the exact NEON load widths.
    let c = unsafe {
        Arw2NeonConsts {
            shuf_lo: vld1q_u8(SHUF_LO.as_ptr()),
            shuf_hi: vld1q_u8(SHUF_HI.as_ptr()),
            shift_lo: vld1q_s16(SHIFT_LO.as_ptr()),
            shift_hi: vld1q_s16(SHIFT_HI.as_ptr()),
            mask7f: vdupq_n_u16(0x7F),
            idx8: vld1q_u8(IDX8.as_ptr()),
            idx16_lo: vld1q_u16(IDX16_LO.as_ptr()),
            idx16_hi: vld1q_u16(IDX16_HI.as_ptr()),
            max11: vdupq_n_u16(0x7FF),
        }
    };
    let sh_up = shift_up.min(5);
    let mask = u16::MAX >> (16 - (11 + sh_up));
    let mask_vec = vdupq_n_u16(mask);
    let sh_up_vec = vdupq_n_s16(i16::from(sh_up));
    let knee_vecs = tone_knees.map(|k| {
        [
            vdupq_n_u16(k[0]),
            vdupq_n_u16(k[1]),
            vdupq_n_u16(k[2]),
            vdupq_n_u16(k[3]),
        ]
    });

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
        // SAFETY: Caller guarantees `neon`; `out` is 32 aligned writable `u16`s (64 bytes).
        unsafe {
            let (mut e_lo, mut e_hi) = arw2_decode_block_neon(&blocks[0], h0, &c);
            let (mut o_lo, mut o_hi) = arw2_decode_block_neon(&blocks[1], h1, &c);
            if let Some(ref kv) = knee_vecs {
                e_lo = arw2_apply_tone_neon(e_lo, kv, mask_vec);
                e_hi = arw2_apply_tone_neon(e_hi, kv, mask_vec);
                o_lo = arw2_apply_tone_neon(o_lo, kv, mask_vec);
                o_hi = arw2_apply_tone_neon(o_hi, kv, mask_vec);
            } else if sh_up != 0 {
                e_lo = vandq_u16(vshlq_u16(e_lo, sh_up_vec), mask_vec);
                e_hi = vandq_u16(vshlq_u16(e_hi, sh_up_vec), mask_vec);
                o_lo = vandq_u16(vshlq_u16(o_lo, sh_up_vec), mask_vec);
                o_hi = vandq_u16(vshlq_u16(o_hi, sh_up_vec), mask_vec);
            }
            let dp = out.as_mut_ptr();
            vst2q_u16(dp, uint16x8x2_t(e_lo, o_lo));
            vst2q_u16(dp.add(16), uint16x8x2_t(e_hi, o_hi));
        }
    }
    Ok(())
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn bayer_normalize_row_u16_to_f32(
    src: &[u16],
    dst: &mut [f32],
    black: [f32; 2],
    inv_span: [f32; 2],
    wb: [f32; 2],
) {
    let n = src.len().min(dst.len());
    let (src8, src_rem) = src[..n].as_chunks::<8>();
    let (dst8, dst_rem) = dst[..n].as_chunks_mut::<8>();
    let blk = load_f32x4_arr(&[black[0], black[1], black[0], black[1]]);
    let inv = load_f32x4_arr(&[inv_span[0], inv_span[1], inv_span[0], inv_span[1]]);
    let wbv = load_f32x4_arr(&[wb[0], wb[1], wb[0], wb[1]]);
    let zero = vdupq_n_f32(0.0);
    let fmax = vdupq_n_f32(f32::MAX);
    let abs_mask = vdupq_n_u32(0x7fff_ffff);
    let inf_bits = vdupq_n_u32(0x7f80_0000);

    let norm4 = |u: uint16x4_t| -> float32x4_t {
        let sf = vcvtq_f32_u32(vmovl_u16(u));
        let raw = vmulq_f32(vsubq_f32(sf, blk), inv);
        let lin = vbslq_f32(vcgtq_f32(raw, zero), raw, zero);
        let val = vmulq_f32(lin, wbv);
        let is_fin = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(val), abs_mask), inf_bits);
        let clamped = vbslq_f32(vcgtq_f32(val, zero), val, zero);
        vbslq_f32(is_fin, clamped, fmax)
    };

    let (src32, src8_rem) = src8.as_chunks::<4>();
    let (dst32, dst8_rem) = dst8.as_chunks_mut::<4>();
    // 32 u16 samples (64 B in) -> 32 f32 samples (128 B out = one full cacheline).
    for (s, d) in src32.iter().zip(dst32.iter_mut()) {
        // SAFETY: `s` holds 32 aligned readable `u16`s and `d` holds 32 aligned writable `f32`s.
        unsafe {
            let sp = s.as_ptr().cast::<u16>();
            let dp = d.as_mut_ptr().cast::<f32>();
            let v0 = vld1q_u16(sp);
            let v1 = vld1q_u16(sp.add(8));
            let v2 = vld1q_u16(sp.add(16));
            let v3 = vld1q_u16(sp.add(24));
            vst1q_f32(dp, norm4(vget_low_u16(v0)));
            vst1q_f32(dp.add(4), norm4(vget_high_u16(v0)));
            vst1q_f32(dp.add(8), norm4(vget_low_u16(v1)));
            vst1q_f32(dp.add(12), norm4(vget_high_u16(v1)));
            vst1q_f32(dp.add(16), norm4(vget_low_u16(v2)));
            vst1q_f32(dp.add(20), norm4(vget_high_u16(v2)));
            vst1q_f32(dp.add(24), norm4(vget_low_u16(v3)));
            vst1q_f32(dp.add(28), norm4(vget_high_u16(v3)));
        }
    }
    for (s, d) in src8_rem.iter().zip(dst8_rem.iter_mut()) {
        // SAFETY: `s` is 8 aligned readable `u16`s and `d` is 8 aligned writable `f32`s.
        unsafe {
            let v = vld1q_u16(s.as_ptr());
            let dp = d.as_mut_ptr();
            vst1q_f32(dp, norm4(vget_low_u16(v)));
            vst1q_f32(dp.add(4), norm4(vget_high_u16(v)));
        }
    }
    if !src_rem.is_empty() {
        scalar::bayer_normalize_row_u16_to_f32(src_rem, dst_rem, black, inv_span, wb);
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn clamp01_exact_f32(x: float32x4_t, zero: float32x4_t, one: float32x4_t) -> float32x4_t {
    let x = vbslq_f32(vcltq_f32(x, zero), zero, x);
    vbslq_f32(vcgtq_f32(x, one), one, x)
}

/// Evaluate 4 consecutive Malvar-He-Cutler Bayer pixels in exact non-FMA IEEE-754 order.
///
/// # Safety
/// Every pointer in `ptrs` must be aligned for `f32` and valid for reading `x + 8` elements.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn bayer_mhc_eval4(
    ptrs: [*const f32; 5],
    x: usize,
    row_is_red: bool,
    chroma_mask: uint32x4_t,
    matrix: &[[f32; 3]; 3],
    clamp_output: bool,
) -> [float32x4_t; 4] {
    // SAFETY: Caller guarantees each row pointer has at least `x + 8` aligned readable `f32`s.
    let (hm2, hm1, c, hp1, hp2, vm2, vm1, vp1, vp2, d_ul, d_ur, d_dl, d_dr) = unsafe {
        let [rm2, rm1, r0, rp1, rp2] = ptrs;
        (
            vld1q_f32(r0.add(x)),
            vld1q_f32(r0.add(x + 1)),
            vld1q_f32(r0.add(x + 2)),
            vld1q_f32(r0.add(x + 3)),
            vld1q_f32(r0.add(x + 4)),
            vld1q_f32(rm2.add(x + 2)),
            vld1q_f32(rm1.add(x + 2)),
            vld1q_f32(rp1.add(x + 2)),
            vld1q_f32(rp2.add(x + 2)),
            vld1q_f32(rm1.add(x + 1)),
            vld1q_f32(rm1.add(x + 3)),
            vld1q_f32(rp1.add(x + 1)),
            vld1q_f32(rp1.add(x + 3)),
        )
    };
    let h_avg = vmulq_n_f32(vaddq_f32(hm1, hp1), 0.5);
    let v_avg = vmulq_n_f32(vaddq_f32(vm1, vp1), 0.5);
    let h_diff = vaddq_f32(vsubq_f32(c, hm2), vsubq_f32(c, hp2));
    let cm_vm2 = vsubq_f32(c, vm2);
    let cm_vp2 = vsubq_f32(c, vp2);

    let g_bilin = vmulq_n_f32(vaddq_f32(h_avg, v_avg), 0.5);
    let lap = vaddq_f32(vaddq_f32(h_diff, cm_vm2), cm_vp2);
    let ch_g = vaddq_f32(g_bilin, vmulq_n_f32(lap, 0.125));
    let opp_bilin = vmulq_n_f32(
        vaddq_f32(
            vmulq_n_f32(vaddq_f32(d_ul, d_ur), 0.5),
            vmulq_n_f32(vaddq_f32(d_dl, d_dr), 0.5),
        ),
        0.5,
    );
    let ch_opp = vaddq_f32(opp_bilin, vmulq_n_f32(lap, 0.1875));

    let v_diff = vaddq_f32(cm_vm2, cm_vp2);
    let diag_diff = vaddq_f32(
        vaddq_f32(
            vaddq_f32(vsubq_f32(c, d_ul), vsubq_f32(c, d_ur)),
            vsubq_f32(c, d_dl),
        ),
        vsubq_f32(c, d_dr),
    );
    let gr_same = vaddq_f32(
        h_avg,
        vmulq_n_f32(
            vsubq_f32(vaddq_f32(h_diff, diag_diff), vmulq_n_f32(v_diff, 0.5)),
            0.125,
        ),
    );
    let gr_opp = vaddq_f32(
        v_avg,
        vmulq_n_f32(
            vsubq_f32(vaddq_f32(v_diff, diag_diff), vmulq_n_f32(h_diff, 0.5)),
            0.125,
        ),
    );

    let same = vbslq_f32(chroma_mask, c, gr_same);
    let g = vbslq_f32(chroma_mask, ch_g, c);
    let opp = vbslq_f32(chroma_mask, ch_opp, gr_opp);
    let (r, b) = if row_is_red { (same, opp) } else { (opp, same) };

    let neutral = vandq_u32(vceqq_f32(r, g), vceqq_f32(g, b));
    let dot = |m: [f32; 3]| {
        vaddq_f32(
            vaddq_f32(vmulq_n_f32(r, m[0]), vmulq_n_f32(g, m[1])),
            vmulq_n_f32(b, m[2]),
        )
    };
    let mut or = vbslq_f32(neutral, r, dot(matrix[0]));
    let mut og = vbslq_f32(neutral, r, dot(matrix[1]));
    let mut ob = vbslq_f32(neutral, r, dot(matrix[2]));
    let one = vdupq_n_f32(1.0);
    if clamp_output {
        let zero = vdupq_n_f32(0.0);
        or = clamp01_exact_f32(or, zero, one);
        og = clamp01_exact_f32(og, zero, one);
        ob = clamp01_exact_f32(ob, zero, one);
    }
    [or, og, ob, one]
}

#[target_feature(enable = "neon")]
#[inline]
fn bayer_phase_mask(phase: BayerRowPhase) -> (bool, uint32x4_t) {
    let (row_is_red, even_is_chroma) = match phase {
        BayerRowPhase::Rg => (true, true),
        BayerRowPhase::Gr => (true, false),
        BayerRowPhase::Bg => (false, true),
        BayerRowPhase::Gb => (false, false),
    };
    let mask = if even_is_chroma {
        load_u32x4_arr(&[u32::MAX, 0, u32::MAX, 0])
    } else {
        load_u32x4_arr(&[0, u32::MAX, 0, u32::MAX])
    };
    (row_is_red, mask)
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn bayer_mhc_develop_row_rgba_f32(
    rows: [&[f32]; 5],
    dst: &mut [[f32; 4]],
    phase: BayerRowPhase,
    matrix: [[f32; 3]; 3],
    clamp_output: bool,
) {
    let n = dst.len().min(bayer_mhc_min_width(rows));
    let (row_is_red, chroma_mask) = bayer_phase_mask(phase);
    let ptrs = rows.map(<[f32]>::as_ptr);
    let (dst4, dst_rem) = dst[..n].as_chunks_mut::<4>();
    for (ci, out) in dst4.iter_mut().enumerate() {
        let x = ci * 4;
        // SAFETY: `x + 4 <= n <= min_k(rows[k].len()) - 4`, so `x + 8 <= rows[k].len()`;
        // `out` holds 16 aligned writable `f32`s.
        unsafe {
            let [r, g, b, a] =
                bayer_mhc_eval4(ptrs, x, row_is_red, chroma_mask, &matrix, clamp_output);
            vst4q_f32(out.as_mut_ptr().cast::<f32>(), float32x4x4_t(r, g, b, a));
        }
    }
    let done = dst4.len() * 4;
    if !dst_rem.is_empty() {
        let tail_rows = rows.map(|r| &r[done..]);
        scalar::bayer_mhc_develop_row_rgba_f32(tail_rows, dst_rem, phase, matrix, clamp_output);
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn bayer_mhc_develop_row_rgba_f32_bytes(
    rows: [&[f32]; 5],
    dst: &mut [u8],
    phase: BayerRowPhase,
    matrix: [[f32; 3]; 3],
    clamp_output: bool,
) {
    let n = (dst.len() / 16).min(bayer_mhc_min_width(rows));
    let (row_is_red, chroma_mask) = bayer_phase_mask(phase);
    let ptrs = rows.map(<[f32]>::as_ptr);
    let (dst64, dst_rem) = dst[..n * 16].as_chunks_mut::<64>();
    for (ci, out) in dst64.iter_mut().enumerate() {
        let x = ci * 4;
        // SAFETY: `x + 4 <= n <= min_k(rows[k].len()) - 4`, so `x + 8 <= rows[k].len()`;
        // `out` holds 64 writable bytes and `store_u32x4_ne_bytes` requires alignment 1.
        unsafe {
            let rgba = bayer_mhc_eval4(ptrs, x, row_is_red, chroma_mask, &matrix, clamp_output);
            let px = transpose_4x4_f32(rgba);
            let dp = out.as_mut_ptr();
            store_u32x4_ne_bytes(dp, vreinterpretq_u32_f32(px[0]));
            store_u32x4_ne_bytes(dp.add(16), vreinterpretq_u32_f32(px[1]));
            store_u32x4_ne_bytes(dp.add(32), vreinterpretq_u32_f32(px[2]));
            store_u32x4_ne_bytes(dp.add(48), vreinterpretq_u32_f32(px[3]));
        }
    }
    let done = dst64.len() * 4;
    if !dst_rem.is_empty() {
        let tail_rows = rows.map(|r| &r[done..]);
        scalar::bayer_mhc_develop_row_rgba_f32_bytes(
            tail_rows,
            dst_rem,
            phase,
            matrix,
            clamp_output,
        );
    }
}

// ============================================================================
// Checksum & PNG NEON / ARMv8 CRC32 kernels
// ============================================================================

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    let mut s1 = (adler & 0xFFFF) % ADLER_MOD;
    let mut s2 = (adler >> 16) % ADLER_MOD;
    let w0 = load_u16x4_arr(&[16, 15, 14, 13]);
    let w1 = load_u16x4_arr(&[12, 11, 10, 9]);
    let w2 = load_u16x4_arr(&[8, 7, 6, 5]);
    let w3 = load_u16x4_arr(&[4, 3, 2, 1]);

    for chunk in data.chunks(ADLER_NMAX) {
        let (blocks, tail) = chunk.as_chunks::<16>();
        // Up to 255 blocks of 16 bytes keeps each `u16` column sum `<= 255 * 255 = 65_025`.
        for batch in blocks.chunks(255) {
            let mut col_lo = vdupq_n_u16(0);
            let mut col_hi = vdupq_n_u16(0);
            let mut s1_vec = vdupq_n_u32(0);
            let mut s2_prior = vdupq_n_u32(0);
            for blk in batch {
                // SAFETY: `blk` is 16 readable bytes (align 1).
                let v = unsafe { vld1q_u8(blk.as_ptr()) };
                s2_prior = vaddq_u32(s2_prior, s1_vec);
                col_lo = vaddw_u8(col_lo, vget_low_u8(v));
                col_hi = vaddw_u8(col_hi, vget_high_u8(v));
                s1_vec = vpadalq_u16(s1_vec, vpaddlq_u8(v));
            }
            let mut wsum = vmull_u16(vget_low_u16(col_lo), w0);
            wsum = vmlal_u16(wsum, vget_high_u16(col_lo), w1);
            wsum = vmlal_u16(wsum, vget_low_u16(col_hi), w2);
            wsum = vmlal_u16(wsum, vget_high_u16(col_hi), w3);
            let k = batch.len() as u32;
            s2 += (s1 * k + vaddvq_u32(s2_prior)) * 16 + vaddvq_u32(wsum);
            s1 += vaddvq_u32(s1_vec);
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

/// Unsigned 8-bit 4-way dot-product accumulate (`udot.4s`), gated on `neon,dotprod` and
/// emitted via `core::arch::asm!` so workspace MSRV 1.90 / Rust 1.93 builds cleanly
/// (where `core::arch::aarch64::vdotq_u32` is still behind `stdarch_neon_dotprod`).
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn udot_u32_u8(mut acc: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    // SAFETY: Caller guarantees `neon` and `dotprod` are active at runtime; `udot` is a pure
    // register-to-register instruction that touches no memory, stack, or NZCV flags.
    unsafe {
        core::arch::asm!(
            "udot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// Update an RFC 1950 Adler-32 checksum using ARMv8.2 `dotprod` (`udot`) over 128-byte
/// cacheline blocks (4 independent `s1` and `s2` accumulators; overflow-free inside
/// `ADLER_NMAX = 5552` without an inner 255-block `u16` flush).
///
/// # Safety
/// Caller must ensure both `neon` and `dotprod` are available at runtime.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn adler32_update_dotprod(adler: u32, data: &[u8]) -> u32 {
    const WEIGHTS: [[u8; 16]; 8] = [
        [
            128, 127, 126, 125, 124, 123, 122, 121, 120, 119, 118, 117, 116, 115, 114, 113,
        ],
        [
            112, 111, 110, 109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 99, 98, 97,
        ],
        [
            96, 95, 94, 93, 92, 91, 90, 89, 88, 87, 86, 85, 84, 83, 82, 81,
        ],
        [
            80, 79, 78, 77, 76, 75, 74, 73, 72, 71, 70, 69, 68, 67, 66, 65,
        ],
        [
            64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49,
        ],
        [
            48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33,
        ],
        [
            32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
        ],
        [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
    ];
    let mut s1 = (adler & 0xFFFF) % ADLER_MOD;
    let mut s2 = (adler >> 16) % ADLER_MOD;
    let ones = vdupq_n_u8(1);
    // SAFETY: Each row of `WEIGHTS` is 16 readable bytes (align 1).
    let (w0, w1, w2, w3, w4, w5, w6, w7) = unsafe {
        (
            vld1q_u8(WEIGHTS[0].as_ptr()),
            vld1q_u8(WEIGHTS[1].as_ptr()),
            vld1q_u8(WEIGHTS[2].as_ptr()),
            vld1q_u8(WEIGHTS[3].as_ptr()),
            vld1q_u8(WEIGHTS[4].as_ptr()),
            vld1q_u8(WEIGHTS[5].as_ptr()),
            vld1q_u8(WEIGHTS[6].as_ptr()),
            vld1q_u8(WEIGHTS[7].as_ptr()),
        )
    };

    for chunk in data.chunks(ADLER_NMAX) {
        let (b128, rem) = chunk.as_chunks::<128>();
        if !b128.is_empty() {
            let mut s1_0 = vdupq_n_u32(0);
            let mut s1_1 = vdupq_n_u32(0);
            let mut s1_2 = vdupq_n_u32(0);
            let mut s1_3 = vdupq_n_u32(0);
            let mut s2_0 = vdupq_n_u32(0);
            let mut s2_1 = vdupq_n_u32(0);
            let mut s2_2 = vdupq_n_u32(0);
            let mut s2_3 = vdupq_n_u32(0);
            let mut p0 = vdupq_n_u32(0);
            let mut p1 = vdupq_n_u32(0);
            for blk in b128 {
                p0 = vaddq_u32(p0, vaddq_u32(s1_0, s1_1));
                p1 = vaddq_u32(p1, vaddq_u32(s1_2, s1_3));
                let p = blk.as_ptr();
                // SAFETY: `blk` is 128 readable bytes (align 1); `neon` and `dotprod` are active.
                unsafe {
                    let v0 = vld1q_u8(p);
                    let v1 = vld1q_u8(p.add(16));
                    let v2 = vld1q_u8(p.add(32));
                    let v3 = vld1q_u8(p.add(48));
                    s1_0 = udot_u32_u8(s1_0, v0, ones);
                    s1_1 = udot_u32_u8(s1_1, v1, ones);
                    s1_2 = udot_u32_u8(s1_2, v2, ones);
                    s1_3 = udot_u32_u8(s1_3, v3, ones);
                    s2_0 = udot_u32_u8(s2_0, v0, w0);
                    s2_1 = udot_u32_u8(s2_1, v1, w1);
                    s2_2 = udot_u32_u8(s2_2, v2, w2);
                    s2_3 = udot_u32_u8(s2_3, v3, w3);

                    let v4 = vld1q_u8(p.add(64));
                    let v5 = vld1q_u8(p.add(80));
                    let v6 = vld1q_u8(p.add(96));
                    let v7 = vld1q_u8(p.add(112));
                    s1_0 = udot_u32_u8(s1_0, v4, ones);
                    s1_1 = udot_u32_u8(s1_1, v5, ones);
                    s1_2 = udot_u32_u8(s1_2, v6, ones);
                    s1_3 = udot_u32_u8(s1_3, v7, ones);
                    s2_0 = udot_u32_u8(s2_0, v4, w4);
                    s2_1 = udot_u32_u8(s2_1, v5, w5);
                    s2_2 = udot_u32_u8(s2_2, v6, w6);
                    s2_3 = udot_u32_u8(s2_3, v7, w7);
                }
            }
            let s1_sum = vaddq_u32(vaddq_u32(s1_0, s1_1), vaddq_u32(s1_2, s1_3));
            let s2_sum = vaddq_u32(vaddq_u32(s2_0, s2_1), vaddq_u32(s2_2, s2_3));
            let prior = vaddvq_u32(vaddq_u32(p0, p1));
            let k = b128.len() as u32;
            s2 += (s1 * k + prior) * 128 + vaddvq_u32(s2_sum);
            s1 += vaddvq_u32(s1_sum);
        }
        let (b16, tail) = rem.as_chunks::<16>();
        if !b16.is_empty() {
            let mut s1_v = vdupq_n_u32(0);
            let mut s2_v = vdupq_n_u32(0);
            let mut prior_v = vdupq_n_u32(0);
            for blk in b16 {
                prior_v = vaddq_u32(prior_v, s1_v);
                // SAFETY: `blk` is 16 readable bytes (align 1); `neon` and `dotprod` are active.
                unsafe {
                    let v = vld1q_u8(blk.as_ptr());
                    s1_v = udot_u32_u8(s1_v, v, ones);
                    s2_v = udot_u32_u8(s2_v, v, w7);
                }
            }
            let k = b16.len() as u32;
            s2 += (s1 * k + vaddvq_u32(prior_v)) * 16 + vaddvq_u32(s2_v);
            s1 += vaddvq_u32(s1_v);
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

/// Update an RFC 1952 / ISO 3309 (IEEE 802.3) CRC-32 digest using ARMv8 `crc32{d,w,h,b}`.
///
/// # Safety
/// Caller must ensure `crc` is available at runtime.
#[target_feature(enable = "crc")]
pub(crate) unsafe fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut state = !crc;
    let (c8, mut rem) = data.as_chunks::<8>();
    let (c32, c8_rem) = c8.as_chunks::<4>();
    for q in c32 {
        state = __crc32d(state, u64::from_le_bytes(q[0]));
        state = __crc32d(state, u64::from_le_bytes(q[1]));
        state = __crc32d(state, u64::from_le_bytes(q[2]));
        state = __crc32d(state, u64::from_le_bytes(q[3]));
    }
    for w in c8_rem {
        state = __crc32d(state, u64::from_le_bytes(*w));
    }
    if let Some((w, rest)) = rem.split_first_chunk::<4>() {
        state = __crc32w(state, u32::from_le_bytes(*w));
        rem = rest;
    }
    if let Some((h, rest)) = rem.split_first_chunk::<2>() {
        state = __crc32h(state, u16::from_le_bytes(*h));
        rem = rest;
    }
    if let Some(&b) = rem.first() {
        state = __crc32b(state, b);
    }
    !state
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn swap_u16_be_ne(buf: &mut [u8]) {
    #[cfg(target_endian = "little")]
    {
        let (c128, rem) = buf.as_chunks_mut::<128>();
        for blk in c128 {
            let p = blk.as_mut_ptr();
            // SAFETY: `blk` is 128 readable/writable bytes (align 1).
            unsafe {
                let v0 = vld1q_u8(p);
                let v1 = vld1q_u8(p.add(16));
                let v2 = vld1q_u8(p.add(32));
                let v3 = vld1q_u8(p.add(48));
                let v4 = vld1q_u8(p.add(64));
                let v5 = vld1q_u8(p.add(80));
                let v6 = vld1q_u8(p.add(96));
                let v7 = vld1q_u8(p.add(112));
                vst1q_u8(p, vrev16q_u8(v0));
                vst1q_u8(p.add(16), vrev16q_u8(v1));
                vst1q_u8(p.add(32), vrev16q_u8(v2));
                vst1q_u8(p.add(48), vrev16q_u8(v3));
                vst1q_u8(p.add(64), vrev16q_u8(v4));
                vst1q_u8(p.add(80), vrev16q_u8(v5));
                vst1q_u8(p.add(96), vrev16q_u8(v6));
                vst1q_u8(p.add(112), vrev16q_u8(v7));
            }
        }
        let (c16, tail) = rem.as_chunks_mut::<16>();
        for blk in c16 {
            let p = blk.as_mut_ptr();
            // SAFETY: `blk` is 16 readable/writable bytes (align 1).
            unsafe { vst1q_u8(p, vrev16q_u8(vld1q_u8(p))) };
        }
        scalar::swap_u16_be_ne(tail);
    }
    #[cfg(target_endian = "big")]
    {
        let _ = buf;
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn prefix_sum_u8x16(mut v: uint8x16_t, carry: &mut uint8x16_t) -> uint8x16_t {
    let z = vdupq_n_u8(0);
    v = vaddq_u8(v, vextq_u8::<15>(z, v));
    v = vaddq_u8(v, vextq_u8::<14>(z, v));
    v = vaddq_u8(v, vextq_u8::<12>(z, v));
    v = vaddq_u8(v, vextq_u8::<8>(z, v));
    v = vaddq_u8(v, *carry);
    *carry = vdupq_laneq_u8::<15>(v);
    v
}

#[target_feature(enable = "neon")]
#[inline]
fn prefix_sum_bpp4_u8x16(mut v: uint8x16_t, carry: &mut uint8x16_t) -> uint8x16_t {
    let z = vdupq_n_u8(0);
    v = vaddq_u8(v, vextq_u8::<12>(z, v));
    v = vaddq_u8(v, vextq_u8::<8>(z, v));
    v = vaddq_u8(v, *carry);
    *carry = vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u8(v)));
    v
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn png_unfilter_sub(row: &mut [u8], bpp: usize) {
    let mut i = 0usize;
    match bpp {
        3 => {
            let mut cr = vdupq_n_u8(0);
            let mut cg = vdupq_n_u8(0);
            let mut cb = vdupq_n_u8(0);
            let (c48, _) = row.as_chunks_mut::<48>();
            for blk in c48 {
                let p = blk.as_mut_ptr();
                // SAFETY: `blk` is 48 readable/writable bytes (align 1).
                unsafe {
                    let rgb = vld3q_u8(p);
                    let out = uint8x16x3_t(
                        prefix_sum_u8x16(rgb.0, &mut cr),
                        prefix_sum_u8x16(rgb.1, &mut cg),
                        prefix_sum_u8x16(rgb.2, &mut cb),
                    );
                    vst3q_u8(p, out);
                }
                i += 48;
            }
        }
        4 => {
            let mut carry = vdupq_n_u8(0);
            let (c16, _) = row.as_chunks_mut::<16>();
            for blk in c16 {
                let p = blk.as_mut_ptr();
                // SAFETY: `blk` is 16 readable/writable bytes (align 1).
                unsafe {
                    let v = prefix_sum_bpp4_u8x16(vld1q_u8(p), &mut carry);
                    vst1q_u8(p, v);
                }
                i += 16;
            }
        }
        6 => {
            let mut a = vdup_n_u8(0);
            let (c6, _) = row.as_chunks_mut::<6>();
            for px in c6 {
                let x = load_u8x8_arr(&[px[0], px[1], px[2], px[3], px[4], px[5], 0, 0]);
                a = vadd_u8(x, a);
                px.copy_from_slice(&store_u8x8_arr(a)[..6]);
                i += 6;
            }
        }
        8 => {
            let z = vdupq_n_u8(0);
            let mut carry = vdupq_n_u8(0);
            let (c16, _) = row.as_chunks_mut::<16>();
            for blk in c16 {
                let p = blk.as_mut_ptr();
                // SAFETY: `blk` is 16 readable/writable bytes (align 1).
                unsafe {
                    let mut v = vld1q_u8(p);
                    v = vaddq_u8(v, vextq_u8::<8>(z, v));
                    v = vaddq_u8(v, carry);
                    carry = vcombine_u8(vget_high_u8(v), vget_high_u8(v));
                    vst1q_u8(p, v);
                }
                i += 16;
            }
        }
        _ => {
            scalar::png_unfilter_sub(row, bpp);
            return;
        }
    }
    for j in i.max(bpp)..row.len() {
        row[j] = row[j].wrapping_add(row[j - bpp]);
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn png_unfilter_up(row: &mut [u8], prev: &[u8]) {
    let n = row.len().min(prev.len());
    let (r128, rr) = row[..n].as_chunks_mut::<128>();
    let (p128, pr) = prev[..n].as_chunks::<128>();
    for (rc, pc) in r128.iter_mut().zip(p128.iter()) {
        let rp = rc.as_mut_ptr();
        let pp = pc.as_ptr();
        // SAFETY: `rc` and `pc` are disjoint 128-byte arrays (align 1).
        unsafe {
            vst1q_u8(rp, vaddq_u8(vld1q_u8(rp), vld1q_u8(pp)));
            vst1q_u8(
                rp.add(16),
                vaddq_u8(vld1q_u8(rp.add(16)), vld1q_u8(pp.add(16))),
            );
            vst1q_u8(
                rp.add(32),
                vaddq_u8(vld1q_u8(rp.add(32)), vld1q_u8(pp.add(32))),
            );
            vst1q_u8(
                rp.add(48),
                vaddq_u8(vld1q_u8(rp.add(48)), vld1q_u8(pp.add(48))),
            );
            vst1q_u8(
                rp.add(64),
                vaddq_u8(vld1q_u8(rp.add(64)), vld1q_u8(pp.add(64))),
            );
            vst1q_u8(
                rp.add(80),
                vaddq_u8(vld1q_u8(rp.add(80)), vld1q_u8(pp.add(80))),
            );
            vst1q_u8(
                rp.add(96),
                vaddq_u8(vld1q_u8(rp.add(96)), vld1q_u8(pp.add(96))),
            );
            vst1q_u8(
                rp.add(112),
                vaddq_u8(vld1q_u8(rp.add(112)), vld1q_u8(pp.add(112))),
            );
        }
    }
    let (r16, rt) = rr.as_chunks_mut::<16>();
    let (p16, pt) = pr.as_chunks::<16>();
    for (rc, pc) in r16.iter_mut().zip(p16.iter()) {
        let rp = rc.as_mut_ptr();
        // SAFETY: `rc` and `pc` are disjoint 16-byte arrays (align 1).
        unsafe { vst1q_u8(rp, vaddq_u8(vld1q_u8(rp), vld1q_u8(pc.as_ptr()))) };
    }
    scalar::png_unfilter_up(rt, pt);
}

#[target_feature(enable = "neon")]
#[inline]
fn png_unfilter_avg_step<const BPP: usize>(row: &mut [u8], prev: &[u8]) {
    let n = row.len().min(prev.len());
    let mut a = vdup_n_u8(0);
    let mut i = 0usize;
    let (rc, _) = row[..n].as_chunks_mut::<BPP>();
    let (pc, _) = prev[..n].as_chunks::<BPP>();
    for (rx, pb) in rc.iter_mut().zip(pc.iter()) {
        let mut xb = [0u8; 8];
        let mut bb = [0u8; 8];
        xb[..BPP].copy_from_slice(rx);
        bb[..BPP].copy_from_slice(pb);
        a = vadd_u8(load_u8x8_arr(&xb), vhadd_u8(a, load_u8x8_arr(&bb)));
        rx.copy_from_slice(&store_u8x8_arr(a)[..BPP]);
        i += BPP;
    }
    for j in i..n {
        let left = if j >= BPP { row[j - BPP] } else { 0 };
        let avg = ((u16::from(left) + u16::from(prev[j])) >> 1) as u8;
        row[j] = row[j].wrapping_add(avg);
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn png_unfilter_avg(row: &mut [u8], prev: &[u8], bpp: usize) {
    match bpp {
        3 => png_unfilter_avg_step::<3>(row, prev),
        4 => png_unfilter_avg_step::<4>(row, prev),
        6 => png_unfilter_avg_step::<6>(row, prev),
        8 => png_unfilter_avg_step::<8>(row, prev),
        _ => scalar::png_unfilter_avg(row, prev, bpp),
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn paeth_u8x8(a: uint8x8_t, b: uint8x8_t, c: uint8x8_t) -> uint8x8_t {
    // `vsubl_u8` computes exact `u16(x) - u16(y)` mod 2^16, i.e. signed `[-255, 255]`.
    let da = vreinterpretq_s16_u16(vsubl_u8(b, c));
    let db = vreinterpretq_s16_u16(vsubl_u8(a, c));
    let pa = vabsq_s16(da);
    let pb = vabsq_s16(db);
    let pc = vabsq_s16(vaddq_s16(da, db));
    let bc_mask = vmovn_u16(vcleq_s16(pb, pc));
    let best = vminq_s16(pb, pc);
    let a_mask = vmovn_u16(vcleq_s16(pa, best));
    vbsl_u8(a_mask, a, vbsl_u8(bc_mask, b, c))
}

#[target_feature(enable = "neon")]
#[inline]
fn png_unfilter_paeth_step<const BPP: usize>(row: &mut [u8], prev: &[u8]) {
    let n = row.len().min(prev.len());
    let mut a = vdup_n_u8(0);
    let mut c = vdup_n_u8(0);
    let mut i = 0usize;
    let (rc, _) = row[..n].as_chunks_mut::<BPP>();
    let (pc, _) = prev[..n].as_chunks::<BPP>();
    for (rx, pb) in rc.iter_mut().zip(pc.iter()) {
        let mut xb = [0u8; 8];
        let mut bb = [0u8; 8];
        xb[..BPP].copy_from_slice(rx);
        bb[..BPP].copy_from_slice(pb);
        let b = load_u8x8_arr(&bb);
        a = vadd_u8(load_u8x8_arr(&xb), paeth_u8x8(a, b, c));
        c = b;
        rx.copy_from_slice(&store_u8x8_arr(a)[..BPP]);
        i += BPP;
    }
    for j in i..n {
        let (left, ul) = if j >= BPP {
            (row[j - BPP], prev[j - BPP])
        } else {
            (0, 0)
        };
        row[j] = row[j].wrapping_add(paeth_predict(left, prev[j], ul));
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn png_unfilter_paeth(row: &mut [u8], prev: &[u8], bpp: usize) {
    match bpp {
        3 => png_unfilter_paeth_step::<3>(row, prev),
        4 => png_unfilter_paeth_step::<4>(row, prev),
        6 => png_unfilter_paeth_step::<6>(row, prev),
        8 => png_unfilter_paeth_step::<8>(row, prev),
        _ => scalar::png_unfilter_paeth(row, prev, bpp),
    }
}

// ============================================================================
// JPEG NEON kernels (exact non-FMA IEEE-754 & Q16 parity)
// ============================================================================

#[target_feature(enable = "neon")]
#[inline]
fn jpeg_idct_1d_x4(x: [float32x4_t; 8], scale: f32) -> [float32x4_t; 8] {
    let zero = vdupq_n_f32(0.0);
    let ze = vmulq_n_f32(vaddq_f32(x[2], x[6]), JPEG_F32_C6 * scale);
    let t2 = vaddq_f32(ze, vmulq_n_f32(x[6], JPEG_F32_NC2_NC6 * scale));
    let t3 = vaddq_f32(ze, vmulq_n_f32(x[2], JPEG_F32_C2_NC6 * scale));
    let t0 = vaddq_f32(vmulq_n_f32(vaddq_f32(x[0], x[4]), scale), zero);
    let t1 = vaddq_f32(vmulq_n_f32(vsubq_f32(x[0], x[4]), scale), zero);
    let e0 = vaddq_f32(t0, t3);
    let e3 = vsubq_f32(t0, t3);
    let e1 = vaddq_f32(t1, t2);
    let e2 = vsubq_f32(t1, t2);

    let z1s = vaddq_f32(x[7], x[1]);
    let z2s = vaddq_f32(x[5], x[3]);
    let z3s = vaddq_f32(x[7], x[3]);
    let z4s = vaddq_f32(x[5], x[1]);
    let z5 = vmulq_n_f32(vaddq_f32(z3s, z4s), JPEG_F32_Z5 * scale);
    let z1 = vmulq_n_f32(z1s, JPEG_F32_Z1 * scale);
    let z2 = vmulq_n_f32(z2s, JPEG_F32_Z2 * scale);
    let z3 = vaddq_f32(vmulq_n_f32(z3s, JPEG_F32_Z3 * scale), z5);
    let z4 = vaddq_f32(vmulq_n_f32(z4s, JPEG_F32_Z4 * scale), z5);
    let o0 = vaddq_f32(vmulq_n_f32(x[7], JPEG_F32_T0 * scale), vaddq_f32(z1, z3));
    let o1 = vaddq_f32(vmulq_n_f32(x[5], JPEG_F32_T1 * scale), vaddq_f32(z2, z4));
    let o2 = vaddq_f32(vmulq_n_f32(x[3], JPEG_F32_T2 * scale), vaddq_f32(z2, z3));
    let o3 = vaddq_f32(vmulq_n_f32(x[1], JPEG_F32_T3 * scale), vaddq_f32(z1, z4));

    [
        vaddq_f32(e0, o3),
        vaddq_f32(e1, o2),
        vaddq_f32(e2, o1),
        vaddq_f32(e3, o0),
        vsubq_f32(e3, o0),
        vsubq_f32(e2, o1),
        vsubq_f32(e1, o2),
        vsubq_f32(e0, o3),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
fn jpeg_clamp_u16x4(v: float32x4_t) -> uint16x4_t {
    let lo = vdupq_n_f32(-128.0);
    let hi = vdupq_n_f32(127.0);
    let bias = vdupq_n_f32(384.5);
    let v = vbslq_f32(vcgtq_f32(v, lo), v, lo);
    let v = vminq_f32(v, hi);
    vmovn_u32(vshrq_n_u32::<15>(vreinterpretq_u32_f32(vaddq_f32(v, bias))))
}

#[target_feature(enable = "neon")]
#[inline]
fn jpeg_idct_8x8_t_impl<const LOW4: bool>(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    let Some(need) = stride.checked_mul(7).and_then(|v| v.checked_add(8)) else {
        return;
    };
    if stride < 8 || out.len() < need {
        return;
    }
    let zero = vdupq_n_f32(0.0);
    let load_col = |c: usize, off: usize| -> float32x4_t {
        // SAFETY: `c < 8` and `off` is `0` or `4`, so 4 aligned `i32`s exist in `block_t[c]`.
        let v = unsafe { vld1q_s32(block_t[c].as_ptr().add(off)) };
        vcvtq_f32_s32(v)
    };
    let in_top = if LOW4 {
        [
            load_col(0, 0),
            load_col(1, 0),
            load_col(2, 0),
            load_col(3, 0),
            zero,
            zero,
            zero,
            zero,
        ]
    } else {
        core::array::from_fn(|c| load_col(c, 0))
    };
    let rt = jpeg_idct_1d_x4(in_top, 1.0);
    let tl = transpose_4x4_f32([rt[0], rt[1], rt[2], rt[3]]);
    let tr = transpose_4x4_f32([rt[4], rt[5], rt[6], rt[7]]);

    let (bl, br) = if LOW4 {
        ([zero; 4], [zero; 4])
    } else {
        let in_bot = core::array::from_fn(|c| load_col(c, 4));
        let rb = jpeg_idct_1d_x4(in_bot, 1.0);
        (
            transpose_4x4_f32([rb[0], rb[1], rb[2], rb[3]]),
            transpose_4x4_f32([rb[4], rb[5], rb[6], rb[7]]),
        )
    };

    let cl = jpeg_idct_1d_x4(
        [tl[0], tl[1], tl[2], tl[3], bl[0], bl[1], bl[2], bl[3]],
        0.125,
    );
    let cr = jpeg_idct_1d_x4(
        [tr[0], tr[1], tr[2], tr[3], br[0], br[1], br[2], br[3]],
        0.125,
    );
    let out_ptr = out.as_mut_ptr();
    for r in 0..8 {
        let packed = vmovn_u16(vcombine_u16(
            jpeg_clamp_u16x4(cl[r]),
            jpeg_clamp_u16x4(cr[r]),
        ));
        // SAFETY: `r < 8` and `out.len() >= 7 * stride + 8`, so 8 writable bytes exist at `r * stride`.
        unsafe { vst1_u8(out_ptr.add(r * stride), packed) };
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn jpeg_idct_8x8_t(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    jpeg_idct_8x8_t_impl::<false>(block_t, out, stride);
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn jpeg_idct_8x8_t_low4(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    jpeg_idct_8x8_t_impl::<true>(block_t, out, stride);
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn jpeg_ycbcr_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
    let n = y.len().min(cb.len()).min(cr.len()).min(out.len() / 3);
    let (yc, yr) = y[..n].as_chunks::<8>();
    let (cbc, cbr) = cb[..n].as_chunks::<8>();
    let (crc, crr) = cr[..n].as_chunks::<8>();
    let (oc, or) = out[..n * 3].as_chunks_mut::<24>();
    let c128 = vdupq_n_s16(128);
    let eval4 =
        |y4: int16x4_t, cb4: int16x4_t, cr4: int16x4_t| -> (int16x4_t, int16x4_t, int16x4_t) {
            let ys = vshlq_n_s32::<16>(vmovl_s16(y4));
            let cbs = vmovl_s16(cb4);
            let crs = vmovl_s16(cr4);
            let r = vqrshrn_n_s32::<16>(vmlaq_n_s32(ys, crs, 91_881));
            let g = vqrshrn_n_s32::<16>(vmlsq_n_s32(vmlsq_n_s32(ys, cbs, 22_553), crs, 46_802));
            let b = vqrshrn_n_s32::<16>(vmlaq_n_s32(ys, cbs, 116_130));
            (r, g, b)
        };
    for (((y8, cb8), cr8), dst) in yc.iter().zip(cbc).zip(crc).zip(oc) {
        let y16 = vreinterpretq_s16_u16(vmovl_u8(load_u8x8_arr(y8)));
        let cb16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(load_u8x8_arr(cb8))), c128);
        let cr16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(load_u8x8_arr(cr8))), c128);
        let (rl, gl, bl) = eval4(vget_low_s16(y16), vget_low_s16(cb16), vget_low_s16(cr16));
        let (rh, gh, bh) = eval4(vget_high_s16(y16), vget_high_s16(cb16), vget_high_s16(cr16));
        let rgb = uint8x8x3_t(
            vqmovun_s16(vcombine_s16(rl, rh)),
            vqmovun_s16(vcombine_s16(gl, gh)),
            vqmovun_s16(vcombine_s16(bl, bh)),
        );
        // SAFETY: `dst` is 24 writable bytes (align 1).
        unsafe { vst3_u8(dst.as_mut_ptr(), rgb) };
    }
    scalar::jpeg_ycbcr_to_rgb(yr, cbr, crr, or);
}

#[target_feature(enable = "neon")]
#[inline]
fn upsample_h2v2_pairs8(
    nl: uint8x8_t,
    nr: uint8x8_t,
    fl: uint8x8_t,
    fr: uint8x8_t,
) -> (uint8x8_t, uint8x8_t) {
    let a = vmlaq_n_u16(vmovl_u8(fl), vmovl_u8(nl), 3);
    let b = vmlaq_n_u16(vmovl_u8(fr), vmovl_u8(nr), 3);
    let o0 = vrshrn_n_u16::<4>(vmlaq_n_u16(b, a, 3));
    let o1 = vrshrn_n_u16::<4>(vmlaq_n_u16(a, b, 3));
    (o0, o1)
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn jpeg_upsample_h2v2(near: &[u8], far: &[u8], out: &mut [u8]) {
    let in_w = near.len().min(far.len()).min(out.len() / 2);
    if in_w < 2 {
        scalar::jpeg_upsample_h2v2(near, far, out);
        return;
    }
    let t0 = 3 * u16::from(near[0]) + u16::from(far[0]);
    out[0] = ((t0 + 2) >> 2) as u8;
    let pairs = in_w - 1;
    let mut i = 0usize;
    let (nl_c, _) = near[..pairs].as_chunks::<8>();
    let (nr_c, _) = near[1..in_w].as_chunks::<8>();
    let (fl_c, _) = far[..pairs].as_chunks::<8>();
    let (fr_c, _) = far[1..in_w].as_chunks::<8>();
    let (out_c, _) = out[1..1 + pairs * 2].as_chunks_mut::<16>();
    for ((((nl, nr), fl), fr), dst) in nl_c.iter().zip(nr_c).zip(fl_c).zip(fr_c).zip(out_c) {
        let (o0, o1) = upsample_h2v2_pairs8(
            load_u8x8_arr(nl),
            load_u8x8_arr(nr),
            load_u8x8_arr(fl),
            load_u8x8_arr(fr),
        );
        // SAFETY: `dst` is 16 writable bytes (align 1).
        unsafe { vst2_u8(dst.as_mut_ptr(), uint8x8x2_t(o0, o1)) };
        i += 8;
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

// ============================================================================
// WebP VP8L & VP8 NEON kernels
// ============================================================================

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vp8l_subtract_green(px: &mut [[u8; 4]]) {
    let (c16, rem) = px.as_chunks_mut::<16>();
    for blk in c16 {
        let p = blk.as_mut_ptr().cast::<u8>();
        // SAFETY: `blk` is 16 RGBA8 pixels = 64 readable/writable bytes (align 1).
        unsafe {
            let mut rgba = vld4q_u8(p);
            rgba.0 = vaddq_u8(rgba.0, rgba.1);
            rgba.2 = vaddq_u8(rgba.2, rgba.1);
            vst4q_u8(p, rgba);
        }
    }
    scalar::vp8l_subtract_green(rem);
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vp8l_inverse_color_run(px: &mut [[u8; 4]], r2b: i8, g2b: i8, g2r: i8) {
    let (c8, rem) = px.as_chunks_mut::<8>();
    let vr2b = vdup_n_s8(r2b);
    let vg2b = vdup_n_s8(g2b);
    let vg2r = vdup_n_s8(g2r);
    for blk in c8 {
        let p = blk.as_mut_ptr().cast::<u8>();
        // SAFETY: `blk` is 8 RGBA8 pixels = 32 readable/writable bytes (align 1).
        unsafe {
            let mut rgba = vld4_u8(p);
            let gs = vreinterpret_s8_u8(rgba.1);
            let dr = vreinterpret_u8_s8(vshrn_n_s16::<5>(vmull_s8(vg2r, gs)));
            let nr = vadd_u8(rgba.0, dr);
            let db1 = vreinterpret_u8_s8(vshrn_n_s16::<5>(vmull_s8(vg2b, gs)));
            let db2 = vreinterpret_u8_s8(vshrn_n_s16::<5>(vmull_s8(vr2b, vreinterpret_s8_u8(nr))));
            rgba.0 = nr;
            rgba.2 = vadd_u8(vadd_u8(rgba.2, db1), db2);
            vst4_u8(p, rgba);
        }
    }
    scalar::vp8l_inverse_color_run(rem, r2b, g2b, g2r);
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vp8l_predictor_run(
    mode: u8,
    prev_win: &[[u8; 4]],
    cur: &mut [[u8; 4]],
    mut left: [u8; 4],
) -> [u8; 4] {
    let n = cur.len().min(prev_win.len().saturating_sub(2));
    if n == 0 {
        return left;
    }
    let cur = &mut cur[..n];
    match mode {
        0 => {
            let alpha_arr = [0u8, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
            // SAFETY: `alpha_arr` is 16 readable bytes (align 1).
            let add = unsafe { vld1q_u8(alpha_arr.as_ptr()) };
            let (c4, rem) = cur.as_chunks_mut::<4>();
            for blk in c4 {
                let p = blk.as_mut_ptr().cast::<u8>();
                // SAFETY: `blk` is 16 readable/writable bytes (align 1).
                unsafe { vst1q_u8(p, vaddq_u8(vld1q_u8(p), add)) };
            }
            for px in rem {
                px[3] = px[3].wrapping_add(255);
            }
            cur[n - 1]
        }
        1 => {
            let seed = [
                left[0], left[1], left[2], left[3], left[0], left[1], left[2], left[3], left[0],
                left[1], left[2], left[3], left[0], left[1], left[2], left[3],
            ];
            // SAFETY: `seed` is 16 readable bytes (align 1).
            let mut carry = unsafe { vld1q_u8(seed.as_ptr()) };
            let (c4, rem) = cur.as_chunks_mut::<4>();
            for blk in c4.iter_mut() {
                let p = blk.as_mut_ptr().cast::<u8>();
                // SAFETY: `blk` is 16 readable/writable bytes (align 1).
                unsafe {
                    let v = prefix_sum_bpp4_u8x16(vld1q_u8(p), &mut carry);
                    vst1q_u8(p, v);
                }
            }
            if let Some(last) = c4.last() {
                left = last[3];
            }
            for px in rem {
                for k in 0..4 {
                    px[k] = px[k].wrapping_add(left[k]);
                }
                left = *px;
            }
            left
        }
        2..=4 => {
            let off = match mode {
                2 => 1,
                3 => 2,
                _ => 0,
            };
            // SAFETY: Caller already ensured `neon` is available at runtime.
            unsafe {
                png_unfilter_up(
                    cur.as_flattened_mut(),
                    prev_win[off..off + n].as_flattened(),
                );
            }
            cur[n - 1]
        }
        8 | 9 => {
            let off = usize::from(mode == 9);
            let (c4, cr) = cur.as_chunks_mut::<4>();
            let (a4, ar) = prev_win[off..off + n].as_chunks::<4>();
            let (b4, br) = prev_win[off + 1..off + 1 + n].as_chunks::<4>();
            for ((cc, aa), bb) in c4.iter_mut().zip(a4).zip(b4) {
                let cp = cc.as_mut_ptr().cast::<u8>();
                // SAFETY: `cc`, `aa`, `bb` are disjoint 16-byte arrays (align 1).
                unsafe {
                    let avg = vhaddq_u8(
                        vld1q_u8(aa.as_ptr().cast::<u8>()),
                        vld1q_u8(bb.as_ptr().cast::<u8>()),
                    );
                    vst1q_u8(cp, vaddq_u8(vld1q_u8(cp), avg));
                }
            }
            for ((cc, aa), bb) in cr.iter_mut().zip(ar).zip(br) {
                for k in 0..4 {
                    cc[k] = cc[k].wrapping_add(((u16::from(aa[k]) + u16::from(bb[k])) >> 1) as u8);
                }
            }
            cur[n - 1]
        }
        _ => {
            let mut l = load_u8x4_zero(left);
            for (i, px) in cur.iter_mut().enumerate() {
                let tl = load_u8x4_zero(prev_win[i]);
                let t = load_u8x4_zero(prev_win[i + 1]);
                let tr = load_u8x4_zero(prev_win[i + 2]);
                let pred = match mode {
                    5 => vhadd_u8(vhadd_u8(l, tr), t),
                    6 => vhadd_u8(l, tl),
                    7 => vhadd_u8(l, t),
                    10 => vhadd_u8(vhadd_u8(l, tl), vhadd_u8(t, tr)),
                    11 => {
                        let pl = vaddlv_u8(vabd_u8(t, tl));
                        let pt = vaddlv_u8(vabd_u8(l, tl));
                        if pl < pt { l } else { t }
                    }
                    12 => {
                        let sum = vreinterpretq_s16_u16(vaddl_u8(l, t));
                        let tli = vreinterpretq_s16_u16(vmovl_u8(tl));
                        vqmovun_s16(vsubq_s16(sum, tli))
                    }
                    _ => {
                        let a = vhadd_u8(l, t);
                        let ai = vreinterpretq_s16_u16(vmovl_u8(a));
                        let d = vreinterpretq_s16_u16(vsubl_u8(a, tl));
                        // Truncating `d / 2` toward zero: `(d + (d < 0 ? 1 : 0)) >> 1`.
                        let sign =
                            vreinterpretq_s16_u16(vshrq_n_u16::<15>(vreinterpretq_u16_s16(d)));
                        let half = vshrq_n_s16::<1>(vaddq_s16(d, sign));
                        vqmovun_s16(vaddq_s16(ai, half))
                    }
                };
                l = vadd_u8(load_u8x4_zero(*px), pred);
                *px = store_u8x4_low(l);
            }
            store_u8x4_low(l)
        }
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn rgba_to_rgb_compact(buf: &mut [u8]) -> usize {
    let n = buf.len() / 4;
    let ptr = buf.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= buf.len() / 4`, so `i * 4 + 64 <= buf.len()` and
        // `i * 3 + 48 <= i * 4 + 64`; `vld4q_u8` completes before `vst3q_u8` writes back.
        unsafe {
            let rgba = vld4q_u8(ptr.add(i * 4));
            vst3q_u8(ptr.add(i * 3), uint8x16x3_t(rgba.0, rgba.1, rgba.2));
        }
        i += 16;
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

#[target_feature(enable = "neon")]
#[inline]
fn vp8_idct_1d_s32(c: [int32x4_t; 4]) -> [int32x4_t; 4] {
    let a1 = vaddq_s32(c[0], c[2]);
    let b1 = vsubq_s32(c[0], c[2]);
    let c1_sin = vshrq_n_s32::<16>(vmulq_n_s32(c[1], VP8_SINPI8SQRT2));
    let c3_sin = vshrq_n_s32::<16>(vmulq_n_s32(c[3], VP8_SINPI8SQRT2));
    let c1_cos = vaddq_s32(
        c[1],
        vshrq_n_s32::<16>(vmulq_n_s32(c[1], VP8_COSPI8SQRT2MINUS1)),
    );
    let c3_cos = vaddq_s32(
        c[3],
        vshrq_n_s32::<16>(vmulq_n_s32(c[3], VP8_COSPI8SQRT2MINUS1)),
    );
    let t = vsubq_s32(c1_sin, c3_cos);
    let d = vaddq_s32(c1_cos, c3_sin);
    [
        vaddq_s32(a1, d),
        vaddq_s32(b1, t),
        vsubq_s32(b1, t),
        vsubq_s32(a1, d),
    ]
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vp8_idct_4x4_add(dst: &mut [u8], stride: usize, coeffs: &[i32; 16]) {
    let Some(need) = stride.checked_mul(3).and_then(|v| v.checked_add(4)) else {
        return;
    };
    if stride < 4 || dst.len() < need {
        return;
    }
    let cp = coeffs.as_ptr();
    // SAFETY: `coeffs` is 16 aligned readable `i32`s.
    let rows = unsafe {
        [
            vld1q_s32(cp),
            vld1q_s32(cp.add(4)),
            vld1q_s32(cp.add(8)),
            vld1q_s32(cp.add(12)),
        ]
    };
    // For `|c| <= 15_000`, `|tmp| <= 57_716` and `|tmp * 35_468| <= 2_047_071_088 < i32::MAX`.
    // `vqabsq_s32` saturates `i32::MIN` to `i32::MAX`, cleanly routing it to the `i64` fallback.
    let mx = vmaxq_s32(
        vmaxq_s32(vqabsq_s32(rows[0]), vqabsq_s32(rows[1])),
        vmaxq_s32(vqabsq_s32(rows[2]), vqabsq_s32(rows[3])),
    );
    if vmaxvq_s32(mx) > 15_000 {
        scalar::vp8_idct_4x4_add(dst, stride, coeffs);
        return;
    }
    let tmp = transpose_4x4_s32(vp8_idct_1d_s32(rows));
    let out_cols = vp8_idct_1d_s32(tmp).map(|v| vrshrq_n_s32::<3>(v));
    let out_rows = transpose_4x4_s32(out_cols);
    let r01 = vcombine_s16(vqmovn_s32(out_rows[0]), vqmovn_s32(out_rows[1]));
    let r23 = vcombine_s16(vqmovn_s32(out_rows[2]), vqmovn_s32(out_rows[3]));
    let load_pair = |buf: &[u8], r0: usize, r1: usize| -> uint8x8_t {
        let mut p = [0u8; 8];
        p[..4].copy_from_slice(&buf[r0 * stride..r0 * stride + 4]);
        p[4..].copy_from_slice(&buf[r1 * stride..r1 * stride + 4]);
        load_u8x8_arr(&p)
    };
    let d01 = vreinterpretq_s16_u16(vmovl_u8(load_pair(dst, 0, 1)));
    let d23 = vreinterpretq_s16_u16(vmovl_u8(load_pair(dst, 2, 3)));
    let s01 = store_u8x8_arr(vqmovun_s16(vqaddq_s16(d01, r01)));
    let s23 = store_u8x8_arr(vqmovun_s16(vqaddq_s16(d23, r23)));
    dst[..4].copy_from_slice(&s01[..4]);
    dst[stride..stride + 4].copy_from_slice(&s01[4..]);
    dst[2 * stride..2 * stride + 4].copy_from_slice(&s23[..4]);
    dst[3 * stride..3 * stride + 4].copy_from_slice(&s23[4..]);
}

#[target_feature(enable = "neon")]
#[inline]
fn vp8_yuv_to_rgb_x8(
    y: uint8x8_t,
    u: uint8x8_t,
    v: uint8x8_t,
) -> (uint8x8_t, uint8x8_t, uint8x8_t) {
    let y16 = vreinterpretq_s16_u16(vmovl_u8(y));
    let u16v = vreinterpretq_s16_u16(vmovl_u8(u));
    let v16 = vreinterpretq_s16_u16(vmovl_u8(v));
    let rb = vdupq_n_s32(VP8_R_BIAS);
    let gb = vdupq_n_s32(VP8_G_BIAS);
    let bb = vdupq_n_s32(VP8_B_BIAS);
    let eval4 = |y4: int16x4_t, u4: int16x4_t, v4: int16x4_t| {
        let yy = vmulq_n_s32(vmovl_s16(y4), VP8_Y_COEFF);
        let ui = vmovl_s16(u4);
        let vi = vmovl_s16(v4);
        let r = vqshrn_n_s32::<14>(vmlaq_n_s32(vaddq_s32(yy, rb), vi, VP8_VR_COEFF));
        let g = vqshrn_n_s32::<14>(vmlsq_n_s32(
            vmlsq_n_s32(vaddq_s32(yy, gb), ui, VP8_UG_COEFF),
            vi,
            VP8_VG_COEFF,
        ));
        let b = vqshrn_n_s32::<14>(vmlaq_n_s32(vaddq_s32(yy, bb), ui, VP8_UB_COEFF));
        (r, g, b)
    };
    let (rl, gl, bl) = eval4(vget_low_s16(y16), vget_low_s16(u16v), vget_low_s16(v16));
    let (rh, gh, bh) = eval4(vget_high_s16(y16), vget_high_s16(u16v), vget_high_s16(v16));
    (
        vqmovun_s16(vcombine_s16(rl, rh)),
        vqmovun_s16(vcombine_s16(gl, gh)),
        vqmovun_s16(vcombine_s16(bl, bh)),
    )
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vp8_upsample_yuv_row<const BPP: usize>(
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
        let [r, g, b] = vp8_yuv_to_rgb_px(yv, uv, vv);
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        if BPP == 4 && !preserve_alpha {
            dst[3] = 255;
        }
    };
    let uc_first = 3 * u16::from(u_near[0]) + u16::from(u_far[0]);
    let vc_first = 3 * u16::from(v_near[0]) + u16::from(v_far[0]);
    write_px(
        &mut out[..BPP],
        y[0],
        ((uc_first + 2) >> 2) as u8,
        ((vc_first + 2) >> 2) as u8,
    );

    let pairs = uv_w - 1;
    let opaque = vdupq_n_u8(255);
    let mut k = 0usize;
    while k + 8 <= pairs {
        let x1 = 2 * k + 1;
        let o1 = x1 * BPP;
        // SAFETY: `k + 8 <= pairs = uv_w - 1`, so `k + 9 <= uv_w` and
        // `x1 + 16 = 2 * (k + 8) + 1 <= 2 * uv_w - 1 <= width <= out.len() / BPP`.
        unsafe {
            let (uo0, uo1) = upsample_h2v2_pairs8(
                vld1_u8(u_near.as_ptr().add(k)),
                vld1_u8(u_near.as_ptr().add(k + 1)),
                vld1_u8(u_far.as_ptr().add(k)),
                vld1_u8(u_far.as_ptr().add(k + 1)),
            );
            let (vo0, vo1) = upsample_h2v2_pairs8(
                vld1_u8(v_near.as_ptr().add(k)),
                vld1_u8(v_near.as_ptr().add(k + 1)),
                vld1_u8(v_far.as_ptr().add(k)),
                vld1_u8(v_far.as_ptr().add(k + 1)),
            );
            let y16 = vld1q_u8(y.as_ptr().add(x1));
            let (r0, g0, b0) =
                vp8_yuv_to_rgb_x8(vget_low_u8(y16), vzip1_u8(uo0, uo1), vzip1_u8(vo0, vo1));
            let (r1, g1, b1) =
                vp8_yuv_to_rgb_x8(vget_high_u8(y16), vzip2_u8(uo0, uo1), vzip2_u8(vo0, vo1));
            let r = vcombine_u8(r0, r1);
            let g = vcombine_u8(g0, g1);
            let b = vcombine_u8(b0, b1);
            let dp = out.as_mut_ptr().add(o1);
            if BPP == 3 {
                vst3q_u8(dp, uint8x16x3_t(r, g, b));
            } else {
                let a = if preserve_alpha {
                    vld4q_u8(dp).3
                } else {
                    opaque
                };
                vst4q_u8(dp, uint8x16x4_t(r, g, b, a));
            }
        }
        k += 8;
    }

    let mut uc0 = 3 * u16::from(u_near[k]) + u16::from(u_far[k]);
    let mut vc0 = 3 * u16::from(v_near[k]) + u16::from(v_far[k]);
    for j in k..pairs {
        let uc1 = 3 * u16::from(u_near[j + 1]) + u16::from(u_far[j + 1]);
        let vc1 = 3 * u16::from(v_near[j + 1]) + u16::from(v_far[j + 1]);
        let x1 = 2 * j + 1;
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

// ============================================================================
// OpenEXR binary16, PIZ & DWA NEON kernels (exact non-FMA IEEE-754 parity)
// ============================================================================

#[target_feature(enable = "neon")]
#[inline]
fn f16_to_f32_bits_x4(h: uint16x4_t) -> uint32x4_t {
    let h32 = vmovl_u16(h);
    let sign = vshlq_n_u32::<16>(vandq_u32(h32, vdupq_n_u32(0x8000)));
    let abs = vandq_u32(h32, vdupq_n_u32(0x7fff));
    let m = vshlq_n_u32::<13>(abs);
    let c0400 = vdupq_n_u32(0x0400);
    let is_norm = vcltq_u32(vsubq_u32(abs, c0400), vdupq_n_u32(0x7800));
    let is_sub = vcltq_u32(abs, c0400);
    let norm = vaddq_u32(m, vdupq_n_u32(0x3800_0000));
    let magic_u = vdupq_n_u32(0x3880_0000);
    let sub = vreinterpretq_u32_f32(vsubq_f32(
        vreinterpretq_f32_u32(vorrq_u32(magic_u, m)),
        vreinterpretq_f32_u32(magic_u),
    ));
    let inf_nan = vaddq_u32(m, vdupq_n_u32(0x7000_0000));
    let body = vbslq_u32(is_norm, norm, vbslq_u32(is_sub, sub, inf_nan));
    vorrq_u32(sign, body)
}

#[target_feature(enable = "neon")]
#[inline]
fn f32_to_f16_bits_x4(f: float32x4_t) -> uint16x4_t {
    let bits = vreinterpretq_u32_f32(f);
    let sign = vandq_u32(vshrq_n_u32::<16>(bits), vdupq_n_u32(0x8000));
    let abs = vandq_u32(bits, vdupq_n_u32(0x7fff_ffff));
    let c_min_norm = vdupq_n_u32(0x3880_0000);
    let one = vdupq_n_u32(1);
    let is_norm = vcltq_u32(vsubq_u32(abs, c_min_norm), vdupq_n_u32(0x0f00_0000));
    let odd = vandq_u32(vshrq_n_u32::<13>(abs), one);
    let rounded = vaddq_u32(vaddq_u32(abs, vdupq_n_u32(0x0000_0fff)), odd);
    let norm = vshrq_n_u32::<13>(vsubq_u32(rounded, vdupq_n_u32(0x3800_0000)));
    if vminvq_u32(is_norm) != 0 {
        return vmovn_u32(vorrq_u32(sign, norm));
    }
    let is_small = vcltq_u32(abs, c_min_norm);
    let is_zero = vcltq_u32(abs, vdupq_n_u32(0x3300_0000));
    let exp = vreinterpretq_s32_u32(vshrq_n_u32::<23>(abs));
    let shift = vminq_s32(
        vmaxq_s32(vsubq_s32(vdupq_n_s32(126), exp), vdupq_n_s32(1)),
        vdupq_n_s32(31),
    );
    let neg_shift = vnegq_s32(shift);
    let mant = vorrq_u32(
        vandq_u32(abs, vdupq_n_u32(0x007f_ffff)),
        vdupq_n_u32(0x0080_0000),
    );
    let round_bit = vshlq_u32(one, vsubq_s32(shift, vdupq_n_s32(1)));
    let sub_odd = vandq_u32(vshlq_u32(mant, neg_shift), one);
    let sub_val = vshlq_u32(
        vaddq_u32(vsubq_u32(vaddq_u32(mant, round_bit), one), sub_odd),
        neg_shift,
    );
    let small = vbslq_u32(is_zero, vdupq_n_u32(0), sub_val);
    let is_nan = vcgtq_u32(abs, vdupq_n_u32(0x7f80_0000));
    let nan_val = vorrq_u32(
        vdupq_n_u32(0x7e00),
        vandq_u32(vshrq_n_u32::<13>(abs), vdupq_n_u32(0x03ff)),
    );
    let big = vbslq_u32(is_nan, nan_val, vdupq_n_u32(0x7c00));
    let body = vbslq_u32(is_norm, norm, vbslq_u32(is_small, small, big));
    vmovn_u32(vorrq_u32(sign, body))
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn exr_f16_to_f32_bits(src: &[u16], dst: &mut [u32]) {
    let n = src.len().min(dst.len());
    let (s8, sr) = src[..n].as_chunks::<8>();
    let (d8, dr) = dst[..n].as_chunks_mut::<8>();
    for (s, d) in s8.iter().zip(d8.iter_mut()) {
        // SAFETY: `s` is 8 aligned readable `u16`s and `d` is 8 aligned writable `u32`s.
        unsafe {
            let v = vld1q_u16(s.as_ptr());
            let dp = d.as_mut_ptr();
            vst1q_u32(dp, f16_to_f32_bits_x4(vget_low_u16(v)));
            vst1q_u32(dp.add(4), f16_to_f32_bits_x4(vget_high_u16(v)));
        }
    }
    scalar::exr_f16_to_f32_bits(sr, dr);
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn exr_f32_to_f16_bits(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let (s8, sr) = src[..n].as_chunks::<8>();
    let (d8, dr) = dst[..n].as_chunks_mut::<8>();
    for (s, d) in s8.iter().zip(d8.iter_mut()) {
        // SAFETY: `s` is 8 aligned readable `f32`s and `d` is 8 aligned writable `u16`s.
        unsafe {
            let sp = s.as_ptr();
            let lo = f32_to_f16_bits_x4(vld1q_f32(sp));
            let hi = f32_to_f16_bits_x4(vld1q_f32(sp.add(4)));
            vst1q_u16(d.as_mut_ptr(), vcombine_u16(lo, hi));
        }
    }
    scalar::exr_f32_to_f16_bits(sr, dr);
}

/// Widen 8 IEEE 754 binary16 lanes to two `uint32x4_t` binary32 vectors via `fcvtl`/`fcvtl2`
/// (emitted via `core::arch::asm!` because `vcvt_f32_f16` / `stdarch_neon_f16` is unstable
/// on workspace MSRV 1.90 / Rust 1.93). Callers must filter NaN lanes when exact signaling
/// NaN payloads must be preserved, since `fcvtl` quiets `sNaN`.
///
/// Note: `fcvtl`/`fcvtl2` are baseline ARMv8.0-A AdvSIMD instructions; gating on `neon,fp16`
/// is intentionally conservative to keep them paired with the runtime-detected `fp16` tier
/// while preserving the baseline `neon` fallback path for non-`fp16` cores.
#[target_feature(enable = "neon,fp16")]
#[inline]
unsafe fn fcvtl_f16_to_f32_x8(h: uint16x8_t) -> (uint32x4_t, uint32x4_t) {
    let lo: uint32x4_t;
    let hi: uint32x4_t;
    // SAFETY: Caller guarantees `neon` and `fp16` are active; `lo` is early-clobber (`out`)
    // so it cannot alias `inp` before `fcvtl2` reads the upper 4 half-precision lanes.
    unsafe {
        core::arch::asm!(
            "fcvtl {lo:v}.4s, {inp:v}.4h",
            "fcvtl2 {hi:v}.4s, {inp:v}.8h",
            inp = in(vreg) h,
            lo = out(vreg) lo,
            hi = lateout(vreg) hi,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    (lo, hi)
}

/// Narrow 8 IEEE 754 binary32 lanes to `uint16x8_t` binary16 via `fcvtn`/`fcvtn2`
/// (round-to-nearest-ties-to-even under the default AArch64 `FPCR`).
///
/// Note: `fcvtn`/`fcvtn2` are baseline ARMv8.0-A AdvSIMD instructions; gating on `neon,fp16`
/// is intentionally conservative to match the runtime-detected `fp16` dispatch tier.
#[target_feature(enable = "neon,fp16")]
#[inline]
unsafe fn fcvtn_f32_to_f16_x8(lo: float32x4_t, hi: float32x4_t) -> uint16x8_t {
    let out: uint16x8_t;
    // SAFETY: Caller guarantees `neon` and `fp16` are active; `out` is early-clobber (`out`)
    // so `fcvtn` cannot overwrite `hi` before `fcvtn2` reads it.
    unsafe {
        core::arch::asm!(
            "fcvtn {out:v}.4h, {lo:v}.4s",
            "fcvtn2 {out:v}.8h, {hi:v}.4s",
            lo = in(vreg) lo,
            hi = in(vreg) hi,
            out = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// Convert binary16 to binary32 using hardware `fcvtl`/`fcvtl2` in 32-lane (128 B output)
/// blocks, routing any NaN-containing block to [`scalar::exr_f16_to_f32_bits`] so exact
/// signaling-NaN payloads stay bit-identical (matching the `x86_64` F16C path).
///
/// # Safety
/// Caller must ensure both `neon` and `fp16` are available at runtime.
#[target_feature(enable = "neon,fp16")]
pub(crate) unsafe fn exr_f16_to_f32_bits_fp16(src: &[u16], dst: &mut [u32]) {
    let n = src.len().min(dst.len());
    let abs_mask = vdupq_n_u16(0x7fff);
    let (s32, srem) = src[..n].as_chunks::<32>();
    let (d32, drem) = dst[..n].as_chunks_mut::<32>();
    for (s, d) in s32.iter().zip(d32.iter_mut()) {
        // SAFETY: `s` holds 32 aligned readable `u16`s.
        let (h0, h1, h2, h3) = unsafe {
            let sp = s.as_ptr();
            (
                vld1q_u16(sp),
                vld1q_u16(sp.add(8)),
                vld1q_u16(sp.add(16)),
                vld1q_u16(sp.add(24)),
            )
        };
        let m01 = vmaxq_u16(vandq_u16(h0, abs_mask), vandq_u16(h1, abs_mask));
        let m23 = vmaxq_u16(vandq_u16(h2, abs_mask), vandq_u16(h3, abs_mask));
        if vmaxvq_u16(vmaxq_u16(m01, m23)) <= 0x7c00 {
            // SAFETY: `neon` and `fp16` are active; `d` holds 32 aligned writable `u32`s (128 B).
            unsafe {
                let (l0, u0) = fcvtl_f16_to_f32_x8(h0);
                let (l1, u1) = fcvtl_f16_to_f32_x8(h1);
                let (l2, u2) = fcvtl_f16_to_f32_x8(h2);
                let (l3, u3) = fcvtl_f16_to_f32_x8(h3);
                let dp = d.as_mut_ptr();
                vst1q_u32(dp, l0);
                vst1q_u32(dp.add(4), u0);
                vst1q_u32(dp.add(8), l1);
                vst1q_u32(dp.add(12), u1);
                vst1q_u32(dp.add(16), l2);
                vst1q_u32(dp.add(20), u2);
                vst1q_u32(dp.add(24), l3);
                vst1q_u32(dp.add(28), u3);
            }
        } else {
            scalar::exr_f16_to_f32_bits(s, d);
        }
    }
    let (s8, sr) = srem.as_chunks::<8>();
    let (d8, dr) = drem.as_chunks_mut::<8>();
    for (s, d) in s8.iter().zip(d8.iter_mut()) {
        // SAFETY: `s` holds 8 aligned readable `u16`s.
        let h = unsafe { vld1q_u16(s.as_ptr()) };
        if vmaxvq_u16(vandq_u16(h, abs_mask)) <= 0x7c00 {
            // SAFETY: `neon` and `fp16` are active; `d` holds 8 aligned writable `u32`s.
            unsafe {
                let (lo, hi) = fcvtl_f16_to_f32_x8(h);
                let dp = d.as_mut_ptr();
                vst1q_u32(dp, lo);
                vst1q_u32(dp.add(4), hi);
            }
        } else {
            scalar::exr_f16_to_f32_bits(s, d);
        }
    }
    if !sr.is_empty() {
        scalar::exr_f16_to_f32_bits(sr, dr);
    }
}

/// Convert binary32 to binary16 using hardware `fcvtn`/`fcvtn2` in 32-lane (128 B input)
/// blocks (4-wide ILP, round-to-nearest-ties-to-even).
///
/// # Safety
/// Caller must ensure both `neon` and `fp16` are available at runtime.
#[target_feature(enable = "neon,fp16")]
pub(crate) unsafe fn exr_f32_to_f16_bits_fp16(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let (s32, srem) = src[..n].as_chunks::<32>();
    let (d32, drem) = dst[..n].as_chunks_mut::<32>();
    for (s, d) in s32.iter().zip(d32.iter_mut()) {
        // SAFETY: `s` holds 32 aligned readable `f32`s (128 B), `d` holds 32 aligned writable
        // `u16`s, and `neon` + `fp16` are active.
        unsafe {
            let sp = s.as_ptr();
            let dp = d.as_mut_ptr();
            let h0 = fcvtn_f32_to_f16_x8(vld1q_f32(sp), vld1q_f32(sp.add(4)));
            let h1 = fcvtn_f32_to_f16_x8(vld1q_f32(sp.add(8)), vld1q_f32(sp.add(12)));
            let h2 = fcvtn_f32_to_f16_x8(vld1q_f32(sp.add(16)), vld1q_f32(sp.add(20)));
            let h3 = fcvtn_f32_to_f16_x8(vld1q_f32(sp.add(24)), vld1q_f32(sp.add(28)));
            vst1q_u16(dp, h0);
            vst1q_u16(dp.add(8), h1);
            vst1q_u16(dp.add(16), h2);
            vst1q_u16(dp.add(24), h3);
        }
    }
    let (s8, sr) = srem.as_chunks::<8>();
    let (d8, dr) = drem.as_chunks_mut::<8>();
    for (s, d) in s8.iter().zip(d8.iter_mut()) {
        // SAFETY: `s` holds 8 aligned readable `f32`s, `d` holds 8 aligned writable `u16`s,
        // and `neon` + `fp16` are active.
        unsafe {
            let sp = s.as_ptr();
            let h = fcvtn_f32_to_f16_x8(vld1q_f32(sp), vld1q_f32(sp.add(4)));
            vst1q_u16(d.as_mut_ptr(), h);
        }
    }
    if !sr.is_empty() {
        scalar::exr_f32_to_f16_bits(sr, dr);
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn dwa_idct_1d_x4(y: [float32x4_t; 8]) -> [float32x4_t; 8] {
    let t0 = vmulq_n_f32(vaddq_f32(y[0], y[4]), DWA_IDCT_A);
    let t3 = vmulq_n_f32(vsubq_f32(y[0], y[4]), DWA_IDCT_A);
    let t1 = vaddq_f32(vmulq_n_f32(y[2], DWA_IDCT_C), vmulq_n_f32(y[6], DWA_IDCT_F));
    let t2 = vsubq_f32(vmulq_n_f32(y[2], DWA_IDCT_F), vmulq_n_f32(y[6], DWA_IDCT_C));
    let g0 = vaddq_f32(t0, t1);
    let g1 = vaddq_f32(t3, t2);
    let g2 = vsubq_f32(t3, t2);
    let g3 = vsubq_f32(t0, t1);
    let b0 = vaddq_f32(
        vaddq_f32(
            vaddq_f32(vmulq_n_f32(y[1], DWA_IDCT_B), vmulq_n_f32(y[3], DWA_IDCT_D)),
            vmulq_n_f32(y[5], DWA_IDCT_E),
        ),
        vmulq_n_f32(y[7], DWA_IDCT_G),
    );
    let b1 = vsubq_f32(
        vsubq_f32(
            vsubq_f32(vmulq_n_f32(y[1], DWA_IDCT_D), vmulq_n_f32(y[3], DWA_IDCT_G)),
            vmulq_n_f32(y[5], DWA_IDCT_B),
        ),
        vmulq_n_f32(y[7], DWA_IDCT_E),
    );
    let b2 = vaddq_f32(
        vaddq_f32(
            vsubq_f32(vmulq_n_f32(y[1], DWA_IDCT_E), vmulq_n_f32(y[3], DWA_IDCT_B)),
            vmulq_n_f32(y[5], DWA_IDCT_G),
        ),
        vmulq_n_f32(y[7], DWA_IDCT_D),
    );
    let b3 = vsubq_f32(
        vaddq_f32(
            vsubq_f32(vmulq_n_f32(y[1], DWA_IDCT_G), vmulq_n_f32(y[3], DWA_IDCT_E)),
            vmulq_n_f32(y[5], DWA_IDCT_D),
        ),
        vmulq_n_f32(y[7], DWA_IDCT_B),
    );
    [
        vaddq_f32(g0, b0),
        vaddq_f32(g1, b1),
        vaddq_f32(g2, b2),
        vaddq_f32(g3, b3),
        vsubq_f32(g3, b3),
        vsubq_f32(g2, b2),
        vsubq_f32(g1, b1),
        vsubq_f32(g0, b0),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
fn dwa_idct_8x8_from_quads(
    tl_rows: [float32x4_t; 4],
    tr_rows: [float32x4_t; 4],
    bl_rows: [float32x4_t; 4],
    br_rows: [float32x4_t; 4],
    dst: &mut [f32; 64],
) {
    let tl_in = transpose_4x4_f32(tl_rows);
    let tr_in = transpose_4x4_f32(tr_rows);
    let bl_in = transpose_4x4_f32(bl_rows);
    let br_in = transpose_4x4_f32(br_rows);

    let rt = dwa_idct_1d_x4([
        tl_in[0], tl_in[1], tl_in[2], tl_in[3], tr_in[0], tr_in[1], tr_in[2], tr_in[3],
    ]);
    let rb = dwa_idct_1d_x4([
        bl_in[0], bl_in[1], bl_in[2], bl_in[3], br_in[0], br_in[1], br_in[2], br_in[3],
    ]);
    let tl = transpose_4x4_f32([rt[0], rt[1], rt[2], rt[3]]);
    let tr = transpose_4x4_f32([rt[4], rt[5], rt[6], rt[7]]);
    let bl = transpose_4x4_f32([rb[0], rb[1], rb[2], rb[3]]);
    let br = transpose_4x4_f32([rb[4], rb[5], rb[6], rb[7]]);

    let cl = dwa_idct_1d_x4([tl[0], tl[1], tl[2], tl[3], bl[0], bl[1], bl[2], bl[3]]);
    let cr = dwa_idct_1d_x4([tr[0], tr[1], tr[2], tr[3], br[0], br[1], br[2], br[3]]);
    let dp = dst.as_mut_ptr();
    for r in 0..8 {
        // SAFETY: `r < 8`, so `r * 8 + 8 <= 64` aligned writable `f32`s in `dst`.
        unsafe {
            vst1q_f32(dp.add(r * 8), cl[r]);
            vst1q_f32(dp.add(r * 8 + 4), cr[r]);
        }
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn exr_dwa_idct_8x8_f16(src: &[u16; 64], dst: &mut [f32; 64]) {
    let sp = src.as_ptr();
    let load_half = |r: usize, off: usize| -> float32x4_t {
        // SAFETY: `r < 8` and `off` is `0` or `4`, so `r * 8 + off + 4 <= 64` aligned `u16`s.
        let h = unsafe { vld1_u16(sp.add(r * 8 + off)) };
        vreinterpretq_f32_u32(f16_to_f32_bits_x4(h))
    };
    dwa_idct_8x8_from_quads(
        core::array::from_fn(|r| load_half(r, 0)),
        core::array::from_fn(|r| load_half(r, 4)),
        core::array::from_fn(|r| load_half(r + 4, 0)),
        core::array::from_fn(|r| load_half(r + 4, 4)),
        dst,
    );
}

/// Hardware `fcvtl`/`fcvtl2` variant of [`exr_dwa_idct_8x8_f16`] (128 B input block).
///
/// Note: delegates to `dwa_idct_8x8_from_quads` (`#[target_feature(enable = "neon")]`) to
/// avoid duplicating the 8×8 IDCT body; because the caller is `neon,fp16`, LLVM keeps that
/// call as a non-inlined `bl` across the `target_feature` boundary and passes the widened
/// quad arguments beyond the register ABI on the stack (`6` `q`-register stack stores on
/// `apple-m2`).
///
/// # Safety
/// Caller must ensure both `neon` and `fp16` are available at runtime.
#[target_feature(enable = "neon,fp16")]
pub(crate) unsafe fn exr_dwa_idct_8x8_f16_fp16(src: &[u16; 64], dst: &mut [f32; 64]) {
    let sp = src.as_ptr();
    let abs_mask = vdupq_n_u16(0x7fff);
    let mut abs_max = vdupq_n_u16(0);
    let rows: [uint16x8_t; 8] = core::array::from_fn(|r| {
        // SAFETY: `r < 8`, so `r * 8 + 8 <= 64` aligned readable `u16`s.
        let h = unsafe { vld1q_u16(sp.add(r * 8)) };
        abs_max = vmaxq_u16(abs_max, vandq_u16(h, abs_mask));
        h
    });
    if vmaxvq_u16(abs_max) > 0x7c00 {
        // SAFETY: Caller guarantees `neon` is active.
        unsafe { exr_dwa_idct_8x8_f16(src, dst) };
        return;
    }
    let cvt = |r: usize| -> (float32x4_t, float32x4_t) {
        // SAFETY: Caller guarantees `neon` and `fp16` are active.
        let (lo, hi) = unsafe { fcvtl_f16_to_f32_x8(rows[r]) };
        (vreinterpretq_f32_u32(lo), vreinterpretq_f32_u32(hi))
    };
    let (r0, r1, r2, r3) = (cvt(0), cvt(1), cvt(2), cvt(3));
    let (r4, r5, r6, r7) = (cvt(4), cvt(5), cvt(6), cvt(7));
    dwa_idct_8x8_from_quads(
        [r0.0, r1.0, r2.0, r3.0],
        [r0.1, r1.1, r2.1, r3.1],
        [r4.0, r5.0, r6.0, r7.0],
        [r4.1, r5.1, r6.1, r7.1],
        dst,
    );
}

#[target_feature(enable = "neon")]
#[inline]
fn piz_wdec14_quad_s16(
    a: int16x8_t,
    c: int16x8_t,
    b: int16x8_t,
    d: int16x8_t,
) -> (int16x8_t, int16x8_t, int16x8_t, int16x8_t) {
    let i10 = vsubq_s16(a, vshrq_n_s16::<1>(b));
    let i00 = vaddq_s16(i10, b);
    let i11 = vsubq_s16(c, vshrq_n_s16::<1>(d));
    let i01 = vaddq_s16(i11, d);
    let o01 = vsubq_s16(i00, vshrq_n_s16::<1>(i01));
    let o00 = vaddq_s16(o01, i01);
    let o11 = vsubq_s16(i10, vshrq_n_s16::<1>(i11));
    let o10 = vaddq_s16(o11, i11);
    (o00, o01, o10, o11)
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn exr_piz_wdec14_rows_p1(row0: &mut [u16], row1: &mut [u16]) {
    let n = row0.len().min(row1.len());
    let (a16, ar) = row0[..n].as_chunks_mut::<16>();
    let (b16, br) = row1[..n].as_chunks_mut::<16>();
    for (ac, bc) in a16.iter_mut().zip(b16.iter_mut()) {
        let ap = ac.as_mut_ptr().cast::<i16>();
        let bp = bc.as_mut_ptr().cast::<i16>();
        // SAFETY: `ac` and `bc` are disjoint 16-element 2-byte-aligned `u16` arrays.
        unsafe {
            let r0 = vld2q_s16(ap);
            let r1 = vld2q_s16(bp);
            let (o00, o01, o10, o11) = piz_wdec14_quad_s16(r0.0, r0.1, r1.0, r1.1);
            vst2q_s16(ap, int16x8x2_t(o00, o01));
            vst2q_s16(bp, int16x8x2_t(o10, o11));
        }
    }
    scalar::exr_piz_wdec14_rows_p1(ar, br);
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn exr_piz_wdec14_rows_p2(row0: &mut [u16], row1: &mut [u16]) {
    let n = row0.len().min(row1.len());
    let (a32, ar) = row0[..n].as_chunks_mut::<32>();
    let (b32, br) = row1[..n].as_chunks_mut::<32>();
    for (ac, bc) in a32.iter_mut().zip(b32.iter_mut()) {
        let ap = ac.as_mut_ptr().cast::<i16>();
        let bp = bc.as_mut_ptr().cast::<i16>();
        // SAFETY: `ac` and `bc` are disjoint 32-element 2-byte-aligned `u16` arrays.
        unsafe {
            let mut r0 = vld4q_s16(ap);
            let mut r1 = vld4q_s16(bp);
            let (o00, o01, o10, o11) = piz_wdec14_quad_s16(r0.0, r0.2, r1.0, r1.2);
            r0.0 = o00;
            r0.2 = o01;
            r1.0 = o10;
            r1.2 = o11;
            vst4q_s16(ap, r0);
            vst4q_s16(bp, r1);
        }
    }
    scalar::exr_piz_wdec14_rows_p2(ar, br);
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn exr_piz_pack_rgb_lut_f32(
    r: &[u16],
    g: &[u16],
    b: &[u16],
    lut_f32: &[u32],
    dst: &mut [[u8; 16]],
) {
    let n = r.len().min(g.len()).min(b.len()).min(dst.len());
    let lut_len = lut_f32.len();
    let get = |v: u16| -> u32 {
        let i = v as usize;
        if i < lut_len { lut_f32[i] } else { 0 }
    };
    let one_v = vdupq_n_u32(1.0_f32.to_bits());
    let (rc, rr) = r[..n].as_chunks::<4>();
    let (gc, gr) = g[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    for (((r4, g4), b4), d4) in rc.iter().zip(gc).zip(bc).zip(dc) {
        let rv = load_u32x4_arr(&[get(r4[0]), get(r4[1]), get(r4[2]), get(r4[3])]);
        let gv = load_u32x4_arr(&[get(g4[0]), get(g4[1]), get(g4[2]), get(g4[3])]);
        let bv = load_u32x4_arr(&[get(b4[0]), get(b4[1]), get(b4[2]), get(b4[3])]);
        let px = transpose_4x4_u32([rv, gv, bv, one_v]);
        let dp = d4.as_mut_ptr().cast::<u8>();
        // SAFETY: `d4` is 64 writable bytes; `store_u32x4_ne_bytes` requires alignment 1.
        unsafe {
            store_u32x4_ne_bytes(dp, px[0]);
            store_u32x4_ne_bytes(dp.add(16), px[1]);
            store_u32x4_ne_bytes(dp.add(32), px[2]);
            store_u32x4_ne_bytes(dp.add(48), px[3]);
        }
    }
    scalar::exr_piz_pack_rgb_lut_f32(rr, gr, br, lut_f32, dr);
}

// ============================================================================
// AV1 / AVIF 8-bit NEON kernels (bit-exact parity with `scalar`)
// ============================================================================

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn av1_add_dc_u8(dst: &mut [u8], stride: usize, w: usize, h: usize, dc: i16) {
    if dc == 0 || !av1_rect_fits(dst.len(), stride, w, h) {
        return;
    }
    let pos = dc > 0;
    let mag = if pos {
        (dc as u16).min(255) as u8
    } else {
        (-i32::from(dc)).min(255) as u8
    };
    let v16 = vdupq_n_u8(mag);
    let v8 = vdup_n_u8(mag);
    for i in 0..h {
        let row = &mut dst[i * stride..i * stride + w];
        let (c16, rem) = row.as_chunks_mut::<16>();
        for blk in c16 {
            let p = blk.as_mut_ptr();
            // SAFETY: `blk` is 16 readable/writable bytes (align 1).
            unsafe {
                let x = vld1q_u8(p);
                vst1q_u8(
                    p,
                    if pos {
                        vqaddq_u8(x, v16)
                    } else {
                        vqsubq_u8(x, v16)
                    },
                );
            }
        }
        let (c8, tail) = rem.as_chunks_mut::<8>();
        for blk in c8 {
            let x = load_u8x8_arr(blk);
            *blk = store_u8x8_arr(if pos {
                vqadd_u8(x, v8)
            } else {
                vqsub_u8(x, v8)
            });
        }
        if let Some((c4, rest)) = tail.split_first_chunk_mut::<4>() {
            let x = load_u8x4_zero(*c4);
            *c4 = store_u8x4_low(if pos {
                vqadd_u8(x, v8)
            } else {
                vqsub_u8(x, v8)
            });
            for px in rest {
                *px = if pos {
                    px.saturating_add(mag)
                } else {
                    px.saturating_sub(mag)
                };
            }
        } else {
            for px in tail {
                *px = if pos {
                    px.saturating_add(mag)
                } else {
                    px.saturating_sub(mag)
                };
            }
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn av1_bf16_x8(buf: &mut [int16x8_t], a: usize, b: usize, angle: i32, flip: bool) {
    let ta = buf[a];
    let tb = buf[b];
    let c = av1_cos128(angle);
    let s = av1_sin128(angle);
    let (al, ah) = (vget_low_s16(ta), vget_high_s16(ta));
    let (bl, bh) = (vget_low_s16(tb), vget_high_s16(tb));
    let x = vcombine_s16(
        vqrshrn_n_s32::<12>(vmlsl_n_s16(vmull_n_s16(al, c), bl, s)),
        vqrshrn_n_s32::<12>(vmlsl_n_s16(vmull_n_s16(ah, c), bh, s)),
    );
    let y = vcombine_s16(
        vqrshrn_n_s32::<12>(vmlal_n_s16(vmull_n_s16(al, s), bl, c)),
        vqrshrn_n_s32::<12>(vmlal_n_s16(vmull_n_s16(ah, s), bh, c)),
    );
    if flip {
        buf[a] = y;
        buf[b] = x;
    } else {
        buf[a] = x;
        buf[b] = y;
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn av1_hd16_x8(buf: &mut [int16x8_t], a: usize, b: usize, flip: bool) {
    let (i, j) = if flip { (b, a) } else { (a, b) };
    let x = buf[i];
    let y = buf[j];
    buf[i] = vqaddq_s16(x, y);
    buf[j] = vqsubq_s16(x, y);
}

#[target_feature(enable = "neon")]
fn av1_idct_1d_x8(out: &mut [int16x8_t], n: usize, nz_len: usize) {
    let len = 1usize << n;
    if nz_len <= 1 {
        let x = out[0];
        let v = vcombine_s16(
            vqrshrn_n_s32::<12>(vmull_n_s16(vget_low_s16(x), 2896)),
            vqrshrn_n_s32::<12>(vmull_n_s16(vget_high_s16(x), 2896)),
        );
        out[..len].fill(v);
        return;
    }
    let mut work = [vdupq_n_s16(0); 64];
    for (i, &v) in out[..nz_len.min(len)].iter().enumerate() {
        work[av1_brev(n, i) & 63] = v;
    }
    let buf = &mut work;
    if n == 6 {
        for i in 0..16 {
            av1_bf16_x8(buf, 32 + i, 63 - i, 63 - 4 * (av1_brev(4, i) as i32), false);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            av1_bf16_x8(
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
            av1_hd16_x8(buf, 32 + i * 2, 33 + i * 2, (i & 1) != 0);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            av1_bf16_x8(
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
            av1_hd16_x8(buf, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                av1_bf16_x8(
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
            av1_bf16_x8(buf, 4 + i, 7 - i, 56 - 32 * (i as i32), false);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            av1_hd16_x8(buf, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                av1_bf16_x8(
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
                av1_hd16_x8(buf, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0);
            }
        }
    }
    for i in 0..2 {
        av1_bf16_x8(buf, 2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0);
    }
    if n >= 3 {
        for i in 0..2 {
            av1_hd16_x8(buf, 4 + 2 * i, 5 + 2 * i, i != 0);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            av1_bf16_x8(buf, 14 - i, 9 + i, 48 + 64 * (i as i32), true);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                av1_hd16_x8(buf, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                av1_bf16_x8(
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
        av1_hd16_x8(buf, i, 3 - i, false);
    }
    if n >= 3 {
        av1_bf16_x8(buf, 6, 5, 32, true);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                av1_hd16_x8(buf, 8 + 4 * i + j, 11 + 4 * i - j, i != 0);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            av1_bf16_x8(buf, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                av1_hd16_x8(buf, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            av1_hd16_x8(buf, i, 7 - i, false);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            av1_bf16_x8(buf, 13 - i, 10 + i, 32, true);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                av1_hd16_x8(buf, 16 + i * 8 + j, 23 + i * 8 - j, i != 0);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            av1_bf16_x8(buf, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            av1_hd16_x8(buf, i, 15 - i, false);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            av1_bf16_x8(buf, 27 - i, 20 + i, 32, true);
        }
    }
    if n == 6 {
        for i in 0..8 {
            av1_hd16_x8(buf, 32 + i, 47 - i, false);
            av1_hd16_x8(buf, 48 + i, 63 - i, true);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            av1_hd16_x8(buf, i, 31 - i, false);
        }
    }
    if n == 6 {
        for i in 0..8 {
            av1_bf16_x8(buf, 55 - i, 40 + i, 32, true);
        }
        for i in 0..32 {
            av1_hd16_x8(buf, i, 63 - i, false);
        }
    }
    out[..len].copy_from_slice(&buf[..len]);
}

#[target_feature(enable = "neon")]
#[inline]
fn av1_iadst4_x4(t0: int16x4_t, t1: int16x4_t, t2: int16x4_t, t3: int16x4_t) -> [int16x4_t; 4] {
    let s0 = vmlal_n_s16(vmlal_n_s16(vmull_n_s16(t0, 1321), t2, 3803), t3, 2482);
    let s1 = vmlsl_n_s16(vmlsl_n_s16(vmull_n_s16(t0, 2482), t2, 1321), t3, 3803);
    let s2 = vmulq_n_s32(vaddq_s32(vsubl_s16(t0, t2), vmovl_s16(t3)), 3344);
    let s3 = vmull_n_s16(t1, 3344);
    [
        vqrshrn_n_s32::<12>(vaddq_s32(s0, s3)),
        vqrshrn_n_s32::<12>(vaddq_s32(s1, s3)),
        vqrshrn_n_s32::<12>(s2),
        vqrshrn_n_s32::<12>(vsubq_s32(vaddq_s32(s0, s1), s3)),
    ]
}

#[target_feature(enable = "neon")]
fn av1_iadst_1d_x8(buf: &mut [int16x8_t], n: usize) {
    match n {
        2 => {
            let lo = av1_iadst4_x4(
                vget_low_s16(buf[0]),
                vget_low_s16(buf[1]),
                vget_low_s16(buf[2]),
                vget_low_s16(buf[3]),
            );
            let hi = av1_iadst4_x4(
                vget_high_s16(buf[0]),
                vget_high_s16(buf[1]),
                vget_high_s16(buf[2]),
                vget_high_s16(buf[3]),
            );
            for k in 0..4 {
                buf[k] = vcombine_s16(lo[k], hi[k]);
            }
        }
        3 => {
            let mut b = [
                buf[7], buf[0], buf[5], buf[2], buf[3], buf[4], buf[1], buf[6],
            ];
            for i in 0..4 {
                av1_bf16_x8(&mut b, 2 * i, 2 * i + 1, 60 - 16 * (i as i32), true);
            }
            for i in 0..4 {
                av1_hd16_x8(&mut b, i, 4 + i, false);
            }
            for i in 0..2 {
                av1_bf16_x8(&mut b, 4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true);
            }
            for i in 0..2 {
                for j in 0..2 {
                    av1_hd16_x8(&mut b, 4 * j + i, 2 + 4 * j + i, false);
                }
            }
            for i in 0..2 {
                av1_bf16_x8(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true);
            }
            // `vqnegq_s16(-32768) = 32767` matches `clamp16(round2(32768, sh))` for `sh` in {0,1,2,4}.
            for (i, &idx) in AV1_IADST8_OUT.iter().enumerate() {
                let v = b[usize::from(idx)];
                buf[i] = if (i & 1) != 0 { vqnegq_s16(v) } else { v };
            }
        }
        _ => {
            let mut b = [vdupq_n_s16(0); 16];
            for (i, cell) in b.iter_mut().enumerate() {
                *cell = buf[if (i & 1) != 0 { i - 1 } else { 15 - i }];
            }
            for i in 0..8 {
                av1_bf16_x8(&mut b, 2 * i, 2 * i + 1, 62 - 8 * (i as i32), true);
            }
            for i in 0..8 {
                av1_hd16_x8(&mut b, i, 8 + i, false);
            }
            for i in 0..2 {
                av1_bf16_x8(&mut b, 8 + 2 * i, 9 + 2 * i, 56 - 32 * (i as i32), true);
                av1_bf16_x8(&mut b, 13 + 2 * i, 12 + 2 * i, 8 + 32 * (i as i32), true);
            }
            for i in 0..4 {
                for j in 0..2 {
                    av1_hd16_x8(&mut b, 8 * j + i, 4 + 8 * j + i, false);
                }
            }
            for i in 0..2 {
                for j in 0..2 {
                    av1_bf16_x8(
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
                    av1_hd16_x8(&mut b, 4 * j + i, 2 + 4 * j + i, false);
                }
            }
            for i in 0..4 {
                av1_bf16_x8(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true);
            }
            for (i, &idx) in AV1_IADST16_OUT.iter().enumerate() {
                let v = b[usize::from(idx)];
                buf[i] = if (i & 1) != 0 { vqnegq_s16(v) } else { v };
            }
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn av1_iidtx_shift_x8(v: int16x8_t, n: usize, shift: u8) -> int16x8_t {
    let half = |x: int16x4_t| -> int16x4_t {
        let wide = match n {
            2 => vrshrq_n_s32::<12>(vmull_n_s16(x, 5793)),
            3 => vshll_n_s16::<1>(x),
            4 => vrshrq_n_s32::<12>(vmull_n_s16(x, 11586)),
            _ => vshll_n_s16::<2>(x),
        };
        match shift {
            0 => vqmovn_s32(wide),
            1 => vqrshrn_n_s32::<1>(wide),
            2 => vqrshrn_n_s32::<2>(wide),
            _ => vqrshrn_n_s32::<4>(wide),
        }
    };
    vcombine_s16(half(vget_low_s16(v)), half(vget_high_s16(v)))
}

#[target_feature(enable = "neon")]
#[inline]
fn av1_round_shift_s16(v: int16x8_t, shift: u8) -> int16x8_t {
    match shift {
        0 => v,
        1 => vrshrq_n_s16::<1>(v),
        2 => vrshrq_n_s16::<2>(v),
        _ => vrshrq_n_s16::<4>(v),
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn av1_inv_1d_shift_x8(buf: &mut [int16x8_t], kind: Av1Tx1d, n: usize, nz_len: usize, shift: u8) {
    let len = 1usize << n;
    match kind {
        Av1Tx1d::Dct => {
            av1_idct_1d_x8(buf, n, nz_len);
            if shift != 0 {
                for v in &mut buf[..len] {
                    *v = av1_round_shift_s16(*v, shift);
                }
            }
        }
        Av1Tx1d::Adst => {
            av1_iadst_1d_x8(buf, n);
            if shift != 0 {
                for v in &mut buf[..len] {
                    *v = av1_round_shift_s16(*v, shift);
                }
            }
        }
        Av1Tx1d::Idtx => {
            for v in &mut buf[..nz_len.min(len)] {
                *v = av1_iidtx_shift_x8(*v, n, shift);
            }
        }
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn av1_inv_tx_2d_add_u8(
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
    let zero = vdupq_n_s16(0);
    let mut vecs = [zero; 64];

    // Row pass: batch up to 8 rows through `int16x8_t` (single-row uses scalar to skip transpose).
    if nr == 1 {
        let mut line = [0i32; 64];
        for (d, &s) in line[..nc].iter_mut().zip(&coeffs[..nc]) {
            *d = i32::from(s);
        }
        av1_inv_1d_i16(&mut line[..w], p.row_kind, lw, nc);
        let rs = u32::from(p.row_shift);
        for (d, &v) in scratch[..w].iter_mut().zip(&line[..w]) {
            let shifted = if rs == 0 {
                v
            } else {
                (v + (1 << (rs - 1))) >> rs
            };
            *d = shifted.clamp(-32768, 32767) as i16;
        }
    } else if p.row_kind == Av1Tx1d::Idtx {
        for r in 0..nr {
            let src = &coeffs[r * tw..r * tw + nc];
            let out = &mut scratch[r * w..(r + 1) * w];
            let mut c = 0usize;
            while c < nc {
                let take = (nc - c).min(8);
                let mut tmp = [0i16; 8];
                tmp[..take].copy_from_slice(&src[c..c + take]);
                let res =
                    store_s16x8_arr(av1_iidtx_shift_x8(load_s16x8_arr(&tmp), lw, p.row_shift));
                out[c..c + take].copy_from_slice(&res[..take]);
                c += take;
            }
            out[nc..w].fill(0);
        }
    } else {
        let mut r0 = 0usize;
        while r0 < nr {
            let cnt = (nr - r0).min(8);
            let mut c0 = 0usize;
            while c0 < nc {
                let cw = (nc - c0).min(8);
                let mut tile = [zero; 8];
                for (ri, slot) in tile[..cnt].iter_mut().enumerate() {
                    let mut tmp = [0i16; 8];
                    let off = (r0 + ri) * tw + c0;
                    tmp[..cw].copy_from_slice(&coeffs[off..off + cw]);
                    *slot = load_s16x8_arr(&tmp);
                }
                let tr = transpose_8x8_s16(tile);
                vecs[c0..c0 + cw].copy_from_slice(&tr[..cw]);
                c0 += cw;
            }
            vecs[nc..w].fill(zero);
            av1_inv_1d_shift_x8(&mut vecs[..w], p.row_kind, lw, nc, p.row_shift);
            let mut c0 = 0usize;
            while c0 < w {
                let cw = (w - c0).min(8);
                let mut tile = [zero; 8];
                tile[..cw].copy_from_slice(&vecs[c0..c0 + cw]);
                let tr = transpose_8x8_s16(tile);
                for (ri, &row_v) in tr[..cnt].iter().enumerate() {
                    let off = (r0 + ri) * w + c0;
                    let arr = store_s16x8_arr(row_v);
                    scratch[off..off + cw].copy_from_slice(&arr[..cw]);
                }
                c0 += cw;
            }
            r0 += cnt;
        }
    }

    // Column pass: 8 columns at a time (or 4 zero-padded when `w == 4`).
    let mut c0 = 0usize;
    while c0 < w {
        let cw = (w - c0).min(8);
        for (i, slot) in vecs[..nr].iter_mut().enumerate() {
            let off = i * w + c0;
            if cw == 8 {
                // SAFETY: `off + 8 <= nr * w <= 4096` aligned readable `i16`s in `scratch`.
                *slot = unsafe { vld1q_s16(scratch.as_ptr().add(off)) };
            } else {
                let mut tmp = [0i16; 8];
                tmp[..4].copy_from_slice(&scratch[off..off + 4]);
                *slot = load_s16x8_arr(&tmp);
            }
        }
        vecs[nr..h].fill(zero);
        av1_inv_1d_shift_x8(&mut vecs[..h], p.col_kind, lh, nr, 4);
        let xx = if p.flip_lr { w - c0 - cw } else { c0 };
        let active_h = if p.col_kind == Av1Tx1d::Idtx { nr } else { h };
        for (i, &rv) in vecs[..active_h].iter().enumerate() {
            let yy = if p.flip_ud { h - i - 1 } else { i };
            let off = yy * stride + xx;
            if cw == 8 {
                let res = if p.flip_lr {
                    vcombine_s16(vrev64_s16(vget_high_s16(rv)), vrev64_s16(vget_low_s16(rv)))
                } else {
                    rv
                };
                // SAFETY: `av1_tx_valid` verified `dst` fits `w x h` at `stride`; `xx + 8 <= w`.
                unsafe {
                    let dp = dst.as_mut_ptr().add(off);
                    let cur = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(dp)));
                    vst1_u8(dp, vqmovun_s16(vqaddq_s16(cur, res)));
                }
            } else {
                let res = if p.flip_lr {
                    vcombine_s16(vrev64_s16(vget_low_s16(rv)), vdup_n_s16(0))
                } else {
                    rv
                };
                let slice = &mut dst[off..off + 4];
                let cur = vreinterpretq_s16_u16(vmovl_u8(load_u8x4_zero([
                    slice[0], slice[1], slice[2], slice[3],
                ])));
                slice.copy_from_slice(&store_u8x4_low(vqmovun_s16(vqaddq_s16(cur, res))));
            }
        }
        c0 += cw;
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn av1_yuv8_to_rgb_row(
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
    let y_off = vdupq_n_f32(p.y_off);
    let c_mid = vdupq_n_f32(p.c_mid);
    let eval4 = |y4: uint16x4_t, u4: uint16x4_t, v4: uint16x4_t| {
        let yn = vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(y4)), y_off), p.y_scale);
        let cb = vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(u4)), c_mid), p.c_scale);
        let cr = vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(v4)), c_mid), p.c_scale);
        let r = vaddq_f32(yn, vmulq_n_f32(cr, p.k_rcr));
        let g = vsubq_f32(
            vsubq_f32(yn, vmulq_n_f32(cb, p.k_gcb)),
            vmulq_n_f32(cr, p.k_gcr),
        );
        let b = vaddq_f32(yn, vmulq_n_f32(cb, p.k_bcb));
        (
            vqmovn_u32(quantize_unorm8_x4(r)),
            vqmovn_u32(quantize_unorm8_x4(g)),
            vqmovn_u32(quantize_unorm8_x4(b)),
        )
    };
    let (yc, yr) = y[..n].as_chunks::<8>();
    let (oc, or) = out[..n].as_chunks_mut::<8>();
    for (ci, (y8, dst8)) in yc.iter().zip(oc.iter_mut()).enumerate() {
        let (u8v, v8v) = if sx1 {
            let ui = ci * 4;
            let u4 = load_u8x4_zero([u[ui], u[ui + 1], u[ui + 2], u[ui + 3]]);
            let v4 = load_u8x4_zero([v[ui], v[ui + 1], v[ui + 2], v[ui + 3]]);
            (vzip1_u8(u4, u4), vzip1_u8(v4, v4))
        } else {
            let ui = ci * 8;
            // SAFETY: `ui + 8 <= n <= uv_len <= u.len().min(v.len())`.
            unsafe { (vld1_u8(u.as_ptr().add(ui)), vld1_u8(v.as_ptr().add(ui))) }
        };
        let y16 = vmovl_u8(load_u8x8_arr(y8));
        let u16v = vmovl_u8(u8v);
        let v16 = vmovl_u8(v8v);
        let (rl, gl, bl) = eval4(vget_low_u16(y16), vget_low_u16(u16v), vget_low_u16(v16));
        let (rh, gh, bh) = eval4(vget_high_u16(y16), vget_high_u16(u16v), vget_high_u16(v16));
        let rgb = uint8x8x3_t(
            vqmovn_u16(vcombine_u16(rl, rh)),
            vqmovn_u16(vcombine_u16(gl, gh)),
            vqmovn_u16(vcombine_u16(bl, bh)),
        );
        // SAFETY: `dst8` is 8 `[u8; 3]` = 24 writable bytes (align 1).
        unsafe { vst3_u8(dst8.as_mut_ptr().cast::<u8>(), rgb) };
    }
    if !yr.is_empty() {
        let done = yc.len() * 8;
        let u_off = if sx1 { done >> 1 } else { done };
        scalar::av1_yuv8_to_rgb_row(yr, &u[u_off..], &v[u_off..], or, sx1, p);
    }
}

/// Apply AV1 8-bit loop filter (`filter_len` in `{4, 6, 8, 16}`) across 8 transposed lanes.
/// `t[0..14]` holds `[p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6]`.
#[target_feature(enable = "neon")]
#[inline]
fn av1_lpf_core_x8(t: &mut [uint8x8_t; 14], p: Av1LpfParams) {
    let fl = p.filter_len;
    let (p1, p0, q0, q1) = (t[5], t[6], t[7], t[8]);
    let lim = vdup_n_u8(p.limit);
    let dp10 = vabd_u8(p1, p0);
    let dq10 = vabd_u8(q1, q0);
    let mut mask = vand_u8(vcle_u8(dp10, lim), vcle_u8(dq10, lim));
    let bdiff = vaddq_u16(
        vshll_n_u8::<1>(vabd_u8(p0, q0)),
        vmovl_u8(vshr_n_u8::<1>(vabd_u8(p1, q1))),
    );
    mask = vand_u8(
        mask,
        vmovn_u16(vcleq_u16(bdiff, vdupq_n_u16(u16::from(p.blimit)))),
    );
    if fl >= 6 {
        mask = vand_u8(mask, vcle_u8(vabd_u8(t[4], p1), lim));
        mask = vand_u8(mask, vcle_u8(vabd_u8(t[9], q1), lim));
    }
    if fl >= 8 {
        mask = vand_u8(mask, vcle_u8(vabd_u8(t[3], t[4]), lim));
        mask = vand_u8(mask, vcle_u8(vabd_u8(t[10], t[9]), lim));
    }
    if vmaxv_u8(mask) == 0 {
        return;
    }

    let one = vdup_n_u8(1);
    let flat1 = if fl >= 6 {
        let mut f = vand_u8(vcle_u8(dp10, one), vcle_u8(dq10, one));
        f = vand_u8(f, vcle_u8(vabd_u8(t[4], p0), one));
        f = vand_u8(f, vcle_u8(vabd_u8(t[9], q0), one));
        if fl >= 8 {
            f = vand_u8(f, vcle_u8(vabd_u8(t[3], p0), one));
            f = vand_u8(f, vcle_u8(vabd_u8(t[10], q0), one));
        }
        vand_u8(mask, f)
    } else {
        vdup_n_u8(0)
    };

    // 4-tap narrow filter for `mask & !flat1`.
    let m4 = vbic_u8(mask, flat1);
    if vmaxv_u8(m4) != 0 {
        let thr = vdup_n_u8(p.thresh);
        let hev = vorr_u8(vcgt_u8(dp10, thr), vcgt_u8(dq10, thr));
        let hev16 = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(hev)));
        let clamp_s8 = |x: int16x8_t| vmovl_s8(vqmovn_s16(x));
        let p1s = vreinterpretq_s16_u16(vmovl_u8(p1));
        let p0s = vreinterpretq_s16_u16(vmovl_u8(p0));
        let q0s = vreinterpretq_s16_u16(vmovl_u8(q0));
        let q1s = vreinterpretq_s16_u16(vmovl_u8(q1));
        let f0 = vbslq_s16(hev16, clamp_s8(vsubq_s16(p1s, q1s)), vdupq_n_s16(0));
        let f = clamp_s8(vmlaq_n_s16(f0, vsubq_s16(q0s, p0s), 3));
        let f1 = vshrq_n_s16::<3>(clamp_s8(vaddq_s16(f, vdupq_n_s16(4))));
        let f2 = vshrq_n_s16::<3>(clamp_s8(vaddq_s16(f, vdupq_n_s16(3))));
        t[7] = vbsl_u8(m4, vqmovun_s16(vsubq_s16(q0s, f1)), t[7]);
        t[6] = vbsl_u8(m4, vqmovun_s16(vaddq_s16(p0s, f2)), t[6]);
        let m4_outer = vbic_u8(m4, hev);
        let fh = vrshrq_n_s16::<1>(f1);
        t[8] = vbsl_u8(m4_outer, vqmovun_s16(vsubq_s16(q1s, fh)), t[8]);
        t[5] = vbsl_u8(m4_outer, vqmovun_s16(vaddq_s16(p1s, fh)), t[5]);
    }
    if vmaxv_u8(flat1) == 0 {
        return;
    }

    let (p2w, p1w, p0w, q0w, q1w, q2w) = (
        vmovl_u8(t[4]),
        vmovl_u8(p1),
        vmovl_u8(p0),
        vmovl_u8(q0),
        vmovl_u8(q1),
        vmovl_u8(t[9]),
    );
    if fl == 6 {
        let p10_2 = vshlq_n_u16::<1>(vaddq_u16(p1w, p0w));
        let q01_2 = vshlq_n_u16::<1>(vaddq_u16(q0w, q1w));
        let np1 = vrshrn_n_u16::<3>(vaddq_u16(vmlaq_n_u16(q0w, p2w, 3), p10_2));
        let np0 = vrshrn_n_u16::<3>(vaddq_u16(
            vaddq_u16(p2w, q1w),
            vaddq_u16(p10_2, vshlq_n_u16::<1>(q0w)),
        ));
        let nq0 = vrshrn_n_u16::<3>(vaddq_u16(
            vaddq_u16(p1w, q2w),
            vaddq_u16(q01_2, vshlq_n_u16::<1>(p0w)),
        ));
        let nq1 = vrshrn_n_u16::<3>(vaddq_u16(vmlaq_n_u16(p0w, q2w, 3), q01_2));
        t[5] = vbsl_u8(flat1, np1, t[5]);
        t[6] = vbsl_u8(flat1, np0, t[6]);
        t[7] = vbsl_u8(flat1, nq0, t[7]);
        t[8] = vbsl_u8(flat1, nq1, t[8]);
        return;
    }

    let (p3w, q3w) = (vmovl_u8(t[3]), vmovl_u8(t[10]));
    let s0 = vaddq_u16(vaddq_u16(vaddq_u16(p3w, p2w), vaddq_u16(p1w, p0w)), q0w);
    let s1 = vaddq_u16(
        vaddq_u16(vaddq_u16(p2w, p1w), vaddq_u16(p0w, q0w)),
        vaddq_u16(vaddq_u16(q1w, q2w), q3w),
    );
    let w8 = [
        vrshrn_n_u16::<3>(vaddq_u16(vmlaq_n_u16(s0, p3w, 2), p2w)),
        vrshrn_n_u16::<3>(vaddq_u16(vaddq_u16(s0, p3w), vaddq_u16(q1w, p1w))),
        vrshrn_n_u16::<3>(vaddq_u16(vaddq_u16(s0, q1w), vaddq_u16(q2w, p0w))),
        vrshrn_n_u16::<3>(vaddq_u16(s1, q0w)),
        vrshrn_n_u16::<3>(vaddq_u16(vsubq_u16(s1, p2w), vaddq_u16(q3w, q1w))),
        vrshrn_n_u16::<3>(vaddq_u16(
            vmlaq_n_u16(vsubq_u16(vsubq_u16(s1, p2w), p1w), q3w, 2),
            q2w,
        )),
    ];
    for (k, &nv) in w8.iter().enumerate() {
        t[4 + k] = vbsl_u8(flat1, nv, t[4 + k]);
    }
    if fl != 16 {
        return;
    }

    let mut flat2 = flat1;
    for idx in [0usize, 1, 2] {
        flat2 = vand_u8(flat2, vcle_u8(vabd_u8(t[idx], p0), one));
    }
    for idx in [11usize, 12, 13] {
        flat2 = vand_u8(flat2, vcle_u8(vabd_u8(t[idx], q0), one));
    }
    if vmaxv_u8(flat2) == 0 {
        return;
    }
    let (p6w, p5w, p4w) = (vmovl_u8(t[0]), vmovl_u8(t[1]), vmovl_u8(t[2]));
    let (q4w, q5w, q6w) = (vmovl_u8(t[11]), vmovl_u8(t[12]), vmovl_u8(t[13]));
    let pad = [
        p6w, p6w, p6w, p6w, p6w, p6w, p5w, p4w, p3w, p2w, p1w, p0w, q0w, q1w, q2w, q3w, q4w, q5w,
        q6w, q6w, q6w, q6w, q6w, q6w,
    ];
    let mut win = vaddq_u16(vmlaq_n_u16(s0, p6w, 6), vaddq_u16(p5w, p4w));
    for k in 0..12 {
        let center = vaddq_u16(vaddq_u16(pad[k + 5], pad[k + 6]), pad[k + 7]);
        let nv = vrshrn_n_u16::<4>(vaddq_u16(win, center));
        t[1 + k] = vbsl_u8(flat2, nv, t[1 + k]);
        if k < 11 {
            win = vsubq_u16(vaddq_u16(win, pad[k + 13]), pad[k]);
        }
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn av1_lpf_h_edge_u8(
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
    let span = pre + post + 1;
    let start_slot = 7 - pre;
    let (w_lo, w_hi) = if p.filter_len == 4 {
        (0, span)
    } else {
        (1, span - 1)
    };
    let ptr = plane.as_mut_ptr();
    let mut k = 0usize;
    while k + 8 <= count {
        let mut t = [vdup_n_u8(0); 14];
        let top = base - pre_off + k;
        for s in 0..span {
            // SAFETY: `top + s * stride + 8 <= base + post * stride + count = end <= plane.len()`.
            t[start_slot + s] = unsafe { vld1_u8(ptr.add(top + s * stride)) };
        }
        av1_lpf_core_x8(&mut t, p);
        for s in w_lo..w_hi {
            // SAFETY: Same in-bounds row range as the load above; `plane` is not reborrowed here.
            unsafe { vst1_u8(ptr.add(top + s * stride), t[start_slot + s]) };
        }
        k += 8;
    }
    for j in k..count {
        av1_lpf_sample_u8(plane, base + j, stride, p);
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn av1_lpf_v_edge_u8(
    plane: &mut [u8],
    base: usize,
    stride: usize,
    count: usize,
    p: Av1LpfParams,
) {
    let Some((pre, post)) = av1_lpf_radius(p.filter_len) else {
        return;
    };
    let span = pre + post + 1;
    if count == 0 || stride < span || base < pre {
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
    let start_slot = 7 - pre;
    let mut k = 0usize;
    while k + 8 <= count {
        let mut t = [vdup_n_u8(0); 14];
        if span <= 8 {
            let mut rows = [vdup_n_u8(0); 8];
            for (r, slot) in rows.iter_mut().enumerate() {
                let off = base - pre + (k + r) * stride;
                let mut tmp = [0u8; 8];
                tmp[..span].copy_from_slice(&plane[off..off + span]);
                *slot = load_u8x8_arr(&tmp);
            }
            let tr = transpose_8x8_u8(rows);
            t[start_slot..start_slot + span].copy_from_slice(&tr[..span]);
            av1_lpf_core_x8(&mut t, p);
            let mut back_in = [vdup_n_u8(0); 8];
            back_in[..span].copy_from_slice(&t[start_slot..start_slot + span]);
            let back = transpose_8x8_u8(back_in);
            for (r, &rv) in back.iter().enumerate() {
                let off = base - pre + (k + r) * stride;
                plane[off..off + span].copy_from_slice(&store_u8x8_arr(rv)[..span]);
            }
        } else {
            let mut lo = [vdup_n_u8(0); 8];
            let mut hi = [vdup_n_u8(0); 8];
            for r in 0..8 {
                let off = base - 7 + (k + r) * stride;
                let mut a = [0u8; 8];
                let mut b = [0u8; 8];
                a.copy_from_slice(&plane[off..off + 8]);
                b[..6].copy_from_slice(&plane[off + 8..off + 14]);
                lo[r] = load_u8x8_arr(&a);
                hi[r] = load_u8x8_arr(&b);
            }
            let tlo = transpose_8x8_u8(lo);
            let thi = transpose_8x8_u8(hi);
            t[..8].copy_from_slice(&tlo);
            t[8..14].copy_from_slice(&thi[..6]);
            av1_lpf_core_x8(&mut t, p);
            let blo = transpose_8x8_u8([t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]]);
            let z = vdup_n_u8(0);
            let bhi = transpose_8x8_u8([t[8], t[9], t[10], t[11], t[12], t[13], z, z]);
            for r in 0..8 {
                let off = base - 7 + (k + r) * stride;
                plane[off + 1..off + 8].copy_from_slice(&store_u8x8_arr(blo[r])[1..8]);
                plane[off + 8..off + 13].copy_from_slice(&store_u8x8_arr(bhi[r])[..5]);
            }
        }
        k += 8;
    }
    for j in k..count {
        av1_lpf_sample_u8(plane, base + j * stride, 1, p);
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn av1_cdef_constrain_x8(diff: int16x8_t, thr: int16x8_t, neg_adj: int16x8_t) -> int16x8_t {
    let ad = vabsq_s16(diff);
    let mag = vminq_s16(
        vmaxq_s16(vsubq_s16(thr, vshlq_s16(ad, neg_adj)), vdupq_n_s16(0)),
        ad,
    );
    vbslq_s16(vcltzq_s16(diff), vnegq_s16(mag), mag)
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn av1_cdef_filter_interior_u8(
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
    // Keep `|sum| <= 128 * 255 = 32_640` so `8 + sum - (sum < 0)` fits in `i16` without overflow.
    let tap_budget = 2
        * (i32::from(p.pri_taps[0]).abs()
            + i32::from(p.pri_taps[1]).abs()
            + 2 * (i32::from(p.sec_taps[0]).abs() + i32::from(p.sec_taps[1]).abs()));
    if tap_budget > 128 {
        scalar::av1_cdef_filter_interior_u8(src, dst, stride, base, p);
        return;
    }
    let w = usize::from(p.w);
    let h = usize::from(p.h);
    let st = stride as isize;
    let pri_thr = vdupq_n_s16(i16::from(p.pri_str));
    let sec_thr = vdupq_n_s16(i16::from(p.sec_str));
    let pri_nadj = vdupq_n_s16(-i16::from(p.pri_adj.min(15)));
    let sec_nadj = vdupq_n_s16(-i16::from(p.sec_adj.min(15)));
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
    let load_at = |rb: usize, delta: isize| -> uint8x8_t {
        let idx = (rb as isize + delta) as usize;
        if w == 8 {
            // SAFETY: `av1_cdef_valid` ensures `idx + 8 <= src.len()` for all `|dy|, |dx| <= 2`.
            unsafe { vld1_u8(src.as_ptr().add(idx)) }
        } else {
            let mut tmp = [0u8; 8];
            tmp[..4].copy_from_slice(&src[idx..idx + 4]);
            tmp[4..].copy_from_slice(&src[idx + stride..idx + stride + 4]);
            load_u8x8_arr(&tmp)
        }
    };
    let step = if w == 8 { 1 } else { 2 };
    let mut i = 0usize;
    while i < h {
        let rb = base + i * stride;
        let x8 = load_at(rb, 0);
        let x = vreinterpretq_s16_u16(vmovl_u8(x8));
        let mut mx = x8;
        let mut mn = x8;
        let mut sum = vdupq_n_s16(0);
        for k in 0..2 {
            let p0 = load_at(rb, -po[k]);
            let p1 = load_at(rb, po[k]);
            mx = vmax_u8(mx, vmax_u8(p0, p1));
            mn = vmin_u8(mn, vmin_u8(p0, p1));
            if p.pri_str != 0 {
                let c0 = av1_cdef_constrain_x8(
                    vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(p0)), x),
                    pri_thr,
                    pri_nadj,
                );
                let c1 = av1_cdef_constrain_x8(
                    vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(p1)), x),
                    pri_thr,
                    pri_nadj,
                );
                sum = vmlaq_n_s16(sum, vaddq_s16(c0, c1), i16::from(p.pri_taps[k]));
            }
            for o in so[k] {
                let s0 = load_at(rb, -o);
                let s1 = load_at(rb, o);
                mx = vmax_u8(mx, vmax_u8(s0, s1));
                mn = vmin_u8(mn, vmin_u8(s0, s1));
                if p.sec_str != 0 {
                    let c0 = av1_cdef_constrain_x8(
                        vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(s0)), x),
                        sec_thr,
                        sec_nadj,
                    );
                    let c1 = av1_cdef_constrain_x8(
                        vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(s1)), x),
                        sec_thr,
                        sec_nadj,
                    );
                    sum = vmlaq_n_s16(sum, vaddq_s16(c0, c1), i16::from(p.sec_taps[k]));
                }
            }
        }
        // `vcltzq_s16(sum)` is `-1` when `sum < 0` and `0` otherwise.
        let biased = vaddq_s16(
            vaddq_s16(sum, vdupq_n_s16(8)),
            vreinterpretq_s16_u16(vcltzq_s16(sum)),
        );
        let out = vqmovun_s16(vaddq_s16(x, vshrq_n_s16::<4>(biased)));
        let clamped = vmin_u8(vmax_u8(out, mn), mx);
        if w == 8 {
            // SAFETY: `av1_cdef_valid` ensures `rb + 8 <= dst.len()`.
            unsafe { vst1_u8(dst.as_mut_ptr().add(rb), clamped) };
        } else {
            let arr = store_u8x8_arr(clamped);
            dst[rb..rb + 4].copy_from_slice(&arr[..4]);
            dst[rb + stride..rb + stride + 4].copy_from_slice(&arr[4..]);
        }
        i += step;
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn av1_intra_smooth_u8(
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
    if w < 8 {
        scalar::av1_intra_smooth_u8(dst, stride, above, left, wx, wy, mode);
        return;
    }
    let bl = u16::from(left[h - 1]);
    let tr = u16::from(above[w - 1]);
    let c256 = vdupq_n_u16(256);
    match mode {
        Av1SmoothMode::Both => {
            if wx.len() < w || wy.len() < h {
                return;
            }
            for i in 0..h {
                let sy = wy[i];
                let sy_v = vdup_n_u8(sy);
                let isy_bl = (256 - u16::from(sy)) * bl;
                let isy_bl_v = vdupq_n_u16(isy_bl);
                let li = left[i];
                let li_v = vdup_n_u8(li);
                let row = &mut dst[i * stride..i * stride + w];
                let (rc, rr) = row.as_chunks_mut::<8>();
                let (ac, ar) = above.as_chunks::<8>();
                let (wc, wr) = wx[..w].as_chunks::<8>();
                for ((out, a8), w8) in rc.iter_mut().zip(ac).zip(wc) {
                    let sx = load_u8x8_arr(w8);
                    let vs = vmlal_u8(isy_bl_v, load_u8x8_arr(a8), sy_v);
                    let isx_tr = vmulq_n_u16(vsubq_u16(c256, vmovl_u8(sx)), tr);
                    let hs = vmlal_u8(isx_tr, sx, li_v);
                    // Both `vs, hs <= 65_280`; `(((vs + hs) >> 1) + 128) >> 8 == (vs + hs + 256) >> 9`.
                    *out = store_u8x8_arr(vrshrn_n_u16::<8>(vhaddq_u16(vs, hs)));
                }
                let isy_bl_i = i32::from(isy_bl) + 256;
                for ((out, &au), &sxu) in rr.iter_mut().zip(ar).zip(wr) {
                    let sx = i32::from(sxu);
                    *out = ((i32::from(sy) * i32::from(au)
                        + isy_bl_i
                        + sx * i32::from(li)
                        + (256 - sx) * i32::from(tr))
                        >> 9) as u8;
                }
            }
        }
        Av1SmoothMode::Vert => {
            if wy.len() < h {
                return;
            }
            for i in 0..h {
                let sy = wy[i];
                let sy_v = vdup_n_u8(sy);
                let isy_bl = (256 - u16::from(sy)) * bl;
                let isy_bl_v = vdupq_n_u16(isy_bl);
                let row = &mut dst[i * stride..i * stride + w];
                let (rc, rr) = row.as_chunks_mut::<8>();
                let (ac, ar) = above.as_chunks::<8>();
                for (out, a8) in rc.iter_mut().zip(ac) {
                    *out = store_u8x8_arr(vrshrn_n_u16::<8>(vmlal_u8(
                        isy_bl_v,
                        load_u8x8_arr(a8),
                        sy_v,
                    )));
                }
                for (out, &au) in rr.iter_mut().zip(ar) {
                    *out = ((u16::from(sy) * u16::from(au) + isy_bl + 128) >> 8) as u8;
                }
            }
        }
        Av1SmoothMode::Horiz => {
            if wx.len() < w {
                return;
            }
            for i in 0..h {
                let li = left[i];
                let li_v = vdup_n_u8(li);
                let row = &mut dst[i * stride..i * stride + w];
                let (rc, rr) = row.as_chunks_mut::<8>();
                let (wc, wr) = wx[..w].as_chunks::<8>();
                for (out, w8) in rc.iter_mut().zip(wc) {
                    let sx = load_u8x8_arr(w8);
                    let isx_tr = vmulq_n_u16(vsubq_u16(c256, vmovl_u8(sx)), tr);
                    *out = store_u8x8_arr(vrshrn_n_u16::<8>(vmlal_u8(isx_tr, sx, li_v)));
                }
                for (out, &sxu) in rr.iter_mut().zip(wr) {
                    let sx = u16::from(sxu);
                    *out = ((sx * u16::from(li) + (256 - sx) * tr + 128) >> 8) as u8;
                }
            }
        }
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn av1_intra_paeth_u8(
    dst: &mut [u8],
    stride: usize,
    above: &[u8],
    left: &[u8],
    tl: u8,
) {
    let w = above.len();
    let h = left.len();
    if !av1_rect_fits(dst.len(), stride, w, h) {
        return;
    }
    let tl_v = vdup_n_u8(tl);
    let (ac, ar) = above.as_chunks::<8>();
    for (i, &lu) in left.iter().enumerate() {
        let l_v = vdup_n_u8(lu);
        let row = &mut dst[i * stride..i * stride + w];
        let (rc, rr) = row.as_chunks_mut::<8>();
        for (out, a8) in rc.iter_mut().zip(ac) {
            *out = store_u8x8_arr(paeth_u8x8(l_v, load_u8x8_arr(a8), tl_v));
        }
        if let (Some((o4, or)), Some((a4, arest))) =
            (rr.split_first_chunk_mut::<4>(), ar.split_first_chunk::<4>())
        {
            *o4 = store_u8x4_low(paeth_u8x8(l_v, load_u8x4_zero(*a4), tl_v));
            for (d, &au) in or.iter_mut().zip(arest) {
                *d = paeth_predict(lu, au, tl);
            }
        } else {
            for (d, &au) in rr.iter_mut().zip(ar) {
                *d = paeth_predict(lu, au, tl);
            }
        }
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
#[inline]
pub(crate) unsafe fn av1_cdf4_step<const UPDATE: bool>(
    cdf: &mut [u16; 5],
    range: u32,
    val: u32,
) -> (usize, u32, u32) {
    let rng = (range & 0xFFFF) as u16;
    let v_in = (val & 0xFFFF) as u16;
    let r = rng >> 8;
    let c = load_u16x4_arr(&[cdf[0], cdf[1], cdf[2], cdf[3]]);
    let f = vqsub_u16(vdup_n_u16(32768), c);
    let scaled = vshrn_n_u32::<1>(vmull_n_u16(vshr_n_u16::<6>(f), r));
    let v = vadd_u16(scaled, load_u16x4_arr(&[12, 8, 4, 0]));
    let idx = load_u16x4_arr(&[0, 1, 2, 3]);
    let ge = vcge_u16(vdup_n_u16(v_in), v);
    let sym = usize::from(vminv_u16(vbsl_u16(ge, idx, vdup_n_u16(3))));
    let va = store_u16x4_arr(v);
    let prev = if sym == 0 { rng } else { va[sym - 1] };
    let cur = if sym == 3 { 0 } else { va[sym] };
    if UPDATE {
        let count = cdf[4];
        let rate = 5 + i16::from((count.min(32) >> 4) as u8);
        let nrate = vdup_n_s16(-rate);
        let dec = vsub_u16(c, vshl_u16(c, nrate));
        let inc = vadd_u16(c, vshl_u16(f, nrate));
        let upd = store_u16x4_arr(vbsl_u16(vclt_u16(idx, vdup_n_u16(sym as u16)), dec, inc));
        cdf[..3].copy_from_slice(&upd[..3]);
        cdf[4] = count + u16::from(count < 32);
    }
    (sym, u32::from(prev), u32::from(cur))
}

#[target_feature(enable = "neon")]
#[inline]
fn av1_cdf_eval8(c: uint16x8_t, r: u16, rem_bias: uint16x8_t) -> (uint16x8_t, uint16x8_t) {
    let f = vqsubq_u16(vdupq_n_u16(32768), c);
    let fs = vshrq_n_u16::<6>(f);
    let scaled = vcombine_u16(
        vshrn_n_u32::<1>(vmull_n_u16(vget_low_u16(fs), r)),
        vshrn_n_u32::<1>(vmull_n_u16(vget_high_u16(fs), r)),
    );
    (f, vaddq_u16(scaled, rem_bias))
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
#[inline]
pub(crate) unsafe fn av1_cdf_step(
    cdf: &mut [u16],
    range: u32,
    val: u32,
    update: bool,
) -> (usize, u32, u32) {
    let len = cdf.len();
    if !(3..=18).contains(&len) {
        return scalar::av1_cdf_step(cdf, range, val, update);
    }
    let rng = (range & 0xFFFF) as u16;
    let v_in = vdupq_n_u16((val & 0xFFFF) as u16);
    let r = rng >> 8;
    let n = len - 1;
    let m = n - 1;
    let m_u16 = m as u16;
    let idx0 = load_u16x8_arr(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let bias0 = vshlq_n_u16::<2>(vqsubq_u16(vdupq_n_u16(m_u16), idx0));
    let m0 = m.min(8);
    let mut cb0 = [0u16; 8];
    cb0[..m0].copy_from_slice(&cdf[..m0]);
    let c0 = load_u16x8_arr(&cb0);
    let (f0, v0) = av1_cdf_eval8(c0, r, bias0);
    let s0 = vminvq_u16(vbslq_u16(vcgeq_u16(v_in, v0), idx0, vdupq_n_u16(m_u16))).min(m_u16);

    let (sym, prev, cur, hi_state) = if m <= 8 {
        let sym = usize::from(s0);
        let va = store_u16x8_arr(v0);
        let prev = if sym == 0 { rng } else { va[sym - 1] };
        let cur = if sym == m { 0 } else { va[sym] };
        (sym, prev, cur, None)
    } else {
        let m1 = m - 8;
        let idx1 = load_u16x8_arr(&[8, 9, 10, 11, 12, 13, 14, 15]);
        let bias1 = vshlq_n_u16::<2>(vqsubq_u16(vdupq_n_u16(m_u16), idx1));
        let mut cb1 = [0u16; 8];
        cb1[..m1].copy_from_slice(&cdf[8..m]);
        let c1 = load_u16x8_arr(&cb1);
        let (f1, v1) = av1_cdf_eval8(c1, r, bias1);
        let s1 = vminvq_u16(vbslq_u16(vcgeq_u16(v_in, v1), idx1, vdupq_n_u16(m_u16)));
        let sym = usize::from(s0.min(s1).min(m_u16));
        let va0 = store_u16x8_arr(v0);
        let va1 = store_u16x8_arr(v1);
        let get_v = |i: usize| if i < 8 { va0[i] } else { va1[i - 8] };
        let prev = if sym == 0 { rng } else { get_v(sym - 1) };
        let cur = if sym == m { 0 } else { get_v(sym) };
        (sym, prev, cur, Some((c1, f1, idx1, m1)))
    };

    if update {
        let count = cdf[n];
        let rate = 4 + i16::from((count.min(32) >> 4) as u8) + i16::from(n >= 4);
        let nrate = vdupq_n_s16(-rate);
        let sym_v = vdupq_n_u16(sym as u16);
        let upd8 = |c: uint16x8_t, f: uint16x8_t, idx: uint16x8_t| {
            let dec = vsubq_u16(c, vshlq_u16(c, nrate));
            let inc = vaddq_u16(c, vshlq_u16(f, nrate));
            store_u16x8_arr(vbslq_u16(vcltq_u16(idx, sym_v), dec, inc))
        };
        cdf[..m0].copy_from_slice(&upd8(c0, f0, idx0)[..m0]);
        if let Some((c1, f1, idx1, m1)) = hi_state {
            cdf[8..m].copy_from_slice(&upd8(c1, f1, idx1)[..m1]);
        }
        cdf[n] = count + u16::from(count < 32);
    }
    (sym, u32::from(prev), u32::from(cur))
}

/// Store the low 12 bytes of `v` into `dst` (unaligned).
///
/// # Safety
/// Caller must ensure `neon` is enabled and `dst` is valid for 12 writable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_u8x12_neon(dst: *mut u8, v: uint8x16_t) {
    // SAFETY: Caller guarantees `dst..dst+12` is writable; both stores accept 1-byte alignment.
    unsafe {
        vst1_u8(dst, vget_low_u8(v));
        let w2 = vgetq_lane_u32::<2>(vreinterpretq_u32_u8(v));
        core::ptr::write_unaligned(dst.add(8).cast::<u32>(), w2);
    }
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn tiff_unpredict_horizontal_row(
    row: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    if stride_samples == 0 {
        return;
    }
    if cfg!(target_endian = "big") && bytes_per_sample != 1 {
        scalar::tiff_unpredict_horizontal_row(row, bytes_per_sample, stride_samples);
        return;
    }
    let zero8 = vdupq_n_u8(0);
    match bytes_per_sample {
        1 => {
            if matches!(stride_samples, 3 | 4 | 6 | 8) {
                // SAFETY: Caller guarantees `neon`.
                unsafe { png_unfilter_sub(row, stride_samples) };
                return;
            }
            let len = row.len();
            let mut i = 0usize;
            let ptr = row.as_mut_ptr();
            match stride_samples {
                1 => {
                    let mut carry = zero8;
                    while i + 16 <= len {
                        // SAFETY: `i + 16 <= len`; `vld1q_u8`/`vst1q_u8` require 1-byte alignment.
                        unsafe {
                            let p = ptr.add(i);
                            let mut v = vld1q_u8(p);
                            v = vaddq_u8(v, vextq_u8::<15>(zero8, v));
                            v = vaddq_u8(v, vextq_u8::<14>(zero8, v));
                            v = vaddq_u8(v, vextq_u8::<12>(zero8, v));
                            v = vaddq_u8(v, vextq_u8::<8>(zero8, v));
                            v = vaddq_u8(v, carry);
                            vst1q_u8(p, v);
                            carry = vdupq_laneq_u8::<15>(v);
                        }
                        i += 16;
                    }
                }
                2 => {
                    let mut carry = zero8;
                    while i + 16 <= len {
                        // SAFETY: `i + 16 <= len`; `vld1q_u8`/`vst1q_u8` require 1-byte alignment.
                        unsafe {
                            let p = ptr.add(i);
                            let mut v = vld1q_u8(p);
                            v = vaddq_u8(v, vextq_u8::<14>(zero8, v));
                            v = vaddq_u8(v, vextq_u8::<12>(zero8, v));
                            v = vaddq_u8(v, vextq_u8::<8>(zero8, v));
                            v = vaddq_u8(v, carry);
                            vst1q_u8(p, v);
                            carry =
                                vreinterpretq_u8_u16(vdupq_laneq_u16::<7>(vreinterpretq_u16_u8(v)));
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
            let zero16 = vdupq_n_u16(0);
            let usable = (row.len() / 2) * 2;
            let mut i = 0usize;
            let ptr = row.as_mut_ptr();
            match stride_samples {
                1 => {
                    let mut carry = zero16;
                    while i + 16 <= usable {
                        // SAFETY: `i + 16 <= usable <= row.len()`; 1-byte-aligned byte load/store.
                        unsafe {
                            let p = ptr.add(i);
                            let mut v = vreinterpretq_u16_u8(vld1q_u8(p));
                            v = vaddq_u16(v, vextq_u16::<7>(zero16, v));
                            v = vaddq_u16(v, vextq_u16::<6>(zero16, v));
                            v = vaddq_u16(v, vextq_u16::<4>(zero16, v));
                            v = vaddq_u16(v, carry);
                            vst1q_u8(p, vreinterpretq_u8_u16(v));
                            carry = vdupq_laneq_u16::<7>(v);
                        }
                        i += 16;
                    }
                }
                2 => {
                    let mut carry = zero16;
                    while i + 16 <= usable {
                        // SAFETY: `i + 16 <= usable <= row.len()`; 1-byte-aligned byte load/store.
                        unsafe {
                            let p = ptr.add(i);
                            let mut v = vreinterpretq_u16_u8(vld1q_u8(p));
                            v = vaddq_u16(v, vextq_u16::<6>(zero16, v));
                            v = vaddq_u16(v, vextq_u16::<4>(zero16, v));
                            v = vaddq_u16(v, carry);
                            vst1q_u8(p, vreinterpretq_u8_u16(v));
                            carry = vreinterpretq_u16_u32(vdupq_laneq_u32::<3>(
                                vreinterpretq_u32_u16(v),
                            ));
                        }
                        i += 16;
                    }
                }
                3 => {
                    const BCAST: [u8; 16] = [
                        6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11, 0xFF, 0xFF, 0xFF, 0xFF,
                    ];
                    // SAFETY: `BCAST` is 16 readable bytes.
                    let bcast = unsafe { vld1q_u8(BCAST.as_ptr()) };
                    let mut carry = zero16;
                    while i + 16 <= usable {
                        // SAFETY: `i + 16 <= usable <= row.len()`; loads 16 bytes, stores 12.
                        unsafe {
                            let p = ptr.add(i);
                            let mut v = vreinterpretq_u16_u8(vld1q_u8(p));
                            v = vaddq_u16(v, vextq_u16::<5>(zero16, v));
                            v = vaddq_u16(v, carry);
                            let vb = vreinterpretq_u8_u16(v);
                            store_u8x12_neon(p, vb);
                            carry = vreinterpretq_u16_u8(vqtbl1q_u8(vb, bcast));
                        }
                        i += 12;
                    }
                }
                4 => {
                    let mut carry = zero16;
                    while i + 16 <= usable {
                        // SAFETY: `i + 16 <= usable <= row.len()`; 1-byte-aligned byte load/store.
                        unsafe {
                            let p = ptr.add(i);
                            let mut v = vreinterpretq_u16_u8(vld1q_u8(p));
                            v = vaddq_u16(v, vextq_u16::<4>(zero16, v));
                            v = vaddq_u16(v, carry);
                            vst1q_u8(p, vreinterpretq_u8_u16(v));
                            carry = vreinterpretq_u16_u64(vdupq_laneq_u64::<1>(
                                vreinterpretq_u64_u16(v),
                            ));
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
            let zero32 = vdupq_n_u32(0);
            let usable = (row.len() / 4) * 4;
            let mut i = 0usize;
            let ptr = row.as_mut_ptr();
            match stride_samples {
                1 => {
                    let mut carry = zero32;
                    while i + 16 <= usable {
                        // SAFETY: `i + 16 <= usable <= row.len()`; 1-byte-aligned byte load/store.
                        unsafe {
                            let p = ptr.add(i);
                            let mut v = vreinterpretq_u32_u8(vld1q_u8(p));
                            v = vaddq_u32(v, vextq_u32::<3>(zero32, v));
                            v = vaddq_u32(v, vextq_u32::<2>(zero32, v));
                            v = vaddq_u32(v, carry);
                            vst1q_u8(p, vreinterpretq_u8_u32(v));
                            carry = vdupq_laneq_u32::<3>(v);
                        }
                        i += 16;
                    }
                }
                2 => {
                    let mut carry = zero32;
                    while i + 16 <= usable {
                        // SAFETY: `i + 16 <= usable <= row.len()`; 1-byte-aligned byte load/store.
                        unsafe {
                            let p = ptr.add(i);
                            let mut v = vreinterpretq_u32_u8(vld1q_u8(p));
                            v = vaddq_u32(v, vextq_u32::<2>(zero32, v));
                            v = vaddq_u32(v, carry);
                            vst1q_u8(p, vreinterpretq_u8_u32(v));
                            carry = vreinterpretq_u32_u64(vdupq_laneq_u64::<1>(
                                vreinterpretq_u64_u32(v),
                            ));
                        }
                        i += 16;
                    }
                }
                3 => {
                    let mut carry = zero32;
                    while i + 16 <= usable {
                        // SAFETY: `i + 16 <= usable <= row.len()`; loads 16 bytes, stores 12.
                        unsafe {
                            let p = ptr.add(i);
                            let v = vaddq_u32(vreinterpretq_u32_u8(vld1q_u8(p)), carry);
                            store_u8x12_neon(p, vreinterpretq_u8_u32(v));
                            carry = v;
                        }
                        i += 12;
                    }
                }
                4 => {
                    let mut carry = zero32;
                    while i + 16 <= usable {
                        // SAFETY: `i + 16 <= usable <= row.len()`; 1-byte-aligned byte load/store.
                        unsafe {
                            let p = ptr.add(i);
                            carry = vaddq_u32(vreinterpretq_u32_u8(vld1q_u8(p)), carry);
                            vst1q_u8(p, vreinterpretq_u8_u32(carry));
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
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn tiff_predict_horizontal_row(
    row: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    if stride_samples == 0 || !matches!(bytes_per_sample, 1 | 2 | 4) {
        return;
    }
    if cfg!(target_endian = "big") && bytes_per_sample != 1 {
        scalar::tiff_predict_horizontal_row(row, bytes_per_sample, stride_samples);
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
    while end - step >= 16 {
        let pos = end - 16;
        // SAFETY: `step <= pos` and `pos + 16 == end <= row.len()`. Both loads finish before
        // storing `pos..pos+16`, and reverse traversal leaves `< pos` unmodified.
        unsafe {
            let cur = vld1q_u8(ptr.add(pos));
            let prev = vld1q_u8(ptr.add(pos - step));
            let diff = match bytes_per_sample {
                1 => vsubq_u8(cur, prev),
                2 => vreinterpretq_u8_u16(vsubq_u16(
                    vreinterpretq_u16_u8(cur),
                    vreinterpretq_u16_u8(prev),
                )),
                _ => vreinterpretq_u8_u32(vsubq_u32(
                    vreinterpretq_u32_u8(cur),
                    vreinterpretq_u32_u8(prev),
                )),
            };
            vst1q_u8(ptr.add(pos), diff);
        }
        end = pos;
    }
    scalar::tiff_predict_horizontal_row(&mut row[..end], bytes_per_sample, stride_samples);
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn tiff_unpredict_fp_row(
    row: &mut [u8],
    scratch: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    if cfg!(target_endian = "big") {
        scalar::tiff_unpredict_fp_row(row, scratch, bytes_per_sample, stride_samples);
        return;
    }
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
    // SAFETY: Caller guarantees `neon`.
    unsafe { tiff_unpredict_horizontal_row(tmp, 1, stride_samples) };
    let row_samples = n / bytes_per_sample;
    let mut s = 0usize;
    match bytes_per_sample {
        2 => {
            let p0 = &tmp[..row_samples];
            let p1 = &tmp[row_samples..n];
            let dst = row.as_mut_ptr();
            while s + 16 <= row_samples {
                // SAFETY: `s + 16 <= row_samples` and `2 * (s + 16) <= n == row.len()`.
                unsafe {
                    let b0 = vld1q_u8(p0.as_ptr().add(s));
                    let b1 = vld1q_u8(p1.as_ptr().add(s));
                    vst2q_u8(dst.add(s * 2), uint8x16x2_t(b1, b0));
                }
                s += 16;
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
            let dst = row.as_mut_ptr();
            while s + 16 <= row_samples {
                // SAFETY: `s + 16 <= row_samples` and `3 * (s + 16) <= n == row.len()`.
                unsafe {
                    let b0 = vld1q_u8(p0.as_ptr().add(s));
                    let b1 = vld1q_u8(p1.as_ptr().add(s));
                    let b2 = vld1q_u8(p2.as_ptr().add(s));
                    vst3q_u8(dst.add(s * 3), uint8x16x3_t(b2, b1, b0));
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
                    let b0 = vld1q_u8(p0.as_ptr().add(s));
                    let b1 = vld1q_u8(p1.as_ptr().add(s));
                    let b2 = vld1q_u8(p2.as_ptr().add(s));
                    let b3 = vld1q_u8(p3.as_ptr().add(s));
                    vst4q_u8(dst.add(s * 4), uint8x16x4_t(b3, b2, b1, b0));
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
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn tiff_predict_fp_row(
    row: &mut [u8],
    scratch: &mut [u8],
    bytes_per_sample: usize,
    stride_samples: usize,
) {
    if cfg!(target_endian = "big") {
        scalar::tiff_predict_fp_row(row, scratch, bytes_per_sample, stride_samples);
        return;
    }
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
            let src = row.as_ptr();
            while s + 16 <= row_samples {
                // SAFETY: `s + 16 <= row_samples` and `2 * (s + 16) <= n == row.len()`.
                unsafe {
                    let v = vld2q_u8(src.add(s * 2));
                    vst1q_u8(p1.as_mut_ptr().add(s), v.0);
                    vst1q_u8(p0.as_mut_ptr().add(s), v.1);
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
            let src = row.as_ptr();
            while s + 16 <= row_samples {
                // SAFETY: `s + 16 <= row_samples` and `3 * (s + 16) <= n == row.len()`.
                unsafe {
                    let v = vld3q_u8(src.add(s * 3));
                    vst1q_u8(p2.as_mut_ptr().add(s), v.0);
                    vst1q_u8(p1.as_mut_ptr().add(s), v.1);
                    vst1q_u8(p0.as_mut_ptr().add(s), v.2);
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
            let src = row.as_ptr();
            while s + 16 <= row_samples {
                // SAFETY: `s + 16 <= row_samples` and `4 * (s + 16) <= n == row.len()`.
                unsafe {
                    let v = vld4q_u8(src.add(s * 4));
                    vst1q_u8(p3.as_mut_ptr().add(s), v.0);
                    vst1q_u8(p2.as_mut_ptr().add(s), v.1);
                    vst1q_u8(p1.as_mut_ptr().add(s), v.2);
                    vst1q_u8(p0.as_mut_ptr().add(s), v.3);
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
    while i + 16 <= n {
        // SAFETY: `stride_samples <= i` (when `head < n`) and `i + 16 <= n`.
        unsafe {
            let cur = vld1q_u8(tmp.as_ptr().add(i));
            let prev = vld1q_u8(tmp.as_ptr().add(i - stride_samples));
            vst1q_u8(row.as_mut_ptr().add(i), vsubq_u8(cur, prev));
        }
        i += 16;
    }
    for j in i..n {
        row[j] = tmp[j].wrapping_sub(tmp[j - stride_samples]);
    }
}

/// Bit-exact `if v.is_nan() { 0.0 } else { v.clamp(0.0, max) }` (preserves `-0.0`).
#[inline]
#[target_feature(enable = "neon")]
fn clamp_finite_f32x4(v: float32x4_t, zero: float32x4_t, max_v: float32x4_t) -> float32x4_t {
    let ord = vceqq_f32(v, v);
    let c = vbslq_f32(vcltq_f32(v, zero), zero, v);
    let c = vbslq_f32(vcgtq_f32(c, max_v), max_v, c);
    vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(c), ord))
}

/// # Safety
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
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
    let dy2_v = vdupq_n_f64(dy2);
    let one = vdupq_n_f64(1.0);
    let c0 = vdupq_n_f64(coeffs[0]);
    let c1 = vdupq_n_f64(coeffs[1]);
    let c2 = vdupq_n_f64(coeffs[2]);
    let c3 = vdupq_n_f64(coeffs[3]);
    let c4 = vdupq_n_f64(coeffs[4]);
    let f64_max = vdupq_n_f64(f64::MAX);
    let zero_f64 = vdupq_n_f64(0.0);
    let max_f64 = vdupq_n_f64(f64::from(max_sample));
    let zero_f32 = vdupq_n_f32(0.0);
    let max_f32 = vdupq_n_f32(max_sample);

    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n <= dx2.len()` and `dx2` is 8-byte aligned.
        let (d0, d1) = unsafe {
            (
                vld1q_f64(dx2.as_ptr().add(x)),
                vld1q_f64(dx2.as_ptr().add(x + 2)),
            )
        };
        let r0 = vaddq_f64(d0, dy2_v);
        let r1 = vaddq_f64(d1, dy2_v);
        let mut g0 = vaddq_f64(c3, vmulq_f64(r0, c4));
        let mut g1 = vaddq_f64(c3, vmulq_f64(r1, c4));
        g0 = vaddq_f64(c2, vmulq_f64(r0, g0));
        g1 = vaddq_f64(c2, vmulq_f64(r1, g1));
        g0 = vaddq_f64(c1, vmulq_f64(r0, g0));
        g1 = vaddq_f64(c1, vmulq_f64(r1, g1));
        g0 = vaddq_f64(c0, vmulq_f64(r0, g0));
        g1 = vaddq_f64(c0, vmulq_f64(r1, g1));
        g0 = vaddq_f64(one, vmulq_f64(r0, g0));
        g1 = vaddq_f64(one, vmulq_f64(r1, g1));
        let fin = vandq_u64(
            vcleq_f64(vabsq_f64(g0), f64_max),
            vcleq_f64(vabsq_f64(g1), f64_max),
        );
        if vminvq_u32(vreinterpretq_u32_u64(fin)) != u32::MAX {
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
        g0 = vbslq_f64(vcltq_f64(g0, zero_f64), zero_f64, g0);
        g0 = vbslq_f64(vcgtq_f64(g0, max_f64), max_f64, g0);
        g1 = vbslq_f64(vcltq_f64(g1, zero_f64), zero_f64, g1);
        g1 = vbslq_f64(vcgtq_f64(g1, max_f64), max_f64, g1);
        let g = vcombine_f32(vcvt_f32_f64(g0), vcvt_f32_f64(g1));
        if planes == 1 {
            // SAFETY: `x + 4 <= n <= row.len()` and `row` is 4-byte aligned.
            unsafe {
                let p = row.as_mut_ptr().add(x);
                let v = vmulq_f32(vld1q_f32(p), g);
                vst1q_f32(p, clamp_finite_f32x4(v, zero_f32, max_f32));
            }
        } else {
            // SAFETY: `(x + 4) * 3 <= n * 3 <= row.len()` and `row` is 4-byte aligned.
            unsafe {
                let p = row.as_mut_ptr().add(x * 3);
                let mut rgb = vld3q_f32(p);
                rgb.0 = clamp_finite_f32x4(vmulq_f32(rgb.0, g), zero_f32, max_f32);
                rgb.1 = clamp_finite_f32x4(vmulq_f32(rgb.1, g), zero_f32, max_f32);
                rgb.2 = clamp_finite_f32x4(vmulq_f32(rgb.2, g), zero_f32, max_f32);
                vst3q_f32(p, rgb);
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
/// Caller must ensure `neon` is available at runtime.
#[target_feature(enable = "neon")]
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
    let g00_v = vdupq_n_f32(g00);
    let dg0_v = vdupq_n_f32(dg0);
    let g01_v = vdupq_n_f32(g01);
    let dg1_v = vdupq_n_f32(dg1);
    let fy_v = vdupq_n_f32(fy);
    let zero = vdupq_n_f32(0.0);
    let max_v = vdupq_n_f32(max_sample);

    let mut i = 0usize;
    match stride {
        1 => {
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n <= fx.len().min(row.len())`; both slices are 4-byte aligned.
                unsafe {
                    let f = vld1q_f32(fx.as_ptr().add(i));
                    let top = vaddq_f32(g00_v, vmulq_f32(f, dg0_v));
                    let bot = vaddq_f32(g01_v, vmulq_f32(f, dg1_v));
                    let gain = vaddq_f32(top, vmulq_f32(fy_v, vsubq_f32(bot, top)));
                    let p = row.as_mut_ptr().add(i);
                    let v = vmulq_f32(vld1q_f32(p), gain);
                    vst1q_f32(p, clamp_finite_f32x4(v, zero, max_v));
                }
                i += 4;
            }
        }
        2 => {
            while i + 4 <= n && i * 2 + 8 <= row.len() {
                // SAFETY: `i + 4 <= fx.len()` and `i * 2 + 8 <= row.len()`; 4-byte aligned.
                unsafe {
                    let f = vld1q_f32(fx.as_ptr().add(i));
                    let top = vaddq_f32(g00_v, vmulq_f32(f, dg0_v));
                    let bot = vaddq_f32(g01_v, vmulq_f32(f, dg1_v));
                    let gain = vaddq_f32(top, vmulq_f32(fy_v, vsubq_f32(bot, top)));
                    let p = row.as_mut_ptr().add(i * 2);
                    let mut pair = vld2q_f32(p);
                    pair.0 = clamp_finite_f32x4(vmulq_f32(pair.0, gain), zero, max_v);
                    vst2q_f32(p, pair);
                }
                i += 4;
            }
        }
        3 => {
            while i + 4 <= n && i * 3 + 12 <= row.len() {
                // SAFETY: `i + 4 <= fx.len()` and `i * 3 + 12 <= row.len()`; 4-byte aligned.
                unsafe {
                    let f = vld1q_f32(fx.as_ptr().add(i));
                    let top = vaddq_f32(g00_v, vmulq_f32(f, dg0_v));
                    let bot = vaddq_f32(g01_v, vmulq_f32(f, dg1_v));
                    let gain = vaddq_f32(top, vmulq_f32(fy_v, vsubq_f32(bot, top)));
                    let p = row.as_mut_ptr().add(i * 3);
                    let mut tri = vld3q_f32(p);
                    tri.0 = clamp_finite_f32x4(vmulq_f32(tri.0, gain), zero, max_v);
                    vst3q_f32(p, tri);
                }
                i += 4;
            }
        }
        _ => {}
    }
    if i < n {
        scalar::dng_gain_map_span_f32(&mut row[i * stride..], &fx[i..n], params, stride);
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_stride6_f64x2(ptr: *const f32, max_bits: &mut u32) -> float64x2_t {
    // SAFETY: caller verified `ptr` and `ptr + 6` are within the source slice.
    let (a, b) = unsafe { (*ptr, *ptr.add(6)) };
    *max_bits = (*max_bits).max(a.to_bits()).max(b.to_bits());
    let pair = [a, b];
    // SAFETY: `pair` is a valid 2-element `f32` array (4-byte aligned).
    vcvt_f64_f32(unsafe { vld1_f32(pair.as_ptr()) })
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn clamp_f64x2(v: float64x2_t, lo: float64x2_t, hi: float64x2_t) -> float64x2_t {
    let v = vbslq_f64(vcltq_f64(v, lo), lo, v);
    vbslq_f64(vcgtq_f64(v, hi), hi, v)
}

#[target_feature(enable = "neon")]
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
    let zero = vdupq_n_f64(0.0);
    let half = vdupq_n_f64(0.5);
    let one = vdupq_n_f64(1.0);
    let eps_sq = vdupq_n_f64(1e-8);
    let f32_max = vdupq_n_f64(f64::from(f32::MAX));
    let p_base = plane.as_ptr();

    let mut all_ok = true;
    let mut i = 0usize;
    while i + 2 <= count {
        let idx = start + i * 6;
        let mut max_bits = 0u32;
        // SAFETY: `xtrans_green_bounds_ok` guarantees `idx + {0, 6} < plane.len()`.
        let c = unsafe { load_stride6_f64x2(p_base.add(idx), &mut max_bits) };
        let mut base = zero;
        let mut diff_sum = zero;
        let mut w_sum = zero;
        for (di, (d, o)) in dirs.iter().zip(dir_offs).enumerate() {
            let [t, span_step, dist_penalty, cn_step, cp_step] = *d;
            // SAFETY: `o[0]` and `o[1]` verified in bounds for `[start, last]` above.
            let (g_neg, g_pos) = unsafe {
                (
                    load_stride6_f64x2(p_base.add(idx.wrapping_add_signed(o[0])), &mut max_bits),
                    load_stride6_f64x2(p_base.add(idx.wrapping_add_signed(o[1])), &mut max_bits),
                )
            };
            let delta = vsubq_f64(g_pos, g_neg);
            let g_est = vaddq_f64(g_neg, vmulq_f64(delta, vdupq_n_f64(t)));
            let mut grad = vdivq_f64(vabsq_f64(delta), vdupq_n_f64(span_step));
            if cn_step != 0.0 {
                // SAFETY: `o[2]` verified in bounds when `cn_step != 0.0`.
                let cn = unsafe {
                    load_stride6_f64x2(p_base.add(idx.wrapping_add_signed(o[2])), &mut max_bits)
                };
                let term = vdivq_f64(
                    vmulq_f64(half, vabsq_f64(vsubq_f64(c, cn))),
                    vdupq_n_f64(cn_step),
                );
                grad = vaddq_f64(grad, term);
            }
            if cp_step != 0.0 {
                // SAFETY: `o[3]` verified in bounds when `cp_step != 0.0`.
                let cp = unsafe {
                    load_stride6_f64x2(p_base.add(idx.wrapping_add_signed(o[3])), &mut max_bits)
                };
                let term = vdivq_f64(
                    vmulq_f64(half, vabsq_f64(vsubq_f64(c, cp))),
                    vdupq_n_f64(cp_step),
                );
                grad = vaddq_f64(grad, term);
            }
            let denom = vmulq_f64(
                vdupq_n_f64(dist_penalty),
                vaddq_f64(vmulq_f64(grad, grad), eps_sq),
            );
            let weight = vdivq_f64(one, denom);
            if di == 0 {
                base = g_est;
                w_sum = weight;
            } else {
                diff_sum = vaddq_f64(diff_sum, vmulq_f64(weight, vsubq_f64(g_est, base)));
                w_sum = vaddq_f64(w_sum, weight);
            }
        }
        if max_bits <= F32_MAX_BITS {
            let res = vaddq_f64(base, vdivq_f64(diff_sum, w_sum));
            // SAFETY: NEON target feature enabled; `(i + 1) * out_stride < out.len()`.
            unsafe {
                let clamped = clamp_f64x2(res, zero, f32_max);
                let narrow = vcvt_f32_f64(clamped);
                let dst = out.as_mut_ptr().add(i * out_stride);
                *dst = vget_lane_f32::<0>(narrow);
                *dst.add(out_stride) = vget_lane_f32::<1>(narrow);
            }
        } else {
            all_ok &= scalar::xtrans_green_phase_f32(
                plane,
                idx,
                2,
                dirs,
                dir_offs,
                &mut out[i * out_stride..],
                out_stride,
            );
        }
        i += 2;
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

#[target_feature(enable = "neon")]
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
    let zero = vdupq_n_f64(0.0);
    let one = vdupq_n_f64(1.0);
    let two = vdupq_n_f64(2.0);
    let eps = vdupq_n_f64(1e-5);
    let eps_sq = vdupq_n_f64(1e-6);
    let f32_max = vdupq_n_f64(f64::from(f32::MAX));
    let p_base = plane.as_ptr();
    let g_base = green.as_ptr();

    let mut all_ok = true;
    let mut i = 0usize;
    while i + 2 <= count {
        let p_idx = plane_start + i * 6;
        let g_idx = green_start + i * 6;
        let mut max_bits = 0u32;
        // SAFETY: `xtrans_chroma_bounds_ok` guarantees `g_idx + {0, 6} < green.len()`.
        let g_c = unsafe { load_stride6_f64x2(g_base.add(g_idx), &mut max_bits) };
        let g_c_eps = vaddq_f64(g_c, eps);
        let mut base = zero;
        let mut diff_sum = zero;
        let mut w_sum = zero;
        for (ti, (&[po, go], &d2)) in tap_offs.iter().zip(tap_d2).enumerate() {
            // SAFETY: `po` and `go` verified in bounds for `[start, last]` above.
            let (c_n, g_n) = unsafe {
                (
                    load_stride6_f64x2(p_base.add(p_idx.wrapping_add_signed(po)), &mut max_bits),
                    load_stride6_f64x2(g_base.add(g_idx.wrapping_add_signed(go)), &mut max_bits),
                )
            };
            let dg = vsubq_f64(g_c, g_n);
            let g_diff = vabsq_f64(dg);
            let ratio = vdivq_f64(vmulq_f64(c_n, g_c_eps), vaddq_f64(g_n, eps));
            let pos_dg = vbslq_f64(vcgtq_f64(dg, zero), dg, zero);
            let cap = vaddq_f64(c_n, vmulq_f64(two, pos_dg));
            // SAFETY: NEON target feature enabled.
            let clamped_ratio = unsafe { clamp_f64x2(ratio, zero, cap) };
            let est = vbslq_f64(vceqq_f64(g_c, g_n), c_n, clamped_ratio);
            let denom = vmulq_f64(
                vdupq_n_f64(d2),
                vaddq_f64(vmulq_f64(g_diff, g_diff), eps_sq),
            );
            let weight = vdivq_f64(one, denom);
            if ti == 0 {
                base = est;
                w_sum = weight;
            } else {
                diff_sum = vaddq_f64(diff_sum, vmulq_f64(weight, vsubq_f64(est, base)));
                w_sum = vaddq_f64(w_sum, weight);
            }
        }
        if max_bits <= F32_MAX_BITS {
            let res = vaddq_f64(base, vdivq_f64(diff_sum, w_sum));
            // SAFETY: NEON target feature enabled; `(i + 1) * out_stride < out.len()`.
            unsafe {
                let clamped = clamp_f64x2(res, zero, f32_max);
                let narrow = vcvt_f32_f64(clamped);
                let dst = out.as_mut_ptr().add(i * out_stride);
                *dst = vget_lane_f32::<0>(narrow);
                *dst.add(out_stride) = vget_lane_f32::<1>(narrow);
            }
        } else {
            all_ok &= scalar::xtrans_chroma_phase_f32(
                plane,
                green,
                &[p_idx, g_idx, 2, out_stride],
                tap_offs,
                tap_d2,
                &mut out[i * out_stride..],
            );
        }
        i += 2;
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

#[inline]
#[target_feature(enable = "neon")]
fn av1_sum_dc_ctx_neon(src: &[u8]) -> i32 {
    if src.len() == 16 {
        // SAFETY: `src.len() == 16`; `vld1q_s8` permits unaligned loads.
        let v = unsafe { vld1q_s8(src.as_ptr().cast::<i8>()) };
        i32::from(vaddvq_s8(vshrq_n_s8::<6>(v)))
    } else if src.len() == 8 {
        // SAFETY: `src.len() == 8`; `vld1_s8` permits unaligned loads.
        let v = unsafe { vld1_s8(src.as_ptr().cast::<i8>()) };
        i32::from(vaddv_s8(vshr_n_s8::<6>(v)))
    } else {
        scalar::av1_sum_dc_ctx_scalar(src)
    }
}

/// NEON implementation of [`crate::av1_decode_coeffs_2d`] (zero FMA; uses native
/// `clz`/`csel` SWAR range-coding with NEON `vshrq_n_s8`/`vaddvq_s8` DC-sign context
/// reduction).
#[target_feature(enable = "neon")]
pub(crate) fn av1_decode_coeffs_2d(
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
    let sum_dc = |s: &[u8]| av1_sum_dc_ctx_neon(s);
    let cdf_step = |c: &mut [u16], r: u32, v: u32, u: bool| {
        // SAFETY: Enclosing function requires `#[target_feature(enable = "neon")]`,
        // and `av1_cdf_step` handles all slice lengths and input values safely.
        unsafe { av1_cdf_step(c, r, v, u) }
    };
    match (p.update_cdf, p.diag_h16) {
        (true, true) => scalar::av1_decode_coeffs_2d_core::<true, true, _, _, _>(
            msac,
            data,
            cdfs,
            bufs,
            scan,
            p,
            (scalar::av1_step_packed4_scalar::<true>, sum_dc, cdf_step),
        ),
        (true, false) => scalar::av1_decode_coeffs_2d_core::<true, false, _, _, _>(
            msac,
            data,
            cdfs,
            bufs,
            scan,
            p,
            (scalar::av1_step_packed4_scalar::<true>, sum_dc, cdf_step),
        ),
        (false, true) => scalar::av1_decode_coeffs_2d_core::<false, true, _, _, _>(
            msac,
            data,
            cdfs,
            bufs,
            scan,
            p,
            (scalar::av1_step_packed4_scalar::<false>, sum_dc, cdf_step),
        ),
        (false, false) => scalar::av1_decode_coeffs_2d_core::<false, false, _, _, _>(
            msac,
            data,
            cdfs,
            bufs,
            scan,
            p,
            (scalar::av1_step_packed4_scalar::<false>, sum_dc, cdf_step),
        ),
    }
}

const CRX_INV53_OVF_MASK: u32 = !0x1FFF_FFFF;
const CRX_DQ_VAL_OVF_MASK: u32 = !0x0003_FFFF;
const CRX_DQ_STEP_MAX: u32 = 4096;

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn crx_fold_abs_neon(v: int32x4_t) -> uint32x4_t {
    vreinterpretq_u32_s32(veorq_s32(v, vshrq_n_s32::<31>(v)))
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn crx_inv53_h_i32(l: &[i32], h: &[i32], has_left: bool, out: &mut [i32]) {
    let n = out.len();
    let nl = n.div_ceil(2);
    let h_off = usize::from(has_left);
    if n < 20 || l.len() < nl || h.len() < 10 + h_off {
        scalar::crx_inv53_h_i32(l, h, has_left, out);
        return;
    }
    let end = nl.min(h.len() - h_off);
    let lp = l.as_ptr();
    let hp_base = h.as_ptr();
    let op = out.as_mut_ptr();
    let two = vdupq_n_s32(2);
    let mut ovf = vdupq_n_u32(0);

    // SAFETY: `end >= 9`, so `l[1..5]`, `h[h_off..h_off+4]`, and `h[1+h_off..5+h_off]` fit.
    let (mut e_cur, mut hc_cur) = unsafe {
        let lv = vld1q_s32(lp.add(1));
        let hp = vld1q_s32(hp_base.add(h_off));
        let hc = vld1q_s32(hp_base.add(1 + h_off));
        ovf = vorrq_u32(ovf, crx_fold_abs_neon(lv));
        ovf = vorrq_u32(ovf, crx_fold_abs_neon(hp));
        ovf = vorrq_u32(ovf, crx_fold_abs_neon(hc));
        let d = vshrq_n_s32::<2>(vaddq_s32(vaddq_s32(hp, hc), two));
        (vsubq_s32(lv, d), hc)
    };

    let mut i = 1usize;
    while i + 8 <= end {
        // SAFETY: `i + 8 <= end <= min(nl, h.len() - h_off)` and `2*i + 8 < 2*(i+7) < n`.
        unsafe {
            let j = i + 4;
            let lv = vld1q_s32(lp.add(j));
            let hp = vld1q_s32(hp_base.add(j + h_off - 1));
            let hc_next = vld1q_s32(hp_base.add(j + h_off));
            ovf = vorrq_u32(ovf, crx_fold_abs_neon(lv));
            ovf = vorrq_u32(ovf, crx_fold_abs_neon(hc_next));
            let d = vshrq_n_s32::<2>(vaddq_s32(vaddq_s32(hp, hc_next), two));
            let e_next = vsubq_s32(lv, d);

            let e1 = vextq_s32::<1>(e_cur, e_next);
            let avg = vshrq_n_s32::<1>(vaddq_s32(e_cur, e1));
            let o = vaddq_s32(hc_cur, avg);
            vst2q_s32(op.add(2 * i), int32x4x2_t(e_cur, o));

            e_cur = e_next;
            hc_cur = hc_next;
        }
        i += 4;
    }

    if (vmaxvq_u32(ovf) & CRX_INV53_OVF_MASK) != 0 {
        scalar::crx_inv53_h_i32(l, h, has_left, out);
        return;
    }

    let nh = n / 2;
    let h_last = h.len() - 1;
    for j in i..nl {
        out[2 * j] = scalar::crx_inv53_even_at(l, h, has_left, j);
    }
    let extra_e = (n.is_multiple_of(2) && l.len() > nl)
        .then(|| scalar::crx_inv53_even_at(l, h, has_left, nl));
    for j in i..nh {
        let e0 = out[2 * j];
        let e1 = if 2 * j + 2 < n {
            out[2 * j + 2]
        } else {
            extra_e.unwrap_or(e0)
        };
        out[2 * j + 1] = scalar::crx_inv53_odd_sat(h[(j + h_off).min(h_last)], e0, e1);
    }
    out[0] = scalar::crx_inv53_even_at(l, h, has_left, 0);
    out[1] = scalar::crx_inv53_odd_sat(h[h_off], out[0], out[2]);
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn crx_inv53_v_even_i32(lo: &[i32], hp: &[i32], hc: &[i32], dst: &mut [i32]) {
    let n = lo.len().min(hp.len()).min(hc.len()).min(dst.len());
    let two = vdupq_n_s32(2);
    let mut ovf = vdupq_n_u32(0);
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n <= min(lo, hp, hc, dst).len()`.
        unsafe {
            let vl = vld1q_s32(lo.as_ptr().add(x));
            let vp = vld1q_s32(hp.as_ptr().add(x));
            let vc = vld1q_s32(hc.as_ptr().add(x));
            ovf = vorrq_u32(ovf, crx_fold_abs_neon(vl));
            ovf = vorrq_u32(ovf, crx_fold_abs_neon(vp));
            ovf = vorrq_u32(ovf, crx_fold_abs_neon(vc));
            let dv = vshrq_n_s32::<2>(vaddq_s32(vaddq_s32(vp, vc), two));
            vst1q_s32(dst.as_mut_ptr().add(x), vsubq_s32(vl, dv));
        }
        x += 4;
    }
    if (vmaxvq_u32(ovf) & CRX_INV53_OVF_MASK) != 0 {
        scalar::crx_inv53_v_even_i32(lo, hp, hc, dst);
        return;
    }
    if x < n {
        scalar::crx_inv53_v_even_i32(&lo[x..n], &hp[x..n], &hc[x..n], &mut dst[x..n]);
    }
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn crx_inv53_v_odd_i32(hi: &[i32], e0: &[i32], e1: &[i32], dst: &mut [i32]) {
    let n = hi.len().min(e0.len()).min(e1.len()).min(dst.len());
    let mut ovf = vdupq_n_u32(0);
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n <= min(hi, e0, e1, dst).len()`.
        unsafe {
            let vh = vld1q_s32(hi.as_ptr().add(x));
            let v0 = vld1q_s32(e0.as_ptr().add(x));
            let v1 = vld1q_s32(e1.as_ptr().add(x));
            ovf = vorrq_u32(ovf, crx_fold_abs_neon(vh));
            ovf = vorrq_u32(ovf, crx_fold_abs_neon(v0));
            ovf = vorrq_u32(ovf, crx_fold_abs_neon(v1));
            let avg = vshrq_n_s32::<1>(vaddq_s32(v0, v1));
            vst1q_s32(dst.as_mut_ptr().add(x), vaddq_s32(vh, avg));
        }
        x += 4;
    }
    if (vmaxvq_u32(ovf) & CRX_INV53_OVF_MASK) != 0 {
        scalar::crx_inv53_v_odd_i32(hi, e0, e1, dst);
        return;
    }
    if x < n {
        scalar::crx_inv53_v_odd_i32(&hi[x..n], &e0[x..n], &e1[x..n], &mut dst[x..n]);
    }
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn crx_dequant_row_i32(row: &mut [i32], step: i32) {
    if step == 1 {
        return;
    }
    if step == 0 {
        row.fill(0);
        return;
    }
    if step.unsigned_abs() > CRX_DQ_STEP_MAX {
        scalar::crx_dequant_row_i32(row, step);
        return;
    }
    let n = row.len();
    let vs = vdupq_n_s32(step);
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= row.len()`.
        let v = unsafe { vld1q_s32(row.as_ptr().add(x)) };
        // SAFETY: NEON enabled by caller function attribute.
        let av = unsafe { crx_fold_abs_neon(v) };
        if (vmaxvq_u32(av) & CRX_DQ_VAL_OVF_MASK) == 0 {
            // SAFETY: `x + 4 <= row.len()`; `|v| <= 2^18` and `|step| <= 4096` => `|v*s| <= 2^30`.
            unsafe { vst1q_s32(row.as_mut_ptr().add(x), vmulq_s32(v, vs)) };
        } else {
            for slot in &mut row[x..x + 4] {
                *slot = slot.saturating_mul(step);
            }
        }
        x += 4;
    }
    for slot in &mut row[x..n] {
        *slot = slot.saturating_mul(step);
    }
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn crx_dequant_qp_row_i32(row: &mut [i32], steps: &[i32], x_shift: u32) {
    if steps.is_empty() {
        return;
    }
    if x_shift > 2 {
        scalar::crx_dequant_qp_row_i32(row, steps, x_shift);
        return;
    }
    let n = row.len();
    let last = steps.len() - 1;
    let mut x = 0usize;
    while x + 4 <= n {
        let vs = match x_shift {
            2 => vdupq_n_s32(steps[(x >> 2).min(last)]),
            1 => {
                let q = x >> 1;
                let s0 = steps[q.min(last)];
                let s1 = steps[(q + 1).min(last)];
                vcombine_s32(vdup_n_s32(s0), vdup_n_s32(s1))
            }
            _ => {
                if x + 4 <= steps.len() {
                    // SAFETY: `x + 4 <= steps.len()`.
                    unsafe { vld1q_s32(steps.as_ptr().add(x)) }
                } else {
                    break;
                }
            }
        };
        // SAFETY: `x + 4 <= row.len()`.
        let v = unsafe { vld1q_s32(row.as_ptr().add(x)) };
        // SAFETY: NEON enabled by caller function attribute.
        let (av, as_) = unsafe { (crx_fold_abs_neon(v), crx_fold_abs_neon(vs)) };
        if (vmaxvq_u32(av) & CRX_DQ_VAL_OVF_MASK) == 0 && (vmaxvq_u32(as_) & !0x0FFF) == 0 {
            // SAFETY: `x + 4 <= row.len()`; `|v| <= 2^18` and `|s| <= 4096` => `|v*s| <= 2^30`.
            unsafe { vst1q_s32(row.as_mut_ptr().add(x), vmulq_s32(v, vs)) };
        } else {
            for (dx, slot) in row[x..x + 4].iter_mut().enumerate() {
                *slot = slot.saturating_mul(steps[((x + dx) >> x_shift).min(last)]);
            }
        }
        x += 4;
    }
    for (dx, slot) in row[x..n].iter_mut().enumerate() {
        *slot = slot.saturating_mul(steps[((x + dx) >> x_shift).min(last)]);
    }
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn crx_clamp_i32_to_u16(src: &[i32], dst: &mut [u16], max_val: u16) -> bool {
    let n = src.len().min(dst.len());
    let vmax_s = vdupq_n_s32(i32::from(max_val));
    let vmax_u = vdupq_n_u32(u32::from(max_val));
    let mut bad = vdupq_n_u32(0);
    let mut x = 0usize;
    while x + 8 <= n {
        // SAFETY: `x + 8 <= n <= min(src.len(), dst.len())`.
        unsafe {
            let v0 = vld1q_s32(src.as_ptr().add(x));
            let v1 = vld1q_s32(src.as_ptr().add(x + 4));
            bad = vorrq_u32(bad, vcgtq_u32(vreinterpretq_u32_s32(v0), vmax_u));
            bad = vorrq_u32(bad, vcgtq_u32(vreinterpretq_u32_s32(v1), vmax_u));
            let c0 = vqmovun_s32(vminq_s32(v0, vmax_s));
            let c1 = vqmovun_s32(vminq_s32(v1, vmax_s));
            vst1q_u16(dst.as_mut_ptr().add(x), vcombine_u16(c0, c1));
        }
        x += 8;
    }
    let mut ok = vmaxvq_u32(bad) == 0;
    if x < n {
        ok &= scalar::crx_clamp_i32_to_u16(&src[x..n], &mut dst[x..n], max_val);
    }
    ok
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn crx_decode_ll_row(
    src: &[u8],
    st: &mut crate::CrxBitState,
    prev: &[i32],
    out: &mut [i32],
    init: i32,
) -> bool {
    crate::crx_fast::decode_ll_row(src, st, prev, out, init)
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn crx_decode_ll_row_pair(
    a: crate::CrxLlRowStream<'_>,
    b: crate::CrxLlRowStream<'_>,
    init: i32,
) -> bool {
    crate::crx_fast::decode_ll_row_pair(a, b, init)
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn crx_decode_hp_row(
    src: &[u8],
    st: &mut crate::CrxBitState,
    ctx_prev: &[u8],
    ctx_cur: &mut [u8],
    out: &mut [i32],
    has_prev: bool,
) -> bool {
    crate::crx_fast::decode_hp_row(src, st, ctx_prev, ctx_cur, out, has_prev)
}

/// # Safety
/// Caller must ensure `neon` CPU support is available at runtime.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn rw2_unpack_lsb14_9_u16(src: &[u8], dst: &mut [u16]) -> usize {
    const SHUF0: [u8; 16] = [0, 1, 255, 255, 1, 2, 3, 255, 3, 4, 5, 255, 5, 6, 255, 255];
    const SHUF1: [u8; 16] = [
        7, 8, 255, 255, 8, 9, 10, 255, 10, 11, 12, 255, 12, 13, 255, 255,
    ];
    const SHIFTS: [i32; 4] = [0, -6, -4, -2];
    let n = (src.len() / 16).min(dst.len() / 9);
    // SAFETY: Fixed-size constant arrays of exact lengths 16, 16, and 4.
    let (sh0, sh1, shifts) = unsafe {
        (
            vld1q_u8(SHUF0.as_ptr()),
            vld1q_u8(SHUF1.as_ptr()),
            vld1q_s32(SHIFTS.as_ptr()),
        )
    };
    let mask = vdupq_n_u16(0x3FFF);
    let mut sp = src.as_ptr();
    let mut dp = dst.as_mut_ptr();
    for _ in 0..n {
        // SAFETY: Loop runs `n <= min(src.len()/16, dst.len()/9)` times, so `sp[0..16]` and `dp[0..9]` fit.
        unsafe {
            let v = vld1q_u8(sp);
            let lo = vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(v, sh0)), shifts);
            let hi = vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(v, sh1)), shifts);
            let pk = vandq_u16(vcombine_u16(vmovn_u32(lo), vmovn_u32(hi)), mask);
            vst1q_u16(dp, pk);
            *dp.add(8) = u16::from_le(sp.add(14).cast::<u16>().read_unaligned()) & 0x3FFF;
            sp = sp.add(16);
            dp = dp.add(9);
        }
    }
    n
}

pub(crate) mod demosaic_kernels {
    use core::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    fn safe_disc_f64(a: float64x2_t, b: float64x2_t) -> float64x2_t {
        let sum = vaddq_f64(a, b);
        let ok = vandq_u64(
            vcgtq_f64(sum, vdupq_n_f64(1e-12)),
            vcleq_f64(sum, vdupq_n_f64(f64::MAX)),
        );
        let q = vdivq_f64(a, sum);
        let zero = vdupq_n_f64(0.0);
        let one = vdupq_n_f64(1.0);
        let q = vbslq_f64(vcltq_f64(q, zero), zero, q);
        let q = vbslq_f64(vcgtq_f64(q, one), one, q);
        vbslq_f64(ok, q, vdupq_n_f64(0.5))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn safe_disc_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        let sum = vaddq_f32(a, b);
        let ok = vandq_u32(
            vcgtq_f32(sum, vdupq_n_f32(1.0e-12)),
            vcleq_f32(sum, vdupq_n_f32(f32::MAX)),
        );
        let q = vdivq_f32(a, sum);
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let q = vbslq_f32(vcltq_f32(q, zero), zero, q);
        let q = vbslq_f32(vcgtq_f32(q, one), one, q);
        vbslq_f32(ok, q, vdupq_n_f32(0.5))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn green_ratio_f64(g_n: float64x2_t, c: float64x2_t, c_2: float64x2_t) -> float64x2_t {
        let eps = vdupq_n_f64(1e-5);
        let two = vdupq_n_f64(2.0);
        let two_eps = vdupq_n_f64(2.0 * 1e-5);
        let eq = vceqq_f64(c, c_2);
        let num = vmulq_f64(two, vaddq_f64(c, eps));
        let den = vaddq_f64(vaddq_f64(c, c_2), two_eps);
        let est = vmulq_f64(g_n, vdivq_f64(num, den));
        vbslq_f64(eq, g_n, est)
    }

    /// # Safety
    /// `ptr[0..3]` must be valid for `f32` reads; returns `[ptr[0], ptr[2]]` as `float64x2_t`.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_s2_f64(ptr: *const f32) -> float64x2_t {
        // SAFETY: Caller guarantees `ptr[0..3]` is valid for reads.
        let pair = unsafe { [*ptr, *ptr.add(2)] };
        // SAFETY: `pair` is a 2-element stack `f32` array.
        vcvt_f64_f32(unsafe { vld1_f32(pair.as_ptr()) })
    }

    /// # Safety
    /// Caller must ensure NEON is supported on the current CPU.
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn bayer_rcd_vh_dir_row_f32(rows: [&[f32]; 5], out: &mut [f32]) {
        let min_row = rows.iter().map(|r| r.len()).min().unwrap_or(0);
        let n = out.len().min(min_row.saturating_sub(4));
        let [rm2, rm1, r0, rp1, rp2] = rows;
        let two = vdupq_n_f64(2.0);
        let half = vdupq_n_f64(0.5);
        let k16 = vdupq_n_f64(0.0625);
        let zero = vdupq_n_f64(0.0);
        let mut i = 0usize;
        while i + 2 <= n {
            // SAFETY: `i + 2 <= n <= min_row - 4`, so `i..i+6` fits in every row.
            let (c, n1, s1, w1, e1, n2, s2, w2, e2, nw, ne, sw, se) = unsafe {
                let p0 = r0.as_ptr().add(i);
                let pm1 = rm1.as_ptr().add(i);
                let pp1 = rp1.as_ptr().add(i);
                (
                    vcvt_f64_f32(vld1_f32(p0.add(2))),
                    vcvt_f64_f32(vld1_f32(pm1.add(2))),
                    vcvt_f64_f32(vld1_f32(pp1.add(2))),
                    vcvt_f64_f32(vld1_f32(p0.add(1))),
                    vcvt_f64_f32(vld1_f32(p0.add(3))),
                    vcvt_f64_f32(vld1_f32(rm2.as_ptr().add(i + 2))),
                    vcvt_f64_f32(vld1_f32(rp2.as_ptr().add(i + 2))),
                    vcvt_f64_f32(vld1_f32(p0)),
                    vcvt_f64_f32(vld1_f32(p0.add(4))),
                    vcvt_f64_f32(vld1_f32(pm1.add(1))),
                    vcvt_f64_f32(vld1_f32(pm1.add(3))),
                    vcvt_f64_f32(vld1_f32(pp1.add(1))),
                    vcvt_f64_f32(vld1_f32(pp1.add(3))),
                )
            };
            let c2 = vmulq_f64(two, c);
            let v_diff = vaddq_f64(
                vaddq_f64(
                    vabsq_f64(vsubq_f64(n1, s1)),
                    vabsq_f64(vsubq_f64(vsubq_f64(c2, n2), s2)),
                ),
                vmulq_f64(
                    half,
                    vaddq_f64(vabsq_f64(vsubq_f64(nw, sw)), vabsq_f64(vsubq_f64(ne, se))),
                ),
            );
            let h_diff = vaddq_f64(
                vaddq_f64(
                    vabsq_f64(vsubq_f64(w1, e1)),
                    vabsq_f64(vsubq_f64(vsubq_f64(c2, w2), e2)),
                ),
                vmulq_f64(
                    half,
                    vaddq_f64(vabsq_f64(vsubq_f64(nw, ne)), vabsq_f64(vsubq_f64(sw, se))),
                ),
            );
            let v_x = vabsq_f64(vsubq_f64(c, vmulq_f64(half, vaddq_f64(n1, s1))));
            let h_x = vabsq_f64(vsubq_f64(c, vmulq_f64(half, vaddq_f64(w1, e1))));
            let dv = vsubq_f64(v_x, h_x);
            let dh = vsubq_f64(h_x, v_x);
            let v_tie = vbslq_f64(vcgtq_f64(dv, zero), dv, zero);
            let h_tie = vbslq_f64(vcgtq_f64(dh, zero), dh, zero);
            let v_stat = vaddq_f64(
                vmulq_f64(v_diff, v_diff),
                vmulq_f64(vmulq_f64(k16, v_tie), v_tie),
            );
            let h_stat = vaddq_f64(
                vmulq_f64(h_diff, h_diff),
                vmulq_f64(vmulq_f64(k16, h_tie), h_tie),
            );
            let res = vcvt_f32_f64(safe_disc_f64(v_stat, h_stat));
            // SAFETY: `i + 2 <= n <= out.len()`.
            unsafe { vst1_f32(out.as_mut_ptr().add(i), res) };
            i += 2;
        }
        if i < n {
            crate::scalar::bayer_rcd_vh_dir_row_f32(
                [&rm2[i..], &rm1[i..], &r0[i..], &rp1[i..], &rp2[i..]],
                &mut out[i..n],
            );
        }
    }

    /// # Safety
    /// Caller must ensure NEON is supported on the current CPU.
    #[target_feature(enable = "neon")]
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
        let eps = vdupq_n_f64(1e-5);
        let half = vdupq_n_f64(0.5);
        let eighth = vdupq_n_f64(0.125);
        let zero = vdupq_n_f64(0.0);
        let fmax = vdupq_n_f64(f64::from(f32::MAX));
        let dmax = vdupq_n_f64(f64::MAX);
        let mut i = 0usize;
        while i + 2 <= n {
            let b = 2 * i;
            // SAFETY: `i + 2 <= n` implies `b + 9 <= min_row` and `b + 5 <= min_vh`.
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
                let pv0 = v0.as_ptr().add(b);
                (
                    load_s2_f64(p0),
                    load_s2_f64(p0.add(1)),
                    load_s2_f64(p0.add(2)),
                    load_s2_f64(p0.add(3)),
                    load_s2_f64(p0.add(4)),
                    load_s2_f64(p0.add(5)),
                    load_s2_f64(p0.add(6)),
                    load_s2_f64(rm1.as_ptr().add(b + 3)),
                    load_s2_f64(rp1.as_ptr().add(b + 3)),
                    load_s2_f64(rm2.as_ptr().add(b + 3)),
                    load_s2_f64(rp2.as_ptr().add(b + 3)),
                    load_s2_f64(rm3.as_ptr().add(b + 3)),
                    load_s2_f64(rp3.as_ptr().add(b + 3)),
                    load_s2_f64(pv0),
                    load_s2_f64(pv0.add(1)),
                    load_s2_f64(pv0.add(2)),
                    load_s2_f64(vm1.as_ptr().add(b + 1)),
                    load_s2_f64(vp1.as_ptr().add(b + 1)),
                )
            };
            let ns_mid = vmulq_f64(half, vabsq_f64(vsubq_f64(g_n, g_s)));
            let we_mid = vmulq_f64(half, vabsq_f64(vsubq_f64(g_w, g_e)));
            let n_grad = vaddq_f64(
                vaddq_f64(
                    vaddq_f64(eps, vabsq_f64(vsubq_f64(c, c_n2))),
                    vabsq_f64(vsubq_f64(g_n, g_n3)),
                ),
                ns_mid,
            );
            let s_grad = vaddq_f64(
                vaddq_f64(
                    vaddq_f64(eps, vabsq_f64(vsubq_f64(c, c_s2))),
                    vabsq_f64(vsubq_f64(g_s, g_s3)),
                ),
                ns_mid,
            );
            let w_grad = vaddq_f64(
                vaddq_f64(
                    vaddq_f64(eps, vabsq_f64(vsubq_f64(c, c_w2))),
                    vabsq_f64(vsubq_f64(g_w, g_w3)),
                ),
                we_mid,
            );
            let e_grad = vaddq_f64(
                vaddq_f64(
                    vaddq_f64(eps, vabsq_f64(vsubq_f64(c, c_e2))),
                    vabsq_f64(vsubq_f64(g_e, g_e3)),
                ),
                we_mid,
            );
            let n_est = green_ratio_f64(g_n, c, c_n2);
            let s_est = green_ratio_f64(g_s, c, c_s2);
            let w_est = green_ratio_f64(g_w, c, c_w2);
            let e_est = green_ratio_f64(g_e, c, c_e2);
            let v_est = vaddq_f64(
                n_est,
                vmulq_f64(vsubq_f64(s_est, n_est), safe_disc_f64(n_grad, s_grad)),
            );
            let h_est = vaddq_f64(
                w_est,
                vmulq_f64(vsubq_f64(e_est, w_est), safe_disc_f64(w_grad, e_grad)),
            );
            let vh_sum = vaddq_f64(vaddq_f64(vaddq_f64(vh_n, vh_s), vh_w), vh_e);
            let vh = vaddq_f64(vmulq_f64(half, vh_c), vmulq_f64(eighth, vh_sum));
            let g = vaddq_f64(v_est, vmulq_f64(vsubq_f64(h_est, v_est), vh));
            let fin = vcleq_f64(vabsq_f64(g), dmax);
            let gc = vbslq_f64(vcltq_f64(g, zero), zero, g);
            let gc = vbslq_f64(vcgtq_f64(gc, fmax), fmax, gc);
            let res = vcvt_f32_f64(vbslq_f64(fin, gc, zero));
            // SAFETY: `i + 2 <= n <= out.len()`.
            unsafe { vst1_f32(out.as_mut_ptr().add(i), res) };
            i += 2;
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
    /// Caller must ensure NEON is supported on the current CPU.
    #[target_feature(enable = "neon")]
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
        let eps = vdupq_n_f32(1.0e-5);
        let half = vdupq_n_f32(0.5);
        let sarr = if first_is_chroma {
            [1.0f32, -1.0, 1.0, -1.0]
        } else {
            [-1.0f32, 1.0, -1.0, 1.0]
        };
        // SAFETY: `sarr` is a 4-element stack `f32` array.
        let sign = unsafe { vld1q_f32(sarr.as_ptr()) };
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n <= min_row - 6`, so `i..i+10` fits in every row.
            let (w3, w2, w1, c, e1, e2, e3, n3, n2, n1, s1v, s2, s3) = unsafe {
                let p0 = r0.as_ptr().add(i);
                (
                    vld1q_f32(p0),
                    vld1q_f32(p0.add(1)),
                    vld1q_f32(p0.add(2)),
                    vld1q_f32(p0.add(3)),
                    vld1q_f32(p0.add(4)),
                    vld1q_f32(p0.add(5)),
                    vld1q_f32(p0.add(6)),
                    vld1q_f32(rm3.as_ptr().add(i + 3)),
                    vld1q_f32(rm2.as_ptr().add(i + 3)),
                    vld1q_f32(rm1.as_ptr().add(i + 3)),
                    vld1q_f32(rp1.as_ptr().add(i + 3)),
                    vld1q_f32(rp2.as_ptr().add(i + 3)),
                    vld1q_f32(rp3.as_ptr().add(i + 3)),
                )
            };
            let we_abs = vabsq_f32(vsubq_f32(w1, e1));
            let we_mid = vmulq_f32(half, we_abs);
            let cw2 = vsubq_f32(c, w2);
            let ce2 = vsubq_f32(c, e2);
            let gw = vaddq_f32(
                vaddq_f32(vaddq_f32(eps, vabsq_f32(cw2)), vabsq_f32(vsubq_f32(w1, w3))),
                we_mid,
            );
            let ge = vaddq_f32(
                vaddq_f32(vaddq_f32(eps, vabsq_f32(ce2)), vabsq_f32(vsubq_f32(e1, e3))),
                we_mid,
            );
            let t_h = safe_disc_f32(gw, ge);
            let est_w = vaddq_f32(w1, vmulq_f32(half, cw2));
            let est_e = vaddq_f32(e1, vmulq_f32(half, ce2));
            let ha_h = vaddq_f32(est_w, vmulq_f32(vsubq_f32(est_e, est_w), t_h));
            let out_cd_h = vmulq_f32(sign, vsubq_f32(ha_h, c));
            let out_dh = vaddq_f32(
                we_abs,
                vabsq_f32(vsubq_f32(c, vmulq_f32(half, vaddq_f32(w2, e2)))),
            );

            let ns_abs = vabsq_f32(vsubq_f32(n1, s1v));
            let ns_mid = vmulq_f32(half, ns_abs);
            let cn2 = vsubq_f32(c, n2);
            let cs2 = vsubq_f32(c, s2);
            let gn = vaddq_f32(
                vaddq_f32(vaddq_f32(eps, vabsq_f32(cn2)), vabsq_f32(vsubq_f32(n1, n3))),
                ns_mid,
            );
            let gs = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(eps, vabsq_f32(cs2)),
                    vabsq_f32(vsubq_f32(s1v, s3)),
                ),
                ns_mid,
            );
            let t_v = safe_disc_f32(gn, gs);
            let est_n = vaddq_f32(n1, vmulq_f32(half, cn2));
            let est_s = vaddq_f32(s1v, vmulq_f32(half, cs2));
            let ha_v = vaddq_f32(est_n, vmulq_f32(vsubq_f32(est_s, est_n), t_v));
            let out_cd_v = vmulq_f32(sign, vsubq_f32(ha_v, c));
            let out_dv = vaddq_f32(
                ns_abs,
                vabsq_f32(vsubq_f32(c, vmulq_f32(half, vaddq_f32(n2, s2)))),
            );
            // SAFETY: `i + 4 <= n` fits in all four output slices.
            unsafe {
                vst1q_f32(cd_h.as_mut_ptr().add(i), out_cd_h);
                vst1q_f32(cd_v.as_mut_ptr().add(i), out_cd_v);
                vst1q_f32(dh.as_mut_ptr().add(i), out_dh);
                vst1q_f32(dv.as_mut_ptr().add(i), out_dv);
            }
            i += 4;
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
    /// Caller must ensure NEON is supported on the current CPU.
    #[target_feature(enable = "neon")]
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
        let k1 = vdupq_n_f32(0.0625);
        let k4 = vdupq_n_f32(0.25);
        let k6 = vdupq_n_f32(0.375);
        let half = vdupq_n_f32(0.5);
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`, so `cd_h_row[i..i+8]` and `cd_v_rows[*][i..i+4]` fit.
            let (hm2, hm1, h0, hp1, hp2, a, b, c, d, e) = unsafe {
                let ph = cd_h_row.as_ptr().add(i);
                (
                    vld1q_f32(ph),
                    vld1q_f32(ph.add(1)),
                    vld1q_f32(ph.add(2)),
                    vld1q_f32(ph.add(3)),
                    vld1q_f32(ph.add(4)),
                    vld1q_f32(vm2.as_ptr().add(i)),
                    vld1q_f32(vm1.as_ptr().add(i)),
                    vld1q_f32(v0.as_ptr().add(i)),
                    vld1q_f32(vp1.as_ptr().add(i)),
                    vld1q_f32(vp2.as_ptr().add(i)),
                )
            };
            let mh = vaddq_f32(
                vaddq_f32(
                    vmulq_f32(k1, vaddq_f32(hm2, hp2)),
                    vmulq_f32(k4, vaddq_f32(hm1, hp1)),
                ),
                vmulq_f32(k6, h0),
            );
            let ehv = vaddq_f32(
                vaddq_f32(vabsq_f32(vsubq_f32(h0, hm1)), vabsq_f32(vsubq_f32(h0, hp1))),
                vmulq_f32(
                    half,
                    vaddq_f32(
                        vabsq_f32(vsubq_f32(hm1, hm2)),
                        vabsq_f32(vsubq_f32(hp1, hp2)),
                    ),
                ),
            );
            let mv = vaddq_f32(
                vaddq_f32(
                    vmulq_f32(k1, vaddq_f32(a, e)),
                    vmulq_f32(k4, vaddq_f32(b, d)),
                ),
                vmulq_f32(k6, c),
            );
            let evv = vaddq_f32(
                vaddq_f32(vabsq_f32(vsubq_f32(c, b)), vabsq_f32(vsubq_f32(c, d))),
                vmulq_f32(
                    half,
                    vaddq_f32(vabsq_f32(vsubq_f32(b, a)), vabsq_f32(vsubq_f32(d, e))),
                ),
            );
            // SAFETY: `i + 4 <= n` fits in all four output slices.
            unsafe {
                vst1q_f32(eh.as_mut_ptr().add(i), ehv);
                vst1q_f32(ev.as_mut_ptr().add(i), evv);
                vst1q_f32(mu_h.as_mut_ptr().add(i), mh);
                vst1q_f32(mu_v.as_mut_ptr().add(i), mv);
            }
            i += 4;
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
    use core::arch::aarch64::*;

    use super::transpose_4x4_f32;
    use crate::scalar::{
        self, JXL_EPF_CROSS4, JXL_EPF_DIAMOND12, JXL_EPF_INV_SIGMA_NUM, JXL_EPF_MIN_SIGMA,
        JXL_INV_2COS_4, JXL_INV_2COS_8, JXL_INV_2COS_16, JXL_INV_2COS_32, L2S_POLY,
        LINEAR_TO_SRGB_KNEE, SRGB_SLOPE,
    };
    use crate::{JxlEpfRowParams, JxlXybParams};

    // Strictly FMA-free (separate `vmulq_f32` + `vaddq_f32`/`vsubq_f32`) for
    // bit-exact parity with `scalar` and zero new aarch64 FMA instructions.

    #[inline]
    #[target_feature(enable = "neon")]
    fn idct_lee_4(x: [float32x4_t; 4]) -> [float32x4_t; 4] {
        let k = vdupq_n_f32(core::f32::consts::FRAC_1_SQRT_2);
        let eb = vmulq_f32(x[2], k);
        let ev0 = vaddq_f32(x[0], eb);
        let ev1 = vsubq_f32(x[0], eb);
        let ob = vmulq_f32(vaddq_f32(x[1], x[3]), k);
        let od0 = vmulq_f32(vaddq_f32(x[1], ob), vdupq_n_f32(JXL_INV_2COS_4[0]));
        let od1 = vmulq_f32(vsubq_f32(x[1], ob), vdupq_n_f32(JXL_INV_2COS_4[1]));
        [
            vaddq_f32(ev0, od0),
            vaddq_f32(ev1, od1),
            vsubq_f32(ev1, od1),
            vsubq_f32(ev0, od0),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn idct_lee_8(x: [float32x4_t; 8]) -> [float32x4_t; 8] {
        let ev = idct_lee_4([x[0], x[2], x[4], x[6]]);
        let od = idct_lee_4([
            x[1],
            vaddq_f32(x[1], x[3]),
            vaddq_f32(x[3], x[5]),
            vaddq_f32(x[5], x[7]),
        ]);
        let o0 = vmulq_f32(od[0], vdupq_n_f32(JXL_INV_2COS_8[0]));
        let o1 = vmulq_f32(od[1], vdupq_n_f32(JXL_INV_2COS_8[1]));
        let o2 = vmulq_f32(od[2], vdupq_n_f32(JXL_INV_2COS_8[2]));
        let o3 = vmulq_f32(od[3], vdupq_n_f32(JXL_INV_2COS_8[3]));
        [
            vaddq_f32(ev[0], o0),
            vaddq_f32(ev[1], o1),
            vaddq_f32(ev[2], o2),
            vaddq_f32(ev[3], o3),
            vsubq_f32(ev[3], o3),
            vsubq_f32(ev[2], o2),
            vsubq_f32(ev[1], o1),
            vsubq_f32(ev[0], o0),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn idct_lee_16(x: [float32x4_t; 16]) -> [float32x4_t; 16] {
        let ev = idct_lee_8([x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14]]);
        let od = idct_lee_8([
            x[1],
            vaddq_f32(x[1], x[3]),
            vaddq_f32(x[3], x[5]),
            vaddq_f32(x[5], x[7]),
            vaddq_f32(x[7], x[9]),
            vaddq_f32(x[9], x[11]),
            vaddq_f32(x[11], x[13]),
            vaddq_f32(x[13], x[15]),
        ]);
        let mut out = [vdupq_n_f32(0.0); 16];
        for i in 0..8 {
            let o = vmulq_f32(od[i], vdupq_n_f32(JXL_INV_2COS_16[i]));
            out[i] = vaddq_f32(ev[i], o);
            out[15 - i] = vsubq_f32(ev[i], o);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn idct_lee_32(x: [float32x4_t; 32]) -> [float32x4_t; 32] {
        let mut ev_in = [vdupq_n_f32(0.0); 16];
        let mut od_in = [vdupq_n_f32(0.0); 16];
        ev_in[0] = x[0];
        od_in[0] = x[1];
        for i in 1..16 {
            ev_in[i] = x[2 * i];
            od_in[i] = vaddq_f32(x[2 * i - 1], x[2 * i + 1]);
        }
        let ev = idct_lee_16(ev_in);
        let od = idct_lee_16(od_in);
        let mut out = [vdupq_n_f32(0.0); 32];
        for i in 0..16 {
            let o = vmulq_f32(od[i], vdupq_n_f32(JXL_INV_2COS_32[i]));
            out[i] = vaddq_f32(ev[i], o);
            out[31 - i] = vsubq_f32(ev[i], o);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn idct_1d_8(v: [float32x4_t; 8]) -> [float32x4_t; 8] {
        let s = vdupq_n_f32(core::f32::consts::SQRT_2);
        idct_lee_8([
            v[0],
            vmulq_f32(v[1], s),
            vmulq_f32(v[2], s),
            vmulq_f32(v[3], s),
            vmulq_f32(v[4], s),
            vmulq_f32(v[5], s),
            vmulq_f32(v[6], s),
            vmulq_f32(v[7], s),
        ])
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn idct_1d_16(mut v: [float32x4_t; 16]) -> [float32x4_t; 16] {
        let s = vdupq_n_f32(core::f32::consts::SQRT_2);
        for slot in &mut v[1..] {
            *slot = vmulq_f32(*slot, s);
        }
        idct_lee_16(v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn idct_1d_32(mut v: [float32x4_t; 32]) -> [float32x4_t; 32] {
        let s = vdupq_n_f32(core::f32::consts::SQRT_2);
        for slot in &mut v[1..] {
            *slot = vmulq_f32(*slot, s);
        }
        idct_lee_32(v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_tile_4x4(p: *const f32, stride: usize) -> [float32x4_t; 4] {
        // SAFETY: caller ensures 4 rows of 4 aligned `f32`s at `p + r * stride` are readable.
        unsafe {
            [
                vld1q_f32(p),
                vld1q_f32(p.add(stride)),
                vld1q_f32(p.add(2 * stride)),
                vld1q_f32(p.add(3 * stride)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_tile_4x4(p: *mut f32, stride: usize, v: [float32x4_t; 4]) {
        // SAFETY: caller ensures 4 rows of 4 aligned `f32`s at `p + r * stride` are writable.
        unsafe {
            vst1q_f32(p, v[0]);
            vst1q_f32(p.add(stride), v[1]);
            vst1q_f32(p.add(2 * stride), v[2]);
            vst1q_f32(p.add(3 * stride), v[3]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn jxl_idct_8x8_f32(block: &mut [f32; 64]) {
        let p = block.as_mut_ptr();
        // SAFETY: `block` is 64 contiguous aligned `f32`s (8 rows of stride 8).
        unsafe {
            let tl = load_tile_4x4(p, 8);
            let bl = load_tile_4x4(p.add(32), 8);
            let cl = idct_1d_8([tl[0], tl[1], tl[2], tl[3], bl[0], bl[1], bl[2], bl[3]]);
            let tr = load_tile_4x4(p.add(4), 8);
            let br = load_tile_4x4(p.add(36), 8);
            let cr = idct_1d_8([tr[0], tr[1], tr[2], tr[3], br[0], br[1], br[2], br[3]]);

            let ttl = transpose_4x4_f32([cl[0], cl[1], cl[2], cl[3]]);
            let ttr = transpose_4x4_f32([cr[0], cr[1], cr[2], cr[3]]);
            let top = idct_1d_8([
                ttl[0], ttl[1], ttl[2], ttl[3], ttr[0], ttr[1], ttr[2], ttr[3],
            ]);
            store_tile_4x4(p, 8, transpose_4x4_f32([top[0], top[1], top[2], top[3]]));
            store_tile_4x4(
                p.add(4),
                8,
                transpose_4x4_f32([top[4], top[5], top[6], top[7]]),
            );

            let tbl = transpose_4x4_f32([cl[4], cl[5], cl[6], cl[7]]);
            let tbr = transpose_4x4_f32([cr[4], cr[5], cr[6], cr[7]]);
            let bot = idct_1d_8([
                tbl[0], tbl[1], tbl[2], tbl[3], tbr[0], tbr[1], tbr[2], tbr[3],
            ]);
            store_tile_4x4(
                p.add(32),
                8,
                transpose_4x4_f32([bot[0], bot[1], bot[2], bot[3]]),
            );
            store_tile_4x4(
                p.add(36),
                8,
                transpose_4x4_f32([bot[4], bot[5], bot[6], bot[7]]),
            );
        }
    }

    #[target_feature(enable = "neon")]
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
        for c0 in (0..cols).step_by(4) {
            // SAFETY: `c0 + 4 <= cols` and `block.len() >= rows * cols`.
            unsafe {
                let cp = p.add(c0);
                match rows {
                    8 => {
                        let a = load_tile_4x4(cp, cols);
                        let b = load_tile_4x4(cp.add(4 * cols), cols);
                        let out = idct_1d_8([a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]);
                        store_tile_4x4(cp, cols, [out[0], out[1], out[2], out[3]]);
                        store_tile_4x4(cp.add(4 * cols), cols, [out[4], out[5], out[6], out[7]]);
                    }
                    16 => {
                        let mut v = [vdupq_n_f32(0.0); 16];
                        for (r, slot) in v.iter_mut().enumerate() {
                            *slot = vld1q_f32(cp.add(r * cols));
                        }
                        let out = idct_1d_16(v);
                        for (r, row) in out.into_iter().enumerate() {
                            vst1q_f32(cp.add(r * cols), row);
                        }
                    }
                    _ => {
                        let mut v = [vdupq_n_f32(0.0); 32];
                        for (r, slot) in v.iter_mut().enumerate() {
                            *slot = vld1q_f32(cp.add(r * cols));
                        }
                        let out = idct_1d_32(v);
                        for (r, row) in out.into_iter().enumerate() {
                            vst1q_f32(cp.add(r * cols), row);
                        }
                    }
                }
            }
        }
        for r0 in (0..rows).step_by(4) {
            // SAFETY: `r0 + 4 <= rows` and `block.len() >= rows * cols`.
            unsafe {
                let rp = p.add(r0 * cols);
                match cols {
                    8 => {
                        let a = transpose_4x4_f32(load_tile_4x4(rp, 8));
                        let b = transpose_4x4_f32(load_tile_4x4(rp.add(4), 8));
                        let out = idct_1d_8([a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]);
                        store_tile_4x4(rp, 8, transpose_4x4_f32([out[0], out[1], out[2], out[3]]));
                        store_tile_4x4(
                            rp.add(4),
                            8,
                            transpose_4x4_f32([out[4], out[5], out[6], out[7]]),
                        );
                    }
                    16 => {
                        let mut v = [vdupq_n_f32(0.0); 16];
                        for t in 0..4 {
                            let b = t * 4;
                            v[b..b + 4]
                                .copy_from_slice(&transpose_4x4_f32(load_tile_4x4(rp.add(b), 16)));
                        }
                        let out = idct_1d_16(v);
                        for t in 0..4 {
                            let b = t * 4;
                            store_tile_4x4(
                                rp.add(b),
                                16,
                                transpose_4x4_f32([out[b], out[b + 1], out[b + 2], out[b + 3]]),
                            );
                        }
                    }
                    _ => {
                        let mut v = [vdupq_n_f32(0.0); 32];
                        for t in 0..8 {
                            let b = t * 4;
                            v[b..b + 4]
                                .copy_from_slice(&transpose_4x4_f32(load_tile_4x4(rp.add(b), 32)));
                        }
                        let out = idct_1d_32(v);
                        for t in 0..8 {
                            let b = t * 4;
                            store_tile_4x4(
                                rp.add(b),
                                32,
                                transpose_4x4_f32([out[b], out[b + 1], out[b + 2], out[b + 3]]),
                            );
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn jxl_dequant_block_f32(
        q: &[i32],
        dq: &[f32],
        dst: &mut [f32],
        bias1: f32,
        bias_num: f32,
        inv_q: f32,
    ) {
        let n = q.len().min(dq.len()).min(dst.len());
        let zero_f = vdupq_n_f32(0.0);
        let p1_i = vdupq_n_s32(1);
        let m1_i = vdupq_n_s32(-1);
        let bp1 = vdupq_n_f32(bias1);
        let bm1 = vdupq_n_f32(-bias1);
        let bnum = vdupq_n_f32(bias_num);
        let iq = vdupq_n_f32(inv_q);
        let qp = q.as_ptr();
        let dqp = dq.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n <= min(q.len(), dq.len(), dst.len())`.
            unsafe {
                let qv = vld1q_s32(qp.add(i));
                if vmaxvq_u32(vreinterpretq_u32_s32(qv)) == 0 {
                    vst1q_f32(dp.add(i), zero_f);
                } else {
                    let is_z = vceqzq_s32(qv);
                    let is_p1 = vceqq_s32(qv, p1_i);
                    let is_m1 = vceqq_s32(qv, m1_i);
                    let small = vorrq_u32(is_z, vorrq_u32(is_p1, is_m1));
                    let base = if vminvq_u32(small) == u32::MAX {
                        zero_f
                    } else {
                        let qf = vcvtq_f32_s32(qv);
                        vsubq_f32(qf, vdivq_f32(bnum, qf))
                    };
                    let adj = vbslq_f32(is_p1, bp1, base);
                    let adj = vbslq_f32(is_m1, bm1, adj);
                    let dqv = vld1q_f32(dqp.add(i));
                    let val = vmulq_f32(vmulq_f32(adj, dqv), iq);
                    vst1q_f32(dp.add(i), vbslq_f32(is_z, zero_f, val));
                }
            }
            i += 4;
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

    #[target_feature(enable = "neon")]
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
        let vx = vdupq_n_f32(ytox);
        let vb = vdupq_n_f32(ytob);
        let mut i = 0usize;
        match (ytox != 0.0, ytob != 0.0) {
            (true, true) => {
                while i + 4 <= n {
                    // SAFETY: `i + 4 <= n <= min(dy.len(), dx.len(), db.len())`.
                    unsafe {
                        let yv = vld1q_f32(yp.add(i));
                        vst1q_f32(
                            xp.add(i),
                            vaddq_f32(vld1q_f32(xp.add(i)), vmulq_f32(vx, yv)),
                        );
                        vst1q_f32(
                            bp.add(i),
                            vaddq_f32(vld1q_f32(bp.add(i)), vmulq_f32(vb, yv)),
                        );
                    }
                    i += 4;
                }
            }
            (false, true) => {
                while i + 4 <= n {
                    // SAFETY: `i + 4 <= n <= min(dy.len(), db.len())`.
                    unsafe {
                        let yv = vld1q_f32(yp.add(i));
                        vst1q_f32(
                            bp.add(i),
                            vaddq_f32(vld1q_f32(bp.add(i)), vmulq_f32(vb, yv)),
                        );
                    }
                    i += 4;
                }
            }
            (true, false) => {
                while i + 4 <= n {
                    // SAFETY: `i + 4 <= n <= min(dy.len(), dx.len())`.
                    unsafe {
                        let yv = vld1q_f32(yp.add(i));
                        vst1q_f32(
                            xp.add(i),
                            vaddq_f32(vld1q_f32(xp.add(i)), vmulq_f32(vx, yv)),
                        );
                    }
                    i += 4;
                }
            }
            (false, false) => return,
        }
        if i < n {
            scalar::jxl_cfl_add_f32(&dy[i..n], &mut dx[i..n], &mut db[i..n], ytox, ytob);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn linear_to_srgb_u16_x4(
        v: float32x4_t,
        poly: &[float32x4_t; 8],
        zero: float32x4_t,
        one: float32x4_t,
        knee: float32x4_t,
        slope: float32x4_t,
    ) -> uint16x4_t {
        let pos = vbslq_f32(vcgtq_f32(v, zero), v, zero);
        let c = vminq_f32(pos, one);
        let lin = vmulq_f32(c, slope);
        let t = vsqrtq_f32(vsqrtq_f32(c));
        let mut acc = poly[7];
        acc = vaddq_f32(vmulq_f32(acc, t), poly[6]);
        acc = vaddq_f32(vmulq_f32(acc, t), poly[5]);
        acc = vaddq_f32(vmulq_f32(acc, t), poly[4]);
        acc = vaddq_f32(vmulq_f32(acc, t), poly[3]);
        acc = vaddq_f32(vmulq_f32(acc, t), poly[2]);
        acc = vaddq_f32(vmulq_f32(acc, t), poly[1]);
        acc = vaddq_f32(vmulq_f32(acc, t), poly[0]);
        let curve = vminq_f32(acc, one);
        let s = vbslq_f32(vcleq_f32(c, knee), lin, curve);
        let scaled = vaddq_f32(vmulq_f32(s, vdupq_n_f32(255.0)), vdupq_n_f32(0.5));
        vmovn_u32(vcvtq_u32_f32(scaled))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn xyb_to_srgb_u16_x4(
        xyb: [float32x4_t; 3],
        bc: &[float32x4_t; 3],
        ob: &[float32x4_t; 3],
        m: &[[float32x4_t; 3]; 3],
        poly: &[float32x4_t; 8],
    ) -> [uint16x4_t; 3] {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let knee = vdupq_n_f32(LINEAR_TO_SRGB_KNEE);
        let slope = vdupq_n_f32(SRGB_SLOPE);
        let gl = vsubq_f32(vaddq_f32(xyb[1], xyb[0]), bc[0]);
        let gm = vsubq_f32(vsubq_f32(xyb[1], xyb[0]), bc[1]);
        let gs = vsubq_f32(xyb[2], bc[2]);
        let ml = vaddq_f32(vmulq_f32(vmulq_f32(gl, gl), gl), ob[0]);
        let mm = vaddq_f32(vmulq_f32(vmulq_f32(gm, gm), gm), ob[1]);
        let ms = vaddq_f32(vmulq_f32(vmulq_f32(gs, gs), gs), ob[2]);
        let r = vaddq_f32(
            vaddq_f32(vmulq_f32(m[0][0], ml), vmulq_f32(m[0][1], mm)),
            vmulq_f32(m[0][2], ms),
        );
        let g = vaddq_f32(
            vaddq_f32(vmulq_f32(m[1][0], ml), vmulq_f32(m[1][1], mm)),
            vmulq_f32(m[1][2], ms),
        );
        let bl = vaddq_f32(
            vaddq_f32(vmulq_f32(m[2][0], ml), vmulq_f32(m[2][1], mm)),
            vmulq_f32(m[2][2], ms),
        );
        [
            linear_to_srgb_u16_x4(r, poly, zero, one, knee, slope),
            linear_to_srgb_u16_x4(g, poly, zero, one, knee, slope),
            linear_to_srgb_u16_x4(bl, poly, zero, one, knee, slope),
        ]
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn jxl_xyb_to_srgb_u8(
        x: &[f32],
        y: &[f32],
        b: &[f32],
        params: &JxlXybParams,
        out_rgb: &mut [u8],
    ) {
        let n = x.len().min(y.len()).min(b.len()).min(out_rgb.len() / 3);
        let bc = params.bias_cbrt.map(|v| vdupq_n_f32(v));
        let ob = params.opsin_biases.map(|v| vdupq_n_f32(v));
        let m = params.mat.map(|row| row.map(|v| vdupq_n_f32(v)));
        let poly = L2S_POLY.map(|v| vdupq_n_f32(v));
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let bp = b.as_ptr();
        let op = out_rgb.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`, so `x/y/b[i..i+8]` and `out_rgb[3*i..3*i+24]` are valid.
            unsafe {
                let lo = xyb_to_srgb_u16_x4(
                    [
                        vld1q_f32(xp.add(i)),
                        vld1q_f32(yp.add(i)),
                        vld1q_f32(bp.add(i)),
                    ],
                    &bc,
                    &ob,
                    &m,
                    &poly,
                );
                let hi = xyb_to_srgb_u16_x4(
                    [
                        vld1q_f32(xp.add(i + 4)),
                        vld1q_f32(yp.add(i + 4)),
                        vld1q_f32(bp.add(i + 4)),
                    ],
                    &bc,
                    &ob,
                    &m,
                    &poly,
                );
                let rgb = uint8x8x3_t(
                    vmovn_u16(vcombine_u16(lo[0], hi[0])),
                    vmovn_u16(vcombine_u16(lo[1], hi[1])),
                    vmovn_u16(vcombine_u16(lo[2], hi[2])),
                );
                vst3_u8(op.add(i * 3), rgb);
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
    #[target_feature(enable = "neon")]
    unsafe fn load_plus_f32(cp: *const f32, w: usize) -> [float32x4_t; 5] {
        // SAFETY: caller ensures `cp` has a valid 1-pixel halo around its 4 lanes.
        unsafe {
            [
                vld1q_f32(cp),
                vld1q_f32(cp.sub(w)),
                vld1q_f32(cp.add(w)),
                vld1q_f32(cp.sub(1)),
                vld1q_f32(cp.add(1)),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn plus_sad_f32(
        c: &[float32x4_t; 5],
        np: *const f32,
        w: usize,
    ) -> (float32x4_t, float32x4_t) {
        // SAFETY: caller ensures `np` has a valid 1-pixel halo around its 4 lanes.
        unsafe {
            let n0 = vld1q_f32(np);
            let d0 = vabsq_f32(vsubq_f32(c[0], n0));
            let d1 = vabsq_f32(vsubq_f32(c[1], vld1q_f32(np.sub(w))));
            let d2 = vabsq_f32(vsubq_f32(c[2], vld1q_f32(np.add(w))));
            let d3 = vabsq_f32(vsubq_f32(c[3], vld1q_f32(np.sub(1))));
            let d4 = vabsq_f32(vsubq_f32(c[4], vld1q_f32(np.add(1))));
            let s = vaddq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)), d4);
            (s, n0)
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn sanitize_f32(v: float32x4_t, fmax: float32x4_t, zero: float32x4_t) -> float32x4_t {
        vbslq_f32(vcleq_f32(vabsq_f32(v), fmax), v, zero)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn cross4_plus_sad_f32(cp: *const f32, w: usize) -> [float32x4_t; 4] {
        // SAFETY: caller ensures `cp` has a valid 2-pixel halo around its 4 lanes in stride `w`.
        unsafe {
            let c0 = vld1q_f32(cp);
            let cu = vld1q_f32(cp.sub(w));
            let cd = vld1q_f32(cp.add(w));
            let cl = vld1q_f32(cp.sub(1));
            let cr = vld1q_f32(cp.add(1));
            let d_cu = vabsq_f32(vsubq_f32(c0, cu));
            let d_cd = vabsq_f32(vsubq_f32(cd, c0));
            let d_cl = vabsq_f32(vsubq_f32(c0, cl));
            let d_cr = vabsq_f32(vsubq_f32(cr, c0));
            let cul = vld1q_f32(cp.sub(w + 1));
            let cur = vld1q_f32(cp.sub(w - 1));
            let su = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(d_cu, vabsq_f32(vsubq_f32(cu, vld1q_f32(cp.sub(2 * w))))),
                    vaddq_f32(d_cd, vabsq_f32(vsubq_f32(cl, cul))),
                ),
                vabsq_f32(vsubq_f32(cr, cur)),
            );
            let cdl = vld1q_f32(cp.add(w - 1));
            let cdr = vld1q_f32(cp.add(w + 1));
            let sd = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(d_cd, d_cu),
                    vaddq_f32(
                        vabsq_f32(vsubq_f32(cd, vld1q_f32(cp.add(2 * w)))),
                        vabsq_f32(vsubq_f32(cl, cdl)),
                    ),
                ),
                vabsq_f32(vsubq_f32(cr, cdr)),
            );
            let sl = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(d_cl, vabsq_f32(vsubq_f32(cu, cul))),
                    vaddq_f32(
                        vabsq_f32(vsubq_f32(cd, cdl)),
                        vabsq_f32(vsubq_f32(cl, vld1q_f32(cp.sub(2)))),
                    ),
                ),
                d_cr,
            );
            let sr = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(d_cr, vabsq_f32(vsubq_f32(cu, cur))),
                    vaddq_f32(vabsq_f32(vsubq_f32(cd, cdr)), d_cl),
                ),
                vabsq_f32(vsubq_f32(cr, vld1q_f32(cp.add(2)))),
            );
            [su, sd, sl, sr]
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn cross4_blend_f32(
        cp: *const f32,
        w: usize,
        wt: &[float32x4_t; 4],
        pos: &[uint32x4_t; 4],
        zero: float32x4_t,
    ) -> float32x4_t {
        // SAFETY: caller ensures `cp` has a valid 1-pixel halo around its 4 lanes in stride `w`.
        unsafe {
            let mut a = vld1q_f32(cp);
            a = vaddq_f32(
                a,
                vbslq_f32(pos[0], vmulq_f32(wt[0], vld1q_f32(cp.sub(w))), zero),
            );
            a = vaddq_f32(
                a,
                vbslq_f32(pos[1], vmulq_f32(wt[1], vld1q_f32(cp.add(w))), zero),
            );
            a = vaddq_f32(
                a,
                vbslq_f32(pos[2], vmulq_f32(wt[2], vld1q_f32(cp.sub(1))), zero),
            );
            vaddq_f32(
                a,
                vbslq_f32(pos[3], vmulq_f32(wt[3], vld1q_f32(cp.add(1))), zero),
            )
        }
    }

    #[target_feature(enable = "neon")]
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
        let cs0 = vdupq_n_f32(params.channel_scale[0]);
        let cs1 = vdupq_n_f32(params.channel_scale[1]);
        let cs2 = vdupq_n_f32(params.channel_scale[2]);
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let fmax = vdupq_n_f32(f32::MAX);
        let scale_ok = params.sigma_scale > 0.0 && params.sigma_scale.is_finite();
        let num_base = JXL_EPF_INV_SIGMA_NUM * params.sigma_scale;
        let num_border = num_base * params.border_sad_mul;
        let num_i = if y_border { num_border } else { num_base };
        let num_lo_arr = [num_border, num_i, num_i, num_i];
        let num_hi_arr = [num_i, num_i, num_i, num_border];
        // SAFETY: both stack arrays hold 4 contiguous `f32`s.
        let (num_lo, num_hi) = unsafe {
            (
                vld1q_f32(num_lo_arr.as_ptr()),
                vld1q_f32(num_hi_arr.as_ptr()),
            )
        };

        if params.pass_kind == 1 {
            for (bx, &sig) in sigma_row.iter().enumerate().take(bx_end).skip(1) {
                let x0 = bx * 8;
                // SAFETY: `jxl_epf_validate` guarantees `y >= 2`, `src[c].len() >= (y + 3) * w`,
                // `dst[c].len() >= w`, `x0 >= 8`, and `x0 + 10 <= w` (so `w >= 18` and both
                // 4-lane halves plus their 2-pixel halos stay in bounds).
                unsafe {
                    if !(scale_ok && sig >= JXL_EPF_MIN_SIGMA && sig.is_finite()) {
                        for off in [0usize, 4] {
                            let ci = row + x0 + off;
                            vst1q_f32(d0.add(x0 + off), vld1q_f32(s0.add(ci)));
                            vst1q_f32(d1.add(x0 + off), vld1q_f32(s1.add(ci)));
                            vst1q_f32(d2.add(x0 + off), vld1q_f32(s2.add(ci)));
                        }
                        continue;
                    }
                    let vsig = vdupq_n_f32(sig);
                    let inv_lo = vdivq_f32(num_lo, vsig);
                    let inv_hi = vdivq_f32(num_hi, vsig);
                    for (off, inv_s) in [(0usize, inv_lo), (4usize, inv_hi)] {
                        let xh = x0 + off;
                        let ci = row + xh;
                        let p0 = s0.add(ci);
                        let p1 = s1.add(ci);
                        let p2 = s2.add(ci);
                        let q0 = cross4_plus_sad_f32(p0, w);
                        let mut sad = [
                            vmulq_f32(q0[0], cs0),
                            vmulq_f32(q0[1], cs0),
                            vmulq_f32(q0[2], cs0),
                            vmulq_f32(q0[3], cs0),
                        ];
                        let q1 = cross4_plus_sad_f32(p1, w);
                        for k in 0..4 {
                            sad[k] = vaddq_f32(sad[k], vmulq_f32(q1[k], cs1));
                        }
                        let q2 = cross4_plus_sad_f32(p2, w);
                        let mut wt = [zero; 4];
                        let mut pos = [vdupq_n_u32(0); 4];
                        let mut wsum = one;
                        for k in 0..4 {
                            let sk = vaddq_f32(sad[k], vmulq_f32(q2[k], cs2));
                            let raw_w = vsubq_f32(one, vmulq_f32(sk, inv_s));
                            let pk = vcgtq_f32(raw_w, zero);
                            let wk = vbslq_f32(pk, raw_w, zero);
                            pos[k] = pk;
                            wt[k] = wk;
                            wsum = vaddq_f32(wsum, wk);
                        }
                        let inv_w = vdivq_f32(one, wsum);
                        let a0 = cross4_blend_f32(p0, w, &wt, &pos, zero);
                        let a1 = cross4_blend_f32(p1, w, &wt, &pos, zero);
                        let a2 = cross4_blend_f32(p2, w, &wt, &pos, zero);
                        vst1q_f32(d0.add(xh), sanitize_f32(vmulq_f32(a0, inv_w), fmax, zero));
                        vst1q_f32(d1.add(xh), sanitize_f32(vmulq_f32(a1, inv_w), fmax, zero));
                        vst1q_f32(d2.add(xh), sanitize_f32(vmulq_f32(a2, inv_w), fmax, zero));
                    }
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
            // SAFETY: `jxl_epf_validate` guarantees `y >= margin`, `src[c].len() >=
            // (y + margin + 1) * w`, `dst[c].len() >= w`, `x0 >= 8 >= margin`, and
            // `x0 + 8 + margin <= w`, so both 4-lane halves and their halos stay in bounds.
            unsafe {
                if !(scale_ok && sig >= JXL_EPF_MIN_SIGMA && sig.is_finite()) {
                    for off in [0usize, 4] {
                        let ci = row + x0 + off;
                        vst1q_f32(d0.add(x0 + off), vld1q_f32(s0.add(ci)));
                        vst1q_f32(d1.add(x0 + off), vld1q_f32(s1.add(ci)));
                        vst1q_f32(d2.add(x0 + off), vld1q_f32(s2.add(ci)));
                    }
                    continue;
                }
                let vsig = vdupq_n_f32(sig);
                let inv_lo = vdivq_f32(num_lo, vsig);
                let inv_hi = vdivq_f32(num_hi, vsig);
                for (off, inv_s) in [(0usize, inv_lo), (4usize, inv_hi)] {
                    let xh = x0 + off;
                    let ci = row + xh;
                    let mut wsum = one;
                    let (sum0, sum1, sum2) = if use_plus {
                        let cp0 = load_plus_f32(s0.add(ci), w);
                        let cp1 = load_plus_f32(s1.add(ci), w);
                        let cp2 = load_plus_f32(s2.add(ci), w);
                        let (mut a0, mut a1, mut a2) = (cp0[0], cp1[0], cp2[0]);
                        for &(dy, dx) in offsets {
                            let ni = y.wrapping_add_signed(dy) * w + xh.wrapping_add_signed(dx);
                            let (sc0, n0) = plus_sad_f32(&cp0, s0.add(ni), w);
                            let (sc1, n1) = plus_sad_f32(&cp1, s1.add(ni), w);
                            let (sc2, n2) = plus_sad_f32(&cp2, s2.add(ni), w);
                            let sad = vaddq_f32(
                                vaddq_f32(vmulq_f32(sc0, cs0), vmulq_f32(sc1, cs1)),
                                vmulq_f32(sc2, cs2),
                            );
                            let raw_w = vsubq_f32(one, vmulq_f32(sad, inv_s));
                            let pos = vcgtq_f32(raw_w, zero);
                            let wt = vbslq_f32(pos, raw_w, zero);
                            a0 = vaddq_f32(a0, vbslq_f32(pos, vmulq_f32(wt, n0), zero));
                            a1 = vaddq_f32(a1, vbslq_f32(pos, vmulq_f32(wt, n1), zero));
                            a2 = vaddq_f32(a2, vbslq_f32(pos, vmulq_f32(wt, n2), zero));
                            wsum = vaddq_f32(wsum, wt);
                        }
                        (a0, a1, a2)
                    } else {
                        let c0 = vld1q_f32(s0.add(ci));
                        let c1 = vld1q_f32(s1.add(ci));
                        let c2 = vld1q_f32(s2.add(ci));
                        let (mut a0, mut a1, mut a2) = (c0, c1, c2);
                        for &(dy, dx) in offsets {
                            let ni = y.wrapping_add_signed(dy) * w + xh.wrapping_add_signed(dx);
                            let n0 = vld1q_f32(s0.add(ni));
                            let n1 = vld1q_f32(s1.add(ni));
                            let n2 = vld1q_f32(s2.add(ni));
                            let sad = vaddq_f32(
                                vaddq_f32(
                                    vmulq_f32(vabsq_f32(vsubq_f32(c0, n0)), cs0),
                                    vmulq_f32(vabsq_f32(vsubq_f32(c1, n1)), cs1),
                                ),
                                vmulq_f32(vabsq_f32(vsubq_f32(c2, n2)), cs2),
                            );
                            let raw_w = vsubq_f32(one, vmulq_f32(sad, inv_s));
                            let pos = vcgtq_f32(raw_w, zero);
                            let wt = vbslq_f32(pos, raw_w, zero);
                            a0 = vaddq_f32(a0, vbslq_f32(pos, vmulq_f32(wt, n0), zero));
                            a1 = vaddq_f32(a1, vbslq_f32(pos, vmulq_f32(wt, n1), zero));
                            a2 = vaddq_f32(a2, vbslq_f32(pos, vmulq_f32(wt, n2), zero));
                            wsum = vaddq_f32(wsum, wt);
                        }
                        (a0, a1, a2)
                    };
                    let inv_w = vdivq_f32(one, wsum);
                    vst1q_f32(d0.add(xh), sanitize_f32(vmulq_f32(sum0, inv_w), fmax, zero));
                    vst1q_f32(d1.add(xh), sanitize_f32(vmulq_f32(sum1, inv_w), fmax, zero));
                    vst1q_f32(d2.add(xh), sanitize_f32(vmulq_f32(sum2, inv_w), fmax, zero));
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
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
        if n < 6 {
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

        let vk0 = vdupq_n_f32(k0);
        let vk1 = vdupq_n_f32(k1);
        let vk2 = vdupq_n_f32(k2);
        let mp = rm.as_ptr();
        let cp = r0.as_ptr();
        let pp = rp.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut x = 1usize;
        while x + 4 <= last {
            // SAFETY: `x >= 1` and `x + 4 <= last == n - 1`, so `[x - 1..x + 5]` is inside `0..n`
            // for `rm`, `r0`, `rp`, and `[x..x + 4]` is inside `1..last` for `dst`.
            unsafe {
                let adj = vaddq_f32(
                    vaddq_f32(
                        vaddq_f32(vld1q_f32(mp.add(x)), vld1q_f32(pp.add(x))),
                        vld1q_f32(cp.add(x - 1)),
                    ),
                    vld1q_f32(cp.add(x + 1)),
                );
                let diag = vaddq_f32(
                    vaddq_f32(
                        vaddq_f32(vld1q_f32(mp.add(x - 1)), vld1q_f32(mp.add(x + 1))),
                        vld1q_f32(pp.add(x - 1)),
                    ),
                    vld1q_f32(pp.add(x + 1)),
                );
                let out = vaddq_f32(
                    vaddq_f32(vmulq_f32(vld1q_f32(cp.add(x)), vk0), vmulq_f32(adj, vk1)),
                    vmulq_f32(diag, vk2),
                );
                vst1q_f32(dp.add(x), out);
            }
            x += 4;
        }
        while x < last {
            let adj = ((rm[x] + rp[x]) + r0[x - 1]) + r0[x + 1];
            let diag = ((rm[x - 1] + rm[x + 1]) + rp[x - 1]) + rp[x + 1];
            dst[x] = (r0[x] * k0 + adj * k1) + diag * k2;
            x += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_tile_4x4_sanitized(
        p: *mut f32,
        stride: usize,
        v: [float32x4_t; 4],
        fmax: float32x4_t,
        zero: float32x4_t,
    ) {
        // SAFETY: caller ensures 4 rows of 4 `f32`s at `p + r * stride` are writable.
        unsafe {
            for (r, row) in v.into_iter().enumerate() {
                vst1q_f32(p.add(r * stride), sanitize_f32(row, fmax, zero));
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn jxl_idct_8x8_store_f32(block: &[f32; 64], dst: &mut [f32], dst_stride: usize) {
        if !scalar::jxl_rect_valid(dst.len(), dst_stride, 8, 8) {
            return;
        }
        let sp = block.as_ptr();
        let dp = dst.as_mut_ptr();
        let fmax = vdupq_n_f32(f32::MAX);
        let zero = vdupq_n_f32(0.0);
        // SAFETY: `block` is 64 contiguous `f32`s and `jxl_rect_valid` ensures
        // `7 * dst_stride + 8 <= dst.len()`.
        unsafe {
            let tl = load_tile_4x4(sp, 8);
            let bl = load_tile_4x4(sp.add(32), 8);
            let cl = idct_1d_8([tl[0], tl[1], tl[2], tl[3], bl[0], bl[1], bl[2], bl[3]]);
            let tr = load_tile_4x4(sp.add(4), 8);
            let br = load_tile_4x4(sp.add(36), 8);
            let cr = idct_1d_8([tr[0], tr[1], tr[2], tr[3], br[0], br[1], br[2], br[3]]);

            let ttl = transpose_4x4_f32([cl[0], cl[1], cl[2], cl[3]]);
            let ttr = transpose_4x4_f32([cr[0], cr[1], cr[2], cr[3]]);
            let top = idct_1d_8([
                ttl[0], ttl[1], ttl[2], ttl[3], ttr[0], ttr[1], ttr[2], ttr[3],
            ]);
            store_tile_4x4_sanitized(
                dp,
                dst_stride,
                transpose_4x4_f32([top[0], top[1], top[2], top[3]]),
                fmax,
                zero,
            );
            store_tile_4x4_sanitized(
                dp.add(4),
                dst_stride,
                transpose_4x4_f32([top[4], top[5], top[6], top[7]]),
                fmax,
                zero,
            );

            let tbl = transpose_4x4_f32([cl[4], cl[5], cl[6], cl[7]]);
            let tbr = transpose_4x4_f32([cr[4], cr[5], cr[6], cr[7]]);
            let bot = idct_1d_8([
                tbl[0], tbl[1], tbl[2], tbl[3], tbr[0], tbr[1], tbr[2], tbr[3],
            ]);
            store_tile_4x4_sanitized(
                dp.add(4 * dst_stride),
                dst_stride,
                transpose_4x4_f32([bot[0], bot[1], bot[2], bot[3]]),
                fmax,
                zero,
            );
            store_tile_4x4_sanitized(
                dp.add(4 * dst_stride + 4),
                dst_stride,
                transpose_4x4_f32([bot[4], bot[5], bot[6], bot[7]]),
                fmax,
                zero,
            );
        }
    }

    #[target_feature(enable = "neon")]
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
        let fmax = vdupq_n_f32(f32::MAX);
        let zero = vdupq_n_f32(0.0);
        if transposed {
            let pw4 = pw & !3;
            let ph4 = ph & !3;
            {
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let mut y = 0usize;
                while y < ph4 {
                    let mut x = 0usize;
                    while x < pw4 {
                        // SAFETY: `x + 4 <= pw == sh` and `y + 4 <= ph == sw`, both validated by
                        // `jxl_rect_valid` for `src` and `dst`.
                        unsafe {
                            let tile = load_tile_4x4(sp.add(x * src_stride + y), src_stride);
                            let tr = transpose_4x4_f32(tile);
                            store_tile_4x4_sanitized(
                                dp.add(y * dst_stride + x),
                                dst_stride,
                                tr,
                                fmax,
                                zero,
                            );
                        }
                        x += 4;
                    }
                    y += 4;
                }
            }
            if pw4 < pw {
                for y in 0..ph4 {
                    let drow = &mut dst[y * dst_stride..y * dst_stride + pw];
                    for (x, d) in drow.iter_mut().enumerate().skip(pw4) {
                        let v = src[x * src_stride + y];
                        *d = if v.is_finite() { v } else { 0.0 };
                    }
                }
            }
            for y in ph4..ph {
                let drow = &mut dst[y * dst_stride..y * dst_stride + pw];
                for (x, d) in drow.iter_mut().enumerate() {
                    let v = src[x * src_stride + y];
                    *d = if v.is_finite() { v } else { 0.0 };
                }
            }
        } else {
            let pw4 = pw & !3;
            for y in 0..ph {
                let srow = &src[y * src_stride..y * src_stride + pw];
                let drow = &mut dst[y * dst_stride..y * dst_stride + pw];
                let sp = srow.as_ptr();
                let dp = drow.as_mut_ptr();
                let mut x = 0usize;
                while x < pw4 {
                    // SAFETY: `x + 4 <= pw4 <= pw == srow.len() == drow.len()`.
                    unsafe {
                        let v = vld1q_f32(sp.add(x));
                        vst1q_f32(dp.add(x), sanitize_f32(v, fmax, zero));
                    }
                    x += 4;
                }
                for (d, &v) in drow[pw4..].iter_mut().zip(&srow[pw4..]) {
                    *d = if v.is_finite() { v } else { 0.0 };
                }
            }
        }
    }
}

pub(crate) mod enc_kernels {
    use core::arch::aarch64::*;

    use super::{paeth_u8x8, transpose_4x4_f32};
    use crate::scalar::{
        JPEG_AAN_C2_M_C6, JPEG_AAN_C2_P_C6, JPEG_AAN_C4, JPEG_AAN_C6, JPEG_INV_ZIGZAG_T,
        VP8_FDCT_C, VP8_FDCT_S, VP8_ZIGZAG, enc_rect_valid, paeth_predict,
    };
    use crate::{JpegQuantTable, Vp8QuantParams};

    /// Load 8 interleaved RGB (`CH == 3`, 24 B) or RGBA (`CH == 4`, 32 B) pixels as `(r, g, b)`.
    ///
    /// # Safety
    /// Caller must ensure `ptr` is valid for reading `8 * CH` bytes and `CH` is `3` or `4`.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_rgb8<const CH: usize>(ptr: *const u8) -> (uint8x8_t, uint8x8_t, uint8x8_t) {
        if CH == 3 {
            // SAFETY: `vld3_u8` reads exactly 24 bytes from `ptr`.
            let v = unsafe { vld3_u8(ptr) };
            (v.0, v.1, v.2)
        } else {
            // SAFETY: `vld4_u8` reads exactly 32 bytes from `ptr`.
            let v = unsafe { vld4_u8(ptr) };
            (v.0, v.1, v.2)
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn dot_s16x8<const SHIFT: i32>(
        r: int16x8_t,
        g: int16x8_t,
        b: int16x8_t,
        c: (i16, i16, i16),
        bias: i32,
    ) -> int16x8_t {
        let bv = vdupq_n_s32(bias);
        let lo = vmlal_n_s16(
            vmlal_n_s16(vmlal_n_s16(bv, vget_low_s16(r), c.0), vget_low_s16(g), c.1),
            vget_low_s16(b),
            c.2,
        );
        let hi = vmlal_n_s16(
            vmlal_n_s16(
                vmlal_n_s16(bv, vget_high_s16(r), c.0),
                vget_high_s16(g),
                c.1,
            ),
            vget_high_s16(b),
            c.2,
        );
        vcombine_s16(
            vqmovn_s32(vshrq_n_s32::<SHIFT>(lo)),
            vqmovn_s32(vshrq_n_s32::<SHIFT>(hi)),
        )
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn widen_s16(x: uint8x8_t) -> int16x8_t {
        vreinterpretq_s16_u16(vmovl_u8(x))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn sum_2x2_s16(a0l: uint8x8_t, a1l: uint8x8_t, a0r: uint8x8_t, a1r: uint8x8_t) -> int16x8_t {
        let vl = vaddl_u8(a0l, a1l);
        let vr = vaddl_u8(a0r, a1r);
        vreinterpretq_s16_u16(vpaddq_u16(vl, vr))
    }

    #[target_feature(enable = "neon")]
    fn jpeg_444_inner<const CH: usize>(
        src: &[u8],
        stride: usize,
        y: &mut [i16; 64],
        cb: &mut [i16; 64],
        cr: &mut [i16; 64],
    ) {
        let sp = src.as_ptr();
        let yp = y.as_mut_ptr();
        let cbp = cb.as_mut_ptr();
        let crp = cr.as_mut_ptr();
        for py in 0..8 {
            // SAFETY: Caller verified `enc_rect_valid(src.len(), stride, 8 * CH, 8)`.
            let (ru, gu, bu) = unsafe { load_rgb8::<CH>(sp.add(py * stride)) };
            let (r, g, b) = (widen_s16(ru), widen_s16(gu), widen_s16(bu));
            let yv = dot_s16x8::<11>(r, g, b, (9_798, 19_235, 3_735), 1_024 - (2_048 << 11));
            let cbv = dot_s16x8::<11>(r, g, b, (-5_529, -10_855, 16_384), 1_024);
            let crv = dot_s16x8::<11>(r, g, b, (16_384, -13_720, -2_664), 1_024);
            // SAFETY: `py * 8 + 8 <= 64` for all three `[i16; 64]` outputs.
            unsafe {
                vst1q_s16(yp.add(py * 8), yv);
                vst1q_s16(cbp.add(py * 8), cbv);
                vst1q_s16(crp.add(py * 8), crv);
            }
        }
    }

    #[target_feature(enable = "neon")]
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

    #[target_feature(enable = "neon")]
    fn jpeg_420_inner<const CH: usize>(
        src: &[u8],
        stride: usize,
        y: &mut [[i16; 64]; 4],
        cb: &mut [i16; 64],
        cr: &mut [i16; 64],
    ) {
        let sp = src.as_ptr();
        let cbp = cb.as_mut_ptr();
        let crp = cr.as_mut_ptr();
        let half_row = 8 * CH;
        let yc = (9_798, 19_235, 3_735);
        let yb = 1_024 - (2_048 << 11);
        for cy in 0..8 {
            let r0_off = (cy * 2) * stride;
            let r1_off = r0_off + stride;
            // SAFETY: Caller verified `enc_rect_valid(src.len(), stride, 16 * CH, 16)`.
            let ((r0l, g0l, b0l), (r0r, g0r, b0r), (r1l, g1l, b1l), (r1r, g1r, b1r)) = unsafe {
                (
                    load_rgb8::<CH>(sp.add(r0_off)),
                    load_rgb8::<CH>(sp.add(r0_off + half_row)),
                    load_rgb8::<CH>(sp.add(r1_off)),
                    load_rgb8::<CH>(sp.add(r1_off + half_row)),
                )
            };
            let y0l = dot_s16x8::<11>(widen_s16(r0l), widen_s16(g0l), widen_s16(b0l), yc, yb);
            let y1l = dot_s16x8::<11>(widen_s16(r1l), widen_s16(g1l), widen_s16(b1l), yc, yb);
            let y0r = dot_s16x8::<11>(widen_s16(r0r), widen_s16(g0r), widen_s16(b0r), yc, yb);
            let y1r = dot_s16x8::<11>(widen_s16(r1r), widen_s16(g1r), widen_s16(b1r), yc, yb);
            let rs = sum_2x2_s16(r0l, r1l, r0r, r1r);
            let gs = sum_2x2_s16(g0l, g1l, g0r, g1r);
            let bs = sum_2x2_s16(b0l, b1l, b0r, b1r);
            let cbv = dot_s16x8::<13>(rs, gs, bs, (-5_529, -10_855, 16_384), 4_096);
            let crv = dot_s16x8::<13>(rs, gs, bs, (16_384, -13_720, -2_664), 4_096);

            let b_row = (cy >> 2) * 2;
            let ly = (cy & 3) * 16;
            let yl_ptr = y[b_row].as_mut_ptr();
            let yr_ptr = y[b_row + 1].as_mut_ptr();
            // SAFETY: `ly + 16 <= 64` in each `[i16; 64]` block; `cy * 8 + 8 <= 64` in `cb`/`cr`.
            unsafe {
                vst1q_s16(yl_ptr.add(ly), y0l);
                vst1q_s16(yl_ptr.add(ly + 8), y1l);
                vst1q_s16(yr_ptr.add(ly), y0r);
                vst1q_s16(yr_ptr.add(ly + 8), y1r);
                vst1q_s16(cbp.add(cy * 8), cbv);
                vst1q_s16(crp.add(cy * 8), crv);
            }
        }
    }

    #[target_feature(enable = "neon")]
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

    /// FMA-free 1D AAN FDCT across 4 `f32` lanes (separate `vmulq_n_f32` + `vaddq_f32`).
    #[inline]
    #[target_feature(enable = "neon")]
    fn aan_1d_f32x4(x: [float32x4_t; 8]) -> [float32x4_t; 8] {
        let t0 = vaddq_f32(x[0], x[7]);
        let t7 = vsubq_f32(x[0], x[7]);
        let t1 = vaddq_f32(x[1], x[6]);
        let t6 = vsubq_f32(x[1], x[6]);
        let t2 = vaddq_f32(x[2], x[5]);
        let t5 = vsubq_f32(x[2], x[5]);
        let t3 = vaddq_f32(x[3], x[4]);
        let t4 = vsubq_f32(x[3], x[4]);

        let t10 = vaddq_f32(t0, t3);
        let t13 = vsubq_f32(t0, t3);
        let t11 = vaddq_f32(t1, t2);
        let t12 = vsubq_f32(t1, t2);
        let y0 = vaddq_f32(t10, t11);
        let y4 = vsubq_f32(t10, t11);
        let z1 = vmulq_n_f32(vaddq_f32(t12, t13), JPEG_AAN_C4);
        let y2 = vaddq_f32(t13, z1);
        let y6 = vsubq_f32(t13, z1);

        let t10o = vaddq_f32(t4, t5);
        let t11o = vaddq_f32(t5, t6);
        let t12o = vaddq_f32(t6, t7);
        let z5 = vmulq_n_f32(vsubq_f32(t10o, t12o), JPEG_AAN_C6);
        let z2 = vaddq_f32(vmulq_n_f32(t10o, JPEG_AAN_C2_M_C6), z5);
        let z4 = vaddq_f32(vmulq_n_f32(t12o, JPEG_AAN_C2_P_C6), z5);
        let z3 = vmulq_n_f32(t11o, JPEG_AAN_C4);
        let z11 = vaddq_f32(t7, z3);
        let z13 = vsubq_f32(t7, z3);
        [
            y0,
            vaddq_f32(z11, z4),
            y2,
            vsubq_f32(z13, z2),
            y4,
            vaddq_f32(z13, z2),
            y6,
            vsubq_f32(z11, z4),
        ]
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn jpeg_fdct_quant_8x8(
        block: &[i16; 64],
        qt: &JpegQuantTable,
        out_zz: &mut [i16; 64],
    ) -> u64 {
        let bp = block.as_ptr();
        let mut r_lo = [vdupq_n_f32(0.0); 8];
        let mut r_hi = [vdupq_n_f32(0.0); 8];
        for r in 0..8 {
            // SAFETY: `r * 8 + 8 <= 64` in `block`.
            let v = unsafe { vld1q_s16(bp.add(r * 8)) };
            r_lo[r] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v)));
            r_hi[r] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(v)));
        }
        let c_lo = aan_1d_f32x4(r_lo);
        let c_hi = aan_1d_f32x4(r_hi);

        let tl = transpose_4x4_f32([c_lo[0], c_lo[1], c_lo[2], c_lo[3]]);
        let bl = transpose_4x4_f32([c_lo[4], c_lo[5], c_lo[6], c_lo[7]]);
        let tr = transpose_4x4_f32([c_hi[0], c_hi[1], c_hi[2], c_hi[3]]);
        let br = transpose_4x4_f32([c_hi[4], c_hi[5], c_hi[6], c_hi[7]]);

        let d_lo = aan_1d_f32x4([tl[0], tl[1], tl[2], tl[3], tr[0], tr[1], tr[2], tr[3]]);
        let d_hi = aan_1d_f32x4([bl[0], bl[1], bl[2], bl[3], br[0], br[1], br[2], br[3]]);

        let hi = vdupq_n_s16(1023);
        let lo_ac = vdupq_n_s16(-1023);
        let lo_dc = vsetq_lane_s16::<0>(-1024, lo_ac);
        let qp = qt.inv_q_t.as_ptr();
        let mut raw = [0i16; 64];
        let rp = raw.as_mut_ptr();
        let bit_weights: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
        // SAFETY: `bit_weights` is 8 bytes.
        let bw = unsafe { vld1_u8(bit_weights.as_ptr()) };
        let mut raw_nz = 0u64;
        for u in 0..8 {
            // SAFETY: `u * 8 + 8 <= 64` in `qt.inv_q_t` and `raw`.
            let (iq_l, iq_h) = unsafe { (vld1q_f32(qp.add(u * 8)), vld1q_f32(qp.add(u * 8 + 4))) };
            let ql = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(d_lo[u], iq_l)));
            let qh = vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(d_hi[u], iq_h)));
            let lo = if u == 0 { lo_dc } else { lo_ac };
            let packed = vmaxq_s16(vminq_s16(vcombine_s16(ql, qh), hi), lo);
            // SAFETY: `u * 8 + 8 <= 64` in `raw`.
            unsafe { vst1q_s16(rp.add(u * 8), packed) };
            let nz = vmvn_u8(vmovn_u16(vceqzq_s16(packed)));
            let byte_mask = vaddv_u8(vand_u8(nz, bw));
            raw_nz |= u64::from(byte_mask) << (u * 8);
        }

        out_zz.fill(0);
        if raw_nz == 0 {
            return 0;
        }
        if raw_nz == 1 {
            out_zz[0] = raw[0];
            return 1;
        }
        let mut zz_mask = 0u64;
        while raw_nz != 0 {
            let ti = raw_nz.trailing_zeros() as usize;
            raw_nz &= raw_nz - 1;
            let zi = usize::from(JPEG_INV_ZIGZAG_T[ti]);
            out_zz[zi] = raw[ti];
            zz_mask |= 1u64 << zi;
        }
        zz_mask
    }

    #[target_feature(enable = "neon")]
    fn vp8_yuv420_inner<const CH: usize>(
        src: &[u8],
        stride: usize,
        y: &mut [u8; 256],
        u: &mut [u8; 64],
        v: &mut [u8; 64],
    ) {
        let sp = src.as_ptr();
        let yp = y.as_mut_ptr();
        let up = u.as_mut_ptr();
        let vp = v.as_mut_ptr();
        let half_row = 8 * CH;
        let yc = (8_414, 16_519, 3_208);
        let yb = (16 << 15) + 16_384;
        let cb = (128 << 17) + 65_536;
        for cy in 0..8 {
            let r0_off = (cy * 2) * stride;
            let r1_off = r0_off + stride;
            // SAFETY: Caller verified `enc_rect_valid(src.len(), stride, 16 * CH, 16)`.
            let ((r0l, g0l, b0l), (r0r, g0r, b0r), (r1l, g1l, b1l), (r1r, g1r, b1r)) = unsafe {
                (
                    load_rgb8::<CH>(sp.add(r0_off)),
                    load_rgb8::<CH>(sp.add(r0_off + half_row)),
                    load_rgb8::<CH>(sp.add(r1_off)),
                    load_rgb8::<CH>(sp.add(r1_off + half_row)),
                )
            };
            let y0l = vqmovun_s16(dot_s16x8::<15>(
                widen_s16(r0l),
                widen_s16(g0l),
                widen_s16(b0l),
                yc,
                yb,
            ));
            let y0r = vqmovun_s16(dot_s16x8::<15>(
                widen_s16(r0r),
                widen_s16(g0r),
                widen_s16(b0r),
                yc,
                yb,
            ));
            let y1l = vqmovun_s16(dot_s16x8::<15>(
                widen_s16(r1l),
                widen_s16(g1l),
                widen_s16(b1l),
                yc,
                yb,
            ));
            let y1r = vqmovun_s16(dot_s16x8::<15>(
                widen_s16(r1r),
                widen_s16(g1r),
                widen_s16(b1r),
                yc,
                yb,
            ));
            let rs = sum_2x2_s16(r0l, r1l, r0r, r1r);
            let gs = sum_2x2_s16(g0l, g1l, g0r, g1r);
            let bs = sum_2x2_s16(b0l, b1l, b0r, b1r);
            let uv = vqmovun_s16(dot_s16x8::<17>(rs, gs, bs, (-4_857, -9_535, 14_392), cb));
            let vv = vqmovun_s16(dot_s16x8::<17>(rs, gs, bs, (14_392, -12_052, -2_340), cb));
            // SAFETY: `cy * 32 + 32 <= 256` for `y`; `cy * 8 + 8 <= 64` for `u` and `v`.
            unsafe {
                vst1q_u8(yp.add(cy * 32), vcombine_u8(y0l, y0r));
                vst1q_u8(yp.add(cy * 32 + 16), vcombine_u8(y1l, y1r));
                vst1_u8(up.add(cy * 8), uv);
                vst1_u8(vp.add(cy * 8), vv);
            }
        }
    }

    #[target_feature(enable = "neon")]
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
    #[target_feature(enable = "neon")]
    fn sad_acc_u16(acc: uint16x8_t, a: uint8x16_t, b: uint8x16_t) -> uint16x8_t {
        vabal_high_u8(vabal_u8(acc, vget_low_u8(a), vget_low_u8(b)), a, b)
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn vp8_pick_intra16_sad(
        src: &[u8; 256],
        top: &[u8; 16],
        left: &[u8; 16],
        top_left: u8,
        dc: u8,
        best_pred: &mut [u8; 256],
    ) -> (u8, u32) {
        // SAFETY: `top` is 16 bytes.
        let top_v = unsafe { vld1q_u8(top.as_ptr()) };
        let top_lo = widen_s16(vget_low_u8(top_v));
        let top_hi = widen_s16(vget_high_u8(top_v));
        let dc_v = vdupq_n_u8(dc);
        let tl = i16::from(top_left);
        // Each `u16` lane sums at most `16 * 2 * 255 = 8_160 <= u16::MAX`.
        let mut acc_dc = vdupq_n_u16(0);
        let mut acc_v = vdupq_n_u16(0);
        let mut acc_h = vdupq_n_u16(0);
        let mut acc_tm = vdupq_n_u16(0);
        let sp = src.as_ptr();
        let dp = best_pred.as_mut_ptr();
        for (r, &lv) in left.iter().enumerate() {
            // SAFETY: `r * 16 + 16 <= 256` for `src` and `best_pred`.
            let s = unsafe { vld1q_u8(sp.add(r * 16)) };
            let hv = vdupq_n_u8(lv);
            let lr = vdupq_n_s16(i16::from(lv) - tl);
            let tm = vcombine_u8(
                vqmovun_s16(vaddq_s16(top_lo, lr)),
                vqmovun_s16(vaddq_s16(top_hi, lr)),
            );
            // SAFETY: `r * 16 + 16 <= 256`.
            unsafe { vst1q_u8(dp.add(r * 16), tm) };
            acc_dc = sad_acc_u16(acc_dc, s, dc_v);
            acc_v = sad_acc_u16(acc_v, s, top_v);
            acc_h = sad_acc_u16(acc_h, s, hv);
            acc_tm = sad_acc_u16(acc_tm, s, tm);
        }
        let sads = [
            vaddlvq_u16(acc_dc),
            vaddlvq_u16(acc_v),
            vaddlvq_u16(acc_h),
            vaddlvq_u16(acc_tm),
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
            0 => best_pred.fill(dc),
            1 => {
                for r in 0..16 {
                    // SAFETY: `r * 16 + 16 <= 256`.
                    unsafe { vst1q_u8(dp.add(r * 16), top_v) };
                }
            }
            2 => {
                for (r, &lv) in left.iter().enumerate() {
                    // SAFETY: `r * 16 + 16 <= 256`.
                    unsafe { vst1q_u8(dp.add(r * 16), vdupq_n_u8(lv)) };
                }
            }
            _ => {}
        }
        (best_mode, best_sad)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose_4x4_s32(r: [int32x4_t; 4]) -> [int32x4_t; 4] {
        let t0 = vtrn1q_s32(r[0], r[1]);
        let t1 = vtrn2q_s32(r[0], r[1]);
        let t2 = vtrn1q_s32(r[2], r[3]);
        let t3 = vtrn2q_s32(r[2], r[3]);
        [
            vreinterpretq_s32_s64(vtrn1q_s64(
                vreinterpretq_s64_s32(t0),
                vreinterpretq_s64_s32(t2),
            )),
            vreinterpretq_s32_s64(vtrn1q_s64(
                vreinterpretq_s64_s32(t1),
                vreinterpretq_s64_s32(t3),
            )),
            vreinterpretq_s32_s64(vtrn2q_s64(
                vreinterpretq_s64_s32(t0),
                vreinterpretq_s64_s32(t2),
            )),
            vreinterpretq_s32_s64(vtrn2q_s64(
                vreinterpretq_s64_s32(t1),
                vreinterpretq_s64_s32(t3),
            )),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn fdct_4x4_from_diff(d: [int32x4_t; 4], out: &mut [i16; 16]) {
        let a0 = vaddq_s32(d[0], d[3]);
        let a1 = vaddq_s32(d[1], d[2]);
        let a2 = vsubq_s32(d[1], d[2]);
        let a3 = vsubq_s32(d[0], d[3]);
        let r1 = vdupq_n_s32(1_024);
        let t0 = vshlq_n_s32::<3>(vaddq_s32(a0, a1));
        let t2 = vshlq_n_s32::<3>(vsubq_s32(a0, a1));
        let t1 = vshrq_n_s32::<11>(vmlaq_n_s32(vmlaq_n_s32(r1, a3, VP8_FDCT_C), a2, VP8_FDCT_S));
        let t3 = vshrq_n_s32::<11>(vmlsq_n_s32(vmlaq_n_s32(r1, a3, VP8_FDCT_S), a2, VP8_FDCT_C));

        let [x0, x1, x2, x3] = transpose_4x4_s32([t0, t1, t2, t3]);
        let b0 = vaddq_s32(x0, x3);
        let b1 = vaddq_s32(x1, x2);
        let b2 = vsubq_s32(x1, x2);
        let b3 = vsubq_s32(x0, x3);
        let r_ev = vdupq_n_s32(8);
        let r_od = vdupq_n_s32(131_072);
        let c0 = vshrq_n_s32::<4>(vaddq_s32(vaddq_s32(b0, b1), r_ev));
        let c2 = vshrq_n_s32::<4>(vaddq_s32(vsubq_s32(b0, b1), r_ev));
        let c1 = vshrq_n_s32::<18>(vmlaq_n_s32(
            vmlaq_n_s32(r_od, b3, VP8_FDCT_C),
            b2,
            VP8_FDCT_S,
        ));
        let c3 = vshrq_n_s32::<18>(vmlsq_n_s32(
            vmlaq_n_s32(r_od, b3, VP8_FDCT_S),
            b2,
            VP8_FDCT_C,
        ));

        let [o0, o1, o2, o3] = transpose_4x4_s32([c0, c1, c2, c3]);
        let op = out.as_mut_ptr();
        // SAFETY: `out` has 16 `i16`s.
        unsafe {
            vst1q_s16(op, vcombine_s16(vmovn_s32(o0), vmovn_s32(o1)));
            vst1q_s16(op.add(8), vcombine_s16(vmovn_s32(o2), vmovn_s32(o3)));
        }
    }

    #[target_feature(enable = "neon")]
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
        let mut d = [vdupq_n_s32(0); 4];
        for (r, slot) in d.iter_mut().enumerate() {
            let so = r * src_stride;
            let po = r * pred_stride;
            let sw = u32::from_ne_bytes([src[so], src[so + 1], src[so + 2], src[so + 3]]);
            let pw = u32::from_ne_bytes([pred[po], pred[po + 1], pred[po + 2], pred[po + 3]]);
            let sv = vreinterpret_u8_u32(vdup_n_u32(sw));
            let pv = vreinterpret_u8_u32(vdup_n_u32(pw));
            let diff16 = vreinterpretq_s16_u16(vsubl_u8(sv, pv));
            *slot = vmovl_s16(vget_low_s16(diff16));
        }
        fdct_4x4_from_diff(d, out);
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn vp8_fdct_4x4_16x16(src: &[u8; 256], pred: &[u8; 256], out: &mut [[i16; 16]; 16]) {
        let sp = src.as_ptr();
        let pp = pred.as_ptr();
        for by in 0..4 {
            let base = by * 64;
            let mut d_lo = [vdupq_n_s16(0); 4];
            let mut d_hi = [vdupq_n_s16(0); 4];
            for r in 0..4 {
                // SAFETY: `base + r * 16 + 16 <= 256`.
                let (s, p) = unsafe {
                    (
                        vld1q_u8(sp.add(base + r * 16)),
                        vld1q_u8(pp.add(base + r * 16)),
                    )
                };
                d_lo[r] = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(s), vget_low_u8(p)));
                d_hi[r] = vreinterpretq_s16_u16(vsubl_high_u8(s, p));
            }
            let ob = by * 4;
            fdct_4x4_from_diff(d_lo.map(|v| vmovl_s16(vget_low_s16(v))), &mut out[ob]);
            fdct_4x4_from_diff(d_lo.map(|v| vmovl_s16(vget_high_s16(v))), &mut out[ob + 1]);
            fdct_4x4_from_diff(d_hi.map(|v| vmovl_s16(vget_low_s16(v))), &mut out[ob + 2]);
            fdct_4x4_from_diff(d_hi.map(|v| vmovl_s16(vget_high_s16(v))), &mut out[ob + 3]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn vp8_fwht_4x4(input: &[i16; 16], out: &mut [i32; 16]) {
        let ip = input.as_ptr();
        // SAFETY: `input` has 16 `i16`s.
        let (lo, hi) = unsafe { (vld1q_s16(ip), vld1q_s16(ip.add(8))) };
        let x0 = vmovl_s16(vget_low_s16(lo));
        let x1 = vmovl_s16(vget_high_s16(lo));
        let x2 = vmovl_s16(vget_low_s16(hi));
        let x3 = vmovl_s16(vget_high_s16(hi));
        let a0 = vaddq_s32(x0, x3);
        let a1 = vaddq_s32(x1, x2);
        let a2 = vsubq_s32(x1, x2);
        let a3 = vsubq_s32(x0, x3);
        let [y0, y1, y2, y3] = transpose_4x4_s32([
            vaddq_s32(a0, a1),
            vaddq_s32(a3, a2),
            vsubq_s32(a0, a1),
            vsubq_s32(a3, a2),
        ]);
        let b0 = vaddq_s32(y0, y3);
        let b1 = vaddq_s32(y1, y2);
        let b2 = vsubq_s32(y1, y2);
        let b3 = vsubq_s32(y0, y3);
        let [o0, o1, o2, o3] = transpose_4x4_s32([
            vrshrq_n_s32::<1>(vaddq_s32(b0, b1)),
            vrshrq_n_s32::<1>(vaddq_s32(b3, b2)),
            vrshrq_n_s32::<1>(vsubq_s32(b0, b1)),
            vrshrq_n_s32::<1>(vsubq_s32(b3, b2)),
        ]);
        let op = out.as_mut_ptr();
        // SAFETY: `out` has 16 `i32`s.
        unsafe {
            vst1q_s32(op, o0);
            vst1q_s32(op.add(4), o1);
            vst1q_s32(op.add(8), o2);
            vst1q_s32(op.add(12), o3);
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn vp8_quantize_4x4(
        coeffs: &[i16; 16],
        q: &Vp8QuantParams,
        skip_dc: bool,
        levels_zz: &mut [i16; 16],
        dequant: &mut [i32; 16],
    ) -> u16 {
        let cp = coeffs.as_ptr();
        // SAFETY: `coeffs` has 16 `i16`s.
        let (in_lo, in_hi) = unsafe { (vld1q_s16(cp), vld1q_s16(cp.add(8))) };
        let cs = [
            vmovl_s16(vget_low_s16(in_lo)),
            vmovl_s16(vget_high_s16(in_lo)),
            vmovl_s16(vget_low_s16(in_hi)),
            vmovl_s16(vget_high_s16(in_hi)),
        ];
        let iq_ac = vdupq_n_u32(q.ac_iq);
        let bias_ac = vdupq_n_u32(q.ac_bias);
        let q_ac = vdupq_n_s32(i32::from(q.ac_q));
        let (dc_iq, dc_bias, dc_q) = if skip_dc {
            (0u32, 0u32, 0i32)
        } else {
            (q.dc_iq, q.dc_bias, i32::from(q.dc_q))
        };
        let iq0 = vsetq_lane_u32::<0>(dc_iq, iq_ac);
        let bias0 = vsetq_lane_u32::<0>(dc_bias, bias_ac);
        let q0 = vsetq_lane_s32::<0>(dc_q, q_ac);
        let max_lv = vdupq_n_u32(2_047);

        let mut levels = [0i16; 16];
        let lp = levels.as_mut_ptr();
        let dp = dequant.as_mut_ptr();
        let mut any = vdupq_n_u32(0);
        for (k, &c) in cs.iter().enumerate() {
            let (iq, bias, qv) = if k == 0 {
                (iq0, bias0, q0)
            } else {
                (iq_ac, bias_ac, q_ac)
            };
            let abs = vreinterpretq_u32_s32(vabsq_s32(c));
            let mag = vminq_u32(vshrq_n_u32::<16>(vmlaq_u32(bias, abs, iq)), max_lv);
            any = vorrq_u32(any, mag);
            let mag_s = vreinterpretq_s32_u32(mag);
            let signed = vbslq_s32(vcltzq_s32(c), vnegq_s32(mag_s), mag_s);
            // SAFETY: `k * 4 + 4 <= 16` in `levels` and `dequant`.
            unsafe {
                vst1_s16(lp.add(k * 4), vmovn_s32(signed));
                vst1q_s32(dp.add(k * 4), vmulq_s32(signed, qv));
            }
        }
        if vmaxvq_u32(any) == 0 {
            levels_zz.fill(0);
            return 0;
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
    #[target_feature(enable = "neon")]
    fn abs_i8_u8(v: uint8x16_t) -> uint8x16_t {
        // `vabsq_s8(-128) == -128 == 0x80u8`, matching `i8::unsigned_abs`.
        vreinterpretq_u8_s8(vabsq_s8(vreinterpretq_s8_u8(v)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn paeth_u8x16(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
        vcombine_u8(
            paeth_u8x8(vget_low_u8(a), vget_low_u8(b), vget_low_u8(c)),
            paeth_u8x8(vget_high_u8(a), vget_high_u8(b), vget_high_u8(c)),
        )
    }

    #[target_feature(enable = "neon")]
    fn apply_sub(row: &[u8], bpp: usize, out: &mut [u8]) {
        let n = row.len();
        let head = bpp.min(n);
        out[..head].copy_from_slice(&row[..head]);
        let rp = row.as_ptr();
        let op = out.as_mut_ptr();
        let mut i = head;
        while i + 16 <= n {
            // SAFETY: `i >= head == bpp` and `i + 16 <= n <= out.len()`.
            unsafe {
                vst1q_u8(
                    op.add(i),
                    vsubq_u8(vld1q_u8(rp.add(i)), vld1q_u8(rp.add(i - bpp))),
                );
            }
            i += 16;
        }
        while i < n {
            out[i] = row[i].wrapping_sub(row[i - bpp]);
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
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
        let rp = row.as_ptr();

        let Some(pr) = prev else {
            let mut s0 = 0u64;
            let mut s1 = 0u64;
            for &x in &row[..head] {
                let ax = u64::from((x as i8).unsigned_abs());
                s0 += ax;
                s1 += ax;
            }
            let mut i = head;
            while i + 16 <= n {
                // Batch up to 128 blocks: `128 * 2 * 128 = 32_768 <= u16::MAX` per lane.
                let batch_end = (i + 128 * 16).min(n);
                let mut a0 = vdupq_n_u16(0);
                let mut a1 = vdupq_n_u16(0);
                while i + 16 <= batch_end {
                    // SAFETY: `i >= head == bpp` and `i + 16 <= batch_end <= n`.
                    let (x, a) = unsafe { (vld1q_u8(rp.add(i)), vld1q_u8(rp.add(i - bpp))) };
                    a0 = vpadalq_u8(a0, abs_i8_u8(x));
                    a1 = vpadalq_u8(a1, abs_i8_u8(vsubq_u8(x, a)));
                    i += 16;
                }
                s0 += u64::from(vaddlvq_u16(a0));
                s1 += u64::from(vaddlvq_u16(a1));
            }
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
        let pp = pr.as_ptr();
        let mut i = head;
        while i + 16 <= n {
            // Batch up to 128 blocks: `128 * 2 * 128 = 32_768 <= u16::MAX` per lane.
            let batch_end = (i + 128 * 16).min(n);
            let mut a0 = vdupq_n_u16(0);
            let mut a1 = vdupq_n_u16(0);
            let mut a2 = vdupq_n_u16(0);
            let mut a3 = vdupq_n_u16(0);
            let mut a4 = vdupq_n_u16(0);
            while i + 16 <= batch_end {
                // SAFETY: `i >= head == bpp` and `i + 16 <= batch_end <= n <= pr.len()`.
                let (x, a, b, c) = unsafe {
                    (
                        vld1q_u8(rp.add(i)),
                        vld1q_u8(rp.add(i - bpp)),
                        vld1q_u8(pp.add(i)),
                        vld1q_u8(pp.add(i - bpp)),
                    )
                };
                a0 = vpadalq_u8(a0, abs_i8_u8(x));
                a1 = vpadalq_u8(a1, abs_i8_u8(vsubq_u8(x, a)));
                a2 = vpadalq_u8(a2, abs_i8_u8(vsubq_u8(x, b)));
                a3 = vpadalq_u8(a3, abs_i8_u8(vsubq_u8(x, vhaddq_u8(a, b))));
                a4 = vpadalq_u8(a4, abs_i8_u8(vsubq_u8(x, paeth_u8x16(a, b, c))));
                i += 16;
            }
            s0 += u64::from(vaddlvq_u16(a0));
            s1 += u64::from(vaddlvq_u16(a1));
            s2 += u64::from(vaddlvq_u16(a2));
            s3 += u64::from(vaddlvq_u16(a3));
            s4 += u64::from(vaddlvq_u16(a4));
        }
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
                while j + 16 <= n {
                    // SAFETY: `j + 16 <= n <= pr.len()` and `n <= out.len()`.
                    unsafe {
                        vst1q_u8(
                            op.add(j),
                            vsubq_u8(vld1q_u8(rp.add(j)), vld1q_u8(pp.add(j))),
                        );
                    }
                    j += 16;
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
                while j + 16 <= n {
                    // SAFETY: `j >= head == bpp` and `j + 16 <= n <= pr.len()`, `n <= out.len()`.
                    unsafe {
                        let x = vld1q_u8(rp.add(j));
                        let a = vld1q_u8(rp.add(j - bpp));
                        let b = vld1q_u8(pp.add(j));
                        vst1q_u8(op.add(j), vsubq_u8(x, vhaddq_u8(a, b)));
                    }
                    j += 16;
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
                while j + 16 <= n {
                    // SAFETY: `j >= head == bpp` and `j + 16 <= n <= pr.len()`, `n <= out.len()`.
                    unsafe {
                        let x = vld1q_u8(rp.add(j));
                        let a = vld1q_u8(rp.add(j - bpp));
                        let b = vld1q_u8(pp.add(j));
                        let c = vld1q_u8(pp.add(j - bpp));
                        vst1q_u8(op.add(j), vsubq_u8(x, paeth_u8x16(a, b, c)));
                    }
                    j += 16;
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

pub(crate) mod hbd_dwa_kernels {
    use core::arch::aarch64::*;

    use super::{
        DWA_CSC_CB_B, DWA_CSC_CB_G, DWA_CSC_CR_G, DWA_CSC_CR_R, DWA_IDCT_A, DWA_IDCT_B, DWA_IDCT_C,
        DWA_IDCT_D, DWA_IDCT_DC_SCALE, DWA_IDCT_E, DWA_IDCT_F, DWA_IDCT_G, av1_cdef_constrain_x8,
        dwa_idct_1d_x4, f16_to_f32_bits_x4, f32_to_f16_bits_x4, fcvtl_f16_to_f32_x8,
        fcvtn_f32_to_f16_x8, load_u16x4_arr, store_u16x4_arr, store_u32x4_ne_bytes,
        transpose_4x4_f32, transpose_4x4_u32,
    };
    use crate::{Av1CdefParams, Av1InvTxParams, Av1LpfParams, Av1Tx1d, Av1Yuv8Params, scalar};

    #[inline]
    #[target_feature(enable = "neon")]
    fn dwa_idct_1d_low4_x4(y: [float32x4_t; 4]) -> [float32x4_t; 8] {
        let z = vdupq_n_f32(0.0);
        // Explicit `+ 0.0` preserves exact IEEE-754 signed-zero parity with full 8-point IDCT.
        let t0 = vmulq_n_f32(vaddq_f32(y[0], z), DWA_IDCT_A);
        let t3 = vmulq_n_f32(y[0], DWA_IDCT_A);
        let t1 = vaddq_f32(vmulq_n_f32(y[2], DWA_IDCT_C), z);
        let t2 = vmulq_n_f32(y[2], DWA_IDCT_F);
        let g0 = vaddq_f32(t0, t1);
        let g1 = vaddq_f32(t3, t2);
        let g2 = vsubq_f32(t3, t2);
        let g3 = vsubq_f32(t0, t1);

        let b0 = vaddq_f32(
            vaddq_f32(vmulq_n_f32(y[1], DWA_IDCT_B), vmulq_n_f32(y[3], DWA_IDCT_D)),
            z,
        );
        let b1 = vsubq_f32(vmulq_n_f32(y[1], DWA_IDCT_D), vmulq_n_f32(y[3], DWA_IDCT_G));
        let b2 = vaddq_f32(
            vsubq_f32(vmulq_n_f32(y[1], DWA_IDCT_E), vmulq_n_f32(y[3], DWA_IDCT_B)),
            z,
        );
        let b3 = vaddq_f32(
            vsubq_f32(vmulq_n_f32(y[1], DWA_IDCT_G), vmulq_n_f32(y[3], DWA_IDCT_E)),
            z,
        );
        [
            vaddq_f32(g0, b0),
            vaddq_f32(g1, b1),
            vaddq_f32(g2, b2),
            vaddq_f32(g3, b3),
            vsubq_f32(g3, b3),
            vsubq_f32(g2, b2),
            vsubq_f32(g1, b1),
            vsubq_f32(g0, b0),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn dwa_idct_t_from_f32(
        cols_lo: &[float32x4_t; 8],
        cols_hi: &[float32x4_t; 8],
        lnz: u8,
        dst: &mut [f32; 64],
    ) {
        let (cl, cr) = if lnz < 10 {
            let rt = dwa_idct_1d_low4_x4([cols_lo[0], cols_lo[1], cols_lo[2], cols_lo[3]]);
            let tl = transpose_4x4_f32([rt[0], rt[1], rt[2], rt[3]]);
            let tr = transpose_4x4_f32([rt[4], rt[5], rt[6], rt[7]]);
            (dwa_idct_1d_low4_x4(tl), dwa_idct_1d_low4_x4(tr))
        } else if lnz < 14 {
            let rt = dwa_idct_1d_low4_x4([cols_lo[0], cols_lo[1], cols_lo[2], cols_lo[3]]);
            let rb = dwa_idct_1d_low4_x4([cols_hi[0], cols_hi[1], cols_hi[2], cols_hi[3]]);
            let tl = transpose_4x4_f32([rt[0], rt[1], rt[2], rt[3]]);
            let tr = transpose_4x4_f32([rt[4], rt[5], rt[6], rt[7]]);
            let bl = transpose_4x4_f32([rb[0], rb[1], rb[2], rb[3]]);
            let br = transpose_4x4_f32([rb[4], rb[5], rb[6], rb[7]]);
            (
                dwa_idct_1d_x4([tl[0], tl[1], tl[2], tl[3], bl[0], bl[1], bl[2], bl[3]]),
                dwa_idct_1d_x4([tr[0], tr[1], tr[2], tr[3], br[0], br[1], br[2], br[3]]),
            )
        } else {
            let rt = dwa_idct_1d_x4(*cols_lo);
            let rb = dwa_idct_1d_x4(*cols_hi);
            let tl = transpose_4x4_f32([rt[0], rt[1], rt[2], rt[3]]);
            let tr = transpose_4x4_f32([rt[4], rt[5], rt[6], rt[7]]);
            let bl = transpose_4x4_f32([rb[0], rb[1], rb[2], rb[3]]);
            let br = transpose_4x4_f32([rb[4], rb[5], rb[6], rb[7]]);
            (
                dwa_idct_1d_x4([tl[0], tl[1], tl[2], tl[3], bl[0], bl[1], bl[2], bl[3]]),
                dwa_idct_1d_x4([tr[0], tr[1], tr[2], tr[3], br[0], br[1], br[2], br[3]]),
            )
        };
        let dp = dst.as_mut_ptr();
        for r in 0..8 {
            // SAFETY: `r < 8`, so `r * 8 + 8 <= 64` aligned writable `f32`s in `dst`.
            unsafe {
                vst1q_f32(dp.add(r * 8), cl[r]);
                vst1q_f32(dp.add(r * 8 + 4), cr[r]);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store_rgba_u32x4(
        dst: &mut [u8],
        rb: uint32x4_t,
        gb: uint32x4_t,
        bb: uint32x4_t,
        ab: uint32x4_t,
    ) {
        let px = transpose_4x4_u32([rb, gb, bb, ab]);
        let dp = dst[..64].as_mut_ptr();
        // SAFETY: `dst[..64]` provides 64 contiguous writable bytes (align 1).
        unsafe {
            store_u32x4_ne_bytes(dp, px[0]);
            store_u32x4_ne_bytes(dp.add(16), px[1]);
            store_u32x4_ne_bytes(dp.add(32), px[2]);
            store_u32x4_ne_bytes(dp.add(48), px[3]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn exr_dwa_idct_csc_lut_rgba_8x8_t(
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
        let z = vdupq_n_f32(0.0);
        let mut blocks = [[0.0f32; 64]; 3];
        for c in 0..3 {
            let lnz = last_nz[c];
            if lnz == 0 {
                let mut dc_bits = [0u32; 1];
                scalar::exr_f16_to_f32_bits(&raw_t[c][..1], &mut dc_bits);
                blocks[c].fill(f32::from_bits(dc_bits[0]) * DWA_IDCT_DC_SCALE);
            } else {
                let sp = raw_t[c].as_ptr();
                let mut lo = [z; 8];
                let mut hi = [z; 8];
                let ncols = if lnz < 14 { 4 } else { 8 };
                for col in 0..ncols {
                    // SAFETY: `col < 8`, so `col * 8 + 8 <= 64` aligned `u16`s in `raw_t[c]`.
                    let hl = unsafe { vld1_u16(sp.add(col * 8)) };
                    lo[col] = vreinterpretq_f32_u32(f16_to_f32_bits_x4(hl));
                    if lnz >= 10 {
                        // SAFETY: `col * 8 + 8 <= 64` aligned `u16`s in `raw_t[c]`.
                        let hh = unsafe { vld1_u16(sp.add(col * 8 + 4)) };
                        hi[col] = vreinterpretq_f32_u32(f16_to_f32_bits_x4(hh));
                    }
                }
                dwa_idct_t_from_f32(&lo, &hi, lnz, &mut blocks[c]);
            }
        }
        let one_v = vdupq_n_u32(1.0_f32.to_bits());
        for dy in 0..8 {
            for half in 0..2 {
                let off = dy * 8 + half * 4;
                // SAFETY: `off + 4 <= 64` aligned `f32`s in each `blocks[c]`.
                let (y, cb, cr) = unsafe {
                    (
                        vld1q_f32(blocks[0].as_ptr().add(off)),
                        vld1q_f32(blocks[1].as_ptr().add(off)),
                        vld1q_f32(blocks[2].as_ptr().add(off)),
                    )
                };
                let rf = vaddq_f32(y, vmulq_n_f32(cr, DWA_CSC_CR_R));
                let gf = vsubq_f32(
                    vsubq_f32(y, vmulq_n_f32(cb, DWA_CSC_CB_G)),
                    vmulq_n_f32(cr, DWA_CSC_CR_G),
                );
                let bf = vaddq_f32(y, vmulq_n_f32(cb, DWA_CSC_CB_B));
                let rh = store_u16x4_arr(f32_to_f16_bits_x4(rf)).map(|h| lut[h as usize]);
                let gh = store_u16x4_arr(f32_to_f16_bits_x4(gf)).map(|h| lut[h as usize]);
                let bh = store_u16x4_arr(f32_to_f16_bits_x4(bf)).map(|h| lut[h as usize]);
                let rb = f16_to_f32_bits_x4(load_u16x4_arr(&rh));
                let gb = f16_to_f32_bits_x4(load_u16x4_arr(&gh));
                let bb = f16_to_f32_bits_x4(load_u16x4_arr(&bh));
                let doff = dy * dst_stride + half * 64;
                store_rgba_u32x4(&mut dst[doff..doff + 64], rb, gb, bb, one_v);
            }
        }
    }

    #[target_feature(enable = "neon,fp16")]
    pub(crate) fn exr_dwa_idct_csc_lut_rgba_8x8_t_fp16(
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
        let z = vdupq_n_f32(0.0);
        let abs_mask = vdupq_n_u16(0x7fff);
        let mut blocks = [[0.0f32; 64]; 3];
        for c in 0..3 {
            let lnz = last_nz[c];
            if lnz == 0 {
                let mut dc_bits = [0u32; 1];
                scalar::exr_f16_to_f32_bits(&raw_t[c][..1], &mut dc_bits);
                blocks[c].fill(f32::from_bits(dc_bits[0]) * DWA_IDCT_DC_SCALE);
            } else {
                let sp = raw_t[c].as_ptr();
                let mut lo = [z; 8];
                let mut hi = [z; 8];
                let ncols = if lnz < 14 { 4 } else { 8 };
                let mut abs_max = vdupq_n_u16(0);
                for col in 0..ncols {
                    // SAFETY: `col < 8`, so `col * 8 + 8 <= 64` aligned `u16`s; `neon,fp16` active.
                    let h = unsafe { vld1q_u16(sp.add(col * 8)) };
                    let h_chk = if lnz < 10 {
                        vcombine_u16(vget_low_u16(h), vdup_n_u16(0))
                    } else {
                        h
                    };
                    abs_max = vmaxq_u16(abs_max, vandq_u16(h_chk, abs_mask));
                    // SAFETY: `neon` and `fp16` are active.
                    let (fl, fh) = unsafe { fcvtl_f16_to_f32_x8(h_chk) };
                    lo[col] = vreinterpretq_f32_u32(fl);
                    hi[col] = vreinterpretq_f32_u32(fh);
                }
                if vmaxvq_u16(abs_max) > 0x7c00 {
                    exr_dwa_idct_csc_lut_rgba_8x8_t(raw_t, last_nz, lut, dst, dst_stride);
                    return;
                }
                dwa_idct_t_from_f32(&lo, &hi, lnz, &mut blocks[c]);
            }
        }
        let mut rh = [0u16; 64];
        let mut gh = [0u16; 64];
        let mut bh = [0u16; 64];
        for dy in 0..8 {
            let off = dy * 8;
            let csc4 = |o: usize| {
                // SAFETY: `o + 4 <= 64` aligned `f32`s in each `blocks[c]`.
                let (y, cb, cr) = unsafe {
                    (
                        vld1q_f32(blocks[0].as_ptr().add(o)),
                        vld1q_f32(blocks[1].as_ptr().add(o)),
                        vld1q_f32(blocks[2].as_ptr().add(o)),
                    )
                };
                (
                    vaddq_f32(y, vmulq_n_f32(cr, DWA_CSC_CR_R)),
                    vsubq_f32(
                        vsubq_f32(y, vmulq_n_f32(cb, DWA_CSC_CB_G)),
                        vmulq_n_f32(cr, DWA_CSC_CR_G),
                    ),
                    vaddq_f32(y, vmulq_n_f32(cb, DWA_CSC_CB_B)),
                )
            };
            let (r0, g0, b0) = csc4(off);
            let (r1, g1, b1) = csc4(off + 4);
            // SAFETY: `off + 8 <= 64` aligned `u16`s; `neon` and `fp16` are active.
            unsafe {
                vst1q_u16(rh.as_mut_ptr().add(off), fcvtn_f32_to_f16_x8(r0, r1));
                vst1q_u16(gh.as_mut_ptr().add(off), fcvtn_f32_to_f16_x8(g0, g1));
                vst1q_u16(bh.as_mut_ptr().add(off), fcvtn_f32_to_f16_x8(b0, b1));
            }
        }
        for i in 0..64 {
            rh[i] = lut[rh[i] as usize];
            gh[i] = lut[gh[i] as usize];
            bh[i] = lut[bh[i] as usize];
        }
        let one_v = vdupq_n_u32(1.0_f32.to_bits());
        let one_ne = 1.0_f32.to_ne_bytes();
        for dy in 0..8 {
            let off = dy * 8;
            // SAFETY: `off + 8 <= 64` aligned `u16`s.
            let (rv, gv, bv) = unsafe {
                (
                    vld1q_u16(rh.as_ptr().add(off)),
                    vld1q_u16(gh.as_ptr().add(off)),
                    vld1q_u16(bh.as_ptr().add(off)),
                )
            };
            let mx = vmaxq_u16(
                vmaxq_u16(vandq_u16(rv, abs_mask), vandq_u16(gv, abs_mask)),
                vandq_u16(bv, abs_mask),
            );
            let row = &mut dst[dy * dst_stride..dy * dst_stride + 128];
            if vmaxvq_u16(mx) <= 0x7c00 {
                // SAFETY: `neon` and `fp16` are active.
                let ((rl, ru), (gl, gu), (bl, bu)) = unsafe {
                    (
                        fcvtl_f16_to_f32_x8(rv),
                        fcvtl_f16_to_f32_x8(gv),
                        fcvtl_f16_to_f32_x8(bv),
                    )
                };
                store_rgba_u32x4(&mut row[..64], rl, gl, bl, one_v);
                store_rgba_u32x4(&mut row[64..128], ru, gu, bu, one_v);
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

    #[target_feature(enable = "neon")]
    pub(crate) fn exr_dwa_csc709_inv_8x8(
        y: &mut [f32; 64],
        cb: &mut [f32; 64],
        cr: &mut [f32; 64],
    ) {
        let (yp, cbp, crp) = (y.as_mut_ptr(), cb.as_mut_ptr(), cr.as_mut_ptr());
        for off in (0..64).step_by(4) {
            // SAFETY: `off + 4 <= 64` aligned `f32`s in each disjoint `[f32; 64]`.
            unsafe {
                let yv = vld1q_f32(yp.add(off));
                let cbv = vld1q_f32(cbp.add(off));
                let crv = vld1q_f32(crp.add(off));
                let r = vaddq_f32(yv, vmulq_n_f32(crv, DWA_CSC_CR_R));
                let g = vsubq_f32(
                    vsubq_f32(yv, vmulq_n_f32(cbv, DWA_CSC_CB_G)),
                    vmulq_n_f32(crv, DWA_CSC_CR_G),
                );
                let b = vaddq_f32(yv, vmulq_n_f32(cbv, DWA_CSC_CB_B));
                vst1q_f32(yp.add(off), r);
                vst1q_f32(cbp.add(off), g);
                vst1q_f32(crp.add(off), b);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_u16x8_le(bytes: &[u8]) -> uint16x8_t {
        let bp = bytes[..16].as_ptr();
        // SAFETY: `bytes[..16]` provides 16 readable bytes (align 1).
        let raw = unsafe { vld1q_u8(bp) };
        #[cfg(target_endian = "big")]
        let raw = vrev16q_u8(raw);
        vreinterpretq_u16_u8(raw)
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn exr_unpack_rgba_f16_le_to_f32(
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
        let mut i = 0usize;
        while i + 8 <= n {
            let bo = i * 2;
            let rv = load_u16x8_le(&r[bo..bo + 16]);
            let gv = load_u16x8_le(&g[bo..bo + 16]);
            let bv = load_u16x8_le(&b[bo..bo + 16]);
            let av = load_u16x8_le(&a[bo..bo + 16]);
            store_rgba_u32x4(
                dst[i..i + 4].as_flattened_mut(),
                f16_to_f32_bits_x4(vget_low_u16(rv)),
                f16_to_f32_bits_x4(vget_low_u16(gv)),
                f16_to_f32_bits_x4(vget_low_u16(bv)),
                f16_to_f32_bits_x4(vget_low_u16(av)),
            );
            store_rgba_u32x4(
                dst[i + 4..i + 8].as_flattened_mut(),
                f16_to_f32_bits_x4(vget_high_u16(rv)),
                f16_to_f32_bits_x4(vget_high_u16(gv)),
                f16_to_f32_bits_x4(vget_high_u16(bv)),
                f16_to_f32_bits_x4(vget_high_u16(av)),
            );
            i += 8;
        }
        if i < n {
            let (bo, be) = (i * 2, n * 2);
            scalar::exr_unpack_rgba_f16_le_to_f32(
                &r[bo..be],
                &g[bo..be],
                &b[bo..be],
                &a[bo..be],
                &mut dst[i..n],
            );
        }
    }

    #[target_feature(enable = "neon,fp16")]
    pub(crate) fn exr_unpack_rgba_f16_le_to_f32_fp16(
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
        let abs_mask = vdupq_n_u16(0x7fff);
        let mut i = 0usize;
        while i + 8 <= n {
            let bo = i * 2;
            let rv = load_u16x8_le(&r[bo..bo + 16]);
            let gv = load_u16x8_le(&g[bo..bo + 16]);
            let bv = load_u16x8_le(&b[bo..bo + 16]);
            let av = load_u16x8_le(&a[bo..bo + 16]);
            let m0 = vmaxq_u16(vandq_u16(rv, abs_mask), vandq_u16(gv, abs_mask));
            let m1 = vmaxq_u16(vandq_u16(bv, abs_mask), vandq_u16(av, abs_mask));
            if vmaxvq_u16(vmaxq_u16(m0, m1)) <= 0x7c00 {
                // SAFETY: `neon` and `fp16` are active.
                let ((rl, ru), (gl, gu), (bl, bu), (al, au)) = unsafe {
                    (
                        fcvtl_f16_to_f32_x8(rv),
                        fcvtl_f16_to_f32_x8(gv),
                        fcvtl_f16_to_f32_x8(bv),
                        fcvtl_f16_to_f32_x8(av),
                    )
                };
                store_rgba_u32x4(dst[i..i + 4].as_flattened_mut(), rl, gl, bl, al);
                store_rgba_u32x4(dst[i + 4..i + 8].as_flattened_mut(), ru, gu, bu, au);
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
            let (bo, be) = (i * 2, n * 2);
            scalar::exr_unpack_rgba_f16_le_to_f32(
                &r[bo..be],
                &g[bo..be],
                &b[bo..be],
                &a[bo..be],
                &mut dst[i..n],
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn av1_add_dc_u16(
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
        let d8 = vdupq_n_u16(mag);
        let m8 = vdupq_n_u16(max_val);
        let d4 = vdup_n_u16(mag);
        let m4 = vdup_n_u16(max_val);
        for i in 0..h {
            let row = &mut dst[i * stride..i * stride + w];
            let rp = row.as_mut_ptr();
            let mut j = 0usize;
            while j + 8 <= w {
                // SAFETY: `j + 8 <= w == row.len()` aligned `u16`s.
                unsafe {
                    let x = vld1q_u16(rp.add(j));
                    let s = if pos {
                        vqaddq_u16(x, d8)
                    } else {
                        vqsubq_u16(x, d8)
                    };
                    vst1q_u16(rp.add(j), vminq_u16(s, m8));
                }
                j += 8;
            }
            if j + 4 <= w {
                // SAFETY: `j + 4 <= w == row.len()` aligned `u16`s.
                unsafe {
                    let x = vld1_u16(rp.add(j));
                    let s = if pos {
                        vqadd_u16(x, d4)
                    } else {
                        vqsub_u16(x, d4)
                    };
                    vst1_u16(rp.add(j), vmin_u16(s, m4));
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
    #[target_feature(enable = "neon")]
    fn transpose_4x4_s32(p: [int32x4_t; 4]) -> [int32x4_t; 4] {
        transpose_4x4_u32(p.map(|v| vreinterpretq_u32_s32(v))).map(|v| vreinterpretq_s32_u32(v))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn clamp_s32x4(v: int32x4_t, lo: int32x4_t, hi: int32x4_t) -> int32x4_t {
        vminq_s32(vmaxq_s32(v, lo), hi)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn rev_s32x4(v: int32x4_t) -> int32x4_t {
        let r = vrev64q_s32(v);
        vextq_s32::<2>(r, r)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn mul_rshr12_s32x4<const WIDE: bool>(v: int32x4_t, k: i32) -> int32x4_t {
        if WIDE {
            let lo = vrshrn_n_s64::<12>(vmull_n_s32(vget_low_s32(v), k));
            vrshrn_high_n_s64::<12>(lo, vmull_high_n_s32(v, k))
        } else {
            vrshrq_n_s32::<12>(vmulq_n_s32(v, k))
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn av1_bf_s32x4<const WIDE: bool>(
        buf: &mut [int32x4_t],
        a: usize,
        b: usize,
        angle: i32,
        flip: bool,
        (lo, hi): (int32x4_t, int32x4_t),
    ) {
        let ta = buf[a];
        let tb = buf[b];
        let c = i32::from(scalar::av1_cos128(angle));
        let s = i32::from(scalar::av1_sin128(angle));
        let (x, y) = if WIDE {
            let (al, bl) = (vget_low_s32(ta), vget_low_s32(tb));
            let xl = vmlsl_n_s32(vmull_n_s32(al, c), bl, s);
            let xh = vmlsl_high_n_s32(vmull_high_n_s32(ta, c), tb, s);
            let yl = vmlal_n_s32(vmull_n_s32(al, s), bl, c);
            let yh = vmlal_high_n_s32(vmull_high_n_s32(ta, s), tb, c);
            let xv = vrshrn_high_n_s64::<12>(vrshrn_n_s64::<12>(xl), xh);
            let yv = vrshrn_high_n_s64::<12>(vrshrn_n_s64::<12>(yl), yh);
            (clamp_s32x4(xv, lo, hi), clamp_s32x4(yv, lo, hi))
        } else {
            let xv = vrshrq_n_s32::<12>(vmlsq_n_s32(vmulq_n_s32(ta, c), tb, s));
            let yv = vrshrq_n_s32::<12>(vmlaq_n_s32(vmulq_n_s32(ta, s), tb, c));
            (clamp_s32x4(xv, lo, hi), clamp_s32x4(yv, lo, hi))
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
    #[target_feature(enable = "neon")]
    fn av1_hd_s32x4(
        buf: &mut [int32x4_t],
        a: usize,
        b: usize,
        flip: bool,
        (lo, hi): (int32x4_t, int32x4_t),
    ) {
        let (i, j) = if flip { (b, a) } else { (a, b) };
        let (x, y) = (buf[i], buf[j]);
        buf[i] = clamp_s32x4(vaddq_s32(x, y), lo, hi);
        buf[j] = clamp_s32x4(vsubq_s32(x, y), lo, hi);
    }

    #[target_feature(enable = "neon")]
    fn av1_idct_1d_s32x4<const WIDE: bool>(
        out: &mut [int32x4_t; 64],
        n: usize,
        lim: (int32x4_t, int32x4_t),
    ) {
        if n == 2 {
            let mut b = [out[0], out[2], out[1], out[3]];
            av1_bf_s32x4::<WIDE>(&mut b, 0, 1, 32, true, lim);
            av1_bf_s32x4::<WIDE>(&mut b, 2, 3, 48, false, lim);
            av1_hd_s32x4(&mut b, 0, 3, false, lim);
            av1_hd_s32x4(&mut b, 1, 2, false, lim);
            out[..4].copy_from_slice(&b);
            return;
        }
        if n == 3 {
            let mut b = [
                out[0], out[4], out[2], out[6], out[1], out[5], out[3], out[7],
            ];
            av1_bf_s32x4::<WIDE>(&mut b, 4, 7, 56, false, lim);
            av1_bf_s32x4::<WIDE>(&mut b, 5, 6, 24, false, lim);
            av1_bf_s32x4::<WIDE>(&mut b, 0, 1, 32, true, lim);
            av1_bf_s32x4::<WIDE>(&mut b, 2, 3, 48, false, lim);
            av1_hd_s32x4(&mut b, 4, 5, false, lim);
            av1_hd_s32x4(&mut b, 6, 7, true, lim);
            av1_hd_s32x4(&mut b, 0, 3, false, lim);
            av1_hd_s32x4(&mut b, 1, 2, false, lim);
            av1_bf_s32x4::<WIDE>(&mut b, 6, 5, 32, true, lim);
            av1_hd_s32x4(&mut b, 0, 7, false, lim);
            av1_hd_s32x4(&mut b, 1, 6, false, lim);
            av1_hd_s32x4(&mut b, 2, 5, false, lim);
            av1_hd_s32x4(&mut b, 3, 4, false, lim);
            out[..8].copy_from_slice(&b);
            return;
        }
        let len = 1usize << n;
        let mut work = [vdupq_n_s32(0); 64];
        for (i, &v) in out[..len].iter().enumerate() {
            work[scalar::av1_brev(n, i) & 63] = v;
        }
        let buf = &mut work;
        if n == 6 {
            for i in 0..16 {
                av1_bf_s32x4::<WIDE>(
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
                av1_bf_s32x4::<WIDE>(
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
                av1_hd_s32x4(buf, 32 + i * 2, 33 + i * 2, (i & 1) != 0, lim);
            }
        }
        for i in 0..4 {
            av1_bf_s32x4::<WIDE>(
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
                av1_hd_s32x4(buf, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0, lim);
            }
        }
        if n == 6 {
            for i in 0..4 {
                for j in 0..2 {
                    av1_bf_s32x4::<WIDE>(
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
            av1_bf_s32x4::<WIDE>(buf, 4 + i, 7 - i, 56 - 32 * (i as i32), false, lim);
        }
        for i in 0..4 {
            av1_hd_s32x4(buf, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0, lim);
        }
        if n >= 5 {
            for i in 0..2 {
                for j in 0..2 {
                    av1_bf_s32x4::<WIDE>(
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
                    av1_hd_s32x4(buf, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0, lim);
                }
            }
        }
        for i in 0..2 {
            av1_bf_s32x4::<WIDE>(buf, 2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0, lim);
        }
        for i in 0..2 {
            av1_hd_s32x4(buf, 4 + 2 * i, 5 + 2 * i, i != 0, lim);
        }
        for i in 0..2 {
            av1_bf_s32x4::<WIDE>(buf, 14 - i, 9 + i, 48 + 64 * (i as i32), true, lim);
        }
        if n >= 5 {
            for i in 0..4 {
                for j in 0..2 {
                    av1_hd_s32x4(buf, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0, lim);
                }
            }
        }
        if n == 6 {
            for i in 0..2 {
                for j in 0..4 {
                    av1_bf_s32x4::<WIDE>(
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
            av1_hd_s32x4(buf, i, 3 - i, false, lim);
        }
        av1_bf_s32x4::<WIDE>(buf, 6, 5, 32, true, lim);
        for i in 0..2 {
            for j in 0..2 {
                av1_hd_s32x4(buf, 8 + 4 * i + j, 11 + 4 * i - j, i != 0, lim);
            }
        }
        if n >= 5 {
            for i in 0..4 {
                av1_bf_s32x4::<WIDE>(buf, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true, lim);
            }
        }
        if n == 6 {
            for i in 0..4 {
                for j in 0..4 {
                    av1_hd_s32x4(buf, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0, lim);
                }
            }
        }
        for i in 0..4 {
            av1_hd_s32x4(buf, i, 7 - i, false, lim);
        }
        for i in 0..2 {
            av1_bf_s32x4::<WIDE>(buf, 13 - i, 10 + i, 32, true, lim);
        }
        if n >= 5 {
            for i in 0..2 {
                for j in 0..4 {
                    av1_hd_s32x4(buf, 16 + i * 8 + j, 23 + i * 8 - j, i != 0, lim);
                }
            }
        }
        if n == 6 {
            for i in 0..8 {
                av1_bf_s32x4::<WIDE>(buf, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true, lim);
            }
        }
        for i in 0..8 {
            av1_hd_s32x4(buf, i, 15 - i, false, lim);
        }
        if n >= 5 {
            for i in 0..4 {
                av1_bf_s32x4::<WIDE>(buf, 27 - i, 20 + i, 32, true, lim);
            }
        }
        if n == 6 {
            for i in 0..8 {
                av1_hd_s32x4(buf, 32 + i, 47 - i, false, lim);
                av1_hd_s32x4(buf, 48 + i, 63 - i, true, lim);
            }
        }
        if n >= 5 {
            for i in 0..16 {
                av1_hd_s32x4(buf, i, 31 - i, false, lim);
            }
        }
        if n == 6 {
            for i in 0..8 {
                av1_bf_s32x4::<WIDE>(buf, 55 - i, 40 + i, 32, true, lim);
            }
            for i in 0..32 {
                av1_hd_s32x4(buf, i, 63 - i, false, lim);
            }
        }
        out[..len].copy_from_slice(&buf[..len]);
    }

    #[target_feature(enable = "neon")]
    fn av1_iadst_1d_s32x4<const WIDE: bool>(
        buf: &mut [int32x4_t; 64],
        n: usize,
        lim: (int32x4_t, int32x4_t),
    ) {
        match n {
            2 => {
                let (t0, t1, t2, t3) = (buf[0], buf[1], buf[2], buf[3]);
                let b7 = vaddq_s32(vsubq_s32(t0, t2), t3);
                if WIDE {
                    let half = |a0, a1, a2, a3, ab7| {
                        let s0 =
                            vmlal_n_s32(vmlal_n_s32(vmull_n_s32(a0, 1321), a2, 3803), a3, 2482);
                        let s1 =
                            vmlsl_n_s32(vmlsl_n_s32(vmull_n_s32(a0, 2482), a2, 1321), a3, 3803);
                        let s2 = vmull_n_s32(ab7, 3344);
                        let s3 = vmull_n_s32(a1, 3344);
                        [
                            vaddq_s64(s0, s3),
                            vaddq_s64(s1, s3),
                            s2,
                            vsubq_s64(vaddq_s64(s0, s1), s3),
                        ]
                    };
                    let lo = half(
                        vget_low_s32(t0),
                        vget_low_s32(t1),
                        vget_low_s32(t2),
                        vget_low_s32(t3),
                        vget_low_s32(b7),
                    );
                    let hi = half(
                        vget_high_s32(t0),
                        vget_high_s32(t1),
                        vget_high_s32(t2),
                        vget_high_s32(t3),
                        vget_high_s32(b7),
                    );
                    for i in 0..4 {
                        let v = vrshrn_high_n_s64::<12>(vrshrn_n_s64::<12>(lo[i]), hi[i]);
                        buf[i] = clamp_s32x4(v, lim.0, lim.1);
                    }
                } else {
                    let s0 = vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(t0, 1321), t2, 3803), t3, 2482);
                    let s1 = vmlsq_n_s32(vmlsq_n_s32(vmulq_n_s32(t0, 2482), t2, 1321), t3, 3803);
                    let s2 = vmulq_n_s32(b7, 3344);
                    let s3 = vmulq_n_s32(t1, 3344);
                    let fin = |x| clamp_s32x4(vrshrq_n_s32::<12>(x), lim.0, lim.1);
                    buf[0] = fin(vaddq_s32(s0, s3));
                    buf[1] = fin(vaddq_s32(s1, s3));
                    buf[2] = fin(s2);
                    buf[3] = fin(vsubq_s32(vaddq_s32(s0, s1), s3));
                }
            }
            3 => {
                let mut b = [
                    buf[7], buf[0], buf[5], buf[2], buf[3], buf[4], buf[1], buf[6],
                ];
                for i in 0..4 {
                    av1_bf_s32x4::<WIDE>(&mut b, 2 * i, 2 * i + 1, 60 - 16 * (i as i32), true, lim);
                }
                for i in 0..4 {
                    av1_hd_s32x4(&mut b, i, 4 + i, false, lim);
                }
                for i in 0..2 {
                    av1_bf_s32x4::<WIDE>(&mut b, 4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true, lim);
                }
                for i in 0..2 {
                    for j in 0..2 {
                        av1_hd_s32x4(&mut b, 4 * j + i, 2 + 4 * j + i, false, lim);
                    }
                }
                for i in 0..2 {
                    av1_bf_s32x4::<WIDE>(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true, lim);
                }
                for (i, &idx) in scalar::AV1_IADST8_OUT.iter().enumerate() {
                    let v = b[usize::from(idx)];
                    buf[i] = if (i & 1) != 0 { vnegq_s32(v) } else { v };
                }
            }
            _ => {
                let mut b = [vdupq_n_s32(0); 16];
                for (i, cell) in b.iter_mut().enumerate() {
                    *cell = buf[if (i & 1) != 0 { i - 1 } else { 15 - i }];
                }
                for i in 0..8 {
                    av1_bf_s32x4::<WIDE>(&mut b, 2 * i, 2 * i + 1, 62 - 8 * (i as i32), true, lim);
                }
                for i in 0..8 {
                    av1_hd_s32x4(&mut b, i, 8 + i, false, lim);
                }
                for i in 0..2 {
                    av1_bf_s32x4::<WIDE>(
                        &mut b,
                        8 + 2 * i,
                        9 + 2 * i,
                        56 - 32 * (i as i32),
                        true,
                        lim,
                    );
                    av1_bf_s32x4::<WIDE>(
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
                        av1_hd_s32x4(&mut b, 8 * j + i, 4 + 8 * j + i, false, lim);
                    }
                }
                for i in 0..2 {
                    for j in 0..2 {
                        av1_bf_s32x4::<WIDE>(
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
                        av1_hd_s32x4(&mut b, 4 * j + i, 2 + 4 * j + i, false, lim);
                    }
                }
                for i in 0..4 {
                    av1_bf_s32x4::<WIDE>(&mut b, 2 + 4 * i, 3 + 4 * i, 32, true, lim);
                }
                for (i, &idx) in scalar::AV1_IADST16_OUT.iter().enumerate() {
                    let v = b[usize::from(idx)];
                    buf[i] = if (i & 1) != 0 { vnegq_s32(v) } else { v };
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn av1_inv_1d_s32x4<const WIDE: bool>(
        buf: &mut [int32x4_t; 64],
        kind: Av1Tx1d,
        n: usize,
        nz_len: usize,
        lim: (int32x4_t, int32x4_t),
    ) {
        match kind {
            Av1Tx1d::Dct => {
                if nz_len <= 1 {
                    let v = clamp_s32x4(mul_rshr12_s32x4::<WIDE>(buf[0], 2896), lim.0, lim.1);
                    buf[..1usize << n].fill(v);
                } else {
                    av1_idct_1d_s32x4::<WIDE>(buf, n, lim);
                }
            }
            Av1Tx1d::Adst => av1_iadst_1d_s32x4::<WIDE>(buf, n, lim),
            Av1Tx1d::Idtx => {
                let end = nz_len.min(1usize << n);
                match n {
                    2 => {
                        for v in &mut buf[..end] {
                            *v = mul_rshr12_s32x4::<WIDE>(*v, 5793);
                        }
                    }
                    3 => {
                        for v in &mut buf[..end] {
                            *v = vshlq_n_s32::<1>(*v);
                        }
                    }
                    4 => {
                        for v in &mut buf[..end] {
                            *v = mul_rshr12_s32x4::<WIDE>(*v, 11586);
                        }
                    }
                    _ => {
                        for v in &mut buf[..end] {
                            *v = vshlq_n_s32::<2>(*v);
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    fn av1_inv_tx_rows_s32x4<const WIDE: bool>(
        coeffs: &[i32],
        res: &mut [i32; 2048],
        dims: (usize, usize, usize, usize),
        p: Av1InvTxParams,
        row_lim: (int32x4_t, int32x4_t),
        col_lim: (int32x4_t, int32x4_t),
    ) {
        let (w, tw, nr, nc) = dims;
        let lw = usize::from(p.log2_w);
        let rs = p.row_shift;
        let z = vdupq_n_s32(0);
        let shift_clamp = |v: int32x4_t| -> int32x4_t {
            let s = match rs {
                0 => v,
                1 => vrshrq_n_s32::<1>(v),
                _ => vrshrq_n_s32::<2>(v),
            };
            clamp_s32x4(s, col_lim.0, col_lim.1)
        };
        let mut buf = [z; 64];
        let nc_chunks = nc.div_ceil(4);
        let mut r0 = 0usize;
        while r0 < nr {
            let cnt = (nr - r0).min(4);
            let mut rlen = 0usize;
            for ch in 0..nc_chunks {
                let c0 = ch * 4;
                let mut tile = [z; 4];
                for (k, slot) in tile[..cnt].iter_mut().enumerate() {
                    let src = &coeffs[(r0 + k) * tw + c0..(r0 + k) * tw + c0 + 4];
                    // SAFETY: `src` holds 4 aligned `i32`s (`tw` is a multiple of 4).
                    let v = unsafe { vld1q_s32(src.as_ptr()) };
                    *slot = clamp_s32x4(v, row_lim.0, row_lim.1);
                }
                let tr = transpose_4x4_s32(tile);
                for (d, &tv) in tr.iter().enumerate() {
                    let c = c0 + d;
                    let v = if c < nc { tv } else { z };
                    buf[c] = v;
                    if vmaxvq_u32(vreinterpretq_u32_s32(v)) != 0 {
                        rlen = c + 1;
                    }
                }
            }
            if rlen == 0 {
                res[r0 * w..(r0 + cnt) * w].fill(0);
                r0 += cnt;
                continue;
            }
            buf[nc_chunks * 4..w].fill(z);
            av1_inv_1d_s32x4::<WIDE>(&mut buf, p.row_kind, lw, rlen, row_lim);
            for c0 in (0..w).step_by(4) {
                let out_t = transpose_4x4_s32([
                    shift_clamp(buf[c0]),
                    shift_clamp(buf[c0 + 1]),
                    shift_clamp(buf[c0 + 2]),
                    shift_clamp(buf[c0 + 3]),
                ]);
                for (k, &ov) in out_t[..cnt].iter().enumerate() {
                    let dr = &mut res[(r0 + k) * w + c0..(r0 + k) * w + c0 + 4];
                    // SAFETY: `dr` holds 4 aligned writable `i32`s.
                    unsafe { vst1q_s32(dr.as_mut_ptr(), ov) };
                }
            }
            r0 += cnt;
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn av1_inv_tx_2d_add_u16(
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
        let row_lim = (vdupq_n_s32(row_lo_s), vdupq_n_s32(row_hi_s));
        let col_lim = (vdupq_n_s32(col_lo_s), vdupq_n_s32(col_hi_s));
        let z = vdupq_n_s32(0);
        let max_v = vdupq_n_s32((1i32 << bd) - 1);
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
            av1_inv_tx_rows_s32x4::<true>(coeffs, res, (w, tw, nr, nc), p, row_lim, col_lim);
        } else {
            av1_inv_tx_rows_s32x4::<false>(coeffs, res, (w, tw, nr, nc), p, row_lim, col_lim);
        }

        let mut buf = [z; 64];
        for j0 in (0..w).step_by(4) {
            let mut clen = 0usize;
            let mut col_or = vdupq_n_u32(0);
            for (i, slot) in buf[..nr].iter_mut().enumerate() {
                let sr = &res[i * w + j0..i * w + j0 + 4];
                // SAFETY: `sr` holds 4 aligned `i32`s.
                let v = unsafe { vld1q_s32(sr.as_ptr()) };
                *slot = v;
                let vu = vreinterpretq_u32_s32(v);
                if vmaxvq_u32(vu) != 0 {
                    clen = i + 1;
                    col_or = vorrq_u32(col_or, vu);
                }
            }
            if clen == 0 {
                continue;
            }
            buf[nr..h].fill(z);
            av1_inv_1d_s32x4::<false>(&mut buf, p.col_kind, lh, clen, col_lim);
            let mut zmask = vceqzq_u32(col_or);
            let x0 = if p.flip_lr {
                zmask = vreinterpretq_u32_s32(rev_s32x4(vreinterpretq_s32_u32(zmask)));
                w - j0 - 4
            } else {
                j0
            };
            for (i, &bv) in buf[..h].iter().enumerate() {
                let mut rv = vrshrq_n_s32::<4>(bv);
                if p.flip_lr {
                    rv = rev_s32x4(rv);
                }
                let yy = if p.flip_ud { h - i - 1 } else { i };
                let dr = &mut dst[yy * stride + x0..yy * stride + x0 + 4];
                // SAFETY: `dr` holds 4 aligned `u16`s.
                unsafe {
                    let cur = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(dr.as_ptr())));
                    let upd = clamp_s32x4(vaddq_s32(cur, rv), z, max_v);
                    let out = vbslq_s32(zmask, cur, upd);
                    vst1_u16(dr.as_mut_ptr(), vqmovun_s32(out));
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn av1_cdef_filter_interior_u16(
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
        let pri_thr = vdupq_n_s16(i16::from(p.pri_str));
        let sec_thr = vdupq_n_s16(i16::from(p.sec_str));
        let pri_nadj = vdupq_n_s16(-i16::from(p.pri_adj.min(15)));
        let sec_nadj = vdupq_n_s16(-i16::from(p.sec_adj.min(15)));
        let pt = [i16::from(p.pri_taps[0]), i16::from(p.pri_taps[1])];
        let stp = [i16::from(p.sec_taps[0]), i16::from(p.sec_taps[1])];
        let c8 = vdupq_n_s16(8);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let step_y = if w8 { 1 } else { 2 };
        let mut any_bits = vdupq_n_u16(0);
        let ld = |off: usize| -> uint16x8_t {
            if w8 {
                // SAFETY: `av1_cdef_valid` ensures `[off..off+8]` lies within `src`.
                unsafe { vld1q_u16(sp.add(off)) }
            } else {
                // SAFETY: `av1_cdef_valid` ensures `[off..off+4]` and
                // `[off+stride..off+stride+4]` lie within `src`.
                unsafe { vcombine_u16(vld1_u16(sp.add(off)), vld1_u16(sp.add(off + stride))) }
            }
        };
        for i in (0..h).step_by(step_y) {
            let rb = base + i * stride;
            let c = rb as isize;
            let xu = ld(rb);
            any_bits = vorrq_u16(any_bits, xu);
            let x = vreinterpretq_s16_u16(xu);
            let mut sum = vdupq_n_s16(0);
            let mut mx = x;
            let mut mn = x;
            for k in 0..2 {
                let p0u = ld((c - po[k]) as usize);
                let p1u = ld((c + po[k]) as usize);
                any_bits = vorrq_u16(any_bits, vorrq_u16(p0u, p1u));
                let (p0, p1) = (vreinterpretq_s16_u16(p0u), vreinterpretq_s16_u16(p1u));
                mx = vmaxq_s16(mx, vmaxq_s16(p0, p1));
                mn = vminq_s16(mn, vminq_s16(p0, p1));
                if p.pri_str != 0 {
                    let cp = vaddq_s16(
                        av1_cdef_constrain_x8(vsubq_s16(p0, x), pri_thr, pri_nadj),
                        av1_cdef_constrain_x8(vsubq_s16(p1, x), pri_thr, pri_nadj),
                    );
                    sum = vmlaq_n_s16(sum, cp, pt[k]);
                }
                for o in so[k] {
                    let s0u = ld((c - o) as usize);
                    let s1u = ld((c + o) as usize);
                    any_bits = vorrq_u16(any_bits, vorrq_u16(s0u, s1u));
                    let (s0, s1) = (vreinterpretq_s16_u16(s0u), vreinterpretq_s16_u16(s1u));
                    mx = vmaxq_s16(mx, vmaxq_s16(s0, s1));
                    mn = vminq_s16(mn, vminq_s16(s0, s1));
                    if p.sec_str != 0 {
                        let cs = vaddq_s16(
                            av1_cdef_constrain_x8(vsubq_s16(s0, x), sec_thr, sec_nadj),
                            av1_cdef_constrain_x8(vsubq_s16(s1, x), sec_thr, sec_nadj),
                        );
                        sum = vmlaq_n_s16(sum, cs, stp[k]);
                    }
                }
            }
            let bias = vaddq_s16(c8, vreinterpretq_s16_u16(vcltzq_s16(sum)));
            let delta = vshrq_n_s16::<4>(vaddq_s16(sum, bias));
            let out = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vaddq_s16(x, delta), mn), mx));
            if w8 {
                // SAFETY: `av1_cdef_valid` guarantees `[rb..rb+8]` fits `dst`.
                unsafe { vst1q_u16(dp.add(rb), out) };
            } else {
                // SAFETY: `av1_cdef_valid` guarantees rows `i` and `i + 1` (4 `u16`s) fit `dst`.
                unsafe {
                    vst1_u16(dp.add(rb), vget_low_u16(out));
                    vst1_u16(dp.add(rb + stride), vget_high_u16(out));
                }
            }
        }
        if vmaxvq_u16(any_bits) >= 0x4000 {
            scalar::av1_cdef_filter_interior_u16(src, dst, stride, base, p);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn av1_lpf_core_s32x4(t: &mut [int32x4_t; 14], p: Av1LpfParams, bit_depth: u8) -> bool {
        let bd_shift = u32::from(bit_depth - 8);
        let fl = p.filter_len;
        let limit = vdupq_n_s32(i32::from(p.limit) << bd_shift);
        let blimit = vdupq_n_s32(i32::from(p.blimit) << bd_shift);
        let (p3, p2, p1, p0, q0, q1, q2, q3) = (t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10]);
        let dp10 = vabdq_s32(p1, p0);
        let dq10 = vabdq_s32(q1, q0);
        let mut max_d = vmaxq_s32(dp10, dq10);
        if fl >= 6 {
            max_d = vmaxq_s32(max_d, vmaxq_s32(vabdq_s32(p2, p1), vabdq_s32(q2, q1)));
        }
        if fl >= 8 {
            max_d = vmaxq_s32(max_d, vmaxq_s32(vabdq_s32(p3, p2), vabdq_s32(q3, q2)));
        }
        let bval = vaddq_s32(
            vshlq_n_s32::<1>(vabdq_s32(p0, q0)),
            vshrq_n_s32::<1>(vabdq_s32(p1, q1)),
        );
        let mask = vandq_u32(vcleq_s32(max_d, limit), vcleq_s32(bval, blimit));
        if vmaxvq_u32(mask) == 0 {
            return false;
        }

        let thresh = vdupq_n_s32(i32::from(p.thresh) << bd_shift);
        let hev = vcgtq_s32(vmaxq_s32(dp10, dq10), thresh);
        let mid = vdupq_n_s32(0x80i32 << bd_shift);
        let lo = vdupq_n_s32(-(1i32 << (bit_depth - 1)));
        let hi = vdupq_n_s32((1i32 << (bit_depth - 1)) - 1);
        let ps1 = vsubq_s32(p1, mid);
        let ps0 = vsubq_s32(p0, mid);
        let qs0 = vsubq_s32(q0, mid);
        let qs1 = vsubq_s32(q1, mid);
        let f0 = vbslq_s32(
            hev,
            clamp_s32x4(vsubq_s32(ps1, qs1), lo, hi),
            vdupq_n_s32(0),
        );
        let f = clamp_s32x4(vmlaq_n_s32(f0, vsubq_s32(qs0, ps0), 3), lo, hi);
        let f1 = vshrq_n_s32::<3>(clamp_s32x4(vaddq_s32(f, vdupq_n_s32(4)), lo, hi));
        let f2 = vshrq_n_s32::<3>(clamp_s32x4(vaddq_s32(f, vdupq_n_s32(3)), lo, hi));
        let nq0 = vaddq_s32(clamp_s32x4(vsubq_s32(qs0, f1), lo, hi), mid);
        let np0 = vaddq_s32(clamp_s32x4(vaddq_s32(ps0, f2), lo, hi), mid);
        let fh = vrshrq_n_s32::<1>(f1);
        let nq1 = vaddq_s32(clamp_s32x4(vsubq_s32(qs1, fh), lo, hi), mid);
        let np1 = vaddq_s32(clamp_s32x4(vaddq_s32(ps1, fh), lo, hi), mid);
        let m_no_hev = vbicq_u32(mask, hev);
        t[5] = vbslq_s32(m_no_hev, np1, p1);
        t[6] = vbslq_s32(mask, np0, p0);
        t[7] = vbslq_s32(mask, nq0, q0);
        t[8] = vbslq_s32(m_no_hev, nq1, q1);
        if fl == 4 {
            return true;
        }

        let flat_thr = vdupq_n_s32(1i32 << bd_shift);
        let mut mf1 = vmaxq_s32(
            vmaxq_s32(dp10, dq10),
            vmaxq_s32(vabdq_s32(p2, p0), vabdq_s32(q2, q0)),
        );
        if fl >= 8 {
            mf1 = vmaxq_s32(mf1, vmaxq_s32(vabdq_s32(p3, p0), vabdq_s32(q3, q0)));
        }
        let flat1 = vandq_u32(mask, vcleq_s32(mf1, flat_thr));
        if vmaxvq_u32(flat1) == 0 {
            return true;
        }
        if fl == 6 {
            let p1_2 = vshlq_n_s32::<1>(p1);
            let p0_2 = vshlq_n_s32::<1>(p0);
            let q0_2 = vshlq_n_s32::<1>(q0);
            let q1_2 = vshlq_n_s32::<1>(q1);
            let o0 = vrshrq_n_s32::<3>(vaddq_s32(vmlaq_n_s32(p1_2, p2, 3), vaddq_s32(p0_2, q0)));
            let o1 = vrshrq_n_s32::<3>(vaddq_s32(
                vaddq_s32(vaddq_s32(p2, p1_2), vaddq_s32(p0_2, q0_2)),
                q1,
            ));
            let o2 = vrshrq_n_s32::<3>(vaddq_s32(
                vaddq_s32(vaddq_s32(p1, p0_2), vaddq_s32(q0_2, q1_2)),
                q2,
            ));
            let o3 = vrshrq_n_s32::<3>(vaddq_s32(vaddq_s32(p0, q0_2), vmlaq_n_s32(q1_2, q2, 3)));
            t[5] = vbslq_s32(flat1, o0, t[5]);
            t[6] = vbslq_s32(flat1, o1, t[6]);
            t[7] = vbslq_s32(flat1, o2, t[7]);
            t[8] = vbslq_s32(flat1, o3, t[8]);
            return true;
        }

        let s0 = vaddq_s32(vaddq_s32(vaddq_s32(p3, p2), vaddq_s32(p1, p0)), q0);
        let o0 = vrshrq_n_s32::<3>(vaddq_s32(vaddq_s32(vshlq_n_s32::<1>(p3), s0), p2));
        let o1 = vrshrq_n_s32::<3>(vaddq_s32(vaddq_s32(p3, s0), vaddq_s32(q1, p1)));
        let o2 = vrshrq_n_s32::<3>(vaddq_s32(vaddq_s32(s0, q1), vaddq_s32(q2, p0)));
        let s1 = vaddq_s32(vsubq_s32(s0, p3), vaddq_s32(vaddq_s32(q1, q2), q3));
        let o3 = vrshrq_n_s32::<3>(vaddq_s32(s1, q0));
        let o4 = vrshrq_n_s32::<3>(vaddq_s32(vsubq_s32(s1, p2), vaddq_s32(q3, q1)));
        let o5 = vrshrq_n_s32::<3>(vaddq_s32(
            vsubq_s32(vsubq_s32(s1, p2), p1),
            vaddq_s32(vshlq_n_s32::<1>(q3), q2),
        ));
        t[4] = vbslq_s32(flat1, o0, t[4]);
        t[5] = vbslq_s32(flat1, o1, t[5]);
        t[6] = vbslq_s32(flat1, o2, t[6]);
        t[7] = vbslq_s32(flat1, o3, t[7]);
        t[8] = vbslq_s32(flat1, o4, t[8]);
        t[9] = vbslq_s32(flat1, o5, t[9]);
        if fl != 16 {
            return true;
        }

        let (p6, p5, p4, q4, q5, q6) = (t[0], t[1], t[2], t[11], t[12], t[13]);
        let mf2 = vmaxq_s32(
            vmaxq_s32(
                vmaxq_s32(vabdq_s32(p6, p0), vabdq_s32(q6, q0)),
                vmaxq_s32(vabdq_s32(p5, p0), vabdq_s32(q5, q0)),
            ),
            vmaxq_s32(vabdq_s32(p4, p0), vabdq_s32(q4, q0)),
        );
        let flat2 = vandq_u32(flat1, vcleq_s32(mf2, flat_thr));
        if vmaxvq_u32(flat2) == 0 {
            return true;
        }
        let pad = [
            p6, p6, p6, p6, p6, p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, q6, q6, q6,
            q6, q6,
        ];
        let mut win = vaddq_s32(vmlaq_n_s32(s0, p6, 6), vaddq_s32(p5, p4));
        for k in 0..12 {
            let center = vaddq_s32(vaddq_s32(pad[k + 5], pad[k + 6]), pad[k + 7]);
            let nv = vrshrq_n_s32::<4>(vaddq_s32(win, center));
            t[1 + k] = vbslq_s32(flat2, nv, t[1 + k]);
            if k < 11 {
                win = vsubq_s32(vaddq_s32(win, pad[k + 13]), pad[k]);
            }
        }
        true
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn av1_lpf_h_edge_u16(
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
        let z = vdupq_n_s32(0);
        let pp = plane.as_mut_ptr();
        let row_off = |b: usize, idx: usize| -> usize {
            if idx < 7 {
                b - (7 - idx) * stride
            } else {
                b + (idx - 7) * stride
            }
        };
        let mut k = 0usize;
        while k + 4 <= count {
            let b = base + k;
            let mut t = [z; 14];
            for (idx, slot) in t[r_lo..r_hi].iter_mut().enumerate() {
                let off = row_off(b, r_lo + idx);
                // SAFETY: `av1_lpf_h_valid` guarantees `[off..off+4]` aligned `u16`s in `plane`.
                *slot = unsafe { vreinterpretq_s32_u32(vmovl_u16(vld1_u16(pp.add(off)))) };
            }
            if av1_lpf_core_s32x4(&mut t, p, bit_depth) {
                for (idx, &tv) in t[w_lo..w_hi].iter().enumerate() {
                    let off = row_off(b, w_lo + idx);
                    // SAFETY: `av1_lpf_h_valid` guarantees `[off..off+4]` aligned `u16`s in `plane`.
                    unsafe { vst1_u16(pp.add(off), vqmovun_s32(tv)) };
                }
            }
            k += 4;
        }
        for j in k..count {
            scalar::av1_lpf_sample_u16(plane, base + j, stride, p, bit_depth);
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn av1_lpf_v_edge_u16(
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
        let z = vdupq_n_s32(0);
        let pp = plane.as_mut_ptr();
        let ld4x4 = |off0: usize| -> [int32x4_t; 4] {
            let rows = core::array::from_fn(|r| {
                // SAFETY: caller passes `off0` within `av1_lpf_v_valid` bounds for 4 rows x 4 `u16`.
                unsafe { vreinterpretq_s32_u32(vmovl_u16(vld1_u16(pp.add(off0 + r * stride)))) }
            });
            transpose_4x4_s32(rows)
        };
        let st4x4 = |off0: usize, cols: [int32x4_t; 4]| {
            let rows = transpose_4x4_s32(cols);
            for (r, &rv) in rows.iter().enumerate() {
                // SAFETY: caller passes `off0` within `av1_lpf_v_valid` bounds for 4 rows x 4 `u16`.
                unsafe { vst1_u16(pp.add(off0 + r * stride), vqmovun_s32(rv)) };
            }
        };
        let mut k = 0usize;
        while k + 4 <= count {
            let b = base + k * stride;
            let mut t = [z; 14];
            match p.filter_len {
                4 => {
                    t[5..9].copy_from_slice(&ld4x4(b - 2));
                    if av1_lpf_core_s32x4(&mut t, p, bit_depth) {
                        st4x4(b - 2, [t[5], t[6], t[7], t[8]]);
                    }
                }
                6 => {
                    let c0 = ld4x4(b - 3);
                    let c1 = ld4x4(b - 1);
                    t[4..8].copy_from_slice(&c0);
                    t[8..10].copy_from_slice(&c1[2..4]);
                    if av1_lpf_core_s32x4(&mut t, p, bit_depth) {
                        st4x4(b - 2, [t[5], t[6], t[7], t[8]]);
                    }
                }
                8 => {
                    t[3..7].copy_from_slice(&ld4x4(b - 4));
                    t[7..11].copy_from_slice(&ld4x4(b));
                    if av1_lpf_core_s32x4(&mut t, p, bit_depth) {
                        st4x4(b - 4, [t[3], t[4], t[5], t[6]]);
                        st4x4(b, [t[7], t[8], t[9], t[10]]);
                    }
                }
                _ => {
                    t[0..4].copy_from_slice(&ld4x4(b - 7));
                    t[4..8].copy_from_slice(&ld4x4(b - 3));
                    t[8..12].copy_from_slice(&ld4x4(b + 1));
                    let tail = ld4x4(b + 3);
                    t[12..14].copy_from_slice(&tail[2..4]);
                    if av1_lpf_core_s32x4(&mut t, p, bit_depth) {
                        st4x4(b - 6, [t[1], t[2], t[3], t[4]]);
                        st4x4(b - 2, [t[5], t[6], t[7], t[8]]);
                        st4x4(b + 2, [t[9], t[10], t[11], t[12]]);
                    }
                }
            }
            k += 4;
        }
        for j in k..count {
            scalar::av1_lpf_sample_u16(plane, base + j * stride, 1, p, bit_depth);
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn av1_wiener_chunk_u16(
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
        let lo = vdupq_n_s32(-offset);
        let hi = vdupq_n_s32(((1i32 << (bd + 8 - r0)) - 1) - offset);
        let z = vdupq_n_s32(0);
        let max_v = vdupq_n_s32((1i32 << bd) - 1);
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
        let nsh0 = vdupq_n_s32(-(r0 as i32));
        let nsh1 = vdupq_n_s32(-(r1 as i32));

        let mut inter = [[0i32; 32]; 38];
        for (r, irow) in inter[..h + 6].iter_mut().enumerate() {
            let pr = pad[r].as_ptr();
            let ip = irow.as_mut_ptr();
            for c in (0..w).step_by(4) {
                // SAFETY: `w <= 32` implies `c <= 28`, so `c + 6 + 4 <= 38 == pad[r].len()`
                // and `c + 4 <= 32 == irow.len()`.
                unsafe {
                    let ld = |d: usize| vreinterpretq_s32_u32(vmovl_u16(vld1_u16(pr.add(c + d))));
                    let mut acc = vmulq_n_s32(ld(3), h3);
                    acc = vmlaq_n_s32(acc, vaddq_s32(ld(0), ld(6)), h0);
                    acc = vmlaq_n_s32(acc, vaddq_s32(ld(1), ld(5)), h1);
                    acc = vmlaq_n_s32(acc, vaddq_s32(ld(2), ld(4)), h2);
                    vst1q_s32(ip.add(c), clamp_s32x4(vrshlq_s32(acc, nsh0), lo, hi));
                }
            }
        }
        for r in 0..h {
            let out = &mut dst[r * stride..r * stride + w];
            for c in (0..w).step_by(4) {
                // SAFETY: `r + 6 < h + 6 <= 38` and `c + 4 <= 32`.
                let packed = unsafe {
                    let ld = |d: usize| vld1q_s32(inter[r + d].as_ptr().add(c));
                    let mut acc = vmulq_n_s32(ld(3), v3);
                    acc = vmlaq_n_s32(acc, vaddq_s32(ld(0), ld(6)), v0);
                    acc = vmlaq_n_s32(acc, vaddq_s32(ld(1), ld(5)), v1);
                    acc = vmlaq_n_s32(acc, vaddq_s32(ld(2), ld(4)), v2);
                    vqmovun_s32(clamp_s32x4(vrshlq_s32(acc, nsh1), z, max_v))
                };
                if c + 4 <= w {
                    // SAFETY: `c + 4 <= w == out.len()` aligned `u16`s.
                    unsafe { vst1_u16(out.as_mut_ptr().add(c), packed) };
                } else {
                    let tmp = store_u16x4_arr(packed);
                    out[c..w].copy_from_slice(&tmp[..w - c]);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn av1_yuv_to_u16x4(v: float32x4_t, max_f: f32) -> uint16x4_t {
        let z = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        // `vcgtq_f32(NaN, 0.0)` is false, mapping `NaN -> 0.0` like `NaN as u16 == 0`.
        let c0 = vbslq_f32(vcgtq_f32(v, z), v, z);
        let c1 = vbslq_f32(vcltq_f32(c0, one), c0, one);
        let s = vmulq_n_f32(c1, max_f);
        vqmovn_u32(vcvtaq_u32_f32(s))
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn av1_yuv16_to_rgb_row(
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
        let y_off = vdupq_n_f32(p.y_off);
        let c_mid = vdupq_n_f32(p.c_mid);
        let max_f = f32::from(max_val);
        let eval4 = |y4: uint16x4_t, u4: uint16x4_t, v4: uint16x4_t| {
            let yn = vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(y4)), y_off), p.y_scale);
            let cb = vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(u4)), c_mid), p.c_scale);
            let cr = vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(v4)), c_mid), p.c_scale);
            let r = vaddq_f32(yn, vmulq_n_f32(cr, p.k_rcr));
            let g = vsubq_f32(
                vsubq_f32(yn, vmulq_n_f32(cb, p.k_gcb)),
                vmulq_n_f32(cr, p.k_gcr),
            );
            let b = vaddq_f32(yn, vmulq_n_f32(cb, p.k_bcb));
            (
                av1_yuv_to_u16x4(r, max_f),
                av1_yuv_to_u16x4(g, max_f),
                av1_yuv_to_u16x4(b, max_f),
            )
        };
        let (yc, yr) = y[..n].as_chunks::<8>();
        let (oc, or) = out[..n].as_chunks_mut::<8>();
        for (ci, (y8, dst8)) in yc.iter().zip(oc.iter_mut()).enumerate() {
            // SAFETY: `y8` holds 8 aligned `u16`s; chroma reads 4 (`sx1`) or 8 `u16`s `<= uv_len`.
            let (y16, u16v, v16) = unsafe {
                let yv = vld1q_u16(y8.as_ptr());
                if sx1 {
                    let ui = ci * 4;
                    let u4 = vld1_u16(u.as_ptr().add(ui));
                    let v4 = vld1_u16(v.as_ptr().add(ui));
                    (
                        yv,
                        vcombine_u16(vzip1_u16(u4, u4), vzip2_u16(u4, u4)),
                        vcombine_u16(vzip1_u16(v4, v4), vzip2_u16(v4, v4)),
                    )
                } else {
                    let ui = ci * 8;
                    (
                        yv,
                        vld1q_u16(u.as_ptr().add(ui)),
                        vld1q_u16(v.as_ptr().add(ui)),
                    )
                }
            };
            let (rl, gl, bl) = eval4(vget_low_u16(y16), vget_low_u16(u16v), vget_low_u16(v16));
            let (rh, gh, bh) = eval4(vget_high_u16(y16), vget_high_u16(u16v), vget_high_u16(v16));
            let rgb = uint16x8x3_t(
                vcombine_u16(rl, rh),
                vcombine_u16(gl, gh),
                vcombine_u16(bl, bh),
            );
            // SAFETY: `dst8` is 8 x `[u16; 3]` = 24 contiguous aligned writable `u16`s.
            unsafe { vst3q_u16(dst8.as_mut_ptr().cast::<u16>(), rgb) };
        }
        if !yr.is_empty() {
            let done = yc.len() * 8;
            let ui = if sx1 { done >> 1 } else { done };
            scalar::av1_yuv16_to_rgb_row(yr, &u[ui..], &v[ui..], or, sx1, p, max_val);
        }
    }
}

pub(crate) mod av1_enc_seq_kernels {
    use core::arch::aarch64::*;

    use crate::scalar::{
        self, av1_adst_out_idx, av1_adst8_fwd_stages, av1_adst8_inv_stages, av1_adst16_fwd_stages,
        av1_adst16_inv_stages, av1_brev, av1_cos128, av1_dct_fwd_stages, av1_dct_inv_stages,
        av1_enc_tx_valid, av1_quant_valid, av1_recip_div_u32, av1_rect_fits, av1_sin128,
        av1_yuv420_pair_width,
    };
    use crate::{Av1QuantParams, Av1RgbToYuvParams, Av1Tx1d};

    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose_4x4_s32(r: [int32x4_t; 4]) -> [int32x4_t; 4] {
        let t0 = vreinterpretq_s64_s32(vtrn1q_s32(r[0], r[1]));
        let t1 = vreinterpretq_s64_s32(vtrn2q_s32(r[0], r[1]));
        let t2 = vreinterpretq_s64_s32(vtrn1q_s32(r[2], r[3]));
        let t3 = vreinterpretq_s64_s32(vtrn2q_s32(r[2], r[3]));
        [
            vreinterpretq_s32_s64(vtrn1q_s64(t0, t2)),
            vreinterpretq_s32_s64(vtrn1q_s64(t1, t3)),
            vreinterpretq_s32_s64(vtrn2q_s64(t0, t2)),
            vreinterpretq_s32_s64(vtrn2q_s64(t1, t3)),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn round2_12(v: int32x4_t) -> int32x4_t {
        vrshrq_n_s32::<12>(v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn round2_s32(v: int32x4_t, shift: u32) -> int32x4_t {
        match shift {
            0 => v,
            1 => vrshrq_n_s32::<1>(v),
            2 => vrshrq_n_s32::<2>(v),
            _ => vrshrq_n_s32::<4>(v),
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn oor_s32(v: int32x4_t, lo: int32x4_t, hi: int32x4_t) -> uint32x4_t {
        vorrq_u32(vcltq_s32(v, lo), vcgtq_s32(v, hi))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn clamp_s32(v: int32x4_t, lo: int32x4_t, hi: int32x4_t) -> int32x4_t {
        vminq_s32(vmaxq_s32(v, lo), hi)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn rot_fwd(t: &mut [int32x4_t], a: usize, b: usize, angle: i32, flip: bool) {
        let (ta, tb) = if flip { (t[b], t[a]) } else { (t[a], t[b]) };
        let c = i32::from(av1_cos128(-angle));
        let sn = i32::from(av1_sin128(-angle));
        t[a] = round2_12(vsubq_s32(vmulq_n_s32(ta, c), vmulq_n_s32(tb, sn)));
        t[b] = round2_12(vaddq_s32(vmulq_n_s32(ta, sn), vmulq_n_s32(tb, c)));
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn had_fwd(t: &mut [int32x4_t], a: usize, b: usize, flip: bool) {
        let (ia, ib) = if flip { (b, a) } else { (a, b) };
        let (x, y) = (t[ia], t[ib]);
        t[ia] = vaddq_s32(x, y);
        t[ib] = vsubq_s32(x, y);
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn rot_inv(
        t: &mut [int32x4_t],
        a: usize,
        b: usize,
        angle: i32,
        flip: bool,
        (lo, hi): (int32x4_t, int32x4_t),
        ovf: &mut uint32x4_t,
    ) {
        let (ta, tb) = (t[a], t[b]);
        let c = i32::from(av1_cos128(angle));
        let sn = i32::from(av1_sin128(angle));
        let x = round2_12(vsubq_s32(vmulq_n_s32(ta, c), vmulq_n_s32(tb, sn)));
        let y = round2_12(vaddq_s32(vmulq_n_s32(ta, sn), vmulq_n_s32(tb, c)));
        *ovf = vorrq_u32(*ovf, vorrq_u32(oor_s32(x, lo, hi), oor_s32(y, lo, hi)));
        let xc = clamp_s32(x, lo, hi);
        let yc = clamp_s32(y, lo, hi);
        if flip {
            t[a] = yc;
            t[b] = xc;
        } else {
            t[a] = xc;
            t[b] = yc;
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn had_inv(
        t: &mut [int32x4_t],
        a: usize,
        b: usize,
        flip: bool,
        (lo, hi): (int32x4_t, int32x4_t),
    ) {
        let (ia, ib) = if flip { (b, a) } else { (a, b) };
        let (x, y) = (t[ia], t[ib]);
        t[ia] = clamp_s32(vaddq_s32(x, y), lo, hi);
        t[ib] = clamp_s32(vsubq_s32(x, y), lo, hi);
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn idtx_1d<const LN: usize, const N: usize>(t: &mut [int32x4_t; N]) {
        match LN {
            2 => {
                for v in t.iter_mut() {
                    *v = round2_12(vmulq_n_s32(*v, 5793));
                }
            }
            3 => {
                for v in t.iter_mut() {
                    *v = vshlq_n_s32::<1>(*v);
                }
            }
            4 => {
                for v in t.iter_mut() {
                    *v = round2_12(vmulq_n_s32(*v, 11_586));
                }
            }
            _ => {
                for v in t.iter_mut() {
                    *v = vshlq_n_s32::<2>(*v);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn fwd_1d<const LN: usize, const N: usize>(t: &mut [int32x4_t; N], kind: Av1Tx1d) {
        match kind {
            Av1Tx1d::Dct => {
                av1_dct_fwd_stages!(LN, |a, b, ang, fl| rot_fwd(t, a, b, ang, fl), |a, b, fl| {
                    had_fwd(t, a, b, fl)
                });
                let cp = *t;
                for (i, slot) in t.iter_mut().enumerate() {
                    *slot = cp[av1_brev(LN, i)];
                }
            }
            Av1Tx1d::Adst => {
                if LN == 2 {
                    let (x0, x1, x2, x3) = (t[0], t[1], t[2], t[3]);
                    let s0 = vaddq_s32(x0, x3);
                    let s1 = vaddq_s32(x1, x3);
                    let s3 = vsubq_s32(vaddq_s32(x0, x1), x3);
                    let c3x2 = vmulq_n_s32(x2, 3344);
                    t[0] = round2_12(vaddq_s32(
                        vaddq_s32(vmulq_n_s32(s0, 1321), vmulq_n_s32(s1, 2482)),
                        c3x2,
                    ));
                    t[1] = round2_12(vmulq_n_s32(s3, 3344));
                    t[2] = round2_12(vsubq_s32(
                        vsubq_s32(vmulq_n_s32(s0, 3803), vmulq_n_s32(s1, 1321)),
                        c3x2,
                    ));
                    t[3] = round2_12(vaddq_s32(
                        vsubq_s32(vmulq_n_s32(s0, 2482), vmulq_n_s32(s1, 3803)),
                        c3x2,
                    ));
                    return;
                }
                let mut cp = [vdupq_n_s32(0); N];
                for (i, &v) in t.iter().enumerate() {
                    cp[av1_adst_out_idx(LN, i)] = if (i & 1) != 0 { vnegq_s32(v) } else { v };
                }
                if LN == 3 {
                    av1_adst8_fwd_stages!(
                        |a, b, ang, fl| rot_fwd(&mut cp, a, b, ang, fl),
                        |a, b, fl| had_fwd(&mut cp, a, b, fl)
                    );
                } else {
                    av1_adst16_fwd_stages!(
                        |a, b, ang, fl| rot_fwd(&mut cp, a, b, ang, fl),
                        |a, b, fl| had_fwd(&mut cp, a, b, fl)
                    );
                }
                for (i, &v) in cp.iter().enumerate() {
                    let idx = if (i & 1) != 0 { i - 1 } else { N - i - 1 };
                    t[idx] = v;
                }
            }
            Av1Tx1d::Idtx => idtx_1d::<LN, N>(t),
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn inv_1d<const LN: usize, const N: usize>(
        t: &mut [int32x4_t; N],
        kind: Av1Tx1d,
        range_bits: u32,
        ovf: &mut uint32x4_t,
    ) {
        let lo = vdupq_n_s32(-(1i32 << (range_bits - 1)));
        let hi = vdupq_n_s32((1i32 << (range_bits - 1)) - 1);
        match kind {
            Av1Tx1d::Dct => {
                let cp = *t;
                for (i, slot) in t.iter_mut().enumerate() {
                    *slot = cp[av1_brev(LN, i)];
                }
                av1_dct_inv_stages!(
                    LN,
                    |a, b, ang, fl| rot_inv(t, a, b, ang, fl, (lo, hi), ovf),
                    |a, b, fl| had_inv(t, a, b, fl, (lo, hi))
                );
            }
            Av1Tx1d::Adst => {
                if LN == 2 {
                    let (t0, t1, t2, t3) = (t[0], t[1], t[2], t[3]);
                    let s0a = vmulq_n_s32(t0, 1321);
                    let s1a = vmulq_n_s32(t0, 2482);
                    let s3 = vmulq_n_s32(t1, 3344);
                    let s3a = vmulq_n_s32(t2, 3803);
                    let s4 = vmulq_n_s32(t2, 1321);
                    let s5 = vmulq_n_s32(t3, 2482);
                    let s6 = vmulq_n_s32(t3, 3803);
                    let a7 = vsubq_s32(t0, t2);
                    let b7 = vaddq_s32(a7, t3);
                    let s0b = vaddq_s32(s0a, s3a);
                    let s1b = vsubq_s32(s1a, s4);
                    let s2 = vmulq_n_s32(b7, 3344);
                    let s0 = vaddq_s32(s0b, s5);
                    let s1 = vsubq_s32(s1b, s6);
                    let x0 = vaddq_s32(s0, s3);
                    let x1 = vaddq_s32(s1, s3);
                    let x2 = s2;
                    let x3a = vaddq_s32(s0, s1);
                    let lo1 = vdupq_n_s32(-(1i32 << range_bits));
                    let hi1 = vdupq_n_s32((1i32 << range_bits) - 1);
                    let lo12 = vdupq_n_s32(-(1i32 << (range_bits + 11)));
                    let hi12 = vdupq_n_s32((1i32 << (range_bits + 11)) - 1);
                    let x3 = vsubq_s32(clamp_s32(x3a, lo12, hi12), s3);
                    let mut mn = s0a;
                    let mut mx = s0a;
                    for v in [
                        s1a, s3, s3a, s4, s5, s6, s0b, s1b, s2, s0, s1, x0, x1, x3a, x3,
                    ] {
                        mn = vminq_s32(mn, v);
                        mx = vmaxq_s32(mx, v);
                    }
                    let o = vorrq_u32(
                        vorrq_u32(oor_s32(a7, lo1, hi1), oor_s32(b7, lo, hi)),
                        vorrq_u32(vcltq_s32(mn, lo12), vcgtq_s32(mx, hi12)),
                    );
                    *ovf = vorrq_u32(*ovf, o);
                    t[0] = round2_12(x0);
                    t[1] = round2_12(x1);
                    t[2] = round2_12(x2);
                    t[3] = round2_12(x3);
                    return;
                }
                let cp = *t;
                for (i, slot) in t.iter_mut().enumerate() {
                    let idx = if (i & 1) != 0 { i - 1 } else { N - i - 1 };
                    *slot = cp[idx];
                }
                if LN == 3 {
                    av1_adst8_inv_stages!(
                        |a, b, ang, fl| rot_inv(t, a, b, ang, fl, (lo, hi), ovf),
                        |a, b, fl| had_inv(t, a, b, fl, (lo, hi))
                    );
                } else {
                    av1_adst16_inv_stages!(
                        |a, b, ang, fl| rot_inv(t, a, b, ang, fl, (lo, hi), ovf),
                        |a, b, fl| had_inv(t, a, b, fl, (lo, hi))
                    );
                }
                let cp2 = *t;
                for (i, slot) in t.iter_mut().enumerate() {
                    let v = cp2[av1_adst_out_idx(LN, i)];
                    *slot = if (i & 1) != 0 { vnegq_s32(v) } else { v };
                }
            }
            Av1Tx1d::Idtx => idtx_1d::<LN, N>(t),
        }
    }

    #[target_feature(enable = "neon")]
    fn fwd_tx_n<const LN: usize, const N: usize>(
        res: &[i32],
        coeff: &mut [i32],
        col_kind: Av1Tx1d,
        row_kind: Av1Tx1d,
        shifts: (u32, u32),
        (dq_lim, in_lim): (i32, i32),
    ) -> bool {
        let z = vdupq_n_s32(0);
        let in_lo = vdupq_n_s32(-in_lim);
        let in_hi = vdupq_n_s32(in_lim);
        let rp = res.as_ptr();
        let cp = coeff.as_mut_ptr();
        let mut c0 = 0usize;
        while c0 < N {
            let mut t = [z; N];
            let mut oob = vdupq_n_u32(0);
            for (r, slot) in t.iter_mut().enumerate() {
                // SAFETY: caller validated `res.len() >= N * N`; `r < N`, `c0 + 4 <= N`, aligned `i32`.
                let v = unsafe { vld1q_s32(rp.add(r * N + c0)) };
                oob = vorrq_u32(oob, oor_s32(v, in_lo, in_hi));
                *slot = vshlq_n_s32::<2>(v);
            }
            if vmaxvq_u32(oob) != 0 {
                return false;
            }
            fwd_1d::<LN, N>(&mut t, col_kind);
            for (r, &v) in t.iter().enumerate() {
                // SAFETY: caller validated `coeff.len() >= N * N`; `r < N`, `c0 + 4 <= N`.
                unsafe { vst1q_s32(cp.add(r * N + c0), round2_s32(v, shifts.0)) };
            }
            c0 += 4;
        }
        let dq_lo = vdupq_n_s32(-dq_lim);
        let dq_hi = vdupq_n_s32(dq_lim - 1);
        let mut r0 = 0usize;
        while r0 < N {
            let mut t = [z; N];
            let mut k = 0usize;
            while k < N {
                let mut blk = [z; 4];
                for (i, slot) in blk.iter_mut().enumerate() {
                    // SAFETY: `r0 + i < N`, `k + 4 <= N` within `coeff[..N * N]`.
                    *slot = unsafe { vld1q_s32(cp.add((r0 + i) * N + k)) };
                }
                t[k..k + 4].copy_from_slice(&transpose_4x4_s32(blk));
                k += 4;
            }
            fwd_1d::<LN, N>(&mut t, row_kind);
            let mut k = 0usize;
            while k < N {
                let mut blk = [z; 4];
                for (i, slot) in blk.iter_mut().enumerate() {
                    *slot = clamp_s32(round2_s32(t[k + i], shifts.1), dq_lo, dq_hi);
                }
                let tr = transpose_4x4_s32(blk);
                for (i, &v) in tr.iter().enumerate() {
                    // SAFETY: `r0 + i < N`, `k + 4 <= N` within `coeff[..N * N]`.
                    unsafe { vst1q_s32(cp.add((r0 + i) * N + k), v) };
                }
                k += 4;
            }
            r0 += 4;
        }
        true
    }

    #[target_feature(enable = "neon")]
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
            2 => fwd_tx_n::<2, 4>(res, coeff, col_kind, row_kind, (0, 0), (dq_lim, 1023)),
            3 => fwd_tx_n::<3, 8>(res, coeff, col_kind, row_kind, (1, 0), (dq_lim, 1023)),
            4 => fwd_tx_n::<4, 16>(res, coeff, col_kind, row_kind, (2, 0), (dq_lim, 1023)),
            _ => fwd_tx_n::<5, 32>(res, coeff, col_kind, row_kind, (2, 2), (dq_lim, 1000)),
        };
        if !ok {
            scalar::av1_fwd_tx_2d(res, coeff, log2_n, col_kind, row_kind, bit_depth);
        }
    }

    #[target_feature(enable = "neon")]
    fn inv_tx_n<const LN: usize, const N: usize>(
        dequant: &[i32],
        res_out: &mut [i32],
        col_kind: Av1Tx1d,
        row_kind: Av1Tx1d,
        row_shift: u32,
        row_r: u32,
    ) -> bool {
        let z = vdupq_n_s32(0);
        let rlo = vdupq_n_s32(-(1i32 << (row_r - 1)));
        let rhi = vdupq_n_s32((1i32 << (row_r - 1)) - 1);
        let clo = vdupq_n_s32(-32_768);
        let chi = vdupq_n_s32(32_767);
        let dp = dequant.as_ptr();
        let op = res_out.as_mut_ptr();
        let mut r0 = 0usize;
        while r0 < N {
            let mut t = [z; N];
            let mut any = vdupq_n_u32(0);
            let mut ovf = vdupq_n_u32(0);
            let mut k = 0usize;
            while k < N {
                let mut blk = [z; 4];
                for (i, slot) in blk.iter_mut().enumerate() {
                    // SAFETY: caller validated `dequant.len() >= N * N`; `r0 + i < N`, `k + 4 <= N`.
                    let v = unsafe { vld1q_s32(dp.add((r0 + i) * N + k)) };
                    any = vorrq_u32(any, vreinterpretq_u32_s32(v));
                    ovf = vorrq_u32(ovf, oor_s32(v, rlo, rhi));
                    *slot = clamp_s32(v, rlo, rhi);
                }
                t[k..k + 4].copy_from_slice(&transpose_4x4_s32(blk));
                k += 4;
            }
            if vmaxvq_u32(any) == 0 {
                // SAFETY: `r0 + 4 <= N`, so `4 * N` `i32`s from `op.add(r0 * N)` lie in `res_out`.
                unsafe { core::ptr::write_bytes(op.add(r0 * N), 0, 4 * N) };
                r0 += 4;
                continue;
            }
            inv_1d::<LN, N>(&mut t, row_kind, row_r, &mut ovf);
            if vmaxvq_u32(ovf) != 0 {
                return false;
            }
            let mut k = 0usize;
            while k < N {
                let mut blk = [z; 4];
                for (i, slot) in blk.iter_mut().enumerate() {
                    *slot = clamp_s32(round2_s32(t[k + i], row_shift), clo, chi);
                }
                let tr = transpose_4x4_s32(blk);
                for (i, &v) in tr.iter().enumerate() {
                    // SAFETY: caller validated `res_out.len() >= N * N`; `r0 + i < N`, `k + 4 <= N`.
                    unsafe { vst1q_s32(op.add((r0 + i) * N + k), v) };
                }
                k += 4;
            }
            r0 += 4;
        }
        let mut c0 = 0usize;
        while c0 < N {
            let mut t = [z; N];
            let mut any = vdupq_n_u32(0);
            for (r, slot) in t.iter_mut().enumerate() {
                // SAFETY: `r < N`, `c0 + 4 <= N` within `res_out[..N * N]`.
                let v = unsafe { vld1q_s32(op.add(r * N + c0)) };
                any = vorrq_u32(any, vreinterpretq_u32_s32(v));
                *slot = v;
            }
            if vmaxvq_u32(any) == 0 {
                c0 += 4;
                continue;
            }
            let mut ovf = vdupq_n_u32(0);
            inv_1d::<LN, N>(&mut t, col_kind, 16, &mut ovf);
            if vmaxvq_u32(ovf) != 0 {
                return false;
            }
            for (r, &v) in t.iter().enumerate() {
                // SAFETY: `r < N`, `c0 + 4 <= N` within `res_out[..N * N]`.
                unsafe { vst1q_s32(op.add(r * N + c0), vrshrq_n_s32::<4>(v)) };
            }
            c0 += 4;
        }
        true
    }

    #[target_feature(enable = "neon")]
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
            2 => inv_tx_n::<2, 4>(dequant, res_out, col_kind, row_kind, 0, row_r),
            3 => inv_tx_n::<3, 8>(dequant, res_out, col_kind, row_kind, 1, row_r),
            4 => inv_tx_n::<4, 16>(dequant, res_out, col_kind, row_kind, 2, row_r),
            _ => inv_tx_n::<5, 32>(dequant, res_out, col_kind, row_kind, 2, row_r),
        };
        if ok {
            true
        } else {
            scalar::av1_inv_tx_2d_checked(dequant, res_out, log2_n, col_kind, row_kind, bit_depth)
        }
    }

    #[target_feature(enable = "neon")]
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
        if count < 4 || p.ac_q > 65_535 || p.dc_q > 65_535 {
            return scalar::av1_quantize_block(coeff, quant, iscan, p);
        }
        let denom = p.dq_denom;
        let dq_hi = (1i32 << (7 + u32::from(p.bit_depth))) - 1;
        let max_prod = (dq_hi * denom).min(0x00FF_FFFF);
        let max_q_dc = (max_prod / p.dc_q).min(0x000F_FFFF);
        let max_q_ac = (max_prod / p.ac_q).min(0x000F_FFFF);
        let dc_bias = (p.dc_q * p.round_num_dc) >> 3;
        let ac_bias = (p.ac_q * p.round_num_ac) >> 3;

        let z = vdupq_n_s32(0);
        let zu = vdupq_n_u32(0);
        let one = vdupq_n_u32(1);
        let lim_lo = vdupq_n_s32(-(1 << 28));
        let lim_hi = vdupq_n_s32(1 << 28);
        let v_bias = vdupq_n_s32(ac_bias);
        let v_q = vdupq_n_s32(p.ac_q);
        let v_max_q = vdupq_n_u32(max_q_ac as u32);
        let ac_u = p.ac_q as u32;
        let recip = av1_recip_div_u32(ac_u);
        let (v_mul, v_neg_sh) = match recip {
            Some((mul, k)) => (vdup_n_u32(mul), vdupq_n_s32(-(k as i32))),
            None => (vdup_n_u32(0), vdupq_n_s32(-(ac_u.trailing_zeros() as i32))),
        };
        let is_pow2 = recip.is_none();
        let mut max_eob = zu;
        let mut i = 0usize;
        while i + 4 <= count {
            // SAFETY: `i + 4 <= count <= coeff.len()`, aligned `i32`.
            let c = unsafe { vld1q_s32(coeff.as_ptr().add(i)) };
            if vmaxvq_u32(oor_s32(c, lim_lo, lim_hi)) != 0 {
                return scalar::av1_quantize_block(coeff, quant, iscan, p);
            }
            let a = vabsq_s32(c);
            let ad = if denom == 2 { vshlq_n_s32::<1>(a) } else { a };
            let num = vaddq_s32(ad, v_bias);
            if vmaxvq_u32(vcgeq_s32(num, v_q)) == 0 {
                // SAFETY: `i + 4 <= count <= quant.len()`.
                unsafe { vst1q_s32(quant.as_mut_ptr().add(i), z) };
                i += 4;
                continue;
            }
            let nu = vreinterpretq_u32_s32(num);
            let q_raw = if is_pow2 {
                vshlq_u32(nu, v_neg_sh)
            } else {
                let lo = vshrn_n_u64::<32>(vmull_u32(vget_low_u32(nu), v_mul));
                let hi = vshrn_n_u64::<32>(vmull_u32(vget_high_u32(nu), v_mul));
                vshlq_u32(vcombine_u32(lo, hi), v_neg_sh)
            };
            let qu = vminq_u32(q_raw, v_max_q);
            let qi = vreinterpretq_s32_u32(qu);
            let qs = vbslq_s32(vcltzq_s32(c), vnegq_s32(qi), qi);
            // SAFETY: `i + 4 <= count <= quant.len()`.
            unsafe { vst1q_s32(quant.as_mut_ptr().add(i), qs) };
            let mut q_nz = vcgtq_u32(qu, zu);
            if i == 0 {
                q_nz = vsetq_lane_u32::<0>(0, q_nz);
            }
            // SAFETY: `i + 4 <= count <= iscan.len()`, aligned `u16`.
            let sc = unsafe { vmovl_u16(vld1_u16(iscan.as_ptr().add(i))) };
            max_eob = vmaxq_u32(max_eob, vandq_u32(vaddq_u32(sc, one), q_nz));
            i += 4;
        }
        let mut eob = vmaxvq_u32(max_eob) as usize;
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

    #[target_feature(enable = "neon")]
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
        let mut acc = vdupq_n_u32(0);
        let mut tail = 0u64;
        for r in 0..n {
            let sr = r * src_stride;
            let pr = r * n;
            let mut c = 0usize;
            while c + 8 <= n {
                // SAFETY: `r < n`, `c + 8 <= n` within validated aligned `src` and `pred`.
                let (s, p) = unsafe { (vld1q_u16(sp.add(sr + c)), vld1q_u16(pp.add(pr + c))) };
                acc = vabal_u16(acc, vget_low_u16(s), vget_low_u16(p));
                acc = vabal_high_u16(acc, s, p);
                c += 8;
            }
            if c + 4 <= n {
                // SAFETY: `r < n`, `c + 4 <= n` within validated aligned `src` and `pred`.
                let (s, p) = unsafe { (vld1_u16(sp.add(sr + c)), vld1_u16(pp.add(pr + c))) };
                acc = vabal_u16(acc, s, p);
                c += 4;
            }
            while c < n {
                tail += u64::from(src[sr + c].abs_diff(pred[pr + c]));
                c += 1;
            }
        }
        vaddlvq_u32(acc) + tail
    }

    #[target_feature(enable = "neon")]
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
            let mut acc = vdupq_n_u32(0);
            let mut bx = 0usize;
            while bx < n {
                let mut d = [vdupq_n_s32(0); 4];
                for (r, slot) in d.iter_mut().enumerate() {
                    // SAFETY: `by + r < n`, `bx + 4 <= n` within validated aligned `src` and `pred`.
                    let (s, p) = unsafe {
                        (
                            vld1_u16(sp.add((by + r) * src_stride + bx)),
                            vld1_u16(pp.add((by + r) * n + bx)),
                        )
                    };
                    *slot = vsubq_s32(
                        vreinterpretq_s32_u32(vmovl_u16(s)),
                        vreinterpretq_s32_u32(vmovl_u16(p)),
                    );
                }
                let s0 = vaddq_s32(d[0], d[1]);
                let s1 = vsubq_s32(d[0], d[1]);
                let s2 = vaddq_s32(d[2], d[3]);
                let s3 = vsubq_s32(d[2], d[3]);
                let c = transpose_4x4_s32([
                    vaddq_s32(s0, s2),
                    vsubq_s32(s0, s2),
                    vaddq_s32(s1, s3),
                    vsubq_s32(s1, s3),
                ]);
                let h0 = vaddq_s32(c[0], c[1]);
                let h1 = vsubq_s32(c[0], c[1]);
                let h2 = vaddq_s32(c[2], c[3]);
                let h3 = vsubq_s32(c[2], c[3]);
                let sum = vaddq_s32(
                    vaddq_s32(vabsq_s32(vaddq_s32(h0, h2)), vabsq_s32(vsubq_s32(h0, h2))),
                    vaddq_s32(vabsq_s32(vaddq_s32(h1, h3)), vabsq_s32(vsubq_s32(h1, h3))),
                );
                acc = vaddq_u32(acc, vreinterpretq_u32_s32(sum));
                bx += 4;
            }
            total += vaddlvq_u32(acc);
            by += 4;
        }
        (total + 1) >> 1
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn av1_sse_i32(a: &[i32], b: &[i32]) -> u64 {
        let n = a.len().min(b.len());
        let (ac, ar) = a[..n].as_chunks::<4>();
        let (bc, br) = b[..n].as_chunks::<4>();
        let mut acc = vdupq_n_u64(0);
        for (x4, y4) in ac.iter().zip(bc.iter()) {
            // SAFETY: `x4` and `y4` are 4 aligned `i32`s.
            let (x, y) = unsafe { (vld1q_s32(x4.as_ptr()), vld1q_s32(y4.as_ptr())) };
            let d = vsubq_u32(
                vreinterpretq_u32_s32(vmaxq_s32(x, y)),
                vreinterpretq_u32_s32(vminq_s32(x, y)),
            );
            acc = vaddq_u64(acc, vmull_u32(vget_low_u32(d), vget_low_u32(d)));
            acc = vaddq_u64(acc, vmull_high_u32(d, d));
        }
        vaddvq_u64(acc).wrapping_add(scalar::av1_sse_i32(ar, br))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn clamp_round_u16x4(v: float32x4_t) -> uint16x4_t {
        let z = vdupq_n_f32(0.0);
        let hi = vdupq_n_f32(255.0);
        let c0 = vbslq_f32(vcgtq_f32(v, z), v, z);
        let c1 = vbslq_f32(vcltq_f32(c0, hi), c0, hi);
        vqmovn_u32(vcvtaq_u32_f32(c1))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn eval_y_f32x4(
        r: float32x4_t,
        g: float32x4_t,
        b: float32x4_t,
        p: &Av1RgbToYuvParams,
    ) -> float32x4_t {
        vaddq_f32(
            vaddq_f32(vmulq_n_f32(r, p.kr), vmulq_n_f32(g, p.kg)),
            vmulq_n_f32(b, p.kb),
        )
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn eval_y_u8x8(r: uint8x8_t, g: uint8x8_t, b: uint8x8_t, p: &Av1RgbToYuvParams) -> uint8x8_t {
        let (r16, g16, b16) = (vmovl_u8(r), vmovl_u8(g), vmovl_u8(b));
        let yl = clamp_round_u16x4(eval_y_f32x4(
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))),
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))),
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))),
            p,
        ));
        let yh = clamp_round_u16x4(eval_y_f32x4(
            vcvtq_f32_u32(vmovl_high_u16(r16)),
            vcvtq_f32_u32(vmovl_high_u16(g16)),
            vcvtq_f32_u32(vmovl_high_u16(b16)),
            p,
        ));
        vqmovn_u16(vcombine_u16(yl, yh))
    }

    #[target_feature(enable = "neon")]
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
        let cbd = vdupq_n_f32(p.cb_denom);
        let crd = vdupq_n_f32(p.cr_denom);
        let mid = vdupq_n_f32(p.c_mid);
        let eval4 = |r4: uint32x4_t, g4: uint32x4_t, b4: uint32x4_t| {
            let (rf, gf, bf) = (vcvtq_f32_u32(r4), vcvtq_f32_u32(g4), vcvtq_f32_u32(b4));
            let yf = eval_y_f32x4(rf, gf, bf, p);
            let cb = vaddq_f32(vdivq_f32(vsubq_f32(bf, yf), cbd), mid);
            let cr = vaddq_f32(vdivq_f32(vsubq_f32(rf, yf), crd), mid);
            (
                clamp_round_u16x4(yf),
                clamp_round_u16x4(cb),
                clamp_round_u16x4(cr),
            )
        };
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `(i + 8) * ch <= src.len()`.
            let (r8, g8, b8) = unsafe {
                let ptr = src.as_ptr().add(i * ch);
                if ch == 3 {
                    let t = vld3_u8(ptr);
                    (t.0, t.1, t.2)
                } else {
                    let t = vld4_u8(ptr);
                    (t.0, t.1, t.2)
                }
            };
            let (r16, g16, b16) = (vmovl_u8(r8), vmovl_u8(g8), vmovl_u8(b8));
            let (yl, ul, vl) = eval4(
                vmovl_u16(vget_low_u16(r16)),
                vmovl_u16(vget_low_u16(g16)),
                vmovl_u16(vget_low_u16(b16)),
            );
            let (yh, uh, vh) = eval4(
                vmovl_high_u16(r16),
                vmovl_high_u16(g16),
                vmovl_high_u16(b16),
            );
            // SAFETY: `i + 8 <= n <= min(y.len(), u.len(), v.len())`.
            unsafe {
                vst1_u8(y.as_mut_ptr().add(i), vqmovn_u16(vcombine_u16(yl, yh)));
                vst1_u8(u.as_mut_ptr().add(i), vqmovn_u16(vcombine_u16(ul, uh)));
                vst1_u8(v.as_mut_ptr().add(i), vqmovn_u16(vcombine_u16(vl, vh)));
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

    #[target_feature(enable = "neon")]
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
        let cbd = vdupq_n_f32(p.cb_denom);
        let crd = vdupq_n_f32(p.cr_denom);
        let mid = vdupq_n_f32(p.c_mid);
        let weight_alpha = ch == 4 && p.weight_alpha;
        let eval_uv4 = |sr: uint16x4_t, sg: uint16x4_t, sb: uint16x4_t| {
            let rf = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(sr)), 0.25);
            let gf = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(sg)), 0.25);
            let bf = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(sb)), 0.25);
            let yf = eval_y_f32x4(rf, gf, bf, p);
            (
                clamp_round_u16x4(vaddq_f32(vdivq_f32(vsubq_f32(bf, yf), cbd), mid)),
                clamp_round_u16x4(vaddq_f32(vdivq_f32(vsubq_f32(rf, yf), crd), mid)),
            )
        };
        let mut x = 0usize;
        while x + 16 <= w {
            let mut has_zero_a = false;
            // SAFETY: `(x + 16) * ch <= min(row0.len(), row1.len())`.
            let (r0, g0, b0, r1, g1, b1) = unsafe {
                let p0 = row0.as_ptr().add(x * ch);
                let p1 = row1.as_ptr().add(x * ch);
                if ch == 3 {
                    let t0 = vld3q_u8(p0);
                    let t1 = vld3q_u8(p1);
                    (t0.0, t0.1, t0.2, t1.0, t1.1, t1.2)
                } else {
                    let t0 = vld4q_u8(p0);
                    let t1 = vld4q_u8(p1);
                    if weight_alpha {
                        has_zero_a = vminvq_u8(vminq_u8(t0.3, t1.3)) == 0;
                    }
                    (t0.0, t0.1, t0.2, t1.0, t1.1, t1.2)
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
            let y0l = eval_y_u8x8(vget_low_u8(r0), vget_low_u8(g0), vget_low_u8(b0), p);
            let y0h = eval_y_u8x8(vget_high_u8(r0), vget_high_u8(g0), vget_high_u8(b0), p);
            let y1l = eval_y_u8x8(vget_low_u8(r1), vget_low_u8(g1), vget_low_u8(b1), p);
            let y1h = eval_y_u8x8(vget_high_u8(r1), vget_high_u8(g1), vget_high_u8(b1), p);
            let sr = vaddq_u16(vpaddlq_u8(r0), vpaddlq_u8(r1));
            let sg = vaddq_u16(vpaddlq_u8(g0), vpaddlq_u8(g1));
            let sb = vaddq_u16(vpaddlq_u8(b0), vpaddlq_u8(b1));
            let (ul, vl) = eval_uv4(vget_low_u16(sr), vget_low_u16(sg), vget_low_u16(sb));
            let (uh, vh) = eval_uv4(vget_high_u16(sr), vget_high_u16(sg), vget_high_u16(sb));
            // SAFETY: `x + 16 <= w` and `cx + 8 <= min(u.len(), v.len())`.
            unsafe {
                vst1q_u8(y0.as_mut_ptr().add(x), vcombine_u8(y0l, y0h));
                vst1q_u8(y1.as_mut_ptr().add(x), vcombine_u8(y1l, y1h));
                vst1_u8(u.as_mut_ptr().add(cx), vqmovn_u16(vcombine_u16(ul, uh)));
                vst1_u8(v.as_mut_ptr().add(cx), vqmovn_u16(vcombine_u16(vl, vh)));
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
    #[target_feature(enable = "neon")]
    fn div255_round_u32x4(x: uint32x4_t) -> uint32x4_t {
        let t = vaddq_u32(x, vdupq_n_u32(127));
        vshrq_n_u32::<8>(vaddq_u32(vaddq_u32(t, vdupq_n_u32(1)), vshrq_n_u32::<8>(t)))
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn rgba_blend_over_u8(dst: &mut [[u8; 4]], src: &[[u8; 4]]) {
        if cfg!(target_endian = "big") {
            return scalar::rgba_blend_over_u8(dst, src);
        }
        let n = dst.len().min(src.len());
        let (dc, dr) = dst[..n].as_chunks_mut::<4>();
        let (sc, sr) = src[..n].as_chunks::<4>();
        let z = vdupq_n_u32(0);
        let one = vdupq_n_u32(1);
        let c255 = vdupq_n_u32(255);
        for (d4, s4) in dc.iter_mut().zip(sc.iter()) {
            // SAFETY: `s4` is 16 contiguous bytes; `vld1q_u8` requires 1-byte alignment.
            let sv = unsafe { vreinterpretq_u32_u8(vld1q_u8(s4.as_ptr().cast::<u8>())) };
            let sa = vshrq_n_u32::<24>(sv);
            if vmaxvq_u32(sa) == 0 {
                continue;
            }
            if vminvq_u32(sa) == 255 {
                // SAFETY: `d4` is 16 contiguous writable bytes.
                unsafe { vst1q_u8(d4.as_mut_ptr().cast::<u8>(), vreinterpretq_u8_u32(sv)) };
                continue;
            }
            // SAFETY: `d4` is 16 contiguous readable bytes.
            let dv = unsafe { vreinterpretq_u32_u8(vld1q_u8(d4.as_ptr().cast::<u8>())) };
            let sa_z = vceqq_u32(sa, z);
            let sa_op = vceqq_u32(sa, c255);
            let da = vshrq_n_u32::<24>(dv);
            let copy_src = vorrq_u32(sa_op, vceqq_u32(da, z));
            if vminvq_u32(vorrq_u32(sa_z, copy_src)) == u32::MAX {
                let out = vbslq_u32(sa_z, dv, sv);
                // SAFETY: `d4` is 16 contiguous writable bytes.
                unsafe { vst1q_u8(d4.as_mut_ptr().cast::<u8>(), vreinterpretq_u8_u32(out)) };
                continue;
            }
            let inv_sa = vsubq_u32(c255, sa);
            let sr_c = vandq_u32(sv, c255);
            let sg_c = vandq_u32(vshrq_n_u32::<8>(sv), c255);
            let sb_c = vandq_u32(vshrq_n_u32::<16>(sv), c255);
            let dr_c = vandq_u32(dv, c255);
            let dg_c = vandq_u32(vshrq_n_u32::<8>(dv), c255);
            let db_c = vandq_u32(vshrq_n_u32::<16>(dv), c255);
            let blended = if vminvq_u32(da) == 255 {
                let or_c =
                    div255_round_u32x4(vaddq_u32(vmulq_u32(sr_c, sa), vmulq_u32(dr_c, inv_sa)));
                let og_c =
                    div255_round_u32x4(vaddq_u32(vmulq_u32(sg_c, sa), vmulq_u32(dg_c, inv_sa)));
                let ob_c =
                    div255_round_u32x4(vaddq_u32(vmulq_u32(sb_c, sa), vmulq_u32(db_c, inv_sa)));
                vorrq_u32(
                    vorrq_u32(or_c, vshlq_n_u32::<8>(og_c)),
                    vorrq_u32(vshlq_n_u32::<16>(ob_c), vshlq_n_u32::<24>(c255)),
                )
            } else {
                let sa_255 = vmulq_u32(sa, c255);
                let da_inv = vmulq_u32(da, inv_sa);
                let out_a_255 = vaddq_u32(sa_255, da_inv);
                let half = vshrq_n_u32::<1>(out_a_255);
                let den_f = vcvtq_f32_u32(vmaxq_u32(out_a_255, one));
                let ch_div = |sc_v: uint32x4_t, dc_v: uint32x4_t| {
                    let num = vaddq_u32(
                        vaddq_u32(vmulq_u32(sc_v, sa_255), vmulq_u32(dc_v, da_inv)),
                        half,
                    );
                    vcvtq_u32_f32(vdivq_f32(vcvtq_f32_u32(num), den_f))
                };
                let packed = vorrq_u32(
                    vorrq_u32(ch_div(sr_c, dr_c), vshlq_n_u32::<8>(ch_div(sg_c, dg_c))),
                    vorrq_u32(
                        vshlq_n_u32::<16>(ch_div(sb_c, db_c)),
                        vshlq_n_u32::<24>(div255_round_u32x4(out_a_255)),
                    ),
                );
                vbslq_u32(copy_src, sv, packed)
            };
            let out = vbslq_u32(sa_z, dv, blended);
            // SAFETY: `d4` is 16 contiguous writable bytes.
            unsafe { vst1q_u8(d4.as_mut_ptr().cast::<u8>(), vreinterpretq_u8_u32(out)) };
        }
        if !dr.is_empty() {
            scalar::rgba_blend_over_u8(dr, sr);
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn rgba_diff_bounds_u8(a: &[[u8; 4]], b: &[[u8; 4]]) -> Option<(usize, usize)> {
        let n = a.len().min(b.len());
        let ap = a.as_ptr().cast::<u8>();
        let bp = b.as_ptr().cast::<u8>();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `(i + 4) * 4 <= n * 4`; 1-byte aligned loads.
            let diff = unsafe { veorq_u8(vld1q_u8(ap.add(i * 4)), vld1q_u8(bp.add(i * 4))) };
            if vmaxvq_u32(vreinterpretq_u32_u8(diff)) != 0 {
                break;
            }
            i += 4;
        }
        let first = (i..n).find(|&k| a[k] != b[k])?;
        let mut end = n;
        while end >= first + 4 {
            let base = end - 4;
            // SAFETY: `(base + 4) * 4 <= n * 4`; 1-byte aligned loads.
            let diff = unsafe { veorq_u8(vld1q_u8(ap.add(base * 4)), vld1q_u8(bp.add(base * 4))) };
            if vmaxvq_u32(vreinterpretq_u32_u8(diff)) != 0 {
                break;
            }
            end = base;
        }
        let last = (first..end).rfind(|&k| a[k] != b[k]).unwrap_or(first);
        Some((first, last + 1))
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn rgba_to_rgb_copy(src: &[[u8; 4]], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 3);
        let sp = src.as_ptr().cast::<u8>();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`, so 64 src bytes and 48 dst bytes are in bounds.
            unsafe {
                let q = vld4q_u8(sp.add(i * 4));
                vst3q_u8(dp.add(i * 3), uint8x16x3_t(q.0, q.1, q.2));
            }
            i += 16;
        }
        if i < n {
            scalar::rgba_to_rgb_copy(&src[i..n], &mut dst[i * 3..n * 3]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) fn gif_composite_indexed_row(
        dst: &mut [[u8; 4]],
        indices: &[u8],
        lut: &[[u8; 4]; 256],
        transparent: Option<u8>,
    ) {
        if cfg!(target_endian = "big") {
            return scalar::gif_composite_indexed_row(dst, indices, lut, transparent);
        }
        let n = dst.len().min(indices.len());
        let skip = transparent.filter(|&t| lut[usize::from(t)][3] == 0);
        let a_mask = vdupq_n_u32(0xFF00_0000);
        let z = vdupq_n_u32(0);
        let dp = dst.as_mut_ptr().cast::<u8>();
        let ip = indices.as_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            if let Some(t) = skip
                && i + 16 <= n
            {
                // SAFETY: `i + 16 <= n <= indices.len()`.
                let idx16 = unsafe { vld1q_u8(ip.add(i)) };
                if vminvq_u8(vceqq_u8(idx16, vdupq_n_u8(t))) == 0xFF {
                    i += 16;
                    continue;
                }
            }
            let s = &indices[i..i + 4];
            let arr = [
                u32::from_ne_bytes(lut[usize::from(s[0])]),
                u32::from_ne_bytes(lut[usize::from(s[1])]),
                u32::from_ne_bytes(lut[usize::from(s[2])]),
                u32::from_ne_bytes(lut[usize::from(s[3])]),
            ];
            // SAFETY: `arr` is 4 aligned `u32`s on the stack.
            let px = unsafe { vld1q_u32(arr.as_ptr()) };
            let is_zero_a = vceqq_u32(vandq_u32(px, a_mask), z);
            if vmaxvq_u32(is_zero_a) == 0 {
                // SAFETY: `(i + 4) * 4 <= dst.len() * 4`.
                unsafe { vst1q_u8(dp.add(i * 4), vreinterpretq_u8_u32(px)) };
            } else if vminvq_u32(is_zero_a) != u32::MAX {
                // SAFETY: `(i + 4) * 4 <= dst.len() * 4`.
                unsafe {
                    let cur = vreinterpretq_u32_u8(vld1q_u8(dp.add(i * 4)));
                    let out = vbslq_u32(is_zero_a, cur, px);
                    vst1q_u8(dp.add(i * 4), vreinterpretq_u8_u32(out));
                }
            }
            i += 4;
        }
        if i < n {
            scalar::gif_composite_indexed_row(&mut dst[i..n], &indices[i..n], lut, skip);
        }
    }
}

/// Strictly FMA-free 4-wide NEON kernels for fused pointwise color grading and
/// 3D tetrahedral LUT evaluation (separate `vmulq_f32` + `vaddq_f32`/`vsubq_f32`,
/// zero new `aarch64` FMA instructions, 0-ULP bit-exact with [`crate::scalar`]).
pub(crate) mod grade_kernels {
    use core::arch::aarch64::*;
    use core::f32::consts::{FRAC_PI_2, PI};

    use super::transpose_4x4_f32;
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
    #[target_feature(enable = "neon")]
    fn sanitize_finite_x4(v: float32x4_t) -> float32x4_t {
        let bits = vreinterpretq_u32_f32(v);
        let abs_b = vandq_u32(bits, vdupq_n_u32(0x7fff_ffff));
        let fin = vcleq_u32(abs_b, vdupq_n_u32(0x7f7f_ffff));
        vreinterpretq_f32_u32(vandq_u32(bits, fin))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn clamp_finite_x4(v: float32x4_t) -> float32x4_t {
        let bits = vreinterpretq_u32_f32(v);
        let max_b = vdupq_n_u32(0x7f7f_ffff);
        let abs_b = vandq_u32(bits, vdupq_n_u32(0x7fff_ffff));
        let fin = vcleq_u32(abs_b, max_b);
        let is_inf = vceqq_u32(abs_b, vdupq_n_u32(0x7f80_0000));
        let sign = vandq_u32(bits, vdupq_n_u32(0x8000_0000));
        let sat = vandq_u32(is_inf, vorrq_u32(sign, max_b));
        vreinterpretq_f32_u32(vbslq_u32(fin, bits, sat))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn max0_pos_x4(v: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        vbslq_f32(vcgtq_f32(v, zero), v, zero)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn clamp01_pos_x4(v: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let hi = vbslq_f32(vcltq_f32(v, one), v, one);
        vbslq_f32(vcgtq_f32(v, zero), hi, zero)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn smoothstep01_x4(t: float32x4_t) -> float32x4_t {
        let u = clamp01_pos_x4(t);
        let u2 = vmulq_f32(u, u);
        let k = vsubq_f32(vdupq_n_f32(3.0), vmulq_f32(vdupq_n_f32(2.0), u));
        vmulq_f32(u2, k)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn mul_add_sep(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
        vaddq_f32(vmulq_f32(a, b), c)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn horner4_x4(x: float32x4_t, c: &[f32; 4]) -> float32x4_t {
        let mut acc = vdupq_n_f32(c[3]);
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[2]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[1]));
        mul_add_sep(acc, x, vdupq_n_f32(c[0]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn horner5_x4(x: float32x4_t, c: &[f32; 5]) -> float32x4_t {
        let mut acc = vdupq_n_f32(c[4]);
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[3]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[2]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[1]));
        mul_add_sep(acc, x, vdupq_n_f32(c[0]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn horner7_x4(x: float32x4_t, c: &[f32; 7]) -> float32x4_t {
        let mut acc = vdupq_n_f32(c[6]);
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[5]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[4]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[3]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[2]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[1]));
        mul_add_sep(acc, x, vdupq_n_f32(c[0]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn horner8_nofma_x4(x: float32x4_t, c: &[f32; 8]) -> float32x4_t {
        let mut acc = vdupq_n_f32(c[7]);
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[6]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[5]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[4]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[3]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[2]));
        acc = mul_add_sep(acc, x, vdupq_n_f32(c[1]));
        mul_add_sep(acc, x, vdupq_n_f32(c[0]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn linear_to_srgb_unit_x4(v: float32x4_t) -> float32x4_t {
        let pos = max0_pos_x4(v);
        let lin = vmulq_f32(pos, vdupq_n_f32(SRGB_SLOPE));
        let t = vsqrtq_f32(vsqrtq_f32(pos));
        let curve = vminq_f32(horner8_nofma_x4(t, &L2S_POLY), vdupq_n_f32(1.0));
        vbslq_f32(vcleq_f32(pos, vdupq_n_f32(LINEAR_TO_SRGB_KNEE)), lin, curve)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn srgb_to_linear_unit_x4(v: float32x4_t) -> float32x4_t {
        let pos = max0_pos_x4(v);
        let lin = vmulq_f32(pos, vdupq_n_f32(INV_SRGB_SLOPE));
        let u = vaddq_f32(pos, vdupq_n_f32(SRGB_OFFSET));
        let t = vsqrtq_f32(u);
        let curve = vminq_f32(
            vmulq_f32(vmulq_f32(u, u), horner8_nofma_x4(t, &S2L_POLY)),
            vdupq_n_f32(1.0),
        );
        vbslq_f32(vcleq_f32(pos, vdupq_n_f32(SRGB_TO_LINEAR_KNEE)), lin, curve)
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "neon")]
    fn linear_to_srgb_slow_x4(v: float32x4_t) -> float32x4_t {
        let mut arr = [0.0f32; 4];
        // SAFETY: `arr` has 4 aligned writable `f32`s.
        unsafe { vst1q_f32(arr.as_mut_ptr(), v) };
        for x in &mut arr {
            *x = scalar::grade_linear_to_srgb(*x);
        }
        // SAFETY: `arr` has 4 aligned readable `f32`s.
        unsafe { vld1q_f32(arr.as_ptr()) }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "neon")]
    fn srgb_to_linear_clamped_slow_x4(v: float32x4_t) -> float32x4_t {
        let mut arr = [0.0f32; 4];
        // SAFETY: `arr` has 4 aligned writable `f32`s.
        unsafe { vst1q_f32(arr.as_mut_ptr(), v) };
        for x in &mut arr {
            *x = scalar::grade_clamp_finite(scalar::grade_srgb_to_linear(*x));
        }
        // SAFETY: `arr` has 4 aligned readable `f32`s.
        unsafe { vld1q_f32(arr.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn linear_to_srgb_x4(v: float32x4_t) -> float32x4_t {
        if vmaxvq_u32(vcgtq_f32(v, vdupq_n_f32(1.0))) != 0 {
            return linear_to_srgb_slow_x4(v);
        }
        linear_to_srgb_unit_x4(v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn srgb_to_linear_clamped_x4(v: float32x4_t, rgb_only: bool) -> float32x4_t {
        let mut gt = vcgtq_f32(v, vdupq_n_f32(1.0));
        if rgb_only {
            gt = vsetq_lane_u32::<3>(0, gt);
        }
        if vmaxvq_u32(gt) != 0 {
            return srgb_to_linear_clamped_slow_x4(v);
        }
        srgb_to_linear_unit_x4(v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn fast_pow_pos_x4(x: float32x4_t, p: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let pos = vcgtq_f32(x, zero);
        let ne1 = vmvnq_u32(vceqq_f32(p, one));
        let active = vandq_u32(pos, ne1);
        let xs = vbslq_f32(pos, x, one);

        let sub = vcltq_f32(xs, vdupq_n_f32(f32::MIN_POSITIVE));
        let xn = vbslq_f32(sub, vmulq_f32(xs, vdupq_n_f32(GRADE_TWO_POW_24)), xs);
        let e_bias = vbslq_s32(sub, vdupq_n_s32(-24), vdupq_n_s32(0));

        let adj = vaddq_u32(vreinterpretq_u32_f32(xn), vdupq_n_u32(GRADE_LOG2_BIAS_BITS));
        let bias127 = vdupq_n_s32(127);
        let e = vaddq_s32(
            vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32::<23>(adj)), bias127),
            e_bias,
        );
        let m = vreinterpretq_f32_u32(vaddq_u32(
            vandq_u32(adj, vdupq_n_u32(0x007f_ffff)),
            vdupq_n_u32(GRADE_SQRT_HALF_BITS),
        ));
        let u = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
        let u2 = vmulq_f32(u, u);
        let l2 = vaddq_f32(
            vcvtq_f32_s32(e),
            vmulq_f32(u, horner4_x4(u2, &GRADE_LOG2_POLY)),
        );
        let y = vmulq_f32(p, l2);

        let lo = vdupq_n_f32(-150.0);
        let hi = vdupq_n_f32(128.0);
        let ge_lo = vcgeq_f32(y, lo);
        let ge_hi = vcgeq_f32(y, hi);
        let yc = vbslq_f32(ge_hi, hi, vbslq_f32(ge_lo, y, lo));

        let kf = vrndmq_f32(vaddq_f32(yc, vdupq_n_f32(0.5)));
        let r = vsubq_f32(yc, kf);
        let poly = horner7_x4(r, &GRADE_EXP2_POLY);
        let k = vcvtq_s32_f32(kf);
        let k_hi = vshrq_n_s32::<1>(k);
        let k_lo = vsubq_s32(k, k_hi);
        let s_hi = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k_hi, bias127)));
        let s_lo = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k_lo, bias127)));
        let res = clamp_finite_x4(vmulq_f32(vmulq_f32(poly, s_hi), s_lo));
        let res = vbslq_f32(ge_lo, res, zero);
        let res = vbslq_f32(ge_hi, vdupq_n_f32(f32::MAX), res);
        vbslq_f32(active, res, x)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn div3_u32_x4(u: uint32x4_t) -> uint32x4_t {
        let magic = vdup_n_u32(0xAAAA_AAAB);
        let lo = vshrq_n_u64::<33>(vmull_u32(vget_low_u32(u), magic));
        let hi = vshrq_n_u64::<33>(vmull_u32(vget_high_u32(u), magic));
        vcombine_u32(vmovn_u64(lo), vmovn_u64(hi))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn fast_cbrt_nonneg_x4(x: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let pos = vcgtq_f32(x, zero);
        let xp = vbslq_f32(pos, x, zero);
        let small = vcltq_f32(xp, vdupq_n_f32(GRADE_CBRT_SMALL));
        let xs = vbslq_f32(small, vmulq_f32(xp, vdupq_n_f32(GRADE_TWO_POW_120)), xp);
        let mut y = vreinterpretq_f32_u32(vaddq_u32(
            div3_u32_x4(vreinterpretq_u32_f32(xs)),
            vdupq_n_u32(GRADE_CBRT_MAGIC),
        ));
        let two = vdupq_n_f32(2.0);
        let inv3 = vdupq_n_f32(GRADE_INV_THREE);
        y = vmulq_f32(
            vaddq_f32(vmulq_f32(two, y), vdivq_f32(xs, vmulq_f32(y, y))),
            inv3,
        );
        y = vmulq_f32(
            vaddq_f32(vmulq_f32(two, y), vdivq_f32(xs, vmulq_f32(y, y))),
            inv3,
        );
        let ys = vbslq_f32(small, vmulq_f32(y, vdupq_n_f32(GRADE_TWO_POW_NEG_40)), y);
        vbslq_f32(pos, ys, zero)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn atan2_octants_x4(b: float32x4_t, a: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let ax = vabsq_f32(a);
        let ay = vabsq_f32(b);
        let swap = vcgtq_f32(ay, ax);
        let mn = vbslq_f32(swap, ax, ay);
        let mx = vbslq_f32(swap, ay, ax);
        let mx_pos = vcgtq_f32(mx, zero);
        let denom = vbslq_f32(mx_pos, mx, vdupq_n_f32(1.0));
        let z = vbslq_f32(mx_pos, vdivq_f32(mn, denom), zero);
        let z2 = vmulq_f32(z, z);
        let mut t = clamp01_pos_x4(vmulq_f32(z, horner7_x4(z2, &GRADE_ATAN_OCT_POLY)));
        t = vbslq_f32(swap, vsubq_f32(vdupq_n_f32(2.0), t), t);
        t = vbslq_f32(vcltq_f32(a, zero), vsubq_f32(vdupq_n_f32(4.0), t), t);
        let eight = vdupq_n_f32(8.0);
        t = vbslq_f32(vcltq_f32(b, zero), vsubq_f32(eight, t), t);
        vbslq_f32(vcgeq_f32(t, eight), zero, t)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn sincos_poly_x4(angle: float32x4_t) -> (float32x4_t, float32x4_t) {
        let sign_mask = vdupq_n_u32(0x8000_0000);
        let abs_a = vabsq_f32(angle);
        let flip = vcgtq_f32(abs_a, vdupq_n_f32(FRAC_PI_2));
        let signed_pi = vreinterpretq_f32_u32(vorrq_u32(
            vdupq_n_u32(PI.to_bits()),
            vandq_u32(vreinterpretq_u32_f32(angle), sign_mask),
        ));
        let r = vbslq_f32(flip, vsubq_f32(signed_pi, angle), angle);
        let r2 = vmulq_f32(r, r);
        let s = vmulq_f32(r, horner5_x4(r2, &GRADE_SIN_POLY));
        let c0 = horner5_x4(r2, &GRADE_COS_POLY);
        let c = vbslq_f32(flip, vnegq_f32(c0), c0);
        (s, c)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn apply_lgg_x4(
        x: float32x4_t,
        lift: float32x4_t,
        gain: float32x4_t,
        offset: float32x4_t,
        gamma: float32x4_t,
        do_gamma: bool,
    ) -> float32x4_t {
        let omx = vsubq_f32(vdupq_n_f32(1.0), clamp01_pos_x4(x));
        let lifted = vaddq_f32(x, vmulq_f32(lift, omx));
        let x1 = clamp_finite_x4(vaddq_f32(vmulq_f32(gain, lifted), offset));
        if do_gamma {
            fast_pow_pos_x4(x1, gamma)
        } else {
            x1
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn blend3_x4(
        ws: float32x4_t,
        wm: float32x4_t,
        wh: float32x4_t,
        s: f32,
        m: f32,
        h: f32,
    ) -> float32x4_t {
        vaddq_f32(
            vaddq_f32(vmulq_n_f32(ws, s), vmulq_n_f32(wm, m)),
            vmulq_n_f32(wh, h),
        )
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn eval_zones_x4(mut rgb: [float32x4_t; 3], z: &SimdZoneGrade) -> [float32x4_t; 3] {
        let one = vdupq_n_f32(1.0);
        if z.has_zoned {
            let y = blend3_x4(
                rgb[0],
                rgb[1],
                rgb[2],
                GRADE_LUMA_R,
                GRADE_LUMA_G,
                GRADE_LUMA_B,
            );
            let yc = clamp01_pos_x4(y);
            let yb = clamp01_pos_x4(vaddq_f32(yc, vdupq_n_f32(z.balance_shift)));
            let ws0 = vsubq_f32(
                one,
                smoothstep01_x4(vmulq_n_f32(
                    vsubq_f32(yb, vdupq_n_f32(z.shadow_edge0)),
                    z.inv_span,
                )),
            );
            let wh0 = smoothstep01_x4(vmulq_n_f32(
                vsubq_f32(yb, vdupq_n_f32(z.highlight_edge0)),
                z.inv_span,
            ));
            let sh = vaddq_f32(ws0, wh0);
            let over = vcgtq_f32(sh, one);
            let (ws, wm, wh) = if vmaxvq_u32(over) != 0 {
                let inv = vdivq_f32(one, vbslq_f32(over, sh, one));
                (
                    vbslq_f32(over, vmulq_f32(ws0, inv), ws0),
                    vbslq_f32(over, vdupq_n_f32(0.0), vsubq_f32(one, sh)),
                    vbslq_f32(over, vmulq_f32(wh0, inv), wh0),
                )
            } else {
                (ws0, vsubq_f32(one, sh), wh0)
            };
            for (c, ch) in rgb.iter_mut().enumerate() {
                let lift = blend3_x4(
                    ws,
                    wm,
                    wh,
                    z.shadows.lift[c],
                    z.midtones.lift[c],
                    z.highlights.lift[c],
                );
                let gain = blend3_x4(
                    ws,
                    wm,
                    wh,
                    z.shadows.gain[c],
                    z.midtones.gain[c],
                    z.highlights.gain[c],
                );
                let off = blend3_x4(
                    ws,
                    wm,
                    wh,
                    z.shadows.offset[c],
                    z.midtones.offset[c],
                    z.highlights.offset[c],
                );
                let gamma = if z.has_zoned_gamma {
                    blend3_x4(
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
                *ch = apply_lgg_x4(*ch, lift, gain, off, gamma, z.has_zoned_gamma);
            }
        }
        if z.has_global {
            for (c, ch) in rgb.iter_mut().enumerate() {
                *ch = apply_lgg_x4(
                    *ch,
                    vdupq_n_f32(z.global.lift[c]),
                    vdupq_n_f32(z.global.gain[c]),
                    vdupq_n_f32(z.global.offset[c]),
                    vdupq_n_f32(z.global.gamma[c]),
                    z.has_global_gamma && z.global.gamma[c] != 1.0,
                );
            }
        }
        rgb
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn gather_band8_x4(tbl: &[f32; 8], idx: [usize; 4]) -> float32x4_t {
        let arr = [tbl[idx[0]], tbl[idx[1]], tbl[idx[2]], tbl[idx[3]]];
        // SAFETY: `arr` has 4 aligned readable `f32`s.
        unsafe { vld1q_f32(arr.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn linear_srgb_to_oklab_x4(rgb: [float32x4_t; 3]) -> [float32x4_t; 3] {
        let r = max0_pos_x4(rgb[0]);
        let g = max0_pos_x4(rgb[1]);
        let b = max0_pos_x4(rgb[2]);

        let l = clamp_finite_x4(blend3_x4(
            r,
            g,
            b,
            0.412_221_46,
            0.536_332_55,
            0.051_445_995,
        ));
        let m = clamp_finite_x4(blend3_x4(r, g, b, 0.211_903_5, 0.680_699_5, 0.107_396_96));
        let s = clamp_finite_x4(blend3_x4(r, g, b, 0.088_302_46, 0.281_718_85, 0.629_978_7));

        let l_ = fast_cbrt_nonneg_x4(l);
        let m_ = fast_cbrt_nonneg_x4(m);
        let s_ = fast_cbrt_nonneg_x4(s);

        let ok_l = vsubq_f32(
            vaddq_f32(vmulq_n_f32(l_, 0.210_454_26), vmulq_n_f32(m_, 0.793_617_8)),
            vmulq_n_f32(s_, 0.004_072_047),
        );
        let ok_a = vaddq_f32(
            vsubq_f32(vmulq_n_f32(l_, 1.977_998_5), vmulq_n_f32(m_, 2.428_592_2)),
            vmulq_n_f32(s_, 0.450_593_7),
        );
        let ok_b = vsubq_f32(
            vaddq_f32(
                vmulq_n_f32(l_, 0.025_904_037),
                vmulq_n_f32(m_, 0.782_771_77),
            ),
            vmulq_n_f32(s_, 0.808_675_77),
        );
        [ok_l, ok_a, ok_b]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn eval_hue_bands_x4(rgb: [float32x4_t; 3], hb: &SimdHueBands) -> [float32x4_t; 3] {
        let [ok_l, ok_a, ok_b] = linear_srgb_to_oklab_x4(rgb);

        let chroma = vsqrtq_f32(vaddq_f32(vmulq_f32(ok_a, ok_a), vmulq_f32(ok_b, ok_b)));
        let active = vcgtq_f32(chroma, vdupq_n_f32(GRADE_HUE_NEUTRAL_EPS));

        let oct = atan2_octants_x4(ok_b, ok_a);
        let kf = vrndmq_f32(oct);
        let ki = vandq_u32(vcvtq_u32_f32(kf), vdupq_n_u32(7));
        let k0 = [
            (vgetq_lane_u32::<0>(ki) as usize) & 7,
            (vgetq_lane_u32::<1>(ki) as usize) & 7,
            (vgetq_lane_u32::<2>(ki) as usize) & 7,
            (vgetq_lane_u32::<3>(ki) as usize) & 7,
        ];
        let k1 = [
            (k0[0] + 1) & 7,
            (k0[1] + 1) & 7,
            (k0[2] + 1) & 7,
            (k0[3] + 1) & 7,
        ];
        let frac = vsubq_f32(oct, kf);
        let half = vdupq_n_f32(0.5);
        let sr = vmulq_n_f32(vsubq_f32(frac, half), PI);
        let sr2 = vmulq_f32(sr, sr);
        let w1 = clamp01_pos_x4(vaddq_f32(
            half,
            vmulq_f32(half, vmulq_f32(sr, horner5_x4(sr2, &GRADE_SIN_POLY))),
        ));
        let one = vdupq_n_f32(1.0);
        let w0 = vsubq_f32(one, w1);

        let dh = vaddq_f32(
            vmulq_f32(gather_band8_x4(&hb.hue_shift_rad, k0), w0),
            vmulq_f32(gather_band8_x4(&hb.hue_shift_rad, k1), w1),
        );
        let sat = vaddq_f32(
            vmulq_f32(gather_band8_x4(&hb.sat_scale, k0), w0),
            vmulq_f32(gather_band8_x4(&hb.sat_scale, k1), w1),
        );
        let dl = vaddq_f32(
            vmulq_f32(gather_band8_x4(&hb.luma_shift, k0), w0),
            vmulq_f32(gather_band8_x4(&hb.luma_shift, k1), w1),
        );

        let gate = if hb.inv_chroma_gate > 0.0 {
            smoothstep01_x4(vmulq_n_f32(chroma, hb.inv_chroma_gate))
        } else {
            one
        };
        let (sin_dh, cos_dh) = sincos_poly_x4(dh);
        let ra = vmulq_f32(
            vsubq_f32(vmulq_f32(ok_a, cos_dh), vmulq_f32(ok_b, sin_dh)),
            sat,
        );
        let rb = vmulq_f32(
            vaddq_f32(vmulq_f32(ok_a, sin_dh), vmulq_f32(ok_b, cos_dh)),
            sat,
        );
        let rl = max0_pos_x4(vaddq_f32(ok_l, vmulq_f32(dl, gate)));

        let nl = vbslq_f32(active, rl, ok_l);
        let na = vbslq_f32(active, ra, ok_a);
        let nb = vbslq_f32(active, rb, ok_b);

        let il_ = max0_pos_x4(vaddq_f32(
            vaddq_f32(nl, vmulq_n_f32(na, 0.396_337_78)),
            vmulq_n_f32(nb, 0.215_803_76),
        ));
        let im_ = max0_pos_x4(vsubq_f32(
            vsubq_f32(nl, vmulq_n_f32(na, 0.105_561_346)),
            vmulq_n_f32(nb, 0.063_854_17),
        ));
        let is_ = max0_pos_x4(vsubq_f32(
            vsubq_f32(nl, vmulq_n_f32(na, 0.089_484_18)),
            vmulq_n_f32(nb, 1.291_485_5),
        ));

        let il = clamp_finite_x4(vmulq_f32(vmulq_f32(il_, il_), il_));
        let im = clamp_finite_x4(vmulq_f32(vmulq_f32(im_, im_), im_));
        let is = clamp_finite_x4(vmulq_f32(vmulq_f32(is_, is_), is_));

        [
            max0_pos_x4(clamp_finite_x4(vaddq_f32(
                vsubq_f32(vmulq_n_f32(il, 4.076_741_7), vmulq_n_f32(im, 3.307_711_6)),
                vmulq_n_f32(is, 0.230_969_94),
            ))),
            max0_pos_x4(clamp_finite_x4(vsubq_f32(
                vaddq_f32(vmulq_n_f32(il, -1.268_438), vmulq_n_f32(im, 2.609_757_4)),
                vmulq_n_f32(is, 0.341_319_38),
            ))),
            max0_pos_x4(clamp_finite_x4(vaddq_f32(
                vsubq_f32(
                    vmulq_n_f32(il, -0.004_196_086_3),
                    vmulq_n_f32(im, 0.703_418_6),
                ),
                vmulq_n_f32(is, 1.707_614_7),
            ))),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn split_coord_x4(u: float32x4_t, last: u32) -> (uint32x4_t, float32x4_t) {
        let scaled = vmulq_n_f32(u, last as f32);
        let idx_raw = vcvtq_u32_f32(scaled);
        let last_m1 = vdupq_n_u32(last - 1);
        let at_end = vcgtq_u32(idx_raw, last_m1);
        let idx = vminq_u32(idx_raw, last_m1);
        let frac_raw = clamp01_pos_x4(vsubq_f32(scaled, vcvtq_f32_u32(idx_raw)));
        let frac = vbslq_f32(at_end, vdupq_n_f32(1.0), frac_raw);
        (idx, frac)
    }

    /// # Safety
    /// Caller must ensure `2 <= table.len() <= GRADE_MAX_SIMD_CURVE_LEN` and NEON is enabled.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn eval_lut1d_x4(table: &[f32], x: float32x4_t) -> float32x4_t {
        let last = (table.len() - 1) as u32;
        let u = clamp01_pos_x4(sanitize_finite_x4(x));
        let (idx_v, frac) = split_coord_x4(u, last);
        let idxs = [
            vgetq_lane_u32::<0>(idx_v) as usize,
            vgetq_lane_u32::<1>(idx_v) as usize,
            vgetq_lane_u32::<2>(idx_v) as usize,
            vgetq_lane_u32::<3>(idx_v) as usize,
        ];
        let tp = table.as_ptr();
        let mut lo = [0.0f32; 4];
        let mut hi = [0.0f32; 4];
        for k in 0..4 {
            let i = idxs[k];
            // SAFETY: `u` is in `[0.0, 1.0]` and `1 <= last < 2^24`, so
            // `0 <= i <= last - 1` and `i + 1 < table.len()`.
            unsafe {
                lo[k] = *tp.add(i);
                hi[k] = *tp.add(i + 1);
            }
        }
        // SAFETY: `lo` and `hi` each hold 4 aligned readable `f32`s.
        let (lo_v, hi_v) = unsafe { (vld1q_f32(lo.as_ptr()), vld1q_f32(hi.as_ptr())) };
        let omf = vsubq_f32(vdupq_n_f32(1.0), frac);
        clamp_finite_x4(vaddq_f32(vmulq_f32(lo_v, omf), vmulq_f32(hi_v, frac)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn normalize_lut_channel_x4(v: float32x4_t, c: usize, lut: &SimdCubeLut3D<'_>) -> float32x4_t {
        if lut.unit_domain {
            return clamp01_pos_x4(sanitize_finite_x4(v));
        }
        let mut arr = [0.0f32; 4];
        // SAFETY: `arr` has 4 aligned writable `f32`s.
        unsafe { vst1q_f32(arr.as_mut_ptr(), v) };
        for x in &mut arr {
            *x = scalar::grade_normalize_lut_channel(*x, c, lut);
        }
        // SAFETY: `arr` has 4 aligned readable `f32`s.
        unsafe { vld1q_f32(arr.as_ptr()) }
    }

    /// # Safety
    /// `idx + 1 < entries_len` and `ep` points to `entries_len * 3` aligned readable `f32`s.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_rgb3_interior(ep: *const f32, idx: usize) -> float32x4_t {
        // SAFETY: `idx <= entries_len - 2`, so `idx * 3 + 4 <= entries_len * 3 - 2`.
        unsafe { vld1q_f32(ep.add(idx * 3)) }
    }

    /// # Safety
    /// `idx < entries_len` and `ep` points to `entries_len * 3` aligned readable `f32`s.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_rgb3_any(ep: *const f32, entries_len: usize, idx: usize) -> float32x4_t {
        if idx + 1 < entries_len {
            // SAFETY: `idx + 1 < entries_len`, so `idx * 3 + 4 <= entries_len * 3 - 2`.
            unsafe { vld1q_f32(ep.add(idx * 3)) }
        } else {
            // SAFETY: `idx < entries_len`, so `idx * 3 + 0..3` are in bounds.
            let arr = unsafe {
                let p = ep.add(idx * 3);
                [*p, *p.add(1), *p.add(2), 0.0]
            };
            // SAFETY: `arr` has 4 aligned readable `f32`s.
            unsafe { vld1q_f32(arr.as_ptr()) }
        }
    }

    /// # Safety
    /// `scalar::grade_lut_valid(lut)` must hold and NEON must be enabled.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn eval_lut3d_store_x4(
        chunk: &mut [[f32; 4]; 4],
        r: float32x4_t,
        g: float32x4_t,
        b: float32x4_t,
        a: float32x4_t,
        lut: &SimdCubeLut3D<'_>,
    ) {
        let dp = chunk.as_mut_ptr().cast::<f32>();
        if lut.strength == 0.0 {
            // SAFETY: `chunk` holds 16 aligned writable `f32`s.
            unsafe { vst4q_f32(dp, float32x4x4_t(r, g, b, a)) };
            return;
        }
        let (er, eg, eb) = if lut.srgb {
            (
                linear_to_srgb_x4(r),
                linear_to_srgb_x4(g),
                linear_to_srgb_x4(b),
            )
        } else {
            (r, g, b)
        };
        let ur = normalize_lut_channel_x4(er, 0, lut);
        let ug = normalize_lut_channel_x4(eg, 1, lut);
        let ub = normalize_lut_channel_x4(eb, 2, lut);

        let n = lut.size as u32;
        let n2 = n * n;
        let last = n - 1;
        let (ir, dx) = split_coord_x4(ur, last);
        let (ig, dy) = split_coord_x4(ug, last);
        let (ib, dz) = split_coord_x4(ub, last);

        let ox = vdupq_n_u32(1);
        let oy = vdupq_n_u32(n);
        let oz = vdupq_n_u32(n2);
        let base_v = vaddq_u32(vaddq_u32(ir, vmulq_u32(ig, oy)), vmulq_u32(ib, oz));

        let c_xy = vcgeq_f32(dx, dy);
        let c_yz = vcgeq_f32(dy, dz);
        let c_xz = vcgeq_f32(dx, dz);
        let n_xy = vmvnq_u32(c_xy);
        let n_yz = vmvnq_u32(c_yz);
        let n_xz = vmvnq_u32(c_xz);

        let i1_v = vaddq_u32(
            vaddq_u32(
                vandq_u32(vandq_u32(c_xy, c_xz), ox),
                vandq_u32(vandq_u32(n_xy, c_yz), oy),
            ),
            vandq_u32(vandq_u32(n_xz, n_yz), oz),
        );
        let i2_v = vaddq_u32(
            vaddq_u32(
                vandq_u32(vorrq_u32(c_xy, c_xz), ox),
                vandq_u32(vorrq_u32(n_xy, c_yz), oy),
            ),
            vandq_u32(vorrq_u32(n_xz, n_yz), oz),
        );

        let hi_xy = vmaxq_f32(dx, dy);
        let lo_xy = vminq_f32(dx, dy);
        let d_max = vmaxq_f32(hi_xy, dz);
        let d_mid = vmaxq_f32(lo_xy, vminq_f32(hi_xy, dz));
        let d_min = vminq_f32(lo_xy, dz);

        let w0_v = vsubq_f32(vdupq_n_f32(1.0), d_max);
        let w1_v = vsubq_f32(d_max, d_mid);
        let w2_v = vsubq_f32(d_mid, d_min);
        let w3_v = d_min;

        let mut base_a = [0u32; 4];
        let mut i1_a = [0u32; 4];
        let mut i2_a = [0u32; 4];
        let mut w0_a = [0.0f32; 4];
        let mut w1_a = [0.0f32; 4];
        let mut w2_a = [0.0f32; 4];
        let mut w3_a = [0.0f32; 4];
        let mut alpha_a = [0.0f32; 4];
        // SAFETY: every stack array holds 4 aligned elements of matching width.
        unsafe {
            vst1q_u32(base_a.as_mut_ptr(), base_v);
            vst1q_u32(i1_a.as_mut_ptr(), i1_v);
            vst1q_u32(i2_a.as_mut_ptr(), i2_v);
            vst1q_f32(w0_a.as_mut_ptr(), w0_v);
            vst1q_f32(w1_a.as_mut_ptr(), w1_v);
            vst1q_f32(w2_a.as_mut_ptr(), w2_v);
            vst1q_f32(w3_a.as_mut_ptr(), w3_v);
            vst1q_f32(alpha_a.as_mut_ptr(), a);
        }

        let need_blend = lut.strength != 1.0;
        let src_px = if need_blend {
            transpose_4x4_f32([r, g, b, a])
        } else {
            [vdupq_n_f32(0.0); 4]
        };
        let s = lut.strength;
        let oms = 1.0 - s;
        let ep = lut.entries.as_ptr().cast::<f32>();
        let elen = lut.entries.len();
        let o111 = 1 + lut.size + lut.size * lut.size;

        for k in 0..4 {
            let b0 = base_a[k] as usize;
            // SAFETY: `ir, ig, ib <= n - 2`, so `b0 + o111 <= n^3 - 1 < elen`,
            // and `b0`, `b0 + i1`, `b0 + i2` are all `<= elen - 2`.
            let (va, vb, vc, vd) = unsafe {
                (
                    load_rgb3_interior(ep, b0),
                    load_rgb3_interior(ep, b0 + i1_a[k] as usize),
                    load_rgb3_interior(ep, b0 + i2_a[k] as usize),
                    load_rgb3_any(ep, elen, b0 + o111),
                )
            };
            let sum = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(vmulq_n_f32(va, w0_a[k]), vmulq_n_f32(vb, w1_a[k])),
                    vmulq_n_f32(vc, w2_a[k]),
                ),
                vmulq_n_f32(vd, w3_a[k]),
            );
            let mut out = clamp_finite_x4(sum);
            if lut.srgb {
                out = srgb_to_linear_clamped_x4(out, true);
            }
            if need_blend {
                out = clamp_finite_x4(vaddq_f32(vmulq_n_f32(src_px[k], oms), vmulq_n_f32(out, s)));
            }
            let merged = vsetq_lane_f32::<3>(alpha_a[k], out);
            // SAFETY: `k < 4`, so `k * 4 + 4 <= 16` aligned writable `f32`s in `chunk`.
            unsafe { vst1q_f32(dp.add(k * 4), merged) };
        }
    }

    /// NEON implementation of [`crate::cube_lut_3d_tetra_rgba_f32`].
    ///
    /// # Safety
    /// Caller must ensure NEON is supported and `scalar::grade_lut_valid(lut)` holds.
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn cube_lut_3d_tetra_rgba_f32(
        pixels: &mut [[f32; 4]],
        lut: &SimdCubeLut3D<'_>,
    ) {
        let pre_sanitize = lut.srgb || lut.strength != 1.0;
        let (chunks, tail) = pixels.as_chunks_mut::<4>();
        for chunk in chunks {
            // SAFETY: `chunk` holds 16 aligned readable `f32`s.
            let soa = unsafe { vld4q_f32(chunk.as_ptr().cast::<f32>()) };
            let (r, g, b) = if pre_sanitize {
                (
                    sanitize_finite_x4(soa.0),
                    sanitize_finite_x4(soa.1),
                    sanitize_finite_x4(soa.2),
                )
            } else {
                (soa.0, soa.1, soa.2)
            };
            // SAFETY: NEON is enabled and caller verified `grade_lut_valid(lut)`.
            unsafe { eval_lut3d_store_x4(chunk, r, g, b, soa.3, lut) };
        }
        if !tail.is_empty() {
            scalar::cube_lut_3d_tetra_rgba_f32(tail, lut);
        }
    }

    /// NEON implementation of [`crate::pointwise_grade_rgba_f32`].
    ///
    /// # Safety
    /// Caller must ensure NEON is supported.
    #[target_feature(enable = "neon")]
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
        let (chunks, tail) = pixels.as_chunks_mut::<4>();
        for chunk in chunks {
            // SAFETY: `chunk` holds 16 aligned readable `f32`s.
            let soa = unsafe { vld4q_f32(chunk.as_ptr().cast::<f32>()) };
            let mut rgb = [
                sanitize_finite_x4(soa.0),
                sanitize_finite_x4(soa.1),
                sanitize_finite_x4(soa.2),
            ];
            if let Some(m) = params.matrix {
                let [r, g, b] = rgb;
                rgb = [
                    clamp_finite_x4(blend3_x4(r, g, b, m[0][0], m[0][1], m[0][2])),
                    clamp_finite_x4(blend3_x4(r, g, b, m[1][0], m[1][1], m[1][2])),
                    clamp_finite_x4(blend3_x4(r, g, b, m[2][0], m[2][1], m[2][2])),
                ];
            }
            if let Some(z) = params.zones {
                rgb = eval_zones_x4(rgb, z);
            }
            if let Some(hb) = params.hue_bands {
                rgb = eval_hue_bands_x4(rgb, hb);
            }
            for (c, ch) in rgb.iter_mut().enumerate() {
                let tbl = params.curves[c];
                if tbl.len() >= 2 {
                    let u = clamp01_pos_x4(*ch);
                    *ch = if params.curves_srgb {
                        let enc = linear_to_srgb_unit_x4(u);
                        // SAFETY: `2 <= tbl.len() <= GRADE_MAX_SIMD_CURVE_LEN` checked above/on entry.
                        let mapped = unsafe { eval_lut1d_x4(tbl, enc) };
                        srgb_to_linear_clamped_x4(mapped, false)
                    } else {
                        // SAFETY: `2 <= tbl.len() <= GRADE_MAX_SIMD_CURVE_LEN` checked above/on entry.
                        unsafe { eval_lut1d_x4(tbl, u) }
                    };
                }
            }
            if let Some(lut) = active_lut {
                // SAFETY: NEON is enabled and `grade_active_lut` verified `grade_lut_valid(lut)`.
                unsafe { eval_lut3d_store_x4(chunk, rgb[0], rgb[1], rgb[2], soa.3, lut) };
            } else {
                // SAFETY: `chunk` holds 16 aligned writable `f32`s.
                unsafe {
                    vst4q_f32(
                        chunk.as_mut_ptr().cast::<f32>(),
                        float32x4x4_t(rgb[0], rgb[1], rgb[2], soa.3),
                    );
                }
            }
        }
        if !tail.is_empty() {
            scalar::pointwise_grade_rgba_f32(tail, params);
        }
    }

    // ------------------------------------------------------------------------
    // M26 Wave 2: strictly FMA-free NEON blend_mode_rgba_f32 & mask_eval_f32
    // ------------------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "neon")]
    fn sanitize_unit_x4(v: float32x4_t) -> float32x4_t {
        clamp01_pos_x4(sanitize_finite_x4(v))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn abs_x4(v: float32x4_t) -> float32x4_t {
        vreinterpretq_f32_u32(vandq_u32(
            vreinterpretq_u32_f32(v),
            vdupq_n_u32(0x7fff_ffff),
        ))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn min2_x4(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        vbslq_f32(vcltq_f32(a, b), a, b)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn max2_x4(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        vbslq_f32(vcgtq_f32(a, b), a, b)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn screen_x4(cb: float32x4_t, cs: float32x4_t) -> float32x4_t {
        clamp01_pos_x4(vsubq_f32(vaddq_f32(cb, cs), vmulq_f32(cb, cs)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn color_dodge_x4(cb: float32x4_t, cs: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let cb_zero = vceqq_f32(cb, zero);
        let cs_one = vceqq_f32(cs, one);
        let denom = vbslq_f32(cs_one, one, vsubq_f32(one, cs));
        let q = clamp01_pos_x4(vdivq_f32(cb, denom));
        vbslq_f32(cb_zero, zero, vbslq_f32(cs_one, one, q))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn color_burn_x4(cb: float32x4_t, cs: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let cb_one = vceqq_f32(cb, one);
        let cs_zero = vceqq_f32(cs, zero);
        let denom = vbslq_f32(cs_zero, one, cs);
        let q = clamp01_pos_x4(vdivq_f32(vsubq_f32(one, cb), denom));
        let r = clamp01_pos_x4(vsubq_f32(one, q));
        vbslq_f32(cb_one, one, vbslq_f32(cs_zero, zero, r))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn hard_light_x4(cb: float32x4_t, cs: float32x4_t) -> float32x4_t {
        let two_s = vmulq_n_f32(cs, 2.0);
        let lo = vmulq_f32(cb, two_s);
        let hi = screen_x4(cb, vsubq_f32(two_s, vdupq_n_f32(1.0)));
        vbslq_f32(vcleq_f32(cs, vdupq_n_f32(0.5)), lo, hi)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn soft_light_x4(cb: float32x4_t, cs: float32x4_t) -> float32x4_t {
        let one = vdupq_n_f32(1.0);
        let two_s = vmulq_n_f32(cs, 2.0);
        let lo_term = vmulq_f32(vmulq_f32(vsubq_f32(one, two_s), cb), vsubq_f32(one, cb));
        let lo = clamp01_pos_x4(vsubq_f32(cb, lo_term));
        let c1 = vsubq_f32(vmulq_n_f32(cb, 16.0), vdupq_n_f32(12.0));
        let c2 = vaddq_f32(vmulq_f32(c1, cb), vdupq_n_f32(4.0));
        let d_lo = vmulq_f32(c2, cb);
        let d_hi = vsqrtq_f32(cb);
        let d = vbslq_f32(vcleq_f32(cb, vdupq_n_f32(0.25)), d_lo, d_hi);
        let hi = clamp01_pos_x4(vaddq_f32(
            cb,
            vmulq_f32(vsubq_f32(two_s, one), vsubq_f32(d, cb)),
        ));
        vbslq_f32(vcleq_f32(cs, vdupq_n_f32(0.5)), lo, hi)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn vivid_light_x4(cb: float32x4_t, cs: float32x4_t) -> float32x4_t {
        let two_s = vmulq_n_f32(cs, 2.0);
        let lo = color_burn_x4(cb, two_s);
        let hi = color_dodge_x4(cb, vsubq_f32(two_s, vdupq_n_f32(1.0)));
        vbslq_f32(vcleq_f32(cs, vdupq_n_f32(0.5)), lo, hi)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn pin_light_x4(cb: float32x4_t, cs: float32x4_t) -> float32x4_t {
        let two_s = vmulq_n_f32(cs, 2.0);
        let lo = min2_x4(cb, two_s);
        let hi = max2_x4(cb, vsubq_f32(two_s, vdupq_n_f32(1.0)));
        vbslq_f32(vcleq_f32(cs, vdupq_n_f32(0.5)), lo, hi)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn divide_x4(cb: float32x4_t, cs: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let cb_zero = vceqq_f32(cb, zero);
        let cs_zero = vceqq_f32(cs, zero);
        let denom = vbslq_f32(cs_zero, one, cs);
        let q = clamp01_pos_x4(vdivq_f32(cb, denom));
        vbslq_f32(cb_zero, zero, vbslq_f32(cs_zero, one, q))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn w3c_lum_x4(c: [float32x4_t; 3]) -> float32x4_t {
        blend3_x4(
            c[0],
            c[1],
            c[2],
            scalar::BLEND_W3C_LUM_R,
            scalar::BLEND_W3C_LUM_G,
            scalar::BLEND_W3C_LUM_B,
        )
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn w3c_sat_x4(c: [float32x4_t; 3]) -> float32x4_t {
        let mn = min2_x4(min2_x4(c[0], c[1]), c[2]);
        let mx = max2_x4(max2_x4(c[0], c[1]), c[2]);
        vsubq_f32(mx, mn)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn w3c_clip_color_x4(mut c: [float32x4_t; 3]) -> [float32x4_t; 3] {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let l = w3c_lum_x4(c);
        let n = min2_x4(min2_x4(c[0], c[1]), c[2]);
        let x = max2_x4(max2_x4(c[0], c[1]), c[2]);

        let n_lt0 = vcltq_f32(n, zero);
        if vmaxvq_u32(n_lt0) != 0 {
            let denom = vsubq_f32(l, n);
            let d_pos = vcgtq_f32(denom, zero);
            let safe_d = vbslq_f32(d_pos, denom, one);
            for ch in &mut c {
                let adj = vaddq_f32(l, vdivq_f32(vmulq_f32(vsubq_f32(*ch, l), l), safe_d));
                *ch = vbslq_f32(n_lt0, vbslq_f32(d_pos, adj, zero), *ch);
            }
        }

        let x_gt1 = vcgtq_f32(x, one);
        if vmaxvq_u32(x_gt1) != 0 {
            let denom = vsubq_f32(x, l);
            let d_pos = vcgtq_f32(denom, zero);
            let safe_d = vbslq_f32(d_pos, denom, one);
            let one_m_l = vsubq_f32(one, l);
            for ch in &mut c {
                let adj = vaddq_f32(l, vdivq_f32(vmulq_f32(vsubq_f32(*ch, l), one_m_l), safe_d));
                *ch = vbslq_f32(x_gt1, vbslq_f32(d_pos, adj, one), *ch);
            }
        }

        [
            clamp01_pos_x4(c[0]),
            clamp01_pos_x4(c[1]),
            clamp01_pos_x4(c[2]),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn w3c_set_lum_x4(c: [float32x4_t; 3], l: float32x4_t) -> [float32x4_t; 3] {
        let d = vsubq_f32(l, w3c_lum_x4(c));
        w3c_clip_color_x4([vaddq_f32(c[0], d), vaddq_f32(c[1], d), vaddq_f32(c[2], d)])
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn w3c_set_sat_ch_x4(
        v: float32x4_t,
        mn: float32x4_t,
        mx: float32x4_t,
        safe_span: float32x4_t,
        s: float32x4_t,
        active: uint32x4_t,
    ) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let mid = vdivq_f32(vmulq_f32(vsubq_f32(v, mn), s), safe_span);
        let r = vbslq_f32(vceqq_f32(v, mx), s, mid);
        let r = vbslq_f32(vceqq_f32(v, mn), zero, r);
        vbslq_f32(active, r, zero)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn w3c_set_sat_x4(c: [float32x4_t; 3], s: float32x4_t) -> [float32x4_t; 3] {
        let mn = min2_x4(min2_x4(c[0], c[1]), c[2]);
        let mx = max2_x4(max2_x4(c[0], c[1]), c[2]);
        let active = vcgtq_f32(mx, mn);
        let safe_span = vbslq_f32(active, vsubq_f32(mx, mn), vdupq_n_f32(1.0));
        [
            w3c_set_sat_ch_x4(c[0], mn, mx, safe_span, s, active),
            w3c_set_sat_ch_x4(c[1], mn, mx, safe_span, s, active),
            w3c_set_sat_ch_x4(c[2], mn, mx, safe_span, s, active),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn blend_sep_ch_x4<const MODE: u8>(b: float32x4_t, s: float32x4_t) -> float32x4_t {
        let one = vdupq_n_f32(1.0);
        match MODE {
            0 => s,
            1 => vmulq_f32(b, s),
            2 => screen_x4(b, s),
            3 => hard_light_x4(s, b),
            4 => min2_x4(b, s),
            5 => max2_x4(b, s),
            6 => color_dodge_x4(b, s),
            7 => color_burn_x4(b, s),
            8 => hard_light_x4(b, s),
            9 => soft_light_x4(b, s),
            10 => abs_x4(vsubq_f32(b, s)),
            11 => clamp01_pos_x4(vsubq_f32(
                vaddq_f32(b, s),
                vmulq_f32(vmulq_n_f32(b, 2.0), s),
            )),
            12 => clamp01_pos_x4(vaddq_f32(b, s)),
            13 => clamp01_pos_x4(vsubq_f32(vaddq_f32(b, s), one)),
            14 => vivid_light_x4(b, s),
            15 => clamp01_pos_x4(vaddq_f32(b, vsubq_f32(vmulq_n_f32(s, 2.0), one))),
            16 => pin_light_x4(b, s),
            17 => vbslq_f32(vcgeq_f32(vaddq_f32(b, s), one), one, vdupq_n_f32(0.0)),
            18 => clamp01_pos_x4(vsubq_f32(b, s)),
            _ => divide_x4(b, s),
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn blend_rgb_x4<const MODE: u8>(
        cb: [float32x4_t; 3],
        cs: [float32x4_t; 3],
    ) -> [float32x4_t; 3] {
        match MODE {
            20 => w3c_set_lum_x4(w3c_set_sat_x4(cs, w3c_sat_x4(cb)), w3c_lum_x4(cb)),
            21 => w3c_set_lum_x4(w3c_set_sat_x4(cb, w3c_sat_x4(cs)), w3c_lum_x4(cb)),
            22 => w3c_set_lum_x4(cs, w3c_lum_x4(cb)),
            23 => w3c_set_lum_x4(cb, w3c_lum_x4(cs)),
            _ => [
                blend_sep_ch_x4::<MODE>(cb[0], cs[0]),
                blend_sep_ch_x4::<MODE>(cb[1], cs[1]),
                blend_sep_ch_x4::<MODE>(cb[2], cs[2]),
            ],
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn blend_chunk_x4<const MODE: u8>(
        d_chunk: &mut [[f32; 4]; 4],
        s_chunk: &[[f32; 4]; 4],
        eff: float32x4_t,
        eff_pos: uint32x4_t,
        alpha: crate::SimdBlendAlpha,
    ) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        // SAFETY: `s_chunk` holds 16 aligned readable `f32`s.
        let s_soa = unsafe { vld4q_f32(s_chunk.as_ptr().cast::<f32>()) };

        if alpha == crate::SimdBlendAlpha::Opaque {
            // SAFETY: `d_chunk` holds 16 aligned readable `f32`s.
            let d_soa = unsafe { vld4q_f32(d_chunk.as_ptr().cast::<f32>()) };
            let cb = [
                sanitize_unit_x4(d_soa.0),
                sanitize_unit_x4(d_soa.1),
                sanitize_unit_x4(d_soa.2),
            ];
            let cs = [
                sanitize_unit_x4(s_soa.0),
                sanitize_unit_x4(s_soa.1),
                sanitize_unit_x4(s_soa.2),
            ];
            let bm = blend_rgb_x4::<MODE>(cb, cs);
            let inv = vsubq_f32(one, eff);
            let o0 = clamp01_pos_x4(vaddq_f32(vmulq_f32(inv, cb[0]), vmulq_f32(eff, bm[0])));
            let o1 = clamp01_pos_x4(vaddq_f32(vmulq_f32(inv, cb[1]), vmulq_f32(eff, bm[1])));
            let o2 = clamp01_pos_x4(vaddq_f32(vmulq_f32(inv, cb[2]), vmulq_f32(eff, bm[2])));
            // SAFETY: `d_chunk` holds 16 aligned writable `f32`s.
            unsafe {
                vst4q_f32(
                    d_chunk.as_mut_ptr().cast::<f32>(),
                    float32x4x4_t(
                        vbslq_f32(eff_pos, o0, d_soa.0),
                        vbslq_f32(eff_pos, o1, d_soa.1),
                        vbslq_f32(eff_pos, o2, d_soa.2),
                        vbslq_f32(eff_pos, one, d_soa.3),
                    ),
                );
            }
            return;
        }

        let as_raw = sanitize_unit_x4(s_soa.3);
        let as_eff = vmulq_f32(as_raw, eff);
        let active = vcgtq_f32(as_eff, zero);
        if vmaxvq_u32(active) == 0 {
            return;
        }

        // SAFETY: `d_chunk` holds 16 aligned readable `f32`s.
        let d_soa = unsafe { vld4q_f32(d_chunk.as_ptr().cast::<f32>()) };
        let ab = sanitize_unit_x4(d_soa.3);
        let mut cb = [
            sanitize_unit_x4(d_soa.0),
            sanitize_unit_x4(d_soa.1),
            sanitize_unit_x4(d_soa.2),
        ];
        let mut cs = [
            sanitize_unit_x4(s_soa.0),
            sanitize_unit_x4(s_soa.1),
            sanitize_unit_x4(s_soa.2),
        ];
        if alpha == crate::SimdBlendAlpha::Premultiplied {
            if vminvq_u32(vceqq_f32(ab, one)) == 0 {
                let ab_pos = vcgtq_f32(ab, zero);
                let safe_ab = vbslq_f32(ab_pos, ab, one);
                cb = [
                    vbslq_f32(ab_pos, clamp01_pos_x4(vdivq_f32(cb[0], safe_ab)), zero),
                    vbslq_f32(ab_pos, clamp01_pos_x4(vdivq_f32(cb[1], safe_ab)), zero),
                    vbslq_f32(ab_pos, clamp01_pos_x4(vdivq_f32(cb[2], safe_ab)), zero),
                ];
            }
            if vminvq_u32(vceqq_f32(as_raw, one)) == 0 {
                let as_pos = vcgtq_f32(as_raw, zero);
                let safe_as = vbslq_f32(as_pos, as_raw, one);
                cs = [
                    clamp01_pos_x4(vdivq_f32(cs[0], safe_as)),
                    clamp01_pos_x4(vdivq_f32(cs[1], safe_as)),
                    clamp01_pos_x4(vdivq_f32(cs[2], safe_as)),
                ];
            }
        }

        let bm = blend_rgb_x4::<MODE>(cb, cs);
        let inv_ab = vsubq_f32(one, ab);
        let inv_as = vsubq_f32(one, as_eff);
        let w_b = vmulq_f32(inv_as, ab);
        let w_s = vmulq_f32(as_eff, inv_ab);
        let w_m = vmulq_f32(as_eff, ab);
        let ao = clamp01_pos_x4(vaddq_f32(as_eff, w_b));
        let p0 = vaddq_f32(
            vaddq_f32(vmulq_f32(w_b, cb[0]), vmulq_f32(w_s, cs[0])),
            vmulq_f32(w_m, bm[0]),
        );
        let p1 = vaddq_f32(
            vaddq_f32(vmulq_f32(w_b, cb[1]), vmulq_f32(w_s, cs[1])),
            vmulq_f32(w_m, bm[1]),
        );
        let p2 = vaddq_f32(
            vaddq_f32(vmulq_f32(w_b, cb[2]), vmulq_f32(w_s, cs[2])),
            vmulq_f32(w_m, bm[2]),
        );

        let (o0, o1, o2, oa) = if alpha == crate::SimdBlendAlpha::Premultiplied {
            (
                min2_x4(clamp01_pos_x4(p0), ao),
                min2_x4(clamp01_pos_x4(p1), ao),
                min2_x4(clamp01_pos_x4(p2), ao),
                ao,
            )
        } else if vminvq_u32(vceqq_f32(ao, one)) != 0 {
            (
                clamp01_pos_x4(p0),
                clamp01_pos_x4(p1),
                clamp01_pos_x4(p2),
                ao,
            )
        } else {
            let ao_pos = vcgtq_f32(ao, zero);
            let safe_ao = vbslq_f32(ao_pos, ao, one);
            (
                vbslq_f32(ao_pos, clamp01_pos_x4(vdivq_f32(p0, safe_ao)), zero),
                vbslq_f32(ao_pos, clamp01_pos_x4(vdivq_f32(p1, safe_ao)), zero),
                vbslq_f32(ao_pos, clamp01_pos_x4(vdivq_f32(p2, safe_ao)), zero),
                vbslq_f32(ao_pos, ao, zero),
            )
        };

        // SAFETY: `d_chunk` holds 16 aligned writable `f32`s.
        unsafe {
            vst4q_f32(
                d_chunk.as_mut_ptr().cast::<f32>(),
                float32x4x4_t(
                    vbslq_f32(active, o0, d_soa.0),
                    vbslq_f32(active, o1, d_soa.1),
                    vbslq_f32(active, o2, d_soa.2),
                    vbslq_f32(active, oa, d_soa.3),
                ),
            );
        }
    }

    #[target_feature(enable = "neon")]
    fn blend_loop_x4<const MODE: u8>(
        d_chunks: &mut [[[f32; 4]; 4]],
        s_chunks: &[[[f32; 4]; 4]],
        m_chunks: Option<&[[f32; 4]]>,
        op: f32,
        alpha: crate::SimdBlendAlpha,
    ) {
        let op_v = vdupq_n_f32(op);
        let zero = vdupq_n_f32(0.0);
        match m_chunks {
            Some(mc) => {
                for ((dc, sc), m) in d_chunks.iter_mut().zip(s_chunks.iter()).zip(mc.iter()) {
                    // SAFETY: `m` holds 4 aligned readable `f32`s.
                    let mv = unsafe { vld1q_f32(m.as_ptr()) };
                    let eff = vmulq_f32(op_v, sanitize_unit_x4(mv));
                    let eff_pos = vcgtq_f32(eff, zero);
                    if vmaxvq_u32(eff_pos) == 0 {
                        continue;
                    }
                    blend_chunk_x4::<MODE>(dc, sc, eff, eff_pos, alpha);
                }
            }
            None => {
                let all_on = vdupq_n_u32(0xffff_ffff);
                for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                    blend_chunk_x4::<MODE>(dc, sc, op_v, all_on, alpha);
                }
            }
        }
    }

    /// NEON implementation of [`crate::blend_mode_rgba_f32`].
    ///
    /// # Safety
    /// Caller must ensure NEON is supported.
    #[target_feature(enable = "neon")]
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
        let (dc, d_tail) = dst[..n].as_chunks_mut::<4>();
        let (sc, s_tail) = src[..n].as_chunks::<4>();
        let (mc, m_tail) = match mask {
            Some(m) => {
                let (c, t) = m[..n].as_chunks::<4>();
                (Some(c), Some(t))
            }
            None => (None, None),
        };
        let a = params.alpha;
        match params.mode {
            M::Normal => blend_loop_x4::<0>(dc, sc, mc, op, a),
            M::Multiply => blend_loop_x4::<1>(dc, sc, mc, op, a),
            M::Screen => blend_loop_x4::<2>(dc, sc, mc, op, a),
            M::Overlay => blend_loop_x4::<3>(dc, sc, mc, op, a),
            M::Darken => blend_loop_x4::<4>(dc, sc, mc, op, a),
            M::Lighten => blend_loop_x4::<5>(dc, sc, mc, op, a),
            M::ColorDodge => blend_loop_x4::<6>(dc, sc, mc, op, a),
            M::ColorBurn => blend_loop_x4::<7>(dc, sc, mc, op, a),
            M::HardLight => blend_loop_x4::<8>(dc, sc, mc, op, a),
            M::SoftLight => blend_loop_x4::<9>(dc, sc, mc, op, a),
            M::Difference => blend_loop_x4::<10>(dc, sc, mc, op, a),
            M::Exclusion => blend_loop_x4::<11>(dc, sc, mc, op, a),
            M::LinearDodge => blend_loop_x4::<12>(dc, sc, mc, op, a),
            M::LinearBurn => blend_loop_x4::<13>(dc, sc, mc, op, a),
            M::VividLight => blend_loop_x4::<14>(dc, sc, mc, op, a),
            M::LinearLight => blend_loop_x4::<15>(dc, sc, mc, op, a),
            M::PinLight => blend_loop_x4::<16>(dc, sc, mc, op, a),
            M::HardMix => blend_loop_x4::<17>(dc, sc, mc, op, a),
            M::Subtract => blend_loop_x4::<18>(dc, sc, mc, op, a),
            M::Divide => blend_loop_x4::<19>(dc, sc, mc, op, a),
            M::Hue => blend_loop_x4::<20>(dc, sc, mc, op, a),
            M::Saturation => blend_loop_x4::<21>(dc, sc, mc, op, a),
            M::Color => blend_loop_x4::<22>(dc, sc, mc, op, a),
            M::Luminosity => blend_loop_x4::<23>(dc, sc, mc, op, a),
        }
        if !d_tail.is_empty() {
            scalar::blend_mode_rgba_f32(d_tail, s_tail, m_tail, params);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn mask_falloff_x4(
        coord: float32x4_t,
        edge0: float32x4_t,
        inv_f: float32x4_t,
        feathered: bool,
        smoothstep: bool,
        invert: bool,
    ) -> float32x4_t {
        let one = vdupq_n_f32(1.0);
        let f = if feathered {
            let t = vmulq_f32(vsubq_f32(coord, edge0), inv_f);
            if smoothstep {
                smoothstep01_x4(t)
            } else {
                clamp01_pos_x4(t)
            }
        } else {
            vbslq_f32(vcleq_f32(coord, edge0), vdupq_n_f32(0.0), one)
        };
        if invert { f } else { vsubq_f32(one, f) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn mask_ramp_out_x4(
        dist: float32x4_t,
        tol: float32x4_t,
        inv_s: float32x4_t,
        feathered: bool,
    ) -> float32x4_t {
        let one = vdupq_n_f32(1.0);
        if feathered {
            vsubq_f32(one, smoothstep01_x4(vmulq_f32(vsubq_f32(dist, tol), inv_s)))
        } else {
            vbslq_f32(vcleq_f32(dist, tol), one, vdupq_n_f32(0.0))
        }
    }

    /// NEON implementation of [`crate::mask_eval_f32`].
    ///
    /// # Safety
    /// Caller must ensure NEON is supported.
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mask_eval_f32(out: &mut [f32], params: &crate::SimdMaskParams<'_>) {
        const LANES: [i32; 4] = [0, 1, 2, 3];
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
                let (chunks, tail) = out.as_chunks_mut::<4>();
                let done = chunks.len() * 4;
                let half = vdupq_n_f32(0.5);
                let sx = vdupq_n_f32(start_x);
                let dx_v = vdupq_n_f32(dir_x);
                let y_term = vdupq_n_f32((((y as f32) + 0.5) - start_y) * dir_y);
                let e0 = vdupq_n_f32(edge0);
                let feathered = inv_feather.is_finite() && inv_feather > 0.0;
                let inv_f = vdupq_n_f32(inv_feather);
                // SAFETY: `LANES` holds 4 aligned readable `i32`s.
                let iota = unsafe { vld1q_s32(LANES.as_ptr()) };
                let mut xi = vaddq_s32(vdupq_n_s32(x0 as i32), iota);
                let step = vdupq_n_s32(4);
                for chunk in chunks {
                    let px = vaddq_f32(vcvtq_f32_s32(xi), half);
                    let t = vaddq_f32(vmulq_f32(vsubq_f32(px, sx), dx_v), y_term);
                    let v = mask_falloff_x4(t, e0, inv_f, feathered, smoothstep, invert);
                    // SAFETY: `chunk` holds 4 aligned writable `f32`s.
                    unsafe { vst1q_f32(chunk.as_mut_ptr(), v) };
                    xi = vaddq_s32(xi, step);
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
                let (chunks, tail) = out.as_chunks_mut::<4>();
                let done = chunks.len() * 4;
                let half = vdupq_n_f32(0.5);
                let cx = vdupq_n_f32(center_x);
                let dy = ((y as f32) + 0.5) - center_y;
                let m00_v = vdupq_n_f32(m00);
                let m10_v = vdupq_n_f32(m10);
                let uy = vdupq_n_f32(dy * m01);
                let vy = vdupq_n_f32(dy * m11);
                let inner_v = vdupq_n_f32(inner);
                let feathered = inv_feather.is_finite() && inv_feather > 0.0;
                let inv_f = vdupq_n_f32(inv_feather);
                // SAFETY: `LANES` holds 4 aligned readable `i32`s.
                let iota = unsafe { vld1q_s32(LANES.as_ptr()) };
                let mut xi = vaddq_s32(vdupq_n_s32(x0 as i32), iota);
                let step = vdupq_n_s32(4);
                for chunk in chunks {
                    let dx = vsubq_f32(vaddq_f32(vcvtq_f32_s32(xi), half), cx);
                    let u = vaddq_f32(vmulq_f32(dx, m00_v), uy);
                    let v = vaddq_f32(vmulq_f32(dx, m10_v), vy);
                    let r = vsqrtq_f32(vaddq_f32(vmulq_f32(u, u), vmulq_f32(v, v)));
                    let out_v = mask_falloff_x4(r, inner_v, inv_f, feathered, smoothstep, invert);
                    // SAFETY: `chunk` holds 4 aligned writable `f32`s.
                    unsafe { vst1q_f32(chunk.as_mut_ptr(), out_v) };
                    xi = vaddq_s32(xi, step);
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
                let (o_chunks, o_tail) = out[..n].as_chunks_mut::<4>();
                let (s_chunks, s_tail) = rgba[..n].as_chunks::<4>();
                let lo_v = vdupq_n_f32(lo);
                let hi_v = vdupq_n_f32(hi);
                let feathered = inv_feather.is_finite() && inv_feather > 0.0;
                let inv_f = vdupq_n_f32(inv_feather);
                let one = vdupq_n_f32(1.0);
                let zero = vdupq_n_f32(0.0);
                for (oc, sc) in o_chunks.iter_mut().zip(s_chunks.iter()) {
                    // SAFETY: `sc` holds 16 aligned readable `f32`s.
                    let soa = unsafe { vld4q_f32(sc.as_ptr().cast::<f32>()) };
                    let y = max0_pos_x4(clamp_finite_x4(blend3_x4(
                        sanitize_finite_x4(soa.0),
                        sanitize_finite_x4(soa.1),
                        sanitize_finite_x4(soa.2),
                        GRADE_LUMA_R,
                        GRADE_LUMA_G,
                        GRADE_LUMA_B,
                    )));
                    let v = if feathered {
                        let w_lo =
                            vsubq_f32(one, smoothstep01_x4(vmulq_f32(vsubq_f32(lo_v, y), inv_f)));
                        let w_hi =
                            vsubq_f32(one, smoothstep01_x4(vmulq_f32(vsubq_f32(y, hi_v), inv_f)));
                        vmulq_f32(w_lo, w_hi)
                    } else {
                        let inside = vandq_u32(vcgeq_f32(y, lo_v), vcleq_f32(y, hi_v));
                        vbslq_f32(inside, one, zero)
                    };
                    let out_v = if invert { vsubq_f32(one, v) } else { v };
                    // SAFETY: `oc` holds 4 aligned writable `f32`s.
                    unsafe { vst1q_f32(oc.as_mut_ptr(), out_v) };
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
                let (o_chunks, o_tail) = out[..n].as_chunks_mut::<4>();
                let (s_chunks, s_tail) = rgba[..n].as_chunks::<4>();
                let tl = vdupq_n_f32(target_l);
                let ta = vdupq_n_f32(target_a);
                let tb = vdupq_n_f32(target_b);
                let tc = vdupq_n_f32(target_chroma);
                let toct = vdupq_n_f32(target_oct);
                let dtol = vdupq_n_f32(dist_tol);
                let ctol = vdupq_n_f32(chroma_tol);
                let htol = vdupq_n_f32(hue_tol_oct);
                let s_feath = inv_smooth.is_finite() && inv_smooth > 0.0;
                let h_feath = inv_hue_smooth_oct.is_finite() && inv_hue_smooth_oct > 0.0;
                let inv_s = vdupq_n_f32(inv_smooth);
                let inv_hs = vdupq_n_f32(inv_hue_smooth_oct);
                let one = vdupq_n_f32(1.0);
                let zero = vdupq_n_f32(0.0);
                let four = vdupq_n_f32(4.0);
                let eight = vdupq_n_f32(8.0);
                let eps = vdupq_n_f32(GRADE_HUE_NEUTRAL_EPS);
                for (oc, sc) in o_chunks.iter_mut().zip(s_chunks.iter()) {
                    // SAFETY: `sc` holds 16 aligned readable `f32`s.
                    let soa = unsafe { vld4q_f32(sc.as_ptr().cast::<f32>()) };
                    let [ok_l, ok_a, ok_b] = linear_srgb_to_oklab_x4([
                        sanitize_finite_x4(soa.0),
                        sanitize_finite_x4(soa.1),
                        sanitize_finite_x4(soa.2),
                    ]);
                    let dl = vsubq_f32(ok_l, tl);
                    let da = vsubq_f32(ok_a, ta);
                    let db = vsubq_f32(ok_b, tb);
                    let dist = vsqrtq_f32(vaddq_f32(
                        vaddq_f32(vmulq_f32(dl, dl), vmulq_f32(da, da)),
                        vmulq_f32(db, db),
                    ));
                    let chroma =
                        vsqrtq_f32(vaddq_f32(vmulq_f32(ok_a, ok_a), vmulq_f32(ok_b, ok_b)));
                    let dc = abs_x4(vsubq_f32(chroma, tc));
                    let w_dist = mask_ramp_out_x4(dist, dtol, inv_s, s_feath);
                    let w_chroma = mask_ramp_out_x4(dc, ctol, inv_s, s_feath);
                    let w_hue = if use_hue {
                        let oct = atan2_octants_x4(ok_b, ok_a);
                        let raw = abs_x4(vsubq_f32(oct, toct));
                        let dh = vbslq_f32(vcgtq_f32(raw, four), vsubq_f32(eight, raw), raw);
                        let wh = mask_ramp_out_x4(dh, htol, inv_hs, h_feath);
                        vbslq_f32(vcgtq_f32(chroma, eps), wh, zero)
                    } else {
                        one
                    };
                    let v = vmulq_f32(vmulq_f32(w_dist, w_chroma), w_hue);
                    let out_v = if invert { vsubq_f32(one, v) } else { v };
                    // SAFETY: `oc` holds 4 aligned writable `f32`s.
                    unsafe { vst1q_f32(oc.as_mut_ptr(), out_v) };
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

/// Strictly FMA-free NEON spatial row kernels (0-ULP bit-exact with `scalar`).
pub(crate) mod spatial_fx_kernels {
    use core::arch::aarch64::{
        float32x4_t, vaddq_f32, vandq_u32, vcgtq_u32, vcleq_u32, vcopyq_laneq_f32, vdupq_n_f32,
        vdupq_n_u32, vld1q_f32, vmaxq_f32, vminq_f32, vmulq_f32, vreinterpretq_f32_u32,
        vreinterpretq_u32_f32, vst1q_f32,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_px(px: &[f32; 4]) -> float32x4_t {
        // SAFETY: `px` is a valid aligned reference to 4 contiguous `f32`s (16 bytes).
        unsafe { vld1q_f32(px.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn store_px(px: &mut [f32; 4], v: float32x4_t) {
        // SAFETY: `px` is a valid exclusive aligned reference to 4 contiguous `f32`s (16 bytes).
        unsafe { vst1q_f32(px.as_mut_ptr(), v) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn canon_finite_x4(v: float32x4_t) -> float32x4_t {
        let bits = vreinterpretq_u32_f32(v);
        let abs = vandq_u32(bits, vdupq_n_u32(0x7fff_ffff));
        let fin = vcleq_u32(abs, vdupq_n_u32(0x7f7f_ffff));
        let nz = vcgtq_u32(abs, vdupq_n_u32(0));
        vreinterpretq_f32_u32(vandq_u32(bits, vandq_u32(fin, nz)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn cs_x4(a: float32x4_t, b: float32x4_t) -> (float32x4_t, float32x4_t) {
        (vminq_f32(a, b), vmaxq_f32(a, b))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn accum_sym_x4(
        acc: float32x4_t,
        lo: float32x4_t,
        hi: float32x4_t,
        w: float32x4_t,
    ) -> float32x4_t {
        vaddq_f32(acc, vmulq_f32(vaddq_f32(lo, hi), w))
    }

    #[target_feature(enable = "neon")]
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
        let vw0 = vdupq_n_f32(w0);
        let (dst_quads, dst_tail) = dst[..n].as_chunks_mut::<4>();
        for (qi, out_q) in dst_quads.iter_mut().enumerate() {
            let x = qi * 4;
            let cq = &padded_src[x + r..x + r + 4];
            let mut a0 = vmulq_f32(load_px(&cq[0]), vw0);
            let mut a1 = vmulq_f32(load_px(&cq[1]), vw0);
            let mut a2 = vmulq_f32(load_px(&cq[2]), vw0);
            let mut a3 = vmulq_f32(load_px(&cq[3]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = vdupq_n_f32(w);
                let lq = &padded_src[x + r - d..x + r - d + 4];
                let hq = &padded_src[x + r + d..x + r + d + 4];
                a0 = accum_sym_x4(a0, load_px(&lq[0]), load_px(&hq[0]), vw);
                a1 = accum_sym_x4(a1, load_px(&lq[1]), load_px(&hq[1]), vw);
                a2 = accum_sym_x4(a2, load_px(&lq[2]), load_px(&hq[2]), vw);
                a3 = accum_sym_x4(a3, load_px(&lq[3]), load_px(&hq[3]), vw);
            }
            store_px(&mut out_q[0], a0);
            store_px(&mut out_q[1], a1);
            store_px(&mut out_q[2], a2);
            store_px(&mut out_q[3], a3);
        }
        let done = dst_quads.len() * 4;
        for (i, out_p) in dst_tail.iter_mut().enumerate() {
            let x = done + i;
            let win = &padded_src[x..x + span + 1];
            let mut acc = vmulq_f32(load_px(&win[r]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = vdupq_n_f32(w);
                acc = accum_sym_x4(acc, load_px(&win[r - d]), load_px(&win[r + d]), vw);
            }
            store_px(out_p, acc);
        }
    }

    #[target_feature(enable = "neon")]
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
        let vw0 = vdupq_n_f32(w0);
        let (dst_quads, dst_tail) = dst[..n].as_chunks_mut::<4>();
        for (qi, out_q) in dst_quads.iter_mut().enumerate() {
            let x = qi * 4;
            let co = r * stride + x;
            let cq = &rows[co..co + 4];
            let mut a0 = vmulq_f32(load_px(&cq[0]), vw0);
            let mut a1 = vmulq_f32(load_px(&cq[1]), vw0);
            let mut a2 = vmulq_f32(load_px(&cq[2]), vw0);
            let mut a3 = vmulq_f32(load_px(&cq[3]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = vdupq_n_f32(w);
                let lo_o = (r - d) * stride + x;
                let hi_o = (r + d) * stride + x;
                let lq = &rows[lo_o..lo_o + 4];
                let hq = &rows[hi_o..hi_o + 4];
                a0 = accum_sym_x4(a0, load_px(&lq[0]), load_px(&hq[0]), vw);
                a1 = accum_sym_x4(a1, load_px(&lq[1]), load_px(&hq[1]), vw);
                a2 = accum_sym_x4(a2, load_px(&lq[2]), load_px(&hq[2]), vw);
                a3 = accum_sym_x4(a3, load_px(&lq[3]), load_px(&hq[3]), vw);
            }
            store_px(&mut out_q[0], a0);
            store_px(&mut out_q[1], a1);
            store_px(&mut out_q[2], a2);
            store_px(&mut out_q[3], a3);
        }
        let done = dst_quads.len() * 4;
        for (i, out_p) in dst_tail.iter_mut().enumerate() {
            let x = done + i;
            let mut acc = vmulq_f32(load_px(&rows[r * stride + x]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = vdupq_n_f32(w);
                acc = accum_sym_x4(
                    acc,
                    load_px(&rows[(r - d) * stride + x]),
                    load_px(&rows[(r + d) * stride + x]),
                    vw,
                );
            }
            store_px(out_p, acc);
        }
    }

    #[target_feature(enable = "neon")]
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
        for (x, out_p) in dst[..n].iter_mut().enumerate() {
            let w0 = &r0[x..x + 3];
            let w1 = &r1[x..x + 3];
            let w2 = &r2[x..x + 3];
            let center_raw = load_px(&w1[1]);

            let (a0, a1) = cs_x4(
                canon_finite_x4(load_px(&w0[0])),
                canon_finite_x4(load_px(&w0[1])),
            );
            let (a1, a2) = cs_x4(a1, canon_finite_x4(load_px(&w0[2])));
            let (a0, a1) = cs_x4(a0, a1);

            let (b0, b1) = cs_x4(
                canon_finite_x4(load_px(&w1[0])),
                canon_finite_x4(center_raw),
            );
            let (b1, b2) = cs_x4(b1, canon_finite_x4(load_px(&w1[2])));
            let (b0, b1) = cs_x4(b0, b1);

            let (c0, c1) = cs_x4(
                canon_finite_x4(load_px(&w2[0])),
                canon_finite_x4(load_px(&w2[1])),
            );
            let (c1, c2) = cs_x4(c1, canon_finite_x4(load_px(&w2[2])));
            let (c0, c1) = cs_x4(c0, c1);

            let m0 = vmaxq_f32(vmaxq_f32(a0, b0), c0);
            let m2 = vminq_f32(vminq_f32(a2, b2), c2);
            let (d0, d1) = cs_x4(a1, b1);
            let d1 = vminq_f32(d1, c1);
            let m1 = vmaxq_f32(d0, d1);

            let (e0, e1) = cs_x4(m0, m1);
            let e1 = vminq_f32(e1, m2);
            let med = vmaxq_f32(e0, e1);
            store_px(out_p, vcopyq_laneq_f32::<3, 3>(med, center_raw));
        }
    }
}

/// Strictly FMA-free NEON vector dot-product kernels (0-ULP bit-exact with `scalar`).
pub(crate) mod vector_kernels {
    use core::arch::aarch64::{
        float32x4_t, vaddq_f32, vdupq_n_f32, vgetq_lane_f32, vld1q_f32, vmulq_f32,
    };

    use crate::scalar::dot_canon_nan;

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_f32x8(chunk: &[f32; 8]) -> (float32x4_t, float32x4_t) {
        let ptr = chunk.as_ptr();
        // SAFETY: `chunk` references 8 contiguous 4-byte-aligned `f32`s (32 bytes),
        // so `ptr` and `ptr.add(4)` each cover 4 in-bounds `f32`s.
        unsafe { (vld1q_f32(ptr), vld1q_f32(ptr.add(4))) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn load_f32x16(chunk: &[f32; 16]) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        let ptr = chunk.as_ptr();
        // SAFETY: `chunk` references 16 contiguous 4-byte-aligned `f32`s (64 bytes),
        // so offsets 0, 4, 8, and 12 each cover 4 in-bounds `f32`s.
        unsafe {
            (
                vld1q_f32(ptr),
                vld1q_f32(ptr.add(4)),
                vld1q_f32(ptr.add(8)),
                vld1q_f32(ptr.add(12)),
            )
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn finish_dot_x8(s0: float32x4_t, s1: float32x4_t, a_tail: &[f32], b_tail: &[f32]) -> f32 {
        let s = vaddq_f32(s0, s1);
        let mut sum = (vgetq_lane_f32::<0>(s) + vgetq_lane_f32::<1>(s))
            + (vgetq_lane_f32::<2>(s) + vgetq_lane_f32::<3>(s));
        for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
            sum += x * y;
        }
        dot_canon_nan(sum)
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (a16, a_rem) = a[..n].as_chunks::<16>();
        let (b16, b_rem) = b[..n].as_chunks::<16>();

        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);

        for (x, y) in a16.iter().zip(b16.iter()) {
            let (x0, x1, x2, x3) = load_f32x16(x);
            let (y0, y1, y2, y3) = load_f32x16(y);
            acc0 = vaddq_f32(acc0, vmulq_f32(x0, y0));
            acc1 = vaddq_f32(acc1, vmulq_f32(x1, y1));
            acc2 = vaddq_f32(acc2, vmulq_f32(x2, y2));
            acc3 = vaddq_f32(acc3, vmulq_f32(x3, y3));
        }

        let mut s0 = vaddq_f32(acc0, acc2);
        let mut s1 = vaddq_f32(acc1, acc3);
        let (a8, a_tail) = a_rem.as_chunks::<8>();
        let (b8, b_tail) = b_rem.as_chunks::<8>();
        if let (Some(x), Some(y)) = (a8.first(), b8.first()) {
            let (x0, x1) = load_f32x8(x);
            let (y0, y1) = load_f32x8(y);
            s0 = vaddq_f32(s0, vmulq_f32(x0, y0));
            s1 = vaddq_f32(s1, vmulq_f32(x1, y1));
        }
        finish_dot_x8(s0, s1, a_tail, b_tail)
    }

    #[target_feature(enable = "neon")]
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

        let (out2, out_tail) = out[..rows].as_chunks_mut::<2>();
        let stride2 = dim * 2;
        for (gi, dst2) in out2.iter_mut().enumerate() {
            let base = gi * stride2;
            let (r0_16, r0_rem) = matrix[base..base + dim].as_chunks::<16>();
            let (r1_16, r1_rem) = matrix[base + dim..base + stride2].as_chunks::<16>();

            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a03 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);

            for i in 0..n16 {
                let (q0, q1, q2, q3) = load_f32x16(&q16[i]);
                let (x00, x01, x02, x03) = load_f32x16(&r0_16[i]);
                let (x10, x11, x12, x13) = load_f32x16(&r1_16[i]);
                a00 = vaddq_f32(a00, vmulq_f32(q0, x00));
                a01 = vaddq_f32(a01, vmulq_f32(q1, x01));
                a02 = vaddq_f32(a02, vmulq_f32(q2, x02));
                a03 = vaddq_f32(a03, vmulq_f32(q3, x03));
                a10 = vaddq_f32(a10, vmulq_f32(q0, x10));
                a11 = vaddq_f32(a11, vmulq_f32(q1, x11));
                a12 = vaddq_f32(a12, vmulq_f32(q2, x12));
                a13 = vaddq_f32(a13, vmulq_f32(q3, x13));
            }

            let mut s00 = vaddq_f32(a00, a02);
            let mut s01 = vaddq_f32(a01, a03);
            let mut s10 = vaddq_f32(a10, a12);
            let mut s11 = vaddq_f32(a11, a13);

            let (r0_8, r0_t) = r0_rem.as_chunks::<8>();
            let (r1_8, r1_t) = r1_rem.as_chunks::<8>();
            if let (Some((qv0, qv1)), Some(y0), Some(y1)) = (q8_first, r0_8.first(), r1_8.first()) {
                let (y00, y01) = load_f32x8(y0);
                let (y10, y11) = load_f32x8(y1);
                s00 = vaddq_f32(s00, vmulq_f32(qv0, y00));
                s01 = vaddq_f32(s01, vmulq_f32(qv1, y01));
                s10 = vaddq_f32(s10, vmulq_f32(qv0, y10));
                s11 = vaddq_f32(s11, vmulq_f32(qv1, y11));
            }

            dst2[0] = finish_dot_x8(s00, s01, q_tail, r0_t);
            dst2[1] = finish_dot_x8(s10, s11, q_tail, r1_t);
        }

        if let Some(dst) = out_tail.first_mut() {
            let start = out2.len() * stride2;
            // SAFETY: caller guarantees NEON is enabled (same `#[target_feature]`).
            *dst = unsafe { dot_f32(query, &matrix[start..start + dim]) };
        }
    }
}
