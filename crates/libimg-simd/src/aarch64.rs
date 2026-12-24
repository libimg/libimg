//! `aarch64` NEON 128-bit SIMD kernels.
//!
//! Callers verify runtime NEON availability via `std::arch::is_aarch64_feature_detected!("neon")`
//! before entering these `#[target_feature(enable = "neon")]` routines.

use core::arch::aarch64::*;

use crate::scalar::{self, INV_255, is_symmetric_odd};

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

    while i + 4 <= n {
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
    for i in 0..pixels.len() {
        // SAFETY: `i < pixels.len()`, so 4 `f32`s are in bounds at `ptr + i * 4`.
        unsafe {
            let p = ptr.add(i * 4);
            let v = vld1q_f32(p);
            let rgb = vfmaq_laneq_f32::<2>(
                vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(c0, v), c1, v),
                c2,
                v,
            );
            let out = vsetq_lane_f32::<3>(vgetq_lane_f32::<3>(v), rgb);
            vst1q_f32(p, out);
        }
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
    for i in 0..pixels.len() {
        // SAFETY: `i < pixels.len()`, so 4 `f32`s are in bounds at `ptr + i * 4`.
        unsafe {
            let p = ptr.add(i * 4);
            let v = vld1q_f32(p);
            let acc = vfmaq_laneq_f32::<0>(bv, c0, v);
            let acc = vfmaq_laneq_f32::<1>(acc, c1, v);
            let acc = vfmaq_laneq_f32::<2>(acc, c2, v);
            let acc = vfmaq_laneq_f32::<3>(acc, c3, v);
            vst1q_f32(p, acc);
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn masked_lerp_rgba_f32(dst: &mut [[f32; 4]], src: &[[f32; 4]], alpha: &[f32]) {
    let n = dst.len().min(src.len()).min(alpha.len());
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    let src_ptr = src.as_ptr().cast::<f32>();

    for (i, &av) in alpha[..n].iter().enumerate() {
        let a = vdupq_n_f32(av);
        // SAFETY: `i < n <= dst.len().min(src.len())`, so 4 `f32`s are in bounds at `i * 4`.
        unsafe {
            let dp = dst_ptr.add(i * 4);
            let sp = src_ptr.add(i * 4);
            let d = vld1q_f32(dp);
            let s = vld1q_f32(sp);
            let lerp = vfmaq_f32(d, a, vsubq_f32(s, d));
            let take_src = vcgeq_f32(a, one);
            // `vcgtq_f32(a, 0.0)` is all-1s iff `a > 0.0` (false on `<= 0.0` and NaN), so
            // `vbslq_f32(gt_zero, cand, d)` keeps `d` bit-identically on `a <= 0.0` and NaN.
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
        for x in left..interior_end {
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
        }
    } else {
        for x in left..interior_end {
            let mut acc = vdupq_n_f32(0.0);
            let base = x - left;
            for (ki, &wk) in kernel.iter().enumerate() {
                // SAFETY: `base + ki <= x + right < src_len`.
                let px = unsafe { vld1q_f32(src_ptr.add((base + ki) * 4)) };
                acc = vfmaq_n_f32(acc, px, wk);
            }
            // SAFETY: `x < interior_end <= n <= dst_row.len()`.
            unsafe { vst1q_f32(dst_ptr.add(x * 4), acc) };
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

    if is_symmetric_odd(kslice) {
        let mid = taps / 2;
        let cw = kslice[mid];
        for x in 0..n {
            let off = x * 4;
            // SAFETY: `x < n <= row.len()` for all rows and `n <= dst_row.len()`.
            unsafe {
                let mut acc =
                    vmulq_n_f32(vld1q_f32(src_rows[mid].as_ptr().cast::<f32>().add(off)), cw);
                for (k, &wk) in kslice[..mid].iter().enumerate() {
                    let sum = vaddq_f32(
                        vld1q_f32(src_rows[k].as_ptr().cast::<f32>().add(off)),
                        vld1q_f32(src_rows[taps - 1 - k].as_ptr().cast::<f32>().add(off)),
                    );
                    acc = vfmaq_n_f32(acc, sum, wk);
                }
                vst1q_f32(dst_ptr.add(off), acc);
            }
        }
    } else {
        for x in 0..n {
            let off = x * 4;
            let mut acc = vdupq_n_f32(0.0);
            for (k, &wk) in kslice.iter().enumerate() {
                // SAFETY: `x < n <= src_rows[k].len()`.
                let px = unsafe { vld1q_f32(src_rows[k].as_ptr().cast::<f32>().add(off)) };
                acc = vfmaq_n_f32(acc, px, wk);
            }
            // SAFETY: `x < n <= dst_row.len()`.
            unsafe { vst1q_f32(dst_ptr.add(off), acc) };
        }
    }
}
