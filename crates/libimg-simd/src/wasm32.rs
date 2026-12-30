//! `wasm32` WebAssembly `simd128` 128-bit SIMD kernels (compiled when `target_feature = "simd128"`).

use core::arch::wasm32::*;

use crate::scalar::{
    self, ADLER_MOD, ADLER_NMAX, INV_255, INV_SRGB_SLOPE, JPEG_F32_C2_NC6, JPEG_F32_C6,
    JPEG_F32_NC2_NC6, JPEG_F32_T0, JPEG_F32_T1, JPEG_F32_T2, JPEG_F32_T3, JPEG_F32_Z1, JPEG_F32_Z2,
    JPEG_F32_Z3, JPEG_F32_Z4, JPEG_F32_Z5, L2S_POLY, LINEAR_TO_SRGB_KNEE, S2L_POLY, SRGB_OFFSET,
    SRGB_SLOPE, SRGB_TO_LINEAR_KNEE, VP8_B_BIAS, VP8_COSPI8SQRT2MINUS1, VP8_G_BIAS, VP8_R_BIAS,
    VP8_SINPI8SQRT2, VP8_UB_COEFF, VP8_UG_COEFF, VP8_VG_COEFF, VP8_VR_COEFF, VP8_Y_COEFF,
    av1_rect_fits, is_symmetric_odd, paeth_predict, vp8_yuv_to_rgb_px,
};
use crate::{Av1SmoothMode, Av1Yuv8Params, SimdBorder};

/// Quantize 4 `f32` lanes into 4 `i32` lanes in `0..=255` with `[0.0, 1.0]` clamping,
/// `NaN -> 0`, and exact ties-away-from-zero rounding (`f32::round`).
#[inline]
fn quantize_unorm8_x4(v: v128) -> v128 {
    let zero = f32x4_splat(0.0);
    let one = f32x4_splat(1.0);
    let scale = f32x4_splat(255.0);
    let half = f32x4_splat(0.5);
    // `f32x4_pmax(0.0, v)` evaluates `0.0 < v ? v : 0.0`, mapping NaN and `<= 0.0` to `+0.0`.
    let clamped = f32x4_pmin(one, f32x4_pmax(zero, v));
    let scaled = f32x4_mul(clamped, scale);
    let floored = f32x4_floor(scaled);
    // Exact by Sterbenz's lemma for `scaled` in `[0.0, 255.0]`.
    let frac = f32x4_sub(scaled, floored);
    let round_up = f32x4_ge(frac, half);
    i32x4_sub(i32x4_trunc_sat_f32x4(floored), round_up)
}

#[inline]
pub(crate) fn rgba_u8_to_f32(src: &[u8], dst: &mut [[f32; 4]]) {
    let n = dst.len().min(src.len() / 4);
    let inv = f32x4_splat(INV_255);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    let mut i = 0usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= src.len() / 4` and `n <= dst.len()`, so 16 readable bytes exist
        // at `src_ptr + i * 4` and four 16-byte `v128` stores stay within `dst`.
        unsafe {
            let b = v128_load(src_ptr.add(i * 4).cast::<v128>());
            let lo16 = u16x8_extend_low_u8x16(b);
            let hi16 = u16x8_extend_high_u8x16(b);
            let out = dst_ptr.add(i * 4).cast::<v128>();
            v128_store(
                out,
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(lo16)), inv),
            );
            v128_store(
                out.add(1),
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(lo16)), inv),
            );
            v128_store(
                out.add(2),
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(hi16)), inv),
            );
            v128_store(
                out.add(3),
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(hi16)), inv),
            );
        }
        i += 4;
    }

    if i < n {
        scalar::rgba_u8_to_f32(&src[i * 4..n * 4], &mut dst[i..n]);
    }
}

#[inline]
pub(crate) fn rgb_u8_to_rgba_f32(src: &[u8], dst: &mut [[f32; 4]]) {
    let n = dst.len().min(src.len() / 3);
    let inv = f32x4_splat(INV_255);
    let shuf = i8x16(0, 1, 2, 16, 3, 4, 5, 16, 6, 7, 8, 16, 9, 10, 11, 16);
    let alpha_ff = u32x4_splat(0xFF00_0000);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr().cast::<f32>();
    let mut i = 0usize;

    // `i + 6 <= n` ensures `i * 3 + 16 <= n * 3 - 2 < n * 3 <= src.len()` (zero over-read).
    while i + 6 <= n {
        // SAFETY: `i * 3 + 16 <= n * 3 <= src.len()` and `i + 4 < n <= dst.len()`.
        unsafe {
            let raw = v128_load(src_ptr.add(i * 3).cast::<v128>());
            let rgba = v128_or(i8x16_swizzle(raw, shuf), alpha_ff);
            let lo16 = u16x8_extend_low_u8x16(rgba);
            let hi16 = u16x8_extend_high_u8x16(rgba);
            let out = dst_ptr.add(i * 4).cast::<v128>();
            v128_store(
                out,
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(lo16)), inv),
            );
            v128_store(
                out.add(1),
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(lo16)), inv),
            );
            v128_store(
                out.add(2),
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(hi16)), inv),
            );
            v128_store(
                out.add(3),
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(hi16)), inv),
            );
        }
        i += 4;
    }

    if i < n {
        scalar::rgb_u8_to_rgba_f32(&src[i * 3..n * 3], &mut dst[i..n]);
    }
}

#[inline]
pub(crate) fn rgba_f32_to_u8(src: &[[f32; 4]], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 4);
    let src_ptr = src.as_ptr().cast::<f32>();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= src.len()` and `n <= dst.len() / 4`, so four 16-byte loads and
        // one 16-byte store are in bounds at `i * 4`.
        unsafe {
            let inp = src_ptr.add(i * 4).cast::<v128>();
            let q0 = quantize_unorm8_x4(v128_load(inp));
            let q1 = quantize_unorm8_x4(v128_load(inp.add(1)));
            let q2 = quantize_unorm8_x4(v128_load(inp.add(2)));
            let q3 = quantize_unorm8_x4(v128_load(inp.add(3)));
            let p01 = i16x8_narrow_i32x4(q0, q1);
            let p23 = i16x8_narrow_i32x4(q2, q3);
            let bytes = u8x16_narrow_i16x8(p01, p23);
            v128_store(dst_ptr.add(i * 4).cast::<v128>(), bytes);
        }
        i += 4;
    }

    if i < n {
        scalar::rgba_f32_to_u8(&src[i..n], &mut dst[i * 4..n * 4]);
    }
}

#[inline]
pub(crate) fn rgba_f32_to_rgb_u8(src: &[[f32; 4]], dst: &mut [u8]) {
    let n = src.len().min(dst.len() / 3);
    let src_ptr = src.as_ptr().cast::<f32>();
    let dst_ptr = dst.as_mut_ptr();
    let shuf = i8x16(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 16, 16, 16);
    let mut i = 0usize;

    // `i + 6 <= n` guarantees `i * 3 + 16 <= n * 3 - 2 < n * 3 <= dst.len()`.
    while i + 6 <= n {
        // SAFETY: `i + 4 < n <= src.len()` and `i * 3 + 16 <= n * 3 <= dst.len()`.
        unsafe {
            let inp = src_ptr.add(i * 4).cast::<v128>();
            let q0 = quantize_unorm8_x4(v128_load(inp));
            let q1 = quantize_unorm8_x4(v128_load(inp.add(1)));
            let q2 = quantize_unorm8_x4(v128_load(inp.add(2)));
            let q3 = quantize_unorm8_x4(v128_load(inp.add(3)));
            let rgba = u8x16_narrow_i16x8(i16x8_narrow_i32x4(q0, q1), i16x8_narrow_i32x4(q2, q3));
            let rgb = i8x16_swizzle(rgba, shuf);
            v128_store(dst_ptr.add(i * 3).cast::<v128>(), rgb);
        }
        i += 4;
    }

    if i < n {
        scalar::rgba_f32_to_rgb_u8(&src[i..n], &mut dst[i * 3..n * 3]);
    }
}

#[inline]
pub(crate) fn gain_bias_rgba_f32(pixels: &mut [[f32; 4]], gain: [f32; 4], bias: [f32; 4]) {
    let g = f32x4(gain[0], gain[1], gain[2], gain[3]);
    let b = f32x4(bias[0], bias[1], bias[2], bias[3]);
    let ptr = pixels.as_mut_ptr().cast::<v128>();
    let n = pixels.len();
    let mut i = 0usize;

    while i + 4 <= n {
        // SAFETY: `i + 4 <= n == pixels.len()`, and each `[f32; 4]` is 16 bytes (one `v128`).
        unsafe {
            let p = ptr.add(i);
            v128_store(p, f32x4_add(f32x4_mul(v128_load(p), g), b));
            v128_store(p.add(1), f32x4_add(f32x4_mul(v128_load(p.add(1)), g), b));
            v128_store(p.add(2), f32x4_add(f32x4_mul(v128_load(p.add(2)), g), b));
            v128_store(p.add(3), f32x4_add(f32x4_mul(v128_load(p.add(3)), g), b));
        }
        i += 4;
    }

    while i < n {
        // SAFETY: `i < n == pixels.len()`.
        unsafe {
            let p = ptr.add(i);
            v128_store(p, f32x4_add(f32x4_mul(v128_load(p), g), b));
        }
        i += 1;
    }
}

#[inline]
pub(crate) fn color_matrix_3x3_rgba_f32(pixels: &mut [[f32; 4]], matrix: [[f32; 3]; 3]) {
    let c0 = f32x4(matrix[0][0], matrix[1][0], matrix[2][0], 0.0);
    let c1 = f32x4(matrix[0][1], matrix[1][1], matrix[2][1], 0.0);
    let c2 = f32x4(matrix[0][2], matrix[1][2], matrix[2][2], 0.0);
    let ptr = pixels.as_mut_ptr().cast::<v128>();
    for i in 0..pixels.len() {
        // SAFETY: `i < pixels.len()`, so one 16-byte `[f32; 4]` is in bounds at `ptr + i`.
        unsafe {
            let p = ptr.add(i);
            let v = v128_load(p);
            let r = i32x4_shuffle::<0, 0, 0, 0>(v, v);
            let g = i32x4_shuffle::<1, 1, 1, 1>(v, v);
            let b = i32x4_shuffle::<2, 2, 2, 2>(v, v);
            let rgb = f32x4_add(
                f32x4_add(f32x4_mul(r, c0), f32x4_mul(g, c1)),
                f32x4_mul(b, c2),
            );
            let out = i32x4_shuffle::<0, 1, 2, 7>(rgb, v);
            v128_store(p, out);
        }
    }
}

#[inline]
pub(crate) fn affine_4x4_rgba_f32(pixels: &mut [[f32; 4]], matrix: [[f32; 4]; 4], bias: [f32; 4]) {
    let c0 = f32x4(matrix[0][0], matrix[1][0], matrix[2][0], matrix[3][0]);
    let c1 = f32x4(matrix[0][1], matrix[1][1], matrix[2][1], matrix[3][1]);
    let c2 = f32x4(matrix[0][2], matrix[1][2], matrix[2][2], matrix[3][2]);
    let c3 = f32x4(matrix[0][3], matrix[1][3], matrix[2][3], matrix[3][3]);
    let bv = f32x4(bias[0], bias[1], bias[2], bias[3]);
    let ptr = pixels.as_mut_ptr().cast::<v128>();
    for i in 0..pixels.len() {
        // SAFETY: `i < pixels.len()`.
        unsafe {
            let p = ptr.add(i);
            let v = v128_load(p);
            let acc = f32x4_add(bv, f32x4_mul(i32x4_shuffle::<0, 0, 0, 0>(v, v), c0));
            let acc = f32x4_add(acc, f32x4_mul(i32x4_shuffle::<1, 1, 1, 1>(v, v), c1));
            let acc = f32x4_add(acc, f32x4_mul(i32x4_shuffle::<2, 2, 2, 2>(v, v), c2));
            let acc = f32x4_add(acc, f32x4_mul(i32x4_shuffle::<3, 3, 3, 3>(v, v), c3));
            v128_store(p, acc);
        }
    }
}

#[inline]
pub(crate) fn masked_lerp_rgba_f32(dst: &mut [[f32; 4]], src: &[[f32; 4]], alpha: &[f32]) {
    let n = dst.len().min(src.len()).min(alpha.len());
    let zero = f32x4_splat(0.0);
    let one = f32x4_splat(1.0);
    let dst_ptr = dst.as_mut_ptr().cast::<v128>();
    let src_ptr = src.as_ptr().cast::<v128>();

    for (i, &av) in alpha[..n].iter().enumerate() {
        let a = f32x4_splat(av);
        // SAFETY: `i < n <= dst.len().min(src.len())`.
        unsafe {
            let dp = dst_ptr.add(i);
            let sp = src_ptr.add(i);
            let d = v128_load(dp);
            let s = v128_load(sp);
            let lerp = f32x4_add(d, f32x4_mul(a, f32x4_sub(s, d)));
            let take_src = f32x4_ge(a, one);
            // `f32x4_gt(a, 0.0)` is true iff `a > 0.0`, keeping `d` bit-identically on `<= 0.0` or NaN.
            let gt_zero = f32x4_gt(a, zero);
            let out = v128_bitselect(v128_bitselect(s, lerp, take_src), d, gt_zero);
            v128_store(dp, out);
        }
    }
}

#[inline]
pub(crate) fn alpha_u8_to_f32_scan(src: &[u8], dst: &mut [f32]) -> (bool, bool) {
    let n = src.len().min(dst.len());
    let inv = f32x4_splat(INV_255);
    let mut or_vec = u8x16_splat(0);
    let mut and_vec = u8x16_splat(u8::MAX);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= src.len().min(dst.len())`.
        unsafe {
            let b = v128_load(src_ptr.add(i).cast::<v128>());
            or_vec = v128_or(or_vec, b);
            and_vec = v128_and(and_vec, b);

            let lo16 = u16x8_extend_low_u8x16(b);
            let hi16 = u16x8_extend_high_u8x16(b);
            let out = dst_ptr.add(i).cast::<v128>();
            v128_store(
                out,
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(lo16)), inv),
            );
            v128_store(
                out.add(1),
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(lo16)), inv),
            );
            v128_store(
                out.add(2),
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(hi16)), inv),
            );
            v128_store(
                out.add(3),
                f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(hi16)), inv),
            );
        }
        i += 16;
    }

    let mut all_zero = !v128_any_true(or_vec);
    let mut all_max = u8x16_all_true(u8x16_eq(and_vec, u8x16_splat(u8::MAX)));

    if i < n {
        let (tz, tm) = scalar::alpha_u8_to_f32_scan(&src[i..n], &mut dst[i..n]);
        all_zero &= tz;
        all_max &= tm;
    }
    (all_zero, all_max)
}

#[inline]
pub(crate) fn convolve_h_rgba_f32(src_row: &[[f32; 4]], dst_row: &mut [[f32; 4]], kernel: &[f32]) {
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
    let src_ptr = src_row.as_ptr().cast::<v128>();
    let dst_ptr = dst_row.as_mut_ptr().cast::<v128>();

    if src_len <= left + right || n <= left {
        for x in 0..n {
            let mut acc = f32x4_splat(0.0);
            let xi = x as isize;
            for (ki, &wk) in kernel.iter().enumerate() {
                let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
                // SAFETY: `sx < src_len`.
                let px = unsafe { v128_load(src_ptr.add(sx)) };
                acc = f32x4_add(acc, f32x4_mul(px, f32x4_splat(wk)));
            }
            // SAFETY: `x < n <= dst_row.len()`.
            unsafe { v128_store(dst_ptr.add(x), acc) };
        }
        return;
    }

    let interior_end = n.min(src_len - right);

    for x in 0..left {
        let mut acc = f32x4_splat(0.0);
        let xi = x as isize;
        for (ki, &wk) in kernel.iter().enumerate() {
            let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
            // SAFETY: `sx < src_len`.
            let px = unsafe { v128_load(src_ptr.add(sx)) };
            acc = f32x4_add(acc, f32x4_mul(px, f32x4_splat(wk)));
        }
        // SAFETY: `x < left < n <= dst_row.len()`.
        unsafe { v128_store(dst_ptr.add(x), acc) };
    }

    if is_symmetric_odd(kernel) {
        let cw = f32x4_splat(kernel[left]);
        for x in left..interior_end {
            // SAFETY: `x >= left` and `x + right < src_len`; `x < n <= dst_row.len()`.
            unsafe {
                let mut acc = f32x4_mul(v128_load(src_ptr.add(x)), cw);
                let base = x - left;
                for (k, &wk) in kernel[..left].iter().enumerate() {
                    let sum = f32x4_add(
                        v128_load(src_ptr.add(base + k)),
                        v128_load(src_ptr.add(base + (klen - 1 - k))),
                    );
                    acc = f32x4_add(acc, f32x4_mul(sum, f32x4_splat(wk)));
                }
                v128_store(dst_ptr.add(x), acc);
            }
        }
    } else {
        for x in left..interior_end {
            let mut acc = f32x4_splat(0.0);
            let base = x - left;
            for (ki, &wk) in kernel.iter().enumerate() {
                // SAFETY: `base + ki <= x + right < src_len`.
                let px = unsafe { v128_load(src_ptr.add(base + ki)) };
                acc = f32x4_add(acc, f32x4_mul(px, f32x4_splat(wk)));
            }
            // SAFETY: `x < interior_end <= n <= dst_row.len()`.
            unsafe { v128_store(dst_ptr.add(x), acc) };
        }
    }

    for x in interior_end..n {
        let mut acc = f32x4_splat(0.0);
        let xi = x as isize;
        for (ki, &wk) in kernel.iter().enumerate() {
            let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
            // SAFETY: `sx < src_len`.
            let px = unsafe { v128_load(src_ptr.add(sx)) };
            acc = f32x4_add(acc, f32x4_mul(px, f32x4_splat(wk)));
        }
        // SAFETY: `x < n <= dst_row.len()`.
        unsafe { v128_store(dst_ptr.add(x), acc) };
    }
}

#[inline]
pub(crate) fn convolve_v_row_rgba_f32(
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
    let dst_ptr = dst_row.as_mut_ptr().cast::<v128>();

    if is_symmetric_odd(kslice) {
        let mid = taps / 2;
        let cw = f32x4_splat(kslice[mid]);
        let mid_ptr = src_rows[mid].as_ptr().cast::<v128>();
        let mut x = 0usize;
        // 4-pixel (64-byte) x-tiled register-accumulator loop: amortizes per-tap row
        // pointer loads and weight splats while exposing 4 independent FADD/FMUL chains.
        while x + 4 <= n {
            // SAFETY: `x + 4 <= n <= row.len()` for all `src_rows[..taps]` and `n <= dst_row.len()`.
            unsafe {
                let mut a0 = f32x4_mul(v128_load(mid_ptr.add(x)), cw);
                let mut a1 = f32x4_mul(v128_load(mid_ptr.add(x + 1)), cw);
                let mut a2 = f32x4_mul(v128_load(mid_ptr.add(x + 2)), cw);
                let mut a3 = f32x4_mul(v128_load(mid_ptr.add(x + 3)), cw);
                for k in 0..mid {
                    let wk = f32x4_splat(kslice[k]);
                    let lo = src_rows[k].as_ptr().cast::<v128>().add(x);
                    let hi = src_rows[taps - 1 - k].as_ptr().cast::<v128>().add(x);
                    a0 = f32x4_add(a0, f32x4_mul(f32x4_add(v128_load(lo), v128_load(hi)), wk));
                    a1 = f32x4_add(
                        a1,
                        f32x4_mul(f32x4_add(v128_load(lo.add(1)), v128_load(hi.add(1))), wk),
                    );
                    a2 = f32x4_add(
                        a2,
                        f32x4_mul(f32x4_add(v128_load(lo.add(2)), v128_load(hi.add(2))), wk),
                    );
                    a3 = f32x4_add(
                        a3,
                        f32x4_mul(f32x4_add(v128_load(lo.add(3)), v128_load(hi.add(3))), wk),
                    );
                }
                v128_store(dst_ptr.add(x), a0);
                v128_store(dst_ptr.add(x + 1), a1);
                v128_store(dst_ptr.add(x + 2), a2);
                v128_store(dst_ptr.add(x + 3), a3);
            }
            x += 4;
        }
        for x in x..n {
            // SAFETY: `x < n <= row.len()` for all rows and `n <= dst_row.len()`.
            unsafe {
                let mut acc = f32x4_mul(v128_load(mid_ptr.add(x)), cw);
                for k in 0..mid {
                    let sum = f32x4_add(
                        v128_load(src_rows[k].as_ptr().cast::<v128>().add(x)),
                        v128_load(src_rows[taps - 1 - k].as_ptr().cast::<v128>().add(x)),
                    );
                    acc = f32x4_add(acc, f32x4_mul(sum, f32x4_splat(kslice[k])));
                }
                v128_store(dst_ptr.add(x), acc);
            }
        }
    } else {
        for x in 0..n {
            let mut acc = f32x4_splat(0.0);
            for (k, &wk) in kslice.iter().enumerate() {
                // SAFETY: `x < n <= src_rows[k].len()`.
                let px = unsafe { v128_load(src_rows[k].as_ptr().cast::<v128>().add(x)) };
                acc = f32x4_add(acc, f32x4_mul(px, f32x4_splat(wk)));
            }
            // SAFETY: `x < n <= dst_row.len()`.
            unsafe { v128_store(dst_ptr.add(x), acc) };
        }
    }
}

#[inline]
pub(crate) fn convolve_h_border_rgba_f32(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    kernel: &[f32],
    border: SimdBorder,
) {
    scalar::convolve_h_border_with_clamped(src_row, dst_row, kernel, border, convolve_h_rgba_f32);
}

#[inline]
unsafe fn accum_tap(acc: v128, src_ptr: *const v128, src_len: usize, idx: u32, w: f32) -> v128 {
    let i = idx as usize;
    if i < src_len {
        // SAFETY: `i < src_len`, so one 16-byte `[f32; 4]` is readable at `src_ptr + i`.
        let px = unsafe { v128_load(src_ptr.add(i)) };
        f32x4_add(acc, f32x4_mul(px, f32x4_splat(w)))
    } else {
        acc
    }
}

#[inline]
unsafe fn resample_h_fixed<const T: usize>(
    src_ptr: *const v128,
    src_len: usize,
    dst_ptr: *mut v128,
    idxs: &[u32],
    ws: &[f32],
    n: usize,
) {
    for x in 0..n {
        let b = x * T;
        let mut acc = f32x4_splat(0.0);
        for k in 0..T {
            // SAFETY: `src_ptr` covers `src_len` pixels and `accum_tap` bounds-checks `idx`.
            acc = unsafe { accum_tap(acc, src_ptr, src_len, idxs[b + k], ws[b + k]) };
        }
        // SAFETY: `x < n` and caller guarantees `dst_ptr` has at least `n` writable `v128`s.
        unsafe { v128_store(dst_ptr.add(x), acc) };
    }
}

#[inline]
pub(crate) fn resample_h_rgba_f32(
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
    let src_ptr = src_row.as_ptr().cast::<v128>();
    let dst_ptr = dst_row.as_mut_ptr().cast::<v128>();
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
                let mut acc = f32x4_splat(0.0);
                for k in 0..taps_per_pixel {
                    // SAFETY: `src_ptr` covers `src_len` pixels and `accum_tap` checks `idx`.
                    acc = unsafe { accum_tap(acc, src_ptr, src_len, idxs[b + k], ws[b + k]) };
                }
                // SAFETY: `x < n <= dst_row.len()`.
                unsafe { v128_store(dst_ptr.add(x), acc) };
            }
        }
    }
}

#[inline]
unsafe fn resample_v_fixed<const T: usize>(
    ptrs: [*const v128; T],
    ws: [f32; T],
    dst_ptr: *mut v128,
    n: usize,
) {
    let wv = ws.map(|v| f32x4_splat(v));
    for x in 0..n {
        // SAFETY: Caller guarantees every `ptrs[k]` and `dst_ptr` has at least `n` valid
        // 16-byte `[f32; 4]` elements, and `x < n`.
        unsafe {
            let mut acc = f32x4_mul(v128_load(ptrs[0].add(x)), wv[0]);
            for k in 1..T {
                acc = f32x4_add(acc, f32x4_mul(v128_load(ptrs[k].add(x)), wv[k]));
            }
            v128_store(dst_ptr.add(x), acc);
        }
    }
}

#[inline]
pub(crate) fn resample_v_row_rgba_f32(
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
    let dst_ptr = dst_row.as_mut_ptr().cast::<v128>();
    let rp = |k: usize| src_rows[k].as_ptr().cast::<v128>();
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
        _ => convolve_v_row_rgba_f32(src_rows, dst_row, weights),
    }
}

#[inline]
fn horner8_x4(t: v128, c: &[v128; 8]) -> v128 {
    let mut acc = c[7];
    acc = f32x4_add(f32x4_mul(acc, t), c[6]);
    acc = f32x4_add(f32x4_mul(acc, t), c[5]);
    acc = f32x4_add(f32x4_mul(acc, t), c[4]);
    acc = f32x4_add(f32x4_mul(acc, t), c[3]);
    acc = f32x4_add(f32x4_mul(acc, t), c[2]);
    acc = f32x4_add(f32x4_mul(acc, t), c[1]);
    f32x4_add(f32x4_mul(acc, t), c[0])
}

#[inline]
pub(crate) fn srgb_to_linear_rgba_f32(pixels: &mut [[f32; 4]]) {
    let zero = f32x4_splat(0.0);
    let one = f32x4_splat(1.0);
    let knee = f32x4_splat(SRGB_TO_LINEAR_KNEE);
    let inv_slope = f32x4_splat(INV_SRGB_SLOPE);
    let offset = f32x4_splat(SRGB_OFFSET);
    let c = S2L_POLY.map(|v| f32x4_splat(v));

    for px in pixels.iter_mut() {
        let p = px.as_mut_ptr().cast::<v128>();
        // SAFETY: `px` is `&mut [f32; 4]` (16 bytes), valid for unaligned `v128_load`.
        let v = unsafe { v128_load(p) };
        if (u32x4_bitmask(f32x4_gt(v, one)) & 0b0111) != 0 {
            scalar::srgb_to_linear_rgba_f32(core::slice::from_mut(px));
            continue;
        }
        // `f32x4_pmax(0.0, v)` evaluates `0.0 < v ? v : 0.0`, mapping NaN and `<= 0.0` to `+0.0`.
        let pos = f32x4_pmax(zero, v);
        let lin = f32x4_mul(pos, inv_slope);
        let u = f32x4_add(pos, offset);
        let t = f32x4_sqrt(u);
        let curve = f32x4_pmin(one, f32x4_mul(f32x4_mul(u, u), horner8_x4(t, &c)));
        let rgb = v128_bitselect(lin, curve, f32x4_le(pos, knee));
        let out = i32x4_shuffle::<0, 1, 2, 7>(rgb, v);
        // SAFETY: `px` is 16 writable bytes at `p` and was not reborrowed on this branch.
        unsafe { v128_store(p, out) };
    }
}

#[inline]
pub(crate) fn linear_to_srgb_rgba_f32(pixels: &mut [[f32; 4]]) {
    let zero = f32x4_splat(0.0);
    let one = f32x4_splat(1.0);
    let knee = f32x4_splat(LINEAR_TO_SRGB_KNEE);
    let slope = f32x4_splat(SRGB_SLOPE);
    let c = L2S_POLY.map(|v| f32x4_splat(v));

    for px in pixels.iter_mut() {
        let p = px.as_mut_ptr().cast::<v128>();
        // SAFETY: `px` is `&mut [f32; 4]` (16 bytes), valid for unaligned `v128_load`.
        let v = unsafe { v128_load(p) };
        if (u32x4_bitmask(f32x4_gt(v, one)) & 0b0111) != 0 {
            scalar::linear_to_srgb_rgba_f32(core::slice::from_mut(px));
            continue;
        }
        let pos = f32x4_pmax(zero, v);
        let lin = f32x4_mul(pos, slope);
        let t = f32x4_sqrt(f32x4_sqrt(pos));
        let curve = f32x4_pmin(one, horner8_x4(t, &c));
        let rgb = v128_bitselect(lin, curve, f32x4_le(pos, knee));
        let out = i32x4_shuffle::<0, 1, 2, 7>(rgb, v);
        // SAFETY: `px` is 16 writable bytes at `p` and was not reborrowed on this branch.
        unsafe { v128_store(p, out) };
    }
}

#[inline(always)]
fn hsum_u32x4(v: v128) -> u64 {
    u64::from(u32x4_extract_lane::<0>(v))
        + u64::from(u32x4_extract_lane::<1>(v))
        + u64::from(u32x4_extract_lane::<2>(v))
        + u64::from(u32x4_extract_lane::<3>(v))
}

/// Update an RFC 1950 Adler-32 digest `(s2 << 16) | s1` using 16-byte `simd128` blocks.
#[inline]
pub(crate) fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    let mut s1 = (adler & 0xFFFF) % ADLER_MOD;
    let mut s2 = (adler >> 16) % ADLER_MOD;
    let w_lo = i16x8(16, 15, 14, 13, 12, 11, 10, 9);
    let w_hi = i16x8(8, 7, 6, 5, 4, 3, 2, 1);

    for chunk in data.chunks(ADLER_NMAX) {
        let (blocks, rem) = chunk.as_chunks::<16>();
        if !blocks.is_empty() {
            let mut vs1 = i32x4_splat(0);
            let mut vs2 = i32x4_splat(0);
            let mut ps = i32x4_splat(0);
            // `blocks.len() <= 5552 / 16 = 347`, so per-lane maxima are:
            // `vs1 <= 347 * 1020 = 353_940`, `vs2 <= 347 * 46 * 255 = 4_070_310`,
            // `ps <= 60_031 * 1020 = 61_231_620` — all well below `i32::MAX`.
            for blk in blocks {
                // SAFETY: `blk` is `&[u8; 16]`, valid for unaligned `v128_load`.
                let v = unsafe { v128_load(blk.as_ptr().cast::<v128>()) };
                ps = i32x4_add(ps, vs1);
                let lo = u16x8_extend_low_u8x16(v);
                let hi = u16x8_extend_high_u8x16(v);
                vs1 = i32x4_add(
                    vs1,
                    u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(v)),
                );
                vs2 = i32x4_add(vs2, i32x4_dot_i16x8(lo, w_lo));
                vs2 = i32x4_add(vs2, i32x4_dot_i16x8(hi, w_hi));
            }
            let s2_acc = u64::from(s2)
                + u64::from(s1) * (blocks.len() as u64 * 16)
                + 16 * hsum_u32x4(ps)
                + hsum_u32x4(vs2);
            s1 = (u64::from(s1) + hsum_u32x4(vs1)) as u32;
            s2 = (s2_acc % u64::from(ADLER_MOD)) as u32;
        }
        for &b in rem {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= ADLER_MOD;
        s2 %= ADLER_MOD;
    }
    (s2 << 16) | s1
}

/// Swap big-endian `u16` pairs to little-endian (`wasm32` native) in place.
#[inline]
pub(crate) fn swap_u16_be_ne(buf: &mut [u8]) {
    let (chunks, rem) = buf.as_chunks_mut::<16>();
    for blk in chunks {
        let p = blk.as_mut_ptr().cast::<v128>();
        // SAFETY: `blk` is `&mut [u8; 16]`, valid for unaligned `v128_load`/`v128_store`.
        unsafe {
            let v = v128_load(p);
            let sw = i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v, v);
            v128_store(p, sw);
        }
    }
    scalar::swap_u16_be_ne(rem);
}

/// Unfilter a PNG `Up` scanline in place over `row.len().min(prev.len())` bytes.
#[inline]
pub(crate) fn png_unfilter_up(row: &mut [u8], prev: &[u8]) {
    let n = row.len().min(prev.len());
    let (rc, rr) = row[..n].as_chunks_mut::<16>();
    let (pc, pr) = prev[..n].as_chunks::<16>();
    for (r, p) in rc.iter_mut().zip(pc) {
        let rp = r.as_mut_ptr().cast::<v128>();
        // SAFETY: `r` and `p` are disjoint 16-byte slices, valid for unaligned load/store.
        unsafe {
            let sum = u8x16_add(v128_load(rp), v128_load(p.as_ptr().cast::<v128>()));
            v128_store(rp, sum);
        }
    }
    for (cur, &above) in rr.iter_mut().zip(pr) {
        *cur = cur.wrapping_add(above);
    }
}

/// Unfilter a PNG `Sub` scanline in place for `bpp` in `{3, 4, 6, 8}` using prefix sums.
#[inline]
pub(crate) fn png_unfilter_sub(row: &mut [u8], bpp: usize) {
    let n = row.len();
    let zero = u8x16_splat(0);
    let mut carry = zero;
    let mut i = 0usize;
    match bpp {
        3 => {
            while i + 16 <= n {
                // SAFETY: `i + 16 <= n = row.len()`, so reading 16 B and writing 12 B are in bounds.
                unsafe {
                    let p = row.as_mut_ptr().add(i);
                    let mut v = v128_load(p.cast::<v128>());
                    let s3 = i8x16_shuffle::<0, 0, 0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 0, 0, 0, 0>(
                        zero, v,
                    );
                    v = u8x16_add(v, s3);
                    let s6 = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 16, 17, 18, 19, 20, 21, 0, 0, 0, 0>(
                        zero, v,
                    );
                    v = u8x16_add(u8x16_add(v, s6), carry);
                    v128_store64_lane::<0>(v, p.cast::<u64>());
                    v128_store32_lane::<2>(v, p.add(8).cast::<u32>());
                    carry = i8x16_shuffle::<9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 0, 0, 0, 0>(
                        v, v,
                    );
                }
                i += 12;
            }
        }
        4 => {
            let (chunks, _) = row.as_chunks_mut::<16>();
            for blk in chunks.iter_mut() {
                let p = blk.as_mut_ptr().cast::<v128>();
                // SAFETY: `blk` is `&mut [u8; 16]`, valid for unaligned load/store.
                unsafe {
                    let mut v = v128_load(p);
                    v = u8x16_add(v, i32x4_shuffle::<0, 4, 5, 6>(zero, v));
                    v = u8x16_add(v, i32x4_shuffle::<0, 0, 4, 5>(zero, v));
                    v = u8x16_add(v, carry);
                    v128_store(p, v);
                    carry = i32x4_shuffle::<3, 3, 3, 3>(v, v);
                }
            }
            i = chunks.len() * 16;
        }
        6 => {
            while i + 16 <= n {
                // SAFETY: `i + 16 <= n = row.len()`, so reading 16 B and writing 12 B are in bounds.
                unsafe {
                    let p = row.as_mut_ptr().add(i);
                    let mut v = v128_load(p.cast::<v128>());
                    let s6 = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 16, 17, 18, 19, 20, 21, 0, 0, 0, 0>(
                        zero, v,
                    );
                    v = u8x16_add(u8x16_add(v, s6), carry);
                    v128_store64_lane::<0>(v, p.cast::<u64>());
                    v128_store32_lane::<2>(v, p.add(8).cast::<u32>());
                    carry =
                        i8x16_shuffle::<6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11, 0, 0, 0, 0>(v, v);
                }
                i += 12;
            }
        }
        8 => {
            let (chunks, _) = row.as_chunks_mut::<16>();
            for blk in chunks.iter_mut() {
                let p = blk.as_mut_ptr().cast::<v128>();
                // SAFETY: `blk` is `&mut [u8; 16]`, valid for unaligned load/store.
                unsafe {
                    let mut v = v128_load(p);
                    v = u8x16_add(v, i32x4_shuffle::<0, 0, 4, 5>(zero, v));
                    v = u8x16_add(v, carry);
                    v128_store(p, v);
                    carry = i64x2_shuffle::<1, 1>(v, v);
                }
            }
            i = chunks.len() * 16;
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

#[inline(always)]
fn avg_floor_u8x16(a: v128, b: v128) -> v128 {
    // `255 - ((255 - a + 255 - b + 1) >> 1) == (a + b) >> 1` for all `a, b in 0..=255`.
    v128_not(u8x16_avgr(v128_not(a), v128_not(b)))
}

#[inline(always)]
fn load_px_u64<const BPP: usize>(s: &[u8; BPP]) -> v128 {
    let mut tmp = [0u8; 8];
    tmp[..BPP].copy_from_slice(s);
    u64x2(u64::from_le_bytes(tmp), 0)
}

#[inline(always)]
fn store_px_u64<const BPP: usize>(v: v128, d: &mut [u8; BPP]) {
    let bytes = u64x2_extract_lane::<0>(v).to_le_bytes();
    d.copy_from_slice(&bytes[..BPP]);
}

#[inline(always)]
fn unfilter_avg_bpp<const BPP: usize>(row: &mut [u8], prev: &[u8]) {
    let n = row.len().min(prev.len());
    let (rc, _) = row[..n].as_chunks_mut::<BPP>();
    let (pc, _) = prev[..n].as_chunks::<BPP>();
    let mut a = u8x16_splat(0);
    for (r, p) in rc.iter_mut().zip(pc) {
        let x = load_px_u64::<BPP>(r);
        let b = load_px_u64::<BPP>(p);
        a = u8x16_add(x, avg_floor_u8x16(a, b));
        store_px_u64::<BPP>(a, r);
    }
    let done = rc.len() * BPP;
    for i in done..n {
        let left = if i >= BPP { row[i - BPP] } else { 0 };
        let avg = ((u16::from(left) + u16::from(prev[i])) >> 1) as u8;
        row[i] = row[i].wrapping_add(avg);
    }
}

/// Unfilter a PNG `Average` scanline in place for `bpp` in `{3, 4, 6, 8}`.
#[inline]
pub(crate) fn png_unfilter_avg(row: &mut [u8], prev: &[u8], bpp: usize) {
    match bpp {
        3 => unfilter_avg_bpp::<3>(row, prev),
        4 => unfilter_avg_bpp::<4>(row, prev),
        6 => unfilter_avg_bpp::<6>(row, prev),
        8 => unfilter_avg_bpp::<8>(row, prev),
        _ => scalar::png_unfilter_avg(row, prev, bpp),
    }
}

#[inline(always)]
fn unfilter_paeth_bpp<const BPP: usize>(row: &mut [u8], prev: &[u8]) {
    let n = row.len().min(prev.len());
    let (rc, _) = row[..n].as_chunks_mut::<BPP>();
    let (pc, _) = prev[..n].as_chunks::<BPP>();
    let mut a = i16x8_splat(0);
    let mut c = i16x8_splat(0);
    let mask_ff = i16x8_splat(0xFF);
    for (r, p) in rc.iter_mut().zip(pc) {
        let x = u16x8_extend_low_u8x16(load_px_u64::<BPP>(r));
        let b = u16x8_extend_low_u8x16(load_px_u64::<BPP>(p));
        let bc = i16x8_sub(b, c);
        let ac = i16x8_sub(a, c);
        let pa = i16x8_abs(bc);
        let pb = i16x8_abs(ac);
        let pc_d = i16x8_abs(i16x8_add(ac, bc));
        // Exact ISO/IEC 15948 tie-breaking: `a`, then `b`, then `c`.
        let best_bc = v128_bitselect(b, c, i16x8_le(pb, pc_d));
        let best_p = i16x8_min(pb, pc_d);
        let pred = v128_bitselect(a, best_bc, i16x8_le(pa, best_p));
        a = v128_and(i16x8_add(x, pred), mask_ff);
        c = b;
        store_px_u64::<BPP>(u8x16_narrow_i16x8(a, a), r);
    }
    let done = rc.len() * BPP;
    for i in done..n {
        let (av, cv) = if i >= BPP {
            (row[i - BPP], prev[i - BPP])
        } else {
            (0, 0)
        };
        let bv = prev[i];
        let p = i32::from(av) + i32::from(bv) - i32::from(cv);
        let pa = (p - i32::from(av)).abs();
        let pb = (p - i32::from(bv)).abs();
        let pc_d = (p - i32::from(cv)).abs();
        let pred = if pa <= pb && pa <= pc_d {
            av
        } else if pb <= pc_d {
            bv
        } else {
            cv
        };
        row[i] = row[i].wrapping_add(pred);
    }
}

/// Unfilter a PNG `Paeth` scanline in place for `bpp` in `{3, 4, 6, 8}`.
#[inline]
pub(crate) fn png_unfilter_paeth(row: &mut [u8], prev: &[u8], bpp: usize) {
    match bpp {
        3 => unfilter_paeth_bpp::<3>(row, prev),
        4 => unfilter_paeth_bpp::<4>(row, prev),
        6 => unfilter_paeth_bpp::<6>(row, prev),
        8 => unfilter_paeth_bpp::<8>(row, prev),
        _ => scalar::png_unfilter_paeth(row, prev, bpp),
    }
}

#[inline(always)]
fn jpeg_idct_1d_f32x4(x: [v128; 8], scale: f32) -> [v128; 8] {
    let s = f32x4_splat(scale);
    let zero = f32x4_splat(0.0);
    let ze = f32x4_mul(f32x4_add(x[2], x[6]), f32x4_splat(JPEG_F32_C6 * scale));
    let t2 = f32x4_add(ze, f32x4_mul(x[6], f32x4_splat(JPEG_F32_NC2_NC6 * scale)));
    let t3 = f32x4_add(ze, f32x4_mul(x[2], f32x4_splat(JPEG_F32_C2_NC6 * scale)));
    let t0 = f32x4_add(f32x4_mul(f32x4_add(x[0], x[4]), s), zero);
    let t1 = f32x4_add(f32x4_mul(f32x4_sub(x[0], x[4]), s), zero);
    let e0 = f32x4_add(t0, t3);
    let e3 = f32x4_sub(t0, t3);
    let e1 = f32x4_add(t1, t2);
    let e2 = f32x4_sub(t1, t2);

    let z1s = f32x4_add(x[7], x[1]);
    let z2s = f32x4_add(x[5], x[3]);
    let z3s = f32x4_add(x[7], x[3]);
    let z4s = f32x4_add(x[5], x[1]);
    let z5 = f32x4_mul(f32x4_add(z3s, z4s), f32x4_splat(JPEG_F32_Z5 * scale));
    let z1 = f32x4_mul(z1s, f32x4_splat(JPEG_F32_Z1 * scale));
    let z2 = f32x4_mul(z2s, f32x4_splat(JPEG_F32_Z2 * scale));
    let z3 = f32x4_add(f32x4_mul(z3s, f32x4_splat(JPEG_F32_Z3 * scale)), z5);
    let z4 = f32x4_add(f32x4_mul(z4s, f32x4_splat(JPEG_F32_Z4 * scale)), z5);
    let o0 = f32x4_add(
        f32x4_mul(x[7], f32x4_splat(JPEG_F32_T0 * scale)),
        f32x4_add(z1, z3),
    );
    let o1 = f32x4_add(
        f32x4_mul(x[5], f32x4_splat(JPEG_F32_T1 * scale)),
        f32x4_add(z2, z4),
    );
    let o2 = f32x4_add(
        f32x4_mul(x[3], f32x4_splat(JPEG_F32_T2 * scale)),
        f32x4_add(z2, z3),
    );
    let o3 = f32x4_add(
        f32x4_mul(x[1], f32x4_splat(JPEG_F32_T3 * scale)),
        f32x4_add(z1, z4),
    );

    [
        f32x4_add(e0, o3),
        f32x4_add(e1, o2),
        f32x4_add(e2, o1),
        f32x4_add(e3, o0),
        f32x4_sub(e3, o0),
        f32x4_sub(e2, o1),
        f32x4_sub(e1, o2),
        f32x4_sub(e0, o3),
    ]
}

#[inline(always)]
fn transpose_4x4_f32(r0: v128, r1: v128, r2: v128, r3: v128) -> [v128; 4] {
    let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0, r1);
    let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0, r1);
    let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2, r3);
    let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2, r3);
    [
        i32x4_shuffle::<0, 1, 4, 5>(t0, t2),
        i32x4_shuffle::<2, 3, 6, 7>(t0, t2),
        i32x4_shuffle::<0, 1, 4, 5>(t1, t3),
        i32x4_shuffle::<2, 3, 6, 7>(t1, t3),
    ]
}

#[inline(always)]
fn jpeg_pack_row8(lo: v128, hi: v128) -> v128 {
    let min_v = f32x4_splat(-128.0);
    let max_v = f32x4_splat(127.0);
    let bias = f32x4_splat(384.5);
    let mask = i32x4_splat(0xFF);
    // `f32x4_pmax(a, b) = b > a ? b : a` and `f32x4_pmin(a, b) = b < a ? b : a`,
    // matching `scalar::clamp_f32_to_u8` identically (including `NaN -> -128.0 -> 0`).
    let l = v128_and(
        u32x4_shr(
            f32x4_add(f32x4_pmin(max_v, f32x4_pmax(min_v, lo)), bias),
            15,
        ),
        mask,
    );
    let h = v128_and(
        u32x4_shr(
            f32x4_add(f32x4_pmin(max_v, f32x4_pmax(min_v, hi)), bias),
            15,
        ),
        mask,
    );
    let p16 = i16x8_narrow_i32x4(l, h);
    u8x16_narrow_i16x8(p16, p16)
}

#[inline(always)]
fn load_i32x4_as_f32(col: &[i32; 8], off: usize) -> v128 {
    // SAFETY: `col[off..off + 4]` is bounds-checked to 4 `i32`s (16 bytes).
    let v = unsafe { v128_load(col[off..off + 4].as_ptr().cast::<v128>()) };
    f32x4_convert_i32x4(v)
}

#[inline]
fn jpeg_idct_8x8_t_impl<const LOW4: bool>(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    let Some(need) = stride.checked_mul(7).and_then(|v| v.checked_add(8)) else {
        return;
    };
    if stride < 8 || out.len() < need {
        return;
    }
    let zero = f32x4_splat(0.0);
    let top_in = [
        load_i32x4_as_f32(&block_t[0], 0),
        load_i32x4_as_f32(&block_t[1], 0),
        load_i32x4_as_f32(&block_t[2], 0),
        load_i32x4_as_f32(&block_t[3], 0),
        if LOW4 {
            zero
        } else {
            load_i32x4_as_f32(&block_t[4], 0)
        },
        if LOW4 {
            zero
        } else {
            load_i32x4_as_f32(&block_t[5], 0)
        },
        if LOW4 {
            zero
        } else {
            load_i32x4_as_f32(&block_t[6], 0)
        },
        if LOW4 {
            zero
        } else {
            load_i32x4_as_f32(&block_t[7], 0)
        },
    ];
    let top = jpeg_idct_1d_f32x4(top_in, 1.0);
    let tl = transpose_4x4_f32(top[0], top[1], top[2], top[3]);
    let tr = transpose_4x4_f32(top[4], top[5], top[6], top[7]);
    let (bl, br) = if LOW4 {
        ([zero; 4], [zero; 4])
    } else {
        let bot_in = [
            load_i32x4_as_f32(&block_t[0], 4),
            load_i32x4_as_f32(&block_t[1], 4),
            load_i32x4_as_f32(&block_t[2], 4),
            load_i32x4_as_f32(&block_t[3], 4),
            load_i32x4_as_f32(&block_t[4], 4),
            load_i32x4_as_f32(&block_t[5], 4),
            load_i32x4_as_f32(&block_t[6], 4),
            load_i32x4_as_f32(&block_t[7], 4),
        ];
        let bot = jpeg_idct_1d_f32x4(bot_in, 1.0);
        (
            transpose_4x4_f32(bot[0], bot[1], bot[2], bot[3]),
            transpose_4x4_f32(bot[4], bot[5], bot[6], bot[7]),
        )
    };
    let left = jpeg_idct_1d_f32x4(
        [tl[0], tl[1], tl[2], tl[3], bl[0], bl[1], bl[2], bl[3]],
        0.125,
    );
    let right = jpeg_idct_1d_f32x4(
        [tr[0], tr[1], tr[2], tr[3], br[0], br[1], br[2], br[3]],
        0.125,
    );
    for r in 0..8 {
        let packed = jpeg_pack_row8(left[r], right[r]);
        let dst = &mut out[r * stride..r * stride + 8];
        // SAFETY: `dst` is 8 writable bytes, valid for unaligned `v128_store64_lane`.
        unsafe { v128_store64_lane::<0>(packed, dst.as_mut_ptr().cast::<u64>()) };
    }
}

/// Bit-exact 8x8 ITU-T T.81 LLM `f32` inverse DCT using `simd128` (no FMA contraction).
#[inline]
pub(crate) fn jpeg_idct_8x8_t(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    jpeg_idct_8x8_t_impl::<false>(block_t, out, stride);
}

/// Same as [`jpeg_idct_8x8_t`], reading only the top-left `4x4` quadrant.
#[inline]
pub(crate) fn jpeg_idct_8x8_t_low4(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    jpeg_idct_8x8_t_impl::<true>(block_t, out, stride);
}

/// Convert planar ITU-T T.871 YCbCr to interleaved RGB8 with exact Q16 rounding.
#[inline]
pub(crate) fn jpeg_ycbcr_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
    let n = y.len().min(cb.len()).min(cr.len()).min(out.len() / 3);
    let (yc, yr) = y[..n].as_chunks::<8>();
    let (cbc, cbr) = cb[..n].as_chunks::<8>();
    let (crc, crr) = cr[..n].as_chunks::<8>();
    let (oc, or) = out[..n * 3].as_chunks_mut::<24>();
    let c128 = i16x8_splat(128);
    let half = i32x4_splat(32_768);
    let c_cr_r = i32x4_splat(91_881);
    let c_cb_g = i32x4_splat(22_553);
    let c_cr_g = i32x4_splat(46_802);
    let c_cb_b = i32x4_splat(116_130);
    let eval4 = |y4: v128, cb4: v128, cr4: v128| -> (v128, v128, v128) {
        let ys = i32x4_add(i32x4_shl(y4, 16), half);
        let r = i32x4_shr(i32x4_add(ys, i32x4_mul(cr4, c_cr_r)), 16);
        let g = i32x4_shr(
            i32x4_sub(
                i32x4_sub(ys, i32x4_mul(cb4, c_cb_g)),
                i32x4_mul(cr4, c_cr_g),
            ),
            16,
        );
        let b = i32x4_shr(i32x4_add(ys, i32x4_mul(cb4, c_cb_b)), 16);
        (r, g, b)
    };
    for (((y8, cb8), cr8), dst) in yc.iter().zip(cbc).zip(crc).zip(oc) {
        // SAFETY: `y8`, `cb8`, `cr8` are 8-byte slices; `dst` is 24 disjoint writable bytes.
        unsafe {
            let y16 = u16x8_extend_low_u8x16(v128_load64_zero(y8.as_ptr().cast::<u64>()));
            let cb16 = i16x8_sub(
                u16x8_extend_low_u8x16(v128_load64_zero(cb8.as_ptr().cast::<u64>())),
                c128,
            );
            let cr16 = i16x8_sub(
                u16x8_extend_low_u8x16(v128_load64_zero(cr8.as_ptr().cast::<u64>())),
                c128,
            );
            let (rl, gl, bl) = eval4(
                i32x4_extend_low_i16x8(y16),
                i32x4_extend_low_i16x8(cb16),
                i32x4_extend_low_i16x8(cr16),
            );
            let (rh, gh, bh) = eval4(
                i32x4_extend_high_i16x8(y16),
                i32x4_extend_high_i16x8(cb16),
                i32x4_extend_high_i16x8(cr16),
            );
            let r16 = i16x8_narrow_i32x4(rl, rh);
            let g16 = i16x8_narrow_i32x4(gl, gh);
            let b16 = i16x8_narrow_i32x4(bl, bh);
            let r8 = u8x16_narrow_i16x8(r16, r16);
            let g8 = u8x16_narrow_i16x8(g16, g16);
            let b8 = u8x16_narrow_i16x8(b16, b16);
            let rg =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(r8, g8);
            let o0 = i8x16_shuffle::<0, 1, 16, 2, 3, 17, 4, 5, 18, 6, 7, 19, 8, 9, 20, 10>(rg, b8);
            let o1 =
                i8x16_shuffle::<11, 21, 12, 13, 22, 14, 15, 23, 0, 0, 0, 0, 0, 0, 0, 0>(rg, b8);
            let dp = dst.as_mut_ptr();
            v128_store(dp.cast::<v128>(), o0);
            v128_store64_lane::<0>(o1, dp.add(16).cast::<u64>());
        }
    }
    scalar::jpeg_ycbcr_to_rgb(yr, cbr, crr, or);
}

/// Centered 2x2 (`9:3:3:1` triangle) chroma upsampling using `simd128`.
#[inline]
pub(crate) fn jpeg_upsample_h2v2(near: &[u8], far: &[u8], out: &mut [u8]) {
    let in_w = near.len().min(far.len()).min(out.len() / 2);
    if in_w < 2 {
        scalar::jpeg_upsample_h2v2(near, far, out);
        return;
    }
    let t0 = 3 * u16::from(near[0]) + u16::from(far[0]);
    out[0] = ((t0 + 2) >> 2) as u8;
    let pairs = in_w - 1;
    let three = i16x8_splat(3);
    let eight = i16x8_splat(8);
    let mut i = 0usize;
    while i + 8 <= pairs {
        // SAFETY: `i + 8 <= pairs = in_w - 1`, so `i + 9 <= in_w <= near.len().min(far.len())`
        // and `1 + i * 2 + 16 <= 1 + pairs * 2 = 2 * in_w - 1 < out.len()`.
        unsafe {
            let nl = u16x8_extend_low_u8x16(v128_load64_zero(near.as_ptr().add(i).cast::<u64>()));
            let nr =
                u16x8_extend_low_u8x16(v128_load64_zero(near.as_ptr().add(i + 1).cast::<u64>()));
            let fl = u16x8_extend_low_u8x16(v128_load64_zero(far.as_ptr().add(i).cast::<u64>()));
            let fr =
                u16x8_extend_low_u8x16(v128_load64_zero(far.as_ptr().add(i + 1).cast::<u64>()));
            let a = i16x8_add(i16x8_mul(nl, three), fl);
            let b = i16x8_add(i16x8_mul(nr, three), fr);
            let o0 = u16x8_shr(i16x8_add(i16x8_add(i16x8_mul(a, three), b), eight), 4);
            let o1 = u16x8_shr(i16x8_add(i16x8_add(a, i16x8_mul(b, three)), eight), 4);
            let p = u8x16_narrow_i16x8(o0, o1);
            let inter = i8x16_shuffle::<0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15>(p, p);
            v128_store(out.as_mut_ptr().add(1 + i * 2).cast::<v128>(), inter);
        }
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

/// Store 8 planar `r, g, b` bytes (low 8 lanes of each `v128`) as 24 interleaved RGB8 bytes.
///
/// # Safety
/// `dp` must be valid for writing 24 bytes (unaligned).
#[inline]
unsafe fn store_rgb8_x8(dp: *mut u8, r8: v128, g8: v128, b8: v128) {
    let rg = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(r8, g8);
    let o0 = i8x16_shuffle::<0, 1, 16, 2, 3, 17, 4, 5, 18, 6, 7, 19, 8, 9, 20, 10>(rg, b8);
    let o1 = i8x16_shuffle::<11, 21, 12, 13, 22, 14, 15, 23, 0, 0, 0, 0, 0, 0, 0, 0>(rg, b8);
    // SAFETY: Caller guarantees 24 writable bytes at `dp`; `v128_store*` are unaligned.
    unsafe {
        v128_store(dp.cast::<v128>(), o0);
        v128_store64_lane::<0>(o1, dp.add(16).cast::<u64>());
    }
}

/// RFC 9649 §3.5.3 VP8L inverse `SubtractGreen` on RGBA8 pixels using `simd128`.
#[inline]
pub(crate) fn vp8l_subtract_green(px: &mut [[u8; 4]]) {
    let (c4, rem) = px.as_chunks_mut::<4>();
    let z = u8x16_splat(0);
    for blk in c4 {
        let p = blk.as_mut_ptr().cast::<v128>();
        // SAFETY: `blk` is 4 RGBA8 pixels = 16 readable/writable bytes; `v128_*` are unaligned.
        unsafe {
            let v = v128_load(p);
            let g = i8x16_shuffle::<1, 16, 1, 16, 5, 16, 5, 16, 9, 16, 9, 16, 13, 16, 13, 16>(v, z);
            v128_store(p, i8x16_add(v, g));
        }
    }
    scalar::vp8l_subtract_green(rem);
}

/// RFC 9649 §3.5.2 VP8L inverse `Color` transform on RGBA8 pixels using `simd128`.
#[inline]
pub(crate) fn vp8l_inverse_color_run(px: &mut [[u8; 4]], r2b: i8, g2b: i8, g2r: i8) {
    let (c8, rem) = px.as_chunks_mut::<8>();
    let vr2b = i16x8_splat(i16::from(r2b));
    let vg2b = i16x8_splat(i16::from(g2b));
    let vg2r = i16x8_splat(i16::from(g2r));
    let trunc_lo =
        |x: v128| i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0>(x, x);
    for blk in c8 {
        let p = blk.as_mut_ptr().cast::<u8>();
        // SAFETY: `blk` is 8 RGBA8 pixels = 32 readable/writable bytes; `v128_*` are unaligned.
        unsafe {
            let p0 = v128_load(p.cast::<v128>());
            let p1 = v128_load(p.add(16).cast::<v128>());
            let r = i8x16_shuffle::<0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0>(p0, p1);
            let g = i8x16_shuffle::<1, 5, 9, 13, 17, 21, 25, 29, 0, 0, 0, 0, 0, 0, 0, 0>(p0, p1);
            let b = i8x16_shuffle::<2, 6, 10, 14, 18, 22, 26, 30, 0, 0, 0, 0, 0, 0, 0, 0>(p0, p1);
            let a = i8x16_shuffle::<3, 7, 11, 15, 19, 23, 27, 31, 0, 0, 0, 0, 0, 0, 0, 0>(p0, p1);
            let g16 = i16x8_extend_low_i8x16(g);
            // Pick low byte via shuffle (wrapping truncation, unlike saturating `i8x16_narrow`).
            let dr = trunc_lo(i16x8_shr(i16x8_mul(g16, vg2r), 5));
            let nr = i8x16_add(r, dr);
            let db1 = trunc_lo(i16x8_shr(i16x8_mul(g16, vg2b), 5));
            let db2 = trunc_lo(i16x8_shr(i16x8_mul(i16x8_extend_low_i8x16(nr), vr2b), 5));
            let nb = i8x16_add(i8x16_add(b, db1), db2);
            let rg = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(nr, g);
            let ba = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(nb, a);
            v128_store(
                p.cast::<v128>(),
                i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg, ba),
            );
            v128_store(
                p.add(16).cast::<v128>(),
                i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg, ba),
            );
        }
    }
    scalar::vp8l_inverse_color_run(rem, r2b, g2b, g2r);
}

/// RFC 9649 §3.5.1 VP8L inverse predictor run using `simd128`.
#[inline]
pub(crate) fn vp8l_predictor_run(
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
            let add = u32x4_splat(0xFF00_0000);
            let (c4, rem) = cur.as_chunks_mut::<4>();
            for blk in c4 {
                let p = blk.as_mut_ptr().cast::<v128>();
                // SAFETY: `blk` is 16 readable/writable bytes; `v128_*` are unaligned.
                unsafe { v128_store(p, i8x16_add(v128_load(p), add)) };
            }
            for px in rem {
                px[3] = px[3].wrapping_add(255);
            }
            cur[n - 1]
        }
        1 => {
            let z = u8x16_splat(0);
            let mut carry = u32x4_splat(u32::from_le_bytes(left));
            let (c4, rem) = cur.as_chunks_mut::<4>();
            for blk in c4.iter_mut() {
                let p = blk.as_mut_ptr().cast::<v128>();
                // SAFETY: `blk` is 16 readable/writable bytes; `v128_*` are unaligned.
                unsafe {
                    let mut v = v128_load(p);
                    v = i8x16_add(v, i32x4_shuffle::<0, 4, 5, 6>(z, v));
                    v = i8x16_add(v, i32x4_shuffle::<0, 1, 4, 5>(z, v));
                    v = i8x16_add(v, carry);
                    carry = i32x4_shuffle::<3, 3, 3, 3>(v, v);
                    v128_store(p, v);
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
            png_unfilter_up(
                cur.as_flattened_mut(),
                prev_win[off..off + n].as_flattened(),
            );
            cur[n - 1]
        }
        8 | 9 => {
            let off = usize::from(mode == 9);
            let (c4, cr) = cur.as_chunks_mut::<4>();
            let (a4, ar) = prev_win[off..off + n].as_chunks::<4>();
            let (b4, br) = prev_win[off + 1..off + 1 + n].as_chunks::<4>();
            for ((cc, aa), bb) in c4.iter_mut().zip(a4).zip(b4) {
                let cp = cc.as_mut_ptr().cast::<v128>();
                // SAFETY: `cc`, `aa`, `bb` are disjoint 16-byte arrays; `v128_*` are unaligned.
                unsafe {
                    let avg = avg_floor_u8x16(
                        v128_load(aa.as_ptr().cast::<v128>()),
                        v128_load(bb.as_ptr().cast::<v128>()),
                    );
                    v128_store(cp, i8x16_add(v128_load(cp), avg));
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
            let mut l = load_px_u64::<4>(&left);
            for (i, px) in cur.iter_mut().enumerate() {
                let tl = load_px_u64::<4>(&prev_win[i]);
                let t = load_px_u64::<4>(&prev_win[i + 1]);
                let tr = load_px_u64::<4>(&prev_win[i + 2]);
                let pred = match mode {
                    5 => avg_floor_u8x16(avg_floor_u8x16(l, tr), t),
                    6 => avg_floor_u8x16(l, tl),
                    7 => avg_floor_u8x16(l, t),
                    10 => avg_floor_u8x16(avg_floor_u8x16(l, tl), avg_floor_u8x16(t, tr)),
                    11 => {
                        let sad4 = |x: v128, y: v128| {
                            let d = i8x16_sub(u8x16_max(x, y), u8x16_min(x, y));
                            let s16 = u16x8_extadd_pairwise_u8x16(d);
                            u32x4_extract_lane::<0>(u32x4_extadd_pairwise_u16x8(s16))
                        };
                        if sad4(t, tl) < sad4(l, tl) { l } else { t }
                    }
                    12 => {
                        let v = i16x8_sub(
                            i16x8_add(u16x8_extend_low_u8x16(l), u16x8_extend_low_u8x16(t)),
                            u16x8_extend_low_u8x16(tl),
                        );
                        u8x16_narrow_i16x8(v, v)
                    }
                    _ => {
                        let a = u16x8_extend_low_u8x16(avg_floor_u8x16(l, t));
                        let d = i16x8_sub(a, u16x8_extend_low_u8x16(tl));
                        let half = i16x8_shr(i16x8_add(d, u16x8_shr(d, 15)), 1);
                        let v = i16x8_add(a, half);
                        u8x16_narrow_i16x8(v, v)
                    }
                };
                l = i8x16_add(load_px_u64::<4>(px), pred);
                store_px_u64::<4>(l, px);
            }
            store_px_u64::<4>(l, &mut left);
            left
        }
    }
}

/// Compact interleaved RGBA8 pixels in place into RGB8 using `simd128`.
#[inline]
pub(crate) fn rgba_to_rgb_compact(buf: &mut [u8]) -> usize {
    let n = buf.len() / 4;
    let ptr = buf.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= buf.len() / 4`, so `i * 4 + 16 <= buf.len()` and
        // `i * 3 + 12 <= i * 4 + 16`; load finishes before the 12-byte unaligned store.
        unsafe {
            let v = v128_load(ptr.add(i * 4).cast::<v128>());
            let p = i8x16_shuffle::<0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0>(v, v);
            let dp = ptr.add(i * 3);
            v128_store64_lane::<0>(p, dp.cast::<u64>());
            v128_store32_lane::<2>(p, dp.add(8).cast::<u32>());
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

#[inline]
fn vp8_idct_1d_i32x4(c: [v128; 4]) -> [v128; 4] {
    let sin = i32x4_splat(VP8_SINPI8SQRT2);
    let cos = i32x4_splat(VP8_COSPI8SQRT2MINUS1);
    let a1 = i32x4_add(c[0], c[2]);
    let b1 = i32x4_sub(c[0], c[2]);
    let c1_sin = i32x4_shr(i32x4_mul(c[1], sin), 16);
    let c3_sin = i32x4_shr(i32x4_mul(c[3], sin), 16);
    let c1_cos = i32x4_add(c[1], i32x4_shr(i32x4_mul(c[1], cos), 16));
    let c3_cos = i32x4_add(c[3], i32x4_shr(i32x4_mul(c[3], cos), 16));
    let t = i32x4_sub(c1_sin, c3_cos);
    let d = i32x4_add(c1_cos, c3_sin);
    [
        i32x4_add(a1, d),
        i32x4_add(b1, t),
        i32x4_sub(b1, t),
        i32x4_sub(a1, d),
    ]
}

/// RFC 6386 §14.4 VP8 4x4 inverse DCT and saturating add using `simd128`.
#[inline]
pub(crate) fn vp8_idct_4x4_add(dst: &mut [u8], stride: usize, coeffs: &[i32; 16]) {
    let Some(need) = stride.checked_mul(3).and_then(|v| v.checked_add(4)) else {
        return;
    };
    if stride < 4 || dst.len() < need {
        return;
    }
    let cp = coeffs.as_ptr();
    // SAFETY: `coeffs` is 16 readable `i32`s (64 bytes).
    let rows = unsafe {
        [
            v128_load(cp.cast::<v128>()),
            v128_load(cp.add(4).cast::<v128>()),
            v128_load(cp.add(8).cast::<v128>()),
            v128_load(cp.add(12).cast::<v128>()),
        ]
    };
    // Unsigned compare catches `i32x4_abs(i32::MIN) == 0x8000_0000` as well as `|c| > 15_000`.
    let mx = u32x4_max(
        u32x4_max(i32x4_abs(rows[0]), i32x4_abs(rows[1])),
        u32x4_max(i32x4_abs(rows[2]), i32x4_abs(rows[3])),
    );
    if v128_any_true(u32x4_gt(mx, u32x4_splat(15_000))) {
        scalar::vp8_idct_4x4_add(dst, stride, coeffs);
        return;
    }
    let c = vp8_idct_1d_i32x4(rows);
    let tmp = transpose_4x4_f32(c[0], c[1], c[2], c[3]);
    let four = i32x4_splat(4);
    let oc = vp8_idct_1d_i32x4(tmp).map(|v| i32x4_shr(i32x4_add(v, four), 3));
    let or = transpose_4x4_f32(oc[0], oc[1], oc[2], oc[3]);
    let r01 = i16x8_narrow_i32x4(or[0], or[1]);
    let r23 = i16x8_narrow_i32x4(or[2], or[3]);
    let dp = dst.as_mut_ptr();
    // SAFETY: `stride >= 4` and `dst.len() >= 3 * stride + 4`; `v128_*32*` are unaligned.
    unsafe {
        let mut d = v128_load32_zero(dp.cast::<u32>());
        d = v128_load32_lane::<1>(d, dp.add(stride).cast::<u32>());
        d = v128_load32_lane::<2>(d, dp.add(2 * stride).cast::<u32>());
        d = v128_load32_lane::<3>(d, dp.add(3 * stride).cast::<u32>());
        let s01 = i16x8_add_sat(u16x8_extend_low_u8x16(d), r01);
        let s23 = i16x8_add_sat(u16x8_extend_high_u8x16(d), r23);
        let out = u8x16_narrow_i16x8(s01, s23);
        v128_store32_lane::<0>(out, dp.cast::<u32>());
        v128_store32_lane::<1>(out, dp.add(stride).cast::<u32>());
        v128_store32_lane::<2>(out, dp.add(2 * stride).cast::<u32>());
        v128_store32_lane::<3>(out, dp.add(3 * stride).cast::<u32>());
    }
}

#[inline]
fn vp8_yuv_to_rgb_x8(y16: v128, u16v: v128, v16: v128) -> (v128, v128, v128) {
    let cy = i32x4_splat(VP8_Y_COEFF);
    let cvr = i32x4_splat(VP8_VR_COEFF);
    let cug = i32x4_splat(VP8_UG_COEFF);
    let cvg = i32x4_splat(VP8_VG_COEFF);
    let cub = i32x4_splat(VP8_UB_COEFF);
    let rb = i32x4_splat(VP8_R_BIAS);
    let gb = i32x4_splat(VP8_G_BIAS);
    let bb = i32x4_splat(VP8_B_BIAS);
    let eval4 = |y4: v128, u4: v128, v4: v128| {
        let yy = i32x4_mul(y4, cy);
        let r = i32x4_shr(i32x4_add(i32x4_add(yy, i32x4_mul(v4, cvr)), rb), 14);
        let g = i32x4_shr(
            i32x4_add(
                i32x4_sub(i32x4_sub(yy, i32x4_mul(u4, cug)), i32x4_mul(v4, cvg)),
                gb,
            ),
            14,
        );
        let b = i32x4_shr(i32x4_add(i32x4_add(yy, i32x4_mul(u4, cub)), bb), 14);
        (r, g, b)
    };
    let (rl, gl, bl) = eval4(
        i32x4_extend_low_i16x8(y16),
        i32x4_extend_low_i16x8(u16v),
        i32x4_extend_low_i16x8(v16),
    );
    let (rh, gh, bh) = eval4(
        i32x4_extend_high_i16x8(y16),
        i32x4_extend_high_i16x8(u16v),
        i32x4_extend_high_i16x8(v16),
    );
    let rn = i16x8_narrow_i32x4(rl, rh);
    let gn = i16x8_narrow_i32x4(gl, gh);
    let bn = i16x8_narrow_i32x4(bl, bh);
    (
        u8x16_narrow_i16x8(rn, rn),
        u8x16_narrow_i16x8(gn, gn),
        u8x16_narrow_i16x8(bn, bn),
    )
}

/// Upsample one VP8 YUV420 row and convert to interleaved RGB8 (`BPP = 3`) or RGBA8 (`BPP = 4`).
#[inline]
pub(crate) fn vp8_upsample_yuv_row<const BPP: usize>(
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
    let three = i16x8_splat(3);
    let eight = i16x8_splat(8);
    let opaque = u8x16_splat(255);
    let alpha_mask = u32x4_splat(0xFF00_0000);
    let upsample8 = |nl: v128, nr: v128, fl: v128, fr: v128| {
        let a = i16x8_add(i16x8_mul(nl, three), fl);
        let b = i16x8_add(i16x8_mul(nr, three), fr);
        let o0 = u16x8_shr(i16x8_add(i16x8_add(i16x8_mul(a, three), b), eight), 4);
        let o1 = u16x8_shr(i16x8_add(i16x8_add(a, i16x8_mul(b, three)), eight), 4);
        (
            i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(o0, o1),
            i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(o0, o1),
        )
    };
    let mut k = 0usize;
    while k + 8 <= pairs {
        let x1 = 2 * k + 1;
        let o1 = x1 * BPP;
        // SAFETY: `k + 9 <= uv_w` and `x1 + 16 <= 2 * uv_w - 1 <= width <= out.len() / BPP`.
        unsafe {
            let (ulo, uhi) = upsample8(
                u16x8_extend_low_u8x16(v128_load64_zero(u_near.as_ptr().add(k).cast::<u64>())),
                u16x8_extend_low_u8x16(v128_load64_zero(u_near.as_ptr().add(k + 1).cast::<u64>())),
                u16x8_extend_low_u8x16(v128_load64_zero(u_far.as_ptr().add(k).cast::<u64>())),
                u16x8_extend_low_u8x16(v128_load64_zero(u_far.as_ptr().add(k + 1).cast::<u64>())),
            );
            let (vlo, vhi) = upsample8(
                u16x8_extend_low_u8x16(v128_load64_zero(v_near.as_ptr().add(k).cast::<u64>())),
                u16x8_extend_low_u8x16(v128_load64_zero(v_near.as_ptr().add(k + 1).cast::<u64>())),
                u16x8_extend_low_u8x16(v128_load64_zero(v_far.as_ptr().add(k).cast::<u64>())),
                u16x8_extend_low_u8x16(v128_load64_zero(v_far.as_ptr().add(k + 1).cast::<u64>())),
            );
            let yv = v128_load(y.as_ptr().add(x1).cast::<v128>());
            let halves = [
                (u16x8_extend_low_u8x16(yv), ulo, vlo, 0usize),
                (u16x8_extend_high_u8x16(yv), uhi, vhi, 8 * BPP),
            ];
            let base = out.as_mut_ptr().add(o1);
            for (yh, uh, vh, off) in halves {
                let (r8, g8, b8) = vp8_yuv_to_rgb_x8(yh, uh, vh);
                let dp = base.add(off);
                if BPP == 3 {
                    store_rgb8_x8(dp, r8, g8, b8);
                } else {
                    let rg = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                        r8, g8,
                    );
                    let ba = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                        b8, opaque,
                    );
                    let mut p0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg, ba);
                    let mut p1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg, ba);
                    if preserve_alpha {
                        p0 = v128_bitselect(v128_load(dp.cast::<v128>()), p0, alpha_mask);
                        p1 = v128_bitselect(v128_load(dp.add(16).cast::<v128>()), p1, alpha_mask);
                    }
                    v128_store(dp.cast::<v128>(), p0);
                    v128_store(dp.add(16).cast::<v128>(), p1);
                }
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

#[inline]
fn piz_wdec14_quad_v128(a: v128, c: v128, b: v128, d: v128) -> (v128, v128, v128, v128) {
    let i10 = i16x8_sub(a, i16x8_shr(b, 1));
    let i00 = i16x8_add(i10, b);
    let i11 = i16x8_sub(c, i16x8_shr(d, 1));
    let i01 = i16x8_add(i11, d);
    let o01 = i16x8_sub(i00, i16x8_shr(i01, 1));
    let o00 = i16x8_add(o01, i01);
    let o11 = i16x8_sub(i10, i16x8_shr(i11, 1));
    let o10 = i16x8_add(o11, i11);
    (o00, o01, o10, o11)
}

/// OpenEXR PIZ 14-bit inverse 2D Haar wavelet step (`ox1 = 1, ox2 = 2`) using `simd128`.
#[inline]
pub(crate) fn exr_piz_wdec14_rows_p1(row0: &mut [u16], row1: &mut [u16]) {
    let n = row0.len().min(row1.len());
    let (a16, ar) = row0[..n].as_chunks_mut::<16>();
    let (b16, br) = row1[..n].as_chunks_mut::<16>();
    for (ac, bc) in a16.iter_mut().zip(b16.iter_mut()) {
        let ap = ac.as_mut_ptr();
        let bp = bc.as_mut_ptr();
        // SAFETY: `ac` and `bc` are disjoint 16-`u16` (32-byte) arrays; `v128_*` are unaligned.
        unsafe {
            let r0l = v128_load(ap.cast::<v128>());
            let r0h = v128_load(ap.add(8).cast::<v128>());
            let r1l = v128_load(bp.cast::<v128>());
            let r1h = v128_load(bp.add(8).cast::<v128>());
            let p00 = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(r0l, r0h);
            let p01 = i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(r0l, r0h);
            let p10 = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(r1l, r1h);
            let p11 = i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(r1l, r1h);
            let (o00, o01, o10, o11) = piz_wdec14_quad_v128(p00, p01, p10, p11);
            v128_store(
                ap.cast::<v128>(),
                i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(o00, o01),
            );
            v128_store(
                ap.add(8).cast::<v128>(),
                i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(o00, o01),
            );
            v128_store(
                bp.cast::<v128>(),
                i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(o10, o11),
            );
            v128_store(
                bp.add(8).cast::<v128>(),
                i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(o10, o11),
            );
        }
    }
    scalar::exr_piz_wdec14_rows_p1(ar, br);
}

/// OpenEXR PIZ 14-bit inverse 2D Haar wavelet step (`ox1 = 2, ox2 = 4`) using `simd128`.
#[inline]
pub(crate) fn exr_piz_wdec14_rows_p2(row0: &mut [u16], row1: &mut [u16]) {
    let n = row0.len().min(row1.len());
    let (a16, ar) = row0[..n].as_chunks_mut::<16>();
    let (b16, br) = row1[..n].as_chunks_mut::<16>();
    let even_mask = u32x4_splat(0x0000_FFFF);
    for (ac, bc) in a16.iter_mut().zip(b16.iter_mut()) {
        let ap = ac.as_mut_ptr();
        let bp = bc.as_mut_ptr();
        // SAFETY: `ac` and `bc` are disjoint 16-`u16` (32-byte) arrays; `v128_*` are unaligned.
        unsafe {
            let r0l = v128_load(ap.cast::<v128>());
            let r0h = v128_load(ap.add(8).cast::<v128>());
            let r1l = v128_load(bp.cast::<v128>());
            let r1h = v128_load(bp.add(8).cast::<v128>());
            let p00 = i32x4_shuffle::<0, 2, 4, 6>(r0l, r0h);
            let p01 = i32x4_shuffle::<1, 3, 5, 7>(r0l, r0h);
            let p10 = i32x4_shuffle::<0, 2, 4, 6>(r1l, r1h);
            let p11 = i32x4_shuffle::<1, 3, 5, 7>(r1l, r1h);
            let (o00, o01, o10, o11) = piz_wdec14_quad_v128(p00, p01, p10, p11);
            let n0l = i32x4_shuffle::<0, 4, 1, 5>(o00, o01);
            let n0h = i32x4_shuffle::<2, 6, 3, 7>(o00, o01);
            let n1l = i32x4_shuffle::<0, 4, 1, 5>(o10, o11);
            let n1h = i32x4_shuffle::<2, 6, 3, 7>(o10, o11);
            v128_store(ap.cast::<v128>(), v128_bitselect(n0l, r0l, even_mask));
            v128_store(
                ap.add(8).cast::<v128>(),
                v128_bitselect(n0h, r0h, even_mask),
            );
            v128_store(bp.cast::<v128>(), v128_bitselect(n1l, r1l, even_mask));
            v128_store(
                bp.add(8).cast::<v128>(),
                v128_bitselect(n1h, r1h, even_mask),
            );
        }
    }
    scalar::exr_piz_wdec14_rows_p2(ar, br);
}

/// Add a constant signed residual `dc` (saturated to `0..=255`) to an 8-bit `w × h` block.
#[inline]
pub(crate) fn av1_add_dc_u8(dst: &mut [u8], stride: usize, w: usize, h: usize, dc: i16) {
    if dc == 0 || !av1_rect_fits(dst.len(), stride, w, h) {
        return;
    }
    let pos = dc > 0;
    let mag = if pos {
        (dc as u16).min(255) as u8
    } else {
        (-i32::from(dc)).min(255) as u8
    };
    let mv = u8x16_splat(mag);
    let apply = |x: v128| {
        if pos {
            u8x16_add_sat(x, mv)
        } else {
            u8x16_sub_sat(x, mv)
        }
    };
    for i in 0..h {
        let row = &mut dst[i * stride..i * stride + w];
        let (c16, rem) = row.as_chunks_mut::<16>();
        for blk in c16 {
            let p = blk.as_mut_ptr().cast::<v128>();
            // SAFETY: `blk` is 16 readable/writable bytes; `v128_*` are unaligned.
            unsafe { v128_store(p, apply(v128_load(p))) };
        }
        let (c8, tail) = rem.as_chunks_mut::<8>();
        for blk in c8 {
            store_px_u64::<8>(apply(load_px_u64::<8>(blk)), blk);
        }
        for px in tail {
            *px = if pos {
                px.saturating_add(mag)
            } else {
                px.saturating_sub(mag)
            };
        }
    }
}

/// Convert one 8-bit planar AV1 Y'CbCr row to interleaved RGB8 in exact non-FMA `f32` order.
#[inline]
pub(crate) fn av1_yuv8_to_rgb_row(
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
    let y_off = f32x4_splat(p.y_off);
    let y_scale = f32x4_splat(p.y_scale);
    let c_mid = f32x4_splat(p.c_mid);
    let c_scale = f32x4_splat(p.c_scale);
    let k_rcr = f32x4_splat(p.k_rcr);
    let k_bcb = f32x4_splat(p.k_bcb);
    let k_gcb = f32x4_splat(p.k_gcb);
    let k_gcr = f32x4_splat(p.k_gcr);
    let eval4 = |y4: v128, u4: v128, v4: v128| {
        let yn = f32x4_mul(f32x4_sub(f32x4_convert_u32x4(y4), y_off), y_scale);
        let cb = f32x4_mul(f32x4_sub(f32x4_convert_u32x4(u4), c_mid), c_scale);
        let cr = f32x4_mul(f32x4_sub(f32x4_convert_u32x4(v4), c_mid), c_scale);
        let r = f32x4_add(yn, f32x4_mul(k_rcr, cr));
        let g = f32x4_sub(f32x4_sub(yn, f32x4_mul(k_gcb, cb)), f32x4_mul(k_gcr, cr));
        let b = f32x4_add(yn, f32x4_mul(k_bcb, cb));
        (
            quantize_unorm8_x4(r),
            quantize_unorm8_x4(g),
            quantize_unorm8_x4(b),
        )
    };
    let (yc, yr) = y[..n].as_chunks::<8>();
    let (oc, or) = out[..n].as_chunks_mut::<8>();
    for (ci, (y8, dst8)) in yc.iter().zip(oc.iter_mut()).enumerate() {
        // SAFETY: `y8` is 8 bytes, `dst8` is 24 bytes, and `u`/`v` have `>= 4` (`sx1`) or `>= 8`
        // bytes remaining because `(ci + 1) * 8 <= n <= max_n`.
        unsafe {
            let (u8v, v8v) = if sx1 {
                let ui = ci * 4;
                let u4 = v128_load32_zero(u.as_ptr().add(ui).cast::<u32>());
                let v4 = v128_load32_zero(v.as_ptr().add(ui).cast::<u32>());
                (
                    i8x16_shuffle::<0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0>(u4, u4),
                    i8x16_shuffle::<0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0>(v4, v4),
                )
            } else {
                let ui = ci * 8;
                (
                    v128_load64_zero(u.as_ptr().add(ui).cast::<u64>()),
                    v128_load64_zero(v.as_ptr().add(ui).cast::<u64>()),
                )
            };
            let y16 = u16x8_extend_low_u8x16(v128_load64_zero(y8.as_ptr().cast::<u64>()));
            let u16v = u16x8_extend_low_u8x16(u8v);
            let v16 = u16x8_extend_low_u8x16(v8v);
            let (rl, gl, bl) = eval4(
                u32x4_extend_low_u16x8(y16),
                u32x4_extend_low_u16x8(u16v),
                u32x4_extend_low_u16x8(v16),
            );
            let (rh, gh, bh) = eval4(
                u32x4_extend_high_u16x8(y16),
                u32x4_extend_high_u16x8(u16v),
                u32x4_extend_high_u16x8(v16),
            );
            let rn = i16x8_narrow_i32x4(rl, rh);
            let gn = i16x8_narrow_i32x4(gl, gh);
            let bn = i16x8_narrow_i32x4(bl, bh);
            store_rgb8_x8(
                dst8.as_mut_ptr().cast::<u8>(),
                u8x16_narrow_i16x8(rn, rn),
                u8x16_narrow_i16x8(gn, gn),
                u8x16_narrow_i16x8(bn, bn),
            );
        }
    }
    if !yr.is_empty() {
        let done = yc.len() * 8;
        let u_off = if sx1 { done >> 1 } else { done };
        scalar::av1_yuv8_to_rgb_row(yr, &u[u_off..], &v[u_off..], or, sx1, p);
    }
}

/// 8-bit AV1 §7.11.2.6 smooth intra prediction using `simd128`.
#[inline]
pub(crate) fn av1_intra_smooth_u8(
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
    let tr_v = u16x8_splat(tr);
    let c256 = u16x8_splat(256);
    let c128 = u16x8_splat(128);
    let one = u16x8_splat(1);
    match mode {
        Av1SmoothMode::Both => {
            if wx.len() < w || wy.len() < h {
                return;
            }
            for i in 0..h {
                let sy = u16::from(wy[i]);
                let sy_v = u16x8_splat(sy);
                let isy_bl = (256 - sy) * bl;
                let isy_bl_v = u16x8_splat(isy_bl);
                let li = u16::from(left[i]);
                let li_v = u16x8_splat(li);
                let row = &mut dst[i * stride..i * stride + w];
                let (rc, rr) = row.as_chunks_mut::<8>();
                let (ac, ar) = above.as_chunks::<8>();
                let (wc, wr) = wx[..w].as_chunks::<8>();
                for ((out, a8), w8) in rc.iter_mut().zip(ac).zip(wc) {
                    let av = u16x8_extend_low_u8x16(load_px_u64::<8>(a8));
                    let sx = u16x8_extend_low_u8x16(load_px_u64::<8>(w8));
                    let vs = i16x8_add(i16x8_mul(av, sy_v), isy_bl_v);
                    let hs = i16x8_add(i16x8_mul(sx, li_v), i16x8_mul(i16x8_sub(c256, sx), tr_v));
                    let half = i16x8_sub(u16x8_avgr(vs, hs), v128_and(v128_xor(vs, hs), one));
                    let res = u16x8_shr(i16x8_add(half, c128), 8);
                    store_px_u64::<8>(u8x16_narrow_i16x8(res, res), out);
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
                let sy = u16::from(wy[i]);
                let sy_v = u16x8_splat(sy);
                let isy_bl = (256 - sy) * bl + 128;
                let isy_bl_v = u16x8_splat(isy_bl);
                let row = &mut dst[i * stride..i * stride + w];
                let (rc, rr) = row.as_chunks_mut::<8>();
                let (ac, ar) = above.as_chunks::<8>();
                for (out, a8) in rc.iter_mut().zip(ac) {
                    let av = u16x8_extend_low_u8x16(load_px_u64::<8>(a8));
                    let res = u16x8_shr(i16x8_add(i16x8_mul(av, sy_v), isy_bl_v), 8);
                    store_px_u64::<8>(u8x16_narrow_i16x8(res, res), out);
                }
                for (out, &au) in rr.iter_mut().zip(ar) {
                    *out = ((sy * u16::from(au) + isy_bl) >> 8) as u8;
                }
            }
        }
        Av1SmoothMode::Horiz => {
            if wx.len() < w {
                return;
            }
            for i in 0..h {
                let li = u16::from(left[i]);
                let li_v = u16x8_splat(li);
                let row = &mut dst[i * stride..i * stride + w];
                let (rc, rr) = row.as_chunks_mut::<8>();
                let (wc, wr) = wx[..w].as_chunks::<8>();
                for (out, w8) in rc.iter_mut().zip(wc) {
                    let sx = u16x8_extend_low_u8x16(load_px_u64::<8>(w8));
                    let hs = i16x8_add(
                        i16x8_add(i16x8_mul(sx, li_v), i16x8_mul(i16x8_sub(c256, sx), tr_v)),
                        c128,
                    );
                    let res = u16x8_shr(hs, 8);
                    store_px_u64::<8>(u8x16_narrow_i16x8(res, res), out);
                }
                for (out, &sxu) in rr.iter_mut().zip(wr) {
                    let sx = u16::from(sxu);
                    *out = ((sx * li + (256 - sx) * tr + 128) >> 8) as u8;
                }
            }
        }
    }
}

/// 8-bit AV1 §7.11.2.2 Paeth intra prediction using `simd128`.
#[inline]
pub(crate) fn av1_intra_paeth_u8(dst: &mut [u8], stride: usize, above: &[u8], left: &[u8], tl: u8) {
    let w = above.len();
    let h = left.len();
    if !av1_rect_fits(dst.len(), stride, w, h) {
        return;
    }
    let tl16 = i16x8_splat(i16::from(tl));
    let (ac, ar) = above.as_chunks::<8>();
    for (i, &lu) in left.iter().enumerate() {
        let l16 = i16x8_splat(i16::from(lu));
        let db = i16x8_sub(l16, tl16);
        let pt = i16x8_abs(db);
        let row = &mut dst[i * stride..i * stride + w];
        let (rc, rr) = row.as_chunks_mut::<8>();
        for (out, a8) in rc.iter_mut().zip(ac) {
            let a16 = u16x8_extend_low_u8x16(load_px_u64::<8>(a8));
            let da = i16x8_sub(a16, tl16);
            let pl = i16x8_abs(da);
            let ptl = i16x8_abs(i16x8_add(da, db));
            let bc = v128_bitselect(a16, tl16, i16x8_le(pt, ptl));
            let pred = v128_bitselect(l16, bc, i16x8_le(pl, i16x8_min(pt, ptl)));
            store_px_u64::<8>(u8x16_narrow_i16x8(pred, pred), out);
        }
        for (d, &au) in rr.iter_mut().zip(ar) {
            *d = paeth_predict(lu, au, tl);
        }
    }
}

#[inline]
fn av1_sum_dc_ctx_simd128(src: &[u8]) -> i32 {
    if src.len() == 16 {
        // SAFETY: `src.len() == 16`; `v128_load` accepts arbitrary alignment.
        let v = unsafe { v128_load(src.as_ptr().cast::<v128>()) };
        let s8 = i8x16_shr(v, 6);
        let s16 = i16x8_extadd_pairwise_i8x16(s8);
        let s32 = i32x4_extadd_pairwise_i16x8(s16);
        let s64 = i64x2_add(i64x2_extend_low_i32x4(s32), i64x2_extend_high_i32x4(s32));
        (i64x2_extract_lane::<0>(s64) + i64x2_extract_lane::<1>(s64)) as i32
    } else {
        scalar::av1_sum_dc_ctx_scalar(src)
    }
}

/// WebAssembly `simd128` implementation of [`crate::av1_decode_coeffs_2d`] (zero FMA).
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
    let ops_u = (
        scalar::av1_step_packed4_scalar::<true>,
        av1_sum_dc_ctx_simd128,
        scalar::av1_cdf_step,
    );
    let ops_n = (
        scalar::av1_step_packed4_scalar::<false>,
        av1_sum_dc_ctx_simd128,
        scalar::av1_cdf_step,
    );
    match (p.update_cdf, p.diag_h16) {
        (true, true) => scalar::av1_decode_coeffs_2d_core::<true, true, _, _, _>(
            msac, data, cdfs, bufs, scan, p, ops_u,
        ),
        (true, false) => scalar::av1_decode_coeffs_2d_core::<true, false, _, _, _>(
            msac, data, cdfs, bufs, scan, p, ops_u,
        ),
        (false, true) => scalar::av1_decode_coeffs_2d_core::<false, true, _, _, _>(
            msac, data, cdfs, bufs, scan, p, ops_n,
        ),
        (false, false) => scalar::av1_decode_coeffs_2d_core::<false, false, _, _, _>(
            msac, data, cdfs, bufs, scan, p, ops_n,
        ),
    }
}

const CRX_INV53_OVF_MASK: i32 = !0x1FFF_FFFF;
const CRX_DQ_VAL_OVF_MASK: i32 = !0x0003_FFFF;

#[inline(always)]
fn crx_fold_abs_w(v: v128) -> v128 {
    // `i32x4_abs(i32::MIN)` wraps to `0x8000_0000`, keeping bit 31 set for overflow masks.
    i32x4_abs(v)
}

pub(crate) fn crx_inv53_h_i32(l: &[i32], h: &[i32], has_left: bool, out: &mut [i32]) {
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
    let two = i32x4_splat(2);
    let mut ovf = i32x4_splat(0);

    // SAFETY: `end >= 9`, so `l[1..5]`, `h[h_off..h_off+4]`, and `h[1+h_off..5+h_off]` fit.
    let (mut e_cur, mut hc_cur) = unsafe {
        let lv = v128_load(lp.add(1).cast());
        let hp = v128_load(hp_base.add(h_off).cast());
        let hc = v128_load(hp_base.add(1 + h_off).cast());
        ovf = v128_or(ovf, crx_fold_abs_w(lv));
        ovf = v128_or(ovf, crx_fold_abs_w(hp));
        ovf = v128_or(ovf, crx_fold_abs_w(hc));
        let d = i32x4_shr(i32x4_add(i32x4_add(hp, hc), two), 2);
        (i32x4_sub(lv, d), hc)
    };

    let mut i = 1usize;
    while i + 8 <= end {
        // SAFETY: `i + 8 <= end <= min(nl, h.len() - h_off)` and `2*i + 8 < 2*(i+7) < n`.
        unsafe {
            let j = i + 4;
            let lv = v128_load(lp.add(j).cast());
            let hp = v128_load(hp_base.add(j + h_off - 1).cast());
            let hc_next = v128_load(hp_base.add(j + h_off).cast());
            ovf = v128_or(ovf, crx_fold_abs_w(lv));
            ovf = v128_or(ovf, crx_fold_abs_w(hc_next));
            let d = i32x4_shr(i32x4_add(i32x4_add(hp, hc_next), two), 2);
            let e_next = i32x4_sub(lv, d);

            let e1 = i32x4_shuffle::<1, 2, 3, 4>(e_cur, e_next);
            let o = i32x4_add(hc_cur, i32x4_shr(i32x4_add(e_cur, e1), 1));
            v128_store(op.add(2 * i).cast(), i32x4_shuffle::<0, 4, 1, 5>(e_cur, o));
            v128_store(
                op.add(2 * i + 4).cast(),
                i32x4_shuffle::<2, 6, 3, 7>(e_cur, o),
            );

            e_cur = e_next;
            hc_cur = hc_next;
        }
        i += 4;
    }

    if v128_any_true(v128_and(ovf, i32x4_splat(CRX_INV53_OVF_MASK))) {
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

pub(crate) fn crx_inv53_v_even_i32(lo: &[i32], hp: &[i32], hc: &[i32], dst: &mut [i32]) {
    let n = lo.len().min(hp.len()).min(hc.len()).min(dst.len());
    let two = i32x4_splat(2);
    let mut ovf = i32x4_splat(0);
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n <= min(lo, hp, hc, dst).len()`.
        unsafe {
            let vl = v128_load(lo.as_ptr().add(x).cast());
            let vp = v128_load(hp.as_ptr().add(x).cast());
            let vc = v128_load(hc.as_ptr().add(x).cast());
            ovf = v128_or(ovf, crx_fold_abs_w(vl));
            ovf = v128_or(ovf, crx_fold_abs_w(vp));
            ovf = v128_or(ovf, crx_fold_abs_w(vc));
            let dv = i32x4_shr(i32x4_add(i32x4_add(vp, vc), two), 2);
            v128_store(dst.as_mut_ptr().add(x).cast(), i32x4_sub(vl, dv));
        }
        x += 4;
    }
    if v128_any_true(v128_and(ovf, i32x4_splat(CRX_INV53_OVF_MASK))) {
        scalar::crx_inv53_v_even_i32(lo, hp, hc, dst);
        return;
    }
    if x < n {
        scalar::crx_inv53_v_even_i32(&lo[x..n], &hp[x..n], &hc[x..n], &mut dst[x..n]);
    }
}

pub(crate) fn crx_inv53_v_odd_i32(hi: &[i32], e0: &[i32], e1: &[i32], dst: &mut [i32]) {
    let n = hi.len().min(e0.len()).min(e1.len()).min(dst.len());
    let mut ovf = i32x4_splat(0);
    let mut x = 0usize;
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n <= min(hi, e0, e1, dst).len()`.
        unsafe {
            let vh = v128_load(hi.as_ptr().add(x).cast());
            let v0 = v128_load(e0.as_ptr().add(x).cast());
            let v1 = v128_load(e1.as_ptr().add(x).cast());
            ovf = v128_or(ovf, crx_fold_abs_w(vh));
            ovf = v128_or(ovf, crx_fold_abs_w(v0));
            ovf = v128_or(ovf, crx_fold_abs_w(v1));
            let avg = i32x4_shr(i32x4_add(v0, v1), 1);
            v128_store(dst.as_mut_ptr().add(x).cast(), i32x4_add(vh, avg));
        }
        x += 4;
    }
    if v128_any_true(v128_and(ovf, i32x4_splat(CRX_INV53_OVF_MASK))) {
        scalar::crx_inv53_v_odd_i32(hi, e0, e1, dst);
        return;
    }
    if x < n {
        scalar::crx_inv53_v_odd_i32(&hi[x..n], &e0[x..n], &e1[x..n], &mut dst[x..n]);
    }
}

#[inline(always)]
fn crx_sat_mul_bounds(step: i32) -> (i32, i32, i32, i32) {
    debug_assert!(step != 0 && step != 1);
    if step > 0 {
        (i32::MIN / step, i32::MAX / step, i32::MIN, i32::MAX)
    } else if step == -1 {
        (-i32::MAX, i32::MAX, i32::MAX, i32::MIN)
    } else {
        (i32::MAX / step, i32::MIN / step, i32::MAX, i32::MIN)
    }
}

#[inline(always)]
fn crx_sat_mul_x4(v: v128, vs: v128, vlo: v128, vhi: v128, slo: v128, shi: v128) -> v128 {
    let prod = i32x4_mul(v, vs);
    let clamped_lo = v128_bitselect(slo, prod, i32x4_lt(v, vlo));
    v128_bitselect(shi, clamped_lo, i32x4_gt(v, vhi))
}

pub(crate) fn crx_dequant_row_i32(row: &mut [i32], step: i32) {
    if step == 1 {
        return;
    }
    if step == 0 {
        row.fill(0);
        return;
    }
    let n = row.len();
    let vs = i32x4_splat(step);
    let (lo, hi, sat_lo, sat_hi) = crx_sat_mul_bounds(step);
    let vlo = i32x4_splat(lo);
    let vhi = i32x4_splat(hi);
    let slo = i32x4_splat(sat_lo);
    let shi = i32x4_splat(sat_hi);
    let abs_s = step.unsigned_abs();
    let mut x = 0usize;
    let ptr = row.as_mut_ptr();
    // Choose the largest power-of-two half-range `2^p` with `2^p * |step| <= i32::MAX`
    // so `((v + 2^p) as u32) < 2^(p + 1)` checks overflow in one `i32x4_add` per vector,
    // amortized across 4 vectors (16 `i32`s) per `v128_any_true`.
    let limit = (i32::MAX as u32) / abs_s;
    if limit >= 2 {
        let p = (31 - limit.leading_zeros()).min(30);
        let bias = i32x4_splat(1i32 << p);
        let ovf_mask = u32x4_splat(!((1u32 << (p + 1)) - 1));
        while x + 16 <= n {
            // SAFETY: `x + 16 <= n == row.len()`, so four contiguous `v128`s are in bounds.
            unsafe {
                let vp = ptr.add(x).cast::<v128>();
                let v0 = v128_load(vp);
                let v1 = v128_load(vp.add(1));
                let v2 = v128_load(vp.add(2));
                let v3 = v128_load(vp.add(3));
                let o01 = v128_or(i32x4_add(v0, bias), i32x4_add(v1, bias));
                let o23 = v128_or(i32x4_add(v2, bias), i32x4_add(v3, bias));
                if !v128_any_true(v128_and(v128_or(o01, o23), ovf_mask)) {
                    v128_store(vp, i32x4_mul(v0, vs));
                    v128_store(vp.add(1), i32x4_mul(v1, vs));
                    v128_store(vp.add(2), i32x4_mul(v2, vs));
                    v128_store(vp.add(3), i32x4_mul(v3, vs));
                } else {
                    v128_store(vp, crx_sat_mul_x4(v0, vs, vlo, vhi, slo, shi));
                    v128_store(vp.add(1), crx_sat_mul_x4(v1, vs, vlo, vhi, slo, shi));
                    v128_store(vp.add(2), crx_sat_mul_x4(v2, vs, vlo, vhi, slo, shi));
                    v128_store(vp.add(3), crx_sat_mul_x4(v3, vs, vlo, vhi, slo, shi));
                }
            }
            x += 16;
        }
    }
    while x + 4 <= n {
        // SAFETY: `x + 4 <= n == row.len()`.
        unsafe {
            let vp = ptr.add(x).cast::<v128>();
            let v = v128_load(vp);
            v128_store(vp, crx_sat_mul_x4(v, vs, vlo, vhi, slo, shi));
        }
        x += 4;
    }
    for slot in &mut row[x..n] {
        *slot = slot.saturating_mul(step);
    }
}

#[inline(always)]
fn crx_sat_mul_pair_x4(v: v128, s: v128) -> v128 {
    let p_lo = i64x2_extmul_low_i32x4(v, s);
    let p_hi = i64x2_extmul_high_i32x4(v, s);
    let vmin = i64x2_splat(i64::from(i32::MIN));
    let vmax = i64x2_splat(i64::from(i32::MAX));
    let c_lo = v128_bitselect(
        vmax,
        v128_bitselect(vmin, p_lo, i64x2_lt(p_lo, vmin)),
        i64x2_gt(p_lo, vmax),
    );
    let c_hi = v128_bitselect(
        vmax,
        v128_bitselect(vmin, p_hi, i64x2_lt(p_hi, vmin)),
        i64x2_gt(p_hi, vmax),
    );
    i32x4_shuffle::<0, 2, 4, 6>(c_lo, c_hi)
}

#[inline(always)]
unsafe fn crx_dequant_qp_16(
    vp: *mut v128,
    s: [v128; 4],
    vbias: v128,
    vmask: v128,
    sbias: v128,
    smask: v128,
) {
    // SAFETY: Caller guarantees `vp[0..4]` (16 `i32`s) are valid for reads and writes.
    unsafe {
        let v0 = v128_load(vp);
        let v1 = v128_load(vp.add(1));
        let v2 = v128_load(vp.add(2));
        let v3 = v128_load(vp.add(3));
        let vo = v128_or(
            v128_or(i32x4_add(v0, vbias), i32x4_add(v1, vbias)),
            v128_or(i32x4_add(v2, vbias), i32x4_add(v3, vbias)),
        );
        let so = v128_or(
            v128_or(i32x4_add(s[0], sbias), i32x4_add(s[1], sbias)),
            v128_or(i32x4_add(s[2], sbias), i32x4_add(s[3], sbias)),
        );
        let ovf = v128_or(v128_and(vo, vmask), v128_and(so, smask));
        if !v128_any_true(ovf) {
            // `|v| <= 2^18` and `|s| <= 4096` => `|v * s| <= 2^30 < i32::MAX`.
            v128_store(vp, i32x4_mul(v0, s[0]));
            v128_store(vp.add(1), i32x4_mul(v1, s[1]));
            v128_store(vp.add(2), i32x4_mul(v2, s[2]));
            v128_store(vp.add(3), i32x4_mul(v3, s[3]));
        } else {
            v128_store(vp, crx_sat_mul_pair_x4(v0, s[0]));
            v128_store(vp.add(1), crx_sat_mul_pair_x4(v1, s[1]));
            v128_store(vp.add(2), crx_sat_mul_pair_x4(v2, s[2]));
            v128_store(vp.add(3), crx_sat_mul_pair_x4(v3, s[3]));
        }
    }
}

pub(crate) fn crx_dequant_qp_row_i32(row: &mut [i32], steps: &[i32], x_shift: u32) {
    if steps.is_empty() {
        return;
    }
    if x_shift > 2 {
        let span = 1usize << x_shift.min(31);
        let last = steps.len() - 1;
        for (q, chunk) in row.chunks_mut(span).enumerate() {
            crx_dequant_row_i32(chunk, steps[q.min(last)]);
        }
        return;
    }
    let n = row.len();
    let slen = steps.len();
    let last = slen - 1;
    let vbias = i32x4_splat(1 << 18);
    let vmask = u32x4_splat(!0x7_FFFF);
    let sbias = i32x4_splat(1 << 12);
    let smask16 = u32x4_splat(!0x1FFF);
    let mut x = 0usize;
    let sp = steps.as_ptr();
    let rp = row.as_mut_ptr();
    match x_shift {
        2 => {
            while x + 16 <= n && (x >> 2) + 4 <= slen {
                // SAFETY: `(x >> 2) + 4 <= slen` and `x + 16 <= n`.
                unsafe {
                    let sv = v128_load(sp.add(x >> 2).cast::<v128>());
                    let s = [
                        i32x4_shuffle::<0, 0, 0, 0>(sv, sv),
                        i32x4_shuffle::<1, 1, 1, 1>(sv, sv),
                        i32x4_shuffle::<2, 2, 2, 2>(sv, sv),
                        i32x4_shuffle::<3, 3, 3, 3>(sv, sv),
                    ];
                    crx_dequant_qp_16(rp.add(x).cast::<v128>(), s, vbias, vmask, sbias, smask16);
                }
                x += 16;
            }
        }
        1 => {
            while x + 16 <= n && (x >> 1) + 8 <= slen {
                // SAFETY: `(x >> 1) + 8 <= slen` and `x + 16 <= n`.
                unsafe {
                    let sv0 = v128_load(sp.add(x >> 1).cast::<v128>());
                    let sv1 = v128_load(sp.add((x >> 1) + 4).cast::<v128>());
                    let s = [
                        i32x4_shuffle::<0, 0, 1, 1>(sv0, sv0),
                        i32x4_shuffle::<2, 2, 3, 3>(sv0, sv0),
                        i32x4_shuffle::<0, 0, 1, 1>(sv1, sv1),
                        i32x4_shuffle::<2, 2, 3, 3>(sv1, sv1),
                    ];
                    crx_dequant_qp_16(rp.add(x).cast::<v128>(), s, vbias, vmask, sbias, smask16);
                }
                x += 16;
            }
        }
        _ => {
            while x + 16 <= n && x + 16 <= slen {
                // SAFETY: `x + 16 <= slen` and `x + 16 <= n`.
                unsafe {
                    let svp = sp.add(x).cast::<v128>();
                    let s = [
                        v128_load(svp),
                        v128_load(svp.add(1)),
                        v128_load(svp.add(2)),
                        v128_load(svp.add(3)),
                    ];
                    crx_dequant_qp_16(rp.add(x).cast::<v128>(), s, vbias, vmask, sbias, smask16);
                }
                x += 16;
            }
        }
    }
    let mask = i32x4_splat(CRX_DQ_VAL_OVF_MASK);
    let smask = i32x4_splat(!0x0FFF);
    while x + 4 <= n {
        let vs = match x_shift {
            2 => i32x4_splat(steps[(x >> 2).min(last)]),
            1 => {
                let q = x >> 1;
                let s0 = steps[q.min(last)];
                let s1 = steps[(q + 1).min(last)];
                i32x4(s0, s0, s1, s1)
            }
            _ => {
                if x + 4 <= slen {
                    // SAFETY: `x + 4 <= steps.len()`.
                    unsafe { v128_load(sp.add(x).cast()) }
                } else {
                    break;
                }
            }
        };
        // SAFETY: `x + 4 <= row.len()`.
        let v = unsafe { v128_load(row.as_ptr().add(x).cast()) };
        let ovf = v128_or(
            v128_and(crx_fold_abs_w(v), mask),
            v128_and(crx_fold_abs_w(vs), smask),
        );
        if !v128_any_true(ovf) {
            // SAFETY: `x + 4 <= row.len()`; `|v| <= 2^18` and `|s| <= 4096` => `|v*s| <= 2^30`.
            unsafe { v128_store(row.as_mut_ptr().add(x).cast(), i32x4_mul(v, vs)) };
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

pub(crate) fn crx_clamp_i32_to_u16(src: &[i32], dst: &mut [u16], max_val: u16) -> bool {
    let n = src.len().min(dst.len());
    let vmax_s = i32x4_splat(i32::from(max_val));
    let vmax_u = u32x4_splat(u32::from(max_val));
    let mut bad = i32x4_splat(0);
    let mut x = 0usize;
    while x + 8 <= n {
        // SAFETY: `x + 8 <= n <= min(src.len(), dst.len())`.
        unsafe {
            let v0 = v128_load(src.as_ptr().add(x).cast());
            let v1 = v128_load(src.as_ptr().add(x + 4).cast());
            bad = v128_or(bad, u32x4_gt(v0, vmax_u));
            bad = v128_or(bad, u32x4_gt(v1, vmax_u));
            let pk = u16x8_narrow_i32x4(i32x4_min(v0, vmax_s), i32x4_min(v1, vmax_s));
            v128_store(dst.as_mut_ptr().add(x).cast(), pk);
        }
        x += 8;
    }
    let mut ok = !v128_any_true(bad);
    if x < n {
        ok &= scalar::crx_clamp_i32_to_u16(&src[x..n], &mut dst[x..n], max_val);
    }
    ok
}

#[inline(always)]
unsafe fn rw2_unpack_lsb14_8(sp: *const u8, hi32: v128, hi16: v128, mask: v128) -> v128 {
    // Load the two 7-byte (56-bit) quartets `sp[0..8]` and `sp[7..15]` into `u64x2` lanes
    // (both strictly inside the 16-byte packet), then widen 4×14 -> 2×28@32 -> 4×14@16 with
    // two shifts, two blends, and one mask — zero byte shuffles, swizzles, or multiplies.
    // SAFETY: Caller guarantees `sp[0..16]` is readable (`sp + 7 + 8 == sp + 15 <= sp + 16`).
    let q = unsafe {
        let lo = v128_load64_zero(sp.cast::<u64>());
        v128_load64_lane::<1>(lo, sp.add(7).cast::<u64>())
    };
    let t = v128_bitselect(u64x2_shl(q, 4), q, hi32);
    let u = v128_bitselect(u32x4_shl(t, 2), t, hi16);
    v128_and(u, mask)
}

pub(crate) fn rw2_unpack_lsb14_9_u16(src: &[u8], dst: &mut [u16]) -> usize {
    let n = (src.len() / 16).min(dst.len() / 9);
    let hi32 = u64x2_splat(0xFFFF_FFFF_0000_0000);
    let hi16 = u32x4_splat(0xFFFF_0000);
    let mask = u16x8_splat(0x3FFF);
    let mut sp = src.as_ptr();
    let mut dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n <= min(src.len()/16, dst.len()/9)`, so `sp[0..32]` and `dp[0..18]` fit.
        unsafe {
            let o0 = rw2_unpack_lsb14_8(sp, hi32, hi16, mask);
            let o1 = rw2_unpack_lsb14_8(sp.add(16), hi32, hi16, mask);
            let s8_0 = u16::from_le(sp.add(14).cast::<u16>().read_unaligned()) & 0x3FFF;
            let s8_1 = u16::from_le(sp.add(30).cast::<u16>().read_unaligned()) & 0x3FFF;
            v128_store(dp.cast(), o0);
            *dp.add(8) = s8_0;
            v128_store(dp.add(9).cast(), o1);
            *dp.add(17) = s8_1;
            sp = sp.add(32);
            dp = dp.add(18);
        }
        i += 2;
    }
    if i < n {
        // SAFETY: `i < n`, so `sp[0..16]` and `dp[0..9]` fit.
        unsafe {
            v128_store(dp.cast(), rw2_unpack_lsb14_8(sp, hi32, hi16, mask));
            *dp.add(8) = u16::from_le(sp.add(14).cast::<u16>().read_unaligned()) & 0x3FFF;
        }
    }
    n
}

pub(crate) mod demosaic_kernels {
    use core::arch::wasm32::*;

    #[inline(always)]
    fn safe_disc_nonneg_f64(a: v128, b: v128, eps_sq: v128, half: v128, dmax: v128) -> v128 {
        // Callers guarantee `a, b` are each in `[+0.0, +Inf]` or `NaN`, so whenever
        // `eps_sq < sum <= f64::MAX` both are finite non-negative and `0.0 <= a / sum <= 1.0`.
        let sum = f64x2_add(a, b);
        let ok = v128_and(f64x2_gt(sum, eps_sq), f64x2_le(sum, dmax));
        let q = f64x2_div(a, sum);
        v128_bitselect(q, half, ok)
    }

    #[inline]
    fn safe_disc_f32(a: v128, b: v128) -> v128 {
        let sum = f32x4_add(a, b);
        let ok = v128_and(
            f32x4_gt(sum, f32x4_splat(1.0e-12)),
            f32x4_le(sum, f32x4_splat(f32::MAX)),
        );
        let q = f32x4_div(a, sum);
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let q = v128_bitselect(zero, q, f32x4_lt(q, zero));
        let q = v128_bitselect(one, q, f32x4_gt(q, one));
        v128_bitselect(q, f32x4_splat(0.5), ok)
    }

    #[inline(always)]
    fn safe_disc_pos_f64(a: v128, b: v128, half: v128, dmax: v128) -> v128 {
        // Callers guarantee `a, b` are each in `[1e-5, +Inf]` or `NaN`, so whenever
        // `sum <= f64::MAX` we already have `sum >= 2e-5 > 1e-12` and `0.0 <= a / sum <= 1.0`.
        let sum = f64x2_add(a, b);
        let q = f64x2_div(a, sum);
        v128_bitselect(q, half, f64x2_le(sum, dmax))
    }

    #[inline(always)]
    fn green_ratio_f64(g_n: v128, c: v128, c_2: v128, num: v128, two_eps: v128) -> v128 {
        let den = f64x2_add(f64x2_add(c, c_2), two_eps);
        let est = f64x2_mul(g_n, f64x2_div(num, den));
        v128_bitselect(g_n, est, f64x2_eq(c, c_2))
    }

    /// Loads `[p[0], p[1]]` as `f64x2` (unaligned 8-byte read).
    ///
    /// # Safety
    /// Caller must ensure `p..p.add(2)` is valid for reads.
    #[inline(always)]
    unsafe fn load2_f64_ptr(p: *const f32) -> v128 {
        // SAFETY: caller guarantees at least 2 readable `f32`s (8 bytes) at `p`.
        f64x2_promote_low_f32x4(unsafe { v128_load64_zero(p.cast::<u64>()) })
    }

    /// Loads `[p[0], p[2]]` as `f64x2` from a 4-`f32` window.
    ///
    /// # Safety
    /// Caller must ensure `p..p.add(4)` is valid for reads.
    #[inline(always)]
    unsafe fn load_s2_f64_ptr(p: *const f32) -> v128 {
        // SAFETY: caller guarantees at least 4 readable `f32`s (16 bytes) at `p`.
        let v = unsafe { v128_load(p.cast::<v128>()) };
        f64x2_promote_low_f32x4(i32x4_shuffle::<0, 2, 0, 2>(v, v))
    }

    pub(crate) fn bayer_rcd_vh_dir_row_f32(rows: [&[f32]; 5], out: &mut [f32]) {
        let min_row = rows.iter().map(|r| r.len()).min().unwrap_or(0);
        let n = out.len().min(min_row.saturating_sub(4));
        let [rm2, rm1, r0, rp1, rp2] = rows;
        let mut i = 0usize;
        if n >= 2 {
            let half = f64x2_splat(0.5);
            let k16 = f64x2_splat(0.0625);
            let zero = f64x2_splat(0.0);
            let eps_sq = f64x2_splat(1e-12);
            let dmax = f64x2_splat(f64::MAX);
            let (rm2_p, rm1_p, r0_p, rp1_p, rp2_p) = (
                rm2.as_ptr(),
                rm1.as_ptr(),
                r0.as_ptr(),
                rp1.as_ptr(),
                rp2.as_ptr(),
            );
            let out_p = out.as_mut_ptr();
            // SAFETY: `n >= 2` implies `min_row >= n + 4 >= 6`. Initial 8-byte loads read
            // `r0[0..4]`, `rm1[1..3]`, and `rp1[1..3]`. Inside the loop `i + 2 <= n` implies
            // `i + 6 <= min_row` and `i + 2 <= out.len()`, so all 8-byte reads stay within
            // `rows[*][i..i + 6]` and `v128_store64_lane` writes `out[i..i + 2]`.
            unsafe {
                let mut w2 = load2_f64_ptr(r0_p);
                let mut c = load2_f64_ptr(r0_p.add(2));
                let mut nw = load2_f64_ptr(rm1_p.add(1));
                let mut sw = load2_f64_ptr(rp1_p.add(1));
                let mut d_nw = f64x2_abs(f64x2_sub(nw, sw));
                while i + 2 <= n {
                    // `c + c` matches `2.0 * c` bit-for-bit in IEEE 754 (incl. `-0.0` and `±Inf`).
                    let c2 = f64x2_add(c, c);
                    // Phase 1: horizontal row-0 terms (1 new load; shifts reuse `w2`/`c`).
                    let e2 = load2_f64_ptr(r0_p.add(i + 4));
                    let w1 = i64x2_shuffle::<1, 2>(w2, c);
                    let e1 = i64x2_shuffle::<1, 2>(c, e2);
                    let h_core = f64x2_add(
                        f64x2_abs(f64x2_sub(w1, e1)),
                        f64x2_abs(f64x2_sub(f64x2_sub(c2, w2), e2)),
                    );
                    let h_x = f64x2_abs(f64x2_sub(c, f64x2_mul(half, f64x2_add(w1, e1))));
                    w2 = c;

                    // Phase 2: `rm1`/`rp1` diagonals & vertical center (2 new loads; `|n1 - s1|`
                    // is the shifted overlap of `d_nw = |nw - sw|` and `d_ne = |ne - se|`).
                    let ne = load2_f64_ptr(rm1_p.add(i + 3));
                    let se = load2_f64_ptr(rp1_p.add(i + 3));
                    let h_diff = f64x2_add(
                        h_core,
                        f64x2_mul(
                            half,
                            f64x2_add(f64x2_abs(f64x2_sub(nw, ne)), f64x2_abs(f64x2_sub(sw, se))),
                        ),
                    );
                    let n1 = i64x2_shuffle::<1, 2>(nw, ne);
                    let s1 = i64x2_shuffle::<1, 2>(sw, se);
                    let v_x = f64x2_abs(f64x2_sub(c, f64x2_mul(half, f64x2_add(n1, s1))));
                    nw = ne;
                    sw = se;
                    c = e2;

                    let d_ne = f64x2_abs(f64x2_sub(ne, se));
                    let d_ns = i64x2_shuffle::<1, 2>(d_nw, d_ne);
                    let v_diag = f64x2_mul(half, f64x2_add(d_nw, d_ne));
                    d_nw = d_ne;

                    // Phase 3: outer vertical taps, tie-break & non-negative discriminant.
                    let n2 = load2_f64_ptr(rm2_p.add(i + 2));
                    let s2 = load2_f64_ptr(rp2_p.add(i + 2));
                    let v_diff = f64x2_add(
                        f64x2_add(d_ns, f64x2_abs(f64x2_sub(f64x2_sub(c2, n2), s2))),
                        v_diag,
                    );
                    // `f64x2_pmax(zero, x)` returns `x` iff `0.0 < x`, else `+0.0` (matching
                    // `f64::max(x, 0.0)` for `NaN` and `±Inf`; `-(v_x - h_x) == h_x - v_x`).
                    let dv = f64x2_sub(v_x, h_x);
                    let tie = f64x2_pmax(zero, f64x2_abs(dv));
                    let tie2 = f64x2_mul(f64x2_mul(k16, tie), tie);
                    let v_gt = f64x2_gt(dv, zero);
                    let v_stat = f64x2_add(f64x2_mul(v_diff, v_diff), v128_and(tie2, v_gt));
                    let h_stat = f64x2_add(f64x2_mul(h_diff, h_diff), v128_andnot(tie2, v_gt));
                    let res = f32x4_demote_f64x2_zero(safe_disc_nonneg_f64(
                        v_stat, h_stat, eps_sq, half, dmax,
                    ));
                    v128_store64_lane::<0>(res, out_p.add(i).cast::<u64>());
                    i += 2;
                }
            }
        }
        if i < n {
            crate::scalar::bayer_rcd_vh_dir_row_f32(
                [&rm2[i..], &rm1[i..], &r0[i..], &rp1[i..], &rp2[i..]],
                &mut out[i..n],
            );
        }
    }

    pub(crate) fn bayer_rcd_green_row_f32(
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
        let eps = f64x2_splat(1e-5);
        let two = f64x2_splat(2.0);
        let two_eps = f64x2_splat(2.0 * 1e-5);
        let half = f64x2_splat(0.5);
        let eighth = f64x2_splat(0.125);
        let zero = f64x2_splat(0.0);
        let fmax = f64x2_splat(f64::from(f32::MAX));
        let dmax = f64x2_splat(f64::MAX);
        let (rm3_p, rm2_p, rm1_p, r0_p, rp1_p, rp2_p, rp3_p) = (
            rm3.as_ptr(),
            rm2.as_ptr(),
            rm1.as_ptr(),
            r0.as_ptr(),
            rp1.as_ptr(),
            rp2.as_ptr(),
            rp3.as_ptr(),
        );
        let (vm1_p, v0_p, vp1_p) = (vm1.as_ptr(), v0.as_ptr(), vp1.as_ptr());
        let out_p = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 2 <= n {
            let b = 2 * i;
            // SAFETY: `i + 2 <= n` implies `min_row >= 2 * (i + 2) + 5 = b + 9`,
            // `min_vh >= 2 * (i + 2) + 1 = b + 5`, and `out.len() >= i + 2`.
            // All `v128_load`s stay within `rows[*][b..b + 9]` and `vh_rows[*][b..b + 5]`,
            // and `v128_store64_lane` writes `out[i..i + 2]`.
            unsafe {
                // Phase 1: horizontal estimate (3 overlapping loads cover `r0[b..b + 9]`;
                // `g_w` and `c` reuse already-promoted `f64x2` lanes via `i64x2_shuffle`).
                let r0a = v128_load(r0_p.add(b).cast::<v128>());
                let r0b = v128_load(r0_p.add(b + 4).cast::<v128>());
                let r0c = v128_load(r0_p.add(b + 5).cast::<v128>());
                let g_w3 = f64x2_promote_low_f32x4(i32x4_shuffle::<0, 2, 0, 2>(r0a, r0a));
                let c_w2 = f64x2_promote_low_f32x4(i32x4_shuffle::<1, 3, 1, 3>(r0a, r0a));
                let g_e = f64x2_promote_low_f32x4(i32x4_shuffle::<0, 2, 0, 2>(r0b, r0b));
                let c_e2 = f64x2_promote_low_f32x4(i32x4_shuffle::<1, 3, 1, 3>(r0b, r0b));
                let g_w = i64x2_shuffle::<1, 2>(g_w3, g_e);
                let c = i64x2_shuffle::<1, 2>(c_w2, c_e2);
                let num = f64x2_mul(two, f64x2_add(c, eps));
                let we_mid = f64x2_mul(half, f64x2_abs(f64x2_sub(g_w, g_e)));

                let w_est = green_ratio_f64(g_w, c, c_w2, num, two_eps);
                let w_grad = f64x2_add(
                    f64x2_add(
                        f64x2_add(eps, f64x2_abs(f64x2_sub(c, c_w2))),
                        f64x2_abs(f64x2_sub(g_w, g_w3)),
                    ),
                    we_mid,
                );

                let g_e3 = f64x2_promote_low_f32x4(i32x4_shuffle::<1, 3, 1, 3>(r0c, r0c));
                let e_est = green_ratio_f64(g_e, c, c_e2, num, two_eps);
                let e_grad = f64x2_add(
                    f64x2_add(
                        f64x2_add(eps, f64x2_abs(f64x2_sub(c, c_e2))),
                        f64x2_abs(f64x2_sub(g_e, g_e3)),
                    ),
                    we_mid,
                );
                let h_est = f64x2_add(
                    w_est,
                    f64x2_mul(
                        f64x2_sub(e_est, w_est),
                        safe_disc_pos_f64(w_grad, e_grad, half, dmax),
                    ),
                );

                // Phase 2: vertical estimate (keeps only `c`, `num`, `h_est` live).
                let b3 = b + 3;
                let g_n = load_s2_f64_ptr(rm1_p.add(b3));
                let g_s = load_s2_f64_ptr(rp1_p.add(b3));
                let ns_mid = f64x2_mul(half, f64x2_abs(f64x2_sub(g_n, g_s)));

                let c_n2 = load_s2_f64_ptr(rm2_p.add(b3));
                let g_n3 = load_s2_f64_ptr(rm3_p.add(b3));
                let n_est = green_ratio_f64(g_n, c, c_n2, num, two_eps);
                let n_grad = f64x2_add(
                    f64x2_add(
                        f64x2_add(eps, f64x2_abs(f64x2_sub(c, c_n2))),
                        f64x2_abs(f64x2_sub(g_n, g_n3)),
                    ),
                    ns_mid,
                );

                let c_s2 = load_s2_f64_ptr(rp2_p.add(b3));
                let g_s3 = load_s2_f64_ptr(rp3_p.add(b3));
                let s_est = green_ratio_f64(g_s, c, c_s2, num, two_eps);
                let s_grad = f64x2_add(
                    f64x2_add(
                        f64x2_add(eps, f64x2_abs(f64x2_sub(c, c_s2))),
                        f64x2_abs(f64x2_sub(g_s, g_s3)),
                    ),
                    ns_mid,
                );
                let v_est = f64x2_add(
                    n_est,
                    f64x2_mul(
                        f64x2_sub(s_est, n_est),
                        safe_disc_pos_f64(n_grad, s_grad, half, dmax),
                    ),
                );

                // Phase 3: directional blend & finite clamp (preserving `-0.0` via `pmax`).
                let v0a = v128_load(v0_p.add(b).cast::<v128>());
                let v0b = v128_load(v0_p.add(b + 1).cast::<v128>());
                let vh_n = load_s2_f64_ptr(vm1_p.add(b + 1));
                let vh_s = load_s2_f64_ptr(vp1_p.add(b + 1));
                let vh_w = f64x2_promote_low_f32x4(i32x4_shuffle::<0, 2, 0, 2>(v0a, v0a));
                let vh_c = f64x2_promote_low_f32x4(i32x4_shuffle::<1, 3, 1, 3>(v0a, v0a));
                let vh_e = f64x2_promote_low_f32x4(i32x4_shuffle::<1, 3, 1, 3>(v0b, v0b));
                let vh_sum = f64x2_add(f64x2_add(f64x2_add(vh_n, vh_s), vh_w), vh_e);
                let vh = f64x2_add(f64x2_mul(half, vh_c), f64x2_mul(eighth, vh_sum));
                let g = f64x2_add(v_est, f64x2_mul(f64x2_sub(h_est, v_est), vh));
                let fin = f64x2_le(f64x2_abs(g), dmax);
                let gc = f64x2_pmin(f64x2_pmax(g, zero), fmax);
                let res = f32x4_demote_f64x2_zero(v128_and(gc, fin));
                v128_store64_lane::<0>(res, out_p.add(i).cast::<u64>());
            }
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

    pub(crate) fn bayer_amaze_hv_row_f32(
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
        let eps = f32x4_splat(1.0e-5);
        let half = f32x4_splat(0.5);
        let sign = if first_is_chroma {
            f32x4(1.0, -1.0, 1.0, -1.0)
        } else {
            f32x4(-1.0, 1.0, -1.0, 1.0)
        };
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n <= min_row - 6`, so `i..i+10` fits in every row.
            let (w3, w2, w1, c, e1, e2, e3, n3, n2, n1, s1v, s2, s3) = unsafe {
                let p0 = r0.as_ptr().add(i);
                (
                    v128_load(p0.cast()),
                    v128_load(p0.add(1).cast()),
                    v128_load(p0.add(2).cast()),
                    v128_load(p0.add(3).cast()),
                    v128_load(p0.add(4).cast()),
                    v128_load(p0.add(5).cast()),
                    v128_load(p0.add(6).cast()),
                    v128_load(rm3.as_ptr().add(i + 3).cast()),
                    v128_load(rm2.as_ptr().add(i + 3).cast()),
                    v128_load(rm1.as_ptr().add(i + 3).cast()),
                    v128_load(rp1.as_ptr().add(i + 3).cast()),
                    v128_load(rp2.as_ptr().add(i + 3).cast()),
                    v128_load(rp3.as_ptr().add(i + 3).cast()),
                )
            };
            let we_abs = f32x4_abs(f32x4_sub(w1, e1));
            let we_mid = f32x4_mul(half, we_abs);
            let cw2 = f32x4_sub(c, w2);
            let ce2 = f32x4_sub(c, e2);
            let gw = f32x4_add(
                f32x4_add(f32x4_add(eps, f32x4_abs(cw2)), f32x4_abs(f32x4_sub(w1, w3))),
                we_mid,
            );
            let ge = f32x4_add(
                f32x4_add(f32x4_add(eps, f32x4_abs(ce2)), f32x4_abs(f32x4_sub(e1, e3))),
                we_mid,
            );
            let t_h = safe_disc_f32(gw, ge);
            let est_w = f32x4_add(w1, f32x4_mul(half, cw2));
            let est_e = f32x4_add(e1, f32x4_mul(half, ce2));
            let ha_h = f32x4_add(est_w, f32x4_mul(f32x4_sub(est_e, est_w), t_h));
            let out_cd_h = f32x4_mul(sign, f32x4_sub(ha_h, c));
            let out_dh = f32x4_add(
                we_abs,
                f32x4_abs(f32x4_sub(c, f32x4_mul(half, f32x4_add(w2, e2)))),
            );

            let ns_abs = f32x4_abs(f32x4_sub(n1, s1v));
            let ns_mid = f32x4_mul(half, ns_abs);
            let cn2 = f32x4_sub(c, n2);
            let cs2 = f32x4_sub(c, s2);
            let gn = f32x4_add(
                f32x4_add(f32x4_add(eps, f32x4_abs(cn2)), f32x4_abs(f32x4_sub(n1, n3))),
                ns_mid,
            );
            let gs = f32x4_add(
                f32x4_add(
                    f32x4_add(eps, f32x4_abs(cs2)),
                    f32x4_abs(f32x4_sub(s1v, s3)),
                ),
                ns_mid,
            );
            let t_v = safe_disc_f32(gn, gs);
            let est_n = f32x4_add(n1, f32x4_mul(half, cn2));
            let est_s = f32x4_add(s1v, f32x4_mul(half, cs2));
            let ha_v = f32x4_add(est_n, f32x4_mul(f32x4_sub(est_s, est_n), t_v));
            let out_cd_v = f32x4_mul(sign, f32x4_sub(ha_v, c));
            let out_dv = f32x4_add(
                ns_abs,
                f32x4_abs(f32x4_sub(c, f32x4_mul(half, f32x4_add(n2, s2)))),
            );
            // SAFETY: `i + 4 <= n` fits in all four output slices.
            unsafe {
                v128_store(cd_h.as_mut_ptr().add(i).cast(), out_cd_h);
                v128_store(cd_v.as_mut_ptr().add(i).cast(), out_cd_v);
                v128_store(dh.as_mut_ptr().add(i).cast(), out_dh);
                v128_store(dv.as_mut_ptr().add(i).cast(), out_dv);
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

    pub(crate) fn bayer_amaze_var_row_f32(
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
        let k1 = f32x4_splat(0.0625);
        let k4 = f32x4_splat(0.25);
        let k6 = f32x4_splat(0.375);
        let half = f32x4_splat(0.5);
        let mut i = 0usize;
        // Split horizontal and vertical passes to keep live XMM/GPR counts below spill
        // thresholds and reuse shifted adjacent horizontal differences (1 load/sub/abs per 4 px).
        if n >= 8 {
            let ph = cd_h_row.as_ptr();
            let eh_p = eh.as_mut_ptr();
            let mh_p = mu_h.as_mut_ptr();
            let (vm2_p, vm1_p, v0_p, vp1_p, vp2_p) = (
                vm2.as_ptr(),
                vm1.as_ptr(),
                v0.as_ptr(),
                vp1.as_ptr(),
                vp2.as_ptr(),
            );
            let ev_p = ev.as_mut_ptr();
            let mv_p = mu_v.as_mut_ptr();
            let h_end = (n - 4) & !3;
            // SAFETY: `n >= 8` implies `cd_h_row.len() >= n + 4 >= 12` and `h_end <= n - 4`
            // (a multiple of 4). Initial loads read `cd_h_row[0..8]`. For every `j < h_end`
            // (step 4), `j + 4 <= h_end <= n - 4`, so `j + 12 <= h_end + 8 <= n + 4`; thus
            // `cd_h_row[j + 8..j + 12]`, `cd_v_rows[*][j..j + 4]`, and
            // `eh/ev/mu_h/mu_v[j..j + 4]` are all strictly in bounds.
            unsafe {
                let mut hm2 = v128_load(ph.cast());
                let mut hp2 = v128_load(ph.add(4).cast());
                let mut hm1 = i32x4_shuffle::<1, 2, 3, 4>(hm2, hp2);
                let mut d0 = f32x4_abs(f32x4_sub(hm1, hm2));
                let mut j = 0usize;
                while j < h_end {
                    let h0 = i32x4_shuffle::<2, 3, 4, 5>(hm2, hp2);
                    let hp1 = i32x4_shuffle::<3, 4, 5, 6>(hm2, hp2);
                    let mh = f32x4_add(
                        f32x4_add(
                            f32x4_mul(k1, f32x4_add(hm2, hp2)),
                            f32x4_mul(k4, f32x4_add(hm1, hp1)),
                        ),
                        f32x4_mul(k6, h0),
                    );
                    let h_nxt = v128_load(ph.add(j + 8).cast());
                    let hm1_nxt = i32x4_shuffle::<1, 2, 3, 4>(hp2, h_nxt);
                    let d_nxt = f32x4_abs(f32x4_sub(hm1_nxt, hp2));
                    let d1 = i32x4_shuffle::<1, 2, 3, 4>(d0, d_nxt);
                    let d2 = i32x4_shuffle::<2, 3, 4, 5>(d0, d_nxt);
                    let d3 = i32x4_shuffle::<3, 4, 5, 6>(d0, d_nxt);
                    let ehv = f32x4_add(f32x4_add(d1, d2), f32x4_mul(half, f32x4_add(d0, d3)));
                    v128_store(eh_p.add(j).cast(), ehv);
                    v128_store(mh_p.add(j).cast(), mh);
                    hm2 = hp2;
                    hp2 = h_nxt;
                    hm1 = hm1_nxt;
                    d0 = d_nxt;
                    j += 4;
                }
                let mut j = 0usize;
                while j < h_end {
                    let a = v128_load(vm2_p.add(j).cast());
                    let b = v128_load(vm1_p.add(j).cast());
                    let c = v128_load(v0_p.add(j).cast());
                    let d = v128_load(vp1_p.add(j).cast());
                    let e = v128_load(vp2_p.add(j).cast());
                    let mv = f32x4_add(
                        f32x4_add(
                            f32x4_mul(k1, f32x4_add(a, e)),
                            f32x4_mul(k4, f32x4_add(b, d)),
                        ),
                        f32x4_mul(k6, c),
                    );
                    let evv = f32x4_add(
                        f32x4_add(f32x4_abs(f32x4_sub(c, b)), f32x4_abs(f32x4_sub(c, d))),
                        f32x4_mul(
                            half,
                            f32x4_add(f32x4_abs(f32x4_sub(b, a)), f32x4_abs(f32x4_sub(d, e))),
                        ),
                    );
                    v128_store(ev_p.add(j).cast(), evv);
                    v128_store(mv_p.add(j).cast(), mv);
                    j += 4;
                }
            }
            i = h_end;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`, so `cd_h_row[i..i+8]` and `cd_v_rows[*][i..i+4]` fit.
            let (hm2, hm1, h0, hp1, hp2, a, b, c, d, e) = unsafe {
                let ph = cd_h_row.as_ptr().add(i);
                (
                    v128_load(ph.cast()),
                    v128_load(ph.add(1).cast()),
                    v128_load(ph.add(2).cast()),
                    v128_load(ph.add(3).cast()),
                    v128_load(ph.add(4).cast()),
                    v128_load(vm2.as_ptr().add(i).cast()),
                    v128_load(vm1.as_ptr().add(i).cast()),
                    v128_load(v0.as_ptr().add(i).cast()),
                    v128_load(vp1.as_ptr().add(i).cast()),
                    v128_load(vp2.as_ptr().add(i).cast()),
                )
            };
            let mh = f32x4_add(
                f32x4_add(
                    f32x4_mul(k1, f32x4_add(hm2, hp2)),
                    f32x4_mul(k4, f32x4_add(hm1, hp1)),
                ),
                f32x4_mul(k6, h0),
            );
            let ehv = f32x4_add(
                f32x4_add(f32x4_abs(f32x4_sub(h0, hm1)), f32x4_abs(f32x4_sub(h0, hp1))),
                f32x4_mul(
                    half,
                    f32x4_add(
                        f32x4_abs(f32x4_sub(hm1, hm2)),
                        f32x4_abs(f32x4_sub(hp1, hp2)),
                    ),
                ),
            );
            let mv = f32x4_add(
                f32x4_add(
                    f32x4_mul(k1, f32x4_add(a, e)),
                    f32x4_mul(k4, f32x4_add(b, d)),
                ),
                f32x4_mul(k6, c),
            );
            let evv = f32x4_add(
                f32x4_add(f32x4_abs(f32x4_sub(c, b)), f32x4_abs(f32x4_sub(c, d))),
                f32x4_mul(
                    half,
                    f32x4_add(f32x4_abs(f32x4_sub(b, a)), f32x4_abs(f32x4_sub(d, e))),
                ),
            );
            // SAFETY: `i + 4 <= n` fits in all four output slices.
            unsafe {
                v128_store(eh.as_mut_ptr().add(i).cast(), ehv);
                v128_store(ev.as_mut_ptr().add(i).cast(), evv);
                v128_store(mu_h.as_mut_ptr().add(i).cast(), mh);
                v128_store(mu_v.as_mut_ptr().add(i).cast(), mv);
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

/// M25 AV1 encode & animated-sequence `wasm32::simd128` kernels.
///
/// Built strictly from safe `core::arch::wasm32` value intrinsics and
/// fixed-size `as_chunks` loads/stores (zero `unsafe` blocks, zero FMA,
/// bit-exact with [`crate::scalar`]).
pub(crate) mod av1_enc_seq_kernels {
    use core::arch::wasm32::*;

    use crate::scalar::{
        self, av1_quant_valid, av1_recip_div_u32, av1_rect_fits, av1_yuv420_pair_width,
    };
    use crate::{Av1QuantParams, Av1RgbToYuvParams};

    #[inline(always)]
    fn load_u8x16(b: &[u8; 16]) -> v128 {
        let (lo, hi) = b.split_at(8);
        let l = u64::from_le_bytes([lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7]]);
        let h = u64::from_le_bytes([hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]]);
        u64x2(l, h)
    }

    #[inline(always)]
    fn store_u8x16(dst: &mut [u8; 16], v: v128) {
        dst[..8].copy_from_slice(&u64x2_extract_lane::<0>(v).to_le_bytes());
        dst[8..].copy_from_slice(&u64x2_extract_lane::<1>(v).to_le_bytes());
    }

    #[inline(always)]
    fn load_rgba4(px: &[[u8; 4]; 4]) -> v128 {
        u32x4(
            u32::from_le_bytes(px[0]),
            u32::from_le_bytes(px[1]),
            u32::from_le_bytes(px[2]),
            u32::from_le_bytes(px[3]),
        )
    }

    #[inline(always)]
    fn store_rgba4(dst: &mut [[u8; 4]; 4], v: v128) {
        dst[0] = u32x4_extract_lane::<0>(v).to_le_bytes();
        dst[1] = u32x4_extract_lane::<1>(v).to_le_bytes();
        dst[2] = u32x4_extract_lane::<2>(v).to_le_bytes();
        dst[3] = u32x4_extract_lane::<3>(v).to_le_bytes();
    }

    #[inline(always)]
    fn load_i32x4(a: &[i32; 4]) -> v128 {
        i32x4(a[0], a[1], a[2], a[3])
    }

    #[inline(always)]
    fn store_i32x4(dst: &mut [i32; 4], v: v128) {
        *dst = [
            i32x4_extract_lane::<0>(v),
            i32x4_extract_lane::<1>(v),
            i32x4_extract_lane::<2>(v),
            i32x4_extract_lane::<3>(v),
        ];
    }

    #[inline(always)]
    fn load_u16x8(a: &[u16; 8]) -> v128 {
        u16x8(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
    }

    #[inline(always)]
    fn hsum_u32x4(v: v128) -> u64 {
        u64::from(u32x4_extract_lane::<0>(v))
            + u64::from(u32x4_extract_lane::<1>(v))
            + u64::from(u32x4_extract_lane::<2>(v))
            + u64::from(u32x4_extract_lane::<3>(v))
    }

    /// Exact `v.clamp(0.0, 255.0).round() as u8` across 4 `f32` lanes (`NaN -> 0`,
    /// ties away from zero, `0.49999997 -> 0`).
    #[inline(always)]
    fn clamp_round_u8_x4(v: v128) -> v128 {
        let clamped = f32x4_pmin(f32x4_splat(255.0), f32x4_pmax(f32x4_splat(0.0), v));
        let floored = f32x4_floor(clamped);
        let frac = f32x4_sub(clamped, floored);
        let round_up = f32x4_ge(frac, f32x4_splat(0.5));
        i32x4_sub(i32x4_trunc_sat_f32x4(floored), round_up)
    }

    #[inline(always)]
    fn pack_u8x4(v: v128) -> [u8; 4] {
        let n16 = u16x8_narrow_i32x4(v, v);
        let n8 = u8x16_narrow_i16x8(n16, n16);
        u32x4_extract_lane::<0>(n8).to_le_bytes()
    }

    #[inline(always)]
    fn pack_u8x8(lo: v128, hi: v128) -> [u8; 8] {
        let n16 = u16x8_narrow_i32x4(lo, hi);
        let n8 = u8x16_narrow_i16x8(n16, n16);
        u64x2_extract_lane::<0>(n8).to_le_bytes()
    }

    #[inline]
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

        let z = i32x4_splat(0);
        let one = u32x4_splat(1);
        let lim_lo = i32x4_splat(-(1 << 28));
        let lim_hi = i32x4_splat(1 << 28);
        let v_bias = i32x4_splat(ac_bias);
        let v_q = i32x4_splat(p.ac_q);
        let v_max_q = u32x4_splat(max_q_ac as u32);
        let ac_u = p.ac_q as u32;
        let recip = av1_recip_div_u32(ac_u);
        let (v_mul, sh) = match recip {
            Some((mul, k)) => (u32x4_splat(mul), k),
            None => (z, ac_u.trailing_zeros()),
        };
        let is_pow2 = recip.is_none();
        let mut max_eob = z;

        let (cc, _) = coeff[..count].as_chunks::<4>();
        let (qc, _) = quant[..count].as_chunks_mut::<4>();
        let (ic, _) = iscan[..count].as_chunks::<4>();
        let mut oor = false;
        for (ci, ((c4, q4), i4)) in cc.iter().zip(qc.iter_mut()).zip(ic.iter()).enumerate() {
            let c = load_i32x4(c4);
            if v128_any_true(v128_or(i32x4_lt(c, lim_lo), i32x4_gt(c, lim_hi))) {
                oor = true;
                break;
            }
            let a = i32x4_abs(c);
            let ad = if denom == 2 { i32x4_shl(a, 1) } else { a };
            let num = i32x4_add(ad, v_bias);
            if !v128_any_true(i32x4_ge(num, v_q)) {
                *q4 = [0; 4];
                continue;
            }
            let q_raw = if is_pow2 {
                u32x4_shr(num, sh)
            } else {
                let lo = u64x2_extmul_low_u32x4(num, v_mul);
                let hi = u64x2_extmul_high_u32x4(num, v_mul);
                let top = u32x4_shuffle::<1, 3, 5, 7>(lo, hi);
                u32x4_shr(top, sh)
            };
            let qu = u32x4_min(q_raw, v_max_q);
            let qs = v128_bitselect(i32x4_neg(qu), qu, i32x4_lt(c, z));
            store_i32x4(q4, qs);
            let mut q_nz = u32x4_gt(qu, z);
            if ci == 0 {
                q_nz = u32x4_replace_lane::<0>(q_nz, 0);
            }
            let sc = u32x4(
                u32::from(i4[0]),
                u32::from(i4[1]),
                u32::from(i4[2]),
                u32::from(i4[3]),
            );
            max_eob = u32x4_max(max_eob, v128_and(i32x4_add(sc, one), q_nz));
        }
        if oor {
            return scalar::av1_quantize_block(coeff, quant, iscan, p);
        }

        let mut eob = u32x4_extract_lane::<0>(max_eob)
            .max(u32x4_extract_lane::<1>(max_eob))
            .max(u32x4_extract_lane::<2>(max_eob))
            .max(u32x4_extract_lane::<3>(max_eob)) as usize;
        let c0 = coeff[0];
        let a0 = i64::from(c0.unsigned_abs()) * i64::from(denom);
        let q0 = ((a0 + i64::from(dc_bias)) / i64::from(p.dc_q)).min(i64::from(max_q_dc)) as i32;
        quant[0] = if c0 < 0 { -q0 } else { q0 };
        if q0 != 0 {
            eob = eob.max(usize::from(iscan[0]) + 1);
        }
        for i in (cc.len() * 4)..count {
            let c = coeff[i];
            let a = i64::from(c.unsigned_abs()) * i64::from(denom);
            let q = ((a + i64::from(ac_bias)) / i64::from(p.ac_q)).min(i64::from(max_q_ac)) as i32;
            quant[i] = if c < 0 { -q } else { q };
            if q != 0 {
                eob = eob.max(usize::from(iscan[i]) + 1);
            }
        }
        eob
    }

    #[inline]
    pub(crate) fn av1_sad_u16(src: &[u16], src_stride: usize, pred: &[u16], n: usize) -> u64 {
        if n == 0
            || !av1_rect_fits(src.len(), src_stride, n, n)
            || n.checked_mul(n).is_none_or(|c| pred.len() < c)
        {
            return 0;
        }
        let mut total = 0u64;
        let mut acc = u32x4_splat(0);
        let mut steps = 0usize;
        if n == 4 {
            for r in 0..4 {
                let s = &src[r * src_stride..r * src_stride + 4];
                let p = &pred[r * 4..r * 4 + 4];
                let sv = u16x8(s[0], s[1], s[2], s[3], 0, 0, 0, 0);
                let pv = u16x8(p[0], p[1], p[2], p[3], 0, 0, 0, 0);
                let d = i16x8_sub(u16x8_max(sv, pv), u16x8_min(sv, pv));
                acc = i32x4_add(acc, u32x4_extadd_pairwise_u16x8(d));
            }
            return hsum_u32x4(acc);
        }
        for r in 0..n {
            let srow = &src[r * src_stride..r * src_stride + n];
            let prow = &pred[r * n..(r + 1) * n];
            let (sc, sr) = srow.as_chunks::<8>();
            let (pc, pr) = prow.as_chunks::<8>();
            for (s8, p8) in sc.iter().zip(pc.iter()) {
                let sv = load_u16x8(s8);
                let pv = load_u16x8(p8);
                let d = i16x8_sub(u16x8_max(sv, pv), u16x8_min(sv, pv));
                acc = i32x4_add(acc, u32x4_extadd_pairwise_u16x8(d));
                steps += 1;
                if steps == 16_384 {
                    total += hsum_u32x4(acc);
                    acc = u32x4_splat(0);
                    steps = 0;
                }
            }
            for (&s, &p) in sr.iter().zip(pr.iter()) {
                total += u64::from(s.abs_diff(p));
            }
        }
        total + hsum_u32x4(acc)
    }

    #[inline]
    pub(crate) fn av1_satd_u16(src: &[u16], src_stride: usize, pred: &[u16], n: usize) -> u64 {
        if n == 0
            || (n & 3) != 0
            || !av1_rect_fits(src.len(), src_stride, n, n)
            || n.checked_mul(n).is_none_or(|c| pred.len() < c)
        {
            return 0;
        }
        #[inline(always)]
        fn diff4(s: &[u16; 4], p: &[u16; 4]) -> v128 {
            let sv = u32x4(
                u32::from(s[0]),
                u32::from(s[1]),
                u32::from(s[2]),
                u32::from(s[3]),
            );
            let pv = u32x4(
                u32::from(p[0]),
                u32::from(p[1]),
                u32::from(p[2]),
                u32::from(p[3]),
            );
            i32x4_sub(sv, pv)
        }
        #[inline(always)]
        fn had4(a: v128, b: v128, c: v128, d: v128) -> (v128, v128, v128, v128) {
            let s0 = i32x4_add(a, b);
            let s1 = i32x4_sub(a, b);
            let s2 = i32x4_add(c, d);
            let s3 = i32x4_sub(c, d);
            (
                i32x4_add(s0, s2),
                i32x4_sub(s0, s2),
                i32x4_add(s1, s3),
                i32x4_sub(s1, s3),
            )
        }
        let mut total = 0u64;
        let mut acc = u32x4_splat(0);
        let mut blocks = 0usize;
        let mut by = 0usize;
        while by < n {
            let (s0, _) = src[by * src_stride..by * src_stride + n].as_chunks::<4>();
            let (s1, _) = src[(by + 1) * src_stride..(by + 1) * src_stride + n].as_chunks::<4>();
            let (s2, _) = src[(by + 2) * src_stride..(by + 2) * src_stride + n].as_chunks::<4>();
            let (s3, _) = src[(by + 3) * src_stride..(by + 3) * src_stride + n].as_chunks::<4>();
            let (p0, _) = pred[by * n..(by + 1) * n].as_chunks::<4>();
            let (p1, _) = pred[(by + 1) * n..(by + 2) * n].as_chunks::<4>();
            let (p2, _) = pred[(by + 2) * n..(by + 3) * n].as_chunks::<4>();
            let (p3, _) = pred[(by + 3) * n..(by + 4) * n].as_chunks::<4>();
            for (((d0p, d1p), d2p), d3p) in s0
                .iter()
                .zip(p0)
                .zip(s1.iter().zip(p1))
                .zip(s2.iter().zip(p2))
                .zip(s3.iter().zip(p3))
            {
                let d0 = diff4(d0p.0, d0p.1);
                let d1 = diff4(d1p.0, d1p.1);
                let d2 = diff4(d2p.0, d2p.1);
                let d3 = diff4(d3p.0, d3p.1);
                let (v0, v1, v2, v3) = had4(d0, d1, d2, d3);
                let t0 = i32x4_shuffle::<0, 4, 1, 5>(v0, v1);
                let t1 = i32x4_shuffle::<2, 6, 3, 7>(v0, v1);
                let t2 = i32x4_shuffle::<0, 4, 1, 5>(v2, v3);
                let t3 = i32x4_shuffle::<2, 6, 3, 7>(v2, v3);
                let c0 = i32x4_shuffle::<0, 1, 4, 5>(t0, t2);
                let c1 = i32x4_shuffle::<2, 3, 6, 7>(t0, t2);
                let c2 = i32x4_shuffle::<0, 1, 4, 5>(t1, t3);
                let c3 = i32x4_shuffle::<2, 3, 6, 7>(t1, t3);
                let (h0, h1, h2, h3) = had4(c0, c1, c2, c3);
                let sum = i32x4_add(
                    i32x4_add(i32x4_abs(h0), i32x4_abs(h1)),
                    i32x4_add(i32x4_abs(h2), i32x4_abs(h3)),
                );
                acc = i32x4_add(acc, sum);
                blocks += 1;
                // Max per lane per 4x4 block is 4 * 16 * 65535 = 4,194,240; 512 * max < u32::MAX.
                if blocks == 512 {
                    total += hsum_u32x4(acc);
                    acc = u32x4_splat(0);
                    blocks = 0;
                }
            }
            by += 4;
        }
        total += hsum_u32x4(acc);
        (total + 1) >> 1
    }

    #[inline]
    pub(crate) fn av1_sse_i32(a: &[i32], b: &[i32]) -> u64 {
        let n = a.len().min(b.len());
        let (ac, ar) = a[..n].as_chunks::<4>();
        let (bc, br) = b[..n].as_chunks::<4>();
        let mut acc = u64x2_splat(0);
        for (a4, b4) in ac.iter().zip(bc.iter()) {
            let av = load_i32x4(a4);
            let bv = load_i32x4(b4);
            let d = i32x4_sub(i32x4_max(av, bv), i32x4_min(av, bv));
            let lo = u64x2_extmul_low_u32x4(d, d);
            let hi = u64x2_extmul_high_u32x4(d, d);
            acc = i64x2_add(acc, i64x2_add(lo, hi));
        }
        let mut total = u64x2_extract_lane::<0>(acc).wrapping_add(u64x2_extract_lane::<1>(acc));
        for (&x, &y) in ar.iter().zip(br.iter()) {
            let d = u64::from(x.abs_diff(y));
            total = total.wrapping_add(d * d);
        }
        total
    }

    #[inline(always)]
    fn rgb_u32x4_to_yuv_u8x4(
        ru: v128,
        gu: v128,
        bu: v128,
        k: (v128, v128, v128, v128, v128, v128),
    ) -> ([u8; 4], [u8; 4], [u8; 4]) {
        let (kr, kg, kb, cb_d, cr_d, c_mid) = k;
        let r = f32x4_convert_u32x4(ru);
        let g = f32x4_convert_u32x4(gu);
        let b = f32x4_convert_u32x4(bu);
        let yf = f32x4_add(
            f32x4_add(f32x4_mul(kr, r), f32x4_mul(kg, g)),
            f32x4_mul(kb, b),
        );
        let cb = f32x4_add(f32x4_div(f32x4_sub(b, yf), cb_d), c_mid);
        let cr = f32x4_add(f32x4_div(f32x4_sub(r, yf), cr_d), c_mid);
        (
            pack_u8x4(clamp_round_u8_x4(yf)),
            pack_u8x4(clamp_round_u8_x4(cb)),
            pack_u8x4(clamp_round_u8_x4(cr)),
        )
    }

    #[inline]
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
        let k = (
            f32x4_splat(p.kr),
            f32x4_splat(p.kg),
            f32x4_splat(p.kb),
            f32x4_splat(p.cb_denom),
            f32x4_splat(p.cr_denom),
            f32x4_splat(p.c_mid),
        );
        let done = if ch == 4 {
            let mask = u32x4_splat(0xFF);
            let (sc, _) = src[..n * 4].as_chunks::<16>();
            let (yc, _) = y[..n].as_chunks_mut::<4>();
            let (uc, _) = u[..n].as_chunks_mut::<4>();
            let (vc, _) = v[..n].as_chunks_mut::<4>();
            for (((s16, y4), u4), v4) in sc.iter().zip(yc).zip(uc).zip(vc) {
                let px = load_u8x16(s16);
                let ru = v128_and(px, mask);
                let gu = v128_and(u32x4_shr(px, 8), mask);
                let bu = v128_and(u32x4_shr(px, 16), mask);
                (*y4, *u4, *v4) = rgb_u32x4_to_yuv_u8x4(ru, gu, bu, k);
            }
            sc.len() * 4
        } else {
            let (sc, _) = src[..n * 3].as_chunks::<12>();
            let (yc, _) = y[..n].as_chunks_mut::<4>();
            let (uc, _) = u[..n].as_chunks_mut::<4>();
            let (vc, _) = v[..n].as_chunks_mut::<4>();
            for (((c, y4), u4), v4) in sc.iter().zip(yc).zip(uc).zip(vc) {
                let ru = u32x4(
                    u32::from(c[0]),
                    u32::from(c[3]),
                    u32::from(c[6]),
                    u32::from(c[9]),
                );
                let gu = u32x4(
                    u32::from(c[1]),
                    u32::from(c[4]),
                    u32::from(c[7]),
                    u32::from(c[10]),
                );
                let bu = u32x4(
                    u32::from(c[2]),
                    u32::from(c[5]),
                    u32::from(c[8]),
                    u32::from(c[11]),
                );
                (*y4, *u4, *v4) = rgb_u32x4_to_yuv_u8x4(ru, gu, bu, k);
            }
            sc.len() * 4
        };
        if done < n {
            scalar::av1_rgb8_to_yuv444_row(
                &src[done * ch..n * ch],
                &mut y[done..n],
                &mut u[done..n],
                &mut v[done..n],
                p,
            );
        }
    }

    #[inline(always)]
    fn luma_u32x4(ru: v128, gu: v128, bu: v128, kr: v128, kg: v128, kb: v128) -> v128 {
        let yf = f32x4_add(
            f32x4_add(
                f32x4_mul(kr, f32x4_convert_u32x4(ru)),
                f32x4_mul(kg, f32x4_convert_u32x4(gu)),
            ),
            f32x4_mul(kb, f32x4_convert_u32x4(bu)),
        );
        clamp_round_u8_x4(yf)
    }

    #[inline(always)]
    fn hadd_pairs_u32x4(lo: v128, hi: v128) -> v128 {
        i32x4_add(
            u32x4_shuffle::<0, 2, 4, 6>(lo, hi),
            u32x4_shuffle::<1, 3, 5, 7>(lo, hi),
        )
    }

    #[inline]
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
        let kr = f32x4_splat(p.kr);
        let kg = f32x4_splat(p.kg);
        let kb = f32x4_splat(p.kb);
        let cb_d = f32x4_splat(p.cb_denom);
        let cr_d = f32x4_splat(p.cr_denom);
        let c_mid = f32x4_splat(p.c_mid);
        let one_f = f32x4_splat(1.0);
        let quarter = f32x4_splat(0.25);
        let n8 = w / 8;
        let done = n8 * 8;
        let weight_alpha = ch == 4 && p.weight_alpha;
        let emit_uv = |tr: v128, tg: v128, tb: v128, inv: v128| -> ([u8; 4], [u8; 4]) {
            let rf = f32x4_mul(f32x4_convert_u32x4(tr), inv);
            let gf = f32x4_mul(f32x4_convert_u32x4(tg), inv);
            let bf = f32x4_mul(f32x4_convert_u32x4(tb), inv);
            let yf = f32x4_add(
                f32x4_add(f32x4_mul(kr, rf), f32x4_mul(kg, gf)),
                f32x4_mul(kb, bf),
            );
            let cb = f32x4_add(f32x4_div(f32x4_sub(bf, yf), cb_d), c_mid);
            let cr = f32x4_add(f32x4_div(f32x4_sub(rf, yf), cr_d), c_mid);
            (
                pack_u8x4(clamp_round_u8_x4(cb)),
                pack_u8x4(clamp_round_u8_x4(cr)),
            )
        };

        if ch == 4 {
            let mask = u32x4_splat(0xFF);
            let z = u32x4_splat(0);
            let one = u32x4_splat(1);
            let four = u32x4_splat(4);
            let (r0c, _) = row0[..done * 4].as_chunks::<32>();
            let (r1c, _) = row1[..done * 4].as_chunks::<32>();
            let (y0c, _) = y0[..done].as_chunks_mut::<8>();
            let (y1c, _) = y1[..done].as_chunks_mut::<8>();
            let (uc, _) = u[..n8 * 4].as_chunks_mut::<4>();
            let (vc, _) = v[..n8 * 4].as_chunks_mut::<4>();
            let unpack = |b: &[u8; 32]| {
                let (h, _) = b.as_chunks::<16>();
                let p0 = load_u8x16(&h[0]);
                let p1 = load_u8x16(&h[1]);
                (
                    (v128_and(p0, mask), v128_and(p1, mask)),
                    (
                        v128_and(u32x4_shr(p0, 8), mask),
                        v128_and(u32x4_shr(p1, 8), mask),
                    ),
                    (
                        v128_and(u32x4_shr(p0, 16), mask),
                        v128_and(u32x4_shr(p1, 16), mask),
                    ),
                    (u32x4_shr(p0, 24), u32x4_shr(p1, 24)),
                )
            };
            for (((((s0, s1), o0), o1), u4), v4) in
                r0c.iter().zip(r1c).zip(y0c).zip(y1c).zip(uc).zip(vc)
            {
                let (r0, g0, b0, a0) = unpack(s0);
                let (r1, g1, b1, a1) = unpack(s1);
                *o0 = pack_u8x8(
                    luma_u32x4(r0.0, g0.0, b0.0, kr, kg, kb),
                    luma_u32x4(r0.1, g0.1, b0.1, kr, kg, kb),
                );
                *o1 = pack_u8x8(
                    luma_u32x4(r1.0, g1.0, b1.0, kr, kg, kb),
                    luma_u32x4(r1.1, g1.1, b1.1, kr, kg, kb),
                );
                let ar = hadd_pairs_u32x4(i32x4_add(r0.0, r1.0), i32x4_add(r0.1, r1.1));
                let ag = hadd_pairs_u32x4(i32x4_add(g0.0, g1.0), i32x4_add(g0.1, g1.1));
                let ab = hadd_pairs_u32x4(i32x4_add(b0.0, b1.0), i32x4_add(b0.1, b1.1));
                if !weight_alpha {
                    (*u4, *v4) = emit_uv(ar, ag, ab, quarter);
                } else {
                    let m00 = u32x4_gt(a0.0, z);
                    let m01 = u32x4_gt(a0.1, z);
                    let m10 = u32x4_gt(a1.0, z);
                    let m11 = u32x4_gt(a1.1, z);
                    if u32x4_all_true(v128_and(v128_and(m00, m01), v128_and(m10, m11))) {
                        (*u4, *v4) = emit_uv(ar, ag, ab, quarter);
                    } else {
                        let sr = hadd_pairs_u32x4(
                            i32x4_add(v128_and(r0.0, m00), v128_and(r1.0, m10)),
                            i32x4_add(v128_and(r0.1, m01), v128_and(r1.1, m11)),
                        );
                        let sg = hadd_pairs_u32x4(
                            i32x4_add(v128_and(g0.0, m00), v128_and(g1.0, m10)),
                            i32x4_add(v128_and(g0.1, m01), v128_and(g1.1, m11)),
                        );
                        let sb = hadd_pairs_u32x4(
                            i32x4_add(v128_and(b0.0, m00), v128_and(b1.0, m10)),
                            i32x4_add(v128_and(b0.1, m01), v128_and(b1.1, m11)),
                        );
                        let cnt = hadd_pairs_u32x4(
                            i32x4_add(v128_and(one, m00), v128_and(one, m10)),
                            i32x4_add(v128_and(one, m01), v128_and(one, m11)),
                        );
                        let has = u32x4_gt(cnt, z);
                        let tr = v128_bitselect(sr, ar, has);
                        let tg = v128_bitselect(sg, ag, has);
                        let tb = v128_bitselect(sb, ab, has);
                        let nv = v128_bitselect(cnt, four, has);
                        let inv = f32x4_div(one_f, f32x4_convert_u32x4(nv));
                        (*u4, *v4) = emit_uv(tr, tg, tb, inv);
                    }
                }
            }
        } else {
            let (r0c, _) = row0[..done * 3].as_chunks::<24>();
            let (r1c, _) = row1[..done * 3].as_chunks::<24>();
            let (y0c, _) = y0[..done].as_chunks_mut::<8>();
            let (y1c, _) = y1[..done].as_chunks_mut::<8>();
            let (uc, _) = u[..n8 * 4].as_chunks_mut::<4>();
            let (vc, _) = v[..n8 * 4].as_chunks_mut::<4>();
            let unpack3 = |c: &[u8; 24]| {
                (
                    (
                        u32x4(
                            u32::from(c[0]),
                            u32::from(c[3]),
                            u32::from(c[6]),
                            u32::from(c[9]),
                        ),
                        u32x4(
                            u32::from(c[12]),
                            u32::from(c[15]),
                            u32::from(c[18]),
                            u32::from(c[21]),
                        ),
                    ),
                    (
                        u32x4(
                            u32::from(c[1]),
                            u32::from(c[4]),
                            u32::from(c[7]),
                            u32::from(c[10]),
                        ),
                        u32x4(
                            u32::from(c[13]),
                            u32::from(c[16]),
                            u32::from(c[19]),
                            u32::from(c[22]),
                        ),
                    ),
                    (
                        u32x4(
                            u32::from(c[2]),
                            u32::from(c[5]),
                            u32::from(c[8]),
                            u32::from(c[11]),
                        ),
                        u32x4(
                            u32::from(c[14]),
                            u32::from(c[17]),
                            u32::from(c[20]),
                            u32::from(c[23]),
                        ),
                    ),
                )
            };
            for (((((s0, s1), o0), o1), u4), v4) in
                r0c.iter().zip(r1c).zip(y0c).zip(y1c).zip(uc).zip(vc)
            {
                let (r0, g0, b0) = unpack3(s0);
                let (r1, g1, b1) = unpack3(s1);
                *o0 = pack_u8x8(
                    luma_u32x4(r0.0, g0.0, b0.0, kr, kg, kb),
                    luma_u32x4(r0.1, g0.1, b0.1, kr, kg, kb),
                );
                *o1 = pack_u8x8(
                    luma_u32x4(r1.0, g1.0, b1.0, kr, kg, kb),
                    luma_u32x4(r1.1, g1.1, b1.1, kr, kg, kb),
                );
                let ar = hadd_pairs_u32x4(i32x4_add(r0.0, r1.0), i32x4_add(r0.1, r1.1));
                let ag = hadd_pairs_u32x4(i32x4_add(g0.0, g1.0), i32x4_add(g0.1, g1.1));
                let ab = hadd_pairs_u32x4(i32x4_add(b0.0, b1.0), i32x4_add(b0.1, b1.1));
                (*u4, *v4) = emit_uv(ar, ag, ab, quarter);
            }
        }
        if done < w {
            let uv_done = done / 2;
            let uv_w = w.div_ceil(2);
            scalar::av1_rgb8_to_yuv420_pair(
                &row0[done * ch..w * ch],
                &row1[done * ch..w * ch],
                &mut y0[done..w],
                &mut y1[done..w],
                &mut u[uv_done..uv_w],
                &mut v[uv_done..uv_w],
                p,
            );
        }
    }

    #[inline(always)]
    fn div255_round_u32x4(x: v128) -> v128 {
        let t = i32x4_add(x, u32x4_splat(127));
        u32x4_shr(i32x4_add(i32x4_add(t, u32x4_splat(1)), u32x4_shr(t, 8)), 8)
    }

    #[inline]
    pub(crate) fn rgba_blend_over_u8(dst: &mut [[u8; 4]], src: &[[u8; 4]]) {
        let n = dst.len().min(src.len());
        let (dc, dr) = dst[..n].as_chunks_mut::<4>();
        let (sc, sr) = src[..n].as_chunks::<4>();
        let z = u32x4_splat(0);
        let one = u32x4_splat(1);
        let c255 = u32x4_splat(255);
        for (d4, s4) in dc.iter_mut().zip(sc.iter()) {
            let sv = load_rgba4(s4);
            let sa = u32x4_shr(sv, 24);
            if !v128_any_true(sa) {
                continue;
            }
            let sa_op = u32x4_eq(sa, c255);
            if u32x4_all_true(sa_op) {
                store_rgba4(d4, sv);
                continue;
            }
            let dv = load_rgba4(d4);
            let sa_z = u32x4_eq(sa, z);
            let da = u32x4_shr(dv, 24);
            let copy_src = v128_or(sa_op, u32x4_eq(da, z));
            if u32x4_all_true(v128_or(sa_z, copy_src)) {
                store_rgba4(d4, v128_bitselect(dv, sv, sa_z));
                continue;
            }
            let inv_sa = i32x4_sub(c255, sa);
            let sr_c = v128_and(sv, c255);
            let sg_c = v128_and(u32x4_shr(sv, 8), c255);
            let sb_c = v128_and(u32x4_shr(sv, 16), c255);
            let dr_c = v128_and(dv, c255);
            let dg_c = v128_and(u32x4_shr(dv, 8), c255);
            let db_c = v128_and(u32x4_shr(dv, 16), c255);
            let blended = if u32x4_all_true(u32x4_eq(da, c255)) {
                let or_c =
                    div255_round_u32x4(i32x4_add(i32x4_mul(sr_c, sa), i32x4_mul(dr_c, inv_sa)));
                let og_c =
                    div255_round_u32x4(i32x4_add(i32x4_mul(sg_c, sa), i32x4_mul(dg_c, inv_sa)));
                let ob_c =
                    div255_round_u32x4(i32x4_add(i32x4_mul(sb_c, sa), i32x4_mul(db_c, inv_sa)));
                v128_or(
                    v128_or(or_c, i32x4_shl(og_c, 8)),
                    v128_or(i32x4_shl(ob_c, 16), i32x4_shl(c255, 24)),
                )
            } else {
                let sa_255 = i32x4_mul(sa, c255);
                let da_inv = i32x4_mul(da, inv_sa);
                let out_a_255 = i32x4_add(sa_255, da_inv);
                let half = u32x4_shr(out_a_255, 1);
                let den_f = f32x4_convert_u32x4(u32x4_max(out_a_255, one));
                let ch_div = |sc_v: v128, dc_v: v128| {
                    let num = i32x4_add(
                        i32x4_add(i32x4_mul(sc_v, sa_255), i32x4_mul(dc_v, da_inv)),
                        half,
                    );
                    u32x4_trunc_sat_f32x4(f32x4_div(f32x4_convert_u32x4(num), den_f))
                };
                let packed = v128_or(
                    v128_or(ch_div(sr_c, dr_c), i32x4_shl(ch_div(sg_c, dg_c), 8)),
                    v128_or(
                        i32x4_shl(ch_div(sb_c, db_c), 16),
                        i32x4_shl(div255_round_u32x4(out_a_255), 24),
                    ),
                );
                v128_bitselect(sv, packed, copy_src)
            };
            store_rgba4(d4, v128_bitselect(dv, blended, sa_z));
        }
        if !dr.is_empty() {
            scalar::rgba_blend_over_u8(dr, sr);
        }
    }

    #[inline]
    pub(crate) fn rgba_diff_bounds_u8(a: &[[u8; 4]], b: &[[u8; 4]]) -> Option<(usize, usize)> {
        let n = a.len().min(b.len());
        let (ac, ar) = a[..n].as_chunks::<4>();
        let (bc, br) = b[..n].as_chunks::<4>();
        let mut first_opt = None;
        for (ci, (a4, b4)) in ac.iter().zip(bc.iter()).enumerate() {
            let eq = u32x4_eq(load_rgba4(a4), load_rgba4(b4));
            if !u32x4_all_true(eq) {
                let diff = (!u32x4_bitmask(eq)) & 0xF;
                first_opt = Some(ci * 4 + diff.trailing_zeros() as usize);
                break;
            }
        }
        let base = ac.len() * 4;
        let first = match first_opt {
            Some(f) => f,
            None => {
                let rel = (0..ar.len()).find(|&i| ar[i] != br[i])?;
                base + rel
            }
        };
        if let Some(rel) = (0..ar.len()).rfind(|&i| ar[i] != br[i]) {
            return Some((first, base + rel + 1));
        }
        let first_ci = first / 4;
        for ci in (first_ci..ac.len()).rev() {
            let eq = u32x4_eq(load_rgba4(&ac[ci]), load_rgba4(&bc[ci]));
            if !u32x4_all_true(eq) {
                let diff: u8 = (!u32x4_bitmask(eq)) & 0xF;
                let last = ci * 4 + (u8::BITS - 1 - diff.leading_zeros()) as usize;
                return Some((first, last + 1));
            }
        }
        Some((first, first + 1))
    }

    #[inline]
    pub(crate) fn rgba_to_rgb_copy(src: &[[u8; 4]], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 3);
        let (sc, sr) = src[..n].as_chunks::<16>();
        let (dc, dr) = dst[..n * 3].as_chunks_mut::<48>();
        for (s16, d48) in sc.iter().zip(dc.iter_mut()) {
            let (sq, _) = s16.as_chunks::<4>();
            let v0 = load_rgba4(&sq[0]);
            let v1 = load_rgba4(&sq[1]);
            let v2 = load_rgba4(&sq[2]);
            let v3 = load_rgba4(&sq[3]);
            let o0 =
                u8x16_shuffle::<0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20>(v0, v1);
            let o1 =
                u8x16_shuffle::<5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25>(v1, v2);
            let o2 = u8x16_shuffle::<10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30>(
                v2, v3,
            );
            let (dq, _) = d48.as_chunks_mut::<16>();
            store_u8x16(&mut dq[0], o0);
            store_u8x16(&mut dq[1], o1);
            store_u8x16(&mut dq[2], o2);
        }
        if !sr.is_empty() {
            scalar::rgba_to_rgb_copy(sr, dr);
        }
    }

    #[inline(always)]
    fn composite_lut4(d4: &mut [[u8; 4]; 4], i4: &[u8; 4], lut: &[[u8; 4]; 256]) {
        let sv = u32x4(
            u32::from_le_bytes(lut[usize::from(i4[0])]),
            u32::from_le_bytes(lut[usize::from(i4[1])]),
            u32::from_le_bytes(lut[usize::from(i4[2])]),
            u32::from_le_bytes(lut[usize::from(i4[3])]),
        );
        let nz = u32x4_ne(u32x4_shr(sv, 24), u32x4_splat(0));
        if u32x4_all_true(nz) {
            store_rgba4(d4, sv);
        } else if v128_any_true(nz) {
            store_rgba4(d4, v128_bitselect(sv, load_rgba4(d4), nz));
        }
    }

    #[inline]
    pub(crate) fn gif_composite_indexed_row(
        dst: &mut [[u8; 4]],
        indices: &[u8],
        lut: &[[u8; 4]; 256],
        transparent: Option<u8>,
    ) {
        let n = dst.len().min(indices.len());
        let skip = transparent.filter(|&t| lut[usize::from(t)][3] == 0);
        if let Some(t) = skip {
            let tv = u8x16_splat(t);
            let (dc, dr) = dst[..n].as_chunks_mut::<16>();
            let (ic, ir) = indices[..n].as_chunks::<16>();
            for (d16, i16) in dc.iter_mut().zip(ic.iter()) {
                let eq = u8x16_eq(load_u8x16(i16), tv);
                let mut mask = !u8x16_bitmask(eq);
                if mask == 0 {
                    continue;
                }
                if mask == 0xFFFF {
                    let (dq, _) = d16.as_chunks_mut::<4>();
                    let (iq, _) = i16.as_chunks::<4>();
                    for (d4, i4) in dq.iter_mut().zip(iq.iter()) {
                        composite_lut4(d4, i4, lut);
                    }
                    continue;
                }
                while mask != 0 {
                    let k = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let px = lut[usize::from(i16[k])];
                    if px[3] != 0 {
                        d16[k] = px;
                    }
                }
            }
            if !dr.is_empty() {
                scalar::gif_composite_indexed_row(dr, ir, lut, Some(t));
            }
        } else {
            let (dc, dr) = dst[..n].as_chunks_mut::<4>();
            let (ic, ir) = indices[..n].as_chunks::<4>();
            for (d4, i4) in dc.iter_mut().zip(ic.iter()) {
                composite_lut4(d4, i4, lut);
            }
            if !dr.is_empty() {
                scalar::gif_composite_indexed_row(dr, ir, lut, None);
            }
        }
    }
}

/// Strictly FMA-free 4-wide `wasm32` `simd128` kernels for fused pointwise
/// color grading and 3D tetrahedral LUT evaluation (0-ULP bit-exact with
/// [`crate::scalar`]).
pub(crate) mod grade_kernels {
    use core::arch::wasm32::*;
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

    #[inline(always)]
    fn sanitize_finite_x4(v: v128) -> v128 {
        let abs_b = v128_and(v, u32x4_splat(0x7fff_ffff));
        let fin = u32x4_le(abs_b, u32x4_splat(0x7f7f_ffff));
        v128_and(v, fin)
    }

    #[inline(always)]
    fn clamp_finite_x4(v: v128) -> v128 {
        let max_b = u32x4_splat(0x7f7f_ffff);
        let abs_b = v128_and(v, u32x4_splat(0x7fff_ffff));
        let fin = u32x4_le(abs_b, max_b);
        let is_inf = u32x4_eq(abs_b, u32x4_splat(0x7f80_0000));
        let sign = v128_and(v, u32x4_splat(0x8000_0000));
        let sat = v128_and(is_inf, v128_or(sign, max_b));
        v128_bitselect(v, sat, fin)
    }

    #[inline(always)]
    fn max0_pos_x4(v: v128) -> v128 {
        v128_and(v, f32x4_gt(v, f32x4_splat(0.0)))
    }

    #[inline(always)]
    fn clamp01_pos_x4(v: v128) -> v128 {
        let one = f32x4_splat(1.0);
        let hi = v128_bitselect(v, one, f32x4_lt(v, one));
        v128_and(hi, f32x4_gt(v, f32x4_splat(0.0)))
    }

    #[inline(always)]
    fn smoothstep01_x4(t: v128) -> v128 {
        let u = clamp01_pos_x4(t);
        let u2 = f32x4_mul(u, u);
        let k = f32x4_sub(f32x4_splat(3.0), f32x4_mul(f32x4_splat(2.0), u));
        f32x4_mul(u2, k)
    }

    #[inline(always)]
    fn mul_add_sep(a: v128, b: v128, c: v128) -> v128 {
        f32x4_add(f32x4_mul(a, b), c)
    }

    #[inline(always)]
    fn horner4_x4(x: v128, c: &[f32; 4]) -> v128 {
        let mut acc = f32x4_splat(c[3]);
        acc = mul_add_sep(acc, x, f32x4_splat(c[2]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[1]));
        mul_add_sep(acc, x, f32x4_splat(c[0]))
    }

    #[inline(always)]
    fn horner5_x4(x: v128, c: &[f32; 5]) -> v128 {
        let mut acc = f32x4_splat(c[4]);
        acc = mul_add_sep(acc, x, f32x4_splat(c[3]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[2]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[1]));
        mul_add_sep(acc, x, f32x4_splat(c[0]))
    }

    #[inline(always)]
    fn horner7_x4(x: v128, c: &[f32; 7]) -> v128 {
        let mut acc = f32x4_splat(c[6]);
        acc = mul_add_sep(acc, x, f32x4_splat(c[5]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[4]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[3]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[2]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[1]));
        mul_add_sep(acc, x, f32x4_splat(c[0]))
    }

    #[inline(always)]
    fn horner8_x4(x: v128, c: &[f32; 8]) -> v128 {
        let mut acc = f32x4_splat(c[7]);
        acc = mul_add_sep(acc, x, f32x4_splat(c[6]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[5]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[4]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[3]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[2]));
        acc = mul_add_sep(acc, x, f32x4_splat(c[1]));
        mul_add_sep(acc, x, f32x4_splat(c[0]))
    }

    #[inline(always)]
    fn load_rgba_soa_x4(chunk: &[[f32; 4]; 4]) -> [v128; 4] {
        let p = chunk.as_ptr().cast::<v128>();
        // SAFETY: `chunk` holds 4 contiguous `[f32; 4]` pixels (64 readable bytes);
        // `v128_load` permits unaligned addresses.
        let (r0, r1, r2, r3) = unsafe {
            (
                v128_load(p),
                v128_load(p.add(1)),
                v128_load(p.add(2)),
                v128_load(p.add(3)),
            )
        };
        transpose_4x4_f32(r0, r1, r2, r3)
    }

    #[inline(always)]
    fn store_rgba_soa_x4(chunk: &mut [[f32; 4]; 4], r: v128, g: v128, b: v128, a: v128) {
        let [p0, p1, p2, p3] = transpose_4x4_f32(r, g, b, a);
        let p = chunk.as_mut_ptr().cast::<v128>();
        // SAFETY: `chunk` holds 4 contiguous `[f32; 4]` pixels (64 writable bytes);
        // `v128_store` permits unaligned addresses.
        unsafe {
            v128_store(p, p0);
            v128_store(p.add(1), p1);
            v128_store(p.add(2), p2);
            v128_store(p.add(3), p3);
        }
    }

    #[inline(always)]
    fn linear_to_srgb_unit_x4(v: v128) -> v128 {
        let pos = max0_pos_x4(v);
        let lin = f32x4_mul(pos, f32x4_splat(SRGB_SLOPE));
        let t = f32x4_sqrt(f32x4_sqrt(pos));
        let curve = f32x4_min(horner8_x4(t, &L2S_POLY), f32x4_splat(1.0));
        v128_bitselect(lin, curve, f32x4_le(pos, f32x4_splat(LINEAR_TO_SRGB_KNEE)))
    }

    #[inline(always)]
    fn srgb_to_linear_unit_x4(v: v128) -> v128 {
        let pos = max0_pos_x4(v);
        let lin = f32x4_mul(pos, f32x4_splat(INV_SRGB_SLOPE));
        let u = f32x4_add(pos, f32x4_splat(SRGB_OFFSET));
        let t = f32x4_sqrt(u);
        let curve = f32x4_min(
            f32x4_mul(f32x4_mul(u, u), horner8_x4(t, &S2L_POLY)),
            f32x4_splat(1.0),
        );
        v128_bitselect(lin, curve, f32x4_le(pos, f32x4_splat(SRGB_TO_LINEAR_KNEE)))
    }

    #[cold]
    #[inline(never)]
    fn linear_to_srgb_slow_x4(v: v128) -> v128 {
        f32x4(
            scalar::grade_linear_to_srgb(f32x4_extract_lane::<0>(v)),
            scalar::grade_linear_to_srgb(f32x4_extract_lane::<1>(v)),
            scalar::grade_linear_to_srgb(f32x4_extract_lane::<2>(v)),
            scalar::grade_linear_to_srgb(f32x4_extract_lane::<3>(v)),
        )
    }

    #[cold]
    #[inline(never)]
    fn srgb_to_linear_clamped_slow_x4(v: v128) -> v128 {
        f32x4(
            scalar::grade_clamp_finite(scalar::grade_srgb_to_linear(f32x4_extract_lane::<0>(v))),
            scalar::grade_clamp_finite(scalar::grade_srgb_to_linear(f32x4_extract_lane::<1>(v))),
            scalar::grade_clamp_finite(scalar::grade_srgb_to_linear(f32x4_extract_lane::<2>(v))),
            scalar::grade_clamp_finite(scalar::grade_srgb_to_linear(f32x4_extract_lane::<3>(v))),
        )
    }

    #[inline(always)]
    fn linear_to_srgb_x4(v: v128) -> v128 {
        if v128_any_true(f32x4_gt(v, f32x4_splat(1.0))) {
            return linear_to_srgb_slow_x4(v);
        }
        linear_to_srgb_unit_x4(v)
    }

    #[inline(always)]
    fn srgb_to_linear_clamped_x4(v: v128, lane_mask: u8) -> v128 {
        if (u32x4_bitmask(f32x4_gt(v, f32x4_splat(1.0))) & lane_mask) != 0 {
            return srgb_to_linear_clamped_slow_x4(v);
        }
        srgb_to_linear_unit_x4(v)
    }

    #[inline(always)]
    fn fast_pow_pos_x4(x: v128, p: v128) -> v128 {
        let one = f32x4_splat(1.0);
        let pos = f32x4_gt(x, f32x4_splat(0.0));
        let ne1 = f32x4_ne(p, one);
        let active = v128_and(pos, ne1);
        let xs = v128_bitselect(x, one, pos);

        let sub = f32x4_lt(xs, f32x4_splat(f32::MIN_POSITIVE));
        let xn = v128_bitselect(f32x4_mul(xs, f32x4_splat(GRADE_TWO_POW_24)), xs, sub);
        let e_bias = v128_and(sub, i32x4_splat(-24));

        let adj = u32x4_add(xn, u32x4_splat(GRADE_LOG2_BIAS_BITS));
        let bias127 = i32x4_splat(127);
        let e = i32x4_add(i32x4_sub(u32x4_shr(adj, 23), bias127), e_bias);
        let m = u32x4_add(
            v128_and(adj, u32x4_splat(0x007f_ffff)),
            u32x4_splat(GRADE_SQRT_HALF_BITS),
        );
        let u = f32x4_div(f32x4_sub(m, one), f32x4_add(m, one));
        let u2 = f32x4_mul(u, u);
        let l2 = f32x4_add(
            f32x4_convert_i32x4(e),
            f32x4_mul(u, horner4_x4(u2, &GRADE_LOG2_POLY)),
        );
        let y = f32x4_mul(p, l2);

        let lo = f32x4_splat(-150.0);
        let hi = f32x4_splat(128.0);
        let ge_lo = f32x4_ge(y, lo);
        let ge_hi = f32x4_ge(y, hi);
        let yc = v128_bitselect(hi, v128_bitselect(y, lo, ge_lo), ge_hi);

        let kf = f32x4_floor(f32x4_add(yc, f32x4_splat(0.5)));
        let r = f32x4_sub(yc, kf);
        let poly = horner7_x4(r, &GRADE_EXP2_POLY);
        let k = i32x4_trunc_sat_f32x4(kf);
        let k_hi = i32x4_shr(k, 1);
        let k_lo = i32x4_sub(k, k_hi);
        let s_hi = i32x4_shl(i32x4_add(k_hi, bias127), 23);
        let s_lo = i32x4_shl(i32x4_add(k_lo, bias127), 23);
        let res = clamp_finite_x4(f32x4_mul(f32x4_mul(poly, s_hi), s_lo));
        let res = v128_and(res, ge_lo);
        let res = v128_bitselect(f32x4_splat(f32::MAX), res, ge_hi);
        v128_bitselect(res, x, active)
    }

    #[inline(always)]
    fn div3_u32_x4(u: v128) -> v128 {
        let magic = u32x4_splat(0xAAAA_AAAB);
        let lo = u64x2_shr(u64x2_extmul_low_u32x4(u, magic), 33);
        let hi = u64x2_shr(u64x2_extmul_high_u32x4(u, magic), 33);
        i32x4_shuffle::<0, 2, 4, 6>(lo, hi)
    }

    #[inline(always)]
    fn fast_cbrt_nonneg_x4(x: v128) -> v128 {
        let pos = f32x4_gt(x, f32x4_splat(0.0));
        let xp = v128_and(x, pos);
        let small = f32x4_lt(xp, f32x4_splat(GRADE_CBRT_SMALL));
        let xs = v128_bitselect(f32x4_mul(xp, f32x4_splat(GRADE_TWO_POW_120)), xp, small);
        let mut y = u32x4_add(div3_u32_x4(xs), u32x4_splat(GRADE_CBRT_MAGIC));
        let two = f32x4_splat(2.0);
        let inv3 = f32x4_splat(GRADE_INV_THREE);
        y = f32x4_mul(
            f32x4_add(f32x4_mul(two, y), f32x4_div(xs, f32x4_mul(y, y))),
            inv3,
        );
        y = f32x4_mul(
            f32x4_add(f32x4_mul(two, y), f32x4_div(xs, f32x4_mul(y, y))),
            inv3,
        );
        let ys = v128_bitselect(f32x4_mul(y, f32x4_splat(GRADE_TWO_POW_NEG_40)), y, small);
        v128_and(ys, pos)
    }

    #[inline(always)]
    fn atan2_octants_x4(b: v128, a: v128) -> v128 {
        let zero = f32x4_splat(0.0);
        let ax = f32x4_abs(a);
        let ay = f32x4_abs(b);
        let swap = f32x4_gt(ay, ax);
        let mn = v128_bitselect(ax, ay, swap);
        let mx = v128_bitselect(ay, ax, swap);
        let mx_pos = f32x4_gt(mx, zero);
        let denom = v128_bitselect(mx, f32x4_splat(1.0), mx_pos);
        let z = v128_and(f32x4_div(mn, denom), mx_pos);
        let z2 = f32x4_mul(z, z);
        let mut t = clamp01_pos_x4(f32x4_mul(z, horner7_x4(z2, &GRADE_ATAN_OCT_POLY)));
        t = v128_bitselect(f32x4_sub(f32x4_splat(2.0), t), t, swap);
        t = v128_bitselect(f32x4_sub(f32x4_splat(4.0), t), t, f32x4_lt(a, zero));
        let eight = f32x4_splat(8.0);
        t = v128_bitselect(f32x4_sub(eight, t), t, f32x4_lt(b, zero));
        v128_andnot(t, f32x4_ge(t, eight))
    }

    #[inline(always)]
    fn sincos_poly_x4(angle: v128) -> (v128, v128) {
        let sign_mask = u32x4_splat(0x8000_0000);
        let abs_a = f32x4_abs(angle);
        let flip = f32x4_gt(abs_a, f32x4_splat(FRAC_PI_2));
        let signed_pi = v128_or(f32x4_splat(PI), v128_and(angle, sign_mask));
        let r = v128_bitselect(f32x4_sub(signed_pi, angle), angle, flip);
        let r2 = f32x4_mul(r, r);
        let s = f32x4_mul(r, horner5_x4(r2, &GRADE_SIN_POLY));
        let c0 = horner5_x4(r2, &GRADE_COS_POLY);
        let c = v128_xor(c0, v128_and(flip, sign_mask));
        (s, c)
    }

    #[inline(always)]
    fn apply_lgg_x4(
        x: v128,
        lift: v128,
        gain: v128,
        offset: v128,
        gamma: v128,
        do_gamma: bool,
    ) -> v128 {
        let omx = f32x4_sub(f32x4_splat(1.0), clamp01_pos_x4(x));
        let lifted = f32x4_add(x, f32x4_mul(lift, omx));
        let x1 = clamp_finite_x4(f32x4_add(f32x4_mul(gain, lifted), offset));
        if do_gamma {
            fast_pow_pos_x4(x1, gamma)
        } else {
            x1
        }
    }

    #[inline(always)]
    fn blend3_x4(ws: v128, wm: v128, wh: v128, s: f32, m: f32, h: f32) -> v128 {
        f32x4_add(
            f32x4_add(f32x4_mul(ws, f32x4_splat(s)), f32x4_mul(wm, f32x4_splat(m))),
            f32x4_mul(wh, f32x4_splat(h)),
        )
    }

    #[inline(always)]
    fn eval_zones_x4(mut rgb: [v128; 3], z: &SimdZoneGrade) -> [v128; 3] {
        let one = f32x4_splat(1.0);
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
            let yb = clamp01_pos_x4(f32x4_add(yc, f32x4_splat(z.balance_shift)));
            let inv_span = f32x4_splat(z.inv_span);
            let ws0 = f32x4_sub(
                one,
                smoothstep01_x4(f32x4_mul(
                    f32x4_sub(yb, f32x4_splat(z.shadow_edge0)),
                    inv_span,
                )),
            );
            let wh0 = smoothstep01_x4(f32x4_mul(
                f32x4_sub(yb, f32x4_splat(z.highlight_edge0)),
                inv_span,
            ));
            let sh = f32x4_add(ws0, wh0);
            let over = f32x4_gt(sh, one);
            let (ws, wm, wh) = if v128_any_true(over) {
                let inv = f32x4_div(one, v128_bitselect(sh, one, over));
                (
                    v128_bitselect(f32x4_mul(ws0, inv), ws0, over),
                    v128_andnot(f32x4_sub(one, sh), over),
                    v128_bitselect(f32x4_mul(wh0, inv), wh0, over),
                )
            } else {
                (ws0, f32x4_sub(one, sh), wh0)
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
                    f32x4_splat(z.global.lift[c]),
                    f32x4_splat(z.global.gain[c]),
                    f32x4_splat(z.global.offset[c]),
                    f32x4_splat(z.global.gamma[c]),
                    z.has_global_gamma && z.global.gamma[c] != 1.0,
                );
            }
        }
        rgb
    }

    #[inline(always)]
    fn gather_band8_x4(tbl: &[f32; 8], idx: [usize; 4]) -> v128 {
        f32x4(tbl[idx[0]], tbl[idx[1]], tbl[idx[2]], tbl[idx[3]])
    }

    #[inline(always)]
    fn linear_srgb_to_oklab_x4(rgb: [v128; 3]) -> [v128; 3] {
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

        let ok_l = f32x4_sub(
            f32x4_add(
                f32x4_mul(l_, f32x4_splat(0.210_454_26)),
                f32x4_mul(m_, f32x4_splat(0.793_617_8)),
            ),
            f32x4_mul(s_, f32x4_splat(0.004_072_047)),
        );
        let ok_a = f32x4_add(
            f32x4_sub(
                f32x4_mul(l_, f32x4_splat(1.977_998_5)),
                f32x4_mul(m_, f32x4_splat(2.428_592_2)),
            ),
            f32x4_mul(s_, f32x4_splat(0.450_593_7)),
        );
        let ok_b = f32x4_sub(
            f32x4_add(
                f32x4_mul(l_, f32x4_splat(0.025_904_037)),
                f32x4_mul(m_, f32x4_splat(0.782_771_77)),
            ),
            f32x4_mul(s_, f32x4_splat(0.808_675_77)),
        );
        [ok_l, ok_a, ok_b]
    }

    #[inline(always)]
    fn eval_hue_bands_x4(rgb: [v128; 3], hb: &SimdHueBands) -> [v128; 3] {
        let [ok_l, ok_a, ok_b] = linear_srgb_to_oklab_x4(rgb);

        let chroma = f32x4_sqrt(f32x4_add(f32x4_mul(ok_a, ok_a), f32x4_mul(ok_b, ok_b)));
        let active = f32x4_gt(chroma, f32x4_splat(GRADE_HUE_NEUTRAL_EPS));

        let oct = atan2_octants_x4(ok_b, ok_a);
        let kf = f32x4_floor(oct);
        let ki = v128_and(u32x4_trunc_sat_f32x4(kf), u32x4_splat(7));
        let k0 = [
            (u32x4_extract_lane::<0>(ki) as usize) & 7,
            (u32x4_extract_lane::<1>(ki) as usize) & 7,
            (u32x4_extract_lane::<2>(ki) as usize) & 7,
            (u32x4_extract_lane::<3>(ki) as usize) & 7,
        ];
        let k1 = [
            (k0[0] + 1) & 7,
            (k0[1] + 1) & 7,
            (k0[2] + 1) & 7,
            (k0[3] + 1) & 7,
        ];
        let frac = f32x4_sub(oct, kf);
        let half = f32x4_splat(0.5);
        let sr = f32x4_mul(f32x4_sub(frac, half), f32x4_splat(PI));
        let sr2 = f32x4_mul(sr, sr);
        let w1 = clamp01_pos_x4(f32x4_add(
            half,
            f32x4_mul(half, f32x4_mul(sr, horner5_x4(sr2, &GRADE_SIN_POLY))),
        ));
        let one = f32x4_splat(1.0);
        let w0 = f32x4_sub(one, w1);

        let dh = f32x4_add(
            f32x4_mul(gather_band8_x4(&hb.hue_shift_rad, k0), w0),
            f32x4_mul(gather_band8_x4(&hb.hue_shift_rad, k1), w1),
        );
        let sat = f32x4_add(
            f32x4_mul(gather_band8_x4(&hb.sat_scale, k0), w0),
            f32x4_mul(gather_band8_x4(&hb.sat_scale, k1), w1),
        );
        let dl = f32x4_add(
            f32x4_mul(gather_band8_x4(&hb.luma_shift, k0), w0),
            f32x4_mul(gather_band8_x4(&hb.luma_shift, k1), w1),
        );

        let gate = if hb.inv_chroma_gate > 0.0 {
            smoothstep01_x4(f32x4_mul(chroma, f32x4_splat(hb.inv_chroma_gate)))
        } else {
            one
        };
        let (sin_dh, cos_dh) = sincos_poly_x4(dh);
        let ra = f32x4_mul(
            f32x4_sub(f32x4_mul(ok_a, cos_dh), f32x4_mul(ok_b, sin_dh)),
            sat,
        );
        let rb = f32x4_mul(
            f32x4_add(f32x4_mul(ok_a, sin_dh), f32x4_mul(ok_b, cos_dh)),
            sat,
        );
        let rl = max0_pos_x4(f32x4_add(ok_l, f32x4_mul(dl, gate)));

        let nl = v128_bitselect(rl, ok_l, active);
        let na = v128_bitselect(ra, ok_a, active);
        let nb = v128_bitselect(rb, ok_b, active);

        let il_ = max0_pos_x4(f32x4_add(
            f32x4_add(nl, f32x4_mul(na, f32x4_splat(0.396_337_78))),
            f32x4_mul(nb, f32x4_splat(0.215_803_76)),
        ));
        let im_ = max0_pos_x4(f32x4_sub(
            f32x4_sub(nl, f32x4_mul(na, f32x4_splat(0.105_561_346))),
            f32x4_mul(nb, f32x4_splat(0.063_854_17)),
        ));
        let is_ = max0_pos_x4(f32x4_sub(
            f32x4_sub(nl, f32x4_mul(na, f32x4_splat(0.089_484_18))),
            f32x4_mul(nb, f32x4_splat(1.291_485_5)),
        ));

        let il = clamp_finite_x4(f32x4_mul(f32x4_mul(il_, il_), il_));
        let im = clamp_finite_x4(f32x4_mul(f32x4_mul(im_, im_), im_));
        let is = clamp_finite_x4(f32x4_mul(f32x4_mul(is_, is_), is_));

        [
            max0_pos_x4(clamp_finite_x4(f32x4_add(
                f32x4_sub(
                    f32x4_mul(il, f32x4_splat(4.076_741_7)),
                    f32x4_mul(im, f32x4_splat(3.307_711_6)),
                ),
                f32x4_mul(is, f32x4_splat(0.230_969_94)),
            ))),
            max0_pos_x4(clamp_finite_x4(f32x4_sub(
                f32x4_add(
                    f32x4_mul(il, f32x4_splat(-1.268_438)),
                    f32x4_mul(im, f32x4_splat(2.609_757_4)),
                ),
                f32x4_mul(is, f32x4_splat(0.341_319_38)),
            ))),
            max0_pos_x4(clamp_finite_x4(f32x4_add(
                f32x4_sub(
                    f32x4_mul(il, f32x4_splat(-0.004_196_086_3)),
                    f32x4_mul(im, f32x4_splat(0.703_418_6)),
                ),
                f32x4_mul(is, f32x4_splat(1.707_614_7)),
            ))),
        ]
    }

    #[inline(always)]
    fn split_coord_x4(u: v128, last: u32) -> (v128, v128) {
        let scaled = f32x4_mul(u, f32x4_splat(last as f32));
        let idx_raw = u32x4_trunc_sat_f32x4(scaled);
        let last_m1 = u32x4_splat(last - 1);
        let at_end = u32x4_gt(idx_raw, last_m1);
        let idx = u32x4_min(idx_raw, last_m1);
        let frac_raw = clamp01_pos_x4(f32x4_sub(scaled, f32x4_convert_u32x4(idx_raw)));
        let frac = v128_bitselect(f32x4_splat(1.0), frac_raw, at_end);
        (idx, frac)
    }

    /// # Safety
    /// Caller must ensure `2 <= table.len() <= GRADE_MAX_SIMD_CURVE_LEN`.
    #[inline(always)]
    unsafe fn eval_lut1d_x4(table: &[f32], x: v128) -> v128 {
        let last = (table.len() - 1) as u32;
        let u = clamp01_pos_x4(sanitize_finite_x4(x));
        let (idx_v, frac) = split_coord_x4(u, last);
        let i0 = u32x4_extract_lane::<0>(idx_v) as usize;
        let i1 = u32x4_extract_lane::<1>(idx_v) as usize;
        let i2 = u32x4_extract_lane::<2>(idx_v) as usize;
        let i3 = u32x4_extract_lane::<3>(idx_v) as usize;
        let tp = table.as_ptr();
        // SAFETY: `u` is in `[0.0, 1.0]` and `1 <= last < 2^24`, so each index
        // lies in `0..=last - 1` and `i + 1 < table.len()`.
        let (lo_v, hi_v) = unsafe {
            (
                f32x4(*tp.add(i0), *tp.add(i1), *tp.add(i2), *tp.add(i3)),
                f32x4(
                    *tp.add(i0 + 1),
                    *tp.add(i1 + 1),
                    *tp.add(i2 + 1),
                    *tp.add(i3 + 1),
                ),
            )
        };
        let omf = f32x4_sub(f32x4_splat(1.0), frac);
        clamp_finite_x4(f32x4_add(f32x4_mul(lo_v, omf), f32x4_mul(hi_v, frac)))
    }

    #[inline(always)]
    fn normalize_lut_channel_x4(v: v128, c: usize, lut: &SimdCubeLut3D<'_>) -> v128 {
        if lut.unit_domain {
            return clamp01_pos_x4(sanitize_finite_x4(v));
        }
        f32x4(
            scalar::grade_normalize_lut_channel(f32x4_extract_lane::<0>(v), c, lut),
            scalar::grade_normalize_lut_channel(f32x4_extract_lane::<1>(v), c, lut),
            scalar::grade_normalize_lut_channel(f32x4_extract_lane::<2>(v), c, lut),
            scalar::grade_normalize_lut_channel(f32x4_extract_lane::<3>(v), c, lut),
        )
    }

    /// # Safety
    /// `idx + 1 < entries_len` and `ep` points to `entries_len * 3` readable `f32`s.
    #[inline(always)]
    unsafe fn load_rgb3_interior(ep: *const f32, idx: usize) -> v128 {
        // SAFETY: `idx <= entries_len - 2`, so `idx * 3 + 4 <= entries_len * 3 - 2`;
        // `v128_load` permits unaligned addresses.
        unsafe { v128_load(ep.add(idx * 3).cast::<v128>()) }
    }

    /// # Safety
    /// `idx < entries_len` and `ep` points to `entries_len * 3` readable `f32`s.
    #[inline(always)]
    unsafe fn load_rgb3_any(ep: *const f32, entries_len: usize, idx: usize) -> v128 {
        if idx + 1 < entries_len {
            // SAFETY: `idx + 1 < entries_len`, so `idx * 3 + 4 <= entries_len * 3 - 2`.
            unsafe { v128_load(ep.add(idx * 3).cast::<v128>()) }
        } else {
            // SAFETY: `idx < entries_len`, so `idx * 3 + 0..3` are in bounds.
            unsafe {
                let p = ep.add(idx * 3);
                f32x4(*p, *p.add(1), *p.add(2), 0.0)
            }
        }
    }

    /// # Safety
    /// `scalar::grade_lut_valid(lut)` must hold.
    #[inline(always)]
    unsafe fn eval_lut3d_store_x4(
        chunk: &mut [[f32; 4]; 4],
        r: v128,
        g: v128,
        b: v128,
        a: v128,
        lut: &SimdCubeLut3D<'_>,
    ) {
        if lut.strength == 0.0 {
            store_rgba_soa_x4(chunk, r, g, b, a);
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

        let ox = u32x4_splat(1);
        let oy = u32x4_splat(n);
        let oz = u32x4_splat(n2);
        let base_v = u32x4_add(u32x4_add(ir, u32x4_mul(ig, oy)), u32x4_mul(ib, oz));

        let c_xy = f32x4_ge(dx, dy);
        let c_yz = f32x4_ge(dy, dz);
        let c_xz = f32x4_ge(dx, dz);
        let n_xy = v128_not(c_xy);
        let n_yz = v128_not(c_yz);
        let n_xz = v128_not(c_xz);

        let i1_v = u32x4_add(
            u32x4_add(
                v128_and(v128_and(c_xy, c_xz), ox),
                v128_and(v128_and(n_xy, c_yz), oy),
            ),
            v128_and(v128_and(n_xz, n_yz), oz),
        );
        let i2_v = u32x4_add(
            u32x4_add(
                v128_and(v128_or(c_xy, c_xz), ox),
                v128_and(v128_or(n_xy, c_yz), oy),
            ),
            v128_and(v128_or(n_xz, n_yz), oz),
        );

        let hi_xy = f32x4_max(dx, dy);
        let lo_xy = f32x4_min(dx, dy);
        let d_max = f32x4_max(hi_xy, dz);
        let d_mid = f32x4_max(lo_xy, f32x4_min(hi_xy, dz));
        let d_min = f32x4_min(lo_xy, dz);

        let w0_v = f32x4_sub(f32x4_splat(1.0), d_max);
        let w1_v = f32x4_sub(d_max, d_mid);
        let w2_v = f32x4_sub(d_mid, d_min);
        let w3_v = d_min;

        let base_a = [
            u32x4_extract_lane::<0>(base_v) as usize,
            u32x4_extract_lane::<1>(base_v) as usize,
            u32x4_extract_lane::<2>(base_v) as usize,
            u32x4_extract_lane::<3>(base_v) as usize,
        ];
        let i1_a = [
            u32x4_extract_lane::<0>(i1_v) as usize,
            u32x4_extract_lane::<1>(i1_v) as usize,
            u32x4_extract_lane::<2>(i1_v) as usize,
            u32x4_extract_lane::<3>(i1_v) as usize,
        ];
        let i2_a = [
            u32x4_extract_lane::<0>(i2_v) as usize,
            u32x4_extract_lane::<1>(i2_v) as usize,
            u32x4_extract_lane::<2>(i2_v) as usize,
            u32x4_extract_lane::<3>(i2_v) as usize,
        ];
        let w0_a = [
            f32x4_extract_lane::<0>(w0_v),
            f32x4_extract_lane::<1>(w0_v),
            f32x4_extract_lane::<2>(w0_v),
            f32x4_extract_lane::<3>(w0_v),
        ];
        let w1_a = [
            f32x4_extract_lane::<0>(w1_v),
            f32x4_extract_lane::<1>(w1_v),
            f32x4_extract_lane::<2>(w1_v),
            f32x4_extract_lane::<3>(w1_v),
        ];
        let w2_a = [
            f32x4_extract_lane::<0>(w2_v),
            f32x4_extract_lane::<1>(w2_v),
            f32x4_extract_lane::<2>(w2_v),
            f32x4_extract_lane::<3>(w2_v),
        ];
        let w3_a = [
            f32x4_extract_lane::<0>(w3_v),
            f32x4_extract_lane::<1>(w3_v),
            f32x4_extract_lane::<2>(w3_v),
            f32x4_extract_lane::<3>(w3_v),
        ];
        let alpha_a = [
            u32x4_extract_lane::<0>(a),
            u32x4_extract_lane::<1>(a),
            u32x4_extract_lane::<2>(a),
            u32x4_extract_lane::<3>(a),
        ];

        let need_blend = lut.strength != 1.0;
        let src_px = if need_blend {
            transpose_4x4_f32(r, g, b, a)
        } else {
            [f32x4_splat(0.0); 4]
        };
        let s_v = f32x4_splat(lut.strength);
        let oms_v = f32x4_splat(1.0 - lut.strength);
        let ep = lut.entries.as_ptr().cast::<f32>();
        let elen = lut.entries.len();
        let o111 = 1 + lut.size + lut.size * lut.size;
        let dp = chunk.as_mut_ptr().cast::<v128>();

        for k in 0..4 {
            let b0 = base_a[k];
            // SAFETY: caller verified `grade_lut_valid(lut)` and `ir, ig, ib <= n - 2`,
            // so `b0 + o111 <= n^3 - 1 < elen` and `b0`, `b0 + i1`, `b0 + i2 <= elen - 2`.
            let (va, vb, vc, vd) = unsafe {
                (
                    load_rgb3_interior(ep, b0),
                    load_rgb3_interior(ep, b0 + i1_a[k]),
                    load_rgb3_interior(ep, b0 + i2_a[k]),
                    load_rgb3_any(ep, elen, b0 + o111),
                )
            };
            let sum = f32x4_add(
                f32x4_add(
                    f32x4_add(
                        f32x4_mul(f32x4_splat(w0_a[k]), va),
                        f32x4_mul(f32x4_splat(w1_a[k]), vb),
                    ),
                    f32x4_mul(f32x4_splat(w2_a[k]), vc),
                ),
                f32x4_mul(f32x4_splat(w3_a[k]), vd),
            );
            let mut out = clamp_finite_x4(sum);
            if lut.srgb {
                out = srgb_to_linear_clamped_x4(out, 0b0111);
            }
            if need_blend {
                out = clamp_finite_x4(f32x4_add(f32x4_mul(src_px[k], oms_v), f32x4_mul(out, s_v)));
            }
            // Replace alpha as raw `u32` bits so NaN payloads/signs stay verbatim.
            let merged = u32x4_replace_lane::<3>(out, alpha_a[k]);
            // SAFETY: `k < 4`, so `dp.add(k)` is within the 64 writable bytes of `chunk`.
            unsafe { v128_store(dp.add(k), merged) };
        }
    }

    pub(crate) fn cube_lut_3d_tetra_rgba_f32(pixels: &mut [[f32; 4]], lut: &SimdCubeLut3D<'_>) {
        if !scalar::grade_lut_valid(lut) {
            return;
        }
        let pre_sanitize = lut.srgb || lut.strength != 1.0;
        let (chunks, tail) = pixels.as_chunks_mut::<4>();
        for chunk in chunks {
            let [r0, g0, b0, a] = load_rgba_soa_x4(chunk);
            let (r, g, b) = if pre_sanitize {
                (
                    sanitize_finite_x4(r0),
                    sanitize_finite_x4(g0),
                    sanitize_finite_x4(b0),
                )
            } else {
                (r0, g0, b0)
            };
            // SAFETY: `grade_lut_valid(lut)` was checked above.
            unsafe { eval_lut3d_store_x4(chunk, r, g, b, a, lut) };
        }
        if !tail.is_empty() {
            scalar::cube_lut_3d_tetra_rgba_f32(tail, lut);
        }
    }

    pub(crate) fn pointwise_grade_rgba_f32(pixels: &mut [[f32; 4]], params: &SimdGradeParams<'_>) {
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
            let [r0, g0, b0, a] = load_rgba_soa_x4(chunk);
            let mut rgb = [
                sanitize_finite_x4(r0),
                sanitize_finite_x4(g0),
                sanitize_finite_x4(b0),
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
                        srgb_to_linear_clamped_x4(mapped, 0b1111)
                    } else {
                        // SAFETY: `2 <= tbl.len() <= GRADE_MAX_SIMD_CURVE_LEN` checked above/on entry.
                        unsafe { eval_lut1d_x4(tbl, u) }
                    };
                }
            }
            if let Some(lut) = active_lut {
                // SAFETY: `grade_active_lut` verified `grade_lut_valid(lut)`.
                unsafe { eval_lut3d_store_x4(chunk, rgb[0], rgb[1], rgb[2], a, lut) };
            } else {
                store_rgba_soa_x4(chunk, rgb[0], rgb[1], rgb[2], a);
            }
        }
        if !tail.is_empty() {
            scalar::pointwise_grade_rgba_f32(tail, params);
        }
    }

    // ------------------------------------------------------------------------
    // M26 Wave 2: strictly FMA-free wasm32 simd128 blend_mode_rgba_f32 & mask_eval_f32
    // ------------------------------------------------------------------------

    #[inline(always)]
    fn sel_x4(cond: v128, if_true: v128, if_false: v128) -> v128 {
        v128_bitselect(if_true, if_false, cond)
    }

    #[inline(always)]
    fn sanitize_unit_x4(v: v128) -> v128 {
        clamp01_pos_x4(sanitize_finite_x4(v))
    }

    #[inline(always)]
    fn abs_x4(v: v128) -> v128 {
        v128_and(v, u32x4_splat(0x7fff_ffff))
    }

    #[inline(always)]
    fn min2_x4(a: v128, b: v128) -> v128 {
        sel_x4(f32x4_lt(a, b), a, b)
    }

    #[inline(always)]
    fn max2_x4(a: v128, b: v128) -> v128 {
        sel_x4(f32x4_gt(a, b), a, b)
    }

    #[inline(always)]
    fn screen_x4(cb: v128, cs: v128) -> v128 {
        clamp01_pos_x4(f32x4_sub(f32x4_add(cb, cs), f32x4_mul(cb, cs)))
    }

    #[inline(always)]
    fn color_dodge_x4(cb: v128, cs: v128) -> v128 {
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let cb_zero = f32x4_eq(cb, zero);
        let cs_one = f32x4_eq(cs, one);
        let denom = sel_x4(cs_one, one, f32x4_sub(one, cs));
        let q = clamp01_pos_x4(f32x4_div(cb, denom));
        sel_x4(cb_zero, zero, sel_x4(cs_one, one, q))
    }

    #[inline(always)]
    fn color_burn_x4(cb: v128, cs: v128) -> v128 {
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let cb_one = f32x4_eq(cb, one);
        let cs_zero = f32x4_eq(cs, zero);
        let denom = sel_x4(cs_zero, one, cs);
        let q = clamp01_pos_x4(f32x4_div(f32x4_sub(one, cb), denom));
        let r = clamp01_pos_x4(f32x4_sub(one, q));
        sel_x4(cb_one, one, sel_x4(cs_zero, zero, r))
    }

    #[inline(always)]
    fn hard_light_x4(cb: v128, cs: v128) -> v128 {
        let two_s = f32x4_mul(f32x4_splat(2.0), cs);
        let lo = f32x4_mul(cb, two_s);
        let hi = screen_x4(cb, f32x4_sub(two_s, f32x4_splat(1.0)));
        sel_x4(f32x4_le(cs, f32x4_splat(0.5)), lo, hi)
    }

    #[inline(always)]
    fn soft_light_x4(cb: v128, cs: v128) -> v128 {
        let one = f32x4_splat(1.0);
        let two_s = f32x4_mul(f32x4_splat(2.0), cs);
        let lo_term = f32x4_mul(f32x4_mul(f32x4_sub(one, two_s), cb), f32x4_sub(one, cb));
        let lo = clamp01_pos_x4(f32x4_sub(cb, lo_term));
        let c1 = f32x4_sub(f32x4_mul(f32x4_splat(16.0), cb), f32x4_splat(12.0));
        let c2 = f32x4_add(f32x4_mul(c1, cb), f32x4_splat(4.0));
        let d_lo = f32x4_mul(c2, cb);
        let d_hi = f32x4_sqrt(cb);
        let d = sel_x4(f32x4_le(cb, f32x4_splat(0.25)), d_lo, d_hi);
        let hi = clamp01_pos_x4(f32x4_add(
            cb,
            f32x4_mul(f32x4_sub(two_s, one), f32x4_sub(d, cb)),
        ));
        sel_x4(f32x4_le(cs, f32x4_splat(0.5)), lo, hi)
    }

    #[inline(always)]
    fn vivid_light_x4(cb: v128, cs: v128) -> v128 {
        let two_s = f32x4_mul(f32x4_splat(2.0), cs);
        let lo = color_burn_x4(cb, two_s);
        let hi = color_dodge_x4(cb, f32x4_sub(two_s, f32x4_splat(1.0)));
        sel_x4(f32x4_le(cs, f32x4_splat(0.5)), lo, hi)
    }

    #[inline(always)]
    fn pin_light_x4(cb: v128, cs: v128) -> v128 {
        let two_s = f32x4_mul(f32x4_splat(2.0), cs);
        let lo = min2_x4(cb, two_s);
        let hi = max2_x4(cb, f32x4_sub(two_s, f32x4_splat(1.0)));
        sel_x4(f32x4_le(cs, f32x4_splat(0.5)), lo, hi)
    }

    #[inline(always)]
    fn divide_x4(cb: v128, cs: v128) -> v128 {
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let cb_zero = f32x4_eq(cb, zero);
        let cs_zero = f32x4_eq(cs, zero);
        let denom = sel_x4(cs_zero, one, cs);
        let q = clamp01_pos_x4(f32x4_div(cb, denom));
        sel_x4(cb_zero, zero, sel_x4(cs_zero, one, q))
    }

    #[inline(always)]
    fn w3c_lum_x4(c: [v128; 3]) -> v128 {
        blend3_x4(
            c[0],
            c[1],
            c[2],
            scalar::BLEND_W3C_LUM_R,
            scalar::BLEND_W3C_LUM_G,
            scalar::BLEND_W3C_LUM_B,
        )
    }

    #[inline(always)]
    fn w3c_sat_x4(c: [v128; 3]) -> v128 {
        let mn = min2_x4(min2_x4(c[0], c[1]), c[2]);
        let mx = max2_x4(max2_x4(c[0], c[1]), c[2]);
        f32x4_sub(mx, mn)
    }

    #[inline(always)]
    fn w3c_clip_color_x4(mut c: [v128; 3]) -> [v128; 3] {
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let l = w3c_lum_x4(c);
        let n = min2_x4(min2_x4(c[0], c[1]), c[2]);
        let x = max2_x4(max2_x4(c[0], c[1]), c[2]);

        let n_lt0 = f32x4_lt(n, zero);
        if v128_any_true(n_lt0) {
            let denom = f32x4_sub(l, n);
            let d_pos = f32x4_gt(denom, zero);
            let safe_d = sel_x4(d_pos, denom, one);
            for ch in &mut c {
                let adj = f32x4_add(l, f32x4_div(f32x4_mul(f32x4_sub(*ch, l), l), safe_d));
                *ch = sel_x4(n_lt0, sel_x4(d_pos, adj, zero), *ch);
            }
        }

        let x_gt1 = f32x4_gt(x, one);
        if v128_any_true(x_gt1) {
            let denom = f32x4_sub(x, l);
            let d_pos = f32x4_gt(denom, zero);
            let safe_d = sel_x4(d_pos, denom, one);
            let one_m_l = f32x4_sub(one, l);
            for ch in &mut c {
                let adj = f32x4_add(l, f32x4_div(f32x4_mul(f32x4_sub(*ch, l), one_m_l), safe_d));
                *ch = sel_x4(x_gt1, sel_x4(d_pos, adj, one), *ch);
            }
        }

        [
            clamp01_pos_x4(c[0]),
            clamp01_pos_x4(c[1]),
            clamp01_pos_x4(c[2]),
        ]
    }

    #[inline(always)]
    fn w3c_set_lum_x4(c: [v128; 3], l: v128) -> [v128; 3] {
        let d = f32x4_sub(l, w3c_lum_x4(c));
        w3c_clip_color_x4([f32x4_add(c[0], d), f32x4_add(c[1], d), f32x4_add(c[2], d)])
    }

    #[inline(always)]
    fn w3c_set_sat_ch_x4(
        v: v128,
        mn: v128,
        mx: v128,
        safe_span: v128,
        s: v128,
        active: v128,
    ) -> v128 {
        let zero = f32x4_splat(0.0);
        let mid = f32x4_div(f32x4_mul(f32x4_sub(v, mn), s), safe_span);
        let r = sel_x4(f32x4_eq(v, mx), s, mid);
        let r = sel_x4(f32x4_eq(v, mn), zero, r);
        sel_x4(active, r, zero)
    }

    #[inline(always)]
    fn w3c_set_sat_x4(c: [v128; 3], s: v128) -> [v128; 3] {
        let mn = min2_x4(min2_x4(c[0], c[1]), c[2]);
        let mx = max2_x4(max2_x4(c[0], c[1]), c[2]);
        let active = f32x4_gt(mx, mn);
        let safe_span = sel_x4(active, f32x4_sub(mx, mn), f32x4_splat(1.0));
        [
            w3c_set_sat_ch_x4(c[0], mn, mx, safe_span, s, active),
            w3c_set_sat_ch_x4(c[1], mn, mx, safe_span, s, active),
            w3c_set_sat_ch_x4(c[2], mn, mx, safe_span, s, active),
        ]
    }

    #[inline(always)]
    fn blend_sep_ch_x4<const MODE: u8>(b: v128, s: v128) -> v128 {
        let one = f32x4_splat(1.0);
        let two = f32x4_splat(2.0);
        match MODE {
            0 => s,
            1 => f32x4_mul(b, s),
            2 => screen_x4(b, s),
            3 => hard_light_x4(s, b),
            4 => min2_x4(b, s),
            5 => max2_x4(b, s),
            6 => color_dodge_x4(b, s),
            7 => color_burn_x4(b, s),
            8 => hard_light_x4(b, s),
            9 => soft_light_x4(b, s),
            10 => abs_x4(f32x4_sub(b, s)),
            11 => clamp01_pos_x4(f32x4_sub(f32x4_add(b, s), f32x4_mul(f32x4_mul(two, b), s))),
            12 => clamp01_pos_x4(f32x4_add(b, s)),
            13 => clamp01_pos_x4(f32x4_sub(f32x4_add(b, s), one)),
            14 => vivid_light_x4(b, s),
            15 => clamp01_pos_x4(f32x4_add(b, f32x4_sub(f32x4_mul(two, s), one))),
            16 => pin_light_x4(b, s),
            17 => sel_x4(f32x4_ge(f32x4_add(b, s), one), one, f32x4_splat(0.0)),
            18 => clamp01_pos_x4(f32x4_sub(b, s)),
            _ => divide_x4(b, s),
        }
    }

    #[inline(always)]
    fn blend_rgb_x4<const MODE: u8>(cb: [v128; 3], cs: [v128; 3]) -> [v128; 3] {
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

    #[inline(always)]
    fn blend_chunk_x4<const MODE: u8>(
        d_chunk: &mut [[f32; 4]; 4],
        s_chunk: &[[f32; 4]; 4],
        eff: v128,
        eff_pos: v128,
        alpha: crate::SimdBlendAlpha,
    ) {
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let [sr, sg, sb, sa] = load_rgba_soa_x4(s_chunk);

        if alpha == crate::SimdBlendAlpha::Opaque {
            let [dr, dg, db, da] = load_rgba_soa_x4(d_chunk);
            let cb = [
                sanitize_unit_x4(dr),
                sanitize_unit_x4(dg),
                sanitize_unit_x4(db),
            ];
            let cs = [
                sanitize_unit_x4(sr),
                sanitize_unit_x4(sg),
                sanitize_unit_x4(sb),
            ];
            let bm = blend_rgb_x4::<MODE>(cb, cs);
            let inv = f32x4_sub(one, eff);
            let o0 = clamp01_pos_x4(f32x4_add(f32x4_mul(inv, cb[0]), f32x4_mul(eff, bm[0])));
            let o1 = clamp01_pos_x4(f32x4_add(f32x4_mul(inv, cb[1]), f32x4_mul(eff, bm[1])));
            let o2 = clamp01_pos_x4(f32x4_add(f32x4_mul(inv, cb[2]), f32x4_mul(eff, bm[2])));
            store_rgba_soa_x4(
                d_chunk,
                sel_x4(eff_pos, o0, dr),
                sel_x4(eff_pos, o1, dg),
                sel_x4(eff_pos, o2, db),
                sel_x4(eff_pos, one, da),
            );
            return;
        }

        let as_raw = sanitize_unit_x4(sa);
        let as_eff = f32x4_mul(as_raw, eff);
        let active = f32x4_gt(as_eff, zero);
        if !v128_any_true(active) {
            return;
        }

        let [dr, dg, db, da] = load_rgba_soa_x4(d_chunk);
        let ab = sanitize_unit_x4(da);
        let mut cb = [
            sanitize_unit_x4(dr),
            sanitize_unit_x4(dg),
            sanitize_unit_x4(db),
        ];
        let mut cs = [
            sanitize_unit_x4(sr),
            sanitize_unit_x4(sg),
            sanitize_unit_x4(sb),
        ];
        if alpha == crate::SimdBlendAlpha::Premultiplied {
            if !u32x4_all_true(f32x4_eq(ab, one)) {
                let ab_pos = f32x4_gt(ab, zero);
                let safe_ab = sel_x4(ab_pos, ab, one);
                cb = [
                    sel_x4(ab_pos, clamp01_pos_x4(f32x4_div(cb[0], safe_ab)), zero),
                    sel_x4(ab_pos, clamp01_pos_x4(f32x4_div(cb[1], safe_ab)), zero),
                    sel_x4(ab_pos, clamp01_pos_x4(f32x4_div(cb[2], safe_ab)), zero),
                ];
            }
            if !u32x4_all_true(f32x4_eq(as_raw, one)) {
                let as_pos = f32x4_gt(as_raw, zero);
                let safe_as = sel_x4(as_pos, as_raw, one);
                cs = [
                    clamp01_pos_x4(f32x4_div(cs[0], safe_as)),
                    clamp01_pos_x4(f32x4_div(cs[1], safe_as)),
                    clamp01_pos_x4(f32x4_div(cs[2], safe_as)),
                ];
            }
        }

        let bm = blend_rgb_x4::<MODE>(cb, cs);
        let inv_ab = f32x4_sub(one, ab);
        let inv_as = f32x4_sub(one, as_eff);
        let w_b = f32x4_mul(inv_as, ab);
        let w_s = f32x4_mul(as_eff, inv_ab);
        let w_m = f32x4_mul(as_eff, ab);
        let ao = clamp01_pos_x4(f32x4_add(as_eff, w_b));
        let p0 = f32x4_add(
            f32x4_add(f32x4_mul(w_b, cb[0]), f32x4_mul(w_s, cs[0])),
            f32x4_mul(w_m, bm[0]),
        );
        let p1 = f32x4_add(
            f32x4_add(f32x4_mul(w_b, cb[1]), f32x4_mul(w_s, cs[1])),
            f32x4_mul(w_m, bm[1]),
        );
        let p2 = f32x4_add(
            f32x4_add(f32x4_mul(w_b, cb[2]), f32x4_mul(w_s, cs[2])),
            f32x4_mul(w_m, bm[2]),
        );

        let (o0, o1, o2, oa) = if alpha == crate::SimdBlendAlpha::Premultiplied {
            (
                min2_x4(clamp01_pos_x4(p0), ao),
                min2_x4(clamp01_pos_x4(p1), ao),
                min2_x4(clamp01_pos_x4(p2), ao),
                ao,
            )
        } else if u32x4_all_true(f32x4_eq(ao, one)) {
            (
                clamp01_pos_x4(p0),
                clamp01_pos_x4(p1),
                clamp01_pos_x4(p2),
                ao,
            )
        } else {
            let ao_pos = f32x4_gt(ao, zero);
            let safe_ao = sel_x4(ao_pos, ao, one);
            (
                sel_x4(ao_pos, clamp01_pos_x4(f32x4_div(p0, safe_ao)), zero),
                sel_x4(ao_pos, clamp01_pos_x4(f32x4_div(p1, safe_ao)), zero),
                sel_x4(ao_pos, clamp01_pos_x4(f32x4_div(p2, safe_ao)), zero),
                sel_x4(ao_pos, ao, zero),
            )
        };

        store_rgba_soa_x4(
            d_chunk,
            sel_x4(active, o0, dr),
            sel_x4(active, o1, dg),
            sel_x4(active, o2, db),
            sel_x4(active, oa, da),
        );
    }

    fn blend_loop_x4<const MODE: u8>(
        d_chunks: &mut [[[f32; 4]; 4]],
        s_chunks: &[[[f32; 4]; 4]],
        m_chunks: Option<&[[f32; 4]]>,
        op: f32,
        alpha: crate::SimdBlendAlpha,
    ) {
        let op_v = f32x4_splat(op);
        let zero = f32x4_splat(0.0);
        match m_chunks {
            Some(mc) => {
                for ((dc, sc), m) in d_chunks.iter_mut().zip(s_chunks.iter()).zip(mc.iter()) {
                    // SAFETY: `m` holds 4 contiguous readable `f32`s (16 bytes);
                    // `v128_load` permits unaligned addresses.
                    let mv = unsafe { v128_load(m.as_ptr().cast::<v128>()) };
                    let eff = f32x4_mul(op_v, sanitize_unit_x4(mv));
                    let eff_pos = f32x4_gt(eff, zero);
                    if !v128_any_true(eff_pos) {
                        continue;
                    }
                    blend_chunk_x4::<MODE>(dc, sc, eff, eff_pos, alpha);
                }
            }
            None => {
                let all_on = u32x4_splat(0xffff_ffff);
                for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                    blend_chunk_x4::<MODE>(dc, sc, op_v, all_on, alpha);
                }
            }
        }
    }

    /// `wasm32` `simd128` implementation of [`crate::blend_mode_rgba_f32`].
    pub(crate) fn blend_mode_rgba_f32(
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

    #[inline(always)]
    fn mask_falloff_x4(
        coord: v128,
        edge0: v128,
        inv_f: v128,
        feathered: bool,
        smoothstep: bool,
        invert: bool,
    ) -> v128 {
        let one = f32x4_splat(1.0);
        let f = if feathered {
            let t = f32x4_mul(f32x4_sub(coord, edge0), inv_f);
            if smoothstep {
                smoothstep01_x4(t)
            } else {
                clamp01_pos_x4(t)
            }
        } else {
            sel_x4(f32x4_le(coord, edge0), f32x4_splat(0.0), one)
        };
        if invert { f } else { f32x4_sub(one, f) }
    }

    #[inline(always)]
    fn mask_ramp_out_x4(dist: v128, tol: v128, inv_s: v128, feathered: bool) -> v128 {
        let one = f32x4_splat(1.0);
        if feathered {
            f32x4_sub(one, smoothstep01_x4(f32x4_mul(f32x4_sub(dist, tol), inv_s)))
        } else {
            sel_x4(f32x4_le(dist, tol), one, f32x4_splat(0.0))
        }
    }

    /// `wasm32` `simd128` implementation of [`crate::mask_eval_f32`].
    pub(crate) fn mask_eval_f32(out: &mut [f32], params: &crate::SimdMaskParams<'_>) {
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
                let half = f32x4_splat(0.5);
                let sx = f32x4_splat(start_x);
                let dx_v = f32x4_splat(dir_x);
                let y_term = f32x4_splat((((y as f32) + 0.5) - start_y) * dir_y);
                let e0 = f32x4_splat(edge0);
                let feathered = inv_feather.is_finite() && inv_feather > 0.0;
                let inv_f = f32x4_splat(inv_feather);
                let mut xi = i32x4_add(i32x4_splat(x0 as i32), i32x4(0, 1, 2, 3));
                let step = i32x4_splat(4);
                for chunk in chunks {
                    let px = f32x4_add(f32x4_convert_i32x4(xi), half);
                    let t = f32x4_add(f32x4_mul(f32x4_sub(px, sx), dx_v), y_term);
                    let v = mask_falloff_x4(t, e0, inv_f, feathered, smoothstep, invert);
                    // SAFETY: `chunk` holds 4 contiguous writable `f32`s (16 bytes);
                    // `v128_store` permits unaligned addresses.
                    unsafe { v128_store(chunk.as_mut_ptr().cast::<v128>(), v) };
                    xi = i32x4_add(xi, step);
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
                let half = f32x4_splat(0.5);
                let cx = f32x4_splat(center_x);
                let dy = ((y as f32) + 0.5) - center_y;
                let m00_v = f32x4_splat(m00);
                let m10_v = f32x4_splat(m10);
                let uy = f32x4_splat(dy * m01);
                let vy = f32x4_splat(dy * m11);
                let inner_v = f32x4_splat(inner);
                let feathered = inv_feather.is_finite() && inv_feather > 0.0;
                let inv_f = f32x4_splat(inv_feather);
                let mut xi = i32x4_add(i32x4_splat(x0 as i32), i32x4(0, 1, 2, 3));
                let step = i32x4_splat(4);
                for chunk in chunks {
                    let dx = f32x4_sub(f32x4_add(f32x4_convert_i32x4(xi), half), cx);
                    let u = f32x4_add(f32x4_mul(dx, m00_v), uy);
                    let v = f32x4_add(f32x4_mul(dx, m10_v), vy);
                    let r = f32x4_sqrt(f32x4_add(f32x4_mul(u, u), f32x4_mul(v, v)));
                    let out_v = mask_falloff_x4(r, inner_v, inv_f, feathered, smoothstep, invert);
                    // SAFETY: `chunk` holds 4 contiguous writable `f32`s (16 bytes);
                    // `v128_store` permits unaligned addresses.
                    unsafe { v128_store(chunk.as_mut_ptr().cast::<v128>(), out_v) };
                    xi = i32x4_add(xi, step);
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
                let lo_v = f32x4_splat(lo);
                let hi_v = f32x4_splat(hi);
                let feathered = inv_feather.is_finite() && inv_feather > 0.0;
                let inv_f = f32x4_splat(inv_feather);
                let one = f32x4_splat(1.0);
                let zero = f32x4_splat(0.0);
                for (oc, sc) in o_chunks.iter_mut().zip(s_chunks.iter()) {
                    let [r, g, b, _] = load_rgba_soa_x4(sc);
                    let y = max0_pos_x4(clamp_finite_x4(blend3_x4(
                        sanitize_finite_x4(r),
                        sanitize_finite_x4(g),
                        sanitize_finite_x4(b),
                        GRADE_LUMA_R,
                        GRADE_LUMA_G,
                        GRADE_LUMA_B,
                    )));
                    let v = if feathered {
                        let w_lo =
                            f32x4_sub(one, smoothstep01_x4(f32x4_mul(f32x4_sub(lo_v, y), inv_f)));
                        let w_hi =
                            f32x4_sub(one, smoothstep01_x4(f32x4_mul(f32x4_sub(y, hi_v), inv_f)));
                        f32x4_mul(w_lo, w_hi)
                    } else {
                        let inside = v128_and(f32x4_ge(y, lo_v), f32x4_le(y, hi_v));
                        sel_x4(inside, one, zero)
                    };
                    let out_v = if invert { f32x4_sub(one, v) } else { v };
                    // SAFETY: `oc` holds 4 contiguous writable `f32`s (16 bytes);
                    // `v128_store` permits unaligned addresses.
                    unsafe { v128_store(oc.as_mut_ptr().cast::<v128>(), out_v) };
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
                let tl = f32x4_splat(target_l);
                let ta = f32x4_splat(target_a);
                let tb = f32x4_splat(target_b);
                let tc = f32x4_splat(target_chroma);
                let toct = f32x4_splat(target_oct);
                let dtol = f32x4_splat(dist_tol);
                let ctol = f32x4_splat(chroma_tol);
                let htol = f32x4_splat(hue_tol_oct);
                let s_feath = inv_smooth.is_finite() && inv_smooth > 0.0;
                let h_feath = inv_hue_smooth_oct.is_finite() && inv_hue_smooth_oct > 0.0;
                let inv_s = f32x4_splat(inv_smooth);
                let inv_hs = f32x4_splat(inv_hue_smooth_oct);
                let one = f32x4_splat(1.0);
                let zero = f32x4_splat(0.0);
                let four = f32x4_splat(4.0);
                let eight = f32x4_splat(8.0);
                let eps = f32x4_splat(GRADE_HUE_NEUTRAL_EPS);
                for (oc, sc) in o_chunks.iter_mut().zip(s_chunks.iter()) {
                    let [r, g, b, _] = load_rgba_soa_x4(sc);
                    let [ok_l, ok_a, ok_b] = linear_srgb_to_oklab_x4([
                        sanitize_finite_x4(r),
                        sanitize_finite_x4(g),
                        sanitize_finite_x4(b),
                    ]);
                    let dl = f32x4_sub(ok_l, tl);
                    let da = f32x4_sub(ok_a, ta);
                    let db = f32x4_sub(ok_b, tb);
                    let dist = f32x4_sqrt(f32x4_add(
                        f32x4_add(f32x4_mul(dl, dl), f32x4_mul(da, da)),
                        f32x4_mul(db, db),
                    ));
                    let chroma =
                        f32x4_sqrt(f32x4_add(f32x4_mul(ok_a, ok_a), f32x4_mul(ok_b, ok_b)));
                    let dc = abs_x4(f32x4_sub(chroma, tc));
                    let w_dist = mask_ramp_out_x4(dist, dtol, inv_s, s_feath);
                    let w_chroma = mask_ramp_out_x4(dc, ctol, inv_s, s_feath);
                    let w_hue = if use_hue {
                        let oct = atan2_octants_x4(ok_b, ok_a);
                        let raw = abs_x4(f32x4_sub(oct, toct));
                        let dh = sel_x4(f32x4_gt(raw, four), f32x4_sub(eight, raw), raw);
                        let wh = mask_ramp_out_x4(dh, htol, inv_hs, h_feath);
                        sel_x4(f32x4_gt(chroma, eps), wh, zero)
                    } else {
                        one
                    };
                    let v = f32x4_mul(f32x4_mul(w_dist, w_chroma), w_hue);
                    let out_v = if invert { f32x4_sub(one, v) } else { v };
                    // SAFETY: `oc` holds 4 contiguous writable `f32`s (16 bytes);
                    // `v128_store` permits unaligned addresses.
                    unsafe { v128_store(oc.as_mut_ptr().cast::<v128>(), out_v) };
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

/// Strictly FMA-free `wasm32::simd128` spatial row kernels (0-ULP bit-exact with `scalar`).
pub(crate) mod spatial_fx_kernels {
    use core::arch::wasm32::{
        f32x4, f32x4_add, f32x4_extract_lane, f32x4_max, f32x4_min, f32x4_mul, f32x4_splat,
        u32x4_gt, u32x4_le, u32x4_shuffle, u32x4_splat, v128, v128_and, v128_load, v128_store,
    };

    #[inline(always)]
    fn load_px(px: &[f32; 4]) -> v128 {
        f32x4(px[0], px[1], px[2], px[3])
    }

    #[inline(always)]
    fn store_px(px: &mut [f32; 4], v: v128) {
        *px = [
            f32x4_extract_lane::<0>(v),
            f32x4_extract_lane::<1>(v),
            f32x4_extract_lane::<2>(v),
            f32x4_extract_lane::<3>(v),
        ];
    }

    #[inline(always)]
    fn canon_finite_x4(v: v128) -> v128 {
        let abs = v128_and(v, u32x4_splat(0x7fff_ffff));
        let fin = u32x4_le(abs, u32x4_splat(0x7f7f_ffff));
        let nz = u32x4_gt(abs, u32x4_splat(0));
        v128_and(v, v128_and(fin, nz))
    }

    #[inline(always)]
    fn cs_x4(a: v128, b: v128) -> (v128, v128) {
        (f32x4_min(a, b), f32x4_max(a, b))
    }

    #[inline(always)]
    fn accum_sym_x4(acc: v128, lo: v128, hi: v128, w: v128) -> v128 {
        f32x4_add(acc, f32x4_mul(f32x4_add(lo, hi), w))
    }

    pub(crate) fn convolve_sym_h_rgba_f32(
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
        let vw0 = f32x4_splat(w0);
        let (dst_quads, dst_tail) = dst[..n].as_chunks_mut::<4>();
        for (qi, out_q) in dst_quads.iter_mut().enumerate() {
            let x = qi * 4;
            let cq = &padded_src[x + r..x + r + 4];
            let mut a0 = f32x4_mul(load_px(&cq[0]), vw0);
            let mut a1 = f32x4_mul(load_px(&cq[1]), vw0);
            let mut a2 = f32x4_mul(load_px(&cq[2]), vw0);
            let mut a3 = f32x4_mul(load_px(&cq[3]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = f32x4_splat(w);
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
            let mut acc = f32x4_mul(load_px(&win[r]), vw0);
            for (k, &w) in tail_w.iter().enumerate() {
                let d = k + 1;
                let vw = f32x4_splat(w);
                acc = accum_sym_x4(acc, load_px(&win[r - d]), load_px(&win[r + d]), vw);
            }
            store_px(out_p, acc);
        }
    }

    pub(crate) fn convolve_sym_v_rgba_f32(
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
        // `k`-outer tap-grouped sequential row sweeps (4 pixels / 64 B cache line
        // per step): preserves exact left-to-right `scalar` rounding order (0-ULP),
        // cuts `dst` read/write passes ~3x (2-tap init = 6 streams, 3-tap accum =
        // 7 streams), and stays within an 8-way L1D set on power-of-two strides.
        let vw0 = f32x4_splat(w0);
        if let [w1, w2, rest @ ..] = tail_w {
            let rp = rows.as_ptr();
            let dst_p = dst.as_mut_ptr();
            let n4 = n & !3;
            let (vw1, vw2) = (f32x4_splat(*w1), f32x4_splat(*w2));
            // SAFETY: `r = tail_w.len() >= 2`, `2 * r * stride + n <= rows.len()`,
            // `n <= dst.len()`, `rows` and `dst` are disjoint slices, and each
            // `[f32; 4]` is 16 bytes (`v128_load`/`v128_store` accept unaligned ptrs).
            unsafe {
                let (mut dp, mut cp) = (dst_p, rp.add(r * stride));
                let (mut l0, mut h0) = (rp.add((r - 1) * stride), rp.add((r + 1) * stride));
                let (mut l1, mut h1) = (rp.add((r - 2) * stride), rp.add((r + 2) * stride));
                let end4 = dst_p.add(n4);
                while dp < end4 {
                    for j in 0..4 {
                        let a = accum_sym_x4(
                            f32x4_mul(v128_load(cp.add(j).cast()), vw0),
                            v128_load(l0.add(j).cast()),
                            v128_load(h0.add(j).cast()),
                            vw1,
                        );
                        v128_store(
                            dp.add(j).cast(),
                            accum_sym_x4(
                                a,
                                v128_load(l1.add(j).cast()),
                                v128_load(h1.add(j).cast()),
                                vw2,
                            ),
                        );
                    }
                    dp = dp.add(4);
                    cp = cp.add(4);
                    l0 = l0.add(4);
                    h0 = h0.add(4);
                    l1 = l1.add(4);
                    h1 = h1.add(4);
                }
                let end = dst_p.add(n);
                while dp < end {
                    let a = accum_sym_x4(
                        f32x4_mul(v128_load(cp.cast()), vw0),
                        v128_load(l0.cast()),
                        v128_load(h0.cast()),
                        vw1,
                    );
                    v128_store(
                        dp.cast(),
                        accum_sym_x4(a, v128_load(l1.cast()), v128_load(h1.cast()), vw2),
                    );
                    dp = dp.add(1);
                    cp = cp.add(1);
                    l0 = l0.add(1);
                    h0 = h0.add(1);
                    l1 = l1.add(1);
                    h1 = h1.add(1);
                }
            }
            let mut k = 2usize;
            let (triples, rem_w) = rest.as_chunks::<3>();
            for wt in triples {
                let (vw1, vw2, vw3) = (f32x4_splat(wt[0]), f32x4_splat(wt[1]), f32x4_splat(wt[2]));
                // SAFETY: `k + 3 <= r`, so `0 <= r - k - 3` and `r + k + 3 <= 2 * r`;
                // every row spans `n` valid `[f32; 4]` elements disjoint from `dst[..n]`.
                unsafe {
                    let mut dp = dst_p;
                    let (mut l0, mut h0) =
                        (rp.add((r - k - 1) * stride), rp.add((r + k + 1) * stride));
                    let (mut l1, mut h1) =
                        (rp.add((r - k - 2) * stride), rp.add((r + k + 2) * stride));
                    let (mut l2, mut h2) =
                        (rp.add((r - k - 3) * stride), rp.add((r + k + 3) * stride));
                    let end4 = dst_p.add(n4);
                    while dp < end4 {
                        for j in 0..4 {
                            let a = accum_sym_x4(
                                v128_load(dp.add(j).cast()),
                                v128_load(l0.add(j).cast()),
                                v128_load(h0.add(j).cast()),
                                vw1,
                            );
                            let a = accum_sym_x4(
                                a,
                                v128_load(l1.add(j).cast()),
                                v128_load(h1.add(j).cast()),
                                vw2,
                            );
                            v128_store(
                                dp.add(j).cast(),
                                accum_sym_x4(
                                    a,
                                    v128_load(l2.add(j).cast()),
                                    v128_load(h2.add(j).cast()),
                                    vw3,
                                ),
                            );
                        }
                        dp = dp.add(4);
                        l0 = l0.add(4);
                        h0 = h0.add(4);
                        l1 = l1.add(4);
                        h1 = h1.add(4);
                        l2 = l2.add(4);
                        h2 = h2.add(4);
                    }
                    let end = dst_p.add(n);
                    while dp < end {
                        let a = accum_sym_x4(
                            v128_load(dp.cast()),
                            v128_load(l0.cast()),
                            v128_load(h0.cast()),
                            vw1,
                        );
                        let a = accum_sym_x4(a, v128_load(l1.cast()), v128_load(h1.cast()), vw2);
                        v128_store(
                            dp.cast(),
                            accum_sym_x4(a, v128_load(l2.cast()), v128_load(h2.cast()), vw3),
                        );
                        dp = dp.add(1);
                        l0 = l0.add(1);
                        h0 = h0.add(1);
                        l1 = l1.add(1);
                        h1 = h1.add(1);
                        l2 = l2.add(1);
                        h2 = h2.add(1);
                    }
                }
                k += 3;
            }
            for &w in rem_w {
                let d = k + 1;
                let vw = f32x4_splat(w);
                let lo_row = &rows[(r - d) * stride..(r - d) * stride + n];
                let hi_row = &rows[(r + d) * stride..(r + d) * stride + n];
                for ((out, l), h) in dst[..n].iter_mut().zip(lo_row).zip(hi_row) {
                    let v = accum_sym_x4(load_px(out), load_px(l), load_px(h), vw);
                    store_px(out, v);
                }
                k += 1;
            }
        } else {
            let center = &rows[r * stride..r * stride + n];
            if let [w1] = tail_w {
                let vw1 = f32x4_splat(*w1);
                let lo_row = &rows[..n];
                let hi_row = &rows[2 * stride..2 * stride + n];
                for (((out, c), l), h) in dst[..n].iter_mut().zip(center).zip(lo_row).zip(hi_row) {
                    store_px(
                        out,
                        accum_sym_x4(f32x4_mul(load_px(c), vw0), load_px(l), load_px(h), vw1),
                    );
                }
            } else {
                for (out, c) in dst[..n].iter_mut().zip(center) {
                    store_px(out, f32x4_mul(load_px(c), vw0));
                }
            }
        }
    }

    pub(crate) fn median3x3_row_rgba_f32(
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

            let m0 = f32x4_max(f32x4_max(a0, b0), c0);
            let m2 = f32x4_min(f32x4_min(a2, b2), c2);
            let (d0, d1) = cs_x4(a1, b1);
            let d1 = f32x4_min(d1, c1);
            let m1 = f32x4_max(d0, d1);

            let (e0, e1) = cs_x4(m0, m1);
            let e1 = f32x4_min(e1, m2);
            let med = f32x4_max(e0, e1);
            store_px(out_p, u32x4_shuffle::<0, 1, 2, 7>(med, center_raw));
        }
    }
}

/// Strictly FMA-free `wasm32` `simd128` vector dot-product kernels (0-ULP
/// bit-exact with `scalar`).
pub(crate) mod vector_kernels {
    use core::arch::wasm32::{
        f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat, v128, v128_load,
    };

    use crate::scalar::dot_canon_nan;

    #[inline(always)]
    fn load_f32x8(chunk: &[f32; 8]) -> (v128, v128) {
        let ptr = chunk.as_ptr();
        // SAFETY: `chunk` references 8 contiguous valid `f32`s (32 bytes), so
        // `ptr` and `ptr.add(4)` each cover 16 in-bounds bytes; `v128_load`
        // permits arbitrary alignment.
        unsafe {
            (
                v128_load(ptr.cast::<v128>()),
                v128_load(ptr.add(4).cast::<v128>()),
            )
        }
    }

    #[inline(always)]
    fn load_f32x16(chunk: &[f32; 16]) -> (v128, v128, v128, v128) {
        let ptr = chunk.as_ptr();
        // SAFETY: `chunk` references 16 contiguous valid `f32`s (64 bytes), so
        // offsets 0, 4, 8, and 12 each cover 16 in-bounds bytes; `v128_load`
        // permits arbitrary alignment.
        unsafe {
            (
                v128_load(ptr.cast::<v128>()),
                v128_load(ptr.add(4).cast::<v128>()),
                v128_load(ptr.add(8).cast::<v128>()),
                v128_load(ptr.add(12).cast::<v128>()),
            )
        }
    }

    #[inline(always)]
    fn finish_dot_x8(s0: v128, s1: v128, a_tail: &[f32], b_tail: &[f32]) -> f32 {
        let s = f32x4_add(s0, s1);
        let mut sum = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
            + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
        for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
            sum += x * y;
        }
        dot_canon_nan(sum)
    }

    pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (a16, a_rem) = a[..n].as_chunks::<16>();
        let (b16, b_rem) = b[..n].as_chunks::<16>();

        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let mut acc2 = f32x4_splat(0.0);
        let mut acc3 = f32x4_splat(0.0);

        for (x, y) in a16.iter().zip(b16.iter()) {
            let (x0, x1, x2, x3) = load_f32x16(x);
            let (y0, y1, y2, y3) = load_f32x16(y);
            acc0 = f32x4_add(acc0, f32x4_mul(x0, y0));
            acc1 = f32x4_add(acc1, f32x4_mul(x1, y1));
            acc2 = f32x4_add(acc2, f32x4_mul(x2, y2));
            acc3 = f32x4_add(acc3, f32x4_mul(x3, y3));
        }

        let mut s0 = f32x4_add(acc0, acc2);
        let mut s1 = f32x4_add(acc1, acc3);
        let (a8, a_tail) = a_rem.as_chunks::<8>();
        let (b8, b_tail) = b_rem.as_chunks::<8>();
        if let (Some(x), Some(y)) = (a8.first(), b8.first()) {
            let (x0, x1) = load_f32x8(x);
            let (y0, y1) = load_f32x8(y);
            s0 = f32x4_add(s0, f32x4_mul(x0, y0));
            s1 = f32x4_add(s1, f32x4_mul(x1, y1));
        }
        finish_dot_x8(s0, s1, a_tail, b_tail)
    }

    pub(crate) fn cosine_dot_f32_batch(query: &[f32], matrix: &[f32], out: &mut [f32]) {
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
        let q8_first = q8.first().map(load_f32x8);
        let n16 = q16.len();

        let (out2, out_tail) = out[..rows].as_chunks_mut::<2>();
        let stride2 = dim * 2;
        for (gi, dst2) in out2.iter_mut().enumerate() {
            let base = gi * stride2;
            let (r0_16, r0_rem) = matrix[base..base + dim].as_chunks::<16>();
            let (r1_16, r1_rem) = matrix[base + dim..base + stride2].as_chunks::<16>();

            let mut a00 = f32x4_splat(0.0);
            let mut a01 = f32x4_splat(0.0);
            let mut a02 = f32x4_splat(0.0);
            let mut a03 = f32x4_splat(0.0);
            let mut a10 = f32x4_splat(0.0);
            let mut a11 = f32x4_splat(0.0);
            let mut a12 = f32x4_splat(0.0);
            let mut a13 = f32x4_splat(0.0);

            for i in 0..n16 {
                let (q0, q1, q2, q3) = load_f32x16(&q16[i]);
                let (x00, x01, x02, x03) = load_f32x16(&r0_16[i]);
                let (x10, x11, x12, x13) = load_f32x16(&r1_16[i]);
                a00 = f32x4_add(a00, f32x4_mul(q0, x00));
                a01 = f32x4_add(a01, f32x4_mul(q1, x01));
                a02 = f32x4_add(a02, f32x4_mul(q2, x02));
                a03 = f32x4_add(a03, f32x4_mul(q3, x03));
                a10 = f32x4_add(a10, f32x4_mul(q0, x10));
                a11 = f32x4_add(a11, f32x4_mul(q1, x11));
                a12 = f32x4_add(a12, f32x4_mul(q2, x12));
                a13 = f32x4_add(a13, f32x4_mul(q3, x13));
            }

            let mut s00 = f32x4_add(a00, a02);
            let mut s01 = f32x4_add(a01, a03);
            let mut s10 = f32x4_add(a10, a12);
            let mut s11 = f32x4_add(a11, a13);

            let (r0_8, r0_t) = r0_rem.as_chunks::<8>();
            let (r1_8, r1_t) = r1_rem.as_chunks::<8>();
            if let (Some((qv0, qv1)), Some(y0), Some(y1)) = (q8_first, r0_8.first(), r1_8.first()) {
                let (y00, y01) = load_f32x8(y0);
                let (y10, y11) = load_f32x8(y1);
                s00 = f32x4_add(s00, f32x4_mul(qv0, y00));
                s01 = f32x4_add(s01, f32x4_mul(qv1, y01));
                s10 = f32x4_add(s10, f32x4_mul(qv0, y10));
                s11 = f32x4_add(s11, f32x4_mul(qv1, y11));
            }

            dst2[0] = finish_dot_x8(s00, s01, q_tail, r0_t);
            dst2[1] = finish_dot_x8(s10, s11, q_tail, r1_t);
        }

        if let Some(dst) = out_tail.first_mut() {
            let start = out2.len() * stride2;
            *dst = dot_f32(query, &matrix[start..start + dim]);
        }
    }
}
