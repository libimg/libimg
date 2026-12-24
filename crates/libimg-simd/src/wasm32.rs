//! `wasm32` WebAssembly `simd128` 128-bit SIMD kernels (compiled when `target_feature = "simd128"`).

use core::arch::wasm32::*;

use crate::scalar::{self, INV_255, is_symmetric_odd};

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
        for x in 0..n {
            // SAFETY: `x < n <= row.len()` for all rows and `n <= dst_row.len()`.
            unsafe {
                let mut acc =
                    f32x4_mul(v128_load(src_rows[mid].as_ptr().cast::<v128>().add(x)), cw);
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
