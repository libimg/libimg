//! Clean-room 8x8 inverse discrete cosine transform (ITU-T T.81 Annex A.3.3)
//! using the Loeffler, Ligtenberg, and Moschytz (1989) factorization: 24-bit
//! IEEE-754 `f32` for bounded blocks (`|coeff| <= 1_100`, with bit-identical
//! 2x2, 4x4, and 8x4 sparse fast paths and optional AVX2 dispatch for 4x4 and
//! full 8x8) and an exact 13-bit fixed-point `i64` overflow-free fallback for
//! large/adversarial coefficients.

const CONST_BITS: u32 = 13;
const PASS1_BITS: u32 = 2;
const PASS1_SHIFT: u32 = CONST_BITS - PASS1_BITS; // 11
const PASS2_SHIFT: u32 = CONST_BITS + PASS1_BITS + 3; // 18
const PASS1_ROUND: i32 = 1 << (PASS1_SHIFT - 1);
const PASS2_BIAS: i32 = (1 << (PASS2_SHIFT - 1)) + (128 << PASS2_SHIFT);

// Fixed-point constants round(v * 2^13) where c(k) = sqrt(2) * cos(k * pi / 16).
// Even rotation: c(6), -c(2) - c(6), c(2) - c(6).
const F_C6: i32 = 4_433;
const F_NC2_NC6: i32 = -15_137;
const F_C2_NC6: i32 = 6_270;
// Odd stage:
//   z1: c(7) - c(3), z2: -c(1) - c(3), z3: -c(5) - c(3), z4: c(5) - c(3), z5: c(3)
//   t0: -c(1) - c(7) + c(5) + c(3), t1: c(7) + c(1) - c(5) + c(3),
//   t2: -c(7) + c(1) + c(5) + c(3), t3: c(1) - c(7) - c(5) + c(3).
const F_Z1: i32 = -7_373;
const F_Z2: i32 = -20_995;
const F_Z3: i32 = -16_069;
const F_Z4: i32 = -3_196;
const F_Z5: i32 = 9_633;
const F_T0: i32 = 2_446;
const F_T1: i32 = 16_819;
const F_T2: i32 = 25_172;
const F_T3: i32 = 12_299;

// Exact nearest-`f32` LLM constants where c(k) = sqrt(2) * cos(k * pi / 16).
// Avoids 32-bit integer multiply emulation on baseline SSE2 while delivering
// tighter accuracy vs exact ITU-T T.81 A.3.3 than 13-bit fixed point.
const F32_C6: f32 = f32::from_bits(0x3f0a_8bd4); // 0.5411961
const F32_NC2_NC6: f32 = f32::from_bits(0xbfec_835e); // -1.8477591
const F32_C2_NC6: f32 = f32::from_bits(0x3f43_ef15); // 0.7653669
const F32_Z1: f32 = f32::from_bits(0xbf66_64d7); // -0.8999762
const F32_Z2: f32 = f32::from_bits(0xc024_06cf); // -2.5629154
const F32_Z3: f32 = f32::from_bits(0xbffb_14be); // -1.9615706
const F32_Z4: f32 = f32::from_bits(0xbec7_c5c2); // -0.3901806
const F32_Z5: f32 = f32::from_bits(0x3f96_8317); // 1.1758756
const F32_T0: f32 = f32::from_bits(0x3e98_e635); // 0.2986313
const F32_T1: f32 = f32::from_bits(0x4003_6651); // 2.0531199
const F32_T2: f32 = f32::from_bits(0x4044_a74c); // 3.0727110
const F32_T3: f32 = f32::from_bits(0x3fc0_2b4a); // 1.5013211

// Pass-2 constants pre-scaled by the exact power of two `1/8 = 0.125`.
const P2_C6: f32 = F32_C6 * 0.125;
const P2_NC2_NC6: f32 = F32_NC2_NC6 * 0.125;
const P2_C2_NC6: f32 = F32_C2_NC6 * 0.125;
const P2_Z1: f32 = F32_Z1 * 0.125;
const P2_Z2: f32 = F32_Z2 * 0.125;
const P2_Z3: f32 = F32_Z3 * 0.125;
const P2_Z4: f32 = F32_Z4 * 0.125;
const P2_Z5: f32 = F32_Z5 * 0.125;
const P2_T0: f32 = F32_T0 * 0.125;
const P2_T1: f32 = F32_T1 * 0.125;
const P2_T2: f32 = F32_T2 * 0.125;
const P2_T3: f32 = F32_T3 * 0.125;

/// Maximum per-coefficient magnitude routed to the fast bounded `f32` LLM path.
///
/// For `M = 1_100`, every intermediate stays far below `f32` precision loss
/// (`|pass1| <= 8_220`, `|pass2| <= 7_680`, so rounding error is `< 1e-3` LSB).
/// Blocks with any larger coefficient (e.g. large 16-bit `DQT` or adversarial
/// inputs) take the exact `i64` fallback to preserve exact cancellation.
pub(super) const I32_SAFE_MAX_ABS: u32 = 1_100;

/// IEEE-754 `f32` round-half-up + level-shift constant `256.0 + 128.5 = 384.5`
/// (`0x43c0_4000`). For `v` clamped to `[-128.0, 127.0]`, `v + ROUND_SHIFT_MAGIC`
/// lands in `[256.5, 511.5]` (uniform exponent `2^8`, 15 fractional bits), so
/// `(bits >> 15) as u8` computes `floor(v + 128.5)` to `2^-15` LSB accuracy and
/// matches `((dc + 4) >> 3) + 128` on every exact half-integer tie without
/// saturating float-to-int branches.
const ROUND_SHIFT_MAGIC: f32 = 384.5;

/// Compute the 8-bit level-shifted sample for a DC-only block, bit-identical to
/// running both 1D IDCT passes with all 63 AC coefficients equal to zero.
#[inline]
pub(super) fn dc_only_sample(dc: i32) -> u8 {
    if dc.unsigned_abs() <= I32_SAFE_MAX_ABS {
        return round_shift_u8((dc as f32) * 0.125);
    }
    let v = ((i64::from(dc) + 4) >> 3) + 128;
    v.clamp(0, 255) as u8
}

/// Fill an 8x8 destination region (`stride >= 8`) with a DC-only IDCT result.
#[inline]
pub(super) fn idct_8x8_dc_only(dc: i32, out: &mut [u8], stride: usize) {
    let row = [dc_only_sample(dc); 8];
    #[cfg(not(target_arch = "wasm32"))]
    {
        if (8..=(1 << 28)).contains(&stride)
            && let Some(dst) = out.get_mut(..7 * stride + 8)
        {
            let mut rem = dst;
            for _ in 0..7 {
                let (cur, next) = rem.split_at_mut(stride);
                cur[..8].copy_from_slice(&row);
                rem = next;
            }
            rem[..8].copy_from_slice(&row);
            return;
        }
    }
    for r in 0..8 {
        let start = r * stride;
        out[start..start + 8].copy_from_slice(&row);
    }
}

/// Dequantize a natural-order `i16` coefficient block with a natural-order `u16`
/// quantization table and write the 8x8 level-shifted `u8` samples into `out`.
///
/// Uses the same row-first, column-second pass order as [`idct_8x8_t_bounded`]
/// and [`idct_8x8_t_checked`] so progressive and sequential outputs are identical.
#[inline]
pub(super) fn idct_8x8_dequant(
    coeffs: &[i16; 64],
    qt: &[u16; 64],
    out: &mut [u8],
    stride: usize,
    simd_enabled: bool,
) {
    let mut ac_or = 0u16;
    for &c in &coeffs[1..] {
        ac_or |= c as u16;
    }
    let dc = i32::from(coeffs[0]) * i32::from(qt[0]);
    if ac_or == 0 {
        idct_8x8_dc_only(dc, out, stride);
        return;
    }

    let mut block_t = [[0i32; 8]; 8];
    let mut or_abs = 0u32;
    let mut hi_or = 0u32;
    for (c, col) in block_t.iter_mut().enumerate() {
        for (r, cell) in col.iter_mut().enumerate() {
            let idx = r * 8 + c;
            // |i16::MIN| * u16::MAX = 2_147_450_880 <= i32::MAX; cannot overflow i32.
            let v = i32::from(coeffs[idx]) * i32::from(qt[idx]);
            *cell = v;
            let a = (v ^ (v >> 31)) as u32;
            or_abs |= a;
            if c >= 4 || r >= 4 {
                hi_or |= v as u32;
            }
        }
    }
    if or_abs < 1_024 {
        let idx_or = if hi_or == 0 { 0b011_011 } else { 0x3F };
        idct_8x8_t_bounded(&block_t, idx_or, out, stride, simd_enabled);
    } else {
        idct_8x8_t_checked(&block_t, out, stride, simd_enabled);
    }
}

/// Checked entry point for a transposed (`block_t[col][row]`) dequantized block
/// that may contain coefficients outside `[-1024, 1023]`.
#[cold]
pub(super) fn idct_8x8_t_checked(
    block_t: &[[i32; 8]; 8],
    out: &mut [u8],
    stride: usize,
    simd_enabled: bool,
) {
    let mut max_abs = 0u32;
    for row in block_t {
        for &v in row {
            let a = v.unsigned_abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    if max_abs <= I32_SAFE_MAX_ABS {
        idct_8x8_t_bounded(block_t, 0x3F, out, stride, simd_enabled);
    } else {
        idct_8x8_t_i64(block_t, out, stride);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn round_shift_u8(v: f32) -> u8 {
    // Clamping `v + 384.5` below at `256.0` (`0x4380_0000`) maps `v < -128.0`
    // (and `NaN`) to `0`, `v in [-128.0, 127.0]` to `0..=255`, and `v > 127.0`
    // (including `+inf`) to `255..=30_720` (inside `i16`), so baseline SSE2
    // lowers 16 lanes to `addps` + `maxps` + `paddd` + `psrad` + `packssdw` + `packuswb`.
    let s = v + ROUND_SHIFT_MAGIC;
    let s = if s > 256.0 { s } else { 256.0 };
    let q = (s.to_bits().wrapping_sub(0x4380_0000) as i32) >> 15;
    q.clamp(0, 255) as u8
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn pack_rows_64(rows: &[[f32; 8]; 8]) -> [u8; 64] {
    let flat = rows.as_flattened();
    let mut o = [0u8; 64];
    for i in 0..16 {
        o[i] = round_shift_u8(flat[i]);
    }
    for i in 0..16 {
        o[16 + i] = round_shift_u8(flat[16 + i]);
    }
    for i in 0..16 {
        o[32 + i] = round_shift_u8(flat[32 + i]);
    }
    for i in 0..16 {
        o[48 + i] = round_shift_u8(flat[48 + i]);
    }
    o
}

// Keep the 1D passes and 4x4 tile transpose out-of-line so LLVM auto-vectorizes
// each `0..4` loop into contiguous packed SSE2/NEON/SIMD128 ops (`unpcklps` /
// `movlhps` / `movhlps` for transpose) without cross-pass SLP shuffle blow-up.
#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn idct_1d_p1_half<const BASE: usize>(b: &[[i32; 8]; 8]) -> [[[f32; 4]; 4]; 2] {
    let mut o = [[0.0f32; 4]; 8];
    let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut o;
    for i in 0..4 {
        let x0 = b[0][BASE + i] as f32;
        let x1 = b[1][BASE + i] as f32;
        let x2 = b[2][BASE + i] as f32;
        let x3 = b[3][BASE + i] as f32;
        let x4 = b[4][BASE + i] as f32;
        let x5 = b[5][BASE + i] as f32;
        let x6 = b[6][BASE + i] as f32;
        let x7 = b[7][BASE + i] as f32;

        let ze = (x2 + x6) * F32_C6;
        let t2 = ze + x6 * F32_NC2_NC6;
        let t3 = ze + x2 * F32_C2_NC6;
        let t0 = x0 + x4;
        let t1 = x0 - x4;
        let e0 = t0 + t3;
        let e3 = t0 - t3;
        let e1 = t1 + t2;
        let e2 = t1 - t2;

        let z1s = x7 + x1;
        let z2s = x5 + x3;
        let z3s = x7 + x3;
        let z4s = x5 + x1;
        let z5 = (z3s + z4s) * F32_Z5;
        let z1 = z1s * F32_Z1;
        let z2 = z2s * F32_Z2;
        let z3 = z3s * F32_Z3 + z5;
        let z4 = z4s * F32_Z4 + z5;
        let d0 = x7 * F32_T0 + (z1 + z3);
        let d1 = x5 * F32_T1 + (z2 + z4);
        let d2 = x3 * F32_T2 + (z2 + z3);
        let d3 = x1 * F32_T3 + (z1 + z4);

        o0[i] = e0 + d3;
        o1[i] = e1 + d2;
        o2[i] = e2 + d1;
        o3[i] = e3 + d0;
        o4[i] = e3 - d0;
        o5[i] = e2 - d1;
        o6[i] = e1 - d2;
        o7[i] = e0 - d3;
    }
    [[o[0], o[1], o[2], o[3]], [o[4], o[5], o[6], o[7]]]
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_1d_p1_half_tr<const BASE: usize>(
    b: &[[i32; 8]; 8],
    tl: &mut [[f32; 4]; 4],
    tr: &mut [[f32; 4]; 4],
) {
    let mut o = [[0.0f32; 4]; 8];
    for i in 0..4 {
        let x0 = b[0][BASE + i] as f32;
        let x1 = b[1][BASE + i] as f32;
        let x2 = b[2][BASE + i] as f32;
        let x3 = b[3][BASE + i] as f32;
        let x4 = b[4][BASE + i] as f32;
        let x5 = b[5][BASE + i] as f32;
        let x6 = b[6][BASE + i] as f32;
        let x7 = b[7][BASE + i] as f32;

        let ze = (x2 + x6) * F32_C6;
        let t2 = ze + x6 * F32_NC2_NC6;
        let t3 = ze + x2 * F32_C2_NC6;
        let t0 = x0 + x4;
        let t1 = x0 - x4;
        let e0 = t0 + t3;
        let e3 = t0 - t3;
        let e1 = t1 + t2;
        let e2 = t1 - t2;

        let z1s = x7 + x1;
        let z2s = x5 + x3;
        let z3s = x7 + x3;
        let z4s = x5 + x1;
        let z5 = (z3s + z4s) * F32_Z5;
        let z1 = z1s * F32_Z1;
        let z2 = z2s * F32_Z2;
        let z3 = z3s * F32_Z3 + z5;
        let z4 = z4s * F32_Z4 + z5;
        let d0 = x7 * F32_T0 + (z1 + z3);
        let d1 = x5 * F32_T1 + (z2 + z4);
        let d2 = x3 * F32_T2 + (z2 + z3);
        let d3 = x1 * F32_T3 + (z1 + z4);

        o[0][i] = e0 + d3;
        o[1][i] = e1 + d2;
        o[2][i] = e2 + d1;
        o[3][i] = e3 + d0;
        o[4][i] = e3 - d0;
        o[5][i] = e2 - d1;
        o[6][i] = e1 - d2;
        o[7][i] = e0 - d3;
    }
    let op = core::hint::black_box(&o);
    for (p, dst) in [(&op[0..4], tl), (&op[4..8], tr)] {
        for i in 0..4 {
            dst[i] = [p[0][i], p[1][i], p[2][i], p[3][i]];
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_1d_p1_low4_tr<const BASE: usize>(
    b: &[[i32; 8]; 8],
    tl: &mut [[f32; 4]; 4],
    tr: &mut [[f32; 4]; 4],
) {
    let mut o = [[0.0f32; 4]; 8];
    for i in 0..4 {
        let x0 = b[0][BASE + i] as f32;
        let x1 = b[1][BASE + i] as f32;
        let x2 = b[2][BASE + i] as f32;
        let x3 = b[3][BASE + i] as f32;

        let t2 = x2 * F32_C6;
        let t3 = t2 + x2 * F32_C2_NC6;
        let e0 = x0 + t3;
        let e3 = x0 - t3;
        let e1 = x0 + t2;
        let e2 = x0 - t2;

        let z5 = (x3 + x1) * F32_Z5;
        let z1 = x1 * F32_Z1;
        let z2 = x3 * F32_Z2;
        let z3 = x3 * F32_Z3 + z5;
        let z4 = x1 * F32_Z4 + z5;
        let d0 = z1 + z3;
        let d1 = z2 + z4;
        let d2 = x3 * F32_T2 + (z2 + z3);
        let d3 = x1 * F32_T3 + (z1 + z4);

        o[0][i] = e0 + d3;
        o[1][i] = e1 + d2;
        o[2][i] = e2 + d1;
        o[3][i] = e3 + d0;
        o[4][i] = e3 - d0;
        o[5][i] = e2 - d1;
        o[6][i] = e1 - d2;
        o[7][i] = e0 - d3;
    }
    let op = core::hint::black_box(&o);
    for (p, dst) in [(&op[0..4], tl), (&op[4..8], tr)] {
        for i in 0..4 {
            dst[i] = [p[0][i], p[1][i], p[2][i], p[3][i]];
        }
    }
}

#[inline(never)]
fn idct_1d_p2_8(
    tl: &[[f32; 4]; 4],
    tr: &[[f32; 4]; 4],
    bl: &[[f32; 4]; 4],
    br: &[[f32; 4]; 4],
) -> [u8; 64] {
    let mut rows = [[0.0f32; 8]; 8];
    let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut rows;
    for (half, (top, bot)) in [(tl, bl), (tr, br)].into_iter().enumerate() {
        let off = half * 4;
        for i in 0..4 {
            let x0 = top[0][i];
            let x1 = top[1][i];
            let x2 = top[2][i];
            let x3 = top[3][i];
            let x4 = bot[0][i];
            let x5 = bot[1][i];
            let x6 = bot[2][i];
            let x7 = bot[3][i];

            let ze = (x2 + x6) * P2_C6;
            let t2 = ze + x6 * P2_NC2_NC6;
            let t3 = ze + x2 * P2_C2_NC6;
            let t0 = (x0 + x4) * 0.125;
            let t1 = (x0 - x4) * 0.125;
            let e0 = t0 + t3;
            let e3 = t0 - t3;
            let e1 = t1 + t2;
            let e2 = t1 - t2;

            let z1s = x7 + x1;
            let z2s = x5 + x3;
            let z3s = x7 + x3;
            let z4s = x5 + x1;
            let z5 = (z3s + z4s) * P2_Z5;
            let z1 = z1s * P2_Z1;
            let z2 = z2s * P2_Z2;
            let z3 = z3s * P2_Z3 + z5;
            let z4 = z4s * P2_Z4 + z5;
            let d0 = x7 * P2_T0 + (z1 + z3);
            let d1 = x5 * P2_T1 + (z2 + z4);
            let d2 = x3 * P2_T2 + (z2 + z3);
            let d3 = x1 * P2_T3 + (z1 + z4);

            o0[off + i] = e0 + d3;
            o1[off + i] = e1 + d2;
            o2[off + i] = e2 + d1;
            o3[off + i] = e3 + d0;
            o4[off + i] = e3 - d0;
            o5[off + i] = e2 - d1;
            o6[off + i] = e1 - d2;
            o7[off + i] = e0 - d3;
        }
    }
    pack_rows_64(&rows)
}

#[inline(never)]
#[cfg(not(target_arch = "wasm32"))]
fn idct_1d_p2_low4(tl: &[[f32; 4]; 4], tr: &[[f32; 4]; 4]) -> [u8; 64] {
    let mut rows = [[0.0f32; 8]; 8];
    let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut rows;
    for (half, top) in [tl, tr].into_iter().enumerate() {
        let off = half * 4;
        for i in 0..4 {
            let x0 = top[0][i];
            let x1 = top[1][i];
            let x2 = top[2][i];
            let x3 = top[3][i];

            let t2 = x2 * P2_C6;
            let t3 = t2 + x2 * P2_C2_NC6;
            let t0 = x0 * 0.125;
            let e0 = t0 + t3;
            let e3 = t0 - t3;
            let e1 = t0 + t2;
            let e2 = t0 - t2;

            let z5 = (x3 + x1) * P2_Z5;
            let z1 = x1 * P2_Z1;
            let z2 = x3 * P2_Z2;
            let z3 = x3 * P2_Z3 + z5;
            let z4 = x1 * P2_Z4 + z5;
            let d0 = z1 + z3;
            let d1 = z2 + z4;
            let d2 = x3 * P2_T2 + (z2 + z3);
            let d3 = x1 * P2_T3 + (z1 + z4);

            o0[off + i] = e0 + d3;
            o1[off + i] = e1 + d2;
            o2[off + i] = e2 + d1;
            o3[off + i] = e3 + d0;
            o4[off + i] = e3 - d0;
            o5[off + i] = e2 - d1;
            o6[off + i] = e1 - d2;
            o7[off + i] = e0 - d3;
        }
    }
    pack_rows_64(&rows)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn idct_1d_p2_rows2(t: &[[f32; 8]; 2]) -> [u8; 64] {
    let mut rows = [[0.0f32; 8]; 8];
    let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut rows;
    for i in 0..8 {
        let t0 = t[0][i] * 0.125;
        let x1 = t[1][i];
        let z5 = x1 * P2_Z5;
        let z1 = x1 * P2_Z1;
        let z4 = x1 * P2_Z4 + z5;
        let d0 = z1 + z5;
        let d3 = x1 * P2_T3 + (z1 + z4);
        o0[i] = t0 + d3;
        o1[i] = t0 + z5;
        o2[i] = t0 + z4;
        o3[i] = t0 + d0;
        o4[i] = t0 - d0;
        o5[i] = t0 - z4;
        o6[i] = t0 - z5;
        o7[i] = t0 - d3;
    }
    pack_rows_64(&rows)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_8x8_low2(b: &[[i32; 8]; 8]) -> [u8; 64] {
    // Exact IEEE-754 operation order matching `idct_1d_p1_low4` + `idct_1d_p2_low4`
    // when only `b[0..2][0..2]` may be non-zero.
    let mut t = [[0.0f32; 8]; 2];
    for r in 0..2 {
        let x0 = b[0][r] as f32;
        let x1 = b[1][r] as f32;
        let z5 = x1 * F32_Z5;
        let z1 = x1 * F32_Z1;
        let z4 = x1 * F32_Z4 + z5;
        let d0 = z1 + z5;
        let d3 = x1 * F32_T3 + (z1 + z4);
        t[r] = [
            x0 + d3,
            x0 + z5,
            x0 + z4,
            x0 + d0,
            x0 - d0,
            x0 - z4,
            x0 - z5,
            x0 - d3,
        ];
    }
    idct_1d_p2_rows2(&t)
}

/// Transpose a contiguous 4x4 `f32` tile via `u64` pair packing so LLVM lowers
/// it to `unpcklps`/`movlhps`/`movhlps` instead of 32 scalar moves.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_8x8_rows2_low4(b: &[[i32; 8]; 8]) -> [u8; 64] {
    let mut t = [[0.0f32; 8]; 2];
    for r in 0..2 {
        let x0 = b[0][r] as f32;
        let x1 = b[1][r] as f32;
        let x2 = b[2][r] as f32;
        let x3 = b[3][r] as f32;
        let t2 = x2 * F32_C6;
        let t3 = t2 + x2 * F32_C2_NC6;
        let e0 = x0 + t3;
        let e3 = x0 - t3;
        let e1 = x0 + t2;
        let e2 = x0 - t2;
        let z5 = (x3 + x1) * F32_Z5;
        let z1 = x1 * F32_Z1;
        let z2 = x3 * F32_Z2;
        let z3 = x3 * F32_Z3 + z5;
        let z4 = x1 * F32_Z4 + z5;
        let d0 = z1 + z3;
        let d1 = z2 + z4;
        let d2 = x3 * F32_T2 + (z2 + z3);
        let d3 = x1 * F32_T3 + (z1 + z4);
        t[r] = [
            e0 + d3,
            e1 + d2,
            e2 + d1,
            e3 + d0,
            e3 - d0,
            e2 - d1,
            e1 - d2,
            e0 - d3,
        ];
    }
    idct_1d_p2_rows2(&t)
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn transpose_4x4_tile(p: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut tmp = [0u64; 8];
    for i in 0..4 {
        tmp[i * 2] = u64::from(p[0][i].to_bits()) | (u64::from(p[1][i].to_bits()) << 32);
        tmp[i * 2 + 1] = u64::from(p[2][i].to_bits()) | (u64::from(p[3][i].to_bits()) << 32);
    }
    let mut o = [[0.0f32; 4]; 4];
    for i in 0..4 {
        let a = tmp[i * 2];
        let b = tmp[i * 2 + 1];
        o[i] = [
            f32::from_bits(a as u32),
            f32::from_bits((a >> 32) as u32),
            f32::from_bits(b as u32),
            f32::from_bits((b >> 32) as u32),
        ];
    }
    o
}

/// Fast 2D LLM IDCT on a transposed (`block_t[col][row]`) dequantized block.
/// Caller guarantees every `|block_t[c][r]| <= I32_SAFE_MAX_ABS` and that `idx_or`
/// is a superset of the bitwise OR of `(col << 3) | row` over all non-zero entries.
///
/// All sparse paths (`low2`, `low4`, `rows4`) preserve exact IEEE-754 operation
/// ordering against the full path (and against the optional AVX2 kernel in
/// `libimg-simd`), so sequential, progressive, scalar, and SIMD outputs are
/// bit-identical.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline)]
pub(super) fn idct_8x8_t_bounded(
    block_t: &[[i32; 8]; 8],
    idx_or: u8,
    out: &mut [u8],
    stride: usize,
    simd_enabled: bool,
) {
    #[cfg(feature = "simd")]
    if simd_enabled {
        if (idx_or & 0b100_100) == 0 {
            libimg_simd::jpeg_idct_8x8_t_low4(block_t, out, stride);
        } else {
            libimg_simd::jpeg_idct_8x8_t(block_t, out, stride);
        }
        return;
    }
    let _ = simd_enabled;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut tiles = [[[0.0f32; 4]; 4]; 4];
        idct_8x8_t_bounded_scalar(block_t, idx_or, out, stride, &mut tiles);
    }
    #[cfg(target_arch = "wasm32")]
    {
        idct_8x8_t_bounded_scalar(block_t, idx_or, out, stride);
    }
}

/// Fused 4×4-sparse 2D LLM IDCT (no intermediate transpose buffer or `sret`
/// copy), preserving exact IEEE-754 operation ordering against the full path.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_8x8_low4_fused(b: &[[i32; 8]; 8]) -> [u8; 64] {
    let mut o = [[0.0f32; 4]; 8];
    for i in 0..4 {
        let x0 = b[0][i] as f32;
        let x1 = b[1][i] as f32;
        let x2 = b[2][i] as f32;
        let x3 = b[3][i] as f32;
        let t2 = x2 * F32_C6;
        let t3 = t2 + x2 * F32_C2_NC6;
        let e0 = x0 + t3;
        let e3 = x0 - t3;
        let e1 = x0 + t2;
        let e2 = x0 - t2;
        let z5 = (x3 + x1) * F32_Z5;
        let z1 = x1 * F32_Z1;
        let z2 = x3 * F32_Z2;
        let z3 = x3 * F32_Z3 + z5;
        let z4 = x1 * F32_Z4 + z5;
        let d0 = z1 + z3;
        let d1 = z2 + z4;
        let d2 = x3 * F32_T2 + (z2 + z3);
        let d3 = x1 * F32_T3 + (z1 + z4);
        o[0][i] = e0 + d3;
        o[1][i] = e1 + d2;
        o[2][i] = e2 + d1;
        o[3][i] = e3 + d0;
        o[4][i] = e3 - d0;
        o[5][i] = e2 - d1;
        o[6][i] = e1 - d2;
        o[7][i] = e0 - d3;
    }
    let mut rows = [[0.0f32; 8]; 8];
    let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut rows;
    for half in 0..2 {
        let off = half * 4;
        for i in 0..4 {
            let x0 = o[off + i][0];
            let x1 = o[off + i][1];
            let x2 = o[off + i][2];
            let x3 = o[off + i][3];
            let t2 = x2 * P2_C6;
            let t3 = t2 + x2 * P2_C2_NC6;
            let t0 = x0 * 0.125;
            let e0 = t0 + t3;
            let e3 = t0 - t3;
            let e1 = t0 + t2;
            let e2 = t0 - t2;
            let z5 = (x3 + x1) * P2_Z5;
            let z1 = x1 * P2_Z1;
            let z2 = x3 * P2_Z2;
            let z3 = x3 * P2_Z3 + z5;
            let z4 = x1 * P2_Z4 + z5;
            let d0 = z1 + z3;
            let d1 = z2 + z4;
            let d2 = x3 * P2_T2 + (z2 + z3);
            let d3 = x1 * P2_T3 + (z1 + z4);
            o0[off + i] = e0 + d3;
            o1[off + i] = e1 + d2;
            o2[off + i] = e2 + d1;
            o3[off + i] = e3 + d0;
            o4[off + i] = e3 - d0;
            o5[off + i] = e2 - d1;
            o6[off + i] = e1 - d2;
            o7[off + i] = e0 - d3;
        }
    }
    pack_rows_64(&rows)
}

/// 4-row Pass-1 LLM IDCT for cols `0..=4` (`x5 = x6 = x7 = 0`, zero extra
/// multiplies over `low4`), transposed into `tl`/`tr`.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_1d_p1_low5_tr(b: &[[i32; 8]; 8], tl: &mut [[f32; 4]; 4], tr: &mut [[f32; 4]; 4]) {
    let mut o = [[0.0f32; 4]; 8];
    for i in 0..4 {
        let x0 = b[0][i] as f32;
        let x1 = b[1][i] as f32;
        let x2 = b[2][i] as f32;
        let x3 = b[3][i] as f32;
        let x4 = b[4][i] as f32;
        let t2 = x2 * F32_C6;
        let t3 = t2 + x2 * F32_C2_NC6;
        let t0 = x0 + x4;
        let t1 = x0 - x4;
        let e0 = t0 + t3;
        let e3 = t0 - t3;
        let e1 = t1 + t2;
        let e2 = t1 - t2;
        let z5 = (x3 + x1) * F32_Z5;
        let z1 = x1 * F32_Z1;
        let z2 = x3 * F32_Z2;
        let z3 = x3 * F32_Z3 + z5;
        let z4 = x1 * F32_Z4 + z5;
        let d0 = z1 + z3;
        let d1 = z2 + z4;
        let d2 = x3 * F32_T2 + (z2 + z3);
        let d3 = x1 * F32_T3 + (z1 + z4);
        o[0][i] = e0 + d3;
        o[1][i] = e1 + d2;
        o[2][i] = e2 + d1;
        o[3][i] = e3 + d0;
        o[4][i] = e3 - d0;
        o[5][i] = e2 - d1;
        o[6][i] = e1 - d2;
        o[7][i] = e0 - d3;
    }
    let op = core::hint::black_box(&o);
    for (p, dst) in [(&op[0..4], tl), (&op[4..8], tr)] {
        for i in 0..4 {
            dst[i] = [p[0][i], p[1][i], p[2][i], p[3][i]];
        }
    }
}

/// Single-row Pass-1 LLM IDCT for cols `0..4` (`x4..x7 = 0`), exact IEEE-754 order.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn p1_row_low4(b: &[[i32; 8]; 8], r: usize) -> [f32; 8] {
    let x0 = b[0][r] as f32;
    let x1 = b[1][r] as f32;
    let x2 = b[2][r] as f32;
    let x3 = b[3][r] as f32;
    let t2 = x2 * F32_C6;
    let t3 = t2 + x2 * F32_C2_NC6;
    let e0 = x0 + t3;
    let e3 = x0 - t3;
    let e1 = x0 + t2;
    let e2 = x0 - t2;
    let z5 = (x3 + x1) * F32_Z5;
    let z1 = x1 * F32_Z1;
    let z2 = x3 * F32_Z2;
    let z3 = x3 * F32_Z3 + z5;
    let z4 = x1 * F32_Z4 + z5;
    let d0 = z1 + z3;
    let d1 = z2 + z4;
    let d2 = x3 * F32_T2 + (z2 + z3);
    let d3 = x1 * F32_T3 + (z1 + z4);
    [
        e0 + d3,
        e1 + d2,
        e2 + d1,
        e3 + d0,
        e3 - d0,
        e2 - d1,
        e1 - d2,
        e0 - d3,
    ]
}

/// Pass-2 LLM IDCT for rows `0..=4` (`x5 = x6 = x7 = 0`), computing row 4
/// directly from `b[0..4][4]` with no bottom-half `4×4` transpose.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_1d_p2_5(tl: &[[f32; 4]; 4], tr: &[[f32; 4]; 4], b: &[[i32; 8]; 8]) -> [u8; 64] {
    let r4 = p1_row_low4(b, 4);
    let mut rows = [[0.0f32; 8]; 8];
    let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut rows;
    for (half, top) in [tl, tr].into_iter().enumerate() {
        let off = half * 4;
        for i in 0..4 {
            let x0 = top[0][i];
            let x1 = top[1][i];
            let x2 = top[2][i];
            let x3 = top[3][i];
            let x4 = r4[off + i];
            let t2 = x2 * P2_C6;
            let t3 = t2 + x2 * P2_C2_NC6;
            let t0 = (x0 + x4) * 0.125;
            let t1 = (x0 - x4) * 0.125;
            let e0 = t0 + t3;
            let e3 = t0 - t3;
            let e1 = t1 + t2;
            let e2 = t1 - t2;
            let z5 = (x3 + x1) * P2_Z5;
            let z1 = x1 * P2_Z1;
            let z2 = x3 * P2_Z2;
            let z3 = x3 * P2_Z3 + z5;
            let z4 = x1 * P2_Z4 + z5;
            let d0 = z1 + z3;
            let d1 = z2 + z4;
            let d2 = x3 * P2_T2 + (z2 + z3);
            let d3 = x1 * P2_T3 + (z1 + z4);
            o0[off + i] = e0 + d3;
            o1[off + i] = e1 + d2;
            o2[off + i] = e2 + d1;
            o3[off + i] = e3 + d0;
            o4[off + i] = e3 - d0;
            o5[off + i] = e2 - d1;
            o6[off + i] = e1 - d2;
            o7[off + i] = e0 - d3;
        }
    }
    pack_rows_64(&rows)
}

/// Fused Pass-1 + Pass-2 LLM IDCT for `r <= 4 && c <= 4` with `(r >= 4 && c >= 4)`
/// all zero, keeping the `4×4` transpose in registers without a `tl`/`tr` bounce.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_8x8_low5_fused(b: &[[i32; 8]; 8]) -> [u8; 64] {
    let mut o = [[0.0f32; 4]; 8];
    for i in 0..4 {
        let x0 = b[0][i] as f32;
        let x1 = b[1][i] as f32;
        let x2 = b[2][i] as f32;
        let x3 = b[3][i] as f32;
        let x4 = b[4][i] as f32;
        let t2 = x2 * F32_C6;
        let t3 = t2 + x2 * F32_C2_NC6;
        let t0 = x0 + x4;
        let t1 = x0 - x4;
        let e0 = t0 + t3;
        let e3 = t0 - t3;
        let e1 = t1 + t2;
        let e2 = t1 - t2;
        let z5 = (x3 + x1) * F32_Z5;
        let z1 = x1 * F32_Z1;
        let z2 = x3 * F32_Z2;
        let z3 = x3 * F32_Z3 + z5;
        let z4 = x1 * F32_Z4 + z5;
        let d0 = z1 + z3;
        let d1 = z2 + z4;
        let d2 = x3 * F32_T2 + (z2 + z3);
        let d3 = x1 * F32_T3 + (z1 + z4);
        o[0][i] = e0 + d3;
        o[1][i] = e1 + d2;
        o[2][i] = e2 + d1;
        o[3][i] = e3 + d0;
        o[4][i] = e3 - d0;
        o[5][i] = e2 - d1;
        o[6][i] = e1 - d2;
        o[7][i] = e0 - d3;
    }
    let r4 = p1_row_low4(b, 4);
    let mut rows = [[0.0f32; 8]; 8];
    let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut rows;
    for half in 0..2 {
        let off = half * 4;
        for i in 0..4 {
            let x0 = o[off + i][0];
            let x1 = o[off + i][1];
            let x2 = o[off + i][2];
            let x3 = o[off + i][3];
            let x4 = r4[off + i];
            let t2 = x2 * P2_C6;
            let t3 = t2 + x2 * P2_C2_NC6;
            let t0 = (x0 + x4) * 0.125;
            let t1 = (x0 - x4) * 0.125;
            let e0 = t0 + t3;
            let e3 = t0 - t3;
            let e1 = t1 + t2;
            let e2 = t1 - t2;
            let z5 = (x3 + x1) * P2_Z5;
            let z1 = x1 * P2_Z1;
            let z2 = x3 * P2_Z2;
            let z3 = x3 * P2_Z3 + z5;
            let z4 = x1 * P2_Z4 + z5;
            let d0 = z1 + z3;
            let d1 = z2 + z4;
            let d2 = x3 * P2_T2 + (z2 + z3);
            let d3 = x1 * P2_T3 + (z1 + z4);
            o0[off + i] = e0 + d3;
            o1[off + i] = e1 + d2;
            o2[off + i] = e2 + d1;
            o3[off + i] = e3 + d0;
            o4[off + i] = e3 - d0;
            o5[off + i] = e2 - d1;
            o6[off + i] = e1 - d2;
            o7[off + i] = e0 - d3;
        }
    }
    pack_rows_64(&rows)
}

/// Pass-2 LLM IDCT for rows `0..=5` (`x6 = x7 = 0`), computing rows 4 and 5
/// directly from `b[0..4][4..6]` with no bottom-half `4×4` transpose.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_1d_p2_6(tl: &[[f32; 4]; 4], tr: &[[f32; 4]; 4], b: &[[i32; 8]; 8]) -> [u8; 64] {
    let r4 = p1_row_low4(b, 4);
    let r5 = p1_row_low4(b, 5);
    let mut rows = [[0.0f32; 8]; 8];
    let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut rows;
    for (half, top) in [tl, tr].into_iter().enumerate() {
        let off = half * 4;
        for i in 0..4 {
            let x0 = top[0][i];
            let x1 = top[1][i];
            let x2 = top[2][i];
            let x3 = top[3][i];
            let x4 = r4[off + i];
            let x5 = r5[off + i];
            let t2 = x2 * P2_C6;
            let t3 = t2 + x2 * P2_C2_NC6;
            let t0 = (x0 + x4) * 0.125;
            let t1 = (x0 - x4) * 0.125;
            let e0 = t0 + t3;
            let e3 = t0 - t3;
            let e1 = t1 + t2;
            let e2 = t1 - t2;
            let z2s = x5 + x3;
            let z4s = x5 + x1;
            let z5 = (x3 + z4s) * P2_Z5;
            let z1 = x1 * P2_Z1;
            let z2 = z2s * P2_Z2;
            let z3 = x3 * P2_Z3 + z5;
            let z4 = z4s * P2_Z4 + z5;
            let d0 = z1 + z3;
            let d1 = x5 * P2_T1 + (z2 + z4);
            let d2 = x3 * P2_T2 + (z2 + z3);
            let d3 = x1 * P2_T3 + (z1 + z4);
            o0[off + i] = e0 + d3;
            o1[off + i] = e1 + d2;
            o2[off + i] = e2 + d1;
            o3[off + i] = e3 + d0;
            o4[off + i] = e3 - d0;
            o5[off + i] = e2 - d1;
            o6[off + i] = e1 - d2;
            o7[off + i] = e0 - d3;
        }
    }
    pack_rows_64(&rows)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn store_8x8(packed: &[u8; 64], out: &mut [u8], stride: usize) {
    if (8..=(1 << 28)).contains(&stride) {
        let dst = &mut out[..7 * stride + 8];
        let mut rem = dst;
        for r in 0..7 {
            let (cur, next) = rem.split_at_mut(stride);
            cur[..8].copy_from_slice(&packed[r * 8..r * 8 + 8]);
            rem = next;
        }
        rem[..8].copy_from_slice(&packed[56..64]);
    } else {
        for r in 0..8 {
            let start = r * stride;
            out[start..start + 8].copy_from_slice(&packed[r * 8..r * 8 + 8]);
        }
    }
}

/// Scalar 2D LLM IDCT reusing caller-owned `tiles` scratch for 8-row/8-col
/// passes, fused single-call `idct_8x8_low4_fused` for 4×4 blocks, and clearing
/// only touched AC entries in the same dispatch.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
pub(super) fn idct_8x8_t_bounded_clear(
    block_t: &mut [[i32; 8]; 8],
    idx_or: u8,
    out: &mut [u8],
    stride: usize,
    tiles: &mut [[[f32; 4]; 4]; 4],
) {
    let packed = if (idx_or & 0b100_100) == 0 {
        if (idx_or & 0b000_010) != 0 {
            let p = idct_8x8_low4_fused(block_t);
            for col in &mut block_t[..4] {
                col[..4].fill(0);
            }
            p
        } else if (idx_or & 0b010_000) == 0 {
            let p = idct_8x8_low2(block_t);
            block_t[0][1] = 0;
            block_t[1][0] = 0;
            block_t[1][1] = 0;
            p
        } else {
            let p = idct_8x8_rows2_low4(block_t);
            for col in &mut block_t[..4] {
                col[..2].fill(0);
            }
            p
        }
    } else if (idx_or & 0xC9) == 0x80 {
        // Tagged `r <= 4 && c <= 4` and `(r >= 4 && c >= 4)` all zero.
        let p = idct_8x8_low5_fused(block_t);
        for col in &mut block_t[..4] {
            col[..5].fill(0);
        }
        block_t[4][..4].fill(0);
        p
    } else if (idx_or & 0xC0) == 0x80 {
        // Tagged `r <= 5 && c <= 5` and `(r >= 4 && c >= 4)` all zero.
        let [tl, tr, _, _] = tiles;
        if (idx_or & 0x08) == 0 {
            idct_1d_p1_low5_tr(block_t, tl, tr);
        } else {
            idct_1d_p1_half_tr::<0>(block_t, tl, tr);
        }
        let p = if (idx_or & 0x01) == 0 {
            idct_1d_p2_5(tl, tr, block_t)
        } else {
            idct_1d_p2_6(tl, tr, block_t)
        };
        for col in &mut block_t[..4] {
            col[..6].fill(0);
        }
        block_t[4][..4].fill(0);
        block_t[5][..4].fill(0);
        p
    } else if (idx_or & 0b000_100) == 0 {
        let [tl, tr, _, _] = tiles;
        idct_1d_p1_half_tr::<0>(block_t, tl, tr);
        for col in &mut block_t[..] {
            col[..4].fill(0);
        }
        idct_1d_p2_low4(tl, tr)
    } else if (idx_or & 0b100_000) == 0 {
        let [tl, tr, bl, br] = tiles;
        idct_1d_p1_low4_tr::<0>(block_t, tl, tr);
        idct_1d_p1_low4_tr::<4>(block_t, bl, br);
        block_t[..4].fill([0i32; 8]);
        idct_1d_p2_8(tl, tr, bl, br)
    } else {
        let [tl, tr, bl, br] = tiles;
        idct_1d_p1_half_tr::<0>(block_t, tl, tr);
        idct_1d_p1_half_tr::<4>(block_t, bl, br);
        *block_t = [[0i32; 8]; 8];
        idct_1d_p2_8(tl, tr, bl, br)
    };
    store_8x8(&packed, out, stride);
}

#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
#[cfg_attr(target_arch = "wasm32", inline(always))]
fn idct_8x8_t_bounded_scalar(
    block_t: &[[i32; 8]; 8],
    idx_or: u8,
    out: &mut [u8],
    stride: usize,
    #[cfg(not(target_arch = "wasm32"))] tiles: &mut [[[f32; 4]; 4]; 4],
) {
    #[cfg(not(target_arch = "wasm32"))]
    let packed = if (idx_or & 0b110_110) == 0 {
        idct_8x8_low2(block_t)
    } else if (idx_or & 0b100_110) == 0 {
        idct_8x8_rows2_low4(block_t)
    } else if (idx_or & 0b100_100) == 0 {
        idct_8x8_low4_fused(block_t)
    } else if (idx_or & 0b000_100) == 0 {
        let [tl, tr, _, _] = tiles;
        idct_1d_p1_half_tr::<0>(block_t, tl, tr);
        idct_1d_p2_low4(tl, tr)
    } else if (idx_or & 0b100_000) == 0 {
        let [tl, tr, bl, br] = tiles;
        idct_1d_p1_low4_tr::<0>(block_t, tl, tr);
        idct_1d_p1_low4_tr::<4>(block_t, bl, br);
        idct_1d_p2_8(tl, tr, bl, br)
    } else {
        let [tl, tr, bl, br] = tiles;
        idct_1d_p1_half_tr::<0>(block_t, tl, tr);
        if (idx_or & 0xC0) == 0x80 {
            idct_1d_p1_low4_tr::<4>(block_t, bl, br);
        } else {
            idct_1d_p1_half_tr::<4>(block_t, bl, br);
        }
        idct_1d_p2_8(tl, tr, bl, br)
    };
    #[cfg(target_arch = "wasm32")]
    let packed = {
        let _ = idx_or;
        let top = idct_1d_p1_half::<0>(block_t);
        let bot = idct_1d_p1_half::<4>(block_t);
        idct_1d_p2_8(
            &transpose_4x4_tile(&top[0]),
            &transpose_4x4_tile(&top[1]),
            &transpose_4x4_tile(&bot[0]),
            &transpose_4x4_tile(&bot[1]),
        )
    };
    if stride == 8 {
        out[..64].copy_from_slice(&packed);
    } else {
        let dst = &mut out[..7 * stride + 8];
        #[cfg(not(target_arch = "wasm32"))]
        if stride >= 8 {
            let mut rem = dst;
            for r in 0..7 {
                let (cur, next) = rem.split_at_mut(stride);
                cur[..8].copy_from_slice(&packed[r * 8..r * 8 + 8]);
                rem = next;
            }
            rem[..8].copy_from_slice(&packed[56..64]);
            return;
        }
        for r in 0..8 {
            let start = r * stride;
            dst[start..start + 8].copy_from_slice(&packed[r * 8..r * 8 + 8]);
        }
    }
}

#[cold]
fn idct_1d_i64(x: [i64; 8], bias: i64, shift: u32) -> [i64; 8] {
    let ze = (x[2] + x[6]) * i64::from(F_C6);
    let t2 = ze + x[6] * i64::from(F_NC2_NC6);
    let t3 = ze + x[2] * i64::from(F_C2_NC6);
    let t0 = (x[0] + x[4]) << CONST_BITS;
    let t1 = (x[0] - x[4]) << CONST_BITS;
    let e0 = t0 + t3;
    let e3 = t0 - t3;
    let e1 = t1 + t2;
    let e2 = t1 - t2;

    let z1s = x[7] + x[1];
    let z2s = x[5] + x[3];
    let z3s = x[7] + x[3];
    let z4s = x[5] + x[1];
    let z5 = (z3s + z4s) * i64::from(F_Z5);
    let z1 = z1s * i64::from(F_Z1);
    let z2 = z2s * i64::from(F_Z2);
    let z3 = z3s * i64::from(F_Z3) + z5;
    let z4 = z4s * i64::from(F_Z4) + z5;
    let o0 = x[7] * i64::from(F_T0) + (z1 + z3);
    let o1 = x[5] * i64::from(F_T1) + (z2 + z4);
    let o2 = x[3] * i64::from(F_T2) + (z2 + z3);
    let o3 = x[1] * i64::from(F_T3) + (z1 + z4);

    [
        (e0 + o3 + bias) >> shift,
        (e1 + o2 + bias) >> shift,
        (e2 + o1 + bias) >> shift,
        (e3 + o0 + bias) >> shift,
        (e3 - o0 + bias) >> shift,
        (e2 - o1 + bias) >> shift,
        (e1 - o2 + bias) >> shift,
        (e0 - o3 + bias) >> shift,
    ]
}

#[cold]
fn idct_8x8_t_i64(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    // Pass 1: rows (stored as columns of `block_t`), matching `idct_8x8_t_bounded`.
    let mut ws = [[0i64; 8]; 8];
    for r in 0..8 {
        let row = [
            i64::from(block_t[0][r]),
            i64::from(block_t[1][r]),
            i64::from(block_t[2][r]),
            i64::from(block_t[3][r]),
            i64::from(block_t[4][r]),
            i64::from(block_t[5][r]),
            i64::from(block_t[6][r]),
            i64::from(block_t[7][r]),
        ];
        ws[r] = idct_1d_i64(row, i64::from(PASS1_ROUND), PASS1_SHIFT);
    }
    // Pass 2: columns.
    for c in 0..8 {
        let col = [
            ws[0][c], ws[1][c], ws[2][c], ws[3][c], ws[4][c], ws[5][c], ws[6][c], ws[7][c],
        ];
        let res = idct_1d_i64(col, i64::from(PASS2_BIAS), PASS2_SHIFT);
        for r in 0..8 {
            out[r * stride + c] = res[r].clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_idct_paths_match_full_and_dc_only_bit_exact() {
        for dc in -1_100i32..=1_100 {
            let mut blk = [[0i32; 8]; 8];
            blk[0][0] = dc;
            let want = [dc_only_sample(dc); 64];
            assert_eq!(want[0], (((dc + 4) >> 3) + 128).clamp(0, 255) as u8);
            for mask in [0b001_001u8, 0b011_011, 0b111_011, 0x3F] {
                let mut got = [0u8; 64];
                idct_8x8_t_bounded(&blk, mask, &mut got, 8, false);
                assert_eq!(got, want, "dc={dc} mask={mask:#08b}");
            }
        }
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 2_201) as i32) - 1_100
        };
        for (cols, rows, mask) in [
            (2usize, 2usize, 0b001_001u8),
            (4, 4, 0b011_011),
            (8, 4, 0b111_011),
        ] {
            for iter in 0..200 {
                let mut blk = [[0i32; 8]; 8];
                for col in &mut blk[..cols] {
                    for cell in &mut col[..rows] {
                        *cell = next();
                    }
                }
                let mut sparse = [0u8; 64];
                let mut full = [0u8; 64];
                let mut simd_out = [0u8; 64];
                idct_8x8_t_bounded(&blk, mask, &mut sparse, 8, false);
                idct_8x8_t_bounded(&blk, 0x3F, &mut full, 8, false);
                idct_8x8_t_bounded(&blk, mask, &mut simd_out, 8, true);
                assert_eq!(sparse, full, "{cols}x{rows} iter={iter}");
                assert_eq!(simd_out, full, "{cols}x{rows} simd iter={iter}");
            }
        }
    }

    #[test]
    fn round_shift_u8_matches_clamped_ref_and_extremes() {
        fn ref_rs(v: f32) -> u8 {
            let v = if v > -128.0 { v } else { -128.0 };
            let v = if v < 127.0 { v } else { 127.0 };
            ((v + 384.5).to_bits() >> 15) as u8
        }
        for v in [
            f32::NAN,
            -f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::MIN,
            f32::MAX,
            -1e9,
            1e9,
            -384.5,
            -128.5,
            -128.0,
            -0.0,
            0.0,
            126.5,
            127.0,
            127.5,
            128.0,
            512.0,
        ] {
            assert_eq!(round_shift_u8(v), ref_rs(v), "v={v:?}");
        }
        for k in -20_000i32..=20_000 {
            let v = k as f32 * 0.01;
            assert_eq!(round_shift_u8(v), ref_rs(v), "v={v}");
        }
        for k in -130i32..=130 {
            let half = k as f32 + 0.5;
            for v in [half.next_down(), half, half.next_up()] {
                assert_eq!(round_shift_u8(v), ref_rs(v), "v={v:?}");
            }
        }
    }
}
