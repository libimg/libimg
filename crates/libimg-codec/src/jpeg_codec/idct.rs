//! Clean-room 8x8 integer inverse discrete cosine transform (ITU-T T.81 Annex A.3.3)
//! using the Loeffler, Ligtenberg, and Moschytz (1989) factorization with 13-bit
//! fixed-point cosine constants and an exact `i64` overflow-free fallback.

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

/// Maximum per-coefficient magnitude guaranteed never to overflow `i32` across both
/// 1D passes (including `PASS2_BIAS`).
///
/// Across all `2^8` input sign combinations, the largest intermediate and output of
/// one 1D stage is `61_214 * M`. For `M = 1_100`:
/// - pass 1 intermediate `<= 67_335_400 + 1_024 = 67_336_424`, output `<= 32_879`;
/// - pass 2 intermediate `<= 32_879 * 61_214 + 33_685_504 = 2_046_340_610 < i32::MAX`.
///
/// Blocks with any larger coefficient (e.g. large 16-bit `DQT` or adversarial inputs)
/// take the bit-identical `i64` fallback.
pub(super) const I32_SAFE_MAX_ABS: u32 = 1_100;

/// Compute the 8-bit level-shifted sample for a DC-only block, bit-identical to
/// running both 1D IDCT passes with all 63 AC coefficients equal to zero.
#[inline]
pub(super) fn dc_only_sample(dc: i32) -> u8 {
    let v = ((i64::from(dc) + 4) >> 3) + 128;
    v.clamp(0, 255) as u8
}

/// Fill an 8x8 destination region (`stride >= 8`) with a DC-only IDCT result.
#[inline]
pub(super) fn idct_8x8_dc_only(dc: i32, out: &mut [u8], stride: usize) {
    let row = [dc_only_sample(dc); 8];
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
pub(super) fn idct_8x8_dequant(coeffs: &[i16; 64], qt: &[u16; 64], out: &mut [u8], stride: usize) {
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
    for (c, col) in block_t.iter_mut().enumerate() {
        for (r, cell) in col.iter_mut().enumerate() {
            let idx = r * 8 + c;
            // |i16::MIN| * u16::MAX = 2_147_450_880 <= i32::MAX; cannot overflow i32.
            let v = i32::from(coeffs[idx]) * i32::from(qt[idx]);
            *cell = v;
            or_abs |= (v ^ (v >> 31)) as u32;
        }
    }
    if or_abs < 1_024 {
        idct_8x8_t_bounded(&mut block_t, out, stride);
    } else {
        idct_8x8_t_checked(&mut block_t, out, stride);
    }
}

/// Checked entry point for a transposed (`block_t[col][row]`) dequantized block
/// that may contain coefficients outside `[-1024, 1023]`.
#[cold]
pub(super) fn idct_8x8_t_checked(block_t: &mut [[i32; 8]; 8], out: &mut [u8], stride: usize) {
    let mut max_abs = 0u32;
    for row in block_t.iter() {
        for &v in row {
            let a = v.unsigned_abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    if max_abs <= I32_SAFE_MAX_ABS {
        idct_8x8_t_bounded(block_t, out, stride);
    } else {
        idct_8x8_t_i64(block_t, out, stride);
    }
}

/// In-place column-parallel 1D LLM IDCT across 8 independent lanes.
#[inline]
fn idct_1d_cols_i32<const BIAS: i32, const SHIFT: u32>(m: &mut [[i32; 8]; 8]) {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = *m;
    for c in 0..8 {
        let x0 = r0[c];
        let x1 = r1[c];
        let x2 = r2[c];
        let x3 = r3[c];
        let x4 = r4[c];
        let x5 = r5[c];
        let x6 = r6[c];
        let x7 = r7[c];

        let ze = (x2 + x6) * F_C6;
        let t2 = ze + x6 * F_NC2_NC6;
        let t3 = ze + x2 * F_C2_NC6;
        let t0 = (x0 + x4) << CONST_BITS;
        let t1 = (x0 - x4) << CONST_BITS;
        let e0 = t0 + t3;
        let e3 = t0 - t3;
        let e1 = t1 + t2;
        let e2 = t1 - t2;

        let z1s = x7 + x1;
        let z2s = x5 + x3;
        let z3s = x7 + x3;
        let z4s = x5 + x1;
        let z5 = (z3s + z4s) * F_Z5;
        let z1 = z1s * F_Z1;
        let z2 = z2s * F_Z2;
        let z3 = z3s * F_Z3 + z5;
        let z4 = z4s * F_Z4 + z5;
        let o0 = x7 * F_T0 + (z1 + z3);
        let o1 = x5 * F_T1 + (z2 + z4);
        let o2 = x3 * F_T2 + (z2 + z3);
        let o3 = x1 * F_T3 + (z1 + z4);

        m[0][c] = (e0 + o3 + BIAS) >> SHIFT;
        m[1][c] = (e1 + o2 + BIAS) >> SHIFT;
        m[2][c] = (e2 + o1 + BIAS) >> SHIFT;
        m[3][c] = (e3 + o0 + BIAS) >> SHIFT;
        m[4][c] = (e3 - o0 + BIAS) >> SHIFT;
        m[5][c] = (e2 - o1 + BIAS) >> SHIFT;
        m[6][c] = (e1 - o2 + BIAS) >> SHIFT;
        m[7][c] = (e0 - o3 + BIAS) >> SHIFT;
    }
}

#[inline]
fn unpack_lo_32(a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
    [a[0], b[0], a[1], b[1], a[4], b[4], a[5], b[5]]
}

#[inline]
fn unpack_hi_32(a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
    [a[2], b[2], a[3], b[3], a[6], b[6], a[7], b[7]]
}

#[inline]
fn unpack_lo_64(a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
    [a[0], a[1], b[0], b[1], a[4], a[5], b[4], b[5]]
}

#[inline]
fn unpack_hi_64(a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
    [a[2], a[3], b[2], b[3], a[6], a[7], b[6], b[7]]
}

#[inline]
fn perm_lo_128(a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

#[inline]
fn perm_hi_128(a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
    [a[4], a[5], a[6], a[7], b[4], b[5], b[6], b[7]]
}

#[inline]
fn transpose_8x8_i32(m: &[[i32; 8]; 8]) -> [[i32; 8]; 8] {
    let t0 = unpack_lo_32(m[0], m[1]);
    let t1 = unpack_hi_32(m[0], m[1]);
    let t2 = unpack_lo_32(m[2], m[3]);
    let t3 = unpack_hi_32(m[2], m[3]);
    let t4 = unpack_lo_32(m[4], m[5]);
    let t5 = unpack_hi_32(m[4], m[5]);
    let t6 = unpack_lo_32(m[6], m[7]);
    let t7 = unpack_hi_32(m[6], m[7]);

    let s0 = unpack_lo_64(t0, t2);
    let s1 = unpack_hi_64(t0, t2);
    let s2 = unpack_lo_64(t1, t3);
    let s3 = unpack_hi_64(t1, t3);
    let s4 = unpack_lo_64(t4, t6);
    let s5 = unpack_hi_64(t4, t6);
    let s6 = unpack_lo_64(t5, t7);
    let s7 = unpack_hi_64(t5, t7);

    [
        perm_lo_128(s0, s4),
        perm_lo_128(s1, s5),
        perm_lo_128(s2, s6),
        perm_lo_128(s3, s7),
        perm_hi_128(s0, s4),
        perm_hi_128(s1, s5),
        perm_hi_128(s2, s6),
        perm_hi_128(s3, s7),
    ]
}

/// Fast `i32` 2D IDCT on a transposed (`block_t[col][row]`) dequantized block.
/// Caller guarantees every `|block_t[c][r]| <= I32_SAFE_MAX_ABS`.
///
/// Because the input is already transposed, pass 1 transforms all 8 rows in
/// parallel, a single transpose restores row-major order, and pass 2 transforms
/// all 8 columns in parallel so each output row is contiguous with no second transpose.
#[inline]
pub(super) fn idct_8x8_t_bounded(block_t: &mut [[i32; 8]; 8], out: &mut [u8], stride: usize) {
    idct_1d_cols_i32::<PASS1_ROUND, PASS1_SHIFT>(block_t);
    let mut ws = transpose_8x8_i32(block_t);
    idct_1d_cols_i32::<PASS2_BIAS, PASS2_SHIFT>(&mut ws);

    for (r, row) in ws.iter().enumerate() {
        let packed = [
            row[0].clamp(0, 255) as u8,
            row[1].clamp(0, 255) as u8,
            row[2].clamp(0, 255) as u8,
            row[3].clamp(0, 255) as u8,
            row[4].clamp(0, 255) as u8,
            row[5].clamp(0, 255) as u8,
            row[6].clamp(0, 255) as u8,
            row[7].clamp(0, 255) as u8,
        ];
        let start = r * stride;
        out[start..start + 8].copy_from_slice(&packed);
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
