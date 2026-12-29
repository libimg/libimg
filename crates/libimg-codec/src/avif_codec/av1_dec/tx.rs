//! AV1 §7.12 dequantization, §7.13 1D/2D inverse transforms (`IWHT4x4`,
//! `IDCT` 4..64, `IADST` 4..16, `FLIPADST` 4..16, `IDTX` 4..32), and
//! reconstruction.

use super::super::av1_common::{brev, clip1, cos128, round2_i32, round2_i64_wide, sin128};
use super::super::av1_tables as t;
use super::PlaneMut;
use super::obu::FrameHeader;

// Transform types (§3).
pub(super) const DCT_DCT: u8 = 0;
pub(super) const ADST_DCT: u8 = 1;
pub(super) const DCT_ADST: u8 = 2;
pub(super) const ADST_ADST: u8 = 3;
pub(super) const FLIPADST_DCT: u8 = 4;
pub(super) const DCT_FLIPADST: u8 = 5;
pub(super) const FLIPADST_FLIPADST: u8 = 6;
pub(super) const ADST_FLIPADST: u8 = 7;
pub(super) const FLIPADST_ADST: u8 = 8;
pub(super) const IDTX: u8 = 9;
pub(super) const V_DCT: u8 = 10;
pub(super) const H_DCT: u8 = 11;
pub(super) const V_ADST: u8 = 12;
pub(super) const H_ADST: u8 = 13;
pub(super) const V_FLIPADST: u8 = 14;
pub(super) const H_FLIPADST: u8 = 15;

// Transform sizes (§6.10.14).
pub(super) const TX_4X4: u8 = 0;
pub(super) const TX_8X8: u8 = 1;
pub(super) const TX_16X16: u8 = 2;
pub(super) const TX_32X32: u8 = 3;
pub(super) const TX_64X64: u8 = 4;
pub(super) const TX_4X8: u8 = 5;
pub(super) const TX_8X4: u8 = 6;
pub(super) const TX_8X16: u8 = 7;
pub(super) const TX_16X8: u8 = 8;
pub(super) const TX_16X32: u8 = 9;
pub(super) const TX_32X16: u8 = 10;
pub(super) const TX_32X64: u8 = 11;
pub(super) const TX_64X32: u8 = 12;
pub(super) const TX_4X16: u8 = 13;
pub(super) const TX_16X4: u8 = 14;
pub(super) const TX_8X32: u8 = 15;
pub(super) const TX_32X8: u8 = 16;
pub(super) const TX_16X64: u8 = 17;
pub(super) const TX_64X16: u8 = 18;

const SINPI_1_9: i64 = 1321;
const SINPI_2_9: i64 = 2482;
const SINPI_3_9: i64 = 3344;
const SINPI_4_9: i64 = 3803;

#[derive(Clone, Copy)]
enum Tx1d {
    Dct,
    Adst,
    Idtx,
}

#[inline]
fn bd_idx(bit_depth: u8) -> usize {
    match bit_depth {
        8 => 0,
        10 => 1,
        _ => 2,
    }
}

/// AV1 §7.12.2 `(get_dc_quant(plane), get_ac_quant(plane))`.
#[inline]
pub(super) fn get_plane_quant(
    fh: &FrameHeader,
    bit_depth: u8,
    plane: usize,
    seg_id: usize,
    current_q_index: i32,
) -> (i32, i32) {
    let qi = fh.get_qindex(false, seg_id, current_q_index) as i32;
    let (dc_d, ac_d) = match plane {
        0 => (fh.delta_q_y_dc, 0),
        1 => (fh.delta_q_u_dc, fh.delta_q_u_ac),
        _ => (fh.delta_q_v_dc, fh.delta_q_v_ac),
    };
    let bi = bd_idx(bit_depth);
    let dc = i32::from(t::DC_QLOOKUP[bi][(qi + dc_d).clamp(0, 255) as usize]);
    let ac = i32::from(t::AC_QLOOKUP[bi][(qi + ac_d).clamp(0, 255) as usize]);
    (dc, ac)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn clamp_r(v: i64, r: u32) -> i32 {
    let hi = (1i64 << (r - 1)) - 1;
    let lo = -(1i64 << (r - 1));
    v.clamp(lo, hi) as i32
}

/// AV1 §7.13.2.1 `B(a, b, angle, flip, r)`.
///
/// Conforming bitstreams keep outputs within `r` signed bits; clamping is a
/// no-op on valid streams and prevents overflow on malformed inputs.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn bf(buf: &mut [i32], a: usize, b: usize, angle: i32, flip: bool, r: u32) {
    bf_g::<false>(buf, a, b, angle, flip, r);
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn bf_g<const R16: bool>(buf: &mut [i32], a: usize, b: usize, angle: i32, flip: bool, r: u32) {
    let (x, y) = if R16 {
        // Inputs are in `[-32768, 32767]` and `|c|, |s| <= 4096`, so `|ta*c - tb*s + 2048| < 2^29`.
        let ta = buf[a];
        let tb = buf[b];
        let c = cos128(angle) as i32;
        let s = sin128(angle) as i32;
        (
            ((ta * c - tb * s + 2048) >> 12).clamp(-32768, 32767),
            ((ta * s + tb * c + 2048) >> 12).clamp(-32768, 32767),
        )
    } else {
        let ta = i64::from(buf[a]);
        let tb = i64::from(buf[b]);
        let c = cos128(angle);
        let s = sin128(angle);
        (
            clamp_r((ta * c - tb * s + 2048) >> 12, r),
            clamp_r((ta * s + tb * c + 2048) >> 12, r),
        )
    };
    if flip {
        buf[a] = y;
        buf[b] = x;
    } else {
        buf[a] = x;
        buf[b] = y;
    }
}

/// AV1 §7.13.2.1 `H(a, b, flip, r)`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn hd(buf: &mut [i32], a: usize, b: usize, flip: bool, r: u32) {
    hd_g::<false>(buf, a, b, flip, r);
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn hd_g<const R16: bool>(buf: &mut [i32], a: usize, b: usize, flip: bool, r: u32) {
    let (i, j) = if flip { (b, a) } else { (a, b) };
    if R16 {
        let x = buf[i];
        let y = buf[j];
        buf[i] = (x + y).clamp(-32768, 32767);
        buf[j] = (x - y).clamp(-32768, 32767);
    } else {
        let x = i64::from(buf[i]);
        let y = i64::from(buf[j]);
        buf[i] = clamp_r(x + y, r);
        buf[j] = clamp_r(x - y, r);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn idct_dc(dc: i32, r: u32) -> i32 {
    // `cos128(32) == sin128(32) == 2896`; all subsequent `H` stages add/sub 0.
    clamp_r((i64::from(dc) * 2896 + 2048) >> 12, r)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn idct4<const R16: bool>(buf: &mut [i32], r: u32) {
    let mut b = [buf[0], buf[2], buf[1], buf[3]];
    bf_g::<R16>(&mut b, 0, 1, 32, true, r);
    bf_g::<R16>(&mut b, 2, 3, 48, false, r);
    hd_g::<R16>(&mut b, 0, 3, false, r);
    hd_g::<R16>(&mut b, 1, 2, false, r);
    buf[..4].copy_from_slice(&b);
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn idct8<const R16: bool>(buf: &mut [i32], r: u32) {
    let mut b = [
        buf[0], buf[4], buf[2], buf[6], buf[1], buf[5], buf[3], buf[7],
    ];
    bf_g::<R16>(&mut b, 4, 7, 56, false, r);
    bf_g::<R16>(&mut b, 5, 6, 24, false, r);
    bf_g::<R16>(&mut b, 0, 1, 32, true, r);
    bf_g::<R16>(&mut b, 2, 3, 48, false, r);
    hd_g::<R16>(&mut b, 4, 5, false, r);
    hd_g::<R16>(&mut b, 6, 7, true, r);
    hd_g::<R16>(&mut b, 0, 3, false, r);
    hd_g::<R16>(&mut b, 1, 2, false, r);
    bf_g::<R16>(&mut b, 6, 5, 32, true, r);
    hd_g::<R16>(&mut b, 0, 7, false, r);
    hd_g::<R16>(&mut b, 1, 6, false, r);
    hd_g::<R16>(&mut b, 2, 5, false, r);
    hd_g::<R16>(&mut b, 3, 4, false, r);
    buf[..8].copy_from_slice(&b);
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn bf_r16_x<const L: usize>(buf: &mut [[i16; L]], a: usize, b: usize, angle: i32, flip: bool) {
    let va = buf[a];
    let vb = buf[b];
    let mut x = [0i16; L];
    let mut y = [0i16; L];
    // Widening `i16 * i16 -> i32` + `clamp(-32768, 32767)` lowers directly to
    // `punpck{l,h}wd` + `pmaddwd` + `psrad` + `packssdw` on baseline SSE2.
    let c = i32::from(cos128(angle) as i16);
    let s = i32::from(sin128(angle) as i16);
    for k in 0..L {
        let ta = i32::from(va[k]);
        let tb = i32::from(vb[k]);
        x[k] = ((ta * c - tb * s + 2048) >> 12).clamp(-32768, 32767) as i16;
        y[k] = ((ta * s + tb * c + 2048) >> 12).clamp(-32768, 32767) as i16;
    }
    if flip {
        buf[a] = y;
        buf[b] = x;
    } else {
        buf[a] = x;
        buf[b] = y;
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn transpose8x8_i16(m: &[[i16; 8]; 8]) -> [[i16; 8]; 8] {
    #[inline(always)]
    fn zip1(a: [i16; 8], b: [i16; 8]) -> ([i16; 8], [i16; 8]) {
        (
            [a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3]],
            [a[4], b[4], a[5], b[5], a[6], b[6], a[7], b[7]],
        )
    }
    #[inline(always)]
    fn zip2(a: [i16; 8], b: [i16; 8]) -> ([i16; 8], [i16; 8]) {
        (
            [a[0], a[1], b[0], b[1], a[2], a[3], b[2], b[3]],
            [a[4], a[5], b[4], b[5], a[6], a[7], b[6], b[7]],
        )
    }
    #[inline(always)]
    fn zip4(a: [i16; 8], b: [i16; 8]) -> ([i16; 8], [i16; 8]) {
        (
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]],
            [a[4], a[5], a[6], a[7], b[4], b[5], b[6], b[7]],
        )
    }
    let (a0, a1) = zip1(m[0], m[1]);
    let (a2, a3) = zip1(m[2], m[3]);
    let (a4, a5) = zip1(m[4], m[5]);
    let (a6, a7) = zip1(m[6], m[7]);
    let (b0, b1) = zip2(a0, a2);
    let (b2, b3) = zip2(a1, a3);
    let (b4, b5) = zip2(a4, a6);
    let (b6, b7) = zip2(a5, a7);
    let (c0, c1) = zip4(b0, b4);
    let (c2, c3) = zip4(b1, b5);
    let (c4, c5) = zip4(b2, b6);
    let (c6, c7) = zip4(b3, b7);
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn hd_r16_x<const L: usize>(buf: &mut [[i16; L]], a: usize, b: usize, flip: bool) {
    let (i, j) = if flip { (b, a) } else { (a, b) };
    let vx = buf[i];
    let vy = buf[j];
    let mut s = [0i16; L];
    let mut d = [0i16; L];
    for k in 0..L {
        s[k] = vx[k].saturating_add(vy[k]);
        d[k] = vx[k].saturating_sub(vy[k]);
    }
    buf[i] = s;
    buf[j] = d;
}

#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn idct_cols_r16_add_u8<const L: usize>(
    res: &[i32],
    geom: (usize, usize, usize, usize),
    dst: &mut [u8],
    stride: usize,
    flip_ud: bool,
) {
    let (w, j0, nr, log2_h) = geom;
    let load = |i: usize| -> [i16; L] {
        let mut out = [0i16; L];
        if i < nr {
            let src = &res[i * w + j0..i * w + j0 + L];
            for k in 0..L {
                out[k] = src[k] as i16;
            }
        }
        out
    };
    let mut store = |rows: &[[i16; L]]| {
        let h = rows.len();
        for (i, rv) in rows.iter().enumerate() {
            let yy = if flip_ud { h - i - 1 } else { i };
            let dr = &mut dst[yy * stride..yy * stride + L];
            for k in 0..L {
                // `rv[k] >= 32760` yields `r >= 2047`, which still saturates `dr + r` to 255.
                let r = rv[k].saturating_add(8) >> 4;
                dr[k] = (i16::from(dr[k]) + r).clamp(0, 255) as u8;
            }
        }
    };
    match log2_h {
        2 => {
            let mut b = [load(0), load(2), load(1), load(3)];
            bf_r16_x(&mut b, 0, 1, 32, true);
            bf_r16_x(&mut b, 2, 3, 48, false);
            hd_r16_x(&mut b, 0, 3, false);
            hd_r16_x(&mut b, 1, 2, false);
            store(&b);
        }
        3 => {
            let mut b = [
                load(0),
                load(4),
                load(2),
                load(6),
                load(1),
                load(5),
                load(3),
                load(7),
            ];
            bf_r16_x(&mut b, 4, 7, 56, false);
            bf_r16_x(&mut b, 5, 6, 24, false);
            bf_r16_x(&mut b, 0, 1, 32, true);
            bf_r16_x(&mut b, 2, 3, 48, false);
            hd_r16_x(&mut b, 4, 5, false);
            hd_r16_x(&mut b, 6, 7, true);
            hd_r16_x(&mut b, 0, 3, false);
            hd_r16_x(&mut b, 1, 2, false);
            bf_r16_x(&mut b, 6, 5, 32, true);
            hd_r16_x(&mut b, 0, 7, false);
            hd_r16_x(&mut b, 1, 6, false);
            hd_r16_x(&mut b, 2, 5, false);
            hd_r16_x(&mut b, 3, 4, false);
            store(&b);
        }
        _ => {
            let mut b = [
                load(0),
                load(8),
                load(4),
                load(12),
                load(2),
                load(10),
                load(6),
                load(14),
                load(1),
                load(9),
                load(5),
                load(13),
                load(3),
                load(11),
                load(7),
                load(15),
            ];
            idct16_r16_x(&mut b);
            store(&b);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct8_r16_x<const L: usize>(b: &mut [[i16; L]; 8]) {
    bf_r16_x(b, 4, 7, 56, false);
    bf_r16_x(b, 5, 6, 24, false);
    bf_r16_x(b, 0, 1, 32, true);
    bf_r16_x(b, 2, 3, 48, false);
    hd_r16_x(b, 4, 5, false);
    hd_r16_x(b, 6, 7, true);
    hd_r16_x(b, 0, 3, false);
    hd_r16_x(b, 1, 2, false);
    bf_r16_x(b, 6, 5, 32, true);
    hd_r16_x(b, 0, 7, false);
    hd_r16_x(b, 1, 6, false);
    hd_r16_x(b, 2, 5, false);
    hd_r16_x(b, 3, 4, false);
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct16_odd_a_r16_x<const L: usize>(b: &mut [[i16; L]; 8]) {
    bf_r16_x(b, 0, 7, 60, false);
    bf_r16_x(b, 1, 6, 28, false);
    bf_r16_x(b, 2, 5, 44, false);
    bf_r16_x(b, 3, 4, 12, false);
    hd_r16_x(b, 0, 1, false);
    hd_r16_x(b, 2, 3, true);
    hd_r16_x(b, 4, 5, false);
    hd_r16_x(b, 6, 7, true);
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct16_odd_b_r16_x<const L: usize>(b: &mut [[i16; L]; 8]) {
    bf_r16_x(b, 6, 1, 48, true);
    bf_r16_x(b, 5, 2, 112, true);
    hd_r16_x(b, 0, 3, false);
    hd_r16_x(b, 1, 2, false);
    hd_r16_x(b, 4, 7, true);
    hd_r16_x(b, 5, 6, true);
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct16_odd_c_r16_x<const L: usize>(b: &mut [[i16; L]; 8]) {
    // Exact `angle = 32` (`cos = sin = 2896 = 181 * 16`, `flip = true`) via
    // 16-bit `pmulhw`/`pmullw` so LLVM does not CSE `ta * 2896` and scalarize:
    // `ta * 181 = (hi << 9) + lo` with `hi = (ta * 23168) >> 16` (`|hi| <= 11584`)
    // and `lo = (ta * 181) & 511`.
    for (a, bi) in [(5usize, 2usize), (4usize, 3usize)] {
        let va = b[a];
        let vb = b[bi];
        let mut x = [0i16; L];
        let mut y = [0i16; L];
        for k in 0..L {
            let ha = ((i32::from(va[k]) * 23168) >> 16) as i16;
            let hb = ((i32::from(vb[k]) * 23168) >> 16) as i16;
            let la = (va[k].wrapping_mul(181) as u16 & 511) as i16;
            let lb = (vb[k].wrapping_mul(181) as u16 & 511) as i16;
            let hd = ha - hb;
            let hs = ha + hb;
            let qd = (la - lb + 128) >> 8;
            let qs = (la + lb + 128) >> 8;
            x[k] = hd.saturating_add(hd + qd);
            y[k] = hs.saturating_add(hs + qs);
        }
        b[a] = y;
        b[bi] = x;
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct16_r16_x<const L: usize>(b: &mut [[i16; L]; 16]) {
    // Keep each sub-stage at <= 5 butterflies so LLVM keeps all 8 lanes in XMM
    // registers and lowers every butterfly to `pmaddwd` + `packssdw`.
    let ([even, odd], _) = b.as_chunks_mut::<8>() else {
        return;
    };
    idct8_r16_x(even);
    idct16_odd_a_r16_x(odd);
    idct16_odd_b_r16_x(odd);
    idct16_odd_c_r16_x(odd);
    for i in 0..8 {
        let e = even[i];
        let o = odd[7 - i];
        let mut s = [0i16; L];
        let mut d = [0i16; L];
        for k in 0..L {
            s[k] = e[k].saturating_add(o[k]);
            d[k] = e[k].saturating_sub(o[k]);
        }
        even[i] = s;
        odd[7 - i] = d;
    }
}

#[cfg(target_arch = "wasm32")]
fn idct16_r16_x<const L: usize>(b: &mut [[i16; L]; 16]) {
    bf_r16_x(b, 8, 15, 60, false);
    bf_r16_x(b, 9, 14, 28, false);
    bf_r16_x(b, 10, 13, 44, false);
    bf_r16_x(b, 11, 12, 12, false);
    bf_r16_x(b, 4, 7, 56, false);
    bf_r16_x(b, 5, 6, 24, false);
    hd_r16_x(b, 8, 9, false);
    hd_r16_x(b, 10, 11, true);
    hd_r16_x(b, 12, 13, false);
    hd_r16_x(b, 14, 15, true);
    bf_r16_x(b, 0, 1, 32, true);
    bf_r16_x(b, 2, 3, 48, false);
    hd_r16_x(b, 4, 5, false);
    hd_r16_x(b, 6, 7, true);
    bf_r16_x(b, 14, 9, 48, true);
    bf_r16_x(b, 13, 10, 112, true);
    hd_r16_x(b, 0, 3, false);
    hd_r16_x(b, 1, 2, false);
    bf_r16_x(b, 6, 5, 32, true);
    hd_r16_x(b, 8, 11, false);
    hd_r16_x(b, 9, 10, false);
    hd_r16_x(b, 12, 15, true);
    hd_r16_x(b, 13, 14, true);
    hd_r16_x(b, 0, 7, false);
    hd_r16_x(b, 1, 6, false);
    hd_r16_x(b, 2, 5, false);
    hd_r16_x(b, 3, 4, false);
    bf_r16_x(b, 13, 10, 32, true);
    bf_r16_x(b, 12, 11, 32, true);
    for i in 0..8 {
        hd_r16_x(b, i, 15 - i, false);
    }
}

/// AV1 §7.13.2.3 inverse DCT for `n` in `2..=6` (`len = 1 << n`).
#[inline]
fn idct(out: &mut [i32], n: usize, r: u32) {
    if cfg!(target_arch = "wasm32") {
        idct_large::<0, false>(out, n.clamp(2, 6), r);
    } else if r == 16 {
        match n {
            2 => idct4::<true>(out, 16),
            3 => idct8::<true>(out, 16),
            4 => idct_large::<4, true>(out, 4, 16),
            5 => idct_large::<5, true>(out, 5, 16),
            _ => idct_large::<6, true>(out, 6, 16),
        }
    } else {
        match n {
            2 => idct4::<false>(out, r),
            3 => idct8::<false>(out, r),
            4 => idct_large::<4, false>(out, 4, r),
            5 => idct_large::<5, false>(out, 5, r),
            _ => idct_large::<6, false>(out, 6, r),
        }
    }
}

fn idct_large<const N: usize, const R16: bool>(out: &mut [i32], n_dyn: usize, r: u32) {
    let n = if N == 0 { n_dyn } else { N };
    let len = 1usize << n;
    let mut work = [0i32; 64];
    for (i, &v) in out[..len].iter().enumerate() {
        work[brev(n, i) & 63] = v;
    }
    let buf = &mut work;
    let bf = bf_g::<R16>;
    let hd = hd_g::<R16>;
    if n == 6 {
        for i in 0..16 {
            bf(buf, 32 + i, 63 - i, 63 - 4 * (brev(4, i) as i32), false, r);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            bf(
                buf,
                16 + i,
                31 - i,
                6 + ((brev(3, 7 - i) as i32) << 3),
                false,
                r,
            );
        }
    }
    if n == 6 {
        for i in 0..16 {
            hd(buf, 32 + i * 2, 33 + i * 2, (i & 1) != 0, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            bf(
                buf,
                8 + i,
                15 - i,
                12 + ((brev(2, 3 - i) as i32) << 4),
                false,
                r,
            );
        }
    }
    if n >= 5 {
        for i in 0..8 {
            hd(buf, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                bf(
                    buf,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * (brev(2, i) as i32) + 64 * (j as i32),
                    true,
                    r,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..2 {
            bf(buf, 4 + i, 7 - i, 56 - 32 * (i as i32), false, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            hd(buf, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                bf(
                    buf,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + ((j as i32) << 6) + (((1 - i) as i32) << 5),
                    true,
                    r,
                );
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                hd(buf, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0, r);
            }
        }
    }
    for i in 0..2 {
        bf(buf, 2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0, r);
    }
    if n >= 3 {
        for i in 0..2 {
            hd(buf, 4 + 2 * i, 5 + 2 * i, i != 0, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            bf(buf, 14 - i, 9 + i, 48 + 64 * (i as i32), true, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                hd(buf, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0, r);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                bf(
                    buf,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - (i as i32) * 32 + ((j >> 1) as i32) * 64,
                    true,
                    r,
                );
            }
        }
    }
    for i in 0..2 {
        hd(buf, i, 3 - i, false, r);
    }
    if n >= 3 {
        bf(buf, 6, 5, 32, true, r);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                hd(buf, 8 + 4 * i + j, 11 + 4 * i - j, i != 0, r);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            bf(buf, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                hd(buf, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0, r);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            hd(buf, i, 7 - i, false, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            bf(buf, 13 - i, 10 + i, 32, true, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                hd(buf, 16 + i * 8 + j, 23 + i * 8 - j, i != 0, r);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            bf(buf, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true, r);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            hd(buf, i, 15 - i, false, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            bf(buf, 27 - i, 20 + i, 32, true, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            hd(buf, 32 + i, 47 - i, false, r);
            hd(buf, 48 + i, 63 - i, true, r);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            hd(buf, i, 31 - i, false, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            bf(buf, 55 - i, 40 + i, 32, true, r);
        }
        for i in 0..32 {
            hd(buf, i, 63 - i, false, r);
        }
    }
    out[..len].copy_from_slice(&buf[..len]);
}

#[inline]
fn iadst_in_perm(buf: &mut [i32], n: usize) {
    let n0 = 1usize << n;
    let mut copy = [0i32; 16];
    copy[..n0].copy_from_slice(&buf[..n0]);
    for (i, cell) in buf[..n0].iter_mut().enumerate() {
        let idx = if (i & 1) != 0 { i - 1 } else { n0 - i - 1 };
        *cell = copy[idx];
    }
}

#[inline]
fn iadst_out_perm(buf: &mut [i32], n: usize) {
    let n0 = 1usize << n;
    let mut copy = [0i32; 16];
    copy[..n0].copy_from_slice(&buf[..n0]);
    for (i, cell) in buf[..n0].iter_mut().enumerate() {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
        *cell = if (i & 1) != 0 { -copy[idx] } else { copy[idx] };
    }
}

/// AV1 §7.13.2.6 inverse ADST4.
#[inline]
fn iadst4(buf: &mut [i32], r: u32) {
    let t0 = i64::from(buf[0]);
    let t1 = i64::from(buf[1]);
    let t2 = i64::from(buf[2]);
    let t3 = i64::from(buf[3]);
    let mut s0 = SINPI_1_9 * t0;
    let mut s1 = SINPI_2_9 * t0;
    let s2_init = SINPI_3_9 * t1;
    let s3_init = SINPI_4_9 * t2;
    let s4 = SINPI_1_9 * t2;
    let s5 = SINPI_2_9 * t3;
    let s6 = SINPI_4_9 * t3;
    let b7 = (t0 - t2) + t3;
    s0 += s3_init + s5;
    s1 -= s4 + s6;
    let s3 = s2_init;
    let s2 = SINPI_3_9 * b7;
    let x0 = s0 + s3;
    let x1 = s1 + s3;
    let x2 = s2;
    let x3 = s0 + s1 - s3;
    buf[0] = clamp_r(round2_i64_wide(x0, 12), r);
    buf[1] = clamp_r(round2_i64_wide(x1, 12), r);
    buf[2] = clamp_r(round2_i64_wide(x2, 12), r);
    buf[3] = clamp_r(round2_i64_wide(x3, 12), r);
}

/// AV1 §7.13.2.7 inverse ADST8.
fn iadst8(buf: &mut [i32], r: u32) {
    iadst_in_perm(buf, 3);
    for i in 0..4 {
        bf(buf, 2 * i, 2 * i + 1, 60 - 16 * (i as i32), true, r);
    }
    for i in 0..4 {
        hd(buf, i, 4 + i, false, r);
    }
    for i in 0..2 {
        bf(buf, 4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true, r);
    }
    for i in 0..2 {
        for j in 0..2 {
            hd(buf, 4 * j + i, 2 + 4 * j + i, false, r);
        }
    }
    for i in 0..2 {
        bf(buf, 2 + 4 * i, 3 + 4 * i, 32, true, r);
    }
    iadst_out_perm(buf, 3);
}

/// AV1 §7.13.2.8 inverse ADST16.
fn iadst16(buf: &mut [i32], r: u32) {
    iadst_in_perm(buf, 4);
    for i in 0..8 {
        bf(buf, 2 * i, 2 * i + 1, 62 - 8 * (i as i32), true, r);
    }
    for i in 0..8 {
        hd(buf, i, 8 + i, false, r);
    }
    for i in 0..2 {
        bf(buf, 8 + 2 * i, 9 + 2 * i, 56 - 32 * (i as i32), true, r);
        bf(buf, 13 + 2 * i, 12 + 2 * i, 8 + 32 * (i as i32), true, r);
    }
    for i in 0..4 {
        for j in 0..2 {
            hd(buf, 8 * j + i, 4 + 8 * j + i, false, r);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            bf(
                buf,
                4 + 8 * j + 3 * i,
                5 + 8 * j + i,
                48 - 32 * (i as i32),
                true,
                r,
            );
        }
    }
    for i in 0..2 {
        for j in 0..4 {
            hd(buf, 4 * j + i, 2 + 4 * j + i, false, r);
        }
    }
    for i in 0..4 {
        bf(buf, 2 + 4 * i, 3 + 4 * i, 32, true, r);
    }
    iadst_out_perm(buf, 4);
}

/// AV1 §7.13.2.10 inverse Walsh-Hadamard 4-point transform.
#[inline]
fn iwht4(buf: &mut [i32], shift: u32) {
    let mut a = i64::from(buf[0] >> shift);
    let mut c = i64::from(buf[1] >> shift);
    let mut d = i64::from(buf[2] >> shift);
    let mut b = i64::from(buf[3] >> shift);
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    buf[0] = a.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    buf[1] = b.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    buf[2] = c.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    buf[3] = d.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
}

/// AV1 §7.13.2.15 inverse identity transform (`n` in `2..=5`).
#[inline]
fn iidtx(buf: &mut [i32], n: usize) {
    match n {
        2 => {
            for v in &mut buf[..4] {
                *v = round2_i64_wide(i64::from(*v) * 5793, 12) as i32;
            }
        }
        3 => {
            for v in &mut buf[..8] {
                *v = v.saturating_mul(2);
            }
        }
        4 => {
            for v in &mut buf[..16] {
                *v = round2_i64_wide(i64::from(*v) * 11586, 12) as i32;
            }
        }
        _ => {
            let len = (1usize << n).min(buf.len());
            for v in &mut buf[..len] {
                *v = v.saturating_mul(4);
            }
        }
    }
}

#[inline]
fn inv_1d(buf: &mut [i32], kind: Tx1d, n: usize, r: u32, nz_len: usize) {
    match kind {
        Tx1d::Dct => {
            if nz_len <= 1 {
                let v = idct_dc(buf[0], r);
                buf[..1usize << n].fill(v);
            } else {
                idct(buf, n, r);
            }
        }
        Tx1d::Adst => match n {
            2 => iadst4(buf, r),
            3 => iadst8(buf, r),
            _ => iadst16(buf, r),
        },
        Tx1d::Idtx => iidtx(buf, n),
    }
}

#[inline]
fn split_tx_type(tx_type: u8) -> (Tx1d, Tx1d, bool, bool) {
    let row = match tx_type {
        DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT => Tx1d::Dct,
        DCT_ADST | ADST_ADST | DCT_FLIPADST | FLIPADST_FLIPADST | ADST_FLIPADST | FLIPADST_ADST
        | H_ADST | H_FLIPADST => Tx1d::Adst,
        _ => Tx1d::Idtx,
    };
    let col = match tx_type {
        DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT => Tx1d::Dct,
        ADST_DCT | ADST_ADST | FLIPADST_DCT | FLIPADST_FLIPADST | ADST_FLIPADST | FLIPADST_ADST
        | V_ADST | V_FLIPADST => Tx1d::Adst,
        _ => Tx1d::Idtx,
    };
    let flip_ud = matches!(
        tx_type,
        FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST
    );
    let flip_lr = matches!(
        tx_type,
        DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST
    );
    (row, col, flip_ud, flip_lr)
}

pub(super) struct ReconstructParams {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) stride: usize,
    pub(super) tx_sz: u8,
    pub(super) tx_type: u8,
    pub(super) bit_depth: u8,
    pub(super) lossless: bool,
    pub(super) dc_q: i32,
    pub(super) ac_q: i32,
    pub(super) qm_level: u8,
    pub(super) is_chroma: bool,
    pub(super) using_qmatrix: bool,
    pub(super) simd: bool,
}

/// Caller-owned per-tile inverse-transform scratch. `coeffs` (and `coeffs16`)
/// remain all-zero between [`reconstruct`] calls via sparse clearing.
pub(super) struct TxScratch {
    coeffs: [i32; 1024],
    res: [i32; 2048],
    #[cfg(feature = "simd")]
    pub(super) coeffs16: [i16; 1024],
    #[cfg(feature = "simd")]
    res16: [i16; 4096],
}

impl TxScratch {
    pub(super) const fn new() -> Self {
        Self {
            coeffs: [0; 1024],
            res: [0; 2048],
            #[cfg(feature = "simd")]
            coeffs16: [0; 1024],
            #[cfg(feature = "simd")]
            res16: [0; 4096],
        }
    }
}

#[cfg(feature = "simd")]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn to_simd_tx(k: Tx1d) -> libimg_simd::Av1Tx1d {
    match k {
        Tx1d::Dct => libimg_simd::Av1Tx1d::Dct,
        Tx1d::Adst => libimg_simd::Av1Tx1d::Adst,
        Tx1d::Idtx => libimg_simd::Av1Tx1d::Idtx,
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn dequant_one(
    pos: usize,
    qv: i32,
    p: &ReconstructParams,
    qm: Option<(&[u8], usize)>,
    dq_shift: u32,
    dq_lim: i32,
    rect_scale: bool,
) -> i32 {
    let q = if pos == 0 { p.dc_q } else { p.ac_q };
    let q2 = if let Some((qm_slice, qm_off)) = qm {
        round2_i32(q * i32::from(qm_slice[qm_off + pos]), 5)
    } else {
        q
    };
    let dq = i64::from(qv) * i64::from(q2);
    let mag = ((dq.unsigned_abs() & 0xFF_FFFF) as i32) >> dq_shift;
    let dq2 = if dq < 0 { -mag } else { mag };
    let mut v = dq2.clamp(-dq_lim, dq_lim - 1);
    if rect_scale {
        v = ((i64::from(v) * 2896 + 2048) >> 12) as i32;
    }
    v
}

#[inline]
fn add_dc_block(plane: &mut PlaneMut<'_>, p: &ReconstructParams, w: usize, h: usize, r: i32) {
    if r == 0 {
        return;
    }
    match plane {
        PlaneMut::Eight(dst) => {
            #[cfg(feature = "simd")]
            if p.simd {
                let start = p.y * p.stride + p.x;
                libimg_simd::av1_add_dc_u8(
                    &mut dst[start..],
                    p.stride,
                    w,
                    h,
                    r.clamp(-255, 255) as i16,
                );
                return;
            }
            if r > 0 {
                let d = r.min(255) as u8;
                for i in 0..h {
                    let row = &mut dst[(p.y + i) * p.stride + p.x..][..w];
                    for px in row {
                        *px = px.saturating_add(d);
                    }
                }
            } else {
                let d = (-r).min(255) as u8;
                for i in 0..h {
                    let row = &mut dst[(p.y + i) * p.stride + p.x..][..w];
                    for px in row {
                        *px = px.saturating_sub(d);
                    }
                }
            }
        }
        PlaneMut::High(dst) => {
            let max_v = (1i32 << p.bit_depth) - 1;
            #[cfg(feature = "simd")]
            if p.simd {
                let start = p.y * p.stride + p.x;
                libimg_simd::av1_add_dc_u16(&mut dst[start..], p.stride, w, h, r, max_v as u16);
                return;
            }
            for i in 0..h {
                let row = &mut dst[(p.y + i) * p.stride + p.x..][..w];
                for px in row {
                    *px = (i32::from(*px) + r).clamp(0, max_v) as u16;
                }
            }
        }
    }
}

/// AV1 §7.12.3 `dq_shift` for `tx_sz`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) const fn tx_dq_shift(tx_sz: u8) -> u32 {
    match tx_sz {
        TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 1,
        TX_64X64 | TX_32X64 | TX_64X32 => 2,
        _ => 0,
    }
}

/// Fast 8-bit SIMD reconstruction when `sc.coeffs16` is already populated with
/// dequantized (and rectangular-scaled) `i16` coefficients for `nz`.
#[cfg(feature = "simd")]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn reconstruct_predeq_u8_run(
    dst: &mut [u8],
    stride: usize,
    sc: &mut TxScratch,
    tx_sz: u8,
    tx_type: u8,
    max_nz: (usize, usize),
    dc_pred: Option<u8>,
) -> usize {
    let txi = usize::from(tx_sz);
    let log2_w = usize::from(t::TX_WIDTH_LOG2[txi]);
    let log2_h = usize::from(t::TX_HEIGHT_LOG2[txi]);
    let tw = 1usize << log2_w.min(5);
    let row_shift = t::TRANSFORM_ROW_SHIFT[txi];
    let (max_nz_row, max_nz_col) = max_nz;
    if max_nz_row == 1 && max_nz_col == 1 && tx_type == DCT_DCT {
        let v = i32::from(sc.coeffs16[0]);
        sc.coeffs16[0] = 0;
        let r0 = (v * 2896 + 2048) >> 12;
        let r1 = if row_shift == 0 {
            r0
        } else {
            (r0 + (1 << (row_shift - 1))) >> row_shift
        };
        let dc = (((r1 * 2896 + 2048) >> 12) + 8) >> 4;
        if let Some(base) = dc_pred {
            let val = (i32::from(base) + dc).clamp(0, 255) as u8;
            super::intra::fill_rect_pow2_u8(dst, 0, stride, 1 << log2_w, 1 << log2_h, val);
        } else if dc != 0 {
            libimg_simd::av1_add_dc_u8(dst, stride, 1 << log2_w, 1 << log2_h, dc as i16);
        }
        return 0;
    }
    let (row_kind, col_kind, flip_ud, flip_lr) = split_tx_type(tx_type);
    let span = max_nz_row * tw;
    let params = libimg_simd::Av1InvTxParams {
        log2_w: log2_w as u8,
        log2_h: log2_h as u8,
        row_kind: to_simd_tx(row_kind),
        col_kind: to_simd_tx(col_kind),
        flip_ud,
        flip_lr,
        row_shift,
        max_nz_row: max_nz_row as u8,
        max_nz_col: max_nz_col as u8,
    };
    if let Some(base) = dc_pred {
        libimg_simd::av1_inv_tx_2d_dc_u8(
            &sc.coeffs16[..span],
            &mut sc.res16,
            dst,
            stride,
            params,
            base,
        );
    } else {
        libimg_simd::av1_inv_tx_2d_add_u8(&sc.coeffs16[..span], &mut sc.res16, dst, stride, params);
    }
    span
}

/// Same as [`reconstruct_predeq_u8`], clearing `sc.coeffs16` from packed `u32` AC entries
/// (low 10 bits = `pos`) plus `coeffs16[0]`.
#[cfg(feature = "simd")]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn reconstruct_predeq_u8_packed(
    dst: &mut [u8],
    stride: usize,
    nz32: &[u32],
    sc: &mut TxScratch,
    (tx_sz, tx_type, dc_pred): (u8, u8, Option<u8>),
    max_nz: (usize, usize),
) {
    let span = reconstruct_predeq_u8_run(dst, stride, sc, tx_sz, tx_type, max_nz, dc_pred);
    if span == 0 {
        return;
    }
    if span <= 16 {
        sc.coeffs16[..16].copy_from_slice(&[0; 16]);
    } else if span <= 64 {
        sc.coeffs16[..64].copy_from_slice(&[0; 64]);
    } else if (nz32.len() + 1) * 4 >= span {
        sc.coeffs16[..span].fill(0);
    } else {
        sc.coeffs16[0] = 0;
        for &w in nz32 {
            sc.coeffs16[(w & 0x3FF) as usize] = 0;
        }
    }
}

#[cfg(feature = "simd")]
pub(super) fn reconstruct_predeq_u8(
    dst: &mut [u8],
    stride: usize,
    nz: &[(u16, i32)],
    sc: &mut TxScratch,
    tx_sz: u8,
    tx_type: u8,
    max_nz: (usize, usize),
) {
    let span = reconstruct_predeq_u8_run(dst, stride, sc, tx_sz, tx_type, max_nz, None);
    if span == 0 {
        return;
    }
    if span <= 16 {
        sc.coeffs16[..16].copy_from_slice(&[0; 16]);
    } else if span <= 64 {
        sc.coeffs16[..64].copy_from_slice(&[0; 64]);
    } else if nz.len() * 4 >= span {
        sc.coeffs16[..span].fill(0);
    } else {
        for &(pos_u, _) in nz {
            sc.coeffs16[usize::from(pos_u) & 1023] = 0;
        }
    }
}

/// AV1 §7.12.3 + §7.13.3 `reconstruct(plane, x, y, txSz)`.
///
/// `nz` holds the sparse non-zero `(pos, quant)` pairs where `pos = i * tw + j`
/// (`tw = min(32, w)`, `th = min(32, h)`).
pub(super) fn reconstruct(
    plane: &mut PlaneMut<'_>,
    nz: &[(u16, i32)],
    sc: &mut TxScratch,
    p: &ReconstructParams,
) {
    if nz.is_empty() {
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = p.simd;

    let txi = usize::from(p.tx_sz);
    let log2_w = usize::from(t::TX_WIDTH_LOG2[txi]);
    let log2_h = usize::from(t::TX_HEIGHT_LOG2[txi]);
    let w = 1usize << log2_w;
    let h = 1usize << log2_h;
    let log2_tw = log2_w.min(5);
    let tw = 1usize << log2_tw;
    let tw_mask = tw - 1;
    let bd = u32::from(p.bit_depth);
    let dq_lim = 1i32 << (7 + bd);
    let col_clamp = (bd + 6).max(16);
    let col_lo = -(1i32 << (col_clamp - 1));
    let col_hi = (1i32 << (col_clamp - 1)) - 1;

    if p.lossless {
        // Lossless is always TX_4X4 WHT with dqDenom = 1 and qm_level = 15.
        let mut blk = [0i32; 16];
        for &(pos_u, qv) in nz {
            if qv != 0 {
                let pos = usize::from(pos_u);
                let q = if pos == 0 { p.dc_q } else { p.ac_q };
                let dq = i64::from(qv) * i64::from(q);
                let mag = (dq.unsigned_abs() & 0xFF_FFFF) as i32;
                let dq2 = if dq < 0 { -mag } else { mag };
                blk[pos] = dq2.clamp(-dq_lim, dq_lim - 1);
            }
        }
        for i in 0..4 {
            let row = &mut blk[i * 4..i * 4 + 4];
            iwht4(row, 2);
            for v in row {
                *v = (*v).clamp(col_lo, col_hi);
            }
        }
        for j in 0..4 {
            let mut col = [blk[j], blk[4 + j], blk[8 + j], blk[12 + j]];
            iwht4(&mut col, 0);
            for (i, &cv) in col.iter().enumerate() {
                let idx = (p.y + i) * p.stride + (p.x + j);
                let cur = i32::from(plane.get(idx));
                plane.set(idx, clip1(cur.saturating_add(cv), p.bit_depth));
            }
        }
        return;
    }

    let dq_shift = tx_dq_shift(p.tx_sz);
    let use_qm = p.using_qmatrix && p.tx_type < IDTX && p.qm_level < 15;
    let qm = if use_qm {
        Some((
            t::quantizer_matrix_slice(usize::from(p.qm_level), usize::from(p.is_chroma)),
            usize::from(t::QM_OFFSET[txi]),
        ))
    } else {
        None
    };
    let rect_scale = log2_w.abs_diff(log2_h) == 1;
    let row_shift = u32::from(t::TRANSFORM_ROW_SHIFT[txi]);
    let row_clamp = bd + 8;

    // Immediate whole-block DC-only `DCT_DCT` fast path (zero scratch touched).
    if !cfg!(target_arch = "wasm32") && nz.len() == 1 && nz[0].0 == 0 && p.tx_type == DCT_DCT {
        let qv = nz[0].1;
        if qv == 0 {
            return;
        }
        let v = dequant_one(0, qv, p, qm, dq_shift, dq_lim, rect_scale);
        let r0 = idct_dc(v, row_clamp);
        let r1 = (round2_i64_wide(i64::from(r0), row_shift) as i32).clamp(col_lo, col_hi);
        let r = (idct_dc(r1, col_clamp) + 8) >> 4;
        add_dc_block(plane, p, w, h, r);
        return;
    }

    let (row_kind, col_kind, flip_ud, flip_lr) = split_tx_type(p.tx_type);

    #[cfg(feature = "simd")]
    if p.simd
        && p.bit_depth == 8
        && let PlaneMut::Eight(dst) = plane
    {
        let mut max_r = 0usize;
        let mut max_c = 0usize;
        if qm.is_none() && (0..=2048).contains(&p.dc_q) && (0..=2048).contains(&p.ac_q) {
            let dc_q = p.dc_q as u32;
            let ac_q = p.ac_q as u32;
            for &(pos_u, qv) in nz {
                let pos = usize::from(pos_u) & 1023;
                let q = if pos == 0 { dc_q } else { ac_q };
                // `|qv| <= 0xFFFFF` and `q <= 2048`, so `u32` multiply cannot overflow.
                let mag = (qv.unsigned_abs().wrapping_mul(q) & 0xFF_FFFF) >> dq_shift;
                let dq2 = if qv < 0 { -(mag as i32) } else { mag as i32 };
                let mut v = dq2.clamp(-32768, 32767);
                if rect_scale {
                    v = (v * 2896 + 2048) >> 12;
                }
                sc.coeffs16[pos] = v as i16;
                max_r = max_r.max(pos >> log2_tw);
                max_c = max_c.max(pos & tw_mask);
            }
        } else {
            for &(pos_u, qv) in nz {
                let pos = usize::from(pos_u) & 1023;
                let v = dequant_one(pos, qv, p, qm, dq_shift, 32768, rect_scale);
                sc.coeffs16[pos] = v as i16;
                max_r = max_r.max(pos >> log2_tw);
                max_c = max_c.max(pos & tw_mask);
            }
        }
        let max_nz_row = max_r + 1;
        let max_nz_col = max_c + 1;
        let span = max_nz_row * tw;
        let start = p.y * p.stride + p.x;
        libimg_simd::av1_inv_tx_2d_add_u8(
            &sc.coeffs16[..span],
            &mut sc.res16,
            &mut dst[start..],
            p.stride,
            libimg_simd::Av1InvTxParams {
                log2_w: log2_w as u8,
                log2_h: log2_h as u8,
                row_kind: to_simd_tx(row_kind),
                col_kind: to_simd_tx(col_kind),
                flip_ud,
                flip_lr,
                row_shift: row_shift as u8,
                max_nz_row: max_nz_row as u8,
                max_nz_col: max_nz_col as u8,
            },
        );
        if span <= 16 {
            sc.coeffs16[..16].copy_from_slice(&[0; 16]);
        } else if span >= 64 && nz.len() * 4 >= span {
            sc.coeffs16[..span].fill(0);
        } else {
            for &(pos_u, _) in nz {
                sc.coeffs16[usize::from(pos_u) & 1023] = 0;
            }
        }
        return;
    }

    #[cfg(feature = "simd")]
    if p.simd
        && matches!(p.bit_depth, 10 | 12)
        && let PlaneMut::High(dst) = plane
    {
        let mut max_r = 0usize;
        let mut max_c = 0usize;
        for &(pos_u, qv) in nz {
            let pos = usize::from(pos_u) & 1023;
            let v = dequant_one(pos, qv, p, qm, dq_shift, dq_lim, rect_scale);
            sc.coeffs[pos] = v;
            max_r = max_r.max(pos >> log2_tw);
            max_c = max_c.max(pos & tw_mask);
        }
        let max_nz_row = max_r + 1;
        let max_nz_col = max_c + 1;
        let span = max_nz_row * tw;
        let start = p.y * p.stride + p.x;
        libimg_simd::av1_inv_tx_2d_add_u16(
            &sc.coeffs[..span],
            &mut sc.res,
            &mut dst[start..],
            p.stride,
            libimg_simd::Av1InvTxParams {
                log2_w: log2_w as u8,
                log2_h: log2_h as u8,
                row_kind: to_simd_tx(row_kind),
                col_kind: to_simd_tx(col_kind),
                flip_ud,
                flip_lr,
                row_shift: row_shift as u8,
                max_nz_row: max_nz_row as u8,
                max_nz_col: max_nz_col as u8,
            },
            p.bit_depth,
        );
        if span <= 16 {
            sc.coeffs[..16].fill(0);
        } else if span >= 64 && nz.len() * 4 >= span {
            sc.coeffs[..span].fill(0);
        } else {
            for &(pos_u, _) in nz {
                sc.coeffs[usize::from(pos_u) & 1023] = 0;
            }
        }
        return;
    }

    // Direct stack `i16` 4x4 / 8x8 / 16x16 `DCT_DCT` fast path for 8-bit (no `sc.coeffs`/`sc.res` traffic).
    #[cfg(not(target_arch = "wasm32"))]
    if p.bit_depth == 8
        && p.tx_type == DCT_DCT
        && qm.is_none()
        && (0..=2048).contains(&p.dc_q)
        && (0..=2048).contains(&p.ac_q)
        && log2_w == log2_h
        && (2..=4).contains(&log2_w)
        && let PlaneMut::Eight(dst) = plane
    {
        let dc_q = p.dc_q as u32;
        let ac_q = p.ac_q as u32;
        let dst_sub = &mut dst[p.y * p.stride + p.x..];
        let deq = |pos: usize, qv: i32| -> i16 {
            let q = if pos == 0 { dc_q } else { ac_q };
            if (qv.wrapping_add(15) as u32) <= 30 {
                return (qv * (q as i32)) as i16;
            }
            let mag = qv.unsigned_abs().wrapping_mul(q) & 0xFF_FFFF;
            let dq2 = if qv < 0 { -(mag as i32) } else { mag as i32 };
            dq2.clamp(-32768, 32767) as i16
        };
        if log2_w == 2 {
            const BR4: [usize; 4] = [0, 2, 1, 3];
            let mut b = [[0i16; 4]; 4];
            for &(pos_u, qv) in nz {
                let pos = usize::from(pos_u) & 15;
                b[BR4[pos & 3]][pos >> 2] = deq(pos, qv);
            }
            bf_r16_x(&mut b, 0, 1, 32, true);
            bf_r16_x(&mut b, 2, 3, 48, false);
            hd_r16_x(&mut b, 0, 3, false);
            hd_r16_x(&mut b, 1, 2, false);
            // `TX_4X4` has `row_shift == 0`; transpose into bit-reversed column order.
            let mut c = [[0i16; 4]; 4];
            for (r, &sr) in BR4.iter().enumerate() {
                for j in 0..4 {
                    c[r][j] = b[j][sr];
                }
            }
            bf_r16_x(&mut c, 0, 1, 32, true);
            bf_r16_x(&mut c, 2, 3, 48, false);
            hd_r16_x(&mut c, 0, 3, false);
            hd_r16_x(&mut c, 1, 2, false);
            for (i, rv) in c.iter().enumerate() {
                let dr = &mut dst_sub[i * p.stride..i * p.stride + 4];
                for k in 0..4 {
                    let r = rv[k].saturating_add(8) >> 4;
                    dr[k] = (i16::from(dr[k]) + r).clamp(0, 255) as u8;
                }
            }
        } else if log2_w == 3 {
            const BR8: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
            let mut b = [[0i16; 8]; 8];
            for &(pos_u, qv) in nz {
                let pos = usize::from(pos_u) & 63;
                b[BR8[pos & 7]][pos >> 3] = deq(pos, qv);
            }
            idct8_r16_x(&mut b);
            // `TX_8X8` has `row_shift == 1`: `(v + 1) >> 1` (exact for all `i16`, incl. `32767`).
            for row in &mut b {
                for v in row.iter_mut() {
                    *v = (*v >> 1) + (*v & 1);
                }
            }
            let t = transpose8x8_i16(&b);
            let mut c = [t[0], t[4], t[2], t[6], t[1], t[5], t[3], t[7]];
            idct8_r16_x(&mut c);
            for (i, rv) in c.iter().enumerate() {
                let dr = &mut dst_sub[i * p.stride..i * p.stride + 8];
                let mut cur = [0u8; 8];
                cur.copy_from_slice(dr);
                for k in 0..8 {
                    let r = rv[k].saturating_add(8) >> 4;
                    cur[k] = (i16::from(cur[k]) + r).clamp(0, 255) as u8;
                }
                dr.copy_from_slice(&cur);
            }
        } else {
            const BR16: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
            let mut bb = [[[0i16; 8]; 16]; 2];
            let mut pos_or = 0usize;
            for &(pos_u, qv) in nz {
                let pos = usize::from(pos_u) & 255;
                pos_or |= pos;
                let r = pos >> 4;
                bb[r >> 3][BR16[pos & 15]][r & 7] = deq(pos, qv);
            }
            let [ref mut b0, ref mut b1] = bb;
            idct16_r16_x(b0);
            // `TX_16X16` has `row_shift == 2`: `(v + 2) >> 2` (exact for all `i16`).
            for row in b0.iter_mut() {
                for v in row.iter_mut() {
                    *v = (*v >> 2) + ((*v >> 1) & 1);
                }
            }
            let has_hi = (pos_or & 0x80) != 0;
            if has_hi {
                idct16_r16_x(b1);
                for row in b1.iter_mut() {
                    for v in row.iter_mut() {
                        *v = (*v >> 2) + ((*v >> 1) & 1);
                    }
                }
            }
            for j0 in [0usize, 8usize] {
                let lo_in = [
                    b0[j0],
                    b0[j0 + 1],
                    b0[j0 + 2],
                    b0[j0 + 3],
                    b0[j0 + 4],
                    b0[j0 + 5],
                    b0[j0 + 6],
                    b0[j0 + 7],
                ];
                let tl = transpose8x8_i16(&lo_in);
                let th = if has_hi {
                    let hi_in = [
                        b1[j0],
                        b1[j0 + 1],
                        b1[j0 + 2],
                        b1[j0 + 3],
                        b1[j0 + 4],
                        b1[j0 + 5],
                        b1[j0 + 6],
                        b1[j0 + 7],
                    ];
                    transpose8x8_i16(&hi_in)
                } else {
                    [[0i16; 8]; 8]
                };
                let mut c = [
                    tl[0], th[0], tl[4], th[4], tl[2], th[2], tl[6], th[6], tl[1], th[1], tl[5],
                    th[5], tl[3], th[3], tl[7], th[7],
                ];
                idct16_r16_x(&mut c);
                for (i, rv) in c.iter().enumerate() {
                    let dr = &mut dst_sub[i * p.stride + j0..i * p.stride + j0 + 8];
                    let mut cur = [0u8; 8];
                    cur.copy_from_slice(dr);
                    for k in 0..8 {
                        let r = rv[k].saturating_add(8) >> 4;
                        cur[k] = (i16::from(cur[k]) + r).clamp(0, 255) as u8;
                    }
                    dr.copy_from_slice(&cur);
                }
            }
        }
        return;
    }

    // Sparse dequantization into `sc.coeffs` (only non-zero entries written and cleared).
    let mut row_nz_len = [0u8; 32];
    let mut max_nz_row = 0usize;
    if p.bit_depth == 8
        && qm.is_none()
        && (0..=2048).contains(&p.dc_q)
        && (0..=2048).contains(&p.ac_q)
    {
        let dc_q = p.dc_q as u32;
        let ac_q = p.ac_q as u32;
        for &(pos_u, qv) in nz {
            if qv == 0 {
                continue;
            }
            let pos = usize::from(pos_u) & 1023;
            let q = if pos == 0 { dc_q } else { ac_q };
            let mag = (qv.unsigned_abs().wrapping_mul(q) & 0xFF_FFFF) >> dq_shift;
            let dq2 = if qv < 0 { -(mag as i32) } else { mag as i32 };
            let mut v = dq2.clamp(-32768, 32767);
            if rect_scale {
                v = (v * 2896 + 2048) >> 12;
            }
            sc.coeffs[pos] = v;
            let i = (pos >> log2_tw) & 31;
            let c = ((pos & tw_mask) + 1) as u8;
            row_nz_len[i] = row_nz_len[i].max(c);
            max_nz_row = max_nz_row.max(i + 1);
        }
    } else {
        for &(pos_u, qv) in nz {
            if qv == 0 {
                continue;
            }
            let pos = usize::from(pos_u);
            let v = dequant_one(pos, qv, p, qm, dq_shift, dq_lim, rect_scale);
            if v != 0 {
                sc.coeffs[pos] = v;
                let i = pos >> log2_tw;
                let c = ((pos & tw_mask) + 1) as u8;
                if c > row_nz_len[i] {
                    row_nz_len[i] = c;
                }
                if i + 1 > max_nz_row {
                    max_nz_row = i + 1;
                }
            }
        }
    }
    if max_nz_row == 0 {
        return;
    }

    if max_nz_row == 1
        && row_nz_len[0] == 1
        && matches!(row_kind, Tx1d::Dct)
        && matches!(col_kind, Tx1d::Dct)
    {
        let v = sc.coeffs[0];
        sc.coeffs[0] = 0;
        let r0 = idct_dc(v, row_clamp);
        let r1 = (round2_i64_wide(i64::from(r0), row_shift) as i32).clamp(col_lo, col_hi);
        let r = (idct_dc(r1, col_clamp) + 8) >> 4;
        add_dc_block(plane, p, w, h, r);
        return;
    }

    // Row transforms stored row-major into `sc.res[0..max_nz_row * w]` (max 32 * 64 = 2048).
    let r16 = row_clamp == 16 && col_clamp == 16;
    // `idct` and `iadst4` always return values in `[-32768, 32767]`; `iadst8`/`iadst16`
    // can emit `+32768` via `iadst_out_perm`'s `-(-32768)` (in-range once
    // `row_shift != 0`), and `iidtx` is unclamped (up to `+-46_343` post-shift).
    let r16_row_clamped = r16
        && (matches!(row_kind, Tx1d::Dct)
            || (matches!(row_kind, Tx1d::Adst) && (row_shift != 0 || log2_w == 2)));
    for (i, &rlen_u) in row_nz_len[..max_nz_row].iter().enumerate() {
        let out_row = &mut sc.res[i * w..(i + 1) * w];
        let rlen = usize::from(rlen_u);
        if rlen == 0 {
            out_row.fill(0);
            continue;
        }
        if r16 && rlen == 1 && matches!(row_kind, Tx1d::Dct) {
            let dc = ((sc.coeffs[i * tw] * 2896 + 2048) >> 12).clamp(-32768, 32767);
            let rv = if row_shift == 0 {
                dc
            } else {
                (dc + (1 << (row_shift - 1))) >> row_shift
            };
            out_row.fill(rv);
            continue;
        }
        out_row[..rlen].copy_from_slice(&sc.coeffs[i * tw..i * tw + rlen]);
        out_row[rlen..w].fill(0);
        inv_1d(out_row, row_kind, log2_w, row_clamp, rlen);
        if r16_row_clamped {
            if row_shift != 0 {
                let rnd = 1i32 << (row_shift - 1);
                for d in out_row.iter_mut() {
                    *d = (*d + rnd) >> row_shift;
                }
            }
        } else if r16 {
            if row_shift != 0 {
                let rnd = 1i32 << (row_shift - 1);
                for d in out_row.iter_mut() {
                    *d = ((*d + rnd) >> row_shift).clamp(-32768, 32767);
                }
            } else {
                for d in out_row.iter_mut() {
                    *d = (*d).clamp(-32768, 32767);
                }
            }
        } else {
            for d in out_row.iter_mut() {
                let rv = round2_i64_wide(i64::from(*d), row_shift) as i32;
                *d = rv.clamp(col_lo, col_hi);
            }
        }
    }
    let span = max_nz_row * tw;
    if span <= 16 {
        sc.coeffs[..16].fill(0);
    } else if span >= 64 && nz.len() * 4 >= span {
        sc.coeffs[..span].fill(0);
    } else {
        for &(pos_u, _) in nz {
            sc.coeffs[usize::from(pos_u) & 1023] = 0;
        }
    }

    // Single non-zero row with DCT column: broadcast one residual row across `h` rows.
    if max_nz_row == 1 && matches!(col_kind, Tx1d::Dct) {
        let mut line = [0i32; 64];
        for (j, &rv) in sc.res[..w].iter().enumerate() {
            let xx = if flip_lr { w - j - 1 } else { j };
            line[xx] = (idct_dc(rv, col_clamp) + 8) >> 4;
        }
        match plane {
            PlaneMut::Eight(dst) => {
                for i in 0..h {
                    let row = &mut dst[(p.y + i) * p.stride + p.x..][..w];
                    for (px, &r) in row.iter_mut().zip(&line[..w]) {
                        *px = (i32::from(*px) + r).clamp(0, 255) as u8;
                    }
                }
            }
            PlaneMut::High(dst) => {
                let max_v = (1i32 << bd) - 1;
                for i in 0..h {
                    let row = &mut dst[(p.y + i) * p.stride + p.x..][..w];
                    for (px, &r) in row.iter_mut().zip(&line[..w]) {
                        *px = (i32::from(*px) + r).clamp(0, max_v) as u16;
                    }
                }
            }
        }
        return;
    }

    // Auto-vectorizable 4/8-lane `i16` DCT column pass for 8-bit `h in {4, 8, 16}`.
    if !cfg!(target_arch = "wasm32")
        && col_clamp == 16
        && matches!(col_kind, Tx1d::Dct)
        && (2..=4).contains(&log2_h)
        && !flip_lr
        && let PlaneMut::Eight(dst) = plane
    {
        let base = p.y * p.stride + p.x;
        let dst_sub = &mut dst[base..];
        if w >= 8 {
            for j0 in (0..w).step_by(8) {
                idct_cols_r16_add_u8::<8>(
                    &sc.res,
                    (w, j0, max_nz_row, log2_h),
                    &mut dst_sub[j0..],
                    p.stride,
                    flip_ud,
                );
            }
        } else {
            idct_cols_r16_add_u8::<4>(
                &sc.res,
                (w, 0, max_nz_row, log2_h),
                dst_sub,
                p.stride,
                flip_ud,
            );
        }
        return;
    }

    // Column transforms, then add to plane.
    let mut line = [0i32; 64];
    for j in 0..w {
        let mut col_nz_len = 0usize;
        for (i, slot) in line[..max_nz_row].iter_mut().enumerate() {
            let v = sc.res[i * w + j];
            *slot = v;
            if v != 0 {
                col_nz_len = i + 1;
            }
        }
        if col_nz_len == 0 {
            continue;
        }
        line[max_nz_row..h].fill(0);
        inv_1d(&mut line[..h], col_kind, log2_h, col_clamp, col_nz_len);
        let xx = if flip_lr { w - j - 1 } else { j };
        let px = p.x + xx;
        match plane {
            PlaneMut::Eight(dst) => {
                for (i, &v) in line[..h].iter().enumerate() {
                    let yy = if flip_ud { h - i - 1 } else { i };
                    let idx = (p.y + yy) * p.stride + px;
                    let r = (v + 8) >> 4;
                    dst[idx] = (i32::from(dst[idx]) + r).clamp(0, 255) as u8;
                }
            }
            PlaneMut::High(dst) => {
                let max_v = (1i32 << bd) - 1;
                for (i, &v) in line[..h].iter().enumerate() {
                    let yy = if flip_ud { h - i - 1 } else { i };
                    let idx = (p.y + yy) * p.stride + px;
                    let r = (v + 8) >> 4;
                    dst[idx] = (i32::from(dst[idx]) + r).clamp(0, max_v) as u16;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straightforward AV1 §7.13.2 8-bit reference that always clamps every row
    /// output to `[-32768, 32767]` after `row_shift`.
    fn reconstruct_ref_u8(dst: &mut [u8], nz: &[(u16, i32)], p: &ReconstructParams) {
        let txi = usize::from(p.tx_sz);
        let log2_w = usize::from(t::TX_WIDTH_LOG2[txi]);
        let log2_h = usize::from(t::TX_HEIGHT_LOG2[txi]);
        let (w, h) = (1usize << log2_w, 1usize << log2_h);
        let (tw, th) = (w.min(32), h.min(32));
        let dq_shift = tx_dq_shift(p.tx_sz);
        let rect_scale = log2_w.abs_diff(log2_h) == 1;
        let row_shift = u32::from(t::TRANSFORM_ROW_SHIFT[txi]);
        let (row_kind, col_kind, flip_ud, flip_lr) = split_tx_type(p.tx_type);
        let mut coeffs = [0i32; 1024];
        for &(pos_u, qv) in nz {
            if qv != 0 {
                let pos = usize::from(pos_u);
                coeffs[pos] = dequant_one(pos, qv, p, None, dq_shift, 32768, rect_scale);
            }
        }
        let mut res = vec![0i32; h * w];
        for i in 0..th {
            let row = &mut res[i * w..(i + 1) * w];
            row[..tw].copy_from_slice(&coeffs[i * tw..(i + 1) * tw]);
            inv_1d(row, row_kind, log2_w, 16, tw);
            for d in row.iter_mut() {
                *d = (round2_i64_wide(i64::from(*d), row_shift) as i32).clamp(-32768, 32767);
            }
        }
        let mut col = [0i32; 64];
        for j in 0..w {
            for (i, slot) in col.iter_mut().enumerate().take(h) {
                *slot = res[i * w + j];
            }
            inv_1d(&mut col[..h], col_kind, log2_h, 16, h);
            let xx = if flip_lr { w - j - 1 } else { j };
            for (i, &v) in col[..h].iter().enumerate() {
                let yy = if flip_ud { h - i - 1 } else { i };
                let idx = (p.y + yy) * p.stride + p.x + xx;
                dst[idx] = (i32::from(dst[idx]) + ((v + 8) >> 4)).clamp(0, 255) as u8;
            }
        }
    }

    fn check_case(tx_sz: u8, tx_type: u8, nz: &[(u16, i32)], label: &str) {
        let txi = usize::from(tx_sz);
        let w = 1usize << usize::from(t::TX_WIDTH_LOG2[txi]);
        let h = 1usize << usize::from(t::TX_HEIGHT_LOG2[txi]);
        let q = 1i32 << tx_dq_shift(tx_sz);
        let make_p = |simd| ReconstructParams {
            x: 0,
            y: 0,
            stride: w,
            tx_sz,
            tx_type,
            bit_depth: 8,
            lossless: false,
            dc_q: q,
            ac_q: q,
            qm_level: 15,
            is_chroma: false,
            using_qmatrix: false,
            simd,
        };
        let mut exp = vec![128u8; w * h];
        reconstruct_ref_u8(&mut exp, nz, &make_p(false));

        let mut got_safe = vec![128u8; w * h];
        let mut sc = TxScratch::new();
        reconstruct(
            &mut PlaneMut::Eight(&mut got_safe),
            nz,
            &mut sc,
            &make_p(false),
        );
        assert_eq!(got_safe, exp, "safe != clamped ref: {label}");

        #[cfg(feature = "simd")]
        {
            let mut got_simd = vec![128u8; w * h];
            reconstruct(
                &mut PlaneMut::Eight(&mut got_simd),
                nz,
                &mut sc,
                &make_p(true),
            );
            assert_eq!(got_safe, got_simd, "safe != simd: {label}");
        }
    }

    #[test]
    fn r16_row_transform_clamps_idtx_and_adst_overflow() {
        // `Tx1d::Idtx` row transforms are unclamped and exceed `i16` post-`row_shift`
        // on TX_4X4, TX_8X4, TX_16X4, and TX_32X16; verify no `i16` wrap in `V_DCT`.
        for &(tx_sz, name) in &[
            (TX_4X4, "TX_4X4"),
            (TX_8X4, "TX_8X4"),
            (TX_16X4, "TX_16X4"),
            (TX_32X16, "TX_32X16"),
        ] {
            let tw = (1usize << usize::from(t::TX_WIDTH_LOG2[usize::from(tx_sz)])).min(32) as u16;
            for &v in &[32767, -32767, -32768] {
                let nz = [(0u16, v), (tw, 1), (tw + 1, -v)];
                check_case(tx_sz, V_DCT, &nz, &format!("{name} V_DCT v={v}"));
            }
        }

        // `TX_4X4` `V_ADST`, `V_FLIPADST`, and `IDTX` (including partial cancellation
        // so an unclamped intermediate `sc.res` changes the final `u8` pixel).
        for &(tx_type, name) in &[
            (V_ADST, "V_ADST"),
            (V_FLIPADST, "V_FLIPADST"),
            (IDTX, "IDTX"),
        ] {
            for &v in &[32767, -32767, -32768] {
                check_case(
                    TX_4X4,
                    tx_type,
                    &[(0, v), (4, -10_000)],
                    &format!("TX_4X4 {name} v={v}"),
                );
                check_case(
                    TX_4X4,
                    tx_type,
                    &[(0, v), (4, 10_000)],
                    &format!("TX_4X4 {name} + v={v}"),
                );
                check_case(
                    TX_4X4,
                    tx_type,
                    &[(0, v), (8, -12_000)],
                    &format!("TX_4X4 {name} r2 v={v}"),
                );
            }
        }

        // `TX_8X4` (`log2_w=3, row_shift=0, rect_scale=true`) `DCT_ADST`: find an
        // input row whose post-`rect_scale` `iadst8` hits `+32768` via
        // `iadst_out_perm`'s `-(-32768)` and assert it clamps to `+32767`.
        let mut hit_32768 = 0usize;
        for mask in 0u32..256 {
            let mut raw = [0i32; 8];
            let mut scaled = [0i32; 8];
            for c in 0..8 {
                let qv = if (mask & (1 << c)) != 0 {
                    -32768
                } else {
                    32767
                };
                raw[c] = qv;
                scaled[c] = (qv * 2896 + 2048) >> 12;
            }
            iadst8(&mut scaled, 16);
            if scaled.contains(&32768) {
                hit_32768 += 1;
                let mut nz = Vec::with_capacity(9);
                for (c, &qv) in raw.iter().enumerate() {
                    nz.push((c as u16, qv));
                }
                nz.push((8, 1)); // force `max_nz_row = 2` -> `idct_cols_r16_add_u8`
                check_case(
                    TX_8X4,
                    DCT_ADST,
                    &nz,
                    &format!("TX_8X4 DCT_ADST mask={mask:#x}"),
                );
            }
        }
        assert!(
            hit_32768 > 0,
            "expected at least one iadst8 input hitting +32768"
        );
    }
}
