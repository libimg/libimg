//! AV1 §7.12 dequantization, §7.13 exact inverse transforms (`DCT`, `ADST`,
//! `IDTX`), exact-transpose forward transforms, reversible lossless `WHT4×4`,
//! and dead-zone quantization with §7.13.2 intermediate-range conformance guard.

use super::super::av1_common::{brev, cos128, round2_i32, round2_i64_wide, sin128};
use super::super::av1_tables as tables;

/// Square transform sizes coded by the encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum TxSize {
    Tx4x4 = 0,
    Tx8x8 = 1,
    Tx16x16 = 2,
    Tx32x32 = 3,
}

impl TxSize {
    #[inline]
    pub(super) const fn from_log2(log2_n: usize) -> Self {
        match log2_n {
            2 => Self::Tx4x4,
            3 => Self::Tx8x8,
            4 => Self::Tx16x16,
            _ => Self::Tx32x32,
        }
    }

    #[inline]
    pub(super) const fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub(super) const fn log2(self) -> usize {
        (self as usize) + 2
    }

    #[inline]
    pub(super) const fn size(self) -> usize {
        1usize << self.log2()
    }

    /// `Transform_Row_Shift[txSz]` (AV1 §7.13.3).
    #[inline]
    const fn row_shift(self) -> u32 {
        match self {
            Self::Tx4x4 => 0,
            Self::Tx8x8 => 1,
            Self::Tx16x16 | Self::Tx32x32 => 2,
        }
    }

    /// `dqDenom` (AV1 §7.12.3).
    #[inline]
    pub(super) const fn dq_denom(self) -> i32 {
        match self {
            Self::Tx32x32 => 2,
            _ => 1,
        }
    }

    /// `Default_Scan_*` for `TX_CLASS_2D` (AV1 §5.11.41).
    #[inline]
    pub(super) fn scan(self) -> &'static [u16] {
        match self {
            Self::Tx4x4 => &tables::DEFAULT_SCAN_4X4,
            Self::Tx8x8 => &tables::DEFAULT_SCAN_8X8,
            Self::Tx16x16 => &tables::DEFAULT_SCAN_16X16,
            Self::Tx32x32 => &tables::DEFAULT_SCAN_32X32,
        }
    }
}

/// Transform types in `TX_SET_INTRA_2` (AV1 §5.11.48, `reduced_tx_set = 1`).
/// All five belong to `TX_CLASS_2D`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TxType {
    DctDct,
    AdstDct,
    DctAdst,
    AdstAdst,
    Idtx,
}

#[derive(Clone, Copy)]
enum Tx1d {
    Dct,
    Adst,
    Idtx,
}

impl TxType {
    /// Index into `Tx_Type_Intra_Inv_Set2 = { IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST }`.
    #[inline]
    pub(super) const fn set2_symbol(self) -> usize {
        match self {
            Self::Idtx => 0,
            Self::DctDct => 1,
            Self::AdstAdst => 2,
            Self::AdstDct => 3,
            Self::DctAdst => 4,
        }
    }

    /// `(col_tx, row_tx)` per AV1 §7.13.3 (`ADST_DCT` = ADST cols, DCT rows).
    #[inline]
    const fn split_1d(self) -> (Tx1d, Tx1d) {
        match self {
            Self::DctDct => (Tx1d::Dct, Tx1d::Dct),
            Self::AdstDct => (Tx1d::Adst, Tx1d::Dct),
            Self::DctAdst => (Tx1d::Dct, Tx1d::Adst),
            Self::AdstAdst => (Tx1d::Adst, Tx1d::Adst),
            Self::Idtx => (Tx1d::Idtx, Tx1d::Idtx),
        }
    }
}

#[inline]
fn round2_i64(x: i64, n: u32) -> i32 {
    round2_i64_wide(x, n) as i32
}

/// Exact integer-reversible 1D forward Walsh-Hadamard transform (inverse of §7.13.2.10).
#[inline]
fn fwht4_1d(t: [i32; 4]) -> [i32; 4] {
    let a1 = t[0] + t[1];
    let d1 = t[3] - t[2];
    let e = (a1 - d1) >> 1;
    let b0 = e - t[1];
    let c0 = e - t[2];
    let a0 = a1 - c0;
    let d0 = d1 + b0;
    [a0, c0, d0, b0]
}

/// Exact lossless 2D forward WHT4×4 producing `Quant[0..16]` directly (for
/// `qindex = 0`, `Dc_Qlookup = Ac_Qlookup = 4`, so `Dequant = Quant * 4` and
/// the decoder's row `iwht4(shift=2)` + col `iwht4(shift=0)` recovers `res`
/// bit-for-bit).
pub(super) fn fwht4x4(res: &[i32; 16], quant: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    for j in 0..4 {
        let col = fwht4_1d([res[j], res[4 + j], res[8 + j], res[12 + j]]);
        tmp[j] = col[0];
        tmp[4 + j] = col[1];
        tmp[8 + j] = col[2];
        tmp[12 + j] = col[3];
    }
    for i in 0..4 {
        let r = i * 4;
        let row = fwht4_1d([tmp[r], tmp[r + 1], tmp[r + 2], tmp[r + 3]]);
        quant[r..r + 4].copy_from_slice(&row);
    }
}

/// Compact butterfly step used symmetrically by inverse (§7.13.2) and
/// exact-transpose forward DCT/ADST.
#[derive(Clone, Copy)]
struct Step {
    a: u8,
    b: u8,
    angle: i16,
    is_rot: bool,
    flip: bool,
}

const fn rot(a: usize, b: usize, angle: i32, flip: bool) -> Step {
    Step {
        a: a as u8,
        b: b as u8,
        angle: angle as i16,
        is_rot: true,
        flip,
    }
}

const fn had(a: usize, b: usize, flip: bool) -> Step {
    Step {
        a: a as u8,
        b: b as u8,
        angle: 0,
        is_rot: false,
        flip,
    }
}

const fn brev_const(num_bits: usize, x: usize) -> usize {
    let mut t = 0usize;
    let mut i = 0usize;
    while i < num_bits {
        t |= ((x >> i) & 1) << (num_bits - 1 - i);
        i += 1;
    }
    t
}

const EMPTY_STEP: Step = Step {
    a: 0,
    b: 0,
    angle: 0,
    is_rot: false,
    flip: false,
};

const fn build_idct_steps<const CAP: usize>(n: usize) -> [Step; CAP] {
    let mut out = [EMPTY_STEP; CAP];
    let mut k = 0usize;
    if n >= 5 {
        let mut i = 0;
        while i < 8 {
            out[k] = rot(
                16 + i,
                31 - i,
                6 + ((brev_const(3, 7 - i) as i32) << 3),
                false,
            );
            k += 1;
            i += 1;
        }
    }
    if n >= 4 {
        let mut i = 0;
        while i < 4 {
            out[k] = rot(
                8 + i,
                15 - i,
                12 + ((brev_const(2, 3 - i) as i32) << 4),
                false,
            );
            k += 1;
            i += 1;
        }
    }
    if n >= 5 {
        let mut i = 0;
        while i < 8 {
            out[k] = had(16 + 2 * i, 17 + 2 * i, (i & 1) != 0);
            k += 1;
            i += 1;
        }
    }
    if n >= 3 {
        let mut i = 0;
        while i < 2 {
            out[k] = rot(4 + i, 7 - i, 56 - 32 * (i as i32), false);
            k += 1;
            i += 1;
        }
    }
    if n >= 4 {
        let mut i = 0;
        while i < 4 {
            out[k] = had(8 + 2 * i, 9 + 2 * i, (i & 1) != 0);
            k += 1;
            i += 1;
        }
    }
    if n >= 5 {
        let mut i = 0;
        while i < 2 {
            let mut j = 0;
            while j < 2 {
                let ang = 24 + ((j as i32) << 6) + (((1 - i) as i32) << 5);
                out[k] = rot(30 - 4 * i - j, 17 + 4 * i + j, ang, true);
                k += 1;
                j += 1;
            }
            i += 1;
        }
    }
    {
        let mut i = 0;
        while i < 2 {
            out[k] = rot(2 * i, 2 * i + 1, 32 + 16 * (i as i32), i == 0);
            k += 1;
            i += 1;
        }
    }
    if n >= 3 {
        let mut i = 0;
        while i < 2 {
            out[k] = had(4 + 2 * i, 5 + 2 * i, i != 0);
            k += 1;
            i += 1;
        }
    }
    if n >= 4 {
        let mut i = 0;
        while i < 2 {
            out[k] = rot(14 - i, 9 + i, 48 + 64 * (i as i32), true);
            k += 1;
            i += 1;
        }
    }
    if n >= 5 {
        let mut i = 0;
        while i < 4 {
            let mut j = 0;
            while j < 2 {
                out[k] = had(16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0);
                k += 1;
                j += 1;
            }
            i += 1;
        }
    }
    {
        let mut i = 0;
        while i < 2 {
            out[k] = had(i, 3 - i, false);
            k += 1;
            i += 1;
        }
    }
    if n >= 3 {
        out[k] = rot(6, 5, 32, true);
        k += 1;
    }
    if n >= 4 {
        let mut i = 0;
        while i < 2 {
            let mut j = 0;
            while j < 2 {
                out[k] = had(8 + 4 * i + j, 11 + 4 * i - j, i != 0);
                k += 1;
                j += 1;
            }
            i += 1;
        }
    }
    if n >= 5 {
        let mut i = 0;
        while i < 4 {
            out[k] = rot(29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, true);
            k += 1;
            i += 1;
        }
    }
    if n >= 3 {
        let mut i = 0;
        while i < 4 {
            out[k] = had(i, 7 - i, false);
            k += 1;
            i += 1;
        }
    }
    if n >= 4 {
        let mut i = 0;
        while i < 2 {
            out[k] = rot(13 - i, 10 + i, 32, true);
            k += 1;
            i += 1;
        }
    }
    if n >= 5 {
        let mut i = 0;
        while i < 2 {
            let mut j = 0;
            while j < 4 {
                out[k] = had(16 + i * 8 + j, 23 + i * 8 - j, i != 0);
                k += 1;
                j += 1;
            }
            i += 1;
        }
    }
    if n >= 4 {
        let mut i = 0;
        while i < 8 {
            out[k] = had(i, 15 - i, false);
            k += 1;
            i += 1;
        }
    }
    if n >= 5 {
        let mut i = 0;
        while i < 4 {
            out[k] = rot(27 - i, 20 + i, 32, true);
            k += 1;
            i += 1;
        }
        let mut i = 0;
        while i < 16 {
            out[k] = had(i, 31 - i, false);
            k += 1;
            i += 1;
        }
    }
    assert!(k == CAP);
    out
}

const IDCT4_STEPS: [Step; 4] = build_idct_steps(2);
const IDCT8_STEPS: [Step; 13] = build_idct_steps(3);
const IDCT16_STEPS: [Step; 37] = build_idct_steps(4);
const IDCT32_STEPS: [Step; 97] = build_idct_steps(5);

const fn build_iadst8_steps() -> [Step; 16] {
    let mut out = [EMPTY_STEP; 16];
    let mut k = 0;
    let mut i = 0;
    while i < 4 {
        out[k] = rot(2 * i, 2 * i + 1, 60 - 16 * (i as i32), true);
        k += 1;
        i += 1;
    }
    i = 0;
    while i < 4 {
        out[k] = had(i, 4 + i, false);
        k += 1;
        i += 1;
    }
    i = 0;
    while i < 2 {
        out[k] = rot(4 + 3 * i, 5 + i, 48 - 32 * (i as i32), true);
        k += 1;
        i += 1;
    }
    i = 0;
    while i < 2 {
        let mut j = 0;
        while j < 2 {
            out[k] = had(4 * j + i, 2 + 4 * j + i, false);
            k += 1;
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < 2 {
        out[k] = rot(2 + 4 * i, 3 + 4 * i, 32, true);
        k += 1;
        i += 1;
    }
    assert!(k == 16);
    out
}

const fn build_iadst16_steps() -> [Step; 44] {
    let mut out = [EMPTY_STEP; 44];
    let mut k = 0;
    let mut i = 0;
    while i < 8 {
        out[k] = rot(2 * i, 2 * i + 1, 62 - 8 * (i as i32), true);
        k += 1;
        i += 1;
    }
    i = 0;
    while i < 8 {
        out[k] = had(i, 8 + i, false);
        k += 1;
        i += 1;
    }
    i = 0;
    while i < 2 {
        out[k] = rot(8 + 2 * i, 9 + 2 * i, 56 - 32 * (i as i32), true);
        k += 1;
        out[k] = rot(13 + 2 * i, 12 + 2 * i, 8 + 32 * (i as i32), true);
        k += 1;
        i += 1;
    }
    i = 0;
    while i < 4 {
        let mut j = 0;
        while j < 2 {
            out[k] = had(8 * j + i, 4 + 8 * j + i, false);
            k += 1;
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < 2 {
        let mut j = 0;
        while j < 2 {
            out[k] = rot(4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * (i as i32), true);
            k += 1;
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < 2 {
        let mut j = 0;
        while j < 4 {
            out[k] = had(4 * j + i, 2 + 4 * j + i, false);
            k += 1;
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < 4 {
        out[k] = rot(2 + 4 * i, 3 + 4 * i, 32, true);
        k += 1;
        i += 1;
    }
    assert!(k == 44);
    out
}

const IADST8_STEPS: [Step; 16] = build_iadst8_steps();
const IADST16_STEPS: [Step; 44] = build_iadst16_steps();

#[inline]
fn dct_steps(log2_n: usize) -> &'static [Step] {
    match log2_n {
        2 => &IDCT4_STEPS,
        3 => &IDCT8_STEPS,
        4 => &IDCT16_STEPS,
        _ => &IDCT32_STEPS,
    }
}

#[inline]
fn run_steps_inv(t: &mut [i32], steps: &[Step], range_bits: u32, overflow: &mut bool) {
    let lo = -(1i32 << (range_bits - 1));
    let hi = (1i32 << (range_bits - 1)) - 1;
    for s in steps {
        let (a, b) = (s.a as usize, s.b as usize);
        if s.is_rot {
            let ang = i32::from(s.angle);
            let c = cos128(ang);
            let sn = sin128(ang);
            let ta = i64::from(t[a]);
            let tb = i64::from(t[b]);
            let x = round2_i64(ta * c - tb * sn, 12);
            let y = round2_i64(ta * sn + tb * c, 12);
            if x < lo || x > hi || y < lo || y > hi {
                *overflow = true;
            }
            if s.flip {
                t[a] = y;
                t[b] = x;
            } else {
                t[a] = x;
                t[b] = y;
            }
        } else {
            let (ia, ib) = if s.flip { (b, a) } else { (a, b) };
            let x = t[ia];
            let y = t[ib];
            t[ia] = (x + y).clamp(lo, hi);
            t[ib] = (x - y).clamp(lo, hi);
        }
    }
}

#[inline]
fn run_steps_fwd(t: &mut [i32], steps: &[Step]) {
    for s in steps.iter().rev() {
        let (a, b) = (s.a as usize, s.b as usize);
        if s.is_rot {
            let (ta, tb) = if s.flip {
                (i64::from(t[b]), i64::from(t[a]))
            } else {
                (i64::from(t[a]), i64::from(t[b]))
            };
            let ang = -i32::from(s.angle);
            let c = cos128(ang);
            let sn = sin128(ang);
            t[a] = round2_i64(ta * c - tb * sn, 12);
            t[b] = round2_i64(ta * sn + tb * c, 12);
        } else {
            let (ia, ib) = if s.flip { (b, a) } else { (a, b) };
            let x = t[ia];
            let y = t[ib];
            t[ia] = x + y;
            t[ib] = x - y;
        }
    }
}

#[inline]
fn adst_out_idx(log2_n: usize, i: usize) -> usize {
    let a = (i >> 3) & 1;
    let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
    let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
    let d = (i & 1) ^ ((i >> 1) & 1);
    ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - log2_n)
}

const SINPI_1_9: i64 = 1321;
const SINPI_2_9: i64 = 2482;
const SINPI_3_9: i64 = 3344;
const SINPI_4_9: i64 = 3803;

#[inline]
fn in_signed_bits(v: i64, bits: u32) -> bool {
    let lim = 1i64 << (bits - 1);
    v >= -lim && v < lim
}

fn iadst4(t: &mut [i32], range_bits: u32, overflow: &mut bool) {
    let (t0, t1, t2, t3) = (
        i64::from(t[0]),
        i64::from(t[1]),
        i64::from(t[2]),
        i64::from(t[3]),
    );
    let r12 = range_bits + 12;
    let s0a = SINPI_1_9 * t0;
    let s1a = SINPI_2_9 * t0;
    let s3 = SINPI_3_9 * t1;
    let s3a = SINPI_4_9 * t2;
    let s4 = SINPI_1_9 * t2;
    let s5 = SINPI_2_9 * t3;
    let s6 = SINPI_4_9 * t3;
    let a7 = t0 - t2;
    let b7 = a7 + t3;
    let s0b = s0a + s3a;
    let s1b = s1a - s4;
    let s2 = SINPI_3_9 * b7;
    let s0 = s0b + s5;
    let s1 = s1b - s6;
    let x0 = s0 + s3;
    let x1 = s1 + s3;
    let x2 = s2;
    let x3a = s0 + s1;
    let x3 = x3a - s3;
    if !in_signed_bits(a7, range_bits + 1)
        || !in_signed_bits(b7, range_bits)
        || [
            s0a, s1a, s3, s3a, s4, s5, s6, s0b, s1b, s2, s0, s1, x0, x1, x3a, x3,
        ]
        .iter()
        .any(|&v| !in_signed_bits(v, r12))
    {
        *overflow = true;
    }
    t[0] = round2_i64(x0, 12);
    t[1] = round2_i64(x1, 12);
    t[2] = round2_i64(x2, 12);
    t[3] = round2_i64(x3, 12);
}

fn fadst4(t: &mut [i32]) {
    let (x0, x1, x2, x3) = (
        i64::from(t[0]),
        i64::from(t[1]),
        i64::from(t[2]),
        i64::from(t[3]),
    );
    let s0 = x0 + x3;
    let s1 = x1 + x3;
    let s3 = x0 + x1 - x3;
    t[0] = round2_i64(SINPI_1_9 * s0 + SINPI_2_9 * s1 + SINPI_3_9 * x2, 12);
    t[1] = round2_i64(SINPI_3_9 * s3, 12);
    t[2] = round2_i64(SINPI_4_9 * s0 - SINPI_1_9 * s1 - SINPI_3_9 * x2, 12);
    t[3] = round2_i64(SINPI_2_9 * s0 - SINPI_4_9 * s1 + SINPI_3_9 * x2, 12);
}

fn idtx_1d(t: &mut [i32], log2_n: usize) {
    let n = 1usize << log2_n;
    match log2_n {
        2 => {
            for v in &mut t[..n] {
                *v = round2_i64(i64::from(*v) * 5793, 12);
            }
        }
        3 => {
            for v in &mut t[..n] {
                *v *= 2;
            }
        }
        4 => {
            for v in &mut t[..n] {
                *v = round2_i64(i64::from(*v) * 11_586, 12);
            }
        }
        _ => {
            for v in &mut t[..n] {
                *v *= 4;
            }
        }
    }
}

fn inv_1d(t: &mut [i32], kind: Tx1d, log2_n: usize, range_bits: u32, overflow: &mut bool) {
    let n = 1usize << log2_n;
    match kind {
        Tx1d::Dct => {
            let mut cp = [0i32; 32];
            cp[..n].copy_from_slice(&t[..n]);
            for (i, slot) in t[..n].iter_mut().enumerate() {
                *slot = cp[brev(log2_n, i)];
            }
            run_steps_inv(t, dct_steps(log2_n), range_bits, overflow);
        }
        Tx1d::Adst => {
            if log2_n == 2 {
                iadst4(t, range_bits, overflow);
                return;
            }
            let mut cp = [0i32; 16];
            cp[..n].copy_from_slice(&t[..n]);
            for (i, slot) in t[..n].iter_mut().enumerate() {
                let idx = if (i & 1) != 0 { i - 1 } else { n - i - 1 };
                *slot = cp[idx];
            }
            let steps = if log2_n == 3 {
                &IADST8_STEPS[..]
            } else {
                &IADST16_STEPS[..]
            };
            run_steps_inv(t, steps, range_bits, overflow);
            cp[..n].copy_from_slice(&t[..n]);
            for (i, slot) in t[..n].iter_mut().enumerate() {
                let v = cp[adst_out_idx(log2_n, i)];
                *slot = if (i & 1) != 0 { -v } else { v };
            }
        }
        Tx1d::Idtx => idtx_1d(t, log2_n),
    }
}

fn fwd_1d(t: &mut [i32], kind: Tx1d, log2_n: usize) {
    let n = 1usize << log2_n;
    match kind {
        Tx1d::Dct => {
            run_steps_fwd(t, dct_steps(log2_n));
            let mut cp = [0i32; 32];
            cp[..n].copy_from_slice(&t[..n]);
            for (i, slot) in t[..n].iter_mut().enumerate() {
                *slot = cp[brev(log2_n, i)];
            }
        }
        Tx1d::Adst => {
            if log2_n == 2 {
                fadst4(t);
                return;
            }
            let mut cp = [0i32; 16];
            for (i, &v) in t[..n].iter().enumerate() {
                cp[adst_out_idx(log2_n, i)] = if (i & 1) != 0 { -v } else { v };
            }
            let steps = if log2_n == 3 {
                &IADST8_STEPS[..]
            } else {
                &IADST16_STEPS[..]
            };
            run_steps_fwd(&mut cp[..n], steps);
            for (i, &v) in cp[..n].iter().enumerate() {
                let idx = if (i & 1) != 0 { i - 1 } else { n - i - 1 };
                t[idx] = v;
            }
        }
        Tx1d::Idtx => idtx_1d(t, log2_n),
    }
}

/// Forward 2D transform outputting coefficients in AV1 `Dequant` scale
/// (`inv_tx_2d(coeff) ≈ res`).
pub(super) fn fwd_tx_2d(
    res: &[i32],
    coeff: &mut [i32],
    tx_sz: TxSize,
    tx_type: TxType,
    bit_depth: u8,
) {
    let log2_n = tx_sz.log2();
    let n = 1usize << log2_n;
    let (col_tx, row_tx) = tx_type.split_1d();
    // Net exponent: row_shift + 4 - (2 * log2_n - 2). With pre-shift << 2:
    // total right shift = 2 - net = {0, 1, 2, 4} for 4/8/16/32.
    let (mid_shift, post_shift) = match tx_sz {
        TxSize::Tx4x4 => (0u32, 0u32),
        TxSize::Tx8x8 => (1, 0),
        TxSize::Tx16x16 => (2, 0),
        TxSize::Tx32x32 => (2, 2),
    };
    let mut line = [0i32; 32];
    for j in 0..n {
        for i in 0..n {
            line[i] = res[i * n + j] << 2;
        }
        fwd_1d(&mut line[..n], col_tx, log2_n);
        for i in 0..n {
            coeff[i * n + j] = round2_i32(line[i], mid_shift);
        }
    }
    let dq_lim = 1i32 << (7 + u32::from(bit_depth));
    for i in 0..n {
        let row = &mut coeff[i * n..(i + 1) * n];
        line[..n].copy_from_slice(row);
        fwd_1d(&mut line[..n], row_tx, log2_n);
        for j in 0..n {
            row[j] = round2_i32(line[j], post_shift).clamp(-dq_lim, dq_lim - 1);
        }
    }
}

/// Exact AV1 §7.13.3 2D inverse transform. Returns `true` iff every
/// intermediate butterfly / `iadst4` value satisfied the normative signed
/// bit-width conformance requirement.
fn inv_tx_2d_checked(
    dequant: &[i32],
    res_out: &mut [i32],
    tx_sz: TxSize,
    tx_type: TxType,
    bit_depth: u8,
) -> bool {
    let log2_n = tx_sz.log2();
    let n = 1usize << log2_n;
    let (col_tx, row_tx) = tx_type.split_1d();
    let row_shift = tx_sz.row_shift();
    let row_r = u32::from(bit_depth) + 8;
    let col_r = (u32::from(bit_depth) + 6).max(16);
    let col_lo = -(1i32 << (col_r - 1));
    let col_hi = (1i32 << (col_r - 1)) - 1;
    let mut overflow = false;
    let mut line = [0i32; 32];

    for i in 0..n {
        let src = &dequant[i * n..(i + 1) * n];
        let dst = &mut res_out[i * n..(i + 1) * n];
        if src.iter().all(|&v| v == 0) {
            dst.fill(0);
            continue;
        }
        line[..n].copy_from_slice(src);
        inv_1d(&mut line[..n], row_tx, log2_n, row_r, &mut overflow);
        for j in 0..n {
            dst[j] = round2_i32(line[j], row_shift).clamp(col_lo, col_hi);
        }
    }

    for j in 0..n {
        for i in 0..n {
            line[i] = res_out[i * n + j];
        }
        inv_1d(&mut line[..n], col_tx, log2_n, col_r, &mut overflow);
        for i in 0..n {
            res_out[i * n + j] = round2_i32(line[i], 4);
        }
    }
    !overflow
}

/// Quantization step parameters for a single lossy frame (`DeltaQ* = 0`).
#[derive(Clone, Copy)]
pub(super) struct QuantParams {
    pub(super) dc_q: i32,
    pub(super) ac_q: i32,
    pub(super) bit_depth: u8,
}

impl QuantParams {
    pub(super) fn new(base_q_idx: u8, bit_depth: u8) -> Self {
        let bd_idx = usize::from(bit_depth > 8);
        let qi = usize::from(base_q_idx);
        Self {
            dc_q: i32::from(tables::DC_QLOOKUP[bd_idx][qi]),
            ac_q: i32::from(tables::AC_QLOOKUP[bd_idx][qi]),
            bit_depth,
        }
    }
}

/// Quantize `coeff` (in `Dequant` scale) into `quant` and compute `eob`
/// (`0..=n*n`). `round_num_dc` and `round_num_ac` are rounding offsets out of 8
/// (e.g. `4` = nearest, `3` = gentle dead-zone, `0` = truncate).
pub(super) fn quantize_block(
    coeff: &[i32],
    quant: &mut [i32],
    tx_sz: TxSize,
    qp: QuantParams,
    round_num_dc: i32,
    round_num_ac: i32,
) -> usize {
    let n = tx_sz.size();
    let count = n * n;
    let denom = tx_sz.dq_denom();
    let dq_hi = (1i32 << (7 + u32::from(qp.bit_depth))) - 1;
    let max_prod = (dq_hi * denom).min(0x00FF_FFFF);
    let max_q_dc = (max_prod / qp.dc_q).min(0x000F_FFFF);
    let max_q_ac = (max_prod / qp.ac_q).min(0x000F_FFFF);
    let dc_bias = (qp.dc_q * round_num_dc) >> 3;
    let ac_bias = (qp.ac_q * round_num_ac) >> 3;

    let c0 = coeff[0];
    let a0 = c0.abs() * denom;
    let q0 = ((a0 + dc_bias) / qp.dc_q).min(max_q_dc);
    quant[0] = if c0 < 0 { -q0 } else { q0 };

    for i in 1..count {
        let c = coeff[i];
        let a = c.abs() * denom;
        let q = ((a + ac_bias) / qp.ac_q).min(max_q_ac);
        quant[i] = if c < 0 { -q } else { q };
    }

    compute_eob(quant, tx_sz.scan())
}

/// Compute `eob` (1 + highest scan index with a non-zero coefficient, or 0).
#[inline]
pub(super) fn compute_eob(quant: &[i32], scan: &[u16]) -> usize {
    for (idx, &pos) in scan.iter().enumerate().rev() {
        if quant[usize::from(pos)] != 0 {
            return idx + 1;
        }
    }
    0
}

/// Exact AV1 §7.12.3 dequantization into `dequant[..n*n]`.
fn dequantize_block(quant: &[i32], dequant: &mut [i32], tx_sz: TxSize, qp: QuantParams) {
    let count = tx_sz.size() * tx_sz.size();
    let denom = tx_sz.dq_denom();
    let dq_lim = 1i32 << (7 + u32::from(qp.bit_depth));
    for i in 0..count {
        let qv = quant[i];
        if qv == 0 {
            dequant[i] = 0;
            continue;
        }
        let step = if i == 0 { qp.dc_q } else { qp.ac_q };
        let dq = i64::from(qv) * i64::from(step);
        let mag = ((dq.unsigned_abs() as i32) & 0x00FF_FFFF) / denom;
        let dq2 = if dq < 0 { -mag } else { mag };
        dequant[i] = dq2.clamp(-dq_lim, dq_lim - 1);
    }
}

/// Forward-transform, quantize, dequantize, and inverse-transform a lossy
/// residual block, guaranteeing §7.13.2 intermediate-range conformance.
/// Returns `eob`; when `eob == 0`, `res_io` is left unused (caller keeps `pred`).
#[cfg(target_arch = "wasm32")]
pub(super) fn transform_quant_reconstruct(
    res_io: &mut [i32],
    quant: &mut [i32],
    scratch: &mut [i32],
    tx_sz: TxSize,
    tx_type: TxType,
    qp: QuantParams,
) -> usize {
    let count = tx_sz.size() * tx_sz.size();
    fwd_tx_2d(res_io, scratch, tx_sz, tx_type, qp.bit_depth);
    let mut eob = quantize_block(scratch, quant, tx_sz, qp, 4, 3);
    if eob == 0 {
        return 0;
    }
    let mut dq = [0i32; 1024];
    dequantize_block(quant, &mut dq[..count], tx_sz, qp);
    if inv_tx_2d_checked(&dq[..count], res_io, tx_sz, tx_type, qp.bit_depth) {
        return eob;
    }
    // Rare extreme-amplitude quantization overshoot: retry with truncation,
    // then halve quantized magnitudes until every butterfly fits in `r` bits.
    eob = quantize_block(scratch, quant, tx_sz, qp, 0, 0);
    while eob > 0 {
        dequantize_block(quant, &mut dq[..count], tx_sz, qp);
        if inv_tx_2d_checked(&dq[..count], res_io, tx_sz, tx_type, qp.bit_depth) {
            return eob;
        }
        for v in &mut quant[..count] {
            *v /= 2;
        }
        eob = compute_eob(quant, tx_sz.scan());
    }
    0
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
const fn build_iscan<const N: usize>(scan: &[u16; N]) -> [u16; N] {
    let mut out = [0u16; N];
    let mut i = 0usize;
    while i < N {
        out[scan[i] as usize] = i as u16;
        i += 1;
    }
    out
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
const ISCAN_4X4: [u16; 16] = build_iscan(&tables::DEFAULT_SCAN_4X4);
#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
const ISCAN_8X8: [u16; 64] = build_iscan(&tables::DEFAULT_SCAN_8X8);
#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
const ISCAN_16X16: [u16; 256] = build_iscan(&tables::DEFAULT_SCAN_16X16);
#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
const ISCAN_32X32: [u16; 1024] = build_iscan(&tables::DEFAULT_SCAN_32X32);

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline]
const fn to_simd_tx1d(k: Tx1d) -> libimg_simd::Av1Tx1d {
    match k {
        Tx1d::Dct => libimg_simd::Av1Tx1d::Dct,
        Tx1d::Adst => libimg_simd::Av1Tx1d::Adst,
        Tx1d::Idtx => libimg_simd::Av1Tx1d::Idtx,
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn dequantize_block_sparse(
    quant: &[i32],
    dequant: &mut [i32],
    tx_sz: TxSize,
    qp: QuantParams,
    eob: usize,
) {
    let count = tx_sz.size() * tx_sz.size();
    if eob * 2 >= count {
        dequantize_block(quant, dequant, tx_sz, qp);
        return;
    }
    dequant[..count].fill(0);
    let denom = tx_sz.dq_denom();
    let dq_lim = 1i32 << (7 + u32::from(qp.bit_depth));
    let scan = tx_sz.scan();
    for &pos in &scan[..eob] {
        let i = usize::from(pos);
        let qv = quant[i];
        if qv == 0 {
            continue;
        }
        let step = if i == 0 { qp.dc_q } else { qp.ac_q };
        let dq = i64::from(qv) * i64::from(step);
        let mag = ((dq.unsigned_abs() as i32) & 0x00FF_FFFF) / denom;
        let dq2 = if dq < 0 { -mag } else { mag };
        dequant[i] = dq2.clamp(-dq_lim, dq_lim - 1);
    }
}

/// Transform/quantization request for [`transform_quant_reconstruct_fast`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub(super) struct TxBlockCfg {
    pub(super) tx_sz: TxSize,
    pub(super) tx_type: TxType,
    pub(super) qp: QuantParams,
    pub(super) use_simd: bool,
}

/// Non-`wasm32` forward-transform, quantize, dequantize, and §7.13.2-checked
/// inverse-transform reusing caller-supplied `dq` scratch and optionally
/// dispatching to bit-exact `libimg-simd` kernels.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn transform_quant_reconstruct_fast(
    res_io: &mut [i32],
    quant: &mut [i32],
    scratch: &mut [i32],
    dq: &mut [i32],
    cfg: TxBlockCfg,
) -> usize {
    let TxBlockCfg {
        tx_sz,
        tx_type,
        qp,
        use_simd,
    } = cfg;
    let count = tx_sz.size() * tx_sz.size();
    #[cfg(feature = "simd")]
    if use_simd {
        let ln = tx_sz.log2() as u8;
        let (ck, rk) = tx_type.split_1d();
        let (sck, srk) = (to_simd_tx1d(ck), to_simd_tx1d(rk));
        let iscan: &[u16] = match tx_sz {
            TxSize::Tx4x4 => &ISCAN_4X4,
            TxSize::Tx8x8 => &ISCAN_8X8,
            TxSize::Tx16x16 => &ISCAN_16X16,
            TxSize::Tx32x32 => &ISCAN_32X32,
        };
        libimg_simd::av1_fwd_tx_2d(res_io, scratch, ln, sck, srk, qp.bit_depth);
        let sqp = libimg_simd::Av1QuantParams {
            dc_q: qp.dc_q,
            ac_q: qp.ac_q,
            dq_denom: tx_sz.dq_denom(),
            bit_depth: qp.bit_depth,
            round_num_dc: 4,
            round_num_ac: 3,
        };
        let mut eob = libimg_simd::av1_quantize_block(scratch, quant, iscan, &sqp);
        if eob == 0 {
            return 0;
        }
        dequantize_block_sparse(quant, &mut dq[..count], tx_sz, qp, eob);
        if libimg_simd::av1_inv_tx_2d_checked(&dq[..count], res_io, ln, sck, srk, qp.bit_depth) {
            return eob;
        }
        let sqp0 = libimg_simd::Av1QuantParams {
            round_num_dc: 0,
            round_num_ac: 0,
            ..sqp
        };
        eob = libimg_simd::av1_quantize_block(scratch, quant, iscan, &sqp0);
        while eob > 0 {
            dequantize_block_sparse(quant, &mut dq[..count], tx_sz, qp, eob);
            if libimg_simd::av1_inv_tx_2d_checked(&dq[..count], res_io, ln, sck, srk, qp.bit_depth)
            {
                return eob;
            }
            for v in &mut quant[..count] {
                *v /= 2;
            }
            eob = compute_eob(quant, tx_sz.scan());
        }
        return 0;
    }
    let _ = use_simd;
    fwd_tx_2d(res_io, scratch, tx_sz, tx_type, qp.bit_depth);
    let mut eob = quantize_block(scratch, quant, tx_sz, qp, 4, 3);
    if eob == 0 {
        return 0;
    }
    dequantize_block_sparse(quant, &mut dq[..count], tx_sz, qp, eob);
    if inv_tx_2d_checked(&dq[..count], res_io, tx_sz, tx_type, qp.bit_depth) {
        return eob;
    }
    eob = quantize_block(scratch, quant, tx_sz, qp, 0, 0);
    while eob > 0 {
        dequantize_block_sparse(quant, &mut dq[..count], tx_sz, qp, eob);
        if inv_tx_2d_checked(&dq[..count], res_io, tx_sz, tx_type, qp.bit_depth) {
            return eob;
        }
        for v in &mut quant[..count] {
            *v /= 2;
        }
        eob = compute_eob(quant, tx_sz.scan());
    }
    0
}

#[cfg(test)]
mod tests;
