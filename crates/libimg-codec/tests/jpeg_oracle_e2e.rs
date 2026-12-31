#![cfg(feature = "jpeg")]

//! Public-API end-to-end ITU-T T.81 / JFIF (T.871) / Adobe APP14 / ICC.1 Annex B.4
//! JPEG conformance and differential oracle suite against `zune-jpeg 0.5`,
//! `image 0.25`, and an exact `f64` ITU-T T.81 Annex A.3.3 reference IDCT.
//!
//! Strictly exercises `libimg-codec`'s public API (no internal unit tests).

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::sync::Arc;

use image::{ExtendedColorType, ImageEncoder, ImageFormat};
use libimg_codec::{
    CodecFormat, ContainerKind, GainMap, GainMapImageFormat, GainMapKind, JPEG_ICC_MAX_CHUNK_BYTES,
    JpegMetadata, PreflightedBytes, build_minimal_exif_orientation, check_container_preflight,
    decode_auto, decode_jpeg, embed_jpeg_metadata, sniff_container,
};
use libimg_core::{BudgetKind, ImgError, Orientation, PixelFormat, ResourceBudget};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder as ZuneJpegDecoder;

// ITU-T T.81 Figure A.6 zigzag -> natural-order index.
#[rustfmt::skip]
const ZIGZAG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

// ITU-T T.81 Table K.1 & K.2 quantization tables (natural order).
#[rustfmt::skip]
const Q_LUMA: [u16; 64] = [
    16,  11,  10,  16,  24,  40,  51,  61,
    12,  12,  14,  19,  26,  58,  60,  55,
    14,  13,  16,  24,  40,  57,  69,  56,
    14,  17,  22,  29,  51,  87,  80,  62,
    18,  22,  37,  56,  68, 109, 103,  77,
    24,  35,  55,  64,  81, 104, 113,  92,
    49,  64,  78,  87, 103, 121, 120, 101,
    72,  92,  95,  98, 112, 100, 103,  99,
];

#[rustfmt::skip]
const Q_CHROMA: [u16; 64] = [
    17,  18,  24,  47,  99,  99,  99,  99,
    18,  21,  26,  66,  99,  99,  99,  99,
    24,  26,  56,  99,  99,  99,  99,  99,
    47,  66,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
];

// ITU-T T.81 Annex K.3 luminance DC & AC Huffman tables.
const STD_DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const STD_DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const STD_AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
#[rustfmt::skip]
const STD_AC_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
    0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
    0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
    0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
    0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

#[derive(Clone)]
struct EncHuff {
    bits: [u8; 16],
    vals: Vec<u8>,
    lut: [(u8, u16); 256],
}

impl EncHuff {
    fn new(bits: [u8; 16], vals: Vec<u8>) -> Self {
        let mut lut = [(0u8, 0u16); 256];
        let mut code = 0u32;
        let mut idx = 0usize;
        for (i, &c) in bits.iter().enumerate() {
            let len = (i + 1) as u8;
            for _ in 0..c {
                lut[usize::from(vals[idx])] = (len, code as u16);
                code += 1;
                idx += 1;
            }
            assert!(code <= (1u32 << len), "oversubscribed test Huffman table");
            code <<= 1;
        }
        assert_eq!(idx, vals.len());
        Self { bits, vals, lut }
    }

    fn std_dc() -> Self {
        Self::new(STD_DC_BITS, STD_DC_VALS.to_vec())
    }

    fn std_ac() -> Self {
        Self::new(STD_AC_BITS, STD_AC_VALS.to_vec())
    }

    /// Progressive AC table covering all 162 Annex K AC symbols PLUS `EOB1..=EOB14`
    /// (`0x10, 0x20, ..., 0xE0`), 176 symbols total, with valid canonical codes
    /// (all length 8: 176 < 255, leaving the all-ones prefix unused).
    fn prog_ac_all_eob() -> Self {
        let mut vals = Vec::with_capacity(176);
        vals.extend_from_slice(&STD_AC_VALS);
        for n in 1u8..=14 {
            vals.push(n << 4);
        }
        let mut bits = [0u8; 16];
        bits[7] = vals.len() as u8; // 176 symbols of length 8
        Self::new(bits, vals)
    }

    /// Fixed-length 9-bit table covering `0x00..=0xFE` (255 symbols, including
    /// `size = 11..=15` and `EOB0..=EOB14`), leaving all-ones unused.
    fn full_9bit() -> Self {
        let vals: Vec<u8> = (0u8..=254).collect();
        let mut bits = [0u8; 16];
        bits[8] = 255;
        Self::new(bits, vals)
    }

    fn code(&self, sym: u8) -> (u8, u16) {
        let (len, code) = self.lut[usize::from(sym)];
        assert!(
            len > 0,
            "symbol 0x{sym:02X} missing from test Huffman table"
        );
        (len, code)
    }
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, val: u32, n: u8) {
        if n == 0 {
            return;
        }
        let mask = (1u64 << n) - 1;
        self.buf = (self.buf << n) | (u64::from(val) & mask);
        self.bits += u32::from(n);
        while self.bits >= 8 {
            self.bits -= 8;
            let b = ((self.buf >> self.bits) & 0xFF) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    fn write_sym(&mut self, h: &EncHuff, sym: u8) {
        let (len, code) = h.code(sym);
        self.write_bits(u32::from(code), len);
    }

    fn flush_pad_ones(&mut self) {
        if self.bits > 0 {
            let pad = (8 - self.bits) as u8;
            self.write_bits((1u32 << pad) - 1, pad);
        }
    }

    fn emit_rst(&mut self, rst_idx: u8, extra_ff: usize) {
        self.flush_pad_ones();
        for _ in 0..=extra_ff {
            self.out.push(0xFF);
        }
        self.out.push(0xD0 + (rst_idx & 7));
    }

    fn finish(mut self) -> Vec<u8> {
        self.flush_pad_ones();
        self.out
    }
}

fn coeff_cat_bits(v: i32) -> (u8, u32) {
    if v == 0 {
        return (0, 0);
    }
    let abs = v.unsigned_abs();
    let s = (32 - abs.leading_zeros()) as u8;
    let bits = if v > 0 {
        abs
    } else {
        (v - 1) as u32 & ((1u32 << s) - 1)
    };
    (s, bits)
}

fn push_marker_seg(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.push(0xFF);
    out.push(marker);
    let len = u16::try_from(payload.len() + 2).expect("segment fits u16");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(payload);
}

fn push_jfif(out: &mut Vec<u8>) {
    push_marker_seg(out, 0xE0, b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00");
}

fn push_adobe_app14(out: &mut Vec<u8>, transform: u8) {
    let mut pl = Vec::from(&b"Adobe\x00\x64\x00\x00\x00\x00"[..]);
    pl.push(transform);
    push_marker_seg(out, 0xEE, &pl);
}

fn push_dqt_multi(out: &mut Vec<u8>, tables: &[(u8, bool, &[u16; 64])]) {
    let mut pl = Vec::new();
    for &(tq, is_16bit, nat) in tables {
        let pq = if is_16bit { 1u8 } else { 0u8 };
        pl.push((pq << 4) | tq);
        for &zi in &ZIGZAG {
            let v = nat[zi];
            if is_16bit {
                pl.extend_from_slice(&v.to_be_bytes());
            } else {
                pl.push(u8::try_from(v).expect("8-bit DQT entry"));
            }
        }
    }
    push_marker_seg(out, 0xDB, &pl);
}

fn push_dht_multi(out: &mut Vec<u8>, tables: &[(u8, u8, &EncHuff)]) {
    let mut pl = Vec::new();
    for &(tc, th, h) in tables {
        pl.push((tc << 4) | th);
        pl.extend_from_slice(&h.bits);
        pl.extend_from_slice(&h.vals);
    }
    push_marker_seg(out, 0xC4, &pl);
}

fn push_dri(out: &mut Vec<u8>, interval: u16) {
    push_marker_seg(out, 0xDD, &interval.to_be_bytes());
}

#[derive(Clone, Copy)]
struct CompSpec {
    id: u8,
    h: u8,
    v: u8,
    qt: u8,
}

fn push_sof(out: &mut Vec<u8>, marker: u8, precision: u8, w: u16, h: u16, comps: &[CompSpec]) {
    let mut pl = Vec::with_capacity(6 + 3 * comps.len());
    pl.push(precision);
    pl.extend_from_slice(&h.to_be_bytes());
    pl.extend_from_slice(&w.to_be_bytes());
    pl.push(comps.len() as u8);
    for c in comps {
        pl.push(c.id);
        pl.push((c.h << 4) | c.v);
        pl.push(c.qt);
    }
    push_marker_seg(out, marker, &pl);
}

fn push_sos_hdr(out: &mut Vec<u8>, scan_comps: &[(u8, u8, u8)], ss: u8, se: u8, ah: u8, al: u8) {
    let mut pl = Vec::with_capacity(4 + 2 * scan_comps.len());
    pl.push(scan_comps.len() as u8);
    for &(cid, td, ta) in scan_comps {
        pl.push(cid);
        pl.push((td << 4) | ta);
    }
    pl.push(ss);
    pl.push(se);
    pl.push((ah << 4) | al);
    push_marker_seg(out, 0xDA, &pl);
}

fn encode_block_seq(
    bw: &mut BitWriter,
    dc_h: &EncHuff,
    ac_h: &EncHuff,
    blk_nat: &[i16; 64],
    dc_pred: &mut i32,
) {
    let dc = i32::from(blk_nat[0]);
    let (s, bits) = coeff_cat_bits(dc - *dc_pred);
    *dc_pred = dc;
    bw.write_sym(dc_h, s);
    bw.write_bits(bits, s);

    let mut run = 0u8;
    for &zi in &ZIGZAG[1..] {
        let v = i32::from(blk_nat[zi]);
        if v == 0 {
            run += 1;
        } else {
            while run >= 16 {
                bw.write_sym(ac_h, 0xF0);
                run -= 16;
            }
            let (cs, cb) = coeff_cat_bits(v);
            bw.write_sym(ac_h, (run << 4) | cs);
            bw.write_bits(cb, cs);
            run = 0;
        }
    }
    if run > 0 {
        bw.write_sym(ac_h, 0x00);
    }
}

fn emit_eobrun(bw: &mut BitWriter, ac_h: &EncHuff, eobrun: &mut u32, corr_bits: &mut Vec<u32>) {
    if *eobrun == 0 {
        return;
    }
    let r = *eobrun;
    assert!((1..=32_767).contains(&r));
    let n = (31 - r.leading_zeros()) as u8;
    bw.write_sym(ac_h, n << 4);
    if n > 0 {
        bw.write_bits(r - (1u32 << n), n);
    }
    for &b in corr_bits.iter() {
        bw.write_bits(b, 1);
    }
    corr_bits.clear();
    *eobrun = 0;
}

fn encode_prog_ac_first_scan(
    ac_h: &EncHuff,
    blocks: &[[i16; 64]],
    ss: usize,
    se: usize,
    al: u32,
    dri: u16,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    let mut eobrun = 0u32;
    let mut empty = Vec::new();
    let mut rem = u32::from(dri);
    let mut rst = 0u8;

    for blk in blocks {
        if dri > 0 {
            if rem == 0 {
                emit_eobrun(&mut bw, ac_h, &mut eobrun, &mut empty);
                bw.emit_rst(rst, 0);
                rst = (rst + 1) & 7;
                rem = u32::from(dri);
            }
            rem -= 1;
        }

        let mut run = 0u32;
        for &zi in &ZIGZAG[ss..=se] {
            let raw = i32::from(blk[zi]);
            let mag = (raw.unsigned_abs() >> al) as i32;
            if mag == 0 {
                run += 1;
                continue;
            }
            emit_eobrun(&mut bw, ac_h, &mut eobrun, &mut empty);
            while run >= 16 {
                bw.write_sym(ac_h, 0xF0);
                run -= 16;
            }
            let signed = if raw < 0 { -mag } else { mag };
            let (s, bits) = coeff_cat_bits(signed);
            bw.write_sym(ac_h, ((run as u8) << 4) | s);
            bw.write_bits(bits, s);
            run = 0;
        }
        if run > 0 {
            eobrun += 1;
            if eobrun == 32_767 {
                emit_eobrun(&mut bw, ac_h, &mut eobrun, &mut empty);
            }
        }
    }
    emit_eobrun(&mut bw, ac_h, &mut eobrun, &mut empty);
    bw.finish()
}

fn encode_prog_ac_refine_scan(
    ac_h: &EncHuff,
    blocks: &[[i16; 64]],
    ss: usize,
    se: usize,
    al: u32,
    dri: u16,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    let mut eobrun = 0u32;
    let mut eob_corr = Vec::new();
    let mut rem = u32::from(dri);
    let mut rst = 0u8;

    for blk in blocks {
        if dri > 0 {
            if rem == 0 {
                emit_eobrun(&mut bw, ac_h, &mut eobrun, &mut eob_corr);
                bw.emit_rst(rst, 0);
                rst = (rst + 1) & 7;
                rem = u32::from(dri);
            }
            rem -= 1;
        }

        // Find last newly non-zero coefficient in [ss..=se].
        let mut last_new = None;
        for (k, &zi) in ZIGZAG.iter().enumerate().take(se + 1).skip(ss) {
            let mag = i32::from(blk[zi]).unsigned_abs() >> al;
            if mag == 1 {
                last_new = Some(k);
            }
        }

        let mut run = 0u32;
        let mut pending_corr = Vec::new();
        let mut k = ss;
        if let Some(end_k) = last_new {
            emit_eobrun(&mut bw, ac_h, &mut eobrun, &mut eob_corr);
            while k <= end_k {
                let raw = i32::from(blk[ZIGZAG[k]]);
                let mag = raw.unsigned_abs() >> al;
                if mag == 0 {
                    run += 1;
                } else if mag > 1 {
                    pending_corr.push(mag & 1);
                } else {
                    // Newly non-zero (run < 16; ZRLs are flushed as run reaches 16 below).
                    let sign = u32::from(raw > 0);
                    bw.write_sym(ac_h, ((run as u8) << 4) | 1);
                    bw.write_bits(sign, 1);
                    for &b in &pending_corr {
                        bw.write_bits(b, 1);
                    }
                    pending_corr.clear();
                    run = 0;
                }
                if run == 16 && k < end_k {
                    bw.write_sym(ac_h, 0xF0);
                    for &b in &pending_corr {
                        bw.write_bits(b, 1);
                    }
                    pending_corr.clear();
                    run = 0;
                }
                k += 1;
            }
        }

        // Trailing coefficients after the last newly non-zero position.
        if k <= se {
            for &zi in &ZIGZAG[k..=se] {
                let mag = i32::from(blk[zi]).unsigned_abs() >> al;
                if mag > 1 {
                    eob_corr.push(mag & 1);
                }
            }
            eobrun += 1;
            if eobrun == 32_767 {
                emit_eobrun(&mut bw, ac_h, &mut eobrun, &mut eob_corr);
            }
        }
    }
    emit_eobrun(&mut bw, ac_h, &mut eobrun, &mut eob_corr);
    bw.finish()
}

struct CompBlocks {
    sample_w: usize,
    sample_h: usize,
    blocks_x: usize,
    blocks_y: usize,
    blocks: Vec<[i16; 64]>,
}

fn fdct_quant_block(samples: &[u8; 64], qt: &[u16; 64]) -> [i16; 64] {
    let mut out = [0i16; 64];
    let mut cos_tbl = [[0.0f64; 8]; 8];
    for (u, row) in cos_tbl.iter_mut().enumerate() {
        for (n, cell) in row.iter_mut().enumerate() {
            *cell = (((2 * n + 1) * u) as f64 * PI / 16.0).cos();
        }
    }
    for v in 0..8 {
        let cv = if v == 0 { FRAC_1_SQRT_2 } else { 1.0 };
        for u in 0..8 {
            let cu = if u == 0 { FRAC_1_SQRT_2 } else { 1.0 };
            let mut sum = 0.0;
            for y in 0..8 {
                for x in 0..8 {
                    sum += (f64::from(samples[y * 8 + x]) - 128.0) * cos_tbl[u][x] * cos_tbl[v][y];
                }
            }
            let coeff = 0.25 * cu * cv * sum;
            let q = (coeff / f64::from(qt[v * 8 + u])).round();
            let (lo, hi) = if u == 0 && v == 0 {
                (-1024.0, 1023.0)
            } else {
                (-1023.0, 1023.0)
            };
            out[v * 8 + u] = q.clamp(lo, hi) as i16;
        }
    }
    out
}

fn idct_f64_block(coeffs: &[i16; 64], qt: &[u16; 64]) -> [f64; 64] {
    let mut cos_tbl = [[0.0f64; 8]; 8];
    for (u, row) in cos_tbl.iter_mut().enumerate() {
        for (n, cell) in row.iter_mut().enumerate() {
            *cell = (((2 * n + 1) * u) as f64 * PI / 16.0).cos();
        }
    }
    let mut out = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                let cv = if v == 0 { FRAC_1_SQRT_2 } else { 1.0 };
                for u in 0..8 {
                    let cu = if u == 0 { FRAC_1_SQRT_2 } else { 1.0 };
                    let deq = f64::from(coeffs[v * 8 + u]) * f64::from(qt[v * 8 + u]);
                    sum += cu * cv * deq * cos_tbl[u][x] * cos_tbl[v][y];
                }
            }
            out[y * 8 + x] = 0.25 * sum + 128.0;
        }
    }
    out
}

fn build_comp_blocks(
    w: usize,
    h: usize,
    comps: &[CompSpec],
    planes_full: &[Vec<u8>],
    qts: &[&[u16; 64]],
) -> (usize, usize, usize, usize, Vec<CompBlocks>) {
    let (max_h, max_v) = if comps.len() == 1 {
        (1, 1)
    } else {
        (
            comps.iter().map(|c| usize::from(c.h)).max().unwrap(),
            comps.iter().map(|c| usize::from(c.v)).max().unwrap(),
        )
    };
    let mcus_x = w.div_ceil(8 * max_h);
    let mcus_y = h.div_ceil(8 * max_v);
    let mut out = Vec::with_capacity(comps.len());
    for (i, c) in comps.iter().enumerate() {
        let (ch, cv) = if comps.len() == 1 {
            (1, 1)
        } else {
            (usize::from(c.h), usize::from(c.v))
        };
        let sw = (w * ch).div_ceil(max_h);
        let sh = (h * cv).div_ceil(max_v);
        let bx_n = sw.div_ceil(8);
        let by_n = sh.div_ceil(8);
        let mut blocks = Vec::with_capacity(bx_n * by_n);
        for by in 0..by_n {
            for bx in 0..bx_n {
                let mut s = [0u8; 64];
                for r in 0..8 {
                    let sy = (by * 8 + r).min(sh - 1);
                    let fy = (sy * max_v / cv).min(h - 1);
                    for col in 0..8 {
                        let sx = (bx * 8 + col).min(sw - 1);
                        let fx = (sx * max_h / ch).min(w - 1);
                        s[r * 8 + col] = planes_full[i][fy * w + fx];
                    }
                }
                blocks.push(fdct_quant_block(&s, qts[i]));
            }
        }
        out.push(CompBlocks {
            sample_w: sw,
            sample_h: sh,
            blocks_x: bx_n,
            blocks_y: by_n,
            blocks,
        });
    }
    (max_h, max_v, mcus_x, mcus_y, out)
}

fn encode_seq_scan_bytes(
    comps: &[CompSpec],
    cblocks: &[CompBlocks],
    scan_indices: &[usize],
    mcus: (usize, usize),
    huff: (&EncHuff, &EncHuff),
    dri: u16,
    extra_ff_before_rst: usize,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    let mut dc_pred = [0i32; 4];
    let mut rem = u32::from(dri);
    let mut rst = 0u8;
    let zero = [0i16; 64];

    if scan_indices.len() == 1 {
        let ci = scan_indices[0];
        for blk in &cblocks[ci].blocks {
            if dri > 0 {
                if rem == 0 {
                    bw.emit_rst(rst, extra_ff_before_rst);
                    rst = (rst + 1) & 7;
                    rem = u32::from(dri);
                    dc_pred = [0; 4];
                }
                rem -= 1;
            }
            encode_block_seq(&mut bw, huff.0, huff.1, blk, &mut dc_pred[ci]);
        }
    } else {
        for my in 0..mcus.1 {
            for mx in 0..mcus.0 {
                if dri > 0 {
                    if rem == 0 {
                        bw.emit_rst(rst, extra_ff_before_rst);
                        rst = (rst + 1) & 7;
                        rem = u32::from(dri);
                        dc_pred = [0; 4];
                    }
                    rem -= 1;
                }
                for &ci in scan_indices {
                    let c = comps[ci];
                    let cb = &cblocks[ci];
                    for v in 0..usize::from(c.v) {
                        let by = my * usize::from(c.v) + v;
                        for h in 0..usize::from(c.h) {
                            let bx = mx * usize::from(c.h) + h;
                            let blk = if bx < cb.blocks_x && by < cb.blocks_y {
                                &cb.blocks[by * cb.blocks_x + bx]
                            } else {
                                &zero
                            };
                            encode_block_seq(&mut bw, huff.0, huff.1, blk, &mut dc_pred[ci]);
                        }
                    }
                }
            }
        }
    }
    bw.finish()
}

fn encode_prog_dc_scan_bytes(
    comps: &[CompSpec],
    cblocks: &[CompBlocks],
    scan_indices: &[usize],
    mcus: (usize, usize),
    dc_h: Option<&EncHuff>,
    al: u32,
    dri: u16,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    let mut dc_pred = [0i32; 4];
    let mut rem = u32::from(dri);
    let mut rst = 0u8;

    let emit_one = |bw: &mut BitWriter, dc_val: i16, pred: &mut i32| {
        if let Some(h) = dc_h {
            let shifted = i32::from(dc_val) >> al;
            let (s, bits) = coeff_cat_bits(shifted - *pred);
            *pred = shifted;
            bw.write_sym(h, s);
            bw.write_bits(bits, s);
        } else {
            bw.write_bits(((i32::from(dc_val) >> al) & 1) as u32, 1);
        }
    };

    if scan_indices.len() == 1 {
        let ci = scan_indices[0];
        for blk in &cblocks[ci].blocks {
            if dri > 0 {
                if rem == 0 {
                    bw.emit_rst(rst, 0);
                    rst = (rst + 1) & 7;
                    rem = u32::from(dri);
                    dc_pred = [0; 4];
                }
                rem -= 1;
            }
            emit_one(&mut bw, blk[0], &mut dc_pred[ci]);
        }
    } else {
        for my in 0..mcus.1 {
            for mx in 0..mcus.0 {
                if dri > 0 {
                    if rem == 0 {
                        bw.emit_rst(rst, 0);
                        rst = (rst + 1) & 7;
                        rem = u32::from(dri);
                        dc_pred = [0; 4];
                    }
                    rem -= 1;
                }
                for &ci in scan_indices {
                    let c = comps[ci];
                    let cb = &cblocks[ci];
                    for v in 0..usize::from(c.v) {
                        let by = my * usize::from(c.v) + v;
                        for h in 0..usize::from(c.h) {
                            let bx = mx * usize::from(c.h) + h;
                            let dc_val = if bx < cb.blocks_x && by < cb.blocks_y {
                                cb.blocks[by * cb.blocks_x + bx][0]
                            } else {
                                0
                            };
                            emit_one(&mut bw, dc_val, &mut dc_pred[ci]);
                        }
                    }
                }
            }
        }
    }
    bw.finish()
}

fn build_simple_seq_jpeg(
    sof_marker: u8,
    w: u16,
    h: u16,
    comps: &[CompSpec],
    cblocks: &[CompBlocks],
    mcus: (usize, usize),
    app_header: Option<(&[u8], u8)>,
) -> Vec<u8> {
    let dc = EncHuff::std_dc();
    let ac = EncHuff::std_ac();
    let mut jpg = vec![0xFF, 0xD8];
    if let Some((pl, m)) = app_header {
        push_marker_seg(&mut jpg, m, pl);
    }
    push_dqt_multi(&mut jpg, &[(0, false, &Q_LUMA), (1, false, &Q_CHROMA)]);
    push_sof(&mut jpg, sof_marker, 8, w, h, comps);
    push_dht_multi(&mut jpg, &[(0, 0, &dc), (1, 0, &ac)]);
    let scan_hdr: Vec<(u8, u8, u8)> = comps.iter().map(|c| (c.id, 0, 0)).collect();
    let indices: Vec<usize> = (0..comps.len()).collect();
    push_sos_hdr(&mut jpg, &scan_hdr, 0, 63, 0, 0);
    jpg.extend(encode_seq_scan_bytes(
        comps,
        cblocks,
        &indices,
        mcus,
        (&dc, &ac),
        0,
        0,
    ));
    jpg.extend_from_slice(&[0xFF, 0xD9]);
    jpg
}

fn smooth_ycbcr_planes(w: usize, h: usize) -> Vec<Vec<u8>> {
    let mut y_p = Vec::with_capacity(w * h);
    let mut cb_p = Vec::with_capacity(w * h);
    let mut cr_p = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f64;
            let fy = y as f64;
            let yv = 128.0 + 70.0 * (fx * 0.13 + fy * 0.09).sin() + 30.0 * (fy * 0.21).cos();
            let cb = 128.0 + 40.0 * (fx * 0.11 - fy * 0.07).cos();
            let cr = 128.0 + 40.0 * (fx * 0.08 + fy * 0.12).sin();
            y_p.push(yv.round().clamp(0.0, 255.0) as u8);
            cb_p.push(cb.round().clamp(0.0, 255.0) as u8);
            cr_p.push(cr.round().clamp(0.0, 255.0) as u8);
        }
    }
    vec![y_p, cb_p, cr_p]
}

fn ycbcr_to_rgb_f64(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let yf = f64::from(y);
    let cbf = f64::from(cb) - 128.0;
    let crf = f64::from(cr) - 128.0;
    let r = (yf + 1.402 * crf).round().clamp(0.0, 255.0) as u8;
    let g = (yf - (0.114 * 1.772 / 0.587) * cbf - (0.299 * 1.402 / 0.587) * crf)
        .round()
        .clamp(0.0, 255.0) as u8;
    let b = (yf + 1.772 * cbf).round().clamp(0.0, 255.0) as u8;
    [r, g, b]
}

fn zune_decode(jpg: &[u8], out_cs: ColorSpace, safe: bool) -> Result<Vec<u8>, String> {
    let base = if safe {
        DecoderOptions::new_safe()
    } else {
        DecoderOptions::default()
    };
    let opts = base.jpeg_set_out_colorspace(out_cs);
    let mut dec = ZuneJpegDecoder::new_with_options(ZCursor::new(jpg), opts);
    dec.decode().map_err(|e| format!("{e:?}"))
}

fn assert_close(a: &[u8], b: &[u8], max_tol: u8, mean_tol: f64, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_d = 0u8;
    let mut sum = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x.abs_diff(y);
        max_d = max_d.max(d);
        sum += u64::from(d);
    }
    let mean = sum as f64 / a.len().max(1) as f64;
    assert!(
        max_d <= max_tol && mean <= mean_tol,
        "{label}: max_abs={max_d} (tol {max_tol}), mean_abs={mean:.4} (tol {mean_tol:.4})"
    );
}

#[test]
fn e2e_sof0_sof1_subsampling_and_odd_dims_vs_oracles() {
    let budget = ResourceBudget::default();
    let jfif = (
        b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00".as_slice(),
        0xE0,
    );
    let dims = [
        (1u16, 1u16),
        (1, 2),
        (2, 1),
        (1, 17),
        (17, 1),
        (7, 9),
        (8, 8),
        (9, 9),
        (15, 15),
        (16, 16),
        (17, 17),
        (31, 29),
        (33, 19),
        (48, 32),
    ];
    let std_modes = [
        ("4:4:4", (1u8, 1u8), (1u8, 1u8), (1u8, 1u8)),
        ("4:2:2", (2, 1), (1, 1), (1, 1)),
        ("4:2:0", (2, 2), (1, 1), (1, 1)),
        ("4:4:0", (1, 2), (1, 1), (1, 1)),
    ];

    for &(w, h) in &dims {
        let planes = smooth_ycbcr_planes(usize::from(w), usize::from(h));
        for &(name, y_hv, cb_hv, cr_hv) in &std_modes {
            let comps = [
                CompSpec {
                    id: 1,
                    h: y_hv.0,
                    v: y_hv.1,
                    qt: 0,
                },
                CompSpec {
                    id: 2,
                    h: cb_hv.0,
                    v: cb_hv.1,
                    qt: 1,
                },
                CompSpec {
                    id: 3,
                    h: cr_hv.0,
                    v: cr_hv.1,
                    qt: 1,
                },
            ];
            let qts = [&Q_LUMA, &Q_CHROMA, &Q_CHROMA];
            let (_, _, mx, my, cblocks) =
                build_comp_blocks(usize::from(w), usize::from(h), &comps, &planes, &qts);

            let jpg0 = build_simple_seq_jpeg(0xC0, w, h, &comps, &cblocks, (mx, my), Some(jfif));
            let jpg1 = build_simple_seq_jpeg(0xC1, w, h, &comps, &cblocks, (mx, my), Some(jfif));
            let lbl = format!("{name} {w}x{h}");

            let d0 = decode_jpeg(&jpg0, &budget).unwrap_or_else(|e| panic!("{lbl} SOF0: {e}"));
            let d1 = decode_jpeg(&jpg1, &budget).unwrap_or_else(|e| panic!("{lbl} SOF1: {e}"));
            assert_eq!(d0.spec.format, PixelFormat::RGB8);
            assert_eq!(d0.dimensions(), (u32::from(w), u32::from(h)));
            assert_eq!(d0.data, d1.data, "{lbl}: SOF0 vs SOF1 must be bit-exact");
            let d0_simd = libimg_codec::PreflightedBytes::check(&jpg0, &budget)
                .and_then(|p| p.decode_format_with_simd(libimg_codec::CodecFormat::Jpeg, true))
                .unwrap_or_else(|e| panic!("{lbl} SOF0 simd: {e}"));
            assert_eq!(d0_simd.data, d0.data, "{lbl}: SOF0 simd vs scalar");

            let z_safe = zune_decode(&jpg0, ColorSpace::RGB, true)
                .unwrap_or_else(|e| panic!("{lbl} zune safe: {e}"));
            let z_def = zune_decode(&jpg0, ColorSpace::RGB, false)
                .unwrap_or_else(|e| panic!("{lbl} zune default: {e}"));
            let img = image::load_from_memory_with_format(&jpg0, ImageFormat::Jpeg)
                .unwrap_or_else(|e| panic!("{lbl} image: {e}"))
                .to_rgb8()
                .into_raw();
            assert_close(&d0.data, &z_safe, 5, 1.0, &format!("{lbl} vs zune safe"));
            assert_close(&d0.data, &z_def, 5, 1.0, &format!("{lbl} vs zune def"));
            assert_close(&d0.data, &img, 5, 1.0, &format!("{lbl} vs image"));
        }

        // Single-component Gray with H=2, V=2 (must decode identically to H=1, V=1).
        let c1 = [CompSpec {
            id: 1,
            h: 1,
            v: 1,
            qt: 0,
        }];
        let c2 = [CompSpec {
            id: 1,
            h: 2,
            v: 2,
            qt: 0,
        }];
        let (_, _, mx, my, cb1) = build_comp_blocks(
            usize::from(w),
            usize::from(h),
            &c1,
            &planes[..1],
            &[&Q_LUMA],
        );
        let g1 = build_simple_seq_jpeg(0xC0, w, h, &c1, &cb1, (mx, my), Some(jfif));
        let g2 = build_simple_seq_jpeg(0xC1, w, h, &c2, &cb1, (mx, my), Some(jfif));
        let dg1 = decode_jpeg(&g1, &budget).unwrap();
        let dg2 = decode_jpeg(&g2, &budget).unwrap();
        assert_eq!(dg1.spec.format, PixelFormat::GRAY8);
        assert_eq!(dg1.data, dg2.data, "gray H=2,V=2 {w}x{h}");
        let zg = zune_decode(&g1, ColorSpace::Luma, true).unwrap();
        assert_close(&dg1.data, &zg, 1, 0.5, &format!("gray {w}x{h} vs zune"));
    }

    // 4:1:1 and general H/V subsampling (verified against exact f64 IDCT + nearest-neighbor
    // reference, and against zune-jpeg whenever zune-jpeg supports the ratio).
    let general_modes = [
        ("4:1:1", (4u8, 1u8), (1u8, 1u8), (1u8, 1u8)),
        ("4:1:0", (4, 2), (1, 1), (1, 1)),
        ("3:1", (3, 1), (1, 1), (1, 1)),
        ("3:2", (3, 2), (1, 1), (1, 1)),
        ("1:4", (1, 4), (1, 1), (1, 1)),
        ("2x1-eq", (2, 1), (2, 1), (2, 1)),
    ];
    for &(w, h) in &[(1u16, 1u16), (7, 9), (17, 13), (33, 19), (48, 32)] {
        let planes = smooth_ycbcr_planes(usize::from(w), usize::from(h));
        for &(name, y_hv, cb_hv, cr_hv) in &general_modes {
            let comps = [
                CompSpec {
                    id: 1,
                    h: y_hv.0,
                    v: y_hv.1,
                    qt: 0,
                },
                CompSpec {
                    id: 2,
                    h: cb_hv.0,
                    v: cb_hv.1,
                    qt: 1,
                },
                CompSpec {
                    id: 3,
                    h: cr_hv.0,
                    v: cr_hv.1,
                    qt: 1,
                },
            ];
            let qts = [&Q_LUMA, &Q_CHROMA, &Q_CHROMA];
            let (max_h, max_v, mx, my, cblocks) =
                build_comp_blocks(usize::from(w), usize::from(h), &comps, &planes, &qts);
            let jpg = build_simple_seq_jpeg(0xC0, w, h, &comps, &cblocks, (mx, my), Some(jfif));
            let lbl = format!("general {name} {w}x{h}");
            let dec = decode_jpeg(&jpg, &budget).unwrap_or_else(|e| panic!("{lbl}: {e}"));

            // Reconstruct exact f64 IDCT planes + nearest-neighbor upsampling.
            let mut ref_planes = Vec::with_capacity(3);
            for (ci, cb) in cblocks.iter().enumerate() {
                let mut pl = vec![0u8; cb.blocks_x * 8 * cb.blocks_y * 8];
                let stride = cb.blocks_x * 8;
                for by in 0..cb.blocks_y {
                    for bx in 0..cb.blocks_x {
                        let f = idct_f64_block(&cb.blocks[by * cb.blocks_x + bx], qts[ci]);
                        for r in 0..8 {
                            for col in 0..8 {
                                pl[(by * 8 + r) * stride + bx * 8 + col] =
                                    f[r * 8 + col].round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
                ref_planes.push(pl);
            }
            let mut expected = Vec::with_capacity(usize::from(w) * usize::from(h) * 3);
            for y in 0..usize::from(h) {
                for x in 0..usize::from(w) {
                    let mut s = [0u8; 3];
                    for ci in 0..3 {
                        let cb = &cblocks[ci];
                        let sx = (x * usize::from(comps[ci].h) / max_h).min(cb.sample_w - 1);
                        let sy = (y * usize::from(comps[ci].v) / max_v).min(cb.sample_h - 1);
                        s[ci] = ref_planes[ci][sy * cb.blocks_x * 8 + sx];
                    }
                    expected.extend_from_slice(&ycbcr_to_rgb_f64(s[0], s[1], s[2]));
                }
            }
            assert_close(&dec.data, &expected, 3, 0.5, &format!("{lbl} vs f64 ref"));
            if let Ok(z) = zune_decode(&jpg, ColorSpace::RGB, true) {
                assert_close(&dec.data, &z, 20, 5.0, &format!("{lbl} vs zune"));
            }
        }
    }

    // Mixed (2x2, 2x1, 1x2) exercising Identity + H1V2 + H2V1 in one frame with v-context.
    {
        let (w, h) = (19u16, 17u16);
        let planes = smooth_ycbcr_planes(usize::from(w), usize::from(h));
        let comps = [
            CompSpec {
                id: 1,
                h: 2,
                v: 2,
                qt: 0,
            },
            CompSpec {
                id: 2,
                h: 2,
                v: 1,
                qt: 1,
            },
            CompSpec {
                id: 3,
                h: 1,
                v: 2,
                qt: 1,
            },
        ];
        let qts = [&Q_LUMA, &Q_CHROMA, &Q_CHROMA];
        let (_, _, mx, my, cblocks) =
            build_comp_blocks(usize::from(w), usize::from(h), &comps, &planes, &qts);
        let jpg = build_simple_seq_jpeg(0xC0, w, h, &comps, &cblocks, (mx, my), Some(jfif));
        let dec = decode_jpeg(&jpg, &budget).unwrap();
        assert_eq!(dec.dimensions(), (19, 17));
        let z = zune_decode(&jpg, ColorSpace::RGB, true).unwrap();
        assert_close(&dec.data, &z, 5, 1.0, "mixed 2x2/2x1/1x2 vs zune");
    }

    // SOF1 with Tq=2,3, Th=2,3, SOF before DQT, reordered SOS [3,1,2], and
    // non-interleaved ([Y],[Cb],[Cr]) + partially-interleaved ([Y,Cb],[Cr]) multi-scan.
    {
        let (w, h) = (33u16, 19u16);
        let planes = smooth_ycbcr_planes(usize::from(w), usize::from(h));
        let comps_std = [
            CompSpec {
                id: 1,
                h: 2,
                v: 2,
                qt: 0,
            },
            CompSpec {
                id: 2,
                h: 1,
                v: 1,
                qt: 1,
            },
            CompSpec {
                id: 3,
                h: 1,
                v: 1,
                qt: 1,
            },
        ];
        let qts = [&Q_LUMA, &Q_CHROMA, &Q_CHROMA];
        let (_, _, mx, my, cblocks) =
            build_comp_blocks(usize::from(w), usize::from(h), &comps_std, &planes, &qts);
        let base = decode_jpeg(
            &build_simple_seq_jpeg(0xC0, w, h, &comps_std, &cblocks, (mx, my), Some(jfif)),
            &budget,
        )
        .unwrap();

        let comps_hi = [
            CompSpec {
                id: 1,
                h: 2,
                v: 2,
                qt: 2,
            },
            CompSpec {
                id: 2,
                h: 1,
                v: 1,
                qt: 3,
            },
            CompSpec {
                id: 3,
                h: 1,
                v: 1,
                qt: 3,
            },
        ];
        let dc = EncHuff::std_dc();
        let ac = EncHuff::std_ac();

        // Reordered single scan, SOF1 before DQT, Tq=2/3, Th=2/3.
        let mut reord = vec![0xFF, 0xD8];
        push_jfif(&mut reord);
        push_sof(&mut reord, 0xC1, 8, w, h, &comps_hi);
        push_dqt_multi(&mut reord, &[(2, false, &Q_LUMA), (3, false, &Q_CHROMA)]);
        push_dht_multi(
            &mut reord,
            &[(0, 2, &dc), (1, 2, &ac), (0, 3, &dc), (1, 3, &ac)],
        );
        push_sos_hdr(&mut reord, &[(3, 3, 3), (1, 2, 2), (2, 3, 3)], 0, 63, 0, 0);
        reord.extend(encode_seq_scan_bytes(
            &comps_hi,
            &cblocks,
            &[2, 0, 1],
            (mx, my),
            (&dc, &ac),
            0,
            0,
        ));
        reord.extend_from_slice(&[0xFF, 0xD9]);
        assert_eq!(decode_jpeg(&reord, &budget).unwrap().data, base.data);

        // Non-interleaved [Y], [Cb], [Cr] and partially interleaved [Y, Cb], [Cr] with DRI.
        for groups in [
            &[&[0usize][..], &[1][..], &[2][..]][..],
            &[&[0usize, 1][..], &[2][..]][..],
        ] {
            let mut ms = vec![0xFF, 0xD8];
            push_jfif(&mut ms);
            push_sof(&mut ms, 0xC1, 8, w, h, &comps_hi);
            push_dqt_multi(&mut ms, &[(2, false, &Q_LUMA), (3, false, &Q_CHROMA)]);
            push_dht_multi(&mut ms, &[(0, 2, &dc), (1, 3, &ac)]);
            push_dri(&mut ms, 2);
            for &grp in groups {
                let hdr: Vec<(u8, u8, u8)> = grp.iter().map(|&i| (comps_hi[i].id, 2, 3)).collect();
                push_sos_hdr(&mut ms, &hdr, 0, 63, 0, 0);
                ms.extend(encode_seq_scan_bytes(
                    &comps_hi,
                    &cblocks,
                    grp,
                    (mx, my),
                    (&dc, &ac),
                    2,
                    0,
                ));
            }
            ms.extend_from_slice(&[0xFF, 0xD9]);
            assert_eq!(decode_jpeg(&ms, &budget).unwrap().data, base.data);
            #[cfg(not(target_arch = "wasm32"))]
            {
                use libimg_codec::jpeg_codec::{
                    JpegScale, JpegScaledDecodeOptions, decode_jpeg_scaled,
                };
                for scale in [JpegScale::Half, JpegScale::Quarter, JpegScale::Eighth] {
                    let opts = JpegScaledDecodeOptions {
                        scale,
                        apply_orientation: false,
                    };
                    let sc = decode_jpeg_scaled(&ms, opts, &budget).unwrap();
                    assert_eq!(
                        (sc.spec.width, sc.spec.height),
                        scale.scaled_dims(u32::from(w), u32::from(h))
                    );
                }
            }
        }
    }
}

#[test]
fn e2e_sof2_progressive_spectral_successive_approx_and_eobrun() {
    let budget = ResourceBudget::default();
    let jfif = (
        b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00".as_slice(),
        0xE0,
    );
    let dc = EncHuff::std_dc();
    let ac_prog = EncHuff::prog_ac_all_eob();
    let ac_alt = EncHuff::full_9bit();

    let modes = [
        (
            "gray",
            vec![CompSpec {
                id: 1,
                h: 1,
                v: 1,
                qt: 0,
            }],
        ),
        (
            "4:4:4",
            vec![
                CompSpec {
                    id: 1,
                    h: 1,
                    v: 1,
                    qt: 0,
                },
                CompSpec {
                    id: 2,
                    h: 1,
                    v: 1,
                    qt: 1,
                },
                CompSpec {
                    id: 3,
                    h: 1,
                    v: 1,
                    qt: 1,
                },
            ],
        ),
        (
            "4:2:2",
            vec![
                CompSpec {
                    id: 1,
                    h: 2,
                    v: 1,
                    qt: 0,
                },
                CompSpec {
                    id: 2,
                    h: 1,
                    v: 1,
                    qt: 1,
                },
                CompSpec {
                    id: 3,
                    h: 1,
                    v: 1,
                    qt: 1,
                },
            ],
        ),
        (
            "4:2:0",
            vec![
                CompSpec {
                    id: 1,
                    h: 2,
                    v: 2,
                    qt: 0,
                },
                CompSpec {
                    id: 2,
                    h: 1,
                    v: 1,
                    qt: 1,
                },
                CompSpec {
                    id: 3,
                    h: 1,
                    v: 1,
                    qt: 1,
                },
            ],
        ),
        (
            "4:4:0",
            vec![
                CompSpec {
                    id: 1,
                    h: 1,
                    v: 2,
                    qt: 0,
                },
                CompSpec {
                    id: 2,
                    h: 1,
                    v: 1,
                    qt: 1,
                },
                CompSpec {
                    id: 3,
                    h: 1,
                    v: 1,
                    qt: 1,
                },
            ],
        ),
    ];

    for &(w, h) in &[(1u16, 1u16), (7, 9), (15, 17), (17, 17), (33, 19)] {
        let planes = smooth_ycbcr_planes(usize::from(w), usize::from(h));
        for (name, comps) in &modes {
            let qts: Vec<&[u16; 64]> = comps
                .iter()
                .map(|c| if c.qt == 0 { &Q_LUMA } else { &Q_CHROMA })
                .collect();
            let (_, _, mx, my, mut cblocks) = build_comp_blocks(
                usize::from(w),
                usize::from(h),
                comps,
                &planes[..comps.len()],
                &qts,
            );
            // Inject tricky negative/positive DC & sparse AC patterns (ZRL + refine + k=63).
            if let Some(b0) = cblocks[0].blocks.first_mut() {
                b0[0] = -13; // tests two's-complement DC Al=2 -> 1 -> 0 (-16 | 2 | 1 = -13)
                b0[ZIGZAG[6]] = -7; // nonzero before ZRL, refined twice
                b0[ZIGZAG[12]] = 5; // nonzero inside ZRL span
                b0[ZIGZAG[35]] = -1; // newly nonzero at Al=0 after >16 zeros
                b0[ZIGZAG[36]] = 2; // newly nonzero at Al=1
                b0[ZIGZAG[63]] = -3; // single-coeff band 63..=63
            }
            if cblocks[0].blocks.len() > 3 {
                // Leave blocks 1..=2 with only previously-nonzero AC (triggers EOBRUN with
                // correction bits in AC refinement).
                for &zi in &ZIGZAG[1..] {
                    cblocks[0].blocks[1][zi] = 0;
                    cblocks[0].blocks[2][zi] = 0;
                }
                cblocks[0].blocks[1][ZIGZAG[8]] = -5;
                cblocks[0].blocks[2][ZIGZAG[19]] = 7;
                cblocks[0].blocks[3][ZIGZAG[25]] = 1;
            }

            let sof0 = build_simple_seq_jpeg(0xC0, w, h, comps, &cblocks, (mx, my), Some(jfif));
            let base = decode_jpeg(&sof0, &budget).unwrap();

            for &dri in &[0u16, 1, 2, 5] {
                for interleaved_dc in [true, false] {
                    let mut jpg = vec![0xFF, 0xD8];
                    push_jfif(&mut jpg);
                    push_dqt_multi(&mut jpg, &[(0, false, &Q_LUMA)]);
                    // Emit chroma DQT before the first SOS on dri=0 (for zune-jpeg/image
                    // oracle parity) and between scans on dri!=0 to exercise mid-stream DQT.
                    if comps.len() > 1 && dri == 0 {
                        push_dqt_multi(&mut jpg, &[(1, false, &Q_CHROMA)]);
                    }
                    push_sof(&mut jpg, 0xC2, 8, w, h, comps);
                    push_dht_multi(&mut jpg, &[(0, 0, &dc), (1, 0, &ac_prog)]);
                    if dri > 0 {
                        push_dri(&mut jpg, dri);
                    }

                    // DC first (Al=2).
                    if interleaved_dc && comps.len() > 1 {
                        let hdr: Vec<(u8, u8, u8)> = comps.iter().map(|c| (c.id, 0, 0)).collect();
                        let idx: Vec<usize> = (0..comps.len()).collect();
                        push_sos_hdr(&mut jpg, &hdr, 0, 0, 0, 2);
                        jpg.extend(encode_prog_dc_scan_bytes(
                            comps,
                            &cblocks,
                            &idx,
                            (mx, my),
                            Some(&dc),
                            2,
                            dri,
                        ));
                    } else {
                        for (ci, c) in comps.iter().enumerate() {
                            push_sos_hdr(&mut jpg, &[(c.id, 0, 0)], 0, 0, 0, 2);
                            jpg.extend(encode_prog_dc_scan_bytes(
                                comps,
                                &cblocks,
                                &[ci],
                                (mx, my),
                                Some(&dc),
                                2,
                                dri,
                            ));
                        }
                    }

                    // Place chroma DQT between scans when dri != 0.
                    if comps.len() > 1 && dri != 0 {
                        push_dqt_multi(&mut jpg, &[(1, false, &Q_CHROMA)]);
                    }

                    // AC bands: 1..=5 (Al=1 -> 0), 6..=62 (Al=2 -> 1 -> 0), 63..=63 (Al=0).
                    for (ci, c) in comps.iter().enumerate() {
                        let blks = &cblocks[ci].blocks;
                        push_sos_hdr(&mut jpg, &[(c.id, 0, 0)], 1, 5, 0, 1);
                        jpg.extend(encode_prog_ac_first_scan(&ac_prog, blks, 1, 5, 1, dri));

                        push_sos_hdr(&mut jpg, &[(c.id, 0, 0)], 6, 62, 0, 2);
                        jpg.extend(encode_prog_ac_first_scan(&ac_prog, blks, 6, 62, 2, dri));

                        push_sos_hdr(&mut jpg, &[(c.id, 0, 0)], 6, 62, 2, 1);
                        jpg.extend(encode_prog_ac_refine_scan(&ac_prog, blks, 6, 62, 1, dri));
                    }

                    // DC refine (Ah=2,Al=1) and (Ah=1,Al=0). Use td=0 on dri=0 for
                    // strict cross-decoder compatibility, and unused td=3 on dri!=0 to
                    // prove DC refinement does not require a DC Huffman table.
                    let dc_ref_td = if dri == 0 { 0 } else { 3 };
                    for (ah, al) in [(2u8, 1u8), (1, 0)] {
                        if interleaved_dc && comps.len() > 1 {
                            let hdr: Vec<(u8, u8, u8)> =
                                comps.iter().map(|c| (c.id, dc_ref_td, 0)).collect();
                            let idx: Vec<usize> = (0..comps.len()).collect();
                            push_sos_hdr(&mut jpg, &hdr, 0, 0, ah, al);
                            jpg.extend(encode_prog_dc_scan_bytes(
                                comps,
                                &cblocks,
                                &idx,
                                (mx, my),
                                None,
                                u32::from(al),
                                dri,
                            ));
                        } else {
                            for (ci, c) in comps.iter().enumerate() {
                                push_sos_hdr(&mut jpg, &[(c.id, dc_ref_td, 0)], 0, 0, ah, al);
                                jpg.extend(encode_prog_dc_scan_bytes(
                                    comps,
                                    &cblocks,
                                    &[ci],
                                    (mx, my),
                                    None,
                                    u32::from(al),
                                    dri,
                                ));
                            }
                        }
                    }

                    // Redefine AC DHT slot 0 mid-stream and change DRI to 0 for final scans.
                    push_dht_multi(&mut jpg, &[(1, 0, &ac_alt)]);
                    let final_dri = if dri == 2 { 0 } else { dri };
                    if final_dri != dri {
                        push_dri(&mut jpg, final_dri);
                    }
                    for (ci, c) in comps.iter().enumerate() {
                        let blks = &cblocks[ci].blocks;
                        push_sos_hdr(&mut jpg, &[(c.id, 0, 0)], 1, 5, 1, 0);
                        jpg.extend(encode_prog_ac_refine_scan(
                            &ac_alt, blks, 1, 5, 0, final_dri,
                        ));

                        push_sos_hdr(&mut jpg, &[(c.id, 0, 0)], 6, 62, 1, 0);
                        jpg.extend(encode_prog_ac_refine_scan(
                            &ac_alt, blks, 6, 62, 0, final_dri,
                        ));

                        push_sos_hdr(&mut jpg, &[(c.id, 0, 0)], 63, 63, 0, 0);
                        jpg.extend(encode_prog_ac_first_scan(
                            &ac_alt, blks, 63, 63, 0, final_dri,
                        ));
                    }
                    jpg.extend_from_slice(&[0xFF, 0xD9]);

                    let lbl = format!("SOF2 {name} {w}x{h} dri={dri} int_dc={interleaved_dc}");
                    let dec = decode_jpeg(&jpg, &budget).unwrap_or_else(|e| panic!("{lbl}: {e}"));
                    assert_eq!(dec.data, base.data, "{lbl}: must match SOF0 bit-exact");
                    let dec_simd = libimg_codec::PreflightedBytes::check(&jpg, &budget)
                        .and_then(|p| {
                            p.decode_format_with_simd(libimg_codec::CodecFormat::Jpeg, true)
                        })
                        .unwrap_or_else(|e| panic!("{lbl} simd: {e}"));
                    assert_eq!(dec_simd.data, dec.data, "{lbl}: SOF2 simd vs scalar");

                    // Cross-check against zune-jpeg & image on all dri=0 interleaved-DC cases.
                    if dri == 0 && interleaved_dc {
                        let cs = if comps.len() == 1 {
                            ColorSpace::Luma
                        } else {
                            ColorSpace::RGB
                        };
                        let z0 = zune_decode(&sof0, cs, true)
                            .unwrap_or_else(|e| panic!("{lbl} zune sof0: {e}"));
                        let z = zune_decode(&jpg, cs, true)
                            .unwrap_or_else(|e| panic!("{lbl} zune sof2: {e}"));
                        assert_eq!(z, z0, "{lbl}: zune sof2 != zune sof0");
                        let tol = if comps.len() == 1 { 1 } else { 5 };
                        let mean_tol = if dec.data.len() <= 3 { 2.0 } else { 1.0 };
                        assert_close(&dec.data, &z, tol, mean_tol, &format!("{lbl} vs zune"));
                        let img = image::load_from_memory_with_format(&jpg, ImageFormat::Jpeg)
                            .unwrap_or_else(|e| panic!("{lbl} image: {e}"));
                        let img_raw = if comps.len() == 1 {
                            img.to_luma8().into_raw()
                        } else {
                            img.to_rgb8().into_raw()
                        };
                        assert_close(&dec.data, &img_raw, tol, mean_tol, &format!("{lbl} vs img"));
                    }
                }
            }
        }
    }

    // Explicit EOB0..=EOB14 sweep: verify exact skip count (1 << n) and EOB14 max (32,767).
    let q_one = [1u16; 64];
    for run_len in (0u32..=14)
        .map(|n| 1u32 << n)
        .chain([3, 17, 255, 1023, 32_767])
    {
        let total_blocks = (run_len + 1) as usize;
        // Arrange as bx_n x by_n blocks fitting inside u16 pixel dimensions.
        let bx_n = total_blocks.min(256);
        let by_n = total_blocks.div_ceil(bx_n);
        let n_blocks = bx_n * by_n;
        let w = (bx_n * 8) as u16;
        let h = (by_n * 8) as u16;
        let mut blocks = vec![[0i16; 64]; n_blocks];
        // Put a strong AC impulse ONLY at block `run_len`.
        blocks[run_len as usize][ZIGZAG[1]] = 200;

        let comps = [CompSpec {
            id: 1,
            h: 1,
            v: 1,
            qt: 0,
        }];
        let mut jpg = vec![0xFF, 0xD8];
        push_dqt_multi(&mut jpg, &[(0, false, &q_one)]);
        push_sof(&mut jpg, 0xC2, 8, w, h, &comps);
        push_dht_multi(&mut jpg, &[(0, 0, &dc), (1, 0, &ac_prog)]);
        // DC scan: all zeros.
        push_sos_hdr(&mut jpg, &[(1, 0, 0)], 0, 0, 0, 0);
        let mut dc_bw = BitWriter::new();
        for _ in 0..n_blocks {
            dc_bw.write_sym(&dc, 0);
        }
        jpg.extend(dc_bw.finish());
        // AC scan: emits exact EOBn of length `run_len` followed by block `run_len`.
        push_sos_hdr(&mut jpg, &[(1, 0, 0)], 1, 63, 0, 0);
        jpg.extend(encode_prog_ac_first_scan(&ac_prog, &blocks, 1, 63, 0, 0));
        jpg.extend_from_slice(&[0xFF, 0xD9]);

        let dec = decode_jpeg(&jpg, &budget).unwrap_or_else(|e| panic!("EOB run={run_len}: {e}"));
        let stride = usize::from(w);
        let prev_idx = (run_len - 1) as usize;
        let (px, py) = ((prev_idx % bx_n) * 8, (prev_idx / bx_n) * 8);
        assert_eq!(dec.data[py * stride + px], 128, "EOB run={run_len} prev");
        let (tx, ty) = (
            ((run_len as usize) % bx_n) * 8,
            ((run_len as usize) / bx_n) * 8,
        );
        assert_ne!(dec.data[ty * stride + tx], 128, "EOB run={run_len} target");
        assert!(dec.data[ty * stride + tx] > 150, "EOB run={run_len} sign");
    }
}

#[test]
fn e2e_color_models_app0_app14_gray_rgb_cmyk_ycck() {
    let budget = ResourceBudget::default();
    let q_one = [1u16; 64];
    let dc = EncHuff::std_dc();
    let ac = EncHuff::std_ac();

    let make_solid = |comps: &[CompSpec],
                      vals: &[u8],
                      jfif: bool,
                      app14: Option<(u8, bool)>,
                      w: u16,
                      h: u16|
     -> Vec<u8> {
        let planes: Vec<Vec<u8>> = vals
            .iter()
            .map(|&v| vec![v; usize::from(w) * usize::from(h)])
            .collect();
        let qts = vec![&q_one; comps.len()];
        let (_, _, mx, my, cblocks) =
            build_comp_blocks(usize::from(w), usize::from(h), comps, &planes, &qts);
        let mut jpg = vec![0xFF, 0xD8];
        if jfif {
            push_jfif(&mut jpg);
        }
        if let Some((t, false)) = app14 {
            push_adobe_app14(&mut jpg, t);
        }
        push_dqt_multi(&mut jpg, &[(0, false, &q_one)]);
        push_sof(&mut jpg, 0xC0, 8, w, h, comps);
        if let Some((t, true)) = app14 {
            push_adobe_app14(&mut jpg, t);
        }
        push_dht_multi(&mut jpg, &[(0, 0, &dc), (1, 0, &ac)]);
        let hdr: Vec<(u8, u8, u8)> = comps.iter().map(|c| (c.id, 0, 0)).collect();
        let idx: Vec<usize> = (0..comps.len()).collect();
        push_sos_hdr(&mut jpg, &hdr, 0, 63, 0, 0);
        jpg.extend(encode_seq_scan_bytes(
            comps,
            &cblocks,
            &idx,
            (mx, my),
            (&dc, &ac),
            0,
            0,
        ));
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg
    };

    // 1-comp Gray.
    let g_comp = [CompSpec {
        id: 1,
        h: 1,
        v: 1,
        qt: 0,
    }];
    for v in [0u8, 77, 128, 255] {
        let jpg = make_solid(&g_comp, &[v], false, None, 9, 5);
        let d = decode_jpeg(&jpg, &budget).unwrap();
        assert_eq!(d.spec.format, PixelFormat::GRAY8);
        assert!(d.data.iter().all(|&p| p == v));
    }

    // 3-comp RGB: APP14 t=0 (before & after SOF), [R,G,B] component IDs, and 4:2:0 RGB.
    let c3_123 = [
        CompSpec {
            id: 1,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 2,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 3,
            h: 1,
            v: 1,
            qt: 0,
        },
    ];
    let c3_rgb = [
        CompSpec {
            id: b'R',
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: b'G',
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: b'B',
            h: 1,
            v: 1,
            qt: 0,
        },
    ];
    let c3_420 = [
        CompSpec {
            id: 1,
            h: 2,
            v: 2,
            qt: 0,
        },
        CompSpec {
            id: 2,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 3,
            h: 1,
            v: 1,
            qt: 0,
        },
    ];
    for (lbl, comps, app14) in [
        ("app14-rgb-before", &c3_123, Some((0, false))),
        ("app14-rgb-after", &c3_123, Some((0, true))),
        ("cid-RGB", &c3_rgb, None),
        ("app14-rgb-420", &c3_420, Some((0, false))),
    ] {
        let jpg = make_solid(comps, &[210, 45, 130], false, app14, 17, 11);
        let d = decode_jpeg(&jpg, &budget).unwrap();
        assert_eq!(d.spec.format, PixelFormat::RGB8);
        for px in d.data.as_chunks::<3>().0 {
            assert_eq!(px, &[210, 45, 130], "{lbl}");
        }
        let z = zune_decode(&jpg, ColorSpace::RGB, true).unwrap();
        assert_close(&d.data, &z, 1, 0.5, &format!("{lbl} vs zune"));
    }

    // 3-comp YCbCr: JFIF, APP14 t=1, and default [0,1,2] IDs.
    let c3_012 = [
        CompSpec {
            id: 0,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 1,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 2,
            h: 1,
            v: 1,
            qt: 0,
        },
    ];
    let exp_ycc = ycbcr_to_rgb_f64(140, 90, 180);
    for (lbl, comps, jfif, app14) in [
        ("jfif-ycbcr", &c3_123, true, None),
        ("app14-ycbcr", &c3_123, false, Some((1, false))),
        ("default-012-ycbcr", &c3_012, false, None),
    ] {
        let jpg = make_solid(comps, &[140, 90, 180], jfif, app14, 11, 7);
        let d = decode_jpeg(&jpg, &budget).unwrap();
        for px in d.data.as_chunks::<3>().0 {
            assert_close(px, &exp_ycc, 1, 1.0, lbl);
        }
    }

    // 4-comp CMYK (APP14 t=0 and no-APP14, both Adobe inverted-ink convention)
    // and 4-comp YCCK (APP14 t=2), in both 4:4:4 and 4:2:0.
    let c4_444 = [
        CompSpec {
            id: 1,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 2,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 3,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 4,
            h: 1,
            v: 1,
            qt: 0,
        },
    ];
    let c4_420 = [
        CompSpec {
            id: 1,
            h: 2,
            v: 2,
            qt: 0,
        },
        CompSpec {
            id: 2,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 3,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 4,
            h: 2,
            v: 2,
            qt: 0,
        },
    ];
    for (c_ink, m_ink, y_ink, k_ink) in [
        (0u8, 0u8, 0u8, 0u8), // white
        (0, 0, 0, 255),       // black
        (0, 255, 255, 0),     // red
        (255, 0, 255, 0),     // green
        (255, 255, 0, 0),     // blue
        (128, 51, 26, 64),    // mixed
    ] {
        let (ci, mi, yi, ki) = (255 - c_ink, 255 - m_ink, 255 - y_ink, 255 - k_ink);
        let exp = [
            ((u32::from(ci) * u32::from(ki) + 127) / 255) as u8,
            ((u32::from(mi) * u32::from(ki) + 127) / 255) as u8,
            ((u32::from(yi) * u32::from(ki) + 127) / 255) as u8,
        ];
        for (tag, comps) in [("444", &c4_444), ("420", &c4_420)] {
            // Adobe APP14 t=0 CMYK (inverted ink).
            let jpg_cmyk = make_solid(comps, &[ci, mi, yi, ki], false, Some((0, false)), 17, 13);
            let d = decode_jpeg(&jpg_cmyk, &budget).unwrap();
            assert_eq!(d.spec.format, PixelFormat::RGB8);
            assert_close(&d.data[..3], &exp, 1, 1.0, &format!("adobe-cmyk-{tag}"));
            let z = zune_decode(&jpg_cmyk, ColorSpace::RGB, true)
                .unwrap_or_else(|e| panic!("adobe-cmyk-{tag} zune: {e}"));
            assert_close(&d.data, &z, 2, 1.0, &format!("adobe-cmyk-{tag} vs zune"));

            // Adobe APP14 t=2 YCCK: encode (c_ink, m_ink, y_ink) as YCbCr, K = ki.
            let (cf, mf, yf) = (f64::from(c_ink), f64::from(m_ink), f64::from(y_ink));
            let yy = (0.299 * cf + 0.587 * mf + 0.114 * yf)
                .round()
                .clamp(0.0, 255.0) as u8;
            let cb = (128.0 - 0.168736 * cf - 0.331264 * mf + 0.5 * yf)
                .round()
                .clamp(0.0, 255.0) as u8;
            let cr = (128.0 + 0.5 * cf - 0.418688 * mf - 0.081312 * yf)
                .round()
                .clamp(0.0, 255.0) as u8;
            let jpg_ycck = make_solid(comps, &[yy, cb, cr, ki], false, Some((2, false)), 17, 13);
            let dy = decode_jpeg(&jpg_ycck, &budget).unwrap();
            assert_close(&dy.data[..3], &exp, 2, 2.0, &format!("adobe-ycck-{tag}"));
            let z = zune_decode(&jpg_ycck, ColorSpace::RGB, true)
                .unwrap_or_else(|e| panic!("adobe-ycck-{tag} zune: {e}"));
            assert_close(&dy.data, &z, 2, 1.0, &format!("adobe-ycck-{tag} vs zune"));
        }

        // 4-comp CMYK without APP14 also uses Adobe inverted-ink convention
        // (matching zune-jpeg 0.5, image 0.25, and ImageMagick/libjpeg-turbo).
        let jpg_raw = make_solid(&c4_444, &[ci, mi, yi, ki], false, None, 8, 8);
        let dr = decode_jpeg(&jpg_raw, &budget).unwrap();
        assert_close(&dr.data[..3], &exp, 1, 1.0, "no-app14-cmyk");
        let zr = zune_decode(&jpg_raw, ColorSpace::RGB, true).unwrap();
        assert_close(&dr.data, &zr, 2, 1.0, "no-app14-cmyk vs zune");
    }

    // Invalid APP14 color transforms rejected safely.
    for bad_t in [2u8, 3, 255] {
        let jpg = make_solid(&c3_123, &[100, 100, 100], false, Some((bad_t, false)), 8, 8);
        assert!(
            decode_jpeg(&jpg, &budget).is_err(),
            "3-comp APP14 t={bad_t}"
        );
    }
    for bad_t in [1u8, 3, 255] {
        let jpg = make_solid(
            &c4_444,
            &[100, 100, 100, 100],
            false,
            Some((bad_t, false)),
            8,
            8,
        );
        assert!(
            decode_jpeg(&jpg, &budget).is_err(),
            "4-comp APP14 t={bad_t}"
        );
    }
}

#[test]
fn e2e_dqt_16bit_huffman_16bit_and_idct_f64_reference() {
    let budget = ResourceBudget::default();
    let dc = EncHuff::std_dc();
    let ac = EncHuff::std_ac();
    let comp = [CompSpec {
        id: 1,
        h: 1,
        v: 1,
        qt: 0,
    }];

    let encode_gray_block =
        |blk: &[i16; 64], qt: &[u16; 64], is_16: bool, dc_h: &EncHuff, ac_h: &EncHuff| -> Vec<u8> {
            let mut jpg = vec![0xFF, 0xD8, 0xFF, 0x01]; // include TEM marker
            jpg.push(0xFF); // extra 0xFF fill byte before DQT
            push_dqt_multi(&mut jpg, &[(0, is_16, qt)]);
            jpg.extend_from_slice(&[0xFF, 0xFF]); // extra fill bytes before SOF1
            push_sof(&mut jpg, 0xC1, 8, 8, 8, &comp);
            push_dht_multi(&mut jpg, &[(0, 0, dc_h), (1, 0, ac_h)]);
            push_sos_hdr(&mut jpg, &[(1, 0, 0)], 0, 63, 0, 0);
            let mut bw = BitWriter::new();
            let mut pred = 0;
            encode_block_seq(&mut bw, dc_h, ac_h, blk, &mut pred);
            jpg.extend(bw.finish());
            jpg.extend_from_slice(&[0xFF, 0xFF, 0xD9]);
            jpg
        };

    // 1. Deterministic pseudo-random blocks vs exact f64 ITU-T T.81 IDCT (<= 1 LSB),
    //    plus 8-bit vs 16-bit DQT bit-exact equivalence.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 32) as u32
    };
    for case in 0..40 {
        let mut blk = [0i16; 64];
        blk[0] = (next_u32() % 121) as i16 - 60;
        for cell in &mut blk[1..] {
            if next_u32() % 3 == 0 {
                *cell = (next_u32() % 41) as i16 - 20;
            }
        }
        let j8 = encode_gray_block(&blk, &Q_LUMA, false, &dc, &ac);
        let j16 = encode_gray_block(&blk, &Q_LUMA, true, &dc, &ac);
        let d8 = decode_jpeg(&j8, &budget).unwrap();
        let d16 = decode_jpeg(&j16, &budget).unwrap();
        assert_eq!(d8.data, d16.data, "case {case}: 8-bit vs 16-bit DQT");

        let ref_f = idct_f64_block(&blk, &Q_LUMA);
        let ref_u8: Vec<u8> = ref_f
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        assert_close(&d8.data, &ref_u8, 1, 0.25, &format!("idct f64 case {case}"));
    }

    // 2. Straddle the i32/i64 safe-magnitude boundary (1023, 1024, 1100, 1101, 2000)
    //    and test extreme 16-bit DQT (q = 65535) exact cancellation:
    //    DC = +M, x[0,4] = -M => even cols {0,3,4,7} cancel to 0 (sample 128),
    //    cols {1,2,5,6} equal +2M/8 (saturate to 255)!
    for &(coeff, q) in &[
        (1023i16, 1u16),
        (512, 2),      // 1024
        (550, 2),      // 1100
        (367, 3),      // 1101
        (100, 300),    // 30_000 (16-bit DQT > 255)
        (1000, 65535), // 65_535_000 (would overflow i32 IDCT without i64 fallback)
    ] {
        let mut blk = [0i16; 64];
        blk[0] = coeff;
        blk[4] = -coeff;
        let mut qt = [1u16; 64];
        qt[0] = q;
        qt[4] = q;
        let jpg = encode_gray_block(&blk, &qt, true, &dc, &ac);
        let d = decode_jpeg(&jpg, &budget).unwrap();
        for r in 0..8 {
            for c in 0..8 {
                let exp = if matches!(c, 0 | 3 | 4 | 7) { 128 } else { 255 };
                assert_eq!(d.data[r * 8 + c], exp, "coeff={coeff} q={q} ({r},{c})");
            }
        }
    }

    // Also test 16-bit DQT > 255 with moderate values vs exact f64 & zune-jpeg.
    {
        let mut qt = [300u16; 64];
        qt[0] = 400;
        let mut blk = [0i16; 64];
        blk[0] = -1;
        blk[1] = 1;
        blk[8] = -1;
        let jpg = encode_gray_block(&blk, &qt, true, &dc, &ac);
        let d = decode_jpeg(&jpg, &budget).unwrap();
        let ref_u8: Vec<u8> = idct_f64_block(&blk, &qt)
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        assert_close(&d.data, &ref_u8, 1, 0.25, "16-bit DQT >255 vs f64");
        if let Ok(z) = zune_decode(&jpg, ColorSpace::Luma, true) {
            assert_close(&d.data, &z, 2, 0.5, "16-bit DQT >255 vs zune");
        }
    }

    // 3. Custom Huffman table exercising:
    //    - code_len = 1, size = 8 (0x08) and code_len = 2, size = 9 (0x09) (bypass fast_ac)
    //    - code lengths 10, 11, 12, 15, and 16 (including 16-bit EOB 0x00!)
    {
        let mut bits = [0u8; 16];
        bits[0] = 1; // len 1: 0x08 (0)
        bits[1] = 1; // len 2: 0x09 (10)
        bits[9] = 1; // len 10: 0x01
        bits[10] = 1; // len 11: 0x12
        bits[11] = 1; // len 12: 0x23
        bits[14] = 1; // len 15: 0xF0 (ZRL)
        bits[15] = 2; // len 16: 0x04, 0x00 (EOB)
        let vals = vec![0x08, 0x09, 0x01, 0x12, 0x23, 0xF0, 0x04, 0x00];
        let custom_ac = EncHuff::new(bits, vals);
        let q_one = [1u16; 64];
        let mut blk = [0i16; 64];
        blk[ZIGZAG[1]] = 200; // run=0, size=8 (0x08)
        blk[ZIGZAG[2]] = -300; // run=0, size=9 (0x09)
        blk[ZIGZAG[3]] = 1; // run=0, size=1 (0x01, len 10)
        blk[ZIGZAG[5]] = -3; // run=1, size=2 (0x12, len 11)
        blk[ZIGZAG[8]] = 5; // run=2, size=3 (0x23, len 12)
        blk[ZIGZAG[25]] = -12; // run=16 -> ZRL (len 15) + 0x04 (len 16)
        // followed by 16-bit EOB 0x00!
        let j_custom = encode_gray_block(&blk, &q_one, false, &dc, &custom_ac);
        let j_std = encode_gray_block(&blk, &q_one, false, &dc, &ac);
        assert_eq!(
            decode_jpeg(&j_custom, &budget).unwrap().data,
            decode_jpeg(&j_std, &budget).unwrap().data,
            "custom 1..=16-bit Huffman table must match standard table"
        );

        // Also a DC-only block using the 16-bit EOB code.
        let dc_only = [0i16; 64];
        let j_dc = encode_gray_block(&dc_only, &q_one, false, &dc, &custom_ac);
        assert!(
            decode_jpeg(&j_dc, &budget)
                .unwrap()
                .data
                .iter()
                .all(|&b| b == 128)
        );
    }

    // 4. Heavy 0xFF 0x00 byte-stuffing across 16 consecutive blocks (using 16-bit
    //    high-prefix codes that emit runs of 1-bits -> 0xFF 0x00 at every alignment).
    {
        let q_one = [1u16; 64];
        let mut jpg = vec![0xFF, 0xD8];
        push_dqt_multi(&mut jpg, &[(0, false, &q_one)]);
        push_sof(&mut jpg, 0xC0, 8, 128, 8, &comp);
        push_dht_multi(&mut jpg, &[(0, 0, &dc), (1, 0, &ac)]);
        push_sos_hdr(&mut jpg, &[(1, 0, 0)], 0, 63, 0, 0);
        let mut bw = BitWriter::new();
        let mut pred = 0;
        for i in 0..16 {
            let mut blk = [0i16; 64];
            blk[0] = if i % 2 == 0 { 1023 } else { -1024 }; // diff = +-2047 (all 1s / all 0s)
            blk[ZIGZAG[16]] = 511; // 0xF9 is a 16-bit code starting with many 1s
            blk[ZIGZAG[32]] = 1023; // 0xFA + 10 one-bits
            encode_block_seq(&mut bw, &dc, &ac, &blk, &mut pred);
        }
        let ent = bw.finish();
        let stuffed = ent.windows(2).filter(|w| *w == [0xFF, 0x00]).count();
        assert!(stuffed >= 20, "expected heavy byte stuffing, got {stuffed}");
        jpg.extend(ent);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        let d = decode_jpeg(&jpg, &budget).unwrap();
        let z = zune_decode(&jpg, ColorSpace::Luma, true).unwrap();
        assert_close(&d.data, &z, 2, 0.5, "heavy 0xFF 0x00 stuffing vs zune");
    }
}

#[test]
fn e2e_restart_markers_and_malformed_truncated_matrix() {
    let budget = ResourceBudget::default();
    let dc = EncHuff::std_dc();
    let ac = EncHuff::std_ac();
    let (w, h) = (33u16, 19u16);
    let planes = smooth_ycbcr_planes(usize::from(w), usize::from(h));
    let comps = [
        CompSpec {
            id: 1,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 2,
            h: 1,
            v: 1,
            qt: 1,
        },
        CompSpec {
            id: 3,
            h: 1,
            v: 1,
            qt: 1,
        },
    ];
    let qts = [&Q_LUMA, &Q_CHROMA, &Q_CHROMA];
    let (_, _, mx, my, cblocks) =
        build_comp_blocks(usize::from(w), usize::from(h), &comps, &planes, &qts);

    let build_dri = |dri: u16, extra_ff: usize, trailing_rst: bool| -> Vec<u8> {
        let mut jpg = vec![0xFF, 0xD8];
        push_jfif(&mut jpg);
        push_dqt_multi(&mut jpg, &[(0, false, &Q_LUMA), (1, false, &Q_CHROMA)]);
        push_sof(&mut jpg, 0xC0, 8, w, h, &comps);
        push_dht_multi(&mut jpg, &[(0, 0, &dc), (1, 0, &ac)]);
        push_dri(&mut jpg, dri);
        push_sos_hdr(&mut jpg, &[(1, 0, 0), (2, 0, 0), (3, 0, 0)], 0, 63, 0, 0);
        jpg.extend(encode_seq_scan_bytes(
            &comps,
            &cblocks,
            &[0, 1, 2],
            (mx, my),
            (&dc, &ac),
            dri,
            extra_ff,
        ));
        if trailing_rst {
            jpg.extend_from_slice(&[0xFF, 0xD7]);
        }
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg
    };

    let base = decode_jpeg(&build_dri(0, 0, false), &budget).unwrap();
    for dri in [1u16, 2, 3, 7, 8, 9, 16, 65_535] {
        let d = decode_jpeg(&build_dri(dri, 0, false), &budget).unwrap();
        assert_eq!(d.data, base.data, "DRI={dri}");
    }
    // 0xFF fill bytes before RST and optional trailing RST before EOI.
    assert_eq!(
        decode_jpeg(&build_dri(1, 2, true), &budget).unwrap().data,
        base.data
    );

    // Corrupt RST: wrong RST index, missing RST, extra garbage byte before RST, premature EOI.
    let dri1 = build_dri(1, 0, false);
    let rst0_pos = dri1.windows(2).position(|p| p == [0xFF, 0xD0]).unwrap();
    let mut wrong_rst = dri1.clone();
    wrong_rst[rst0_pos + 1] = 0xD1;
    assert!(decode_jpeg(&wrong_rst, &budget).is_err(), "wrong RST");

    let mut missing_rst = dri1.clone();
    missing_rst.drain(rst0_pos..rst0_pos + 2);
    assert!(decode_jpeg(&missing_rst, &budget).is_err(), "missing RST");

    let mut garbage_rst = dri1.clone();
    garbage_rst.insert(rst0_pos, 0x42);
    assert!(
        decode_jpeg(&garbage_rst, &budget).is_err(),
        "garbage before RST"
    );

    let mut early_eoi = dri1[..rst0_pos].to_vec();
    early_eoi.extend_from_slice(&[0xFF, 0xD9]);
    assert!(decode_jpeg(&early_eoi, &budget).is_err(), "premature EOI");

    // Exhaustive every-prefix truncation of a compact valid SOF0 and SOF2 JPEG.
    let g_comp = [CompSpec {
        id: 1,
        h: 1,
        v: 1,
        qt: 0,
    }];
    let (_, _, gmx, gmy, gcb) = build_comp_blocks(8, 8, &g_comp, &[vec![128u8; 64]], &[&Q_LUMA]);
    let tiny_sof0 = build_simple_seq_jpeg(0xC0, 8, 8, &g_comp, &gcb, (gmx, gmy), None);
    assert!(decode_jpeg(&tiny_sof0, &budget).is_ok());
    for cut in 0..tiny_sof0.len() {
        assert!(
            decode_jpeg(&tiny_sof0[..cut], &budget).is_err(),
            "SOF0 prefix cut={cut} must fail"
        );
    }

    // Helper for compact single-component malformed streams.
    let wrap_gray = |extra_before_sos: &[u8],
                     sof_marker: u8,
                     prec: u8,
                     sos_tail: (u8, u8, u8, u8),
                     entropy: &[u8]|
     -> Vec<u8> {
        let mut j = vec![0xFF, 0xD8];
        push_dqt_multi(&mut j, &[(0, false, &Q_LUMA)]);
        push_sof(&mut j, sof_marker, prec, 8, 8, &g_comp);
        push_dht_multi(&mut j, &[(0, 0, &dc), (1, 0, &ac)]);
        j.extend_from_slice(extra_before_sos);
        push_sos_hdr(
            &mut j,
            &[(1, 0, 0)],
            sos_tail.0,
            sos_tail.1,
            sos_tail.2,
            sos_tail.3,
        );
        j.extend_from_slice(entropy);
        j.extend_from_slice(&[0xFF, 0xD9]);
        j
    };

    // Unsupported markers & precisions.
    for m in [0xC3u8, 0xC5, 0xC9, 0xCB, 0xCF] {
        let err = decode_jpeg(&wrap_gray(&[], m, 8, (0, 63, 0, 0), &[0]), &budget).unwrap_err();
        assert!(
            matches!(err, ImgError::UnsupportedFeature { .. }),
            "SOF 0x{m:02X}: {err}"
        );
    }
    for prec in [12u8, 16] {
        let err =
            decode_jpeg(&wrap_gray(&[], 0xC1, prec, (0, 63, 0, 0), &[0]), &budget).unwrap_err();
        assert!(
            matches!(err, ImgError::UnsupportedFeature { .. }),
            "prec {prec}: {err}"
        );
    }
    // DAC & DNL.
    for seg in [
        &[0xFFu8, 0xCC, 0x00, 0x04, 0x00, 0x00][..],
        &[0xFF, 0xDC, 0x00, 0x04, 0x00, 0x08],
    ] {
        let err = decode_jpeg(&wrap_gray(seg, 0xC0, 8, (0, 63, 0, 0), &[0]), &budget).unwrap_err();
        assert!(
            matches!(err, ImgError::UnsupportedFeature { .. }),
            "seg: {err}"
        );
    }
    // 2-component JPEG -> UnsupportedFeature.
    {
        let mut j = vec![0xFF, 0xD8];
        push_dqt_multi(&mut j, &[(0, false, &Q_LUMA)]);
        push_sof(
            &mut j,
            0xC0,
            8,
            8,
            8,
            &[
                CompSpec {
                    id: 1,
                    h: 1,
                    v: 1,
                    qt: 0,
                },
                CompSpec {
                    id: 2,
                    h: 1,
                    v: 1,
                    qt: 0,
                },
            ],
        );
        push_dht_multi(&mut j, &[(0, 0, &dc), (1, 0, &ac)]);
        push_sos_hdr(&mut j, &[(1, 0, 0), (2, 0, 0)], 0, 63, 0, 0);
        j.extend_from_slice(&[0x00, 0xFF, 0xD9]);
        assert!(matches!(
            decode_jpeg(&j, &budget).unwrap_err(),
            ImgError::UnsupportedFeature { .. }
        ));
    }

    // Malformed segments & entropy cases.
    let mut dup_sof = Vec::new();
    push_sof(&mut dup_sof, 0xC0, 8, 8, 8, &g_comp);
    let mut zero_q = Q_LUMA;
    zero_q[10] = 0;
    let mut zero_dqt = Vec::new();
    push_dqt_multi(&mut zero_dqt, &[(0, false, &zero_q)]);
    let mut zero_dqt16 = Vec::new();
    push_dqt_multi(&mut zero_dqt16, &[(0, true, &zero_q)]);
    let mut oversub_dht = vec![0x00u8, 3]; // 3 codes of length 1 > 2!
    oversub_dht.extend_from_slice(&[0u8; 15]);
    oversub_dht.extend_from_slice(&[0, 1, 2]);
    let mut oversub_seg = Vec::new();
    push_marker_seg(&mut oversub_seg, 0xC4, &oversub_dht);
    let mut big_dht = vec![0x00u8];
    big_dht.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 200, 100, 0, 0, 0, 0, 0, 0]);
    big_dht.resize(17 + 300, 0);
    let mut big_dht_seg = Vec::new();
    push_marker_seg(&mut big_dht_seg, 0xC4, &big_dht);

    let bad_cases: Vec<(&str, Vec<u8>)> = vec![
        ("non-jpeg", b"P6\n1 1\n255\n\x00\x00\x00".to_vec()),
        ("empty-entropy", wrap_gray(&[], 0xC0, 8, (0, 63, 0, 0), &[])),
        (
            "ff-ff-00",
            wrap_gray(&[], 0xC0, 8, (0, 63, 0, 0), &[0xFF, 0xFF, 0x00, 0x00]),
        ),
        (
            "invalid-huff-all-ones",
            wrap_gray(&[], 0xC0, 8, (0, 63, 0, 0), &[0xFF, 0x00, 0xFF, 0x00]),
        ),
        (
            "dup-sof",
            wrap_gray(&dup_sof, 0xC0, 8, (0, 63, 0, 0), &[0x00]),
        ),
        (
            "empty-dqt",
            wrap_gray(&[0xFF, 0xDB, 0x00, 0x02], 0xC0, 8, (0, 63, 0, 0), &[0x00]),
        ),
        (
            "empty-dht",
            wrap_gray(&[0xFF, 0xC4, 0x00, 0x02], 0xC0, 8, (0, 63, 0, 0), &[0x00]),
        ),
        (
            "bad-dqt-pq",
            wrap_gray(
                &[0xFF, 0xDB, 0x00, 0x03, 0x20],
                0xC0,
                8,
                (0, 63, 0, 0),
                &[0x00],
            ),
        ),
        (
            "bad-dqt-tq",
            wrap_gray(
                &[0xFF, 0xDB, 0x00, 0x03, 0x04],
                0xC0,
                8,
                (0, 63, 0, 0),
                &[0x00],
            ),
        ),
        (
            "trunc-dqt-8",
            wrap_gray(
                &[0xFF, 0xDB, 0x00, 0x05, 0x00, 1, 1],
                0xC0,
                8,
                (0, 63, 0, 0),
                &[0x00],
            ),
        ),
        (
            "trunc-dqt-16",
            wrap_gray(
                &[0xFF, 0xDB, 0x00, 0x05, 0x10, 0, 1],
                0xC0,
                8,
                (0, 63, 0, 0),
                &[0x00],
            ),
        ),
        (
            "zero-dqt-8",
            wrap_gray(&zero_dqt, 0xC0, 8, (0, 63, 0, 0), &[0x00]),
        ),
        (
            "zero-dqt-16",
            wrap_gray(&zero_dqt16, 0xC0, 8, (0, 63, 0, 0), &[0x00]),
        ),
        (
            "oversub-dht",
            wrap_gray(&oversub_seg, 0xC0, 8, (0, 63, 0, 0), &[0x00]),
        ),
        (
            "dht-over-256",
            wrap_gray(&big_dht_seg, 0xC0, 8, (0, 63, 0, 0), &[0x00]),
        ),
        (
            "seq-bad-ss",
            wrap_gray(&[], 0xC0, 8, (1, 63, 0, 0), &[0x00]),
        ),
        (
            "seq-bad-se",
            wrap_gray(&[], 0xC0, 8, (0, 62, 0, 0), &[0x00]),
        ),
        (
            "seq-bad-al",
            wrap_gray(&[], 0xC0, 8, (0, 63, 0, 1), &[0x00]),
        ),
        (
            "prog-dc-se1",
            wrap_gray(&[], 0xC2, 8, (0, 1, 0, 0), &[0x00]),
        ),
        (
            "prog-ss-gt-se",
            wrap_gray(&[], 0xC2, 8, (10, 5, 0, 0), &[0x00]),
        ),
        (
            "prog-se-64",
            wrap_gray(&[], 0xC2, 8, (1, 64, 0, 0), &[0x00]),
        ),
        (
            "prog-al-14",
            wrap_gray(&[], 0xC2, 8, (0, 0, 0, 14), &[0x00]),
        ),
        (
            "prog-ah-14",
            wrap_gray(&[], 0xC2, 8, (0, 0, 14, 13), &[0x00]),
        ),
        (
            "prog-ah-mismatch",
            wrap_gray(&[], 0xC2, 8, (0, 0, 3, 1), &[0x00]),
        ),
        (
            "prog-no-dc-scan",
            wrap_gray(&[], 0xC2, 8, (1, 63, 0, 0), &[0b1010_1111]),
        ),
    ];
    for (name, bytes) in bad_cases {
        assert!(
            decode_jpeg(&bytes, &budget).is_err(),
            "{name} must be rejected"
        );
    }

    // DC category 16, sequential AC EOB1 (0x10), AC ZRL overflow (4x ZRL = k=65),
    // progressive DC/AC Al=13 overflow, progressive AC refine s=2.
    let full = EncHuff::full_9bit();
    let mut full_dht = Vec::new();
    push_dht_multi(&mut full_dht, &[(0, 0, &full), (1, 0, &full)]);
    {
        let mut bw = BitWriter::new();
        bw.write_sym(&full, 16);
        assert!(
            decode_jpeg(
                &wrap_gray(&full_dht, 0xC0, 8, (0, 63, 0, 0), &bw.finish()),
                &budget
            )
            .is_err()
        );

        let mut bw = BitWriter::new();
        bw.write_sym(&full, 0);
        bw.write_sym(&full, 0x10); // EOB1 invalid in sequential
        assert!(
            decode_jpeg(
                &wrap_gray(&full_dht, 0xC0, 8, (0, 63, 0, 0), &bw.finish()),
                &budget
            )
            .is_err()
        );

        let mut bw = BitWriter::new();
        bw.write_sym(&full, 0);
        for _ in 0..4 {
            bw.write_sym(&full, 0xF0); // k: 1 -> 17 -> 33 -> 49 -> 65 > 64
        }
        assert!(
            decode_jpeg(
                &wrap_gray(&full_dht, 0xC0, 8, (0, 63, 0, 0), &bw.finish()),
                &budget
            )
            .is_err()
        );

        // Progressive DC Al=13 with value 4 (4 << 13 = 32768 > i16::MAX).
        let mut bw = BitWriter::new();
        bw.write_sym(&full, 3);
        bw.write_bits(4, 3);
        assert!(
            decode_jpeg(
                &wrap_gray(&full_dht, 0xC2, 8, (0, 0, 0, 13), &bw.finish()),
                &budget
            )
            .is_err()
        );

        // Progressive AC refine with invalid size=2.
        let mut bw = BitWriter::new();
        bw.write_sym(&full, 0x02);
        assert!(
            decode_jpeg(
                &wrap_gray(&full_dht, 0xC2, 8, (1, 63, 1, 0), &bw.finish()),
                &budget
            )
            .is_err()
        );
    }

    // Missing DQT, missing DHT, extra SOS after complete sequential scan,
    // multi-scan missing component, duplicate component across sequential scans,
    // duplicate SOF/SOS component ID, unknown SOS component ID, progressive AC Ns=2.
    {
        let mut no_dqt = vec![0xFF, 0xD8];
        push_sof(&mut no_dqt, 0xC0, 8, 8, 8, &g_comp);
        push_dht_multi(&mut no_dqt, &[(0, 0, &dc), (1, 0, &ac)]);
        push_sos_hdr(&mut no_dqt, &[(1, 0, 0)], 0, 63, 0, 0);
        no_dqt.extend_from_slice(&[0x00, 0xFF, 0xD9]);
        assert!(decode_jpeg(&no_dqt, &budget).is_err(), "missing DQT");

        let mut no_dht = vec![0xFF, 0xD8];
        push_dqt_multi(&mut no_dht, &[(0, false, &Q_LUMA)]);
        push_sof(&mut no_dht, 0xC0, 8, 8, 8, &g_comp);
        push_sos_hdr(&mut no_dht, &[(1, 0, 0)], 0, 63, 0, 0);
        no_dht.extend_from_slice(&[0x00, 0xFF, 0xD9]);
        assert!(decode_jpeg(&no_dht, &budget).is_err(), "missing DHT");

        let mut extra_sos = tiny_sof0[..tiny_sof0.len() - 2].to_vec();
        push_sos_hdr(&mut extra_sos, &[(1, 0, 0)], 0, 63, 0, 0);
        extra_sos.extend_from_slice(&[0x00, 0xFF, 0xD9]);
        assert!(decode_jpeg(&extra_sos, &budget).is_err(), "extra SOS");

        let c3 = [
            CompSpec {
                id: 1,
                h: 1,
                v: 1,
                qt: 0,
            },
            CompSpec {
                id: 2,
                h: 1,
                v: 1,
                qt: 0,
            },
            CompSpec {
                id: 3,
                h: 1,
                v: 1,
                qt: 0,
            },
        ];
        let mut ms_miss = vec![0xFF, 0xD8];
        push_dqt_multi(&mut ms_miss, &[(0, false, &Q_LUMA)]);
        push_sof(&mut ms_miss, 0xC0, 8, 8, 8, &c3);
        push_dht_multi(&mut ms_miss, &[(0, 0, &dc), (1, 0, &ac)]);
        push_sos_hdr(&mut ms_miss, &[(1, 0, 0)], 0, 63, 0, 0);
        let mut bw = BitWriter::new();
        let mut p = 0;
        encode_block_seq(&mut bw, &dc, &ac, &[0; 64], &mut p);
        let one_blk = bw.finish();
        ms_miss.extend_from_slice(&one_blk);
        let mut ms_dup = ms_miss.clone();
        ms_miss.extend_from_slice(&[0xFF, 0xD9]);
        assert!(
            decode_jpeg(&ms_miss, &budget).is_err(),
            "multi-scan missing comp"
        );

        push_sos_hdr(&mut ms_dup, &[(1, 0, 0)], 0, 63, 0, 0);
        ms_dup.extend_from_slice(&one_blk);
        ms_dup.extend_from_slice(&[0xFF, 0xD9]);
        assert!(
            decode_jpeg(&ms_dup, &budget).is_err(),
            "multi-scan dup comp"
        );

        let mut prog_ac_ns2 = vec![0xFF, 0xD8];
        push_dqt_multi(&mut prog_ac_ns2, &[(0, false, &Q_LUMA)]);
        push_sof(&mut prog_ac_ns2, 0xC2, 8, 8, 8, &c3);
        push_dht_multi(&mut prog_ac_ns2, &[(0, 0, &dc), (1, 0, &ac)]);
        push_sos_hdr(&mut prog_ac_ns2, &[(1, 0, 0), (2, 0, 0)], 1, 5, 0, 0);
        prog_ac_ns2.extend_from_slice(&[0x00, 0xFF, 0xD9]);
        assert!(decode_jpeg(&prog_ac_ns2, &budget).is_err(), "prog AC Ns=2");

        // Duplicate SOF component ID, duplicate SOS component ID, unknown SOS component ID,
        // and SOS before SOF.
        let mut dup_sof_cid = vec![0xFF, 0xD8];
        push_dqt_multi(&mut dup_sof_cid, &[(0, false, &Q_LUMA)]);
        push_sof(
            &mut dup_sof_cid,
            0xC0,
            8,
            8,
            8,
            &[
                CompSpec {
                    id: 1,
                    h: 1,
                    v: 1,
                    qt: 0,
                },
                CompSpec {
                    id: 1,
                    h: 1,
                    v: 1,
                    qt: 0,
                },
                CompSpec {
                    id: 3,
                    h: 1,
                    v: 1,
                    qt: 0,
                },
            ],
        );
        push_dht_multi(&mut dup_sof_cid, &[(0, 0, &dc), (1, 0, &ac)]);
        push_sos_hdr(
            &mut dup_sof_cid,
            &[(1, 0, 0), (1, 0, 0), (3, 0, 0)],
            0,
            63,
            0,
            0,
        );
        dup_sof_cid.extend_from_slice(&[0x00, 0xFF, 0xD9]);
        assert!(decode_jpeg(&dup_sof_cid, &budget).is_err(), "dup SOF cid");

        for (lbl, hdr) in [
            ("dup SOS cid", &[(1u8, 0u8, 0u8), (1, 0, 0), (3, 0, 0)][..]),
            ("unknown SOS cid", &[(1, 0, 0), (2, 0, 0), (9, 0, 0)][..]),
            ("bad SOS td", &[(1, 4, 0), (2, 0, 0), (3, 0, 0)][..]),
            ("bad SOS ta", &[(1, 0, 4), (2, 0, 0), (3, 0, 0)][..]),
        ] {
            let mut j = vec![0xFF, 0xD8];
            push_dqt_multi(&mut j, &[(0, false, &Q_LUMA)]);
            push_sof(&mut j, 0xC0, 8, 8, 8, &c3);
            push_dht_multi(&mut j, &[(0, 0, &dc), (1, 0, &ac)]);
            push_sos_hdr(&mut j, hdr, 0, 63, 0, 0);
            j.extend_from_slice(&[0x00, 0xFF, 0xD9]);
            assert!(decode_jpeg(&j, &budget).is_err(), "{lbl}");
        }

        let mut sos_first = vec![0xFF, 0xD8];
        push_dqt_multi(&mut sos_first, &[(0, false, &Q_LUMA)]);
        push_dht_multi(&mut sos_first, &[(0, 0, &dc), (1, 0, &ac)]);
        push_sos_hdr(&mut sos_first, &[(1, 0, 0)], 0, 63, 0, 0);
        sos_first.extend_from_slice(&one_blk);
        push_sof(&mut sos_first, 0xC0, 8, 8, 8, &g_comp);
        sos_first.extend_from_slice(&[0xFF, 0xD9]);
        assert!(decode_jpeg(&sos_first, &budget).is_err(), "SOS before SOF");

        // DC i16 accumulation overflow across 2 blocks (20_000 + 20_000 = 40_000 > i16::MAX).
        let mut dc_ovf = vec![0xFF, 0xD8];
        push_dqt_multi(&mut dc_ovf, &[(0, false, &Q_LUMA)]);
        push_sof(&mut dc_ovf, 0xC1, 8, 16, 8, &g_comp);
        push_dht_multi(&mut dc_ovf, &[(0, 0, &full), (1, 0, &full)]);
        push_sos_hdr(&mut dc_ovf, &[(1, 0, 0)], 0, 63, 0, 0);
        let mut bw = BitWriter::new();
        for _ in 0..2 {
            let (s, b) = coeff_cat_bits(20_000);
            bw.write_sym(&full, s);
            bw.write_bits(b, s);
            bw.write_sym(&full, 0x00);
        }
        dc_ovf.extend(bw.finish());
        dc_ovf.extend_from_slice(&[0xFF, 0xD9]);
        assert!(decode_jpeg(&dc_ovf, &budget).is_err(), "DC i16 overflow");

        // Progressive SOF2 every-prefix truncation sweep.
        let mut tiny_sof2 = vec![0xFF, 0xD8];
        push_dqt_multi(&mut tiny_sof2, &[(0, false, &Q_LUMA)]);
        push_sof(&mut tiny_sof2, 0xC2, 8, 8, 8, &g_comp);
        push_dht_multi(&mut tiny_sof2, &[(0, 0, &dc), (1, 0, &ac)]);
        push_sos_hdr(&mut tiny_sof2, &[(1, 0, 0)], 0, 0, 0, 0);
        tiny_sof2.push(0b0011_1111); // DC=0 (00) + pad
        push_sos_hdr(&mut tiny_sof2, &[(1, 0, 0)], 1, 63, 0, 0);
        tiny_sof2.push(0b1010_1111); // EOB (1010) + pad
        tiny_sof2.extend_from_slice(&[0xFF, 0xD9]);
        assert!(decode_jpeg(&tiny_sof2, &budget).is_ok());
        for cut in 0..tiny_sof2.len() {
            assert!(
                decode_jpeg(&tiny_sof2[..cut], &budget).is_err(),
                "SOF2 prefix cut={cut} must fail"
            );
        }
    }
}

#[test]
fn e2e_metadata_icc_exif_orientation_xmp_gainmap_mpf() {
    let budget = ResourceBudget::default();
    let (w, h) = (16u16, 12u16);
    let planes = smooth_ycbcr_planes(usize::from(w), usize::from(h));
    let comps = [
        CompSpec {
            id: 1,
            h: 2,
            v: 2,
            qt: 0,
        },
        CompSpec {
            id: 2,
            h: 1,
            v: 1,
            qt: 1,
        },
        CompSpec {
            id: 3,
            h: 1,
            v: 1,
            qt: 1,
        },
    ];
    let (_, _, mx, my, cblocks) = build_comp_blocks(
        usize::from(w),
        usize::from(h),
        &comps,
        &planes,
        &[&Q_LUMA, &Q_CHROMA, &Q_CHROMA],
    );
    let jfif = (
        b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00".as_slice(),
        0xE0,
    );
    let base_jpg = build_simple_seq_jpeg(0xC0, w, h, &comps, &cblocks, (mx, my), Some(jfif));
    let base_dec = decode_jpeg(&base_jpg, &budget).unwrap();

    let inject_icc = |chunks: &[&[u8]]| -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        for &c in chunks {
            let mut pl = Vec::from(&b"ICC_PROFILE\0"[..]);
            pl.extend_from_slice(c);
            push_marker_seg(&mut out, 0xE2, &pl);
        }
        out.extend_from_slice(&base_jpg[2..]);
        out
    };

    // Out-of-order 3-chunk ICC (3, 1, 2) reassembles cleanly.
    let ooo = inject_icc(&[b"\x03\x03CCC", b"\x01\x03AAA", b"\x02\x03BBB"]);
    let d_ooo = decode_jpeg(&ooo, &budget).unwrap();
    assert_eq!(
        d_ooo.spec.color.icc_profile.as_deref(),
        Some(&b"AAABBBCCC"[..])
    );
    assert_eq!(d_ooo.data, base_dec.data);

    // Malformed / incomplete / duplicate / empty ICC chunks yield None without failing decode.
    for (lbl, chunks) in [
        ("empty", &[&b"\x01\x01"[..]][..]),
        ("incomplete", &[&b"\x01\x02AAA"[..]][..]),
        (
            "duplicate",
            &[&b"\x01\x02A"[..], &b"\x01\x02B"[..], &b"\x02\x02C"[..]][..],
        ),
        ("dup-single", &[&b"\x01\x01A"[..], &b"\x01\x01B"[..]][..]),
        (
            "mismatch-count",
            &[&b"\x01\x02A"[..], &b"\x02\x03B"[..]][..],
        ),
        ("seq-zero", &[&b"\x00\x01A"[..]][..]),
        ("count-zero", &[&b"\x01\x00A"[..]][..]),
        ("seq-gt-count", &[&b"\x02\x01A"[..]][..]),
        ("short-hdr", &[&b"\x01"[..]][..]),
    ] {
        let d = decode_jpeg(&inject_icc(chunks), &budget).unwrap();
        assert!(
            d.spec.color.icc_profile.is_none(),
            "ICC {lbl} should be None"
        );
        assert_eq!(d.data, base_dec.data);
    }

    // Combined multi-chunk ICC + EXIF orientation + UltraHDR XMP + MPF secondary JPEG gain map.
    let big_icc: Vec<u8> = (0..JPEG_ICC_MAX_CHUNK_BYTES + 777)
        .map(|i| ((i * 17 + 3) & 0xFF) as u8)
        .collect();
    let g_comp = [CompSpec {
        id: 1,
        h: 1,
        v: 1,
        qt: 0,
    }];
    let (_, _, smx, smy, scb) = build_comp_blocks(8, 6, &g_comp, &[vec![180u8; 48]], &[&Q_LUMA]);
    let sec_jpg = build_simple_seq_jpeg(0xC0, 8, 6, &g_comp, &scb, (smx, smy), Some(jfif));
    let xmp =
        br#"<x:xmpmeta xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0"/>"#;
    let gm = GainMap {
        kind: GainMapKind::UltraHdrXmp,
        image_format: GainMapImageFormat::Jpeg,
        image_data: Arc::from(sec_jpg.as_slice()),
        width: Some(8),
        height: Some(6),
        iso_21496: None,
        xmp: Some(Arc::from(&xmp[..])),
        primary_xmp: Some(Arc::from(&xmp[..])),
        av1c: None,
    };
    let exif = build_minimal_exif_orientation(Orientation::Rotate90);
    let remuxed = embed_jpeg_metadata(
        &base_jpg,
        &JpegMetadata {
            icc_profile: Some(&big_icc),
            exif: Some(&exif),
            orientation: Some(Orientation::Rotate270),
            gain_map: Some(&gm),
        },
        &budget,
    )
    .unwrap();
    assert_eq!(sniff_container(&remuxed), ContainerKind::Jpeg);

    let d1 = decode_jpeg(&remuxed, &budget).unwrap();
    let (fmt, d2) = decode_auto(&remuxed, &budget).unwrap();
    let d3 = PreflightedBytes::check(&remuxed, &budget)
        .unwrap()
        .decode_format(CodecFormat::Jpeg)
        .unwrap();
    assert_eq!(fmt, CodecFormat::Jpeg);
    assert_eq!(d1, d2);
    assert_eq!(d1, d3);
    assert_eq!(d1.data, base_dec.data);
    assert_eq!(
        d1.spec.color.icc_profile.as_deref(),
        Some(big_icc.as_slice())
    );
    assert_eq!(d1.spec.orientation, Some(Orientation::Rotate270));
    assert!(d1.spec.has_gain_map);
    let got_gm = d1.gain_map.as_ref().unwrap();
    assert_eq!(got_gm.image_format, GainMapImageFormat::Jpeg);
    let sec_dec = decode_jpeg(&got_gm.image_data, &budget).unwrap();
    assert_eq!(sec_dec.dimensions(), (8, 6));
}

#[test]
fn e2e_resource_budget_limits_b1_to_b10() {
    let default = ResourceBudget::default();
    let (w, h) = (64u16, 64u16);
    let planes = smooth_ycbcr_planes(usize::from(w), usize::from(h));
    let comps = [
        CompSpec {
            id: 1,
            h: 1,
            v: 1,
            qt: 0,
        },
        CompSpec {
            id: 2,
            h: 1,
            v: 1,
            qt: 1,
        },
        CompSpec {
            id: 3,
            h: 1,
            v: 1,
            qt: 1,
        },
    ];
    let (_, _, mx, my, cblocks) = build_comp_blocks(
        usize::from(w),
        usize::from(h),
        &comps,
        &planes,
        &[&Q_LUMA, &Q_CHROMA, &Q_CHROMA],
    );
    let sof0 = build_simple_seq_jpeg(0xC0, w, h, &comps, &cblocks, (mx, my), None);
    let rep0 = check_container_preflight(&sof0, &default).unwrap();

    // Dimensions & pixels.
    assert!(matches!(
        decode_jpeg(
            &sof0,
            &ResourceBudget {
                max_width: 63,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));
    assert!(matches!(
        decode_jpeg(
            &sof0,
            &ResourceBudget {
                max_height: 63,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Height,
            ..
        })
    ));
    assert!(matches!(
        decode_jpeg(
            &sof0,
            &ResourceBudget {
                max_pixels: 4095,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Pixels,
            ..
        })
    ));
    assert!(matches!(
        decode_jpeg(
            &sof0,
            &ResourceBudget {
                max_ifd_entries: 2,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));

    // Exact preflight live-byte boundary on SOF0 4:4:4 (zero extra heap scratch).
    assert!(matches!(
        decode_jpeg(
            &sof0,
            &ResourceBudget {
                max_live_bytes: rep0.estimated_live_bytes - 1,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(
        decode_jpeg(
            &sof0,
            &ResourceBudget {
                max_live_bytes: rep0.estimated_live_bytes,
                ..default.clone()
            }
        )
        .is_ok()
    );

    // SOF2 progressive: rejected when max_live_bytes or max_total_bytes fits SOF0
    // (rep0.estimated_live_bytes) but not the SOF2 i16 coefficient buffer.
    let dc = EncHuff::std_dc();
    let ac = EncHuff::prog_ac_all_eob();
    let mut sof2 = vec![0xFF, 0xD8];
    push_dqt_multi(&mut sof2, &[(0, false, &Q_LUMA), (1, false, &Q_CHROMA)]);
    push_sof(&mut sof2, 0xC2, 8, w, h, &comps);
    push_dht_multi(&mut sof2, &[(0, 0, &dc), (1, 0, &ac)]);
    push_sos_hdr(&mut sof2, &[(1, 0, 0), (2, 0, 0), (3, 0, 0)], 0, 0, 0, 0);
    sof2.extend(encode_prog_dc_scan_bytes(
        &comps,
        &cblocks,
        &[0, 1, 2],
        (mx, my),
        Some(&dc),
        0,
        0,
    ));
    for (ci, c) in comps.iter().enumerate() {
        push_sos_hdr(&mut sof2, &[(c.id, 0, 0)], 1, 63, 0, 0);
        sof2.extend(encode_prog_ac_first_scan(
            &ac,
            &cblocks[ci].blocks,
            1,
            63,
            0,
            0,
        ));
    }
    sof2.extend_from_slice(&[0xFF, 0xD9]);
    let rep2 = check_container_preflight(&sof2, &default).unwrap();
    assert!(rep2.estimated_live_bytes > rep0.estimated_live_bytes);
    assert!(matches!(
        decode_jpeg(
            &sof2,
            &ResourceBudget {
                max_live_bytes: rep0.estimated_live_bytes,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    // Note: ResourceBudget::validate() rejects max_live_bytes > max_total_bytes;
    // tightening both max_live_bytes and max_total_bytes enforces the cap cleanly,
    // and an inconsistent max_total_bytes < max_live_bytes is also rejected.
    assert!(matches!(
        decode_jpeg(
            &sof2,
            &ResourceBudget {
                max_live_bytes: rep0.estimated_live_bytes,
                max_total_bytes: rep0.estimated_live_bytes,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes | BudgetKind::TotalBytes,
            ..
        })
    ));
    assert!(matches!(
        decode_jpeg(
            &sof2,
            &ResourceBudget {
                max_total_bytes: rep0.estimated_live_bytes,
                ..default.clone()
            }
        ),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        decode_jpeg(
            &sof2,
            &ResourceBudget {
                max_scans: 3,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Scans,
            ..
        })
    ));
    assert!(
        decode_jpeg(
            &sof2,
            &ResourceBudget {
                max_live_bytes: rep2.estimated_live_bytes,
                ..default.clone()
            }
        )
        .is_ok()
    );

    // Multi-scan non-interleaved SOF0: passes preflight at rep0.estimated_live_bytes,
    // but decoder rejects BEFORE allocating full-frame planes when out + planes + scratch
    // exceeds max_live_bytes or max_total_bytes.
    let ac_std = EncHuff::std_ac();
    let mut ms = vec![0xFF, 0xD8];
    push_dqt_multi(&mut ms, &[(0, false, &Q_LUMA), (1, false, &Q_CHROMA)]);
    push_sof(&mut ms, 0xC0, 8, w, h, &comps);
    push_dht_multi(&mut ms, &[(0, 0, &dc), (1, 0, &ac_std)]);
    for (ci, c) in comps.iter().enumerate() {
        push_sos_hdr(&mut ms, &[(c.id, 0, 0)], 0, 63, 0, 0);
        ms.extend(encode_seq_scan_bytes(
            &comps,
            &cblocks,
            &[ci],
            (mx, my),
            (&dc, &ac_std),
            0,
            0,
        ));
    }
    ms.extend_from_slice(&[0xFF, 0xD9]);
    let tight_ms_live = ResourceBudget {
        max_live_bytes: rep0.estimated_live_bytes,
        ..default.clone()
    };
    assert!(check_container_preflight(&ms, &tight_ms_live).is_ok());
    assert!(matches!(
        decode_jpeg(&ms, &tight_ms_live),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(matches!(
        decode_jpeg(
            &ms,
            &ResourceBudget {
                max_live_bytes: rep0.estimated_live_bytes,
                max_total_bytes: rep0.estimated_live_bytes,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes | BudgetKind::TotalBytes,
            ..
        })
    ));
    assert!(decode_jpeg(&ms, &default).is_ok());

    // Large ICC profile: rejected by max_metadata_bytes AND by combined meta + out max_live_bytes.
    let icc = vec![0xABu8; 8192];
    let with_icc = embed_jpeg_metadata(
        &sof0,
        &JpegMetadata {
            icc_profile: Some(&icc),
            ..JpegMetadata::default()
        },
        &default,
    )
    .unwrap();
    assert!(matches!(
        decode_jpeg(
            &with_icc,
            &ResourceBudget {
                max_metadata_bytes: 4096,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    let out_plus_icc = 64u64 * 64 * 3 + 8192;
    assert!(out_plus_icc > rep0.estimated_live_bytes);
    assert!(matches!(
        decode_jpeg(
            &with_icc,
            &ResourceBudget {
                max_live_bytes: out_plus_icc - 1,
                ..default.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(
        decode_jpeg(
            &with_icc,
            &ResourceBudget {
                max_live_bytes: out_plus_icc,
                ..default
            }
        )
        .is_ok()
    );
}

#[test]
fn e2e_bidirectional_encode_jpeg_vs_zune_and_image() {
    let budget = ResourceBudget::default();
    let dims = [
        (1u32, 1u32),
        (3, 5),
        (7, 9),
        (16, 16),
        (17, 13),
        (33, 19),
        (64, 48),
    ];

    let make_rgb_gray = |w: u32, h: u32| -> (Vec<u8>, Vec<u8>) {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        let mut gray = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let fx = f64::from(x);
                let fy = f64::from(y);
                let r = (128.0 + 80.0 * (fx * 0.19).sin() + 35.0 * (fy * 0.31).cos())
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let g = (128.0 + 70.0 * (fy * 0.23 - fx * 0.11).cos())
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let b = (128.0 + 75.0 * (fx * 0.15 + fy * 0.27).sin())
                    .round()
                    .clamp(0.0, 255.0) as u8;
                rgb.extend_from_slice(&[r, g, b]);
                gray.push(((u16::from(r) + u16::from(g) + u16::from(b)) / 3) as u8);
            }
        }
        (rgb, gray)
    };

    // Direction 1: image::codecs::jpeg::JpegEncoder -> libimg vs zune-jpeg & image.
    for &(w, h) in &dims {
        let (rgb, gray) = make_rgb_gray(w, h);
        for q in [1u8, 25, 50, 75, 90, 100] {
            let mut j_rgb = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut j_rgb, q)
                .write_image(&rgb, w, h, ExtendedColorType::Rgb8)
                .unwrap();
            let d = decode_jpeg(&j_rgb, &budget).unwrap();
            let z = zune_decode(&j_rgb, ColorSpace::RGB, true).unwrap();
            let im = image::load_from_memory_with_format(&j_rgb, ImageFormat::Jpeg)
                .unwrap()
                .to_rgb8()
                .into_raw();
            assert_close(
                &d.data,
                &z,
                3,
                0.5,
                &format!("img->libimg rgb {w}x{h} q={q} vs zune"),
            );
            assert_close(
                &d.data,
                &im,
                3,
                0.5,
                &format!("img->libimg rgb {w}x{h} q={q} vs img"),
            );

            let mut j_g = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut j_g, q)
                .write_image(&gray, w, h, ExtendedColorType::L8)
                .unwrap();
            let dg = decode_jpeg(&j_g, &budget).unwrap();
            let zg = zune_decode(&j_g, ColorSpace::Luma, true).unwrap();
            assert_close(
                &dg.data,
                &zg,
                1,
                0.5,
                &format!("img->libimg gray {w}x{h} q={q}"),
            );
        }
    }

    // Direction 2: libimg encode_jpeg_with_options -> libimg vs zune-jpeg & image.
    #[cfg(feature = "jpeg_encode")]
    {
        use libimg_codec::{JpegEncodeOptions, JpegSubsampling, encode_jpeg_with_options};
        use libimg_core::ImageSpec;

        for &(w, h) in &dims {
            let (rgb, gray) = make_rgb_gray(w, h);
            let rgba: Vec<u8> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|c| [c[0], c[1], c[2], 200])
                .collect();
            let rgb_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
            let rgba_spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
            let gray_spec = ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap();

            for q in [1u8, 10, 25, 50, 75, 85, 95, 100] {
                let jg = encode_jpeg_with_options(
                    &gray_spec,
                    &gray,
                    JpegEncodeOptions {
                        quality: q,
                        subsampling: JpegSubsampling::S420,
                    },
                )
                .unwrap();
                let dg = decode_jpeg(&jg, &budget).unwrap();
                let zg = zune_decode(&jg, ColorSpace::Luma, true).unwrap();
                assert_close(&dg.data, &zg, 1, 0.5, &format!("libimg gray {w}x{h} q={q}"));

                for sub in [JpegSubsampling::S444, JpegSubsampling::S420] {
                    let opts = JpegEncodeOptions {
                        quality: q,
                        subsampling: sub,
                    };
                    let jr = encode_jpeg_with_options(&rgb_spec, &rgb, opts).unwrap();
                    if q == 85 {
                        assert_eq!(
                            jr,
                            encode_jpeg_with_options(&rgba_spec, &rgba, opts).unwrap()
                        );
                    }
                    let dr = decode_jpeg(&jr, &budget).unwrap();
                    let zr = zune_decode(&jr, ColorSpace::RGB, true).unwrap();
                    let im = image::load_from_memory_with_format(&jr, ImageFormat::Jpeg)
                        .unwrap()
                        .to_rgb8()
                        .into_raw();
                    let (max_t, mean_t) = if sub == JpegSubsampling::S444 {
                        (3, 0.5)
                    } else {
                        (5, 1.0)
                    };
                    assert_close(
                        &dr.data,
                        &zr,
                        max_t,
                        mean_t,
                        &format!("libimg {sub:?} {w}x{h} q={q} vs zune"),
                    );
                    assert_close(
                        &dr.data,
                        &im,
                        max_t,
                        mean_t,
                        &format!("libimg {sub:?} {w}x{h} q={q} vs img"),
                    );
                }
            }
        }
    }
}
