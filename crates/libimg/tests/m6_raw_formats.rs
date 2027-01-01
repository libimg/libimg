#![forbid(unsafe_code)]
#![cfg(feature = "raw")]

//! Comprehensive M6 Step 4 test suite for clean-room vendor camera RAW container
//! decoders (`CR2`, `NEF`, `ARW`, `ORF`, `RW2`, `RAF`), preflight (`B1–B10`),
//! `CameraRegistry` / embedded `ColorMatrix1` + `AsShotNeutral` calibration,
//! `CodecFormat::Raw` / `decode_auto` / `decode_bytes` / `decode_source` / `probe`
//! parity (including `> 64 KiB` non-slice seekable & streaming sources), and
//! adversarial truncation / overflow / cycle / bit-flip resilience.

use std::io::Cursor;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use libimg::{
    CodecFormat, ContainerKind, ImgContext, SequentialExecutor,
    decode_camera_raw as facade_decode_camera_raw, decode_camera_raw_with_registry,
    develop_camera_raw,
};
use libimg_codec::{
    PREFLIGHT_HEADER_WINDOW, check_container_prefix_preflight, check_container_preflight,
    decode_auto, decode_frames, sniff_container,
};
use libimg_core::{
    BitDepth, BudgetKind, CfaPattern, ImgError, ImgResult, IoErrorKind, Orientation,
    ResourceBudget, SeekTier,
};
use libimg_io::{ByteSource, MeteredSource, SliceSource, StreamSource};
use libimg_raw::{
    CameraProfile, CameraRawFormat, CameraRegistry, DemosaicAlgorithm, DevelopParams,
    DngCompression, DngWriteOptions, RawBandTask, RawMosaicBuffer, RawPackFormat, XTransPattern,
    arw_to_dng, arw_to_dng_with_options, bayer_channel_at, decode_camera_raw,
    decode_camera_raw_roi_source, decode_camera_raw_source, decode_camera_raw_source_with_bands,
    decode_camera_raw_with_simd, decode_dng, looks_like_camera_raw, may_be_camera_raw_prefix,
    pack_raw_bayer, preflight_camera_raw_prefix, preflight_camera_raw_source, raw_mosaic_to_dng,
    raw_to_dng_with_options, shift_bayer_pattern, sniff_camera_raw,
};
use libimg_test::generators::SplitMix64;

// ---------------------------------------------------------------------------
// Minimal non-slice seekable ByteSource (forces streaming/range-read paths)
// ---------------------------------------------------------------------------

struct SeekableChunkSource<'a> {
    data: &'a [u8],
    max_chunk: usize,
}

impl ByteSource for SeekableChunkSource<'_> {
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        let Ok(off) = usize::try_from(offset) else {
            return Ok(0);
        };
        if off >= self.data.len() || dst.is_empty() {
            return Ok(0);
        }
        let n = (self.data.len() - off).min(dst.len()).min(self.max_chunk);
        dst[..n].copy_from_slice(&self.data[off..off + n]);
        Ok(n)
    }
}

// ---------------------------------------------------------------------------
// Clean-room synthetic TIFF / MakerNote / LJPEG-92 / RAW bitstream builders
// ---------------------------------------------------------------------------

const TYPE_BYTE: u16 = 1;
const TYPE_ASCII: u16 = 2;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_RATIONAL: u16 = 5;
const TYPE_UNDEFINED: u16 = 7;
const TYPE_SSHORT: u16 = 8;
const TYPE_SRATIONAL: u16 = 10;

#[derive(Clone)]
struct Tag {
    id: u16,
    ftype: u16,
    count: u32,
    bytes: Vec<u8>,
}

fn enc_u16(v: u16, be: bool) -> [u8; 2] {
    if be { v.to_be_bytes() } else { v.to_le_bytes() }
}

fn enc_u32(v: u32, be: bool) -> [u8; 4] {
    if be { v.to_be_bytes() } else { v.to_le_bytes() }
}

fn enc_i32(v: i32, be: bool) -> [u8; 4] {
    if be { v.to_be_bytes() } else { v.to_le_bytes() }
}

fn t_short(id: u16, v: u16, be: bool) -> Tag {
    Tag {
        id,
        ftype: TYPE_SHORT,
        count: 1,
        bytes: enc_u16(v, be).to_vec(),
    }
}

fn t_shorts(id: u16, vals: &[u16], be: bool) -> Tag {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&enc_u16(v, be));
    }
    Tag {
        id,
        ftype: TYPE_SHORT,
        count: vals.len() as u32,
        bytes,
    }
}

fn t_sshorts(id: u16, vals: &[i16], be: bool) -> Tag {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&enc_u16(v as u16, be));
    }
    Tag {
        id,
        ftype: TYPE_SSHORT,
        count: vals.len() as u32,
        bytes,
    }
}

fn t_long(id: u16, v: u32, be: bool) -> Tag {
    Tag {
        id,
        ftype: TYPE_LONG,
        count: 1,
        bytes: enc_u32(v, be).to_vec(),
    }
}

fn t_longs(id: u16, vals: &[u32], be: bool) -> Tag {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&enc_u32(v, be));
    }
    Tag {
        id,
        ftype: TYPE_LONG,
        count: vals.len() as u32,
        bytes,
    }
}

fn t_bytes(id: u16, vals: &[u8]) -> Tag {
    Tag {
        id,
        ftype: TYPE_BYTE,
        count: vals.len() as u32,
        bytes: vals.to_vec(),
    }
}

fn t_undef(id: u16, vals: &[u8]) -> Tag {
    Tag {
        id,
        ftype: TYPE_UNDEFINED,
        count: vals.len() as u32,
        bytes: vals.to_vec(),
    }
}

fn t_ascii(id: u16, s: &str) -> Tag {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    Tag {
        id,
        ftype: TYPE_ASCII,
        count: bytes.len() as u32,
        bytes,
    }
}

fn t_rationals(id: u16, vals: &[(u32, u32)], be: bool) -> Tag {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &(n, d) in vals {
        bytes.extend_from_slice(&enc_u32(n, be));
        bytes.extend_from_slice(&enc_u32(d, be));
    }
    Tag {
        id,
        ftype: TYPE_RATIONAL,
        count: vals.len() as u32,
        bytes,
    }
}

fn t_srationals(id: u16, vals: &[(i32, i32)], be: bool) -> Tag {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &(n, d) in vals {
        bytes.extend_from_slice(&enc_i32(n, be));
        bytes.extend_from_slice(&enc_i32(d, be));
    }
    Tag {
        id,
        ftype: TYPE_SRATIONAL,
        count: vals.len() as u32,
        bytes,
    }
}

/// Append a classic TIFF IFD and its out-of-line tag values at `buf.len()`.
/// Returns `(ifd_offset, next_ifd_field_offset)`.
fn append_ifd(buf: &mut Vec<u8>, tags: &[Tag], be: bool, next_ifd: u32) -> (u32, usize) {
    let mut sorted = tags.to_vec();
    sorted.sort_by_key(|t| t.id);
    let ifd_off = buf.len();
    let table_len = 2 + sorted.len() * 12 + 4;
    let mut extra = Vec::new();
    buf.extend_from_slice(&enc_u16(sorted.len() as u16, be));
    for t in &sorted {
        buf.extend_from_slice(&enc_u16(t.id, be));
        buf.extend_from_slice(&enc_u16(t.ftype, be));
        buf.extend_from_slice(&enc_u32(t.count, be));
        if t.bytes.len() <= 4 {
            let mut slot = [0u8; 4];
            slot[..t.bytes.len()].copy_from_slice(&t.bytes);
            buf.extend_from_slice(&slot);
        } else {
            let off = (ifd_off + table_len + extra.len()) as u32;
            buf.extend_from_slice(&enc_u32(off, be));
            extra.extend_from_slice(&t.bytes);
            if !extra.len().is_multiple_of(2) {
                extra.push(0);
            }
        }
    }
    let next_pos = buf.len();
    buf.extend_from_slice(&enc_u32(next_ifd, be));
    buf.extend_from_slice(&extra);
    (ifd_off as u32, next_pos)
}

fn new_tiff_header(be: bool, version: u16) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(if be { b"MM" } else { b"II" });
    buf.extend_from_slice(&enc_u16(version, be));
    buf.extend_from_slice(&[0u8; 4]);
    buf
}

fn set_u32(buf: &mut [u8], pos: usize, val: u32, be: bool) {
    buf[pos..pos + 4].copy_from_slice(&enc_u32(val, be));
}

fn build_single_ifd_tiff(
    be: bool,
    version: u16,
    cr2_ver: Option<(u8, u8)>,
    mut tags: Vec<Tag>,
    offset_tag: u16,
    payload: &[u8],
) -> Vec<u8> {
    let mut buf = new_tiff_header(be, version);
    if let Some((maj, min)) = cr2_ver {
        buf.extend_from_slice(&[b'C', b'R', maj, min, 0, 0, 0, 0]);
    }
    let payload_off = buf.len() as u32;
    buf.extend_from_slice(payload);
    if !buf.len().is_multiple_of(2) {
        buf.push(0);
    }
    tags.push(t_long(offset_tag, payload_off, be));
    let (ifd_off, _) = append_ifd(&mut buf, &tags, be, 0);
    set_u32(&mut buf, 4, ifd_off, be);
    if cr2_ver.is_some() {
        set_u32(&mut buf, 12, ifd_off, be);
    }
    buf
}

fn build_single_ifd_raw_tags(
    be: bool,
    version: u16,
    cr2_ver: Option<(u8, u8)>,
    tags: &[Tag],
    next_ifd: u32,
) -> Vec<u8> {
    let mut buf = new_tiff_header(be, version);
    if let Some((maj, min)) = cr2_ver {
        buf.extend_from_slice(&[b'C', b'R', maj, min, 0, 0, 0, 0]);
    }
    let (ifd_off, _) = append_ifd(&mut buf, tags, be, next_ifd);
    set_u32(&mut buf, 4, ifd_off, be);
    if cr2_ver.is_some() {
        set_u32(&mut buf, 12, ifd_off, be);
    }
    buf
}

/// Fixed 5-bit canonical Huffman table for SSSS categories 0..=16 (17 symbols).
/// Code for symbol `s` is `s` in 5 MSB-first bits (0..=16 < 31, never all-ones).
fn canonical_5bit_dht_segment() -> Vec<u8> {
    let mut seg = Vec::new();
    seg.extend_from_slice(&[0xFF, 0xC4]);
    let len: u16 = 2 + 1 + 16 + 17;
    seg.extend_from_slice(&len.to_be_bytes());
    seg.push(0x00); // Tc=0 (DC), Th=0
    let mut bits = [0u8; 16];
    bits[4] = 17; // 17 codes of length 5
    seg.extend_from_slice(&bits);
    for s in 0..=16u8 {
        seg.push(s);
    }
    seg
}

fn ssss_encode(diff: i32) -> (u8, u32) {
    if diff == 0 {
        return (0, 0);
    }
    if diff == -32768 {
        return (16, 0);
    }
    let abs = diff.unsigned_abs();
    let n = (32 - abs.leading_zeros()) as u8;
    let bits = if diff > 0 {
        diff as u32
    } else {
        (diff + ((1i32 << n) - 1)) as u32
    };
    (n, bits)
}

struct MsbBitWriter {
    bytes: Vec<u8>,
    cur: u8,
    used: u8,
    stuff_ff: bool,
}

impl MsbBitWriter {
    fn new(stuff_ff: bool) -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            used: 0,
            stuff_ff,
        }
    }

    fn write_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
            self.used += 1;
            if self.used == 8 {
                self.bytes.push(self.cur);
                if self.stuff_ff && self.cur == 0xFF {
                    self.bytes.push(0x00);
                }
                self.cur = 0;
                self.used = 0;
            }
        }
    }

    fn finish(mut self, pad_one: bool) -> Vec<u8> {
        if self.used > 0 {
            let rem = 8 - self.used;
            let pad = if pad_one { (1u8 << rem) - 1 } else { 0 };
            let b = (self.cur << rem) | pad;
            self.bytes.push(b);
            if self.stuff_ff && b == 0xFF {
                self.bytes.push(0x00);
            }
        }
        self.bytes
    }
}

/// Encode an ITU-T T.81 lossless JPEG (SOF3, predictor 1, Pt=0) with `components` in {1, 2, 4}.
/// `samples` is row-major of `width * height` where `width % components == 0`.
fn encode_ljpeg(
    samples: &[u16],
    width: u32,
    height: u32,
    precision: u8,
    components: u8,
) -> Vec<u8> {
    let c = components as usize;
    let w = width as usize;
    let h = height as usize;
    assert!(w.is_multiple_of(c));
    assert_eq!(samples.len(), w * h);
    let mcu_w = (w / c) as u16;

    let mut out = vec![0xFF, 0xD8];
    // SOF3
    out.extend_from_slice(&[0xFF, 0xC3]);
    out.extend_from_slice(&((8 + 3 * c) as u16).to_be_bytes());
    out.push(precision);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&mcu_w.to_be_bytes());
    out.push(components);
    for id in 1..=components {
        out.extend_from_slice(&[id, 0x11, 0x00]);
    }
    // DHT
    out.extend_from_slice(&canonical_5bit_dht_segment());
    // SOS (predictor 1, Se=0, Ah/Al=0)
    out.extend_from_slice(&[0xFF, 0xDA]);
    out.extend_from_slice(&((6 + 2 * c) as u16).to_be_bytes());
    out.push(components);
    for id in 1..=components {
        out.extend_from_slice(&[id, 0x00]);
    }
    out.extend_from_slice(&[1, 0, 0]);

    let mut bw = MsbBitWriter::new(true);
    let init_pred = 1i32 << (precision - 1);
    for y in 0..h {
        for x in 0..(w / c) {
            for comp in 0..c {
                let idx = y * w + x * c + comp;
                let pred = if x == 0 && y == 0 {
                    init_pred
                } else if x == 0 {
                    i32::from(samples[(y - 1) * w + comp])
                } else {
                    i32::from(samples[y * w + (x - 1) * c + comp])
                };
                let diff = i32::from((samples[idx] as i32 - pred) as i16);
                let (ssss, bits) = ssss_encode(diff);
                bw.write_bits(u32::from(ssss), 5);
                if (1..=15).contains(&ssss) {
                    bw.write_bits(bits, ssss);
                }
            }
        }
    }
    out.extend_from_slice(&bw.finish(true));
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn slice_cr2_samples(
    samples: &[u16],
    width: usize,
    height: usize,
    n_minus_1: usize,
    slice_w: usize,
    last_w: usize,
) -> Vec<u16> {
    assert_eq!(n_minus_1 * slice_w + last_w, width);
    let mut out = Vec::with_capacity(width * height);
    let mut x_off = 0usize;
    for s in 0..=n_minus_1 {
        let sw = if s < n_minus_1 { slice_w } else { last_w };
        for y in 0..height {
            let start = y * width + x_off;
            out.extend_from_slice(&samples[start..start + sw]);
        }
        x_off += sw;
    }
    out
}

fn encode_nef_vpred_dpcm(samples: &[u16], w: usize, h: usize, mut vpred: [[i32; 2]; 2]) -> Vec<u8> {
    let mut bw = MsbBitWriter::new(false);
    for y in 0..h {
        let ry = y & 1;
        let mut hpred = [vpred[ry][0], vpred[ry][1]];
        for x in 0..w {
            let cx = x & 1;
            let val = i32::from(samples[y * w + x]);
            let pred = if x < 2 { vpred[ry][cx] } else { hpred[cx] };
            let diff = val - pred;
            if x < 2 {
                vpred[ry][cx] = val;
            }
            hpred[cx] = val;
            let (ssss, bits) = ssss_encode(diff);
            bw.write_bits(u32::from(ssss), 5);
            if (1..=15).contains(&ssss) {
                bw.write_bits(bits, ssss);
            }
        }
    }
    bw.finish(false)
}

fn build_nef_curve(
    v0: u8,
    v1: u8,
    vpred: [[u16; 2]; 2],
    curve: Option<&[u16]>,
    be: bool,
) -> Vec<u8> {
    let mut out = vec![v0, v1];
    for row in vpred {
        for v in row {
            out.extend_from_slice(&enc_u16(v, be));
        }
    }
    if let Some(c) = curve {
        out.extend_from_slice(&enc_u16(c.len() as u16, be));
        for &v in c {
            out.extend_from_slice(&enc_u16(v, be));
        }
    }
    out
}

fn build_nikon_type3_makernote(tags: &[Tag], be: bool) -> Vec<u8> {
    let mut tiff = new_tiff_header(be, 42);
    let (ifd_off, _) = append_ifd(&mut tiff, tags, be, 0);
    set_u32(&mut tiff, 4, ifd_off, be);
    let mut mn = b"Nikon\0\x02\x10\x00\x00".to_vec();
    mn.extend_from_slice(&tiff);
    mn
}

fn encode_arw2_block(vals11: [u16; 16]) -> ([u8; 16], [u16; 16]) {
    let mut max_v = 0u16;
    let mut min_v = 0x7FFu16;
    let mut imax = 0usize;
    let mut imin = 0usize;
    for (i, &v) in vals11.iter().enumerate() {
        assert!(v <= 0x7FF);
        if v >= max_v {
            max_v = v;
            imax = i;
        }
        if v < min_v {
            min_v = v;
            imin = i;
        }
    }
    if imax == imin {
        imin = (imax + 1) % 16;
    }
    let span = max_v - min_v;
    let mut sh = 0u8;
    while sh < 4 && (0x80u16 << sh) <= span {
        sh += 1;
    }
    let mut word = u128::from(max_v)
        | (u128::from(min_v) << 11)
        | ((imax as u128) << 22)
        | ((imin as u128) << 26);
    let mut bit_pos = 30u32;
    let mut recon = [0u16; 16];
    for i in 0..16 {
        if i == imax {
            recon[i] = max_v;
        } else if i == imin {
            recon[i] = min_v;
        } else {
            let delta = ((vals11[i] - min_v) >> sh).min(0x7F);
            word |= u128::from(delta) << bit_pos;
            bit_pos += 7;
            recon[i] = (delta << sh).saturating_add(min_v).min(0x7FF);
        }
    }
    (word.to_le_bytes(), recon)
}

fn encode_orf_compressed(samples: &[u16], width: usize, rows: usize) -> Vec<u8> {
    let mut bw = MsbBitWriter::new(false);
    for row in 0..rows {
        let mut carry = [[0i32; 3]; 2];
        for col in 0..width {
            let c = col & 1;
            let bias_shift = if carry[c][2] < 3 { 2u8 } else { 0u8 };
            let mut nbits = 2u8 + bias_shift;
            while nbits < 14 && (carry[c][0] as u32) >> (nbits + bias_shift).min(31) != 0 {
                nbits += 1;
            }
            let pred = if row < 2 && col < 2 {
                0
            } else if row < 2 {
                i32::from(samples[row * width + col - 2])
            } else if col < 2 {
                i32::from(samples[(row - 2) * width + col])
            } else {
                let left = i32::from(samples[row * width + col - 2]);
                let up = i32::from(samples[(row - 2) * width + col]);
                let nw = i32::from(samples[(row - 2) * width + col - 2]);
                if (left < nw && nw < up) || (up < nw && nw < left) {
                    if (left - nw).abs() > 32 || (up - nw).abs() > 32 {
                        left + up - nw
                    } else {
                        (left + up) >> 1
                    }
                } else if (left - nw).abs() > (up - nw).abs() {
                    left
                } else {
                    up
                }
            };
            let diff = i32::from(samples[row * width + col]) - pred;
            let low = (diff & 0x3) as u32;
            let diff_hi = diff >> 2;
            let signed_mag = diff_hi - carry[c][1];
            let (sign, mag) = if signed_mag < 0 {
                (1u32, (-signed_mag - 1) as u32)
            } else {
                (0u32, signed_mag as u32)
            };
            let mid = mag & ((1u32 << nbits) - 1);
            let high = mag >> nbits;
            bw.write_bits(sign, 1);
            bw.write_bits(low, 2);
            if high < 12 {
                bw.write_bits(0, high as u8);
                bw.write_bits(1, 1);
            } else {
                bw.write_bits(0, 12);
                bw.write_bits(high << 1, 16 - nbits);
            }
            bw.write_bits(mid, nbits);
            carry[c][0] = mag as i32;
            carry[c][1] = (diff_hi * 3 + carry[c][1]) >> 5;
            carry[c][2] = if mag > 16 { 0 } else { carry[c][2] + 1 };
        }
    }
    let mut out = vec![0u8, 0, 0, 0, 1, 0, 0];
    out.extend_from_slice(&bw.finish(true));
    out
}

fn rotate_rw2_sections(mut logical: Vec<u8>) -> Vec<u8> {
    let padded = logical.len().next_multiple_of(0x4000);
    logical.resize(padded, 0);
    let mut out = vec![0u8; padded];
    for (src, dst) in logical
        .as_chunks::<0x4000>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<0x4000>().0.iter_mut())
    {
        // Decoder reads dst[0x1FF8..0x4000] ++ dst[0..0x1FF8].
        dst[0x1FF8..0x4000].copy_from_slice(&src[..0x2008]);
        dst[..0x1FF8].copy_from_slice(&src[0x2008..]);
    }
    out
}

fn encode_rw2_v4_14px_groups(samples: &[u16], width: usize, height: usize) -> Vec<u8> {
    assert!(width.is_multiple_of(14));
    let mut bw = MsbBitWriter::new(false);
    for row in 0..height {
        for g in 0..(width / 14) {
            let mut pred = [0i32; 2];
            let mut nonz = [0u32; 2];
            let mut sh = 0u32;
            for u in 0..14usize {
                if u % 3 == 2 {
                    // Use shift code 0 -> sh = 4 >> 3 = 0 for exact small deltas (|d| <= 127).
                    bw.write_bits(0, 2);
                    sh = 0;
                }
                let p = u & 1;
                let v = i32::from(samples[row * width + g * 14 + u]);
                if nonz[p] != 0 {
                    if v == pred[p] {
                        bw.write_bits(0, 8);
                    } else {
                        let mut base = pred[p] - (0x80i32 << sh);
                        if base < 0 {
                            base &= (1i32 << sh) - 1;
                        }
                        let j = (v - base) >> sh;
                        assert!((1..=255).contains(&j), "v4 test delta out of range: {j}");
                        bw.write_bits(j as u32, 8);
                        pred[p] = base + (j << sh);
                    }
                } else {
                    let hi = (v as u32) >> 4;
                    bw.write_bits(hi, 8);
                    nonz[p] = hi;
                    if hi != 0 || u > 11 {
                        bw.write_bits((v as u32) & 0xF, 4);
                        pred[p] = v;
                    } else {
                        assert_eq!(v, 0, "zero-run sample must be 0 when hi==0 and u<=11");
                    }
                }
            }
        }
    }
    let mut raw = bw.finish(false);
    while !raw.len().is_multiple_of(16) {
        raw.push(0);
    }
    let (blocks, _) = raw.as_chunks_mut::<16>();
    for blk in blocks {
        blk.reverse();
    }
    rotate_rw2_sections(raw)
}

fn encode_rw2_v5(samples: &[u16], width: usize, height: usize, bits: u8) -> Vec<u8> {
    let ppb = if bits == 12 { 10usize } else { 9usize };
    assert!(width.is_multiple_of(ppb));
    let mut out = Vec::new();
    for b_idx in 0..((width / ppb) * height) {
        let mut word = 0u128;
        for i in 0..ppb {
            let shift = (i as u32) * u32::from(bits);
            word |= u128::from(samples[b_idx * ppb + i]) << shift;
        }
        out.extend_from_slice(&word.to_le_bytes());
    }
    rotate_rw2_sections(out)
}

fn encode_rw2_v6_block(p0: u16, p1: u16, groups: [(u8, [u16; 3]); 3]) -> [u8; 16] {
    let mut word = (u128::from(p0 & 0x3FFF) << 114) | (u128::from(p1 & 0x3FFF) << 100);
    let mut pos = 100u32;
    for (sc, vals) in groups {
        pos -= 2;
        word |= u128::from(sc & 3) << pos;
        for v in vals {
            pos -= 10;
            word |= u128::from(v & 0x3FF) << pos;
        }
    }
    word.to_le_bytes()
}

fn encode_rw2_v7(samples: &[u16], width: usize, height: usize) -> Vec<u8> {
    assert!(width.is_multiple_of(9));
    let mut out = Vec::new();
    for b_idx in 0..((width / 9) * height) {
        let mut word = 0u128;
        for i in 0..9usize {
            word |= u128::from(samples[b_idx * 9 + i] & 0x3FFF) << (i * 14);
        }
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

struct RafSpec<'a> {
    model: &'a str,
    compression: u32,
    jpeg: &'a [u8],
    tlvs: &'a [(u16, Vec<u8>)],
    cfa: &'a [u8],
    pad_before_cfa: usize,
}

fn build_raf(spec: RafSpec<'_>) -> Vec<u8> {
    let mut meta = Vec::new();
    meta.extend_from_slice(&(spec.tlvs.len() as u32).to_be_bytes());
    for (tag, val) in spec.tlvs {
        meta.extend_from_slice(&tag.to_be_bytes());
        meta.extend_from_slice(&(val.len() as u16).to_be_bytes());
        meta.extend_from_slice(val);
    }
    let mut out = vec![0u8; 112];
    out[0..16].copy_from_slice(b"FUJIFILMCCD-RAW ");
    out[16..20].copy_from_slice(b"0201");
    let mb = spec.model.as_bytes();
    out[28..28 + mb.len().min(32)].copy_from_slice(&mb[..mb.len().min(32)]);
    out[108..112].copy_from_slice(&spec.compression.to_be_bytes());

    let (jpeg_off, jpeg_len) = if spec.jpeg.is_empty() {
        (0u32, 0u32)
    } else {
        let off = out.len() as u32;
        out.extend_from_slice(spec.jpeg);
        (off, spec.jpeg.len() as u32)
    };
    let meta_off = out.len() as u32;
    out.extend_from_slice(&meta);
    if spec.pad_before_cfa > 0 {
        out.resize(out.len() + spec.pad_before_cfa, 0);
    }
    let cfa_off = out.len() as u32;
    out.extend_from_slice(spec.cfa);

    out[84..88].copy_from_slice(&jpeg_off.to_be_bytes());
    out[88..92].copy_from_slice(&jpeg_len.to_be_bytes());
    out[92..96].copy_from_slice(&meta_off.to_be_bytes());
    out[96..100].copy_from_slice(&(meta.len() as u32).to_be_bytes());
    out[100..104].copy_from_slice(&cfa_off.to_be_bytes());
    out[104..108].copy_from_slice(&(spec.cfa.len() as u32).to_be_bytes());
    out
}

fn raf_hw(h: u16, w: u16) -> Vec<u8> {
    let mut v = Vec::with_capacity(4);
    v.extend_from_slice(&h.to_be_bytes());
    v.extend_from_slice(&w.to_be_bytes());
    v
}

fn raf_xtrans_tlv(xp: XTransPattern) -> Vec<u8> {
    let cells = xp.cells();
    (0..36).rev().map(|i| cells[i].rgb_index() as u8).collect()
}

fn pack_bayer_samples(w: u32, h: u32, bits: u8, samples: &[u16], pack: RawPackFormat) -> Vec<u8> {
    let m = RawMosaicBuffer::new(
        w,
        h,
        CfaPattern::Rggb,
        BitDepth::new(bits).unwrap(),
        samples.to_vec(),
    )
    .unwrap();
    pack_raw_bayer(&m, pack).unwrap()
}

fn make_ramp(w: u32, h: u32, bits: u8, seed: u64) -> Vec<u16> {
    let mask = u16::MAX >> (16 - bits);
    let mut rng = SplitMix64::new(seed);
    (0..(w * h))
        .map(|_| (rng.next_u64() as u16) & mask)
        .collect()
}

fn assert_facade_parity(
    label: &str,
    bytes: &[u8],
    want_container: ContainerKind,
    want_w: u32,
    want_h: u32,
    budget: &ResourceBudget,
) {
    let ctx = ImgContext::new(budget.clone()).unwrap();
    assert_eq!(sniff_container(bytes), want_container, "{label}: sniff");
    let pre = check_container_preflight(bytes, budget)
        .unwrap_or_else(|e| panic!("{label}: preflight failed: {e}"));
    assert_eq!(pre.container, want_container, "{label}");
    assert_eq!(pre.width, Some(want_w), "{label}");
    assert_eq!(pre.height, Some(want_h), "{label}");
    assert_eq!(ctx.probe(bytes).unwrap(), pre, "{label}: ctx.probe");
    assert_eq!(
        ctx.probe_source(&SliceSource::new(bytes)).unwrap(),
        pre,
        "{label}: probe_source(slice)"
    );

    let (fmt, auto_img) =
        decode_auto(bytes, budget).unwrap_or_else(|e| panic!("{label}: decode_auto failed: {e}"));
    assert_eq!(fmt, CodecFormat::Raw, "{label}: decode_auto format");
    assert_eq!(auto_img.spec.width, want_w, "{label}");
    assert_eq!(auto_img.spec.height, want_h, "{label}");
    let (floats, rem) = auto_img.data.as_chunks::<4>();
    assert!(rem.is_empty());
    for f in floats {
        assert!(
            f32::from_ne_bytes(*f).is_finite(),
            "{label}: non-finite f32"
        );
    }

    let direct = facade_decode_camera_raw(bytes, budget).unwrap();
    assert_eq!(direct.spec, auto_img.spec, "{label}: direct spec");
    assert_eq!(direct.data, auto_img.data, "{label}: direct data");

    let by_bytes = ctx.decode_bytes(bytes).unwrap();
    assert_eq!(by_bytes.spec, auto_img.spec, "{label}: decode_bytes spec");
    assert_eq!(by_bytes.data, auto_img.data, "{label}: decode_bytes data");

    let by_as = ctx.decode_bytes_as(bytes, CodecFormat::Raw).unwrap();
    assert_eq!(by_as.data, auto_img.data, "{label}: decode_bytes_as");

    let (by_slice, _) = ctx.decode_source(&SliceSource::new(bytes)).unwrap();
    assert_eq!(
        by_slice.data, auto_img.data,
        "{label}: decode_source(slice)"
    );

    let seekable = SeekableChunkSource {
        data: bytes,
        max_chunk: 137,
    };
    let (by_seek, _) = ctx.decode_source(&seekable).unwrap();
    assert_eq!(
        by_seek.spec, auto_img.spec,
        "{label}: decode_source(seek) spec"
    );
    assert_eq!(
        by_seek.data, auto_img.data,
        "{label}: decode_source(seek) data"
    );

    let stream = StreamSource::new(Cursor::new(bytes));
    let (by_stream, _) = ctx.decode_source(&stream).unwrap();
    assert_eq!(
        by_stream.data, auto_img.data,
        "{label}: decode_source(stream)"
    );

    assert!(
        matches!(
            decode_frames(bytes, budget),
            Err(ImgError::UnsupportedFeature { .. })
        ),
        "{label}: decode_frames must reject RAW containers"
    );
}

// ---------------------------------------------------------------------------
// 1. Canon CR2
// ---------------------------------------------------------------------------

#[test]
fn cr2_ljpeg_slices_components_sof3_dims_and_packed_roundtrip() {
    let budget = ResourceBudget::default();

    // 1/2/4-component LJPEG-92 with Compression 6 & 7, LE & BE, plus SOF3-derived dims.
    for (be, comp, ncomp, bits, omit_dims) in [
        (false, 6u16, 1u8, 14u8, false),
        (false, 6, 2, 14, true),
        (true, 7, 4, 12, true),
        (false, 7, 2, 16, false),
    ] {
        let (w, h) = (12u32, 6u32);
        let samples = make_ramp(w, h, bits, 0xC200 + u64::from(ncomp) + u64::from(bits));
        let ljpeg = encode_ljpeg(&samples, w, h, bits, ncomp);
        let mut tags = vec![
            t_short(259, comp, be),
            t_short(262, 32803, be),
            t_long(279, ljpeg.len() as u32, be),
            t_ascii(271, "Canon"),
            t_ascii(272, "Synthetic CR2"),
            t_short(274, 6, be), // Rotate90
            t_shorts(33421, &[2, 2], be),
            t_bytes(33422, &[0, 1, 1, 2]),
        ];
        if !omit_dims {
            tags.push(t_long(256, w, be));
            tags.push(t_long(257, h, be));
            tags.push(t_short(258, u16::from(bits), be));
        }
        let cr2 = build_single_ifd_tiff(be, 42, Some((2, 0)), tags, 273, &ljpeg);
        assert_eq!(sniff_camera_raw(&cr2), Some(CameraRawFormat::Cr2));
        let raw = decode_camera_raw(&cr2, &budget).unwrap();
        assert_eq!(raw.metadata.format, CameraRawFormat::Cr2);
        assert_eq!((raw.metadata.width, raw.metadata.height), (w, h));
        assert_eq!(raw.metadata.bit_depth.bits(), bits);
        assert_eq!(raw.metadata.orientation, Some(6));
        assert_eq!(raw.mosaic.samples, samples);
        assert_eq!(raw.mosaic.capabilities.seek_tier, SeekTier::TierCSequential);
        assert_facade_parity("cr2_ljpeg", &cr2, ContainerKind::Tiff, w, h, &budget);
        let dev = facade_decode_camera_raw(&cr2, &budget).unwrap();
        assert_eq!(dev.spec.orientation, Some(Orientation::Rotate90));
    }

    // IFD0 preview + unchained RAW IFD at 0x0C with 0xC640 SliceInfo [2, 4, 6] (width = 14).
    for (slice_info, chained) in [
        ([2u16, 4, 6], false),
        ([1, 8, 6], true),
        ([0, 0, 14], false),
        ([0, 0, 0], true),
    ] {
        let (w, h) = (14u32, 8u32);
        let samples = make_ramp(w, h, 14, 0xC251);
        let stream_samples = if slice_info[0] == 0 {
            samples.clone()
        } else {
            slice_cr2_samples(
                &samples,
                w as usize,
                h as usize,
                slice_info[0] as usize,
                slice_info[1] as usize,
                slice_info[2] as usize,
            )
        };
        let ljpeg = encode_ljpeg(&stream_samples, w, h, 14, 2);
        let mut buf = new_tiff_header(false, 42);
        buf.extend_from_slice(b"CR\x02\x00\x00\x00\x00\x00");
        let preview_px = [128u8; 2 * 2 * 3];
        let prev_off = buf.len() as u32;
        buf.extend_from_slice(&preview_px);
        let raw_off = buf.len() as u32;
        buf.extend_from_slice(&ljpeg);
        let (ifd0_off, ifd0_next) = append_ifd(
            &mut buf,
            &[
                t_long(256, 2, false),
                t_long(257, 2, false),
                t_shorts(258, &[8, 8, 8], false),
                t_short(259, 1, false),
                t_short(262, 2, false),
                t_ascii(271, "Canon"),
                t_long(273, prev_off, false),
                t_short(277, 3, false),
                t_long(279, preview_px.len() as u32, false),
            ],
            false,
            0,
        );
        let (raw_ifd_off, _) = append_ifd(
            &mut buf,
            &[
                t_short(259, 6, false),
                t_long(273, raw_off, false),
                t_long(279, ljpeg.len() as u32, false),
                t_shorts(0xC640, &slice_info, false),
            ],
            false,
            0,
        );
        set_u32(&mut buf, 4, ifd0_off, false);
        set_u32(&mut buf, 12, raw_ifd_off, false);
        if chained {
            set_u32(&mut buf, ifd0_next, raw_ifd_off, false);
        }
        let raw = decode_camera_raw(&buf, &budget).unwrap();
        assert_eq!(raw.mosaic.samples, samples, "slice_info={slice_info:?}");
        assert_facade_parity("cr2_sliced", &buf, ContainerKind::Tiff, w, h, &budget);
    }

    // Uncompressed & packed 12/14-bit CR2 (Compression 1).
    for (pack, bits) in [
        (RawPackFormat::Packed12Le, 12u8),
        (RawPackFormat::Packed14Le, 14u8),
        (RawPackFormat::Unpacked16Le { bit_depth: 14 }, 14u8),
    ] {
        let samples = make_ramp(8, 4, bits, 0xC299);
        let payload = pack_bayer_samples(8, 4, bits, &samples, pack);
        let cr2 = build_single_ifd_tiff(
            false,
            42,
            Some((2, 0)),
            vec![
                t_long(256, 8, false),
                t_long(257, 4, false),
                t_short(258, u16::from(bits), false),
                t_short(259, 1, false),
                t_long(279, payload.len() as u32, false),
            ],
            273,
            &payload,
        );
        let raw = decode_camera_raw(&cr2, &budget).unwrap();
        assert_eq!(raw.mosaic.samples, samples);
        assert_eq!(raw.mosaic.capabilities.seek_tier, SeekTier::TierBStrip1D);
    }
}

#[test]
fn cr2_adversarial_slices_headers_sraw_and_dng_precedence() {
    let budget = ResourceBudget::default();

    // Truncated 12-byte CR2 header.
    let trunc12 = b"II\x2A\x00\x10\x00\x00\x00CR\x02\x00";
    assert!(decode_camera_raw(trunc12, &budget).is_err());

    // first_ifd < 16 and raw_ifd_offset < 16.
    let mut bad_hdr = *b"II\x2A\x00\x08\x00\x00\x00CR\x02\x00\x10\x00\x00\x00";
    assert!(decode_camera_raw(&bad_hdr, &budget).is_err());
    bad_hdr[4] = 16;
    bad_hdr[12] = 12;
    assert!(decode_camera_raw(&bad_hdr, &budget).is_err());

    // Unsupported CR2 version 3.0.
    let px = vec![0u8; 32];
    let v3 = build_single_ifd_tiff(
        false,
        42,
        Some((3, 0)),
        vec![
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 1, false),
            t_long(279, 32, false),
        ],
        273,
        &px,
    );
    assert!(matches!(
        decode_camera_raw(&v3, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Normal TIFF whose bytes 8..12 happen to be `CR\x00\x00` is NOT sniffed as CR2.
    let mut plain_px = vec![0u8; 16];
    plain_px[0..4].copy_from_slice(b"CR\x00\x00");
    let plain_tiff = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, 2, false),
            t_long(257, 2, false),
            t_shorts(258, &[8, 8, 8, 8], false),
            t_short(259, 1, false),
            t_short(262, 2, false),
            t_short(277, 4, false),
            t_long(279, 16, false),
        ],
        273,
        &plain_px,
    );
    assert!(!looks_like_camera_raw(&plain_tiff));

    // Invalid SliceInfo variants.
    let samples = make_ramp(8, 4, 14, 1);
    let ljpeg = encode_ljpeg(&samples, 8, 4, 14, 2);
    let bad_slices = [
        t_shorts(0xC640, &[1, 4], false),                 // wrong count
        t_shorts(0xC640, &[2, 0, 8], false),              // n>0, sw=0
        t_shorts(0xC640, &[2, 4, 0], false),              // last_w=0
        t_shorts(0xC640, &[1, 4, 5], false),              // sum != 8
        t_longs(0xC640, &[u32::MAX, u32::MAX, 1], false), // huge/overflow
    ];
    for st in bad_slices {
        let cr2 = build_single_ifd_tiff(
            false,
            42,
            Some((2, 0)),
            vec![
                t_long(256, 8, false),
                t_long(257, 4, false),
                t_short(258, 14, false),
                t_short(259, 6, false),
                t_long(279, ljpeg.len() as u32, false),
                st,
            ],
            273,
            &ljpeg,
        );
        assert!(decode_camera_raw(&cr2, &budget).is_err());
    }

    // Slice count > max_tile_count.
    let sliced_4 = build_single_ifd_tiff(
        false,
        42,
        Some((2, 0)),
        vec![
            t_long(256, 8, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 6, false),
            t_long(279, ljpeg.len() as u32, false),
            t_shorts(0xC640, &[3, 2, 2], false),
        ],
        273,
        &ljpeg,
    );
    let tight_tiles = ResourceBudget {
        max_tile_count: 2,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_camera_raw(&sliced_4, &tight_tiles),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Multi-strip sliced CR2 rejected.
    let mut ms = new_tiff_header(false, 42);
    ms.extend_from_slice(b"CR\x02\x00\x00\x00\x00\x00");
    let s1 = ms.len() as u32;
    ms.extend_from_slice(&[0u8; 32]);
    let s2 = ms.len() as u32;
    ms.extend_from_slice(&[0u8; 32]);
    let (ifd_off, _) = append_ifd(
        &mut ms,
        &[
            t_long(256, 8, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 1, false),
            t_longs(273, &[s1, s2], false),
            t_long(278, 2, false),
            t_longs(279, &[32, 32], false),
            t_shorts(0xC640, &[1, 4, 4], false),
        ],
        false,
        0,
    );
    set_u32(&mut ms, 4, ifd_off, false);
    set_u32(&mut ms, 12, ifd_off, false);
    assert!(decode_camera_raw(&ms, &budget).is_err());

    // sRAW 3-component & 2x1 subsampled SOF3 rejected as UnsupportedFeature.
    let sraw_3c = [
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x11, 14, 0, 4, 0, 4, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
        0xFF, 0xD9,
    ];
    let sub_2x1 = [
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0E, 14, 0, 4, 0, 4, 2, 1, 0x21, 0, 2, 0x11, 0, 0xFF, 0xD9,
    ];
    for bad_sof in [&sraw_3c[..], &sub_2x1[..]] {
        let cr2 = build_single_ifd_tiff(
            false,
            42,
            Some((2, 0)),
            vec![
                t_short(259, 6, false),
                t_long(279, bad_sof.len() as u32, false),
            ],
            273,
            bad_sof,
        );
        assert!(matches!(
            decode_camera_raw(&cr2, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // TIFF with DNGVersion + Make="NIKON" is NOT sniffed as vendor RAW (DNG wins).
    let dng_like = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 1, false),
            t_short(262, 32803, false),
            t_ascii(271, "NIKON CORPORATION"),
            t_bytes(50706, &[1, 4, 0, 0]),
            t_long(279, 32, false),
        ],
        273,
        &px,
    );
    assert!(!looks_like_camera_raw(&dng_like));
    assert!(!may_be_camera_raw_prefix(&dng_like));

    // Even with `CR\x02\x00` at bytes 8..12, an explicit `DNGVersion` (50706) yields to DNG.
    let dng_with_cr2_bytes = build_single_ifd_tiff(
        false,
        42,
        Some((2, 0)),
        vec![
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 1, false),
            t_bytes(50706, &[1, 4, 0, 0]),
            t_long(279, 32, false),
        ],
        273,
        &px,
    );
    assert!(!looks_like_camera_raw(&dng_with_cr2_bytes));
}

// ---------------------------------------------------------------------------
// 2. Nikon NEF
// ---------------------------------------------------------------------------

#[test]
fn nef_uncompressed_packed_ljpeg_curve_dpcm_and_makernote() {
    let budget = ResourceBudget::default();

    // Uncompressed & packed 12/14-bit (LE & BE, Compression 1 / 32769 / 34713).
    for (be, comp, nef_comp, pack, bits) in [
        (
            false,
            1u16,
            None,
            RawPackFormat::Unpacked16Le { bit_depth: 14 },
            14u8,
        ),
        (true, 1, None, RawPackFormat::Packed12Be, 12),
        (false, 32769, None, RawPackFormat::Packed14Le, 14),
        (
            false,
            34713,
            Some(2u16),
            RawPackFormat::Unpacked16Le { bit_depth: 16 },
            16,
        ),
        (true, 34713, Some(5), RawPackFormat::Packed12Be, 12),
        (false, 34713, Some(9), RawPackFormat::Packed14Le, 14),
    ] {
        let samples = make_ramp(8, 6, bits, 0xAEF0 + u64::from(comp) + u64::from(bits));
        let payload = pack_bayer_samples(8, 6, bits, &samples, pack);
        let mut tags = vec![
            t_long(256, 8, be),
            t_long(257, 6, be),
            t_short(258, u16::from(bits), be),
            t_short(259, comp, be),
            t_short(262, 32803, be),
            t_ascii(271, "NIKON CORPORATION"),
            t_long(279, payload.len() as u32, be),
        ];
        if let Some(nc) = nef_comp {
            tags.push(t_short(0x0093, nc, be));
        }
        let nef = build_single_ifd_tiff(be, 42, None, tags, 273, &payload);
        let raw = decode_camera_raw(&nef, &budget).unwrap();
        assert_eq!(raw.metadata.format, CameraRawFormat::Nef);
        assert_eq!(raw.mosaic.samples, samples);
        assert_facade_parity("nef_packed", &nef, ContainerKind::Tiff, 8, 6, &budget);
    }

    // Compression 34713 LJPEG-92 + 0x0096 lossy curve (v0=0x44 and 0x48) + Compression 7.
    let (w, h) = (6u32, 4u32);
    let indices: Vec<u16> = (0..24u16).map(|i| (i * 3) % 64).collect();
    let curve: Vec<u16> = (0..64u16).map(|i| i * 60 + 10).collect();
    let expected: Vec<u16> = indices.iter().map(|&i| curve[i as usize]).collect();
    let ljpeg = encode_ljpeg(&indices, w, h, 12, 1);
    for (v0, v1) in [(0x44u8, 0x00u8), (0x48, 0x20)] {
        let lin = build_nef_curve(v0, v1, [[0, 0], [0, 0]], Some(&curve), false);
        let nef = build_single_ifd_tiff(
            false,
            42,
            None,
            vec![
                t_long(256, w, false),
                t_long(257, h, false),
                t_short(258, 12, false),
                t_short(259, 34713, false),
                t_short(262, 32803, false),
                t_undef(0x0096, &lin),
                t_long(279, ljpeg.len() as u32, false),
            ],
            273,
            &ljpeg,
        );
        let raw = decode_camera_raw(&nef, &budget).unwrap();
        assert_eq!(raw.mosaic.samples, expected);
    }

    // Compression 7 LJPEG-92 + standard LinearizationTable (50712).
    let nef_c7 = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 12, false),
            t_short(259, 7, false),
            t_short(262, 32803, false),
            t_ascii(271, "NIKON"),
            t_shorts(50712, &curve, false),
            t_long(279, ljpeg.len() as u32, false),
        ],
        273,
        &ljpeg,
    );
    assert_eq!(
        decode_camera_raw(&nef_c7, &budget).unwrap().mosaic.samples,
        expected
    );

    // Compression 34713 2x2-vpred Huffman DPCM + JPEGTables DHT + Nikon Type 3 MakerNote
    // (0x0093=3 lossless, 0x0096 v0=0x46, 0x003D BlackLevel, 0x000C WB_RBLevels).
    let vpred = [[1000u16, 1200], [1100, 900]];
    let dpcm_samples = make_ramp(8, 6, 14, 0xAEF9);
    let dpcm = encode_nef_vpred_dpcm(&dpcm_samples, 8, 6, [[1000, 1200], [1100, 900]]);
    let lin = build_nef_curve(0x46, 0x00, vpred, None, false);
    let mn = build_nikon_type3_makernote(
        &[
            t_short(0x0093, 3, false),
            t_undef(0x0096, &lin),
            t_shorts(0x003D, &[600, 601, 602, 603], false),
            t_rationals(
                0x000C,
                &[(200, 100), (150, 100), (100, 100), (100, 100)],
                false,
            ),
        ],
        false,
    );
    let mut jpeg_tables = vec![0xFF, 0xD8];
    jpeg_tables.extend_from_slice(&canonical_5bit_dht_segment());
    jpeg_tables.extend_from_slice(&[0xFF, 0xD9]);

    let mut buf = new_tiff_header(false, 42);
    let strip_off = buf.len() as u32;
    buf.extend_from_slice(&dpcm);
    let (exif_off, _) = append_ifd(&mut buf, &[t_undef(0x927C, &mn)], false, 0);
    let (ifd0_off, _) = append_ifd(
        &mut buf,
        &[
            t_long(256, 8, false),
            t_long(257, 6, false),
            t_short(258, 14, false),
            t_short(259, 34713, false),
            t_short(262, 32803, false),
            t_ascii(271, "NIKON CORPORATION"),
            t_long(273, strip_off, false),
            t_long(279, dpcm.len() as u32, false),
            t_undef(347, &jpeg_tables),
            t_long(0x8769, exif_off, false),
        ],
        false,
        0,
    );
    set_u32(&mut buf, 4, ifd0_off, false);
    let raw = decode_camera_raw(&buf, &budget).unwrap();
    assert_eq!(raw.mosaic.samples, dpcm_samples);
    assert_eq!(raw.metadata.black_level, Some([600.0, 601.0, 602.0, 603.0]));
    let wb = raw.metadata.as_shot_neutral.unwrap();
    assert!(
        (wb[0] - 0.5).abs() < 1e-4
            && (wb[1] - 1.0).abs() < 1e-4
            && (wb[2] - 2.0 / 3.0).abs() < 1e-4
    );
    assert_facade_parity("nef_dpcm_mn", &buf, ContainerKind::Tiff, 8, 6, &budget);
}

#[test]
fn nef_adversarial_ticoraw_curves_makernote_and_dpcm() {
    let budget = ResourceBudget::default();
    let dummy = vec![0x11u8; 32];

    // Nikon HE/HE* TicoRAW (13, 14) and Small NEF (8) -> UnsupportedFeature.
    for code in [8u16, 13, 14] {
        let nef = build_single_ifd_tiff(
            false,
            42,
            None,
            vec![
                t_long(256, 4, false),
                t_long(257, 4, false),
                t_short(258, 14, false),
                t_short(259, 34713, false),
                t_short(0x0093, code, false),
                t_long(279, 32, false),
            ],
            273,
            &dummy,
        );
        assert!(matches!(
            decode_camera_raw(&nef, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // Headerless fixed-table 34713 without LJPEG SOI or JPEGTables DHT -> UnsupportedFeature.
    let headerless = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 34713, false),
            t_long(279, 32, false),
        ],
        273,
        &dummy,
    );
    assert!(matches!(
        decode_camera_raw(&headerless, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Malformed 0x0096 linearization tables: short, bad version, lossy csize=0, csize>16384, truncated.
    let mut bad_csize = build_nef_curve(0x44, 0, [[0; 2]; 2], None, false);
    bad_csize.extend_from_slice(&20_000u16.to_le_bytes());
    let mut trunc_curve = build_nef_curve(0x44, 0, [[0; 2]; 2], None, false);
    trunc_curve.extend_from_slice(&4u16.to_le_bytes());
    trunc_curve.extend_from_slice(&[1, 2]);
    let bad_lins = [
        vec![0x44, 0x00, 0, 0],
        build_nef_curve(0x99, 0, [[0; 2]; 2], None, false),
        build_nef_curve(0x44, 0, [[0; 2]; 2], Some(&[]), false),
        bad_csize,
        trunc_curve,
    ];
    for lin in bad_lins {
        let nef = build_single_ifd_tiff(
            false,
            42,
            None,
            vec![
                t_long(256, 4, false),
                t_long(257, 4, false),
                t_short(258, 14, false),
                t_short(259, 34713, false),
                t_undef(0x0096, &lin),
                t_long(279, 32, false),
            ],
            273,
            &dummy,
        );
        assert!(decode_camera_raw(&nef, &budget).is_err());
    }

    // Bad Nikon Type 3 MakerNote (truncated, bad byte order, bad version).
    for bad_mn in [
        b"Nikon\0\x02\x10".as_slice(),
        b"Nikon\0\x02\x10\x00\x00XX\x2A\x00\x08\x00\x00\x00".as_slice(),
        b"Nikon\0\x02\x10\x00\x00II\x2B\x00\x08\x00\x00\x00".as_slice(),
    ] {
        let mut buf = new_tiff_header(false, 42);
        let strip_off = buf.len() as u32;
        buf.extend_from_slice(&dummy);
        let (exif_off, _) = append_ifd(&mut buf, &[t_undef(0x927C, bad_mn)], false, 0);
        let (ifd0_off, _) = append_ifd(
            &mut buf,
            &[
                t_long(256, 4, false),
                t_long(257, 4, false),
                t_short(258, 14, false),
                t_short(259, 34713, false),
                t_short(0x0093, 2, false),
                t_long(273, strip_off, false),
                t_long(279, 32, false),
                t_long(0x8769, exif_off, false),
            ],
            false,
            0,
        );
        set_u32(&mut buf, 4, ifd0_off, false);
        assert!(decode_camera_raw(&buf, &budget).is_err());
    }

    // Cyclic ExifIFD -> IFD0 (offset 8).
    let cyc = build_single_ifd_raw_tags(
        false,
        42,
        None,
        &[
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(259, 34713, false),
            t_long(0x8769, 8, false),
        ],
        0,
    );
    assert!(decode_camera_raw(&cyc, &budget).is_err());

    // Out-of-range DPCM sample (vpred=0, diff=-1) & DHT with invalid SSSS=20.
    let lin = build_nef_curve(0x46, 0, [[0; 2]; 2], None, false);
    let mut bw = MsbBitWriter::new(false);
    bw.write_bits(1, 5); // ssss = 1
    bw.write_bits(0, 1); // diff = -1
    let neg_stream = bw.finish(false);
    let mut jt = vec![0xFF, 0xD8];
    jt.extend_from_slice(&canonical_5bit_dht_segment());
    jt.extend_from_slice(&[0xFF, 0xD9]);
    let oor = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, 2, false),
            t_long(257, 2, false),
            t_short(258, 12, false),
            t_short(259, 34713, false),
            t_undef(0x0096, &lin),
            t_undef(347, &jt),
            t_long(279, neg_stream.len() as u32, false),
        ],
        273,
        &neg_stream,
    );
    assert!(decode_camera_raw(&oor, &budget).is_err());

    let mut bad_jt = jt.clone();
    bad_jt[2 + 4 + 1 + 16] = 20; // symbol 0 -> SSSS 20
    let bad_dht = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, 2, false),
            t_long(257, 2, false),
            t_short(258, 12, false),
            t_short(259, 34713, false),
            t_undef(0x0096, &lin),
            t_undef(347, &bad_jt),
            t_long(279, 4, false),
        ],
        273,
        &[0, 0, 0, 0],
    );
    assert!(decode_camera_raw(&bad_dht, &budget).is_err());
}

// ---------------------------------------------------------------------------
// 3. Sony ARW / SR2
// ---------------------------------------------------------------------------

#[test]
fn arw2_delta_tone_curve_uncompressed_and_tiled_ljpeg() {
    let budget = ResourceBudget::default();

    // ARW2 32x4 exercising shifts 0, 1, 2, 3, 4 and a flat all-zero imax==imin block.
    let (w, h) = (32u32, 4u32);
    let mut payload = Vec::with_capacity(128);
    let mut recon11 = vec![0u16; 128];
    let spans = [100u16, 200, 400, 900, 1900, 0, 50, 2047];
    for y in 0..4usize {
        for parity in 0..2usize {
            let span = spans[y * 2 + parity];
            if span == 0 {
                // Flat block with max=min=300 and imax=imin=5.
                let word = 300u128 | (300u128 << 11) | (5u128 << 22) | (5u128 << 26);
                payload.extend_from_slice(&word.to_le_bytes());
                for i in 0..16 {
                    recon11[y * 32 + i * 2 + parity] = 300;
                }
            } else {
                let mut vals = [0u16; 16];
                for (i, v) in vals.iter_mut().enumerate() {
                    *v = ((u32::from(span) * i as u32) / 15) as u16;
                }
                let (blk, rec) = encode_arw2_block(vals);
                payload.extend_from_slice(&blk);
                for i in 0..16 {
                    recon11[y * 32 + i * 2 + parity] = rec[i];
                }
            }
        }
    }

    // Plain ARW2 (bps=8 -> effective 14-bit, shift_up=3) + Sony metadata tags.
    let arw = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 8, false),
            t_short(259, 32767, false),
            t_short(262, 32803, false),
            t_ascii(271, "SONY"),
            t_shorts(0x7010, &[0, 0, 0, 0], false), // no-op tone curve
            t_shorts(0x7310, &[128, 128, 128, 128], false),
            t_shorts(0x787F, &[15000, 15500, 15200], false), // RGB -> RGGB
            t_sshorts(0x7313, &[2048, 1024, 1024, 1536], false),
            t_sshorts(0x7800, &[1024, 0, 0, 0, 1024, 0, 0, 0, 1024], false),
            t_long(279, payload.len() as u32, false),
        ],
        273,
        &payload,
    );
    let raw = decode_camera_raw(&arw, &budget).unwrap();
    assert_eq!(raw.metadata.format, CameraRawFormat::Arw);
    assert_eq!(raw.metadata.bit_depth.bits(), 14);
    assert_eq!(
        raw.mosaic.samples,
        recon11.iter().map(|&v| v << 3).collect::<Vec<_>>()
    );
    assert_eq!(raw.metadata.black_level, Some([128.0; 4]));
    assert_eq!(
        raw.metadata.white_level,
        Some([15000.0, 15500.0, 15500.0, 15200.0])
    );
    assert_eq!(
        raw.metadata.color_matrix_1,
        Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    );
    assert_facade_parity("arw2", &arw, ContainerKind::Tiff, w, h, &budget);

    // ARW2 with SonyToneCurve (0x7010) 5-segment piecewise-linear (slopes 1, 2, 4, 8, 16).
    // 14-bit wire knees [2048, 4096, 8192, 12288] >> 2 = [512, 1024, 2048, 3072].
    let knees = [2048u16, 4096, 8192, 12288];
    let arw_tc = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 14, false),
            t_short(259, 32767, false),
            t_shorts(0x7010, &knees, false),
            t_long(279, payload.len() as u32, false),
        ],
        273,
        &payload,
    );
    let raw_tc = decode_camera_raw(&arw_tc, &budget).unwrap();
    // Verify the flat 300 block (x = 600 -> 512*1 + (600-512)*2 = 688).
    assert_eq!(raw_tc.mosaic.samples[2 * 32 + 1], 688);
    // Verify 0 -> 0 and 2047 (x=4094 -> 512+1024+4096+8192+1022*16 clamped to 16383).
    assert_eq!(raw_tc.mosaic.samples[0], 0);
    assert_eq!(raw_tc.mosaic.samples[3 * 32 + 31], 16383);

    // ARW2 with explicit LinearizationTable (50712) indexes unshifted 11-bit values.
    let lut: Vec<u16> = (0..2048u16).map(|i| (i * 5) & 0x3FFF).collect();
    let arw_lut = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 14, false),
            t_short(259, 32767, false),
            t_shorts(50712, &lut, false),
            t_long(279, payload.len() as u32, false),
        ],
        273,
        &payload,
    );
    let raw_lut = decode_camera_raw(&arw_lut, &budget).unwrap();
    assert_eq!(
        raw_lut.mosaic.samples,
        recon11.iter().map(|&v| lut[v as usize]).collect::<Vec<_>>()
    );

    // Uncompressed 16-bit (32767 + SonyRawFileType=0 -> 14b, 1 -> 12b) & packed 12-bit (32769).
    for (srt, bits) in [(0u16, 14u8), (1, 12)] {
        let s = make_ramp(6, 4, bits, 0xA000 + u64::from(srt));
        let p = pack_bayer_samples(
            6,
            4,
            bits,
            &s,
            RawPackFormat::Unpacked16Le { bit_depth: bits },
        );
        let f = build_single_ifd_tiff(
            false,
            42,
            None,
            vec![
                t_long(256, 6, false),
                t_long(257, 4, false),
                t_short(258, 16, false),
                t_short(259, 32767, false),
                t_short(0x7000, srt, false),
                t_long(279, p.len() as u32, false),
            ],
            273,
            &p,
        );
        let r = decode_camera_raw(&f, &budget).unwrap();
        assert_eq!(r.metadata.bit_depth.bits(), bits);
        assert_eq!(r.mosaic.samples, s);
    }

    // Tiled LJPEG-92 (Compression 7, 10x6 image with 6x4 tiles -> 2x2 grid, edge clipping).
    let (tw_img, th_img, tw, th) = (10u32, 6u32, 6u32, 4u32);
    let full = make_ramp(tw_img, th_img, 14, 0xA711);
    let mut buf = new_tiff_header(false, 42);
    let mut offs = Vec::new();
    let mut cnts = Vec::new();
    for ty in 0..2u32 {
        for tx in 0..2u32 {
            let mut tile = vec![0u16; (tw * th) as usize];
            for y in 0..th {
                for x in 0..tw {
                    let gx = tx * tw + x;
                    let gy = ty * th + y;
                    if gx < tw_img && gy < th_img {
                        tile[(y * tw + x) as usize] = full[(gy * tw_img + gx) as usize];
                    }
                }
            }
            let enc = encode_ljpeg(&tile, tw, th, 14, 2);
            offs.push(buf.len() as u32);
            cnts.push(enc.len() as u32);
            buf.extend_from_slice(&enc);
        }
    }
    let (ifd_off, _) = append_ifd(
        &mut buf,
        &[
            t_long(256, tw_img, false),
            t_long(257, th_img, false),
            t_short(258, 14, false),
            t_short(259, 7, false),
            t_short(262, 32803, false),
            t_ascii(271, "SONY"),
            t_long(322, tw, false),
            t_long(323, th, false),
            t_longs(324, &offs, false),
            t_longs(325, &cnts, false),
        ],
        false,
        0,
    );
    set_u32(&mut buf, 4, ifd_off, false);
    let tiled = decode_camera_raw(&buf, &budget).unwrap();
    assert_eq!(tiled.mosaic.samples, full);
    assert_eq!(tiled.mosaic.capabilities.seek_tier, SeekTier::TierATile2D);
    assert_eq!(tiled.mosaic.capabilities.tile_grid, Some((2, 2)));
    assert_facade_parity(
        "arw_tiled_ljpeg",
        &buf,
        ContainerKind::Tiff,
        tw_img,
        th_img,
        &budget,
    );

    // Compression 32767 + SonyRawFileType=3 stripped LJPEG-92.
    let lj = encode_ljpeg(&full, tw_img, th_img, 14, 2);
    let arw_lj = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, tw_img, false),
            t_long(257, th_img, false),
            t_short(258, 8, false),
            t_short(259, 32767, false),
            t_short(0x7000, 3, false),
            t_long(279, lj.len() as u32, false),
        ],
        273,
        &lj,
    );
    assert_eq!(
        decode_camera_raw(&arw_lj, &budget).unwrap().mosaic.samples,
        full
    );
}

#[test]
fn arw_adversarial_blocks_widths_curves_and_unsupported() {
    let budget = ResourceBudget::default();
    let mk_arw2 = |w: u32, extra: Vec<Tag>, data: &[u8]| {
        let mut tags = vec![
            t_long(256, w, false),
            t_long(257, 1, false),
            t_short(258, 8, false),
            t_short(259, 32767, false),
            t_long(279, data.len() as u32, false),
        ];
        tags.extend(extra);
        build_single_ifd_tiff(false, 42, None, tags, 273, data)
    };

    // Width not multiple of 32 & truncated strip.
    assert!(decode_camera_raw(&mk_arw2(30, vec![], &[0u8; 30]), &budget).is_err());
    assert!(decode_camera_raw(&mk_arw2(32, vec![], &[0u8; 31]), &budget).is_err());

    // max < min.
    let mut bad_mm = [0u8; 32];
    bad_mm[..16].copy_from_slice(&(10u128 | (20u128 << 11) | (1u128 << 26)).to_le_bytes());
    assert!(decode_camera_raw(&mk_arw2(32, vec![], &bad_mm), &budget).is_err());

    // imax == imin with max != min.
    let mut bad_idx = [0u8; 32];
    bad_idx[..16]
        .copy_from_slice(&(20u128 | (10u128 << 11) | (3u128 << 22) | (3u128 << 26)).to_le_bytes());
    assert!(decode_camera_raw(&mk_arw2(32, vec![], &bad_idx), &budget).is_err());

    // Bad SonyToneCurve (wrong count, non-monotonic, > 16384).
    for tc in [
        t_shorts(0x7010, &[1, 2, 3], false),
        t_shorts(0x7010, &[100, 50, 200, 300], false),
        t_shorts(0x7010, &[100, 200, 300, 16_385], false),
    ] {
        assert!(decode_camera_raw(&mk_arw2(32, vec![tc], &[0u8; 32]), &budget).is_err());
    }

    // ARW6 (SonyRawFileType=6) and Compression 32766 -> UnsupportedFeature.
    assert!(matches!(
        decode_camera_raw(
            &mk_arw2(32, vec![t_short(0x7000, 6, false)], &[0u8; 32]),
            &budget
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let alt = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, 32, false),
            t_long(257, 1, false),
            t_short(259, 32766, false),
            t_ascii(271, "SONY"),
            t_long(279, 32, false),
        ],
        273,
        &[0u8; 32],
    );
    assert!(matches!(
        decode_camera_raw(&alt, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}

fn sr2_crypt_test(buf: &mut [u8], mut key: u32) {
    let mut pad = [0u32; 128];
    for slot in &mut pad[..4] {
        key = key.wrapping_mul(48_828_125).wrapping_add(1);
        *slot = key;
    }
    pad[3] = (pad[3] << 1) | ((pad[0] ^ pad[2]) >> 31);
    for p in 4..127 {
        pad[p] = ((pad[p - 4] ^ pad[p - 2]) << 1) | ((pad[p - 3] ^ pad[p - 1]) >> 31);
    }
    let (words, _) = buf.as_chunks_mut::<4>();
    for (p, chunk) in (127usize..).zip(words.iter_mut()) {
        let w = pad[(p + 1) & 127] ^ pad[(p + 65) & 127];
        pad[p & 127] = w;
        *chunk = (u32::from_be_bytes(*chunk) ^ w).to_be_bytes();
    }
}

fn append_encrypted_sr2_ifd(
    buf: &mut Vec<u8>,
    tags: &[Tag],
    key: Option<u32>,
    self_cycle: bool,
) -> (u32, u32) {
    let start = buf.len() as u32;
    let (_, next_pos) = append_ifd(buf, tags, false, 0);
    if self_cycle {
        set_u32(buf, next_pos, start, false);
    }
    while !(buf.len() - start as usize).is_multiple_of(4) {
        buf.push(0);
    }
    let end = buf.len();
    if let Some(k) = key {
        sr2_crypt_test(&mut buf[start as usize..end], k);
    }
    (start, (end - start as usize) as u32)
}

fn build_arw2_payload(w: u32, h: u32, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity((w * h) as usize);
    for _ in 0..((w / 32) * h * 2) {
        let span = [0u16, 60, 200, 450, 900, 2000][(rng.next_u64() % 6) as usize];
        let base = (rng.next_u64() as u16) % (2048 - span);
        let vals = core::array::from_fn(|i| base + ((u32::from(span) * i as u32) / 15) as u16);
        let (blk, _) = encode_arw2_block(vals);
        out.extend_from_slice(&blk);
    }
    out
}

fn build_arw_with_ifd0_extra(
    buf: &mut Vec<u8>,
    w: u32,
    h: u32,
    strip_off: u32,
    strip_len: u32,
    extra_ifd0: &[Tag],
) {
    let (sub_off, _) = append_ifd(
        buf,
        &[
            t_long(254, 0, false),
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 8, false),
            t_short(259, 32767, false),
            t_short(262, 32803, false),
            t_long(273, strip_off, false),
            t_long(278, h, false),
            t_long(279, strip_len, false),
        ],
        false,
        0,
    );
    let mut ifd0 = vec![
        t_ascii(271, "SONY"),
        t_ascii(272, "ILCE-7M3"),
        t_long(330, sub_off, false),
    ];
    ifd0.extend_from_slice(extra_ifd0);
    let (ifd0_off, _) = append_ifd(buf, &ifd0, false, 0);
    set_u32(buf, 4, ifd0_off, false);
}

#[test]
fn arw_sr2_subifd_decryption_and_makernote_metadata() {
    let budget = ResourceBudget::default();
    let (w, h) = (32u32, 8u32);
    // Flat val11 = 300 blocks so SonyToneCurve [512, 1024, 2048, 3072] maps 300 -> 688.
    let flat_blk = (300u128 | (300u128 << 11) | (2u128 << 22) | (2u128 << 26)).to_le_bytes();
    let payload: Vec<u8> = flat_blk.repeat((w * h / 16) as usize);

    // 1. Encrypted SR2SubIFD via 0xC634 SR2Private IFD (SonyRawFileType=5 + ActiveArea + SonyCrop).
    let key = 0x5A17_C3E9u32;
    let mut buf = new_tiff_header(false, 42);
    let strip_off = buf.len() as u32;
    buf.extend_from_slice(&payload);
    let (sr2_off, sr2_len) = append_encrypted_sr2_ifd(
        &mut buf,
        &[
            t_short(0x7000, 5, false),
            t_shorts(0x7010, &[2048, 4096, 8192, 12288], false),
            t_shorts(0x7310, &[512, 513, 514, 515], false),
            t_sshorts(0x7313, &[2048, 1024, 1024, 1536], false),
            t_longs(0x74C7, &[4, 2], false),
            t_longs(0x74C8, &[20, 4], false),
            t_sshorts(
                0x7800,
                &[1024, -256, 0, -128, 1280, -128, 0, -256, 1024],
                false,
            ),
            t_shorts(0x787F, &[15360, 15360, 15360], false),
            t_longs(50829, &[1, 2, 7, 30], false),
        ],
        Some(key),
        false,
    );
    let (priv_off, _) = append_ifd(
        &mut buf,
        &[
            t_long(0x7200, sr2_off, false),
            t_long(0x7201, sr2_len, false),
            t_long(0x7221, key, false),
        ],
        false,
        0,
    );
    build_arw_with_ifd0_extra(
        &mut buf,
        w,
        h,
        strip_off,
        payload.len() as u32,
        &[t_long(0xC634, priv_off, false)],
    );
    let raw = decode_camera_raw(&buf, &budget).unwrap();
    assert_eq!(raw.metadata.format, CameraRawFormat::Arw);
    assert!(raw.mosaic.samples.iter().all(|&v| v == 688));
    assert_eq!(raw.metadata.black_level, Some([512.0, 513.0, 514.0, 515.0]));
    assert_eq!(raw.metadata.white_level, Some([15360.0; 4]));
    let wb = raw.metadata.as_shot_neutral.unwrap();
    assert!((wb[0] - 0.5).abs() < 1e-6 && wb[1] == 1.0 && (wb[2] - 2.0 / 3.0).abs() < 1e-6);
    assert_eq!(
        raw.metadata.color_matrix_1,
        Some([[1.0, -0.25, 0.0], [-0.125, 1.25, -0.125], [0.0, -0.25, 1.0],])
    );
    assert_eq!(raw.metadata.active_area, Some([1, 2, 7, 30]));
    // SonyCrop [4, 2, 20, 4] converted relative to ActiveArea origin (left=2, top=1).
    assert_eq!(raw.metadata.default_crop, Some([2, 1, 20, 4]));

    // 2. Encrypted SR2SubIFD via ExifIFD (0x8769) with 4-byte UNDEFINED key and RATIONAL DefaultCrop,
    //    plus plaintext SR2SubIFD when 0x7221 is absent.
    for maybe_key in [Some(0x0000_0000u32), Some(0xDEAD_BEEFu32), None] {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let (off, len) = append_encrypted_sr2_ifd(
            &mut b,
            &[
                t_shorts(0x7310, &[256, 256, 256, 256], false),
                t_rationals(50719, &[(4, 2), (3, 3)], false),
                t_rationals(50720, &[(24, 1), (6, 1)], false),
            ],
            maybe_key,
            false,
        );
        let mut exif_tags = vec![
            t_long(0x7200, off, false),
            t_long(0x7201, len, false),
            t_undef(0x927C, b"OPAQUE_NON_SONY_MN"),
        ];
        if let Some(k) = maybe_key {
            exif_tags.push(t_undef(0x7221, &k.to_le_bytes()));
        }
        let (exif_off, _) = append_ifd(&mut b, &exif_tags, false, 0);
        build_arw_with_ifd0_extra(
            &mut b,
            w,
            h,
            so,
            payload.len() as u32,
            &[t_long(0x8769, exif_off, false)],
        );
        let r = decode_camera_raw(&b, &budget).unwrap();
        assert_eq!(r.metadata.black_level, Some([256.0; 4]));
        assert_eq!(r.metadata.default_crop, Some([2, 1, 24, 6]));
    }

    // 3. Sony Alpha MakerNote (0x927C) with "SONY DSC \0\0\0" and "SONY CAM \0\0\0" headers
    //    holding file-relative tags and pointing to an encrypted SR2SubIFD.
    for hdr in [b"SONY DSC \0\0\0", b"SONY CAM \0\0\0"] {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let (sr2_o, sr2_l) = append_encrypted_sr2_ifd(
            &mut b,
            &[t_shorts(0x787F, &[15000, 15200, 15100], false)],
            Some(0x1357_9BDF),
            false,
        );
        // Reserve 1-entry ExifIFD (2 + 12 + 4 = 18 bytes) so MakerNote starts at exact `mn_off`.
        let exif_off = b.len();
        b.resize(exif_off + 18, 0);
        let mn_off = b.len();
        b.extend_from_slice(hdr);
        append_ifd(
            &mut b,
            &[
                t_long(0x7200, sr2_o, false),
                t_long(0x7201, sr2_l, false),
                t_long(0x7221, 0x1357_9BDF, false),
                t_shorts(0x7310, &[128, 129, 130, 131], false),
            ],
            false,
            0,
        );
        let mn_len = (b.len() - mn_off) as u32;
        b[exif_off..exif_off + 2].copy_from_slice(&1u16.to_le_bytes());
        b[exif_off + 2..exif_off + 4].copy_from_slice(&0x927Cu16.to_le_bytes());
        b[exif_off + 4..exif_off + 6].copy_from_slice(&7u16.to_le_bytes());
        set_u32(&mut b, exif_off + 6, mn_len, false);
        set_u32(&mut b, exif_off + 10, mn_off as u32, false);
        build_arw_with_ifd0_extra(
            &mut b,
            w,
            h,
            so,
            payload.len() as u32,
            &[t_long(0x8769, exif_off as u32, false)],
        );
        let r = decode_camera_raw(&b, &budget).unwrap();
        assert_eq!(r.metadata.black_level, Some([128.0, 129.0, 130.0, 131.0]));
        assert_eq!(
            r.metadata.white_level,
            Some([15000.0, 15200.0, 15200.0, 15100.0])
        );
    }

    // 4. SonyRawFileType 6 (ARW6) and 7 inside encrypted SR2SubIFD -> UnsupportedFeature.
    for bad_type in [6u16, 7u16] {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let (off, len) = append_encrypted_sr2_ifd(
            &mut b,
            &[t_short(0x7000, bad_type, false)],
            Some(0x42),
            false,
        );
        build_arw_with_ifd0_extra(
            &mut b,
            w,
            h,
            so,
            payload.len() as u32,
            &[
                t_long(0x7200, off, false),
                t_long(0x7201, len, false),
                t_long(0x7221, 0x42, false),
            ],
        );
        assert!(matches!(
            decode_camera_raw(&b, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
}

#[test]
fn arw_sr2_subifd_adversarial_bounds_keys_and_cycles() {
    let budget = ResourceBudget::default();
    let payload = [0u8; 32];
    let mk_with_extra = |extra: Vec<Tag>| {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        build_arw_with_ifd0_extra(&mut b, 32, 1, so, 32, &extra);
        b
    };

    // Orphan tags, header overlap, length < 6, truncated/OOB, and offset+length overflow.
    for extra in [
        vec![t_long(0x7200, 16, false)],
        vec![t_long(0x7201, 16, false)],
        vec![t_long(0x7200, 4, false), t_long(0x7201, 16, false)],
        vec![t_long(0x7200, 8, false), t_long(0x7201, 4, false)],
        vec![t_long(0x7200, 8, false), t_long(0x7201, 100_000, false)],
        vec![t_long(0x7200, u32::MAX, false), t_long(0x7201, 64, false)],
        // 0x7221 key len != 4 or wrong TIFF type.
        vec![t_bytes(0x7221, &[])],
        vec![t_bytes(0x7221, &[1, 2])],
        vec![t_bytes(0x7221, &[1, 2, 3])],
        vec![t_bytes(0x7221, &[1, 2, 3, 4, 5])],
        vec![t_undef(0x7221, &[0; 8])],
        vec![t_longs(0x7221, &[1, 2], false)],
        vec![t_short(0x7221, 1, false)],
        // Invalid ActiveArea / DefaultCrop / SonyCrop.
        vec![t_longs(50829, &[0, 0, 0, 16], false)],
        vec![t_longs(50829, &[0, 0, 2, 32], false)],
        vec![t_longs(50719, &[32, 0], false)],
        vec![t_longs(50720, &[33, 1], false)],
        vec![t_longs(50720, &[0, 1], false)],
        vec![
            t_longs(50719, &[0, 0], false),
            t_longs(50720, &[0, 1], false),
        ],
        vec![
            t_longs(50719, &[30, 0], false),
            t_longs(50720, &[4, 1], false),
        ],
        vec![t_longs(0x74C7, &[0, 0], false)],
        vec![
            t_longs(50829, &[0, 4, 1, 28], false),
            t_longs(0x74C7, &[2, 0], false),
            t_longs(0x74C8, &[10, 1], false),
        ],
    ] {
        assert!(decode_camera_raw(&mk_with_extra(extra), &budget).is_err());
    }

    // Wrong keys and truncated SR2SubIFD (< declared 0x7201 length) never panic.
    let key = 0xCAFE_BABEu32;
    for bad_key in [
        0u32,
        1,
        key ^ 1,
        key ^ 0x8000_0000,
        0x1111_2222,
        0x9999_8888,
        u32::MAX,
    ] {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let (off, len) = append_encrypted_sr2_ifd(
            &mut b,
            &[t_shorts(0x7310, &[10, 20, 30, 40], false)],
            Some(key),
            false,
        );
        build_arw_with_ifd0_extra(
            &mut b,
            32,
            1,
            so,
            32,
            &[
                t_long(0x7200, off, false),
                t_long(0x7201, len, false),
                t_long(0x7221, bad_key, false),
            ],
        );
        assert!(decode_camera_raw(&b, &budget).is_err());
    }

    // SR2SubIFD out-of-line tag escaping before/after the encrypted window.
    for escape_off in [8u32, 0x0001_0000u32] {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let sr2_off = b.len();
        append_ifd(&mut b, &[t_shorts(0x7310, &[1, 2, 3, 4], false)], false, 0);
        set_u32(&mut b, sr2_off + 2 + 8, escape_off, false);
        let sr2_len = (b.len() - sr2_off) as u32;
        build_arw_with_ifd0_extra(
            &mut b,
            32,
            1,
            so,
            32,
            &[
                t_long(0x7200, sr2_off as u32, false),
                t_long(0x7201, sr2_len, false),
            ],
        );
        assert!(decode_camera_raw(&b, &budget).is_err());
    }

    // Cyclic SR2SubIFD: self-loop next_ifd, nested 0x7200, and SR2Private self-loop / alias.
    {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let (off, len) =
            append_encrypted_sr2_ifd(&mut b, &[t_short(0x7000, 2, false)], Some(0x77), true);
        build_arw_with_ifd0_extra(
            &mut b,
            32,
            1,
            so,
            32,
            &[
                t_long(0x7200, off, false),
                t_long(0x7201, len, false),
                t_long(0x7221, 0x77, false),
            ],
        );
        assert!(decode_camera_raw(&b, &budget).is_err());
    }
    {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let (off, len) = append_encrypted_sr2_ifd(
            &mut b,
            &[t_long(0x7200, 8, false), t_long(0x7201, 16, false)],
            Some(0x88),
            false,
        );
        build_arw_with_ifd0_extra(
            &mut b,
            32,
            1,
            so,
            32,
            &[
                t_long(0x7200, off, false),
                t_long(0x7201, len, false),
                t_long(0x7221, 0x88, false),
            ],
        );
        assert!(decode_camera_raw(&b, &budget).is_err());
    }
    {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let priv_off = b.len() as u32;
        let (_, next_pos) = append_ifd(&mut b, &[t_short(0x7000, 2, false)], false, 0);
        set_u32(&mut b, next_pos, priv_off, false);
        build_arw_with_ifd0_extra(&mut b, 32, 1, so, 32, &[t_long(0xC634, priv_off, false)]);
        assert!(decode_camera_raw(&b, &budget).is_err());
    }
    {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let priv_off = b.len() as u32;
        append_ifd(
            &mut b,
            &[t_long(0x7200, priv_off, false), t_long(0x7201, 30, false)],
            false,
            0,
        );
        build_arw_with_ifd0_extra(&mut b, 32, 1, so, 32, &[t_long(0xC634, priv_off, false)]);
        assert!(decode_camera_raw(&b, &budget).is_err());
    }

    // ResourceBudget: max_metadata_bytes blocks reading oversized SR2SubIFD; max_ifd_entries caps it.
    {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let (off, len) = append_encrypted_sr2_ifd(
            &mut b,
            &[
                t_shorts(0x7310, &[1, 2, 3, 4], false),
                t_undef(0x7900, &[0x55; 4096]),
            ],
            Some(0x99),
            false,
        );
        build_arw_with_ifd0_extra(
            &mut b,
            32,
            1,
            so,
            32,
            &[
                t_long(0x7200, off, false),
                t_long(0x7201, len, false),
                t_long(0x7221, 0x99, false),
            ],
        );
        let tight_meta = ResourceBudget {
            max_metadata_bytes: 512,
            ..ResourceBudget::default()
        };
        let metered = MeteredSource::new(SliceSource::new(&b));
        assert!(matches!(
            decode_camera_raw_source(&metered, &tight_meta),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::MetadataBytes,
                ..
            })
        ));
        assert!(metered.meter().bytes_read() < 1024);

        let tight_entries = ResourceBudget {
            max_ifd_entries: 15,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            decode_camera_raw(&b, &tight_entries),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::IfdEntries,
                ..
            })
        ));
    }

    // Tiled ARW: TileWidth/TileLength == 0, exceeding budget, and odd-offset overflow.
    for (tw, th, off, cnt) in [
        (0u32, 4u32, 8u32, 16u32),
        (4, 0, 8, 16),
        (100_000, 4, 8, 16),
        (4, 4, u32::MAX - 2, 32),
    ] {
        let mut b = new_tiff_header(false, 42);
        b.extend_from_slice(&[0u8; 32]);
        let (ifd_off, _) = append_ifd(
            &mut b,
            &[
                t_long(256, 4, false),
                t_long(257, 4, false),
                t_short(258, 14, false),
                t_short(259, 1, false),
                t_short(262, 32803, false),
                t_ascii(271, "SONY"),
                t_long(322, tw, false),
                t_long(323, th, false),
                t_long(324, off, false),
                t_long(325, cnt, false),
            ],
            false,
            0,
        );
        set_u32(&mut b, 4, ifd_off, false);
        assert!(decode_camera_raw(&b, &budget).is_err());
    }
}

fn build_tiled_arw<F: Fn(&[u16], u32, u32) -> Vec<u8>>(
    full: &[u16],
    dims: (u32, u32, u32, u32),
    bps: u16,
    compression: u16,
    sony_raw_type: Option<u16>,
    encode_tile: F,
) -> (Vec<u8>, Vec<u32>) {
    let (w, h, tw, th) = dims;
    let cols = w.div_ceil(tw);
    let rows = h.div_ceil(th);
    let mut buf = new_tiff_header(false, 42);
    let mut offs = Vec::new();
    let mut cnts = Vec::new();
    for ty in 0..rows {
        for tx in 0..cols {
            let mut tile = vec![0u16; (tw * th) as usize];
            for y in 0..th {
                for x in 0..tw {
                    let (gx, gy) = (tx * tw + x, ty * th + y);
                    if gx < w && gy < h {
                        tile[(y * tw + x) as usize] = full[(gy * w + gx) as usize];
                    }
                }
            }
            let enc = encode_tile(&tile, tw, th);
            offs.push(buf.len() as u32);
            cnts.push(enc.len() as u32);
            buf.extend_from_slice(&enc);
        }
    }
    let mut tags = vec![
        t_long(256, w, false),
        t_long(257, h, false),
        t_short(258, bps, false),
        t_short(259, compression, false),
        t_short(262, 32803, false),
        t_ascii(271, "SONY"),
        t_long(322, tw, false),
        t_long(323, th, false),
        t_longs(324, &offs, false),
        t_longs(325, &cnts, false),
    ];
    if let Some(srt) = sony_raw_type {
        tags.push(t_short(0x7000, srt, false));
    }
    let (ifd_off, _) = append_ifd(&mut buf, &tags, false, 0);
    set_u32(&mut buf, 4, ifd_off, false);
    (buf, cnts)
}

#[test]
fn arw_tiled_and_stripped_seekable_roi_and_cfa_shift() {
    let budget = ResourceBudget::default();
    let (w, h, tw, th) = (22u32, 14u32, 6u32, 5u32); // 4x3 grid with edge clipping
    let full14 = make_ramp(w, h, 14, 0xA18_0001);
    let full12 = make_ramp(w, h, 12, 0xA18_0002);

    let cases = vec![
        {
            let (b, c) = build_tiled_arw(&full14, (w, h, tw, th), 14, 7, None, |t, tw, th| {
                encode_ljpeg(t, tw, th, 14, 2)
            });
            ("ljpeg_c7", &full14, b, c)
        },
        {
            let (b, c) =
                build_tiled_arw(&full14, (w, h, tw, th), 8, 32767, Some(3), |t, tw, th| {
                    encode_ljpeg(t, tw, th, 14, 2)
                });
            ("ljpeg_srt3", &full14, b, c)
        },
        {
            let (b, c) =
                build_tiled_arw(&full14, (w, h, tw, th), 14, 32767, Some(4), |t, tw, th| {
                    encode_ljpeg(t, tw, th, 14, 2)
                });
            ("ljpeg_srt4", &full14, b, c)
        },
        {
            let (b, c) = build_tiled_arw(&full14, (w, h, tw, th), 14, 1, None, |t, tw, th| {
                pack_bayer_samples(tw, th, 14, t, RawPackFormat::Unpacked16Le { bit_depth: 14 })
            });
            ("uncomp_c1", &full14, b, c)
        },
        {
            let (b, c) =
                build_tiled_arw(&full14, (w, h, tw, th), 16, 32767, Some(0), |t, tw, th| {
                    pack_bayer_samples(tw, th, 14, t, RawPackFormat::Unpacked16Le { bit_depth: 14 })
                });
            ("uncomp_srt0", &full14, b, c)
        },
        {
            let (b, c) = build_tiled_arw(&full12, (w, h, tw, th), 12, 32769, None, |t, tw, th| {
                pack_bayer_samples(tw, th, 12, t, RawPackFormat::Packed12Le)
            });
            ("packed12_le", &full12, b, c)
        },
        {
            let (b, c) = build_tiled_arw(&full14, (w, h, tw, th), 14, 32769, None, |t, tw, th| {
                pack_bayer_samples(tw, th, 14, t, RawPackFormat::Packed14Le)
            });
            ("packed14_le", &full14, b, c)
        },
    ];

    let rois = [
        (0u32, 0u32, 4u32, 4u32), // even, even (single tile 0,0)
        (7, 6, 4, 3),             // odd, even (single tile 1,1)
        (6, 7, 3, 2),             // even, odd (single tile 1,1)
        (7, 7, 3, 2),             // odd, odd (single tile 1,1)
        (5, 3, 9, 8),             // cross-tile (3x3 tiles)
        (19, 11, 3, 3),           // edge-clipped bottom-right (single tile 3,2)
        (0, 0, w, h),             // full image
    ];

    for (label, expected, bytes, tile_cnts) in &cases {
        let full_m = MeteredSource::new(SliceSource::new(bytes));
        let full_img = decode_camera_raw_source(&full_m, &budget).unwrap();
        let full_read = full_m.meter().bytes_read();
        assert_eq!(&full_img.mosaic.samples, *expected, "{label}");
        assert!(full_img.mosaic.capabilities.supports_roi, "{label}");
        assert_eq!(
            full_img.mosaic.capabilities.seek_tier,
            SeekTier::TierATile2D
        );
        assert_eq!(full_img.mosaic.capabilities.tile_grid, Some((4, 3)));

        let total_tiles: u64 = tile_cnts.iter().map(|&c| u64::from(c)).sum();
        for &(rx, ry, rw, rh) in &rois {
            let roi_m = MeteredSource::new(SliceSource::new(bytes));
            let roi = decode_camera_raw_roi_source(&roi_m, (rx, ry, rw, rh), &budget).unwrap();
            let roi_read = roi_m.meter().bytes_read();
            assert_eq!(
                roi.pattern().unwrap(),
                shift_bayer_pattern(CfaPattern::Rggb, rx, ry).unwrap(),
                "{label} ({rx},{ry})"
            );
            let mut want = Vec::with_capacity((rw * rh) as usize);
            for y in ry..ry + rh {
                let off = (y * w + rx) as usize;
                want.extend_from_slice(&expected[off..off + rw as usize]);
            }
            assert_eq!(roi.samples, want, "{label} ({rx},{ry},{rw},{rh})");

            let (tx0, tx1) = (rx / tw, (rx + rw - 1) / tw);
            let (ty0, ty1) = (ry / th, (ry + rh - 1) / th);
            let mut hit_bytes = 0u64;
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    hit_bytes += u64::from(tile_cnts[(ty * 4 + tx) as usize]);
                }
            }
            assert_eq!(
                full_read - roi_read,
                total_tiles - hit_bytes,
                "{label} exact skipped tile bytes for ({rx},{ry},{rw},{rh})"
            );
            if hit_bytes < total_tiles {
                assert!(roi_read < full_read);
                let tight = ResourceBudget {
                    max_bytes_read: roi_read,
                    ..ResourceBudget::default()
                };
                assert!(
                    decode_camera_raw_roi_source(
                        &SliceSource::new(bytes),
                        (rx, ry, rw, rh),
                        &tight
                    )
                    .is_ok()
                );
                assert!(decode_camera_raw_source(&SliceSource::new(bytes), &tight).is_err());
            }
        }
    }

    // Multi-strip ARW2 ROI (64x16, 4 strips of 4 rows) crossing 32-px group boundary + tone curve.
    let (aw, ah, rps) = (64u32, 16u32, 4u32);
    let payload = build_arw2_payload(aw, ah, 0xA18_2222);
    let mut arw = new_tiff_header(false, 42);
    let mut offs = Vec::new();
    let mut cnts = Vec::new();
    for s in 0..4usize {
        let chunk = &payload[s * 256..(s + 1) * 256];
        offs.push(arw.len() as u32);
        cnts.push(chunk.len() as u32);
        arw.extend_from_slice(chunk);
    }
    let (ifd_off, _) = append_ifd(
        &mut arw,
        &[
            t_long(256, aw, false),
            t_long(257, ah, false),
            t_short(258, 8, false),
            t_short(259, 32767, false),
            t_longs(273, &offs, false),
            t_long(278, rps, false),
            t_longs(279, &cnts, false),
            t_shorts(0x7010, &[2048, 4096, 8192, 12288], false),
        ],
        false,
        0,
    );
    set_u32(&mut arw, 4, ifd_off, false);
    let fm = MeteredSource::new(SliceSource::new(&arw));
    let full = decode_camera_raw_source(&fm, &budget).unwrap();
    let rm = MeteredSource::new(SliceSource::new(&arw));
    let roi = decode_camera_raw_roi_source(&rm, (17, 5, 31, 3), &budget).unwrap();
    assert_eq!(roi.pattern().unwrap(), CfaPattern::Bggr);
    assert_eq!(fm.meter().bytes_read() - rm.meter().bytes_read(), 3 * 256);
    for dy in 0..3usize {
        let src_off = (5 + dy) * aw as usize + 17;
        assert_eq!(
            &roi.samples[dy * 31..(dy + 1) * 31],
            &full.mosaic.samples[src_off..src_off + 31]
        );
    }
    for bad in [
        (0, 0, 0, 1),
        (0, 0, 1, 0),
        (u32::MAX, 0, 2, 1),
        (60, 0, 5, 1),
        (0, 15, 1, 2),
    ] {
        assert!(decode_camera_raw_roi_source(&SliceSource::new(&arw), bad, &budget).is_err());
    }
}

#[test]
fn arw_simd_and_parallel_executor_parity() {
    let budget = ResourceBudget::default();
    let (w, h) = (64u32, 64u32);
    let payload = build_arw2_payload(w, h, 0xA18_514D);
    let lut: Vec<u16> = (0..2048u16).map(|i| (i * 7 + 3) & 0x3FFF).collect();

    for extra in [
        vec![],
        vec![t_shorts(0x7010, &[2048, 4096, 8192, 12288], false)],
        vec![t_shorts(50712, &lut, false)],
    ] {
        let mut tags = vec![
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 8, false),
            t_short(259, 32767, false),
            t_ascii(271, "SONY"),
            t_long(279, payload.len() as u32, false),
        ];
        tags.extend(extra);
        let arw = build_single_ifd_tiff(false, 42, None, tags, 273, &payload);
        let safe = decode_camera_raw_with_simd(&arw, &budget, false).unwrap();
        let simd = decode_camera_raw_with_simd(&arw, &budget, true).unwrap();
        assert_eq!(simd.mosaic.samples, safe.mosaic.samples);
        let ctx_simd = ImgContext::new(budget.clone())
            .unwrap()
            .with_simd_enabled(true);
        let dec = ctx_simd.decode_bytes(&arw).unwrap();
        assert_eq!((dec.spec.width, dec.spec.height), (w, h));
    }

    // Invalid block error parity between safe SWAR and SIMD.
    let mut bad_payload = payload[..64].to_vec();
    bad_payload[48..64].copy_from_slice(&(10u128 | (20u128 << 11) | (1u128 << 26)).to_le_bytes());
    let bad_arw = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, 32, false),
            t_long(257, 2, false),
            t_short(258, 8, false),
            t_short(259, 32767, false),
            t_long(279, 64, false),
        ],
        273,
        &bad_payload,
    );
    assert_eq!(
        format!(
            "{:?}",
            decode_camera_raw_with_simd(&bad_arw, &budget, false).unwrap_err()
        ),
        format!(
            "{:?}",
            decode_camera_raw_with_simd(&bad_arw, &budget, true).unwrap_err()
        ),
    );

    // Parallel band dispatch across 4x4 tiled LJPEG, 4x1 tiled LJPEG, single-strip ARW2,
    // and 4-strip ARW2.
    let full_4x4 = make_ramp(32, 32, 14, 0x000A_1844);
    let (tiled_4x4, _) = build_tiled_arw(&full_4x4, (32, 32, 8, 8), 14, 7, None, |t, tw, th| {
        encode_ljpeg(t, tw, th, 14, 2)
    });
    let full_4x1 = make_ramp(32, 8, 14, 0x000A_1841);
    let (tiled_4x1, _) = build_tiled_arw(&full_4x1, (32, 8, 8, 8), 14, 7, None, |t, tw, th| {
        encode_ljpeg(t, tw, th, 14, 2)
    });
    let single_arw2 = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 8, false),
            t_short(259, 32767, false),
            t_shorts(0x7010, &[2048, 4096, 8192, 12288], false),
            t_long(279, payload.len() as u32, false),
        ],
        273,
        &payload,
    );
    let mut multi_arw2 = new_tiff_header(false, 42);
    let mut offs = Vec::new();
    let mut cnts = Vec::new();
    for s in 0..4usize {
        offs.push(multi_arw2.len() as u32);
        cnts.push(1024);
        multi_arw2.extend_from_slice(&payload[s * 1024..(s + 1) * 1024]);
    }
    let (ifd_off, _) = append_ifd(
        &mut multi_arw2,
        &[
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 8, false),
            t_short(259, 32767, false),
            t_longs(273, &offs, false),
            t_long(278, 16, false),
            t_longs(279, &cnts, false),
        ],
        false,
        0,
    );
    set_u32(&mut multi_arw2, 4, ifd_off, false);

    let ctx = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);
    for (name, bytes) in [
        ("tiled_4x4", &tiled_4x4),
        ("tiled_4x1", &tiled_4x1),
        ("single_arw2", &single_arw2),
        ("multi_arw2", &multi_arw2),
    ] {
        let seq = decode_camera_raw(bytes, &budget).unwrap();
        let max_batch = AtomicUsize::new(0);
        let run = |bands: &mut [&mut [u16]], task: &RawBandTask<'_>| -> ImgResult<()> {
            max_batch.fetch_max(bands.len(), Ordering::Relaxed);
            std::thread::scope(|scope| {
                let handles: Vec<_> = bands
                    .iter_mut()
                    .enumerate()
                    .map(|(i, band)| scope.spawn(move || task(i, band)))
                    .collect();
                for h in handles {
                    h.join().expect("band worker panicked")?;
                }
                Ok(())
            })
        };
        let par = decode_camera_raw_source_with_bands(
            &SliceSource::new(bytes),
            &budget,
            true,
            4,
            Some(&run),
        )
        .unwrap();
        assert_eq!(par.mosaic.samples, seq.mosaic.samples, "{name}");
        assert!(
            max_batch.load(Ordering::Relaxed) >= 2,
            "{name} should parallelize"
        );

        let via_seq = ctx
            .decode_camera_raw_source_with(&SliceSource::new(bytes), &SequentialExecutor::new())
            .unwrap();
        assert_eq!(via_seq.mosaic.samples, seq.mosaic.samples, "{name}");

        #[cfg(feature = "parallel")]
        {
            let rayon_exec = libimg::RayonExecutor::new(4).unwrap();
            let via_rayon = ctx
                .decode_camera_raw_source_with(&SliceSource::new(bytes), &rayon_exec)
                .unwrap();
            assert_eq!(via_rayon.mosaic.samples, seq.mosaic.samples, "{name}");
        }
    }

    // Tight max_live_bytes caps multi-strip ARW2 concurrency to 2 (out=8192 + 2*1024 = 10240).
    let tight = ResourceBudget {
        max_live_bytes: 8192 + 2 * 1024,
        ..ResourceBudget::default()
    };
    let max_batch = AtomicUsize::new(0);
    let run = |bands: &mut [&mut [u16]], task: &RawBandTask<'_>| -> ImgResult<()> {
        max_batch.fetch_max(bands.len(), Ordering::Relaxed);
        for (i, band) in bands.iter_mut().enumerate() {
            task(i, band)?;
        }
        Ok(())
    };
    decode_camera_raw_source_with_bands(
        &SliceSource::new(&multi_arw2),
        &tight,
        false,
        8,
        Some(&run),
    )
    .unwrap();
    assert_eq!(max_batch.load(Ordering::Relaxed), 2);
}

#[test]
fn m18_w2_wave1_carry_forwards_and_dng_parallel_executor() {
    use libimg::raw::{
        DngCompression, DngFloatMosaic, DngLinearBuffer, DngLinearSamples, DngMetadata, DngPayload,
        DngSampleFormat, DngWriteOptions, RawBandTask, RawMosaicBuffer, arw_to_dng,
        arw_to_dng_with_options, decode_dng_any, decode_dng_source_with_bands, encode_dng,
        encode_dng_payload, preflight_dng_source, raw_to_dng_with_options,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let budget = ResourceBudget::default();

    // P2-1: Compression=32767 + BitsPerSample=16 + SonyRawFileType=3|4 routes to LJPEG-92.
    let (lw, lh) = (16u32, 8u32);
    let lj_samples: Vec<u16> = (0..(lw * lh))
        .map(|i| ((i * 257 + 19) & 0x3FFF) as u16)
        .collect();
    let lj_bytes = encode_ljpeg(&lj_samples, lw, lh, 16, 2);
    for srt in [3u16, 4] {
        let arw = build_single_ifd_tiff(
            false,
            42,
            None,
            vec![
                t_long(256, lw, false),
                t_long(257, lh, false),
                t_short(258, 16, false),
                t_short(259, 32767, false),
                t_short(262, 32803, false),
                t_ascii(271, "SONY"),
                t_ascii(272, "ILCE-1"),
                t_short(277, 1, false),
                t_long(278, lh, false),
                t_long(279, lj_bytes.len() as u32, false),
                t_short(0x7000, srt, false),
                t_shorts(33421, &[2, 2], false),
                t_bytes(33422, &[0, 1, 1, 2]),
            ],
            273,
            &lj_bytes,
        );
        let dec = decode_camera_raw(&arw, &budget).unwrap();
        assert_eq!(dec.metadata.format, CameraRawFormat::Arw);
        assert_eq!(dec.mosaic.samples, lj_samples, "srt={srt}");
    }

    // P3-1: ARW lone DefaultCropOrigin/DefaultCropSize default the omitted tag, and
    // arw_to_dng preserves default_crop + orientation while rejecting cfa_pattern mismatch.
    let (w, h) = (32u32, 8u32);
    let payload = build_arw2_payload(w, h, 0x1802_0001);
    let mk_arw = |extra: Vec<Tag>| {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        build_arw_with_ifd0_extra(&mut b, w, h, so, payload.len() as u32, &extra);
        b
    };
    let lone_o = decode_camera_raw(&mk_arw(vec![t_longs(50719, &[4, 2], false)]), &budget).unwrap();
    assert_eq!(lone_o.metadata.default_crop, Some([4, 2, 28, 6]));
    let lone_s =
        decode_camera_raw(&mk_arw(vec![t_longs(50720, &[20, 5], false)]), &budget).unwrap();
    assert_eq!(lone_s.metadata.default_crop, Some([0, 0, 20, 5]));
    let arw_aa = mk_arw(vec![
        t_short(274, 8, false),
        t_longs(50829, &[1, 2, 7, 30], false),
        t_longs(50719, &[3, 1], false),
    ]);
    let mut dec_aa = decode_camera_raw(&arw_aa, &budget).unwrap();
    assert_eq!(dec_aa.metadata.default_crop, Some([3, 1, 25, 5]));
    assert_eq!(dec_aa.metadata.orientation, Some(8));
    let dng_aa = arw_to_dng(&arw_aa, &budget).unwrap();
    let dng_meta = preflight_dng_source(&SliceSource::new(&dng_aa), &budget).unwrap();
    assert_eq!(dng_meta.default_crop, Some([3, 1, 25, 5]));
    assert_eq!(dng_meta.orientation, Some(8));
    dec_aa.metadata.cfa_pattern = CfaPattern::Bggr;
    assert!(matches!(
        raw_to_dng_with_options(&dec_aa, &DngWriteOptions::default()),
        Err(ImgError::MalformedContainer { .. })
    ));

    // P2-3: arw_to_dng{,_with_options} enforce mosaic_bytes + encoded under max_live_bytes.
    let (bw, bh) = (64u32, 32u32);
    let big_payload = build_arw2_payload(bw, bh, 0x1802_0002);
    let mut big_arw = new_tiff_header(false, 42);
    let bso = big_arw.len() as u32;
    big_arw.extend_from_slice(&big_payload);
    build_arw_with_ifd0_extra(&mut big_arw, bw, bh, bso, big_payload.len() as u32, &[]);
    let mosaic_bytes = u64::from(bw * bh) * 2; // 4096
    // Fits ARW2 decode (mosaic 4096 + payload 2048 = 6144), but not mosaic + 14-bit copy/encoded.
    let decode_only_budget = ResourceBudget {
        max_live_bytes: mosaic_bytes + big_payload.len() as u64,
        ..ResourceBudget::default()
    };
    assert!(decode_camera_raw(&big_arw, &decode_only_budget).is_ok());
    assert!(matches!(
        arw_to_dng(&big_arw, &decode_only_budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    for compression in [
        DngCompression::LosslessJpeg,
        DngCompression::Deflate,
        DngCompression::Uncompressed,
    ] {
        assert!(matches!(
            arw_to_dng_with_options(
                &big_arw,
                &DngWriteOptions {
                    compression,
                    ..DngWriteOptions::default()
                },
                &decode_only_budget,
            ),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }

    // Parallel DNG decode via ImgContext::decode_dng{,_any}_source_with (Seq + Rayon).
    let (dw, dh) = (37u32, 29u32);
    let u_samples: Vec<u16> = (0..(dw * dh))
        .map(|i| ((i * 131 + (i ^ 0x33) * 17) & 0xFFFF) as u16)
        .collect();
    let u_mos = RawMosaicBuffer::new(
        dw,
        dh,
        CfaPattern::Rggb,
        BitDepth::new(16).unwrap(),
        u_samples,
    )
    .unwrap();
    let u_meta = DngMetadata::from_mosaic(&u_mos).unwrap();
    let dng_tiled_lj = encode_dng(
        &u_mos,
        &u_meta,
        &DngWriteOptions {
            compression: DngCompression::LosslessJpeg,
            ljpeg_two_component: true,
            tile_size: Some((12, 10)),
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    let dng_1row_lj = encode_dng(
        &u_mos,
        &u_meta,
        &DngWriteOptions {
            compression: DngCompression::LosslessJpeg,
            tile_size: Some((10, 32)),
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    let dng_strip_def = encode_dng(
        &u_mos,
        &u_meta,
        &DngWriteOptions {
            compression: DngCompression::Deflate,
            tiff_predictor: 2,
            rows_per_strip: Some(4),
            ..DngWriteOptions::default()
        },
    )
    .unwrap();

    let caps = libimg::core::DecodeCapabilities {
        seek_tier: libimg::core::SeekTier::TierATile2D,
        tile_grid: None,
        tile_shape: None,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: 32,
        subband_parallelism: 1,
        shrink_scales: 1,
        sparse_zero_tiles: false,
        ..Default::default()
    };
    let fm = DngFloatMosaic {
        width: dw,
        height: dh,
        pattern: CfaPattern::Grbg,
        bit_depth: BitDepth::new(32).unwrap(),
        capabilities: caps,
        samples: (0..(dw * dh)).map(|i| (i % 997) as f32 / 997.0).collect(),
    };
    let dng_float_p3 = encode_dng_payload(
        &DngPayload::CfaF32(fm.clone()),
        &DngMetadata::from_float_mosaic(&fm).unwrap(),
        &DngWriteOptions {
            compression: DngCompression::Deflate,
            tiff_predictor: 3,
            tile_size: Some((12, 10)),
            ..DngWriteOptions::default()
        },
        &budget,
    )
    .unwrap();
    let lin = DngLinearBuffer {
        width: dw,
        height: dh,
        channels: 3,
        bit_depth: BitDepth::new(16).unwrap(),
        sample_format: DngSampleFormat::Uint,
        capabilities: caps,
        samples: DngLinearSamples::U16(
            (0..(dw * dh * 3))
                .map(|i| ((i * 71 + 5) & 0xFFFF) as u16)
                .collect(),
        ),
    };
    let dng_lin_lj = encode_dng_payload(
        &DngPayload::Linear(lin.clone()),
        &DngMetadata::from_linear(&lin).unwrap(),
        &DngWriteOptions {
            compression: DngCompression::LosslessJpeg,
            ljpeg_predictor: 4,
            tile_size: Some((12, 10)),
            ..DngWriteOptions::default()
        },
        &budget,
    )
    .unwrap();

    let ctx_safe = ImgContext::new(budget.clone()).unwrap();
    let ctx_simd = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);
    for (name, bytes) in [
        ("tiled_lj", &dng_tiled_lj),
        ("1row_lj", &dng_1row_lj),
        ("strip_def", &dng_strip_def),
    ] {
        let s = ctx_safe
            .decode_dng_source_with(&SliceSource::new(bytes), &SequentialExecutor::new())
            .unwrap();
        let v = ctx_simd
            .decode_dng_source_with(&SliceSource::new(bytes), &SequentialExecutor::new())
            .unwrap();
        assert_eq!(s.mosaic.samples, u_mos.samples, "{name}");
        assert_eq!(v.mosaic.samples, u_mos.samples, "{name}");
        #[cfg(feature = "parallel")]
        {
            let rx = libimg::RayonExecutor::new(4).unwrap();
            let r = ctx_simd
                .decode_dng_source_with(&SliceSource::new(bytes), &rx)
                .unwrap();
            assert_eq!(r.mosaic.samples, u_mos.samples, "{name}");
        }
    }

    for (name, bytes) in [("float_p3", &dng_float_p3), ("lin_lj", &dng_lin_lj)] {
        let exp = decode_dng_any(bytes, &budget).unwrap();
        let s = ctx_simd
            .decode_dng_any_source_with(&SliceSource::new(bytes), &SequentialExecutor::new())
            .unwrap();
        assert_eq!(s.payload, exp.payload, "{name}");
        #[cfg(feature = "parallel")]
        {
            let rx = libimg::RayonExecutor::new(4).unwrap();
            let r = ctx_simd
                .decode_dng_any_source_with(&SliceSource::new(bytes), &rx)
                .unwrap();
            assert_eq!(r.payload, exp.payload, "{name}");
        }
        // Full facade auto-probe + decode_bytes parity (safe vs SIMD).
        let ds = ctx_safe.decode_bytes(bytes).unwrap();
        let dv = ctx_simd.decode_bytes(bytes).unwrap();
        assert_eq!(ds.spec, dv.spec, "{name}");
        assert_eq!(ds.data, dv.data, "{name}");
    }

    // Tight max_live_bytes caps multi-strip DNG concurrency below requested 8 workers.
    let raw_bytes = u64::from(dw * dh) * 2;
    let strip_mos = encode_dng(
        &u_mos,
        &u_meta,
        &DngWriteOptions {
            compression: DngCompression::Uncompressed,
            rows_per_strip: Some(4),
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    let one_strip = u64::from(dw * 4) * 2;
    let tight_dng = ResourceBudget {
        max_live_bytes: raw_bytes + 2 * one_strip,
        ..ResourceBudget::default()
    };
    let seen_max = AtomicUsize::new(0);
    let run = |bands: &mut [&mut [u16]], task: &RawBandTask<'_>| -> ImgResult<()> {
        seen_max.fetch_max(bands.len(), Ordering::Relaxed);
        for (i, band) in bands.iter_mut().enumerate() {
            task(i, band)?;
        }
        Ok(())
    };
    let got = decode_dng_source_with_bands(
        &SliceSource::new(&strip_mos),
        &tight_dng,
        true,
        8,
        Some(&run),
    )
    .unwrap();
    assert_eq!(got.mosaic.samples, u_mos.samples);
    assert_eq!(seen_max.load(Ordering::Relaxed), 2);
}

#[test]
fn arw_to_dng_lossless_roundtrip_and_edge_cases() {
    let budget = ResourceBudget::default();
    let (w, h) = (32u32, 8u32);
    let payload = build_arw2_payload(w, h, 0xA18_D060);

    let make_arw = |white: &[u16], active_area: Option<[u32; 4]>| {
        let mut b = new_tiff_header(false, 42);
        let so = b.len() as u32;
        b.extend_from_slice(&payload);
        let mut sr2_tags = vec![
            t_shorts(0x7010, &[2048, 4096, 8192, 12288], false),
            t_shorts(0x7310, &[510, 511, 512, 513], false),
            t_sshorts(0x7313, &[2048, 1024, 1024, 1600], false),
            t_sshorts(
                0x7800,
                &[1024, -256, 0, -128, 1280, -128, 0, -256, 1024],
                false,
            ),
            t_shorts(0x787F, white, false),
        ];
        if let Some(aa) = active_area {
            sr2_tags.push(t_longs(50829, &aa, false));
        }
        let (off, len) = append_encrypted_sr2_ifd(&mut b, &sr2_tags, Some(0x2468_ACE0), false);
        let (priv_off, _) = append_ifd(
            &mut b,
            &[
                t_long(0x7200, off, false),
                t_long(0x7201, len, false),
                t_long(0x7221, 0x2468_ACE0, false),
            ],
            false,
            0,
        );
        build_arw_with_ifd0_extra(
            &mut b,
            w,
            h,
            so,
            payload.len() as u32,
            &[t_long(0xC634, priv_off, false)],
        );
        b
    };

    // Full-mosaic roundtrip across default LJPEG, Uncompressed, Deflate+Predictor2, and tiled LJPEG.
    let arw = make_arw(&[15360, 15360, 15360], None);
    let orig = decode_camera_raw(&arw, &budget).unwrap();
    let dngs = [
        arw_to_dng(&arw, &budget).unwrap(),
        raw_mosaic_to_dng(&orig).unwrap(),
        arw_to_dng_with_options(&arw, &DngWriteOptions::default(), &budget).unwrap(),
        arw_to_dng_with_options(
            &arw,
            &DngWriteOptions {
                compression: DngCompression::Deflate,
                tiff_predictor: 2,
                ..DngWriteOptions::default()
            },
            &budget,
        )
        .unwrap(),
        arw_to_dng_with_options(
            &arw,
            &DngWriteOptions {
                compression: DngCompression::LosslessJpeg,
                tile_size: Some((16, 4)),
                ljpeg_two_component: true,
                ..DngWriteOptions::default()
            },
            &budget,
        )
        .unwrap(),
    ];
    for dng_bytes in &dngs {
        let dec = decode_dng(dng_bytes, &budget).unwrap();
        assert_eq!(dec.mosaic.samples, orig.mosaic.samples);
        assert_eq!(dec.mosaic.pattern().unwrap(), CfaPattern::Rggb);
        assert_eq!(dec.metadata.make.as_deref(), Some("SONY"));
        assert_eq!(dec.metadata.model.as_deref(), Some("ILCE-7M3"));
        assert_eq!(
            dec.metadata.unique_camera_model.as_deref(),
            Some("SONY ILCE-7M3")
        );
        assert_eq!(dec.metadata.black_level, Some([510.0, 511.0, 512.0, 513.0]));
        assert_eq!(dec.metadata.white_level, Some([15360.0; 4]));
        assert_eq!(dec.metadata.active_area, None);
        let owb = orig.metadata.as_shot_neutral.unwrap();
        let dwb = dec.metadata.as_shot_neutral.unwrap();
        for i in 0..3 {
            assert!((owb[i] - dwb[i]).abs() < 1e-4);
        }
        assert_eq!(dec.metadata.color_matrix_1, orig.metadata.color_matrix_1);
    }

    // Non-uniform Sony RGB WhiteLevel collapses to conservative floored min; pixels stay exact.
    let arw_nu = make_arw(&[15000, 15500, 15200], None);
    let dec_nu = decode_dng(&arw_to_dng(&arw_nu, &budget).unwrap(), &budget).unwrap();
    assert_eq!(dec_nu.metadata.white_level, Some([15000.0; 4]));
    assert_eq!(dec_nu.mosaic.samples, orig.mosaic.samples);

    // Even and odd ActiveArea preserve cropped mosaic and anchor CFA + 2x2 BlackLevel at (left, top).
    for (aa, want_cfa, want_bl) in [
        (
            [2u32, 4, 6, 28],
            CfaPattern::Rggb,
            [510.0, 511.0, 512.0, 513.0],
        ),
        (
            [1, 3, 7, 29],
            CfaPattern::Bggr,
            [513.0, 512.0, 511.0, 510.0],
        ),
    ] {
        let arw_aa = make_arw(&[15360], Some(aa));
        let dec = decode_dng(&arw_to_dng(&arw_aa, &budget).unwrap(), &budget).unwrap();
        assert_eq!(dec.metadata.active_area, Some(aa));
        assert_eq!(dec.mosaic.pattern().unwrap(), want_cfa);
        assert_eq!(dec.metadata.black_level, Some(want_bl));
        let [t, l, b, r] = aa;
        let mut want = Vec::new();
        for y in t..b {
            let off = (y * w + l) as usize;
            want.extend_from_slice(&orig.mosaic.samples[off..off + (r - l) as usize]);
        }
        assert_eq!(dec.mosaic.samples, want);
    }

    // Lossy Pt != 0, mismatched metadata, bad WhiteLevel, zero/huge tile_size, and non-ARW input.
    let lossy = DngWriteOptions {
        compression: DngCompression::LosslessJpeg,
        ljpeg_point_transform: 1,
        ..DngWriteOptions::default()
    };
    assert!(arw_to_dng_with_options(&arw, &lossy, &budget).is_err());
    assert!(raw_to_dng_with_options(&orig, &lossy).is_err());
    for bad_tile in [(0, 4), (100_000, 4)] {
        let opts = DngWriteOptions {
            tile_size: Some(bad_tile),
            ..DngWriteOptions::default()
        };
        assert!(arw_to_dng_with_options(&arw, &opts, &budget).is_err());
    }
    let mut bad_dim = orig.clone();
    bad_dim.metadata.width += 1;
    assert!(raw_mosaic_to_dng(&bad_dim).is_err());
    let mut bad_bd = orig.clone();
    bad_bd.metadata.bit_depth = BitDepth::new(12).unwrap();
    assert!(raw_mosaic_to_dng(&bad_bd).is_err());
    let mut bad_wl = orig.clone();
    bad_wl.metadata.white_level = Some([f32::NAN, 100.0, 100.0, 100.0]);
    assert!(raw_mosaic_to_dng(&bad_wl).is_err());
    assert!(matches!(
        arw_to_dng(b"FUJIFILMCCD-RAW 0201", &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}

// ---------------------------------------------------------------------------
// 4. Olympus ORF
// ---------------------------------------------------------------------------

#[test]
fn orf_headers_packed_ljpeg_compressed_and_makernote() {
    let budget = ResourceBudget::default();

    // IIRO (LE 0x4F52), IIRS (LE 0x5352), MMOR (BE 0x4F52) packed & unpacked.
    for (be, ver, comp, pack, bits) in [
        (false, 0x4F52u16, 1u16, RawPackFormat::Packed12Le, 12u8),
        (false, 0x5352, 32769, RawPackFormat::Packed14Le, 14),
        (true, 0x4F52, 1, RawPackFormat::Packed12Be, 12),
        (
            false,
            0x4F52,
            1,
            RawPackFormat::Unpacked16Le { bit_depth: 16 },
            16,
        ),
    ] {
        let s = make_ramp(8, 6, bits, 0x0F00 + u64::from(ver) + u64::from(bits));
        let p = pack_bayer_samples(8, 6, bits, &s, pack);
        let orf = build_single_ifd_tiff(
            be,
            ver,
            None,
            vec![
                t_long(256, 8, be),
                t_long(257, 6, be),
                t_short(258, u16::from(bits), be),
                t_short(259, comp, be),
                t_short(274, 3, be), // Rotate180
                t_long(279, p.len() as u32, be),
            ],
            273,
            &p,
        );
        let raw = decode_camera_raw(&orf, &budget).unwrap();
        assert_eq!(raw.metadata.format, CameraRawFormat::Orf);
        assert_eq!(raw.mosaic.samples, s);
        assert_facade_parity("orf_packed", &orf, ContainerKind::Raw, 8, 6, &budget);
        assert_eq!(
            facade_decode_camera_raw(&orf, &budget)
                .unwrap()
                .spec
                .orientation,
            Some(Orientation::Rotate180)
        );
    }

    // ORF LJPEG-92 (Compression 6 & 7).
    let s_lj = make_ramp(8, 6, 12, 0x0F77);
    let lj = encode_ljpeg(&s_lj, 8, 6, 12, 2);
    for comp in [6u16, 7] {
        let orf = build_single_ifd_tiff(
            false,
            0x4F52,
            None,
            vec![
                t_long(256, 8, false),
                t_long(257, 6, false),
                t_short(258, 12, false),
                t_short(259, comp, false),
                t_long(279, lj.len() as u32, false),
            ],
            273,
            &lj,
        );
        assert_eq!(
            decode_camera_raw(&orf, &budget).unwrap().mosaic.samples,
            s_lj
        );
    }

    // ORF adaptive Golomb-Rice compressed 12-bit & 14-bit (with large jump triggering high==12
    // escape, negative diffs, and smooth region so byte_count < packed_bytes) + MakerNote v3.
    for bits in [12u8, 14] {
        let (w, h) = (16u32, 8u32);
        let max_v = (1u16 << bits) - 1;
        let mut s = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let v = if x == 0 && y == 0 {
                    max_v - 100 // forces high == 12 escape
                } else if x == 2 && y == 0 {
                    200 // large negative diff
                } else {
                    (200 + (x * 2) + (y * 3) + ((x & 1) * 5)) as u16
                };
                s.push(v);
            }
        }
        let comp_bytes = encode_orf_compressed(&s, w as usize, h as usize);
        let packed_len = (w * h * u32::from(bits) / 8) as usize;
        assert!(
            comp_bytes.len() < packed_len,
            "must be smaller than packed to hit compressed path"
        );

        // Build Olympus MakerNote v3: "OLYMPUS\0II\x03\x00" + root IFD at 12 + ImageProcessing sub-IFD.
        let mut mn = b"OLYMPUS\0II\x03\x00".to_vec();
        let ip_off = 12u32 + 2 + 12 + 4; // right after 1-entry root IFD
        append_ifd(&mut mn, &[t_long(0x2040, ip_off, false)], false, 0);
        assert_eq!(mn.len() as u32, ip_off);
        append_ifd(
            &mut mn,
            &[
                t_shorts(0x0100, &[512, 384], false), // R=512, B=384, G=256
                t_shorts(0x0600, &[64, 64, 64, 64], false),
                t_short(0x0611, u16::from(bits), false),
            ],
            false,
            0,
        );

        let mut buf = new_tiff_header(false, 0x4F52);
        let strip_off = buf.len() as u32;
        buf.extend_from_slice(&comp_bytes);
        let (exif_off, _) = append_ifd(&mut buf, &[t_undef(0x927C, &mn)], false, 0);
        let (ifd0_off, _) = append_ifd(
            &mut buf,
            &[
                t_long(256, w, false),
                t_long(257, h, false),
                t_short(259, 1, false),
                t_long(273, strip_off, false),
                t_long(279, comp_bytes.len() as u32, false),
                t_long(0x8769, exif_off, false),
            ],
            false,
            0,
        );
        set_u32(&mut buf, 4, ifd0_off, false);
        let raw = decode_camera_raw(&buf, &budget).unwrap();
        assert_eq!(raw.metadata.bit_depth.bits(), bits);
        assert_eq!(raw.metadata.black_level, Some([64.0; 4]));
        let wb = raw.metadata.as_shot_neutral.unwrap();
        assert!(
            (wb[0] - 0.5).abs() < 1e-4
                && (wb[1] - 1.0).abs() < 1e-4
                && (wb[2] - 2.0 / 3.0).abs() < 1e-4
        );
        assert_eq!(raw.mosaic.samples, s);
        assert_facade_parity("orf_compressed", &buf, ContainerKind::Raw, w, h, &budget);

        // Adversarial: non-zero preamble, truncated, trailing byte, and max_depth=2.
        let mut bad_pre = comp_bytes.clone();
        bad_pre[3] = 1;
        let mut trailing = comp_bytes.clone();
        trailing.push(0);
        for bad in [
            &bad_pre[..],
            &comp_bytes[..comp_bytes.len() - 1],
            &trailing[..],
        ] {
            let f = build_single_ifd_tiff(
                false,
                0x4F52,
                None,
                vec![
                    t_long(256, w, false),
                    t_long(257, h, false),
                    t_short(258, u16::from(bits), false),
                    t_short(259, 1, false),
                    t_long(279, bad.len() as u32, false),
                ],
                273,
                bad,
            );
            assert!(decode_camera_raw(&f, &budget).is_err());
        }
        let shallow = ResourceBudget {
            max_recursion_depth: 2,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            decode_camera_raw(&buf, &shallow),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }

    // Cyclic Olympus MakerNote ImageProcessing -> 12 & decompression ratio bomb.
    let mut cyc_mn = b"OLYMPUS\0II\x03\x00".to_vec();
    append_ifd(&mut cyc_mn, &[t_long(0x2040, 12, false)], false, 0);
    let mut buf = new_tiff_header(false, 0x4F52);
    let s_off = buf.len() as u32;
    buf.extend_from_slice(&[0u8; 32]);
    let (exif_off, _) = append_ifd(&mut buf, &[t_undef(0x927C, &cyc_mn)], false, 0);
    let (ifd0_off, _) = append_ifd(
        &mut buf,
        &[
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(258, 12, false),
            t_long(273, s_off, false),
            t_long(279, 32, false),
            t_long(0x8769, exif_off, false),
        ],
        false,
        0,
    );
    set_u32(&mut buf, 4, ifd0_off, false);
    assert!(decode_camera_raw(&buf, &budget).is_err());

    let ratio_bomb = build_single_ifd_tiff(
        false,
        0x4F52,
        None,
        vec![
            t_long(256, 1024, false),
            t_long(257, 1024, false),
            t_short(258, 12, false),
            t_short(259, 1, false),
            t_long(279, 8, false),
        ],
        273,
        &[0u8; 8],
    );
    assert!(matches!(
        decode_camera_raw(&ratio_bomb, &ResourceBudget::strict()),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

// ---------------------------------------------------------------------------
// 5. Panasonic RW2
// ---------------------------------------------------------------------------

#[test]
fn rw2_uncompressed_v4_v5_v6_v7_borders_and_adversarial() {
    let budget = ResourceBudget::default();

    // Uncompressed/packed (LE & BE, RawFormat absent & 1, all 4 CFA codes, odd border crop).
    for (code, want_cfa) in [
        (1u16, CfaPattern::Rggb),
        (2, CfaPattern::Grbg),
        (3, CfaPattern::Gbrg),
        (4, CfaPattern::Bggr),
    ] {
        let be = code == 3;
        let s = make_ramp(8, 6, 12, 0x5500 + u64::from(code));
        let pack = if be {
            RawPackFormat::Packed12Be
        } else {
            RawPackFormat::Packed12Le
        };
        let p = pack_bayer_samples(8, 6, 12, &s, pack);
        let mut tags = vec![
            t_short(0x0002, 8, be),
            t_short(0x0003, 6, be),
            t_short(0x0009, code, be),
            t_short(0x000A, 12, be),
            t_long(279, p.len() as u32, be),
        ];
        if code != 1 {
            tags.push(t_short(0x002D, 1, be));
        }
        let off_tag = if code == 4 { 0x0111 } else { 0x0118 };
        let rw2 = build_single_ifd_tiff(be, 0x0055, None, tags, off_tag, &p);
        let raw = decode_camera_raw(&rw2, &budget).unwrap();
        assert_eq!(raw.metadata.cfa_pattern, want_cfa);
        assert_eq!(raw.mosaic.samples, s);
        assert_facade_parity("rw2_packed", &rw2, ContainerKind::Raw, 8, 6, &budget);
    }

    // Odd border crop (left=1, top=1, right=7, bottom=5) shifts RGGB -> BGGR & maps black levels.
    let s_crop = make_ramp(8, 6, 12, 0x55C0);
    let p_crop = pack_bayer_samples(8, 6, 12, &s_crop, RawPackFormat::Packed12Le);
    let rw2_crop = build_single_ifd_tiff(
        false,
        0x0055,
        None,
        vec![
            t_short(0x0002, 8, false),
            t_short(0x0003, 6, false),
            t_short(0x0004, 1, false), // top
            t_short(0x0005, 1, false), // left
            t_short(0x0006, 5, false), // bottom
            t_short(0x0007, 7, false), // right
            t_short(0x0009, 1, false), // RGGB
            t_short(0x000A, 12, false),
            t_short(0x001C, 100, false), // R
            t_short(0x001D, 110, false), // G
            t_short(0x001E, 120, false), // B
            t_short(0x0024, 500, false), // WB R
            t_short(0x0025, 250, false), // WB G
            t_short(0x0026, 400, false), // WB B
            t_long(279, p_crop.len() as u32, false),
        ],
        0x0118,
        &p_crop,
    );
    let rc = decode_camera_raw(&rw2_crop, &budget).unwrap();
    assert_eq!((rc.metadata.width, rc.metadata.height), (6, 4));
    assert_eq!(rc.metadata.cfa_pattern, CfaPattern::Bggr);
    assert_eq!(rc.metadata.black_level, Some([120.0, 110.0, 110.0, 100.0]));
    assert_eq!(rc.metadata.as_shot_neutral, Some([0.5, 1.0, 0.625]));
    for y in 0..4usize {
        for x in 0..6usize {
            assert_eq!(rc.mosaic.samples[y * 6 + x], s_crop[(y + 1) * 8 + (x + 1)]);
        }
    }

    // V4 (RawFormat 2, 3, 4): 14x2 with leading zero-run, u>11 small value, repeats, and deltas.
    let v4_samples: Vec<u16> = vec![
        // Row 0: even starts with 0 then 0x120, odd starts with 0x050
        0, 0x050, 0x120, 0x050, 0x125, 0x05A, 0x110, 0x040, 0x110, 0x045, 0x130, 0x060, 0x12F,
        0x061, // Row 1: all zeros except u=12 (7) and u=13 (9) testing u > 11
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 9,
    ];
    let v4_bytes = encode_rw2_v4_14px_groups(&v4_samples, 14, 2);
    for rf in [2u16, 3, 4] {
        let rw2 = build_single_ifd_tiff(
            false,
            0x0055,
            None,
            vec![
                t_short(0x0002, 14, false),
                t_short(0x0003, 2, false),
                t_short(0x000A, 12, false),
                t_short(0x002D, rf, false),
                t_long(279, v4_bytes.len() as u32, false),
            ],
            0x0118,
            &v4_bytes,
        );
        assert_eq!(
            decode_camera_raw(&rw2, &budget).unwrap().mosaic.samples,
            v4_samples
        );
    }

    // V5 (12-bit 10px/16B & 14-bit 9px/16B), without explicit StripByteCounts (uses fixed size).
    for (w, bits) in [(20u32, 12u8), (18, 14)] {
        let s = make_ramp(w, 4, bits, 0x5550 + u64::from(bits));
        let p = encode_rw2_v5(&s, w as usize, 4, bits);
        let rw2 = build_single_ifd_tiff(
            false,
            0x0055,
            None,
            vec![
                t_short(0x0002, w as u16, false),
                t_short(0x0003, 4, false),
                t_short(0x000A, u16::from(bits), false),
                t_short(0x002D, 5, false),
            ],
            0x0118,
            &p,
        );
        assert_eq!(decode_camera_raw(&rw2, &budget).unwrap().mosaic.samples, s);
        assert_facade_parity("rw2_v5", &rw2, ContainerKind::Raw, w, 4, &budget);
    }

    // V6 (14-bit 11px/16B, 3 groups of (sc: 2b, 3 x 10b), sc=3 absolute v<<4, -15 pedestal).
    let b0 = encode_rw2_v6_block(
        3015,
        4015,
        [
            (0, [0x200, 0x205, 0x1FE]), // even=3015, odd=4020, even=3013
            (1, [0x202, 0x200, 0x1FF]), // odd=4024, even=3013, odd=4022
            (2, [0x201, 0x200, 0x200]), // even=3017, odd=4022, even=3017
        ],
    );
    let b1 = encode_rw2_v6_block(
        10, // clamps to 0 after -15
        16380,
        [
            (2, [10, 0x200, 0x200]), // even: max(10-2048,0)+40=40 -> 25
            (3, [0x3FF, 0x100, 0]),  // odd: 1023*16=16368 -> 16353, even: 4096 -> 4081, odd: 0 -> 0
            (0, [0x200, 0x200, 0x200]),
        ],
    );
    let mut v6_bytes = Vec::new();
    v6_bytes.extend_from_slice(&b0);
    v6_bytes.extend_from_slice(&b1);
    let rw2_v6 = build_single_ifd_tiff(
        false,
        0x0055,
        None,
        vec![
            t_short(0x0002, 11, false),
            t_short(0x0003, 2, false),
            t_short(0x000A, 14, false),
            t_short(0x002D, 6, false),
            t_long(279, 32, false),
        ],
        0x0118,
        &v6_bytes,
    );
    let v6_out = decode_camera_raw(&rw2_v6, &budget).unwrap().mosaic.samples;
    assert_eq!(
        &v6_out[..11],
        &[
            3000, 4000, 3000, 4005, 2998, 4009, 2998, 4007, 3002, 4007, 3002
        ]
    );
    assert_eq!(v6_out[11], 0);
    assert_eq!(v6_out[13], 25);
    assert_eq!(&v6_out[16..19], &[16353, 4081, 0]);

    // V7 (14-bit 9px/16B LSB-first).
    let s7 = make_ramp(9, 4, 14, 0x5577);
    let p7 = encode_rw2_v7(&s7, 9, 4);
    let rw2_v7 = build_single_ifd_tiff(
        false,
        0x0055,
        None,
        vec![
            t_short(0x0002, 9, false),
            t_short(0x0003, 4, false),
            t_short(0x000A, 14, false),
            t_short(0x002D, 7, false),
            t_long(279, p7.len() as u32, false),
        ],
        0x0118,
        &p7,
    );
    assert_eq!(
        decode_camera_raw(&rw2_v7, &budget).unwrap().mosaic.samples,
        s7
    );

    // Adversarial RW2: V9 unsupported, V8 missing tables malformed, bad alignments, wrong bps, truncated.
    let v9 = build_single_ifd_tiff(
        false,
        0x0055,
        None,
        vec![
            t_short(0x0002, 16, false),
            t_short(0x0003, 4, false),
            t_short(0x000A, 14, false),
            t_short(0x002D, 9, false),
            t_long(279, 32, false),
        ],
        0x0118,
        &[0u8; 32],
    );
    assert!(matches!(
        decode_camera_raw(&v9, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let v8_missing = build_single_ifd_tiff(
        false,
        0x0055,
        None,
        vec![
            t_short(0x0002, 16, false),
            t_short(0x0003, 4, false),
            t_short(0x000A, 14, false),
            t_short(0x002D, 8, false),
            t_long(279, 32, false),
        ],
        0x0118,
        &[0u8; 32],
    );
    assert!(matches!(
        decode_camera_raw(&v8_missing, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    for (w, bits, rf, len) in [
        (11u16, 12u16, 5u16, 32usize), // V5 12b bad width
        (10, 14, 5, 32),               // V5 14b bad width
        (10, 16, 5, 32),               // V5 bad bps
        (13, 14, 6, 32),               // V6 bad width
        (11, 12, 6, 32),               // V6 bad bps
        (10, 14, 7, 32),               // V7 bad width
        (9, 12, 7, 32),                // V7 bad bps
        (14, 14, 4, 32),               // V4 bad bps
        (14, 12, 4, 12),               // V4 < 0x4000 section
        (11, 14, 6, 15),               // V6 truncated
        (9, 14, 7, 15),                // V7 truncated
    ] {
        let data = vec![0u8; len];
        let f = build_single_ifd_tiff(
            false,
            0x0055,
            None,
            vec![
                t_short(0x0002, w, false),
                t_short(0x0003, 1, false),
                t_short(0x000A, bits, false),
                t_short(0x002D, rf, false),
                t_long(279, len as u32, false),
            ],
            0x0118,
            &data,
        );
        assert!(
            decode_camera_raw(&f, &budget).is_err(),
            "({w},{bits},{rf},{len})"
        );
    }
    let bad_border = build_single_ifd_tiff(
        false,
        0x0055,
        None,
        vec![
            t_short(0x0002, 4, false),
            t_short(0x0003, 4, false),
            t_short(0x0004, 3, false),
            t_short(0x0005, 0, false),
            t_short(0x0006, 2, false),
            t_short(0x0007, 4, false),
            t_short(0x000A, 12, false),
            t_long(279, 32, false),
        ],
        0x0118,
        &[0u8; 32],
    );
    assert!(decode_camera_raw(&bad_border, &budget).is_err());
    let bad_off = build_single_ifd_raw_tags(
        false,
        0x0055,
        None,
        &[
            t_short(0x0002, 4, false),
            t_short(0x0003, 4, false),
            t_short(0x000A, 12, false),
            t_long(0x0118, 4, false),
        ],
        0,
    );
    assert!(decode_camera_raw(&bad_off, &budget).is_err());
}

// ---------------------------------------------------------------------------
// 6. Fujifilm RAF (Bayer & X-Trans 6x6, raw & embedded TIFF)
// ---------------------------------------------------------------------------

#[test]
fn raf_bayer_xtrans_crop_embedded_tiff_and_adversarial() {
    let budget = ResourceBudget::default();

    // Raw unpacked 16-bit LE, packed 14-bit LE, packed 12-bit LE (Bayer & X-Trans).
    let base_xp = XTransPattern::STANDARD.shifted(1, 2);
    for (pack, bits, xtrans) in [
        (RawPackFormat::Unpacked16Le { bit_depth: 16 }, 16u8, false),
        (RawPackFormat::Packed14Le, 14, true),
        (RawPackFormat::Packed12Le, 12, true),
    ] {
        let (w, h) = (12u32, 12u32);
        let s = make_ramp(w, h, bits, 0xFA00 + u64::from(bits));
        let cfa = pack_bayer_samples(w, h, bits, &s, pack);
        let mut wb_bytes = Vec::new();
        for v in [256u16, 512, 256, 384] {
            wb_bytes.extend_from_slice(&v.to_be_bytes());
        }
        let mut tlvs = vec![(0x0100, raf_hw(h as u16, w as u16)), (0x2FF0, wb_bytes)];
        if xtrans {
            tlvs.push((0x0131, raf_xtrans_tlv(base_xp)));
            // Odd crop (top=1, left=2, h=8, w=9) shifts X-Trans phase by (2, 1).
            tlvs.push((0x0110, raf_hw(1, 2)));
            tlvs.push((0x0111, raf_hw(8, 9)));
        }
        let raf = build_raf(RafSpec {
            model: "Synthetic RAF",
            compression: 0,
            jpeg: &[0xFF, 0xD8, 0xFF, 0xD9],
            tlvs: &tlvs,
            cfa: &cfa,
            pad_before_cfa: 0,
        });
        let raw = decode_camera_raw(&raf, &budget).unwrap();
        assert_eq!(raw.metadata.format, CameraRawFormat::Raf);
        assert_eq!(raw.metadata.bit_depth.bits(), bits);
        if xtrans {
            assert_eq!((raw.metadata.width, raw.metadata.height), (9, 8));
            assert_eq!(raw.metadata.cfa_pattern, CfaPattern::XTrans6x6);
            assert_eq!(raw.metadata.xtrans_pattern, Some(base_xp.shifted(2, 1)));
            for y in 0..8usize {
                for x in 0..9usize {
                    assert_eq!(raw.mosaic.samples[y * 9 + x], s[(y + 1) * 12 + (x + 2)]);
                }
            }
            assert_facade_parity("raf_xtrans", &raf, ContainerKind::Raw, 9, 8, &budget);
        } else {
            assert_eq!(raw.metadata.cfa_pattern, CfaPattern::Rggb);
            assert_eq!(raw.mosaic.samples, s);
            assert_facade_parity("raf_bayer", &raf, ContainerKind::Raw, 12, 12, &budget);
        }
    }

    // Embedded TIFF inside RAF (LJPEG-92 + X-Trans + embedded ColorMatrix1/AsShotNeutral).
    let (w, h) = (12u32, 6u32);
    let s = make_ramp(w, h, 14, 0xFA77);
    let lj = encode_ljpeg(&s, w, h, 14, 2);
    let emb_tiff = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 14, false),
            t_short(259, 7, false),
            t_short(262, 32803, false),
            t_rationals(50728, &[(1, 2), (1, 1), (3, 4)], false),
            t_srationals(
                50721,
                &[
                    (12, 10),
                    (-1, 10),
                    (-1, 10),
                    (-1, 10),
                    (12, 10),
                    (-1, 10),
                    (-1, 10),
                    (-1, 10),
                    (12, 10),
                ],
                false,
            ),
            t_long(279, lj.len() as u32, false),
        ],
        273,
        &lj,
    );
    let tlvs = vec![
        (0x0100, raf_hw(h as u16, w as u16)),
        (0x0131, raf_xtrans_tlv(XTransPattern::STANDARD)),
    ];
    let raf_emb = build_raf(RafSpec {
        model: "Synthetic RAF TIFF",
        compression: 0,
        jpeg: &[],
        tlvs: &tlvs,
        cfa: &emb_tiff,
        pad_before_cfa: 0,
    });
    let raw_emb = decode_camera_raw(&raf_emb, &budget).unwrap();
    assert_eq!(raw_emb.mosaic.samples, s);
    assert_eq!(raw_emb.metadata.as_shot_neutral, Some([0.5, 1.0, 0.75]));
    assert!(raw_emb.metadata.color_matrix_1.is_some());
    assert_facade_parity("raf_emb_tiff", &raf_emb, ContainerKind::Raw, w, h, &budget);

    // Combined TLV (2) + embedded TIFF (9) entries = 11 > max_ifd_entries=10 rejected.
    let tight_ifd = ResourceBudget {
        max_ifd_entries: 10,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_camera_raw(&raf_emb, &tight_ifd),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Unread JPEG preview larger than max_live_bytes does not block decoding a tiny RAF mosaic.
    let big_jpeg = vec![0xAAu8; 8192];
    let tiny_cfa = vec![0u8; 4 * 4 * 2];
    let raf_prev = build_raf(RafSpec {
        model: "Preview",
        compression: 0,
        jpeg: &big_jpeg,
        tlvs: &[(0x0100, raf_hw(4, 4))],
        cfa: &tiny_cfa,
        pad_before_cfa: 0,
    });
    let tight_live = ResourceBudget {
        max_live_bytes: 1024,
        max_total_bytes: 1024,
        ..ResourceBudget::default()
    };
    assert!(decode_camera_raw(&raf_prev, &tight_live).is_ok());

    // Adversarial RAF cases.
    assert!(decode_camera_raw(b"FUJIFILMCCD-RAW short", &budget).is_err());
    // RAFCompression=2 (lossless) rejects non-0x4953 payloads as MalformedContainer;
    // RAFCompression=3 (lossy) remains UnsupportedFeature.
    let r_lossless_bad = build_raf(RafSpec {
        model: "Comp",
        compression: 2,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(4, 4))],
        cfa: &tiny_cfa,
        pad_before_cfa: 0,
    });
    assert!(matches!(
        decode_camera_raw(&r_lossless_bad, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    let r_lossy = build_raf(RafSpec {
        model: "Comp",
        compression: 3,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(4, 4))],
        cfa: &tiny_cfa,
        pad_before_cfa: 0,
    });
    assert!(matches!(
        decode_camera_raw(&r_lossy, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    // Offset < 108, overflow/OOB, meta_len < 4, cfa_len == 0, mismatched cfa_len, bad 0x0131, OOB crop.
    let base_raf = build_raf(RafSpec {
        model: "Base",
        compression: 0,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(4, 4))],
        cfa: &tiny_cfa,
        pad_before_cfa: 0,
    });
    for (pos, val) in [
        (92usize, 64u32), // meta_off < 108
        (96, 2),          // meta_len < 4
        (100, 100),       // cfa_off < 108
        (100, u32::MAX),  // cfa_off OOB
        (104, 0),         // cfa_len == 0
        (104, u32::MAX),  // cfa_len overflow/bomb
        (104, 31),        // mismatched cfa_len
    ] {
        let mut m = base_raf.clone();
        m[pos..pos + 4].copy_from_slice(&val.to_be_bytes());
        assert!(
            decode_camera_raw(&m, &budget).is_err(),
            "pos={pos} val={val}"
        );
    }
    for bad_tlvs in [
        vec![(0x0100, raf_hw(4, 4)), (0x0131, vec![1u8; 35])],
        vec![(0x0100, raf_hw(4, 4)), (0x0131, vec![1u8; 36])], // missing R & B
        vec![
            (0x0100, raf_hw(4, 4)),
            (0x0110, raf_hw(0, 0)),
            (0x0111, raf_hw(0, 2)),
        ],
        vec![
            (0x0100, raf_hw(4, 4)),
            (0x0110, raf_hw(2, 2)),
            (0x0111, raf_hw(3, 2)),
        ],
    ] {
        let r = build_raf(RafSpec {
            model: "Bad",
            compression: 0,
            jpeg: &[],
            tlvs: &bad_tlvs,
            cfa: &tiny_cfa,
            pad_before_cfa: 0,
        });
        assert!(decode_camera_raw(&r, &budget).is_err());
    }
}

// ---------------------------------------------------------------------------
// 7. Calibration, extensions, >64 KiB source parity & headerless contract
// ---------------------------------------------------------------------------

#[test]
fn calibration_registry_override_extensions_and_over_64kib_parity() {
    let budget = ResourceBudget::default();

    for ext in [
        "cr2", "CR2", "cr3", "CR3", ".cr3", ".nef", "arw", "orf", "rw2", "raf",
    ] {
        assert_eq!(
            CodecFormat::from_extension(ext),
            Some(CodecFormat::Raw),
            "{ext}"
        );
    }
    let ctx = ImgContext::new(budget.clone()).unwrap();
    assert!(matches!(
        ctx.decode_bytes_as(b"1234", CodecFormat::Raw),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Custom CameraRegistry profile vs embedded ColorMatrix1/AsShotNeutral vs explicit develop_camera_raw.
    let (w, h) = (8u32, 8u32);
    let mut samples = Vec::with_capacity(64);
    for y in 0..h {
        for x in 0..w {
            let ch = bayer_channel_at(CfaPattern::Rggb, x, y)
                .unwrap()
                .rgb_index();
            let neutral = [0.5f32, 1.0, 0.75][ch];
            samples.push((200.0 + 0.4 * neutral * (16383.0 - 200.0)).round() as u16);
        }
    }
    let payload = pack_bayer_samples(
        w,
        h,
        14,
        &samples,
        RawPackFormat::Unpacked16Le { bit_depth: 14 },
    );
    let orf_no_cal = build_single_ifd_tiff(
        false,
        0x4F52,
        None,
        vec![
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 14, false),
            t_short(259, 1, false),
            t_ascii(271, "LibImgTest"),
            t_ascii(272, "CustomORF14"),
            t_long(279, payload.len() as u32, false),
        ],
        273,
        &payload,
    );
    let mut reg = CameraRegistry::with_builtin_defaults().unwrap();
    reg.register(
        CameraProfile::from_toml_str(
            r#"
id = "custom_orf_14"
make = "LibImgTest"
model = "CustomORF14"
cfa_pattern = "rggb"
bit_depth = 14
black_level = [200.0, 200.0, 200.0, 200.0]
white_level = [16383.0, 16383.0, 16383.0, 16383.0]
as_shot_neutral = [0.5, 1.0, 0.75]
color_matrix_1 = [[1.1, -0.05, -0.05], [-0.1, 1.2, -0.1], [-0.05, -0.1, 1.15]]
"#,
        )
        .unwrap(),
    )
    .unwrap();
    let img_reg = decode_camera_raw_with_registry(&orf_no_cal, &reg, &budget).unwrap();
    let c_off = (4 * 8 + 4) * 16;
    let read_rgb = |d: &[u8]| {
        [
            f32::from_ne_bytes(d[c_off..c_off + 4].try_into().unwrap()),
            f32::from_ne_bytes(d[c_off + 4..c_off + 8].try_into().unwrap()),
            f32::from_ne_bytes(d[c_off + 8..c_off + 12].try_into().unwrap()),
        ]
    };
    let rgb = read_rgb(&img_reg.data);
    assert!(
        (rgb[0] - rgb[1]).abs() < 2e-3 && (rgb[1] - rgb[2]).abs() < 2e-3,
        "{rgb:?}"
    );

    let mut rcd_params =
        DevelopParams::from_camera_profile(reg.get("custom_orf_14").unwrap()).unwrap();
    rcd_params.algorithm = DemosaicAlgorithm::Rcd;
    let img_rcd = develop_camera_raw(&orf_no_cal, &rcd_params, &budget).unwrap();
    let rgb_rcd = read_rgb(&img_rcd.data);
    assert!((rgb_rcd[0] - rgb[0]).abs() < 2e-3 && (rgb_rcd[1] - rgb[1]).abs() < 2e-3);

    // > 64 KiB NEF with RGB preview IFD0 in header and RAW SubIFD past PREFLIGHT_HEADER_WINDOW.
    // Both seekable non-slice and non-seekable StreamSource must route to RAW (not preview TIFF!).
    let raw_s = make_ramp(8, 8, 14, 0x6401);
    let raw_p = pack_bayer_samples(8, 8, 14, &raw_s, RawPackFormat::Packed14Le);
    let mut big_nef = new_tiff_header(false, 42);
    let prev_px = [42u8; 2 * 2 * 3];
    let prev_off = big_nef.len() as u32;
    big_nef.extend_from_slice(&prev_px);
    let sub_ifd_off = (PREFLIGHT_HEADER_WINDOW + 256) as u32;
    let (ifd0_off, _) = append_ifd(
        &mut big_nef,
        &[
            t_long(256, 2, false),
            t_long(257, 2, false),
            t_shorts(258, &[8, 8, 8], false),
            t_short(259, 1, false),
            t_short(262, 2, false),
            t_ascii(271, "NIKON CORPORATION"),
            t_long(273, prev_off, false),
            t_short(277, 3, false),
            t_long(279, prev_px.len() as u32, false),
            t_long(330, sub_ifd_off, false),
        ],
        false,
        0,
    );
    set_u32(&mut big_nef, 4, ifd0_off, false);
    assert!(big_nef.len() < sub_ifd_off as usize);
    big_nef.resize(sub_ifd_off as usize, 0);
    let raw_strip_off = sub_ifd_off + 256;
    append_ifd(
        &mut big_nef,
        &[
            t_long(256, 8, false),
            t_long(257, 8, false),
            t_short(258, 14, false),
            t_short(259, 34713, false),
            t_short(262, 32803, false),
            t_short(0x0093, 9, false),
            t_long(273, raw_strip_off, false),
            t_long(279, raw_p.len() as u32, false),
        ],
        false,
        0,
    );
    big_nef.resize(raw_strip_off as usize, 0);
    big_nef.extend_from_slice(&raw_p);
    assert!(may_be_camera_raw_prefix(
        &big_nef[..PREFLIGHT_HEADER_WINDOW]
    ));
    assert_facade_parity("big_nef_64k", &big_nef, ContainerKind::Tiff, 8, 8, &budget);

    // > 64 KiB RAF with CFA payload past PREFLIGHT_HEADER_WINDOW + zero-pixel preflight check.
    let big_raf = build_raf(RafSpec {
        model: "Big RAF",
        compression: 0,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(8, 8))],
        cfa: &raw_p,
        pad_before_cfa: PREFLIGHT_HEADER_WINDOW + 512,
    });
    let metered = MeteredSource::new(SeekableChunkSource {
        data: &big_raf,
        max_chunk: 4096,
    });
    let meta = preflight_camera_raw_source(&metered, &budget).unwrap();
    assert_eq!((meta.width, meta.height), (8, 8));
    assert!(
        metered.meter().snapshot().bytes_read < 512,
        "preflight must not read padding or full payload: {}",
        metered.meter().snapshot().bytes_read
    );
    let prefix_rep =
        check_container_prefix_preflight(&big_raf[..PREFLIGHT_HEADER_WINDOW], false, &budget)
            .unwrap();
    assert_eq!(prefix_rep.container, ContainerKind::Raw);
    assert_eq!((prefix_rep.width, prefix_rep.height), (Some(8), Some(8)));
    assert_facade_parity("big_raf_64k", &big_raf, ContainerKind::Raw, 8, 8, &budget);
}

// ---------------------------------------------------------------------------
// 8. Cross-format B1–B10 bombs, IFD cycles, truncation & bit-flip sweep
// ---------------------------------------------------------------------------

#[test]
fn all_six_formats_b1_to_b10_bombs_cycles_truncation_and_bitflips() {
    let strict = ResourceBudget {
        max_width: 64,
        max_height: 64,
        max_pixels: 2048,
        max_live_bytes: 128 * 1024,
        max_total_bytes: 128 * 1024,
        max_metadata_bytes: 4096,
        max_ifd_entries: 64,
        max_bytes_read: 64 * 1024,
        ..ResourceBudget::strict()
    };

    // Dimension bombs, u32::MAX StripOffsets, and cyclic next_ifd across TIFF-family RAWs.
    for (lbl, ver, cr2, w_tag, h_tag, off_tag, extra) in [
        (
            "cr2",
            42u16,
            Some((2, 0)),
            256u16,
            257u16,
            273u16,
            vec![t_short(259, 1, false)],
        ),
        (
            "nef",
            42,
            None,
            256,
            257,
            273,
            vec![t_short(259, 34713, false)],
        ),
        (
            "arw",
            42,
            None,
            256,
            257,
            273,
            vec![t_short(259, 32767, false)],
        ),
        (
            "orf",
            0x4F52,
            None,
            256,
            257,
            273,
            vec![t_short(259, 1, false)],
        ),
        (
            "rw2",
            0x0055,
            None,
            0x0002,
            0x0003,
            0x0118,
            vec![t_short(0x002D, 1, false)],
        ),
    ] {
        let mut dim_tags = vec![
            t_long(w_tag, 100_000, false),
            t_long(h_tag, 100_000, false),
            t_long(off_tag, 16, false),
            t_long(279, 16, false),
        ];
        dim_tags.extend(extra.clone());
        let dim_bomb = build_single_ifd_raw_tags(false, ver, cr2, &dim_tags, 0);
        assert!(
            matches!(
                preflight_camera_raw_source(&SliceSource::new(&dim_bomb), &strict),
                Err(ImgError::BudgetExceeded { .. })
            ),
            "{lbl}: dim bomb"
        );

        let mut oob_tags = vec![
            t_long(w_tag, 32, false),
            t_long(h_tag, 2, false),
            t_long(off_tag, u32::MAX, false),
            t_long(279, u32::MAX, false),
        ];
        oob_tags.extend(extra.clone());
        let oob = build_single_ifd_raw_tags(false, ver, cr2, &oob_tags, 0);
        assert!(
            decode_camera_raw(&oob, &strict).is_err(),
            "{lbl}: oob overflow"
        );

        let hdr_off = if cr2.is_some() { 16u32 } else { 8u32 };
        let mut cyc_tags = vec![t_long(w_tag, 4, false), t_long(h_tag, 4, false)];
        cyc_tags.extend(extra);
        let cyc = build_single_ifd_raw_tags(false, ver, cr2, &cyc_tags, hdr_off);
        assert!(
            decode_camera_raw(&cyc, &strict).is_err(),
            "{lbl}: next_ifd cycle"
        );
    }

    // RAF dimension bomb, metadata bomb, and max_bytes_read enforcement.
    let raf_dim = build_raf(RafSpec {
        model: "Bomb",
        compression: 0,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(1000, 1000))],
        cfa: &[0u8; 32],
        pad_before_cfa: 0,
    });
    assert!(matches!(
        preflight_camera_raw_source(&SliceSource::new(&raf_dim), &strict),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let raf_meta = build_raf(RafSpec {
        model: "Meta",
        compression: 0,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(4, 4)), (0x9999, vec![0u8; 5000])],
        cfa: &[0u8; 32],
        pad_before_cfa: 0,
    });
    assert!(matches!(
        preflight_camera_raw_source(&SliceSource::new(&raf_meta), &strict),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let tiny_read = ResourceBudget {
        max_bytes_read: 32,
        ..strict.clone()
    };
    assert!(matches!(
        decode_camera_raw(&raf_dim, &tiny_read),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Deterministic truncation + bit-flip sweep across valid instances of all 6 formats.
    let s8 = make_ramp(8, 4, 14, 0xB1);
    let lj8 = encode_ljpeg(&s8, 8, 4, 14, 2);
    let orf_s: Vec<u16> = (0..64u16).map(|i| 100 + (i % 4)).collect();
    let orf_c = encode_orf_compressed(&orf_s, 16, 4);
    let v5_s = make_ramp(10, 2, 12, 0xB5);
    let v5_b = encode_rw2_v5(&v5_s, 10, 2, 12);
    let raf_s = make_ramp(6, 6, 14, 0xB6);
    let raf_p = pack_bayer_samples(6, 6, 14, &raf_s, RawPackFormat::Packed14Le);
    let corpus = [
        build_single_ifd_tiff(
            false,
            42,
            Some((2, 0)),
            vec![
                t_short(259, 6, false),
                t_shorts(0xC640, &[1, 4, 4], false),
                t_long(279, lj8.len() as u32, false),
            ],
            273,
            &lj8,
        ),
        build_single_ifd_tiff(
            false,
            42,
            None,
            vec![
                t_long(256, 8, false),
                t_long(257, 4, false),
                t_short(258, 14, false),
                t_short(259, 34713, false),
                t_long(279, lj8.len() as u32, false),
            ],
            273,
            &lj8,
        ),
        build_single_ifd_tiff(
            false,
            42,
            None,
            vec![
                t_long(256, 32, false),
                t_long(257, 2, false),
                t_short(258, 8, false),
                t_short(259, 32767, false),
                t_long(279, 64, false),
            ],
            273,
            &[0u8; 64],
        ),
        build_single_ifd_tiff(
            false,
            0x4F52,
            None,
            vec![
                t_long(256, 16, false),
                t_long(257, 4, false),
                t_short(258, 12, false),
                t_short(259, 1, false),
                t_long(279, orf_c.len() as u32, false),
            ],
            273,
            &orf_c,
        ),
        build_single_ifd_tiff(
            false,
            0x0055,
            None,
            vec![
                t_short(0x0002, 10, false),
                t_short(0x0003, 2, false),
                t_short(0x000A, 12, false),
                t_short(0x002D, 5, false),
                t_long(279, v5_b.len() as u32, false),
            ],
            0x0118,
            &v5_b,
        ),
        build_raf(RafSpec {
            model: "Fuzz",
            compression: 0,
            jpeg: &[],
            tlvs: &[
                (0x0100, raf_hw(6, 6)),
                (0x0131, raf_xtrans_tlv(XTransPattern::STANDARD)),
            ],
            cfa: &raf_p,
            pad_before_cfa: 0,
        }),
    ];

    let mut rng = SplitMix64::new(0x6907_F00D);
    for seed in &corpus {
        assert!(decode_camera_raw(seed, &strict).is_ok());
        // Sample prefix truncations (every 3rd for small seeds, ~128 steps for 0x4000-padded RW2).
        let step = (seed.len() / 128).max(3);
        for len in (0..seed.len()).filter(|&i| i < 16 || i % step == 0 || i + 1 == seed.len()) {
            let sub = &seed[..len];
            let _ = looks_like_camera_raw(sub);
            let _ = preflight_camera_raw_prefix(sub, false, &strict);
            if let Ok(r) = decode_camera_raw_source(&SliceSource::new(sub), &strict) {
                assert!(r.metadata.width <= strict.max_width);
                assert!(r.metadata.height <= strict.max_height);
                assert!((r.mosaic.samples.len() as u64) * 2 <= strict.max_live_bytes);
            }
        }
        // 64 deterministic multi-byte mutations per format.
        for _ in 0..64 {
            let mut m = seed.clone();
            for _ in 0..3 {
                let idx = (rng.next_u64() as usize) % m.len();
                m[idx] ^= (rng.next_u64() as u8) | 1;
            }
            let _ = check_container_preflight(&m, &strict);
            let _ = check_container_prefix_preflight(&m, false, &strict);
            if let Ok(img) = facade_decode_camera_raw(&m, &strict) {
                assert!(img.spec.width <= strict.max_width);
                assert!(img.spec.height <= strict.max_height);
                assert!((img.data.len() as u64) <= strict.max_live_bytes);
            }
        }
    }

    // Verify all committed M6 RAW fuzz seeds: 12 valid seeds decode cleanly, 6 adversarial fail closed.
    let seed_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fuzz/corpus/fuzz_dng_parse");
    for name in [
        "raw_cr2_ljpeg_sliced.bin",
        "raw_nef_packed12_be.bin",
        "raw_nef_ljpeg_curve.bin",
        "raw_arw2_tonecurve.bin",
        "raw_orf_iiro_packed12.bin",
        "raw_orf_compressed12.bin",
        "raw_rw2_v4.bin",
        "raw_rw2_v5_12.bin",
        "raw_rw2_v6_14.bin",
        "raw_rw2_v7_14.bin",
        "raw_raf_bayer16.bin",
        "raw_raf_xtrans16.bin",
    ] {
        let bytes = std::fs::read(seed_dir.join(name)).unwrap();
        let (fmt, _img) = decode_auto(&bytes, &strict)
            .unwrap_or_else(|e| panic!("valid seed {name} failed to decode: {e}"));
        assert_eq!(fmt, CodecFormat::Raw, "{name}");
    }
    for name in [
        "raw_cr2_bad_slice.bin",
        "raw_nef_ticoraw_he.bin",
        "raw_arw2_bad_minmax.bin",
        "raw_orf_ratio_bomb.bin",
        "raw_rw2_v8_unsup.bin",
        "raw_raf_comp_unsup.bin",
    ] {
        let bytes = std::fs::read(seed_dir.join(name)).unwrap();
        assert!(
            decode_camera_raw(&bytes, &ResourceBudget::strict()).is_err(),
            "adversarial seed {name} must fail closed"
        );
    }
}

// ---------------------------------------------------------------------------
// 9. R2 regressions: overlap/table bounds, >64 KiB next_ifd, pre-alloc reads
// ---------------------------------------------------------------------------

struct TrackingSource<'a> {
    data: &'a [u8],
    reported_len: Option<u64>,
    seekable: bool,
    max_req_len: AtomicUsize,
    max_offset: AtomicU64,
    total_read: AtomicU64,
}

impl<'a> TrackingSource<'a> {
    fn new(data: &'a [u8], reported_len: Option<u64>, seekable: bool) -> Self {
        Self {
            data,
            reported_len,
            seekable,
            max_req_len: AtomicUsize::new(0),
            max_offset: AtomicU64::new(0),
            total_read: AtomicU64::new(0),
        }
    }
}

impl ByteSource for TrackingSource<'_> {
    fn len(&self) -> Option<u64> {
        self.reported_len
    }

    fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        self.max_req_len.fetch_max(dst.len(), Ordering::Relaxed);
        self.max_offset.fetch_max(offset, Ordering::Relaxed);
        let Ok(off) = usize::try_from(offset) else {
            return Ok(0);
        };
        if off >= self.data.len() {
            return Ok(0);
        }
        let avail = &self.data[off..];
        let n = avail.len().min(dst.len());
        dst[..n].copy_from_slice(&avail[..n]);
        self.total_read.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

fn push_raw_le_entry(buf: &mut Vec<u8>, tag: u16, ftype: u16, count: u32, val_or_off: u32) {
    buf.extend_from_slice(&tag.to_le_bytes());
    buf.extend_from_slice(&ftype.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&val_or_off.to_le_bytes());
}

fn build_le_ifd_raw_entries(entries: &[(u16, u16, u32, u32)], next_ifd: u32) -> Vec<u8> {
    let mut buf = Vec::with_capacity(2 + entries.len() * 12 + 4);
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for &(tag, ftype, count, val) in entries {
        push_raw_le_entry(&mut buf, tag, ftype, count, val);
    }
    buf.extend_from_slice(&next_ifd.to_le_bytes());
    buf
}

#[test]
fn r2_overlapping_strips_tiles_and_chunk_table_budget() {
    let budget = ResourceBudget::default();

    // P1-1a: 1024x256 uncompressed NEF with 256 strips all aliasing a single 2 KiB strip.
    let mut aliased_nef = new_tiff_header(false, 42);
    let strip_off = aliased_nef.len() as u32;
    aliased_nef.extend_from_slice(&[0u8; 2048]);
    let (ifd_off, _) = append_ifd(
        &mut aliased_nef,
        &[
            t_short(0x0093, 1, false),
            t_long(256, 1024, false),
            t_long(257, 256, false),
            t_short(258, 16, false),
            t_short(259, 1, false),
            t_short(262, 32803, false),
            t_longs(273, &[strip_off; 256], false),
            t_long(278, 1, false),
            t_longs(279, &[2048u32; 256], false),
        ],
        false,
        0,
    );
    set_u32(&mut aliased_nef, 4, ifd_off, false);
    assert!(matches!(
        preflight_camera_raw_source(&SliceSource::new(&aliased_nef), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        decode_camera_raw(&aliased_nef, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        decode_auto(&aliased_nef, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Partial strip overlap on ORF: [8, 24) and [16, 32) (8x2 u16, 16 B/row).
    let mut overlap_orf = new_tiff_header(false, 0x4F52);
    let o0 = overlap_orf.len() as u32;
    overlap_orf.extend_from_slice(&[0u8; 24]);
    let (ifd_off, _) = append_ifd(
        &mut overlap_orf,
        &[
            t_long(256, 8, false),
            t_long(257, 2, false),
            t_short(258, 12, false),
            t_short(259, 1, false),
            t_short(262, 32803, false),
            t_longs(273, &[o0, o0 + 8], false),
            t_long(278, 1, false),
            t_longs(279, &[16, 16], false),
        ],
        false,
        0,
    );
    set_u32(&mut overlap_orf, 4, ifd_off, false);
    assert!(matches!(
        decode_camera_raw(&overlap_orf, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Duplicate LJPEG strips on CR2 (4x4, RowsPerStrip=2, both pointing at same strip).
    let strip_lj = encode_ljpeg(&[100u16; 8], 4, 2, 14, 1);
    let mut overlap_cr2 = new_tiff_header(false, 42);
    overlap_cr2.extend_from_slice(&[b'C', b'R', 2, 0, 0, 0, 0, 0]);
    let lj_off = overlap_cr2.len() as u32;
    overlap_cr2.extend_from_slice(&strip_lj);
    if !overlap_cr2.len().is_multiple_of(2) {
        overlap_cr2.push(0);
    }
    let (ifd_off, _) = append_ifd(
        &mut overlap_cr2,
        &[
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 6, false),
            t_short(262, 32803, false),
            t_longs(273, &[lj_off, lj_off], false),
            t_long(278, 2, false),
            t_longs(279, &[strip_lj.len() as u32, strip_lj.len() as u32], false),
        ],
        false,
        0,
    );
    set_u32(&mut overlap_cr2, 4, ifd_off, false);
    assert!(matches!(
        decode_camera_raw(&overlap_cr2, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Overlapping ARW LjpegTiles (8x8, 4x4 tiles, 2x2 grid where tile 3 aliases tile 0).
    let tile_lj = encode_ljpeg(&[200u16; 16], 4, 4, 14, 1);
    let tlen = tile_lj.len() as u32;
    let mut overlap_arw = new_tiff_header(false, 42);
    let t0 = overlap_arw.len() as u32;
    overlap_arw.extend_from_slice(&tile_lj);
    let t1 = overlap_arw.len() as u32;
    overlap_arw.extend_from_slice(&tile_lj);
    let t2 = overlap_arw.len() as u32;
    overlap_arw.extend_from_slice(&tile_lj);
    if !overlap_arw.len().is_multiple_of(2) {
        overlap_arw.push(0);
    }
    let (ifd_off, _) = append_ifd(
        &mut overlap_arw,
        &[
            t_long(256, 8, false),
            t_long(257, 8, false),
            t_short(258, 14, false),
            t_short(259, 7, false),
            t_short(262, 32803, false),
            t_long(322, 4, false),
            t_long(323, 4, false),
            t_longs(324, &[t0, t1, t2, t0], false),
            t_longs(325, &[tlen, tlen, tlen, tlen], false),
            t_short(0x7000, 0, false),
        ],
        false,
        0,
    );
    set_u32(&mut overlap_arw, 4, ifd_off, false);
    assert!(matches!(
        preflight_camera_raw_source(&SliceSource::new(&overlap_arw), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        decode_camera_raw(&overlap_arw, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // P1-1b: 1024x1024 ARW with 1x1 tiles (1,048,576 tiles -> 56 MiB chunk-table peak)
    // rejected under max_live_bytes = 16 MiB BEFORE reading TileOffsets/TileByteCounts.
    let tile_count = 1024u32 * 1024;
    let mut tile_bomb = new_tiff_header(false, 42);
    set_u32(&mut tile_bomb, 4, 8, false);
    tile_bomb.extend_from_slice(&build_le_ifd_raw_entries(
        &[
            (256, 4, 1, 1024),
            (257, 4, 1, 1024),
            (258, 3, 1, 14),
            (259, 3, 1, 7),
            (262, 3, 1, 32803),
            (322, 4, 1, 1),
            (323, 4, 1, 1),
            (324, 4, tile_count, 4096),
            (325, 4, tile_count, 4096 + tile_count * 4),
            (0x7000, 3, 1, 0),
        ],
        0,
    ));
    let tight_16m = ResourceBudget {
        max_live_bytes: 16 * 1024 * 1024,
        ..ResourceBudget::default()
    };
    let tracked = TrackingSource::new(&tile_bomb, None, true);
    assert!(matches!(
        preflight_camera_raw_source(&tracked, &tight_16m),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(
        tracked.max_offset.load(Ordering::Relaxed) < 4096,
        "tile table must be rejected before reading TileOffsets"
    );

    // Same for a compact 64x64 1x1 tiled ARW (raw=8 KiB, tag=32 KiB, table peak=224 KiB > 128 KiB).
    let mut small_tile_bomb = new_tiff_header(false, 42);
    set_u32(&mut small_tile_bomb, 4, 8, false);
    small_tile_bomb.extend_from_slice(&build_le_ifd_raw_entries(
        &[
            (256, 4, 1, 64),
            (257, 4, 1, 64),
            (258, 3, 1, 14),
            (259, 3, 1, 7),
            (262, 3, 1, 32803),
            (322, 4, 1, 1),
            (323, 4, 1, 1),
            (324, 4, 4096, 4096),
            (325, 4, 4096, 4096 + 4096 * 4),
            (0x7000, 3, 1, 0),
        ],
        0,
    ));
    let tight_128k = ResourceBudget {
        max_live_bytes: 128 * 1024,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        preflight_camera_raw_prefix(&small_tile_bomb, false, &tight_128k),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    // Tight strip-table rejection: 1x4096 NEF, RowsPerStrip=1 (raw=8 KiB, peak=224 KiB > 128 KiB).
    let mut strip_bomb = new_tiff_header(false, 42);
    set_u32(&mut strip_bomb, 4, 8, false);
    strip_bomb.extend_from_slice(&build_le_ifd_raw_entries(
        &[
            (0x0093, 3, 1, 1),
            (256, 4, 1, 1),
            (257, 4, 1, 4096),
            (258, 3, 1, 16),
            (259, 3, 1, 1),
            (262, 3, 1, 32803),
            (273, 4, 4096, 4096),
            (278, 4, 1, 1),
            (279, 4, 4096, 4096 + 4096 * 4),
        ],
        0,
    ));
    assert!(matches!(
        preflight_camera_raw_prefix(&strip_bomb, false, &tight_128k),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
}

#[test]
fn r2_over_64kib_next_ifd_and_trailing_first_ifd_parity() {
    let budget = ResourceBudget::default();
    let prev_px = [77u8; 4 * 4 * 3];
    let bps_rgb = [8u8, 0, 8, 0, 8, 0];

    let build_chained = |ifd0_off: u32,
                         make_at: Option<(u32, &[u8])>,
                         ifd1_off: u32,
                         mut raw_tags: Vec<Tag>,
                         raw_payload: &[u8]|
     -> Vec<u8> {
        let mut buf = new_tiff_header(false, 42);
        set_u32(&mut buf, 4, ifd0_off, false);
        let prev_off = 512u32;
        let bps_off = 600u32;
        let mut entries = vec![
            (256, 4, 1, 4),
            (257, 4, 1, 4),
            (258, 3, 3, bps_off),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
        ];
        if let Some((m_off, m_bytes)) = make_at {
            entries.push((271, 2, m_bytes.len() as u32, m_off));
        }
        entries.extend_from_slice(&[
            (273, 4, 1, prev_off),
            (277, 3, 1, 3),
            (278, 4, 1, 4),
            (279, 4, 1, prev_px.len() as u32),
        ]);
        let ifd0_bytes = build_le_ifd_raw_entries(&entries, ifd1_off);
        buf.resize(ifd1_off as usize, 0);
        buf[prev_off as usize..prev_off as usize + prev_px.len()].copy_from_slice(&prev_px);
        buf[bps_off as usize..bps_off as usize + bps_rgb.len()].copy_from_slice(&bps_rgb);
        buf[ifd0_off as usize..ifd0_off as usize + ifd0_bytes.len()].copy_from_slice(&ifd0_bytes);
        if let Some((m_off, m_bytes)) = make_at {
            buf[m_off as usize..m_off as usize + m_bytes.len()].copy_from_slice(m_bytes);
        }
        let strip_off = ifd1_off + 256;
        raw_tags.push(t_long(273, strip_off, false));
        raw_tags.push(t_long(279, raw_payload.len() as u32, false));
        append_ifd(&mut buf, &raw_tags, false, 0);
        assert!(buf.len() <= strip_off as usize);
        buf.resize(strip_off as usize, 0);
        buf.extend_from_slice(raw_payload);
        buf
    };

    let nef_s = make_ramp(8, 8, 14, 0x7201);
    let nef_p = pack_bayer_samples(8, 8, 14, &nef_s, RawPackFormat::Packed14Le);
    let nef_tags = || {
        vec![
            t_short(0x0093, 9, false),
            t_long(256, 8, false),
            t_long(257, 8, false),
            t_short(258, 14, false),
            t_short(259, 34713, false),
            t_short(262, 32803, false),
        ]
    };

    // 1. IFD0 at 8, no Make, next_ifd = 66_500 -> NEF IFD1.
    let nef_no_make = build_chained(8, None, 66_500, nef_tags(), &nef_p);
    assert!(may_be_camera_raw_prefix(
        &nef_no_make[..PREFLIGHT_HEADER_WINDOW]
    ));
    assert_facade_parity(
        "next_ifd_nef_no_make",
        &nef_no_make,
        ContainerKind::Tiff,
        8,
        8,
        &budget,
    );

    // 2. IFD0 at 8, out-of-line Make at 66_000, next_ifd = 66_500 -> NEF IFD1.
    let nef_ool_make = build_chained(
        8,
        Some((66_000, b"NIKON CORPORATION\0")),
        66_500,
        nef_tags(),
        &nef_p,
    );
    assert!(may_be_camera_raw_prefix(
        &nef_ool_make[..PREFLIGHT_HEADER_WINDOW]
    ));
    assert_facade_parity(
        "next_ifd_nef_ool_make",
        &nef_ool_make,
        ContainerKind::Tiff,
        8,
        8,
        &budget,
    );

    // 3. Trailing first_ifd = 66_000 (with Make = "NIKON"), next_ifd = 66_500 -> NEF IFD1.
    let nef_trailing_ifd0 = build_chained(
        66_000,
        Some((66_300, b"NIKON\0")),
        66_500,
        nef_tags(),
        &nef_p,
    );
    assert!(may_be_camera_raw_prefix(
        &nef_trailing_ifd0[..PREFLIGHT_HEADER_WINDOW]
    ));
    assert_facade_parity(
        "trailing_ifd0_next_ifd_nef",
        &nef_trailing_ifd0,
        ContainerKind::Tiff,
        8,
        8,
        &budget,
    );

    // 4. IFD0 at 8, no Make, next_ifd = 66_500 -> ARW2 (32767) IFD1.
    let (blk, _) = encode_arw2_block([500u16; 16]);
    let mut arw_p = Vec::with_capacity(64);
    for _ in 0..4 {
        arw_p.extend_from_slice(&blk);
    }
    let arw_no_make = build_chained(
        8,
        None,
        66_500,
        vec![
            t_long(256, 32, false),
            t_long(257, 2, false),
            t_short(258, 12, false),
            t_short(259, 32767, false),
            t_short(262, 32803, false),
        ],
        &arw_p,
    );
    assert_facade_parity(
        "next_ifd_arw_no_make",
        &arw_no_make,
        ContainerKind::Tiff,
        32,
        2,
        &budget,
    );

    // 5. IFD0 at 8, no Make, next_ifd = 66_500 -> CR2 (0xC640, no CR\x02\x00) IFD1.
    let cr2_s = make_ramp(8, 4, 14, 0x7202);
    let cr2_lj = encode_ljpeg(&cr2_s, 8, 4, 14, 1);
    let cr2_no_make = build_chained(
        8,
        None,
        66_500,
        vec![
            t_long(256, 8, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 6, false),
            t_short(262, 32803, false),
            t_shorts(0xC640, &[0, 0, 8], false),
        ],
        &cr2_lj,
    );
    assert_facade_parity(
        "next_ifd_cr2_no_make",
        &cr2_no_make,
        ContainerKind::Tiff,
        8,
        4,
        &budget,
    );

    // 6. Single-page plain RGB8 TIFF with out-of-line Make past 64 KiB stays streamable.
    let mut plain_ool_make = new_tiff_header(false, 42);
    set_u32(&mut plain_ool_make, 4, 8, false);
    plain_ool_make.extend_from_slice(&build_le_ifd_raw_entries(
        &[
            (256, 4, 1, 4),
            (257, 4, 1, 4),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (271, 2, 18, 66_000),
            (273, 4, 1, 512),
            (279, 4, 1, 48),
        ],
        0,
    ));
    plain_ool_make.resize(PREFLIGHT_HEADER_WINDOW, 0);
    assert!(!may_be_camera_raw_prefix(&plain_ool_make));
}

fn build_huge_meta_raf_prefix(meta_len: u32) -> Vec<u8> {
    let mut hdr = vec![0u8; 108];
    hdr[..16].copy_from_slice(b"FUJIFILMCCD-RAW ");
    hdr[92..96].copy_from_slice(&108u32.to_be_bytes());
    hdr[96..100].copy_from_slice(&meta_len.to_be_bytes());
    hdr[100..104].copy_from_slice(&(108u32 + meta_len).to_be_bytes());
    hdr[104..108].copy_from_slice(&32u32.to_be_bytes());
    hdr
}

fn build_huge_strip_nef_header(width: u32, height: u32, strip_off: u32, strip_len: u32) -> Vec<u8> {
    let mut buf = new_tiff_header(false, 42);
    set_u32(&mut buf, 4, 8, false);
    buf.extend_from_slice(&build_le_ifd_raw_entries(
        &[
            (0x0093, 3, 1, 1),
            (256, 4, 1, width),
            (257, 4, 1, height),
            (258, 3, 1, 16),
            (259, 3, 1, 1),
            (262, 3, 1, 32803),
            (273, 4, 1, strip_off),
            (279, 4, 1, strip_len),
        ],
        0,
    ));
    buf
}

#[test]
fn r2_prealloc_bytes_read_and_no_eager_prefix_alloc() {
    let strip_off = 4096u32;
    let strip_100m = 8192u32 * 6400 * 2;
    let nef_100m = build_huge_strip_nef_header(8192, 6400, strip_off, strip_100m);
    let strip_128m = 8192u32 * 8192 * 2;
    let nef_128m = build_huge_strip_nef_header(8192, 8192, strip_off, strip_128m);
    let tiny_read = ResourceBudget {
        max_bytes_read: 64 * 1024,
        ..ResourceBudget::default()
    };
    let default_budget = ResourceBudget::default();

    // On Linux, measure VmPeak in a fresh child BEFORE any preflight/decode call so
    // even lazy-zeroed mmap allocations (vec![0u8; N] / Vec::with_capacity) are caught.
    #[cfg(target_os = "linux")]
    const ENV_KEY: &str = "LIBIMG_M6_RAW_VMPEAK_CHILD";
    #[cfg(target_os = "linux")]
    if std::env::var_os(ENV_KEY).is_some() {
        let read_vmpeak_kib = || -> u64 {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            status
                .lines()
                .find_map(|line| {
                    let rest = line.strip_prefix("VmPeak:")?;
                    rest.split_whitespace().next()?.parse::<u64>().ok()
                })
                .unwrap()
        };
        let big_meta_budget = ResourceBudget {
            max_metadata_bytes: 128 * 1024 * 1024,
            ..ResourceBudget::default()
        };
        let raf_64m = build_huge_meta_raf_prefix(64 * 1024 * 1024);
        let before = read_vmpeak_kib();
        let _ = preflight_camera_raw_prefix(&raf_64m, false, &big_meta_budget).unwrap();
        let _ = decode_camera_raw_source(
            &TrackingSource::new(&nef_100m, Some(u64::from(strip_off + strip_100m)), true),
            &tiny_read,
        );
        let _ =
            decode_camera_raw_source(&TrackingSource::new(&nef_128m, None, true), &default_budget);
        let after = read_vmpeak_kib();
        let delta_kib = after.saturating_sub(before);
        assert!(
            delta_kib < 16 * 1024,
            "unexpected eager virtual allocation: VmPeak delta={delta_kib} KiB ({before} -> {after})"
        );
        println!("VMPEAK_OK delta_kib={delta_kib} before={before} after={after}");
        return;
    }

    // P1-3a: 100 MiB uncompressed NEF (8192x6400 u16) under max_bytes_read = 64 KiB:
    // header-only preflight succeeds, decode fails before touching the strip payload.
    for reported_len in [Some(u64::from(strip_off + strip_100m)), None] {
        let pre_src = TrackingSource::new(&nef_100m, reported_len, true);
        let meta = preflight_camera_raw_source(&pre_src, &tiny_read).unwrap();
        assert_eq!((meta.width, meta.height), (8192, 6400));
        assert!(pre_src.max_offset.load(Ordering::Relaxed) < u64::from(strip_off));

        let dec_src = TrackingSource::new(&nef_100m, reported_len, true);
        assert!(matches!(
            decode_camera_raw_source(&dec_src, &tiny_read),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::BytesRead,
                ..
            })
        ));
        assert!(
            dec_src.max_offset.load(Ordering::Relaxed) < u64::from(strip_off),
            "decode must reject max_bytes_read before issuing any strip read"
        );
    }

    // Unknown-length 128 MiB NEF under default budget: probes 1 byte at end - 1, never
    // requests 128 MiB (both seekable and non-seekable stay <= 64 KiB).
    let unsized_seek = TrackingSource::new(&nef_128m, None, true);
    assert!(matches!(
        decode_camera_raw_source(&unsized_seek, &default_budget),
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        })
    ));
    assert!(unsized_seek.max_req_len.load(Ordering::Relaxed) <= 512);

    // Valid > 64 KiB (256x200 = 100 KiB) NEF through a len() == None seekable source:
    // last-byte probe + remainder read must match slice decode bit-for-bit with 0 dup bytes.
    let big_s = make_ramp(256, 200, 16, 0x7301);
    let big_p: Vec<u8> = big_s.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut big_nef = new_tiff_header(false, 42);
    set_u32(&mut big_nef, 4, 8, false);
    let ifd_len = 2 + 8 * 12 + 4;
    let payload_off = (8 + ifd_len) as u32;
    big_nef.extend_from_slice(&build_le_ifd_raw_entries(
        &[
            (0x0093, 3, 1, 1),
            (256, 4, 1, 256),
            (257, 4, 1, 200),
            (258, 3, 1, 16),
            (259, 3, 1, 1),
            (262, 3, 1, 32803),
            (273, 4, 1, payload_off),
            (279, 4, 1, big_p.len() as u32),
        ],
        0,
    ));
    big_nef.extend_from_slice(&big_p);
    let exact_big = ResourceBudget {
        max_bytes_read: big_nef.len() as u64,
        ..ResourceBudget::default()
    };
    for seekable in [true, false] {
        let src = TrackingSource::new(&big_nef, None, seekable);
        let dec = decode_camera_raw_source(&src, &exact_big).unwrap();
        assert_eq!(dec.mosaic.samples, big_s, "seekable={seekable}");
        assert_eq!(
            src.total_read.load(Ordering::Relaxed),
            big_nef.len() as u64,
            "seekable={seekable}"
        );
    }

    // P1-3b: 108 B RAF prefix with meta_len = 16 MiB returns incomplete report without
    // requesting a 16 MiB read; tiny NEF prefix with 16 MiB MakerNote does the same.
    let raf_16m = build_huge_meta_raf_prefix(16 * 1024 * 1024);
    let rep = preflight_camera_raw_prefix(&raf_16m, false, &default_budget).unwrap();
    assert_eq!(rep.format, Some(CameraRawFormat::Raf));
    assert_eq!((rep.width, rep.height), (None, None));
    let raf_src = TrackingSource::new(&raf_16m, None, true);
    assert!(matches!(
        preflight_camera_raw_source(&raf_src, &default_budget),
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        })
    ));
    assert!(raf_src.max_req_len.load(Ordering::Relaxed) <= 108);

    // Tiny NEF prefix with EXIF IFD pointing to a 16 MiB MakerNote (tag 37500).
    let mut nef_mn = new_tiff_header(false, 42);
    set_u32(&mut nef_mn, 4, 8, false);
    let exif_off = 256u32;
    nef_mn.extend_from_slice(&build_le_ifd_raw_entries(
        &[
            (0x0093, 3, 1, 1),
            (256, 4, 1, 4),
            (257, 4, 1, 4),
            (258, 3, 1, 16),
            (259, 3, 1, 1),
            (262, 3, 1, 32803),
            (273, 4, 1, 512),
            (279, 4, 1, 32),
            (34665, 4, 1, exif_off),
        ],
        0,
    ));
    nef_mn.resize(exif_off as usize, 0);
    nef_mn.extend_from_slice(&build_le_ifd_raw_entries(
        &[(37500, 7, 16 * 1024 * 1024, 1024)],
        0,
    ));
    let mn_rep = preflight_camera_raw_prefix(&nef_mn, false, &default_budget).unwrap();
    assert_eq!(mn_rep.format, Some(CameraRawFormat::Nef));
    assert_eq!((mn_rep.width, mn_rep.height), (None, None));
    let mn_src = TrackingSource::new(&nef_mn, None, true);
    assert!(matches!(
        preflight_camera_raw_source(&mn_src, &default_budget),
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        })
    ));
    assert!(mn_src.max_req_len.load(Ordering::Relaxed) <= 256);

    // RAF prefix with embedded TIFF whose out-of-line tag declares 8 MiB past prefix:
    // SubSliceSource propagates unknown length so read_chunk_bytes probes 1 byte.
    let mut raf_emb = vec![0u8; 108];
    raf_emb[..16].copy_from_slice(b"FUJIFILMCCD-RAW ");
    let meta = 0u32.to_be_bytes();
    raf_emb[92..96].copy_from_slice(&108u32.to_be_bytes());
    raf_emb[96..100].copy_from_slice(&4u32.to_be_bytes());
    raf_emb[100..104].copy_from_slice(&112u32.to_be_bytes());
    raf_emb[104..108].copy_from_slice(&(16u32 * 1024 * 1024).to_be_bytes());
    raf_emb.extend_from_slice(&meta);
    raf_emb.extend_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
    raf_emb.extend_from_slice(&build_le_ifd_raw_entries(
        &[
            (256, 4, 1, 4),
            (257, 4, 1, 4),
            (258, 3, 1, 16),
            (259, 3, 1, 1),
            (271, 2, 8 * 1024 * 1024, 1024),
            (273, 4, 1, 512),
            (279, 4, 1, 32),
        ],
        0,
    ));
    let emb_src = TrackingSource::new(&raf_emb, None, true);
    assert!(matches!(
        preflight_camera_raw_source(&emb_src, &default_budget),
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        })
    ));
    assert!(emb_src.max_req_len.load(Ordering::Relaxed) <= 256);

    #[cfg(target_os = "linux")]
    {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(&exe)
            .env(ENV_KEY, "1")
            .args([
                "r2_prealloc_bytes_read_and_no_eager_prefix_alloc",
                "--exact",
                "--test-threads=1",
                "--nocapture",
            ])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("VMPEAK_OK"),
            "VmPeak child failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }
}

#[test]
fn r2_dng_precedence_exact_bytes_raf_depth_and_ifd_tiering() {
    let budget = ResourceBudget::default();

    // P2-1: direct decode_camera_raw rejects CR\x02\x00 + DNGVersion with UnsupportedFeature.
    let dng_cr2 = build_single_ifd_tiff(
        false,
        42,
        Some((2, 0)),
        vec![
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 1, false),
            t_bytes(50706, &[1, 4, 0, 0]),
            t_long(279, 32, false),
        ],
        273,
        &[0u8; 32],
    );
    assert!(matches!(
        decode_camera_raw(&dng_cr2, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // P2-2: exact max_bytes_read == src.len() succeeds for RAF, CR2 SOF3-peek, and NEF first_ifd=8.
    let mut raf_px = vec![0u8; 4 * 4 * 2];
    // P3-2: first 4 raw pixel bytes happen to equal `II*\0` with exact raw geometry.
    raf_px[..4].copy_from_slice(b"II*\0");
    let raf_raw = build_raf(RafSpec {
        model: "Exact RAF",
        compression: 0,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(4, 4))],
        cfa: &raf_px,
        pad_before_cfa: 0,
    });
    let raf_dec = decode_camera_raw(
        &raf_raw,
        &ResourceBudget {
            max_bytes_read: raf_raw.len() as u64,
            ..ResourceBudget::default()
        },
    )
    .unwrap();
    assert_eq!(raf_dec.mosaic.samples[0], 0x4949);
    assert_eq!(raf_dec.mosaic.samples[1], 0x002A);

    let cr2_s = make_ramp(4, 4, 14, 0x7401);
    let cr2_lj = encode_ljpeg(&cr2_s, 4, 4, 14, 1);
    let cr2_sof3 = build_single_ifd_tiff(
        false,
        42,
        Some((2, 0)),
        vec![
            t_short(259, 6, false),
            t_short(262, 32803, false),
            t_long(279, cr2_lj.len() as u32, false),
        ],
        273,
        &cr2_lj,
    );
    let cr2_dec = decode_camera_raw(
        &cr2_sof3,
        &ResourceBudget {
            max_bytes_read: cr2_sof3.len() as u64,
            ..ResourceBudget::default()
        },
    )
    .unwrap();
    assert_eq!(cr2_dec.mosaic.samples, cr2_s);

    let mut nef_exact = new_tiff_header(false, 42);
    set_u32(&mut nef_exact, 4, 8, false);
    let nef_strip_off = (8 + 2 + 8 * 12 + 4) as u32;
    let (nef_ifd_off, _) = append_ifd(
        &mut nef_exact,
        &[
            t_short(0x0093, 3, false),
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 34713, false),
            t_short(262, 32803, false),
            t_long(273, nef_strip_off, false),
            t_long(279, cr2_lj.len() as u32, false),
        ],
        false,
        0,
    );
    assert_eq!(nef_ifd_off, 8);
    assert_eq!(nef_exact.len(), nef_strip_off as usize);
    nef_exact.extend_from_slice(&cr2_lj);
    let nef_dec = decode_camera_raw(
        &nef_exact,
        &ResourceBudget {
            max_bytes_read: nef_exact.len() as u64,
            ..ResourceBudget::default()
        },
    )
    .unwrap();
    assert_eq!(nef_dec.mosaic.samples, cr2_s);

    // P2-3: RAF embedded TIFF with 1 SubIFD (total depth = 2) fails at max_recursion_depth = 1
    // and succeeds at max_recursion_depth = 2. Also checks P3-2: CFARepeatPatternDim=(6,6)
    // without CFAPattern defaults to XTrans6x6 for RAF.
    let mut emb = new_tiff_header(false, 42);
    let px_off = 256u32;
    let sub_off = 128u32;
    set_u32(&mut emb, 4, 8, false);
    emb.extend_from_slice(&build_le_ifd_raw_entries(&[(330, 4, 1, sub_off)], 0));
    emb.resize(sub_off as usize, 0);
    append_ifd(
        &mut emb,
        &[
            t_long(256, 6, false),
            t_long(257, 6, false),
            t_short(258, 16, false),
            t_short(259, 1, false),
            t_short(262, 32803, false),
            t_long(273, px_off, false),
            t_long(279, 72, false),
            t_shorts(33421, &[6, 6], false),
        ],
        false,
        0,
    );
    emb.resize(px_off as usize, 0);
    emb.extend_from_slice(&[0u8; 72]);
    let raf_sub = build_raf(RafSpec {
        model: "SubIFD RAF",
        compression: 0,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(6, 6))],
        cfa: &emb,
        pad_before_cfa: 0,
    });
    assert!(matches!(
        decode_camera_raw(
            &raf_sub,
            &ResourceBudget {
                max_recursion_depth: 1,
                ..ResourceBudget::default()
            },
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::RecursionDepth,
            ..
        })
    ));
    let raf_sub_dec = decode_camera_raw(
        &raf_sub,
        &ResourceBudget {
            max_recursion_depth: 2,
            ..ResourceBudget::default()
        },
    )
    .unwrap();
    assert_eq!(raf_sub_dec.metadata.cfa_pattern, CfaPattern::XTrans6x6);
    assert_eq!(
        raf_sub_dec.metadata.xtrans_pattern,
        Some(XTransPattern::STANDARD)
    );

    // P3-2: NEF (Bayer-only) with CFARepeatPatternDim=(6,6) and absent CFAPattern fails closed.
    let nef_6x6 = build_single_ifd_tiff(
        false,
        42,
        None,
        vec![
            t_short(0x0093, 1, false),
            t_long(256, 6, false),
            t_long(257, 6, false),
            t_short(258, 16, false),
            t_short(259, 1, false),
            t_short(262, 32803, false),
            t_long(279, 72, false),
            t_shorts(33421, &[6, 6], false),
        ],
        273,
        &[0u8; 72],
    );
    assert!(matches!(
        decode_camera_raw(&nef_6x6, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // P3-3: CR2 with raw_ifd_offset=0 prefers smaller CFA IFD1 over larger JPEG preview IFD0.
    let mut cr2_tier = new_tiff_header(false, 42);
    cr2_tier.extend_from_slice(&[b'C', b'R', 2, 0, 0, 0, 0, 0]);
    let prev_off = cr2_tier.len() as u32;
    cr2_tier.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xD9]);
    let raw_off = cr2_tier.len() as u32;
    cr2_tier.extend_from_slice(&cr2_lj);
    if !cr2_tier.len().is_multiple_of(2) {
        cr2_tier.push(0);
    }
    let (ifd0_off, next_pos) = append_ifd(
        &mut cr2_tier,
        &[
            t_long(254, 0, false),
            t_long(256, 16, false),
            t_long(257, 16, false),
            t_short(258, 8, false),
            t_short(259, 6, false),
            t_short(262, 6, false),
            t_long(273, prev_off, false),
            t_long(279, 4, false),
        ],
        false,
        0,
    );
    let (ifd1_off, _) = append_ifd(
        &mut cr2_tier,
        &[
            t_long(254, 0, false),
            t_long(256, 4, false),
            t_long(257, 4, false),
            t_short(258, 14, false),
            t_short(259, 6, false),
            t_short(262, 32803, false),
            t_long(273, raw_off, false),
            t_long(279, cr2_lj.len() as u32, false),
        ],
        false,
        0,
    );
    set_u32(&mut cr2_tier, 4, ifd0_off, false);
    set_u32(&mut cr2_tier, next_pos, ifd1_off, false);
    let tiered = decode_camera_raw(&cr2_tier, &budget).unwrap();
    assert_eq!((tiered.metadata.width, tiered.metadata.height), (4, 4));
    assert_eq!(tiered.mosaic.samples, cr2_s);
}

// ---------------------------------------------------------------------------
// M18 Wave 3/4: Fujifilm RAF lossless/ROI/EXIF/raf_to_dng, X-Trans SIMD/parallel,
// and Nikon NEF tiled/ROI/MakerNote/parallel/nef_to_dng.
// ---------------------------------------------------------------------------

fn encode_fuji_0x4953_strip(
    samples: &[u16],
    dims: (u32, u32, u32), // (w, h, block_size)
    raw_bits: u8,
    cfa: CfaPattern,
    xtrans: Option<XTransPattern>,
    extra_zero_pad: usize,
) -> Vec<u8> {
    let (w, h, block_size) = dims;
    assert!(h.is_multiple_of(6) && w > 0 && h > 0 && block_size > 0);
    let blocks_in_row = w.div_ceil(block_size);
    let rounded_w = blocks_in_row * block_size;
    let total_lines = h / 6;
    let rb = u32::from(raw_bits);
    let total_vals = 1i32 << rb;
    let half = total_vals >> 1;
    let max_val = total_vals - 1;
    let max_zeros = 3 * rb - 1;
    let (q1, q2, q3) = (0x12.min(max_val), 0x43.min(max_val), 0x114.min(max_val));
    let init_sum = (((1u32 << rb) + 32) >> 6).max(2);
    let quant = |d: i32| -> i32 {
        let a = d.abs();
        let q = if a == 0 {
            0
        } else if a < q1 {
            1
        } else if a < q2 {
            2
        } else if a < q3 {
            3
        } else {
            4
        };
        if d < 0 { -q } else { q }
    };
    let enc_sample =
        |bw: &mut MsbBitWriter, val: u16, grad: i32, interp: i32, grads: &mut [(u32, u32); 41]| {
            let (sum, count) = &mut grads[grad.unsigned_abs() as usize];
            let mut k = 0u32;
            while k < rb && (*count << k) < *sum {
                k += 1;
            }
            let mut diff = i32::from(val) - interp;
            if diff < -half {
                diff += total_vals;
            } else if diff >= half {
                diff -= total_vals;
            }
            let mut signed = if grad < 0 { -diff } else { diff };
            if signed == half {
                signed = -half;
            }
            let code = if signed >= 0 {
                (signed as u32) << 1
            } else {
                ((-signed as u32) << 1) - 1
            };
            let write_zeros = |bw: &mut MsbBitWriter, mut n: u32| {
                while n > 0 {
                    let take = n.min(16);
                    bw.write_bits(0, take as u8);
                    n -= take;
                }
            };
            let q = code >> k;
            if q < max_zeros {
                write_zeros(bw, q);
                bw.write_bits(1, 1);
                bw.write_bits(code & ((1u32 << k) - 1), k as u8);
            } else {
                write_zeros(bw, max_zeros);
                bw.write_bits(1, 1);
                bw.write_bits(code - 1, raw_bits);
            }
            *sum = sum.saturating_add(signed.unsigned_abs());
            if *count == 0x40 {
                *sum >>= 1;
                *count >>= 1;
            }
            *count += 1;
        };

    let bs = block_size as usize;
    let mut encoded_blocks = Vec::with_capacity(blocks_in_row as usize);
    for bx in 0..blocks_in_row {
        let x_base = bx * block_size;
        let sample_at = |lx: usize, y: usize| -> u16 {
            let gx = (x_base + lx as u32).min(w - 1);
            samples[y * (w as usize) + gx as usize]
        };
        let mut bw = MsbBitWriter::new(false);
        let mut ge = [[(init_sum, 1u32); 41]; 3];
        let mut go = [[(init_sum, 1u32); 41]; 3];
        if cfa == CfaPattern::XTrans6x6 {
            let _ = xtrans;
            let lw = bs / 3;
            let mk_ring = || {
                [
                    vec![0u16; 2 * lw + 2],
                    vec![0u16; 2 * lw + 2],
                    vec![0u16; 2 * lw + 2],
                ]
            };
            let mut r = mk_ring();
            let mut g = mk_ring();
            let mut b = mk_ring();
            let interp_even = |ring: &[Vec<u16>; 3], pos: usize| -> i32 {
                let ra = i32::from(ring[1][pos]);
                let rbv = i32::from(ring[1][pos + 1]);
                let rd = i32::from(ring[1][pos + 2]);
                let rc = i32::from(ring[0][pos + 1]);
                let (ga, gd, gc) = ((ra - rbv).abs(), (rd - rbv).abs(), (rc - rbv).abs());
                if ga > gd && ga > gc {
                    (2 * rbv + rd + rc) >> 2
                } else if gd > ga && gd > gc {
                    (2 * rbv + ra + rc) >> 2
                } else {
                    (2 * rbv + ra + rd) >> 2
                }
            };
            // even_mode: 0=interp, 1=all, 2=even_i, 3=odd_i
            type Spec = ((u8, usize), (usize, usize), (usize, usize));
            let enc_pass = |bw: &mut MsbBitWriter,
                            ml: usize,
                            pa: &mut [Vec<u16>; 3],
                            pb: &mut [Vec<u16>; 3],
                            sa: Spec,
                            sb: Spec,
                            ge_t: &mut [(u32, u32); 41],
                            go_t: &mut [(u32, u32); 41]| {
                for ring in [&mut *pa, &mut *pb] {
                    ring[2][0] = ring[1][1];
                    ring[2][2 * lw + 1] = ring[1][2 * lw];
                }
                for i in 0..lw + 4 {
                    if i < lw {
                        for (ring, sp) in [(&mut *pa, sa), (&mut *pb, sb)] {
                            let pos = 2 * i;
                            let ry = match sp.0.0 {
                                1 => Some(sp.0.1),
                                2 if i % 2 == 0 => Some(sp.0.1),
                                3 if i % 2 == 1 => Some(sp.0.1),
                                _ => None,
                            };
                            let ip = interp_even(ring, pos);
                            if let Some(ry) = ry {
                                let ra = i32::from(ring[1][pos]);
                                let rbv = i32::from(ring[1][pos + 1]);
                                let rc = i32::from(ring[0][pos + 1]);
                                let grad = 9 * quant(rbv - rc) + quant(ra - rbv);
                                let v = sample_at(3 * i, ml * 6 + ry);
                                enc_sample(bw, v, grad, ip, ge_t);
                                ring[2][pos + 1] = v;
                            } else {
                                ring[2][pos + 1] = ip as u16;
                            }
                        }
                    }
                    if i >= 4 {
                        let j = i - 4;
                        for (ring, sp) in [(&mut *pa, sa), (&mut *pb, sb)] {
                            let pos = 2 * j + 1;
                            let rc = i32::from(ring[1][pos]);
                            let rbv = i32::from(ring[1][pos + 1]);
                            let rd = i32::from(ring[1][pos + 2]);
                            let ra = i32::from(ring[2][pos]);
                            let rg = i32::from(ring[2][pos + 2]);
                            let grad = 9 * quant(rbv - rc) + quant(rc - ra);
                            let ip = if (rbv > rc && rbv > rd) || (rbv < rc && rbv < rd) {
                                (2 * rbv + ra + rg) >> 2
                            } else {
                                (ra + rg) >> 1
                            };
                            let (ry, col) = if j % 2 == 0 { sp.1 } else { sp.2 };
                            let v = sample_at((j >> 1) * 6 + col, ml * 6 + ry);
                            enc_sample(bw, v, grad, ip, go_t);
                            ring[2][pos + 1] = v;
                        }
                    }
                }
                pa.rotate_left(1);
                pb.rotate_left(1);
            };
            for ml in 0..(total_lines as usize) {
                enc_pass(
                    &mut bw,
                    ml,
                    &mut r,
                    &mut g,
                    ((0, 0), (0, 2), (1, 5)),
                    ((1, 0), (0, 1), (0, 4)),
                    &mut ge[0],
                    &mut go[0],
                );
                enc_pass(
                    &mut bw,
                    ml,
                    &mut g,
                    &mut b,
                    ((1, 1), (1, 1), (1, 4)),
                    ((0, 0), (1, 2), (0, 5)),
                    &mut ge[1],
                    &mut go[1],
                );
                enc_pass(
                    &mut bw,
                    ml,
                    &mut r,
                    &mut g,
                    ((3, 2), (2, 1), (3, 5)),
                    ((0, 0), (2, 2), (2, 5)),
                    &mut ge[2],
                    &mut go[2],
                );
                enc_pass(
                    &mut bw,
                    ml,
                    &mut g,
                    &mut b,
                    ((1, 3), (3, 1), (3, 4)),
                    ((2, 2), (3, 2), (2, 4)),
                    &mut ge[0],
                    &mut go[0],
                );
                enc_pass(
                    &mut bw,
                    ml,
                    &mut r,
                    &mut g,
                    ((2, 5), (4, 2), (5, 4)),
                    ((1, 4), (4, 1), (4, 4)),
                    &mut ge[1],
                    &mut go[1],
                );
                enc_pass(
                    &mut bw,
                    ml,
                    &mut g,
                    &mut b,
                    ((0, 0), (5, 2), (5, 5)),
                    ((3, 5), (5, 1), (4, 5)),
                    &mut ge[2],
                    &mut go[2],
                );
            }
        } else {
            let lw = bs / 4;
            let rlen = 2 * lw + 2;
            let mut c0 = [vec![0u16; rlen], vec![0u16; rlen], vec![0u16; rlen]];
            let mut g = [vec![0u16; rlen], vec![0u16; rlen], vec![0u16; rlen]];
            let mut c1 = [vec![0u16; rlen], vec![0u16; rlen], vec![0u16; rlen]];
            let g_first = matches!(cfa, CfaPattern::Grbg | CfaPattern::Gbrg);
            let ie = |ring: &[Vec<u16>; 3], pos: usize| -> i32 {
                let (ra, rbv, rd, rc) = (
                    i32::from(ring[1][pos]),
                    i32::from(ring[1][pos + 1]),
                    i32::from(ring[1][pos + 2]),
                    i32::from(ring[0][pos + 1]),
                );
                let (ga, gd, gc) = ((ra - rbv).abs(), (rd - rbv).abs(), (rc - rbv).abs());
                if ga > gd && ga > gc {
                    (2 * rbv + rd + rc) >> 2
                } else if gd > ga && gd > gc {
                    (2 * rbv + ra + rc) >> 2
                } else {
                    (2 * rbv + ra + rd) >> 2
                }
            };
            for ml in 0..(total_lines as usize) {
                for ry in 0..6usize {
                    let y = ml * 6 + ry;
                    let (pa, pb) = match (ry & 1, g_first) {
                        (0, false) => (&mut c0, &mut g),
                        (1, false) => (&mut g, &mut c1),
                        (0, true) => (&mut g, &mut c0),
                        _ => (&mut c1, &mut g),
                    };
                    let gi = ry % 3;
                    for ring in [&mut *pa, &mut *pb] {
                        ring[2][0] = ring[1][1];
                        ring[2][2 * lw + 1] = ring[1][2 * lw];
                    }
                    for i in 0..lw + 4 {
                        if i < lw {
                            for (off, ring) in [(0usize, &mut *pa), (1, &mut *pb)] {
                                let pos = 2 * i;
                                let ra = i32::from(ring[1][pos]);
                                let rbv = i32::from(ring[1][pos + 1]);
                                let rc = i32::from(ring[0][pos + 1]);
                                let grad = 9 * quant(rbv - rc) + quant(ra - rbv);
                                let v = sample_at(4 * i + off, y);
                                enc_sample(&mut bw, v, grad, ie(ring, pos), &mut ge[gi]);
                                ring[2][pos + 1] = v;
                            }
                        }
                        if i >= 4 {
                            let j = i - 4;
                            for (off, ring) in [(2usize, &mut *pa), (3, &mut *pb)] {
                                let pos = 2 * j + 1;
                                let rc = i32::from(ring[1][pos]);
                                let rbv = i32::from(ring[1][pos + 1]);
                                let rd = i32::from(ring[1][pos + 2]);
                                let ra = i32::from(ring[2][pos]);
                                let rg = i32::from(ring[2][pos + 2]);
                                let grad = 9 * quant(rbv - rc) + quant(rc - ra);
                                let ip = if (rbv > rc && rbv > rd) || (rbv < rc && rbv < rd) {
                                    (2 * rbv + ra + rg) >> 2
                                } else {
                                    (ra + rg) >> 1
                                };
                                let v = sample_at(4 * j + off, y);
                                enc_sample(&mut bw, v, grad, ip, &mut go[gi]);
                                ring[2][pos + 1] = v;
                            }
                        }
                    }
                    pa.rotate_left(1);
                    pb.rotate_left(1);
                }
            }
        }
        let mut blk = bw.finish(false);
        blk.resize(blk.len() + extra_zero_pad, 0);
        encoded_blocks.push(blk);
    }

    let raw_type = if cfa == CfaPattern::XTrans6x6 {
        16u8
    } else {
        0u8
    };
    let mut out = Vec::new();
    out.extend_from_slice(&0x4953u16.to_be_bytes());
    out.extend_from_slice(&[1, raw_type, raw_bits]);
    out.extend_from_slice(&(h as u16).to_be_bytes());
    out.extend_from_slice(&(rounded_w as u16).to_be_bytes());
    out.extend_from_slice(&(w as u16).to_be_bytes());
    out.extend_from_slice(&(block_size as u16).to_be_bytes());
    out.push(blocks_in_row as u8);
    out.extend_from_slice(&(total_lines as u16).to_be_bytes());
    for blk in &encoded_blocks {
        out.extend_from_slice(&(blk.len() as u32).to_be_bytes());
    }
    out.resize(out.len().next_multiple_of(16), 0);
    for blk in encoded_blocks {
        out.extend_from_slice(&blk);
    }
    out
}

fn build_multi_strip_tiff(
    be: bool,
    dims: (u32, u32, u32), // (w, h, rps)
    bps: u16,
    comp: u16,
    strips: &[Vec<u8>],
    mut extra_tags: Vec<Tag>,
) -> Vec<u8> {
    let (w, h, rps) = dims;
    let mut buf = new_tiff_header(be, 42);
    let mut offs = Vec::with_capacity(strips.len());
    let mut cnts = Vec::with_capacity(strips.len());
    for s in strips {
        offs.push(buf.len() as u32);
        cnts.push(s.len() as u32);
        buf.extend_from_slice(s);
        if !buf.len().is_multiple_of(2) {
            buf.push(0);
        }
    }
    extra_tags.extend([
        t_long(256, w, be),
        t_long(257, h, be),
        t_short(258, bps, be),
        t_short(259, comp, be),
        t_short(262, 32803, be),
        t_longs(273, &offs, be),
        t_long(278, rps, be),
        t_longs(279, &cnts, be),
    ]);
    let (ifd_off, _) = append_ifd(&mut buf, &extra_tags, be, 0);
    set_u32(&mut buf, 4, ifd_off, be);
    buf
}

fn build_fuji_jpeg_with_exif(
    ifd0_tags: &[Tag],
    exif_tags: &[Tag],
    mn: Option<&[u8]>,
    trailing_body_len: usize,
) -> Vec<u8> {
    let mut tiff = new_tiff_header(false, 42);
    let mut et = exif_tags.to_vec();
    if let Some(m) = mn {
        et.push(t_undef(0x927C, m));
    }
    let (exif_off, _) = append_ifd(&mut tiff, &et, false, 0);
    let mut i0 = ifd0_tags.to_vec();
    i0.push(t_long(0x8769, exif_off, false));
    let (ifd0_off, _) = append_ifd(&mut tiff, &i0, false, 0);
    set_u32(&mut tiff, 4, ifd0_off, false);

    let mut jpg = vec![0xFF, 0xD8];
    // Dummy APP0 before APP1 to exercise marker skipping.
    jpg.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F']);
    let seg_len = (2 + 6 + tiff.len()) as u16;
    jpg.extend_from_slice(&[0xFF, 0xE1]);
    jpg.extend_from_slice(&seg_len.to_be_bytes());
    jpg.extend_from_slice(b"Exif\0\0");
    jpg.extend_from_slice(&tiff);
    jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x02]);
    jpg.resize(jpg.len() + trailing_body_len, 0x5A);
    jpg.extend_from_slice(&[0xFF, 0xD9]);
    jpg
}

fn build_tiled_nef<F: Fn(&[u16], u32, u32) -> Vec<u8>>(
    full: &[u16],
    dims: (u32, u32, u32, u32), // (w, h, tw, th)
    bps: u16,
    comp: u16,
    mut extra_tags: Vec<Tag>,
    encode_tile: F,
) -> (Vec<u8>, Vec<u32>) {
    let (w, h, tw, th) = dims;
    let cols = w.div_ceil(tw);
    let rows = h.div_ceil(th);
    let mut buf = new_tiff_header(false, 42);
    let mut offs = Vec::new();
    let mut cnts = Vec::new();
    for ty in 0..rows {
        for tx in 0..cols {
            let mut tile = vec![0u16; (tw * th) as usize];
            for ly in 0..th {
                for lx in 0..tw {
                    let (gx, gy) = (tx * tw + lx, ty * th + ly);
                    if gx < w && gy < h {
                        tile[(ly * tw + lx) as usize] = full[(gy * w + gx) as usize];
                    }
                }
            }
            let enc = encode_tile(&tile, tw, th);
            offs.push(buf.len() as u32);
            cnts.push(enc.len() as u32);
            buf.extend_from_slice(&enc);
            if !buf.len().is_multiple_of(2) {
                buf.push(0);
            }
        }
    }
    extra_tags.extend([
        t_long(256, w, false),
        t_long(257, h, false),
        t_short(258, bps, false),
        t_short(259, comp, false),
        t_short(262, 32803, false),
        t_ascii(271, "NIKON CORPORATION"),
        t_ascii(272, "NIKON Z8"),
        t_long(322, tw, false),
        t_long(323, th, false),
        t_longs(324, &offs, false),
        t_longs(325, &cnts, false),
        t_shorts(33421, &[2, 2], false),
        t_bytes(33422, &[0, 1, 1, 2]),
    ]);
    let (ifd_off, _) = append_ifd(&mut buf, &extra_tags, false, 0);
    set_u32(&mut buf, 4, ifd_off, false);
    (buf, cnts)
}

fn build_nef_with_mn(w: u32, h: u32, samples: &[u16], mn: &[u8], extra_ifd0: Vec<Tag>) -> Vec<u8> {
    let payload: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buf = new_tiff_header(false, 42);
    let pay_off = buf.len() as u32;
    buf.extend_from_slice(&payload);
    let (exif_off, _) = append_ifd(&mut buf, &[t_undef(0x927C, mn)], false, 0);
    let mut tags = vec![
        t_long(256, w, false),
        t_long(257, h, false),
        t_short(258, 14, false),
        t_short(259, 1, false),
        t_short(262, 32803, false),
        t_ascii(271, "NIKON CORPORATION"),
        t_ascii(272, "NIKON D850"),
        t_long(273, pay_off, false),
        t_long(278, h, false),
        t_long(279, payload.len() as u32, false),
        t_shorts(33421, &[2, 2], false),
        t_bytes(33422, &[0, 1, 1, 2]),
        t_long(0x8769, exif_off, false),
    ];
    tags.extend(extra_ifd0);
    let (ifd0_off, _) = append_ifd(&mut buf, &tags, false, 0);
    set_u32(&mut buf, 4, ifd0_off, false);
    buf
}

fn assert_roi_matches(full: &[u16], fw: u32, roi: &RawMosaicBuffer, rect: (u32, u32, u32, u32)) {
    let (rx, ry, rw, rh) = rect;
    assert_eq!((roi.width(), roi.height()), (rw, rh));
    for y in 0..rh {
        for x in 0..rw {
            assert_eq!(
                roi.samples[(y * rw + x) as usize],
                full[((ry + y) * fw + (rx + x)) as usize],
                "rect={rect:?} at ({x},{y})"
            );
        }
    }
}

#[test]
fn raf_lossless_compressed_xtrans_and_bayer_roundtrip_and_adversarial() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0xF00D_CAFE_1803);

    // Direct RAFCompression=2 roundtrip across 8/12/14/16-bit, X-Trans (std + shifted) & Bayer,
    // including non-multiple-of-block_size widths, alternating extremes (escape + -half wrap),
    // >64-sample context halving, and 0..=7 trailing zero pad bytes.
    for (bits, w, h, bs, pad) in [
        (8u8, 18u32, 12u32, 6u32, 0usize),
        (12, 29, 18, 12, 3),
        (14, 48, 24, 12, 7),
        (16, 19, 12, 18, 1),
    ] {
        let mask = u16::MAX >> (16 - bits);
        let half = (1u32 << (bits - 1)) as u16;
        let samples: Vec<u16> = (0..(w * h) as usize)
            .map(|i| match i % 7 {
                0 => 0,
                1 => mask,
                2 => half,
                3 => half.wrapping_sub(1) & mask,
                _ => (rng.next_u64() as u16) & mask,
            })
            .collect();
        for xp in [
            XTransPattern::STANDARD,
            XTransPattern::STANDARD.shifted(3, 4),
        ] {
            let stream = encode_fuji_0x4953_strip(
                &samples,
                (w, h, bs),
                bits,
                CfaPattern::XTrans6x6,
                Some(xp),
                pad,
            );
            let raf = build_raf(RafSpec {
                model: "X-T5",
                compression: 2,
                jpeg: &[],
                tlvs: &[
                    (0x0100, raf_hw(h as u16, w as u16)),
                    (0x0131, raf_xtrans_tlv(xp)),
                ],
                cfa: &stream,
                pad_before_cfa: 0,
            });
            let dec = decode_camera_raw(&raf, &budget).unwrap();
            assert_eq!(dec.metadata.format, CameraRawFormat::Raf);
            assert_eq!(dec.metadata.compression, 2);
            assert_eq!(dec.metadata.bit_depth.bits(), bits);
            assert_eq!(dec.metadata.cfa_pattern, CfaPattern::XTrans6x6);
            assert_eq!(dec.mosaic.xtrans_pattern(), Some(xp));
            assert_eq!(dec.mosaic.samples, samples);
            // Also verify no double-read of the 8-byte probe under exact bytes_read budget.
            let exact = ResourceBudget {
                max_bytes_read: raf.len() as u64,
                ..ResourceBudget::default()
            };
            assert_eq!(
                decode_camera_raw(&raf, &exact).unwrap().mosaic.samples,
                samples
            );
        }
        // Direct Bayer (RGGB) with non-6-aligned block_size (multiple of 2).
        let b_bs = 8u32;
        let b_stream =
            encode_fuji_0x4953_strip(&samples, (w, h, b_bs), bits, CfaPattern::Rggb, None, pad);
        let b_raf = build_raf(RafSpec {
            model: "GFX100",
            compression: 2,
            jpeg: &[],
            tlvs: &[(0x0100, raf_hw(h as u16, w as u16))],
            cfa: &b_stream,
            pad_before_cfa: 0,
        });
        let b_dec = decode_camera_raw(&b_raf, &budget).unwrap();
        assert_eq!(b_dec.metadata.cfa_pattern, CfaPattern::Rggb);
        assert_eq!(b_dec.mosaic.samples, samples);
    }

    // Embedded TIFF Compression=65000 (all 4 Bayer patterns, multi-strip, RAFCompression=0)
    // and RAFCompression=2 + TIFF Compression=1 (with BitsPerSample=16 container & raw_bits=14).
    let (w, h, rps) = (24u32, 18u32, 6u32);
    let ramp = make_ramp(w, h, 14, 77);
    for (cfa, cfa_bytes) in [
        (CfaPattern::Rggb, [0u8, 1, 1, 2]),
        (CfaPattern::Bggr, [2, 1, 1, 0]),
        (CfaPattern::Grbg, [1, 0, 2, 1]),
        (CfaPattern::Gbrg, [1, 2, 0, 1]),
    ] {
        let strips: Vec<Vec<u8>> = (0..3)
            .map(|si| {
                let s = &ramp[(si * 6 * w as usize)..((si + 1) * 6 * w as usize)];
                encode_fuji_0x4953_strip(s, (w, 6, 8), 14, cfa, None, 0)
            })
            .collect();
        let tiff = build_multi_strip_tiff(
            false,
            (w, h, rps),
            16,
            65000,
            &strips,
            vec![t_shorts(33421, &[2, 2], false), t_bytes(33422, &cfa_bytes)],
        );
        let raf = build_raf(RafSpec {
            model: "GFX50S",
            compression: 0,
            jpeg: &[],
            tlvs: &[(0x0100, raf_hw(h as u16, w as u16))],
            cfa: &tiff,
            pad_before_cfa: 0,
        });
        let dec = decode_camera_raw(&raf, &budget).unwrap();
        assert_eq!(dec.metadata.compression, 65000);
        assert_eq!(dec.metadata.bit_depth.bits(), 14);
        assert_eq!(dec.metadata.cfa_pattern, cfa);
        assert_eq!(dec.mosaic.samples, ramp);
    }
    let single_xt = encode_fuji_0x4953_strip(
        &ramp,
        (w, h, 12),
        14,
        CfaPattern::XTrans6x6,
        Some(XTransPattern::STANDARD),
        0,
    );
    let tiff_c1 = build_multi_strip_tiff(
        false,
        (w, h, h),
        14,
        1,
        std::slice::from_ref(&single_xt),
        vec![],
    );
    let raf_c1 = build_raf(RafSpec {
        model: "X-H2",
        compression: 2,
        jpeg: &[],
        tlvs: &[
            (0x0100, raf_hw(h as u16, w as u16)),
            (0x0110, raf_hw(3, 5)),
            (0x0111, raf_hw(11, 13)),
            (0x0131, raf_xtrans_tlv(XTransPattern::STANDARD)),
        ],
        cfa: &tiff_c1,
        pad_before_cfa: 0,
    });
    let dec_c1 = decode_camera_raw(&raf_c1, &budget).unwrap();
    assert_eq!(dec_c1.metadata.compression, 2);
    assert_eq!(
        dec_c1.mosaic.xtrans_pattern(),
        Some(XTransPattern::STANDARD.shifted(5, 3))
    );
    assert_roi_matches(&ramp, w, &dec_c1.mosaic, (5, 3, 13, 11));

    // FujiIFD (0xF000) fallback strip + 0xF00A black level + 0xF00E WB_GRB + cyclic 0xF000 reject.
    let mut ftiff = new_tiff_header(false, 42);
    let s_off = ftiff.len() as u32;
    ftiff.extend_from_slice(&single_xt);
    if !ftiff.len().is_multiple_of(2) {
        ftiff.push(0);
    }
    let (fuji_off, _) = append_ifd(
        &mut ftiff,
        &[
            t_long(0xF001, w, false),
            t_long(0xF002, h, false),
            t_short(0xF003, 14, false),
            t_long(0xF007, s_off, false),
            t_long(0xF008, single_xt.len() as u32, false),
            t_shorts(0xF00A, &[1024, 1025, 1026, 1027], false),
            t_shorts(0xF00E, &[256, 512, 512], false), // G=256, R=512, B=512 -> [0.5, 1.0, 0.5]
        ],
        false,
        0,
    );
    let (ifd0_off, _) = append_ifd(&mut ftiff, &[t_long(0xF000, fuji_off, false)], false, 0);
    set_u32(&mut ftiff, 4, ifd0_off, false);
    let raf_fi = build_raf(RafSpec {
        model: "X-T4",
        compression: 2,
        jpeg: &[],
        tlvs: &[(0x0131, raf_xtrans_tlv(XTransPattern::STANDARD))],
        cfa: &ftiff,
        pad_before_cfa: 0,
    });
    let dec_fi = decode_camera_raw(&raf_fi, &budget).unwrap();
    assert_eq!(dec_fi.mosaic.samples, ramp);
    assert_eq!(
        dec_fi.metadata.black_level,
        Some([1024.0, 1025.0, 1026.0, 1027.0])
    );
    assert_eq!(dec_fi.metadata.as_shot_neutral, Some([0.5, 1.0, 0.5]));
    // Cyclic FujiIFD pointing back to IFD0 (offset 8).
    let mut cyc_tiff = new_tiff_header(false, 42);
    let (c_off, _) = append_ifd(&mut cyc_tiff, &[t_long(0xF000, 8, false)], false, 0);
    set_u32(&mut cyc_tiff, 4, c_off, false);
    let raf_cyc = build_raf(RafSpec {
        model: "X-T4",
        compression: 2,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(6, 6))],
        cfa: &cyc_tiff,
        pad_before_cfa: 0,
    });
    assert!(decode_camera_raw(&raf_cyc, &budget).is_err());

    // Adversarial compressed RAF headers & bitstreams.
    let wrap_xt = |cfa: &[u8]| {
        build_raf(RafSpec {
            model: "Bad",
            compression: 2,
            jpeg: &[],
            tlvs: &[
                (0x0100, raf_hw(h as u16, w as u16)),
                (0x0131, raf_xtrans_tlv(XTransPattern::STANDARD)),
            ],
            cfa,
            pad_before_cfa: 0,
        })
    };
    assert!(decode_camera_raw(&wrap_xt(&single_xt[..15]), &budget).is_err()); // < 16B header
    assert!(decode_camera_raw(&wrap_xt(&single_xt[..20]), &budget).is_err()); // truncated table
    for (patch_off, bytes) in [
        (0usize, &[0x00, 0x00][..]),     // bad sig
        (2, &[2]),                       // bad version
        (3, &[14]),                      // bad raw_type
        (4, &[7]),                       // raw_bits < 8
        (4, &[17]),                      // raw_bits > 16
        (5, &[0, 0]),                    // zero height
        (9, &[0, 0]),                    // zero width
        (9, &[0, 12]),                   // width mismatch
        (11, &[0, 0]),                   // zero block_size
        (11, &[0, 4]),                   // non-6-aligned X-Trans block_size
        (13, &[0]),                      // zero blocks_in_row
        (14, &[0, 0]),                   // zero total_lines
        (14, &[0, 2]),                   // raw_height != 6 * total_lines
        (7, &[0, 36]),                   // bad raw_rounded_width
        (16, &[0, 0, 0, 0]),             // zero block byte count
        (16, &[0xFF, 0xFF, 0xFF, 0xFF]), // OOB/overflow block byte count
    ] {
        let mut bad = single_xt.clone();
        bad[patch_off..patch_off + bytes.len()].copy_from_slice(bytes);
        assert!(
            decode_camera_raw(&wrap_xt(&bad), &budget).is_err(),
            "patch_off={patch_off} bytes={bytes:?}"
        );
    }
    // Non-2-aligned Bayer block_size (3).
    let mut bad_bayer = encode_fuji_0x4953_strip(&ramp, (w, h, 8), 14, CfaPattern::Rggb, None, 0);
    bad_bayer[11..13].copy_from_slice(&3u16.to_be_bytes());
    bad_bayer[13] = 8;
    let raf_bb = build_raf(RafSpec {
        model: "Bad",
        compression: 2,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(h as u16, w as u16))],
        cfa: &bad_bayer,
        pad_before_cfa: 0,
    });
    assert!(decode_camera_raw(&raf_bb, &budget).is_err());
    // 15 trailing zero bytes accepted (16-byte alignment); 16 or non-zero rejected;
    // non-zero header-table 16-byte alignment padding rejected.
    let pad15 = encode_fuji_0x4953_strip(
        &ramp,
        (w, h, 12),
        14,
        CfaPattern::XTrans6x6,
        Some(XTransPattern::STANDARD),
        15,
    );
    assert_eq!(
        decode_camera_raw(&wrap_xt(&pad15), &budget)
            .unwrap()
            .mosaic
            .samples,
        ramp
    );
    let mut bad_hdr_pad = pad15.clone();
    bad_hdr_pad[24] = 1; // blocks_in_row = 2 -> table ends at 24, padded to 32
    assert!(decode_camera_raw(&wrap_xt(&bad_hdr_pad), &budget).is_err());
    let pad16 = encode_fuji_0x4953_strip(
        &ramp,
        (w, h, 12),
        14,
        CfaPattern::XTrans6x6,
        Some(XTransPattern::STANDARD),
        16,
    );
    assert!(decode_camera_raw(&wrap_xt(&pad16), &budget).is_err());
    let mut pad_nz = encode_fuji_0x4953_strip(
        &ramp,
        (w, h, 12),
        14,
        CfaPattern::XTrans6x6,
        Some(XTransPattern::STANDARD),
        1,
    );
    *pad_nz.last_mut().unwrap() = 1;
    assert!(decode_camera_raw(&wrap_xt(&pad_nz), &budget).is_err());
    // Golomb-Rice zero-run overflow (> max_zeros = 23 for 8-bit) and escape code == total_values.
    let mk_1blk_8 = |payload: &[u8]| -> Vec<u8> {
        let mut s = vec![0x49, 0x53, 1, 16, 8];
        s.extend_from_slice(&6u16.to_be_bytes());
        s.extend_from_slice(&6u16.to_be_bytes());
        s.extend_from_slice(&6u16.to_be_bytes());
        s.extend_from_slice(&6u16.to_be_bytes());
        s.push(1);
        s.extend_from_slice(&1u16.to_be_bytes());
        s.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        s.resize(32, 0);
        s.extend_from_slice(payload);
        build_raf(RafSpec {
            model: "Bad",
            compression: 2,
            jpeg: &[],
            tlvs: &[(0x0100, raf_hw(6, 6))],
            cfa: &s,
            pad_before_cfa: 0,
        })
    };
    assert!(decode_camera_raw(&mk_1blk_8(&[0x00, 0x00, 0x00, 0x80, 0x00]), &budget).is_err()); // 24 zeros > 23
    assert!(decode_camera_raw(&mk_1blk_8(&[0x00, 0x00, 0x01, 0xFF, 0x00]), &budget).is_err()); // 23 zeros, 1, 255 -> 256
    assert!(decode_camera_raw(&mk_1blk_8(&[0x00]), &budget).is_err()); // truncated
    // Decompression ratio bomb (1024x1020 = ~2 MiB raw, 1-byte block).
    let mut bomb = vec![0x49, 0x53, 1, 0, 14];
    bomb.extend_from_slice(&1020u16.to_be_bytes());
    bomb.extend_from_slice(&1024u16.to_be_bytes());
    bomb.extend_from_slice(&1024u16.to_be_bytes());
    bomb.extend_from_slice(&1024u16.to_be_bytes());
    bomb.push(1);
    bomb.extend_from_slice(&170u16.to_be_bytes());
    bomb.extend_from_slice(&1u32.to_be_bytes());
    bomb.resize(32, 0);
    bomb.push(0x80);
    let raf_bomb = build_raf(RafSpec {
        model: "Bomb",
        compression: 2,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(1020, 1024))],
        cfa: &bomb,
        pad_before_cfa: 0,
    });
    assert!(matches!(
        decode_camera_raw(&raf_bomb, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    // Mismatched multi-strip raw_bits & conflicting TIFF BitsPerSample.
    let s14 = encode_fuji_0x4953_strip(&ramp[..6 * 24], (24, 6, 8), 14, CfaPattern::Rggb, None, 0);
    let r12: Vec<u16> = ramp[6 * 24..12 * 24].iter().map(|v| v & 0xFFF).collect();
    let s12 = encode_fuji_0x4953_strip(&r12, (24, 6, 8), 12, CfaPattern::Rggb, None, 0);
    let bad_mix =
        build_multi_strip_tiff(false, (24, 12, 6), 16, 65000, &[s14.clone(), s12], vec![]);
    let bad_bps = build_multi_strip_tiff(false, (24, 6, 6), 12, 65000, &[s14], vec![]);
    for (bh, t) in [(12u16, bad_mix), (6, bad_bps)] {
        let r = build_raf(RafSpec {
            model: "Bad",
            compression: 0,
            jpeg: &[],
            tlvs: &[(0x0100, raf_hw(bh, 24))],
            cfa: &t,
            pad_before_cfa: 0,
        });
        assert!(decode_camera_raw(&r, &budget).is_err());
    }
    // Deterministic truncation + bit-flip sweep: zero panics.
    for cut in (0..single_xt.len()).step_by(7) {
        let _ = decode_camera_raw(&wrap_xt(&single_xt[..cut]), &budget);
    }
    for _ in 0..64 {
        let mut flipped = single_xt.clone();
        let idx = (rng.next_u64() as usize) % flipped.len();
        flipped[idx] ^= 1u8 << (rng.next_u64() & 7);
        let _ = decode_camera_raw(&wrap_xt(&flipped), &budget);
    }
}

#[test]
fn raf_seekable_roi_exif_makernote_parallel_and_to_dng() {
    use libimg_raw::{decode_and_develop_dng, raf_to_dng, raf_to_dng_with_options};

    let budget = ResourceBudget::default();
    let (w, h) = (72u32, 48u32);
    let xp = XTransPattern::STANDARD.shifted(1, 2);
    let full = make_ramp(w, h, 14, 0x3141);

    // 1. Seekable ROI across raw unpacked, TiffPacked, TiffLjpeg, direct compressed (4 vertical
    //    blocks of 18 cols), and multi-strip Compression=65000 (4 strips x 4 blocks).
    let raw_bytes: Vec<u8> = full.iter().flat_map(|v| v.to_le_bytes()).collect();
    let packed_strips: Vec<Vec<u8>> = (0..4)
        .map(|i| {
            pack_bayer_samples(
                w,
                12,
                14,
                &full[i * 12 * 72..(i + 1) * 12 * 72],
                RawPackFormat::Packed14Le,
            )
        })
        .collect();
    let ljpeg_strips: Vec<Vec<u8>> = (0..4)
        .map(|i| encode_ljpeg(&full[i * 12 * 72..(i + 1) * 12 * 72], w, 12, 14, 2))
        .collect();
    let comp_direct =
        encode_fuji_0x4953_strip(&full, (w, h, 18), 14, CfaPattern::XTrans6x6, Some(xp), 0);
    let comp_strips: Vec<Vec<u8>> = (0..4)
        .map(|i| {
            encode_fuji_0x4953_strip(
                &full[i * 12 * 72..(i + 1) * 12 * 72],
                (w, 12, 18),
                14,
                CfaPattern::XTrans6x6,
                Some(xp),
                0,
            )
        })
        .collect();
    let cases = [
        ("raw", 0u32, raw_bytes),
        (
            "tiff_packed",
            0,
            build_multi_strip_tiff(false, (w, h, 12), 14, 32769, &packed_strips, vec![]),
        ),
        (
            "tiff_ljpeg",
            0,
            build_multi_strip_tiff(false, (w, h, 12), 14, 7, &ljpeg_strips, vec![]),
        ),
        ("comp_direct", 2, comp_direct.clone()),
        (
            "comp_65000",
            0,
            build_multi_strip_tiff(false, (w, h, 12), 14, 65000, &comp_strips, vec![]),
        ),
    ];
    for (name, comp, cfa) in &cases {
        let raf = build_raf(RafSpec {
            model: "X-T5",
            compression: *comp,
            jpeg: &[],
            tlvs: &[
                (0x0100, raf_hw(h as u16, w as u16)),
                (0x0131, raf_xtrans_tlv(xp)),
            ],
            cfa,
            pad_before_cfa: 0,
        });
        let fm = MeteredSource::new(SliceSource::new(&raf));
        let dec = decode_camera_raw_source(&fm, &budget).unwrap();
        assert_eq!(dec.mosaic.samples, full, "{name}");
        let full_read = fm.meter().bytes_read();

        // Single-block / single-strip ROI must read strictly fewer bytes than full decode.
        let small = (19u32, 13u32, 11u32, 7u32);
        let rm = MeteredSource::new(SliceSource::new(&raf));
        let roi = decode_camera_raw_roi_source(&rm, small, &budget).unwrap();
        assert_roi_matches(&full, w, &roi, small);
        assert_eq!(roi.xtrans_pattern(), Some(xp.shifted(19, 13)), "{name}");
        assert!(
            rm.meter().bytes_read() < full_read / 2,
            "{name}: roi_read={} full_read={full_read}",
            rm.meter().bytes_read()
        );
        let too_tight = ResourceBudget {
            max_bytes_read: rm.meter().bytes_read() - 1,
            ..ResourceBudget::default()
        };
        assert!(decode_camera_raw_roi_source(&SliceSource::new(&raf), small, &too_tight).is_err());

        // Cross-block / cross-strip & arbitrary 6x6 phase shifts.
        for rect in [(0, 0, 7, 5), (1, 1, 20, 15), (2, 5, 35, 19), (5, 3, 67, 45)] {
            let r = decode_camera_raw_roi_source(&SliceSource::new(&raf), rect, &budget).unwrap();
            assert_roi_matches(&full, w, &r, rect);
            assert_eq!(r.xtrans_pattern(), Some(xp.shifted(rect.0, rect.1)));
        }
        for bad in [
            (0, 0, 0, 4),
            (0, 0, 4, 0),
            (70, 0, 4, 4),
            (u32::MAX, 0, 1, 1),
        ] {
            assert!(decode_camera_raw_roi_source(&SliceSource::new(&raf), bad, &budget).is_err());
        }
    }

    // 2. Embedded JPEG APP1 EXIF + FUJIFILM MakerNote (without reading 64 KiB trailing body).
    let mut mn = b"FUJIFILM".to_vec();
    mn.extend_from_slice(&0u32.to_le_bytes());
    let (mn_ifd, mn_next) = append_ifd(
        &mut mn,
        &[
            t_ascii(0x0010, "FX-2026-0099"),
            t_short(0x1400, 3, false),
            t_short(0x1403, 400, false),
            t_rationals(0x1404, &[(16, 1)], false),
            t_rationals(0x1405, &[(55, 1)], false),
            t_rationals(0x1406, &[(28, 10)], false),
            t_rationals(0x1407, &[(28, 10)], false),
            t_short(0x140B, 200, false),
            t_shorts(0xF00A, &[512, 512, 512, 512], false),
            t_shorts(0xF00E, &[256, 512, 384], false),
        ],
        false,
        0,
    );
    set_u32(&mut mn, 8, mn_ifd, false);
    let jpg = build_fuji_jpeg_with_exif(
        &[
            t_ascii(271, "FUJIFILM"),
            t_short(274, 6, false),
            t_long(50717, 15800, false),
            t_longs(50719, &[2, 3], false),
            t_longs(50720, &[60, 40], false),
        ],
        &[t_short(0xA001, 2, false)],
        Some(&mn),
        65_536,
    );
    let raf_exif = build_raf(RafSpec {
        model: "X-T5",
        compression: 2,
        jpeg: &jpg,
        tlvs: &[
            (0x0100, raf_hw(h as u16, w as u16)),
            (0x0131, raf_xtrans_tlv(xp)),
        ],
        cfa: &comp_direct,
        pad_before_cfa: 0,
    });
    let em = MeteredSource::new(SliceSource::new(&raf_exif));
    let edec = decode_camera_raw_source(&em, &budget).unwrap();
    assert!(
        em.meter().bytes_read() < 16_384,
        "read {} bytes (should skip 64 KiB JPEG body)",
        em.meter().bytes_read()
    );
    assert_eq!(edec.metadata.orientation, Some(6));
    assert_eq!(edec.metadata.color_space, Some(2));
    assert_eq!(edec.metadata.white_level, Some([15800.0; 4]));
    assert_eq!(edec.metadata.black_level, Some([512.0; 4]));
    assert_eq!(edec.metadata.default_crop, Some([2, 3, 60, 40]));
    assert_eq!(edec.metadata.serial_number.as_deref(), Some("FX-2026-0099"));
    assert_eq!(edec.metadata.dynamic_range, Some(400));
    assert_eq!(edec.metadata.lens_info, Some([16.0, 55.0, 2.8, 2.8]));
    let wb = edec.metadata.as_shot_neutral.unwrap();
    assert!((wb[0] - 0.5).abs() < 1e-6 && wb[1] == 1.0 && (wb[2] - 2.0 / 3.0).abs() < 1e-6);

    // Cyclic & truncated FUJIFILM MakerNote + tight max_metadata_bytes rejected.
    let mut mn_cyc = mn.clone();
    set_u32(&mut mn_cyc, mn_next, mn_ifd, false);
    for bad_mn in [
        mn_cyc.as_slice(),
        b"FUJIFILM\x00\x00".as_slice(),
        b"FUJIFILM\x00\x00\x00\x00".as_slice(),
        b"FUJIFILM\x08\x00\x00\x00".as_slice(),
    ] {
        let bj = build_fuji_jpeg_with_exif(&[], &[], Some(bad_mn), 0);
        let br = build_raf(RafSpec {
            model: "X-T5",
            compression: 2,
            jpeg: &bj,
            tlvs: &[
                (0x0100, raf_hw(h as u16, w as u16)),
                (0x0131, raf_xtrans_tlv(xp)),
            ],
            cfa: &comp_direct,
            pad_before_cfa: 0,
        });
        assert!(decode_camera_raw(&br, &budget).is_err());
    }
    let tiny_meta = ResourceBudget {
        max_metadata_bytes: 128,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_camera_raw(&raf_exif, &tiny_meta),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // 3. Parallel compressed RAF decode (single-strip multi-block & multi-strip 65000).
    for (comp, cfa) in [
        (2u32, comp_direct.clone()),
        (
            0,
            build_multi_strip_tiff(false, (w, h, 12), 14, 65000, &comp_strips, vec![]),
        ),
    ] {
        let raf = build_raf(RafSpec {
            model: "X-T5",
            compression: comp,
            jpeg: &[],
            tlvs: &[
                (0x0100, raf_hw(h as u16, w as u16)),
                (0x0131, raf_xtrans_tlv(xp)),
            ],
            cfa: &cfa,
            pad_before_cfa: 0,
        });
        let max_batch = AtomicUsize::new(0);
        let exec = |bands: &mut [&mut [u16]], task: &RawBandTask<'_>| -> ImgResult<()> {
            max_batch.fetch_max(bands.len(), Ordering::Relaxed);
            for (i, b) in bands.iter_mut().enumerate() {
                task(i, b)?;
            }
            Ok(())
        };
        let p = decode_camera_raw_source_with_bands(
            &SliceSource::new(&raf),
            &budget,
            true,
            4,
            Some(&exec),
        )
        .unwrap();
        assert_eq!(p.mosaic.samples, full);
        assert!(max_batch.load(Ordering::Relaxed) >= 2);
        let ctx = ImgContext::new(budget.clone())
            .unwrap()
            .with_simd_enabled(true);
        assert_eq!(
            ctx.decode_camera_raw_source_with(&SliceSource::new(&raf), &SequentialExecutor)
                .unwrap()
                .mosaic
                .samples,
            full
        );
        #[cfg(feature = "parallel")]
        {
            let rx = libimg::RayonExecutor::new(4).unwrap();
            assert_eq!(
                ctx.decode_camera_raw_source_with(&SliceSource::new(&raf), &rx)
                    .unwrap()
                    .mosaic
                    .samples,
                full
            );
        }
    }

    // 4. raf_to_dng & raf_to_dng_with_options (X-Trans + Bayer + ActiveArea + rejections).
    for dng_bytes in [
        raf_to_dng(&raf_exif, &budget).unwrap(),
        raf_to_dng_with_options(&raf_exif, &DngWriteOptions::default(), &budget).unwrap(),
        raf_to_dng_with_options(
            &raf_exif,
            &DngWriteOptions {
                compression: DngCompression::Deflate,
                tiff_predictor: 2,
                tile_size: Some((24, 16)),
                simd_enabled: true,
                ..DngWriteOptions::default()
            },
            &budget,
        )
        .unwrap(),
    ] {
        let d = decode_dng(&dng_bytes, &budget).unwrap();
        assert_eq!(d.metadata.cfa_pattern, CfaPattern::XTrans6x6);
        assert_eq!(d.mosaic.xtrans_pattern(), Some(xp));
        assert_eq!(d.mosaic.samples, full);
        assert_eq!(d.metadata.orientation, Some(6));
        assert_eq!(d.metadata.default_crop, Some([2, 3, 60, 40]));
        assert_eq!(d.metadata.white_level, Some([15800.0; 4]));
        assert_eq!(d.metadata.black_level, Some([512.0; 4]));
        let dev = decode_and_develop_dng(&dng_bytes, None, &budget, true).unwrap();
        assert_eq!((dev.0.width, dev.0.height), (w, h));
    }
    // X-Trans with odd ActiveArea shifts CFAPattern and swaps G1/G2 black_level.
    let aa_tiff = build_multi_strip_tiff(
        false,
        (w, h, 12),
        14,
        65000,
        &comp_strips,
        vec![
            t_longs(50829, &[3, 5, 45, 65], false),
            t_shorts(50714, &[100, 200, 300, 400], false),
        ],
    );
    let raf_aa = build_raf(RafSpec {
        model: "X-T5",
        compression: 0,
        jpeg: &[],
        tlvs: &[
            (0x0100, raf_hw(h as u16, w as u16)),
            (0x0131, raf_xtrans_tlv(xp)),
        ],
        cfa: &aa_tiff,
        pad_before_cfa: 0,
    });
    let d_aa = decode_dng(&raf_to_dng(&raf_aa, &budget).unwrap(), &budget).unwrap();
    assert_eq!(d_aa.mosaic.xtrans_pattern(), Some(xp.shifted(5, 3)));
    assert_eq!(
        d_aa.metadata.black_level,
        Some([100.0, 300.0, 200.0, 400.0])
    );
    assert_roi_matches(&full, w, &d_aa.mosaic, (5, 3, 60, 42));
    // Bayer RAF -> DNG.
    let b_comp = encode_fuji_0x4953_strip(&full, (w, h, 24), 14, CfaPattern::Rggb, None, 0);
    let raf_b = build_raf(RafSpec {
        model: "GFX100",
        compression: 2,
        jpeg: &[],
        tlvs: &[(0x0100, raf_hw(h as u16, w as u16))],
        cfa: &b_comp,
        pad_before_cfa: 0,
    });
    let d_b = decode_dng(&raf_to_dng(&raf_b, &budget).unwrap(), &budget).unwrap();
    assert_eq!(d_b.metadata.cfa_pattern, CfaPattern::Rggb);
    assert_eq!(d_b.mosaic.samples, full);
    // Rejections: non-RAF, lossy point_transform, xtrans_pattern mismatch, tight max_live_bytes.
    let tiny_nef = build_nef_with_mn(4, 4, &[10u16; 16], &[], vec![]);
    assert!(raf_to_dng(&tiny_nef, &budget).is_err());
    let lossy = DngWriteOptions {
        compression: DngCompression::LosslessJpeg,
        ljpeg_point_transform: 1,
        ..DngWriteOptions::default()
    };
    assert!(raf_to_dng_with_options(&raf_exif, &lossy, &budget).is_err());
    let mut bad_raw = edec.clone();
    bad_raw.metadata.xtrans_pattern = Some(xp.shifted(1, 0));
    assert!(raw_to_dng_with_options(&bad_raw, &DngWriteOptions::default()).is_err());
    let tight_enc = ResourceBudget {
        max_live_bytes: (w * h * 2 + 1024) as u64,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        raf_to_dng_with_options(&raf_exif, &DngWriteOptions::default(), &tight_enc),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

#[test]
fn xtrans_demosaic_simd_and_parallel_bit_exact() {
    use libimg_raw::{
        RawF32BandTask, demosaic_xtrans, demosaic_xtrans_with_bands, develop_raw,
        develop_raw_with_simd,
    };

    let budget = ResourceBudget::default();
    let bits_of =
        |v: &[[f32; 4]]| -> Vec<[u32; 4]> { v.iter().map(|p| p.map(f32::to_bits)).collect() };
    for (w, h, shift) in [
        (1u32, 1u32, (0, 0)),
        (3, 3, (1, 2)),
        (6, 6, (0, 0)),
        (7, 7, (5, 4)),
        (13, 11, (2, 3)),
        (65, 43, (3, 1)),
        (120, 72, (0, 0)),
    ] {
        let xp = XTransPattern::STANDARD.shifted(shift.0, shift.1);
        let mut samples = make_ramp(w, h, 14, (u64::from(w) << 16) | u64::from(h));
        for (i, s) in samples.iter_mut().enumerate() {
            if i % 19 == 0 {
                *s = 0;
            } else if i % 23 == 0 {
                *s = 16383;
            }
        }
        let mos =
            RawMosaicBuffer::new_xtrans(w, h, xp, BitDepth::new(14).unwrap(), samples).unwrap();
        for alg in [
            DemosaicAlgorithm::XTransDirectional,
            DemosaicAlgorithm::XTransBilinear,
        ] {
            let base = bits_of(&demosaic_xtrans(&mos, alg, &budget).unwrap());
            let simd1 =
                bits_of(&demosaic_xtrans_with_bands(&mos, alg, &budget, true, 1, None).unwrap());
            assert_eq!(base, simd1, "{w}x{h} {alg:?} simd1");

            let max_batch = AtomicUsize::new(0);
            let exec = |bands: &mut [&mut [f32]], task: &RawF32BandTask<'_>| -> ImgResult<()> {
                max_batch.fetch_max(bands.len(), Ordering::Relaxed);
                for (i, b) in bands.iter_mut().enumerate() {
                    task(i, b)?;
                }
                Ok(())
            };
            for simd in [false, true] {
                let par = bits_of(
                    &demosaic_xtrans_with_bands(&mos, alg, &budget, simd, 4, Some(&exec)).unwrap(),
                );
                assert_eq!(base, par, "{w}x{h} {alg:?} par simd={simd}");
            }
            if h >= 43 {
                assert!(max_batch.load(Ordering::Relaxed) >= 2, "{w}x{h} {alg:?}");
            }
            let ctx = ImgContext::new(budget.clone())
                .unwrap()
                .with_simd_enabled(true);
            assert_eq!(
                base,
                bits_of(
                    &ctx.demosaic_xtrans_with(&mos, alg, &SequentialExecutor)
                        .unwrap()
                )
            );
            #[cfg(feature = "parallel")]
            {
                let rx = libimg::RayonExecutor::new(4).unwrap();
                assert_eq!(
                    base,
                    bits_of(&ctx.demosaic_xtrans_with(&mos, alg, &rx).unwrap())
                );
            }
        }
        let params = DevelopParams {
            algorithm: DemosaicAlgorithm::XTransDirectional,
            black_level: [64.0, 65.0, 66.0, 67.0],
            white_level: [16383.0; 4],
            as_shot_neutral: [0.5, 1.0, 0.7],
            ..DevelopParams::default()
        };
        assert_eq!(
            develop_raw(&mos, &params, &budget).unwrap().2,
            develop_raw_with_simd(&mos, &params, &budget, true)
                .unwrap()
                .2,
            "develop {w}x{h}"
        );
    }
    let bayer = RawMosaicBuffer::new(
        4,
        4,
        CfaPattern::Rggb,
        BitDepth::new(14).unwrap(),
        vec![0; 16],
    )
    .unwrap();
    assert!(
        demosaic_xtrans_with_bands(
            &bayer,
            DemosaicAlgorithm::XTransDirectional,
            &budget,
            true,
            2,
            None
        )
        .is_err()
    );
}

#[test]
fn nef_tiled_and_stripped_roi_parallel_and_to_dng() {
    use libimg_raw::{nef_to_dng, nef_to_dng_with_options};

    let budget = ResourceBudget::default();
    // Non-tile-multiple dimensions (4x4 grid of 16x16 tiles, partial right/bottom edge tiles).
    let (w, h, tw, th) = (58u32, 54u32, 16u32, 16u32);
    let full14 = make_ramp(w, h, 14, 0x9E_F001);
    let full12: Vec<u16> = full14.iter().map(|v| v & 0xFFF).collect();
    let vpred = [[100u16, 200], [300, 400]];
    let vpred_i = [[100i32, 200], [300, 400]];
    let dht = canonical_5bit_dht_segment();
    let curve: Vec<u16> = (0..4096u16).map(|i| (i * 3).min(4095)).collect();
    let curve_tag = build_nef_curve(0x44, 0x00, vpred, Some(&curve), false);
    let expected_curved: Vec<u16> = full12.iter().map(|&v| curve[v as usize]).collect();

    let (t_uncomp, _) = build_tiled_nef(&full14, (w, h, tw, th), 14, 1, vec![], |t, _, _| {
        t.iter().flat_map(|v| v.to_le_bytes()).collect()
    });
    let (t_pack12, _) = build_tiled_nef(&full12, (w, h, tw, th), 12, 32769, vec![], |t, a, b| {
        pack_bayer_samples(a, b, 12, t, RawPackFormat::Packed12Le)
    });
    let (t_pack14_34713, _) = build_tiled_nef(
        &full14,
        (w, h, tw, th),
        14,
        34713,
        vec![t_short(0x0093, 5, false)],
        |t, a, b| pack_bayer_samples(a, b, 14, t, RawPackFormat::Packed14Le),
    );
    let (t_lj7, _) = build_tiled_nef(&full14, (w, h, tw, th), 14, 7, vec![], |t, a, b| {
        encode_ljpeg(t, a, b, 14, 2)
    });
    let (t_lj34713, _) = build_tiled_nef(&full14, (w, h, tw, th), 14, 34713, vec![], |t, a, b| {
        encode_ljpeg(t, a, b, 14, 2)
    });
    let (t_dpcm, _) = build_tiled_nef(
        &full12,
        (w, h, tw, th),
        12,
        34713,
        vec![t_undef(0x0096, &curve_tag), t_undef(347, &dht)],
        |t, a, b| encode_nef_vpred_dpcm(t, a as usize, b as usize, vpred_i),
    );

    // Stripped 34713 DPCM+curve & LJPEG (4 strips of 16 rows, last 6 rows).
    type StripEnc<'a> = dyn Fn(&[u16], u32, u32) -> Vec<u8> + 'a;
    let mk_strips = |src: &[u16], f: &StripEnc<'_>| -> Vec<Vec<u8>> {
        (0..4u32)
            .map(|i| {
                let y0 = i * 16;
                let rows = (h - y0).min(16);
                f(&src[(y0 * w) as usize..((y0 + rows) * w) as usize], w, rows)
            })
            .collect()
    };
    let s_dpcm = build_multi_strip_tiff(
        false,
        (w, h, 16),
        12,
        34713,
        &mk_strips(&full12, &|s, a, b| {
            encode_nef_vpred_dpcm(s, a as usize, b as usize, vpred_i)
        }),
        vec![
            t_ascii(271, "NIKON CORPORATION"),
            t_ascii(272, "NIKON Z6"),
            t_undef(0x0096, &curve_tag),
            t_undef(347, &dht),
        ],
    );
    let s_lj34713 = build_multi_strip_tiff(
        false,
        (w, h, 16),
        14,
        34713,
        &mk_strips(&full14, &|s, a, b| encode_ljpeg(s, a, b, 14, 2)),
        vec![t_ascii(271, "NIKON CORPORATION"), t_ascii(272, "NIKON Z6")],
    );
    // Single-row tiled 34713 (exercises in-place slot parallel path).
    let (t_1row, _) = build_tiled_nef(
        &full12[..(58 * 16)],
        (58, 16, 16, 16),
        12,
        34713,
        vec![t_undef(0x0096, &curve_tag), t_undef(347, &dht)],
        |t, a, b| encode_nef_vpred_dpcm(t, a as usize, b as usize, vpred_i),
    );

    let cases: [(&str, &[u8], &[u16], bool); 8] = [
        ("t_uncomp", &t_uncomp, &full14, true),
        ("t_pack12", &t_pack12, &full12, true),
        ("t_pack14_34713", &t_pack14_34713, &full14, true),
        ("t_lj7", &t_lj7, &full14, true),
        ("t_lj34713", &t_lj34713, &full14, true),
        ("t_dpcm", &t_dpcm, &expected_curved, true),
        ("s_dpcm", &s_dpcm, &expected_curved, false),
        ("s_lj34713", &s_lj34713, &full14, false),
    ];
    for (name, nef, want, tiled) in cases {
        let fm = MeteredSource::new(SliceSource::new(nef));
        let dec = decode_camera_raw_source(&fm, &budget).unwrap();
        assert_eq!(dec.metadata.format, CameraRawFormat::Nef, "{name}");
        assert_eq!(dec.mosaic.samples, want, "{name}");
        if tiled {
            assert_eq!(dec.mosaic.capabilities.seek_tier, SeekTier::TierATile2D);
            assert_eq!(dec.mosaic.capabilities.tile_grid, Some((4, 4)));
            assert!(dec.mosaic.capabilities.supports_roi);
        }
        let full_read = fm.meter().bytes_read();
        let small = (17u32, 19u32, 9u32, 7u32);
        let rm = MeteredSource::new(SliceSource::new(nef));
        let roi = decode_camera_raw_roi_source(&rm, small, &budget).unwrap();
        assert_roi_matches(want, w, &roi, small);
        assert_eq!(
            roi.pattern().unwrap(),
            shift_bayer_pattern(CfaPattern::Rggb, 17, 19).unwrap()
        );
        assert!(
            rm.meter().bytes_read() < full_read,
            "{name}: roi_read={} full_read={full_read}",
            rm.meter().bytes_read()
        );
        if !name.contains("dpcm") {
            assert!(
                rm.meter().bytes_read() < full_read / 2,
                "{name}: roi_read={} full_read={full_read}",
                rm.meter().bytes_read()
            );
        }
        let too_tight = ResourceBudget {
            max_bytes_read: rm.meter().bytes_read() - 1,
            ..ResourceBudget::default()
        };
        assert!(decode_camera_raw_roi_source(&SliceSource::new(nef), small, &too_tight).is_err());
        for rect in [
            (0, 0, 8, 8),
            (1, 0, 20, 18),
            (0, 1, 19, 17),
            (47, 45, 11, 9),
        ] {
            let r = decode_camera_raw_roi_source(&SliceSource::new(nef), rect, &budget).unwrap();
            assert_roi_matches(want, w, &r, rect);
            assert_eq!(
                r.pattern().unwrap(),
                shift_bayer_pattern(CfaPattern::Rggb, rect.0, rect.1).unwrap()
            );
        }
        // Parallel decode parity.
        let max_batch = AtomicUsize::new(0);
        let exec = |bands: &mut [&mut [u16]], task: &RawBandTask<'_>| -> ImgResult<()> {
            max_batch.fetch_max(bands.len(), Ordering::Relaxed);
            for (i, b) in bands.iter_mut().enumerate() {
                task(i, b)?;
            }
            Ok(())
        };
        let par = decode_camera_raw_source_with_bands(
            &SliceSource::new(nef),
            &budget,
            true,
            4,
            Some(&exec),
        )
        .unwrap();
        assert_eq!(par.mosaic.samples, want, "{name}");
        assert!(max_batch.load(Ordering::Relaxed) >= 2, "{name}");
        #[cfg(feature = "parallel")]
        {
            let ctx = ImgContext::new(budget.clone())
                .unwrap()
                .with_simd_enabled(true);
            let rx = libimg::RayonExecutor::new(4).unwrap();
            assert_eq!(
                ctx.decode_camera_raw_source_with(&SliceSource::new(nef), &rx)
                    .unwrap()
                    .mosaic
                    .samples,
                want,
                "{name}"
            );
        }
    }
    let ctx = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);
    let r1_seq = ctx
        .decode_camera_raw_source_with(&SliceSource::new(&t_1row), &SequentialExecutor)
        .unwrap();
    assert_eq!(r1_seq.mosaic.samples, &expected_curved[..(58 * 16)]);
    #[cfg(feature = "parallel")]
    {
        let rx = libimg::RayonExecutor::new(4).unwrap();
        assert_eq!(
            ctx.decode_camera_raw_source_with(&SliceSource::new(&t_1row), &rx)
                .unwrap()
                .mosaic
                .samples,
            r1_seq.mosaic.samples
        );
    }

    // 16-bit 34713 DPCM exercising SSSS=16 (-32768) and SSSS=15 (+32767) slow/fast fallback.
    let ext_px = [32768u16, 0, 0, 32767, 65535, 32767, 32767, 0];
    let ext_vp = [[65535u16, 32768], [32768, 0]];
    let ext_curve = build_nef_curve(0x46, 0x00, ext_vp, None, false);
    let ext_stream = encode_nef_vpred_dpcm(&ext_px, 4, 2, [[65535, 32768], [32768, 0]]);
    let ext_nef = build_multi_strip_tiff(
        false,
        (4, 2, 2),
        16,
        34713,
        &[ext_stream],
        vec![
            t_ascii(271, "NIKON CORPORATION"),
            t_undef(0x0096, &ext_curve),
            t_undef(347, &dht),
        ],
    );
    assert_eq!(
        decode_camera_raw(&ext_nef, &budget).unwrap().mosaic.samples,
        ext_px
    );

    // nef_to_dng & nef_to_dng_with_options (linearized DPCM + MakerNote metadata + rejections).
    let d_dpcm = decode_dng(&nef_to_dng(&t_dpcm, &budget).unwrap(), &budget).unwrap();
    assert_eq!(d_dpcm.mosaic.samples, expected_curved);
    assert_eq!(d_dpcm.metadata.make.as_deref(), Some("NIKON CORPORATION"));
    assert_eq!(d_dpcm.metadata.model.as_deref(), Some("NIKON Z8"));
    let mn = build_nikon_type3_makernote(
        &[
            t_rationals(
                0x000C,
                &[(512, 256), (384, 256), (256, 256), (256, 256)],
                false,
            ),
            t_shorts(0x003D, &[600, 601, 602, 603], false),
            t_shorts(0x0045, &[1, 16, 16, 10, 8, 2, 4], false),
        ],
        false,
    );
    let s16 = make_ramp(16, 16, 14, 42);
    let nef_meta = build_nef_with_mn(16, 16, &s16, &mn, vec![t_short(274, 3, false)]);
    for bytes in [
        nef_to_dng(&nef_meta, &budget).unwrap(),
        nef_to_dng_with_options(
            &nef_meta,
            &DngWriteOptions {
                compression: DngCompression::Deflate,
                tiff_predictor: 2,
                tile_size: Some((8, 8)),
                simd_enabled: true,
                ..DngWriteOptions::default()
            },
            &budget,
        )
        .unwrap(),
    ] {
        let d = decode_dng(&bytes, &budget).unwrap();
        assert_eq!(d.mosaic.samples, s16);
        assert_eq!(d.metadata.default_crop, Some([2, 4, 10, 8]));
        assert_eq!(d.metadata.orientation, Some(3));
        assert_eq!(d.metadata.black_level, Some([600.0, 601.0, 602.0, 603.0]));
    }
    assert!(nef_to_dng(b"FUJIFILMCCD-RAW 0201", &budget).is_err());
    let lossy = DngWriteOptions {
        compression: DngCompression::LosslessJpeg,
        ljpeg_point_transform: 1,
        ..DngWriteOptions::default()
    };
    assert!(nef_to_dng_with_options(&nef_meta, &lossy, &budget).is_err());
    let tight = ResourceBudget {
        max_live_bytes: (w * h * 2 + 2048) as u64,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        nef_to_dng_with_options(&t_uncomp, &DngWriteOptions::default(), &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

#[test]
fn nef_makernote_extended_tags_and_adversarial() {
    let budget = ResourceBudget::default();
    let s16 = make_ramp(16, 16, 14, 99);

    // Chained 2-IFD Nikon Type-3 MakerNote in both LE and BE.
    for be in [false, true] {
        let mut tiff = new_tiff_header(be, 42);
        let (ifd1, next1) = append_ifd(
            &mut tiff,
            &[
                t_rationals(
                    0x000C,
                    &[(512, 256), (512, 256), (256, 256), (256, 256)],
                    be,
                ),
                t_undef(0x000D, &[0x04, 0x01, 0x06, 0x00]), // ProgramShift, not WB
                t_ascii(0x001D, "3012345"),
                t_short(0x001E, 2, be),
                t_shorts(0x003D, &[600, 600, 600, 600], be),
                t_shorts(0x0045, &[1, 16, 16, 12, 10, 2, 3], be),
            ],
            be,
            0,
        );
        let (ifd2, _) = append_ifd(
            &mut tiff,
            &[
                t_rationals(0x0084, &[(24, 1), (70, 1), (28, 10), (40, 10)], be),
                t_shorts(0x008C, &[0, 64, 192, 255], be),
                t_srationals(
                    50721,
                    &[
                        (8000, 10000),
                        (1000, 10000),
                        (1000, 10000),
                        (1000, 10000),
                        (8000, 10000),
                        (1000, 10000),
                        (1000, 10000),
                        (1000, 10000),
                        (8000, 10000),
                    ],
                    be,
                ),
            ],
            be,
            0,
        );
        set_u32(&mut tiff, 4, ifd1, be);
        set_u32(&mut tiff, next1, ifd2, be);
        let mut mn = b"Nikon\0\x02\x10\x00\x00".to_vec();
        mn.extend_from_slice(&tiff);
        let dec =
            decode_camera_raw(&build_nef_with_mn(16, 16, &s16, &mn, vec![]), &budget).unwrap();
        let m = &dec.metadata;
        assert_eq!(m.serial_number.as_deref(), Some("3012345"));
        assert_eq!(m.color_space, Some(2));
        assert_eq!(m.black_level, Some([600.0; 4]));
        assert_eq!(m.as_shot_neutral, Some([0.5, 1.0, 0.5]));
        assert_eq!(m.default_crop, Some([2, 3, 12, 10]));
        assert_eq!(m.lens_info, Some([24.0, 70.0, 2.8, 4.0]));
        assert_eq!(m.contrast_curve.as_deref(), Some(&[0u16, 64, 192, 255][..]));
        assert!(m.color_matrix_1.is_some());
    }

    // 0x000D alone does NOT populate WB; unknown ColorSpace -> None; all-zero CropHiSpeed -> None;
    // UNDEFINED ContrastCurve; ColorBalance 0100/0102/0103 & encrypted 0209 -> None.
    let mn_misc = build_nikon_type3_makernote(
        &[
            t_undef(0x000D, &[1, 2, 3, 4]),
            t_short(0x001E, 99, false),
            t_shorts(0x0045, &[0, 16, 16, 0, 0, 0, 0], false),
            t_undef(0x008C, &[10, 20, 30]),
            t_undef(0x0097, b"0209encrypted_blob_ignored"),
        ],
        false,
    );
    let dm = decode_camera_raw(&build_nef_with_mn(16, 16, &s16, &mn_misc, vec![]), &budget)
        .unwrap()
        .metadata;
    assert_eq!(dm.as_shot_neutral, None);
    assert_eq!(dm.color_space, None);
    assert_eq!(dm.default_crop, None);
    assert_eq!(dm.contrast_curve.as_deref(), Some(&[10u16, 20, 30][..]));

    for (ver, off, vals) in [
        (b"0100", 72usize, [512u16, 1024, 256, 256]), // R, B, G1, G2
        (b"0102", 10, [512, 256, 256, 1024]),         // R, G1, G2, B
        (b"0103", 20, [512, 256, 1024, 256]),         // R, G1, B, G2
    ] {
        let mut cb = vec![0u8; off + 8];
        cb[..4].copy_from_slice(ver);
        for (i, v) in vals.iter().enumerate() {
            cb[off + i * 2..off + i * 2 + 2].copy_from_slice(&v.to_be_bytes());
        }
        let mn = build_nikon_type3_makernote(&[t_undef(0x0097, &cb)], false);
        let d = decode_camera_raw(&build_nef_with_mn(16, 16, &s16, &mn, vec![]), &budget).unwrap();
        assert_eq!(d.metadata.as_shot_neutral, Some([0.5, 1.0, 0.25]));
        // Truncated known version rejected.
        let mn_trunc = build_nikon_type3_makernote(&[t_undef(0x0097, &cb[..off + 4])], false);
        assert!(
            decode_camera_raw(&build_nef_with_mn(16, 16, &s16, &mn_trunc, vec![]), &budget)
                .is_err()
        );
    }

    // DNG 50719/50720 overrides valid CropHiSpeed, but OOB CropHiSpeed is still rejected!
    let mn_crop_ok = build_nikon_type3_makernote(
        &[t_shorts(0x0045, &[1, 16, 16, 12, 12, 2, 2], false)],
        false,
    );
    let d_prec = decode_camera_raw(
        &build_nef_with_mn(
            16,
            16,
            &s16,
            &mn_crop_ok,
            vec![
                t_longs(50719, &[1, 1], false),
                t_longs(50720, &[8, 8], false),
            ],
        ),
        &budget,
    )
    .unwrap();
    assert_eq!(d_prec.metadata.default_crop, Some([1, 1, 8, 8]));
    let mn_crop_oob = build_nikon_type3_makernote(
        &[t_shorts(0x0045, &[1, 32, 32, 12, 12, 8, 0], false)],
        false,
    );
    assert!(
        decode_camera_raw(
            &build_nef_with_mn(
                16,
                16,
                &s16,
                &mn_crop_oob,
                vec![
                    t_longs(50719, &[1, 1], false),
                    t_longs(50720, &[8, 8], false),
                ],
            ),
            &budget,
        )
        .is_err()
    );

    // Adversarial MakerNote tags.
    let bad_tags = vec![
        t_shorts(0x0045, &[1, 16, 16, 8, 8, 0], false), // count 6 != 7
        t_shorts(0x0045, &[1, 16, 16, 0, 8, 0, 0], false), // zero crop_w
        t_shorts(0x0045, &[1, 10, 10, 8, 8, 4, 0], false), // exceeds orig_w
        t_rationals(0x0084, &[(24, 1), (70, 1), (28, 10)], false), // count 3 != 4
        t_rationals(0x0084, &[(70, 1), (24, 1), (28, 10), (28, 10)], false), // min > max
        t_rationals(0x0084, &[(24, 0), (70, 1), (28, 10), (28, 10)], false), // zero denom
        t_shorts(0x001E, &[1, 2], false),               // ColorSpace count 2
        t_shorts(0x0045, &[0, 0, 0, 8], false),         // 4-entry CropArea zero w
        t_shorts(0x001B, &[1, 16, 16, 8, 8, 0], false), // 0x001B count 6 != 7
        t_undef(0x008C, &[0u8; 8193]),                  // ContrastCurve UNDEFINED > 8192 B
        t_shorts(0x008C, &[0u16; 4097], false),         // ContrastCurve SHORT > 4096
        t_ascii(0x001D, &"A".repeat(129)),              // Serial > 128
        t_undef(0x0097, &[0u8; 16_385]),                // ColorBalance > 16384
        t_shorts(0x003D, &[0u16; 17], false),           // BlackLevel > 16
        t_shorts(0x000C, &[1u16; 17], false),           // WB_RBLevels > 16
    ];
    for (idx, tag) in bad_tags.into_iter().enumerate() {
        let mn = build_nikon_type3_makernote(&[tag], false);
        assert!(
            decode_camera_raw(&build_nef_with_mn(16, 16, &s16, &mn, vec![]), &budget).is_err(),
            "bad_tag idx={idx}"
        );
    }

    // Cyclic (self & 2-cycle), chain > 8, OOB next_ifd, and ifd_off = 0 MakerNotes.
    let wrap_mn = |tiff: &[u8]| {
        let mut mn = b"Nikon\0\x02\x10\x00\x00".to_vec();
        mn.extend_from_slice(tiff);
        mn
    };
    let mut self_cyc = new_tiff_header(false, 42);
    let (o1, n1) = append_ifd(&mut self_cyc, &[], false, 0);
    set_u32(&mut self_cyc, 4, o1, false);
    set_u32(&mut self_cyc, n1, o1, false);
    assert!(
        decode_camera_raw(
            &build_nef_with_mn(16, 16, &s16, &wrap_mn(&self_cyc), vec![]),
            &budget
        )
        .is_err()
    );
    let mut two_cyc = new_tiff_header(false, 42);
    let (a, na) = append_ifd(&mut two_cyc, &[], false, 0);
    let (b, nb) = append_ifd(&mut two_cyc, &[], false, 0);
    set_u32(&mut two_cyc, 4, a, false);
    set_u32(&mut two_cyc, na, b, false);
    set_u32(&mut two_cyc, nb, a, false);
    assert!(
        decode_camera_raw(
            &build_nef_with_mn(16, 16, &s16, &wrap_mn(&two_cyc), vec![]),
            &budget
        )
        .is_err()
    );
    let mut long_chain = new_tiff_header(false, 42);
    let mut prev_next = 4usize;
    for _ in 0..9 {
        let (off, np) = append_ifd(&mut long_chain, &[], false, 0);
        set_u32(&mut long_chain, prev_next, off, false);
        prev_next = np;
    }
    assert!(
        decode_camera_raw(
            &build_nef_with_mn(16, 16, &s16, &wrap_mn(&long_chain), vec![]),
            &budget
        )
        .is_err()
    );
    let mut oob_next = self_cyc.clone();
    set_u32(&mut oob_next, n1, 0x1000, false);
    assert!(
        decode_camera_raw(
            &build_nef_with_mn(16, 16, &s16, &wrap_mn(&oob_next), vec![]),
            &budget
        )
        .is_err()
    );
    let zero_off = new_tiff_header(false, 42);
    assert!(
        decode_camera_raw(
            &build_nef_with_mn(16, 16, &s16, &wrap_mn(&zero_off), vec![]),
            &budget
        )
        .is_err()
    );

    // Tiled 34713 headerless -> UnsupportedFeature; truncated tile -> MalformedContainer;
    // NEFCompression 8/13/14 -> UnsupportedFeature.
    let (t_hdrless, _) = build_tiled_nef(&s16, (16, 16, 8, 8), 14, 34713, vec![], |_, _, _| {
        vec![0x11, 0x22, 0x33, 0x44]
    });
    assert!(matches!(
        decode_camera_raw(&t_hdrless, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let curve_tag = build_nef_curve(0x46, 0x00, [[0, 0], [0, 0]], None, false);
    let dht = canonical_5bit_dht_segment();
    let (t_trunc, _) = build_tiled_nef(
        &s16,
        (16, 16, 8, 8),
        14,
        34713,
        vec![t_undef(0x0096, &curve_tag), t_undef(347, &dht)],
        |_, _, _| vec![0x00],
    );
    assert!(matches!(
        decode_camera_raw(&t_trunc, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    for code in [8u16, 13, 14] {
        let mn = build_nikon_type3_makernote(&[t_short(0x0093, code, false)], false);
        assert!(matches!(
            decode_camera_raw(&build_nef_with_mn(16, 16, &s16, &mn, vec![]), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
}

#[test]
fn m18_w4_real_raw_carry_forwards() {
    let budget = ResourceBudget::default();

    // 1. Sony: 0xC634 BYTE[4] inline offset + encrypted SR2SubIFD omitting the 4-byte
    //    next_ifd trailer (0x7310 payload packed directly at sr2_off + 2 + 12) +
    //    BitsPerSample=12 ARW2 with 0x7010=[8000, 10400, 12900, 14100] promoted to 14-bit.
    {
        let payload = build_arw2_payload(32, 2, 0xBEEF);
        let mut buf = new_tiff_header(false, 42);
        let strip_off = buf.len() as u32;
        buf.extend_from_slice(&payload);
        let sr2_off = buf.len() as u32;
        let bl_off = sr2_off + 2 + 12; // overlaps the classic next_ifd trailer slot
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0x7310u16.to_le_bytes());
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&bl_off.to_le_bytes());
        for v in [800u16, 800, 800, 800] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let sr2_end = buf.len();
        let key = 0x4433_2211u32;
        sr2_crypt_test(&mut buf[sr2_off as usize..sr2_end], key);
        let (priv_off, _) = append_ifd(
            &mut buf,
            &[
                t_long(0x7200, sr2_off, false),
                t_long(0x7201, (sr2_end as u32) - sr2_off, false),
                t_undef(0x7221, &key.to_le_bytes()),
            ],
            false,
            0,
        );
        build_arw_with_ifd0_extra(
            &mut buf,
            32,
            2,
            strip_off,
            payload.len() as u32,
            &[t_bytes(0xC634, &priv_off.to_le_bytes())],
        );
        let dec = decode_camera_raw(&buf, &budget).unwrap();
        assert_eq!(dec.metadata.black_level, Some([800.0; 4]));

        let arw12 = build_single_ifd_tiff(
            false,
            42,
            None,
            vec![
                t_long(256, 32, false),
                t_long(257, 2, false),
                t_short(258, 12, false),
                t_short(259, 32767, false),
                t_shorts(0x7010, &[8000, 10400, 12900, 14100], false),
                t_long(279, payload.len() as u32, false),
            ],
            273,
            &payload,
        );
        let dec12 = decode_camera_raw(&arw12, &budget).unwrap();
        assert_eq!(dec12.metadata.bit_depth.bits(), 14);
    }

    // 2. Sony ARW 4.0: tiled Compression=7 LJPEG 4-comp 2x2 Bayer-quad de-interleaving.
    {
        let (tw, th) = (4u32, 4u32);
        let raster: Vec<u16> = (0..16u16).map(|i| 500 + i * 37).collect();
        let mut quads = Vec::with_capacity(16);
        for ry in (0..4usize).step_by(2) {
            for rx in (0..4usize).step_by(2) {
                quads.extend_from_slice(&[
                    raster[ry * 4 + rx],
                    raster[ry * 4 + rx + 1],
                    raster[(ry + 1) * 4 + rx],
                    raster[(ry + 1) * 4 + rx + 1],
                ]);
            }
        }
        let tile = encode_ljpeg(&quads, tw * 2, th / 2, 14, 4);
        let mut buf = new_tiff_header(false, 42);
        let toff = buf.len() as u32;
        buf.extend_from_slice(&tile);
        let (ifd0, _) = append_ifd(
            &mut buf,
            &[
                t_long(256, tw, false),
                t_long(257, th, false),
                t_short(258, 14, false),
                t_short(259, 7, false),
                t_short(262, 32803, false),
                t_ascii(271, "SONY"),
                t_long(322, tw, false),
                t_long(323, th, false),
                t_long(324, toff, false),
                t_long(325, tile.len() as u32, false),
                t_short(0x7000, 4, false),
            ],
            false,
            0,
        );
        set_u32(&mut buf, 4, ifd0, false);
        let dec = decode_camera_raw(&buf, &budget).unwrap();
        assert_eq!(dec.metadata.format, CameraRawFormat::Arw);
        assert_eq!(dec.mosaic.samples, raster);
    }

    // 3. Nikon: pre-cropped DX CropHiSpeed (0x001B & 0x0045), 4-entry 0x0045 CropArea,
    //    0x0084 manual-lens 0/0 rationals, 0x008C 4160-byte UNDEFINED, and headerless
    //    14-bit lossless Compression=34713 (0x0096 v0=0x46, v1=0x30, 34-byte trailer).
    {
        let s16: Vec<u16> = (0..256u16).map(|i| i * 16).collect();
        for tag_id in [0x001Bu16, 0x0045u16] {
            let mn = build_nikon_type3_makernote(
                &[
                    t_shorts(tag_id, &[2, 32, 32, 16, 16, 8, 8], false),
                    t_rationals(0x0084, &[(0, 0), (0, 0), (0, 0), (0, 0)], false),
                    t_undef(0x008C, &[0x5Au8; 4160]),
                ],
                false,
            );
            let dec =
                decode_camera_raw(&build_nef_with_mn(16, 16, &s16, &mn, vec![]), &budget).unwrap();
            assert_eq!(dec.metadata.default_crop, None);
            assert_eq!(dec.metadata.lens_info, Some([0.0; 4]));
            assert_eq!(
                dec.metadata.contrast_curve.as_ref().map(Vec::len),
                Some(4160)
            );
        }
        let mn_z = build_nikon_type3_makernote(
            &[
                t_shorts(0x001B, &[12, 16, 16, 16, 16, 0, 0], false),
                t_shorts(0x0045, &[2, 1, 12, 14], false),
            ],
            false,
        );
        let dec_z =
            decode_camera_raw(&build_nef_with_mn(16, 16, &s16, &mn_z, vec![]), &budget).unwrap();
        assert_eq!(dec_z.metadata.default_crop, Some([2, 1, 12, 14]));

        // Headerless 14-bit lossless 2x2: all 4 diffs = 0 (symbol 0 -> 6-bit code 0b111110).
        let vpred = [[1000u16, 2000], [3000, 4000]];
        let mut lin = build_nef_curve(0x46, 0x30, vpred, None, false);
        lin.extend_from_slice(&34u16.to_le_bytes());
        lin.extend_from_slice(&[0u8; 34]);
        let mut bw = MsbBitWriter::new(false);
        for _ in 0..4 {
            bw.write_bits(0b111110, 6);
        }
        let stream = bw.finish(false);
        let nef = build_single_ifd_tiff(
            false,
            42,
            None,
            vec![
                t_long(256, 2, false),
                t_long(257, 2, false),
                t_short(258, 14, false),
                t_short(259, 34713, false),
                t_ascii(271, "NIKON CORPORATION"),
                t_long(279, stream.len() as u32, false),
                t_undef(0x0096, &lin),
            ],
            273,
            &stream,
        );
        let dec_n = decode_camera_raw(&nef, &budget).unwrap();
        assert_eq!(dec_n.mosaic.samples, vec![1000, 2000, 3000, 4000]);
    }

    // 4. Fuji: 36-entry 0xF00A X-Trans black-level grid mapped via `xp` (with odd crop.top
    //    swapping G1/G2) and negative entry at index 35 rejected.
    {
        let xp = XTransPattern::STANDARD.shifted(1, 2);
        let mut grid = [0u16; 36];
        for y in 0..6usize {
            for x in 0..6usize {
                grid[y * 6 + x] = match xp.rgb_index_at(x, y) {
                    0 => 1010,
                    1 if y % 2 == 0 => 1020,
                    1 => 1030,
                    _ => 1040,
                };
            }
        }
        let px: Vec<u16> = (0..144u16).map(|i| 1500 + i).collect();
        let stream =
            encode_fuji_0x4953_strip(&px, (12, 12, 12), 14, CfaPattern::XTrans6x6, Some(xp), 0);
        let mk_raf_bl = |bl_tag: Tag, crop_top: u16| {
            let mut mn = b"FUJIFILM".to_vec();
            mn.extend_from_slice(&12u32.to_le_bytes());
            append_ifd(&mut mn, &[bl_tag], false, 0);
            let jpeg = build_fuji_jpeg_with_exif(&[], &[], Some(&mn), 0);
            build_raf(RafSpec {
                model: "X-T2",
                compression: 2,
                jpeg: &jpeg,
                tlvs: &[
                    (0x0100, raf_hw(12, 12)),
                    (0x0110, raf_hw(crop_top, 0)),
                    (0x0111, raf_hw(6, 12)),
                    (0x0131, raf_xtrans_tlv(xp)),
                ],
                cfa: &stream,
                pad_before_cfa: 0,
            })
        };
        let d_even =
            decode_camera_raw(&mk_raf_bl(t_shorts(0xF00A, &grid, false), 0), &budget).unwrap();
        assert_eq!(
            d_even.metadata.black_level,
            Some([1010.0, 1020.0, 1030.0, 1040.0])
        );
        let d_odd =
            decode_camera_raw(&mk_raf_bl(t_shorts(0xF00A, &grid, false), 1), &budget).unwrap();
        assert_eq!(
            d_odd.metadata.black_level,
            Some([1010.0, 1030.0, 1020.0, 1040.0])
        );
        let mut bad_rats = vec![(1020i32, 1i32); 36];
        bad_rats[35] = (-1, 1);
        assert!(
            decode_camera_raw(
                &mk_raf_bl(t_srationals(0xF00A, &bad_rats, false), 0),
                &budget
            )
            .is_err()
        );
    }
}

#[test]
fn m19_orf_rw2_v8_raf_lossy_arw_sr2_roi_parallel_and_to_dng() {
    use libimg_raw::{
        DngWriteOptions, RawBandTask, decode_camera_raw_source_with_bands, orf_to_dng,
        orf_to_dng_with_options, raf_to_dng, rw2_to_dng, rw2_to_dng_with_options,
    };

    let budget = ResourceBudget::default();
    let scoped_exec = |bands: &mut [&mut [u16]], task: &RawBandTask<'_>| {
        std::thread::scope(|s| {
            let handles: Vec<_> = bands
                .iter_mut()
                .enumerate()
                .map(|(i, b)| s.spawn(move || task(i, b)))
                .collect();
            for h in handles {
                h.join().expect("band worker panicked")?;
            }
            Ok(())
        })
    };

    // 1. ORF: IIRS two-field interlaced 12-bit MSB strips (32x9, rps=2 -> even [2,2,1], odd [2,2]),
    //    OM SYSTEM v4 MakerNote (0x2010/0x2040), seekable ROI, parallel parity, and orf_to_dng.
    {
        let (w, h) = (32u32, 9u32); // even=5 (strips 2,2,1), odd=4 (strips 2,2)
        let full: Vec<u16> = (0..(w * h))
            .map(|i| ((i * 137 + 19) & 0xFFF) as u16)
            .collect();
        let pack_rows = |rows: &[u32]| -> Vec<u8> {
            let mut out = Vec::new();
            for &r in rows {
                for x in (0..w).step_by(2) {
                    let a = full[(r * w + x) as usize];
                    let b = full[(r * w + x + 1) as usize];
                    out.push((a >> 4) as u8);
                    out.push((((a & 0xF) << 4) | (b >> 8)) as u8);
                    out.push((b & 0xFF) as u8);
                }
            }
            out
        };
        let strips = [
            pack_rows(&[0, 2]),
            pack_rows(&[4, 6]),
            pack_rows(&[8]),
            pack_rows(&[1, 3]),
            pack_rows(&[5, 7]),
        ];
        // Build OM SYSTEM v4 MakerNote (16-byte header, relative offsets).
        let mut mn = b"OM SYSTEM\0\0\0II\x04\x00".to_vec();
        // Reserve root IFD at offset 16 (2 entries: 2 + 24 + 4 = 30 bytes).
        mn.resize(16 + 30, 0);
        let (eq_off, _) = append_ifd(&mut mn, &[t_ascii(0x0101, "OM1TEST")], false, 0);
        let (ip_off, _) = append_ifd(
            &mut mn,
            &[
                t_shorts(0x0100, &[512, 384], false),
                t_shorts(0x0600, &[254, 254, 254, 254], false),
                t_short(0x0612, 2, false),
                t_short(0x0613, 1, false),
                t_short(0x0614, 20, false),
                t_short(0x0615, 6, false),
            ],
            false,
            0,
        );
        let mut root_mn = Vec::new();
        append_ifd(
            &mut root_mn,
            &[t_long(0x2010, eq_off, false), t_long(0x2040, ip_off, false)],
            false,
            0,
        );
        mn[16..16 + 30].copy_from_slice(&root_mn);

        let mut buf = b"IIRS\x00\x00\x00\x00".to_vec();
        let mut offs = Vec::new();
        let mut cnts = Vec::new();
        for s in &strips {
            offs.push(buf.len() as u32);
            cnts.push(s.len() as u32);
            buf.extend_from_slice(s);
        }
        let (exif_off, _) = append_ifd(&mut buf, &[t_undef(0x927C, &mn)], false, 0);
        let (ifd0_off, _) = append_ifd(
            &mut buf,
            &[
                t_long(256, w, false),
                t_long(257, h, false),
                t_short(258, 12, false),
                t_short(259, 1, false),
                t_longs(273, &offs, false),
                t_long(278, 2, false),
                t_longs(279, &cnts, false),
                t_long(34665, exif_off, false),
            ],
            false,
            0,
        );
        set_u32(&mut buf, 4, ifd0_off, false);

        let full_src = MeteredSource::new(SliceSource::new(&buf));
        let dec = decode_camera_raw_source(&full_src, &budget).unwrap();
        assert_eq!(dec.mosaic.samples, full);
        assert_eq!(dec.metadata.serial_number.as_deref(), Some("OM1TEST"));
        assert_eq!(dec.metadata.black_level, Some([254.0, 254.0, 254.0, 254.0]));
        assert_eq!(dec.metadata.default_crop, Some([2, 1, 20, 6]));
        let wb = dec.metadata.as_shot_neutral.unwrap();
        assert!((wb[0] - 0.5).abs() < 1e-6 && (wb[2] - (256.0 / 384.0)).abs() < 1e-6);

        let roi_src = MeteredSource::new(SliceSource::new(&buf));
        let roi = decode_camera_raw_roi_source(&roi_src, (3, 1, 10, 2), &budget).unwrap();
        assert_roi_matches(&full, w, &roi, (3, 1, 10, 2));
        assert_eq!(roi.capabilities.min_working_set_bytes, 10 * 2 * 2);
        assert!(roi_src.meter().bytes_read() < full_src.meter().bytes_read());

        let par = decode_camera_raw_source_with_bands(
            &SliceSource::new(&buf),
            &budget,
            true,
            4,
            Some(&scoped_exec),
        )
        .unwrap();
        assert_eq!(par.mosaic.samples, full);

        // Non-seekable source must never dispatch concurrent reads into `exec_fn`.
        let forbid_exec = |_: &mut [&mut [u16]], _: &RawBandTask<'_>| {
            panic!("non-seekable ORF source must not invoke parallel executor")
        };
        let _ = decode_camera_raw_source_with_bands(
            &StreamSource::new(Cursor::new(&buf)),
            &budget,
            true,
            4,
            Some(&forbid_exec),
        );

        let dng = orf_to_dng(&buf, &budget).unwrap();
        assert_eq!(decode_dng(&dng, &budget).unwrap().mosaic.samples, full);
        let dng2 = orf_to_dng_with_options(&buf, &DngWriteOptions::default(), &budget).unwrap();
        assert_eq!(decode_dng(&dng2, &budget).unwrap().mosaic.samples, full);
        assert!(rw2_to_dng(&buf, &budget).is_err());
    }

    // 2. RW2 V8: 2D-tiled 12/14/16-bit Huffman (incl. len=13..=16 long codes) + 2x2 DPCM,
    //    seekable tile-skipping ROI, parallel parity, rw2_to_dng, and adversarial rejections.
    {
        let huff_code = |sym: usize| -> (u8, u16) {
            if sym < 15 {
                let l = (sym + 1) as u8;
                (l, ((1u32 << l) - 2) as u16)
            } else if sym == 15 {
                (16, 0xFFFE)
            } else {
                (16, 0xFFFF)
            }
        };
        let enc_tile =
            |img: &[u16], sw: u32, tx: u32, ty: u32, tw: u32, th: u32| -> (Vec<u8>, u32) {
                let mut bw = MsbBitWriter::new(false);
                let mut nbits = 0u32;
                let mut col0 = [0i32; 4];
                for ry in (0..th).step_by(2) {
                    let mut pred = col0;
                    for cx in (0..tw).step_by(2) {
                        let vals = [
                            i32::from(img[((ty + ry) * sw + tx + cx) as usize]),
                            i32::from(img[((ty + ry + 1) * sw + tx + cx) as usize]),
                            i32::from(img[((ty + ry) * sw + tx + cx + 1) as usize]),
                            i32::from(img[((ty + ry + 1) * sw + tx + cx + 1) as usize]),
                        ];
                        for k in 0..4 {
                            let d = vals[k] - pred[k];
                            pred[k] = vals[k];
                            let sym = if d == 0 {
                                0usize
                            } else {
                                (32 - d.unsigned_abs().leading_zeros()) as usize
                            };
                            let (l, c) = huff_code(sym);
                            bw.write_bits(u32::from(c), l);
                            nbits += u32::from(l);
                            if sym > 0 {
                                let v = if d < 0 { d + ((1i32 << sym) - 1) } else { d };
                                bw.write_bits(v as u32, sym as u8);
                                nbits += sym as u32;
                            }
                        }
                        if cx == 0 {
                            col0 = pred;
                        }
                    }
                }
                let mut bytes = bw.finish(true);
                for b in &mut bytes {
                    *b = b.reverse_bits();
                }
                (bytes, nbits)
            };
        let build_v8 = |bits: u8,
                        sw: u32,
                        sh: u32,
                        huff_blob: &[u8],
                        rects: &[(u16, u16, u16, u16)],
                        tiles: &[(Vec<u8>, u32)]|
         -> Vec<u8> {
            let mut buf = b"IIU\x00\x00\x00\x00\x00".to_vec();
            let n = rects.len() as u16;
            let mut offs = n.to_le_bytes().to_vec();
            let mut origs = n.to_le_bytes().to_vec();
            let mut bcnts = n.to_le_bytes().to_vec();
            let mut ws = n.to_le_bytes().to_vec();
            let mut hs = n.to_le_bytes().to_vec();
            for (&(x, y, tw, th), (data, bc)) in rects.iter().zip(tiles.iter()) {
                offs.extend_from_slice(&(buf.len() as u32).to_le_bytes());
                origs.extend_from_slice(&x.to_le_bytes());
                origs.extend_from_slice(&y.to_le_bytes());
                bcnts.extend_from_slice(&bc.to_le_bytes());
                ws.extend_from_slice(&tw.to_le_bytes());
                hs.extend_from_slice(&th.to_le_bytes());
                buf.extend_from_slice(data);
            }
            let (ifd0, _) = append_ifd(
                &mut buf,
                &[
                    t_short(0x0002, sw as u16, false),
                    t_short(0x0003, sh as u16, false),
                    t_short(0x000A, u16::from(bits), false),
                    t_short(0x002D, 8, false),
                    t_undef(0x0040, huff_blob),
                    t_undef(0x0044, &offs),
                    t_undef(0x0045, &origs),
                    t_undef(0x0046, &bcnts),
                    t_undef(0x0047, &ws),
                    t_undef(0x0048, &hs),
                ],
                false,
                0,
            );
            set_u32(&mut buf, 4, ifd0, false);
            buf
        };

        let (sw, sh) = (32u32, 32u32);
        let rects = [
            (0, 0, 16, 16),
            (16, 0, 16, 16),
            (0, 16, 16, 16),
            (16, 16, 16, 16),
        ];
        for bits in [12u8, 14, 16] {
            let max_v = ((1u32 << bits) - 1) as u16;
            let mut img: Vec<u16> = (0..(sw * sh))
                .map(|i| ((i * 1999 + 37) % (u32::from(max_v) + 1)) as u16)
                .collect();
            img[0] = max_v; // forces sym == bits (long-code path for 12/14/16)
            img[2] = 0;
            let mut huff = 17u16.to_le_bytes().to_vec();
            for s in 0..17 {
                let (l, c) = huff_code(s);
                huff.extend_from_slice(&u16::from(l).to_le_bytes());
                huff.extend_from_slice(&c.to_le_bytes());
            }
            let tiles: Vec<_> = rects
                .iter()
                .map(|&(x, y, tw, th)| {
                    enc_tile(
                        &img,
                        sw,
                        u32::from(x),
                        u32::from(y),
                        u32::from(tw),
                        u32::from(th),
                    )
                })
                .collect();
            let rw2 = build_v8(bits, sw, sh, &huff, &rects, &tiles);

            let full_src = MeteredSource::new(SliceSource::new(&rw2));
            let dec = decode_camera_raw_source(&full_src, &budget).unwrap();
            assert_eq!(dec.mosaic.samples, img, "V8 {bits}-bit");

            let roi_src = MeteredSource::new(SliceSource::new(&rw2));
            let roi = decode_camera_raw_roi_source(&roi_src, (1, 3, 9, 7), &budget).unwrap();
            assert_roi_matches(&img, sw, &roi, (1, 3, 9, 7));
            assert_eq!(roi.capabilities.min_working_set_bytes, 9 * 7 * 2);
            assert!(roi_src.meter().bytes_read() < full_src.meter().bytes_read());

            let par = decode_camera_raw_source_with_bands(
                &SliceSource::new(&rw2),
                &budget,
                true,
                4,
                Some(&scoped_exec),
            )
            .unwrap();
            assert_eq!(par.mosaic.samples, img);

            let forbid_exec = |_: &mut [&mut [u16]], _: &RawBandTask<'_>| {
                panic!("non-seekable RW2 V8 source must not invoke parallel executor")
            };
            let _ = decode_camera_raw_source_with_bands(
                &StreamSource::new(Cursor::new(&rw2)),
                &budget,
                true,
                4,
                Some(&forbid_exec),
            );

            if bits == 16 {
                let dng = rw2_to_dng(&rw2, &budget).unwrap();
                assert_eq!(decode_dng(&dng, &budget).unwrap().mosaic.samples, img);
                let dng2 =
                    rw2_to_dng_with_options(&rw2, &DngWriteOptions::default(), &budget).unwrap();
                assert_eq!(decode_dng(&dng2, &budget).unwrap().mosaic.samples, img);
                assert!(orf_to_dng(&rw2, &budget).is_err());

                // Adversarial V8: prefix collision, len=17, overlap, incomplete, bad bit count, odd dim.
                let mut coll = huff.clone();
                coll[6..10].copy_from_slice(&[1, 0, 0, 0]);
                assert!(
                    decode_camera_raw(&build_v8(16, sw, sh, &coll, &rects, &tiles), &budget)
                        .is_err()
                );
                let mut bad_len = huff.clone();
                bad_len[2..4].copy_from_slice(&17u16.to_le_bytes());
                assert!(
                    decode_camera_raw(&build_v8(16, sw, sh, &bad_len, &rects, &tiles), &budget)
                        .is_err()
                );
                let mut ov = rects;
                ov[1] = (0, 0, 16, 16);
                assert!(
                    decode_camera_raw(&build_v8(16, sw, sh, &huff, &ov, &tiles), &budget).is_err()
                );
                assert!(
                    decode_camera_raw(
                        &build_v8(16, sw, sh, &huff, &rects[..3], &tiles[..3]),
                        &budget
                    )
                    .is_err()
                );
                let mut bad_bc = tiles.clone();
                bad_bc[0].1 -= 1;
                assert!(
                    decode_camera_raw(&build_v8(16, sw, sh, &huff, &rects, &bad_bc), &budget)
                        .is_err()
                );
                assert!(
                    decode_camera_raw(&build_v8(16, 31, sh, &huff, &rects, &tiles), &budget)
                        .is_err()
                );
            }
        }
    }

    // 3. RAF: lossy RAFCompression=3 X-Trans (version=0 + q_table) & adversarial rejections.
    {
        let xp = XTransPattern::STANDARD;
        let (w, h) = (12u32, 12u32);
        let px = make_ramp(w, h, 14, 0x7292);
        let ll = encode_fuji_0x4953_strip(&px, (w, h, 6), 14, CfaPattern::XTrans6x6, Some(xp), 0);
        // 16B header + 2*4B block sizes padded to 16B = 32B; insert 2 * 16B q_table (q=0).
        let mut lossy = ll[..32].to_vec();
        lossy[2] = 0;
        lossy.extend_from_slice(&[0u8; 32]);
        lossy.extend_from_slice(&ll[32..]);
        let mk_x = |comp: u32, cfa: &[u8]| {
            build_raf(RafSpec {
                model: "X-S10",
                compression: comp,
                jpeg: &[],
                tlvs: &[
                    (0x0100, raf_hw(h as u16, w as u16)),
                    (0x0131, raf_xtrans_tlv(xp)),
                ],
                cfa,
                pad_before_cfa: 0,
            })
        };
        let raf_l = mk_x(3, &lossy);
        let dec = decode_camera_raw(&raf_l, &budget).unwrap();
        assert_eq!(dec.metadata.compression, 3);
        assert_eq!(dec.mosaic.samples, px);
        assert_eq!(
            decode_dng(&raf_to_dng(&raf_l, &budget).unwrap(), &budget)
                .unwrap()
                .mosaic
                .samples,
            px
        );
        // Non-zero q_table alignment padding, truncated q_table, version=1 mismatch, comp=4.
        let mut bad_pad = lossy.clone();
        bad_pad[32 + 2] = 1;
        assert!(decode_camera_raw(&mk_x(3, &bad_pad), &budget).is_err());
        assert!(decode_camera_raw(&mk_x(3, &lossy[..48]), &budget).is_err());
        assert!(matches!(
            decode_camera_raw(&mk_x(3, &ll), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        assert!(decode_camera_raw(&mk_x(4, &lossy), &budget).is_err());
        // 8-bit qv > max_q (127) rejected.
        let px8: Vec<u16> = px.iter().map(|v| v & 0xFF).collect();
        let ll8 = encode_fuji_0x4953_strip(&px8, (w, h, 6), 8, CfaPattern::XTrans6x6, Some(xp), 0);
        let mut bad_q8 = ll8[..32].to_vec();
        bad_q8[2] = 0;
        let mut qt8 = [0u8; 32];
        qt8[0] = 200;
        bad_q8.extend_from_slice(&qt8);
        bad_q8.extend_from_slice(&ll8[32..]);
        assert!(decode_camera_raw(&mk_x(3, &bad_q8), &budget).is_err());
        // Lossy RAFCompression=3 on 2x2 Bayer returns UnsupportedFeature.
        let mut bay = encode_fuji_0x4953_strip(&px, (w, h, 4), 14, CfaPattern::Rggb, None, 0);
        bay[2] = 0;
        let raf_bay = build_raf(RafSpec {
            model: "GFX",
            compression: 3,
            jpeg: &[],
            tlvs: &[(0x0100, raf_hw(h as u16, w as u16))],
            cfa: &bay,
            pad_before_cfa: 0,
        });
        assert!(matches!(
            decode_camera_raw(&raf_bay, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // 4. ARW: inline-only SR2SubIFD omitting trailing 4-byte next_ifd accepted when all tags
    //    fit inline (<= 4 bytes), rejected when an entry claims payload_bytes > 4.
    {
        let payload = build_arw2_payload(32, 2, 0x5232);
        let mk_arw = |entry: [u8; 12]| {
            let mut buf = b"II*\x00\x00\x00\x00\x00".to_vec();
            let strip_off = buf.len() as u32;
            buf.extend_from_slice(&payload);
            let sr2_off = buf.len() as u32;
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&entry); // 2 + 12 = 14 bytes, no next_ifd trailer
            build_arw_with_ifd0_extra(
                &mut buf,
                32,
                2,
                strip_off,
                payload.len() as u32,
                &[t_long(0x7200, sr2_off, false), t_long(0x7201, 14, false)],
            );
            buf
        };
        // Inline SHORT[1] tag 0x7000 = 2 (ARW2 compressed, payload_bytes = 2) succeeds,
        // and 0x7000 = 6 (ARW6) returns UnsupportedFeature, proving the tag was parsed.
        let ok_entry = [0x00, 0x70, 3, 0, 1, 0, 0, 0, 2, 0, 0, 0];
        decode_camera_raw(&mk_arw(ok_entry), &budget).unwrap();
        let arw6_entry = [0x00, 0x70, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0];
        assert!(matches!(
            decode_camera_raw(&mk_arw(arw6_entry), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        // Out-of-line SHORT[4] tag 0x7310 pointing inside the padded trailer (payload_bytes = 8).
        let ool_off = (8 + payload.len() as u32 + 10).to_le_bytes();
        let bad_entry = [
            0x10, 0x73, 3, 0, 4, 0, 0, 0, ool_off[0], ool_off[1], ool_off[2], ool_off[3],
        ];
        assert!(decode_camera_raw(&mk_arw(bad_entry), &budget).is_err());
    }
}

#[test]
fn arw_ilce_1m2_creative_look_matrix_white_level_and_display_curve() {
    let budget = ResourceBudget::default();
    let t_slongs = |id: u16, vals: &[i32]| Tag {
        id,
        ftype: 9, // SLONG
        count: vals.len() as u32,
        bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    // 16-bit uncompressed 14-bit RGGB mosaic (8x8) with uniform WB-normalized color.
    let build_ilce_1m2 = |r_wb: f32,
                          g_wb: f32,
                          b_wb: f32,
                          sub_white: Option<u16>,
                          extra_sub: &[Tag],
                          sr2_tags: &[Tag]|
     -> Vec<u8> {
        let (w, h) = (8u32, 8u32);
        let blk = 512.0f32;
        let span = 15360.0f32 - blk;
        // WB_RGGB = [1920, 1024, 1024, 1844]
        let to_dn = |wb_v: f32, gain: f32| -> u16 {
            (blk + (wb_v / gain) * span).round().clamp(0.0, 16383.0) as u16
        };
        let r_dn = to_dn(r_wb, 1920.0 / 1024.0);
        let g_dn = to_dn(g_wb, 1.0);
        let b_dn = to_dn(b_wb, 1844.0 / 1024.0);
        let mut payload = Vec::with_capacity((w * h * 2) as usize);
        for y in 0..h {
            for x in 0..w {
                let dn = match (y & 1, x & 1) {
                    (0, 0) => r_dn,
                    (1, 1) => b_dn,
                    _ => g_dn,
                };
                payload.extend_from_slice(&dn.to_le_bytes());
            }
        }
        let mut buf = new_tiff_header(false, 42);
        let strip_off = buf.len() as u32;
        buf.extend_from_slice(&payload);
        let key = 0x4433_2211u32;
        let (sr2_off, sr2_len) = append_encrypted_sr2_ifd(&mut buf, sr2_tags, Some(key), false);
        let (priv_off, _) = append_ifd(
            &mut buf,
            &[
                t_long(0x7200, sr2_off, false),
                t_long(0x7201, sr2_len, false),
                t_undef(0x7221, &key.to_le_bytes()),
            ],
            false,
            0,
        );
        let mut sub = vec![
            t_long(254, 0, false),
            t_long(256, w, false),
            t_long(257, h, false),
            t_short(258, 14, false),
            t_short(259, 1, false),
            t_short(262, 32803, false),
            t_long(273, strip_off, false),
            t_long(278, h, false),
            t_long(279, payload.len() as u32, false),
            t_shorts(0x7310, &[512, 512, 512, 512], false),
            t_sshorts(0x7313, &[1920, 1024, 1024, 1844], false),
        ];
        if let Some(sw) = sub_white {
            sub.push(t_short(50717, sw, false));
        }
        sub.extend_from_slice(extra_sub);
        let (sub_off, _) = append_ifd(&mut buf, &sub, false, 0);
        let (ifd0_off, _) = append_ifd(
            &mut buf,
            &[
                t_ascii(271, "SONY"),
                t_ascii(272, "ILCE-1M2"),
                t_long(330, sub_off, false),
                t_bytes(0xC634, &priv_off.to_le_bytes()),
            ],
            false,
            0,
        );
        set_u32(&mut buf, 4, ifd0_off, false);
        buf
    };

    // Synthetic Sony-style 0x7805/0x7806 display tone curve (x in 0..2^21, y sRGB in 0..261892):
    // gentle toe, ~+1.3 EV midtone lift at 0.125 (0.5886 sRGB -> ~0.30 lin), smooth shoulder at 0.75.
    let curve_x = [
        0, 16_384, 65_536, 131_072, 393_216, 786_432, 1_048_576, 2_097_120,
    ];
    let curve_y = [
        0, 33_364, 101_400, 154_162, 230_828, 256_360, 261_892, 261_892,
    ];
    let std_sr2 = vec![
        t_ascii(0x7770, "Standard"),
        // Creative-Look RGB matrix (must NOT be promoted to DNG XYZ->cam ColorMatrix1).
        t_sshorts(
            0x7800,
            &[1080, -32, -24, 137, 990, -103, 189, -32, 867],
            false,
        ),
        t_shorts(0x787F, &[15360, 15360, 15360], false),
        t_slongs(0x7805, &curve_x),
        t_slongs(0x7806, &curve_y),
    ];

    // 1. Midtone neutral: 0x7800 suppressed, 0x787F overrides 16383 ceiling, curve lifts ~+1.3 EV.
    let mid_arw = build_ilce_1m2(0.125, 0.125, 0.125, Some(16383), &[], &std_sr2);
    let mid_raw = decode_camera_raw(&mid_arw, &budget).unwrap();
    assert_eq!(mid_raw.metadata.color_matrix_1, None);
    assert_eq!(mid_raw.metadata.white_level, Some([15360.0; 4]));
    let lut = mid_raw.metadata.contrast_curve.as_ref().unwrap();
    assert_eq!(lut.len(), libimg::raw::SONY_DISPLAY_CURVE_LUT_LEN);
    assert_eq!(lut[0], 0);
    assert_eq!(lut[1024], 65535);
    assert!(lut.windows(2).all(|w| w[0] <= w[1]));
    let mid_px = facade_decode_camera_raw(&mid_arw, &budget)
        .unwrap()
        .to_rgba_f32()
        .unwrap()[4 * 8 + 4];
    assert!(
        mid_px[1] > 0.27 && mid_px[1] < 0.34,
        "expected ~0.30 lifted midtone, got {mid_px:?}"
    );
    assert!((mid_px[0] - mid_px[1]).abs() < 0.005 && (mid_px[2] - mid_px[1]).abs() < 0.005);
    assert_facade_parity(
        "arw_ilce_1m2_mid",
        &mid_arw,
        ContainerKind::Tiff,
        8,
        8,
        &budget,
    );

    // 2. Highlight neutral (0.75) stays smoothly unclipped (< 0.98) instead of clipping to 1.0.
    let hi_arw = build_ilce_1m2(0.75, 0.75, 0.75, Some(16383), &[], &std_sr2);
    let hi_px = facade_decode_camera_raw(&hi_arw, &budget)
        .unwrap()
        .to_rgba_f32()
        .unwrap()[4 * 8 + 4];
    assert!(
        hi_px[1] > 0.90 && hi_px[1] < 0.98,
        "expected smooth unclipped highlight shoulder, got {hi_px:?}"
    );

    // 3. Color fidelity: orange-red keeps positive green (not crushed crimson),
    //    and navy stays blue (B well above G, R not crushed to 0).
    let orange_arw = build_ilce_1m2(0.30, 0.08, 0.04, Some(16383), &[], &std_sr2);
    let orange_px = facade_decode_camera_raw(&orange_arw, &budget)
        .unwrap()
        .to_rgba_f32()
        .unwrap()[4 * 8 + 4];
    assert!(
        orange_px[0] > orange_px[1] && orange_px[1] > 0.08 && orange_px[1] > orange_px[2],
        "orange-red should retain green channel, got {orange_px:?}"
    );
    let navy_arw = build_ilce_1m2(0.05, 0.06, 0.10, Some(16383), &[], &std_sr2);
    let navy_px = facade_decode_camera_raw(&navy_arw, &budget)
        .unwrap()
        .to_rgba_f32()
        .unwrap()[4 * 8 + 4];
    assert!(
        navy_px[2] > navy_px[1] * 2.0 && navy_px[0] > 0.04,
        "navy should stay blue rather than shifting teal, got {navy_px:?}"
    );

    // 4. Explicit DNG ColorMatrix1 (50721) still wins over Creative-Look suppression.
    let explicit_cm = t_srationals(
        50721,
        &[
            (1, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (1, 1),
            (0, 1),
            (0, 1),
            (0, 1),
            (1, 1),
        ],
        false,
    );
    let cm_arw = build_ilce_1m2(0.1, 0.1, 0.1, Some(16383), &[explicit_cm], &std_sr2);
    assert_eq!(
        decode_camera_raw(&cm_arw, &budget)
            .unwrap()
            .metadata
            .color_matrix_1,
        Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    );

    // 5. WhiteLevel precedence: non-ceiling 50717 wins; invalid 0x787F <= black_level ignored.
    let custom_wl = build_ilce_1m2(0.1, 0.1, 0.1, Some(14000), &[], &std_sr2);
    assert_eq!(
        decode_camera_raw(&custom_wl, &budget)
            .unwrap()
            .metadata
            .white_level,
        Some([14000.0; 4])
    );
    let bad_wl = build_ilce_1m2(
        0.1,
        0.1,
        0.1,
        Some(16383),
        &[],
        &[t_shorts(0x787F, &[256, 256, 256], false)],
    );
    assert_eq!(
        decode_camera_raw(&bad_wl, &budget)
            .unwrap()
            .metadata
            .white_level,
        Some([16383.0; 4])
    );

    // 6. Malformed 0x7805/0x7806 curves are ignored cleanly without failing decode.
    let bad_curves: [(&[i32], &[i32]); 6] = [
        (&[0, 1_048_576], &[0, 100, 200]), // mismatched count
        (&[0, 500_000, 500_000, 1_048_576], &[0, 1, 2, 3]), // non-strict x
        (&[0, 500_000, 1_048_576], &[0, 200, 100]), // decreasing y
        (&[0, 1_048_576], &[0, 0]),        // y_max == 0
        (&[0, 524_288], &[0, 261_892]),    // x_last < 2^20
        (&[0, 1_048_576, 2_097_152], &[0, 100, 1000]), // y_at_unit < 0.5 * y_max
    ];
    for (bx, by) in bad_curves {
        let bad = build_ilce_1m2(
            0.1,
            0.1,
            0.1,
            Some(16383),
            &[],
            &[t_slongs(0x7805, bx), t_slongs(0x7806, by)],
        );
        let dec = decode_camera_raw(&bad, &budget).unwrap();
        assert!(dec.metadata.contrast_curve.is_none(), "bx={bx:?} by={by:?}");
    }
}
