//! Clean-room TIFF 6.0 strip/tile compression codecs (Uncompressed, MSB-first early-change
//! LZW, zlib/Deflate via `libimg_io::deflate`, PackBits), predictors (`1`/`2`/`3`),
//! endianness normalization, and `WhiteIsZero` inversion.

use std::io::{self, Write};

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_io::deflate::{CompressionLevel, DeflateError, Encoder, decompress_zlib_into};

const LZW_CLEAR: u16 = 256;
const LZW_EOI: u16 = 257;
const LZW_FIRST: u16 = 258;
const LZW_INIT_BITS: u32 = 9;
const LZW_MAX_BITS: u32 = 12;
const LZW_TABLE_SIZE: usize = 1 << LZW_MAX_BITS;
/// TIFF 6.0 §13: emit `ClearCode` before filling entry 4094/4095 so every decoder stays in sync.
const LZW_ENCODE_CLEAR_AT: u16 = 4094;
pub(super) const LZW_HASH_SLOTS: usize = 8192;
const LZW_HASH_MASK: usize = LZW_HASH_SLOTS - 1;

const DEFLATE_CHUNK_BYTES: usize = 64 * 1024;
const IO_BUF_BYTES: usize = 4096;

/// Supported TIFF `Compression` tag (`259`) values for decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DecodeCompression {
    Uncompressed,
    Lzw,
    Deflate,
    PackBits,
}

impl DecodeCompression {
    pub(super) fn from_tag(code: u32) -> ImgResult<Self> {
        match code {
            1 => Ok(Self::Uncompressed),
            5 => Ok(Self::Lzw),
            // 8 = Adobe/standard Deflate, 32946 = legacy OldDeflate (both RFC 1950 zlib).
            8 | 32946 => Ok(Self::Deflate),
            32773 => Ok(Self::PackBits),
            other => Err(ImgError::unsupported(
                format!("unsupported TIFF compression method {other}"),
                None,
            )),
        }
    }
}

/// Supported TIFF `Predictor` tag (`317`) values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TiffPredictor {
    None,
    Horizontal,
    FloatingPoint,
}

impl TiffPredictor {
    pub(super) fn from_tag(code: u16, bits_per_sample: u16) -> ImgResult<Self> {
        match code {
            1 => Ok(Self::None),
            2 => match bits_per_sample {
                8 | 16 | 32 => Ok(Self::Horizontal),
                other => Err(ImgError::unsupported(
                    format!("TIFF horizontal predictor is unsupported for {other}-bit samples"),
                    None,
                )),
            },
            3 => match bits_per_sample {
                32 => Ok(Self::FloatingPoint),
                other => Err(ImgError::unsupported(
                    format!("TIFF floating-point predictor is unsupported for {other}-bit samples"),
                    None,
                )),
            },
            other => Err(ImgError::unsupported(
                format!("unsupported TIFF predictor {other}"),
                None,
            )),
        }
    }
}

/// Geometry and sample encoding of a single decompressed strip or tile buffer.
#[derive(Debug, Clone, Copy)]
pub(super) struct ChunkLayout {
    pub row_width: usize,
    pub rows: usize,
    /// Samples per pixel within this chunk (`samples_per_pixel` for chunky, `1` for planar).
    pub stride_samples: usize,
    pub bits_per_sample: u16,
    pub predictor: TiffPredictor,
    pub big_endian: bool,
}

/// Decompress a single TIFF strip/tile payload from `src` into `out` (exact expected length).
pub(super) fn decompress_chunk(
    compression: DecodeCompression,
    src: &[u8],
    out: &mut [u8],
    offset: u64,
) -> ImgResult<()> {
    match compression {
        DecodeCompression::Uncompressed => {
            if src.len() < out.len() {
                return Err(ImgError::malformed_bounds(
                    "TIFF uncompressed chunk shorter than expected",
                    Some(offset),
                    out.len() as u64,
                    src.len() as u64,
                ));
            }
            out.copy_from_slice(&src[..out.len()]);
            Ok(())
        }
        DecodeCompression::Lzw => decode_lzw_msb(src, out, offset),
        DecodeCompression::Deflate => decode_deflate(src, out, offset),
        DecodeCompression::PackBits => decode_packbits(src, out, offset),
    }
}

/// Decode a TIFF 6.0 §13 MSB-first LZW stream with early code-width switching into `out`.
///
/// Uses an offset/length dictionary pointing directly into already-emitted bytes of `out`.
fn decode_lzw_msb(src: &[u8], out: &mut [u8], offset: u64) -> ImgResult<()> {
    let out_len = out.len();
    let mut entry_off = [0usize; LZW_TABLE_SIZE];
    let mut entry_len = [0u16; LZW_TABLE_SIZE];

    let mut code_size = LZW_INIT_BITS;
    let mut code_mask = (1u64 << code_size) - 1;
    let mut next_code = LZW_FIRST;
    let mut prev_pos = 0usize;
    let mut prev_len = 0u16;
    let mut out_pos = 0usize;

    let mut in_pos = 0usize;
    let mut bit_buf = 0u64;
    let mut bit_count = 0u32;

    loop {
        if bit_count < code_size {
            if bit_count <= 32 && src.len() - in_pos >= 4 {
                let b = &src[in_pos..in_pos + 4];
                let word = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                bit_buf = (bit_buf << 32) | u64::from(word);
                bit_count += 32;
                in_pos += 4;
            }
            while bit_count <= 56 && in_pos < src.len() {
                bit_buf = (bit_buf << 8) | u64::from(src[in_pos]);
                bit_count += 8;
                in_pos += 1;
            }
            if bit_count < code_size {
                break;
            }
        }

        bit_count -= code_size;
        let code = ((bit_buf >> bit_count) & code_mask) as u16;

        if code == LZW_CLEAR {
            code_size = LZW_INIT_BITS;
            code_mask = (1u64 << code_size) - 1;
            next_code = LZW_FIRST;
            prev_len = 0;
            continue;
        }
        if code == LZW_EOI {
            break;
        }
        if out_pos == out_len {
            if code > next_code || (code == next_code && prev_len == 0) {
                return Err(ImgError::malformed(
                    format!("invalid TIFF LZW code {code} (table size {next_code})"),
                    Some(offset.saturating_add(in_pos as u64)),
                ));
            }
            return Err(ImgError::malformed_bounds(
                "TIFF LZW chunk exceeds expected byte length",
                Some(offset.saturating_add(in_pos as u64)),
                out_len as u64,
                (out_len as u64).saturating_add(1),
            ));
        }

        let cur_pos = out_pos;
        let emitted_len: u16 = if code < LZW_CLEAR {
            out[out_pos] = code as u8;
            out_pos += 1;
            1
        } else if code < next_code {
            let idx = usize::from(code);
            let off = entry_off[idx];
            let len = usize::from(entry_len[idx]);
            let rem = out_len - out_pos;
            if len > rem {
                return Err(ImgError::malformed_bounds(
                    "TIFF LZW chunk exceeds expected byte length",
                    Some(offset.saturating_add(in_pos as u64)),
                    out_len as u64,
                    (out_pos as u64).saturating_add(len as u64),
                ));
            }
            if len <= 8 && rem >= 8 && off + 8 <= out_pos {
                let (head, tail) = out.split_at_mut(out_pos);
                tail[..8].copy_from_slice(&head[off..off + 8]);
            } else {
                out.copy_within(off..off + len, out_pos);
            }
            out_pos += len;
            entry_len[idx]
        } else if code == next_code && prev_len > 0 {
            let plen = usize::from(prev_len);
            let rem = out_len - out_pos;
            if plen >= rem {
                return Err(ImgError::malformed_bounds(
                    "TIFF LZW chunk exceeds expected byte length",
                    Some(offset.saturating_add(in_pos as u64)),
                    out_len as u64,
                    (out_pos as u64).saturating_add((plen + 1) as u64),
                ));
            }
            let first = out[prev_pos];
            out.copy_within(prev_pos..prev_pos + plen, out_pos);
            out[out_pos + plen] = first;
            out_pos += plen + 1;
            prev_len + 1
        } else {
            return Err(ImgError::malformed(
                format!("invalid TIFF LZW code {code} (table size {next_code})"),
                Some(offset.saturating_add(in_pos as u64)),
            ));
        };

        if prev_len > 0 && usize::from(next_code) < LZW_TABLE_SIZE {
            let slot = usize::from(next_code);
            entry_off[slot] = prev_pos;
            entry_len[slot] = prev_len + 1;
            next_code += 1;
            // TIFF 6.0 §13 early change: widen at 511, 1023, 2047 (right after adding 510,
            // 1022, 2046), matching the encoder widening after adding 511, 1023, 2047.
            if u32::from(next_code) + 1 == (1u32 << code_size) && code_size < LZW_MAX_BITS {
                code_size += 1;
                code_mask = (1u64 << code_size) - 1;
            }
        }

        prev_pos = cur_pos;
        prev_len = emitted_len;
    }

    if out_pos < out_len {
        return Err(ImgError::malformed_bounds(
            "TIFF LZW chunk shorter than expected",
            Some(offset.saturating_add(in_pos as u64)),
            out_len as u64,
            out_pos as u64,
        ));
    }
    Ok(())
}

struct MsbBitWriter<'a, W> {
    out: &'a mut W,
    buf: [u8; IO_BUF_BYTES],
    buf_len: usize,
    bit_buf: u32,
    bit_count: u32,
    written: u64,
}

impl<'a, W: Write> MsbBitWriter<'a, W> {
    fn new(out: &'a mut W) -> Self {
        Self {
            out,
            buf: [0u8; IO_BUF_BYTES],
            buf_len: 0,
            bit_buf: 0,
            bit_count: 0,
            written: 0,
        }
    }

    #[inline]
    fn flush_buf(&mut self) -> io::Result<()> {
        if self.buf_len > 0 {
            self.out.write_all(&self.buf[..self.buf_len])?;
            self.written += self.buf_len as u64;
            self.buf_len = 0;
        }
        Ok(())
    }

    #[inline]
    fn write_code(&mut self, code: u16, code_size: u32) -> io::Result<()> {
        self.bit_buf = (self.bit_buf << code_size) | u32::from(code);
        self.bit_count += code_size;
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            self.buf[self.buf_len] = (self.bit_buf >> self.bit_count) as u8;
            self.buf_len += 1;
            if self.buf_len == IO_BUF_BYTES {
                self.flush_buf()?;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> io::Result<u64> {
        if self.bit_count > 0 {
            self.buf[self.buf_len] = (self.bit_buf << (8 - self.bit_count)) as u8;
            self.buf_len += 1;
        }
        self.flush_buf()?;
        Ok(self.written)
    }
}

#[inline]
fn hash_lzw_key(key: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B1) >> 19) as usize & LZW_HASH_MASK
}

/// Encode `src` using TIFF 6.0 §13 MSB-first LZW with early code-width switching.
///
/// Each non-zero slot in `hash` packs `(key << 12) | code`, where `key = (prefix << 8) | byte`
/// and `code >= 258` (so `0` is unambiguously the empty sentinel).
pub(super) fn encode_lzw_msb<W: Write>(
    src: &[u8],
    hash: &mut [u32],
    out: &mut W,
) -> io::Result<u64> {
    let mut code_size = LZW_INIT_BITS;
    let mut next_code = LZW_FIRST;
    hash.fill(0);

    let mut writer = MsbBitWriter::new(out);
    writer.write_code(LZW_CLEAR, code_size)?;

    if let Some((&first, rest)) = src.split_first() {
        let mut prefix = u16::from(first);
        for &byte in rest {
            let key = (u32::from(prefix) << 8) | u32::from(byte);
            let mut slot = hash_lzw_key(key);
            let mut found = None;
            loop {
                let entry = hash[slot];
                if entry == 0 {
                    break;
                }
                if (entry >> 12) == key {
                    found = Some((entry & 0x0FFF) as u16);
                    break;
                }
                slot = (slot + 1) & LZW_HASH_MASK;
            }

            if let Some(code) = found {
                prefix = code;
                continue;
            }

            writer.write_code(prefix, code_size)?;
            hash[slot] = (key << 12) | u32::from(next_code);
            next_code += 1;
            if next_code == LZW_ENCODE_CLEAR_AT {
                writer.write_code(LZW_CLEAR, code_size)?;
                hash.fill(0);
                code_size = LZW_INIT_BITS;
                next_code = LZW_FIRST;
            } else if u32::from(next_code) == (1u32 << code_size) && code_size < LZW_MAX_BITS {
                code_size += 1;
            }
            prefix = u16::from(byte);
        }
        writer.write_code(prefix, code_size)?;
        // Match the decoder's early-change bump after receiving the final `prefix` so
        // `LZW_EOI` is emitted at the exact bit width the decoder expects.
        if u32::from(next_code) + 1 == (1u32 << code_size) && code_size < LZW_MAX_BITS {
            code_size += 1;
        }
    }

    writer.write_code(LZW_EOI, code_size)?;
    writer.finish()
}

fn decode_deflate(src: &[u8], out: &mut [u8], offset: u64) -> ImgResult<()> {
    let written = decompress_zlib_into(src, out).map_err(|err| match err {
        DeflateError::OutputTooLarge => ImgError::malformed_bounds(
            "TIFF Deflate chunk exceeds expected byte length",
            Some(offset),
            out.len() as u64,
            (out.len() as u64).saturating_add(1),
        ),
        other => ImgError::malformed(
            format!("TIFF Deflate decode error: {}", other.as_str()),
            Some(offset),
        ),
    })?;
    if written != out.len() {
        return Err(ImgError::malformed_bounds(
            "TIFF Deflate chunk shorter than expected",
            Some(offset),
            out.len() as u64,
            written as u64,
        ));
    }
    Ok(())
}

/// Encode `src` as RFC 1950 zlib at balanced (`CompressionLevel::Default`) effort, streaming
/// emitted chunks into `out` so output-budget caps fire promptly.
pub(super) fn encode_deflate<W: Write>(src: &[u8], out: &mut W) -> io::Result<u64> {
    let mut enc = Encoder::new_zlib(CompressionLevel::Default);
    let mut written = 0u64;
    for chunk in src.chunks(DEFLATE_CHUNK_BYTES) {
        enc.write(chunk);
        if !enc.output().is_empty() {
            let bytes = enc.take_output();
            out.write_all(&bytes)?;
            written += bytes.len() as u64;
        }
    }
    let tail = enc.finish();
    if !tail.is_empty() {
        out.write_all(&tail)?;
        written += tail.len() as u64;
    }
    Ok(written)
}

/// Decode a TIFF 6.0 §9 PackBits RLE payload into `out`, requiring exact output length.
fn decode_packbits(src: &[u8], out: &mut [u8], offset: u64) -> ImgResult<()> {
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    while in_pos < src.len() {
        let code = src[in_pos] as i8;
        in_pos += 1;
        if code == -128 {
            continue;
        }
        if code >= 0 {
            let len = (code as usize) + 1;
            if src.len() - in_pos < len {
                return Err(ImgError::malformed(
                    "truncated TIFF PackBits literal run",
                    Some(offset.saturating_add(in_pos as u64)),
                ));
            }
            if out.len() - out_pos < len {
                return Err(ImgError::malformed_bounds(
                    "TIFF PackBits chunk exceeds expected byte length",
                    Some(offset.saturating_add(in_pos as u64)),
                    out.len() as u64,
                    (out_pos as u64).saturating_add(len as u64),
                ));
            }
            out[out_pos..out_pos + len].copy_from_slice(&src[in_pos..in_pos + len]);
            in_pos += len;
            out_pos += len;
        } else {
            let len = (1 - i16::from(code)) as usize;
            let Some(&val) = src.get(in_pos) else {
                return Err(ImgError::malformed(
                    "truncated TIFF PackBits repeat run",
                    Some(offset.saturating_add(in_pos as u64)),
                ));
            };
            in_pos += 1;
            if out.len() - out_pos < len {
                return Err(ImgError::malformed_bounds(
                    "TIFF PackBits chunk exceeds expected byte length",
                    Some(offset.saturating_add(in_pos as u64)),
                    out.len() as u64,
                    (out_pos as u64).saturating_add(len as u64),
                ));
            }
            out[out_pos..out_pos + len].fill(val);
            out_pos += len;
        }
    }
    if out_pos != out.len() {
        return Err(ImgError::malformed_bounds(
            "TIFF PackBits chunk shorter than expected",
            Some(offset.saturating_add(in_pos as u64)),
            out.len() as u64,
            out_pos as u64,
        ));
    }
    Ok(())
}

/// Encode a single row/strip using TIFF 6.0 §9 PackBits RLE directly into `out`.
pub(super) fn encode_packbits<W: Write>(src: &[u8], out: &mut W) -> io::Result<u64> {
    let mut i = 0usize;
    let mut written = 0u64;
    let n = src.len();
    while i < n {
        let b = src[i];
        let mut run = 1usize;
        while run < 128 && i + run < n && src[i + run] == b {
            run += 1;
        }
        if run >= 2 {
            let hdr = (1 - run as i16) as i8 as u8;
            out.write_all(&[hdr, b])?;
            written += 2;
            i += run;
            continue;
        }

        let lit_start = i;
        i += 1;
        while i - lit_start < 128 && i < n {
            if i + 2 < n && src[i] == src[i + 1] && src[i] == src[i + 2] {
                break;
            }
            i += 1;
        }
        let lit_len = i - lit_start;
        out.write_all(&[(lit_len - 1) as u8])?;
        out.write_all(&src[lit_start..i])?;
        written += 1 + lit_len as u64;
    }
    Ok(written)
}

#[inline]
fn swap_endian_if_needed(buf: &mut [u8], bits_per_sample: u16, big_endian: bool) {
    if big_endian == cfg!(target_endian = "big") {
        return;
    }
    match bits_per_sample {
        16 => {
            for pair in buf.as_chunks_mut::<2>().0 {
                pair.swap(0, 1);
            }
        }
        32 => {
            for quad in buf.as_chunks_mut::<4>().0 {
                quad.reverse();
            }
        }
        _ => {}
    }
}

/// Undo TIFF predictor (`1`/`2`/`3`) and convert `buf` into native-endian samples in place.
pub(super) fn unpredict_and_fix_endian(
    buf: &mut [u8],
    layout: ChunkLayout,
    row_scratch: &mut Vec<u8>,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    match layout.predictor {
        TiffPredictor::None => {
            swap_endian_if_needed(buf, layout.bits_per_sample, layout.big_endian);
            Ok(())
        }
        TiffPredictor::Horizontal => {
            swap_endian_if_needed(buf, layout.bits_per_sample, layout.big_endian);
            let stride = layout.stride_samples;
            let row_samples = layout.row_width * stride;
            match layout.bits_per_sample {
                8 => {
                    for row in buf.chunks_exact_mut(row_samples).take(layout.rows) {
                        for i in stride..row.len() {
                            row[i] = row[i].wrapping_add(row[i - stride]);
                        }
                    }
                    Ok(())
                }
                16 => {
                    let row_bytes = row_samples * 2;
                    for row in buf.chunks_exact_mut(row_bytes).take(layout.rows) {
                        let samples = row.as_chunks_mut::<2>().0;
                        for i in stride..samples.len() {
                            let prev = u16::from_ne_bytes(samples[i - stride]);
                            let cur = u16::from_ne_bytes(samples[i]);
                            samples[i] = cur.wrapping_add(prev).to_ne_bytes();
                        }
                    }
                    Ok(())
                }
                32 => {
                    let row_bytes = row_samples * 4;
                    for row in buf.chunks_exact_mut(row_bytes).take(layout.rows) {
                        let samples = row.as_chunks_mut::<4>().0;
                        for i in stride..samples.len() {
                            let prev = u32::from_ne_bytes(samples[i - stride]);
                            let cur = u32::from_ne_bytes(samples[i]);
                            samples[i] = cur.wrapping_add(prev).to_ne_bytes();
                        }
                    }
                    Ok(())
                }
                other => Err(ImgError::unsupported(
                    format!("TIFF horizontal predictor is unsupported for {other}-bit samples"),
                    None,
                )),
            }
        }
        TiffPredictor::FloatingPoint => {
            if layout.bits_per_sample != 32 {
                return Err(ImgError::unsupported(
                    format!(
                        "TIFF floating-point predictor is unsupported for {}-bit samples",
                        layout.bits_per_sample
                    ),
                    None,
                ));
            }
            // Adobe Photoshop TIFF Technical Note 3: byte-wise horizontal differencing with
            // stride `stride_samples`, followed by big-endian byte-plane unshuffling
            // (independent of the TIFF container's byte order).
            let stride = layout.stride_samples;
            let row_samples = layout.row_width * stride;
            let row_bytes = row_samples * 4;
            if row_scratch.len() < row_bytes {
                let extra = row_bytes - row_scratch.len();
                if row_bytes > row_scratch.capacity()
                    && row_scratch.try_reserve_exact(extra).is_err()
                {
                    return Err(ImgError::budget_exceeded(
                        BudgetKind::LiveBytes,
                        budget.max_live_bytes,
                        row_bytes as u64,
                    ));
                }
                row_scratch.resize(row_bytes, 0);
            }
            let scratch = &mut row_scratch[..row_bytes];
            for row in buf.chunks_exact_mut(row_bytes).take(layout.rows) {
                for i in stride..row_bytes {
                    row[i] = row[i].wrapping_add(row[i - stride]);
                }
                scratch.copy_from_slice(row);
                let p0 = &scratch[..row_samples];
                let p1 = &scratch[row_samples..2 * row_samples];
                let p2 = &scratch[2 * row_samples..3 * row_samples];
                let p3 = &scratch[3 * row_samples..row_bytes];
                for (s, dst) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *dst = u32::from_be_bytes([p0[s], p1[s], p2[s], p3[s]]).to_ne_bytes();
                }
            }
            Ok(())
        }
    }
}

/// Invert `WhiteIsZero` (`PhotometricInterpretation = 0`) native-endian grayscale samples.
///
/// When `stride_samples == 2` (chunky `GrayAlpha`), only the gray channel is inverted and
/// the alpha channel is left untouched.
pub(super) fn invert_white_is_zero(buf: &mut [u8], bits_per_sample: u16, stride_samples: usize) {
    match (bits_per_sample, stride_samples) {
        (1 | 8 | 16, 1) => {
            for b in buf {
                *b = !*b;
            }
        }
        (32, 1) => {
            for q in buf.as_chunks_mut::<4>().0 {
                let v = f32::from_ne_bytes(*q);
                *q = (1.0 - v).to_ne_bytes();
            }
        }
        (8, 2) => {
            for px in buf.as_chunks_mut::<2>().0 {
                px[0] = !px[0];
            }
        }
        (16, 2) => {
            for px in buf.as_chunks_mut::<4>().0 {
                px[0] = !px[0];
                px[1] = !px[1];
            }
        }
        (32, 2) => {
            for px in buf.as_chunks_mut::<8>().0 {
                let v = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
                px[..4].copy_from_slice(&(1.0 - v).to_ne_bytes());
            }
        }
        _ => {}
    }
}
