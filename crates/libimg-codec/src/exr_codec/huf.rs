//! OpenEXR 16-bit canonical Huffman codec (shared by `PIZ` and `DWAA`/`DWAB`).
//!
//! Wire format:
//! - 20-byte little-endian header: `im`, `iM`, `table_length`, `n_bits`, `reserved`.
//! - Packed MSB-first 6-bit code lengths for symbols `im..=iM` (`iM` is the RLE
//!   pseudo-symbol, up to `65536`), with zero-run codes `59..=62` (`2..=5` zeros)
//!   and `63` + 8-bit count (`6..=261` zeros), padded to a byte boundary.
//! - Canonical codes assigned longest-first (`58` down to `1`):
//!   `base[l] = c; c = (c + count[l]) >> 1`, then ascending symbol order.
//! - MSB-first bitstream of exactly `n_bits` bits; symbol `iM` is followed by an
//!   8-bit repeat count duplicating the immediately preceding decoded symbol.

use libimg_core::{ImgError, ImgResult};

use super::{LiveBudget, try_ensure_cap, try_ensure_len};

const HUF_ENC_SIZE: usize = (1 << 16) + 1;
const HUF_HEADER_BYTES: usize = 20;
const MAX_CODE_LEN: usize = 58;
const SHORT_ZEROCODE_RUN: u32 = 59;
const LONG_ZEROCODE_RUN: u32 = 63;
const SHORTEST_LONG_RUN: u32 = 2 + LONG_ZEROCODE_RUN - SHORT_ZEROCODE_RUN;
const LONGEST_LONG_RUN: u32 = 255 + SHORTEST_LONG_RUN;

const FAST_BITS: usize = 12;
const FAST_SIZE: usize = 1 << FAST_BITS;
/// Marker bit set in `HufDecodeScratch::fast` for empty/long (`> FAST_BITS`)
/// slots and for the `rlc` (`i_max`) pseudo-symbol so the 4x unrolled decode
/// loop can test all four entries with a single bitwise OR.
const FAST_SPECIAL: u32 = 1u32 << 31;

/// Reusable, [`LiveBudget`]-accounted scratch buffers for OpenEXR Huffman decoding.
#[derive(Default)]
pub(super) struct HufDecodeScratch {
    /// Packed `(sym << 8) | len` for active symbols in ascending symbol order.
    active: Vec<u32>,
    /// Active symbols grouped by code length (ascending symbol within each length).
    symbols: Vec<u32>,
    /// Optional 12-bit primary lookup table: `(sym << 8) | len` (with
    /// `FAST_SPECIAL` set on `rlc`), or `FAST_SPECIAL` for
    /// codes longer than `FAST_BITS` (or unassigned prefixes).
    fast: Vec<u32>,
}

/// Reusable scratch buffers for OpenEXR Huffman encoding (`PIZ`).
#[derive(Default)]
pub(super) struct HufEncodeScratch {
    freq: Vec<u32>,
    leaves: Vec<(u32, u32)>,
    internal_freq: Vec<u64>,
    internal_children: Vec<(u32, u32)>,
    depths: Vec<u8>,
    /// Packed `(code << 6) | len` for symbols `0..HUF_ENC_SIZE`.
    codes: Vec<u64>,
}

struct CanonicalTable {
    count: [u32; MAX_CODE_LEN + 1],
    /// Left-justified start of length `l` (or `u64::MAX` when `count[l] == 0`).
    base_lj: [u64; MAX_CODE_LEN + 1],
    /// Left-justified exclusive end of length `l` in `u128` (supports `1 << 64`).
    end_lj: [u128; MAX_CODE_LEN + 1],
    offset: [usize; MAX_CODE_LEN + 1],
    max_len: usize,
    use_fast: bool,
}

#[inline]
fn read_table_bits(
    data: &[u8],
    pos: &mut usize,
    acc: &mut u64,
    bits: &mut u32,
    n: u32,
) -> ImgResult<u32> {
    while *bits < n {
        let Some(&b) = data.get(*pos) else {
            return Err(ImgError::malformed(
                "truncated OpenEXR Huffman code-length table",
                Some(*pos as u64),
            ));
        };
        *pos += 1;
        *acc = (*acc << 8) | u64::from(b);
        *bits += 8;
    }
    *bits -= n;
    Ok(((*acc >> *bits) & ((1u64 << n) - 1)) as u32)
}

/// Peek up to 64 MSB-aligned bits starting at `bit_pos` within `data[..]`
/// (clamped to `n_bits`), zero-padding any bits beyond `n_bits`.
#[inline]
fn peek_64_safe(data: &[u8], bit_pos: u64, n_bits: u64) -> u64 {
    let rem = n_bits.saturating_sub(bit_pos);
    if rem == 0 {
        return 0;
    }
    let byte_pos = (bit_pos >> 3) as usize;
    let bit_off = (bit_pos & 7) as u32;
    let mut val = if let Some(chunk) = data.get(byte_pos..byte_pos + 8) {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(chunk);
        let hi = u64::from_be_bytes(arr) << bit_off;
        if bit_off != 0 {
            let lo = u64::from(data.get(byte_pos + 8).copied().unwrap_or(0));
            hi | (lo >> (8 - bit_off))
        } else {
            hi
        }
    } else {
        let mut arr = [0u8; 8];
        let avail = data.len().saturating_sub(byte_pos).min(8);
        arr[..avail].copy_from_slice(&data[byte_pos..byte_pos + avail]);
        u64::from_be_bytes(arr) << bit_off
    };
    if rem < 64 {
        val &= u64::MAX << (64 - rem as u32);
    }
    val
}

#[inline]
fn decode_slow(
    table: &CanonicalTable,
    symbols: &[u32],
    lj: u64,
    start_len: usize,
    rem_bits: u64,
) -> ImgResult<(u32, u32)> {
    let lj128 = u128::from(lj);
    for len in start_len..=table.max_len {
        if table.count[len] == 0 {
            continue;
        }
        let start = table.base_lj[len];
        if lj >= start {
            if lj128 >= table.end_lj[len] {
                return Err(ImgError::malformed(
                    "invalid OpenEXR Huffman code in bitstream",
                    None,
                ));
            }
            if rem_bits < len as u64 {
                return Err(ImgError::malformed(
                    "truncated OpenEXR Huffman code at end of stream",
                    None,
                ));
            }
            let delta = ((lj - start) >> (64 - len)) as usize;
            let sym = symbols[table.offset[len] + delta];
            return Ok((sym, len as u32));
        }
    }
    Err(ImgError::malformed(
        "unmatched OpenEXR Huffman code in bitstream",
        None,
    ))
}

#[inline]
fn emit_rle(out: &mut [u16], out_pos: &mut usize, repeat: usize) -> ImgResult<()> {
    let pos = *out_pos;
    if pos == 0 {
        return Err(ImgError::malformed(
            "OpenEXR Huffman RLE symbol before first literal",
            None,
        ));
    }
    if out.len() - pos < repeat {
        return Err(ImgError::malformed(
            "OpenEXR Huffman RLE run exceeds output length",
            None,
        ));
    }
    let prev = out[pos - 1];
    out[pos..pos + repeat].fill(prev);
    *out_pos = pos + repeat;
    Ok(())
}

/// Decompress an OpenEXR Huffman stream into `out`, validating exact bit
/// consumption and exact output symbol count.
pub(super) fn huf_decompress(
    src: &[u8],
    out: &mut [u16],
    scratch: &mut HufDecodeScratch,
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    if src.len() < HUF_HEADER_BYTES {
        if out.is_empty() {
            return Ok(());
        }
        return Err(ImgError::malformed(
            "truncated OpenEXR Huffman header",
            Some(src.len() as u64),
        ));
    }

    let im = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    let i_max = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
    // Bytes 8..12 are `table_length` (informational; OpenEXR advances past the
    // exact bytes consumed while unpacking `im..=i_max`). Bytes 16..20 are reserved.
    let n_bits = u64::from(u32::from_le_bytes([src[12], src[13], src[14], src[15]]));

    if (im as usize) >= HUF_ENC_SIZE || (i_max as usize) >= HUF_ENC_SIZE {
        return Err(ImgError::malformed(
            "OpenEXR Huffman symbol range exceeds 65536",
            Some(0),
        ));
    }

    let n_bytes = n_bits.div_ceil(8);
    let body = &src[HUF_HEADER_BYTES..];
    if n_bytes > body.len() as u64 {
        return Err(ImgError::malformed_bounds(
            "truncated OpenEXR Huffman bitstream",
            Some(HUF_HEADER_BYTES as u64),
            n_bytes,
            body.len() as u64,
        ));
    }
    let max_table_bytes = body.len() - (n_bytes as usize);
    let table_slice = &body[..max_table_bytes];

    // Each non-zero symbol length occupies at least 6 bits in the packed table.
    let span = if im <= i_max {
        (i_max - im + 1) as usize
    } else {
        0
    };
    let max_active_from_bits = (max_table_bytes.saturating_mul(8)) / 6;
    let max_active = span.min(max_active_from_bits).min(HUF_ENC_SIZE);
    live.ensure_cap(&mut scratch.active, max_active)?;
    scratch.active.clear();

    let mut count = [0u32; MAX_CODE_LEN + 1];
    let mut tpos = 0usize;
    let mut acc = 0u64;
    let mut bits = 0u32;
    let mut sym = im;
    while sym <= i_max {
        let len = read_table_bits(table_slice, &mut tpos, &mut acc, &mut bits, 6)?;
        if len == LONG_ZEROCODE_RUN {
            let extra = read_table_bits(table_slice, &mut tpos, &mut acc, &mut bits, 8)?;
            let run = extra + SHORTEST_LONG_RUN;
            if sym + run > i_max + 1 {
                return Err(ImgError::malformed(
                    "OpenEXR Huffman long zero-run overflows symbol range",
                    Some((HUF_HEADER_BYTES + tpos) as u64),
                ));
            }
            sym += run;
        } else if len >= SHORT_ZEROCODE_RUN {
            let run = len - SHORT_ZEROCODE_RUN + 2;
            if sym + run > i_max + 1 {
                return Err(ImgError::malformed(
                    "OpenEXR Huffman short zero-run overflows symbol range",
                    Some((HUF_HEADER_BYTES + tpos) as u64),
                ));
            }
            sym += run;
        } else {
            if len > 0 {
                count[len as usize] += 1;
                if scratch.active.len() >= scratch.active.capacity() {
                    return Err(ImgError::malformed(
                        "OpenEXR Huffman active symbol count overflow",
                        None,
                    ));
                }
                scratch.active.push((sym << 8) | len);
            }
            sym += 1;
        }
    }

    let data_end = tpos + (n_bytes as usize);
    let data = &body[tpos..data_end];

    let num_active = scratch.active.len();
    if num_active == 0 {
        if n_bits == 0 && out.is_empty() {
            return Ok(());
        }
        return Err(ImgError::malformed(
            "empty OpenEXR Huffman table for non-empty stream",
            None,
        ));
    }

    // Assign canonical codes longest-first (58 down to 1) and reject any
    // over-subscribed or prefix-overlapping code ranges.
    let mut base = [0u64; MAX_CODE_LEN + 1];
    let mut base_lj = [u64::MAX; MAX_CODE_LEN + 1];
    let mut end_lj = [0u128; MAX_CODE_LEN + 1];
    let mut c = 0u64;
    let mut prev_end_lj = 0u128;
    let mut max_len = 0usize;
    for len in (1..=MAX_CODE_LEN).rev() {
        let cnt = u64::from(count[len]);
        let end = c
            .checked_add(cnt)
            .ok_or_else(|| ImgError::malformed("OpenEXR Huffman code overflow", None))?;
        if cnt > 0 {
            if end > (1u64 << len) {
                return Err(ImgError::malformed(
                    "over-subscribed OpenEXR Huffman code table",
                    None,
                ));
            }
            let shift = 64 - len;
            let start_lj = u128::from(c) << shift;
            if start_lj < prev_end_lj {
                return Err(ImgError::malformed(
                    "overlapping OpenEXR Huffman canonical prefix codes",
                    None,
                ));
            }
            let stop_lj = u128::from(end) << shift;
            base_lj[len] = start_lj as u64;
            end_lj[len] = stop_lj;
            prev_end_lj = stop_lj;
            if max_len == 0 {
                max_len = len;
            }
        }
        base[len] = c;
        c = end >> 1;
    }

    // Use the 12-bit acceleration table when already allocated or when the
    // output is non-trivial and the remaining budget covers both `fast` and
    // the worst-case `symbols` buffer (so the optional LUT never starves decode).
    let fast_bytes = (FAST_SIZE * core::mem::size_of::<u32>()) as u64;
    let sym_headroom = (num_active * core::mem::size_of::<u32>()) as u64;
    let use_fast = if scratch.fast.len() == FAST_SIZE {
        true
    } else if out.len() >= 128 && live.can_reserve(fast_bytes.saturating_add(sym_headroom)) {
        live.ensure_len(&mut scratch.fast, FAST_SIZE, 0)?;
        true
    } else {
        false
    };

    // Only symbols not handled by `fast` need to be stored in `symbols`.
    let slow_start = if use_fast { FAST_BITS + 1 } else { 1 };
    let mut offset = [0usize; MAX_CODE_LEN + 1];
    let mut cursor = [0usize; MAX_CODE_LEN + 1];
    let mut slow_total = 0usize;
    for len in slow_start..=max_len {
        offset[len] = slow_total;
        cursor[len] = slow_total;
        slow_total += count[len] as usize;
    }
    live.ensure_len(&mut scratch.symbols, slow_total, 0)?;

    let rlc = i_max;
    if use_fast {
        scratch.fast.fill(FAST_SPECIAL);
        let mut next_code = [0u64; FAST_BITS + 1];
        next_code[1..=FAST_BITS].copy_from_slice(&base[1..=FAST_BITS]);
        for &packed in &scratch.active {
            let len = (packed & 0xFF) as usize;
            if len <= FAST_BITS {
                let code = next_code[len] as usize;
                next_code[len] += 1;
                let shift = FAST_BITS - len;
                let start = code << shift;
                let span_len = 1usize << shift;
                let val = if (packed >> 8) == rlc {
                    packed | FAST_SPECIAL
                } else {
                    packed
                };
                scratch.fast[start..start + span_len].fill(val);
            } else {
                let dst = cursor[len];
                scratch.symbols[dst] = packed >> 8;
                cursor[len] = dst + 1;
            }
        }
    } else {
        for &packed in &scratch.active {
            let len = (packed & 0xFF) as usize;
            let dst = cursor[len];
            scratch.symbols[dst] = packed >> 8;
            cursor[len] = dst + 1;
        }
    }

    let table = CanonicalTable {
        count,
        base_lj,
        end_lj,
        offset,
        max_len,
        use_fast,
    };

    let out_len = out.len();
    let mut out_pos = 0usize;
    let mut bit_pos = 0u64;

    if table.use_fast
        && data.len() >= 9
        && n_bits >= 66
        && let Ok(fast) = <&[u32; FAST_SIZE]>::try_from(&scratch.fast[..FAST_SIZE])
    {
        let symbols = &scratch.symbols[..slow_total];
        // Guarantee `(bit_pos >> 3) + 9 <= data.len()` and at least 66 bits
        // remain (covers max 58-bit code + 8-bit RLE repeat count, as well as
        // 4 x `FAST_BITS` = 48 <= 57 valid bits in a single shifted `u64`).
        let fast_bit_limit = n_bits.saturating_sub(66).min(((data.len() - 9) as u64) * 8);
        let fast_out_limit = out_len.saturating_sub(3);
        const SHIFT: usize = 64 - FAST_BITS;
        while bit_pos <= fast_bit_limit && out_pos < fast_out_limit {
            let byte_pos = (bit_pos >> 3) as usize;
            let bit_off = (bit_pos & 7) as u32;
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&data[byte_pos..byte_pos + 8]);
            let lj0 = u64::from_be_bytes(arr) << bit_off;

            // `lj0` holds `64 - bit_off >= 57` valid MSB-first bits; four
            // `<= 12`-bit primary codes consume at most 48 bits, so all four
            // lookups stay inside `lj0`. Low 6 bits of every entry hold `len`
            // (`0` for empty/long, `1..=12` for valid primary codes).
            let e0 = fast[(lj0 >> SHIFT) as usize];
            let lj1 = lj0.wrapping_shl(e0);
            let e1 = fast[(lj1 >> SHIFT) as usize];
            let lj2 = lj1.wrapping_shl(e1);
            let e2 = fast[(lj2 >> SHIFT) as usize];
            let lj3 = lj2.wrapping_shl(e2);
            let e3 = fast[(lj3 >> SHIFT) as usize];
            if ((e0 | e1 | e2 | e3) & FAST_SPECIAL) == 0 {
                let dst = &mut out[out_pos..out_pos + 4];
                dst[0] = (e0 >> 8) as u16;
                dst[1] = (e1 >> 8) as u16;
                dst[2] = (e2 >> 8) as u16;
                dst[3] = (e3 >> 8) as u16;
                out_pos += 4;
                bit_pos += u64::from((e0 & 0x3F) + (e1 & 0x3F) + (e2 & 0x3F) + (e3 & 0x3F));
                continue;
            }

            // Emit any leading non-special symbols, then resolve the first
            // special entry (either primary `rlc` or a `> FAST_BITS` code).
            let mut entry = e0;
            if (entry & FAST_SPECIAL) == 0 {
                out[out_pos] = (entry >> 8) as u16;
                out_pos += 1;
                bit_pos += u64::from(entry & 0x3F);
                entry = e1;
                if (entry & FAST_SPECIAL) == 0 {
                    out[out_pos] = (entry >> 8) as u16;
                    out_pos += 1;
                    bit_pos += u64::from(entry & 0x3F);
                    entry = e2;
                    if (entry & FAST_SPECIAL) == 0 {
                        out[out_pos] = (entry >> 8) as u16;
                        out_pos += 1;
                        bit_pos += u64::from(entry & 0x3F);
                        entry = e3;
                    }
                }
            }
            if entry != FAST_SPECIAL {
                // Primary `rlc` symbol: at most 36 + 12 + 8 = 56 <= 66 bits consumed.
                let len = entry & 0x3F;
                bit_pos += u64::from(len);
                let repeat = (peek_64_safe(data, bit_pos, n_bits) >> 56) as usize;
                bit_pos += 8;
                emit_rle(out, &mut out_pos, repeat)?;
            } else {
                // Re-check `fast_bit_limit` after advancing past up to 3 literals.
                if bit_pos > fast_bit_limit {
                    break;
                }
                let bp = (bit_pos >> 3) as usize;
                let bo = (bit_pos & 7) as u32;
                let mut raw = [0u8; 8];
                raw.copy_from_slice(&data[bp..bp + 8]);
                let mut lj_full = u64::from_be_bytes(raw) << bo;
                if bo != 0 {
                    lj_full |= u64::from(data[bp + 8]) >> (8 - bo);
                }
                let (s, len) =
                    decode_slow(&table, symbols, lj_full, FAST_BITS + 1, n_bits - bit_pos)?;
                bit_pos += u64::from(len);
                if s != rlc {
                    out[out_pos] = s as u16;
                    out_pos += 1;
                } else {
                    let repeat = (peek_64_safe(data, bit_pos, n_bits) >> 56) as usize;
                    bit_pos += 8;
                    emit_rle(out, &mut out_pos, repeat)?;
                }
            }
        }
    }

    // Tail loop (and small-budget canonical-only path): consumes until `bit_pos == n_bits`.
    let symbols = &scratch.symbols[..slow_total];
    while bit_pos < n_bits {
        let rem = n_bits - bit_pos;
        let lj = peek_64_safe(data, bit_pos, n_bits);
        let (s, len) = if table.use_fast {
            let entry = scratch.fast[(lj >> (64 - FAST_BITS)) as usize] & !FAST_SPECIAL;
            if entry != 0 {
                let l = entry & 0xFF;
                if rem < u64::from(l) {
                    return Err(ImgError::malformed(
                        "truncated OpenEXR Huffman code at end of stream",
                        None,
                    ));
                }
                (entry >> 8, l)
            } else {
                decode_slow(&table, symbols, lj, FAST_BITS + 1, rem)?
            }
        } else {
            decode_slow(&table, symbols, lj, 1, rem)?
        };
        bit_pos += u64::from(len);
        if s != rlc {
            if out_pos >= out_len {
                return Err(ImgError::malformed(
                    "OpenEXR Huffman stream exceeds expected output length",
                    None,
                ));
            }
            out[out_pos] = s as u16;
            out_pos += 1;
        } else {
            if n_bits - bit_pos < 8 {
                return Err(ImgError::malformed(
                    "truncated OpenEXR Huffman RLE repeat count",
                    None,
                ));
            }
            let repeat = (peek_64_safe(data, bit_pos, n_bits) >> 56) as usize;
            bit_pos += 8;
            emit_rle(out, &mut out_pos, repeat)?;
        }
    }

    if out_pos != out_len {
        return Err(ImgError::malformed_bounds(
            "OpenEXR Huffman output length mismatch",
            None,
            out_len as u64,
            out_pos as u64,
        ));
    }
    Ok(())
}

struct BoundedBitWriter<'a> {
    dst: &'a mut [u8],
    pos: usize,
    acc: u128,
    bits: u32,
}

impl<'a> BoundedBitWriter<'a> {
    fn new(dst: &'a mut [u8]) -> Self {
        Self {
            dst,
            pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, n: u32, val: u64) -> bool {
        debug_assert!(n <= 64);
        self.acc = (self.acc << n) | u128::from(val);
        self.bits += n;
        while self.bits >= 8 {
            if self.pos >= self.dst.len() {
                return false;
            }
            self.bits -= 8;
            self.dst[self.pos] = (self.acc >> self.bits) as u8;
            self.pos += 1;
        }
        true
    }

    /// Flush remaining bits padded with trailing zeros. Returns `(bytes_written, total_bits)`.
    fn finish(mut self) -> Option<(usize, u64)> {
        let total_bits = (self.pos as u64) * 8 + u64::from(self.bits);
        if self.bits > 0 {
            if self.pos >= self.dst.len() {
                return None;
            }
            self.dst[self.pos] = (self.acc << (8 - self.bits)) as u8;
            self.pos += 1;
        }
        Some((self.pos, total_bits))
    }
}

#[inline]
fn send_run(w: &mut BoundedBitWriter<'_>, sym_code: u64, run_count: u32, run_code: u64) -> bool {
    let s_len = (sym_code & 63) as u32;
    let s_bits = sym_code >> 6;
    let r_len = (run_code & 63) as u32;
    let r_bits = run_code >> 6;
    if s_len + r_len + 8 < s_len * run_count {
        w.write_bits(s_len, s_bits)
            && w.write_bits(r_len, r_bits)
            && w.write_bits(8, u64::from(run_count))
    } else {
        for _ in 0..=run_count {
            if !w.write_bits(s_len, s_bits) {
                return false;
            }
        }
        true
    }
}

/// Compress `raw` into `dst` as an OpenEXR Huffman stream.
///
/// Returns `Ok(Some(written))` if the encoded stream fits within `dst.len()`,
/// or `Ok(None)` if it would exceed `dst.len()` (allowing the caller to store
/// the block uncompressed).
pub(super) fn huf_compress_bounded(
    raw: &[u16],
    dst: &mut [u8],
    scratch: &mut HufEncodeScratch,
) -> ImgResult<Option<usize>> {
    if raw.is_empty() {
        return Ok(Some(0));
    }
    if dst.len() < HUF_HEADER_BYTES {
        return Ok(None);
    }
    if raw.len() > u32::MAX as usize {
        return Ok(None);
    }

    try_ensure_len(&mut scratch.freq, 1 << 16, 0)?;
    scratch.freq.fill(0);
    for &v in raw {
        scratch.freq[v as usize] += 1;
    }

    let mut im = 0usize;
    while im < (1 << 16) && scratch.freq[im] == 0 {
        im += 1;
    }
    let mut max_sym = im;
    let mut active_count = 0usize;
    for (i, &f) in scratch.freq.iter().enumerate().skip(im) {
        if f != 0 {
            max_sym = i;
            active_count += 1;
        }
    }
    let i_max = max_sym + 1; // RLE pseudo-symbol
    let k = active_count + 1; // >= 2

    try_ensure_cap(&mut scratch.leaves, k)?;
    scratch.leaves.clear();
    for (i, &f) in scratch.freq[im..=max_sym].iter().enumerate() {
        if f != 0 {
            scratch.leaves.push((f, (im + i) as u32));
        }
    }
    scratch.leaves.push((1, i_max as u32));
    scratch.leaves.sort_unstable();

    // Two-queue O(k) Huffman tree construction over sorted leaves.
    let num_internal = k - 1;
    try_ensure_cap(&mut scratch.internal_freq, num_internal)?;
    try_ensure_cap(&mut scratch.internal_children, num_internal)?;
    scratch.internal_freq.clear();
    scratch.internal_children.clear();

    let mut li = 0usize;
    let mut ii = 0usize;
    for _ in 0..num_internal {
        let (f0, n0) = pop_min_node(&scratch.leaves, &mut li, &scratch.internal_freq, &mut ii, k);
        let (f1, n1) = pop_min_node(&scratch.leaves, &mut li, &scratch.internal_freq, &mut ii, k);
        scratch.internal_freq.push(f0 + f1);
        scratch.internal_children.push((n0, n1));
    }

    let total_nodes = k + num_internal;
    try_ensure_len(&mut scratch.depths, total_nodes, 0)?;
    scratch.depths[total_nodes - 1] = 0;
    for idx in (0..num_internal).rev() {
        let parent_depth = scratch.depths[k + idx];
        if parent_depth as usize >= MAX_CODE_LEN {
            return Ok(None);
        }
        let child_depth = parent_depth + 1;
        let (left, right) = scratch.internal_children[idx];
        scratch.depths[left as usize] = child_depth;
        scratch.depths[right as usize] = child_depth;
    }

    try_ensure_len(&mut scratch.codes, HUF_ENC_SIZE, 0)?;
    scratch.codes[im..=i_max].fill(0);
    let mut count = [0u64; MAX_CODE_LEN + 1];
    for (idx, &(_, sym)) in scratch.leaves.iter().enumerate() {
        let d = scratch.depths[idx] as usize;
        scratch.codes[sym as usize] = d as u64;
        count[d] += 1;
    }

    let mut next_code = [0u64; MAX_CODE_LEN + 1];
    let mut c = 0u64;
    for len in (1..=MAX_CODE_LEN).rev() {
        let nc = (c + count[len]) >> 1;
        next_code[len] = c;
        c = nc;
    }
    for slot in &mut scratch.codes[im..=i_max] {
        let len = *slot as usize;
        if len > 0 {
            let code = next_code[len];
            next_code[len] = code + 1;
            *slot = (code << 6) | (len as u64);
        }
    }

    // Pack code-length table.
    let table_len = {
        let mut tw = BoundedBitWriter::new(&mut dst[HUF_HEADER_BYTES..]);
        let mut i = im;
        while i <= i_max {
            let len = (scratch.codes[i] & 63) as u32;
            if len == 0 {
                let mut run = 1u32;
                while i + (run as usize) <= i_max
                    && (scratch.codes[i + (run as usize)] & 63) == 0
                    && run < LONGEST_LONG_RUN
                {
                    run += 1;
                }
                let ok = if run >= SHORTEST_LONG_RUN {
                    tw.write_bits(6, u64::from(LONG_ZEROCODE_RUN))
                        && tw.write_bits(8, u64::from(run - SHORTEST_LONG_RUN))
                } else if run >= 2 {
                    tw.write_bits(6, u64::from(SHORT_ZEROCODE_RUN + run - 2))
                } else {
                    tw.write_bits(6, 0)
                };
                if !ok {
                    return Ok(None);
                }
                i += run as usize;
            } else {
                if !tw.write_bits(6, u64::from(len)) {
                    return Ok(None);
                }
                i += 1;
            }
        }
        let Some((bytes, _)) = tw.finish() else {
            return Ok(None);
        };
        bytes
    };

    // Encode symbols with RLE.
    let data_start = HUF_HEADER_BYTES + table_len;
    let (data_len, n_bits) = {
        let mut dw = BoundedBitWriter::new(&mut dst[data_start..]);
        let run_code = scratch.codes[i_max];
        let mut cur = raw[0];
        let mut run = 0u32;
        for &next in &raw[1..] {
            if run == 255 || next != cur {
                if !send_run(&mut dw, scratch.codes[cur as usize], run, run_code) {
                    return Ok(None);
                }
                cur = next;
                run = 0;
            } else {
                run += 1;
            }
        }
        if !send_run(&mut dw, scratch.codes[cur as usize], run, run_code) {
            return Ok(None);
        }
        let Some(res) = dw.finish() else {
            return Ok(None);
        };
        res
    };

    let Ok(table_len_u32) = u32::try_from(table_len) else {
        return Ok(None);
    };
    let Ok(n_bits_u32) = u32::try_from(n_bits) else {
        return Ok(None);
    };

    dst[0..4].copy_from_slice(&(im as u32).to_le_bytes());
    dst[4..8].copy_from_slice(&(i_max as u32).to_le_bytes());
    dst[8..12].copy_from_slice(&table_len_u32.to_le_bytes());
    dst[12..16].copy_from_slice(&n_bits_u32.to_le_bytes());
    dst[16..20].copy_from_slice(&0u32.to_le_bytes());

    Ok(Some(data_start + data_len))
}

#[inline]
fn pop_min_node(
    leaves: &[(u32, u32)],
    li: &mut usize,
    internal_freq: &[u64],
    ii: &mut usize,
    leaf_count: usize,
) -> (u64, u32) {
    let take_leaf = if *li >= leaves.len() {
        false
    } else if *ii >= internal_freq.len() {
        true
    } else {
        u64::from(leaves[*li].0) <= internal_freq[*ii]
    };
    if take_leaf {
        let idx = *li;
        *li = idx + 1;
        (u64::from(leaves[idx].0), idx as u32)
    } else {
        let idx = *ii;
        *ii = idx + 1;
        (internal_freq[idx], (leaf_count + idx) as u32)
    }
}
