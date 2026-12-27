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
/// Maximum contiguous 16-bit prefix tail appended after `fast[..FAST_SIZE]`
/// when `max_len <= 16` (OpenEXR assigns canonical codes longest-first, so all
/// codes of length `13..=16` occupy `0..slow_end_16`).
const MAX_SLOW16: usize = 16_384;
/// Threshold (`~2.3%` long-code probability) above which the branchless
/// combined `fast + slow16` lookup beats the direct 12-bit lookup + fallback.
const BRANCHLESS_SLOW16_MIN: usize = 1_536;
/// Marker bit set in `HufDecodeScratch::fast` for empty/long (`> FAST_BITS`)
/// slots and for the `rlc` (`i_max`) pseudo-symbol so the 4x unrolled decode
/// loop can test all four entries with a single bitwise OR.
const FAST_SPECIAL: u32 = 1u32 << 31;
const FAST2_SPECIAL: u64 = 1u64 << 15;

/// Reusable, [`LiveBudget`]-accounted scratch buffers for OpenEXR Huffman decoding.
#[derive(Default)]
pub(super) struct HufDecodeScratch {
    /// Packed `(sym << 8) | len` for active symbols in ascending symbol order.
    active: Vec<u32>,
    /// Active symbols grouped by code length (ascending symbol within each length).
    symbols: Vec<u32>,
    /// Optional 12-bit primary lookup table (`0..FAST_SIZE`) followed optionally
    /// by a contiguous 16-bit secondary table (`FAST_SIZE..FAST_SIZE + slow_end_16`)
    /// for lengths `13..=16`. Each entry is `(sym << 8) | len` (with `FAST_SPECIAL`
    /// set on `rlc`), or `FAST_SPECIAL` for longer/unassigned prefixes.
    fast: Vec<u32>,
    /// Optional 12-bit multi-symbol lookup table for short-code-heavy streams
    /// (e.g. DWA AC): bits `0..=5` = total length (`1..=12`),
    /// bits `8..=9` = symbol count (`1..=3`), bits `16..=63` = up to three `u16` symbols,
    /// bit `15` = `FAST2_SPECIAL` (with `len` in bits `0..=5` for primary `rlc`).
    fast2: Vec<u64>,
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

struct FastDecodeCtx<'a> {
    data: &'a [u8],
    n_bits: u64,
    fast_bit_limit: u64,
    rlc: u32,
    table: &'a CanonicalTable,
    symbols: &'a [u32],
    slow16: &'a [u32],
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn load_lj64(data: &[u8], bit_pos: u64) -> (u64, u32) {
    let byte_pos = (bit_pos >> 3) as usize;
    let bit_off = (bit_pos & 7) as u32;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&data[byte_pos..byte_pos + 8]);
    (u64::from_be_bytes(arr) << bit_off, bit_off)
}

/// Resolve one `FAST_SPECIAL` entry (`rlc_len > 0` for a known `rlc` symbol,
/// `0` for a long/unassigned code). Returns `Ok(false)` when the caller should
/// exit to the tail loop because `bit_pos > fast_bit_limit`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn resolve_special(
    ctx: &FastDecodeCtx<'_>,
    rlc_len: u32,
    lj_cur: u64,
    out: &mut [u16],
    bit_pos: &mut u64,
    out_pos: &mut usize,
) -> ImgResult<bool> {
    if rlc_len != 0 {
        *bit_pos += u64::from(rlc_len);
        let repeat = (peek_64_safe(ctx.data, *bit_pos, ctx.n_bits) >> 56) as usize;
        *bit_pos += 8;
        emit_rle(out, out_pos, repeat)?;
        return Ok(true);
    }
    if !ctx.slow16.is_empty() {
        let hi16 = (lj_cur >> 48) as usize;
        if let Some(&se) = ctx.slow16.get(hi16)
            && se != FAST_SPECIAL
        {
            let len = se & 0x3F;
            *bit_pos += u64::from(len);
            if (se & FAST_SPECIAL) == 0 {
                out[*out_pos] = (se >> 8) as u16;
                *out_pos += 1;
            } else {
                let repeat = (peek_64_safe(ctx.data, *bit_pos, ctx.n_bits) >> 56) as usize;
                *bit_pos += 8;
                emit_rle(out, out_pos, repeat)?;
            }
            return Ok(true);
        }
    }
    if *bit_pos > ctx.fast_bit_limit {
        return Ok(false);
    }
    let bp = (*bit_pos >> 3) as usize;
    let bo = (*bit_pos & 7) as u32;
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&ctx.data[bp..bp + 8]);
    let mut lj_full = u64::from_be_bytes(raw) << bo;
    if bo != 0 {
        lj_full |= u64::from(ctx.data[bp + 8]) >> (8 - bo);
    }
    let (s, len) = decode_slow(
        ctx.table,
        ctx.symbols,
        lj_full,
        FAST_BITS + 1,
        ctx.n_bits - *bit_pos,
    )?;
    *bit_pos += u64::from(len);
    if s != ctx.rlc {
        out[*out_pos] = s as u16;
        *out_pos += 1;
    } else {
        let repeat = (peek_64_safe(ctx.data, *bit_pos, ctx.n_bits) >> 56) as usize;
        *bit_pos += 8;
        emit_rle(out, out_pos, repeat)?;
    }
    Ok(true)
}

#[inline(never)]
fn decode_fast1_loop(
    ctx: &FastDecodeCtx<'_>,
    fast: &[u32; FAST_SIZE],
    out: &mut [u16],
    bit_pos_io: &mut u64,
    out_pos_io: &mut usize,
) -> ImgResult<()> {
    const SHIFT: usize = 64 - FAST_BITS;
    let data = ctx.data;
    let fast_bit_limit = ctx.fast_bit_limit;
    let fast_out_limit = out.len().saturating_sub(3);
    let mut bit_pos = *bit_pos_io;
    let mut out_pos = *out_pos_io;
    while bit_pos <= fast_bit_limit && out_pos < fast_out_limit {
        let (lj0, _) = load_lj64(data, bit_pos);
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
            // Sum of four lengths `<= 12` is `<= 48` (bits 6..7 are zero).
            bit_pos += u64::from(e0.wrapping_add(e1).wrapping_add(e2).wrapping_add(e3) & 0x3F);
            continue;
        }
        let mut entry = e0;
        let mut lj_cur = lj0;
        if (entry & FAST_SPECIAL) == 0 {
            out[out_pos] = (entry >> 8) as u16;
            out_pos += 1;
            bit_pos += u64::from(entry & 0x3F);
            entry = e1;
            lj_cur = lj1;
            if (entry & FAST_SPECIAL) == 0 {
                out[out_pos] = (entry >> 8) as u16;
                out_pos += 1;
                bit_pos += u64::from(entry & 0x3F);
                entry = e2;
                lj_cur = lj2;
                if (entry & FAST_SPECIAL) == 0 {
                    out[out_pos] = (entry >> 8) as u16;
                    out_pos += 1;
                    bit_pos += u64::from(entry & 0x3F);
                    entry = e3;
                    lj_cur = lj3;
                }
            }
        }
        // At most `3 * 12 = 36` bits consumed so `lj_cur` retains `>= 21 >= 16` valid bits.
        if !resolve_special(ctx, entry & 0x3F, lj_cur, out, &mut bit_pos, &mut out_pos)? {
            break;
        }
    }
    *bit_pos_io = bit_pos;
    *out_pos_io = out_pos;
    Ok(())
}

#[inline(never)]
fn decode_fast_slow16_loop(
    ctx: &FastDecodeCtx<'_>,
    tbl: &[u32],
    slow_end_16: usize,
    out: &mut [u16],
    bit_pos_io: &mut u64,
    out_pos_io: &mut usize,
) -> ImgResult<()> {
    let data = ctx.data;
    let fast_bit_limit = ctx.fast_bit_limit;
    let fast_out_limit = out.len().saturating_sub(3);
    let mut bit_pos = *bit_pos_io;
    let mut out_pos = *out_pos_io;
    if tbl.len() < FAST_SIZE + slow_end_16 {
        return Ok(());
    }
    let lookup = |lj: u64| -> u32 {
        let hi16 = (lj >> 48) as usize;
        let idx = if hi16 < slow_end_16 {
            FAST_SIZE + hi16
        } else {
            hi16 >> 4
        };
        tbl[idx]
    };
    while bit_pos <= fast_bit_limit && out_pos < fast_out_limit {
        let (lj0, bit_off) = load_lj64(data, bit_pos);
        let e0 = lookup(lj0);
        let lj1 = lj0.wrapping_shl(e0);
        let e1 = lookup(lj1);
        let lj2 = lj1.wrapping_shl(e1);
        let e2 = lookup(lj2);
        let lj3 = lj2.wrapping_shl(e2);
        let e3 = lookup(lj3);
        let s3 = e0.wrapping_add(e1).wrapping_add(e2) & 0x7F;
        // `lj3` retains at least 16 valid MSB bits iff `s3 + bit_off <= 48`.
        let ok4 = s3 + bit_off <= 48;
        let e3_eff = if ok4 { e3 } else { 0 };
        if ((e0 | e1 | e2 | e3_eff) & FAST_SPECIAL) == 0 {
            let dst = &mut out[out_pos..out_pos + 4];
            dst[0] = (e0 >> 8) as u16;
            dst[1] = (e1 >> 8) as u16;
            dst[2] = (e2 >> 8) as u16;
            dst[3] = (e3 >> 8) as u16;
            out_pos += 3 + usize::from(ok4);
            bit_pos += u64::from(s3 + (e3_eff & 0x3F));
            continue;
        }
        let mut entry = e0;
        let mut lj_cur = lj0;
        if (entry & FAST_SPECIAL) == 0 {
            out[out_pos] = (entry >> 8) as u16;
            out_pos += 1;
            bit_pos += u64::from(entry & 0x3F);
            entry = e1;
            lj_cur = lj1;
            if (entry & FAST_SPECIAL) == 0 {
                out[out_pos] = (entry >> 8) as u16;
                out_pos += 1;
                bit_pos += u64::from(entry & 0x3F);
                entry = e2;
                lj_cur = lj2;
                if (entry & FAST_SPECIAL) == 0 {
                    out[out_pos] = (entry >> 8) as u16;
                    out_pos += 1;
                    bit_pos += u64::from(entry & 0x3F);
                    entry = e3_eff;
                    lj_cur = lj3;
                }
            }
        }
        if !resolve_special(ctx, entry & 0x3F, lj_cur, out, &mut bit_pos, &mut out_pos)? {
            break;
        }
    }
    *bit_pos_io = bit_pos;
    *out_pos_io = out_pos;
    Ok(())
}

#[cold]
#[inline(never)]
fn resolve_fast2_special(
    ctx: &FastDecodeCtx<'_>,
    fast2: &[u64; FAST_SIZE],
    out: &mut [u16],
    bit_pos: &mut u64,
    out_pos: &mut usize,
) -> ImgResult<bool> {
    const SHIFT: usize = 64 - FAST_BITS;
    let (mut lj, _) = load_lj64(ctx.data, *bit_pos);
    let mut entry = 0u64;
    for _ in 0..4 {
        let e = fast2[(lj >> SHIFT) as usize];
        if (e & FAST2_SPECIAL) != 0 {
            entry = e;
            break;
        }
        let op = *out_pos;
        out[op] = (e >> 16) as u16;
        out[op + 1] = (e >> 32) as u16;
        out[op + 2] = (e >> 48) as u16;
        *out_pos = op + (((e >> 8) & 3) as usize);
        *bit_pos += e & 0x3F;
        lj = lj.wrapping_shl(e as u32);
    }
    // At most `3 * 12 = 36` bits consumed so `lj` retains `>= 21 >= 16` valid bits,
    // and at most 9 of the 12 guaranteed output slots were filled.
    resolve_special(ctx, (entry & 0x3F) as u32, lj, out, bit_pos, out_pos)
}

#[inline(never)]
fn decode_fast2_loop(
    ctx: &FastDecodeCtx<'_>,
    fast2: &[u64; FAST_SIZE],
    out: &mut [u16],
    bit_pos_io: &mut u64,
    out_pos_io: &mut usize,
) -> ImgResult<()> {
    const SHIFT: usize = 64 - FAST_BITS;
    let data = ctx.data;
    if data.len() < 16 {
        return Ok(());
    }
    let fast_bit_limit = ctx.fast_bit_limit.min(
        ((data.len() - 16) as u64)
            .saturating_mul(8)
            .saturating_add(7),
    );
    let fast_out_limit = out.len().saturating_sub(11);
    let mut bit_pos = *bit_pos_io;
    let mut out_pos = *out_pos_io;
    if bit_pos > fast_bit_limit || out_pos >= fast_out_limit {
        return Ok(());
    }
    let (mut lj0, _) = load_lj64(data, bit_pos);
    while bit_pos <= fast_bit_limit && out_pos < fast_out_limit {
        // Load `data[bp..bp + 16]` in parallel with the 4 dependent table lookups
        // so the next iteration's `lj0` is produced by shifting already-loaded words
        // with no `mov` + `bswap` on the loop-carried critical path.
        let bp = (bit_pos >> 3) as usize;
        let Some(chunk) = data.get(bp..).and_then(|s| s.first_chunk::<16>()) else {
            break;
        };
        let e0 = fast2[(lj0 >> SHIFT) as usize];
        let lj1 = lj0.wrapping_shl(e0 as u32);
        let e1 = fast2[(lj1 >> SHIFT) as usize];
        let lj2 = lj1.wrapping_shl(e1 as u32);
        let e2 = fast2[(lj2 >> SHIFT) as usize];
        let lj3 = lj2.wrapping_shl(e2 as u32);
        let e3 = fast2[(lj3 >> SHIFT) as usize];
        if ((e0 | e1 | e2 | e3) & FAST2_SPECIAL) == 0 {
            let tot = e0.wrapping_add(e1).wrapping_add(e2).wrapping_add(e3) & 0x3F;
            let new_bo = ((bit_pos as u32) & 7) + (tot as u32);
            // Each non-special entry has `len in 1..=12`, so `new_bo in 4..=55`.
            let w0 = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let w1 = u64::from_be_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]);
            lj0 = w0.wrapping_shl(new_bo) | w1.wrapping_shr(64 - new_bo);
            bit_pos += tot;
            let dst = &mut out[out_pos..out_pos + 12];
            dst[0] = (e0 >> 16) as u16;
            dst[1] = (e0 >> 32) as u16;
            dst[2] = (e0 >> 48) as u16;
            let c0 = ((e0 >> 8) & 3) as usize;
            dst[c0] = (e1 >> 16) as u16;
            dst[c0 + 1] = (e1 >> 32) as u16;
            dst[c0 + 2] = (e1 >> 48) as u16;
            let c1 = c0 + (((e1 >> 8) & 3) as usize);
            dst[c1] = (e2 >> 16) as u16;
            dst[c1 + 1] = (e2 >> 32) as u16;
            dst[c1 + 2] = (e2 >> 48) as u16;
            let c2 = c1 + (((e2 >> 8) & 3) as usize);
            dst[c2] = (e3 >> 16) as u16;
            dst[c2 + 1] = (e3 >> 32) as u16;
            dst[c2 + 2] = (e3 >> 48) as u16;
            out_pos += c2 + (((e3 >> 8) & 3) as usize);
            continue;
        }
        *bit_pos_io = bit_pos;
        *out_pos_io = out_pos;
        let cont = resolve_fast2_special(ctx, fast2, out, bit_pos_io, out_pos_io)?;
        bit_pos = *bit_pos_io;
        out_pos = *out_pos_io;
        if !cont || bit_pos > fast_bit_limit {
            break;
        }
        lj0 = load_lj64(data, bit_pos).0;
    }
    *bit_pos_io = bit_pos;
    *out_pos_io = out_pos;
    Ok(())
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
    let mut min_len = MAX_CODE_LEN + 1;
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
            min_len = len;
        }
        base[len] = c;
        c = end >> 1;
    }

    // Use the 12-bit acceleration table when already allocated or when the
    // output is non-trivial and the remaining budget covers both `fast` and
    // the worst-case `symbols` buffer (so the optional LUT never starves decode).
    let fast_bytes = (FAST_SIZE * core::mem::size_of::<u32>()) as u64;
    let sym_headroom = (num_active * core::mem::size_of::<u32>()) as u64;
    let use_fast = if scratch.fast.len() >= FAST_SIZE {
        true
    } else if out.len() >= 128 && live.can_reserve(fast_bytes.saturating_add(sym_headroom)) {
        live.ensure_len(&mut scratch.fast, FAST_SIZE, 0).is_ok()
    } else {
        false
    };

    // When `max_len <= 16`, all `13..=16`-bit codes live contiguously in `[0, slow_end_16)`.
    let mut slow_end_16 = 0usize;
    if use_fast && max_len > FAST_BITS && max_len <= 16 && out.len() >= 1024 {
        for len in (FAST_BITS + 1)..=max_len {
            if count[len] > 0 {
                slow_end_16 = (end_lj[len] >> 48) as usize;
                break;
            }
        }
    }
    let use_slow16 = if slow_end_16 > 0 && slow_end_16 <= MAX_SLOW16 {
        let need = FAST_SIZE + slow_end_16;
        if scratch.fast.len() >= need {
            true
        } else {
            let extra = (need.saturating_sub(scratch.fast.capacity()) as u64)
                .saturating_mul(core::mem::size_of::<u32>() as u64);
            live.can_reserve(extra.saturating_add(sym_headroom))
                && live
                    .ensure_len(&mut scratch.fast, need, FAST_SPECIAL)
                    .is_ok()
        }
    } else {
        false
    };
    if !use_slow16 {
        slow_end_16 = 0;
    }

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
        let tbl_len = FAST_SIZE + slow_end_16;
        scratch.fast[..tbl_len].fill(FAST_SPECIAL);
        let mut next_code = [0u64; 17];
        next_code[1..=16].copy_from_slice(&base[1..=16]);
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
                let sym = packed >> 8;
                if use_slow16 {
                    let code = next_code[len] as usize;
                    next_code[len] += 1;
                    let shift = 16 - len;
                    let start = FAST_SIZE + (code << shift);
                    let span_len = 1usize << shift;
                    let val = if sym == rlc {
                        packed | FAST_SPECIAL
                    } else {
                        packed
                    };
                    scratch.fast[start..start + span_len].fill(val);
                }
                let dst = cursor[len];
                scratch.symbols[dst] = sym;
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

    // Build optional 12-bit double-symbol table when short codes (`<= 6` bits) dominate.
    let mut short_slots = 0usize;
    if use_fast && min_len <= 6 && out.len() >= 4096 {
        for (len, &cnt) in count[1..=6].iter().enumerate() {
            short_slots += (cnt as usize) << (FAST_BITS - (len + 1));
        }
    }
    let use_fast2 = if short_slots >= FAST_SIZE / 2 {
        let f2_bytes = (FAST_SIZE * core::mem::size_of::<u64>()) as u64;
        if scratch.fast2.len() == FAST_SIZE {
            true
        } else if live.can_reserve(f2_bytes) {
            live.ensure_len(&mut scratch.fast2, FAST_SIZE, 0).is_ok()
        } else {
            false
        }
    } else {
        false
    };
    if use_fast2 {
        let fast = &scratch.fast[..FAST_SIZE];
        let fast2 = &mut scratch.fast2[..FAST_SIZE];
        for (i, slot) in fast2.iter_mut().enumerate() {
            let e0 = fast[i];
            if (e0 & FAST_SPECIAL) != 0 {
                *slot = FAST2_SPECIAL | u64::from(e0 & 0x3F);
                continue;
            }
            let l0 = (e0 & 0x3F) as usize;
            let s0 = u64::from((e0 >> 8) & 0xFFFF);
            let mut entry = (s0 << 16) | (1u64 << 8) | (l0 as u64);
            if l0 + min_len <= FAST_BITS {
                let rem_idx = (i << l0) & (FAST_SIZE - 1);
                let e1 = fast[rem_idx];
                let l1 = (e1 & 0x3F) as usize;
                let l01 = l0 + l1;
                if (e1 & FAST_SPECIAL) == 0 && l01 <= FAST_BITS {
                    let s1 = u64::from((e1 >> 8) & 0xFFFF);
                    entry = (s1 << 32) | (s0 << 16) | (2u64 << 8) | (l01 as u64);
                    if l01 + min_len <= FAST_BITS {
                        let rem2 = (rem_idx << l1) & (FAST_SIZE - 1);
                        let e2 = fast[rem2];
                        let l2 = (e2 & 0x3F) as usize;
                        if (e2 & FAST_SPECIAL) == 0 && l01 + l2 <= FAST_BITS {
                            let s2 = u64::from((e2 >> 8) & 0xFFFF);
                            entry = (s2 << 48)
                                | (s1 << 32)
                                | (s0 << 16)
                                | (3u64 << 8)
                                | ((l01 + l2) as u64);
                        }
                    }
                }
            }
            *slot = entry;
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

    if table.use_fast && data.len() >= 9 && n_bits >= 72 {
        let symbols = &scratch.symbols[..slow_total];
        let slow16 = &scratch.fast[FAST_SIZE..FAST_SIZE + slow_end_16];
        // Guarantee `(bit_pos >> 3) + 9 <= data.len()` and at least 72 bits
        // remain (covers 3 x 16-bit codes + 16-bit `rlc` + 8-bit repeat, and
        // max 58-bit code + 8-bit repeat).
        let fast_bit_limit = n_bits.saturating_sub(72).min(((data.len() - 9) as u64) * 8);
        let ctx = FastDecodeCtx {
            data,
            n_bits,
            fast_bit_limit,
            rlc,
            table: &table,
            symbols,
            slow16,
        };
        if use_fast2 && let Ok(fast2) = <&[u64; FAST_SIZE]>::try_from(&scratch.fast2[..FAST_SIZE]) {
            decode_fast2_loop(&ctx, fast2, out, &mut bit_pos, &mut out_pos)?;
        } else if use_slow16 && slow_end_16 >= BRANCHLESS_SLOW16_MIN {
            let tbl = &scratch.fast[..FAST_SIZE + slow_end_16];
            decode_fast_slow16_loop(&ctx, tbl, slow_end_16, out, &mut bit_pos, &mut out_pos)?;
        } else if let Ok(fast) = <&[u32; FAST_SIZE]>::try_from(&scratch.fast[..FAST_SIZE]) {
            decode_fast1_loop(&ctx, fast, out, &mut bit_pos, &mut out_pos)?;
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
    libimg_core::sort_unstable_compact(&mut scratch.leaves);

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
