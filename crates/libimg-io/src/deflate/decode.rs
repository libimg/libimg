//! Zero-heap streaming RFC 1950 (zlib) and RFC 1951 (DEFLATE) decoder.

use libimg_core::{ImgError, ImgResult, ResourceBudget};

use super::{
    Adler32, CODE_LENGTH_ORDER, DIST_BASE, DIST_EXTRA, DeflateError, LEN_BASE, LEN_EXTRA, MAX_BITS,
    MAX_WINDOW_SIZE,
};

const LITLEN_FAST_BITS: usize = 10;
const LITLEN_FAST_MASK: u64 = (1 << LITLEN_FAST_BITS) - 1;
/// Primary (1024) + worst-case complete subtables for `N = 288, max_bits = 15`
/// (each height-`h` subtree uses `2^h` slots and `>= h + 1` leaves; `288 * 32 / 6 = 1536`).
const LITLEN_TABLE_LEN: usize = (1 << LITLEN_FAST_BITS) + 1536;

const DIST_FAST_BITS: usize = 9;
const DIST_FAST_MASK: u64 = (1 << DIST_FAST_BITS) - 1;
/// Primary (512) + worst-case complete subtables for `N = 32, max_bits = 15`.
const DIST_TABLE_LEN: usize = (1 << DIST_FAST_BITS) + 512;

const SUBTABLE_FLAG: u16 = 0x8000;
const LIT_PAIR_BITS: usize = 12;
const LIT_PAIR_SIZE: usize = 1 << LIT_PAIR_BITS;
const LIT_PAIR_MASK: u64 = (LIT_PAIR_SIZE - 1) as u64;
/// Minimum remaining input bytes before building the 12-bit fused `lit_fast` table on a fresh
/// block; tiny streams (e.g. small `iCCP` chunks or PNG-in-ICO icons) use the 10-bit compact loop.
const LIT_FAST_MIN_INPUT: usize = 1024;
/// Room for up to 3 fused literal steps (`<= 9` bytes + 4-byte store) plus a 258-byte match
/// and 32-byte copy slop in [`copy_match_fast`].
const FAST_OUT_HEADROOM: usize = 320;

/// Minimum decompressed size above which [`decompress_zlib_with_budget`] enforces
/// `ResourceBudget::max_decompressed_ratio`, matching `libimg`'s container decoders.
const RATIO_CHECK_FLOOR: usize = 64 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TreeKind {
    CodeLen,
    LitLen,
    Dist,
}

const DECODE_NEED_INPUT: i32 = -1;
const DECODE_INVALID: i32 = -2;

const REV8: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = (i as u8).reverse_bits();
        i += 1;
    }
    t
};

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn rev_bits(code: u32, len: usize) -> usize {
    let r = (u32::from(REV8[(code & 0xFF) as usize]) << 8)
        | u32::from(REV8[((code >> 8) & 0xFF) as usize]);
    (r >> (16 - len)) as usize
}

/// Canonical two-level Huffman table with `counts[0]` storing the maximum active code length
/// (`0` for an empty distance tree) and `counts[1..=15]` storing per-length symbol counts.
///
/// Direct entries pack `(sym << 4) | total_len` (`0` = unused/fallback). Primary entries with
/// [`SUBTABLE_FLAG`] set pack `SUBTABLE_FLAG | (sub_offset << 4) | sub_bits`, where `sub_offset`
/// is relative to `1 << FAST_BITS`.
#[derive(Clone)]
struct Huffman<const N: usize, const FAST_BITS: usize, const TABLE_LEN: usize> {
    counts: [u16; MAX_BITS + 1],
    symbols: [u16; N],
    table: [u16; TABLE_LEN],
    table_ready: bool,
    slow_hits: u8,
}

impl<const N: usize, const FAST_BITS: usize, const TABLE_LEN: usize>
    Huffman<N, FAST_BITS, TABLE_LEN>
{
    const fn empty() -> Self {
        Self {
            counts: [0; MAX_BITS + 1],
            symbols: [0; N],
            table: [0; TABLE_LEN],
            table_ready: true,
            slow_hits: 0,
        }
    }

    #[inline]
    fn build(&mut self, lengths: &[u8], kind: TreeKind) -> Result<(), DeflateError> {
        build_huffman_counts(lengths, kind, &mut self.counts, &mut self.symbols)?;
        populate_huffman_table(FAST_BITS, &self.counts, &self.symbols, &mut self.table);
        self.table_ready = true;
        self.slow_hits = 0;
        Ok(())
    }

    #[inline]
    fn build_lazy(&mut self, lengths: &[u8], kind: TreeKind) -> Result<(), DeflateError> {
        build_huffman_counts(lengths, kind, &mut self.counts, &mut self.symbols)?;
        self.table_ready = false;
        self.slow_hits = 0;
        Ok(())
    }

    #[inline]
    fn ensure_table(&mut self) {
        if !self.table_ready {
            populate_huffman_table(FAST_BITS, &self.counts, &self.symbols, &mut self.table);
            self.table_ready = true;
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn lookup_sub(&self, entry: u16, bits: u64) -> u16 {
        let sub_bits = u32::from(entry & 0xF);
        let sub_off = (1usize << FAST_BITS) + usize::from((entry >> 4) & 0x07FF);
        let sub_idx = ((bits >> FAST_BITS) & ((1u64 << sub_bits) - 1)) as usize;
        self.table[sub_off + sub_idx]
    }

    #[inline]
    fn decode(&mut self, bit_buf: &mut u64, nbits: &mut u32) -> i32 {
        self.ensure_table();
        let mask = (1u64 << FAST_BITS) - 1;
        let mut entry = self.table[(*bit_buf & mask) as usize];
        if entry & SUBTABLE_FLAG != 0 {
            if (*nbits as usize) <= FAST_BITS {
                return DECODE_NEED_INPUT;
            }
            entry = self.lookup_sub(entry, *bit_buf);
        }
        if entry != 0 {
            let len = u32::from(entry & 0xF);
            if *nbits >= len {
                *bit_buf >>= len;
                *nbits -= len;
                return i32::from(entry >> 4);
            }
            return DECODE_NEED_INPUT;
        }
        decode_canonical(&self.counts, &self.symbols, bit_buf, nbits)
    }
}

fn build_huffman_counts(
    lengths: &[u8],
    kind: TreeKind,
    counts: &mut [u16; MAX_BITS + 1],
    symbols: &mut [u16],
) -> Result<(), DeflateError> {
    counts.fill(0);
    let mut total = 0usize;
    let mut max_len = 0u8;
    for &len in lengths {
        if len != 0 {
            let Some(slot) = counts.get_mut(usize::from(len)) else {
                return Err(DeflateError::InvalidHuffmanTree);
            };
            *slot += 1;
            total += 1;
            if len > max_len {
                max_len = len;
            }
        }
    }
    counts[0] = u16::from(max_len);

    if total == 0 {
        if kind == TreeKind::Dist {
            return Ok(());
        }
        return Err(DeflateError::InvalidHuffmanTree);
    }

    let mut left: i32 = 1;
    for &c in &counts[1..=MAX_BITS] {
        left = (left << 1) - i32::from(c);
        if left < 0 {
            return Err(DeflateError::InvalidHuffmanTree);
        }
    }
    // RFC 1951 §3.2.7 permits a single-symbol tree of length 1 (one unused code) for
    // literal/length and distance alphabets; all other incomplete trees are invalid.
    if left > 0 && !(kind != TreeKind::CodeLen && total == 1 && counts[1] == 1) {
        return Err(DeflateError::InvalidHuffmanTree);
    }

    let mut offsets = [0u16; MAX_BITS + 1];
    for len in 1..MAX_BITS {
        offsets[len + 1] = offsets[len] + counts[len];
    }
    for (sym, &len) in lengths.iter().enumerate() {
        if len != 0
            && let Some(slot) = offsets.get_mut(usize::from(len))
            && let Some(dst) = symbols.get_mut(usize::from(*slot))
        {
            *dst = sym as u16;
            *slot += 1;
        }
    }

    Ok(())
}

#[inline(never)]
fn populate_huffman_table(
    fast_bits: usize,
    counts: &[u16; MAX_BITS + 1],
    symbols: &[u16],
    table: &mut [u16],
) {
    let fast_size = 1usize << fast_bits;
    let max_len_usize = usize::from(counts[0]);
    if max_len_usize == 0 {
        table[..fast_size].fill(0);
        return;
    }
    if max_len_usize == 1 && counts[1] == 1 {
        // Single-symbol length-1 tree: code `0` maps to `symbols[0]`, code `1` is unused.
        table[0] = (symbols[0] << 4) | 1;
        table[1] = 0;
        let mut filled = 2usize;
        while filled < fast_size {
            table.copy_within(0..filled, filled);
            filled <<= 1;
        }
        return;
    }
    // Complete tree: write each code once at its bit-reversed index and replicate shorter codes
    // into higher LSB-first bits by doubling via `copy_within`.
    let mut code = 0u32;
    let mut idx = 0usize;
    let primary_end = fast_bits.min(max_len_usize);
    let mut filled = 0usize;
    for (len, &count) in counts.iter().enumerate().take(primary_end + 1).skip(1) {
        if filled != 0 {
            table.copy_within(0..filled, filled);
            filled <<= 1;
        }
        if count != 0 {
            if filled == 0 {
                filled = 1usize << len;
            }
            for _ in 0..count {
                let sym = symbols[idx];
                idx += 1;
                let rev = rev_bits(code, len);
                table[rev] = (sym << 4) | (len as u16);
                code += 1;
            }
        }
        code <<= 1;
    }
    if filled != 0 {
        while filled < fast_size {
            table.copy_within(0..filled, filled);
            filled <<= 1;
        }
    }

    // Because canonical codes are strictly increasing when left-aligned, all codes sharing a
    // `fast_bits`-bit prefix are visited contiguously; every tree with `max_len > 1` is complete.
    if max_len_usize > fast_bits {
        let mut sub_used = 0usize;
        let mut cur_prefix = u32::MAX;
        let mut cur_base = 0usize;
        let mut cur_sub_size = 0usize;
        let mut cur_valid = false;
        for len in (fast_bits + 1)..=max_len_usize {
            let count = usize::from(counts[len]);
            let sub_len = len - fast_bits;
            let step = 1usize << sub_len;
            for k in 0..count {
                let sym = symbols[idx];
                idx += 1;
                let prefix = code >> sub_len;
                if prefix != cur_prefix {
                    cur_prefix = prefix;
                    let mut sb = sub_len;
                    let mut rem = 1usize << sb;
                    let mut avail = count - k;
                    while avail < rem && fast_bits + sb < max_len_usize {
                        rem = (rem - avail) << 1;
                        sb += 1;
                        avail = usize::from(counts[fast_bits + sb]);
                    }
                    let sub_size = 1usize << sb;
                    let rev_prefix = (prefix.reverse_bits() >> (32 - fast_bits)) as usize;
                    if sub_used < 0x0800 && fast_size + sub_used + sub_size <= table.len() {
                        cur_base = fast_size + sub_used;
                        cur_sub_size = sub_size;
                        table[rev_prefix] = SUBTABLE_FLAG | ((sub_used as u16) << 4) | (sb as u16);
                        sub_used += sub_size;
                        cur_valid = true;
                    } else {
                        table[rev_prefix] = 0;
                        cur_valid = false;
                    }
                }
                if cur_valid {
                    let rev = rev_bits(code, len);
                    let mut slot = rev >> fast_bits;
                    let entry = (sym << 4) | (len as u16);
                    while slot < cur_sub_size {
                        table[cur_base + slot] = entry;
                        slot += step;
                    }
                }
                code += 1;
            }
            code <<= 1;
        }
    }
}

fn decode_canonical(
    counts: &[u16; MAX_BITS + 1],
    symbols: &[u16],
    bit_buf: &mut u64,
    nbits: &mut u32,
) -> i32 {
    let max_len = usize::from(counts[0]);
    let mut code = 0i32;
    let mut first = 0i32;
    let mut index = 0usize;
    let mut len = 1usize;
    while len <= max_len {
        if (len as u32) > *nbits {
            return DECODE_NEED_INPUT;
        }
        code |= ((*bit_buf >> (len - 1)) & 1) as i32;
        let count = i32::from(counts.get(len).copied().unwrap_or(0));
        if code - count < first {
            *bit_buf >>= len;
            *nbits -= len as u32;
            return symbols
                .get(index + (code - first) as usize)
                .map_or(DECODE_INVALID, |&s| i32::from(s));
        }
        index += count as usize;
        first = (first + count) << 1;
        code <<= 1;
        len += 1;
    }
    DECODE_INVALID
}

#[inline]
fn copy_match(output: &mut [u8], out_pos: usize, dist: usize, len: usize) {
    if dist >= len {
        output.copy_within(out_pos - dist..out_pos - dist + len, out_pos);
    } else if dist == 1 {
        let b = output[out_pos - 1];
        output[out_pos..out_pos + len].fill(b);
    } else {
        let mut copied = 0usize;
        while copied < len {
            let chunk = (len - copied).min(dist + copied);
            let src = out_pos - dist;
            output.copy_within(src..src + chunk, out_pos + copied);
            copied += chunk;
        }
    }
}

/// Fast match copy assuming `output.len() - out_pos >= 258 + 32` (`>= 290`) and
/// `1 <= dist <= out_pos`, `3 <= len <= 258`. May overwrite up to 31 scratch bytes past
/// `out_pos + len` inside the caller's remaining output slice.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn copy_match_fast(output: &mut [u8], out_pos: usize, dist: usize, len: usize) {
    if dist >= 16 {
        let (src, dst) = output.split_at_mut(out_pos);
        let start = out_pos - dist;
        dst[..16].copy_from_slice(&src[start..start + 16]);
        if len > 16 {
            copy_match_long(output, out_pos, dist, len);
        }
        return;
    }
    copy_match_lt16(output, out_pos, dist, len);
}

#[inline(never)]
fn copy_match_long(output: &mut [u8], out_pos: usize, dist: usize, len: usize) {
    let mut i = 16usize;
    if dist >= 32 {
        loop {
            let (s, d) = output.split_at_mut(out_pos + i);
            let st = out_pos + i - dist;
            d[..32].copy_from_slice(&s[st..st + 32]);
            i += 32;
            if i >= len {
                return;
            }
        }
    }
    loop {
        let (s, d) = output.split_at_mut(out_pos + i);
        let st = out_pos + i - dist;
        d[..16].copy_from_slice(&s[st..st + 16]);
        i += 16;
        if i >= len {
            return;
        }
    }
}

#[inline(never)]
fn copy_match_lt16(output: &mut [u8], out_pos: usize, dist: usize, len: usize) {
    let (src, dst) = output.split_at_mut(out_pos);
    let base = out_pos - dist;
    if dist == 1 {
        let pat = [src[base]; 32];
        let mut i = 0usize;
        loop {
            dst[i..i + 32].copy_from_slice(&pat);
            i += 32;
            if i >= len {
                return;
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if len <= dist {
        if dist >= 8 {
            dst[..8].copy_from_slice(&src[base..base + 8]);
            if len > 8 {
                dst[len - 8..len].copy_from_slice(&src[base + len - 8..base + len]);
            }
            return;
        }
        if dist >= 4 {
            dst[..4].copy_from_slice(&src[base..base + 4]);
            if len > 4 {
                dst[len - 4..len].copy_from_slice(&src[base + len - 4..base + len]);
            }
            return;
        }
    }
    let fill_pat = || {
        let mut p = [0u8; 16];
        for (i, slot) in p[..dist].iter_mut().enumerate() {
            *slot = src[base + i];
        }
        for i in dist..16 {
            p[i] = p[i - dist];
        }
        let mut step = dist;
        while step + dist <= 16 {
            step += dist;
        }
        (p, step)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (pat, step): ([u8; 16], usize) = match dist {
        2 => {
            let (a, b) = (src[base], src[base + 1]);
            ([a, b, a, b, a, b, a, b, a, b, a, b, a, b, a, b], 16)
        }
        3 => {
            let (a, b, c) = (src[base], src[base + 1], src[base + 2]);
            ([a, b, c, a, b, c, a, b, c, a, b, c, a, b, c, a], 15)
        }
        4 => {
            let (a, b, c, d) = (src[base], src[base + 1], src[base + 2], src[base + 3]);
            ([a, b, c, d, a, b, c, d, a, b, c, d, a, b, c, d], 16)
        }
        _ => fill_pat(),
    };
    #[cfg(target_arch = "wasm32")]
    let (pat, step): ([u8; 16], usize) = fill_pat();
    let mut i = 0usize;
    loop {
        dst[i..i + 16].copy_from_slice(&pat);
        i += step;
        if i >= len {
            return;
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn encode_lit_fast_nonlit(sym: u16, len: usize) -> u32 {
    if (257..=285).contains(&sym) {
        let li = usize::from(sym - 257);
        let lextra = u32::from(LEN_EXTRA[li]);
        let mask = (1u32 << lextra) - 1;
        let base = u32::from(LEN_BASE[li]);
        // Keep bits 12..14 zero so `bits.wrapping_shr(fe >> 8)` shifts by `len` without masking.
        (base << 19) | (mask << 14) | ((len as u32) << 8) | (len as u32 + lextra)
    } else {
        (u32::from(sym) << 20) | ((len as u32) << 16)
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn encode_dist_fast(sym: u16, len: usize) -> u64 {
    if sym < 30 {
        let di = usize::from(sym);
        let dextra = u32::from(DIST_EXTRA[di]);
        let base = u64::from(DIST_BASE[di]);
        let mask = (1u64 << dextra) - 1;
        // Bits 0..6: total (<= 22), 8..14: clen (<= 9), 16..31: base, 32..45: extra mask.
        (mask << 32) | (base << 16) | ((len as u64) << 8) | (len as u64 + u64::from(dextra))
    } else {
        0
    }
}

enum SlowLit {
    Literal(u8),
    Length(usize),
    Eob,
    Fallback,
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_lit_entry(
    litlen: &Huffman<288, LITLEN_FAST_BITS, LITLEN_TABLE_LEN>,
    mut entry: u16,
    bits: &mut u64,
    nb: &mut u32,
) -> Result<SlowLit, DeflateError> {
    if entry & SUBTABLE_FLAG != 0 {
        entry = litlen.lookup_sub(entry, *bits);
    }
    if entry == 0 {
        return Ok(SlowLit::Fallback);
    }
    let clen = u32::from(entry & 0xF);
    let sym = entry >> 4;
    *bits >>= clen;
    *nb -= clen;
    if sym < 256 {
        return Ok(SlowLit::Literal(sym as u8));
    }
    if sym == 256 {
        return Ok(SlowLit::Eob);
    }
    if sym > 285 {
        return Err(DeflateError::InvalidSymbol);
    }
    let li = usize::from(sym - 257);
    let lextra = u32::from(LEN_EXTRA[li]);
    let l = usize::from(LEN_BASE[li]) + (*bits & ((1u64 << lextra) - 1)) as usize;
    *bits >>= lextra;
    *nb -= lextra;
    Ok(SlowLit::Length(l))
}

#[cold]
#[inline(never)]
fn decode_lit_slow(
    litlen: &mut Huffman<288, LITLEN_FAST_BITS, LITLEN_TABLE_LEN>,
    entry: u16,
    mut bits: u64,
    mut nb: u32,
) -> Result<(SlowLit, u64, u32), DeflateError> {
    let res = if entry != 0 {
        decode_lit_entry(litlen, entry, &mut bits, &mut nb)?
    } else if litlen.table_ready || litlen.slow_hits >= 16 {
        litlen.ensure_table();
        let e = litlen.table[(bits & LITLEN_FAST_MASK) as usize];
        decode_lit_entry(litlen, e, &mut bits, &mut nb)?
    } else {
        litlen.slow_hits += 1;
        let s = decode_canonical(&litlen.counts, &litlen.symbols, &mut bits, &mut nb);
        if s < 0 {
            SlowLit::Fallback
        } else {
            let sym = s as u16;
            if sym < 256 {
                SlowLit::Literal(sym as u8)
            } else if sym == 256 {
                SlowLit::Eob
            } else if sym > 285 {
                return Err(DeflateError::InvalidSymbol);
            } else {
                let li = usize::from(sym - 257);
                let lextra = u32::from(LEN_EXTRA[li]);
                let l = usize::from(LEN_BASE[li]) + (bits & ((1u64 << lextra) - 1)) as usize;
                bits >>= lextra;
                nb -= lextra;
                SlowLit::Length(l)
            }
        }
    };
    Ok((res, bits, nb))
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_dist_entry(
    dist: &Huffman<32, DIST_FAST_BITS, DIST_TABLE_LEN>,
    bits: &mut u64,
    nb: &mut u32,
) -> Result<usize, DeflateError> {
    let mut dentry = dist.table[(*bits & DIST_FAST_MASK) as usize];
    if dentry & SUBTABLE_FLAG != 0 {
        dentry = dist.lookup_sub(dentry, *bits);
    }
    let dsym = if dentry != 0 {
        let dclen = u32::from(dentry & 0xF);
        *bits >>= dclen;
        *nb -= dclen;
        dentry >> 4
    } else {
        let d = decode_canonical(&dist.counts, &dist.symbols, bits, nb);
        if d < 0 {
            return Err(DeflateError::InvalidDistance);
        }
        d as u16
    };
    if dsym >= 30 {
        return Err(DeflateError::InvalidDistance);
    }
    let di = usize::from(dsym);
    let dextra = u32::from(DIST_EXTRA[di]);
    let d = usize::from(DIST_BASE[di]) + (*bits & ((1u64 << dextra) - 1)) as usize;
    *bits >>= dextra;
    *nb -= dextra;
    Ok(d)
}

#[cold]
#[inline(never)]
fn decode_dist_slow(
    dist: &mut Huffman<32, DIST_FAST_BITS, DIST_TABLE_LEN>,
    mut bits: u64,
    mut nb: u32,
) -> Result<(usize, u64, u32), DeflateError> {
    let d = if dist.table_ready || dist.slow_hits >= 8 {
        dist.ensure_table();
        decode_dist_entry(dist, &mut bits, &mut nb)?
    } else {
        dist.slow_hits += 1;
        let s = decode_canonical(&dist.counts, &dist.symbols, &mut bits, &mut nb);
        if !(0..30).contains(&s) {
            return Err(DeflateError::InvalidDistance);
        }
        let di = s as usize;
        let dextra = u32::from(DIST_EXTRA[di]);
        let val = usize::from(DIST_BASE[di]) + (bits & ((1u64 << dextra) - 1)) as usize;
        bits >>= dextra;
        nb -= dextra;
        val
    };
    Ok((d, bits, nb))
}

/// Speculatively decode 7 fixed-width 8-bit literals per refill when a block's
/// literal tree has `min_lit_len == 8` and `counts[8] >= 224`.
///
/// Because no literal is shorter than 8 bits (so no 2-literal pair fits in
/// `LIT_PAIR_BITS <= 14`), `(lit_fast[b] & 0xFF) == 0x48` holds if and only if
/// `b` is an 8-bit literal code. Returns `(bits, nb, ip, op, stop)` where
/// `stop == true` means EOF or `op > out_limit`; otherwise `nb & 63 >= 32` and
/// the next `lit_fast` entry is non-literal (`fe & 0xC0 == 0`).
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn decode_lit8_burst(
    lit_fast: &[u32; LIT_PAIR_SIZE],
    input: &[u8],
    output: &mut [u8],
    out_limit: usize,
    (mut bits, mut nb, mut ip, mut op): (u64, u32, usize, usize),
) -> (u64, u32, usize, usize, bool) {
    while op <= out_limit {
        let Some(chunk) = input.get(ip..).and_then(|s| s.first_chunk::<8>()) else {
            return (bits, nb, ip, op, true);
        };
        bits |= u64::from_le_bytes(*chunk).wrapping_shl(nb);
        ip += (((!nb) >> 3) & 7) as usize;
        nb |= 56;
        let Some(out_win) = output.get_mut(op..).and_then(|s| s.first_chunk_mut::<8>()) else {
            return (bits, nb, ip, op, true);
        };
        let e0 = lit_fast[(bits & 0xFF) as usize];
        let e1 = lit_fast[((bits >> 8) & 0xFF) as usize];
        let e2 = lit_fast[((bits >> 16) & 0xFF) as usize];
        let e3 = lit_fast[((bits >> 24) & 0xFF) as usize];
        let e4 = lit_fast[((bits >> 32) & 0xFF) as usize];
        let e5 = lit_fast[((bits >> 40) & 0xFF) as usize];
        let e6 = lit_fast[((bits >> 48) & 0xFF) as usize];
        let bad = (e0 ^ 0x48)
            | (e1 ^ 0x48)
            | (e2 ^ 0x48)
            | (e3 ^ 0x48)
            | (e4 ^ 0x48)
            | (e5 ^ 0x48)
            | (e6 ^ 0x48);
        if (bad & 0xFF) == 0 {
            out_win[0] = (e0 >> 8) as u8;
            out_win[1] = (e1 >> 8) as u8;
            out_win[2] = (e2 >> 8) as u8;
            out_win[3] = (e3 >> 8) as u8;
            out_win[4] = (e4 >> 8) as u8;
            out_win[5] = (e5 >> 8) as u8;
            out_win[6] = (e6 >> 8) as u8;
            bits >>= 56;
            nb = nb.wrapping_sub(56);
            op += 7;
            continue;
        }
        // Drain up to the first non-8-bit symbol (keeping `nb & 63 >= 32` if we exit).
        for slot in out_win.iter_mut().take(7) {
            if (nb & 63) < LIT_PAIR_BITS as u32 {
                break;
            }
            let e = lit_fast[(bits & LIT_PAIR_MASK) as usize];
            if e & 0xC0 == 0 {
                if (nb & 63) < 32 {
                    let Some(c2) = input.get(ip..).and_then(|s| s.first_chunk::<8>()) else {
                        return (bits, nb, ip, op, true);
                    };
                    bits |= u64::from_le_bytes(*c2).wrapping_shl(nb);
                    ip += (((!nb) >> 3) & 7) as usize;
                    nb |= 56;
                }
                return (bits, nb, ip, op, false);
            }
            // `min_lit_len == 8` guarantees every literal entry is a single byte.
            *slot = (e >> 8) as u8;
            op += 1;
            bits = bits.wrapping_shr(e);
            nb = nb.wrapping_sub(e);
            if (e & 0x3F) != 8 {
                break;
            }
        }
    }
    (bits, nb, ip, op, true)
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum State {
    ZlibHeader,
    BlockHeader,
    StoredHeader,
    StoredData,
    DynHeader,
    DynCodeLens,
    DynLengths,
    DynRepeat,
    Symbol,
    PendingLiteral,
    LenExtra,
    Dist,
    DistExtra,
    Copy,
    Checksum,
    Done,
}

/// Zero-heap streaming RFC 1950 (zlib) and RFC 1951 (raw DEFLATE) decompressor.
///
/// The caller owns the output buffer and must keep at least the trailing
/// `min(total_out, MAX_WINDOW_SIZE)` (32 KiB) previously emitted bytes immediately
/// preceding `output_pos` whenever sliding the buffer across [`Self::read`] calls.
#[derive(Clone)]
pub struct Decompressor {
    zlib: bool,
    state: State,
    is_final: bool,
    need_output: bool,
    hdist: u8,
    hclen: u8,
    extra: u8,
    pending_byte: u8,
    hlit: u16,
    idx: u16,
    cur_len: u16,
    cur_dist: u16,
    window_size: usize,
    bit_buf: u64,
    nbits: u32,
    adler: Adler32,
    total_in: u64,
    total_out: u64,
    lit_fast_ready: bool,
    /// `0` = standard 3-step burst, `1` = 8-bit parallel burst, `2` = prefix-fused `(hi, lo9)`.
    lit_mode: u8,
    simd_enabled: bool,
    compact_calls: u8,
    litlen: Huffman<288, LITLEN_FAST_BITS, LITLEN_TABLE_LEN>,
    /// Lazily populated 12-bit fast table for [`Self::decode_symbols_fast`].
    /// - `bits 6..8 != 0` (1..=3 fused literals): `bits 0..6` = total bit length (`1..=12`, so
    ///   `u64::wrapping_shr` and mod-64 `nb` subtraction need no mask), `bits 8..32` = up to 3
    ///   little-endian literal bytes.
    /// - `bits 6..8 == 0 && bits 0..6 != 0` (direct length `257..=285`): `bits 0..6` =
    ///   `clen + lextra` (`1..=19`), `bits 8..14` = `clen`, `bits 14..19` = `(1 << lextra) - 1`,
    ///   `bits 19..28` = `len_base`.
    /// - `bits 0..8 == 0` (slow path): `bits 16..32` = raw `u16` `litlen` entry.
    lit_fast: [u32; LIT_PAIR_SIZE],
    /// Lazily populated 9-bit direct distance table (`0` = fallback to `dist`).
    /// `bits 0..6` = `dclen + dextra` (`1..=22`), `bits 8..14` = `dclen`,
    /// `bits 16..31` = `dist_base`, `bits 32..45` = `(1 << dextra) - 1`.
    dist_fast: [u64; 1 << DIST_FAST_BITS],
    /// Holds the distance tree during block decoding and is temporarily reused for
    /// the 19-symbol code-length tree while parsing a dynamic block header.
    dist: Huffman<32, DIST_FAST_BITS, DIST_TABLE_LEN>,
    code_lengths: [u8; 320],
}

impl Default for Decompressor {
    fn default() -> Self {
        Self::new_zlib()
    }
}

impl Decompressor {
    /// Create a streaming RFC 1950 zlib decompressor (verifies header and Adler-32 trailer).
    #[inline]
    pub const fn new_zlib() -> Self {
        Self::new_with_mode(true)
    }

    /// Create a streaming RFC 1951 raw DEFLATE decompressor (no zlib header or trailer).
    #[inline]
    pub const fn new_deflate() -> Self {
        Self::new_with_mode(false)
    }

    #[inline]
    const fn new_with_mode(zlib: bool) -> Self {
        Self {
            zlib,
            state: if zlib {
                State::ZlibHeader
            } else {
                State::BlockHeader
            },
            is_final: false,
            need_output: false,
            hdist: 0,
            hclen: 0,
            extra: 0,
            pending_byte: 0,
            hlit: 0,
            idx: 0,
            cur_len: 0,
            cur_dist: 0,
            window_size: MAX_WINDOW_SIZE,
            bit_buf: 0,
            nbits: 0,
            adler: Adler32::new(),
            total_in: 0,
            total_out: 0,
            lit_fast_ready: false,
            lit_mode: 0,
            simd_enabled: false,
            compact_calls: 0,
            litlen: Huffman::empty(),
            lit_fast: [0; LIT_PAIR_SIZE],
            dist_fast: [0; 1 << DIST_FAST_BITS],
            dist: Huffman::empty(),
            code_lengths: [0; 320],
        }
    }

    /// Enable or disable opt-in isolated `libimg-simd` Adler-32 dispatch (clamped to `false` when
    /// compiled without the `simd` feature; off by default).
    #[inline]
    pub fn set_simd_enabled(&mut self, enabled: bool) {
        self.simd_enabled = cfg!(feature = "simd") && enabled;
    }

    /// Return `self` with opt-in isolated `libimg-simd` Adler-32 dispatch enabled or disabled.
    #[inline]
    pub fn with_simd_enabled(mut self, enabled: bool) -> Self {
        self.set_simd_enabled(enabled);
        self
    }

    /// Return `true` if opt-in isolated `libimg-simd` Adler-32 dispatch is active.
    #[inline]
    pub const fn simd_enabled(&self) -> bool {
        self.simd_enabled
    }

    /// Reset the decompressor to decode a fresh stream in the same mode (zlib or raw DEFLATE).
    pub fn reset(&mut self) {
        self.state = if self.zlib {
            State::ZlibHeader
        } else {
            State::BlockHeader
        };
        self.is_final = false;
        self.need_output = false;
        self.window_size = MAX_WINDOW_SIZE;
        self.bit_buf = 0;
        self.nbits = 0;
        self.adler.reset();
        self.total_in = 0;
        self.total_out = 0;
        self.lit_fast_ready = false;
        self.lit_mode = 0;
        self.compact_calls = 0;
    }

    /// Return `true` once the final block (and zlib Adler-32 trailer, if enabled) has finished.
    pub const fn is_done(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Return `true` if decoded output bytes are already buffered waiting for output space.
    pub const fn has_pending_output(&self) -> bool {
        matches!(self.state, State::PendingLiteral | State::Copy)
    }

    /// Return `true` if the most recent [`Self::read`] call stopped because it needed more
    /// output space (including stored-block stalls where unused input bytes were pushed back).
    pub const fn needs_output(&self) -> bool {
        self.need_output
    }

    /// Total compressed input bytes consumed so far (never counts trailing bytes past stream end).
    pub const fn total_in(&self) -> u64 {
        self.total_in
    }

    /// Total decompressed output bytes emitted so far.
    pub const fn total_out(&self) -> u64 {
        self.total_out
    }

    #[inline]
    fn refill(&mut self, input: &[u8], in_pos: &mut usize) {
        if self.nbits < 56
            && let Some(chunk) = input[*in_pos..].first_chunk::<8>()
        {
            let word = u64::from_le_bytes(*chunk);
            self.bit_buf |= word << self.nbits;
            let add = ((63 - self.nbits) >> 3) as usize;
            *in_pos += add;
            self.nbits += (add * 8) as u32;
            self.bit_buf &= (1u64 << self.nbits) - 1;
            return;
        }
        while self.nbits <= 55 && *in_pos < input.len() {
            self.bit_buf |= u64::from(input[*in_pos]) << self.nbits;
            self.nbits += 8;
            *in_pos += 1;
        }
    }

    #[inline]
    fn take_bits(&mut self, n: u32) -> i64 {
        if self.nbits < n {
            return -1;
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as i64;
        self.bit_buf >>= n;
        self.nbits -= n;
        val
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let drop = self.nbits & 7;
        self.bit_buf >>= drop;
        self.nbits -= drop;
    }

    fn finish_block(&mut self) {
        if self.is_final {
            self.align_to_byte();
            self.state = if self.zlib {
                State::Checksum
            } else {
                State::Done
            };
        } else {
            self.state = State::BlockHeader;
        }
    }

    fn init_fixed_lengths(&mut self) {
        self.code_lengths[..144].fill(8);
        self.code_lengths[144..256].fill(9);
        self.code_lengths[256..280].fill(7);
        self.code_lengths[280..288].fill(8);
        self.code_lengths[288..320].fill(5);
        self.hlit = 288;
        self.hdist = 32;
        self.idx = 320;
        self.state = State::DynLengths;
    }

    #[inline(never)]
    fn build_lit_fast(&mut self) {
        self.lit_mode = 0;
        let max_len = usize::from(self.litlen.counts[0]);
        if max_len == 1 && self.litlen.counts[1] == 1 {
            let sym = self.litlen.symbols[0];
            self.lit_fast[0] = if sym < 256 {
                (u32::from(sym) << 8) | (1 << 6) | 1
            } else {
                encode_lit_fast_nonlit(sym, 1)
            };
            self.lit_fast[1] = 0;
            let mut filled = 2usize;
            while filled < LIT_PAIR_SIZE {
                self.lit_fast.copy_within(0..filled, filled);
                filled <<= 1;
            }
        } else {
            let primary_end = LIT_PAIR_BITS.min(max_len);
            let mut code = 0u32;
            let mut idx = 0usize;
            let mut filled = 0usize;
            let mut min_lit_len = 0usize;
            let mut c9_start = 0u32;
            let mut c9_end = 0u32;
            // Packed `(rev << 16) | (sym << 8) | len`, sorted by non-decreasing `len`.
            let mut short_lits = [0u32; 256];
            let mut short_len = 0usize;

            for len in 1..=primary_end {
                if filled != 0 {
                    self.lit_fast.copy_within(0..filled, filled);
                    filled <<= 1;
                }
                let count = usize::from(self.litlen.counts[len]);
                if count != 0 {
                    if filled == 0 {
                        filled = 1usize << len;
                    }
                    if len == 9 {
                        c9_start = code;
                        c9_end = code;
                    }
                    for _ in 0..count {
                        let sym = self.litlen.symbols[idx];
                        idx += 1;
                        let rev = rev_bits(code, len);
                        if sym < 256 {
                            if len == 9 {
                                c9_end = code + 1;
                            }
                            if min_lit_len == 0 {
                                min_lit_len = len;
                            }
                            let packed = (u32::from(sym) << 8) | (len as u32);
                            if len + min_lit_len <= LIT_PAIR_BITS || len <= 8 {
                                short_lits[short_len] = ((rev as u32) << 16) | packed;
                                short_len += 1;
                            }
                            self.lit_fast[rev] = packed | (1 << 6);
                        } else {
                            self.lit_fast[rev] = encode_lit_fast_nonlit(sym, len);
                        }
                        code += 1;
                    }
                }
                code <<= 1;
            }
            if filled != 0 {
                while filled < LIT_PAIR_SIZE {
                    self.lit_fast.copy_within(0..filled, filled);
                    filled <<= 1;
                }
            }
            if max_len > LIT_PAIR_BITS {
                // Every remaining canonical prefix belongs to a code of length `> LIT_PAIR_BITS`.
                for prefix in (code >> 1)..(LIT_PAIR_SIZE as u32) {
                    let rev = rev_bits(prefix, LIT_PAIR_BITS);
                    self.lit_fast[rev] = 0;
                }
            }
            self.lit_mode = if min_lit_len == 8 && self.litlen.counts[8] >= 224 {
                1
            } else if cfg!(not(target_arch = "wasm32"))
                && (1..=8).contains(&min_lit_len)
                && c9_end - c9_start >= 128
            {
                2
            } else {
                0
            };

            if self.lit_mode == 2 {
                // Prefix-length fusion for `(hi, lo9)` pairs (up to 17 bits total) inside the
                // existing 12-bit `lit_fast` table! Canonical length-9 literals occupy the
                // contiguous range `[c9_start, c9_end)`. Whenever a literal `hi` of length
                // `l1 <= 8` is followed by a `rem = 12 - l1`-bit prefix whose every 9-bit
                // extension lies in `[c9_start, c9_end)`, we already know the exact combined
                // length `l1 + 9` from 12 bits alone. Store `(l1 << 16) | (sym_hi << 8) |
                // (2 << 6) | (l1 + 9)`: the decoder shifts `bits` by `l1 + 9` in one step
                // (zero extra branches or cmovs on the critical path) and fetches `sym_lo`
                // from `lit_fast[(bits >> l1) & 0x1FF] >> 8` off the critical path.
                let shorts = &short_lits[..short_len];
                for &a in shorts {
                    let l1 = (a & 0xFF) as usize;
                    if l1 > 8 {
                        break;
                    }
                    let s1 = a & 0xFF00;
                    let r1 = (a >> 16) as usize;
                    let entry = ((l1 as u32) << 16) | s1 | (2 << 6) | (l1 as u32 + 9);
                    let rem = LIT_PAIR_BITS - l1;
                    if rem < 9 {
                        let shift = 9 - rem;
                        let q_lo = c9_start.div_ceil(1u32 << shift);
                        let q_hi = c9_end >> shift;
                        for q in q_lo..q_hi {
                            self.lit_fast[r1 | (rev_bits(q, rem) << l1)] = entry;
                        }
                    } else {
                        let step = 1usize << (l1 + 9);
                        for q in c9_start..c9_end {
                            let mut slot = r1 | (rev_bits(q, 9) << l1);
                            while slot < LIT_PAIR_SIZE {
                                self.lit_fast[slot] = entry;
                                slot += step;
                            }
                        }
                    }
                }
            } else {
                // Fuse 2- and 3-literal prefixes directly from the sorted short-literal list so
                // high-entropy blocks (`min_lit_len * 2 > LIT_PAIR_BITS`) do zero pairing work.
                let shorts = &short_lits[..short_len];
                for &a in shorts {
                    let l1 = (a & 0xFF) as usize;
                    if l1 + min_lit_len > LIT_PAIR_BITS {
                        break;
                    }
                    let s1 = a & 0xFF00;
                    let r1 = (a >> 16) as usize;
                    for &b in shorts {
                        let l2 = (b & 0xFF) as usize;
                        let l12 = l1 + l2;
                        if l12 > LIT_PAIR_BITS {
                            break;
                        }
                        let r12 = r1 | (((b >> 16) as usize) << l1);
                        let s12 = s1 | ((b & 0xFF00) << 8);
                        let e12 = s12 | (2 << 6) | (l12 as u32);
                        if l12 == LIT_PAIR_BITS {
                            self.lit_fast[r12] = e12;
                            continue;
                        }
                        let step12 = 1usize << l12;
                        let mut slot = r12;
                        while slot < LIT_PAIR_SIZE {
                            self.lit_fast[slot] = e12;
                            slot += step12;
                        }
                        if l12 + min_lit_len <= LIT_PAIR_BITS {
                            for &c in shorts {
                                let l3 = (c & 0xFF) as usize;
                                let l123 = l12 + l3;
                                if l123 > LIT_PAIR_BITS {
                                    break;
                                }
                                let r123 = r12 | (((c >> 16) as usize) << l12);
                                let e123 = s12 | ((c & 0xFF00) << 16) | (3 << 6) | (l123 as u32);
                                let step123 = 1usize << l123;
                                let mut slot3 = r123;
                                while slot3 < LIT_PAIR_SIZE {
                                    self.lit_fast[slot3] = e123;
                                    slot3 += step123;
                                }
                            }
                        }
                    }
                }
            }
        }

        let dmax = usize::from(self.dist.counts[0]);
        let dsize = 1usize << DIST_FAST_BITS;
        if dmax == 0 {
            self.dist_fast.fill(0);
        } else if dmax == 1 && self.dist.counts[1] == 1 {
            self.dist_fast[0] = encode_dist_fast(self.dist.symbols[0], 1);
            self.dist_fast[1] = 0;
            let mut filled = 2usize;
            while filled < dsize {
                self.dist_fast.copy_within(0..filled, filled);
                filled <<= 1;
            }
        } else {
            let primary_end = DIST_FAST_BITS.min(dmax);
            let mut code = 0u32;
            let mut idx = 0usize;
            let mut filled = 0usize;
            for len in 1..=primary_end {
                if filled != 0 {
                    self.dist_fast.copy_within(0..filled, filled);
                    filled <<= 1;
                }
                let count = usize::from(self.dist.counts[len]);
                if count != 0 {
                    if filled == 0 {
                        filled = 1usize << len;
                    }
                    for _ in 0..count {
                        let sym = self.dist.symbols[idx];
                        idx += 1;
                        let rev = rev_bits(code, len);
                        self.dist_fast[rev] = encode_dist_fast(sym, len);
                        code += 1;
                    }
                }
                code <<= 1;
            }
            if filled != 0 {
                while filled < dsize {
                    self.dist_fast.copy_within(0..filled, filled);
                    filled <<= 1;
                }
            }
            if dmax > DIST_FAST_BITS {
                for prefix in (code >> 1)..(dsize as u32) {
                    self.dist_fast[rev_bits(prefix, DIST_FAST_BITS)] = 0;
                }
            }
        }
        self.lit_fast_ready = true;
    }

    /// Fast loop for decoding dynamic-block `litlen + dist` code lengths when at least 8 input
    /// bytes remain. RFC 1951 code-length codes are `<= 7` bits and complete, so every lookup in
    /// `self.dist.table` (9-bit primary) is a direct hit.
    #[inline(never)]
    fn decode_dyn_lengths_fast(
        &mut self,
        input: &[u8],
        in_pos: &mut usize,
        total: usize,
    ) -> Result<(), DeflateError> {
        let mut bits = self.bit_buf;
        let mut nb = self.nbits;
        let mut ip = *in_pos;
        let mut idx = usize::from(self.idx);

        while idx < total {
            if nb < 14 {
                let Some(chunk) = input.get(ip..).and_then(|s| s.first_chunk::<8>()) else {
                    break;
                };
                bits |= u64::from_le_bytes(*chunk) << nb;
                ip += ((63 - nb) >> 3) as usize;
                nb |= 56;
            }
            let entry = self.dist.table[(bits & DIST_FAST_MASK) as usize];
            if entry == 0 {
                return Err(DeflateError::InvalidHuffmanTree);
            }
            let clen = u32::from(entry & 0xF);
            let sym = entry >> 4;
            bits >>= clen;
            nb -= clen;
            if sym < 16 {
                self.code_lengths[idx] = sym as u8;
                idx += 1;
            } else {
                let (extra, base, val) = match sym {
                    16 => {
                        if idx == 0 {
                            return Err(DeflateError::InvalidHuffmanTree);
                        }
                        (2u32, 3usize, self.code_lengths[idx - 1])
                    }
                    17 => (3, 3, 0),
                    _ => (7, 11, 0),
                };
                let rep = base + (bits & ((1u64 << extra) - 1)) as usize;
                bits >>= extra;
                nb -= extra;
                let end = idx + rep;
                if end > total {
                    return Err(DeflateError::InvalidHuffmanTree);
                }
                self.code_lengths[idx..end].fill(val);
                idx = end;
            }
        }

        self.bit_buf = bits & ((1u64 << nb) - 1);
        self.nbits = nb;
        *in_pos = ip;
        self.idx = idx as u16;
        Ok(())
    }

    /// Compact 10-bit fast loop for small blocks/chunks (`< LIT_FAST_MIN_INPUT`), avoiding the
    /// 4096-entry `lit_fast` build while keeping 64-bit refills and [`copy_match_fast`].
    #[inline(never)]
    fn decode_symbols_compact(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        mut op: usize,
    ) -> Result<(usize, usize, bool), DeflateError> {
        self.litlen.ensure_table();
        self.dist.ensure_table();
        let mut bits = self.bit_buf;
        let mut nb = self.nbits;
        let mut ip = 0usize;
        let out_limit = output.len().saturating_sub(FAST_OUT_HEADROOM);
        let win = self.window_size;
        let mut hit_eob = false;

        while op <= out_limit {
            if nb < 48 {
                let Some(chunk) = input.get(ip..).and_then(|s| s.first_chunk::<8>()) else {
                    break;
                };
                bits |= u64::from_le_bytes(*chunk) << nb;
                ip += ((63 - nb) >> 3) as usize;
                nb |= 56;
            }
            let entry = self.litlen.table[(bits & LITLEN_FAST_MASK) as usize];
            if entry.wrapping_sub(1) < 0x0FFF {
                let clen = u32::from(entry & 0xF);
                output[op] = (entry >> 4) as u8;
                op += 1;
                bits >>= clen;
                nb -= clen;
                continue;
            }
            let len = match decode_lit_entry(&self.litlen, entry, &mut bits, &mut nb)? {
                SlowLit::Literal(b) => {
                    output[op] = b;
                    op += 1;
                    continue;
                }
                SlowLit::Length(l) => l,
                SlowLit::Eob => {
                    hit_eob = true;
                    break;
                }
                SlowLit::Fallback => break,
            };
            let dist = decode_dist_entry(&self.dist, &mut bits, &mut nb)?;
            if dist > op || dist > win {
                return Err(DeflateError::DistanceTooFarBack);
            }
            copy_match_fast(output, op, dist, len);
            op += len;
        }

        self.bit_buf = bits & ((1u64 << nb) - 1);
        self.nbits = nb;
        Ok((ip, op, hit_eob))
    }

    /// Fast-path loop using a 12-bit multi-literal table (up to 3 literals per lookup) with
    /// lookup-before-refill and mod-64 `nb` tracking (keeping refills and bit-count masks off
    /// the critical path). `output` is pre-sliced at `valid_start`.
    #[inline]
    fn decode_symbols_fast(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        op: usize,
    ) -> Result<(usize, usize, bool), DeflateError> {
        if !self.lit_fast_ready {
            self.build_lit_fast();
        }
        #[cfg(not(target_arch = "wasm32"))]
        match self.lit_mode {
            1 => return self.decode_symbols_fast_inner::<1>(input, output, op),
            2 => return self.decode_symbols_fast_inner::<2>(input, output, op),
            _ => {}
        }
        #[cfg(target_arch = "wasm32")]
        let _ = self.lit_mode;
        self.decode_symbols_fast_inner::<0>(input, output, op)
    }

    #[inline(never)]
    fn decode_symbols_fast_inner<const MODE: u8>(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        mut op: usize,
    ) -> Result<(usize, usize, bool), DeflateError> {
        let mut bits = self.bit_buf;
        // Only the low 6 bits of `nb` (`nb & 63`) hold the exact valid bit count (`0..=63`);
        // subtracting `fe`/`df` via `wrapping_sub` avoids masking on the critical path because
        // `nb & 63` is always strictly larger than the consumed bit count (no borrow from bit 6).
        let mut nb = self.nbits;
        let mut ip = 0usize;
        if output.len() < FAST_OUT_HEADROOM {
            return Ok((0, op, false));
        }
        let out_limit = output.len() - FAST_OUT_HEADROOM;
        let win = self.window_size;
        let mut hit_eob = false;

        let Some(first) = input.first_chunk::<8>() else {
            return Ok((0, op, false));
        };
        bits |= u64::from_le_bytes(*first).wrapping_shl(nb);
        ip += (((!nb) >> 3) & 7) as usize;
        nb |= 56;
        let mut fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];

        // Loop invariant: `nb & 63 >= 32` and `fe == self.lit_fast[(bits & LIT_PAIR_MASK)]`.
        'outer: while op <= out_limit {
            if fe & 0xC0 != 0 {
                if MODE == 1 {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let (b, n, i, o, stop) = decode_lit8_burst(
                            &self.lit_fast,
                            input,
                            output,
                            out_limit,
                            (bits, nb, ip, op),
                        );
                        bits = b;
                        nb = n;
                        ip = i;
                        op = o;
                        if stop {
                            break 'outer;
                        }
                        fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];
                    }
                } else if MODE == 2 {
                    // Prefix-fused `(hi, lo9)` burst: each entry consumes `<= 17` bits and
                    // emits 1 or 2 bytes (`sym_lo` fetched from the 2 KiB `lit_fast[..512]`
                    // slice off the critical path; overwritten when `k == 1`). Two steps
                    // consume `<= 34` bits, leaving `nb & 63 >= 22 >= 12` before refill.
                    'lit9: loop {
                        let Some(chunk) = input.get(ip..).and_then(|s| s.first_chunk::<8>()) else {
                            break 'outer;
                        };
                        bits |= u64::from_le_bytes(*chunk).wrapping_shl(nb);
                        ip += (((!nb) >> 3) & 7) as usize;
                        nb |= 56;
                        if fe & 0xC0 == 0 {
                            break 'lit9;
                        }
                        let out_win = &mut output[op..op + 8];

                        // Step 0: `nb >= 56` -> `>= 39 >= 32`.
                        let lo0_idx = (bits.wrapping_shr(fe >> 16) & 0x1FF) as usize;
                        bits = bits.wrapping_shr(fe);
                        nb = nb.wrapping_sub(fe);
                        out_win[0] = (fe >> 8) as u8;
                        out_win[1] = (self.lit_fast[lo0_idx] >> 8) as u8;
                        let k0 = ((fe >> 6) & 3) as usize;
                        fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];
                        if fe & 0xC0 == 0 {
                            op += k0;
                            break 'lit9;
                        }

                        // Step 1: `nb >= 39` -> `>= 22 >= 12`.
                        let lo1_idx = (bits.wrapping_shr(fe >> 16) & 0x1FF) as usize;
                        bits = bits.wrapping_shr(fe);
                        nb = nb.wrapping_sub(fe);
                        out_win[k0] = (fe >> 8) as u8;
                        out_win[k0 + 1] = (self.lit_fast[lo1_idx] >> 8) as u8;
                        op += k0 + ((fe >> 6) & 3) as usize;
                        fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];
                        if op > out_limit {
                            break 'outer;
                        }
                    }
                } else {
                    // Burst 3 fused literal lookups (`<= 3 * LIT_PAIR_BITS <= 42` bits,
                    // `<= 9` bytes) per refill, leaving `nb & 63 >= 14 >= LIT_PAIR_BITS`
                    // so the next `lit_fast` lookup starts before the refill.
                    'lit: loop {
                        let Some(chunk) = input.get(ip..).and_then(|s| s.first_chunk::<8>()) else {
                            break 'outer;
                        };
                        bits |= u64::from_le_bytes(*chunk).wrapping_shl(nb);
                        ip += (((!nb) >> 3) & 7) as usize;
                        nb |= 56;
                        let out_win = &mut output[op..op + 16];

                        bits = bits.wrapping_shr(fe);
                        nb = nb.wrapping_sub(fe);
                        out_win[0..4].copy_from_slice(&(fe >> 8).to_le_bytes());
                        let mut k = ((fe >> 6) & 3) as usize;
                        fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];
                        if fe & 0xC0 == 0 {
                            op += k;
                            break 'lit;
                        }

                        bits = bits.wrapping_shr(fe);
                        nb = nb.wrapping_sub(fe);
                        out_win[k..k + 4].copy_from_slice(&(fe >> 8).to_le_bytes());
                        k += ((fe >> 6) & 3) as usize;
                        fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];
                        if fe & 0xC0 == 0 {
                            op += k;
                            break 'lit;
                        }

                        bits = bits.wrapping_shr(fe);
                        nb = nb.wrapping_sub(fe);
                        out_win[k..k + 4].copy_from_slice(&(fe >> 8).to_le_bytes());
                        k += ((fe >> 6) & 3) as usize;
                        op += k;
                        fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];
                        if op > out_limit {
                            break 'outer;
                        }
                        if fe & 0xC0 == 0 {
                            let Some(c2) = input.get(ip..).and_then(|s| s.first_chunk::<8>())
                            else {
                                break 'outer;
                            };
                            bits |= u64::from_le_bytes(*c2).wrapping_shl(nb);
                            ip += (((!nb) >> 3) & 7) as usize;
                            nb |= 56;
                            break 'lit;
                        }
                    }
                }
            }

            // Here `nb & 63 >= 32` and `output.len() - op >= FAST_OUT_HEADROOM - 6 >= 314`.
            // Pre-load the next refill word before consuming `fe` so we can bail cleanly on EOF.
            let Some(chunk) = input.get(ip..).and_then(|s| s.first_chunk::<8>()) else {
                break 'outer;
            };
            let word = u64::from_le_bytes(*chunk);

            let len = if fe & 0x3F != 0 {
                let extra = bits.wrapping_shr(fe >> 8) as u32 & ((fe >> 14) & 0x1F);
                let l = ((fe >> 19) + extra) as usize;
                bits = bits.wrapping_shr(fe);
                nb = nb.wrapping_sub(fe);
                l
            } else {
                let (res, b, n) =
                    decode_lit_slow(&mut self.litlen, (fe >> 16) as u16, bits, nb & 63)?;
                bits = b;
                nb = n;
                match res {
                    SlowLit::Literal(byte) => {
                        output[op] = byte;
                        op += 1;
                        bits |= word.wrapping_shl(nb);
                        ip += (((!nb) >> 3) & 7) as usize;
                        nb |= 56;
                        fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];
                        continue 'outer;
                    }
                    SlowLit::Length(l) => l,
                    SlowLit::Eob => {
                        hit_eob = true;
                        break 'outer;
                    }
                    SlowLit::Fallback => break 'outer,
                }
            };

            // `nb & 63 >= 32 - 20 = 12 >= DIST_FAST_BITS`: issue distance lookup before refill.
            let df = self.dist_fast[(bits & DIST_FAST_MASK) as usize];
            bits |= word.wrapping_shl(nb);
            ip += (((!nb) >> 3) & 7) as usize;
            nb |= 56;

            if df != 0 {
                let extra = bits.wrapping_shr((df >> 8) as u32) & (df >> 32);
                let dist = (u64::from((df as u32) >> 16) + extra) as usize;
                bits = bits.wrapping_shr(df as u32);
                nb = nb.wrapping_sub(df as u32);
                if dist > op || dist > win {
                    return Err(DeflateError::DistanceTooFarBack);
                }
                // `nb & 63 >= 56 - 22 = 34 >= 32`.
                fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];
                copy_match_fast(output, op, dist, len);
                op += len;
            } else {
                let (dist, b, n) = decode_dist_slow(&mut self.dist, bits, nb & 63)?;
                bits = b;
                nb = n;
                if dist > op || dist > win {
                    return Err(DeflateError::DistanceTooFarBack);
                }
                copy_match_fast(output, op, dist, len);
                op += len;
                // `nb & 63 >= 56 - 28 = 28`: refill to keep full headroom.
                let Some(c2) = input.get(ip..).and_then(|s| s.first_chunk::<8>()) else {
                    break 'outer;
                };
                bits |= u64::from_le_bytes(*c2).wrapping_shl(nb);
                ip += (((!nb) >> 3) & 7) as usize;
                nb |= 56;
                fe = self.lit_fast[(bits & LIT_PAIR_MASK) as usize];
            }
        }

        // Mask off any speculative high bits loaded above `nb` by `word << nb`.
        let nb_lo = nb & 63;
        self.bit_buf = bits & ((1u64 << nb_lo) - 1);
        self.nbits = nb_lo;
        Ok((ip, op, hit_eob))
    }

    /// Decompress from `input` into `output[output_pos..]`, returning `(consumed, produced)`.
    ///
    /// `output[..output_pos]` must retain the trailing `min(total_out, 32 KiB)` bytes of
    /// already-decompressed output so backward references remain valid. Bytes in
    /// `output[output_pos + produced..]` may be used as scratch space.
    ///
    /// When `end_of_input` is `true` and the stream still needs more input bytes after
    /// producing `0` bytes in this call, returns [`DeflateError::UnexpectedEof`].
    /// Whole unused bytes are never consumed past the end of the stream.
    pub fn read(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        output_pos: usize,
        end_of_input: bool,
    ) -> Result<(usize, usize), DeflateError> {
        if output_pos > output.len() {
            return Err(DeflateError::InvalidOutputPosition);
        }
        let mut in_pos = 0usize;
        let mut out_pos = output_pos;
        let mut adler_pos = output_pos;
        // Clamp valid back-reference history to `min(out_pos, total_out + (out_pos - output_pos))`
        // so a caller passing `output_pos > total_out` cannot copy pre-existing buffer bytes.
        let valid_start = output_pos.saturating_sub(self.total_out.min(usize::MAX as u64) as usize);
        let mut need_input = false;
        self.need_output = false;

        macro_rules! need_bits {
            ($n:expr) => {{
                let v = self.take_bits($n);
                if v < 0 {
                    need_input = true;
                    break;
                }
                v as u32
            }};
        }

        loop {
            let skip_refill = matches!(
                self.state,
                State::StoredData | State::PendingLiteral | State::Copy | State::Done
            );
            if !skip_refill {
                self.refill(input, &mut in_pos);
            }
            match self.state {
                State::ZlibHeader => {
                    let hdr = need_bits!(16);
                    let cmf = hdr as u8;
                    let flg = (hdr >> 8) as u8;
                    let cinfo = cmf >> 4;
                    let check = (u16::from(cmf) << 8) | u16::from(flg);
                    if (cmf & 0x0F) != 8 || cinfo > 7 || !check.is_multiple_of(31) {
                        return Err(DeflateError::InvalidHeader);
                    }
                    if (flg & 0x20) != 0 {
                        return Err(DeflateError::PresetDictionaryUnsupported);
                    }
                    self.window_size = 1usize << (cinfo + 8);
                    self.state = State::BlockHeader;
                }
                State::BlockHeader => {
                    let hdr = need_bits!(3);
                    self.is_final = (hdr & 1) != 0;
                    match hdr >> 1 {
                        0 => {
                            self.align_to_byte();
                            self.state = State::StoredHeader;
                        }
                        1 => self.init_fixed_lengths(),
                        2 => self.state = State::DynHeader,
                        _ => return Err(DeflateError::InvalidBlockType),
                    }
                }
                State::StoredHeader => {
                    let v = need_bits!(32);
                    let len = v as u16;
                    if len != !((v >> 16) as u16) {
                        return Err(DeflateError::InvalidStoredLength);
                    }
                    self.cur_len = len;
                    self.state = State::StoredData;
                }
                State::StoredData => {
                    while self.cur_len > 0 && out_pos < output.len() && self.nbits >= 8 {
                        output[out_pos] = self.bit_buf as u8;
                        self.bit_buf >>= 8;
                        self.nbits -= 8;
                        out_pos += 1;
                        self.cur_len -= 1;
                    }
                    let n = usize::from(self.cur_len)
                        .min(output.len() - out_pos)
                        .min(input.len() - in_pos);
                    if n > 0 {
                        output[out_pos..out_pos + n].copy_from_slice(&input[in_pos..in_pos + n]);
                        in_pos += n;
                        out_pos += n;
                        self.cur_len -= n as u16;
                    }
                    if self.cur_len == 0 {
                        self.finish_block();
                    } else {
                        if self.nbits < 8 && in_pos == input.len() {
                            need_input = true;
                        } else {
                            self.need_output = true;
                        }
                        break;
                    }
                }
                State::DynHeader => {
                    let v = need_bits!(14);
                    let hlit = (v & 0x1F) as u16 + 257;
                    let hdist = ((v >> 5) & 0x1F) as u8 + 1;
                    if hlit > 286 || hdist > 30 {
                        return Err(DeflateError::InvalidHuffmanTree);
                    }
                    self.hlit = hlit;
                    self.hdist = hdist;
                    self.hclen = ((v >> 10) & 0x0F) as u8 + 4;
                    self.idx = 0;
                    self.code_lengths[..19].fill(0);
                    self.state = State::DynCodeLens;
                }
                State::DynCodeLens => {
                    let hclen = u16::from(self.hclen);
                    while self.idx < hclen && self.nbits >= 3 {
                        let len = (self.bit_buf & 7) as u8;
                        self.bit_buf >>= 3;
                        self.nbits -= 3;
                        if let Some(&pos) = CODE_LENGTH_ORDER.get(usize::from(self.idx)) {
                            self.code_lengths[usize::from(pos)] = len;
                        }
                        self.idx += 1;
                    }
                    if self.idx < hclen {
                        if in_pos == input.len() {
                            need_input = true;
                            break;
                        }
                    } else {
                        self.dist
                            .build(&self.code_lengths[..19], TreeKind::CodeLen)?;
                        self.idx = 0;
                        self.state = State::DynLengths;
                    }
                }
                State::DynLengths => {
                    let total = self.hlit + u16::from(self.hdist);
                    if self.idx < total && (self.nbits >= 14 || input.len() - in_pos >= 8) {
                        self.decode_dyn_lengths_fast(input, &mut in_pos, usize::from(total))?;
                        self.refill(input, &mut in_pos);
                    }
                    if self.idx < total {
                        let sym = self.dist.decode(&mut self.bit_buf, &mut self.nbits);
                        if sym == DECODE_NEED_INPUT {
                            need_input = true;
                            break;
                        }
                        if sym < 0 {
                            return Err(DeflateError::InvalidHuffmanTree);
                        }
                        if sym < 16 {
                            if let Some(slot) = self.code_lengths.get_mut(usize::from(self.idx)) {
                                *slot = sym as u8;
                            }
                            self.idx += 1;
                        } else {
                            self.pending_byte = sym as u8;
                            self.state = State::DynRepeat;
                        }
                    } else {
                        // RFC 1951 §3.2.7: symbol 256 (end-of-block) must be present.
                        let hl = usize::from(self.hlit);
                        let tot = usize::from(total);
                        let (Some(lit_slice), Some(dist_slice)) =
                            (self.code_lengths.get(..hl), self.code_lengths.get(hl..tot))
                        else {
                            return Err(DeflateError::InvalidHuffmanTree);
                        };
                        if self.code_lengths[256] == 0 {
                            return Err(DeflateError::InvalidHuffmanTree);
                        }
                        self.litlen.build_lazy(lit_slice, TreeKind::LitLen)?;
                        self.dist.build_lazy(dist_slice, TreeKind::Dist)?;
                        self.lit_fast_ready = false;
                        self.lit_mode = 0;
                        self.compact_calls = 0;
                        self.state = State::Symbol;
                    }
                }
                State::DynRepeat => {
                    let (extra, base, val) = match self.pending_byte {
                        16 => {
                            let Some(&prev) = self
                                .idx
                                .checked_sub(1)
                                .and_then(|i| self.code_lengths.get(usize::from(i)))
                            else {
                                return Err(DeflateError::InvalidHuffmanTree);
                            };
                            (2u32, 3u16, prev)
                        }
                        17 => (3, 3, 0),
                        _ => (7, 11, 0),
                    };
                    let end = self.idx + base + need_bits!(extra) as u16;
                    if end > self.hlit + u16::from(self.hdist) {
                        return Err(DeflateError::InvalidHuffmanTree);
                    }
                    let Some(span) = self
                        .code_lengths
                        .get_mut(usize::from(self.idx)..usize::from(end))
                    else {
                        return Err(DeflateError::InvalidHuffmanTree);
                    };
                    span.fill(val);
                    self.idx = end;
                    self.state = State::DynLengths;
                }
                State::Symbol => {
                    let in_rem = input.len() - in_pos;
                    if in_rem >= 8 && output.len() - out_pos >= FAST_OUT_HEADROOM {
                        let out_rel = out_pos - valid_start;
                        let (used, new_rel, hit_eob) = if self.lit_fast_ready
                            || in_rem >= LIT_FAST_MIN_INPUT
                            || self.compact_calls >= 2
                        {
                            self.decode_symbols_fast(
                                &input[in_pos..],
                                &mut output[valid_start..],
                                out_rel,
                            )?
                        } else {
                            self.compact_calls = self.compact_calls.saturating_add(1);
                            self.decode_symbols_compact(
                                &input[in_pos..],
                                &mut output[valid_start..],
                                out_rel,
                            )?
                        };
                        in_pos += used;
                        out_pos = valid_start + new_rel;
                        if hit_eob {
                            self.finish_block();
                            continue;
                        }
                        self.refill(input, &mut in_pos);
                    }
                    let sym = self.litlen.decode(&mut self.bit_buf, &mut self.nbits);
                    if sym == DECODE_NEED_INPUT {
                        need_input = true;
                        break;
                    }
                    if !(0..=285).contains(&sym) {
                        return Err(DeflateError::InvalidSymbol);
                    }
                    if sym < 256 {
                        if let Some(dst) = output.get_mut(out_pos) {
                            *dst = sym as u8;
                            out_pos += 1;
                        } else {
                            self.pending_byte = sym as u8;
                            self.state = State::PendingLiteral;
                            self.need_output = true;
                            break;
                        }
                    } else if sym == 256 {
                        self.finish_block();
                    } else {
                        let i = (sym - 257) as usize;
                        self.cur_len = LEN_BASE[i];
                        self.extra = LEN_EXTRA[i];
                        self.state = State::LenExtra;
                    }
                }
                State::PendingLiteral => {
                    let Some(dst) = output.get_mut(out_pos) else {
                        self.need_output = true;
                        break;
                    };
                    *dst = self.pending_byte;
                    out_pos += 1;
                    self.state = State::Symbol;
                }
                State::LenExtra => {
                    self.cur_len += need_bits!(u32::from(self.extra)) as u16;
                    self.state = State::Dist;
                }
                State::Dist => {
                    let d = self.dist.decode(&mut self.bit_buf, &mut self.nbits);
                    if d == DECODE_NEED_INPUT {
                        need_input = true;
                        break;
                    }
                    if !(0..30).contains(&d) {
                        return Err(DeflateError::InvalidDistance);
                    }
                    let i = d as usize;
                    self.cur_dist = DIST_BASE[i];
                    self.extra = DIST_EXTRA[i];
                    self.state = State::DistExtra;
                }
                State::DistExtra => {
                    self.cur_dist += need_bits!(u32::from(self.extra)) as u16;
                    self.state = State::Copy;
                }
                State::Copy => {
                    let d = usize::from(self.cur_dist);
                    if d > out_pos - valid_start || d > self.window_size {
                        return Err(DeflateError::DistanceTooFarBack);
                    }
                    let n = usize::from(self.cur_len).min(output.len() - out_pos);
                    copy_match(output, out_pos, d, n);
                    out_pos += n;
                    self.cur_len -= n as u16;
                    if self.cur_len == 0 {
                        self.state = State::Symbol;
                    } else {
                        self.need_output = true;
                        break;
                    }
                }
                State::Checksum => {
                    let raw_le = need_bits!(32);
                    if let Some(span) = output.get(adler_pos..out_pos) {
                        self.adler.update_with_simd(span, self.simd_enabled);
                    }
                    adler_pos = out_pos;
                    if self.adler.finalize() != raw_le.swap_bytes() {
                        return Err(DeflateError::ChecksumMismatch);
                    }
                    self.state = State::Done;
                }
                State::Done => break,
            }
        }

        if self.zlib
            && adler_pos < out_pos
            && let Some(span) = output.get(adler_pos..out_pos)
        {
            self.adler.update_with_simd(span, self.simd_enabled);
        }

        // Return any whole unused bytes read during this call whenever we are not
        // waiting on more input, keeping `consumed` and `total_in` exact even with
        // trailing padding after the stream.
        if !need_input {
            let unget = (self.nbits as usize / 8).min(in_pos);
            in_pos -= unget;
            self.nbits -= (unget * 8) as u32;
            self.bit_buf &= (1u64 << self.nbits) - 1;
        }

        let produced = out_pos - output_pos;
        self.total_in = self.total_in.saturating_add(in_pos as u64);
        self.total_out = self.total_out.saturating_add(produced as u64);

        if need_input && end_of_input && produced == 0 {
            return Err(DeflateError::UnexpectedEof);
        }
        Ok((in_pos, produced))
    }
}

fn next_output_cap(cur: usize, input_len: usize, cap: usize) -> usize {
    let grown = if cur == 0 {
        input_len.saturating_mul(2).clamp(256, 64 * 1024)
    } else {
        cur.saturating_mul(2)
    };
    grown.min(cap)
}

fn decompress_bounded(
    input: &[u8],
    max_output: usize,
    zlib: bool,
) -> Result<Vec<u8>, DeflateError> {
    let mut dec = Decompressor::new_with_mode(zlib);
    let mut out = Vec::new();
    let mut in_pos = 0usize;
    let mut out_len = 0usize;
    while !dec.is_done() {
        let (consumed, produced) = dec.read(&input[in_pos..], &mut out, out_len, true)?;
        in_pos += consumed;
        out_len += produced;
        if dec.need_output {
            let next = next_output_cap(out.len(), input.len(), max_output);
            if next <= out.len() {
                return Err(DeflateError::OutputTooLarge);
            }
            out.try_reserve_exact(next - out.len())
                .map_err(|_| DeflateError::OutputTooLarge)?;
            out.resize(next, 0);
        }
    }
    out.truncate(out_len);
    Ok(out)
}

/// Decompress an RFC 1950 zlib stream, never allocating or emitting more than `max_output` bytes.
///
/// Exact-`max_output` streams still have their trailing Adler-32 checksum verified without
/// allocating an extra byte.
pub fn decompress_zlib_bounded(input: &[u8], max_output: usize) -> Result<Vec<u8>, DeflateError> {
    decompress_bounded(input, max_output, true)
}

/// Decompress an RFC 1951 raw DEFLATE stream, never allocating or emitting more than
/// `max_output` bytes.
pub fn decompress_deflate_bounded(
    input: &[u8],
    max_output: usize,
) -> Result<Vec<u8>, DeflateError> {
    decompress_bounded(input, max_output, false)
}

/// Decompress an RFC 1950 zlib stream directly into a caller-allocated slice `out`,
/// returning the number of decompressed bytes written and verifying the trailing Adler-32.
///
/// Returns [`DeflateError::OutputTooLarge`] if the stream produces more than `out.len()` bytes.
pub fn decompress_zlib_into(input: &[u8], out: &mut [u8]) -> Result<usize, DeflateError> {
    let mut dec = Decompressor::new_zlib();
    let mut in_pos = 0usize;
    let mut out_len = 0usize;
    while !dec.is_done() {
        let (consumed, produced) = dec.read(&input[in_pos..], out, out_len, true)?;
        in_pos += consumed;
        out_len += produced;
        if dec.need_output {
            return Err(DeflateError::OutputTooLarge);
        }
    }
    Ok(out_len)
}

/// Decompress an RFC 1950 zlib stream enforcing both `max_output` and `budget`.
///
/// Checks [`ResourceBudget::check_alloc_bytes`] before every output allocation growth and
/// [`ResourceBudget::check_decompressed_ratio`] once output exceeds 64 KiB (re-checked
/// against exact consumed zlib bytes at stream end so trailing padding cannot hide a bomb).
pub fn decompress_zlib_with_budget(
    input: &[u8],
    max_output: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let budget_cap = budget.max_live_bytes.min(budget.max_total_bytes);
    let cap = max_output.min(usize::try_from(budget_cap).unwrap_or(usize::MAX));
    let mut dec = Decompressor::new_zlib();
    let mut out = Vec::new();
    let mut in_pos = 0usize;
    let mut out_len = 0usize;
    while !dec.is_done() {
        let (consumed, produced) = dec
            .read(&input[in_pos..], &mut out, out_len, true)
            .map_err(|err| ImgError::malformed(err.as_str(), Some(in_pos as u64)))?;
        in_pos += consumed;
        out_len += produced;
        if out_len > RATIO_CHECK_FLOOR {
            budget.check_decompressed_ratio(input.len() as u64, out_len as u64)?;
        }
        if dec.need_output {
            let next = next_output_cap(out.len(), input.len(), cap);
            if next <= out.len() {
                let observed = (cap as u64).saturating_add(1);
                budget.check_alloc_bytes(observed)?;
                return Err(ImgError::malformed_bounds(
                    "zlib stream exceeds maximum output size",
                    Some(in_pos as u64),
                    max_output as u64,
                    observed,
                ));
            }
            budget.check_alloc_bytes(next as u64)?;
            out.try_reserve_exact(next - out.len()).map_err(|_| {
                ImgError::malformed_bounds(
                    "zlib output allocation failed",
                    Some(in_pos as u64),
                    cap as u64,
                    next as u64,
                )
            })?;
            out.resize(next, 0);
        }
    }
    if out_len > RATIO_CHECK_FLOOR {
        budget.check_decompressed_ratio(dec.total_in().max(1), out_len as u64)?;
    }
    out.truncate(out_len);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BitWriter {
        bytes: Vec<u8>,
        buf: u64,
        nb: u32,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                buf: 0,
                nb: 0,
            }
        }
        fn put(&mut self, val: u32, n: u32) {
            self.buf |= u64::from(val) << self.nb;
            self.nb += n;
            while self.nb >= 8 {
                self.bytes.push(self.buf as u8);
                self.buf >>= 8;
                self.nb -= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.nb > 0 {
                self.bytes.push(self.buf as u8);
            }
            self.bytes
        }
    }

    fn canonical_codes(lens: &[u8]) -> Vec<(u32, u32)> {
        let mut counts = [0u32; 16];
        for &l in lens {
            if l > 0 {
                counts[usize::from(l)] += 1;
            }
        }
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..16 {
            code = (code + counts[bits - 1]) << 1;
            next[bits] = code;
        }
        lens.iter()
            .map(|&l| {
                if l == 0 {
                    (0, 0)
                } else {
                    let c = next[usize::from(l)];
                    next[usize::from(l)] += 1;
                    (rev_bits(c, usize::from(l)) as u32, u32::from(l))
                }
            })
            .collect()
    }

    type DynToken = (u16, u32, u32, Option<(u16, u32, u32)>);

    /// Emit a single final RFC 1951 dynamic-Huffman block using a fixed 4-bit
    /// code-length alphabet covering symbols `0..=15` (so any valid `lit_lens`
    /// and `dist_lens` can be encoded directly without RLE).
    fn encode_dyn_block(lit_lens: &[u8], dist_lens: &[u8], tokens: &[DynToken]) -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.put(1, 1); // BFINAL
        bw.put(2, 2); // BTYPE = dynamic
        bw.put((lit_lens.len() - 257) as u32, 5);
        bw.put((dist_lens.len() - 1) as u32, 5);
        bw.put(19 - 4, 4); // HCLEN = 19
        let mut cl_lens = [0u8; 19];
        cl_lens[..16].fill(4);
        for &sym in &CODE_LENGTH_ORDER {
            bw.put(u32::from(cl_lens[usize::from(sym)]), 3);
        }
        let cl_codes = canonical_codes(&cl_lens);
        for &l in lit_lens.iter().chain(dist_lens.iter()) {
            let (c, n) = cl_codes[usize::from(l)];
            bw.put(c, n);
        }
        let lc = canonical_codes(lit_lens);
        let dc = canonical_codes(dist_lens);
        for &(sym, le, ln, dist) in tokens {
            let (c, n) = lc[usize::from(sym)];
            bw.put(c, n);
            if ln > 0 {
                bw.put(le, ln);
            }
            if let Some((ds, de, dn)) = dist {
                let (c, n) = dc[usize::from(ds)];
                bw.put(c, n);
                if dn > 0 {
                    bw.put(de, dn);
                }
            }
        }
        let (ec, en) = lc[256];
        bw.put(ec, en);
        bw.finish()
    }

    fn assert_oneshot_and_streaming(stream: &[u8], expected: &[u8], expect_mode: u8) {
        let mut dec = Decompressor::new_deflate();
        let mut out = vec![0u8; expected.len()];
        let (used, prod) = dec.read(stream, &mut out, 0, true).unwrap();
        assert_eq!(used, stream.len());
        assert_eq!(prod, expected.len());
        assert!(dec.is_done());
        assert_eq!(out, expected);
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(dec.lit_mode, expect_mode);
        #[cfg(target_arch = "wasm32")]
        let _ = expect_mode;

        // 1-byte input streaming exercises the compact/state-machine path.
        let mut sdec = Decompressor::new_deflate();
        let mut sout = vec![0u8; expected.len()];
        let (mut ip, mut op) = (0usize, 0usize);
        while !sdec.is_done() {
            let end = (ip + 1).min(stream.len());
            let eof = end == stream.len();
            let (u, p) = sdec.read(&stream[ip..end], &mut sout, op, eof).unwrap();
            ip += u;
            op += p;
        }
        assert_eq!(op, expected.len());
        assert_eq!(sout, expected);

        // Truncated input must fail cleanly without panicking.
        let mut tdec = Decompressor::new_deflate();
        let mut tout = vec![0u8; expected.len()];
        let trunc = &stream[..stream.len() - 10];
        let (u, p) = tdec.read(trunc, &mut tout, 0, false).unwrap();
        assert!(!tdec.is_done());
        assert!(tdec.read(&trunc[u..], &mut tout, p, true).is_err());
    }

    #[test]
    fn lit8_parallel_burst_and_lit9_prefix_fusion_and_dist9_slow() {
        // 1. lit_mode == 1: 250 length-8 literals + 6 length-9 literals + EOB(9) + 5 len-9 matches.
        // Kraft sum: 250/256 + 12/512 = 1.
        let mut l1 = [0u8; 262];
        l1[..250].fill(8);
        l1[250..262].fill(9);
        let d1 = [1u8; 1]; // single-symbol distance 1
        let mut expected = Vec::new();
        let mut tokens = Vec::new();
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..4000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if i > 16 && i % 311 == 0 {
                let b = *expected.last().unwrap();
                expected.extend([b, b, b]);
                tokens.push((257, 0, 0, Some((0, 0, 0))));
            } else {
                let b = (seed >> 56) as u8;
                expected.push(b);
                tokens.push((u16::from(b), 0, 0, None));
            }
        }
        let s1 = encode_dyn_block(&l1, &d1, &tokens);
        assert_oneshot_and_streaming(&s1, &expected, 1);

        // 2. lit_mode == 2: l1 spans 3..=8, c9_start=306 and c9_end=509 both unaligned,
        //    length-9 EOB & match symbols immediately at c9_end, and dmax = 12 (> DIST_FAST_BITS).
        // Kraft sum (units of 1/512): 64 + 64 + 64 + 32 + 20 + 62 + 203 + 3 = 512.
        let mut l2 = [0u8; 259];
        l2[0] = 3;
        l2[1..3].fill(4);
        l2[3..7].fill(5);
        l2[7..11].fill(6);
        l2[11..16].fill(7);
        l2[16..47].fill(8);
        l2[47..250].fill(9);
        l2[256..259].fill(9);
        // Distance tree with dmax = 12 (13 symbols: lens 1,2,3,4,5,6,7,8,9,10,11,12,12).
        let d2 = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12];
        let mut exp2 = Vec::new();
        let mut tok2 = Vec::new();
        for i in 0..4000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if exp2.len() >= 128 && i % 43 == 0 {
                // Cycle through dist symbols 8 (len 9), 9 (len 10), 10 (len 11), 11 (len 12)
                // to exercise both 9-bit direct hits and >8 slow_hits lazy table promotion.
                let ds = 8 + ((i / 43) % 4);
                let dist = usize::from(DIST_BASE[ds]);
                let dn = u32::from(DIST_EXTRA[ds]);
                for _ in 0..3 {
                    let b = exp2[exp2.len() - dist];
                    exp2.push(b);
                }
                tok2.push((257, 0, 0, Some((ds as u16, 0, dn))));
            } else {
                let hi = (i % 47) as u8;
                let lo = if i % 7 == 0 {
                    if i % 14 == 0 { 47 } else { 249 }
                } else {
                    ((seed >> 48) as usize % 250) as u8
                };
                exp2.push(hi);
                tok2.push((u16::from(hi), 0, 0, None));
                exp2.push(lo);
                tok2.push((u16::from(lo), 0, 0, None));
            }
        }
        let s2 = encode_dyn_block(&l2, &d2, &tok2);
        assert_oneshot_and_streaming(&s2, &exp2, 2);
    }
}
