//! Clean-room RFC 1950 (zlib) and RFC 1951 (DEFLATE) fast LZ77 + Huffman encoder (non-`wasm32`).
//!
//! Uses a compact match-sequence list (avoiding per-literal token storage and branching),
//! 4-way literal histograms (avoiding store-to-load forwarding stalls on skewed residuals),
//! 8-byte inline RLE + L1-resident adaptive 8-byte hash probing with backward match extension
//! (plus `O(1)` zero-run accumulation via [`Encoder::write_zeros`]) in
//! [`CompressionLevel::Fast`], hash chains with lazy matching in [`CompressionLevel::Default`]
//! and [`CompressionLevel::Best`], and a tree-combined branchless 64-bit unrolled Huffman
//! bitwriter under `#![forbid(unsafe_code)]`.

use super::{
    Adler32, CODE_LENGTH_ORDER, DIST_BASE, DIST_EXTRA, LEN_BASE, LEN_EXTRA, MAX_BITS,
    MAX_WINDOW_SIZE,
};

/// Maximum uncompressed bytes per emitted DEFLATE block (fits a single stored block `u16`).
const BLOCK_SIZE: usize = 65_535;
const MIN_MATCH: usize = 3;
const FAST_MIN_MATCH: usize = 8;
const MAX_MATCH: usize = 258;
const HASH_BITS: usize = 14;
const HASH_SIZE: usize = 1 << HASH_BITS;
/// L1D-resident (16 KiB) hash table used by [`CompressionLevel::Fast`] 8-byte probing.
const FAST_HASH_BITS: usize = 12;
const FAST_HASH_SIZE: usize = 1 << FAST_HASH_BITS;
/// Consecutive 8-byte hash misses before [`CompressionLevel::Fast`] enters RLE-first mode
/// (probing the hash table after every `FAST_RLE_PROBE_WORDS * 8` skipped bytes).
const FAST_RLE_MISS_THRESHOLD: usize = 32;
const FAST_RLE_PROBE_WORDS: usize = 16;
/// Minimum `write_zeros` run length that engages the `O(1)` zero-run accumulator.
const ZERO_RUN_MIN: usize = 64;
/// Maximum uncompressed bytes buffered in one `O(1)` zero-run dynamic Huffman block.
const ZERO_BLOCK_MAX_RAW: usize = 2 * 1024 * 1024;
/// Maximum inline slice absorbed via RLE into an open zero-run block without forcing a flush.
const ZERO_INLINE_MAX: usize = 4096;
/// Maximum pending literal bytes between RLE spans before flushing back to normal `Fast` mode.
const ZERO_MAX_PENDING_LITS: usize = 16_384;
const ZERO_MAX_TOTAL_LITS: usize = 65_536;
/// Minimum `Fast` block length to use stride-7 (`gcd(7, 24) = 1`) sampled literal histograms.
const FAST_SAMPLE_MIN_BLOCK: usize = 8192;
const WINDOW_MASK: usize = MAX_WINDOW_SIZE - 1;
const REBASE_THRESHOLD: u32 = 0xC000_0000;
const MAX_LITLEN_SYMS: usize = 286;
const MAX_DIST_SYMS: usize = 30;
const MAX_CODELEN_SYMS: usize = 19;
const MAX_CODELEN_BITS: usize = 7;

/// Compression effort level for [`Encoder`], [`compress_zlib`], and [`compress_deflate`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CompressionLevel {
    /// Uncompressed RFC 1951 stored blocks (`BTYPE = 0`).
    None,
    /// Fast greedy LZ77 with 8-byte inline RLE, L1-resident adaptive 8-byte hash probing, and
    /// best-of-3 block selection.
    Fast,
    /// Balanced LZ77 with short hash chains, lazy matching, and best-of-3 block selection.
    #[default]
    Default,
    /// Deeper LZ77 hash chains, lazy matching, and best-of-3 block selection.
    Best,
}

#[derive(Clone, Copy)]
struct LevelParams {
    max_chain: usize,
    nice_len: usize,
    lazy: bool,
    max_insert_len: usize,
}

impl CompressionLevel {
    const fn flevel(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Fast => 1,
            Self::Default => 2,
            Self::Best => 3,
        }
    }

    const fn params(self) -> Option<LevelParams> {
        match self {
            Self::None => None,
            Self::Fast => Some(LevelParams {
                max_chain: 1,
                nice_len: 32,
                lazy: false,
                max_insert_len: 4,
            }),
            Self::Default => Some(LevelParams {
                max_chain: 16,
                nice_len: 64,
                lazy: true,
                max_insert_len: 32,
            }),
            Self::Best => Some(LevelParams {
                max_chain: 128,
                nice_len: MAX_MATCH,
                lazy: true,
                max_insert_len: MAX_MATCH,
            }),
        }
    }
}

/// One literal run (length `<= BLOCK_SIZE`) immediately followed by one LZ77 backward match.
#[derive(Clone, Copy)]
struct MatchSeq {
    lit_len: u16,
    dist_m1: u16,
    len_m3: u8,
}

/// One short literal run followed by `zero_len >= 3` repeated bytes at `dist = 1`.
#[derive(Clone, Copy)]
struct ZeroSpan {
    lit_len: u16,
    zero_len: u32,
}

/// `O(1)` accumulator for long `0x00` runs interspersed with short literal/RLE slices
/// (e.g. identical PNG scanlines encoded as `[filter_byte, 0x00; row_bytes]` and sparse
/// transition rows between flat bands).
struct ZeroRunBuf {
    active: bool,
    lits: Vec<u8>,
    spans: Vec<ZeroSpan>,
    lit_freqs: [u32; MAX_LITLEN_SYMS],
    dist0_freq: u32,
    pending_lits: usize,
    raw_len: usize,
    last_byte: Option<u8>,
}

impl ZeroRunBuf {
    const fn new() -> Self {
        Self {
            active: false,
            lits: Vec::new(),
            spans: Vec::new(),
            lit_freqs: [0; MAX_LITLEN_SYMS],
            dist0_freq: 0,
            pending_lits: 0,
            raw_len: 0,
            last_byte: None,
        }
    }

    fn clear(&mut self) {
        self.active = false;
        self.lits.clear();
        self.spans.clear();
        self.lit_freqs.fill(0);
        self.dist0_freq = 0;
        self.pending_lits = 0;
        self.raw_len = 0;
        self.last_byte = None;
    }

    #[inline]
    fn push_lits(&mut self, data: &[u8]) {
        self.lits.extend_from_slice(data);
        for &b in data {
            self.lit_freqs[usize::from(b)] += 1;
        }
        self.pending_lits += data.len();
        self.raw_len += data.len();
        if let Some(&last) = data.last() {
            self.last_byte = Some(last);
        }
    }

    #[inline]
    fn push_repeat(&mut self, byte: u8, mut count: usize) {
        if count == 0 {
            return;
        }
        if self.last_byte != Some(byte) {
            self.lits.push(byte);
            self.lit_freqs[usize::from(byte)] += 1;
            self.pending_lits += 1;
            self.raw_len += 1;
            self.last_byte = Some(byte);
            count -= 1;
        }
        if count < MIN_MATCH {
            for _ in 0..count {
                self.lits.push(byte);
            }
            self.lit_freqs[usize::from(byte)] += count as u32;
            self.pending_lits += count;
            self.raw_len += count;
            return;
        }
        let z = count as u32;
        let (n258, t1, t2) = split_zero_run(z);
        self.lit_freqs[285] += n258;
        let mut matches = n258;
        if t1 != 0 {
            self.lit_freqs[257 + usize::from(LEN_CODE[usize::from(t1 - 3)])] += 1;
            matches += 1;
        }
        if t2 != 0 {
            self.lit_freqs[257 + usize::from(LEN_CODE[usize::from(t2 - 3)])] += 1;
            matches += 1;
        }
        self.dist0_freq += matches;
        self.spans.push(ZeroSpan {
            lit_len: self.pending_lits as u16,
            zero_len: z,
        });
        self.pending_lits = 0;
        self.raw_len += count;
    }

    /// Absorb a short slice (`<= ZERO_INLINE_MAX`) directly using 8-byte `dist = 1` RLE so
    /// alternating flat/transition rows (e.g. checkerboards or UI bands) stay in one block.
    fn push_data_rle(&mut self, data: &[u8]) {
        let mut anchor = 0usize;
        let mut pos = 0usize;
        let end = data.len();
        while pos + 8 <= end {
            let cur = read_u64(data, pos);
            if cur == cur.rotate_left(8) {
                let byte = cur as u8;
                let mut mpos = pos;
                while mpos > anchor && data[mpos - 1] == byte {
                    mpos -= 1;
                }
                if mpos > anchor {
                    self.push_lits(&data[anchor..mpos]);
                }
                let run = (pos + 8 - mpos) + const_run_len(data, pos + 8, end, byte);
                self.push_repeat(byte, run);
                pos = mpos + run;
                anchor = pos;
            } else {
                pos += 8;
            }
        }
        if anchor < end {
            self.push_lits(&data[anchor..end]);
        }
    }
}

/// Split `z >= 3` into `n258` full 258-byte matches plus up to two tail matches in `3..=257`.
#[inline(always)]
fn split_zero_run(z: u32) -> (u32, u16, u16) {
    debug_assert!(z >= 3);
    let q = z / 258;
    let r = z % 258;
    match r {
        0 => (q, 0, 0),
        1 => (q - 1, 256, 3),
        2 => (q - 1, 257, 3),
        _ => (q, r as u16, 0),
    }
}

struct BitWriter {
    out: Vec<u8>,
    len: usize,
    buf: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            len: 0,
            buf: 0,
            nbits: 0,
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        &self.out[..self.len]
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    fn take(&mut self) -> Vec<u8> {
        self.out.truncate(self.len);
        self.len = 0;
        std::mem::take(&mut self.out)
    }

    fn into_vec(mut self) -> Vec<u8> {
        self.out.truncate(self.len);
        self.out
    }

    #[inline(always)]
    fn ensure_spare(&mut self, add: usize) {
        let need = self.len + add;
        if need > self.out.len() {
            let cap = need.max(self.out.len().saturating_mul(2).min(need + 65_536));
            self.out.resize(cap, 0);
        }
    }

    #[inline(always)]
    fn push_byte(&mut self, b: u8) {
        if self.len == self.out.len() {
            self.out.push(b);
        } else {
            self.out[self.len] = b;
        }
        self.len += 1;
    }

    #[inline(always)]
    fn push_slice(&mut self, data: &[u8]) {
        let end = self.len + data.len();
        if end <= self.out.len() {
            self.out[self.len..end].copy_from_slice(data);
        } else {
            let in_place = self.out.len() - self.len;
            self.out[self.len..].copy_from_slice(&data[..in_place]);
            self.out.extend_from_slice(&data[in_place..]);
        }
        self.len = end;
    }

    #[inline(always)]
    fn write_bits(&mut self, bits: u32, count: u32) {
        self.buf |= u64::from(bits) << self.nbits;
        self.nbits += count;
        if self.nbits >= 32 {
            self.push_slice(&(self.buf as u32).to_le_bytes());
            self.buf >>= 32;
            self.nbits -= 32;
        }
    }

    fn flush_whole_bytes(&mut self) {
        while self.nbits >= 8 {
            self.push_byte(self.buf as u8);
            self.buf >>= 8;
            self.nbits -= 8;
        }
    }

    fn align_to_byte(&mut self) {
        self.flush_whole_bytes();
        if self.nbits > 0 {
            self.push_byte(self.buf as u8);
            self.buf = 0;
            self.nbits = 0;
        }
    }

    fn write_stored_block(&mut self, data: &[u8], is_final: bool) {
        debug_assert!(data.len() <= BLOCK_SIZE);
        self.write_bits(u32::from(is_final), 3);
        self.align_to_byte();
        let len = data.len() as u16;
        self.push_slice(&len.to_le_bytes());
        self.push_slice(&(!len).to_le_bytes());
        self.push_slice(data);
    }
}

#[inline(always)]
fn is_const_byte(slice: &[u8], byte: u8) -> bool {
    let pat = u64::from(byte) * 0x0101_0101_0101_0101;
    let (chunks, rem) = slice.as_chunks::<8>();
    for c in chunks {
        if u64::from_le_bytes(*c) != pat {
            return false;
        }
    }
    rem.iter().all(|&b| b == byte)
}

#[inline(always)]
fn read_u64(window: &[u8], pos: usize) -> u64 {
    let s = &window[pos..pos + 8];
    u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
}

#[inline(always)]
fn hash8(v: u64) -> usize {
    (v.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - FAST_HASH_BITS)) as usize
}

#[inline(always)]
fn const_run_len(w: &[u8], mut pos: usize, end: usize, byte: u8) -> usize {
    let pat = u64::from(byte) * 0x0101_0101_0101_0101;
    let start = pos;
    while pos + 32 <= end {
        let d0 = read_u64(w, pos) ^ pat;
        let d1 = read_u64(w, pos + 8) ^ pat;
        let d2 = read_u64(w, pos + 16) ^ pat;
        let d3 = read_u64(w, pos + 24) ^ pat;
        if (d0 | d1 | d2 | d3) != 0 {
            break;
        }
        pos += 32;
    }
    while pos + 8 <= end {
        let diff = read_u64(w, pos) ^ pat;
        if diff != 0 {
            return pos - start + (diff.trailing_zeros() as usize >> 3);
        }
        pos += 8;
    }
    while pos < end && w[pos] == byte {
        pos += 1;
    }
    pos - start
}

#[inline(always)]
fn hash3(window: &[u8], pos: usize) -> usize {
    let v = u32::from(window[pos])
        | (u32::from(window[pos + 1]) << 8)
        | (u32::from(window[pos + 2]) << 16);
    (v.wrapping_mul(0x1E35_A7BD) >> (32 - HASH_BITS)) as usize
}

#[inline(always)]
fn match_length_from(window: &[u8], a: usize, b: usize, mut len: usize, limit: usize) -> usize {
    while len + 8 <= limit
        && let (Some(ca), Some(cb)) = (
            window[a + len..].first_chunk::<8>(),
            window[b + len..].first_chunk::<8>(),
        )
    {
        let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
        if diff != 0 {
            return len + (diff.trailing_zeros() as usize >> 3);
        }
        len += 8;
    }
    while len < limit && window[a + len] == window[b + len] {
        len += 1;
    }
    len
}

const fn make_len_code_table() -> [u8; MAX_MATCH - MIN_MATCH + 1] {
    let mut table = [0u8; MAX_MATCH - MIN_MATCH + 1];
    let mut code = 0usize;
    while code < 28 {
        let base = LEN_BASE[code] as usize;
        let span = 1usize << LEN_EXTRA[code];
        let mut i = 0usize;
        while i < span {
            let l = base + i;
            if l < MAX_MATCH {
                table[l - MIN_MATCH] = code as u8;
            }
            i += 1;
        }
        code += 1;
    }
    table[MAX_MATCH - MIN_MATCH] = 28;
    table
}

static LEN_CODE: [u8; MAX_MATCH - MIN_MATCH + 1] = make_len_code_table();

#[inline(always)]
fn dist_code(dist_m1: u16) -> usize {
    let d = u32::from(dist_m1);
    if d < 4 {
        return d as usize;
    }
    let msb = 31 - d.leading_zeros();
    ((msb << 1) | ((d >> (msb - 1)) & 1)) as usize
}

#[inline]
const fn fixed_litlen_len(sym: usize) -> u8 {
    if sym <= 143 {
        8
    } else if sym <= 255 {
        9
    } else if sym <= 279 {
        7
    } else {
        8
    }
}

/// Build bit-reversed canonical Huffman codes from per-symbol bit lengths (RFC 1951 §3.2.2).
fn build_canonical_codes(lengths: &[u8], codes: &mut [u16]) {
    let mut bl_count = [0u16; MAX_BITS + 1];
    for &len in lengths {
        if len != 0 {
            bl_count[usize::from(len)] += 1;
        }
    }
    let mut next_code = [0u32; MAX_BITS + 1];
    let mut code = 0u32;
    for bits in 1..=MAX_BITS {
        code = (code + u32::from(bl_count[bits - 1])) << 1;
        next_code[bits] = code;
    }
    for (sym, &len) in lengths.iter().enumerate() {
        if len != 0 {
            let l = usize::from(len);
            let c = next_code[l];
            next_code[l] = c + 1;
            codes[sym] = (c.reverse_bits() >> (32 - l)) as u16;
        } else {
            codes[sym] = 0;
        }
    }
}

/// Compute length-limited Huffman bit lengths (`<= max_bits`) for `freqs`.
fn compute_code_lengths(
    freqs: &[u32],
    max_bits: usize,
    require_complete_single: bool,
    out: &mut [u8],
) {
    out.fill(0);
    let mut active = [(0u32, 0u16); MAX_LITLEN_SYMS];
    let mut n = 0usize;
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            active[n] = (f, sym as u16);
            n += 1;
        }
    }
    if n == 0 {
        return;
    }
    if n == 1 {
        let sym = usize::from(active[0].1);
        out[sym] = 1;
        if require_complete_single {
            let other = usize::from(sym == 0);
            out[other] = 1;
        }
        return;
    }

    active[..n].sort_unstable();

    let mut parent = [0u16; 2 * MAX_LITLEN_SYMS];
    let mut internal_freq = [0u64; MAX_LITLEN_SYMS];
    let mut leaf_i = 0usize;
    let mut int_i = 0usize;

    for int_end in 0..(n - 1) {
        let mut pick = || -> (u64, usize) {
            if leaf_i < n
                && (int_i == int_end || u64::from(active[leaf_i].0) <= internal_freq[int_i])
            {
                let res = (u64::from(active[leaf_i].0), leaf_i);
                leaf_i += 1;
                res
            } else {
                let res = (internal_freq[int_i], n + int_i);
                int_i += 1;
                res
            }
        };
        let (fa, a) = pick();
        let (fb, b) = pick();
        let node = n + int_end;
        internal_freq[int_end] = fa + fb;
        parent[a] = node as u16;
        parent[b] = node as u16;
    }

    let mut depth = [0u16; 2 * MAX_LITLEN_SYMS];
    for node in (0..(2 * n - 2)).rev() {
        depth[node] = depth[usize::from(parent[node])] + 1;
    }

    let mut bl_count = [0u16; MAX_BITS + 1];
    for &d in &depth[..n] {
        bl_count[usize::from(d).min(max_bits)] += 1;
    }

    let mut kraft = 0i32;
    for (bits, &c) in bl_count.iter().enumerate().take(max_bits + 1).skip(1) {
        kraft += i32::from(c) << (max_bits - bits);
    }
    let mut excess = kraft - (1i32 << max_bits);
    while excess > 0 {
        let mut bits = max_bits - 1;
        while bl_count[bits] == 0 {
            bits -= 1;
        }
        bl_count[bits] -= 1;
        bl_count[bits + 1] += 1;
        excess -= 1i32 << (max_bits - 1 - bits);
    }
    while excess < 0 {
        let deficit = -excess;
        let mut bits = 2usize;
        while bl_count[bits] == 0 || (1i32 << (max_bits - bits)) > deficit {
            bits += 1;
        }
        bl_count[bits] -= 1;
        bl_count[bits - 1] += 1;
        excess += 1i32 << (max_bits - bits);
    }
    debug_assert_eq!(excess, 0);

    let mut idx = 0usize;
    for bits in (1..=max_bits).rev() {
        for _ in 0..bl_count[bits] {
            out[usize::from(active[idx].1)] = bits as u8;
            idx += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct RleEntry {
    sym: u8,
    extra: u8,
    extra_bits: u8,
}

fn rle_encode_lengths(
    lengths: &[u8],
    out: &mut [RleEntry; MAX_LITLEN_SYMS + MAX_DIST_SYMS],
    cl_freqs: &mut [u32; MAX_CODELEN_SYMS],
) -> usize {
    cl_freqs.fill(0);
    let mut count = 0usize;
    let mut i = 0usize;
    while i < lengths.len() {
        let val = lengths[i];
        let mut run = 1usize;
        while i + run < lengths.len() && lengths[i + run] == val {
            run += 1;
        }
        i += run;
        if val == 0 {
            while run >= 11 {
                let take = run.min(138);
                out[count] = RleEntry {
                    sym: 18,
                    extra: (take - 11) as u8,
                    extra_bits: 7,
                };
                cl_freqs[18] += 1;
                count += 1;
                run -= take;
            }
            if run >= 3 {
                out[count] = RleEntry {
                    sym: 17,
                    extra: (run - 3) as u8,
                    extra_bits: 3,
                };
                cl_freqs[17] += 1;
                count += 1;
                run = 0;
            }
            for _ in 0..run {
                out[count] = RleEntry {
                    sym: 0,
                    extra: 0,
                    extra_bits: 0,
                };
                cl_freqs[0] += 1;
                count += 1;
            }
        } else {
            out[count] = RleEntry {
                sym: val,
                extra: 0,
                extra_bits: 0,
            };
            cl_freqs[usize::from(val)] += 1;
            count += 1;
            run -= 1;
            while run >= 3 {
                let take = run.min(6);
                out[count] = RleEntry {
                    sym: 16,
                    extra: (take - 3) as u8,
                    extra_bits: 2,
                };
                cl_freqs[16] += 1;
                count += 1;
                run -= take;
            }
            for _ in 0..run {
                out[count] = RleEntry {
                    sym: val,
                    extra: 0,
                    extra_bits: 0,
                };
                cl_freqs[usize::from(val)] += 1;
                count += 1;
            }
        }
    }
    count
}

#[inline(always)]
fn count_hist4(bytes: &[u8], h: &mut [[u32; 256]; 4]) {
    let (chunks, rem) = bytes.as_chunks::<4>();
    for c in chunks {
        h[0][usize::from(c[0])] += 1;
        h[1][usize::from(c[1])] += 1;
        h[2][usize::from(c[2])] += 1;
        h[3][usize::from(c[3])] += 1;
    }
    for &b in rem {
        h[0][usize::from(b)] += 1;
    }
}

/// Sample 1 in 7 literal bytes into 4 independent histograms. Because `gcd(7, 24) == 1`, this
/// visits every byte phase uniformly across interleaved `bpp` in `{1, 2, 3, 4, 6, 8}` (including
/// MSB/LSB alternation in 16-bit PNG scanlines).
#[inline(always)]
fn count_hist_sampled7(bytes: &[u8], h: &mut [[u32; 256]; 4]) {
    let (chunks, rem) = bytes.as_chunks::<28>();
    for c in chunks {
        h[0][usize::from(c[0])] += 1;
        h[1][usize::from(c[7])] += 1;
        h[2][usize::from(c[14])] += 1;
        h[3][usize::from(c[21])] += 1;
    }
    if let Some(&b) = rem.first() {
        h[0][usize::from(b)] += 1;
        if let Some(&b) = rem.get(7) {
            h[1][usize::from(b)] += 1;
            if let Some(&b) = rem.get(14) {
                h[2][usize::from(b)] += 1;
                if let Some(&b) = rem.get(21) {
                    h[3][usize::from(b)] += 1;
                }
            }
        }
    }
}

#[inline(always)]
fn flush_u64(dst: &mut [u8], wp: &mut usize, buf: &mut u64, nbits: &mut u32) {
    dst[*wp..*wp + 8].copy_from_slice(&buf.to_le_bytes());
    let bytes = *nbits >> 3;
    *wp += bytes as usize;
    *buf >>= bytes << 3;
    *nbits &= 7;
}

#[inline(always)]
fn emit_literals<const FOUR_AT_ONCE: bool>(
    lits: &[u8],
    lit_codes: &[u16; 256],
    lit_lens: &[u8; 256],
    dst: &mut [u8],
    wp: &mut usize,
    buf: &mut u64,
    nbits: &mut u32,
) {
    let mut b = *buf;
    let mut n = *nbits;
    let mut p = *wp;
    if FOUR_AT_ONCE {
        // Precondition: `max_lit_len <= 14`, so `c01`/`c23 <= 28` bits (fit in `u32`),
        // `c0123 <= 56` bits, and `7 + 56 = 63 < 64` bits (shift <= 56).
        // Separate `u16`/`u8` tables (768 B in L1D) drop mask/shift unpacking, and
        // tree-combining reduces the loop-carried `(b, n)` dependency to one merge per 4 bytes.
        let (chunks, rem) = lits.as_chunks::<4>();
        for c in chunks {
            let (i0, i1, i2, i3) = (
                usize::from(c[0]),
                usize::from(c[1]),
                usize::from(c[2]),
                usize::from(c[3]),
            );
            let l0 = u32::from(lit_lens[i0]);
            let l1 = u32::from(lit_lens[i1]);
            let l2 = u32::from(lit_lens[i2]);
            let l3 = u32::from(lit_lens[i3]);
            let c01 = u32::from(lit_codes[i0]) | (u32::from(lit_codes[i1]) << l0);
            let c23 = u32::from(lit_codes[i2]) | (u32::from(lit_codes[i3]) << l2);
            let l01 = l0 + l1;
            let c0123 = u64::from(c01) | (u64::from(c23) << l01);
            b |= c0123 << n;
            n += l01 + l2 + l3;
            dst[p..p + 8].copy_from_slice(&b.to_le_bytes());
            let bytes = n >> 3;
            p += bytes as usize;
            b >>= bytes << 3;
            n &= 7;
        }
        if !rem.is_empty() {
            for &ch in rem {
                let i = usize::from(ch);
                b |= u64::from(lit_codes[i]) << n;
                n += u32::from(lit_lens[i]);
            }
            flush_u64(dst, &mut p, &mut b, &mut n);
        }
    } else {
        // `max_lit_len <= 15`, so `7 + 3 * 15 = 52 < 64` bits (shift <= 48).
        let (chunks, rem) = lits.as_chunks::<3>();
        for c in chunks {
            let (i0, i1, i2) = (usize::from(c[0]), usize::from(c[1]), usize::from(c[2]));
            b |= u64::from(lit_codes[i0]) << n;
            n += u32::from(lit_lens[i0]);
            b |= u64::from(lit_codes[i1]) << n;
            n += u32::from(lit_lens[i1]);
            b |= u64::from(lit_codes[i2]) << n;
            n += u32::from(lit_lens[i2]);
            dst[p..p + 8].copy_from_slice(&b.to_le_bytes());
            let bytes = n >> 3;
            p += bytes as usize;
            b >>= bytes << 3;
            n &= 7;
        }
        if !rem.is_empty() {
            for &ch in rem {
                let i = usize::from(ch);
                b |= u64::from(lit_codes[i]) << n;
                n += u32::from(lit_lens[i]);
            }
            flush_u64(dst, &mut p, &mut b, &mut n);
        }
    }
    *buf = b;
    *nbits = n;
    *wp = p;
}

struct CodeTables<'a> {
    lit_codes: &'a [u16],
    lit_lens: &'a [u8],
    dist_codes: &'a [u16],
    dist_lens: &'a [u8],
}

struct LitLut {
    codes: [u16; 256],
    lens: [u8; 256],
}

fn emit_sequences_inner<const FOUR_AT_ONCE: bool, const RLE_ONLY: bool>(
    raw: &[u8],
    seqs: &[MatchSeq],
    lit: &LitLut,
    len_pack: &[u32; 256],
    tbl: &CodeTables<'_>,
    dst: &mut [u8],
    state: &mut (usize, u64, u32),
) {
    let (mut wp, mut buf, mut nbits) = *state;
    let mut rp = 0usize;
    for &seq in seqs {
        let ll = usize::from(seq.lit_len);
        if ll != 0 {
            emit_literals::<FOUR_AT_ONCE>(
                &raw[rp..rp + ll],
                &lit.codes,
                &lit.lens,
                dst,
                &mut wp,
                &mut buf,
                &mut nbits,
            );
            rp += ll;
        }
        if RLE_ONLY {
            // `len_pack` already embeds `dist = 1` (`dist_code = 0`, 0 extra bits):
            // `clen (<=15) + elen (<=5) + d0_len (<=5) <= 25` bits; `7 + 25 = 32 < 64`.
            let lp = len_pack[usize::from(seq.len_m3)];
            buf |= u64::from(lp & 0x01FF_FFFF) << nbits;
            nbits += lp >> 25;
        } else {
            // Full match: len_code (<=15) + len_extra (<=5) + dist_code (<=15) + dist_extra (<=13)
            // = <= 48 bits; with `nbits <= 7`, total <= 55 < 64 bits (single branchless flush).
            let lp = len_pack[usize::from(seq.len_m3)];
            buf |= u64::from(lp & 0x01FF_FFFF) << nbits;
            nbits += lp >> 25;

            let dc = dist_code(seq.dist_m1);
            buf |= u64::from(tbl.dist_codes[dc]) << nbits;
            nbits += u32::from(tbl.dist_lens[dc]);
            let dextra = u32::from(DIST_EXTRA[dc]);
            if dextra > 0 {
                let extra = u32::from(seq.dist_m1 + 1 - DIST_BASE[dc]);
                buf |= u64::from(extra) << nbits;
                nbits += dextra;
            }
        }
        flush_u64(dst, &mut wp, &mut buf, &mut nbits);
        rp += usize::from(seq.len_m3) + MIN_MATCH;
    }
    if rp < raw.len() {
        emit_literals::<FOUR_AT_ONCE>(
            &raw[rp..],
            &lit.codes,
            &lit.lens,
            dst,
            &mut wp,
            &mut buf,
            &mut nbits,
        );
    }
    buf |= u64::from(tbl.lit_codes[256]) << nbits;
    nbits += u32::from(tbl.lit_lens[256]);
    flush_u64(dst, &mut wp, &mut buf, &mut nbits);
    *state = (wp, buf, nbits);
}

fn pack_lit_and_len(
    tbl: &CodeTables<'_>,
    has_matches: bool,
    rle_only: bool,
) -> (LitLut, [u32; 256], u8) {
    let mut lit = LitLut {
        codes: [0; 256],
        lens: [0; 256],
    };
    lit.codes.copy_from_slice(&tbl.lit_codes[..256]);
    lit.lens.copy_from_slice(&tbl.lit_lens[..256]);
    let mut max_lit_len = 0u8;
    for &l in &lit.lens {
        if l > max_lit_len {
            max_lit_len = l;
        }
    }
    let mut len_pack = [0u32; 256];
    if has_matches {
        let (d0_code, d0_len) = if rle_only {
            (u32::from(tbl.dist_codes[0]), u32::from(tbl.dist_lens[0]))
        } else {
            (0, 0)
        };
        for (off, slot) in len_pack.iter_mut().enumerate() {
            let lc = usize::from(LEN_CODE[off]);
            let sym = 257 + lc;
            let clen = u32::from(tbl.lit_lens[sym]);
            let cbits = u32::from(tbl.lit_codes[sym]);
            let elen = u32::from(LEN_EXTRA[lc]);
            let ebits = u32::from((off + MIN_MATCH) as u16 - LEN_BASE[lc]);
            let le_len = clen + elen;
            let bits = cbits | (ebits << clen) | (d0_code << le_len);
            *slot = bits | ((le_len + d0_len) << 25);
        }
    }
    (lit, len_pack, max_lit_len)
}

fn emit_sequences(
    bw: &mut BitWriter,
    raw: &[u8],
    seqs: &[MatchSeq],
    tbl: &CodeTables<'_>,
    max_body_bits: u64,
    rle_only: bool,
) {
    let (lit_pack, len_pack, max_lit_len) = pack_lit_and_len(tbl, !seqs.is_empty(), rle_only);
    bw.flush_whole_bytes();
    let max_add = (max_body_bits as usize / 8) + 32;
    bw.ensure_spare(max_add);
    let start_len = bw.len;
    let dst = &mut bw.out[start_len..];
    let mut state = (0usize, bw.buf, bw.nbits);
    match (max_lit_len <= 14, rle_only) {
        (true, true) => emit_sequences_inner::<true, true>(
            raw, seqs, &lit_pack, &len_pack, tbl, dst, &mut state,
        ),
        (true, false) => emit_sequences_inner::<true, false>(
            raw, seqs, &lit_pack, &len_pack, tbl, dst, &mut state,
        ),
        (false, true) => emit_sequences_inner::<false, true>(
            raw, seqs, &lit_pack, &len_pack, tbl, dst, &mut state,
        ),
        (false, false) => emit_sequences_inner::<false, false>(
            raw, seqs, &lit_pack, &len_pack, tbl, dst, &mut state,
        ),
    }
    bw.len = start_len + state.0;
    bw.buf = state.1;
    bw.nbits = state.2;
}

fn emit_zero_spans(
    bw: &mut BitWriter,
    lits: &[u8],
    spans: &[ZeroSpan],
    tbl: &CodeTables<'_>,
    max_body_bits: u64,
) {
    let (lit_pack, len_pack, max_lit_len) = pack_lit_and_len(tbl, !spans.is_empty(), true);
    debug_assert!(max_lit_len <= 14);
    bw.flush_whole_bytes();
    let max_add = (max_body_bits as usize / 8) + 32;
    bw.ensure_spare(max_add);
    let start_len = bw.len;
    let dst = &mut bw.out[start_len..];
    let mut wp = 0usize;
    let mut buf = bw.buf;
    let mut nbits = bw.nbits;
    let mut lp_pos = 0usize;

    let full_pack = len_pack[255];
    let full_code = u64::from(full_pack & 0x01FF_FFFF);
    let full_len = full_pack >> 25;
    // Pack up to 4 full `(258, dist=1)` tokens per flush when `full_len <= 14` (`7 + 56 = 63`).
    let can_quad = full_len > 0 && full_len <= 14;
    let quad_code = if can_quad {
        let pair = full_code | (full_code << full_len);
        pair | (pair << (full_len * 2))
    } else {
        0
    };
    let quad_len = full_len * 4;

    for &sp in spans {
        let ll = usize::from(sp.lit_len);
        if ll != 0 {
            emit_literals::<true>(
                &lits[lp_pos..lp_pos + ll],
                &lit_pack.codes,
                &lit_pack.lens,
                dst,
                &mut wp,
                &mut buf,
                &mut nbits,
            );
            lp_pos += ll;
        }
        let (mut n258, t1, t2) = split_zero_run(sp.zero_len);
        if can_quad {
            while n258 >= 4 {
                buf |= quad_code << nbits;
                nbits += quad_len;
                flush_u64(dst, &mut wp, &mut buf, &mut nbits);
                n258 -= 4;
            }
        }
        while n258 > 0 {
            buf |= full_code << nbits;
            nbits += full_len;
            flush_u64(dst, &mut wp, &mut buf, &mut nbits);
            n258 -= 1;
        }
        if t1 != 0 {
            let tp = len_pack[usize::from(t1 - 3)];
            buf |= u64::from(tp & 0x01FF_FFFF) << nbits;
            nbits += tp >> 25;
            flush_u64(dst, &mut wp, &mut buf, &mut nbits);
        }
        if t2 != 0 {
            let tp = len_pack[usize::from(t2 - 3)];
            buf |= u64::from(tp & 0x01FF_FFFF) << nbits;
            nbits += tp >> 25;
            flush_u64(dst, &mut wp, &mut buf, &mut nbits);
        }
    }
    if lp_pos < lits.len() {
        emit_literals::<true>(
            &lits[lp_pos..],
            &lit_pack.codes,
            &lit_pack.lens,
            dst,
            &mut wp,
            &mut buf,
            &mut nbits,
        );
    }
    buf |= u64::from(tbl.lit_codes[256]) << nbits;
    nbits += u32::from(tbl.lit_lens[256]);
    flush_u64(dst, &mut wp, &mut buf, &mut nbits);
    bw.len = start_len + wp;
    bw.buf = buf;
    bw.nbits = nbits;
}

enum BlockPayload<'a> {
    Raw {
        raw: &'a [u8],
        seqs: &'a [MatchSeq],
        sampled: bool,
    },
    ZeroRuns {
        lits: &'a [u8],
        spans: &'a [ZeroSpan],
    },
}

fn emit_best_block(
    bw: &mut BitWriter,
    payload: BlockPayload<'_>,
    lit_freqs: &[u32; MAX_LITLEN_SYMS],
    dist_freqs: &[u32; MAX_DIST_SYMS],
    max_lit_bits: usize,
    is_final: bool,
) {
    let stored_bits = match payload {
        BlockPayload::Raw { raw, .. } => {
            let align_pad = (8 - ((bw.nbits + 3) & 7)) & 7;
            3 + u64::from(align_pad) + 32 + (raw.len() as u64) * 8
        }
        BlockPayload::ZeroRuns { .. } => u64::MAX,
    };

    let mut extra_bits = 0u64;
    for (lc, &f) in lit_freqs[257..].iter().enumerate() {
        extra_bits += u64::from(f) * u64::from(LEN_EXTRA[lc]);
    }
    for (dc, &f) in dist_freqs.iter().enumerate() {
        extra_bits += u64::from(f) * u64::from(DIST_EXTRA[dc]);
    }

    let mut fixed_bits = 3 + extra_bits;
    for (sym, &f) in lit_freqs.iter().enumerate() {
        fixed_bits += u64::from(f) * u64::from(fixed_litlen_len(sym));
    }
    for &f in dist_freqs {
        fixed_bits += u64::from(f) * 5;
    }

    let mut lit_lens = [0u8; MAX_LITLEN_SYMS];
    let mut dist_lens = [0u8; MAX_DIST_SYMS];
    compute_code_lengths(lit_freqs, max_lit_bits, false, &mut lit_lens);
    compute_code_lengths(dist_freqs, MAX_BITS, false, &mut dist_lens);

    let mut hlit = MAX_LITLEN_SYMS;
    while hlit > 257 && lit_lens[hlit - 1] == 0 {
        hlit -= 1;
    }
    let mut hdist = MAX_DIST_SYMS;
    while hdist > 1 && dist_lens[hdist - 1] == 0 {
        hdist -= 1;
    }

    let mut combined = [0u8; MAX_LITLEN_SYMS + MAX_DIST_SYMS];
    combined[..hlit].copy_from_slice(&lit_lens[..hlit]);
    combined[hlit..hlit + hdist].copy_from_slice(&dist_lens[..hdist]);

    let mut rle = [RleEntry {
        sym: 0,
        extra: 0,
        extra_bits: 0,
    }; MAX_LITLEN_SYMS + MAX_DIST_SYMS];
    let mut cl_freqs = [0u32; MAX_CODELEN_SYMS];
    let rle_len = rle_encode_lengths(&combined[..hlit + hdist], &mut rle, &mut cl_freqs);

    let mut cl_lens = [0u8; MAX_CODELEN_SYMS];
    compute_code_lengths(&cl_freqs, MAX_CODELEN_BITS, true, &mut cl_lens);

    let mut hclen = MAX_CODELEN_SYMS;
    while hclen > 4 && cl_lens[usize::from(CODE_LENGTH_ORDER[hclen - 1])] == 0 {
        hclen -= 1;
    }

    let mut dyn_bits = 3 + 14 + (hclen as u64) * 3 + extra_bits;
    for entry in &rle[..rle_len] {
        dyn_bits += u64::from(cl_lens[usize::from(entry.sym)]) + u64::from(entry.extra_bits);
    }
    for (sym, &f) in lit_freqs.iter().enumerate() {
        dyn_bits += u64::from(f) * u64::from(lit_lens[sym]);
    }
    for (dc, &f) in dist_freqs.iter().enumerate() {
        dyn_bits += u64::from(f) * u64::from(dist_lens[dc]);
    }

    let rle_only = hdist == 1;
    // When literal frequencies are sampled, `dyn_bits`/`fixed_bits` are estimates: reserve the
    // strict worst-case body bound (for `rle_only` with `max_lit_bits <= 14`, literals <= 14 bits
    // and `dist = 1` matches cover >= 3 bytes in <= 25 bits => <= 14 bits/byte, staying under
    // 128 KiB for a 64 KiB block; otherwise literals <= 15 bits and matches <= 48 bits for >= 3
    // bytes => <= 16 bits/byte, plus EOB) and roll back to a stored block if emission grows.
    let saved = (bw.len, bw.buf, bw.nbits);
    let bpb = if rle_only && max_lit_bits <= 14 {
        14u64
    } else {
        16u64
    };
    let body_bound = |est: u64, raw_len: usize, sampled: bool| -> u64 {
        if sampled {
            (raw_len as u64) * bpb + 64
        } else {
            est
        }
    };
    if let BlockPayload::Raw { raw, .. } = payload
        && stored_bits <= fixed_bits
        && stored_bits <= dyn_bits
    {
        bw.write_stored_block(raw, is_final);
        return;
    } else if fixed_bits <= dyn_bits {
        let mut flit_lens = [0u8; 288];
        for (sym, slot) in flit_lens.iter_mut().enumerate() {
            *slot = fixed_litlen_len(sym);
        }
        let mut flit_codes = [0u16; 288];
        build_canonical_codes(&flit_lens, &mut flit_codes);
        let fdist_lens = [5u8; 32];
        let mut fdist_codes = [0u16; 32];
        build_canonical_codes(&fdist_lens, &mut fdist_codes);

        bw.write_bits(u32::from(is_final) | (1 << 1), 3);
        let tbl = CodeTables {
            lit_codes: &flit_codes,
            lit_lens: &flit_lens,
            dist_codes: &fdist_codes,
            dist_lens: &fdist_lens,
        };
        match payload {
            BlockPayload::Raw { raw, seqs, sampled } => {
                let bound = body_bound(fixed_bits, raw.len(), sampled);
                emit_sequences(bw, raw, seqs, &tbl, bound, rle_only);
            }
            BlockPayload::ZeroRuns { lits, spans } => {
                emit_zero_spans(bw, lits, spans, &tbl, fixed_bits);
            }
        }
    } else {
        let mut cl_codes = [0u16; MAX_CODELEN_SYMS];
        let mut lit_codes = [0u16; MAX_LITLEN_SYMS];
        let mut dist_codes = [0u16; MAX_DIST_SYMS];
        build_canonical_codes(&cl_lens, &mut cl_codes);
        build_canonical_codes(&lit_lens, &mut lit_codes);
        build_canonical_codes(&dist_lens, &mut dist_codes);

        bw.write_bits(u32::from(is_final) | (2 << 1), 3);
        bw.write_bits((hlit - 257) as u32, 5);
        bw.write_bits((hdist - 1) as u32, 5);
        bw.write_bits((hclen - 4) as u32, 4);
        for &sym in &CODE_LENGTH_ORDER[..hclen] {
            bw.write_bits(u32::from(cl_lens[usize::from(sym)]), 3);
        }
        for entry in &rle[..rle_len] {
            let s = usize::from(entry.sym);
            bw.write_bits(u32::from(cl_codes[s]), u32::from(cl_lens[s]));
            if entry.extra_bits > 0 {
                bw.write_bits(u32::from(entry.extra), u32::from(entry.extra_bits));
            }
        }
        let tbl = CodeTables {
            lit_codes: &lit_codes,
            lit_lens: &lit_lens,
            dist_codes: &dist_codes,
            dist_lens: &dist_lens,
        };
        match payload {
            BlockPayload::Raw { raw, seqs, sampled } => {
                let bound = body_bound(dyn_bits, raw.len(), sampled);
                emit_sequences(bw, raw, seqs, &tbl, bound, rle_only);
            }
            BlockPayload::ZeroRuns { lits, spans } => {
                emit_zero_spans(bw, lits, spans, &tbl, dyn_bits);
            }
        }
    }
    if let BlockPayload::Raw {
        raw, sampled: true, ..
    } = payload
    {
        let emitted_bits =
            ((bw.len - saved.0) as u64) * 8 + u64::from(bw.nbits) - u64::from(saved.2);
        if emitted_bits > stored_bits {
            bw.len = saved.0;
            bw.buf = saved.1;
            bw.nbits = saved.2;
            bw.write_stored_block(raw, is_final);
        }
    }
}

fn zlib_header(level: CompressionLevel) -> [u8; 2] {
    let cmf = 0x78u8;
    let mut flg = level.flevel() << 6;
    let rem = ((u16::from(cmf) << 8) | u16::from(flg)) % 31;
    if rem != 0 {
        flg |= (31 - rem) as u8;
    }
    [cmf, flg]
}

/// Streaming RFC 1950 (zlib) and RFC 1951 (raw DEFLATE) encoder.
pub struct Encoder {
    zlib: bool,
    simd: bool,
    level: CompressionLevel,
    bw: BitWriter,
    adler: Adler32,
    total_in: u64,
    window: Vec<u8>,
    block_start: usize,
    base_pos: u32,
    fast_hash_miss: usize,
    head: Vec<u32>,
    prev: Vec<u32>,
    seqs: Vec<MatchSeq>,
    zbuf: ZeroRunBuf,
}

impl Encoder {
    /// Create a streaming RFC 1950 zlib encoder.
    pub fn new_zlib(level: CompressionLevel) -> Self {
        Self::new_with_mode(true, level)
    }

    /// Create a streaming RFC 1951 raw DEFLATE encoder.
    pub fn new_deflate(level: CompressionLevel) -> Self {
        Self::new_with_mode(false, level)
    }

    fn new_with_mode(zlib: bool, level: CompressionLevel) -> Self {
        let mut bw = BitWriter::new();
        if zlib {
            bw.push_slice(&zlib_header(level));
        }
        // `Fast` allocates its 16 KiB `head` lazily on the first block that probes the hash table
        // so tiny or pure-zero streams avoid unnecessary allocation and zeroing.
        let (head, prev) = match level.params() {
            None => (Vec::new(), Vec::new()),
            Some(p) if p.max_chain == 1 => (Vec::new(), Vec::new()),
            Some(_) => (vec![0u32; HASH_SIZE], vec![0u32; MAX_WINDOW_SIZE]),
        };
        Self {
            zlib,
            simd: false,
            level,
            bw,
            adler: Adler32::new(),
            total_in: 0,
            window: Vec::new(),
            block_start: 0,
            base_pos: 1,
            fast_hash_miss: 0,
            head,
            prev,
            seqs: Vec::new(),
            zbuf: ZeroRunBuf::new(),
        }
    }

    /// Enable or disable bit-exact SIMD Adler-32 acceleration (when `feature = "simd"` is enabled).
    ///
    /// Available on non-`wasm32` targets only (`#[cfg(not(target_arch = "wasm32"))]`).
    pub fn set_simd(&mut self, enabled: bool) {
        self.simd = enabled;
    }

    /// Reset the encoder to start a fresh stream, retaining allocated scratch buffers.
    pub fn reset(&mut self) {
        self.bw.clear();
        self.bw.buf = 0;
        self.bw.nbits = 0;
        if self.zlib {
            self.bw.push_slice(&zlib_header(self.level));
        }
        self.adler.reset();
        self.total_in = 0;
        self.window.clear();
        self.block_start = 0;
        self.base_pos = 1;
        self.fast_hash_miss = 0;
        self.head.fill(0);
        self.prev.fill(0);
        self.seqs.clear();
        if self.zbuf.active {
            self.zbuf.clear();
        }
    }

    /// Total uncompressed bytes passed to [`Self::write`] and [`Self::write_zeros`].
    pub const fn total_in(&self) -> u64 {
        self.total_in
    }

    /// Borrow the compressed bytes emitted so far.
    pub fn output(&self) -> &[u8] {
        self.bw.as_slice()
    }

    /// Drain and return all compressed bytes emitted so far.
    pub fn take_output(&mut self) -> Vec<u8> {
        self.bw.take()
    }

    /// Clear all compressed bytes emitted so far while retaining the output buffer capacity.
    ///
    /// Available on non-`wasm32` targets only (`#[cfg(not(target_arch = "wasm32"))]`).
    pub fn clear_output(&mut self) {
        self.bw.clear();
    }

    /// Append uncompressed `data` to the stream, emitting full 64 KiB blocks as needed.
    pub fn write(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.zlib {
            if data.len() == 1 {
                self.adler.update_byte(data[0]);
            } else {
                self.adler.update_with_simd(data, self.simd);
            }
        }
        self.total_in = self.total_in.saturating_add(data.len() as u64);

        if self.zbuf.active {
            if data.len() <= ZERO_INLINE_MAX
                && self.zbuf.pending_lits + data.len() <= ZERO_MAX_PENDING_LITS
                && self.zbuf.lits.len() + data.len() <= ZERO_MAX_TOTAL_LITS
                && self.zbuf.raw_len + data.len() <= ZERO_BLOCK_MAX_RAW
                && (data.len() <= 16
                    || self.zbuf.raw_len < 8192
                    || self.zbuf.lits.len() * 2 <= self.zbuf.raw_len)
            {
                if data.len() <= 16 {
                    self.zbuf.push_lits(data);
                } else {
                    self.zbuf.push_data_rle(data);
                }
                return;
            }
            self.flush_zero_block(false);
        }

        while !data.is_empty() {
            let pending = self.window.len() - self.block_start;
            let room = BLOCK_SIZE - pending;
            let take = data.len().min(room);
            self.window.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.window.len() - self.block_start == BLOCK_SIZE {
                self.flush_block(false);
            }
        }
    }

    /// Append `count` consecutive `0x00` bytes to the stream.
    ///
    /// Under [`CompressionLevel::Fast`], runs of `>= 64` zeros (or any run while a zero-run block
    /// is already open) update Adler-32 and record `dist = 1` RLE spans in `O(1)` time without
    /// materializing or copying zero bytes into the sliding window. Decompressed output is
    /// identical to calling [`Self::write`] with `count` zero bytes (wire framing may differ).
    ///
    /// Available on non-`wasm32` targets only (`#[cfg(not(target_arch = "wasm32"))]`).
    pub fn write_zeros(&mut self, mut count: usize) {
        if count == 0 {
            return;
        }
        if self.level != CompressionLevel::Fast || (!self.zbuf.active && count < ZERO_RUN_MIN) {
            const ZEROS: [u8; 256] = [0u8; 256];
            while count > 0 {
                let take = count.min(ZEROS.len());
                self.write(&ZEROS[..take]);
                count -= take;
            }
            return;
        }

        if !self.zbuf.active {
            if self.window.len() - self.block_start > ZERO_INLINE_MAX {
                self.flush_block(false);
            }
            if self.window.len() > self.block_start {
                self.zbuf.push_data_rle(&self.window[self.block_start..]);
            }
            self.discard_window();
            self.zbuf.active = true;
        }

        if self.zlib {
            self.adler.update_zeros(count);
        }
        self.total_in = self.total_in.saturating_add(count as u64);

        while count > 0 {
            let room = ZERO_BLOCK_MAX_RAW.saturating_sub(self.zbuf.raw_len);
            if room == 0 {
                self.flush_zero_block(false);
                self.zbuf.active = true;
                continue;
            }
            let take = count.min(room);
            self.zbuf.push_repeat(0, take);
            count -= take;
            if self.zbuf.raw_len >= ZERO_BLOCK_MAX_RAW
                || self.zbuf.lits.len() >= ZERO_MAX_TOTAL_LITS
                || self.zbuf.pending_lits > ZERO_MAX_PENDING_LITS
            {
                self.flush_zero_block(false);
                if count > 0 {
                    self.zbuf.active = true;
                }
            }
        }
    }

    /// Flush all pending input and emit a byte-aligned empty stored block (`00 00 ff ff`)
    /// so a streaming decoder can immediately recover every byte written so far.
    pub fn flush_sync(&mut self) {
        if self.zbuf.active {
            self.flush_zero_block(false);
        } else if self.window.len() > self.block_start {
            self.flush_block(false);
        }
        self.bw.write_stored_block(&[], false);
    }

    /// Finish the stream, emit the final DEFLATE block (and zlib Adler-32 trailer if
    /// enabled), and return the remaining buffered compressed bytes.
    pub fn finish(mut self) -> Vec<u8> {
        if self.zbuf.active {
            self.flush_zero_block(true);
        } else {
            self.flush_block(true);
        }
        self.bw.align_to_byte();
        if self.zlib {
            self.bw.push_slice(&self.adler.finalize().to_be_bytes());
        }
        self.bw.into_vec()
    }

    /// Drop buffered `Fast` window history and invalidate every prior `head` entry in `O(1)`.
    fn discard_window(&mut self) {
        let old_len = self.window.len() as u32;
        self.window.clear();
        self.block_start = 0;
        if let Some(next) = self.base_pos.checked_add(old_len.saturating_add(1))
            && next < REBASE_THRESHOLD
        {
            self.base_pos = next;
        } else {
            self.base_pos = 1;
            self.head.fill(0);
        }
    }

    fn flush_zero_block(&mut self, is_final: bool) {
        if self.zbuf.raw_len == 0 {
            self.zbuf.clear();
            if is_final {
                self.bw.write_bits(1 | (1 << 1), 3);
                self.bw.write_bits(0, 7);
            }
            return;
        }
        self.zbuf.lit_freqs[256] = 1;
        let mut dist_freqs = [0u32; MAX_DIST_SYMS];
        dist_freqs[0] = self.zbuf.dist0_freq;
        emit_best_block(
            &mut self.bw,
            BlockPayload::ZeroRuns {
                lits: &self.zbuf.lits,
                spans: &self.zbuf.spans,
            },
            &self.zbuf.lit_freqs,
            &dist_freqs,
            14,
            is_final,
        );
        self.zbuf.clear();
    }

    #[inline(always)]
    fn insert_hash3(&mut self, pos: usize) -> u32 {
        let h = hash3(&self.window, pos);
        let abs = self.base_pos + pos as u32;
        let cand = self.head[h];
        self.head[h] = abs;
        if !self.prev.is_empty() {
            self.prev[(abs as usize) & WINDOW_MASK] = cand;
        }
        cand
    }

    fn find_match(
        &self,
        pos: usize,
        mut cand: u32,
        block_end: usize,
        params: LevelParams,
    ) -> (usize, u16) {
        let limit = (block_end - pos).min(MAX_MATCH);
        if limit < MIN_MATCH {
            return (0, 0);
        }
        let w = self.window.as_slice();
        let abs = self.base_pos + pos as u32;
        let min_abs = abs
            .saturating_sub(MAX_WINDOW_SIZE as u32)
            .max(self.base_pos);
        let mut best_len = MIN_MATCH - 1;
        let mut best_dist = 0u16;
        let mut steps = params.max_chain;
        let w0 = w[pos];
        let w1 = w[pos + 1];
        let mut w_end = w[pos + best_len];

        while cand >= min_abs && steps > 0 {
            let cpos = (cand - self.base_pos) as usize;
            if w[cpos + best_len] == w_end && w[cpos] == w0 && w[cpos + 1] == w1 {
                let len = match_length_from(w, cpos, pos, 2, limit);
                if len > best_len {
                    best_len = len;
                    best_dist = (abs - cand) as u16;
                    if len >= params.nice_len || len == limit {
                        break;
                    }
                    w_end = w[pos + best_len];
                }
            }
            steps -= 1;
            if self.prev.is_empty() {
                break;
            }
            let next = self.prev[(cand as usize) & WINDOW_MASK];
            if next >= cand {
                break;
            }
            cand = next;
        }

        if best_len < MIN_MATCH || (best_len == MIN_MATCH && best_dist > 4096) {
            (0, 0)
        } else {
            (best_len, best_dist)
        }
    }

    fn parse_fast(
        &mut self,
        start: usize,
        end: usize,
        lit_freqs: &mut [u32; MAX_LITLEN_SYMS],
        dist_freqs: &mut [u32; MAX_DIST_SYMS],
    ) -> bool {
        if self.head.len() < FAST_HASH_SIZE {
            self.head.resize(FAST_HASH_SIZE, 0);
        }
        let w = self.window.as_slice();
        let head = &mut self.head[..FAST_HASH_SIZE];
        let base_pos = self.base_pos;
        let sampled = end - start >= FAST_SAMPLE_MIN_BLOCK;
        let mut hist = [[0u32; 256]; 4];
        let mut anchor = start;
        let mut pos = start;
        let mut miss = self.fast_hash_miss;
        let mut probe_cd = FAST_RLE_PROBE_WORDS;
        let mut total_lits = 0usize;

        while pos + FAST_MIN_MATCH <= end {
            // In RLE-first mode, advance 32 bytes (4 x u64) per iteration while no 8-byte word is
            // constant and no periodic hash probe is due.
            if miss >= FAST_RLE_MISS_THRESHOLD && probe_cd >= 4 {
                while probe_cd >= 4 && pos + 32 <= end {
                    let w0 = read_u64(w, pos);
                    let w1 = read_u64(w, pos + 8);
                    let w2 = read_u64(w, pos + 16);
                    let w3 = read_u64(w, pos + 24);
                    if (w0 == w0.rotate_left(8))
                        | (w1 == w1.rotate_left(8))
                        | (w2 == w2.rotate_left(8))
                        | (w3 == w3.rotate_left(8))
                    {
                        if w0 != w0.rotate_left(8) {
                            if w1 == w1.rotate_left(8) {
                                pos += 8;
                                probe_cd -= 1;
                            } else if w2 == w2.rotate_left(8) {
                                pos += 16;
                                probe_cd -= 2;
                            } else {
                                pos += 24;
                                probe_cd -= 3;
                            }
                        }
                        break;
                    }
                    pos += 32;
                    probe_cd -= 4;
                }
                if pos + FAST_MIN_MATCH > end {
                    break;
                }
            }

            let cur = read_u64(w, pos);
            let mut mpos = pos;
            let mut cpos;
            let mlen;

            // Fast inline 8-byte RLE check catches constant runs without touching the hash table.
            if cur == cur.rotate_left(8) {
                let byte = cur as u8;
                while mpos > anchor && w[mpos - 1] == byte {
                    mpos -= 1;
                }
                if mpos == 0 || w[mpos - 1] != byte {
                    // Emit the first byte of the run as a literal so `dist = 1` stays valid.
                    mpos += 1;
                }
                cpos = mpos - 1;
                mlen = (pos + FAST_MIN_MATCH - mpos)
                    + const_run_len(w, pos + FAST_MIN_MATCH, end, byte);
            } else {
                if miss >= FAST_RLE_MISS_THRESHOLD {
                    if probe_cd > 0 {
                        probe_cd -= 1;
                        pos += FAST_MIN_MATCH;
                        continue;
                    }
                    probe_cd = FAST_RLE_PROBE_WORDS;
                }
                let abs = base_pos + pos as u32;
                let h = hash8(cur);
                let cand = head[h];
                head[h] = abs;
                let min_abs = abs.saturating_sub(MAX_WINDOW_SIZE as u32).max(base_pos);
                let step = if miss >= FAST_RLE_MISS_THRESHOLD {
                    FAST_MIN_MATCH
                } else {
                    1 + (miss >> 2)
                };
                if cand < min_abs {
                    miss = (miss + 1).min(FAST_RLE_MISS_THRESHOLD);
                    pos += step;
                    continue;
                }
                cpos = (cand - base_pos) as usize;
                if read_u64(w, cpos) != cur {
                    miss = (miss + 1).min(FAST_RLE_MISS_THRESHOLD);
                    pos += step;
                    continue;
                }
                while mpos > anchor && cpos > 0 && w[mpos - 1] == w[cpos - 1] {
                    mpos -= 1;
                    cpos -= 1;
                }
                mlen = match_length_from(w, cpos, mpos, pos - mpos + FAST_MIN_MATCH, end - mpos);
                let dist = mpos - cpos;
                if mlen < 12 && dist > 512 {
                    miss = (miss + 1).min(FAST_RLE_MISS_THRESHOLD);
                    pos += step;
                    continue;
                }
                if miss >= FAST_RLE_MISS_THRESHOLD && mlen < 16 {
                    pos += FAST_MIN_MATCH;
                    continue;
                }
            }

            let dist_m1 = (mpos - cpos - 1) as u16;
            // Only sustained non-RLE matches exit RLE-first mode so constant runs inside noisy
            // filtered image rows do not trigger byte-by-byte hash probing.
            if dist_m1 > 0 {
                if mlen >= 16 {
                    miss = 0;
                } else {
                    miss = miss.saturating_sub(2);
                }
            }
            let dc = if dist_m1 == 0 { 0 } else { dist_code(dist_m1) };
            let mut lit_len = (mpos - anchor) as u16;
            if lit_len != 0 {
                total_lits += usize::from(lit_len);
                if sampled {
                    count_hist_sampled7(&w[anchor..mpos], &mut hist);
                } else {
                    count_hist4(&w[anchor..mpos], &mut hist);
                }
            }
            let mut rem = mlen;
            let mut cur_p = mpos;
            while rem >= MIN_MATCH {
                let take = if rem > MAX_MATCH && rem - MAX_MATCH < MIN_MATCH {
                    rem - MIN_MATCH
                } else {
                    rem.min(MAX_MATCH)
                };
                // Prefer zero-extra-bit `dist = 1` whenever a slice of a long distant match is
                // actually a constant-byte run (e.g. repeated zero-filled filtered PNG rows).
                let (emit_dm1, emit_dc) = if dist_m1 > 0
                    && take >= 16
                    && cur_p > 0
                    && is_const_byte(&w[cur_p..cur_p + take], w[cur_p - 1])
                {
                    (0u16, 0usize)
                } else {
                    (dist_m1, dc)
                };
                let len_m3 = (take - MIN_MATCH) as u8;
                self.seqs.push(MatchSeq {
                    lit_len,
                    dist_m1: emit_dm1,
                    len_m3,
                });
                lit_freqs[257 + usize::from(LEN_CODE[usize::from(len_m3)])] += 1;
                dist_freqs[emit_dc] += 1;
                lit_len = 0;
                cur_p += take;
                rem -= take;
            }
            pos = mpos + mlen;
            anchor = pos;
            if dist_m1 > 0 && pos >= 2 && pos + (FAST_MIN_MATCH - 2) <= end {
                let ip = pos - 2;
                head[hash8(read_u64(w, ip))] = base_pos + ip as u32;
            }
        }

        if anchor < end {
            total_lits += end - anchor;
            if sampled {
                count_hist_sampled7(&w[anchor..end], &mut hist);
            } else {
                count_hist4(&w[anchor..end], &mut hist);
            }
        }
        if sampled {
            if total_lits > 0 {
                // Floor every literal at 1 so unsampled bytes always receive a valid code.
                for i in 0..256 {
                    let s = hist[0][i] + hist[1][i] + hist[2][i] + hist[3][i];
                    lit_freqs[i] = (s * 7).max(1);
                }
            }
        } else {
            for i in 0..256 {
                lit_freqs[i] = hist[0][i] + hist[1][i] + hist[2][i] + hist[3][i];
            }
        }
        self.fast_hash_miss = miss;
        sampled && total_lits > 0
    }

    fn parse_chain(
        &mut self,
        start: usize,
        end: usize,
        params: LevelParams,
        lit_freqs: &mut [u32; MAX_LITLEN_SYMS],
        dist_freqs: &mut [u32; MAX_DIST_SYMS],
    ) {
        let mut hist = [[0u32; 256]; 4];
        let mut anchor = start;
        let mut pos = start;
        while pos + MIN_MATCH <= end {
            let cand = self.insert_hash3(pos);
            let (mut best_len, mut best_dist) = self.find_match(pos, cand, end, params);

            if best_len >= MIN_MATCH && params.lazy && best_len < params.nice_len {
                while pos + 1 + MIN_MATCH <= end {
                    let next_cand = self.insert_hash3(pos + 1);
                    let (next_len, next_dist) = self.find_match(pos + 1, next_cand, end, params);
                    if next_len > best_len + 1 {
                        pos += 1;
                        best_len = next_len;
                        best_dist = next_dist;
                        if best_len >= params.nice_len {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }

            if best_len >= MIN_MATCH {
                if pos > anchor {
                    count_hist4(&self.window[anchor..pos], &mut hist);
                }
                let len_m3 = (best_len - MIN_MATCH) as u8;
                let dist_m1 = best_dist - 1;
                self.seqs.push(MatchSeq {
                    lit_len: (pos - anchor) as u16,
                    dist_m1,
                    len_m3,
                });
                lit_freqs[257 + usize::from(LEN_CODE[usize::from(len_m3)])] += 1;
                dist_freqs[dist_code(dist_m1)] += 1;

                let match_end = pos + best_len;
                let insert_start =
                    if params.lazy && best_len < params.nice_len && pos + 1 + MIN_MATCH <= end {
                        pos + 2
                    } else {
                        pos + 1
                    };
                if best_len <= params.max_insert_len {
                    for p in insert_start..match_end {
                        if p + MIN_MATCH <= end {
                            self.insert_hash3(p);
                        }
                    }
                } else if match_end > insert_start && match_end - 1 + MIN_MATCH <= end {
                    self.insert_hash3(match_end - 1);
                }
                pos = match_end;
                anchor = pos;
            } else {
                pos += 1;
            }
        }
        if anchor < end {
            count_hist4(&self.window[anchor..end], &mut hist);
        }
        for i in 0..256 {
            lit_freqs[i] = hist[0][i] + hist[1][i] + hist[2][i] + hist[3][i];
        }
    }

    fn flush_block(&mut self, is_final: bool) {
        let start = self.block_start;
        let end = self.window.len();
        let Some(params) = self.level.params() else {
            self.bw
                .write_stored_block(&self.window[start..end], is_final);
            self.window.clear();
            self.block_start = 0;
            return;
        };

        if start == end {
            self.bw.write_bits(u32::from(is_final) | (1 << 1), 3);
            self.bw.write_bits(0, 7);
            return;
        }

        self.seqs.clear();
        let mut lit_freqs = [0u32; MAX_LITLEN_SYMS];
        let mut dist_freqs = [0u32; MAX_DIST_SYMS];
        lit_freqs[256] = 1;

        // `Fast` caps literal/length codes at 14 bits (valid RFC 1951 `<= 15`) so
        // `emit_literals::<true>` packs 4 literals per 64-bit flush (`7 + 4 * 14 = 63 < 64`).
        // Small single-shot streams (`<= 4 KiB`, e.g. single-scanline EXR ZIPS blocks) keep
        // single-entry `hash3` greedy matching without miss-skipping so short 3–4 byte matches
        // still beat fixed-Huffman literals and stored-block framing.
        let (max_lit_bits, sampled) = if params.max_chain == 1 {
            let s = if is_final && start == 0 && self.base_pos == 1 && end <= 4096 {
                if self.head.len() < HASH_SIZE {
                    self.head.resize(HASH_SIZE, 0);
                }
                self.parse_chain(start, end, params, &mut lit_freqs, &mut dist_freqs);
                false
            } else {
                self.parse_fast(start, end, &mut lit_freqs, &mut dist_freqs)
            };
            (14, s)
        } else {
            self.parse_chain(start, end, params, &mut lit_freqs, &mut dist_freqs);
            (MAX_BITS, false)
        };

        emit_best_block(
            &mut self.bw,
            BlockPayload::Raw {
                raw: &self.window[start..end],
                seqs: &self.seqs,
                sampled,
            },
            &lit_freqs,
            &dist_freqs,
            max_lit_bits,
            is_final,
        );

        if is_final {
            self.window.clear();
            self.block_start = 0;
            return;
        }
        if params.max_chain == 1 && self.fast_hash_miss >= FAST_RLE_MISS_THRESHOLD {
            self.discard_window();
            return;
        }
        self.block_start = end;
        if self.block_start > MAX_WINDOW_SIZE {
            let drop = self.block_start - MAX_WINDOW_SIZE;
            self.window.copy_within(drop..end, 0);
            self.window.truncate(MAX_WINDOW_SIZE);
            self.block_start = MAX_WINDOW_SIZE;
            self.base_pos += drop as u32;
            if self.base_pos >= REBASE_THRESHOLD {
                let shift = (self.base_pos - 1) & !(WINDOW_MASK as u32);
                self.base_pos -= shift;
                for slot in &mut self.head {
                    *slot = slot.saturating_sub(shift);
                }
                for slot in &mut self.prev {
                    *slot = slot.saturating_sub(shift);
                }
            }
        }
    }
}

/// Compress `input` into an RFC 1950 zlib stream at `level`.
pub fn compress_zlib(input: &[u8], level: CompressionLevel) -> Vec<u8> {
    let mut enc = Encoder::new_zlib(level);
    enc.write(input);
    enc.finish()
}

/// Compress `input` into an RFC 1951 raw DEFLATE stream at `level`.
pub fn compress_deflate(input: &[u8], level: CompressionLevel) -> Vec<u8> {
    let mut enc = Encoder::new_deflate(level);
    enc.write(input);
    enc.finish()
}
