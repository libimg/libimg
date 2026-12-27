//! Clean-room RFC 1950 (zlib) and RFC 1951 (DEFLATE) LZ77 + Huffman encoder.

use super::{
    Adler32, CODE_LENGTH_ORDER, DIST_BASE, DIST_EXTRA, LEN_BASE, LEN_EXTRA, MAX_BITS,
    MAX_WINDOW_SIZE,
};

/// Maximum uncompressed bytes per emitted DEFLATE block (fits a single stored block `u16`).
const BLOCK_SIZE: usize = 65_535;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
const HASH_BITS: usize = 14;
const HASH_SIZE: usize = 1 << HASH_BITS;
const WINDOW_MASK: usize = MAX_WINDOW_SIZE - 1;
const REBASE_THRESHOLD: u32 = 0xC000_0000;
const MATCH_FLAG: u32 = 1 << 31;
const MAX_LITLEN_SYMS: usize = 286;
const MAX_DIST_SYMS: usize = 30;
const MAX_CODELEN_SYMS: usize = 19;
const MAX_CODELEN_BITS: usize = 7;

/// Compression effort level for [`Encoder`], [`compress_zlib`], and [`compress_deflate`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CompressionLevel {
    /// Uncompressed RFC 1951 stored blocks (`BTYPE = 0`).
    None,
    /// Fast greedy LZ77 with single-entry hash lookup and best-of-3 block selection.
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

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            nbits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, bits: u32, count: u32) {
        self.buf |= u64::from(bits) << self.nbits;
        self.nbits += count;
        while self.nbits >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.nbits -= 8;
        }
    }

    fn align_to_byte(&mut self) {
        if self.nbits > 0 {
            self.out.push(self.buf as u8);
            self.buf = 0;
            self.nbits = 0;
        }
    }

    fn write_stored_block(&mut self, data: &[u8], is_final: bool) {
        debug_assert!(data.len() <= BLOCK_SIZE);
        self.write_bits(u32::from(is_final), 3);
        self.align_to_byte();
        let len = data.len() as u16;
        self.out.extend_from_slice(&len.to_le_bytes());
        self.out.extend_from_slice(&(!len).to_le_bytes());
        self.out.extend_from_slice(data);
    }
}

#[inline]
fn hash3(window: &[u8], pos: usize) -> usize {
    let v = u32::from(window[pos])
        | (u32::from(window[pos + 1]) << 8)
        | (u32::from(window[pos + 2]) << 16);
    (v.wrapping_mul(0x1E35_A7BD) >> (32 - HASH_BITS)) as usize
}

#[inline]
fn match_length(window: &[u8], a: usize, b: usize, limit: usize) -> usize {
    let mut len = 0usize;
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

#[inline]
fn dist_code(dist: u16) -> usize {
    let d = u32::from(dist - 1);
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
///
/// When `require_complete_single` is `true` and only one symbol has non-zero frequency,
/// a second symbol is also given length `1` so the resulting code tree is complete
/// (required for the code-length alphabet by strict RFC 1951 decoders).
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

    libimg_core::sort_unstable_compact(&mut active[..n]);

    // Two-queue O(n) Huffman tree construction over sorted leaves.
    // Nodes 0..n are leaves; nodes n..(2*n - 1) are internal nodes.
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

    // Repair the Kraft sum to exactly `1 << max_bits` if any leaf was clamped.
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

    // Assign longest codes to lowest-frequency symbols (active is sorted ascending).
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

fn emit_tokens(
    bw: &mut BitWriter,
    tokens: &[u32],
    lit_codes: &[u16],
    lit_lens: &[u8],
    dist_codes: &[u16],
    dist_lens: &[u8],
) {
    for &tok in tokens {
        if (tok & MATCH_FLAG) == 0 {
            let sym = tok as usize;
            bw.write_bits(u32::from(lit_codes[sym]), u32::from(lit_lens[sym]));
        } else {
            let len_off = ((tok >> 16) & 0xFF) as usize;
            let dist = ((tok & 0x7FFF) as u16) + 1;
            let lc = usize::from(LEN_CODE[len_off]);
            let sym = 257 + lc;
            bw.write_bits(u32::from(lit_codes[sym]), u32::from(lit_lens[sym]));
            let lextra = u32::from(LEN_EXTRA[lc]);
            if lextra > 0 {
                let len = (len_off + MIN_MATCH) as u16;
                bw.write_bits(u32::from(len - LEN_BASE[lc]), lextra);
            }
            let dc = dist_code(dist);
            bw.write_bits(u32::from(dist_codes[dc]), u32::from(dist_lens[dc]));
            let dextra = u32::from(DIST_EXTRA[dc]);
            if dextra > 0 {
                bw.write_bits(u32::from(dist - DIST_BASE[dc]), dextra);
            }
        }
    }
    bw.write_bits(u32::from(lit_codes[256]), u32::from(lit_lens[256]));
}

fn emit_best_block(
    bw: &mut BitWriter,
    raw: &[u8],
    tokens: &[u32],
    lit_freqs: &[u32; MAX_LITLEN_SYMS],
    dist_freqs: &[u32; MAX_DIST_SYMS],
    is_final: bool,
) {
    let align_pad = (8 - ((bw.nbits + 3) & 7)) & 7;
    let stored_bits = 3 + u64::from(align_pad) + 32 + (raw.len() as u64) * 8;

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
    compute_code_lengths(lit_freqs, MAX_BITS, false, &mut lit_lens);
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

    if stored_bits <= fixed_bits && stored_bits <= dyn_bits {
        bw.write_stored_block(raw, is_final);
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
        emit_tokens(
            bw,
            tokens,
            &flit_codes,
            &flit_lens,
            &fdist_codes,
            &fdist_lens,
        );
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
        emit_tokens(bw, tokens, &lit_codes, &lit_lens, &dist_codes, &dist_lens);
    }
}

fn zlib_header(level: CompressionLevel) -> [u8; 2] {
    let cmf = 0x78u8; // CM = 8 (deflate), CINFO = 7 (32 KiB window)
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
    level: CompressionLevel,
    bw: BitWriter,
    adler: Adler32,
    total_in: u64,
    /// Sliding buffer holding up to `MAX_WINDOW_SIZE` bytes of already-encoded history
    /// in `window[..block_start]` followed by pending input in `window[block_start..]`.
    window: Vec<u8>,
    block_start: usize,
    /// 1-based logical position corresponding to `window[0]` (0 is reserved as empty slot).
    base_pos: u32,
    head: Vec<u32>,
    prev: Vec<u32>,
    tokens: Vec<u32>,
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
            bw.out.extend_from_slice(&zlib_header(level));
        }
        let (head, prev) = match level.params() {
            None => (Vec::new(), Vec::new()),
            Some(p) if p.max_chain == 1 => (vec![0u32; HASH_SIZE], Vec::new()),
            Some(_) => (vec![0u32; HASH_SIZE], vec![0u32; MAX_WINDOW_SIZE]),
        };
        Self {
            zlib,
            level,
            bw,
            adler: Adler32::new(),
            total_in: 0,
            window: Vec::new(),
            block_start: 0,
            base_pos: 1,
            head,
            prev,
            tokens: Vec::new(),
        }
    }

    /// Reset the encoder to start a fresh stream, retaining allocated scratch buffers.
    pub fn reset(&mut self) {
        self.bw.out.clear();
        self.bw.buf = 0;
        self.bw.nbits = 0;
        if self.zlib {
            self.bw.out.extend_from_slice(&zlib_header(self.level));
        }
        self.adler.reset();
        self.total_in = 0;
        self.window.clear();
        self.block_start = 0;
        self.base_pos = 1;
        self.head.fill(0);
        self.prev.fill(0);
        self.tokens.clear();
    }

    /// Total uncompressed bytes passed to [`Self::write`].
    pub const fn total_in(&self) -> u64 {
        self.total_in
    }

    /// Borrow the compressed bytes emitted so far.
    pub fn output(&self) -> &[u8] {
        &self.bw.out
    }

    /// Drain and return all compressed bytes emitted so far.
    pub fn take_output(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.bw.out)
    }

    /// Append uncompressed `data` to the stream, emitting full 64 KiB blocks as needed.
    pub fn write(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.zlib {
            self.adler.update(data);
        }
        self.total_in = self.total_in.saturating_add(data.len() as u64);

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

    /// Flush all pending input and emit a byte-aligned empty stored block (`00 00 ff ff`)
    /// so a streaming decoder can immediately recover every byte written so far.
    pub fn flush_sync(&mut self) {
        if self.window.len() > self.block_start {
            self.flush_block(false);
        }
        self.bw.write_stored_block(&[], false);
    }

    /// Finish the stream, emit the final DEFLATE block (and zlib Adler-32 trailer if
    /// enabled), and return the remaining buffered compressed bytes.
    pub fn finish(mut self) -> Vec<u8> {
        self.flush_block(true);
        self.bw.align_to_byte();
        if self.zlib {
            self.bw
                .out
                .extend_from_slice(&self.adler.finalize().to_be_bytes());
        }
        self.bw.out
    }

    #[inline]
    fn insert_hash(&mut self, pos: usize) -> u32 {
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
        let abs = self.base_pos + pos as u32;
        let min_abs = abs
            .saturating_sub(MAX_WINDOW_SIZE as u32)
            .max(self.base_pos);
        let mut best_len = MIN_MATCH - 1;
        let mut best_dist = 0u16;
        let mut steps = params.max_chain;

        while cand >= min_abs && steps > 0 {
            let cpos = (cand - self.base_pos) as usize;
            if self.window[cpos + best_len] == self.window[pos + best_len]
                && self.window[cpos] == self.window[pos]
            {
                let len = match_length(&self.window, cpos, pos, limit);
                if len > best_len {
                    best_len = len;
                    best_dist = (abs - cand) as u16;
                    if len >= params.nice_len || len == limit {
                        break;
                    }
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
            // Empty final/non-final fixed Huffman block: 3-bit header + 7-bit EOB (0b0000000).
            self.bw.write_bits(u32::from(is_final) | (1 << 1), 3);
            self.bw.write_bits(0, 7);
            return;
        }

        self.tokens.clear();
        let mut lit_freqs = [0u32; MAX_LITLEN_SYMS];
        let mut dist_freqs = [0u32; MAX_DIST_SYMS];
        lit_freqs[256] = 1;

        let mut pos = start;
        while pos < end {
            if end - pos < MIN_MATCH {
                let b = self.window[pos];
                self.tokens.push(u32::from(b));
                lit_freqs[usize::from(b)] += 1;
                pos += 1;
                continue;
            }

            let cand = self.insert_hash(pos);
            let (mut best_len, mut best_dist) = self.find_match(pos, cand, end, params);

            if best_len >= MIN_MATCH && params.lazy && best_len < params.nice_len {
                while pos + 1 + MIN_MATCH <= end {
                    let next_cand = self.insert_hash(pos + 1);
                    let (next_len, next_dist) = self.find_match(pos + 1, next_cand, end, params);
                    if next_len > best_len + 1 {
                        let b = self.window[pos];
                        self.tokens.push(u32::from(b));
                        lit_freqs[usize::from(b)] += 1;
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
                let len_off = best_len - MIN_MATCH;
                let lc = usize::from(LEN_CODE[len_off]);
                let dc = dist_code(best_dist);
                self.tokens
                    .push(MATCH_FLAG | ((len_off as u32) << 16) | u32::from(best_dist - 1));
                lit_freqs[257 + lc] += 1;
                dist_freqs[dc] += 1;

                // Start inserting after `pos + 1` if lazy probing already inserted it.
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
                            self.insert_hash(p);
                        }
                    }
                } else if match_end > insert_start && match_end - 1 + MIN_MATCH <= end {
                    self.insert_hash(match_end - 1);
                }
                pos = match_end;
            } else {
                let b = self.window[pos];
                self.tokens.push(u32::from(b));
                lit_freqs[usize::from(b)] += 1;
                pos += 1;
            }
        }

        emit_best_block(
            &mut self.bw,
            &self.window[start..end],
            &self.tokens,
            &lit_freqs,
            &dist_freqs,
            is_final,
        );

        self.block_start = end;
        if self.block_start > MAX_WINDOW_SIZE {
            let drop = self.block_start - MAX_WINDOW_SIZE;
            self.window.drain(..drop);
            self.block_start = MAX_WINDOW_SIZE;
            self.base_pos += drop as u32;
            if self.base_pos >= REBASE_THRESHOLD {
                // Shift by a multiple of MAX_WINDOW_SIZE so `prev[abs & WINDOW_MASK]` stays aligned.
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
