//! Clean-room IETF RFC 9649 §3 VP8L lossless bitstream encoder.
//!
//! Supports `Gray`, `GrayAlpha`, `Rgb`, and `Rgba` interleaved `U8` inputs up
//! to `16384 x 16384`, selecting a trivial single-color stream, a
//! `ColorIndexing` palette transform (with `1/2/4/8`-bit pixel bundling), or
//! `SubtractGreen` + block-adaptive `Predictor` transform, followed by fast
//! LZ77 backward-reference matching (with the 120-entry 2D distance map),
//! optional 6-bit color cache, and length-limited (`<= 15`-bit) canonical
//! prefix coding.

use libimg_core::{BudgetKind, ChannelLayout, ImgError, ImgResult, ResourceBudget};

use super::vp8l::{
    CODE_LENGTH_ORDER, COLOR_CACHE_HASH_MUL, DISTANCE_MAP, MAX_CODE_LEN, NUM_CODE_LENGTH_CODES,
    NUM_DISTANCE_CODES, NUM_LENGTH_CODES, NUM_LITERAL_CODES, TRANSFORM_COLOR_INDEXING,
    TRANSFORM_PREDICTOR, TRANSFORM_SUBTRACT_GREEN, VP8L_MAX_DIM, VP8L_SIGNATURE, color_cache_hash,
    predict_pixel,
};

const MAX_MATCH_LEN: usize = 4_096;
const MAX_DIST_CODE: usize = 1_048_576;
const MAX_SCAN_DIST: usize = MAX_DIST_CODE - 120;
const ENC_CACHE_BITS: u32 = 6;
const ENC_CACHE_SIZE: usize = 1 << ENC_CACHE_BITS;
const MAX_ENC_GREEN: usize = NUM_LITERAL_CODES + NUM_LENGTH_CODES + ENC_CACHE_SIZE;
const PRED_SIZE_BITS: u32 = 4;
const PRED_CANDIDATES: [u8; 8] = [0, 1, 2, 4, 7, 11, 12, 13];

/// Inverse lookup for `DISTANCE_MAP`: indexed by `yi * 16 + (xi + 7)` for
/// `yi in 0..=7`, `xi in -7..=8`. Zero means not in the 120-entry map.
const INV_DISTANCE_MAP: [u8; 128] = {
    let mut tbl = [0u8; 128];
    let mut i = 0usize;
    while i < 120 {
        let (xi, yi) = DISTANCE_MAP[i];
        let idx = (yi as usize) * 16 + ((xi + 7) as usize);
        tbl[idx] = (i + 1) as u8;
        i += 1;
    }
    tbl
};

fn try_alloc_filled<T: Copy>(
    len: usize,
    val: T,
    budget: Option<&ResourceBudget>,
) -> ImgResult<Vec<T>> {
    let bytes = (len as u64)
        .checked_mul(core::mem::size_of::<T>() as u64)
        .ok_or_else(|| ImgError::overflow("vp8l_enc_alloc", Some(len as u64), None))?;
    if let Some(b) = budget {
        b.check_alloc_bytes(bytes)?;
    }
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        let limit = budget.map_or(bytes.saturating_sub(1), |b| b.max_live_bytes);
        ImgError::budget_exceeded(BudgetKind::LiveBytes, limit, bytes)
    })?;
    v.resize(len, val);
    Ok(v)
}

fn try_alloc_cap<T>(cap: usize, budget: Option<&ResourceBudget>) -> ImgResult<Vec<T>> {
    let bytes = (cap as u64)
        .checked_mul(core::mem::size_of::<T>() as u64)
        .ok_or_else(|| ImgError::overflow("vp8l_enc_cap", Some(cap as u64), None))?;
    if let Some(b) = budget {
        b.check_alloc_bytes(bytes)?;
    }
    let mut v = Vec::new();
    v.try_reserve_exact(cap).map_err(|_| {
        let limit = budget.map_or(bytes.saturating_sub(1), |b| b.max_live_bytes);
        ImgError::budget_exceeded(BudgetKind::LiveBytes, limit, bytes)
    })?;
    Ok(v)
}

/// LSB-first 64-bit bitstream writer.
struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new(initial_cap: usize, budget: Option<&ResourceBudget>) -> ImgResult<Self> {
        Ok(Self {
            out: try_alloc_cap(initial_cap, budget)?,
            buf: 0,
            bits: 0,
        })
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.buf |= u64::from(val) << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.out.extend_from_slice(&(self.buf as u32).to_le_bytes());
            self.buf >>= 32;
            self.bits -= 32;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.bits > 0 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
        self.out
    }
}

#[derive(Clone, Copy, Default)]
struct Code {
    bits: u16,
    len: u8,
}

/// Compute length-limited canonical Huffman code lengths (`<= max_bits`) for
/// `freqs`, returning the number of non-zero symbols.
///
/// Guarantees a complete binary tree whenever `active >= 2` (and `lens[s] = 1`
/// for `active == 1`). `max_bits` must be in `1..=15` and `active <= 1 << max_bits`.
fn compute_code_lengths(freqs: &[u32], max_bits: usize, lens: &mut [u8]) -> usize {
    lens.fill(0);
    let mut syms = [(0u32, 0u16); MAX_ENC_GREEN];
    let mut n = 0usize;
    for (i, &f) in freqs.iter().enumerate() {
        if f > 0 {
            syms[n] = (f, i as u16);
            n += 1;
        }
    }
    if n == 0 {
        return 0;
    }
    if n == 1 {
        lens[usize::from(syms[0].1)] = 1;
        return 1;
    }
    if n == 2 {
        lens[usize::from(syms[0].1)] = 1;
        lens[usize::from(syms[1].1)] = 1;
        return 2;
    }

    libimg_core::sort_unstable_compact(&mut syms[..n]);

    // Two-queue O(n) Huffman tree over `n` leaves (`0..n`) and `n - 1` internal
    // nodes (`n..2*n - 1`).
    let mut weights = [0u64; 2 * MAX_ENC_GREEN];
    let mut parent = [0u16; 2 * MAX_ENC_GREEN];
    for (i, &(f, _)) in syms[..n].iter().enumerate() {
        weights[i] = u64::from(f);
    }
    let mut leaf = 0usize;
    let mut internal = n;
    for next in n..(2 * n - 1) {
        let a = if leaf < n && (internal >= next || weights[leaf] <= weights[internal]) {
            let idx = leaf;
            leaf += 1;
            idx
        } else {
            let idx = internal;
            internal += 1;
            idx
        };
        let b = if leaf < n && (internal >= next || weights[leaf] <= weights[internal]) {
            let idx = leaf;
            leaf += 1;
            idx
        } else {
            let idx = internal;
            internal += 1;
            idx
        };
        weights[next] = weights[a] + weights[b];
        parent[a] = next as u16;
        parent[b] = next as u16;
    }

    let mut depth = [0u16; 2 * MAX_ENC_GREEN];
    for i in (0..(2 * n - 2)).rev() {
        depth[i] = depth[usize::from(parent[i])] + 1;
    }

    // Clamp depths to `max_bits` and rebalance Kraft sum to exactly `1 << max_bits`.
    let mut bl_count = [0usize; MAX_CODE_LEN + 1];
    let mut kraft = 0u64;
    for &d in &depth[..n] {
        let clamped = usize::from(d).min(max_bits);
        bl_count[clamped] += 1;
        kraft += 1u64 << (max_bits - clamped);
    }
    let target = 1u64 << max_bits;
    while kraft > target {
        let mut b = max_bits - 1;
        while b > 0 && bl_count[b] == 0 {
            b -= 1;
        }
        // Splitting one leaf at `b` into two at `b + 1` and removing one at
        // `max_bits` preserves leaf count and reduces `kraft` by exactly 1.
        bl_count[b] -= 1;
        bl_count[b + 1] += 2;
        bl_count[max_bits] -= 1;
        kraft -= 1;
    }

    // Assign longest codes to least-frequent symbols (`syms` is ascending).
    let mut si = 0usize;
    for l in (1..=max_bits).rev() {
        for _ in 0..bl_count[l] {
            lens[usize::from(syms[si].1)] = l as u8;
            si += 1;
        }
    }
    n
}

fn build_canonical_codes(lens: &[u8], active: usize, codes: &mut [Code]) {
    codes.fill(Code::default());
    if active <= 1 {
        // Single-symbol trees consume 0 bits in VP8L (RFC 9649 §3.7.2.1).
        return;
    }
    let mut counts = [0u32; MAX_CODE_LEN + 1];
    for &l in lens {
        if l > 0 {
            counts[usize::from(l)] += 1;
        }
    }
    let mut next_code = [0u32; MAX_CODE_LEN + 1];
    let mut code = 0u32;
    for l in 1..=MAX_CODE_LEN {
        code = (code + counts[l - 1]) << 1;
        next_code[l] = code;
    }
    for (sym, &l) in lens.iter().enumerate() {
        if l > 0 {
            let lu = usize::from(l);
            let c = next_code[lu] as u16;
            next_code[lu] += 1;
            codes[sym] = Code {
                bits: c.reverse_bits() >> (16 - l),
                len: l,
            };
        }
    }
}

fn write_prefix_code(bw: &mut BitWriter, freqs: &[u32], codes: &mut [Code]) {
    let alpha = freqs.len();
    let mut lens_buf = [0u8; MAX_ENC_GREEN];
    let lens = &mut lens_buf[..alpha];
    let active = compute_code_lengths(freqs, MAX_CODE_LEN, lens);
    build_canonical_codes(lens, active, &mut codes[..alpha]);

    if active == 0 {
        // Simple 1-symbol code for symbol 0 (1-bit).
        bw.write_bits(1, 1); // is_simple
        bw.write_bits(0, 1); // num_symbols - 1 = 0
        bw.write_bits(0, 1); // is_first_8bits = 0
        bw.write_bits(0, 1); // symbol0 = 0
        return;
    }
    if active == 1 {
        let mut s0 = 0usize;
        for (i, &l) in lens.iter().enumerate() {
            if l > 0 {
                s0 = i;
                break;
            }
        }
        if s0 < 256 {
            bw.write_bits(1, 1); // is_simple
            bw.write_bits(0, 1); // num_symbols - 1 = 0
            if s0 <= 1 {
                bw.write_bits(0, 1);
                bw.write_bits(s0 as u32, 1);
            } else {
                bw.write_bits(1, 1);
                bw.write_bits(s0 as u32, 8);
            }
            return;
        }
    }
    if active == 2 {
        let mut pair = [0usize; 2];
        let mut k = 0usize;
        for (i, &l) in lens.iter().enumerate() {
            if l > 0 {
                pair[k] = i;
                k += 1;
                if k == 2 {
                    break;
                }
            }
        }
        if pair[1] < 256 {
            bw.write_bits(1, 1); // is_simple
            bw.write_bits(1, 1); // num_symbols - 1 = 1
            if pair[0] <= 1 {
                bw.write_bits(0, 1);
                bw.write_bits(pair[0] as u32, 1);
            } else {
                bw.write_bits(1, 1);
                bw.write_bits(pair[0] as u32, 8);
            }
            bw.write_bits(pair[1] as u32, 8);
            return;
        }
    }

    // Normal code-length code with RLE (16/17/18) and `use_length = 0`.
    let mut rle = [(0u8, 0u8, 0u8); MAX_ENC_GREEN]; // (sym, extra, extra_bits)
    let mut rle_len = 0usize;
    let mut cl_freqs = [0u32; NUM_CODE_LENGTH_CODES];
    let mut prev_nz = 8u8;
    let mut i = 0usize;
    while i < alpha {
        let v = lens[i];
        let mut run = 1usize;
        while i + run < alpha && lens[i + run] == v {
            run += 1;
        }
        i += run;
        if v == 0 {
            while run >= 11 {
                let take = run.min(138);
                rle[rle_len] = (18, (take - 11) as u8, 7);
                rle_len += 1;
                cl_freqs[18] += 1;
                run -= take;
            }
            while run >= 3 {
                let take = run.min(10);
                rle[rle_len] = (17, (take - 3) as u8, 3);
                rle_len += 1;
                cl_freqs[17] += 1;
                run -= take;
            }
            while run > 0 {
                rle[rle_len] = (0, 0, 0);
                rle_len += 1;
                cl_freqs[0] += 1;
                run -= 1;
            }
        } else {
            if v != prev_nz {
                rle[rle_len] = (v, 0, 0);
                rle_len += 1;
                cl_freqs[usize::from(v)] += 1;
                prev_nz = v;
                run -= 1;
            }
            while run >= 3 {
                let take = run.min(6);
                rle[rle_len] = (16, (take - 3) as u8, 2);
                rle_len += 1;
                cl_freqs[16] += 1;
                run -= take;
            }
            while run > 0 {
                rle[rle_len] = (v, 0, 0);
                rle_len += 1;
                cl_freqs[usize::from(v)] += 1;
                run -= 1;
            }
        }
    }

    let mut cl_lens = [0u8; NUM_CODE_LENGTH_CODES];
    let cl_active = compute_code_lengths(&cl_freqs, 7, &mut cl_lens);
    let mut cl_codes = [Code::default(); NUM_CODE_LENGTH_CODES];
    build_canonical_codes(&cl_lens, cl_active, &mut cl_codes);

    let mut num_cl = NUM_CODE_LENGTH_CODES;
    while num_cl > 4 && cl_lens[CODE_LENGTH_ORDER[num_cl - 1]] == 0 {
        num_cl -= 1;
    }

    bw.write_bits(0, 1); // is_simple = 0
    bw.write_bits((num_cl - 4) as u32, 4);
    for &slot in &CODE_LENGTH_ORDER[..num_cl] {
        bw.write_bits(u32::from(cl_lens[slot]), 3);
    }
    bw.write_bits(0, 1); // use_length = 0 (max_symbol = alphabet_size)
    for &(sym, extra, ebits) in &rle[..rle_len] {
        let c = cl_codes[usize::from(sym)];
        bw.write_bits(u32::from(c.bits), u32::from(c.len));
        bw.write_bits(u32::from(extra), u32::from(ebits));
    }
}

#[inline]
fn encode_lz77_prefix(val: u32) -> (usize, u32, u32) {
    let v = val - 1;
    if v < 4 {
        return (v as usize, 0, 0);
    }
    let highest = 31 - v.leading_zeros();
    let second = (v >> (highest - 1)) & 1;
    let extra_bits = highest - 1;
    let extra = v & ((1u32 << extra_bits) - 1);
    let prefix = (2 * highest + second) as usize;
    (prefix, extra, extra_bits)
}

#[inline]
fn dist_to_code(dist: usize, width: usize) -> u32 {
    if dist <= 8 {
        return u32::from(INV_DISTANCE_MAP[dist + 7]);
    }
    if width >= 16 {
        let y = (dist + 7) / width;
        if y <= 7 {
            let xi = (dist as isize) - (y * width) as isize;
            if (-7..=8).contains(&xi) {
                let code = INV_DISTANCE_MAP[y * 16 + (xi + 7) as usize];
                if code != 0 {
                    return u32::from(code);
                }
            }
        }
    }
    (dist + 120) as u32
}

#[derive(Clone, Copy)]
enum Token {
    Literal([u8; 4]),
    Cache(u16),
    Backref { len: u16, dist_code: u32 },
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn hash_pair(a: [u8; 4], b: [u8; 4], shift: u32) -> usize {
    let h = u32::from_le_bytes(a)
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add(u32::from_le_bytes(b).wrapping_mul(0x85eb_ca77));
    (h >> shift) as usize
}

#[inline]
fn match_len(px: &[[u8; 4]], a: usize, b: usize, max_len: usize) -> usize {
    let mut len = 0usize;
    while len < max_len && px[a + len] == px[b + len] {
        len += 1;
    }
    len
}

fn encode_literals_only(bw: &mut BitWriter, px: &[[u8; 4]], allow_meta: bool) {
    bw.write_bits(0, 1); // no color cache
    if allow_meta {
        bw.write_bits(0, 1); // single prefix group
    }
    let mut fg = [0u32; NUM_LITERAL_CODES + NUM_LENGTH_CODES];
    let mut fr = [0u32; NUM_LITERAL_CODES];
    let mut fb = [0u32; NUM_LITERAL_CODES];
    let mut fa = [0u32; NUM_LITERAL_CODES];
    let fd = [0u32; NUM_DISTANCE_CODES];
    for &p in px {
        fr[usize::from(p[0])] += 1;
        fg[usize::from(p[1])] += 1;
        fb[usize::from(p[2])] += 1;
        fa[usize::from(p[3])] += 1;
    }
    let mut cg = [Code::default(); NUM_LITERAL_CODES + NUM_LENGTH_CODES];
    let mut cr = [Code::default(); NUM_LITERAL_CODES];
    let mut cb = [Code::default(); NUM_LITERAL_CODES];
    let mut ca = [Code::default(); NUM_LITERAL_CODES];
    let mut cd = [Code::default(); NUM_DISTANCE_CODES];
    write_prefix_code(bw, &fg, &mut cg);
    write_prefix_code(bw, &fr, &mut cr);
    write_prefix_code(bw, &fb, &mut cb);
    write_prefix_code(bw, &fa, &mut ca);
    write_prefix_code(bw, &fd, &mut cd);
    for &p in px {
        let g = cg[usize::from(p[1])];
        let r = cr[usize::from(p[0])];
        let b = cb[usize::from(p[2])];
        let a = ca[usize::from(p[3])];
        bw.write_bits(u32::from(g.bits), u32::from(g.len));
        bw.write_bits(u32::from(r.bits), u32::from(r.len));
        bw.write_bits(u32::from(b.bits), u32::from(b.len));
        bw.write_bits(u32::from(a.bits), u32::from(a.len));
    }
}

fn encode_lz77_image(
    bw: &mut BitWriter,
    px: &[[u8; 4]],
    width: usize,
    allow_meta: bool,
    use_cache: bool,
    budget: Option<&ResourceBudget>,
) -> ImgResult<()> {
    let total = px.len();
    if total < 8 {
        encode_literals_only(bw, px, allow_meta);
        return Ok(());
    }

    let hash_bits = if total < 512 {
        8u32
    } else if total < 4096 {
        11u32
    } else {
        13u32
    };
    let hash_shift = 32 - hash_bits;
    let mut htab = try_alloc_filled(1usize << hash_bits, u32::MAX, budget)?;
    let mut tokens: Vec<Token> = try_alloc_cap(total.min(1024), budget)?;
    let mut cache = [[0u8; 4]; ENC_CACHE_SIZE];
    let cache_shift = 32 - ENC_CACHE_BITS;

    let green_alpha =
        NUM_LITERAL_CODES + NUM_LENGTH_CODES + if use_cache { ENC_CACHE_SIZE } else { 0 };
    let mut fg = [0u32; MAX_ENC_GREEN];
    let mut fr = [0u32; NUM_LITERAL_CODES];
    let mut fb = [0u32; NUM_LITERAL_CODES];
    let mut fa = [0u32; NUM_LITERAL_CODES];
    let mut fd = [0u32; NUM_DISTANCE_CODES];

    let mut i = 0usize;
    while i < total {
        if tokens.len() == tokens.capacity() {
            let grow = tokens.len().max(256).min(total - tokens.len());
            let new_cap = tokens.len() + grow;
            let bytes = (new_cap as u64)
                .checked_mul(core::mem::size_of::<Token>() as u64)
                .ok_or_else(|| ImgError::overflow("vp8l_enc_tokens", Some(new_cap as u64), None))?;
            if let Some(b) = budget {
                b.check_alloc_bytes(bytes)?;
            }
            tokens.try_reserve_exact(grow).map_err(|_| {
                let limit = budget.map_or(bytes.saturating_sub(1), |b| b.max_live_bytes);
                ImgError::budget_exceeded(BudgetKind::LiveBytes, limit, bytes)
            })?;
        }
        let max_len = (total - i).min(MAX_MATCH_LEN);
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if max_len >= 2 && i > 0 {
            if px[i] == px[i - 1] && px[i + 1] == px[i] {
                let l = 2 + match_len(px, i + 1, i + 2, max_len - 2);
                best_len = l;
                best_dist = 1;
            }
            if best_len < max_len
                && i >= width
                && width > 1
                && width <= MAX_SCAN_DIST
                && px[i] == px[i - width]
                && px[i + 1] == px[i - width + 1]
            {
                let l = 2 + match_len(px, i - width + 2, i + 2, max_len - 2);
                if l > best_len {
                    best_len = l;
                    best_dist = width;
                }
            }
            let h = hash_pair(px[i], px[i + 1], hash_shift);
            let cand = htab[h];
            htab[h] = i as u32;
            if best_len < max_len && cand != u32::MAX {
                let c = cand as usize;
                let dist = i - c;
                if dist <= MAX_SCAN_DIST
                    && dist != 1
                    && dist != width
                    && px[c] == px[i]
                    && px[c + 1] == px[i + 1]
                {
                    let l = 2 + match_len(px, c + 2, i + 2, max_len - 2);
                    if l > best_len && (l >= 3 || dist <= 128) {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        } else if max_len >= 2 {
            let h = hash_pair(px[i], px[i + 1], hash_shift);
            htab[h] = i as u32;
        }

        if best_len >= 2 {
            let dist_code = dist_to_code(best_dist, width);
            let (lp, _, _) = encode_lz77_prefix(best_len as u32);
            let (dp, _, _) = encode_lz77_prefix(dist_code);
            fg[NUM_LITERAL_CODES + lp] += 1;
            fd[dp] += 1;
            tokens.push(Token::Backref {
                len: best_len as u16,
                dist_code,
            });
            if use_cache {
                if best_dist == 1 {
                    let p = px[i];
                    cache[color_cache_hash(p, cache_shift)] = p;
                } else {
                    for &p in &px[i..i + best_len] {
                        cache[color_cache_hash(p, cache_shift)] = p;
                    }
                }
            }
            if best_len <= 16 {
                let end = (i + best_len).min(total - 1);
                for k in (i + 1)..end {
                    htab[hash_pair(px[k], px[k + 1], hash_shift)] = k as u32;
                }
            }
            i += best_len;
        } else {
            let p = px[i];
            if use_cache {
                let key = color_cache_hash(p, cache_shift);
                if cache[key] == p {
                    fg[NUM_LITERAL_CODES + NUM_LENGTH_CODES + key] += 1;
                    tokens.push(Token::Cache(key as u16));
                    i += 1;
                    continue;
                }
                cache[key] = p;
            }
            fr[usize::from(p[0])] += 1;
            fg[usize::from(p[1])] += 1;
            fb[usize::from(p[2])] += 1;
            fa[usize::from(p[3])] += 1;
            tokens.push(Token::Literal(p));
            i += 1;
        }
    }
    drop(htab);

    if use_cache {
        bw.write_bits(1, 1);
        bw.write_bits(ENC_CACHE_BITS, 4);
    } else {
        bw.write_bits(0, 1);
    }
    if allow_meta {
        bw.write_bits(0, 1);
    }

    let mut cg = [Code::default(); MAX_ENC_GREEN];
    let mut cr = [Code::default(); NUM_LITERAL_CODES];
    let mut cb = [Code::default(); NUM_LITERAL_CODES];
    let mut ca = [Code::default(); NUM_LITERAL_CODES];
    let mut cd = [Code::default(); NUM_DISTANCE_CODES];
    write_prefix_code(bw, &fg[..green_alpha], &mut cg[..green_alpha]);
    write_prefix_code(bw, &fr, &mut cr);
    write_prefix_code(bw, &fb, &mut cb);
    write_prefix_code(bw, &fa, &mut ca);
    write_prefix_code(bw, &fd, &mut cd);

    for tok in &tokens {
        match *tok {
            Token::Literal(p) => {
                let g = cg[usize::from(p[1])];
                let r = cr[usize::from(p[0])];
                let b = cb[usize::from(p[2])];
                let a = ca[usize::from(p[3])];
                bw.write_bits(u32::from(g.bits), u32::from(g.len));
                bw.write_bits(u32::from(r.bits), u32::from(r.len));
                bw.write_bits(u32::from(b.bits), u32::from(b.len));
                bw.write_bits(u32::from(a.bits), u32::from(a.len));
            }
            Token::Cache(key) => {
                let c = cg[NUM_LITERAL_CODES + NUM_LENGTH_CODES + usize::from(key)];
                bw.write_bits(u32::from(c.bits), u32::from(c.len));
            }
            Token::Backref { len, dist_code } => {
                let (lp, le, leb) = encode_lz77_prefix(u32::from(len));
                let lc = cg[NUM_LITERAL_CODES + lp];
                bw.write_bits(u32::from(lc.bits), u32::from(lc.len));
                bw.write_bits(le, leb);
                let (dp, de, deb) = encode_lz77_prefix(dist_code);
                let dc = cd[dp];
                bw.write_bits(u32::from(dc.bits), u32::from(dc.len));
                bw.write_bits(de, deb);
            }
        }
    }
    Ok(())
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn rgba_to_argb(p: [u8; 4]) -> u32 {
    u32::from_be_bytes([p[3], p[0], p[1], p[2]])
}

/// Collect up to 256 distinct colors in `px`, sorted by ARGB for compact
/// palette delta coding. Returns `None` if more than 256 colors exist.
fn collect_palette(px: &[[u8; 4]]) -> Option<([[u8; 4]; 256], usize)> {
    const SLOTS: usize = 512;
    const EMPTY: u16 = u16::MAX;
    let mut table = [EMPTY; SLOTS];
    let mut pal = [[0u8; 4]; 256];
    let mut count = 0usize;
    let mut last = px[0];
    pal[0] = last;
    table[(COLOR_CACHE_HASH_MUL.wrapping_mul(rgba_to_argb(last)) >> 23) as usize] = 0;
    count += 1;

    for &p in &px[1..] {
        if p == last {
            continue;
        }
        last = p;
        let mut slot = (COLOR_CACHE_HASH_MUL.wrapping_mul(rgba_to_argb(p)) >> 23) as usize;
        loop {
            let idx = table[slot];
            if idx == EMPTY {
                if count == 256 {
                    return None;
                }
                pal[count] = p;
                table[slot] = count as u16;
                count += 1;
                break;
            }
            if pal[usize::from(idx)] == p {
                break;
            }
            slot = (slot + 1) & (SLOTS - 1);
        }
    }
    libimg_core::sort_unstable_compact_by(&mut pal[..count], |&a, &b| {
        rgba_to_argb(a).cmp(&rgba_to_argb(b))
    });
    Some((pal, count))
}

fn apply_palette_in_place(
    px: &mut [[u8; 4]],
    width: usize,
    height: usize,
    pal: &[[u8; 4]],
    width_bits: u32,
) -> usize {
    const SLOTS: usize = 512;
    const EMPTY: u16 = u16::MAX;
    let mut table = [EMPTY; SLOTS];
    for (i, &p) in pal.iter().enumerate() {
        let mut slot = (COLOR_CACHE_HASH_MUL.wrapping_mul(rgba_to_argb(p)) >> 23) as usize;
        while table[slot] != EMPTY {
            slot = (slot + 1) & (SLOTS - 1);
        }
        table[slot] = i as u16;
    }
    let lookup = |p: [u8; 4]| -> u8 {
        let mut slot = (COLOR_CACHE_HASH_MUL.wrapping_mul(rgba_to_argb(p)) >> 23) as usize;
        loop {
            let idx = table[slot];
            if pal[usize::from(idx)] == p {
                return idx as u8;
            }
            slot = (slot + 1) & (SLOTS - 1);
        }
    };

    if width_bits == 0 {
        for p in px.iter_mut() {
            *p = [0, lookup(*p), 0, 255];
        }
        return width;
    }

    let px_per_byte = 1usize << width_bits;
    let bits_per_px = 8u32 >> width_bits;
    let packed_w = width.div_ceil(px_per_byte);
    // Pack top-to-bottom, left-to-right: `dst_idx <= src_idx` always.
    for y in 0..height {
        let src_row = y * width;
        let dst_row = y * packed_w;
        for bx in 0..packed_w {
            let x0 = bx * px_per_byte;
            let count = (width - x0).min(px_per_byte);
            let mut packed = 0u8;
            for k in 0..count {
                packed |= lookup(px[src_row + x0 + k]) << (k as u32 * bits_per_px);
            }
            px[dst_row + bx] = [0, packed, 0, 255];
        }
    }
    packed_w
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn sub_px(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    [
        a[0].wrapping_sub(b[0]),
        a[1].wrapping_sub(b[1]),
        a[2].wrapping_sub(b[2]),
        a[3].wrapping_sub(b[3]),
    ]
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn residual_cost(a: [u8; 4], p: [u8; 4]) -> u32 {
    let d = sub_px(a, p);
    u32::from((d[0] as i8).unsigned_abs())
        + u32::from((d[1] as i8).unsigned_abs())
        + u32::from((d[2] as i8).unsigned_abs())
        + u32::from((d[3] as i8).unsigned_abs())
}

fn apply_predictor_in_place(
    px: &mut [[u8; 4]],
    width: usize,
    height: usize,
    budget: Option<&ResourceBudget>,
) -> ImgResult<(Vec<[u8; 4]>, usize)> {
    let block = 1usize << PRED_SIZE_BITS;
    let tw = width.div_ceil(block);
    let th = height.div_ceil(block);
    let mut mode_img = try_alloc_filled(tw * th, [0u8, 1, 0, 255], budget)?;

    for by in 0..th {
        let y0 = (by * block).max(1);
        let y1 = ((by + 1) * block).min(height);
        for bx in 0..tw {
            let x0 = (bx * block).max(1);
            let x1 = ((bx + 1) * block).min(width);
            if y0 >= y1 || x0 >= x1 {
                continue;
            }
            let mut best_mode = 1u8;
            let mut best_cost = u32::MAX;
            for &mode in &PRED_CANDIDATES {
                let mut cost = 0u32;
                for y in y0..y1 {
                    let row = y * width;
                    let prev = row - width;
                    for x in x0..x1 {
                        let tr = if x + 1 < width {
                            px[prev + x + 1]
                        } else {
                            px[row]
                        };
                        let pred = predict_pixel(
                            mode,
                            px[row + x - 1],
                            px[prev + x],
                            px[prev + x - 1],
                            tr,
                        );
                        cost = cost.saturating_add(residual_cost(px[row + x], pred));
                    }
                    if cost >= best_cost {
                        break;
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_mode = mode;
                    if cost == 0 {
                        break;
                    }
                }
            }
            mode_img[by * tw + bx] = [0, best_mode, 0, 255];
        }
    }

    // Subtract predictions bottom-to-top, right-to-left so all neighbor pixels
    // (including `px[row]` used as `TR` at `x == width - 1`) remain unmodified.
    for y in (1..height).rev() {
        let row = y * width;
        let prev = row - width;
        let mode_row = &mode_img[(y >> PRED_SIZE_BITS) * tw..];
        for x in (1..width).rev() {
            let mode = mode_row[x >> PRED_SIZE_BITS][1];
            let tr = if x + 1 < width {
                px[prev + x + 1]
            } else {
                px[row]
            };
            let pred = predict_pixel(mode, px[row + x - 1], px[prev + x], px[prev + x - 1], tr);
            px[row + x] = sub_px(px[row + x], pred);
        }
        px[row] = sub_px(px[row], px[prev]);
    }
    for x in (1..width).rev() {
        px[x] = sub_px(px[x], px[x - 1]);
    }
    px[0][3] = px[0][3].wrapping_sub(255);

    Ok((mode_img, tw))
}

/// Encode interleaved `U8` pixels into a raw `VP8L` chunk payload (without the
/// `RIFF`/`VP8L` chunk header). Returns `(payload, has_alpha)`.
pub(super) fn encode_vp8l(
    data: &[u8],
    width: u32,
    height: u32,
    layout: ChannelLayout,
    budget: Option<&ResourceBudget>,
) -> ImgResult<(Vec<u8>, bool)> {
    if width == 0 || height == 0 {
        return Err(ImgError::malformed(
            "WebP dimensions must be strictly positive",
            None,
        ));
    }
    if width > VP8L_MAX_DIM || height > VP8L_MAX_DIM {
        return Err(ImgError::malformed(
            "WebP encoder rejected image dimensions (> 16384)",
            None,
        ));
    }
    let has_alpha = match layout {
        ChannelLayout::Gray | ChannelLayout::Rgb => false,
        ChannelLayout::GrayAlpha | ChannelLayout::Rgba => true,
        other => {
            return Err(ImgError::unsupported(
                format!("WebP encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    };

    let w = width as usize;
    let h = height as usize;
    let total = w
        .checked_mul(h)
        .ok_or_else(|| ImgError::overflow("vp8l_enc_pixels", Some(u64::from(width)), None))?;
    let mut px = try_alloc_filled(total, [0u8; 4], budget)?;
    match layout {
        ChannelLayout::Gray => {
            for (d, &v) in px.iter_mut().zip(data.iter()) {
                *d = [v, v, v, 255];
            }
        }
        ChannelLayout::GrayAlpha => {
            for (d, s) in px.iter_mut().zip(data.as_chunks::<2>().0.iter()) {
                *d = [s[0], s[0], s[0], s[1]];
            }
        }
        ChannelLayout::Rgb => {
            for (d, s) in px.iter_mut().zip(data.as_chunks::<3>().0.iter()) {
                *d = [s[0], s[1], s[2], 255];
            }
        }
        ChannelLayout::Rgba => {
            px.copy_from_slice(data.as_chunks::<4>().0);
        }
        _ => {}
    }

    let mut bw = BitWriter::new(64.max(total.min(65_536)), budget)?;
    bw.write_bits(u32::from(VP8L_SIGNATURE), 8);
    let header = (width - 1) | ((height - 1) << 14) | (u32::from(has_alpha) << 28);
    bw.write_bits(header, 32);

    let mut cur_w = w;
    let mut is_palette = false;

    if let Some((pal, count)) = collect_palette(&px) {
        if count == 1 {
            // Single solid color: zero transforms, five 0-bit simple prefix codes.
            bw.write_bits(0, 1);
            encode_literals_only(&mut bw, &px[..1], true);
            return Ok((bw.finish(), has_alpha));
        }
        if total >= count * 2 {
            let width_bits = if count <= 2 {
                3
            } else if count <= 4 {
                2
            } else if count <= 16 {
                1
            } else {
                0
            };
            let mut deltas = [[0u8; 4]; 256];
            deltas[0] = pal[0];
            for i in 1..count {
                deltas[i] = sub_px(pal[i], pal[i - 1]);
            }
            bw.write_bits(1, 1);
            bw.write_bits(TRANSFORM_COLOR_INDEXING, 2);
            bw.write_bits((count - 1) as u32, 8);
            encode_literals_only(&mut bw, &deltas[..count], false);
            cur_w = apply_palette_in_place(&mut px, w, h, &pal[..count], width_bits);
            is_palette = true;
        }
    }

    if !is_palette {
        bw.write_bits(1, 1);
        bw.write_bits(TRANSFORM_SUBTRACT_GREEN, 2);
        for p in &mut px {
            let g = p[1];
            p[0] = p[0].wrapping_sub(g);
            p[2] = p[2].wrapping_sub(g);
        }
        if w >= 2 && h >= 2 {
            let (mode_img, tw) = apply_predictor_in_place(&mut px, w, h, budget)?;
            bw.write_bits(1, 1);
            bw.write_bits(TRANSFORM_PREDICTOR, 2);
            bw.write_bits(PRED_SIZE_BITS - 2, 3);
            if mode_img.len() >= 16 {
                encode_lz77_image(&mut bw, &mode_img, tw, false, false, budget)?;
            } else {
                encode_literals_only(&mut bw, &mode_img, false);
            }
        }
    }

    bw.write_bits(0, 1); // end of transforms
    let coded_len = cur_w * h;
    let use_cache = !is_palette && coded_len >= 128;
    encode_lz77_image(&mut bw, &px[..coded_len], cur_w, true, use_cache, budget)?;
    Ok((bw.finish(), has_alpha))
}
