//! ISO/IEC 18181-1 Annex C entropy coding: hybrid unsigned integers, canonical
//! prefix codes, alias-mapped rANS, context clustering, LZ77, and Lehmer-coded
//! permutations.

use libimg_core::{ImgError, ImgResult, ResourceBudget};

use super::bits::{BitReader, BitWriter, ceil_log2, try_alloc_filled, try_push_budgeted};

const ANS_LOG_TAB_SIZE: u32 = 12;
const ANS_TAB_SIZE: u32 = 1 << ANS_LOG_TAB_SIZE;
const ANS_SIGNATURE: u32 = 0x13_0000;
const MAX_CLUSTERS: usize = 256;
const MAX_PREFIX_BITS: u32 = 15;
const PREFIX_FAST_BITS: u32 = 9;
const PREFIX_FAST_SIZE: usize = 1 << PREFIX_FAST_BITS;
const LZ77_WINDOW_SIZE: usize = 1 << 20;
const LZ77_WINDOW_MASK: usize = LZ77_WINDOW_SIZE - 1;
const MAX_PREFIX_ALPHABET: usize = 1 << 15;

/// ISO/IEC 18181-1 §C.2.2 code-length alphabet permutation.
const CL_ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Fixed 4-bit LSB-first lookup `(symbol, bit_len)` for code-length code lengths
/// with canonical lengths `[2, 4, 3, 2, 2, 4]` for symbols `0..=5`.
const CL_LUT: [(u8, u8); 16] = [
    (0, 2), // 0000 -> 00
    (4, 2), // 0001 -> 10 (rev 01)
    (3, 2), // 0010 -> 01 (rev 10)
    (2, 3), // 0011 -> 110 (rev 011)
    (0, 2), // 0100
    (4, 2), // 0101
    (3, 2), // 0110
    (1, 4), // 0111 -> 1110 (rev 0111)
    (0, 2), // 1000
    (4, 2), // 1001
    (3, 2), // 1010
    (2, 3), // 1011
    (0, 2), // 1100
    (4, 2), // 1101
    (3, 2), // 1110
    (5, 4), // 1111 -> 1111
];

/// ISO/IEC 18181-1 Table C.1 (120-entry 2D LZ77 special distance map `(dx, dy)`).
const DISTANCE_MAP: [(i8, i8); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];

/// ISO/IEC 18181-1 §C.2.1 hybrid integer configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HybridUintConfig {
    pub(super) split_exp: u32,
    pub(super) msb_in_token: u32,
    pub(super) lsb_in_token: u32,
}

impl HybridUintConfig {
    pub(super) fn read(br: &mut BitReader<'_>, log_alpha_size: u32) -> ImgResult<Self> {
        let split_exp = br.read_bits(ceil_log2(log_alpha_size + 1))?;
        if split_exp > log_alpha_size {
            return Err(ImgError::malformed(
                "invalid JXL hybrid uint split_exponent",
                Some(br.byte_offset() as u64),
            ));
        }
        if split_exp == log_alpha_size {
            return Ok(Self {
                split_exp,
                msb_in_token: 0,
                lsb_in_token: 0,
            });
        }
        let msb_in_token = br.read_bits(ceil_log2(split_exp + 1))?;
        if msb_in_token > split_exp {
            return Err(ImgError::malformed(
                "invalid JXL hybrid uint msb_in_token",
                Some(br.byte_offset() as u64),
            ));
        }
        let lsb_in_token = br.read_bits(ceil_log2(split_exp - msb_in_token + 1))?;
        if msb_in_token + lsb_in_token > split_exp {
            return Err(ImgError::malformed(
                "invalid JXL hybrid uint lsb_in_token",
                Some(br.byte_offset() as u64),
            ));
        }
        Ok(Self {
            split_exp,
            msb_in_token,
            lsb_in_token,
        })
    }

    pub(super) fn write(self, bw: &mut BitWriter, log_alpha_size: u32) {
        bw.write_bits(self.split_exp, ceil_log2(log_alpha_size + 1));
        if self.split_exp < log_alpha_size {
            bw.write_bits(self.msb_in_token, ceil_log2(self.split_exp + 1));
            bw.write_bits(
                self.lsb_in_token,
                ceil_log2(self.split_exp - self.msb_in_token + 1),
            );
        }
    }

    #[inline]
    pub(super) fn decode(self, br: &mut BitReader<'_>, token: u32) -> ImgResult<u32> {
        let split = 1u32 << self.split_exp;
        if token < split {
            return Ok(token);
        }
        let in_tok = self.msb_in_token + self.lsb_in_token;
        let n = self.split_exp - in_tok + ((token - split) >> in_tok);
        if n + in_tok >= 32 {
            return Err(ImgError::malformed(
                "JXL hybrid uint exceeds 32 bits",
                Some(br.byte_offset() as u64),
            ));
        }
        let low = token & ((1u32 << self.lsb_in_token) - 1);
        let high = (token >> self.lsb_in_token) & ((1u32 << self.msb_in_token) - 1);
        let bits = br.read_bits(n)?;
        Ok((((((1u32 << self.msb_in_token) | high) << n) | bits) << self.lsb_in_token) | low)
    }

    /// Encode `val` into `(token, extra_bits, nbits)`.
    #[inline]
    pub(super) const fn encode(self, val: u32) -> (u32, u32, u32) {
        let split = 1u32 << self.split_exp;
        if val < split {
            return (val, 0, 0);
        }
        let floor_log = 31 - val.leading_zeros();
        let in_tok = self.msb_in_token + self.lsb_in_token;
        let n = floor_log - in_tok;
        let low = val & ((1u32 << self.lsb_in_token) - 1);
        let high = (val >> (n + self.lsb_in_token)) & ((1u32 << self.msb_in_token) - 1);
        let bits = (val >> self.lsb_in_token) & ((1u32 << n) - 1);
        let token =
            split + ((floor_log - self.split_exp) << in_tok) + (high << self.lsb_in_token) + low;
        (token, bits, n)
    }
}

#[inline]
fn reverse_bits(code: u32, len: u32) -> u32 {
    code.reverse_bits() >> (32 - len)
}

/// Two-level LSB-first canonical prefix code decoder (max length 15 bits).
#[derive(Clone)]
struct PrefixCode {
    single: Option<u16>,
    /// Packed `u32`: if `len <= 9`, `(sym << 8) | len`; if `len > 9`,
    /// `(sub_offset << 8) | (0x80 | (sub_bits))`.
    fast: Vec<u32>,
    /// Secondary entries `(sym, total_len)`.
    slow: Vec<(u16, u8)>,
}

impl PrefixCode {
    fn single(sym: u16) -> Self {
        Self {
            single: Some(sym),
            fast: Vec::new(),
            slow: Vec::new(),
        }
    }

    fn from_lengths(lengths: &[u8]) -> ImgResult<Self> {
        let mut counts = [0u32; 16];
        let mut total = 0u32;
        let mut last_sym = 0u16;
        for (s, &l) in lengths.iter().enumerate() {
            if l > 0 {
                if u32::from(l) > MAX_PREFIX_BITS {
                    return Err(ImgError::malformed("JXL prefix code length > 15", None));
                }
                counts[l as usize] += 1;
                total += 1;
                last_sym = s as u16;
            }
        }
        if total == 0 {
            return Err(ImgError::malformed("empty JXL prefix code", None));
        }
        if total == 1 {
            return Ok(Self::single(last_sym));
        }

        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for l in 1..=15usize {
            code = (code + counts[l - 1]) << 1;
            next_code[l] = code;
        }
        if code + counts[15] != (1u32 << 15) {
            return Err(ImgError::malformed(
                "incomplete or over-subscribed JXL prefix code",
                None,
            ));
        }

        let mut fast = vec![0u32; PREFIX_FAST_SIZE];
        let mut sub_max = [0u8; PREFIX_FAST_SIZE];
        let mut long_entries: Vec<(u32, u8, u16)> = Vec::new();

        for (s, &l) in lengths.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            let rc = reverse_bits(c, u32::from(l));
            if u32::from(l) <= PREFIX_FAST_BITS {
                let step = 1usize << l;
                let packed = ((s as u32) << 8) | u32::from(l);
                let mut idx = rc as usize;
                while idx < PREFIX_FAST_SIZE {
                    fast[idx] = packed;
                    idx += step;
                }
            } else {
                let pfx = (rc as usize) & (PREFIX_FAST_SIZE - 1);
                if l > sub_max[pfx] {
                    sub_max[pfx] = l;
                }
                long_entries.push((rc, l, s as u16));
            }
        }

        let mut slow = Vec::new();
        if !long_entries.is_empty() {
            let mut total_slow = 0usize;
            for (pfx, &mx) in sub_max.iter().enumerate() {
                if mx > 0 {
                    let sb = u32::from(mx) - PREFIX_FAST_BITS;
                    fast[pfx] = ((total_slow as u32) << 8) | 0x80 | sb;
                    total_slow += 1usize << sb;
                }
            }
            slow.resize(total_slow, (0, 0));
            for (rc, l, sym) in long_entries {
                let pfx = (rc as usize) & (PREFIX_FAST_SIZE - 1);
                let entry = fast[pfx];
                let off = (entry >> 8) as usize;
                let sb = entry & 0x7F;
                let sub_size = 1usize << sb;
                let rem_len = u32::from(l) - PREFIX_FAST_BITS;
                let step = 1usize << rem_len;
                let mut idx = (rc >> PREFIX_FAST_BITS) as usize;
                while idx < sub_size {
                    slow[off + idx] = (sym, l);
                    idx += step;
                }
            }
        }

        Ok(Self {
            single: None,
            fast,
            slow,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> ImgResult<u32> {
        if let Some(s) = self.single {
            return Ok(u32::from(s));
        }
        let peek = br.peek_bits(PREFIX_FAST_BITS) as usize;
        let entry = self.fast[peek];
        let tag = entry & 0xFF;
        if (tag & 0x80) == 0 {
            br.consume(tag)?;
            return Ok(entry >> 8);
        }
        let sb = tag & 0x7F;
        let off = (entry >> 8) as usize;
        let full = br.peek_bits(PREFIX_FAST_BITS + sb);
        let (sym, len) = self.slow[off + (full >> PREFIX_FAST_BITS) as usize];
        br.consume(u32::from(len))?;
        Ok(u32::from(sym))
    }

    fn read(br: &mut BitReader<'_>, alphabet_size: usize) -> ImgResult<Self> {
        if alphabet_size == 0 || alphabet_size > MAX_PREFIX_ALPHABET {
            return Err(ImgError::malformed(
                "invalid JXL prefix code alphabet size",
                Some(br.byte_offset() as u64),
            ));
        }
        if alphabet_size == 1 {
            return Ok(Self::single(0));
        }
        let hskip = br.read_bits(2)? as usize;
        if hskip == 1 {
            let nsym = 1 + br.read_bits(2)? as usize;
            let sym_bits = ceil_log2(alphabet_size as u32);
            let mut syms = [0usize; 4];
            for i in 0..nsym {
                let s = br.read_bits(sym_bits)? as usize;
                if s >= alphabet_size || syms[..i].contains(&s) {
                    return Err(ImgError::malformed(
                        "invalid or duplicate symbol in simple JXL prefix code",
                        Some(br.byte_offset() as u64),
                    ));
                }
                syms[i] = s;
            }
            if nsym == 1 {
                return Ok(Self::single(syms[0] as u16));
            }
            let tree_sel = if nsym == 4 { br.read_bool()? } else { false };
            let pat: &[u8] = match (nsym, tree_sel) {
                (2, _) => &[1, 1],
                (3, _) => &[1, 2, 2],
                (4, false) => &[2, 2, 2, 2],
                (4, true) => &[1, 2, 3, 3],
                _ => unreachable!(),
            };
            let max_s = syms[..nsym].iter().copied().max().unwrap_or(0);
            let mut lens = vec![0u8; max_s + 1];
            for i in 0..nsym {
                lens[syms[i]] = pat[i];
            }
            return Self::from_lengths(&lens);
        }

        let mut cl = [0u8; 18];
        let mut space = 32i32;
        let mut num_codes = 0u32;
        for &slot in &CL_ORDER[hskip..] {
            let (v, bl) = CL_LUT[br.peek_bits(4) as usize];
            br.consume(u32::from(bl))?;
            cl[slot] = v;
            if v != 0 {
                space -= 32 >> v;
                num_codes += 1;
                if space <= 0 {
                    break;
                }
            }
        }
        if (space != 0 && num_codes != 1) || num_codes == 0 {
            return Err(ImgError::malformed(
                "invalid JXL level-1 prefix code lengths",
                Some(br.byte_offset() as u64),
            ));
        }
        let l1 = Self::from_lengths(&cl)?;

        let mut lens = vec![0u8; alphabet_size];
        let mut k = 0usize;
        let mut space = 32_768i32;
        let mut prev_len = 8u8;
        let mut repeat = 0usize;
        let mut repeat_len = 0u8;
        while k < alphabet_size && space > 0 {
            let sym = l1.decode(br)?;
            if sym < 16 {
                repeat = 0;
                let l = sym as u8;
                lens[k] = l;
                k += 1;
                if l != 0 {
                    prev_len = l;
                    space -= 32_768 >> l;
                }
            } else {
                let (extra_bits, new_len) = if sym == 16 {
                    (2u32, prev_len)
                } else {
                    (3u32, 0)
                };
                if repeat_len != new_len {
                    repeat = 0;
                    repeat_len = new_len;
                }
                let old_repeat = repeat;
                if repeat > 0 {
                    repeat = (repeat - 2) << extra_bits;
                }
                repeat += br.read_bits(extra_bits)? as usize + 3;
                let delta = repeat - old_repeat;
                if k + delta > alphabet_size {
                    return Err(ImgError::malformed(
                        "JXL prefix code repeat exceeds alphabet size",
                        Some(br.byte_offset() as u64),
                    ));
                }
                lens[k..k + delta].fill(repeat_len);
                k += delta;
                if repeat_len != 0 {
                    space -= (delta as i32).saturating_mul(32_768 >> repeat_len);
                }
            }
        }
        if space != 0 {
            return Err(ImgError::malformed(
                "invalid JXL prefix code Kraft sum",
                Some(br.byte_offset() as u64),
            ));
        }
        Self::from_lengths(&lens)
    }
}

/// Read one ISO/IEC 18181-1 §C.2.3 rANS `logcount` symbol (`0..=13`).
#[inline]
fn read_ans_logcount(br: &mut BitReader<'_>) -> ImgResult<u8> {
    let b3 = br.read_bits(3)?;
    match b3 {
        0b000 => Ok(10), // 0,0,0
        0b100 => Ok(6),  // 0,0,1
        0b010 => Ok(7),  // 0,1,0
        0b110 => Ok(9),  // 0,1,1
        0b101 => Ok(8),  // 1,0,1
        0b011 => {
            // 1,1,0 + b
            if br.read_bool()? { Ok(1) } else { Ok(3) }
        }
        0b111 => {
            // 1,1,1 + b
            if br.read_bool()? { Ok(2) } else { Ok(5) }
        }
        0b001 => {
            // 1,0,0 + ...
            if br.read_bool()? {
                return Ok(4); // 1,0,0,1
            }
            if br.read_bool()? {
                return Ok(0); // 1,0,0,0,1
            }
            if br.read_bool()? {
                return Ok(11); // 1,0,0,0,0,1
            }
            if br.read_bool()? {
                Ok(13) // 1,0,0,0,0,0,1 (RLE)
            } else {
                Ok(12) // 1,0,0,0,0,0,0
            }
        }
        _ => unreachable!(),
    }
}

/// Alias-table bucket for ISO/IEC 18181-1 §C.2.3 rANS decoding.
#[derive(Clone, Copy, Default)]
struct AliasEntry {
    cutoff: u16,
    right_sym: u16,
    /// Precomputed `offset.wrapping_sub(cutoff)` for the `pos >= cutoff` branch.
    offset_adj: u16,
    freq: u16,
    right_freq: u16,
}

#[derive(Clone)]
struct AnsDist {
    log_bucket_size: u32,
    bucket_mask: u32,
    table: Vec<AliasEntry>,
}

impl AnsDist {
    fn from_counts(counts: &[u16], log_alpha_size: u32) -> ImgResult<Self> {
        let num_buckets = 1usize << log_alpha_size;
        if counts.len() > num_buckets {
            return Err(ImgError::malformed(
                "JXL rANS distribution exceeds alphabet size",
                None,
            ));
        }
        let log_bucket_size = ANS_LOG_TAB_SIZE - log_alpha_size;
        let bucket_size = (1u32 << log_bucket_size) as u16;
        let mut table = vec![AliasEntry::default(); num_buckets];
        let mut underfull = Vec::with_capacity(num_buckets);
        let mut overfull = Vec::with_capacity(num_buckets);
        let mut sum = 0u32;

        for (s, entry) in table.iter_mut().enumerate() {
            let c = counts.get(s).copied().unwrap_or(0);
            sum += u32::from(c);
            entry.cutoff = c;
            entry.right_sym = s as u16;
            entry.freq = c;
            if c < bucket_size {
                underfull.push(s);
            } else if c > bucket_size {
                overfull.push(s);
            }
        }
        if sum != ANS_TAB_SIZE {
            return Err(ImgError::malformed(
                "JXL rANS distribution does not sum to 4096",
                None,
            ));
        }

        // Single-symbol distribution: ISO/IEC 18181-1 §C.2.3 special case.
        if let Some((s, _)) = counts.iter().enumerate().find(|&(_, &c)| c == 4096) {
            for (i, entry) in table.iter_mut().enumerate() {
                entry.cutoff = 0;
                entry.right_sym = s as u16;
                entry.offset_adj = (i as u16) * bucket_size;
                entry.right_freq = 4096;
            }
            return Ok(Self {
                log_bucket_size,
                bucket_mask: u32::from(bucket_size) - 1,
                table,
            });
        }

        while let (Some(o), Some(u)) = (overfull.pop(), underfull.pop()) {
            let by = bucket_size - table[u].cutoff;
            table[o].cutoff -= by;
            table[u].right_sym = o as u16;
            table[u].offset_adj = table[o].cutoff.wrapping_sub(table[u].cutoff);
            table[u].right_freq = table[o].freq;
            if table[o].cutoff < bucket_size {
                underfull.push(o);
            } else if table[o].cutoff > bucket_size {
                overfull.push(o);
            }
        }

        Ok(Self {
            log_bucket_size,
            bucket_mask: u32::from(bucket_size) - 1,
            table,
        })
    }

    fn read(br: &mut BitReader<'_>, log_alpha_size: u32) -> ImgResult<Self> {
        let max_alpha = 1usize << log_alpha_size;
        if br.read_bool()? {
            // Simple 1- or 2-symbol distribution.
            if !br.read_bool()? {
                let s = br.read_u8_ans()? as usize;
                if s >= max_alpha {
                    return Err(ImgError::malformed(
                        "JXL simple rANS symbol out of range",
                        Some(br.byte_offset() as u64),
                    ));
                }
                let mut counts = vec![0u16; s + 1];
                counts[s] = ANS_TAB_SIZE as u16;
                return Self::from_counts(&counts, log_alpha_size);
            }
            let s0 = br.read_u8_ans()? as usize;
            let s1 = br.read_u8_ans()? as usize;
            if s0 == s1 || s0 >= max_alpha || s1 >= max_alpha {
                return Err(ImgError::malformed(
                    "invalid JXL 2-symbol rANS distribution",
                    Some(br.byte_offset() as u64),
                ));
            }
            let c0 = br.read_bits(ANS_LOG_TAB_SIZE)? as u16;
            let mut counts = vec![0u16; s0.max(s1) + 1];
            counts[s0] = c0;
            counts[s1] = ANS_TAB_SIZE as u16 - c0;
            return Self::from_counts(&counts, log_alpha_size);
        }

        if br.read_bool()? {
            // Flat distribution.
            let alpha = br.read_u8_ans()? as usize + 1;
            if alpha > max_alpha {
                return Err(ImgError::malformed(
                    "JXL flat rANS alphabet out of range",
                    Some(br.byte_offset() as u64),
                ));
            }
            let base = (ANS_TAB_SIZE as usize / alpha) as u16;
            let rem = ANS_TAB_SIZE as usize % alpha;
            let mut counts = vec![base; alpha];
            for c in &mut counts[..rem] {
                *c += 1;
            }
            return Self::from_counts(&counts, log_alpha_size);
        }

        // General distribution: precision shift, then len = U8() + 3.
        let mut slen = 0u32;
        while slen < 3 && br.read_bool()? {
            slen += 1;
        }
        let shift = (1u32 << slen) - 1 + br.read_bits(slen)?;
        if shift > 13 {
            return Err(ImgError::malformed(
                "invalid JXL rANS precision shift",
                Some(br.byte_offset() as u64),
            ));
        }

        let len = br.read_u8_ans()? as usize + 3;
        if len > max_alpha {
            return Err(ImgError::malformed(
                "JXL rANS histogram length exceeds alphabet size",
                Some(br.byte_offset() as u64),
            ));
        }

        let mut logcounts = [0u8; 256];
        let mut same = [0u16; 256];
        let mut omit_log = -1i32;
        let mut omit_pos = 0usize;
        let mut i = 0usize;
        while i < len {
            let lc = read_ans_logcount(br)?;
            logcounts[i] = lc;
            if lc == 13 {
                let rle = br.read_u8_ans()? as usize;
                if i == 0 || i + rle + 4 > len {
                    return Err(ImgError::malformed(
                        "invalid JXL rANS histogram RLE run",
                        Some(br.byte_offset() as u64),
                    ));
                }
                same[i] = (rle + 5) as u16;
                i += rle + 4;
                continue;
            }
            if i32::from(lc) > omit_log {
                omit_log = i32::from(lc);
                omit_pos = i;
            }
            i += 1;
        }
        if omit_log < 0 {
            return Err(ImgError::malformed(
                "JXL rANS histogram missing omitted symbol",
                Some(br.byte_offset() as u64),
            ));
        }

        let mut counts = [0u16; 256];
        let mut total = 0u32;
        let mut num_same = 0usize;
        let mut prev_count = 0u16;
        for idx in 0..len {
            if num_same != 0 {
                num_same -= 1;
                counts[idx] = prev_count;
                total += u32::from(prev_count);
                continue;
            }
            let lc = logcounts[idx];
            if lc == 13 {
                num_same = same[idx] as usize - 1;
                if idx == 0 {
                    return Err(ImgError::malformed("invalid JXL rANS RLE start", None));
                }
                // `idx` itself is the first of `rle + 4` repeated entries.
                num_same -= 1;
                counts[idx] = prev_count;
                total += u32::from(prev_count);
                continue;
            }
            if idx == omit_pos {
                prev_count = 0;
                continue;
            }
            let c = if lc == 0 {
                0u16
            } else if lc == 1 {
                1u16
            } else {
                let lci = i32::from(lc);
                let bc = (shift as i32 - ((12 - lci + 1) >> 1)).clamp(0, lci - 1) as u32;
                let extra = br.read_bits(bc)?;
                let shift_up = u32::from(lc - 1) - bc;
                ((1u32 << (lc - 1)) + (extra << shift_up)) as u16
            };
            counts[idx] = c;
            prev_count = c;
            total += u32::from(c);
        }
        if total > ANS_TAB_SIZE {
            return Err(ImgError::malformed(
                "JXL rANS histogram sum exceeds 4096",
                Some(br.byte_offset() as u64),
            ));
        }
        counts[omit_pos] = (ANS_TAB_SIZE - total) as u16;
        Self::from_counts(&counts[..len], log_alpha_size)
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn decode(&self, br: &mut BitReader<'_>, state: &mut u32) -> ImgResult<u32> {
        use core::hint::select_unpredictable;
        let s = *state;
        let idx = s & 0xFFF;
        let bucket = (idx >> self.log_bucket_size) as usize;
        let pos = (idx & self.bucket_mask) as u16;
        let entry = self.table[bucket];
        let is_right = pos >= entry.cutoff;
        let sym = select_unpredictable(is_right, entry.right_sym, bucket as u16);
        let offset = select_unpredictable(is_right, entry.offset_adj.wrapping_add(pos), pos);
        let freq = select_unpredictable(is_right, entry.right_freq, entry.freq);
        let mut next = u32::from(freq) * (s >> ANS_LOG_TAB_SIZE) + u32::from(offset);
        if next < (1u32 << 16) {
            next = (next << 16) | br.read_bits(16)?;
        }
        *state = next;
        Ok(u32::from(sym))
    }
}

#[derive(Clone, Copy)]
struct Lz77Params {
    min_symbol: u32,
    min_length: u32,
    length_uint: HybridUintConfig,
}

#[derive(Clone)]
enum DistKind {
    Prefix(Vec<PrefixCode>),
    Ans(Vec<AnsDist>),
}

/// Decoded ISO/IEC 18181-1 Annex C entropy distribution bundle (shared across groups).
#[derive(Clone)]
pub(super) struct EntropyCode {
    lz77: Option<Lz77Params>,
    cluster_map: Vec<u8>,
    dist_ctx: usize,
    uint_cfgs: Vec<HybridUintConfig>,
    dists: DistKind,
}

impl EntropyCode {
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(super) fn uses_lz77(&self) -> bool {
        self.lz77.is_some()
    }

    /// Approximate retained heap bytes for cumulative [`ResourceBudget`] tracking.
    pub(super) fn heap_bytes(&self) -> u64 {
        let mut total = (self.cluster_map.len() as u64).saturating_add(
            (self.uint_cfgs.len() as u64)
                .saturating_mul(core::mem::size_of::<HybridUintConfig>() as u64),
        );
        match &self.dists {
            DistKind::Prefix(v) => {
                total = total.saturating_add(
                    (v.len() as u64).saturating_mul(core::mem::size_of::<PrefixCode>() as u64),
                );
                for p in v {
                    total = total
                        .saturating_add((p.fast.len() as u64).saturating_mul(4))
                        .saturating_add(
                            (p.slow.len() as u64)
                                .saturating_mul(core::mem::size_of::<(u16, u8)>() as u64),
                        );
                }
            }
            DistKind::Ans(v) => {
                total = total.saturating_add(
                    (v.len() as u64).saturating_mul(core::mem::size_of::<AnsDist>() as u64),
                );
                for a in v {
                    total = total.saturating_add(
                        (a.table.len() as u64)
                            .saturating_mul(core::mem::size_of::<AliasEntry>() as u64),
                    );
                }
            }
        }
        total
    }

    pub(super) fn read(
        br: &mut BitReader<'_>,
        num_contexts: usize,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        Self::read_inner(br, num_contexts, budget, 0)
    }

    fn read_inner(
        br: &mut BitReader<'_>,
        num_contexts: usize,
        budget: &ResourceBudget,
        depth: u32,
    ) -> ImgResult<Self> {
        if num_contexts == 0 {
            return Err(ImgError::malformed(
                "JXL entropy stream with 0 contexts",
                None,
            ));
        }
        let lz77 = if br.read_bool()? {
            if depth > 1 {
                return Err(ImgError::malformed(
                    "nested LZ77 in JXL cluster map",
                    Some(br.byte_offset() as u64),
                ));
            }
            let min_symbol = br.read_u32([(224, 0), (512, 0), (4096, 0), (8, 15)])?;
            let min_length = br.read_u32([(3, 0), (4, 0), (5, 2), (9, 8)])?;
            let length_uint = HybridUintConfig::read(br, 8)?;
            Some(Lz77Params {
                min_symbol,
                min_length,
                length_uint,
            })
        } else {
            None
        };

        let dist_ctx = num_contexts;
        let total_ctx = num_contexts + usize::from(lz77.is_some());
        let cluster_map = read_cluster_map(br, total_ctx, budget, depth)?;
        let num_dists = cluster_map.iter().copied().max().unwrap_or(0) as usize + 1;
        if num_dists > MAX_CLUSTERS {
            return Err(ImgError::malformed("too many JXL entropy clusters", None));
        }

        let use_prefix = br.read_bool()?;
        let log_alpha_size = if use_prefix { 15 } else { 5 + br.read_bits(2)? };
        let mut uint_cfgs = Vec::with_capacity(num_dists);
        for _ in 0..num_dists {
            uint_cfgs.push(HybridUintConfig::read(br, log_alpha_size)?);
        }

        let dists = if use_prefix {
            let mut alpha_sizes = Vec::with_capacity(num_dists);
            for _ in 0..num_dists {
                let sz = if br.read_bool()? {
                    let n = br.read_bits(4)?;
                    1usize + (1usize << n) + br.read_bits(n)? as usize
                } else {
                    1usize
                };
                if sz > MAX_PREFIX_ALPHABET {
                    return Err(ImgError::malformed(
                        "JXL prefix alphabet size exceeds 32768",
                        Some(br.byte_offset() as u64),
                    ));
                }
                alpha_sizes.push(sz);
            }
            let mut codes = Vec::with_capacity(num_dists);
            for sz in alpha_sizes {
                codes.push(PrefixCode::read(br, sz)?);
            }
            DistKind::Prefix(codes)
        } else {
            let mut codes = Vec::with_capacity(num_dists);
            for _ in 0..num_dists {
                codes.push(AnsDist::read(br, log_alpha_size)?);
            }
            DistKind::Ans(codes)
        };

        Ok(Self {
            lz77,
            cluster_map,
            dist_ctx,
            uint_cfgs,
            dists,
        })
    }

    pub(super) fn reader<'a>(
        &'a self,
        br: &mut BitReader<'_>,
        dist_multiplier: u32,
        budget: &'a ResourceBudget,
    ) -> ImgResult<EntropyReader<'a>> {
        let state = match &self.dists {
            DistKind::Prefix(_) => ANS_SIGNATURE,
            DistKind::Ans(_) => br.read_bits(32)?,
        };
        Ok(EntropyReader {
            code: self,
            budget,
            state,
            dist_multiplier,
            window: Vec::new(),
            num_decoded: 0,
            num_to_copy: 0,
            copy_pos: 0,
        })
    }
}

pub(super) fn read_cluster_map(
    br: &mut BitReader<'_>,
    num_contexts: usize,
    budget: &ResourceBudget,
    depth: u32,
) -> ImgResult<Vec<u8>> {
    if num_contexts == 1 {
        return Ok(vec![0]);
    }
    let mut map = try_alloc_filled(num_contexts, 0u8, budget)?;
    if br.read_bool()? {
        let nbits = br.read_bits(2)?;
        if nbits > 0 {
            for slot in &mut map {
                *slot = br.read_bits(nbits)? as u8;
            }
        }
        return Ok(map);
    }
    if depth > 0 {
        return Err(ImgError::malformed(
            "recursive JXL cluster map",
            Some(br.byte_offset() as u64),
        ));
    }
    let use_mtf = br.read_bool()?;
    let nested = EntropyCode::read_inner(br, 1, budget, depth + 1)?;
    let mut reader = nested.reader(br, 0, budget)?;
    for slot in &mut map {
        let v = reader.read_symbol(br, 0)?;
        if v >= MAX_CLUSTERS as u32 {
            return Err(ImgError::malformed(
                "JXL cluster index >= 256",
                Some(br.byte_offset() as u64),
            ));
        }
        *slot = v as u8;
    }
    reader.check_final_state(br)?;
    if use_mtf {
        let mut mtf = [0u8; 256];
        for (i, slot) in mtf.iter_mut().enumerate() {
            *slot = i as u8;
        }
        for slot in &mut map {
            let idx = *slot as usize;
            let val = mtf[idx];
            *slot = val;
            if idx > 0 {
                mtf.copy_within(0..idx, 1);
                mtf[0] = val;
            }
        }
    }
    Ok(map)
}

/// Stateful per-stream symbol decoder backed by an [`EntropyCode`].
pub(super) struct EntropyReader<'a> {
    code: &'a EntropyCode,
    budget: &'a ResourceBudget,
    state: u32,
    dist_multiplier: u32,
    window: Vec<u32>,
    num_decoded: usize,
    num_to_copy: u32,
    copy_pos: usize,
}

impl EntropyReader<'_> {
    #[inline]
    pub(super) fn set_dist_multiplier(&mut self, mult: u32) {
        self.dist_multiplier = mult;
    }

    #[inline]
    fn decode_token(&mut self, br: &mut BitReader<'_>, cluster: usize) -> ImgResult<u32> {
        match &self.code.dists {
            DistKind::Prefix(codes) => codes[cluster].decode(br),
            DistKind::Ans(codes) => codes[cluster].decode(br, &mut self.state),
        }
    }

    #[inline]
    fn push_window(&mut self, val: u32) -> ImgResult<()> {
        if self.window.len() < LZ77_WINDOW_SIZE {
            try_push_budgeted(&mut self.window, val, LZ77_WINDOW_SIZE, self.budget)?;
        } else {
            self.window[self.num_decoded & LZ77_WINDOW_MASK] = val;
        }
        self.num_decoded = self.num_decoded.wrapping_add(1);
        Ok(())
    }

    #[inline]
    pub(super) fn has_no_lz77(&self) -> bool {
        self.code.lz77.is_none()
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn read_symbol_no_lz77(
        &mut self,
        br: &mut BitReader<'_>,
        ctx: usize,
    ) -> ImgResult<u32> {
        let cluster = self.code.cluster_map[ctx] as usize;
        let tok = match &self.code.dists {
            DistKind::Ans(codes) => codes[cluster].decode(br, &mut self.state)?,
            DistKind::Prefix(codes) => codes[cluster].decode(br)?,
        };
        self.code.uint_cfgs[cluster].decode(br, tok)
    }

    #[inline]
    pub(super) fn read_symbol(&mut self, br: &mut BitReader<'_>, ctx: usize) -> ImgResult<u32> {
        if self.num_to_copy > 0 {
            let sym = if self.window.is_empty() {
                0
            } else {
                self.window[self.copy_pos & LZ77_WINDOW_MASK]
            };
            self.copy_pos = self.copy_pos.wrapping_add(1);
            self.num_to_copy -= 1;
            self.push_window(sym)?;
            return Ok(sym);
        }

        let cluster = self.code.cluster_map[ctx] as usize;
        let tok = self.decode_token(br, cluster)?;
        if let Some(lz) = self.code.lz77 {
            if tok >= lz.min_symbol {
                let len = lz
                    .min_length
                    .checked_add(lz.length_uint.decode(br, tok - lz.min_symbol)?)
                    .ok_or_else(|| ImgError::malformed("JXL LZ77 length overflow", None))?;
                if len == 0 {
                    return Err(ImgError::malformed("JXL LZ77 zero copy length", None));
                }
                let dcluster = self.code.cluster_map[self.code.dist_ctx] as usize;
                let dtok = self.decode_token(br, dcluster)?;
                let dsym = self.code.uint_cfgs[dcluster].decode(br, dtok)?;
                let mut dist = if self.dist_multiplier == 0 {
                    (dsym as usize).saturating_add(1)
                } else if (dsym as usize) < DISTANCE_MAP.len() {
                    let (dx, dy) = DISTANCE_MAP[dsym as usize];
                    let d = i64::from(dy) * i64::from(self.dist_multiplier) + i64::from(dx);
                    usize::try_from(d.max(1)).unwrap_or(LZ77_WINDOW_SIZE)
                } else {
                    ((dsym as usize) - DISTANCE_MAP.len()).saturating_add(1)
                };
                dist = dist.min(self.window.len());
                if dist == 0 {
                    self.copy_pos = 0;
                    self.num_to_copy = len - 1;
                    self.push_window(0)?;
                    return Ok(0);
                }
                let pos = self.num_decoded.wrapping_sub(dist);
                let sym = self.window[pos & LZ77_WINDOW_MASK];
                self.copy_pos = pos.wrapping_add(1);
                self.num_to_copy = len - 1;
                self.push_window(sym)?;
                return Ok(sym);
            }
            let sym = self.code.uint_cfgs[cluster].decode(br, tok)?;
            self.push_window(sym)?;
            return Ok(sym);
        }

        self.code.uint_cfgs[cluster].decode(br, tok)
    }

    /// ISO/IEC 18181-1 §C.2.3 final rANS checksum check (`state == 0x130000`).
    pub(super) fn check_final_state(&self, br: &BitReader<'_>) -> ImgResult<()> {
        if self.state != ANS_SIGNATURE {
            return Err(ImgError::malformed(
                format!("JXL rANS final state mismatch (0x{:08x})", self.state),
                Some(br.byte_offset() as u64),
            ));
        }
        Ok(())
    }
}

/// ISO/IEC 18181-1 §C.2.5 Lehmer-coded permutation decoder (used for permuted TOC).
pub(super) fn read_permutation(
    br: &mut BitReader<'_>,
    size: usize,
    skip: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<usize>> {
    let code = EntropyCode::read(br, 8, budget)?;
    let mut reader = code.reader(br, 0, budget)?;
    let perm = read_permutation_with_reader(br, &mut reader, size, skip, budget)?;
    reader.check_final_state(br)?;
    Ok(perm)
}

/// Decode one Lehmer-coded permutation from an existing 8-context [`EntropyReader`]
/// (used for VarDCT `HfPass` coefficient orders, ISO/IEC 18181-1 §G.1.3).
pub(super) fn read_permutation_with_reader(
    br: &mut BitReader<'_>,
    reader: &mut EntropyReader<'_>,
    size: usize,
    skip: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<usize>> {
    let end_ctx =
        ceil_log2(u32::try_from(size).unwrap_or(u32::MAX).saturating_add(1)).min(7) as usize;
    let end = reader.read_symbol(br, end_ctx)? as usize;
    if end > size.saturating_sub(skip) {
        return Err(ImgError::malformed(
            "invalid JXL permutation length",
            Some(br.byte_offset() as u64),
        ));
    }
    let mut lehmer = try_alloc_filled(size, 0usize, budget)?;
    let mut last = 0u32;
    for (i, slot) in lehmer.iter_mut().enumerate().skip(skip).take(end) {
        let ctx = ceil_log2(last.saturating_add(1)).min(7) as usize;
        let v = reader.read_symbol(br, ctx)?;
        if v as usize >= size - i {
            return Err(ImgError::malformed(
                "JXL Lehmer code out of range",
                Some(br.byte_offset() as u64),
            ));
        }
        *slot = v as usize;
        last = v;
    }
    decode_lehmer(&lehmer, budget)
}

/// Decode a validated Lehmer code (`lehmer[i] < size - i`) into a permutation
/// of `0..size` in `O(N log N)` using a Fenwick tree.
fn decode_lehmer(lehmer: &[usize], budget: &ResourceBudget) -> ImgResult<Vec<usize>> {
    let size = lehmer.len();
    let bit_len = size
        .checked_add(1)
        .ok_or_else(|| ImgError::overflow("jxl_lehmer_bit", Some(size as u64), None))?;
    let mut bit = try_alloc_filled(bit_len, 0usize, budget)?;
    for (i, slot) in bit.iter_mut().enumerate().skip(1) {
        *slot = i & i.wrapping_neg();
    }
    let top_bit = if size == 0 {
        0
    } else {
        1usize << (usize::BITS - 1 - size.leading_zeros())
    };
    let mut perm = try_alloc_filled(size, 0usize, budget)?;
    for (out, &idx) in perm.iter_mut().zip(lehmer.iter()) {
        let mut pos = 0usize;
        let mut rem = idx;
        let mut step = top_bit;
        while step > 0 {
            let next = pos + step;
            if next <= size && bit[next] <= rem {
                rem -= bit[next];
                pos = next;
            }
            step >>= 1;
        }
        *out = pos;
        let mut k = pos + 1;
        while k <= size {
            bit[k] -= 1;
            k += k & k.wrapping_neg();
        }
    }
    Ok(perm)
}

// ---------------------------------------------------------------------------
// Encoder helpers: length-limited canonical prefix codes (ISO/IEC 18181-1 §C.2.2)
// ---------------------------------------------------------------------------

/// Canonical LSB-first `(reversed_code, bit_len)` table for encoding.
pub(super) struct EncPrefixCode {
    pub(super) alphabet_size: usize,
    pub(super) lengths: Vec<u8>,
    pub(super) codes: Vec<(u32, u8)>,
}

/// Build length-limited (`<= max_bits`) canonical Huffman lengths from `freqs`.
fn build_limited_lengths(freqs: &[u64], max_bits: u8) -> Vec<u8> {
    let mut lens = vec![0u8; freqs.len()];
    let mut active: Vec<(u64, usize)> = freqs
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f > 0)
        .map(|(s, &f)| (f, s))
        .collect();
    if active.is_empty() {
        return lens;
    }
    if active.len() == 1 {
        lens[active[0].1] = 1;
        return lens;
    }
    compact_sort(&mut active);

    // Standard Huffman tree using a sorted-merge over leaves and internal nodes.
    let n = active.len();
    let mut parent = vec![usize::MAX; 2 * n - 1];
    let mut weight = vec![0u64; 2 * n - 1];
    for (i, &(f, _)) in active.iter().enumerate() {
        weight[i] = f;
    }
    let mut li = 0usize;
    let mut ii = n;
    for next in n..(2 * n - 1) {
        let a = if li < n && (ii >= next || weight[li] <= weight[ii]) {
            let x = li;
            li += 1;
            x
        } else {
            let x = ii;
            ii += 1;
            x
        };
        let b = if li < n && (ii >= next || weight[li] <= weight[ii]) {
            let x = li;
            li += 1;
            x
        } else {
            let x = ii;
            ii += 1;
            x
        };
        parent[a] = next;
        parent[b] = next;
        weight[next] = weight[a].saturating_add(weight[b]);
    }

    let mut depth = vec![0u32; 2 * n - 1];
    let mut counts = vec![0usize; (max_bits as usize) + 1];
    let mut overflow = 0i64;
    for i in (0..(2 * n - 2)).rev() {
        depth[i] = depth[parent[i]] + 1;
    }
    let mb = max_bits as usize;
    for &d in &depth[..n] {
        let du = d as usize;
        if du > mb {
            counts[mb] += 1;
        } else {
            counts[du] += 1;
        }
    }
    // Fix Kraft sum if any code exceeded `max_bits`.
    let target = 1i64 << mb;
    let mut used = 0i64;
    for (l, &c) in counts.iter().enumerate().skip(1) {
        used += (c as i64) << (mb - l);
    }
    overflow += used - target;
    while overflow > 0 {
        // Lengthen the deepest symbol strictly shorter than `mb`.
        let mut l = mb - 1;
        while l > 0 && counts[l] == 0 {
            l -= 1;
        }
        counts[l] -= 1;
        counts[l + 1] += 1;
        overflow -= 1i64 << (mb - l - 1);
    }
    while overflow < 0 {
        // Shorten a symbol whose step fits in `-overflow`.
        let mut changed = false;
        for l in 2..=mb {
            let step = 1i64 << (mb - l);
            if counts[l] > 0 && step <= -overflow {
                counts[l] -= 1;
                counts[l - 1] += 1;
                overflow += step;
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }

    // Assign shortest lengths to most frequent symbols.
    let mut idx = n;
    for (l, &c) in counts.iter().enumerate().skip(1) {
        for _ in 0..c {
            idx -= 1;
            lens[active[idx].1] = l as u8;
        }
    }
    lens
}

fn canonical_codes(lengths: &[u8]) -> Vec<(u32, u8)> {
    let mut counts = [0u32; 16];
    let mut nz = 0usize;
    for &l in lengths {
        if l > 0 {
            counts[l as usize] += 1;
            nz += 1;
        }
    }
    let mut out = vec![(0u32, 0u8); lengths.len()];
    if nz <= 1 {
        return out;
    }
    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for l in 1..=15usize {
        code = (code + counts[l - 1]) << 1;
        next_code[l] = code;
    }
    for (s, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            out[s] = (reverse_bits(c, u32::from(l)), l);
        }
    }
    out
}

impl EncPrefixCode {
    pub(super) fn from_freqs(freqs: &[u64]) -> Self {
        let last_nz = freqs.iter().rposition(|&f| f > 0).unwrap_or(0);
        let alphabet_size = last_nz + 1;
        let lengths = build_limited_lengths(&freqs[..alphabet_size], 15);
        let codes = canonical_codes(&lengths);
        Self {
            alphabet_size,
            lengths,
            codes,
        }
    }

    pub(super) fn write_alphabet_size(&self, bw: &mut BitWriter) {
        if self.alphabet_size <= 1 {
            bw.write_bool(false);
        } else {
            let v = (self.alphabet_size - 1) as u32;
            let n = 31 - v.leading_zeros();
            bw.write_bool(true);
            bw.write_bits(n, 4);
            bw.write_bits(v - (1u32 << n), n);
        }
    }

    pub(super) fn write_tree(&self, bw: &mut BitWriter) {
        if self.alphabet_size <= 1 {
            return;
        }
        let mut nz: Vec<(u8, usize)> = self
            .lengths
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l > 0)
            .map(|(s, &l)| (l, s))
            .collect();
        compact_sort(&mut nz);
        if nz.len() <= 4 {
            let sym_bits = ceil_log2(self.alphabet_size as u32);
            bw.write_bits(1, 2); // hskip = 1 (simple)
            bw.write_bits((nz.len() - 1) as u32, 2);
            for &(_, s) in &nz {
                bw.write_bits(s as u32, sym_bits);
            }
            if nz.len() == 4 {
                bw.write_bool(nz[0].0 == 1);
            }
            return;
        }

        // Complex prefix code (hskip = 0), emitting literal lengths 0..=15.
        let mut cl_freqs = [0u64; 18];
        for &l in &self.lengths {
            cl_freqs[l as usize] += 1;
        }
        let cl_lens = build_limited_lengths(&cl_freqs, 5);
        let cl_codes = canonical_codes(&cl_lens);
        // Fixed level-0 codes (LSB-first) for lengths [2, 4, 3, 2, 2, 4].
        const CL0: [(u32, u32); 6] = [
            (0b00, 2),   // 0
            (0b0111, 4), // 1
            (0b011, 3),  // 2
            (0b10, 2),   // 3
            (0b01, 2),   // 4
            (0b1111, 4), // 5
        ];
        bw.write_bits(0, 2); // hskip = 0
        let mut space = 32i32;
        for &slot in &CL_ORDER {
            let v = cl_lens[slot];
            let (bits, bl) = CL0[v as usize];
            bw.write_bits(bits, bl);
            if v != 0 {
                space -= 32 >> v;
                if space <= 0 {
                    break;
                }
            }
        }
        let mut space = 32_768i32;
        for &l in &self.lengths {
            let (bits, bl) = cl_codes[l as usize];
            bw.write_bits(bits, u32::from(bl));
            if l != 0 {
                space -= 32_768 >> l;
                if space <= 0 {
                    break;
                }
            }
        }
    }

    #[inline]
    pub(super) fn write_token(&self, bw: &mut BitWriter, tok: u32) {
        let (bits, bl) = self.codes[tok as usize];
        bw.write_bits(bits, u32::from(bl));
    }
}

/// Write a prefix-coded `EntropyCode` header with `<= 8` simple-clustered contexts
/// (each context maps to its own cluster `0..codes.len()`, or `0` for `len == 1`).
pub(super) fn write_prefix_entropy_header(
    bw: &mut BitWriter,
    cluster_map: &[u8],
    cfgs: &[HybridUintConfig],
    codes: &[EncPrefixCode],
) {
    bw.write_bool(false); // lz77 disabled
    if cluster_map.len() > 1 {
        let max_c = cluster_map.iter().copied().max().unwrap_or(0);
        let nbits = ceil_log2(u32::from(max_c) + 1);
        debug_assert!(nbits <= 3);
        bw.write_bool(true); // simple clustering
        bw.write_bits(nbits, 2);
        if nbits > 0 {
            for &c in cluster_map {
                bw.write_bits(u32::from(c), nbits);
            }
        }
    }
    bw.write_bool(true); // use_prefix_code
    for cfg in cfgs {
        cfg.write(bw, 15);
    }
    for code in codes {
        code.write_alphabet_size(bw);
    }
    for code in codes {
        code.write_tree(bw);
    }
}

// Placed after all production items so `wasm32` line numbers remain byte-identical.
#[cfg(not(target_arch = "wasm32"))]
impl EntropyCode {
    /// Construct a reader reusing a caller-owned LZ77 window allocation (cleared first).
    pub(super) fn reader_with_window<'a>(
        &'a self,
        br: &mut BitReader<'_>,
        dist_multiplier: u32,
        budget: &'a ResourceBudget,
        mut window: Vec<u32>,
    ) -> ImgResult<EntropyReader<'a>> {
        window.clear();
        let mut r = self.reader(br, dist_multiplier, budget)?;
        r.window = window;
        Ok(r)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl EntropyReader<'_> {
    /// Return the LZ77 history buffer for reuse across subsequent streams.
    #[inline]
    pub(super) fn into_window(self) -> Vec<u32> {
        self.window
    }
}

/// Sort a slice of unique-key `Ord` items; uses a compact `O(n log n)` heapsort
/// on `wasm32` to avoid pulling `core::slice::sort::stable` (`driftsort`).
fn compact_sort<T: Ord>(s: &mut [T]) {
    #[cfg(not(target_arch = "wasm32"))]
    s.sort();
    #[cfg(target_arch = "wasm32")]
    compact_heapsort(s);
}

#[cfg(any(target_arch = "wasm32", test))]
fn compact_heapsort<T: Ord>(s: &mut [T]) {
    fn sift_down<T: Ord>(s: &mut [T], mut root: usize, end: usize) {
        loop {
            let left = root * 2 + 1;
            if left >= end {
                break;
            }
            let right = left + 1;
            let child = if right < end && s[left] < s[right] {
                right
            } else {
                left
            };
            if s[root] < s[child] {
                s.swap(root, child);
                root = child;
            } else {
                break;
            }
        }
    }
    let n = s.len();
    if n <= 1 {
        return;
    }
    for start in (0..n / 2).rev() {
        sift_down(s, start, n);
    }
    for end in (1..n).rev() {
        s.swap(0, end);
        sift_down(s, 0, end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_heapsort_matches_std_sort() {
        for n in [0usize, 1, 2, 3, 7, 16, 63, 257] {
            let mut st = 0x517c_c1b7_2722_0a95u64 ^ (n as u64);
            let mut got: Vec<(u64, usize)> = (0..n)
                .map(|i| {
                    st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    ((st >> 58), i)
                })
                .collect();
            let mut want = got.clone();
            want.sort_by_key(|&(f, s)| (f, s));
            compact_heapsort(&mut got);
            assert_eq!(got, want, "n={n}");
        }
    }

    #[test]
    fn decode_lehmer_matches_naive() {
        let budget = ResourceBudget::default();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for size in [0usize, 1, 2, 3, 7, 16, 31, 64, 257] {
            for trial in 0..8 {
                let mut lehmer = Vec::with_capacity(size);
                for i in 0..size {
                    let rem = size - i;
                    let v = match trial {
                        0 => 0,
                        1 => rem - 1,
                        _ => {
                            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                            ((seed >> 33) as usize) % rem
                        }
                    };
                    lehmer.push(v);
                }
                let mut temp: Vec<usize> = (0..size).collect();
                let expected: Vec<usize> = lehmer.iter().map(|&idx| temp.remove(idx)).collect();
                assert_eq!(
                    decode_lehmer(&lehmer, &budget).ok(),
                    Some(expected),
                    "size={size} trial={trial}"
                );
            }
        }
        // Budget rejection on tight max_live_bytes.
        let mut tight = budget;
        tight.max_live_bytes = 64;
        assert!(matches!(
            decode_lehmer(&[0usize; 64], &tight),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }
}
