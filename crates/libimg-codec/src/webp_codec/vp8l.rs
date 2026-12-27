//! Clean-room IETF RFC 9649 §3 VP8L lossless bitstream decoder.
//!
//! Supports canonical simple/normal prefix codes (flat 2-level arena-backed
//! lookup tables with strict Kraft completeness checks), spatially variant
//! meta-prefix codes, color cache (`1..=11` bits), LZ77 backward references
//! with the 120-entry 2D distance map, and all four inverse transforms
//! (`Predictor`, `Color`, `SubtractGreen`, `ColorIndexing`) applied in place.

use libimg_core::{ImgError, ImgResult};

use super::LiveBudget;

pub(super) const VP8L_SIGNATURE: u8 = 0x2F;
pub(super) const VP8L_MAX_DIM: u32 = 16_384;
pub(super) const NUM_LITERAL_CODES: usize = 256;
pub(super) const NUM_LENGTH_CODES: usize = 24;
pub(super) const NUM_DISTANCE_CODES: usize = 40;
pub(super) const NUM_CODE_LENGTH_CODES: usize = 19;
pub(super) const MAX_CODE_LEN: usize = 15;
pub(super) const MAX_COLOR_CACHE_BITS: u32 = 11;
pub(super) const COLOR_CACHE_HASH_MUL: u32 = 0x1e35_a7bd;

const MAX_ALPHABET: usize = NUM_LITERAL_CODES + NUM_LENGTH_CODES + (1 << MAX_COLOR_CACHE_BITS);
const MAX_ROOT_BITS: u32 = 10;
const ROOT_SIZE: usize = 1 << MAX_ROOT_BITS;
const ROOT_MASK: usize = ROOT_SIZE - 1;
const MAX_CL_BITS: usize = 7;
/// Minimum encoded bit length of one prefix code group (5 simple 1-symbol 1-bit codes).
const MIN_BITS_PER_GROUP: u64 = 20;

pub(super) const TRANSFORM_PREDICTOR: u32 = 0;
pub(super) const TRANSFORM_COLOR: u32 = 1;
pub(super) const TRANSFORM_SUBTRACT_GREEN: u32 = 2;
pub(super) const TRANSFORM_COLOR_INDEXING: u32 = 3;

/// RFC 9649 §3.7.2.1.2 `kCodeLengthCodeOrder`.
pub(super) const CODE_LENGTH_ORDER: [usize; NUM_CODE_LENGTH_CODES] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// RFC 9649 §3.6.2.2.1 Figure 20: 120-entry 2D `(xi, yi)` distance map.
pub(super) const DISTANCE_MAP: [(i8, i8); 120] = [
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

/// Register-sized error for tight VP8L entropy loops.
#[derive(Clone, Copy)]
enum Vp8lErr {
    Truncated,
    BadBackref,
}

impl Vp8lErr {
    #[cold]
    fn into_img(self, offset: u64) -> ImgError {
        match self {
            Self::Truncated => ImgError::malformed("truncated WebP VP8L bitstream", Some(offset)),
            Self::BadBackref => ImgError::malformed(
                "WebP VP8L LZ77 backward reference out of bounds",
                Some(offset),
            ),
        }
    }
}

/// 64-bit LSB-first bitstream reader.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        let mut br = Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        };
        br.refill();
        br
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn refill(&mut self) {
        if self.bits <= 32 {
            if self.data.len() - self.pos >= 8 {
                self.refill_uncond();
            } else {
                self.refill_slow();
            }
        }
    }

    /// Refill to `57..=64` valid bits. Caller ensures `self.bits < 64` and
    /// `self.data.len() - self.pos >= 8`.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn refill_uncond(&mut self) {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        let word = u64::from_le_bytes(raw);
        self.buf |= word << self.bits;
        let consumed = ((64 - self.bits) >> 3) as usize;
        self.pos += consumed;
        self.bits += (consumed as u32) * 8;
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn ensure_fast(&mut self, need: u32) {
        if self.bits < need {
            self.refill_uncond();
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn read_bits_fast(&mut self, n: u32) -> u32 {
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        val
    }

    #[cold]
    fn refill_slow(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= u64::from(self.data[self.pos]) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn read_bits(&mut self, n: u32) -> Result<u32, Vp8lErr> {
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return Err(Vp8lErr::Truncated);
            }
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline]
    fn read_bits_img(&mut self, n: u32, offset: u64) -> ImgResult<u32> {
        self.read_bits(n).map_err(|e| e.into_img(offset))
    }

    #[inline]
    fn remaining_bits(&self) -> u64 {
        u64::from(self.bits).saturating_add(((self.data.len() - self.pos) as u64).saturating_mul(8))
    }
}

/// Compact handle into a flat `Vec<u32>` prefix-table arena.
///
/// When `root_mask == 0`, the code is a single-symbol leaf consuming 0 bits.
/// Otherwise, root entries pack `(symbol << 8) | len` for `len <= MAX_ROOT_BITS`
/// and `(rel_sub_offset << 8) | (MAX_ROOT_BITS + sub_bits)` for secondary tables.
/// Secondary entries pack `(symbol << 8) | total_len`.
#[derive(Clone, Copy, Default)]
struct PrefixTable {
    offset: u32,
    root_mask: u16,
    single: u16,
}

impl PrefixTable {
    #[inline]
    fn single(sym: u16) -> Self {
        Self {
            offset: 0,
            root_mask: 0,
            single: sym,
        }
    }

    /// Decode one symbol assuming `br.bits >= MAX_CODE_LEN` (15).
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn decode_fast(self, arena: &[u32], br: &mut BitReader<'_>) -> u16 {
        if self.root_mask == 0 {
            return self.single;
        }
        let base = self.offset as usize;
        let peek = br.buf as usize;
        let entry = arena[base + (peek & usize::from(self.root_mask))];
        let bits = entry & 0xFF;
        if bits <= MAX_ROOT_BITS {
            br.buf = br.buf.wrapping_shr(entry);
            br.bits -= bits;
            return (entry >> 8) as u16;
        }
        let sub_bits = bits - MAX_ROOT_BITS;
        let sub_off = base + ((entry >> 8) as usize);
        let sub_idx = (peek >> MAX_ROOT_BITS) & ((1usize << sub_bits) - 1);
        let e2 = arena[sub_off + sub_idx];
        let len = e2 & 0xFF;
        br.buf = br.buf.wrapping_shr(e2);
        br.bits -= len;
        (e2 >> 8) as u16
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn decode(self, arena: &[u32], br: &mut BitReader<'_>) -> Result<u16, Vp8lErr> {
        if self.root_mask == 0 {
            return Ok(self.single);
        }
        if br.bits < MAX_CODE_LEN as u32 {
            br.refill();
        }
        let base = self.offset as usize;
        let peek = br.buf as usize;
        let entry = arena[base + (peek & usize::from(self.root_mask))];
        let bits = entry & 0xFF;
        let (sym, len) = if bits <= MAX_ROOT_BITS {
            ((entry >> 8) as u16, bits)
        } else {
            let sub_bits = bits - MAX_ROOT_BITS;
            let sub_off = base + ((entry >> 8) as usize);
            let sub_idx = (peek >> MAX_ROOT_BITS) & ((1usize << sub_bits) - 1);
            let e2 = arena[sub_off + sub_idx];
            ((e2 >> 8) as u16, e2 & 0xFF)
        };
        if br.bits < len {
            return Err(Vp8lErr::Truncated);
        }
        br.buf >>= len;
        br.bits -= len;
        Ok(sym)
    }
}

#[derive(Clone, Copy, Default)]
struct PrefixCodeGroup {
    green: PrefixTable,
    red: PrefixTable,
    blue: PrefixTable,
    alpha: PrefixTable,
    dist: PrefixTable,
    is_trivial_literal: bool,
    is_trivial_code: bool,
    literal_rgba: [u8; 4],
}

/// Budget-tracked flat arena for all prefix tables in one entropy-coded image.
struct TableArena {
    entries: Vec<u32>,
    reserved_entries: usize,
}

impl TableArena {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            reserved_entries: 0,
        }
    }

    fn alloc_slice(&mut self, count: usize, live: &mut LiveBudget<'_>) -> ImgResult<usize> {
        let start = self.entries.len();
        let needed = start
            .checked_add(count)
            .ok_or_else(|| ImgError::overflow("vp8l_huffman_arena", Some(start as u64), None))?;
        if needed > u32::MAX as usize {
            return Err(ImgError::overflow(
                "vp8l_huffman_arena_u32",
                Some(needed as u64),
                None,
            ));
        }
        if needed > self.reserved_entries {
            let extra = (needed - self.reserved_entries).max(self.reserved_entries.min(65_536));
            let grow = if extra > needed - self.reserved_entries {
                // Only amortize when the budget has headroom; otherwise grow exact.
                let extra_bytes = (extra as u64).saturating_mul(4);
                if live.can_reserve(extra_bytes) {
                    extra
                } else {
                    needed - self.reserved_entries
                }
            } else {
                extra
            };
            let grow_bytes = (grow as u64)
                .checked_mul(4)
                .ok_or_else(|| ImgError::overflow("vp8l_huffman_bytes", Some(grow as u64), None))?;
            live.reserve(grow_bytes)?;
            let target_cap = self.reserved_entries + grow;
            if let Some(add) = target_cap.checked_sub(self.entries.len())
                && self.entries.try_reserve_exact(add).is_err()
            {
                live.release(grow_bytes);
                return Err(live.oom_error(grow_bytes));
            }
            self.reserved_entries = target_cap;
        }
        self.entries.resize(needed, 0);
        Ok(start)
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn reverse_bits(code: u16, len: u32) -> usize {
    usize::from(code.reverse_bits() >> (16 - len))
}

/// Build a stack-local single-level prefix table for the 19 code-length codes
/// (max code length 7, zero heap allocation).
fn build_cl_table(
    lens: &[u8; NUM_CODE_LENGTH_CODES],
    table: &mut [u16; 1 << MAX_CL_BITS],
    offset: u64,
) -> ImgResult<(u16, u8)> {
    let mut counts = [0u16; MAX_CL_BITS + 1];
    let mut num_syms = 0usize;
    let mut last_sym = 0u8;
    let mut max_len = 0usize;
    for (sym, &l) in lens.iter().enumerate() {
        if l > 0 {
            let lu = usize::from(l);
            counts[lu] += 1;
            num_syms += 1;
            last_sym = sym as u8;
            if lu > max_len {
                max_len = lu;
            }
        }
    }
    if num_syms == 0 {
        return Err(ImgError::malformed(
            "empty WebP VP8L code-length prefix code",
            Some(offset),
        ));
    }
    if num_syms == 1 {
        if counts[1] != 1 {
            return Err(ImgError::malformed(
                "invalid single-symbol WebP VP8L code-length prefix code",
                Some(offset),
            ));
        }
        return Ok((0, last_sym));
    }
    let mut left = 1i32;
    for &c in &counts[1..=MAX_CL_BITS] {
        left = (left << 1) - i32::from(c);
        if left < 0 {
            return Err(ImgError::malformed(
                "over-subscribed WebP VP8L code-length prefix code",
                Some(offset),
            ));
        }
    }
    if left != 0 {
        return Err(ImgError::malformed(
            "incomplete WebP VP8L code-length prefix code",
            Some(offset),
        ));
    }

    let mut next_code = [0u16; MAX_CL_BITS + 1];
    let mut code = 0u16;
    for len in 1..=max_len {
        code = (code + counts[len - 1]) << 1;
        next_code[len] = code;
    }
    let size = 1usize << max_len;
    for (sym, &l) in lens.iter().enumerate() {
        if l == 0 {
            continue;
        }
        let lu = usize::from(l);
        let c = next_code[lu];
        next_code[lu] += 1;
        let rev = reverse_bits(c, l as u32);
        let step = 1usize << lu;
        let packed = ((sym as u16) << 8) | u16::from(l);
        let mut idx = rev;
        while idx < size {
            table[idx] = packed;
            idx += step;
        }
    }
    Ok(((size - 1) as u16, 0))
}

fn build_prefix_table(
    lens: &[u8],
    arena: &mut TableArena,
    live: &mut LiveBudget<'_>,
    offset: u64,
) -> ImgResult<PrefixTable> {
    let mut counts = [0u16; MAX_CODE_LEN + 1];
    let mut num_syms = 0usize;
    let mut last_sym = 0u16;
    let mut max_len = 0usize;
    for (sym, &l) in lens.iter().enumerate() {
        if l > 0 {
            let lu = usize::from(l);
            counts[lu] += 1;
            num_syms += 1;
            last_sym = sym as u16;
            if lu > max_len {
                max_len = lu;
            }
        }
    }
    if num_syms == 0 {
        return Err(ImgError::malformed(
            "empty WebP VP8L prefix code",
            Some(offset),
        ));
    }
    if num_syms == 1 {
        if counts[1] != 1 {
            return Err(ImgError::malformed(
                "invalid single-symbol WebP VP8L prefix code",
                Some(offset),
            ));
        }
        return Ok(PrefixTable::single(last_sym));
    }

    // Strict Kraft completeness check (RFC 9649 §3.7.2.1).
    let mut left = 1i32;
    for &c in &counts[1..=max_len] {
        left = (left << 1) - i32::from(c);
        if left < 0 {
            return Err(ImgError::malformed(
                "over-subscribed WebP VP8L prefix code",
                Some(offset),
            ));
        }
    }
    if left != 0 {
        return Err(ImgError::malformed(
            "incomplete WebP VP8L prefix code",
            Some(offset),
        ));
    }

    let root_bits = (max_len as u32).min(MAX_ROOT_BITS);
    let root_size = 1usize << root_bits;

    let mut next_code = [0u16; MAX_CODE_LEN + 1];
    let mut code = 0u32;
    for len in 1..=max_len {
        code = (code + u32::from(counts[len - 1])) << 1;
        next_code[len] = code as u16;
    }

    if max_len <= MAX_ROOT_BITS as usize {
        let base = arena.alloc_slice(root_size, live)?;
        let dst = &mut arena.entries[base..base + root_size];
        for (sym, &l) in lens.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let lu = usize::from(l);
            let c = next_code[lu];
            next_code[lu] += 1;
            let packed = ((sym as u32) << 8) | u32::from(l);
            let step = 1usize << lu;
            let mut idx = reverse_bits(c, u32::from(l));
            while idx < root_size {
                dst[idx] = packed;
                idx += step;
            }
        }
        return Ok(PrefixTable {
            offset: base as u32,
            root_mask: (root_size - 1) as u16,
            single: 0,
        });
    }

    // Determine exact secondary subtable sizes before allocating.
    let mut sub_bits = [0u8; 1 << MAX_ROOT_BITS];
    let mut sub_off = [0u32; 1 << MAX_ROOT_BITS];
    let mut total_entries = root_size;
    let root_mask = root_size - 1;
    for len in (MAX_ROOT_BITS as usize + 1)..=max_len {
        let sb = (len as u32 - MAX_ROOT_BITS) as u8;
        for c in next_code[len]..next_code[len] + counts[len] {
            let root_idx = reverse_bits(c, len as u32) & root_mask;
            sub_bits[root_idx] = sb;
        }
    }
    for (i, &sb) in sub_bits.iter().enumerate() {
        if sb > 0 {
            sub_off[i] = total_entries as u32;
            total_entries += 1usize << sb;
        }
    }

    let base = arena.alloc_slice(total_entries, live)?;
    let dst = &mut arena.entries[base..base + total_entries];
    for (i, &sb) in sub_bits.iter().enumerate() {
        if sb > 0 {
            dst[i] = (sub_off[i] << 8) | (MAX_ROOT_BITS + u32::from(sb));
        }
    }

    for (sym, &l) in lens.iter().enumerate() {
        if l == 0 {
            continue;
        }
        let lu = usize::from(l);
        let c = next_code[lu];
        next_code[lu] += 1;
        let rev = reverse_bits(c, u32::from(l));
        let packed = ((sym as u32) << 8) | u32::from(l);
        if lu <= MAX_ROOT_BITS as usize {
            let step = 1usize << lu;
            let mut idx = rev;
            while idx < root_size {
                dst[idx] = packed;
                idx += step;
            }
        } else {
            let root_idx = rev & root_mask;
            let off = sub_off[root_idx] as usize;
            let sub_size = 1usize << sub_bits[root_idx];
            let step = 1usize << (lu - MAX_ROOT_BITS as usize);
            let mut idx = rev >> MAX_ROOT_BITS;
            while idx < sub_size {
                dst[off + idx] = packed;
                idx += step;
            }
        }
    }

    Ok(PrefixTable {
        offset: base as u32,
        root_mask: (root_size - 1) as u16,
        single: 0,
    })
}

fn read_prefix_code(
    br: &mut BitReader<'_>,
    alphabet_size: usize,
    arena: &mut TableArena,
    live: &mut LiveBudget<'_>,
    offset: u64,
) -> ImgResult<PrefixTable> {
    let is_simple = br.read_bits_img(1, offset)? == 1;
    if is_simple {
        let num_symbols = br.read_bits_img(1, offset)? + 1;
        let is_first_8bits = br.read_bits_img(1, offset)?;
        let sym0 = br.read_bits_img(1 + 7 * is_first_8bits, offset)? as usize;
        if sym0 >= alphabet_size {
            return Err(ImgError::malformed(
                "WebP VP8L simple prefix symbol exceeds alphabet size",
                Some(offset),
            ));
        }
        if num_symbols == 1 {
            return Ok(PrefixTable::single(sym0 as u16));
        }
        let sym1 = br.read_bits_img(8, offset)? as usize;
        if sym1 >= alphabet_size {
            return Err(ImgError::malformed(
                "WebP VP8L simple prefix symbol exceeds alphabet size",
                Some(offset),
            ));
        }
        if sym0 == sym1 {
            return Ok(PrefixTable::single(sym0 as u16));
        }
        let (lo, hi) = if sym0 < sym1 {
            (sym0 as u32, sym1 as u32)
        } else {
            (sym1 as u32, sym0 as u32)
        };
        let base = arena.alloc_slice(2, live)?;
        arena.entries[base] = (lo << 8) | 1;
        arena.entries[base + 1] = (hi << 8) | 1;
        return Ok(PrefixTable {
            offset: base as u32,
            root_mask: 1,
            single: 0,
        });
    }

    let num_cl = 4 + br.read_bits_img(4, offset)? as usize;
    let mut cl_lens = [0u8; NUM_CODE_LENGTH_CODES];
    for &slot in &CODE_LENGTH_ORDER[..num_cl] {
        cl_lens[slot] = br.read_bits_img(3, offset)? as u8;
    }
    let mut cl_table = [0u16; 1 << MAX_CL_BITS];
    let (cl_mask, cl_single) = build_cl_table(&cl_lens, &mut cl_table, offset)?;

    let max_symbol = if br.read_bits_img(1, offset)? == 0 {
        alphabet_size
    } else {
        let nbits = 2 + 2 * br.read_bits_img(3, offset)?;
        2 + br.read_bits_img(nbits, offset)? as usize
    };
    if max_symbol > alphabet_size {
        return Err(ImgError::malformed(
            "WebP VP8L prefix max_symbol exceeds alphabet size",
            Some(offset),
        ));
    }

    let mut code_lengths = [0u8; MAX_ALPHABET];
    let mut prev_len = 8u8;
    let mut sym = 0usize;
    let mut rem_reads = max_symbol;
    while sym < alphabet_size && rem_reads > 0 {
        rem_reads -= 1;
        let code = if cl_mask == 0 {
            cl_single
        } else {
            if br.bits < MAX_CL_BITS as u32 {
                br.refill();
            }
            let entry = cl_table[(br.buf as usize) & usize::from(cl_mask)];
            let len = u32::from(entry & 0xFF);
            if br.bits < len {
                return Err(Vp8lErr::Truncated.into_img(offset));
            }
            br.buf >>= len;
            br.bits -= len;
            (entry >> 8) as u8
        };
        if code < 16 {
            code_lengths[sym] = code;
            sym += 1;
            if code != 0 {
                prev_len = code;
            }
        } else {
            let (repeat, val) = match code {
                16 => (3 + br.read_bits_img(2, offset)? as usize, prev_len),
                17 => (3 + br.read_bits_img(3, offset)? as usize, 0),
                _ => (11 + br.read_bits_img(7, offset)? as usize, 0),
            };
            if repeat > alphabet_size - sym {
                return Err(ImgError::malformed(
                    "WebP VP8L code-length repeat exceeds alphabet size",
                    Some(offset),
                ));
            }
            code_lengths[sym..sym + repeat].fill(val);
            sym += repeat;
        }
    }

    build_prefix_table(&code_lengths[..sym], arena, live, offset)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn color_cache_hash(rgba: [u8; 4], shift: u32) -> usize {
    let argb = u32::from_be_bytes([rgba[3], rgba[0], rgba[1], rgba[2]]);
    (COLOR_CACHE_HASH_MUL.wrapping_mul(argb) >> shift) as usize
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn read_lz77_prefix(prefix: usize, br: &mut BitReader<'_>) -> Result<usize, Vp8lErr> {
    if prefix < 4 {
        return Ok(prefix + 1);
    }
    let extra_bits = ((prefix - 2) >> 1) as u32;
    let base = (2 + (prefix & 1)) << extra_bits;
    Ok(base + br.read_bits(extra_bits)? as usize + 1)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn map_distance(dist_code: usize, width: usize) -> usize {
    if dist_code > 120 {
        return dist_code - 120;
    }
    let (xi, yi) = DISTANCE_MAP[dist_code - 1];
    let d = isize::from(xi) + isize::from(yi) * (width as isize);
    if d < 1 { 1 } else { d as usize }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn copy_backref<const HAS_CACHE: bool>(
    out: &mut [[u8; 4]],
    pos: usize,
    dist: usize,
    len: usize,
    cache: &mut [[u8; 4]],
    cache_shift: u32,
) {
    if dist == 1 {
        let px = out[pos - 1];
        out[pos..pos + len].fill(px);
        if HAS_CACHE {
            cache[color_cache_hash(px, cache_shift)] = px;
        }
        return;
    }
    if dist >= len {
        out.copy_within(pos - dist..pos - dist + len, pos);
    } else {
        let mut copied = 0usize;
        while copied < len {
            let chunk = (len - copied).min(dist + copied);
            out.copy_within(pos - dist..pos - dist + chunk, pos + copied);
            copied += chunk;
        }
    }
    if HAS_CACHE {
        for &px in &out[pos..pos + len] {
            cache[color_cache_hash(px, cache_shift)] = px;
        }
    }
}

struct MetaInfo<'a> {
    bits: u32,
    width: usize,
    map: &'a [u16],
}

struct DecodePixelsCtx<'a> {
    width: usize,
    arena: &'a [u32],
    groups: &'a [PrefixCodeGroup],
    meta: Option<MetaInfo<'a>>,
    cache_shift: u32,
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn read_lz77_prefix_fast(prefix: usize, br: &mut BitReader<'_>) -> usize {
    if prefix < 4 {
        return prefix + 1;
    }
    let extra_bits = ((prefix - 2) >> 1) as u32;
    let base = (2 + (prefix & 1)) << extra_bits;
    base + br.read_bits_fast(extra_bits) as usize + 1
}

/// Branchless LSB-first refill keeping `bits` in `56..=63`.
///
/// Caller ensures `bits <= 63` and `data.len() - bpos >= 8`. Any bits written
/// above `bits` (when `bits == 56`, byte `data[bpos]` sits in `56..64`) match
/// the exact unread byte at `data[bpos]` and are masked off on fast-loop exit.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn refill_branchless(data: &[u8], bpos: &mut usize, buf: &mut u64, bits: &mut u32) {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&data[*bpos..*bpos + 8]);
    *buf |= u64::from_le_bytes(raw) << *bits;
    *bpos += ((63 - *bits) >> 3) as usize;
    *bits |= 56;
}

/// Resolve a pre-fetched primary entry from a `MAX_ROOT_BITS` prefix table
/// assuming `bits >= MAX_CODE_LEN` (15).
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn finish_root_entry(entry: u32, tbl: &[u32], buf: &mut u64, bits: &mut u32) -> u16 {
    let len = entry & 0xFF;
    if len <= MAX_ROOT_BITS {
        *buf = buf.wrapping_shr(entry);
        *bits -= len;
        return (entry >> 8) as u16;
    }
    let sub_bits = len - MAX_ROOT_BITS;
    let sub_off = (entry >> 8) as usize;
    let sub_idx = ((*buf as usize) >> MAX_ROOT_BITS) & ((1usize << sub_bits) - 1);
    let e2 = tbl[sub_off + sub_idx];
    *buf = buf.wrapping_shr(e2);
    *bits -= e2 & 0xFF;
    (e2 >> 8) as u16
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_group_run<const HAS_CACHE: bool>(
    br: &mut BitReader<'_>,
    g: &PrefixCodeGroup,
    ctx: &DecodePixelsCtx<'_>,
    cache: &mut [[u8; 4]],
    out: &mut [[u8; 4]],
    mut pos: usize,
    run_end: usize,
) -> Result<usize, Vp8lErr> {
    let total = out.len();
    let width = ctx.width;
    let arena = ctx.arena;
    let cache_shift = ctx.cache_shift;
    let fast_limit = br.data.len().saturating_sub(15);

    // Specialized fast path for full-root opaque-alpha (constant-alpha) RGB groups:
    // fixed-size `&[u32; ROOT_SIZE]` roots remove per-symbol bounds checks and `base +`,
    // and peeking `g_root` before the branchless `bits |= 56` refill hides refill
    // latency behind the green-table load (`56 - 3 * 15 = 11 >= MAX_ROOT_BITS`).
    const FULL_MASK: u16 = ROOT_MASK as u16;
    if !g.is_trivial_literal
        && g.alpha.root_mask == 0
        && g.green.root_mask == FULL_MASK
        && g.red.root_mask == FULL_MASK
        && g.blue.root_mask == FULL_MASK
        && pos < run_end
        && br.pos < fast_limit
    {
        let g_tbl = &arena[g.green.offset as usize..];
        let r_tbl = &arena[g.red.offset as usize..];
        let b_tbl = &arena[g.blue.offset as usize..];
        if let (Ok(g_root), Ok(r_root), Ok(b_root)) = (
            <&[u32; ROOT_SIZE]>::try_from(&g_tbl[..ROOT_SIZE]),
            <&[u32; ROOT_SIZE]>::try_from(&r_tbl[..ROOT_SIZE]),
            <&[u32; ROOT_SIZE]>::try_from(&b_tbl[..ROOT_SIZE]),
        ) {
            let alpha = g.alpha.single as u8;
            let data = br.data;
            let mut bpos = br.pos;
            let mut buf = br.buf;
            let mut bits = br.bits;
            if bits == 64 {
                bpos -= 1;
                bits = 56;
            }
            refill_branchless(data, &mut bpos, &mut buf, &mut bits);
            // Invariant at loop top: `bits` is in `MAX_ROOT_BITS..=63` and
            // `bpos < fast_limit` guarantees `data.len() - bpos >= 16` (enough
            // for two `refill_branchless` calls, each advancing `<= 7` bytes).
            while pos < run_end && bpos < fast_limit {
                let ge = g_root[(buf as usize) & ROOT_MASK];
                refill_branchless(data, &mut bpos, &mut buf, &mut bits);
                let sym = usize::from(finish_root_entry(ge, g_tbl, &mut buf, &mut bits));
                if sym < NUM_LITERAL_CODES {
                    let re = r_root[(buf as usize) & ROOT_MASK];
                    let r = finish_root_entry(re, r_tbl, &mut buf, &mut bits) as u8;
                    let be = b_root[(buf as usize) & ROOT_MASK];
                    let b = finish_root_entry(be, b_tbl, &mut buf, &mut bits) as u8;
                    let px = [r, sym as u8, b, alpha];
                    out[pos] = px;
                    if HAS_CACHE {
                        cache[color_cache_hash(px, cache_shift)] = px;
                    }
                    pos += 1;
                } else if sym < NUM_LITERAL_CODES + NUM_LENGTH_CODES {
                    // `green` (<= 15) + `len_extra` (<= 10) + `dist` (<= 15) = <= 40 <= 56.
                    br.buf = buf;
                    br.bits = bits;
                    let len = read_lz77_prefix_fast(sym - NUM_LITERAL_CODES, br);
                    let dist_sym = usize::from(g.dist.decode_fast(arena, br));
                    buf = br.buf;
                    bits = br.bits;
                    // `dist_extra` <= 18; refill guarantees `bits >= 56 - 18 = 38 >= 10`.
                    refill_branchless(data, &mut bpos, &mut buf, &mut bits);
                    br.buf = buf;
                    br.bits = bits;
                    let dist_code = read_lz77_prefix_fast(dist_sym, br);
                    buf = br.buf;
                    bits = br.bits;
                    let dist = map_distance(dist_code, width);
                    if dist > pos || len > total - pos {
                        return Err(Vp8lErr::BadBackref);
                    }
                    copy_backref::<HAS_CACHE>(out, pos, dist, len, cache, cache_shift);
                    pos += len;
                } else if HAS_CACHE {
                    out[pos] = cache[sym - (NUM_LITERAL_CODES + NUM_LENGTH_CODES)];
                    pos += 1;
                } else {
                    return Err(Vp8lErr::BadBackref);
                }
            }
            // Clear any speculative lookahead bits above `bits` (`bits <= 63`).
            br.pos = bpos;
            br.bits = bits;
            br.buf = buf & ((1u64 << bits) - 1);
        }
    }

    // Fast path: `br.pos < len.saturating_sub(15)` guarantees `len - br.pos >= 16`,
    // so up to two `refill_uncond` calls (each consuming <= 8 bytes) are strictly
    // in bounds and each symbol has >= 15 buffered bits without per-channel EOF checks.
    while pos < run_end && br.pos < fast_limit {
        br.ensure_fast(45);
        let sym = usize::from(g.green.decode_fast(arena, br));
        if sym < NUM_LITERAL_CODES {
            let px = if g.is_trivial_literal {
                [
                    g.literal_rgba[0],
                    sym as u8,
                    g.literal_rgba[2],
                    g.literal_rgba[3],
                ]
            } else {
                let r = g.red.decode_fast(arena, br) as u8;
                let b = g.blue.decode_fast(arena, br) as u8;
                let a = if g.alpha.root_mask == 0 {
                    g.alpha.single as u8
                } else {
                    br.ensure_fast(15);
                    g.alpha.decode_fast(arena, br) as u8
                };
                [r, sym as u8, b, a]
            };
            out[pos] = px;
            if HAS_CACHE {
                cache[color_cache_hash(px, cache_shift)] = px;
            }
            pos += 1;
        } else if sym < NUM_LITERAL_CODES + NUM_LENGTH_CODES {
            // `green` (<= 15) + `len_extra` (<= 10) + `dist` (<= 15) = <= 40 <= 45.
            let len = read_lz77_prefix_fast(sym - NUM_LITERAL_CODES, br);
            let dist_sym = usize::from(g.dist.decode_fast(arena, br));
            br.ensure_fast(18);
            let dist_code = read_lz77_prefix_fast(dist_sym, br);
            let dist = map_distance(dist_code, width);
            if dist > pos || len > total - pos {
                return Err(Vp8lErr::BadBackref);
            }
            copy_backref::<HAS_CACHE>(out, pos, dist, len, cache, cache_shift);
            pos += len;
        } else if HAS_CACHE {
            out[pos] = cache[sym - (NUM_LITERAL_CODES + NUM_LENGTH_CODES)];
            pos += 1;
        } else {
            return Err(Vp8lErr::BadBackref);
        }
    }

    while pos < run_end {
        let sym = usize::from(g.green.decode(arena, br)?);
        if sym < NUM_LITERAL_CODES {
            let px = if g.is_trivial_literal {
                [
                    g.literal_rgba[0],
                    sym as u8,
                    g.literal_rgba[2],
                    g.literal_rgba[3],
                ]
            } else {
                let r = g.red.decode(arena, br)? as u8;
                let b = g.blue.decode(arena, br)? as u8;
                let a = g.alpha.decode(arena, br)? as u8;
                [r, sym as u8, b, a]
            };
            out[pos] = px;
            if HAS_CACHE {
                cache[color_cache_hash(px, cache_shift)] = px;
            }
            pos += 1;
        } else if sym < NUM_LITERAL_CODES + NUM_LENGTH_CODES {
            let len = read_lz77_prefix(sym - NUM_LITERAL_CODES, br)?;
            let dist_sym = usize::from(g.dist.decode(arena, br)?);
            let dist_code = read_lz77_prefix(dist_sym, br)?;
            let dist = map_distance(dist_code, width);
            if dist > pos || len > total - pos {
                return Err(Vp8lErr::BadBackref);
            }
            copy_backref::<HAS_CACHE>(out, pos, dist, len, cache, cache_shift);
            pos += len;
        } else if HAS_CACHE {
            out[pos] = cache[sym - (NUM_LITERAL_CODES + NUM_LENGTH_CODES)];
            pos += 1;
        } else {
            return Err(Vp8lErr::BadBackref);
        }
    }
    Ok(pos)
}

fn decode_pixels_loop<const HAS_CACHE: bool>(
    br: &mut BitReader<'_>,
    ctx: &DecodePixelsCtx<'_>,
    cache: &mut [[u8; 4]],
    out: &mut [[u8; 4]],
) -> Result<(), Vp8lErr> {
    let total = out.len();
    let width = ctx.width;
    let cache_shift = ctx.cache_shift;

    let Some(ref meta) = ctx.meta else {
        let g = ctx.groups[0];
        if g.is_trivial_code {
            out.fill(g.literal_rgba);
            return Ok(());
        }
        decode_group_run::<HAS_CACHE>(br, &g, ctx, cache, out, 0, total)?;
        return Ok(());
    };

    let block_w = 1usize << meta.bits;
    let mut pos = 0usize;
    let mut x = 0usize;
    let mut y = 0usize;
    while pos < total {
        let meta_row = &meta.map[(y >> meta.bits) * meta.width..];
        let mut bx = x >> meta.bits;
        let gi_raw = meta_row[bx];
        while bx + 1 < meta.width && meta_row[bx + 1] == gi_raw {
            bx += 1;
        }
        let g = ctx.groups[usize::from(gi_raw)];
        let run_end_x = ((bx + 1) * block_w).min(width);
        let run_end = pos + (run_end_x - x);

        if g.is_trivial_code {
            out[pos..run_end].fill(g.literal_rgba);
            if HAS_CACHE {
                cache[color_cache_hash(g.literal_rgba, cache_shift)] = g.literal_rgba;
            }
            pos = run_end;
            x = run_end_x;
            if x == width {
                x = 0;
                y += 1;
            }
            continue;
        }

        let start_pos = pos;
        pos = decode_group_run::<HAS_CACHE>(br, &g, ctx, cache, out, pos, run_end)?;
        x += pos - start_pos;
        if x >= width {
            if x < 2 * width {
                x -= width;
                y += 1;
            } else {
                y += x / width;
                x %= width;
            }
        }
    }
    Ok(())
}

fn decode_image_data(
    br: &mut BitReader<'_>,
    dims: (usize, usize),
    allow_meta: bool,
    out: &mut [[u8; 4]],
    live: &mut LiveBudget<'_>,
    offset: u64,
) -> ImgResult<()> {
    let mark = live.mark();
    let res = decode_image_data_inner(br, dims, allow_meta, out, live, offset);
    live.restore(mark);
    res
}

fn decode_image_data_inner(
    br: &mut BitReader<'_>,
    (width, height): (usize, usize),
    allow_meta: bool,
    out: &mut [[u8; 4]],
    live: &mut LiveBudget<'_>,
    offset: u64,
) -> ImgResult<()> {
    let use_cache = br.read_bits_img(1, offset)? == 1;
    let (cache_bits, cache_size) = if use_cache {
        let bits = br.read_bits_img(4, offset)?;
        if !(1..=MAX_COLOR_CACHE_BITS).contains(&bits) {
            return Err(ImgError::malformed(
                format!("invalid WebP VP8L color cache bits {bits}"),
                Some(offset),
            ));
        }
        (bits, 1usize << bits)
    } else {
        (0, 0)
    };

    let mut meta_bits = 0u32;
    let mut meta_w = 0usize;
    let mut meta_map: Vec<u16> = Vec::new();
    let mut num_groups = 1usize;

    if allow_meta && br.read_bits_img(1, offset)? == 1 {
        meta_bits = br.read_bits_img(3, offset)? + 2;
        let block = 1usize << meta_bits;
        meta_w = width.div_ceil(block);
        let meta_h = height.div_ceil(block);
        let meta_len = meta_w
            .checked_mul(meta_h)
            .ok_or_else(|| ImgError::overflow("vp8l_meta_len", Some(meta_w as u64), None))?;
        let mut entropy_img = live.alloc_filled(meta_len, [0u8; 4])?;
        decode_image_data(br, (meta_w, meta_h), false, &mut entropy_img, live, offset)?;
        let mut map = live.alloc_filled(meta_len, 0u16)?;
        let mut max_code = 0u16;
        for (dst, px) in map.iter_mut().zip(entropy_img.iter()) {
            let code = (u16::from(px[0]) << 8) | u16::from(px[1]);
            *dst = code;
            if code > max_code {
                max_code = code;
            }
        }
        drop(entropy_img);
        live.release((meta_len as u64) * 4);
        num_groups = usize::from(max_code) + 1;
        if num_groups == 1 {
            drop(map);
            live.release((meta_len as u64) * 2);
        } else {
            meta_map = map;
        }
    }

    // Reject impossible meta-prefix group counts before allocating (each group
    // requires at least 5 simple 1-symbol 1-bit codes = 20 bits).
    let min_bits = (num_groups as u64).saturating_mul(MIN_BITS_PER_GROUP);
    if min_bits > br.remaining_bits() {
        return Err(ImgError::malformed(
            "truncated WebP VP8L prefix code groups",
            Some(offset),
        ));
    }

    let green_alpha = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size;
    let mut groups = live.alloc_cap::<PrefixCodeGroup>(num_groups)?;
    let mut arena = TableArena::new();
    for _ in 0..num_groups {
        let green = read_prefix_code(br, green_alpha, &mut arena, live, offset)?;
        let red = read_prefix_code(br, NUM_LITERAL_CODES, &mut arena, live, offset)?;
        let blue = read_prefix_code(br, NUM_LITERAL_CODES, &mut arena, live, offset)?;
        let alpha = read_prefix_code(br, NUM_LITERAL_CODES, &mut arena, live, offset)?;
        let dist = read_prefix_code(br, NUM_DISTANCE_CODES, &mut arena, live, offset)?;
        let is_trivial_literal = red.root_mask == 0 && blue.root_mask == 0 && alpha.root_mask == 0;
        let is_trivial_code = is_trivial_literal
            && green.root_mask == 0
            && usize::from(green.single) < NUM_LITERAL_CODES;
        let literal_rgba = [
            red.single as u8,
            green.single as u8,
            blue.single as u8,
            alpha.single as u8,
        ];
        groups.push(PrefixCodeGroup {
            green,
            red,
            blue,
            alpha,
            dist,
            is_trivial_literal,
            is_trivial_code,
            literal_rgba,
        });
    }

    let meta = if meta_map.is_empty() {
        None
    } else {
        Some(MetaInfo {
            bits: meta_bits,
            width: meta_w,
            map: &meta_map,
        })
    };

    if cache_bits > 0 {
        let mut cache = live.alloc_filled(cache_size, [0u8; 4])?;
        let ctx = DecodePixelsCtx {
            width,
            arena: &arena.entries,
            groups: &groups,
            meta,
            cache_shift: 32 - cache_bits,
        };
        decode_pixels_loop::<true>(br, &ctx, &mut cache, out).map_err(|e| e.into_img(offset))
    } else {
        let ctx = DecodePixelsCtx {
            width,
            arena: &arena.entries,
            groups: &groups,
            meta,
            cache_shift: 0,
        };
        decode_pixels_loop::<false>(br, &ctx, &mut [], out).map_err(|e| e.into_img(offset))
    }
}

enum Transform {
    Predictor {
        bits: u32,
        tw: usize,
        modes: Vec<u8>,
    },
    Color {
        bits: u32,
        tw: usize,
        data: Vec<[u8; 4]>,
    },
    SubtractGreen,
    ColorIndexing {
        orig_w: usize,
        width_bits: u32,
        palette: Box<[[u8; 4]; 256]>,
    },
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn add_px(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    let ua = u32::from_ne_bytes(a);
    let ub = u32::from_ne_bytes(b);
    let lo = (ua & 0x00ff_00ff).wrapping_add(ub & 0x00ff_00ff) & 0x00ff_00ff;
    let hi = (ua & 0xff00_ff00).wrapping_add(ub & 0xff00_ff00) & 0xff00_ff00;
    (lo | hi).to_ne_bytes()
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn avg2_px(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    let ua = u32::from_ne_bytes(a);
    let ub = u32::from_ne_bytes(b);
    let avg = (((ua ^ ub) & 0xfefe_fefe) >> 1) + (ua & ub);
    avg.to_ne_bytes()
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn select_px(l: [u8; 4], t: [u8; 4], tl: [u8; 4]) -> [u8; 4] {
    // |L + T - TL - L| = |T - TL|, |L + T - TL - T| = |L - TL|.
    let pl = u16::from(t[0].abs_diff(tl[0]))
        + u16::from(t[1].abs_diff(tl[1]))
        + u16::from(t[2].abs_diff(tl[2]))
        + u16::from(t[3].abs_diff(tl[3]));
    let pt = u16::from(l[0].abs_diff(tl[0]))
        + u16::from(l[1].abs_diff(tl[1]))
        + u16::from(l[2].abs_diff(tl[2]))
        + u16::from(l[3].abs_diff(tl[3]));
    if pl < pt { l } else { t }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn clamp_add_sub_full_u8(a: u8, b: u8, c: u8) -> u8 {
    // Exact `clamp(a + b - c, 0, 255)`: at most one of `b - c` and `c - b` is non-zero.
    a.saturating_add(b.saturating_sub(c))
        .saturating_sub(c.saturating_sub(b))
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn clamp_add_sub_half_u8(a: u8, b: u8) -> u8 {
    // RFC 9649 §3.5.1: `clamp(a + trunc((a - b) / 2), 0, 255)`.
    a.saturating_add(a.saturating_sub(b) >> 1)
        .saturating_sub(b.saturating_sub(a) >> 1)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn predict_pixel(mode: u8, l: [u8; 4], t: [u8; 4], tl: [u8; 4], tr: [u8; 4]) -> [u8; 4] {
    match mode {
        0 => [0, 0, 0, 255],
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => avg2_px(avg2_px(l, tr), t),
        6 => avg2_px(l, tl),
        7 => avg2_px(l, t),
        8 => avg2_px(tl, t),
        9 => avg2_px(t, tr),
        10 => avg2_px(avg2_px(l, tl), avg2_px(t, tr)),
        11 => select_px(l, t, tl),
        12 => [
            clamp_add_sub_full_u8(l[0], t[0], tl[0]),
            clamp_add_sub_full_u8(l[1], t[1], tl[1]),
            clamp_add_sub_full_u8(l[2], t[2], tl[2]),
            clamp_add_sub_full_u8(l[3], t[3], tl[3]),
        ],
        _ => {
            let avg = avg2_px(l, t);
            [
                clamp_add_sub_half_u8(avg[0], tl[0]),
                clamp_add_sub_half_u8(avg[1], tl[1]),
                clamp_add_sub_half_u8(avg[2], tl[2]),
                clamp_add_sub_half_u8(avg[3], tl[3]),
            ]
        }
    }
}

/// Apply one predictor mode across `x_start..x_end` (`x_start >= 1`, `x_end <= width - 1`).
#[inline]
fn apply_predictor_run(
    mode: u8,
    prev: &[[u8; 4]],
    cur: &mut [[u8; 4]],
    x_start: usize,
    x_end: usize,
    mut l: [u8; 4],
) -> [u8; 4] {
    let p_slice = &prev[x_start - 1..x_end + 1];
    let c_slice = &mut cur[x_start..x_end];
    macro_rules! run {
        ($m:expr) => {
            for (d, w) in c_slice.iter_mut().zip(p_slice.windows(3)) {
                let p = predict_pixel($m, l, w[1], w[0], w[2]);
                l = add_px(*d, p);
                *d = l;
            }
        };
    }
    match mode {
        0 => {
            for px in c_slice.iter_mut() {
                px[3] = px[3].wrapping_add(255);
            }
            l = c_slice[c_slice.len() - 1];
        }
        1 => {
            for d in c_slice.iter_mut() {
                l = add_px(*d, l);
                *d = l;
            }
        }
        2 => {
            for (d, &t) in c_slice.iter_mut().zip(&p_slice[1..p_slice.len() - 1]) {
                *d = add_px(*d, t);
            }
            l = c_slice[c_slice.len() - 1];
        }
        3 => {
            for (d, &tr) in c_slice.iter_mut().zip(&p_slice[2..]) {
                *d = add_px(*d, tr);
            }
            l = c_slice[c_slice.len() - 1];
        }
        4 => {
            for (d, &tl) in c_slice.iter_mut().zip(&p_slice[..p_slice.len() - 2]) {
                *d = add_px(*d, tl);
            }
            l = c_slice[c_slice.len() - 1];
        }
        5 => run!(5),
        6 => run!(6),
        7 => run!(7),
        8 => {
            let n = c_slice.len();
            for (d, (&tl, &t)) in c_slice
                .iter_mut()
                .zip(p_slice[..n].iter().zip(&p_slice[1..n + 1]))
            {
                *d = add_px(*d, avg2_px(tl, t));
            }
            l = c_slice[n - 1];
        }
        9 => {
            let n = c_slice.len();
            for (d, (&t, &tr)) in c_slice
                .iter_mut()
                .zip(p_slice[1..n + 1].iter().zip(&p_slice[2..n + 2]))
            {
                *d = add_px(*d, avg2_px(t, tr));
            }
            l = c_slice[n - 1];
        }
        10 => run!(10),
        11 => run!(11),
        12 => {
            let n = c_slice.len();
            for (d, (&tl, &t)) in c_slice
                .iter_mut()
                .zip(p_slice[..n].iter().zip(&p_slice[1..n + 1]))
            {
                let dv = *d;
                l = [
                    dv[0].wrapping_add(clamp_add_sub_full_u8(l[0], t[0], tl[0])),
                    dv[1].wrapping_add(clamp_add_sub_full_u8(l[1], t[1], tl[1])),
                    dv[2].wrapping_add(clamp_add_sub_full_u8(l[2], t[2], tl[2])),
                    dv[3].wrapping_add(clamp_add_sub_full_u8(l[3], t[3], tl[3])),
                ];
                *d = l;
            }
        }
        _ => {
            let n = c_slice.len();
            for (d, (&tl, &t)) in c_slice
                .iter_mut()
                .zip(p_slice[..n].iter().zip(&p_slice[1..n + 1]))
            {
                let dv = *d;
                let a0 = ((u16::from(l[0]) + u16::from(t[0])) >> 1) as u8;
                let a1 = ((u16::from(l[1]) + u16::from(t[1])) >> 1) as u8;
                let a2 = ((u16::from(l[2]) + u16::from(t[2])) >> 1) as u8;
                let a3 = ((u16::from(l[3]) + u16::from(t[3])) >> 1) as u8;
                l = [
                    dv[0].wrapping_add(clamp_add_sub_half_u8(a0, tl[0])),
                    dv[1].wrapping_add(clamp_add_sub_half_u8(a1, tl[1])),
                    dv[2].wrapping_add(clamp_add_sub_half_u8(a2, tl[2])),
                    dv[3].wrapping_add(clamp_add_sub_half_u8(a3, tl[3])),
                ];
                *d = l;
            }
        }
    }
    l
}

fn inverse_predictor_row(
    prev: &[[u8; 4]],
    cur: &mut [[u8; 4]],
    bits: u32,
    tw: usize,
    mode_row: &[u8],
    use_simd: bool,
) {
    let width = cur.len();
    // Leftmost pixel uses T.
    let first = add_px(cur[0], prev[0]);
    cur[0] = first;
    if width == 1 {
        return;
    }
    let block_w = 1usize << bits;
    let interior_end = width - 1;
    let mut l = first;
    let mut x = 1usize;
    while x < interior_end {
        let mut bx = x >> bits;
        let mode = mode_row[bx];
        while bx + 1 < tw && mode_row[bx + 1] == mode {
            bx += 1;
        }
        let x_end = ((bx + 1) * block_w).min(interior_end);
        #[cfg(feature = "simd")]
        if use_simd {
            l = libimg_simd::vp8l_predictor_run(
                mode,
                &prev[x - 1..x_end + 1],
                &mut cur[x..x_end],
                l,
            );
            x = x_end;
            continue;
        }
        #[cfg(not(feature = "simd"))]
        let _ = use_simd;
        l = apply_predictor_run(mode, prev, cur, x, x_end, l);
        x = x_end;
    }
    // RFC 9649 §3.5.1: rightmost pixel uses `cur[0]` as TR.
    let last_mode = mode_row[interior_end >> bits];
    let pred = predict_pixel(
        last_mode,
        l,
        prev[interior_end],
        prev[interior_end - 1],
        first,
    );
    cur[interior_end] = add_px(cur[interior_end], pred);
}

fn inverse_predictor(
    px: &mut [[u8; 4]],
    width: usize,
    height: usize,
    bits: u32,
    tw: usize,
    modes: &[u8],
    use_simd: bool,
) {
    // Top-left pixel uses 0xff000000 ARGB; rest of top row uses L.
    px[0][3] = px[0][3].wrapping_add(255);
    let mut left = px[0];
    for p in &mut px[1..width] {
        left = add_px(*p, left);
        *p = left;
    }

    for y in 1..height {
        let (before, rest) = px.split_at_mut(y * width);
        let prev = &before[(y - 1) * width..y * width];
        let cur = &mut rest[..width];
        let mode_row = &modes[(y >> bits) * tw..];
        inverse_predictor_row(prev, cur, bits, tw, mode_row, use_simd);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn color_transform_delta(t: i16, c: u8) -> u8 {
    ((t * i16::from(c as i8)) >> 5) as u8
}

#[inline]
fn inverse_color_row(row: &mut [[u8; 4]], block_w: usize, t_row: &[[u8; 4]], use_simd: bool) {
    for (bx, chunk) in row.chunks_mut(block_w).enumerate() {
        let cte = t_row[bx];
        // RFC 9649 §3.5.2: R = red_to_blue, G = green_to_blue, B = green_to_red.
        let r2b = cte[0] as i8;
        let g2b = cte[1] as i8;
        let g2r = cte[2] as i8;
        if r2b == 0 && g2b == 0 && g2r == 0 {
            continue;
        }
        #[cfg(feature = "simd")]
        if use_simd {
            libimg_simd::vp8l_inverse_color_run(chunk, r2b, g2b, g2r);
            continue;
        }
        #[cfg(not(feature = "simd"))]
        let _ = use_simd;
        let r2b = i16::from(r2b);
        let g2b = i16::from(g2b);
        let g2r = i16::from(g2r);
        for p in chunk {
            let g = p[1];
            let nr = p[0].wrapping_add(color_transform_delta(g2r, g));
            let nb = p[2]
                .wrapping_add(color_transform_delta(g2b, g))
                .wrapping_add(color_transform_delta(r2b, nr));
            p[0] = nr;
            p[2] = nb;
        }
    }
}

fn inverse_color(
    px: &mut [[u8; 4]],
    width: usize,
    height: usize,
    bits: u32,
    tw: usize,
    data: &[[u8; 4]],
    use_simd: bool,
) {
    let block_w = 1usize << bits;
    for y in 0..height {
        let row = &mut px[y * width..(y + 1) * width];
        let t_row = &data[(y >> bits) * tw..];
        inverse_color_row(row, block_w, t_row, use_simd);
    }
}

#[inline]
fn inverse_subtract_green(px: &mut [[u8; 4]], use_simd: bool) {
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::vp8l_subtract_green(px);
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = use_simd;
    let (pairs, tail) = px.as_chunks_mut::<2>();
    for pair in pairs {
        let flat = pair.as_flattened_mut();
        let mut raw = [0u8; 8];
        raw.copy_from_slice(flat);
        let v = u64::from_le_bytes(raw);
        let g = v & 0x0000_ff00_0000_ff00;
        let rb_add = (g >> 8) | (g << 8);
        let rb = (v & 0x00ff_00ff_00ff_00ff).wrapping_add(rb_add) & 0x00ff_00ff_00ff_00ff;
        let out = rb | (v & 0xff00_ff00_ff00_ff00);
        flat.copy_from_slice(&out.to_le_bytes());
    }
    for p in tail {
        let g = p[1];
        p[0] = p[0].wrapping_add(g);
        p[2] = p[2].wrapping_add(g);
    }
}

fn inverse_color_indexing(
    px: &mut [[u8; 4]],
    packed_w: usize,
    orig_w: usize,
    height: usize,
    width_bits: u32,
    palette: &[[u8; 4]; 256],
) {
    if width_bits == 0 {
        for p in &mut px[..orig_w * height] {
            *p = palette[usize::from(p[1])];
        }
        return;
    }
    let px_per_byte = 1usize << width_bits;
    let bits_per_px = 8u32 >> width_bits;
    let mask = ((1u32 << bits_per_px) - 1) as u8;
    // Unpack bottom-to-top, right-to-left: `y * orig_w + bx * px_per_byte >= y * packed_w + bx`,
    // and `packed` is read before writing, so in-place expansion never clobbers unread pixels.
    for y in (0..height).rev() {
        let src_row = y * packed_w;
        let dst_row = y * orig_w;
        for bx in (0..packed_w).rev() {
            let mut packed = px[src_row + bx][1];
            let x0 = bx * px_per_byte;
            let count = (orig_w - x0).min(px_per_byte);
            let dst = &mut px[dst_row + x0..dst_row + x0 + count];
            for d in dst {
                *d = palette[usize::from(packed & mask)];
                packed >>= bits_per_px;
            }
        }
    }
}

/// Parse the 5-byte VP8L bitstream header (RFC 9649 §3.4).
pub(super) fn parse_vp8l_header(payload: &[u8], offset: u64) -> ImgResult<(u32, u32, bool)> {
    if payload.len() < 5 {
        return Err(ImgError::malformed_bounds(
            "WebP VP8L chunk smaller than 5-byte header",
            Some(offset),
            5,
            payload.len() as u64,
        ));
    }
    if payload[0] != VP8L_SIGNATURE {
        return Err(ImgError::malformed(
            "invalid WebP VP8L signature",
            Some(offset),
        ));
    }
    let hdr = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
    let version = hdr >> 29;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported WebP VP8L version {version}"),
            Some(offset),
        ));
    }
    let width = (hdr & 0x3FFF) + 1;
    let height = ((hdr >> 14) & 0x3FFF) + 1;
    let has_alpha = ((hdr >> 28) & 1) != 0;
    Ok((width, height, has_alpha))
}

/// Decode a headerless VP8L `image-stream` (RFC 9649 §3.8.1) into `out_rgba`
/// (`width * height * 4` bytes, RGBA8 order). Used for both `VP8L` (after the
/// 5-byte header) and lossless `ALPH` (after the 1-byte header).
pub(super) fn decode_vp8l_stream(
    stream: &[u8],
    offset: u64,
    dims: (u32, u32),
    out_rgba: &mut [u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let mark = live.mark();
    let res = decode_vp8l_stream_inner(stream, offset, dims, out_rgba, live);
    live.restore(mark);
    res
}

fn decode_vp8l_stream_inner(
    stream: &[u8],
    offset: u64,
    (width_u32, height_u32): (u32, u32),
    out_rgba: &mut [u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let width = width_u32 as usize;
    let height = height_u32 as usize;
    let total = width
        .checked_mul(height)
        .ok_or_else(|| ImgError::overflow("vp8l_pixels", Some(u64::from(width_u32)), None))?;
    let (px, rem) = out_rgba.as_chunks_mut::<4>();
    if !rem.is_empty() || px.len() != total {
        return Err(ImgError::malformed_bounds(
            "WebP VP8L output buffer length mismatch",
            Some(offset),
            (total as u64).saturating_mul(4),
            out_rgba.len() as u64,
        ));
    }

    let mut br = BitReader::new(stream);
    let mut transforms: [Option<Transform>; 4] = [None, None, None, None];
    let mut num_transforms = 0usize;
    let mut seen_mask = 0u8;
    let mut cur_w = width;

    while br.read_bits_img(1, offset)? == 1 {
        let kind = br.read_bits_img(2, offset)?;
        let bit = 1u8 << kind;
        if (seen_mask & bit) != 0 {
            return Err(ImgError::malformed(
                format!("duplicate WebP VP8L transform type {kind}"),
                Some(offset),
            ));
        }
        seen_mask |= bit;
        let tf = match kind {
            TRANSFORM_PREDICTOR => {
                let bits = br.read_bits_img(3, offset)? + 2;
                let block = 1usize << bits;
                let tw = cur_w.div_ceil(block);
                let th = height.div_ceil(block);
                let len = tw.checked_mul(th).ok_or_else(|| {
                    ImgError::overflow("vp8l_pred_len", Some(tw as u64), Some(th as u64))
                })?;
                let mut sub = live.alloc_filled(len, [0u8; 4])?;
                decode_image_data(&mut br, (tw, th), false, &mut sub, live, offset)?;
                let mut modes = live.alloc_filled(len, 0u8)?;
                for (dst, p) in modes.iter_mut().zip(sub.iter()) {
                    let m = p[1];
                    if m >= 14 {
                        return Err(ImgError::malformed(
                            format!("invalid WebP VP8L predictor mode {m}"),
                            Some(offset),
                        ));
                    }
                    *dst = m;
                }
                drop(sub);
                live.release((len as u64) * 4);
                Transform::Predictor { bits, tw, modes }
            }
            TRANSFORM_COLOR => {
                let bits = br.read_bits_img(3, offset)? + 2;
                let block = 1usize << bits;
                let tw = cur_w.div_ceil(block);
                let th = height.div_ceil(block);
                let len = tw.checked_mul(th).ok_or_else(|| {
                    ImgError::overflow("vp8l_color_len", Some(tw as u64), Some(th as u64))
                })?;
                let mut data = live.alloc_filled(len, [0u8; 4])?;
                decode_image_data(&mut br, (tw, th), false, &mut data, live, offset)?;
                Transform::Color { bits, tw, data }
            }
            TRANSFORM_SUBTRACT_GREEN => Transform::SubtractGreen,
            _ => {
                // TRANSFORM_COLOR_INDEXING
                let table_size = br.read_bits_img(8, offset)? as usize + 1;
                live.reserve(1024)?;
                let mut palette = Box::new([[0u8; 4]; 256]);
                decode_image_data(
                    &mut br,
                    (table_size, 1),
                    false,
                    &mut palette[..table_size],
                    live,
                    offset,
                )?;
                for i in 1..table_size {
                    palette[i] = add_px(palette[i], palette[i - 1]);
                }
                let width_bits = if table_size <= 2 {
                    3
                } else if table_size <= 4 {
                    2
                } else if table_size <= 16 {
                    1
                } else {
                    0
                };
                let orig_w = cur_w;
                cur_w = cur_w.div_ceil(1usize << width_bits);
                Transform::ColorIndexing {
                    orig_w,
                    width_bits,
                    palette,
                }
            }
        };
        transforms[num_transforms] = Some(tf);
        num_transforms += 1;
    }

    let coded_len = cur_w * height;
    decode_image_data(
        &mut br,
        (cur_w, height),
        true,
        &mut px[..coded_len],
        live,
        offset,
    )?;

    #[cfg(feature = "simd")]
    let use_simd = live.simd && libimg_simd::has_hw_webp();
    #[cfg(not(feature = "simd"))]
    let use_simd = {
        let _ = live.simd;
        false
    };

    // Row-pipeline the common `[SubtractGreen, Predictor, Color]` stack
    // (inverse: Color -> Predictor -> SubtractGreen) so rows stay hot in L1.
    if let [
        Some(Transform::SubtractGreen),
        Some(Transform::Predictor {
            bits: p_bits,
            tw: p_tw,
            modes,
        }),
        Some(Transform::Color {
            bits: c_bits,
            tw: c_tw,
            data,
        }),
    ] = &transforms[..num_transforms]
    {
        let c_bw = 1usize << *c_bits;
        let active = &mut px[..cur_w * height];
        inverse_color_row(&mut active[..cur_w], c_bw, data, use_simd);
        active[0][3] = active[0][3].wrapping_add(255);
        let mut left = active[0];
        for p in &mut active[1..cur_w] {
            left = add_px(*p, left);
            *p = left;
        }
        for y in 1..height {
            let (before, rest) = active.split_at_mut(y * cur_w);
            let prev = &mut before[(y - 1) * cur_w..y * cur_w];
            let cur = &mut rest[..cur_w];
            inverse_color_row(cur, c_bw, &data[(y >> *c_bits) * *c_tw..], use_simd);
            inverse_predictor_row(
                prev,
                cur,
                *p_bits,
                *p_tw,
                &modes[(y >> *p_bits) * *p_tw..],
                use_simd,
            );
            inverse_subtract_green(prev, use_simd);
        }
        inverse_subtract_green(&mut active[(height - 1) * cur_w..], use_simd);
        return Ok(());
    }

    for slot in transforms[..num_transforms].iter().rev() {
        let Some(tf) = slot else {
            continue;
        };
        match tf {
            Transform::Predictor { bits, tw, modes } => {
                inverse_predictor(
                    &mut px[..cur_w * height],
                    cur_w,
                    height,
                    *bits,
                    *tw,
                    modes,
                    use_simd,
                );
            }
            Transform::Color { bits, tw, data } => {
                inverse_color(
                    &mut px[..cur_w * height],
                    cur_w,
                    height,
                    *bits,
                    *tw,
                    data,
                    use_simd,
                );
            }
            Transform::SubtractGreen => {
                inverse_subtract_green(&mut px[..cur_w * height], use_simd);
            }
            Transform::ColorIndexing {
                orig_w,
                width_bits,
                palette,
            } => {
                inverse_color_indexing(px, cur_w, *orig_w, height, *width_bits, palette);
                cur_w = *orig_w;
            }
        }
    }

    Ok(())
}
