//! Clean-room ITU-T T.81 JPEG entropy bit reader, canonical Huffman tables
//! (Annex C & F), and sequential/progressive block decoders (Annex F & G).

use libimg_core::{ImgError, ImgResult};

use super::ZIGZAG;
use crate::preflight::skip_jpeg_entropy_to_marker;

const FAST_BITS: u32 = 11;
const FAST_SIZE: usize = 1 << FAST_BITS;

/// Transposed zigzag index `((zi & 7) << 3) | (zi >> 3)` for direct flat writes
/// into `block_t[col][row]`.
pub(super) const ZIGZAG_T: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let zi = ZIGZAG[i];
        t[i] = (((zi & 7) << 3) | ((zi >> 3) & 7)) as u8;
        i += 1;
    }
    t
};

/// Canonical ITU-T T.81 Huffman decoding table (code lengths `1..=16`).
pub(super) struct HuffmanTable {
    /// `0` when the prefix is longer than `FAST_BITS` (or unassigned);
    /// otherwise `(code_len << 8) | symbol`.
    fast: [u16; FAST_SIZE],
    /// Largest valid canonical code of each length `1..=16`, or `-1` if none.
    maxcode: [i32; 17],
    /// `first_symbol_index - first_code` for each length `1..=16`.
    valoffset: [i32; 17],
    values: [u8; 256],
}

impl HuffmanTable {
    /// Build a canonical Huffman table from the 16 `BITS` counts and `HUFFVAL`
    /// slice of a `DHT` segment, rejecting oversubscribed or mismatched tables.
    pub(super) fn from_bits_vals(bits: &[u8; 16], vals: &[u8], offset: u64) -> ImgResult<Self> {
        let total: usize = bits.iter().map(|&c| usize::from(c)).sum();
        if total > 256 || vals.len() != total {
            return Err(ImgError::malformed(
                "invalid JPEG DHT symbol count",
                Some(offset),
            ));
        }

        let mut fast = [0u16; FAST_SIZE];
        let mut maxcode = [-1i32; 17];
        let mut valoffset = [0i32; 17];
        let mut values = [0u8; 256];
        values[..total].copy_from_slice(vals);

        let mut code = 0u32;
        let mut idx = 0usize;
        for (i, &count_u8) in bits.iter().enumerate() {
            let len = (i + 1) as u32;
            let count = u32::from(count_u8);
            if code + count > (1u32 << len) {
                return Err(ImgError::malformed(
                    "oversubscribed JPEG DHT Huffman table",
                    Some(offset),
                ));
            }
            if count > 0 {
                maxcode[i + 1] = (code + count - 1) as i32;
                valoffset[i + 1] = (idx as i32) - (code as i32);
                if len <= FAST_BITS {
                    let pad = FAST_BITS - len;
                    let span = 1usize << pad;
                    let len_tag = (len as u16) << 8;
                    for j in 0..count {
                        let sym = vals[idx + j as usize];
                        let entry = len_tag | u16::from(sym);
                        let start = ((code + j) << pad) as usize;
                        fast[start..start + span].fill(entry);
                    }
                }
                code += count;
                idx += count as usize;
            }
            code <<= 1;
        }

        Ok(Self {
            fast,
            maxcode,
            valoffset,
            values,
        })
    }
}

/// DC Huffman table augmented with a combined `FAST_BITS` lookup table that
/// decodes `(total_bits, sign_extended_diff)` in one step whenever
/// `code_len + s <= FAST_BITS` and `0 <= s <= 10`.
pub(super) struct DcHuffmanTable {
    base: HuffmanTable,
    /// `0` = fall back to `base`; otherwise `(diff << 4) | total_bits`
    /// (`diff in -1023..=1023`, `total_bits in 1..=FAST_BITS`).
    fast_dc: [i16; FAST_SIZE],
}

impl DcHuffmanTable {
    pub(super) fn from_bits_vals(bits: &[u8; 16], vals: &[u8], offset: u64) -> ImgResult<Self> {
        let base = HuffmanTable::from_bits_vals(bits, vals, offset)?;
        let mut fast_dc = [0i16; FAST_SIZE];
        for (i, &entry) in base.fast.iter().enumerate() {
            if entry == 0 {
                continue;
            }
            let code_len = u32::from(entry >> 8);
            let s = u32::from(entry & 0xFF);
            let total = code_len + s;
            if s == 0 {
                fast_dc[i] = code_len as i16;
            } else if s <= 10 && total <= FAST_BITS {
                let raw = ((i as u32) >> (FAST_BITS - total)) & ((1u32 << s) - 1);
                let diff = extend(raw, s) as i16;
                fast_dc[i] = (diff << 4) | (total as i16);
            }
        }
        Ok(Self { base, fast_dc })
    }
}

/// AC Huffman table augmented with a combined `FAST_BITS` lookup table that
/// decodes `(run, total_bits, sign_extended_value)` in a single step whenever
/// `code_len + size <= FAST_BITS` and `1 <= size <= 10`, plus EOB and ZRL.
pub(super) struct AcHuffmanTable {
    pub(super) base: HuffmanTable,
    /// Encoding (bits `4..6` are always zero so `buf.wrapping_shl(fac as u32)`
    /// shifts directly by `total_bits` with no mask on the critical path):
    /// - `(fac as u32) >= 0x1_0000`: `(val << 16) | (run << 8) | total_bits`
    ///   (`val != 0`, `1 <= size <= 10`, `total_bits <= FAST_BITS`).
    /// - `1..=FAST_BITS`: `EOB` (`0x00`) with `code_len = fac`.
    /// - `0x0F01..=0x0F0B`: `ZRL` (`0xF0`) with `code_len = fac & 0x0F`.
    /// - `0`: fall back to `base` (`EOBn`, `size >= 11`, or longer prefix).
    fast_ac: [i32; FAST_SIZE],
}

impl AcHuffmanTable {
    pub(super) fn from_bits_vals(bits: &[u8; 16], vals: &[u8], offset: u64) -> ImgResult<Self> {
        let base = HuffmanTable::from_bits_vals(bits, vals, offset)?;
        let mut fast_ac = [0i32; FAST_SIZE];
        for (i, &entry) in base.fast.iter().enumerate() {
            if entry == 0 {
                continue;
            }
            let code_len = u32::from(entry >> 8);
            let sym = (entry & 0xFF) as u8;
            let run = sym >> 4;
            let size = u32::from(sym & 0x0F);
            let total = code_len + size;
            if (1..=10).contains(&size) && total <= FAST_BITS {
                let raw = ((i as u32) >> (FAST_BITS - total)) & ((1u32 << size) - 1);
                let val = extend(raw, size);
                fast_ac[i] = (val << 16) | (i32::from(run) << 8) | (total as i32);
            } else if sym == 0x00 {
                fast_ac[i] = code_len as i32;
            } else if sym == 0xF0 {
                fast_ac[i] = 0x0F00 | (code_len as i32);
            }
        }
        Ok(Self { base, fast_ac })
    }
}

/// ITU-T T.81 Figure F.12 `EXTEND(V, T)` for `1 <= s <= 15`.
#[inline]
fn extend(v: u32, s: u32) -> i32 {
    let vi = v as i32;
    let vt = 1i32 << (s - 1);
    let offset = ((-1i32) << s) + 1;
    let mask = (vi - vt) >> 31;
    vi + (mask & offset)
}

/// Returns `true` if any byte in `word` equals `0xFF`.
#[inline]
fn has_ff_byte(word: u64) -> bool {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    ((!word).wrapping_sub(LO) & word & HI) != 0
}

/// Compact, register-sized error returned from hot entropy-decoding loops so
/// `ImgError` construction and heap allocation stay completely off the hot path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EntropyError {
    Truncated,
    TruncatedFf,
    TruncatedMarker,
    InvalidFfFillBeforeZero,
    InvalidHuffmanCode,
    InvalidDcCategory,
    DcOutOfRange,
    AcRunOverflow,
    AcZrlOverflow,
    InvalidSeqAcSymbol,
    ProgAcOutOfRange,
    InvalidProgAcRefineSymbol,
    TrailingBytesBeforeRestart,
    MissingRestart,
    TruncatedRestart,
    WrongRestart { expected: u8, got: u8 },
}

impl EntropyError {
    #[cold]
    #[inline(never)]
    pub(super) fn into_img_error(self, pos: usize) -> ImgError {
        let off = Some(pos as u64);
        match self {
            Self::Truncated => ImgError::malformed("truncated JPEG entropy-coded scan", off),
            Self::TruncatedFf => {
                ImgError::malformed("truncated JPEG 0xFF byte in entropy scan", off)
            }
            Self::TruncatedMarker => {
                ImgError::malformed("truncated JPEG marker in entropy scan", off)
            }
            Self::InvalidFfFillBeforeZero => ImgError::malformed(
                "invalid JPEG 0xFF fill run before stuffed 0x00 in entropy scan",
                off,
            ),
            Self::InvalidHuffmanCode => {
                ImgError::malformed("invalid JPEG Huffman code in entropy scan", off)
            }
            Self::InvalidDcCategory => ImgError::malformed("invalid JPEG DC Huffman category", off),
            Self::DcOutOfRange => ImgError::malformed("JPEG DC coefficient out of range", off),
            Self::AcRunOverflow => {
                ImgError::malformed("JPEG AC run-length exceeds 8x8 block or spectral band", off)
            }
            Self::AcZrlOverflow => {
                ImgError::malformed("JPEG AC ZRL exceeds 8x8 block or spectral band", off)
            }
            Self::InvalidSeqAcSymbol => {
                ImgError::malformed("invalid JPEG sequential AC Huffman symbol", off)
            }
            Self::ProgAcOutOfRange => {
                ImgError::malformed("JPEG progressive AC coefficient out of range", off)
            }
            Self::InvalidProgAcRefineSymbol => {
                ImgError::malformed("invalid JPEG progressive AC refinement symbol", off)
            }
            Self::TrailingBytesBeforeRestart => ImgError::malformed(
                "unexpected trailing entropy bytes before JPEG restart marker",
                off,
            ),
            Self::MissingRestart => ImgError::malformed("missing JPEG restart marker", off),
            Self::TruncatedRestart => ImgError::malformed("truncated JPEG restart marker", off),
            Self::WrongRestart { expected, got } => ImgError::malformed(
                format!("expected JPEG restart marker 0x{expected:02X}, got 0x{got:02X}"),
                Some(pos.saturating_sub(1) as u64),
            ),
        }
    }
}

/// Summary of a decoded sequential 8x8 block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockStatus {
    /// All 63 AC coefficients are zero; only `block_t[0][0]` is initialized.
    DcOnly,
    /// At least one AC coefficient is non-zero and every entry lies in `[-1024, 1023]`.
    /// Carries the bitwise OR of all written transposed indices `(col << 3) | row`.
    AcBounded(u8),
    /// At least one AC coefficient is non-zero and some entry lies outside `[-1024, 1023]`.
    AcLarge,
}

/// 64-bit MSB-first (left-aligned) entropy bit reader over a JPEG slice.
///
/// Invariant: `bits_left <= 63`, and the next unread bit sits at bit 63 of `buf`.
/// Bits below `64 - bits_left` are either zero or the exact leading bits of
/// already-verified non-`0xFF` byte `data[pos]` (so subsequent fast `|=` refills
/// are idempotent; `refill_slow` clears them before byte-wise reading). When
/// `marker` is `Some(m)`, `pos` points to the final `0xFF` immediately preceding
/// marker byte `m` (`data[pos + 1] == m`).
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits_left: u32,
    marker: Option<u8>,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub(super) fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits_left: 0,
            marker: None,
        }
    }

    #[inline]
    pub(super) fn pos(&self) -> usize {
        self.pos
    }

    #[inline(always)]
    fn ensure_bits(&mut self, needed: u32) -> Result<(), EntropyError> {
        if self.bits_left < needed {
            self.refill()?;
        }
        Ok(())
    }

    #[inline(always)]
    fn refill(&mut self) -> Result<(), EntropyError> {
        if self.bits_left < 56
            && self.marker.is_none()
            && let Some(chunk) = self.data.get(self.pos..).and_then(|s| s.first_chunk::<8>())
        {
            let word = u64::from_be_bytes(*chunk);
            if !has_ff_byte(word) {
                self.buf |= word >> self.bits_left;
                self.pos += ((63 - self.bits_left) >> 3) as usize;
                self.bits_left |= 56;
                return Ok(());
            }
        }
        self.refill_slow()
    }

    #[cold]
    #[inline(never)]
    fn refill_slow(&mut self) -> Result<(), EntropyError> {
        if self.bits_left == 0 {
            self.buf = 0;
        } else {
            self.buf &= !0u64 << (64 - self.bits_left);
        }
        while self.bits_left < 56 && self.marker.is_none() {
            let Some(&b) = self.data.get(self.pos) else {
                break;
            };
            if b != 0xFF {
                self.pos += 1;
                self.buf |= u64::from(b) << (56 - self.bits_left);
                self.bits_left += 8;
                continue;
            }
            let Some(&next) = self.data.get(self.pos + 1) else {
                return Err(EntropyError::TruncatedFf);
            };
            if next == 0x00 {
                self.pos += 2;
                self.buf |= 0xFFu64 << (56 - self.bits_left);
                self.bits_left += 8;
                continue;
            }
            let mut mpos = self.pos + 1;
            while self.data.get(mpos) == Some(&0xFF) {
                mpos += 1;
            }
            let Some(&m) = self.data.get(mpos) else {
                return Err(EntropyError::TruncatedMarker);
            };
            if m == 0x00 {
                return Err(EntropyError::InvalidFfFillBeforeZero);
            }
            self.pos = mpos - 1;
            self.marker = Some(m);
            break;
        }
        Ok(())
    }

    /// Read `n` bits (`0 <= n <= 16`).
    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, EntropyError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        if self.bits_left < n {
            return Err(EntropyError::Truncated);
        }
        let v = (self.buf >> (64 - n)) as u32;
        self.buf <<= n;
        self.bits_left -= n;
        Ok(v)
    }

    /// Read a single bit (`0` or `1`).
    #[inline]
    fn read_bit(&mut self) -> Result<u32, EntropyError> {
        self.ensure_bits(1)?;
        if self.bits_left == 0 {
            return Err(EntropyError::Truncated);
        }
        let bit = (self.buf >> 63) as u32;
        self.buf <<= 1;
        self.bits_left -= 1;
        Ok(bit)
    }

    /// Read `s` bits (`1 <= s <= 15`) and apply ITU-T T.81 `EXTEND`, assuming
    /// `ensure_bits(32)` was called before the preceding `<= 16`-bit Huffman code
    /// (so `bits_left < s` can only happen at a marker or EOF).
    #[inline(always)]
    fn receive_extend_prefilled(&mut self, s: u32) -> Result<i32, EntropyError> {
        if self.bits_left < s {
            return Err(EntropyError::Truncated);
        }
        let v = (self.buf >> (64 - s)) as u32;
        self.buf <<= s;
        self.bits_left -= s;
        Ok(extend(v, s))
    }

    /// Decode one Huffman symbol assuming `ensure_bits(32)` has already been called
    /// (so `bits_left < 32` only occurs at a marker or EOF).
    #[inline(always)]
    fn decode_huff_prefilled(&mut self, table: &HuffmanTable) -> Result<u8, EntropyError> {
        let idx = (self.buf >> (64 - FAST_BITS)) as usize;
        let entry = table.fast[idx];
        if entry != 0 {
            let len = u32::from(entry >> 8);
            if self.bits_left < len {
                return Err(EntropyError::Truncated);
            }
            self.buf <<= len;
            self.bits_left -= len;
            return Ok((entry & 0xFF) as u8);
        }
        self.decode_huff_slow(table)
    }

    #[cold]
    #[inline(never)]
    fn decode_huff_slow(&mut self, table: &HuffmanTable) -> Result<u8, EntropyError> {
        for len in (FAST_BITS + 1)..=16 {
            if self.bits_left < len {
                return Err(EntropyError::Truncated);
            }
            let code = (self.buf >> (64 - len)) as i32;
            let li = len as usize;
            if code <= table.maxcode[li] {
                self.buf <<= len;
                self.bits_left -= len;
                let sym_idx = (code + table.valoffset[li]) as usize;
                return Ok(table.values[sym_idx]);
            }
        }
        Err(EntropyError::InvalidHuffmanCode)
    }

    /// Align past `0..=7` trailing pad bits and consume the expected restart
    /// marker `RSTn` (`0xD0 + expected_rst`, `expected_rst in 0..=7`).
    #[cold]
    #[inline(never)]
    pub(super) fn consume_restart(&mut self, expected_rst: u8) -> Result<(), EntropyError> {
        if self.bits_left >= 8 {
            return Err(EntropyError::TrailingBytesBeforeRestart);
        }
        self.buf = 0;
        self.bits_left = 0;

        let marker = if let Some(m) = self.marker.take() {
            self.pos += 2;
            m
        } else {
            if self.data.get(self.pos) != Some(&0xFF) {
                return Err(EntropyError::MissingRestart);
            }
            while self.data.get(self.pos) == Some(&0xFF) {
                self.pos += 1;
            }
            let Some(&m) = self.data.get(self.pos) else {
                return Err(EntropyError::TruncatedRestart);
            };
            self.pos += 1;
            m
        };

        let expected = 0xD0 + (expected_rst & 7);
        if marker != expected {
            return Err(EntropyError::WrongRestart {
                expected,
                got: marker,
            });
        }
        Ok(())
    }

    /// Finish an entropy-coded scan and return the byte offset of the `0xFF`
    /// prefix of the next non-stuffed, non-RST marker (skipping `0..=7` pad
    /// bits and any optional trailing `RST` marker).
    pub(super) fn finish_scan(self) -> ImgResult<usize> {
        if let Some(m) = self.marker
            && !(0xD0..=0xD7).contains(&m)
        {
            return Ok(self.pos);
        }
        let rem = self.data.get(self.pos..).unwrap_or(&[]);
        match skip_jpeg_entropy_to_marker(rem) {
            Some((rel, true)) => Ok(self.pos + rel),
            _ => Err(ImgError::malformed(
                "truncated JPEG entropy scan missing terminating marker",
                Some(self.data.len() as u64),
            )),
        }
    }
}

/// Decode and dequantize one sequential (`SOF0`/`SOF1`) 8x8 block into
/// transposed `block_t[col][row]`.
///
/// Caller invariant: every AC entry of `block_t` (all slots except `[0][0]`) is
/// zero on entry; `qt_zz[k]` packs `u32::from(q) | (u32::from(ZIGZAG_T[k]) << 16)`.
#[inline]
pub(super) fn decode_block_seq(
    br: &mut BitReader<'_>,
    dc_table: &DcHuffmanTable,
    ac_table: &AcHuffmanTable,
    qt_zz: &[u32; 64],
    dc_pred: &mut i32,
    block_t: &mut [[i32; 8]; 8],
) -> Result<BlockStatus, EntropyError> {
    // DC (<= 16 + 15 = 31 bits) plus first AC peek (FAST_BITS = 11) fits in 42 <= 56 bits.
    br.ensure_bits(31 + FAST_BITS)?;
    let mut buf = br.buf;
    let mut bits = br.bits_left;
    let fdc = dc_table.fast_dc[(buf >> (64 - FAST_BITS)) as usize];
    let diff = if fdc != 0 {
        let len = (fdc & 0x0F) as u32;
        if bits < len {
            return Err(EntropyError::Truncated);
        }
        buf <<= len;
        bits -= len;
        i32::from(fdc >> 4)
    } else {
        let s = u32::from(br.decode_huff_prefilled(&dc_table.base)?);
        if s > 15 {
            return Err(EntropyError::InvalidDcCategory);
        }
        let d = if s == 0 {
            0
        } else {
            br.receive_extend_prefilled(s)?
        };
        buf = br.buf;
        bits = br.bits_left;
        d
    };
    let dc_val = *dc_pred + diff;
    let dc_i16 = i16::try_from(dc_val).map_err(|_| EntropyError::DcOutOfRange)?;
    *dc_pred = dc_val;
    let dc_deq = i32::from(dc_i16) * ((qt_zz[0] & 0xFFFF) as i32);

    let fast_ac = &ac_table.fast_ac;
    // Fast exit for DC-only blocks (and reuse `fac` on the first AC iteration).
    let mut fac = fast_ac[(buf >> (64 - FAST_BITS)) as usize];
    if (fac as u32).wrapping_sub(1) < FAST_BITS {
        let len = fac as u32;
        if bits < len {
            return Err(EntropyError::Truncated);
        }
        br.buf = buf.wrapping_shl(len);
        br.bits_left = bits - len;
        block_t[0][0] = dc_deq;
        return Ok(BlockStatus::DcOnly);
    }

    let flat = block_t.as_flattened_mut();
    flat[0] = dc_deq;
    // `deq in [-1024, 1023]` iff `(deq.wrapping_add(1024) as u32) < 2048`.
    let mut or_range = dc_deq.wrapping_add(1024) as u32;
    let mut k = 1usize;
    let mut idx_or = 0u8;

    let data = br.data;
    let mut pos = br.pos;

    'ac: while k < 64 {
        // Refill to 56..=63 bits once when below `4 * FAST_BITS`, then decode up
        // to four 11-bit `fast_ac` hits without per-symbol refill or bit-count checks.
        // Because `bits >= FAST_BITS` holds whenever we enter from the normal path,
        // `fac` stays valid across the refill (we only reload if `bits < FAST_BITS`).
        if bits < 4 * FAST_BITS {
            let need_reload = bits < FAST_BITS;
            if br.marker.is_none()
                && let Some(chunk) = data.get(pos..).and_then(|s| s.first_chunk::<8>())
                && !has_ff_byte(u64::from_be_bytes(*chunk))
            {
                let word = u64::from_be_bytes(*chunk);
                buf |= word >> bits;
                pos += ((63 - bits) >> 3) as usize;
                bits |= 56;
            } else {
                br.buf = buf;
                br.bits_left = bits;
                br.pos = pos;
                br.refill_slow()?;
                buf = br.buf;
                bits = br.bits_left;
                pos = br.pos;
            }
            if need_reload {
                fac = fast_ac[(buf >> (64 - FAST_BITS)) as usize];
            }
        }

        if bits >= 4 * FAST_BITS {
            let mut hit_slow = false;
            for _ in 0..4 {
                let fac_u = fac as u32;
                if fac_u >= 0x1_0000 {
                    buf = buf.wrapping_shl(fac_u);
                    bits -= fac_u & 0x0F;
                    let run = ((fac_u >> 8) & 0x0F) as usize;
                    let val = fac >> 16;
                    fac = fast_ac[(buf >> (64 - FAST_BITS)) as usize];
                    k += run;
                    if k < 63 {
                        let qz = qt_zz[k];
                        let deq = val * ((qz & 0xFFFF) as i32);
                        let zt = ((qz >> 16) as u8) & 63;
                        flat[zt as usize] = deq;
                        or_range |= deq.wrapping_add(1024) as u32;
                        idx_or |= zt;
                        k += 1;
                    } else if k == 63 {
                        let qz = qt_zz[63];
                        let deq = val * ((qz & 0xFFFF) as i32);
                        flat[63] = deq;
                        or_range |= deq.wrapping_add(1024) as u32;
                        idx_or |= 63;
                        break 'ac;
                    } else {
                        br.pos = pos;
                        return Err(EntropyError::AcRunOverflow);
                    }
                } else if fac_u != 0 {
                    buf = buf.wrapping_shl(fac_u);
                    bits -= fac_u & 0x0F;
                    if fac_u < 16 {
                        break 'ac;
                    }
                    k += 16;
                    if k >= 64 {
                        if k == 64 {
                            break 'ac;
                        }
                        br.pos = pos;
                        return Err(EntropyError::AcZrlOverflow);
                    }
                    fac = fast_ac[(buf >> (64 - FAST_BITS)) as usize];
                } else {
                    hit_slow = true;
                    break;
                }
            }
            if !hit_slow {
                continue 'ac;
            }
        } else {
            let fac_u = fac as u32;
            if fac_u >= 0x1_0000 {
                let total = fac_u & 0x0F;
                if bits < total {
                    br.pos = pos;
                    return Err(EntropyError::Truncated);
                }
                let run = ((fac_u >> 8) & 0x0F) as usize;
                let val = fac >> 16;
                k += run;
                if k >= 64 {
                    br.pos = pos;
                    return Err(EntropyError::AcRunOverflow);
                }
                buf = buf.wrapping_shl(fac_u);
                bits -= total;
                let qz = qt_zz[k];
                let deq = val * ((qz & 0xFFFF) as i32);
                let zt = ((qz >> 16) as u8) & 63;
                flat[zt as usize] = deq;
                or_range |= deq.wrapping_add(1024) as u32;
                idx_or |= zt;
                k += 1;
                fac = fast_ac[(buf >> (64 - FAST_BITS)) as usize];
                continue 'ac;
            }
        }

        br.buf = buf;
        br.bits_left = bits;
        br.pos = pos;
        br.ensure_bits(32)?;
        let rs = br.decode_huff_prefilled(&ac_table.base)?;
        let size = u32::from(rs & 0x0F);
        let run = usize::from(rs >> 4);
        if size != 0 {
            k += run;
            if k >= 64 {
                return Err(EntropyError::AcRunOverflow);
            }
            let val = br.receive_extend_prefilled(size)?;
            let qz = qt_zz[k];
            let deq = val * ((qz & 0xFFFF) as i32);
            let zt = ((qz >> 16) as u8) & 63;
            flat[zt as usize] = deq;
            or_range |= deq.wrapping_add(1024) as u32;
            idx_or |= zt;
            k += 1;
        } else if run == 0 {
            buf = br.buf;
            bits = br.bits_left;
            pos = br.pos;
            break 'ac;
        } else if run == 15 {
            k += 16;
            if k > 64 {
                return Err(EntropyError::AcZrlOverflow);
            }
        } else {
            return Err(EntropyError::InvalidSeqAcSymbol);
        }
        buf = br.buf;
        bits = br.bits_left;
        pos = br.pos;
        fac = fast_ac[(buf >> (64 - FAST_BITS)) as usize];
    }

    br.buf = buf;
    br.bits_left = bits;
    br.pos = pos;

    if idx_or == 0 {
        Ok(BlockStatus::DcOnly)
    } else if or_range < 2_048 {
        Ok(BlockStatus::AcBounded(idx_or))
    } else {
        Ok(BlockStatus::AcLarge)
    }
}

/// Progressive (`SOF2`) first DC scan (`Ss = 0, Se = 0, Ah = 0`, Annex G.1.2.1).
#[inline]
pub(super) fn decode_dc_first(
    br: &mut BitReader<'_>,
    dc_table: &DcHuffmanTable,
    al: u32,
    dc_pred: &mut i32,
    block: &mut [i16; 64],
) -> Result<(), EntropyError> {
    br.ensure_bits(32)?;
    let s = u32::from(br.decode_huff_prefilled(&dc_table.base)?);
    if s > 15 {
        return Err(EntropyError::InvalidDcCategory);
    }
    let diff = if s == 0 {
        0
    } else {
        br.receive_extend_prefilled(s)?
    };
    let pred = *dc_pred + diff;
    let shifted = i64::from(pred) << al;
    let dc_i16 = i16::try_from(shifted).map_err(|_| EntropyError::DcOutOfRange)?;
    *dc_pred = pred;
    block[0] = dc_i16;
    Ok(())
}

/// Progressive (`SOF2`) DC refinement scan (`Ss = 0, Se = 0, Ah = Al + 1`, Annex G.1.2.1).
#[inline]
pub(super) fn decode_dc_refine(
    br: &mut BitReader<'_>,
    al: u32,
    block: &mut [i16; 64],
) -> Result<(), EntropyError> {
    if br.read_bit()? != 0 {
        block[0] |= 1i16 << al;
    }
    Ok(())
}

/// Progressive (`SOF2`) first AC scan (`1 <= Ss <= Se <= 63, Ah = 0`, Annex G.1.2.2).
#[inline]
pub(super) fn decode_ac_first(
    br: &mut BitReader<'_>,
    ac_table: &AcHuffmanTable,
    ss: usize,
    se: usize,
    al: u32,
    eobrun: &mut u32,
    block: &mut [i16; 64],
) -> Result<(), EntropyError> {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }

    let mut k = ss;
    while k <= se {
        br.ensure_bits(FAST_BITS)?;
        let idx = (br.buf >> (64 - FAST_BITS)) as usize;
        let fac = ac_table.fast_ac[idx];
        if (fac as u32) >= 0x1_0000 {
            let total = (fac & 0x0F) as u32;
            if br.bits_left < total {
                return Err(EntropyError::Truncated);
            }
            let run = ((fac >> 8) & 0x0F) as usize;
            let val = fac >> 16;
            k += run;
            if k > se {
                return Err(EntropyError::AcRunOverflow);
            }
            let coeff = i16::try_from(val << al).map_err(|_| EntropyError::ProgAcOutOfRange)?;
            br.buf <<= total;
            br.bits_left -= total;
            block[ZIGZAG[k]] = coeff;
            k += 1;
            continue;
        }

        br.ensure_bits(32)?;
        let rs = br.decode_huff_prefilled(&ac_table.base)?;
        let size = u32::from(rs & 0x0F);
        let run = usize::from(rs >> 4);
        if size != 0 {
            k += run;
            if k > se {
                return Err(EntropyError::AcRunOverflow);
            }
            let val = br.receive_extend_prefilled(size)?;
            let coeff = i16::try_from(val << al).map_err(|_| EntropyError::ProgAcOutOfRange)?;
            block[ZIGZAG[k]] = coeff;
            k += 1;
        } else if run == 15 {
            k += 16;
            if k > se + 1 {
                return Err(EntropyError::AcZrlOverflow);
            }
        } else {
            // EOBn (n = 0..=14): covers (1 << n) + extra blocks including this one.
            let extra = br.read_bits(run as u32)?;
            *eobrun = (1u32 << run) + extra - 1;
            break;
        }
    }
    Ok(())
}

/// Progressive (`SOF2`) AC refinement scan (`1 <= Ss <= Se <= 63, Ah = Al + 1`, Annex G.1.2.3).
#[inline]
pub(super) fn decode_ac_refine(
    br: &mut BitReader<'_>,
    ac_table: &AcHuffmanTable,
    ss: usize,
    se: usize,
    al: u32,
    eobrun: &mut u32,
    block: &mut [i16; 64],
) -> Result<(), EntropyError> {
    let p1 = 1i16 << al;
    let m1 = (-1i16) << al;
    let mut k = ss;

    if *eobrun == 0 {
        while k <= se {
            br.ensure_bits(32)?;
            let rs = br.decode_huff_prefilled(&ac_table.base)?;
            let size = rs & 0x0F;
            let mut run = usize::from(rs >> 4);
            let new_val = if size == 1 {
                if br.read_bit()? != 0 { p1 } else { m1 }
            } else if size == 0 {
                if run == 15 {
                    0
                } else {
                    let extra = br.read_bits(run as u32)?;
                    *eobrun = (1u32 << run) + extra;
                    break;
                }
            } else {
                return Err(EntropyError::InvalidProgAcRefineSymbol);
            };

            while k <= se {
                let coeff = &mut block[ZIGZAG[k]];
                if *coeff != 0 {
                    if br.read_bit()? != 0 && (*coeff & p1) == 0 {
                        *coeff = coeff.saturating_add(if *coeff > 0 { p1 } else { m1 });
                    }
                } else if run == 0 {
                    break;
                } else {
                    run -= 1;
                }
                k += 1;
            }

            if new_val != 0 {
                if k > se {
                    return Err(EntropyError::AcRunOverflow);
                }
                block[ZIGZAG[k]] = new_val;
            } else if k > se {
                return Err(EntropyError::AcZrlOverflow);
            }
            k += 1;
        }
    }

    if *eobrun > 0 {
        while k <= se {
            let coeff = &mut block[ZIGZAG[k]];
            if *coeff != 0 && br.read_bit()? != 0 && (*coeff & p1) == 0 {
                *coeff = coeff.saturating_add(if *coeff > 0 { p1 } else { m1 });
            }
            k += 1;
        }
        *eobrun -= 1;
    }

    Ok(())
}
