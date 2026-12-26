//! Clean-room ITU-T T.81 JPEG entropy bit reader, canonical Huffman tables
//! (Annex C & F), and sequential/progressive block decoders (Annex F & G).

use libimg_core::{ImgError, ImgResult};

use super::ZIGZAG;
use crate::preflight::skip_jpeg_entropy_to_marker;

const FAST_BITS: u32 = 10;
const FAST_SIZE: usize = 1 << FAST_BITS;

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

/// AC Huffman table augmented with a combined `FAST_BITS` lookup table that
/// decodes `(run, total_bits, sign_extended_value)` in a single step whenever
/// `code_len + size <= FAST_BITS` and `1 <= size <= 7`.
pub(super) struct AcHuffmanTable {
    pub(super) base: HuffmanTable,
    /// Packed `((val as i16) << 8) | ((run as i16) << 4) | (total_bits as i16)`.
    /// Since `EXTEND` for `size >= 1` is always non-zero, `0` uniquely denotes
    /// "fall back to `base`" (EOB, ZRL, EOBn, `size >= 8`, or longer prefix).
    fast_ac: [i16; FAST_SIZE],
}

impl AcHuffmanTable {
    pub(super) fn from_bits_vals(bits: &[u8; 16], vals: &[u8], offset: u64) -> ImgResult<Self> {
        let base = HuffmanTable::from_bits_vals(bits, vals, offset)?;
        let mut fast_ac = [0i16; FAST_SIZE];
        for (i, &entry) in base.fast.iter().enumerate() {
            if entry == 0 {
                continue;
            }
            let code_len = u32::from(entry >> 8);
            let sym = (entry & 0xFF) as u8;
            let run = sym >> 4;
            let size = u32::from(sym & 0x0F);
            let total = code_len + size;
            if (1..=7).contains(&size) && total <= FAST_BITS {
                let raw = ((i as u32) >> (FAST_BITS - total)) & ((1u32 << size) - 1);
                let val = extend(raw, size) as i16;
                fast_ac[i] = (val << 8) | (i16::from(run) << 4) | (total as i16);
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
    AcBounded,
    /// At least one AC coefficient is non-zero and some entry lies outside `[-1024, 1023]`.
    AcLarge,
}

/// 64-bit MSB-first (left-aligned) entropy bit reader over a JPEG slice.
///
/// Invariant: the next unread bit sits at bit 63 of `buf`, and all bits below
/// `64 - bits_left` are strictly zero. When `marker` is `Some(m)`, `pos` points
/// to the final `0xFF` immediately preceding marker byte `m` (`data[pos + 1] == m`).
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
        if self.bits_left <= 56
            && self.marker.is_none()
            && let Some(chunk) = self.data.get(self.pos..).and_then(|s| s.first_chunk::<8>())
        {
            let word = u64::from_be_bytes(*chunk);
            if !has_ff_byte(word) {
                let take_bytes = (64 - self.bits_left) >> 3;
                let take_bits = take_bytes << 3;
                let mask = !0u64 << (64 - take_bits);
                self.buf |= (word & mask) >> self.bits_left;
                self.pos += take_bytes as usize;
                self.bits_left += take_bits;
                return Ok(());
            }
        }
        self.refill_slow()
    }

    #[cold]
    #[inline(never)]
    fn refill_slow(&mut self) -> Result<(), EntropyError> {
        while self.bits_left <= 56 && self.marker.is_none() {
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
#[inline]
pub(super) fn decode_block_seq(
    br: &mut BitReader<'_>,
    dc_table: &HuffmanTable,
    ac_table: &AcHuffmanTable,
    qt_zz: &[u16; 64],
    dc_pred: &mut i32,
    block_t: &mut [[i32; 8]; 8],
) -> Result<BlockStatus, EntropyError> {
    br.ensure_bits(32)?;
    let s = u32::from(br.decode_huff_prefilled(dc_table)?);
    if s > 15 {
        return Err(EntropyError::InvalidDcCategory);
    }
    let diff = if s == 0 {
        0
    } else {
        br.receive_extend_prefilled(s)?
    };
    let dc_val = *dc_pred + diff;
    let dc_i16 = i16::try_from(dc_val).map_err(|_| EntropyError::DcOutOfRange)?;
    *dc_pred = dc_val;
    let dc_deq = i32::from(dc_i16) * i32::from(qt_zz[0]);

    // Fast exit for DC-only blocks before zeroing the 64-element buffer.
    br.ensure_bits(FAST_BITS)?;
    let first_idx = (br.buf >> (64 - FAST_BITS)) as usize;
    let first_fast = ac_table.base.fast[first_idx];
    if first_fast != 0 && (first_fast & 0xFF) == 0 {
        let len = u32::from(first_fast >> 8);
        if br.bits_left < len {
            return Err(EntropyError::Truncated);
        }
        br.buf <<= len;
        br.bits_left -= len;
        block_t[0][0] = dc_deq;
        return Ok(BlockStatus::DcOnly);
    }

    *block_t = [[0i32; 8]; 8];
    block_t[0][0] = dc_deq;
    let mut or_abs = (dc_deq ^ (dc_deq >> 31)) as u32;
    let mut k = 1usize;
    let mut has_ac = false;

    while k < 64 {
        br.ensure_bits(FAST_BITS)?;
        let idx = (br.buf >> (64 - FAST_BITS)) as usize;
        let fac = ac_table.fast_ac[idx];
        if fac != 0 {
            let total = (fac & 0x0F) as u32;
            if br.bits_left < total {
                return Err(EntropyError::Truncated);
            }
            let run = ((fac >> 4) & 0x0F) as usize;
            let val = i32::from(fac >> 8);
            k += run;
            if k >= 64 {
                return Err(EntropyError::AcRunOverflow);
            }
            br.buf <<= total;
            br.bits_left -= total;
            let deq = val * i32::from(qt_zz[k]);
            let zi = ZIGZAG[k];
            block_t[zi & 7][(zi >> 3) & 7] = deq;
            or_abs |= (deq ^ (deq >> 31)) as u32;
            has_ac = true;
            k += 1;
            continue;
        }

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
            let deq = val * i32::from(qt_zz[k]);
            let zi = ZIGZAG[k];
            block_t[zi & 7][(zi >> 3) & 7] = deq;
            or_abs |= (deq ^ (deq >> 31)) as u32;
            has_ac = true;
            k += 1;
        } else if run == 0 {
            break;
        } else if run == 15 {
            k += 16;
            if k > 64 {
                return Err(EntropyError::AcZrlOverflow);
            }
        } else {
            return Err(EntropyError::InvalidSeqAcSymbol);
        }
    }

    if !has_ac {
        Ok(BlockStatus::DcOnly)
    } else if or_abs < 1_024 {
        Ok(BlockStatus::AcBounded)
    } else {
        Ok(BlockStatus::AcLarge)
    }
}

/// Progressive (`SOF2`) first DC scan (`Ss = 0, Se = 0, Ah = 0`, Annex G.1.2.1).
#[inline]
pub(super) fn decode_dc_first(
    br: &mut BitReader<'_>,
    dc_table: &HuffmanTable,
    al: u32,
    dc_pred: &mut i32,
    block: &mut [i16; 64],
) -> Result<(), EntropyError> {
    br.ensure_bits(32)?;
    let s = u32::from(br.decode_huff_prefilled(dc_table)?);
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
        if fac != 0 {
            let total = (fac & 0x0F) as u32;
            if br.bits_left < total {
                return Err(EntropyError::Truncated);
            }
            let run = ((fac >> 4) & 0x0F) as usize;
            let val = i32::from(fac >> 8);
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
