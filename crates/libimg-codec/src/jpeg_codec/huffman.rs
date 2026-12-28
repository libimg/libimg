//! Clean-room ITU-T T.81 JPEG entropy bit reader, canonical Huffman tables
//! (Annex C & F), and sequential/progressive block decoders (Annex F & G).

use libimg_core::{ImgError, ImgResult};

use super::ZIGZAG;
use crate::preflight::skip_jpeg_entropy_to_marker;

const FAST_BITS: u32 = 11;
const FAST_SIZE: usize = 1 << FAST_BITS;
#[cfg(not(target_arch = "wasm32"))]
const AC_UNROLL: u32 = 5;
#[cfg(target_arch = "wasm32")]
const AC_UNROLL: u32 = 4;
const DC_FAST_BITS: u32 = FAST_BITS;
const DC_FAST_SIZE: usize = 1 << DC_FAST_BITS;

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
    fast_dc: [i16; DC_FAST_SIZE],
}

impl DcHuffmanTable {
    pub(super) fn from_bits_vals(bits: &[u8; 16], vals: &[u8], offset: u64) -> ImgResult<Self> {
        let base = HuffmanTable::from_bits_vals(bits, vals, offset)?;
        let mut fast_dc = [0i16; DC_FAST_SIZE];
        #[cfg(not(target_arch = "wasm32"))]
        for (i, slot) in fast_dc.iter_mut().enumerate() {
            let entry = base.fast[i << (FAST_BITS - DC_FAST_BITS)];
            if entry == 0 {
                continue;
            }
            let code_len = u32::from(entry >> 8);
            let s = u32::from(entry & 0xFF);
            let total = code_len + s;
            if s == 0 && code_len <= DC_FAST_BITS {
                *slot = code_len as i16;
            } else if s <= 10 && total <= DC_FAST_BITS {
                let raw = ((i as u32) >> (DC_FAST_BITS - total)) & ((1u32 << s) - 1);
                let diff = extend(raw, s) as i16;
                *slot = (diff << 4) | (total as i16);
            }
        }
        #[cfg(target_arch = "wasm32")]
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

#[cfg(target_arch = "wasm32")]
const FAST_AC_EOB_AFTER: u64 = 0x40;

#[cfg(not(target_arch = "wasm32"))]
const FAST_AC32_EOB_AFTER: u32 = 0x40;
#[cfg(not(target_arch = "wasm32"))]
const FAST_AC32_BIG30: u32 = 1 << 24;
/// Bit 25 of `qt_zz[0]`: set on tagged tables so `fast_ac` range is covered by
/// `FAST_AC32_BIG30` plus per-slot `q > 36` markers (also bit 25 in `qt_zz[1..64]`,
/// ORed into `acc_or` on fast-path hits and masked off by `0x247F` on the slow path).
/// Bit 24 of `qt_zz[0]`: set when `FAST_AC32_BIG30` must be checked (`max_q > 8`).
/// Untagged tables (`0`) force `AcLarge`.
#[cfg(not(target_arch = "wasm32"))]
const QT_FAST_RANGE_OK: u32 = 1 << 25;

/// Tag `qt_zz` with sparse-IDCT markers (bits 22, 26, 29 of `qt_zz[1..64]`,
/// bit 23 of `qt_zz[0]`), per-slot `q > 36` markers (bit 25 of `qt_zz[1..64]`),
/// and branchless magnitude-check flags in bits `24..=25` of `qt_zz[0]`.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn pack_qt_zz_flags(zz: &mut [u32; 64]) {
    let mut max_q = 0u32;
    for slot in &mut zz[1..] {
        let q = *slot & 0xFFFF;
        if q > max_q {
            max_q = q;
        }
        if q > 36 {
            // Route blocks touching a `q > 36` slot on the fast path to `AcLarge`,
            // while keeping low-frequency `q <= 36` blocks (e.g. Q50) on `AcBounded`.
            *slot |= QT_FAST_RANGE_OK;
        }
        let zt = (*slot >> 16) & 63;
        let r = zt & 7;
        let c = zt >> 3;
        // Sparse-IDCT markers (ORed into `acc_or` at zero extra loop cost):
        // bit 22: `r >= 6 || c >= 6 || (r >= 4 && c >= 4)`
        // bit 26: `r >= 5`
        // bit 29: `c >= 5` (aligned so `(acc_or >> 26) & 0b00_1001` lands in bits 0 and 3!)
        if r >= 6 || c >= 6 || (r >= 4 && c >= 4) {
            *slot |= 0x40 << 16;
        }
        if r >= 5 {
            *slot |= 1 << 26;
        }
        if c >= 5 {
            *slot |= 1 << 29;
        }
    }
    // `I32_SAFE_MAX_ABS = 1_100`: `127 * 8 = 1016`, `30 * 36 = 1080`; slots with
    // `q > 36` carry `QT_FAST_RANGE_OK` directly and trigger `AcLarge` when hit.
    let flags: u32 = if max_q <= 8 {
        QT_FAST_RANGE_OK
    } else {
        QT_FAST_RANGE_OK | FAST_AC32_BIG30
    };
    zz[0] |= (0x80 << 16) | flags;
}

/// AC Huffman table augmented with a combined `FAST_BITS` lookup table that
/// decodes up to two `(run, sign_extended_value)` coefficients plus an optional
/// trailing `EOB` in a single step whenever their combined length fits in
/// `FAST_BITS` (`1 <= size <= 10`), plus standalone `EOB` and `ZRL`.
pub(super) struct AcHuffmanTable {
    pub(super) base: HuffmanTable,
    /// Branchless 1-or-2-symbol (+ optional trailing `EOB`) lookup table.
    /// Bits `4..=5` are always zero so `buf.wrapping_shl(fac as u32)` shifts
    /// directly by `total_bits` (`1..=FAST_BITS`) with no mask on the critical path:
    /// - `fac >= (1 << 32)`:
    ///   - bits `0..=3`: `total_bits` (`1..=FAST_BITS`)
    ///   - bit `6` (`FAST_AC_EOB_AFTER`): trailing `EOB` also consumed (valid when `k1 < 63`)
    ///   - bits `8..=11`: `run0` (`0..=15`)
    ///   - bits `16..=20`: `step1` (`run0` for 1-coeff, `run0 + 1 + run1` for 2-coeff)
    ///   - bits `32..=47`: `val0` (`i16`, non-zero)
    ///   - bits `48..=63`: `val1` (`i16`, `0` for 1-coeff, non-zero for 2-coeff)
    ///
    ///   Writing `flat[zt1]` before `flat[zt0]` handles 1- and 2-coeff entries
    ///   identically without branching; callers gate on `k + step1 < 63` so a
    ///   paired symbol or `EOB` is never consumed past coefficient 63.
    /// - `1..=FAST_BITS`: `EOB` (`0x00`) with `code_len = fac`.
    /// - `0x0F01..=0x0F0B`: `ZRL` (`0xF0`) with `code_len = fac & 0x0F`.
    /// - `0`: fall back to `base` (`EOBn`, `size >= 11`, or longer prefix).
    #[cfg(target_arch = "wasm32")]
    fast_ac: [u64; FAST_SIZE],
    /// Compact 8 KiB (`u32`) native layout so both luma and chroma AC tables
    /// stay resident in a 32 KiB L1d cache:
    /// - `0..=3`: `total_bits` (`1..=11`), `4..=5`: `0` (mask-free `wrapping_shl`)
    /// - `6`: `FAST_AC32_EOB_AFTER`, `7..=10`: `run0`, `11..=15`: `step1`
    /// - `16..=23`: `val0` (`i8`, non-zero, `size <= 7`)
    /// - `24`: `FAST_AC32_BIG30` (`|val0| > 30 || |val1| > 30`)
    /// - `25..=31`: `val1` (`i7`, `0` for 1-coeff, `size <= 6`)
    /// - `1..=11`: `EOB`, `0x0F01..=0x0F0B`: `ZRL`, `0`: slow fallback.
    #[cfg(not(target_arch = "wasm32"))]
    fast_ac: [u32; FAST_SIZE],
}

impl AcHuffmanTable {
    pub(super) fn from_bits_vals(bits: &[u8; 16], vals: &[u8], offset: u64) -> ImgResult<Self> {
        let base = HuffmanTable::from_bits_vals(bits, vals, offset)?;
        let mut single = [0i32; FAST_SIZE];
        let mut min_len = FAST_BITS + 1;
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
                single[i] = (val << 16) | (i32::from(run) << 8) | (total as i32);
                min_len = min_len.min(total);
            } else if sym == 0x00 {
                single[i] = code_len as i32;
                min_len = min_len.min(code_len);
            } else if sym == 0xF0 {
                single[i] = 0x0F00 | (code_len as i32);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let mut fast_ac = [0u32; FAST_SIZE];
        #[cfg(not(target_arch = "wasm32"))]
        for (i, slot) in fast_ac.iter_mut().enumerate() {
            let s0 = single[i] as u32;
            if s0 < 0x1_0000 {
                *slot = s0;
                continue;
            }
            let v0_i = (s0 >> 16) as i16;
            if !(-127..=127).contains(&v0_i) {
                continue;
            }
            let l0 = s0 & 0x0F;
            let r0 = (s0 >> 8) & 0x0F;
            let v0_b = (v0_i as u32) & 0xFF;
            let mut big = if v0_i.unsigned_abs() > 30 {
                FAST_AC32_BIG30
            } else {
                0
            };
            let mut packed = (v0_b << 16) | (r0 << 11) | (r0 << 7) | l0;
            if l0 + min_len <= FAST_BITS {
                let rem1 = (i << l0) & (FAST_SIZE - 1);
                let s1 = single[rem1] as u32;
                let l1 = s1 & 0x0F;
                let l01 = l0 + l1;
                if l01 <= FAST_BITS {
                    if s1 >= 0x1_0000 {
                        let v1_i = (s1 >> 16) as i16;
                        if (-63..=63).contains(&v1_i) {
                            let r1 = (s1 >> 8) & 0x0F;
                            let step1 = r0 + 1 + r1;
                            let mut tot = l01;
                            let mut eob = 0u32;
                            if l01 + min_len <= FAST_BITS {
                                let s2 = single[(rem1 << l1) & (FAST_SIZE - 1)] as u32;
                                if s2.wrapping_sub(1) < FAST_BITS && l01 + s2 <= FAST_BITS {
                                    tot = l01 + s2;
                                    eob = FAST_AC32_EOB_AFTER;
                                }
                            }
                            if v1_i.unsigned_abs() > 30 {
                                big = FAST_AC32_BIG30;
                            }
                            packed = ((v1_i as u32) << 25)
                                | (v0_b << 16)
                                | (step1 << 11)
                                | (r0 << 7)
                                | eob
                                | tot;
                        }
                    } else if s1.wrapping_sub(1) < FAST_BITS {
                        packed = (v0_b << 16) | (r0 << 11) | (r0 << 7) | FAST_AC32_EOB_AFTER | l01;
                    }
                }
            }
            *slot = packed | big;
        }
        #[cfg(target_arch = "wasm32")]
        let mut fast_ac = [0u64; FAST_SIZE];
        #[cfg(target_arch = "wasm32")]
        for (i, slot) in fast_ac.iter_mut().enumerate() {
            let s0 = single[i] as u32;
            if s0 < 0x1_0000 {
                *slot = u64::from(s0);
                continue;
            }
            let l0 = s0 & 0x0F;
            let r0 = (s0 >> 8) & 0x0F;
            let v0 = u64::from(s0 >> 16);
            let mut packed =
                (v0 << 32) | (u64::from(r0) << 16) | (u64::from(r0) << 8) | u64::from(l0);
            if l0 + min_len <= FAST_BITS {
                let rem1 = (i << l0) & (FAST_SIZE - 1);
                let s1 = single[rem1] as u32;
                let l1 = s1 & 0x0F;
                let l01 = l0 + l1;
                if l01 <= FAST_BITS {
                    if s1 >= 0x1_0000 {
                        let r1 = (s1 >> 8) & 0x0F;
                        let v1 = u64::from(s1 >> 16);
                        let step1 = r0 + 1 + r1;
                        let mut tot = l01;
                        let mut eob = 0u64;
                        if l01 + min_len <= FAST_BITS {
                            let s2 = single[(rem1 << l1) & (FAST_SIZE - 1)] as u32;
                            if s2.wrapping_sub(1) < FAST_BITS && l01 + s2 <= FAST_BITS {
                                tot = l01 + s2;
                                eob = FAST_AC_EOB_AFTER;
                            }
                        }
                        packed = (v1 << 48)
                            | (v0 << 32)
                            | (u64::from(step1) << 16)
                            | (u64::from(r0) << 8)
                            | eob
                            | u64::from(tot);
                    } else if s1.wrapping_sub(1) < FAST_BITS {
                        packed = (v0 << 32)
                            | (u64::from(r0) << 16)
                            | (u64::from(r0) << 8)
                            | FAST_AC_EOB_AFTER
                            | u64::from(l01);
                    }
                }
            }
            *slot = packed;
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
    /// At least one AC coefficient is non-zero and every entry lies within the fast
    /// `i32` IDCT range: `[-1024, 1023]` on `wasm32` (carrying the raw bitwise OR of
    /// written transposed indices `(col << 3) | row`), or `[-1080, 1080]` on native
    /// (`<= I32_SAFE_MAX_ABS = 1_100`, carrying `(zt_or & 0b0011_0110)` plus tagged
    /// bits: bit 0 = `r >= 5`, bit 3 = `c >= 5`, bit 6 = `r >= 6 || c >= 6 || (r >= 4 && c >= 4)`,
    /// and bit 7 = `1`).
    AcBounded(u8),
    /// At least one AC coefficient is non-zero and some entry may lie outside the
    /// `AcBounded` range (routed to the checked IDCT path).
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

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn ensure_bits(&mut self, needed: u32) -> Result<(), EntropyError> {
        if self.bits_left < needed {
            self.refill()?;
        }
        Ok(())
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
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
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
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
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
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

#[cfg(not(target_arch = "wasm32"))]
#[cold]
#[inline(never)]
fn decode_dc_slow(br: &mut BitReader<'_>, dc_table: &DcHuffmanTable) -> Result<i32, EntropyError> {
    br.ensure_bits(31 + FAST_BITS)?;
    let s = u32::from(br.decode_huff_prefilled(&dc_table.base)?);
    if s > 15 {
        return Err(EntropyError::InvalidDcCategory);
    }
    if s == 0 {
        Ok(0)
    } else {
        br.receive_extend_prefilled(s)
    }
}

#[cold]
#[inline(never)]
fn decode_ac_slow(
    br: &mut BitReader<'_>,
    ac_table: &AcHuffmanTable,
    qt_zz: &[u32; 64],
    flat: &mut [i32],
    k: usize,
) -> Result<(usize, u64), EntropyError> {
    br.ensure_bits(32)?;
    let rs = br.decode_huff_prefilled(&ac_table.base)?;
    let size = u32::from(rs & 0x0F);
    let run = usize::from(rs >> 4);
    if size != 0 {
        let nk = k + run;
        if nk >= 64 {
            return Err(EntropyError::AcRunOverflow);
        }
        let val = br.receive_extend_prefilled(size)?;
        let qz = qt_zz[nk];
        let deq = val * ((qz & 0xFFFF) as i32);
        let zt = ((qz >> 16) as usize) & 63;
        flat[zt] = deq;
        let rng = deq.wrapping_add(1024) as u32;
        #[cfg(not(target_arch = "wasm32"))]
        let idx = u64::from((qz >> 16) & 0x247F);
        #[cfg(target_arch = "wasm32")]
        let idx = zt as u64;
        Ok((nk + 1, u64::from(rng) | (idx << 32)))
    } else if run == 0 {
        Ok((64, 0))
    } else if run == 15 {
        let nk = k + 16;
        if nk > 64 {
            return Err(EntropyError::AcZrlOverflow);
        }
        Ok((nk, 0))
    } else {
        Err(EntropyError::InvalidSeqAcSymbol)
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
    #[cfg(not(target_arch = "wasm32"))]
    let mut buf = br.buf;
    #[cfg(not(target_arch = "wasm32"))]
    let mut bits = br.bits_left;
    #[cfg(not(target_arch = "wasm32"))]
    if bits < 2 * FAST_BITS {
        let p = br.pos;
        if br.marker.is_none()
            && let Some(chunk) = br.data.get(p..).and_then(|s| s.first_chunk::<8>())
            && !has_ff_byte(u64::from_be_bytes(*chunk))
        {
            let word = u64::from_be_bytes(*chunk);
            buf |= word >> bits;
            br.pos = p + ((63 - bits) >> 3) as usize;
            bits |= 56;
        } else {
            br.refill_slow()?;
            buf = br.buf;
            bits = br.bits_left;
        }
    }
    #[cfg(target_arch = "wasm32")]
    br.ensure_bits(31 + FAST_BITS)?;
    #[cfg(target_arch = "wasm32")]
    let mut buf = br.buf;
    #[cfg(target_arch = "wasm32")]
    let mut bits = br.bits_left;
    let fdc = dc_table.fast_dc[(buf >> (64 - DC_FAST_BITS)) as usize];
    let diff = if fdc != 0 {
        let len = (fdc & 0x0F) as u32;
        if bits < len {
            return Err(EntropyError::Truncated);
        }
        buf <<= len;
        bits -= len;
        i32::from(fdc >> 4)
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            br.buf = buf;
            br.bits_left = bits;
            let d = decode_dc_slow(br, dc_table)?;
            buf = br.buf;
            bits = br.bits_left;
            d
        }
        #[cfg(target_arch = "wasm32")]
        {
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
        }
    };
    let dc_val = *dc_pred + diff;
    let dc_i16 = i16::try_from(dc_val).map_err(|_| EntropyError::DcOutOfRange)?;
    *dc_pred = dc_val;
    let dc_deq = i32::from(dc_i16) * ((qt_zz[0] & 0xFFFF) as i32);

    let fast_ac = &ac_table.fast_ac;
    // Fast exit for DC-only blocks (and reuse `fac` on the first AC iteration).
    let mut fac = fast_ac[(buf >> (64 - FAST_BITS)) as usize];
    #[cfg(not(target_arch = "wasm32"))]
    let is_dc_eob = fac.wrapping_sub(1) < FAST_BITS;
    #[cfg(target_arch = "wasm32")]
    let is_dc_eob = fac.wrapping_sub(1) < u64::from(FAST_BITS);
    if is_dc_eob {
        #[cfg(not(target_arch = "wasm32"))]
        let len = fac;
        #[cfg(target_arch = "wasm32")]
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
    // On native, pack `idx_or` (bits 16..=22), `FAST_AC32_BIG30` (bit 24), and
    // DC/slow out-of-range (bit 25) into a single `acc_or` register.
    #[cfg(not(target_arch = "wasm32"))]
    let mut acc_or = if (dc_deq.wrapping_add(1024) as u32) >= 2_048 {
        QT_FAST_RANGE_OK
    } else {
        0
    };
    #[cfg(target_arch = "wasm32")]
    let mut or_range = dc_deq.wrapping_add(1024) as u32;
    let mut k = 1usize;
    #[cfg(target_arch = "wasm32")]
    let mut idx_or = 0u8;

    #[cfg(target_arch = "wasm32")]
    let data = br.data;
    #[cfg(target_arch = "wasm32")]
    let mut pos = br.pos;

    'ac: while k < 64 {
        // Refill to 56..=63 bits once when below `4 * FAST_BITS`, keeping `fac`
        // valid across the refill whenever `bits >= FAST_BITS`, then decode up
        // to four 11-bit `fast_ac` entries (up to 8 AC coeffs + trailing `EOB`)
        // without per-entry refill or bit-count checks.
        if bits < AC_UNROLL * FAST_BITS {
            let need_reload = bits < FAST_BITS;
            #[cfg(not(target_arch = "wasm32"))]
            {
                let p = br.pos;
                if br.marker.is_none()
                    && let Some(chunk) = br.data.get(p..).and_then(|s| s.first_chunk::<8>())
                    && !has_ff_byte(u64::from_be_bytes(*chunk))
                {
                    let word = u64::from_be_bytes(*chunk);
                    buf |= word >> bits;
                    br.pos = p + ((63 - bits) >> 3) as usize;
                    bits |= 56;
                } else {
                    br.buf = buf;
                    br.bits_left = bits;
                    br.refill_slow()?;
                    buf = br.buf;
                    bits = br.bits_left;
                }
            }
            #[cfg(target_arch = "wasm32")]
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

        if bits >= AC_UNROLL * FAST_BITS {
            let mut hit_slow = false;
            for _ in 0..AC_UNROLL {
                let cur = fac;
                #[cfg(not(target_arch = "wasm32"))]
                let is_coeff = cur >= 0x1_0000;
                #[cfg(target_arch = "wasm32")]
                let is_coeff = cur >= (1u64 << 32);
                if is_coeff {
                    #[cfg(not(target_arch = "wasm32"))]
                    let k1 = k + (((cur >> 11) & 0x1F) as usize);
                    #[cfg(target_arch = "wasm32")]
                    let k1 = k + (((cur >> 16) & 0x1F) as usize);
                    if k1 < 63 {
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            buf = buf.wrapping_shl(cur);
                            bits -= cur & 0x0F;
                        }
                        #[cfg(target_arch = "wasm32")]
                        {
                            buf = buf.wrapping_shl(cur as u32);
                            bits -= (cur as u32) & 0x0F;
                        }
                        fac = fast_ac[(buf >> (64 - FAST_BITS)) as usize];
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let k0 = k + (((cur >> 7) & 0x0F) as usize);
                            let qz1 = qt_zz[k1];
                            let qz0 = qt_zz[k0 & 63];
                            let deq1 = ((cur as i32) >> 25) * ((qz1 & 0xFFFF) as i32);
                            let deq0 = i32::from((cur >> 16) as i8) * ((qz0 & 0xFFFF) as i32);
                            let zt1 = ((qz1 >> 16) as usize) & 63;
                            let zt0 = ((qz0 >> 16) as usize) & 63;
                            flat[zt1] = deq1;
                            flat[zt0] = deq0;
                            acc_or |= qz0 | qz1 | (cur & FAST_AC32_BIG30);
                            if (cur & FAST_AC32_EOB_AFTER) != 0 {
                                break 'ac;
                            }
                        }
                        #[cfg(target_arch = "wasm32")]
                        {
                            let k0 = k + (((cur >> 8) & 0x0F) as usize);
                            let qz1 = qt_zz[k1];
                            let qz0 = qt_zz[k0 & 63];
                            let deq1 = (((cur as i64) >> 48) as i32) * ((qz1 & 0xFFFF) as i32);
                            let deq0 = i32::from((cur >> 32) as i16) * ((qz0 & 0xFFFF) as i32);
                            let zt1 = ((qz1 >> 16) as usize) & 63;
                            let zt0 = ((qz0 >> 16) as usize) & 63;
                            flat[zt1] = deq1;
                            flat[zt0] = deq0;
                            or_range |=
                                (deq0.wrapping_add(1024) as u32) | (deq1.wrapping_add(1024) as u32);
                            idx_or |= (zt0 | zt1) as u8;
                            if (cur & FAST_AC_EOB_AFTER) != 0 {
                                break 'ac;
                            }
                        }
                        k = k1 + 1;
                    } else {
                        hit_slow = true;
                        break;
                    }
                } else if cur != 0 {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        buf = buf.wrapping_shl(cur);
                        bits -= cur & 0x0F;
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        buf = buf.wrapping_shl(cur as u32);
                        bits -= (cur as u32) & 0x0F;
                    }
                    if cur < 16 {
                        break 'ac;
                    }
                    k += 16;
                    if k >= 64 {
                        if k == 64 {
                            break 'ac;
                        }
                        #[cfg(target_arch = "wasm32")]
                        {
                            br.pos = pos;
                        }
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
        }

        br.buf = buf;
        br.bits_left = bits;
        #[cfg(target_arch = "wasm32")]
        {
            br.pos = pos;
        }
        let (nk, flags) = decode_ac_slow(br, ac_table, qt_zz, flat, k)?;
        k = nk;
        #[cfg(not(target_arch = "wasm32"))]
        {
            acc_or |= ((flags >> 32) as u32) << 16;
            if (flags as u32) >= 2_048 {
                acc_or |= QT_FAST_RANGE_OK;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            or_range |= flags as u32;
            idx_or |= (flags >> 32) as u8;
        }
        buf = br.buf;
        bits = br.bits_left;
        #[cfg(target_arch = "wasm32")]
        {
            pos = br.pos;
        }
        fac = fast_ac[(buf >> (64 - FAST_BITS)) as usize];
    }

    br.buf = buf;
    br.bits_left = bits;
    #[cfg(target_arch = "wasm32")]
    {
        br.pos = pos;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let idx = ((acc_or >> 16) as u8) & 0x7F;
        if idx == 0 {
            Ok(BlockStatus::DcOnly)
        } else {
            let q0 = qt_zz[0];
            let bad =
                (acc_or & (QT_FAST_RANGE_OK | (q0 & FAST_AC32_BIG30))) | ((!q0) & QT_FAST_RANGE_OK);
            if bad == 0 {
                // `q0` is always tagged (`QT_FAST_RANGE_OK` set). Replace unused
                // `zt_or` bits 0 and 3 with `r >= 5` (bit 0) and `c >= 5` (bit 3).
                let hi = ((acc_or >> 26) as u8) & 0b0000_1001;
                Ok(BlockStatus::AcBounded((idx & 0b0111_0110) | hi | 0x80))
            } else {
                Ok(BlockStatus::AcLarge)
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        if idx_or == 0 {
            Ok(BlockStatus::DcOnly)
        } else if or_range < 2_048 {
            Ok(BlockStatus::AcBounded(idx_or))
        } else {
            Ok(BlockStatus::AcLarge)
        }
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
        #[cfg(not(target_arch = "wasm32"))]
        if fac >= 0x1_0000 {
            let total = fac & 0x0F;
            let k1 = k + (((fac >> 11) & 0x1F) as usize);
            if br.bits_left >= total && k1 < se {
                let k0 = k + (((fac >> 7) & 0x0F) as usize);
                let v0 = i32::from((fac >> 16) as i8);
                let v1 = (fac as i32) >> 25;
                let c0 = i16::try_from(v0 << al).map_err(|_| EntropyError::ProgAcOutOfRange)?;
                let c1 = i16::try_from(v1 << al).map_err(|_| EntropyError::ProgAcOutOfRange)?;
                br.buf <<= total;
                br.bits_left -= total;
                block[ZIGZAG[k1]] = c1;
                block[ZIGZAG[k0]] = c0;
                if (fac & FAST_AC32_EOB_AFTER) != 0 {
                    return Ok(());
                }
                k = k1 + 1;
                continue;
            }
        }
        #[cfg(target_arch = "wasm32")]
        if fac >= (1u64 << 32) {
            let total = (fac & 0x0F) as u32;
            let k1 = k + (((fac >> 16) & 0x1F) as usize);
            if br.bits_left >= total && k1 < se {
                let k0 = k + (((fac >> 8) & 0x0F) as usize);
                let v0 = i32::from((fac >> 32) as i16);
                let v1 = ((fac as i64) >> 48) as i32;
                let c0 = i16::try_from(v0 << al).map_err(|_| EntropyError::ProgAcOutOfRange)?;
                let c1 = i16::try_from(v1 << al).map_err(|_| EntropyError::ProgAcOutOfRange)?;
                br.buf <<= total;
                br.bits_left -= total;
                block[ZIGZAG[k1]] = c1;
                block[ZIGZAG[k0]] = c0;
                if (fac & FAST_AC_EOB_AFTER) != 0 {
                    // `FAST_AC_EOB_AFTER` is only set for `EOB0` (`0x00`), leaving `*eobrun == 0`.
                    return Ok(());
                }
                k = k1 + 1;
                continue;
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn push_bits(out: &mut Vec<u8>, acc: &mut u64, n: &mut u32, code: u32, len: u32) {
        *acc = (*acc << len) | u64::from(code & ((1u32 << len) - 1));
        *n += len;
        while *n >= 8 {
            *n -= 8;
            let b = (*acc >> *n) as u8;
            out.push(b);
            if b == 0xFF {
                out.push(0x00);
            }
        }
    }

    #[test]
    fn fast_ac_pair_and_eob_respect_coeff_63_boundary() {
        // DC: `0` -> size 0 (diff 0), `10` -> size 1 (diff +-1).
        let mut dc_bits = [0u8; 16];
        dc_bits[0] = 1;
        dc_bits[1] = 1;
        let dc = DcHuffmanTable::from_bits_vals(&dc_bits, &[0x00, 0x01], 0).unwrap();
        // AC: `00` -> (0,1) [3b], `01` -> EOB [2b], `10` -> (1,1) [3b], `11` -> ZRL [2b].
        let mut ac_bits = [0u8; 16];
        ac_bits[1] = 4;
        let ac = AcHuffmanTable::from_bits_vals(&ac_bits, &[0x01, 0x00, 0x11, 0xF0], 0).unwrap();
        let mut qt_zz = [0u32; 64];
        for (k, slot) in qt_zz.iter_mut().enumerate() {
            *slot = 1 | (u32::from(ZIGZAG_T[k]) << 16);
        }

        // Case 1: full 63-AC block (3x ZRL -> k=49, then 15x (0,+1) ending at k=63),
        // followed immediately by block 2 whose leading bits look like a pairable
        // AC `(0,-1)` or `EOB` in `fast_ac`, verifying neither is consumed past k=63,
        // and exercising `sym0 + EOB` and `sym0 + sym1 + EOB` in block 2.
        for next_is_eob_like in [false, true] {
            let (mut bytes, mut acc, mut n) = (Vec::new(), 0u64, 0u32);
            push_bits(&mut bytes, &mut acc, &mut n, 0, 1); // blk1 DC=0
            for _ in 0..3 {
                push_bits(&mut bytes, &mut acc, &mut n, 0b11, 2); // ZRL
            }
            for _ in 0..15 {
                push_bits(&mut bytes, &mut acc, &mut n, 0b001, 3); // (0, +1)
            }
            if next_is_eob_like {
                // Starts with `01...` (matches AC EOB `01`): DC=0 (`0`), AC=(1,+1) (`101`), EOB (`01`).
                push_bits(&mut bytes, &mut acc, &mut n, 0, 1);
                push_bits(&mut bytes, &mut acc, &mut n, 0b101, 3);
                push_bits(&mut bytes, &mut acc, &mut n, 0b01, 2);
            } else {
                // Starts with `000...` (matches AC (0,-1)): DC=0 (`0`), AC=(0,+1),(0,-1),EOB.
                push_bits(&mut bytes, &mut acc, &mut n, 0, 1);
                push_bits(&mut bytes, &mut acc, &mut n, 0b001, 3);
                push_bits(&mut bytes, &mut acc, &mut n, 0b000, 3);
                push_bits(&mut bytes, &mut acc, &mut n, 0b01, 2);
            }
            if n > 0 {
                let pad = 8 - n;
                push_bits(&mut bytes, &mut acc, &mut n, 0, pad);
            }
            bytes.extend_from_slice(&[0u8; 16]);

            let mut br = BitReader::new(&bytes, 0);
            let mut pred = 0i32;
            let mut b1 = [[0i32; 8]; 8];
            let st1 = decode_block_seq(&mut br, &dc, &ac, &qt_zz, &mut pred, &mut b1).unwrap();
            assert!(!matches!(st1, BlockStatus::DcOnly));
            for (k, &zt) in ZIGZAG_T.iter().enumerate().skip(1) {
                let exp = i32::from(k >= 49);
                assert_eq!(b1.as_flattened()[zt as usize], exp, "k={k}");
            }
            let mut b2 = [[0i32; 8]; 8];
            let _ = decode_block_seq(&mut br, &dc, &ac, &qt_zz, &mut pred, &mut b2).unwrap();
            if next_is_eob_like {
                assert_eq!(b2.as_flattened()[ZIGZAG_T[1] as usize], 0);
                assert_eq!(b2.as_flattened()[ZIGZAG_T[2] as usize], 1);
            } else {
                assert_eq!(b2.as_flattened()[ZIGZAG_T[1] as usize], 1);
                assert_eq!(b2.as_flattened()[ZIGZAG_T[2] as usize], -1);
            }
        }

        // Case 2: paired `(0,+1)` at k=62 followed by `(1,+1)` overflows k=64 -> AcRunOverflow.
        let (mut bytes, mut acc, mut n) = (Vec::new(), 0u64, 0u32);
        push_bits(&mut bytes, &mut acc, &mut n, 0, 1);
        for _ in 0..3 {
            push_bits(&mut bytes, &mut acc, &mut n, 0b11, 2);
        }
        for _ in 0..14 {
            push_bits(&mut bytes, &mut acc, &mut n, 0b001, 3); // k=49..=62
        }
        push_bits(&mut bytes, &mut acc, &mut n, 0b101, 3); // k=63 + 1 = 64 -> overflow
        if n > 0 {
            let pad = 8 - n;
            push_bits(&mut bytes, &mut acc, &mut n, 0, pad);
        }
        bytes.extend_from_slice(&[0u8; 16]);
        let mut br = BitReader::new(&bytes, 0);
        let mut pred = 0i32;
        let mut blk = [[0i32; 8]; 8];
        assert_eq!(
            decode_block_seq(&mut br, &dc, &ac, &qt_zz, &mut pred, &mut blk),
            Err(EntropyError::AcRunOverflow)
        );

        // Case 3: progressive `decode_ac_first` (`ss=1, se=4, al=2`) must not consume
        // a paired symbol or `EOB0` past `se`, and must honor `FAST_AC_EOB_AFTER` (`EOB0`).
        let (mut bytes, mut acc, mut n) = (Vec::new(), 0u64, 0u32);
        for _ in 0..4 {
            push_bits(&mut bytes, &mut acc, &mut n, 0b001, 3); // blk1: k=1..=4 (0,+1)
        }
        // blk2 starts immediately with `(0,-1), (1,+1), EOB0` (3+3+2 = 8b <= 11b).
        push_bits(&mut bytes, &mut acc, &mut n, 0b000, 3);
        push_bits(&mut bytes, &mut acc, &mut n, 0b101, 3);
        push_bits(&mut bytes, &mut acc, &mut n, 0b01, 2);
        // blk3: `(0,+1), EOB0` (3+2 = 5b).
        push_bits(&mut bytes, &mut acc, &mut n, 0b001, 3);
        push_bits(&mut bytes, &mut acc, &mut n, 0b01, 2);
        if n > 0 {
            let pad = 8 - n;
            push_bits(&mut bytes, &mut acc, &mut n, 0, pad);
        }
        bytes.extend_from_slice(&[0u8; 16]);
        let mut br = BitReader::new(&bytes, 0);
        let mut eobrun = 0u32;
        let (mut p1, mut p2, mut p3) = ([0i16; 64], [0i16; 64], [0i16; 64]);
        decode_ac_first(&mut br, &ac, 1, 4, 2, &mut eobrun, &mut p1).unwrap();
        decode_ac_first(&mut br, &ac, 1, 4, 2, &mut eobrun, &mut p2).unwrap();
        decode_ac_first(&mut br, &ac, 1, 4, 2, &mut eobrun, &mut p3).unwrap();
        assert_eq!(eobrun, 0);
        for &zz in &ZIGZAG[1..=4] {
            assert_eq!(p1[zz], 4);
        }
        assert_eq!(
            (p2[ZIGZAG[1]], p2[ZIGZAG[2]], p2[ZIGZAG[3]], p2[ZIGZAG[4]]),
            (-4, 0, 4, 0)
        );
        assert_eq!((p3[ZIGZAG[1]], p3[ZIGZAG[2]]), (4, 0));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn pack_qt_zz_flags_tags_only_slots_above_36() {
        let mut zz = [0u32; 64];
        for (k, slot) in zz.iter_mut().enumerate() {
            let q = match k {
                0 => 16,
                1..=10 => 36,
                _ => 58,
            };
            *slot = q | (u32::from(ZIGZAG_T[k]) << 16);
        }
        pack_qt_zz_flags(&mut zz);
        assert_eq!(
            zz[0] & (QT_FAST_RANGE_OK | FAST_AC32_BIG30),
            QT_FAST_RANGE_OK | FAST_AC32_BIG30
        );
        for (k, &slot) in zz.iter().enumerate().skip(1) {
            assert_eq!((slot & QT_FAST_RANGE_OK) != 0, k > 10, "slot {k}");
            assert_eq!((slot >> 16) & 0x247F & (QT_FAST_RANGE_OK >> 16), 0);
        }

        let mut low = [0u32; 64];
        for (k, slot) in low.iter_mut().enumerate() {
            *slot = 8 | (u32::from(ZIGZAG_T[k]) << 16);
        }
        pack_qt_zz_flags(&mut low);
        assert_eq!(
            low[0] & (QT_FAST_RANGE_OK | FAST_AC32_BIG30),
            QT_FAST_RANGE_OK
        );
        assert!(low[1..].iter().all(|&s| (s & QT_FAST_RANGE_OK) == 0));
    }
}
