//! AV1 §4.10 bitstream reader, §8.2 multi-symbol adaptive-CDF symbol decoder,
//! and §6.8.2 / §8.2.2 `CdfContext` state.

use libimg_core::{ImgError, ImgResult};

use super::super::av1_common::{
    CDF_PROB_TOP, EC_MIN_PROB, EC_PROB_SHIFT, coeff_cdf_q_ctx, floor_log2, update_cdf,
};
use super::super::av1_tables as t;

/// Parse an AV1 §4.10.5 `leb128()` unsigned integer (`<= u32::MAX`, `<= 8` bytes).
pub(super) fn read_leb128(data: &[u8]) -> ImgResult<(u32, usize)> {
    let mut value = 0u64;
    for i in 0..8 {
        let &b = data
            .get(i)
            .ok_or_else(|| ImgError::malformed("truncated AV1 leb128", None))?;
        value |= u64::from(b & 0x7F) << (i * 7);
        if (b & 0x80) == 0 {
            let v = u32::try_from(value)
                .map_err(|_| ImgError::malformed("AV1 leb128 exceeds 32-bit limit", None))?;
            return Ok((v, i + 1));
        }
    }
    Err(ImgError::malformed("AV1 leb128 exceeds 8 bytes", None))
}

/// MSB-first bit reader for AV1 §4.10 uncompressed syntax elements.
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    pub(super) fn position(&self) -> usize {
        self.bit_pos
    }

    #[inline]
    pub(super) fn total_bits(&self) -> usize {
        self.data.len().saturating_mul(8)
    }

    #[inline]
    pub(super) fn remaining_bits(&self) -> usize {
        self.total_bits().saturating_sub(self.bit_pos)
    }

    /// AV1 §4.10.2 `f(n)` for `0 <= n <= 32`.
    #[inline]
    pub(super) fn f(&mut self, n: u32) -> ImgResult<u32> {
        if n == 0 {
            return Ok(0);
        }
        let nu = n as usize;
        if n > 32 || nu > self.remaining_bits() {
            return Err(ImgError::malformed("truncated AV1 bitstream", None));
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let val = if byte_idx + 8 <= self.data.len() {
            let d = &self.data[byte_idx..byte_idx + 8];
            let w = u64::from_be_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
            ((w << bit_off) >> (64 - nu)) as u32
        } else {
            let mut acc = 0u32;
            for p in self.bit_pos..self.bit_pos + nu {
                let bit = (self.data[p >> 3] >> (7 - (p & 7))) & 1;
                acc = (acc << 1) | u32::from(bit);
            }
            acc
        };
        self.bit_pos += nu;
        Ok(val)
    }

    #[inline]
    pub(super) fn flag(&mut self) -> ImgResult<bool> {
        Ok(self.f(1)? != 0)
    }

    /// AV1 §4.10.3 `uvlc()`.
    pub(super) fn uvlc(&mut self) -> ImgResult<u32> {
        let mut leading_zeros = 0u32;
        while !self.flag()? {
            leading_zeros = leading_zeros.saturating_add(1);
        }
        if leading_zeros >= 32 {
            return Ok(u32::MAX);
        }
        let value = self.f(leading_zeros)?;
        Ok(value + ((1u32 << leading_zeros) - 1))
    }

    /// AV1 §4.10.6 `su(n)` for `1 <= n <= 31`.
    #[inline]
    pub(super) fn su(&mut self, n: u32) -> ImgResult<i32> {
        let value = self.f(n)?;
        let sign_mask = 1u32 << (n - 1);
        if (value & sign_mask) != 0 {
            Ok(value.wrapping_sub(sign_mask << 1) as i32)
        } else {
            Ok(value as i32)
        }
    }

    /// AV1 §4.10.7 `ns(n)` for `n >= 1`.
    #[inline]
    pub(super) fn ns(&mut self, n: u32) -> ImgResult<u32> {
        if n <= 1 {
            return Ok(0);
        }
        let w = floor_log2(n) + 1;
        let m = (1u32 << w) - n;
        let v = self.f(w - 1)?;
        if v < m {
            return Ok(v);
        }
        let extra = self.f(1)?;
        Ok((v << 1) - m + extra)
    }

    /// AV1 §4.10.4 `le(n)` for `1 <= n <= 4` (byte-aligned).
    #[inline]
    pub(super) fn le(&mut self, n: usize) -> ImgResult<u32> {
        let mut acc = 0u32;
        for i in 0..n {
            acc |= self.f(8)? << (i * 8);
        }
        Ok(acc)
    }

    /// AV1 §5.3.5 `byte_alignment()`.
    pub(super) fn byte_alignment(&mut self) -> ImgResult<()> {
        while (self.bit_pos & 7) != 0 {
            if self.flag()? {
                return Err(ImgError::malformed(
                    "non-zero AV1 byte_alignment padding bit",
                    None,
                ));
            }
        }
        Ok(())
    }

    /// AV1 §5.3.4 `trailing_bits(nb_bits)`.
    pub(super) fn trailing_bits(&mut self, nb_bits: usize) -> ImgResult<()> {
        if nb_bits == 0 || nb_bits > self.remaining_bits() {
            return Err(ImgError::malformed("missing AV1 OBU trailing bits", None));
        }
        if !self.flag()? {
            return Err(ImgError::malformed(
                "AV1 OBU trailing_one_bit is zero",
                None,
            ));
        }
        let mut rem = nb_bits - 1;
        while rem > 0 && (self.bit_pos & 7) != 0 {
            if self.flag()? {
                return Err(ImgError::malformed(
                    "non-zero AV1 OBU trailing_zero_bit",
                    None,
                ));
            }
            rem -= 1;
        }
        let full_bytes = rem >> 3;
        if full_bytes > 0 {
            let start = self.bit_pos >> 3;
            if self.data[start..start + full_bytes].iter().any(|&b| b != 0) {
                return Err(ImgError::malformed(
                    "non-zero AV1 OBU trailing_zero_bit",
                    None,
                ));
            }
            self.bit_pos += full_bytes * 8;
            rem &= 7;
        }
        while rem > 0 {
            if self.flag()? {
                return Err(ImgError::malformed(
                    "non-zero AV1 OBU trailing_zero_bit",
                    None,
                ));
            }
            rem -= 1;
        }
        Ok(())
    }
}

/// AV1 §8.2 multi-symbol range decoder backed by a 64-bit inverted bit window.
///
/// `dif >> 48` holds the 16-bit `SymbolValue`, and bits `47 .. 48 - cnt` hold
/// the next `cnt` buffered bitwise-inverted stream bits (1-padded past EOF);
/// bits below `48 - cnt` are always zero.
pub(super) struct SymbolDecoder<'a> {
    data: &'a [u8],
    dif: u64,
    range: u32,
    cnt: i32,
    byte_pos: usize,
    eof_bits: i64,
    disable_cdf_update: bool,
    #[cfg(feature = "simd")]
    simd: bool,
}

/// Register-resident snapshot of [`SymbolDecoder`]'s hot range-coder state,
/// avoiding store-to-load forwarding through `&mut SymbolDecoder` in tight loops.
#[derive(Clone, Copy)]
pub(super) struct SymRegs {
    pub(super) dif: u64,
    pub(super) range: u32,
    pub(super) cnt: i32,
}

impl SymRegs {
    /// Decode one 4-symbol CDF (`[c0, c1, c2, 32768, count]`) without refilling;
    /// caller must call [`SymbolDecoder::refill_regs`] whenever `self.cnt < 0`.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn step_symbol_4<const UPDATE: bool>(&mut self, cdf: &mut [u16; 5]) -> usize {
        let r = self.range >> 8;
        let val = (self.dif >> 48) as u32;
        let c0 = u32::from(cdf[0]);
        let c1 = u32::from(cdf[1]);
        let c2 = u32::from(cdf[2]);
        let f0 = CDF_PROB_TOP - c0;
        let f1 = CDF_PROB_TOP - c1;
        let f2 = CDF_PROB_TOP - c2;
        let v0 = ((r * (f0 >> EC_PROB_SHIFT)) >> 1) + 3 * EC_MIN_PROB;
        let v1 = ((r * (f1 >> EC_PROB_SHIFT)) >> 1) + 2 * EC_MIN_PROB;
        let v2 = ((r * (f2 >> EC_PROB_SHIFT)) >> 1) + EC_MIN_PROB;
        let b0 = val < v0;
        let b1 = val < v1;
        let b2 = val < v2;
        let p01 = core::hint::select_unpredictable(b0, v0, self.range);
        let c01 = core::hint::select_unpredictable(b0, v1, v0);
        let p23 = core::hint::select_unpredictable(b2, v2, v1);
        let c23 = core::hint::select_unpredictable(b2, 0, v2);
        let prev = core::hint::select_unpredictable(b1, p23, p01);
        let cur = core::hint::select_unpredictable(b1, c23, c01);
        let new_range = prev - cur;
        // `new_range in 1..=65535`, so `leading_zeros() in 16..=31` and `^ 16 == - 16`.
        let bits = new_range.leading_zeros() ^ 16;
        self.range = new_range << bits;
        self.dif = (self.dif - (u64::from(cur) << 48)) << bits;
        self.cnt -= bits as i32;
        if UPDATE {
            let count = cdf[4];
            let rate = 5 + u32::from(count >> 4);
            let lo0 = c0 - (c0 >> rate);
            let hi0 = c0 + (f0 >> rate);
            let lo1 = c1 - (c1 >> rate);
            let hi1 = c1 + (f1 >> rate);
            let lo2 = c2 - (c2 >> rate);
            let hi2 = c2 + (f2 >> rate);
            cdf[0] = core::hint::select_unpredictable(b0, lo0, hi0) as u16;
            cdf[1] = core::hint::select_unpredictable(b1, lo1, hi1) as u16;
            cdf[2] = core::hint::select_unpredictable(b2, lo2, hi2) as u16;
            cdf[4] = count + u16::from(count < 32);
        }
        usize::from(b0) + usize::from(b1) + usize::from(b2)
    }

    /// Branchless SWAR 4-symbol CDF step on a raw [`PackedCdf4`] value, returning
    /// `(sym, updated_raw)`.
    ///
    /// Precomputes both adaptation directions in parallel with the `g * r`
    /// multiply and uses a 2-deep selection tree over precomputed sub-ranges,
    /// avoiding any dependent lookup-table load on the CDF-update critical path.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn step_packed_4_raw<const UPDATE: bool>(
        &mut self,
        raw: PackedCdf4,
    ) -> (usize, PackedCdf4) {
        use core::hint::select_unpredictable;
        const G_MASK: u64 = 0x3FF | (0x3FF << 20) | (0x3FF << 40);
        const MIN_P2: u64 = 24 | (16 << 20) | (8 << 40);
        const D_MASK: u64 = 0x7FF | (0x7FF << 20) | (0x7FF << 40);
        const TOP_ALL: u64 = 0x8000 | (0x8000 << 20) | (0x8000 << 40);

        let rng = self.range;
        let val = (self.dif >> 48) as u32;
        // `g_i = f_i >> 6 <= 511` and `r = rng >> 8 in 128..=255`, so
        // `g_i * r + 24 < 2^17` (no carry across 20-bit lanes) and
        // `((g_i * r + 2 * min_p_i) >> 1) == ((g_i * r) >> 1) + min_p_i < rng`.
        let g = (raw >> 6) & G_MASK;
        let r = u64::from(rng >> 8);
        let p = g.wrapping_mul(r).wrapping_add(MIN_P2);
        let v0 = ((p >> 1) as u32) & 0xFFFF;
        let v1 = ((p >> 21) as u32) & 0xFFFF;
        let v2 = (p >> 41) as u32;
        let b0 = val < v0;
        let b1 = val < v1;
        let b2 = val < v2;
        let r01 = select_unpredictable(b0, v0.wrapping_sub(v1), rng.wrapping_sub(v0));
        let r23 = select_unpredictable(b2, v2, v1.wrapping_sub(v2));
        let c01 = select_unpredictable(b0, v1, v0);
        let c23 = select_unpredictable(b2, 0, v2);
        let new_range = select_unpredictable(b1, r23, r01);
        let cur = select_unpredictable(b1, c23, c01);
        let bits = new_range.leading_zeros() ^ 16;
        self.range = new_range.wrapping_shl(bits);
        self.dif = self
            .dif
            .wrapping_sub(u64::from(cur) << 48)
            .wrapping_shl(bits);
        self.cnt -= bits as i32;
        let sym = usize::from(b0) + usize::from(b1) + usize::from(b2);
        if UPDATE {
            // `f_i <= 32767 < 0x8000`, so `TOP_ALL - raw` never borrows across lanes;
            // `count` sits in bits `58..=63` (`rate = 5 + (raw >> 62) in 5..=7`), so
            // shifted count bits land at `>= 51` and are cleared by `D_MASK`.
            let rate = 5 + ((raw >> 62) as u32);
            let d_hi = raw.wrapping_shr(rate) & D_MASK;
            let d_lo = TOP_ALL.wrapping_sub(raw).wrapping_shr(rate) & D_MASK;
            let inc = ((!raw) & (1u64 << 63)) >> 5;
            let upd_hi = raw.wrapping_sub(d_hi).wrapping_add(inc);
            let delta = d_hi.wrapping_add(d_lo);
            let mask = (1u64 << ((sym as u32) * 20)).wrapping_sub(1);
            (sym, upd_hi.wrapping_add(delta & mask))
        } else {
            (sym, raw)
        }
    }

    /// Branchless SWAR 4-symbol CDF step on a [`PackedCdf4`].
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn step_packed_4<const UPDATE: bool>(&mut self, cdf: &mut PackedCdf4) -> usize {
        let (sym, next) = self.step_packed_4_raw::<UPDATE>(*cdf);
        if UPDATE {
            *cdf = next;
        }
        sym
    }

    /// SIMD-assisted 4-symbol CDF step (same contract as [`Self::step_symbol_4`]).
    #[cfg(feature = "simd")]
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn step_symbol_4_simd<const UPDATE: bool>(&mut self, cdf: &mut [u16; 5]) -> usize {
        let (sym, prev, cur) =
            libimg_simd::av1_cdf4_step::<UPDATE>(cdf, self.range, (self.dif >> 48) as u32);
        let new_range = prev - cur;
        let bits = new_range.leading_zeros() ^ 16;
        self.range = new_range << bits;
        self.dif = (self.dif - (u64::from(cur) << 48)) << bits;
        self.cnt -= bits as i32;
        sym
    }

    /// Decode one equiprobable bit without refilling; caller refills when `self.cnt < 0`.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn step_bool(&mut self) -> bool {
        // `split = ((range >> 8) << 7) + 4`, so `s2 = 2 * split = (range & !0xFF) + 8`.
        // For `range in 32768..=65535`, `new_range` is in `16380..=32891`, so `nr = 2 * new_range`
        // lands directly in `[32768, 65535]` (`bits == 1`) for 99.61% of ranges (and always when
        // `bit == true`), avoiding any variable shift on the critical path.
        let s2 = (self.range & !0xFF) + (2 * EC_MIN_PROB);
        let split64 = u64::from(s2) << 47;
        let bit = self.dif < split64;
        let nr = core::hint::select_unpredictable(bit, s2, (self.range << 1) - s2);
        let nd = core::hint::select_unpredictable(bit, self.dif, self.dif.wrapping_sub(split64));
        if nr.wrapping_sub(32768) < 32768 {
            self.range = nr;
            self.dif = nd << 1;
            self.cnt -= 1;
        } else if nr < 32768 {
            self.range = nr << 1;
            self.dif = nd << 2;
            self.cnt -= 2;
        } else {
            self.range = nr >> 1;
            self.dif = nd;
        }
        bit
    }
}

impl<'a> SymbolDecoder<'a> {
    /// AV1 §8.2.2 `init_symbol(sz)`.
    pub(super) fn new(data: &'a [u8], disable_cdf_update: bool) -> ImgResult<Self> {
        if data.is_empty() {
            return Err(ImgError::malformed("empty AV1 tile payload", None));
        }
        let mut dec = Self {
            data,
            dif: 0,
            range: CDF_PROB_TOP,
            cnt: -15,
            byte_pos: 0,
            eof_bits: 0,
            disable_cdf_update,
            #[cfg(feature = "simd")]
            simd: false,
        };
        dec.refill();
        Ok(dec)
    }

    /// Enable opt-in SIMD CDF lookup/adaptation when the caller verified `has_hw_av1()`.
    #[inline]
    pub(super) fn with_simd(mut self, simd: bool) -> Self {
        #[cfg(feature = "simd")]
        {
            self.simd = simd;
        }
        #[cfg(not(feature = "simd"))]
        let _ = (&mut self, simd);
        self
    }

    /// Export range-decoder state and payload slice for `libimg_simd::av1_decode_coeffs_2d`.
    #[cfg(feature = "simd")]
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn export_msac(&self) -> (libimg_simd::Av1MsacState, &'a [u8]) {
        (
            libimg_simd::Av1MsacState {
                dif: self.dif,
                range: self.range,
                cnt: self.cnt,
                byte_pos: self.byte_pos,
                eof_bits: self.eof_bits,
            },
            self.data,
        )
    }

    /// Restore range-decoder state after `libimg_simd::av1_decode_coeffs_2d`.
    #[cfg(feature = "simd")]
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn import_msac(&mut self, st: libimg_simd::Av1MsacState) {
        self.dif = st.dif;
        self.range = st.range;
        self.cnt = st.cnt;
        self.byte_pos = st.byte_pos;
        self.eof_bits = st.eof_bits;
    }

    #[cold]
    #[inline(never)]
    fn refill(&mut self) {
        // Called only when `-15 <= cnt < 0`, so `shift` is in `49..=63` and `nbytes` is 6 or 7.
        let shift = (48 - self.cnt) as u32;
        if let Some(chunk) = self.data.get(self.byte_pos..self.byte_pos + 8) {
            let w = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let nbytes = (shift >> 3) as usize;
            let take = (nbytes as u32) * 8;
            let inv = (!w) & (u64::MAX << (64 - take));
            self.dif |= inv >> (64 - shift);
            self.byte_pos += nbytes;
            self.cnt += take as i32;
        } else {
            self.refill_slow(shift);
        }
    }

    #[cold]
    fn refill_slow(&mut self, shift: u32) {
        let nbytes = (shift >> 3) as usize;
        let mut acc = 0u64;
        for _ in 0..nbytes {
            let b = if let Some(&raw) = self.data.get(self.byte_pos) {
                self.byte_pos += 1;
                !raw
            } else {
                self.eof_bits = self.eof_bits.saturating_add(8);
                0xFF
            };
            acc = (acc << 8) | u64::from(b);
        }
        let take = (nbytes as u32) * 8;
        self.dif |= acc << (shift - take);
        self.cnt += take as i32;
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn renorm(&mut self, prev: u32, cur: u32) {
        let new_range = prev - cur;
        let bits = new_range.leading_zeros() ^ 16;
        self.range = new_range << bits;
        self.dif = (self.dif - (u64::from(cur) << 48)) << bits;
        self.cnt -= bits as i32;
        if self.cnt < 0 {
            self.refill();
        }
    }

    /// Total bits shifted into `SymbolValue` since `init_symbol` (starts at 15).
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn consumed_bits(&self) -> i64 {
        (self.byte_pos as i64)
            .saturating_mul(8)
            .saturating_add(self.eof_bits)
            .saturating_sub(i64::from(self.cnt))
    }

    /// Exact AV1 §8.2 `SymbolMaxBits`.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn max_bits(&self) -> i64 {
        (self.data.len() as i64)
            .saturating_mul(8)
            .saturating_sub(self.consumed_bits())
    }

    /// AV1 §8.2.6 `read_symbol(cdf)` without CDF adaptation.
    #[inline]
    pub(super) fn read_symbol_no_update(&mut self, cdf: &[u16]) -> usize {
        let n = cdf.len() - 1;
        let r = self.range >> 8;
        let val = (self.dif >> 48) as u32;
        let mut prev = self.range;
        let mut cur = 0u32;
        let mut sym = n - 1;
        let mut min_p = EC_MIN_PROB * ((n - 1) as u32);
        for (i, &c) in cdf[..n - 1].iter().enumerate() {
            let f = CDF_PROB_TOP - u32::from(c);
            let v = ((r * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + min_p;
            if val >= v {
                cur = v;
                sym = i;
                break;
            }
            prev = v;
            min_p -= EC_MIN_PROB;
        }
        self.renorm(prev, cur);
        sym
    }

    /// Whether adaptive CDF updates are enabled for this tile.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn cdf_update_enabled(&self) -> bool {
        !self.disable_cdf_update
    }

    /// AV1 §8.2.6 `read_symbol(cdf)` with CDF adaptation when enabled.
    #[inline]
    pub(super) fn read_symbol(&mut self, cdf: &mut [u16]) -> usize {
        if let Ok(c3) = <&mut [u16; 3]>::try_from(&mut *cdf) {
            return usize::from(self.read_bin(c3));
        }
        if let Ok(c4) = <&mut [u16; 4]>::try_from(&mut *cdf) {
            return self.read_symbol_3(c4);
        }
        if let Ok(c5) = <&mut [u16; 5]>::try_from(&mut *cdf) {
            return self.read_symbol_4(c5);
        }
        self.read_symbol_n(cdf)
    }

    #[inline(never)]
    fn read_symbol_n(&mut self, cdf: &mut [u16]) -> usize {
        #[cfg(feature = "simd")]
        if self.simd {
            let (sym, prev, cur) = libimg_simd::av1_cdf_step(
                cdf,
                self.range,
                (self.dif >> 48) as u32,
                !self.disable_cdf_update,
            );
            self.renorm(prev, cur);
            return sym;
        }
        let sym = self.read_symbol_no_update(cdf);
        if !self.disable_cdf_update {
            update_cdf(cdf, sym);
        }
        sym
    }

    /// Branchless fast path for 3-symbol adaptive CDF (`[c0, c1, 32768, count]`).
    #[inline]
    pub(super) fn read_symbol_3(&mut self, cdf: &mut [u16; 4]) -> usize {
        use core::hint::select_unpredictable;
        let rng = self.range;
        let r = rng >> 8;
        let val = (self.dif >> 48) as u32;
        let c0 = u32::from(cdf[0]);
        let c1 = u32::from(cdf[1]);
        let f0 = CDF_PROB_TOP - c0;
        let f1 = CDF_PROB_TOP - c1;
        let v0 = ((r * (f0 >> EC_PROB_SHIFT)) >> 1) + 2 * EC_MIN_PROB;
        let v1 = ((r * (f1 >> EC_PROB_SHIFT)) >> 1) + EC_MIN_PROB;
        let b0 = val < v0;
        let b1 = val < v1;
        let sym = usize::from(b0) + usize::from(b1);
        let r0 = select_unpredictable(b0, v0 - v1, rng - v0);
        let c0v = select_unpredictable(b0, v1, v0);
        let new_range = select_unpredictable(b1, v1, r0);
        let cur = select_unpredictable(b1, 0, c0v);
        let bits = new_range.leading_zeros() ^ 16;
        self.range = new_range << bits;
        self.dif = (self.dif - (u64::from(cur) << 48)) << bits;
        self.cnt -= bits as i32;
        if !self.disable_cdf_update {
            let count = cdf[3];
            let rate = 4 + u32::from(count >> 4);
            cdf[0] = select_unpredictable(b0, c0 - (c0 >> rate), c0 + (f0 >> rate)) as u16;
            cdf[1] = select_unpredictable(b1, c1 - (c1 >> rate), c1 + (f1 >> rate)) as u16;
            cdf[3] = count + u16::from(count < 32);
        }
        if self.cnt < 0 {
            self.refill();
        }
        sym
    }

    /// Copy hot range-coder state into local registers.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn load_regs(&self) -> SymRegs {
        SymRegs {
            dif: self.dif,
            range: self.range,
            cnt: self.cnt,
        }
    }

    /// Write register-resident range-coder state back into `self`.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn store_regs(&mut self, regs: SymRegs) {
        self.dif = regs.dif;
        self.range = regs.range;
        self.cnt = regs.cnt;
    }

    #[cold]
    #[inline(never)]
    fn refill_dc_slow(&mut self, dif: u64, cnt: i32, shift: u32) -> (u64, i32) {
        self.dif = dif;
        self.cnt = cnt;
        self.refill_slow(shift);
        (self.dif, self.cnt)
    }

    /// Refill `(dif, cnt)` as a 2-register `ScalarPair` (no indirect `sret` slot).
    #[cold]
    #[inline(never)]
    pub(super) fn refill_dc(&mut self, dif: u64, cnt: i32) -> (u64, i32) {
        let shift = (48 - cnt) as u32;
        if let Some(chunk) = self.data.get(self.byte_pos..self.byte_pos + 8) {
            let w = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let nbytes = (shift >> 3) as usize;
            let take = (nbytes as u32) * 8;
            let inv = (!w) & (u64::MAX << (64 - take));
            self.byte_pos += nbytes;
            (dif | (inv >> (64 - shift)), cnt + take as i32)
        } else {
            self.refill_dc_slow(dif, cnt, shift)
        }
    }

    /// Refill a register-resident snapshot when `regs.cnt < 0`.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn refill_regs(&mut self, mut regs: SymRegs) -> SymRegs {
        let (dif, cnt) = self.refill_dc(regs.dif, regs.cnt);
        regs.dif = dif;
        regs.cnt = cnt;
        regs
    }

    /// Branchless fast path for 4-symbol adaptive CDF (`[c0, c1, c2, 32768, count]`).
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn read_symbol_4_upd<const UPDATE: bool>(&mut self, cdf: &mut [u16; 5]) -> usize {
        let mut regs = self.load_regs();
        #[cfg(feature = "simd")]
        let sym = if self.simd {
            regs.step_symbol_4_simd::<UPDATE>(cdf)
        } else {
            regs.step_symbol_4::<UPDATE>(cdf)
        };
        #[cfg(not(feature = "simd"))]
        let sym = regs.step_symbol_4::<UPDATE>(cdf);
        self.store_regs(regs);
        if self.cnt < 0 {
            self.refill();
        }
        sym
    }

    /// Branchless fast path for 4-symbol adaptive CDF (`[c0, c1, c2, 32768, count]`).
    #[inline]
    pub(super) fn read_symbol_4(&mut self, cdf: &mut [u16; 5]) -> usize {
        if self.disable_cdf_update {
            self.read_symbol_4_upd::<false>(cdf)
        } else {
            self.read_symbol_4_upd::<true>(cdf)
        }
    }

    /// Branchless fast path for a [`PackedCdf4`] 4-symbol adaptive CDF.
    #[inline]
    pub(super) fn read_packed_4(&mut self, cdf: &mut PackedCdf4) -> usize {
        let mut regs = self.load_regs();
        let sym = if self.disable_cdf_update {
            regs.step_packed_4::<false>(cdf)
        } else {
            regs.step_packed_4::<true>(cdf)
        };
        self.store_regs(regs);
        if self.cnt < 0 {
            self.refill();
        }
        sym
    }

    /// Fast path for 2-symbol adaptive CDF (`[p0, 32768, count]`).
    #[inline]
    pub(super) fn read_bin(&mut self, cdf: &mut [u16; 3]) -> bool {
        use core::hint::select_unpredictable;
        let rng = self.range;
        let r = rng >> 8;
        let cur_p = u32::from(cdf[0]);
        let f = CDF_PROB_TOP - cur_p;
        let split = ((r * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
        let split64 = u64::from(split) << 48;
        let dif = self.dif;
        let bit = dif < split64;
        let new_range = select_unpredictable(bit, split, rng - split);
        let new_dif = select_unpredictable(bit, dif, dif.wrapping_sub(split64));
        let bits = new_range.leading_zeros() ^ 16;
        self.range = new_range << bits;
        self.dif = new_dif << bits;
        self.cnt -= bits as i32;
        if !self.disable_cdf_update {
            let count = cdf[2];
            let rate = 4 + u32::from(count >> 4);
            cdf[0] = select_unpredictable(bit, cur_p - (cur_p >> rate), cur_p + (f >> rate)) as u16;
            cdf[2] = count + u16::from(count < 32);
        }
        if self.cnt < 0 {
            self.refill();
        }
        bit
    }

    /// AV1 §8.2.3 `read_bool()`.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn read_bool(&mut self) -> bool {
        let mut regs = self.load_regs();
        let bit = regs.step_bool();
        self.store_regs(regs);
        if self.cnt < 0 {
            self.refill();
        }
        bit
    }

    /// AV1 §8.2.5 `read_literal(n)` (`L(n)`).
    #[inline]
    pub(super) fn read_literal(&mut self, n: u32) -> u32 {
        let mut x = 0u32;
        let mut regs = self.load_regs();
        for _ in 0..n {
            x = (x << 1) | u32::from(regs.step_bool());
            if regs.cnt < 0 {
                regs = self.refill_regs(regs);
            }
        }
        self.store_regs(regs);
        x
    }

    /// AV1 §4.10.10 `NS(n)` for `n >= 1`.
    #[inline]
    pub(super) fn read_ns(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let w = floor_log2(n) + 1;
        let m = (1u32 << w) - n;
        let v = self.read_literal(w - 1);
        if v < m {
            return v;
        }
        let extra = u32::from(self.read_bool());
        (v << 1) - m + extra
    }

    /// Reject early once `SymbolMaxBits < -14` (monotonically decreasing, so
    /// §8.2.4 `exit_symbol` can no longer succeed).
    #[inline]
    pub(super) fn check_not_overrun(&self) -> ImgResult<()> {
        if self.eof_bits > 0 && self.max_bits() < -14 {
            Err(ImgError::malformed("AV1 tile entropy stream overrun", None))
        } else {
            Ok(())
        }
    }

    /// AV1 §8.2.4 `exit_symbol()` trailing-bit and overrun conformance check.
    pub(super) fn exit_symbol(&self) -> ImgResult<()> {
        self.check_not_overrun()?;
        let trailing_pos = usize::try_from(self.consumed_bits() - 15)
            .map_err(|_| ImgError::malformed("invalid AV1 tile trailing bit position", None))?;
        let byte_idx = trailing_pos >> 3;
        let bit_off = trailing_pos & 7;
        let &first = self
            .data
            .get(byte_idx)
            .ok_or_else(|| ImgError::malformed("missing AV1 tile trailing bit", None))?;
        let expected_mask = 1u8 << (7 - bit_off);
        let low_mask = expected_mask | (expected_mask - 1);
        if (first & low_mask) != expected_mask {
            return Err(ImgError::malformed("invalid AV1 tile trailing bits", None));
        }
        if self.data[byte_idx + 1..].iter().any(|&b| b != 0) {
            return Err(ImgError::malformed(
                "non-zero AV1 tile trailing padding byte",
                None,
            ));
        }
        Ok(())
    }
}

/// Inverted 4-symbol AV1 CDF packed into one aligned `u64`:
/// `f0` (bits `0..16`), `f1` (`20..36`), `f2` (`40..56`), `count` (`58..64`),
/// where `f_i = 32768 - c_i` and `1 <= c0 <= c1 <= c2 <= 32768`, `count <= 32`.
///
/// The invariant `c0 >= 1` is preserved by `c0 - (c0 >> rate)` (`rate in 5..=7`),
/// ensuring `f0 >> 6 <= 511` and therefore `v0 < range` for all `range >= 32768`.
pub(super) type PackedCdf4 = u64;

const fn pack_cdf4(c: [u16; 5]) -> PackedCdf4 {
    assert!(1 <= c[0] && c[0] <= c[1] && c[1] <= c[2] && c[2] <= 32768 && c[4] <= 32);
    let f0 = (32768 - c[0] as u64) & 0xFFFF;
    let f1 = (32768 - c[1] as u64) & 0xFFFF;
    let f2 = (32768 - c[2] as u64) & 0xFFFF;
    f0 | (f1 << 20) | (f2 << 40) | ((c[4] as u64) << 58)
}

const fn pack_coeff_cdf4_q<const N: usize>(
    src: &[[[[u16; 5]; N]; 2]; 5],
) -> [[[PackedCdf4; N]; 2]; 5] {
    let mut out = [[[0u64; N]; 2]; 5];
    let mut tx = 0;
    while tx < 5 {
        let mut pt = 0;
        while pt < 2 {
            let mut i = 0;
            while i < N {
                out[tx][pt][i] = pack_cdf4(src[tx][pt][i]);
                i += 1;
            }
            pt += 1;
        }
        tx += 1;
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
const fn pack_coeff_cdf4<const N: usize>(
    src: &[[[[[u16; 5]; N]; 2]; 5]; 4],
) -> [[[[PackedCdf4; N]; 2]; 5]; 4] {
    [
        pack_coeff_cdf4_q(&src[0]),
        pack_coeff_cdf4_q(&src[1]),
        pack_coeff_cdf4_q(&src[2]),
        pack_coeff_cdf4_q(&src[3]),
    ]
}

#[cfg(not(target_arch = "wasm32"))]
static PACKED_COEFF_BASE_CDF: [[[[PackedCdf4; 42]; 2]; 5]; 4] =
    pack_coeff_cdf4(&t::DEFAULT_COEFF_BASE_CDF);
#[cfg(not(target_arch = "wasm32"))]
static PACKED_COEFF_BR_CDF: [[[[PackedCdf4; 21]; 2]; 5]; 4] =
    pack_coeff_cdf4(&t::DEFAULT_COEFF_BR_CDF);

#[inline]
fn packed_coeff_base_cdf(q: usize) -> [[[PackedCdf4; 42]; 2]; 5] {
    #[cfg(not(target_arch = "wasm32"))]
    {
        PACKED_COEFF_BASE_CDF[q]
    }
    #[cfg(target_arch = "wasm32")]
    {
        pack_coeff_cdf4_q(&t::default_coeff_base_cdf_q(q))
    }
}

#[inline]
fn packed_coeff_br_cdf(q: usize) -> [[[PackedCdf4; 21]; 2]; 5] {
    #[cfg(not(target_arch = "wasm32"))]
    {
        PACKED_COEFF_BR_CDF[q]
    }
    #[cfg(target_arch = "wasm32")]
    {
        pack_coeff_cdf4_q(&t::default_coeff_br_cdf_q(q))
    }
}

trait ResetCdfCount {
    fn reset_count(&mut self);
}

impl ResetCdfCount for PackedCdf4 {
    #[inline]
    fn reset_count(&mut self) {
        *self &= (1u64 << 58) - 1;
    }
}

impl<const N: usize> ResetCdfCount for [u16; N] {
    #[inline]
    fn reset_count(&mut self) {
        self[N - 1] = 0;
    }
}

impl<T: ResetCdfCount, const N: usize> ResetCdfCount for [T; N] {
    #[inline]
    fn reset_count(&mut self) {
        for item in self {
            item.reset_count();
        }
    }
}

/// Complete AV1 §6.8.2 frame/tile CDF context (all arrays from
/// `init_non_coeff_cdfs` and `init_coeff_cdfs`, ~16 KiB).
///
/// `TileIntraFrameYModeCdf` is intentionally stored separately on tile init
/// because §8.2.2 always resets it to `Default_Intra_Frame_Y_Mode_Cdf`.
#[derive(Clone, Copy)]
pub(super) struct CdfContext {
    pub(super) y_mode: [[u16; 14]; 4],
    pub(super) uv_mode_cfl_not_allowed: [[u16; 14]; 13],
    pub(super) uv_mode_cfl_allowed: [[u16; 15]; 13],
    pub(super) angle_delta: [[u16; 8]; 8],
    pub(super) intrabc: [u16; 3],
    pub(super) partition_w8: [[u16; 5]; 4],
    pub(super) partition_w16: [[u16; 11]; 4],
    pub(super) partition_w32: [[u16; 11]; 4],
    pub(super) partition_w64: [[u16; 11]; 4],
    pub(super) partition_w128: [[u16; 9]; 4],
    pub(super) segment_id: [[u16; 9]; 3],
    pub(super) segment_id_predicted: [[u16; 3]; 3],
    pub(super) tx_8x8: [[u16; 3]; 3],
    pub(super) tx_16x16: [[u16; 4]; 3],
    pub(super) tx_32x32: [[u16; 4]; 3],
    pub(super) tx_64x64: [[u16; 4]; 3],
    pub(super) txfm_split: [[u16; 3]; 21],
    pub(super) filter_intra_mode: [u16; 6],
    pub(super) filter_intra: [[u16; 3]; 22],
    pub(super) interp_filter: [[u16; 4]; 16],
    pub(super) motion_mode: [[u16; 4]; 22],
    pub(super) new_mv: [[u16; 3]; 6],
    pub(super) zero_mv: [[u16; 3]; 2],
    pub(super) ref_mv: [[u16; 3]; 6],
    pub(super) compound_mode: [[u16; 9]; 8],
    pub(super) drl_mode: [[u16; 3]; 3],
    pub(super) is_inter: [[u16; 3]; 4],
    pub(super) comp_mode: [[u16; 3]; 5],
    pub(super) skip_mode: [[u16; 3]; 3],
    pub(super) skip: [[u16; 3]; 3],
    pub(super) comp_ref: [[[u16; 3]; 3]; 3],
    pub(super) comp_bwd_ref: [[[u16; 3]; 2]; 3],
    pub(super) single_ref: [[[u16; 3]; 6]; 3],
    pub(super) mv_joint: [[u16; 5]; 2],
    pub(super) mv_class: [[[u16; 12]; 2]; 2],
    pub(super) mv_class0_bit: [[[u16; 3]; 2]; 2],
    pub(super) mv_fr: [[[u16; 5]; 2]; 2],
    pub(super) mv_class0_fr: [[[[u16; 5]; 2]; 2]; 2],
    pub(super) mv_class0_hp: [[[u16; 3]; 2]; 2],
    pub(super) mv_sign: [[[u16; 3]; 2]; 2],
    pub(super) mv_bit: [[[[u16; 3]; 10]; 2]; 2],
    pub(super) mv_hp: [[[u16; 3]; 2]; 2],
    pub(super) palette_y_mode: [[[u16; 3]; 3]; 7],
    pub(super) palette_uv_mode: [[u16; 3]; 2],
    pub(super) palette_y_size: [[u16; 8]; 7],
    pub(super) palette_uv_size: [[u16; 8]; 7],
    pub(super) palette_size_2_y_color: [[u16; 3]; 5],
    pub(super) palette_size_2_uv_color: [[u16; 3]; 5],
    pub(super) palette_size_3_y_color: [[u16; 4]; 5],
    pub(super) palette_size_3_uv_color: [[u16; 4]; 5],
    pub(super) palette_size_4_y_color: [[u16; 5]; 5],
    pub(super) palette_size_4_uv_color: [[u16; 5]; 5],
    pub(super) palette_size_5_y_color: [[u16; 6]; 5],
    pub(super) palette_size_5_uv_color: [[u16; 6]; 5],
    pub(super) palette_size_6_y_color: [[u16; 7]; 5],
    pub(super) palette_size_6_uv_color: [[u16; 7]; 5],
    pub(super) palette_size_7_y_color: [[u16; 8]; 5],
    pub(super) palette_size_7_uv_color: [[u16; 8]; 5],
    pub(super) palette_size_8_y_color: [[u16; 9]; 5],
    pub(super) palette_size_8_uv_color: [[u16; 9]; 5],
    pub(super) delta_q: [u16; 5],
    pub(super) delta_lf: [u16; 5],
    pub(super) delta_lf_multi: [[u16; 5]; 4],
    pub(super) intra_tx_type_set1: [[[u16; 8]; 13]; 2],
    pub(super) intra_tx_type_set2: [[[u16; 6]; 13]; 3],
    pub(super) inter_tx_type_set1: [[u16; 17]; 2],
    pub(super) inter_tx_type_set2: [u16; 13],
    pub(super) inter_tx_type_set3: [[u16; 3]; 4],
    pub(super) use_obmc: [[u16; 3]; 22],
    pub(super) inter_intra: [[u16; 3]; 3],
    pub(super) comp_ref_type: [[u16; 3]; 5],
    pub(super) cfl_sign: [u16; 9],
    pub(super) uni_comp_ref: [[[u16; 3]; 3]; 3],
    pub(super) wedge_inter_intra: [[u16; 3]; 22],
    pub(super) comp_group_idx: [[u16; 3]; 6],
    pub(super) compound_idx: [[u16; 3]; 6],
    pub(super) compound_type: [[u16; 3]; 22],
    pub(super) inter_intra_mode: [[u16; 5]; 3],
    pub(super) wedge_index: [[u16; 17]; 22],
    pub(super) cfl_alpha: [[u16; 17]; 6],
    pub(super) use_wiener: [u16; 3],
    pub(super) use_sgrproj: [u16; 3],
    pub(super) restoration_type: [u16; 4],
    // Coefficient CDFs (§6.8.2 `init_coeff_cdfs`).
    pub(super) txb_skip: [[[u16; 3]; 13]; 5],
    pub(super) eob_pt_16: [[[u16; 6]; 2]; 2],
    pub(super) eob_pt_32: [[[u16; 7]; 2]; 2],
    pub(super) eob_pt_64: [[[u16; 8]; 2]; 2],
    pub(super) eob_pt_128: [[[u16; 9]; 2]; 2],
    pub(super) eob_pt_256: [[[u16; 10]; 2]; 2],
    pub(super) eob_pt_512: [[u16; 11]; 2],
    pub(super) eob_pt_1024: [[u16; 12]; 2],
    pub(super) eob_extra: [[[[u16; 3]; 9]; 2]; 5],
    pub(super) dc_sign: [[[u16; 3]; 3]; 2],
    pub(super) coeff_base_eob: [[[[u16; 4]; 4]; 2]; 5],
    pub(super) coeff_base: [[[PackedCdf4; 42]; 2]; 5],
    pub(super) coeff_br: [[[PackedCdf4; 21]; 2]; 5],
}

impl CdfContext {
    /// AV1 §6.8.2 `init_non_coeff_cdfs()` + `init_coeff_cdfs()`.
    pub(super) fn new_default(base_q_idx: u8) -> Self {
        let q = coeff_cdf_q_ctx(base_q_idx);
        Self {
            y_mode: t::DEFAULT_Y_MODE_CDF,
            uv_mode_cfl_not_allowed: t::DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF,
            uv_mode_cfl_allowed: t::DEFAULT_UV_MODE_CFL_ALLOWED_CDF,
            angle_delta: t::DEFAULT_ANGLE_DELTA_CDF,
            intrabc: t::DEFAULT_INTRABC_CDF,
            partition_w8: t::DEFAULT_PARTITION_W8_CDF,
            partition_w16: t::DEFAULT_PARTITION_W16_CDF,
            partition_w32: t::DEFAULT_PARTITION_W32_CDF,
            partition_w64: t::DEFAULT_PARTITION_W64_CDF,
            partition_w128: t::DEFAULT_PARTITION_W128_CDF,
            segment_id: t::DEFAULT_SEGMENT_ID_CDF,
            segment_id_predicted: t::DEFAULT_SEGMENT_ID_PREDICTED_CDF,
            tx_8x8: t::DEFAULT_TX_8X8_CDF,
            tx_16x16: t::DEFAULT_TX_16X16_CDF,
            tx_32x32: t::DEFAULT_TX_32X32_CDF,
            tx_64x64: t::DEFAULT_TX_64X64_CDF,
            txfm_split: t::DEFAULT_TXFM_SPLIT_CDF,
            filter_intra_mode: t::DEFAULT_FILTER_INTRA_MODE_CDF,
            filter_intra: t::DEFAULT_FILTER_INTRA_CDF,
            interp_filter: t::DEFAULT_INTERP_FILTER_CDF,
            motion_mode: t::DEFAULT_MOTION_MODE_CDF,
            new_mv: t::DEFAULT_NEW_MV_CDF,
            zero_mv: t::DEFAULT_ZERO_MV_CDF,
            ref_mv: t::DEFAULT_REF_MV_CDF,
            compound_mode: t::DEFAULT_COMPOUND_MODE_CDF,
            drl_mode: t::DEFAULT_DRL_MODE_CDF,
            is_inter: t::DEFAULT_IS_INTER_CDF,
            comp_mode: t::DEFAULT_COMP_MODE_CDF,
            skip_mode: t::DEFAULT_SKIP_MODE_CDF,
            skip: t::DEFAULT_SKIP_CDF,
            comp_ref: t::DEFAULT_COMP_REF_CDF,
            comp_bwd_ref: t::DEFAULT_COMP_BWD_REF_CDF,
            single_ref: t::DEFAULT_SINGLE_REF_CDF,
            mv_joint: [t::DEFAULT_MV_JOINT_CDF; 2],
            mv_class: [t::DEFAULT_MV_CLASS_CDF; 2],
            mv_class0_bit: [[t::DEFAULT_MV_CLASS0_BIT_CDF; 2]; 2],
            mv_fr: [t::DEFAULT_MV_FR_CDF; 2],
            mv_class0_fr: [t::DEFAULT_MV_CLASS0_FR_CDF; 2],
            mv_class0_hp: [[t::DEFAULT_MV_CLASS0_HP_CDF; 2]; 2],
            mv_sign: [[t::DEFAULT_MV_SIGN_CDF; 2]; 2],
            mv_bit: [[t::DEFAULT_MV_BIT_CDF; 2]; 2],
            mv_hp: [[t::DEFAULT_MV_HP_CDF; 2]; 2],
            palette_y_mode: t::DEFAULT_PALETTE_Y_MODE_CDF,
            palette_uv_mode: t::DEFAULT_PALETTE_UV_MODE_CDF,
            palette_y_size: t::DEFAULT_PALETTE_Y_SIZE_CDF,
            palette_uv_size: t::DEFAULT_PALETTE_UV_SIZE_CDF,
            palette_size_2_y_color: t::DEFAULT_PALETTE_SIZE_2_Y_COLOR_CDF,
            palette_size_2_uv_color: t::DEFAULT_PALETTE_SIZE_2_UV_COLOR_CDF,
            palette_size_3_y_color: t::DEFAULT_PALETTE_SIZE_3_Y_COLOR_CDF,
            palette_size_3_uv_color: t::DEFAULT_PALETTE_SIZE_3_UV_COLOR_CDF,
            palette_size_4_y_color: t::DEFAULT_PALETTE_SIZE_4_Y_COLOR_CDF,
            palette_size_4_uv_color: t::DEFAULT_PALETTE_SIZE_4_UV_COLOR_CDF,
            palette_size_5_y_color: t::DEFAULT_PALETTE_SIZE_5_Y_COLOR_CDF,
            palette_size_5_uv_color: t::DEFAULT_PALETTE_SIZE_5_UV_COLOR_CDF,
            palette_size_6_y_color: t::DEFAULT_PALETTE_SIZE_6_Y_COLOR_CDF,
            palette_size_6_uv_color: t::DEFAULT_PALETTE_SIZE_6_UV_COLOR_CDF,
            palette_size_7_y_color: t::DEFAULT_PALETTE_SIZE_7_Y_COLOR_CDF,
            palette_size_7_uv_color: t::DEFAULT_PALETTE_SIZE_7_UV_COLOR_CDF,
            palette_size_8_y_color: t::DEFAULT_PALETTE_SIZE_8_Y_COLOR_CDF,
            palette_size_8_uv_color: t::DEFAULT_PALETTE_SIZE_8_UV_COLOR_CDF,
            delta_q: t::DEFAULT_DELTA_Q_CDF,
            delta_lf: t::DEFAULT_DELTA_LF_CDF,
            delta_lf_multi: [t::DEFAULT_DELTA_LF_CDF; 4],
            intra_tx_type_set1: t::DEFAULT_INTRA_TX_TYPE_SET1_CDF,
            intra_tx_type_set2: t::DEFAULT_INTRA_TX_TYPE_SET2_CDF,
            inter_tx_type_set1: t::DEFAULT_INTER_TX_TYPE_SET1_CDF,
            inter_tx_type_set2: t::DEFAULT_INTER_TX_TYPE_SET2_CDF,
            inter_tx_type_set3: t::DEFAULT_INTER_TX_TYPE_SET3_CDF,
            use_obmc: t::DEFAULT_USE_OBMC_CDF,
            inter_intra: t::DEFAULT_INTER_INTRA_CDF,
            comp_ref_type: t::DEFAULT_COMP_REF_TYPE_CDF,
            cfl_sign: t::DEFAULT_CFL_SIGN_CDF,
            uni_comp_ref: t::DEFAULT_UNI_COMP_REF_CDF,
            wedge_inter_intra: t::DEFAULT_WEDGE_INTER_INTRA_CDF,
            comp_group_idx: t::DEFAULT_COMP_GROUP_IDX_CDF,
            compound_idx: t::DEFAULT_COMPOUND_IDX_CDF,
            compound_type: t::DEFAULT_COMPOUND_TYPE_CDF,
            inter_intra_mode: t::DEFAULT_INTER_INTRA_MODE_CDF,
            wedge_index: t::DEFAULT_WEDGE_INDEX_CDF,
            cfl_alpha: t::DEFAULT_CFL_ALPHA_CDF,
            use_wiener: t::DEFAULT_USE_WIENER_CDF,
            use_sgrproj: t::DEFAULT_USE_SGRPROJ_CDF,
            restoration_type: t::DEFAULT_RESTORATION_TYPE_CDF,
            txb_skip: t::DEFAULT_TXB_SKIP_CDF[q],
            eob_pt_16: t::DEFAULT_EOB_PT_16_CDF[q],
            eob_pt_32: t::DEFAULT_EOB_PT_32_CDF[q],
            eob_pt_64: t::DEFAULT_EOB_PT_64_CDF[q],
            eob_pt_128: t::DEFAULT_EOB_PT_128_CDF[q],
            eob_pt_256: t::DEFAULT_EOB_PT_256_CDF[q],
            eob_pt_512: t::DEFAULT_EOB_PT_512_CDF[q],
            eob_pt_1024: t::DEFAULT_EOB_PT_1024_CDF[q],
            eob_extra: t::DEFAULT_EOB_EXTRA_CDF[q],
            dc_sign: t::DEFAULT_DC_SIGN_CDF[q],
            coeff_base_eob: t::DEFAULT_COEFF_BASE_EOB_CDF[q],
            coeff_base: packed_coeff_base_cdf(q),
            coeff_br: packed_coeff_br_cdf(q),
        }
    }

    /// AV1 §6.8.2 `load_cdfs`: zero the trailing symbol-count entry of every CDF.
    pub(super) fn reset_counts(&mut self) {
        self.y_mode.reset_count();
        self.uv_mode_cfl_not_allowed.reset_count();
        self.uv_mode_cfl_allowed.reset_count();
        self.angle_delta.reset_count();
        self.intrabc.reset_count();
        self.partition_w8.reset_count();
        self.partition_w16.reset_count();
        self.partition_w32.reset_count();
        self.partition_w64.reset_count();
        self.partition_w128.reset_count();
        self.segment_id.reset_count();
        self.segment_id_predicted.reset_count();
        self.tx_8x8.reset_count();
        self.tx_16x16.reset_count();
        self.tx_32x32.reset_count();
        self.tx_64x64.reset_count();
        self.txfm_split.reset_count();
        self.filter_intra_mode.reset_count();
        self.filter_intra.reset_count();
        self.interp_filter.reset_count();
        self.motion_mode.reset_count();
        self.new_mv.reset_count();
        self.zero_mv.reset_count();
        self.ref_mv.reset_count();
        self.compound_mode.reset_count();
        self.drl_mode.reset_count();
        self.is_inter.reset_count();
        self.comp_mode.reset_count();
        self.skip_mode.reset_count();
        self.skip.reset_count();
        self.comp_ref.reset_count();
        self.comp_bwd_ref.reset_count();
        self.single_ref.reset_count();
        self.mv_joint.reset_count();
        self.mv_class.reset_count();
        self.mv_class0_bit.reset_count();
        self.mv_fr.reset_count();
        self.mv_class0_fr.reset_count();
        self.mv_class0_hp.reset_count();
        self.mv_sign.reset_count();
        self.mv_bit.reset_count();
        self.mv_hp.reset_count();
        self.palette_y_mode.reset_count();
        self.palette_uv_mode.reset_count();
        self.palette_y_size.reset_count();
        self.palette_uv_size.reset_count();
        self.palette_size_2_y_color.reset_count();
        self.palette_size_2_uv_color.reset_count();
        self.palette_size_3_y_color.reset_count();
        self.palette_size_3_uv_color.reset_count();
        self.palette_size_4_y_color.reset_count();
        self.palette_size_4_uv_color.reset_count();
        self.palette_size_5_y_color.reset_count();
        self.palette_size_5_uv_color.reset_count();
        self.palette_size_6_y_color.reset_count();
        self.palette_size_6_uv_color.reset_count();
        self.palette_size_7_y_color.reset_count();
        self.palette_size_7_uv_color.reset_count();
        self.palette_size_8_y_color.reset_count();
        self.palette_size_8_uv_color.reset_count();
        self.delta_q.reset_count();
        self.delta_lf.reset_count();
        self.delta_lf_multi.reset_count();
        self.intra_tx_type_set1.reset_count();
        self.intra_tx_type_set2.reset_count();
        self.inter_tx_type_set1.reset_count();
        self.inter_tx_type_set2.reset_count();
        self.inter_tx_type_set3.reset_count();
        self.use_obmc.reset_count();
        self.inter_intra.reset_count();
        self.comp_ref_type.reset_count();
        self.cfl_sign.reset_count();
        self.uni_comp_ref.reset_count();
        self.wedge_inter_intra.reset_count();
        self.comp_group_idx.reset_count();
        self.compound_idx.reset_count();
        self.compound_type.reset_count();
        self.inter_intra_mode.reset_count();
        self.wedge_index.reset_count();
        self.cfl_alpha.reset_count();
        self.use_wiener.reset_count();
        self.use_sgrproj.reset_count();
        self.restoration_type.reset_count();
        self.txb_skip.reset_count();
        self.eob_pt_16.reset_count();
        self.eob_pt_32.reset_count();
        self.eob_pt_64.reset_count();
        self.eob_pt_128.reset_count();
        self.eob_pt_256.reset_count();
        self.eob_pt_512.reset_count();
        self.eob_pt_1024.reset_count();
        self.eob_extra.reset_count();
        self.dc_sign.reset_count();
        self.coeff_base_eob.reset_count();
        self.coeff_base.reset_count();
        self.coeff_br.reset_count();
    }

    #[inline]
    pub(super) fn palette_color_cdf(
        &mut self,
        is_uv: bool,
        palette_size: usize,
        ctx: usize,
    ) -> &mut [u16] {
        if !is_uv {
            match palette_size {
                2 => &mut self.palette_size_2_y_color[ctx],
                3 => &mut self.palette_size_3_y_color[ctx],
                4 => &mut self.palette_size_4_y_color[ctx],
                5 => &mut self.palette_size_5_y_color[ctx],
                6 => &mut self.palette_size_6_y_color[ctx],
                7 => &mut self.palette_size_7_y_color[ctx],
                _ => &mut self.palette_size_8_y_color[ctx],
            }
        } else {
            match palette_size {
                2 => &mut self.palette_size_2_uv_color[ctx],
                3 => &mut self.palette_size_3_uv_color[ctx],
                4 => &mut self.palette_size_4_uv_color[ctx],
                5 => &mut self.palette_size_5_uv_color[ctx],
                6 => &mut self.palette_size_6_uv_color[ctx],
                7 => &mut self.palette_size_7_uv_color[ctx],
                _ => &mut self.palette_size_8_uv_color[ctx],
            }
        }
    }
}
