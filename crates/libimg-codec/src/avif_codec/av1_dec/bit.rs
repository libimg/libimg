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

/// AV1 §8.2 multi-symbol range decoder.
pub(super) struct SymbolDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    value: u32,
    range: u32,
    max_bits: i64,
    disable_cdf_update: bool,
}

impl<'a> SymbolDecoder<'a> {
    /// AV1 §8.2.2 `init_symbol(sz)`.
    pub(super) fn new(data: &'a [u8], disable_cdf_update: bool) -> ImgResult<Self> {
        if data.is_empty() {
            return Err(ImgError::malformed("empty AV1 tile payload", None));
        }
        let total_bits = (data.len() as i64).saturating_mul(8);
        let num_bits = total_bits.min(15) as u32;
        let mut dec = Self {
            data,
            bit_pos: 0,
            value: 0,
            range: CDF_PROB_TOP,
            max_bits: total_bits - 15,
            disable_cdf_update,
        };
        let buf = dec.read_bits_fast(num_bits);
        let padded = buf << (15 - num_bits);
        dec.value = (CDF_PROB_TOP - 1) ^ padded;
        Ok(dec)
    }

    /// Read `n` (`0 <= n <= 15`) bits known to be available in `self.data`.
    #[inline]
    fn read_bits_fast(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let val = if byte_idx + 4 <= self.data.len() {
            let d = &self.data[byte_idx..byte_idx + 4];
            let w = u32::from_be_bytes([d[0], d[1], d[2], d[3]]);
            (w << bit_off) >> (32 - n)
        } else {
            let mut w = 0u32;
            for k in 0..3 {
                if let Some(&b) = self.data.get(byte_idx + k) {
                    w |= u32::from(b) << (24 - k * 8);
                }
            }
            (w << bit_off) >> (32 - n)
        };
        self.bit_pos += n as usize;
        val
    }

    #[inline(always)]
    fn renorm(&mut self, prev: u32, cur: u32) {
        let new_range = prev - cur;
        self.value -= cur;
        let bits = new_range.leading_zeros() - 16;
        if bits > 0 {
            self.range = new_range << bits;
            let bits_i = i64::from(bits);
            let byte_idx = self.bit_pos >> 3;
            let padded = if self.max_bits >= bits_i && byte_idx + 4 <= self.data.len() {
                let bit_off = self.bit_pos & 7;
                let d = &self.data[byte_idx..byte_idx + 4];
                let w = u32::from_be_bytes([d[0], d[1], d[2], d[3]]);
                self.bit_pos += bits as usize;
                (w << bit_off) >> (32 - bits)
            } else if self.max_bits >= bits_i {
                self.read_bits_fast(bits)
            } else if self.max_bits > 0 {
                let nb = self.max_bits as u32;
                self.read_bits_fast(nb) << (bits - nb)
            } else {
                0
            };
            self.value = padded ^ (((self.value + 1) << bits) - 1);
            self.max_bits -= bits_i;
        } else {
            self.range = new_range;
        }
    }

    /// AV1 §8.2.6 `read_symbol(cdf)` without CDF adaptation.
    #[inline]
    pub(super) fn read_symbol_no_update(&mut self, cdf: &[u16]) -> usize {
        let n = cdf.len() - 1;
        let r = self.range >> 8;
        let mut cur = self.range;
        let mut sym = 0usize;
        let prev;
        loop {
            let p = cur;
            if sym + 1 == n {
                prev = p;
                cur = 0;
                break;
            }
            let f = CDF_PROB_TOP - u32::from(cdf[sym]);
            cur = ((r * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((n - sym - 1) as u32);
            if self.value >= cur {
                prev = p;
                break;
            }
            sym += 1;
        }
        self.renorm(prev, cur);
        sym
    }

    /// AV1 §8.2.6 `read_symbol(cdf)` with CDF adaptation when enabled.
    #[inline]
    pub(super) fn read_symbol(&mut self, cdf: &mut [u16]) -> usize {
        let sym = self.read_symbol_no_update(cdf);
        if !self.disable_cdf_update {
            update_cdf(cdf, sym);
        }
        sym
    }

    /// Fast path for 2-symbol adaptive CDF (`[p0, 32768, count]`).
    #[inline]
    pub(super) fn read_bin(&mut self, cdf: &mut [u16; 3]) -> bool {
        let r = self.range >> 8;
        let f = CDF_PROB_TOP - u32::from(cdf[0]);
        let split = ((r * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
        let sym = if self.value >= split {
            self.renorm(self.range, split);
            0usize
        } else {
            self.renorm(split, 0);
            1usize
        };
        if !self.disable_cdf_update {
            let count = cdf[2];
            let rate = 4 + u32::from(count > 15) + u32::from(count > 31);
            let cur = u32::from(cdf[0]);
            cdf[0] = if sym == 0 {
                (cur + ((CDF_PROB_TOP - cur) >> rate)) as u16
            } else {
                (cur - (cur >> rate)) as u16
            };
            cdf[2] = count + u16::from(count < 32);
        }
        sym != 0
    }

    /// AV1 §8.2.3 `read_bool()`.
    #[inline]
    pub(super) fn read_bool(&mut self) -> bool {
        let r = self.range >> 8;
        // f = 32768 - 16384 = 16384; f >> 6 = 256; (r * 256) >> 1 = r << 7.
        let split = (r << 7) + EC_MIN_PROB;
        if self.value >= split {
            self.renorm(self.range, split);
            false
        } else {
            self.renorm(split, 0);
            true
        }
    }

    /// AV1 §8.2.5 `read_literal(n)` (`L(n)`).
    #[inline]
    pub(super) fn read_literal(&mut self, n: u32) -> u32 {
        let mut x = 0u32;
        for _ in 0..n {
            x = (x << 1) | u32::from(self.read_bool());
        }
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
        if self.max_bits < -14 {
            Err(ImgError::malformed("AV1 tile entropy stream overrun", None))
        } else {
            Ok(())
        }
    }

    /// AV1 §8.2.4 `exit_symbol()` trailing-bit and overrun conformance check.
    pub(super) fn exit_symbol(&self) -> ImgResult<()> {
        self.check_not_overrun()?;
        let back = 15i64.min(self.max_bits + 15) as usize;
        let trailing_pos = self
            .bit_pos
            .checked_sub(back)
            .ok_or_else(|| ImgError::malformed("invalid AV1 tile trailing bit position", None))?;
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

trait ResetCdfCount {
    fn reset_count(&mut self);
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
    pub(super) coeff_base: [[[[u16; 5]; 42]; 2]; 5],
    pub(super) coeff_br: [[[[u16; 5]; 21]; 2]; 5],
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
            coeff_base: t::DEFAULT_COEFF_BASE_CDF[q],
            coeff_br: t::DEFAULT_COEFF_BR_CDF[q],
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
