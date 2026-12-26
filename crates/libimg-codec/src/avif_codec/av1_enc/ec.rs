//! Budget-checked allocation tracker and AV1 §8.2 multi-symbol adaptive-CDF
//! range encoder, plus per-tile CDF state (`TileCdfs`).

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

use super::tables;

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;
const CDF_PROB_TOP: u32 = 1 << 15;

/// Cumulative live and total heap-allocation tracker guarding every encoder
/// and ISOBMFF muxer allocation with [`ResourceBudget::check_alloc_bytes`]
/// and `max_total_bytes` prior to `Vec::try_reserve_exact`.
pub(in crate::avif_codec) struct LiveBudget<'a> {
    budget: &'a ResourceBudget,
    live: u64,
    total: u64,
}

impl<'a> LiveBudget<'a> {
    pub(in crate::avif_codec) fn new(budget: &'a ResourceBudget) -> Self {
        Self {
            budget,
            live: 0,
            total: 0,
        }
    }

    #[inline]
    pub(in crate::avif_codec) fn remaining(&self) -> u64 {
        let rem_live = self.budget.max_live_bytes.saturating_sub(self.live);
        let rem_total = self.budget.max_total_bytes.saturating_sub(self.total);
        rem_live.min(rem_total)
    }

    #[inline]
    pub(in crate::avif_codec) fn reserve(&mut self, bytes: u64) -> ImgResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        let next_live = self.live.checked_add(bytes).ok_or_else(|| {
            ImgError::overflow("avif_enc_live_bytes", Some(self.live), Some(bytes))
        })?;
        self.budget.check_alloc_bytes(next_live)?;
        let next_total = self.total.checked_add(bytes).ok_or_else(|| {
            ImgError::overflow("avif_enc_total_bytes", Some(self.total), Some(bytes))
        })?;
        if next_total > self.budget.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                self.budget.max_total_bytes,
                next_total,
            ));
        }
        self.live = next_live;
        self.total = next_total;
        Ok(())
    }

    #[inline]
    pub(in crate::avif_codec) fn release(&mut self, bytes: u64) {
        self.live = self.live.saturating_sub(bytes);
    }

    #[inline]
    pub(in crate::avif_codec) fn release_vec<T>(&mut self, v: Vec<T>) {
        let bytes = (v.capacity() as u64).saturating_mul(size_of::<T>() as u64);
        drop(v);
        self.release(bytes);
    }

    #[cold]
    fn oom_error(&self, extra: u64) -> ImgError {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            self.budget.max_live_bytes,
            self.live.saturating_add(extra),
        )
    }

    /// Allocate an empty `Vec<T>` with exact capacity `cap` accounted in `self`.
    pub(in crate::avif_codec) fn alloc_vec<T>(&mut self, cap: usize) -> ImgResult<Vec<T>> {
        let mut v = Vec::new();
        if cap == 0 {
            return Ok(v);
        }
        let elem = size_of::<T>() as u64;
        let bytes = (cap as u64)
            .checked_mul(elem)
            .ok_or_else(|| ImgError::overflow("avif_enc_alloc", Some(cap as u64), Some(elem)))?;
        self.reserve(bytes)?;
        if v.try_reserve_exact(cap).is_err() {
            self.release(bytes);
            return Err(self.oom_error(bytes));
        }
        Ok(v)
    }

    /// Allocate a `Vec<T>` of length `len` filled with `val`.
    pub(in crate::avif_codec) fn alloc_filled<T: Copy>(
        &mut self,
        len: usize,
        val: T,
    ) -> ImgResult<Vec<T>> {
        let mut v = self.alloc_vec(len)?;
        v.extend(std::iter::repeat_n(val, len));
        Ok(v)
    }

    /// Clone a byte slice into a freshly budget-accounted `Vec<u8>`.
    pub(in crate::avif_codec) fn clone_bytes(&mut self, src: &[u8]) -> ImgResult<Vec<u8>> {
        let mut v = self.alloc_vec(src.len())?;
        v.extend_from_slice(src);
        Ok(v)
    }

    /// Ensure `v` has room for at least `additional` more elements, growing
    /// geometrically (capped to remaining budget when at least `additional` fits).
    pub(in crate::avif_codec) fn ensure_capacity<T>(
        &mut self,
        v: &mut Vec<T>,
        additional: usize,
    ) -> ImgResult<()> {
        let spare = v.capacity().saturating_sub(v.len());
        if spare >= additional {
            return Ok(());
        }
        let elem = size_of::<T>();
        if elem == 0 {
            return v
                .try_reserve_exact(additional)
                .map_err(|_| self.oom_error(0));
        }
        let min_grow = additional - spare;
        let cur_cap = v.capacity();
        let desired_grow = min_grow.max(cur_cap.max(64));
        let max_fit = usize::try_from(self.remaining() / (elem as u64)).unwrap_or(usize::MAX);
        let grow = if max_fit >= min_grow {
            desired_grow.min(max_fit)
        } else {
            min_grow
        };
        let req_additional = spare.checked_add(grow).ok_or_else(|| {
            ImgError::overflow("avif_enc_grow", Some(spare as u64), Some(grow as u64))
        })?;
        let bytes = (grow as u64).checked_mul(elem as u64).ok_or_else(|| {
            ImgError::overflow("avif_enc_grow_bytes", Some(grow as u64), Some(elem as u64))
        })?;
        self.reserve(bytes)?;
        if v.try_reserve_exact(req_additional).is_err() {
            self.release(bytes);
            return Err(self.oom_error(bytes));
        }
        Ok(())
    }

    /// Append `bytes` to `v` after ensuring budget-checked capacity.
    pub(in crate::avif_codec) fn push_slice(
        &mut self,
        v: &mut Vec<u8>,
        bytes: &[u8],
    ) -> ImgResult<()> {
        self.ensure_capacity(v, bytes.len())?;
        v.extend_from_slice(bytes);
        Ok(())
    }

    /// Append a single element to `v` after ensuring budget-checked capacity.
    pub(in crate::avif_codec) fn push_item<T>(&mut self, v: &mut Vec<T>, item: T) -> ImgResult<()> {
        self.ensure_capacity(v, 1)?;
        v.push(item);
        Ok(())
    }
}

/// AV1 §8.2 multi-symbol range encoder with exact `exit_symbol` (§8.2.4)
/// trailing-bit termination.
///
/// Invariant after `K` total renormalization bits (where `W` is the first
/// `K + 15` bits of the zero-padded output bitstream):
/// `SymbolValue = (low_total + rng - 1) - W`, `32768 <= rng <= 65535`, and
/// `low_total <= W < low_total + rng <= 2^(K + 15)`.
///
/// Bytes are flushed only while `cnt >= 9` so at least 16 bits remain in `low`
/// below the emitted byte boundary; because `rng < 2^16`, `low + rng < 2^(16 + cnt)`
/// and any carry into the pending byte is strictly `0` or `1`.
pub(super) struct SymbolEncoder {
    low: u64,
    rng: u32,
    cnt: u32,
    buf: Vec<u8>,
    rem: i16,
    ext: usize,
}

impl SymbolEncoder {
    pub(super) fn new(initial_cap: usize, budget: &mut LiveBudget<'_>) -> ImgResult<Self> {
        let cap = if initial_cap == 0 {
            0
        } else {
            let max_fit = usize::try_from(budget.remaining()).unwrap_or(usize::MAX);
            initial_cap.min(max_fit)
        };
        let buf = budget.alloc_vec(cap)?;
        Ok(Self {
            low: 0,
            rng: CDF_PROB_TOP,
            cnt: 0,
            buf,
            rem: -1,
            ext: 0,
        })
    }

    #[inline]
    fn emit_byte(&mut self, b: u32, budget: &mut LiveBudget<'_>) -> ImgResult<()> {
        if b == 0xFF {
            if self.rem < 0 {
                // First byte cannot receive a carry since W < 2^(K + 15).
                budget.push_item(&mut self.buf, 0xFF)?;
            } else {
                self.ext = self
                    .ext
                    .checked_add(1)
                    .ok_or_else(|| ImgError::overflow("av1_ec_ext", None, None))?;
                // Account for pending 0xFF run proactively against output capacity.
                if self.ext > 64 {
                    budget.ensure_capacity(&mut self.buf, self.ext.saturating_add(2))?;
                }
            }
        } else {
            let carry = b >> 8;
            if self.rem >= 0 {
                let need = self
                    .ext
                    .checked_add(1)
                    .ok_or_else(|| ImgError::overflow("av1_ec_flush", None, None))?;
                budget.ensure_capacity(&mut self.buf, need)?;
                let flushed = (self.rem as u32) + carry;
                debug_assert!(flushed <= 0xFF);
                self.buf.push(flushed as u8);
                if self.ext > 0 {
                    let fill = if carry != 0 { 0x00 } else { 0xFF };
                    self.buf.extend(std::iter::repeat_n(fill, self.ext));
                    self.ext = 0;
                }
            } else {
                debug_assert_eq!(carry, 0);
            }
            self.rem = (b & 0xFF) as i16;
        }
        Ok(())
    }

    #[inline]
    fn flush_bytes(&mut self, budget: &mut LiveBudget<'_>) -> ImgResult<()> {
        while self.cnt >= 9 {
            self.cnt -= 8;
            let shift = 15 + self.cnt;
            let b = (self.low >> shift) as u32;
            self.low &= (1u64 << shift) - 1;
            self.emit_byte(b, budget)?;
        }
        Ok(())
    }

    #[inline]
    fn encode_interval(
        &mut self,
        prev: u32,
        cur: u32,
        budget: &mut LiveBudget<'_>,
    ) -> ImgResult<()> {
        debug_assert!(prev <= self.rng && cur < prev);
        self.low += u64::from(self.rng - prev);
        let new_rng = prev - cur;
        let floor_log2 = 31 - new_rng.leading_zeros();
        let bits = 15 - floor_log2;
        self.rng = new_rng << bits;
        self.low <<= bits;
        self.cnt += bits;
        if self.cnt >= 9 {
            self.flush_bytes(budget)?;
        }
        Ok(())
    }

    /// Encode `sym` (`0..N`) using `cdf` (length `N + 1`) without updating `cdf`.
    #[inline]
    pub(super) fn write_symbol_no_update(
        &mut self,
        cdf: &[u16],
        sym: usize,
        budget: &mut LiveBudget<'_>,
    ) -> ImgResult<()> {
        let n = cdf.len() - 1;
        debug_assert!(sym < n && n >= 2 && cdf[n - 1] == CDF_PROB_TOP as u16);
        let r8 = self.rng >> 8;
        let prev = if sym == 0 {
            self.rng
        } else {
            let fp = CDF_PROB_TOP - u32::from(cdf[sym - 1]);
            ((r8 * (fp >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB * ((n - sym) as u32)
        };
        let cur = if sym + 1 == n {
            0
        } else {
            let fc = CDF_PROB_TOP - u32::from(cdf[sym]);
            ((r8 * (fc >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((n - sym - 1) as u32)
        };
        self.encode_interval(prev, cur, budget)
    }

    /// Encode `sym` (`0..N`) using `cdf` (length `N + 1`) and adapt `cdf` per AV1 §8.2.6.
    #[inline]
    pub(super) fn write_symbol(
        &mut self,
        cdf: &mut [u16],
        sym: usize,
        budget: &mut LiveBudget<'_>,
    ) -> ImgResult<()> {
        self.write_symbol_no_update(cdf, sym, budget)?;
        update_cdf(cdf, sym);
        Ok(())
    }

    /// Encode a single equiprobable literal bit `L(1)` per AV1 §8.2.3 (`read_bool`).
    #[inline]
    pub(super) fn write_bool(&mut self, bit: bool, budget: &mut LiveBudget<'_>) -> ImgResult<()> {
        // cdf = [16384, 32768, 0], N = 2 -> f = 16384, f >> 6 = 256, (r8 * 256) >> 1 = r8 << 7.
        let split = ((self.rng >> 8) << 7) + EC_MIN_PROB;
        if bit {
            self.encode_interval(split, 0, budget)
        } else {
            self.encode_interval(self.rng, split, budget)
        }
    }

    /// Finalize the tile bitstream with the §8.2.4 trailing `1` bit at bit
    /// position `K` followed by zero-padding to the next byte boundary.
    pub(super) fn finish(mut self, budget: &mut LiveBudget<'_>) -> ImgResult<Vec<u8>> {
        // Choose W = (top_K << 15) + 16384 in [low_total, low_total + 32767] ⊂ [low_total, low_total + rng).
        let top_rem = ((self.low + 16_383) >> 15) as u32;
        if self.cnt == 8 {
            self.emit_byte(top_rem, budget)?;
            self.emit_byte(0x80, budget)?;
        } else {
            let final_byte = (top_rem << (8 - self.cnt)) | (1u32 << (7 - self.cnt));
            self.emit_byte(final_byte, budget)?;
        }
        if self.rem >= 0 {
            let need = self
                .ext
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("av1_ec_finish", None, None))?;
            budget.ensure_capacity(&mut self.buf, need)?;
            self.buf.push(self.rem as u8);
            if self.ext > 0 {
                self.buf.extend(std::iter::repeat_n(0xFF, self.ext));
            }
        }
        Ok(self.buf)
    }

    /// Release the internal buffer on an error path.
    pub(super) fn into_buf(self) -> Vec<u8> {
        self.buf
    }
}

#[inline]
fn update_cdf(cdf: &mut [u16], sym: usize) {
    let n = cdf.len() - 1;
    let count = cdf[n];
    let log2_n = 31 - (n as u32).leading_zeros();
    let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + log2_n.min(2);
    for (i, entry) in cdf[..n - 1].iter_mut().enumerate() {
        let cur = u32::from(*entry);
        if i < sym {
            *entry = (cur - (cur >> rate)) as u16;
        } else {
            *entry = (cur + ((CDF_PROB_TOP - cur) >> rate)) as u16;
        }
    }
    cdf[n] = count + u16::from(count < 32);
}

/// Per-tile adaptive CDF arrays (AV1 §6.8.2 `init_non_coeff_cdfs` / `init_coeff_cdfs`
/// and §8.2.2 `init_symbol`).
pub(super) struct TileCdfs {
    pub(super) intra_frame_y_mode: [[[u16; 14]; 5]; 5],
    pub(super) uv_mode_cfl_not_allowed: [[u16; 14]; 13],
    pub(super) uv_mode_cfl_allowed: [[u16; 15]; 13],
    pub(super) angle_delta: [[u16; 8]; 2],
    pub(super) partition_w8: [[u16; 5]; 4],
    pub(super) partition_w16: [[u16; 11]; 4],
    pub(super) partition_w32: [[u16; 11]; 4],
    pub(super) partition_w64: [[u16; 11]; 4],
    pub(super) skip: [[u16; 3]; 3],
    pub(super) intra_tx_type_set2: [[[u16; 6]; 13]; 3],
    pub(super) cfl_sign: [u16; 9],
    pub(super) cfl_alpha: [[u16; 17]; 6],
    pub(super) txb_skip: [[[u16; 3]; 13]; 4],
    pub(super) eob_pt_16: [[u16; 6]; 2],
    pub(super) eob_pt_64: [[u16; 8]; 2],
    pub(super) eob_pt_256: [[u16; 10]; 2],
    pub(super) eob_pt_1024: [[u16; 12]; 2],
    pub(super) eob_extra: [[[[u16; 3]; 9]; 2]; 4],
    pub(super) dc_sign: [[[u16; 3]; 3]; 2],
    pub(super) coeff_base_eob: [[[[u16; 4]; 4]; 2]; 4],
    pub(super) coeff_base: [[[[u16; 5]; 26]; 2]; 4],
    pub(super) coeff_br: [[[[u16; 5]; 21]; 2]; 4],
}

impl TileCdfs {
    pub(super) fn new(base_q_idx: u8) -> Self {
        // AV1 §6.8.2 `init_coeff_cdfs`.
        let q_ctx = if base_q_idx <= 20 {
            0
        } else if base_q_idx <= 60 {
            1
        } else if base_q_idx <= 120 {
            2
        } else {
            3
        };
        Self {
            intra_frame_y_mode: tables::DEFAULT_INTRA_FRAME_Y_MODE_CDF,
            uv_mode_cfl_not_allowed: tables::DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF,
            uv_mode_cfl_allowed: tables::DEFAULT_UV_MODE_CFL_ALLOWED_CDF,
            angle_delta: tables::DEFAULT_ANGLE_DELTA_CDF,
            partition_w8: tables::DEFAULT_PARTITION_W8_CDF,
            partition_w16: tables::DEFAULT_PARTITION_W16_CDF,
            partition_w32: tables::DEFAULT_PARTITION_W32_CDF,
            partition_w64: tables::DEFAULT_PARTITION_W64_CDF,
            skip: tables::DEFAULT_SKIP_CDF,
            intra_tx_type_set2: tables::DEFAULT_INTRA_TX_TYPE_SET2_CDF,
            cfl_sign: tables::DEFAULT_CFL_SIGN_CDF,
            cfl_alpha: tables::DEFAULT_CFL_ALPHA_CDF,
            txb_skip: tables::DEFAULT_TXB_SKIP_CDF[q_ctx],
            eob_pt_16: tables::DEFAULT_EOB_PT_16_CDF[q_ctx],
            eob_pt_64: tables::DEFAULT_EOB_PT_64_CDF[q_ctx],
            eob_pt_256: tables::DEFAULT_EOB_PT_256_CDF[q_ctx],
            eob_pt_1024: tables::DEFAULT_EOB_PT_1024_CDF[q_ctx],
            eob_extra: tables::DEFAULT_EOB_EXTRA_CDF[q_ctx],
            dc_sign: tables::DEFAULT_DC_SIGN_CDF[q_ctx],
            coeff_base_eob: tables::DEFAULT_COEFF_BASE_EOB_CDF[q_ctx],
            coeff_base: tables::DEFAULT_COEFF_BASE_CDF[q_ctx],
            coeff_br: tables::DEFAULT_COEFF_BR_CDF[q_ctx],
        }
    }
}
