//! Shared AV1 v1.0.0-errata1 helpers and cumulative [`LiveBudget`] allocation
//! tracker reused by `av1_enc`, `av1_dec`, and the ISOBMFF muxer.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

use super::av1_tables;

pub(in crate::avif_codec) const EC_PROB_SHIFT: u32 = 6;
pub(in crate::avif_codec) const EC_MIN_PROB: u32 = 4;
pub(in crate::avif_codec) const CDF_PROB_TOP: u32 = 1 << 15;

/// Cumulative live and total heap-allocation tracker guarding every AV1
/// encoder, decoder, and ISOBMFF muxer allocation with
/// [`ResourceBudget::check_alloc_bytes`] and `max_total_bytes` prior to
/// `Vec::try_reserve_exact`.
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

    /// Construct a tracker seeded with already-held live and cumulative bytes
    /// (e.g. persistent reference frames held across `avis` samples).
    pub(in crate::avif_codec) fn with_initial(
        budget: &'a ResourceBudget,
        live: u64,
        total: u64,
    ) -> ImgResult<Self> {
        if live > 0 {
            budget.check_alloc_bytes(live)?;
        }
        if total > budget.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                budget.max_total_bytes,
                total,
            ));
        }
        Ok(Self {
            budget,
            live,
            total,
        })
    }

    #[inline]
    pub(in crate::avif_codec) fn budget(&self) -> &'a ResourceBudget {
        self.budget
    }

    #[inline]
    pub(in crate::avif_codec) fn total(&self) -> u64 {
        self.total
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(in crate::avif_codec) fn live(&self) -> u64 {
        self.live
    }

    /// Merge a completed parallel worker's retained live capacity and cumulative
    /// allocations into this tracker after verifying both budget caps.
    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::avif_codec) fn merge_worker(
        &mut self,
        kept_live: u64,
        worker_total: u64,
    ) -> ImgResult<()> {
        let next_live = self.live.checked_add(kept_live).ok_or_else(|| {
            ImgError::overflow("avif_live_bytes", Some(self.live), Some(kept_live))
        })?;
        self.budget.check_alloc_bytes(next_live)?;
        let next_total = self.total.checked_add(worker_total).ok_or_else(|| {
            ImgError::overflow("avif_total_bytes", Some(self.total), Some(worker_total))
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
        let next_live = self
            .live
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow("avif_live_bytes", Some(self.live), Some(bytes)))?;
        self.budget.check_alloc_bytes(next_live)?;
        let next_total = self
            .total
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow("avif_total_bytes", Some(self.total), Some(bytes)))?;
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
            .ok_or_else(|| ImgError::overflow("avif_alloc", Some(cap as u64), Some(elem)))?;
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
        v.resize(len, val);
        Ok(v)
    }

    /// Clone a `Copy` slice into a freshly budget-accounted `Vec<T>`.
    pub(in crate::avif_codec) fn clone_slice<T: Copy>(&mut self, src: &[T]) -> ImgResult<Vec<T>> {
        let mut v = self.alloc_vec(src.len())?;
        v.extend_from_slice(src);
        Ok(v)
    }

    /// Clone a byte slice into a freshly budget-accounted `Vec<u8>`.
    pub(in crate::avif_codec) fn clone_bytes(&mut self, src: &[u8]) -> ImgResult<Vec<u8>> {
        self.clone_slice(src)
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
            ImgError::overflow("avif_grow", Some(spare as u64), Some(grow as u64))
        })?;
        let bytes = (grow as u64).checked_mul(elem as u64).ok_or_else(|| {
            ImgError::overflow("avif_grow_bytes", Some(grow as u64), Some(elem as u64))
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

/// AV1 §8.2.6 CDF adaptation step (`cdf.len() == N + 1`, `N >= 2`).
#[inline]
pub(in crate::avif_codec) fn update_cdf(cdf: &mut [u16], sym: usize) {
    let n = cdf.len() - 1;
    let count = cdf[n];
    let rate = 4 + u32::from(count.min(32) >> 4) + u32::from(n >= 4);
    let (lo, hi) = cdf[..n - 1].split_at_mut(sym.min(n - 1));
    for entry in lo {
        let cur = u32::from(*entry);
        *entry = (cur - (cur >> rate)) as u16;
    }
    for entry in hi {
        let cur = u32::from(*entry);
        *entry = (cur + ((CDF_PROB_TOP - cur) >> rate)) as u16;
    }
    cdf[n] = count + u16::from(count < 32);
}

/// AV1 §6.8.2 `init_coeff_cdfs` quantizer context index (`0..=3`).
#[inline]
pub(in crate::avif_codec) const fn coeff_cdf_q_ctx(base_q_idx: u8) -> usize {
    if base_q_idx <= 20 {
        0
    } else if base_q_idx <= 60 {
        1
    } else if base_q_idx <= 120 {
        2
    } else {
        3
    }
}

/// AV1 §4.7 `Round2(x, n)` for `i32`.
#[inline]
pub(in crate::avif_codec) const fn round2_i32(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1i32 << (n - 1))) >> n
    }
}

/// AV1 §4.7 `Round2(x, n)` for `i64`.
#[inline]
pub(in crate::avif_codec) const fn round2_i64_wide(x: i64, n: u32) -> i64 {
    if n == 0 {
        x
    } else {
        (x + (1i64 << (n - 1))) >> n
    }
}

/// AV1 §4.7 `Round2Signed(x, n)` for `i32` (computed in `i64` to avoid overflow).
#[inline]
pub(in crate::avif_codec) const fn round2_signed(x: i32, n: u32) -> i32 {
    if x >= 0 {
        round2_i64_wide(x as i64, n) as i32
    } else {
        -(round2_i64_wide(-(x as i64), n) as i32)
    }
}

/// AV1 §4.7 `Round2Signed(x, n)` for `i64`.
#[inline]
pub(in crate::avif_codec) const fn round2_signed_i64(x: i64, n: u32) -> i64 {
    if x >= 0 {
        round2_i64_wide(x, n)
    } else {
        -round2_i64_wide(-x, n)
    }
}

/// AV1 §4.7 `Clip1(x)` for a given `bit_depth` (`8`, `10`, or `12`).
#[inline]
pub(in crate::avif_codec) const fn clip1(x: i32, bit_depth: u8) -> u16 {
    let max_v = (1i32 << bit_depth) - 1;
    if x < 0 {
        0
    } else if x > max_v {
        max_v as u16
    } else {
        x as u16
    }
}

/// AV1 §4.7 `FloorLog2(x)` for `x >= 1`.
#[inline]
pub(in crate::avif_codec) const fn floor_log2(x: u32) -> u32 {
    31 - x.leading_zeros()
}

/// AV1 §4.7 `CeilLog2(x)` for `x >= 0`.
#[inline]
pub(in crate::avif_codec) const fn ceil_log2(x: u32) -> u32 {
    if x < 2 {
        0
    } else {
        32 - (x - 1).leading_zeros()
    }
}

/// Full 256-entry `cos128` table built from `COS128_LOOKUP` for branchless lookup.
const COS128_FULL: [i16; 256] = {
    let mut t = [0i16; 256];
    let mut a2 = 0usize;
    while a2 < 256 {
        let v = if a2 <= 64 {
            av1_tables::COS128_LOOKUP[a2]
        } else if a2 <= 128 {
            -av1_tables::COS128_LOOKUP[128 - a2]
        } else if a2 <= 192 {
            -av1_tables::COS128_LOOKUP[a2 - 128]
        } else {
            av1_tables::COS128_LOOKUP[256 - a2]
        };
        t[a2] = v as i16;
        a2 += 1;
    }
    t
};

/// 6-bit bit-reversal table for `brev(num_bits <= 6, x)`.
const BREV6: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        t[i] = (i as u8).reverse_bits() >> 2;
        i += 1;
    }
    t
};

/// AV1 §7.13.2.1 `cos128(angle)`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(in crate::avif_codec) const fn cos128(angle: i32) -> i64 {
    COS128_FULL[(angle & 255) as usize] as i64
}

/// AV1 §7.13.2.1 `sin128(angle)`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(in crate::avif_codec) const fn sin128(angle: i32) -> i64 {
    COS128_FULL[((angle - 64) & 255) as usize] as i64
}

/// AV1 §7.13.2.1 `brev(num_bits, x)`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(in crate::avif_codec) const fn brev(num_bits: usize, x: usize) -> usize {
    if num_bits <= 6 {
        (BREV6[x & 63] >> (6 - num_bits)) as usize
    } else {
        x.reverse_bits() >> (usize::BITS as usize - num_bits)
    }
}

/// AV1 §9.2 smooth-predictor weights for `log2_n` in `2..=6`.
#[inline]
pub(in crate::avif_codec) fn smooth_weights(log2_n: usize) -> &'static [u8] {
    match log2_n {
        2 => &av1_tables::SM_WEIGHTS_TX_4X4,
        3 => &av1_tables::SM_WEIGHTS_TX_8X8,
        4 => &av1_tables::SM_WEIGHTS_TX_16X16,
        5 => &av1_tables::SM_WEIGHTS_TX_32X32,
        _ => &av1_tables::SM_WEIGHTS_TX_64X64,
    }
}
