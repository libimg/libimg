use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget, WASM32_MAX_LIVE_BYTES};

use crate::rep::RepKind;

/// Strict clean-first eviction priority tiers (`specs/architecture.md` §2.3 item 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EvictionTier {
    /// Tier 0: stale non-authoritative replica (`r != auth_rep && view_epoch < auth_epoch`).
    StaleNonAuthoritative = 0,
    /// Tier 1: clean secondary replica (`r != auth_rep && view_epoch == auth_epoch`).
    CleanSecondaryReplica = 1,
    /// Tier 2: unmodified source-backed authoritative tile (`auth_epoch == 1 && source.is_some()`).
    UnmodifiedSourceBacked = 2,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct EvictCandidate {
    pub(crate) store_id: u64,
    pub(crate) tile_idx: usize,
    pub(crate) rep: RepKind,
    pub(crate) tier: EvictionTier,
    pub(crate) last_access: u64,
}

pub(crate) trait PoolTarget: Send + Sync {
    fn store_id(&self) -> u64;
    fn collect_eviction_candidates(&self, out: &mut Vec<EvictCandidate>);
    fn try_evict_entry(&self, tile_idx: usize, rep: RepKind, expected_tier: EvictionTier) -> u64;
}

/// Watermarked clean-first 4-tier LRU memory pool enforcing [`ResourceBudget::max_live_bytes`]
/// (and `< 4 GiB` clamping on `wasm32`).
#[derive(Debug)]
pub struct StorePool {
    soft_watermark: u64,
    hard_budget: u64,
    budget: ResourceBudget,
    live_bytes: AtomicU64,
    peak_live_bytes: AtomicU64,
    total_bytes_allocated: AtomicU64,
    access_clock: AtomicU64,
    eviction_count: AtomicU64,
    bytes_evicted: AtomicU64,
    evict_lock: Mutex<()>,
    targets: Mutex<Vec<Weak<dyn PoolTarget>>>,
}

impl StorePool {
    /// Create a [`StorePool`] from a [`ResourceBudget`], automatically applying the `< 4 GiB`
    /// `wasm32` clamp when compiled for `wasm32` targets.
    pub fn from_budget(budget: ResourceBudget) -> ImgResult<Arc<Self>> {
        budget.validate()?;
        #[cfg(target_arch = "wasm32")]
        let budget = budget.clamped_for_wasm32();
        let hard_budget = budget.max_live_bytes;
        let soft_watermark = (hard_budget.saturating_mul(3) / 4).max(1);
        Ok(Arc::new(Self {
            soft_watermark,
            hard_budget,
            budget,
            live_bytes: AtomicU64::new(0),
            peak_live_bytes: AtomicU64::new(0),
            total_bytes_allocated: AtomicU64::new(0),
            access_clock: AtomicU64::new(1),
            eviction_count: AtomicU64::new(0),
            bytes_evicted: AtomicU64::new(0),
            evict_lock: Mutex::new(()),
            targets: Mutex::new(Vec::new()),
        }))
    }

    /// Create a [`StorePool`] with explicit `soft_watermark` and `hard_budget`.
    pub fn with_watermarks(soft_watermark: u64, hard_budget: u64) -> ImgResult<Arc<Self>> {
        let (soft, hard) = Self::apply_platform_clamp(soft_watermark, hard_budget);
        if hard == 0 {
            return Err(ImgError::malformed(
                "StorePool hard_budget must be strictly positive",
                None,
            ));
        }
        if soft == 0 || soft > hard {
            return Err(ImgError::malformed_bounds(
                "StorePool soft_watermark must be in 1..=hard_budget",
                None,
                hard,
                soft,
            ));
        }
        let mut budget = ResourceBudget::default();
        budget.max_live_bytes = hard;
        budget.max_total_bytes = budget.max_total_bytes.max(hard);
        #[cfg(target_arch = "wasm32")]
        {
            budget = budget.clamped_for_wasm32();
        }
        Ok(Arc::new(Self {
            soft_watermark: soft,
            hard_budget: hard,
            budget,
            live_bytes: AtomicU64::new(0),
            peak_live_bytes: AtomicU64::new(0),
            total_bytes_allocated: AtomicU64::new(0),
            access_clock: AtomicU64::new(1),
            eviction_count: AtomicU64::new(0),
            bytes_evicted: AtomicU64::new(0),
            evict_lock: Mutex::new(()),
            targets: Mutex::new(Vec::new()),
        }))
    }

    /// Clamp `(soft_watermark, hard_budget)` strictly below `4 GiB` using [`WASM32_MAX_LIVE_BYTES`].
    #[inline]
    pub fn clamp_watermarks_for_wasm32(soft_watermark: u64, hard_budget: u64) -> (u64, u64) {
        let hard = hard_budget.min(WASM32_MAX_LIVE_BYTES);
        let soft = soft_watermark.min(hard);
        (soft, hard)
    }

    #[inline]
    fn apply_platform_clamp(soft_watermark: u64, hard_budget: u64) -> (u64, u64) {
        #[cfg(target_arch = "wasm32")]
        {
            Self::clamp_watermarks_for_wasm32(soft_watermark, hard_budget)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            (soft_watermark, hard_budget)
        }
    }

    #[inline]
    pub fn soft_watermark(&self) -> u64 {
        self.soft_watermark
    }

    #[inline]
    pub fn hard_budget(&self) -> u64 {
        self.hard_budget
    }

    #[inline]
    pub fn budget(&self) -> &ResourceBudget {
        &self.budget
    }

    #[inline]
    pub fn live_bytes(&self) -> u64 {
        self.live_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn peak_live_bytes(&self) -> u64 {
        self.peak_live_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn total_bytes_allocated(&self) -> u64 {
        self.total_bytes_allocated.load(Ordering::Acquire)
    }

    #[inline]
    pub fn eviction_count(&self) -> u64 {
        self.eviction_count.load(Ordering::Acquire)
    }

    #[inline]
    pub fn bytes_evicted(&self) -> u64 {
        self.bytes_evicted.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn next_access_tick(&self) -> u64 {
        self.access_clock.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) fn register_target(&self, target: Weak<dyn PoolTarget>) {
        let mut guard = self.targets.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| w.strong_count() > 0);
        guard.push(target);
    }

    /// Reserve `bytes` in the pool without triggering eviction (used by speculative idle sync).
    /// Returns `Ok(true)` if reserved under `cap_bytes`, `Ok(false)` if `cap_bytes` would be exceeded.
    pub(crate) fn try_reserve_without_eviction(&self, bytes: u64, cap_bytes: u64) -> bool {
        if bytes == 0 {
            return true;
        }
        let effective_cap = cap_bytes.min(self.hard_budget);
        let mut cur = self.live_bytes.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return false;
            };
            if next > effective_cap {
                return false;
            }
            match self.live_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak_live_bytes.fetch_max(next, Ordering::Relaxed);
                    self.total_bytes_allocated
                        .fetch_add(bytes, Ordering::Relaxed);
                    return true;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Reserve `bytes` for a foreground tile allocation, evicting strictly in Tier 0 -> 1 -> 2 order
    /// when `live_bytes + bytes > hard_budget`, and failing closed with
    /// [`ImgError::BudgetExceeded`] (`BudgetKind::LiveBytes`) if dirty authoritative tiles exceed `hard_budget`.
    pub(crate) fn reserve(&self, bytes: u64) -> ImgResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.hard_budget {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.hard_budget,
                bytes,
            ));
        }
        if usize::try_from(bytes).is_err() {
            return Err(ImgError::overflow("pool_reserve_usize", Some(bytes), None));
        }

        // Fast path: under soft_watermark.
        let mut cur = self.live_bytes.load(Ordering::Acquire);
        while let Some(next) = cur.checked_add(bytes) {
            if next > self.soft_watermark {
                break;
            }
            match self.live_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak_live_bytes.fetch_max(next, Ordering::Relaxed);
                    self.total_bytes_allocated
                        .fetch_add(bytes, Ordering::Relaxed);
                    return Ok(());
                }
                Err(actual) => cur = actual,
            }
        }

        // Slow path: serialize eviction checks under evict_lock.
        let _evict_guard = self.evict_lock.lock().unwrap_or_else(|e| e.into_inner());

        // Opportunistically drain Tier 0 stale non-authoritative tiles when crossing soft_watermark.
        if let Some(projected) = self.live_bytes.load(Ordering::Acquire).checked_add(bytes)
            && projected > self.soft_watermark
        {
            let target_live = self.soft_watermark.saturating_sub(bytes);
            self.evict_up_to_tier(target_live, EvictionTier::StaleNonAuthoritative);
        }

        // Strictly enforce hard_budget across Tiers 0 -> 1 -> 2, and commit atomically via CAS
        // so concurrent fast-path reservations cannot push live_bytes past hard_budget.
        loop {
            let cur_live = self.live_bytes.load(Ordering::Acquire);
            let projected = cur_live.checked_add(bytes).ok_or_else(|| {
                ImgError::overflow("pool_reserve_projected", Some(cur_live), Some(bytes))
            })?;
            if projected > self.hard_budget {
                let target_live = self.hard_budget.saturating_sub(bytes);
                self.evict_up_to_tier(target_live, EvictionTier::UnmodifiedSourceBacked);
                let after_evict = self.live_bytes.load(Ordering::Acquire);
                let after_proj = after_evict.checked_add(bytes).ok_or_else(|| {
                    ImgError::overflow("pool_reserve_after_evict", Some(after_evict), Some(bytes))
                })?;
                if after_proj > self.hard_budget {
                    return Err(ImgError::budget_exceeded(
                        BudgetKind::LiveBytes,
                        self.hard_budget,
                        after_proj,
                    ));
                }
                if self
                    .live_bytes
                    .compare_exchange_weak(
                        after_evict,
                        after_proj,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    self.peak_live_bytes
                        .fetch_max(after_proj, Ordering::Relaxed);
                    self.total_bytes_allocated
                        .fetch_add(bytes, Ordering::Relaxed);
                    return Ok(());
                }
            } else if self
                .live_bytes
                .compare_exchange_weak(cur_live, projected, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.peak_live_bytes.fetch_max(projected, Ordering::Relaxed);
                self.total_bytes_allocated
                    .fetch_add(bytes, Ordering::Relaxed);
                return Ok(());
            }
        }
    }

    /// Release `bytes` back to the pool.
    #[inline]
    pub(crate) fn release(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut cur = self.live_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.live_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Trim evictable tiles (Tiers 0 -> 1 -> 2) down to `soft_watermark`, returning bytes freed.
    pub fn trim_to_soft_watermark(&self) -> u64 {
        let _evict_guard = self.evict_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.evict_up_to_tier(self.soft_watermark, EvictionTier::UnmodifiedSourceBacked)
    }

    fn evict_up_to_tier(&self, target_live: u64, max_tier: EvictionTier) -> u64 {
        if self.live_bytes.load(Ordering::Acquire) <= target_live {
            return 0;
        }
        let targets: Vec<Arc<dyn PoolTarget>> = {
            let mut guard = self.targets.lock().unwrap_or_else(|e| e.into_inner());
            let mut alive = Vec::with_capacity(guard.len());
            guard.retain(|weak| {
                if let Some(arc) = weak.upgrade() {
                    alive.push(arc);
                    true
                } else {
                    false
                }
            });
            alive
        };

        let mut candidates = Vec::new();
        for t in &targets {
            t.collect_eviction_candidates(&mut candidates);
        }
        candidates.retain(|c| c.tier <= max_tier);
        candidates.sort_by_key(|c| (c.tier, c.last_access));

        let mut total_freed = 0u64;
        for cand in candidates {
            if self.live_bytes.load(Ordering::Acquire) <= target_live {
                break;
            }
            if let Some(target) = targets.iter().find(|t| t.store_id() == cand.store_id) {
                let freed = target.try_evict_entry(cand.tile_idx, cand.rep, cand.tier);
                if freed > 0 {
                    self.release(freed);
                    self.eviction_count.fetch_add(1, Ordering::Relaxed);
                    self.bytes_evicted.fetch_add(freed, Ordering::Relaxed);
                    total_freed = total_freed.saturating_add(freed);
                }
            }
        }
        total_freed
    }
}
