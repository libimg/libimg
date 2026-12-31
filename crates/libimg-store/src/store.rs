use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use libimg_core::{ImageSpec, ImgError, ImgResult, ResourceBudget, TileGridSpec};

use crate::idle_sync::{FgGuard, IdleStepReport, IdleSyncPolicy, MonotonicClock};
use crate::pool::{EvictCandidate, EvictionTier, PoolTarget, StorePool};
use crate::rep::{
    ConvertOutcome, RepKind, RepMask, convert_tile_interruptible, expected_sample_count,
};
use crate::telemetry::{AtomicStoreTelemetry, StoreTelemetry};
use crate::tile::{MipDamage, TileCoord, TileData, TileMeta, TilePayload};

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

/// Lazy source loader for unmodified Tier-A/B source-backed tiles (`auth_epoch == 1`).
pub trait TileSource: Send + Sync {
    fn load_tile(&self, coord: TileCoord) -> ImgResult<(RepKind, TileData)>;
}

/// Closure adapter implementing [`TileSource`].
pub struct FnTileSource<F>(pub F);

impl<F> std::fmt::Debug for FnTileSource<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("FnTileSource").finish()
    }
}

impl<F> TileSource for FnTileSource<F>
where
    F: Fn(TileCoord) -> ImgResult<(RepKind, TileData)> + Send + Sync,
{
    fn load_tile(&self, coord: TileCoord) -> ImgResult<(RepKind, TileData)> {
        (self.0)(coord)
    }
}

struct ImageStoreInner {
    store_id: u64,
    spec: ImageSpec,
    grid: TileGridSpec,
    cols: u32,
    rows: u32,
    tiles: Vec<TileMeta>,
    pool: Arc<StorePool>,
    source: Option<Arc<dyn TileSource>>,
    telemetry: AtomicStoreTelemetry,
    fg_in_flight: AtomicUsize,
    clock: MonotonicClock,
    last_fg_ns: AtomicU64,
    idle_policy: Mutex<IdleSyncPolicy>,
    recent_read_reps: AtomicU8,
    hinted_reps: AtomicU8,
    idle_cursor: AtomicUsize,
}

impl std::fmt::Debug for ImageStoreInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageStoreInner")
            .field("store_id", &self.store_id)
            .field("spec", &self.spec)
            .field("grid", &self.grid)
            .field("cols", &self.cols)
            .field("rows", &self.rows)
            .field("has_source", &self.source.is_some())
            .finish()
    }
}

impl Drop for ImageStoreInner {
    fn drop(&mut self) {
        let mut released = 0u64;
        for tile in &mut self.tiles {
            for slot in &mut tile.slots {
                let guard = slot.get_mut().unwrap_or_else(|e| e.into_inner());
                if let Some(payload) = guard.take() {
                    released = released.saturating_add(payload.bytes);
                }
            }
        }
        if released > 0 {
            self.pool.release(released);
        }
    }
}

impl PoolTarget for ImageStoreInner {
    fn store_id(&self) -> u64 {
        self.store_id
    }

    fn collect_eviction_candidates(&self, out: &mut Vec<EvictCandidate>) {
        let has_source = self.source.is_some();
        for (tile_idx, tile) in self.tiles.iter().enumerate() {
            let mask = tile.present_mask.load(Ordering::Acquire);
            if mask == 0 {
                continue;
            }
            let auth_e = tile.auth_epoch.load(Ordering::Acquire);
            let auth_r = RepKind::from_u8(tile.auth_rep.load(Ordering::Acquire));

            for rep in RepKind::ALL {
                if (mask & rep.bit()) == 0 {
                    continue;
                }
                let Ok(guard) = tile.slots[rep.index()].try_lock() else {
                    continue;
                };
                let Some(payload) = guard.as_ref() else {
                    continue;
                };
                let tier = if Some(rep) != auth_r {
                    if payload.epoch < auth_e {
                        EvictionTier::StaleNonAuthoritative
                    } else {
                        EvictionTier::CleanSecondaryReplica
                    }
                } else if auth_e == 1 && has_source {
                    EvictionTier::UnmodifiedSourceBacked
                } else {
                    // Dirty authoritative or unbacked authoritative tile: never evict.
                    continue;
                };
                let last_access = tile.slot_last_access[rep.index()].load(Ordering::Relaxed);
                out.push(EvictCandidate {
                    store_id: self.store_id,
                    tile_idx,
                    rep,
                    tier,
                    last_access,
                });
            }
        }
    }

    fn try_evict_entry(&self, tile_idx: usize, rep: RepKind, expected_tier: EvictionTier) -> u64 {
        let Some(tile) = self.tiles.get(tile_idx) else {
            return 0;
        };
        // Non-blocking: if a foreground writer holds write_guard, skip this tile.
        let Ok(_wg) = tile.write_guard.try_lock() else {
            return 0;
        };
        let Ok(mut slot_guard) = tile.slots[rep.index()].try_lock() else {
            return 0;
        };
        let auth_e = tile.auth_epoch.load(Ordering::Acquire);
        let auth_r = RepKind::from_u8(tile.auth_rep.load(Ordering::Acquire));
        let Some(payload) = slot_guard.as_ref() else {
            return 0;
        };
        let actual_tier = if Some(rep) != auth_r {
            if payload.epoch < auth_e {
                EvictionTier::StaleNonAuthoritative
            } else {
                EvictionTier::CleanSecondaryReplica
            }
        } else if auth_e == 1 && self.source.is_some() {
            EvictionTier::UnmodifiedSourceBacked
        } else {
            return 0;
        };
        if actual_tier != expected_tier {
            return 0;
        }
        let freed = payload.bytes;
        *slot_guard = None;
        tile.view_epoch[rep.index()].store(0, Ordering::Release);
        tile.clear_present(rep);
        tile.slot_idle_unread[rep.index()].store(false, Ordering::Release);
        self.telemetry.record_eviction(freed);
        freed
    }
}

/// Multi-representation 64-bit tile-epoch image store (`specs/architecture.md` §2.3).
#[derive(Debug, Clone)]
pub struct ImageStore {
    inner: Arc<ImageStoreInner>,
}

impl ImageStore {
    /// Create a new [`ImageStore`] backed by a dedicated [`StorePool`] derived from `budget`.
    pub fn new(spec: ImageSpec, budget: ResourceBudget) -> ImgResult<Self> {
        let pool = StorePool::from_budget(budget)?;
        Self::with_pool(spec, pool)
    }

    /// Create a new [`ImageStore`] sharing an existing [`StorePool`].
    pub fn with_pool(spec: ImageSpec, pool: Arc<StorePool>) -> ImgResult<Self> {
        Self::build(spec, pool, None)
    }

    /// Create a source-backed [`ImageStore`] whose unmodified tiles (`auth_epoch == 1`) can be
    /// evicted under Tier 2 and reloaded lazily from `source`.
    pub fn with_source(
        spec: ImageSpec,
        pool: Arc<StorePool>,
        source: Arc<dyn TileSource>,
    ) -> ImgResult<Self> {
        Self::build(spec, pool, Some(source))
    }

    fn build(
        spec: ImageSpec,
        pool: Arc<StorePool>,
        source: Option<Arc<dyn TileSource>>,
    ) -> ImgResult<Self> {
        spec.format.validate()?;
        pool.budget().check_dimensions(spec.width, spec.height)?;
        pool.budget().check_frames(spec.frame_count)?;
        let _ = spec.buffer_bytes_u64()?;

        let grid = spec.tile_grid.unwrap_or_default();
        let (cols, rows) = grid.grid_dims(spec.width, spec.height)?;
        let tile_count_u64 = grid.tile_count(spec.width, spec.height)?;
        pool.budget().check_tile_count(tile_count_u64)?;
        let tile_count = usize::try_from(tile_count_u64).map_err(|_| {
            ImgError::overflow("store_tile_count_usize", Some(tile_count_u64), None)
        })?;

        let mut tiles = Vec::with_capacity(tile_count);
        for ty in 0..rows {
            for tx in 0..cols {
                let coord = TileCoord::new(tx, ty);
                let (_, _, tw, th) = coord.pixel_rect(&spec, &grid)?;
                tiles.push(TileMeta::new(tw, th));
            }
        }

        let inner = Arc::new(ImageStoreInner {
            store_id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
            spec,
            grid,
            cols,
            rows,
            tiles,
            pool: Arc::clone(&pool),
            source,
            telemetry: AtomicStoreTelemetry::new(),
            fg_in_flight: AtomicUsize::new(0),
            clock: MonotonicClock::new(),
            last_fg_ns: AtomicU64::new(0),
            idle_policy: Mutex::new(IdleSyncPolicy::Off),
            recent_read_reps: AtomicU8::new(0),
            hinted_reps: AtomicU8::new(0),
            idle_cursor: AtomicUsize::new(0),
        });
        let target: Arc<dyn PoolTarget> = Arc::clone(&inner) as Arc<dyn PoolTarget>;
        pool.register_target(Arc::downgrade(&target));
        Ok(Self { inner })
    }

    #[inline]
    pub fn spec(&self) -> &ImageSpec {
        &self.inner.spec
    }

    #[inline]
    pub fn grid(&self) -> TileGridSpec {
        self.inner.grid
    }

    #[inline]
    pub fn grid_dims(&self) -> (u32, u32) {
        (self.inner.cols, self.inner.rows)
    }

    #[inline]
    pub fn tile_count(&self) -> usize {
        self.inner.tiles.len()
    }

    #[inline]
    pub fn pool(&self) -> &Arc<StorePool> {
        &self.inner.pool
    }

    #[inline]
    pub fn telemetry(&self) -> StoreTelemetry {
        self.inner.telemetry.snapshot()
    }

    #[inline]
    pub fn reset_telemetry(&self) {
        self.inner.telemetry.reset();
    }

    pub fn idle_policy(&self) -> IdleSyncPolicy {
        *self
            .inner
            .idle_policy
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_idle_policy(&self, policy: IdleSyncPolicy) -> ImgResult<()> {
        policy.validate()?;
        *self
            .inner
            .idle_policy
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = policy;
        Ok(())
    }

    /// Hint that `rep` is expected to be read soon (prioritized by idle sync).
    pub fn hint_prepare(&self, rep: RepKind) -> ImgResult<()> {
        rep.validate_for_spec(&self.inner.spec)?;
        self.inner.hinted_reps.fetch_or(rep.bit(), Ordering::AcqRel);
        Ok(())
    }

    /// Enter a foreground activity guard; while active, idle sync yields immediately.
    pub fn enter_fg(&self) -> FgGuard<'_> {
        FgGuard::enter(
            &self.inner.fg_in_flight,
            &self.inner.clock,
            &self.inner.last_fg_ns,
            &self.inner.telemetry,
        )
    }

    /// Advance the monotonic idle clock (helpful for deterministic tests and cooperative WebWorkers).
    pub fn advance_idle_clock_ms(&self, ms: u64) {
        self.inner.clock.advance_ns(ms.saturating_mul(1_000_000));
    }

    pub fn auth_epoch(&self, coord: TileCoord) -> ImgResult<u64> {
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        Ok(self.inner.tiles[idx].auth_epoch.load(Ordering::Acquire))
    }

    pub fn auth_rep(&self, coord: TileCoord) -> ImgResult<Option<RepKind>> {
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        Ok(RepKind::from_u8(
            self.inner.tiles[idx].auth_rep.load(Ordering::Acquire),
        ))
    }

    pub fn view_epoch(&self, rep: RepKind, coord: TileCoord) -> ImgResult<u64> {
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        Ok(self.inner.tiles[idx].view_epoch[rep.index()].load(Ordering::Acquire))
    }

    pub fn present_mask(&self, coord: TileCoord) -> ImgResult<RepMask> {
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        Ok(RepMask::from_bits(
            self.inner.tiles[idx].present_mask.load(Ordering::Acquire),
        ))
    }

    pub fn mip_damage(&self, coord: TileCoord) -> ImgResult<u64> {
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        Ok(self.inner.tiles[idx].mip_damage.load(Ordering::Acquire))
    }

    pub fn is_resident(&self, rep: RepKind, coord: TileCoord) -> ImgResult<bool> {
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        let guard = self.inner.tiles[idx].slots[rep.index()]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Ok(guard.is_some())
    }

    /// Seed an unmodified initial tile at `auth_epoch = 1` (fails if already initialized).
    pub fn seed_source_tile(
        &self,
        rep: RepKind,
        coord: TileCoord,
        data: TileData,
    ) -> ImgResult<u64> {
        if rep == RepKind::Pyramid {
            return Err(ImgError::unsupported(
                "cannot seed derived Pyramid representation",
                None,
            ));
        }
        rep.validate_for_spec(&self.inner.spec)?;
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        let tile = &self.inner.tiles[idx];
        let channels = self.inner.spec.format.channel_count();
        let expected = expected_sample_count(rep, tile.tile_w, tile.tile_h, channels)?;
        data.validate(self.inner.spec.format.sample_type, expected)?;

        let _fg = self.enter_fg();
        let new_bytes = data.byte_len_u64()?;
        let _wg = tile.write_guard.lock().unwrap_or_else(|e| e.into_inner());
        if tile.auth_epoch.load(Ordering::Acquire) != 0 {
            return Err(ImgError::malformed(
                format!("tile ({}, {}) already initialized", coord.tx, coord.ty),
                None,
            ));
        }
        self.inner.pool.reserve(new_bytes)?;
        let displaced = {
            let mut slot = tile.slots[rep.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = slot
                .replace(TilePayload {
                    epoch: 1,
                    data,
                    bytes: new_bytes,
                })
                .map_or(0, |p| p.bytes);
            tile.slot_last_access[rep.index()]
                .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
            tile.slot_idle_unread[rep.index()].store(false, Ordering::Release);
            tile.set_present(rep);
            tile.view_epoch[rep.index()].store(1, Ordering::Release);
            prev
        };
        if displaced > 0 {
            self.inner.pool.release(displaced);
        }
        {
            let _pyr_guard = tile.slots[RepKind::Pyramid.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            tile.auth_rep.store(rep as u8, Ordering::Release);
            tile.mip_damage.store(MipDamage::ALL, Ordering::Release);
            tile.auth_epoch.store(1, Ordering::Release);
        }
        self.inner.telemetry.record_bytes_copied(new_bytes);
        Ok(1)
    }

    /// Read `coord` in representation `rep`, lazily converting from `auth_rep` if missing or stale.
    pub fn read_tile(&self, rep: RepKind, coord: TileCoord) -> ImgResult<TileData> {
        rep.validate_for_spec(&self.inner.spec)?;
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        let tile = &self.inner.tiles[idx];
        let channels = self.inner.spec.format.channel_count();

        let _fg = self.enter_fg();
        self.inner
            .recent_read_reps
            .fetch_or(rep.bit(), Ordering::AcqRel);

        loop {
            let auth_e = tile.auth_epoch.load(Ordering::Acquire);
            if auth_e > 0 {
                let view_e = tile.view_epoch[rep.index()].load(Ordering::Acquire);
                if view_e == auth_e {
                    let slot_guard = tile.slots[rep.index()]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(payload) = slot_guard.as_ref()
                        && payload.epoch == auth_e
                    {
                        tile.slot_last_access[rep.index()]
                            .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
                        if tile.slot_idle_unread[rep.index()].swap(false, Ordering::AcqRel) {
                            self.inner
                                .telemetry
                                .record_idle_tile_consumed(payload.bytes);
                        }
                        self.inner.telemetry.record_cache_hit();
                        return Ok(payload.data.clone());
                    }
                }
            }

            self.inner.telemetry.record_cache_miss();

            // Ensure authoritative source tile is loaded in memory.
            let (cur_auth_e, cur_auth_r, auth_data) =
                self.ensure_authoritative_loaded(tile, coord)?;

            if cur_auth_r == rep {
                tile.slot_last_access[rep.index()]
                    .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
                return Ok(auth_data);
            }

            let converted = match convert_tile_interruptible(
                cur_auth_r,
                rep,
                &auth_data,
                tile.tile_w,
                tile.tile_h,
                channels,
                &|| false,
            )? {
                ConvertOutcome::Converted(data) => data,
                ConvertOutcome::Aborted => {
                    unreachable!("foreground read does not abort conversion")
                }
            };

            let new_bytes = converted.byte_len_u64()?;
            self.inner.pool.reserve(new_bytes)?;

            let mut slot_guard = tile.slots[rep.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let live_auth_e = tile.auth_epoch.load(Ordering::Acquire);
            if live_auth_e != cur_auth_e {
                // Concurrent write invalidated this conversion; release reservation and retry.
                drop(slot_guard);
                self.inner.pool.release(new_bytes);
                continue;
            }
            if let Some(existing) = slot_guard.as_ref()
                && existing.epoch == cur_auth_e
            {
                let cloned = existing.data.clone();
                let existing_bytes = existing.bytes;
                tile.slot_last_access[rep.index()]
                    .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
                if tile.slot_idle_unread[rep.index()].swap(false, Ordering::AcqRel) {
                    self.inner
                        .telemetry
                        .record_idle_tile_consumed(existing_bytes);
                }
                drop(slot_guard);
                self.inner.pool.release(new_bytes);
                return Ok(cloned);
            }

            let old_bytes = slot_guard
                .replace(TilePayload {
                    epoch: cur_auth_e,
                    data: converted.clone(),
                    bytes: new_bytes,
                })
                .map_or(0, |p| p.bytes);

            tile.view_epoch[rep.index()].store(cur_auth_e, Ordering::Release);
            tile.set_present(rep);
            tile.slot_last_access[rep.index()]
                .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
            tile.slot_idle_unread[rep.index()].store(false, Ordering::Release);
            if rep == RepKind::Pyramid {
                tile.mip_damage.store(0, Ordering::Release);
            }
            let prev_conv =
                tile.slot_last_converted_epoch[rep.index()].swap(cur_auth_e, Ordering::AcqRel);
            drop(slot_guard);

            if old_bytes > 0 {
                self.inner.pool.release(old_bytes);
            }

            let redundant = if prev_conv >= cur_auth_e {
                new_bytes
            } else {
                0
            };
            self.inner
                .telemetry
                .record_fg_conversion(new_bytes, redundant);
            return Ok(converted);
        }
    }

    fn ensure_authoritative_loaded(
        &self,
        tile: &TileMeta,
        coord: TileCoord,
    ) -> ImgResult<(u64, RepKind, TileData)> {
        let auth_e = tile.auth_epoch.load(Ordering::Acquire);
        if auth_e > 0
            && let Some(auth_r) = RepKind::from_u8(tile.auth_rep.load(Ordering::Acquire))
        {
            let guard = tile.slots[auth_r.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(payload) = guard.as_ref()
                && payload.epoch == auth_e
            {
                tile.slot_last_access[auth_r.index()]
                    .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
                return Ok((auth_e, auth_r, payload.data.clone()));
            }
        }

        let _wg = tile.write_guard.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_authoritative_loaded_locked(tile, coord)
    }

    fn ensure_authoritative_loaded_locked(
        &self,
        tile: &TileMeta,
        coord: TileCoord,
    ) -> ImgResult<(u64, RepKind, TileData)> {
        let auth_e = tile.auth_epoch.load(Ordering::Acquire);
        if auth_e > 0
            && let Some(auth_r) = RepKind::from_u8(tile.auth_rep.load(Ordering::Acquire))
        {
            let guard = tile.slots[auth_r.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(payload) = guard.as_ref()
                && payload.epoch == auth_e
            {
                tile.slot_last_access[auth_r.index()]
                    .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
                return Ok((auth_e, auth_r, payload.data.clone()));
            }
        }

        let Some(src) = self.inner.source.as_ref() else {
            return Err(ImgError::malformed(
                format!(
                    "tile ({}, {}) is uninitialized and store has no TileSource",
                    coord.tx, coord.ty
                ),
                None,
            ));
        };

        let (src_rep, src_data) = src.load_tile(coord)?;
        if src_rep == RepKind::Pyramid {
            return Err(ImgError::unsupported(
                "TileSource cannot return derived Pyramid representation",
                None,
            ));
        }
        src_rep.validate_for_spec(&self.inner.spec)?;
        let channels = self.inner.spec.format.channel_count();
        let expected = expected_sample_count(src_rep, tile.tile_w, tile.tile_h, channels)?;
        src_data.validate(self.inner.spec.format.sample_type, expected)?;

        let bytes = src_data.byte_len_u64()?;
        self.inner.pool.reserve(bytes)?;

        let displaced = {
            let mut slot = tile.slots[src_rep.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = slot
                .replace(TilePayload {
                    epoch: 1,
                    data: src_data.clone(),
                    bytes,
                })
                .map_or(0, |p| p.bytes);
            tile.slot_last_access[src_rep.index()]
                .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
            tile.slot_idle_unread[src_rep.index()].store(false, Ordering::Release);
            tile.set_present(src_rep);
            tile.view_epoch[src_rep.index()].store(1, Ordering::Release);
            prev
        };
        if displaced > 0 {
            self.inner.pool.release(displaced);
        }
        {
            let pyr_guard = tile.slots[RepKind::Pyramid.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let pyr_still_clean = pyr_guard.as_ref().is_some_and(|p| p.epoch == 1)
                && tile.view_epoch[RepKind::Pyramid.index()].load(Ordering::Acquire) == 1;
            tile.auth_rep.store(src_rep as u8, Ordering::Release);
            if !pyr_still_clean {
                tile.mip_damage.store(MipDamage::ALL, Ordering::Release);
            }
            tile.auth_epoch.store(1, Ordering::Release);
        }
        self.inner.telemetry.record_bytes_copied(bytes);
        Ok((1, src_rep, src_data))
    }

    /// Write a full replacement tile in `rep`, marking `rep` authoritative, bumping `auth_epoch`,
    /// and setting `mip_damage`. Other cached views require zero touches or copies.
    pub fn write_tile(&self, rep: RepKind, coord: TileCoord, data: TileData) -> ImgResult<u64> {
        if rep == RepKind::Pyramid {
            return Err(ImgError::unsupported(
                "cannot write directly to derived Pyramid representation",
                None,
            ));
        }
        rep.validate_for_spec(&self.inner.spec)?;
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        let tile = &self.inner.tiles[idx];
        let channels = self.inner.spec.format.channel_count();
        let expected = expected_sample_count(rep, tile.tile_w, tile.tile_h, channels)?;
        data.validate(self.inner.spec.format.sample_type, expected)?;

        let _fg = self.enter_fg();
        let new_bytes = data.byte_len_u64()?;
        let _wg = tile.write_guard.lock().unwrap_or_else(|e| e.into_inner());

        let existing_bytes = {
            let guard = tile.slots[rep.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|p| p.bytes).unwrap_or(0)
        };
        let reserved = new_bytes.saturating_sub(existing_bytes);
        if reserved > 0 {
            self.inner.pool.reserve(reserved)?;
        }

        let prev_e = tile.auth_epoch.load(Ordering::Acquire);
        let next_e = prev_e
            .max(1)
            .checked_add(1)
            .ok_or_else(|| ImgError::overflow("auth_epoch", Some(prev_e), Some(1)))?;

        let displaced = {
            let mut slot = tile.slots[rep.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = slot
                .replace(TilePayload {
                    epoch: next_e,
                    data,
                    bytes: new_bytes,
                })
                .map_or(0, |p| p.bytes);
            tile.slot_last_access[rep.index()]
                .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
            tile.slot_idle_unread[rep.index()].store(false, Ordering::Release);
            tile.set_present(rep);
            tile.view_epoch[rep.index()].store(next_e, Ordering::Release);
            prev
        };
        let release_bytes = displaced.saturating_add(reserved).saturating_sub(new_bytes);
        if release_bytes > 0 {
            self.inner.pool.release(release_bytes);
        }

        {
            let _pyr_guard = tile.slots[RepKind::Pyramid.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            tile.auth_rep.store(rep as u8, Ordering::Release);
            tile.mip_damage.store(MipDamage::ALL, Ordering::Release);
            tile.auth_epoch.store(next_e, Ordering::Release);
        }
        self.inner.telemetry.record_bytes_copied(new_bytes);
        Ok(next_e)
    }

    /// Copy-on-write partial mutation of a tile in `rep`, lazily refreshing `rep` from `auth_rep`
    /// if missing/stale and recording sub-tile `mip_damage` for `local_rect` `(rx, ry, rw, rh)`.
    pub fn mutate_tile_region<F>(
        &self,
        rep: RepKind,
        coord: TileCoord,
        local_rect: (u32, u32, u32, u32),
        mutator: F,
    ) -> ImgResult<u64>
    where
        F: FnOnce(&TileData, u32, u32) -> ImgResult<TileData>,
    {
        if rep == RepKind::Pyramid {
            return Err(ImgError::unsupported(
                "cannot mutate derived Pyramid representation",
                None,
            ));
        }
        rep.validate_for_spec(&self.inner.spec)?;
        let idx = coord.linear_index(self.inner.cols, self.inner.rows)?;
        let tile = &self.inner.tiles[idx];
        let channels = self.inner.spec.format.channel_count();

        let _fg = self.enter_fg();
        let _wg = tile.write_guard.lock().unwrap_or_else(|e| e.into_inner());

        // Read or lazily convert `rep` while holding `write_guard` so concurrent mutations on
        // the same tile serialize cleanly without lost updates.
        let base_data = {
            let auth_e = tile.auth_epoch.load(Ordering::Acquire);
            let view_e = tile.view_epoch[rep.index()].load(Ordering::Acquire);
            let cached = if auth_e > 0 && view_e == auth_e {
                let guard = tile.slots[rep.index()]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                guard.as_ref().filter(|p| p.epoch == auth_e).map(|p| {
                    if tile.slot_idle_unread[rep.index()].swap(false, Ordering::AcqRel) {
                        self.inner.telemetry.record_idle_tile_consumed(p.bytes);
                    }
                    tile.slot_last_access[rep.index()]
                        .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
                    p.data.clone()
                })
            } else {
                None
            };
            if let Some(data) = cached {
                self.inner.telemetry.record_cache_hit();
                data
            } else {
                self.inner.telemetry.record_cache_miss();
                let (_ae, auth_r, auth_data) =
                    self.ensure_authoritative_loaded_locked(tile, coord)?;
                if auth_r == rep {
                    auth_data
                } else {
                    match convert_tile_interruptible(
                        auth_r,
                        rep,
                        &auth_data,
                        tile.tile_w,
                        tile.tile_h,
                        channels,
                        &|| false,
                    )? {
                        ConvertOutcome::Converted(d) => d,
                        ConvertOutcome::Aborted => {
                            unreachable!("foreground mutate does not abort conversion")
                        }
                    }
                }
            }
        };

        let mutated = mutator(&base_data, tile.tile_w, tile.tile_h)?;
        let expected = expected_sample_count(rep, tile.tile_w, tile.tile_h, channels)?;
        mutated.validate(self.inner.spec.format.sample_type, expected)?;

        let new_bytes = mutated.byte_len_u64()?;
        let existing_bytes = {
            let guard = tile.slots[rep.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|p| p.bytes).unwrap_or(0)
        };
        let reserved = new_bytes.saturating_sub(existing_bytes);
        if reserved > 0 {
            self.inner.pool.reserve(reserved)?;
        }

        let prev_e = tile.auth_epoch.load(Ordering::Acquire);
        let next_e = prev_e
            .max(1)
            .checked_add(1)
            .ok_or_else(|| ImgError::overflow("auth_epoch", Some(prev_e), Some(1)))?;

        let displaced = {
            let mut slot = tile.slots[rep.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = slot
                .replace(TilePayload {
                    epoch: next_e,
                    data: mutated,
                    bytes: new_bytes,
                })
                .map_or(0, |p| p.bytes);
            tile.slot_last_access[rep.index()]
                .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
            tile.slot_idle_unread[rep.index()].store(false, Ordering::Release);
            tile.set_present(rep);
            tile.view_epoch[rep.index()].store(next_e, Ordering::Release);
            prev
        };
        let release_bytes = displaced.saturating_add(reserved).saturating_sub(new_bytes);
        if release_bytes > 0 {
            self.inner.pool.release(release_bytes);
        }

        let dmg = MipDamage::mask_for_rect(
            local_rect.0,
            local_rect.1,
            local_rect.2,
            local_rect.3,
            tile.tile_w,
            tile.tile_h,
        );
        {
            let _pyr_guard = tile.slots[RepKind::Pyramid.index()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            tile.auth_rep.store(rep as u8, Ordering::Release);
            tile.mip_damage.fetch_or(dmg, Ordering::AcqRel);
            tile.auth_epoch.store(next_e, Ordering::Release);
        }
        self.inner.telemetry.record_bytes_copied(new_bytes);
        Ok(next_e)
    }

    /// Cooperative lock-free CAS passive idle sync (`wasm32`-compatible without OS threads).
    ///
    /// Runs up to `tile_quantum` tiles or `budget_us` microseconds, respecting `quiet_window_ms`,
    /// `soft_watermark`, `max_pool_fraction`, and immediate foreground preemption (`fg_in_flight > 0`
    /// or `auth_epoch[t] != e0`).
    pub fn step_idle_sync(&self, budget_us: u64) -> ImgResult<IdleStepReport> {
        self.step_idle_sync_internal(budget_us, &|| {})
    }

    /// Run [`Self::step_idle_sync`], invoking `before_publish` after converting each tile and
    /// immediately before the foreground-preemption and lock-free CAS publication checks, with
    /// no tile locks or pool reservation held.
    ///
    /// Enables deterministic, sleep-free preemption and concurrency probes.
    #[doc(hidden)]
    pub fn step_idle_sync_with_hook<H>(
        &self,
        budget_us: u64,
        before_publish: &H,
    ) -> ImgResult<IdleStepReport>
    where
        H: Fn(),
    {
        self.step_idle_sync_internal(budget_us, before_publish)
    }

    pub(crate) fn step_idle_sync_internal<H>(
        &self,
        budget_us: u64,
        before_cas_hook: &H,
    ) -> ImgResult<IdleStepReport>
    where
        H: Fn(),
    {
        let mut report = IdleStepReport::default();
        let policy = self.idle_policy();
        let IdleSyncPolicy::Adaptive {
            quiet_window_ms,
            tile_quantum,
            max_pool_fraction,
        } = policy
        else {
            return Ok(report);
        };
        policy.validate()?;

        if budget_us == 0 || self.inner.tiles.is_empty() {
            return Ok(report);
        }
        if self.inner.fg_in_flight.load(Ordering::Acquire) > 0 {
            report.pre_empted = true;
            return Ok(report);
        }

        let start_ns = self.inner.clock.now_ns();
        let last_fg_ns = self.inner.last_fg_ns.load(Ordering::Acquire);
        let quiet_ns = quiet_window_ms.saturating_mul(1_000_000);
        if start_ns.saturating_sub(last_fg_ns) < quiet_ns {
            return Ok(report);
        }

        let hard_budget = self.inner.pool.hard_budget();
        let frac_cap = ((hard_budget as f64) * f64::from(max_pool_fraction)) as u64;
        let idle_cap = self.inner.pool.soft_watermark().min(frac_cap);
        if self.inner.pool.live_bytes() >= idle_cap {
            report.tiles_skipped_budget += 1;
            return Ok(report);
        }

        let budget_ns = budget_us.saturating_mul(1_000);
        let total_tiles = self.inner.tiles.len();
        let start_cursor = self.inner.idle_cursor.load(Ordering::Relaxed) % total_tiles;
        let secondary_mask = self.inner.recent_read_reps.load(Ordering::Acquire)
            | self.inner.hinted_reps.load(Ordering::Acquire);

        let mut synced_this_step = 0usize;
        let channels = self.inner.spec.format.channel_count();

        // Priority 1: dirty Pyramid mip tiles; Priority 2: stale recently-read/hinted secondary views.
        'outer: for pass in 0..2 {
            for offset in 0..total_tiles {
                if synced_this_step >= tile_quantum {
                    break 'outer;
                }
                let now_ns = self.inner.clock.now_ns();
                if now_ns.saturating_sub(start_ns) >= budget_ns {
                    break 'outer;
                }
                if self.inner.fg_in_flight.load(Ordering::Acquire) > 0 {
                    report.pre_empted = true;
                    break 'outer;
                }

                let tile_idx = (start_cursor + offset) % total_tiles;
                let tile = &self.inner.tiles[tile_idx];

                let target_reps: Vec<RepKind> = if pass == 0 {
                    if tile.mip_damage.load(Ordering::Acquire) == 0 {
                        continue;
                    }
                    vec![RepKind::Pyramid]
                } else {
                    RepKind::ALL
                        .into_iter()
                        .filter(|&r| {
                            r != RepKind::Pyramid
                                && (secondary_mask & r.bit()) != 0
                                && r.is_compatible_with(&self.inner.spec)
                        })
                        .collect()
                };

                for target_rep in target_reps {
                    if synced_this_step >= tile_quantum {
                        break 'outer;
                    }
                    if self.inner.clock.now_ns().saturating_sub(start_ns) >= budget_ns {
                        break 'outer;
                    }
                    if self.inner.fg_in_flight.load(Ordering::Acquire) > 0 {
                        report.pre_empted = true;
                        break 'outer;
                    }

                    let e0 = tile.auth_epoch.load(Ordering::Acquire);
                    if e0 == 0 {
                        continue;
                    }
                    let Some(auth_r) = RepKind::from_u8(tile.auth_rep.load(Ordering::Acquire))
                    else {
                        continue;
                    };
                    if auth_r == target_rep {
                        continue;
                    }
                    let old_view_e = tile.view_epoch[target_rep.index()].load(Ordering::Acquire);
                    if old_view_e >= e0 {
                        continue;
                    }

                    // Non-blocking clone of authoritative source TileData.
                    let Ok(src_guard) = tile.slots[auth_r.index()].try_lock() else {
                        self.inner.telemetry.record_idle_aborted_cas(0);
                        report.tiles_aborted_cas += 1;
                        report.pre_empted = true;
                        break 'outer;
                    };
                    let Some(src_payload) = src_guard.as_ref() else {
                        continue;
                    };
                    if src_payload.epoch != e0 {
                        drop(src_guard);
                        self.inner.telemetry.record_idle_aborted_cas(0);
                        report.tiles_aborted_cas += 1;
                        continue;
                    }
                    let src_data = src_payload.data.clone();
                    let est_bytes = src_payload.bytes;
                    drop(src_guard);

                    // Re-verify epoch after cloning.
                    if tile.auth_epoch.load(Ordering::Acquire) != e0
                        || self.inner.fg_in_flight.load(Ordering::Acquire) > 0
                    {
                        self.inner.telemetry.record_idle_aborted_cas(0);
                        report.tiles_aborted_cas += 1;
                        if self.inner.fg_in_flight.load(Ordering::Acquire) > 0 {
                            report.pre_empted = true;
                            break 'outer;
                        }
                        continue;
                    }

                    // Interruptible conversion outside any lock.
                    let converted = match convert_tile_interruptible(
                        auth_r,
                        target_rep,
                        &src_data,
                        tile.tile_w,
                        tile.tile_h,
                        channels,
                        &|| {
                            self.inner.fg_in_flight.load(Ordering::Acquire) > 0
                                || tile.auth_epoch.load(Ordering::Acquire) != e0
                        },
                    )? {
                        ConvertOutcome::Converted(data) => data,
                        ConvertOutcome::Aborted => {
                            self.inner.telemetry.record_idle_aborted_cas(est_bytes);
                            report.tiles_aborted_cas += 1;
                            if self.inner.fg_in_flight.load(Ordering::Acquire) > 0 {
                                report.pre_empted = true;
                                break 'outer;
                            }
                            continue;
                        }
                    };

                    let new_bytes = converted.byte_len_u64()?;
                    before_cas_hook();

                    if self.inner.fg_in_flight.load(Ordering::Acquire) > 0
                        || tile.auth_epoch.load(Ordering::Acquire) != e0
                    {
                        self.inner.telemetry.record_idle_aborted_cas(new_bytes);
                        report.tiles_aborted_cas += 1;
                        if self.inner.fg_in_flight.load(Ordering::Acquire) > 0 {
                            report.pre_empted = true;
                            break 'outer;
                        }
                        continue;
                    }

                    if !self
                        .inner
                        .pool
                        .try_reserve_without_eviction(new_bytes, idle_cap)
                    {
                        report.tiles_skipped_budget += 1;
                        break 'outer;
                    }

                    // Non-blocking CAS publication.
                    let Ok(mut dst_guard) = tile.slots[target_rep.index()].try_lock() else {
                        self.inner.pool.release(new_bytes);
                        self.inner.telemetry.record_idle_aborted_cas(new_bytes);
                        report.tiles_aborted_cas += 1;
                        report.pre_empted = true;
                        break 'outer;
                    };

                    if self.inner.fg_in_flight.load(Ordering::Acquire) > 0
                        || tile.auth_epoch.load(Ordering::Acquire) != e0
                    {
                        drop(dst_guard);
                        self.inner.pool.release(new_bytes);
                        self.inner.telemetry.record_idle_aborted_cas(new_bytes);
                        report.tiles_aborted_cas += 1;
                        if self.inner.fg_in_flight.load(Ordering::Acquire) > 0 {
                            report.pre_empted = true;
                            break 'outer;
                        }
                        continue;
                    }

                    if tile.view_epoch[target_rep.index()]
                        .compare_exchange(old_view_e, e0, Ordering::AcqRel, Ordering::Relaxed)
                        .is_err()
                    {
                        drop(dst_guard);
                        self.inner.pool.release(new_bytes);
                        self.inner.telemetry.record_idle_aborted_cas(new_bytes);
                        report.tiles_aborted_cas += 1;
                        continue;
                    }

                    let old_bytes = dst_guard
                        .replace(TilePayload {
                            epoch: e0,
                            data: converted,
                            bytes: new_bytes,
                        })
                        .map_or(0, |p| p.bytes);

                    tile.set_present(target_rep);
                    tile.slot_last_access[target_rep.index()]
                        .store(self.inner.pool.next_access_tick(), Ordering::Relaxed);
                    tile.slot_idle_unread[target_rep.index()].store(true, Ordering::Release);
                    tile.slot_last_converted_epoch[target_rep.index()].store(e0, Ordering::Release);
                    if target_rep == RepKind::Pyramid {
                        tile.mip_damage.store(0, Ordering::Release);
                    }
                    self.inner.telemetry.record_idle_sync(new_bytes);
                    drop(dst_guard);

                    if old_bytes > 0 {
                        self.inner.pool.release(old_bytes);
                    }

                    report.tiles_synced += 1;
                    synced_this_step += 1;
                }
            }
        }

        if total_tiles > 0 {
            self.inner.idle_cursor.store(
                (start_cursor + synced_this_step.max(1)) % total_tiles,
                Ordering::Relaxed,
            );
        }
        let elapsed_ns = self.inner.clock.now_ns().saturating_sub(start_ns);
        self.inner.telemetry.record_idle_ns(elapsed_ns);
        report.elapsed_us = elapsed_ns / 1_000;
        Ok(report)
    }
}

// Appended at EOF so non-test `wasm32` line numbers and codegen stay unchanged (`+0 B`).
#[cfg(test)]
mod deterministic_branch_tests {
    use super::*;
    use libimg_core::{BudgetKind, PixelFormat};
    use std::sync::Barrier;

    fn tiny_spec() -> ImageSpec {
        ImageSpec::new(4, 4, PixelFormat::RGBA8).expect("valid 4x4 RGBA8 spec")
    }

    fn tiny_data(fill: u8) -> TileData {
        TileData::U8(Arc::from(vec![fill; 4 * 4 * 4]))
    }

    fn adaptive_policy() -> IdleSyncPolicy {
        IdleSyncPolicy::Adaptive {
            quiet_window_ms: 0,
            tile_quantum: 4,
            max_pool_fraction: 1.0,
        }
    }

    #[test]
    fn store_accessors_errors_and_eviction_guards() {
        let pool = StorePool::with_watermarks(512, 4096).unwrap();
        assert!(StorePool::with_watermarks(0, 0).is_err());
        assert!(pool.try_reserve_without_eviction(0, 10));
        pool.reserve(0).unwrap();
        pool.release(0);
        assert!(matches!(
            pool.reserve(4097),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));
        pool.reserve(16).unwrap();
        assert!(!pool.try_reserve_without_eviction(u64::MAX, u64::MAX));
        pool.release(16);

        // Dropped target is pruned during eviction scan.
        {
            let ephemeral = ImageStore::with_pool(tiny_spec(), Arc::clone(&pool)).unwrap();
            assert_eq!(ephemeral.spec().width, 4);
            assert!(Arc::ptr_eq(ephemeral.pool(), &pool));
            assert!(format!("{ephemeral:?}").contains("ImageStoreInner"));
        }
        pool.reserve(600).unwrap();
        assert_eq!(pool.trim_to_soft_watermark(), 0);
        pool.release(600);
        assert!(pool.total_bytes_allocated() >= 616);
        assert_eq!(pool.eviction_count(), 0);
        assert_eq!(pool.bytes_evicted(), 0);

        let store = ImageStore::with_pool(tiny_spec(), Arc::clone(&pool)).unwrap();
        let c0 = TileCoord::new(0, 0);
        assert!(store.read_tile(RepKind::Interleaved, c0).is_err());
        assert!(
            store
                .seed_source_tile(RepKind::Pyramid, c0, tiny_data(1))
                .is_err()
        );
        store
            .seed_source_tile(RepKind::Interleaved, c0, tiny_data(7))
            .unwrap();
        assert!(
            store
                .seed_source_tile(RepKind::Interleaved, c0, tiny_data(8))
                .is_err()
        );
        assert!(
            store
                .present_mask(c0)
                .unwrap()
                .contains(RepKind::Interleaved)
        );

        let bad_src = FnTileSource(|_| Ok((RepKind::Pyramid, tiny_data(2))));
        assert_eq!(format!("{bad_src:?}"), "FnTileSource");
        let bad_store =
            ImageStore::with_source(tiny_spec(), Arc::clone(&pool), Arc::new(bad_src)).unwrap();
        assert!(bad_store.read_tile(RepKind::Interleaved, c0).is_err());

        // PoolTarget eviction guards: OOB, locked slot, empty slot, unbacked auth, wrong tier.
        let inner = &store.inner;
        assert_eq!(
            inner.try_evict_entry(
                99,
                RepKind::Interleaved,
                EvictionTier::CleanSecondaryReplica
            ),
            0
        );
        assert_eq!(
            inner.try_evict_entry(0, RepKind::Planar, EvictionTier::CleanSecondaryReplica),
            0
        );
        assert_eq!(
            inner.try_evict_entry(
                0,
                RepKind::Interleaved,
                EvictionTier::UnmodifiedSourceBacked
            ),
            0
        );
        {
            let _held = inner.tiles[0].slots[RepKind::Interleaved.index()]
                .lock()
                .unwrap();
            let mut cands = Vec::new();
            inner.collect_eviction_candidates(&mut cands);
            assert!(cands.is_empty());
            assert_eq!(
                inner.try_evict_entry(0, RepKind::Interleaved, EvictionTier::CleanSecondaryReplica),
                0
            );
        }
        inner.tiles[0].set_present(RepKind::Planar);
        let mut cands = Vec::new();
        inner.collect_eviction_candidates(&mut cands);
        assert!(cands.is_empty());
        inner.tiles[0].clear_present(RepKind::Planar);

        let _ = store.read_tile(RepKind::Planar, c0).unwrap();
        assert_eq!(
            inner.try_evict_entry(0, RepKind::Planar, EvictionTier::StaleNonAuthoritative),
            0
        );
        store.reset_telemetry();
        assert_eq!(store.telemetry().cache_misses, 0);
    }

    #[test]
    fn store_concurrent_read_and_idle_sync_race_branches_are_deterministic() {
        let pool = StorePool::with_watermarks(4096, 16_384).unwrap();
        let store = ImageStore::with_pool(tiny_spec(), Arc::clone(&pool)).unwrap();
        let c0 = TileCoord::new(0, 0);
        store
            .seed_source_tile(RepKind::Interleaved, c0, tiny_data(42))
            .unwrap();
        let tile = &store.inner.tiles[0];
        let p_idx = RepKind::Planar.index();

        // Fast-path view_epoch match whose slot was concurrently cleared falls through cleanly.
        tile.view_epoch[p_idx].store(1, Ordering::Release);
        let planar = store.read_tile(RepKind::Planar, c0).unwrap();

        // Slow-path read discovering an already-populated idle-unread slot at cur_auth_e
        // reuses the existing payload, consumes the idle-unread mark, and releases its reserve.
        let live_before = pool.live_bytes();
        tile.view_epoch[p_idx].store(0, Ordering::Release);
        tile.slot_idle_unread[p_idx].store(true, Ordering::Release);
        let reused = store.read_tile(RepKind::Planar, c0).unwrap();
        assert_eq!(reused, planar);
        assert!(!tile.slot_idle_unread[p_idx].load(Ordering::Acquire));
        assert_eq!(pool.live_bytes(), live_before);
        // Repeat with slot_idle_unread == false to cover the already-consumed reuse branch.
        let reused_again = store.read_tile(RepKind::Planar, c0).unwrap();
        assert_eq!(reused_again, planar);
        assert_eq!(pool.live_bytes(), live_before);
        tile.view_epoch[p_idx].store(1, Ordering::Release);

        // Idle sync deterministic abort paths: zero budget, locked dst slot, view_epoch CAS miss,
        // stale src payload epoch, and missing src payload.
        store.set_idle_policy(adaptive_policy()).unwrap();
        store.hint_prepare(RepKind::Tiled).unwrap();
        store.advance_idle_clock_ms(10);
        let t_idx = RepKind::Tiled.index();
        let zero = store.step_idle_sync(0).unwrap();
        assert_eq!(zero.tiles_synced, 0);

        {
            let _dst = tile.slots[t_idx].lock().unwrap();
            let rep = store.step_idle_sync(100_000).unwrap();
            assert!(rep.pre_empted);
            assert_eq!(rep.tiles_aborted_cas, 1);
        }

        let rep_cas = store
            .step_idle_sync_with_hook(100_000, &|| {
                tile.view_epoch[t_idx].store(1, Ordering::Release);
            })
            .unwrap();
        assert_eq!(rep_cas.tiles_aborted_cas, 1);
        assert_eq!(rep_cas.tiles_synced, 0);
        tile.view_epoch[t_idx].store(0, Ordering::Release);

        let src_idx = RepKind::Interleaved.index();
        let saved = tile.slots[src_idx].lock().unwrap().take().unwrap();
        let rep_none = store.step_idle_sync(100_000).unwrap();
        assert_eq!(rep_none.tiles_synced, 0);

        *tile.slots[src_idx].lock().unwrap() = Some(TilePayload {
            epoch: 99,
            data: saved.data.clone(),
            bytes: saved.bytes,
        });
        let rep_stale = store.step_idle_sync(100_000).unwrap();
        assert_eq!(rep_stale.tiles_aborted_cas, 1);
        *tile.slots[src_idx].lock().unwrap() = Some(saved);

        // Pool CAS contention across reserve, try_reserve_without_eviction, and release.
        let cas_pool = StorePool::with_watermarks(1 << 20, 1 << 20).unwrap();
        let barrier = Barrier::new(4);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    barrier.wait();
                    for _ in 0..2_000 {
                        cas_pool.reserve(8).unwrap();
                        assert!(cas_pool.try_reserve_without_eviction(8, 1 << 20));
                        cas_pool.release(16);
                    }
                });
            }
        });
        assert_eq!(cas_pool.live_bytes(), 0);
    }
}
