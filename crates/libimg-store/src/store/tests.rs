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

#[test]
fn convert_tile_interruptible_covers_all_dtypes_identity_and_abort() {
    use crate::rep::{ConvertOutcome, convert_tile_interruptible};
    let samples = [
        TileData::from_u8(vec![7u8; 4 * 4 * 4]),
        TileData::from_u16(vec![7u16; 4 * 4 * 4]),
        TileData::from_f16_bits(vec![0x3c00u16; 4 * 4 * 4]),
        TileData::from_f32(vec![1.0f32; 4 * 4 * 4]),
    ];
    for data in &samples {
        // Identity conversion returns an equal clone.
        let same = convert_tile_interruptible(
            RepKind::Interleaved,
            RepKind::Interleaved,
            data,
            4,
            4,
            4,
            &|| false,
        )
        .unwrap();
        assert!(matches!(same, ConvertOutcome::Converted(ref d) if d == data));

        // Up-converting from Pyramid is unsupported.
        assert!(
            convert_tile_interruptible(
                RepKind::Pyramid,
                RepKind::Interleaved,
                data,
                4,
                4,
                4,
                &|| false,
            )
            .is_err()
        );

        // Immediate abort across copy, interleaved->planar, planar->interleaved, and pyramid.
        for (src, dst) in [
            (RepKind::Planar, RepKind::Tiled),
            (RepKind::Interleaved, RepKind::Planar),
            (RepKind::Planar, RepKind::Interleaved),
            (RepKind::Interleaved, RepKind::Pyramid),
        ] {
            let aborted = convert_tile_interruptible(src, dst, data, 4, 4, 4, &|| true).unwrap();
            assert!(
                matches!(aborted, ConvertOutcome::Aborted),
                "expected abort for {src:?}->{dst:?} {:?}",
                data.sample_type()
            );
        }
    }

    // Pool projected overflow when hard_budget == u64::MAX (on 64-bit targets).
    #[cfg(target_pointer_width = "64")]
    {
        let huge = StorePool::with_watermarks(u64::MAX / 2, u64::MAX).unwrap();
        huge.reserve(u64::MAX - 8).unwrap();
        assert!(matches!(
            huge.reserve(16),
            Err(ImgError::IntegerOverflow { .. })
        ));
        huge.release(u64::MAX - 8);
        assert_eq!(huge.live_bytes(), 0);
    }

    // Exact pool boundary, telemetry, MipDamage, TileCoord, and TileMeta::clear_present contracts.
    let bp = StorePool::from_budget(ResourceBudget {
        max_live_bytes: 1000,
        max_total_bytes: 1000,
        ..ResourceBudget::default()
    })
    .unwrap();
    assert_eq!(bp.soft_watermark(), 750);
    assert_eq!(bp.hard_budget(), 1000);
    assert_eq!(bp.budget().max_live_bytes, 1000);
    assert!(bp.try_reserve_without_eviction(100, 100));
    assert!(!bp.try_reserve_without_eviction(1, 100));
    bp.release(100);
    assert!(bp.reserve(1000).is_ok());
    bp.release(1000);
    assert!(bp.reserve(1001).is_err());

    let tel = AtomicStoreTelemetry::default();
    tel.record_cache_miss();
    tel.record_fg_ns(123);
    tel.record_idle_ns(456);
    tel.record_bytes_copied(789);
    let snap = tel.snapshot();
    assert_eq!(snap.cache_misses, 1);
    assert_eq!(snap.fg_ns, 123);
    assert_eq!(snap.idle_ns, 456);
    assert_eq!(snap.bytes_copied, 789);

    assert_eq!(MipDamage::mask_for_rect(0, 0, 0, 4, 8, 8), 0);
    assert_eq!(MipDamage::mask_for_rect(0, 0, 4, 0, 8, 8), 0);
    assert_eq!(MipDamage::mask_for_rect(0, 0, 4, 4, 0, 8), 0);
    assert_eq!(MipDamage::mask_for_rect(0, 0, 4, 4, 8, 0), 0);
    assert_eq!(MipDamage::mask_for_rect(8, 0, 4, 4, 8, 8), 0);
    assert_eq!(MipDamage::mask_for_rect(0, 8, 4, 4, 8, 8), 0);
    // Single bottom-right cell of an 8x8 tile is bit 63 (row 7, col 7).
    assert_eq!(MipDamage::mask_for_rect(7, 7, 1, 1, 8, 8), 1u64 << 63);
    // Cell (col=2, row=3) in a 16x16 tile is bit 3*8+2 = 26.
    assert_eq!(MipDamage::mask_for_rect(4, 6, 1, 1, 16, 16), 1u64 << 26);

    let ts = tiny_spec();
    let g = TileGridSpec::new(4, 4).unwrap();
    assert!(TileCoord::new(1, 0).pixel_rect(&ts, &g).is_err());
    assert!(TileCoord::new(0, 1).pixel_rect(&ts, &g).is_err());

    let tm = TileMeta::new(4, 4);
    tm.set_present(RepKind::Planar);
    assert_ne!(
        tm.present_mask.load(Ordering::Acquire) & RepKind::Planar.bit(),
        0
    );
    tm.clear_present(RepKind::Planar);
    assert_eq!(
        tm.present_mask.load(Ordering::Acquire) & RepKind::Planar.bit(),
        0
    );

    // Opportunistic Tier-0 stale eviction when crossing soft_watermark (not hard_budget)
    // and exact eviction_count / bytes_evicted accounting (kills pool.rs:167,172,263).
    let ep = StorePool::with_watermarks(128, 512).unwrap();
    let es = ImageStore::with_pool(tiny_spec(), Arc::clone(&ep)).unwrap();
    es.write_tile(RepKind::Interleaved, TileCoord::new(0, 0), tiny_data(1))
        .unwrap(); // 64B
    let _ = es.read_tile(RepKind::Planar, TileCoord::new(0, 0)).unwrap(); // 128B (exact soft)
    assert_eq!(ep.eviction_count(), 0);
    es.write_tile(RepKind::Interleaved, TileCoord::new(0, 0), tiny_data(2))
        .unwrap(); // Planar is now stale Tier-0, live=128B
    ep.reserve(1).unwrap(); // projected=129 > soft(128), <= hard(512) -> evicts stale Planar!
    assert_eq!(ep.eviction_count(), 1);
    assert_eq!(ep.bytes_evicted(), 64);
    ep.release(1);
}

#[test]
fn read_tile_does_not_clobber_staged_newer_writer_epoch() {
    // Reproduces the race between write_tile/mutate_tile (which drops slots[rep]
    // after staging epoch = next_e, just before storing auth_epoch = next_e) and
    // a concurrent foreground read_tile(rep) finishing conversion for cur_auth_e.
    let spec = tiny_spec();
    let pool = StorePool::with_watermarks(16 * 1024, 32 * 1024).unwrap();
    let store = ImageStore::with_pool(spec, Arc::clone(&pool)).unwrap();
    let c0 = TileCoord::new(0, 0);
    store
        .write_tile(RepKind::Interleaved, c0, TileData::from_u8(vec![11u8; 64]))
        .unwrap();
    assert_eq!(store.auth_epoch(c0).unwrap(), 2);

    // Stage a newer epoch-3 Planar payload while auth_epoch is still 2.
    let tile = &store.inner.tiles[0];
    let p_idx = RepKind::Planar.index();
    pool.reserve(64).unwrap();
    {
        let mut slot = tile.slots[p_idx].lock().unwrap();
        *slot = Some(TilePayload {
            epoch: 3,
            data: TileData::from_u8(vec![99u8; 64]),
            bytes: 64,
        });
        tile.set_present(RepKind::Planar);
        tile.view_epoch[p_idx].store(3, Ordering::Release);
    }
    let live_before = pool.live_bytes();

    // Foreground read_tile(Planar) must return the untorn epoch-2 conversion
    // without overwriting the staged epoch-3 payload or leaking its reservation.
    let got = store.read_tile(RepKind::Planar, c0).unwrap();
    assert!(got.as_u8().unwrap().iter().all(|&b| b == 11));
    assert_eq!(pool.live_bytes(), live_before);
    assert_eq!(store.view_epoch(RepKind::Planar, c0).unwrap(), 3);
    {
        let slot = tile.slots[p_idx].lock().unwrap();
        let payload = slot.as_ref().expect("staged epoch-3 payload preserved");
        assert_eq!(payload.epoch, 3);
        assert!(payload.data.as_u8().unwrap().iter().all(|&b| b == 99));
    }

    // Completing the writer's publish step yields a valid epoch-3 authoritative tile.
    tile.auth_rep
        .store(RepKind::Planar as u8, Ordering::Release);
    tile.auth_epoch.store(3, Ordering::Release);
    let after = store.read_tile(RepKind::Planar, c0).unwrap();
    assert!(after.as_u8().unwrap().iter().all(|&b| b == 99));
}
