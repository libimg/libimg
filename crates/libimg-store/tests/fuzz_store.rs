use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use libimg_core::{BudgetKind, ImageSpec, ImgError, PixelFormat, ResourceBudget, TileGridSpec};
use libimg_store::{
    FnTileSource, IdleSyncPolicy, ImageStore, RepKind, StorePool, TileCoord, TileData,
};
use libimg_testkit::fuzz::assert_budget_exceeded;
use libimg_testkit::generators::SplitMix64;

fn tile_spec(w: u32, h: u32, tile_w: u32, tile_h: u32) -> ImageSpec {
    let mut spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
    spec.tile_grid = Some(TileGridSpec::new(tile_w, tile_h).unwrap());
    spec
}

#[test]
fn store_edge_clean_first_tier_eviction_dirty_preservation_and_drop_accounting() {
    // Each 4x4 RGBA8 tile is 64 bytes (`Interleaved`, `Planar`, `Tiled`), and `Pyramid` is smaller (20 B).
    // Hard pool budget = 256 bytes, soft watermark = 192 bytes.
    let spec = tile_spec(16, 4, 4, 4); // 4 tiles: (0,0)..(3,0)
    let pool = StorePool::with_watermarks(192, 256).unwrap();

    let loads = Arc::new(AtomicUsize::new(0));
    let loads_ref = Arc::clone(&loads);
    let source = Arc::new(FnTileSource(move |coord: TileCoord| {
        loads_ref.fetch_add(1, Ordering::Relaxed);
        let fill = ((coord.tx + 1) * 30) as u8;
        Ok((RepKind::Interleaved, TileData::from_u8(vec![fill; 64])))
    }));

    let store = ImageStore::with_source(spec.clone(), Arc::clone(&pool), source).unwrap();

    // Tile (0,0): Tier 2 (UnmodifiedSourceBacked Interleaved = 64 B) + Tier 1 (CleanSecondaryReplica Planar = 64 B).
    let t0 = TileCoord::new(0, 0);
    let _ = store.read_tile(RepKind::Planar, t0).unwrap();
    assert_eq!(store.auth_epoch(t0).unwrap(), 1);
    assert_eq!(store.view_epoch(RepKind::Planar, t0).unwrap(), 1);
    assert!(store.is_resident(RepKind::Interleaved, t0).unwrap());
    assert!(store.is_resident(RepKind::Planar, t0).unwrap());
    assert_eq!(pool.live_bytes(), 128);

    // Tile (1,0): Dirty authoritative write (epoch=2 -> never evictable, 64 B).
    let t1 = TileCoord::new(1, 0);
    store
        .write_tile(RepKind::Interleaved, t1, TileData::from_u8(vec![99; 64]))
        .unwrap();
    assert_eq!(store.auth_epoch(t1).unwrap(), 2);

    // Tile (2,0): Write Interleaved (64 B) + read Tiled (64 B) -> total 320 > 256 triggers eviction!
    // Tier 1 CleanSecondaryReplica (t0 Planar = 64 B) is evicted BEFORE Tier 2 (t0 Interleaved = 64 B)
    // and dirty t1 (64 B) is NEVER evicted!
    let t2 = TileCoord::new(2, 0);
    store
        .write_tile(RepKind::Interleaved, t2, TileData::from_u8(vec![77; 64]))
        .unwrap();
    let _ = store.read_tile(RepKind::Tiled, t2).unwrap();
    assert!(!store.is_resident(RepKind::Planar, t0).unwrap());
    assert!(store.is_resident(RepKind::Interleaved, t1).unwrap());

    // Fill a small unbacked pool strictly with DirtyAuthoritative tiles until budget exceeds.
    let small_pool = StorePool::with_watermarks(96, 128).unwrap();
    let unbacked = ImageStore::with_pool(tile_spec(16, 4, 4, 4), Arc::clone(&small_pool)).unwrap();
    unbacked
        .write_tile(
            RepKind::Interleaved,
            TileCoord::new(0, 0),
            TileData::from_u8(vec![1; 64]),
        )
        .unwrap();
    unbacked
        .write_tile(
            RepKind::Interleaved,
            TileCoord::new(1, 0),
            TileData::from_u8(vec![2; 64]),
        )
        .unwrap();
    let err = unbacked
        .write_tile(
            RepKind::Interleaved,
            TileCoord::new(2, 0),
            TileData::from_u8(vec![3; 64]),
        )
        .unwrap_err();
    assert_budget_exceeded(&err, BudgetKind::LiveBytes);

    // Dropping stores must release 100% of tracked bytes back to zero.
    drop(unbacked);
    assert_eq!(small_pool.live_bytes(), 0);
    drop(store);
    assert_eq!(pool.live_bytes(), 0);
}

#[test]
fn store_edge_epoch_coherence_mutate_region_and_idle_preemption() {
    let spec = tile_spec(8, 8, 4, 4); // 4 tiles of 4x4
    let store = ImageStore::new(spec, ResourceBudget::default()).unwrap();

    let c = TileCoord::new(0, 0);
    let mut init = vec![100u8; 64];
    for px in 0..16 {
        init[px * 4] = 10;
        init[px * 4 + 1] = 20;
        init[px * 4 + 2] = 30;
        init[px * 4 + 3] = 255;
    }
    let ep1 = store
        .write_tile(RepKind::Interleaved, c, TileData::from_u8(init))
        .unwrap();
    let planar_v1 = store.read_tile(RepKind::Planar, c).unwrap();
    assert_eq!(store.view_epoch(RepKind::Planar, c).unwrap(), ep1);
    if let TileData::U8(vals) = planar_v1 {
        assert_eq!(vals[0], 10); // R plane[0]
        assert_eq!(vals[16], 20); // G plane[0]
        assert_eq!(vals[32], 30); // B plane[0]
        assert_eq!(vals[48], 255); // A plane[0]
    } else {
        panic!("expected U8 planar tile");
    }

    // Partial tile region mutation bumps auth_epoch and records mip_damage; stale Planar (ep1)
    // is lazily re-derived at ep2 on next read!
    let new_ep = store
        .mutate_tile_region(RepKind::Interleaved, c, (1, 1, 2, 2), |buf, tw, _th| {
            let TileData::U8(slice) = buf else {
                unreachable!()
            };
            let mut v = slice.to_vec();
            for y in 1..3 {
                for x in 1..3 {
                    let idx = ((y * tw + x) * 4) as usize;
                    v[idx] = 240;
                    v[idx + 1] = 5;
                    v[idx + 2] = 15;
                    v[idx + 3] = 255;
                }
            }
            Ok(TileData::from_u8(v))
        })
        .unwrap();
    assert_eq!(new_ep, ep1 + 1);
    assert_eq!(store.view_epoch(RepKind::Planar, c).unwrap(), ep1);
    assert_ne!(store.mip_damage(c).unwrap(), 0);

    let planar_v2 = store.read_tile(RepKind::Planar, c).unwrap();
    assert_eq!(store.view_epoch(RepKind::Planar, c).unwrap(), new_ep);
    if let TileData::U8(vals) = planar_v2 {
        // Pixel (1,1) -> linear index 5
        assert_eq!(vals[5], 240);
        assert_eq!(vals[16 + 5], 5);
        assert_eq!(vals[32 + 5], 15);
    } else {
        panic!("expected U8 planar tile");
    }

    // Seed remaining tiles and verify IdleSyncPolicy::Adaptive + FgGuard preemption.
    for (tx, ty) in [(1, 0), (0, 1), (1, 1)] {
        store
            .write_tile(
                RepKind::Interleaved,
                TileCoord::new(tx, ty),
                TileData::from_u8(vec![50; 64]),
            )
            .unwrap();
    }
    store
        .set_idle_policy(IdleSyncPolicy::Adaptive {
            quiet_window_ms: 20,
            tile_quantum: 4,
            max_pool_fraction: 0.9,
        })
        .unwrap();
    store.hint_prepare(RepKind::Tiled).unwrap();

    // Holding FgGuard preempts idle sync immediately.
    let fg = store.enter_fg();
    store.advance_idle_clock_ms(100);
    let preempted = store.step_idle_sync(5_000).unwrap();
    assert!(preempted.pre_empted);
    assert_eq!(preempted.tiles_synced, 0);
    drop(fg);

    // After quiet window expires with no FgGuard active, idle sync first drains dirty Pyramid
    // mips (Priority 1, tile_quantum=4), and a second slice warms hinted Tiled (Priority 2)!
    store.advance_idle_clock_ms(30);
    let warmed1 = store.step_idle_sync(10_000).unwrap();
    assert!(!warmed1.pre_empted);
    assert!(warmed1.tiles_synced >= 1);
    assert!(
        store
            .is_resident(RepKind::Pyramid, TileCoord::new(0, 0))
            .unwrap()
    );

    let warmed2 = store.step_idle_sync(10_000).unwrap();
    assert!(!warmed2.pre_empted);
    assert!(warmed2.tiles_synced >= 1);
    assert!(
        store
            .is_resident(RepKind::Tiled, TileCoord::new(0, 0))
            .unwrap()
    );

    // Mutating Pyramid directly is unsupported; out-of-bounds tile coordinate is rejected.
    let pyr_err = store
        .mutate_tile_region(RepKind::Pyramid, c, (0, 0, 1, 1), |d, _, _| Ok(d.clone()))
        .unwrap_err();
    assert!(matches!(pyr_err, ImgError::UnsupportedFeature { .. }));

    let oob = store
        .read_tile(RepKind::Interleaved, TileCoord::new(2, 0))
        .unwrap_err();
    assert!(matches!(oob, ImgError::MalformedContainer { .. }));
}

#[test]
fn store_edge_multithreaded_read_write_idle_sync_coherence() {
    let spec = tile_spec(16, 16, 4, 4); // 16 tiles
    let store = Arc::new(ImageStore::new(spec, ResourceBudget::default()).unwrap());
    for ty in 0..4 {
        for tx in 0..4 {
            store
                .write_tile(
                    RepKind::Interleaved,
                    TileCoord::new(tx, ty),
                    TileData::from_u8(vec![(tx * 4 + ty) as u8; 64]),
                )
                .unwrap();
        }
    }
    store
        .set_idle_policy(IdleSyncPolicy::adaptive_default())
        .unwrap();
    store.hint_prepare(RepKind::Planar).unwrap();

    let mut handles = Vec::new();
    for tid in 0..4u32 {
        let s = Arc::clone(&store);
        handles.push(std::thread::spawn(move || {
            for round in 0..16u32 {
                let c = TileCoord::new((tid + round) % 4, round % 4);
                let val = ((tid + round) * 7) as u8;
                s.write_tile(RepKind::Interleaved, c, TileData::from_u8(vec![val; 64]))
                    .unwrap();
                let _ = s.read_tile(RepKind::Planar, c).unwrap();
                if round % 3 == 0 {
                    s.advance_idle_clock_ms(60);
                    let _ = s.step_idle_sync(500).unwrap();
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Verify all 16 tiles have coherent view_epoch == auth_epoch and consistent Planar/Interleaved values.
    for ty in 0..4 {
        for tx in 0..4 {
            let c = TileCoord::new(tx, ty);
            let inter = store.read_tile(RepKind::Interleaved, c).unwrap();
            let planar = store.read_tile(RepKind::Planar, c).unwrap();
            assert_eq!(
                store.view_epoch(RepKind::Planar, c).unwrap(),
                store.auth_epoch(c).unwrap()
            );
            if let (TileData::U8(i), TileData::U8(p)) = (inter, planar) {
                assert_eq!(p[0], i[0]);
                assert_eq!(p[16], i[1]);
                assert_eq!(p[32], i[2]);
                assert_eq!(p[48], i[3]);
            } else {
                panic!("unexpected tile variants");
            }
        }
    }
}

#[test]
fn fuzz_store_seeded_eviction_epoch_monotonicity_and_idle_cas_stress() {
    // Seeded random mix of source reads, authoritative writes, region mutations, and CAS idle syncs
    // under a tight StorePool watermark verifying strict epoch monotonicity and bounded pool usage.
    let spec = tile_spec(16, 16, 4, 4); // 16 tiles * 64B = 1024B single-rep
    let pool = StorePool::with_watermarks(384, 512).unwrap();
    let source = Arc::new(FnTileSource(|coord: TileCoord| {
        let base = ((coord.tx * 17 + coord.ty * 31) & 0xFF) as u8;
        Ok((RepKind::Interleaved, TileData::from_u8(vec![base; 64])))
    }));
    let store = ImageStore::with_source(spec, Arc::clone(&pool), source).unwrap();
    store
        .set_idle_policy(IdleSyncPolicy::Adaptive {
            quiet_window_ms: 10,
            tile_quantum: 4,
            max_pool_fraction: 0.75,
        })
        .unwrap();
    store.hint_prepare(RepKind::Planar).unwrap();

    let mut last_epochs = [0u64; 16];
    let mut dirty_tiles = [false; 16];
    let mut rng = SplitMix64::new(0x570E_FA22);

    for step in 0..200u32 {
        let tx = rng.next_u32() % 4;
        let ty = rng.next_u32() % 4;
        let c = TileCoord::new(tx, ty);
        let idx = (ty * 4 + tx) as usize;
        let op = rng.next_u32() % 4;

        match op {
            0 => {
                // Read Planar (may trigger source load + clean eviction).
                let _ = store.read_tile(RepKind::Planar, c);
            }
            1 => {
                // Only write dirty tiles up to a safe cap (< 6 tiles = 384B) so pool never hard-OOMs on un-evictable dirty data.
                let dirty_count = dirty_tiles.iter().filter(|&&d| d).count();
                if (dirty_tiles[idx] || dirty_count < 5)
                    && let Ok(ep) = store.write_tile(
                        RepKind::Interleaved,
                        c,
                        TileData::from_u8(vec![(step & 0xFF) as u8; 64]),
                    )
                {
                    assert!(ep >= last_epochs[idx], "epoch went backwards!");
                    last_epochs[idx] = ep;
                    dirty_tiles[idx] = true;
                }
            }
            2 => {
                let dirty_count = dirty_tiles.iter().filter(|&&d| d).count();
                if (dirty_tiles[idx] || dirty_count < 5)
                    && let Ok(ep) = store.mutate_tile_region(
                        RepKind::Interleaved,
                        c,
                        (0, 0, 2, 2),
                        |buf, _, _| Ok(buf.clone()),
                    )
                {
                    assert!(ep >= last_epochs[idx], "epoch went backwards!");
                    last_epochs[idx] = ep;
                    dirty_tiles[idx] = true;
                }
            }
            _ => {
                store.advance_idle_clock_ms(20);
                let _ = store.step_idle_sync(2_000).unwrap();
            }
        }
        assert!(pool.live_bytes() <= pool.hard_budget());
        let ep_now = store.auth_epoch(c).unwrap();
        assert!(ep_now >= last_epochs[idx]);
        last_epochs[idx] = ep_now;
    }

    drop(store);
    assert_eq!(pool.live_bytes(), 0);
}
