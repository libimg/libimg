use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

use libimg_core::{
    BitDepth, BudgetKind, CfaPattern, ChannelLayout, ImageSpec, ImgError, PixelFormat,
    ResourceBudget, SampleType, TileGridSpec, WASM32_MAX_LIVE_BYTES,
};

use crate::{
    FnTileSource, IdleSyncPolicy, ImageStore, MipDamage, RepKind, StorePool, TileCoord, TileData,
    expected_sample_count, pyramid_level_dims,
};

fn rgba8_spec(w: u32, h: u32) -> ImageSpec {
    ImageSpec::new(w, h, PixelFormat::RGBA8).expect("valid RGBA8 spec")
}

#[test]
fn rep_round_trips_and_edge_tiles_are_bit_exact() {
    // 100x80 => 2x2 grid with clipped edge tiles: 64x64, 36x64, 64x16, 36x16.
    let spec = rgba8_spec(100, 80);
    let store = ImageStore::new(spec, ResourceBudget::default()).expect("store");
    assert_eq!(store.grid_dims(), (2, 2));
    assert_eq!(store.tile_count(), 4);

    let edge_coord = TileCoord::new(1, 1); // 36x16 RGBA8
    let tw = 36usize;
    let th = 16usize;
    let ch = 4usize;
    let mut aos = Vec::with_capacity(tw * th * ch);
    for y in 0..th {
        for x in 0..tw {
            for c in 0..ch {
                aos.push(((x * 7 + y * 13 + c * 53) & 0xFF) as u8);
            }
        }
    }

    store
        .write_tile(
            RepKind::Interleaved,
            edge_coord,
            TileData::from_u8(aos.clone()),
        )
        .expect("write interleaved edge tile");

    let tiled = store
        .read_tile(RepKind::Tiled, edge_coord)
        .expect("read tiled");
    let tiled_u8 = tiled.as_u8().expect("u8 tiled");
    // Verify SoA [c][y * tw + x] layout.
    for c in 0..ch {
        for y in 0..th {
            for x in 0..tw {
                assert_eq!(
                    tiled_u8[c * tw * th + y * tw + x],
                    aos[(y * tw + x) * ch + c]
                );
            }
        }
    }

    let planar = store
        .read_tile(RepKind::Planar, edge_coord)
        .expect("read planar");
    assert_eq!(planar, tiled);

    // Write back in Planar and verify Interleaved matches original AoS bit-for-bit.
    store
        .write_tile(RepKind::Planar, edge_coord, planar)
        .expect("write planar");
    let round_trip = store
        .read_tile(RepKind::Interleaved, edge_coord)
        .expect("read interleaved roundtrip");
    assert_eq!(round_trip.as_u8().expect("u8"), aos.as_slice());
}

#[test]
fn rep_supports_u16_f16_f32_and_cfa_mosaic_constraints() {
    // 1x1 edge case in F32 + F16 + U16 + CfaMosaic.
    for sample_type in [SampleType::U16, SampleType::F16, SampleType::F32] {
        let fmt = PixelFormat::new(
            ChannelLayout::Rgb,
            sample_type,
            sample_type.bit_depth(),
            false,
        )
        .expect("fmt");
        let spec = ImageSpec::new(4, 3, fmt).expect("spec");
        let store = ImageStore::new(spec, ResourceBudget::default()).expect("store");
        let coord = TileCoord::new(0, 0);
        let n = 4 * 3 * 3;
        let data = match sample_type {
            SampleType::U16 => {
                TileData::from_u16((0..n).map(|i| (i * 1000) as u16).collect::<Vec<_>>())
            }
            SampleType::F16 => TileData::from_f16_bits(
                (0..n)
                    .map(|i| crate::f32_to_f16_bits(i as f32 * 0.25))
                    .collect::<Vec<_>>(),
            ),
            SampleType::F32 => {
                TileData::from_f32((0..n).map(|i| i as f32 * 0.5).collect::<Vec<_>>())
            }
            _ => unreachable!(),
        };
        store
            .write_tile(RepKind::Interleaved, coord, data.clone())
            .expect("write");
        let _ = store.read_tile(RepKind::Tiled, coord).expect("tiled");
        let pyr = store.read_tile(RepKind::Pyramid, coord).expect("pyramid");
        let expected_pyr = expected_sample_count(RepKind::Pyramid, 4, 3, 3).expect("count");
        assert_eq!(pyr.sample_count(), expected_pyr);

        // CfaMosaic must be rejected on 3-channel RGB image.
        let err = store
            .read_tile(RepKind::CfaMosaic, coord)
            .expect_err("CfaMosaic invalid on RGB");
        assert!(matches!(err, ImgError::UnsupportedFeature { .. }));
    }

    // Native 1-ch CFA mosaic works across all reps.
    let cfa_fmt = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: CfaPattern::Rggb,
        },
        SampleType::U16,
        BitDepth::B14,
        false,
    )
    .expect("cfa fmt");
    let cfa_spec = ImageSpec::new(8, 8, cfa_fmt).expect("cfa spec");
    let cfa_store = ImageStore::new(cfa_spec, ResourceBudget::default()).expect("cfa store");
    let raw: Vec<u16> = (0..64).map(|i| i * 100).collect();
    cfa_store
        .write_tile(
            RepKind::CfaMosaic,
            TileCoord::new(0, 0),
            TileData::from_u16(raw.clone()),
        )
        .expect("write cfa");
    assert_eq!(
        cfa_store
            .read_tile(RepKind::Tiled, TileCoord::new(0, 0))
            .expect("read tiled")
            .as_u16()
            .expect("u16"),
        raw.as_slice()
    );
}

#[test]
fn pyramid_mip_values_and_damage_tracking() {
    let spec = ImageSpec::new(4, 4, PixelFormat::GRAY8).expect("gray8");
    let store = ImageStore::new(spec, ResourceBudget::default()).expect("store");
    let coord = TileCoord::new(0, 0);

    // 4x4 image where top-left 2x2 = 10, top-right 2x2 = 20, bottom-left 2x2 = 30, bottom-right 2x2 = 40.
    let tile = vec![
        10, 10, 20, 20, //
        10, 10, 20, 20, //
        30, 30, 40, 40, //
        30, 30, 40, 40, //
    ];
    store
        .write_tile(RepKind::Planar, coord, TileData::from_u8(tile))
        .expect("write");
    assert_eq!(store.mip_damage(coord).expect("dmg"), MipDamage::ALL);

    let pyr = store.read_tile(RepKind::Pyramid, coord).expect("pyramid");
    assert_eq!(store.mip_damage(coord).expect("dmg cleared"), 0);
    let levels = pyramid_level_dims(4, 4).expect("levels");
    assert_eq!(levels, vec![(2, 2), (1, 1)]);
    // Level 1 (2x2): [10, 20, 30, 40]; Level 2 (1x1): [25]
    assert_eq!(pyr.as_u8().expect("u8"), &[10, 20, 30, 40, 25]);

    // Direct write to Pyramid must fail.
    let err = store
        .write_tile(RepKind::Pyramid, coord, pyr)
        .expect_err("direct write to Pyramid disallowed");
    assert!(matches!(err, ImgError::UnsupportedFeature { .. }));
}

#[test]
fn dirty_write_invalidates_only_touched_tile_and_tracks_epochs() {
    let spec = rgba8_spec(128, 64); // 2x1 tiles
    let store = ImageStore::new(spec, ResourceBudget::default()).expect("store");
    let t0 = TileCoord::new(0, 0);
    let t1 = TileCoord::new(1, 0);
    let tile_bytes = 64 * 64 * 4;

    store
        .seed_source_tile(
            RepKind::Planar,
            t0,
            TileData::from_u8(vec![1u8; tile_bytes]),
        )
        .expect("seed t0");
    store
        .seed_source_tile(
            RepKind::Planar,
            t1,
            TileData::from_u8(vec![2u8; tile_bytes]),
        )
        .expect("seed t1");

    // Warm Interleaved on both tiles.
    let _ = store.read_tile(RepKind::Interleaved, t0).expect("read t0");
    let _ = store.read_tile(RepKind::Interleaved, t1).expect("read t1");
    assert_eq!(store.view_epoch(RepKind::Interleaved, t0).unwrap(), 1);
    assert_eq!(store.view_epoch(RepKind::Interleaved, t1).unwrap(), 1);

    // Dirty write on t0 only -> t0 bumps to epoch 2, t1 stays at epoch 1 (warm hit!).
    store
        .write_tile(RepKind::Tiled, t0, TileData::from_u8(vec![9u8; tile_bytes]))
        .expect("write t0");
    assert_eq!(store.auth_epoch(t0).unwrap(), 2);
    assert_eq!(store.auth_rep(t0).unwrap(), Some(RepKind::Tiled));
    assert_eq!(store.view_epoch(RepKind::Interleaved, t0).unwrap(), 1);
    assert_eq!(store.view_epoch(RepKind::Interleaved, t1).unwrap(), 1);

    let before = store.telemetry();
    let t1_cached = store.read_tile(RepKind::Interleaved, t1).expect("t1 hit");
    assert_eq!(t1_cached.as_u8().unwrap()[0], 2);
    let after = store.telemetry();
    assert_eq!(after.cache_hits, before.cache_hits + 1);
    assert_eq!(after.tiles_converted_fg, before.tiles_converted_fg);

    // t0 Interleaved misses and lazily converts to epoch 2.
    let t0_fresh = store.read_tile(RepKind::Interleaved, t0).expect("t0 miss");
    assert_eq!(t0_fresh.as_u8().unwrap()[0], 9);
    assert_eq!(store.view_epoch(RepKind::Interleaved, t0).unwrap(), 2);

    // Partial sub-rect mutation sets only overlapping 8x8 mip_damage bits.
    let _ = store.read_tile(RepKind::Pyramid, t0).expect("clear dmg");
    assert_eq!(store.mip_damage(t0).unwrap(), 0);
    store
        .mutate_tile_region(RepKind::Tiled, t0, (0, 0, 8, 8), |base, _, _| {
            let mut v = base.as_u8().unwrap().to_vec();
            v[0] = 77;
            Ok(TileData::from_u8(v))
        })
        .expect("mutate sub-rect");
    assert_eq!(store.mip_damage(t0).unwrap(), 1);
    assert_eq!(store.auth_epoch(t0).unwrap(), 3);
}

#[test]
fn clean_first_4_tier_lru_eviction_order_and_fail_closed_budget() {
    // Each 64x64 RGBA8 tile is 16_384 bytes. Hard budget = 4 tiles (65_536 B), soft = 3 tiles.
    let tile_bytes = 64 * 64 * 4u64;
    let pool = StorePool::with_watermarks(tile_bytes * 3, tile_bytes * 4).expect("pool");
    let spec = rgba8_spec(128, 64); // 2x1 tiles: t0=(0,0), t1=(1,0)
    let load_count = Arc::new(AtomicUsize::new(0));
    let load_count_ref = Arc::clone(&load_count);
    let source = Arc::new(FnTileSource(move |coord: TileCoord| {
        load_count_ref.fetch_add(1, Ordering::Relaxed);
        let val = if coord.tx == 0 { 11u8 } else { 22u8 };
        Ok((
            RepKind::Planar,
            TileData::from_u8(vec![val; tile_bytes as usize]),
        ))
    }));

    let store = ImageStore::with_source(spec, Arc::clone(&pool), source).expect("store");
    let t0 = TileCoord::new(0, 0);
    let t1 = TileCoord::new(1, 0);

    // 1. Load t0 Planar (epoch 1, unmodified source-backed -> Tier 2) and t0 Interleaved (clean -> Tier 1).
    let _ = store.read_tile(RepKind::Planar, t0).unwrap();
    let _ = store.read_tile(RepKind::Interleaved, t0).unwrap();
    // 2. Load t1 Interleaved (Tier 1) and then write t1 Planar (epoch 2, dirty auth; t1 Interleaved becomes STALE Tier 0!).
    let _ = store.read_tile(RepKind::Interleaved, t1).unwrap();
    store
        .write_tile(
            RepKind::Planar,
            t1,
            TileData::from_u8(vec![33u8; tile_bytes as usize]),
        )
        .unwrap();

    // Live slots (4 * 16 KiB = 64 KiB == hard_budget):
    //   - t1 Interleaved: Tier 0 (stale non-authoritative)
    //   - t0 Interleaved: Tier 1 (clean secondary)
    //   - t0 Planar:      Tier 2 (unmodified source-backed)
    //   - t1 Planar:      Dirty authoritative (non-evictable)
    assert_eq!(pool.live_bytes(), tile_bytes * 4);

    // Trigger 1 allocation (read t1 Tiled -> 16 KiB): MUST evict Tier 0 (t1 Interleaved) first!
    let _ = store.read_tile(RepKind::Tiled, t1).unwrap();
    assert!(!store.is_resident(RepKind::Interleaved, t1).unwrap());
    assert!(store.is_resident(RepKind::Interleaved, t0).unwrap());
    assert!(store.is_resident(RepKind::Planar, t0).unwrap());
    assert_eq!(pool.live_bytes(), tile_bytes * 4);

    // Now t1 Tiled is CleanSecondary (Tier 1, newer access), t0 Interleaved is CleanSecondary (Tier 1, older access).
    // Trigger 1 allocation (read t0 Tiled): MUST evict Tier 1 oldest (t0 Interleaved) before Tier 2 (t0 Planar)!
    let _ = store.read_tile(RepKind::Tiled, t0).unwrap();
    assert!(!store.is_resident(RepKind::Interleaved, t0).unwrap());
    assert!(store.is_resident(RepKind::Tiled, t1).unwrap());
    assert!(store.is_resident(RepKind::Planar, t0).unwrap());

    // Now shrink pressure test: write t0 Tiled (dirty) and t1 Tiled (already dirty) -> wait: let's test Tier 2 eviction + reload!
    // Read t0 Interleaved -> must evict Tier 1 (t1 Tiled) first, leaving t0 Planar (Tier 2) intact.
    let _ = store.read_tile(RepKind::Interleaved, t0).unwrap();
    assert!(!store.is_resident(RepKind::Tiled, t1).unwrap());
    assert!(store.is_resident(RepKind::Planar, t0).unwrap());

    // Now fill a second store sharing `pool` with 3 dirty authoritative tiles to force Tier 2 eviction of t0 Planar,
    // and then verify 4th dirty tile fails closed with BudgetExceeded(LiveBytes)!
    let mut spec2 = rgba8_spec(256, 64); // 4x1 tiles
    spec2.tile_grid = Some(TileGridSpec::default());
    let store2 = ImageStore::with_pool(spec2, Arc::clone(&pool)).expect("store2");
    store2
        .write_tile(
            RepKind::Planar,
            TileCoord::new(0, 0),
            TileData::from_u8(vec![1u8; tile_bytes as usize]),
        )
        .unwrap();
    store2
        .write_tile(
            RepKind::Planar,
            TileCoord::new(1, 0),
            TileData::from_u8(vec![2u8; tile_bytes as usize]),
        )
        .unwrap();
    // Both Tier 1 clean secondary replicas (t0 Tiled, t0 Interleaved) evicted first; t0 Planar (Tier 2) stays resident.
    assert!(!store.is_resident(RepKind::Tiled, t0).unwrap());
    assert!(!store.is_resident(RepKind::Interleaved, t0).unwrap());
    assert!(store.is_resident(RepKind::Planar, t0).unwrap());

    store2
        .write_tile(
            RepKind::Planar,
            TileCoord::new(2, 0),
            TileData::from_u8(vec![3u8; tile_bytes as usize]),
        )
        .unwrap();
    // Third dirty tile forces Tier 2 eviction of t0 Planar!
    assert!(!store.is_resident(RepKind::Planar, t0).unwrap());
    // Now pool holds 4 dirty authoritative tiles (t1 Planar in store + 3 tiles in store2 == 64 KiB).
    // Attempting a 4th dirty tile in store2 MUST fail closed with BudgetExceeded(LiveBytes).
    let err = store2
        .write_tile(
            RepKind::Planar,
            TileCoord::new(3, 0),
            TileData::from_u8(vec![4u8; tile_bytes as usize]),
        )
        .expect_err("dirty tiles must fail closed");
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        }
    ));
    assert_eq!(pool.live_bytes(), tile_bytes * 4);

    // Drop store2 (releases 3 dirty tiles), then reading t0 Planar transparently reloads from TileSource!
    drop(store2);
    let prev_loads = load_count.load(Ordering::Relaxed);
    let reloaded = store.read_tile(RepKind::Planar, t0).unwrap();
    assert_eq!(reloaded.as_u8().unwrap()[0], 11);
    assert_eq!(load_count.load(Ordering::Relaxed), prev_loads + 1);
}

#[test]
fn wasm32_budget_clamp_enforced_strictly_below_4gib() {
    let (soft, hard) =
        StorePool::clamp_watermarks_for_wasm32(6 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024);
    assert_eq!(hard, WASM32_MAX_LIVE_BYTES);
    assert_eq!(soft, WASM32_MAX_LIVE_BYTES);
    assert!(hard < 4 * 1024 * 1024 * 1024);
}

#[test]
fn idle_sync_policy_and_cooperative_budget_and_unread_tracking() {
    let tile_bytes = 64 * 64 * 4u64;
    let pool = StorePool::with_watermarks(tile_bytes * 6, tile_bytes * 8).expect("pool");
    let store = ImageStore::with_pool(rgba8_spec(128, 64), pool).expect("store");
    let t0 = TileCoord::new(0, 0);
    let t1 = TileCoord::new(1, 0);

    store
        .write_tile(
            RepKind::Planar,
            t0,
            TileData::from_u8(vec![5u8; tile_bytes as usize]),
        )
        .unwrap();
    store
        .write_tile(
            RepKind::Planar,
            t1,
            TileData::from_u8(vec![6u8; tile_bytes as usize]),
        )
        .unwrap();

    // Default policy Off: zero idle work.
    let rep_off = store.step_idle_sync(50_000).unwrap();
    assert_eq!(rep_off.tiles_synced, 0);

    // Enable Adaptive with 20ms quiet window, quantum = 1.
    store
        .set_idle_policy(IdleSyncPolicy::Adaptive {
            quiet_window_ms: 20,
            tile_quantum: 1,
            max_pool_fraction: 0.75,
        })
        .unwrap();
    store.hint_prepare(RepKind::Interleaved).unwrap();

    // Before quiet window elapses: zero work.
    let too_soon = store.step_idle_sync(50_000).unwrap();
    assert_eq!(too_soon.tiles_synced, 0);

    // Advance clock past quiet window: cooperative step syncs exactly tile_quantum = 1 dirty Pyramid tile.
    store.advance_idle_clock_ms(25);
    let step1 = store.step_idle_sync(50_000).unwrap();
    assert_eq!(step1.tiles_synced, 1);

    // Step again to finish 2nd dirty Pyramid tile, then 3rd/4th steps sync hinted Interleaved tiles.
    let step2 = store.step_idle_sync(50_000).unwrap();
    assert_eq!(step2.tiles_synced, 1);
    let step3 = store.step_idle_sync(50_000).unwrap();
    assert_eq!(step3.tiles_synced, 1);
    let step4 = store.step_idle_sync(50_000).unwrap();
    assert_eq!(step4.tiles_synced, 1);

    let snap = store.telemetry();
    assert_eq!(snap.tiles_synced_idle, 4);
    assert_eq!(snap.tiles_synced_unread, 4);

    // Foreground reads all 4 idle-synced tiles -> hits without fg conversion, unread drops to 0!
    let _ = store.read_tile(RepKind::Pyramid, t0).unwrap();
    let _ = store.read_tile(RepKind::Pyramid, t1).unwrap();
    let _ = store.read_tile(RepKind::Interleaved, t0).unwrap();
    let _ = store.read_tile(RepKind::Interleaved, t1).unwrap();
    let snap_after = store.telemetry();
    assert_eq!(snap_after.tiles_converted_fg, 0);
    assert_eq!(snap_after.tiles_synced_unread, 0);
    assert_eq!(snap_after.wasted_sync_ratio(), 0.0);

    // Active FgGuard causes immediate non-blocking preemption.
    store
        .write_tile(
            RepKind::Planar,
            t0,
            TileData::from_u8(vec![7u8; tile_bytes as usize]),
        )
        .unwrap();
    store.advance_idle_clock_ms(30);
    {
        let _fg = store.enter_fg();
        let preempted = store.step_idle_sync(50_000).unwrap();
        assert!(preempted.pre_empted);
        assert_eq!(preempted.tiles_synced, 0);
    }
}

#[test]
fn deterministic_fg_write_preempts_inflight_idle_cas() {
    let tile_bytes = 64 * 64 * 4usize;
    let store = ImageStore::new(rgba8_spec(64, 64), ResourceBudget::default()).expect("store");
    let coord = TileCoord::new(0, 0);
    store
        .write_tile(
            RepKind::Planar,
            coord,
            TileData::from_u8(vec![10u8; tile_bytes]),
        )
        .unwrap();
    store
        .set_idle_policy(IdleSyncPolicy::Adaptive {
            quiet_window_ms: 0,
            tile_quantum: 4,
            max_pool_fraction: 0.9,
        })
        .unwrap();
    store.hint_prepare(RepKind::Interleaved).unwrap();

    // Pause idle worker right after converting epoch 2 and right before CAS publication.
    // Use channels rather than Barriers so an early return or panic disconnects and fails
    // immediately instead of deadlocking the peer thread.
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (proceed_tx, proceed_rx) = mpsc::channel::<()>();
    let hooked_once_idle = Arc::new(AtomicBool::new(false));

    let store_idle = store.clone();
    std::thread::scope(|s| {
        let idle_handle = s.spawn(move || {
            store_idle
                .step_idle_sync_internal(100_000, &|| {
                    if !hooked_once_idle.swap(true, Ordering::AcqRel) {
                        let _ = entered_tx.send(());
                        let _ = proceed_rx.recv();
                    }
                })
                .unwrap()
        });

        entered_rx
            .recv()
            .expect("idle sync must reach pre-CAS publication hook");
        // Foreground overwrites with 99 while idle worker holds converted epoch-2 scratch buffer!
        store
            .write_tile(
                RepKind::Planar,
                coord,
                TileData::from_u8(vec![99u8; tile_bytes]),
            )
            .unwrap();
        let _ = proceed_tx.send(());

        let report = idle_handle.join().unwrap();
        assert!(report.tiles_aborted_cas >= 1);
    });

    let snap = store.telemetry();
    assert!(snap.tiles_aborted_cas >= 1);
    assert!(snap.redundant_conversion_bytes > 0);
    // Verify zero stale epoch-2 corruption: Pyramid & Interleaved must reflect 99, NEVER 10!
    let interleaved = store.read_tile(RepKind::Interleaved, coord).unwrap();
    assert!(interleaved.as_u8().unwrap().iter().all(|&b| b == 99));
}

#[test]
fn multithreaded_concurrent_writes_reads_and_idle_sync_zero_corruption() {
    let tile_bytes = 64 * 64 * 4usize;
    let pool = StorePool::with_watermarks(1024 * 1024, 2 * 1024 * 1024).expect("pool");
    let store = ImageStore::with_pool(rgba8_spec(256, 256), Arc::clone(&pool)).expect("store");
    for ty in 0..4 {
        for tx in 0..4 {
            store
                .write_tile(
                    RepKind::Planar,
                    TileCoord::new(tx, ty),
                    TileData::from_u8(vec![1u8; tile_bytes]),
                )
                .unwrap();
        }
    }
    store
        .set_idle_policy(IdleSyncPolicy::Adaptive {
            quiet_window_ms: 0,
            tile_quantum: 8,
            max_pool_fraction: 0.75,
        })
        .unwrap();
    store.hint_prepare(RepKind::Interleaved).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        for w in 0..2 {
            let st = store.clone();
            let stop_w = Arc::clone(&stop);
            s.spawn(move || {
                for iter in 0..80u32 {
                    let coord = TileCoord::new((iter + w) % 4, (iter / 4) % 4);
                    // Fill entire tile with uniform byte pattern so any torn read is immediately detectable.
                    let val = (((iter + 1) * 17 + w * 3) & 0xFF) as u8;
                    let rep = if iter % 2 == 0 {
                        RepKind::Planar
                    } else {
                        RepKind::Interleaved
                    };
                    st.write_tile(rep, coord, TileData::from_u8(vec![val; tile_bytes]))
                        .unwrap();

                    let read_rep = if iter % 3 == 0 {
                        RepKind::Tiled
                    } else {
                        RepKind::Interleaved
                    };
                    let data = st.read_tile(read_rep, coord).unwrap();
                    let slice = data.as_u8().unwrap();
                    let first = slice[0];
                    assert!(
                        slice.iter().all(|&b| b == first),
                        "torn tile read detected!"
                    );
                }
                stop_w.store(true, Ordering::Release);
            });
        }

        for _ in 0..2 {
            let st = store.clone();
            let stop_i = Arc::clone(&stop);
            s.spawn(move || {
                while !stop_i.load(Ordering::Acquire) {
                    let _ = st.step_idle_sync(5_000).unwrap();
                }
            });
        }
    });

    assert!(pool.live_bytes() <= pool.hard_budget());
}

#[test]
fn out_of_bounds_and_invalid_inputs_fail_cleanly() {
    let store = ImageStore::new(rgba8_spec(64, 64), ResourceBudget::default()).expect("store");
    let oob = TileCoord::new(1, 0);
    assert!(matches!(
        store.read_tile(RepKind::Planar, oob),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        store.write_tile(
            RepKind::Planar,
            TileCoord::new(0, 0),
            TileData::from_u8(vec![0u8; 16])
        ),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        store.set_idle_policy(IdleSyncPolicy::Adaptive {
            quiet_window_ms: 0,
            tile_quantum: 0,
            max_pool_fraction: 0.5,
        }),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        StorePool::with_watermarks(0, 1024),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        StorePool::with_watermarks(2048, 1024),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[test]
fn overwrite_at_full_budget_trim_to_soft_and_redundant_conversion_telemetry() {
    let tile_bytes = 64 * 64 * 4u64;
    let pool = StorePool::with_watermarks(tile_bytes, tile_bytes * 2).expect("pool");
    let store = ImageStore::with_pool(rgba8_spec(64, 64), Arc::clone(&pool)).expect("store");
    let coord = TileCoord::new(0, 0);

    // 1. Seed 1 tile (16 KiB) + read Interleaved (16 KiB) => 32 KiB == hard_budget.
    store
        .seed_source_tile(
            RepKind::Planar,
            coord,
            TileData::from_u8(vec![42u8; tile_bytes as usize]),
        )
        .unwrap();
    let _ = store.read_tile(RepKind::Interleaved, coord).unwrap();
    assert_eq!(pool.live_bytes(), tile_bytes * 2);

    // 2. trim_to_soft_watermark drops clean secondary Interleaved back to 16 KiB (soft_watermark).
    let freed = pool.trim_to_soft_watermark();
    assert_eq!(freed, tile_bytes);
    assert_eq!(pool.live_bytes(), tile_bytes);
    assert!(!store.is_resident(RepKind::Interleaved, coord).unwrap());

    // 3. Re-reading Interleaved at the same epoch records redundant_conversion_bytes!
    let _ = store.read_tile(RepKind::Interleaved, coord).unwrap();
    let snap = store.telemetry();
    assert_eq!(snap.redundant_conversion_bytes, tile_bytes);
    assert_eq!(snap.eviction_count, 1);

    // 4. Dirty overwrite of Planar at 100% hard_budget evicts Interleaved (Tier 1)? No, Planar is existing!
    // Wait: Planar is 16 KiB in-place so net delta is 0 -> succeeds even at 100% hard_budget!
    store
        .write_tile(
            RepKind::Planar,
            coord,
            TileData::from_u8(vec![88u8; tile_bytes as usize]),
        )
        .unwrap();
    assert_eq!(pool.live_bytes(), tile_bytes * 2);
}

#[test]
fn one_by_one_pyramid_and_concurrent_mutate_tile_region_serialize() {
    let spec_1x1 = ImageSpec::new(1, 1, PixelFormat::GRAY8).expect("1x1");
    let store_1x1 = ImageStore::new(spec_1x1, ResourceBudget::default()).expect("store 1x1");
    let c0 = TileCoord::new(0, 0);
    store_1x1
        .write_tile(RepKind::Planar, c0, TileData::from_u8(vec![123u8]))
        .unwrap();
    let pyr = store_1x1.read_tile(RepKind::Pyramid, c0).unwrap();
    assert_eq!(pyr.as_u8().unwrap(), &[123u8]);

    // Concurrent mutate_tile_region on the same tile serializes cleanly with zero lost updates.
    let tile_bytes = 64 * 64 * 4usize;
    let store = ImageStore::new(rgba8_spec(64, 64), ResourceBudget::default()).expect("store");
    store
        .write_tile(
            RepKind::Planar,
            c0,
            TileData::from_u8(vec![0u8; tile_bytes]),
        )
        .unwrap();

    std::thread::scope(|s| {
        for _ in 0..4 {
            let st = store.clone();
            s.spawn(move || {
                for _ in 0..10 {
                    st.mutate_tile_region(RepKind::Planar, c0, (0, 0, 8, 8), |base, _, _| {
                        let mut next = base.as_u8().unwrap().to_vec();
                        next[0] = next[0].saturating_add(1);
                        Ok(TileData::from_u8(next))
                    })
                    .unwrap();
                }
            });
        }
    });

    let final_data = store.read_tile(RepKind::Planar, c0).unwrap();
    assert_eq!(final_data.as_u8().unwrap()[0], 40);
    assert_eq!(store.auth_epoch(c0).unwrap(), 42);
}

#[test]
fn p0_p1_concurrent_reserve_cross_rep_reads_and_drop_never_leak_or_exceed_hard_budget() {
    // 1. Concurrent StorePool::reserve fast-path + slow-path stress: peak_live_bytes <= hard_budget.
    let pool = StorePool::with_watermarks(64, 100).expect("pool");
    std::thread::scope(|s| {
        for tid in 0..4u64 {
            let p = Arc::clone(&pool);
            s.spawn(move || {
                for iter in 0..200u64 {
                    let amt = if (iter + tid).is_multiple_of(2) {
                        25
                    } else {
                        40
                    };
                    if p.reserve(amt).is_ok() {
                        assert!(p.live_bytes() <= p.hard_budget());
                        p.release(amt);
                    }
                }
            });
        }
    });
    assert!(pool.peak_live_bytes() <= pool.hard_budget());
    assert_eq!(pool.live_bytes(), 0);

    // 2. Concurrent write_tile + cross-rep read_tile on sourceless store:
    //    - zero spurious MalformedContainer("uninitialized")
    //    - zero live_bytes leak after drop
    let tile_bytes = 64 * 64 * 4usize;
    let store_pool = StorePool::with_watermarks(256 * 1024, 512 * 1024).expect("store pool");
    let store = ImageStore::with_pool(rgba8_spec(64, 64), Arc::clone(&store_pool)).expect("store");
    let c0 = TileCoord::new(0, 0);
    store
        .seed_source_tile(
            RepKind::Planar,
            c0,
            TileData::from_u8(vec![1u8; tile_bytes]),
        )
        .unwrap();

    std::thread::scope(|s| {
        for w in 0..2u8 {
            let st = store.clone();
            s.spawn(move || {
                for i in 0..80u8 {
                    let rep = if (i + w).is_multiple_of(2) {
                        RepKind::Interleaved
                    } else {
                        RepKind::Planar
                    };
                    st.write_tile(
                        rep,
                        c0,
                        TileData::from_u8(vec![i.wrapping_add(2); tile_bytes]),
                    )
                    .unwrap();
                }
            });
        }
        for _ in 0..2 {
            let st = store.clone();
            s.spawn(move || {
                for i in 0..80u32 {
                    let rep = match i % 3 {
                        0 => RepKind::Interleaved,
                        1 => RepKind::Tiled,
                        _ => RepKind::Pyramid,
                    };
                    let _ = st
                        .read_tile(rep, c0)
                        .expect("must never fail on initialized tile");
                }
            });
        }
    });

    drop(store);
    assert_eq!(store_pool.live_bytes(), 0);
}

#[test]
fn p1_mutate_consumes_idle_unread_and_p2_f32_hdr_pyramid_no_overflow() {
    // 1. mutate_tile_region on an idle-synced slot decrements tiles_synced_unread.
    let tile_bytes = 64 * 64 * 4usize;
    let store = ImageStore::new(rgba8_spec(64, 64), ResourceBudget::default()).expect("store");
    let c0 = TileCoord::new(0, 0);
    store
        .write_tile(
            RepKind::Planar,
            c0,
            TileData::from_u8(vec![10u8; tile_bytes]),
        )
        .unwrap();
    store
        .set_idle_policy(IdleSyncPolicy::Adaptive {
            quiet_window_ms: 0,
            tile_quantum: 4,
            max_pool_fraction: 0.9,
        })
        .unwrap();
    store.hint_prepare(RepKind::Interleaved).unwrap();
    let step = store.step_idle_sync(50_000).unwrap();
    assert_eq!(step.tiles_synced, 2); // Pyramid + Interleaved
    assert_eq!(store.telemetry().tiles_synced_unread, 2);

    store
        .mutate_tile_region(RepKind::Interleaved, c0, (0, 0, 8, 8), |base, _, _| {
            let mut next = base.as_u8().unwrap().to_vec();
            next[0] = 55;
            Ok(TileData::from_u8(next))
        })
        .unwrap();
    assert_eq!(store.telemetry().tiles_synced_unread, 1);

    // 2. P2: F32 2x2 box average uses f64 accumulator so large HDR floats stay finite.
    let hdr_fmt =
        PixelFormat::new(ChannelLayout::Gray, SampleType::F32, BitDepth::B32, false).unwrap();
    let hdr_store = ImageStore::new(
        ImageSpec::new(2, 2, hdr_fmt).unwrap(),
        ResourceBudget::default(),
    )
    .unwrap();
    let big = f32::MAX * 0.5;
    hdr_store
        .write_tile(
            RepKind::Planar,
            c0,
            TileData::from_f32(vec![big, big, big, big]),
        )
        .unwrap();
    let pyr = hdr_store.read_tile(RepKind::Pyramid, c0).unwrap();
    let avg = pyr.as_f32().unwrap()[0];
    assert!(avg.is_finite());
    assert!((avg - big).abs() <= big * 1e-6);
}

#[test]
fn step_idle_sync_with_hook_preempts_on_enter_fg_without_leaking() {
    let tile_bytes = 64 * 64 * 4usize;
    let pool = StorePool::with_watermarks(256 * 1024, 512 * 1024).expect("pool");
    let store = ImageStore::with_pool(rgba8_spec(64, 64), Arc::clone(&pool)).expect("store");
    let coord = TileCoord::new(0, 0);
    store
        .seed_source_tile(
            RepKind::Interleaved,
            coord,
            TileData::from_u8(vec![42u8; tile_bytes]),
        )
        .unwrap();
    store
        .set_idle_policy(IdleSyncPolicy::adaptive_default())
        .unwrap();
    store.hint_prepare(RepKind::Planar).unwrap();
    store.advance_idle_clock_ms(50);

    let in_flight = AtomicBool::new(false);
    let fg_entered = AtomicBool::new(false);
    let bg_done = AtomicBool::new(false);
    let hooked_once = AtomicBool::new(false);

    std::thread::scope(|s| {
        let bg = s.spawn(|| {
            let res = store.step_idle_sync_with_hook(5_000_000, &|| {
                if !hooked_once.swap(true, Ordering::AcqRel) {
                    in_flight.store(true, Ordering::Release);
                    while !fg_entered.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                }
            });
            bg_done.store(true, Ordering::Release);
            res.unwrap()
        });

        while !in_flight.load(Ordering::Acquire)
            && !bg_done.load(Ordering::Acquire)
            && !bg.is_finished()
        {
            std::hint::spin_loop();
        }
        assert!(in_flight.load(Ordering::Acquire));
        let fg_guard = store.enter_fg();
        fg_entered.store(true, Ordering::Release);
        let report = bg.join().unwrap();
        drop(fg_guard);

        assert!(report.pre_empted);
        assert_eq!(report.tiles_synced, 0);
        assert_eq!(report.tiles_aborted_cas, 1);
    });

    assert_eq!(pool.live_bytes(), tile_bytes as u64);
    drop(store);
    assert_eq!(pool.live_bytes(), 0);
}
