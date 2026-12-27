#![forbid(unsafe_code)]

//! Property-based invariants for `libimg-store` modeling Lightroom-style interactive
//! proxy (`RepKind::Pyramid`) and full-resolution (`Interleaved`, `Planar`, `Tiled`,
//! `CfaMosaic`) tile caching:
//! - exact reference-model coherence across arbitrary `proptest!` action sequences,
//! - monotonic 64-bit `auth_epoch` bumps, stale-view invalidation, and `mip_damage` tracking,
//! - partial ROI reads touching strictly the intersecting tiles (including odd edge tiles),
//! - tight-watermark eviction preserving dirty authoritative tiles & zero-leak drop accounting,
//! - deterministic hook-driven CAS aborts and multi-threaded concurrent CAS coherence.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use half::f16;
use libimg_core::{
    BudgetKind, CfaPattern, ChannelLayout, ImageSpec, ImgError, PixelFormat, ResourceBudget,
    SampleType, TileGridSpec,
};
use libimg_store::{
    FnTileSource, IdleSyncPolicy, ImageStore, MipDamage, RepKind, StorePool, TileCoord, TileData,
    expected_sample_count, f16_bits_to_f32, f32_to_f16_bits, pyramid_level_dims,
};
use proptest::prelude::*;

fn prop_config(default_cases: u32) -> ProptestConfig {
    let mut cfg = if std::env::var_os("PROPTEST_CASES").is_some() {
        ProptestConfig::default()
    } else {
        ProptestConfig::with_cases(default_cases)
    };
    cfg.failure_persistence = None;
    cfg
}

fn make_spec(w: u32, h: u32, tw: u32, th: u32, fmt: PixelFormat) -> ImageSpec {
    let mut spec = ImageSpec::new(w, h, fmt).expect("valid ImageSpec");
    spec.tile_grid = Some(TileGridSpec::new(tw, th).expect("valid TileGridSpec"));
    spec
}

fn aos_to_soa_u8(aos: &[u8], tw: u32, th: u32, ch: usize) -> Vec<u8> {
    let px = (tw as usize) * (th as usize);
    let mut soa = vec![0u8; px * ch];
    for i in 0..px {
        for c in 0..ch {
            soa[c * px + i] = aos[i * ch + c];
        }
    }
    soa
}

fn soa_to_aos_u8(soa: &[u8], tw: u32, th: u32, ch: usize) -> Vec<u8> {
    let px = (tw as usize) * (th as usize);
    let mut aos = vec![0u8; px * ch];
    for i in 0..px {
        for c in 0..ch {
            aos[i * ch + c] = soa[c * px + i];
        }
    }
    aos
}

/// Independent reference 2x2 clamped-edge box-downsampled pyramid matching `RepKind::Pyramid`.
fn expected_pyramid_u8(aos: &[u8], tw: u32, th: u32, ch: usize) -> Vec<u8> {
    let levels = pyramid_level_dims(tw, th).expect("pyramid_level_dims");
    let mut prev = aos_to_soa_u8(aos, tw, th, ch);
    let (mut pw, mut ph) = (tw as usize, th as usize);
    let mut out = Vec::new();
    for (lw_u, lh_u) in levels {
        let (lw, lh) = (lw_u as usize, lh_u as usize);
        let mut next = vec![0u8; lw * lh * ch];
        for c in 0..ch {
            let pp = &prev[c * pw * ph..(c + 1) * pw * ph];
            let np = &mut next[c * lw * lh..(c + 1) * lw * lh];
            for y in 0..lh {
                let sy0 = (y * 2).min(ph - 1);
                let sy1 = (y * 2 + 1).min(ph - 1);
                for x in 0..lw {
                    let sx0 = (x * 2).min(pw - 1);
                    let sx1 = (x * 2 + 1).min(pw - 1);
                    let s = u32::from(pp[sy0 * pw + sx0])
                        + u32::from(pp[sy0 * pw + sx1])
                        + u32::from(pp[sy1 * pw + sx0])
                        + u32::from(pp[sy1 * pw + sx1]);
                    np[y * lw + x] = ((s + 2) / 4) as u8;
                }
            }
        }
        out.extend_from_slice(&next);
        prev = next;
        pw = lw;
        ph = lh;
    }
    out
}

fn expected_rep_u8(rep: RepKind, aos: &[u8], tw: u32, th: u32, ch: usize) -> Vec<u8> {
    match rep {
        RepKind::Interleaved => aos.to_vec(),
        RepKind::Planar | RepKind::Tiled | RepKind::CfaMosaic => aos_to_soa_u8(aos, tw, th, ch),
        RepKind::Pyramid => expected_pyramid_u8(aos, tw, th, ch),
    }
}

fn pattern_aos_u8(tw: u32, th: u32, ch: usize, tag: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity((tw as usize) * (th as usize) * ch);
    for y in 0..th {
        for x in 0..tw {
            for c in 0..ch {
                let v = tag
                    .wrapping_mul(31)
                    .wrapping_add((x as u8).wrapping_mul(7))
                    .wrapping_add((y as u8).wrapping_mul(13))
                    .wrapping_add((c as u8).wrapping_mul(53));
                out.push(v);
            }
        }
    }
    out
}

fn source_tag(coord: TileCoord) -> u8 {
    ((coord.tx * 17 + coord.ty * 29 + 1) & 0xFF) as u8
}

#[derive(Debug, Clone)]
enum StoreAction {
    Read {
        rep: RepKind,
        tx: u8,
        ty: u8,
    },
    Write {
        rep: RepKind,
        tx: u8,
        ty: u8,
        tag: u8,
    },
    MutateRegion {
        rep: RepKind,
        tx: u8,
        ty: u8,
        rx: u8,
        ry: u8,
        rw: u8,
        rh: u8,
        val: u8,
    },
    HintPrepare(RepKind),
    IdleSync {
        advance_ms: u64,
        budget_us: u64,
    },
    IdleSyncUnderFg,
    IdleSyncWithCasWrite {
        tx: u8,
        ty: u8,
        tag: u8,
    },
    TrimSoft,
}

fn arb_writable_rep() -> impl Strategy<Value = RepKind> {
    prop_oneof![
        Just(RepKind::Interleaved),
        Just(RepKind::Planar),
        Just(RepKind::Tiled),
    ]
}

fn arb_readable_rep() -> impl Strategy<Value = RepKind> {
    prop_oneof![
        Just(RepKind::Interleaved),
        Just(RepKind::Planar),
        Just(RepKind::Tiled),
        Just(RepKind::Pyramid),
    ]
}

fn arb_action() -> impl Strategy<Value = StoreAction> {
    prop_oneof![
        4 => (arb_readable_rep(), any::<u8>(), any::<u8>())
            .prop_map(|(rep, tx, ty)| StoreAction::Read { rep, tx, ty }),
        3 => (arb_writable_rep(), any::<u8>(), any::<u8>(), any::<u8>())
            .prop_map(|(rep, tx, ty, tag)| StoreAction::Write { rep, tx, ty, tag }),
        3 => (
            arb_writable_rep(),
            any::<u8>(),
            any::<u8>(),
            any::<u8>(),
            any::<u8>(),
            any::<u8>(),
            any::<u8>(),
            any::<u8>(),
        )
            .prop_map(|(rep, tx, ty, rx, ry, rw, rh, val)| StoreAction::MutateRegion {
                rep, tx, ty, rx, ry, rw, rh, val,
            }),
        1 => arb_readable_rep().prop_map(StoreAction::HintPrepare),
        2 => (prop::sample::select(vec![0u64, 5, 60, 200]), prop::sample::select(vec![0u64, 500, 50_000]))
            .prop_map(|(advance_ms, budget_us)| StoreAction::IdleSync { advance_ms, budget_us }),
        1 => Just(StoreAction::IdleSyncUnderFg),
        1 => (any::<u8>(), any::<u8>(), any::<u8>())
            .prop_map(|(tx, ty, tag)| StoreAction::IdleSyncWithCasWrite { tx, ty, tag }),
        1 => Just(StoreAction::TrimSoft),
    ]
}

#[test]
fn proxy_pyramid_and_fullres_across_all_4_dtypes_and_cfa_odd_tiles() {
    let cases = [
        (PixelFormat::RGBA8, SampleType::U8),
        (PixelFormat::RGBA16, SampleType::U16),
        (PixelFormat::RGBA_F16, SampleType::F16),
        (PixelFormat::RGBA_F32, SampleType::F32),
        (
            PixelFormat::new(
                ChannelLayout::Cfa {
                    pattern: CfaPattern::Rggb,
                },
                SampleType::U16,
                SampleType::U16.bit_depth(),
                false,
            )
            .unwrap(),
            SampleType::U16,
        ),
    ];

    for (fmt, dtype) in cases {
        // 13x9 with 8x5 tiles -> 2x2 grid with odd partial edge tiles (8x5, 5x5, 8x4, 5x4).
        let spec = make_spec(13, 9, 8, 5, fmt);
        let pool = StorePool::from_budget(ResourceBudget::default()).unwrap();
        let store = ImageStore::with_pool(spec.clone(), Arc::clone(&pool)).unwrap();
        let grid = store.grid();
        let (cols, rows) = store.grid_dims();
        assert_eq!((cols, rows), (2, 2));
        let ch = fmt.channel_count();

        for ty in 0..rows {
            for tx in 0..cols {
                let c = TileCoord::new(tx, ty);
                let (_, _, tw, th) = c.pixel_rect(&spec, &grid).unwrap();
                let n = expected_sample_count(RepKind::Interleaved, tw, th, ch).unwrap();
                let data = match dtype {
                    SampleType::U8 => TileData::from_u8(vec![123u8; n]),
                    SampleType::U16 => TileData::from_u16(vec![40_000u16; n]),
                    SampleType::F16 => TileData::from_f16_bits(vec![f32_to_f16_bits(0.75); n]),
                    SampleType::F32 => TileData::from_f32(vec![1.5f32; n]),
                };
                let ep = store
                    .write_tile(RepKind::Interleaved, c, data.clone())
                    .unwrap();
                assert_eq!(store.mip_damage(c).unwrap(), MipDamage::ALL);

                // Writing or mutating derived Pyramid must be rejected cleanly.
                let pyr_n = expected_sample_count(RepKind::Pyramid, tw, th, ch).unwrap();
                assert!(matches!(
                    store.write_tile(RepKind::Pyramid, c, TileData::new_zeroed(dtype, pyr_n)),
                    Err(ImgError::UnsupportedFeature { .. })
                ));
                assert!(matches!(
                    store.mutate_tile_region(RepKind::Pyramid, c, (0, 0, 1, 1), |d, _, _| Ok(
                        d.clone()
                    )),
                    Err(ImgError::UnsupportedFeature { .. })
                ));

                // Constant tile's pyramid proxy preserves the exact constant at every mip level.
                let pyr = store.read_tile(RepKind::Pyramid, c).unwrap();
                assert_eq!(pyr.sample_count(), pyr_n);
                assert_eq!(store.view_epoch(RepKind::Pyramid, c).unwrap(), ep);
                assert_eq!(store.mip_damage(c).unwrap(), 0);
                match pyr {
                    TileData::U8(v) => assert!(v.iter().all(|&x| x == 123)),
                    TileData::U16(v) => assert!(v.iter().all(|&x| x == 40_000)),
                    TileData::F16(v) => {
                        let exp = f16::from_f32(0.75).to_bits();
                        assert!(v.iter().all(|&x| x == exp));
                    }
                    TileData::F32(v) => assert!(v.iter().all(|&x| x == 1.5)),
                }

                // Planar -> Interleaved round-trip and CfaMosaic compatibility.
                let planar = store.read_tile(RepKind::Planar, c).unwrap();
                assert_eq!(planar.sample_count(), n);
                if ch == 1 {
                    let cfa = store.read_tile(RepKind::CfaMosaic, c).unwrap();
                    assert_eq!(cfa.sample_count(), n);
                } else {
                    assert!(matches!(
                        store.read_tile(RepKind::CfaMosaic, c),
                        Err(ImgError::UnsupportedFeature { .. })
                    ));
                }
            }
        }
        drop(store);
        assert_eq!(pool.live_bytes(), 0);
    }
}

#[test]
fn deterministic_cas_abort_never_publishes_stale_proxy_or_secondary() {
    let spec = make_spec(16, 16, 16, 16, PixelFormat::RGBA8);
    let pool = StorePool::with_watermarks(64 * 1024, 128 * 1024).unwrap();
    let store = ImageStore::with_pool(spec, Arc::clone(&pool)).unwrap();
    store
        .set_idle_policy(IdleSyncPolicy::Adaptive {
            quiet_window_ms: 10,
            tile_quantum: 4,
            max_pool_fraction: 0.9,
        })
        .unwrap();

    let c = TileCoord::new(0, 0);
    let v1 = pattern_aos_u8(16, 16, 4, 1);
    let v2 = pattern_aos_u8(16, 16, 4, 2);
    let ep1 = store
        .write_tile(RepKind::Interleaved, c, TileData::from_u8(v1))
        .unwrap();
    store.hint_prepare(RepKind::Planar).unwrap();
    store.advance_idle_clock_ms(20);

    let fired = AtomicBool::new(false);
    let report = store
        .step_idle_sync_with_hook(100_000, &|| {
            if !fired.swap(true, Ordering::SeqCst) {
                store
                    .write_tile(RepKind::Interleaved, c, TileData::from_u8(v2.clone()))
                    .unwrap();
            }
        })
        .unwrap();

    assert!(fired.load(Ordering::SeqCst));
    assert!(
        report.tiles_aborted_cas >= 1,
        "expected CAS abort: {report:?}"
    );
    let ep2 = store.auth_epoch(c).unwrap();
    assert!(ep2 > ep1);
    // Subsequent proxy & planar reads must strictly observe v2 (never stale v1).
    let pyr = store.read_tile(RepKind::Pyramid, c).unwrap();
    assert_eq!(pyr.as_u8().unwrap(), expected_pyramid_u8(&v2, 16, 16, 4));
    let planar = store.read_tile(RepKind::Planar, c).unwrap();
    assert_eq!(planar.as_u8().unwrap(), aos_to_soa_u8(&v2, 16, 16, 4));
    drop(store);
    assert_eq!(pool.live_bytes(), 0);
}

proptest! {
    #![proptest_config(prop_config(64))]

    #[test]
    fn prop_partial_roi_reads_load_only_intersecting_tiles(
        w in 1u32..=45,
        h in 1u32..=45,
        tw in 1u32..=16,
        th in 1u32..=16,
        (fx, fy, fw, fh) in (any::<u8>(), any::<u8>(), any::<u8>(), any::<u8>()),
        rep in arb_readable_rep(),
    ) {
        let spec = make_spec(w, h, tw, th, PixelFormat::RGBA8);
        let grid = spec.tile_grid.unwrap();
        let loaded = Arc::new(Mutex::new(Vec::new()));
        let loaded_ref = Arc::clone(&loaded);
        let src_spec = spec.clone();
        let source = Arc::new(FnTileSource(move |coord: TileCoord| {
            loaded_ref.lock().unwrap().push(coord);
            let (_, _, cw, ch) = coord.pixel_rect(&src_spec, &grid)?;
            Ok((
                RepKind::Interleaved,
                TileData::from_u8(pattern_aos_u8(cw, ch, 4, source_tag(coord))),
            ))
        }));
        let pool = StorePool::from_budget(ResourceBudget::default()).unwrap();
        let store = ImageStore::with_source(spec.clone(), Arc::clone(&pool), source).unwrap();

        let rx = u32::from(fx) % w;
        let ry = u32::from(fy) % h;
        let rw = 1 + (u32::from(fw) % (w - rx));
        let rh = 1 + (u32::from(fh) % (h - ry));

        let tx0 = rx / tw;
        let ty0 = ry / th;
        let tx1 = (rx + rw - 1) / tw;
        let ty1 = (ry + rh - 1) / th;

        let mut expected_tiles = BTreeSet::new();
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let coord = TileCoord::new(tx, ty);
                expected_tiles.insert((tx, ty));
                let (x0, y0, cw, ch) = coord.pixel_rect(&spec, &grid).unwrap();
                prop_assert!(x0 + cw <= w && y0 + ch <= h);
                let got = store.read_tile(rep, coord).unwrap();
                let base = pattern_aos_u8(cw, ch, 4, source_tag(coord));
                prop_assert_eq!(got.as_u8().unwrap(), expected_rep_u8(rep, &base, cw, ch, 4));
                prop_assert_eq!(store.view_epoch(rep, coord).unwrap(), store.auth_epoch(coord).unwrap());
            }
        }

        // Re-reading the same ROI must be 100% cache hits with zero additional source loads.
        let count_after_first = loaded.lock().unwrap().len();
        prop_assert_eq!(count_after_first, expected_tiles.len());
        let hits_before = store.telemetry().cache_hits;
        for &(tx, ty) in &expected_tiles {
            let _ = store.read_tile(rep, TileCoord::new(tx, ty)).unwrap();
        }
        prop_assert_eq!(loaded.lock().unwrap().len(), count_after_first);
        prop_assert_eq!(
            store.telemetry().cache_hits - hits_before,
            expected_tiles.len() as u64
        );

        let actual_set: BTreeSet<(u32, u32)> =
            loaded.lock().unwrap().iter().map(|c| (c.tx, c.ty)).collect();
        prop_assert_eq!(actual_set, expected_tiles);

        // Out-of-bounds tile coord is rejected cleanly.
        let (cols, rows) = store.grid_dims();
        prop_assert!(store.read_tile(rep, TileCoord::new(cols, 0)).is_err());
        prop_assert!(store.read_tile(rep, TileCoord::new(0, rows)).is_err());

        drop(store);
        prop_assert_eq!(pool.live_bytes(), 0);
    }

    #[test]
    fn prop_proxy_fullres_state_machine_invariants(
        (w, h, tw, th) in prop::sample::select(vec![
            (1u32, 1, 4, 4),
            (13, 9, 4, 4),
            (17, 11, 8, 6),
            (19, 15, 7, 5),
        ]),
        tight_pool in any::<bool>(),
        actions in prop::collection::vec(arb_action(), 1..=40),
    ) {
        let spec = make_spec(w, h, tw, th, PixelFormat::RGBA8);
        let grid = spec.tile_grid.unwrap();
        let (cols, rows) = grid.grid_dims(w, h).unwrap();
        let full_bytes = u64::from(w) * u64::from(h) * 4;
        // Tight pool forces frequent eviction of stale/proxy/secondary/clean-source tiles
        // (and occasional BudgetExceeded when all tiles are dirty); generous pool lets idle sync run.
        let (soft, hard) = if tight_pool {
            let max_tile = u64::from(tw.min(w)) * u64::from(th.min(h)) * 4;
            let hard = (full_bytes + max_tile * 2).max(max_tile * 3);
            (hard / 2, hard)
        } else {
            let hard = (full_bytes * 6).max(4096);
            (hard * 3 / 4, hard)
        };
        let pool = StorePool::with_watermarks(soft, hard).unwrap();
        let src_spec = spec.clone();
        let source = Arc::new(FnTileSource(move |coord: TileCoord| {
            let (_, _, cw, ch) = coord.pixel_rect(&src_spec, &grid)?;
            Ok((
                RepKind::Interleaved,
                TileData::from_u8(pattern_aos_u8(cw, ch, 4, source_tag(coord))),
            ))
        }));
        let store = ImageStore::with_source(spec.clone(), Arc::clone(&pool), source).unwrap();
        store
            .set_idle_policy(IdleSyncPolicy::Adaptive {
                quiet_window_ms: 25,
                tile_quantum: 4,
                max_pool_fraction: 0.75,
            })
            .unwrap();

        // Reference model: canonical interleaved RGBA8 pixels + dirty flag + last epoch per tile.
        let n_tiles = (cols * rows) as usize;
        let mut model: Vec<Vec<u8>> = Vec::with_capacity(n_tiles);
        let mut dirty = vec![false; n_tiles];
        let mut min_epoch = vec![0u64; n_tiles];
        for ty in 0..rows {
            for tx in 0..cols {
                let c = TileCoord::new(tx, ty);
                let (_, _, cw, ch) = c.pixel_rect(&spec, &grid).unwrap();
                model.push(pattern_aos_u8(cw, ch, 4, source_tag(c)));
            }
        }

        let pick = |tx: u8, ty: u8| -> (TileCoord, usize, u32, u32) {
            let c = TileCoord::new(u32::from(tx) % cols, u32::from(ty) % rows);
            let idx = c.linear_index(cols, rows).unwrap();
            let (_, _, cw, ch) = c.pixel_rect(&spec, &grid).unwrap();
            (c, idx, cw, ch)
        };

        for action in actions {
            match action {
                StoreAction::Read { rep, tx, ty } => {
                    let (c, idx, cw, ch) = pick(tx, ty);
                    match store.read_tile(rep, c) {
                        Ok(data) => {
                            let exp = expected_rep_u8(rep, &model[idx], cw, ch, 4);
                            prop_assert_eq!(data.as_u8().unwrap(), exp.as_slice());
                            let ae = store.auth_epoch(c).unwrap();
                            prop_assert_eq!(store.view_epoch(rep, c).unwrap(), ae);
                            if rep == RepKind::Pyramid {
                                prop_assert_eq!(store.mip_damage(c).unwrap(), 0);
                            }
                        }
                        Err(ImgError::BudgetExceeded { kind: BudgetKind::LiveBytes, .. }) => {
                            prop_assert!(tight_pool, "unexpected OOM in generous pool");
                        }
                        Err(e) => panic!("unexpected read error: {e}"),
                    }
                }
                StoreAction::Write { rep, tx, ty, tag } => {
                    let (c, idx, cw, ch) = pick(tx, ty);
                    let prev_ep = store.auth_epoch(c).unwrap();
                    let aos = pattern_aos_u8(cw, ch, 4, tag);
                    let payload = expected_rep_u8(rep, &aos, cw, ch, 4);
                    match store.write_tile(rep, c, TileData::from_u8(payload)) {
                        Ok(new_ep) => {
                            prop_assert!(new_ep > prev_ep);
                            prop_assert_eq!(store.auth_rep(c).unwrap(), Some(rep));
                            prop_assert_eq!(store.view_epoch(rep, c).unwrap(), new_ep);
                            prop_assert_eq!(store.mip_damage(c).unwrap(), MipDamage::ALL);
                            for other in [RepKind::Interleaved, RepKind::Planar, RepKind::Tiled, RepKind::Pyramid] {
                                if other != rep {
                                    prop_assert!(store.view_epoch(other, c).unwrap() < new_ep);
                                }
                            }
                            model[idx] = aos;
                            dirty[idx] = true;
                            min_epoch[idx] = new_ep;
                        }
                        Err(ImgError::BudgetExceeded { kind: BudgetKind::LiveBytes, .. }) => {
                            prop_assert!(tight_pool);
                            prop_assert_eq!(store.auth_epoch(c).unwrap(), prev_ep);
                        }
                        Err(e) => panic!("unexpected write error: {e}"),
                    }
                }
                StoreAction::MutateRegion { rep, tx, ty, rx, ry, rw, rh, val } => {
                    let (c, idx, cw, ch) = pick(tx, ty);
                    let lrx = u32::from(rx) % cw;
                    let lry = u32::from(ry) % ch;
                    let lrw = 1 + (u32::from(rw) % (cw - lrx));
                    let lrh = 1 + (u32::from(rh) % (ch - lry));
                    let prev_ep = store.auth_epoch(c).unwrap();
                    let prev_dmg = store.mip_damage(c).unwrap();
                    let res = store.mutate_tile_region(rep, c, (lrx, lry, lrw, lrh), |cur, mw, mh| {
                        assert_eq!((mw, mh), (cw, ch));
                        let mut aos = if rep == RepKind::Interleaved {
                            cur.as_u8().unwrap().to_vec()
                        } else {
                            soa_to_aos_u8(cur.as_u8().unwrap(), mw, mh, 4)
                        };
                        for y in lry..lry + lrh {
                            for x in lrx..lrx + lrw {
                                let off = ((y * mw + x) as usize) * 4;
                                aos[off..off + 4].copy_from_slice(&[val, val ^ 0x55, val.wrapping_add(1), 255]);
                            }
                        }
                        Ok(TileData::from_u8(expected_rep_u8(rep, &aos, mw, mh, 4)))
                    });
                    match res {
                        Ok(new_ep) => {
                            prop_assert!(new_ep > prev_ep);
                            let expected_bits = MipDamage::mask_for_rect(lrx, lry, lrw, lrh, cw, ch);
                            prop_assert_ne!(expected_bits, 0);
                            let dmg = store.mip_damage(c).unwrap();
                            prop_assert_eq!(dmg & (prev_dmg | expected_bits), prev_dmg | expected_bits);
                            for y in lry..lry + lrh {
                                for x in lrx..lrx + lrw {
                                    let off = ((y * cw + x) as usize) * 4;
                                    model[idx][off..off + 4].copy_from_slice(&[val, val ^ 0x55, val.wrapping_add(1), 255]);
                                }
                            }
                            dirty[idx] = true;
                            min_epoch[idx] = new_ep;
                        }
                        Err(ImgError::BudgetExceeded { kind: BudgetKind::LiveBytes, .. }) => {
                            prop_assert!(tight_pool);
                        }
                        Err(e) => panic!("unexpected mutate error: {e}"),
                    }
                }
                StoreAction::HintPrepare(rep) => {
                    store.hint_prepare(rep).unwrap();
                }
                StoreAction::IdleSync { advance_ms, budget_us } => {
                    store.advance_idle_clock_ms(advance_ms);
                    let _ = store.step_idle_sync(budget_us).unwrap();
                }
                StoreAction::IdleSyncUnderFg => {
                    store.advance_idle_clock_ms(100);
                    let _fg = store.enter_fg();
                    let report = store.step_idle_sync(50_000).unwrap();
                    prop_assert_eq!(report.tiles_synced, 0);
                    prop_assert!(report.pre_empted);
                }
                StoreAction::IdleSyncWithCasWrite { tx, ty, tag } => {
                    let (c, idx, cw, ch) = pick(tx, ty);
                    let aos = pattern_aos_u8(cw, ch, 4, tag);
                    let wrote = AtomicBool::new(false);
                    let wrote_ep = Mutex::new(None);
                    store.advance_idle_clock_ms(100);
                    let _ = store
                        .step_idle_sync_with_hook(50_000, &|| {
                            if !wrote.swap(true, Ordering::SeqCst)
                                && let Ok(ep) = store.write_tile(
                                    RepKind::Interleaved,
                                    c,
                                    TileData::from_u8(aos.clone()),
                                )
                            {
                                *wrote_ep.lock().unwrap() = Some(ep);
                            }
                        })
                        .unwrap();
                    if let Some(ep) = *wrote_ep.lock().unwrap() {
                        model[idx] = aos;
                        dirty[idx] = true;
                        min_epoch[idx] = ep;
                    }
                }
                StoreAction::TrimSoft => {
                    let _ = pool.trim_to_soft_watermark();
                }
            }

            // Global invariants after every single action.
            prop_assert!(pool.live_bytes() <= pool.hard_budget());
            prop_assert!(pool.peak_live_bytes() <= pool.hard_budget());
            for ty in 0..rows {
                for tx in 0..cols {
                    let c = TileCoord::new(tx, ty);
                    let idx = c.linear_index(cols, rows).unwrap();
                    let ae = store.auth_epoch(c).unwrap();
                    prop_assert!(ae >= min_epoch[idx]);
                    for r in [RepKind::Interleaved, RepKind::Planar, RepKind::Tiled, RepKind::Pyramid] {
                        prop_assert!(store.view_epoch(r, c).unwrap() <= ae);
                    }
                    if dirty[idx] {
                        let ar = store.auth_rep(c).unwrap().expect("dirty tile has auth_rep");
                        prop_assert!(store.is_resident(ar, c).unwrap(), "dirty auth tile evicted!");
                        prop_assert_eq!(store.view_epoch(ar, c).unwrap(), ae);
                    }
                }
            }
        }

        // Final verification: every dirty tile's authoritative data matches the reference model.
        for ty in 0..rows {
            for tx in 0..cols {
                let c = TileCoord::new(tx, ty);
                let idx = c.linear_index(cols, rows).unwrap();
                if dirty[idx] {
                    let (_, _, cw, ch) = c.pixel_rect(&spec, &grid).unwrap();
                    let ar = store.auth_rep(c).unwrap().unwrap();
                    let got = store.read_tile(ar, c).unwrap();
                    prop_assert_eq!(got.as_u8().unwrap(), expected_rep_u8(ar, &model[idx], cw, ch, 4));
                }
            }
        }

        drop(store);
        prop_assert_eq!(pool.live_bytes(), 0);
    }
}

proptest! {
    #![proptest_config(prop_config(32))]

    #[test]
    fn prop_concurrent_writers_readers_and_idle_cas_never_tear_or_go_stale(
        writes_a in prop::collection::vec((0u8..4, arb_writable_rep(), any::<u8>()), 4..=16),
        writes_b in prop::collection::vec((0u8..4, arb_writable_rep(), any::<u8>()), 4..=16),
        reads in prop::collection::vec((0u8..4, arb_readable_rep()), 8..=24),
    ) {
        // 2x2 grid of odd/even tiles (11x9 with 6x5 tiles).
        let spec = make_spec(11, 9, 6, 5, PixelFormat::RGBA8);
        let grid = spec.tile_grid.unwrap();
        let pool = StorePool::with_watermarks(16 * 1024, 32 * 1024).unwrap();
        let src_spec = spec.clone();
        let source = Arc::new(FnTileSource(move |coord: TileCoord| {
            let (_, _, cw, ch) = coord.pixel_rect(&src_spec, &grid)?;
            let n = (cw as usize) * (ch as usize) * 4;
            Ok((RepKind::Interleaved, TileData::from_u8(vec![0u8; n])))
        }));
        let store = ImageStore::with_source(spec.clone(), Arc::clone(&pool), source).unwrap();
        store
            .set_idle_policy(IdleSyncPolicy::Adaptive {
                quiet_window_ms: 0,
                tile_quantum: 4,
                max_pool_fraction: 0.9,
            })
            .unwrap();
        store.hint_prepare(RepKind::Planar).unwrap();
        store.hint_prepare(RepKind::Tiled).unwrap();
        store.hint_prepare(RepKind::Pyramid).unwrap();

        let coord_of = |i: u8| TileCoord::new(u32::from(i % 2), u32::from(i / 2));
        let done_writers = AtomicUsize::new(0);

        // Every write fills the entire tile with a single constant byte `val`.
        // Because all reps (including Pyramid) of a constant tile are uniformly `val`,
        // any non-uniform tile observed by a concurrent reader proves a torn read/conversion.
        std::thread::scope(|s| {
            for seq in [&writes_a, &writes_b] {
                let store = &store;
                let spec = &spec;
                let done = &done_writers;
                s.spawn(move || {
                    for &(ti, rep, val) in seq {
                        let c = coord_of(ti);
                        let (_, _, cw, ch) = c.pixel_rect(spec, &grid).unwrap();
                        let n = expected_sample_count(rep, cw, ch, 4).unwrap();
                        store.write_tile(rep, c, TileData::from_u8(vec![val; n])).unwrap();
                    }
                    done.fetch_add(1, Ordering::Release);
                });
            }

            {
                let store = &store;
                let reads = &reads;
                s.spawn(move || {
                    for &(ti, rep) in reads {
                        let c = coord_of(ti);
                        let data = store.read_tile(rep, c).unwrap();
                        let bytes = data.as_u8().unwrap();
                        let first = bytes[0];
                        assert!(
                            bytes.iter().all(|&b| b == first),
                            "torn tile observed on {c:?} {rep:?}"
                        );
                    }
                });
            }

            {
                let store = &store;
                let done = &done_writers;
                s.spawn(move || {
                    let mut steps = 0usize;
                    while done.load(Ordering::Acquire) < 2 && steps < 64 {
                        store.advance_idle_clock_ms(1);
                        let _ = store.step_idle_sync(5_000).unwrap();
                        steps += 1;
                    }
                    store.advance_idle_clock_ms(1);
                    let _ = store.step_idle_sync(50_000).unwrap();
                });
            }
        });

        // After quiescence, every representation (including Pyramid proxy) must agree
        // with the authoritative tile and its exact final epoch.
        for ti in 0u8..4 {
            let c = coord_of(ti);
            let ae = store.auth_epoch(c).unwrap();
            for r in [RepKind::Interleaved, RepKind::Planar, RepKind::Tiled, RepKind::Pyramid] {
                prop_assert!(store.view_epoch(r, c).unwrap() <= ae);
            }
            let inter = store.read_tile(RepKind::Interleaved, c).unwrap();
            let val = inter.as_u8().unwrap()[0];
            prop_assert!(inter.as_u8().unwrap().iter().all(|&b| b == val));
            for r in [RepKind::Planar, RepKind::Tiled, RepKind::Pyramid] {
                let got = store.read_tile(r, c).unwrap();
                prop_assert!(
                    got.as_u8().unwrap().iter().all(|&b| b == val),
                    "stale/mismatched {r:?} on {c:?}: expected uniform {val}"
                );
                prop_assert_eq!(store.view_epoch(r, c).unwrap(), store.auth_epoch(c).unwrap());
            }
        }
        prop_assert!(pool.peak_live_bytes() <= pool.hard_budget());
        drop(store);
        prop_assert_eq!(pool.live_bytes(), 0);
    }
}

#[test]
fn binary16_helpers_match_half_oracle_exhaustively() {
    // All 65,536 binary16 bit patterns: ±0, subnormals, normals, ±Inf, NaNs.
    for h in 0u16..=u16::MAX {
        let got = f16_bits_to_f32(h);
        let exp = f16::from_bits(h).to_f32();
        if (h & 0x7fff) > 0x7c00 {
            assert!(got.is_nan() && exp.is_nan(), "NaN mismatch for {h:#06x}");
            assert_eq!(got.is_sign_negative(), (h & 0x8000) != 0);
            assert_eq!((got.to_bits() >> 13) & 0x03ff, u32::from(h & 0x03ff));
            let rt = f32_to_f16_bits(got);
            assert_eq!(rt, h | 0x0200, "quiet NaN roundtrip for {h:#06x}");
        } else {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "f16->f32 mismatch for {h:#06x}"
            );
            assert_eq!(
                f32_to_f16_bits(got),
                h,
                "f16 roundtrip mismatch for {h:#06x}"
            );
        }
    }

    // Exact rounding boundaries (underflow, subnormal ties-to-even, subnormal->normal,
    // normal ties-to-even, max finite 65504, overflow 65520 -> Inf, ±Inf, and NaNs).
    let edges: [u32; 24] = [
        0x0000_0000,
        0x0000_0001,
        0x32ff_ffff,
        0x3300_0000, // 2^-25 (tie to even -> 0)
        0x3300_0001, // > 2^-25 (-> 1)
        0x3380_0000, // 2^-24
        0x33bf_ffff,
        0x33c0_0000, // 1.5 * 2^-24 (tie to even -> 2)
        0x33c0_0001,
        0x387f_dfff,
        0x387f_e000,
        0x387f_efff,
        0x387f_f000, // subnormal -> smallest normal
        0x3880_0000, // 2^-14
        0x3f80_0fff,
        0x3f80_1000, // 1.0 + 0.5 ulp (tie to even -> 1.0)
        0x3f80_1001,
        0x3f80_3000, // (1.0 + 1 ulp) + 0.5 ulp (tie to even -> +2 ulp)
        0x477f_e000, // 65504.0
        0x477f_efff,
        0x477f_f000, // 65520.0 -> Inf
        0x4780_0000, // 65536.0 -> Inf
        0x7f7f_ffff,
        0x7f80_0000,
    ];
    for sign in [0u32, 0x8000_0000] {
        for &abs in &edges {
            let f = f32::from_bits(sign | abs);
            assert_eq!(
                f32_to_f16_bits(f),
                f16::from_f32(f).to_bits(),
                "f32->f16 edge mismatch for {:#010x}",
                sign | abs
            );
        }
        // Every binary16 midpoint and ±1 f32 ULP neighbor.
        for h in 0u16..0x7bff {
            let a = f16_bits_to_f32(h);
            let b = f16_bits_to_f32(h + 1);
            let mid = (0.5 * (a + b)).to_bits();
            for cand in [mid.saturating_sub(1), mid, mid + 1] {
                let f = f32::from_bits(sign | cand);
                assert_eq!(
                    f32_to_f16_bits(f),
                    f16::from_f32(f).to_bits(),
                    "f32->f16 midpoint mismatch for {:#010x}",
                    sign | cand
                );
            }
        }
        for nan_abs in [0x7f80_0001u32, 0x7fc0_0000, 0x7fff_ffff] {
            let got = f32_to_f16_bits(f32::from_bits(sign | nan_abs));
            assert!(
                (got & 0x7fff) >= 0x7e00,
                "expected quiet NaN, got {got:#06x}"
            );
            assert_eq!(got & 0x8000, (sign >> 16) as u16);
        }
    }
}
