#![forbid(unsafe_code)]

//! Behavioral contract tests for `libimg-store` (`RepKind`, `RepMask`,
//! `TileCoord`, `TileData`, `MipDamage`, `StoreTelemetry`, `AtomicStoreTelemetry`,
//! `IdleSyncPolicy`, `StorePool`, and `ImageStore`).

use std::sync::Arc;

use libimg_core::{
    BitDepth, BudgetKind, CfaPattern, ChannelLayout, ImageSpec, ImgError, PixelFormat,
    ResourceBudget, SampleType, TileGridSpec, WASM32_MAX_LIVE_BYTES,
};
use libimg_store::{
    AtomicStoreTelemetry, IdleSyncPolicy, ImageStore, MipDamage, RepKind, RepMask, StorePool,
    StoreTelemetry, TileCoord, TileData, expected_sample_count, f16_bits_to_f32, f32_to_f16_bits,
    pyramid_level_dims,
};

#[test]
fn rep_kind_mask_and_sample_count_contracts() {
    for (i, rep) in RepKind::ALL.into_iter().enumerate() {
        assert_eq!(RepKind::from_u8(i as u8), Some(rep));
        assert_eq!(rep.index(), i);
        assert_eq!(rep.bit(), 1u8 << i);
    }
    assert_eq!(RepKind::from_u8(5), None);
    assert_eq!(RepKind::from_u8(u8::MAX), None);

    let mut mask = RepMask::EMPTY;
    assert!(mask.is_empty());
    assert_eq!(mask.bits(), 0);
    for rep in RepKind::ALL {
        assert!(!mask.contains(rep));
        mask.insert(rep);
        assert!(mask.contains(rep));
        assert!(!mask.is_empty());
    }
    assert_eq!(mask.bits(), (1u8 << RepKind::COUNT) - 1);
    assert_eq!(RepMask::from_bits(0xFF).bits(), mask.bits());
    mask.remove(RepKind::Pyramid);
    assert!(!mask.contains(RepKind::Pyramid));
    assert!(mask.contains(RepKind::Planar));
    assert_eq!(
        mask.bits(),
        ((1u8 << RepKind::COUNT) - 1) & !RepKind::Pyramid.bit()
    );
    for rep in RepKind::ALL {
        mask.remove(rep);
    }
    assert!(mask.is_empty());

    assert!(pyramid_level_dims(0, 4).is_err());
    assert!(pyramid_level_dims(4, 0).is_err());
    assert_eq!(pyramid_level_dims(1, 1).unwrap(), vec![(1, 1)]);
    assert_eq!(
        pyramid_level_dims(8, 4).unwrap(),
        vec![(4, 2), (2, 1), (1, 1)]
    );
    assert_eq!(
        pyramid_level_dims(5, 3).unwrap(),
        vec![(3, 2), (2, 1), (1, 1)]
    );

    assert!(expected_sample_count(RepKind::Interleaved, 0, 4, 4).is_err());
    assert!(expected_sample_count(RepKind::Interleaved, 4, 0, 4).is_err());
    assert!(expected_sample_count(RepKind::Interleaved, 4, 4, 0).is_err());
    assert_eq!(
        expected_sample_count(RepKind::Interleaved, 4, 3, 2).unwrap(),
        24
    );
    assert_eq!(
        expected_sample_count(RepKind::Pyramid, 4, 4, 4).unwrap(),
        (4 + 1) * 4
    );
    assert!(matches!(
        expected_sample_count(RepKind::Interleaved, u32::MAX, u32::MAX, 2),
        Err(ImgError::IntegerOverflow { .. })
    ));
    // Pyramid level 1 of (u32::MAX, u32::MAX) is 2^31 x 2^31 = 2^62; * 4 overflows u64,
    // * 3 equals exact u64::MAX, and (u32::MAX, 1<<31, 7) fits level 1 (7*2^61) but overflows sum!
    assert!(matches!(
        expected_sample_count(RepKind::Pyramid, u32::MAX, u32::MAX, 4),
        Err(ImgError::IntegerOverflow { .. })
    ));
    assert_eq!(
        expected_sample_count(RepKind::Pyramid, u32::MAX, u32::MAX, 3).unwrap() as u64,
        u64::MAX
    );
    assert!(matches!(
        expected_sample_count(RepKind::Pyramid, u32::MAX, 1 << 31, 7),
        Err(ImgError::IntegerOverflow { .. })
    ));
    assert!(expected_sample_count(RepKind::CfaMosaic, 4, 4, 2).is_err());
    assert_eq!(
        expected_sample_count(RepKind::CfaMosaic, 4, 4, 1).unwrap(),
        16
    );

    let rgba = ImageSpec::new(4, 4, PixelFormat::RGBA8).unwrap();
    assert!(!RepKind::CfaMosaic.is_compatible_with(&rgba));
    assert!(RepKind::CfaMosaic.validate_for_spec(&rgba).is_err());
    let cfa_fmt = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: CfaPattern::Rggb,
        },
        SampleType::U16,
        BitDepth::B16,
        false,
    )
    .unwrap();
    let cfa = ImageSpec::new(4, 4, cfa_fmt).unwrap();
    assert!(RepKind::CfaMosaic.is_compatible_with(&cfa));
    assert!(RepKind::CfaMosaic.validate_for_spec(&cfa).is_ok());
}

#[test]
fn tile_coord_data_and_mip_damage_contracts() {
    assert_eq!(TileCoord::new(0, 0).linear_index(3, 2).unwrap(), 0);
    assert_eq!(TileCoord::new(2, 1).linear_index(3, 2).unwrap(), 5);
    assert!(TileCoord::new(3, 0).linear_index(3, 2).is_err());
    assert!(TileCoord::new(0, 2).linear_index(3, 2).is_err());
    assert!(TileCoord::new(0, 0).linear_index(0, 1).is_err());
    assert!(TileCoord::new(0, 0).linear_index(1, 0).is_err());

    let spec = ImageSpec::new(10, 7, PixelFormat::RGBA8).unwrap();
    let grid = TileGridSpec::new(4, 4).unwrap();
    assert_eq!(
        TileCoord::new(0, 0).pixel_rect(&spec, &grid).unwrap(),
        (0, 0, 4, 4)
    );
    assert_eq!(
        TileCoord::new(2, 1).pixel_rect(&spec, &grid).unwrap(),
        (8, 4, 2, 3)
    );
    assert!(TileCoord::new(3, 0).pixel_rect(&spec, &grid).is_err());

    for (st, elem) in [
        (SampleType::U8, 1u64),
        (SampleType::U16, 2),
        (SampleType::F16, 2),
        (SampleType::F32, 4),
    ] {
        let empty = TileData::new_zeroed(st, 0);
        assert!(empty.is_empty());
        assert_eq!(empty.sample_count(), 0);
        assert_eq!(empty.sample_type(), st);
        assert_eq!(empty.byte_len_u64().unwrap(), 0);

        let d = TileData::new_zeroed(st, 3);
        assert!(!d.is_empty());
        assert_eq!(d.sample_count(), 3);
        assert_eq!(d.byte_len_u64().unwrap(), 3 * elem);
        assert_eq!(d.as_u8().is_some(), st == SampleType::U8);
        assert_eq!(d.as_u16().is_some(), st == SampleType::U16);
        assert_eq!(d.as_f16_bits().is_some(), st == SampleType::F16);
        assert_eq!(d.as_f32().is_some(), st == SampleType::F32);
        assert!(d.validate(st, 3).is_ok());
        assert!(d.validate(st, 2).is_err());
        let other = if st == SampleType::U8 {
            SampleType::F32
        } else {
            SampleType::U8
        };
        assert!(d.validate(other, 3).is_err());
    }

    // MipDamage exact 8x8 cell boundaries.
    assert_eq!(
        MipDamage::mask_for_rect(0, 0, 0, 4, 64, 64),
        MipDamage::NONE
    );
    assert_eq!(
        MipDamage::mask_for_rect(0, 0, 4, 0, 64, 64),
        MipDamage::NONE
    );
    assert_eq!(MipDamage::mask_for_rect(0, 0, 4, 4, 0, 64), MipDamage::NONE);
    assert_eq!(MipDamage::mask_for_rect(0, 0, 4, 4, 64, 0), MipDamage::NONE);
    assert_eq!(
        MipDamage::mask_for_rect(64, 0, 4, 4, 64, 64),
        MipDamage::NONE
    );
    assert_eq!(
        MipDamage::mask_for_rect(0, 64, 4, 4, 64, 64),
        MipDamage::NONE
    );
    assert_eq!(MipDamage::mask_for_rect(0, 0, 8, 8, 64, 64), 1u64);
    assert_eq!(MipDamage::mask_for_rect(0, 0, 9, 8, 64, 64), 0b11u64);
    assert_eq!(
        MipDamage::mask_for_rect(8, 16, 1, 1, 64, 64),
        1u64 << (2 * 8 + 1)
    );
    assert_eq!(
        MipDamage::mask_for_rect(56, 56, 100, 100, 64, 64),
        1u64 << 63
    );
    assert_eq!(
        MipDamage::mask_for_rect(0, 0, 64, 64, 64, 64),
        MipDamage::ALL
    );
    assert_eq!(MipDamage::mask_for_rect(7, 7, 1, 1, 8, 8), 1u64 << 63);

    // f16 special values.
    assert_eq!(
        f16_bits_to_f32(f32_to_f16_bits(0.0)).to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        f16_bits_to_f32(f32_to_f16_bits(-0.0)).to_bits(),
        (-0.0f32).to_bits()
    );
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1.5)), 1.5);
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    assert_eq!(
        f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)),
        f32::INFINITY
    );
    assert_eq!(
        f16_bits_to_f32(f32_to_f16_bits(f32::NEG_INFINITY)),
        f32::NEG_INFINITY
    );
}

#[test]
fn telemetry_idle_policy_and_pool_watermark_contracts() {
    let zero = StoreTelemetry::default();
    assert_eq!(zero.cache_hit_rate(), 0.0);
    assert_eq!(zero.wasted_sync_ratio(), 0.0);

    let at = AtomicStoreTelemetry::default();
    at.record_cache_hit();
    at.record_cache_hit();
    at.record_cache_hit();
    at.record_cache_miss();
    at.record_fg_conversion(100, 0);
    at.record_fg_conversion(50, 25);
    at.record_fg_ns(0);
    at.record_fg_ns(123);
    at.record_idle_sync(200);
    at.record_idle_sync(200);
    at.record_idle_tile_consumed(100);
    at.record_idle_aborted_cas(0);
    at.record_idle_aborted_cas(15);
    at.record_idle_ns(0);
    at.record_idle_ns(456);
    at.record_bytes_copied(0);
    at.record_bytes_copied(10);
    at.record_eviction(64);

    let snap = at.snapshot();
    assert_eq!(snap.cache_hits, 3);
    assert_eq!(snap.cache_misses, 1);
    assert!((snap.cache_hit_rate() - 0.75).abs() < 1e-12);
    assert_eq!(snap.tiles_converted_fg, 2);
    assert_eq!(snap.tiles_synced_idle, 2);
    assert_eq!(snap.tiles_synced_unread, 1);
    assert_eq!(snap.bytes_synced_idle, 400);
    assert_eq!(snap.bytes_synced_unread, 300);
    assert!((snap.wasted_sync_ratio() - 0.75).abs() < 1e-12);
    assert_eq!(snap.tiles_aborted_cas, 2);
    assert_eq!(snap.redundant_conversion_bytes, 40);
    assert_eq!(snap.bytes_copied, 100 + 50 + 200 + 200 + 10);
    assert_eq!(snap.fg_ns, 123);
    assert_eq!(snap.idle_ns, 456);
    assert_eq!(snap.eviction_count, 1);
    assert_eq!(snap.bytes_evicted, 64);

    // Saturating consumption never underflows.
    at.record_idle_tile_consumed(9999);
    at.record_idle_tile_consumed(1);
    let snap2 = at.snapshot();
    assert_eq!(snap2.tiles_synced_unread, 0);
    assert_eq!(snap2.bytes_synced_unread, 0);
    assert_eq!(snap2.wasted_sync_ratio(), 0.0);

    at.reset();
    assert_eq!(at.snapshot(), StoreTelemetry::default());

    // IdleSyncPolicy validation boundaries.
    assert!(IdleSyncPolicy::Off.validate().is_ok());
    assert!(IdleSyncPolicy::adaptive_default().validate().is_ok());
    for (q, f, ok) in [
        (0, 0.5, false),
        (1, 0.0, false),
        (1, -0.1, false),
        (1, 1.0, true),
        (1, 1.01, false),
        (1, f32::NAN, false),
        (1, f32::INFINITY, false),
        (1, 0.25, true),
    ] {
        let p = IdleSyncPolicy::Adaptive {
            quiet_window_ms: 10,
            tile_quantum: q,
            max_pool_fraction: f,
        };
        assert_eq!(p.validate().is_ok(), ok, "q={q} f={f}");
    }

    // StorePool watermarks and wasm32 clamping.
    assert!(StorePool::with_watermarks(200, 100).is_err());
    assert!(StorePool::with_watermarks(0, 0).is_err());
    let p_eq = StorePool::with_watermarks(100, 100).unwrap();
    assert_eq!(p_eq.soft_watermark(), 100);
    assert_eq!(p_eq.hard_budget(), 100);
    assert_eq!(p_eq.budget().max_live_bytes, 100);
    assert_eq!(
        StorePool::clamp_watermarks_for_wasm32(u64::MAX, u64::MAX),
        (WASM32_MAX_LIVE_BYTES, WASM32_MAX_LIVE_BYTES)
    );
    assert_eq!(StorePool::clamp_watermarks_for_wasm32(500, 200), (200, 200));

    let b = ResourceBudget {
        max_live_bytes: 1000,
        max_total_bytes: 2000,
        ..ResourceBudget::strict()
    };
    let pb = StorePool::from_budget(b).unwrap();
    assert_eq!(pb.hard_budget(), 1000);
    assert!(pb.soft_watermark() > 0 && pb.soft_watermark() <= 1000);

    // Planar <-> Interleaved <-> Tiled roundtrip for F16 and F32 via public ImageStore.
    for fmt in [PixelFormat::RGBA_F16, PixelFormat::RGBA_F32] {
        let mut spec = ImageSpec::new(2, 2, fmt).unwrap();
        spec.tile_grid = Some(TileGridSpec::new(2, 2).unwrap());
        let pool = StorePool::with_watermarks(2048, 4096).unwrap();
        let store = ImageStore::with_pool(spec, Arc::clone(&pool)).unwrap();
        let c0 = TileCoord::new(0, 0);
        let planar = if fmt == PixelFormat::RGBA_F16 {
            TileData::from_f16_bits(
                (0..16u16)
                    .map(|i| f32_to_f16_bits(f32::from(i)))
                    .collect::<Vec<_>>(),
            )
        } else {
            TileData::from_f32((0..16u16).map(f32::from).collect::<Vec<_>>())
        };
        store
            .write_tile(RepKind::Planar, c0, planar.clone())
            .unwrap();
        let inter = store.read_tile(RepKind::Interleaved, c0).unwrap();
        let tiled = store.read_tile(RepKind::Tiled, c0).unwrap();
        assert_eq!(tiled, planar);
        assert_ne!(inter, planar);
        store.write_tile(RepKind::Interleaved, c0, inter).unwrap();
        let back = store.read_tile(RepKind::Planar, c0).unwrap();
        assert_eq!(back, planar);
        let tiled2 = store.read_tile(RepKind::Tiled, c0).unwrap();
        assert_eq!(tiled2, tiled);
    }

    // Tile-count budget error on ImageStore construction.
    let mut big = ImageSpec::new(8, 8, PixelFormat::RGBA8).unwrap();
    big.tile_grid = Some(TileGridSpec::new(2, 2).unwrap()); // 16 tiles
    let tight = ResourceBudget {
        max_tile_count: 4,
        ..ResourceBudget::strict()
    };
    assert!(matches!(
        ImageStore::new(big, tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::TileCount,
            ..
        })
    ));
}
