#![forbid(unsafe_code)]

//! Deterministic replay of `fuzz/corpus/fuzz_zip_style_store` against the
//! `libimg-store` multi-rep tile store and pool accounting invariants.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use libimg_core::{ImageSpec, PixelFormat, SampleType, TileGridSpec};
use libimg_store::{
    FnTileSource, IdleSyncPolicy, ImageStore, MipDamage, RepKind, StorePool, TileCoord, TileData,
    expected_sample_count, f16_bits_to_f32, f32_to_f16_bits, pyramid_level_dims,
};
use libimg_test::fuzz::mutate_bytes;

fn make_tile(sample_type: SampleType, count: usize, fill: u8) -> TileData {
    match sample_type {
        SampleType::U8 => TileData::from_u8(vec![fill; count]),
        SampleType::U16 => TileData::from_u16(vec![u16::from(fill) * 257; count]),
        SampleType::F16 => {
            TileData::from_f16_bits(vec![f32_to_f16_bits(f32::from(fill) / 255.0); count])
        }
        SampleType::F32 => TileData::from_f32(vec![f32::from(fill) / 255.0; count]),
    }
}

fn replay_stream(bytes: &[u8]) {
    if bytes.len() < 4 {
        return;
    }
    let fmt = match bytes[0] & 7 {
        0 => PixelFormat::GRAY8,
        1 => PixelFormat::RGB8,
        2 => PixelFormat::RGBA8,
        3 => PixelFormat::GRAY16,
        4 => PixelFormat::RGBA16,
        5 => PixelFormat::RGBA_F16,
        6 => PixelFormat::RGBA_F32,
        _ => PixelFormat::CMYK8,
    };
    let tile_w = u32::from((bytes[1] & 3) + 1) * 2;
    let tile_h = u32::from(((bytes[1] >> 2) & 3) + 1) * 2;
    let cols = u32::from(((bytes[1] >> 4) & 3) + 1);
    let rows = u32::from(((bytes[1] >> 6) & 3) + 1);
    let hard = u64::from(bytes[2].max(1)) * 128;
    let soft = (u64::from(bytes[3]) * 128).min(hard);
    let Ok(pool) = StorePool::with_watermarks(soft, hard) else {
        return;
    };
    let mut spec = ImageSpec::new(tile_w * cols, tile_h * rows, fmt).unwrap();
    spec.tile_grid = Some(TileGridSpec::new(tile_w, tile_h).unwrap());
    let channels = spec.format.layout.channel_count();
    let sample_type = spec.format.sample_type;
    let _ = pyramid_level_dims(tile_w, tile_h);
    let _ = f32_to_f16_bits(f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])));
    let _ = MipDamage::mask_for_rect(
        u32::from(bytes[0] & 15),
        u32::from(bytes[1] & 15),
        u32::from(bytes[2] & 15),
        u32::from(bytes[3] & 15),
        tile_w,
        tile_h,
    );
    let base_count = expected_sample_count(RepKind::Interleaved, tile_w, tile_h, channels).unwrap();
    let source = Arc::new(FnTileSource(move |coord: TileCoord| {
        let fill = coord
            .tx
            .wrapping_mul(17)
            .wrapping_add(coord.ty.wrapping_mul(31)) as u8;
        Ok((
            RepKind::Interleaved,
            make_tile(sample_type, base_count, fill),
        ))
    }));
    let Ok(store) = (if bytes[0] & 8 != 0 {
        ImageStore::with_source(spec, Arc::clone(&pool), source)
    } else {
        ImageStore::with_pool(spec, Arc::clone(&pool))
    }) else {
        return;
    };

    for chunk in bytes[4..].chunks(3).take(64) {
        let op = chunk[0];
        let a1 = chunk.get(1).copied().unwrap_or(0);
        let a2 = chunk.get(2).copied().unwrap_or(0);
        let rep = RepKind::ALL[usize::from(a1) % RepKind::COUNT];
        let coord = TileCoord::new(
            u32::from(a1 >> 4) % (cols + 1),
            u32::from(a2 & 7) % (rows + 1),
        );
        match op % 9 {
            0 => {
                let _ = store.read_tile(rep, coord);
            }
            1 => {
                let c = expected_sample_count(rep, tile_w, tile_h, channels).unwrap_or(0);
                let _ = store.write_tile(rep, coord, make_tile(sample_type, c, a2));
            }
            2 => {
                let c = expected_sample_count(rep, tile_w, tile_h, channels).unwrap_or(0);
                let _ = store.seed_source_tile(rep, coord, make_tile(sample_type, c, a2));
            }
            3 => {
                let _ = store.mutate_tile_region(
                    rep,
                    coord,
                    (u32::from(a1 & 3), u32::from(a2 & 3), 2, 2),
                    |cur, _, _| Ok(make_tile(cur.sample_type(), cur.sample_count(), a2)),
                );
            }
            4 => {
                let _ = store.hint_prepare(rep);
            }
            5 => {
                let _ = store.set_idle_policy(IdleSyncPolicy::Adaptive {
                    quiet_window_ms: u64::from(a1 & 15),
                    tile_quantum: usize::from(a2 & 7),
                    max_pool_fraction: f32::from(a2) / 128.0,
                });
            }
            6 => {
                store.advance_idle_clock_ms(u64::from(a2));
                let _ = store.step_idle_sync(u64::from(a1.max(1)) * 10);
            }
            7 => {
                let _ = pool.trim_to_soft_watermark();
            }
            _ => {
                let _ = (
                    store.auth_epoch(coord),
                    store.auth_rep(coord),
                    store.mip_damage(coord),
                );
            }
        }
        assert!(pool.live_bytes() <= pool.hard_budget());
        assert!(pool.live_bytes() <= pool.peak_live_bytes());
    }
    drop(store);
    assert_eq!(pool.live_bytes(), 0);
}

#[test]
fn replay_fuzz_store_corpus_and_mutations() {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/fuzz_zip_style_store");
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read corpus")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();
    assert!(entries.len() >= 15);
    for (idx, path) in entries.iter().enumerate() {
        let bytes = fs::read(path).expect("read seed");
        replay_stream(&bytes);
        for m in 0..4u64 {
            replay_stream(&mutate_bytes(&bytes, (idx as u64) * 29 + m, 4));
        }
    }
}
