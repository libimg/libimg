#![no_main]
#![forbid(unsafe_code)]

use std::sync::Arc;

use libfuzzer_sys::{Corpus, fuzz_target};
use libimg_agent::{
    GeometrySpec, StyleOverrides, parse_anchor_cli, parse_aspect_cli, parse_crop_cli,
    parse_homography_cli, parse_output_size_cli, parse_pair_f64_cli,
};
use libimg_core::{ImageSpec, PixelFormat, ResourceBudget, SampleType, TileGridSpec};
use libimg_fuzz::{
    ChunkedByteSource, MAX_META_FUZZ_INPUT_BYTES, clamped_parser_budget, parser_fuzz_budget,
    truncate_utf8,
};
use libimg_io::{
    EipEntryRole, SliceSource, ZipArchiveIndex, ZipInspectOptions, inspect_zip_bytes,
    inspect_zip_source, inspect_zip_source_with_options,
};
use libimg_ops::color_match::StyleApplyOptions;
use libimg_raw::StyleProfile;
use libimg_store::{
    FnTileSource, IdleSyncPolicy, ImageStore, MipDamage, RepKind, RepMask, StorePool, TileCoord,
    TileData, expected_sample_count, f16_bits_to_f32, f32_to_f16_bits, pyramid_level_dims,
};

fn assert_zip_invariants(idx: &ZipArchiveIndex, archive_len: u64, budget: &ResourceBudget) {
    assert_eq!(idx.archive_len, archive_len);
    assert!(idx.total_uncompressed_bytes <= budget.max_total_bytes);
    let cd_end = idx.central_dir_range.end().expect("cd range no overflow");
    assert!(cd_end <= archive_len);
    assert!(idx.eocd_offset + 22 <= archive_len);

    let mut sum_comp = 0u64;
    let mut sum_uncomp = 0u64;
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(idx.entries.len());
    for entry in &idx.entries {
        let lh_end = entry.local_header_range.end().expect("lh end");
        let data_end = entry.data_range.end().expect("data end");
        assert_eq!(lh_end, entry.data_range.offset);
        assert_eq!(entry.data_range.len, entry.compressed_size);
        assert!(data_end <= archive_len);
        assert!(idx.get(&entry.name).is_some());
        let _ = (entry.is_stored(), entry.eip_role());
        sum_comp = sum_comp
            .checked_add(entry.compressed_size)
            .expect("sum_comp");
        sum_uncomp = sum_uncomp
            .checked_add(entry.uncompressed_size)
            .expect("sum_uncomp");
        spans.push((entry.local_header_range.offset, data_end));
    }
    assert_eq!(sum_comp, idx.total_compressed_bytes);
    assert_eq!(sum_uncomp, idx.total_uncompressed_bytes);
    spans.sort_unstable();
    for pair in spans.windows(2) {
        assert!(pair[0].1 <= pair[1].0, "overlapping ZIP spans: {pair:?}");
    }
    for role in [
        EipEntryRole::Manifest,
        EipEntryRole::RawImage,
        EipEntryRole::Settings,
        EipEntryRole::ColorProfile,
        EipEntryRole::SidecarXmp,
    ] {
        let _ = idx.find_eip_role(role);
    }
}

fn exercise_zip(bytes: &[u8], flags: u8, budget: &ResourceBudget) {
    let slice_res = inspect_zip_bytes(bytes, budget);
    if let Ok(ref idx) = slice_res {
        assert_zip_invariants(idx, bytes.len() as u64, budget);
        let src = SliceSource::new(bytes);
        let src_idx = inspect_zip_source(&src, budget).expect("SliceSource parity");
        assert_eq!(*idx, src_idx);
    }

    let c0 = usize::from((flags & 7) + 1) * 7;
    let c1 = usize::from(((flags >> 3) & 7) + 1) * 13;
    let reported_len = match flags >> 6 {
        0 => Some(bytes.len() as u64),
        1 => None,
        2 => Some((bytes.len() as u64).saturating_add(17)),
        _ => Some((bytes.len() as u64).saturating_sub(1)),
    };
    let chunked = ChunkedByteSource::new(bytes, reported_len, [c0, c1, 3, 64], 5);
    let opts = ZipInspectOptions {
        max_entries: u32::from(flags & 31),
        max_total_uncompressed_bytes: if flags & 32 != 0 {
            Some(u64::from(flags) * 64)
        } else {
            None
        },
        max_compression_ratio: if flags & 64 != 0 {
            Some(u32::from(flags & 7))
        } else {
            None
        },
        reject_encrypted: flags & 128 == 0,
    };
    if let Ok(idx) = inspect_zip_source_with_options(&chunked, opts, budget) {
        assert!(opts.validate().is_ok());
        assert!(idx.entries.len() <= opts.max_entries as usize);
        if opts.reject_encrypted {
            assert!(idx.entries.iter().all(|e| !e.is_encrypted));
        }
        assert_zip_invariants(&idx, reported_len.expect("known len"), budget);
    }
}

fn check_style_profile(profile: &StyleProfile, budget: &ResourceBudget) {
    if profile.validate().is_err() {
        return;
    }
    let _ = profile.to_toml_string();
    let _ = profile.to_profile_tone_curve();
    let mut rgba = vec![[0.25f32, 0.5, 0.75, 0.8]; 4 * 4];
    let opts = StyleApplyOptions::default();
    if profile
        .apply_rgba_f32(4, 4, &mut rgba, None, &opts, budget)
        .is_ok()
    {
        for px in &rgba {
            assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
        }
    }
}

fn exercise_style_and_cli(bytes: &[u8], budget: &ResourceBudget) {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return;
    };
    if text.len() <= 32 * 1024 {
        if let Ok(profile) = StyleProfile::from_toml_str(text) {
            check_style_profile(&profile, budget);
        }
        if let Ok(profile) = serde_json::from_str::<StyleProfile>(text) {
            check_style_profile(&profile, budget);
        }
        let _ = serde_json::from_str::<StyleOverrides>(text);
        let _ = serde_json::from_str::<GeometrySpec>(text);
    }

    let short = truncate_utf8(text, 512);
    for line in std::iter::once(short).chain(short.lines().take(8)) {
        let _ = parse_crop_cli(line);
        if let Ok((w, h)) = parse_aspect_cli(line) {
            assert!(w > 0 && h > 0);
        }
        if let Ok([ax, ay]) = parse_anchor_cli(line) {
            assert!(ax.is_finite() && ay.is_finite());
        }
        if let Ok([x, y]) = parse_pair_f64_cli(line, "offset") {
            assert!(x.is_finite() && y.is_finite());
        }
        if let Ok([w, h]) = parse_output_size_cli(line) {
            assert!(w > 0 && h > 0);
        }
        if let Ok(h) = parse_homography_cli(line) {
            assert!(h.iter().flatten().all(|v| v.is_finite()));
        }
    }
}

fn make_tile(sample_type: SampleType, count: usize, fill: u8) -> TileData {
    match sample_type {
        SampleType::U8 => TileData::from_u8(vec![fill; count]),
        SampleType::U16 => TileData::from_u16(vec![u16::from(fill) * 257; count]),
        SampleType::F16 => {
            let bits = f32_to_f16_bits(f32::from(fill) / 255.0);
            TileData::from_f16_bits(vec![bits; count])
        }
        SampleType::F32 => TileData::from_f32(vec![f32::from(fill) / 255.0; count]),
    }
}

fn exercise_store(bytes: &[u8]) {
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
    let tile_w = u32::from((bytes[1] & 3) + 1) * 2; // 2, 4, 6, 8
    let tile_h = u32::from(((bytes[1] >> 2) & 3) + 1) * 2;
    let cols = u32::from(((bytes[1] >> 4) & 3) + 1); // 1..=4
    let rows = u32::from(((bytes[1] >> 6) & 3) + 1);
    let w = tile_w * cols;
    let h = tile_h * rows;

    let hard = u64::from(bytes[2].max(1)) * 128; // 128 B ..= 32 KiB
    let soft = (u64::from(bytes[3]) * 128).min(hard);
    let _ = StorePool::clamp_watermarks_for_wasm32(soft, hard);
    let Ok(pool) = StorePool::with_watermarks(soft, hard) else {
        return;
    };

    let Ok(mut spec) = ImageSpec::new(w, h, fmt) else {
        return;
    };
    let Ok(grid) = TileGridSpec::new(tile_w, tile_h) else {
        return;
    };
    spec.tile_grid = Some(grid);
    let channels = spec.format.layout.channel_count();
    let sample_type = spec.format.sample_type;

    let _ = pyramid_level_dims(tile_w, tile_h);
    let f16_in = u16::from_le_bytes([bytes[0], bytes[1]]);
    let f32_val = f16_bits_to_f32(f16_in);
    let _ = f32_to_f16_bits(f32_val);
    let _ = MipDamage::mask_for_rect(
        u32::from(bytes[0] & 15),
        u32::from(bytes[1] & 15),
        u32::from(bytes[2] & 15),
        u32::from(bytes[3] & 15),
        tile_w,
        tile_h,
    );

    let mut mask = RepMask::default();
    let base_count =
        expected_sample_count(RepKind::Interleaved, tile_w, tile_h, channels).unwrap_or(0);
    let source = Arc::new(FnTileSource(move |coord: TileCoord| {
        let fill = ((coord.tx.wrapping_mul(17)).wrapping_add(coord.ty.wrapping_mul(31))) as u8;
        Ok((
            RepKind::Interleaved,
            make_tile(sample_type, base_count, fill),
        ))
    }));
    let store_res = if bytes[0] & 8 != 0 {
        ImageStore::with_source(spec, Arc::clone(&pool), source)
    } else {
        ImageStore::with_pool(spec, Arc::clone(&pool))
    };
    let Ok(store) = store_res else {
        return;
    };

    for chunk in bytes[4..].chunks(3).take(64) {
        let op = chunk[0];
        let arg1 = chunk.get(1).copied().unwrap_or(0);
        let arg2 = chunk.get(2).copied().unwrap_or(0);
        let rep = RepKind::ALL[usize::from(arg1) % RepKind::COUNT];
        let coord = TileCoord::new(
            u32::from(arg1 >> 4) % (cols + 1),
            u32::from(arg2 & 7) % (rows + 1),
        );
        mask.insert(rep);
        match op % 10 {
            0 => {
                let _ = store.read_tile(rep, coord);
            }
            1 => {
                let count = expected_sample_count(rep, tile_w, tile_h, channels).unwrap_or(0);
                let _ = store.write_tile(rep, coord, make_tile(sample_type, count, arg2));
            }
            2 => {
                let count = expected_sample_count(rep, tile_w, tile_h, channels).unwrap_or(0);
                let _ = store.seed_source_tile(rep, coord, make_tile(sample_type, count, arg2));
            }
            3 => {
                let rx = u32::from(arg1 & 3);
                let ry = u32::from(arg2 & 3);
                let _ = store.mutate_tile_region(rep, coord, (rx, ry, 2, 2), |cur, _, _| {
                    Ok(make_tile(cur.sample_type(), cur.sample_count(), arg2))
                });
            }
            4 => {
                let _ = store.hint_prepare(rep);
            }
            5 => {
                let policy = if arg1 & 1 == 0 {
                    IdleSyncPolicy::Off
                } else {
                    IdleSyncPolicy::Adaptive {
                        quiet_window_ms: u64::from(arg1 & 15),
                        tile_quantum: usize::from(arg2 & 7),
                        max_pool_fraction: f32::from(arg2) / 128.0,
                    }
                };
                let _ = store.set_idle_policy(policy);
            }
            6 => {
                store.advance_idle_clock_ms(u64::from(arg2));
                let _ = store.step_idle_sync(u64::from(arg1.max(1)) * 10);
            }
            7 => {
                let _guard = store.enter_fg();
                let _ = store.step_idle_sync(100);
            }
            8 => {
                let _ = pool.trim_to_soft_watermark();
            }
            _ => {
                let _ = (
                    store.auth_epoch(coord),
                    store.auth_rep(coord),
                    store.view_epoch(rep, coord),
                    store.present_mask(coord),
                    store.mip_damage(coord),
                    store.is_resident(rep, coord),
                );
                mask.remove(rep);
            }
        }
        assert!(pool.live_bytes() <= pool.hard_budget());
        assert!(pool.live_bytes() <= pool.peak_live_bytes());
    }
    drop(store);
    assert_eq!(pool.live_bytes(), 0);
}

fuzz_target!(|data: &[u8]| -> Corpus {
    if data.len() > MAX_META_FUZZ_INPUT_BYTES {
        return Corpus::Reject;
    }

    let standard = parser_fuzz_budget();
    let flags = data.first().copied().unwrap_or(0);

    exercise_zip(data, flags, &standard);
    exercise_style_and_cli(data, &standard);
    exercise_store(data);

    if data.len() >= 5 {
        let mode = data[0];
        let clamped = clamped_parser_budget(&data[1..5]);
        let payload = &data[5..];
        if mode & 1 == 0 {
            exercise_zip(payload, mode, &clamped);
        } else {
            exercise_style_and_cli(payload, &clamped);
        }
    }

    Corpus::Keep
});
