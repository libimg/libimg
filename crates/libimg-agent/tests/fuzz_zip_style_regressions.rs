#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

//! Deterministic replay of `fuzz/corpus/fuzz_zip_style_store` for ZIP/EIP
//! archive indexing, `StyleProfile` TOML/JSON, and CLI geometry parsers.

use std::fs;
use std::path::PathBuf;

use libimg_agent::{
    GeometrySpec, StyleOverrides, parse_anchor_cli, parse_aspect_cli, parse_crop_cli,
    parse_homography_cli, parse_output_size_cli, parse_pair_f64_cli,
};
use libimg_core::ResourceBudget;
use libimg_io::{
    EipEntryRole, SliceSource, ZipInspectOptions, inspect_zip_bytes, inspect_zip_source,
    inspect_zip_source_with_options,
};
use libimg_ops::color_match::StyleApplyOptions;
use libimg_raw::StyleProfile;
use libimg_test::fuzz::mutate_bytes;

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/fuzz_zip_style_store")
}

fn parser_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 256,
        max_height: 256,
        max_pixels: 16_384,
        max_live_bytes: 256 * 1024,
        max_total_bytes: 512 * 1024,
        max_wall_ms: 1_000,
        max_frames: 4,
        max_ifd_entries: 32,
        max_scans: 4,
        max_decompressed_ratio: 16,
        max_chunk_bytes: 128 * 1024,
        max_recursion_depth: 8,
        max_bytes_read: 128 * 1024,
        max_range_requests: 256,
        max_metadata_bytes: 64 * 1024,
        max_tile_count: 16,
    }
}

fn exercise(bytes: &[u8], budget: &ResourceBudget) {
    if let Ok(idx) = inspect_zip_bytes(bytes, budget) {
        assert_eq!(idx.archive_len, bytes.len() as u64);
        assert!(idx.total_uncompressed_bytes <= budget.max_total_bytes);
        let src = SliceSource::new(bytes);
        assert_eq!(inspect_zip_source(&src, budget).unwrap(), idx);
        let mut spans: Vec<(u64, u64)> = idx
            .entries
            .iter()
            .map(|e| (e.local_header_range.offset, e.data_range.end().unwrap()))
            .collect();
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(w[0].1 <= w[1].0);
        }
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        for parsed in [
            StyleProfile::from_toml_str(text).ok(),
            serde_json::from_str::<StyleProfile>(text).ok(),
        ]
        .into_iter()
        .flatten()
        {
            if parsed.validate().is_ok() {
                let mut rgba = vec![[0.25, 0.5, 0.75, 1.0]; 16];
                let _ = parsed.apply_rgba_f32(
                    4,
                    4,
                    &mut rgba,
                    None,
                    &StyleApplyOptions::default(),
                    budget,
                );
            }
        }
        let _ = serde_json::from_str::<StyleOverrides>(text);
        let _ = serde_json::from_str::<GeometrySpec>(text);
        for line in text.lines().take(8) {
            let _ = parse_crop_cli(line);
            if let Ok((w, h)) = parse_aspect_cli(line) {
                assert!(w > 0 && h > 0);
            }
            if let Ok([x, y]) = parse_anchor_cli(line) {
                assert!(x.is_finite() && y.is_finite());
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
}

#[test]
fn replay_fuzz_zip_style_corpus_and_mutations() {
    let dir = corpus_dir();
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read fuzz_zip_style_store corpus")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();
    assert!(
        entries.len() >= 15,
        "expected >= 15 seeds, got {}",
        entries.len()
    );

    let budget = parser_budget();
    for (idx, path) in entries.iter().enumerate() {
        let bytes = fs::read(path).expect("read seed");
        exercise(&bytes, &budget);
        for m in 0..4u64 {
            let mutated = mutate_bytes(&bytes, (idx as u64) * 17 + m, 4);
            exercise(&mutated, &budget);
        }
    }
}

#[test]
fn zip_and_cli_geometry_seeds_match_contracts() {
    let dir = corpus_dir();
    let budget = parser_budget();

    let eip = inspect_zip_bytes(&fs::read(dir.join("zip_eip_stored.zip")).unwrap(), &budget)
        .expect("valid eip zip");
    assert_eq!(eip.entries.len(), 9);
    assert!(eip.find_eip_role(EipEntryRole::Manifest).is_some());
    assert!(eip.find_eip_role(EipEntryRole::RawImage).is_some());
    assert!(eip.find_eip_role(EipEntryRole::Settings).is_some());
    assert!(eip.find_eip_role(EipEntryRole::Mask).is_some());
    assert!(eip.find_eip_role(EipEntryRole::ColorProfile).is_some());
    assert!(eip.find_eip_role(EipEntryRole::LensCast).is_some());
    assert!(eip.find_eip_role(EipEntryRole::SidecarXmp).is_some());
    assert!(eip.find_eip_role(EipEntryRole::Directory).is_some());
    assert!(eip.find_eip_role(EipEntryRole::Other).is_some());

    for bad in [
        "zip_ratio_bomb.zip",
        "zip_traversal.zip",
        "zip_abs_path.zip",
        "zip_encrypted.zip",
        "zip_overlap.zip",
        "zip_bad_eocd.zip",
        "zip_dup_name.zip",
    ] {
        assert!(
            inspect_zip_bytes(&fs::read(dir.join(bad)).unwrap(), &budget).is_err(),
            "expected rejection for {bad}"
        );
    }

    let enc = fs::read(dir.join("zip_encrypted.zip")).unwrap();
    let allow_enc = ZipInspectOptions {
        reject_encrypted: false,
        ..ZipInspectOptions::default()
    };
    let enc_idx = inspect_zip_source_with_options(&SliceSource::new(&enc), allow_enc, &budget)
        .expect("encrypted allowed when reject_encrypted=false");
    assert!(enc_idx.entries[0].is_encrypted);

    assert!(parse_homography_cli("1,0,0,0,1,0,0,0,1").is_ok());
    assert!(parse_homography_cli("nan,0,0,0,1,0,0,0,1").is_err());
    assert_eq!(parse_aspect_cli("16:9").unwrap(), (16, 9));
    assert!(parse_aspect_cli("0:0").is_err());
    assert_eq!(parse_output_size_cli("640x480").unwrap(), [640, 480]);
    assert!(parse_output_size_cli("0x0").is_err());
    assert!(
        StyleProfile::from_toml_str(&fs::read_to_string(dir.join("style_invalid.toml")).unwrap())
            .is_err()
    );
}
