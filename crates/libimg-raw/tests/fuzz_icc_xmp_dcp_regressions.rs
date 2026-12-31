#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

//! Deterministic replay of `fuzz/corpus/fuzz_icc_xmp_dcp` plus boundary and
//! byte-mutation regression tests for ICC, XMP/sidecar, DCP, lens TOML, and DNG
//! opcode-list parsers.

use std::fs;
use std::path::PathBuf;

use libimg_core::xmp::{XmpDocument, merge_xmp_disjoint};
use libimg_core::{
    AlphaMode, ChannelLayout, ColorLabelMap, KeywordDelimiter, KeywordEscapeMode, MetadataPolicy,
    ResourceBudget, convert_hierarchical_keyword, convert_hierarchical_keywords,
    join_hierarchical_keyword, scrub_xmp, scrub_xmp_preserving_gain_map,
    split_hierarchical_keyword,
};
use libimg_ops::{
    ClutInterpolation, ColorProfile, ColorTransform, ColorTransformOptions, ProfileColorSpace,
    RenderingIntent, inspect_icc_profile,
};
use libimg_raw::{
    DngCameraProfile, LensCorrectionProfile, OpcodePolicy, apply_opcode_list_raw_u16,
    apply_opcode_list_rgba_f32, encode_opcode_list, parse_opcode_list, validate_opcode_list_header,
};
use libimg_test::fuzz::mutate_bytes;

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/fuzz_icc_xmp_dcp")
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

fn exercise_all(bytes: &[u8], flags: u8, budget: &ResourceBudget) {
    if inspect_icc_profile(bytes, budget).is_ok() {
        assert!((bytes.len() as u64) <= budget.max_metadata_bytes);
    }
    if let Ok(profile) = ColorProfile::from_icc(bytes, budget) {
        assert!((bytes.len() as u64) <= budget.max_metadata_bytes);
        assert_eq!(profile.raw_icc_bytes(), Some(bytes));
        assert!(profile.is_equivalent_to(&profile));
        let srgb = ColorProfile::srgb();
        let opts = ColorTransformOptions {
            rendering_intent: match flags & 3 {
                0 => RenderingIntent::Perceptual,
                1 => RenderingIntent::RelativeColorimetric,
                2 => RenderingIntent::Saturation,
                _ => RenderingIntent::AbsoluteColorimetric,
            },
            interpolation: if flags & 4 != 0 {
                ClutInterpolation::Trilinear
            } else {
                ClutInterpolation::Tetrahedral
            },
        };
        if let Ok(xf) = ColorTransform::new_with_options(&profile, &srgb, opts, budget) {
            assert!(xf.scratch_bytes() <= budget.max_live_bytes);
            match profile.color_space() {
                ProfileColorSpace::Cmyk => {
                    let src = [0.0, 0.25, 0.5, 0.1, 1.0, 1.0, 1.0, 1.0];
                    let mut dst = [0.0f32; 8];
                    let _ = xf.apply_f32(
                        &src,
                        ChannelLayout::Cmyk,
                        &mut dst,
                        ChannelLayout::Rgba,
                        AlphaMode::Straight,
                    );
                }
                ProfileColorSpace::Gray => {
                    let src = [0.0, 0.5, 1.0];
                    let mut dst = [0.0f32; 9];
                    let _ = xf.apply_f32(
                        &src,
                        ChannelLayout::Gray,
                        &mut dst,
                        ChannelLayout::Rgb,
                        AlphaMode::Straight,
                    );
                }
                ProfileColorSpace::Rgb => {
                    let mut px = [[0.25, 0.5, 0.75, 0.5]];
                    if xf
                        .apply_rgba_f32_in_place(&mut px, AlphaMode::Straight)
                        .is_ok()
                    {
                        assert_eq!(px[0][3].to_bits(), 0.5f32.to_bits());
                    }
                }
            }
        }
    }

    for policy in [
        MetadataPolicy::KeepAll,
        MetadataPolicy::web_safe(),
        MetadataPolicy::StripAllExceptColor,
    ] {
        if let Ok(Some(s)) = scrub_xmp(bytes, policy, budget) {
            assert!((s.len() as u64) <= budget.max_metadata_bytes);
        }
        if let Ok(Some(s)) = scrub_xmp_preserving_gain_map(bytes, policy, budget) {
            assert!((s.len() as u64) <= budget.max_metadata_bytes);
        }
    }
    if let Ok(doc) = XmpDocument::parse(bytes, budget) {
        assert!(doc.metadata.validate().is_ok());
        assert!(doc.crs.validate().is_ok());
        let xml = doc.to_xml_with_budget(budget).expect("roundtrip xml");
        assert!((xml.len() as u64) <= budget.max_metadata_bytes);
        let merged = merge_xmp_disjoint(&doc, &doc, &doc, budget).expect("self merge");
        assert!(merged.is_clean() && !merged.has_conflicts());
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let segs =
            split_hierarchical_keyword(text, KeywordDelimiter::Pipe, KeywordEscapeMode::Escape);
        let joined =
            join_hierarchical_keyword(&segs, KeywordDelimiter::Pipe, KeywordEscapeMode::Escape);
        assert_eq!(
            split_hierarchical_keyword(&joined, KeywordDelimiter::Pipe, KeywordEscapeMode::Escape),
            segs
        );
        let _ = convert_hierarchical_keyword(
            text,
            KeywordDelimiter::Pipe,
            KeywordDelimiter::Slash,
            KeywordEscapeMode::WarnOnly,
            budget,
        );
        let lines: Vec<&str> = text.lines().take(16).collect();
        let _ = convert_hierarchical_keywords(
            &lines,
            KeywordDelimiter::Pipe,
            KeywordDelimiter::Slash,
            KeywordEscapeMode::WarnOnly,
            budget,
        );
        let _ = ColorLabelMap::from_entries(
            lines
                .iter()
                .take(8)
                .enumerate()
                .map(|(i, s)| (i as u8 + 1, *s)),
        );
        if let Ok(dcp) = DngCameraProfile::from_toml_str(text) {
            assert!(dcp.validate().is_ok());
        }
        if let Ok(lens) = LensCorrectionProfile::from_toml_str(text) {
            assert!(lens.validate().is_ok());
        }
    }

    if let Ok(dcp) = DngCameraProfile::from_dcp_bytes(bytes, budget) {
        assert!(dcp.validate().is_ok());
        if let Ok(xf) = dcp.resolve_transform([0.5, 1.0, 0.75]) {
            let _ = xf.apply_pixel([0.25, 0.5, 0.75, 1.0]);
        }
    }
    if bytes.len() >= 4 {
        let _ = validate_opcode_list_header(
            [bytes[0], bytes[1], bytes[2], bytes[3]],
            bytes.len() as u64,
            Some(0),
        );
    }
    let policy = OpcodePolicy {
        ignore_if_optional: flags & 1 != 0,
        is_preview: flags & 2 != 0,
    };
    if let Ok(list) = parse_opcode_list(bytes, None, policy, budget) {
        let _ = encode_opcode_list(&list);
        if list.entries.len() <= 16 {
            let mut raw = vec![1024u16; 64];
            if let Ok((nw, nh, _, _)) =
                apply_opcode_list_raw_u16(8, 8, 4095, &mut raw, &list, policy, budget)
            {
                assert_eq!(raw.len(), (nw as usize) * (nh as usize));
            }
            let mut rgba = vec![[0.2, 0.4, 0.6, 1.0]; 64];
            if let Ok((nw, nh, _, _)) =
                apply_opcode_list_rgba_f32(8, 8, &mut rgba, &list, policy, budget)
            {
                assert_eq!(rgba.len(), (nw as usize) * (nh as usize));
            }
        }
    }
}

#[test]
fn replay_fuzz_icc_xmp_dcp_corpus_and_mutations() {
    let dir = corpus_dir();
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read fuzz_icc_xmp_dcp corpus")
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
    let tight = ResourceBudget {
        max_metadata_bytes: 128,
        max_live_bytes: 512,
        max_total_bytes: 1024,
        ..budget.clone()
    };
    for (idx, path) in entries.iter().enumerate() {
        let bytes = fs::read(path).expect("read seed");
        exercise_all(&bytes, idx as u8, &budget);
        exercise_all(&bytes, (idx as u8).wrapping_add(3), &tight);
        for m in 0..4u64 {
            let mutated = mutate_bytes(&bytes, (idx as u64) * 31 + m, 4);
            exercise_all(&mutated, m as u8, &budget);
        }
    }
}

#[test]
fn valid_and_adversarial_icc_xmp_dcp_seeds_match_contracts() {
    let dir = corpus_dir();
    let budget = parser_budget();

    assert!(
        ColorProfile::from_icc(
            &fs::read(dir.join("icc_v2_rgb_gamma.icc")).unwrap(),
            &budget
        )
        .is_ok()
    );
    assert!(
        ColorProfile::from_icc(&fs::read(dir.join("icc_v4_rgb_para.icc")).unwrap(), &budget)
            .is_ok()
    );
    assert!(
        ColorProfile::from_icc(
            &fs::read(dir.join("icc_v2_gray_table.icc")).unwrap(),
            &budget
        )
        .is_ok()
    );
    assert!(
        ColorProfile::from_icc(
            &fs::read(dir.join("icc_v2_cmyk_mft1.icc")).unwrap(),
            &budget
        )
        .is_ok()
    );
    assert!(
        ColorProfile::from_icc(
            &fs::read(dir.join("icc_bad_tag_count.icc")).unwrap(),
            &budget
        )
        .is_err()
    );
    assert!(
        ColorProfile::from_icc(&fs::read(dir.join("icc_bad_magic.icc")).unwrap(), &budget).is_err()
    );

    let xmp_ok = fs::read(dir.join("xmp_valid_full.xmp")).unwrap();
    let doc = XmpDocument::parse(&xmp_ok, &budget).expect("valid xmp");
    assert_eq!(doc.metadata.rating, Some(3));
    assert!(
        XmpDocument::parse(&fs::read(dir.join("xmp_bad_doctype.xmp")).unwrap(), &budget).is_err()
    );
    assert!(
        XmpDocument::parse(&fs::read(dir.join("xmp_deep_nest.xmp")).unwrap(), &budget).is_err()
    );

    for (name, expect_clean) in [
        ("xmp_merge_disjoint.bin", true),
        ("xmp_merge_conflict.bin", false),
    ] {
        let raw = fs::read(dir.join(name)).unwrap();
        let parts: Vec<&[u8]> = raw.splitn(3, |&b| b == 0).collect();
        let b = XmpDocument::parse(parts[0], &budget).unwrap();
        let o = XmpDocument::parse(parts[1], &budget).unwrap();
        let t = XmpDocument::parse(parts[2], &budget).unwrap();
        let res = merge_xmp_disjoint(&b, &o, &t, &budget).unwrap();
        assert_eq!(res.is_clean(), expect_clean, "{name}");
    }

    assert!(
        DngCameraProfile::from_dcp_bytes(
            &fs::read(dir.join("dcp_valid_identity.dcp")).unwrap(),
            &budget
        )
        .is_ok()
    );
    assert!(
        DngCameraProfile::from_dcp_bytes(
            &fs::read(dir.join("dcp_bad_ifd_offset.dcp")).unwrap(),
            &budget
        )
        .is_err()
    );
    assert!(
        LensCorrectionProfile::from_toml_str(
            &fs::read_to_string(dir.join("lens_valid.toml")).unwrap()
        )
        .is_ok()
    );
    assert!(
        LensCorrectionProfile::from_toml_str(
            &fs::read_to_string(dir.join("lens_invalid_nan.toml")).unwrap()
        )
        .is_err()
    );

    let op_ok = fs::read(dir.join("opcode_trim_and_vig.bin")).unwrap();
    let list =
        parse_opcode_list(&op_ok, None, OpcodePolicy::default(), &budget).expect("valid opcodes");
    assert_eq!(list.entries.len(), 2);
    assert!(
        parse_opcode_list(
            &fs::read(dir.join("opcode_count_bomb.bin")).unwrap(),
            None,
            OpcodePolicy::default(),
            &budget
        )
        .is_err()
    );
}
