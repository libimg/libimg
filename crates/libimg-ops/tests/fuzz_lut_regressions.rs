#![forbid(unsafe_code)]

//! Deterministic replay of `fuzz/corpus/fuzz_lut_and_color` plus boundary and
//! byte-mutation regression tests for `libimg_ops::lut` (`.cube`, `.3dl`,
//! `.csp`) parsers (GitHub Issue #3).

use std::fs;
use std::path::PathBuf;

use libimg_core::{ImgError, ResourceBudget};
use libimg_ops::ClutInterpolation;
use libimg_ops::lut::{
    CubeLut, CubeLutKind, Lut3dlOptions, MAX_CSP_METADATA_BYTES, ShapedLut, parse_3dl_lut,
    parse_3dl_lut_with_options, parse_3dl_shaped_lut, parse_3dl_shaped_lut_with_options,
    parse_csp_lut, parse_cube_comments, parse_cube_lut,
};
use libimg_test::fuzz::mutate_bytes;

const PROBE_RGB: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [0.25, 0.5, 0.75],
    [1.0, 1.0, 1.0],
    [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
];

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/fuzz_lut_and_color")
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

fn check_cube(lut: &CubeLut, input_len: usize, budget: &ResourceBudget) {
    assert!((input_len as u64) <= budget.max_bytes_read);
    assert!(lut.validate().is_ok());
    assert!((lut.table_bytes() as u64) <= budget.max_live_bytes);
    for interp in [ClutInterpolation::Tetrahedral, ClutInterpolation::Trilinear] {
        for rgb in PROBE_RGB {
            assert!(lut.eval_rgb(rgb, interp).iter().all(|v| v.is_finite()));
        }
    }
}

fn check_shaped(lut: ShapedLut, input_len: usize, budget: &ResourceBudget) {
    assert!((input_len as u64) <= budget.max_bytes_read);
    assert!(lut.validate().is_ok());
    let meta_bytes: u64 = lut
        .metadata()
        .iter()
        .map(|s| (core::mem::size_of::<String>() + s.len()) as u64)
        .sum();
    assert!(meta_bytes <= MAX_CSP_METADATA_BYTES.min(budget.max_live_bytes));
    assert!((lut.table().table_bytes() as u64) <= budget.max_live_bytes);
    for rgb in PROBE_RGB {
        assert!(
            lut.eval_rgb(rgb, ClutInterpolation::Tetrahedral)
                .iter()
                .all(|v| v.is_finite())
        );
    }
    if let Ok(baked) = lut.to_cube_lut(2, budget) {
        check_cube(&baked, input_len, budget);
    }
    if let Ok(cube) = lut.try_into_cube_lut() {
        check_cube(&cube, input_len, budget);
    }
}

fn exercise_seed(data: &[u8], budget: &ResourceBudget) {
    let (opts, payload) = if let Some(rest) = data.strip_prefix(b"3D\0")
        && rest.len() >= 2
    {
        let map_depth = |b: u8| if b == 0 { None } else { Some(b % 24) };
        (
            Lut3dlOptions {
                input_bit_depth: map_depth(rest[0]),
                output_bit_depth: map_depth(rest[1]),
            },
            &rest[2..],
        )
    } else {
        (
            Lut3dlOptions {
                input_bit_depth: Some(10),
                output_bit_depth: Some(12),
            },
            data,
        )
    };
    if let Ok(lut) = parse_cube_lut(payload, budget) {
        check_cube(&lut, payload.len(), budget);
    }
    if let Ok(comments) = parse_cube_comments(payload, budget) {
        let total: u64 = comments
            .iter()
            .map(|c| (core::mem::size_of::<String>() + c.len()) as u64)
            .sum();
        assert!(total <= budget.max_live_bytes);
    }
    if let Ok(lut) = parse_3dl_lut(payload, budget) {
        check_cube(&lut, payload.len(), budget);
    }
    if let Ok(lut) = parse_3dl_lut_with_options(payload, opts, budget) {
        check_cube(&lut, payload.len(), budget);
    }
    if let Ok(shaped) = parse_3dl_shaped_lut(payload, budget) {
        check_shaped(shaped, payload.len(), budget);
    }
    if let Ok(shaped) = parse_3dl_shaped_lut_with_options(payload, opts, budget) {
        check_shaped(shaped, payload.len(), budget);
    }
    if let Ok(shaped) = parse_csp_lut(payload, budget) {
        check_shaped(shaped, payload.len(), budget);
    }
}

#[test]
fn replay_fuzz_lut_and_color_corpus_and_mutations() {
    let dir = corpus_dir();
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read fuzz_lut_and_color corpus")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();
    assert!(
        entries.len() >= 15,
        "expected >= 15 synthetic LUT fuzz seeds, found {}",
        entries.len()
    );

    let budget = parser_budget();
    let tight = ResourceBudget {
        max_live_bytes: 256,
        max_total_bytes: 512,
        max_bytes_read: 512,
        ..budget.clone()
    };

    for (idx, path) in entries.iter().enumerate() {
        let data = fs::read(path).expect("read seed");
        exercise_seed(&data, &budget);
        exercise_seed(&data, &tight);
        for round in 0..24u64 {
            let mutated = mutate_bytes(&data, ((idx as u64) << 16) | (round + 1), 2);
            exercise_seed(&mutated, &budget);
            exercise_seed(&mutated, &tight);
        }
    }
}

#[test]
fn lut_valid_and_bomb_seeds_match_contract() {
    let dir = corpus_dir();
    let budget = parser_budget();

    let c1_raw = fs::read(dir.join("cube_1d_valid.cube")).unwrap();
    let c1 = parse_cube_lut(&c1_raw, &budget).unwrap();
    assert_eq!(c1.kind(), CubeLutKind::OneD);
    assert_eq!(c1.size(), 3);
    assert_eq!(c1.title(), Some("Synth 1D"));
    let comments = parse_cube_comments(&c1_raw, &budget).unwrap();
    assert_eq!(comments.len(), 2);

    let c3 = parse_cube_lut(&fs::read(dir.join("cube_3d_valid.cube")).unwrap(), &budget).unwrap();
    assert_eq!(c3.kind(), CubeLutKind::ThreeD);
    assert_eq!(c3.size(), 2);

    for bad in [
        "cube_oversized_1d.cube",
        "cube_oversized_3d.cube",
        "cube_nan_inf.cube",
        "cube_nul_byte.cube",
        "cube_invalid_utf8.bin",
    ] {
        let raw = fs::read(dir.join(bad)).unwrap();
        assert!(
            parse_cube_lut(&raw, &budget).is_err(),
            "expected {bad} to fail parse_cube_lut"
        );
    }

    // Tight budget rejects comment-heavy .cube and within-spec 3D grid exceeding max_live_bytes.
    let many_comments = fs::read(dir.join("cube_many_comments.cube")).unwrap();
    let tight_live = ResourceBudget {
        max_live_bytes: 256,
        max_total_bytes: 256,
        ..budget.clone()
    };
    assert!(matches!(
        parse_cube_comments(&many_comments, &tight_live),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        parse_cube_lut(b"LUT_3D_SIZE 64\n0 0 0\n", &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // .3dl valid uniform + non-uniform shaped vs non-monotonic/duplicate shaper knots.
    let u2 = parse_3dl_lut(
        &fs::read(dir.join("lut3dl_uniform_2.3dl")).unwrap(),
        &budget,
    )
    .unwrap();
    assert_eq!(u2.size(), 2);
    let s3_raw = fs::read(dir.join("lut3dl_shaped_3.3dl")).unwrap();
    assert!(parse_3dl_lut(&s3_raw, &budget).is_err());
    let s3 = parse_3dl_shaped_lut(&s3_raw, &budget).unwrap();
    assert_eq!(s3.table().size(), 3);
    for bad in ["lut3dl_non_monotonic.3dl", "lut3dl_dup_knots.3dl"] {
        let raw = fs::read(dir.join(bad)).unwrap();
        assert!(parse_3dl_lut(&raw, &budget).is_err(), "{bad}");
        assert!(parse_3dl_shaped_lut(&raw, &budget).is_err(), "{bad}");
    }

    // .csp valid 1D/3D vs non-monotonic, duplicate knots, unclosed metadata, oversized 3D,
    // and huge BEGIN METADATA exceeding MAX_CSP_METADATA_BYTES.
    let csp1 = parse_csp_lut(
        &fs::read(dir.join("csp_1d_meta_crlf.csp")).unwrap(),
        &budget,
    )
    .unwrap();
    assert_eq!(csp1.metadata(), &["author=synth", "", "note=ok"]);
    let csp3 = parse_csp_lut(&fs::read(dir.join("csp_3d_valid.csp")).unwrap(), &budget).unwrap();
    assert_eq!(csp3.table().kind(), CubeLutKind::ThreeD);
    for bad in [
        "csp_non_monotonic.csp",
        "csp_dup_knots.csp",
        "csp_unclosed_meta.csp",
        "csp_oversized_3d.csp",
    ] {
        let raw = fs::read(dir.join(bad)).unwrap();
        assert!(parse_csp_lut(&raw, &budget).is_err(), "{bad}");
    }
    let mut huge_meta = String::from("CSPLUTV100\n1D\nBEGIN METADATA\n");
    let line = format!("{}\n", "m".repeat(1024));
    for _ in 0..70 {
        huge_meta.push_str(&line);
    }
    huge_meta.push_str("END METADATA\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 0 0\n1 1 1\n");
    assert!(parse_csp_lut(huge_meta.as_bytes(), &budget).is_err());
}
