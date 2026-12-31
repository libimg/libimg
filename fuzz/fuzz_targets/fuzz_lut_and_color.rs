#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::{Corpus, fuzz_target};
use libimg_core::ResourceBudget;
use libimg_fuzz::{MAX_LUT_FUZZ_INPUT_BYTES, clamped_parser_budget, parser_fuzz_budget};
use libimg_ops::ClutInterpolation;
use libimg_ops::lut::{
    CubeLut, Lut3dlOptions, MAX_CSP_METADATA_BYTES, ShapedLut, parse_3dl_lut,
    parse_3dl_lut_with_options, parse_3dl_shaped_lut, parse_3dl_shaped_lut_with_options,
    parse_csp_lut, parse_cube_comments, parse_cube_lut,
};

const PROBE_RGB: [[f32; 3]; 5] = [
    [0.0, 0.0, 0.0],
    [0.25, 0.5, 0.75],
    [1.0, 1.0, 1.0],
    [-1.5, 2.5, 0.5],
    [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
];

fn assert_cube_invariants(lut: &CubeLut, input_len: usize, budget: &ResourceBudget) {
    assert!((input_len as u64) <= budget.max_bytes_read);
    assert!(lut.validate().is_ok(), "parsed CubeLut failed validate()");
    assert!((lut.table_bytes() as u64) <= budget.max_live_bytes);
    assert!((lut.table_bytes() as u64) <= budget.max_total_bytes);
    assert_eq!(lut.entries().len(), lut.entry_count());
    for interp in [ClutInterpolation::Tetrahedral, ClutInterpolation::Trilinear] {
        for rgb in PROBE_RGB {
            let out = lut.eval_rgb(rgb, interp);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "CubeLut::eval_rgb({rgb:?}, {interp:?}) produced non-finite {out:?}"
            );
        }
    }
    let mut px = [[0.2, 0.4, 0.6, 0.75]];
    lut.apply_rgba_f32(&mut px, ClutInterpolation::Tetrahedral);
    assert_eq!(px[0][3], 0.75);
}

fn assert_shaped_invariants(lut: ShapedLut, input_len: usize, budget: &ResourceBudget) {
    assert!((input_len as u64) <= budget.max_bytes_read);
    assert!(lut.validate().is_ok(), "parsed ShapedLut failed validate()");
    let meta_bytes: u64 = lut
        .metadata()
        .iter()
        .map(|s| (core::mem::size_of::<String>() + s.len()) as u64)
        .sum();
    assert!(meta_bytes <= MAX_CSP_METADATA_BYTES);
    assert!(meta_bytes <= budget.max_live_bytes);
    assert!((lut.table().table_bytes() as u64) <= budget.max_live_bytes);
    for shaper in lut.prelut() {
        assert!(!shaper.is_empty());
        assert_eq!(shaper.inputs().len(), shaper.outputs().len());
        let _ = shaper.is_identity();
        let _ = shaper.is_affine_unit();
    }
    let (lo, hi) = lut.input_domain();
    for c in 0..3 {
        assert!(lo[c].is_finite() && hi[c].is_finite() && lo[c] < hi[c]);
    }
    for interp in [ClutInterpolation::Tetrahedral, ClutInterpolation::Trilinear] {
        for rgb in PROBE_RGB {
            let out = lut.eval_rgb(rgb, interp);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "ShapedLut::eval_rgb({rgb:?}, {interp:?}) produced non-finite {out:?}"
            );
        }
    }
    if let Ok(baked) = lut.to_cube_lut(2, budget) {
        assert_cube_invariants(&baked, input_len, budget);
    }
    if let Ok(cube) = lut.try_into_cube_lut() {
        assert_cube_invariants(&cube, input_len, budget);
    }
}

fn exercise_all_luts(bytes: &[u8], opts: Lut3dlOptions, budget: &ResourceBudget) {
    if let Ok(lut) = parse_cube_lut(bytes, budget) {
        assert_cube_invariants(&lut, bytes.len(), budget);
        if lut.entry_count() <= 64
            && let Ok(serialized) = lut.to_cube_bytes(budget)
        {
            assert!((serialized.len() as u64) <= budget.max_live_bytes);
        }
    }

    if let Ok(comments) = parse_cube_comments(bytes, budget) {
        assert!((bytes.len() as u64) <= budget.max_bytes_read);
        let total: u64 = comments
            .iter()
            .map(|c| (core::mem::size_of::<String>() + c.len()) as u64)
            .sum();
        assert!(total <= budget.max_live_bytes);
        assert!(total <= budget.max_total_bytes);
    }

    if let Ok(lut) = parse_3dl_lut(bytes, budget) {
        assert_cube_invariants(&lut, bytes.len(), budget);
    }
    if let Ok(lut) = parse_3dl_lut_with_options(bytes, opts, budget) {
        assert!(opts.validate().is_ok());
        assert_cube_invariants(&lut, bytes.len(), budget);
    }

    if let Ok(shaped) = parse_3dl_shaped_lut(bytes, budget) {
        assert_shaped_invariants(shaped, bytes.len(), budget);
    }
    if let Ok(shaped) = parse_3dl_shaped_lut_with_options(bytes, opts, budget) {
        assert!(opts.validate().is_ok());
        assert_shaped_invariants(shaped, bytes.len(), budget);
    }

    if let Ok(shaped) = parse_csp_lut(bytes, budget) {
        assert_shaped_invariants(shaped, bytes.len(), budget);
    }
}

fuzz_target!(|data: &[u8]| -> Corpus {
    if data.len() > MAX_LUT_FUZZ_INPUT_BYTES {
        return Corpus::Reject;
    }

    let budget = parser_fuzz_budget();
    let clamped = clamped_parser_budget(data);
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

    exercise_all_luts(payload, opts, &budget);
    exercise_all_luts(payload, opts, &clamped);

    Corpus::Keep
});
