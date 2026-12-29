#![cfg(not(target_arch = "wasm32"))]

use libimg_core::{BudgetKind, ResourceBudget};
use libimg_ops::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use libimg_ops::{
    AdaptiveApplyMode, AlignedImagePair, CIE_D50_XYZ, CIE_D65_XYZ, COLORCHECKER_CLASSIC_24,
    COLORCHECKER_CLASSIC_COLS, COLORCHECKER_CLASSIC_ROWS, ChartGeometry, ChartSampleOptions,
    ClutInterpolation, ColorMatchOptions, CubeLut, CubeLutKind, CubeWriteOptions,
    HighlightCompression, LookFitOptions, LookStageApply, LutColorSpace, MAX_CUBE_LINE_BYTES,
    MAX_CUBE_LUT_BYTES, MAX_CUBE_TITLE_BYTES, PatchRejection, SensorFitOptions, SensorPatchPair,
    StyleApplyOptions, apply_look_stages_rgba_f32, delta_e_2000_lab, delta_e_2000_rgb,
    evaluate_color_match, evaluate_color_match_rgba_f32, fit_look_from_pairs,
    fit_look_from_patches, fit_sensor_matrix, lab_to_xyz, linear_srgb_to_xyz_d50,
    linear_srgb_to_xyz_d65, parse_cube_comments, parse_cube_lut, sample_chart_patches, xyz_to_lab,
};

fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as f32) / ((1u32 << 24) as f32)
}

fn inv3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        [c00 / det, c10 / det, c20 / det],
        [c01 / det, c11 / det, c21 / det],
        [c02 / det, c12 / det, c22 / det],
    ]
}

fn mv3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn assert_lut_bounded_and_monotonic(lut: &CubeLut) {
    let n = lut.size();
    let e = lut.entries();
    assert_eq!(e.len(), n * n * n);
    for row in e {
        for &v in row {
            assert!(v.is_finite() && (0.0..=1.0).contains(&v), "bad entry {v}");
        }
    }
    let oy = n;
    let oz = n * n;
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let idx = r + g * oy + b * oz;
                if r + 1 < n {
                    assert!(e[idx + 1][0] >= e[idx][0], "R reversal at ({r},{g},{b})");
                }
                if g + 1 < n {
                    assert!(e[idx + oy][1] >= e[idx][1], "G reversal at ({r},{g},{b})");
                }
                if b + 1 < n {
                    assert!(e[idx + oz][2] >= e[idx][2], "B reversal at ({r},{g},{b})");
                }
            }
        }
    }
}

/// Smooth synthetic "Classic Chrome"-style film simulation mapping linear sRGB
/// (including HDR `> 1.0` highlights) to encoded sRGB in `[0, 1]`.
fn synthetic_film_sim_srgb(lin: [f32; 3]) -> [f32; 3] {
    // Soft C1 highlight roll-off to ceiling 0.90 linear.
    let hc = HighlightCompression {
        knee: 0.55,
        ceiling: 0.90,
        rolloff: 1.1,
        chroma_preserve: 0.6,
    };
    let c = hc.apply_rgb([lin[0].max(0.0), lin[1].max(0.0), lin[2].max(0.0)]);
    // Mild cross-channel color twist (muted greens/cyans, slightly warm reds).
    let m = [
        (1.03 * c[0] + 0.01 * c[1] - 0.02 * c[2]).max(0.0),
        (-0.01 * c[0] + 0.97 * c[1] + 0.03 * c[2]).max(0.0),
        (0.01 * c[0] + 0.03 * c[1] + 0.95 * c[2]).max(0.0),
    ];
    // Encode to sRGB, apply gentle S-curve + cool-shadow / warm-highlight split tone.
    let s = [
        linear_to_srgb_channel(m[0]).clamp(0.0, 1.0),
        linear_to_srgb_channel(m[1]).clamp(0.0, 1.0),
        linear_to_srgb_channel(m[2]).clamp(0.0, 1.0),
    ];
    let curve = |x: f32| -> f32 {
        let sc = x + 0.14 * (x - 0.5) * 4.0 * x * (1.0 - x);
        (0.02 * (1.0 - x) + sc * 0.96).clamp(0.0, 1.0)
    };
    let y = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
    let sh = (1.0 - y) * (1.0 - y) * y * 4.0;
    let hi = y * y * (1.0 - y) * 4.0;
    [
        (curve(s[0]) - 0.015 * sh + 0.020 * hi).clamp(0.0, 1.0),
        (curve(s[1]) + 0.004 * sh + 0.005 * hi).clamp(0.0, 1.0),
        (curve(s[2]) + 0.018 * sh - 0.015 * hi).clamp(0.0, 1.0),
    ]
}

#[test]
fn cube_lut_1d_and_3d_lossless_roundtrip_and_budgets() {
    let budget = ResourceBudget::default();

    // 1D with extreme finite f32 values, subnormals, -0.0, non-unit domain, Unicode title, comments.
    let entries_1d = vec![
        [-0.0, 0.0, f32::from_bits(1)],
        [f32::MIN_POSITIVE, -1.0e-5, 9.999_999e-5],
        [0.000_123_456_79, 0.333_333_34, -0.123_456_79],
        [1.0, 999_999_940.0, 1.0e9],
        [f32::MIN, f32::MAX, 1.234_567_9e-38],
    ];
    let lut_1d = CubeLut::from_1d(
        5,
        [-0.5, f32::MIN_POSITIVE, -1.0e10],
        [4.25, 1.0, 1.0e10],
        entries_1d.clone(),
        &budget,
    )
    .unwrap()
    .with_title(Some("Warm Film — 1D (テスト)"))
    .unwrap()
    .with_color_space(Some(LutColorSpace::LinearSrgb));

    let opts = CubeWriteOptions {
        color_space: None,
        comments: &["generated by test", "", "  indented note"],
    };
    let text = lut_1d.to_cube_string_with_options(&opts, &budget).unwrap();
    let bytes = lut_1d.to_cube_bytes_with_options(&opts, &budget).unwrap();
    assert_eq!(text.as_bytes(), bytes.as_slice());

    let parsed = parse_cube_lut(&bytes, &budget).unwrap();
    assert_eq!(parsed.kind(), CubeLutKind::OneD);
    assert_eq!(parsed.size(), 5);
    assert_eq!(parsed.title(), Some("Warm Film — 1D (テスト)"));
    assert_eq!(parsed.color_space(), Some(LutColorSpace::LinearSrgb));
    assert_eq!(parsed.domain_min(), lut_1d.domain_min());
    assert_eq!(parsed.domain_max(), lut_1d.domain_max());
    assert_eq!(parsed, lut_1d);
    for (orig, back) in entries_1d.iter().zip(parsed.entries().iter()) {
        for c in 0..3 {
            let expected_bits = if orig[c] == 0.0 {
                0.0f32.to_bits()
            } else {
                orig[c].to_bits()
            };
            assert_eq!(
                back[c].to_bits(),
                expected_bits,
                "bit mismatch for {} -> {}",
                orig[c],
                back[c]
            );
        }
    }

    let comments = parse_cube_comments(&bytes, &budget).unwrap();
    assert_eq!(
        comments,
        vec![
            "libimg:color_space=linear_srgb",
            "generated by test",
            "",
            "  indented note",
        ]
    );

    // Exact ResourceBudget boundary: exact_len succeeds, exact_len - 1 fails with LiveBytes.
    let exact_len = bytes.len() as u64;
    let exact_budget = ResourceBudget {
        max_live_bytes: exact_len,
        ..ResourceBudget::default()
    };
    assert_eq!(
        lut_1d
            .to_cube_string_with_options(&opts, &exact_budget)
            .unwrap()
            .len(),
        bytes.len()
    );
    let short_budget = ResourceBudget {
        max_live_bytes: exact_len - 1,
        ..ResourceBudget::default()
    };
    assert_eq!(
        lut_1d
            .to_cube_string_with_options(&opts, &short_budget)
            .unwrap_err()
            .kind(),
        Some(BudgetKind::LiveBytes)
    );

    // 3D roundtrip with random f32s, empty title, max-length title, and Srgb override.
    let mut rng = 0x1234_5678_9abc_def0;
    let mut entries_3d = Vec::with_capacity(5 * 5 * 5);
    for _ in 0..125 {
        entries_3d.push([lcg_next(&mut rng), lcg_next(&mut rng), lcg_next(&mut rng)]);
    }
    let lut_3d = CubeLut::from_3d(5, [0.0; 3], [1.0; 3], entries_3d, &budget)
        .unwrap()
        .with_title(Some(""))
        .unwrap()
        .with_color_space(Some(LutColorSpace::Srgb));
    let b3 = lut_3d.to_cube_bytes(&budget).unwrap();
    let p3 = CubeLut::parse(&b3, &budget).unwrap();
    assert_eq!(p3.kind(), CubeLutKind::ThreeD);
    assert_eq!(p3.title(), Some(""));
    assert_eq!(p3.color_space(), Some(LutColorSpace::Srgb));
    assert_eq!(p3, lut_3d);
    for (a, b) in lut_3d.entries().iter().zip(p3.entries().iter()) {
        for c in 0..3 {
            assert_eq!(a[c].to_bits(), b[c].to_bits());
        }
    }

    // Override color_space via CubeWriteOptions and clear title.
    let max_title = "a".repeat(MAX_CUBE_TITLE_BYTES);
    let lut_max = lut_3d.clone().with_title(Some(&max_title)).unwrap();
    let s_max = lut_max
        .to_cube_string_with_options(
            &CubeWriteOptions {
                color_space: Some(LutColorSpace::LinearSrgb),
                comments: &[],
            },
            &budget,
        )
        .unwrap();
    let p_max = parse_cube_lut(s_max.as_bytes(), &budget).unwrap();
    assert_eq!(p_max.title(), Some(max_title.as_str()));
    assert_eq!(p_max.color_space(), Some(LutColorSpace::LinearSrgb));

    // Unknown color_space comment is ignored cleanly; post-data comment is ignored.
    let raw_unknown =
        b"# libimg:color_space=other\nLUT_1D_SIZE 2\n0 0 0\n# libimg:color_space=srgb\n1 1 1\n";
    let p_unk = parse_cube_lut(raw_unknown, &budget).unwrap();
    assert_eq!(p_unk.color_space(), None);
    assert_eq!(
        parse_cube_comments(raw_unknown, &budget).unwrap(),
        vec!["libimg:color_space=other"]
    );

    // Validation errors: title, comments, duplicate directive, MAX_CUBE_LINE_BYTES, MAX_CUBE_LUT_BYTES.
    assert!(lut_3d.clone().with_title(Some("bad\"quote")).is_err());
    assert!(lut_3d.clone().with_title(Some("bad\nline")).is_err());
    assert!(lut_3d.clone().with_title(Some("bad\rline")).is_err());
    assert!(
        lut_3d
            .clone()
            .with_title(Some(&"a".repeat(MAX_CUBE_TITLE_BYTES + 1)))
            .is_err()
    );
    assert!(
        lut_3d
            .to_cube_string_with_options(
                &CubeWriteOptions {
                    color_space: None,
                    comments: &["has\nnewline"],
                },
                &budget,
            )
            .is_err()
    );
    assert!(
        lut_3d
            .to_cube_string_with_options(
                &CubeWriteOptions {
                    color_space: None,
                    comments: &["libimg:color_space=linear_srgb"],
                },
                &budget,
            )
            .is_err()
    );
    let ok_comment = "x".repeat(MAX_CUBE_LINE_BYTES - 2);
    let too_long_comment = "x".repeat(MAX_CUBE_LINE_BYTES - 1);
    assert!(
        lut_3d
            .to_cube_string_with_options(
                &CubeWriteOptions {
                    color_space: None,
                    comments: &[&ok_comment],
                },
                &budget,
            )
            .is_ok()
    );
    assert!(
        lut_3d
            .to_cube_string_with_options(
                &CubeWriteOptions {
                    color_space: None,
                    comments: &[&too_long_comment],
                },
                &budget,
            )
            .is_err()
    );

    // Header comment flood exceeding MAX_CUBE_LUT_BYTES is rejected before allocation.
    let n_lines = (MAX_CUBE_LUT_BYTES as usize) / (MAX_CUBE_LINE_BYTES + 1) + 2;
    let flood = vec![ok_comment.as_str(); n_lines];
    let big_budget = ResourceBudget {
        max_live_bytes: 256 * 1024 * 1024,
        max_total_bytes: 256 * 1024 * 1024,
        ..ResourceBudget::default()
    };
    assert!(
        lut_3d
            .to_cube_string_with_options(
                &CubeWriteOptions {
                    color_space: None,
                    comments: &flood,
                },
                &big_budget,
            )
            .is_err()
    );

    // Tight comment-parse budget.
    assert_eq!(
        parse_cube_comments(
            &bytes,
            &ResourceBudget {
                max_live_bytes: 16,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );
}

#[test]
fn ciede2000_matches_all_34_sharma_2005_reference_pairs() {
    // Official 34 test pairs from Sharma, Wu & Dalal (2005), Color Research &
    // Application 30(1):21-30, Table 1 (`ciede2000testdata.txt`).
    const SHARMA_2005: [([f64; 3], [f64; 3], f64); 34] = [
        (
            [50.0000, 2.6772, -79.7751],
            [50.0000, 0.0000, -82.7485],
            2.0425,
        ),
        (
            [50.0000, 3.1571, -77.2803],
            [50.0000, 0.0000, -82.7485],
            2.8615,
        ),
        (
            [50.0000, 2.8361, -74.0200],
            [50.0000, 0.0000, -82.7485],
            3.4412,
        ),
        (
            [50.0000, -1.3802, -84.2814],
            [50.0000, 0.0000, -82.7485],
            1.0000,
        ),
        (
            [50.0000, -1.1848, -84.8006],
            [50.0000, 0.0000, -82.7485],
            1.0000,
        ),
        (
            [50.0000, -0.9009, -85.5211],
            [50.0000, 0.0000, -82.7485],
            1.0000,
        ),
        (
            [50.0000, 0.0000, 0.0000],
            [50.0000, -1.0000, 2.0000],
            2.3669,
        ),
        (
            [50.0000, -1.0000, 2.0000],
            [50.0000, 0.0000, 0.0000],
            2.3669,
        ),
        (
            [50.0000, 2.4900, -0.0010],
            [50.0000, -2.4900, 0.0009],
            7.1792,
        ),
        (
            [50.0000, 2.4900, -0.0010],
            [50.0000, -2.4900, 0.0010],
            7.1792,
        ),
        (
            [50.0000, 2.4900, -0.0010],
            [50.0000, -2.4900, 0.0011],
            7.2195,
        ),
        (
            [50.0000, 2.4900, -0.0010],
            [50.0000, -2.4900, 0.0012],
            7.2195,
        ),
        (
            [50.0000, -0.0010, 2.4900],
            [50.0000, 0.0009, -2.4900],
            4.8045,
        ),
        (
            [50.0000, -0.0010, 2.4900],
            [50.0000, 0.0010, -2.4900],
            4.8045,
        ),
        (
            [50.0000, -0.0010, 2.4900],
            [50.0000, 0.0011, -2.4900],
            4.7461,
        ),
        (
            [50.0000, 2.5000, 0.0000],
            [50.0000, 0.0000, -2.5000],
            4.3065,
        ),
        (
            [50.0000, 2.5000, 0.0000],
            [73.0000, 25.0000, -18.0000],
            27.1492,
        ),
        (
            [50.0000, 2.5000, 0.0000],
            [61.0000, -5.0000, 29.0000],
            22.8977,
        ),
        (
            [50.0000, 2.5000, 0.0000],
            [56.0000, -27.0000, -3.0000],
            31.9030,
        ),
        (
            [50.0000, 2.5000, 0.0000],
            [58.0000, 24.0000, 15.0000],
            19.4535,
        ),
        ([50.0000, 2.5000, 0.0000], [50.0000, 3.1736, 0.5854], 1.0000),
        ([50.0000, 2.5000, 0.0000], [50.0000, 3.2972, 0.0000], 1.0000),
        ([50.0000, 2.5000, 0.0000], [50.0000, 1.8634, 0.5757], 1.0000),
        ([50.0000, 2.5000, 0.0000], [50.0000, 3.2592, 0.3350], 1.0000),
        (
            [60.2574, -34.0099, 36.2677],
            [60.4626, -34.1751, 39.4387],
            1.2644,
        ),
        (
            [63.0109, -31.0961, -5.8663],
            [62.8187, -29.7946, -4.0864],
            1.2630,
        ),
        (
            [61.2901, 3.7196, -5.3901],
            [61.4292, 2.2480, -4.9620],
            1.8731,
        ),
        (
            [35.0831, -44.1164, 3.7933],
            [35.0232, -40.0716, 1.5901],
            1.8645,
        ),
        (
            [22.7233, 20.0904, -46.6940],
            [23.0331, 14.9730, -42.5619],
            2.0373,
        ),
        (
            [36.4612, 47.8580, 18.3852],
            [36.2715, 50.5065, 21.2231],
            1.4146,
        ),
        (
            [90.8027, -2.0831, 1.4410],
            [91.1528, -1.6435, 0.0447],
            1.4441,
        ),
        (
            [90.9257, -0.5406, -0.9208],
            [88.6381, -0.8985, -0.7239],
            1.5381,
        ),
        (
            [6.7747, -0.2908, -2.4247],
            [5.8714, -0.0985, -2.2286],
            0.6377,
        ),
        (
            [2.0776, 0.0795, -1.1350],
            [0.9033, -0.0636, -0.5514],
            0.9082,
        ),
    ];

    let mut max_err = 0.0f64;
    for (i, &(l1, l2, expected)) in SHARMA_2005.iter().enumerate() {
        let got = delta_e_2000_lab(l1, l2);
        let rev = delta_e_2000_lab(l2, l1);
        let err = (got - expected).abs();
        max_err = max_err.max(err);
        assert!(
            err <= 5.0e-5,
            "Sharma pair #{}: got {got:.6}, expected {expected:.4}, err {err:.2e}",
            i + 1
        );
        assert!(
            (got - rev).abs() <= 1.0e-12,
            "asymmetry on pair #{}: {got} vs {rev}",
            i + 1
        );
        assert_eq!(delta_e_2000_lab(l1, l1), 0.0);
    }
    eprintln!("SHARMA_2005_34_MAX_ERR={max_err:.3e}");

    // Non-finite and extreme-finite safety (never NaN/Inf).
    for (a, b) in [
        ([f64::NAN, 0.0, 0.0], [50.0, 10.0, -20.0]),
        ([f64::INFINITY, f64::NEG_INFINITY, f64::NAN], [0.0; 3]),
        ([1.0e300, 1.0e300, -1.0e300], [-1.0e300, 1.0e200, 1.0e300]),
        ([f64::MAX, f64::MAX, f64::MAX], [0.0; 3]),
    ] {
        let d = delta_e_2000_lab(a, b);
        assert!(d.is_finite() && d >= 0.0, "non-finite dE: {d}");
    }

    // White-point consistency for sRGB -> XYZ D65/D50.
    let w65 = linear_srgb_to_xyz_d65([1.0, 1.0, 1.0]);
    let w50 = linear_srgb_to_xyz_d50([1.0, 1.0, 1.0]);
    for c in 0..3 {
        assert!((w65[c] - CIE_D65_XYZ[c]).abs() < 1.0e-12);
        assert!((w50[c] - CIE_D50_XYZ[c]).abs() < 1.0e-12);
    }
    assert!(delta_e_2000_rgb([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], LutColorSpace::Srgb) == 0.0);
}

#[test]
fn evaluate_color_match_reports_metrics_tonal_delta_and_errors() {
    let budget = ResourceBudget::default();
    let tgt = vec![
        [0.05, 0.05, 0.05],
        [0.20, 0.25, 0.15],
        [0.50, 0.40, 0.30],
        [0.80, 0.80, 0.80],
    ];
    let exact = evaluate_color_match(
        &tgt,
        &tgt,
        ColorMatchOptions {
            include_residuals: true,
            ..ColorMatchOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(exact.sample_count, 4);
    assert_eq!(exact.mean_de2000, 0.0);
    assert_eq!(exact.p95_de2000, 0.0);
    assert_eq!(exact.max_de2000, 0.0);
    assert_eq!(exact.psnr_db, None);
    assert_eq!(exact.predicted_clip_fraction, 0.0);
    assert_eq!(exact.tonal_delta.rms_l_delta, 0.0);
    assert_eq!(exact.residuals.as_deref(), Some(&[0.0, 0.0, 0.0, 0.0][..]));

    // With one clipped sample and one skipped NaN pair.
    let pred_rgba = vec![
        [0.06, 0.05, 0.05, 1.0],
        [0.22, 0.25, 0.15, 1.0],
        [1.20, 1.10, 1.05, 1.0],
        [f32::NAN, 0.5, 0.5, 1.0],
    ];
    let tgt_rgba = vec![
        [0.05, 0.05, 0.05, 1.0],
        [0.20, 0.25, 0.15, 1.0],
        [0.80, 0.80, 0.80, 1.0],
        [0.5, 0.5, 0.5, 1.0],
    ];
    let rep = evaluate_color_match_rgba_f32(
        2,
        2,
        &pred_rgba,
        &tgt_rgba,
        ColorMatchOptions::default(),
        &budget,
    )
    .unwrap();
    assert_eq!(rep.sample_count, 3);
    assert_eq!(rep.skipped_non_finite, 1);
    assert!((rep.predicted_clip_fraction - 1.0 / 3.0).abs() < 1.0e-9);
    assert_eq!(rep.target_clip_fraction, 0.0);
    assert!(rep.predicted_highlight_p99 > rep.target_highlight_p99);
    assert!(rep.psnr_db.unwrap().is_finite() && rep.psnr_db.unwrap() > 10.0);
    assert!(rep.tonal_delta.rms_l_delta > 0.0);
    assert!(rep.residuals.is_none());

    // Extreme sRGB input must not overflow predicted_highlight_p99 to Inf.
    let ext = evaluate_color_match(
        &[[1.0e20, 0.0, 0.0]],
        &[[0.5, 0.5, 0.5]],
        ColorMatchOptions {
            color_space: LutColorSpace::Srgb,
            ..ColorMatchOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert!(ext.predicted_highlight_p99.is_finite());

    // Errors: mismatch, empty, all-NaN, tight budget.
    assert!(evaluate_color_match(&tgt[..3], &tgt, ColorMatchOptions::default(), &budget).is_err());
    assert!(evaluate_color_match(&[], &[], ColorMatchOptions::default(), &budget).is_err());
    assert!(
        evaluate_color_match(
            &[[f32::NAN; 3]],
            &[[0.0; 3]],
            ColorMatchOptions::default(),
            &budget
        )
        .is_err()
    );
    assert!(
        evaluate_color_match_rgba_f32(
            2,
            3,
            &pred_rgba,
            &tgt_rgba,
            ColorMatchOptions::default(),
            &budget
        )
        .is_err()
    );
    assert_eq!(
        evaluate_color_match(
            &tgt,
            &tgt,
            ColorMatchOptions::default(),
            &ResourceBudget {
                max_live_bytes: 8,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );
}

#[test]
fn colorchecker_classic_24_and_chart_sampler_grid_and_homography() {
    let budget = ResourceBudget::default();
    assert_eq!(
        COLORCHECKER_CLASSIC_24.len(),
        COLORCHECKER_CLASSIC_ROWS * COLORCHECKER_CLASSIC_COLS
    );
    for (i, p) in COLORCHECKER_CLASSIC_24.iter().enumerate() {
        assert_eq!(p.index as usize, i + 1);
        let back_lab = xyz_to_lab(p.xyz_d50, CIE_D50_XYZ);
        let back_xyz = lab_to_xyz(p.lab_d50, CIE_D50_XYZ);
        for c in 0..3 {
            assert!((back_lab[c] - p.lab_d50[c]).abs() < 1.0e-10, "{}", p.name);
            assert!((back_xyz[c] - p.xyz_d50[c]).abs() < 1.0e-12, "{}", p.name);
        }
    }
    // Neutral ramp (patches 19..=24) strictly decreases in Y and has low chroma.
    for i in 18..24 {
        let p = COLORCHECKER_CLASSIC_24[i];
        let chroma = (p.lab_d50[1] * p.lab_d50[1] + p.lab_d50[2] * p.lab_d50[2]).sqrt();
        assert!(chroma < 3.5, "{} chroma={chroma}", p.name);
        if i > 18 {
            assert!(p.xyz_d50[1] < COLORCHECKER_CLASSIC_24[i - 1].xyz_d50[1]);
        }
    }

    // 4x6 axis-aligned grid with black cell borders, 1 clipped patch, 1 NaN patch, and outliers.
    let cell = 20usize;
    let w = 6 * cell;
    let h = 4 * cell;
    let mut img = vec![[0.0, 0.0, 0.0, 1.0]; w * h];
    let patch_rgb = |r: usize, c: usize| -> [f32; 3] {
        [
            0.1 + 0.12 * (c as f32),
            0.15 + 0.18 * (r as f32),
            0.2 + 0.05 * ((r + c) as f32),
        ]
    };
    for r in 0..4 {
        for c in 0..6 {
            let rgb = patch_rgb(r, c);
            for dy in 2..(cell - 2) {
                for dx in 2..(cell - 2) {
                    img[(r * cell + dy) * w + c * cell + dx] = [rgb[0], rgb[1], rgb[2], 1.0];
                }
            }
        }
    }
    // Inject 2 outlier pixels inside patch (0, 0) (trimmed mean must discard them).
    img[10 * w + 10] = [0.95, 0.95, 0.95, 1.0];
    img[10 * w + 11] = [0.01, 0.01, 0.01, 1.0];
    // Clip patch (3, 0).
    for dy in 5..15 {
        for dx in 5..15 {
            img[(3 * cell + dy) * w + dx] = [1.0, 0.9, 0.9, 1.0];
        }
    }
    // Fill patch (3, 5) with NaN.
    for dy in 5..15 {
        for dx in 5..15 {
            img[(3 * cell + dy) * w + 5 * cell + dx] = [f32::NAN; 4];
        }
    }

    let opts =
        ChartSampleOptions::colorchecker_classic(ChartGeometry::full_image(w as u32, h as u32));
    let patches = sample_chart_patches(w as u32, h as u32, &img, &opts, &budget).unwrap();
    assert_eq!(patches.len(), 24);
    assert_eq!(patches[18].rejection, Some(PatchRejection::Clipped));
    assert!(!patches[18].is_valid());
    assert_eq!(patches[23].rejection, Some(PatchRejection::NonFinite));
    for p in &patches {
        if (p.row, p.col) == (3, 0) || (p.row, p.col) == (3, 5) {
            continue;
        }
        assert!(
            p.is_valid(),
            "patch ({},{}) rejected: {:?}",
            p.row,
            p.col,
            p.rejection
        );
        let exp = patch_rgb(p.row, p.col);
        for (k, &ev) in exp.iter().enumerate() {
            assert!(
                (p.rgb[k] - ev).abs() < 1.0e-5,
                "patch ({},{}) ch {k}: {} vs {}",
                p.row,
                p.col,
                p.rgb[k],
                ev
            );
        }
    }

    // Perspective-warped 4-corner quad (trapezoid + tilt) with exact median (trim = 0.5).
    let corners = [
        [30.0f32, 20.0],
        [210.0, 35.0],
        [230.0, 170.0],
        [15.0, 155.0],
    ];
    let (x0, y0) = (30.0f64, 20.0f64);
    let (x1, y1) = (210.0f64, 35.0f64);
    let (x2, y2) = (230.0f64, 170.0f64);
    let (x3, y3) = (15.0f64, 155.0f64);
    let (dx1, dx2, dx3) = (x1 - x2, x3 - x2, x0 - x1 + x2 - x3);
    let (dy1, dy2, dy3) = (y1 - y2, y3 - y2, y0 - y1 + y2 - y3);
    let det = dx1 * dy2 - dx2 * dy1;
    let g = (dx3 * dy2 - dx2 * dy3) / det;
    let hh = (dx1 * dy3 - dx3 * dy1) / det;
    let h_inv = inv3([
        [x1 - x0 + g * x1, x3 - x0 + hh * x3, x0],
        [y1 - y0 + g * y1, y3 - y0 + hh * y3, y0],
        [g, hh, 1.0],
    ]);
    let (pw, ph) = (256usize, 200usize);
    let mut warped = vec![[0.0, 0.0, 0.0, 1.0]; pw * ph];
    for py in 0..ph {
        for px in 0..pw {
            let q = mv3(h_inv, [px as f64 + 0.5, py as f64 + 0.5, 1.0]);
            if q[2] > 0.0 {
                let (u, v) = (q[0] / q[2], q[1] / q[2]);
                if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
                    let c = (u * 6.0) as usize;
                    let r = (v * 4.0) as usize;
                    let rgb = patch_rgb(r, c);
                    warped[py * pw + px] = [rgb[0], rgb[1], rgb[2], 1.0];
                }
            }
        }
    }
    let mut w_opts = ChartSampleOptions::colorchecker_classic(ChartGeometry::Corners { corners });
    w_opts.trim_fraction = 0.5;
    let wp = sample_chart_patches(pw as u32, ph as u32, &warped, &w_opts, &budget).unwrap();
    for p in &wp {
        assert!(
            p.is_valid(),
            "warped ({},{}) {:?}",
            p.row,
            p.col,
            p.rejection
        );
        assert_eq!(p.rgb, patch_rgb(p.row, p.col));
    }

    // 10x14 Digital SG (140-patch) grid support.
    let sg_img = vec![[0.4, 0.5, 0.6, 1.0]; 140 * 100];
    let sg_opts = ChartSampleOptions {
        rows: 10,
        cols: 14,
        ..ChartSampleOptions::colorchecker_classic(ChartGeometry::full_image(140, 100))
    };
    let sg = sample_chart_patches(140, 100, &sg_img, &sg_opts, &budget).unwrap();
    assert_eq!(sg.len(), 140);
    assert!(sg.iter().all(|p| p.is_valid()));

    // Degenerate / concave / self-intersecting / collinear / OOB quads must error.
    for bad in [
        [[0.0, 0.0], [100.0, 0.0], [10.0, 10.0], [0.0, 100.0]], // concave
        [[0.0, 0.0], [100.0, 100.0], [100.0, 0.0], [0.0, 100.0]], // bowtie
        [[0.0, 0.0], [50.0, 0.0], [100.0, 0.0], [0.0, 100.0]],  // collinear
        [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]],       // tiny area < 1
        [[300.0, 0.0], [400.0, 0.0], [400.0, 100.0], [300.0, 100.0]], // completely OOB
    ] {
        let bo = ChartSampleOptions::colorchecker_classic(ChartGeometry::Corners { corners: bad });
        assert!(sample_chart_patches(pw as u32, ph as u32, &warped, &bo, &budget).is_err());
    }
    assert_eq!(
        sample_chart_patches(
            w as u32,
            h as u32,
            &img,
            &opts,
            &ResourceBudget {
                max_live_bytes: 1024,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );
}

#[test]
fn fit_sensor_matrix_recovers_exact_and_handles_noise_and_errors() {
    // Realistic white-point-preserving synthetic ForwardMatrix (rows sum to CIE_D50_XYZ).
    let fm_true = [
        [0.5200, 0.3100, CIE_D50_XYZ[0] - 0.8300],
        [0.2400, 0.6900, CIE_D50_XYZ[1] - 0.9300],
        [0.0300, 0.1100, CIE_D50_XYZ[2] - 0.1400],
    ];
    let fm_inv = inv3(fm_true);
    let neutral_true = [0.48, 1.0, 0.62];
    let exposure = 0.65;

    let mut pairs = Vec::new();
    for p in &COLORCHECKER_CLASSIC_24 {
        let wb = mv3(fm_inv, p.xyz_d50);
        if wb.iter().any(|&v| v < 0.0) {
            continue;
        }
        let cam = [
            (wb[0] * neutral_true[0] * exposure) as f32,
            (wb[1] * neutral_true[1] * exposure) as f32,
            (wb[2] * neutral_true[2] * exposure) as f32,
        ];
        pairs.push(SensorPatchPair::new(cam, p.xyz_d50));
    }
    assert!(pairs.len() >= 20);

    // Auto-neutral + auto-exposure, tiny ridge.
    let fit = fit_sensor_matrix(
        &pairs,
        None,
        &SensorFitOptions {
            ridge: 1.0e-8,
            ..SensorFitOptions::default()
        },
    )
    .unwrap();
    assert!(fit.mean_de2000 < 0.01, "mean_de={}", fit.mean_de2000);
    for c in 0..3 {
        assert!((f64::from(fit.camera_neutral[c]) - neutral_true[c]).abs() < 1.0e-4);
        let row_sum = f64::from(fit.forward_matrix[c][0])
            + f64::from(fit.forward_matrix[c][1])
            + f64::from(fit.forward_matrix[c][2]);
        assert!((row_sum - CIE_D50_XYZ[c]).abs() < 1.0e-6);
    }

    // Noisy patches stay stable and white-point-preserving with ridge regularization.
    let mut rng = 42u64;
    let noisy: Vec<SensorPatchPair> = pairs
        .iter()
        .map(|p| {
            let mut c = p.camera_rgb;
            for v in &mut c {
                *v = (*v * (1.0 + (lcg_next(&mut rng) - 0.5) * 0.04)).max(0.0);
            }
            SensorPatchPair::new(c, p.ref_xyz_d50)
        })
        .collect();
    let nfit = fit_sensor_matrix(
        &noisy,
        Some([0.48, 1.0, 0.62]),
        &SensorFitOptions {
            ridge: 1.0e-2,
            ..SensorFitOptions::default()
        },
    )
    .unwrap();
    assert!(nfit.mean_de2000 < 3.0, "noisy mean_de={}", nfit.mean_de2000);

    // Error cases: < 3 patches, singular with ridge = 0, bad neutral.
    assert!(fit_sensor_matrix(&pairs[..2], None, &SensorFitOptions::default()).is_err());
    let dup = vec![pairs[0]; 5];
    assert!(
        fit_sensor_matrix(
            &dup,
            Some([1.0, 1.0, 1.0]),
            &SensorFitOptions {
                ridge: 0.0,
                ..SensorFitOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        fit_sensor_matrix(&pairs, Some([0.0, 1.0, 1.0]), &SensorFitOptions::default()).is_err()
    );
}

#[test]
fn fit_look_sparse_noisy_multi_ev_and_bounds() {
    let budget = ResourceBudget::default();

    // 1. Sparse partial-gamut (only warm red/orange samples) + noise:
    // unseen blue/cyan corner must stay close to identity with zero blowup.
    let mut rng = 0xfeed_face;
    let mut src_sparse = Vec::new();
    let mut tgt_sparse = Vec::new();
    for _ in 0..64 {
        let r = 0.4 + 0.4 * lcg_next(&mut rng);
        let g = 0.05 + 0.25 * lcg_next(&mut rng);
        let b = 0.01 + 0.04 * lcg_next(&mut rng);
        let s = [r, g, b];
        let mut t = [
            (r * 1.12).min(0.95),
            (g * 0.88).max(0.0),
            (b * 0.80).max(0.0),
        ];
        for v in &mut t {
            *v = (*v + (lcg_next(&mut rng) - 0.5) * 0.06).clamp(0.0, 1.0);
        }
        src_sparse.push(s);
        tgt_sparse.push(t);
    }
    let sparse_fit = fit_look_from_patches(
        &src_sparse,
        &tgt_sparse,
        LutColorSpace::LinearSrgb,
        &LookFitOptions::single_pair(),
        &budget,
    )
    .unwrap();
    assert_lut_bounded_and_monotonic(&sparse_fit.residual_lut);
    assert!(sparse_fit.color_grade.covered_cell_fraction > 0.0);
    assert!(sparse_fit.color_grade.covered_cell_fraction < 0.2);
    // Unseen cyan-blue in residual LUT must stay near exact identity.
    let unseen = [0.05f32, 0.65, 0.92];
    let mapped = sparse_fit
        .residual_lut
        .eval_rgb(unseen, ClutInterpolation::Tetrahedral);
    for c in 0..3 {
        assert!(
            (mapped[c] - unseen[c]).abs() < 0.01,
            "unseen hue drifted ch {c}: {} vs {}",
            mapped[c],
            unseen[c]
        );
    }
    // ToneCurve1D monotonic + 1D .cube export.
    let tc_lut = sparse_fit
        .color_grade
        .tone_curve
        .to_cube_lut_1d(33, &budget)
        .unwrap();
    assert_eq!(tc_lut.kind(), CubeLutKind::OneD);
    assert_eq!(tc_lut.color_space(), Some(LutColorSpace::Srgb));
    for w in tc_lut.entries().windows(2) {
        assert!(w[1][0] >= w[0][0]);
    }

    // 2. Multi-EV sweep (-2, 0, +2 EV) on a 9x9x9 color cube (27x27 image pairs).
    let mut base_lin = Vec::with_capacity(9 * 9 * 9);
    for ib in 0..9 {
        for ig in 0..9 {
            for ir in 0..9 {
                base_lin.push([
                    srgb_to_linear_channel(ir as f32 / 8.0),
                    srgb_to_linear_channel(ig as f32 / 8.0),
                    srgb_to_linear_channel(ib as f32 / 8.0),
                ]);
            }
        }
    }
    let mut src_frames = Vec::new();
    let mut tgt_frames = Vec::new();
    for ev in [-2.0f32, 0.0, 2.0] {
        let gain = ev.exp2();
        let mut sf = Vec::with_capacity(base_lin.len());
        let mut tf = Vec::with_capacity(base_lin.len());
        for &rgb in &base_lin {
            let s = [rgb[0] * gain, rgb[1] * gain, rgb[2] * gain];
            let t = synthetic_film_sim_srgb(s);
            sf.push([s[0], s[1], s[2], 1.0]);
            tf.push([t[0], t[1], t[2], 1.0]);
        }
        src_frames.push(sf);
        tgt_frames.push(tf);
    }
    let pairs: Vec<AlignedImagePair<'_>> = src_frames
        .iter()
        .zip(tgt_frames.iter())
        .map(|(s, t)| AlignedImagePair {
            width: 27,
            height: 27,
            source_linear: s,
            target: t,
            target_color_space: LutColorSpace::Srgb,
        })
        .collect();

    let fit = fit_look_from_pairs(&pairs, &LookFitOptions::multi_pair(), &budget).unwrap();
    assert_lut_bounded_and_monotonic(&fit.residual_lut);

    // Evaluate on 256 held-out random colors across [0, 1] sRGB (and -1..+1 EV).
    let mut hold_pred = Vec::with_capacity(256);
    let mut hold_tgt = Vec::with_capacity(256);
    for i in 0..256 {
        let ev = match i % 3 {
            0 => -1.0f32,
            1 => 0.0,
            _ => 1.0,
        };
        let g = ev.exp2();
        let s = [
            srgb_to_linear_channel(lcg_next(&mut rng)) * g,
            srgb_to_linear_channel(lcg_next(&mut rng)) * g,
            srgb_to_linear_channel(lcg_next(&mut rng)) * g,
        ];
        let ts = synthetic_film_sim_srgb(s);
        hold_pred.push([s[0], s[1], s[2], 0.75]);
        hold_tgt.push([
            srgb_to_linear_channel(ts[0]),
            srgb_to_linear_channel(ts[1]),
            srgb_to_linear_channel(ts[2]),
            1.0,
        ]);
    }
    let _ = apply_look_stages_rgba_f32(
        16,
        16,
        &mut hold_pred,
        &LookStageApply {
            raw_edit: &fit.raw_edit,
            color_grade: &fit.color_grade,
            residual_lut: Some(&fit.residual_lut),
            default_mode: AdaptiveApplyMode::Static,
            options: StyleApplyOptions::with_mode(AdaptiveApplyMode::Static),
        },
        &budget,
    )
    .unwrap();
    assert!(
        hold_pred.iter().all(|p| p[3] == 0.75),
        "alpha must be preserved"
    );
    let rep = evaluate_color_match_rgba_f32(
        16,
        16,
        &hold_pred,
        &hold_tgt,
        ColorMatchOptions::default(),
        &budget,
    )
    .unwrap();
    eprintln!(
        "MULTI_EV_HOLDOUT mean_de={:.4} p95={:.4} max={:.4} psnr={:?}",
        rep.mean_de2000, rep.p95_de2000, rep.max_de2000, rep.psnr_db
    );
    assert!(
        rep.mean_de2000 < 1.0,
        "multi-EV mean_de={}",
        rep.mean_de2000
    );

    // Baked standalone 3D LUT matches static apply on [0, 1] inputs.
    let baked = fit.bake_combined_lut(33, &budget).unwrap();
    assert_eq!(baked.color_space(), Some(LutColorSpace::Srgb));
    let mut one = [[0.25f32, 0.4, 0.15, 1.0]];
    let _ = apply_look_stages_rgba_f32(
        1,
        1,
        &mut one,
        &LookStageApply {
            raw_edit: &fit.raw_edit,
            color_grade: &fit.color_grade,
            residual_lut: Some(&fit.residual_lut),
            default_mode: AdaptiveApplyMode::Static,
            options: StyleApplyOptions::default(),
        },
        &budget,
    )
    .unwrap();
    let enc_in = [
        linear_to_srgb_channel(0.25),
        linear_to_srgb_channel(0.4),
        linear_to_srgb_channel(0.15),
    ];
    let b_out = baked.eval_rgb(enc_in, ClutInterpolation::Tetrahedral);
    for c in 0..3 {
        assert!((srgb_to_linear_channel(b_out[c]) - one[0][c]).abs() < 0.005);
    }

    // 3. LUT size bounds (16 err, 17 ok, 65 ok, 66 err) and LinearSrgb mode.
    for bad_n in [16, 66] {
        let o = LookFitOptions {
            lut_size: bad_n,
            ..LookFitOptions::default()
        };
        assert!(
            fit_look_from_patches(
                &src_sparse,
                &tgt_sparse,
                LutColorSpace::LinearSrgb,
                &o,
                &budget
            )
            .is_err()
        );
    }
    let fit17 = fit_look_from_patches(
        &src_sparse,
        &tgt_sparse,
        LutColorSpace::LinearSrgb,
        &LookFitOptions {
            lut_size: 17,
            color_space: LutColorSpace::LinearSrgb,
            fit_parametric: false,
            ..LookFitOptions::single_pair()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(fit17.residual_lut.size(), 17);
    assert_eq!(
        fit17.residual_lut.color_space(),
        Some(LutColorSpace::LinearSrgb)
    );

    let fit65 = fit_look_from_patches(
        &src_sparse,
        &tgt_sparse,
        LutColorSpace::LinearSrgb,
        &LookFitOptions {
            lut_size: 65,
            ..LookFitOptions::single_pair()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(fit65.residual_lut.size(), 65);
    assert_lut_bounded_and_monotonic(&fit65.residual_lut);

    // 4. Error paths: empty, mismatched dims, < min_samples, tight budget, missing LUT.
    assert!(fit_look_from_pairs(&[], &LookFitOptions::default(), &budget).is_err());
    assert!(
        fit_look_from_pairs(
            &[AlignedImagePair {
                width: 27,
                height: 27,
                source_linear: &src_frames[0],
                target: &tgt_frames[0][..10],
                target_color_space: LutColorSpace::Srgb,
            }],
            &LookFitOptions::default(),
            &budget,
        )
        .is_err()
    );
    assert!(
        fit_look_from_patches(
            &src_sparse[..4],
            &tgt_sparse[..4],
            LutColorSpace::LinearSrgb,
            &LookFitOptions::default(),
            &budget,
        )
        .is_err()
    );
    assert_eq!(
        fit_look_from_patches(
            &src_sparse,
            &tgt_sparse,
            LutColorSpace::LinearSrgb,
            &LookFitOptions::default(),
            &ResourceBudget {
                max_live_bytes: 32 * 1024,
                ..ResourceBudget::default()
            },
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );
    let mut untouched = [[0.3f32, 0.4, 0.5, 1.0]];
    assert!(
        apply_look_stages_rgba_f32(
            1,
            1,
            &mut untouched,
            &LookStageApply {
                raw_edit: &fit.raw_edit,
                color_grade: &fit.color_grade,
                residual_lut: None,
                default_mode: AdaptiveApplyMode::Static,
                options: StyleApplyOptions::default(),
            },
            &budget,
        )
        .is_err()
    );
    assert_eq!(untouched, [[0.3, 0.4, 0.5, 1.0]]);
}
