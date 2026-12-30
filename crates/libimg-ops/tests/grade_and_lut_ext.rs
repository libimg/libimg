#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use core::f64::consts::{PI, TAU};

use libimg_core::{ImgError, ResourceBudget};
use libimg_ops::{
    ChannelCurves, ClutInterpolation, ColorGradeParams, CubeLut, CubeLutKind, Curve1D,
    DEFAULT_BAKE_LUT_SIZE, DEFAULT_GRADE_PARALLEL_THRESHOLD_PX, DEFAULT_GRADE_WORKERS,
    HUE_BAND_COUNT, HueBandAdjust, HueBandDelta, IDENTITY_MATRIX_3X3, LiftGammaGain, Lut1D,
    Lut3dlOptions, LutApplyOptions, LutBakeOptions, LutChainStage, LutColorSpace, LutShaper1D,
    MAX_BAKE_LUT_SIZE, MAX_CSP_METADATA_BYTES, MAX_CSP_PRELUT_LINE_BYTES, MAX_CUBE_1D_SIZE,
    MAX_CUBE_LINE_BYTES, MAX_GRADE_WORKERS, MAX_HUE_CHROMA_GATE, MAX_HUE_LUMA_SHIFT,
    MAX_HUE_SAT_SCALE, MAX_HUE_SHIFT_DEG, MAX_LUT_CHAIN_STAGES, MAX_ZONE_GAIN, MAX_ZONE_GAMMA,
    MAX_ZONE_OFFSET, MIN_BAKE_LUT_SIZE, MIN_ZONE_FEATHER, MIN_ZONE_GAMMA, PointwiseGradeChain,
    ShapedLut, ToneCurve1D, ZoneGrade, apply_pointwise_grade_rgba_f32,
    apply_pointwise_grade_rgba_f32_parallel, bake_lut_chain, bake_lut_chain_with_options,
    default_grade_workers, for_each_rgba_chunk_parallel, linear_srgb_to_oklab,
    oklab_to_linear_srgb, parse_3dl_lut, parse_3dl_lut_with_options, parse_3dl_shaped_lut,
    parse_3dl_shaped_lut_with_options, parse_csp_lut, validate_lut_chain,
};

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn next_f32(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

fn assert_rgba_bits_eq(a: &[[f32; 4]], b: &[[f32; 4]], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                pa[c].to_bits(),
                pb[c].to_bits(),
                "{ctx}: px[{i}][{c}] got {:?} ({:#010x}) vs {:?} ({:#010x})",
                pa[c],
                pa[c].to_bits(),
                pb[c],
                pb[c].to_bits()
            );
        }
    }
}

fn build_asymmetric_3dl(header: &str, shaper: &[u32], out_max: u32, eol: &str) -> String {
    let n = shaper.len();
    let mut s = String::from(header);
    for (i, v) in shaper.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&v.to_string());
    }
    s.push_str(eol);
    // `.3dl` is blue-fastest, green-middle, red-slowest.
    for r in 0..n {
        for g in 0..n {
            for b in 0..n {
                let rv = (r as u32) * out_max / ((n - 1) as u32);
                let gv = (g as u32) * out_max / ((n - 1) as u32);
                let bv = (b as u32) * out_max / ((n - 1) as u32);
                s.push_str(&format!("{rv} {gv} {bv}{eol}"));
            }
        }
    }
    s
}

#[test]
fn parse_3dl_transposes_blue_fastest_and_handles_headers_and_bit_depths() {
    let budget = ResourceBudget::default();

    // 2x2x2 with BOM, comment, color_space tag, 3DMESH + Mesh 0 12, CRLF.
    let src = build_asymmetric_3dl(
        "\u{feff}# comment\r\n# libimg:color_space=srgb\r\n3DMESH\r\nMesh 0 12\r\n\r\n",
        &[0, 1023],
        4095,
        "\r\n",
    );
    let lut = CubeLut::parse_3dl(src.as_bytes(), &budget).unwrap();
    assert_eq!(lut.kind(), CubeLutKind::ThreeD);
    assert_eq!(lut.size(), 2);
    assert_eq!(lut.color_space(), Some(LutColorSpace::Srgb));
    assert!(lut.is_unit_domain());
    lut.validate().unwrap();
    // Verify red-fastest internal layout: idx = r + 2*(g + 2*b).
    assert_eq!(
        lut.eval_rgb([1.0, 0.0, 0.0], ClutInterpolation::Tetrahedral),
        [1.0, 0.0, 0.0]
    );
    assert_eq!(
        lut.eval_rgb([0.0, 1.0, 0.0], ClutInterpolation::Tetrahedral),
        [0.0, 1.0, 0.0]
    );
    assert_eq!(
        lut.eval_rgb([0.0, 0.0, 1.0], ClutInterpolation::Tetrahedral),
        [0.0, 0.0, 1.0]
    );
    assert_eq!(lut.entries()[1], [1.0, 0.0, 0.0]);
    assert_eq!(lut.entries()[2], [0.0, 1.0, 0.0]);
    assert_eq!(lut.entries()[4], [0.0, 0.0, 1.0]);

    // Standard 17^3 Lustre quantized shaper `0 64 128 ... 960 1023` (within 1 LSB of linear).
    let shaper17: Vec<u32> = (0..17u32).map(|i| (i * 64).min(1023)).collect();
    let src17 = build_asymmetric_3dl("3DMESH\nMesh 4 12\n", &shaper17, 4095, "\n");
    let lut17 = parse_3dl_lut(src17.as_bytes(), &budget).unwrap();
    assert_eq!(lut17.size(), 17);
    assert!(lut17.is_unit_domain());
    let mid = lut17.eval_rgb([0.25, 0.5, 0.75], ClutInterpolation::Tetrahedral);
    assert!((mid[0] - 0.25).abs() < 1e-3);
    assert!((mid[1] - 0.5).abs() < 1e-3);
    assert!((mid[2] - 0.75).abs() < 1e-3);

    // Bit-depth inference: 8, 10, 12, 16, and all-zero (CR line endings).
    for max_v in [255u32, 1023, 4095, 65_535] {
        let s = build_asymmetric_3dl("", &[0, 512, 1023], max_v, "\r");
        let l = parse_3dl_lut(s.as_bytes(), &budget).unwrap();
        assert_eq!(
            l.eval_rgb([1.0, 1.0, 1.0], ClutInterpolation::Tetrahedral),
            [1.0, 1.0, 1.0]
        );
    }
    let zeros = build_asymmetric_3dl("", &[0, 1023], 0, "\n");
    let lz = parse_3dl_lut(zeros.as_bytes(), &budget).unwrap();
    assert_eq!(
        lz.eval_rgb([1.0, 1.0, 1.0], ClutInterpolation::Tetrahedral),
        [0.0; 3]
    );

    // Explicit override for a dark 12-bit LUT (max 900) + sub-range input shaper.
    let dark = build_asymmetric_3dl("", &[64, 940], 900, "\n");
    let ld = CubeLut::parse_3dl_with_options(
        dark.as_bytes(),
        Lut3dlOptions {
            input_bit_depth: Some(10),
            output_bit_depth: Some(12),
        },
        &budget,
    )
    .unwrap();
    assert!(!ld.is_unit_domain());
    assert_eq!(ld.domain_min(), [(64.0f64 / 1023.0) as f32; 3]);
    assert_eq!(ld.domain_max(), [(940.0f64 / 1023.0) as f32; 3]);
    assert_eq!(
        ld.eval_rgb([1.0, 1.0, 1.0], ClutInterpolation::Tetrahedral),
        [(900.0f64 / 4095.0) as f32; 3]
    );

    // Uniform `.3dl` via `parse_3dl_shaped_lut` converts losslessly via `try_into_cube_lut`.
    let shaped_u = parse_3dl_shaped_lut(src.as_bytes(), &budget).unwrap();
    assert!(shaped_u.has_identity_prelut());
    assert_eq!(shaped_u.try_into_cube_lut().unwrap(), lut);
}

#[test]
fn parse_3dl_non_uniform_shaper_and_malformed_rejections() {
    let budget = ResourceBudget::default();

    // Non-uniform shaper: parse_3dl_lut fails closed; parse_3dl_shaped_lut preserves it.
    let nu = build_asymmetric_3dl("", &[0, 16, 64, 256, 1023], 4095, "\n");
    assert!(matches!(
        parse_3dl_lut(nu.as_bytes(), &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let shaped = ShapedLut::parse_3dl(nu.as_bytes(), &budget).unwrap();
    shaped.validate().unwrap();
    assert!(!shaped.has_identity_prelut());
    assert_eq!(shaped.prelut()[0].len(), 5);
    let k = (64.0f64 / 1023.0) as f32;
    let out = shaped.eval_rgb([k, k, k], ClutInterpolation::Tetrahedral);
    assert!((out[0] - (2047.0 / 4095.0)).abs() < 1e-6);
    assert!(matches!(
        shaped.clone().try_into_cube_lut(),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let baked = shaped.to_cube_lut(17, &budget).unwrap();
    assert_eq!(baked.size(), 17);
    assert_eq!(
        baked.eval_rgb([0.5, 0.5, 0.5], ClutInterpolation::Tetrahedral),
        shaped.eval_rgb([0.5, 0.5, 0.5], ClutInterpolation::Tetrahedral)
    );

    let shaper129: String = (0..129)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    let bad_cases: Vec<String> = vec![
        String::new(),
        "# only comment\n".into(),
        "0\n0 0 0\n".into(),
        format!("{shaper129}\n"),
        "0 100 100\n0 0 0\n".into(),
        "0 200 100\n0 0 0\n".into(),
        "0 65536\n0 0 0\n".into(),
        "0 -1\n0 0 0\n".into(),
        "0 1.5\n0 0 0\n".into(),
        "0 NaN\n0 0 0\n".into(),
        "3DMESH\n0 1023\n0 0 0\n".into(),
        "3DMESH\n3DMESH\nMesh 0 12\n0 1023\n".into(),
        "Mesh 0 12\n3DMESH\n0 1023\n".into(),
        "Mesh 0 12\nMesh 0 12\n0 1023\n".into(),
        "Mesh 0\n0 1023\n".into(),
        "Mesh 7 12\n0 1023\n".into(),
        "Mesh 0 7\n0 1023\n".into(),
        "Mesh 0 17\n0 1023\n".into(),
        "Mesh 1 12\n0 1023\n".into(),
        "LUT8\n0 1023\n".into(),
        "0 1023\nMesh 0 12\n".into(),
        // Sample > declared 10-bit max.
        build_asymmetric_3dl("Mesh 0 10\n", &[0, 1023], 1024, "\n"),
        // Sample > 65535.
        build_asymmetric_3dl("", &[0, 1023], 65_536, "\n"),
        // Truncated rows & trailing row.
        "0 1023\n0 0 0\n1 1 1\n".into(),
        format!("{}0 0 0\n", build_asymmetric_3dl("", &[0, 1023], 255, "\n")),
        // Non-integer / Inf row.
        "0 1023\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 Inf\n".into(),
        // Wrong column count.
        "0 1023\n0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n".into(),
        // Truncated Mesh 6 12 bomb (65^3 declared, 1 row present).
        format!(
            "3DMESH\nMesh 6 12\n{}\n0 0 0\n",
            (0..65)
                .map(|i| (i * 16).min(1023).to_string())
                .collect::<Vec<_>>()
                .join(" ")
        ),
        // Oversized line.
        format!("#{}\n", "a".repeat(MAX_CUBE_LINE_BYTES)),
    ];
    for (i, case) in bad_cases.iter().enumerate() {
        assert!(
            parse_3dl_lut(case.as_bytes(), &budget).is_err(),
            "expected .3dl bad case {i} to fail"
        );
    }
    assert!(parse_3dl_lut(&[0xff, 0xfe, b'\n'], &budget).is_err());

    // Conflicting Mesh out_depth vs Lut3dlOptions & invalid bit depths.
    let m12 = build_asymmetric_3dl("Mesh 0 12\n", &[0, 1023], 4095, "\n");
    assert!(
        parse_3dl_lut_with_options(
            m12.as_bytes(),
            Lut3dlOptions {
                input_bit_depth: None,
                output_bit_depth: Some(10),
            },
            &budget
        )
        .is_err()
    );
    assert!(
        parse_3dl_lut_with_options(
            m12.as_bytes(),
            Lut3dlOptions {
                input_bit_depth: Some(8),
                output_bit_depth: None,
            },
            &budget
        )
        .is_err()
    );
    assert!(
        parse_3dl_shaped_lut_with_options(
            m12.as_bytes(),
            Lut3dlOptions {
                input_bit_depth: Some(4),
                output_bit_depth: None,
            },
            &budget
        )
        .is_err()
    );

    // ResourceBudget caps.
    let tight_read = ResourceBudget {
        max_bytes_read: 8,
        ..Default::default()
    };
    assert!(parse_3dl_lut(m12.as_bytes(), &tight_read).is_err());

    let tight_alloc = ResourceBudget {
        max_live_bytes: 64, // 2^3 * 12 = 96 B
        ..Default::default()
    };
    assert!(parse_3dl_lut(m12.as_bytes(), &tight_alloc).is_err());
}

#[test]
fn parse_csp_1d_3d_preluts_metadata_and_rejections() {
    let budget = ResourceBudget::default();

    // 1D `.csp` with BOM, metadata (including blank line), and non-uniform pre-LUT.
    let csp_1d = "\u{feff}CSPLUTV100\r\n1D\r\n\r\nBEGIN METADATA\r\nauthor=test\r\n\r\nnote=ok\r\nEND METADATA\r\n\
3\r\n0.0 0.25 1.0\r\n0.0 0.5 1.0\r\n\
2\r\n0.0 1.0\r\n1.0 0.0\r\n\
2\r\n0.0 1.0\r\n0.0 1.0\r\n\
2\r\n0.0 0.0 0.2\r\n1.0 1.0 0.8\r\n";
    let l1 = ShapedLut::parse_csp(csp_1d.as_bytes(), &budget).unwrap();
    assert_eq!(l1.table().kind(), CubeLutKind::OneD);
    assert_eq!(l1.metadata(), &["author=test", "", "note=ok"]);
    let v = l1.eval_rgb([0.25, 0.25, 0.5], ClutInterpolation::Tetrahedral);
    assert!((v[0] - 0.5).abs() < 1e-6);
    assert!((v[1] - 0.75).abs() < 1e-6); // inverted pre-LUT
    assert!((v[2] - 0.5).abs() < 1e-6);
    // Non-finite maps to first output knot.
    let vn = l1.eval_rgb(
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        ClutInterpolation::Tetrahedral,
    );
    assert_eq!(vn, [0.0, 1.0, 0.2]);
    let b1 = l1.to_cube_lut(5, &budget).unwrap();
    assert_eq!(b1.kind(), CubeLutKind::OneD);
    assert!((b1.eval_rgb([0.25, 0.25, 0.5], ClutInterpolation::Tetrahedral)[0] - 0.5).abs() < 1e-6);

    // 3D `.csp` with affine pre-LUT `[-0.5, 1.5] -> [0, 1]`, red-fastest order.
    let csp_3d = "CSPLUTV100\n3D\n\
2\n-0.5 1.5\n0.0 1.0\n\
2\n0.0 2.0\n0.0 1.0\n\
2\n0.0 1.0\n0.0 1.0\n\
2 2 2\n\
0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    let l3 = parse_csp_lut(csp_3d.as_bytes(), &budget).unwrap();
    assert_eq!(l3.table().kind(), CubeLutKind::ThreeD);
    assert_eq!(
        l3.eval_rgb([0.5, 1.0, 0.25], ClutInterpolation::Tetrahedral),
        [0.5, 0.5, 0.25]
    );
    let c3 = l3.try_into_cube_lut().unwrap();
    assert_eq!(c3.domain_min(), [-0.5, 0.0, 0.0]);
    assert_eq!(c3.domain_max(), [1.5, 2.0, 1.0]);
    assert_eq!(
        c3.eval_rgb([0.5, 1.0, 0.25], ClutInterpolation::Tetrahedral),
        [0.5, 0.5, 0.25]
    );

    // 1024-knot pre-LUT line (> MAX_CUBE_LINE_BYTES = 4096 B).
    let knots1024: String = (0..1024)
        .map(|i| format!("{:.6}", (i as f64) / 1023.0))
        .collect::<Vec<_>>()
        .join(" ");
    assert!(knots1024.len() > MAX_CUBE_LINE_BYTES);
    let csp_long = format!(
        "CSPLUTV100\n1D\n1024\n{knots1024}\n{knots1024}\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 0 0\n1 1 1\n"
    );
    let ll = parse_csp_lut(csp_long.as_bytes(), &budget).unwrap();
    assert_eq!(ll.prelut()[0].len(), 1024);

    // Non-cubic 3D fails closed with UnsupportedFeature.
    let non_cubic = "CSPLUTV100\n3D\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 1\n0 1\n2 3 2\n0 0 0\n";
    assert!(matches!(
        parse_csp_lut(non_cubic.as_bytes(), &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    let id_pre = "2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 1\n0 1\n";
    let huge_meta = "x".repeat(1024);
    let mut big_meta_csp = String::from("CSPLUTV100\n1D\nBEGIN METADATA\n");
    for _ in 0..((MAX_CSP_METADATA_BYTES as usize) / 1024 + 2) {
        big_meta_csp.push_str(&huge_meta);
        big_meta_csp.push('\n');
    }
    big_meta_csp.push_str("END METADATA\n");
    let bad_cases: Vec<String> = vec![
        String::new(),
        "CSPLUTV200\n1D\n".into(),
        "CSPLUTV100\n2D\n".into(),
        "CSPLUTV100\n1D\nBEGIN METADATA\nunclosed\n".into(),
        format!(
            "CSPLUTV100\n1D\nBEGIN METADATA\nEND METADATA\nBEGIN METADATA\nEND METADATA\n{id_pre}2\n0 0 0\n1 1 1\n"
        ),
        big_meta_csp,
        "CSPLUTV100\n1D\n2\n0 1\n0 1\n".into(),
        "CSPLUTV100\n1D\n1\n0\n0\n".into(),
        "CSPLUTV100\n1D\n65537\n0 1\n0 1\n".into(),
        "CSPLUTV100\n1D\n65536\n0 1\n0 1\n".into(), // truncated pre-LUT bomb
        "CSPLUTV100\n1D\n2\n0 0.5 1\n0 1\n".into(),
        "CSPLUTV100\n1D\n2\n0.5 0.5\n0 1\n".into(),
        "CSPLUTV100\n1D\n2\n0 NaN\n0 1\n".into(),
        "CSPLUTV100\n1D\n2\n0 1\n0 inf\n".into(),
        format!("CSPLUTV100\n1D\n{id_pre}2 2\n0 0 0\n1 1 1\n"),
        format!("CSPLUTV100\n3D\n{id_pre}2 2\n0 0 0\n"),
        format!("CSPLUTV100\n3D\n{id_pre}129 129 129\n0 0 0\n"),
        format!("CSPLUTV100\n3D\n{id_pre}128 128 128\n0 0 0\n"), // truncated 3D bomb
        format!("CSPLUTV100\n1D\n{id_pre}2\n0 0 0\n"),
        format!("CSPLUTV100\n1D\n{id_pre}2\n0 0 0\n1 1 1\n0 0 0\n"),
        format!("CSPLUTV100\n1D\n{id_pre}2\n0 0 0\n1 NaN 1\n"),
        format!(
            "CSPLUTV100\n1D\n2\n0{}1\n0 1\n",
            " ".repeat(MAX_CSP_PRELUT_LINE_BYTES)
        ),
    ];
    for (i, case) in bad_cases.iter().enumerate() {
        assert!(
            parse_csp_lut(case.as_bytes(), &budget).is_err(),
            "expected .csp bad case {i} to fail"
        );
    }
    assert!(parse_csp_lut(&[0xc3, 0x28], &budget).is_err());

    // Cumulative budget: 3 * 2 * 2 * 4 = 48 B pre-LUT + 8 * 12 = 96 B table = 144 B.
    let mut tight = ResourceBudget {
        max_live_bytes: 143,
        ..Default::default()
    };
    assert!(parse_csp_lut(csp_3d.as_bytes(), &tight).is_err());
    tight.max_live_bytes = 144;
    assert!(parse_csp_lut(csp_3d.as_bytes(), &tight).is_ok());

    let tight_read = ResourceBudget {
        max_bytes_read: 10,
        ..Default::default()
    };
    assert!(parse_csp_lut(csp_3d.as_bytes(), &tight_read).is_err());

    // LutShaper1D direct validation.
    assert!(LutShaper1D::new(vec![0.0], vec![0.0], &budget).is_err());
    assert!(LutShaper1D::new(vec![0.0, 1.0], vec![0.0], &budget).is_err());
    assert!(LutShaper1D::new(vec![1.0, 0.0], vec![0.0, 1.0], &budget).is_err());
    assert!(LutShaper1D::new(vec![0.0, 1.0], vec![0.0, f32::NAN], &budget).is_err());
}

#[test]
fn zone_grade_partition_of_unity_hdr_and_pow_oracle() {
    // Default and heavily overlapping crossovers both form exact partition of unity.
    for (sc, hc, feather, bal) in [
        (0.25, 0.75, 0.25, 0.0),
        (0.25, 0.75, 0.25, -1.0),
        (0.25, 0.75, 0.25, 1.0),
        (0.5, 0.5, 0.4, 0.0),
        (0.0, 1.0, MIN_ZONE_FEATHER, 0.3),
        (0.4, 0.45, 0.5, -0.4),
    ] {
        let z = ZoneGrade {
            shadow_crossover: sc,
            highlight_crossover: hc,
            feather,
            balance: bal,
            ..ZoneGrade::default()
        };
        z.validate().unwrap();
        for i in -20..=120 {
            let y = (i as f32) * 0.02;
            let [ws, wm, wh] = z.zone_weights(y);
            assert!(ws >= 0.0 && wm >= 0.0 && wh >= 0.0);
            assert!(((ws + wm + wh) - 1.0).abs() < 1e-6, "sum={}", ws + wm + wh);
        }
        assert_eq!(z.zone_weights(f32::NAN), z.zone_weights(0.0));
    }

    // Positive balance biases toward highlights; negative toward shadows.
    let z_neg = ZoneGrade {
        balance: -0.5,
        ..ZoneGrade::default()
    };
    let z_pos = ZoneGrade {
        balance: 0.5,
        ..ZoneGrade::default()
    };
    assert!(z_neg.zone_weights(0.5)[0] > z_pos.zone_weights(0.5)[0]);
    assert!(z_pos.zone_weights(0.5)[2] > z_neg.zone_weights(0.5)[2]);

    // Lift anchors 1.0 and does not invert HDR > 1.0; negative passes through gamma linearly.
    let z_lift = ZoneGrade {
        global: LiftGammaGain {
            lift: [0.2, 0.0, 0.0],
            gamma: [1.0, 2.2, 0.5],
            gain: [1.0; 3],
            offset: [0.0; 3],
        },
        ..ZoneGrade::default()
    };
    let at0 = z_lift.eval_rgb([0.0, -0.3, -1.5]);
    assert!((at0[0] - 0.2).abs() < 1e-7);
    assert_eq!(at0[1], -0.3);
    assert_eq!(at0[2], -1.5);
    assert_eq!(z_lift.eval_rgb([1.0, 1.0, 1.0]), [1.0, 1.0, 1.0]);
    assert_eq!(z_lift.eval_rgb([10.0, 1.0, 1.0])[0], 10.0);

    // f64::powf oracle across SDR & HDR.
    let mut max_sdr_abs = 0.0f64;
    let mut max_hdr_rel = 0.0f64;
    for &gamma in &[0.2f32, 0.45, 0.8, 1.0, 1.5, 2.2, 5.0] {
        let z = ZoneGrade {
            global: LiftGammaGain {
                gamma: [gamma; 3],
                ..LiftGammaGain::IDENTITY
            },
            ..ZoneGrade::default()
        };
        for i in 0..=1000 {
            let x = (i as f32) / 1000.0;
            let got = f64::from(z.eval_rgb([x, x, x])[0]);
            let exp = f64::from(x).powf(f64::from(gamma));
            max_sdr_abs = max_sdr_abs.max((got - exp).abs());
        }
        for &x in &[1e-4f32, 1e-2, 0.18, 1.0, 2.5, 16.0, 100.0] {
            let got = f64::from(z.eval_rgb([x, x, x])[0]);
            let exp = f64::from(x).powf(f64::from(gamma));
            max_hdr_rel = max_hdr_rel.max((got - exp).abs() / exp);
        }
    }
    assert!(max_sdr_abs < 2e-6, "max_sdr_abs={max_sdr_abs}");
    assert!(max_hdr_rel < 5e-6, "max_hdr_rel={max_hdr_rel}");
}

fn hue_deg_from_oklab(lab: [f32; 3]) -> f64 {
    let mut deg = f64::from(lab[2]).atan2(f64::from(lab[1])).to_degrees();
    if deg < 0.0 {
        deg += 360.0;
    }
    deg
}

fn angular_diff_deg(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

#[test]
fn hue_band_adjust_wraparound_neutral_gate_and_f64_oracle() {
    // 1. Hue wrap-around: 355° + 10° -> 5°, and 5° - 10° -> 355°.
    let mut plus10 = HueBandAdjust::default();
    for b in &mut plus10.bands {
        b.hue_shift_deg = 10.0;
    }
    let mut minus10 = HueBandAdjust::default();
    for b in &mut minus10.bands {
        b.hue_shift_deg = -10.0;
    }
    let make_oklch = |l: f32, c: f32, deg: f64| -> [f32; 3] {
        let rad = deg.to_radians();
        oklab_to_linear_srgb([l, c * (rad.cos() as f32), c * (rad.sin() as f32)])
    };
    let c355 = make_oklch(0.65, 0.08, 355.0);
    let c5 = make_oklch(0.65, 0.08, 5.0);
    let h_fwd = hue_deg_from_oklab(linear_srgb_to_oklab(plus10.eval_rgb(c355)));
    let h_rev = hue_deg_from_oklab(linear_srgb_to_oklab(minus10.eval_rgb(c5)));
    assert!(angular_diff_deg(h_fwd, 5.0) < 0.01, "355+10 -> {h_fwd}");
    assert!(angular_diff_deg(h_rev, 355.0) < 0.01, "5-10 -> {h_rev}");

    // 2. Band-0 symmetry & C^1 continuity across 355° -> 0° -> 5° and all 45° boundaries.
    let mut band0 = HueBandAdjust::default();
    band0.bands[0] = HueBandDelta {
        hue_shift_deg: 0.0,
        sat_scale: 1.5,
        luma_shift: 0.1,
    };
    let o355 = linear_srgb_to_oklab(band0.eval_rgb(c355));
    let o5 = linear_srgb_to_oklab(band0.eval_rgb(c5));
    assert!(
        (o355[0] - o5[0]).abs() < 1e-5,
        "luma sym: {} vs {}",
        o355[0],
        o5[0]
    );
    let o_pre = band0.eval_rgb(make_oklch(0.65, 0.08, 359.95));
    let o_post = band0.eval_rgb(make_oklch(0.65, 0.08, 0.05));
    for c in 0..3 {
        assert!((o_pre[c] - o_post[c]).abs() < 1e-3);
    }

    // 3. Neutral gray invariance even with extreme deltas.
    let mut extreme = HueBandAdjust::default();
    extreme.bands.fill(HueBandDelta {
        hue_shift_deg: 180.0,
        sat_scale: 4.0,
        luma_shift: 1.0,
    });
    for &g in &[0.0f32, 0.18, 0.5, 1.0] {
        let out = extreme.eval_rgb([g, g, g]);
        for c in 0..3 {
            assert!((out[c] - g).abs() < 1e-5, "gray {g} -> {out:?}");
        }
    }
    // chroma_gate = 0.0 applies full luma_shift once C > 1e-6.
    let mut ungated = HueBandAdjust {
        chroma_gate: 0.0,
        ..HueBandAdjust::default()
    };
    for b in &mut ungated.bands {
        b.luma_shift = 0.1;
    }
    let low_c = make_oklch(0.5, 0.005, 90.0);
    assert!((linear_srgb_to_oklab(ungated.eval_rgb(low_c))[0] - 0.6).abs() < 1e-4);

    // 4. f64 raised-cosine OKLCh oracle across all 360 degrees.
    let mut hb = HueBandAdjust::default();
    assert_eq!(hb.bands.len(), HUE_BAND_COUNT);
    for (i, band) in hb.bands.iter_mut().enumerate() {
        assert_eq!(HueBandAdjust::sector_center_deg(i), (i as f32) * 45.0);
        *band = HueBandDelta {
            hue_shift_deg: ((i as f32) - 3.5) * 12.0,
            sat_scale: 0.8 + (i as f32) * 0.06,
            luma_shift: ((i as f32) - 4.0) * 0.015,
        };
    }
    let mut max_err = 0.0f64;
    for deg in 0..360 {
        let rgb = make_oklch(0.62, 0.06, f64::from(deg));
        let got = linear_srgb_to_oklab(hb.eval_rgb(rgb));
        let src = linear_srgb_to_oklab(rgb);
        let mut h = f64::from(src[2]).atan2(f64::from(src[1]));
        if h < 0.0 {
            h += TAU;
        }
        let oct = h * 8.0 / TAU;
        let k0 = (oct.floor() as usize) & 7;
        let k1 = (k0 + 1) & 7;
        let t = oct - oct.floor();
        let w1 = 0.5 * (1.0 - (PI * t).cos());
        let w0 = 1.0 - w1;
        let dh = (f64::from(hb.bands[k0].hue_shift_deg) * w0
            + f64::from(hb.bands[k1].hue_shift_deg) * w1)
            .to_radians();
        let sat = f64::from(hb.bands[k0].sat_scale) * w0 + f64::from(hb.bands[k1].sat_scale) * w1;
        let dl = f64::from(hb.bands[k0].luma_shift) * w0 + f64::from(hb.bands[k1].luma_shift) * w1;
        let exp_l = f64::from(src[0]) + dl;
        let exp_a = (f64::from(src[1]) * dh.cos() - f64::from(src[2]) * dh.sin()) * sat;
        let exp_b = (f64::from(src[1]) * dh.sin() + f64::from(src[2]) * dh.cos()) * sat;
        max_err = max_err
            .max((f64::from(got[0]) - exp_l).abs())
            .max((f64::from(got[1]) - exp_a).abs())
            .max((f64::from(got[2]) - exp_b).abs());
    }
    assert!(max_err < 5e-6, "max_err={max_err}");
}

#[test]
fn grade_chain_validation_bypass_curves_hdr_and_tiles() {
    let budget = ResourceBudget::default();

    // Validation rejections.
    let bad_params: Vec<ColorGradeParams> = vec![
        ColorGradeParams {
            exposure_ev: f32::NAN,
            ..Default::default()
        },
        ColorGradeParams {
            exposure_ev: 200.0,
            ..Default::default()
        },
        ColorGradeParams {
            exposure_ev: 100.0,
            matrix_3x3: [[1e20, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ..Default::default()
        },
        ColorGradeParams {
            zones: ZoneGrade {
                shadow_crossover: 0.8,
                highlight_crossover: 0.2,
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            zones: ZoneGrade {
                feather: 0.0,
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            zones: ZoneGrade {
                balance: 1.5,
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            zones: ZoneGrade {
                shadows: LiftGammaGain {
                    gamma: [MIN_ZONE_GAMMA * 0.5, 1.0, 1.0],
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            zones: ZoneGrade {
                midtones: LiftGammaGain {
                    gamma: [MAX_ZONE_GAMMA + 1.0, 1.0, 1.0],
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            zones: ZoneGrade {
                highlights: LiftGammaGain {
                    gain: [MAX_ZONE_GAIN + 0.1, 1.0, 1.0],
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            zones: ZoneGrade {
                global: LiftGammaGain {
                    lift: [MAX_ZONE_OFFSET + 0.1, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            zones: ZoneGrade {
                global: LiftGammaGain {
                    offset: [0.0, -MAX_ZONE_OFFSET - 0.1, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            hue_bands: HueBandAdjust {
                chroma_gate: MAX_HUE_CHROMA_GATE + 0.01,
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            lut_options: LutApplyOptions {
                strength: 1.1,
                ..Default::default()
            },
            ..Default::default()
        },
        ColorGradeParams {
            curves: ChannelCurves {
                master: Some(Curve1D::Lut(Lut1D {
                    table: vec![0.0; MAX_CUBE_1D_SIZE + 1],
                })),
                ..Default::default()
            },
            ..Default::default()
        },
    ];
    for (i, p) in bad_params.iter().enumerate() {
        assert!(p.validate().is_err(), "bad_params[{i}] should fail");
    }
    assert!(
        HueBandDelta {
            hue_shift_deg: MAX_HUE_SHIFT_DEG + 1.0,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        HueBandDelta {
            sat_scale: MAX_HUE_SAT_SCALE + 0.1,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        HueBandDelta {
            luma_shift: MAX_HUE_LUMA_SHIFT + 0.1,
            ..Default::default()
        }
        .validate()
        .is_err()
    );

    // Identity & zero-weight bypass preserve raw bits (including NaN and -0.0).
    let raw_nan = f32::from_bits(0x7fc1_2345);
    let sentinel = vec![[raw_nan, -0.0, 5.0, f32::from_bits(0x7fc0_beef)]];
    let id_lut = CubeLut::identity_3d(2, &budget).unwrap();
    for chain in [
        PointwiseGradeChain::new(),
        PointwiseGradeChain::new()
            .with_lut(Some(id_lut))
            .with_lut_options(LutApplyOptions {
                strength: 0.0,
                ..Default::default()
            }),
        PointwiseGradeChain::new()
            .with_exposure_ev(1.0)
            .with_matrix_3x3([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]),
    ] {
        let prep = chain.prepare().unwrap();
        assert!(prep.is_identity());
        let mut buf = sentinel.clone();
        prep.apply_rgba_f32(&mut buf);
        assert_rgba_bits_eq(&buf, &sentinel, "identity bypass");
        assert_eq!(
            chain.eval_rgb_exact([raw_nan, -0.0, 5.0]).unwrap()[0].to_bits(),
            raw_nan.to_bits()
        );
    }

    // Curves: master then per-channel; None preserves HDR, Some(identity) clamps.
    let c_partial = PointwiseGradeChain::new().with_curves(ChannelCurves {
        red: Some(Curve1D::Tone(ToneCurve1D::identity(LutColorSpace::Srgb))),
        ..Default::default()
    });
    let mut px = [[2.5, 2.5, -0.5, 0.75]];
    apply_pointwise_grade_rgba_f32(&mut px, &c_partial).unwrap();
    assert!((px[0][0] - 1.0).abs() < 1e-6);
    assert_eq!(px[0][1], 2.5);
    assert_eq!(px[0][2], -0.5);
    assert_eq!(px[0][3], 0.75);

    // Single Lut1D is not resampled; tight budget rejects prepare_with_budget.
    let lut3 = Lut1D::new(vec![0.1, 0.9, 0.2]).unwrap();
    let c_lut = PointwiseGradeChain::new().with_curves(ChannelCurves {
        green: Some(Curve1D::Lut(lut3)),
        ..Default::default()
    });
    let prep_lut = c_lut.prepare().unwrap();
    assert_eq!(prep_lut.as_view().curves[1].len(), 3);
    let tiny = ResourceBudget {
        max_live_bytes: 8,
        ..Default::default()
    };
    assert!(c_lut.prepare_with_budget(&tiny).is_err());

    // Mixed sRGB master + linear red curve.
    let c_mix = PointwiseGradeChain::new().with_curves(ChannelCurves {
        master: Some(Curve1D::Tone(ToneCurve1D {
            color_space: LutColorSpace::Srgb,
            points: vec![[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]],
        })),
        red: Some(Curve1D::Lut(Lut1D::new(vec![0.0, 0.5]).unwrap())),
        ..Default::default()
    });
    let pm = c_mix.prepare().unwrap();
    assert!(!pm.as_view().curves_srgb);
    let ex = c_mix.eval_rgb_exact([0.5, 0.5, 0.5]).unwrap();
    let got = pm.eval_rgb([0.5, 0.5, 0.5]);
    for c in 0..3 {
        assert!((ex[c] - got[c]).abs() < 1e-6);
    }
    assert!((got[0] - 0.5 * got[1]).abs() < 1e-6);

    // Extreme HDR / NaN / Inf / negative / subnormal: all RGB finite, alpha verbatim.
    let mut hb = HueBandAdjust::default();
    hb.bands[0].hue_shift_deg = 25.0;
    hb.bands[3].sat_scale = 1.4;
    let active = PointwiseGradeChain::new()
        .with_exposure_ev(1.5)
        .with_zones(ZoneGrade {
            shadows: LiftGammaGain {
                lift: [0.05; 3],
                gamma: [0.8; 3],
                ..Default::default()
            },
            highlights: LiftGammaGain {
                gain: [1.3; 3],
                gamma: [1.4; 3],
                ..Default::default()
            },
            ..Default::default()
        })
        .with_hue_bands(hb)
        .prepare()
        .unwrap();
    let alpha_nan = f32::from_bits(0xffc0_1111);
    let mut extremes = vec![
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, alpha_nan],
        [-0.0, f32::from_bits(1), f32::MIN_POSITIVE, -0.0],
        [f32::MAX, f32::MAX, f32::MAX, 1.0],
        [f32::MIN, -1e20, 1e30, 0.25],
        [100.0, 250.0, 10.0, f32::INFINITY],
    ];
    let saved_a: Vec<u32> = extremes.iter().map(|p| p[3].to_bits()).collect();
    active.apply_rgba_f32(&mut extremes);
    for (i, p) in extremes.iter().enumerate() {
        assert!(
            p[0].is_finite() && p[1].is_finite() && p[2].is_finite(),
            "p[{i}]={p:?}"
        );
        assert_eq!(p[3].to_bits(), saved_a[i]);
    }

    // Strided tile dispatch preserves padding and validates bounds.
    let mut tile = vec![[0.2, 0.4, 0.6, 0.9]; 10];
    let pad = [9.0, 8.0, 7.0, 6.0];
    tile[3] = pad;
    tile[4] = pad;
    tile[8] = pad;
    tile[9] = pad;
    active.apply_tile_rgba_f32(3, 2, 5, &mut tile).unwrap();
    assert_eq!(tile[3], pad);
    assert_eq!(tile[4], pad);
    assert_eq!(tile[8], pad);
    assert_eq!(tile[9], pad);
    assert_eq!(
        [tile[0][0], tile[0][1], tile[0][2]],
        active.eval_rgb([0.2, 0.4, 0.6])
    );
    assert!(active.apply_tile_rgba_f32(0, 2, 5, &mut tile).is_err());
    assert!(active.apply_tile_rgba_f32(6, 2, 5, &mut tile).is_err());
    assert!(
        active
            .apply_tile_rgba_f32(3, 2, usize::MAX, &mut tile)
            .is_err()
    );
    assert!(active.apply_tile_rgba_f32(3, 3, 5, &mut tile).is_err());
}

#[test]
fn bake_lut_chain_composes_all_stages_and_enforces_bounds() {
    let budget = ResourceBudget::default();
    assert_eq!(MIN_BAKE_LUT_SIZE, 17);
    assert_eq!(MAX_BAKE_LUT_SIZE, 65);
    assert_eq!(DEFAULT_BAKE_LUT_SIZE, 65);

    // Empty chain bakes to identity.
    let id17 = bake_lut_chain(&[], 17, &budget).unwrap();
    assert_eq!(id17.size(), 17);
    assert_eq!(id17.color_space(), Some(LutColorSpace::LinearSrgb));
    assert_eq!(
        id17.eval_rgb([0.25, 0.5, 0.75], ClutInterpolation::Tetrahedral),
        [0.25, 0.5, 0.75]
    );

    // Multi-stage chain including .3dl, .csp, matrix, zones, hue bands, curves, 1D LUT.
    let src_3dl = build_asymmetric_3dl("Mesh 0 12\n", &[0, 1023], 4095, "\n");
    let lut_3dl = parse_3dl_lut(src_3dl.as_bytes(), &budget).unwrap();
    let csp = parse_csp_lut(
        b"CSPLUTV100\n1D\n3\n0 0.5 1\n0 0.55 1\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 0 0\n0.95 1.0 1.05\n",
        &budget,
    )
    .unwrap();
    let zones = ZoneGrade {
        shadows: LiftGammaGain {
            offset: [0.01, 0.0, 0.02],
            ..Default::default()
        },
        highlights: LiftGammaGain {
            gain: [1.05, 1.0, 0.95],
            ..Default::default()
        },
        ..Default::default()
    };
    let mut hb = HueBandAdjust::default();
    hb.bands[0].hue_shift_deg = 8.0;
    hb.bands[4].sat_scale = 1.15;
    let tc = ToneCurve1D {
        color_space: LutColorSpace::Srgb,
        points: vec![[0.0, 0.0], [0.5, 0.52], [1.0, 1.0]],
    };
    let l1 = Lut1D::new(vec![0.0, 0.48, 1.0]).unwrap();
    let cc = ChannelCurves {
        blue: Some(Curve1D::Lut(Lut1D::new(vec![0.02, 0.98]).unwrap())),
        ..Default::default()
    };
    let mat = [
        [1.05, -0.03, -0.02],
        [-0.02, 1.04, -0.02],
        [-0.01, -0.02, 1.03],
    ];
    let stages = [
        LutChainStage::Exposure { ev: 0.1 },
        LutChainStage::Matrix3x3(mat),
        LutChainStage::ZoneGrade(&zones),
        LutChainStage::HueBandAdjust(&hb),
        LutChainStage::ToneCurve(&tc),
        LutChainStage::Lut1D(&l1),
        LutChainStage::ChannelCurves(&cc),
        LutChainStage::CubeLut {
            lut: &lut_3dl,
            options: LutApplyOptions {
                strength: 0.5,
                ..Default::default()
            },
        },
        LutChainStage::ShapedLut {
            lut: &csp,
            options: LutApplyOptions::default(),
        },
    ];
    validate_lut_chain(&stages).unwrap();
    let baked65 = bake_lut_chain(&stages, 65, &budget).unwrap();
    assert_eq!(baked65.size(), 65);
    assert_eq!(baked65.entry_count(), 65 * 65 * 65);
    baked65.validate().unwrap();
    // Preserves > 1.0 output when clamp_output is false.
    assert!(baked65.eval_rgb([1.0, 1.0, 1.0], ClutInterpolation::Tetrahedral)[2] > 1.0);

    // clamp_output = true and custom HDR domain.
    let hdr_stages = [LutChainStage::Exposure { ev: 1.0 }];
    let unclamped = bake_lut_chain_with_options(
        &hdr_stages,
        &LutBakeOptions {
            size: 17,
            domain_min: [-0.5; 3],
            domain_max: [2.0; 3],
            color_space: LutColorSpace::LinearSrgb,
            clamp_output: false,
        },
        &budget,
    )
    .unwrap();
    assert_eq!(
        unclamped.eval_rgb([2.0, -0.5, 0.75], ClutInterpolation::Tetrahedral),
        [4.0, -1.0, 1.5]
    );
    let clamped = bake_lut_chain_with_options(
        &hdr_stages,
        &LutBakeOptions {
            size: 17,
            color_space: LutColorSpace::Srgb,
            clamp_output: true,
            ..Default::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(clamped.color_space(), Some(LutColorSpace::Srgb));
    assert_eq!(
        clamped.eval_rgb([1.0, 1.0, 1.0], ClutInterpolation::Tetrahedral),
        [1.0; 3]
    );

    // PointwiseGradeChain::bake_to_cube_lut matches eval_rgb_exact on lattice nodes.
    let chain = PointwiseGradeChain::new()
        .with_exposure_ev(0.25)
        .with_matrix_3x3(mat)
        .with_zones(zones)
        .with_hue_bands(hb)
        .with_curves(cc);
    let cb = chain.bake_to_cube_lut(17, &budget).unwrap();
    for &p in &[
        [0.0, 0.0, 0.0],
        [0.25, 0.5, 0.75],
        [0.75, 0.125, 0.5],
        [1.0, 1.0, 1.0],
    ] {
        let ex = chain.eval_rgb_exact(p).unwrap();
        let got = cb.eval_rgb(p, ClutInterpolation::Tetrahedral);
        for c in 0..3 {
            assert!(
                (ex[c] - got[c]).abs() < 1e-6,
                "p={p:?} ex={ex:?} got={got:?}"
            );
        }
    }
    // Rejects invalid inactive zone feather on bake.
    let bad_chain = PointwiseGradeChain::new().with_zones(ZoneGrade {
        feather: 0.0,
        ..Default::default()
    });
    assert!(bad_chain.bake_to_cube_lut(17, &budget).is_err());

    // Bounds & budget rejections.
    assert!(bake_lut_chain(&[], 16, &budget).is_err());
    assert!(bake_lut_chain(&[], 66, &budget).is_err());
    let too_many = [LutChainStage::Matrix3x3(IDENTITY_MATRIX_3X3); MAX_LUT_CHAIN_STAGES + 1];
    assert!(validate_lut_chain(&too_many).is_err());
    let tight = ResourceBudget {
        max_live_bytes: 1024,
        ..Default::default()
    };
    assert!(bake_lut_chain(&[], 17, &tight).is_err());

    // Exact upper-endpoint sampling when `(size - 1) * (1.0 / (size - 1)) < 1.0` (e.g. size = 50).
    let baked50 = bake_lut_chain_with_options(
        &[],
        &LutBakeOptions {
            size: 50,
            domain_min: [-1.0; 3],
            domain_max: [0.0; 3],
            color_space: LutColorSpace::LinearSrgb,
            clamp_output: false,
        },
        &budget,
    )
    .unwrap();
    assert_eq!(baked50.entries()[0], [-1.0; 3]);
    assert_eq!(
        baked50.entries()[50 * 50 * 50 - 1].map(f32::to_bits),
        [0.0f32.to_bits(); 3]
    );
    let csp_1d_neg = parse_csp_lut(
        b"CSPLUTV100\n1D\n2\n-1 0\n0 1\n2\n-1 0\n0 1\n2\n-1 0\n0 1\n2\n-1 -1 -1\n0 0 0\n",
        &budget,
    )
    .unwrap();
    let resampled50 = csp_1d_neg.to_cube_lut(50, &budget).unwrap();
    assert_eq!(resampled50.entries()[0], [-1.0; 3]);
    assert_eq!(
        resampled50.entries()[49].map(f32::to_bits),
        [0.0f32.to_bits(); 3]
    );
}

#[test]
fn parallel_dispatch_cap_threshold_and_bit_exact_determinism() {
    assert_eq!(DEFAULT_GRADE_WORKERS, 12);
    assert_eq!(MAX_GRADE_WORKERS, 12);
    assert!((1..=MAX_GRADE_WORKERS).contains(&default_grade_workers()));

    let mut small = vec![[0.2, 0.4, 0.6, 1.0]; DEFAULT_GRADE_PARALLEL_THRESHOLD_PX - 1];
    assert!(for_each_rgba_chunk_parallel(&mut small, Some(0), |_| {}).is_err());
    assert_eq!(
        for_each_rgba_chunk_parallel(&mut small, Some(8), |_| {}).unwrap(),
        1
    );

    let mut rng = 0x2026_1230_7571u64;
    let n = 200_003usize; // > threshold, > 12 * MIN_GRADE_CHUNK_PX, unaligned tail
    let base: Vec<[f32; 4]> = (0..n)
        .map(|_| {
            [
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
            ]
        })
        .collect();

    let mut hb = HueBandAdjust::default();
    hb.bands[0].hue_shift_deg = 15.0;
    hb.bands[7].sat_scale = 1.25;
    let chain = PointwiseGradeChain::new()
        .with_exposure_ev(0.35)
        .with_zones(ZoneGrade {
            shadows: LiftGammaGain {
                lift: [0.02, 0.0, 0.04],
                gamma: [0.9; 3],
                ..Default::default()
            },
            highlights: LiftGammaGain {
                gain: [1.1, 1.0, 0.92],
                gamma: [1.15; 3],
                ..Default::default()
            },
            ..Default::default()
        })
        .with_hue_bands(hb);

    let mut ref_buf = base.clone();
    apply_pointwise_grade_rgba_f32(&mut ref_buf, &chain).unwrap();

    for req in [Some(1), Some(2), Some(4), Some(12), Some(128), None] {
        let mut got = base.clone();
        let used = apply_pointwise_grade_rgba_f32_parallel(&mut got, &chain, req).unwrap();
        assert!(
            (1..=MAX_GRADE_WORKERS).contains(&used),
            "req={req:?} used={used}"
        );
        if let Some(w) = req {
            assert!(used <= w.min(MAX_GRADE_WORKERS));
        }
        assert_rgba_bits_eq(&got, &ref_buf, &format!("parallel req={req:?}"));
    }
}
