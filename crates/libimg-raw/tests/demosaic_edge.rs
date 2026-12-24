use libimg_core::{BitDepth, CfaPattern, ImgError, ResourceBudget};
use libimg_raw::{
    DemosaicAlgorithm, DevelopParams, RawMosaicBuffer, RawPackFormat, RawUnpackParams,
    bayer_channel_at, demosaic_bayer, develop_raw_pixels, pack_raw_bayer, shift_bayer_pattern,
    unpack_raw_bayer,
};

fn make_flat_rgb_mosaic(
    w: u32,
    h: u32,
    pattern: CfaPattern,
    r: u16,
    g: u16,
    b: u16,
) -> RawMosaicBuffer {
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = match bayer_channel_at(pattern, x, y).unwrap().rgb_index() {
                0 => r,
                1 => g,
                _ => b,
            };
            samples.push(v);
        }
    }
    RawMosaicBuffer::new(w, h, pattern, BitDepth::B12, samples).unwrap()
}

#[test]
fn demosaic_neutral_gray_exact_and_primary_colors_all_cfa_phases() {
    let budget = ResourceBudget::default();
    let sample_ref = make_flat_rgb_mosaic(16, 16, CfaPattern::Rggb, 1000, 1000, 1000);
    let mut params = DevelopParams::from_mosaic(&sample_ref);
    params.black_level = [64.0; 4];
    params.white_level = [4095.0; 4];
    params.as_shot_neutral = [0.6, 1.0, 0.8];
    params.color_matrix_1 = [[1.4, -0.3, -0.1], [-0.2, 1.3, -0.1], [0.05, -0.35, 1.3]];

    for alg in [
        DemosaicAlgorithm::Bilinear,
        DemosaicAlgorithm::MalvarHeCutler,
    ] {
        params.algorithm = alg;
        for pattern in [
            CfaPattern::Rggb,
            CfaPattern::Bggr,
            CfaPattern::Grbg,
            CfaPattern::Gbrg,
        ] {
            // 1. Neutral gray flat-field: sensor reads values proportional to AsShotNeutral
            // so after WB, R == G == B before ColorMatrix1, and Bradford matrix maps [x,x,x] -> [x,x,x]!
            let span = 4095.0f32 - 64.0;
            let base = 0.4f32;
            let r_s = (64.0 + base * 0.6 * span).round() as u16;
            let g_s = (64.0 + base * 1.0 * span).round() as u16;
            let b_s = (64.0 + base * 0.8 * span).round() as u16;
            let gray_mosaic = make_flat_rgb_mosaic(16, 16, pattern, r_s, g_s, b_s);
            let out = develop_raw_pixels(&gray_mosaic, &params, &budget).unwrap();
            for (idx, px) in out.iter().enumerate() {
                assert!(
                    (px[0] - px[1]).abs() < 5e-4 && (px[1] - px[2]).abs() < 5e-4,
                    "neutral drift at px {idx} for {alg:?} {pattern:?}: {px:?}"
                );
                assert!((px[3] - 1.0).abs() < 1e-6);
            }

            // 2. Uniform raw value (WB=1, identity CM) gives exact R == G == B
            let flat = make_flat_rgb_mosaic(12, 12, pattern, 2000, 2000, 2000);
            let flat_out = demosaic_bayer(&flat, alg, &budget).unwrap();
            for px in &flat_out {
                assert_eq!(px[0], px[1]);
                assert_eq!(px[1], px[2]);
            }

            // 3. Pure red / green / blue interior pixels stay dominant
            let red_mosaic = make_flat_rgb_mosaic(16, 16, pattern, 4000, 200, 200);
            let red_out = demosaic_bayer(&red_mosaic, alg, &budget).unwrap();
            let center = red_out[8 * 16 + 8];
            assert!(center[0] > 0.85 && center[1] < 0.15 && center[2] < 0.15);

            let blue_mosaic = make_flat_rgb_mosaic(16, 16, pattern, 200, 200, 4000);
            let blue_out = demosaic_bayer(&blue_mosaic, alg, &budget).unwrap();
            let center_b = blue_out[8 * 16 + 8];
            assert!(center_b[2] > 0.85 && center_b[0] < 0.15 && center_b[1] < 0.15);
        }
    }
}

#[test]
fn demosaic_degenerate_and_odd_dimensions_never_panic() {
    let budget = ResourceBudget::default();
    let sample_ref = make_flat_rgb_mosaic(4, 4, CfaPattern::Rggb, 2048, 2048, 2048);
    let mut params = DevelopParams::from_mosaic(&sample_ref);
    params.white_level = [4095.0; 4];

    for alg in [
        DemosaicAlgorithm::Bilinear,
        DemosaicAlgorithm::MalvarHeCutler,
    ] {
        params.algorithm = alg;
        for (w, h) in [(1, 1), (2, 2), (3, 3), (7, 13), (63, 65)] {
            for pattern in [
                CfaPattern::Rggb,
                CfaPattern::Bggr,
                CfaPattern::Grbg,
                CfaPattern::Gbrg,
            ] {
                let mosaic = make_flat_rgb_mosaic(w, h, pattern, 2048, 2048, 2048);
                let out = develop_raw_pixels(&mosaic, &params, &budget).unwrap();
                assert_eq!(out.len(), (w * h) as usize);
                for px in &out {
                    assert!(px.iter().all(|v| v.is_finite()));
                    assert!((px[3] - 1.0).abs() < 1e-6);
                }
            }
        }
    }
}

#[test]
fn demosaic_rejects_black_ge_white_without_nan() {
    let budget = ResourceBudget::default();
    let mosaic = make_flat_rgb_mosaic(8, 8, CfaPattern::Rggb, 100, 100, 100);
    let mut bad = DevelopParams::from_mosaic(&mosaic);
    bad.black_level = [1000.0; 4];
    bad.white_level = [1000.0; 4];
    let err = develop_raw_pixels(&mosaic, &bad, &budget).unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));

    bad.white_level = [500.0; 4];
    let err2 = develop_raw_pixels(&mosaic, &bad, &budget).unwrap_err();
    assert!(matches!(err2, ImgError::MalformedContainer { .. }));
}

#[test]
fn raw_bayer_pack_unpack_and_shift_pattern_roundtrip() {
    let budget = ResourceBudget::default();
    let samples: Vec<u16> = (0..(8 * 6)).map(|i| ((i * 199) % 4096) as u16).collect();
    for pack in [
        RawPackFormat::Packed12Be,
        RawPackFormat::Packed12Le,
        RawPackFormat::Packed14Be,
        RawPackFormat::Packed14Le,
        RawPackFormat::Unpacked16Le { bit_depth: 16 },
        RawPackFormat::Unpacked16Be { bit_depth: 16 },
    ] {
        let bits = pack.bit_depth().unwrap();
        let mask = ((1u32 << bits.bits()) - 1) as u16;
        let s: Vec<u16> = samples.iter().map(|&v| v & mask).collect();
        let mosaic = RawMosaicBuffer::new(8, 6, CfaPattern::Rggb, bits, s.clone()).unwrap();
        let params = RawUnpackParams {
            width: 8,
            height: 6,
            pattern: CfaPattern::Rggb,
            pack,
            row_stride_bytes: None,
        };
        let packed = pack_raw_bayer(&mosaic, pack).unwrap();
        let unpacked = unpack_raw_bayer(&packed, params, &budget).unwrap();
        assert_eq!(unpacked.samples, s);
    }

    assert_eq!(
        shift_bayer_pattern(CfaPattern::Rggb, 1, 0).unwrap(),
        CfaPattern::Grbg
    );
    assert_eq!(
        shift_bayer_pattern(CfaPattern::Rggb, 0, 1).unwrap(),
        CfaPattern::Gbrg
    );
    assert_eq!(
        shift_bayer_pattern(CfaPattern::Rggb, 1, 1).unwrap(),
        CfaPattern::Bggr
    );
}

#[test]
fn demosaic_1x4_strip_and_budget_and_invalid_wb_checks() {
    let budget = ResourceBudget::default();
    // 1x4 RGGB column: rows are R, G(on blue row), R, G(on blue row) -> actually (0,0)=R, (0,1)=G(blue row), (0,2)=R, (0,3)=G(blue row)
    let col = RawMosaicBuffer::new(
        1,
        4,
        CfaPattern::Rggb,
        BitDepth::B12,
        vec![4095, 1024, 4095, 1024],
    )
    .unwrap();
    let out = demosaic_bayer(&col, DemosaicAlgorithm::Bilinear, &budget).unwrap();
    // Pixel (0,0) is Red=1.0, Green=neighbor=1024/4095
    assert!((out[0][0] - 1.0).abs() < 1e-4);
    assert!((out[0][1] - (1024.0 / 4095.0)).abs() < 1e-4);
    // Pixel (0,1) is GreenOnBlueRow -> Green=1024/4095, Red=neighbor=1.0
    assert!((out[1][1] - (1024.0 / 4095.0)).abs() < 1e-4);
    assert!((out[1][0] - 1.0).abs() < 1e-4);

    // Zero AsShotNeutral must be rejected cleanly before allocation
    let mut bad_wb = DevelopParams::from_mosaic(&col);
    bad_wb.as_shot_neutral = [0.0, 1.0, 1.0];
    assert!(matches!(
        develop_raw_pixels(&col, &bad_wb, &budget).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));

    // develop_raw enforces 32 B/px peak budget (rejects when max_live_bytes = 24 * px)
    let m4x4 = make_flat_rgb_mosaic(4, 4, CfaPattern::Rggb, 2048, 2048, 2048);
    let tight = ResourceBudget {
        max_live_bytes: 24 * 16,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        libimg_raw::develop_raw(&m4x4, &DevelopParams::from_mosaic(&m4x4), &tight).unwrap_err(),
        ImgError::BudgetExceeded { .. }
    ));

    // RawMosaicBuffer::from_ne_bytes rejects < 8-bit
    let spec4 = libimg_core::ImageSpec::new(
        2,
        2,
        libimg_core::PixelFormat {
            layout: libimg_core::ChannelLayout::Cfa {
                pattern: CfaPattern::Rggb,
            },
            sample_type: libimg_core::SampleType::U16,
            bit_depth: BitDepth::new(4).unwrap(),
            is_planar: false,
        },
    )
    .unwrap();
    assert!(matches!(
        RawMosaicBuffer::from_ne_bytes(spec4, Default::default(), &[0u8; 8]).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));

    // 4x1 horizontal strip exercises h == 1 branch
    let row = RawMosaicBuffer::new(
        4,
        1,
        CfaPattern::Rggb,
        BitDepth::B12,
        vec![4095, 1024, 4095, 1024],
    )
    .unwrap();
    let row_out = demosaic_bayer(&row, DemosaicAlgorithm::Bilinear, &budget).unwrap();
    assert!((row_out[1][0] - 1.0).abs() < 1e-4);
    assert!((row_out[1][1] - (1024.0 / 4095.0)).abs() < 1e-4);

    // Extreme as_shot_neutral causing wb_gains overflow (Inf) must be rejected cleanly
    let mut inf_wb = DevelopParams::from_mosaic(&col);
    inf_wb.as_shot_neutral = [1e-38, 1e38, 1.0];
    assert!(develop_raw_pixels(&col, &inf_wb, &budget).is_err());
}

#[test]
fn demosaic_malvar_5x5_weights_differ_from_bilinear_on_non_flat_impulse() {
    let budget = ResourceBudget::default();
    // 9x9 RGGB mosaic with zero field except center Red pixel (4, 4) = 4095 (1.0 normalized).
    // At (4, 4) Red: Bilinear and Malvar both read G_bilin = 0, but Malvar adds 0.125 * lap(R)
    // where lap(R) = (1 - 0)*4 = 4 -> G = 0.5, B = 0.75, whereas Bilinear gives [1.0, 0.0, 0.0]!
    let mut samples = vec![0u16; 9 * 9];
    samples[4 * 9 + 4] = 4095;
    let mosaic = RawMosaicBuffer::new(9, 9, CfaPattern::Rggb, BitDepth::B12, samples).unwrap();

    let bilin = demosaic_bayer(&mosaic, DemosaicAlgorithm::Bilinear, &budget).unwrap();
    let malvar = demosaic_bayer(&mosaic, DemosaicAlgorithm::MalvarHeCutler, &budget).unwrap();

    let b_center = bilin[4 * 9 + 4];
    let m_center = malvar[4 * 9 + 4];
    assert!(
        (b_center[0] - 1.0).abs() < 1e-5 && b_center[1].abs() < 1e-5 && b_center[2].abs() < 1e-5
    );
    assert!((m_center[0] - 1.0).abs() < 1e-5);
    assert!((m_center[1] - 0.5).abs() < 1e-4);
    assert!((m_center[2] - 0.75).abs() < 1e-4);

    // At GreenOnRedRow neighbor (5, 4): Bilinear R = 0.5, Malvar adds 0.125 * (-0) = 0.5;
    // at (5, 4) with a non-zero G impulse at (5, 4) = 4095 and zero elsewhere:
    // Bilinear R = 0, Malvar R = 0.125 * (2 + 4 - 0.5*2) * 1.0 = 0.625.
    let mut g_samples = vec![0u16; 9 * 9];
    g_samples[4 * 9 + 5] = 4095;
    let g_mosaic = RawMosaicBuffer::new(9, 9, CfaPattern::Rggb, BitDepth::B12, g_samples).unwrap();
    let g_bilin = demosaic_bayer(&g_mosaic, DemosaicAlgorithm::Bilinear, &budget).unwrap();
    let g_malvar = demosaic_bayer(&g_mosaic, DemosaicAlgorithm::MalvarHeCutler, &budget).unwrap();
    assert!(g_bilin[4 * 9 + 5][0].abs() < 1e-5);
    assert!((g_malvar[4 * 9 + 5][0] - 0.625).abs() < 1e-4);
}
