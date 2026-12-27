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

fn lcg_samples(count: usize, mask: u16, mut state: u64) -> Vec<u16> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push(((state >> 32) as u16) & mask);
    }
    out
}

fn bytes_to_rgba_f32(bytes: &[u8]) -> Vec<[f32; 4]> {
    assert_eq!(bytes.len() % 16, 0);
    bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            [
                f32::from_ne_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_ne_bytes([c[4], c[5], c[6], c[7]]),
                f32::from_ne_bytes([c[8], c[9], c[10], c[11]]),
                f32::from_ne_bytes([c[12], c[13], c[14], c[15]]),
            ]
        })
        .collect()
}

fn assert_rgba_bit_exact(got: &[[f32; 4]], exp: &[[f32; 4]], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len mismatch");
    for (i, (g, e)) in got.iter().zip(exp).enumerate() {
        for c in 0..4 {
            assert_eq!(
                g[c].to_bits(),
                e[c].to_bits(),
                "{ctx}: px {i} ch {c}: got {} exp {}",
                g[c],
                e[c]
            );
        }
    }
}

fn assert_rgba_close(got: &[[f32; 4]], exp: &[[f32; 4]], tol: f32, ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len mismatch");
    for (i, (g, e)) in got.iter().zip(exp).enumerate() {
        for c in 0..4 {
            let diff = (g[c] - e[c]).abs();
            assert!(
                diff <= tol && g[c].is_finite() && e[c].is_finite(),
                "{ctx}: px {i} ch {c}: got {} exp {} diff {diff}",
                g[c],
                e[c]
            );
        }
    }
}

#[test]
fn streaming_and_simd_develop_parity_all_phases_algs_and_edge_dims() {
    use libimg_raw::{develop_raw, develop_raw_pixels_with_simd, develop_raw_with_simd};

    let budget = ResourceBudget::default();
    let dims = [
        (1, 1),
        (1, 5),
        (5, 1),
        (2, 2),
        (2, 3),
        (3, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (15, 7),
        (16, 8),
        (17, 9),
        (31, 6),
        (33, 11),
        (64, 12),
    ];
    let patterns = [
        CfaPattern::Rggb,
        CfaPattern::Bggr,
        CfaPattern::Grbg,
        CfaPattern::Gbrg,
    ];
    for (w, h) in dims {
        let mut samples = lcg_samples((w * h) as usize, 0x0FFF, u64::from(w) * 997 + u64::from(h));
        // Include below-black (0) and above-white (4095) extremes.
        samples[0] = 0;
        if samples.len() > 1 {
            samples[1] = 4095;
        }
        for pattern in patterns {
            let mosaic =
                RawMosaicBuffer::new(w, h, pattern, BitDepth::B12, samples.clone()).unwrap();
            for algorithm in [
                DemosaicAlgorithm::Bilinear,
                DemosaicAlgorithm::MalvarHeCutler,
            ] {
                for clamp_output in [true, false] {
                    let params = DevelopParams {
                        algorithm,
                        black_level: [120.0, 124.0, 122.0, 128.0],
                        white_level: [3900.0, 3950.0, 3940.0, 3920.0],
                        as_shot_neutral: [0.55, 1.0, 0.72],
                        color_matrix_1: [
                            [0.85, -0.25, -0.08],
                            [-0.38, 1.18, 0.22],
                            [-0.06, 0.16, 0.62],
                        ],
                        clamp_output,
                        ..DevelopParams::default()
                    };
                    let ctx = format!("{w}x{h} {pattern:?} {algorithm:?} clamp={clamp_output}");
                    let px_safe = develop_raw_pixels(&mosaic, &params, &budget).unwrap();
                    let (_s, _c, b_safe) = develop_raw(&mosaic, &params, &budget).unwrap();
                    assert_rgba_bit_exact(&bytes_to_rgba_f32(&b_safe), &px_safe, &ctx);

                    let px_simd =
                        develop_raw_pixels_with_simd(&mosaic, &params, &budget, true).unwrap();
                    let (_s2, _c2, b_simd) =
                        develop_raw_with_simd(&mosaic, &params, &budget, true).unwrap();
                    assert_rgba_bit_exact(&bytes_to_rgba_f32(&b_simd), &px_simd, &ctx);
                    assert_rgba_close(&px_simd, &px_safe, 2e-6, &ctx);
                }
            }
        }
    }
}

#[test]
fn decode_and_develop_dng_matches_two_step_across_formats_and_active_area() {
    use libimg_raw::{
        DngCompression, DngEndianness, DngMetadata, DngWriteOptions, decode_and_develop_dng,
        decode_dng, develop_raw, encode_dng,
    };

    let budget = ResourceBudget::default();
    let check_case = |dng_bytes: &[u8], ctx: &str| {
        let dng = decode_dng(dng_bytes, &budget).unwrap_or_else(|e| panic!("{ctx}: decode {e}"));
        let params = DevelopParams::from_dng_metadata(&dng.metadata, None).unwrap();
        let (exp_spec, exp_caps, exp_bytes) = develop_raw(&dng.mosaic, &params, &budget).unwrap();
        let (got_spec, got_caps, got_bytes) =
            decode_and_develop_dng(dng_bytes, None, &budget, false)
                .unwrap_or_else(|e| panic!("{ctx}: stream safe {e}"));
        assert_eq!(got_spec, exp_spec, "{ctx}: spec");
        assert_eq!(got_caps, exp_caps, "{ctx}: caps");
        assert_eq!(got_bytes, exp_bytes, "{ctx}: safe bytes not bit-exact");

        let (simd_spec, simd_caps, simd_bytes) =
            decode_and_develop_dng(dng_bytes, None, &budget, true)
                .unwrap_or_else(|e| panic!("{ctx}: stream simd {e}"));
        assert_eq!(simd_spec, exp_spec, "{ctx}: simd spec");
        assert_eq!(simd_caps, exp_caps, "{ctx}: simd caps");
        assert_rgba_close(
            &bytes_to_rgba_f32(&simd_bytes),
            &bytes_to_rgba_f32(&exp_bytes),
            2e-6,
            ctx,
        );

        let mut bilin = params;
        bilin.algorithm = DemosaicAlgorithm::Bilinear;
        bilin.clamp_output = false;
        let (_, _, exp_b) = develop_raw(&dng.mosaic, &bilin, &budget).unwrap();
        let (_, _, got_b) =
            decode_and_develop_dng(dng_bytes, Some(&bilin), &budget, false).unwrap();
        assert_eq!(got_b, exp_b, "{ctx}: bilinear unclamped not bit-exact");
    };

    // Uncompressed across all depths, endianness, odd widths, multi-strip, tiled, and ActiveArea.
    for (depth, mask) in [
        (BitDepth::B8, 0x00FFu16),
        (BitDepth::B10, 0x03FF),
        (BitDepth::B12, 0x0FFF),
        (BitDepth::B14, 0x3FFF),
        (BitDepth::B16, 0xFFFF),
    ] {
        for endianness in [DngEndianness::Little, DngEndianness::Big] {
            let (w, h) = (35, 13);
            let samples = lcg_samples((w * h) as usize, mask, 0x1000 + u64::from(mask));
            let mosaic = RawMosaicBuffer::new(w, h, CfaPattern::Grbg, depth, samples).unwrap();
            let mut meta = DngMetadata::from_mosaic(&mosaic).unwrap();
            meta.as_shot_neutral = Some([0.62, 1.0, 0.78]);
            meta.color_matrix_1 = Some([[0.9, -0.2, -0.1], [-0.3, 1.15, 0.15], [-0.05, 0.15, 0.7]]);
            meta.active_area = Some([1, 3, 12, 34]);
            let opts = DngWriteOptions {
                endianness,
                compression: DngCompression::Uncompressed,
                rows_per_strip: Some(4),
                ..DngWriteOptions::default()
            };
            let bytes = encode_dng(&mosaic, &meta, &opts).unwrap();
            check_case(&bytes, &format!("uncomp {depth:?} {endianness:?} strip+aa"));
            // Truncated uncompressed payload must be rejected.
            assert!(
                decode_and_develop_dng(&bytes[..bytes.len() - 3], None, &budget, false).is_err()
            );
        }
    }

    // Tiled uncompressed & Deflate fallback paths.
    let samples = lcg_samples(36 * 14, 0x3FFF, 0x2026);
    let mosaic = RawMosaicBuffer::new(36, 14, CfaPattern::Bggr, BitDepth::B14, samples).unwrap();
    let mut meta = DngMetadata::from_mosaic(&mosaic).unwrap();
    meta.as_shot_neutral = Some([0.58, 1.0, 0.74]);
    meta.active_area = Some([2, 1, 13, 35]);
    for (compression, tile_size, label) in [
        (DngCompression::Uncompressed, Some((16, 8)), "uncomp tiled"),
        (DngCompression::Deflate, None, "deflate strip"),
    ] {
        let opts = DngWriteOptions {
            compression,
            tile_size,
            ..DngWriteOptions::default()
        };
        let bytes = encode_dng(&mosaic, &meta, &opts).unwrap();
        check_case(&bytes, label);
    }

    // LJPEG: 1-comp & 2-comp, all predictors 1..=7, Pt, DRI, multi-strip, ActiveArea, plus
    // 16-bit extremes (including delta = 32768 -> ssss = 16 and 0xFFFF runs -> 0xFF00 stuffing).
    let mut s16 = lcg_samples(36 * 12, 0xFFFF, 0x9999);
    s16[0] = 0;
    s16[1] = 32768;
    s16[2] = 65535;
    s16[3] = 32767;
    s16[4] = 0;
    s16[5] = 65535;
    let m16 = RawMosaicBuffer::new(36, 12, CfaPattern::Gbrg, BitDepth::B16, s16).unwrap();
    let mut meta16 = DngMetadata::from_mosaic(&m16).unwrap();
    meta16.as_shot_neutral = Some([0.6, 1.0, 0.8]);
    meta16.active_area = Some([1, 2, 11, 35]);
    for pred in 1..=7u8 {
        for two_comp in [false, true] {
            let opts = DngWriteOptions {
                compression: DngCompression::LosslessJpeg,
                ljpeg_predictor: pred,
                ljpeg_two_component: two_comp,
                ljpeg_point_transform: if pred == 4 { 2 } else { 0 },
                ljpeg_restart_interval: if pred == 7 { 4 } else { 0 },
                rows_per_strip: Some(5),
                ..DngWriteOptions::default()
            };
            let bytes = encode_dng(&m16, &meta16, &opts).unwrap();
            check_case(&bytes, &format!("ljpeg ss={pred} two={two_comp}"));
            if pred == 1 && !two_comp {
                assert!(
                    decode_and_develop_dng(&bytes[..bytes.len() - 4], None, &budget, false)
                        .is_err()
                );
            }
        }
    }
}

#[test]
fn decode_and_develop_dng_streams_under_sub_2x_budget() {
    use libimg_raw::{
        DngCompression, DngMetadata, DngWriteOptions, decode_and_develop_dng, encode_dng,
    };

    let (w, h) = (256u32, 256u32);
    let rgba_bytes = u64::from(w) * u64::from(h) * 16; // 1 MiB
    let samples = lcg_samples((w * h) as usize, 0x0FFF, 0x5eed);
    let mosaic = RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::B12, samples).unwrap();
    let meta = DngMetadata::from_mosaic(&mosaic).unwrap();

    for compression in [DngCompression::Uncompressed, DngCompression::LosslessJpeg] {
        let opts = DngWriteOptions {
            compression,
            ljpeg_two_component: true,
            ..DngWriteOptions::default()
        };
        let bytes = encode_dng(&mosaic, &meta, &opts).unwrap();
        let tight = ResourceBudget {
            max_live_bytes: rgba_bytes + 64 * 1024,
            ..ResourceBudget::default()
        };
        let (_, _, out) = decode_and_develop_dng(&bytes, None, &tight, true)
            .unwrap_or_else(|e| panic!("{compression:?} should stream under tight budget: {e}"));
        assert_eq!(out.len() as u64, rgba_bytes);

        let too_small = ResourceBudget {
            max_live_bytes: rgba_bytes - 1,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            decode_and_develop_dng(&bytes, None, &too_small, false),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }
}

#[test]
fn packed_bayer_unpack_all_formats_and_tail_widths() {
    let budget = ResourceBudget::default();
    let formats = [
        (RawPackFormat::Packed12Be, BitDepth::B12, 0x0FFFu16),
        (RawPackFormat::Packed12Le, BitDepth::B12, 0x0FFF),
        (RawPackFormat::Packed14Be, BitDepth::B14, 0x3FFF),
        (RawPackFormat::Packed14Le, BitDepth::B14, 0x3FFF),
        (
            RawPackFormat::Unpacked16Le { bit_depth: 8 },
            BitDepth::B8,
            0x00FF,
        ),
        (
            RawPackFormat::Unpacked16Le { bit_depth: 14 },
            BitDepth::B14,
            0x3FFF,
        ),
        (
            RawPackFormat::Unpacked16Le { bit_depth: 16 },
            BitDepth::B16,
            0xFFFF,
        ),
        (
            RawPackFormat::Unpacked16Be { bit_depth: 12 },
            BitDepth::B12,
            0x0FFF,
        ),
        (
            RawPackFormat::Unpacked16Be { bit_depth: 16 },
            BitDepth::B16,
            0xFFFF,
        ),
    ];
    for (pack, depth, mask) in formats {
        for w in [1u32, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33] {
            let h = 3u32;
            let samples = lcg_samples((w * h) as usize, mask, 0x7700 + u64::from(w));
            let mosaic =
                RawMosaicBuffer::new(w, h, CfaPattern::Rggb, depth, samples.clone()).unwrap();
            let tight = pack_raw_bayer(&mosaic, pack).unwrap();
            let tight_row = tight.len() / (h as usize);
            let stride = tight_row + 5;
            let mut padded = vec![0xA5u8; stride * (h as usize)];
            for y in 0..(h as usize) {
                padded[y * stride..y * stride + tight_row]
                    .copy_from_slice(&tight[y * tight_row..(y + 1) * tight_row]);
            }
            let got = unpack_raw_bayer(
                &padded,
                RawUnpackParams {
                    width: w,
                    height: h,
                    pattern: CfaPattern::Rggb,
                    pack,
                    row_stride_bytes: Some(stride),
                },
                &budget,
            )
            .unwrap();
            assert_eq!(got.samples, samples, "{pack:?} w={w}");
        }
    }
}
