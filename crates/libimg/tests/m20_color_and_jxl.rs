//! Integration tests for M20 color science (AMaZE, DualRcdAmaze, X-Trans Markesteijn,
//! Guided highlight recovery, Sigmoid tone-map roll-off, hot-pixel suppression,
//! lateral CA/defringe, dual-illuminant Adobe DCP E2E) and native clean-room JPEG XL.

use libimg::core::{BitDepth, CfaPattern, ImgError, ResourceBudget};
use libimg::ops::{
    ToneMapRolloffCurve, ToneMapRolloffParams, apply_tone_map_rolloff_rgba_f32,
    eval_tone_map_rolloff,
};
use libimg::raw::{
    CfaChannel, DefringeParams, DemosaicAlgorithm, DevelopParams, DngCameraProfile,
    HighlightRecoveryMode, HighlightRecoveryParams, HotPixelParams, HsvLut, HsvLutEncoding,
    ProfileToneCurve, RawMosaicBuffer, XTransPattern, defringe_rgba_f32, demosaic_bayer,
    demosaic_bayer_with_simd, demosaic_xtrans, develop_raw_pixels_with_simd,
    recover_highlights_rgba_f32_with_budget, suppress_hot_pixels_cfa,
};

fn bayer_channel(pat: CfaPattern, x: u32, y: u32) -> usize {
    match (pat, y & 1, x & 1) {
        (CfaPattern::Rggb, 0, 0)
        | (CfaPattern::Grbg, 0, 1)
        | (CfaPattern::Gbrg, 1, 0)
        | (CfaPattern::Bggr, 1, 1) => 0,
        (CfaPattern::Rggb, 1, 1)
        | (CfaPattern::Grbg, 1, 0)
        | (CfaPattern::Gbrg, 0, 1)
        | (CfaPattern::Bggr, 0, 0) => 2,
        _ => 1,
    }
}

fn synth_chart_rgb(w: u32, h: u32, x: u32, y: u32) -> [f32; 3] {
    let fx = x as f32 / w as f32;
    let fy = y as f32 / h as f32;
    // Left half: sharp horizontal & vertical stripes (aliasing/zipper stress);
    // right half: smooth radial zone plate + gentle color gradient.
    if x < w / 2 {
        let stripe = if y < h / 2 {
            if (x / 2).is_multiple_of(2) {
                0.85
            } else {
                0.15
            }
        } else if (y / 2).is_multiple_of(2) {
            0.85
        } else {
            0.15
        };
        [stripe, stripe, stripe]
    } else {
        let dx = (fx - 0.75) * 2.0;
        let dy = (fy - 0.5) * 2.0;
        let r2 = dx * dx + dy * dy;
        let zp = 0.5 + 0.35 * (r2 * 45.0).cos();
        [
            (zp * (0.9 + 0.1 * fx)).clamp(0.0, 1.0),
            zp.clamp(0.0, 1.0),
            (zp * (0.9 + 0.1 * fy)).clamp(0.0, 1.0),
        ]
    }
}

fn psnr_interior(w: u32, h: u32, margin: u32, got: &[[f32; 4]]) -> f64 {
    let mut mse = 0.0f64;
    let mut n = 0u64;
    for y in margin..h - margin {
        for x in margin..w - margin {
            let gt = synth_chart_rgb(w, h, x, y);
            let px = got[(y * w + x) as usize];
            for c in 0..3 {
                let d = f64::from(px[c] - gt[c]);
                mse += d * d;
                n += 1;
            }
        }
    }
    mse /= n as f64;
    if mse <= 1e-12 {
        120.0
    } else {
        -10.0 * mse.log10()
    }
}

fn make_bayer_mosaic(
    w: u32,
    h: u32,
    pat: CfaPattern,
    mut f: impl FnMut(u32, u32) -> [f32; 3],
) -> RawMosaicBuffer {
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let rgb = f(x, y);
            let c = bayer_channel(pat, x, y);
            samples.push((rgb[c].clamp(0.0, 1.0) * 16383.0).round() as u16);
        }
    }
    RawMosaicBuffer::new(w, h, pat, BitDepth::new(14).unwrap(), samples).unwrap()
}

fn make_xtrans_mosaic(w: u32, h: u32, mut f: impl FnMut(u32, u32) -> [f32; 3]) -> RawMosaicBuffer {
    let probe = RawMosaicBuffer::new(
        w,
        h,
        CfaPattern::XTrans6x6,
        BitDepth::new(14).unwrap(),
        vec![0u16; (w * h) as usize],
    )
    .unwrap();
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let c = match probe.channel_at(x, y).unwrap() {
                CfaChannel::Red => 0,
                CfaChannel::GreenOnRedRow | CfaChannel::GreenOnBlueRow => 1,
                CfaChannel::Blue => 2,
            };
            samples.push((f(x, y)[c].clamp(0.0, 1.0) * 16383.0).round() as u16);
        }
    }
    RawMosaicBuffer::new(
        w,
        h,
        CfaPattern::XTrans6x6,
        BitDepth::new(14).unwrap(),
        samples,
    )
    .unwrap()
}

#[test]
fn bayer_amaze_and_dual_rcd_amaze_quality_phases_and_simd_parity() {
    let budget = ResourceBudget::default();
    let (w, h) = (64, 64);
    for pat in [
        CfaPattern::Rggb,
        CfaPattern::Grbg,
        CfaPattern::Gbrg,
        CfaPattern::Bggr,
    ] {
        // Constant color must reconstruct accurately across all 4 Bayer phases.
        let flat = make_bayer_mosaic(24, 24, pat, |_, _| [0.25, 0.5, 0.75]);
        for algo in [
            DemosaicAlgorithm::Rcd,
            DemosaicAlgorithm::Amaze,
            DemosaicAlgorithm::DualRcdAmaze,
        ] {
            let out = demosaic_bayer(&flat, algo, &budget).unwrap();
            for y in 4..20 {
                for x in 4..20 {
                    let p = out[(y * 24 + x) as usize];
                    assert!((p[0] - 0.25).abs() < 2e-3, "{pat:?} {algo:?} R={}", p[0]);
                    assert!((p[1] - 0.5).abs() < 2e-3, "{pat:?} {algo:?} G={}", p[1]);
                    assert!((p[2] - 0.75).abs() < 2e-3, "{pat:?} {algo:?} B={}", p[2]);
                    assert_eq!(p[3], 1.0);
                }
            }
        }

        // Resolution/zipper chart: AMaZE and DualRcdAmaze beat Bilinear and match SIMD.
        let chart = make_bayer_mosaic(w, h, pat, |x, y| synth_chart_rgb(w, h, x, y));
        let bil = demosaic_bayer(&chart, DemosaicAlgorithm::Bilinear, &budget).unwrap();
        let p_bil = psnr_interior(w, h, 8, &bil);
        for algo in [
            DemosaicAlgorithm::Rcd,
            DemosaicAlgorithm::Amaze,
            DemosaicAlgorithm::DualRcdAmaze,
        ] {
            let scalar = demosaic_bayer_with_simd(&chart, algo, &budget, false).unwrap();
            let simd = demosaic_bayer_with_simd(&chart, algo, &budget, true).unwrap();
            assert_eq!(scalar.len(), simd.len());
            for (i, (a, b)) in scalar.iter().zip(&simd).enumerate() {
                for c in 0..4 {
                    assert!(a[c].is_finite() && b[c].is_finite());
                    assert_eq!(
                        a[c].to_bits(),
                        b[c].to_bits(),
                        "{pat:?} {algo:?} px={i} c={c}: {} vs {}",
                        a[c],
                        b[c]
                    );
                }
            }
            let p = psnr_interior(w, h, 8, &scalar);
            assert!(
                p > p_bil + 3.0,
                "{pat:?} {algo:?} PSNR {p:.2} dB should beat Bilinear {p_bil:.2} dB"
            );
        }
    }

    // Tiny/odd dimensions and strict budget rejection.
    for (tw, th) in [(1, 1), (2, 2), (3, 5), (7, 3), (11, 9)] {
        let m = make_bayer_mosaic(tw, th, CfaPattern::Rggb, |x, y| {
            [0.2 + 0.05 * x as f32, 0.4 + 0.03 * y as f32, 0.6]
        });
        for algo in [DemosaicAlgorithm::Amaze, DemosaicAlgorithm::DualRcdAmaze] {
            let out = demosaic_bayer(&m, algo, &budget).unwrap();
            assert_eq!(out.len(), (tw * th) as usize);
            assert!(out.iter().flatten().all(|v| v.is_finite()));
        }
    }
    let tight = ResourceBudget {
        max_live_bytes: 256,
        ..ResourceBudget::default()
    };
    let chart = make_bayer_mosaic(32, 32, CfaPattern::Rggb, |_, _| [0.5, 0.5, 0.5]);
    for algo in [DemosaicAlgorithm::Amaze, DemosaicAlgorithm::DualRcdAmaze] {
        assert!(matches!(
            demosaic_bayer(&chart, algo, &tight),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }
}

#[test]
fn xtrans_markesteijn_quality_tiny_and_budget() {
    let budget = ResourceBudget::default();
    let flat = make_xtrans_mosaic(30, 30, |_, _| [0.3, 0.6, 0.45]);
    let out = demosaic_xtrans(&flat, DemosaicAlgorithm::XTransMarkesteijn, &budget).unwrap();
    for y in 6..24 {
        for x in 6..24 {
            let p = out[(y * 30 + x) as usize];
            assert!((p[0] - 0.3).abs() < 2e-3, "R={}", p[0]);
            assert!((p[1] - 0.6).abs() < 2e-3, "G={}", p[1]);
            assert!((p[2] - 0.45).abs() < 2e-3, "B={}", p[2]);
            assert_eq!(p[3], 1.0);
        }
    }

    let (w, h) = (72, 72);
    let chart = make_xtrans_mosaic(w, h, |x, y| synth_chart_rgb(w, h, x, y));
    let bil = demosaic_xtrans(&chart, DemosaicAlgorithm::XTransBilinear, &budget).unwrap();
    let mk = demosaic_xtrans(&chart, DemosaicAlgorithm::XTransMarkesteijn, &budget).unwrap();
    assert!(mk.iter().flatten().all(|v| v.is_finite()));
    let p_bil = psnr_interior(w, h, 8, &bil);
    let p_mk = psnr_interior(w, h, 8, &mk);
    assert!(
        p_mk > p_bil + 2.0,
        "XTransMarkesteijn {p_mk:.2} dB should beat XTransBilinear {p_bil:.2} dB"
    );

    for (tw, th) in [(1, 1), (3, 3), (6, 6), (7, 11)] {
        let m = make_xtrans_mosaic(tw, th, |_, _| [0.4, 0.5, 0.6]);
        let r = demosaic_xtrans(&m, DemosaicAlgorithm::XTransMarkesteijn, &budget).unwrap();
        assert_eq!(r.len(), (tw * th) as usize);
        assert!(r.iter().flatten().all(|v| v.is_finite()));
    }

    let tight = ResourceBudget {
        max_live_bytes: 256,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        demosaic_xtrans(&chart, DemosaicAlgorithm::XTransMarkesteijn, &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

#[test]
fn guided_highlight_recovery_prevents_magenta_and_sanitizes_nonfinite() {
    let budget = ResourceBudget::default();
    let (w, h) = (32u32, 32u32);
    // Neutral cloud with WB gains [2.0, 1.0, 1.6]: green clips at 1.0 while R/B reach 1.5
    // (raw magenta cast R=1.5, G=1.0, B=1.5 in the clipped center, surrounded by neutral 0.8).
    let wb = [2.0, 1.0, 1.6];
    let mut px = vec![[0.8, 0.8, 0.8, 1.0]; (w * h) as usize];
    for y in 12..20 {
        for x in 12..20 {
            let l = if x < 16 { 1.35 } else { 1.50 };
            px[(y * w + x) as usize] = [l, 1.0, l, 1.0];
        }
    }
    let params = HighlightRecoveryParams {
        mode: HighlightRecoveryMode::Guided,
        threshold: 0.99,
        strength: 1.0,
    };
    recover_highlights_rgba_f32_with_budget(w, h, &mut px, wb, params, &budget).unwrap();
    let left = px[(16 * w + 14) as usize];
    let right = px[(16 * w + 17) as usize];
    assert!(
        left[1] > 1.2 && (left[0] - left[1]).abs() < 0.2,
        "expected recovered neutral green (no magenta), got {left:?}"
    );
    assert!(
        right[1] > left[1],
        "expected guided structure preservation: left={left:?} right={right:?}"
    );
    // Unclipped border stays untouched.
    assert_eq!(px[0], [0.8, 0.8, 0.8, 1.0]);

    // Non-finite inputs must not propagate NaN/Inf.
    let mut dirty = vec![[0.5, 0.5, 0.5, 1.0]; 16];
    dirty[5] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
    recover_highlights_rgba_f32_with_budget(4, 4, &mut dirty, wb, params, &budget).unwrap();
    assert!(dirty.iter().flatten().all(|v| v.is_finite()));

    // Tight budget rejects cleanly.
    let tight = ResourceBudget {
        max_live_bytes: 64,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        recover_highlights_rgba_f32_with_budget(w, h, &mut px, wb, params, &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

#[test]
fn sigmoid_tonemap_monotonic_bounded_hue_preserving_and_finite() {
    let params = ToneMapRolloffParams {
        curve: ToneMapRolloffCurve::Sigmoid,
        ..ToneMapRolloffParams::default()
    };
    let mut prev = -1.0f32;
    for &x in &[0.0, 0.01, 0.05, 0.18, 0.5, 1.0, 2.0, 8.0, 64.0, 1000.0] {
        let out = eval_tone_map_rolloff(params, [x, x, x, 1.0]);
        assert!(out[0].is_finite() && (0.0..=1.0).contains(&out[0]));
        assert!((out[0] - out[1]).abs() < 1e-6 && (out[1] - out[2]).abs() < 1e-6);
        assert!(out[0] >= prev, "non-monotonic at {x}: {} < {prev}", out[0]);
        prev = out[0];
    }
    // Channel ordering (hue) preserved on bright saturated orange (R > G > B).
    let orange = eval_tone_map_rolloff(params, [4.0, 1.2, 0.2, 1.0]);
    assert!(orange[0] > orange[1] && orange[1] > orange[2], "{orange:?}");
    let mut buf = [
        [f32::NAN, f32::INFINITY, -1.0, 0.75],
        [0.18, 0.18, 0.18, 1.0],
    ];
    apply_tone_map_rolloff_rgba_f32(2, 1, &mut buf, params).unwrap();
    assert!(buf.iter().flatten().all(|v| v.is_finite()));
    assert_eq!(buf[0][3], 0.75);
}

#[test]
fn hot_pixel_and_defringe_suppress_artifacts_and_validate() {
    let budget = ResourceBudget::default();
    let (w, h) = (16u32, 16u32);
    let mut plane = vec![0.3f32; (w * h) as usize];
    plane[(8 * w + 8) as usize] = 1.0; // hot pixel
    plane[(6 * w + 6) as usize] = 0.0; // dead pixel
    plane[(4 * w + 4) as usize] = f32::NAN;
    let hp = HotPixelParams {
        threshold: 0.15,
        strength: 1.0,
        suppress_dead: true,
    };
    suppress_hot_pixels_cfa(w, h, CfaPattern::Rggb, None, &mut plane, hp, &budget).unwrap();
    assert!((plane[(8 * w + 8) as usize] - 0.3).abs() < 0.05);
    assert!((plane[(6 * w + 6) as usize] - 0.3).abs() < 0.05);
    assert!(plane.iter().all(|v| v.is_finite()));

    // X-Trans hot pixel path.
    let mut xplane = vec![0.4f32; (w * h) as usize];
    xplane[(8 * w + 8) as usize] = 1.0;
    suppress_hot_pixels_cfa(
        w,
        h,
        CfaPattern::XTrans6x6,
        Some(&XTransPattern::STANDARD),
        &mut xplane,
        hp,
        &budget,
    )
    .unwrap();
    assert!((xplane[(8 * w + 8) as usize] - 0.4).abs() < 0.05);

    // Purple fringe along a sharp dark-to-bright vertical edge.
    let mut img = vec![[0.05, 0.05, 0.05, 1.0]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            img[(y * w + x) as usize] = if x < 8 {
                [0.05, 0.05, 0.05, 1.0]
            } else if x == 8 {
                [0.65, 0.15, 0.70, 1.0] // purple fringe
            } else {
                [0.95, 0.95, 0.95, 1.0]
            };
        }
    }
    let before = img[(8 * w + 8) as usize];
    let before_purple = 0.5 * (before[0] + before[2]) - before[1];
    let df = DefringeParams {
        strength: 1.0,
        edge_threshold: 0.1,
        lateral_ca_red: 0.0,
        lateral_ca_blue: 0.0,
        auto_lateral_ca: false,
    };
    defringe_rgba_f32(w, h, &mut img, df, &budget).unwrap();
    let after = img[(8 * w + 8) as usize];
    let after_purple = 0.5 * (after[0] + after[2]) - after[1];
    assert!(
        after_purple < before_purple * 0.7,
        "purple fringe not reduced: {before_purple} -> {after_purple} ({after:?})"
    );

    // Invalid params rejected.
    assert!(
        HotPixelParams {
            threshold: f32::NAN,
            ..HotPixelParams::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        DefringeParams {
            strength: -0.1,
            ..DefringeParams::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        DefringeParams {
            lateral_ca_red: f32::INFINITY,
            ..DefringeParams::default()
        }
        .validate()
        .is_err()
    );
}

#[test]
fn dual_illuminant_dcp_full_pipeline_end_to_end() {
    let budget = ResourceBudget::default();
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // Distinct StdA (17) and D65 (21) ForwardMatrix/CameraCalibration/HueSatMap + LookTable + ToneCurve.
    let fm1 = [
        [0.50, 0.32, 0.1442],
        [0.24, 0.68, 0.08],
        [0.02, 0.10, 0.7051],
    ];
    let fm2 = [
        [0.4360, 0.3851, 0.1431],
        [0.2225, 0.7169, 0.0606],
        [0.0139, 0.0971, 0.7141],
    ];
    let make_lut = |hue_shift: f32, sat_scale: f32, val_scale: f32| HsvLut {
        hue_divs: 6,
        sat_divs: 2,
        val_divs: 1,
        encoding: HsvLutEncoding::Linear,
        data: vec![[hue_shift, sat_scale, val_scale]; 12],
    };
    let mut dcp = DngCameraProfile {
        name: Some("Synthetic Dual".to_owned()),
        calibration_illuminant1: 17,       // StdA
        calibration_illuminant2: Some(21), // D65
        color_matrix_1: id,
        color_matrix_2: Some(id),
        camera_calibration_1: Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        camera_calibration_2: Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        forward_matrix_1: Some(fm1),
        forward_matrix_2: Some(fm2),
        baseline_exposure: 0.0,
        hue_sat_map_1: Some(make_lut(0.0, 1.0, 1.0)),
        hue_sat_map_2: Some(make_lut(0.0, 1.0, 1.0)),
        look_table: Some(make_lut(0.0, 1.0, 1.0)),
        tone_curve: Some(ProfileToneCurve::new(vec![[0.0, 0.0], [1.0, 1.0]]).unwrap()),
        ..DngCameraProfile::default()
    };

    let neutral_d65 = [0.95047, 1.0, 1.08883];
    let neutral_stda = [1.0985, 1.0, 0.35585];
    let neutral_mid = [1.02, 1.0, 0.72];

    let mosaic_neutral = make_bayer_mosaic(16, 16, CfaPattern::Rggb, |_, _| {
        [0.4 * neutral_d65[0], 0.4, 0.4 * neutral_d65[2]]
    });
    let mut p = DevelopParams::from_mosaic(&mosaic_neutral);
    p.as_shot_neutral = neutral_d65;
    p.smart_raw.dcp_profile = Some(Box::new(dcp.clone()));
    p.smart_raw.apply_profile_tone_curve = true;
    let out_n = develop_raw_pixels_with_simd(&mosaic_neutral, &p, &budget, false).unwrap();
    let c = out_n[8 * 16 + 8];
    // D65 neutral with D50-mapped ForwardMatrix2 (rows sum to D50) maps to neutral gray.
    assert!(
        (c[0] - c[1]).abs() < 0.01 && (c[1] - c[2]).abs() < 0.01,
        "{c:?}"
    );

    // Saturated patch shifts monotonically between StdA and D65 via dual-illuminant interpolation.
    let patch = make_bayer_mosaic(16, 16, CfaPattern::Rggb, |_, _| [0.6, 0.3, 0.2]);
    let run = |prof: &DngCameraProfile, wb: [f32; 3]| -> [f32; 4] {
        let mut dp = DevelopParams::from_mosaic(&patch);
        dp.as_shot_neutral = wb;
        dp.smart_raw.dcp_profile = Some(Box::new(prof.clone()));
        dp.smart_raw.apply_profile_tone_curve = true;
        develop_raw_pixels_with_simd(&patch, &dp, &budget, false).unwrap()[8 * 16 + 8]
    };
    let r_a = run(&dcp, neutral_stda);
    let r_m = run(&dcp, neutral_mid);
    let r_d = run(&dcp, neutral_d65);
    assert!(r_a.iter().chain(&r_m).chain(&r_d).all(|v| v.is_finite()));
    assert!((r_a[0] - r_d[0]).abs() > 0.01);

    // CameraCalibration2 (off-diagonal; pure diagonal cancels in FM * D * CC^-1 per DNG §6),
    // HueSatMap2, LookTable, and ProfileToneCurve each take observable effect.
    let base = r_d;
    dcp.camera_calibration_2 = Some([[1.0, 0.15, 0.0], [0.0, 1.0, 0.0], [0.0, -0.05, 1.0]]);
    let with_cal = run(&dcp, neutral_d65);
    assert!(
        (with_cal[0] - base[0]).abs() > 0.01,
        "{base:?} vs {with_cal:?}"
    );
    dcp.hue_sat_map_2 = Some(make_lut(12.0, 1.25, 1.0));
    let with_hsm = run(&dcp, neutral_d65);
    assert!(
        (with_hsm[1] - with_cal[1]).abs() > 0.005,
        "{with_cal:?} vs {with_hsm:?}"
    );
    dcp.look_table = Some(make_lut(0.0, 0.7, 1.1));
    let with_look = run(&dcp, neutral_d65);
    assert!(
        (with_look[2] - with_hsm[2]).abs() > 0.05,
        "{with_hsm:?} vs {with_look:?}"
    );
    dcp.tone_curve = Some(
        ProfileToneCurve::new(vec![[0.0, 0.0], [0.25, 0.12], [0.75, 0.90], [1.0, 1.0]]).unwrap(),
    );
    let with_tc = run(&dcp, neutral_d65);
    assert!(
        (with_tc[1] - with_look[1]).abs() > 0.01,
        "{with_look:?} vs {with_tc:?}"
    );
}

#[cfg(feature = "jxl")]
mod jxl_tests {
    use std::sync::Arc;

    use super::*;
    use libimg::codec::{CodecFormat, ContainerKind, decode_auto, encode_format};
    use libimg::core::{ChannelLayout, ImageSpec, Orientation, PixelFormat, SampleType};
    use libimg::{ImgContext, decode_jxl, encode_jxl, encode_jxl_with_budget};

    fn from_hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn fnv1a_le(data: &[u8], is_u16: bool) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        if is_u16 {
            for &ch in data.as_chunks::<2>().0 {
                let v = u16::from_ne_bytes(ch);
                for b in v.to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        } else {
            for &b in data {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    fn push_box(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&((payload.len() + 8) as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
    }

    #[test]
    fn jxl_roundtrip_all_layouts_depths_and_multigroup() {
        let budget = ResourceBudget::default();
        let formats = [
            PixelFormat::GRAY8,
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U8,
                BitDepth::B8,
                false,
            )
            .unwrap(),
            PixelFormat::RGB8,
            PixelFormat::RGBA8,
            PixelFormat::GRAY16,
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U16,
                BitDepth::B16,
                false,
            )
            .unwrap(),
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap(),
            PixelFormat::RGBA16,
        ];
        for pf in formats {
            for (w, h) in [(1u32, 1), (1, 7), (7, 1), (17, 13), (257, 19)] {
                let spec = ImageSpec::new(w, h, pf).unwrap();
                let n = spec.buffer_bytes().unwrap();
                let data: Vec<u8> = (0..n)
                    .map(|i| ((i.wrapping_mul(73).wrapping_add(i >> 3)) & 0xFF) as u8)
                    .collect();
                let jxl = encode_jxl(&spec, &data).unwrap();
                let (fmt, dec) = decode_auto(&jxl, &budget).unwrap();
                assert_eq!(fmt, CodecFormat::Jxl);
                assert_eq!(dec.dimensions(), (w, h));
                assert_eq!(dec.spec.format, pf);
                assert_eq!(dec.data, data, "{pf:?} {w}x{h}");
            }
        }
        // 300x300 multi-group RGBA8 through ImgContext & encode_format.
        let mut spec = ImageSpec::new(300, 300, PixelFormat::RGBA8).unwrap();
        spec.orientation = Some(Orientation::Rotate90);
        let data: Vec<u8> = (0..300 * 300 * 4)
            .map(|i| ((i * 19 + (i / 1200) * 7) & 0xFF) as u8)
            .collect();
        let jxl = encode_jxl_with_budget(&spec, &data, &budget).unwrap();
        let ctx = ImgContext::new(budget.clone()).unwrap();
        let dec = ctx.decode_bytes(&jxl).unwrap();
        assert_eq!(dec.spec.orientation, Some(Orientation::Rotate90));
        assert_eq!(dec.data, data);
        let re = encode_format(&dec, CodecFormat::Jxl).unwrap();
        assert_eq!(decode_jxl(&re, &budget).unwrap().data, data);
    }

    #[test]
    fn jxl_cjxl_oracle_vectors_and_vardct_fail_closed() {
        let budget = ResourceBudget::default();
        // Synthetic bitstreams produced by cjxl v0.11.2 -d 0; FNV-1a verified against djxl v0.11.2.
        let cases: [(&str, u32, u32, bool, bool, u64, &str); 6] = [
            (
                "rgb8_1x1_flat_e7",
                1,
                1,
                false,
                false,
                0x1c50_9d18_0176_623d,
                "ff0a001010090804010034004b188b15c249d6e5019c28b614",
            ),
            (
                "gray16_31x19_grad_e7_jxll_jxlc",
                31,
                19,
                true,
                false,
                0x45c5_26ea_2db9_8732,
                "0000000c4a584c200d0a870a00000014667479706a786c20000000006a786c20000000096a786c6c0a0000005e6a786c63ff0a90003ce007286e040804010018014b2834167e370a12124a0a228a6c80d71612c205e0038000e71180482288248248228824824822882482482288248248228824824822882482482288248248a2e12db667b079",
            ),
            (
                "rgb8_64x48_pal_e7",
                64,
                48,
                false,
                false,
                0xe911_2763_d12c_f445,
                "ff0acb402408040100b4024b2831dd8cbdf1a6db8c1e4c0f536c14141414141414141ede141ebe14141c91061606400111858802f5e5ddc518e7561001eaa81883a866275c63548cc121c5a8d5c4708140001c2904000e27fcfb01a8548d8407ee1cdb7e7f01933feaafedec172cf7cf9291c0bf1fc8d54376c229793038f1b8ba4fe806e08490d4e6e1390f2b0ce02ba1ffd9513e5a98959aec8600078dbb82da81bc2d66fd6fc0a146128435386b3b287313fc6f100278",
            ),
            (
                "rgba8_64x48_pal_e7",
                64,
                48,
                false,
                false,
                0xdcd2_72ff_1f86_6cb9,
                "ff0acbc04a081010000c034b2831dd8cbd697e305250d86eeccd560a1b0585898282828282239a58b9125180824204dc1ba363630c0e29161b1c638c883178500c528c529454d44cdec58f93d5d8d01883b5630c9edb282e2008009054000030927f8f84a2a280717a800a11fd09ff3f02ce2f21c30f7ff083df639afb2f10d0f21f10f49f0202d142a0effcdd8a26c78214a814cdaf5455b48286b428ad9863bdeb0205678d9bfdb0ddacd663c95a3ffccce3a83ee85a9405bbbc54e56d78685754aac64ee0a87be715f0c6d801",
            ),
            (
                "rgb8_32x24_jxlp_exif_e5",
                32,
                24,
                false,
                true,
                0x6fe2_1b3e_e4c4_5901,
                "0000000c4a584c200d0a870a00000014667479706a786c20000000006a786c20000000116a786c7000000000ff0ac5402400000026457869660000000049492a0008000000010012010300010000000100000000000000000000b46a786c70800000010804010088024b2831dd8cf5c1779083b5c2a0242e242414141cd15840040a0ad1c269e9081b888d3971e20f0622e2e110838118c6b0c3460040801060002091d268eac0b66ddb366edbb66d94dc030001100008800040000440008364cc349a3759cdf801d5072999be2c0def3af81fcbffffffffff3fa2bfdea3dcffb0e42805989c0f907f98ebe5c2b2a09387df112b59fb2e2002e54e869820a3a9a9201c214fc87642713006",
            ),
            (
                "rgb8_64x48_squeeze_e7",
                64,
                48,
                false,
                false,
                0xfc2f_2bfd_166d_0fa2,
                "ff0acb402408ac02010000070000000000004b3840d9363b8965d625d033ebe6739dae1e9009401d1d24000000a012002a5484bbb7e4b418ee01044044211231522c180431f38ba918a5a4c718636c6c74440c6318bd22c6a030c660e04d27fc9c50022f5b275cb821c618c3188311ae04000808010c10843740e8bc8a0c500cc20c7bb82074b928130e4439893938ebfdd3cbdc034371284cb5bf134d15a6711fcc0cc750d9612eb79be8fd018201b1683c24144b66d3f98848a6d4aa0593d16eb99d0f282c1e934c27545abd66b95ef0b87c56b3ddf1791dafe7ffa57731a8056541bb038f7e63892c2e1cc3455071c1a121b97444a8d60cd71b229dd3ac779c76d3f37f80ffb240c8802006a97a3ee6008130509539bd75a190a1b2070a8946a492e9844a2a97cca6f3098d4aa7d4aaf58acd6ab7dcaeffcb26b6d9b1e63605b9d9b1e66e06bad9b1eeb6e7bed976acb1e6bea161deb1e63eaa99d9b1e6f61ec05f3c717777ce39f923eccebbf379678ef38ed7951e90d8f7f41702f6e71095db8e6d3a1ed713db440d1d0876324f5575680702f5ab80beae7e95fc24ee744d046b5746bd6aa68f168806511661d0f5440e6001fc2014e2f90d2597e37b74318a1eaf5d806bcd3b1fffbebeb8d923cb02",
            ),
        ];
        for (name, w, h, is_u16, has_exif, expected_fnv, hex) in cases {
            let bytes = from_hex(hex);
            let dec = decode_jxl(&bytes, &budget).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(dec.dimensions(), (w, h), "{name}");
            assert_eq!(dec.spec.exif.is_some(), has_exif, "{name}");
            assert_eq!(fnv1a_le(&dec.data, is_u16), expected_fnv, "{name}");
        }

        // VarDCT (cjxl -d 1.0) decodes natively (8x8 RGB8, exact match vs djxl v0.11.2 PFM).
        let vardct = from_hex(
            "ff0a410600130801004c02671328010050a132cab8c1cbb99e2f3f74584cdbb8ced056db1696248a8c639374028724b10a6c5c201b0300003327b8019a0a299004c076cb4ac778658cc75b16f8ffbeb406e181f07f2de0a992eee17ccdf650043c99ce8e80d7bf69e18d569faed4a3e2ff95d275f8117f202ffc5c466cfda8ea849762c09aeb3dfb5d78cdb33b938054589edf72d7c37442ee640e00205b",
        );
        let vdec = decode_jxl(&vardct, &budget).expect("native VarDCT decode");
        assert_eq!(vdec.dimensions(), (8, 8));
        assert_eq!(vdec.spec.format, PixelFormat::RGB8);
        assert_eq!(fnv1a_le(&vdec.data, false), 0xe76b_1979_52ac_8a3f);
    }

    #[test]
    fn jxl_container_jxlp_exif_colr_and_budget_guards() {
        let budget = ResourceBudget::default();
        let spec = ImageSpec::new(16, 12, PixelFormat::RGB8).unwrap();
        let data: Vec<u8> = (0..16 * 12 * 3).map(|i| (i * 11 % 251) as u8).collect();
        let bare = encode_jxl(&spec, &data).unwrap();

        // Split bare codestream across 3 jxlp boxes + jxll + Exif + colr(prof).
        let exif_tiff = b"II*\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00";
        let fake_icc = b"FAKE_ICC_PROFILE_PAYLOAD";
        let mut box_buf = Vec::new();
        box_buf.extend_from_slice(&libimg::codec::JXL_CONTAINER_MAGIC);
        push_box(&mut box_buf, b"ftyp", b"jxl \x00\x00\x00\x00jxl ");
        push_box(&mut box_buf, b"jxll", &[5]);
        let mut exif_box = vec![0u8; 4];
        exif_box.extend_from_slice(exif_tiff);
        push_box(&mut box_buf, b"Exif", &exif_box);
        let mut colr_box = b"prof".to_vec();
        colr_box.extend_from_slice(fake_icc);
        push_box(&mut box_buf, b"colr", &colr_box);
        let s1 = bare.len() / 3;
        let s2 = (bare.len() * 2) / 3;
        for (idx, chunk, last) in [
            (0u32, &bare[..s1], false),
            (1u32, &bare[s1..s2], false),
            (2u32, &bare[s2..], true),
        ] {
            let mut p = Vec::with_capacity(4 + chunk.len());
            p.extend_from_slice(&(idx | if last { 0x8000_0000 } else { 0 }).to_be_bytes());
            p.extend_from_slice(chunk);
            push_box(&mut box_buf, b"jxlp", &p);
        }
        assert_eq!(libimg::codec::sniff_container(&box_buf), ContainerKind::Jxl);
        let dec = decode_jxl(&box_buf, &budget).unwrap();
        assert_eq!(dec.data, data);
        assert_eq!(dec.spec.exif.as_deref(), Some(exif_tiff.as_slice()));
        assert_eq!(
            dec.spec.color.icc_profile.as_deref(),
            Some(fake_icc.as_slice())
        );

        // Encode with EXIF wraps in ISOBMFF container and round-trips EXIF.
        let mut spec_exif = spec;
        spec_exif.exif = Some(Arc::from(exif_tiff.as_slice()));
        let enc_exif = encode_jxl(&spec_exif, &data).unwrap();
        assert!(enc_exif.starts_with(&libimg::codec::JXL_CONTAINER_MAGIC));
        let dec_exif = decode_jxl(&enc_exif, &budget).unwrap();
        assert_eq!(dec_exif.data, data);
        assert_eq!(dec_exif.spec.exif.as_deref(), Some(exif_tiff.as_slice()));

        // Budget rejections: max_width, max_pixels, max_live_bytes, max_metadata_bytes.
        let mut b = budget.clone();
        b.max_width = 8;
        assert!(matches!(
            decode_jxl(&bare, &b),
            Err(ImgError::BudgetExceeded { .. })
        ));
        let mut b = budget.clone();
        b.max_pixels = 100;
        assert!(matches!(
            decode_jxl(&bare, &b),
            Err(ImgError::BudgetExceeded { .. })
        ));
        let mut b = budget.clone();
        b.max_live_bytes = 64;
        assert!(matches!(
            decode_jxl(&bare, &b),
            Err(ImgError::BudgetExceeded { .. })
        ));
        let mut b = budget.clone();
        b.max_metadata_bytes = 8;
        assert!(matches!(
            decode_jxl(&box_buf, &b),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }

    #[test]
    fn jxl_rejects_truncated_and_malformed_bitstreams() {
        let budget = ResourceBudget::default();
        let spec = ImageSpec::new(12, 10, PixelFormat::RGBA8).unwrap();
        let data: Vec<u8> = (0..12 * 10 * 4).map(|i| (i * 31) as u8).collect();
        let bare = encode_jxl(&spec, &data).unwrap();
        for cut in 0..bare.len() {
            assert!(decode_jxl(&bare[..cut], &budget).is_err(), "cut={cut}");
        }
        // Single-byte corruptions must never panic.
        for i in 0..bare.len() {
            let mut bad = bare.clone();
            bad[i] ^= 0x5A;
            let _ = decode_jxl(&bad, &budget);
        }
        // Empty jxll box and out-of-order jxlp rejected.
        let mut bad_box = Vec::from(libimg::codec::JXL_CONTAINER_MAGIC);
        push_box(&mut bad_box, b"ftyp", b"jxl \x00\x00\x00\x00jxl ");
        push_box(&mut bad_box, b"jxll", &[]);
        push_box(&mut bad_box, b"jxlc", &bare);
        assert!(decode_jxl(&bad_box, &budget).is_err());

        let mut bad_jxlp = Vec::from(libimg::codec::JXL_CONTAINER_MAGIC);
        push_box(&mut bad_jxlp, b"ftyp", b"jxl \x00\x00\x00\x00jxl ");
        let mut p = vec![0x80, 0, 0, 1]; // index 1 without 0
        p.extend_from_slice(&bare);
        push_box(&mut bad_jxlp, b"jxlp", &p);
        assert!(decode_jxl(&bad_jxlp, &budget).is_err());

        // Unsupported float encode rejected.
        let fspec = ImageSpec::new(2, 2, PixelFormat::RGBA_F32).unwrap();
        assert!(matches!(
            encode_jxl(&fspec, &[0u8; 64]),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    struct TestBits(Vec<bool>);

    impl TestBits {
        fn new() -> Self {
            Self(Vec::new())
        }
        fn bits(&mut self, v: u32, n: u32) {
            for i in 0..n {
                self.0.push(((v >> i) & 1) != 0);
            }
        }
        fn u32_dist(&mut self, v: u32, table: [(u32, u32); 4]) {
            for (sel, (base, nb)) in table.into_iter().enumerate() {
                if v >= base && v - base < (1u32 << nb) {
                    self.bits(sel as u32, 2);
                    self.bits(v - base, nb);
                    return;
                }
            }
            panic!("value {v} out of range for {table:?}");
        }
        fn pad(&mut self) {
            while !self.0.len().is_multiple_of(8) {
                self.0.push(false);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            self.pad();
            self.0
                .as_chunks::<8>()
                .0
                .iter()
                .map(|ch| {
                    ch.iter()
                        .enumerate()
                        .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << i))
                })
                .collect()
        }
    }

    fn write_palette_tr(
        bw: &mut TestBits,
        begin_c: u32,
        num_c: u32,
        nb_colours: u32,
        nb_deltas: u32,
        d_pred: u32,
    ) {
        bw.bits(1, 2); // Palette
        bw.u32_dist(begin_c, [(0, 3), (8, 6), (72, 10), (1096, 13)]);
        bw.u32_dist(num_c, [(1, 0), (3, 0), (4, 0), (1, 13)]);
        bw.u32_dist(nb_colours, [(0, 8), (256, 10), (1280, 12), (5376, 16)]);
        bw.u32_dist(nb_deltas, [(0, 0), (1, 8), (257, 10), (1281, 16)]);
        bw.bits(d_pred, 4);
    }

    fn write_zero_leaf_tree_and_code(bw: &mut TestBits) {
        // 6-ctx MA tree code: single symbol 0 -> 1 leaf (pred=0, off=0, mlog=0, mbits=0).
        bw.bits(0, 1); // lz77 = 0
        bw.bits(1, 1); // simple cluster map
        bw.bits(0, 2); // nbits = 0
        bw.bits(1, 1); // use_prefix_code = 1
        bw.bits(0, 4); // split_exp = 0
        bw.bits(0, 1); // alphabet_size = 1
        // 1-ctx leaf code: single symbol 0 (0 bits per pixel).
        bw.bits(0, 1);
        bw.bits(1, 1);
        bw.bits(0, 4);
        bw.bits(0, 1);
    }

    fn build_bare_modular_jxl(w: u32, h: u32, bps: u32, rgba: bool, sections: &[&[u8]]) -> Vec<u8> {
        let mut bw = TestBits::new();
        bw.bits(0x0AFF, 16);
        // SizeHeader (div8 = 0, ratio = 0, w/h <= 512).
        bw.bits(0, 1);
        bw.bits(0, 2);
        bw.bits(h - 1, 9);
        bw.bits(0, 3);
        bw.bits(0, 2);
        bw.bits(w - 1, 9);
        // ImageMetadata (RGB or RGBA, sRGB, xyb_encoded = false).
        bw.bits(0, 1); // all_default = 0
        bw.bits(0, 1); // extra_fields = 0
        bw.bits(0, 1); // integer
        bw.u32_dist(bps, [(8, 0), (10, 0), (12, 0), (1, 6)]);
        bw.bits(u32::from(bps <= 12), 1); // modular_16bit_buffers
        if rgba {
            bw.bits(1, 2);
            bw.bits(1, 1); // all_default 8-bit straight alpha
        } else {
            bw.bits(0, 2);
        }
        bw.bits(0, 1); // xyb_encoded = 0
        bw.bits(1, 1); // color_encoding all_default = 1
        bw.bits(0, 2); // extensions = 0
        bw.bits(1, 1); // default_transform = 1
        bw.pad();
        // FrameHeader: RegularFrame, Modular, group_size_shift = 1 (256), 1 pass, is_last.
        bw.bits(0, 1);
        bw.bits(0, 2);
        bw.bits(1, 1);
        bw.bits(0, 2);
        bw.bits(0, 1);
        bw.bits(0, 2);
        if rgba {
            bw.bits(0, 2);
        }
        bw.bits(1, 2);
        bw.bits(0, 2);
        bw.bits(0, 1);
        bw.bits(0, 2);
        if rgba {
            bw.bits(0, 2);
        }
        bw.bits(1, 1);
        bw.bits(0, 2);
        bw.bits(0, 1);
        bw.bits(0, 1);
        bw.bits(0, 2);
        bw.bits(0, 2);
        bw.bits(0, 2);
        // TOC (unpermuted).
        if sections.len() > 1 {
            bw.bits(0, 1);
        }
        bw.pad();
        for sec in sections {
            bw.u32_dist(
                sec.len() as u32,
                [(0, 10), (1024, 14), (17_408, 22), (4_211_712, 30)],
            );
        }
        let mut out = bw.finish();
        for sec in sections {
            out.extend_from_slice(sec);
        }
        out
    }

    fn build_palette_substream(palettes: &[(u32, u32, u32)], with_lf_global_hdr: bool) -> Vec<u8> {
        let mut bw = TestBits::new();
        if with_lf_global_hdr {
            bw.bits(1, 1); // LfChannelDequantization all_default
            bw.bits(0, 1); // has_global_tree = 0
        }
        bw.bits(0, 1); // use_global_tree = 0
        bw.bits(1, 1); // wp all_default = 1
        bw.u32_dist(palettes.len() as u32, [(0, 0), (1, 0), (2, 4), (18, 8)]);
        for &(begin_c, num_c, nb_colours) in palettes {
            write_palette_tr(&mut bw, begin_c, num_c, nb_colours, 0, 0);
        }
        write_zero_leaf_tree_and_code(&mut bw);
        bw.finish()
    }

    #[test]
    fn jxl_modular_palette_amplification_and_tree_budget_guards() {
        use libimg::BudgetKind;

        // Path A: 257x1 RGB8 (2 PassGroups, gdim=256). PassGroup 1 carries 8
        // Palette(num_c=1, nb_colours=70911) transforms (283,644 B each < 1 MiB,
        // 2.27 MB cumulative > 1 MiB) targeting the 1x1 image channel (index = k).
        let lfg_empty = {
            let mut bw = TestBits::new();
            bw.bits(1, 1); // LfChannelDequantization all_default
            bw.bits(0, 1); // has_global_tree = 0
            bw.bits(0, 1); // use_global_tree = 0
            bw.bits(1, 1); // wp all_default = 1
            bw.bits(0, 2); // nb_transforms = 0 (no global pixels since w=257 > 256)
            bw.finish()
        };
        let pg_zero = build_palette_substream(&[], false);
        let eight_pals: Vec<(u32, u32, u32)> = (0..8).map(|k| (k, 1, 70_911)).collect();
        let pg_bomb = build_palette_substream(&eight_pals, false);
        let path_a = build_bare_modular_jxl(
            257,
            1,
            8,
            false,
            &[&lfg_empty, &[], &[], &pg_zero, &pg_bomb],
        );

        // Rejected under default ResourceBudget by cumulative palette ratio guard.
        assert!(matches!(
            decode_jxl(&path_a, &ResourceBudget::default()),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::DecompressedRatio,
                ..
            })
        ));
        // Rejected under 1 MiB max_live_bytes even with ratio check disabled.
        let live_1m = ResourceBudget {
            max_decompressed_ratio: u32::MAX,
            max_live_bytes: 1 << 20,
            max_total_bytes: 16 << 20,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            decode_jxl(&path_a, &live_1m),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));

        // Cross-PassGroup max_total_bytes: each of 2 PassGroups creates 2 palettes
        // (567,288 B < 1 MiB live), summing to 1,134,576 B > 1 MiB total.
        let two_pals = [(0, 1, 70_911), (1, 1, 70_911)];
        let pg_two = build_palette_substream(&two_pals, false);
        let total_bomb =
            build_bare_modular_jxl(257, 1, 8, false, &[&lfg_empty, &[], &[], &pg_two, &pg_two]);
        let mut total_1m = live_1m.clone();
        total_1m.max_total_bytes = 1 << 20;
        assert!(matches!(
            decode_jxl(&total_bomb, &total_1m),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::TotalBytes,
                ..
            })
        ));

        // Path B: 1x1 RGB8 with 8 palettes (2.27 MB) collapsed by a final
        // Palette(begin_c=0, num_c=8, nb_colours=1) so post-transform size is only ~284 KB.
        let mut collapsed_8 = eight_pals;
        collapsed_8.push((0, 8, 1));
        let path_b = build_bare_modular_jxl(
            1,
            1,
            8,
            false,
            &[&build_palette_substream(&collapsed_8, true)],
        );
        assert!(matches!(
            decode_jxl(&path_b, &live_1m),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));

        // Path B transient inverse peak: 3 palettes (850,932 B < 1 MiB) collapsed
        // by Palette(begin_c=0, num_c=3, nb_colours=1) -> inverse holds
        // pal + idx_ch (283,644 B) + out_chs (850,932 B) = 1,134,576 B > 1 MiB.
        let collapsed_3 = [(0, 1, 70_911), (1, 1, 70_911), (2, 1, 70_911), (0, 3, 1)];
        let path_b_peak = build_bare_modular_jxl(
            1,
            1,
            8,
            false,
            &[&build_palette_substream(&collapsed_3, true)],
        );
        assert!(matches!(
            decode_jxl(&path_b_peak, &live_1m),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));

        // 0-bit all-branch MA tree (prop = 1 forever via PrefixCode::single(1))
        // must hit max_live_bytes instead of growing to MAX_TREE_NODES (~16 MiB).
        let tree_sec = {
            let mut bw = TestBits::new();
            bw.bits(1, 1); // LfChannelDequantization all_default
            bw.bits(1, 1); // has_global_tree = 1
            bw.bits(0, 1); // lz77 = 0
            bw.bits(1, 1); // simple cluster map
            bw.bits(0, 2); // nbits = 0
            bw.bits(1, 1); // use_prefix_code = 1
            bw.bits(15, 4); // split_exp = 15 (raw token = symbol)
            bw.bits(1, 1);
            bw.bits(0, 4); // alphabet_size = 1 + 1 = 2
            bw.bits(1, 2); // hskip = 1 (simple)
            bw.bits(0, 2); // nsym = 1
            bw.bits(1, 1); // symbol = 1 (prop = 1 -> branch on property 0)
            bw.finish()
        };
        let tree_bomb = build_bare_modular_jxl(1, 1, 8, false, &[&tree_sec]);
        let tight = ResourceBudget {
            max_live_bytes: 4096,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            decode_jxl(&tree_bomb, &tight),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));
    }

    #[test]
    fn jxl_implicit_palette_matches_spec_and_rejects_excess_deltas() {
        let pack = |v: i32| -> u32 {
            if v >= 0 {
                (v as u32) << 1
            } else {
                (((-v) as u32) << 1) - 1
            }
        };
        let make_2px = |i1: i32, nb_deltas: u32, bps: u32, rgba: bool, pal_val: i32| -> Vec<u8> {
            let nc = if rgba { 4 } else { 3 };
            let mut sec = TestBits::new();
            sec.bits(1, 1);
            sec.bits(0, 1);
            sec.bits(0, 1);
            sec.bits(1, 1);
            sec.u32_dist(1, [(0, 0), (1, 0), (2, 4), (18, 8)]);
            write_palette_tr(&mut sec, 0, nc, 1, nb_deltas, 1); // d_pred = Left
            // 6-ctx zero-leaf MA tree (pred = Zero).
            sec.bits(0, 1);
            sec.bits(1, 1);
            sec.bits(0, 2);
            sec.bits(1, 1);
            sec.bits(0, 4);
            sec.bits(0, 1);
            let mut seq = vec![pack(pal_val); nc as usize];
            seq.push(pack(0));
            seq.push(pack(i1));
            let mut uniq = seq.clone();
            uniq.sort_unstable();
            uniq.dedup();
            assert!(uniq.len() == 2 || uniq.len() == 3);
            sec.bits(0, 1);
            sec.bits(1, 1);
            sec.bits(15, 4); // split_exp = 15
            sec.bits(1, 1);
            sec.bits(14, 4);
            sec.bits(16_383, 14); // alphabet_size = 32768
            sec.bits(1, 2);
            sec.bits((uniq.len() - 1) as u32, 2);
            for &s in &uniq {
                sec.bits(s, 15);
            }
            for s in seq {
                let pos = uniq.iter().position(|&u| u == s).unwrap();
                match (uniq.len(), pos) {
                    (2, 0) | (3, 0) => sec.bits(0, 1),
                    (2, 1) => sec.bits(1, 1),
                    (3, 1) => sec.bits(0b01, 2),
                    (3, 2) => sec.bits(0b11, 2),
                    _ => unreachable!(),
                }
            }
            let sb = sec.finish();
            build_bare_modular_jxl(2, 1, bps, rgba, &[&sb])
        };

        let budget = ResourceBudget::default();
        // 8-bit RGBA (px0 = [100; 4]), verified against djxl v0.11.2.
        for (idx, expected) in [
            (1, [32u8, 32, 32, 0]),
            (2, [95, 32, 32, 0]),
            (64, [223, 223, 223, 0]),
            (65, [0, 0, 0, 0]),
            (66, [63, 0, 0, 0]),
            (72, [127, 63, 0, 0]),
            (501, [63, 127, 127, 0]),
            (-1, [100, 100, 100, 100]),
            (-2, [104, 104, 104, 100]),
            (-3, [96, 96, 96, 100]),
            (-143, [124, 55, 145, 100]),
            (-144, [100, 100, 100, 100]),
        ] {
            let dec = decode_jxl(&make_2px(idx, 0, 8, true, 100), &budget).unwrap();
            assert_eq!(&dec.data[4..8], &expected, "8-bit idx={idx}");
        }

        // 16-bit RGB (px0 = [15000; 3]), verified against djxl v0.11.2.
        for (idx, expected) in [
            (1, [8192u16, 8192, 8192]),
            (2, [24_575, 8192, 8192]),
            (66, [16_383, 0, 0]),
            (-2, [16_024, 16_024, 16_024]),
            (-143, [21_144, 3_480, 26_520]),
        ] {
            let dec = decode_jxl(&make_2px(idx, 0, 16, false, 15_000), &budget).unwrap();
            let got = [
                u16::from_ne_bytes([dec.data[6], dec.data[7]]),
                u16::from_ne_bytes([dec.data[8], dec.data[9]]),
                u16::from_ne_bytes([dec.data[10], dec.data[11]]),
            ];
            assert_eq!(got, expected, "16-bit idx={idx}");
        }

        // nb_deltas > nb_colours must fail closed as malformed.
        assert!(matches!(
            decode_jxl(&make_2px(1, 5, 8, false, 100), &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
    }
}
