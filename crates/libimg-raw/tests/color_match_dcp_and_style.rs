#![cfg(not(target_arch = "wasm32"))]

use libimg_core::{BitDepth, BudgetKind, CfaPattern, ImgError, ResourceBudget};
use libimg_ops::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use libimg_ops::{
    AdaptiveApplyMode, CIE_D50_XYZ, COLORCHECKER_CLASSIC_24, ClutInterpolation,
    HighlightCompression, LookFitOptions, LutColorSpace, MAX_CLARITY_RADIUS, MAX_HALATION_RADIUS,
    MAX_SHARPEN_RADIUS, SensorFitOptions, SensorPatchPair, StyleApplyOptions, apply_grain_rgba_f32,
    apply_vignette_rgba_f32, fit_look_from_patches, linear_srgb_to_xyz_d50,
};
use libimg_raw::{
    CalibrationIlluminant, ClarityStage, DemosaicAlgorithm, DevelopParams, DngCameraProfile,
    GrainStage, HalationStage, HighlightRecoveryMode, HighlightRecoveryParams,
    IlluminantCalibration, RawMosaicBuffer, RawStyleApply, RawStylePair, STYLE_PROFILE_VERSION,
    SensorDcpOptions, SharpenStage, StyleProfile, VignetteStage, bayer_channel_at,
    develop_raw_with_style, fit_sensor_dcp, fit_style_from_raw_pairs,
    tone_curve_to_profile_tone_curve,
};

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

fn synth_chart_patches(
    fm: [[f64; 3]; 3],
    neutral: [f64; 3],
    exposure: f64,
) -> Vec<SensorPatchPair> {
    let fm_inv = inv3(fm);
    COLORCHECKER_CLASSIC_24
        .iter()
        .filter_map(|p| {
            let wb = mv3(fm_inv, p.xyz_d50);
            if wb.iter().any(|&v| v < 0.0) {
                return None;
            }
            Some(SensorPatchPair::new(
                [
                    (wb[0] * neutral[0] * exposure) as f32,
                    (wb[1] * neutral[1] * exposure) as f32,
                    (wb[2] * neutral[2] * exposure) as f32,
                ],
                p.xyz_d50,
            ))
        })
        .collect()
}

/// Render a 14-bit RGGB Bayer mosaic from scene-linear sRGB using `fm` and
/// `neutral` (with `neutral[1] == 1.0`), `black = 512`, `white = 16383`.
fn render_bayer_14(
    w: u32,
    h: u32,
    lin_srgb: &[[f32; 3]],
    fm: [[f64; 3]; 3],
    neutral: [f64; 3],
    sensor_gain: f64,
) -> RawMosaicBuffer {
    let fm_inv = inv3(fm);
    let black = 512.0f64;
    let white = 16_383.0f64;
    let span = white - black;
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let rgb = lin_srgb[(y * w + x) as usize];
            let xyz_d50 =
                linear_srgb_to_xyz_d50([f64::from(rgb[0]), f64::from(rgb[1]), f64::from(rgb[2])]);
            let wb = mv3(fm_inv, xyz_d50);
            let ch = bayer_channel_at(CfaPattern::Rggb, x, y)
                .unwrap()
                .rgb_index();
            let cam = (wb[ch] * neutral[ch] * sensor_gain).clamp(0.0, 1.0);
            let code = (black + cam * span).round().clamp(0.0, white) as u16;
            samples.push(code);
        }
    }
    RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::new(14).unwrap(), samples).unwrap()
}

#[test]
fn fit_sensor_dcp_single_dual_custom_cct_and_roundtrip() {
    let budget = ResourceBudget::default();
    let fm_a = [
        [0.5600, 0.2800, CIE_D50_XYZ[0] - 0.8400],
        [0.2600, 0.6800, CIE_D50_XYZ[1] - 0.9400],
        [0.0200, 0.0800, CIE_D50_XYZ[2] - 0.1000],
    ];
    let fm_d65 = [
        [0.4800, 0.3400, CIE_D50_XYZ[0] - 0.8200],
        [0.2200, 0.7200, CIE_D50_XYZ[1] - 0.9400],
        [0.0150, 0.1150, CIE_D50_XYZ[2] - 0.1300],
    ];
    let n_a = [0.85, 1.0, 0.34];
    let n_d65 = [0.46, 1.0, 0.68];

    let patches_a = synth_chart_patches(fm_a, n_a, 0.7);
    let patches_d65 = synth_chart_patches(fm_d65, n_d65, 0.7);
    assert!(patches_a.len() >= 20 && patches_d65.len() >= 20);

    let cal_a = IlluminantCalibration {
        illuminant: CalibrationIlluminant::StdA,
        patches: &patches_a,
        camera_neutral: Some([n_a[0] as f32, n_a[1] as f32, n_a[2] as f32]),
    };
    let cal_d65 = IlluminantCalibration {
        illuminant: CalibrationIlluminant::D65,
        patches: &patches_d65,
        camera_neutral: Some([n_d65[0] as f32, n_d65[1] as f32, n_d65[2] as f32]),
    };
    let opts = SensorDcpOptions {
        name: Some("Synth Cam A Dual"),
        unique_camera_model: Some("SynthCam-A1"),
        baseline_exposure: 0.25,
        matrix: SensorFitOptions {
            ridge: 1.0e-6,
            ..SensorFitOptions::default()
        },
    };

    // Single-illuminant.
    let single = fit_sensor_dcp(&cal_d65, None, &opts).unwrap();
    assert_eq!(single.profile.calibration_illuminant1, 21);
    assert!(single.profile.color_matrix_2.is_none());
    assert!(single.illuminant2.is_none());

    // Dual-illuminant + binary .dcp + TOML roundtrip.
    let dual = fit_sensor_dcp(&cal_a, Some(&cal_d65), &opts).unwrap();
    assert_eq!(dual.profile.calibration_illuminant1, 17);
    assert_eq!(dual.profile.calibration_illuminant2, Some(21));
    assert!(dual.illuminant1.mean_de2000 < 0.05);
    assert!(dual.illuminant2.unwrap().mean_de2000 < 0.05);

    let dcp_bytes = dual.profile.to_dcp_bytes().unwrap();
    let loaded = DngCameraProfile::from_dcp_bytes(&dcp_bytes, &budget).unwrap();
    assert_eq!(loaded.name.as_deref(), Some("Synth Cam A Dual"));
    assert_eq!(loaded.unique_camera_model.as_deref(), Some("SynthCam-A1"));
    assert!((loaded.baseline_exposure - 0.25).abs() < 1.0e-4);

    let toml_s = dual.profile.to_toml_string().unwrap();
    let from_toml = DngCameraProfile::from_toml_str(&toml_s).unwrap();
    assert_eq!(from_toml, dual.profile);

    // Mired interpolation recovers StdA (w2 ~ 0), D65 (w2 ~ 1), and mid (~4000 K).
    let r_a = loaded
        .resolve_transform([n_a[0] as f32, n_a[1] as f32, n_a[2] as f32])
        .unwrap();
    let r_d65 = loaded
        .resolve_transform([n_d65[0] as f32, n_d65[1] as f32, n_d65[2] as f32])
        .unwrap();
    let r_mid = loaded.resolve_transform([0.64, 1.0, 0.50]).unwrap();
    eprintln!(
        "DCP_RESOLVE StdA=({:.1}K, w2={:.4}) mid=({:.1}K, w2={:.4}) D65=({:.1}K, w2={:.4})",
        r_a.estimated_cct_kelvin,
        r_a.illuminant2_weight,
        r_mid.estimated_cct_kelvin,
        r_mid.illuminant2_weight,
        r_d65.estimated_cct_kelvin,
        r_d65.illuminant2_weight,
    );
    assert!((r_a.estimated_cct_kelvin - 2856.0).abs() < 20.0);
    assert!(r_a.illuminant2_weight < 0.02);
    assert!((r_d65.estimated_cct_kelvin - 6504.0).abs() < 20.0);
    assert!(r_d65.illuminant2_weight > 0.98);
    assert!(r_mid.illuminant2_weight > 0.2 && r_mid.illuminant2_weight < 0.8);

    // CustomCct picks nearest EXIF code (3200 K -> 24, ISO studio tungsten).
    let cal_custom = IlluminantCalibration {
        illuminant: CalibrationIlluminant::CustomCct {
            kelvin: 3200.0,
            code: None,
        },
        patches: &patches_a,
        camera_neutral: None,
    };
    let custom = fit_sensor_dcp(&cal_custom, Some(&cal_d65), &opts).unwrap();
    assert_eq!(custom.profile.calibration_illuminant1, 24);

    // Duplicate CCT and unknown EXIF code rejected.
    assert!(fit_sensor_dcp(&cal_d65, Some(&cal_d65), &opts).is_err());
    let cal_bad = IlluminantCalibration {
        illuminant: CalibrationIlluminant::Code { code: 255 },
        patches: &patches_a,
        camera_neutral: None,
    };
    assert!(fit_sensor_dcp(&cal_bad, None, &opts).is_err());
}

#[test]
fn style_profile_toml_roundtrip_tone_curve_dcp_and_spatial_bounds() {
    let budget = ResourceBudget::default();
    let mut src = Vec::new();
    let mut tgt = Vec::new();
    for i in 0..16 {
        let v = (i as f32) / 15.0;
        src.push([v, v * 0.9, v * 0.8]);
        tgt.push([
            (v * 0.95).min(1.0),
            (v * 0.88).min(1.0),
            (v * 0.82).min(1.0),
        ]);
    }
    let fitted = fit_look_from_patches(
        &src,
        &tgt,
        LutColorSpace::LinearSrgb,
        &LookFitOptions {
            lut_size: 17,
            ..LookFitOptions::single_pair()
        },
        &budget,
    )
    .unwrap();

    let mut profile = StyleProfile::from_fitted_look(
        &fitted,
        HighlightRecoveryParams {
            mode: HighlightRecoveryMode::Lch,
            threshold: 0.98,
            strength: 1.0,
        },
        AdaptiveApplyMode::SceneAdaptive,
    );
    assert_eq!(profile.version, STYLE_PROFILE_VERSION);

    // Minimal TOML roundtrip omits None Stage 3/5/6 hooks.
    let min_toml = profile.to_toml_string().unwrap();
    assert!(!min_toml.contains("[vignette]"));
    assert!(!min_toml.contains("[grain]"));
    assert_eq!(StyleProfile::from_toml_str(&min_toml).unwrap(), profile);

    // Tone curve embeds cleanly into DngCameraProfile and roundtrips via .dcp bytes.
    let ptc = tone_curve_to_profile_tone_curve(&profile.color_grade.tone_curve).unwrap();
    let dcp = DngCameraProfile {
        tone_curve: Some(ptc.clone()),
        ..DngCameraProfile::default()
    };
    let dcp_back = DngCameraProfile::from_dcp_bytes(&dcp.to_dcp_bytes().unwrap(), &budget).unwrap();
    assert_eq!(dcp_back.tone_curve, Some(ptc));

    // Identity Stage 3/5/6 hooks execute as no-ops.
    profile.vignette = Some(VignetteStage::default());
    profile.halation = Some(HalationStage::default());
    profile.clarity = Some(ClarityStage::default());
    profile.sharpen = Some(SharpenStage::default());
    profile.grain = Some(GrainStage::default());
    let mut px = [[0.2f32, 0.3, 0.4, 1.0]];
    assert!(
        profile
            .apply_rgba_f32(
                1,
                1,
                &mut px,
                Some(&fitted.residual_lut),
                &StyleApplyOptions::default(),
                &budget
            )
            .is_ok()
    );

    // Full populated Stage 3/5/6 + embedded DCP roundtrips through TOML.
    let mut full = profile.clone();
    full.name = Some("Warm Soft Look".to_owned());
    full.sensor_dcp_path = Some("cam_a.dcp".to_owned());
    full.residual_lut_path = Some("look.cube".to_owned());
    full.sensor_dcp = Some(dcp);
    full.vignette = Some(VignetteStage {
        k2: -0.35,
        k4: 0.08,
        center: [0.5, 0.5],
    });
    full.halation = Some(HalationStage {
        threshold: 0.8,
        bloom_strength: 0.15,
        bloom_radius: 12.0,
        halation_strength: 0.1,
        halation_radius: 6.0,
        tint: [1.0, 0.25, 0.05],
    });
    full.clarity = Some(ClarityStage {
        amount: 0.25,
        radius: 8.0,
        edge_eps: 0.04,
    });
    full.sharpen = Some(SharpenStage {
        amount: 0.4,
        radius: 1.2,
        threshold: 0.02,
    });
    full.grain = Some(GrainStage {
        strength: 0.05,
        size: 1.5,
        shadow_weight: 1.2,
        midtone_weight: 1.0,
        highlight_weight: 0.4,
        chroma_ratio: 0.15,
        seed: u32::MAX,
    });
    let full_toml = full.to_toml_string().unwrap();
    assert_eq!(StyleProfile::from_toml_str(&full_toml).unwrap(), full);

    // Full populated Stage 3/5/6 profile executes deterministically and preserves alpha.
    let mut run_a = vec![[0.25f32, 0.5, 0.75, 0.6]; 8 * 8];
    run_a[3 * 8 + 3] = [0.95, 0.95, 0.95, 0.6];
    let mut run_b = run_a.clone();
    let mut run_c = run_a.clone();
    full.apply_rgba_f32(
        8,
        8,
        &mut run_a,
        Some(&fitted.residual_lut),
        &StyleApplyOptions::default(),
        &budget,
    )
    .unwrap();
    full.apply_rgba_f32(
        8,
        8,
        &mut run_b,
        Some(&fitted.residual_lut),
        &StyleApplyOptions::default(),
        &budget,
    )
    .unwrap();
    full.apply_rgba_f32(
        8,
        8,
        &mut run_c,
        Some(&fitted.residual_lut),
        &StyleApplyOptions {
            grain_seed: Some(1234),
            ..StyleApplyOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(run_a, run_b);
    assert_ne!(run_a, run_c);
    assert!(run_a.iter().all(|p| {
        p[3] == 0.6
            && p[..3]
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    }));

    // Out-of-bounds Stage 3/5/6 parameters fail closed without mutating rgba.
    let check_invalid_bounds = |mutate: fn(&mut StyleProfile)| {
        let mut p = profile.clone();
        mutate(&mut p);
        let mut buf = [[0.25f32, 0.5, 0.75, 1.0]];
        let err = p
            .apply_rgba_f32(
                1,
                1,
                &mut buf,
                Some(&fitted.residual_lut),
                &StyleApplyOptions::default(),
                &budget,
            )
            .unwrap_err();
        assert!(
            matches!(err, ImgError::MalformedContainer { .. }),
            "{err:?}"
        );
        assert_eq!(buf, [[0.25, 0.5, 0.75, 1.0]]);
    };
    check_invalid_bounds(|p| p.vignette.as_mut().unwrap().k2 = -2.5);
    check_invalid_bounds(|p| p.halation.as_mut().unwrap().bloom_radius = MAX_HALATION_RADIUS + 1.0);
    check_invalid_bounds(|p| {
        p.halation.as_mut().unwrap().halation_radius = MAX_HALATION_RADIUS + 1.0
    });
    check_invalid_bounds(|p| p.clarity.as_mut().unwrap().radius = MAX_CLARITY_RADIUS + 1.0);
    check_invalid_bounds(|p| p.sharpen.as_mut().unwrap().radius = MAX_SHARPEN_RADIUS + 1.0);
    check_invalid_bounds(|p| p.grain.as_mut().unwrap().size = 17.0);

    // Bad version rejected.
    let mut bad_ver = profile.clone();
    bad_ver.version = 99;
    assert!(bad_ver.validate().is_err());
}

#[test]
fn single_pair_fit_actively_recovers_hot_highlights_and_preserves_unseen_hues() {
    let budget = ResourceBudget::default();
    // Wide-gamut synthetic camera so all sRGB colors stay strictly positive in camera RGB.
    let fm = [
        [0.5000, 0.3300, CIE_D50_XYZ[0] - 0.8300],
        [0.2300, 0.7100, CIE_D50_XYZ[1] - 0.9400],
        [0.0100, 0.0900, CIE_D50_XYZ[2] - 0.1000],
    ];
    let neutral = [0.50, 1.0, 0.60];
    let patches = synth_chart_patches(fm, neutral, 0.7);
    let dcp = fit_sensor_dcp(
        &IlluminantCalibration {
            illuminant: CalibrationIlluminant::D65,
            patches: &patches,
            camera_neutral: Some([0.50, 1.0, 0.60]),
        },
        None,
        &SensorDcpOptions {
            // +1 EV baseline exposure simulates 1 stop of sensor headroom above 0 EV.
            baseline_exposure: 1.0,
            matrix: SensorFitOptions {
                ridge: 1.0e-6,
                ..SensorFitOptions::default()
            },
            ..SensorDcpOptions::default()
        },
    )
    .unwrap()
    .profile;

    // Controlled-highlight target JPEG look: soft ceiling at 0.78 linear sRGB,
    // gentle warm lift on reds/neutrals.
    let target_ceiling_true = 0.78f32;
    let soft_jpeg_srgb = |lin: [f32; 3]| -> [f32; 3] {
        let hc = HighlightCompression {
            knee: 0.45,
            ceiling: target_ceiling_true,
            rolloff: 1.1,
            chroma_preserve: 0.7,
        };
        let c = hc.apply_rgb([lin[0] * 1.03, lin[1], lin[2] * 0.97]);
        [
            linear_to_srgb_channel(c[0]).clamp(0.0, 1.0),
            linear_to_srgb_channel(c[1]).clamp(0.0, 1.0),
            linear_to_srgb_channel(c[2]).clamp(0.0, 1.0),
        ]
    };

    // ONE reference (RAW, JPEG) pair (64x64): smooth warm/neutral/earth-tone scene
    // ONLY (deliberately omitting saturated cyan/blue/magenta hues!).
    let (w, h) = (64u32, 64u32);
    let mut ref_lin = Vec::with_capacity((w * h) as usize);
    let mut ref_tgt_srgb = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32) / ((h - 1) as f32);
        for x in 0..w {
            let u = (x as f32) / ((w - 1) as f32);
            // Smooth ramp from 0.02 to 0.95 linear (warm tones + neutral strip).
            let lum = 0.02 + 0.93 * u * u;
            let warm = v * 0.45;
            let rgb = [
                (lum * (1.0 + 0.25 * warm)).min(1.0),
                lum * (1.0 - 0.05 * warm),
                lum * (1.0 - 0.40 * warm),
            ];
            ref_lin.push(rgb);
            let ts = soft_jpeg_srgb(rgb);
            ref_tgt_srgb.push([ts[0], ts[1], ts[2], 1.0]);
        }
    }
    // sensor_gain = 0.5 pairs with baseline_exposure = +1.0 EV -> 0 EV linear output.
    let ref_mosaic = render_bayer_14(w, h, &ref_lin, fm, neutral, 0.5);
    let dev = DevelopParams {
        algorithm: DemosaicAlgorithm::MalvarHeCutler,
        black_level: [512.0; 4],
        white_level: [16_383.0; 4],
        as_shot_neutral: [0.50, 1.0, 0.60],
        color_matrix_1: dcp.color_matrix_1,
        clamp_output: true, // develop_raw_with_style must override to false for headroom!
        ..DevelopParams::default()
    };

    let fitted = fit_style_from_raw_pairs(
        &[RawStylePair {
            mosaic: &ref_mosaic,
            develop: &dev,
            target_rgba: &ref_tgt_srgb,
            target_color_space: LutColorSpace::Srgb,
        }],
        Some(&dcp),
        &LookFitOptions::single_pair(),
        &budget,
    )
    .unwrap();
    assert_eq!(
        fitted.profile.default_apply_mode,
        AdaptiveApplyMode::SceneAdaptive
    );
    assert!(
        fitted.profile.spatial_stages().is_identity(),
        "pure-color pair hallucinated spatial stages: {:?}",
        fitted.profile.spatial_stages()
    );
    let learned_ceiling = fitted.profile.raw_edit.target_highlight_ceiling;
    assert!(
        learned_ceiling <= target_ceiling_true + 0.01 && learned_ceiling > 0.60,
        "unexpected learned_ceiling={learned_ceiling}"
    );

    // (a) Apply to a +1.5 EV over-exposed CFA Bayer RAW where the green channel
    // physically clips at white_level (while R and B stay unclipped thanks to
    // neutral = [0.50, 1.0, 0.60])!
    let hot_gain = 1.5f64.exp2(); // ~2.83x
    let mut hot_scene = ref_lin.clone();
    // Put a neutral bright highlight band in the top rows (y=0..16, x=48..64):
    // at lum=0.65 * 2.83 * 0.5 = 0.92..1.35 -> G clips at 1.0, R=0.67, B=0.81!
    for y in 0..16 {
        for x in 0..w {
            let u = (x as f32) / ((w - 1) as f32);
            let lum = 0.05 + 0.90 * u;
            hot_scene[(y * w + x) as usize] = [lum, lum, lum];
        }
    }
    let hot_mosaic = render_bayer_14(w, h, &hot_scene, fm, neutral, 0.5 * hot_gain);
    let (hot_out, hot_rep) = develop_raw_with_style(
        &hot_mosaic,
        &dev,
        &RawStyleApply {
            profile: &fitted.profile,
            residual_lut: Some(&fitted.residual_lut),
            dcp_override: None,
            options: StyleApplyOptions::default(), // SceneAdaptive
        },
        &budget,
    )
    .unwrap();
    eprintln!(
        "SINGLE_PAIR_CFA_+1.5EV raw_clip={:.3} hr={:?} src_p99={:.3} src_max={:.3} adapt_ev={:.3} out_p99={:.3} out_max={:.3} out_clip={:.4} learned_ceil={:.3}",
        hot_rep.raw_clipped_fraction,
        hot_rep.highlight_recovery_used,
        hot_rep.look.source_headroom.peak_p99,
        hot_rep.look.source_headroom.peak_max,
        hot_rep.look.adaptive_ev_offset,
        hot_rep.look.output_headroom.peak_p99,
        hot_rep.look.output_headroom.peak_max,
        hot_rep.look.output_headroom.clipped_fraction,
        learned_ceiling,
    );
    assert!(
        hot_rep.raw_clipped_fraction > 0.01,
        "expected clipped CFA green samples"
    );
    assert_eq!(hot_rep.highlight_recovery_used, HighlightRecoveryMode::Lch);
    assert!(hot_rep.look.source_headroom.peak_max > 1.8);
    assert!(hot_rep.look.adaptive_ev_offset < -0.5);
    assert_eq!(hot_rep.look.output_headroom.clipped_fraction, 0.0);
    assert!(
        hot_rep.look.output_headroom.peak_max <= learned_ceiling + 0.04,
        "CFA hot peak {} exceeded learned ceiling {learned_ceiling}",
        hot_rep.look.output_headroom.peak_max
    );
    // Verify no magenta cast in the green-clipped neutral highlight region (y=8, x=56).
    let hl_px = hot_out[(8 * w + 56) as usize];
    let magenta_excess = 0.5 * (hl_px[0] + hl_px[2]) - hl_px[1];
    assert!(
        magenta_excess.abs() < 0.08,
        "magenta cast in recovered highlight: {hl_px:?}"
    );

    // (b) Apply to a +2.0 EV HDR linear frame (normal midtones + hot highlights up to 4.0)
    // in HighlightsOnly mode: proves highlights are actively pulled down with
    // strictly preserved gradation (no flat hard clipping) and zero clipping!
    let mut hdr_ramp = Vec::with_capacity(64);
    for i in 0..64 {
        let v = (i as f32) / 63.0 * 4.0; // 0.0 .. 4.0 (+2 EV above 1.0)
        hdr_ramp.push([v, v, v, 1.0]);
    }
    let hdr_rep = fitted
        .profile
        .apply_rgba_f32(
            64,
            1,
            &mut hdr_ramp,
            Some(&fitted.residual_lut),
            &StyleApplyOptions::with_mode(AdaptiveApplyMode::HighlightsOnly),
            &budget,
        )
        .unwrap();
    eprintln!(
        "SINGLE_PAIR_HDR_+2.0EV src_max={:.2} out_max={:.4} knee={:.3} rolloff={:.3} at_1={:.4} at_2={:.4} at_4={:.4}",
        hdr_rep.look.source_headroom.peak_max,
        hdr_rep.look.output_headroom.peak_max,
        hdr_rep.look.applied_highlight_compression.knee,
        hdr_rep.look.applied_highlight_compression.rolloff,
        hdr_ramp[16][1],
        hdr_ramp[32][1],
        hdr_ramp[63][1],
    );
    assert_eq!(hdr_rep.look.output_headroom.clipped_fraction, 0.0);
    assert!(hdr_rep.look.output_headroom.peak_max <= learned_ceiling + 0.04);
    assert!(
        hdr_ramp[16][1] < hdr_ramp[32][1] && hdr_ramp[32][1] < hdr_ramp[63][1],
        "highlight gradation collapsed: {} {} {}",
        hdr_ramp[16][1],
        hdr_ramp[32][1],
        hdr_ramp[63][1]
    );
    assert!(
        hdr_ramp[63][1] - hdr_ramp[16][1] > 0.04,
        "too little HDR separation"
    );

    // (c) Unseen hues (saturated cyan/blue ramp) stay smooth, monotone, and near-identity
    // in the residual 3D LUT.
    let mut cyan_ramp = Vec::with_capacity(32);
    for i in 0..32 {
        let t = (i as f32) / 31.0;
        let v = srgb_to_linear_channel(t);
        cyan_ramp.push([0.02 * v, 0.75 * v, 1.0 * v, 1.0]);
    }
    let _ = fitted
        .profile
        .apply_rgba_f32(
            32,
            1,
            &mut cyan_ramp,
            Some(&fitted.residual_lut),
            &StyleApplyOptions::with_mode(AdaptiveApplyMode::HighlightsOnly),
            &budget,
        )
        .unwrap();
    for win in cyan_ramp.windows(2) {
        let l0 = 0.2126 * win[0][0] + 0.7152 * win[0][1] + 0.0722 * win[0][2];
        let l1 = 0.2126 * win[1][0] + 0.7152 * win[1][1] + 0.0722 * win[1][2];
        assert!(l1 + 1.0e-5 >= l0, "unseen cyan ramp reversed: {l0} -> {l1}");
        assert!(win[1][2] + 1.0e-5 >= win[0][2], "unseen blue reversed");
        assert!(
            win[1]
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        );
    }
    let unseen_blue = [0.05f32, 0.35, 0.95];
    let unseen_out = fitted
        .residual_lut
        .eval_rgb(unseen_blue, ClutInterpolation::Tetrahedral);
    for c in 0..3 {
        assert!(
            (unseen_out[c] - unseen_blue[c]).abs() < 0.02,
            "unseen blue residual drift ch {c}: {} vs {}",
            unseen_out[c],
            unseen_blue[c]
        );
    }

    // (d) Tight budget returns BudgetExceeded (not Malformed from zero remaining budget).
    let frame_bytes = u64::from(w) * u64::from(h) * 16;
    let tight = ResourceBudget {
        max_live_bytes: frame_bytes,
        ..ResourceBudget::default()
    };
    assert_eq!(
        develop_raw_with_style(
            &ref_mosaic,
            &dev,
            &RawStyleApply {
                profile: &fitted.profile,
                residual_lut: Some(&fitted.residual_lut),
                dcp_override: None,
                options: StyleApplyOptions::default(),
            },
            &tight,
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );
}

#[test]
fn multi_pair_raw_streaming_recovers_spatial_stages() {
    let budget = ResourceBudget::default();
    let fm = [
        [0.5000, 0.3300, CIE_D50_XYZ[0] - 0.8300],
        [0.2300, 0.7100, CIE_D50_XYZ[1] - 0.9400],
        [0.0100, 0.0900, CIE_D50_XYZ[2] - 0.1000],
    ];
    let neutral = [0.50, 1.0, 0.60];
    let patches = synth_chart_patches(fm, neutral, 0.7);
    let dcp = fit_sensor_dcp(
        &IlluminantCalibration {
            illuminant: CalibrationIlluminant::D65,
            patches: &patches,
            camera_neutral: Some([0.50, 1.0, 0.60]),
        },
        None,
        &SensorDcpOptions {
            baseline_exposure: 1.0,
            matrix: SensorFitOptions {
                ridge: 1.0e-6,
                ..SensorFitOptions::default()
            },
            ..SensorDcpOptions::default()
        },
    )
    .unwrap()
    .profile;
    let dev = DevelopParams {
        algorithm: DemosaicAlgorithm::MalvarHeCutler,
        black_level: [512.0; 4],
        white_level: [16_383.0; 4],
        as_shot_neutral: [0.50, 1.0, 0.60],
        color_matrix_1: dcp.color_matrix_1,
        clamp_output: false,
        ..DevelopParams::default()
    };

    let (w, h) = (64u32, 64u32);
    let vig = VignetteStage {
        k2: -0.42,
        k4: 0.0,
        center: [0.5, 0.5],
    };
    let grain = GrainStage {
        strength: 0.03,
        size: 1.0,
        chroma_ratio: 0.0,
        seed: 11,
        ..GrainStage::default()
    };
    let mut mosaics = Vec::new();
    let mut targets = Vec::new();
    for (idx, base_l) in [0.18f32, 0.45f32].into_iter().enumerate() {
        let lin = vec![[base_l, base_l, base_l]; (w * h) as usize];
        mosaics.push(render_bayer_14(w, h, &lin, fm, neutral, 0.5));
        let mut tgt = vec![[base_l, base_l, base_l, 1.0]; (w * h) as usize];
        apply_vignette_rgba_f32(w, h, &mut tgt, &vig, &budget).unwrap();
        apply_grain_rgba_f32(w, h, &mut tgt, &grain, Some(100 + idx as u32), &budget).unwrap();
        targets.push(tgt);
    }
    let pairs = [
        RawStylePair {
            mosaic: &mosaics[0],
            develop: &dev,
            target_rgba: &targets[0],
            target_color_space: LutColorSpace::LinearSrgb,
        },
        RawStylePair {
            mosaic: &mosaics[1],
            develop: &dev,
            target_rgba: &targets[1],
            target_color_space: LutColorSpace::LinearSrgb,
        },
    ];
    let fitted = fit_style_from_raw_pairs(
        &pairs,
        Some(&dcp),
        &LookFitOptions {
            lut_size: 17,
            grain_seed: 9001,
            ..LookFitOptions::multi_pair()
        },
        &budget,
    )
    .unwrap();
    let fv = fitted
        .profile
        .vignette
        .expect("expected multi-pair vignette");
    let corner = 1.0 + fv.k2 + fv.k4;
    assert!((corner - 0.58).abs() < 0.08, "fv={fv:?} corner={corner}");
    let fg = fitted.profile.grain.expect("expected multi-pair grain");
    assert_eq!(fg.seed, 9001);
    assert!((fg.strength - 0.03).abs() < 0.01, "fg={fg:?}");

    // `libimg_raw::color_match` re-exports all 5 spatial bound constants.
    assert_eq!(
        libimg_raw::color_match::MAX_HALATION_RADIUS,
        libimg_ops::MAX_HALATION_RADIUS
    );
    assert_eq!(
        libimg_raw::color_match::MAX_HALATION_THRESHOLD,
        libimg_ops::MAX_HALATION_THRESHOLD
    );
    assert_eq!(
        libimg_raw::color_match::MAX_CLARITY_RADIUS,
        libimg_ops::MAX_CLARITY_RADIUS
    );
    assert_eq!(
        libimg_raw::color_match::MAX_CLARITY_EDGE_EPS,
        libimg_ops::MAX_CLARITY_EDGE_EPS
    );
    assert_eq!(
        libimg_raw::color_match::MAX_SHARPEN_RADIUS,
        libimg_ops::MAX_SHARPEN_RADIUS
    );
}
