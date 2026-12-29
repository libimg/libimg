#![cfg(not(target_arch = "wasm32"))]

use libimg::ops::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use libimg::raw::{
    DemosaicAlgorithm, DevelopParams, DngCameraProfile, RawMosaicBuffer, bayer_channel_at,
    develop_raw_pixels_with_simd,
};
use libimg::{
    AdaptiveApplyMode, BitDepth, CIE_D50_XYZ, COLORCHECKER_CLASSIC_24, CalibrationIlluminant,
    CfaPattern, ChartGeometry, ChartSampleOptions, ClarityStage, ColorMatchOptions, CubeLut,
    CubeWriteOptions, GrainStage, HalationStage, HighlightCompression, IlluminantCalibration,
    ImgContext, LookFitOptions, LutColorSpace, PixelFormat, RawStyleApply, RawStylePair,
    ResourceBudget, SensorDcpOptions, SensorFitOptions, SensorPatchPair, SharpenStage,
    StyleApplyOptions, StyleProfile, TransferFn, VignetteStage, apply_clarity_rgba_f32,
    apply_grain_rgba_f32, apply_halation_rgba_f32, apply_sharpen_rgba_f32, apply_vignette_rgba_f32,
    evaluate_color_match, evaluate_color_match_rgba_f32, fit_sensor_dcp, linear_srgb_to_xyz_d50,
    parse_cube_lut, sample_chart_patches,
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

fn lerp_mat3(a: [[f64; 3]; 3], b: [[f64; 3]; 3], w: f64) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][c] * (1.0 - w) + b[r][c] * w;
        }
    }
    out
}

/// Camera B's synthetic film simulation (linear sRGB -> encoded sRGB):
/// soft highlight shoulder, subtle chroma/hue matrix, S-curve, and split tone.
fn camera_b_film_sim_srgb(lin: [f32; 3]) -> [f32; 3] {
    let hc = HighlightCompression {
        knee: 0.60,
        ceiling: 0.92,
        rolloff: 1.2,
        chroma_preserve: 0.65,
    };
    let c = hc.apply_rgb([lin[0].max(0.0), lin[1].max(0.0), lin[2].max(0.0)]);
    let m = [
        (1.04 * c[0] + 0.01 * c[1] - 0.02 * c[2]).max(0.0),
        (-0.01 * c[0] + 0.96 * c[1] + 0.04 * c[2]).max(0.0),
        (0.01 * c[0] + 0.02 * c[1] + 0.94 * c[2]).max(0.0),
    ];
    let s = [
        linear_to_srgb_channel(m[0]).clamp(0.0, 1.0),
        linear_to_srgb_channel(m[1]).clamp(0.0, 1.0),
        linear_to_srgb_channel(m[2]).clamp(0.0, 1.0),
    ];
    let curve = |x: f32| -> f32 {
        let sc = x + 0.16 * (x - 0.5) * 4.0 * x * (1.0 - x);
        (0.015 * (1.0 - x) + sc * 0.97).clamp(0.0, 1.0)
    };
    let y = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
    let sh = (1.0 - y) * (1.0 - y) * y * 4.0;
    let hi = y * y * (1.0 - y) * 4.0;
    [
        (curve(s[0]) - 0.012 * sh + 0.018 * hi).clamp(0.0, 1.0),
        (curve(s[1]) + 0.005 * sh + 0.004 * hi).clamp(0.0, 1.0),
        (curve(s[2]) + 0.016 * sh - 0.014 * hi).clamp(0.0, 1.0),
    ]
}

fn synth_cc24_patches(fm: [[f64; 3]; 3], neutral: [f64; 3]) -> Vec<SensorPatchPair> {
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
                    (wb[0] * neutral[0] * 0.75) as f32,
                    (wb[1] * neutral[1] * 0.75) as f32,
                    (wb[2] * neutral[2] * 0.75) as f32,
                ],
                p.xyz_d50,
            ))
        })
        .collect()
}

fn render_bayer_16(
    w: u32,
    h: u32,
    lin_srgb: &[[f32; 3]],
    fm: [[f64; 3]; 3],
    neutral: [f64; 3],
    sensor_gain: f64,
) -> RawMosaicBuffer {
    let fm_inv = inv3(fm);
    let black = 1024.0f64;
    let white = 65_535.0f64;
    let span = white - black;
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let rgb = lin_srgb[(y * w + x) as usize];
            let xyz =
                linear_srgb_to_xyz_d50([f64::from(rgb[0]), f64::from(rgb[1]), f64::from(rgb[2])]);
            let wb = mv3(fm_inv, xyz);
            let ch = bayer_channel_at(CfaPattern::Rggb, x, y)
                .unwrap()
                .rgb_index();
            let cam = (wb[ch] * neutral[ch] * sensor_gain).clamp(0.0, 1.0);
            samples.push((black + cam * span).round().clamp(0.0, white) as u16);
        }
    }
    RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::new(16).unwrap(), samples).unwrap()
}

fn roundtrip_jpeg_if_enabled(
    ctx: &ImgContext,
    w: u32,
    h: u32,
    srgb_rgba: &[[f32; 4]],
) -> Vec<[f32; 4]> {
    #[cfg(feature = "jpeg_encode")]
    {
        let mut rgb8 = Vec::with_capacity((w * h * 3) as usize);
        for px in srgb_rgba {
            rgb8.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb8.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb8.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        let spec = libimg::ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        let jpg = libimg::codec::encode_jpeg_with_options(
            &spec,
            &rgb8,
            libimg::codec::JpegEncodeOptions {
                quality: 98,
                subsampling: libimg::codec::JpegSubsampling::S444,
            },
        )
        .unwrap();
        let dec = ctx.decode_bytes(&jpg).unwrap();
        dec.to_rgba_f32().unwrap()
    }
    #[cfg(not(feature = "jpeg_encode"))]
    {
        let _ = (ctx, w, h);
        srgb_rgba.to_vec()
    }
}

#[test]
fn e2e_camera_a_dual_illuminant_cfa_raw_to_camera_b_film_sim_jpeg() {
    let budget = ResourceBudget::default();
    let ctx = ImgContext::new(budget.clone()).unwrap();

    // Wide-gamut (ProPhoto-like) sensor ForwardMatrices so the entire sRGB cube
    // maps to strictly positive camera RGB without negative CFA clipping.
    // Camera A: distinct dual-illuminant CFA (StdA vs D65).
    let fm_a_stda = [
        [0.7200, 0.1700, CIE_D50_XYZ[0] - 0.8900],
        [0.2700, 0.7200, CIE_D50_XYZ[1] - 0.9900],
        [0.0050, 0.0150, CIE_D50_XYZ[2] - 0.0200],
    ];
    let fm_a_d65 = [
        [0.6400, 0.2300, CIE_D50_XYZ[0] - 0.8700],
        [0.2300, 0.7500, CIE_D50_XYZ[1] - 0.9800],
        [0.0050, 0.0250, CIE_D50_XYZ[2] - 0.0300],
    ];
    let n_a_stda = [0.84, 1.0, 0.35];
    let n_a_d65 = [0.47, 1.0, 0.66];

    // Camera B: different CFA spectral sensitivity (D65).
    let fm_b_d65 = [
        [0.6800, 0.2000, CIE_D50_XYZ[0] - 0.8800],
        [0.2500, 0.7350, CIE_D50_XYZ[1] - 0.9850],
        [0.0020, 0.0100, CIE_D50_XYZ[2] - 0.0120],
    ];
    let n_b_d65 = [0.53, 1.0, 0.59];

    // Stage 1 (T1): Fit Camera A dual-illuminant .dcp & Camera B .dcp, roundtrip via .dcp bytes.
    // Use baseline_exposure = +1.0 EV with sensor_gain = 0.5 to keep highlights below 0.98 clip.
    let dcp_opts = SensorDcpOptions {
        name: Some("CamA T1"),
        unique_camera_model: Some("CamA"),
        baseline_exposure: 1.0,
        matrix: SensorFitOptions {
            ridge: 1.0e-6,
            ..SensorFitOptions::default()
        },
    };
    let pa_a = synth_cc24_patches(fm_a_stda, n_a_stda);
    let pa_d = synth_cc24_patches(fm_a_d65, n_a_d65);
    assert_eq!(pa_a.len(), 24);
    assert_eq!(pa_d.len(), 24);
    let dcp_a_bytes = fit_sensor_dcp(
        &IlluminantCalibration {
            illuminant: CalibrationIlluminant::StdA,
            patches: &pa_a,
            camera_neutral: Some([n_a_stda[0] as f32, n_a_stda[1] as f32, n_a_stda[2] as f32]),
        },
        Some(&IlluminantCalibration {
            illuminant: CalibrationIlluminant::D65,
            patches: &pa_d,
            camera_neutral: Some([n_a_d65[0] as f32, n_a_d65[1] as f32, n_a_d65[2] as f32]),
        }),
        &dcp_opts,
    )
    .unwrap()
    .profile
    .to_dcp_bytes()
    .unwrap();
    let dcp_a = DngCameraProfile::from_dcp_bytes(&dcp_a_bytes, &budget).unwrap();

    let pb_d = synth_cc24_patches(fm_b_d65, n_b_d65);
    let dcp_b = fit_sensor_dcp(
        &IlluminantCalibration {
            illuminant: CalibrationIlluminant::D65,
            patches: &pb_d,
            camera_neutral: Some([n_b_d65[0] as f32, n_b_d65[1] as f32, n_b_d65[2] as f32]),
        },
        None,
        &SensorDcpOptions {
            name: Some("CamB T1"),
            ..dcp_opts
        },
    )
    .unwrap()
    .profile;

    // Stage 2 + 4 (T2): Capture 9 smooth 32x32 (R, G) color-cube slices across B = 0..=1
    // as same-camera (Camera B CFA RAW, Camera B JPEG) pairs (smooth so demosaicing
    // and JPEG 8x8 DCT behave like a real defocused display color-cube capture!).
    let (sw, sh) = (32u32, 32u32);
    let dev_b = DevelopParams {
        algorithm: DemosaicAlgorithm::MalvarHeCutler,
        black_level: [1024.0; 4],
        white_level: [65_535.0; 4],
        as_shot_neutral: [n_b_d65[0] as f32, n_b_d65[1] as f32, n_b_d65[2] as f32],
        color_matrix_1: dcp_b.color_matrix_1,
        clamp_output: false,
        ..DevelopParams::default()
    };
    let mut b_mosaics = Vec::new();
    let mut b_jpegs = Vec::new();
    for ib in 0..9 {
        let bs = (ib as f32) / 8.0;
        let mut lin = Vec::with_capacity((sw * sh) as usize);
        let mut jpg_in = Vec::with_capacity((sw * sh) as usize);
        for y in 0..sh {
            let gs = (y as f32) / ((sh - 1) as f32);
            for x in 0..sw {
                let rs = (x as f32) / ((sw - 1) as f32);
                let rgb = [
                    srgb_to_linear_channel(rs),
                    srgb_to_linear_channel(gs),
                    srgb_to_linear_channel(bs),
                ];
                lin.push(rgb);
                let fs = camera_b_film_sim_srgb(rgb);
                jpg_in.push([fs[0], fs[1], fs[2], 1.0]);
            }
        }
        b_mosaics.push(render_bayer_16(sw, sh, &lin, fm_b_d65, n_b_d65, 0.5));
        b_jpegs.push(roundtrip_jpeg_if_enabled(&ctx, sw, sh, &jpg_in));
    }
    let raw_pairs: Vec<RawStylePair<'_>> = b_mosaics
        .iter()
        .zip(b_jpegs.iter())
        .map(|(m, j)| RawStylePair {
            mosaic: m,
            develop: &dev_b,
            target_rgba: j,
            target_color_space: LutColorSpace::Srgb,
        })
        .collect();

    let fitted = ctx
        .fit_style_from_raw_pairs(&raw_pairs, Some(&dcp_b), &LookFitOptions::multi_pair())
        .unwrap();
    assert_eq!(fitted.profile.default_apply_mode, AdaptiveApplyMode::Static);
    assert!(
        fitted.profile.spatial_stages().is_identity(),
        "pure-color E2E sweep hallucinated spatial stages: {:?}",
        fitted.profile.spatial_stages()
    );

    // Serialize & reload StyleProfile (TOML) and residual 3D LUT (.cube).
    let recipe_toml = fitted.profile.to_toml_string().unwrap();
    let profile = StyleProfile::from_toml_str(&recipe_toml).unwrap();
    let cube_bytes = fitted
        .residual_lut
        .clone()
        .with_title(Some("CamB Film Sim Residual"))
        .unwrap()
        .to_cube_bytes_with_options(
            &CubeWriteOptions {
                color_space: None,
                comments: &["Stage 4b residual LUT"],
            },
            &budget,
        )
        .unwrap();
    let lut: CubeLut = parse_cube_lut(&cube_bytes, &budget).unwrap();
    assert_eq!(lut.color_space(), Some(LutColorSpace::Srgb));
    assert_eq!(lut.title(), Some("CamB Film Sim Residual"));

    // Build an 8x8 (64-patch) held-out random scene chart (16x16 px per patch)
    // and evaluate Camera A CFA RAW -> T1 (.dcp) -> WB -> T2 (.cube) under
    // StdA, D65, and intermediate ~4000 K (mired-interpolated)!
    let mut rng = 0x0bad_c0de_2026;
    let mut hold_colors = Vec::with_capacity(64);
    for _ in 0..64 {
        hold_colors.push([
            srgb_to_linear_channel(0.03 + 0.92 * lcg_next(&mut rng)),
            srgb_to_linear_channel(0.03 + 0.92 * lcg_next(&mut rng)),
            srgb_to_linear_channel(0.03 + 0.92 * lcg_next(&mut rng)),
        ]);
    }
    let cell = 16usize;
    let (cw, ch) = (8 * cell, 8 * cell);
    let mut chart_lin = vec![[0.0f32; 3]; cw * ch];
    let mut hold_tgt_lin = Vec::with_capacity(64);
    for r in 0..8 {
        for c in 0..8 {
            let rgb = hold_colors[r * 8 + c];
            let fs = camera_b_film_sim_srgb(rgb);
            hold_tgt_lin.push([
                srgb_to_linear_channel(fs[0]),
                srgb_to_linear_channel(fs[1]),
                srgb_to_linear_channel(fs[2]),
            ]);
            for dy in 0..cell {
                for dx in 0..cell {
                    chart_lin[(r * cell + dy) * cw + c * cell + dx] = rgb;
                }
            }
        }
    }

    let n_mid = [0.64, 1.0, 0.50];
    let w_mid = dcp_a
        .resolve_transform([n_mid[0] as f32, n_mid[1] as f32, n_mid[2] as f32])
        .unwrap()
        .illuminant2_weight;
    let fm_a_mid = lerp_mat3(fm_a_stda, fm_a_d65, w_mid);

    let sample_opts = ChartSampleOptions {
        rows: 8,
        cols: 8,
        margin: 0.30,
        clip_high: 1.01,
        ..ChartSampleOptions::colorchecker_classic(ChartGeometry::full_image(cw as u32, ch as u32))
    };

    for (label, fm_a, neutral_a) in [
        ("StdA", fm_a_stda, n_a_stda),
        ("Mid4000K", fm_a_mid, n_mid),
        ("D65", fm_a_d65, n_a_d65),
    ] {
        let mosaic_a = render_bayer_16(cw as u32, ch as u32, &chart_lin, fm_a, neutral_a, 0.5);
        let dev_a = DevelopParams {
            algorithm: DemosaicAlgorithm::MalvarHeCutler,
            black_level: [1024.0; 4],
            white_level: [65_535.0; 4],
            as_shot_neutral: [
                neutral_a[0] as f32,
                neutral_a[1] as f32,
                neutral_a[2] as f32,
            ],
            color_matrix_1: dcp_a.color_matrix_1,
            clamp_output: true,
            ..DevelopParams::default()
        };
        let apply = RawStyleApply {
            profile: &profile,
            residual_lut: Some(&lut),
            dcp_override: Some(&dcp_a),
            options: StyleApplyOptions::with_mode(AdaptiveApplyMode::Static),
        };
        let (img, _rep) = ctx
            .develop_raw_with_style(&mosaic_a, &dev_a, &apply)
            .unwrap();
        assert_eq!(img.spec.format, PixelFormat::RGBA_F32);
        assert_eq!(img.spec.color.transfer, TransferFn::Linear);
        let rgba = img.to_rgba_f32().unwrap();

        let sampled =
            sample_chart_patches(cw as u32, ch as u32, &rgba, &sample_opts, &budget).unwrap();
        assert!(sampled.iter().all(|p| p.is_valid()));
        let pred: Vec<[f32; 3]> = sampled.iter().map(|p| p.rgb).collect();
        let report =
            evaluate_color_match(&pred, &hold_tgt_lin, ColorMatchOptions::default(), &budget)
                .unwrap();
        eprintln!(
            "E2E_A_TO_B_{label} mean_de={:.4} p95={:.4} max={:.4} psnr={:?}",
            report.mean_de2000, report.p95_de2000, report.max_de2000, report.psnr_db
        );
        assert!(
            report.mean_de2000 < 1.0,
            "{label}: expected mean dE2000 < 1.0, got {:.4}",
            report.mean_de2000
        );

        // Safe vs SIMD parity through ImgContext.
        let ctx_simd = ImgContext::new(budget.clone())
            .unwrap()
            .with_simd_enabled(true);
        let (img_simd, _) = ctx_simd
            .develop_raw_with_style(&mosaic_a, &dev_a, &apply)
            .unwrap();
        let rgba_simd = img_simd.to_rgba_f32().unwrap();
        let max_diff = rgba
            .iter()
            .zip(rgba_simd.iter())
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1.0e-5, "{label}: safe vs SIMD diff {max_diff}");
    }

    // Also verify ImgContext::apply_style_profile_rgba_f32 on a +1.75 EV buffer.
    let mut hot = vec![[0.2f32, 0.2, 0.2, 1.0], [3.36, 3.10, 2.90, 1.0]];
    let rep = ctx
        .apply_style_profile_rgba_f32(
            2,
            1,
            &mut hot,
            &RawStyleApply {
                profile: &profile,
                residual_lut: Some(&lut),
                dcp_override: None,
                options: StyleApplyOptions::with_mode(AdaptiveApplyMode::HighlightsOnly),
            },
        )
        .unwrap();
    assert_eq!(rep.look.output_headroom.clipped_fraction, 0.0);
    assert!(rep.look.output_headroom.peak_max <= profile.raw_edit.target_highlight_ceiling + 0.03);
}

fn build_six_stage_scene(w: usize, h: usize, held_out: bool) -> Vec<[f32; 3]> {
    // Neutral/warm midtone backdrop covering center and all 4 corners so radial
    // vignette is observable across r in [0, 1].
    let bg = if held_out { 0.24f32 } else { 0.22f32 };
    let mut img = vec![[bg, bg, bg]; w * h];

    let fill_rect = |buf: &mut [[f32; 3]], rect: (usize, usize, usize, usize), rgb: [f32; 3]| {
        let (x0, y0, x1, y1) = rect;
        for y in y0..y1 {
            for x in x0..x1 {
                buf[y * w + x] = rgb;
            }
        }
    };

    // Flat shadow, midtone, and highlight patches for luminance-keyed grain
    // (placed away from corners and bright halation spot).
    let (sh_x, hi_x) = if held_out { (112, 36) } else { (36, 112) };
    fill_rect(&mut img, (sh_x, 28, sh_x + 40, 68), [0.035, 0.035, 0.035]);
    fill_rect(&mut img, (hi_x, 28, hi_x + 40, 68), [0.52, 0.52, 0.52]);

    // Dark surround with a bright highlight core (for linear bloom + halation).
    let (hx, hy) = if held_out {
        (132usize, 132usize)
    } else {
        (60usize, 132usize)
    };
    fill_rect(
        &mut img,
        (hx - 28, hy - 28, hx + 28, hy + 28),
        [0.03, 0.03, 0.03],
    );
    fill_rect(
        &mut img,
        (hx - 8, hy - 8, hx + 8, hy + 8),
        [0.98, 0.98, 0.98],
    );

    // Mid-frequency sinusoidal texture patch (period ~ 20 px, for Stage 5a clarity).
    let (cx0, cy0) = if held_out {
        (28usize, 96usize)
    } else {
        (104usize, 96usize)
    };
    let period = if held_out { 18.0f32 } else { 20.0f32 };
    for y in cy0..cy0 + 44 {
        for x in cx0..cx0 + 56 {
            let phase_x = core::f32::consts::TAU * ((x - cx0) as f32) / period;
            let phase_y = core::f32::consts::TAU * ((y - cy0) as f32) / period;
            let v = (0.28 + 0.09 * phase_x.sin() * phase_y.cos()).clamp(0.08, 0.55);
            img[y * w + x] = [v, v, v];
        }
    }

    // High-frequency crisp bar grating (period 6 px, for Stage 5b sharpen).
    let (sx0, sy0) = if held_out {
        (28usize, 144usize)
    } else {
        (104usize, 144usize)
    };
    for y in sy0..sy0 + 24 {
        for x in sx0..sx0 + 56 {
            let v = if ((x - sx0) / 3) % 2 == 0 { 0.14 } else { 0.42 };
            img[y * w + x] = [v, v, v];
        }
    }

    // Smooth tonal & color ramp strip (for Stage 2/4 tone + color transfer).
    for y in 74..90 {
        let v = ((y - 74) as f32) / 15.0;
        for x in 36..156 {
            let u = ((x - 36) as f32) / 119.0;
            let base = 0.02 + 0.72 * u;
            let rgb = [
                (base * (1.0 + 0.25 * (v - 0.5))).clamp(0.01, 0.85),
                base,
                (base * (1.0 - 0.25 * (v - 0.5))).clamp(0.01, 0.85),
            ];
            img[y * w + x] = rgb;
        }
    }
    img
}

fn apply_target_six_stage_look(
    w: u32,
    h: u32,
    src_lin: &[[f32; 4]],
    with_grain: bool,
    grain_seed: u32,
    budget: &ResourceBudget,
) -> Vec<[f32; 4]> {
    let mut buf = src_lin.to_vec();
    // Stage 2: mild warm balance + soft highlight shoulder.
    let hc = HighlightCompression {
        knee: 0.65,
        ceiling: 0.92,
        rolloff: 1.5,
        chroma_preserve: 0.75,
    };
    for px in &mut buf {
        let c = hc.apply_rgb([px[0] * 1.04, px[1], px[2] * 0.96]);
        px[0] = c[0];
        px[1] = c[1];
        px[2] = c[2];
        px[3] = 1.0;
    }
    // Stage 3a: radial optical vignette.
    apply_vignette_rgba_f32(
        w,
        h,
        &mut buf,
        &VignetteStage {
            k2: -0.45,
            k4: 0.05,
            center: [0.5, 0.5],
        },
        budget,
    )
    .unwrap();
    // Stage 3b: linear-light bloom + warm red-orange halation.
    apply_halation_rgba_f32(
        w,
        h,
        &mut buf,
        &HalationStage {
            threshold: 0.60,
            bloom_strength: 0.35,
            bloom_radius: 10.0,
            halation_strength: 0.70,
            halation_radius: 4.0,
            tint: [1.0, 0.25, 0.05],
        },
        budget,
    )
    .unwrap();
    // Stage 4: gentle film S-curve + warm-highlight/cool-shadow grade in sRGB.
    for px in &mut buf {
        let mut s = [
            linear_to_srgb_channel(px[0].clamp(0.0, 1.0)),
            linear_to_srgb_channel(px[1].clamp(0.0, 1.0)),
            linear_to_srgb_channel(px[2].clamp(0.0, 1.0)),
        ];
        for v in &mut s {
            let sm = *v * *v * (3.0 - 2.0 * *v);
            *v = (0.015 + 0.95 * (0.78 * *v + 0.22 * sm)).clamp(0.0, 1.0);
        }
        let y = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
        let warm = (y - 0.5).clamp(-0.5, 0.5);
        px[0] = srgb_to_linear_channel((s[0] + 0.03 * warm).clamp(0.0, 1.0));
        px[1] = srgb_to_linear_channel(s[1]);
        px[2] = srgb_to_linear_channel((s[2] - 0.03 * warm).clamp(0.0, 1.0));
    }
    // Stage 5a: edge-preserving clarity.
    apply_clarity_rgba_f32(
        w,
        h,
        &mut buf,
        &ClarityStage {
            amount: 0.55,
            radius: 8.0,
            edge_eps: 0.04,
        },
        budget,
    )
    .unwrap();
    // Stage 5b: high-frequency acutance / sharpening.
    apply_sharpen_rgba_f32(
        w,
        h,
        &mut buf,
        &SharpenStage {
            amount: 0.65,
            radius: 1.0,
            threshold: 0.01,
        },
        budget,
    )
    .unwrap();
    // Stage 6: luminance-keyed spatially correlated film grain.
    if with_grain {
        apply_grain_rgba_f32(
            w,
            h,
            &mut buf,
            &GrainStage {
                strength: 0.038,
                size: 1.5,
                shadow_weight: 1.7,
                midtone_weight: 1.0,
                highlight_weight: 0.3,
                chroma_ratio: 0.35,
                seed: grain_seed,
            },
            None,
            budget,
        )
        .unwrap();
    }
    buf
}

fn rect_mean_rgb(img: &[[f32; 4]], w: usize, rect: (usize, usize, usize, usize)) -> [f64; 3] {
    let (x0, y0, x1, y1) = rect;
    let mut sum = [0.0f64; 3];
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img[y * w + x];
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
            n += 1;
        }
    }
    let inv = 1.0 / (n as f64);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn rect_srgb_std(img: &[[f32; 4]], w: usize, rect: (usize, usize, usize, usize)) -> f64 {
    let (x0, y0, x1, y1) = rect;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let s = f64::from(linear_to_srgb_channel(img[y * w + x][1]));
            sum += s;
            sum2 += s * s;
            n += 1;
        }
    }
    let m = sum / (n as f64);
    (sum2 / (n as f64) - m * m).max(0.0).sqrt()
}

fn rect_srgb_diff_std(
    a: &[[f32; 4]],
    b: &[[f32; 4]],
    w: usize,
    rect: (usize, usize, usize, usize),
) -> f64 {
    let (x0, y0, x1, y1) = rect;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = y * w + x;
            for c in 0..3 {
                let d = f64::from(linear_to_srgb_channel(a[i][c]))
                    - f64::from(linear_to_srgb_channel(b[i][c]));
                sum += d;
                sum2 += d * d;
                n += 1;
            }
        }
    }
    let m = sum / (n as f64);
    (sum2 / (n as f64) - m * m).max(0.0).sqrt()
}

fn halo_ring_mean(
    img: &[[f32; 4]],
    w: usize,
    cx: usize,
    cy: usize,
    r_in: usize,
    r_out: usize,
) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    let mut n = 0usize;
    for y in (cy - r_out)..=(cy + r_out) {
        for x in (cx - r_out)..=(cx + r_out) {
            let d = x.abs_diff(cx).max(y.abs_diff(cy));
            if d >= r_in && d <= r_out {
                let p = img[y * w + x];
                sum[0] += f64::from(p[0]);
                sum[1] += f64::from(p[1]);
                sum[2] += f64::from(p[2]);
                n += 1;
            }
        }
    }
    let inv = 1.0 / (n as f64);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

#[test]
fn e2e_single_pair_six_stage_raw_to_jpeg_style_recovery() {
    let budget = ResourceBudget::default();
    let ctx = ImgContext::new(budget.clone()).unwrap();

    // Stage 1 (T1): synthetic 16-bit CFA camera calibrated via CC24 -> .dcp.
    let fm = [
        [0.6600, 0.2100, CIE_D50_XYZ[0] - 0.8700],
        [0.2400, 0.7400, CIE_D50_XYZ[1] - 0.9800],
        [0.0030, 0.0120, CIE_D50_XYZ[2] - 0.0150],
    ];
    let neutral = [0.52, 1.0, 0.61];
    let patches = synth_cc24_patches(fm, neutral);
    let dcp = fit_sensor_dcp(
        &IlluminantCalibration {
            illuminant: CalibrationIlluminant::D65,
            patches: &patches,
            camera_neutral: Some([neutral[0] as f32, neutral[1] as f32, neutral[2] as f32]),
        },
        None,
        &SensorDcpOptions {
            name: Some("SixStageCam"),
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
        black_level: [1024.0; 4],
        white_level: [65_535.0; 4],
        as_shot_neutral: [neutral[0] as f32, neutral[1] as f32, neutral[2] as f32],
        color_matrix_1: dcp.color_matrix_1,
        clamp_output: false,
        ..DevelopParams::default()
    };
    let mut dev_dcp = dev.clone();
    dev_dcp.smart_raw.dcp_profile = Some(Box::new(dcp.clone()));

    let (w, h) = (192usize, 192usize);
    let (wu, hu) = (w as u32, h as u32);

    // Synthesize ONE (RAW, JPEG) training pair with all 6 stages active.
    let train_scene = build_six_stage_scene(w, h, false);
    let train_mosaic = render_bayer_16(wu, hu, &train_scene, fm, neutral, 0.5);
    let train_dev = develop_raw_pixels_with_simd(&train_mosaic, &dev_dcp, &budget, false).unwrap();
    let train_tgt_lin = apply_target_six_stage_look(wu, hu, &train_dev, true, 777, &budget);
    let train_tgt_srgb: Vec<[f32; 4]> = train_tgt_lin
        .iter()
        .map(|p| {
            [
                linear_to_srgb_channel(p[0]).clamp(0.0, 1.0),
                linear_to_srgb_channel(p[1]).clamp(0.0, 1.0),
                linear_to_srgb_channel(p[2]).clamp(0.0, 1.0),
                1.0,
            ]
        })
        .collect();
    let train_jpeg = roundtrip_jpeg_if_enabled(&ctx, wu, hu, &train_tgt_srgb);

    let pair = RawStylePair {
        mosaic: &train_mosaic,
        develop: &dev,
        target_rgba: &train_jpeg,
        target_color_space: LutColorSpace::Srgb,
    };
    let fitted = ctx
        .fit_style_from_raw_pairs(
            &[pair],
            Some(&dcp),
            &LookFitOptions {
                grain_seed: 2026,
                ..LookFitOptions::single_pair()
            },
        )
        .unwrap();
    let color_only = ctx
        .fit_style_from_raw_pairs(
            &[pair],
            Some(&dcp),
            &LookFitOptions {
                fit_spatial: false,
                ..LookFitOptions::single_pair()
            },
        )
        .unwrap();

    // Roundtrip StyleProfile (TOML) and residual 3D LUT (.cube).
    let profile = StyleProfile::from_toml_str(&fitted.profile.to_toml_string().unwrap()).unwrap();
    let lut = parse_cube_lut(
        &fitted.residual_lut.to_cube_bytes(&budget).unwrap(),
        &budget,
    )
    .unwrap();

    eprintln!(
        "E2E_6STAGE_FIT vig={:?} hal={:?} cl={:?} sh={:?} gr={:?}",
        profile.vignette, profile.halation, profile.clarity, profile.sharpen, profile.grain
    );
    let fv = profile.vignette.expect("expected fitted vignette");
    let fh = profile.halation.expect("expected fitted halation");
    let fc = profile.clarity.expect("expected fitted clarity");
    let fs = profile.sharpen.expect("expected fitted sharpen");
    let fg = profile.grain.expect("expected fitted grain");
    assert_eq!(fg.seed, 2026);
    assert!(fv.k2 < -0.2, "vig={fv:?}");
    assert!(
        fh.halation_strength > 0.05 || fh.bloom_strength > 0.05,
        "hal={fh:?}"
    );
    assert!(fc.amount > 0.15, "cl={fc:?}");
    assert!(fs.amount > 0.15, "sh={fs:?}");
    assert!(fg.size > 1.15 && fg.size < 2.5, "gr={fg:?}");
    assert!(
        fg.chroma_ratio > 0.15 && fg.chroma_ratio < 0.65,
        "gr={fg:?}"
    );

    // Evaluate on a HELD-OUT 192x192 CFA RAW scene (different layout & frequencies).
    let hold_scene = build_six_stage_scene(w, h, true);
    let hold_mosaic = render_bayer_16(wu, hu, &hold_scene, fm, neutral, 0.5);
    let hold_dev = develop_raw_pixels_with_simd(&hold_mosaic, &dev_dcp, &budget, false).unwrap();
    let hold_tgt_clean = apply_target_six_stage_look(wu, hu, &hold_dev, false, 0, &budget);
    let hold_tgt_grain = apply_target_six_stage_look(wu, hu, &hold_dev, true, 999, &budget);

    let mut profile_no_grain = profile.clone();
    profile_no_grain.grain = None;
    let (pred_clean_img, _) = ctx
        .develop_raw_with_style(
            &hold_mosaic,
            &dev,
            &RawStyleApply {
                profile: &profile_no_grain,
                residual_lut: Some(&lut),
                dcp_override: None,
                options: StyleApplyOptions::with_mode(AdaptiveApplyMode::Static),
            },
        )
        .unwrap();
    let pred_clean = pred_clean_img.to_rgba_f32().unwrap();

    let (co_img, _) = ctx
        .develop_raw_with_style(
            &hold_mosaic,
            &dev,
            &RawStyleApply {
                profile: &color_only.profile,
                residual_lut: Some(&color_only.residual_lut),
                dcp_override: None,
                options: StyleApplyOptions::with_mode(AdaptiveApplyMode::Static),
            },
        )
        .unwrap();
    let co_clean = co_img.to_rgba_f32().unwrap();

    // Determinism across fixed grain seeds + distinct output on seed override.
    let (pred_g1_img, _) = ctx
        .develop_raw_with_style(
            &hold_mosaic,
            &dev,
            &RawStyleApply {
                profile: &profile,
                residual_lut: Some(&lut),
                dcp_override: None,
                options: StyleApplyOptions::with_mode(AdaptiveApplyMode::Static),
            },
        )
        .unwrap();
    let (pred_g2_img, _) = ctx
        .develop_raw_with_style(
            &hold_mosaic,
            &dev,
            &RawStyleApply {
                profile: &profile,
                residual_lut: Some(&lut),
                dcp_override: None,
                options: StyleApplyOptions {
                    mode: Some(AdaptiveApplyMode::Static),
                    grain_seed: Some(2026),
                    ..StyleApplyOptions::default()
                },
            },
        )
        .unwrap();
    let (pred_g3_img, _) = ctx
        .develop_raw_with_style(
            &hold_mosaic,
            &dev,
            &RawStyleApply {
                profile: &profile,
                residual_lut: Some(&lut),
                dcp_override: None,
                options: StyleApplyOptions {
                    mode: Some(AdaptiveApplyMode::Static),
                    grain_seed: Some(4242),
                    ..StyleApplyOptions::default()
                },
            },
        )
        .unwrap();
    let pred_g1 = pred_g1_img.to_rgba_f32().unwrap();
    let pred_g2 = pred_g2_img.to_rgba_f32().unwrap();
    let pred_g3 = pred_g3_img.to_rgba_f32().unwrap();
    assert_eq!(pred_g1, pred_g2, "fixed grain seed must be bit-exact");
    assert_ne!(pred_g1, pred_g3, "grain_seed override must change grain");

    // 1. Corner falloff (Stage 3a vignette) on held-out midtone backdrop.
    let corner_ratio = |im: &[[f32; 4]]| {
        let ctr = rect_mean_rgb(im, w, (84, 36, 108, 60))[1];
        let c0 = rect_mean_rgb(im, w, (4, 4, 20, 20))[1];
        let c1 = rect_mean_rgb(im, w, (172, 4, 188, 20))[1];
        let c2 = rect_mean_rgb(im, w, (4, 172, 20, 188))[1];
        let c3 = rect_mean_rgb(im, w, (172, 172, 188, 188))[1];
        0.25 * (c0 + c1 + c2 + c3) / ctr
    };
    let (vr_tgt, vr_pred, vr_co) = (
        corner_ratio(&hold_tgt_clean),
        corner_ratio(&pred_clean),
        corner_ratio(&co_clean),
    );

    // 2. Bloom/halation halo (Stage 3b) around held-out bright core at (132, 132).
    let halo_excess = |im: &[[f32; 4]]| {
        let near = halo_ring_mean(im, w, 132, 132, 10, 14);
        let far = halo_ring_mean(im, w, 132, 132, 22, 25);
        [near[0] - far[0], near[1] - far[1], near[2] - far[2]]
    };
    let (he_tgt, he_pred, he_co) = (
        halo_excess(&hold_tgt_clean),
        halo_excess(&pred_clean),
        halo_excess(&co_clean),
    );

    // 3 & 4. Stage 5a clarity (mid-frequency) and Stage 5b sharpen (high-frequency)
    // measured both against the Stage-5-ablated profile (so a pointwise LUT
    // cannot mask the comparison by over-steepening the global tone curve) and
    // on a held-out crisp step edge whose overshoot a pointwise color-only
    // transform cannot boost beyond the demosaiced baseline.
    let mut profile_no_s5 = profile_no_grain.clone();
    profile_no_s5.clarity = None;
    profile_no_s5.sharpen = None;
    let mut pred_no_s5 = hold_dev.clone();
    ctx.apply_style_profile_rgba_f32(
        wu,
        hu,
        &mut pred_no_s5,
        &RawStyleApply {
            profile: &profile_no_s5,
            residual_lut: Some(&lut),
            dcp_override: None,
            options: StyleApplyOptions::with_mode(AdaptiveApplyMode::Static),
        },
    )
    .unwrap();
    let cl_rect = (36, 104, 76, 132);
    let (cl_tgt, cl_pred, cl_no_s5) = (
        rect_srgb_std(&hold_tgt_clean, w, cl_rect),
        rect_srgb_std(&pred_clean, w, cl_rect),
        rect_srgb_std(&pred_no_s5, w, cl_rect),
    );
    let sh_rect = (36, 148, 76, 164);
    let (sh_tgt, sh_pred, sh_no_s5) = (
        rect_srgb_std(&hold_tgt_clean, w, sh_rect),
        rect_srgb_std(&pred_clean, w, sh_rect),
        rect_srgb_std(&pred_no_s5, w, sh_rect),
    );
    // Held-out step-edge overshoot on the flat highlight patch boundary (x = 76,
    // 0.52 -> 0.24): compare bright edge column x=75 minus interior x=60 (sRGB).
    let edge_overshoot = |im: &[[f32; 4]]| {
        let edge = linear_to_srgb_channel(rect_mean_rgb(im, w, (74, 38, 76, 58))[1] as f32);
        let inner = linear_to_srgb_channel(rect_mean_rgb(im, w, (56, 38, 64, 58))[1] as f32);
        f64::from(edge - inner)
    };
    let (eo_tgt, eo_pred, eo_co) = (
        edge_overshoot(&hold_tgt_clean),
        edge_overshoot(&pred_clean),
        edge_overshoot(&co_clean),
    );

    // 5. Luminance-stratified flat-patch film grain (Stage 6).
    let (r_sh, r_mid, r_hi) = ((118, 34, 146, 62), (82, 34, 106, 62), (42, 34, 70, 62));
    let gt = (
        rect_srgb_diff_std(&hold_tgt_grain, &hold_tgt_clean, w, r_sh),
        rect_srgb_diff_std(&hold_tgt_grain, &hold_tgt_clean, w, r_mid),
        rect_srgb_diff_std(&hold_tgt_grain, &hold_tgt_clean, w, r_hi),
    );
    let gp = (
        rect_srgb_diff_std(&pred_g1, &pred_clean, w, r_sh),
        rect_srgb_diff_std(&pred_g1, &pred_clean, w, r_mid),
        rect_srgb_diff_std(&pred_g1, &pred_clean, w, r_hi),
    );

    // 6. Held-out overall quality (grain-free 6-stage vs color-only).
    let rep_6 = evaluate_color_match_rgba_f32(
        wu,
        hu,
        &pred_clean,
        &hold_tgt_clean,
        ColorMatchOptions::default(),
        &budget,
    )
    .unwrap();
    let rep_co = evaluate_color_match_rgba_f32(
        wu,
        hu,
        &co_clean,
        &hold_tgt_clean,
        ColorMatchOptions::default(),
        &budget,
    )
    .unwrap();

    eprintln!(
        "E2E_6STAGE_HOLDOUT vig=({vr_tgt:.3}/{vr_pred:.3}/co={vr_co:.3}) halo_r=({:.4}/{:.4}/co={:.4}) halo_b=({:.4}/{:.4}) cl=({cl_tgt:.4}/{cl_pred:.4}/no_s5={cl_no_s5:.4}) sh=({sh_tgt:.4}/{sh_pred:.4}/no_s5={sh_no_s5:.4}) edge_ov=({eo_tgt:.4}/{eo_pred:.4}/co={eo_co:.4}) grain_tgt=({:.4},{:.4},{:.4}) grain_pred=({:.4},{:.4},{:.4}) de=({:.3} vs co={:.3}) psnr=({:?} vs co={:?})",
        he_tgt[0],
        he_pred[0],
        he_co[0],
        he_tgt[2],
        he_pred[2],
        gt.0,
        gt.1,
        gt.2,
        gp.0,
        gp.1,
        gp.2,
        rep_6.mean_de2000,
        rep_co.mean_de2000,
        rep_6.psnr_db,
        rep_co.psnr_db,
    );

    assert!(
        (vr_pred - vr_tgt).abs() < 0.08 && (vr_pred - vr_tgt).abs() < 0.4 * (vr_co - vr_tgt).abs()
    );
    assert!(he_pred[0] > 0.015 && he_pred[0] > he_pred[2] * 1.3 && he_pred[2] > 0.003);
    assert!((he_pred[0] - he_tgt[0]).abs() < 0.6 * (he_co[0] - he_tgt[0]).abs());
    assert!(cl_pred > cl_no_s5 * 1.15 && (cl_pred - cl_tgt).abs() < 0.015);
    assert!(
        sh_pred > sh_no_s5 * 1.15 && (sh_pred - sh_tgt).abs() < 0.5 * (sh_no_s5 - sh_tgt).abs()
    );
    assert!(eo_pred > eo_co + 0.02 && (eo_pred - eo_tgt).abs() < 0.6 * (eo_co - eo_tgt).abs());
    assert!(
        gp.0 > gp.1 * 1.15 && gp.1 > gp.2 * 1.15,
        "grain not luma-stratified: {gp:?}"
    );
    assert!(
        (gp.1 - gt.1).abs() < 0.015,
        "mid grain mismatch: pred={gp:?} tgt={gt:?}"
    );
    assert!(rep_6.mean_de2000 < 0.5 * rep_co.mean_de2000);

    // 7. ImgContext::apply_style_profile_rgba_f32 matches develop_raw_with_style
    // and safe-vs-SIMD parity holds when `simd` is enabled.
    let mut direct = hold_dev.clone();
    ctx.apply_style_profile_rgba_f32(
        wu,
        hu,
        &mut direct,
        &RawStyleApply {
            profile: &profile,
            residual_lut: Some(&lut),
            dcp_override: None,
            options: StyleApplyOptions::with_mode(AdaptiveApplyMode::Static),
        },
    )
    .unwrap();
    let direct_diff = direct
        .iter()
        .zip(pred_g1.iter())
        .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
        .fold(0.0f32, f32::max);
    assert!(
        direct_diff <= 1.0e-5,
        "direct vs develop diff {direct_diff}"
    );

    let ctx_simd = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);
    let (simd_img, _) = ctx_simd
        .develop_raw_with_style(
            &hold_mosaic,
            &dev,
            &RawStyleApply {
                profile: &profile,
                residual_lut: Some(&lut),
                dcp_override: None,
                options: StyleApplyOptions::with_mode(AdaptiveApplyMode::Static),
            },
        )
        .unwrap();
    let simd_rgba = simd_img.to_rgba_f32().unwrap();
    let simd_diff = simd_rgba
        .iter()
        .zip(pred_g1.iter())
        .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
        .fold(0.0f32, f32::max);
    assert!(simd_diff <= 1.0e-5, "6-stage safe vs SIMD diff {simd_diff}");
}
