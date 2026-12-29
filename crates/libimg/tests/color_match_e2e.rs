#![cfg(not(target_arch = "wasm32"))]

use libimg::ops::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use libimg::raw::{
    DemosaicAlgorithm, DevelopParams, DngCameraProfile, RawMosaicBuffer, bayer_channel_at,
};
use libimg::{
    AdaptiveApplyMode, BitDepth, CIE_D50_XYZ, COLORCHECKER_CLASSIC_24, CalibrationIlluminant,
    CfaPattern, ChartGeometry, ChartSampleOptions, ColorMatchOptions, CubeLut, CubeWriteOptions,
    HighlightCompression, IlluminantCalibration, ImgContext, LookFitOptions, LutColorSpace,
    PixelFormat, RawStyleApply, RawStylePair, ResourceBudget, SensorDcpOptions, SensorFitOptions,
    SensorPatchPair, StyleApplyOptions, StyleProfile, TransferFn, evaluate_color_match,
    fit_sensor_dcp, linear_srgb_to_xyz_d50, parse_cube_lut, sample_chart_patches,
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
