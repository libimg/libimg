#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use libimg::{
    ChannelCurves, ClutInterpolation, ColorGradeParams, CpuBackend, CubeLut, Curve1D,
    DEFAULT_GRADE_WORKERS, DEFAULT_TRANSPORT_WORKERS, HueBandAdjust, HueBandDelta, ImgContext,
    LiftGammaGain, Lut1D, LutApplyOptions, LutChainStage, LutColorSpace, MAX_GRADE_WORKERS,
    PointwiseGradeChain, ResourceBudget, SequentialExecutor, ToneCurve1D, ZoneGrade,
    bake_lut_chain, parse_3dl_lut, parse_csp_lut,
};

fn next_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

fn assert_bits_eq(got: &[[f32; 4]], exp: &[[f32; 4]], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len");
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                g[c].to_bits(),
                e[c].to_bits(),
                "{ctx}: px[{i}][{c}] got {:?} ({:#010x}) exp {:?} ({:#010x})",
                g[c],
                g[c].to_bits(),
                e[c],
                e[c].to_bits()
            );
        }
    }
}

fn sample_chain(
    lut: Option<CubeLut>,
    lut_opts: LutApplyOptions,
    srgb_curves: bool,
) -> PointwiseGradeChain {
    let mut hb = HueBandAdjust::default();
    for (i, band) in hb.bands.iter_mut().enumerate() {
        *band = HueBandDelta {
            hue_shift_deg: ((i as f32) - 3.5) * 28.0,
            sat_scale: 0.75 + (i as f32) * 0.1,
            luma_shift: ((i as f32) - 4.0) * 0.02,
        };
    }
    let curves = if srgb_curves {
        ChannelCurves {
            master: Some(Curve1D::Tone(ToneCurve1D {
                color_space: LutColorSpace::Srgb,
                points: vec![[0.0, 0.0], [0.25, 0.2], [0.75, 0.82], [1.0, 1.0]],
            })),
            red: Some(Curve1D::Tone(ToneCurve1D {
                color_space: LutColorSpace::Srgb,
                points: vec![[0.0, 0.0], [0.5, 0.54], [1.0, 1.0]],
            })),
            ..Default::default()
        }
    } else {
        ChannelCurves {
            master: Some(Curve1D::Tone(ToneCurve1D {
                color_space: LutColorSpace::LinearSrgb,
                points: vec![[0.0, 0.0], [0.5, 0.55], [1.0, 1.0]],
            })),
            blue: Some(Curve1D::Lut(Lut1D::new(vec![0.02, 0.45, 0.98]).unwrap())),
            ..Default::default()
        }
    };
    let params = ColorGradeParams {
        exposure_ev: 0.3,
        matrix_3x3: [
            [1.08, -0.05, -0.03],
            [-0.03, 1.06, -0.03],
            [-0.02, -0.04, 1.06],
        ],
        zones: ZoneGrade {
            shadows: LiftGammaGain {
                lift: [0.02, 0.0, 0.05],
                gamma: [0.88, 1.0, 1.08],
                gain: [0.98, 1.0, 1.04],
                offset: [0.0, 0.0, 0.01],
            },
            midtones: LiftGammaGain {
                gamma: [1.05, 0.97, 1.0],
                ..Default::default()
            },
            highlights: LiftGammaGain {
                gain: [1.12, 1.03, 0.9],
                gamma: [1.2, 1.0, 0.85],
                offset: [0.01, 0.0, -0.01],
                ..Default::default()
            },
            global: LiftGammaGain {
                gamma: [0.96, 1.0, 1.04],
                gain: [1.02, 1.0, 0.99],
                ..Default::default()
            },
            shadow_crossover: 0.35,
            highlight_crossover: 0.45, // overlapping transition
            feather: 0.3,
            balance: 0.15,
        },
        hue_bands: hb,
        curves,
        lut_options: lut_opts,
    };
    // Exercise `libimg::ops::` re-export path as well as crate root.
    let _: libimg::ops::ColorGradeParams = params.clone();
    libimg::ops::PointwiseGradeChain::from_params(params).with_lut(lut)
}

#[test]
fn hal_and_context_grade_bit_exact_safe_vs_simd_and_parallel() {
    assert_eq!(DEFAULT_GRADE_WORKERS, DEFAULT_TRANSPORT_WORKERS);
    assert_eq!(MAX_GRADE_WORKERS, 12);

    let budget = ResourceBudget::default();
    let mut rng = 0x2026_1230_a11fu64;
    let lut3_entries: Vec<[f32; 3]> = (0..125)
        .map(|_| [next_f32(&mut rng), next_f32(&mut rng), next_f32(&mut rng)])
        .collect();
    let lut3 = CubeLut::from_3d(5, [0.0; 3], [1.0; 3], lut3_entries.clone(), &budget).unwrap();
    let lut3_dom = CubeLut::from_3d(
        5,
        [-0.25, 0.0, -0.5],
        [1.5, 2.0, 1.25],
        lut3_entries,
        &budget,
    )
    .unwrap();
    let lut1 = CubeLut::identity_1d(9, &budget).unwrap();

    let safe = CpuBackend::new_safe();
    let simd = CpuBackend::new_simd();
    let ctx_safe = ImgContext::default_context().unwrap();
    let ctx_simd = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(true);

    let cases = [
        (
            "no_lut_lin",
            sample_chain(None, LutApplyOptions::default(), false),
        ),
        (
            "tetra_lin_full",
            sample_chain(Some(lut3.clone()), LutApplyOptions::default(), false),
        ),
        (
            "tetra_srgb_blend",
            sample_chain(
                Some(lut3.clone()),
                LutApplyOptions {
                    interpolation: ClutInterpolation::Tetrahedral,
                    color_space: LutColorSpace::Srgb,
                    strength: 0.7,
                },
                true,
            ),
        ),
        (
            "tetra_nonunit",
            sample_chain(Some(lut3_dom), LutApplyOptions::default(), true),
        ),
        (
            "trilinear_fallback",
            sample_chain(
                Some(lut3.clone()),
                LutApplyOptions {
                    interpolation: ClutInterpolation::Trilinear,
                    ..Default::default()
                },
                false,
            ),
        ),
        (
            "lut1d_fallback",
            sample_chain(Some(lut1), LutApplyOptions::default(), false),
        ),
    ];

    for (name, chain) in &cases {
        let prep = chain.prepare_with_budget(&budget).unwrap();
        for &len in &[1usize, 3, 7, 8, 9, 15, 17, 259] {
            let mut base: Vec<[f32; 4]> = (0..len)
                .map(|i| {
                    if i == 0 {
                        [f32::NAN, -0.0, 2.5, f32::from_bits(0x7fc0_4321)]
                    } else if i == 1 {
                        [-0.3, f32::INFINITY, f32::from_bits(1), -0.0]
                    } else if i == 2 {
                        [1.0, 1.0, 1.0, 0.5]
                    } else {
                        [
                            next_f32(&mut rng) * 1.4 - 0.1,
                            next_f32(&mut rng) * 1.4 - 0.1,
                            next_f32(&mut rng) * 1.4 - 0.1,
                            next_f32(&mut rng),
                        ]
                    }
                })
                .collect();
            if len > 4 {
                base[4] = [f32::MAX, f32::MIN, 0.0, 1.0];
            }
            let mut exp = base.clone();
            prep.apply_rgba_f32(&mut exp);

            let mut g_safe = base.clone();
            safe.apply_pointwise_grade_rgba_f32(&prep, &mut g_safe);
            assert_bits_eq(&g_safe, &exp, &format!("{name} safe len={len}"));

            let mut g_simd = base.clone();
            simd.apply_pointwise_grade_rgba_f32(&prep, &mut g_simd);
            assert_bits_eq(&g_simd, &exp, &format!("{name} simd len={len}"));

            let mut g_ctx = base.clone();
            ctx_simd.apply_pointwise_grade_rgba_f32(&prep, &mut g_ctx);
            assert_bits_eq(&g_ctx, &exp, &format!("{name} ctx_simd len={len}"));
        }
    }

    // Large unaligned buffer: 1T vs MT (scoped <= 12 & TileExecutor) bit-exact.
    let prep = cases[2].1.prepare().unwrap();
    let n = 200_011usize;
    let big: Vec<[f32; 4]> = (0..n)
        .map(|_| {
            [
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
            ]
        })
        .collect();
    let mut exp = big.clone();
    ctx_safe.apply_pointwise_grade_rgba_f32(&prep, &mut exp);

    for req in [Some(1), Some(4), Some(12), Some(128), None] {
        let mut got = big.clone();
        let used = ctx_simd
            .apply_pointwise_grade_parallel_rgba_f32(&prep, &mut got, req)
            .unwrap();
        assert!((1..=MAX_GRADE_WORKERS).contains(&used));
        assert_bits_eq(&got, &exp, &format!("ctx_simd mt req={req:?}"));
    }
    assert!(
        simd.apply_pointwise_grade_parallel_rgba_f32(&prep, &mut [], Some(0))
            .is_err()
    );
    let id_prep = PointwiseGradeChain::new().prepare().unwrap();
    assert!(
        simd.apply_pointwise_grade_parallel_rgba_f32(&id_prep, &mut [], Some(0))
            .is_err()
    );
    assert_eq!(
        simd.apply_pointwise_grade_parallel_rgba_f32(&id_prep, &mut [], Some(8))
            .unwrap(),
        1
    );

    let mut g_seq = big.clone();
    simd.apply_pointwise_grade_with_executor(&prep, &mut g_seq, &SequentialExecutor::new());
    assert_bits_eq(&g_seq, &exp, "seq executor");

    #[cfg(feature = "parallel")]
    {
        let rayon_exec = libimg::RayonExecutor::new(4).unwrap();
        let mut g_par = big.clone();
        simd.apply_pointwise_grade_with_executor(&prep, &mut g_par, &rayon_exec);
        assert_bits_eq(&g_par, &exp, "rayon executor");
    }

    // Strided tile SIMD vs safe.
    let tile_src: Vec<[f32; 4]> = (0..60)
        .map(|_| {
            [
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                0.8,
            ]
        })
        .collect();
    let mut t_safe = tile_src.clone();
    let mut t_simd = tile_src;
    prep.apply_tile_rgba_f32(11, 4, 15, &mut t_safe).unwrap();
    simd.apply_pointwise_grade_tile_rgba_f32(&prep, 11, 4, 15, &mut t_simd)
        .unwrap();
    assert_bits_eq(&t_simd, &t_safe, "tile simd");
}

#[test]
fn end_to_end_3dl_and_csp_bake_65_and_apply_cube_lut_parallel() {
    let budget = ResourceBudget::default();
    // Blue-fastest 2^3 .3dl swapping R and G slightly.
    let lut_3dl = parse_3dl_lut(
        b"3DMESH\nMesh 0 12\n0 1023\n\
          0 0 0\n0 0 4095\n400 3800 0\n400 3800 4095\n\
          3900 200 0\n3900 200 4095\n4095 4095 0\n4095 4095 4095\n",
        &budget,
    )
    .unwrap();
    let csp = parse_csp_lut(
        b"CSPLUTV100\n3D\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 1\n0 1\n\
          2 2 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
        &budget,
    )
    .unwrap();
    let baked = bake_lut_chain(
        &[
            LutChainStage::Matrix3x3([[1.02, 0.0, 0.0], [0.0, 0.99, 0.0], [0.0, 0.0, 1.01]]),
            LutChainStage::CubeLut {
                lut: &lut_3dl,
                options: LutApplyOptions::default(),
            },
            LutChainStage::ShapedLut {
                lut: &csp,
                options: LutApplyOptions::default(),
            },
        ],
        65,
        &budget,
    )
    .unwrap();
    assert_eq!(baked.size(), 65);

    let mut rng = 0x2026_1230_b22eu64;
    let base: Vec<[f32; 4]> = (0..100_007)
        .map(|_| {
            [
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                0.75,
            ]
        })
        .collect();
    let opts = LutApplyOptions {
        interpolation: ClutInterpolation::Tetrahedral,
        color_space: LutColorSpace::LinearSrgb,
        strength: 1.0,
    };
    let mut exp = base.clone();
    baked.apply_rgba_f32_with_options(&mut exp, opts).unwrap();

    let ctx = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(true);
    let mut got_1t = base.clone();
    ctx.apply_cube_lut_rgba_f32(&baked, opts, &mut got_1t)
        .unwrap();
    assert_bits_eq(&got_1t, &exp, "baked 65 1t");

    let mut got_mt = base;
    let used = ctx
        .apply_cube_lut_parallel_rgba_f32(&baked, opts, &mut got_mt, Some(64))
        .unwrap();
    assert!((1..=MAX_GRADE_WORKERS).contains(&used));
    assert_bits_eq(&got_mt, &exp, "baked 65 mt");
}

#[test]
fn apply_cube_lut_negative_domain_nonfinite_matches_safe_1t_and_mt() {
    let budget = ResourceBudget::default();
    let cube_txt = "\
TITLE \"Warm Film\"\n\
DOMAIN_MIN -0.25 0.0 -0.1\n\
DOMAIN_MAX 1.75 1.5 2.0\n\
LUT_3D_SIZE 2\n\
0.02 0.01 0.04\n\
1.10 0.12 0.05\n\
0.08 0.95 0.15\n\
1.05 0.98 0.22\n\
0.04 0.18 0.92\n\
0.88 0.24 1.02\n\
0.19 0.89 0.96\n\
1.20 1.08 0.97\n";
    let lut = CubeLut::parse(cube_txt.as_bytes(), &budget).unwrap();

    let safe = CpuBackend::new_safe();
    let simd = CpuBackend::new_simd();
    let ctx_simd = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(true);

    let edges: [[f32; 4]; 8] = [
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.42],
        [f32::NEG_INFINITY, f32::NAN, f32::INFINITY, -0.0],
        [f32::INFINITY, -0.0, f32::NAN, f32::from_bits(0x7fc0_9999)],
        [-0.0, -0.0, -0.0, 1.0],
        [0.0, 0.0, 0.0, 0.5],
        [-0.25, 0.0, -0.1, 0.25],
        [-1.5, 2.5, 4.0, 0.75],
        [f32::MAX, f32::MIN, f32::from_bits(1), 1.0],
    ];

    let mut rng = 0x2026_1230_c33du64;
    for color_space in [LutColorSpace::LinearSrgb, LutColorSpace::Srgb] {
        for strength in [0.0f32, 0.37, 1.0] {
            let opts = LutApplyOptions {
                interpolation: ClutInterpolation::Tetrahedral,
                color_space,
                strength,
            };
            // Cover 1x1, SIMD-vector, unaligned-tail, and above-threshold MT sizes.
            for &len in &[1usize, 3, 7, 8, 9, 17, 70_003] {
                let base: Vec<[f32; 4]> = (0..len)
                    .map(|i| {
                        if i < edges.len() || i + 1 == len {
                            edges[i % edges.len()]
                        } else if i % 97 == 0 {
                            edges[(i / 97) % edges.len()]
                        } else {
                            [
                                next_f32(&mut rng) * 2.5 - 0.5,
                                next_f32(&mut rng) * 2.0 - 0.25,
                                next_f32(&mut rng) * 2.5 - 0.3,
                                next_f32(&mut rng),
                            ]
                        }
                    })
                    .collect();

                let mut exp = base.clone();
                lut.apply_rgba_f32_with_options(&mut exp, opts).unwrap();
                if color_space == LutColorSpace::LinearSrgb && strength == 1.0 {
                    // Non-finite channels map directly to u = 0 (domain_min), not 0.0.
                    assert_eq!(exp[0], [0.02, 0.01, 0.04, 0.42]);
                }

                let mut g_safe = base.clone();
                safe.apply_cube_lut_rgba_f32(&lut, opts, &mut g_safe)
                    .unwrap();
                assert_bits_eq(
                    &g_safe,
                    &exp,
                    &format!("neg_dom safe {color_space:?} s={strength} len={len}"),
                );

                let mut g_simd = base.clone();
                simd.apply_cube_lut_rgba_f32(&lut, opts, &mut g_simd)
                    .unwrap();
                assert_bits_eq(
                    &g_simd,
                    &exp,
                    &format!("neg_dom simd {color_space:?} s={strength} len={len}"),
                );

                let mut g_ctx = base.clone();
                ctx_simd
                    .apply_cube_lut_rgba_f32(&lut, opts, &mut g_ctx)
                    .unwrap();
                assert_bits_eq(
                    &g_ctx,
                    &exp,
                    &format!("neg_dom ctx 1t {color_space:?} s={strength} len={len}"),
                );

                if len == 70_003 {
                    let mut g_mt = base;
                    let used = ctx_simd
                        .apply_cube_lut_parallel_rgba_f32(&lut, opts, &mut g_mt, Some(8))
                        .unwrap();
                    assert!((1..=MAX_GRADE_WORKERS).contains(&used));
                    assert_bits_eq(
                        &g_mt,
                        &exp,
                        &format!("neg_dom ctx mt {color_space:?} s={strength} len={len}"),
                    );
                }
            }
        }
    }
}
