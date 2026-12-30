#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use libimg::{
    AlphaMode, BlendMode, BlendOptions, ColorRangeMask, CpuBackend, GuidedEdgeRefine, ImgContext,
    LinearGradientMask, LuminosityRangeMask, MASK_SUMMARY_TILE_SIZE, MASK_TILE_EDGE,
    MAX_GRADE_WORKERS, MaskFalloff, MaskSpec, MaskTileSummary, PreparedLinearGradient,
    PreparedMask, RadialGradientMask, ResourceBudget, SequentialExecutor, TileMaskCoverage,
    blend_rgba_f32,
};

fn next_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

fn edge_rgba(rng: &mut u64, n: usize) -> Vec<[f32; 4]> {
    let seeds = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [-0.0, -1.5, 2.5, 0.5],
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0],
        [f32::from_bits(0x7fc0_4321), -0.0, f32::MAX, f32::NAN],
        [
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0f32.next_down(),
            0.25,
        ],
        [0.5, 0.5, 0.5, 1.0],
        [0.25, 0.25, 0.9, 0.8],
        [0.1, 0.7, 0.7, 0.0],
        [0.9, 0.0, 0.0, 0.5], // super-luminescent premul
    ];
    (0..n)
        .map(|i| {
            if i < seeds.len() {
                seeds[i]
            } else {
                [next_f32(rng), next_f32(rng), next_f32(rng), next_f32(rng)]
            }
        })
        .collect()
}

fn assert_rgba_bits_eq(got: &[[f32; 4]], exp: &[[f32; 4]], ctx: &str) {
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
                e[c].to_bits(),
            );
        }
    }
}

fn assert_f32_bits_eq(got: &[f32], exp: &[f32], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{ctx}: [{i}] got {g:?} ({:#010x}) exp {e:?} ({:#010x})",
            g.to_bits(),
            e.to_bits(),
        );
    }
}

#[test]
fn facade_blend_safe_vs_simd_and_sparse_bit_exact() {
    let safe = CpuBackend::new();
    let simd = CpuBackend::new_simd();
    let ctx_safe = ImgContext::default_context().unwrap();
    let ctx_simd = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(true);
    let mut rng = 0x7578_0001_2345_6789u64;

    // Direct libimg::ops safe vs CpuBackend/ImgContext SIMD across all 24 modes,
    // 3 alpha modes, edge opacities, and NaN/±Inf/-0.0/subnormal/HDR pixels.
    for &(w, h) in &[(1u32, 1u32), (7, 3), (17, 5), (65, 4)] {
        let n = (w * h) as usize;
        let src = edge_rgba(&mut rng, n);
        let dst = edge_rgba(&mut rng, n);
        let mask: Vec<f32> = (0..n)
            .map(|i| match i % 11 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::NAN,
                3 => f32::INFINITY,
                4 => 1.0,
                5 => 2.5,
                6 => f32::from_bits(1),
                _ => next_f32(&mut rng),
            })
            .collect();
        for &mode in &BlendMode::ALL {
            for alpha in [
                AlphaMode::Straight,
                AlphaMode::Premultiplied,
                AlphaMode::Opaque,
            ] {
                for opacity in [0.0, -0.0, f32::from_bits(1), 0.37, 1.0] {
                    let opts = BlendOptions::new(mode)
                        .with_alpha_mode(alpha)
                        .with_opacity(opacity);
                    for mopt in [None, Some(mask.as_slice())] {
                        let mut exp = dst.clone();
                        blend_rgba_f32(w, h, &src, &mut exp, opts, mopt).unwrap();
                        let mut g_safe = dst.clone();
                        safe.blend_rgba_f32(w, h, &src, &mut g_safe, opts, mopt)
                            .unwrap();
                        let mut g_simd = dst.clone();
                        simd.blend_rgba_f32(w, h, &src, &mut g_simd, opts, mopt)
                            .unwrap();
                        assert_rgba_bits_eq(&g_safe, &exp, "safe vs ops");
                        assert_rgba_bits_eq(
                            &g_simd,
                            &exp,
                            &format!("simd vs ops {w}x{h} {mode:?} {alpha:?} op={opacity:?}"),
                        );
                    }
                }
            }
        }
    }

    // 1024x1024 (16 tiles): Empty (0%), Uniform (100%), and ~12.5% sparse 1T vs 12T + executors.
    let budget = ResourceBudget::default();
    let (w, h) = (1024u32, 1024u32);
    let n = (w * h) as usize;
    let src = edge_rgba(&mut rng, n);
    let dst = edge_rgba(&mut rng, n);
    let opts = BlendOptions::new(BlendMode::SoftLight).with_opacity(0.81);

    let empty_sum = MaskTileSummary::uniform(w, h, 0.0, &budget).unwrap();
    let mut g_empty = dst.clone();
    let st = ctx_simd
        .blend_rgba_f32_sparse_parallel(&src, &mut g_empty, opts, None, &empty_sum, Some(12))
        .unwrap();
    assert_eq!(
        (st.empty_tiles, st.active_tiles(), st.workers_used),
        (16, 0, 1)
    );
    assert_rgba_bits_eq(&g_empty, &dst, "ctx empty");

    let u_mask = vec![0.63f32; n];
    let u_sum = MaskTileSummary::uniform(w, h, 0.63, &budget).unwrap();
    let mut u_exp = dst.clone();
    ctx_safe
        .blend_rgba_f32(w, h, &src, &mut u_exp, opts, Some(&u_mask))
        .unwrap();
    let mut u_got = dst.clone();
    ctx_simd
        .blend_rgba_f32_sparse_parallel(&src, &mut u_got, opts, None, &u_sum, Some(12))
        .unwrap();
    assert_rgba_bits_eq(&u_got, &u_exp, "ctx uniform 100%");

    let mut sp_mask = vec![0.0f32; n];
    for y in 256..512usize {
        for x in 0..256usize {
            sp_mask[y * w as usize + x] = 0.42;
        }
    }
    for y in 768..1024usize {
        for x in 512..768usize {
            sp_mask[y * w as usize + x] = if (x + y) % 5 == 0 {
                f32::NAN
            } else {
                ((x - 512) as f32) / 255.0
            };
        }
    }
    let sp_sum = MaskTileSummary::from_mask(w, h, &sp_mask, &budget).unwrap();
    let mut sp_exp = dst.clone();
    blend_rgba_f32(w, h, &src, &mut sp_exp, opts, Some(&sp_mask)).unwrap();

    for req in [Some(1), Some(4), Some(12), Some(64), None] {
        let mut g = dst.clone();
        let st = ctx_simd
            .blend_rgba_f32_sparse_parallel(&src, &mut g, opts, Some(&sp_mask), &sp_sum, req)
            .unwrap();
        assert_eq!(
            (st.empty_tiles, st.uniform_tiles, st.partial_tiles),
            (14, 1, 1)
        );
        assert!((1..=MAX_GRADE_WORKERS).contains(&st.workers_used));
        assert_rgba_bits_eq(&g, &sp_exp, &format!("ctx sparse {req:?}"));
    }

    let mut g_par = dst.clone();
    let used = ctx_simd
        .blend_rgba_f32_parallel(&src, &mut g_par, opts, Some(&sp_mask), Some(12))
        .unwrap();
    assert!((1..=MAX_GRADE_WORKERS).contains(&used));
    assert_rgba_bits_eq(&g_par, &sp_exp, "ctx dense par");

    let mut g_seq = dst.clone();
    simd.blend_rgba_f32_with_executor(&src, &mut g_seq, opts, Some(&sp_mask), &SequentialExecutor)
        .unwrap();
    assert_rgba_bits_eq(&g_seq, &sp_exp, "seq exec");

    #[cfg(feature = "parallel")]
    {
        let rayon_exec = libimg::RayonExecutor::new(4).unwrap();
        let mut g_ray = dst.clone();
        simd.blend_rgba_f32_with_executor(&src, &mut g_ray, opts, Some(&sp_mask), &rayon_exec)
            .unwrap();
        assert_rgba_bits_eq(&g_ray, &sp_exp, "rayon exec");
    }
}

#[test]
fn facade_mask_eval_safe_vs_simd_and_guided_refine_bit_exact() {
    let budget = ResourceBudget::default();
    let ctx_simd = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(true);
    let simd = CpuBackend::new_simd();
    let mut rng = 0x7578_0002_abcd_ef01u64;

    let specs = [
        MaskSpec::Linear(LinearGradientMask {
            start: [100.0, 50.0],
            end: [600.0, 420.0],
            feather: 0.7,
            falloff: MaskFalloff::Smoothstep,
            invert: false,
        }),
        MaskSpec::Radial(RadialGradientMask {
            center: [350.0, 240.0],
            radii: [190.0, 95.0],
            rotation_rad: 0.65,
            feather: 0.45,
            falloff: MaskFalloff::Linear,
            invert: true,
        }),
        MaskSpec::Luminosity(LuminosityRangeMask {
            lo: 0.2,
            hi: 0.75,
            feather: 0.15,
            invert: false,
        }),
        MaskSpec::ColorRange(ColorRangeMask {
            target_oklab: [0.6, 0.12, -0.02],
            distance_tolerance: 0.3,
            chroma_tolerance: 0.2,
            hue_tolerance_deg: 35.0,
            smoothness: 0.08,
            invert: false,
        }),
    ];

    for &(w, h) in &[(1u32, 1u32), (13, 5), (773, 519)] {
        let n = (w * h) as usize;
        let rgba = edge_rgba(&mut rng, n);
        for spec in &specs {
            let prep = spec.prepare().unwrap();
            let img = prep.requires_image().then_some(rgba.as_slice());
            let mut exp = vec![0.0f32; n];
            prep.eval_into(w, h, img, &mut exp).unwrap();
            let exp_sum = MaskTileSummary::from_mask(w, h, &exp, &budget).unwrap();

            let mut got_into = vec![-1.0f32; n];
            ctx_simd
                .eval_mask_f32_into(&prep, w, h, img, &mut got_into)
                .unwrap();
            assert_f32_bits_eq(&got_into, &exp, &format!("mask into {w}x{h} {spec:?}"));

            let (got_par, got_sum) = ctx_simd
                .eval_mask_with_summary_parallel(&prep, w, h, img, &budget, Some(12))
                .unwrap();
            assert_f32_bits_eq(&got_par, &exp, &format!("mask par {w}x{h} {spec:?}"));
            assert_eq!(got_sum, exp_sum);
        }
    }

    // Manually constructed PreparedLinearGradient with non-finite inv_feather matches 0-ULP.
    let weird = PreparedMask::Linear(PreparedLinearGradient {
        start_x: 0.0,
        start_y: 0.0,
        dir_x: 0.1,
        dir_y: 0.0,
        edge0: 0.5,
        inv_feather: f32::INFINITY,
        smoothstep: true,
        invert: false,
    });
    let mut r_exp = vec![0.0f32; 19];
    let mut r_got = vec![0.0f32; 19];
    weird.eval_row(0, 0, None, &mut r_exp).unwrap();
    simd.eval_mask_row_f32(&weird, 0, 0, None, &mut r_got)
        .unwrap();
    assert_f32_bits_eq(&r_got, &r_exp, "weird inv_feather=inf");

    // Guided refine through ImgContext matches unsummarized 1T 0-ULP.
    let (gw, gh) = (520u32, 260u32);
    let guide = edge_rgba(&mut rng, (gw * gh) as usize);
    let rad = specs[1].prepare().unwrap();
    let (mask, sum) = ctx_simd
        .eval_mask_with_summary_parallel(&rad, gw, gh, None, &budget, Some(4))
        .unwrap();
    let params = GuidedEdgeRefine {
        radius: 6,
        eps: 1.0e-3,
    };
    let g_ref = params
        .refine_rgba_f32(gw, gh, &guide, &mask, &budget)
        .unwrap();
    let (g_got, stats) = ctx_simd
        .refine_mask_guided_sparse_parallel(&params, &guide, &mask, &sum, &budget, Some(12))
        .unwrap();
    assert!((1..=MAX_GRADE_WORKERS).contains(&stats.workers_used));
    assert_f32_bits_eq(&g_got, &g_ref, "ctx guided refine");
}

#[test]
fn facade_blend_and_mask_validation_and_reexports() {
    assert_eq!(MASK_SUMMARY_TILE_SIZE, 256);
    assert_eq!(MASK_TILE_EDGE, 64);
    assert_eq!(libimg::ops::BlendMode::ADD, BlendMode::LinearDodge);
    assert_eq!(libimg::ir::BlendMode::Add, libimg::ir::BlendMode::Add);

    let budget = ResourceBudget::default();
    let ctx = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(true);
    let opts = BlendOptions::default();
    let src = [[0.5; 4]; 4];
    let mut dst = [[0.2; 4]; 4];
    let part_sum =
        MaskTileSummary::from_tiles(2, 2, vec![TileMaskCoverage::Partial], &budget).unwrap();
    let empty_sum = MaskTileSummary::uniform(2, 2, 0.0, &budget).unwrap();

    assert!(
        ctx.blend_rgba_f32_parallel(&src, &mut dst, opts.with_opacity(0.0), None, Some(0))
            .is_err()
    );
    assert!(
        ctx.blend_rgba_f32_sparse_parallel(
            &src,
            &mut dst,
            opts.with_opacity(0.0),
            None,
            &empty_sum,
            Some(0)
        )
        .is_err()
    );
    assert!(
        ctx.blend_rgba_f32_sparse_parallel(&src, &mut dst, opts, None, &part_sum, Some(1))
            .is_err()
    );
    assert!(
        ctx.blend_rgba_f32(2, 2, &src[..3], &mut dst, opts, None)
            .is_err()
    );

    let lin = PreparedMask::Linear(LinearGradientMask::default().prepare().unwrap());
    let lum = PreparedMask::Luminosity(LuminosityRangeMask::default().prepare().unwrap());
    let mut out = [0.0f32; 4];
    assert!(
        ctx.eval_mask_f32_into(&lin, 2, 2, Some(&src[..3]), &mut out)
            .is_err()
    );
    assert!(ctx.eval_mask_f32_into(&lum, 2, 2, None, &mut out).is_err());
    assert!(
        ctx.eval_mask_with_summary_parallel(&lin, 2, 2, None, &budget, Some(0))
            .is_err()
    );
}
