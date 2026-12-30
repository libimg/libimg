#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

//! Lavapipe/GPU vs CPU parity, single-pass/zero-leak telemetry, and
//! [`BatchDoubleBuffer`] overlap tests for M26 Wave 3 fused WGSL kernels.

use libimg_core::{AlphaMode, ImgError, ResourceBudget};
use libimg_ops::{
    BilateralFilter, BlendMode, BlendOptions, ChannelCurves, ClutInterpolation, ColorGradeParams,
    ColorRangeMask, CubeLut, Curve1D, GuidedFilter, HighPass, HueBandAdjust, HueBandDelta,
    LiftGammaGain, LinearGradientMask, LuminosityRangeMask, Lut1D, LutApplyOptions, LutColorSpace,
    MASK_SUMMARY_TILE_SIZE, MaskFalloff, MaskSpec, MaskTileSummary, PointwiseGradeChain,
    RadialGradientMask, SpatialFx, SpatialFxOptions, TileMaskCoverage, ToneCurve1D, UnsharpMask,
    apply_spatial_fx_rgba_f32, blend_rgba_f32, blend_rgba_f32_sparse_parallel,
};
use libimg_wgpu::{
    BatchDoubleBuffer, BatchGpuOp, BatchMode, GpuBlendMask, GpuBlendMaskRequest,
    GpuMaskImageSource, GpuPointwiseGradeParams, GpuSpatialFx, GpuTuning, WgpuBackend,
};

fn next_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

fn make_rgba(w: u32, h: u32, seed: u64, with_edges: bool) -> Vec<[f32; 4]> {
    let mut rng = seed;
    let n = (w as usize) * (h as usize);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if with_edges && i < 6 {
            out.push(match i {
                0 => [0.0, 0.0, 0.0, 0.0],
                1 => [1.0, 1.0, 1.0, 1.0],
                2 => [-0.0, -0.5, 1.75, 0.5],
                3 => [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.8],
                4 => [0.25, 0.25, 0.25, 1.0],
                _ => [0.9, 0.1, 0.05, 0.3],
            });
        } else {
            out.push([
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                0.05 + 0.95 * next_f32(&mut rng),
            ]);
        }
    }
    out
}

fn max_abs_rgba(a: &[[f32; 4]], b: &[[f32; 4]], ctx: &str) -> f32 {
    assert_eq!(a.len(), b.len(), "{ctx}: len");
    let mut m = 0.0f32;
    for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
        for c in 0..4 {
            assert!(
                pa[c].is_finite() && pb[c].is_finite(),
                "{ctx}: non-finite at px {i} ch {c}: gpu={} cpu={}",
                pa[c],
                pb[c]
            );
            let d = (pa[c] - pb[c]).abs();
            if d > m {
                m = d;
            }
        }
    }
    m
}

fn assert_bits_eq(a: &[[f32; 4]], b: &[[f32; 4]], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len");
    for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                pa[c].to_bits(),
                pb[c].to_bits(),
                "{ctx}: px {i} ch {c}: {:#010x} != {:#010x}",
                pa[c].to_bits(),
                pb[c].to_bits()
            );
        }
    }
}

fn make_lut_3d(size: usize, dmin: [f32; 3], dmax: [f32; 3], budget: &ResourceBudget) -> CubeLut {
    let mut entries = Vec::with_capacity(size * size * size);
    let denom = (size - 1) as f32;
    for bi in 0..size {
        let b = bi as f32 / denom;
        for gi in 0..size {
            let g = gi as f32 / denom;
            for ri in 0..size {
                let r = ri as f32 / denom;
                entries.push([
                    (0.85 * r + 0.10 * g + 0.05 * b * b).clamp(0.0, 1.0),
                    (0.04 * r + 0.90 * g + 0.06 * b).clamp(0.0, 1.0),
                    (0.08 * r * g + 0.88 * b + 0.02).clamp(0.0, 1.0),
                ]);
            }
        }
    }
    CubeLut::from_3d(size, dmin, dmax, entries, budget).unwrap()
}

fn make_rich_chain(budget: &ResourceBudget, srgb_curves: bool) -> PointwiseGradeChain {
    let mut bands = [HueBandDelta::IDENTITY; 8];
    bands[0] = HueBandDelta {
        hue_shift_deg: 12.0,
        sat_scale: 1.15,
        luma_shift: 0.03,
    };
    bands[3] = HueBandDelta {
        hue_shift_deg: -18.0,
        sat_scale: 0.85,
        luma_shift: -0.02,
    };
    bands[6] = HueBandDelta {
        hue_shift_deg: 8.0,
        sat_scale: 1.2,
        luma_shift: 0.01,
    };
    let curves = if srgb_curves {
        ChannelCurves {
            master: Some(Curve1D::Tone(ToneCurve1D {
                color_space: LutColorSpace::Srgb,
                points: vec![[0.0, 0.02], [0.25, 0.2], [0.75, 0.82], [1.0, 0.98]],
            })),
            red: Some(Curve1D::Tone(ToneCurve1D {
                color_space: LutColorSpace::Srgb,
                points: vec![[0.0, 0.0], [0.5, 0.54], [1.0, 1.0]],
            })),
            ..ChannelCurves::default()
        }
    } else {
        ChannelCurves {
            master: Some(Curve1D::Lut(
                Lut1D::new(vec![0.0, 0.18, 0.5, 0.82, 1.0]).unwrap(),
            )),
            blue: Some(Curve1D::Lut(Lut1D::new(vec![0.02, 0.48, 0.97]).unwrap())),
            ..ChannelCurves::default()
        }
    };
    let mut params = ColorGradeParams {
        exposure_ev: 0.35,
        matrix_3x3: [
            [1.04, -0.02, -0.02],
            [-0.01, 1.02, -0.01],
            [0.01, -0.03, 1.02],
        ],
        hue_bands: HueBandAdjust {
            bands,
            chroma_gate: 0.03,
        },
        curves,
        lut_options: LutApplyOptions {
            interpolation: ClutInterpolation::Tetrahedral,
            color_space: LutColorSpace::LinearSrgb,
            strength: 0.65,
        },
        ..ColorGradeParams::default()
    };
    params.zones.shadows = LiftGammaGain {
        lift: [0.02, 0.0, -0.01],
        gamma: [1.08, 1.0, 0.95],
        gain: [0.98, 1.0, 1.03],
        offset: [0.005, 0.0, 0.0],
    };
    params.zones.midtones = LiftGammaGain {
        lift: [0.0, 0.01, 0.0],
        gamma: [0.96, 1.04, 1.0],
        gain: [1.05, 0.99, 0.97],
        offset: [0.0, 0.0, 0.0],
    };
    params.zones.highlights = LiftGammaGain {
        lift: [0.0, 0.0, 0.0],
        gamma: [1.0, 0.97, 1.05],
        gain: [1.02, 1.0, 0.95],
        offset: [0.0, 0.0, 0.01],
    };
    params.zones.global = LiftGammaGain {
        lift: [0.0, 0.0, 0.0],
        gamma: [1.03, 1.01, 0.99],
        gain: [0.98, 0.98, 0.98],
        offset: [0.0, 0.0, 0.0],
    };
    params.zones.balance = 0.15;
    PointwiseGradeChain {
        params,
        lut: Some(make_lut_3d(9, [0.0; 3], [1.0; 3], budget)),
    }
}

#[test]
fn m26_pointwise_grade_gpu_matches_cpu() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();

    // Identity bypass: 0 dispatches, 0 readbacks, bit-exact (incl. NaN).
    let src_edge = make_rgba(37, 29, 0x101, true);
    let id_prep = PointwiseGradeChain::new().prepare().unwrap();
    let id_out = gpu
        .apply_pointwise_grade_rgba_f32((37, 29), &src_edge, &id_prep, &budget)
        .unwrap();
    assert_eq!(id_out.telemetry.transfer.compute_dispatches, 0);
    assert_eq!(id_out.telemetry.transfer.readback_count, 0);
    assert_eq!(id_out.telemetry.transfer.vram_live_bytes, 0);
    assert_bits_eq(&id_out.pixels, &src_edge, "grade identity");

    let mut worst = 0.0f32;
    let lut_1d = CubeLut::from_1d(
        5,
        [0.0; 3],
        [1.0; 3],
        vec![
            [0.0, 0.01, 0.02],
            [0.2, 0.24, 0.28],
            [0.5, 0.52, 0.48],
            [0.8, 0.78, 0.76],
            [1.0, 0.99, 0.98],
        ],
        &budget,
    )
    .unwrap();
    let lut_nonunit = make_lut_3d(7, [-0.1, 0.0, -0.05], [1.5, 1.2, 1.4], &budget);

    let mut chains = Vec::new();
    chains.push(("full_lin_tetra", make_rich_chain(&budget, false)));
    let mut c_srgb = make_rich_chain(&budget, true);
    c_srgb.params.lut_options.color_space = LutColorSpace::Srgb;
    c_srgb.params.lut_options.interpolation = ClutInterpolation::Trilinear;
    chains.push(("full_srgb_trilin", c_srgb));
    let mut c_nu = make_rich_chain(&budget, false);
    c_nu.lut = Some(lut_nonunit);
    c_nu.params.lut_options.strength = 1.0;
    chains.push(("full_nonunit_3d", c_nu));
    let mut c_1d = make_rich_chain(&budget, false);
    c_1d.lut = Some(lut_1d);
    chains.push(("full_1d_lut", c_1d));
    let mut c_nolut = make_rich_chain(&budget, false);
    c_nolut.lut = None;
    chains.push(("full_no_lut", c_nolut));

    for (name, chain) in &chains {
        let prep = chain.prepare_with_budget(&budget).unwrap();
        let params = GpuPointwiseGradeParams::from_prepared(&prep, &budget).unwrap();
        for (w, h) in [(1u32, 1u32), (37, 29)] {
            let src = make_rgba(w, h, 0x202 + u64::from(w), w > 1);
            let mut cpu = src.clone();
            prep.apply_rgba_f32(&mut cpu);
            let out = gpu
                .apply_pointwise_grade_params_rgba_f32((w, h), &src, &params, &budget)
                .unwrap();
            assert_eq!(out.telemetry.transfer.compute_dispatches, 1, "{name}");
            assert_eq!(out.telemetry.transfer.readback_count, 1, "{name}");
            assert_eq!(out.telemetry.transfer.vram_live_bytes, 0, "{name}");
            let err = max_abs_rgba(&out.pixels, &cpu, name);
            worst = worst.max(err);
            assert!(err < 1.0e-4, "grade {name} {w}x{h} max_abs={err}");
        }
    }

    // Specialized workgroup [8, 8] & [32, 16] parity.
    let prep = chains[0].1.prepare_with_budget(&budget).unwrap();
    let mut cpu = src_edge.clone();
    prep.apply_rgba_f32(&mut cpu);
    for wg in [[8u32, 8], [32, 16]] {
        let tuned = WgpuBackend::new()
            .unwrap()
            .with_gpu_tuning(GpuTuning {
                workgroup_2d: wg,
                ..GpuTuning::default()
            })
            .unwrap();
        let out = tuned
            .apply_pointwise_grade_rgba_f32((37, 29), &src_edge, &prep, &budget)
            .unwrap();
        assert_eq!(out.telemetry.transfer.compute_dispatches, 1);
        assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
        let err = max_abs_rgba(&out.pixels, &cpu, "tuned");
        worst = worst.max(err);
        assert!(err < 1.0e-4, "grade tuned {wg:?} max_abs={err}");
    }
    eprintln!("M26_GRADE_GPU_MAX_ABS={worst:.3e}");
}

#[test]
fn m26_blend_mask_gpu_matches_cpu() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();
    let (w, h) = (19u32, 23u32);
    let src = make_rgba(w, h, 0x303, true);
    let dst = make_rgba(w, h, 0x404, true);

    // Opacity 0 bypass: 0 dispatches, bit-exact (incl. NaN).
    let z = gpu
        .apply_blend_mask_rgba_f32(
            (w, h),
            &src,
            &dst,
            &GpuBlendMaskRequest {
                options: BlendOptions {
                    mode: BlendMode::SoftLight,
                    opacity: 0.0,
                    alpha_mode: AlphaMode::Straight,
                },
                ..GpuBlendMaskRequest::default()
            },
            &budget,
        )
        .unwrap();
    assert_eq!(z.output.telemetry.transfer.compute_dispatches, 0);
    assert_eq!(z.output.telemetry.transfer.vram_live_bytes, 0);
    assert_eq!(z.active_tiles, 0);
    assert_bits_eq(&z.output.pixels, &dst, "blend opacity=0");

    // All 24 BlendModes x 3 AlphaModes (keep dst finite at src_a==0 so max_abs works).
    let mut dst_fin = dst.clone();
    dst_fin[0] = [0.2, 0.3, 0.4, 0.5];
    let mut worst = 0.0f32;
    for &mode in &BlendMode::ALL {
        for alpha_mode in [
            AlphaMode::Straight,
            AlphaMode::Premultiplied,
            AlphaMode::Opaque,
        ] {
            let options = BlendOptions {
                mode,
                opacity: 0.65,
                alpha_mode,
            };
            let mut cpu = dst_fin.clone();
            blend_rgba_f32(w, h, &src, &mut cpu, options, None).unwrap();
            let out = gpu
                .apply_blend_mask_rgba_f32(
                    (w, h),
                    &src,
                    &dst_fin,
                    &GpuBlendMaskRequest {
                        options,
                        ..GpuBlendMaskRequest::default()
                    },
                    &budget,
                )
                .unwrap();
            assert_eq!(out.output.telemetry.transfer.compute_dispatches, 1);
            assert_eq!(out.output.telemetry.transfer.readback_count, 1);
            assert_eq!(out.output.telemetry.transfer.vram_live_bytes, 0);
            let err = max_abs_rgba(
                &out.output.pixels,
                &cpu,
                &format!("{mode:?}/{alpha_mode:?}"),
            );
            worst = worst.max(err);
            assert!(err < 1.0e-4, "blend {mode:?} {alpha_mode:?} max_abs={err}");
        }
    }

    // All 4 inline PreparedMask variants + Buffer mask + 1x1.
    let dst_clean = make_rgba(w, h, 0x505, false);
    let src_clean = make_rgba(w, h, 0x606, false);
    let mut cr_hue = ColorRangeMask::from_linear_srgb([0.7, 0.2, 0.1]);
    cr_hue.hue_tolerance_deg = 40.0;
    cr_hue.smoothness = 0.15;
    let mut cr_nohue = ColorRangeMask::from_linear_srgb([0.2, 0.6, 0.5]);
    cr_nohue.hue_tolerance_deg = 180.0;
    cr_nohue.invert = true;
    let masks = [
        (
            "linear_ss",
            MaskSpec::Linear(LinearGradientMask {
                start: [1.0, 2.0],
                end: [17.0, 20.0],
                feather: 0.7,
                falloff: MaskFalloff::Smoothstep,
                invert: false,
            }),
            GpuMaskImageSource::Dst,
        ),
        (
            "linear_inv",
            MaskSpec::Linear(LinearGradientMask {
                start: [0.0, 0.0],
                end: [18.0, 0.0],
                feather: 0.5,
                falloff: MaskFalloff::Linear,
                invert: true,
            }),
            GpuMaskImageSource::Dst,
        ),
        (
            "radial_rot",
            MaskSpec::Radial(RadialGradientMask {
                center: [9.5, 11.0],
                radii: [8.0, 4.5],
                rotation_rad: 0.6,
                feather: 0.6,
                falloff: MaskFalloff::Smoothstep,
                invert: true,
            }),
            GpuMaskImageSource::Dst,
        ),
        (
            "luma_src",
            MaskSpec::Luminosity(LuminosityRangeMask {
                lo: 0.25,
                hi: 0.7,
                feather: 0.15,
                invert: false,
            }),
            GpuMaskImageSource::Src,
        ),
        (
            "cr_hue_dst",
            MaskSpec::ColorRange(cr_hue),
            GpuMaskImageSource::Dst,
        ),
        (
            "cr_nohue_src",
            MaskSpec::ColorRange(cr_nohue),
            GpuMaskImageSource::Src,
        ),
    ];
    let opts = BlendOptions {
        mode: BlendMode::Color,
        opacity: 0.8,
        alpha_mode: AlphaMode::Straight,
    };
    for (name, spec, img_src) in masks {
        let pm = spec.prepare().unwrap();
        let mut mbuf = vec![0.0f32; (w * h) as usize];
        let ref_img = match img_src {
            GpuMaskImageSource::Dst => &dst_clean,
            GpuMaskImageSource::Src => &src_clean,
        };
        pm.eval_into(w, h, Some(ref_img), &mut mbuf).unwrap();
        let mut cpu = dst_clean.clone();
        blend_rgba_f32(w, h, &src_clean, &mut cpu, opts, Some(&mbuf)).unwrap();
        let out = gpu
            .apply_blend_mask_rgba_f32(
                (w, h),
                &src_clean,
                &dst_clean,
                &GpuBlendMaskRequest {
                    options: opts,
                    mask: GpuBlendMask::Prepared {
                        mask: pm,
                        image_source: img_src,
                    },
                    tile_summary: None,
                },
                &budget,
            )
            .unwrap();
        assert_eq!(out.output.telemetry.transfer.compute_dispatches, 1);
        assert_eq!(out.output.telemetry.transfer.vram_live_bytes, 0);
        let err = max_abs_rgba(&out.output.pixels, &cpu, name);
        worst = worst.max(err);
        assert!(err < 1.0e-4, "blend mask {name} max_abs={err}");
    }

    // Sparse 530x520 (3x3 tiles): Empty/Uniform/Partial + all-Empty + Uniform-only.
    let (sw, sh) = (530u32, 520u32);
    let s_big = make_rgba(sw, sh, 0x707, false);
    let d_big = make_rgba(sw, sh, 0x808, false);
    let mut m_big = vec![0.0f32; (sw * sh) as usize];
    for y in 0..sh as usize {
        let ty = y / MASK_SUMMARY_TILE_SIZE as usize;
        for x in 0..sw as usize {
            let tx = x / MASK_SUMMARY_TILE_SIZE as usize;
            let idx = y * (sw as usize) + x;
            if (tx, ty) == (1, 0) {
                m_big[idx] = 0.5;
            } else if (tx, ty) == (2, 2) {
                m_big[idx] = ((x + y) % 17) as f32 / 16.0;
            }
        }
    }
    let summary = MaskTileSummary::from_mask(sw, sh, &m_big, &budget).unwrap();
    let mut cpu_big = d_big.clone();
    blend_rgba_f32_sparse_parallel(&s_big, &mut cpu_big, opts, Some(&m_big), &summary, Some(2))
        .unwrap();
    let sp = gpu
        .apply_blend_mask_rgba_f32(
            (sw, sh),
            &s_big,
            &d_big,
            &GpuBlendMaskRequest {
                options: opts,
                mask: GpuBlendMask::Buffer(&m_big),
                tile_summary: Some(&summary),
            },
            &budget,
        )
        .unwrap();
    assert_eq!(sp.total_tiles, 9);
    assert_eq!(sp.active_tiles, 2);
    assert_eq!(sp.skipped_tiles, 7);
    assert_eq!(sp.output.telemetry.transfer.compute_dispatches, 1);
    assert_eq!(sp.output.telemetry.transfer.readback_count, 1);
    assert_eq!(sp.output.telemetry.transfer.vram_live_bytes, 0);
    let err = max_abs_rgba(&sp.output.pixels, &cpu_big, "sparse_530x520");
    worst = worst.max(err);
    assert!(err < 1.0e-4, "sparse blend max_abs={err}");
    // Empty tile (0,0) preserved bit-identically.
    assert_bits_eq(&sp.output.pixels[..256], &d_big[..256], "sparse empty row0");

    let empty_sum = MaskTileSummary::uniform(sw, sh, 0.0, &budget).unwrap();
    let se = gpu
        .apply_blend_mask_rgba_f32(
            (sw, sh),
            &s_big,
            &d_big,
            &GpuBlendMaskRequest {
                options: opts,
                mask: GpuBlendMask::None,
                tile_summary: Some(&empty_sum),
            },
            &budget,
        )
        .unwrap();
    assert_eq!(se.output.telemetry.transfer.compute_dispatches, 0);
    assert_eq!(se.skipped_tiles, 9);

    let unif_sum =
        MaskTileSummary::from_tiles(w, h, vec![TileMaskCoverage::Uniform(0.4)], &budget).unwrap();
    let su = gpu
        .apply_blend_mask_rgba_f32(
            (w, h),
            &src_clean,
            &dst_clean,
            &GpuBlendMaskRequest {
                options: opts,
                mask: GpuBlendMask::None,
                tile_summary: Some(&unif_sum),
            },
            &budget,
        )
        .unwrap();
    let mut cpu_u = dst_clean.clone();
    blend_rgba_f32(
        w,
        h,
        &src_clean,
        &mut cpu_u,
        opts.with_coverage(0.4).unwrap(),
        None,
    )
    .unwrap();
    assert!(max_abs_rgba(&su.output.pixels, &cpu_u, "unif_only") < 1.0e-4);
    assert_eq!(su.output.telemetry.transfer.vram_live_bytes, 0);

    // 1x1 check.
    let o1 = gpu
        .apply_blend_mask_rgba_f32(
            (1, 1),
            &src_clean[..1],
            &dst_clean[..1],
            &GpuBlendMaskRequest {
                options: opts,
                ..GpuBlendMaskRequest::default()
            },
            &budget,
        )
        .unwrap();
    let mut c1 = dst_clean[..1].to_vec();
    blend_rgba_f32(1, 1, &src_clean[..1], &mut c1, opts, None).unwrap();
    assert!(max_abs_rgba(&o1.output.pixels, &c1, "1x1") < 1.0e-4);
    eprintln!("M26_BLEND_GPU_MAX_ABS={worst:.3e}");
}

#[test]
fn m26_spatial_fx_gpu_matches_cpu() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();
    let (w, h) = (37u32, 29u32);
    let src = make_rgba(w, h, 0x909, true);
    let guide = make_rgba(w, h, 0xa0a, true);

    let cases: [(&str, GpuSpatialFx, u32, bool); 16] = [
        (
            "guided_r0",
            GpuSpatialFx::Guided(GuidedFilter {
                radius: 0,
                eps: 0.01,
                detail_gain: 0.0,
            }),
            0,
            false,
        ),
        (
            "guided_dg1",
            GpuSpatialFx::Guided(GuidedFilter {
                radius: 4,
                eps: 0.01,
                detail_gain: 1.0,
            }),
            0,
            false,
        ),
        (
            "guided_r3",
            GpuSpatialFx::Guided(GuidedFilter {
                radius: 3,
                eps: 0.01,
                detail_gain: 0.0,
            }),
            4,
            false,
        ),
        (
            "guided_r24_sh",
            GpuSpatialFx::Guided(GuidedFilter {
                radius: 24,
                eps: 0.02,
                detail_gain: 1.8,
            }),
            4,
            false,
        ),
        (
            "guided_r25_gl",
            GpuSpatialFx::Guided(GuidedFilter {
                radius: 25,
                eps: 0.02,
                detail_gain: 0.5,
            }),
            4,
            false,
        ),
        (
            "guided_r3_ext",
            GpuSpatialFx::Guided(GuidedFilter {
                radius: 3,
                eps: 0.01,
                detail_gain: 1.4,
            }),
            4,
            true,
        ),
        (
            "guided_r25_ext",
            GpuSpatialFx::Guided(GuidedFilter {
                radius: 25,
                eps: 0.02,
                detail_gain: 0.0,
            }),
            4,
            true,
        ),
        (
            "usm_r0",
            GpuSpatialFx::UnsharpMask(UnsharpMask {
                radius: 0.0,
                amount: 1.5,
                threshold: 0.0,
            }),
            0,
            false,
        ),
        (
            "usm_s1.5",
            GpuSpatialFx::UnsharpMask(UnsharpMask {
                radius: 1.5,
                amount: 1.6,
                threshold: 0.0,
            }),
            2,
            false,
        ),
        (
            "usm_s8_th",
            GpuSpatialFx::UnsharpMask(UnsharpMask {
                radius: 8.0,
                amount: 1.4,
                threshold: 0.04,
            }),
            2,
            false,
        ),
        (
            "usm_s10_gl",
            GpuSpatialFx::UnsharpMask(UnsharpMask {
                radius: 10.0,
                amount: 1.2,
                threshold: 0.02,
            }),
            2,
            false,
        ),
        (
            "hp_r0",
            GpuSpatialFx::HighPass(HighPass {
                radius: 0.0,
                contrast: 1.5,
            }),
            0,
            false,
        ),
        (
            "hp_s2",
            GpuSpatialFx::HighPass(HighPass {
                radius: 2.0,
                contrast: 1.5,
            }),
            2,
            false,
        ),
        (
            "hp_s10_gl",
            GpuSpatialFx::HighPass(HighPass {
                radius: 10.0,
                contrast: 1.2,
            }),
            2,
            false,
        ),
        (
            "bilat_r8_sh",
            GpuSpatialFx::Bilateral(BilateralFilter {
                radius: 8,
                sigma_spatial: 3.0,
                sigma_range: 0.25,
            }),
            1,
            false,
        ),
        (
            "bilat_r9_gl",
            GpuSpatialFx::Bilateral(BilateralFilter {
                radius: 9,
                sigma_spatial: 3.5,
                sigma_range: 0.25,
            }),
            1,
            false,
        ),
    ];

    let mut worst = 0.0f32;
    for (name, fx, want_disp, use_ext) in cases {
        let g_opt = if use_ext {
            Some(guide.as_slice())
        } else {
            None
        };
        let out = gpu
            .apply_spatial_fx_rgba_f32((w, h), &src, g_opt, fx, &budget)
            .unwrap();
        assert_eq!(
            out.telemetry.transfer.compute_dispatches, want_disp,
            "{name}"
        );
        assert_eq!(
            out.telemetry.transfer.readback_count,
            u32::from(want_disp > 0),
            "{name}"
        );
        assert_eq!(out.telemetry.transfer.vram_live_bytes, 0, "{name}");

        let cpu = match fx {
            GpuSpatialFx::Guided(p) => {
                p.apply_with_guide_rgba_f32(
                    (w, h),
                    &src,
                    g_opt,
                    SpatialFxOptions::sequential(),
                    &budget,
                )
                .unwrap()
                .0
            }
            GpuSpatialFx::UnsharpMask(p) => {
                apply_spatial_fx_rgba_f32(
                    (w, h),
                    &src,
                    SpatialFx::UnsharpMask(p),
                    SpatialFxOptions::sequential(),
                    &budget,
                )
                .unwrap()
                .0
            }
            GpuSpatialFx::HighPass(p) => {
                apply_spatial_fx_rgba_f32(
                    (w, h),
                    &src,
                    SpatialFx::HighPass(p),
                    SpatialFxOptions::sequential(),
                    &budget,
                )
                .unwrap()
                .0
            }
            GpuSpatialFx::Bilateral(p) => {
                apply_spatial_fx_rgba_f32(
                    (w, h),
                    &src,
                    SpatialFx::Bilateral(p),
                    SpatialFxOptions::sequential(),
                    &budget,
                )
                .unwrap()
                .0
            }
        };
        let err = max_abs_rgba(&out.pixels, &cpu, name);
        worst = worst.max(err);
        assert!(err < 1.0e-4, "spatial {name} max_abs={err}");
    }

    // Bilateral exact-only + r=0 + 1x1 + HDR constant 1000.0 guided stability.
    let exact_bf = GpuSpatialFx::Bilateral(BilateralFilter {
        radius: 2,
        sigma_spatial: 1.5,
        sigma_range: 1.0e-20,
    });
    let oe = gpu
        .apply_spatial_fx_rgba_f32((w, h), &src, None, exact_bf, &budget)
        .unwrap();
    let ce = BilateralFilter {
        radius: 2,
        sigma_spatial: 1.5,
        sigma_range: 1.0e-20,
    }
    .apply_rgba_f32((w, h), &src, SpatialFxOptions::sequential(), &budget)
    .unwrap()
    .0;
    assert!(max_abs_rgba(&oe.pixels, &ce, "bilat_exact") < 1.0e-5);
    assert_eq!(oe.telemetry.transfer.vram_live_bytes, 0);

    // W3 P3-2: extreme sigma_range (1e-15, 1e-13) with opposing ±65504 pixels
    // (both shared-memory r=2 and global-memory r=9 paths).
    let opp: Vec<[f32; 4]> = (0..16)
        .map(|i| {
            let v = if i % 2 == 0 { 65_504.0 } else { -65_504.0 };
            [v, v, v, 0.25]
        })
        .collect();
    for (rad, sr) in [(2u32, 1.0e-15f32), (2, 1.0e-13), (9, 1.0e-13)] {
        let bf = BilateralFilter {
            radius: rad,
            sigma_spatial: 1.5,
            sigma_range: sr,
        };
        let og = gpu
            .apply_spatial_fx_rgba_f32((4, 4), &opp, None, GpuSpatialFx::Bilateral(bf), &budget)
            .unwrap();
        let oc = bf
            .apply_rgba_f32((4, 4), &opp, SpatialFxOptions::sequential(), &budget)
            .unwrap()
            .0;
        assert!(max_abs_rgba(&og.pixels, &oc, "bilat_opp_hdr") <= 0.01);
        assert_eq!(og.telemetry.transfer.vram_live_bytes, 0);
    }

    // W3 P2: GPU guided filter on row[0]=65504, row[1..60] alt 0/0.001, eps=1e-8.
    let spike: Vec<[f32; 4]> = (0..60usize)
        .map(|i| {
            let v = if i == 0 {
                65_504.0
            } else if i % 2 == 1 {
                0.001
            } else {
                0.0
            };
            [v, v, v, 0.75]
        })
        .collect();
    let spike_gf = GuidedFilter {
        radius: 4,
        eps: 1.0e-8,
        detail_gain: 0.0,
    };
    let sg = gpu
        .apply_spatial_fx_rgba_f32(
            (60, 1),
            &spike,
            None,
            GpuSpatialFx::Guided(spike_gf),
            &budget,
        )
        .unwrap();
    let sc = spike_gf
        .apply_rgba_f32((60, 1), &spike, SpatialFxOptions::sequential(), &budget)
        .unwrap()
        .0;
    assert!(max_abs_rgba(&sg.pixels[10..], &sc[10..], "guided_spike_tail") < 1.0e-5);
    assert_eq!(sg.telemetry.transfer.vram_live_bytes, 0);

    let one = [[0.3f32, 0.5, 0.7, 0.9]];
    let o1 = gpu
        .apply_spatial_fx_rgba_f32(
            (1, 1),
            &one,
            None,
            GpuSpatialFx::Guided(GuidedFilter {
                radius: 2,
                eps: 0.01,
                detail_gain: 0.0,
            }),
            &budget,
        )
        .unwrap();
    assert!(max_abs_rgba(&o1.pixels, &one, "guided_1x1") < 1.0e-5);

    let hdr = vec![[1000.0f32, 500.0, 250.0, 1.0]; 17 * 17];
    let oh = gpu
        .apply_spatial_fx_rgba_f32(
            (17, 17),
            &hdr,
            None,
            GpuSpatialFx::Guided(GuidedFilter {
                radius: 3,
                eps: 1.0e-3,
                detail_gain: 0.0,
            }),
            &budget,
        )
        .unwrap();
    assert!(max_abs_rgba(&oh.pixels, &hdr, "guided_hdr_const") < 5.0e-2);
    eprintln!("M26_SPATIAL_GPU_MAX_ABS={worst:.3e}");
}

#[test]
fn m26_batch_double_buffer_overlap_order_errors_and_no_leaks() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();
    let (w, h) = (33u32, 19u32);
    let mut batch = BatchDoubleBuffer::new(&gpu, w, h, &budget).unwrap();
    assert_eq!(batch.dims(), (w, h));
    let retained = batch.retained_vram_bytes();
    assert_eq!(batch.stats().vram_live_bytes, retained);

    let chain = make_rich_chain(&budget, false);
    let gparams = GpuPointwiseGradeParams::from_chain(&chain, &budget).unwrap();
    let id_params =
        GpuPointwiseGradeParams::from_chain(&PointwiseGradeChain::new(), &budget).unwrap();
    let frames: Vec<Vec<[f32; 4]>> = (0..6)
        .map(|i| make_rgba(w, h, 0xb00 + i as u64, false))
        .collect();

    let ops = [
        ("grade_id", BatchGpuOp::PointwiseGrade(&id_params), 0u32),
        ("grade_full", BatchGpuOp::PointwiseGrade(&gparams), 1),
        (
            "usm",
            BatchGpuOp::SpatialFx(GpuSpatialFx::UnsharpMask(UnsharpMask::default())),
            2,
        ),
        (
            "bilat",
            BatchGpuOp::SpatialFx(GpuSpatialFx::Bilateral(BilateralFilter {
                radius: 2,
                sigma_spatial: 1.5,
                sigma_range: 0.2,
            })),
            1,
        ),
        (
            "guided",
            BatchGpuOp::SpatialFx(GpuSpatialFx::Guided(GuidedFilter {
                radius: 2,
                eps: 0.01,
                detail_gain: 0.5,
            })),
            4,
        ),
        (
            "hp_bypass",
            BatchGpuOp::SpatialFx(GpuSpatialFx::HighPass(HighPass {
                radius: 0.0,
                contrast: 1.0,
            })),
            0,
        ),
    ];

    for (name, op, disp_per_frame) in ops {
        for count in [0usize, 1, 6] {
            let mut seq_out = Vec::new();
            let mut ov_out = Vec::new();
            let r_seq = batch
                .run_op(
                    &gpu,
                    count,
                    op,
                    BatchMode::Sequential,
                    &budget,
                    (
                        |idx, dst| {
                            dst.copy_from_slice(&frames[idx]);
                            Ok(())
                        },
                        |idx, out| {
                            assert_eq!(idx, seq_out.len());
                            seq_out.push(out.to_vec());
                            Ok(())
                        },
                    ),
                )
                .unwrap();
            let r_ov = batch
                .run_op(
                    &gpu,
                    count,
                    op,
                    BatchMode::Overlapped,
                    &budget,
                    (
                        |idx, dst| {
                            dst.copy_from_slice(&frames[idx]);
                            Ok(())
                        },
                        |idx, out| {
                            assert_eq!(idx, ov_out.len());
                            ov_out.push(out.to_vec());
                            Ok(())
                        },
                    ),
                )
                .unwrap();
            assert_eq!(r_seq.frames_processed, count);
            assert_eq!(r_ov.frames_processed, count);
            assert!(!r_seq.overlapped);
            assert_eq!(r_ov.overlapped, count >= 2);
            assert_eq!(
                r_ov.transfer.compute_dispatches,
                disp_per_frame * count as u32,
                "{name}"
            );
            assert_eq!(r_ov.transfer.vram_live_bytes, retained, "{name}");
            assert_eq!(batch.stats().vram_live_bytes, retained, "{name}");
            for i in 0..count {
                assert_bits_eq(&ov_out[i], &seq_out[i], &format!("{name} n={count} f={i}"));
            }
        }
    }

    // Error propagation in prepare & consume leaves batch usable and leak-free.
    let err_p = batch.run_op(
        &gpu,
        5,
        BatchGpuOp::PointwiseGrade(&gparams),
        BatchMode::Overlapped,
        &budget,
        (
            |idx, dst| {
                if idx == 2 {
                    return Err(ImgError::malformed("prep boom", None));
                }
                dst.copy_from_slice(&frames[idx]);
                Ok(())
            },
            |_idx, _out| Ok(()),
        ),
    );
    assert!(err_p.is_err());
    assert_eq!(batch.stats().vram_live_bytes, retained);

    let err_c = batch.run_op(
        &gpu,
        5,
        BatchGpuOp::PointwiseGrade(&gparams),
        BatchMode::Overlapped,
        &budget,
        (
            |idx, dst| {
                dst.copy_from_slice(&frames[idx]);
                Ok(())
            },
            |idx, _out| {
                if idx == 1 {
                    return Err(ImgError::malformed("consume boom", None));
                }
                Ok(())
            },
        ),
    );
    assert!(err_c.is_err());
    assert_eq!(batch.stats().vram_live_bytes, retained);

    // Producer panic surfaces "producer thread panicked" (not masked by
    // "producer disconnected unexpectedly") and remains reusable afterwards.
    let err_p = batch
        .run_op(
            &gpu,
            4,
            BatchGpuOp::PointwiseGrade(&gparams),
            BatchMode::Overlapped,
            &budget,
            (
                |idx, dst| {
                    if idx == 1 {
                        panic!("synthetic producer panic");
                    }
                    dst.copy_from_slice(&frames[idx]);
                    Ok(())
                },
                |_idx, _out| Ok(()),
            ),
        )
        .unwrap_err();
    let err_p_msg = format!("{err_p}");
    assert!(
        err_p_msg.contains("producer thread panicked"),
        "expected panic error, got: {err_p_msg}"
    );
    assert_eq!(batch.stats().vram_live_bytes, retained);

    // Reusable after errors.
    let mut seen = 0usize;
    batch
        .run_op(
            &gpu,
            3,
            BatchGpuOp::PointwiseGrade(&gparams),
            BatchMode::Overlapped,
            &budget,
            (
                |idx, dst| {
                    dst.copy_from_slice(&frames[idx]);
                    Ok(())
                },
                |idx, _out| {
                    assert_eq!(idx, seen);
                    seen += 1;
                    Ok(())
                },
            ),
        )
        .unwrap();
    assert_eq!(seen, 3);

    // Cross-backend rejection.
    let other = WgpuBackend::new().unwrap();
    assert!(
        batch
            .run_op(
                &other,
                1,
                BatchGpuOp::PointwiseGrade(&id_params),
                BatchMode::Sequential,
                &budget,
                (|_, _| Ok(()), |_, _| Ok(())),
            )
            .is_err()
    );

    let final_stats = batch.into_stats();
    assert_eq!(final_stats.vram_live_bytes, 0);
    assert!(final_stats.vram_peak_bytes >= retained);
}

#[test]
fn m26_gpu_validation_and_budget_fail_closed() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();
    let src = vec![[0.5f32; 4]; 16];
    let gparams =
        GpuPointwiseGradeParams::from_chain(&make_rich_chain(&budget, false), &budget).unwrap();

    assert!(
        gpu.apply_pointwise_grade_params_rgba_f32((0, 4), &[], &gparams, &budget)
            .is_err()
    );
    assert!(
        gpu.apply_pointwise_grade_params_rgba_f32((4, 4), &src[..15], &gparams, &budget)
            .is_err()
    );

    let partial_sum =
        MaskTileSummary::from_tiles(4, 4, vec![TileMaskCoverage::Partial], &budget).unwrap();
    assert!(
        gpu.apply_blend_mask_rgba_f32(
            (4, 4),
            &src,
            &src,
            &GpuBlendMaskRequest {
                tile_summary: Some(&partial_sum),
                ..GpuBlendMaskRequest::default()
            },
            &budget,
        )
        .is_err()
    );
    let wrong_sum = MaskTileSummary::uniform(5, 4, 1.0, &budget).unwrap();
    assert!(
        gpu.apply_blend_mask_rgba_f32(
            (4, 4),
            &src,
            &src,
            &GpuBlendMaskRequest {
                tile_summary: Some(&wrong_sum),
                ..GpuBlendMaskRequest::default()
            },
            &budget,
        )
        .is_err()
    );
    assert!(
        gpu.apply_spatial_fx_rgba_f32(
            (4, 4),
            &src,
            Some(&src),
            GpuSpatialFx::UnsharpMask(UnsharpMask::default()),
            &budget,
        )
        .is_err()
    );
    assert!(
        gpu.apply_spatial_fx_rgba_f32(
            (4, 4),
            &src,
            None,
            GpuSpatialFx::Bilateral(BilateralFilter {
                radius: 99,
                ..BilateralFilter::default()
            }),
            &budget,
        )
        .is_err()
    );

    let tight = ResourceBudget {
        max_live_bytes: 64,
        max_total_bytes: 64,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        gpu.apply_pointwise_grade_params_rgba_f32((4, 4), &src, &gparams, &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        gpu.apply_blend_mask_rgba_f32((4, 4), &src, &src, &GpuBlendMaskRequest::default(), &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        gpu.apply_spatial_fx_rgba_f32(
            (4, 4),
            &src,
            None,
            GpuSpatialFx::UnsharpMask(UnsharpMask::default()),
            &tight,
        ),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        BatchDoubleBuffer::new(&gpu, 4, 4, &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
}
