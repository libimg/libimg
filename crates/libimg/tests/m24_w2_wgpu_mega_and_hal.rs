//! M24 Wave 2 integration tests:
//! - `libimg-hal` M1–M6+ `SimulationTarget` / `TargetCapabilities` / `TuningProfile`
//!   facade invariants (thread scaling ladder, generation, brand matching, zero-copy guard).
//! - (Under `--features wgpu`) Fused GPU `RgbaF32` mega-pipeline (`rgba_mega` and
//!   `sharpen_mega` + barrier-free `Software` direct variants) on real Vulkan/Lavapipe:
//!   CPU↔GPU parity (`<= 1e-4`), dispatch-count & `pong`-slot reduction, `NaN`/`Inf`
//!   sanitization, `0.0` tile-seam error on non-multiple dims (`73×53`, `131×97`) with
//!   compact ROI readback and tight `max_tile_vram_bytes` / `ResourceBudget`,
//!   Apple-style `[32, 16]` workgroup specialization, `run_graph_rgba_f32_pinned`, and
//!   `GpuGraphWorkspace` warm-reuse / shrink / tight-budget / cross-device guards.

#![cfg(not(target_arch = "wasm32"))]

use libimg::hal::{GpuCapabilities, MemoryArchitecture, SimulationTarget, TuningProfile};

#[test]
fn hal_m1_through_m6_plus_facade_invariants() {
    assert_eq!(SimulationTarget::ALL.len(), 22);
    for target in SimulationTarget::ALL {
        let generation = target.generation();
        assert!(
            (1..=6).contains(&generation),
            "{target:?} generation={generation}"
        );
        let caps = target.capabilities();
        let profile = TuningProfile::for_capabilities(&caps);
        profile.validate().expect("valid profile");

        let ladder = caps.thread_scaling_ladder();
        assert_eq!(ladder.first().copied(), Some(1), "{target:?}");
        assert_eq!(
            ladder.last().copied(),
            Some(caps.topology.logical_cores),
            "{target:?}"
        );
        assert!(
            ladder.windows(2).all(|w| w[0] < w[1]),
            "{target:?} ladder not strictly increasing: {ladder:?}"
        );
        if caps.topology.performance_cores > 0 {
            assert!(
                ladder.contains(&caps.topology.performance_cores),
                "{target:?} ladder missing P-core count"
            );
        }
    }

    assert_eq!(
        SimulationTarget::match_apple_brand("Apple M2 Max", Some(30)),
        Some(SimulationTarget::M2Max30Core)
    );
    assert_eq!(
        SimulationTarget::match_apple_brand("Apple M2 Max", Some(38)),
        Some(SimulationTarget::M2Max38Core)
    );
    assert_eq!(
        SimulationTarget::match_apple_brand("Apple M5 Ultra", None),
        Some(SimulationTarget::M5Ultra)
    );
    assert_eq!(
        SimulationTarget::match_apple_brand("Apple M6", None),
        Some(SimulationTarget::M6)
    );
    // Future M6+ generations map to the closest same-class offline preset
    // (with token boundaries so "Apple M10" never aliases M1); non-M-series returns None.
    assert_eq!(
        SimulationTarget::match_apple_brand("Apple M7 Max", Some(64)),
        Some(SimulationTarget::M6MaxPlaceholder)
    );
    assert_eq!(
        SimulationTarget::match_apple_brand("Apple M10", None),
        Some(SimulationTarget::M6)
    );
    assert_eq!(
        SimulationTarget::match_apple_brand("Apple A19 Pro", None),
        None
    );
    assert_eq!(
        SimulationTarget::match_apple_brand("AMD EPYC 9654", None),
        None
    );

    // Unified GPU without mappable primary buffers must not claim zero-copy.
    let mut caps = SimulationTarget::M6.capabilities();
    let gpu = GpuCapabilities {
        memory_architecture: MemoryArchitecture::Unified,
        supports_mappable_primary_buffers: false,
        ..caps.gpu.expect("M6 GPU")
    };
    caps.gpu = Some(gpu);
    let plan = TuningProfile::for_capabilities(&caps).gpu_buffer_plan(Some(&gpu));
    assert!(!plan.zero_copy_preferred);
}

#[cfg(feature = "wgpu")]
mod wgpu_mega_tests {
    use std::fmt::Write as _;
    use std::sync::Arc;

    use libimg::ops::tonemap::{
        ToneMapCurve, ToneMapParams, ToneMapRolloffCurve, ToneMapRolloffParams,
        apply_tone_map_rgba_f32, apply_tone_map_rolloff_rgba_f32,
    };
    use libimg::wgpu::{
        GpuGraph, GpuGraphOp, GpuGraphWorkspace, GpuImageFormat, GpuOpChainParams, GpuTuning,
        MAX_WORKGROUP_STORAGE_BYTES, PinnedStagingRing, WgpuBackend, validate_all_shaders,
    };
    use libimg::{
        BorderMode, ClutInterpolation, ColorProfile, CubeLut, GpuCubeLutParams, GpuSharpenParams,
        GpuSoftProofParams, GpuTileConfig, ImgError, LutApplyOptions, LutColorSpace,
        OutputSharpenOptions, PrintMedia, ResourceBudget, SharpenAmount, SoftProofOptions,
        SoftProofTransform, sharpen_for_output_rgba_f32,
    };

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn make_rgba(w: u32, h: u32, mut seed: u64) -> Vec<[f32; 4]> {
        (0..(w * h) as usize)
            .map(|_| {
                [
                    lcg(&mut seed),
                    lcg(&mut seed),
                    lcg(&mut seed),
                    0.15 + 0.85 * lcg(&mut seed),
                ]
            })
            .collect()
    }

    fn make_lut_1d(budget: &ResourceBudget) -> Arc<CubeLut> {
        let mut s = String::from("LUT_1D_SIZE 9\n");
        for i in 0..9 {
            let t = i as f32 / 8.0;
            let r = (t * t * (3.0 - 2.0 * t)).clamp(0.0, 1.0);
            let g = t.powf(0.92).clamp(0.0, 1.0);
            let b = (0.04 + 0.92 * t).clamp(0.0, 1.0);
            writeln!(&mut s, "{r:.6} {g:.6} {b:.6}").unwrap();
        }
        Arc::new(CubeLut::parse(s.as_bytes(), budget).unwrap())
    }

    fn make_lut_3d(n: usize, custom_domain: bool, budget: &ResourceBudget) -> Arc<CubeLut> {
        let mut s = format!("LUT_3D_SIZE {n}\n");
        if custom_domain {
            s.push_str("DOMAIN_MIN 0.05 0.02 0.04\nDOMAIN_MAX 0.95 0.98 0.96\n");
        }
        let denom = (n - 1) as f32;
        for ib in 0..n {
            for ig in 0..n {
                for ir in 0..n {
                    let (r, g, b) = (ir as f32 / denom, ig as f32 / denom, ib as f32 / denom);
                    let or = (0.88 * r + 0.08 * g + 0.03 * b + 0.01).clamp(0.0, 1.0);
                    let og = (0.04 * r + 0.90 * g + 0.05 * b).clamp(0.0, 1.0);
                    let ob = (0.02 * r + 0.07 * g + 0.86 * b + 0.02).clamp(0.0, 1.0);
                    writeln!(&mut s, "{or:.6} {og:.6} {ob:.6}").unwrap();
                }
            }
        }
        Arc::new(CubeLut::parse(s.as_bytes(), budget).unwrap())
    }

    fn sanitize(x: f32) -> f32 {
        if x.is_finite() { x } else { 0.0 }
    }

    fn apply_opchain_cpu(pixels: &mut [[f32; 4]], p: &GpuOpChainParams) {
        for px in pixels.iter_mut() {
            let mut v = [
                sanitize(px[0]),
                sanitize(px[1]),
                sanitize(px[2]),
                sanitize(px[3]),
            ];
            if let Some((g, b)) = p.gain_bias {
                for c in 0..4 {
                    v[c] = sanitize(v[c] * g[c] + b[c]);
                }
            }
            if let Some((m, mb)) = p.color_matrix {
                let mut out = [0.0f32; 4];
                for r in 0..4 {
                    out[r] = sanitize(
                        m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3] + mb[r],
                    );
                }
                v = out;
            }
            if let Some((lo, hi)) = p.clamp {
                for c in 0..4 {
                    v[c] = v[c].clamp(lo[c], hi[c]);
                }
            }
            *px = v;
        }
    }

    fn max_abs_diff(a: &[[f32; 4]], b: &[[f32; 4]], label: &str) -> f32 {
        assert_eq!(a.len(), b.len(), "{label}: len mismatch");
        let mut md = 0.0f32;
        for (i, (pa, pb)) in a.iter().zip(b).enumerate() {
            for c in 0..4 {
                assert!(
                    pa[c].is_finite() && pb[c].is_finite(),
                    "{label}: non-finite at px={i} c={c}: {} vs {}",
                    pa[c],
                    pb[c]
                );
                md = md.max((pa[c] - pb[c]).abs());
            }
        }
        md
    }

    fn assert_bit_eq(a: &[[f32; 4]], b: &[[f32; 4]], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: len mismatch");
        for (i, (pa, pb)) in a.iter().zip(b).enumerate() {
            for c in 0..4 {
                assert_eq!(
                    pa[c].to_bits(),
                    pb[c].to_bits(),
                    "{label}: seam/bit diff at px={i} c={c}: {} vs {}",
                    pa[c],
                    pb[c]
                );
            }
        }
    }

    #[test]
    fn wgpu_mega_pointwise_fusion_cpu_parity_and_single_dispatch() {
        let validated = validate_all_shaders().expect("validate all WGSL shaders");
        assert_eq!(validated.len(), 41);
        for s in &validated {
            assert!(
                s.workgroup_storage_bytes <= MAX_WORKGROUP_STORAGE_BYTES,
                "{} exceeds 16 KiB: {}",
                s.name,
                s.workgroup_storage_bytes
            );
        }
        let rm = validated.iter().find(|s| s.name == "rgba_mega").unwrap();
        let sm = validated.iter().find(|s| s.name == "sharpen_mega").unwrap();
        assert_eq!(rm.workgroup_storage_bytes, 0);
        assert_eq!(sm.workgroup_storage_bytes, 14_500);

        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let lut1 = make_lut_1d(&budget);
        let lut3 = make_lut_3d(5, true, &budget);
        let lut1_opts = LutApplyOptions {
            interpolation: ClutInterpolation::Trilinear,
            color_space: LutColorSpace::LinearSrgb,
            strength: 0.85,
        };
        let lut3_opts = LutApplyOptions {
            interpolation: ClutInterpolation::Tetrahedral,
            color_space: LutColorSpace::Srgb,
            strength: 0.7,
        };
        let tf = SoftProofTransform::new(
            &ColorProfile::display_p3(),
            &ColorProfile::srgb(),
            &ColorProfile::srgb(),
            SoftProofOptions::default(),
            &budget,
        )
        .unwrap();
        let sp = GpuSoftProofParams::from_transform(&tf, &budget).unwrap();

        let op1 = GpuOpChainParams {
            gain_bias: Some(([1.25, 1.05, 0.95, 1.0], [0.02, -0.01, 0.01, 0.0])),
            color_matrix: Some((
                [
                    [0.95, 0.04, 0.01, 0.0],
                    [0.02, 0.96, 0.02, 0.0],
                    [0.01, 0.03, 0.96, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                [0.005, 0.0, -0.005, 0.0],
            )),
            clamp: Some(([0.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 1.0])),
            ..GpuOpChainParams::default()
        };
        let tm = ToneMapParams {
            curve: ToneMapCurve::AgX,
            exposure_ev: 0.35,
            white_point: 4.0,
            chroma_preserve: 0.25,
        };
        let tmr = ToneMapRolloffParams {
            curve: ToneMapRolloffCurve::AgXPunchy,
            exposure_ev: -0.15,
            white_point: 3.0,
            ..ToneMapRolloffParams::default()
        };
        let op2 = GpuOpChainParams {
            gain_bias: Some(([1.04, 0.98, 1.02, 1.0], [-0.01, 0.01, 0.0, 0.0])),
            clamp: Some(([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])),
            ..GpuOpChainParams::default()
        };

        let mut g = GpuGraph::new();
        g.opchain(op1)
            .tone_map(tm)
            .unwrap()
            .cube_lut(GpuCubeLutParams::from_arc(Arc::clone(&lut1), lut1_opts))
            .tone_map_rolloff(tmr)
            .unwrap()
            .cube_lut(GpuCubeLutParams::from_arc(Arc::clone(&lut3), lut3_opts))
            .soft_proof(sp.clone())
            .opchain(op2);

        for &(w, h) in &[(1u32, 1u32), (17, 9), (73, 53)] {
            let mut src = make_rgba(w, h, 0x2402 ^ u64::from(w));
            if src.len() >= 4 {
                src[0] = [f32::NAN, f32::INFINITY, -0.4, 0.5];
                src[1] = [2.75, f32::NEG_INFINITY, -0.0, 0.8];
                src[2] = [0.0, 0.0, 0.0, 1.0];
                src[3] = [1.0, 1.0, 1.0, 0.25];
            }
            let plan = gpu
                .plan_graph(w, h, GpuImageFormat::RgbaF32, &g, &budget)
                .unwrap();
            assert_eq!(plan.kernel_steps, 1, "7 pointwise ops must fuse to 1 step");
            let frame_b = u64::from(w) * u64::from(h) * 16;
            if w == 73 {
                // Only input + ping + packed mega_data/uniform (no pong slot).
                let aux_approx =
                    (lut1.table_bytes() + lut3.table_bytes() + sp.program.byte_len()) as u64 + 2048;
                assert!(
                    plan.estimated_peak_bytes < frame_b * 2 + aux_approx,
                    "expected no pong slot: peak={} frame={frame_b}",
                    plan.estimated_peak_bytes
                );
            }

            let out = gpu.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
            assert_eq!(out.telemetry.transfer.compute_dispatches, 1);
            assert_eq!(out.telemetry.transfer.readback_count, 1);
            assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
            assert!(out.telemetry.transfer.vram_peak_bytes <= plan.estimated_peak_bytes + frame_b);

            let mut cpu = src.clone();
            apply_opchain_cpu(&mut cpu, &op1);
            apply_tone_map_rgba_f32(w, h, &mut cpu, tm).unwrap();
            lut1.apply_rgba_f32_with_options(&mut cpu, lut1_opts)
                .unwrap();
            apply_tone_map_rolloff_rgba_f32(w, h, &mut cpu, tmr).unwrap();
            lut3.apply_rgba_f32_with_options(&mut cpu, lut3_opts)
                .unwrap();
            tf.apply_rgba_f32_in_place(&mut cpu, false, &budget)
                .unwrap();
            apply_opchain_cpu(&mut cpu, &op2);
            let cpu_diff = max_abs_diff(&out.pixels, &cpu, &format!("pw7 {w}x{h}"));
            assert!(cpu_diff <= 1e-4, "pw7 {w}x{h} cpu_diff={cpu_diff}");

            if w == 73 {
                // Compare against 7 standalone single-op GPU dispatches.
                let mut cur = src.clone();
                let mut step = |build: &dyn Fn(&mut GpuGraph)| {
                    let mut sg = GpuGraph::new();
                    build(&mut sg);
                    cur = gpu
                        .run_graph_rgba_f32(w, h, &cur, &sg, &budget)
                        .unwrap()
                        .pixels;
                };
                step(&|s| {
                    s.opchain(op1);
                });
                step(&|s| {
                    s.tone_map(tm).unwrap();
                });
                step(&|s| {
                    s.cube_lut(GpuCubeLutParams::from_arc(Arc::clone(&lut1), lut1_opts));
                });
                step(&|s| {
                    s.tone_map_rolloff(tmr).unwrap();
                });
                step(&|s| {
                    s.cube_lut(GpuCubeLutParams::from_arc(Arc::clone(&lut3), lut3_opts));
                });
                step(&|s| {
                    s.soft_proof(sp.clone());
                });
                step(&|s| {
                    s.opchain(op2);
                });
                let unfused_diff = max_abs_diff(&out.pixels, &cur, "pw7 fused vs unfused");
                assert!(unfused_diff <= 1e-6, "unfused_diff={unfused_diff}");

                // Apple-style [32, 16] workgroup specialization matches [16, 16].
                let tuned = WgpuBackend::new()
                    .unwrap()
                    .with_gpu_tuning(GpuTuning {
                        workgroup_2d: [32, 16],
                        ..GpuTuning::default()
                    })
                    .unwrap();
                let tout = tuned.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
                assert_eq!(tout.telemetry.transfer.compute_dispatches, 1);
                assert_eq!(max_abs_diff(&tout.pixels, &out.pixels, "pw7 wg32x16"), 0.0);
            }
        }

        // Premultiplied SoftProof with OOG overlay fused vs standalone single-op GPU.
        let (w, h) = (37u32, 29u32);
        let src = make_rgba(w, h, 0x9911);
        let mut sp_ov = GpuSoftProofParams::from_transform(&tf, &budget).unwrap();
        sp_ov.premultiplied = true;
        sp_ov.overlay = Some([1.0, 0.0, 0.75, 0.6]);
        let mut fg = GpuGraph::new();
        fg.opchain(op2).soft_proof(sp_ov.clone());
        let fout = gpu.run_graph_rgba_f32(w, h, &src, &fg, &budget).unwrap();
        assert_eq!(fout.telemetry.transfer.compute_dispatches, 1);
        let mut g1 = GpuGraph::new();
        g1.opchain(op2);
        let mid = gpu.run_graph_rgba_f32(w, h, &src, &g1, &budget).unwrap();
        let mut g2 = GpuGraph::new();
        g2.soft_proof(sp_ov);
        let uout = gpu
            .run_graph_rgba_f32(w, h, &mid.pixels, &g2, &budget)
            .unwrap();
        assert_eq!(
            max_abs_diff(&fout.pixels, &uout.pixels, "premul overlay fused"),
            0.0
        );
    }

    #[test]
    fn wgpu_mega_sharpen_epilogue_and_tiled_zero_seam_tight_vram() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let lut3 = make_lut_3d(5, false, &budget);
        let lut_opts = LutApplyOptions {
            interpolation: ClutInterpolation::Tetrahedral,
            color_space: LutColorSpace::LinearSrgb,
            strength: 0.8,
        };
        let tf = SoftProofTransform::new(
            &ColorProfile::display_p3(),
            &ColorProfile::srgb(),
            &ColorProfile::srgb(),
            SoftProofOptions::default(),
            &budget,
        )
        .unwrap();
        let sp = GpuSoftProofParams::from_transform(&tf, &budget).unwrap();
        let sh_opts = OutputSharpenOptions {
            media: PrintMedia::Matte,
            target_ppi: 300.0,
            viewing_distance_in: 14.0,
            amount: SharpenAmount::Standard,
            threshold: 0.01,
            halo_limit: 0.2,
        };
        let sh = GpuSharpenParams::from_output_sharpen(&sh_opts).unwrap();
        let op1 = GpuOpChainParams {
            gain_bias: Some(([1.12, 0.96, 1.05, 1.0], [0.01, 0.0, -0.01, 0.0])),
            clamp: Some(([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])),
            ..GpuOpChainParams::default()
        };
        let op2 = GpuOpChainParams {
            gain_bias: Some(([0.97, 1.03, 0.99, 1.0], [0.005, -0.005, 0.01, 0.0])),
            clamp: Some(([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])),
            ..GpuOpChainParams::default()
        };
        let tm = ToneMapParams {
            curve: ToneMapCurve::Filmic,
            exposure_ev: 0.2,
            white_point: 3.0,
            chroma_preserve: 0.5,
        };

        // 1. Sharpen -> OpChain -> CubeLut -> SoftProof (5 -> 2 dispatches, no pong slot).
        let mut g_sh_ep = GpuGraph::new();
        g_sh_ep
            .sharpen(sh)
            .opchain(op1)
            .cube_lut(GpuCubeLutParams::from_arc(Arc::clone(&lut3), lut_opts))
            .soft_proof(sp.clone());
        for &(w, h) in &[(73u32, 53u32), (131, 97)] {
            let src = make_rgba(w, h, 0x5100 ^ u64::from(w));
            let frame_b = u64::from(w) * u64::from(h) * 16;
            let plan = gpu
                .plan_graph(w, h, GpuImageFormat::RgbaF32, &g_sh_ep, &budget)
                .unwrap();
            assert_eq!(plan.kernel_steps, 2);
            let aux_approx = (lut3.table_bytes() + sp.program.byte_len()) as u64 + 2048;
            assert!(
                plan.estimated_peak_bytes < frame_b * 3 + aux_approx,
                "FusedSharpen should omit pong slot: peak={} 3*frame+aux={}",
                plan.estimated_peak_bytes,
                frame_b * 3 + aux_approx
            );
            let full = gpu
                .run_graph_rgba_f32(w, h, &src, &g_sh_ep, &budget)
                .unwrap();
            assert_eq!(full.telemetry.transfer.compute_dispatches, 2);
            assert_eq!(full.telemetry.transfer.vram_live_bytes, 0);

            let mut cpu = src.clone();
            sharpen_for_output_rgba_f32(w, h, &mut cpu, &sh_opts, &budget).unwrap();
            apply_opchain_cpu(&mut cpu, &op1);
            lut3.apply_rgba_f32_with_options(&mut cpu, lut_opts)
                .unwrap();
            tf.apply_rgba_f32_in_place(&mut cpu, false, &budget)
                .unwrap();
            let diff = max_abs_diff(&full.pixels, &cpu, &format!("sh_ep {w}x{h}"));
            assert!(diff <= 1e-4, "sh_ep {w}x{h} diff={diff}");

            let vram_cap = 320 * 1024;
            for edge in [13u32, 19, 29] {
                let tiled = gpu
                    .run_graph_rgba_f32_tiled(
                        (w, h),
                        &src,
                        &g_sh_ep,
                        GpuTileConfig {
                            max_tile_edge: Some(edge),
                            max_tile_vram_bytes: Some(vram_cap),
                            ..GpuTileConfig::default()
                        },
                        &budget,
                    )
                    .unwrap();
                assert!(tiled.plan.tile_count > 1);
                assert_bit_eq(
                    &tiled.pixels,
                    &full.pixels,
                    &format!("sh_ep seam {w}x{h} e={edge}"),
                );
                assert!(
                    tiled.telemetry.transfer.vram_peak_bytes
                        <= tiled.plan.estimated_peak_vram_bytes
                );
                assert!(tiled.telemetry.transfer.vram_peak_bytes <= vram_cap);
                assert_eq!(tiled.telemetry.transfer.vram_live_bytes, 0);
            }
        }

        // 2. Full 6-op chain: OpChain -> ToneMap -> CubeLut -> Sharpen -> SoftProof -> OpChain
        //    (7 -> 3 dispatches) on 73x53 + tight ResourceBudget two-phase fallback.
        let (w, h) = (73u32, 53u32);
        let src = make_rgba(w, h, 0x7353);
        let mut g_full = GpuGraph::new();
        g_full
            .opchain(op1)
            .tone_map(tm)
            .unwrap()
            .cube_lut(GpuCubeLutParams::from_arc(Arc::clone(&lut3), lut_opts))
            .sharpen(sh)
            .soft_proof(sp)
            .opchain(op2);
        let plan = gpu
            .plan_graph(w, h, GpuImageFormat::RgbaF32, &g_full, &budget)
            .unwrap();
        assert_eq!(plan.kernel_steps, 3);
        let full = gpu
            .run_graph_rgba_f32(w, h, &src, &g_full, &budget)
            .unwrap();
        assert_eq!(full.telemetry.transfer.compute_dispatches, 3);
        let mut cpu = src.clone();
        apply_opchain_cpu(&mut cpu, &op1);
        apply_tone_map_rgba_f32(w, h, &mut cpu, tm).unwrap();
        lut3.apply_rgba_f32_with_options(&mut cpu, lut_opts)
            .unwrap();
        sharpen_for_output_rgba_f32(w, h, &mut cpu, &sh_opts, &budget).unwrap();
        tf.apply_rgba_f32_in_place(&mut cpu, false, &budget)
            .unwrap();
        apply_opchain_cpu(&mut cpu, &op2);
        let diff = max_abs_diff(&full.pixels, &cpu, "full6 73x53");
        assert!(diff <= 1e-4, "full6 diff={diff}");

        let tiled = gpu
            .run_graph_rgba_f32_tiled(
                (w, h),
                &src,
                &g_full,
                GpuTileConfig {
                    max_tile_edge: Some(19),
                    max_tile_vram_bytes: Some(320 * 1024),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert!(tiled.plan.tile_count >= 12);
        assert_bit_eq(&tiled.pixels, &full.pixels, "full6 tiled seam");
        assert!(tiled.telemetry.transfer.vram_peak_bytes <= 320 * 1024);
        assert_eq!(tiled.telemetry.transfer.vram_live_bytes, 0);

        // Exact-byte tight ResourceBudget triggers two-phase drop-before-readback path.
        let mut exact = budget.clone();
        exact.max_live_bytes = plan.estimated_peak_bytes;
        exact.max_total_bytes = plan.estimated_total_bytes + plan.output_bytes;
        let exact_out = gpu.run_graph_rgba_f32(w, h, &src, &g_full, &exact).unwrap();
        assert_bit_eq(&exact_out.pixels, &full.pixels, "full6 exact budget");
        assert!(exact_out.telemetry.transfer.vram_peak_bytes <= plan.estimated_peak_bytes);
        assert_eq!(exact_out.telemetry.transfer.vram_live_bytes, 0);

        let mut too_tight = exact.clone();
        too_tight.max_live_bytes = plan.estimated_peak_bytes - 1;
        assert!(matches!(
            gpu.run_graph_rgba_f32(w, h, &src, &g_full, &too_tight),
            Err(ImgError::BudgetExceeded { .. })
        ));

        // 3. OpChain -> CubeLut -> Sharpen (4 -> 3 dispatches) on 73x53.
        let mut g_ocs = GpuGraph::new();
        g_ocs
            .opchain(op1)
            .cube_lut(GpuCubeLutParams::from_arc(Arc::clone(&lut3), lut_opts))
            .sharpen(sh);
        let ocs_full = gpu.run_graph_rgba_f32(w, h, &src, &g_ocs, &budget).unwrap();
        assert_eq!(ocs_full.telemetry.transfer.compute_dispatches, 3);
        let mut ocs_cpu = src.clone();
        apply_opchain_cpu(&mut ocs_cpu, &op1);
        lut3.apply_rgba_f32_with_options(&mut ocs_cpu, lut_opts)
            .unwrap();
        sharpen_for_output_rgba_f32(w, h, &mut ocs_cpu, &sh_opts, &budget).unwrap();
        assert!(max_abs_diff(&ocs_full.pixels, &ocs_cpu, "ocs 73x53") <= 1e-4);
        let ocs_tiled = gpu
            .run_graph_rgba_f32_tiled(
                (w, h),
                &src,
                &g_ocs,
                GpuTileConfig {
                    max_tile_edge: Some(19),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert_bit_eq(&ocs_tiled.pixels, &ocs_full.pixels, "ocs tiled seam");

        // 4. SeparableConvolve -> OpChain -> CubeLut (exercises rgba_mega compact ROI with halo > 0).
        let mut g_conv = GpuGraph::new();
        g_conv
            .push(GpuGraphOp::SeparableConvolve {
                weights: vec![0.0625, 0.25, 0.375, 0.25, 0.0625],
                border: BorderMode::Clamp,
            })
            .opchain(op1)
            .cube_lut(GpuCubeLutParams::from_arc(lut3, lut_opts));
        assert_eq!(g_conv.required_halo(w, h).unwrap(), 2);
        let c_full = gpu
            .run_graph_rgba_f32(w, h, &src, &g_conv, &budget)
            .unwrap();
        assert_eq!(c_full.telemetry.transfer.compute_dispatches, 3);
        let c_tiled = gpu
            .run_graph_rgba_f32_tiled(
                (w, h),
                &src,
                &g_conv,
                GpuTileConfig {
                    max_tile_edge: Some(17),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert!(c_tiled.plan.tile_count >= 16);
        assert_bit_eq(
            &c_tiled.pixels,
            &c_full.pixels,
            "conv+mega compact ROI seam",
        );
        assert_eq!(c_tiled.telemetry.transfer.vram_live_bytes, 0);
    }

    #[test]
    fn wgpu_mega_pinned_and_workspace_reuse_shrink_and_owner_guard() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let lut17 = make_lut_3d(17, false, &budget);
        let op = GpuOpChainParams {
            gain_bias: Some(([1.08, 0.95, 1.03, 1.0], [0.01, -0.01, 0.02, 0.0])),
            clamp: Some(([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])),
            ..GpuOpChainParams::default()
        };
        let mut g = GpuGraph::new();
        g.opchain(op)
            .tone_map(ToneMapParams::default())
            .unwrap()
            .cube_lut(GpuCubeLutParams::from_arc(
                Arc::clone(&lut17),
                LutApplyOptions::default(),
            ));

        let (bw, bh) = (131u32, 97u32);
        let big_a = make_rgba(bw, bh, 0x1111);
        let big_b = make_rgba(bw, bh, 0x2222);
        let big_bytes = u64::from(bw) * u64::from(bh) * 16;
        let big_plan = gpu
            .plan_graph(bw, bh, GpuImageFormat::RgbaF32, &g, &budget)
            .unwrap();
        let ref_a = gpu.run_graph_rgba_f32(bw, bh, &big_a, &g, &budget).unwrap();
        let ref_b = gpu.run_graph_rgba_f32(bw, bh, &big_b, &g, &budget).unwrap();

        // Pinned single-submit RGBA (empty + fused + repeated reuse).
        let mut ring =
            PinnedStagingRing::for_tuning(&gpu, gpu.tuning(), big_bytes, big_bytes, &budget)
                .unwrap();
        let empty = GpuGraph::new();
        let p_empty = gpu
            .run_graph_rgba_f32_pinned(&mut ring, (bw, bh), &big_a, &empty, &budget)
            .unwrap();
        assert_bit_eq(&p_empty.pixels, &big_a, "pinned empty");
        assert_eq!(p_empty.telemetry.transfer.vram_live_bytes, 0);

        let p_a = gpu
            .run_graph_rgba_f32_pinned(&mut ring, (bw, bh), &big_a, &g, &budget)
            .unwrap();
        let p_b = gpu
            .run_graph_rgba_f32_pinned(&mut ring, (bw, bh), &big_b, &g, &budget)
            .unwrap();
        assert_bit_eq(&p_a.pixels, &ref_a.pixels, "pinned a");
        assert_bit_eq(&p_b.pixels, &ref_b.pixels, "pinned b");
        assert_eq!(p_a.telemetry.transfer.compute_dispatches, 1);
        assert_eq!(p_a.telemetry.transfer.readback_count, 1);
        assert_eq!(p_a.telemetry.transfer.vram_live_bytes, 0);
        assert_eq!(
            p_a.telemetry.used_timestamp_query,
            p_a.telemetry.t_gpu_ns.is_some()
        );

        // Persistent GpuGraphWorkspace: cold -> warm -> smaller loose -> smaller exact -> tight -> swap -> clear.
        let mut ws: GpuGraphWorkspace = gpu.create_graph_workspace();
        assert_eq!(ws.reserved_bytes(), 0);

        let w_cold = gpu
            .run_graph_rgba_f32_in_workspace(&mut ws, (bw, bh), &big_a, &g, &budget)
            .unwrap();
        assert_bit_eq(&w_cold.pixels, &ref_a.pixels, "ws cold");
        assert_eq!(w_cold.telemetry.transfer.vram_live_bytes, 0);
        assert!(w_cold.telemetry.transfer.h2d_bytes >= big_bytes + lut17.table_bytes() as u64);
        let big_reserved = ws.reserved_bytes();
        assert_eq!(
            big_reserved,
            big_plan.estimated_peak_bytes + big_plan.output_bytes
        );

        let w_warm = gpu
            .run_graph_rgba_f32_in_workspace(&mut ws, (bw, bh), &big_b, &g, &budget)
            .unwrap();
        assert_bit_eq(&w_warm.pixels, &ref_b.pixels, "ws warm");
        assert_eq!(
            w_warm.telemetry.transfer.h2d_bytes, big_bytes,
            "warm workspace call must upload input pixels only"
        );
        assert_eq!(ws.reserved_bytes(), big_reserved);
        assert_eq!(w_warm.telemetry.transfer.vram_peak_bytes, big_reserved);
        assert_eq!(w_warm.telemetry.transfer.vram_live_bytes, 0);

        // Smaller frame, same graph, loose budget: reuses slots AND cached 17^3 mega_data.
        let (sw, sh) = (73u32, 53u32);
        let small = make_rgba(sw, sh, 0x3333);
        let small_bytes = u64::from(sw) * u64::from(sh) * 16;
        let small_plan = gpu
            .plan_graph(sw, sh, GpuImageFormat::RgbaF32, &g, &budget)
            .unwrap();
        let ref_s = gpu.run_graph_rgba_f32(sw, sh, &small, &g, &budget).unwrap();
        let w_small_loose = gpu
            .run_graph_rgba_f32_in_workspace(&mut ws, (sw, sh), &small, &g, &budget)
            .unwrap();
        assert_bit_eq(&w_small_loose.pixels, &ref_s.pixels, "ws small loose");
        assert_eq!(
            w_small_loose.telemetry.transfer.h2d_bytes,
            small_bytes + 48,
            "only the 48 B rgba_mega uniform should re-upload on resize"
        );
        assert_eq!(ws.reserved_bytes(), big_reserved);

        // Exact single-submit budget trims oversized buffers to the exact small footprint.
        let small_single = small_plan.estimated_peak_bytes + small_plan.output_bytes;
        let mut shrink_b = budget.clone();
        shrink_b.max_live_bytes = small_single;
        shrink_b.max_total_bytes = small_single;
        let w_shrunk = gpu
            .run_graph_rgba_f32_in_workspace(&mut ws, (sw, sh), &small, &g, &shrink_b)
            .unwrap();
        assert_bit_eq(&w_shrunk.pixels, &ref_s.pixels, "ws shrunk");
        assert_eq!(ws.reserved_bytes(), small_single);
        assert!(ws.reserved_bytes() < big_reserved);

        // Ultra-tight budget clears workspace and falls back to two-phase readback.
        let mut tight_b = budget.clone();
        tight_b.max_live_bytes = small_plan.estimated_peak_bytes;
        tight_b.max_total_bytes = small_plan.estimated_total_bytes + small_plan.output_bytes;
        let w_tight = gpu
            .run_graph_rgba_f32_in_workspace(&mut ws, (sw, sh), &small, &g, &tight_b)
            .unwrap();
        assert_bit_eq(&w_tight.pixels, &ref_s.pixels, "ws tight");
        assert_eq!(ws.reserved_bytes(), 0);

        // 1 byte below estimated_peak_bytes fails closed.
        let mut fail_b = tight_b.clone();
        fail_b.max_live_bytes = small_plan.estimated_peak_bytes - 1;
        assert!(matches!(
            gpu.run_graph_rgba_f32_in_workspace(&mut ws, (sw, sh), &small, &g, &fail_b),
            Err(ImgError::BudgetExceeded { .. })
        ));

        // Graph swap (Sharpen + OpChain) invalidates cache cleanly.
        let mut g2 = GpuGraph::new();
        g2.sharpen(GpuSharpenParams::unsharp_mask(1.2, 0.7, 0.0).unwrap())
            .opchain(op);
        let ref_g2 = gpu
            .run_graph_rgba_f32(sw, sh, &small, &g2, &budget)
            .unwrap();
        let w_g2 = gpu
            .run_graph_rgba_f32_in_workspace(&mut ws, (sw, sh), &small, &g2, &budget)
            .unwrap();
        assert_bit_eq(&w_g2.pixels, &ref_g2.pixels, "ws graph swap");
        assert_eq!(w_g2.telemetry.transfer.compute_dispatches, 2);
        assert!(ws.reserved_bytes() > 0);

        // Live warm graph swaps evict populated cached_graph/cached_aux/cached_prepared:
        // (1) same-shape graph with modified OpChain gain, (2) back to `g` (shared Arc<CubeLut>),
        // (3) warm repeat on a freshly built graph sharing the same Arc<CubeLut> (ptr_eq hit).
        let op_alt = GpuOpChainParams {
            gain_bias: Some(([0.72, 1.18, 0.85, 1.0], [0.05, -0.02, 0.01, 0.0])),
            ..op
        };
        let mut g2_alt = GpuGraph::new();
        g2_alt
            .sharpen(GpuSharpenParams::unsharp_mask(1.2, 0.7, 0.0).unwrap())
            .opchain(op_alt);
        let ref_g2_alt = gpu
            .run_graph_rgba_f32(sw, sh, &small, &g2_alt, &budget)
            .unwrap();
        assert_ne!(ref_g2_alt.pixels, ref_g2.pixels);
        let w_g2_alt = gpu
            .run_graph_rgba_f32_in_workspace(&mut ws, (sw, sh), &small, &g2_alt, &budget)
            .unwrap();
        assert_bit_eq(
            &w_g2_alt.pixels,
            &ref_g2_alt.pixels,
            "ws warm same-shape swap",
        );
        assert_eq!(w_g2_alt.telemetry.transfer.compute_dispatches, 2);
        assert!(w_g2_alt.telemetry.transfer.h2d_bytes > small_bytes);

        let w_back = gpu
            .run_graph_rgba_f32_in_workspace(&mut ws, (sw, sh), &small, &g, &budget)
            .unwrap();
        assert_bit_eq(&w_back.pixels, &ref_s.pixels, "ws warm swap back to g");
        assert_eq!(w_back.telemetry.transfer.compute_dispatches, 1);
        assert!(w_back.telemetry.transfer.h2d_bytes >= small_bytes + lut17.table_bytes() as u64);

        let mut g_shared = GpuGraph::new();
        g_shared
            .opchain(op)
            .tone_map(ToneMapParams::default())
            .unwrap()
            .cube_lut(GpuCubeLutParams::from_arc(
                Arc::clone(&lut17),
                LutApplyOptions::default(),
            ));
        let w_shared = gpu
            .run_graph_rgba_f32_in_workspace(&mut ws, (sw, sh), &small, &g_shared, &budget)
            .unwrap();
        assert_bit_eq(
            &w_shared.pixels,
            &ref_s.pixels,
            "ws warm shared Arc<CubeLut>",
        );
        assert_eq!(w_shared.telemetry.transfer.h2d_bytes, small_bytes);
        ws.clear();
        assert_eq!(ws.reserved_bytes(), 0);

        // Cross-device rejection.
        let other = WgpuBackend::new().expect("second wgpu backend");
        assert!(matches!(
            other.run_graph_rgba_f32_in_workspace(&mut ws, (sw, sh), &small, &g2, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            other.run_graph_rgba_f32_pinned(&mut ring, (sw, sh), &small, &g2, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        ring.destroy();
    }
}
