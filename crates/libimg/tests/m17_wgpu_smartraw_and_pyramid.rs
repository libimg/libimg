//! Facade integration tests for M17 Wave 3: `TilePyramid`, dynamic `TargetCapabilities` /
//! `TuningProfile`, and (under `--features wgpu`) direct CPU-vs-GPU parity of SmartRAW
//! `BayerDemosaic` + `HighlightRecover` against `libimg_raw` plus an end-to-end GPU-resident
//! SmartRAW `GpuGraph`.

use libimg::{
    CpuBackend, MipDownsampleFilter, PyramidConfig, PyramidTileCoord, RectU32, ResourceBudget,
    TargetCapabilities, TilePyramid, TuningOverrides, TuningProfile,
};

#[test]
fn facade_pyramid_and_tuning_profile_exports_work() {
    let budget = ResourceBudget::default();
    let caps = TargetCapabilities::detect();
    let profile = TuningProfile::for_capabilities(&caps);
    profile.validate().unwrap();
    let overridden = profile
        .with_overrides(TuningOverrides {
            tile_edge: Some(128),
            ..TuningOverrides::default()
        })
        .unwrap();
    assert_eq!(overridden.tile_edge, 128);
    let _backend = CpuBackend::new().with_tuning_profile(overridden).unwrap();

    let pixels = vec![[0.25f32, 0.5, 0.75, 1.0]; 33 * 19];
    let view = libimg::ImageViewF32::new(33, 19, &pixels).unwrap();
    let pyr = TilePyramid::build(
        &view,
        PyramidConfig {
            tile_edge: 16,
            filter: MipDownsampleFilter::Lanczos,
            ..PyramidConfig::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(pyr.base_dims(), (33, 19));
    let tiles = pyr
        .base()
        .tiles_for_roi(RectU32 {
            x: 0,
            y: 0,
            width: 33,
            height: 19,
        })
        .collect_checked(&budget)
        .unwrap();
    assert_eq!(tiles.len(), 6);
    assert_eq!(
        tiles[0],
        PyramidTileCoord {
            level: 0,
            tx: 0,
            ty: 0,
        }
    );
}

#[cfg(feature = "wgpu")]
mod wgpu_smartraw {
    use libimg::raw::{
        DemosaicAlgorithm, HighlightRecoveryMode, HighlightRecoveryParams, RawMosaicBuffer,
        demosaic_bayer, recover_highlights_rgba_f32,
    };
    use libimg::{
        BitDepth, BorderMode, CfaPattern, GpuBayerAlgorithm, GpuBayerDemosaicParams,
        GpuCapabilities, GpuGraph, GpuHighlightRecoverParams, GpuHighlightRecoveryMode,
        GpuMemoryArchitecture, GpuOpChainParams, ImageViewF32, MemoryArchitecture, ResampleFilter,
        ResourceBudget, SpatialOp, TargetCapabilities, ToneMapCurve, ToneMapParams, TuningProfile,
        WgpuBackend, apply_tone_map_rgba_f32, downsample_box2x2_rgba_f32,
    };

    fn assert_close(got: &[[f32; 4]], exp: &[[f32; 4]], tol: f32, label: &str) {
        assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
        let mut max_err = 0.0f32;
        let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
        for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
            for c in 0..4 {
                assert!(g[c].is_finite(), "{label}: non-finite gpu[{i}][{c}]");
                let d = (g[c] - e[c]).abs();
                if d > max_err {
                    max_err = d;
                    worst = (i, c, g[c], e[c]);
                }
            }
        }
        assert!(
            max_err <= tol,
            "{label}: max_err={max_err} > tol={tol} at px={} ch={} (gpu={}, cpu={})",
            worst.0,
            worst.1,
            worst.2,
            worst.3
        );
    }

    fn bayer_channel(pattern: CfaPattern, x: u32, y: u32) -> usize {
        let pat_xor = match pattern {
            CfaPattern::Rggb => 0,
            CfaPattern::Grbg => 1,
            CfaPattern::Gbrg => 2,
            CfaPattern::Bggr => 3,
            _ => unreachable!(),
        };
        match (((y & 1) << 1) | (x & 1)) ^ pat_xor {
            0 => 0,
            1 | 2 => 1,
            _ => 2,
        }
    }

    fn make_cfa_u16(w: u32, h: u32, seed: u32) -> Vec<u16> {
        let mut out = Vec::with_capacity((w as usize) * (h as usize));
        for y in 0..h {
            for x in 0..w {
                let v = x
                    .wrapping_mul(197)
                    .wrapping_add(y.wrapping_mul(353))
                    .wrapping_add(seed.wrapping_mul(89));
                out.push((v % 65_536) as u16);
            }
        }
        out
    }

    #[test]
    fn gpu_bayer_demosaic_matches_libimg_raw_cpu_all_patterns_and_algos() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let patterns = [
            CfaPattern::Rggb,
            CfaPattern::Grbg,
            CfaPattern::Gbrg,
            CfaPattern::Bggr,
        ];
        let algos = [
            (DemosaicAlgorithm::Bilinear, GpuBayerAlgorithm::Bilinear),
            (
                DemosaicAlgorithm::MalvarHeCutler,
                GpuBayerAlgorithm::MalvarHeCutler,
            ),
        ];

        for &(w, h) in &[
            (1u32, 1u32),
            (1, 5),
            (5, 1),
            (2, 2),
            (3, 3),
            (17, 19),
            (35, 27),
        ] {
            let samples = make_cfa_u16(w, h, w * 17 + h);
            let plane: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 65_535.0).collect();
            for &pattern in &patterns {
                let mosaic = RawMosaicBuffer::new(
                    w,
                    h,
                    pattern,
                    BitDepth::new(16).unwrap(),
                    samples.clone(),
                )
                .unwrap();
                for &(cpu_algo, gpu_algo) in &algos {
                    let cpu = demosaic_bayer(&mosaic, cpu_algo, &budget).unwrap();
                    let mut graph = GpuGraph::new();
                    graph.bayer_demosaic(GpuBayerDemosaicParams::new(pattern, gpu_algo));
                    let out = gpu
                        .run_graph_bayer_f32(w, h, &plane, &graph, &budget)
                        .unwrap();
                    assert_eq!((out.width, out.height), (w, h));
                    assert_eq!(out.telemetry.transfer.readback_count, 1);
                    assert_close(
                        &out.pixels,
                        &cpu,
                        1e-5,
                        &format!("demosaic {w}x{h} {pattern:?} {gpu_algo:?}"),
                    );
                }
            }
        }

        // Verify pre-demosaic wb_gains matches pre-multiplying the CFA plane on the host.
        let (w, h) = (19u32, 17u32);
        let wb = [2.1f32, 1.0, 1.65];
        let base_plane: Vec<f32> = make_cfa_u16(w, h, 42)
            .into_iter()
            .map(|s| f32::from(s) / 65_535.0)
            .collect();
        for &pattern in &patterns {
            let mut premul = base_plane.clone();
            for y in 0..h {
                for x in 0..w {
                    let idx = (y * w + x) as usize;
                    premul[idx] *= wb[bayer_channel(pattern, x, y)];
                }
            }
            let mut g_wb = GpuGraph::new();
            g_wb.bayer_demosaic(GpuBayerDemosaicParams {
                pattern,
                algorithm: GpuBayerAlgorithm::MalvarHeCutler,
                wb_gains: wb,
            });
            let mut g_unit = GpuGraph::new();
            g_unit.bayer_demosaic(GpuBayerDemosaicParams::new(
                pattern,
                GpuBayerAlgorithm::MalvarHeCutler,
            ));
            let a = gpu
                .run_graph_bayer_f32(w, h, &base_plane, &g_wb, &budget)
                .unwrap();
            let b = gpu
                .run_graph_bayer_f32(w, h, &premul, &g_unit, &budget)
                .unwrap();
            assert_close(&a.pixels, &b.pixels, 1e-6, &format!("wb_gains {pattern:?}"));
        }
    }

    #[test]
    fn gpu_highlight_recovery_matches_libimg_raw_cpu() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let (w, h) = (21u32, 19u32);
        let wb = [2.0f32, 1.0, 1.6];

        // Mix unclipped, single-channel clipped (green), two-channel clipped (G+B),
        // all-clipped, and border-clipped pixels across the 16x16 workgroup boundary.
        let mut src = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let px = match i % 7 {
                    0 => [0.65, 0.45, 0.30, 0.9],
                    1 => [1.45, 1.00, 0.95, 1.0], // G clipped
                    2 => [1.80, 1.00, 1.60, 0.8], // G & B clipped
                    3 => [2.00, 1.00, 1.60, 1.0], // all clipped
                    4 => [0.35, 0.55, 0.70, 0.5],
                    5 => [0.80, 0.60, 0.25, 1.0],
                    _ => [0.0, 0.0, 0.0, 1.0],
                };
                src.push(px);
            }
        }

        let modes = [
            (HighlightRecoveryMode::Clip, GpuHighlightRecoveryMode::Clip),
            (
                HighlightRecoveryMode::ColorRatio,
                GpuHighlightRecoveryMode::ColorRatio,
            ),
            (HighlightRecoveryMode::Lch, GpuHighlightRecoveryMode::Lch),
        ];
        for &(cpu_mode, gpu_mode) in &modes {
            for &threshold in &[0.85f32, 0.98] {
                for &strength in &[0.0f32, 0.5, 1.0] {
                    let mut cpu = src.clone();
                    recover_highlights_rgba_f32(
                        w,
                        h,
                        &mut cpu,
                        wb,
                        HighlightRecoveryParams {
                            mode: cpu_mode,
                            threshold,
                            strength,
                        },
                    )
                    .unwrap();

                    let mut graph = GpuGraph::new();
                    graph.highlight_recover(GpuHighlightRecoverParams {
                        mode: gpu_mode,
                        wb_gains: wb,
                        threshold,
                        strength,
                    });
                    let out = gpu.run_graph_rgba_f32(w, h, &src, &graph, &budget).unwrap();
                    assert_close(
                        &out.pixels,
                        &cpu,
                        1e-4,
                        &format!("highlight {gpu_mode:?} thr={threshold} str={strength}"),
                    );
                }
            }
        }
    }

    #[test]
    fn end_to_end_smartraw_gpu_graph_and_adapter_tuning_profile() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();

        // Bridge probed GpuAdapterInfo into libimg-hal TargetCapabilities / TuningProfile.
        let info = gpu.adapter_info();
        let mem_arch = match info.memory_architecture {
            GpuMemoryArchitecture::Unified => MemoryArchitecture::Unified,
            GpuMemoryArchitecture::Discrete => MemoryArchitecture::Discrete,
            GpuMemoryArchitecture::Software => MemoryArchitecture::Software,
        };
        let caps = TargetCapabilities::detect().with_gpu(GpuCapabilities {
            memory_architecture: mem_arch,
            is_apple_gpu: info.is_apple_gpu,
            supports_dynamic_caching: false,
            supports_mappable_primary_buffers: info.supports_mappable_primary_buffers,
            supports_timestamp_query: info.supports_timestamp_query,
            max_workgroup_size: info.max_workgroup_size,
            max_workgroup_invocations: info.max_workgroup_invocations,
            max_workgroup_storage_bytes: info.max_workgroup_storage_bytes,
            core_count: None,
            unified_memory_bytes: None,
            max_buffer_bytes: Some(info.max_buffer_bytes),
            max_storage_buffer_binding_size: Some(info.max_storage_buffer_binding_size),
        });
        let profile = TuningProfile::for_capabilities(&caps);
        profile.validate().unwrap();
        assert_eq!(profile.zero_copy_preferred, gpu.uses_zero_copy_staging());

        // End-to-end SmartRAW pipeline: BayerDemosaic -> HighlightRecover -> OpChain ->
        // ToneMap(AgX) -> SeparableGaussian -> Resample(Lanczos3) -> Mipmap2x2.
        let (w, h) = (35u32, 27u32);
        let samples = make_cfa_u16(w, h, 77);
        let plane: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 65_535.0).collect();
        let wb = [1.0f32, 1.0, 1.0];
        let tm = ToneMapParams {
            curve: ToneMapCurve::AgX,
            exposure_ev: 0.5,
            white_point: 4.0,
            chroma_preserve: 0.5,
        };

        let mut graph = GpuGraph::new();
        graph
            .bayer_demosaic(GpuBayerDemosaicParams::new(
                CfaPattern::Rggb,
                GpuBayerAlgorithm::MalvarHeCutler,
            ))
            .highlight_recover(GpuHighlightRecoverParams {
                mode: GpuHighlightRecoveryMode::Lch,
                wb_gains: wb,
                threshold: 0.9,
                strength: 0.8,
            })
            .opchain(GpuOpChainParams::gain_bias(
                [1.3, 1.0, 1.15, 1.0],
                [0.0, 0.0, 0.0, 0.0],
            ))
            .tone_map(tm)
            .unwrap()
            .separable_gaussian(1.0, BorderMode::Clamp)
            .unwrap()
            .resample(20, 14, ResampleFilter::Lanczos3, BorderMode::Clamp)
            .mipmap_2x2();

        let out = gpu
            .run_graph_bayer_f32(w, h, &plane, &graph, &budget)
            .unwrap();
        assert_eq!((out.width, out.height), (10, 7));
        assert_eq!(out.telemetry.transfer.readback_count, 1);
        assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
        // 1 demosaic + 1 highlight + 1 fused rgba_mega (OpChain + ToneMap)
        // + 2 separable Gaussian + 2 resample + 1 mipmap = 8 dispatches.
        assert_eq!(out.telemetry.transfer.compute_dispatches, 8);

        // CPU reference.
        let mosaic =
            RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::new(16).unwrap(), samples)
                .unwrap();
        let mut cpu = demosaic_bayer(&mosaic, DemosaicAlgorithm::MalvarHeCutler, &budget).unwrap();
        recover_highlights_rgba_f32(
            w,
            h,
            &mut cpu,
            wb,
            HighlightRecoveryParams {
                mode: HighlightRecoveryMode::Lch,
                threshold: 0.9,
                strength: 0.8,
            },
        )
        .unwrap();
        for p in &mut cpu {
            p[0] *= 1.3;
            p[2] *= 1.15;
        }
        apply_tone_map_rgba_f32(w, h, &mut cpu, tm).unwrap();
        let (_, _, cpu) = SpatialOp::SeparableGaussian {
            sigma: 1.0,
            border: BorderMode::Clamp,
        }
        .apply_rgba_f32(w, h, &cpu)
        .unwrap();
        let (_, _, cpu) = SpatialOp::Lanczos3Resize {
            dst_width: 20,
            dst_height: 14,
            border: BorderMode::Clamp,
        }
        .apply_rgba_f32(w, h, &cpu)
        .unwrap();
        let mut cpu_mip = vec![[0.0f32; 4]; 10 * 7];
        downsample_box2x2_rgba_f32(&ImageViewF32::new(20, 14, &cpu).unwrap(), &mut cpu_mip)
            .unwrap();
        assert_close(&out.pixels, &cpu_mip, 1e-4, "e2e smartraw gpu graph");
    }

    fn assert_close_stats(
        got: &[[f32; 4]],
        exp: &[[f32; 4]],
        max_tol: f32,
        mean_tol: f64,
        label: &str,
    ) {
        assert_close(got, exp, max_tol, label);
        let mut sum = 0.0f64;
        for (g, e) in got.iter().zip(exp.iter()) {
            for c in 0..4 {
                sum += f64::from((g[c] - e[c]).abs());
            }
        }
        let mean = sum / ((got.len().max(1) * 4) as f64);
        assert!(
            mean <= mean_tol,
            "{label}: mean_abs_err={mean} > mean_tol={mean_tol}"
        );
    }

    fn gpu_xtrans_of(xp: &libimg::raw::XTransPattern) -> libimg::GpuXTransPattern {
        let mut idx = [0u8; 36];
        for y in 0..6 {
            for x in 0..6 {
                idx[y * 6 + x] = xp.rgb_index_at(x, y) as u8;
            }
        }
        libimg::GpuXTransPattern::from_rgb_indices(idx).unwrap()
    }

    #[test]
    fn gpu_xtrans_demosaic_and_cfa_denoise_match_libimg_raw_cpu() {
        use libimg::raw::{RawDenoiseParams, XTransPattern, demosaic_xtrans, denoise_cfa_plane};
        use libimg::{GpuCfaDenoiseParams, GpuXTransDemosaicParams};

        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let xps = [
            XTransPattern::STANDARD,
            XTransPattern::STANDARD.shifted(2, 3),
            XTransPattern::STANDARD.shifted(5, 1),
        ];

        for &(w, h) in &[
            (1u32, 1u32),
            (1, 5),
            (5, 1),
            (2, 2),
            (3, 3),
            (6, 6),
            (17, 19),
            (35, 27),
        ] {
            let samples = make_cfa_u16(w, h, w * 31 + h);
            let plane: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 65_535.0).collect();
            for (pi, xp) in xps.iter().enumerate() {
                let mosaic = RawMosaicBuffer::new_xtrans(
                    w,
                    h,
                    *xp,
                    BitDepth::new(16).unwrap(),
                    samples.clone(),
                )
                .unwrap();
                let cpu =
                    demosaic_xtrans(&mosaic, DemosaicAlgorithm::XTransBilinear, &budget).unwrap();
                let mut g = GpuGraph::new();
                g.xtrans_demosaic(GpuXTransDemosaicParams::new(gpu_xtrans_of(xp)));
                let out = gpu.run_graph_bayer_f32(w, h, &plane, &g, &budget).unwrap();
                assert_eq!(out.telemetry.transfer.readback_count, 1);
                assert_close_stats(
                    &out.pixels,
                    &cpu,
                    1e-5,
                    1e-6,
                    &format!("xtrans {w}x{h} phase={pi}"),
                );
            }
        }

        // CFA denoise parity (including off/copy, individual sub-passes, combined, and NaN/Inf).
        // Compare native-channel output by running the same demosaic kernel on CPU-denoised plane
        // vs GPU-resident `CfaDenoise -> Demosaic` (zero intermediate readback).
        let configs = [
            (0.0f32, 0.0f32, 0.0f32, 0.0f32),
            (0.25, 0.0, 0.0, 0.0),
            (0.0, 0.08, 0.0, 0.0),
            (0.0, 0.0, 0.6, 0.0),
            (0.20, 0.05, 0.55, 0.65),
        ];
        for &(w, h) in &[(1u32, 1u32), (23, 19)] {
            let mut plane: Vec<f32> = make_cfa_u16(w, h, 77)
                .into_iter()
                .map(|s| f32::from(s) / 65_535.0)
                .collect();
            if w * h > 20 {
                plane[0] = f32::NAN;
                plane[5] = f32::INFINITY;
                plane[17] = f32::NEG_INFINITY;
                plane[40] = -0.1;
                plane[100] = 2.5; // hot pixel
            }
            for &pat in &[
                CfaPattern::Rggb,
                CfaPattern::Grbg,
                CfaPattern::Gbrg,
                CfaPattern::Bggr,
                CfaPattern::XTrans6x6,
            ] {
                let xp = (pat == CfaPattern::XTrans6x6).then_some(xps[1]);
                let gxp = xp.as_ref().map(gpu_xtrans_of);
                for &(imp, geq, luma, det) in &configs {
                    if imp == 0.0 && geq == 0.0 && luma == 0.0 && w * h > 20 {
                        // Off/copy pass tested on finite plane so demosaic sees finite inputs.
                        let fin: Vec<f32> = plane
                            .iter()
                            .map(|&v| if v.is_finite() { v.max(0.0) } else { 0.0 })
                            .collect();
                        let mut g_gpu = GpuGraph::new();
                        g_gpu.cfa_denoise(GpuCfaDenoiseParams {
                            pattern: pat,
                            xtrans: gxp,
                            impulse_threshold: 0.0,
                            green_equilibration: 0.0,
                            luma_strength: 0.0,
                            detail_preserve: 0.0,
                        });
                        let mut g_ref = GpuGraph::new();
                        if let Some(p) = gxp {
                            g_gpu.xtrans_demosaic(GpuXTransDemosaicParams::new(p));
                            g_ref.xtrans_demosaic(GpuXTransDemosaicParams::new(p));
                        } else {
                            g_gpu.bayer_demosaic(GpuBayerDemosaicParams::new(
                                pat,
                                GpuBayerAlgorithm::Bilinear,
                            ));
                            g_ref.bayer_demosaic(GpuBayerDemosaicParams::new(
                                pat,
                                GpuBayerAlgorithm::Bilinear,
                            ));
                        }
                        let a = gpu
                            .run_graph_bayer_f32(w, h, &fin, &g_gpu, &budget)
                            .unwrap();
                        let b = gpu
                            .run_graph_bayer_f32(w, h, &fin, &g_ref, &budget)
                            .unwrap();
                        assert_close(&a.pixels, &b.pixels, 0.0, "cfa_denoise copy");
                        continue;
                    }
                    let mut cpu_plane = plane.clone();
                    if pat == CfaPattern::XTrans6x6 && imp == 0.0 && luma == 0.0 {
                        continue;
                    }
                    denoise_cfa_plane(
                        w,
                        h,
                        pat,
                        xp.as_ref(),
                        &mut cpu_plane,
                        RawDenoiseParams {
                            impulse_threshold: imp,
                            green_equilibration: geq,
                            luma_strength: luma,
                            detail_preserve: det,
                            ..RawDenoiseParams::default()
                        },
                        &budget,
                    )
                    .unwrap();
                    let mut g_gpu = GpuGraph::new();
                    g_gpu.cfa_denoise(GpuCfaDenoiseParams {
                        pattern: pat,
                        xtrans: gxp,
                        impulse_threshold: imp,
                        green_equilibration: geq,
                        luma_strength: luma,
                        detail_preserve: det,
                    });
                    let mut g_ref = GpuGraph::new();
                    if let Some(p) = gxp {
                        g_gpu.xtrans_demosaic(GpuXTransDemosaicParams::new(p));
                        g_ref.xtrans_demosaic(GpuXTransDemosaicParams::new(p));
                    } else {
                        g_gpu.bayer_demosaic(GpuBayerDemosaicParams::new(
                            pat,
                            GpuBayerAlgorithm::Bilinear,
                        ));
                        g_ref.bayer_demosaic(GpuBayerDemosaicParams::new(
                            pat,
                            GpuBayerAlgorithm::Bilinear,
                        ));
                    }
                    let a = gpu
                        .run_graph_bayer_f32(w, h, &plane, &g_gpu, &budget)
                        .unwrap();
                    let b = gpu
                        .run_graph_bayer_f32(w, h, &cpu_plane, &g_ref, &budget)
                        .unwrap();
                    assert_eq!(a.telemetry.transfer.readback_count, 1);
                    assert_close_stats(
                        &a.pixels,
                        &b.pixels,
                        2e-5,
                        2e-6,
                        &format!("cfa_denoise {w}x{h} {pat:?} ({imp},{geq},{luma},{det})"),
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_raw_denoise_rolloff_and_local_tonemap_match_cpu() {
        use libimg::raw::{RawDenoiseParams, denoise_rgba_f32};
        use libimg::{
            GpuRawDenoiseParams, GpuTuning, LocalToneMapParams, LocalToneMapRolloffParams,
            ToneMapRolloffCurve, ToneMapRolloffParams, apply_local_tone_map_rgba_f32,
            apply_local_tone_map_rolloff_rgba_f32, apply_tone_map_rolloff_rgba_f32,
        };

        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();

        // RawDenoise parity including 1x1, cross-tile 23x19, NaN/Inf/negative, alpha, and identity.
        for &(w, h) in &[(1u32, 1u32), (23, 19)] {
            let mut src = Vec::with_capacity((w * h) as usize);
            for i in 0..(w * h) {
                let r = ((i * 29 + 7) % 101) as f32 / 80.0 - 0.05;
                let g = ((i * 43 + 13) % 97) as f32 / 80.0;
                let b = ((i * 61 + 3) % 89) as f32 / 80.0;
                let a = ((i % 7) as f32 + 1.0) / 8.0;
                src.push([r, g, b, a]);
            }
            // Zero-strength identity on finite input.
            let mut g_id = GpuGraph::new();
            g_id.raw_denoise(GpuRawDenoiseParams::default());
            let id_out = gpu.run_graph_rgba_f32(w, h, &src, &g_id, &budget).unwrap();
            assert_close(&id_out.pixels, &src, 0.0, "raw_denoise identity");

            if src.len() > 20 {
                src[0] = [f32::NAN, 0.2, 0.3, 0.25];
                src[16] = [0.4, f32::INFINITY, 0.1, 0.5];
                src[39] = [-0.3, 0.2, f32::NEG_INFINITY, 0.75];
            }
            for &(ls, cs, det, bal) in &[
                (0.6f32, 0.0f32, 0.0f32, 0.0f32),
                (0.0, 0.7, 0.4, -0.8),
                (0.5, 0.6, 0.5, 0.8),
                (0.9, 0.9, 0.85, 0.0),
            ] {
                let mut cpu = src.clone();
                denoise_rgba_f32(
                    w,
                    h,
                    &mut cpu,
                    RawDenoiseParams {
                        post_luma_strength: ls,
                        chroma_strength: cs,
                        detail_preserve: det,
                        chroma_balance: bal,
                        ..RawDenoiseParams::default()
                    },
                    &budget,
                )
                .unwrap();
                let mut g = GpuGraph::new();
                g.raw_denoise(GpuRawDenoiseParams {
                    luma_strength: ls,
                    chroma_strength: cs,
                    detail_preserve: det,
                    chroma_balance: bal,
                });
                let out = gpu.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
                assert_close_stats(
                    &out.pixels,
                    &cpu,
                    2e-5,
                    2e-6,
                    &format!("raw_denoise {w}x{h} ({ls},{cs},{det},{bal})"),
                );
            }
        }

        // ToneMapRolloff parity across all 4 curves, shoulders, chroma_preserve, and NaN/Inf/neg.
        let (w, h) = (19u32, 17u32);
        let mut hdr = Vec::with_capacity((w * h) as usize);
        for i in 0..(w * h) {
            let t = (i as f32) / ((w * h) as f32);
            let s = 2.0f32.powf(-8.0 + 13.0 * t);
            hdr.push([s * 1.4, s * 0.9, s * 0.5, ((i % 5) as f32 + 1.0) / 5.0]);
        }
        hdr[0] = [f32::NAN, -2.0, f32::INFINITY, 0.25];
        hdr[1] = [f32::NEG_INFINITY, 0.0, 1e20, 0.5];
        hdr[2] = [100.0, 0.01, 0.0, 0.75];

        for curve in [
            ToneMapRolloffCurve::AgXSoft,
            ToneMapRolloffCurve::AgXPunchy,
            ToneMapRolloffCurve::FilmicShoulder,
            ToneMapRolloffCurve::FlatLog,
            ToneMapRolloffCurve::Sigmoid,
        ] {
            for shoulder in [0.0f32, 0.5, 1.0] {
                for chroma_preserve in [0.0f32, 0.6, 1.0] {
                    let p = ToneMapRolloffParams {
                        curve,
                        exposure_ev: 0.35,
                        white_point: 8.0,
                        shoulder,
                        chroma_preserve,
                    };
                    let mut cpu = hdr.clone();
                    apply_tone_map_rolloff_rgba_f32(w, h, &mut cpu, p).unwrap();
                    let mut g = GpuGraph::new();
                    g.tone_map_rolloff(p).unwrap();
                    let out = gpu.run_graph_rgba_f32(w, h, &hdr, &g, &budget).unwrap();
                    assert_close_stats(
                        &out.pixels,
                        &cpu,
                        5e-5,
                        5e-6,
                        &format!("rolloff {curve:?} s={shoulder} cp={chroma_preserve}"),
                    );
                }
            }
        }

        // LocalToneMap & LocalToneMapRolloff across shared-mem boundary (r=56) and fallback (r=57,64).
        let gpu = gpu
            .with_gpu_tuning(GpuTuning {
                workgroup_2d: [32, 8],
                ..GpuTuning::default()
            })
            .unwrap();
        for &(lw, lh) in &[(1u32, 1u32), (67, 65)] {
            let mut lsrc = Vec::with_capacity((lw * lh) as usize);
            for y in 0..lh {
                for x in 0..lw {
                    let base = if x < lw / 2 { 0.03f32 } else { 3.2f32 };
                    let rip = 1.0 + 0.25 * (((x * 7 + y * 11) % 9) as f32 / 8.0);
                    lsrc.push([base * rip * 1.2, base * rip, base * rip * 0.7, 0.8]);
                }
            }
            for radius in [1u32, 8, 56, 57, 64] {
                let p = LocalToneMapParams {
                    global: ToneMapParams {
                        curve: ToneMapCurve::AgX,
                        exposure_ev: 0.25,
                        white_point: 6.0,
                        chroma_preserve: 0.5,
                    },
                    radius,
                    edge_eps: 0.04,
                    shadows: 0.35,
                    highlights: -0.45,
                    detail: 1.15,
                };
                let mut cpu = lsrc.clone();
                apply_local_tone_map_rgba_f32(lw, lh, &mut cpu, p, &budget).unwrap();
                let mut g = GpuGraph::new();
                g.local_tone_map(p).unwrap();
                let out = gpu.run_graph_rgba_f32(lw, lh, &lsrc, &g, &budget).unwrap();
                assert_eq!(out.telemetry.transfer.readback_count, 1);
                assert_close_stats(
                    &out.pixels,
                    &cpu,
                    2e-4,
                    2e-5,
                    &format!("ltm {lw}x{lh} r={radius}"),
                );
            }
            // LocalToneMapRolloff active + no-op.
            for (sh, hi, det) in [(0.25f32, -0.4f32, 0.9f32), (0.0, 0.0, 1.0)] {
                let p = LocalToneMapRolloffParams {
                    rolloff: ToneMapRolloffParams {
                        curve: ToneMapRolloffCurve::AgXSoft,
                        exposure_ev: 0.15,
                        white_point: 8.0,
                        shoulder: 0.75,
                        chroma_preserve: 0.65,
                    },
                    radius: 8,
                    edge_eps: 0.04,
                    shadows: sh,
                    highlights: hi,
                    detail: det,
                };
                let mut cpu = lsrc.clone();
                apply_local_tone_map_rolloff_rgba_f32(lw, lh, &mut cpu, p, &budget).unwrap();
                let mut g = GpuGraph::new();
                g.local_tone_map_rolloff(p).unwrap();
                let out = gpu.run_graph_rgba_f32(lw, lh, &lsrc, &g, &budget).unwrap();
                assert_close_stats(
                    &out.pixels,
                    &cpu,
                    2e-4,
                    2e-5,
                    &format!("ltm_rolloff {lw}x{lh} ({sh},{hi},{det})"),
                );
            }
        }
    }

    #[test]
    fn develop_raw_wgpu_all_presets_tuning_bridge_and_unsupported_errors() {
        use libimg::raw::{
            DevelopParams, DngCameraProfile, LensCorrectionProfile, RawDenoiseParams,
            SmartRawPreset, XTransPattern, develop_raw_pixels, normalize_mosaic_f32,
        };
        use libimg::{
            ImgError, SimulationTarget, build_smartraw_gpu_graph, develop_raw_wgpu,
            gpu_capabilities_from_adapter, gpu_tuning_from_profile,
        };

        // Every M1..M6 SimulationTarget maps to a valid GpuTuning.
        for target in SimulationTarget::ALL {
            let caps = target.capabilities();
            let prof = TuningProfile::for_capabilities(&caps);
            let tuning = gpu_tuning_from_profile(&prof, caps.gpu.as_ref());
            tuning.validate().unwrap();
        }

        let raw_gpu = WgpuBackend::new().expect("wgpu backend");
        let gpu_caps = gpu_capabilities_from_adapter(raw_gpu.adapter_info());
        let target = TargetCapabilities::detect().with_gpu(gpu_caps);
        let tuning =
            gpu_tuning_from_profile(&TuningProfile::for_capabilities(&target), Some(&gpu_caps));
        let gpu = raw_gpu.with_gpu_tuning(tuning).unwrap();
        let budget = ResourceBudget::default();

        let (w, h) = (36u32, 24u32);
        let samples: Vec<u16> = (0..(w * h))
            .map(|i| {
                let v = (i.wrapping_mul(317) + 512) % 16_384;
                if i % 53 == 0 { 16_383 } else { v as u16 }
            })
            .collect();
        let cm1 = [
            [0.67, -0.17, -0.08],
            [-0.43, 1.21, 0.25],
            [-0.08, 0.16, 0.72],
        ];
        let cases = [
            (CfaPattern::Rggb, None, DemosaicAlgorithm::Bilinear),
            (CfaPattern::Rggb, None, DemosaicAlgorithm::MalvarHeCutler),
            (CfaPattern::Bggr, None, DemosaicAlgorithm::MalvarHeCutler),
            (
                CfaPattern::XTrans6x6,
                Some(XTransPattern::STANDARD),
                DemosaicAlgorithm::XTransBilinear,
            ),
            (
                CfaPattern::XTrans6x6,
                Some(XTransPattern::STANDARD.shifted(3, 2)),
                DemosaicAlgorithm::XTransBilinear,
            ),
        ];
        for (pat, xp, algo) in cases {
            let mosaic = match xp {
                Some(p) => RawMosaicBuffer::new_xtrans(
                    w,
                    h,
                    p,
                    BitDepth::new(14).unwrap(),
                    samples.clone(),
                )
                .unwrap(),
                None => {
                    RawMosaicBuffer::new(w, h, pat, BitDepth::new(14).unwrap(), samples.clone())
                        .unwrap()
                }
            };
            let mut base_p = DevelopParams::from_mosaic(&mosaic);
            base_p.algorithm = algo;
            base_p.black_level = [512.0; 4];
            base_p.white_level = [16_000.0; 4];
            base_p.as_shot_neutral = [0.52, 1.0, 0.64];
            base_p.color_matrix_1 = cm1;

            // Default (no SmartRAW), denoise-only clamped, and all 5 presets.
            let mut variants: Vec<(String, DevelopParams)> =
                vec![("default".into(), base_p.clone())];
            let mut dn_only = base_p.clone();
            dn_only.smart_raw.denoise = RawDenoiseParams {
                chroma_strength: 0.4,
                post_luma_strength: 0.25,
                detail_preserve: 0.5,
                ..RawDenoiseParams::default()
            };
            variants.push(("denoise_only".into(), dn_only));
            for preset in SmartRawPreset::ALL {
                let mut p = base_p.clone();
                p.smart_raw = preset.options_for_cfa(pat);
                variants.push((preset.as_str().into(), p));
            }

            for (name, p) in variants {
                let cpu = develop_raw_pixels(&mosaic, &p, &budget).unwrap();
                let out = develop_raw_wgpu(&gpu, &mosaic, &p, &budget).unwrap();
                assert_eq!((out.width, out.height), (w, h));
                assert_eq!(out.telemetry.transfer.readback_count, 1);
                assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
                assert_eq!(
                    out.telemetry.transfer.d2h_bytes,
                    u64::from(w) * u64::from(h) * 16
                );
                assert_close_stats(
                    &out.pixels,
                    &cpu,
                    5e-4,
                    5e-5,
                    &format!("develop_raw_wgpu {pat:?} {algo:?} {name}"),
                );
            }

            // Resident `execute_graph` with appended Resample performs 0 readbacks.
            let mut hp = base_p.clone();
            hp.smart_raw = SmartRawPreset::HighlightSafe.options_for_cfa(pat);
            let mut g = build_smartraw_gpu_graph(pat, xp.as_ref(), &hp).unwrap();
            g.resample(18, 12, ResampleFilter::Bilinear, BorderMode::Clamp);
            let norm = normalize_mosaic_f32(&mosaic, &hp, &budget).unwrap();
            let (in_h, _) = gpu.upload_bayer_f32(w, h, &norm, &budget).unwrap();
            let (out_h, exec_tel) = gpu.execute_graph(&in_h, &g, &budget).unwrap();
            assert_eq!(out_h.dims(), (18, 12));
            assert_eq!(exec_tel.transfer.readback_count, 0);
            assert_eq!(exec_tel.transfer.d2h_bytes, 0);
            in_h.destroy();
            out_h.destroy();
        }

        // XTransDirectional, XTransMarkesteijn, and DCP now build natively on GPU;
        // non-identity lens_profile stays loud UnsupportedFeature (never silent CPU fallback).
        let p_xtm = DevelopParams {
            algorithm: DemosaicAlgorithm::XTransMarkesteijn,
            ..DevelopParams::default()
        };
        assert!(build_smartraw_gpu_graph(CfaPattern::XTrans6x6, None, &p_xtm).is_ok());
        let p_xtd = DevelopParams {
            algorithm: DemosaicAlgorithm::XTransDirectional,
            ..DevelopParams::default()
        };
        assert!(build_smartraw_gpu_graph(CfaPattern::XTrans6x6, None, &p_xtd).is_ok());
        let mut p_dcp = DevelopParams::default();
        p_dcp.smart_raw.dcp_profile = Some(Box::new(DngCameraProfile::default()));
        assert!(build_smartraw_gpu_graph(CfaPattern::Rggb, None, &p_dcp).is_ok());
        let mut p_lcp = DevelopParams::default();
        let lcp = LensCorrectionProfile {
            radial_distortion: [0.05, 0.0, 0.0],
            ..LensCorrectionProfile::default()
        };
        p_lcp.smart_raw.lens_profile = Some(Box::new(lcp));
        assert!(matches!(
            build_smartraw_gpu_graph(CfaPattern::Rggb, None, &p_lcp),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        let mosaic =
            RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::new(14).unwrap(), samples)
                .unwrap();
        let tight = ResourceBudget {
            max_live_bytes: 1024,
            max_total_bytes: 1024,
            ..budget
        };
        assert!(matches!(
            develop_raw_wgpu(&gpu, &mosaic, &DevelopParams::from_mosaic(&mosaic), &tight),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }
}
