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
        assert!(out.telemetry.transfer.compute_dispatches >= 9);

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
}
