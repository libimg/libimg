#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use libimg::{
    GpuCapabilities, GpuComputeTier, MemoryArchitecture, MetalGpuFamily, SimulationTarget,
    TargetCapabilities, TuningProfile,
};

#[test]
fn hal_metal_family_and_dispatch_profile_parity() {
    assert_eq!(MetalGpuFamily::from_generation(0), None);
    assert_eq!(
        MetalGpuFamily::from_generation(1),
        Some(MetalGpuFamily::Apple7)
    );
    assert_eq!(
        MetalGpuFamily::from_generation(2),
        Some(MetalGpuFamily::Apple8)
    );
    assert_eq!(
        MetalGpuFamily::from_generation(3),
        Some(MetalGpuFamily::Apple9)
    );
    assert_eq!(
        MetalGpuFamily::from_generation(4),
        Some(MetalGpuFamily::Apple9)
    );
    assert_eq!(
        MetalGpuFamily::from_generation(5),
        Some(MetalGpuFamily::Apple10)
    );
    assert_eq!(
        MetalGpuFamily::from_generation(6),
        Some(MetalGpuFamily::Apple10)
    );
    assert_eq!(
        MetalGpuFamily::from_generation(9),
        Some(MetalGpuFamily::Apple10)
    );

    let expected = [
        (
            MetalGpuFamily::Apple7,
            "apple7",
            false,
            (2, 3),
            [16, 16],
            16_384,
        ),
        (
            MetalGpuFamily::Apple8,
            "apple8",
            false,
            (3, 0),
            [16, 16],
            16_384,
        ),
        (
            MetalGpuFamily::Apple9,
            "apple9",
            true,
            (3, 1),
            [32, 16],
            32_768,
        ),
        (
            MetalGpuFamily::Apple10,
            "apple10",
            true,
            (3, 2),
            [32, 16],
            32_768,
        ),
    ];
    for (fam, id, dyn_cache, msl, pw, rec_mem) in expected {
        assert_eq!(fam.id(), id);
        assert_eq!(fam.supports_dynamic_caching(), dyn_cache);
        assert_eq!(fam.simdgroup_width(), 32);
        assert_eq!(fam.max_threadgroup_memory_bytes(), 32_768);
        assert_eq!(fam.recommended_threadgroup_memory_bytes(), rec_mem);
        assert_eq!(fam.msl_version(), msl);
        assert_eq!(fam.preferred_pointwise_workgroup_2d(), pw);
        assert_eq!(fam.preferred_horiz_workgroup_2d(), [32, 8]);
        assert_eq!(fam.preferred_geometry_workgroup_2d(), [16, 16]);
    }

    for target in SimulationTarget::ALL {
        let caps = target.capabilities();
        let profile = TuningProfile::for_capabilities(&caps);
        let fam = target.metal_family();
        let dp = caps.gpu_dispatch_profile(Some(16_384));
        assert_eq!(
            dp,
            profile.gpu_dispatch_profile(caps.gpu.as_ref(), Some(16_384))
        );
        assert_eq!(dp.unified_dynamic, fam.supports_dynamic_caching());
        assert_eq!(
            dp.tier,
            if fam.supports_dynamic_caching() {
                GpuComputeTier::UnifiedDynamic
            } else {
                GpuComputeTier::UnifiedStatic
            }
        );
        assert_eq!(
            dp.pointwise_workgroup_2d,
            fam.preferred_pointwise_workgroup_2d()
        );
        assert_eq!(dp.horiz_workgroup_2d, fam.preferred_horiz_workgroup_2d());
        assert_eq!(
            dp.geometry_workgroup_2d,
            fam.preferred_geometry_workgroup_2d()
        );
        assert_eq!(
            dp.workgroup_storage_budget_bytes,
            fam.recommended_threadgroup_memory_bytes()
        );
        assert_eq!(dp.staging_alignment_bytes, 16_384);
        assert!(dp.zero_copy_preferred);
        assert_eq!(dp.tile_sizing.max_padded_edge, Some(16_384));

        // Halo-aware sizing matches zero-halo tile_sizing_2d and shrinks under large halos.
        let plan = profile.gpu_buffer_plan(caps.gpu.as_ref());
        let max_buf = caps.gpu.and_then(|g| g.max_buffer_bytes);
        assert_eq!(
            plan.tile_sizing_for_halo(0, 64, Some(16_384), max_buf),
            plan.tile_sizing_2d(Some(16_384), max_buf)
        );
        let s_halo = plan.tile_sizing_for_halo(64, 128, Some(512), max_buf);
        assert!(s_halo.preferred_inner_edge + 128 <= 512);
        assert_eq!(s_halo.preferred_inner_edge % 32, 0);
        // Oversized halo clamps inner edge cleanly to 1 without underflow/panic.
        let s_huge = plan.tile_sizing_for_halo(400, 128, Some(512), max_buf);
        assert_eq!(s_huge.preferred_inner_edge, 1);
        // Tiny single-buffer cap shrinks padded edge safely.
        let s_tiny = plan.tile_sizing_for_halo(4, 64, Some(16_384), Some(16 * 64 * 64));
        assert!(s_tiny.preferred_inner_edge + 8 <= 64);
    }

    // Builder helpers enrich a baseline GPU capability struct without mutating unrelated fields.
    let base = GpuCapabilities {
        memory_architecture: MemoryArchitecture::Unified,
        is_apple_gpu: false,
        supports_dynamic_caching: false,
        supports_mappable_primary_buffers: true,
        supports_timestamp_query: false,
        max_workgroup_size: [1024, 1024, 64],
        max_workgroup_invocations: 1024,
        max_workgroup_storage_bytes: 32_768,
        core_count: None,
        unified_memory_bytes: None,
        max_buffer_bytes: Some(256 * 1024 * 1024),
        max_storage_buffer_binding_size: None,
    };
    let enriched = base
        .with_metal_family(MetalGpuFamily::Apple9)
        .with_unified_memory(32 * 1024 * 1024 * 1024);
    assert!(enriched.is_apple_gpu);
    assert!(enriched.supports_dynamic_caching);
    assert_eq!(enriched.unified_memory_bytes, Some(32 * 1024 * 1024 * 1024));
    assert_eq!(enriched.max_buffer_bytes, Some(256 * 1024 * 1024));

    // Software fallback when TargetCapabilities has no GPU.
    let host = TargetCapabilities::detect();
    let host_dp = host.gpu_dispatch_profile(Some(4096));
    assert_eq!(host_dp.tier, GpuComputeTier::Software);
    assert_eq!(host_dp.geometry_workgroup_2d, [8, 8]);
}

#[cfg(feature = "wgpu")]
mod wgpu_style_geom_tests {
    use std::sync::Arc;

    use libimg::ops::{
        BorderMode, ClutInterpolation, CreativeLutRef, CubeLut, EditDelta, LutApplyOptions,
        LutColorSpace, ResampleFilter, apply_style_stages_rgba_f32, extract_look_profile,
        measure_headroom_rgba_f32,
    };
    use libimg::raw::{
        DemosaicAlgorithm, DevelopParams, HighlightRecoveryMode, HighlightRecoveryParams,
        RawMosaicBuffer, develop_raw_with_style, normalize_mosaic_f32,
    };
    use libimg::wgpu::{
        GpuAdapterInfo, GpuCubeLutParams, GpuDisplayColorSpace, GpuDisplayExportOptions,
        GpuDisplayFormat, GpuGraph, GpuGraphOp, GpuImageFormat, GpuMemoryArchitecture,
        GpuStyleProfileParams, GpuTileConfig, GpuTuning, MAX_GPU_DISPLAY_F16_VALUE,
        MAX_WORKGROUP_STORAGE_BYTES, WgpuBackend, validate_all_shaders,
    };
    use libimg::{
        AdaptiveApplyMode, BitDepth, CfaPattern, ClarityStage, ColorGradeStage, CropRect, CropSpec,
        GeometryTransform, GrainStage, HalationStage, HighlightCompression, Homography, ImgError,
        Keystone, LookStageApply, MetalGpuFamily, RadialDistortion, RawEditStage, RawStyleApply,
        ResourceBudget, STYLE_PROFILE_VERSION, SharpenStage, SimulationTarget, SpatialStages,
        StyleApplyOptions, StyleProfile, ToneCurve1D, TuningProfile, VignetteStage,
        apply_geometry_rgba_f32, build_smartraw_style_gpu_graph,
        configure_wgpu_backend_from_capabilities, configure_wgpu_backend_from_profile,
        develop_raw_with_style_wgpu, gpu_capabilities_from_adapter_with_metal,
        gpu_style_params_from_profile, gpu_style_params_from_profile_for_rgba_f32,
        gpu_tile_config_for_halo_from_profile, gpu_tile_config_from_capabilities,
        gpu_tuning_from_capabilities, gpu_tuning_from_profile,
    };

    fn test_budget() -> ResourceBudget {
        ResourceBudget {
            max_width: 8192,
            max_height: 8192,
            max_pixels: 64 * 1024 * 1024,
            max_live_bytes: 512 * 1024 * 1024,
            max_total_bytes: 2 * 1024 * 1024 * 1024,
            ..ResourceBudget::default()
        }
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn make_hdr_rgba(w: u32, h: u32, seed: u64, with_hdr_peaks: bool) -> Vec<[f32; 4]> {
        let mut st = seed.max(1);
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let v = (y as f32 + 0.5) / h as f32;
                let n0 = ((xorshift64(&mut st) >> 40) as f32) / ((1u32 << 24) as f32);
                let n1 = ((xorshift64(&mut st) >> 40) as f32) / ((1u32 << 24) as f32);
                let n2 = ((xorshift64(&mut st) >> 40) as f32) / ((1u32 << 24) as f32);
                let mut r = 0.02 + 0.55 * u + 0.25 * n0;
                let mut g = 0.01 + 0.50 * v + 0.25 * n1;
                let mut b = 0.03 + 0.45 * (1.0 - 0.5 * (u + v)) + 0.25 * n2;
                if with_hdr_peaks && (x + y * 3) % 19 == 0 {
                    r = 1.4 + 4.5 * n0;
                    g = 1.1 + 3.8 * n1;
                    b = 0.8 + 2.6 * n2;
                }
                let a = 0.2 + 0.8 * ((x * 7 + y * 13) % 11) as f32 / 10.0;
                out.push([r, g, b, a]);
            }
        }
        out
    }

    fn make_smooth_rgba(w: u32, h: u32) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w.max(1) as f32;
                let v = y as f32 / h.max(1) as f32;
                let r = 0.45 + 0.35 * (u * 5.1 + v * 2.3).sin() + 0.15 * u;
                let g = 0.40 + 0.30 * (u * 3.7 - v * 4.3).cos() + 0.18 * v;
                let b = 0.35 + 0.28 * ((u + v) * 4.7).sin() + 0.12 * (1.0 - u);
                let a = 0.55 + 0.40 * (u * 2.1 + v * 1.7).cos();
                out.push([r, g, b, a]);
            }
        }
        out
    }

    fn make_lut_3d(n: usize, custom_domain: bool, budget: &ResourceBudget) -> Arc<CubeLut> {
        let mut s = format!("LUT_3D_SIZE {n}\n");
        if custom_domain {
            s.push_str("DOMAIN_MIN 0.05 0.02 0.04\nDOMAIN_MAX 0.95 0.98 0.96\n");
        }
        let denom = (n - 1) as f32;
        for bi in 0..n {
            for gi in 0..n {
                for ri in 0..n {
                    let r = ri as f32 / denom;
                    let g = gi as f32 / denom;
                    let b = bi as f32 / denom;
                    let or = (r * 0.92 + 0.05 * g + 0.02 * (1.0 - b)).clamp(0.0, 1.0);
                    let og = (g * 0.95 + 0.03 * r + 0.01 * b).clamp(0.0, 1.0);
                    let ob = (b * 0.88 + 0.06 * (1.0 - r) + 0.03 * g).clamp(0.0, 1.0);
                    s.push_str(&format!("{or:.6} {og:.6} {ob:.6}\n"));
                }
            }
        }
        Arc::new(CubeLut::parse(s.as_bytes(), budget).unwrap())
    }

    fn make_lut_1d(n: usize, budget: &ResourceBudget) -> Arc<CubeLut> {
        let mut s = format!("LUT_1D_SIZE {n}\n");
        let denom = (n - 1) as f32;
        for i in 0..n {
            let t = i as f32 / denom;
            let r = (t.powf(0.92) * 0.97 + 0.01).clamp(0.0, 1.0);
            let g = (t.powf(1.03) * 0.96 + 0.015).clamp(0.0, 1.0);
            let b = (t.powf(1.08) * 0.94 + 0.02).clamp(0.0, 1.0);
            s.push_str(&format!("{r:.6} {g:.6} {b:.6}\n"));
        }
        Arc::new(CubeLut::parse(s.as_bytes(), budget).unwrap())
    }

    fn make_base_profile(
        edit_delta: EditDelta,
        hc: HighlightCompression,
        tone_curve: ToneCurve1D,
        lut_ref: Option<CreativeLutRef>,
        spatial: SpatialStages,
        budget: &ResourceBudget,
    ) -> StyleProfile {
        let ref_src = make_hdr_rgba(16, 16, 0x1111, true);
        let ref_tgt = make_hdr_rgba(16, 16, 0x2222, false);
        let target_look = extract_look_profile(16, 16, &ref_tgt, budget).unwrap();
        let reference_source_headroom =
            measure_headroom_rgba_f32(16, 16, &ref_src, 0.995, budget).unwrap();
        let target_headroom = measure_headroom_rgba_f32(16, 16, &ref_tgt, 0.995, budget).unwrap();
        let lut_cs = lut_ref.map_or(LutColorSpace::Srgb, |r| r.color_space);
        StyleProfile {
            version: STYLE_PROFILE_VERSION,
            name: Some("m25-w2-test".to_string()),
            sensor_dcp_path: None,
            residual_lut_path: None,
            default_apply_mode: AdaptiveApplyMode::Static,
            highlight_recovery: HighlightRecoveryParams::default(),
            sensor_dcp: None,
            raw_edit: RawEditStage {
                target_highlight_ceiling: 0.96,
                edit_delta,
                highlight_compression: hc,
                target_look,
                reference_source_headroom,
                target_headroom,
            },
            vignette: spatial.vignette,
            halation: spatial.halation,
            color_grade: ColorGradeStage {
                lut_size: 17,
                lut_color_space: lut_cs,
                covered_cell_fraction: 0.5,
                sample_count: 256,
                tone_curve,
                residual_lut: lut_ref,
            },
            clarity: spatial.clarity,
            sharpen: spatial.sharpen,
            grain: spatial.grain,
        }
    }

    fn rich_edit() -> EditDelta {
        EditDelta {
            ev_delta: 0.35,
            wb_temp_delta: 420.0,
            wb_tint_delta: -8.0,
            black_lift: 0.025,
            shadow_lift: 0.06,
            highlight_protect: 0.12,
            contrast_delta: 0.18,
            chroma_scale: 1.12,
        }
    }

    fn rich_curve(cs: LutColorSpace) -> ToneCurve1D {
        ToneCurve1D {
            color_space: cs,
            points: vec![
                [0.0, 0.015],
                [0.12, 0.09],
                [0.35, 0.33],
                [0.62, 0.67],
                [0.85, 0.89],
                [1.0, 0.98],
            ],
        }
    }

    fn max_abs_diff(a: &[[f32; 4]], b: &[[f32; 4]], label: &str) -> f32 {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        let mut best = 0.0f32;
        let mut at = (0usize, 0usize, 0.0f32, 0.0f32);
        for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    pa[c].is_finite() && pb[c].is_finite(),
                    "{label}: non-finite at px={i} ch={c}: gpu={} cpu={}",
                    pa[c],
                    pb[c]
                );
                let d = (pa[c] - pb[c]).abs();
                if d > best {
                    best = d;
                    at = (i, c, pa[c], pb[c]);
                }
            }
        }
        if best > 1e-4 {
            eprintln!(
                "[{label}] max_abs_diff={best:.3e} at px={} ch={} gpu={} cpu={}",
                at.0, at.1, at.2, at.3
            );
        }
        best
    }

    fn make_bayer_mosaic(w: u32, h: u32, seed: u64) -> RawMosaicBuffer {
        let mut st = seed.max(1);
        let mut samples = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w as f32;
                let v = y as f32 / h as f32;
                let base = match (y & 1, x & 1) {
                    (0, 0) => 0.18 + 0.42 * (u * 4.0).sin().abs(),
                    (0, 1) | (1, 0) => 0.22 + 0.48 * ((u + v) * 3.0).cos().abs(),
                    _ => 0.15 + 0.38 * (v * 4.5).sin().abs(),
                };
                let jitter = ((xorshift64(&mut st) >> 48) as f32 / 65536.0) * 0.03;
                let peak = if x > w / 3 && x < w / 3 + 4 && y > h / 3 && y < h / 3 + 4 {
                    0.96
                } else {
                    (base + jitter).clamp(0.0, 0.92)
                };
                samples.push((peak * 65535.0).round() as u16);
            }
        }
        RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::new(16).unwrap(), samples).unwrap()
    }

    fn linear_to_srgb_u8_ref(x: f32) -> u8 {
        let c = if x.is_finite() {
            x.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let s = if c <= 0.003_130_8 {
            c * 12.92
        } else {
            (1.055 * c.powf(1.0 / 2.4) - 0.055).min(1.0)
        };
        (s * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
    }

    use libimg::store::{f16_bits_to_f32, f32_to_f16_bits as f32_to_f16_bits_ref};

    fn srgb_to_p3_ref(rgb: [f32; 3]) -> [f32; 3] {
        [
            0.822_461_97 * rgb[0] + 0.177_538_03 * rgb[1],
            0.033_194_2 * rgb[0] + 0.966_805_8 * rgb[1],
            0.017_082_63 * rgb[0] + 0.072_397_44 * rgb[1] + 0.910_519_95 * rgb[2],
        ]
    }

    #[test]
    fn wgpu_style_pointwise_and_adaptive_cpu_parity() {
        let validated = validate_all_shaders().unwrap();
        assert_eq!(validated.len(), 41);
        for s in &validated {
            assert!(s.workgroup_storage_bytes <= MAX_WORKGROUP_STORAGE_BYTES);
        }

        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = test_budget();
        let lut3d_std = make_lut_3d(17, false, &budget);
        let lut3d_dom = make_lut_3d(17, true, &budget);
        let lut1d = make_lut_1d(33, &budget);

        // Identity profile: 1 dispatch, exact parity.
        let id_prof = make_base_profile(
            EditDelta::identity(),
            HighlightCompression {
                knee: 0.7,
                ceiling: 1.0,
                rolloff: 0.0,
                chroma_preserve: 0.5,
            },
            ToneCurve1D::identity(LutColorSpace::Srgb),
            None,
            SpatialStages::default(),
            &budget,
        );
        let opts = StyleApplyOptions::default();
        let id_params = gpu_style_params_from_profile(&id_prof, None, &opts).unwrap();
        assert!(!id_params.has_spatial_blur());
        assert!(id_params.is_origin_invariant());
        assert_eq!(id_params.halo_radius(), 0);
        assert_eq!(id_params.kernel_steps(), 1);
        let src_id = make_hdr_rgba(37, 29, 0x3333, true);
        let mut cpu_id = src_id.clone();
        id_prof
            .apply_rgba_f32(37, 29, &mut cpu_id, None, &opts, &budget)
            .unwrap();
        let gpu_id = gpu
            .apply_style_profile_rgba_f32(37, 29, &src_id, id_params, &budget)
            .unwrap();
        assert_eq!(gpu_id.telemetry.transfer.compute_dispatches, 1);
        assert_eq!(gpu_id.telemetry.transfer.readback_count, 1);
        assert_eq!(gpu_id.telemetry.transfer.vram_live_bytes, 0);
        assert!(max_abs_diff(&gpu_id.pixels, &cpu_id, "style_identity") <= 1e-5);

        // Sweep LUT encoding, interpolation, custom domain, strength, chroma_preserve, curve space.
        let configs = [
            (
                LutColorSpace::Srgb,
                LutColorSpace::Srgb,
                ClutInterpolation::Tetrahedral,
                1.0,
                0.0,
                2.2,
                false,
            ),
            (
                LutColorSpace::LinearSrgb,
                LutColorSpace::Srgb,
                ClutInterpolation::Trilinear,
                0.65,
                0.5,
                1.5,
                true,
            ),
            (
                LutColorSpace::Srgb,
                LutColorSpace::LinearSrgb,
                ClutInterpolation::Tetrahedral,
                0.8,
                1.0,
                3.0,
                false,
            ),
            (
                LutColorSpace::LinearSrgb,
                LutColorSpace::LinearSrgb,
                ClutInterpolation::Trilinear,
                0.0,
                0.75,
                0.0,
                false,
            ),
        ];
        let vignette = Some(VignetteStage {
            k2: -0.38,
            k4: 0.14,
            center: [0.42, 0.58],
        });
        let grain = Some(GrainStage {
            strength: 0.035,
            size: 2.3,
            shadow_weight: 1.2,
            midtone_weight: 1.0,
            highlight_weight: 0.4,
            chroma_ratio: 0.45,
            seed: 42_424,
        });

        for (ci, &(curve_cs, lut_cs, interp, strength, cp, rolloff, custom_dom)) in
            configs.iter().enumerate()
        {
            let lut = if custom_dom { &lut3d_dom } else { &lut3d_std };
            let lut_ref = CreativeLutRef {
                digest: None,
                color_space: lut_cs,
                interpolation: interp,
                strength,
            };
            let prof = make_base_profile(
                rich_edit(),
                HighlightCompression {
                    knee: 0.55,
                    ceiling: 0.96,
                    rolloff,
                    chroma_preserve: cp,
                },
                rich_curve(curve_cs),
                Some(lut_ref),
                SpatialStages {
                    vignette,
                    grain,
                    ..SpatialStages::default()
                },
                &budget,
            );
            let params = gpu_style_params_from_profile(&prof, Some(lut), &opts).unwrap();
            assert!(!params.has_spatial_blur());
            assert!(!params.is_origin_invariant());
            assert_eq!(params.kernel_steps(), 1);

            for &(w, h) in &[(1u32, 1u32), (1, 17), (19, 1), (37, 29), (73, 53)] {
                let mut src = make_hdr_rgba(w, h, 0x5000 + ci as u64 * 97 + u64::from(w), true);
                if src.len() >= 4 {
                    src[0] = [-0.25, 0.0, 12.0, 0.7];
                    src[1] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.4];
                    src[2] = [1e-12, 1e-6, 0.003_130_8, 1.0];
                }
                let mut cpu = src.clone();
                prof.apply_rgba_f32(w, h, &mut cpu, Some(lut), &opts, &budget)
                    .unwrap();
                let out = gpu
                    .apply_style_profile_rgba_f32(w, h, &src, params.clone(), &budget)
                    .unwrap();
                assert_eq!(out.telemetry.transfer.compute_dispatches, 1);
                assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
                let d = max_abs_diff(&out.pixels, &cpu, &format!("pw_cfg{ci}_{w}x{h}"));
                assert!(d <= 1e-4, "pw_cfg{ci}_{w}x{h}: max_abs_diff={d:.3e}");
            }
        }

        // 1D CubeLut + grain size=1.0 mono + seed override determinism.
        let prof_1d = make_base_profile(
            rich_edit(),
            HighlightCompression {
                knee: 0.6,
                ceiling: 0.98,
                rolloff: 1.8,
                chroma_preserve: 0.5,
            },
            rich_curve(LutColorSpace::Srgb),
            Some(CreativeLutRef {
                digest: None,
                color_space: LutColorSpace::Srgb,
                interpolation: ClutInterpolation::Tetrahedral,
                strength: 0.9,
            }),
            SpatialStages {
                grain: Some(GrainStage {
                    strength: 0.04,
                    size: 1.0,
                    shadow_weight: 0.8,
                    midtone_weight: 1.3,
                    highlight_weight: 0.5,
                    chroma_ratio: 0.0,
                    seed: 7,
                }),
                ..SpatialStages::default()
            },
            &budget,
        );
        let src = make_hdr_rgba(37, 29, 0x7777, true);
        let opts_a = StyleApplyOptions {
            grain_seed: Some(1234),
            ..StyleApplyOptions::default()
        };
        let opts_b = StyleApplyOptions {
            grain_seed: Some(9876),
            ..StyleApplyOptions::default()
        };
        let pa = gpu_style_params_from_profile(&prof_1d, Some(&lut1d), &opts_a).unwrap();
        let pb = gpu_style_params_from_profile(&prof_1d, Some(&lut1d), &opts_b).unwrap();
        let oa1 = gpu
            .apply_style_profile_rgba_f32(37, 29, &src, pa.clone(), &budget)
            .unwrap();
        let oa2 = gpu
            .apply_style_profile_rgba_f32(37, 29, &src, pa, &budget)
            .unwrap();
        let ob = gpu
            .apply_style_profile_rgba_f32(37, 29, &src, pb, &budget)
            .unwrap();
        assert_eq!(oa1.pixels, oa2.pixels, "grain must be bit-deterministic");
        assert_ne!(oa1.pixels, ob.pixels, "distinct grain seeds must differ");
        let mut cpu_1d = src.clone();
        prof_1d
            .apply_rgba_f32(37, 29, &mut cpu_1d, Some(&lut1d), &opts_a, &budget)
            .unwrap();
        assert!(max_abs_diff(&oa1.pixels, &cpu_1d, "pw_1d_lut_grain1") <= 1e-4);

        // Adaptive modes: static bridge fails closed; resolved bridge matches CPU.
        for mode in [
            AdaptiveApplyMode::HighlightsOnly,
            AdaptiveApplyMode::SceneAdaptive,
        ] {
            let aopts = StyleApplyOptions {
                mode: Some(mode),
                ..StyleApplyOptions::default()
            };
            let err = gpu_style_params_from_profile(&prof_1d, Some(&lut1d), &aopts).unwrap_err();
            assert!(
                matches!(err, ImgError::UnsupportedFeature { .. }),
                "expected UnsupportedFeature for {mode:?}, got {err:?}"
            );
            let (ap, resolved) = gpu_style_params_from_profile_for_rgba_f32(
                &prof_1d,
                (37, 29),
                &src,
                Some(&lut1d),
                &aopts,
                &budget,
            )
            .unwrap();
            let mut cpu_a = src.clone();
            let rep = prof_1d
                .apply_rgba_f32(37, 29, &mut cpu_a, Some(&lut1d), &aopts, &budget)
                .unwrap();
            assert_eq!(resolved.edit_delta, rep.look.applied_edit_delta);
            let out_a = gpu
                .apply_style_profile_rgba_f32(37, 29, &src, ap, &budget)
                .unwrap();
            let d = max_abs_diff(&out_a.pixels, &cpu_a, &format!("adaptive_{mode:?}"));
            assert!(d <= 1e-4, "adaptive_{mode:?}: {d:.3e}");
        }
    }

    #[test]
    fn wgpu_style_spatial_stages_and_tiled_zero_seam() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = test_budget();
        let lut = make_lut_3d(17, false, &budget);
        let lut_ref = Some(CreativeLutRef {
            digest: None,
            color_space: LutColorSpace::Srgb,
            interpolation: ClutInterpolation::Tetrahedral,
            strength: 0.75,
        });
        let hc = HighlightCompression {
            knee: 0.58,
            ceiling: 0.96,
            rolloff: 1.9,
            chroma_preserve: 0.6,
        };
        let opts = StyleApplyOptions::default();

        let spatial_cases: [(&str, SpatialStages); 6] = [
            (
                "bloom_only",
                SpatialStages {
                    halation: Some(HalationStage {
                        threshold: 0.45,
                        bloom_strength: 0.25,
                        bloom_radius: 3.2,
                        halation_strength: 0.0,
                        halation_radius: 0.0,
                        tint: [1.0, 0.25, 0.05],
                    }),
                    ..SpatialStages::default()
                },
            ),
            (
                "halation_only",
                SpatialStages {
                    halation: Some(HalationStage {
                        threshold: 0.5,
                        bloom_strength: 0.0,
                        bloom_radius: 0.0,
                        halation_strength: 0.35,
                        halation_radius: 4.5,
                        tint: [1.0, 0.22, 0.04],
                    }),
                    ..SpatialStages::default()
                },
            ),
            (
                "clarity_pos",
                SpatialStages {
                    clarity: Some(ClarityStage {
                        amount: 0.45,
                        radius: 4.0,
                        edge_eps: 0.015,
                    }),
                    ..SpatialStages::default()
                },
            ),
            (
                "clarity_neg",
                SpatialStages {
                    clarity: Some(ClarityStage {
                        amount: -0.35,
                        radius: 2.5,
                        edge_eps: 0.008,
                    }),
                    ..SpatialStages::default()
                },
            ),
            (
                "sharpen_thresh",
                SpatialStages {
                    sharpen: Some(SharpenStage {
                        amount: 0.85,
                        radius: 1.6,
                        threshold: 0.02,
                    }),
                    ..SpatialStages::default()
                },
            ),
            (
                "full_6stage",
                SpatialStages {
                    vignette: Some(VignetteStage {
                        k2: -0.32,
                        k4: 0.10,
                        center: [0.46, 0.54],
                    }),
                    halation: Some(HalationStage {
                        threshold: 0.48,
                        bloom_strength: 0.22,
                        bloom_radius: 2.8,
                        halation_strength: 0.28,
                        halation_radius: 3.6,
                        tint: [1.0, 0.28, 0.06],
                    }),
                    clarity: Some(ClarityStage {
                        amount: 0.35,
                        radius: 3.0,
                        edge_eps: 0.012,
                    }),
                    sharpen: Some(SharpenStage {
                        amount: 0.65,
                        radius: 1.2,
                        threshold: 0.01,
                    }),
                    grain: Some(GrainStage {
                        strength: 0.03,
                        size: 1.9,
                        shadow_weight: 1.1,
                        midtone_weight: 1.0,
                        highlight_weight: 0.35,
                        chroma_ratio: 0.3,
                        seed: 2026,
                    }),
                },
            ),
        ];

        for (name, spatial) in &spatial_cases {
            let prof = make_base_profile(
                rich_edit(),
                hc,
                rich_curve(LutColorSpace::Srgb),
                lut_ref,
                *spatial,
                &budget,
            );
            let params = gpu_style_params_from_profile(&prof, Some(&lut), &opts).unwrap();
            assert!(params.has_spatial_blur(), "{name}");
            assert!(params.halo_radius() > 0, "{name}");
            assert_eq!(params.is_origin_invariant(), *name != "full_6stage");

            for &(w, h) in &[(1u32, 1u32), (17, 13), (73, 53)] {
                let src = make_hdr_rgba(w, h, 0x8100 + u64::from(w), true);
                let mut cpu = src.clone();
                prof.apply_rgba_f32(w, h, &mut cpu, Some(&lut), &opts, &budget)
                    .unwrap();
                let out = gpu
                    .apply_style_profile_rgba_f32(w, h, &src, params.clone(), &budget)
                    .unwrap();
                assert_eq!(out.telemetry.transfer.readback_count, 1);
                assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
                let d = max_abs_diff(&out.pixels, &cpu, &format!("spatial_{name}_{w}x{h}"));
                assert!(d <= 1e-4, "spatial_{name}_{w}x{h}: max_abs_diff={d:.3e}");
            }
        }

        // Exact 0.000e0 tile seam across GpuTilePlan (final compact-ROI AND non-final).
        let full_prof = make_base_profile(
            rich_edit(),
            hc,
            rich_curve(LutColorSpace::Srgb),
            lut_ref,
            spatial_cases[5].1,
            &budget,
        );
        let full_params = gpu_style_params_from_profile(&full_prof, Some(&lut), &opts).unwrap();
        let (w, h) = (97u32, 67u32);
        let src = make_hdr_rgba(w, h, 0x9991, true);

        let mut g_final = GpuGraph::new();
        g_final.style_profile(full_params.clone());
        let ref_final = gpu
            .run_graph_rgba_f32(w, h, &src, &g_final, &budget)
            .unwrap();

        let mut g_mid = GpuGraph::new();
        g_mid.style_profile(full_params);
        g_mid.color_matrix_3x3([[1.07, 0.0, 0.0], [0.0, 1.05, 0.0], [0.0, 0.0, 1.03]]);
        let ref_mid = gpu.run_graph_rgba_f32(w, h, &src, &g_mid, &budget).unwrap();

        for tile_edge in [19u32, 31u32] {
            let cfg = GpuTileConfig {
                max_tile_edge: Some(tile_edge),
                max_padded_edge: None,
                max_tile_vram_bytes: None,
            };
            let t_final = gpu
                .run_graph_rgba_f32_tiled((w, h), &src, &g_final, cfg, &budget)
                .unwrap();
            assert!(t_final.plan.tile_count >= 6);
            assert_eq!(t_final.telemetry.transfer.vram_live_bytes, 0);
            let seam = max_abs_diff(
                &t_final.pixels,
                &ref_final.pixels,
                &format!("seam_final_t{tile_edge}"),
            );
            assert_eq!(seam, 0.0, "expected 0.000e0 tile seam, got {seam:.3e}");

            let t_mid = gpu
                .run_graph_rgba_f32_tiled((w, h), &src, &g_mid, cfg, &budget)
                .unwrap();
            assert!(t_mid.plan.tile_count >= 6);
            let seam_mid = max_abs_diff(
                &t_mid.pixels,
                &ref_mid.pixels,
                &format!("seam_mid_t{tile_edge}"),
            );
            assert_eq!(
                seam_mid, 0.0,
                "expected 0.000e0 mid seam, got {seam_mid:.3e}"
            );
        }

        // Also check pointwise-only (vignette + grain) tiled compact-ROI 0.000e0 seam.
        let pw_prof = make_base_profile(
            rich_edit(),
            hc,
            rich_curve(LutColorSpace::Srgb),
            lut_ref,
            SpatialStages {
                vignette: spatial_cases[5].1.vignette,
                grain: spatial_cases[5].1.grain,
                ..SpatialStages::default()
            },
            &budget,
        );
        let mut g_pw = GpuGraph::new();
        g_pw.style_profile(gpu_style_params_from_profile(&pw_prof, Some(&lut), &opts).unwrap());
        let ref_pw = gpu.run_graph_rgba_f32(w, h, &src, &g_pw, &budget).unwrap();
        let t_pw = gpu
            .run_graph_rgba_f32_tiled(
                (w, h),
                &src,
                &g_pw,
                GpuTileConfig {
                    max_tile_edge: Some(23),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert!(t_pw.plan.tile_count >= 12);
        assert_eq!(max_abs_diff(&t_pw.pixels, &ref_pw.pixels, "seam_pw"), 0.0);

        // Origin-invariant spatial graph also tiles with 0.000e0 seam (reuses prepared uniforms).
        let inv_prof = make_base_profile(
            rich_edit(),
            hc,
            rich_curve(LutColorSpace::Srgb),
            None,
            spatial_cases[0].1,
            &budget,
        );
        let mut g_inv = GpuGraph::new();
        g_inv.style_profile(gpu_style_params_from_profile(&inv_prof, None, &opts).unwrap());
        let ref_inv = gpu.run_graph_rgba_f32(w, h, &src, &g_inv, &budget).unwrap();
        let t_inv = gpu
            .run_graph_rgba_f32_tiled(
                (w, h),
                &src,
                &g_inv,
                GpuTileConfig {
                    max_tile_edge: Some(29),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert_eq!(
            max_abs_diff(&t_inv.pixels, &ref_inv.pixels, "seam_inv"),
            0.0
        );

        // Tiled planner fails closed on Geometry.
        let mut g_geom = GpuGraph::new();
        g_geom.geometry(GeometryTransform::default());
        assert!(matches!(
            gpu.plan_tiled_graph_rgba(w, h, &g_geom, GpuTileConfig::default(), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn wgpu_geometry_single_pass_cpu_parity_and_edge_cases() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = test_budget();
        let filters = [
            ResampleFilter::Bilinear,
            ResampleFilter::Bicubic,
            ResampleFilter::Lanczos3,
        ];
        let borders = [BorderMode::Zero, BorderMode::Clamp, BorderMode::Reflect];

        let (w, h) = (83u32, 61u32);
        let src = make_smooth_rgba(w, h);

        for &filter in &filters {
            for &border in &borders {
                let tf = GeometryTransform {
                    distortion: RadialDistortion {
                        k1: -0.14,
                        k2: 0.04,
                        center: [0.48, 0.52],
                    },
                    keystone: Keystone {
                        vertical_deg: 7.5,
                        horizontal_deg: -4.2,
                        focal: 1.15,
                    },
                    homography: Some(Homography {
                        matrix: [
                            [1.02, 0.015, -1.2],
                            [-0.01, 0.99, 0.8],
                            [0.0002, -0.00015, 1.0],
                        ],
                    }),
                    rotate_deg: 11.3,
                    scale: 0.92,
                    output_size: Some((79, 57)),
                    auto_crop: false,
                    crop: None,
                    filter,
                    border,
                };
                let cpu = apply_geometry_rgba_f32(w, h, &src, &tf, &budget).unwrap();
                let out = gpu
                    .apply_geometry_rgba_f32(w, h, &src, &tf, &budget)
                    .unwrap();
                assert_eq!((out.width, out.height), (cpu.width, cpu.height));
                assert_eq!(out.telemetry.transfer.compute_dispatches, 1);
                assert_eq!(out.telemetry.transfer.readback_count, 1);
                assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
                let d = max_abs_diff(
                    &out.pixels,
                    &cpu.pixels,
                    &format!("geom_{filter:?}_{border:?}"),
                );
                assert!(d <= 1e-4, "geom_{filter:?}_{border:?}: {d:.3e}");
            }
        }

        // Identity, pure crop, pincushion, auto_crop + normalized crop, upscale, fold-over, 1x1/1x9.
        let extra: [(&str, (u32, u32), GeometryTransform); 7] = [
            ("identity_1x1", (1, 1), GeometryTransform::default()),
            (
                "rot_1x9",
                (1, 9),
                GeometryTransform {
                    rotate_deg: 90.0,
                    output_size: Some((9, 1)),
                    filter: ResampleFilter::Lanczos3,
                    border: BorderMode::Clamp,
                    ..GeometryTransform::default()
                },
            ),
            (
                "pure_crop",
                (37, 29),
                GeometryTransform {
                    crop: Some(CropSpec::Pixels(CropRect {
                        x: 5,
                        y: 3,
                        width: 19,
                        height: 17,
                    })),
                    ..GeometryTransform::default()
                },
            ),
            (
                "pincushion_upscale",
                (37, 29),
                GeometryTransform {
                    distortion: RadialDistortion {
                        k1: 0.22,
                        k2: -0.05,
                        center: [0.5, 0.5],
                    },
                    scale: 1.35,
                    output_size: Some((65, 51)),
                    filter: ResampleFilter::Lanczos3,
                    border: BorderMode::Reflect,
                    ..GeometryTransform::default()
                },
            ),
            (
                "autocrop_norm",
                (83, 61),
                GeometryTransform {
                    distortion: RadialDistortion {
                        k1: -0.08,
                        k2: 0.01,
                        center: [0.5, 0.5],
                    },
                    keystone: Keystone {
                        vertical_deg: 5.0,
                        horizontal_deg: 0.0,
                        focal: 1.2,
                    },
                    rotate_deg: -6.5,
                    scale: 1.05,
                    auto_crop: true,
                    crop: Some(CropSpec::Normalized {
                        x: 0.1,
                        y: 0.1,
                        width: 0.8,
                        height: 0.75,
                    }),
                    filter: ResampleFilter::Bicubic,
                    border: BorderMode::Zero,
                    ..GeometryTransform::default()
                },
            ),
            (
                "foldover_barrel",
                (37, 29),
                GeometryTransform {
                    distortion: RadialDistortion {
                        k1: -0.85,
                        k2: -0.2,
                        center: [0.5, 0.5],
                    },
                    filter: ResampleFilter::Bicubic,
                    border: BorderMode::Clamp,
                    ..GeometryTransform::default()
                },
            ),
            (
                "strong_perspective",
                (37, 29),
                GeometryTransform {
                    homography: Some(Homography {
                        matrix: [[1.05, -0.04, 1.5], [0.03, 0.96, -0.7], [0.004, -0.003, 1.0]],
                    }),
                    filter: ResampleFilter::Bilinear,
                    border: BorderMode::Zero,
                    ..GeometryTransform::default()
                },
            ),
        ];
        for (name, (ew, eh), tf) in &extra {
            let esrc = make_smooth_rgba(*ew, *eh);
            let cpu = apply_geometry_rgba_f32(*ew, *eh, &esrc, tf, &budget).unwrap();
            let out = gpu
                .apply_geometry_rgba_f32(*ew, *eh, &esrc, tf, &budget)
                .unwrap();
            assert_eq!((out.width, out.height), (cpu.width, cpu.height), "{name}");
            assert_eq!(out.telemetry.transfer.compute_dispatches, 1, "{name}");
            let d = max_abs_diff(&out.pixels, &cpu.pixels, name);
            assert!(d <= 1e-4, "{name}: {d:.3e}");
            if *name == "foldover_barrel" {
                assert!(
                    out.pixels.contains(&[0.0; 4]),
                    "expected fold-over zeroed pixels"
                );
            }
        }

        // Projective horizon crossing (w <= 0) fails closed on both CPU and GPU.
        let horizon = GeometryTransform {
            homography: Some(Homography {
                matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.08, 0.0, 1.0]],
            }),
            filter: ResampleFilter::Bilinear,
            border: BorderMode::Zero,
            ..GeometryTransform::default()
        };
        let hsrc = make_smooth_rgba(37, 29);
        assert!(apply_geometry_rgba_f32(37, 29, &hsrc, &horizon, &budget).is_err());
        assert!(
            gpu.apply_geometry_rgba_f32(37, 29, &hsrc, &horizon, &budget)
                .is_err()
        );

        // Large-coordinate double-single precision regression: shader compilers
        // (SPIR-V/NIR algebraic reassociation & Metal fast-math) must not fold
        // `ds_two_sum`/`ds_two_prod` into plain f32 (~2e-4 px at x ~ 1024).
        let (cw, ch) = (1024u32, 64u32);
        let mut checker = Vec::with_capacity((cw * ch) as usize);
        for y in 0..ch {
            for x in 0..cw {
                checker.push([(x % 2) as f32, (y % 2) as f32, 0.0, 1.0]);
            }
        }
        let ds_tf = GeometryTransform {
            distortion: RadialDistortion {
                k1: -0.08,
                k2: 0.02,
                center: [0.5, 0.5],
            },
            keystone: Keystone {
                vertical_deg: 4.0,
                horizontal_deg: -2.0,
                focal: 1.2,
            },
            rotate_deg: 1.5,
            scale: 1.06,
            filter: ResampleFilter::Bilinear,
            border: BorderMode::Clamp,
            ..GeometryTransform::default()
        };
        let cpu_ck = apply_geometry_rgba_f32(cw, ch, &checker, &ds_tf, &budget).unwrap();
        let gpu_ck = gpu
            .apply_geometry_rgba_f32(cw, ch, &checker, &ds_tf, &budget)
            .unwrap();
        let coord_err = max_abs_diff(&gpu_ck.pixels, &cpu_ck.pixels, "geom_ds_checker_1024");
        assert!(
            coord_err <= 1e-5,
            "double-single coord error {coord_err:.3e} suggests fast-math folding"
        );

        let hdr_src = make_hdr_rgba(512, 128, 0x7777, true);
        let hdr_tf = GeometryTransform {
            filter: ResampleFilter::Bicubic,
            ..ds_tf
        };
        let cpu_hdr = apply_geometry_rgba_f32(512, 128, &hdr_src, &hdr_tf, &budget).unwrap();
        let gpu_hdr = gpu
            .apply_geometry_rgba_f32(512, 128, &hdr_src, &hdr_tf, &budget)
            .unwrap();
        let hdr_err = max_abs_diff(&gpu_hdr.pixels, &cpu_hdr.pixels, "geom_ds_hdr_spikes");
        assert!(hdr_err <= 1e-4, "geom_ds_hdr_spikes: {hdr_err:.3e}");
    }

    #[test]
    fn wgpu_raw_style_geometry_mega_pipeline_workspace_and_metal_tuning() {
        let budget = test_budget();
        let lut = make_lut_3d(17, false, &budget);
        let prof = make_base_profile(
            rich_edit(),
            HighlightCompression {
                knee: 0.6,
                ceiling: 0.96,
                rolloff: 1.8,
                chroma_preserve: 0.5,
            },
            rich_curve(LutColorSpace::Srgb),
            Some(CreativeLutRef {
                digest: None,
                color_space: LutColorSpace::Srgb,
                interpolation: ClutInterpolation::Tetrahedral,
                strength: 0.7,
            }),
            SpatialStages {
                vignette: Some(VignetteStage {
                    k2: -0.25,
                    k4: 0.05,
                    center: [0.5, 0.5],
                }),
                halation: Some(HalationStage {
                    threshold: 0.55,
                    bloom_strength: 0.18,
                    bloom_radius: 2.0,
                    halation_strength: 0.2,
                    halation_radius: 2.5,
                    tint: [1.0, 0.25, 0.05],
                }),
                clarity: Some(ClarityStage {
                    amount: 0.25,
                    radius: 2.0,
                    edge_eps: 0.015,
                }),
                sharpen: Some(SharpenStage {
                    amount: 0.4,
                    radius: 1.0,
                    threshold: 0.005,
                }),
                grain: Some(GrainStage {
                    strength: 0.015,
                    size: 1.5,
                    shadow_weight: 1.0,
                    midtone_weight: 1.0,
                    highlight_weight: 0.4,
                    chroma_ratio: 0.25,
                    seed: 777,
                }),
            },
            &budget,
        );
        let (w, h) = (64u32, 48u32);
        let mosaic = make_bayer_mosaic(w, h, 0xCAFE);
        let dev = DevelopParams {
            algorithm: DemosaicAlgorithm::MalvarHeCutler,
            ..DevelopParams::default()
        };
        let apply = RawStyleApply {
            profile: &prof,
            residual_lut: Some(&lut),
            dcp_override: None,
            options: StyleApplyOptions::default(),
        };
        let geom = GeometryTransform {
            distortion: RadialDistortion {
                k1: -0.06,
                k2: 0.01,
                center: [0.5, 0.5],
            },
            rotate_deg: 4.5,
            scale: 1.08,
            auto_crop: true,
            filter: ResampleFilter::Bicubic,
            border: BorderMode::Zero,
            ..GeometryTransform::default()
        };

        let (cpu_styled, rep) = develop_raw_with_style(&mosaic, &dev, &apply, &budget).unwrap();
        assert_eq!(rep.highlight_recovery_used, HighlightRecoveryMode::None);
        let cpu_final = apply_geometry_rgba_f32(w, h, &cpu_styled, &geom, &budget).unwrap();

        let gpu = WgpuBackend::new().expect("wgpu backend");
        let gpu_out =
            develop_raw_with_style_wgpu(&gpu, &mosaic, &dev, &apply, Some(&geom), &budget).unwrap();
        assert_eq!(
            (gpu_out.width, gpu_out.height),
            (cpu_final.width, cpu_final.height)
        );
        assert_eq!(gpu_out.telemetry.transfer.readback_count, 1);
        assert_eq!(gpu_out.telemetry.transfer.vram_live_bytes, 0);
        let d = max_abs_diff(&gpu_out.pixels, &cpu_final.pixels, "raw_style_geom_e2e");
        assert!(d <= 1e-4, "raw_style_geom_e2e: {d:.3e}");

        // Workspace cold vs warm (BayerF32 -> StyleProfile -> Geometry).
        let graph =
            build_smartraw_style_gpu_graph(CfaPattern::Rggb, None, &dev, &apply, Some(&geom))
                .unwrap();
        let norm = normalize_mosaic_f32(&mosaic, &dev, &budget).unwrap();
        let mut ws = gpu.create_graph_workspace();
        assert_eq!(ws.tile_config(), gpu.recommended_tile_config());
        let cold = gpu
            .run_graph_bayer_f32_in_workspace(&mut ws, (w, h), &norm, &graph, &budget)
            .unwrap();
        let reserved_cold = ws.reserved_bytes();
        assert!(reserved_cold > 0);
        assert_eq!(cold.telemetry.transfer.readback_count, 1);
        assert_eq!(cold.telemetry.transfer.vram_live_bytes, 0);
        assert_eq!(max_abs_diff(&cold.pixels, &gpu_out.pixels, "ws_cold"), 0.0);

        let warm = gpu
            .run_graph_bayer_f32_in_workspace(&mut ws, (w, h), &norm, &graph, &budget)
            .unwrap();
        assert_eq!(ws.reserved_bytes(), reserved_cold);
        assert_eq!(warm.telemetry.transfer.h2d_bytes, (norm.len() * 4) as u64);
        assert!(warm.telemetry.transfer.h2d_bytes < cold.telemetry.transfer.h2d_bytes);
        assert_eq!(warm.pixels, cold.pixels);
        let sw_wgs = ws.cached_workgroups().unwrap();

        // GPU-resident execute_graph_in_workspace (0 readbacks, 0 warm H2D bytes).
        let (in_handle, _) = gpu.upload_bayer_f32(w, h, &norm, &budget).unwrap();
        let (out_handle, tel_h) = gpu
            .execute_graph_in_workspace(&mut ws, &in_handle, &graph, &budget)
            .unwrap();
        assert_eq!(tel_h.transfer.readback_count, 0);
        assert_eq!(tel_h.transfer.h2d_bytes, 0);
        assert_eq!(tel_h.transfer.d2h_bytes, 0);
        let (rb_h, _) = gpu.readback_rgba_f32(&out_handle, &budget).unwrap();
        assert_eq!(rb_h, cold.pixels);

        // Tight-budget fallback on execute_graph_in_workspace (exact estimated_peak_bytes).
        let plan = gpu
            .plan_graph(w, h, GpuImageFormat::BayerF32, &graph, &budget)
            .unwrap();
        let tight = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes,
            max_total_bytes: plan.estimated_peak_bytes,
            ..budget.clone()
        };
        let (out_tight, tel_tight) = gpu
            .execute_graph_in_workspace(&mut ws, &in_handle, &graph, &tight)
            .unwrap();
        assert_eq!(ws.reserved_bytes(), 0, "tight fallback clears workspace");
        assert_eq!(tel_tight.transfer.readback_count, 0);
        let (rb_tight, _) = gpu.readback_rgba_f32(&out_tight, &budget).unwrap();
        assert_eq!(rb_tight, cold.pixels);

        // Cross-backend owner guard.
        let other = WgpuBackend::new().expect("second wgpu backend");
        assert!(matches!(
            other.run_graph_bayer_f32_in_workspace(&mut ws, (w, h), &norm, &graph, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            other.execute_graph_in_workspace(&mut ws, &in_handle, &graph, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        // Tiled workspace: single-tile reuses workspace; multi-tile clears & matches 0.000e0.
        let rgba_src = make_hdr_rgba(64, 48, 0xBEEF, true);
        let mut g_style = GpuGraph::new();
        g_style.style_profile(
            gpu_style_params_from_profile(&prof, Some(&lut), &StyleApplyOptions::default())
                .unwrap(),
        );
        let t_single = gpu
            .run_graph_rgba_f32_tiled_in_workspace(&mut ws, (64, 48), &rgba_src, &g_style, &budget)
            .unwrap();
        assert!(t_single.plan.is_single_tile());
        assert!(ws.reserved_bytes() > 0);
        ws.set_tile_config(GpuTileConfig {
            max_tile_edge: Some(24),
            ..GpuTileConfig::default()
        })
        .unwrap();
        let t_multi = gpu
            .run_graph_rgba_f32_tiled_in_workspace(&mut ws, (64, 48), &rgba_src, &g_style, &budget)
            .unwrap();
        assert!(!t_multi.plan.is_single_tile());
        assert_eq!(ws.reserved_bytes(), 0);
        assert_eq!(
            max_abs_diff(&t_multi.pixels, &t_single.pixels, "ws_tiled_seam"),
            0.0
        );

        // Re-populate `ws` under software workgroups, then retune backend to Apple9
        // and verify `ws.cached_workgroups()` invalidates and rebuilds cleanly.
        let _ = gpu
            .run_graph_bayer_f32_in_workspace(&mut ws, (w, h), &norm, &graph, &budget)
            .unwrap();
        assert_eq!(ws.cached_workgroups(), Some(sw_wgs));

        // Apple Silicon Metal (Apple9 / M4 Pro & Apple10 / M5) tuning via facade on Lavapipe.
        let m4_target = SimulationTarget::ALL
            .iter()
            .copied()
            .find(|t| t.metal_family() == MetalGpuFamily::Apple9)
            .unwrap();
        let m4_caps = m4_target.capabilities();
        let (tuned, mut m4_ws) = configure_wgpu_backend_from_capabilities(gpu, &m4_caps).unwrap();
        let ws_retuned = tuned
            .run_graph_bayer_f32_in_workspace(&mut ws, (w, h), &norm, &graph, &budget)
            .unwrap();
        assert_eq!(ws.cached_workgroups(), Some(([32, 16], [32, 8], [16, 16])));
        assert_eq!(ws_retuned.pixels, gpu_out.pixels);
        assert_eq!(tuned.effective_pointwise_workgroup_2d(), [32, 16]);
        assert_eq!(tuned.effective_horiz_workgroup_2d(), [32, 8]);
        assert_eq!(tuned.effective_geometry_workgroup_2d(), [16, 16]);
        assert_eq!(tuned.tuning().staging_alignment_bytes, 16_384);
        assert_eq!(tuned.tuning(), &gpu_tuning_from_capabilities(&m4_caps));
        let m4_out = tuned
            .run_graph_bayer_f32_in_workspace(&mut m4_ws, (w, h), &norm, &graph, &budget)
            .unwrap();
        assert_eq!(
            m4_ws.cached_workgroups(),
            Some(([32, 16], [32, 8], [16, 16]))
        );
        assert_ne!(m4_ws.cached_workgroups(), Some(sw_wgs));
        assert_eq!(
            max_abs_diff(&m4_out.pixels, &gpu_out.pixels, "apple9_wg_parity"),
            0.0
        );
        // 16 KiB staging alignment falls back cleanly to exact copy-aligned on tight budget.
        let m4_plan = tuned
            .plan_graph(w, h, GpuImageFormat::BayerF32, &graph, &budget)
            .unwrap();
        let exact_ws_cap = m4_plan.estimated_peak_bytes + m4_plan.output_bytes;
        let tight_ws = ResourceBudget {
            max_live_bytes: exact_ws_cap,
            max_total_bytes: exact_ws_cap,
            ..budget.clone()
        };
        let m4_tight = tuned
            .run_graph_bayer_f32_in_workspace(&mut m4_ws, (w, h), &norm, &graph, &tight_ws)
            .unwrap();
        assert!(m4_ws.reserved_bytes() <= exact_ws_cap);
        assert_eq!(m4_tight.pixels, m4_out.pixels);
        m4_ws.clear();
        assert_eq!(m4_ws.reserved_bytes(), 0);

        // Also test configure_wgpu_backend_from_profile with Apple7 (static 16 KiB).
        let m1_target = SimulationTarget::ALL
            .iter()
            .copied()
            .find(|t| t.metal_family() == MetalGpuFamily::Apple7)
            .unwrap();
        let m1_caps = m1_target.capabilities();
        let m1_prof = TuningProfile::for_capabilities(&m1_caps);
        let (tuned_m1, m1_ws) =
            configure_wgpu_backend_from_profile(tuned, &m1_prof, m1_caps.gpu.as_ref()).unwrap();
        assert_eq!(tuned_m1.effective_pointwise_workgroup_2d(), [16, 16]);
        assert_eq!(
            m1_ws.tile_config().max_padded_edge,
            Some(tuned_m1.max_texture_dimension_2d())
        );

        // Exact HAL <-> GpuTuning parity across synthetic Apple7..Apple10 adapter descriptors.
        for target in SimulationTarget::ALL {
            let caps = target.capabilities();
            let g = caps.gpu.unwrap();
            let prof_t = TuningProfile::for_capabilities(&caps);
            let info = GpuAdapterInfo {
                vendor: "Apple".into(),
                vendor_id: 0x106b,
                adapter: format!("Apple {:?}", target.metal_family()),
                device_id: 0,
                device_type: "IntegratedGpu".into(),
                backend: "Metal".into(),
                driver_version: "Metal 3".into(),
                unified_memory: true,
                is_software_fallback: false,
                supports_timestamp_query: g.supports_timestamp_query,
                memory_architecture: GpuMemoryArchitecture::Unified,
                supports_mappable_primary_buffers: g.supports_mappable_primary_buffers,
                is_apple_gpu: true,
                max_workgroup_size: g.max_workgroup_size,
                max_workgroup_invocations: g.max_workgroup_invocations,
                max_workgroup_storage_bytes: g.max_workgroup_storage_bytes,
                max_buffer_bytes: g.max_buffer_bytes.unwrap_or(0),
                max_storage_buffer_binding_size: g.max_storage_buffer_binding_size.unwrap_or(0),
            };
            let enriched = gpu_capabilities_from_adapter_with_metal(
                &info,
                target.metal_family(),
                g.unified_memory_bytes,
            );
            assert_eq!(
                enriched.supports_dynamic_caching,
                g.supports_dynamic_caching
            );
            let tuning: GpuTuning = gpu_tuning_from_profile(&prof_t, Some(&g));
            let dp = caps.gpu_dispatch_profile(Some(16_384));
            assert_eq!(tuning.is_unified_dynamic(&info), dp.unified_dynamic);
            assert_eq!(tuning.horiz_workgroup_2d(&info), dp.horiz_workgroup_2d);
            assert_eq!(
                tuning.geometry_workgroup_2d(&info),
                dp.geometry_workgroup_2d
            );
            assert_eq!(
                tuning.recommended_tile_config(&info, Some(16_384)),
                gpu_tile_config_from_capabilities(&caps, Some(16_384))
            );
            for &(halo, bpp, tex) in &[
                (0, 64, Some(16_384)),
                (48, 112, Some(2048)),
                (96, 128, Some(512)),
            ] {
                assert_eq!(
                    tuning.recommended_tile_config_for_halo(&info, halo, bpp, tex),
                    gpu_tile_config_for_halo_from_profile(&prof_t, Some(&g), halo, bpp, tex),
                    "target={target:?} halo={halo} bpp={bpp} tex={tex:?}"
                );
            }
        }
    }

    #[test]
    fn wgpu_display_texture_export_bgra8_srgb_and_rgba16f_p3_hdr() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = test_budget();
        let _ = (gpu.device(), gpu.queue());

        for &w in &[1u32, 17, 65, 129] {
            let h = 5u32;
            let mut src = make_hdr_rgba(w, h, 0xD150 + u64::from(w), true);
            src[0] = [-0.25, 0.0, 1.5, 0.5];
            src[1] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.5];
            src[2] = [0.003_130_8, 0.5, 1.0, 0.0];
            let (handle, _) = gpu.upload_rgba_f32(w, h, &src, &budget).unwrap();

            for &cs in &[GpuDisplayColorSpace::Srgb, GpuDisplayColorSpace::DisplayP3] {
                for &premul in &[false, true] {
                    // Bgra8UnormSrgb
                    let opts = GpuDisplayExportOptions {
                        format: GpuDisplayFormat::Bgra8UnormSrgb,
                        color_space: cs,
                        premultiply_alpha: premul,
                        max_hdr_value: None,
                    };
                    let (tex, tel) = gpu.export_display_texture(&handle, opts, &budget).unwrap();
                    assert_eq!(tel.transfer.readback_count, 0);
                    assert_eq!(tel.transfer.d2h_bytes, 0);
                    assert_eq!(tex.dims(), (w, h));
                    assert_eq!(tex.format(), GpuDisplayFormat::Bgra8UnormSrgb);
                    assert_eq!(tex.color_space(), cs);
                    assert_eq!(tex.byte_len(), u64::from(w) * u64::from(h) * 4);
                    let _view = tex.create_view();
                    let bytes = gpu.readback_display_texture(&tex, &budget).unwrap();
                    assert_eq!(bytes.len(), (w * h * 4) as usize);
                    for (i, px) in src.iter().enumerate() {
                        let fin = |v: f32| if v.is_finite() { v } else { 0.0 };
                        let mut rgb = [fin(px[0]), fin(px[1]), fin(px[2])];
                        let a = fin(px[3]).clamp(0.0, 1.0);
                        if cs == GpuDisplayColorSpace::DisplayP3 {
                            rgb = srgb_to_p3_ref(rgb);
                        }
                        for c in &mut rgb {
                            *c = c.clamp(0.0, 1.0);
                            if premul {
                                *c *= a;
                            }
                        }
                        let exp = [
                            linear_to_srgb_u8_ref(rgb[2]),
                            linear_to_srgb_u8_ref(rgb[1]),
                            linear_to_srgb_u8_ref(rgb[0]),
                            (a * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8,
                        ];
                        for ch in 0..4 {
                            let got = bytes[i * 4 + ch];
                            assert!(
                                got.abs_diff(exp[ch]) <= 1,
                                "bgra8 w={w} cs={cs:?} premul={premul} px={i} ch={ch}: got={got} exp={}",
                                exp[ch]
                            );
                        }
                    }
                    tex.destroy();

                    // Rgba16Float (with and without EDR headroom clamp).
                    for max_hdr in [None, Some(4.0f32)] {
                        let opts16 = GpuDisplayExportOptions {
                            format: GpuDisplayFormat::Rgba16Float,
                            color_space: cs,
                            premultiply_alpha: premul,
                            max_hdr_value: max_hdr,
                        };
                        let (tex16, tel16) = gpu
                            .export_display_texture(&handle, opts16, &budget)
                            .unwrap();
                        assert_eq!(tel16.transfer.readback_count, 0);
                        assert!(tex16.format().is_hdr());
                        let bytes16 = gpu.readback_display_texture(&tex16, &budget).unwrap();
                        assert_eq!(bytes16.len(), (w * h * 8) as usize);
                        let hi = max_hdr.unwrap_or(MAX_GPU_DISPLAY_F16_VALUE);
                        for (i, px) in src.iter().enumerate() {
                            let fin = |v: f32| if v.is_finite() { v } else { 0.0 };
                            let mut rgb = [fin(px[0]), fin(px[1]), fin(px[2])];
                            let a = fin(px[3]).clamp(0.0, 1.0);
                            if cs == GpuDisplayColorSpace::DisplayP3 {
                                rgb = srgb_to_p3_ref(rgb);
                            }
                            for c in &mut rgb {
                                *c = c.clamp(-MAX_GPU_DISPLAY_F16_VALUE, hi);
                                if premul {
                                    *c *= a;
                                }
                            }
                            let exp4 = [rgb[0], rgb[1], rgb[2], a];
                            for (ch, &ev) in exp4.iter().enumerate() {
                                let off = i * 8 + ch * 2;
                                let got_h = u16::from_le_bytes([bytes16[off], bytes16[off + 1]]);
                                let exp_h = f32_to_f16_bits_ref(ev);
                                if cs == GpuDisplayColorSpace::Srgb {
                                    assert_eq!(
                                        got_h, exp_h,
                                        "f16 bit mismatch w={w} px={i} ch={ch}: got={got_h:#06x} exp={exp_h:#06x}"
                                    );
                                } else {
                                    let diff =
                                        (f16_bits_to_f32(got_h) - f16_bits_to_f32(exp_h)).abs();
                                    assert!(diff <= 2e-3 * ev.abs().max(1.0));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Exact IEEE-754 RTNE subnormal & saturation edge cases in Rgba16Float.
        let special = vec![
            [
                f32::from_bits(102 << 23),       // 2^-25 exact tie -> 0x0000
                f32::from_bits((102 << 23) + 1), // 2^-25 + 1 ulp -> 0x0001
                f32::from_bits(103 << 23),       // 2^-24 -> 0x0001
                1.0,
            ],
            [
                f32::from_bits((112 << 23) | 0x007f_e000), // largest subnormal tie -> 0x0400
                65_504.0,
                1.0e6,
                0.5,
            ],
            [-1.0e6, -65_504.0, 100.0, 0.25],
        ];
        let (sh, _) = gpu.upload_rgba_f32(3, 1, &special, &budget).unwrap();
        let reuse = gpu
            .create_display_texture(
                3,
                1,
                GpuDisplayFormat::Rgba16Float,
                GpuDisplayColorSpace::Srgb,
                &budget,
            )
            .unwrap();
        let tel_into = gpu
            .export_display_into_texture(
                &sh,
                reuse.texture(),
                GpuDisplayExportOptions {
                    format: GpuDisplayFormat::Rgba16Float,
                    ..GpuDisplayExportOptions::default()
                },
                &budget,
            )
            .unwrap();
        assert_eq!(tel_into.transfer.readback_count, 0);
        assert_eq!(tel_into.transfer.vram_live_bytes, 0);
        let sb = gpu.readback_display_texture(&reuse, &budget).unwrap();
        let h_at = |i: usize| u16::from_le_bytes([sb[i * 2], sb[i * 2 + 1]]);
        assert_eq!(h_at(0), 0x0000);
        assert_eq!(h_at(1), 0x0001);
        assert_eq!(h_at(2), 0x0001);
        assert_eq!(h_at(4), 0x0400);
        assert_eq!(h_at(5), 0x7bff);
        assert_eq!(h_at(6), 0x7bff);
        assert_eq!(h_at(8), 0xfbff);
        assert_eq!(h_at(9), 0xfbff);
        assert_eq!(h_at(10), f32_to_f16_bits_ref(100.0));

        // Fail-closed export checks.
        let (bayer, _) = gpu.upload_bayer_f32(4, 4, &[0.5; 16], &budget).unwrap();
        assert!(
            gpu.export_display_texture(&bayer, GpuDisplayExportOptions::default(), &budget)
                .is_err()
        );
        assert!(
            GpuDisplayExportOptions {
                format: GpuDisplayFormat::Bgra8UnormSrgb,
                max_hdr_value: Some(2.0),
                ..GpuDisplayExportOptions::default()
            }
            .validate()
            .is_err()
        );
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, 70_000.0] {
            assert!(
                GpuDisplayExportOptions {
                    format: GpuDisplayFormat::Rgba16Float,
                    max_hdr_value: Some(bad),
                    ..GpuDisplayExportOptions::default()
                }
                .validate()
                .is_err()
            );
        }
        // Format mismatch and dim mismatch on export_display_into_texture.
        assert!(
            gpu.export_display_into_texture(
                &sh,
                reuse.texture(),
                GpuDisplayExportOptions::default(),
                &budget,
            )
            .is_err()
        );
        let wrong_dim = gpu
            .create_display_texture(
                4,
                1,
                GpuDisplayFormat::Rgba16Float,
                GpuDisplayColorSpace::Srgb,
                &budget,
            )
            .unwrap();
        assert!(
            gpu.export_display_into_texture(
                &sh,
                wrong_dim.texture(),
                GpuDisplayExportOptions {
                    format: GpuDisplayFormat::Rgba16Float,
                    ..GpuDisplayExportOptions::default()
                },
                &budget,
            )
            .is_err()
        );
        // Cross-backend guard & tiny budget rejection.
        let other = WgpuBackend::new().unwrap();
        assert!(other.readback_display_texture(&reuse, &budget).is_err());
        let tiny = ResourceBudget {
            max_live_bytes: 16,
            max_total_bytes: 16,
            ..budget
        };
        assert!(matches!(
            gpu.export_display_texture(&sh, GpuDisplayExportOptions::default(), &tiny),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }

    #[test]
    fn wgpu_style_and_geometry_budget_and_fail_closed_validation() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = test_budget();
        let lut = make_lut_3d(17, false, &budget);
        let (w, h) = (41u32, 31u32);
        let src = make_hdr_rgba(w, h, 0xBAD0, true);

        let prof = make_base_profile(
            rich_edit(),
            HighlightCompression {
                knee: 0.6,
                ceiling: 0.95,
                rolloff: 1.5,
                chroma_preserve: 0.5,
            },
            rich_curve(LutColorSpace::Srgb),
            Some(CreativeLutRef {
                digest: None,
                color_space: LutColorSpace::Srgb,
                interpolation: ClutInterpolation::Tetrahedral,
                strength: 0.8,
            }),
            SpatialStages {
                halation: Some(HalationStage {
                    threshold: 0.5,
                    bloom_strength: 0.2,
                    bloom_radius: 2.0,
                    halation_strength: 0.0,
                    halation_radius: 0.0,
                    tint: [1.0, 0.3, 0.1],
                }),
                clarity: Some(ClarityStage {
                    amount: 0.3,
                    radius: 2.0,
                    edge_eps: 0.01,
                }),
                ..SpatialStages::default()
            },
            &budget,
        );
        let sp = gpu_style_params_from_profile(&prof, Some(&lut), &StyleApplyOptions::default())
            .unwrap();
        let mut g = GpuGraph::new();
        g.style_profile(sp.clone());
        g.geometry(GeometryTransform {
            rotate_deg: 5.0,
            crop: Some(CropSpec::Pixels(CropRect {
                x: 2,
                y: 2,
                width: 30,
                height: 20,
            })),
            ..GeometryTransform::default()
        });

        let plan = gpu
            .plan_graph(w, h, GpuImageFormat::RgbaF32, &g, &budget)
            .unwrap();
        let exact = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes,
            max_total_bytes: plan.estimated_peak_bytes * 2,
            ..budget.clone()
        };
        let (in_h, _) = gpu.upload_rgba_f32(w, h, &src, &exact).unwrap();
        let (_out_h, tel) = gpu.execute_graph(&in_h, &g, &exact).unwrap();
        assert!(
            tel.transfer.vram_peak_bytes <= plan.estimated_peak_bytes,
            "peak {} exceeded plan {}",
            tel.transfer.vram_peak_bytes,
            plan.estimated_peak_bytes
        );
        let under = ResourceBudget {
            max_live_bytes: plan.estimated_peak_bytes - 1,
            max_total_bytes: plan.estimated_peak_bytes * 2,
            ..budget.clone()
        };
        assert!(matches!(
            gpu.run_graph_rgba_f32(w, h, &src, &g, &under),
            Err(ImgError::BudgetExceeded { .. })
        ));

        // Missing referenced LUT fails closed.
        assert!(gpu_style_params_from_profile(&prof, None, &StyleApplyOptions::default()).is_err());
        // Invalid EditDelta / HighlightCompression / ToneCurve1D / spatial stages.
        let mut bad_edit = EditDelta::identity();
        bad_edit.ev_delta = f32::NAN;
        assert!(
            GpuStyleProfileParams::new(
                bad_edit,
                HighlightCompression::default(),
                ToneCurve1D::identity(LutColorSpace::Srgb),
                None,
                SpatialStages::default(),
                None,
            )
            .is_err()
        );
        assert!(
            GpuStyleProfileParams::new(
                EditDelta::identity(),
                HighlightCompression {
                    knee: 0.9,
                    ceiling: 0.5,
                    rolloff: 1.0,
                    chroma_preserve: 0.5,
                },
                ToneCurve1D::identity(LutColorSpace::Srgb),
                None,
                SpatialStages::default(),
                None,
            )
            .is_err()
        );
        assert!(
            GpuStyleProfileParams::new(
                EditDelta::identity(),
                HighlightCompression::default(),
                ToneCurve1D {
                    color_space: LutColorSpace::Srgb,
                    points: vec![[0.0, 0.0], [0.5, 0.8], [1.0, 0.6]],
                },
                None,
                SpatialStages::default(),
                None,
            )
            .is_err()
        );
        assert!(
            GpuStyleProfileParams::new(
                EditDelta::identity(),
                HighlightCompression::default(),
                ToneCurve1D::identity(LutColorSpace::Srgb),
                Some(GpuCubeLutParams::from_arc(
                    Arc::clone(&lut),
                    LutApplyOptions::default()
                )),
                SpatialStages {
                    vignette: Some(VignetteStage {
                        k2: f32::NAN,
                        ..VignetteStage::default()
                    }),
                    ..SpatialStages::default()
                },
                None,
            )
            .is_err()
        );

        // BayerF32 input format mismatch on StyleProfile and Geometry.
        assert!(
            gpu.plan_graph(w, h, GpuImageFormat::BayerF32, &g, &budget)
                .is_err()
        );
        let mut g_only_geom = GpuGraph::new();
        g_only_geom.push(GpuGraphOp::Geometry(Box::default()));
        assert!(
            gpu.plan_graph(w, h, GpuImageFormat::BayerF32, &g_only_geom, &budget)
                .is_err()
        );

        // Invalid GeometryTransform cases.
        let bad_geoms = [
            GeometryTransform {
                homography: Some(Homography {
                    matrix: [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                }),
                ..GeometryTransform::default()
            },
            GeometryTransform {
                rotate_deg: f64::NAN,
                ..GeometryTransform::default()
            },
            GeometryTransform {
                scale: 0.0,
                ..GeometryTransform::default()
            },
            GeometryTransform {
                distortion: RadialDistortion {
                    k1: 99.0,
                    ..RadialDistortion::default()
                },
                ..GeometryTransform::default()
            },
            GeometryTransform {
                crop: Some(CropSpec::Pixels(CropRect {
                    x: 30,
                    y: 0,
                    width: 20,
                    height: 10,
                })),
                ..GeometryTransform::default()
            },
            GeometryTransform {
                crop: Some(CropSpec::Normalized {
                    x: 0.5,
                    y: 0.5,
                    width: 1e-6,
                    height: 1e-6,
                }),
                ..GeometryTransform::default()
            },
            GeometryTransform {
                output_size: Some((budget.max_width + 1, 16)),
                ..GeometryTransform::default()
            },
        ];
        for (i, bg) in bad_geoms.iter().enumerate() {
            assert!(
                gpu.apply_geometry_rgba_f32(w, h, &src, bg, &budget)
                    .is_err(),
                "bad_geom[{i}] should fail closed"
            );
        }

        // Keep direct LookStageApply parity check on empty spatial stages.
        let mut cpu_direct = src.clone();
        apply_style_stages_rgba_f32(
            w,
            h,
            &mut cpu_direct,
            &LookStageApply {
                raw_edit: &prof.raw_edit,
                color_grade: &prof.color_grade,
                residual_lut: Some(&lut),
                default_mode: AdaptiveApplyMode::Static,
                options: StyleApplyOptions::default(),
            },
            &SpatialStages::default(),
            &budget,
        )
        .unwrap();
        let sp_direct = GpuStyleProfileParams::from_look_stages_static(
            &LookStageApply {
                raw_edit: &prof.raw_edit,
                color_grade: &prof.color_grade,
                residual_lut: Some(&lut),
                default_mode: AdaptiveApplyMode::Static,
                options: StyleApplyOptions::default(),
            },
            SpatialStages::default(),
        )
        .unwrap();
        let out_direct = gpu
            .apply_style_profile_rgba_f32(w, h, &src, sp_direct, &budget)
            .unwrap();
        assert!(max_abs_diff(&out_direct.pixels, &cpu_direct, "direct_look") <= 1e-4);
    }

    #[test]
    fn wgpu_m25_w3_polish_reflect_extreme_clarity_tiny_eps_and_display_layers() {
        let budget = test_budget();
        let gpu = WgpuBackend::new().expect("wgpu backend");

        // P2-1: BorderMode::Reflect with |sx| > 2^24 (sx = ±(2.0e7 - 0.3)) where
        // f32 `bf - 1.0` used to lose the -1 ULP before the 8,388,608 wrap +
        // 2-step ds reduction + i32 `floor(f)` fold. Also cover non-pow2
        // `rw = 51` (`period = 100`) at `±(2e7 - 0.3)` and `±1e12` (where
        // `q1 = floor(c.x / 100.0)` leaves a ~1e5 remainder so the second `ds`
        // reduction step `q2` is exercised; at `|sx| = 1e12`, ~48-bit `ds`
        // coordinate precision is ~`1e12 * 2^-48 ≈ 3.6e-3` px).
        let reflect_cases: &[(u32, &[(f64, f32)])] = &[
            (
                17,
                &[
                    (2.0e7_f64 - 0.3, 1e-4),
                    (-(2.0e7_f64 - 0.3), 1e-4),
                    (1.677_721_6e7_f64 - 0.25, 1e-4),
                ],
            ),
            (
                51,
                &[
                    (2.0e7_f64 - 0.3, 1e-4),
                    (-(2.0e7_f64 - 0.3), 1e-4),
                    (1.0e12_f64, 5e-3),
                    (-1.0e12_f64, 5e-3),
                    (1.0e12_f64 - 0.3, 5e-3),
                    (-(1.0e12_f64 - 0.3), 5e-3),
                ],
            ),
        ];
        let rh = 9u32;
        for &(rw, shifts) in reflect_cases {
            let mut ramp = Vec::with_capacity((rw * rh) as usize);
            let denom = (rw - 1) as f32;
            for y in 0..rh {
                for x in 0..rw {
                    ramp.push([
                        (x as f32) / denom,
                        if (x & 1) == 0 { 0.0 } else { 1.0 },
                        (y as f32) / 8.0,
                        1.0,
                    ]);
                }
            }
            for &(shift, tol) in shifts {
                for filter in [ResampleFilter::Bilinear, ResampleFilter::Bicubic] {
                    let tf = GeometryTransform {
                        homography: Some(Homography {
                            matrix: [[1.0, 0.0, -shift], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        }),
                        filter,
                        border: BorderMode::Reflect,
                        ..GeometryTransform::default()
                    };
                    let cpu = apply_geometry_rgba_f32(rw, rh, &ramp, &tf, &budget).unwrap();
                    let got = gpu
                        .apply_geometry_rgba_f32(rw, rh, &ramp, &tf, &budget)
                        .unwrap();
                    let err = max_abs_diff(&got.pixels, &cpu.pixels, "reflect_extreme_ds");
                    assert!(
                        err <= tol,
                        "reflect_extreme_ds rw={rw} shift={shift} filter={filter:?}: err={err:.3e} > tol={tol:.3e}"
                    );
                }
            }
        }

        // P2-3: style_sub_sq_nonneg pinned 0xfffff000u split on flat & near-flat
        // bright patches with tiny ClarityStage::edge_eps.
        let (cw, ch) = (32u32, 32u32);
        let prof = make_base_profile(
            EditDelta::default(),
            HighlightCompression::default(),
            ToneCurve1D {
                color_space: LutColorSpace::Srgb,
                points: vec![[0.0, 0.0], [1.0, 1.0]],
            },
            None,
            SpatialStages {
                clarity: Some(ClarityStage {
                    amount: 1.5,
                    radius: 2.0,
                    edge_eps: 1e-10,
                }),
                ..SpatialStages::default()
            },
            &budget,
        );
        for (label, delta) in [("flat", 0.0f32), ("near_flat", 1.0e-5f32)] {
            let mut patch = Vec::with_capacity((cw * ch) as usize);
            for y in 0..ch {
                for x in 0..cw {
                    let v = 0.876_543_2f32 + if ((x + y) & 1) == 0 { 0.0 } else { delta };
                    patch.push([v, v, v, 1.0]);
                }
            }
            let opts = StyleApplyOptions::default();
            let mut cpu = patch.clone();
            prof.apply_rgba_f32(cw, ch, &mut cpu, None, &opts, &budget)
                .unwrap();
            let (sp, _) = libimg::gpu_style_params_from_profile_for_rgba_f32(
                &prof,
                (cw, ch),
                &patch,
                None,
                &opts,
                &budget,
            )
            .unwrap();
            let got = gpu
                .apply_style_profile_rgba_f32(cw, ch, &patch, sp, &budget)
                .unwrap();
            let err = max_abs_diff(&got.pixels, &cpu, label);
            assert!(err <= 1e-4, "clarity tiny edge_eps {label}: err={err:.3e}");
        }

        // P3-1: export_display_into_texture rejects depth_or_array_layers != 1.
        use libimg::wgpu::raw_wgpu;
        let px = vec![[0.25f32, 0.5, 0.75, 1.0]; 16];
        let (handle, _) = gpu.upload_rgba_f32(4, 4, &px, &budget).unwrap();
        let array_tex = gpu.device().create_texture(&raw_wgpu::TextureDescriptor {
            label: Some("m25_w3_array_tex"),
            size: raw_wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: raw_wgpu::TextureDimension::D2,
            format: raw_wgpu::TextureFormat::Bgra8UnormSrgb,
            usage: raw_wgpu::TextureUsages::COPY_DST | raw_wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        assert!(matches!(
            gpu.export_display_into_texture(
                &handle,
                &array_tex,
                GpuDisplayExportOptions::default(),
                &budget,
            ),
            Err(ImgError::MalformedContainer { .. })
        ));
    }
}
