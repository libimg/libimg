//! CPU-parity, GPU-resident `GpuImageHandle` / `GpuGraph`, shared-memory WGSL boundary,
//! telemetry, zero-copy staging, and pre-allocation `ResourceBudget` tests for `libimg-wgpu`.

use libimg_core::{BudgetKind, CfaPattern, ImgError, ResourceBudget};
use libimg_ir::{
    AlphaPrecision, ImageViewF32, MaskBuilder, MipDownsampleFilter, Op, OpChain, TilePyramid,
    downsample_box2x2_rgba_f32, next_mip_dims,
};
use libimg_ops::spatial::{BorderMode, ResampleFilter, SpatialOp};
use libimg_ops::{ToneMapCurve, ToneMapParams, apply_tone_map_rgba_f32};
use libimg_wgpu::{
    GpuBackendSelection, GpuBayerAlgorithm, GpuBayerDemosaicParams, GpuGraph, GpuGraphOp,
    GpuHighlightRecoverParams, GpuHighlightRecoveryMode, GpuImageFormat, GpuMemoryArchitecture,
    GpuOpChainParams, GpuStage, GpuStagingMode, MAX_GPU_GRAPH_OPS, MAX_SHARED_CONVOLVE_RADIUS,
    MAX_WORKGROUP_STORAGE_BYTES, PackedU8Input, WgpuBackend, WgpuConfig, lower_compiled_opchain,
    lower_opchain_unfused, probe_adapter,
};

fn make_rgba_f32(width: u32, height: u32, seed: u32) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity((width as usize) * (height as usize));
    for y in 0..height {
        for x in 0..width {
            let h = x
                .wrapping_mul(73)
                .wrapping_add(y.wrapping_mul(151))
                .wrapping_add(seed.wrapping_mul(31));
            let r = ((h & 0xff) as f32) / 255.0;
            let g = (((h.wrapping_mul(5).wrapping_add(41)) & 0xff) as f32) / 255.0;
            let b = (((h.wrapping_mul(11).wrapping_add(97)) & 0xff) as f32) / 255.0;
            let a = 0.25 + 0.75 * (((h.wrapping_mul(3).wrapping_add(13)) & 0xff) as f32) / 255.0;
            out.push([r, g, b, a]);
        }
    }
    out
}

fn make_hdr_rgba_f32(width: u32, height: u32) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity((width as usize) * (height as usize));
    let scales = [0.0f32, 0.001, 0.05, 0.18, 0.5, 1.0, 2.5, 8.0, 25.0, 50.0];
    for y in 0..height {
        for x in 0..width {
            let i = (y * width + x) as usize;
            let s = scales[i % scales.len()];
            let r = if i.is_multiple_of(17) {
                -0.25
            } else {
                s * (0.2 + 0.8 * ((i * 7 % 13) as f32) / 12.0)
            };
            let g = s * (0.1 + 0.9 * ((i * 11 % 17) as f32) / 16.0);
            let b = s * ((i * 5 % 19) as f32) / 18.0;
            let a = ((i * 3 % 11) as f32) / 10.0;
            out.push([r, g, b, a]);
        }
    }
    out
}

fn assert_close(got: &[[f32; 4]], exp: &[[f32; 4]], tol: f32, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    let mut max_err = 0.0f32;
    let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        for c in 0..4 {
            assert!(
                g[c].is_finite(),
                "{label}: non-finite gpu[{i}][{c}] = {}",
                g[c]
            );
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

fn assert_all_finite(pixels: &[[f32; 4]], label: &str) {
    for (i, px) in pixels.iter().enumerate() {
        for (c, &v) in px.iter().enumerate() {
            assert!(v.is_finite(), "{label}: non-finite pixel[{i}][{c}] = {v}");
        }
    }
}

#[test]
fn tiled_convolve_shared_memory_and_fallback_radii_match_cpu() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();
    let borders = [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect];
    // Covers tiled var<workgroup> (1, 7, MAX_SHARED_CONVOLVE_RADIUS=20) and global fallback (21, 35).
    let radii = [
        1u32,
        7,
        MAX_SHARED_CONVOLVE_RADIUS,
        MAX_SHARED_CONVOLVE_RADIUS + 1,
        35,
    ];
    for &(w, h) in &[(1u32, 1u32), (17, 19), (33, 15)] {
        let src = make_rgba_f32(w, h, w * 13 + h);
        for &radius in &radii {
            for &border in &borders {
                let (_, _, cpu) = SpatialOp::BoxBlur { radius, border }
                    .apply_rgba_f32(w, h, &src)
                    .unwrap();
                let mut graph = GpuGraph::new();
                graph.box_blur(radius, border).unwrap();
                let out = gpu.run_graph_rgba_f32(w, h, &src, &graph, &budget).unwrap();
                assert_eq!((out.width, out.height), (w, h));
                assert_eq!(out.telemetry.transfer.readback_count, 1);
                assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
                assert_close(
                    &out.pixels,
                    &cpu,
                    1e-5,
                    &format!("box_blur {w}x{h} r={radius} {border:?}"),
                );
            }
        }
    }
}

#[test]
fn tonemap_all_curves_fused_unfused_and_graph_match_cpu() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();
    let (w, h) = (19u32, 17u32);
    let src = make_hdr_rgba_f32(w, h);
    let curves = [
        ToneMapCurve::Reinhard,
        ToneMapCurve::Aces,
        ToneMapCurve::AgX,
        ToneMapCurve::Filmic,
    ];

    for curve in curves {
        for &chroma_preserve in &[0.0f32, 0.5, 1.0] {
            for &(exposure_ev, white_point) in &[(-2.0f32, 1.5f32), (0.0, 4.0), (2.5, 100.0)] {
                let params = ToneMapParams {
                    curve,
                    exposure_ev,
                    white_point,
                    chroma_preserve,
                };
                let mut cpu = src.clone();
                apply_tone_map_rgba_f32(w, h, &mut cpu, params).unwrap();

                let mut graph = GpuGraph::new();
                graph.tone_map(params).unwrap();
                let out = gpu.run_graph_rgba_f32(w, h, &src, &graph, &budget).unwrap();
                assert_close(
                    &out.pixels,
                    &cpu,
                    1e-4,
                    &format!(
                        "tonemap {curve:?} cp={chroma_preserve} ev={exposure_ev} wp={white_point}"
                    ),
                );
            }
        }
    }

    // Verify Op::ToneMap lowers through both lower_compiled_opchain and lower_opchain_unfused
    // (including surrounding pointwise stages that flush before/after ToneMap).
    let chain = OpChain::new()
        .push(Op::Fma {
            mul: [1.2, 0.9, 1.1, 1.0],
            add: [0.02, 0.0, 0.01, 0.0],
        })
        .push(Op::ToneMap {
            curve: ToneMapCurve::AgX,
            exposure_ev: 0.75,
            white_point: 8.0,
            chroma_preserve: 0.6,
        })
        .push(Op::Clamp {
            min: [0.0; 4],
            max: [0.95; 4],
        });

    let compiled = chain.compile().unwrap();
    let fused_stages = lower_compiled_opchain(&compiled).unwrap();
    let unfused_stages = lower_opchain_unfused(&chain).unwrap();
    assert_eq!(fused_stages.len(), 3);
    assert_eq!(unfused_stages.len(), 3);

    let mut cpu = src.clone();
    compiled.eval_span_inplace(0, 0, &mut cpu);
    let fused_out = gpu
        .execute_chain_rgba_f32(w, h, &src, &fused_stages, &budget)
        .unwrap();
    let unfused_out = gpu
        .execute_chain_rgba_f32(w, h, &src, &unfused_stages, &budget)
        .unwrap();
    assert_close(&fused_out.data, &cpu, 1e-4, "tonemap fused opchain");
    assert_close(&unfused_out.data, &cpu, 1e-4, "tonemap unfused opchain");
    assert_eq!(fused_out.stats.readback_count, 1);
    assert_eq!(fused_out.stats.vram_live_bytes, 0);
}

#[test]
fn resample_and_mipmap_2x2_match_cpu_and_tile_pyramid() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();
    let filters = [
        ResampleFilter::Bilinear,
        ResampleFilter::Bicubic,
        ResampleFilter::Lanczos3,
    ];
    let borders = [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect];
    let cases = [
        (37u32, 29u32, 13u32, 11u32),
        (13, 11, 37, 29),
        (64, 48, 1, 1),
        (1, 1, 5, 3),
        (129, 33, 17, 9),
    ];

    for &(sw, sh, dw, dh) in &cases {
        let src = make_rgba_f32(sw, sh, sw ^ (sh << 4));
        for &filter in &filters {
            for &border in &borders {
                let op = match filter {
                    ResampleFilter::Bilinear => SpatialOp::BilinearResize {
                        dst_width: dw,
                        dst_height: dh,
                        border,
                    },
                    ResampleFilter::Bicubic => SpatialOp::BicubicResize {
                        dst_width: dw,
                        dst_height: dh,
                        border,
                    },
                    ResampleFilter::Lanczos3 => SpatialOp::Lanczos3Resize {
                        dst_width: dw,
                        dst_height: dh,
                        border,
                    },
                };
                let (cw, ch, cpu) = op.apply_rgba_f32(sw, sh, &src).unwrap();
                assert_eq!((cw, ch), (dw, dh));

                let mut graph = GpuGraph::new();
                graph.resample(dw, dh, filter, border);
                let out = gpu
                    .run_graph_rgba_f32(sw, sh, &src, &graph, &budget)
                    .unwrap();
                assert_eq!((out.width, out.height), (dw, dh));
                assert_close(
                    &out.pixels,
                    &cpu,
                    1e-5,
                    &format!("resample {sw}x{sh}->{dw}x{dh} {filter:?} {border:?}"),
                );
            }
        }
    }

    // Single-step mipmap_2x2 across even, odd, and degenerate 1-pixel axes.
    for &(sw, sh) in &[(1u32, 1u32), (1, 17), (17, 1), (32, 16), (35, 19), (65, 33)] {
        let src = make_rgba_f32(sw, sh, sw + sh * 7);
        let (dw, dh) = next_mip_dims(sw, sh);
        let mut cpu = vec![[0.0f32; 4]; (dw as usize) * (dh as usize)];
        let view = ImageViewF32::new(sw, sh, &src).unwrap();
        downsample_box2x2_rgba_f32(&view, &mut cpu).unwrap();

        let mut graph = GpuGraph::new();
        graph.mipmap_2x2();
        let out = gpu
            .run_graph_rgba_f32(sw, sh, &src, &graph, &budget)
            .unwrap();
        assert_eq!((out.width, out.height), (dw, dh));
        assert_close(&out.pixels, &cpu, 1e-6, &format!("mipmap {sw}x{sh}"));
    }

    // Multi-level GPU-resident mipmap chain matches TilePyramid::from_rgba_f32(Box2x2).
    let (bw, bh) = (35u32, 19u32);
    let base = make_rgba_f32(bw, bh, 99);
    let pyramid =
        TilePyramid::from_rgba_f32(bw, bh, &base, MipDownsampleFilter::Box2x2, &budget).unwrap();
    let (mut cur, _) = gpu.upload_rgba_f32(bw, bh, &base, &budget).unwrap();
    let mut step = GpuGraph::new();
    step.mipmap_2x2();
    for lvl in 1..pyramid.level_count() {
        let (next, tel) = gpu.execute_graph(&cur, &step, &budget).unwrap();
        assert_eq!(tel.transfer.readback_count, 0);
        assert_eq!(tel.transfer.d2h_bytes, 0);
        assert_eq!(tel.transfer.vram_live_bytes, next.byte_len());
        let expected = pyramid.level(lvl).unwrap();
        assert_eq!(next.dims(), (expected.width(), expected.height()));
        let (px, rb_tel) = gpu.readback_rgba_f32(&next, &budget).unwrap();
        assert_eq!(rb_tel.transfer.readback_count, 1);
        assert_close(
            &px,
            expected.pixels(),
            1e-6,
            &format!("pyramid level {lvl}"),
        );
        cur.destroy();
        cur = next;
    }
    cur.destroy();
}

#[test]
fn gpu_resident_graph_zero_intermediate_readbacks_mask_reset_and_staging_modes() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();
    let info = gpu.adapter_info();
    assert!(info.max_workgroup_size[0] >= 16 && info.max_workgroup_size[1] >= 16);
    assert!(info.max_workgroup_invocations >= 256);
    assert!(info.max_workgroup_storage_bytes >= MAX_WORKGROUP_STORAGE_BYTES);
    assert!(info.max_buffer_bytes > 0);
    if info.is_software_fallback {
        assert_eq!(info.memory_architecture, GpuMemoryArchitecture::Software);
        assert!(!gpu.uses_zero_copy_staging());
    }

    let (w, h) = (130u32, 66u32);
    let src = make_rgba_f32(w, h, 7);

    // Empty graph copies cleanly on GPU with 0 dispatches and 0 readbacks.
    let (in_h, up_tel) = gpu
        .upload_rgba_f32_with_mode(w, h, &src, GpuStagingMode::Staged, &budget)
        .unwrap();
    assert!(!in_h.is_mappable_primary());
    assert!(up_tel.t_upload_ns > 0);
    assert_eq!(up_tel.transfer.readback_count, 0);
    let (copy_h, copy_tel) = gpu.execute_graph(&in_h, &GpuGraph::new(), &budget).unwrap();
    assert_eq!(copy_tel.transfer.compute_dispatches, 0);
    assert_eq!(copy_tel.transfer.readback_count, 0);
    let (copy_px, _) = gpu.readback_rgba_f32(&copy_h, &budget).unwrap();
    assert_eq!(copy_px, src);
    copy_h.destroy();

    // Multi-stage graph with Resample -> OpChain -> MaskedLerp (mask base must reset to the
    // resampled frame, NOT the original input) -> Mipmap2x2 (compacted output handle).
    let (rw, rh) = (128u32, 64u32);
    let mut mb = MaskBuilder::new((rw, rh), AlphaPrecision::U8, &budget).unwrap();
    mb.set_full(1, 0); // right 64x64 tile takes edited pixels; left 64x64 keeps resampled base.
    let mask = mb.build(&budget).unwrap();

    let mut graph = GpuGraph::new();
    graph
        .separable_gaussian(1.2, BorderMode::Clamp)
        .unwrap()
        .resample(rw, rh, ResampleFilter::Bilinear, BorderMode::Clamp)
        .opchain(GpuOpChainParams::gain_bias(
            [0.5, 0.5, 0.5, 1.0],
            [0.1, 0.2, 0.0, 0.0],
        ))
        .masked_lerp(mask.clone())
        .mipmap_2x2();

    let (staged_out, exec_tel) = gpu
        .execute_graph_with_mode(&in_h, &graph, GpuStagingMode::Staged, &budget)
        .unwrap();
    assert_eq!(staged_out.dims(), (64, 32));
    assert_eq!(staged_out.format(), GpuImageFormat::RgbaF32);
    assert_eq!(staged_out.byte_len(), 64 * 32 * 16);
    assert_eq!(exec_tel.transfer.readback_count, 0);
    assert_eq!(exec_tel.transfer.d2h_bytes, 0);
    assert_eq!(exec_tel.transfer.vram_live_bytes, staged_out.byte_len());
    assert!(exec_tel.transfer.compute_dispatches >= 7);
    assert!(exec_tel.t_shader_ns > 0);
    assert_eq!(exec_tel.t_readback_ns, 0);
    assert_eq!(exec_tel.used_timestamp_query, exec_tel.t_gpu_ns.is_some());
    assert_eq!(exec_tel.gpu_kernel_ns(), exec_tel.t_gpu_ns);
    assert_eq!(exec_tel.memory_architecture, gpu.memory_architecture());

    let (staged_px, rb_tel) = gpu.readback_rgba_f32(&staged_out, &budget).unwrap();
    assert!(rb_tel.t_readback_ns > 0);
    assert!(!rb_tel.used_zero_copy);
    assert_eq!(rb_tel.transfer.readback_count, 1);
    assert_eq!(rb_tel.transfer.vram_live_bytes, 0);
    staged_out.destroy();

    // CPU oracle for the exact same graph.
    let (_, _, blurred) = SpatialOp::SeparableGaussian {
        sigma: 1.2,
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(w, h, &src)
    .unwrap();
    let (_, _, resampled) = SpatialOp::BilinearResize {
        dst_width: rw,
        dst_height: rh,
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(w, h, &blurred)
    .unwrap();
    let mut blended = resampled.clone();
    for y in 0..rh as usize {
        for x in 64..rw as usize {
            let p = resampled[y * rw as usize + x];
            blended[y * rw as usize + x] = [p[0] * 0.5 + 0.1, p[1] * 0.5 + 0.2, p[2] * 0.5, p[3]];
        }
    }
    let mut cpu_mip = vec![[0.0f32; 4]; 64 * 32];
    downsample_box2x2_rgba_f32(&ImageViewF32::new(rw, rh, &blended).unwrap(), &mut cpu_mip)
        .unwrap();
    assert_close(&staged_px, &cpu_mip, 1e-4, "multi-stage graph + mask reset");

    // ZeroCopy staging mode: when MAPPABLE_PRIMARY_BUFFERS is negotiated, avoids staging buffer
    // on readback and produces bit-identical output; otherwise gracefully falls back to staged.
    let (zc_in, zc_up) = gpu
        .upload_rgba_f32_with_mode(w, h, &src, GpuStagingMode::ZeroCopy, &budget)
        .unwrap();
    assert_eq!(
        zc_in.is_mappable_primary(),
        gpu.mappable_primary_buffers_enabled()
    );
    assert_eq!(zc_up.used_zero_copy, gpu.mappable_primary_buffers_enabled());
    let (zc_out, zc_exec) = gpu
        .execute_graph_with_mode(&zc_in, &graph, GpuStagingMode::ZeroCopy, &budget)
        .unwrap();
    assert_eq!(
        zc_out.is_mappable_primary(),
        gpu.mappable_primary_buffers_enabled()
    );
    assert_eq!(zc_exec.transfer.readback_count, 0);
    let (zc_px, zc_rb) = gpu.readback_rgba_f32(&zc_out, &budget).unwrap();
    assert_eq!(zc_px, staged_px);
    if gpu.mappable_primary_buffers_enabled() {
        assert!(zc_rb.used_zero_copy);
        assert_eq!(zc_rb.transfer.vram_peak_bytes, zc_out.byte_len());
    } else {
        assert!(!zc_rb.used_zero_copy);
    }
    zc_in.destroy();
    zc_out.destroy();

    // Packed RGB8 and RGBA8 handle upload/readback roundtrip on odd dimensions (non-4B aligned).
    for channels in [3u32, 4u32] {
        let (pw, ph) = (17u32, 5u32);
        let raw: Vec<u8> = (0..(pw * ph * channels) as usize)
            .map(|i| ((i * 29 + 7) & 0xff) as u8)
            .collect();
        let (ph_handle, _) = gpu
            .upload_packed_u8(
                PackedU8Input {
                    width: pw,
                    height: ph,
                    channels,
                    bytes: &raw,
                },
                &budget,
            )
            .unwrap();
        let (back, back_tel) = gpu
            .readback_packed_u8(&ph_handle, channels, &budget)
            .unwrap();
        assert_eq!(back, raw);
        assert_eq!(back_tel.transfer.readback_count, 1);
        assert_eq!(back_tel.transfer.vram_live_bytes, 0);
        ph_handle.destroy();
    }

    // Single-step MaskedLerp graph (kernel_steps == 1, no pong slot).
    let (r_in, _) = gpu.upload_rgba_f32(rw, rh, &resampled, &budget).unwrap();
    let mut one_mask = GpuGraph::new();
    one_mask.masked_lerp(mask);
    let (r_out, _) = gpu.execute_graph(&r_in, &one_mask, &budget).unwrap();
    let (r_px, _) = gpu.readback_rgba_f32(&r_out, &budget).unwrap();
    assert_eq!(r_px, resampled);
    r_in.destroy();
    r_out.destroy();

    // Explicit fallback config with both optional features disabled still runs cleanly.
    let minimal_gpu = WgpuBackend::with_config(WgpuConfig {
        backends: GpuBackendSelection::Primary,
        allow_fallback_adapter: true,
        enable_timestamp_query: false,
        enable_mappable_primary_buffers: false,
    })
    .expect("minimal wgpu backend");
    assert!(!minimal_gpu.timestamp_query_enabled());
    assert!(!minimal_gpu.mappable_primary_buffers_enabled());
    // Cross-backend handle must be rejected cleanly.
    assert!(minimal_gpu.readback_rgba_f32(&in_h, &budget).is_err());
    assert!(minimal_gpu.execute_graph(&in_h, &graph, &budget).is_err());
    let min_out = minimal_gpu
        .run_graph_rgba_f32(w, h, &src, &graph, &budget)
        .unwrap();
    assert!(!min_out.telemetry.used_timestamp_query);
    assert_eq!(min_out.telemetry.t_gpu_ns, None);
    assert!(!min_out.telemetry.used_zero_copy);
    assert_eq!(min_out.pixels, staged_px);

    // Handle may safely outlive its owning WgpuBackend.
    drop(gpu);
    in_h.destroy();
}

#[test]
fn graph_plan_rejects_invalid_params_budgets_and_sanitizes_non_finite_inputs() {
    let budget = ResourceBudget::default();

    // 0x0 and oversized dimensions rejected before GPU allocation.
    let empty = GpuGraph::new();
    assert!(empty.plan(0, 8, GpuImageFormat::RgbaF32, &budget).is_err());
    assert!(empty.plan(8, 0, GpuImageFormat::RgbaF32, &budget).is_err());
    assert!(
        empty
            .plan(u32::MAX, u32::MAX, GpuImageFormat::RgbaF32, &budget)
            .is_err()
    );

    // Intermediate resample expansion (4x256 -> 256x256 -> 256x4) caught by tight budget.
    let mut expand = GpuGraph::new();
    expand.resample(256, 4, ResampleFilter::Lanczos3, BorderMode::Clamp);
    let tight = ResourceBudget {
        max_live_bytes: 512 * 1024,
        ..ResourceBudget::default()
    };
    let err = expand
        .plan(4, 256, GpuImageFormat::RgbaF32, &tight)
        .expect_err("intermediate 256x256x16=1 MiB must exceed 512 KiB budget");
    assert!(
        matches!(
            err,
            ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            }
        ),
        "got {err:?}"
    );

    // Exceeding MAX_GPU_GRAPH_OPS.
    let mut too_long = GpuGraph::new();
    for _ in 0..=MAX_GPU_GRAPH_OPS {
        too_long.mipmap_2x2();
    }
    assert!(
        too_long
            .plan(8, 8, GpuImageFormat::RgbaF32, &budget)
            .is_err()
    );

    // Format mismatches and non-Bayer CFA pattern.
    let mut bayer_g = GpuGraph::new();
    bayer_g.bayer_demosaic(GpuBayerDemosaicParams::new(
        CfaPattern::Rggb,
        GpuBayerAlgorithm::MalvarHeCutler,
    ));
    assert!(
        bayer_g
            .plan(8, 8, GpuImageFormat::RgbaF32, &budget)
            .is_err()
    );
    let mut rgba_g = GpuGraph::new();
    rgba_g.mipmap_2x2();
    assert!(
        rgba_g
            .plan(8, 8, GpuImageFormat::BayerF32, &budget)
            .is_err()
    );
    let mut xtrans_g = GpuGraph::new();
    xtrans_g.bayer_demosaic(GpuBayerDemosaicParams::new(
        CfaPattern::XTrans6x6,
        GpuBayerAlgorithm::Bilinear,
    ));
    assert!(matches!(
        xtrans_g
            .plan(12, 12, GpuImageFormat::BayerF32, &budget)
            .unwrap_err(),
        ImgError::UnsupportedFeature { .. }
    ));

    // NaN/Inf/out-of-range parameters rejected.
    for bad_wb in [
        [f32::NAN, 1.0, 1.0],
        [1.0, f32::INFINITY, 1.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 1.0],
    ] {
        assert!(
            GpuBayerDemosaicParams {
                pattern: CfaPattern::Rggb,
                algorithm: GpuBayerAlgorithm::Bilinear,
                wb_gains: bad_wb,
            }
            .validate()
            .is_err()
        );
        assert!(
            GpuHighlightRecoverParams {
                mode: GpuHighlightRecoveryMode::Lch,
                wb_gains: bad_wb,
                threshold: 0.99,
                strength: 1.0,
            }
            .validate()
            .is_err()
        );
    }
    for (threshold, strength) in [
        (0.0, 1.0),
        (1.1, 1.0),
        (f32::NAN, 1.0),
        (0.9, -0.1),
        (0.9, 1.1),
        (0.9, f32::INFINITY),
    ] {
        assert!(
            GpuHighlightRecoverParams {
                mode: GpuHighlightRecoveryMode::ColorRatio,
                wb_gains: [1.0, 1.0, 1.0],
                threshold,
                strength,
            }
            .validate()
            .is_err()
        );
    }
    assert!(
        GpuStage::tone_map(ToneMapParams {
            exposure_ev: f32::NAN,
            ..ToneMapParams::default()
        })
        .is_err()
    );
    assert!(
        GpuStage::tone_map(ToneMapParams {
            white_point: 0.0,
            ..ToneMapParams::default()
        })
        .is_err()
    );

    // Mask dimension mismatch after mipmap.
    let mask = MaskBuilder::new((16, 16), AlphaPrecision::U8, &budget)
        .unwrap()
        .build(&budget)
        .unwrap();
    let mut bad_mask = GpuGraph::new();
    bad_mask.mipmap_2x2().push(GpuGraphOp::MaskedLerp { mask });
    assert!(
        bad_mask
            .plan(16, 16, GpuImageFormat::RgbaF32, &budget)
            .is_err()
    );

    // Metal backend selection fails loudly on Linux (never silently falls back).
    #[cfg(target_os = "linux")]
    {
        let metal_cfg = WgpuConfig {
            backends: GpuBackendSelection::Metal,
            allow_fallback_adapter: true,
            enable_timestamp_query: false,
            enable_mappable_primary_buffers: false,
        };
        assert!(matches!(
            probe_adapter(metal_cfg).expect_err("Metal on Linux must fail loudly"),
            ImgError::UnsupportedFeature { .. }
        ));
    }

    // Non-finite input pixels sanitize to finite outputs across all new WGSL kernels.
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let nasty_rgba = vec![
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        [-0.0, 1e38, -1e38, 0.5],
        [0.5, 0.25, 0.75, 1.0],
        [2.0, f32::NAN, 0.0, f32::INFINITY],
    ];
    let mut sanitize_g = GpuGraph::new();
    sanitize_g
        .highlight_recover(GpuHighlightRecoverParams {
            mode: GpuHighlightRecoveryMode::Lch,
            wb_gains: [2.0, 1.0, 1.5],
            threshold: 0.95,
            strength: 1.0,
        })
        .tone_map(ToneMapParams {
            curve: ToneMapCurve::AgX,
            exposure_ev: 1.0,
            white_point: 4.0,
            chroma_preserve: 0.5,
        })
        .unwrap()
        .resample(3, 3, ResampleFilter::Lanczos3, BorderMode::Clamp)
        .mipmap_2x2();
    let out = gpu
        .run_graph_rgba_f32(2, 2, &nasty_rgba, &sanitize_g, &budget)
        .unwrap();
    assert_all_finite(&out.pixels, "nasty rgba graph");

    let nasty_cfa = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.5,
        0.2,
        0.8,
        1e38,
        0.0,
        0.4,
    ];
    let (bh, _) = gpu.upload_bayer_f32(3, 3, &nasty_cfa, &budget).unwrap();
    assert!(gpu.readback_rgba_f32(&bh, &budget).is_err());
    assert!(gpu.readback_packed_u8(&bh, 4, &budget).is_err());
    bh.destroy();
    let bout = gpu
        .run_graph_bayer_f32(3, 3, &nasty_cfa, &bayer_g, &budget)
        .unwrap();
    assert_all_finite(&bout.pixels, "nasty bayer demosaic");
}
