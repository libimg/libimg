//! End-to-end functional, CPU-parity, sparse-tile, GPU-resident chaining, 3-number timing, and
//! boundary/safety tests for `libimg-wgpu` on real `wgpu` compute (Vulkan / Lavapipe / Metal / DX12).

use libimg_core::{BudgetKind, ImgError, ResourceBudget};
use libimg_hal::{CpuBackend, SequentialExecutor};
use libimg_ir::{
    AlphaPrecision, BinaryTile, ImageViewF32, ImageViewF32Mut, MASK_TILE_PIXELS, Mask, MaskBuilder,
    Op, OpChain, apply_masked_fn,
};
use libimg_ops::spatial::{BorderMode, SpatialOp};
use libimg_wgpu::{
    DEFAULT_GPU_FRAME_LAG, GpuBackendSelection, GpuBenchmarkRequest, GpuOpChainParams, GpuStage,
    PackedU8Input, PinnedStagingRing, WgpuBackend, WgpuConfig, lower_compiled_opchain,
    lower_opchain_unfused, probe_adapter, probe_default_adapter,
};

fn make_rgba8_pattern(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let h = (x.wrapping_mul(37))
                .wrapping_add(y.wrapping_mul(91))
                .wrapping_add(seed.wrapping_mul(17));
            out.push((h & 0xff) as u8);
            out.push(((h.wrapping_mul(3).wrapping_add(53)) & 0xff) as u8);
            out.push(((h.wrapping_mul(7).wrapping_add(131)) & 0xff) as u8);
            out.push((200u32.wrapping_add(h % 56)) as u8);
        }
    }
    out
}

fn make_rgb8_pattern(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for y in 0..height {
        for x in 0..width {
            let h = (x.wrapping_mul(59))
                .wrapping_add(y.wrapping_mul(103))
                .wrapping_add(seed.wrapping_mul(29));
            out.push((h & 0xff) as u8);
            out.push(((h.wrapping_mul(5).wrapping_add(71)) & 0xff) as u8);
            out.push(((h.wrapping_mul(11).wrapping_add(19)) & 0xff) as u8);
        }
    }
    out
}

fn assert_all_finite(pixels: &[[f32; 4]], label: &str) {
    for (i, px) in pixels.iter().enumerate() {
        for (c, &v) in px.iter().enumerate() {
            assert!(v.is_finite(), "{label}: non-finite pixel[{i}][{c}] = {v}");
        }
    }
}

#[test]
fn u8_f32_roundtrip_and_non_multiple_workgroup_dimensions() {
    let gpu = WgpuBackend::new().expect("wgpu backend must initialize (Vulkan/Lavapipe)");
    let budget = ResourceBudget::default();
    let info = probe_default_adapter().expect("probe_default_adapter must discover adapter");
    assert_eq!(info.backend, gpu.adapter_info().backend);
    assert!(!info.adapter.is_empty());
    assert!(gpu.cold_init_ns() > 0);

    // Covers 1x1, prime/odd non-multiple-of-16, exact 16x16, and wide/tall strips.
    for &(w, h) in &[
        (1u32, 1u32),
        (17, 13),
        (16, 16),
        (31, 33),
        (257, 3),
        (5, 131),
    ] {
        let rgba = make_rgba8_pattern(w, h, w ^ h);
        let f32_out = gpu
            .rgba_u8_to_f32(w, h, &rgba, &budget)
            .expect("rgba_u8_to_f32");
        assert_eq!(f32_out.data.len(), (w * h) as usize);
        assert_all_finite(&f32_out.data, "rgba_u8_to_f32");
        assert_eq!(f32_out.stats.vram_live_bytes, 0);
        assert_eq!(f32_out.stats.d2h_bytes, u64::from(w * h) * 16);

        let u8_out = gpu
            .rgba_f32_to_u8(w, h, &f32_out.data, &budget)
            .expect("rgba_f32_to_u8");
        assert_eq!(
            u8_out.data, rgba,
            "exact RGBA8 round-trip failed for {w}x{h}"
        );
        assert_eq!(u8_out.stats.vram_live_bytes, 0);
        assert_eq!(u8_out.stats.d2h_bytes, rgba.len() as u64);

        // RGB8 (3-channel, including non-4-byte-aligned byte lengths like 1x1=3, 17x13=663).
        let rgb = make_rgb8_pattern(w, h, w.wrapping_add(h));
        let rgb_rt = gpu
            .execute_chain_packed_u8(w, h, 3, &rgb, &[], &budget)
            .expect("rgb8 round-trip");
        assert_eq!(rgb_rt.data, rgb, "exact RGB8 round-trip failed for {w}x{h}");
        assert_eq!(rgb_rt.stats.vram_live_bytes, 0);
        assert_eq!(rgb_rt.stats.d2h_bytes, rgb.len() as u64);
    }

    // Exhaustive 0..=255 byte value check across all 4 channels.
    let mut sweep = Vec::with_capacity(256 * 4);
    for v in 0..=255u8 {
        sweep.extend_from_slice(&[v, 255 - v, v.wrapping_mul(3), v.wrapping_add(17)]);
    }
    let f = gpu.rgba_u8_to_f32(256, 1, &sweep, &budget).unwrap();
    for (v, px) in (0..=255u8).zip(&f.data) {
        assert!((px[0] - f32::from(v) / 255.0).abs() <= 1e-7);
    }
    let back = gpu.rgba_f32_to_u8(256, 1, &f.data, &budget).unwrap();
    assert_eq!(back.data, sweep);
}

#[test]
fn nan_inf_neg_zero_and_out_of_range_sanitized_to_finite_outputs() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();

    let qnan = f32::NAN;
    let neg_qnan = f32::from_bits(0xffc0_0001);
    let snan = f32::from_bits(0x7f80_0001);
    let neg_snan = f32::from_bits(0xff80_0001);
    let inputs: Vec<[f32; 4]> = vec![
        [qnan, neg_qnan, snan, neg_snan],
        [f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0],
        [-123.5, 1.0, 1.0001, 999.0],
        [0.5, 1.0 / 255.0, 254.0 / 255.0, -1e-38],
        [f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::MAX, f32::MIN],
    ];

    // 1. Direct f32 -> u8 quantization: all NaNs / negative / -0.0 -> 0; >=1.0 / +Inf -> 255.
    let q = gpu.rgba_f32_to_u8(5, 1, &inputs, &budget).unwrap();
    assert_eq!(&q.data[0..4], &[0, 0, 0, 0], "all NaNs must quantize to 0");
    assert_eq!(
        &q.data[4..8],
        &[255, 0, 0, 0],
        "+Inf->255, -Inf/-0.0/0.0->0"
    );
    assert_eq!(&q.data[8..12], &[0, 255, 255, 255]);
    assert_eq!(&q.data[12..16], &[128, 1, 254, 0]);
    assert_eq!(&q.data[16..20], &[0, 0, 255, 0]);

    // 2. Opchain (with sRGB<->linear + gain/bias + 3x3 matrix + clamp) never emits NaN or Inf.
    let params = GpuOpChainParams::default()
        .with_srgb_to_linear(true)
        .with_gain_bias([1.2, 0.9, 1.05, 1.0], [0.02, -0.01, 0.0, 0.0])
        .with_color_matrix_3x3([
            [1.1, -0.05, -0.05],
            [-0.05, 1.1, -0.05],
            [-0.05, -0.05, 1.1],
        ])
        .with_linear_to_srgb(true)
        .with_clamp([0.0; 4], [1.0; 4]);
    params.validate().unwrap();
    let op_out = gpu
        .execute_chain_rgba_f32(5, 1, &inputs, &[GpuStage::OpChain(params)], &budget)
        .unwrap();
    assert_all_finite(&op_out.data, "opchain on NaN/Inf inputs");
    for px in &op_out.data {
        for &c in px {
            assert!((0.0..=1.0).contains(&c), "expected clamped [0,1], got {c}");
        }
    }

    // 3. Separable convolution sanitizes non-finite input pixels (never poisons neighbors).
    let conv = GpuStage::separable_gaussian(1.2, BorderMode::Clamp).unwrap();
    let conv_out = gpu
        .execute_chain_rgba_f32(5, 1, &inputs, &[conv], &budget)
        .unwrap();
    assert_all_finite(&conv_out.data, "convolve on NaN/Inf inputs");

    // 4. Reject non-finite / inverted / empty parameters at API boundary.
    assert!(
        GpuOpChainParams::default()
            .with_clamp([f32::NAN; 4], [1.0; 4])
            .validate()
            .is_err()
    );
    assert!(
        GpuOpChainParams::default()
            .with_clamp([0.8; 4], [0.2; 4])
            .validate()
            .is_err()
    );
    assert!(GpuStage::separable_gaussian(f32::NAN, BorderMode::Clamp).is_err());
    assert!(GpuStage::separable_gaussian(-1.0, BorderMode::Clamp).is_err());
    assert!(GpuStage::box_blur(0, BorderMode::Clamp).is_err());
    assert!(
        GpuStage::SeparableConvolve {
            weights: vec![0.5, 0.5], // even length
            border: BorderMode::Clamp,
        }
        .validate()
        .is_err()
    );
}

#[test]
fn fused_opchain_and_separable_convolve_match_cpu_reference() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let cpu = CpuBackend::new_safe();
    let seq = SequentialExecutor;
    let budget = ResourceBudget::default();

    // Non-multiple-of-16 dimensions (73x59) exercise boundary guards in every shader!
    let (w, h) = (73u32, 59u32);
    let src_rgba8 = make_rgba8_pattern(w, h, 42);
    let mut src_f32 = vec![[0.0f32; 4]; (w * h) as usize];
    cpu.rgba_u8_to_f32(&src_rgba8, &mut src_f32);

    // Stage A: sRGB -> linear + exposure + gain/bias + 3x3 color matrix
    let pre_chain = OpChain::new()
        .push(Op::SrgbToLinear)
        .push(Op::Exposure { ev: 0.35 })
        .push(Op::Fma {
            mul: [1.05, 0.98, 1.02, 1.0],
            add: [0.01, -0.005, 0.008, 0.0],
        })
        .push(Op::ColorMatrix3x3 {
            matrix: [
                [1.12, -0.08, -0.04],
                [-0.05, 1.08, -0.03],
                [-0.02, -0.07, 1.09],
            ],
        });
    let pre_compiled = pre_chain.compile().unwrap();

    // Stage D: linear -> sRGB + clamp [0, 1]
    let post_chain = OpChain::new().push(Op::LinearToSrgb).push(Op::Clamp {
        min: [0.0; 4],
        max: [1.0; 4],
    });
    let post_compiled = post_chain.compile().unwrap();

    // CPU reference across all 3 border modes (Clamp, Reflect, Zero)!
    let full_mask = Mask::new_full((w, h), AlphaPrecision::U8, &budget).unwrap();
    for border in [BorderMode::Clamp, BorderMode::Reflect, BorderMode::Zero] {
        let mut cpu_a = src_f32.clone();
        {
            let mut v = ImageViewF32Mut::new(w, h, &mut cpu_a).unwrap();
            cpu.execute_opchain_f32(&mut v, &full_mask, &pre_compiled, &seq)
                .unwrap();
        }
        let (_, _, cpu_b) = cpu
            .execute_spatial_op_f32(
                &ImageViewF32::new(w, h, &cpu_a).unwrap(),
                &SpatialOp::SeparableGaussian { sigma: 1.4, border },
            )
            .unwrap();
        let (_, _, cpu_c) = cpu
            .execute_spatial_op_f32(
                &ImageViewF32::new(w, h, &cpu_b).unwrap(),
                &SpatialOp::BoxBlur { radius: 2, border },
            )
            .unwrap();
        let mut cpu_final = cpu_c;
        {
            let mut v = ImageViewF32Mut::new(w, h, &mut cpu_final).unwrap();
            cpu.execute_opchain_f32(&mut v, &full_mask, &post_compiled, &seq)
                .unwrap();
        }

        let mut stages = lower_compiled_opchain(&pre_compiled).unwrap();
        stages.push(GpuStage::separable_gaussian(1.4, border).unwrap());
        stages.push(GpuStage::box_blur(2, border).unwrap());
        stages.extend(lower_compiled_opchain(&post_compiled).unwrap());

        let gpu_f32 = gpu
            .execute_chain_rgba_f32(w, h, &src_f32, &stages, &budget)
            .expect("gpu fused + spatial chain");
        assert_eq!(gpu_f32.stats.vram_live_bytes, 0);
        // Single final readback despite >= 6 kernel dispatches!
        assert_eq!(gpu_f32.stats.d2h_bytes, u64::from(w * h) * 16);
        assert_eq!(gpu_f32.stats.readback_count, 1);
        assert!(gpu_f32.stats.compute_dispatches >= 6);

        let mut max_abs_f32 = 0.0f32;
        for (a, b) in cpu_final.iter().zip(&gpu_f32.data) {
            for c in 0..4 {
                max_abs_f32 = max_abs_f32.max((a[c] - b[c]).abs());
            }
        }
        assert!(
            max_abs_f32 <= 2e-5,
            "border={border:?}: GPU vs CPU f32 max_abs_err = {max_abs_f32} exceeded 2e-5"
        );

        if border == BorderMode::Clamp {
            // Also verify unfused K-stage chain + pageable vs persistent pinned ring parity!
            let mut unfused = lower_opchain_unfused(&pre_chain).unwrap();
            unfused.push(GpuStage::separable_gaussian(1.4, border).unwrap());
            unfused.push(GpuStage::box_blur(2, border).unwrap());
            unfused.extend(lower_opchain_unfused(&post_chain).unwrap());
            assert!(unfused.len() >= 8);

            let pageable = gpu
                .execute_chain_rgba8(w, h, &src_rgba8, &stages, &budget)
                .unwrap();
            let mut ring = PinnedStagingRing::new(
                &gpu,
                src_rgba8.len() as u64,
                src_rgba8.len() as u64,
                &budget,
            )
            .unwrap();
            let input = PackedU8Input {
                width: w,
                height: h,
                channels: 4,
                bytes: &src_rgba8,
            };
            let pinned_fused = gpu
                .execute_chain_packed_u8_pinned(&mut ring, input, &stages, &budget)
                .unwrap();
            let pinned_unfused = gpu
                .execute_chain_packed_u8_pinned(&mut ring, input, &unfused, &budget)
                .unwrap();
            ring.destroy();

            assert_eq!(pageable.data, pinned_fused.data);
            assert_eq!(pageable.stats.d2h_bytes, src_rgba8.len() as u64);
            assert_eq!(pinned_fused.stats.d2h_bytes, src_rgba8.len() as u64);
            assert_eq!(pinned_unfused.stats.d2h_bytes, src_rgba8.len() as u64);
            assert_eq!(pinned_unfused.stats.vram_live_bytes, 0);

            let mut cpu_u8 = vec![0u8; src_rgba8.len()];
            cpu.rgba_f32_to_u8(&cpu_final, &mut cpu_u8);
            let max_u8_diff = cpu_u8
                .iter()
                .zip(&pinned_unfused.data)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_u8_diff <= 1,
                "GPU vs CPU u8 max_diff = {max_u8_diff} exceeded 1 LSB"
            );
        }
    }
}

#[test]
fn premultiply_unpremultiply_and_affine_4x4_match_cpu() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let cpu = CpuBackend::new_safe();
    let seq = SequentialExecutor;
    let budget = ResourceBudget::default();

    let (w, h) = (19u32, 11u32);
    let mut src = Vec::with_capacity((w * h) as usize);
    for i in 0..(w * h) {
        let a = if i % 7 == 0 {
            0.0 // exact zero alpha tests unpremultiply division-by-zero protection
        } else {
            ((i % 19) as f32 + 1.0) / 20.0
        };
        src.push([
            ((i * 13) % 100) as f32 / 100.0,
            ((i * 29) % 100) as f32 / 100.0,
            ((i * 47) % 100) as f32 / 100.0,
            a,
        ]);
    }

    let chain = OpChain::new()
        .push(Op::Premul)
        .push(Op::ColorMatrix4x4 {
            matrix: [
                [0.85, 0.05, 0.0, 0.0],
                [0.0, 1.05, -0.02, 0.0],
                [0.03, 0.0, 0.92, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        })
        .push(Op::Unpremul)
        .push(Op::Clamp {
            min: [0.0; 4],
            max: [1.0; 4],
        });

    let compiled = chain.compile().unwrap();
    let full_mask = Mask::new_full((w, h), AlphaPrecision::U8, &budget).unwrap();
    let mut cpu_out = src.clone();
    {
        let mut v = ImageViewF32Mut::new(w, h, &mut cpu_out).unwrap();
        cpu.execute_opchain_f32(&mut v, &full_mask, &compiled, &seq)
            .unwrap();
    }
    let gpu_out = gpu
        .execute_opchain_f32(w, h, &src, &compiled, &budget)
        .unwrap();
    assert_all_finite(&gpu_out.data, "premul/unpremul/affine4x4");
    for (i, (a, b)) in cpu_out.iter().zip(&gpu_out.data).enumerate() {
        for c in 0..4 {
            assert!(
                (a[c] - b[c]).abs() <= 1e-5,
                "pixel {i} ch {c}: cpu={} gpu={}",
                a[c],
                b[c]
            );
        }
    }
}

#[test]
fn sparse_masked_lerp_skips_empty_tiles_and_matches_cpu_across_all_tile_tags() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();

    // Non-multiple of 64 (205 x 141 -> 4 x 3 = 12 tiles): Empty + Full + Binary + AlphaU8,
    // plus a second pass exercising AlphaU16!
    let (w, h) = (205u32, 141u32);
    let n = (w * h) as usize;
    let base: Vec<[f32; 4]> = (0..n)
        .map(|i| {
            [
                (i % 251) as f32 / 250.0,
                ((i * 3) % 251) as f32 / 250.0,
                ((i * 7) % 251) as f32 / 250.0,
                1.0,
            ]
        })
        .collect();
    let edit: Vec<[f32; 4]> = (0..n)
        .map(|i| {
            [
                1.0 - (i % 199) as f32 / 198.0,
                ((i * 5) % 199) as f32 / 198.0,
                0.25,
                0.8,
            ]
        })
        .collect();

    // 1. AlphaU8 mask with Full (1,0), full interior Binary (0,1, exercises gid.x >= 32 half == 1),
    //    partial right-edge Binary (3,1), AlphaU8 (2,2 partial bottom), 8 Empty.
    let mut b8 = MaskBuilder::new((w, h), AlphaPrecision::U8, &budget).unwrap();
    b8.set_full(1, 0);
    let mut bits = BinaryTile::EMPTY;
    for (k, row) in bits.rows.iter_mut().enumerate() {
        *row = 0xA5A5_5A5A_F0F0_0F0Fu64.rotate_left((k % 13) as u32);
    }
    b8.set_binary(0, 1, bits).unwrap();
    b8.set_binary(3, 1, bits).unwrap();
    let mut alpha8 = [0u8; MASK_TILE_PIXELS];
    for (idx, a) in alpha8.iter_mut().enumerate() {
        *a = ((idx * 37 + 11) % 256) as u8;
    }
    b8.set_alpha_u8(2, 2, alpha8).unwrap();
    let mask_u8 = b8.build(&budget).unwrap();

    let mut cpu_u8_masked = base.clone();
    {
        let mut dst_view = ImageViewF32Mut::new(w, h, &mut cpu_u8_masked).unwrap();
        apply_masked_fn(&mut dst_view, &mask_u8, |ctx, out| {
            let start = (ctx.y as usize) * (w as usize) + (ctx.x_start as usize);
            out.copy_from_slice(&edit[start..start + out.len()]);
        })
        .unwrap();
    }

    let (gpu_out, sparse) = gpu
        .execute_masked_lerp_f32(w, h, &base, &edit, &mask_u8, &budget)
        .unwrap();
    assert_eq!(sparse.total_tiles, 12);
    assert_eq!(sparse.active_tiles_dispatched, 4);
    assert_eq!(sparse.empty_tiles_skipped, 8);
    assert_eq!(sparse.transfer.compute_dispatches, 1);
    assert_eq!(sparse.transfer.vram_live_bytes, 0);
    assert_eq!(sparse.transfer.readback_count, 1);
    assert_eq!(sparse.transfer.d2h_bytes, (n * 16) as u64);

    for (i, (a, b)) in cpu_u8_masked.iter().zip(&gpu_out).enumerate() {
        for c in 0..4 {
            assert!(
                (a[c] - b[c]).abs() <= 1e-6,
                "u8-mask pixel {i} ch {c}: cpu={} gpu={}",
                a[c],
                b[c]
            );
        }
    }

    // 2. AlphaU16 mask on partial corner tile (3, 2).
    let mut b16 = MaskBuilder::new((w, h), AlphaPrecision::U16, &budget).unwrap();
    let mut alpha16 = [0u16; MASK_TILE_PIXELS];
    for (idx, a) in alpha16.iter_mut().enumerate() {
        *a = ((idx * 257 + 19) % 65_536) as u16;
    }
    b16.set_alpha_u16(3, 2, alpha16).unwrap();
    let mask_u16 = b16.build(&budget).unwrap();
    let mut cpu_u16_masked = base.clone();
    {
        let mut dst_view = ImageViewF32Mut::new(w, h, &mut cpu_u16_masked).unwrap();
        apply_masked_fn(&mut dst_view, &mask_u16, |ctx, out| {
            let start = (ctx.y as usize) * (w as usize) + (ctx.x_start as usize);
            out.copy_from_slice(&edit[start..start + out.len()]);
        })
        .unwrap();
    }
    let (gpu_u16, sparse16) = gpu
        .execute_masked_lerp_f32(w, h, &base, &edit, &mask_u16, &budget)
        .unwrap();
    assert_eq!(sparse16.active_tiles_dispatched, 1);
    assert_eq!(sparse16.empty_tiles_skipped, 11);
    for (i, (a, b)) in cpu_u16_masked.iter().zip(&gpu_u16).enumerate() {
        for c in 0..4 {
            assert!(
                (a[c] - b[c]).abs() <= 1e-6,
                "u16-mask pixel {i} ch {c}: cpu={} gpu={}",
                a[c],
                b[c]
            );
        }
    }

    // 3. All-empty mask dispatches ZERO compute passes and preserves base bit-exactly.
    let empty_mask = Mask::new_empty((w, h), AlphaPrecision::U8, &budget).unwrap();
    let (empty_out, empty_stats) = gpu
        .execute_masked_lerp_f32(w, h, &base, &edit, &empty_mask, &budget)
        .unwrap();
    assert_eq!(empty_stats.active_tiles_dispatched, 0);
    assert_eq!(empty_stats.empty_tiles_skipped, 12);
    assert_eq!(empty_stats.transfer.compute_dispatches, 0);
    assert_eq!(empty_out, base);

    // 4. MaskedLerp stage embedded inside a multi-op GPU-resident chain (0 intermediate readbacks!).
    let chain_with_mask = vec![
        GpuStage::OpChain(GpuOpChainParams::gain_bias(
            [0.5, 1.3, 0.7, 1.0],
            [0.1, 0.0, 0.05, 0.0],
        )),
        GpuStage::MaskedLerp { mask: mask_u8 },
    ];
    let chained = gpu
        .execute_chain_rgba_f32(w, h, &base, &chain_with_mask, &budget)
        .unwrap();
    assert_eq!(chained.stats.d2h_bytes, (n * 16) as u64);
    assert_eq!(chained.stats.vram_live_bytes, 0);
    // Tile (0,0) is Empty -> pixel (0,0) must equal base[0] bit-exactly.
    assert_eq!(chained.data[0], base[0]);
    // Tile (1,0) is Full -> pixel (64,0) must equal gain_bias(base[64]).
    let exp64 = [
        base[64][0] * 0.5 + 0.1,
        base[64][1] * 1.3,
        base[64][2] * 0.7 + 0.05,
        base[64][3],
    ];
    for (c, &e) in exp64.iter().enumerate() {
        assert!((chained.data[64][c] - e).abs() <= 1e-6);
    }
}

#[test]
fn three_number_timing_and_k_stage_resident_chain_zero_silent_readbacks() {
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let budget = ResourceBudget::default();

    let (w, h) = (256u32, 256u32);
    let src_rgb8 = make_rgb8_pattern(w, h, 99);
    let dst_bytes = src_rgb8.len() as u64;

    // 6-op GPU-resident chain (K = 6 >= 4): SrgbToLinear, Exposure, Fma, ColorMatrix3x3,
    // LinearToSrgb, Clamp — matching libimg-bench's standard photo edit opchain.
    let chain = OpChain::new()
        .push(Op::SrgbToLinear)
        .push(Op::Exposure { ev: 0.25 })
        .push(Op::Fma {
            mul: [1.08, 1.0, 0.94, 1.0],
            add: [0.01, 0.0, 0.005, 0.0],
        })
        .push(Op::ColorMatrix3x3 {
            matrix: [
                [1.10, -0.06, -0.04],
                [-0.04, 1.08, -0.04],
                [-0.03, -0.05, 1.08],
            ],
        })
        .push(Op::LinearToSrgb)
        .push(Op::Clamp {
            min: [0.0; 4],
            max: [1.0; 4],
        });

    let compiled = chain.compile().unwrap();
    let kernel_stages = lower_compiled_opchain(&compiled).unwrap();
    let chain_stages = lower_opchain_unfused(&chain).unwrap();

    let report = gpu
        .measure_three_number_timing(&GpuBenchmarkRequest {
            width: w,
            height: h,
            channels: 3,
            src_u8: &src_rgb8,
            kernel_stages: &kernel_stages,
            chain_stages: &chain_stages,
            frame_lag: DEFAULT_GPU_FRAME_LAG,
            budget: &budget,
        })
        .expect("3-number timing benchmark");

    assert!(report.timing.t_cold_init_ns > 0);
    assert!(report.timing.t_kernel_pipelined_ns > 0);
    assert!(report.timing.t_e2e_host_pageable_ns > 0);
    assert!(report.timing.t_e2e_host_pinned_ns > 0);
    let t_chain = report.timing.t_chain_k_ns.expect("t_chain_k_ns populated");
    assert!(t_chain > 0);
    assert!(
        report.chain_k >= 4,
        "expected K >= 4, got {}",
        report.chain_k
    );

    // Unified-shared populated iff adapter reports unified_memory (never fabricated on discrete/CPU).
    assert_eq!(
        report.timing.t_e2e_unified_shared_ns.is_some(),
        report.adapter.unified_memory
    );

    // Strict transfer & VRAM invariants: zero silent readbacks, zero leaked bytes!
    assert_eq!(report.transfer.vram_live_bytes, 0, "VRAM leak detected");
    assert!(report.transfer.vram_peak_bytes >= dst_bytes);
    assert!(report.transfer.h2d_bytes >= dst_bytes);
    assert!(report.transfer.d2h_bytes > 0);
    assert!(
        report.transfer.d2h_bytes <= dst_bytes,
        "silent readback detected: d2h_bytes={} > dst_bytes={}",
        report.transfer.d2h_bytes,
        dst_bytes
    );
    assert_eq!(report.output_u8.len(), src_rgb8.len());

    // Matches fused pageable output within 1 LSB.
    let ref_out = gpu
        .execute_chain_packed_u8(w, h, 3, &src_rgb8, &kernel_stages, &budget)
        .unwrap();
    let max_diff = report
        .output_u8
        .iter()
        .zip(&ref_out.data)
        .map(|(&a, &b): (&u8, &u8)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(max_diff <= 1, "chained vs fused max_diff = {max_diff}");
}

#[test]
fn budget_enforcement_and_loud_no_adapter_failure() {
    // 1. Selecting an empty or unavailable backend must fail loudly with UnsupportedFeature
    // — NEVER synthesize fake timings.
    let none_cfg = WgpuConfig {
        backends: GpuBackendSelection::None,
        allow_fallback_adapter: true,
        enable_timestamp_query: false,
        enable_mappable_primary_buffers: false,
    };
    assert!(matches!(
        probe_adapter(none_cfg).expect_err("GpuBackendSelection::None must fail loudly"),
        ImgError::UnsupportedFeature { .. }
    ));
    assert!(matches!(
        WgpuBackend::with_config(none_cfg).expect_err("WgpuBackend(None) must fail loudly"),
        ImgError::UnsupportedFeature { .. }
    ));
    #[cfg(target_os = "linux")]
    {
        let cfg = WgpuConfig {
            backends: GpuBackendSelection::Dx12,
            allow_fallback_adapter: false,
            enable_timestamp_query: false,
            enable_mappable_primary_buffers: false,
        };
        let err = probe_adapter(cfg).expect_err("DX12 on Linux must fail loudly");
        assert!(
            matches!(err, ImgError::UnsupportedFeature { .. }),
            "got {err:?}"
        );
        let err2 =
            WgpuBackend::with_config(cfg).expect_err("WgpuBackend without adapter must fail");
        assert!(
            matches!(err2, ImgError::UnsupportedFeature { .. }),
            "got {err2:?}"
        );
    }

    // 2. Strict ResourceBudget enforcement rejects oversized allocations before device OOM.
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let tiny_budget = ResourceBudget {
        max_live_bytes: 4096,
        ..ResourceBudget::default()
    };
    let rgba = make_rgba8_pattern(64, 64, 1); // 64*64*16 = 65536 > 4096
    let err = gpu
        .rgba_u8_to_f32(64, 64, &rgba, &tiny_budget)
        .expect_err("must reject exceeding max_live_bytes");
    assert!(
        matches!(
            err,
            ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            }
        ),
        "expected LiveBytes BudgetExceeded, got {err:?}"
    );

    // 2b. Mask built under a generous budget and executed under a tighter `max_live_bytes` rejects
    //     during slab pre-check before allocating/uploading the 4 KiB U8 alpha slab.
    let mut mb = MaskBuilder::new((2, 2), AlphaPrecision::U8, &ResourceBudget::default()).unwrap();
    mb.set_alpha_u8(0, 0, [128u8; MASK_TILE_PIXELS]).unwrap();
    let loose_mask = mb.build(&ResourceBudget::default()).unwrap();
    let mask_err = gpu
        .execute_masked_lerp_f32(
            2,
            2,
            &[[0.0; 4]; 4],
            &[[1.0; 4]; 4],
            &loose_mask,
            &ResourceBudget {
                max_live_bytes: 1024,
                ..ResourceBudget::default()
            },
        )
        .expect_err("must reject 4 KiB mask alpha slab under 1 KiB live budget");
    assert!(
        matches!(
            mask_err,
            ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            }
        ),
        "expected LiveBytes BudgetExceeded for mask slab, got {mask_err:?}"
    );

    // 3. Cross-backend PinnedStagingRing misuse fails cleanly with ImgError (no panic).
    let gpu2 = WgpuBackend::new().expect("second wgpu backend");
    let mut foreign_ring =
        PinnedStagingRing::new(&gpu2, 64, 64, &ResourceBudget::default()).unwrap();
    let small = make_rgba8_pattern(2, 2, 7);
    let cross_err = gpu
        .execute_chain_packed_u8_pinned(
            &mut foreign_ring,
            PackedU8Input {
                width: 2,
                height: 2,
                channels: 4,
                bytes: &small,
            },
            &[],
            &ResourceBudget::default(),
        )
        .expect_err("foreign PinnedStagingRing must be rejected");
    assert!(matches!(cross_err, ImgError::UnsupportedFeature { .. }));
    foreign_ring.destroy();
}

#[test]
fn concurrent_probe_init_and_outliving_ring_drop_are_safe() {
    // Regression test for concurrent Vulkan loader lifecycle calls
    // (vkEnumeratePhysicalDevices / vkCreateDevice / vkGetDeviceProcAddr /
    // vkDestroyDevice / vkDestroyInstance), including a PinnedStagingRing
    // that outlives its owning WgpuBackend.
    let barrier = std::sync::Barrier::new(6);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..4 {
                    let info = probe_default_adapter().unwrap();
                    assert!(!info.adapter.is_empty());
                }
            });
        }
        for tid in 0..3u32 {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                let budget = ResourceBudget::default();
                let gpu = WgpuBackend::new().unwrap();
                let mut ring = PinnedStagingRing::new(&gpu, 64, 64, &budget).unwrap();
                let px = make_rgba8_pattern(2, 2, tid + 100);
                let out = gpu
                    .execute_chain_packed_u8_pinned(
                        &mut ring,
                        PackedU8Input {
                            width: 2,
                            height: 2,
                            channels: 4,
                            bytes: &px,
                        },
                        &[],
                        &budget,
                    )
                    .unwrap();
                assert_eq!(out.data, px);
                // Drop backend before ring so the ring holds the final device lease.
                drop(gpu);
                ring.destroy();
            });
        }
    });
}
