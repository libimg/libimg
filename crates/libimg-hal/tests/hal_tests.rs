use libimg_core::ResourceBudget;
use libimg_hal::{
    CpuBackend, CpuCapabilities, PartialBinaryDispatchMode, SequentialExecutor, TileKernelConfig,
};
use libimg_ir::{
    AlphaPrecision, AlphaSlabVec, BinaryTile, ImageViewF32Mut, MASK_TILE_PIXELS, Mask, Op, OpChain,
    TileTag, apply_masked_fn,
};

#[test]
fn cpu_four_path_sparse_kernel_and_binary_crossover_parity() {
    let budget = ResourceBudget::default();
    // 137 x 95 -> 3 x 2 = 6 tiles covering edge clipping + all 4 TileStates:
    // (0,0)=Empty, (1,0)=Full, (2,0)=PartialBinary (coherent + dithered rows),
    // (0,1)=PartialAlpha (zero row, max row, fringe row), (1,1)=Empty, (2,1)=Full edge tile.
    let dims = (137, 95);

    let mut bin_tile = BinaryTile::EMPTY;
    // Coherent rows 0..4 (1 contiguous run of 4 px within valid_w = 9 -> <= 8 transitions)
    for row in bin_tile.rows.iter_mut().take(4) {
        *row = 0x000F;
    }
    // Dithered checkerboard row 5 (0x5555... & 0x1FF = 0b1_0101_0101 -> 8 transitions;
    // let's make PartialBinary tile at (1, 0) or use transition_cutoff = 4 so 0x155 triggers branchless!)
    bin_tile.rows[5] = 0x5555_5555_5555_5555;

    let mut alpha_tile = [0u8; MASK_TILE_PIXELS];
    // row 0: all zero -> skipped
    // row 1: all 255 -> full fast path
    alpha_tile[64..128].fill(u8::MAX);
    // row 2: fringe gradient -> fma lerp
    for x in 0..64 {
        alpha_tile[128 + x] = (x * 4) as u8;
    }

    let tags = vec![
        TileTag::EMPTY,
        TileTag::FULL,
        TileTag::partial_binary(0).unwrap(),
        TileTag::partial_alpha(0).unwrap(),
        TileTag::EMPTY,
        TileTag::FULL,
    ];
    let mask = Mask::from_parts(
        dims,
        tags,
        vec![bin_tile],
        AlphaSlabVec::U8(vec![alpha_tile]),
        &budget,
    )
    .unwrap();

    let chain = OpChain::new()
        .push(Op::Exposure { ev: 1.0 })
        .push(Op::Add {
            value: [0.1, -0.05, 0.02, 0.0],
        })
        .push(Op::Clamp {
            min: [0.0; 4],
            max: [1.0; 4],
        })
        .compile()
        .unwrap();

    let mut buf_auto = vec![[0.25f32, 0.5, 0.75, 1.0]; (137 * 95) as usize];
    let mut buf_coh = buf_auto.clone();
    let mut buf_brl = buf_auto.clone();

    let exec = SequentialExecutor::new();
    let caps = CpuCapabilities::detect();

    let backend_auto = CpuBackend::with_config(
        caps,
        TileKernelConfig {
            transition_cutoff: 4,
            binary_dispatch: PartialBinaryDispatchMode::Auto,
        },
    );
    let backend_coh = CpuBackend::with_config(
        CpuCapabilities::scalar(),
        TileKernelConfig {
            transition_cutoff: 4,
            binary_dispatch: PartialBinaryDispatchMode::ForceCoherentRuns,
        },
    );
    let backend_brl = CpuBackend::with_config(
        caps,
        TileKernelConfig {
            transition_cutoff: 4,
            binary_dispatch: PartialBinaryDispatchMode::ForceBranchlessSelect,
        },
    );

    let stats_auto = backend_auto
        .execute_opchain_f32(
            &mut ImageViewF32Mut::new(137, 95, &mut buf_auto).unwrap(),
            &mask,
            &chain,
            &exec,
        )
        .unwrap();
    let stats_coh = backend_coh
        .execute_opchain_f32(
            &mut ImageViewF32Mut::new(137, 95, &mut buf_coh).unwrap(),
            &mask,
            &chain,
            &exec,
        )
        .unwrap();
    let stats_brl = backend_brl
        .execute_opchain_f32(
            &mut ImageViewF32Mut::new(137, 95, &mut buf_brl).unwrap(),
            &mask,
            &chain,
            &exec,
        )
        .unwrap();

    // Bit-exact parity across Auto, ForceCoherentRuns, and ForceBranchlessSelect!
    assert_eq!(buf_auto, buf_coh);
    assert_eq!(buf_auto, buf_brl);

    assert_eq!(stats_auto.tiles_empty_skipped, 2);
    assert_eq!(stats_auto.tiles_full, 2);
    assert_eq!(stats_auto.tiles_partial_binary, 1);
    assert_eq!(stats_auto.tiles_partial_alpha, 1);
    assert_eq!(stats_auto.partial_binary_coherent_rows, 4);
    assert_eq!(stats_auto.partial_binary_branchless_rows, 1);
    assert_eq!(stats_auto.partial_alpha_full_rows, 1);
    assert_eq!(stats_auto.partial_alpha_fringe_rows, 1);
    assert_eq!(stats_auto.partial_alpha_zero_rows, 29);

    assert_eq!(stats_coh.partial_binary_branchless_rows, 0);
    assert_eq!(stats_brl.partial_binary_coherent_rows, 0);

    // Check Empty tile (0, 0) untouched.
    assert_eq!(buf_auto[0], [0.25, 0.5, 0.75, 1.0]);
    // Check PartialAlpha row 2 exact endpoints: x=0 (alpha=0 -> orig), x=32 (alpha=128/255).
    let row2_start = 66 * 137;
    assert_eq!(buf_auto[row2_start], [0.25, 0.5, 0.75, 1.0]);
    let expected_full = chain.eval_pixel(32, 66, [0.25, 0.5, 0.75, 1.0]);
    let a = 128.0 / 255.0f32;
    let expected_blend = a.mul_add(expected_full[0] - 0.25, 0.25);
    assert!((buf_auto[row2_start + 32][0] - expected_blend).abs() < 1e-6);
}

#[test]
fn hal_span_fn_matches_ir_apply_masked_fn() {
    let budget = ResourceBudget::default();
    let dims = (128, 128);
    let mut builder = libimg_ir::MaskBuilder::new(dims, AlphaPrecision::U8, &budget).unwrap();
    builder.set_full(1, 0);
    builder.set_pixel_alpha_u16(10, 80, 32768).unwrap();
    let mask = builder.build(&budget).unwrap();

    let mut buf_hal = vec![[0.4f32, 0.3, 0.2, 1.0]; 128 * 128];
    let mut buf_ir = buf_hal.clone();

    let backend = CpuBackend::new();
    let exec = SequentialExecutor::new();
    backend
        .execute_span_fn_f32(
            &mut ImageViewF32Mut::new(128, 128, &mut buf_hal).unwrap(),
            &mask,
            &|ctx, span| {
                for (i, px) in span.iter_mut().enumerate() {
                    px[0] += ((ctx.x_start + i as u32) as f32) * 0.001;
                }
            },
            &exec,
        )
        .unwrap();

    apply_masked_fn(
        &mut ImageViewF32Mut::new(128, 128, &mut buf_ir).unwrap(),
        &mask,
        |ctx, span| {
            for (i, px) in span.iter_mut().enumerate() {
                px[0] += ((ctx.x_start + i as u32) as f32) * 0.001;
            }
        },
    )
    .unwrap();

    assert_eq!(buf_hal, buf_ir);
}

#[cfg(feature = "parallel")]
#[test]
fn rayon_executor_matches_sequential_executor() {
    use libimg_hal::{RayonExecutor, TileExecutor};
    use libimg_ir::{RectU32, from_rect};

    assert!(RayonExecutor::new(0).is_err());

    let budget = ResourceBudget::default();
    let dims = (256, 256);
    let mask = from_rect(
        dims,
        RectU32::new(32, 32, 180, 190).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let chain = OpChain::new()
        .push(Op::Exposure { ev: 0.5 })
        .push(Op::Gamma { gamma: [1.1; 4] })
        .compile()
        .unwrap();

    let mut seq_buf = vec![[0.3f32, 0.4, 0.5, 1.0]; 256 * 256];
    let mut par_buf = seq_buf.clone();

    let backend = CpuBackend::new();
    let seq = SequentialExecutor::new();
    let par = RayonExecutor::new(4).unwrap();
    assert_eq!(par.max_workers(), 4);

    let s1 = backend
        .execute_opchain_f32(
            &mut ImageViewF32Mut::new(256, 256, &mut seq_buf).unwrap(),
            &mask,
            &chain,
            &seq,
        )
        .unwrap();
    let s2 = backend
        .execute_opchain_f32(
            &mut ImageViewF32Mut::new(256, 256, &mut par_buf).unwrap(),
            &mask,
            &chain,
            &par,
        )
        .unwrap();

    assert_eq!(seq_buf, par_buf);
    assert_eq!(s1, s2);
}

#[test]
fn standalone_tile_buffer_works_for_nonzero_tile_coords() {
    let budget = ResourceBudget::default();
    let mask = libimg_ir::from_rect(
        (256, 256),
        libimg_ir::RectU32::new(128, 64, 64, 64).unwrap(), // tile (2, 1)
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let chain = OpChain::new()
        .push(Op::Add {
            value: [0.25, 0.0, 0.0, 0.0],
        })
        .compile()
        .unwrap();

    let mut tile_buf = vec![[0.5f32, 0.25, 0.25, 1.0]; 64 * 64];
    let backend = CpuBackend::new();
    let stats = backend
        .process_standalone_tile(2, 1, &mask, &chain, &mut tile_buf, 64)
        .unwrap();
    assert_eq!(stats.tiles_full, 1);
    assert_eq!(stats.pixels_evaluated, 4096);
    assert!((tile_buf[0][0] - 0.75).abs() < 1e-6);
}

#[test]
fn hal_delegates_op_spatial_and_porter_duff_to_libimg_ops() {
    let budget = ResourceBudget::default();
    let mask = libimg_ir::from_rect(
        (8, 8),
        libimg_ir::RectU32::new(2, 2, 4, 4).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let backend = CpuBackend::new();
    let seq = SequentialExecutor::new();

    let mut pixels = vec![[0.25f32, 0.5, 0.75, 1.0]; 64];
    backend
        .execute_op_f32(
            &mut ImageViewF32Mut::new(8, 8, &mut pixels).unwrap(),
            &mask,
            &Op::Invert,
            &seq,
        )
        .unwrap();
    assert_eq!(pixels[0], [0.25, 0.5, 0.75, 1.0]);
    assert_eq!(pixels[2 * 8 + 2], [0.75, 0.5, 0.25, 1.0]);

    let src = vec![[0.5f32, 0.0, 0.0, 0.5]; 64];
    let mut dst = vec![[0.0f32, 0.5, 0.0, 0.5]; 64];
    backend
        .execute_porter_duff_f32(
            &mut ImageViewF32Mut::new(8, 8, &mut dst).unwrap(),
            &libimg_ir::ImageViewF32::new(8, 8, &src).unwrap(),
            &mask,
            libimg_ops::PorterDuff::Over,
            &seq,
        )
        .unwrap();
    assert_eq!(dst[0], [0.0, 0.5, 0.0, 0.5]);
    assert_eq!(dst[2 * 8 + 2], [0.5, 0.25, 0.0, 0.75]);

    let (rw, rh, resized) = backend
        .execute_spatial_op_f32(
            &libimg_ir::ImageViewF32::new(8, 8, &src).unwrap(),
            &libimg_ops::SpatialOp::BilinearResize {
                dst_width: 4,
                dst_height: 4,
                border: libimg_ops::BorderMode::Clamp,
            },
        )
        .unwrap();
    assert_eq!((rw, rh), (4, 4));
    assert_eq!(resized.len(), 16);
}

#[test]
fn safe_vs_simd_backend_parity_across_conversions_masks_opchains_and_blurs() {
    let safe = CpuBackend::new_safe();
    let simd = CpuBackend::new_simd();
    assert!(!safe.simd_enabled());
    assert_eq!(simd.simd_enabled(), CpuBackend::simd_compiled());
    assert!(!simd.with_simd_enabled(false).simd_enabled());
    assert_eq!(
        safe.with_simd_enabled(true).simd_enabled(),
        CpuBackend::simd_compiled()
    );

    // Odd/prime image dimensions (133 x 131) spanning 3x3 tiles with boundary tails.
    let (w, h) = (133u32, 131u32);
    let px_count = (w * h) as usize;
    let rgba_bytes: Vec<u8> = (0..px_count * 4)
        .map(|i| ((i.wrapping_mul(73).wrapping_add(19)) & 0xFF) as u8)
        .collect();
    let rgb_bytes: Vec<u8> = (0..px_count * 3)
        .map(|i| ((i.wrapping_mul(41).wrapping_add(7)) & 0xFF) as u8)
        .collect();

    let mut f_safe = vec![[0.0f32; 4]; px_count];
    let mut f_simd = vec![[0.0f32; 4]; px_count];
    safe.rgba_u8_to_f32(&rgba_bytes, &mut f_safe);
    simd.rgba_u8_to_f32(&rgba_bytes, &mut f_simd);
    for (a, b) in f_safe.iter().zip(f_simd.iter()) {
        for c in 0..4 {
            assert!((a[c] - b[c]).abs() <= 1e-6);
        }
    }
    let mut rt_safe = vec![0u8; px_count * 4];
    let mut rt_simd = vec![0u8; px_count * 4];
    safe.rgba_f32_to_u8(&f_safe, &mut rt_safe);
    simd.rgba_f32_to_u8(&f_simd, &mut rt_simd);
    assert_eq!(rt_safe, rgba_bytes);
    assert_eq!(rt_simd, rgba_bytes);

    let mut rf_safe = vec![[0.0f32; 4]; px_count];
    let mut rf_simd = vec![[0.0f32; 4]; px_count];
    safe.rgb_u8_to_rgba_f32(&rgb_bytes, &mut rf_safe);
    simd.rgb_u8_to_rgba_f32(&rgb_bytes, &mut rf_simd);
    let mut rgb_rt = vec![0u8; px_count * 3];
    simd.rgba_f32_to_rgb_u8(&rf_simd, &mut rgb_rt);
    assert_eq!(rgb_rt, rgb_bytes);

    // Mixed 4-state mask (Empty, Full, coherent & dithered PartialBinary, PartialAlpha with 0/255/fringe rows).
    let budget = ResourceBudget::default();
    let mut mb = libimg_ir::MaskBuilder::new((w, h), AlphaPrecision::U8, &budget).unwrap();
    mb.set_full(0, 0);
    mb.set_empty(1, 0);
    let mut bin = libimg_ir::mask::BinaryTile::new_empty();
    bin.rows[0] = u64::MAX;
    bin.rows[1] = 0x0000_FFFF_0000_00FF;
    bin.rows[2] = 0x5555_5555_5555_5555;
    mb.set_binary(2, 0, bin).unwrap();
    let mut alpha = [0u8; 4096];
    alpha[64..128].fill(255);
    for x in 0..64 {
        alpha[128 + x] = match x % 5 {
            0 => 0,
            1 => 255,
            _ => (x as u8).wrapping_mul(4),
        };
    }
    mb.set_alpha_u8(0, 1, alpha).unwrap();
    mb.set_alpha_u8(2, 2, alpha).unwrap();
    // Entire row ty=1? Keep (1,1) and (2,1) Full too; make all of row 1 Full in a second mask test.
    let mixed_mask = mb.build(&budget).unwrap();
    let full_mask = libimg_ir::Mask::new_full((w, h), AlphaPrecision::U8, &budget).unwrap();

    let chains = [
        // Pure DiagFma chain
        OpChain::new()
            .push(Op::Exposure { ev: 0.3 })
            .push(Op::Fma {
                mul: [0.95, 1.02, 0.98, 1.0],
                add: [0.02, -0.01, 0.01, 0.0],
            })
            .compile()
            .unwrap(),
        // Pure 3x3 RGB matrix (alpha preserved)
        OpChain::new()
            .push(Op::ColorMatrix3x3 {
                matrix: [
                    [1.1, -0.05, -0.05],
                    [-0.02, 1.06, -0.04],
                    [0.0, -0.08, 1.08],
                ],
            })
            .compile()
            .unwrap(),
        // Full 6-op fused Affine4x4 + Clamp + coordinate-dependent Dither
        OpChain::new()
            .push(Op::Exposure { ev: 0.2 })
            .push(Op::WhiteBalance {
                scales: [1.04, 1.0, 0.96],
            })
            .push(Op::ColorMatrix3x3 {
                matrix: [[1.02, -0.01, 0.0], [0.0, 1.01, -0.01], [-0.01, 0.0, 1.03]],
            })
            .push(Op::Add {
                value: [0.01, -0.005, 0.005, 0.0],
            })
            .push(Op::Clamp {
                min: [0.0; 4],
                max: [1.0; 4],
            })
            .push(Op::Dither {
                levels: 256,
                seed: 7,
            })
            .compile()
            .unwrap(),
    ];

    let seq = SequentialExecutor::new();
    for mask in [&mixed_mask, &full_mask] {
        for chain in &chains {
            let mut a = f_safe.clone();
            let mut b = f_safe.clone();
            let st_a = safe
                .execute_opchain_f32(
                    &mut ImageViewF32Mut::new(w, h, &mut a).unwrap(),
                    mask,
                    chain,
                    &seq,
                )
                .unwrap();
            let st_b = simd
                .execute_opchain_f32(
                    &mut ImageViewF32Mut::new(w, h, &mut b).unwrap(),
                    mask,
                    chain,
                    &seq,
                )
                .unwrap();
            assert_eq!(st_a, st_b);
            for (pa, pb) in a.iter().zip(b.iter()) {
                for c in 0..4 {
                    assert!(
                        (pa[c] - pb[c]).abs() <= 2e-6,
                        "diff={}",
                        (pa[c] - pb[c]).abs()
                    );
                }
            }
        }
    }

    // Separable Gaussian and BoxBlur parity (Clamp) across odd dimensions.
    let src_view = libimg_ir::ImageViewF32::new(w, h, &f_safe).unwrap();
    for sop in [
        libimg_ops::SpatialOp::SeparableGaussian {
            sigma: 1.8,
            border: libimg_ops::BorderMode::Clamp,
        },
        libimg_ops::SpatialOp::BoxBlur {
            radius: 3,
            border: libimg_ops::BorderMode::Clamp,
        },
    ] {
        let (wa, ha, out_a) = safe.execute_spatial_op_f32(&src_view, &sop).unwrap();
        let (wb, hb, out_b) = simd.execute_spatial_op_f32(&src_view, &sop).unwrap();
        assert_eq!((wa, ha), (wb, hb));
        for (pa, pb) in out_a.iter().zip(out_b.iter()) {
            for c in 0..4 {
                assert!((pa[c] - pb[c]).abs() <= 2e-6);
            }
        }
        #[cfg(feature = "parallel")]
        {
            let par = libimg_hal::RayonExecutor::new(4).unwrap();
            let (_, _, out_par) = simd
                .execute_spatial_op_f32_with(&src_view, &sop, &par)
                .unwrap();
            assert_eq!(out_b, out_par);
        }
    }

    // Ultra-wide `w x 1` strip with `BoxBlur { radius: 512, border: Clamp }` (`taps = 1025 > 129`)
    // clamps ring allocation to `ring_rows = taps.min(sh) = 1` row (zero 1025x amplification) and
    // keeps safe/SIMD outputs within 1e-6.
    let strip_w = 257u32;
    let strip_src: Vec<[f32; 4]> = (0..strip_w as usize)
        .map(|x| {
            let t = (x as f32) / (strip_w as f32);
            [t, 1.0 - t, 0.5 * t, 1.0]
        })
        .collect();
    let strip_view = libimg_ir::ImageViewF32::new(strip_w, 1, &strip_src).unwrap();
    let big_box = libimg_ops::SpatialOp::BoxBlur {
        radius: 512,
        border: libimg_ops::BorderMode::Clamp,
    };
    assert_eq!(
        safe.spatial_op_scratch_bytes(65_536, 1, &big_box, 1)
            .unwrap(),
        65_536 * 16
    );
    assert_eq!(
        simd.spatial_op_scratch_bytes(65_536, 1, &big_box, 8)
            .unwrap(),
        65_536 * 16
    );
    let (_, _, strip_a) = safe.execute_spatial_op_f32(&strip_view, &big_box).unwrap();
    let (_, _, strip_b) = simd.execute_spatial_op_f32(&strip_view, &big_box).unwrap();
    let inv_taps_f64 = 1.0f64 / 1025.0f64;
    for (x, (pa, pb)) in strip_a.iter().zip(strip_b.iter()).enumerate() {
        let mut exact = [0.0f64; 4];
        for dx in -512isize..=512 {
            let sx = ((x as isize) + dx).clamp(0, (strip_w as isize) - 1) as usize;
            for c in 0..4 {
                exact[c] += f64::from(strip_src[sx][c]) * inv_taps_f64;
            }
        }
        for c in 0..4 {
            let ex = exact[c] as f32;
            // 1025-tap horizontal + 1025-tap vertical accumulation in f32 stays within 1.5e-5 of
            // exact f64 and within 1e-5 between safe and symmetric-folded FMA SIMD.
            assert!(
                (pa[c] - ex).abs() <= 1.5e-5 && (pb[c] - ex).abs() <= 1.5e-5,
                "x={x} c={c} safe={} simd={} exact={ex}",
                pa[c],
                pb[c]
            );
            assert!(
                (pa[c] - pb[c]).abs() <= 1e-5,
                "x={x} c={c} safe={} simd={}",
                pa[c],
                pb[c]
            );
        }
    }

    // Direct `process_standalone_tile` on an identity chain with `±Inf` pixels in a `PartialAlpha`
    // fringe row preserves `±Inf` bit-for-bit (never `Inf - Inf = NaN`), and `-0.0` alpha sign is
    // preserved across single-op RGB transforms (`Exposure`, `WhiteBalance`, `Invert`).
    let empty_compiled = OpChain::new().compile().unwrap();
    let mut alpha_tile = [128u8; 4096];
    alpha_tile[0] = 0;
    alpha_tile[1] = 255;
    let fringe_mask = Mask::from_parts(
        (4, 4),
        vec![TileTag::partial_alpha(0).unwrap()],
        Vec::new(),
        AlphaSlabVec::U8(vec![alpha_tile]),
        &budget,
    )
    .unwrap();
    let inf_init = vec![[f32::INFINITY, f32::NEG_INFINITY, 0.5, -0.0]; 16];
    let mut tile_safe = inf_init.clone();
    let mut tile_simd = inf_init.clone();
    safe.process_standalone_tile(0, 0, &fringe_mask, &empty_compiled, &mut tile_safe, 4)
        .unwrap();
    simd.process_standalone_tile(0, 0, &fringe_mask, &empty_compiled, &mut tile_simd, 4)
        .unwrap();
    for (pa, pb) in tile_safe.iter().zip(tile_simd.iter()) {
        for c in 0..4 {
            assert_eq!(pa[c].to_bits(), pb[c].to_bits());
        }
    }

    let neg_zero_mask = Mask::new_full((9, 1), AlphaPrecision::U8, &budget).unwrap();
    for single_op in [
        Op::Exposure { ev: 0.5 },
        Op::WhiteBalance {
            scales: [1.1, 1.0, 0.9],
        },
        Op::Invert,
        Op::Mul {
            value: [0.5, 1.5, 2.0, 1.0],
        },
    ] {
        let mut s_buf = vec![[0.25f32, 0.5, 0.75, -0.0]; 9];
        let mut v_buf = s_buf.clone();
        let mut sv = ImageViewF32Mut::new(9, 1, &mut s_buf).unwrap();
        let mut vv = ImageViewF32Mut::new(9, 1, &mut v_buf).unwrap();
        safe.execute_op_f32(&mut sv, &neg_zero_mask, &single_op, &seq)
            .unwrap();
        simd.execute_op_f32(&mut vv, &neg_zero_mask, &single_op, &seq)
            .unwrap();
        for (pa, pb) in s_buf.iter().zip(v_buf.iter()) {
            assert_eq!(pa[3].to_bits(), (-0.0f32).to_bits());
            assert_eq!(pb[3].to_bits(), (-0.0f32).to_bits());
        }
    }

    // Wide (> 1024 px) multi-stage chain with coordinate-dependent `Dither` exercises L1 chunking.
    let wide_compiled = OpChain::new()
        .push(Op::Exposure { ev: 0.35 })
        .push(Op::Clamp {
            min: [0.0; 4],
            max: [1.0; 4],
        })
        .push(Op::Dither {
            levels: 256,
            seed: 0xABCD,
        })
        .push(Op::Fma {
            mul: [0.9, 1.05, 0.95, 1.0],
            add: [0.02, -0.01, 0.01, 0.0],
        })
        .compile()
        .unwrap();
    let wide_w = 2309u32;
    let wide_mask = Mask::new_full((wide_w, 2), AlphaPrecision::U8, &budget).unwrap();
    let mut wide_a: Vec<[f32; 4]> = (0..(wide_w * 2) as usize)
        .map(|i| {
            let t = ((i % 251) as f32) / 250.0;
            [t, 1.0 - t, 0.5 * t, 1.0]
        })
        .collect();
    let mut wide_b = wide_a.clone();
    safe.execute_opchain_f32(
        &mut ImageViewF32Mut::new(wide_w, 2, &mut wide_a).unwrap(),
        &wide_mask,
        &wide_compiled,
        &seq,
    )
    .unwrap();
    simd.execute_opchain_f32(
        &mut ImageViewF32Mut::new(wide_w, 2, &mut wide_b).unwrap(),
        &wide_mask,
        &wide_compiled,
        &seq,
    )
    .unwrap();
    for (pa, pb) in wide_a.iter().zip(wide_b.iter()) {
        for c in 0..4 {
            assert!((pa[c] - pb[c]).abs() <= 1e-6);
        }
    }
}

#[test]
fn cpu_spatial_owned_resample_and_srgb_parity_safe_simd_parallel() {
    use libimg_ir::ImageViewF32;
    use libimg_ops::{BorderMode, SpatialOp};

    let safe = CpuBackend::new_safe();
    let seq = SequentialExecutor::new();
    #[cfg(feature = "simd")]
    let simd = CpuBackend::new_simd();
    #[cfg(feature = "parallel")]
    let par = libimg_hal::RayonExecutor::new(4).unwrap();

    let assert_close = |a: &[[f32; 4]], b: &[[f32; 4]], label: &str| {
        assert_eq!(a.len(), b.len(), "{label}: len");
        for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    (pa[c] - pb[c]).abs() <= 1e-5,
                    "{label} [{i}][{c}]: {} vs {}",
                    pa[c],
                    pb[c]
                );
            }
        }
    };

    for (sw, sh, dw, dh) in [(1u32, 1u32, 3u32, 5u32), (17, 13, 9, 19), (23, 67, 11, 71)] {
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (u64::from(sw) << 16) ^ u64::from(sh);
        let mut next_f = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let src: Vec<[f32; 4]> = (0..(sw * sh))
            .map(|_| [next_f(), next_f(), next_f(), next_f()])
            .collect();
        let view = ImageViewF32::new(sw, sh, &src).unwrap();

        for border in [BorderMode::Clamp, BorderMode::Reflect, BorderMode::Zero] {
            let ops = [
                SpatialOp::BoxBlur { radius: 3, border },
                SpatialOp::SeparableGaussian { sigma: 2.2, border },
                SpatialOp::BilinearResize {
                    dst_width: dw,
                    dst_height: dh,
                    border,
                },
                SpatialOp::BicubicResize {
                    dst_width: dw,
                    dst_height: dh,
                    border,
                },
                SpatialOp::Lanczos3Resize {
                    dst_width: dw,
                    dst_height: dh,
                    border,
                },
                SpatialOp::Crop {
                    x: if sw > 2 { 1 } else { 0 },
                    y: if sh > 2 { 1 } else { 0 },
                    width: sw.saturating_sub(1).max(1),
                    height: sh.saturating_sub(1).max(1),
                },
            ];
            for op in &ops {
                let (rw, rh, expected) = op.apply_rgba_f32(sw, sh, &src).unwrap();
                let (ow, oh, out_with) = safe.execute_spatial_op_f32_with(&view, op, &seq).unwrap();
                assert_eq!((ow, oh), (rw, rh));
                assert_close(&out_with, &expected, &format!("safe_with {op:?} {sw}x{sh}"));

                let (ow2, oh2, out_owned) = safe
                    .execute_spatial_op_f32_owned(sw, sh, src.clone(), op, &seq)
                    .unwrap();
                assert_eq!((ow2, oh2), (rw, rh));
                assert_close(
                    &out_owned,
                    &expected,
                    &format!("safe_owned {op:?} {sw}x{sh}"),
                );

                #[cfg(feature = "parallel")]
                {
                    let (_, _, out_par) =
                        safe.execute_spatial_op_f32_with(&view, op, &par).unwrap();
                    assert_close(&out_par, &expected, &format!("safe_par {op:?} {sw}x{sh}"));
                }

                #[cfg(feature = "simd")]
                {
                    let (_, _, out_simd) =
                        simd.execute_spatial_op_f32_with(&view, op, &seq).unwrap();
                    assert_close(&out_simd, &expected, &format!("simd_with {op:?} {sw}x{sh}"));
                    let (_, _, out_simd_owned) = simd
                        .execute_spatial_op_f32_owned(sw, sh, src.clone(), op, &seq)
                        .unwrap();
                    assert_close(
                        &out_simd_owned,
                        &expected,
                        &format!("simd_owned {op:?} {sw}x{sh}"),
                    );
                    #[cfg(feature = "parallel")]
                    {
                        let (_, _, out_simd_par) =
                            simd.execute_spatial_op_f32_with(&view, op, &par).unwrap();
                        assert_close(
                            &out_simd_par,
                            &expected,
                            &format!("simd_par {op:?} {sw}x{sh}"),
                        );
                    }
                }
            }
        }
    }

    // sRGB <-> linear safe vs SIMD parity including HDR, negative, non-finite, and verbatim alpha.
    let srgb_src = vec![
        [0.0, 0.02, 0.04045, -0.0],
        [0.04046, 0.5, 1.0, 0.37],
        [-1.0, f32::NAN, f32::INFINITY, f32::from_bits(0x7fc0_beef)],
        [1.25, 3.5, 0.003_130_8, 2.5],
        [0.13, 0.77, 0.99, 1.0],
    ];
    let orig_alpha: Vec<u32> = srgb_src.iter().map(|p| p[3].to_bits()).collect();
    let mut safe_s2l = srgb_src.clone();
    safe.srgb_to_linear_rgba_f32(&mut safe_s2l);
    let mut safe_l2s = srgb_src.clone();
    safe.linear_to_srgb_rgba_f32(&mut safe_l2s);
    for ((a, b), &ab) in safe_s2l.iter().zip(&safe_l2s).zip(&orig_alpha) {
        assert_eq!(a[3].to_bits(), ab);
        assert_eq!(b[3].to_bits(), ab);
    }
    #[cfg(feature = "simd")]
    {
        let mut simd_s2l = srgb_src.clone();
        simd.srgb_to_linear_rgba_f32(&mut simd_s2l);
        let mut simd_l2s = srgb_src.clone();
        simd.linear_to_srgb_rgba_f32(&mut simd_l2s);
        for i in 0..srgb_src.len() {
            for c in 0..3 {
                assert!((safe_s2l[i][c] - simd_s2l[i][c]).abs() <= 1e-5);
                assert!((safe_l2s[i][c] - simd_l2s[i][c]).abs() <= 1e-5);
            }
            assert_eq!(simd_s2l[i][3].to_bits(), orig_alpha[i]);
            assert_eq!(simd_l2s[i][3].to_bits(), orig_alpha[i]);
        }
    }
}

#[test]
fn cpu_resample_rejects_zero_and_overflow_dims_before_alloc() {
    use libimg_core::ImgError;
    use libimg_ir::ImageViewF32;
    use libimg_ops::{BorderMode, SpatialOp};

    let px = [[0.25f32, 0.5, 0.75, 1.0]];
    let view = ImageViewF32::new(1, 1, &px).unwrap();
    let seq = SequentialExecutor::new();
    let safe = CpuBackend::new_safe();
    #[cfg(feature = "simd")]
    let simd = CpuBackend::new_simd();

    let make_ops = |dst_width: u32, dst_height: u32| {
        [
            SpatialOp::BilinearResize {
                dst_width,
                dst_height,
                border: BorderMode::Clamp,
            },
            SpatialOp::BicubicResize {
                dst_width,
                dst_height,
                border: BorderMode::Clamp,
            },
            SpatialOp::Lanczos3Resize {
                dst_width,
                dst_height,
                border: BorderMode::Clamp,
            },
        ]
    };

    for (dw, dh) in [(u32::MAX, 0), (0, u32::MAX), (0, 0)] {
        for op in make_ops(dw, dh) {
            assert!(
                matches!(
                    safe.execute_spatial_op_f32_with(&view, &op, &seq),
                    Err(ImgError::MalformedContainer { .. })
                ),
                "safe {op:?}"
            );
            #[cfg(feature = "simd")]
            assert!(
                matches!(
                    simd.execute_spatial_op_f32_with(&view, &op, &seq),
                    Err(ImgError::MalformedContainer { .. })
                ),
                "simd {op:?}"
            );
        }
    }

    for op in make_ops(u32::MAX, u32::MAX) {
        assert!(
            matches!(
                safe.execute_spatial_op_f32_with(&view, &op, &seq),
                Err(ImgError::IntegerOverflow { .. })
            ),
            "safe overflow {op:?}"
        );
        #[cfg(feature = "simd")]
        assert!(
            matches!(
                simd.execute_spatial_op_f32_with(&view, &op, &seq),
                Err(ImgError::IntegerOverflow { .. })
            ),
            "simd overflow {op:?}"
        );
    }
}
