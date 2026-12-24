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
    for y in 0..4 {
        bin_tile.rows[y] = 0x000F;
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
