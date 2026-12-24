use libimg_core::{BudgetKind, DecodeCapabilities, ImgError, OpRegistry, ResourceBudget, SeekTier};
use libimg_io::{ByteRange, RangeCoalescer};
use libimg_ir::{
    AlphaPrecision, AlphaSlabVec, BinaryTile, BlendMode, Connectivity, DagGraph, DagNode,
    ImageViewF32, ImageViewF32Mut, MASK_TILE_PIXELS, Mask, Op, OpChain, RangePredicate, RectU32,
    RleRun, StencilMode, StencilSpec, TileByteMap, TileState, TileTag, active_area, apply_masked,
    apply_masked_fn, blend, boundary, close, connected_components, convolve, crop, difference,
    dilate, erode, feather_gaussian, feather_smoothstep, fill_holes, filter_islands, flip_h,
    flip_v, from_bitmap, from_predicate, from_predicate_fn, from_rect, from_rects, from_rle,
    gaussian_blur, halo_expand, histogram, intersect, intersect_mul, invert, mask_pyramid,
    mean_var, min_max, morph_gradient, open, register_builtin_ops, remap, rotate90,
    signed_distance, split_islands, sum, threshold, to_rle, translate, union, unsharp, xor,
};

#[test]
fn binary_tile_layout_and_60mp_mixed_footprint_under_300kib() {
    assert_eq!(std::mem::size_of::<BinaryTile>(), 512);
    assert_eq!(std::mem::align_of::<BinaryTile>(), 64);

    // Canonical 60.22 MP sensor: 9504 x 6336 -> 149 x 99 = 14,751 tiles.
    let dims = (9504, 6336);
    let cols = 149usize;
    let rows = 99usize;
    let total_tiles = cols * rows;
    assert_eq!(total_tiles, 14_751);

    let budget = ResourceBudget::default();
    let mut tags = vec![TileTag::EMPTY; total_tiles];
    let mut binary_slab = Vec::new();
    let mut alpha_u8 = Vec::new();

    // 150 Full + 80 PartialBinary + 20 PartialAlpha
    for (idx, tag) in tags.iter_mut().enumerate().take(150) {
        let _ = idx;
        *tag = TileTag::FULL;
    }
    for (i, tag) in tags.iter_mut().enumerate().skip(150).take(80) {
        let mut bin = BinaryTile::EMPTY;
        bin.rows[i % 64] = 0x00FF_00FF_00FF_00FF;
        let sidx = binary_slab.len();
        binary_slab.push(bin);
        *tag = TileTag::partial_binary(sidx).unwrap();
    }
    for (i, tag) in tags.iter_mut().enumerate().skip(230).take(20) {
        let mut alpha = [0u8; MASK_TILE_PIXELS];
        alpha[i % 64] = 128;
        let sidx = alpha_u8.len();
        alpha_u8.push(alpha);
        *tag = TileTag::partial_alpha(sidx).unwrap();
    }

    let mask_u8 = Mask::from_parts(
        dims,
        tags.clone(),
        binary_slab.clone(),
        AlphaSlabVec::U8(alpha_u8.clone()),
        &budget,
    )
    .unwrap();

    let counts = mask_u8.tile_counts();
    assert_eq!(counts.full, 150);
    assert_eq!(counts.partial_binary, 80);
    assert_eq!(counts.partial_alpha, 20);
    assert_eq!(counts.empty, total_tiles - 250);

    // Exact spec bytes: 14751*4 + 80*512 + 20*4096 = 181,884 B (177.62 KiB < 300 KiB).
    assert_eq!(mask_u8.memory_bytes(), 181_884);
    assert!(mask_u8.memory_bytes() <= 300 * 1024);

    // Also verify u16 mixed variant: 14751*4 + 80*512 + 20*8192 = 263,804 B (257.62 KiB < 300 KiB).
    let alpha_u16: Vec<[u16; MASK_TILE_PIXELS]> = alpha_u8
        .iter()
        .map(|tile| {
            let mut out = [0u16; MASK_TILE_PIXELS];
            for (d, &s) in out.iter_mut().zip(tile.iter()) {
                *d = u16::from(s) * 257;
            }
            out
        })
        .collect();
    let mask_u16 = Mask::from_parts(
        dims,
        tags,
        binary_slab,
        AlphaSlabVec::U16(alpha_u16),
        &budget,
    )
    .unwrap();
    assert_eq!(mask_u16.memory_bytes(), 263_804);
    assert!(mask_u16.memory_bytes() <= 300 * 1024);
}

#[test]
fn canonicalization_folds_uniform_and_binary_alpha_tiles_including_edges() {
    let budget = ResourceBudget::default();
    // 100x100 -> 2x2 tiles; tile (1, 0) has valid_w = 36, valid_h = 64.
    let dims = (100, 100);
    let mut tile_all_zero = [0u8; MASK_TILE_PIXELS];
    tile_all_zero[0] = 0;
    let tile_all_max = [u8::MAX; MASK_TILE_PIXELS];
    let mut tile_binary_only = [0u8; MASK_TILE_PIXELS];
    tile_binary_only[0] = u8::MAX;
    tile_binary_only[65] = u8::MAX;
    // Edge tile (1, 0): fill ONLY valid 36x64 region with 255, leave padding 36..64 as 0.
    let mut tile_edge_full = [0u8; MASK_TILE_PIXELS];
    for y in 0..64 {
        for x in 0..36 {
            tile_edge_full[y * 64 + x] = u8::MAX;
        }
    }

    let tags = vec![
        TileTag::partial_alpha(0).unwrap(),
        TileTag::partial_alpha(3).unwrap(),
        TileTag::partial_alpha(1).unwrap(),
        TileTag::partial_alpha(2).unwrap(),
    ];
    let mask = Mask::from_parts(
        dims,
        tags,
        Vec::new(),
        AlphaSlabVec::U8(vec![
            tile_all_zero,
            tile_all_max,
            tile_binary_only,
            tile_edge_full,
        ]),
        &budget,
    )
    .unwrap();

    assert_eq!(mask.tile_tag(0, 0).state(), TileState::Empty);
    assert_eq!(mask.tile_tag(1, 0).state(), TileState::Full);
    assert_eq!(mask.tile_tag(0, 1).state(), TileState::Full);
    assert_eq!(mask.tile_tag(1, 1).state(), TileState::PartialBinary);
    assert_eq!(mask.alpha_slab().len(), 0);
    assert_eq!(mask.binary_slab().len(), 1);
    assert_eq!(mask.active_bbox(), RectU32::new(0, 0, 100, 100).unwrap());
}

#[test]
fn p1_ingest_export_and_p2_boolean_algebra_roundtrip() {
    let budget = ResourceBudget::default();
    let dims = (150, 130); // non-multiple of 64
    let r1 = from_rect(
        dims,
        RectU32::new(10, 10, 100, 80).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let r2 = from_rects(
        dims,
        &[
            RectU32::new(50, 50, 90, 70).unwrap(),
            RectU32::new(0, 0, 10, 10).unwrap(),
        ],
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();

    let u = union(&r1, &r2, &budget).unwrap();
    let i = intersect(&r1, &r2, &budget).unwrap();
    let d = difference(&r1, &r2, &budget).unwrap();
    let x = xor(&r1, &r2, &budget).unwrap();

    // Check XOR == union \ intersect.
    assert_eq!(x, difference(&u, &i, &budget).unwrap());
    assert_eq!(active_area(&u), active_area(&d) + active_area(&r2));

    // Invert involution on non-64 dims.
    let inv_twice = invert(&invert(&u, &budget).unwrap(), &budget).unwrap();
    assert_eq!(u, inv_twice);

    // RLE roundtrip with mixed binary and alpha.
    let runs = vec![
        RleRun {
            y: 5,
            x_start: 10,
            len: 20,
            alpha: u16::MAX,
        },
        RleRun {
            y: 6,
            x_start: 12,
            len: 10,
            alpha: 32768,
        },
    ];
    let from_rle_mask = from_rle((64, 64), &runs, AlphaPrecision::U16, &budget).unwrap();
    assert_eq!(to_rle(&from_rle_mask), runs);

    // Bitmap ingest (MSB and LSB).
    let bmp = [0b1010_0000u8, 0b0000_0001u8];
    let msb = from_bitmap((8, 2), &bmp, 1, true, AlphaPrecision::U8, &budget).unwrap();
    assert_eq!(msb.pixel_alpha_u8(0, 0), 255);
    assert_eq!(msb.pixel_alpha_u8(2, 0), 255);
    assert_eq!(msb.pixel_alpha_u8(7, 1), 255);
    assert_eq!(active_area(&msb), 3);

    // Predicate & closure predicate.
    let mut px = vec![[0.1f32, 0.1, 0.1, 1.0]; 16 * 16];
    px[5 * 16 + 7] = [0.9, 0.9, 0.9, 1.0];
    let view = ImageViewF32::new(16, 16, &px).unwrap();
    let pred_mask = from_predicate(
        &view,
        RangePredicate::Luminance { min: 0.5, max: 1.0 },
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    assert_eq!(active_area(&pred_mask), 1);
    assert_eq!(pred_mask.pixel_alpha_u8(7, 5), 255);

    let fn_mask = from_predicate_fn(
        &view,
        |x, y, p| if x == 7 && y == 5 { p[0] } else { 0.0 },
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    assert_eq!(fn_mask.pixel_alpha_u8(7, 5), (0.9 * 255.0f32).round() as u8);

    // Threshold + remap.
    let th = threshold(&fn_mask, 30000, &budget).unwrap();
    assert_eq!(active_area(&th), 1);
    let rem = remap(&th, 0.0, 1.0, 0.25, 0.75, &budget).unwrap();
    assert!((rem.pixel_alpha_f32(0, 0) - 0.25).abs() < 0.01);
    assert!((rem.pixel_alpha_f32(7, 5) - 0.75).abs() < 0.01);
    let im = intersect_mul(&th, &rem, &budget).unwrap();
    assert_eq!(active_area(&im), 1);
}

#[test]
fn p3_ccl_supernodes_corners_holes_boundary_and_p4_morphology() {
    let budget = ResourceBudget::default();
    // Create a large 192x192 mask with a 128x128 Full tile block + a diagonal corner pixel at (128, 128).
    let base = from_rect(
        (192, 192),
        RectU32::new(0, 0, 128, 128).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    assert_eq!(base.tile_counts().full, 4);

    let mut b = base.to_builder();
    b.set_pixel_binary(128, 128, true).unwrap();
    // Disjoint island of 4 pixels at (160..162, 160..162)
    for y in 160..162 {
        for x in 160..162 {
            b.set_pixel_binary(x, y, true).unwrap();
        }
    }
    let mask = b.build(&budget).unwrap();

    let ccl4 = connected_components(&mask, Connectivity::Four);
    assert_eq!(ccl4.count(), 3); // 128x128 block, single diagonal pixel, 2x2 island
    let ccl8 = connected_components(&mask, Connectivity::Eight);
    assert_eq!(ccl8.count(), 2); // diagonal corner merges with Full tile (1, 1)!
    assert_eq!(ccl8.label_at(10, 10), ccl8.label_at(128, 128));

    let filtered = filter_islands(&mask, Connectivity::Eight, 10, u64::MAX, &budget).unwrap();
    assert_eq!(active_area(&filtered), 128 * 128 + 1);
    let splits = split_islands(&mask, Connectivity::Eight, &budget).unwrap();
    assert_eq!(splits.len(), 2);

    // Hole filling test: 20x20 box with 6x6 interior hole.
    let outer = from_rect(
        (32, 32),
        RectU32::new(4, 4, 20, 20).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let hole = from_rect(
        (32, 32),
        RectU32::new(10, 10, 6, 6).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let ring = difference(&outer, &hole, &budget).unwrap();
    let filled = fill_holes(&ring, Connectivity::Four, &budget).unwrap();
    assert_eq!(filled, outer);

    let bnd = boundary(&outer, Connectivity::Eight, &budget).unwrap();
    assert_eq!(active_area(&bnd), 20 * 20 - 18 * 18);

    // Morphology across tile seam (x=63 -> dilate reaches x=65).
    let seed = from_rect(
        (128, 128),
        RectU32::new(62, 62, 2, 2).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let d = dilate(&seed, 2, 2, &budget).unwrap();
    assert_eq!(d.active_bbox(), RectU32::new(60, 60, 6, 6).unwrap());
    let e = erode(&d, 2, 2, &budget).unwrap();
    assert_eq!(e, seed);
    let o = open(&d, 2, 2, &budget).unwrap();
    assert_eq!(o, d);
    let c = close(&ring, 3, 3, &budget).unwrap();
    assert_eq!(c, outer);
    let mg = morph_gradient(&outer, 1, 1, &budget).unwrap();
    assert!(active_area(&mg) > 0);
}

#[test]
fn p5_edt_and_fringe_only_feathering_plus_p6_p9() {
    let budget = ResourceBudget::default();
    // 448x448 mask with 192x192 Full square at (128..320, 128..320):
    // tile (0,0) is far exterior (Empty), tile (3,3) (192..256) is far interior (Full),
    // only boundary tiles allocate PartialAlpha!
    let m = from_rect(
        (448, 448),
        RectU32::new(128, 128, 192, 192).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();

    let sdf = signed_distance(&m, 10.0, &budget).unwrap();
    assert!(sdf.distance_at(128, 128, &m) <= 0.0);
    assert!((sdf.distance_at(131, 128, &m) - (-1.0)).abs() <= 0.1);
    assert!((sdf.distance_at(131, 124, &m) - 4.0).abs() <= 0.1);

    let fg = feather_gaussian(&m, 4.0, &budget).unwrap();
    assert!(fg.tile_counts().partial_alpha > 0);
    assert_eq!(fg.tile_tag(0, 0).state(), TileState::Empty);
    assert_eq!(fg.tile_tag(3, 3).state(), TileState::Full);

    let fs = feather_smoothstep(&m, 2.0, 4.0, &budget).unwrap();
    assert!(fs.tile_counts().partial_alpha > 0);
    assert_eq!(fs.tile_tag(0, 0).state(), TileState::Empty);
    assert_eq!(fs.tile_tag(3, 3).state(), TileState::Full);

    // P6 blend + apply_masked + apply_masked_fn
    let mut dst_px = vec![[0.2f32, 0.4, 0.6, 1.0]; 128 * 128];
    let src_px = vec![[0.8f32, 0.8, 0.8, 1.0]; 128 * 128];
    let small_mask = from_rect(
        (128, 128),
        RectU32::new(16, 16, 32, 32).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    {
        let mut dst_view = ImageViewF32Mut::new(128, 128, &mut dst_px).unwrap();
        let src_view = ImageViewF32::new(128, 128, &src_px).unwrap();
        blend(&mut dst_view, &src_view, &small_mask, BlendMode::Add).unwrap();
        assert!((dst_view.pixels[16 * 128 + 16][0] - 1.0).abs() < 1e-6);
        assert!((dst_view.pixels[0][0] - 0.2).abs() < 1e-6);

        let chain = OpChain::new()
            .push(Op::Mul {
                value: [0.5, 0.5, 0.5, 1.0],
            })
            .compile()
            .unwrap();
        apply_masked(&mut dst_view, &small_mask, &chain).unwrap();
        assert!((dst_view.pixels[16 * 128 + 16][0] - 0.5).abs() < 1e-6);

        apply_masked_fn(&mut dst_view, &small_mask, |_ctx, span| {
            for px in span.iter_mut() {
                px[1] += 0.1;
            }
        })
        .unwrap();
    }

    // P8 reductions
    let view_ro = ImageViewF32::new(128, 128, &dst_px).unwrap();
    let total = sum(&view_ro, &small_mask).unwrap();
    assert!((total[0] - (32.0 * 32.0 * 0.5)).abs() < 1e-4);
    let (mean, var) = mean_var(&view_ro, &small_mask).unwrap();
    assert!((mean[0] - 0.5).abs() < 1e-5);
    assert!(var[0] < 1e-6);
    let (mn, mx) = min_max(&view_ro, &small_mask).unwrap().unwrap();
    assert!((mn[0] - 0.5).abs() < 1e-6);
    assert!((mx[0] - 0.5).abs() < 1e-6);
    let hist = histogram(&view_ro, &small_mask, 0, 4, 0.0, 1.0).unwrap();
    assert!((hist[2] - 1024.0).abs() < 1e-4);

    // P9 transforms & pyramid
    let cropped = crop(&small_mask, RectU32::new(16, 16, 32, 32).unwrap(), &budget).unwrap();
    assert_eq!(active_area(&cropped), 32 * 32);
    let shifted = translate(&small_mask, 8, 8, &budget).unwrap();
    assert_eq!(shifted.active_bbox(), RectU32::new(24, 24, 32, 32).unwrap());
    let fh = flip_h(&small_mask, &budget).unwrap();
    let fv = flip_v(&fh, &budget).unwrap();
    let rot2 = rotate90(&small_mask, 2, &budget).unwrap();
    assert_eq!(fv, rot2);
    let rot4 = rotate90(&small_mask, 4, &budget).unwrap();
    assert_eq!(rot4, small_mask);

    let pyr = mask_pyramid(&small_mask, 3, &budget).unwrap();
    assert!(pyr.levels[0].tiles[0].any_active);
    assert!(!pyr.levels[0].tiles[0].all_active);
    assert!(!pyr.levels[0].tiles[3].any_active);
}

#[test]
fn p7_read_through_vs_domain_restricted_stencil_parity() {
    let budget = ResourceBudget::default();
    let w = 64u32;
    let h = 64u32;
    let mask = from_rect(
        (w, h),
        RectU32::new(16, 16, 32, 32).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();

    // Foreground = 1.0, unmasked background = 0.0.
    let mut src = vec![[0.0f32, 0.0, 0.0, 1.0]; (w * h) as usize];
    for y in 16..48 {
        for x in 16..48 {
            src[(y * w + x) as usize] = [1.0, 0.5, 0.25, 1.0];
        }
    }
    let src_view = ImageViewF32::new(w, h, &src).unwrap();
    let mut dst_rt = vec![[0.0f32; 4]; (w * h) as usize];
    let mut dst_dr = vec![[0.0f32; 4]; (w * h) as usize];

    {
        let mut v_rt = ImageViewF32Mut::new(w, h, &mut dst_rt).unwrap();
        let mut v_dr = ImageViewF32Mut::new(w, h, &mut dst_dr).unwrap();
        gaussian_blur(&src_view, &mut v_rt, &mask, 1.5, StencilMode::ReadThrough).unwrap();
        gaussian_blur(
            &src_view,
            &mut v_dr,
            &mask,
            1.5,
            StencilMode::DomainRestricted,
        )
        .unwrap();
    }

    // Deep interior pixel (32, 32) is identical across both modes (exact parity).
    let center = (32 * w + 32) as usize;
    for c in 0..4 {
        assert!((dst_rt[center][c] - dst_dr[center][c]).abs() < 1e-6);
        assert!((dst_dr[center][c] - src[center][c]).abs() < 1e-5);
    }

    // Border pixel (16, 16): DomainRestricted stays pure foreground (no 0.0 bleed),
    // while ReadThrough bleeds exterior 0.0 pixels!
    let edge = (16 * w + 16) as usize;
    assert!((dst_dr[edge][0] - 1.0).abs() < 1e-5);
    assert!(dst_rt[edge][0] < 0.85);

    // Unmasked pixel (0, 0) untouched in both.
    assert_eq!(dst_rt[0], [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(dst_dr[0], [0.0, 0.0, 0.0, 1.0]);

    // Also test convolve and unsharp directly.
    let mut dst_sharp = vec![[0.0f32; 4]; (w * h) as usize];
    let mut v_sharp = ImageViewF32Mut::new(w, h, &mut dst_sharp).unwrap();
    unsharp(
        &src_view,
        &mut v_sharp,
        &mask,
        1.0,
        0.5,
        0.0,
        StencilMode::DomainRestricted,
    )
    .unwrap();
    assert!((v_sharp.pixels[edge][0] - 1.0).abs() < 1e-4);

    let box_k = [1.0 / 3.0; 3];
    convolve(
        &src_view,
        &mut v_sharp,
        &mask,
        &box_k,
        &box_k,
        StencilMode::DomainRestricted,
    )
    .unwrap();
    assert!((v_sharp.pixels[edge][0] - 1.0).abs() < 1e-5);
}

#[test]
fn opchain_algebraic_collapse_matches_unfused_within_1e5() {
    let chain = OpChain::new()
        .push(Op::Exposure { ev: 0.75 })
        .push(Op::WhiteBalance {
            scales: [1.05, 1.0, 0.92],
        })
        .push(Op::ColorMatrix3x3 {
            matrix: [[1.1, -0.05, -0.05], [0.02, 0.98, 0.0], [0.0, 0.05, 0.95]],
        })
        .push(Op::Add {
            value: [0.01, -0.02, 0.03, 0.0],
        })
        .push(Op::Swizzle {
            order: [2, 1, 0, 3],
        })
        .push(Op::Fma {
            mul: [0.9, 1.1, 1.05, 1.0],
            add: [0.02, 0.01, -0.01, 0.0],
        })
        // Non-linear boundary: two Clamps + two Gammas that each collapse!
        .push(Op::Clamp {
            min: [0.0; 4],
            max: [2.0; 4],
        })
        .push(Op::Clamp {
            min: [0.05, 0.05, 0.05, 0.0],
            max: [1.2, 1.2, 1.2, 1.0],
        })
        .push(Op::Gamma { gamma: [1.2; 4] })
        .push(Op::Gamma { gamma: [0.8; 4] })
        // Identity ops eliminated:
        .push(Op::Add { value: [0.0; 4] })
        .push(Op::Mul { value: [1.0; 4] })
        .push(Op::Swizzle {
            order: [0, 1, 2, 3],
        })
        .push(Op::Premul)
        .push(Op::ColorMatrix4x4 {
            matrix: [
                [0.95, 0.02, 0.01, 0.0],
                [0.0, 1.01, 0.0, 0.0],
                [0.01, 0.0, 0.99, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        })
        .push(Op::Unpremul);

    let compiled = chain.compile().unwrap();
    // 16 raw ops collapsed into: [Affine4x4, Clamp, Gamma, Premul, Affine4x4/DiagFma, Unpremul] = 6 stages!
    assert_eq!(compiled.raw_op_count(), 16);
    assert_eq!(compiled.stage_count(), 6);

    let samples = [
        [0.0f32, 0.0, 0.0, 1.0],
        [0.18, 0.35, 0.72, 0.85],
        [0.95, 0.20, 0.10, 0.50],
        [1.50, 0.80, 0.40, 1.0],
        [0.50, 0.50, 0.50, 0.0],
    ];

    for (i, &px) in samples.iter().enumerate() {
        let ref_out = chain.eval_unfused_pixel(i as u32, 3, px).unwrap();
        let fused_out = compiled.eval_pixel(i as u32, 3, px);
        for c in 0..4 {
            assert!(
                (ref_out[c] - fused_out[c]).abs() <= 1e-5,
                "channel {c} mismatch for sample {i}: ref={}, fused={}",
                ref_out[c],
                fused_out[c]
            );
        }
    }

    // Also verify span chunked execution matches eval_pixel.
    let mut span = samples.to_vec();
    span.extend_from_slice(&samples);
    compiled.eval_span_inplace(3, 0, &mut span);
    for (i, &got) in span.iter().enumerate() {
        let expected = compiled.eval_pixel(i as u32, 3, samples[i % samples.len()]);
        assert_eq!(got, expected);
    }

    // Verify OpRegistry integration.
    let mut reg = OpRegistry::new();
    register_builtin_ops(&mut reg).unwrap();
    assert!(reg.get("exposure").is_some());
    assert!(reg.get("gaussian_blur").is_some());
}

#[test]
fn backward_stencil_halo_propagation_and_byte_range_culling() {
    let budget = ResourceBudget::default();
    // 512x512 -> 8x8 = 64 tiles. Active output pixel at (255, 255) -> tile (3, 3), right at corner!
    let dims = (512, 512);
    let mut b = libimg_ir::MaskBuilder::new(dims, AlphaPrecision::U8, &budget).unwrap();
    b.set_pixel_binary(255, 255, true).unwrap();
    let out_mask = b.build(&budget).unwrap();

    // Two stencil stages: sigma=1.5 (r=5) + separable 5x5 (r=2) -> total radius = 7!
    let dag = DagGraph::new()
        .push(DagNode::OpChain(
            OpChain::new().push(Op::Exposure { ev: 0.5 }),
        ))
        .push(DagNode::OpChain(OpChain::new().push(Op::Clamp {
            min: [0.0; 4],
            max: [1.0; 4],
        })))
        .push(DagNode::Stencil(StencilSpec::GaussianBlur {
            sigma: 1.5,
            mode: StencilMode::ReadThrough,
        }))
        .push(DagNode::Stencil(StencilSpec::Separable {
            kernel_x: vec![0.2; 5],
            kernel_y: vec![0.2; 5],
            mode: StencilMode::ReadThrough,
        }));

    let compiled = dag.compile(&budget).unwrap();
    // Adjacent OpChains collapsed into 1 stage -> 3 stages total!
    assert_eq!(compiled.stages.len(), 3);

    let mut ranges = Vec::with_capacity(64);
    for idx in 0..64u64 {
        ranges.push(Some(ByteRange::new(idx * 4096, 2048).unwrap()));
    }
    let tmap = TileByteMap::new((8, 8), ranges, &budget).unwrap();
    let caps_tier_a = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        ..DecodeCapabilities::default()
    }
    .with_normalized_tile_grid(8, 8);

    let plan = compiled
        .plan_backward(
            &out_mask,
            &caps_tier_a,
            Some(&tmap),
            RangeCoalescer::zero_copy(),
            Some(64 * 4096),
            &budget,
        )
        .unwrap();

    // Output pixel (255, 255) expanded by radius 7 covers (248..=262, 248..=262),
    // which touches exactly the 4 tiles around (256, 256): (3,3), (4,3), (3,4), (4,4)!
    assert_eq!(
        plan.required_source_tiles,
        vec![(3, 3), (4, 3), (3, 4), (4, 4)]
    );
    assert_eq!(plan.skipped_source_tiles, 60);
    assert_eq!(plan.required_byte_ranges.len(), 4);
    assert_eq!(plan.stage_masks.len(), 4);

    // Cross-check M_0 exact equality against brute-force halo_expand(halo_expand(out, 2, 2), 5, 5).
    let expected_m1 = halo_expand(&out_mask, 2, 2, &budget).unwrap();
    let expected_m0 = halo_expand(&expected_m1, 5, 5, &budget).unwrap();
    assert_eq!(plan.stage_masks[0], expected_m0);

    // TierBStrip1D requires all 8 tiles across rows 3 and 4 = 16 tiles.
    let caps_tier_b = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        ..DecodeCapabilities::default()
    };
    let plan_b = compiled
        .plan_backward(
            &out_mask,
            &caps_tier_b,
            Some(&tmap),
            RangeCoalescer::local_nvme(),
            Some(64 * 4096),
            &budget,
        )
        .unwrap();
    assert_eq!(plan_b.required_source_tiles.len(), 16);
}

#[test]
fn resource_budget_and_malformed_inputs_reject_cleanly() {
    let mut tight = ResourceBudget::strict();
    tight.max_width = 128;
    tight.max_tile_count = 4;

    let err_w = Mask::new_empty((256, 64), AlphaPrecision::U8, &tight).unwrap_err();
    assert_eq!(err_w.kind(), Some(BudgetKind::Width));

    tight.max_width = 512;
    let err_tc = Mask::new_empty((256, 256), AlphaPrecision::U8, &tight).unwrap_err();
    assert_eq!(err_tc.kind(), Some(BudgetKind::TileCount));

    // Out-of-bounds slab index in TileTag rejected.
    let bad_tag = TileTag::partial_binary(5).unwrap();
    let err_slab = Mask::from_parts(
        (64, 64),
        vec![bad_tag],
        Vec::new(),
        AlphaSlabVec::empty(AlphaPrecision::U8),
        &ResourceBudget::default(),
    )
    .unwrap_err();
    assert!(matches!(err_slab, ImgError::MalformedContainer { .. }));

    // Invalid Op parameters rejected.
    assert!(OpChain::from_ops(vec![Op::Gamma { gamma: [0.0; 4] }]).is_err());
    assert!(
        OpChain::from_ops(vec![Op::Swizzle {
            order: [0, 1, 2, 9]
        }])
        .is_err()
    );
    assert!(OpChain::from_ops(vec![Op::Exposure { ev: f32::NAN }]).is_err());

    // DAG recursion depth cap enforced.
    let depth_budget = ResourceBudget {
        max_recursion_depth: 1,
        ..ResourceBudget::default()
    };
    let deep_dag = DagGraph::new()
        .push(DagNode::HostSpanHook {
            name: "a".into(),
            halo_x: 0,
            halo_y: 0,
        })
        .push(DagNode::HostSpanHook {
            name: "b".into(),
            halo_x: 0,
            halo_y: 0,
        });
    let err_depth = deep_dag.compile(&depth_budget).unwrap_err();
    assert_eq!(err_depth.kind(), Some(BudgetKind::RecursionDepth));
}

#[test]
fn unsharp_applies_mask_alpha_once_and_thresholds_raw_delta() {
    use libimg_ir::{gaussian_blur, gaussian_kernel_1d, unsharp};

    // P2.1: NaN / <= 0 sigma yields unit kernel.
    assert_eq!(gaussian_kernel_1d(f32::NAN), vec![1.0]);
    assert_eq!(gaussian_kernel_1d(-1.0), vec![1.0]);

    let budget = ResourceBudget::default();
    let dims = (64, 64);
    let mut b = libimg_ir::MaskBuilder::new(dims, AlphaPrecision::U8, &budget).unwrap();
    let mut tile = [0u8; 4096];
    for y in 16..48 {
        for x in 16..48 {
            tile[y * 64 + x] = 128; // m = 128/255 ≈ 0.50196
        }
    }
    b.set_alpha_u8(0, 0, tile).unwrap();
    let mask = b.build(&budget).unwrap();

    let full = from_rect(
        dims,
        RectU32::new(0, 0, 64, 64).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();

    let mut src_px = vec![[0.2f32, 0.2, 0.2, 1.0]; 64 * 64];
    for y in 24..40 {
        for x in 24..40 {
            src_px[y * 64 + x] = [0.8, 0.8, 0.8, 1.0];
        }
    }
    let src_view = ImageViewF32::new(64, 64, &src_px).unwrap();

    // Reference unblended raw blur at pixel (24, 24) (edge pixel with strong raw delta).
    let mut raw_blur_px = src_px.clone();
    {
        let mut blur_dst = ImageViewF32Mut::new(64, 64, &mut raw_blur_px).unwrap();
        gaussian_blur(
            &src_view,
            &mut blur_dst,
            &full,
            1.2,
            StencilMode::ReadThrough,
        )
        .unwrap();
    }

    let amount = 1.5f32;
    let mut us_px = src_px.clone();
    {
        let mut us_dst = ImageViewF32Mut::new(64, 64, &mut us_px).unwrap();
        unsharp(
            &src_view,
            &mut us_dst,
            &mask,
            1.2,
            amount,
            0.0,
            StencilMode::ReadThrough,
        )
        .unwrap();
    }

    let idx = 24 * 64 + 24;
    let m = mask.pixel_alpha_f32(24, 24);
    let raw_diff = src_px[idx][0] - raw_blur_px[idx][0];
    let expected = src_px[idx][0] + m * amount * raw_diff;
    let wrong_m2 = src_px[idx][0] + m * m * amount * raw_diff;
    assert!(
        (us_px[idx][0] - expected).abs() < 1e-5,
        "expected {expected} (single m), got {}",
        us_px[idx][0]
    );
    assert!((us_px[idx][0] - wrong_m2).abs() > 0.05);

    // Threshold strictly between m * |raw_diff| and |raw_diff| must STILL sharpen!
    let thr = (m * raw_diff.abs() + raw_diff.abs()) * 0.5;
    let mut us_thr_px = src_px.clone();
    {
        let mut us_dst = ImageViewF32Mut::new(64, 64, &mut us_thr_px).unwrap();
        unsharp(
            &src_view,
            &mut us_dst,
            &mask,
            1.2,
            amount,
            thr,
            StencilMode::ReadThrough,
        )
        .unwrap();
    }
    assert!((us_thr_px[idx][0] - expected).abs() < 1e-5);
}

#[test]
fn partial_alpha_eight_conn_boundary_and_signed_distance() {
    use libimg_ir::{Connectivity, boundary, signed_distance};

    let budget = ResourceBudget::default();
    let dims = (64, 64);
    let mut b = libimg_ir::MaskBuilder::new(dims, AlphaPrecision::U8, &budget).unwrap();
    let mut tile = [0u8; 4096];
    for y in 8..56 {
        for x in 8..56 {
            tile[y * 64 + x] = 128;
        }
    }
    b.set_alpha_u8(0, 0, tile).unwrap();
    let mask = b.build(&budget).unwrap();

    let bnd = boundary(&mask, Connectivity::Eight, &budget).unwrap();
    // Interior [9..55, 9..55] must be 0, outer border ring must be active.
    assert_eq!(bnd.pixel_alpha_u16(32, 32), 0);
    assert_eq!(bnd.pixel_alpha_u16(9, 9), 0);
    assert_eq!(bnd.pixel_alpha_u16(8, 8), u16::MAX);
    assert_eq!(bnd.pixel_alpha_u16(55, 32), u16::MAX);

    let sdf = signed_distance(&mask, 24.0, &budget).unwrap();
    assert!(sdf.distance_at(32, 32, &mask) < -10.0);
    assert!(sdf.distance_at(4, 32, &mask) > 3.0);
}

#[test]
fn unbounded_morphology_radii_and_builder_budget_enforced() {
    use libimg_ir::{dilate, erode};

    let budget = ResourceBudget::default();
    let dims = (256, 256);
    let rect_mask = from_rect(
        dims,
        RectU32::new(110, 110, 30, 30).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();

    // Large radius exact geometry (rx=100, ry=80).
    let d_large = dilate(&rect_mask, 100, 80, &budget).unwrap();
    assert_eq!(
        d_large.active_bbox(),
        RectU32::new(10, 30, 230, 190).unwrap()
    );
    let e_large = erode(&d_large, 100, 80, &budget).unwrap();
    assert_eq!(
        e_large.active_bbox(),
        RectU32::new(110, 110, 30, 30).unwrap()
    );

    // Extreme u32::MAX radii complete cleanly without loops or OOM.
    let d_max = dilate(&rect_mask, u32::MAX, u32::MAX, &budget).unwrap();
    assert_eq!(d_max.active_bbox(), RectU32::new(0, 0, 256, 256).unwrap());
    let e_max = erode(&rect_mask, u32::MAX, u32::MAX, &budget).unwrap();
    assert!(e_max.is_empty());

    // PartialAlpha with u32::MAX radius completes safely.
    let mut ab = libimg_ir::MaskBuilder::new((128, 128), AlphaPrecision::U8, &budget).unwrap();
    ab.set_pixel_alpha_u16(64, 64, 32768).unwrap();
    let alpha_mask = ab.build(&budget).unwrap();
    assert!(erode(&alpha_mask, u32::MAX, 0, &budget).unwrap().is_empty());
    let ad = dilate(&alpha_mask, u32::MAX, 0, &budget).unwrap();
    assert_eq!(ad.active_bbox(), RectU32::new(0, 64, 128, 1).unwrap());

    // P1.4: MaskBuilder enforces max_live_bytes incrementally AND reuses overwritten slab slots.
    let tight = ResourceBudget {
        max_live_bytes: 64 * 1024,
        ..ResourceBudget::default()
    };
    let mut big_b = libimg_ir::MaskBuilder::new((4096, 4096), AlphaPrecision::U8, &tight).unwrap();
    let err = (0..200u32)
        .try_for_each(|tx| big_b.set_alpha_u8(tx % 64, tx / 64, [128u8; 4096]))
        .unwrap_err();
    assert_eq!(err.kind(), Some(BudgetKind::LiveBytes));

    // Overwriting the same tile 100 times reuses its slab slot.
    let mut reuse_b =
        libimg_ir::MaskBuilder::new((4096, 4096), AlphaPrecision::U8, &tight).unwrap();
    for v in 1..=100u8 {
        reuse_b.set_alpha_u8(0, 0, [v; 4096]).unwrap();
    }
    let m = reuse_b.build(&tight).unwrap();
    assert_eq!(m.tile_counts().partial_alpha, 1);
}

#[test]
fn dag_post_coalesce_budget_codec_tile_shape_and_version_check() {
    use libimg_io::{ByteRange, RangeCoalescer};

    let budget = ResourceBudget::default();
    // P1.5c: Empty version rejected fail-closed.
    let empty_ver = DagGraph {
        version: String::new(),
        nodes: Vec::new(),
    };
    assert!(empty_ver.compile(&budget).is_err());

    // P1.5b: Non-64x64 codec tile_shape (256x256 on 512x512) maps M_0 onto 2x2 codec grid.
    let out_mask = from_rect(
        (512, 512),
        RectU32::new(100, 100, 1, 1).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let dag = DagGraph::new().push(DagNode::Stencil(StencilSpec::Separable {
        kernel_x: vec![0.2; 15], // rx = 7 -> [93..=107, 93..=107], strictly inside (0,0) of 256x256
        kernel_y: vec![0.2; 15],
        mode: StencilMode::ReadThrough,
    }));
    let compiled = dag.compile(&budget).unwrap();
    let tmap_2x2 = TileByteMap::new(
        (2, 2),
        vec![
            Some(ByteRange::new(0, 1024).unwrap()),
            Some(ByteRange::new(1024, 1024).unwrap()),
            Some(ByteRange::new(2048, 1024).unwrap()),
            Some(ByteRange::new(3072, 1024).unwrap()),
        ],
        &budget,
    )
    .unwrap();
    let caps_256 = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        tile_shape: Some((256, 256)),
        ..DecodeCapabilities::default()
    }
    .with_normalized_tile_grid(2, 2);

    let plan_256 = compiled
        .plan_backward(
            &out_mask,
            &caps_256,
            Some(&tmap_2x2),
            RangeCoalescer::zero_copy(),
            Some(4096),
            &budget,
        )
        .unwrap();
    assert_eq!(plan_256.required_source_tiles, vec![(0, 0)]);
    assert_eq!(plan_256.skipped_source_tiles, 3);

    // P1.5a: 16 adjacent tiles coalescing into 1 range pass max_range_requests = 1.
    let full_mask = from_rect(
        (256, 256),
        RectU32::new(0, 0, 256, 256).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let mut ranges_4x4 = Vec::with_capacity(16);
    for idx in 0..16u64 {
        ranges_4x4.push(Some(ByteRange::new(idx * 1024, 1024).unwrap()));
    }
    let tmap_4x4 = TileByteMap::new((4, 4), ranges_4x4, &budget).unwrap();
    let caps_4x4 = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        ..DecodeCapabilities::default()
    }
    .with_normalized_tile_grid(4, 4);
    let tight_req = ResourceBudget {
        max_range_requests: 1,
        ..ResourceBudget::default()
    };
    let compiled_id = DagGraph::new().compile(&tight_req).unwrap();
    let plan_coal = compiled_id
        .plan_backward(
            &full_mask,
            &caps_4x4,
            Some(&tmap_4x4),
            RangeCoalescer::http_range(),
            Some(16 * 1024),
            &tight_req,
        )
        .unwrap();
    assert_eq!(plan_coal.required_byte_ranges.len(), 16);
    assert_eq!(plan_coal.coalesced_spans.len(), 1);
}

#[test]
fn opchain_rejects_and_guards_float_overflow_and_gamma_underflow() {
    assert!(OpChain::from_ops(vec![Op::Exposure { ev: 200.0 }]).is_err());
    assert!(
        OpChain::from_ops(vec![Op::Levels {
            in_min: [0.0; 4],
            in_max: [1e-39; 4],
            gamma: [1.0; 4],
            out_min: [0.0; 4],
            out_max: [1.0; 4],
        }])
        .is_err()
    );

    // Adjacent huge Muls stay unfused rather than overflowing to inf during affine compose.
    let overflow_chain = OpChain::new()
        .push(Op::Mul { value: [1e20; 4] })
        .push(Op::Mul { value: [1e20; 4] })
        .compile()
        .unwrap();
    assert_eq!(overflow_chain.stage_count(), 2);

    // Adjacent tiny Gammas stay unfused rather than underflowing g1*g2 to 0.0 (where 0^0 == 1.0).
    let tiny_gamma = OpChain::new()
        .push(Op::Gamma { gamma: [1e-25; 4] })
        .push(Op::Gamma { gamma: [1e-25; 4] })
        .compile()
        .unwrap();
    assert_eq!(tiny_gamma.stage_count(), 2);
    let px = tiny_gamma.eval_pixel(0, 0, [0.0; 4]);
    assert_eq!(px, [0.0; 4]);
}

#[test]
fn opchain_fuses_invert_and_luma_and_runs_lut_srgb_threshold() {
    // Invert + Invert cancels algebraically to identity (0 stages).
    let canceled = OpChain::new()
        .push(Op::Invert)
        .push(Op::Invert)
        .compile()
        .unwrap();
    assert!(canceled.is_identity());

    // Exposure + RgbToLuma + Invert collapses into 1 Affine4x4 stage.
    let collapsed = OpChain::new()
        .push(Op::Exposure { ev: 1.0 })
        .push(Op::RgbToLuma)
        .push(Op::Invert)
        .compile()
        .unwrap();
    assert_eq!(collapsed.stage_count(), 1);
    let px = [0.25f32, 0.25, 0.25, 0.9];
    assert_eq!(
        collapsed.eval_pixel(0, 0, px),
        collapsed.eval_pixel(1, 1, px)
    );
    let ref_px = OpChain::new()
        .push(Op::Exposure { ev: 1.0 })
        .push(Op::RgbToLuma)
        .push(Op::Invert)
        .eval_unfused_pixel(0, 0, px)
        .unwrap();
    let fused_px = collapsed.eval_pixel(0, 0, px);
    for (&got, &expected) in fused_px.iter().zip(ref_px.iter()) {
        assert!((got - expected).abs() < 1e-5);
    }

    // SrgbToLinear + Lut1D + LinearToSrgb + Threshold parity with unfused.
    let mixed = OpChain::new()
        .push(Op::SrgbToLinear)
        .push(Op::Lut1D {
            table: vec![0.0, 0.5, 1.0],
        })
        .push(Op::LinearToSrgb)
        .push(Op::threshold_scalar(0.4));
    let compiled_mixed = mixed.compile().unwrap();
    assert_eq!(compiled_mixed.stage_count(), 4);
    for (i, sample) in [
        [0.1f32, 0.6, 0.9, 0.8],
        [0.0, 0.5, 1.0, 0.2],
        [0.3, 0.3, 0.3, 1.0],
    ]
    .iter()
    .enumerate()
    {
        let u = mixed.eval_unfused_pixel(i as u32, 0, *sample).unwrap();
        let f = compiled_mixed.eval_pixel(i as u32, 0, *sample);
        assert_eq!(u, f);
    }
}
