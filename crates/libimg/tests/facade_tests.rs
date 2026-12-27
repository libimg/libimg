#![cfg(all(
    feature = "png",
    feature = "jpeg",
    feature = "pnm",
    feature = "qoi",
    feature = "raw",
    feature = "tiff",
    feature = "webp",
    feature = "exr",
    feature = "gif"
))]

use std::io::Cursor;

use libimg::codec::{CodecFormat, DecodedImage};
use libimg::core::{
    BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    IoErrorKind, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use libimg::hal::SequentialExecutor;
use libimg::io::{ByteRange, FileSource, RangeCoalescer, SliceSource, StreamSource};
use libimg::ir::{
    AlphaPrecision, DagGraph, DagNode, Op, OpChain, RectU32, StencilMode, StencilSpec, TileByteMap,
    from_rect,
};
use libimg::store::RepKind;
use libimg::{ImgContext, decode_bytes, decode_source, encode_bytes, execute_masked_pipeline};

fn make_rgba_image(width: u32, height: u32) -> DecodedImage {
    let mut data = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            data.push(((x * 3 + y * 5) & 0xFF) as u8);
            data.push(((x * 7 + y * 11) & 0xFF) as u8);
            data.push(((x * 13 + y * 17) & 0xFF) as u8);
            data.push(255);
        }
    }
    let fmt = PixelFormat::new(ChannelLayout::Rgba, SampleType::U8, BitDepth::B8, false).unwrap();
    let mut spec = ImageSpec::new(width, height, fmt).unwrap();
    spec.color = ColorInfo::srgb();
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

#[test]
fn facade_encode_decode_bytes_and_file_source() {
    let ctx = ImgContext::default_context().unwrap();
    for id in [
        "png", "qoi", "pnm", "jpeg", "raw", "tiff", "webp", "exr", "gif",
    ] {
        assert!(ctx.codecs().get(id).is_some(), "missing codec {id}");
    }
    assert!(!ctx.ops().list().is_empty());
    let _caps = ctx.backend().capabilities;

    let img = make_rgba_image(48, 32);
    for fmt in [
        CodecFormat::Png,
        CodecFormat::Qoi,
        CodecFormat::Pnm,
        CodecFormat::Tiff,
        CodecFormat::Webp,
    ] {
        let encoded = encode_bytes(&img, fmt).unwrap();
        let decoded = decode_bytes(&encoded).unwrap();
        assert_eq!(decoded.spec.width, 48);
        assert_eq!(decoded.spec.height, 32);
        assert_eq!(decoded.data, img.data);
    }

    // GIF and OpenEXR roundtrip through facade encode_bytes / decode_bytes.
    let gif_bytes = encode_bytes(&img, CodecFormat::Gif).unwrap();
    let gif_dec = decode_bytes(&gif_bytes).unwrap();
    assert_eq!(gif_dec.spec.width, 48);
    assert_eq!(gif_dec.spec.height, 32);

    let mut hdr_data = Vec::with_capacity(16 * 12 * 16);
    for i in 0..(16 * 12 * 4) {
        hdr_data.extend_from_slice(&(((i as f32) * 0.125) - 0.5).to_ne_bytes());
    }
    let hdr_spec = ImageSpec::new(16, 12, PixelFormat::RGBA_F32).unwrap();
    let hdr_img = DecodedImage::new(hdr_spec, DecodeCapabilities::default(), hdr_data).unwrap();
    let exr_bytes = encode_bytes(&hdr_img, CodecFormat::Exr).unwrap();
    let exr_dec = decode_bytes(&exr_bytes).unwrap();
    assert_eq!(exr_dec.spec.format, PixelFormat::RGBA_F32);
    assert_eq!(exr_dec.data, hdr_img.data);

    let tmp = tempfile::NamedTempFile::new().unwrap();
    let png_bytes = ctx.encode_bytes(&img, CodecFormat::Png).unwrap();
    std::fs::write(tmp.path(), &png_bytes).unwrap();
    let file_src = FileSource::open(tmp.path()).unwrap();
    let (decoded, io_snap) = decode_source(&file_src).unwrap();
    assert_eq!(decoded.data, img.data);
    assert!(io_snap.bytes_read > 0);
}

#[test]
fn facade_stream_source_over_64kib_and_preflight_fail_fast() {
    // Build a valid > 64 KiB PNG (incompressible noise) so decode_source must read across > 1
    // window on a non-seekable StreamSource.
    let mut noise = vec![0u8; 256 * 256 * 4];
    let mut state = 0x1234_5678u32;
    for px in noise.as_chunks_mut::<4>().0 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let bytes = state.to_le_bytes();
        px[0] = bytes[0];
        px[1] = bytes[1];
        px[2] = bytes[2];
        px[3] = 255;
    }
    let fmt = PixelFormat::new(ChannelLayout::Rgba, SampleType::U8, BitDepth::B8, false).unwrap();
    let mut spec = ImageSpec::new(256, 256, fmt).unwrap();
    spec.color = ColorInfo::srgb();
    let img = DecodedImage::new(spec, DecodeCapabilities::default(), noise).unwrap();
    let png_bytes = encode_bytes(&img, CodecFormat::Png).unwrap();
    assert!(
        png_bytes.len() > 64 * 1024,
        "expected >64 KiB PNG, got {} bytes",
        png_bytes.len()
    );

    let stream = StreamSource::new(Cursor::new(png_bytes.clone()));
    let ctx = ImgContext::default_context().unwrap();
    let (decoded, snap) = ctx.decode_source(&stream).unwrap();
    assert_eq!(decoded.spec.width, 256);
    assert_eq!(decoded.spec.height, 256);
    assert_eq!(decoded.data, img.data);
    assert_eq!(snap.bytes_read, png_bytes.len() as u64);

    // SliceSource preflight fail-fast under tight width budget.
    let tight = ResourceBudget {
        max_width: 64,
        ..ResourceBudget::default()
    };
    let tight_ctx = ImgContext::new(tight).unwrap();
    let slice_src = SliceSource::new(&png_bytes);
    let err = tight_ctx.decode_source(&slice_src).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        }
    ));

    // Empty stream returns MalformedContainer, never NonSeekable backward read.
    let empty_stream = StreamSource::new(Cursor::new(Vec::<u8>::new()));
    let err = ctx.decode_source(&empty_stream).unwrap_err();
    assert!(!matches!(
        err,
        ImgError::IoError {
            io_kind: IoErrorKind::NonSeekable,
            ..
        }
    ));
}

#[test]
fn facade_store_roundtrip_and_masked_pipelines() {
    let ctx = ImgContext::default_context().unwrap();
    let img = make_rgba_image(130, 70); // 3x2 grid of 64x64 tiles
    let store = ctx.store_from_decoded(&img).unwrap();
    assert_eq!(store.grid_dims(), (3, 2));

    let roundtrip = ctx
        .decoded_from_store(&store, RepKind::Interleaved)
        .unwrap();
    assert_eq!(roundtrip.spec.width, 130);
    assert_eq!(roundtrip.spec.height, 70);
    assert_eq!(roundtrip.data, img.data);

    // Mask covering only tile (0,0) as Full and leaving remaining 5 tiles Empty.
    let mask = from_rect(
        (130, 70),
        RectU32::new(0, 0, 64, 64).unwrap(),
        AlphaPrecision::U8,
        ctx.budget(),
    )
    .unwrap();

    let chain = OpChain::new()
        .push(Op::Exposure { ev: 1.0 })
        .push(Op::Clamp {
            min: [0.0; 4],
            max: [1.0; 4],
        });

    let (pipelined, stats) = execute_masked_pipeline(&img, &mask, &chain).unwrap();
    assert_eq!(stats.tiles_full, 1);
    assert_eq!(stats.tiles_empty_skipped, 5);
    assert_ne!(pipelined.data, img.data);

    let store_stats = ctx
        .execute_store_masked_pipeline(&store, &mask, &chain)
        .unwrap();
    assert_eq!(store_stats.tiles_full, 1);
    assert_eq!(store_stats.tiles_empty_skipped, 5);

    let from_store = ctx
        .decoded_from_store(&store, RepKind::Interleaved)
        .unwrap();
    assert_eq!(from_store.data, pipelined.data);

    // Custom SequentialExecutor matches default path.
    let (seq_out, seq_stats) = ctx
        .execute_masked_pipeline_with(&img, &mask, &chain, &SequentialExecutor::new())
        .unwrap();
    assert_eq!(seq_stats.tiles_full, 1);
    assert_eq!(seq_out.data, pipelined.data);
}

#[cfg(feature = "parallel")]
#[test]
fn facade_parallel_executor_matches_sequential() {
    use libimg::hal::RayonExecutor;

    let ctx = ImgContext::default_context().unwrap();
    let img = make_rgba_image(128, 128);
    let mask = libimg::ir::from_rects(
        (128, 128),
        &[
            RectU32::new(0, 0, 64, 64).unwrap(),
            RectU32::new(64, 64, 64, 64).unwrap(),
        ],
        AlphaPrecision::U8,
        ctx.budget(),
    )
    .unwrap();
    let chain = OpChain::new().push(Op::Exposure { ev: 0.5 });

    let (seq_img, seq_stats) = ctx
        .execute_masked_pipeline_with(&img, &mask, &chain, &SequentialExecutor::new())
        .unwrap();
    let exec = RayonExecutor::new(2).unwrap();
    let (par_img, par_stats) = ctx
        .execute_masked_pipeline_with(&img, &mask, &chain, &exec)
        .unwrap();
    assert_eq!(par_stats.tiles_full, seq_stats.tiles_full);
    assert_eq!(par_img.data, seq_img.data);
}

#[test]
fn ir_dag_plan_backward_non_64x64_tile_map_and_halo() {
    let budget = ResourceBudget::default();
    let mut ranges = Vec::new();
    for ty in 0..4u32 {
        for tx in 0..4u32 {
            let off = u64::from(ty * 4 + tx) * 4096;
            ranges.push(Some(ByteRange::new(off, 4096).unwrap()));
        }
    }
    let byte_map = TileByteMap::new((4, 4), ranges, &budget).unwrap();
    let caps = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        tile_grid: Some((4, 4)),
        tile_shape: Some((64, 64)),
        supports_roi: true,
        ..DecodeCapabilities::default()
    };

    let dag = DagGraph::new()
        .push(DagNode::Stencil(StencilSpec::GaussianBlur {
            sigma: 1.0,
            mode: StencilMode::ReadThrough,
        }))
        .push(DagNode::OpChain(
            OpChain::new().push(Op::Exposure { ev: 0.5 }),
        ));
    let compiled = dag.compile(&budget).unwrap();

    // Output mask strictly inside tile (1, 1) with margin >= halo radius => only tile (1, 1) required!
    let out_mask = from_rect(
        (256, 256),
        RectU32::new(72, 72, 16, 16).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let plan = compiled
        .plan_backward(
            &out_mask,
            &caps,
            Some(&byte_map),
            RangeCoalescer::default(),
            Some(16 * 4096),
            &budget,
        )
        .unwrap();
    assert_eq!(plan.required_source_tiles, vec![(1, 1)]);
    assert_eq!(
        plan.required_byte_ranges,
        vec![ByteRange::new(5 * 4096, 4096).unwrap()]
    );
}

#[test]
fn facade_u16_sub16_bit_depth_and_guards() {
    // (a) U16 Rgb with B12 scales cleanly by 4095 rather than 65_535.
    let fmt12 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B12, false).unwrap();
    let spec12 = ImageSpec::new(4, 4, fmt12).unwrap();
    let mut data12 = Vec::with_capacity(4 * 4 * 3 * 2);
    for _ in 0..(4 * 4 * 3) {
        data12.extend_from_slice(&4095u16.to_ne_bytes());
    }
    let img12 = DecodedImage::new(spec12, DecodeCapabilities::default(), data12).unwrap();
    let rgba = img12.to_rgba_f32().unwrap();
    assert!((rgba[0][0] - 1.0).abs() < 1e-5);
    let round = DecodedImage::from_rgba_f32(img12.spec.clone(), img12.capabilities, &rgba).unwrap();
    let first = u16::from_ne_bytes([round.data[0], round.data[1]]);
    assert_eq!(first, 4095);

    let ctx = ImgContext::default_context().unwrap();
    let store12 = ctx.store_from_decoded(&img12).unwrap();
    let mask = from_rect(
        (4, 4),
        RectU32::new(0, 0, 4, 4).unwrap(),
        AlphaPrecision::U8,
        ctx.budget(),
    )
    .unwrap();
    ctx.execute_store_masked_pipeline(
        &store12,
        &mask,
        &OpChain::new().push(Op::Exposure { ev: 0.0 }),
    )
    .unwrap();
    let out12 = ctx
        .decoded_from_store(&store12, RepKind::Interleaved)
        .unwrap();
    assert_eq!(u16::from_ne_bytes([out12.data[0], out12.data[1]]), 4095);

    // (b) execute_store_masked_pipeline rejects unsupported formats even when mask is empty/identity.
    let cfa_fmt = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: libimg::core::CfaPattern::Rggb,
        },
        SampleType::U16,
        BitDepth::B12,
        false,
    )
    .unwrap();
    let cfa_store = libimg::store::ImageStore::new(
        ImageSpec::new(4, 4, cfa_fmt).unwrap(),
        ctx.budget().clone(),
    )
    .unwrap();
    let empty_mask = libimg::ir::Mask::new_empty((4, 4), AlphaPrecision::U8, ctx.budget()).unwrap();
    assert!(matches!(
        ctx.execute_store_masked_pipeline(&cfa_store, &empty_mask, &OpChain::new()),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // (c) decoded_from_store rejects RepKind::Planar.
    assert!(matches!(
        ctx.decoded_from_store(&store12, RepKind::Planar),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // (d) ImgContext::decode_bytes respects unregistered codecs without falling back to decode_auto.
    let rgba_img = make_rgba_image(8, 8);
    let png_bytes = encode_bytes(&rgba_img, CodecFormat::Png).unwrap();
    let mut ctx_no_png = ImgContext::default_context().unwrap();
    assert!(ctx_no_png.codecs_mut().unregister("png").is_some());
    assert!(matches!(
        ctx_no_png.decode_bytes(&png_bytes),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // (e) execute_masked_pipeline_with enforces budget.check_alloc_bytes(px * 16) before to_rgba_f32().
    let tight_ctx = ImgContext::new(ResourceBudget {
        max_live_bytes: 1024, // 16x16 RGBA U8 raw is 1024 B, but RGBA F32 is 4096 B > 1024 B
        max_total_bytes: 4096,
        ..ResourceBudget::default()
    })
    .unwrap();
    let img16 = make_rgba_image(16, 16);
    let mask16 =
        libimg::ir::Mask::new_empty((16, 16), AlphaPrecision::U8, tight_ctx.budget()).unwrap();
    assert!(matches!(
        tight_ctx.execute_masked_pipeline(&img16, &mask16, &OpChain::new()),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
}

#[test]
fn facade_exposes_libimg_ops_and_registry() {
    let ctx = ImgContext::default_context().unwrap();
    assert!(ctx.ops().get("srgb_to_linear").is_some());
    assert!(ctx.ops().get("porter_duff_over").is_some());
    assert!(ctx.ops().get("bilinear_resize").is_some());

    let mut buf = vec![[0.2, 0.4, 0.6, 1.0]; 4];
    let op = libimg::ops::Op::Invert;
    assert_eq!(op.kind(), libimg::OpKind::Point);
    op.apply_rgba_f32(2, 2, &mut buf).unwrap();
    assert!((buf[0][0] - 0.8).abs() < 1e-6);

    let (w, h, cropped) = (libimg::SpatialOp::Crop {
        x: 1,
        y: 0,
        width: 1,
        height: 2,
    })
    .apply_rgba_f32(2, 2, &buf)
    .unwrap();
    assert_eq!((w, h), (1, 2));
    assert_eq!(cropped.len(), 2);
}

fn make_rgba_f32_image(width: u32, height: u32, pixels: &[[f32; 4]]) -> DecodedImage {
    let fmt = PixelFormat::new(ChannelLayout::Rgba, SampleType::F32, BitDepth::B32, false).unwrap();
    let mut spec = ImageSpec::new(width, height, fmt).unwrap();
    spec.color = ColorInfo::srgb();
    DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), pixels).unwrap()
}

fn build_rich_smooth_chain() -> OpChain {
    OpChain::new()
        // Consecutive affine ops collapse into a single Affine4x4 stage:
        .push(Op::Exposure { ev: 0.35 })
        .push(Op::WhiteBalance {
            scales: [1.05, 1.0, 0.92],
        })
        .push(Op::ColorMatrix3x3 {
            matrix: [[0.9, 0.08, 0.02], [0.04, 0.92, 0.04], [0.02, 0.06, 0.92]],
        })
        .push(Op::Add {
            value: [0.03, 0.01, -0.02, 0.0],
        })
        .push(Op::Swizzle {
            order: [0, 1, 2, 3],
        })
        // Consecutive Clamps collapse:
        .push(Op::Clamp {
            min: [0.0; 4],
            max: [1.5; 4],
        })
        .push(Op::Clamp {
            min: [0.01; 4],
            max: [0.99; 4],
        })
        // Consecutive Gammas collapse:
        .push(Op::Gamma { gamma: [1.1; 4] })
        .push(Op::Gamma {
            gamma: [1.0 / 1.1; 4],
        })
        // Non-linear + LUT + tone ops:
        .push(Op::SrgbToLinear)
        .push(Op::Levels {
            in_min: [0.0; 4],
            in_max: [1.0; 4],
            gamma: [1.05; 4],
            out_min: [0.02; 4],
            out_max: [0.98; 4],
        })
        .push(Op::Lut1D {
            table: vec![0.02, 0.35, 0.72, 0.96],
        })
        .push(Op::LinearToSrgb)
        .push(Op::MaskLerp {
            target: [0.5, 0.4, 0.6, 1.0],
            amount: 0.15,
        })
}

fn build_rich_test_chain() -> OpChain {
    build_rich_smooth_chain().push(Op::Dither {
        levels: 256,
        seed: 0xC0FF_EE42,
    })
}

#[test]
fn facade_fused_vs_unfused_opchain_equivalence() {
    let smooth_chain = build_rich_smooth_chain();
    let smooth_compiled = smooth_chain.compile().unwrap();
    let chain = build_rich_test_chain();
    let compiled = chain.compile().unwrap();
    assert!(
        compiled.stage_count() < chain.len(),
        "expected algebraic fusion to collapse stages: compiled {} vs raw {}",
        compiled.stage_count(),
        chain.len()
    );

    let ctx = ImgContext::default_context().unwrap();

    for (w, h) in libimg_test::generators::ODD_DIMS {
        let src = libimg_test::generators::random_rgba_f32(w, h, u64::from(w) * 733 + u64::from(h));

        // Continuous (pre-Dither) fused vs unfused must agree within tight f32 tolerance.
        let mut smooth_unfused = Vec::with_capacity(src.len());
        for y in 0..h {
            for x in 0..w {
                let px = src[(y as usize) * (w as usize) + (x as usize)];
                smooth_unfused.push(smooth_chain.eval_unfused_pixel(x, y, px).unwrap());
            }
        }
        let mut smooth_fused = src.clone();
        for y in 0..h {
            let off = (y as usize) * (w as usize);
            smooth_compiled.eval_span_inplace(y, 0, &mut smooth_fused[off..off + (w as usize)]);
        }
        libimg_test::oracles::assert_rgba_f32_close(
            &smooth_fused,
            &smooth_unfused,
            1e-5,
            1e-6,
            &format!("fused_smooth_vs_unfused_{w}x{h}"),
        );

        // Reference unfused evaluation pixel-by-pixel (including discontinuous 256-level Dither,
        // where a ~1e-7 algebraic-fusion rounding delta can flip a single half-way tie by 1/255).
        let mut unfused = Vec::with_capacity(src.len());
        for y in 0..h {
            for x in 0..w {
                let px = src[(y as usize) * (w as usize) + (x as usize)];
                unfused.push(chain.eval_unfused_pixel(x, y, px).unwrap());
            }
        }

        // Direct compiled span execution.
        let mut fused_span = src.clone();
        for y in 0..h {
            let off = (y as usize) * (w as usize);
            compiled.eval_span_inplace(y, 0, &mut fused_span[off..off + (w as usize)]);
        }
        libimg_test::oracles::assert_rgba_f32_close(
            &fused_span,
            &unfused,
            1.0 / 255.0 + 1e-6,
            1e-4,
            &format!("fused_span_vs_unfused_{w}x{h}"),
        );

        // Facade execute_masked_pipeline with Full F32 image & Full mask matches fused_span exactly.
        let img = make_rgba_f32_image(w, h, &src);
        let full_mask =
            libimg::ir::Mask::new_full((w, h), AlphaPrecision::U8, ctx.budget()).unwrap();
        let (pipelined, stats) = ctx
            .execute_masked_pipeline(&img, &full_mask, &chain)
            .unwrap();
        assert_eq!(stats.tiles_empty_skipped, 0);
        let out_f32 = pipelined.to_rgba_f32().unwrap();
        libimg_test::oracles::assert_rgba_f32_exact(
            &out_f32,
            &fused_span,
            &format!("facade_full_vs_fused_span_{w}x{h}"),
        );

        #[cfg(feature = "parallel")]
        {
            let par_exec = libimg::RayonExecutor::new(4).unwrap();
            let (par_out, par_stats) = ctx
                .execute_masked_pipeline_with(&img, &full_mask, &chain, &par_exec)
                .unwrap();
            assert_eq!(par_stats, stats);
            libimg_test::oracles::assert_rgba_f32_exact(
                &par_out.to_rgba_f32().unwrap(),
                &out_f32,
                &format!("parallel_vs_sequential_{w}x{h}"),
            );
        }
    }
}

#[test]
fn facade_sparse_vs_dense_mask_semantic_equivalence() {
    let (w, h) = (129u32, 127u32); // 3x2 grid of 64x64 tiles with non-tile-aligned edges
    let ctx = ImgContext::default_context().unwrap();
    let src = libimg_test::generators::random_rgba_f32(w, h, 0x5EA5_CA1E);
    let img = make_rgba_f32_image(w, h, &src);
    let chain = build_rich_test_chain();

    let mut mb = libimg::ir::MaskBuilder::new((w, h), AlphaPrecision::U8, ctx.budget()).unwrap();
    // Tile (0,0): Full
    mb.set_full(0, 0);

    // Tile (1,0): PartialBinary mixing coherent runs (rows 0..32) + dithered high-transition rows (32..64).
    let mut bin_tile = libimg::ir::BinaryTile::EMPTY;
    for y in 0..32u32 {
        for x in 8..48u32 {
            bin_tile.set(x, y, true);
        }
    }
    for y in 32..64u32 {
        for x in (0..64u32).step_by(2) {
            bin_tile.set(x ^ (y & 1), y, true);
        }
    }
    mb.set_binary(1, 0, bin_tile).unwrap();

    // Tile (2,0): Empty (default)

    // Tile (0,1): PartialAlpha mixing zero rows (0..16), full rows (16..32), and fringe alpha rows (32..63).
    let mut alpha_tile = [0u8; libimg::ir::MASK_TILE_PIXELS];
    for y in 16..32usize {
        for x in 0..64usize {
            alpha_tile[y * 64 + x] = 255;
        }
    }
    for y in 32..64usize {
        for x in 0..64usize {
            alpha_tile[y * 64 + x] = ((x * 4 + y) & 0xFF) as u8;
        }
    }
    mb.set_alpha_u8(0, 1, alpha_tile).unwrap();

    // Tile (1,1): Empty (default)

    // Tile (2,1): PartialAlpha on 1x63 edge corner tile.
    let mut corner_tile = [0u8; libimg::ir::MASK_TILE_PIXELS];
    for y in 0..63usize {
        corner_tile[y * 64] = ((y * 7) % 255) as u8;
    }
    mb.set_alpha_u8(2, 1, corner_tile).unwrap();

    let mask = mb.build(ctx.budget()).unwrap();
    let counts = mask.tile_counts();
    assert_eq!(counts.full, 1);
    assert_eq!(counts.partial_binary, 1);
    assert_eq!(counts.partial_alpha, 2);
    assert_eq!(counts.empty, 2);

    // Dense pixel-by-pixel reference using Mask::pixel_alpha_f32 + OpChain::eval_unfused_pixel.
    let mut dense_expected = Vec::with_capacity(src.len());
    for y in 0..h {
        for x in 0..w {
            let orig = src[(y as usize) * (w as usize) + (x as usize)];
            let a = mask.pixel_alpha_f32(x, y);
            if a <= 0.0 {
                dense_expected.push(orig);
            } else {
                let evaluated = chain.eval_unfused_pixel(x, y, orig).unwrap();
                if a >= 1.0 {
                    dense_expected.push(evaluated);
                } else {
                    dense_expected.push([
                        a.mul_add(evaluated[0] - orig[0], orig[0]),
                        a.mul_add(evaluated[1] - orig[1], orig[1]),
                        a.mul_add(evaluated[2] - orig[2], orig[2]),
                        a.mul_add(evaluated[3] - orig[3], orig[3]),
                    ]);
                }
            }
        }
    }

    // Sparse execution via facade execute_masked_pipeline.
    let (sparse_img, stats) = ctx.execute_masked_pipeline(&img, &mask, &chain).unwrap();
    assert_eq!(stats.tiles_empty_skipped, 2);
    assert_eq!(stats.tiles_full, 1);
    assert_eq!(stats.tiles_partial_binary, 1);
    assert_eq!(stats.tiles_partial_alpha, 2);
    assert!(stats.partial_binary_coherent_rows > 0);
    assert!(stats.partial_binary_branchless_rows > 0);
    assert!(stats.partial_alpha_zero_rows > 0);
    assert!(stats.partial_alpha_full_rows > 0);
    assert!(stats.partial_alpha_fringe_rows > 0);

    let sparse_f32 = sparse_img.to_rgba_f32().unwrap();
    libimg_test::oracles::assert_rgba_f32_close(
        &sparse_f32,
        &dense_expected,
        1e-5,
        1e-6,
        "sparse_vs_dense_masked_pipeline",
    );

    // Sparse execution via ImageStore execute_store_masked_pipeline.
    let store = ctx.store_from_decoded(&img).unwrap();
    let store_stats = ctx
        .execute_store_masked_pipeline(&store, &mask, &chain)
        .unwrap();
    assert_eq!(store_stats.tiles_empty_skipped, 2);
    assert_eq!(store_stats.tiles_full, 1);
    assert_eq!(store_stats.tiles_partial_binary, 1);
    assert_eq!(store_stats.tiles_partial_alpha, 2);
    let from_store = ctx
        .decoded_from_store(&store, RepKind::Interleaved)
        .unwrap()
        .to_rgba_f32()
        .unwrap();
    libimg_test::oracles::assert_rgba_f32_close(
        &from_store,
        &dense_expected,
        1e-5,
        1e-6,
        "store_sparse_vs_dense_masked_pipeline",
    );
}

#[test]
fn facade_fuzz_container_bombs_and_truncation_under_budget() {
    let strict_ctx = ImgContext::new(ResourceBudget::strict()).unwrap();
    let tiny_ctx = ImgContext::new(ResourceBudget {
        max_width: 128,
        max_height: 128,
        max_pixels: 4096,
        ..ResourceBudget::strict()
    })
    .unwrap();

    // Header bombs across PNG, JPEG, PNM, QOI, TIFF cycle must abort cleanly at preflight.
    let png_bomb = libimg_test::fuzz::build_png_header_bomb(50_000, 50_000, 8, 6, &[]);
    libimg_test::fuzz::assert_budget_exceeded(
        &strict_ctx.decode_bytes(&png_bomb).unwrap_err(),
        BudgetKind::Width,
    );

    let jpg_bomb = libimg_test::fuzz::build_jpeg_sof0_bomb(1024, 1024, 3);
    libimg_test::fuzz::assert_budget_exceeded(
        &tiny_ctx.decode_bytes(&jpg_bomb).unwrap_err(),
        BudgetKind::Width,
    );

    let pnm_bomb = libimg_test::fuzz::build_pnm_header_bomb("P6", 512, 512, 255);
    libimg_test::fuzz::assert_budget_exceeded(
        &tiny_ctx.decode_bytes(&pnm_bomb).unwrap_err(),
        BudgetKind::Width,
    );

    let qoi_bomb = libimg_test::fuzz::build_qoi_header_bomb(256, 256, 4);
    libimg_test::fuzz::assert_budget_exceeded(
        &tiny_ctx.decode_bytes(&qoi_bomb).unwrap_err(),
        BudgetKind::Width,
    );

    let tiff_cycle = libimg_test::fuzz::build_tiff_ifd_cycle(false);
    libimg_test::fuzz::assert_rejected_safely(
        strict_ctx.decode_bytes(&tiff_cycle),
        "tiff_ifd_cycle",
    );

    // Truncated and bit-flipped valid PNG/QOI payloads never panic.
    let valid = make_rgba_image(16, 16);
    for fmt in [CodecFormat::Png, CodecFormat::Qoi, CodecFormat::Pnm] {
        let bytes = strict_ctx.encode_bytes(&valid, fmt).unwrap();
        libimg_test::fuzz::assert_slice_source_within_budget(&bytes, strict_ctx.budget()).unwrap();
        for keep in [1usize, 4, 8, bytes.len() / 2, bytes.len().saturating_sub(1)] {
            let trunc = libimg_test::fuzz::truncate_bytes(&bytes, keep);
            libimg_test::fuzz::assert_rejected_safely(
                strict_ctx.decode_bytes(&trunc),
                &format!("{fmt:?}_trunc_{keep}"),
            );
        }
        for seed in 1..=3u64 {
            let mutated = libimg_test::fuzz::flip_bits(&bytes, seed, 4);
            let _ = strict_ctx.decode_bytes(&mutated);
        }
    }
}

#[cfg(all(feature = "dng", feature = "tiff"))]
#[test]
fn facade_dng_decode_develop_and_auto_routing() {
    use libimg::CfaPattern;
    use libimg::raw::{DngCompression, DngMetadata, DngWriteOptions, RawMosaicBuffer, encode_dng};

    let ctx = ImgContext::default_context().unwrap();
    let mut samples = Vec::with_capacity(16 * 16);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let v = match ((x & 1), (y & 1)) {
                (0, 0) => 1200u16,
                (1, 0) | (0, 1) => 2000u16,
                _ => 1600u16,
            };
            samples.push(v);
        }
    }
    let mosaic = RawMosaicBuffer::new(16, 16, CfaPattern::Rggb, BitDepth::B12, samples).unwrap();
    let mut meta = DngMetadata::from_mosaic(&mosaic).unwrap();
    meta.black_level = Some([0.0; 4]);
    meta.white_level = Some([4095.0; 4]);
    meta.as_shot_neutral = Some([0.6, 1.0, 0.8]);

    let dng_bytes = encode_dng(
        &mosaic,
        &meta,
        &DngWriteOptions {
            compression: DngCompression::LosslessJpeg,
            emit_subifd_preview: true,
            ..DngWriteOptions::default()
        },
    )
    .unwrap();

    // Auto-detection routes DNG bytes to CodecFormat::Dng (not plain TIFF)
    let (detected, auto_img) = libimg::decode_auto(&dng_bytes, ctx.budget()).unwrap();
    assert_eq!(detected, CodecFormat::Dng);
    assert_eq!(auto_img.spec.width, 16);
    assert_eq!(auto_img.spec.height, 16);

    // ImgContext::decode_bytes + develop_dng match
    let ctx_img = ctx.decode_bytes(&dng_bytes).unwrap();
    assert_eq!(ctx_img.data, auto_img.data);

    let custom_params = libimg::raw::DevelopParams::from_dng_metadata(&meta, None).unwrap();
    let dev_img = libimg::develop_dng(&dng_bytes, &custom_params, ctx.budget()).unwrap();
    assert_eq!(dev_img.data, auto_img.data);

    // Regular RGB TIFF still routes to CodecFormat::Tiff
    let rgb_img = make_rgba_image(8, 8);
    let tiff_bytes = encode_bytes(&rgb_img, CodecFormat::Tiff).unwrap();
    let (tiff_fmt, _) = libimg::decode_auto(&tiff_bytes, ctx.budget()).unwrap();
    assert_eq!(tiff_fmt, CodecFormat::Tiff);

    // Malformed DNG with valid 2x2 preview thumbnail in IFD0 and invalid CFA SubIFD
    // must NOT silently fall back to decode_tiff via decode_auto.
    let mut malformed_preview_dng = dng_bytes.clone();
    let pattern_needle = [
        0x8Du8, 0x82, 0x03, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x02, 0x00,
    ];
    let pos = malformed_preview_dng
        .windows(pattern_needle.len())
        .position(|w| w == pattern_needle)
        .expect("CFARepeatPatternDim tag present");
    malformed_preview_dng[pos + 8..pos + 12].copy_from_slice(&[3, 0, 3, 0]);
    assert!(libimg::raw::looks_like_dng(&malformed_preview_dng));
    assert!(libimg::decode_auto(&malformed_preview_dng, ctx.budget()).is_err());
    assert!(ctx.decode_bytes(&malformed_preview_dng).is_err());
}

#[test]
fn facade_simd_toggle_keeps_safe_and_simd_pipelines_equivalent() {
    let safe_ctx = ImgContext::default_context().unwrap();
    assert!(!safe_ctx.simd_enabled());
    let simd_ctx = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(true);
    assert_eq!(simd_ctx.simd_enabled(), libimg::CpuBackend::simd_compiled());

    let (w, h) = (73u32, 67u32);
    for (layout, ch) in [(ChannelLayout::Rgb, 3usize), (ChannelLayout::Rgba, 4usize)] {
        let fmt = PixelFormat::new(layout, SampleType::U8, BitDepth::B8, false).unwrap();
        let spec = ImageSpec::new(w, h, fmt).unwrap();
        let data: Vec<u8> = (0..(w * h) as usize * ch)
            .map(|i| ((i.wrapping_mul(53).wrapping_add(11)) & 0xFF) as u8)
            .collect();
        let img = DecodedImage::new(spec.clone(), DecodeCapabilities::default(), data).unwrap();

        // Exact u8 -> f32 -> u8 round-trip under both safe and SIMD contexts.
        let rt_simd = simd_ctx
            .image_from_rgba_f32(
                spec.clone(),
                img.capabilities,
                &simd_ctx.image_to_rgba_f32(&img).unwrap(),
            )
            .unwrap();
        assert_eq!(rt_simd.data, img.data, "layout={layout:?}");

        // Masked OpChain parity (<= 1 LSB across FMA rounding).
        let chain = OpChain::new()
            .push(Op::Exposure { ev: 0.25 })
            .push(Op::WhiteBalance {
                scales: [1.04, 1.0, 0.96],
            })
            .push(Op::ColorMatrix3x3 {
                matrix: [[1.02, -0.01, 0.0], [0.0, 1.01, -0.01], [-0.01, 0.0, 1.03]],
            })
            .push(Op::Fma {
                mul: [0.98, 0.99, 1.01, 1.0],
                add: [0.005, 0.0, -0.005, 0.0],
            });
        let mask = libimg::Mask::new_full((w, h), AlphaPrecision::U8, safe_ctx.budget()).unwrap();
        let (safe_out, safe_st) = safe_ctx
            .execute_masked_pipeline(&img, &mask, &chain)
            .unwrap();
        let (simd_out, simd_st) = simd_ctx
            .execute_masked_pipeline(&img, &mask, &chain)
            .unwrap();
        assert_eq!(safe_st, simd_st);
        assert!(
            safe_out
                .data
                .iter()
                .zip(simd_out.data.iter())
                .all(|(&a, &b)| a.abs_diff(b) <= 1),
            "opchain parity failed for {layout:?}"
        );

        // Separable Gaussian blur parity (<= 1 LSB).
        let blur = libimg::SpatialOp::SeparableGaussian {
            sigma: 1.5,
            border: libimg::BorderMode::Clamp,
        };
        let safe_blur = safe_ctx.execute_spatial_pipeline(&img, &blur).unwrap();
        let simd_blur = simd_ctx.execute_spatial_pipeline(&img, &blur).unwrap();
        assert!(
            safe_blur
                .data
                .iter()
                .zip(simd_blur.data.iter())
                .all(|(&a, &b)| a.abs_diff(b) <= 1),
            "blur parity failed for {layout:?}"
        );

        // Streaming pipeline parity with SIMD enabled.
        let png = safe_ctx.encode_bytes(&img, CodecFormat::Png).unwrap();
        let safe_buf = libimg::SharedBuffer::new();
        let simd_buf = libimg::SharedBuffer::new();
        {
            let mut safe_sink =
                libimg::StreamEncoderSink::new(safe_buf.clone(), CodecFormat::Pnm).unwrap();
            libimg::StreamPipeline::new(safe_ctx.budget().clone())
                .unwrap()
                .with_simd_enabled(false)
                .with_pre_ops(chain.clone())
                .with_spatial(libimg::StreamSpatial::Op(blur.clone()))
                .execute_reader(png.as_slice(), &mut safe_sink)
                .unwrap();
        }
        {
            let mut simd_sink =
                libimg::StreamEncoderSink::new(simd_buf.clone(), CodecFormat::Pnm).unwrap();
            libimg::StreamPipeline::new(simd_ctx.budget().clone())
                .unwrap()
                .with_simd_enabled(true)
                .with_pre_ops(chain)
                .with_spatial(libimg::StreamSpatial::Op(blur))
                .execute_reader(png.as_slice(), &mut simd_sink)
                .unwrap();
        }
        let s_dec = safe_ctx.decode_bytes(&safe_buf.take()).unwrap();
        let v_dec = safe_ctx.decode_bytes(&simd_buf.take()).unwrap();
        assert!(
            s_dec
                .data
                .iter()
                .zip(v_dec.data.iter())
                .all(|(&a, &b)| a.abs_diff(b) <= 1),
            "stream parity failed for {layout:?}"
        );
    }

    // `execute_spatial_pipeline` enforces peak simultaneously-live `src + dst + scratch` against
    // `ResourceBudget::max_live_bytes`, while clamping strip blur scratch to `min(taps, sh)` rows.
    let strip_spec = ImageSpec::new(65_536, 1, PixelFormat::RGB8).unwrap();
    let strip_img = DecodedImage {
        spec: strip_spec,
        data: vec![120u8; 65_536 * 3],
        capabilities: DecodeCapabilities::default(),
        gain_map: None,
    };
    let big_box = libimg::SpatialOp::BoxBlur {
        radius: 512,
        border: libimg::BorderMode::Clamp,
    };
    // `src` (1 MiB) + `dst` (1 MiB) + `1`-row clamped ring (1 MiB) = 3 MiB fits in an 8 MiB budget
    // (previously a `1025 * sw` ring would have requested 1 GiB).
    let strip_budget = ResourceBudget {
        max_width: 65_536,
        max_height: 65_536,
        max_pixels: 1_000_000,
        max_live_bytes: 8 * 1024 * 1024,
        ..ResourceBudget::default()
    };
    for enabled in [false, true] {
        let out = ImgContext::new(strip_budget.clone())
            .unwrap()
            .with_simd_enabled(enabled)
            .execute_spatial_pipeline(&strip_img, &big_box)
            .unwrap();
        assert_eq!((out.spec.width, out.spec.height), (65_536, 1));
        assert!(out.data.iter().all(|&b| b == 120));
    }

    // Peak `src + dst + scratch` > `max_live_bytes` rejects deterministically with `BudgetExceeded`
    // even when `src_f32_bytes` and `dst_f32_bytes` each individually fit.
    let mid_spec = ImageSpec::new(1024, 512, PixelFormat::RGB8).unwrap();
    let mid_img = DecodedImage {
        spec: mid_spec,
        data: vec![90u8; 1024 * 512 * 3],
        capabilities: DecodeCapabilities::default(),
        gain_map: None,
    };
    // `src_f32` = 8 MiB, `dst_f32` = 8 MiB (each < 12 MiB), but `src + dst + ring` > 16 MiB.
    let tight_budget = ResourceBudget {
        max_live_bytes: 12 * 1024 * 1024,
        ..ResourceBudget::default()
    };
    for enabled in [false, true] {
        let err = ImgContext::new(tight_budget.clone())
            .unwrap()
            .with_simd_enabled(enabled)
            .execute_spatial_pipeline(
                &mid_img,
                &libimg::SpatialOp::SeparableGaussian {
                    sigma: 2.0,
                    border: libimg::BorderMode::Clamp,
                },
            )
            .unwrap_err();
        assert!(matches!(err, ImgError::BudgetExceeded { .. }));
    }
    // Non-clamp `Reflect` blur allocates a full `src_f32` (8 MiB) `tmp` buffer -> 24 MiB peak > 20 MiB.
    let reflect_tight = ResourceBudget {
        max_live_bytes: 20 * 1024 * 1024,
        ..ResourceBudget::default()
    };
    let err = ImgContext::new(reflect_tight)
        .unwrap()
        .execute_spatial_pipeline(
            &mid_img,
            &libimg::SpatialOp::BoxBlur {
                radius: 2,
                border: libimg::BorderMode::Reflect,
            },
        )
        .unwrap_err();
    assert!(matches!(err, ImgError::BudgetExceeded { .. }));

    // Multi-worker clamped SIMD blur also accounts for per-worker ring buffers (`8 * ring_rows`).
    #[cfg(all(feature = "simd", feature = "parallel"))]
    {
        let par8 = libimg::RayonExecutor::new(8).unwrap();
        let wide_box = libimg::SpatialOp::BoxBlur {
            radius: 64,
            border: libimg::BorderMode::Clamp,
        };
        // 1 worker: 8 MiB + 8 MiB + (129 * 1024 * 16 = 2.016 MiB) = 18.02 MiB <= 22 MiB (fits);
        // 8 workers (capped by 512/64 = 8 bands): 16 MiB + 8 * 2.016 MiB = 32.13 MiB > 22 MiB.
        let par_budget = ResourceBudget {
            max_live_bytes: 22 * 1024 * 1024,
            ..ResourceBudget::default()
        };
        let simd_par_ctx = ImgContext::new(par_budget).unwrap().with_simd_enabled(true);
        assert!(
            simd_par_ctx
                .execute_spatial_pipeline(&mid_img, &wide_box)
                .is_ok()
        );
        let par_err = simd_par_ctx
            .execute_spatial_pipeline_with(&mid_img, &wide_box, &par8)
            .unwrap_err();
        assert!(matches!(par_err, ImgError::BudgetExceeded { .. }));
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn facade_wgpu_opchain_matches_cpu_and_records_zero_silent_readbacks() {
    libimg::wgpu::shaders::validate_all_shaders().unwrap();

    let adapter = libimg::probe_default_adapter()
        .expect("wgpu adapter (e.g. Vulkan Lavapipe) must be discoverable");
    assert!(!adapter.adapter.is_empty());
    assert!(!adapter.backend.is_empty());

    let gpu = libimg::WgpuBackend::new().unwrap();
    let ctx = ImgContext::default_context().unwrap();

    // Non-multiple-of-16 and multi-tile dimensions (85x69) exercise workgroup and mask tile edges.
    let (w, h) = (85u32, 69u32);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            rgba.push(((x * 255) / (w - 1)) as u8);
            rgba.push(((y * 255) / (h - 1)) as u8);
            rgba.push((((x + y) * 197) % 256) as u8);
            rgba.push((40 + ((x * 7 + y * 13) % 216)) as u8);
        }
    }
    let img = DecodedImage {
        spec: ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap(),
        data: rgba,
        capabilities: DecodeCapabilities::default(),
        gain_map: None,
    };

    let chain = libimg::OpChain::new()
        .push(libimg::Op::SrgbToLinear)
        .push(libimg::Op::Exposure { ev: 0.45 })
        .push(libimg::Op::WhiteBalance {
            scales: [1.06, 1.0, 0.94],
        })
        .push(libimg::Op::Clamp {
            min: [0.0; 4],
            max: [1.0; 4],
        })
        .push(libimg::Op::LinearToSrgb);

    // 1. Full mask: single final readback (`d2h_bytes == dst_bytes`), <= 1 LSB vs CPU.
    let full = libimg::Mask::new_full((w, h), libimg::AlphaPrecision::U8, ctx.budget()).unwrap();
    let (cpu_full, _) = ctx.execute_masked_pipeline(&img, &full, &chain).unwrap();
    let (gpu_full, stats_full) = ctx
        .execute_wgpu_masked_pipeline(&gpu, &img, &full, &chain)
        .unwrap();
    assert_eq!(gpu_full.spec, img.spec);
    assert_eq!(stats_full.readback_count, 1);
    assert_eq!(stats_full.d2h_bytes, (w * h * 4) as u64);
    assert!(stats_full.h2d_bytes > 0);
    assert!(stats_full.vram_peak_bytes > 0);
    assert_eq!(stats_full.vram_live_bytes, 0);
    let max_diff_full = cpu_full
        .data
        .iter()
        .zip(&gpu_full.data)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff_full <= 1,
        "full-mask RGBA8 expected <= 1 LSB vs CPU, got {max_diff_full}"
    );

    // 2. Partial mixed mask (Full + Empty + PartialAlpha): masked lerp runs on GPU, 1 readback.
    let mut mb =
        libimg::MaskBuilder::new((w, h), libimg::AlphaPrecision::U8, ctx.budget()).unwrap();
    mb.set_full(0, 0);
    let mut alpha_tile = [0u8; 64 * 64];
    for (i, slot) in alpha_tile.iter_mut().enumerate() {
        *slot = ((i * 37) % 256) as u8;
    }
    mb.set_alpha_u8(1, 0, alpha_tile).unwrap();
    let partial = mb.build(ctx.budget()).unwrap();
    let (cpu_part, _) = ctx.execute_masked_pipeline(&img, &partial, &chain).unwrap();
    let (gpu_part, stats_part) = ctx
        .execute_wgpu_masked_pipeline(&gpu, &img, &partial, &chain)
        .unwrap();
    assert_eq!(stats_part.readback_count, 1);
    assert_eq!(stats_part.d2h_bytes, (w * h * 4) as u64);
    assert_eq!(stats_part.vram_live_bytes, 0);
    let max_diff_part = cpu_part
        .data
        .iter()
        .zip(&gpu_part.data)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff_part <= 1,
        "partial-mask RGBA8 expected <= 1 LSB vs CPU, got {max_diff_part}"
    );

    // 3. Empty mask: short-circuits with zero GPU transfers and exact byte identity.
    let empty = libimg::Mask::new_empty((w, h), libimg::AlphaPrecision::U8, ctx.budget()).unwrap();
    let (gpu_empty, stats_empty) = ctx
        .execute_wgpu_masked_pipeline(&gpu, &img, &empty, &chain)
        .unwrap();
    assert_eq!(gpu_empty.data, img.data);
    assert_eq!(stats_empty.d2h_bytes, 0);
    assert_eq!(stats_empty.readback_count, 0);

    // 4. Budget enforcement: tight `max_live_bytes` rejects both packed-U8 GPU VRAM and RGBA16 host peak.
    let tight_ctx = ImgContext::new(ResourceBudget {
        max_live_bytes: 16 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let err_u8 = tight_ctx
        .execute_wgpu_masked_pipeline(&gpu, &img, &full, &chain)
        .unwrap_err();
    assert!(matches!(err_u8, ImgError::BudgetExceeded { .. }));

    let img16 = DecodedImage {
        spec: ImageSpec::new(w, h, PixelFormat::RGBA16).unwrap(),
        data: vec![128u8; (w * h * 8) as usize],
        capabilities: DecodeCapabilities::default(),
        gain_map: None,
    };
    let tight16_ctx = ImgContext::new(ResourceBudget {
        // Single `f32` buffer is 85*69*16 = 93_840 B (< 120 KiB), but `src + dst` = 187_680 B (> 120 KiB).
        max_live_bytes: 120 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let err_16 = tight16_ctx
        .execute_wgpu_masked_pipeline(&gpu, &img16, &full, &chain)
        .unwrap_err();
    assert!(matches!(err_16, ImgError::BudgetExceeded { .. }));

    // 5. Exact peak VRAM budget fits `execute_wgpu_masked_pipeline`, while a second-stage realloc
    //    via `execute_chain_packed_u8_pinned` growing a small staging ring trips `TotalBytes`.
    let exact_ctx = ImgContext::new(ResourceBudget {
        max_live_bytes: stats_full.vram_peak_bytes,
        max_total_bytes: stats_full.vram_peak_bytes,
        ..ResourceBudget::default()
    })
    .unwrap();
    assert!(
        exact_ctx
            .execute_wgpu_masked_pipeline(&gpu, &img, &full, &chain)
            .is_ok()
    );
    let mut small_ring = libimg::PinnedStagingRing::new(&gpu, 64, 64, ctx.budget()).unwrap();
    let total_err = gpu
        .execute_chain_packed_u8_pinned(
            &mut small_ring,
            libimg::PackedU8Input {
                width: 8,
                height: 8,
                channels: 4,
                bytes: &[0u8; 256],
            },
            &[],
            &ResourceBudget {
                max_live_bytes: 600,
                max_total_bytes: 600,
                ..ResourceBudget::default()
            },
        )
        .unwrap_err();
    small_ring.destroy();
    assert!(
        matches!(
            total_err,
            ImgError::BudgetExceeded {
                kind: libimg::BudgetKind::TotalBytes,
                ..
            }
        ),
        "expected TotalBytes, got {total_err:?}"
    );
}

#[test]
fn img_context_lazy_cow_registries_isolate_mutations_and_bypass_fast_path() {
    let spec = ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap();
    let pixels = vec![
        10u8, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 1, 2, 3, 255,
    ];
    let png = libimg::codec::encode_png(&spec, &pixels).unwrap();

    let ctx_before = libimg::ImgContext::default_context().unwrap();
    let mut ctx_mut = libimg::ImgContext::default_context().unwrap();
    let ctx_cloned_before = ctx_mut.clone();

    let initial_codecs = ctx_before.codecs().list().len();
    let initial_ops = ctx_before.ops().list().len();
    assert!(initial_codecs > 0 && initial_ops > 0);
    let first_op_id = ctx_before.ops().list()[0].id.clone();

    // Unregistering a built-in codec and op on `ctx_mut` clones only `ctx_mut`'s registries.
    assert!(ctx_mut.unregister_codec("png").is_some());
    assert!(ctx_mut.ops_mut().unregister(&first_op_id).is_some());
    assert_eq!(ctx_mut.codecs().list().len(), initial_codecs - 1);
    assert_eq!(ctx_mut.ops().list().len(), initial_ops - 1);

    // `ctx_mut.decode_bytes` must bypass the unmodified default fast path and reject PNG.
    assert!(matches!(
        ctx_mut.decode_bytes(&png),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        ctx_mut.decode_bytes_as_id(&png, "png"),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Direct `codecs_mut().unregister(...)` also disables the default fast path.
    let mut ctx_direct = libimg::ImgContext::default_context().unwrap();
    assert!(ctx_direct.codecs_mut().unregister("png").is_some());
    assert!(matches!(
        ctx_direct.decode_bytes(&png),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Cloning after mutation preserves the mutation independently of later changes.
    let ctx_cloned_after = ctx_mut.clone();
    assert!(ctx_mut.unregister_codec("qoi").is_some());
    assert!(ctx_cloned_after.codecs().get("png").is_none());
    assert!(ctx_cloned_after.codecs().get("qoi").is_some());

    // Pre-existing, pre-mutation-cloned, and freshly created contexts remain untouched.
    let ctx_after = libimg::ImgContext::default_context().unwrap();
    for other in [&ctx_before, &ctx_cloned_before, &ctx_after] {
        assert_eq!(other.codecs().list().len(), initial_codecs);
        assert_eq!(other.ops().list().len(), initial_ops);
        assert!(other.ops().get(&first_op_id).is_some());
        let decoded = other.decode_bytes(&png).unwrap();
        assert_eq!(decoded.data, pixels);
    }

    // Invalid budget is still rejected eagerly by `ImgContext::new`.
    let bad_budget = ResourceBudget {
        max_width: 0,
        ..ResourceBudget::default()
    };
    assert!(libimg::ImgContext::new(bad_budget).is_err());
}

#[test]
fn simd_decode_forwarding_matches_safe_across_entrypoints_and_odd_dims() {
    use libimg::codec::{
        ExrCompression, ExrEncodeOptions, ImageFrame, ImageSequence, encode_exr_with_options,
        encode_frames,
    };
    use libimg::io::{SliceSource, StreamSource};

    let budget = ResourceBudget::default();
    let safe_ctx = libimg::ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(false);
    let simd_ctx = libimg::ImgContext::new(budget)
        .unwrap()
        .with_simd_enabled(true);
    assert!(!safe_ctx.simd_enabled());
    assert_eq!(simd_ctx.simd_enabled(), libimg::CpuBackend::simd_compiled());

    let mk_rgb8 = |w: u32, h: u32, seed: u8| -> DecodedImage {
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                data.push(((x * 37 + y * 17) as u8).wrapping_add(seed));
                data.push(((x * 13 + y * 53) as u8).wrapping_add(seed.wrapping_mul(3)));
                data.push(((x * 71 + y * 29) as u8).wrapping_add(seed.wrapping_mul(7)));
            }
        }
        let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
    };

    let check_still = |label: &str, bytes: &[u8], fmt: CodecFormat| {
        let a_safe = safe_ctx.decode_bytes(bytes).unwrap();
        let a_simd = simd_ctx.decode_bytes(bytes).unwrap();
        let b_safe = safe_ctx.decode_bytes_as(bytes, fmt).unwrap();
        let b_simd = simd_ctx.decode_bytes_as(bytes, fmt).unwrap();
        let c_safe = safe_ctx.decode_bytes_as_id(bytes, fmt.id()).unwrap();
        let c_simd = simd_ctx.decode_bytes_as_id(bytes, fmt.id()).unwrap();
        for (tag, got) in [
            ("decode_bytes", &a_simd),
            ("decode_bytes_as(safe)", &b_safe),
            ("decode_bytes_as(simd)", &b_simd),
            ("decode_bytes_as_id(safe)", &c_safe),
            ("decode_bytes_as_id(simd)", &c_simd),
        ] {
            assert_eq!(got.spec, a_safe.spec, "{label} {tag}: spec");
            assert_eq!(got.data, a_safe.data, "{label} {tag}: data");
        }
    };

    let check_frames = |label: &str, bytes: &[u8]| {
        let s_safe = safe_ctx.decode_frames(bytes).unwrap();
        let s_simd = simd_ctx.decode_frames(bytes).unwrap();
        let (sl_safe, _) = safe_ctx
            .decode_frames_source(&SliceSource::new(bytes))
            .unwrap();
        let (sl_simd, _) = simd_ctx
            .decode_frames_source(&SliceSource::new(bytes))
            .unwrap();
        let (st_safe, _) = safe_ctx
            .decode_frames_source(&StreamSource::new(Cursor::new(bytes.to_vec())))
            .unwrap();
        let (st_simd, _) = simd_ctx
            .decode_frames_source(&StreamSource::new(Cursor::new(bytes.to_vec())))
            .unwrap();
        for (tag, got) in [
            ("decode_frames(simd)", &s_simd),
            ("slice(safe)", &sl_safe),
            ("slice(simd)", &sl_simd),
            ("stream(safe)", &st_safe),
            ("stream(simd)", &st_simd),
        ] {
            assert_eq!(got.frames.len(), s_safe.frames.len(), "{label} {tag}: len");
            for (i, (fg, fr)) in got.frames.iter().zip(&s_safe.frames).enumerate() {
                assert_eq!(fg.image.spec, fr.image.spec, "{label} {tag} f{i}: spec");
                assert_eq!(fg.image.data, fr.image.data, "{label} {tag} f{i}: data");
            }
        }
    };

    for (w, h) in [(1u32, 1u32), (3, 5), (19, 13), (37, 29)] {
        let img = mk_rgb8(w, h, 11);
        for fmt in [CodecFormat::Jpeg, CodecFormat::Webp] {
            let enc = safe_ctx.encode_bytes(&img, fmt).unwrap();
            check_still(&format!("{fmt:?} {w}x{h}"), &enc, fmt);
        }

        // OpenEXR ZIP and PIZ (RGBA_F32).
        let mut fdata = Vec::with_capacity((w * h * 16) as usize);
        for y in 0..h {
            for x in 0..w {
                for v in [
                    (x as f32 + 0.25) / (w as f32),
                    (y as f32 + 0.5) / (h as f32),
                    ((x ^ y) as f32) * 0.03125,
                    1.0f32,
                ] {
                    fdata.extend_from_slice(&v.to_ne_bytes());
                }
            }
        }
        let fspec = ImageSpec::new(w, h, PixelFormat::RGBA_F32).unwrap();
        for compression in [ExrCompression::Zip, ExrCompression::Piz] {
            let enc =
                encode_exr_with_options(&fspec, &fdata, ExrEncodeOptions { compression }).unwrap();
            check_still(
                &format!("Exr({compression:?}) {w}x{h}"),
                &enc,
                CodecFormat::Exr,
            );
        }

        #[cfg(feature = "avif")]
        {
            use libimg::codec::{AvifBitDepth, AvifEncodeOptions, encode_avif_with_options};
            for bit_depth in [AvifBitDepth::Eight, AvifBitDepth::Ten] {
                let enc = encode_avif_with_options(
                    &img.spec,
                    &img.data,
                    AvifEncodeOptions {
                        quality: 75.0,
                        speed: 10,
                        bit_depth,
                        ..AvifEncodeOptions::default()
                    },
                )
                .unwrap();
                check_still(
                    &format!("Avif({bit_depth:?}) {w}x{h}"),
                    &enc,
                    CodecFormat::Avif,
                );
            }
        }
    }

    // Multi-frame WebP and AVIF (`avis`) through `decode_frames` & `decode_frames_source`.
    let mut f0 = ImageFrame::new(mk_rgb8(19, 13, 3));
    f0.delay_ms = 40;
    let mut f1 = ImageFrame::new(mk_rgb8(19, 13, 97));
    f1.delay_ms = 60;
    let seq = ImageSequence::new(19, 13, vec![f0, f1]).unwrap();
    let webp_anim = encode_frames(&seq, CodecFormat::Webp).unwrap();
    check_frames("Webp anim 19x13", &webp_anim);

    #[cfg(feature = "avif")]
    {
        use libimg::codec::{AvifEncodeOptions, encode_avif_frames_with_options};
        let avis = encode_avif_frames_with_options(
            &seq,
            AvifEncodeOptions {
                quality: 75.0,
                speed: 10,
                ..AvifEncodeOptions::default()
            },
        )
        .unwrap();
        check_frames("Avif avis 19x13", &avis);
    }
}
