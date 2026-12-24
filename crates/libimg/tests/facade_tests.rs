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
    assert!(ctx.codecs().get("png").is_some());
    assert!(ctx.codecs().get("qoi").is_some());
    assert!(ctx.codecs().get("pnm").is_some());
    assert!(ctx.codecs().get("jpeg").is_some());
    assert!(ctx.codecs().get("raw").is_some());
    assert!(!ctx.ops().list().is_empty());
    let _caps = ctx.backend().capabilities;

    let img = make_rgba_image(48, 32);
    for fmt in [CodecFormat::Png, CodecFormat::Qoi, CodecFormat::Pnm] {
        let encoded = encode_bytes(&img, fmt).unwrap();
        let decoded = decode_bytes(&encoded).unwrap();
        assert_eq!(decoded.spec.width, 48);
        assert_eq!(decoded.spec.height, 32);
        assert_eq!(decoded.data, img.data);
    }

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
    for px in noise.chunks_exact_mut(4) {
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
