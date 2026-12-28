use std::collections::HashSet;

use libimg_codec::{
    CodecCapabilities, CodecFormat, ContainerKind, FORMAT_DESCRIPTORS, ImageBufferSink, RowSink,
    TileRect, TileSink, codec_feature_enabled, register_builtin_codecs,
    sequence_format_for_container,
};
use libimg_core::{
    BitDepth, ChannelLayout, CodecRegistry, DecodeCapabilities, ImageSpec, ImgError, PixelFormat,
    ResourceBudget, SampleType,
};

#[test]
fn format_descriptors_invariants_and_lookups() {
    assert_eq!(FORMAT_DESCRIPTORS, CodecFormat::all_descriptors());
    assert_eq!(
        FORMAT_DESCRIPTORS.len(),
        if cfg!(feature = "jxl") { 19 } else { 18 }
    );
    assert_eq!(CodecFormat::all().len(), FORMAT_DESCRIPTORS.len());

    let mut reg = CodecRegistry::new();
    register_builtin_codecs(&mut reg).unwrap();

    let mut ids = HashSet::new();
    for (idx, desc) in FORMAT_DESCRIPTORS.iter().enumerate() {
        assert_eq!(desc.format as usize, idx);
        assert_eq!(CodecFormat::all()[idx], desc.format);
        assert_eq!(desc.format.as_descriptor(), desc);
        assert_eq!(desc.format.id(), desc.id);
        assert!(ids.insert(desc.id), "duplicate id {}", desc.id);
        assert_eq!(desc.enabled, codec_feature_enabled!(desc.format));
        assert!(desc.format_capabilities.contains(desc.capabilities));
        assert_eq!(desc.can_decode(), desc.enabled);
        assert_eq!(CodecFormat::from_id(desc.id), Some(desc.format));
        assert_eq!(
            CodecFormat::from_id(&desc.id.to_ascii_uppercase()),
            Some(desc.format)
        );
        assert_eq!(CodecFormat::from_id(&format!(".{}", desc.id)), None);

        for &ext in desc.extensions {
            assert_eq!(CodecFormat::from_extension(ext), Some(desc.format));
            assert_eq!(
                CodecFormat::from_extension(&format!(".{}", ext.to_ascii_uppercase())),
                Some(desc.format)
            );
            assert_eq!(CodecFormat::from_id(ext), Some(desc.format));
        }
        for &alias in desc.id_aliases {
            assert_eq!(CodecFormat::from_id(alias), Some(desc.format));
        }

        let info = desc.to_codec_info().unwrap();
        if desc.enabled {
            assert_eq!(reg.get(desc.id), Some(&info));
        } else {
            assert!(reg.get(desc.id).is_none());
            assert!(!desc.can_encode());
            assert!(!desc.can_decode_sequence());
            assert!(!desc.can_encode_sequence());
        }
    }

    // Headerless `.raw` stays excluded from `from_extension`, while IDs/aliases resolve.
    assert_eq!(CodecFormat::from_extension("raw"), None);
    assert_eq!(CodecFormat::from_extension(".raw"), None);
    assert_eq!(CodecFormat::from_id("raw"), Some(CodecFormat::Raw));
    assert_eq!(CodecFormat::from_id("BAYER"), Some(CodecFormat::Raw));
    assert_eq!(CodecFormat::from_id("OpenEXR"), Some(CodecFormat::Exr));
    assert_eq!(
        CodecFormat::from_id("farbfeld"),
        Some(CodecFormat::Farbfeld)
    );
    assert_eq!(CodecFormat::from_extension("pbm"), Some(CodecFormat::Pnm));
    assert_eq!(CodecFormat::from_extension("..png"), None);

    // Sequence container lookup is independent of active feature flags.
    assert_eq!(
        sequence_format_for_container(ContainerKind::Gif),
        Some(CodecFormat::Gif)
    );
    assert_eq!(
        sequence_format_for_container(ContainerKind::Png),
        Some(CodecFormat::Png)
    );
    assert_eq!(
        sequence_format_for_container(ContainerKind::Webp),
        Some(CodecFormat::Webp)
    );
    assert_eq!(
        sequence_format_for_container(ContainerKind::Isobmff),
        Some(CodecFormat::Avif)
    );
    assert_eq!(
        sequence_format_for_container(ContainerKind::Tiff),
        Some(CodecFormat::Tiff)
    );
    assert_eq!(sequence_format_for_container(ContainerKind::Jpeg), None);
    assert_eq!(sequence_format_for_container(ContainerKind::Jxl), None);
}

#[test]
fn capabilities_and_encode_pixel_policy_contracts() {
    let mut c = CodecCapabilities::DECODE | CodecCapabilities::ALPHA;
    c |= CodecCapabilities::ICC;
    assert!(c.contains(CodecCapabilities::DECODE | CodecCapabilities::ICC));
    assert_eq!(c & CodecCapabilities::ENCODE, CodecCapabilities::NONE);
    assert!(CodecCapabilities::NONE.is_empty());
    assert_eq!(
        CodecCapabilities::from_bits_truncate(u32::MAX).bits() & (1 << 31),
        0
    );
    assert!(format!("{c:?}").contains("DECODE"));
    assert_eq!(
        format!("{:?}", CodecCapabilities::NONE),
        "CodecCapabilities(NONE)"
    );

    let dc = DecodeCapabilities {
        supports_streaming: true,
        supports_roi: true,
        max_bit_depth: 16,
        ..DecodeCapabilities::default()
    };
    let derived = CodecCapabilities::from_decode_caps(true, false, &dc);
    assert!(derived.contains(
        CodecCapabilities::DECODE | CodecCapabilities::STREAMING | CodecCapabilities::ROI
    ));
    assert!(!derived.contains(CodecCapabilities::ENCODE));
    assert!(!derived.contains(CodecCapabilities::HDR));

    let full_u16: Vec<CodecFormat> = FORMAT_DESCRIPTORS
        .iter()
        .filter(|d| d.encode_policy.requires_full_range_u16())
        .map(|d| d.format)
        .collect();
    assert_eq!(
        full_u16,
        vec![
            CodecFormat::Pnm,
            CodecFormat::Png,
            CodecFormat::Tiff,
            CodecFormat::Farbfeld,
            #[cfg(feature = "jxl")]
            CodecFormat::Jxl,
        ]
    );

    let planar = PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap();
    assert!(
        !CodecFormat::Png
            .as_descriptor()
            .encode_policy
            .accepts(planar)
    );
    assert!(
        CodecFormat::Dng
            .as_descriptor()
            .encode_policy
            .accepts(planar)
    );

    let ga8 = PixelFormat::new(
        ChannelLayout::GrayAlpha,
        SampleType::U8,
        BitDepth::B8,
        false,
    )
    .unwrap();
    let jpeg_pol = CodecFormat::Jpeg.as_descriptor().encode_policy;
    assert!(!jpeg_pol.accepts(ga8));
    assert_eq!(jpeg_pol.fallback_format(ga8), PixelFormat::GRAY8);
    assert_eq!(
        jpeg_pol.fallback_format(PixelFormat::RGBA16),
        PixelFormat::RGB8
    );
    assert!(jpeg_pol.accepts(PixelFormat::RGBA8));

    let rgb_f32 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false).unwrap();
    let dds_pol = CodecFormat::Dds.as_descriptor().encode_policy;
    assert!(!dds_pol.accepts(rgb_f32));
    assert_eq!(dds_pol.fallback_format(rgb_f32), PixelFormat::RGBA_F32);
    assert_eq!(
        dds_pol.fallback_format(PixelFormat::RGB8),
        PixelFormat::RGBA8
    );

    assert_eq!(
        CodecFormat::Exr
            .as_descriptor()
            .encode_policy
            .fallback_format(PixelFormat::RGBA8),
        PixelFormat::RGBA_F32
    );
    assert_eq!(
        CodecFormat::Farbfeld
            .as_descriptor()
            .encode_policy
            .fallback_format(PixelFormat::RGBA8),
        PixelFormat::RGBA16
    );
}

#[test]
fn row_sink_and_tile_sink_assembly_and_bounds() {
    let budget = ResourceBudget::default();
    let spec = ImageSpec::new(5, 3, PixelFormat::RGB8).unwrap();
    let caps = DecodeCapabilities::default();

    // Lifecycle errors before begin / finish.
    let mut sink = ImageBufferSink::new();
    assert!(sink.write_row(0, &[0u8; 15]).is_err());
    assert!(RowSink::finish(&mut sink).is_err());
    assert!(sink.into_image().is_err());

    let mut sink = ImageBufferSink::new();
    RowSink::begin(&mut sink, &spec, &caps, &budget).unwrap();
    assert!(sink.write_row(3, &[0u8; 15]).is_err());
    assert!(sink.write_row(0, &[0u8; 14]).is_err());
    assert!(sink.row_mut(3).is_none());
    sink.row_mut(0).unwrap().fill(11);
    sink.commit_row(0).unwrap();
    sink.write_row(1, &[22u8; 15]).unwrap();
    sink.write_row(2, &[33u8; 15]).unwrap();
    RowSink::finish(&mut sink).unwrap();
    let img = sink.into_image().unwrap();
    assert_eq!(&img.data[0..15], &[11u8; 15]);
    assert_eq!(&img.data[15..30], &[22u8; 15]);
    assert_eq!(&img.data[30..45], &[33u8; 15]);

    // TileSink: planar rejected.
    let planar_fmt =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap();
    let planar_spec = ImageSpec::new(4, 4, planar_fmt).unwrap();
    let mut ts = ImageBufferSink::new();
    assert!(matches!(
        TileSink::begin(&mut ts, &planar_spec, &caps, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // TileSink: partial edge tiles with padded row_stride + bounds/overflow checks.
    assert!(TileRect::new(0, 0, 0, 1).is_err());
    let mut ts = ImageBufferSink::new();
    TileSink::begin(&mut ts, &spec, &caps, &budget).unwrap();
    assert!(
        ts.write_tile(TileRect::new(u32::MAX, 0, 2, 1).unwrap(), 6, &[0u8; 6])
            .is_err()
    );
    assert!(
        ts.write_tile(TileRect::new(4, 0, 2, 1).unwrap(), 6, &[0u8; 6])
            .is_err()
    );
    assert!(
        ts.write_tile(TileRect::new(0, 0, 3, 2).unwrap(), 8, &[0u8; 16])
            .is_err()
    );
    assert!(
        ts.write_tile(TileRect::new(0, 0, 3, 2).unwrap(), usize::MAX, &[0u8; 16])
            .is_err()
    );
    assert!(
        ts.write_tile(TileRect::new(0, 0, 3, 2).unwrap(), 12, &[0u8; 20])
            .is_err()
    );

    let mut expected = vec![0u8; 5 * 3 * 3];
    for y in 0..3usize {
        for x in 0..5usize {
            let i = (y * 5 + x) * 3;
            expected[i] = x as u8;
            expected[i + 1] = y as u8;
            expected[i + 2] = (x * 10 + y) as u8;
        }
    }
    for (tx, ty, tw, th) in [
        (0u32, 0u32, 3u32, 2u32),
        (3, 0, 2, 2),
        (0, 2, 3, 1),
        (3, 2, 2, 1),
    ] {
        let stride = (tw as usize) * 3 + 5; // padded stride with sentinel bytes
        let mut tile = vec![0xEEu8; (th as usize) * stride];
        for r in 0..th as usize {
            for c in 0..tw as usize {
                let si = ((ty as usize + r) * 5 + (tx as usize + c)) * 3;
                let di = r * stride + c * 3;
                tile[di..di + 3].copy_from_slice(&expected[si..si + 3]);
            }
        }
        ts.write_tile(TileRect::new(tx, ty, tw, th).unwrap(), stride, &tile)
            .unwrap();
    }
    TileSink::finish(&mut ts).unwrap();
    assert_eq!(ts.into_image().unwrap().data, expected);
}

#[cfg(feature = "png")]
#[test]
fn descriptor_as_plugin_and_decode_into_rows_png() {
    use libimg_codec::stream::NullStreamSink;
    use libimg_codec::{CodecPlugin, DecodedImage, StreamSinkAdapter};

    let budget = ResourceBudget::default();
    let spec = ImageSpec::new(4, 3, PixelFormat::RGBA8).unwrap();
    let px: Vec<u8> = (0u8..48).collect();
    let img = DecodedImage::new(spec, DecodeCapabilities::default(), px.clone()).unwrap();

    let desc = CodecFormat::Png.as_descriptor();
    let plugin: &dyn CodecPlugin = desc;
    assert!(
        plugin
            .capabilities()
            .contains(CodecCapabilities::DECODE | CodecCapabilities::ENCODE)
    );
    let encoded = plugin.encode(&img, &budget).unwrap();
    assert!(plugin.probe(&encoded));
    let report = plugin.preflight(&encoded, &budget).unwrap();
    assert_eq!((report.width, report.height), (Some(4), Some(3)));
    let decoded = plugin.decode(&encoded, &budget).unwrap();
    assert_eq!(decoded.data, px);

    // Zero-copy ImageBufferSink via decode_into_rows.
    let mut buf_sink = ImageBufferSink::new();
    desc.decode_into_rows(&encoded, &budget, &mut buf_sink)
        .unwrap();
    assert_eq!(buf_sink.into_image().unwrap().data, px);

    // Scratch-buffer StreamSinkAdapter path.
    let mut null_sink = StreamSinkAdapter::new(NullStreamSink::default());
    desc.decode_into_rows(&encoded, &budget, &mut null_sink)
        .unwrap();
    let inner = null_sink.into_inner();
    assert_eq!(inner.rows_written(), 3);
    assert_eq!(inner.bytes_written(), 48);
}

#[cfg(feature = "bmp")]
#[test]
fn decode_into_rows_non_streaming_fallback_bmp() {
    let budget = ResourceBudget::default();
    let spec = ImageSpec::new(3, 2, PixelFormat::RGB8).unwrap();
    let px: Vec<u8> = (0u8..18).map(|i| i * 7).collect();
    let desc = CodecFormat::Bmp.as_descriptor();
    let encoded = desc
        .encode_slice_with_budget(&spec, &px, None, &budget)
        .unwrap();
    let mut sink = ImageBufferSink::new();
    desc.decode_into_rows(&encoded, &budget, &mut sink).unwrap();
    assert_eq!(sink.into_image().unwrap().data, px);
}

#[cfg(any(feature = "pnm", feature = "farbfeld", feature = "qoi"))]
#[test]
fn decode_into_rows_rejects_truncated_stream_before_sink_begin() {
    struct NoBeginSink {
        began: bool,
    }
    impl RowSink for NoBeginSink {
        fn begin(
            &mut self,
            _spec: &ImageSpec,
            _capabilities: &DecodeCapabilities,
            _budget: &ResourceBudget,
        ) -> libimg_core::ImgResult<()> {
            self.began = true;
            Ok(())
        }
        fn write_row(&mut self, _y: u32, _row: &[u8]) -> libimg_core::ImgResult<()> {
            Ok(())
        }
    }

    let budget = ResourceBudget::default();

    #[cfg(feature = "pnm")]
    {
        let mut sink = NoBeginSink { began: false };
        let truncated = b"P6\n16 16\n255\n\x00\x01\x02";
        assert!(
            CodecFormat::Pnm
                .as_descriptor()
                .decode_into_rows(truncated, &budget, &mut sink)
                .is_err()
        );
        assert!(!sink.began, "PNM wire-length guard must run before begin()");
    }

    #[cfg(feature = "farbfeld")]
    {
        let mut sink = NoBeginSink { began: false };
        let mut truncated = Vec::from(*b"farbfeld");
        truncated.extend_from_slice(&8u32.to_be_bytes());
        truncated.extend_from_slice(&8u32.to_be_bytes());
        truncated.extend_from_slice(&[0u8; 16]);
        assert!(
            CodecFormat::Farbfeld
                .as_descriptor()
                .decode_into_rows(&truncated, &budget, &mut sink)
                .is_err()
        );
        assert!(
            !sink.began,
            "farbfeld wire-length guard must run before begin()"
        );
    }

    #[cfg(feature = "qoi")]
    {
        let mut sink = NoBeginSink { began: false };
        // 64x64 = 4096 pixels requires at least ceil(4096 / 62) = 67 payload bytes + 14 + 8.
        let mut truncated = Vec::from(*b"qoif");
        truncated.extend_from_slice(&64u32.to_be_bytes());
        truncated.extend_from_slice(&64u32.to_be_bytes());
        truncated.extend_from_slice(&[4, 0]);
        truncated.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
        assert!(
            CodecFormat::Qoi
                .as_descriptor()
                .decode_into_rows(&truncated, &budget, &mut sink)
                .is_err()
        );
        assert!(!sink.began, "QOI wire-length guard must run before begin()");
    }
}

#[test]
fn cr3_extension_and_ftyp_sniff_routing() {
    use libimg_codec::sniff_container;

    assert_eq!(CodecFormat::from_extension("cr3"), Some(CodecFormat::Raw));
    assert_eq!(CodecFormat::from_extension(".CR3"), Some(CodecFormat::Raw));

    let cr3_ftyp = b"\x00\x00\x00\x18ftypcrx \x00\x00\x00\x10crx isom";
    #[cfg(feature = "raw")]
    assert_eq!(sniff_container(cr3_ftyp), ContainerKind::Raw);
    #[cfg(not(feature = "raw"))]
    assert_eq!(sniff_container(cr3_ftyp), ContainerKind::Isobmff);

    // AVIF ftyp must never be routed to RAW.
    let avif_ftyp = b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00avifmif1";
    assert_ne!(sniff_container(avif_ftyp), ContainerKind::Raw);
}
