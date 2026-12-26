#![cfg(feature = "tiff")]
#![forbid(unsafe_code)]

use std::io::Cursor;
use std::sync::Arc;

use image::ImageDecoder as _;
use image::ImageEncoder as _;
use libimg_codec::preflight::check_container_preflight;
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, ImageFrame, ImageSequence, LoopCount,
    TiffCompression, TiffEncodeOptions, decode_auto, decode_frames, decode_frames_source,
    decode_tiff, decode_tiff_frames, decode_tiff_pages, encode_format, encode_frames, encode_tiff,
    encode_tiff_frames, encode_tiff_frames_with_options, encode_tiff_pages,
    encode_tiff_pages_with_options, encode_tiff_with_options,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use libimg_io::{SliceSource, StreamSource};
use tiff::encoder::{TiffEncoder, colortype};

fn make_u8_image(width: u32, height: u32, layout: ChannelLayout, alpha: AlphaMode) -> DecodedImage {
    let ch = layout.channel_count() as usize;
    let mut data = Vec::with_capacity((width as usize) * (height as usize) * ch);
    for y in 0..height {
        for x in 0..width {
            for c in 0..ch {
                let v = ((x * 19 + y * 31 + (c as u32) * 53) & 0xFF) as u8;
                data.push(
                    if c + 1 == ch && layout.has_alpha() && alpha == AlphaMode::Opaque {
                        255
                    } else {
                        v
                    },
                );
            }
        }
    }
    let fmt = PixelFormat::new(layout, SampleType::U8, BitDepth::B8, false).unwrap();
    let mut spec = ImageSpec::new(width, height, fmt).unwrap();
    spec.color = ColorInfo::srgb();
    spec.color.alpha = alpha;
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn make_u16_image(
    width: u32,
    height: u32,
    layout: ChannelLayout,
    alpha: AlphaMode,
) -> DecodedImage {
    let ch = layout.channel_count() as usize;
    let mut data = Vec::with_capacity((width as usize) * (height as usize) * ch * 2);
    for y in 0..height {
        for x in 0..width {
            for c in 0..ch {
                let v = ((x * 1021 + y * 2039 + (c as u32) * 7001) & 0xFFFF) as u16;
                data.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let fmt = PixelFormat::new(layout, SampleType::U16, BitDepth::B16, false).unwrap();
    let mut spec = ImageSpec::new(width, height, fmt).unwrap();
    spec.color = ColorInfo::srgb();
    spec.color.alpha = alpha;
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn make_f32_image(
    width: u32,
    height: u32,
    layout: ChannelLayout,
    alpha: AlphaMode,
) -> DecodedImage {
    let ch = layout.channel_count() as usize;
    let mut data = Vec::with_capacity((width as usize) * (height as usize) * ch * 4);
    for y in 0..height {
        for x in 0..width {
            for c in 0..ch {
                let v = ((x as f32) * 0.25 + (y as f32) * 0.5 + (c as f32) * 1.25) - 2.0;
                data.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let fmt = PixelFormat::new(layout, SampleType::F32, BitDepth::B32, false).unwrap();
    let mut spec = ImageSpec::new(width, height, fmt).unwrap();
    spec.color.alpha = alpha;
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

#[test]
fn tiff_roundtrip_all_supported_pixel_formats_and_icc_alpha() {
    let budget = ResourceBudget::default();
    let cases = vec![
        make_u8_image(17, 11, ChannelLayout::Gray, AlphaMode::Opaque),
        make_u8_image(17, 11, ChannelLayout::GrayAlpha, AlphaMode::Straight),
        make_u8_image(17, 11, ChannelLayout::GrayAlpha, AlphaMode::Premultiplied),
        make_u8_image(17, 11, ChannelLayout::Rgb, AlphaMode::Opaque),
        make_u8_image(17, 11, ChannelLayout::Rgba, AlphaMode::Straight),
        make_u8_image(17, 11, ChannelLayout::Rgba, AlphaMode::Premultiplied),
        make_u16_image(13, 9, ChannelLayout::Gray, AlphaMode::Opaque),
        make_u16_image(13, 9, ChannelLayout::GrayAlpha, AlphaMode::Straight),
        make_u16_image(13, 9, ChannelLayout::Rgb, AlphaMode::Opaque),
        make_u16_image(13, 9, ChannelLayout::Rgba, AlphaMode::Premultiplied),
        make_f32_image(9, 7, ChannelLayout::Gray, AlphaMode::Opaque),
        make_f32_image(9, 7, ChannelLayout::Rgb, AlphaMode::Opaque),
        make_f32_image(9, 7, ChannelLayout::Rgba, AlphaMode::Straight),
    ];

    for (idx, mut img) in cases.into_iter().enumerate() {
        let icc: Arc<[u8]> = Arc::from([0x01, 0x02, 0x03, idx as u8].repeat(4));
        img.spec.color.icc_profile = Some(Arc::clone(&icc));

        let encoded = encode_tiff(&img.spec, &img.data).unwrap();
        let report = check_container_preflight(&encoded, &budget).unwrap();
        assert_eq!(report.container, ContainerKind::Tiff);
        assert_eq!(report.width, Some(img.spec.width));
        assert_eq!(report.height, Some(img.spec.height));

        let (fmt, decoded) = decode_auto(&encoded, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Tiff);
        assert_eq!(decoded.spec.format, img.spec.format);
        assert_eq!(decoded.spec.width, img.spec.width);
        assert_eq!(decoded.spec.height, img.spec.height);
        assert_eq!(decoded.spec.color.alpha, img.spec.color.alpha);
        assert_eq!(decoded.spec.color.icc_profile.as_deref(), Some(&*icc));
        assert_eq!(decoded.data, img.data, "pixel mismatch on case {idx}");
    }

    let rgba = make_u8_image(8, 6, ChannelLayout::Rgba, AlphaMode::Straight);
    let via_dispatch = encode_format(&rgba, CodecFormat::Tiff).unwrap();
    let decoded = decode_tiff(&via_dispatch, &budget).unwrap();
    assert_eq!(decoded.data, rgba.data);
}

#[test]
fn tiff_differential_vs_image_crate_and_cmyk_l1_planar_lzw() {
    let budget = ResourceBudget::default();

    // 1. Differential vs image::codecs::tiff::TiffEncoder/Decoder on RGB8, RGBA8, RGB16, RGBA32F.
    let rgb = make_u8_image(23, 19, ChannelLayout::Rgb, AlphaMode::Opaque);
    let mut img_bytes = Vec::new();
    image::codecs::tiff::TiffEncoder::new(Cursor::new(&mut img_bytes))
        .write_image(&rgb.data, 23, 19, image::ExtendedColorType::Rgb8)
        .unwrap();
    let ours = decode_tiff(&img_bytes, &budget).unwrap();
    assert_eq!(ours.data, rgb.data);

    let our_bytes = encode_tiff(&rgb.spec, &rgb.data).unwrap();
    let ref_dec = image::codecs::tiff::TiffDecoder::new(Cursor::new(&our_bytes)).unwrap();
    let mut ref_buf = vec![0u8; ref_dec.total_bytes() as usize];
    ref_dec.read_image(&mut ref_buf).unwrap();
    assert_eq!(ref_buf, rgb.data);

    // 2. LZW-compressed RGBA8 TIFF via tiff::encoder directly.
    let rgba = make_u8_image(31, 17, ChannelLayout::Rgba, AlphaMode::Straight);
    let mut lzw_bytes = Vec::new();
    TiffEncoder::new(Cursor::new(&mut lzw_bytes))
        .unwrap()
        .with_compression(tiff::encoder::Compression::Lzw)
        .write_image::<colortype::RGBA8>(31, 17, &rgba.data)
        .unwrap();
    let decoded_lzw = decode_tiff(&lzw_bytes, &budget).unwrap();
    assert_eq!(decoded_lzw.data, rgba.data);

    // 3. 1-bit Gray(1) TIFF expands to Gray8 (0 or 255).
    // Minimal 10x3 1-bit MSB-first TIFF (2 bytes per row = 6 bytes payload at offset 8).
    let packed_l1: [u8; 6] = [
        0b1010_1010,
        0b1100_0000,
        0b0101_0101,
        0b0000_0000,
        0b1111_0000,
        0b1000_0000,
    ];
    let mut l1_bytes = Vec::new();
    l1_bytes.extend_from_slice(b"II");
    l1_bytes.extend_from_slice(&42u16.to_le_bytes());
    let ifd_off = 8u32 + packed_l1.len() as u32;
    l1_bytes.extend_from_slice(&ifd_off.to_le_bytes());
    l1_bytes.extend_from_slice(&packed_l1);
    let push_ifd = |buf: &mut Vec<u8>, tag: u16, ty: u16, cnt: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    l1_bytes.extend_from_slice(&7u16.to_le_bytes());
    push_ifd(&mut l1_bytes, 256, 4, 1, 10); // ImageWidth = 10
    push_ifd(&mut l1_bytes, 257, 4, 1, 3); // ImageLength = 3
    push_ifd(&mut l1_bytes, 258, 3, 1, 1); // BitsPerSample = 1
    push_ifd(&mut l1_bytes, 259, 3, 1, 1); // Compression = None
    push_ifd(&mut l1_bytes, 262, 3, 1, 1); // PhotometricInterpretation = BlackIsZero
    push_ifd(&mut l1_bytes, 273, 4, 1, 8); // StripOffsets = 8
    push_ifd(&mut l1_bytes, 279, 4, 1, packed_l1.len() as u32); // StripByteCounts = 6
    l1_bytes.extend_from_slice(&0u32.to_le_bytes());

    let decoded_l1 = decode_tiff(&l1_bytes, &budget).unwrap();
    assert_eq!(decoded_l1.spec.format, PixelFormat::GRAY8);
    assert_eq!(decoded_l1.data.len(), 30);
    assert_eq!(
        &decoded_l1.data[..10],
        &[255, 0, 255, 0, 255, 0, 255, 0, 255, 255]
    );

    // 4. CMYK8 TIFF matches image-rs CMYK->RGB conversion.
    let mut cmyk_bytes = Vec::new();
    let cmyk_pixels = [
        0u8, 255, 255, 0, // pure red (C=0, M=255, Y=255, K=0)
        255, 0, 255, 0, // pure green
        255, 255, 0, 0, // pure blue
        0, 0, 0, 255, // pure black
    ];
    TiffEncoder::new(Cursor::new(&mut cmyk_bytes))
        .unwrap()
        .write_image::<colortype::CMYK8>(2, 2, &cmyk_pixels)
        .unwrap();
    let decoded_cmyk = decode_tiff(&cmyk_bytes, &budget).unwrap();
    let ref_cmyk = image::codecs::tiff::TiffDecoder::new(Cursor::new(&cmyk_bytes)).unwrap();
    let mut ref_cmyk_buf = vec![0u8; ref_cmyk.total_bytes() as usize];
    ref_cmyk.read_image(&mut ref_cmyk_buf).unwrap();
    assert_eq!(decoded_cmyk.data, ref_cmyk_buf);

    // 5. Planar (PlanarConfiguration = 2) RGB8 TIFF (3 strips, 1 strip per plane) interleaves cleanly.
    // 4x2 RGB8 => 8 bytes per plane; 3 strips starting at offset 8.
    let mut planar_bytes = Vec::new();
    planar_bytes.extend_from_slice(b"II");
    planar_bytes.extend_from_slice(&42u16.to_le_bytes());
    let planar_payload_len = 24u32;
    // Out-of-line tag values: BitsPerSample [8,8,8] (6B), StripOffsets [8,16,24] (12B), StripByteCounts [8,8,8] (12B).
    let bps_off = 8u32 + planar_payload_len;
    let strip_off_arr = bps_off + 6;
    let strip_cnt_arr = strip_off_arr + 12;
    let planar_ifd_off = strip_cnt_arr + 12;
    planar_bytes.extend_from_slice(&planar_ifd_off.to_le_bytes());
    for p in 0..3u8 {
        for idx in 0..8u8 {
            planar_bytes.push(p * 100 + idx);
        }
    }
    for _ in 0..3 {
        planar_bytes.extend_from_slice(&8u16.to_le_bytes());
    }
    for off in [8u32, 16, 24] {
        planar_bytes.extend_from_slice(&off.to_le_bytes());
    }
    for _ in 0..3 {
        planar_bytes.extend_from_slice(&8u32.to_le_bytes());
    }
    planar_bytes.extend_from_slice(&9u16.to_le_bytes());
    push_ifd(&mut planar_bytes, 256, 4, 1, 4); // ImageWidth = 4
    push_ifd(&mut planar_bytes, 257, 4, 1, 2); // ImageLength = 2
    push_ifd(&mut planar_bytes, 258, 3, 3, bps_off); // BitsPerSample = [8, 8, 8]
    push_ifd(&mut planar_bytes, 259, 3, 1, 1); // Compression = None
    push_ifd(&mut planar_bytes, 262, 3, 1, 2); // PhotometricInterpretation = RGB
    push_ifd(&mut planar_bytes, 273, 4, 3, strip_off_arr); // StripOffsets
    push_ifd(&mut planar_bytes, 277, 3, 1, 3); // SamplesPerPixel = 3
    push_ifd(&mut planar_bytes, 279, 4, 3, strip_cnt_arr); // StripByteCounts
    push_ifd(&mut planar_bytes, 284, 3, 1, 2); // PlanarConfiguration = 2 (Planar)
    planar_bytes.extend_from_slice(&0u32.to_le_bytes());

    let decoded_planar = decode_tiff(&planar_bytes, &budget).unwrap();
    assert_eq!(decoded_planar.spec.format, PixelFormat::RGB8);
    assert_eq!(&decoded_planar.data[..6], &[0, 100, 200, 1, 101, 201]);

    // 6. Tiled TIFF (16x16 tiles over 32x16 RGB8 => 2x1 tile grid) exposes SeekTier::TierATile2D.
    let mut tiled_bytes = Vec::new();
    tiled_bytes.extend_from_slice(b"II");
    tiled_bytes.extend_from_slice(&42u16.to_le_bytes());
    let tile_bytes_each = 16u32 * 16 * 3;
    let t_bps_off = 8u32 + tile_bytes_each * 2;
    let t_off_arr = t_bps_off + 6;
    let t_cnt_arr = t_off_arr + 8;
    let t_ifd_off = t_cnt_arr + 8;
    tiled_bytes.extend_from_slice(&t_ifd_off.to_le_bytes());
    for i in 0..(tile_bytes_each * 2) {
        tiled_bytes.push((i & 0xFF) as u8);
    }
    for _ in 0..3 {
        tiled_bytes.extend_from_slice(&8u16.to_le_bytes());
    }
    tiled_bytes.extend_from_slice(&8u32.to_le_bytes());
    tiled_bytes.extend_from_slice(&(8u32 + tile_bytes_each).to_le_bytes());
    tiled_bytes.extend_from_slice(&tile_bytes_each.to_le_bytes());
    tiled_bytes.extend_from_slice(&tile_bytes_each.to_le_bytes());
    tiled_bytes.extend_from_slice(&10u16.to_le_bytes());
    push_ifd(&mut tiled_bytes, 256, 4, 1, 32); // ImageWidth = 32
    push_ifd(&mut tiled_bytes, 257, 4, 1, 16); // ImageLength = 16
    push_ifd(&mut tiled_bytes, 258, 3, 3, t_bps_off); // BitsPerSample = [8,8,8]
    push_ifd(&mut tiled_bytes, 259, 3, 1, 1); // Compression = None
    push_ifd(&mut tiled_bytes, 262, 3, 1, 2); // PhotometricInterpretation = RGB
    push_ifd(&mut tiled_bytes, 277, 3, 1, 3); // SamplesPerPixel = 3
    push_ifd(&mut tiled_bytes, 322, 4, 1, 16); // TileWidth = 16
    push_ifd(&mut tiled_bytes, 323, 4, 1, 16); // TileLength = 16
    push_ifd(&mut tiled_bytes, 324, 4, 2, t_off_arr); // TileOffsets
    push_ifd(&mut tiled_bytes, 325, 4, 2, t_cnt_arr); // TileByteCounts
    tiled_bytes.extend_from_slice(&0u32.to_le_bytes());

    let decoded_tiled = decode_tiff(&tiled_bytes, &budget).unwrap();
    assert_eq!(decoded_tiled.capabilities.seek_tier, SeekTier::TierATile2D);
    assert_eq!(decoded_tiled.capabilities.tile_shape, Some((16, 16)));
    assert_eq!(decoded_tiled.capabilities.tile_grid, Some((2, 1)));
    assert_eq!(decoded_tiled.data.len(), 32 * 16 * 3);
}

#[test]
fn tiff_multipage_ifd_and_adversarial_budgets() {
    let page0 = make_u8_image(12, 8, ChannelLayout::Rgb, AlphaMode::Opaque);
    let page1 = make_u8_image(10, 6, ChannelLayout::Rgba, AlphaMode::Straight);
    let page2 = make_u8_image(7, 5, ChannelLayout::Gray, AlphaMode::Opaque);

    let mut multi = Vec::new();
    {
        let mut enc = TiffEncoder::new(Cursor::new(&mut multi)).unwrap();
        enc.write_image::<colortype::RGB8>(12, 8, &page0.data)
            .unwrap();
        enc.write_image::<colortype::RGBA8>(10, 6, &page1.data)
            .unwrap();
        enc.write_image::<colortype::Gray8>(7, 5, &page2.data)
            .unwrap();
    }

    let report = check_container_preflight(&multi, &ResourceBudget::default()).unwrap();
    assert_eq!(report.frames, 3);

    let pages = decode_tiff_pages(&multi, &ResourceBudget::default()).unwrap();
    assert_eq!(pages.len(), 3);
    assert_eq!(pages[0].data, page0.data);
    assert_eq!(pages[1].data, page1.data);
    assert_eq!(pages[2].data, page2.data);
    assert_eq!(pages[0].capabilities.seek_tier, SeekTier::TierBStrip1D);

    let tight_frames = ResourceBudget {
        max_frames: 2,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_tiff_pages(&multi, &tight_frames),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        })
    ));

    // Truncated TIFF fails cleanly without panic.
    let err = decode_tiff(&multi[..24], &ResourceBudget::default()).unwrap_err();
    assert!(matches!(
        err,
        ImgError::MalformedContainer { .. } | ImgError::IoError { .. }
    ));

    // P2.1: cumulative budget in decode_tiff_pages rejects before decoding page 2.
    let tight_cumul = ResourceBudget {
        max_live_bytes: (page0.data.len() + 16) as u64,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_tiff_pages(&multi, &tight_cumul),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    // P2.2: BigTIFF roundtrip via TiffEncoder::new_big.
    let mut big_bytes = Vec::new();
    TiffEncoder::new_big(Cursor::new(&mut big_bytes))
        .unwrap()
        .write_image::<colortype::RGBA8>(10, 6, &page1.data)
        .unwrap();
    let big_rep = check_container_preflight(&big_bytes, &ResourceBudget::default()).unwrap();
    assert_eq!(big_rep.container, ContainerKind::Tiff);
    assert_eq!(
        decode_tiff(&big_bytes, &ResourceBudget::default())
            .unwrap()
            .data,
        page1.data
    );

    // P1.2: 32-bit TIFF missing Tag::SampleFormat (defaults to Uint -> unsupported u32 sample)
    // must fail with Unsupported BEFORE decoding or dumping pixel buffers.
    for is_planar in [false, true] {
        let mut u32_tiff = Vec::new();
        u32_tiff.extend_from_slice(b"II");
        u32_tiff.extend_from_slice(&42u16.to_le_bytes());
        let w = 2u32;
        let h = 2u32;
        let payload_len = w * h * 3 * 4;
        let bps_off = 8 + payload_len;
        let strip_off_arr = bps_off + 6;
        let strip_cnt_arr = strip_off_arr + 12;
        let ifd_off = if is_planar {
            strip_cnt_arr + 12
        } else {
            bps_off + 6
        };
        u32_tiff.extend_from_slice(&ifd_off.to_le_bytes());
        u32_tiff.extend_from_slice(&vec![0xFFu8; payload_len as usize]);
        for _ in 0..3 {
            u32_tiff.extend_from_slice(&32u16.to_le_bytes());
        }
        if is_planar {
            for i in 0..3u32 {
                u32_tiff.extend_from_slice(&(8 + i * 16).to_le_bytes());
            }
            for _ in 0..3 {
                u32_tiff.extend_from_slice(&16u32.to_le_bytes());
            }
        }
        let entry_count = if is_planar { 9u16 } else { 8u16 };
        let push_ifd = |buf: &mut Vec<u8>, tag: u16, ty: u16, cnt: u32, val: u32| {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        };
        u32_tiff.extend_from_slice(&entry_count.to_le_bytes());
        push_ifd(&mut u32_tiff, 256, 4, 1, w);
        push_ifd(&mut u32_tiff, 257, 4, 1, h);
        push_ifd(&mut u32_tiff, 258, 3, 3, bps_off);
        push_ifd(&mut u32_tiff, 259, 3, 1, 1);
        push_ifd(&mut u32_tiff, 262, 3, 1, 2);
        if is_planar {
            push_ifd(&mut u32_tiff, 273, 4, 3, strip_off_arr);
            push_ifd(&mut u32_tiff, 277, 3, 1, 3);
            push_ifd(&mut u32_tiff, 279, 4, 3, strip_cnt_arr);
            push_ifd(&mut u32_tiff, 284, 3, 1, 2);
        } else {
            push_ifd(&mut u32_tiff, 273, 4, 1, 8);
            push_ifd(&mut u32_tiff, 277, 3, 1, 3);
            push_ifd(&mut u32_tiff, 279, 4, 1, payload_len);
        }
        u32_tiff.extend_from_slice(&0u32.to_le_bytes());

        let err = decode_tiff(&u32_tiff, &ResourceBudget::default()).unwrap_err();
        assert!(
            matches!(err, ImgError::UnsupportedFeature { .. }),
            "expected UnsupportedFeature for 32-bit Uint TIFF (planar={is_planar}), got {err:?}"
        );
    }
}

#[test]
fn tiff_frames_parity_heterogeneous_pagenumber_and_streaming() {
    let budget = ResourceBudget::default();
    let pages = vec![
        make_u8_image(5, 3, ChannelLayout::Gray, AlphaMode::Opaque),
        make_u8_image(9, 7, ChannelLayout::Rgb, AlphaMode::Opaque),
        make_u16_image(4, 6, ChannelLayout::Rgba, AlphaMode::Straight),
        make_f32_image(3, 2, ChannelLayout::Rgb, AlphaMode::Opaque),
    ];
    let seq = ImageSequence::from_frames(pages.iter().cloned().map(ImageFrame::new).collect())
        .unwrap()
        .with_loop_count(LoopCount::ONCE);

    let by_frames = encode_tiff_frames(&seq).unwrap();
    let by_pages = encode_tiff_pages(&pages).unwrap();
    let by_generic = encode_frames(&seq, CodecFormat::Tiff).unwrap();
    assert_eq!(by_frames, by_pages);
    assert_eq!(by_frames, by_generic);

    // Multi-page TIFF writes 0-based PageNumber (tag 297, SHORT[2]).
    let mut raw_dec = tiff::decoder::Decoder::new(Cursor::new(&by_frames)).unwrap();
    for i in 0..4u16 {
        let pn = raw_dec
            .find_tag_unsigned_vec::<u16>(tiff::tags::Tag::Unknown(297))
            .unwrap();
        assert_eq!(pn, Some(vec![i, 4]));
        if i + 1 < 4 {
            raw_dec.next_image().unwrap();
        }
    }

    // Single-page TIFF omits PageNumber.
    let single_seq = ImageSequence::from_frames(vec![ImageFrame::new(pages[0].clone())])
        .unwrap()
        .with_loop_count(LoopCount::ONCE);
    let single_bytes = encode_tiff_frames(&single_seq).unwrap();
    let mut single_dec = tiff::decoder::Decoder::new(Cursor::new(&single_bytes)).unwrap();
    assert_eq!(
        single_dec
            .find_tag_unsigned_vec::<u16>(tiff::tags::Tag::Unknown(297))
            .unwrap(),
        None
    );

    // Parity across decode_tiff_frames, decode_tiff_pages, decode_frames, decode_frames_source.
    let dec_seq = decode_tiff_frames(&by_frames, &budget).unwrap();
    let dec_pages = decode_tiff_pages(&by_frames, &budget).unwrap();
    let dec_generic = decode_frames(&by_frames, &budget).unwrap();
    let (dec_slice, _) = decode_frames_source(&SliceSource::new(&by_frames), &budget).unwrap();
    let (dec_stream, _) =
        decode_frames_source(&StreamSource::new(Cursor::new(by_frames.clone())), &budget).unwrap();
    assert_eq!(dec_pages.len(), 4);
    for s in [&dec_seq, &dec_generic, &dec_slice, &dec_stream] {
        assert_eq!((s.width, s.height), (5, 3));
        assert_eq!(s.loop_count, LoopCount::ONCE);
        assert_eq!(s.frames.len(), 4);
        for ((f, p), orig) in s.frames.iter().zip(&dec_pages).zip(&pages) {
            assert_eq!(f.image.spec.width, orig.spec.width);
            assert_eq!(f.image.spec.height, orig.spec.height);
            assert_eq!(f.image.spec.format, orig.spec.format);
            assert_eq!(f.image.spec.frame_count, 4);
            assert_eq!(f.image.data, orig.data);
            assert_eq!(f.image.data, p.data);
        }
    }

    // Deceptive PageNumber = [99, 65535] is strictly advisory and succeeds under max_frames = 1.
    let mut deceptive = Vec::new();
    {
        let mut enc = TiffEncoder::new(Cursor::new(&mut deceptive)).unwrap();
        let mut img = enc.new_image::<colortype::Gray8>(2, 2).unwrap();
        img.encoder()
            .write_tag(tiff::tags::Tag::Unknown(297), &[99u16, 65535u16][..])
            .unwrap();
        img.write_data(&[1, 2, 3, 4]).unwrap();
    }
    let mut one_frame = budget.clone();
    one_frame.max_frames = 1;
    let dec_adv = decode_tiff_frames(&deceptive, &one_frame).unwrap();
    assert_eq!(dec_adv.frames.len(), 1);
    assert_eq!(dec_adv.frames[0].image.data, [1, 2, 3, 4]);

    // LoopCount::Finite(0) rejected.
    assert!(matches!(
        encode_tiff_frames(&single_seq.with_loop_count(LoopCount::Finite(0))),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[test]
fn tiff_bigtiff_multipage_le_be_and_subifd_budget_safety() {
    let budget = ResourceBudget::default();

    // BigTIFF LE heterogeneous 3-page via TiffEncoder::new_big.
    let mut big_le = Vec::new();
    {
        let mut enc = TiffEncoder::new_big(Cursor::new(&mut big_le)).unwrap();
        enc.write_image::<colortype::Gray8>(3, 2, &[1, 2, 3, 4, 5, 6])
            .unwrap();
        enc.write_image::<colortype::RGB8>(2, 2, &[10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 3])
            .unwrap();
        enc.write_image::<colortype::RGBA16>(1, 2, &[100, 200, 300, 65535, 400, 500, 600, 0])
            .unwrap();
    }
    let seq_le = decode_tiff_frames(&big_le, &budget).unwrap();
    let (seq_le_stream, _) =
        decode_frames_source(&StreamSource::new(Cursor::new(big_le)), &budget).unwrap();
    assert_eq!(seq_le.loop_count, LoopCount::ONCE);
    assert_eq!(seq_le.frames.len(), 3);
    assert_eq!(seq_le.frames[0].image.spec.format, PixelFormat::GRAY8);
    assert_eq!(seq_le.frames[1].image.spec.format, PixelFormat::RGB8);
    assert_eq!(seq_le.frames[2].image.spec.format, PixelFormat::RGBA16);
    assert_eq!(seq_le_stream.frames.len(), 3);
    assert_eq!(
        seq_le_stream.frames[2].image.data,
        seq_le.frames[2].image.data
    );

    // Hand-crafted BigTIFF BE 2-page (Gray8 3x2 + Rgb8 2x1).
    let push_big_be = |buf: &mut Vec<u8>, tag: u16, ty: u16, cnt: u64, raw: [u8; 8]| {
        buf.extend_from_slice(&tag.to_be_bytes());
        buf.extend_from_slice(&ty.to_be_bytes());
        buf.extend_from_slice(&cnt.to_be_bytes());
        buf.extend_from_slice(&raw);
    };
    let short_be = |v: u16| -> [u8; 8] {
        let b = v.to_be_bytes();
        [b[0], b[1], 0, 0, 0, 0, 0, 0]
    };
    let mut big_be = Vec::new();
    big_be.extend_from_slice(&[b'M', b'M', 0, 43, 0, 8, 0, 0]);
    let p0_off = 16u64;
    let p0_px = [11u8, 22, 33, 44, 55, 66];
    let p1_off = p0_off + 6;
    let p1_px = [1u8, 2, 3, 200, 210, 220];
    let ifd0_off = p1_off + 6; // 28
    let ifd_size = 8 + 9 * 20 + 8; // 196
    let ifd1_off = ifd0_off + ifd_size;
    big_be.extend_from_slice(&ifd0_off.to_be_bytes());
    big_be.extend_from_slice(&p0_px);
    big_be.extend_from_slice(&p1_px);
    // IFD0: Gray8 3x2
    big_be.extend_from_slice(&9u64.to_be_bytes());
    push_big_be(&mut big_be, 256, 16, 1, 3u64.to_be_bytes());
    push_big_be(&mut big_be, 257, 16, 1, 2u64.to_be_bytes());
    push_big_be(&mut big_be, 258, 3, 1, short_be(8));
    push_big_be(&mut big_be, 259, 3, 1, short_be(1));
    push_big_be(&mut big_be, 262, 3, 1, short_be(1));
    push_big_be(&mut big_be, 273, 16, 1, p0_off.to_be_bytes());
    push_big_be(&mut big_be, 277, 3, 1, short_be(1));
    push_big_be(&mut big_be, 278, 16, 1, 2u64.to_be_bytes());
    push_big_be(&mut big_be, 279, 16, 1, 6u64.to_be_bytes());
    big_be.extend_from_slice(&ifd1_off.to_be_bytes());
    // IFD1: Rgb8 2x1 (BitsPerSample [8,8,8] fits inline in 8 bytes!)
    big_be.extend_from_slice(&9u64.to_be_bytes());
    push_big_be(&mut big_be, 256, 16, 1, 2u64.to_be_bytes());
    push_big_be(&mut big_be, 257, 16, 1, 1u64.to_be_bytes());
    push_big_be(&mut big_be, 258, 3, 3, [0, 8, 0, 8, 0, 8, 0, 0]);
    push_big_be(&mut big_be, 259, 3, 1, short_be(1));
    push_big_be(&mut big_be, 262, 3, 1, short_be(2));
    push_big_be(&mut big_be, 273, 16, 1, p1_off.to_be_bytes());
    push_big_be(&mut big_be, 277, 3, 1, short_be(3));
    push_big_be(&mut big_be, 278, 16, 1, 1u64.to_be_bytes());
    push_big_be(&mut big_be, 279, 16, 1, 6u64.to_be_bytes());
    big_be.extend_from_slice(&0u64.to_be_bytes());

    let (seq_be, _) =
        decode_frames_source(&StreamSource::new(Cursor::new(big_be)), &budget).unwrap();
    assert_eq!(seq_be.frames.len(), 2);
    assert_eq!(seq_be.frames[0].image.data, p0_px);
    assert_eq!(seq_be.frames[1].image.spec.format, PixelFormat::RGB8);
    assert_eq!(seq_be.frames[1].image.data, p1_px);

    // BigTIFF inline count=2 LONG SubIFDs (tag 330): 2nd offset cycles back to IFD0 (16).
    let make_big_subifd = |ty: u16, cnt: u64, raw: [u8; 8]| -> Vec<u8> {
        let mut b = vec![b'I', b'I', 43, 0, 8, 0, 0, 0];
        b.extend_from_slice(&16u64.to_le_bytes()); // IFD0 at 16
        b.extend_from_slice(&1u64.to_le_bytes()); // 1 entry
        b.extend_from_slice(&330u16.to_le_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&cnt.to_le_bytes());
        b.extend_from_slice(&raw);
        b.extend_from_slice(&0u64.to_le_bytes()); // next IFD = 0
        // Empty valid SubIFD at offset 52 (16 + 8 + 20 + 8).
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b
    };
    let mut two_longs = [0u8; 8];
    two_longs[0..4].copy_from_slice(&52u32.to_le_bytes());
    two_longs[4..8].copy_from_slice(&16u32.to_le_bytes()); // cycle to IFD0
    assert!(matches!(
        check_container_preflight(&make_big_subifd(4, 2, two_longs), &budget),
        Err(ImgError::CycleDetected { .. })
    ));
    // SubIFD overlapping BigTIFF header (< 16) and invalid field type (SHORT = 3).
    assert!(matches!(
        check_container_preflight(&make_big_subifd(16, 1, 8u64.to_le_bytes()), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        check_container_preflight(&make_big_subifd(3, 1, 52u64.to_le_bytes()), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Cumulative per-page ICC metadata budget & live-byte budget across 2 pages.
    let mut p0 = make_u8_image(32, 32, ChannelLayout::Rgb, AlphaMode::Opaque);
    let mut p1 = make_u8_image(32, 32, ChannelLayout::Rgb, AlphaMode::Opaque);
    let icc: Arc<[u8]> = Arc::from(vec![0x42u8; 128]);
    p0.spec.color.icc_profile = Some(icc.clone());
    p1.spec.color.icc_profile = Some(icc.clone());
    let two_icc = encode_tiff_pages(&[p0, p1]).unwrap();
    let mut tight_meta = budget.clone();
    tight_meta.max_metadata_bytes = 200; // fits 1 page (128), not 2 (256)
    assert!(matches!(
        decode_tiff_frames(&two_icc, &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    let mut tight_live = budget.clone();
    // Fits 1 page (3072+128=3200), tiff's Value scratch, and 2 pages of pixels alone (6144),
    // but not 2 pages of pixels + ICC (6400).
    tight_live.max_live_bytes = 6200;
    let first = decode_tiff(&two_icc, &tight_live).unwrap();
    assert_eq!(first.spec.color.icc_profile.as_deref(), Some(&icc[..]));
    let live_res = decode_tiff_frames(&two_icc, &tight_live);
    assert!(
        matches!(
            live_res,
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ),
        "expected LiveBytes BudgetExceeded, got {live_res:?}"
    );
    // Also verify LiveBytes exhaustion while reading ICC (48 B pixels + 128 B raw ICC = 176 B)
    // is never silently dropped, and exact-fit budgets succeed without per-byte Value boxing.
    let mut small = make_u8_image(4, 4, ChannelLayout::Rgb, AlphaMode::Opaque);
    small.spec.color.icc_profile = Some(icc.clone());
    let small_icc = encode_tiff(&small.spec, &small.data).unwrap();
    for cap in [100u64, 175] {
        tight_live.max_live_bytes = cap;
        assert!(
            matches!(
                decode_tiff(&small_icc, &tight_live),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::LiveBytes,
                    ..
                })
            ),
            "expected LiveBytes BudgetExceeded at max_live_bytes={cap}"
        );
    }
    tight_live.max_live_bytes = 176;
    let exact_small = decode_tiff(&small_icc, &tight_live).unwrap();
    assert_eq!(
        exact_small.spec.color.icc_profile.as_deref(),
        Some(&icc[..])
    );
    assert_eq!(exact_small.data, small.data);
}

#[test]
fn tiff_compressed_encode_roundtrip_single_multipage_and_budgets() {
    let budget = ResourceBudget::default();
    let modes = [
        (TiffCompression::Uncompressed, 1u16),
        (TiffCompression::Lzw, 5u16),
        (TiffCompression::Deflate, 8u16),
        (TiffCompression::PackBits, 32773u16),
    ];
    assert_eq!(
        TiffEncodeOptions::default().compression,
        TiffCompression::Uncompressed
    );

    // 1. Exact round-trip across all 11 supported U8/U16/F32 layouts (non-trivial pixel data)
    //    and ICC + premultiplied alpha + orientation metadata preservation.
    let mut patterned = vec![
        make_u8_image(17, 9, ChannelLayout::Gray, AlphaMode::Opaque),
        make_u8_image(13, 7, ChannelLayout::GrayAlpha, AlphaMode::Straight),
        make_u8_image(15, 11, ChannelLayout::Rgb, AlphaMode::Opaque),
        make_u8_image(12, 8, ChannelLayout::Rgba, AlphaMode::Premultiplied),
        make_u16_image(11, 6, ChannelLayout::Gray, AlphaMode::Opaque),
        make_u16_image(9, 5, ChannelLayout::GrayAlpha, AlphaMode::Straight),
        make_u16_image(10, 7, ChannelLayout::Rgb, AlphaMode::Opaque),
        make_u16_image(8, 6, ChannelLayout::Rgba, AlphaMode::Premultiplied),
        make_f32_image(9, 5, ChannelLayout::Gray, AlphaMode::Opaque),
        make_f32_image(7, 6, ChannelLayout::Rgb, AlphaMode::Opaque),
        make_f32_image(6, 5, ChannelLayout::Rgba, AlphaMode::Straight),
    ];
    let icc: Arc<[u8]> = Arc::from(vec![0x42u8; 128]);
    patterned[3].spec.color.icc_profile = Some(Arc::clone(&icc));
    patterned[3].spec.orientation = Some(libimg_core::Orientation::Rotate90);

    for img in &patterned {
        let default_bytes = encode_tiff(&img.spec, &img.data).unwrap();
        let uncomp_bytes =
            encode_tiff_with_options(&img.spec, &img.data, TiffEncodeOptions::default()).unwrap();
        assert_eq!(uncomp_bytes, default_bytes);

        for (comp, expected_tag) in modes {
            let opts = TiffEncodeOptions { compression: comp };
            let encoded = encode_tiff_with_options(&img.spec, &img.data, opts).unwrap();
            let mut raw_dec = tiff::decoder::Decoder::new(Cursor::new(&encoded)).unwrap();
            assert_eq!(
                raw_dec
                    .find_tag_unsigned::<u16>(tiff::tags::Tag::Compression)
                    .unwrap(),
                Some(expected_tag),
                "tag mismatch for {comp:?} {:?}",
                img.spec.format
            );
            assert_eq!(
                raw_dec
                    .find_tag_unsigned_vec::<u16>(tiff::tags::Tag::Unknown(297))
                    .unwrap(),
                None
            );
            let decoded = decode_tiff(&encoded, &budget).unwrap();
            assert_eq!(decoded.spec.width, img.spec.width);
            assert_eq!(decoded.spec.height, img.spec.height);
            assert_eq!(decoded.spec.format, img.spec.format);
            assert_eq!(decoded.spec.color.alpha, img.spec.color.alpha);
            assert_eq!(decoded.spec.color.icc_profile, img.spec.color.icc_profile);
            assert_eq!(decoded.spec.orientation, img.spec.orientation);
            assert_eq!(
                decoded.data, img.data,
                "round-trip mismatch for {comp:?} {:?}",
                img.spec.format
            );
        }
    }

    // 2. Compressible U8, U16, and F32 inputs: verify compressed.len() < uncompressed.len()
    //    for single-page AND heterogeneous multi-page TIFFs across Lzw, Deflate, and PackBits.
    //    (Horizontal uniform-byte bands ensure byte-oriented PackBits also compresses U16/F32;
    //    0x3F3F_3F3F is finite f32 ~= 0.7470588.)
    let (w, h) = (64u32, 32u32);
    let make_banded = |format: PixelFormat, bands: &[u8]| -> DecodedImage {
        let spec = ImageSpec::new(w, h, format).unwrap();
        let row_bytes = spec.buffer_bytes().unwrap() / (h as usize);
        let mut data = Vec::with_capacity(row_bytes * (h as usize));
        for y in 0..h as usize {
            let b = bands[(y / 8) % bands.len()];
            data.resize(data.len() + row_bytes, b);
        }
        DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
    };
    let compressible = vec![
        make_banded(PixelFormat::RGBA8, &[0x00, 0x55, 0xAA, 0xFF]),
        make_banded(PixelFormat::RGBA16, &[0x00, 0x33, 0x77, 0xCC]),
        make_banded(PixelFormat::RGBA_F32, &[0x00, 0x3E, 0x3F, 0x00]),
    ];
    for img in &compressible {
        let uncomp = encode_tiff_with_options(
            &img.spec,
            &img.data,
            TiffEncodeOptions {
                compression: TiffCompression::Uncompressed,
            },
        )
        .unwrap();
        for (comp, _) in &modes[1..] {
            let enc = encode_tiff_with_options(
                &img.spec,
                &img.data,
                TiffEncodeOptions { compression: *comp },
            )
            .unwrap();
            assert!(
                enc.len() < uncomp.len(),
                "expected {comp:?} ({} B) < uncompressed ({} B) for {:?}",
                enc.len(),
                uncomp.len(),
                img.spec.format
            );
            let dec = decode_tiff(&enc, &budget).unwrap();
            assert_eq!(dec.data, img.data);
        }
    }

    let seq =
        ImageSequence::from_frames(compressible.iter().cloned().map(ImageFrame::new).collect())
            .unwrap()
            .with_loop_count(LoopCount::ONCE);
    let multi_uncomp = encode_tiff_pages(&compressible).unwrap();
    assert_eq!(
        multi_uncomp,
        encode_tiff_pages_with_options(&compressible, TiffEncodeOptions::default()).unwrap()
    );
    assert_eq!(
        multi_uncomp,
        encode_tiff_frames_with_options(&seq, TiffEncodeOptions::default()).unwrap()
    );

    let max_2_frames = ResourceBudget {
        max_frames: 2,
        ..ResourceBudget::default()
    };
    let fits_page0_only = ResourceBudget {
        max_live_bytes: 12 * 1024, // page 0 is 8 KiB, page 0 + page 1 is 24 KiB
        ..ResourceBudget::default()
    };
    for (comp, expected_tag) in modes {
        let opts = TiffEncodeOptions { compression: comp };
        let by_pages = encode_tiff_pages_with_options(&compressible, opts).unwrap();
        let by_frames = encode_tiff_frames_with_options(&seq, opts).unwrap();
        assert_eq!(by_pages, by_frames);
        if comp != TiffCompression::Uncompressed {
            assert!(
                by_pages.len() < multi_uncomp.len(),
                "expected multi-page {comp:?} ({} B) < uncompressed ({} B)",
                by_pages.len(),
                multi_uncomp.len()
            );
        }
        let mut raw_dec = tiff::decoder::Decoder::new(Cursor::new(&by_pages)).unwrap();
        for i in 0..3u16 {
            assert_eq!(
                raw_dec
                    .find_tag_unsigned::<u16>(tiff::tags::Tag::Compression)
                    .unwrap(),
                Some(expected_tag)
            );
            assert_eq!(
                raw_dec
                    .find_tag_unsigned_vec::<u16>(tiff::tags::Tag::Unknown(297))
                    .unwrap(),
                Some(vec![i, 3])
            );
            if i + 1 < 3 {
                raw_dec.next_image().unwrap();
            }
        }

        let dec_seq = decode_tiff_frames(&by_pages, &budget).unwrap();
        assert_eq!(dec_seq.loop_count, LoopCount::ONCE);
        assert_eq!(dec_seq.frames.len(), 3);
        for (f, orig) in dec_seq.frames.iter().zip(&compressible) {
            assert_eq!(f.image.spec.format, orig.spec.format);
            assert_eq!(f.image.data, orig.data);
        }

        // Decode-side ResourceBudget enforcement on compressed multi-page output.
        assert!(matches!(
            decode_tiff_frames(&by_pages, &max_2_frames),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::Frames,
                ..
            })
        ));
        assert!(matches!(
            decode_tiff_frames(&by_pages, &fits_page0_only),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));
        let tiny_read = ResourceBudget {
            max_bytes_read: (by_pages.len() - 1) as u64,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            decode_tiff_frames(&by_pages, &tiny_read),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::BytesRead,
                ..
            })
        ));
        if comp == TiffCompression::PackBits {
            let tight_tiles = ResourceBudget {
                max_tile_count: 16, // PackBits writes h = 32 strips
                ..ResourceBudget::default()
            };
            assert!(matches!(
                decode_tiff_frames(&by_pages, &tight_tiles),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::TileCount,
                    ..
                })
            ));
        }

        // Validation errors on empty pages, LoopCount::Finite(0), and non-zero frame offsets.
        assert!(matches!(
            encode_tiff_pages_with_options(&[], opts),
            Err(ImgError::MalformedContainer { .. })
        ));
        assert!(matches!(
            encode_tiff_frames_with_options(
                &seq.clone().with_loop_count(LoopCount::Finite(0)),
                opts
            ),
            Err(ImgError::MalformedContainer { .. })
        ));
        let offset_seq = ImageSequence::new(
            64,
            32,
            vec![ImageFrame::new(compressible[0].clone()).with_offset(1, 0)],
        )
        .unwrap();
        assert!(matches!(
            encode_tiff_frames_with_options(&offset_seq, opts),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // 3. Multi-strip (> 1,000,000 B) LZW and Deflate round-trip.
    let big_spec = ImageSpec::new(512, 512, PixelFormat::RGBA8).unwrap();
    let big_data: Vec<u8> = (0..512 * 512 * 4)
        .map(|i| ((i / 1024) & 0xFF) as u8)
        .collect();
    for comp in [TiffCompression::Lzw, TiffCompression::Deflate] {
        let enc = encode_tiff_with_options(
            &big_spec,
            &big_data,
            TiffEncodeOptions { compression: comp },
        )
        .unwrap();
        assert!(enc.len() < big_data.len());
        let mut raw_dec = tiff::decoder::Decoder::new(Cursor::new(&enc)).unwrap();
        assert!(raw_dec.strip_count().unwrap() >= 2);
        let dec = decode_tiff(&enc, &budget).unwrap();
        assert_eq!(dec.data, big_data);
    }

    // 4. Encode-side ResourceBudget::default() enforcement (max_width, max_metadata_bytes,
    //    max_frames) and mismatched/planar input rejection.
    let deflate = TiffEncodeOptions {
        compression: TiffCompression::Deflate,
    };
    let too_wide = ImageSpec::new(budget.max_width + 1, 1, PixelFormat::GRAY8).unwrap();
    assert!(matches!(
        encode_tiff_with_options(
            &too_wide,
            &vec![0u8; (budget.max_width + 1) as usize],
            deflate
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));
    let mut big_icc = ImageSpec::new(1, 1, PixelFormat::GRAY8).unwrap();
    big_icc.color.icc_profile = Some(Arc::from(vec![
        0u8;
        (budget.max_metadata_bytes + 1) as usize
    ]));
    assert!(matches!(
        encode_tiff_with_options(&big_icc, &[0u8], deflate),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    let tiny_page = DecodedImage::new(
        ImageSpec::new(1, 1, PixelFormat::GRAY8).unwrap(),
        DecodeCapabilities::default(),
        vec![0u8],
    )
    .unwrap();
    let too_many_pages = vec![tiny_page; (budget.max_frames + 1) as usize];
    assert!(matches!(
        encode_tiff_pages_with_options(&too_many_pages, deflate),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        })
    ));
    let planar_spec = ImageSpec::new(
        2,
        2,
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        encode_tiff_with_options(&planar_spec, &[0u8; 12], deflate),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        encode_tiff_with_options(&compressible[0].spec, &[0u8; 4], deflate),
        Err(ImgError::MalformedContainer { .. })
    ));
}
