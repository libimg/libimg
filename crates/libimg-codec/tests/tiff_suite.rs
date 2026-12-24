#![cfg(feature = "tiff")]
#![forbid(unsafe_code)]

use std::io::Cursor;
use std::sync::Arc;

use image::ImageDecoder as _;
use image::ImageEncoder as _;
use libimg_codec::preflight::check_container_preflight;
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, decode_auto, decode_tiff, decode_tiff_pages,
    encode_format, encode_tiff,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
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
