#![cfg(feature = "png")]

use image::{DynamicImage, ImageFormat};
use libimg_codec::{
    ContainerKind, DecodedImage, check_container_preflight, decode_png, encode_png, sniff_container,
};
use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, DecodeCapabilities, ImageSpec, PixelFormat, ResourceBudget,
    SampleType,
};
use libimg_test::containers::{
    PngEncodeOptions, corrupt_png_chunk_crc, corrupt_png_idat_zlib, encode_png_adam7,
    encode_png_custom, strip_png_iend,
};
use libimg_test::fuzz::assert_rejected_safely;
use libimg_test::generators::SplitMix64;

fn assert_matches_image_png(png_bytes: &[u8], ctx: &str) -> DecodedImage {
    let decoded = decode_png(png_bytes, &ResourceBudget::default())
        .unwrap_or_else(|e| panic!("{ctx}: libimg decode_png failed: {e}"));
    let ext = image::load_from_memory_with_format(png_bytes, ImageFormat::Png)
        .unwrap_or_else(|e| panic!("{ctx}: image crate PNG decode failed: {e}"));

    assert_eq!(decoded.spec.width, ext.width(), "{ctx}: width mismatch");
    assert_eq!(decoded.spec.height, ext.height(), "{ctx}: height mismatch");

    match (
        decoded.spec.format.sample_type,
        decoded.spec.format.layout,
        ext,
    ) {
        (SampleType::U8, ChannelLayout::Gray, DynamicImage::ImageLuma8(buf)) => {
            assert_eq!(decoded.data, buf.into_raw(), "{ctx}: L8 bytes mismatch");
        }
        (SampleType::U8, ChannelLayout::GrayAlpha, DynamicImage::ImageLumaA8(buf)) => {
            assert_eq!(decoded.data, buf.into_raw(), "{ctx}: LA8 bytes mismatch");
        }
        (SampleType::U8, ChannelLayout::Rgb, DynamicImage::ImageRgb8(buf)) => {
            assert_eq!(decoded.data, buf.into_raw(), "{ctx}: RGB8 bytes mismatch");
        }
        (SampleType::U8, ChannelLayout::Rgba, DynamicImage::ImageRgba8(buf)) => {
            assert_eq!(decoded.data, buf.into_raw(), "{ctx}: RGBA8 bytes mismatch");
        }
        (SampleType::U16, ChannelLayout::Gray, DynamicImage::ImageLuma16(buf)) => {
            assert_eq!(
                decoded.samples_u16().unwrap(),
                buf.into_raw(),
                "{ctx}: L16 u16 mismatch"
            );
        }
        (SampleType::U16, ChannelLayout::GrayAlpha, DynamicImage::ImageLumaA16(buf)) => {
            assert_eq!(
                decoded.samples_u16().unwrap(),
                buf.into_raw(),
                "{ctx}: LA16 u16 mismatch"
            );
        }
        (SampleType::U16, ChannelLayout::Rgb, DynamicImage::ImageRgb16(buf)) => {
            assert_eq!(
                decoded.samples_u16().unwrap(),
                buf.into_raw(),
                "{ctx}: RGB16 u16 mismatch"
            );
        }
        (SampleType::U16, ChannelLayout::Rgba, DynamicImage::ImageRgba16(buf)) => {
            assert_eq!(
                decoded.samples_u16().unwrap(),
                buf.into_raw(),
                "{ctx}: RGBA16 u16 mismatch"
            );
        }
        (st, layout, other) => {
            panic!(
                "{ctx}: format mismatch between libimg ({st:?}, {layout:?}) and image ({:?})",
                other.color()
            );
        }
    }
    decoded
}

fn pack_subbyte_rows(width: u32, height: u32, bits: u8, values: &[u8]) -> Vec<u8> {
    let spb = 8 / usize::from(bits);
    let stride = (width as usize * usize::from(bits)).div_ceil(8);
    let mask = (1u8 << bits) - 1;
    let mut out = vec![0u8; stride * height as usize];
    for y in 0..height as usize {
        for x in 0..width as usize {
            let v = values[y * width as usize + x] & mask;
            let shift = 8 - usize::from(bits) * (1 + (x % spb));
            out[y * stride + x / spb] |= v << shift;
        }
    }
    out
}

#[test]
fn png_suite_color_types_bit_depths_and_trns_differential() {
    let mut rng = SplitMix64::new(0x504E_4701);

    // 1. Sub-8-bit and 8-bit Grayscale (`L1`, `L2`, `L4`, `L8`) -> expanded to `GRAY8` + exact vs `image`.
    for (depth, bits) in [
        (png::BitDepth::One, 1u8),
        (png::BitDepth::Two, 2u8),
        (png::BitDepth::Four, 4u8),
        (png::BitDepth::Eight, 8u8),
    ] {
        let (w, h) = (13u32, 9u32);
        let mod_v = 1u16 << bits;
        let vals: Vec<u8> = (0..(w * h) as usize)
            .map(|i| (u16::from(rng.next_u8() ^ (i as u8)) % mod_v) as u8)
            .collect();
        let raw = if bits < 8 {
            pack_subbyte_rows(w, h, bits, &vals)
        } else {
            vals.clone()
        };
        let bytes = encode_png_custom(
            &PngEncodeOptions {
                width: w,
                height: h,
                color_type: png::ColorType::Grayscale,
                bit_depth: depth,
                filter: png::Filter::Paeth,
                palette: None,
                trns: None,
            },
            &raw,
        );
        let dec = assert_matches_image_png(&bytes, &format!("L{bits}"));
        assert_eq!(dec.spec.color.alpha, AlphaMode::Opaque);
    }

    // 2. Indexed (`1/2/4/8`-bit) with `PLTE` alone -> `RGB8`, and `PLTE + tRNS` -> `RGBA8`.
    let palette: Vec<u8> = (0..16u8)
        .flat_map(|i| {
            [
                i.wrapping_mul(17),
                255 - i.wrapping_mul(15),
                i.wrapping_mul(37) ^ 0x5A,
            ]
        })
        .collect();
    let trns_alpha: Vec<u8> = (0..16u8).map(|i| i.wrapping_mul(16)).collect();

    for (depth, bits) in [
        (png::BitDepth::One, 1u8),
        (png::BitDepth::Two, 2u8),
        (png::BitDepth::Four, 4u8),
        (png::BitDepth::Eight, 8u8),
    ] {
        let (w, h) = (11u32, 7u32);
        let pal_count = if bits == 1 { 2 } else { 1 << bits.min(4) };
        let indices: Vec<u8> = (0..(w * h) as usize)
            .map(|i| (rng.next_u8() ^ (i as u8)) % (pal_count as u8))
            .collect();
        let raw = if bits < 8 {
            pack_subbyte_rows(w, h, bits, &indices)
        } else {
            indices
        };
        let pal_slice = &palette[..pal_count * 3];

        let no_trns = encode_png_custom(
            &PngEncodeOptions {
                width: w,
                height: h,
                color_type: png::ColorType::Indexed,
                bit_depth: depth,
                filter: png::Filter::Sub,
                palette: Some(pal_slice),
                trns: None,
            },
            &raw,
        );
        let dec_no_trns = assert_matches_image_png(&no_trns, &format!("Indexed{bits}_no_tRNS"));
        assert_eq!(dec_no_trns.spec.format.layout, ChannelLayout::Rgb);

        let with_trns = encode_png_custom(
            &PngEncodeOptions {
                width: w,
                height: h,
                color_type: png::ColorType::Indexed,
                bit_depth: depth,
                filter: png::Filter::Up,
                palette: Some(pal_slice),
                trns: Some(&trns_alpha[..pal_count.min(trns_alpha.len())]),
            },
            &raw,
        );
        let dec_trns = assert_matches_image_png(&with_trns, &format!("Indexed{bits}_tRNS"));
        assert_eq!(dec_trns.spec.format.layout, ChannelLayout::Rgba);
        assert_eq!(dec_trns.spec.color.alpha, AlphaMode::Straight);
    }

    // 3. `tRNS` transparency key on Grayscale (8/16-bit -> GrayAlpha) and RGB (8/16-bit -> Rgba).
    let gray_trns = encode_png_custom(
        &PngEncodeOptions {
            width: 5,
            height: 4,
            color_type: png::ColorType::Grayscale,
            bit_depth: png::BitDepth::Eight,
            filter: png::Filter::Avg,
            palette: None,
            trns: Some(&0x0007u16.to_be_bytes()),
        },
        &(0..20u8).collect::<Vec<_>>(),
    );
    let dec_gt = assert_matches_image_png(&gray_trns, "Gray8_tRNS");
    assert_eq!(dec_gt.spec.format.layout, ChannelLayout::GrayAlpha);

    let rgb16_raw: Vec<u8> = (0..5 * 4 * 3)
        .flat_map(|i| ((i as u16) * 1024).to_be_bytes())
        .collect();
    let rgb16_trns_key = [0u16.to_be_bytes(), 0u16.to_be_bytes(), 0u16.to_be_bytes()].concat();
    let rgb16_trns = encode_png_custom(
        &PngEncodeOptions {
            width: 5,
            height: 4,
            color_type: png::ColorType::Rgb,
            bit_depth: png::BitDepth::Sixteen,
            filter: png::Filter::Paeth,
            palette: None,
            trns: Some(&rgb16_trns_key),
        },
        &rgb16_raw,
    );
    let dec_rt = assert_matches_image_png(&rgb16_trns, "Rgb16_tRNS");
    assert_eq!(dec_rt.spec.format.layout, ChannelLayout::Rgba);
    assert_eq!(dec_rt.spec.format.sample_type, SampleType::U16);

    // 4. Direct `encode_png` roundtrips across 8-bit and 16-bit L, LA, RGB, RGBA.
    for (layout, st, depth, ch) in [
        (ChannelLayout::Gray, SampleType::U8, BitDepth::B8, 1usize),
        (ChannelLayout::GrayAlpha, SampleType::U8, BitDepth::B8, 2),
        (ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, 3),
        (ChannelLayout::Rgba, SampleType::U8, BitDepth::B8, 4),
        (ChannelLayout::Gray, SampleType::U16, BitDepth::B16, 1),
        (ChannelLayout::GrayAlpha, SampleType::U16, BitDepth::B16, 2),
        (ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, 3),
        (ChannelLayout::Rgba, SampleType::U16, BitDepth::B16, 4),
    ] {
        let (w, h) = (9u32, 7u32);
        let fmt = PixelFormat::new(layout, st, depth, false).unwrap();
        let spec = ImageSpec::new(w, h, fmt).unwrap();
        let mut data =
            Vec::with_capacity((w * h) as usize * ch * if st == SampleType::U16 { 2 } else { 1 });
        for i in 0..(w * h) as usize * ch {
            if st == SampleType::U16 {
                let val = ((i * 1973 + 17) & 0xFFFF) as u16;
                data.extend_from_slice(&val.to_ne_bytes());
            } else {
                data.push(((i * 37 + 11) & 0xFF) as u8);
            }
        }
        let encoded = encode_png(&spec, &data).unwrap();
        let dec = assert_matches_image_png(&encoded, &format!("roundtrip_{layout:?}_{st:?}"));
        assert_eq!(dec.data, data);
    }
}

#[test]
fn png_suite_adam7_subtile_partial_passes_and_all_5_filters() {
    let mut rng = SplitMix64::new(0xADA7_0007);

    // Every 1x1..=7x7 square plus 1x7 and 7x1 exercises progressive empty Adam7 passes (passes 2..7).
    for (w, h) in [
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (6, 6),
        (7, 7),
        (1, 7),
        (7, 1),
        (13, 11),
    ] {
        // Test all 5 filter predictors (0=None, 1=Sub, 2=Up, 3=Avg, 4=Paeth) on RGBA8 Adam7.
        let filter_idx = (w + h) as usize % 5;
        let filter = [
            png::Filter::NoFilter,
            png::Filter::Sub,
            png::Filter::Up,
            png::Filter::Avg,
            png::Filter::Paeth,
        ][filter_idx];
        let rgba: Vec<u8> = (0..(w * h * 4) as usize).map(|_| rng.next_u8()).collect();
        let png_bytes = encode_png_adam7(
            &PngEncodeOptions {
                width: w,
                height: h,
                color_type: png::ColorType::Rgba,
                bit_depth: png::BitDepth::Eight,
                filter,
                palette: None,
                trns: None,
            },
            &rgba,
        );
        let dec =
            assert_matches_image_png(&png_bytes, &format!("Adam7_RGBA8_{w}x{h}_f{filter_idx}"));
        assert_eq!(dec.data, rgba);
    }

    // Explicit sweep of all 5 PNG filter predictors (0..=4) on Adam7 16-bit RGB and 4-bit Indexed + tRNS.
    for (filter_idx, filter) in [
        png::Filter::NoFilter,
        png::Filter::Sub,
        png::Filter::Up,
        png::Filter::Avg,
        png::Filter::Paeth,
    ]
    .into_iter()
    .enumerate()
    {
        let (w, h) = (9u32, 9u32);
        let rgb16_be: Vec<u8> = (0..(w * h * 3) as usize)
            .flat_map(|i| (((i * 257 + 13) & 0xFFFF) as u16).to_be_bytes())
            .collect();
        let p_rgb16 = encode_png_adam7(
            &PngEncodeOptions {
                width: w,
                height: h,
                color_type: png::ColorType::Rgb,
                bit_depth: png::BitDepth::Sixteen,
                filter,
                palette: None,
                trns: None,
            },
            &rgb16_be,
        );
        let dec16 = assert_matches_image_png(&p_rgb16, &format!("Adam7_RGB16_f{filter_idx}"));
        let expected_u16: Vec<u16> = rgb16_be
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(dec16.samples_u16().unwrap(), expected_u16);

        // 4-bit Indexed Adam7 with tRNS and sub-byte packing
        let idx_vals: Vec<u8> = (0..(w * h) as usize).map(|i| (i as u8) % 8).collect();
        let packed = pack_subbyte_rows(w, h, 4, &idx_vals);
        let pal: Vec<u8> = (0..8u8)
            .flat_map(|i| [i * 31, 255 - i * 29, i * 19])
            .collect();
        let trns = [255u8, 128, 0, 200, 255, 64, 10, 255];
        let p_idx = encode_png_adam7(
            &PngEncodeOptions {
                width: w,
                height: h,
                color_type: png::ColorType::Indexed,
                bit_depth: png::BitDepth::Four,
                filter,
                palette: Some(&pal),
                trns: Some(&trns),
            },
            &packed,
        );
        assert_matches_image_png(&p_idx, &format!("Adam7_Idx4_tRNS_f{filter_idx}"));
    }

    // 1-bit Grayscale Adam7 across 1x1..7x7 (passes with 0 pixels must not crash/shift).
    for (w, h) in [(1, 1), (3, 5), (7, 7)] {
        let bits: Vec<u8> = (0..(w * h) as usize).map(|i| (i & 1) as u8).collect();
        let packed = pack_subbyte_rows(w, h, 1, &bits);
        let p_l1 = encode_png_adam7(
            &PngEncodeOptions {
                width: w,
                height: h,
                color_type: png::ColorType::Grayscale,
                bit_depth: png::BitDepth::One,
                filter: png::Filter::NoFilter,
                palette: None,
                trns: None,
            },
            &packed,
        );
        assert_matches_image_png(&p_l1, &format!("Adam7_L1_{w}x{h}"));
    }
}

#[test]
fn png_suite_rejects_bad_crc_missing_iend_corrupt_zlib_and_handles_trailing_garbage() {
    let fmt = PixelFormat::RGBA8;
    let spec = ImageSpec::new(8, 8, fmt).unwrap();
    let data: Vec<u8> = (0..8 * 8 * 4).map(|i| (i * 13) as u8).collect();
    let valid = encode_png(&spec, &data).unwrap();
    assert_eq!(sniff_container(&valid), ContainerKind::Png);

    // 1. Invalid CRC on IHDR and IDAT -> rejected safely.
    let bad_ihdr_crc = corrupt_png_chunk_crc(&valid, b"IHDR");
    assert_rejected_safely(
        decode_png(&bad_ihdr_crc, &ResourceBudget::default()),
        "bad IHDR CRC",
    );
    let bad_idat_crc = corrupt_png_chunk_crc(&valid, b"IDAT");
    assert_rejected_safely(
        decode_png(&bad_idat_crc, &ResourceBudget::default()),
        "bad IDAT CRC",
    );

    // 2. Missing IEND -> rejected by both preflight and decode_png.
    let no_iend = strip_png_iend(&valid);
    assert_rejected_safely(
        check_container_preflight(&no_iend, &ResourceBudget::default()),
        "preflight missing IEND",
    );
    assert_rejected_safely(
        decode_png(&no_iend, &ResourceBudget::default()),
        "decode missing IEND",
    );

    // 3. Corrupt zlib stream inside IDAT (even with valid chunk CRC) -> rejected safely.
    let bad_zlib = corrupt_png_idat_zlib(&valid);
    assert_rejected_safely(
        decode_png(&bad_zlib, &ResourceBudget::default()),
        "corrupt IDAT zlib",
    );

    // 4. Trailing garbage:
    //    (a) Extra bytes AFTER valid IEND: spec stops at IEND (matches `image` crate cleanly, no panic).
    let mut after_iend = valid.clone();
    after_iend.extend_from_slice(b"TRAILING_GARBAGE_1234567890");
    assert_matches_image_png(&after_iend, "trailing_after_iend");

    //    (b) Corrupt/truncated chunk BEFORE IEND -> rejected safely.
    let mut corrupt_mid = valid[..valid.len() - 12].to_vec();
    corrupt_mid.extend_from_slice(&[0x00, 0x00, 0x00, 0x10, b'I', b'D', b'A', b'T', 0xFF, 0x00]);
    assert_rejected_safely(
        decode_png(&corrupt_mid, &ResourceBudget::default()),
        "truncated trailing IDAT before IEND",
    );

    let _unused = DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap();
}

#[test]
fn png_preflight_iccp_and_exif_hints_cover_eager_fallback_and_ordering() {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use libimg_codec::{CodecFormat, PreflightedBytes, decode_auto};
    use libimg_core::{BudgetKind, ImgError};
    use libimg_test::containers::{inject_png_chunk_before_iend, png_chunk_crc};

    let spec = ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap();
    let px = vec![
        12u8, 34, 56, 255, 78, 90, 12, 255, 34, 56, 78, 255, 90, 12, 34, 255,
    ];
    let base = encode_png(&spec, &px).unwrap();
    let budget = ResourceBudget::default();

    let inject_after_ihdr = |png: &[u8], ctype: &[u8; 4], payload: &[u8]| -> Vec<u8> {
        let chunk = png_chunk_crc(ctype, payload);
        let mut out = Vec::with_capacity(png.len() + chunk.len());
        out.extend_from_slice(&png[..33]);
        out.extend_from_slice(&chunk);
        out.extend_from_slice(&png[33..]);
        out
    };
    let make_iccp = |raw: &[u8]| -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(raw).unwrap();
        let z = enc.finish().unwrap();
        let mut payload = b"test\0\0".to_vec();
        payload.extend_from_slice(&z);
        payload
    };

    // Short (<128 B), exact 128 B, eager 512 B, under-declared (128 vs 300 B fallback),
    // and >64 KiB (70,000 B fallback).
    for (len, declared) in [
        (32usize, None),
        (128, Some(128u32)),
        (512, Some(512)),
        (300, Some(128)),
        (70_000, Some(70_000)),
    ] {
        let mut raw: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        if let Some(d) = declared {
            raw[..4].copy_from_slice(&d.to_be_bytes());
        }
        let png = inject_after_ihdr(&base, b"iCCP", &make_iccp(&raw));
        let d1 = decode_png(&png, &budget).unwrap();
        let (fmt, d2) = decode_auto(&png, &budget).unwrap();
        let d3 = PreflightedBytes::check(&png, &budget)
            .unwrap()
            .decode_format(CodecFormat::Png)
            .unwrap();
        assert_eq!(fmt, CodecFormat::Png);
        for d in [&d1, &d2, &d3] {
            assert_eq!(
                d.spec.color.icc_profile.as_deref(),
                Some(raw.as_slice()),
                "iCCP mismatch for len={len}, declared={declared:?}"
            );
            assert_eq!(d.data, px);
        }
    }

    // Under-declared iCCP exceeding tight max_metadata_bytes is still rejected.
    let mut sneaky = vec![0xABu8; 300];
    sneaky[..4].copy_from_slice(&128u32.to_be_bytes());
    let sneaky_png = inject_after_ihdr(&base, b"iCCP", &make_iccp(&sneaky));
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 200,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_png(&sneaky_png, &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // Corrupt trailing Adler-32 checksum in an eager-sized iCCP is rejected.
    let mut good_icc = vec![0x55u8; 256];
    good_icc[..4].copy_from_slice(&256u32.to_be_bytes());
    let mut bad_iccp = make_iccp(&good_icc);
    *bad_iccp.last_mut().unwrap() ^= 0xFF;
    let bad_png = inject_after_ihdr(&base, b"iCCP", &bad_iccp);
    assert!(matches!(
        decode_png(&bad_png, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // iCCP appearing after IDAT is ignored (matching extract_png_iccp_bounded_prefix).
    let post_idat_iccp = inject_png_chunk_before_iend(&base, b"iCCP", &make_iccp(&good_icc));
    let post_idat_dec = decode_png(&post_idat_iccp, &budget).unwrap();
    assert!(post_idat_dec.spec.color.icc_profile.is_none());

    // eXIf: post-IDAT captured, first wins when both pre- and post-IDAT exist, post-IEND ignored.
    let exif_a = b"II*\0\x08\0\0\0\0\0\0\0\0\0";
    let exif_b = b"MM\0*\0\0\0\x08\0\0\0\0\0\0";
    let post_exif = inject_png_chunk_before_iend(&base, b"eXIf", exif_b);
    assert_eq!(
        decode_png(&post_exif, &budget)
            .unwrap()
            .spec
            .exif
            .as_deref(),
        Some(exif_b.as_slice())
    );
    let both_exif = inject_after_ihdr(&post_exif, b"eXIf", exif_a);
    assert_eq!(
        decode_png(&both_exif, &budget)
            .unwrap()
            .spec
            .exif
            .as_deref(),
        Some(exif_a.as_slice())
    );
    let mut after_iend = base.clone();
    after_iend.extend_from_slice(&png_chunk_crc(b"eXIf", exif_a));
    assert!(
        decode_png(&after_iend, &budget)
            .unwrap()
            .spec
            .exif
            .is_none()
    );
}
