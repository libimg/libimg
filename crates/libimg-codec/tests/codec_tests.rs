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

use std::sync::Arc;

use image::ImageEncoder;
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, RawPackFormat, RawUnpackParams,
    check_container_prefix_preflight, check_container_preflight, check_source_preflight,
    decode_auto, decode_jpeg, decode_png, decode_pnm, decode_qoi, encode_format, encode_pam,
    encode_png, encode_pnm, encode_qoi, pack_raw_bayer, register_builtin_codecs, sniff_container,
    unpack_raw_bayer,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, CfaPattern, ChannelLayout, Cicp, CodecRegistry, ColorInfo,
    DecodeCapabilities, ImageSpec, ImgError, PixelFormat, ResourceBudget, SampleType,
};
use libimg_io::{ByteSource, MeteredSource, SliceSource};

fn sample_image(
    width: u32,
    height: u32,
    channels: u8,
    bits_per_sample: u8,
    color: ColorInfo,
) -> DecodedImage {
    let sample_bytes = if bits_per_sample > 8 { 2usize } else { 1usize };
    let total = (width as usize) * (height as usize) * (channels as usize) * sample_bytes;
    let mut data = vec![0u8; total];
    for y in 0..height as usize {
        for x in 0..width as usize {
            for c in 0..channels as usize {
                let idx = (y * width as usize + x) * channels as usize + c;
                if sample_bytes == 1 {
                    // Mix repeated pixels (triggers QOI RUN/INDEX), small deltas (DIFF/LUMA), and jumps (RGB/RGBA).
                    data[idx] = if x < 4 && y == 0 {
                        42
                    } else if c == 3 {
                        ((x * 17 + y * 31) & 0xFF) as u8
                    } else {
                        ((x * 5 + y * 9 + c * 43) & 0xFF) as u8
                    };
                } else {
                    let v = (((x * 97 + y * 193 + c * 1021) & 0xFFFF) as u16).to_ne_bytes();
                    data[idx * 2] = v[0];
                    data[idx * 2 + 1] = v[1];
                }
            }
        }
    }
    let layout = match channels {
        1 => ChannelLayout::Gray,
        2 => ChannelLayout::GrayAlpha,
        3 => ChannelLayout::Rgb,
        4 => ChannelLayout::Rgba,
        _ => unreachable!(),
    };
    let sample_type = if bits_per_sample > 8 {
        SampleType::U16
    } else {
        SampleType::U8
    };
    let bit_depth = BitDepth::new(bits_per_sample).unwrap();
    let fmt = PixelFormat::new(layout, sample_type, bit_depth, false).unwrap();
    let mut spec = ImageSpec::new(width, height, fmt).unwrap();
    spec.color = color;
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn png_chunk(chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(payload);
    out.extend_from_slice(&0u32.to_be_bytes());
    out
}

fn build_synthetic_png(ihdr_w: u32, ihdr_h: u32, extra_chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&ihdr_w.to_be_bytes());
    ihdr.extend_from_slice(&ihdr_h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // RGBA
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);
    out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    for (tag, payload) in extra_chunks {
        out.extend_from_slice(&png_chunk(tag, payload));
    }
    out.extend_from_slice(&png_chunk(b"IEND", &[]));
    out
}

#[test]
fn pnm_and_pam_roundtrip_variants() {
    for (channels, bits, kind_tag) in [
        (1u8, 8u8, "P5_8"),
        (1u8, 16u8, "P5_16"),
        (3u8, 8u8, "P6_8"),
        (3u8, 16u8, "P6_16"),
        (2u8, 8u8, "PAM_GA"),
        (4u8, 8u8, "PAM_RGBA"),
        (4u8, 16u8, "PAM_RGBA16"),
    ] {
        let img = sample_image(19, 13, channels, bits, ColorInfo::default());
        let encoded = match (channels, bits) {
            (1 | 3, _) => encode_pnm(&img.spec, &img.data).expect(kind_tag),
            (2 | 4, _) => encode_pam(&img.spec, &img.data).expect(kind_tag),
            _ => unreachable!(),
        };
        assert_eq!(sniff_container(&encoded), ContainerKind::Pnm);
        let decoded = decode_pnm(&encoded, &ResourceBudget::default()).expect(kind_tag);
        assert_eq!(decoded.spec.width, 19);
        assert_eq!(decoded.spec.height, 13);
        assert_eq!(decoded.spec.format.layout, img.spec.format.layout);
        assert_eq!(decoded.spec.format.sample_type, img.spec.format.sample_type);
        assert_eq!(decoded.data, img.data, "mismatch for {kind_tag}");

        let (fmt, auto) = decode_auto(&encoded, &ResourceBudget::default()).expect(kind_tag);
        assert_eq!(fmt, CodecFormat::Pnm);
        assert_eq!(auto.data, img.data);
    }
}

#[test]
fn pnm_comments_and_malformed_maxval() {
    let raw = b"P6\n# header comment\n2 # width\n2\n# maxval\n255\n\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c";
    let decoded = decode_pnm(raw, &ResourceBudget::default()).unwrap();
    assert_eq!(decoded.spec.width, 2);
    assert_eq!(decoded.spec.height, 2);
    assert_eq!(decoded.data.len(), 12);

    let bad_maxval = b"P6\n2 2\n0\n\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    let err = decode_pnm(bad_maxval, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));
}

#[test]
fn qoi_roundtrip_all_opcodes_and_cross_check() {
    for (channels, color) in [
        (3u8, ColorInfo::srgb()),
        (4u8, ColorInfo::srgb()),
        (4u8, ColorInfo::from_cicp(Cicp::SRGB, AlphaMode::Straight)),
    ] {
        let img = sample_image(37, 23, channels, 8, color);
        let encoded = encode_qoi(&img.spec, &img.data).unwrap();
        assert_eq!(sniff_container(&encoded), ContainerKind::Qoi);
        let decoded = decode_qoi(&encoded, &ResourceBudget::default()).unwrap();
        assert_eq!(decoded.spec.width, img.spec.width);
        assert_eq!(decoded.spec.height, img.spec.height);
        assert_eq!(decoded.spec.format.layout, img.spec.format.layout);
        assert_eq!(decoded.data, img.data);

        // Cross-verify against external `image` crate QOI decoder.
        let ext = image::load_from_memory_with_format(&encoded, image::ImageFormat::Qoi).unwrap();
        if channels == 3 {
            assert_eq!(ext.into_rgb8().into_raw(), img.data);
        } else {
            assert_eq!(ext.into_rgba8().into_raw(), img.data);
        }
    }

    // Truncated QOI missing 8-byte end marker is rejected in preflight (B10).
    let img4 = sample_image(4, 4, 4, 8, ColorInfo::default());
    let mut bad = encode_qoi(&img4.spec, &img4.data).unwrap();
    bad.pop();
    let err = decode_qoi(&bad, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));
}

#[test]
fn png_roundtrip_bit_depths_and_colorimetry() {
    for (channels, bits) in [(1, 8), (1, 16), (2, 8), (3, 8), (3, 16), (4, 8), (4, 16)] {
        let color = ColorInfo {
            cicp: Some(Cicp::REC2020_PQ),
            icc_profile: Some(Arc::from(&b"FAKE_ICC_BLOB_1234"[..])),
            alpha: if channels % 2 == 0 {
                AlphaMode::Straight
            } else {
                AlphaMode::Opaque
            },
            ..ColorInfo::from_cicp(Cicp::REC2020_PQ, AlphaMode::Straight)
        };
        let img = sample_image(25, 17, channels, bits, color);
        let encoded = encode_png(&img.spec, &img.data).unwrap();
        assert_eq!(sniff_container(&encoded), ContainerKind::Png);
        let decoded = decode_png(&encoded, &ResourceBudget::default()).unwrap();
        assert_eq!(decoded.spec.width, 25);
        assert_eq!(decoded.spec.height, 17);
        assert_eq!(decoded.spec.format.layout, img.spec.format.layout);
        assert_eq!(decoded.spec.format.sample_type, img.spec.format.sample_type);
        assert_eq!(decoded.data, img.data);
        assert_eq!(decoded.spec.color.cicp, Some(Cicp::REC2020_PQ));
        assert_eq!(
            decoded.spec.color.icc_profile.as_deref(),
            Some(&b"FAKE_ICC_BLOB_1234"[..])
        );
    }

    // Cross-check 8-bit RGBA decode against `image` crate PNG encoder.
    let img = sample_image(21, 15, 4, 8, ColorInfo::default());
    let mut ext_png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut ext_png)
        .write_image(&img.data, 21, 15, image::ExtendedColorType::Rgba8)
        .unwrap();
    let (fmt, decoded) = decode_auto(&ext_png, &ResourceBudget::default()).unwrap();
    assert_eq!(fmt, CodecFormat::Png);
    assert_eq!(decoded.data, img.data);
}

#[test]
fn jpeg_baseline_decode_and_icc_profile() {
    let img = sample_image(32, 24, 3, 8, ColorInfo::default());
    let mut jpg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 95)
        .write_image(&img.data, 32, 24, image::ExtendedColorType::Rgb8)
        .unwrap();

    assert_eq!(sniff_container(&jpg), ContainerKind::Jpeg);
    let report = check_container_preflight(&jpg, &ResourceBudget::default()).unwrap();
    assert_eq!(report.container, ContainerKind::Jpeg);
    assert_eq!(report.width, Some(32));
    assert_eq!(report.height, Some(24));
    assert_eq!(report.progressive_scans, 1);

    let decoded = decode_jpeg(&jpg, &ResourceBudget::default()).unwrap();
    assert_eq!(decoded.spec.width, 32);
    assert_eq!(decoded.spec.height, 24);
    assert_eq!(decoded.spec.format.layout, ChannelLayout::Rgb);
    assert_eq!(decoded.spec.format.sample_type, SampleType::U8);
    assert_eq!(decoded.data.len(), 32 * 24 * 3);

    // Inject an APP2 ICC_PROFILE segment after SOI (bytes 0..2).
    let mut icc_seg_payload = Vec::from(&b"ICC_PROFILE\0\x01\x01"[..]);
    icc_seg_payload.extend_from_slice(b"TEST_JPEG_ICC_PROFILE");
    let mut jpg_with_icc = Vec::with_capacity(jpg.len() + icc_seg_payload.len() + 4);
    jpg_with_icc.extend_from_slice(&jpg[..2]);
    jpg_with_icc.extend_from_slice(&[0xFF, 0xE2]);
    jpg_with_icc.extend_from_slice(&((icc_seg_payload.len() + 2) as u16).to_be_bytes());
    jpg_with_icc.extend_from_slice(&icc_seg_payload);
    jpg_with_icc.extend_from_slice(&jpg[2..]);

    let (fmt, decoded_icc) = decode_auto(&jpg_with_icc, &ResourceBudget::default()).unwrap();
    assert_eq!(fmt, CodecFormat::Jpeg);
    assert_eq!(
        decoded_icc.spec.color.icc_profile.as_deref(),
        Some(&b"TEST_JPEG_ICC_PROFILE"[..])
    );
}

#[test]
fn raw_bayer_pack_unpack_roundtrips() {
    let width = 16u32;
    let height = 8u32;
    let pixels: Vec<u16> = (0..(width * height) as u16)
        .map(|i| i.wrapping_mul(137))
        .collect();

    for pack in [
        RawPackFormat::Packed12Be,
        RawPackFormat::Packed12Le,
        RawPackFormat::Packed14Be,
        RawPackFormat::Packed14Le,
        RawPackFormat::Unpacked16Le { bit_depth: 12 },
        RawPackFormat::Unpacked16Be { bit_depth: 16 },
    ] {
        let bits = pack.bit_depth().unwrap().bits();
        let mask = if bits == 16 {
            0xFFFFu16
        } else {
            (1u16 << bits) - 1
        };
        let masked: Vec<u16> = pixels.iter().map(|&v| v & mask).collect();
        let fmt = PixelFormat::new(
            ChannelLayout::Cfa {
                pattern: CfaPattern::Rggb,
            },
            SampleType::U16,
            pack.bit_depth().unwrap(),
            false,
        )
        .unwrap();
        let spec = ImageSpec::new(width, height, fmt).unwrap();
        let mut raw_bytes = Vec::with_capacity(masked.len() * 2);
        for &v in &masked {
            raw_bytes.extend_from_slice(&v.to_ne_bytes());
        }
        let params = RawUnpackParams {
            width,
            height,
            pack,
            pattern: CfaPattern::Rggb,
            row_stride_bytes: None,
        };
        let packed = pack_raw_bayer(&spec, &raw_bytes, pack).unwrap();
        let decoded = unpack_raw_bayer(&packed, params, &ResourceBudget::default()).unwrap();
        assert_eq!(
            decoded.spec.format.layout,
            ChannelLayout::Cfa {
                pattern: CfaPattern::Rggb
            }
        );
        assert_eq!(decoded.spec.format.sample_type, SampleType::U16);
        let unpacked = decoded.samples_u16().unwrap();
        assert_eq!(unpacked, masked, "RAW roundtrip failed for {pack:?}");
    }
}

#[test]
fn adversarial_preflight_bombs_b1_through_b10() {
    // B1: High-ratio DEFLATE PNG bomb (1024x1024 RGBA = 4 MiB uncompressed vs 4-byte IDAT -> 1,000,000x ratio).
    let b1_budget = ResourceBudget {
        max_decompressed_ratio: 200,
        ..ResourceBudget::default()
    };
    let b1_png = build_synthetic_png(1024, 1024, &[(b"IDAT", &[0x78, 0x9C, 0x03, 0x00])]);
    let err = check_container_preflight(&b1_png, &b1_budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        }
    ));

    // B2: Dimension bomb (65536 x 65536 QOI).
    let mut b2_qoi = Vec::from(*b"qoif");
    b2_qoi.extend_from_slice(&65_536u32.to_be_bytes());
    b2_qoi.extend_from_slice(&65_536u32.to_be_bytes());
    b2_qoi.push(4);
    b2_qoi.push(0);
    b2_qoi.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
    let b2_budget = ResourceBudget {
        max_width: 16_384,
        ..ResourceBudget::default()
    };
    let err = check_container_preflight(&b2_qoi, &b2_budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        }
    ));

    // B3: Progressive JPEG scan bomb (> max_scans).
    let b3_budget = ResourceBudget {
        max_scans: 2,
        ..ResourceBudget::default()
    };
    let mut b3_jpg = vec![0xFF, 0xD8];
    b3_jpg.extend_from_slice(&[0xFF, 0xC2, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    for _ in 0..3 {
        b3_jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);
    }
    b3_jpg.extend_from_slice(&[0xFF, 0xD9]);
    let err = check_container_preflight(&b3_jpg, &b3_budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Scans,
            ..
        }
    ));

    // B4: Multi-frame APNG bomb (acTL num_frames > max_frames).
    let b4_budget = ResourceBudget {
        max_frames: 8,
        ..ResourceBudget::default()
    };
    let mut actl = Vec::new();
    actl.extend_from_slice(&100u32.to_be_bytes());
    actl.extend_from_slice(&0u32.to_be_bytes());
    let b4_png = build_synthetic_png(8, 8, &[(b"acTL", &actl), (b"IDAT", &[1, 2, 3, 4])]);
    let err = check_container_preflight(&b4_png, &b4_budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        }
    ));

    // B5: PNG metadata bomb (> max_metadata_bytes).
    let b5_budget = ResourceBudget {
        max_metadata_bytes: 64,
        ..ResourceBudget::default()
    };
    let big_meta = vec![b'A'; 128];
    let b5_png = build_synthetic_png(8, 8, &[(b"tEXt", &big_meta), (b"IDAT", &[1, 2, 3, 4])]);
    let err = check_container_preflight(&b5_png, &b5_budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        }
    ));

    // B6: Cyclic TIFF IFD pointer.
    let b6_tiff = vec![
        b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, // IFD0 @ offset 8
        0x01, 0x00, // 1 entry
        0x00, 0x01, 0x04, 0x00, 0x01, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, // width=8
        0x08, 0x00, 0x00, 0x00, // next_ifd = 8 (SELF-CYCLE!)
    ];
    let err = check_container_preflight(&b6_tiff, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(err, ImgError::CycleDetected { .. }));

    // B7: Deeply nested ISOBMFF boxes (> max_recursion_depth).
    let b7_budget = ResourceBudget {
        max_recursion_depth: 3,
        ..ResourceBudget::default()
    };
    let mut inner = Vec::new();
    for _ in 0..5 {
        let mut wrapped = Vec::new();
        wrapped.extend_from_slice(&((8 + inner.len()) as u32).to_be_bytes());
        wrapped.extend_from_slice(b"moov");
        wrapped.extend_from_slice(&inner);
        inner = wrapped;
    }
    let mut b7_iso = Vec::new();
    b7_iso.extend_from_slice(&16u32.to_be_bytes());
    b7_iso.extend_from_slice(b"ftyp");
    b7_iso.extend_from_slice(b"avif");
    b7_iso.extend_from_slice(&0u32.to_be_bytes());
    b7_iso.extend_from_slice(&inner);
    let err = check_container_preflight(&b7_iso, &b7_budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::RecursionDepth,
            ..
        }
    ));

    // B8: ISOBMFF grid tile-count bomb.
    let b8_budget = ResourceBudget {
        max_tile_count: 16,
        ..ResourceBudget::default()
    };
    let mut b8_iso = Vec::new();
    b8_iso.extend_from_slice(&16u32.to_be_bytes());
    b8_iso.extend_from_slice(b"ftyp");
    b8_iso.extend_from_slice(b"avif");
    b8_iso.extend_from_slice(&0u32.to_be_bytes());
    // grid box: 8 header + 8 payload (ver, flags=0, rows-1=99, cols-1=99, w=64, h=64 => 10_000 tiles)
    b8_iso.extend_from_slice(&16u32.to_be_bytes());
    b8_iso.extend_from_slice(b"grid");
    b8_iso.extend_from_slice(&[0, 0, 99, 99, 0, 64, 0, 64]);
    let err = check_container_preflight(&b8_iso, &b8_budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::TileCount,
            ..
        }
    ));

    // B9: Oversized PNG chunk length > max_chunk_bytes.
    let b9_budget = ResourceBudget {
        max_chunk_bytes: 32,
        ..ResourceBudget::default()
    };
    let b9_png = build_synthetic_png(8, 8, &[(b"IDAT", &[0u8; 64])]);
    let err = check_container_preflight(&b9_png, &b9_budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        }
    ));

    // B10: Truncated PNG missing IEND.
    let mut b10_png = build_synthetic_png(8, 8, &[(b"IDAT", &[1, 2, 3, 4])]);
    b10_png.truncate(b10_png.len() - 12);
    let err = check_container_preflight(&b10_png, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));

    // Prefix preflight (`is_complete = false`): valid partial PNG prefix passes while bomb fails.
    let prefix = &b10_png[..b10_png.len() - 2];
    let ok_prefix =
        check_container_prefix_preflight(prefix, false, &ResourceBudget::default()).unwrap();
    assert_eq!(ok_prefix.width, Some(8));
    assert_eq!(ok_prefix.height, Some(8));
    let tiny_budget = ResourceBudget {
        max_width: 4,
        ..ResourceBudget::default()
    };
    let err_prefix = check_container_prefix_preflight(prefix, false, &tiny_budget).unwrap_err();
    assert!(matches!(
        err_prefix,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        }
    ));
}

#[test]
fn source_preflight_reads_bounded_window_and_registry_registers_all() {
    let img = sample_image(16, 16, 3, 8, ColorInfo::default());
    let encoded = encode_format(&img, CodecFormat::Png).unwrap();
    let src = SliceSource::new(&encoded);
    let report = check_source_preflight(&src, &ResourceBudget::default()).unwrap();
    assert_eq!(report.container, ContainerKind::Png);
    assert_eq!(report.width, Some(16));
    assert_eq!(report.height, Some(16));

    let mut reg = CodecRegistry::new();
    register_builtin_codecs(&mut reg).unwrap();
    for id in [
        "pnm", "qoi", "png", "jpeg", "raw", "tiff", "webp", "exr", "gif",
    ] {
        assert!(reg.get(id).is_some(), "missing builtin codec {id}");
    }
}

struct NonSliceBytes<'a>(&'a [u8]);

impl ByteSource for NonSliceBytes<'_> {
    fn len(&self) -> Option<u64> {
        Some(self.0.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, ImgError> {
        let off = usize::try_from(offset).unwrap_or(self.0.len());
        if off >= self.0.len() {
            return Ok(0);
        }
        let n = (self.0.len() - off).min(dst.len());
        dst[..n].copy_from_slice(&self.0[off..off + n]);
        Ok(n)
    }
}

#[test]
fn non_slice_metered_source_preflight_reads_at_most_64_kib_on_bomb() {
    let mut payload = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    payload.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    payload.extend_from_slice(&png_chunk(b"IDAT", &vec![0u8; 128 * 1024]));
    payload.extend_from_slice(&png_chunk(b"IEND", &[]));

    let metered = MeteredSource::new(NonSliceBytes(&payload));
    let err = check_source_preflight(&metered, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        }
    ));
    let snap = metered.meter().snapshot();
    assert!(
        snap.bytes_read <= 64 * 1024,
        "expected <= 64 KiB read, got {}",
        snap.bytes_read
    );
}

#[test]
fn preflight_png_rejects_apng_frame_amplification_and_tight_png_limits() {
    let img = sample_image(64, 64, 4, 8, ColorInfo::default());
    let base_png = encode_png(&img.spec, &img.data).unwrap();

    // Inject an acTL chunk claiming 200 frames before IDAT.
    let idat_pos = base_png.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
    let mut apng = Vec::new();
    apng.extend_from_slice(&base_png[..idat_pos]);
    let mut actl = Vec::new();
    actl.extend_from_slice(&200u32.to_be_bytes());
    actl.extend_from_slice(&0u32.to_be_bytes());
    apng.extend_from_slice(&png_chunk(b"acTL", &actl));
    apng.extend_from_slice(&base_png[idat_pos..]);

    let budget = ResourceBudget {
        max_live_bytes: 512 * 1024,
        max_frames: 1000,
        ..ResourceBudget::default()
    };
    let err = check_container_preflight(&apng, &budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        }
    ));

    // Also verify decode_png honors tight max_live_bytes with headroom for png::Limits::bytes.
    let tight = ResourceBudget {
        max_live_bytes: 20_000, // single 64x64 RGBA is 16_384 bytes; 20_000 / 2 = 10_000 internal limit
        ..ResourceBudget::default()
    };
    assert!(decode_png(&base_png, &tight).is_ok());
}

#[test]
fn preflight_jpeg_rejects_oversized_mcu_sampling_and_accounts_for_scratch() {
    // Craft minimal JPEG with SOF0 (8-bit, 16x16, 3 comps) where H*V sum = 12 > 10.
    let mut bad_mcu = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 17, 8, 0, 16, 0, 16, 3];
    bad_mcu.extend_from_slice(&[1, 0x22, 0]); // 2*2 = 4
    bad_mcu.extend_from_slice(&[2, 0x22, 0]); // 2*2 = 4
    bad_mcu.extend_from_slice(&[3, 0x22, 0]); // 2*2 = 4 -> sum 12 > 10
    bad_mcu.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0, 0, 63, 0, 0xFF, 0xD9]);
    let err = check_container_preflight(&bad_mcu, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));

    // Verify valid JPEG preflight includes MCU scratch above raw output size (64 * 64 * 3 = 12_288).
    let img = sample_image(64, 64, 3, 8, ColorInfo::default());
    let mut jpg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 90)
        .write_image(&img.data, 64, 64, image::ExtendedColorType::Rgb8)
        .unwrap();
    let report = check_container_preflight(&jpg, &ResourceBudget::default()).unwrap();
    assert!(report.estimated_live_bytes > 64 * 64 * 3);
}

#[test]
fn preflight_tiff_and_isobmff_guard_metadata_and_iloc_product() {
    // Classic TIFF with out-of-line tag 270 (ImageDescription) claiming 1024 bytes when max_metadata_bytes = 64.
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes());
    tiff.extend_from_slice(&1u16.to_le_bytes()); // 1 IFD entry
    tiff.extend_from_slice(&270u16.to_le_bytes()); // ImageDescription
    tiff.extend_from_slice(&2u16.to_le_bytes()); // ASCII
    tiff.extend_from_slice(&1024u32.to_le_bytes());
    tiff.extend_from_slice(&26u32.to_le_bytes()); // offset after IFD
    tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    tiff.extend(std::iter::repeat_n(b'A', 1024));

    let tight_meta = ResourceBudget {
        max_metadata_bytes: 64,
        ..ResourceBudget::default()
    };
    let err = check_container_preflight(&tiff, &tight_meta).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        }
    ));

    // ISOBMFF iloc box where item_count = 3, each with extent_count = 2 -> total_extents = 6 > max_ifd_entries(4).
    let mut isobmff = Vec::new();
    isobmff.extend_from_slice(&24u32.to_be_bytes());
    isobmff.extend_from_slice(b"ftyp");
    isobmff.extend_from_slice(b"heic");
    isobmff.extend_from_slice(&0u32.to_be_bytes());
    isobmff.extend_from_slice(b"heic");
    isobmff.extend_from_slice(b"mif1");

    let mut iloc = Vec::new();
    iloc.extend_from_slice(&[0u8, 0, 0, 0]); // fullbox version=0, flags=0
    iloc.extend_from_slice(&[0x00, 0x00]); // offset_size=0, length_size=0, base_offset_size=0
    iloc.extend_from_slice(&3u16.to_be_bytes()); // item_count = 3
    for id in 1u16..=3 {
        iloc.extend_from_slice(&id.to_be_bytes());
        iloc.extend_from_slice(&0u16.to_be_bytes()); // dref
        iloc.extend_from_slice(&2u16.to_be_bytes()); // extent_count = 2
    }
    let iloc_box_len = (8 + iloc.len()) as u32;
    let mut meta_payload = vec![0u8; 4]; // fullbox
    meta_payload.extend_from_slice(&iloc_box_len.to_be_bytes());
    meta_payload.extend_from_slice(b"iloc");
    meta_payload.extend_from_slice(&iloc);

    let meta_box_len = (8 + meta_payload.len()) as u32;
    isobmff.extend_from_slice(&meta_box_len.to_be_bytes());
    isobmff.extend_from_slice(b"meta");
    isobmff.extend_from_slice(&meta_payload);

    let tight_ifd = ResourceBudget {
        max_ifd_entries: 4,
        ..ResourceBudget::default()
    };
    let err_iloc = check_container_preflight(&isobmff, &tight_ifd).unwrap_err();
    assert!(matches!(
        err_iloc,
        ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        }
    ));
}

#[test]
fn pnm_bounds_comments_and_scales_non_255_maxval_and_qoi_rejects_overlong_run() {
    // 1. Multi-KiB newline-less PNM comment exceeding tight max_metadata_bytes.
    let mut pnm_comment_bomb = b"P5\n# ".to_vec();
    pnm_comment_bomb.extend(std::iter::repeat_n(b'x', 4096));
    pnm_comment_bomb.extend_from_slice(b"\n2 2\n255\n\x00\x00\x00\x00");
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 128,
        ..ResourceBudget::default()
    };
    let err = decode_pnm(&pnm_comment_bomb, &tight_meta).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        }
    ));

    // 2. Netpbm maxval = 15 scaling -> sample 15 maps to 255, sample 0 maps to 0.
    let pnm_15 = b"P5\n2 1\n15\n\x00\x0f";
    let decoded = decode_pnm(pnm_15, &ResourceBudget::default()).unwrap();
    assert_eq!(decoded.data, vec![0u8, 255u8]);

    // 3. Overlong final QOI_OP_RUN on a 1x1 RGB image (run=2 -> run leaves remainder 1 != 0).
    let mut bad_qoi = Vec::new();
    bad_qoi.extend_from_slice(b"qoif");
    bad_qoi.extend_from_slice(&1u32.to_be_bytes());
    bad_qoi.extend_from_slice(&1u32.to_be_bytes());
    bad_qoi.push(3);
    bad_qoi.push(0);
    bad_qoi.push(0xC0 | 1); // QOI_OP_RUN length 2 for 1-pixel image
    bad_qoi.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
    let err_qoi = decode_qoi(&bad_qoi, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(err_qoi, ImgError::MalformedContainer { .. }));
}

#[test]
fn preflight_png_r2_guards_iccp_unknown_chunks_split_apng_ratio_and_many_idat() {
    // 1. iCCP zlib bomb: 512 B zlib payload inflating to 128 KiB -> blocked by decode_png Limits::bytes.
    let img = sample_image(16, 16, 4, 8, ColorInfo::default());
    let base_png = encode_png(&img.spec, &img.data).unwrap();
    let idat_pos = base_png.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
    let mut inflated = vec![0u8; 128 * 1024];
    // Give zlib a valid header via flate2/png? Build minimal stored/deflated stream with png crate?
    // Even simpler: compress 128 KiB of zeros using flate2? We can encode a valid 128 KiB PNG with
    // png_codec or extract zlib payload from an encoded PNG with 128 KiB zeros!
    let zero_spec = ImageSpec::new(
        256,
        512,
        PixelFormat::new(ChannelLayout::Gray, SampleType::U8, BitDepth::B8, false).unwrap(),
    )
    .unwrap();
    let zero_png = encode_png(&zero_spec, &inflated).unwrap();
    inflated.clear();
    let mut cur_z = &zero_png[8..];
    while cur_z.len() >= 12 {
        let len = u32::from_be_bytes([cur_z[0], cur_z[1], cur_z[2], cur_z[3]]) as usize;
        let ctype = &cur_z[4..8];
        if ctype == b"IDAT" {
            inflated.extend_from_slice(&cur_z[8..8 + len]);
        }
        cur_z = &cur_z[12 + len..];
    }
    let mut iccp_payload = b"icc\0\x00".to_vec();
    iccp_payload.extend_from_slice(&inflated);

    let mut iccp_bomb = Vec::new();
    iccp_bomb.extend_from_slice(&base_png[..idat_pos]);
    iccp_bomb.extend_from_slice(&png_chunk(b"iCCP", &iccp_payload));
    iccp_bomb.extend_from_slice(&base_png[idat_pos..]);
    let iccp_budget = ResourceBudget {
        max_metadata_bytes: 16 * 1024,
        max_live_bytes: 64 * 1024 * 1024,
        ..ResourceBudget::default()
    };
    let err_iccp = decode_png(&iccp_bomb, &iccp_budget).unwrap_err();
    assert!(matches!(
        err_iccp,
        ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        }
    ));

    // 2. Unknown ancillary chunk counted against max_metadata_bytes.
    let mut unk_png = Vec::new();
    unk_png.extend_from_slice(&base_png[..idat_pos]);
    unk_png.extend_from_slice(&png_chunk(b"zUNK", &vec![0u8; 512]));
    unk_png.extend_from_slice(&base_png[idat_pos..]);
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 128,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        check_container_preflight(&unk_png, &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // 3. Frame-0 IDAT bomb cannot be diluted by large frame-1 fdAT.
    let mut big_ihdr = Vec::new();
    big_ihdr.extend_from_slice(&256u32.to_be_bytes());
    big_ihdr.extend_from_slice(&256u32.to_be_bytes());
    big_ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    let mut split_apng = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    split_apng.extend_from_slice(&png_chunk(b"IHDR", &big_ihdr));
    let mut actl = Vec::new();
    actl.extend_from_slice(&2u32.to_be_bytes());
    actl.extend_from_slice(&0u32.to_be_bytes());
    split_apng.extend_from_slice(&png_chunk(b"acTL", &actl));
    split_apng.extend_from_slice(&png_chunk(b"IDAT", &[0u8; 16])); // tiny 16 B frame-0 IDAT vs 262 KiB raw
    split_apng.extend_from_slice(&png_chunk(b"fdAT", &vec![0u8; 64 * 1024]));
    split_apng.extend_from_slice(&png_chunk(b"IEND", &[]));
    assert!(matches!(
        check_container_preflight(&split_apng, &ResourceBudget::default()),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));

    // 4. Multi-IDAT PNG (> max_ifd_entries chunks) is NOT falsely rejected as IfdEntries.
    let mut many_idat = Vec::new();
    many_idat.extend_from_slice(&base_png[..idat_pos]);
    for _ in 0..32 {
        many_idat.extend_from_slice(&png_chunk(b"IDAT", &[1, 2, 3, 4]));
    }
    many_idat.extend_from_slice(&png_chunk(b"IEND", &[]));
    let tight_ifd = ResourceBudget {
        max_ifd_entries: 8,
        ..ResourceBudget::default()
    };
    assert!(check_container_preflight(&many_idat, &tight_ifd).is_ok());
}

#[test]
fn preflight_tiff_bigtiff_u64_dims_multichannel_bps_and_prefix_openexr_decreasing_y() {
    // 1. BigTIFF with inline LONG8 (type=16) width = 0x1_0000_0008 must trigger BudgetExceeded(Width), not truncate to 8.
    let mut btiff = Vec::new();
    btiff.extend_from_slice(b"II");
    btiff.extend_from_slice(&43u16.to_le_bytes());
    btiff.extend_from_slice(&8u16.to_le_bytes());
    btiff.extend_from_slice(&0u16.to_le_bytes());
    btiff.extend_from_slice(&16u64.to_le_bytes());
    btiff.extend_from_slice(&2u64.to_le_bytes()); // 2 entries
    // Width = 0x1_0000_0008 (LONG8)
    btiff.extend_from_slice(&256u16.to_le_bytes());
    btiff.extend_from_slice(&16u16.to_le_bytes());
    btiff.extend_from_slice(&1u64.to_le_bytes());
    btiff.extend_from_slice(&0x1_0000_0008u64.to_le_bytes());
    // Height = 4 (LONG8)
    btiff.extend_from_slice(&257u16.to_le_bytes());
    btiff.extend_from_slice(&16u16.to_le_bytes());
    btiff.extend_from_slice(&1u64.to_le_bytes());
    btiff.extend_from_slice(&4u64.to_le_bytes());
    btiff.extend_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        check_container_preflight(&btiff, &ResourceBudget::default()),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));

    // 2. Classic TIFF RGB16 with BitsPerSample = [16, 16, 16] (count=3, out-of-line) computes 2x live bytes vs 8-bit.
    let mut tiff16 = Vec::new();
    tiff16.extend_from_slice(b"II");
    tiff16.extend_from_slice(&42u16.to_le_bytes());
    tiff16.extend_from_slice(&8u32.to_le_bytes());
    tiff16.extend_from_slice(&4u16.to_le_bytes()); // 4 entries: 2+4*12+4 = 54
    // W=100
    tiff16.extend_from_slice(&256u16.to_le_bytes());
    tiff16.extend_from_slice(&4u16.to_le_bytes());
    tiff16.extend_from_slice(&1u32.to_le_bytes());
    tiff16.extend_from_slice(&100u32.to_le_bytes());
    // H=100
    tiff16.extend_from_slice(&257u16.to_le_bytes());
    tiff16.extend_from_slice(&4u16.to_le_bytes());
    tiff16.extend_from_slice(&1u32.to_le_bytes());
    tiff16.extend_from_slice(&100u32.to_le_bytes());
    // BitsPerSample: SHORT[3] at offset 62
    tiff16.extend_from_slice(&258u16.to_le_bytes());
    tiff16.extend_from_slice(&3u16.to_le_bytes());
    tiff16.extend_from_slice(&3u32.to_le_bytes());
    tiff16.extend_from_slice(&62u32.to_le_bytes());
    // SamplesPerPixel = 3
    tiff16.extend_from_slice(&277u16.to_le_bytes());
    tiff16.extend_from_slice(&3u16.to_le_bytes());
    tiff16.extend_from_slice(&1u32.to_le_bytes());
    tiff16.extend_from_slice(&3u32.to_le_bytes());
    tiff16.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    assert_eq!(tiff16.len(), 62);
    tiff16.extend_from_slice(&16u16.to_le_bytes());
    tiff16.extend_from_slice(&16u16.to_le_bytes());
    tiff16.extend_from_slice(&16u16.to_le_bytes());
    let rep_t16 = check_container_preflight(&tiff16, &ResourceBudget::default()).unwrap();
    assert_eq!(rep_t16.estimated_live_bytes, 100 * 100 * 3 * 2);
    // Prefix view truncated before out-of-line BitsPerSample still succeeds under !is_complete.
    assert!(
        check_container_prefix_preflight(&tiff16[..62], false, &ResourceBudget::default()).is_ok()
    );

    // 2b. Big-Endian (MM) RGB16 TIFF with out-of-line BitsPerSample (tag 258 SHORT[3] @ 0x0000_003E)
    // and LE TIFF with out-of-line BYTE tag (tag 700 XMP @ 0x0000_0100, low byte = 0x00) must not truncate offsets.
    let mut tiff_be = Vec::new();
    tiff_be.extend_from_slice(&[b'M', b'M', 0x00, 0x2A]);
    tiff_be.extend_from_slice(&8u32.to_be_bytes());
    tiff_be.extend_from_slice(&4u16.to_be_bytes());
    // W=50
    tiff_be.extend_from_slice(&256u16.to_be_bytes());
    tiff_be.extend_from_slice(&4u16.to_be_bytes());
    tiff_be.extend_from_slice(&1u32.to_be_bytes());
    tiff_be.extend_from_slice(&50u32.to_be_bytes());
    // H=40
    tiff_be.extend_from_slice(&257u16.to_be_bytes());
    tiff_be.extend_from_slice(&4u16.to_be_bytes());
    tiff_be.extend_from_slice(&1u32.to_be_bytes());
    tiff_be.extend_from_slice(&40u32.to_be_bytes());
    // BitsPerSample: SHORT[3] at offset 62 (0x0000_003E — high u16 bytes are 0x0000!)
    tiff_be.extend_from_slice(&258u16.to_be_bytes());
    tiff_be.extend_from_slice(&3u16.to_be_bytes());
    tiff_be.extend_from_slice(&3u32.to_be_bytes());
    tiff_be.extend_from_slice(&62u32.to_be_bytes());
    // SamplesPerPixel = 3 (SHORT[1] BE in first 2 bytes of value field)
    tiff_be.extend_from_slice(&277u16.to_be_bytes());
    tiff_be.extend_from_slice(&3u16.to_be_bytes());
    tiff_be.extend_from_slice(&1u32.to_be_bytes());
    tiff_be.extend_from_slice(&3u16.to_be_bytes());
    tiff_be.extend_from_slice(&0u16.to_be_bytes());
    tiff_be.extend_from_slice(&0u32.to_be_bytes()); // next IFD = 0
    assert_eq!(tiff_be.len(), 62);
    tiff_be.extend_from_slice(&16u16.to_be_bytes());
    tiff_be.extend_from_slice(&16u16.to_be_bytes());
    tiff_be.extend_from_slice(&16u16.to_be_bytes());
    let rep_be = check_container_preflight(&tiff_be, &ResourceBudget::default()).unwrap();
    assert_eq!(rep_be.estimated_live_bytes, 50 * 40 * 3 * 2);

    let mut tiff_xmp = Vec::new();
    tiff_xmp.extend_from_slice(&[b'I', b'I', 0x2A, 0x00]);
    tiff_xmp.extend_from_slice(&8u32.to_le_bytes());
    tiff_xmp.extend_from_slice(&3u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&256u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&4u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&1u32.to_le_bytes());
    tiff_xmp.extend_from_slice(&8u32.to_le_bytes());
    tiff_xmp.extend_from_slice(&257u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&4u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&1u32.to_le_bytes());
    tiff_xmp.extend_from_slice(&8u32.to_le_bytes());
    // Tag 700 BYTE[16] at offset 256 (0x0000_0100 — low byte is 0x00!)
    tiff_xmp.extend_from_slice(&700u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&1u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&16u32.to_le_bytes());
    tiff_xmp.extend_from_slice(&256u32.to_le_bytes());
    tiff_xmp.extend_from_slice(&0u32.to_le_bytes());
    tiff_xmp.resize(272, b'x');
    assert!(check_container_preflight(&tiff_xmp, &ResourceBudget::default()).is_ok());

    // 3. OpenEXR with DECREASING_Y (lineOrder=1) allows non-monotonic chunk offsets, and prefix succeeds.
    let mut exr = Vec::new();
    exr.extend_from_slice(&[0x76, 0x2F, 0x31, 0x01]);
    exr.extend_from_slice(&2u32.to_le_bytes());
    // dataWindow: 2x2
    exr.extend_from_slice(b"dataWindow\0box2i\0");
    exr.extend_from_slice(&16u32.to_le_bytes());
    exr.extend_from_slice(&0i32.to_le_bytes());
    exr.extend_from_slice(&0i32.to_le_bytes());
    exr.extend_from_slice(&1i32.to_le_bytes());
    exr.extend_from_slice(&1i32.to_le_bytes());
    // lineOrder = 1 (DECREASING_Y)
    exr.extend_from_slice(b"lineOrder\0lineOrder\0");
    exr.extend_from_slice(&1u32.to_le_bytes());
    exr.push(1);
    // compression = 0 (NO_COMPRESSION -> 1 line per chunk -> 2 chunks)
    exr.extend_from_slice(b"compression\0compression\0");
    exr.extend_from_slice(&1u32.to_le_bytes());
    exr.push(0);
    exr.push(0); // end of header
    let table_end = (exr.len() + 16) as u64;
    exr.extend_from_slice(&(table_end + 8).to_le_bytes()); // chunk 0 after chunk 1
    exr.extend_from_slice(&table_end.to_le_bytes());
    exr.extend_from_slice(&[0u8; 16]);
    assert!(check_container_preflight(&exr, &ResourceBudget::default()).is_ok());
    assert!(
        check_container_prefix_preflight(&exr[..exr.len() - 16], false, &ResourceBudget::default())
            .is_ok()
    );

    // 4. Big-Endian (MM) BigTIFF with LONG[1] (type=4, 4B inline) SubIFD pointing back to IFD0 (cycle).
    let mut btiff_be_subifd = Vec::new();
    btiff_be_subifd.extend_from_slice(&[b'M', b'M', 0x00, 0x2B]);
    btiff_be_subifd.extend_from_slice(&8u16.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&0u16.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&16u64.to_be_bytes()); // IFD0 at offset 16
    btiff_be_subifd.extend_from_slice(&3u64.to_be_bytes()); // 3 entries: 8 + 3*20 + 8 = 76
    // W=32 (LONG8)
    btiff_be_subifd.extend_from_slice(&256u16.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&16u16.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&1u64.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&32u64.to_be_bytes());
    // H=32 (LONG8)
    btiff_be_subifd.extend_from_slice(&257u16.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&16u16.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&1u64.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&32u64.to_be_bytes());
    // SubIFD (tag 330): LONG[1] (type=4) inline BE offset=16 in first 4 bytes, trailing 4 zero bytes
    btiff_be_subifd.extend_from_slice(&330u16.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&4u16.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&1u64.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&16u32.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&0u32.to_be_bytes());
    btiff_be_subifd.extend_from_slice(&0u64.to_be_bytes());
    assert!(matches!(
        check_container_preflight(&btiff_be_subifd, &ResourceBudget::default()),
        Err(ImgError::CycleDetected { .. })
    ));
}
