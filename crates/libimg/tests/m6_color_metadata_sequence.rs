//! Integration, oracle, and adversarial tests for M6 color management (`moxcms` ICC),
//! EXIF metadata & D4 `Orientation` (`auto_orient`), ISO 21496-1 / UltraHDR `GainMap`,
//! and the unified multi-frame / multi-page `ImageSequence` API.

use std::io::Cursor;
use std::sync::Arc;

use libimg::ir::from_rect;
use libimg::{
    AlphaMode, AlphaPrecision, AvifBitDepth, AvifEncodeOptions, BitDepth, BudgetKind, CfaPattern,
    ChannelLayout, CodecFormat, ColorInfo, ColorOp, ColorProfile, DecodeCapabilities, DecodedImage,
    FrameBlend, FrameDisposal, GainMap, GainMapImageFormat, GainMapKind, ImageFrame,
    ImagePipelineExt, ImageSequence, ImageSpec, ImgContext, ImgError, JPEG_ICC_MAX_CHUNK_BYTES,
    JpegMetadata, LoopCount, Mask, Orientation, PixelFormat, Primaries, RectU32, ResourceBudget,
    SampleType, SliceSource, SpatialOp, StreamSource, TransferFn, apply_color_op_rgba_f32,
    build_minimal_exif_orientation, decode_bytes, decode_dng, decode_frames, decode_frames_source,
    decode_jpeg, decode_source, develop_dng, embed_jpeg_icc, embed_jpeg_metadata,
    encode_avif_with_gain_map, encode_avif_with_options, encode_bytes, encode_dng, encode_frames,
    encode_frames_with_budget, encode_tiff_pages, estimate_color_transform_scratch_bytes,
    parse_exif_orientation, parse_iso_21496_1, probe, set_exif_orientation, unwrap_heif_exif,
};

fn encode_baseline_jpeg(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90);
    enc.encode(rgb, width, height, image::ExtendedColorType::Rgb8)
        .expect("encode baseline JPEG");
    out
}

fn make_solid_rgba8(w: u32, h: u32, rgba: [u8; 4]) -> DecodedImage {
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgba);
    }
    DecodedImage::new(
        ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap(),
        DecodeCapabilities::default(),
        data,
    )
    .unwrap()
}

fn make_rgba_f32(w: u32, h: u32, pixels: &[[f32; 4]]) -> DecodedImage {
    let fmt = PixelFormat::new(ChannelLayout::Rgba, SampleType::F32, BitDepth::B32, false).unwrap();
    let mut data = Vec::with_capacity(pixels.len() * 16);
    for px in pixels {
        for &c in px {
            data.extend_from_slice(&c.to_ne_bytes());
        }
    }
    DecodedImage::new(
        ImageSpec::new(w, h, fmt).unwrap(),
        DecodeCapabilities::default(),
        data,
    )
    .unwrap()
}

fn read_rgba_f32(img: &DecodedImage) -> Vec<[f32; 4]> {
    img.data
        .chunks_exact(16)
        .map(|b| {
            [
                f32::from_ne_bytes([b[0], b[1], b[2], b[3]]),
                f32::from_ne_bytes([b[4], b[5], b[6], b[7]]),
                f32::from_ne_bytes([b[8], b[9], b[10], b[11]]),
                f32::from_ne_bytes([b[12], b[13], b[14], b[15]]),
            ]
        })
        .collect()
}

fn build_exif_with_orientation(raw_tag: u16, big_endian: bool, with_prefix: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if with_prefix {
        out.extend_from_slice(b"Exif\0\0");
    }
    let push_u16 = |v: &mut Vec<u8>, x: u16| {
        if big_endian {
            v.extend_from_slice(&x.to_be_bytes());
        } else {
            v.extend_from_slice(&x.to_le_bytes());
        }
    };
    let push_u32 = |v: &mut Vec<u8>, x: u32| {
        if big_endian {
            v.extend_from_slice(&x.to_be_bytes());
        } else {
            v.extend_from_slice(&x.to_le_bytes());
        }
    };
    out.extend_from_slice(if big_endian { b"MM" } else { b"II" });
    push_u16(&mut out, 42);
    push_u32(&mut out, 8); // IFD0 offset
    push_u16(&mut out, 1); // 1 entry
    push_u16(&mut out, 0x0112); // Orientation
    push_u16(&mut out, 3); // SHORT
    push_u32(&mut out, 1); // count = 1
    push_u16(&mut out, raw_tag);
    out.extend_from_slice(&[0, 0]); // pad inline 4-byte value
    push_u32(&mut out, 0); // next IFD = 0
    out
}

/// Build a little-endian classic TIFF EXIF blob with IFD0 `Make` (`0x010F`), optional
/// `Orientation` (`0x0112`), and `ExifIFD` (`0x8769`) holding `DateTimeOriginal` (`0x9003`).
fn build_rich_exif(orientation: Option<u16>, make: &[u8]) -> Vec<u8> {
    assert!(make.len() > 4);
    let dt = b"2026:12:25 01:00:00\0"; // 20 bytes
    let ifd0_count: u16 = if orientation.is_some() { 3 } else { 2 };
    let ifd0_end = 8 + 2 + usize::from(ifd0_count) * 12 + 4;
    let make_off = ifd0_end;
    let make_pad = make.len() & 1;
    let exif_ifd_off = make_off + make.len() + make_pad;
    let dt_off = exif_ifd_off + 2 + 12 + 4;

    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    // IFD0 (sorted tags: 0x010F, [0x0112], 0x8769)
    out.extend_from_slice(&ifd0_count.to_le_bytes());
    // Make (ASCII = 2)
    out.extend_from_slice(&0x010Fu16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&(make.len() as u32).to_le_bytes());
    out.extend_from_slice(&(make_off as u32).to_le_bytes());
    if let Some(o) = orientation {
        out.extend_from_slice(&0x0112u16.to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&o.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
    }
    // ExifIFD pointer (LONG = 4)
    out.extend_from_slice(&0x8769u16.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(exif_ifd_off as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD

    assert_eq!(out.len(), make_off);
    out.extend_from_slice(make);
    if make_pad != 0 {
        out.push(0);
    }

    // ExifIFD: 1 entry (DateTimeOriginal 0x9003)
    assert_eq!(out.len(), exif_ifd_off);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x9003u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&(dt.len() as u32).to_le_bytes());
    out.extend_from_slice(&(dt_off as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    assert_eq!(out.len(), dt_off);
    out.extend_from_slice(dt);
    out
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn build_iso_21496_payload(multichannel: bool, use_base_cs: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0u16.to_be_bytes()); // minimum_version
    out.extend_from_slice(&0u16.to_be_bytes()); // writer_version
    let flags = (if multichannel { 0x80 } else { 0 }) | (if use_base_cs { 0x40 } else { 0 });
    out.push(flags);
    out.extend_from_slice(&0u32.to_be_bytes()); // base_hdr_headroom_n
    out.extend_from_slice(&1u32.to_be_bytes()); // base_hdr_headroom_d
    out.extend_from_slice(&2500u32.to_be_bytes()); // alternate_hdr_headroom_n
    out.extend_from_slice(&1000u32.to_be_bytes()); // alternate_hdr_headroom_d
    let n = if multichannel { 3i32 } else { 1i32 };
    for c in 0..n {
        out.extend_from_slice(&(-10 * c).to_be_bytes()); // gain_map_min_n
        out.extend_from_slice(&100u32.to_be_bytes()); // gain_map_min_d
        out.extend_from_slice(&(200 + 50 * c).to_be_bytes()); // gain_map_max_n
        out.extend_from_slice(&100u32.to_be_bytes()); // gain_map_max_d
        out.extend_from_slice(&100u32.to_be_bytes()); // gamma_n
        out.extend_from_slice(&100u32.to_be_bytes()); // gamma_d
        out.extend_from_slice(&1i32.to_be_bytes()); // base_offset_n
        out.extend_from_slice(&64u32.to_be_bytes()); // base_offset_d
        out.extend_from_slice(&1i32.to_be_bytes()); // alternate_offset_n
        out.extend_from_slice(&64u32.to_be_bytes()); // alternate_offset_d
    }
    out
}

fn png_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

// ============================================================================
// 1. ICC color management (moxcms oracle, alpha, codecs, budgets)
// ============================================================================

#[test]
fn icc_display_p3_and_adobe_rgb_to_srgb_matches_moxcms_oracle_and_preserves_alpha() {
    let samples: Vec<[f32; 4]> = vec![
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.85, 0.25, 0.15, 0.25],
        [0.20, 0.80, 0.30, 0.5],
        [0.15, 0.35, 0.90, 0.75],
        [0.50, 0.50, 0.50, 0.12345],
        [0.70, 0.60, 0.20, 0.0],
        [0.35, 0.75, 0.65, 0.99],
    ];
    let srgb_mox = moxcms::ColorProfile::new_srgb();
    let budget = ResourceBudget::default();

    for (label, prof) in [
        ("display-p3", moxcms::ColorProfile::new_display_p3()),
        ("adobe-rgb", moxcms::ColorProfile::new_adobe_rgb()),
    ] {
        let icc_bytes = prof.encode().expect("encode ICC");
        let parsed = moxcms::ColorProfile::new_from_slice(&icc_bytes).expect("parse ICC");
        let oracle_xform = parsed
            .create_transform_f32(
                moxcms::Layout::Rgb,
                &srgb_mox,
                moxcms::Layout::Rgb,
                moxcms::TransformOptions::default(),
            )
            .expect("oracle transform");

        let mut oracle_in = Vec::with_capacity(samples.len() * 3);
        for px in &samples {
            oracle_in.extend_from_slice(&px[..3]);
        }
        let mut oracle_out = vec![0.0f32; oracle_in.len()];
        oracle_xform
            .transform(&oracle_in, &mut oracle_out)
            .expect("oracle run");

        // f32 Pipeline::convert_to_srgb()
        let mut img = make_rgba_f32(4, 2, &samples);
        img.spec.color.alpha = AlphaMode::Straight;
        img.spec.color.icc_profile = Some(Arc::from(icc_bytes.as_slice()));
        let out = img.pipeline().convert_to_srgb().run().expect("pipeline");
        assert_eq!(out.spec.color.primaries, Primaries::Srgb, "{label}");
        assert_eq!(out.spec.color.transfer, TransferFn::Srgb, "{label}");
        assert_eq!(out.spec.color.alpha, AlphaMode::Straight, "{label}");
        assert!(out.spec.color.icc_profile.is_none(), "{label}");

        let got = read_rgba_f32(&out);
        let mut max_delta_vs_input = 0.0f32;
        for (i, (g, orig)) in got.iter().zip(&samples).enumerate() {
            assert_eq!(g[3].to_bits(), orig[3].to_bits(), "{label} alpha px {i}");
            for c in 0..3 {
                let expected = oracle_out[i * 3 + c];
                let err = (g[c] - expected).abs();
                assert!(
                    err <= 1e-4,
                    "{label} px {i} ch {c}: got {}, oracle {expected}, err {err}",
                    g[c]
                );
                max_delta_vs_input = max_delta_vs_input.max((g[c] - orig[c]).abs());
            }
        }
        assert!(
            max_delta_vs_input > 0.03,
            "{label} conversion should materially shift wide-gamut pixels"
        );

        // Direct apply_color_op_rgba_f32 matches Pipeline output identically.
        let mut direct = samples.clone();
        let direct_spec =
            apply_color_op_rgba_f32(&img.spec, &mut direct, &ColorOp::ConvertToSrgb, &budget)
                .expect("apply_color_op");
        assert_eq!(direct_spec.color, out.spec.color);
        assert_eq!(direct, got);

        // RGBA8 alpha preserved byte-exact and RGB within <= 1 LSB of oracle.
        let mut u8_data = Vec::with_capacity(samples.len() * 4);
        let mut u8_in_f32 = Vec::with_capacity(samples.len() * 3);
        for px in &samples {
            let r = (px[0] * 255.0).round() as u8;
            let g = (px[1] * 255.0).round() as u8;
            let b = (px[2] * 255.0).round() as u8;
            let a = (px[3] * 255.0).round() as u8;
            u8_data.extend_from_slice(&[r, g, b, a]);
            u8_in_f32.extend_from_slice(&[
                f32::from(r) / 255.0,
                f32::from(g) / 255.0,
                f32::from(b) / 255.0,
            ]);
        }
        let mut u8_oracle = vec![0.0f32; u8_in_f32.len()];
        oracle_xform.transform(&u8_in_f32, &mut u8_oracle).unwrap();
        let mut spec8 = ImageSpec::new(4, 2, PixelFormat::RGBA8).unwrap();
        spec8.color.alpha = AlphaMode::Straight;
        spec8.color.icc_profile = Some(Arc::from(icc_bytes.as_slice()));
        let img8 =
            DecodedImage::new(spec8, DecodeCapabilities::default(), u8_data.clone()).unwrap();
        let out8 = img8.pipeline().convert_to_srgb().run().unwrap();
        for i in 0..samples.len() {
            assert_eq!(out8.data[i * 4 + 3], u8_data[i * 4 + 3], "{label} u8 alpha");
            for c in 0..3 {
                let exp = (u8_oracle[i * 3 + c].clamp(0.0, 1.0) * 255.0).round() as i32;
                let actual = i32::from(out8.data[i * 4 + c]);
                assert!(
                    (actual - exp).abs() <= 1,
                    "{label} u8 px {i} ch {c}: actual {actual} vs oracle {exp}"
                );
            }
        }
    }
}

#[test]
fn icc_convert_icc_roundtrip_srgb_to_p3_and_adobe_rgb_and_back() {
    let samples = vec![
        [0.1, 0.2, 0.3, 0.0],
        [0.9, 0.1, 0.2, 0.4],
        [0.2, 0.85, 0.25, 0.8],
        [0.6, 0.5, 0.7, 1.0],
    ];
    let mut src = make_rgba_f32(2, 2, &samples);
    src.spec.color = ColorInfo::srgb();
    src.spec.color.alpha = AlphaMode::Straight;

    for (label, icc_bytes, builtin) in [
        (
            "display-p3",
            moxcms::ColorProfile::new_display_p3().encode().unwrap(),
            ColorProfile::display_p3(),
        ),
        (
            "adobe-rgb",
            moxcms::ColorProfile::new_adobe_rgb().encode().unwrap(),
            ColorProfile::adobe_rgb(),
        ),
    ] {
        let wide = src.pipeline().convert_icc(&icc_bytes).run().unwrap();
        assert_eq!(
            wide.spec.color.icc_profile.as_deref(),
            Some(icc_bytes.as_slice()),
            "{label}"
        );
        let back = wide.pipeline().convert_to_srgb().run().unwrap();
        let got = read_rgba_f32(&back);
        for (i, (g, o)) in got.iter().zip(&samples).enumerate() {
            assert_eq!(g[3].to_bits(), o[3].to_bits());
            for c in 0..3 {
                assert!(
                    (g[c] - o[c]).abs() <= 2e-3,
                    "{label} round-trip px {i} ch {c}: got {}, orig {}",
                    g[c],
                    o[c]
                );
            }
        }

        // ConvertProfile variant also round-trips cleanly.
        let wide_builtin = src
            .pipeline()
            .color_op(ColorOp::ConvertProfile(builtin))
            .convert_to_srgb()
            .run()
            .unwrap();
        let got_b = read_rgba_f32(&wide_builtin);
        for (g, o) in got_b.iter().zip(&samples) {
            for c in 0..3 {
                assert!((g[c] - o[c]).abs() <= 2e-3, "{label} builtin round-trip");
            }
        }
    }
}

#[test]
fn icc_premultiplied_alpha_identity_and_masked_pipeline() {
    let p3_bytes = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let straight_rgb = [0.8f32, 0.2, 0.4];
    let alpha = 0.5f32;
    let premul_px = vec![
        [0.0, 0.0, 0.0, 0.0],
        [
            straight_rgb[0] * alpha,
            straight_rgb[1] * alpha,
            straight_rgb[2] * alpha,
            alpha,
        ],
    ];
    let mut premul_img = make_rgba_f32(2, 1, &premul_px);
    premul_img.spec.color.alpha = AlphaMode::Premultiplied;
    premul_img.spec.color.icc_profile = Some(Arc::from(p3_bytes.as_slice()));
    let premul_out = read_rgba_f32(&premul_img.pipeline().convert_to_srgb().run().unwrap());

    let mut straight_img = make_rgba_f32(
        1,
        1,
        &[[straight_rgb[0], straight_rgb[1], straight_rgb[2], 1.0]],
    );
    straight_img.spec.color.alpha = AlphaMode::Straight;
    straight_img.spec.color.icc_profile = Some(Arc::from(p3_bytes.as_slice()));
    let straight_out = read_rgba_f32(&straight_img.pipeline().convert_to_srgb().run().unwrap());

    assert_eq!(premul_out[0], [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(premul_out[1][3].to_bits(), alpha.to_bits());
    for c in 0..3 {
        assert!((premul_out[1][c] - straight_out[0][c] * alpha).abs() <= 1e-4);
    }

    // Identity sRGB -> sRGB requires 0 transform scratch and runs in a tiny budget.
    let srgb = ColorProfile::srgb();
    assert_eq!(
        estimate_color_transform_scratch_bytes(&srgb, &srgb).unwrap(),
        0
    );
    let tiny_ctx = ImgContext::new(ResourceBudget {
        max_live_bytes: 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let small = make_solid_rgba8(4, 4, [120, 80, 200, 177]);
    let id_out = tiny_ctx.pipeline(&small).convert_to_srgb().run().unwrap();
    assert_eq!(id_out.data, small.data);

    // Partial mask blends only the masked tile; empty mask returns original unchanged.
    let mut masked_src = make_solid_rgba8(128, 64, [200, 50, 40, 255]);
    masked_src.spec.color.icc_profile = Some(Arc::from(p3_bytes.as_slice()));
    let budget = ResourceBudget::default();
    let half = from_rect(
        (128, 64),
        RectU32::new(0, 0, 64, 64).unwrap(),
        AlphaPrecision::U8,
        &budget,
    )
    .unwrap();
    let masked_out = masked_src
        .pipeline()
        .convert_to_srgb()
        .mask(&half)
        .run()
        .unwrap();
    assert_ne!(&masked_out.data[0..3], &[200, 50, 40]);
    assert_eq!(&masked_out.data[64 * 4..64 * 4 + 4], &[200, 50, 40, 255]);

    let empty = Mask::new_empty((128, 64), AlphaPrecision::U8, &budget).unwrap();
    let empty_out = masked_src
        .pipeline()
        .convert_to_srgb()
        .mask(&empty)
        .run()
        .unwrap();
    assert_eq!(empty_out, masked_src);
}

#[test]
fn icc_budget_and_malformed_rejection() {
    let p3_bytes = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 64,
        ..ResourceBudget::default()
    };
    let ctx = ImgContext::new(tight_meta.clone()).unwrap();
    let img = make_solid_rgba8(4, 4, [100, 150, 200, 255]);

    assert!(matches!(
        ctx.pipeline(&img).convert_icc(&p3_bytes).run(),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    assert!(matches!(
        ColorProfile::from_icc(&p3_bytes, &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    let mut px = vec![[0.5; 4]; 16];
    assert!(matches!(
        apply_color_op_rgba_f32(
            &img.spec,
            &mut px,
            &ColorOp::ConvertIcc(Arc::from(p3_bytes.as_slice())),
            &tight_meta,
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // Tight max_live_bytes fits 4x4 f32 (256 B) + output (64 B), not moxcms LUT scratch.
    let tight_live = ImgContext::new(ResourceBudget {
        max_live_bytes: 8 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    assert!(matches!(
        tight_live.pipeline(&img).convert_icc(&p3_bytes).run(),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    // Empty / truncated / garbage ICC fails cleanly.
    let budget = ResourceBudget::default();
    for bad in [&[][..], &p3_bytes[..16], &[0xABu8; 256][..]] {
        assert!(ColorProfile::from_icc(bad, &budget).is_err());
        assert!(img.pipeline().convert_icc(bad).run().is_err());
    }
}

#[test]
fn icc_codec_roundtrip_png_webp_tiff_avif_and_jpeg_app2_multichunk() {
    let p3_bytes = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let adobe_bytes = moxcms::ColorProfile::new_adobe_rgb().encode().unwrap();
    let mut img = make_solid_rgba8(8, 8, [180, 90, 60, 200]);
    img.spec.color.icc_profile = Some(Arc::from(p3_bytes.as_slice()));

    for fmt in [
        CodecFormat::Png,
        CodecFormat::Webp,
        CodecFormat::Tiff,
        CodecFormat::Avif,
    ] {
        let encoded = encode_bytes(&img, fmt).unwrap_or_else(|e| panic!("encode {fmt:?}: {e}"));
        let decoded = decode_bytes(&encoded).unwrap_or_else(|e| panic!("decode {fmt:?}: {e}"));
        assert_eq!(
            decoded.spec.color.icc_profile.as_deref(),
            Some(p3_bytes.as_slice()),
            "ICC round-trip failed for {fmt:?}"
        );
    }

    // AVIF U16 -> 8-bit and 10-bit paths also preserve ICC + orientation.
    let mut spec16 = ImageSpec::new(8, 8, PixelFormat::RGBA16).unwrap();
    spec16.color.icc_profile = Some(Arc::from(p3_bytes.as_slice()));
    spec16.orientation = Some(Orientation::Rotate90);
    let data16 = vec![0x80u8; 8 * 8 * 8];
    for bd in [AvifBitDepth::Eight, AvifBitDepth::Ten] {
        let opts = AvifEncodeOptions {
            bit_depth: bd,
            speed: 10,
            ..AvifEncodeOptions::default()
        };
        let avif = encode_avif_with_options(&spec16, &data16, opts).unwrap();
        let dec = decode_bytes(&avif).unwrap();
        assert_eq!(
            dec.spec.color.icc_profile.as_deref(),
            Some(p3_bytes.as_slice())
        );
        assert_eq!(dec.orientation(), Some(Orientation::Rotate90));
    }

    // JPEG encode_format stays decode-only; embed_jpeg_icc supports single & multi-chunk APP2.
    assert!(matches!(
        encode_bytes(&img, CodecFormat::Jpeg),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let budget = ResourceBudget::default();
    let base_jpg = encode_baseline_jpeg(8, 8, &[140u8; 8 * 8 * 3]);

    let with_p3 = embed_jpeg_icc(&base_jpg, &p3_bytes, &budget).unwrap();
    let dec_p3 = decode_jpeg(&with_p3, &budget).unwrap();
    assert_eq!(
        dec_p3.spec.color.icc_profile.as_deref(),
        Some(p3_bytes.as_slice())
    );

    // Replacing an existing ICC overwrites rather than duplicating.
    let with_adobe = embed_jpeg_icc(&with_p3, &adobe_bytes, &budget).unwrap();
    let dec_adobe = decode_jpeg(&with_adobe, &budget).unwrap();
    assert_eq!(
        dec_adobe.spec.color.icc_profile.as_deref(),
        Some(adobe_bytes.as_slice())
    );

    // Multi-chunk APP2 ICC (> 2 * JPEG_ICC_MAX_CHUNK_BYTES -> 3 chunks).
    let multi_len = JPEG_ICC_MAX_CHUNK_BYTES * 2 + 1234;
    let multi_icc: Vec<u8> = (0..multi_len)
        .map(|i| ((i * 31 + 7) & 0xFF) as u8)
        .collect();
    let with_multi = embed_jpeg_icc(&base_jpg, &multi_icc, &budget).unwrap();
    let dec_multi = decode_jpeg(&with_multi, &budget).unwrap();
    assert_eq!(
        dec_multi.spec.color.icc_profile.as_deref(),
        Some(multi_icc.as_slice())
    );

    // Empty ICC & tight metadata budget rejected.
    assert!(embed_jpeg_icc(&base_jpg, &[], &budget).is_err());
    let tight = ResourceBudget {
        max_metadata_bytes: 128,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        embed_jpeg_icc(&base_jpg, &p3_bytes, &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
}

// ============================================================================
// 2. EXIF metadata, D4 Orientation (1..=8), auto_orient(), adversarial bounds
// ============================================================================

/// Given an upright pixel buffer `(uw, uh)`, build the stored raster whose EXIF orientation tag
/// `orient` describes where stored row 0 / col 0 belong when displayed upright (TIFF 6.0 / EXIF).
fn store_with_exif_orientation(upright: &DecodedImage, orient: Orientation) -> DecodedImage {
    let uw = upright.width() as usize;
    let uh = upright.height() as usize;
    let (sw, sh) = if orient.swaps_dimensions() {
        (uh, uw)
    } else {
        (uw, uh)
    };
    let mut data = vec![0u8; sw * sh * 4];
    for sy in 0..sh {
        for sx in 0..sw {
            // Map stored (sx, sy) -> upright (ux, uy) directly from the EXIF row-0/col-0 spec.
            let (ux, uy) = match orient {
                Orientation::Normal => (sx, sy),                       // 1: top-left
                Orientation::FlipHorizontal => (uw - 1 - sx, sy),      // 2: top-right
                Orientation::Rotate180 => (uw - 1 - sx, uh - 1 - sy),  // 3: bottom-right
                Orientation::FlipVertical => (sx, uh - 1 - sy),        // 4: bottom-left
                Orientation::Transpose => (sy, sx),                    // 5: left-top
                Orientation::Rotate90 => (uw - 1 - sy, sx),            // 6: right-top
                Orientation::Transverse => (uw - 1 - sy, uh - 1 - sx), // 7: right-bottom
                Orientation::Rotate270 => (sy, uh - 1 - sx),           // 8: left-bottom
            };
            let s_off = (sy * sw + sx) * 4;
            let u_off = (uy * uw + ux) * 4;
            data[s_off..s_off + 4].copy_from_slice(&upright.data[u_off..u_off + 4]);
        }
    }
    DecodedImage::new(
        ImageSpec::new(sw as u32, sh as u32, PixelFormat::RGBA8).unwrap(),
        DecodeCapabilities::default(),
        data,
    )
    .unwrap()
}

#[test]
fn exif_orientation_all_8_d4_geometry_inverse_and_auto_orient() {
    let (uw, uh) = (3u32, 5u32);
    let mut data = Vec::with_capacity((uw * uh * 4) as usize);
    for y in 0..uh {
        for x in 0..uw {
            data.extend_from_slice(&[
                (x * 50 + 10) as u8,
                (y * 40 + 20) as u8,
                ((x + y * 3) * 15) as u8,
                (200 + x + y) as u8,
            ]);
        }
    }
    let upright = DecodedImage::new(
        ImageSpec::new(uw, uh, PixelFormat::RGBA8).unwrap(),
        DecodeCapabilities::default(),
        data,
    )
    .unwrap();

    for tag in 1u16..=8 {
        let orient = Orientation::from_exif(tag).unwrap();
        assert_eq!(orient.to_exif(), tag);
        for big_endian in [false, true] {
            for with_prefix in [false, true] {
                let exif = build_exif_with_orientation(tag, big_endian, with_prefix);
                assert_eq!(parse_exif_orientation(&exif, 64), Some(orient));

                let mut stored = store_with_exif_orientation(&upright, orient);
                assert_eq!(
                    orient.oriented_dims(stored.width(), stored.height()),
                    (uw, uh)
                );
                stored.spec.orientation = Some(orient);
                stored.spec.exif = Some(Arc::from(exif.as_slice()));

                let oriented = stored.pipeline().auto_orient().run().unwrap();
                assert_eq!(oriented.dimensions(), (uw, uh), "tag {tag}");
                assert_eq!(oriented.data, upright.data, "tag {tag} be={big_endian}");
                assert_eq!(oriented.orientation(), Some(Orientation::Normal));
                assert_eq!(
                    parse_exif_orientation(oriented.exif().unwrap(), 64),
                    Some(Orientation::Normal),
                    "tag {tag} be={big_endian}"
                );

                // Idempotent when chained twice.
                let twice = stored.pipeline().auto_orient().auto_orient().run().unwrap();
                assert_eq!(twice.data, upright.data);
                assert_eq!(twice.orientation(), Some(Orientation::Normal));
            }
        }

        // Inverse maps upright back to stored.
        let stored = store_with_exif_orientation(&upright, orient);
        let mut inv_in = upright.clone();
        inv_in.spec.orientation = Some(orient.inverse());
        let inv_out = inv_in.pipeline().auto_orient().run().unwrap();
        assert_eq!(inv_out.dimensions(), stored.dimensions(), "inv tag {tag}");
        assert_eq!(inv_out.data, stored.data, "inv tag {tag}");
    }

    // Invalid orientation tags -> None, never panic.
    for bad in [0u16, 9, 42, u16::MAX] {
        assert_eq!(Orientation::from_exif(bad), None);
        let exif_le = build_exif_with_orientation(bad, false, false);
        let exif_be = build_exif_with_orientation(bad, true, true);
        assert_eq!(parse_exif_orientation(&exif_le, 64), None);
        assert_eq!(parse_exif_orientation(&exif_be, 64), None);
    }

    // auto_orient() on None normalizes to Normal without altering pixels.
    let none_out = upright.pipeline().auto_orient().run().unwrap();
    assert_eq!(none_out.orientation(), Some(Orientation::Normal));
    assert_eq!(none_out.data, upright.data);

    // Dimension-changing auto_orient() + mask is rejected.
    let mut rot = upright.clone();
    rot.spec.orientation = Some(Orientation::Rotate90);
    let mask = Mask::new_full((uw, uh), AlphaPrecision::U8, &ResourceBudget::default()).unwrap();
    assert!(rot.pipeline().auto_orient().mask(&mask).run().is_err());
}

#[test]
fn exif_roundtrip_across_jpeg_png_webp_tiff_dng_avif() {
    let make = b"LibimgCam\0";
    let dt = b"2026:12:25 01:00:00\0";
    let rich_exif = build_rich_exif(Some(6), make);
    let budget = ResourceBudget::default();

    // PNG, WebP, TIFF, AVIF
    let mut img = make_solid_rgba8(8, 8, [40, 120, 200, 255]);
    img.spec.orientation = Some(Orientation::Rotate90);
    img.spec.exif = Some(Arc::from(rich_exif.as_slice()));
    for fmt in [
        CodecFormat::Png,
        CodecFormat::Webp,
        CodecFormat::Tiff,
        CodecFormat::Avif,
    ] {
        let encoded = encode_bytes(&img, fmt).unwrap_or_else(|e| panic!("encode {fmt:?}: {e}"));
        let rep = probe(&encoded).unwrap();
        assert_eq!(
            rep.orientation,
            Some(Orientation::Rotate90),
            "probe {fmt:?}"
        );
        let dec = decode_bytes(&encoded).unwrap();
        assert_eq!(
            dec.orientation(),
            Some(Orientation::Rotate90),
            "dec {fmt:?}"
        );
        let exif = dec.exif().unwrap_or_else(|| panic!("missing exif {fmt:?}"));
        assert!(contains_subslice(exif, make), "missing Make in {fmt:?}");
        assert!(
            contains_subslice(exif, dt),
            "missing DateTimeOriginal in {fmt:?}"
        );
    }

    // PNG streaming decode_source parity + eXIf placed after IDAT.
    let png_bytes = encode_bytes(&img, CodecFormat::Png).unwrap();
    let (stream_dec, _) =
        decode_source(&StreamSource::new(Cursor::new(png_bytes.clone()))).unwrap();
    assert_eq!(stream_dec.orientation(), Some(Orientation::Rotate90));
    assert!(stream_dec.exif().is_some());

    let plain_png =
        encode_bytes(&make_solid_rgba8(4, 4, [1, 2, 3, 255]), CodecFormat::Png).unwrap();
    let iend_pos = plain_png.len() - 12;
    let mut post_idat_png = plain_png[..iend_pos].to_vec();
    post_idat_png.extend_from_slice(&(rich_exif.len() as u32).to_be_bytes());
    let crc_start = post_idat_png.len();
    post_idat_png.extend_from_slice(b"eXIf");
    post_idat_png.extend_from_slice(&rich_exif);
    let crc = png_crc32(&post_idat_png[crc_start..]);
    post_idat_png.extend_from_slice(&crc.to_be_bytes());
    post_idat_png.extend_from_slice(&plain_png[iend_pos..]);
    assert_eq!(
        probe(&post_idat_png).unwrap().orientation,
        Some(Orientation::Rotate90)
    );
    let post_dec = decode_bytes(&post_idat_png).unwrap();
    assert_eq!(post_dec.orientation(), Some(Orientation::Rotate90));
    assert_eq!(post_dec.exif(), Some(rich_exif.as_slice()));

    // JPEG APP1 EXIF embed + probe + decode + orientation override.
    let base_jpg = encode_baseline_jpeg(8, 6, &[90u8; 8 * 6 * 3]);
    let jpg_exif = embed_jpeg_metadata(
        &base_jpg,
        &JpegMetadata {
            exif: Some(&rich_exif),
            ..JpegMetadata::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(
        probe(&jpg_exif).unwrap().orientation,
        Some(Orientation::Rotate90)
    );
    let dec_jpg = decode_bytes(&jpg_exif).unwrap();
    assert_eq!(dec_jpg.orientation(), Some(Orientation::Rotate90));
    assert_eq!(dec_jpg.exif(), Some(rich_exif.as_slice()));
    let oriented_jpg = dec_jpg.pipeline().auto_orient().run().unwrap();
    assert_eq!(oriented_jpg.dimensions(), (6, 8));
    assert_eq!(oriented_jpg.orientation(), Some(Orientation::Normal));
    let jpg_norm = embed_jpeg_metadata(
        &jpg_exif,
        &JpegMetadata {
            orientation: Some(Orientation::Normal),
            ..JpegMetadata::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(
        decode_bytes(&jpg_norm).unwrap().orientation(),
        Some(Orientation::Normal)
    );

    // DNG: encode CFA U16, inject Orientation=6 into IFD0, verify probe/decode_dng/develop_dng.
    let cfa_fmt = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: CfaPattern::Rggb,
        },
        SampleType::U16,
        BitDepth::B16,
        false,
    )
    .unwrap();
    let cfa_spec = ImageSpec::new(8, 8, cfa_fmt).unwrap();
    let cfa_data = vec![0x20u8; 8 * 8 * 2];
    let raw_dng = encode_dng(&cfa_spec, &cfa_data).unwrap();
    let dng_with_orient = set_exif_orientation(&raw_dng, Orientation::Rotate90, &budget).unwrap();
    assert_eq!(
        probe(&dng_with_orient).unwrap().orientation,
        Some(Orientation::Rotate90)
    );
    let dec_dng = decode_dng(&dng_with_orient, &budget).unwrap();
    assert_eq!(dec_dng.orientation(), Some(Orientation::Rotate90));
    assert!(dec_dng.exif().is_some());
    let raw_parsed = libimg::raw::decode_dng(&dng_with_orient, &budget).unwrap();
    let dev_params =
        libimg::raw::DevelopParams::from_dng_metadata(&raw_parsed.metadata, None).unwrap();
    let dev_dng = develop_dng(&dng_with_orient, &dev_params, &budget).unwrap();
    assert_eq!(dev_dng.orientation(), Some(Orientation::Rotate90));
}

#[test]
fn exif_adversarial_bounds_cycles_oob_and_budget() {
    let budget = ResourceBudget::default();

    // Truncated, OOB IFD0 offset, huge entry count, cyclic next_ifd.
    assert_eq!(parse_exif_orientation(b"II*", 64), None);
    let mut oob = b"II\x2a\x00".to_vec();
    oob.extend_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(parse_exif_orientation(&oob, 64), None);

    let mut huge_count = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
    huge_count.extend_from_slice(&u16::MAX.to_le_bytes());
    assert_eq!(parse_exif_orientation(&huge_count, 64), None);

    let mut cyclic = build_minimal_exif_orientation(Orientation::Rotate180);
    let n = cyclic.len();
    cyclic[n - 4..n].copy_from_slice(&8u32.to_le_bytes()); // next_ifd -> IFD0
    assert_eq!(
        parse_exif_orientation(&cyclic, 64),
        Some(Orientation::Rotate180)
    );

    // HEIF Exif offset overflow.
    let mut bad_heif = u32::MAX.to_be_bytes().to_vec();
    bad_heif.extend_from_slice(b"II*\0\x08\0\0\0");
    assert!(unwrap_heif_exif(&bad_heif).is_err());
    assert!(unwrap_heif_exif(&[0, 0]).is_err());

    // Inserting 0x0112 into an EXIF blob that lacked it preserves Make and ExifIFD.
    let no_orient = build_rich_exif(None, b"LibimgNoOrient\0");
    assert_eq!(parse_exif_orientation(&no_orient, 64), None);
    let patched = set_exif_orientation(&no_orient, Orientation::Transverse, &budget).unwrap();
    assert_eq!(
        parse_exif_orientation(&patched, 64),
        Some(Orientation::Transverse)
    );
    let mut tiff_img = make_solid_rgba8(4, 4, [10, 20, 30, 255]);
    tiff_img.spec.exif = Some(patched);
    let tiff_bytes = encode_bytes(&tiff_img, CodecFormat::Tiff).unwrap();
    let tiff_dec = decode_bytes(&tiff_bytes).unwrap();
    assert_eq!(tiff_dec.orientation(), Some(Orientation::Transverse));
    assert!(contains_subslice(
        tiff_dec.exif().unwrap(),
        b"LibimgNoOrient\0"
    ));
    assert!(contains_subslice(
        tiff_dec.exif().unwrap(),
        b"2026:12:25 01:00:00\0"
    ));

    // Oversized EXIF rejected by tight max_metadata_bytes across codecs.
    let mut big_make = vec![b'A'; 512];
    big_make.push(0);
    let big_exif = build_rich_exif(Some(6), &big_make);
    let tight = ResourceBudget {
        max_metadata_bytes: 128,
        ..ResourceBudget::default()
    };
    let tight_ctx = ImgContext::new(tight.clone()).unwrap();
    assert!(matches!(
        set_exif_orientation(&big_exif, Orientation::Normal, &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    let mut img = make_solid_rgba8(8, 8, [50, 60, 70, 255]);
    img.spec.exif = Some(Arc::from(big_exif.as_slice()));
    for fmt in [
        CodecFormat::Png,
        CodecFormat::Webp,
        CodecFormat::Tiff,
        CodecFormat::Avif,
    ] {
        let encoded = encode_bytes(&img, fmt).unwrap();
        assert!(
            matches!(
                tight_ctx.decode_bytes(&encoded),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::MetadataBytes,
                    ..
                })
            ),
            "expected MetadataBytes rejection for {fmt:?}"
        );
    }
    let base_jpg = encode_baseline_jpeg(8, 8, &[50u8; 8 * 8 * 3]);
    let big_jpg = embed_jpeg_metadata(
        &base_jpg,
        &JpegMetadata {
            exif: Some(&big_exif),
            ..JpegMetadata::default()
        },
        &budget,
    )
    .unwrap();
    assert!(matches!(
        tight_ctx.decode_bytes(&big_jpg),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
}

// ============================================================================
// 3. ISO 21496-1 / UltraHDR GainMap (JPEG + AVIF + spatial drop + budgets)
// ============================================================================

#[test]
fn iso_21496_1_parser_single_multi_and_adversarial() {
    let single = build_iso_21496_payload(false, true);
    assert_eq!(single.len(), 61);
    let parsed = parse_iso_21496_1(&single).unwrap();
    assert!(!parsed.is_multichannel);
    assert!(parsed.use_base_color_space);
    assert_eq!(parsed.alternate_hdr_headroom_n, 2500);
    assert_eq!(parsed.channels.len(), 1);
    assert_eq!(parsed.channels[0].gain_map_max_n, 200);

    let multi = build_iso_21496_payload(true, false);
    assert_eq!(multi.len(), 141);
    let pm = parse_iso_21496_1(&multi).unwrap();
    assert!(pm.is_multichannel);
    assert!(!pm.use_base_color_space);
    assert_eq!(pm.channels.len(), 3);
    assert_eq!(pm.channels[2].gain_map_min_n, -20);
    assert_eq!(pm.channels[2].gain_map_max_n, 300);

    // Unsupported minimum_version.
    let mut bad_ver = single.clone();
    bad_ver[0..2].copy_from_slice(&1u16.to_be_bytes());
    assert!(matches!(
        parse_iso_21496_1(&bad_ver),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Truncated header & truncated multichannel.
    assert!(parse_iso_21496_1(&single[..10]).is_err());
    assert!(parse_iso_21496_1(&multi[..100]).is_err());

    // Zero headroom denominator.
    let mut zero_hd = single.clone();
    zero_hd[9..13].copy_from_slice(&0u32.to_be_bytes());
    assert!(parse_iso_21496_1(&zero_hd).is_err());

    // Zero gamma_n (offset 21 + 16 = 37).
    let mut zero_gamma = single.clone();
    zero_gamma[37..41].copy_from_slice(&0u32.to_be_bytes());
    assert!(parse_iso_21496_1(&zero_gamma).is_err());
}

#[test]
fn jpeg_gainmap_iso21496_and_xmp_hdrgm_roundtrip_and_budgets() {
    let budget = ResourceBudget::default();
    let primary = encode_baseline_jpeg(16, 12, &vec![120u8; 16 * 12 * 3]);
    let secondary = encode_baseline_jpeg(8, 6, &[200u8; 8 * 6 * 3]);
    let iso = build_iso_21496_payload(true, true);
    let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" hdrgm:GainMapMax="2.5"/></rdf:RDF></x:xmpmeta>"#;

    // (a) ISO 21496-1 + MPF
    let gm_iso = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Jpeg,
        image_data: Arc::from(secondary.as_slice()),
        width: Some(8),
        height: Some(6),
        iso_21496: Some(Arc::from(iso.as_slice())),
        xmp: None,
        primary_xmp: None,
        av1c: None,
    };
    let jpg_iso = embed_jpeg_metadata(
        &primary,
        &JpegMetadata {
            gain_map: Some(&gm_iso),
            ..JpegMetadata::default()
        },
        &budget,
    )
    .unwrap();
    assert!(probe(&jpg_iso).unwrap().has_gain_map);
    let dec = decode_jpeg(&jpg_iso, &budget).unwrap();
    assert!(dec.spec.has_gain_map);
    let got_gm = dec.gain_map().expect("jpeg iso gain map");
    assert_eq!(got_gm.kind, GainMapKind::Iso21496);
    assert_eq!(got_gm.width, Some(8));
    assert_eq!(got_gm.height, Some(6));
    assert_eq!(
        got_gm.parse_iso_21496().unwrap().unwrap(),
        parse_iso_21496_1(&iso).unwrap()
    );

    // Re-embed preserves it.
    let re_jpg = embed_jpeg_metadata(
        &primary,
        &JpegMetadata {
            gain_map: dec.gain_map(),
            ..JpegMetadata::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(
        decode_jpeg(&re_jpg, &budget).unwrap().gain_map(),
        dec.gain_map()
    );

    // (b) UltraHDR XMP hdrgm + MPF (no ISO 21496-1)
    let gm_xmp = GainMap {
        kind: GainMapKind::UltraHdrXmp,
        image_format: GainMapImageFormat::Jpeg,
        image_data: Arc::from(secondary.as_slice()),
        width: Some(8),
        height: Some(6),
        iso_21496: None,
        xmp: Some(Arc::from(&xmp[..])),
        primary_xmp: Some(Arc::from(&xmp[..])),
        av1c: None,
    };
    let jpg_xmp = embed_jpeg_metadata(
        &primary,
        &JpegMetadata {
            gain_map: Some(&gm_xmp),
            ..JpegMetadata::default()
        },
        &budget,
    )
    .unwrap();
    assert!(probe(&jpg_xmp).unwrap().has_gain_map);
    let dec_xmp = decode_jpeg(&jpg_xmp, &budget).unwrap();
    let got_xmp = dec_xmp.gain_map().expect("jpeg xmp gain map");
    assert_eq!(got_xmp.kind, GainMapKind::UltraHdrXmp);
    assert_eq!(got_xmp.xmp.as_deref(), Some(&xmp[..]));

    // (c) Budget bounds: secondary wider than max_width, tight max_metadata_bytes, tight max_live_bytes.
    let big_sec = encode_baseline_jpeg(32, 12, &vec![180u8; 32 * 12 * 3]);
    let gm_big = GainMap {
        image_data: Arc::from(big_sec.as_slice()),
        width: Some(32),
        height: Some(12),
        ..gm_iso.clone()
    };
    let jpg_big = embed_jpeg_metadata(
        &primary,
        &JpegMetadata {
            gain_map: Some(&gm_big),
            ..JpegMetadata::default()
        },
        &budget,
    )
    .unwrap();
    assert!(
        decode_jpeg(
            &jpg_big,
            &ResourceBudget {
                max_width: 16,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
    assert!(
        decode_jpeg(
            &jpg_iso,
            &ResourceBudget {
                max_metadata_bytes: 64,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
    assert!(
        decode_jpeg(
            &jpg_iso,
            &ResourceBudget {
                max_live_bytes: 16 * 12 * 3,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );

    // (d) Wrong format / invalid secondary JPEG rejected.
    let gm_av1 = GainMap {
        image_format: GainMapImageFormat::Av1,
        ..gm_iso.clone()
    };
    assert!(matches!(
        embed_jpeg_metadata(
            &primary,
            &JpegMetadata {
                gain_map: Some(&gm_av1),
                ..JpegMetadata::default()
            },
            &budget,
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let gm_bad = GainMap {
        image_data: Arc::from(&b"not-a-jpeg"[..]),
        ..gm_iso
    };
    assert!(
        embed_jpeg_metadata(
            &primary,
            &JpegMetadata {
                gain_map: Some(&gm_bad),
                ..JpegMetadata::default()
            },
            &budget,
        )
        .is_err()
    );
}

#[test]
fn avif_gainmap_tmap_and_auxl_roundtrip_and_spatial_drop() {
    let p3_bytes = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let exif = build_rich_exif(Some(6), b"LibimgAvif\0");
    let iso = build_iso_21496_payload(false, true);
    let xmp = br#"<rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0"/>"#;
    let fake_av1: Vec<u8> = (0..128u8)
        .map(|i| i.wrapping_mul(17).wrapping_add(3))
        .collect();
    let fake_av1c = [0x81u8, 0x00, 0x0C, 0x00];

    let mut img = make_solid_rgba8(16, 12, [100, 140, 180, 220]);
    img.spec.color.icc_profile = Some(Arc::from(p3_bytes.as_slice()));
    img.spec.orientation = Some(Orientation::Rotate90);
    img.spec.exif = Some(Arc::from(exif.as_slice()));

    let gm_tmap = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from(fake_av1.as_slice()),
        width: Some(8),
        height: Some(6),
        iso_21496: Some(Arc::from(iso.as_slice())),
        xmp: Some(Arc::from(&xmp[..])),
        primary_xmp: None,
        av1c: Some(Arc::from(&fake_av1c[..])),
    };
    let opts = AvifEncodeOptions {
        speed: 10,
        ..AvifEncodeOptions::default()
    };

    // (a) Full tmap + auxl + XMP + av1C + ICC + EXIF + alpha
    let avif = encode_avif_with_gain_map(&img.spec, &img.data, opts, Some(&gm_tmap)).unwrap();
    let rep = probe(&avif).unwrap();
    assert!(rep.has_gain_map);
    assert_eq!(rep.orientation, Some(Orientation::Rotate90));
    assert_eq!((rep.width, rep.height), (Some(16), Some(12)));

    let dec = decode_bytes(&avif).unwrap();
    assert!(dec.spec.has_gain_map);
    assert_eq!(dec.gain_map(), Some(&gm_tmap));
    assert_eq!(
        dec.spec.color.icc_profile.as_deref(),
        Some(p3_bytes.as_slice())
    );
    assert_eq!(dec.orientation(), Some(Orientation::Rotate90));
    assert_eq!(dec.exif(), Some(exif.as_slice()));

    // Unmodified re-encode via encode_bytes preserves the exact GainMap.
    let re_avif = encode_bytes(&dec, CodecFormat::Avif).unwrap();
    let re_dec = decode_bytes(&re_avif).unwrap();
    assert_eq!(re_dec.gain_map(), Some(&gm_tmap));

    // (b) auxl-only (no tmap, no XMP) -> Auxiliary
    let plain = make_solid_rgba8(8, 8, [80, 90, 100, 255]);
    let gm_aux = GainMap {
        kind: GainMapKind::Auxiliary,
        iso_21496: None,
        xmp: None,
        ..gm_tmap.clone()
    };
    let avif_aux =
        encode_avif_with_gain_map(&plain.spec, &plain.data, opts, Some(&gm_aux)).unwrap();
    assert!(probe(&avif_aux).unwrap().has_gain_map);
    assert_eq!(decode_bytes(&avif_aux).unwrap().gain_map(), Some(&gm_aux));

    // (c) auxl + XMP (no tmap) -> UltraHdrXmp
    let gm_xmp = GainMap {
        kind: GainMapKind::UltraHdrXmp,
        iso_21496: None,
        ..gm_tmap.clone()
    };
    let avif_xmp =
        encode_avif_with_gain_map(&plain.spec, &plain.data, opts, Some(&gm_xmp)).unwrap();
    assert_eq!(decode_bytes(&avif_xmp).unwrap().gain_map(), Some(&gm_xmp));

    // (d) pitm pointing directly to the tmap item decodes base image + attaches GainMap.
    let mut pitm_tmap = avif.clone();
    // Find `tmap` item_id in its `infe` v2 box and rewrite `pitm` v0 item_id.
    let tmap_pos = pitm_tmap.windows(4).position(|w| w == b"tmap").unwrap();
    let tmap_id = u16::from_be_bytes([pitm_tmap[tmap_pos - 4], pitm_tmap[tmap_pos - 3]]);
    let pitm_pos = pitm_tmap.windows(4).position(|w| w == b"pitm").unwrap();
    pitm_tmap[pitm_pos + 8..pitm_pos + 10].copy_from_slice(&tmap_id.to_be_bytes());
    let dec_pitm = decode_bytes(&pitm_tmap).unwrap();
    assert_eq!(dec_pitm.dimensions(), (16, 12));
    assert_eq!(dec_pitm.gain_map(), Some(&gm_tmap));

    // (e) Spatial transforms drop gain_map + has_gain_map; empty/pointwise/identity keep it.
    let kept_empty = dec.pipeline().run().unwrap();
    assert_eq!(kept_empty.gain_map(), Some(&gm_tmap));
    let kept_pw = dec.pipeline().exposure(0.0).run().unwrap();
    assert_eq!(kept_pw.gain_map(), Some(&gm_tmap));
    let mut normal_dec = dec.clone();
    normal_dec.spec.orientation = Some(Orientation::Normal);
    let kept_id_orient = normal_dec.pipeline().auto_orient().run().unwrap();
    assert_eq!(kept_id_orient.gain_map(), Some(&gm_tmap));

    let ctx = ImgContext::default_context().unwrap();
    let dropped = [
        dec.pipeline().crop(0, 0, 8, 8).run().unwrap(),
        dec.pipeline().resize_lanczos3(8, 6).run().unwrap(),
        dec.pipeline().rotate90(1).run().unwrap(),
        dec.pipeline().flip(true, false).run().unwrap(),
        dec.pipeline().gaussian_blur(1.0).run().unwrap(),
        dec.pipeline().auto_orient().run().unwrap(), // Rotate90 -> non-identity
        ctx.execute_spatial_pipeline(
            &dec,
            &SpatialOp::Flip {
                horizontal: false,
                vertical: true,
            },
        )
        .unwrap(),
    ];
    for (i, out) in dropped.iter().enumerate() {
        assert!(out.gain_map().is_none(), "case {i} kept gain_map");
        assert!(!out.spec.has_gain_map, "case {i} kept has_gain_map");
    }

    // (f) Budget rejection & empty image_data rejection.
    let gm_wide = GainMap {
        width: Some(64),
        height: Some(64),
        ..gm_aux.clone()
    };
    let avif_wide =
        encode_avif_with_gain_map(&plain.spec, &plain.data, opts, Some(&gm_wide)).unwrap();
    let narrow_ctx = ImgContext::new(ResourceBudget {
        max_width: 16,
        ..ResourceBudget::default()
    })
    .unwrap();
    assert!(narrow_ctx.decode_bytes(&avif_wide).is_err());

    let tight_meta_ctx = ImgContext::new(ResourceBudget {
        max_metadata_bytes: 32,
        ..ResourceBudget::default()
    })
    .unwrap();
    assert!(tight_meta_ctx.decode_bytes(&avif_xmp).is_err());

    let gm_empty = GainMap {
        image_data: Arc::from(&[][..]),
        ..gm_aux
    };
    assert!(encode_avif_with_gain_map(&plain.spec, &plain.data, opts, Some(&gm_empty)).is_err());
}

// ============================================================================
// 4. Unified multi-frame / multi-page sequence API (GIF, APNG, WebP, TIFF)
// ============================================================================

#[test]
fn sequence_gif_roundtrip_delays_loops_and_source() {
    let budget = ResourceBudget::default();
    let colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
    let delays = [50, 120, 200];
    for loop_count in [LoopCount::Infinite, LoopCount::Finite(3), LoopCount::ONCE] {
        let frames = colors
            .iter()
            .zip(delays)
            .map(|(&c, d)| {
                ImageFrame::new(make_solid_rgba8(6, 4, c))
                    .with_delay_ms(d)
                    .with_disposal(FrameDisposal::Background)
            })
            .collect();
        let seq = ImageSequence::new(6, 4, frames)
            .unwrap()
            .with_loop_count(loop_count);
        let encoded = encode_frames(&seq, CodecFormat::Gif).unwrap();

        let dec = decode_frames(&encoded, &budget).unwrap();
        assert_eq!((dec.width, dec.height), (6, 4));
        assert_eq!(dec.len(), 3);
        assert_eq!(dec.loop_count, loop_count);
        for (i, f) in dec.frames.iter().enumerate() {
            assert_eq!(f.delay_ms, delays[i]);
            assert_eq!(f.disposal, FrameDisposal::Background);
            assert_eq!(&f.image.data[0..4], &colors[i]);
        }

        let (from_slice, _) = decode_frames_source(&SliceSource::new(&encoded), &budget).unwrap();
        assert_eq!(from_slice, dec);
        let (from_stream, snap) =
            decode_frames_source(&StreamSource::new(Cursor::new(encoded.clone())), &budget)
                .unwrap();
        assert_eq!(from_stream, dec);
        assert_eq!(snap.bytes_read, encoded.len() as u64);
    }
}

#[test]
fn sequence_apng_roundtrip_subrect_disposal_blend_u8_u16_and_adversarial() {
    let budget = ResourceBudget::default();
    let p3_bytes = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let exif = build_minimal_exif_orientation(Orientation::FlipHorizontal);

    // 4x4 canvas:
    // f0: full red opaque, dispose=None
    // f1: 2x2 at (1,1) green alpha=128, blend=Over, dispose=Previous
    // f2: 2x2 at (2,0) blue opaque, blend=Source, dispose=Background
    // f3: 1x1 at (0,0) white opaque, blend=Source, dispose=None (checks f2 cleared to 0,0,0,0!)
    let mut f0_img = make_solid_rgba8(4, 4, [200, 0, 0, 255]);
    f0_img.spec.color.icc_profile = Some(Arc::from(p3_bytes.as_slice()));
    f0_img.spec.exif = Some(Arc::from(exif.as_slice()));
    f0_img.spec.orientation = Some(Orientation::FlipHorizontal);

    let seq = ImageSequence::new(
        4,
        4,
        vec![
            ImageFrame::new(f0_img)
                .with_delay_ms(30)
                .with_disposal(FrameDisposal::None)
                .with_blend(FrameBlend::Source),
            ImageFrame::new(make_solid_rgba8(2, 2, [0, 200, 0, 128]))
                .with_offset(1, 1)
                .with_delay_ms(75)
                .with_disposal(FrameDisposal::Previous)
                .with_blend(FrameBlend::Over),
            ImageFrame::new(make_solid_rgba8(2, 2, [0, 0, 255, 255]))
                .with_offset(2, 0)
                .with_delay_ms(110)
                .with_disposal(FrameDisposal::Background)
                .with_blend(FrameBlend::Source),
            ImageFrame::new(make_solid_rgba8(1, 1, [255, 255, 255, 255]))
                .with_offset(0, 0)
                .with_delay_ms(200)
                .with_disposal(FrameDisposal::None)
                .with_blend(FrameBlend::Source),
        ],
    )
    .unwrap()
    .with_loop_count(LoopCount::Finite(4));

    let apng = encode_frames(&seq, CodecFormat::Png).unwrap();
    let dec = decode_frames(&apng, &budget).unwrap();
    assert_eq!(dec.len(), 4);
    assert_eq!(dec.loop_count, LoopCount::Finite(4));
    assert_eq!(
        dec.frames[0].image.spec.color.icc_profile.as_deref(),
        Some(p3_bytes.as_slice())
    );
    assert_eq!(
        dec.frames[0].image.orientation(),
        Some(Orientation::FlipHorizontal)
    );

    let px = |fi: usize, x: usize, y: usize| -> [u8; 4] {
        let o = (y * 4 + x) * 4;
        dec.frames[fi].image.data[o..o + 4].try_into().unwrap()
    };
    assert_eq!(dec.frames[0].delay_ms, 30);
    assert_eq!(dec.frames[1].delay_ms, 75);
    assert_eq!(dec.frames[2].delay_ms, 110);
    assert_eq!(dec.frames[3].delay_ms, 200);

    assert_eq!(px(0, 1, 1), [200, 0, 0, 255]);
    // Porter-Duff Over: (0*128 + 200*127)/255 = 100, (200*128)/255 = 100
    assert_eq!(px(1, 1, 1), [100, 100, 0, 255]);
    assert_eq!(px(1, 0, 0), [200, 0, 0, 255]);
    // f1 disposed Previous -> (1,1) restored to red!
    assert_eq!(px(2, 1, 1), [200, 0, 0, 255]);
    assert_eq!(px(2, 2, 0), [0, 0, 255, 255]);
    // f2 disposed Background -> (2,0) cleared to transparent black!
    assert_eq!(px(3, 2, 0), [0, 0, 0, 0]);
    assert_eq!(px(3, 0, 0), [255, 255, 255, 255]);
    assert_eq!(px(3, 1, 1), [200, 0, 0, 255]);

    // Separate default image when frame 0 is a sub-rect.
    let sep_seq = ImageSequence::new(
        8,
        8,
        vec![
            ImageFrame::new(make_solid_rgba8(2, 2, [10, 20, 30, 255]))
                .with_offset(2, 2)
                .with_delay_ms(40),
            ImageFrame::new(make_solid_rgba8(2, 2, [40, 50, 60, 255]))
                .with_offset(4, 4)
                .with_delay_ms(60),
        ],
    )
    .unwrap();
    let sep_bytes = encode_frames(&sep_seq, CodecFormat::Png).unwrap();
    let sep_dec = decode_frames(&sep_bytes, &budget).unwrap();
    assert_eq!(sep_dec.len(), 2);
    assert_eq!(sep_dec.loop_count, LoopCount::Infinite);
    assert_eq!(&sep_dec.frames[0].image.data[0..4], &[0, 0, 0, 0]);
    let o22 = (2 * 8 + 2) * 4;
    assert_eq!(
        &sep_dec.frames[0].image.data[o22..o22 + 4],
        &[10, 20, 30, 255]
    );

    // 16-bit RGBA16 lossless APNG round-trip.
    let make16 = |v: u16| {
        let mut d = Vec::with_capacity(4 * 4 * 8);
        for _ in 0..16 {
            for s in [v, v / 2, 1000u16, u16::MAX] {
                d.extend_from_slice(&s.to_ne_bytes());
            }
        }
        DecodedImage::new(
            ImageSpec::new(4, 4, PixelFormat::RGBA16).unwrap(),
            DecodeCapabilities::default(),
            d,
        )
        .unwrap()
    };
    let seq16 = ImageSequence::new(
        4,
        4,
        vec![
            ImageFrame::new(make16(50_000)).with_delay_ms(25),
            ImageFrame::new(make16(12_345)).with_delay_ms(50),
        ],
    )
    .unwrap();
    let dec16 = decode_frames(&encode_frames(&seq16, CodecFormat::Png).unwrap(), &budget).unwrap();
    assert_eq!(dec16.frames[0].image.data, seq16.frames[0].image.data);
    assert_eq!(dec16.frames[1].image.data, seq16.frames[1].image.data);

    // Static PNG -> 1 frame, LoopCount::ONCE.
    let static_png =
        encode_bytes(&make_solid_rgba8(3, 3, [7, 8, 9, 255]), CodecFormat::Png).unwrap();
    let static_dec = decode_frames(&static_png, &budget).unwrap();
    assert_eq!(static_dec.len(), 1);
    assert_eq!(static_dec.loop_count, LoopCount::ONCE);

    // Adversarial tampered fcTL / acTL (recompute CRC so our bounds checks trigger cleanly).
    let tamper_chunk = |tag: &[u8; 4], rel: usize, bytes: &[u8]| -> Vec<u8> {
        let mut buf = apng.clone();
        let pos = buf.windows(4).position(|w| w == tag).unwrap();
        let len = u32::from_be_bytes(buf[pos - 4..pos].try_into().unwrap()) as usize;
        buf[pos + 4 + rel..pos + 4 + rel + bytes.len()].copy_from_slice(bytes);
        let crc = png_crc32(&buf[pos..pos + 4 + len]);
        buf[pos + 4 + len..pos + 8 + len].copy_from_slice(&crc.to_be_bytes());
        buf
    };
    assert!(decode_frames(&tamper_chunk(b"fcTL", 12, &1u32.to_be_bytes()), &budget).is_err());
    assert!(decode_frames(&tamper_chunk(b"fcTL", 12, &u32::MAX.to_be_bytes()), &budget).is_err());
    assert!(decode_frames(&tamper_chunk(b"fcTL", 24, &[9u8]), &budget).is_err());
    assert!(decode_frames(&tamper_chunk(b"acTL", 0, &0u32.to_be_bytes()), &budget).is_err());
}

#[test]
fn sequence_webp_animated_lossless_roundtrip_and_validation() {
    let budget = ResourceBudget::default();
    // Odd-length ICC & EXIF exercise RIFF even-byte padding.
    let odd_icc = vec![0x42u8; 131];
    let mut odd_exif = build_minimal_exif_orientation(Orientation::Rotate270);
    odd_exif.push(0);
    assert_eq!(odd_exif.len() % 2, 1);

    for loop_count in [LoopCount::Infinite, LoopCount::Finite(5)] {
        let mut f0 = make_solid_rgba8(6, 6, [10, 20, 30, 255]);
        f0.spec.color.icc_profile = Some(Arc::from(odd_icc.as_slice()));
        f0.spec.exif = Some(Arc::from(odd_exif.as_slice()));
        f0.spec.orientation = Some(Orientation::Rotate270);

        let seq = ImageSequence::new(
            6,
            6,
            vec![
                ImageFrame::new(f0)
                    .with_delay_ms(40)
                    .with_disposal(FrameDisposal::None)
                    .with_blend(FrameBlend::Source),
                ImageFrame::new(make_solid_rgba8(2, 2, [200, 100, 50, 255]))
                    .with_offset(2, 2)
                    .with_delay_ms(100)
                    .with_disposal(FrameDisposal::Background)
                    .with_blend(FrameBlend::Source),
                ImageFrame::new(make_solid_rgba8(2, 2, [0, 255, 0, 255]))
                    .with_offset(0, 0)
                    .with_delay_ms(250)
                    .with_disposal(FrameDisposal::None)
                    .with_blend(FrameBlend::Over),
            ],
        )
        .unwrap()
        .with_loop_count(loop_count);

        let webp = encode_frames(&seq, CodecFormat::Webp).unwrap();
        let dec = decode_frames(&webp, &budget).unwrap();
        assert_eq!((dec.width, dec.height), (6, 6));
        assert_eq!(dec.len(), 3);
        assert_eq!(dec.loop_count, loop_count);
        assert_eq!(
            dec.frames[0].image.spec.color.icc_profile.as_deref(),
            Some(odd_icc.as_slice())
        );
        assert_eq!(dec.frames[0].image.exif(), Some(odd_exif.as_slice()));
        assert_eq!(
            dec.frames[0].image.orientation(),
            Some(Orientation::Rotate270)
        );
        assert_eq!(dec.frames[0].delay_ms, 40);
        assert_eq!(dec.frames[1].delay_ms, 100);
        assert_eq!(dec.frames[2].delay_ms, 250);
        assert_eq!(dec.frames[1].disposal, FrameDisposal::Background);
        assert_eq!(dec.frames[1].blend, FrameBlend::Source);
        assert_eq!(dec.frames[2].blend, FrameBlend::Over);

        let o22 = (2 * 6 + 2) * 4;
        assert_eq!(&dec.frames[0].image.data[o22..o22 + 4], &[10, 20, 30, 255]);
        assert_eq!(
            &dec.frames[1].image.data[o22..o22 + 4],
            &[200, 100, 50, 255]
        );
        assert_eq!(&dec.frames[2].image.data[o22..o22 + 4], &[0, 0, 0, 0]);
        // `image-webp` 0.2.4 uses fixed-point `scale = (1 << 24) / blend_a` for `Blend::Over`,
        // truncating `255` to `254` (within 1 LSB); verify exact parity against the `image`
        // crate WebP animation oracle across all 3 frames (including `Blend::Source` bit-exact).
        for (got, want) in dec.frames[2].image.data[0..4]
            .iter()
            .zip([0u8, 255, 0, 255])
        {
            assert!(got.abs_diff(want) <= 1, "got {got}, want {want}");
        }
        {
            use image::AnimationDecoder;
            let mut ref_dec = image::codecs::webp::WebPDecoder::new(Cursor::new(&webp)).unwrap();
            ref_dec
                .set_background_color(image::Rgba([0, 0, 0, 0]))
                .unwrap();
            let ref_frames = ref_dec.into_frames().collect_frames().unwrap();
            assert_eq!(ref_frames.len(), 3);
            for (i, (ours, theirs)) in dec.frames.iter().zip(ref_frames.iter()).enumerate() {
                assert_eq!(
                    ours.image.data,
                    theirs.buffer().as_raw().as_slice(),
                    "webp frame {i} mismatch vs image oracle"
                );
            }
        }

        let (from_stream, _) =
            decode_frames_source(&StreamSource::new(Cursor::new(webp)), &budget).unwrap();
        assert_eq!(from_stream, dec);
    }

    // Validation errors: odd offset, Previous disposal, >24-bit delay, >u16 loop, OOB sub-rect.
    let bad_odd = ImageSequence::new(
        6,
        6,
        vec![ImageFrame::new(make_solid_rgba8(2, 2, [1; 4])).with_offset(1, 0)],
    )
    .unwrap();
    assert!(encode_frames(&bad_odd, CodecFormat::Webp).is_err());

    let bad_prev = ImageSequence::new(
        4,
        4,
        vec![
            ImageFrame::new(make_solid_rgba8(4, 4, [1; 4]))
                .with_delay_ms(10)
                .with_disposal(FrameDisposal::Previous),
        ],
    )
    .unwrap();
    assert!(encode_frames(&bad_prev, CodecFormat::Webp).is_err());

    let bad_delay = ImageSequence::new(
        4,
        4,
        vec![ImageFrame::new(make_solid_rgba8(4, 4, [1; 4])).with_delay_ms(0x0100_0000)],
    )
    .unwrap();
    assert!(encode_frames(&bad_delay, CodecFormat::Webp).is_err());

    let bad_loop = ImageSequence::new(
        4,
        4,
        vec![ImageFrame::new(make_solid_rgba8(4, 4, [1; 4])).with_delay_ms(10)],
    )
    .unwrap()
    .with_loop_count(LoopCount::Finite(70_000));
    assert!(encode_frames(&bad_loop, CodecFormat::Webp).is_err());

    let bad_oob = ImageSequence::new(
        4,
        4,
        vec![ImageFrame::new(make_solid_rgba8(4, 4, [1; 4])).with_offset(2, 0)],
    )
    .unwrap();
    assert!(encode_frames(&bad_oob, CodecFormat::Webp).is_err());
}

#[test]
fn sequence_tiff_multipage_heterogeneous_roundtrip() {
    let budget = ResourceBudget::default();
    let p3_bytes = moxcms::ColorProfile::new_display_p3().encode().unwrap();

    let mut s0 = ImageSpec::new(8, 6, PixelFormat::RGB8).unwrap();
    s0.orientation = Some(Orientation::Rotate90);
    s0.color.icc_profile = Some(Arc::from(p3_bytes.as_slice()));
    let p0 = DecodedImage::new(
        s0,
        DecodeCapabilities::default(),
        (0..8 * 6 * 3).map(|i| i as u8).collect(),
    )
    .unwrap();

    let mut s1 = ImageSpec::new(4, 10, PixelFormat::RGBA16).unwrap();
    s1.orientation = Some(Orientation::FlipVertical);
    let p1 = DecodedImage::new(
        s1,
        DecodeCapabilities::default(),
        (0..4 * 10 * 8).map(|i| (i * 3) as u8).collect(),
    )
    .unwrap();

    let p2 = DecodedImage::new(
        ImageSpec::new(6, 4, PixelFormat::GRAY8).unwrap(),
        DecodeCapabilities::default(),
        (0..24u8).collect(),
    )
    .unwrap();

    let pages = vec![p0.clone(), p1.clone(), p2.clone()];
    let via_pages = encode_tiff_pages(&pages).unwrap();
    let seq = ImageSequence::from_frames(pages.into_iter().map(ImageFrame::new).collect())
        .unwrap()
        .with_loop_count(LoopCount::ONCE);
    let via_seq = encode_frames(&seq, CodecFormat::Tiff).unwrap();
    assert_eq!(via_pages, via_seq);

    let dec = decode_frames(&via_seq, &budget).unwrap();
    assert_eq!((dec.width, dec.height), (8, 6));
    assert_eq!(dec.loop_count, LoopCount::ONCE);
    assert_eq!(dec.len(), 3);
    assert_eq!(dec.frames[0].image.data, p0.data);
    assert_eq!(
        dec.frames[0].image.orientation(),
        Some(Orientation::Rotate90)
    );
    assert_eq!(
        dec.frames[0].image.spec.color.icc_profile.as_deref(),
        Some(p3_bytes.as_slice())
    );
    assert_eq!(dec.frames[1].image.dimensions(), (4, 10));
    assert_eq!(dec.frames[1].image.data, p1.data);
    assert_eq!(
        dec.frames[1].image.orientation(),
        Some(Orientation::FlipVertical)
    );
    assert_eq!(dec.frames[2].image.dimensions(), (6, 4));
    assert_eq!(dec.frames[2].image.data, p2.data);
    assert_eq!(dec.frames[2].image.orientation(), None);

    assert!(encode_tiff_pages(&[]).is_err());
    let bad_off = ImageSequence::new(
        8,
        8,
        vec![ImageFrame::new(make_solid_rgba8(4, 4, [0; 4])).with_offset(1, 0)],
    )
    .unwrap();
    assert!(encode_frames(&bad_off, CodecFormat::Tiff).is_err());
}

#[test]
fn sequence_budget_enforcement_and_unsupported_formats() {
    // 3 frames of 32x32 RGBA8 = 4096 B/frame, 12288 B cumulative.
    let seq = ImageSequence::new(
        32,
        32,
        vec![
            ImageFrame::new(make_solid_rgba8(32, 32, [255, 0, 0, 255])).with_delay_ms(20),
            ImageFrame::new(make_solid_rgba8(32, 32, [0, 255, 0, 255])).with_delay_ms(20),
            ImageFrame::new(make_solid_rgba8(32, 32, [0, 0, 255, 255])).with_delay_ms(20),
        ],
    )
    .unwrap();
    let max_2_frames = ResourceBudget {
        max_frames: 2,
        ..ResourceBudget::default()
    };
    let fits_one_frame = ResourceBudget {
        max_live_bytes: 8 * 1024,
        ..ResourceBudget::default()
    };
    let ctx = ImgContext::default_context().unwrap();

    for fmt in [
        CodecFormat::Gif,
        CodecFormat::Png,
        CodecFormat::Webp,
        CodecFormat::Tiff,
    ] {
        let encoded = ctx.encode_frames(&seq, fmt).unwrap();
        assert_eq!(ctx.decode_frames(&encoded).unwrap().len(), 3);
        assert!(
            matches!(
                decode_frames(&encoded, &max_2_frames),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::Frames,
                    ..
                })
            ),
            "decode max_frames {fmt:?}"
        );
        assert!(
            matches!(
                decode_frames(&encoded, &fits_one_frame),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::LiveBytes,
                    ..
                })
            ),
            "decode max_live_bytes {fmt:?}"
        );
        assert!(
            matches!(
                encode_frames_with_budget(&seq, fmt, &max_2_frames),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::Frames,
                    ..
                })
            ),
            "encode max_frames {fmt:?}"
        );
        assert!(
            matches!(
                encode_frames_with_budget(&seq, fmt, &fits_one_frame),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::LiveBytes,
                    ..
                })
            ),
            "encode max_live_bytes {fmt:?}"
        );
    }

    // decode_frames_source enforces max_bytes_read and rejects empty source.
    let gif = encode_frames(&seq, CodecFormat::Gif).unwrap();
    let tiny_read = ResourceBudget {
        max_bytes_read: 16,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_frames_source(&StreamSource::new(Cursor::new(gif)), &tiny_read),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        })
    ));
    assert!(decode_frames_source(&SliceSource::new(&[]), &ResourceBudget::default()).is_err());

    // Unsupported formats return UnsupportedFeature.
    let qoi = encode_bytes(&make_solid_rgba8(4, 4, [1, 2, 3, 255]), CodecFormat::Qoi).unwrap();
    assert!(matches!(
        decode_frames(&qoi, &ResourceBudget::default()),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        encode_frames(&seq, CodecFormat::Qoi),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        encode_frames(&seq, CodecFormat::Jpeg),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}
