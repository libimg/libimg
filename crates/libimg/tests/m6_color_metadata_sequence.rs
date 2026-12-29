//! Integration, oracle, and adversarial tests for M6 color management (`moxcms` ICC),
//! EXIF metadata & D4 `Orientation` (`auto_orient`), ISO 21496-1 / UltraHDR `GainMap`,
//! and the unified multi-frame / multi-page `ImageSequence` API.

use std::io::Cursor;
use std::sync::Arc;

use libimg::ir::from_rect;
use libimg::{
    AlphaMode, AlphaPrecision, AvifBitDepth, AvifEncodeOptions, BitDepth, BudgetKind, CfaPattern,
    ChannelLayout, Cicp, CodecFormat, ColorInfo, ColorOp, ColorProfile, ColorTransform,
    DecodeCapabilities, DecodedImage, FrameBlend, FrameDisposal, GainMap, GainMapImageFormat,
    GainMapKind, ImageFrame, ImagePipelineExt, ImageSequence, ImageSpec, ImgContext, ImgError,
    JPEG_ICC_MAX_CHUNK_BYTES, JpegMetadata, LoopCount, Mask, Orientation, PixelFormat, Primaries,
    RectU32, ResourceBudget, SampleType, SliceSource, SpatialOp, StreamSource, TransferFn,
    apply_color_op_rgba_f32, build_minimal_exif_orientation, decode_bytes, decode_dng,
    decode_frames, decode_frames_source, decode_jpeg, decode_source, develop_dng, embed_jpeg_icc,
    embed_jpeg_metadata, encode_avif_with_gain_map, encode_avif_with_options, encode_bytes,
    encode_dng, encode_frames, encode_frames_with_budget, encode_tiff_pages,
    estimate_color_transform_scratch_bytes, parse_exif_orientation, parse_iso_21496_1, probe,
    set_exif_orientation, unwrap_heif_exif,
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
        .as_chunks::<16>()
        .0
        .iter()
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
    let srgb_libimg_icc = ColorProfile::srgb().to_icc_bytes().expect("srgb ICC");
    let srgb_mox_same_dst =
        moxcms::ColorProfile::new_from_slice(&srgb_libimg_icc).expect("parse libimg sRGB ICC");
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
        let same_dst_xform = parsed
            .create_transform_f32(
                moxcms::Layout::Rgb,
                &srgb_mox_same_dst,
                moxcms::Layout::Rgb,
                moxcms::TransformOptions {
                    prefer_fixed_point: false,
                    ..moxcms::TransformOptions::default()
                },
            )
            .expect("same-dst oracle transform");

        let mut oracle_in = Vec::with_capacity(samples.len() * 3);
        for px in &samples {
            oracle_in.extend_from_slice(&px[..3]);
        }
        let mut oracle_out = vec![0.0f32; oracle_in.len()];
        oracle_xform
            .transform(&oracle_in, &mut oracle_out)
            .expect("oracle run");
        let mut same_dst_out = vec![0.0f32; oracle_in.len()];
        same_dst_xform
            .transform(&oracle_in, &mut same_dst_out)
            .expect("same-dst oracle run");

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
                // libimg uses exact IEC 61966-2-1 D65 (0.3127, 0.3290) + ICC.1 §7.2.16 D50
                // (0.9642, 1.0, 0.8249), whereas moxcms::new_srgb() uses (0.964212, 1.0, 0.825188)
                // and default fixed-point LUT quantization (~1.6e-3 near the steep sRGB toe).
                assert!(
                    err <= 2e-3,
                    "{label} px {i} ch {c}: got {}, oracle {expected}, err {err}",
                    g[c]
                );
                let same_dst_err = (g[c] - same_dst_out[i * 3 + c]).abs();
                assert!(
                    same_dst_err <= 5e-4,
                    "{label} px {i} ch {c} same-dst: got {}, oracle {}, err {same_dst_err}",
                    g[c],
                    same_dst_out[i * 3 + c]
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

    // JPEG encode_bytes preserves ICC when `jpeg_encode` is enabled; embed_jpeg_icc supports
    // single & multi-chunk APP2.
    #[cfg(feature = "jpeg_encode")]
    {
        let jpg_enc = encode_bytes(&img, CodecFormat::Jpeg).unwrap();
        let jpg_dec = decode_bytes(&jpg_enc).unwrap();
        assert_eq!(
            jpg_dec.spec.color.icc_profile.as_deref(),
            Some(p3_bytes.as_slice()),
            "ICC round-trip failed for JPEG encode_bytes"
        );
    }
    #[cfg(not(feature = "jpeg_encode"))]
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
    // Skip `ftyp` (which carries the `tmap` compatible brand) to find the `tmap` `infe` v2 box.
    let ftyp_len = u32::from_be_bytes(pitm_tmap[0..4].try_into().unwrap()) as usize;
    assert!(
        pitm_tmap[16..ftyp_len]
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| b == b"tmap")
    );
    let tmap_pos = ftyp_len
        + pitm_tmap[ftyp_len..]
            .windows(4)
            .position(|w| w == b"tmap")
            .unwrap();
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

#[test]
fn avif_gainmap_grpl_altr_ftyp_and_pixi_signaling() {
    fn iter_boxes(buf: &[u8]) -> Vec<([u8; 4], &[u8])> {
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < buf.len() {
            assert!(off + 8 <= buf.len(), "truncated BMFF box at {off}");
            let sz = u32::from_be_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            assert!(sz >= 8 && off + sz <= buf.len(), "bad BMFF box size {sz}");
            let ty: [u8; 4] = buf[off + 4..off + 8].try_into().unwrap();
            out.push((ty, &buf[off + 8..off + sz]));
            off += sz;
        }
        out
    }

    let plain = make_solid_rgba8(16, 12, [120, 80, 40, 255]);
    let iso = build_iso_21496_payload(false, true);
    let xmp = br#"<rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0"/>"#;
    let fake_av1: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(13)).collect();
    let opts = AvifEncodeOptions {
        speed: 10,
        ..AvifEncodeOptions::default()
    };

    // (av1C byte 2, expected pixi channels, expected bit depth, include XMP)
    for (b2, exp_ch, exp_bd, with_xmp) in [
        (0x1Cu8, 1u8, 8u8, true),  // 8-bit monochrome
        (0x0Cu8, 3u8, 8u8, false), // 8-bit 3-channel YUV420
        (0x4Cu8, 3u8, 10u8, true), // 10-bit 3-channel (high_bitdepth)
        (0x7Cu8, 1u8, 12u8, true), // 12-bit monochrome (high_bitdepth + twelve_bit)
    ] {
        let gm = GainMap {
            kind: GainMapKind::Iso21496,
            image_format: GainMapImageFormat::Av1,
            image_data: Arc::from(fake_av1.as_slice()),
            width: Some(8),
            height: Some(6),
            iso_21496: Some(Arc::from(iso.as_slice())),
            xmp: with_xmp.then(|| Arc::from(&xmp[..])),
            primary_xmp: None,
            av1c: Some(Arc::from([0x81u8, 0x00, b2, 0x00].as_slice())),
        };
        let avif = encode_avif_with_gain_map(&plain.spec, &plain.data, opts, Some(&gm)).unwrap();
        let top = iter_boxes(&avif);
        let ftyp = top.iter().find(|(t, _)| t == b"ftyp").unwrap().1;
        assert!(ftyp[8..].as_chunks::<4>().0.iter().any(|b| b == b"tmap"));

        let meta = top.iter().find(|(t, _)| t == b"meta").unwrap().1;
        let mboxes = iter_boxes(&meta[4..]);
        let pitm = mboxes.iter().find(|(t, _)| t == b"pitm").unwrap().1;
        let primary_id = u32::from(u16::from_be_bytes(pitm[4..6].try_into().unwrap()));

        let iinf = mboxes.iter().find(|(t, _)| t == b"iinf").unwrap().1;
        let mut item_ids = Vec::new();
        let mut tmap_id = None;
        for (ty, body) in iter_boxes(&iinf[6..]) {
            assert_eq!(&ty, b"infe");
            let id = u32::from(u16::from_be_bytes(body[4..6].try_into().unwrap()));
            item_ids.push(id);
            if &body[8..12] == b"tmap" {
                tmap_id = Some(id);
            }
        }
        let tmap_id = tmap_id.expect("tmap infe present");

        // Exact ISO/IEC 23008-12 `grpl`/`altr` v0 box with distinct group_id and [tmap, primary].
        let grpl = mboxes.iter().find(|(t, _)| t == b"grpl").unwrap().1;
        let gboxes = iter_boxes(grpl);
        assert_eq!(gboxes.len(), 1);
        assert_eq!(&gboxes[0].0, b"altr");
        let altr = gboxes[0].1;
        assert_eq!(altr.len(), 20);
        assert_eq!(&altr[0..4], &[0, 0, 0, 0]);
        let group_id = u32::from_be_bytes(altr[4..8].try_into().unwrap());
        let num_ent = u32::from_be_bytes(altr[8..12].try_into().unwrap());
        let e0 = u32::from_be_bytes(altr[12..16].try_into().unwrap());
        let e1 = u32::from_be_bytes(altr[16..20].try_into().unwrap());
        assert!(
            !item_ids.contains(&group_id),
            "group_id collided with item ID"
        );
        assert_eq!((num_ent, e0, e1), (2, tmap_id, primary_id));

        // Verify gain-map `pixi` matches av1C byte 2 and `tmap` `ipma` references `[ispe, pixi]`.
        let iprp = mboxes.iter().find(|(t, _)| t == b"iprp").unwrap().1;
        let ipboxes = iter_boxes(iprp);
        let ipco = iter_boxes(ipboxes.iter().find(|(t, _)| t == b"ipco").unwrap().1);
        let last_pixi = ipco.iter().rfind(|(t, _)| t == b"pixi").unwrap().1;
        assert_eq!(last_pixi[4], exp_ch, "b2={b2:#x}");
        assert_eq!(
            &last_pixi[5..],
            vec![exp_bd; usize::from(exp_ch)].as_slice()
        );

        let ipma = ipboxes.iter().find(|(t, _)| t == b"ipma").unwrap().1;
        let entry_cnt = u32::from_be_bytes(ipma[4..8].try_into().unwrap()) as usize;
        let mut p = 8usize;
        let mut tmap_props = None;
        for _ in 0..entry_cnt {
            let iid = u32::from(u16::from_be_bytes(ipma[p..p + 2].try_into().unwrap()));
            let ac = usize::from(ipma[p + 2]);
            let props: Vec<[u8; 4]> = ipma[p + 3..p + 3 + ac]
                .iter()
                .map(|&a| ipco[usize::from(a & 0x7F) - 1].0)
                .collect();
            if iid == tmap_id {
                tmap_props = Some(props);
            }
            p += 3 + ac;
        }
        assert_eq!(tmap_props.as_deref(), Some(&[*b"ispe", *b"pixi"][..]));

        // Full libimg round-trip preserves GainMap verbatim.
        assert_eq!(decode_bytes(&avif).unwrap().gain_map(), Some(&gm));
    }

    // Without `iso_21496` (plain AVIF or auxl-only), neither `ftyp` `tmap` nor `grpl`/`altr` appears.
    let gm_aux = GainMap {
        kind: GainMapKind::Auxiliary,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from(fake_av1.as_slice()),
        width: Some(8),
        height: Some(6),
        iso_21496: None,
        xmp: None,
        primary_xmp: None,
        av1c: Some(Arc::from([0x81u8, 0x00, 0x1C, 0x00].as_slice())),
    };
    for opt_gm in [None, Some(&gm_aux)] {
        let avif = encode_avif_with_gain_map(&plain.spec, &plain.data, opts, opt_gm).unwrap();
        let top = iter_boxes(&avif);
        let ftyp = top.iter().find(|(t, _)| t == b"ftyp").unwrap().1;
        assert!(!ftyp[8..].as_chunks::<4>().0.iter().any(|b| b == b"tmap"));
        let meta = top.iter().find(|(t, _)| t == b"meta").unwrap().1;
        assert!(iter_boxes(&meta[4..]).iter().all(|(t, _)| t != b"grpl"));
    }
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
        // Exact RFC 9649 §2.7.1.1 `Blend::Over` preserves opaque `[0, 255, 0, 255]`,
        // whereas `image-webp` 0.2.4 uses fixed-point `scale = (1 << 24) / blend_a`
        // (truncating `255` to `254`, within 1 LSB). Verify `Blend::Source` frames
        // bit-exact and the `Blend::Over` frame within <= 1 LSB vs the `image` oracle.
        assert_eq!(&dec.frames[2].image.data[0..4], &[0, 255, 0, 255]);
        {
            use image::AnimationDecoder;
            let mut ref_dec = image::codecs::webp::WebPDecoder::new(Cursor::new(&webp)).unwrap();
            ref_dec
                .set_background_color(image::Rgba([0, 0, 0, 0]))
                .unwrap();
            let ref_frames = ref_dec.into_frames().collect_frames().unwrap();
            assert_eq!(ref_frames.len(), 3);
            for (i, (ours, theirs)) in dec.frames.iter().zip(ref_frames.iter()).enumerate() {
                let ref_raw = theirs.buffer().as_raw().as_slice();
                if i < 2 {
                    assert_eq!(
                        ours.image.data, ref_raw,
                        "webp frame {i} mismatch vs image oracle"
                    );
                } else {
                    assert_eq!(ours.image.data.len(), ref_raw.len());
                    for (b, (&g, &r)) in ours.image.data.iter().zip(ref_raw).enumerate() {
                        assert!(
                            g.abs_diff(r) <= 1,
                            "webp frame {i} byte {b}: got {g}, oracle {r}"
                        );
                    }
                }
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

/// Build a little-endian classic TIFF EXIF blob whose `IFD0` points to an `ExifIFD` (`0x8769`)
/// holding `tag_count` distinct `BYTE` tags all aliasing `[0..val_len]` (overlapping-tag bomb).
fn build_overlapping_exif_bomb(tag_count: u16, val_len: u32) -> Vec<u8> {
    let ifd0_end = 8 + 2 + 12 + 4; // 26
    let exif_ifd_end = ifd0_end + 2 + usize::from(tag_count) * 12 + 4;
    let total = exif_ifd_end.max(val_len as usize);
    let mut out = vec![0u8; total];
    out[0..2].copy_from_slice(b"II");
    out[2..4].copy_from_slice(&42u16.to_le_bytes());
    out[4..8].copy_from_slice(&8u32.to_le_bytes());
    // IFD0: 1 entry (0x8769 ExifIFD -> offset 26)
    out[8..10].copy_from_slice(&1u16.to_le_bytes());
    out[10..12].copy_from_slice(&0x8769u16.to_le_bytes());
    out[12..14].copy_from_slice(&4u16.to_le_bytes()); // LONG
    out[14..18].copy_from_slice(&1u32.to_le_bytes());
    out[18..22].copy_from_slice(&(ifd0_end as u32).to_le_bytes());
    // ExifIFD: `tag_count` distinct tags (skipping sub-IFD pointer tag 0x014A = 330)
    out[ifd0_end..ifd0_end + 2].copy_from_slice(&tag_count.to_le_bytes());
    for (i, next_tag) in (0..usize::from(tag_count)).zip(0x0200u16..) {
        let off = ifd0_end + 2 + i * 12;
        out[off..off + 2].copy_from_slice(&next_tag.to_le_bytes());
        out[off + 2..off + 4].copy_from_slice(&1u16.to_le_bytes()); // BYTE
        out[off + 4..off + 8].copy_from_slice(&val_len.to_le_bytes());
        out[off + 8..off + 12].copy_from_slice(&0u32.to_le_bytes()); // all alias offset 0
    }
    out
}

/// Build a big-endian JPEG APP2 `MPF\0` segment for a primary image plus arbitrary
/// `(size, rel_offset_from_mpf_tiff)` secondary entries.
fn build_multi_mpf_app2(primary_size: u32, secondaries: &[(u32, u32)]) -> Vec<u8> {
    let num_images = 1 + secondaries.len();
    let entries_len = num_images * 16;
    let total_len = 58 + entries_len;
    let mut buf = vec![0u8; total_len];
    buf[0..2].copy_from_slice(&[0xFF, 0xE2]);
    buf[2..4].copy_from_slice(&((total_len - 2) as u16).to_be_bytes());
    buf[4..8].copy_from_slice(b"MPF\0");
    buf[8..10].copy_from_slice(b"MM");
    buf[10..12].copy_from_slice(&42u16.to_be_bytes());
    buf[12..16].copy_from_slice(&8u32.to_be_bytes());
    buf[16..18].copy_from_slice(&3u16.to_be_bytes());
    // 0xB000 MPFVersion
    buf[18..20].copy_from_slice(&0xB000u16.to_be_bytes());
    buf[20..22].copy_from_slice(&7u16.to_be_bytes());
    buf[22..26].copy_from_slice(&4u32.to_be_bytes());
    buf[26..30].copy_from_slice(b"0100");
    // 0xB001 NumberOfImages
    buf[30..32].copy_from_slice(&0xB001u16.to_be_bytes());
    buf[32..34].copy_from_slice(&4u16.to_be_bytes());
    buf[34..38].copy_from_slice(&1u32.to_be_bytes());
    buf[38..42].copy_from_slice(&(num_images as u32).to_be_bytes());
    // 0xB002 MPEntry
    buf[42..44].copy_from_slice(&0xB002u16.to_be_bytes());
    buf[44..46].copy_from_slice(&7u16.to_be_bytes());
    buf[46..50].copy_from_slice(&(entries_len as u32).to_be_bytes());
    buf[50..54].copy_from_slice(&50u32.to_be_bytes());
    // Entry 0 (primary)
    buf[58..62].copy_from_slice(&0x2003_0000u32.to_be_bytes());
    buf[62..66].copy_from_slice(&primary_size.to_be_bytes());
    for (idx, &(size, rel_off)) in secondaries.iter().enumerate() {
        let base = 58 + (idx + 1) * 16;
        buf[base + 4..base + 8].copy_from_slice(&size.to_be_bytes());
        buf[base + 8..base + 12].copy_from_slice(&rel_off.to_be_bytes());
    }
    buf
}

fn inject_jpeg_app(jpeg: &[u8], marker: u8, prefix: &[u8], body: &[u8]) -> Vec<u8> {
    let seg_len = (2 + prefix.len() + body.len()) as u16;
    let mut out = Vec::with_capacity(jpeg.len() + 2 + usize::from(seg_len));
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(prefix);
    out.extend_from_slice(body);
    out.extend_from_slice(&jpeg[2..]);
    out
}

#[test]
fn exif_overlapping_tag_bomb_subifd_strip_and_malformed_orientation_replace() {
    let strict = ResourceBudget::strict();

    // (a) 1x1 PNG with a 4 MiB overlapping-tag eXIf (2,047 * 4_000_000 ~= 8 GiB > u32::MAX)
    //     decodes under strict budget, then fails closed with BudgetExceeded(MetadataBytes)
    //     on unbudgeted encode_tiff (and 1,000 * 65_000 ~= 65 MiB fails under strict too).
    let mut img = make_solid_rgba8(1, 1, [10, 20, 30, 255]);
    img.spec.exif = Some(Arc::from(build_overlapping_exif_bomb(2_047, 4_000_000)));
    let png = encode_bytes(&img, CodecFormat::Png).unwrap();
    let decoded = ImgContext::new(strict.clone())
        .unwrap()
        .decode_bytes(&png)
        .expect("PNG decode only copies raw 4 MiB eXIf");
    assert!(matches!(
        encode_bytes(&decoded, CodecFormat::Tiff),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    let mut img_64k = make_solid_rgba8(1, 1, [10, 20, 30, 255]);
    img_64k.spec.exif = Some(Arc::from(build_overlapping_exif_bomb(1_000, 65_000)));
    let seq_64k = ImageSequence::from_frames(vec![ImageFrame::new(img_64k)]).unwrap();
    assert!(matches!(
        encode_frames_with_budget(&seq_64k, CodecFormat::Tiff, &strict),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // (b) Caller's tight budget (not ResourceBudget::default()) is enforced on expanded EXIF
    //     and cumulatively across multi-page TIFF encodes.
    let mut small_bomb = make_solid_rgba8(1, 1, [1, 2, 3, 255]);
    small_bomb.spec.exif = Some(Arc::from(build_overlapping_exif_bomb(10, 4_000))); // ~40 KiB
    let tight = ResourceBudget {
        max_metadata_bytes: 16_384,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        encode_frames_with_budget(
            &ImageSequence::from_frames(vec![ImageFrame::new(small_bomb)]).unwrap(),
            CodecFormat::Tiff,
            &tight,
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    let mut page_a = make_solid_rgba8(1, 1, [1, 2, 3, 255]);
    page_a.spec.exif = Some(Arc::from(build_rich_exif(Some(1), &vec![b'A'; 10_000])));
    let page_b = page_a.clone();
    assert!(matches!(
        encode_frames_with_budget(
            &ImageSequence::from_frames(vec![ImageFrame::new(page_a), ImageFrame::new(page_b)])
                .unwrap(),
            CodecFormat::Tiff,
            &tight,
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // (c) Dangling nested sub-IFD pointers (0x014A, 0x8769, 0x8825, 0xA005) inside ExifIFD are
    //     stripped when repacked into TIFF so preflight + decode succeed cleanly.
    let ptr_tags: [u16; 4] = [0x014A, 0x8769, 0x8825, 0xA005];
    let mut exif_dangling = Vec::new();
    exif_dangling.extend_from_slice(b"II");
    exif_dangling.extend_from_slice(&42u16.to_le_bytes());
    exif_dangling.extend_from_slice(&8u32.to_le_bytes());
    exif_dangling.extend_from_slice(&1u16.to_le_bytes());
    exif_dangling.extend_from_slice(&0x8769u16.to_le_bytes());
    exif_dangling.extend_from_slice(&4u16.to_le_bytes());
    exif_dangling.extend_from_slice(&1u32.to_le_bytes());
    exif_dangling.extend_from_slice(&26u32.to_le_bytes());
    exif_dangling.extend_from_slice(&0u32.to_le_bytes());
    // ExifIFD: 4 dangling sub-IFD pointers + 1 benign ColorSpace (0xA001 = 1)
    exif_dangling.extend_from_slice(&5u16.to_le_bytes());
    for tag in [0x014Au16, 0x8769, 0x8825, 0xA001, 0xA005] {
        exif_dangling.extend_from_slice(&tag.to_le_bytes());
        if ptr_tags.contains(&tag) {
            exif_dangling.extend_from_slice(&4u16.to_le_bytes()); // LONG
            exif_dangling.extend_from_slice(&1u32.to_le_bytes());
            exif_dangling.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        } else {
            exif_dangling.extend_from_slice(&3u16.to_le_bytes()); // SHORT
            exif_dangling.extend_from_slice(&1u32.to_le_bytes());
            exif_dangling.extend_from_slice(&1u16.to_le_bytes());
            exif_dangling.extend_from_slice(&[0, 0]);
        }
    }
    exif_dangling.extend_from_slice(&0u32.to_le_bytes());
    let mut img_dangling = make_solid_rgba8(2, 2, [4, 5, 6, 255]);
    img_dangling.spec.exif = Some(Arc::from(exif_dangling));
    let tiff = encode_bytes(&img_dangling, CodecFormat::Tiff).expect("encode TIFF");
    let dec_tiff = decode_bytes(&tiff).expect("preflight + decode TIFF without dangling sub-IFDs");
    let repacked = dec_tiff.exif().expect("benign ExifIFD preserved");
    assert!(!contains_subslice(repacked, &0xDEAD_BEEFu32.to_le_bytes()));

    // (d) set_exif_orientation replaces a malformed existing 0x0112 (count = 2) instead of
    //     inserting a duplicate behind it.
    let mut malformed = build_exif_with_orientation(6, false, false);
    malformed[14..18].copy_from_slice(&2u32.to_le_bytes()); // count = 2 (invalid)
    assert_eq!(parse_exif_orientation(&malformed, 64), None);
    let fixed = set_exif_orientation(
        &malformed,
        Orientation::Rotate270,
        &ResourceBudget::default(),
    )
    .unwrap();
    assert_eq!(
        parse_exif_orientation(&fixed, 64),
        Some(Orientation::Rotate270)
    );
}

#[test]
fn jpeg_gainmap_multi_entry_mpf_dedup_strip_and_iso_version_order() {
    const ISO_URN: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
    const XMP_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
    let budget = ResourceBudget::default();

    let base_primary = encode_baseline_jpeg(8, 8, &[128u8; 8 * 8 * 3]);
    let thumb_jpeg = encode_baseline_jpeg(4, 4, &[20u8; 4 * 4 * 3]);
    let iso_full = build_iso_21496_payload(false, true);
    let gm_base = encode_baseline_jpeg(6, 6, &[220u8; 6 * 6 * 3]);
    let gm_iso_jpeg = inject_jpeg_app(&gm_base, 0xE2, ISO_URN, &iso_full);

    let assemble_mpf = |primary_with_sig: &[u8], blobs: &[&[u8]]| -> Vec<u8> {
        let mpf_len = 58 + (1 + blobs.len()) * 16;
        let primary_size = primary_with_sig.len() + mpf_len;
        let mpf_tiff_base = 2 + 8; // MPF inserted immediately after SOI
        let mut cursor = primary_size;
        let mut secs = Vec::with_capacity(blobs.len());
        for b in blobs {
            secs.push((b.len() as u32, (cursor - mpf_tiff_base) as u32));
            cursor += b.len();
        }
        let mpf = build_multi_mpf_app2(primary_size as u32, &secs);
        let mut out = Vec::with_capacity(cursor);
        out.extend_from_slice(&primary_with_sig[..2]);
        out.extend_from_slice(&mpf);
        out.extend_from_slice(&primary_with_sig[2..]);
        for b in blobs {
            out.extend_from_slice(b);
        }
        out
    };

    // (a) 3-entry MPF: [primary w/ 4-byte ISO stub, unsignaled thumbnail JPEG, ISO gain-map JPEG]
    let primary_stub = inject_jpeg_app(&base_primary, 0xE2, ISO_URN, &[0, 0, 0, 0]);
    let mpf3_iso = assemble_mpf(&primary_stub, &[&thumb_jpeg, &gm_iso_jpeg]);
    let dec = decode_jpeg(&mpf3_iso, &budget).expect("decode 3-entry ISO MPF");
    let gm = dec.gain_map().expect("gain map present");
    assert_eq!(gm.kind, GainMapKind::Iso21496);
    assert_eq!((gm.width, gm.height), (Some(6), Some(6)));
    assert_eq!(gm.image_data.as_ref(), gm_iso_jpeg.as_slice());
    assert_eq!(gm.iso_21496.as_deref(), Some(iso_full.as_slice()));

    // (b) 3-entry MPF: [primary w/ hdrgm XMP, non-JPEG depth blob, hdrgm XMP gain-map JPEG]
    let hdrgm_xmp =
        b"<x:xmpmeta xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\" hdrgm:Version=\"1.0\"/>";
    let primary_xmp = inject_jpeg_app(&base_primary, 0xE1, XMP_PREFIX, hdrgm_xmp);
    let gm_xmp_jpeg = inject_jpeg_app(&gm_base, 0xE1, XMP_PREFIX, hdrgm_xmp);
    let depth_blob = b"NOT_A_JPEG_DEPTH_MAP_PAYLOAD";
    let mpf3_xmp = assemble_mpf(&primary_xmp, &[depth_blob, &gm_xmp_jpeg]);
    let dec_xmp = decode_jpeg(&mpf3_xmp, &budget).expect("decode 3-entry XMP MPF");
    let gm_xmp = dec_xmp.gain_map().expect("XMP gain map present");
    assert_eq!(gm_xmp.kind, GainMapKind::UltraHdrXmp);
    assert_eq!(gm_xmp.image_data.as_ref(), gm_xmp_jpeg.as_slice());

    // (c) 3-entry MPF with primary stub, unsignaled thumbnail, and truncated/OOB entry 2 fails closed.
    let truncated = &mpf3_iso[..mpf3_iso.len() - 10];
    assert!(matches!(
        decode_jpeg(truncated, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // (d) 2,000 duplicate MPF entries aliasing a 60 KiB non-gain-map XMP JPEG followed by a real
    //     signaled gain-map JPEG are deduplicated/bounded and still locate the gain map.
    let decoy_xmp = vec![b' '; 60_000];
    let decoy_jpeg = inject_jpeg_app(&thumb_jpeg, 0xE1, XMP_PREFIX, &decoy_xmp);
    let dup_count = 2_000usize;
    let mpf_len = 58 + (1 + dup_count + 1) * 16;
    let primary_size = base_primary.len() + mpf_len;
    let mpf_tiff_base = 2 + 8;
    let decoy_off = (primary_size - mpf_tiff_base) as u32;
    let gm_off = (primary_size + decoy_jpeg.len() - mpf_tiff_base) as u32;
    let mut secs = vec![(decoy_jpeg.len() as u32, decoy_off); dup_count];
    secs.push((gm_iso_jpeg.len() as u32, gm_off));
    let mpf = build_multi_mpf_app2(primary_size as u32, &secs);
    let mut mpf_dup = Vec::with_capacity(primary_size + decoy_jpeg.len() + gm_iso_jpeg.len());
    mpf_dup.extend_from_slice(&base_primary[..2]);
    mpf_dup.extend_from_slice(&mpf);
    mpf_dup.extend_from_slice(&base_primary[2..]);
    mpf_dup.extend_from_slice(&decoy_jpeg);
    mpf_dup.extend_from_slice(&gm_iso_jpeg);
    assert!(probe(&mpf_dup).unwrap().has_gain_map);
    let dec_dup = decode_jpeg(&mpf_dup, &budget).unwrap();
    assert_eq!(
        dec_dup.gain_map().unwrap().image_data.as_ref(),
        gm_iso_jpeg.as_slice()
    );

    // (e) embed_jpeg_metadata with gain_map: None strips stale ISO 21496-1 APP2 and hdrgm XMP.
    for container in [&mpf3_iso, &mpf3_xmp] {
        let stripped = embed_jpeg_metadata(container, &JpegMetadata::default(), &budget).unwrap();
        assert!(!probe(&stripped).unwrap().has_gain_map);
        assert!(
            decode_jpeg(&stripped, &budget)
                .unwrap()
                .gain_map()
                .is_none()
        );
    }

    // (f) parse_iso_21496_1 reports UnsupportedFeature for minimum_version != 0 even when < 21 B.
    assert!(matches!(
        parse_iso_21496_1(&[0x00, 0x01, 0x00, 0x01]),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        parse_iso_21496_1(&[0x00, 0x00, 0x00, 0x00]),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[test]
fn icc_hybrid_lut_cicp_transfer_equivalence_reserved_cicp_and_subnormal_alpha() {
    let budget = ResourceBudget::default();

    // (a) Identical fallback matrix/TRC/white-point, differing only in CICP transfer (Linear vs Srgb).
    let mut mox_srgb = moxcms::ColorProfile::new_srgb();
    mox_srgb.cicp = Some(moxcms::CicpProfile {
        color_primaries: moxcms::CicpColorPrimaries::Bt709,
        transfer_characteristics: moxcms::TransferCharacteristics::Srgb,
        matrix_coefficients: moxcms::MatrixCoefficients::Identity,
        full_range: true,
    });
    let mut mox_linear_cicp = mox_srgb.clone();
    mox_linear_cicp.cicp = Some(moxcms::CicpProfile {
        color_primaries: moxcms::CicpColorPrimaries::Bt709,
        transfer_characteristics: moxcms::TransferCharacteristics::Linear,
        matrix_coefficients: moxcms::MatrixCoefficients::Identity,
        full_range: true,
    });
    let srgb_bytes = mox_srgb.encode().unwrap();
    let lin_bytes = mox_linear_cicp.encode().unwrap();
    let p_srgb = ColorProfile::from_icc(&srgb_bytes, &budget).unwrap();
    let p_lin = ColorProfile::from_icc(&lin_bytes, &budget).unwrap();
    assert!(!p_lin.is_equivalent_to(&p_srgb));
    let xform_cicp = ColorTransform::new(&p_lin, &p_srgb, &budget).unwrap();
    assert!(!xform_cicp.is_identity());

    let mut lin_img = make_rgba_f32(1, 1, &[[0.5, 0.5, 0.5, 1.0]]);
    lin_img.spec.color.icc_profile = Some(Arc::from(lin_bytes.as_slice()));
    let mut px = vec![[0.5f32, 0.5, 0.5, 1.0]];
    apply_color_op_rgba_f32(
        &lin_img.spec,
        &mut px,
        &ColorOp::ConvertIcc(Arc::from(srgb_bytes.as_slice())),
        &budget,
    )
    .unwrap();
    // Linear 0.5 encoded to sRGB is ~0.735 (not 0.5 identity).
    assert!((px[0][0] - 0.735).abs() < 0.01, "got {:?}", px[0]);

    // (b) Hybrid ICC profile sharing identical matrix/TRC/white-point/CICP with sRGB, plus an
    //     A2B0 (or B2A0) Lut16 CLUT mapping every input to black.
    let black_lut = moxcms::LutWarehouse::Lut(moxcms::LutDataType {
        num_input_channels: 3,
        num_output_channels: 3,
        num_clut_grid_points: 2,
        matrix: moxcms::Matrix3d::IDENTITY,
        num_input_table_entries: 2,
        num_output_table_entries: 2,
        input_table: moxcms::LutStore::Store16(vec![0, 65535, 0, 65535, 0, 65535]),
        clut_table: moxcms::LutStore::Store16(vec![0u16; 2 * 2 * 2 * 3]),
        output_table: moxcms::LutStore::Store16(vec![0, 65535, 0, 65535, 0, 65535]),
        lut_type: moxcms::LutType::Lut16,
    });
    let mut mox_hybrid = mox_srgb.clone();
    mox_hybrid.lut_a_to_b_perceptual = Some(black_lut.clone());
    let hybrid_bytes = mox_hybrid.encode().unwrap();
    let p_hybrid = ColorProfile::from_icc(&hybrid_bytes, &budget).unwrap();
    assert!(!p_hybrid.is_equivalent_to(&p_srgb));
    assert!(!p_srgb.is_equivalent_to(&p_hybrid));
    let scratch = estimate_color_transform_scratch_bytes(&p_hybrid, &p_srgb).unwrap();
    assert!(
        scratch >= 2 * 1024 * 1024 + hybrid_bytes.len() as u64,
        "hybrid scratch {scratch} missing general LUT + raw ICC allowance"
    );
    let xform_lut = ColorTransform::new(&p_hybrid, &p_srgb, &budget).unwrap();
    assert!(!xform_lut.is_identity());
    let mut hyb_img = make_rgba_f32(1, 1, &[[0.5, 0.5, 0.5, 0.75]]);
    hyb_img.spec.color.icc_profile = Some(Arc::from(hybrid_bytes.as_slice()));
    let mut hyb_px = vec![[0.5f32, 0.5, 0.5, 0.75]];
    apply_color_op_rgba_f32(
        &hyb_img.spec,
        &mut hyb_px,
        &ColorOp::ConvertIcc(Arc::from(srgb_bytes.as_slice())),
        &budget,
    )
    .unwrap();
    assert!(
        hyb_px[0][0] < 0.05 && hyb_px[0][1] < 0.05 && hyb_px[0][2] < 0.05,
        "got {:?}",
        hyb_px[0]
    );
    assert_eq!(hyb_px[0][3], 0.75);

    let mut mox_hybrid_b2a = mox_srgb.clone();
    mox_hybrid_b2a.lut_b_to_a_perceptual = Some(black_lut);
    let b2a_bytes = mox_hybrid_b2a.encode().unwrap();
    let p_b2a = ColorProfile::from_icc(&b2a_bytes, &budget).unwrap();
    assert!(!p_srgb.is_equivalent_to(&p_b2a));
    assert!(
        estimate_color_transform_scratch_bytes(&p_srgb, &p_b2a).unwrap()
            >= 2 * 1024 * 1024 + b2a_bytes.len() as u64
    );

    // (c) Reserved/unspecified/unsupported CICP codes are rejected (not empty basic_rgb_profile).
    for (cp, tc) in [(0, 13), (2, 13), (3, 13), (1, 0), (1, 2), (1, 3)] {
        let res = ColorProfile::from_cicp(Cicp {
            color_primaries: cp,
            transfer_characteristics: tc,
            matrix_coefficients: 0,
            full_range: true,
        });
        assert!(
            matches!(res, Err(ImgError::UnsupportedFeature { .. })),
            "expected UnsupportedFeature for CICP ({cp}, {tc}), got {res:?}"
        );
    }

    // (d) Premultiplied subnormal alpha divides directly (`px[i] / a`) without `1.0 / a` overflow.
    let a = 1.0e-40_f32;
    assert!(a.is_subnormal() && (1.0 / a).is_infinite());
    let mut sub_img = make_rgba_f32(1, 1, &[[0.5 * a, 0.5 * a, 0.5 * a, a]]);
    sub_img.spec.color.alpha = AlphaMode::Premultiplied;
    sub_img.spec.color.icc_profile = Some(Arc::from(lin_bytes.as_slice()));
    let mut sub_px = vec![[0.5 * a, 0.5 * a, 0.5 * a, a]];
    apply_color_op_rgba_f32(
        &sub_img.spec,
        &mut sub_px,
        &ColorOp::ConvertIcc(Arc::from(srgb_bytes.as_slice())),
        &budget,
    )
    .unwrap();
    assert!(
        sub_px[0][0].is_finite() && sub_px[0][0] < 0.9 * a,
        "got {:?}",
        sub_px[0]
    );
    assert_eq!(sub_px[0][3], a);
}

#[test]
fn sequence_exact_budget_unknown_len_dng_reject_and_avif_guards() {
    // (a) Unknown-length StreamSource whose exact size equals max_bytes_read succeeds.
    let seq = ImageSequence::from_frames(vec![
        ImageFrame::new(make_solid_rgba8(4, 4, [255, 0, 0, 255])),
        ImageFrame::new(make_solid_rgba8(4, 4, [0, 255, 0, 255])),
    ])
    .unwrap();
    let gif = encode_frames(&seq, CodecFormat::Gif).unwrap();
    let exact = ResourceBudget {
        max_bytes_read: gif.len() as u64,
        ..ResourceBudget::default()
    };
    let (dec, snap) = decode_frames_source(&StreamSource::new(Cursor::new(gif.clone())), &exact)
        .expect("exact-budget unknown-length stream should succeed");
    assert_eq!(dec.frames.len(), 2);
    assert_eq!(snap.bytes_read, gif.len() as u64);

    let one_short = ResourceBudget {
        max_bytes_read: (gif.len() - 1) as u64,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_frames_source(&StreamSource::new(Cursor::new(gif)), &one_short),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        })
    ));

    // (b) decode_frames rejects DNG containers with UnsupportedFeature.
    let cfa_fmt = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: CfaPattern::Rggb,
        },
        SampleType::U16,
        BitDepth::B16,
        false,
    )
    .unwrap();
    let dng = encode_dng(
        &ImageSpec::new(8, 8, cfa_fmt).unwrap(),
        &[0x20u8; 8 * 8 * 2],
    )
    .unwrap();
    assert!(matches!(
        decode_frames(&dng, &ResourceBudget::default()),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // (c) encode_avif_with_gain_map validates gm.iso_21496 via parse_iso_21496_1.
    let img = make_solid_rgba8(8, 4, [40, 80, 120, 255]);
    let bad_gm = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from([0x12u8, 0x00, 0x0A, 0x00]),
        width: Some(8),
        height: Some(4),
        iso_21496: Some(Arc::from([0x00u8, 0x01, 0x00, 0x01])),
        xmp: None,
        primary_xmp: None,
        av1c: None,
    };
    let opts = AvifEncodeOptions {
        speed: 10,
        ..AvifEncodeOptions::default()
    };
    assert!(matches!(
        encode_avif_with_gain_map(&img.spec, &img.data, opts, Some(&bad_gm)),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // (d) AVIF with `irot` + stale non-1 EXIF Orientation normalizes spec.orientation to Normal
    //     while preserving raw spec.exif (preventing double-rotation in auto_orient).
    let mut orient_img = make_solid_rgba8(8, 4, [40, 80, 120, 255]);
    orient_img.spec.orientation = Some(Orientation::Rotate90);
    let mut avif = encode_avif_with_options(&orient_img.spec, &orient_img.data, opts).unwrap();
    let dec_plain = decode_bytes(&avif).unwrap();
    assert_eq!(dec_plain.orientation(), Some(Orientation::Rotate90));
    let pixi_pos = avif
        .windows(4)
        .position(|w| w == b"pixi")
        .expect("AVIF encoder emits pixi property box");
    avif[pixi_pos..pixi_pos + 4].copy_from_slice(b"irot");
    avif[pixi_pos + 4] = 1; // 90 deg CCW
    let dec_irot = decode_bytes(&avif).expect("decode AVIF with irot + EXIF");
    assert_eq!((dec_irot.spec.width, dec_irot.spec.height), (4, 8));
    assert_eq!(dec_irot.orientation(), Some(Orientation::Normal));
    assert_eq!(
        parse_exif_orientation(dec_irot.exif().expect("raw EXIF preserved"), 64),
        Some(Orientation::Rotate90)
    );
}

#[test]
fn m8_facade_avis_unci_and_tiff_frames_smoke() {
    let ctx = ImgContext::default_context().unwrap();
    let opts = AvifEncodeOptions {
        quality: 90.0,
        alpha_quality: 90.0,
        speed: 10,
        bit_depth: AvifBitDepth::Eight,
    };
    let seq = ImageSequence::from_frames(vec![
        ImageFrame::new(make_solid_rgba8(8, 8, [220, 20, 20, 255])).with_delay_ms(40),
        ImageFrame::new(make_solid_rgba8(8, 8, [20, 200, 40, 128])).with_delay_ms(80),
    ])
    .unwrap()
    .with_loop_count(LoopCount::Finite(2));

    let avis = libimg::encode_avif_frames_with_options(&seq, opts).unwrap();
    let rep = probe(&avis).unwrap();
    assert_eq!(rep.frames, 2);
    let dec = ctx.decode_frames(&avis).unwrap();
    assert_eq!(dec.frames.len(), 2);
    assert_eq!(dec.loop_count, LoopCount::Finite(2));
    assert_eq!(
        libimg::decode_avif_frames(&avis, &ResourceBudget::default())
            .unwrap()
            .frames
            .len(),
        2
    );
    let (dec_stream, _) = ctx
        .decode_frames_source(&StreamSource::new(Cursor::new(avis.clone())))
        .unwrap();
    assert_eq!(dec_stream.frames.len(), 2);
    assert_eq!(decode_bytes(&avis).unwrap().spec.frame_count, 2);
    let one = ImageSequence::from_frames(vec![seq.frames[0].clone()]).unwrap();
    assert_eq!(
        libimg::encode_avif_frames(&one).unwrap(),
        ctx.encode_frames(&one, CodecFormat::Avif).unwrap()
    );

    // `unif` `unci` (uncC v1 `rgb3`) routes through `ImgContext::decode_bytes` and `probe`.
    let bx = |tag: &[u8; 4], body: &[u8]| -> Vec<u8> {
        let mut v = ((8 + body.len()) as u32).to_be_bytes().to_vec();
        v.extend_from_slice(tag);
        v.extend_from_slice(body);
        v
    };
    let fbx = |tag: &[u8; 4], ver: u8, body: &[u8]| -> Vec<u8> {
        let mut v = vec![ver, 0, 0, 0];
        v.extend_from_slice(body);
        bx(tag, &v)
    };
    let infe = fbx(b"infe", 2, b"\x00\x01\x00\x00unci\0");
    let iinf = fbx(b"iinf", 0, &[&[0u8, 1][..], &infe].concat());
    let iloc = fbx(
        b"iloc",
        1,
        &[
            0x44, 0x00, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 3,
        ],
    );
    let ipco = bx(
        b"ipco",
        &[
            fbx(b"ispe", 0, &[0, 0, 0, 1, 0, 0, 0, 1]),
            fbx(b"uncC", 1, b"rgb3"),
        ]
        .concat(),
    );
    let ipma = fbx(b"ipma", 0, &[0, 0, 0, 1, 0, 1, 2, 1, 0x82]);
    let meta = fbx(
        b"meta",
        0,
        &[
            fbx(b"pitm", 0, &[0, 1]),
            iinf,
            iloc,
            bx(b"iprp", &[ipco, ipma].concat()),
            bx(b"idat", &[9, 8, 7]),
        ]
        .concat(),
    );
    let unci = [bx(b"ftyp", b"unif\0\0\0\0"), meta].concat();
    assert_eq!(probe(&unci).unwrap().width, Some(1));
    let dec_unci = ctx.decode_bytes(&unci).unwrap();
    assert_eq!(dec_unci.spec.format, PixelFormat::RGB8);
    assert_eq!(dec_unci.data, [9, 8, 7]);

    // Multi-page TIFF facade re-exports.
    let tiff_bytes = libimg::encode_tiff_frames(&seq).unwrap();
    let tiff_seq = libimg::decode_tiff_frames(&tiff_bytes, &ResourceBudget::default()).unwrap();
    assert_eq!(tiff_seq.frames.len(), 2);
    assert_eq!(tiff_seq.loop_count, LoopCount::ONCE);

    // Compressed TIFF facade re-exports (M9 2/3).
    let pages = [seq.frames[0].image.clone(), seq.frames[1].image.clone()];
    for compression in [
        libimg::TiffCompression::Uncompressed,
        libimg::TiffCompression::Lzw,
        libimg::TiffCompression::Deflate,
        libimg::TiffCompression::PackBits,
    ] {
        let tiff_opts = libimg::TiffEncodeOptions { compression };
        let single =
            libimg::encode_tiff_with_options(&pages[0].spec, &pages[0].data, tiff_opts).unwrap();
        assert_eq!(decode_bytes(&single).unwrap().data, pages[0].data);
        let by_pages = libimg::encode_tiff_pages_with_options(&pages, tiff_opts).unwrap();
        let by_frames = libimg::encode_tiff_frames_with_options(&seq, tiff_opts).unwrap();
        assert_eq!(by_pages, by_frames);
        let rt = ctx.decode_frames(&by_frames).unwrap();
        assert_eq!(rt.frames.len(), 2);
        assert_eq!(rt.frames[0].image.data, pages[0].data);
        assert_eq!(rt.frames[1].image.data, pages[1].data);
    }
}
