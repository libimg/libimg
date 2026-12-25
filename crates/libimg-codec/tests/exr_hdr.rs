#![cfg(feature = "exr")]
#![forbid(unsafe_code)]

use std::io::Cursor;

use exr::prelude::{
    AnyChannel, AnyChannels, Compression, Encoding, FlatSamples, Image, Layer, LayerAttributes,
    Text, WritableImage,
};
use image::ImageDecoder as _;
use image::ImageEncoder as _;
use libimg_codec::preflight::check_container_preflight;
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, decode_auto, decode_exr, encode_exr, encode_format,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, PixelFormat, ResourceBudget, SampleType, SeekTier, TransferFn,
};

fn make_f32_image(width: u32, height: u32, layout: ChannelLayout) -> DecodedImage {
    let ch = layout.channel_count() as usize;
    let mut data = Vec::with_capacity((width as usize) * (height as usize) * ch * 4);
    for y in 0..height {
        for x in 0..width {
            for c in 0..ch {
                // Deliberately include HDR > 1.0 and < 0.0 values to prove zero clamping.
                let v = ((x as f32) * 0.75 - (y as f32) * 0.4 + (c as f32) * 1.5) - 0.5;
                data.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let fmt = PixelFormat::new(layout, SampleType::F32, BitDepth::B32, false).unwrap();
    let mut spec = ImageSpec::new(width, height, fmt).unwrap();
    spec.color.transfer = TransferFn::Linear;
    spec.color.alpha = if layout.has_alpha() {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn f32_samples(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|q| f32::from_ne_bytes([q[0], q[1], q[2], q[3]]))
        .collect()
}

#[test]
fn exr_roundtrip_f32_f16_hdr_unclamped_and_gray() {
    let budget = ResourceBudget::default();

    // 1. RGBA F32 exact roundtrip (with HDR values > 1.0 and < 0.0).
    let rgba = make_f32_image(15, 11, ChannelLayout::Rgba);
    let encoded_rgba = encode_exr(&rgba.spec, &rgba.data).unwrap();
    let report = check_container_preflight(&encoded_rgba, &budget).unwrap();
    assert_eq!(report.container, ContainerKind::OpenExr);
    assert_eq!(report.width, Some(15));
    assert_eq!(report.height, Some(11));

    let (fmt, decoded_rgba) = decode_auto(&encoded_rgba, &budget).unwrap();
    assert_eq!(fmt, CodecFormat::Exr);
    assert_eq!(decoded_rgba.spec.format, PixelFormat::RGBA_F32);
    assert_eq!(decoded_rgba.spec.color.alpha, AlphaMode::Straight);
    assert_eq!(decoded_rgba.capabilities.seek_tier, SeekTier::TierBStrip1D);
    assert_eq!(decoded_rgba.data, rgba.data);

    let via_dispatch = encode_format(&rgba, CodecFormat::Exr).unwrap();
    assert_eq!(decode_exr(&via_dispatch, &budget).unwrap().data, rgba.data);

    // 2. RGB F32 promotes alpha to 1.0 and preserves HDR RGB values.
    let rgb = make_f32_image(11, 9, ChannelLayout::Rgb);
    let encoded_rgb = encode_exr(&rgb.spec, &rgb.data).unwrap();
    let decoded_rgb = decode_exr(&encoded_rgb, &budget).unwrap();
    assert_eq!(decoded_rgb.spec.format, PixelFormat::RGBA_F32);
    assert_eq!(decoded_rgb.spec.color.alpha, AlphaMode::Opaque);
    let src_rgb = f32_samples(&rgb.data);
    let dst_rgba = f32_samples(&decoded_rgb.data);
    for (s, d) in src_rgb
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst_rgba.as_chunks::<4>().0)
    {
        assert_eq!(d[0], s[0]);
        assert_eq!(d[1], s[1]);
        assert_eq!(d[2], s[2]);
        assert_eq!(d[3], 1.0);
    }

    // 3. Gray F32 encodes Y channel and decodes to (Y, Y, Y, 1.0).
    let gray = make_f32_image(10, 7, ChannelLayout::Gray);
    let encoded_gray = encode_exr(&gray.spec, &gray.data).unwrap();
    let decoded_gray = decode_exr(&encoded_gray, &budget).unwrap();
    assert_eq!(decoded_gray.spec.color.alpha, AlphaMode::Opaque);
    let src_y = f32_samples(&gray.data);
    let dst_y = f32_samples(&decoded_gray.data);
    for (&y_val, px) in src_y.iter().zip(dst_y.as_chunks::<4>().0) {
        assert_eq!(px, &[y_val, y_val, y_val, 1.0]);
    }

    // 4. F16 RGB/RGBA/Gray encode and decode to RGBA_F32 accurately.
    for layout in [ChannelLayout::Gray, ChannelLayout::Rgb, ChannelLayout::Rgba] {
        let ch = layout.channel_count() as usize;
        let w = 8u32;
        let h = 6u32;
        let mut f16_bytes = Vec::with_capacity((w * h) as usize * ch * 2);
        let mut expected_f32 = Vec::with_capacity((w * h) as usize * 4);
        for idx in 0..(w * h) as usize {
            let mut px = [0.0f32; 4];
            px[3] = 1.0;
            for (c, slot) in px.iter_mut().enumerate().take(ch) {
                let hf = exr::prelude::f16::from_f32(((idx * 3 + c) as f32) * 0.25 - 1.0);
                f16_bytes.extend_from_slice(&hf.to_bits().to_ne_bytes());
                *slot = hf.to_f32();
            }
            if layout == ChannelLayout::Gray {
                px[1] = px[0];
                px[2] = px[0];
                px[3] = 1.0;
            }
            expected_f32.extend_from_slice(&px);
        }
        let fmt16 = PixelFormat::new(layout, SampleType::F16, BitDepth::B16, false).unwrap();
        let mut spec16 = ImageSpec::new(w, h, fmt16).unwrap();
        spec16.color = ColorInfo {
            alpha: if layout.has_alpha() {
                AlphaMode::Straight
            } else {
                AlphaMode::Opaque
            },
            ..ColorInfo::default()
        };
        let encoded16 = encode_exr(&spec16, &f16_bytes).unwrap();
        let decoded16 = decode_exr(&encoded16, &budget).unwrap();
        assert_eq!(f32_samples(&decoded16.data), expected_f32);
    }
}

#[test]
fn exr_differential_vs_image_crate_and_compression_preflight() {
    let budget = ResourceBudget::default();

    // 1. Differential vs image::codecs::openexr::OpenExrEncoder/Decoder on RGBA F32.
    let rgba = make_f32_image(21, 13, ChannelLayout::Rgba);
    let mut img_exr = Vec::new();
    image::codecs::openexr::OpenExrEncoder::new(Cursor::new(&mut img_exr))
        .write_image(&rgba.data, 21, 13, image::ExtendedColorType::Rgba32F)
        .unwrap();
    let ours = decode_exr(&img_exr, &budget).unwrap();
    assert_eq!(ours.data, rgba.data);

    let our_exr = encode_exr(&rgba.spec, &rgba.data).unwrap();
    let ref_dec = image::codecs::openexr::OpenExrDecoder::new(Cursor::new(&our_exr)).unwrap();
    let mut ref_buf = vec![0u8; ref_dec.total_bytes() as usize];
    ref_dec.read_image(&mut ref_buf).unwrap();
    assert_eq!(ref_buf, rgba.data);

    // 2. Test UNCOMPRESSED / RLE / ZIP1 / ZIP16 compression variants round-trip cleanly.
    let src_samples = f32_samples(&rgba.data);
    let mut r_ch = Vec::with_capacity(21 * 13);
    let mut g_ch = Vec::with_capacity(21 * 13);
    let mut b_ch = Vec::with_capacity(21 * 13);
    let mut a_ch = Vec::with_capacity(21 * 13);
    for q in src_samples.as_chunks::<4>().0 {
        r_ch.push(q[0]);
        g_ch.push(q[1]);
        b_ch.push(q[2]);
        a_ch.push(q[3]);
    }
    for encoding in [
        Encoding::UNCOMPRESSED,
        Encoding {
            compression: Compression::RLE,
            ..Encoding::FAST_LOSSLESS
        },
        Encoding::SMALL_LOSSLESS,
        Encoding::FAST_LOSSLESS,
    ] {
        let mut buf = Vec::new();
        let channels = AnyChannels::sort(
            [
                AnyChannel::new(Text::from("R"), FlatSamples::F32(r_ch.clone())),
                AnyChannel::new(Text::from("G"), FlatSamples::F32(g_ch.clone())),
                AnyChannel::new(Text::from("B"), FlatSamples::F32(b_ch.clone())),
                AnyChannel::new(Text::from("A"), FlatSamples::F32(a_ch.clone())),
            ]
            .into_iter()
            .collect(),
        );
        let layer = Layer::new((21, 13), LayerAttributes::named("main"), encoding, channels);
        Image::from_layer(layer)
            .write()
            .to_buffered(&mut Cursor::new(&mut buf))
            .unwrap();
        let dec = decode_exr(&buf, &budget).unwrap();
        assert_eq!(dec.data, rgba.data);
    }

    // 3. Budget rejection & truncated stream.
    let tight_w = ResourceBudget {
        max_width: 8,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_exr(&our_exr, &tight_w),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));

    let err = decode_exr(&our_exr[..32], &budget).unwrap_err();
    assert!(matches!(
        err,
        ImgError::MalformedContainer { .. } | ImgError::IoError { .. }
    ));

    // 4. Odd dimensions (1x1, 7x13, 63x65) + NaN/Inf/negative HDR roundtrip exact bit-for-bit.
    for (ow, oh) in [(1u32, 1u32), (7, 13), (63, 65)] {
        let mut odd_f32 = Vec::with_capacity((ow * oh) as usize * 16);
        for idx in 0..(ow * oh) as usize {
            let vals = match idx % 4 {
                0 => [f32::NAN, -3.25, 42.5, 1.0],
                1 => [f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.5],
                2 => [-0.0, 128.125, -100.5, 0.25],
                _ => [0.125 * (idx as f32), 2.5, -0.75, 1.0],
            };
            for v in vals {
                odd_f32.extend_from_slice(&v.to_ne_bytes());
            }
        }
        let odd_spec = ImageSpec::new(ow, oh, PixelFormat::RGBA_F32).unwrap();
        let encoded_odd = encode_exr(&odd_spec, &odd_f32).unwrap();
        let decoded_odd = decode_exr(&encoded_odd, &budget).unwrap();
        assert_eq!(decoded_odd.spec.width, ow);
        assert_eq!(decoded_odd.spec.height, oh);
        let in_bits: Vec<u32> = odd_f32
            .as_chunks::<4>()
            .0
            .iter()
            .map(|q| u32::from_ne_bytes([q[0], q[1], q[2], q[3]]))
            .collect();
        let out_bits: Vec<u32> = decoded_odd
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|q| u32::from_ne_bytes([q[0], q[1], q[2], q[3]]))
            .collect();
        for (i, (&a, &b)) in in_bits.iter().zip(out_bits.iter()).enumerate() {
            let fa = f32::from_bits(a);
            let fb = f32::from_bits(b);
            if fa.is_nan() {
                assert!(fb.is_nan(), "expected NaN at sample {i} for {ow}x{oh}");
            } else {
                assert_eq!(
                    a, b,
                    "bit mismatch at sample {i} for {ow}x{oh}: {fa} vs {fb}"
                );
            }
        }
    }
}
