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

#[test]
fn exr_direct_reader_handles_windows_mixed_types_gray_multilayer_and_subsampling() {
    use exr::prelude::{ImageAttributes, IntegerBounds, SmallVec, Vec2, f16 as ExrF16};
    use libimg_codec::PreflightedBytes;

    let budget = ResourceBudget::default();
    let px_at = |img: &DecodedImage, x: usize, y: usize| -> [f32; 4] {
        let base = (y * img.spec.width as usize + x) * 16;
        [
            f32::from_ne_bytes(img.data[base..base + 4].try_into().unwrap()),
            f32::from_ne_bytes(img.data[base + 4..base + 8].try_into().unwrap()),
            f32::from_ne_bytes(img.data[base + 8..base + 12].try_into().unwrap()),
            f32::from_ne_bytes(img.data[base + 12..base + 16].try_into().unwrap()),
        ]
    };

    // 1. Offset & clipped data_window with non-zero display_window origin (tiled + mixed types).
    // display_window: origin (10, 20), size 4x4 -> covers [10..14) x [20..24).
    // data_window:    origin (8, 19),  size 5x4 -> covers [8..13) x [19..23).
    // Overlap in display coords: x in 0..3 (src 2..5), y in 0..3 (src 1..4).
    let (dw, dh) = (5usize, 4usize);
    let mut r_f16 = Vec::with_capacity(dw * dh);
    let mut g_f32 = Vec::with_capacity(dw * dh);
    let mut b_u32 = Vec::with_capacity(dw * dh);
    let mut a_f16 = Vec::with_capacity(dw * dh);
    for sy in 0..dh {
        for sx in 0..dw {
            r_f16.push(ExrF16::from_f32((sx as f32) + 0.5));
            g_f32.push(-((sy as f32) + 1.25));
            b_u32.push((sy * 10 + sx) as u32);
            a_f16.push(ExrF16::from_f32(0.25));
        }
    }
    let mixed_channels = AnyChannels::sort(SmallVec::from_vec(vec![
        AnyChannel::new("R", FlatSamples::F16(r_f16.clone())),
        AnyChannel::new("G", FlatSamples::F32(g_f32.clone())),
        AnyChannel::new("B", FlatSamples::U32(b_u32.clone())),
        AnyChannel::new("A", FlatSamples::F16(a_f16.clone())),
    ]));
    let mut layer_attrs = LayerAttributes::named("mixed");
    layer_attrs.layer_position = Vec2(8, 19);
    let layer = Layer::new(
        (dw, dh),
        layer_attrs,
        Encoding::FAST_LOSSLESS,
        mixed_channels,
    );
    let img_attrs = ImageAttributes::new(IntegerBounds::new((10, 20), (4, 4)));
    let mut buf = Vec::new();
    Image::empty(img_attrs.clone())
        .with_layer(layer)
        .write()
        .to_buffered(Cursor::new(&mut buf))
        .unwrap();

    let dec = decode_exr(&buf, &budget).unwrap();
    assert_eq!((dec.spec.width, dec.spec.height), (4, 4));
    for dy in 0..4usize {
        for dx in 0..4usize {
            let got = px_at(&dec, dx, dy);
            if dx < 3 && dy < 3 {
                let (sx, sy) = (dx + 2, dy + 1);
                let idx = sy * dw + sx;
                assert_eq!(
                    got,
                    [
                        r_f16[idx].to_f32(),
                        g_f32[idx],
                        b_u32[idx] as f32,
                        a_f16[idx].to_f32(),
                    ],
                    "mismatch at ({dx}, {dy})"
                );
            } else {
                assert_eq!(got, [0.0, 0.0, 0.0, 0.0], "outside pixel at ({dx}, {dy})");
            }
        }
    }

    // `PreflightedBytes::check` + `decode_format` matches standalone `decode_exr` bit-for-bit,
    // and rejects a mismatched format.
    let checked = PreflightedBytes::check(&buf, &budget).unwrap();
    assert_eq!(checked.report().container, ContainerKind::OpenExr);
    let via_token = checked.decode_format(CodecFormat::Exr).unwrap();
    assert_eq!(via_token.data, dec.data);
    let (auto_fmt, via_auto) = decode_auto(&buf, &budget).unwrap();
    assert_eq!(auto_fmt, CodecFormat::Exr);
    assert_eq!(via_auto.data, dec.data);
    let checked_mismatch = PreflightedBytes::check(&buf, &budget).unwrap();
    assert!(checked_mismatch.decode_format(CodecFormat::Png).is_err());

    // 2. Completely disjoint data_window -> all-zero RGBA_F32 without error
    //    (both uncompressed and compressed, exercising the 0-chunk decompressor path).
    for encoding in [Encoding::UNCOMPRESSED, Encoding::FAST_LOSSLESS] {
        let mut far_attrs = LayerAttributes::named("far");
        far_attrs.layer_position = Vec2(100, 200);
        let far_channels = AnyChannels::sort(SmallVec::from_vec(vec![
            AnyChannel::new("R", FlatSamples::F32(vec![9.0; 4])),
            AnyChannel::new("G", FlatSamples::F32(vec![9.0; 4])),
            AnyChannel::new("B", FlatSamples::F32(vec![9.0; 4])),
        ]));
        let mut far_buf = Vec::new();
        Image::empty(img_attrs.clone())
            .with_layer(Layer::new((2, 2), far_attrs, encoding, far_channels))
            .write()
            .to_buffered(Cursor::new(&mut far_buf))
            .unwrap();
        let far_dec = decode_exr(&far_buf, &budget).unwrap();
        assert!(far_dec.data.iter().all(|&b| b == 0));
    }

    // 3. F16 RGB (no alpha) preserving NaN, +/-Inf, -0.0, negative, and >1.0 with opaque 1.0 alpha.
    let f16_r = vec![
        ExrF16::NAN,
        ExrF16::INFINITY,
        ExrF16::NEG_ZERO,
        ExrF16::from_f32(16.5),
    ];
    let f16_g = vec![
        ExrF16::NEG_INFINITY,
        ExrF16::from_f32(-2.5),
        ExrF16::ZERO,
        ExrF16::from_f32(0.5),
    ];
    let f16_b = vec![
        ExrF16::from_f32(1.0),
        ExrF16::from_f32(3.0),
        ExrF16::from_f32(-0.25),
        ExrF16::from_f32(64.0),
    ];
    let f16_ch = AnyChannels::sort(SmallVec::from_vec(vec![
        AnyChannel::new("R", FlatSamples::F16(f16_r.clone())),
        AnyChannel::new("G", FlatSamples::F16(f16_g.clone())),
        AnyChannel::new("B", FlatSamples::F16(f16_b.clone())),
    ]));
    let mut f16_buf = Vec::new();
    Image::from_layer(Layer::new(
        (2, 2),
        LayerAttributes::named("rgb16"),
        Encoding::FAST_LOSSLESS,
        f16_ch,
    ))
    .write()
    .to_buffered(Cursor::new(&mut f16_buf))
    .unwrap();
    let f16_dec = decode_exr(&f16_buf, &budget).unwrap();
    assert!(px_at(&f16_dec, 0, 0)[0].is_nan());
    assert_eq!(px_at(&f16_dec, 0, 0)[1], f32::NEG_INFINITY);
    assert_eq!(px_at(&f16_dec, 0, 0)[3], 1.0);
    assert_eq!(px_at(&f16_dec, 1, 0), [f32::INFINITY, -2.5, 3.0, 1.0]);
    assert_eq!(px_at(&f16_dec, 0, 1)[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(px_at(&f16_dec, 1, 1), [16.5, 0.5, 64.0, 1.0]);

    // 4. Grayscale (Y: f16, f32, u32) and single non-Y channel (Z), plus multi-layer [N,Z] -> [Y].
    for (name, samples, expected) in [
        (
            "Y",
            FlatSamples::F16(vec![ExrF16::from_f32(2.5), ExrF16::from_f32(-0.5)]),
            [2.5, -0.5],
        ),
        ("Y", FlatSamples::F32(vec![7.25, 0.125]), [7.25, 0.125]),
        ("Y", FlatSamples::U32(vec![0, 42]), [0.0, 42.0]),
        ("Z", FlatSamples::F32(vec![3.5, 9.0]), [3.5, 9.0]),
    ] {
        let ch = AnyChannels::sort(SmallVec::from_vec(vec![AnyChannel::new(name, samples)]));
        let mut gbuf = Vec::new();
        Image::from_layer(Layer::new(
            (2, 1),
            LayerAttributes::named("gray"),
            Encoding::UNCOMPRESSED,
            ch,
        ))
        .write()
        .to_buffered(Cursor::new(&mut gbuf))
        .unwrap();
        let gdec = decode_exr(&gbuf, &budget).unwrap();
        assert_eq!(
            px_at(&gdec, 0, 0),
            [expected[0], expected[0], expected[0], 1.0]
        );
        assert_eq!(
            px_at(&gdec, 1, 0),
            [expected[1], expected[1], expected[1], 1.0]
        );
    }

    // Multi-channel single layer [N, Y, Z] selects Y at a non-zero channel byte offset.
    let nyz_layer = Layer::new(
        (2, 1),
        LayerAttributes::named("luma"),
        Encoding::UNCOMPRESSED,
        AnyChannels::sort(SmallVec::from_vec(vec![
            AnyChannel::new("N", FlatSamples::F16(vec![ExrF16::from_f32(99.0); 2])),
            AnyChannel::new("Y", FlatSamples::F32(vec![1.5, 4.5])),
            AnyChannel::new("Z", FlatSamples::U32(vec![88, 77])),
        ])),
    );
    let mut nyz_buf = Vec::new();
    Image::from_layer(nyz_layer)
        .write()
        .to_buffered(Cursor::new(&mut nyz_buf))
        .unwrap();
    let nyz_dec = decode_exr(&nyz_buf, &budget).unwrap();
    assert_eq!(px_at(&nyz_dec, 0, 0), [1.5, 1.5, 1.5, 1.0]);
    assert_eq!(px_at(&nyz_dec, 1, 0), [4.5, 4.5, 4.5, 1.0]);

    // Multipart EXR skips non-RGB/non-Y [N, Z] part and selects the [Y] layer.
    let skip_layer = Layer::new(
        (2, 1),
        LayerAttributes::named("aux"),
        Encoding::UNCOMPRESSED,
        AnyChannels::sort(SmallVec::from_vec(vec![
            AnyChannel::new("N", FlatSamples::F32(vec![99.0, 99.0])),
            AnyChannel::new("Z", FlatSamples::F32(vec![88.0, 88.0])),
        ])),
    );
    let y_layer = Layer::new(
        (2, 1),
        LayerAttributes::named("luma"),
        Encoding::UNCOMPRESSED,
        AnyChannels::sort(SmallVec::from_vec(vec![AnyChannel::new(
            "Y",
            FlatSamples::F32(vec![1.5, 4.5]),
        )])),
    );
    let mut multi_buf = Vec::new();
    Image::empty(ImageAttributes::new(IntegerBounds::from_dimensions((2, 1))))
        .with_layer(skip_layer)
        .with_layer(y_layer)
        .write()
        .to_buffered(Cursor::new(&mut multi_buf))
        .unwrap();
    let multi_dec = decode_exr(&multi_buf, &budget).unwrap();
    assert_eq!(px_at(&multi_dec, 0, 0), [1.5, 1.5, 1.5, 1.0]);
    assert_eq!(px_at(&multi_dec, 1, 0), [4.5, 4.5, 4.5, 1.0]);

    // 5. Subsampled channel header (sampling = (2, 2), patched in raw chlist) is rejected cleanly.
    let mut sub_buf = Vec::new();
    Image::from_layer(Layer::new(
        (2, 2),
        LayerAttributes::named("sub"),
        Encoding::UNCOMPRESSED,
        AnyChannels::sort(SmallVec::from_vec(vec![AnyChannel::new(
            "Y",
            FlatSamples::F32(vec![1.0; 4]),
        )])),
    ))
    .write()
    .non_parallel()
    .to_buffered(Cursor::new(&mut sub_buf))
    .unwrap();
    let needle = b"channels\0chlist\0";
    let ch_pos = sub_buf
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("chlist attribute present");
    // Layout after `channels\0chlist\0`: u32 attr_size (4), "Y\0" (2), i32 type (4),
    // u8 pLinear + 3 reserved (4), i32 xSampling (4), i32 ySampling (4).
    let samp_off = ch_pos + needle.len() + 4 + 2 + 4 + 4;
    assert_eq!(&sub_buf[samp_off..samp_off + 8], &[1, 0, 0, 0, 1, 0, 0, 0]);
    sub_buf[samp_off..samp_off + 4].copy_from_slice(&2i32.to_le_bytes());
    sub_buf[samp_off + 4..samp_off + 8].copy_from_slice(&2i32.to_le_bytes());
    let sub_err = decode_exr(&sub_buf, &budget).unwrap_err();
    assert!(
        matches!(sub_err, ImgError::UnsupportedFeature { .. }),
        "expected UnsupportedFeature for subsampled EXR, got {sub_err:?}"
    );
}
