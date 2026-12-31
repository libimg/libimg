#![forbid(unsafe_code)]
#![cfg(all(
    not(target_arch = "wasm32"),
    feature = "jpeg",
    feature = "ico",
    feature = "png"
))]

//! Behavioral contract tests for `libimg-codec` (`jpeg_codec::decode::scaled`
//! progressive shrink-on-load, `ico_codec` 8/16-bit PNG normalization & errors).

use libimg_codec::ico_codec::{
    IcoEntryInput, IcoPayloadFormat, decode_ico, decode_ico_entries, encode_ico, encode_ico_entries,
};
use libimg_codec::jpeg_codec::{
    JpegProgressiveOptions, JpegScale, JpegScaledDecodeOptions, decode_jpeg_scaled,
    decode_jpeg_scaled_with_simd, encode_jpeg_progressive,
};
use libimg_codec::png_codec::encode_png;
use libimg_core::{BitDepth, ChannelLayout, ImageSpec, PixelFormat, ResourceBudget, SampleType};

fn wrap_png_in_ico(w: u8, h: u8, png: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + 16 + png.len());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // ICO type
    out.extend_from_slice(&1u16.to_le_bytes()); // count
    out.extend_from_slice(&[w, h, 0, 0]);
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&32u16.to_le_bytes()); // bpp
    out.extend_from_slice(&(png.len() as u32).to_le_bytes());
    out.extend_from_slice(&22u32.to_le_bytes());
    out.extend_from_slice(png);
    out
}

#[test]
fn jpeg_progressive_scaled_decode_all_scales_and_layouts() {
    let budget = ResourceBudget::default();
    assert_eq!(JpegScale::Full.block_size(), 8);
    assert_eq!(JpegScale::Half.block_size(), 4);
    assert_eq!(JpegScale::Quarter.block_size(), 2);
    assert_eq!(JpegScale::Eighth.block_size(), 1);
    assert!(JpegScale::from_denominator(3).is_err());

    // Progressive RGB8 (odd dims 37x29) and Gray8 (33x19) across all 4 scales.
    for (w, h, fmt) in [
        (37u32, 29u32, PixelFormat::RGB8),
        (33, 19, PixelFormat::GRAY8),
    ] {
        let spec = ImageSpec::new(w, h, fmt).unwrap();
        let ch = usize::from(fmt.channel_count());
        let mut data = vec![0u8; (w * h) as usize * ch];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize * ch;
                for c in 0..ch {
                    data[i + c] = ((x * 5 + y * 7 + (c as u32) * 40) % 256) as u8;
                }
            }
        }
        let prog =
            encode_jpeg_progressive(&spec, &data, JpegProgressiveOptions::default()).unwrap();
        for scale in [
            JpegScale::Full,
            JpegScale::Half,
            JpegScale::Quarter,
            JpegScale::Eighth,
        ] {
            let opts = JpegScaledDecodeOptions {
                scale,
                apply_orientation: true,
            };
            let dec = decode_jpeg_scaled(&prog, opts, &budget).unwrap();
            let dec_s = decode_jpeg_scaled_with_simd(&prog, opts, &budget, true).unwrap();
            assert_eq!((dec.spec.width, dec.spec.height), scale.scaled_dims(w, h));
            assert_eq!(dec.data, dec_s.data);
        }
    }
}

#[test]
fn ico_normalizes_u8_and_u16_png_payloads_and_rejects_invalid() {
    let budget = ResourceBudget::default();
    let ga16 = PixelFormat::new(
        ChannelLayout::GrayAlpha,
        SampleType::U16,
        BitDepth::B16,
        false,
    )
    .unwrap();
    let rgb16 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap();
    let g16 = PixelFormat::GRAY16;
    let rgba16 = PixelFormat::RGBA16;

    let cases: Vec<(PixelFormat, Vec<u8>, [u8; 4])> = vec![
        (PixelFormat::GRAY8, vec![120], [120, 120, 120, 255]),
        (PixelFormat::RGB8, vec![10, 20, 30], [10, 20, 30, 255]),
        (g16, u16::MAX.to_ne_bytes().to_vec(), [255, 255, 255, 255]),
        (
            ga16,
            [u16::MAX.to_ne_bytes(), 0u16.to_ne_bytes()].concat(),
            [255, 255, 255, 0],
        ),
        (
            rgb16,
            [
                u16::MAX.to_ne_bytes(),
                0u16.to_ne_bytes(),
                0x8080u16.to_ne_bytes(),
            ]
            .concat(),
            [255, 0, 128, 255],
        ),
        (
            rgba16,
            [
                0u16.to_ne_bytes(),
                u16::MAX.to_ne_bytes(),
                0u16.to_ne_bytes(),
                0x8080u16.to_ne_bytes(),
            ]
            .concat(),
            [0, 255, 0, 128],
        ),
    ];
    for (fmt, px, want) in cases {
        let spec = ImageSpec::new(1, 1, fmt).unwrap();
        let png = encode_png(&spec, &px).unwrap();
        let ico = wrap_png_in_ico(1, 1, &png);
        let dec = decode_ico(&ico, &budget).unwrap();
        assert_eq!(dec.spec.format, PixelFormat::RGBA8);
        assert_eq!(dec.data.as_slice(), &want, "fmt={fmt:?}");
        let entries = decode_ico_entries(&ico, &budget).unwrap();
        assert_eq!(entries.len(), 1);
    }

    // Empty entries, >256 dim, unsupported format, and 256x256 (encoded as 0x0) roundtrip.
    assert!(encode_ico_entries(&[]).is_err());
    let big = ImageSpec::new(257, 1, PixelFormat::RGBA8).unwrap();
    let big_px = vec![0u8; 257 * 4];
    assert!(encode_ico(&big, &big_px).is_err());
    let bad_spec = ImageSpec::new(1, 1, PixelFormat::RGBA16).unwrap();
    assert!(
        encode_ico_entries(&[IcoEntryInput {
            spec: &bad_spec,
            data: &[0; 8],
            payload: IcoPayloadFormat::Png,
        }])
        .is_err()
    );
    let s1 = ImageSpec::new(1, 1, PixelFormat::RGBA8).unwrap();
    let ok_ico = encode_ico_entries(&[IcoEntryInput {
        spec: &s1,
        data: &[1, 2, 3, 255],
        payload: IcoPayloadFormat::Png,
    }])
    .unwrap();
    assert_eq!(
        decode_ico(&ok_ico, &budget).unwrap().data,
        vec![1, 2, 3, 255]
    );
    // Truncated / malformed ICO payloads.
    assert!(decode_ico(&wrap_png_in_ico(1, 1, b"not-png-or-dib"), &budget).is_err());
}
