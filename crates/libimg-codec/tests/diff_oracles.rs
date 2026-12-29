#![cfg(all(
    feature = "png",
    feature = "jpeg",
    feature = "pnm",
    feature = "qoi",
    feature = "tiff",
    feature = "webp",
    feature = "exr",
    feature = "gif",
    feature = "bmp",
    feature = "tga",
    feature = "hdr",
    feature = "ico",
    feature = "avif",
))]
#![forbid(unsafe_code)]

//! Pixel-level differential oracle suite comparing `libimg-codec` (`decode_*`,
//! `decode_auto`, `encode_*`, `encode_format`, and streaming/source paths)
//! against `image` 0.25, `zune-jpeg`, and optional host `magick` (ImageMagick 7)
//! and `ffmpeg` binaries when present on `$PATH`.
//!
//! Note: `ImgContext::decode_source` lives in the `libimg` facade crate; inside
//! `libimg-codec` we verify `check_source_preflight` + non-seekable chunked
//! `StreamSource` drain, `open_stream_decoder`, and `open_seekable_stream_decoder`.

mod common;

use std::collections::BTreeSet;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use common::{
    VP8_LOSSY_17X13, VP8X_ALPH_13X11, assert_chunked_source_parity, assert_row_stream_parity,
    assert_seekable_stream_parity, extract_webp_chunk, make_webp_container, riff_chunk,
};
use exr::prelude::{
    AnyChannel, AnyChannels, Compression, Encoding, FlatSamples, Image as ExrImage, Layer,
    LayerAttributes, Text, WritableImage, f16 as ExrF16,
};
use image::{
    AnimationDecoder as _, DynamicImage, ExtendedColorType, ImageEncoder as _, ImageFormat,
    ImageReader, Rgb,
};
use libimg_codec::{
    AvifBitDepth, AvifEncodeOptions, CodecFormat, DecodedImage, GifDisposal, GifFrameInput,
    IcoEntryInput, IcoPayloadFormat, decode_auto, decode_avif, decode_bmp, decode_exr, decode_gif,
    decode_gif_frames, decode_hdr, decode_ico, decode_jpeg, decode_png, decode_pnm, decode_qoi,
    decode_tga, decode_tiff, decode_webp, decode_webp_frames, encode_avif_with_options, encode_bmp,
    encode_exr, encode_format, encode_gif, encode_gif_frames, encode_hdr, encode_ico,
    encode_ico_entries, encode_pam, encode_png, encode_pnm, encode_qoi, encode_tga, encode_tiff,
    encode_webp,
};
use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, DecodeCapabilities, ImageSpec, PixelFormat, ResourceBudget,
    SampleType, TransferFn,
};
use libimg_test::containers::{
    JpegMode, JpegSubsampling, PngEncodeOptions, encode_jpeg_synthetic, encode_png_custom,
};
use libimg_test::generators::SplitMix64;
use tiff::encoder::colortype;
use tiff::encoder::{Compression as TiffCompression, DeflateLevel, Predictor, TiffEncoder};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder as ZuneJpegDecoder;

fn make_spec(w: u32, h: u32, layout: ChannelLayout, st: SampleType, bd: BitDepth) -> ImageSpec {
    let fmt = PixelFormat::new(layout, st, bd, false).unwrap();
    let mut spec = ImageSpec::new(w, h, fmt).unwrap();
    spec.color.alpha = if layout.has_alpha() {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    if st.is_float() {
        spec.color.transfer = TransferFn::Linear;
        spec.color.cicp = None;
    }
    spec
}

fn synth_u8(w: u32, h: u32, layout: ChannelLayout, seed: u64) -> DecodedImage {
    let mut rng = SplitMix64::new(seed);
    let n = (w as usize) * (h as usize) * usize::from(layout.channel_count());
    let data: Vec<u8> = (0..n).map(|_| rng.next_u8()).collect();
    DecodedImage::new(
        make_spec(w, h, layout, SampleType::U8, BitDepth::B8),
        DecodeCapabilities::default(),
        data,
    )
    .unwrap()
}

fn synth_u16(w: u32, h: u32, layout: ChannelLayout, seed: u64) -> DecodedImage {
    let mut rng = SplitMix64::new(seed);
    let n = (w as usize) * (h as usize) * usize::from(layout.channel_count());
    let mut data = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let v = (rng.next_u32() & 0xFFFF) as u16;
        data.extend_from_slice(&v.to_ne_bytes());
    }
    DecodedImage::new(
        make_spec(w, h, layout, SampleType::U16, BitDepth::B16),
        DecodeCapabilities::default(),
        data,
    )
    .unwrap()
}

fn synth_smooth_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            let r = (20.0 + 210.0 * fx).round() as u8;
            let g = (30.0 + 195.0 * fy).round() as u8;
            let b = (40.0 + 180.0 * (0.5 * (fx + (1.0 - fy)))).round() as u8;
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

fn synth_smooth_gray(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w as usize) * (h as usize));
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            out.push((16.0 + 220.0 * (0.6 * fx + 0.4 * fy)).round() as u8);
        }
    }
    out
}

fn u8_diff_stats(a: &[u8], b: &[u8], label: &str) -> (u8, f64) {
    assert_eq!(a.len(), b.len(), "{label}: byte length mismatch");
    let mut max_d = 0u8;
    let mut sum = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x.abs_diff(y);
        max_d = max_d.max(d);
        sum += u64::from(d);
    }
    let mean = if a.is_empty() {
        0.0
    } else {
        sum as f64 / a.len() as f64
    };
    (max_d, mean)
}

fn assert_u8_close(a: &[u8], b: &[u8], max_tol: u8, mean_tol: f64, label: &str) {
    let (max_d, mean_d) = u8_diff_stats(a, b, label);
    assert!(
        max_d <= max_tol && mean_d <= mean_tol,
        "{label}: max_abs={max_d} (tol {max_tol}), mean_abs={mean_d:.3} (tol {mean_tol:.3})"
    );
}

fn assert_f32_eq_or_nan(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: f32 length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
        } else {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{label}[{i}]: got {a} ({:#x}), expected {e} ({:#x})",
                a.to_bits(),
                e.to_bits()
            );
        }
    }
}

fn assert_decoded_matches_dynamic(dec: &DecodedImage, img: &DynamicImage, label: &str) {
    assert_eq!(
        (dec.width(), dec.height()),
        (img.width(), img.height()),
        "{label}: dims mismatch"
    );
    match (dec.sample_type(), dec.channel_layout()) {
        (SampleType::U8, ChannelLayout::Gray) => {
            assert_eq!(dec.data, img.to_luma8().into_raw(), "{label}: gray8");
        }
        (SampleType::U8, ChannelLayout::GrayAlpha) => {
            assert_eq!(dec.data, img.to_luma_alpha8().into_raw(), "{label}: ga8");
        }
        (SampleType::U8, ChannelLayout::Rgb) => {
            assert_eq!(dec.data, img.to_rgb8().into_raw(), "{label}: rgb8");
        }
        (SampleType::U8, ChannelLayout::Rgba) => {
            assert_eq!(dec.data, img.to_rgba8().into_raw(), "{label}: rgba8");
        }
        (SampleType::U16, ChannelLayout::Gray) => {
            assert_eq!(
                dec.samples_u16().unwrap(),
                img.to_luma16().into_raw(),
                "{label}: gray16"
            );
        }
        (SampleType::U16, ChannelLayout::GrayAlpha) => {
            assert_eq!(
                dec.samples_u16().unwrap(),
                img.to_luma_alpha16().into_raw(),
                "{label}: ga16"
            );
        }
        (SampleType::U16, ChannelLayout::Rgb) => {
            assert_eq!(
                dec.samples_u16().unwrap(),
                img.to_rgb16().into_raw(),
                "{label}: rgb16"
            );
        }
        (SampleType::U16, ChannelLayout::Rgba) => {
            assert_eq!(
                dec.samples_u16().unwrap(),
                img.to_rgba16().into_raw(),
                "{label}: rgba16"
            );
        }
        (SampleType::F32, ChannelLayout::Rgb) => {
            assert_f32_eq_or_nan(&dec.samples_f32().unwrap(), &img.to_rgb32f(), label);
        }
        (SampleType::F32, ChannelLayout::Rgba) => {
            assert_f32_eq_or_nan(&dec.samples_f32().unwrap(), &img.to_rgba32f(), label);
        }
        other => panic!("{label}: unhandled format {other:?}"),
    }
}

fn load_image(bytes: &[u8], fmt: ImageFormat, label: &str) -> DynamicImage {
    ImageReader::with_format(Cursor::new(bytes), fmt)
        .decode()
        .unwrap_or_else(|e| panic!("{label}: image-rs decode failed: {e}"))
}

fn pack_subbyte_rows(w: u32, h: u32, bits: u8, vals: &[u8]) -> Vec<u8> {
    let mask = (1u8 << bits) - 1;
    let row_bytes = (w as usize * usize::from(bits)).div_ceil(8);
    let mut out = vec![0u8; row_bytes * h as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let v = vals[y * w as usize + x] & mask;
            let bit_off = x * usize::from(bits);
            let byte_idx = y * row_bytes + bit_off / 8;
            let shift = 8 - usize::from(bits) - (bit_off % 8);
            out[byte_idx] |= v << shift;
        }
    }
    out
}

fn write_exr_bytes(
    w: u32,
    h: u32,
    compression: Compression,
    channels: Vec<AnyChannel<FlatSamples>>,
) -> Vec<u8> {
    let encoding = Encoding {
        compression,
        ..Encoding::UNCOMPRESSED
    };
    let layer = Layer::new(
        (w as usize, h as usize),
        LayerAttributes::named("main"),
        encoding,
        AnyChannels::sort(channels.into_iter().collect()),
    );
    let mut out = Vec::new();
    ExrImage::from_layer(layer)
        .write()
        .to_buffered(Cursor::new(&mut out))
        .unwrap();
    out
}

fn decode_image_raw_f32<D: image::ImageDecoder>(dec: D) -> (u32, u32, image::ColorType, Vec<f32>) {
    let (w, h) = dec.dimensions();
    let ct = dec.color_type();
    let mut raw = vec![0u8; dec.total_bytes() as usize];
    dec.read_image(&mut raw).unwrap();
    let floats = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (w, h, ct, floats)
}

#[test]
fn diff_png_vs_image_all_depths_layouts_and_palette() {
    let budget = ResourceBudget::default();
    let dims = [(1, 1), (7, 5), (19, 13), (32, 16)];
    let layouts = [
        (
            ChannelLayout::Gray,
            ExtendedColorType::L8,
            ExtendedColorType::L16,
            png::ColorType::Grayscale,
        ),
        (
            ChannelLayout::GrayAlpha,
            ExtendedColorType::La8,
            ExtendedColorType::La16,
            png::ColorType::GrayscaleAlpha,
        ),
        (
            ChannelLayout::Rgb,
            ExtendedColorType::Rgb8,
            ExtendedColorType::Rgb16,
            png::ColorType::Rgb,
        ),
        (
            ChannelLayout::Rgba,
            ExtendedColorType::Rgba8,
            ExtendedColorType::Rgba16,
            png::ColorType::Rgba,
        ),
    ];

    for (di, &(w, h)) in dims.iter().enumerate() {
        for (li, &(layout, ect8, ect16, _pct)) in layouts.iter().enumerate() {
            let seed = 0x1000 + (di as u64) * 31 + (li as u64) * 7;

            // 8-bit bidirectional: libimg -> image and image -> libimg.
            let src8 = synth_u8(w, h, layout, seed);
            let enc8 = encode_format(&src8, CodecFormat::Png).unwrap();
            let lbl8 = format!("png8 {layout:?} {w}x{h}");
            let ref8 = load_image(&enc8, ImageFormat::Png, &lbl8);
            assert_decoded_matches_dynamic(&src8, &ref8, &lbl8);

            let mut img_enc8 = Vec::new();
            image::codecs::png::PngEncoder::new(&mut img_enc8)
                .write_image(&src8.data, w, h, ect8)
                .unwrap();
            let dec8 = decode_png(&img_enc8, &budget).unwrap();
            assert_eq!(dec8.data, src8.data, "{lbl8}: image->libimg");
            assert_decoded_matches_dynamic(
                &dec8,
                &load_image(&img_enc8, ImageFormat::Png, &lbl8),
                &lbl8,
            );
            assert_row_stream_parity(&img_enc8, &dec8, &budget, 11, 0, &lbl8);
            if di == 2 {
                assert_chunked_source_parity(
                    &img_enc8,
                    CodecFormat::Png,
                    &dec8,
                    &budget,
                    17,
                    &lbl8,
                );
            }

            // 16-bit bidirectional: libimg -> image and image -> libimg.
            let src16 = synth_u16(w, h, layout, seed ^ 0x55AA);
            let enc16 = encode_png(&src16.spec, &src16.data).unwrap();
            let lbl16 = format!("png16 {layout:?} {w}x{h}");
            let ref16 = load_image(&enc16, ImageFormat::Png, &lbl16);
            assert_decoded_matches_dynamic(&src16, &ref16, &lbl16);

            let mut img_enc16 = Vec::new();
            image::codecs::png::PngEncoder::new(&mut img_enc16)
                .write_image(&src16.data, w, h, ect16)
                .unwrap();
            let (fmt, dec16) = decode_auto(&img_enc16, &budget).unwrap();
            assert_eq!(fmt, CodecFormat::Png);
            assert_eq!(dec16.data, src16.data, "{lbl16}: image->libimg");
            assert_row_stream_parity(&img_enc16, &dec16, &budget, 13, 0, &lbl16);
        }
    }

    // All 5 PNG filter types on 8-bit RGBA and 16-bit RGB.
    let filters = [
        png::Filter::NoFilter,
        png::Filter::Sub,
        png::Filter::Up,
        png::Filter::Avg,
        png::Filter::Paeth,
    ];
    for filter in filters {
        let src = synth_u8(17, 11, ChannelLayout::Rgba, 0xF117);
        let bytes = encode_png_custom(
            &PngEncodeOptions {
                width: 17,
                height: 11,
                color_type: png::ColorType::Rgba,
                bit_depth: png::BitDepth::Eight,
                filter,
                palette: None,
                trns: None,
            },
            &src.data,
        );
        let lbl = format!("png filter {filter:?}");
        let dec = decode_png(&bytes, &budget).unwrap();
        assert_decoded_matches_dynamic(&dec, &load_image(&bytes, ImageFormat::Png, &lbl), &lbl);
        assert_row_stream_parity(&bytes, &dec, &budget, 7, 0, &lbl);
    }

    // Indexed/palette PNG: 1/2/4/8-bit, no tRNS, partial tRNS, full tRNS.
    let mut rng = SplitMix64::new(0x9A1E);
    for (bd, bits, n_entries) in [
        (png::BitDepth::One, 1u8, 2usize),
        (png::BitDepth::Two, 2, 4),
        (png::BitDepth::Four, 4, 13),
        (png::BitDepth::Eight, 8, 200),
    ] {
        let palette: Vec<u8> = (0..n_entries * 3).map(|_| rng.next_u8()).collect();
        let full_trns: Vec<u8> = (0..n_entries).map(|i| ((i * 53) & 0xFF) as u8).collect();
        let partial_trns = &full_trns[..n_entries.div_ceil(2)];
        let (w, h) = (19u32, 9u32);
        let indices: Vec<u8> = (0..(w * h) as usize)
            .map(|_| (rng.next_u32() as usize % n_entries) as u8)
            .collect();
        let raw = if bits == 8 {
            indices.clone()
        } else {
            pack_subbyte_rows(w, h, bits, &indices)
        };
        for (tag, trns) in [
            ("none", None),
            ("partial", Some(partial_trns)),
            ("full", Some(full_trns.as_slice())),
        ] {
            let bytes = encode_png_custom(
                &PngEncodeOptions {
                    width: w,
                    height: h,
                    color_type: png::ColorType::Indexed,
                    bit_depth: bd,
                    filter: png::Filter::Paeth,
                    palette: Some(&palette),
                    trns,
                },
                &raw,
            );
            let lbl = format!("png indexed {bits}b trns={tag}");
            let dec = decode_png(&bytes, &budget).unwrap();
            let ref_img = load_image(&bytes, ImageFormat::Png, &lbl);
            assert_decoded_matches_dynamic(&dec, &ref_img, &lbl);
            assert_row_stream_parity(&bytes, &dec, &budget, 9, 0, &lbl);
        }
    }

    // Gray and RGB with tRNS color-key (8-bit and 16-bit).
    let gray8_raw = vec![0u8, 42, 128, 255, 42, 10];
    let gray8_png = encode_png_custom(
        &PngEncodeOptions {
            width: 3,
            height: 2,
            color_type: png::ColorType::Grayscale,
            bit_depth: png::BitDepth::Eight,
            filter: png::Filter::NoFilter,
            palette: None,
            trns: Some(&[0, 42]),
        },
        &gray8_raw,
    );
    let dec_g8 = decode_png(&gray8_png, &budget).unwrap();
    assert_eq!(dec_g8.channel_layout(), ChannelLayout::GrayAlpha);
    assert_decoded_matches_dynamic(
        &dec_g8,
        &load_image(&gray8_png, ImageFormat::Png, "png g8 trns"),
        "png g8 trns",
    );

    let rgb16_be: Vec<u8> = [0x0102u16, 0x0304, 0x0506, 0xAAAA, 0xBBBB, 0xCCCC]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let rgb16_png = encode_png_custom(
        &PngEncodeOptions {
            width: 2,
            height: 1,
            color_type: png::ColorType::Rgb,
            bit_depth: png::BitDepth::Sixteen,
            filter: png::Filter::NoFilter,
            palette: None,
            trns: Some(&[0x01, 0x02, 0x03, 0x04, 0x05, 0x06]),
        },
        &rgb16_be,
    );
    let dec_r16 = decode_png(&rgb16_png, &budget).unwrap();
    assert_eq!(dec_r16.channel_layout(), ChannelLayout::Rgba);
    assert_eq!(dec_r16.sample_type(), SampleType::U16);
    assert_decoded_matches_dynamic(
        &dec_r16,
        &load_image(&rgb16_png, ImageFormat::Png, "png rgb16 trns"),
        "png rgb16 trns",
    );
}

#[test]
fn diff_jpeg_vs_image_and_zune_subsampling_modes_and_odd_dims() {
    let budget = ResourceBudget::default();
    let dims = [
        (1u16, 1u16),
        (1, 17),
        (17, 1),
        (7, 9),
        (15, 17),
        (31, 29),
        (32, 16),
    ];
    let subs = [
        JpegSubsampling::Y8,
        JpegSubsampling::S444,
        JpegSubsampling::S422,
        JpegSubsampling::S420,
    ];
    let modes = [JpegMode::BaselineSof0, JpegMode::ProgressiveSof2];

    for &(w, h) in &dims {
        let rgb = synth_smooth_rgb(u32::from(w), u32::from(h));
        let gray = synth_smooth_gray(u32::from(w), u32::from(h));
        for &sub in &subs {
            for &mode in &modes {
                for &dri in &[0u16, 1, 3] {
                    let px = if sub == JpegSubsampling::Y8 {
                        &gray
                    } else {
                        &rgb
                    };
                    let jpg = encode_jpeg_synthetic(w, h, sub, mode, dri, px);
                    let lbl = format!("jpeg {sub:?} {mode:?} {w}x{h} dri={dri}");

                    let dec = decode_jpeg(&jpg, &budget)
                        .unwrap_or_else(|e| panic!("{lbl}: decode_jpeg failed: {e}"));
                    let (fmt, auto_dec) = decode_auto(&jpg, &budget).unwrap();
                    assert_eq!(fmt, CodecFormat::Jpeg);
                    assert_eq!(dec, auto_dec, "{lbl}: decode_auto mismatch");

                    // Cross-decoder parity against standalone safe zune-jpeg and image 0.25.
                    // Independent 13-bit integer IDCT rounding is <= 1 LSB on Y8; +-1 LSB in
                    // Y and Cb/Cr (1 + 1.772) plus chroma upsampling rounding stays within
                    // <= 3 LSB (4:4:4) or <= 4 LSB (subsampled).
                    let (out_cs, max_tol, mean_tol) = match sub {
                        JpegSubsampling::Y8 => (ColorSpace::Luma, 1u8, 0.5),
                        JpegSubsampling::S444 => (ColorSpace::RGB, 3u8, 0.5),
                        JpegSubsampling::S422 | JpegSubsampling::S420 => {
                            (ColorSpace::RGB, 4u8, 1.0)
                        }
                    };
                    let opts = DecoderOptions::new_safe().jpeg_set_out_colorspace(out_cs);
                    let mut zdec = ZuneJpegDecoder::new_with_options(ZCursor::new(&jpg), opts);
                    let zbytes = zdec
                        .decode()
                        .unwrap_or_else(|e| panic!("{lbl}: zune failed: {e}"));
                    assert_u8_close(
                        &dec.data,
                        &zbytes,
                        max_tol,
                        mean_tol,
                        &format!("{lbl}: vs zune-jpeg safe"),
                    );

                    let ref_img = load_image(&jpg, ImageFormat::Jpeg, &lbl);
                    assert_eq!(
                        (dec.width(), dec.height()),
                        (ref_img.width(), ref_img.height())
                    );
                    if sub == JpegSubsampling::Y8 {
                        assert_eq!(dec.pixel_format(), PixelFormat::GRAY8);
                        assert_u8_close(
                            &dec.data,
                            ref_img.to_luma8().as_raw(),
                            max_tol,
                            mean_tol,
                            &lbl,
                        );
                    } else {
                        assert_eq!(dec.pixel_format(), PixelFormat::RGB8);
                        assert_u8_close(
                            &dec.data,
                            ref_img.to_rgb8().as_raw(),
                            max_tol,
                            mean_tol,
                            &lbl,
                        );
                    }

                    if (w, h) == (31, 29) && dri == 3 {
                        assert_chunked_source_parity(
                            &jpg,
                            CodecFormat::Jpeg,
                            &dec,
                            &budget,
                            19,
                            &lbl,
                        );
                    }
                }
            }
        }
    }

    // image-rs JpegEncoder across quality levels (RGB & Gray, odd dims).
    for &(w, h) in &[(1u32, 1u32), (13, 19), (31, 29)] {
        let rgb = synth_u8(w, h, ChannelLayout::Rgb, 0x7701);
        let gray = synth_u8(w, h, ChannelLayout::Gray, 0x7702);
        for q in [25u8, 75, 95, 100] {
            for (tag, img, ect, is_gray) in [
                ("rgb", &rgb, ExtendedColorType::Rgb8, false),
                ("gray", &gray, ExtendedColorType::L8, true),
            ] {
                let mut jpg = Vec::new();
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, q)
                    .write_image(&img.data, w, h, ect)
                    .unwrap();
                let lbl = format!("image-jpeg {tag} q={q} {w}x{h}");
                let dec = decode_jpeg(&jpg, &budget).unwrap();
                let ref_img = load_image(&jpg, ImageFormat::Jpeg, &lbl);
                if is_gray {
                    assert_u8_close(&dec.data, ref_img.to_luma8().as_raw(), 1, 0.5, &lbl);
                } else {
                    assert_u8_close(&dec.data, ref_img.to_rgb8().as_raw(), 3, 0.5, &lbl);
                }
            }
        }
    }

    // Built-in JPEG encode: gated on `jpeg_encode`.
    let sample = synth_u8(4, 4, ChannelLayout::Rgb, 1);
    #[cfg(not(feature = "jpeg_encode"))]
    assert!(matches!(
        encode_format(&sample, CodecFormat::Jpeg),
        Err(libimg_core::ImgError::UnsupportedFeature { .. })
    ));
    #[cfg(feature = "jpeg_encode")]
    {
        use libimg_codec::{
            JpegEncodeOptions, JpegSubsampling as EncSub, encode_jpeg_with_options,
        };

        let sample_jpg = encode_format(&sample, CodecFormat::Jpeg).unwrap();
        let sample_dec = decode_jpeg(&sample_jpg, &budget).unwrap();
        let sample_ref = load_image(&sample_jpg, ImageFormat::Jpeg, "libimg-jpeg sample").to_rgb8();
        assert_eq!(sample_dec.dimensions(), (4, 4));
        assert_eq!(sample_dec.pixel_format(), PixelFormat::RGB8);
        // On a partial-MCU 4x4 4:2:0 high-frequency image, libimg clamps chroma upsampling
        // to the valid ITU-T T.81 A.1.1 sample extent (2x2), whereas image/zune-jpeg blends
        // column 3 and row 3 with out-of-frame 8x8 DCT padding samples. Check the 3x3
        // non-edge region strictly, plus a full MCU-aligned 16x16 high-frequency image.
        for y in 0..3usize {
            let s = y * 4 * 3;
            assert_u8_close(
                &sample_dec.data[s..s + 9],
                &sample_ref.as_raw()[s..s + 9],
                3,
                1.0,
                "libimg-jpeg sample 4x4 interior",
            );
        }
        let sample16 = synth_u8(16, 16, ChannelLayout::Rgb, 1);
        let sample16_jpg = encode_format(&sample16, CodecFormat::Jpeg).unwrap();
        let sample16_dec = decode_jpeg(&sample16_jpg, &budget).unwrap();
        let sample16_ref = load_image(&sample16_jpg, ImageFormat::Jpeg, "libimg-jpeg sample16");
        assert_u8_close(
            &sample16_dec.data,
            sample16_ref.to_rgb8().as_raw(),
            4,
            1.0,
            "libimg-jpeg sample16",
        );

        // libimg-encoded JPEG -> zune-jpeg & image cross-decoder parity across qualities & odd dims.
        for (w, h) in [(1u32, 1), (15, 17), (31, 29)] {
            let rgb = synth_smooth_rgb(w, h);
            let gray = synth_smooth_gray(w, h);
            let rgb_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
            let gray_spec = ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap();
            let rgba_spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
            let rgba: Vec<u8> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|c| [c[0], c[1], c[2], 123])
                .collect();

            for q in [1u8, 25, 50, 75, 85, 95, 100] {
                // 4:0:0 Gray8
                let g_jpg = encode_jpeg_with_options(
                    &gray_spec,
                    &gray,
                    JpegEncodeOptions {
                        quality: q,
                        subsampling: EncSub::S420,
                    },
                )
                .unwrap();
                let g_lbl = format!("libimg-jpeg gray q={q} {w}x{h}");
                let g_dec = decode_jpeg(&g_jpg, &budget).unwrap();
                let g_opts = DecoderOptions::new_safe().jpeg_set_out_colorspace(ColorSpace::Luma);
                let g_zune = ZuneJpegDecoder::new_with_options(ZCursor::new(&g_jpg), g_opts)
                    .decode()
                    .unwrap();
                assert_u8_close(&g_dec.data, &g_zune, 1, 0.5, &format!("{g_lbl}: zune-jpeg"));
                let g_ref = load_image(&g_jpg, ImageFormat::Jpeg, &g_lbl);
                assert_u8_close(&g_dec.data, g_ref.to_luma8().as_raw(), 1, 0.5, &g_lbl);

                // 4:4:4 and 4:2:0 Rgb8 (+ Rgba8 alpha-strip parity at q=85)
                for sub in [EncSub::S444, EncSub::S420] {
                    let opts = JpegEncodeOptions {
                        quality: q,
                        subsampling: sub,
                    };
                    let jpg = encode_jpeg_with_options(&rgb_spec, &rgb, opts).unwrap();
                    if q == 85 {
                        assert_eq!(
                            jpg,
                            encode_jpeg_with_options(&rgba_spec, &rgba, opts).unwrap()
                        );
                    }
                    let lbl = format!("libimg-jpeg {sub:?} q={q} {w}x{h}");
                    let dec = decode_jpeg(&jpg, &budget).unwrap();
                    let zopts = DecoderOptions::new_safe().jpeg_set_out_colorspace(ColorSpace::RGB);
                    let zbytes = ZuneJpegDecoder::new_with_options(ZCursor::new(&jpg), zopts)
                        .decode()
                        .unwrap();
                    let (max_tol, mean_tol) = if sub == EncSub::S444 {
                        (3, 0.5)
                    } else {
                        (4, 1.0)
                    };
                    assert_u8_close(
                        &dec.data,
                        &zbytes,
                        max_tol,
                        mean_tol,
                        &format!("{lbl}: zune-jpeg"),
                    );
                    let ref_img = load_image(&jpg, ImageFormat::Jpeg, &lbl);
                    assert_u8_close(
                        &dec.data,
                        ref_img.to_rgb8().as_raw(),
                        max_tol,
                        mean_tol,
                        &lbl,
                    );
                    if q == 100 && sub == EncSub::S444 {
                        assert_u8_close(&dec.data, &rgb, 3, 1.0, &lbl);
                    }
                }
            }
        }
    }
}

#[test]
fn diff_tiff_vs_image_formats_compressions_and_stream() {
    let budget = ResourceBudget::default();
    let (w, h) = (19u32, 13u32);

    // Integer 8/16-bit bidirectional (libimg -> image, image -> libimg where supported).
    for (layout, ect8, ect16) in [
        (
            ChannelLayout::Gray,
            ExtendedColorType::L8,
            ExtendedColorType::L16,
        ),
        (
            ChannelLayout::GrayAlpha,
            ExtendedColorType::La8,
            ExtendedColorType::La16,
        ),
        (
            ChannelLayout::Rgb,
            ExtendedColorType::Rgb8,
            ExtendedColorType::Rgb16,
        ),
        (
            ChannelLayout::Rgba,
            ExtendedColorType::Rgba8,
            ExtendedColorType::Rgba16,
        ),
    ] {
        let s8 = synth_u8(w, h, layout, 0x3100 + u64::from(layout.channel_count()));
        let enc8 = encode_format(&s8, CodecFormat::Tiff).unwrap();
        let lbl8 = format!("tiff8 {layout:?}");
        if layout == ChannelLayout::GrayAlpha {
            // `tiff` 0.11 reports 2-sample BlackIsZero as `Multiband { num_samples: 2 }`, which
            // `image` 0.25 rejects as Unsupported; verify tags + raw samples via `tiff::Decoder`
            // here and cross-check against independent libtiff in `diff_optional_host_magick_oracle`.
            assert!(matches!(
                image::load_from_memory_with_format(&enc8, ImageFormat::Tiff),
                Err(image::ImageError::Unsupported(_))
            ));
            let mut td = tiff::decoder::Decoder::new(Cursor::new(&enc8)).unwrap();
            assert_eq!(
                td.colortype().unwrap(),
                tiff::ColorType::Multiband {
                    bit_depth: 8,
                    num_samples: 2,
                }
            );
            assert_eq!(
                td.find_tag_unsigned_vec::<u16>(tiff::tags::Tag::ExtraSamples)
                    .unwrap(),
                Some(vec![tiff::tags::ExtraSamples::UnassociatedAlpha.to_u16()])
            );
            let tiff::decoder::DecodingResult::U8(raw) = td.read_image().unwrap() else {
                panic!("{lbl8}: expected U8");
            };
            assert_eq!(raw, s8.data, "{lbl8} tiff crate");
        } else {
            assert_decoded_matches_dynamic(
                &s8,
                &load_image(&enc8, ImageFormat::Tiff, &lbl8),
                &lbl8,
            );
        }
        let dec8 = decode_tiff(&enc8, &budget).unwrap();
        assert_eq!(dec8.data, s8.data);
        assert_seekable_stream_parity(&enc8, &dec8, &budget, 23, &lbl8);
        assert_chunked_source_parity(&enc8, CodecFormat::Tiff, &dec8, &budget, 29, &lbl8);

        let s16 = synth_u16(w, h, layout, 0x3200 + u64::from(layout.channel_count()));
        let enc16 = encode_tiff(&s16.spec, &s16.data).unwrap();
        let lbl16 = format!("tiff16 {layout:?}");
        if layout == ChannelLayout::GrayAlpha {
            assert!(matches!(
                image::load_from_memory_with_format(&enc16, ImageFormat::Tiff),
                Err(image::ImageError::Unsupported(_))
            ));
            let mut td = tiff::decoder::Decoder::new(Cursor::new(&enc16)).unwrap();
            assert_eq!(
                td.colortype().unwrap(),
                tiff::ColorType::Multiband {
                    bit_depth: 16,
                    num_samples: 2,
                }
            );
            assert_eq!(
                td.find_tag_unsigned_vec::<u16>(tiff::tags::Tag::ExtraSamples)
                    .unwrap(),
                Some(vec![tiff::tags::ExtraSamples::UnassociatedAlpha.to_u16()])
            );
            let tiff::decoder::DecodingResult::U16(raw) = td.read_image().unwrap() else {
                panic!("{lbl16}: expected U16");
            };
            assert_eq!(raw, s16.samples_u16().unwrap(), "{lbl16} tiff crate");
        } else {
            assert_decoded_matches_dynamic(
                &s16,
                &load_image(&enc16, ImageFormat::Tiff, &lbl16),
                &lbl16,
            );
        }
        let dec16 = decode_tiff(&enc16, &budget).unwrap();
        assert_eq!(dec16.data, s16.data);
        assert_seekable_stream_parity(&enc16, &dec16, &budget, 17, &lbl16);

        // image-rs TiffEncoder supports L8/L16/Rgb8/Rgb16/Rgba8/Rgba16 (not La8/La16).
        if layout != ChannelLayout::GrayAlpha {
            let mut ie8 = Vec::new();
            image::codecs::tiff::TiffEncoder::new(Cursor::new(&mut ie8))
                .write_image(&s8.data, w, h, ect8)
                .unwrap();
            assert_eq!(
                decode_tiff(&ie8, &budget).unwrap().data,
                s8.data,
                "{lbl8} rev"
            );

            let mut ie16 = Vec::new();
            image::codecs::tiff::TiffEncoder::new(Cursor::new(&mut ie16))
                .write_image(&s16.data, w, h, ect16)
                .unwrap();
            assert_eq!(
                decode_tiff(&ie16, &budget).unwrap().data,
                s16.data,
                "{lbl16} rev"
            );
        }
    }

    // F32 TIFF (Gray, Rgb, Rgba) with negative and HDR > 1.0 values.
    for layout in [ChannelLayout::Gray, ChannelLayout::Rgb, ChannelLayout::Rgba] {
        let mut rng = SplitMix64::new(0x3300 + u64::from(layout.channel_count()));
        let n = (w as usize) * (h as usize) * usize::from(layout.channel_count());
        let vals: Vec<f32> = (0..n).map(|_| rng.next_f32_range(-2.5, 12.5)).collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let img = DecodedImage::new(
            make_spec(w, h, layout, SampleType::F32, BitDepth::B32),
            DecodeCapabilities::default(),
            bytes,
        )
        .unwrap();
        let enc = encode_tiff(&img.spec, &img.data).unwrap();
        let dec = decode_tiff(&enc, &budget).unwrap();
        let lbl = format!("tiff32f {layout:?}");
        assert_f32_eq_or_nan(&dec.samples_f32().unwrap(), &vals, &lbl);
        assert_seekable_stream_parity(&enc, &dec, &budget, 31, &lbl);
        if layout != ChannelLayout::Gray {
            let ref_dec = image::codecs::tiff::TiffDecoder::new(Cursor::new(&enc)).unwrap();
            let (rw, rh, _ct, rvals) = decode_image_raw_f32(ref_dec);
            assert_eq!((rw, rh), (w, h));
            assert_f32_eq_or_nan(&dec.samples_f32().unwrap(), &rvals, &lbl);
        }
    }

    // Compressions (Uncompressed, LZW, Deflate, Packbits) + Horizontal predictor.
    let rgb = synth_u8(29, 17, ChannelLayout::Rgb, 0x3400);
    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
    for (name, comp, pred) in [
        (
            "uncompressed",
            TiffCompression::Uncompressed,
            Predictor::None,
        ),
        ("lzw+horiz", TiffCompression::Lzw, Predictor::Horizontal),
        (
            "deflate+horiz",
            TiffCompression::Deflate(DeflateLevel::Fast),
            Predictor::Horizontal,
        ),
        ("packbits", TiffCompression::Packbits, Predictor::None),
    ] {
        let mut b = Vec::new();
        TiffEncoder::new(Cursor::new(&mut b))
            .unwrap()
            .with_compression(comp)
            .with_predictor(pred)
            .write_image::<colortype::RGB8>(29, 17, &rgb.data)
            .unwrap();
        cases.push((name, b));
    }
    for (name, bytes) in cases {
        let lbl = format!("tiff {name}");
        let dec = decode_tiff(&bytes, &budget).unwrap();
        assert_eq!(dec.data, rgb.data, "{lbl}");
        assert_decoded_matches_dynamic(&dec, &load_image(&bytes, ImageFormat::Tiff, &lbl), &lbl);
        assert_seekable_stream_parity(&bytes, &dec, &budget, 19, &lbl);
    }

    // CMYK8 vs image 0.25.
    let mut rng = SplitMix64::new(0x3500);
    let cmyk: Vec<u8> = (0..11 * 7 * 4).map(|_| rng.next_u8()).collect();
    let mut cmyk_tiff = Vec::new();
    TiffEncoder::new(Cursor::new(&mut cmyk_tiff))
        .unwrap()
        .write_image::<colortype::CMYK8>(11, 7, &cmyk)
        .unwrap();
    let dec_cmyk = decode_tiff(&cmyk_tiff, &budget).unwrap();
    assert_decoded_matches_dynamic(
        &dec_cmyk,
        &load_image(&cmyk_tiff, ImageFormat::Tiff, "tiff cmyk8"),
        "tiff cmyk8",
    );
}

fn assert_rgba_rgb_close_alpha_exact(actual: &[u8], expected: &[u8], max_rgb: u8, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: rgba len mismatch");
    for (i, (a, e)) in actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0)
        .enumerate()
    {
        for c in 0..3 {
            assert!(
                a[c].abs_diff(e[c]) <= max_rgb,
                "{label} px{i} ch{c}: got {}, expected {} (tol {max_rgb})",
                a[c],
                e[c]
            );
        }
        assert_eq!(a[3], e[3], "{label} px{i}: alpha mismatch");
    }
}

#[test]
fn diff_webp_vs_image_vp8_vp8l_alpha_and_animated() {
    let budget = ResourceBudget::default();

    // Offline lossy VP8 (17x13, odd non-macroblock dims).
    // Full-precision 14-bit ITU-R BT.601 YUV->RGB agrees with `image-webp`'s
    // 8-bit-shifted `mulhi` rounding within <= 1 LSB (mean < 0.05 LSB).
    let dec_vp8 = decode_webp(VP8_LOSSY_17X13, &budget).unwrap();
    assert_eq!(dec_vp8.dimensions(), (17, 13));
    assert_eq!(dec_vp8.pixel_format(), PixelFormat::RGB8);
    let ref_vp8 = load_image(VP8_LOSSY_17X13, ImageFormat::WebP, "webp vp8");
    assert_eq!(dec_vp8.dimensions(), (ref_vp8.width(), ref_vp8.height()));
    assert_u8_close(
        &dec_vp8.data,
        &ref_vp8.to_rgb8().into_raw(),
        1,
        0.05,
        "webp vp8",
    );
    assert_chunked_source_parity(
        VP8_LOSSY_17X13,
        CodecFormat::Webp,
        &dec_vp8,
        &budget,
        7,
        "webp vp8",
    );

    // Offline lossy VP8X + ALPH (13x11, odd-length ALPH chunk): <= 1 LSB RGB, exact alpha.
    let dec_alph = decode_webp(VP8X_ALPH_13X11, &budget).unwrap();
    assert_eq!(dec_alph.dimensions(), (13, 11));
    assert_eq!(dec_alph.pixel_format(), PixelFormat::RGBA8);
    let ref_alph = load_image(VP8X_ALPH_13X11, ImageFormat::WebP, "webp vp8+alph");
    assert_eq!(dec_alph.dimensions(), (ref_alph.width(), ref_alph.height()));
    assert_rgba_rgb_close_alpha_exact(
        &dec_alph.data,
        &ref_alph.to_rgba8().into_raw(),
        1,
        "webp vp8+alph",
    );
    // Verify alpha channel actually carries varying transparency.
    let alphas: BTreeSet<u8> = dec_alph
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[3])
        .collect();
    assert!(
        alphas.len() > 10,
        "expected varied alpha, got {}",
        alphas.len()
    );
    assert_chunked_source_parity(
        VP8X_ALPH_13X11,
        CodecFormat::Webp,
        &dec_alph,
        &budget,
        5,
        "webp vp8+alph",
    );

    // Lossless VP8L bidirectional across odd dims and layouts.
    for &(w, h) in &[(1u32, 1u32), (3, 17), (19, 11), (33, 25)] {
        for layout in [
            ChannelLayout::Gray,
            ChannelLayout::GrayAlpha,
            ChannelLayout::Rgb,
            ChannelLayout::Rgba,
        ] {
            let src = synth_u8(w, h, layout, 0x4100 + u64::from(w * 37 + h));
            let enc = encode_format(&src, CodecFormat::Webp).unwrap();
            let lbl = format!("webp vp8l {layout:?} {w}x{h}");
            let dec = decode_webp(&enc, &budget).unwrap();
            let ref_img = load_image(&enc, ImageFormat::WebP, &lbl);
            assert_decoded_matches_dynamic(&dec, &ref_img, &lbl);
            if matches!(layout, ChannelLayout::Rgb | ChannelLayout::Rgba) {
                assert_eq!(dec.data, src.data, "{lbl}: lossless roundtrip");
                let ect = if layout == ChannelLayout::Rgb {
                    ExtendedColorType::Rgb8
                } else {
                    ExtendedColorType::Rgba8
                };
                let mut ie = Vec::new();
                image::codecs::webp::WebPEncoder::new_lossless(&mut ie)
                    .write_image(&src.data, w, h, ect)
                    .unwrap();
                assert_eq!(
                    decode_webp(&ie, &budget).unwrap().data,
                    src.data,
                    "{lbl} rev"
                );
            }
        }
    }

    // Animated WebP combining VP8L base + ALPH+VP8 lossy overlay subframe.
    let base = synth_u8(20, 16, ChannelLayout::Rgba, 0x4200);
    let base_webp = encode_webp(&base.spec, &base.data).unwrap();
    let base_vp8l = extract_webp_chunk(&base_webp, b"VP8L");
    let sub_alph = extract_webp_chunk(VP8X_ALPH_13X11, b"ALPH");
    let sub_vp8 = extract_webp_chunk(VP8X_ALPH_13X11, b"VP8 ");

    let mut vp8x = vec![0x12u8, 0, 0, 0]; // ALPHA | ANIM
    vp8x.extend_from_slice(&19u32.to_le_bytes()[..3]);
    vp8x.extend_from_slice(&15u32.to_le_bytes()[..3]);
    let anim = [10u8, 20, 30, 128, 0, 0]; // BGRA bg, loop=0

    let mut anmf0 = Vec::new();
    for v in [0u32, 0, 19, 15, 40] {
        anmf0.extend_from_slice(&v.to_le_bytes()[..3]);
    }
    anmf0.push(0x02); // overwrite, dispose=none
    anmf0.extend_from_slice(&riff_chunk(b"VP8L", base_vp8l));

    let mut anmf1 = Vec::new();
    for v in [1u32, 1, 12, 10, 60] {
        // offset (2, 2), size 13x11
        anmf1.extend_from_slice(&v.to_le_bytes()[..3]);
    }
    anmf1.push(0x00); // alpha-blend, dispose=none
    anmf1.extend_from_slice(&riff_chunk(b"ALPH", sub_alph));
    anmf1.extend_from_slice(&riff_chunk(b"VP8 ", sub_vp8));

    let anim_webp = make_webp_container(&[
        (b"VP8X", &vp8x),
        (b"ANIM", &anim),
        (b"ANMF", &anmf0),
        (b"ANMF", &anmf1),
    ]);
    let frames = decode_webp_frames(&anim_webp, &budget).unwrap();
    let ref_frames = image::codecs::webp::WebPDecoder::new(Cursor::new(&anim_webp))
        .unwrap()
        .into_frames()
        .collect_frames()
        .unwrap();
    assert_eq!(frames.len(), ref_frames.len());
    // Frame 0 is a lossless VP8L overwrite (bit-exact); frame 1 alpha-blends a
    // lossy ALPH+VP8 subframe (<= 2 LSB vs `image-webp` fixed-point blend + mulhi YUV).
    assert_eq!(
        frames[0].data,
        ref_frames[0].buffer().as_raw().as_slice(),
        "webp anim frame 0"
    );
    assert_u8_close(
        &frames[1].data,
        ref_frames[1].buffer().as_raw().as_slice(),
        2,
        0.5,
        "webp anim frame 1",
    );
}

#[test]
fn diff_exr_vs_image_f16_and_f32() {
    let budget = ResourceBudget::default();
    for &(w, h) in &[(1u32, 1u32), (9, 7), (23, 19)] {
        let px = (w * h) as usize;
        for has_alpha in [false, true] {
            let layout = if has_alpha {
                ChannelLayout::Rgba
            } else {
                ChannelLayout::Rgb
            };
            let ch = usize::from(layout.channel_count());
            let mut rng = SplitMix64::new(0x5100 + u64::from(w * 13 + h) + u64::from(has_alpha));
            let mut f32_vals: Vec<f32> = (0..px * ch)
                .map(|_| rng.next_f32_range(-3.5, 42.5))
                .collect();
            if f32_vals.len() >= 12 {
                f32_vals[0] = 0.0;
                f32_vals[1] = 1024.0;
                f32_vals[2] = f32::INFINITY;
                f32_vals[3] = f32::NEG_INFINITY;
                f32_vals[4] = f32::NAN;
            }

            // F32 bidirectional.
            let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let img32 = DecodedImage::new(
                make_spec(w, h, layout, SampleType::F32, BitDepth::B32),
                DecodeCapabilities::default(),
                f32_bytes.clone(),
            )
            .unwrap();
            let enc32 = encode_format(&img32, CodecFormat::Exr).unwrap();
            let dec32 = decode_exr(&enc32, &budget).unwrap();
            let lbl32 = format!("exr f32 {layout:?} {w}x{h}");
            let (rw, rh, _ct, ref_vals) = decode_image_raw_f32(
                image::codecs::openexr::OpenExrDecoder::new(Cursor::new(&enc32)).unwrap(),
            );
            assert_eq!((rw, rh), (w, h));
            let expected_rgba: Vec<f32> = if has_alpha {
                ref_vals
            } else {
                ref_vals
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|c| [c[0], c[1], c[2], 1.0])
                    .collect()
            };
            assert_f32_eq_or_nan(&dec32.samples_f32().unwrap(), &expected_rgba, &lbl32);

            let mut ie32 = Vec::new();
            let ect = if has_alpha {
                ExtendedColorType::Rgba32F
            } else {
                ExtendedColorType::Rgb32F
            };
            image::codecs::openexr::OpenExrEncoder::new(Cursor::new(&mut ie32))
                .write_image(&f32_bytes, w, h, ect)
                .unwrap();
            let dec_rev = decode_exr(&ie32, &budget).unwrap();
            assert_f32_eq_or_nan(&dec_rev.samples_f32().unwrap(), &expected_rgba, &lbl32);

            // F16 encode_exr -> image-rs & libimg decode_exr.
            let f16_vals: Vec<ExrF16> = f32_vals.iter().map(|&v| ExrF16::from_f32(v)).collect();
            let f16_bytes: Vec<u8> = f16_vals
                .iter()
                .flat_map(|v| v.to_bits().to_ne_bytes())
                .collect();
            let spec16 = make_spec(w, h, layout, SampleType::F16, BitDepth::B16);
            let enc16 = encode_exr(&spec16, &f16_bytes).unwrap();
            let dec16 = decode_exr(&enc16, &budget).unwrap();
            let lbl16 = format!("exr f16 {layout:?} {w}x{h}");
            let (rw, rh, _ct, ref16) = decode_image_raw_f32(
                image::codecs::openexr::OpenExrDecoder::new(Cursor::new(&enc16)).unwrap(),
            );
            assert_eq!((rw, rh), (w, h));
            let exp16: Vec<f32> = if has_alpha {
                ref16
            } else {
                ref16
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|c| [c[0], c[1], c[2], 1.0])
                    .collect()
            };
            assert_f32_eq_or_nan(&dec16.samples_f32().unwrap(), &exp16, &lbl16);

            if (w, h) == (9, 7) && has_alpha {
                assert_chunked_source_parity(&enc16, CodecFormat::Exr, &dec16, &budget, 23, &lbl16);
            }
        }
    }

    // F16 & F32 across compressions vs image 0.25.
    let (w, h) = (17u32, 19u32);
    let px = (w * h) as usize;
    let mut rng = SplitMix64::new(0x5200);
    let r: Vec<f32> = (0..px).map(|_| rng.next_f32_range(-1.0, 20.0)).collect();
    let g: Vec<f32> = (0..px).map(|_| rng.next_f32_range(-1.0, 20.0)).collect();
    let b: Vec<f32> = (0..px).map(|_| rng.next_f32_range(-1.0, 20.0)).collect();
    let a: Vec<f32> = (0..px).map(|_| rng.next_f32_range(0.0, 1.0)).collect();
    for comp in [
        Compression::Uncompressed,
        Compression::RLE,
        Compression::ZIP1,
        Compression::ZIP16,
        Compression::PIZ,
    ] {
        let bytes_f16 = write_exr_bytes(
            w,
            h,
            comp,
            vec![
                AnyChannel::new(
                    Text::from("R"),
                    FlatSamples::F16(r.iter().map(|&v| ExrF16::from_f32(v)).collect()),
                ),
                AnyChannel::new(
                    Text::from("G"),
                    FlatSamples::F16(g.iter().map(|&v| ExrF16::from_f32(v)).collect()),
                ),
                AnyChannel::new(
                    Text::from("B"),
                    FlatSamples::F16(b.iter().map(|&v| ExrF16::from_f32(v)).collect()),
                ),
                AnyChannel::new(
                    Text::from("A"),
                    FlatSamples::F16(a.iter().map(|&v| ExrF16::from_f32(v)).collect()),
                ),
            ],
        );
        let dec = decode_exr(&bytes_f16, &budget).unwrap();
        let (_, _, _, ref_v) = decode_image_raw_f32(
            image::codecs::openexr::OpenExrDecoder::new(Cursor::new(&bytes_f16)).unwrap(),
        );
        assert_f32_eq_or_nan(
            &dec.samples_f32().unwrap(),
            &ref_v,
            &format!("exr f16 {comp:?}"),
        );
    }
}

fn build_disposal_gif() -> Vec<u8> {
    let mut out = Vec::new();
    let global_pal = [
        0u8, 0, 0, // 0: transparent/black
        220, 30, 40, // 1: red
        30, 200, 60, // 2: green
        40, 80, 230, // 3: blue
    ];
    {
        let mut enc = gif::Encoder::new(&mut out, 8, 6, &global_pal).unwrap();
        enc.set_repeat(gif::Repeat::Infinite).unwrap();

        // Frame 0: Previous on frame 0 (should revert to empty transparent canvas).
        let f0 = gif::Frame {
            left: 1,
            top: 1,
            width: 4,
            height: 3,
            delay: 5,
            dispose: gif::DisposalMethod::Previous,
            transparent: Some(0),
            buffer: std::borrow::Cow::Owned(vec![1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1]),
            ..gif::Frame::default()
        };
        enc.write_frame(&f0).unwrap();

        // Frame 1: full canvas Keep.
        let f1 = gif::Frame {
            width: 8,
            height: 6,
            delay: 10,
            dispose: gif::DisposalMethod::Keep,
            buffer: std::borrow::Cow::Owned(
                (0..48).map(|i| if i % 3 == 0 { 2 } else { 3 }).collect(),
            ),
            ..gif::Frame::default()
        };
        enc.write_frame(&f1).unwrap();

        // Frame 2: local palette + Previous (first of two consecutive Previous).
        let f2 = gif::Frame {
            left: 2,
            top: 1,
            width: 3,
            height: 3,
            delay: 7,
            dispose: gif::DisposalMethod::Previous,
            transparent: Some(0),
            palette: Some(vec![0, 0, 0, 250, 240, 10]),
            buffer: std::borrow::Cow::Owned(vec![1, 0, 1, 0, 1, 0, 1, 1, 1]),
            ..gif::Frame::default()
        };
        enc.write_frame(&f2).unwrap();

        // Frame 3: overlapping Previous (must still see Frame 1 underneath, not Frame 2).
        let f3 = gif::Frame {
            left: 3,
            top: 2,
            width: 4,
            height: 2,
            delay: 12,
            dispose: gif::DisposalMethod::Previous,
            transparent: Some(0),
            palette: Some(vec![0, 0, 0, 200, 10, 200]),
            buffer: std::borrow::Cow::Owned(vec![1, 1, 0, 1, 0, 1, 1, 0]),
            ..gif::Frame::default()
        };
        enc.write_frame(&f3).unwrap();

        // Frame 4: Background disposal on sub-rect.
        let f4 = gif::Frame {
            left: 1,
            top: 2,
            width: 3,
            height: 3,
            delay: 4,
            dispose: gif::DisposalMethod::Background,
            buffer: std::borrow::Cow::Owned(vec![1; 9]),
            ..gif::Frame::default()
        };
        enc.write_frame(&f4).unwrap();

        // Frame 5: Any disposal with transparency revealing cleared sub-rect.
        let f5 = gif::Frame {
            left: 0,
            top: 0,
            width: 8,
            height: 6,
            delay: 9,
            dispose: gif::DisposalMethod::Any,
            transparent: Some(0),
            buffer: std::borrow::Cow::Owned(
                (0..48).map(|i| if i % 7 == 0 { 2 } else { 0 }).collect(),
            ),
            ..gif::Frame::default()
        };
        enc.write_frame(&f5).unwrap();
    }
    out
}

#[test]
fn diff_gif_vs_image_multiframe_and_disposal() {
    let budget = ResourceBudget::default();

    // Single-frame bidirectional. `decode_gif` composites frame 0 onto a `[0, 0, 0, 0]` canvas
    // (matching `GifDecoder::into_frames()`), whereas `image`'s `GifDecoder::read_image` retains
    // the unused palette RGB on transparent (`a == 0`) pixels.
    let assert_gif_frame0 = |bytes: &[u8], dec: &DecodedImage, label: &str| {
        let ref_f0 = image::codecs::gif::GifDecoder::new(Cursor::new(bytes))
            .unwrap()
            .into_frames()
            .next()
            .unwrap()
            .unwrap();
        assert_eq!(
            dec.data,
            ref_f0.buffer().as_raw().as_slice(),
            "{label}: composited frame 0"
        );
        let raw_ref = load_image(bytes, ImageFormat::Gif, label).to_rgba8();
        assert_eq!(dec.dimensions(), raw_ref.dimensions(), "{label}: dims");
        for (i, (o, r)) in dec
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .zip(raw_ref.as_raw().as_chunks::<4>().0)
            .enumerate()
        {
            assert_eq!(o[3], r[3], "{label} px{i} alpha");
            if o[3] != 0 {
                assert_eq!(o, r, "{label} px{i} rgba");
            }
        }
    };
    let src = synth_u8(15, 11, ChannelLayout::Rgba, 0x6100);
    let enc = encode_gif(&src.spec, &src.data).unwrap();
    let dec = decode_gif(&enc, &budget).unwrap();
    assert_gif_frame0(&enc, &dec, "gif single");

    let mut ie = Vec::new();
    {
        let mut genc = image::codecs::gif::GifEncoder::new(&mut ie);
        let rgba = image::RgbaImage::from_raw(15, 11, src.data.clone()).unwrap();
        genc.encode_frame(image::Frame::new(rgba)).unwrap();
    }
    let dec_ie = decode_gif(&ie, &budget).unwrap();
    assert_gif_frame0(&ie, &dec_ie, "gif image-enc");

    // Multi-frame disposal matrix vs image-rs.
    let anim = build_disposal_gif();
    let frames = decode_gif_frames(&anim, &budget).unwrap();
    let ref_frames = image::codecs::gif::GifDecoder::new(Cursor::new(&anim))
        .unwrap()
        .into_frames()
        .collect_frames()
        .unwrap();
    assert_eq!(frames.len(), 6);
    assert_eq!(frames.len(), ref_frames.len());
    for (i, (ours, theirs)) in frames.iter().zip(ref_frames.iter()).enumerate() {
        assert_eq!(
            ours.image.data,
            theirs.buffer().as_raw().as_slice(),
            "gif disposal frame {i} pixels"
        );
        let (num, den) = theirs.delay().numer_denom_ms();
        assert_eq!(
            u64::from(ours.delay_cs) * 10 * u64::from(den),
            u64::from(num),
            "gif disposal frame {i} delay"
        );
    }
    assert_eq!(
        decode_gif(&anim, &budget).unwrap().data,
        frames[0].image.data
    );
    assert_chunked_source_parity(
        &anim,
        CodecFormat::Gif,
        &frames[0].image,
        &budget,
        7,
        "gif anim",
    );

    // encode_gif_frames -> image-rs.
    let f_a = [255u8, 0, 0, 255].repeat(24);
    let f_b = [0u8, 255, 0, 255].repeat(24);
    let f_c = [0u8, 0, 255, 0].repeat(24);
    let enc_anim = encode_gif_frames(
        6,
        4,
        &[
            GifFrameInput {
                rgba8: &f_a,
                delay_cs: 8,
                disposal: GifDisposal::Keep,
            },
            GifFrameInput {
                rgba8: &f_b,
                delay_cs: 12,
                disposal: GifDisposal::Previous,
            },
            GifFrameInput {
                rgba8: &f_c,
                delay_cs: 15,
                disposal: GifDisposal::Background,
            },
        ],
        true,
    )
    .unwrap();
    let our_f = decode_gif_frames(&enc_anim, &budget).unwrap();
    let ref_f = image::codecs::gif::GifDecoder::new(Cursor::new(&enc_anim))
        .unwrap()
        .into_frames()
        .collect_frames()
        .unwrap();
    assert_eq!(our_f.len(), ref_f.len());
    for (i, (o, r)) in our_f.iter().zip(ref_f.iter()).enumerate() {
        assert_eq!(
            o.image.data,
            r.buffer().as_raw().as_slice(),
            "encode_gif_frames frame {i}"
        );
    }
}

#[test]
fn diff_bmp_tga_hdr_ico_pnm_qoi_vs_image() {
    let budget = ResourceBudget::default();

    // BMP: odd dims exercising 0/1/2/3-byte row padding.
    for &(w, h) in &[
        (1u32, 1u32),
        (1, 5),
        (2, 3),
        (3, 7),
        (4, 5),
        (13, 11),
        (17, 9),
    ] {
        for (layout, ect) in [
            (ChannelLayout::Gray, ExtendedColorType::L8),
            (ChannelLayout::Rgb, ExtendedColorType::Rgb8),
            (ChannelLayout::Rgba, ExtendedColorType::Rgba8),
        ] {
            let src = synth_u8(w, h, layout, 0x7100 + u64::from(w * 19 + h));
            let enc = encode_bmp(&src.spec, &src.data).unwrap();
            let lbl = format!("bmp {layout:?} {w}x{h}");
            let dec = decode_bmp(&enc, &budget).unwrap();
            assert_decoded_matches_dynamic(&dec, &load_image(&enc, ImageFormat::Bmp, &lbl), &lbl);
            if matches!(layout, ChannelLayout::Rgb | ChannelLayout::Rgba) {
                assert_eq!(dec.data, src.data, "{lbl} roundtrip");
            }

            let mut ie = Vec::new();
            image::codecs::bmp::BmpEncoder::new(&mut ie)
                .write_image(&src.data, w, h, ect)
                .unwrap();
            let dec_ie = decode_bmp(&ie, &budget).unwrap();
            assert_decoded_matches_dynamic(
                &dec_ie,
                &load_image(&ie, ImageFormat::Bmp, &lbl),
                &format!("{lbl} rev"),
            );
            if (w, h) == (13, 11) && layout == ChannelLayout::Rgba {
                assert_chunked_source_parity(&enc, CodecFormat::Bmp, &dec, &budget, 13, &lbl);
            }
        }
    }

    // TGA: bidirectional across Gray/GA/RGB/RGBA (TGA 2.0 auto + TGA 1.0 headerless).
    for &(w, h) in &[(1u32, 1u32), (5, 7), (17, 11)] {
        for (layout, ect) in [
            (ChannelLayout::Gray, ExtendedColorType::L8),
            (ChannelLayout::GrayAlpha, ExtendedColorType::La8),
            (ChannelLayout::Rgb, ExtendedColorType::Rgb8),
            (ChannelLayout::Rgba, ExtendedColorType::Rgba8),
        ] {
            let src = synth_u8(w, h, layout, 0x7200 + u64::from(w * 11 + h));
            let enc = encode_tga(&src.spec, &src.data).unwrap();
            let lbl = format!("tga {layout:?} {w}x{h}");
            let (fmt, dec) = decode_auto(&enc, &budget).unwrap();
            assert_eq!(fmt, CodecFormat::Tga);
            assert_eq!(dec.data, src.data, "{lbl} roundtrip");
            assert_decoded_matches_dynamic(&dec, &load_image(&enc, ImageFormat::Tga, &lbl), &lbl);

            let mut ie = Vec::new();
            image::codecs::tga::TgaEncoder::new(&mut ie)
                .write_image(&src.data, w, h, ect)
                .unwrap();
            let dec_ie = decode_tga(&ie, &budget).unwrap();
            assert_decoded_matches_dynamic(
                &dec_ie,
                &load_image(&ie, ImageFormat::Tga, &lbl),
                &format!("{lbl} rev"),
            );
            if (w, h) == (17, 11) && layout == ChannelLayout::Rgba {
                assert_chunked_source_parity(&enc, CodecFormat::Tga, &dec, &budget, 11, &lbl);
            }
        }
    }

    // HDR: widths < 8 (flat) and >= 8 (adaptive RLE), bidirectional.
    for &(w, h) in &[(1u32, 1u32), (5, 3), (7, 4), (8, 3), (19, 11), (37, 13)] {
        let mut rng = SplitMix64::new(0x7300 + u64::from(w * 23 + h));
        let px = (w * h) as usize;
        let mut vals: Vec<f32> = (0..px * 3)
            .map(|i| match i % 7 {
                0 => 0.0,
                1 => 1e-4,
                2 => 500.0,
                3 => 1e6,
                _ => rng.next_f32_range(0.0, 4.0),
            })
            .collect();
        if px >= 16 {
            // Insert constant run to exercise adaptive RLE run packets.
            for k in 0..10 {
                vals[k * 3] = 2.5;
                vals[k * 3 + 1] = 0.25;
                vals[k * 3 + 2] = 12.0;
            }
        }
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::F32, BitDepth::B32);
        let enc = encode_hdr(&spec, &raw).unwrap();
        let lbl = format!("hdr {w}x{h}");
        let dec = decode_hdr(&enc, &budget).unwrap();
        assert_decoded_matches_dynamic(&dec, &load_image(&enc, ImageFormat::Hdr, &lbl), &lbl);

        let rgb_px: Vec<Rgb<f32>> = vals
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| Rgb([c[0], c[1], c[2]]))
            .collect();
        let mut ie = Vec::new();
        image::codecs::hdr::HdrEncoder::new(&mut ie)
            .encode(&rgb_px, w as usize, h as usize)
            .unwrap();
        let dec_ie = decode_hdr(&ie, &budget).unwrap();
        assert_decoded_matches_dynamic(
            &dec_ie,
            &load_image(&ie, ImageFormat::Hdr, &lbl),
            &format!("{lbl} rev"),
        );
        if (w, h) == (19, 11) {
            assert_chunked_source_parity(&enc, CodecFormat::Hdr, &dec, &budget, 15, &lbl);
        }
    }

    // ICO: PNG and BMP payloads, bidirectional.
    for &(w, h) in &[(1u32, 1u32), (13, 11), (16, 16), (32, 32)] {
        let src = synth_u8(w, h, ChannelLayout::Rgba, 0x7400 + u64::from(w * 29 + h));
        for payload in [IcoPayloadFormat::Png, IcoPayloadFormat::Bmp] {
            let enc = encode_ico_entries(&[IcoEntryInput {
                spec: &src.spec,
                data: &src.data,
                payload,
            }])
            .unwrap();
            let lbl = format!("ico {payload:?} {w}x{h}");
            let dec = decode_ico(&enc, &budget).unwrap();
            assert_decoded_matches_dynamic(&dec, &load_image(&enc, ImageFormat::Ico, &lbl), &lbl);
            assert_eq!(dec.data, src.data, "{lbl} roundtrip");
            if (w, h) == (13, 11) {
                assert_chunked_source_parity(&enc, CodecFormat::Ico, &dec, &budget, 11, &lbl);
            }
        }
        // Regression: PNG-in-ICO must normalize Gray/GrayAlpha/Rgb inputs to 32-bpp RGBA so strict
        // decoders (`image` 0.25, Windows Vista ICO spec) accept them instead of `PngNotRgba`.
        for layout in [
            ChannelLayout::Gray,
            ChannelLayout::GrayAlpha,
            ChannelLayout::Rgb,
        ] {
            let inp = synth_u8(
                w,
                h,
                layout,
                0x7450 + u64::from(w) * 7 + u64::from(layout.channel_count()),
            );
            let enc = encode_ico(&inp.spec, &inp.data).unwrap();
            let lbl = format!("ico {layout:?} {w}x{h}");
            assert_eq!(u16::from_le_bytes([enc[12], enc[13]]), 32, "{lbl} bpp");
            let exp_rgba: Vec<u8> = match layout {
                ChannelLayout::Gray => inp.data.iter().flat_map(|&g| [g, g, g, 255]).collect(),
                ChannelLayout::GrayAlpha => inp
                    .data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[0], p[0], p[1]])
                    .collect(),
                ChannelLayout::Rgb => inp
                    .data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[1], p[2], 255])
                    .collect(),
                _ => unreachable!(),
            };
            let dec = decode_ico(&enc, &budget).unwrap();
            assert_eq!(dec.data, exp_rgba, "{lbl} expanded rgba");
            assert_decoded_matches_dynamic(&dec, &load_image(&enc, ImageFormat::Ico, &lbl), &lbl);
            assert!(
                matches!(
                    encode_ico(&inp.spec, &inp.data[..inp.data.len() - 1]),
                    Err(libimg_core::ImgError::MalformedContainer { .. })
                ),
                "{lbl} short input"
            );
        }

        let mut ie = Vec::new();
        image::codecs::ico::IcoEncoder::new(&mut ie)
            .write_image(&src.data, w, h, ExtendedColorType::Rgba8)
            .unwrap();
        let dec_ie = decode_ico(&ie, &budget).unwrap();
        assert_eq!(dec_ie.data, src.data, "ico image-enc {w}x{h}");
    }

    // PNM (P5/P6/P7 8 & 16-bit) & QOI (RGB/RGBA) bidirectional + row-stream parity.
    for layout in [ChannelLayout::Gray, ChannelLayout::Rgb, ChannelLayout::Rgba] {
        let s8 = synth_u8(13, 9, layout, 0x7500 + u64::from(layout.channel_count()));
        let enc = encode_pnm(&s8.spec, &s8.data).unwrap();
        let dec = decode_pnm(&enc, &budget).unwrap();
        let lbl = format!("pnm8 {layout:?}");
        assert_decoded_matches_dynamic(&dec, &load_image(&enc, ImageFormat::Pnm, &lbl), &lbl);
        assert_row_stream_parity(&enc, &dec, &budget, 5, 0, &lbl);

        let pam = encode_pam(&s8.spec, &s8.data).unwrap();
        let dec_pam = decode_pnm(&pam, &budget).unwrap();
        assert_decoded_matches_dynamic(&dec_pam, &load_image(&pam, ImageFormat::Pnm, &lbl), &lbl);
        assert_row_stream_parity(&pam, &dec_pam, &budget, 7, 0, &lbl);

        if layout != ChannelLayout::Rgba {
            let s16 = synth_u16(13, 9, layout, 0x7550 + u64::from(layout.channel_count()));
            let enc16 = encode_pnm(&s16.spec, &s16.data).unwrap();
            let dec16 = decode_pnm(&enc16, &budget).unwrap();
            let lbl16 = format!("pnm16 {layout:?}");
            assert_decoded_matches_dynamic(
                &dec16,
                &load_image(&enc16, ImageFormat::Pnm, &lbl16),
                &lbl16,
            );
            assert_row_stream_parity(&enc16, &dec16, &budget, 6, 0, &lbl16);
        }
    }
    for (layout, ect) in [
        (ChannelLayout::Rgb, ExtendedColorType::Rgb8),
        (ChannelLayout::Rgba, ExtendedColorType::Rgba8),
    ] {
        let s = synth_u8(19, 11, layout, 0x7600 + u64::from(layout.channel_count()));
        let enc = encode_qoi(&s.spec, &s.data).unwrap();
        let dec = decode_qoi(&enc, &budget).unwrap();
        let lbl = format!("qoi {layout:?}");
        assert_decoded_matches_dynamic(&dec, &load_image(&enc, ImageFormat::Qoi, &lbl), &lbl);
        assert_row_stream_parity(&enc, &dec, &budget, 7, 0, &lbl);

        let mut ie = Vec::new();
        image::codecs::qoi::QoiEncoder::new(&mut ie)
            .write_image(&s.data, 19, 11, ect)
            .unwrap();
        assert_eq!(decode_qoi(&ie, &budget).unwrap().data, s.data, "{lbl} rev");
    }
}

// ---------------------------------------------------------------------------
// Optional host CLI oracles (`magick` / `ffmpeg`) — skipped cleanly if absent
// ---------------------------------------------------------------------------

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(prefix: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        for _ in 0..64 {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("libimg-{prefix}-{pid}-{id}"));
            if fs::create_dir(&path).is_ok() {
                return Self(path);
            }
        }
        panic!("failed to create unique scratch dir for {prefix}");
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path(name);
        fs::write(&p, bytes).unwrap();
        p
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tool_available(bin: &str, version_flag: &str) -> bool {
    Command::new(bin)
        .arg(version_flag)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn magick_formats() -> (BTreeSet<String>, BTreeSet<String>) {
    let mut read = BTreeSet::new();
    let mut rw = BTreeSet::new();
    let Ok(out) = Command::new("magick")
        .args(["-list", "format"])
        .stdin(Stdio::null())
        .output()
    else {
        return (read, rw);
    };
    if !out.status.success() {
        return (read, rw);
    }
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 3 && cols[2].starts_with('r') {
            let name = cols[0].trim_end_matches('*').to_ascii_uppercase();
            if cols[2].starts_with("rw") {
                rw.insert(name.clone());
            }
            read.insert(name);
        }
    }
    (read, rw)
}

fn run_magick(args: &[&str], label: &str) {
    let out = Command::new("magick")
        .args(args)
        .env("MAGICK_THREAD_LIMIT", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .output()
        .unwrap_or_else(|e| panic!("{label}: failed to spawn magick: {e}"));
    assert!(
        out.status.success(),
        "{label}: magick {args:?} failed ({}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn magick_decode_raw(
    dir: &ScratchDir,
    input: &Path,
    extra: &[&str],
    depth: u8,
    fmt: &str,
    label: &str,
) -> Vec<u8> {
    let out_path = dir.path("magick_out.raw");
    let _ = fs::remove_file(&out_path);
    let in_s = input.to_str().unwrap();
    let out_s = format!("{fmt}:{}", out_path.to_str().unwrap());
    let depth_s = depth.to_string();
    let mut args = vec![in_s];
    args.extend_from_slice(extra);
    args.extend_from_slice(&["-depth", &depth_s, "-endian", "LSB", &out_s]);
    run_magick(&args, label);
    fs::read(&out_path).unwrap()
}

fn le_bytes_to_u16(raw: &[u8]) -> Vec<u16> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[test]
fn diff_optional_host_magick_oracle() {
    if !tool_available("magick", "--version") {
        eprintln!("[skip] magick not found on $PATH");
        return;
    }
    let (fmts, rw_fmts) = magick_formats();
    let dir = ScratchDir::new("magick-diff");
    let budget = ResourceBudget::default();
    let mut checked = Vec::new();

    // PNG: 8-bit RGBA, 16-bit RGBA, and magick-encoded Adam7 + palette PNG.
    if fmts.contains("PNG") {
        let rgba8 = synth_u8(19, 13, ChannelLayout::Rgba, 0xA001);
        let p = dir.write("a.png", &encode_png(&rgba8.spec, &rgba8.data).unwrap());
        let got = magick_decode_raw(&dir, &p, &[], 8, "rgba", "magick png8");
        assert_eq!(got, rgba8.data, "magick png8 rgba");

        let rgba16 = synth_u16(17, 11, ChannelLayout::Rgba, 0xA002);
        let p16 = dir.write("a16.png", &encode_png(&rgba16.spec, &rgba16.data).unwrap());
        let got16 = magick_decode_raw(&dir, &p16, &[], 16, "rgba", "magick png16");
        assert_eq!(
            le_bytes_to_u16(&got16),
            rgba16.samples_u16().unwrap(),
            "magick png16"
        );

        if rw_fmts.contains("PNG") {
            let adam7_p = dir.path("adam7.png");
            run_magick(
                &[
                    p.to_str().unwrap(),
                    "-interlace",
                    "PNG",
                    adam7_p.to_str().unwrap(),
                ],
                "magick encode adam7",
            );
            let adam7_bytes = fs::read(&adam7_p).unwrap();
            let dec_a7 = decode_png(&adam7_bytes, &budget).unwrap();
            assert_eq!(dec_a7.data, rgba8.data, "magick adam7 -> libimg");
        }
        checked.push("PNG");
    }

    // JPEG: libjpeg-turbo encoded 4:4:4, 4:2:2, 4:2:0, gray, progressive, odd dims, DRI.
    if rw_fmts.contains("JPEG") {
        let (w, h) = (31u32, 29u32);
        let rgb = synth_smooth_rgb(w, h);
        let rgb_p = dir.write("j.rgb", &rgb);
        let rgb_in = format!("rgb:{}", rgb_p.to_str().unwrap());
        for (sf, interlace) in [
            ("4:4:4", "None"),
            ("4:2:2", "None"),
            ("4:2:0", "None"),
            ("4:2:0", "Plane"),
            ("4:4:4", "Plane"),
        ] {
            let jp = dir.path("out.jpg");
            let lbl = format!("magick jpeg {sf} {interlace}");
            run_magick(
                &[
                    "-size",
                    "31x29",
                    "-depth",
                    "8",
                    &rgb_in,
                    "-sampling-factor",
                    sf,
                    "-interlace",
                    interlace,
                    "-quality",
                    "88",
                    "-define",
                    "jpeg:restart-interval=2",
                    "-strip",
                    jp.to_str().unwrap(),
                ],
                &lbl,
            );
            let bytes = fs::read(&jp).unwrap();
            let (fmt, dec) = decode_auto(&bytes, &budget).unwrap();
            assert_eq!(fmt, CodecFormat::Jpeg);
            let m_rgb = magick_decode_raw(&dir, &jp, &[], 8, "rgb", &lbl);
            // Smooth gradient: clean-room IDCT/upsampling vs libjpeg-turbo & image stays within a few LSBs.
            assert_u8_close(&dec.data, &m_rgb, 4, 1.0, &lbl);
            let ref_img = load_image(&bytes, ImageFormat::Jpeg, &lbl);
            assert_u8_close(&dec.data, ref_img.to_rgb8().as_raw(), 4, 1.0, &lbl);
        }

        let gray = synth_smooth_gray(17, 13);
        let gp = dir.write("jg.gray", &gray);
        let g_in = format!("gray:{}", gp.to_str().unwrap());
        let jgp = dir.path("gray.jpg");
        run_magick(
            &[
                "-size",
                "17x13",
                "-depth",
                "8",
                &g_in,
                "-colorspace",
                "Gray",
                "-interlace",
                "Plane",
                "-quality",
                "90",
                "-strip",
                jgp.to_str().unwrap(),
            ],
            "magick jpeg gray",
        );
        let bytes = fs::read(&jgp).unwrap();
        let dec = decode_jpeg(&bytes, &budget).unwrap();
        assert_eq!(dec.pixel_format(), PixelFormat::GRAY8);
        let m_gray = magick_decode_raw(&dir, &jgp, &[], 8, "gray", "magick jpeg gray dec");
        assert_u8_close(&dec.data, &m_gray, 2, 0.5, "magick jpeg gray");
        checked.push("JPEG");
    }

    // TIFF: 8/16-bit RGBA + libtiff-encoded LZW, ZIP, and BigTIFF (tiff64).
    if fmts.contains("TIFF") {
        let rgba8 = synth_u8(21, 15, ChannelLayout::Rgba, 0xA010);
        let tp = dir.write("t8.tif", &encode_tiff(&rgba8.spec, &rgba8.data).unwrap());
        let got = magick_decode_raw(&dir, &tp, &[], 8, "rgba", "magick tiff8");
        assert_eq!(got, rgba8.data, "magick tiff8 rgba");

        let rgb16 = synth_u16(15, 9, ChannelLayout::Rgb, 0xA011);
        let tp16 = dir.write("t16.tif", &encode_tiff(&rgb16.spec, &rgb16.data).unwrap());
        let got16 = magick_decode_raw(&dir, &tp16, &[], 16, "rgb", "magick tiff16");
        assert_eq!(
            le_bytes_to_u16(&got16),
            rgb16.samples_u16().unwrap(),
            "magick tiff16"
        );

        // GrayAlpha 8/16-bit TIFF (unsupported by `image` 0.25) cross-checked via libtiff.
        let ga8 = synth_u8(13, 9, ChannelLayout::GrayAlpha, 0xA012);
        let ga8_p = dir.write("tga8.tif", &encode_tiff(&ga8.spec, &ga8.data).unwrap());
        let got_ga8 = magick_decode_raw(&dir, &ga8_p, &[], 8, "rgba", "magick tiff ga8");
        let exp_ga8: Vec<u8> = ga8
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect();
        assert_eq!(got_ga8, exp_ga8, "magick tiff8 gray-alpha");

        let ga16 = synth_u16(11, 7, ChannelLayout::GrayAlpha, 0xA013);
        let ga16_p = dir.write("tga16.tif", &encode_tiff(&ga16.spec, &ga16.data).unwrap());
        let got_ga16 = magick_decode_raw(&dir, &ga16_p, &[], 16, "rgba", "magick tiff ga16");
        let exp_ga16: Vec<u16> = ga16
            .samples_u16()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect();
        assert_eq!(
            le_bytes_to_u16(&got_ga16),
            exp_ga16,
            "magick tiff16 gray-alpha"
        );

        if rw_fmts.contains("TIFF") {
            for comp in ["LZW", "Zip"] {
                let out_t = dir.path("mc.tif");
                let lbl = format!("magick tiff {comp}");
                run_magick(
                    &[
                        tp.to_str().unwrap(),
                        "-compress",
                        comp,
                        "-define",
                        "tiff:alpha=unassociated",
                        out_t.to_str().unwrap(),
                    ],
                    &lbl,
                );
                let dec = decode_tiff(&fs::read(&out_t).unwrap(), &budget).unwrap();
                assert_eq!(dec.data, rgba8.data, "{lbl} -> libimg");
            }
        }
        if rw_fmts.contains("TIFF64") {
            let out_bt = dir.path("big.tif");
            let out_spec = format!("tiff64:{}", out_bt.to_str().unwrap());
            run_magick(
                &[tp16.to_str().unwrap(), "-compress", "None", &out_spec],
                "magick tiff64",
            );
            let bt_bytes = fs::read(&out_bt).unwrap();
            assert!(matches!(
                &bt_bytes[..4],
                [b'I', b'I', 43, 0] | [b'M', b'M', 0, 43]
            ));
            let dec = decode_tiff(&bt_bytes, &budget).unwrap();
            assert_eq!(dec.data, rgb16.data, "magick tiff64 -> libimg");
        }
        checked.push("TIFF");
    }

    // WebP: lossless VP8L exact + libwebp lossy VP8 and VP8X+ALPH.
    if fmts.contains("WEBP") {
        let rgba8 = synth_u8(23, 17, ChannelLayout::Rgba, 0xA020);
        let wp = dir.write("ll.webp", &encode_webp(&rgba8.spec, &rgba8.data).unwrap());
        let got = magick_decode_raw(&dir, &wp, &[], 8, "rgba", "magick webp vp8l");
        assert_eq!(got, rgba8.data, "magick webp vp8l");

        if rw_fmts.contains("WEBP") {
            let (w, h) = (31u32, 23u32);
            let rgb = synth_smooth_rgb(w, h);
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for (i, c) in rgb.as_chunks::<3>().0.iter().enumerate() {
                rgba.extend_from_slice(&[c[0], c[1], c[2], ((i * 17) & 0xFF) as u8]);
            }
            let rp = dir.write("w.rgba", &rgba);
            let r_in = format!("rgba:{}", rp.to_str().unwrap());
            let lossy_p = dir.path("lossy_a.webp");
            run_magick(
                &[
                    "-size",
                    "31x23",
                    "-depth",
                    "8",
                    &r_in,
                    "-quality",
                    "85",
                    "-define",
                    "webp:lossless=false",
                    "-strip",
                    lossy_p.to_str().unwrap(),
                ],
                "magick encode webp lossy+alpha",
            );
            let bytes = fs::read(&lossy_p).unwrap();
            let dec = decode_webp(&bytes, &budget).unwrap();
            let ref_img = load_image(&bytes, ImageFormat::WebP, "magick webp lossy+alpha");
            assert_eq!(dec.dimensions(), (ref_img.width(), ref_img.height()));
            assert_eq!(dec.pixel_format(), PixelFormat::RGBA8);
            assert_rgba_rgb_close_alpha_exact(
                &dec.data,
                &ref_img.to_rgba8().into_raw(),
                1,
                "magick webp lossy+alpha vs image",
            );
            let m_rgba = magick_decode_raw(&dir, &lossy_p, &[], 8, "rgba", "magick webp lossy dec");
            // libwebp fancy YUV->RGB vs image-webp can differ by a few LSBs; alpha is exact.
            assert_u8_close(&dec.data, &m_rgba, 6, 1.5, "magick webp lossy+alpha");
        }
        checked.push("WEBP");
    }

    // OpenEXR: [0, 1] range so non-HDRI Q16 ImageMagick compares accurately.
    if fmts.contains("EXR") {
        let (w, h) = (13u32, 9u32);
        let mut rng = SplitMix64::new(0xA030);
        let vals: Vec<f32> = (0..(w * h * 4) as usize)
            .map(|_| rng.next_f32_range(0.0, 1.0))
            .collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let spec = make_spec(w, h, ChannelLayout::Rgba, SampleType::F32, BitDepth::B32);
        let ep = dir.write("e.exr", &encode_exr(&spec, &raw).unwrap());
        let got16 = le_bytes_to_u16(&magick_decode_raw(&dir, &ep, &[], 16, "rgba", "magick exr"));
        assert_eq!(got16.len(), vals.len());
        for (i, (&g, &v)) in got16.iter().zip(vals.iter()).enumerate() {
            let gf = f32::from(g) / 65535.0;
            // OpenEXR Q16 ImageMagick uses half-float ImfRgba input (~5e-4 max error in [0, 1]).
            assert!(
                (gf - v).abs() <= 0.002,
                "magick exr[{i}]: got {gf}, expected {v}"
            );
        }
        checked.push("EXR");
    }

    // GIF: multi-frame coalesced parity (all 4 disposal modes).
    if fmts.contains("GIF") {
        let anim = build_disposal_gif();
        let gp = dir.write("anim.gif", &anim);
        let frames = decode_gif_frames(&anim, &budget).unwrap();
        let got = magick_decode_raw(&dir, &gp, &["-coalesce"], 8, "rgba", "magick gif");
        let frame_bytes = 8 * 6 * 4;
        assert_eq!(got.len(), frames.len() * frame_bytes);
        for (i, f) in frames.iter().enumerate() {
            let slice = &got[i * frame_bytes..(i + 1) * frame_bytes];
            for (px_i, (o, m)) in f
                .image
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .zip(slice.as_chunks::<4>().0)
                .enumerate()
            {
                assert_eq!(o[3], m[3], "magick gif f{i} px{px_i} alpha");
                if o[3] != 0 {
                    assert_eq!(o, m, "magick gif f{i} px{px_i} rgba");
                }
            }
        }
        checked.push("GIF");
    }

    // BMP, TGA, HDR, ICO, PNM, QOI.
    let rgb8 = synth_u8(15, 11, ChannelLayout::Rgb, 0xA040);
    let rgba8 = synth_u8(15, 11, ChannelLayout::Rgba, 0xA041);
    if fmts.contains("BMP") {
        let bp = dir.write("b.bmp", &encode_bmp(&rgb8.spec, &rgb8.data).unwrap());
        assert_eq!(
            magick_decode_raw(&dir, &bp, &[], 8, "rgb", "magick bmp24"),
            rgb8.data
        );
        let bpa = dir.write("ba.bmp", &encode_bmp(&rgba8.spec, &rgba8.data).unwrap());
        assert_eq!(
            magick_decode_raw(&dir, &bpa, &[], 8, "rgba", "magick bmp32"),
            rgba8.data
        );
        checked.push("BMP");
    }
    if fmts.contains("TGA") {
        let tp = dir.write("t.tga", &encode_tga(&rgba8.spec, &rgba8.data).unwrap());
        assert_eq!(
            magick_decode_raw(&dir, &tp, &[], 8, "rgba", "magick tga32"),
            rgba8.data
        );
        if rw_fmts.contains("TGA") {
            let rle_p = dir.path("rle.tga");
            run_magick(
                &[
                    tp.to_str().unwrap(),
                    "-compress",
                    "RLE",
                    rle_p.to_str().unwrap(),
                ],
                "magick encode tga rle",
            );
            let dec = decode_tga(&fs::read(&rle_p).unwrap(), &budget).unwrap();
            assert_eq!(dec.data, rgba8.data, "magick tga rle -> libimg");
        }
        checked.push("TGA");
    }
    if fmts.contains("HDR") {
        let (w, h) = (17u32, 9u32);
        let mut rng = SplitMix64::new(0xA050);
        let vals: Vec<f32> = (0..(w * h * 3) as usize)
            .map(|_| rng.next_f32_range(0.0, 0.95))
            .collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::F32, BitDepth::B32);
        let hdr_bytes = encode_hdr(&spec, &raw).unwrap();
        let dec = decode_hdr(&hdr_bytes, &budget).unwrap();
        let hp = dir.write("h.hdr", &hdr_bytes);
        let got16 = le_bytes_to_u16(&magick_decode_raw(&dir, &hp, &[], 16, "rgb", "magick hdr"));
        let ours = dec.samples_f32().unwrap();
        assert_eq!(got16.len(), ours.len());
        for (i, (&g, &v)) in got16.iter().zip(ours.iter()).enumerate() {
            let gf = f32::from(g) / 65535.0;
            // Radiance decoders may use `c` vs `c + 0.5` mantissa centering (<= 0.5/256 * 2^e).
            assert!(
                (gf - v).abs() <= 0.01,
                "magick hdr[{i}]: got {gf}, expected {v}"
            );
        }
        checked.push("HDR");
    }
    if fmts.contains("ICO") {
        for (tag, payload) in [
            ("png", IcoPayloadFormat::Png),
            ("bmp", IcoPayloadFormat::Bmp),
        ] {
            let ico = encode_ico_entries(&[IcoEntryInput {
                spec: &rgba8.spec,
                data: &rgba8.data,
                payload,
            }])
            .unwrap();
            let ip = dir.write(&format!("i_{tag}.ico"), &ico);
            assert_eq!(
                magick_decode_raw(&dir, &ip, &[], 8, "rgba", &format!("magick ico {tag}")),
                rgba8.data,
                "magick ico {tag}"
            );
        }
        checked.push("ICO");
    }
    if fmts.contains("PPM") {
        let pp = dir.write("p.ppm", &encode_pnm(&rgb8.spec, &rgb8.data).unwrap());
        assert_eq!(
            magick_decode_raw(&dir, &pp, &[], 8, "rgb", "magick ppm"),
            rgb8.data
        );
        checked.push("PPM");
    }
    if fmts.contains("QOI") {
        let qp = dir.write("q.qoi", &encode_qoi(&rgba8.spec, &rgba8.data).unwrap());
        assert_eq!(
            magick_decode_raw(&dir, &qp, &[], 8, "rgba", "magick qoi"),
            rgba8.data
        );
        checked.push("QOI");
    }
    if fmts.contains("AVIF") {
        let (w, h) = (24u32, 16u32);
        let rgb = synth_smooth_rgb(w, h);
        let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
        let avif = encode_avif_with_options(
            &spec,
            &rgb,
            AvifEncodeOptions {
                quality: 92.0,
                alpha_quality: 92.0,
                speed: 10,
                bit_depth: AvifBitDepth::Eight,
            },
        )
        .unwrap();
        let dec = decode_avif(&avif, &budget).unwrap();
        let ap = dir.write("a.avif", &avif);
        let m_rgb = magick_decode_raw(&dir, &ap, &[], 8, "rgb", "magick avif8");
        assert_u8_close(&dec.data, &m_rgb, 6, 1.5, "magick avif8 vs libimg");
        checked.push("AVIF");
    }

    assert!(
        !checked.is_empty(),
        "magick present but zero formats probed"
    );
    eprintln!(
        "[magick oracle] verified {} formats: {checked:?}",
        checked.len()
    );
}

fn ffmpeg_has_codec(needle: &str, need_decode: bool, need_encode: bool) -> bool {
    let Ok(out) = Command::new("ffmpeg")
        .args(["-hide_banner", "-codecs"])
        .stdin(Stdio::null())
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    String::from_utf8_lossy(&out.stdout).lines().any(|line| {
        let Some(flags) = line.split_whitespace().next() else {
            return false;
        };
        let fb = flags.as_bytes();
        fb.len() == 6
            && (!need_decode || fb[0] == b'D')
            && (!need_encode || fb[1] == b'E')
            && line.contains(needle)
    })
}

fn ffmpeg_supports_fps_mode() -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-h", "long"])
        .stdin(Stdio::null())
        .output()
        .is_ok_and(|o| {
            o.status.success() && String::from_utf8_lossy(&o.stdout).contains("-fps_mode")
        })
}

fn run_ffmpeg(args: &[&str], label: &str) {
    let mut full = vec!["-nostdin", "-hide_banner", "-loglevel", "error", "-y"];
    full.extend_from_slice(args);
    let out = Command::new("ffmpeg")
        .args(&full)
        .stdin(Stdio::null())
        .output()
        .unwrap_or_else(|e| panic!("{label}: failed to spawn ffmpeg: {e}"));
    assert!(
        out.status.success(),
        "{label}: ffmpeg {args:?} failed ({}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn ffmpeg_decode_raw(
    dir: &ScratchDir,
    input: &Path,
    pix_fmt: &str,
    frames: Option<u32>,
    label: &str,
) -> Vec<u8> {
    let out_p = dir.path("ff_out.raw");
    let _ = fs::remove_file(&out_p);
    let mut args = vec!["-threads", "1", "-i", input.to_str().unwrap()];
    let f_s;
    if let Some(n) = frames {
        f_s = n.to_string();
        args.extend_from_slice(&["-frames:v", &f_s]);
    } else {
        // `-fps_mode` was added in FFmpeg 5.1; older builds (e.g. 4.4) use `-vsync`.
        let sync_flag = if ffmpeg_supports_fps_mode() {
            "-fps_mode"
        } else {
            "-vsync"
        };
        args.extend_from_slice(&[sync_flag, "passthrough"]);
    }
    args.extend_from_slice(&[
        "-sws_flags",
        "bilinear+accurate_rnd+full_chroma_int+full_chroma_inp",
        "-pix_fmt",
        pix_fmt,
        "-f",
        "rawvideo",
        out_p.to_str().unwrap(),
    ]);
    run_ffmpeg(&args, label);
    fs::read(&out_p).unwrap()
}

#[test]
fn diff_optional_host_ffmpeg_oracle() {
    if !tool_available("ffmpeg", "-version") {
        eprintln!("[skip] ffmpeg not found on $PATH");
        return;
    }
    let dir = ScratchDir::new("ffmpeg-diff");
    let budget = ResourceBudget::default();
    let rgb8 = synth_u8(19, 13, ChannelLayout::Rgb, 0xB001);
    let rgba8 = synth_u8(19, 13, ChannelLayout::Rgba, 0xB002);
    let rgba16 = synth_u16(15, 11, ChannelLayout::Rgba, 0xB003);
    let mut checked = Vec::new();

    // Lossless 8-bit formats decoded by ffmpeg.
    for (name, file, bytes, pix_fmt, expected) in [
        (
            "PNG8",
            "a.png",
            encode_png(&rgba8.spec, &rgba8.data).unwrap(),
            "rgba",
            &rgba8.data,
        ),
        (
            "TIFF8",
            "a.tif",
            encode_tiff(&rgba8.spec, &rgba8.data).unwrap(),
            "rgba",
            &rgba8.data,
        ),
        (
            "WEBP_VP8L",
            "a.webp",
            encode_webp(&rgba8.spec, &rgba8.data).unwrap(),
            "rgba",
            &rgba8.data,
        ),
        (
            "BMP24",
            "a.bmp",
            encode_bmp(&rgb8.spec, &rgb8.data).unwrap(),
            "rgb24",
            &rgb8.data,
        ),
        (
            "TGA32",
            "a.tga",
            encode_tga(&rgba8.spec, &rgba8.data).unwrap(),
            "rgba",
            &rgba8.data,
        ),
        (
            "PPM8",
            "a.ppm",
            encode_pnm(&rgb8.spec, &rgb8.data).unwrap(),
            "rgb24",
            &rgb8.data,
        ),
    ] {
        let p = dir.write(file, &bytes);
        let got = ffmpeg_decode_raw(&dir, &p, pix_fmt, Some(1), &format!("ffmpeg {name}"));
        assert_eq!(&got, expected, "ffmpeg {name} pixel mismatch");
        checked.push(name);
    }
    if ffmpeg_has_codec(" qoi ", true, false) {
        let p = dir.write("a.qoi", &encode_qoi(&rgba8.spec, &rgba8.data).unwrap());
        let got = ffmpeg_decode_raw(&dir, &p, "rgba", Some(1), "ffmpeg QOI");
        assert_eq!(got, rgba8.data, "ffmpeg QOI pixel mismatch");
        checked.push("QOI");
    }

    // 16-bit PNG via rgba64le.
    let p16 = dir.write("a16.png", &encode_png(&rgba16.spec, &rgba16.data).unwrap());
    let got16 = ffmpeg_decode_raw(&dir, &p16, "rgba64le", Some(1), "ffmpeg PNG16");
    assert_eq!(le_bytes_to_u16(&got16), rgba16.samples_u16().unwrap());
    checked.push("PNG16");

    // Multi-frame GIF disposal via ffmpeg.
    let anim = build_disposal_gif();
    let gp = dir.write("anim.gif", &anim);
    let frames = decode_gif_frames(&anim, &budget).unwrap();
    let got_gif = ffmpeg_decode_raw(&dir, &gp, "rgba", None, "ffmpeg GIF");
    let fb = 8 * 6 * 4;
    assert_eq!(got_gif.len(), frames.len() * fb);
    for (i, f) in frames.iter().enumerate() {
        let slice = &got_gif[i * fb..(i + 1) * fb];
        for (px_i, (o, m)) in f
            .image
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .zip(slice.as_chunks::<4>().0)
            .enumerate()
        {
            let (x, y) = (px_i % 8, px_i / 8);
            let in_f4_bg_rect = i == 5 && (1..4).contains(&x) && (2..5).contains(&y);
            if in_f4_bg_rect && o[3] == 0 {
                // `f4` sets `Disposal::Background` without a GCE transparent index: `libimg`,
                // `image` 0.25, and `magick -coalesce` clear to `[0, 0, 0, 0]`, while FFmpeg's
                // `gifdec` restores opaque `global_pal[bg_index]` (`[0, 0, 0, 255]`).
                assert!(
                    m[3] == 0 || *m == [0, 0, 0, 255],
                    "ffmpeg gif f{i} px{px_i}: expected cleared bg, got {m:?}"
                );
            } else {
                assert_eq!(
                    o[3], m[3],
                    "ffmpeg gif f{i} px{px_i} alpha (o={o:?} m={m:?})"
                );
                if o[3] != 0 {
                    assert_eq!(o, m, "ffmpeg gif f{i} px{px_i} rgba");
                }
            }
        }
    }
    checked.push("GIF");

    // Embedded lossy VP8 and VP8X+ALPH vs ffmpeg (swscale bilinear YUV420->RGB vs libwebp fancy).
    let vp8_p = dir.write("vp8.webp", VP8_LOSSY_17X13);
    let ff_vp8 = ffmpeg_decode_raw(&dir, &vp8_p, "rgb24", Some(1), "ffmpeg VP8");
    let our_vp8 = decode_webp(VP8_LOSSY_17X13, &budget).unwrap();
    assert_u8_close(&our_vp8.data, &ff_vp8, 12, 3.0, "ffmpeg VP8");
    let alph_p = dir.write("vp8a.webp", VP8X_ALPH_13X11);
    let ff_alph = ffmpeg_decode_raw(&dir, &alph_p, "rgba", Some(1), "ffmpeg VP8X+ALPH");
    let our_alph = decode_webp(VP8X_ALPH_13X11, &budget).unwrap();
    // FFmpeg's `swscale` left-sited `yuva420p` chroma upsampling differs from `libwebp` (and
    // `libimg`/`magick`, which agree) by up to 21 LSB (mean 4.37) on this 13x11 fixture; alpha
    // is lossless and must match exactly.
    assert_u8_close(&our_alph.data, &ff_alph, 24, 5.0, "ffmpeg VP8X+ALPH");
    for (i, (o, f)) in our_alph
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ff_alph.as_chunks::<4>().0)
        .enumerate()
    {
        assert_eq!(o[3], f[3], "ffmpeg VP8X+ALPH exact alpha px{i}");
    }
    checked.push("WEBP_VP8");

    // OpenEXR F32 unclamped HDR via gbrpf32le (planar G, B, R float32).
    if ffmpeg_has_codec(" exr ", true, false) {
        let (w, h) = (11u32, 7u32);
        let px = (w * h) as usize;
        let mut rng = SplitMix64::new(0xB010);
        let vals: Vec<f32> = (0..px * 3).map(|_| rng.next_f32_range(0.0, 25.0)).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::F32, BitDepth::B32);
        let ep = dir.write("hdr.exr", &encode_exr(&spec, &raw).unwrap());
        let out_p = dir.path("exr.raw");
        run_ffmpeg(
            &[
                "-threads",
                "1",
                "-i",
                ep.to_str().unwrap(),
                "-frames:v",
                "1",
                "-pix_fmt",
                "gbrpf32le",
                "-f",
                "rawvideo",
                out_p.to_str().unwrap(),
            ],
            "ffmpeg EXR",
        );
        let ff_bytes = fs::read(&out_p).unwrap();
        let ff_f: Vec<f32> = ff_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(ff_f.len(), px * 3);
        for i in 0..px {
            let (fg, fb_v, fr) = (ff_f[i], ff_f[px + i], ff_f[2 * px + i]);
            let (er, eg, eb) = (vals[i * 3], vals[i * 3 + 1], vals[i * 3 + 2]);
            assert!((fr - er).abs() <= 1e-4, "ffmpeg exr R[{i}]: {fr} vs {er}");
            assert!((fg - eg).abs() <= 1e-4, "ffmpeg exr G[{i}]: {fg} vs {eg}");
            assert!(
                (fb_v - eb).abs() <= 1e-4,
                "ffmpeg exr B[{i}]: {fb_v} vs {eb}"
            );
        }
        checked.push("EXR_HDR");
    }

    // ffmpeg-encoded MJPEG (4:4:4, 4:2:2, 4:2:0, odd 31x29) -> libimg vs image & ffmpeg.
    let (w, h) = (31u32, 29u32);
    let smooth = synth_smooth_rgb(w, h);
    let sp = dir.write("s.rgb", &smooth);
    for pfmt in ["yuvj444p", "yuvj422p", "yuvj420p"] {
        let jp = dir.path("ff.jpg");
        let lbl = format!("ffmpeg mjpeg {pfmt}");
        run_ffmpeg(
            &[
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "31x29",
                "-i",
                sp.to_str().unwrap(),
                "-frames:v",
                "1",
                "-pix_fmt",
                pfmt,
                "-q:v",
                "3",
                jp.to_str().unwrap(),
            ],
            &lbl,
        );
        let bytes = fs::read(&jp).unwrap();
        let dec = decode_jpeg(&bytes, &budget).unwrap();
        let ref_img = load_image(&bytes, ImageFormat::Jpeg, &lbl);
        assert_u8_close(&dec.data, ref_img.to_rgb8().as_raw(), 4, 1.0, &lbl);
        let ff_rgb = ffmpeg_decode_raw(&dir, &jp, "rgb24", Some(1), &lbl);
        assert_u8_close(&dec.data, &ff_rgb, 12, 3.0, &lbl);
    }
    checked.push("MJPEG");

    // libimg-encoded baseline JPEG (4:4:4, 4:2:0, 4:0:0, odd 31x29) -> ffmpeg vs libimg & image.
    #[cfg(feature = "jpeg_encode")]
    {
        use libimg_codec::{
            JpegEncodeOptions, JpegSubsampling as EncSub, encode_jpeg_with_options,
        };
        let rgb_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        for (tag, sub) in [("444", EncSub::S444), ("420", EncSub::S420)] {
            let lbl = format!("ffmpeg decode libimg jpeg {tag}");
            let bytes = encode_jpeg_with_options(
                &rgb_spec,
                &smooth,
                JpegEncodeOptions {
                    quality: 90,
                    subsampling: sub,
                },
            )
            .unwrap();
            let jp = dir.write(&format!("libimg_{tag}.jpg"), &bytes);
            let dec = decode_jpeg(&bytes, &budget).unwrap();
            let ref_img = load_image(&bytes, ImageFormat::Jpeg, &lbl);
            assert_u8_close(&dec.data, ref_img.to_rgb8().as_raw(), 4, 1.0, &lbl);
            let ff_rgb = ffmpeg_decode_raw(&dir, &jp, "rgb24", Some(1), &lbl);
            assert_u8_close(&dec.data, &ff_rgb, 12, 3.0, &lbl);
        }
        let gray_smooth = synth_smooth_gray(w, h);
        let gray_spec = ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap();
        let g_bytes = encode_jpeg_with_options(
            &gray_spec,
            &gray_smooth,
            JpegEncodeOptions {
                quality: 90,
                subsampling: EncSub::S420,
            },
        )
        .unwrap();
        let gp = dir.write("libimg_400.jpg", &g_bytes);
        let g_dec = decode_jpeg(&g_bytes, &budget).unwrap();
        let ff_gray =
            ffmpeg_decode_raw(&dir, &gp, "gray", Some(1), "ffmpeg decode libimg jpeg 400");
        assert_u8_close(
            &g_dec.data,
            &ff_gray,
            2,
            0.5,
            "ffmpeg decode libimg jpeg 400",
        );
        checked.push("JPEG_ENC");
    }

    // ffmpeg libwebp-encoded lossy VP8 + alpha -> libimg vs image.
    if ffmpeg_has_codec("libwebp", false, true) {
        let wp = dir.path("ff_lossy.webp");
        run_ffmpeg(
            &[
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "31x29",
                "-i",
                sp.to_str().unwrap(),
                "-frames:v",
                "1",
                "-c:v",
                "libwebp",
                "-lossless",
                "0",
                "-quality",
                "80",
                wp.to_str().unwrap(),
            ],
            "ffmpeg libwebp encode",
        );
        let bytes = fs::read(&wp).unwrap();
        let dec = decode_webp(&bytes, &budget).unwrap();
        let ref_img = load_image(&bytes, ImageFormat::WebP, "ffmpeg libwebp");
        assert_eq!(dec.dimensions(), (ref_img.width(), ref_img.height()));
        assert_eq!(dec.pixel_format(), PixelFormat::RGB8);
        assert_u8_close(
            &dec.data,
            &ref_img.to_rgb8().into_raw(),
            1,
            0.05,
            "ffmpeg libwebp",
        );
        checked.push("LIBWEBP");
    }

    eprintln!(
        "[ffmpeg oracle] verified {} formats: {checked:?}",
        checked.len()
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn tiff_cmyk_8_and_16_encode_matches_tiff_crate_oracle() {
    use libimg_codec::{
        TiffCmykOptions, TiffCompression as LibTiffComp, TiffInkSet, encode_tiff_cmyk_with_budget,
    };

    let budget = ResourceBudget::default();
    let (w, h) = (37u32, 29u32);
    let mut cmyk8 = Vec::with_capacity((w * h * 4) as usize);
    let mut cmyk16_samples = Vec::with_capacity((w * h * 4) as usize);
    let mut cmyk16_bytes = Vec::with_capacity((w * h * 8) as usize);
    for y in 0..h {
        for x in 0..w {
            let c = ((x * 7 + y * 3) & 0xFF) as u8;
            let m = ((x * 11 + y * 17) & 0xFF) as u8;
            let yy = ((x * 5 + y * 23) & 0xFF) as u8;
            let k = ((x * 13 + y * 2) & 0xFF) as u8;
            cmyk8.extend_from_slice(&[c, m, yy, k]);
            for (i, v) in [c, m, yy, k].into_iter().enumerate() {
                let s = (u16::from(v) << 8) | (((x + y + i as u32) * 31) as u16 & 0xFF);
                cmyk16_samples.push(s);
                cmyk16_bytes.extend_from_slice(&s.to_ne_bytes());
            }
        }
    }

    let icc: std::sync::Arc<[u8]> = std::sync::Arc::from(b"FAKE-CMYK-ICC-ORACLE-TAG".as_slice());
    let mut spec8 = ImageSpec::new(w, h, PixelFormat::CMYK8).unwrap();
    spec8.color.icc_profile = Some(std::sync::Arc::clone(&icc));
    let mut spec16 = ImageSpec::new(w, h, PixelFormat::CMYK16).unwrap();
    spec16.color.icc_profile = Some(std::sync::Arc::clone(&icc));

    for comp in [
        LibTiffComp::Uncompressed,
        LibTiffComp::Lzw,
        LibTiffComp::Deflate,
        LibTiffComp::PackBits,
    ] {
        let opts = TiffCmykOptions {
            compression: comp,
            ink_set: Some(TiffInkSet::Cmyk),
            ppi: Some(300),
        };
        let enc8 = encode_tiff_cmyk_with_budget(&spec8, &cmyk8, opts, &budget).unwrap();
        let mut td8 = tiff::decoder::Decoder::new(Cursor::new(&enc8)).unwrap();
        assert_eq!(td8.dimensions().unwrap(), (w, h), "cmyk8 {comp:?}");
        assert_eq!(td8.colortype().unwrap(), tiff::ColorType::CMYK(8));
        assert_eq!(
            td8.get_tag_u32(tiff::tags::Tag::PhotometricInterpretation)
                .unwrap(),
            5
        );
        assert_eq!(
            td8.get_tag_u32(tiff::tags::Tag::SamplesPerPixel).unwrap(),
            4
        );
        assert_eq!(td8.get_tag_u32(tiff::tags::Tag::Unknown(332)).unwrap(), 1);
        assert_eq!(
            td8.find_tag_unsigned_vec::<u16>(tiff::tags::Tag::ExtraSamples)
                .unwrap(),
            None
        );
        let tiff::decoder::DecodingResult::U8(raw8) = td8.read_image().unwrap() else {
            panic!("expected U8 CMYK decode for {comp:?}");
        };
        assert_eq!(raw8, cmyk8, "cmyk8 bit-exact mismatch for {comp:?}");

        let enc16 = encode_tiff_cmyk_with_budget(&spec16, &cmyk16_bytes, opts, &budget).unwrap();
        let mut td16 = tiff::decoder::Decoder::new(Cursor::new(&enc16)).unwrap();
        assert_eq!(td16.dimensions().unwrap(), (w, h), "cmyk16 {comp:?}");
        assert_eq!(td16.colortype().unwrap(), tiff::ColorType::CMYK(16));
        assert_eq!(
            td16.get_tag_u32(tiff::tags::Tag::PhotometricInterpretation)
                .unwrap(),
            5
        );
        assert_eq!(
            td16.get_tag_u32(tiff::tags::Tag::SamplesPerPixel).unwrap(),
            4
        );
        assert_eq!(td16.get_tag_u32(tiff::tags::Tag::Unknown(332)).unwrap(), 1);
        assert_eq!(
            td16.find_tag_unsigned_vec::<u16>(tiff::tags::Tag::ExtraSamples)
                .unwrap(),
            None
        );
        let tiff::decoder::DecodingResult::U16(raw16) = td16.read_image().unwrap() else {
            panic!("expected U16 CMYK decode for {comp:?}");
        };
        assert_eq!(
            raw16, cmyk16_samples,
            "cmyk16 bit-exact mismatch for {comp:?}"
        );
    }
}
