#![cfg(all(
    feature = "png",
    feature = "jpeg",
    feature = "pnm",
    feature = "qoi",
    feature = "tiff",
    feature = "webp",
    feature = "exr",
    feature = "gif",
    feature = "dng",
    feature = "bmp",
    feature = "tga",
    feature = "hdr",
    feature = "ico",
    feature = "avif",
    feature = "farbfeld",
    feature = "dds",
    feature = "psd",
))]
#![forbid(unsafe_code)]

//! Canonical format-edge matrix across all 17 decodable container families
//! (18 built-in codec families with headerless packed RAW Bayer):
//! `PNG`, `JPEG`, `TIFF`/`BigTIFF`, `WebP`, `OpenEXR`, `GIF`, `BMP`, `TGA`,
//! `HDR`, `ICO`, `AVIF`, `PNM`/`PAM`, `QOI`, `DNG`, `farbfeld`, `DDS`, and
//! `PSD`/`PSB`, plus `JXL` container preflight/unsupported handling and
//! non-seekable chunked stream parity.

mod common;

use std::borrow::Cow;
use std::io::Cursor;
use std::sync::Arc;

use common::{
    ChunkedReader, ChunkedSeekReader, VP8_LOSSY_17X13, VP8X_ALPH_13X11,
    assert_chunked_source_parity, assert_row_stream_parity, assert_seekable_stream_parity,
    extract_webp_chunk, make_webp_container, read_all_rows, riff_chunk,
};
use exr::prelude::{
    AnyChannel, AnyChannels, Blocks, Compression, Encoding, FlatSamples, Image as ExrImage,
    ImageAttributes, IntegerBounds, Layer, LayerAttributes, Text, Vec2, WritableImage,
    f16 as ExrF16,
};
use image::{
    AnimationDecoder as _, DynamicImage, ImageDecoder as _, ImageFormat, ImageReader,
    metadata::Orientation,
};
use libimg_codec::stream::{open_seekable_stream_decoder, open_stream_decoder};
use libimg_codec::{
    AvifBitDepth, AvifEncodeOptions, CodecFormat, ContainerKind, DecodedImage, IcoEntryInput,
    IcoPayloadFormat, PREFLIGHT_HEADER_WINDOW, check_container_preflight, check_source_preflight,
    decode_auto, decode_avif, decode_bmp, decode_dng, decode_exr, decode_gif, decode_gif_frames,
    decode_hdr, decode_ico, decode_ico_entries, decode_jpeg, decode_png, decode_pnm, decode_qoi,
    decode_tga, decode_tiff, decode_tiff_pages, decode_webp, decode_webp_frames, develop_dng,
    encode_avif_with_options, encode_bmp, encode_dds, encode_dng, encode_exr, encode_farbfeld,
    encode_gif, encode_hdr, encode_ico_entries, encode_png, encode_pnm, encode_qoi, encode_tga,
    encode_tiff, encode_webp, sniff_container,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, CfaPattern, ChannelLayout, Cicp, ImageSpec, ImgError,
    PixelFormat, Primaries, ResourceBudget, SampleType, TransferFn,
};
use libimg_io::StreamSource;
use libimg_raw::{DevelopParams, DngMetadata, DngWriteOptions, RawMosaicBuffer};
use libimg_test::containers::{
    JpegMode, JpegSubsampling, PngEncodeOptions, encode_jpeg_synthetic, encode_pbm_p1,
    encode_pbm_p4, encode_png_adam7, encode_png_custom, png_chunk_crc, zlib_compress,
};
use libimg_test::generators::SplitMix64;
use tiff::encoder::{TiffEncoder, colortype};

fn load_image(bytes: &[u8], fmt: ImageFormat, label: &str) -> DynamicImage {
    ImageReader::with_format(Cursor::new(bytes), fmt)
        .decode()
        .unwrap_or_else(|e| panic!("{label}: image-rs decode failed: {e}"))
}

fn assert_matches_image(dec: &DecodedImage, img: &DynamicImage, label: &str) {
    assert_eq!(
        (dec.width(), dec.height()),
        (img.width(), img.height()),
        "{label}: dims"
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
            let a = dec.samples_f32().unwrap();
            let b = img.to_rgb32f();
            assert_eq!(a.len(), b.len(), "{label}: len");
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}]: {x} vs {y}");
            }
        }
        (SampleType::F32, ChannelLayout::Rgba) => {
            let a = dec.samples_f32().unwrap();
            let b = img.to_rgba32f();
            assert_eq!(a.len(), b.len(), "{label}: len");
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}]: {x} vs {y}");
            }
        }
        other => panic!("{label}: unexpected {other:?}"),
    }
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

/// Insert a PNG chunk immediately after `IHDR` (before `PLTE` and `IDAT`).
fn inject_png_chunk_after_ihdr(png: &[u8], chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png[12..16], b"IHDR");
    let ihdr_end = 8 + 4 + 4 + 13 + 4;
    let mut out = Vec::with_capacity(png.len() + payload.len() + 12);
    out.extend_from_slice(&png[..ihdr_end]);
    out.extend_from_slice(&png_chunk_crc(chunk_type, payload));
    out.extend_from_slice(&png[ihdr_end..]);
    out
}

#[test]
fn edge_png_suite_depths_adam7_trns_and_color_chunks() {
    let budget = ResourceBudget::default();
    let dims = [
        (1u32, 1u32),
        (1, 7),
        (7, 1),
        (2, 3),
        (3, 5),
        (4, 4),
        (5, 8),
        (9, 9),
        (17, 13),
    ];
    let combos: &[(png::ColorType, png::BitDepth, u8, usize)] = &[
        (png::ColorType::Grayscale, png::BitDepth::One, 1, 1),
        (png::ColorType::Grayscale, png::BitDepth::Two, 2, 1),
        (png::ColorType::Grayscale, png::BitDepth::Four, 4, 1),
        (png::ColorType::Grayscale, png::BitDepth::Eight, 8, 1),
        (png::ColorType::Grayscale, png::BitDepth::Sixteen, 16, 1),
        (png::ColorType::Rgb, png::BitDepth::Eight, 8, 3),
        (png::ColorType::Rgb, png::BitDepth::Sixteen, 16, 3),
        (png::ColorType::Indexed, png::BitDepth::One, 1, 1),
        (png::ColorType::Indexed, png::BitDepth::Two, 2, 1),
        (png::ColorType::Indexed, png::BitDepth::Four, 4, 1),
        (png::ColorType::Indexed, png::BitDepth::Eight, 8, 1),
        (png::ColorType::GrayscaleAlpha, png::BitDepth::Eight, 8, 2),
        (
            png::ColorType::GrayscaleAlpha,
            png::BitDepth::Sixteen,
            16,
            2,
        ),
        (png::ColorType::Rgba, png::BitDepth::Eight, 8, 4),
        (png::ColorType::Rgba, png::BitDepth::Sixteen, 16, 4),
    ];

    let mut rng = SplitMix64::new(0xE001);
    let full_pal: Vec<u8> = (0..256 * 3).map(|_| rng.next_u8()).collect();
    let full_trns: Vec<u8> = (0..256).map(|i| ((i * 73) & 0xFF) as u8).collect();

    for &(w, h) in &dims {
        for &(ct, bd, bits, ch) in combos {
            let px = (w * h) as usize;
            let raw = if bits < 8 {
                let vals: Vec<u8> = (0..px).map(|i| (i as u8) ^ rng.next_u8()).collect();
                pack_subbyte_rows(w, h, bits, &vals)
            } else {
                let bps = usize::from(bits) / 8;
                (0..px * ch * bps).map(|_| rng.next_u8()).collect()
            };
            let n_pal = if ct == png::ColorType::Indexed {
                1usize << bits
            } else {
                0
            };
            let pal = (n_pal > 0).then(|| &full_pal[..n_pal * 3]);

            let trns_cases: Vec<Option<&[u8]>> = match ct {
                png::ColorType::Indexed => {
                    vec![
                        None,
                        Some(&full_trns[..n_pal.div_ceil(2)]),
                        Some(&full_trns[..n_pal]),
                    ]
                }
                png::ColorType::Grayscale => vec![None, Some(&[0, 1][..])],
                png::ColorType::Rgb if bits == 8 => vec![None, Some(&[0, 10, 0, 20, 0, 30][..])],
                png::ColorType::Rgb => vec![None, Some(&[0, 1, 0, 2, 0, 3][..])],
                _ => vec![None],
            };

            for (ti, trns) in trns_cases.into_iter().enumerate() {
                let opts = PngEncodeOptions {
                    width: w,
                    height: h,
                    color_type: ct,
                    bit_depth: bd,
                    filter: png::Filter::Paeth,
                    palette: pal,
                    trns,
                };
                let flat = encode_png_custom(&opts, &raw);
                let adam7 = encode_png_adam7(&opts, &raw);
                let lbl = format!("png {ct:?} {bits}b {w}x{h} t={ti}");

                let dec_flat = decode_png(&flat, &budget)
                    .unwrap_or_else(|e| panic!("{lbl} flat decode failed: {e}"));
                let dec_a7 = decode_png(&adam7, &budget)
                    .unwrap_or_else(|e| panic!("{lbl} adam7 decode failed: {e}"));
                assert_eq!(dec_flat.spec, dec_a7.spec, "{lbl}: flat vs adam7 spec");
                assert_eq!(dec_flat.data, dec_a7.data, "{lbl}: flat vs adam7 pixels");
                assert_matches_image(&dec_a7, &load_image(&adam7, ImageFormat::Png, &lbl), &lbl);

                if (w, h) == (1, 1) || (w, h) == (17, 13) {
                    assert_row_stream_parity(&flat, &dec_flat, &budget, 7, 0, &lbl);
                    // Adam7 row streaming either matches identically or returns Unsupported.
                    match open_stream_decoder(ChunkedReader::new(&adam7, 7), &budget) {
                        Ok(mut sdec) => {
                            assert_eq!(read_all_rows(&mut sdec).unwrap(), dec_a7.data, "{lbl}");
                        }
                        Err(ImgError::UnsupportedFeature { .. }) => {}
                        Err(other) => panic!("{lbl}: unexpected adam7 stream err: {other}"),
                    }
                }
            }
        }
    }

    // gAMA, cICP, and iCCP (including combined before PLTE on an indexed PNG).
    let idx_raw = vec![0u8, 1, 2, 3, 3, 2, 1, 0];
    let base_idx = encode_png_custom(
        &PngEncodeOptions {
            width: 4,
            height: 2,
            color_type: png::ColorType::Indexed,
            bit_depth: png::BitDepth::Eight,
            filter: png::Filter::NoFilter,
            palette: Some(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 200, 210, 220]),
            trns: Some(&[0, 128]),
        },
        &idx_raw,
    );
    let base_dec = decode_png(&base_idx, &budget).unwrap();

    for gamma in [45_455u32, 100_000, 50_000] {
        let with_gama = inject_png_chunk_after_ihdr(&base_idx, b"gAMA", &gamma.to_be_bytes());
        let dec = decode_png(&with_gama, &budget).unwrap();
        assert_eq!(
            dec.data, base_dec.data,
            "gAMA={gamma} must not alter raw code values"
        );
        assert_row_stream_parity(&with_gama, &dec, &budget, 5, 0, "png gAMA");
    }

    for (cicp, exp_prim, exp_tf) in [
        (Cicp::SRGB, Primaries::Srgb, TransferFn::Srgb),
        (Cicp::DISPLAY_P3, Primaries::DisplayP3, TransferFn::Srgb),
        (Cicp::REC2020_PQ, Primaries::Rec2020, TransferFn::Pq),
        (Cicp::REC2020_HLG, Primaries::Rec2020, TransferFn::Hlg),
        (
            Cicp {
                color_primaries: 1,
                transfer_characteristics: 13,
                matrix_coefficients: 0,
                full_range: false,
            },
            Primaries::Srgb,
            TransferFn::Srgb,
        ),
    ] {
        let payload = [
            cicp.color_primaries,
            cicp.transfer_characteristics,
            cicp.matrix_coefficients,
            u8::from(cicp.full_range),
        ];
        let with_cicp = inject_png_chunk_after_ihdr(&base_idx, b"cICP", &payload);
        let dec = decode_png(&with_cicp, &budget).unwrap();
        assert_eq!(dec.spec.color.cicp, Some(cicp));
        assert_eq!(dec.spec.color.primaries, exp_prim);
        assert_eq!(dec.spec.color.transfer, exp_tf);
        assert_eq!(dec.data, base_dec.data);
        assert_row_stream_parity(&with_cicp, &dec, &budget, 6, 0, "png cICP");
    }

    // Valid iCCP + cICP + gAMA combined, plus encode_png roundtrip of iCCP & cICP.
    // ICC.1 / ISO 15076-1 stores the declared profile size in big-endian bytes 0..4.
    let mut fake_icc: Vec<u8> = (0..256).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
    fake_icc[0..4].copy_from_slice(&(256u32).to_be_bytes());
    let mut iccp_payload = b"TestProfile\0\0".to_vec();
    iccp_payload.extend_from_slice(&zlib_compress(&fake_icc));
    let combined = inject_png_chunk_after_ihdr(
        &inject_png_chunk_after_ihdr(
            &inject_png_chunk_after_ihdr(&base_idx, b"gAMA", &45_455u32.to_be_bytes()),
            b"iCCP",
            &iccp_payload,
        ),
        b"cICP",
        &[12, 13, 0, 1],
    );
    let dec_comb = decode_png(&combined, &budget).unwrap();
    assert_eq!(dec_comb.spec.color.cicp, Some(Cicp::DISPLAY_P3));
    assert_eq!(
        dec_comb.spec.color.icc_profile.as_deref(),
        Some(fake_icc.as_slice())
    );
    assert_eq!(dec_comb.data, base_dec.data);
    assert_row_stream_parity(&combined, &dec_comb, &budget, 9, 0, "png gAMA+cICP+iCCP");

    let reenc = encode_png(&dec_comb.spec, &dec_comb.data).unwrap();
    let redec = decode_png(&reenc, &budget).unwrap();
    assert_eq!(redec.spec.color.cicp, Some(Cicp::DISPLAY_P3));
    assert_eq!(
        redec.spec.color.icc_profile,
        Some(Arc::from(fake_icc.as_slice()))
    );

    // Malformed & oversized iCCP rejected.
    let bad_nul = inject_png_chunk_after_ihdr(&base_idx, b"iCCP", b"nonulhere");
    assert!(decode_png(&bad_nul, &budget).is_err());
    let bad_method = inject_png_chunk_after_ihdr(&base_idx, b"iCCP", b"p\0\x01\x78\x9c");
    assert!(decode_png(&bad_method, &budget).is_err());
    let bad_zlib = inject_png_chunk_after_ihdr(&base_idx, b"iCCP", b"p\0\0\xff\xff\xff\xff");
    assert!(decode_png(&bad_zlib, &budget).is_err());

    let mut lying_icc = fake_icc.clone();
    lying_icc[0..4].copy_from_slice(&(64u32 * 1024 * 1024).to_be_bytes());
    let mut lying_iccp = b"Lie\0\0".to_vec();
    lying_iccp.extend_from_slice(&zlib_compress(&lying_icc));
    let lying_png = inject_png_chunk_after_ihdr(&base_idx, b"iCCP", &lying_iccp);
    assert!(matches!(
        decode_png(&lying_png, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    let mut bomb_iccp = b"Big\0\0".to_vec();
    bomb_iccp.extend_from_slice(&zlib_compress(&vec![0u8; 4096]));
    let bomb_png = inject_png_chunk_after_ihdr(&base_idx, b"iCCP", &bomb_iccp);
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 512,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_png(&bomb_png, &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
}

fn build_exif_app1(orientation: u16, big_endian: bool) -> Vec<u8> {
    let u16b = |v: u16| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let u32b = |v: u32| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let mut payload = b"Exif\0\0".to_vec();
    payload.extend_from_slice(if big_endian { b"MM" } else { b"II" });
    payload.extend_from_slice(&u16b(42));
    payload.extend_from_slice(&u32b(8)); // IFD0 offset
    payload.extend_from_slice(&u16b(1)); // 1 entry
    payload.extend_from_slice(&u16b(0x0112)); // Orientation tag
    payload.extend_from_slice(&u16b(3)); // SHORT
    payload.extend_from_slice(&u32b(1)); // count = 1
    payload.extend_from_slice(&u16b(orientation));
    payload.extend_from_slice(&[0, 0]); // pad to 4 bytes
    payload.extend_from_slice(&u32b(0)); // next IFD = 0

    let mut seg = vec![0xFF, 0xE1];
    seg.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    seg.extend_from_slice(&payload);
    seg
}

fn inject_jpeg_segment_after_soi(jpg: &[u8], seg: &[u8]) -> Vec<u8> {
    assert_eq!(&jpg[..2], &[0xFF, 0xD8]);
    let mut out = Vec::with_capacity(jpg.len() + seg.len());
    out.extend_from_slice(&jpg[..2]);
    out.extend_from_slice(seg);
    out.extend_from_slice(&jpg[2..]);
    out
}

#[test]
fn edge_jpeg_dri_non_mcu_and_exif_orientations() {
    let budget = ResourceBudget::default();
    let dims = [
        (1u16, 1u16),
        (1, 17),
        (17, 1),
        (8, 8),
        (9, 9),
        (16, 16),
        (17, 17),
        (31, 29),
        (33, 25),
    ];
    for &(w, h) in &dims {
        let mut rng = SplitMix64::new(0xE100 + u64::from(w) * 97 + u64::from(h));
        let rgb: Vec<u8> = (0..usize::from(w) * usize::from(h) * 3)
            .map(|_| rng.next_u8())
            .collect();
        let gray: Vec<u8> = (0..usize::from(w) * usize::from(h))
            .map(|_| rng.next_u8())
            .collect();
        for sub in [
            JpegSubsampling::Y8,
            JpegSubsampling::S444,
            JpegSubsampling::S422,
            JpegSubsampling::S420,
        ] {
            let px = if sub == JpegSubsampling::Y8 {
                &gray
            } else {
                &rgb
            };
            for mode in [JpegMode::BaselineSof0, JpegMode::ProgressiveSof2] {
                let base = encode_jpeg_synthetic(w, h, sub, mode, 0, px);
                let base_dec = decode_jpeg(&base, &budget).unwrap();
                // DRI restart markers must not change the decoded raster (including RST0..RST7 wrap).
                for dri in [1u16, 2, 3, 7, 16] {
                    let jpg = encode_jpeg_synthetic(w, h, sub, mode, dri, px);
                    let lbl = format!("jpeg {sub:?} {mode:?} {w}x{h} dri={dri}");
                    let dec = decode_jpeg(&jpg, &budget).unwrap_or_else(|e| panic!("{lbl}: {e}"));
                    assert_eq!(dec.data, base_dec.data, "{lbl}: DRI altered pixels");
                }
            }
        }
    }

    // Explicit DRI=0 marker (disables restarts) right after SOI.
    let rgb_31x29: Vec<u8> = (0..31 * 29 * 3).map(|i| ((i * 29) & 0xFF) as u8).collect();
    let base = encode_jpeg_synthetic(
        31,
        29,
        JpegSubsampling::S420,
        JpegMode::BaselineSof0,
        0,
        &rgb_31x29,
    );
    let base_dec = decode_jpeg(&base, &budget).unwrap();
    let base_rep = check_container_preflight(&base, &budget).unwrap();
    let dri0 = inject_jpeg_segment_after_soi(&base, &[0xFF, 0xDD, 0x00, 0x04, 0x00, 0x00]);
    assert_eq!(decode_jpeg(&dri0, &budget).unwrap().data, base_dec.data);

    // EXIF APP1 orientation tags 1..=8 (LE and BE) + out-of-range 0 and 9.
    for big_endian in [false, true] {
        for orient in 1u16..=8 {
            let app1 = build_exif_app1(orient, big_endian);
            let jpg = inject_jpeg_segment_after_soi(&base, &app1);
            // Confirm our synthetic EXIF tag is genuinely parsed by image-rs.
            let mut idec = image::codecs::jpeg::JpegDecoder::new(Cursor::new(&jpg)).unwrap();
            let parsed = idec.orientation().unwrap();
            assert_eq!(
                parsed,
                Orientation::from_exif(orient as u8).unwrap(),
                "exif fixture orient={orient} be={big_endian}"
            );
            let rep = check_container_preflight(&jpg, &budget).unwrap();
            assert!(
                rep.metadata_bytes > base_rep.metadata_bytes,
                "preflight must account for EXIF APP1 bytes"
            );
            // decode_jpeg returns coded (unrotated) raster matching base & raw image-rs.
            let (fmt, dec) = decode_auto(&jpg, &budget).unwrap();
            assert_eq!(fmt, CodecFormat::Jpeg);
            assert_eq!(dec.dimensions(), (31, 29));
            assert_eq!(dec.data, base_dec.data);
        }
        for bad_orient in [0u16, 9] {
            let jpg =
                inject_jpeg_segment_after_soi(&base, &build_exif_app1(bad_orient, big_endian));
            assert_eq!(decode_jpeg(&jpg, &budget).unwrap().data, base_dec.data);
        }
    }

    // APP1 EXIF + APP2 ICC_PROFILE + COM marker together.
    let icc_bytes = b"synthetic-jpeg-icc-profile-payload-0123456789";
    let mut app2_body = b"ICC_PROFILE\0\x01\x01".to_vec();
    app2_body.extend_from_slice(icc_bytes);
    let mut app2 = vec![0xFF, 0xE2];
    app2.extend_from_slice(&((app2_body.len() + 2) as u16).to_be_bytes());
    app2.extend_from_slice(&app2_body);
    let com = b"\xFF\xFE\x00\x08hello!";
    let rich = inject_jpeg_segment_after_soi(
        &inject_jpeg_segment_after_soi(&inject_jpeg_segment_after_soi(&base, com), &app2),
        &build_exif_app1(6, true),
    );
    let dec_rich = decode_jpeg(&rich, &budget).unwrap();
    assert_eq!(dec_rich.data, base_dec.data);
    assert_eq!(
        dec_rich.spec.color.icc_profile.as_deref(),
        Some(&icc_bytes[..])
    );
}

struct TiffSpec<'a> {
    width: u32,
    height: u32,
    bits_per_sample: u16,
    samples_per_pixel: u16,
    photometric: u16,
    planar_config: u16,
    rows_per_strip: u32,
    sample_format: Option<u16>,
    extra_samples: Option<u16>,
    big_endian: bool,
    bigtiff: bool,
    strips: &'a [Vec<u8>],
}

fn build_raw_tiff(s: &TiffSpec<'_>) -> Vec<u8> {
    let be = s.big_endian;
    let u16b = |v: u16| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    let u32b = |v: u32| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    let u64b = |v: u64| if be { v.to_be_bytes() } else { v.to_le_bytes() };

    let hdr_len = if s.bigtiff { 16usize } else { 8usize };
    let mut strip_offsets = Vec::with_capacity(s.strips.len());
    let mut strip_counts = Vec::with_capacity(s.strips.len());
    let mut cur = hdr_len;
    for st in s.strips {
        strip_offsets.push(cur as u64);
        strip_counts.push(st.len() as u64);
        cur += st.len();
    }
    if !cur.is_multiple_of(2) {
        cur += 1;
    }
    let ifd_offset = cur;

    let shorts = |vals: &[u16]| -> (u16, u64, Vec<u8>) {
        (
            3,
            vals.len() as u64,
            vals.iter().flat_map(|&v| u16b(v)).collect(),
        )
    };
    let longs = |vals: &[u32]| -> (u16, u64, Vec<u8>) {
        (
            4,
            vals.len() as u64,
            vals.iter().flat_map(|&v| u32b(v)).collect(),
        )
    };
    let offs_entry = |vals: &[u64]| -> (u16, u64, Vec<u8>) {
        if s.bigtiff {
            (
                16,
                vals.len() as u64,
                vals.iter().flat_map(|&v| u64b(v)).collect(),
            )
        } else {
            (
                4,
                vals.len() as u64,
                vals.iter().flat_map(|&v| u32b(v as u32)).collect(),
            )
        }
    };

    type TiffTagValue = (u16, u64, Vec<u8>);
    let bps_vec = vec![s.bits_per_sample; usize::from(s.samples_per_pixel)];
    let mut tags: Vec<(u16, TiffTagValue)> = vec![
        (256, longs(&[s.width])),
        (257, longs(&[s.height])),
        (258, shorts(&bps_vec)),
        (259, shorts(&[1])), // Uncompressed
        (262, shorts(&[s.photometric])),
        (273, offs_entry(&strip_offsets)),
        (277, shorts(&[s.samples_per_pixel])),
        (278, longs(&[s.rows_per_strip])),
        (279, offs_entry(&strip_counts)),
        (284, shorts(&[s.planar_config])),
    ];
    if let Some(es) = s.extra_samples {
        tags.push((338, shorts(&[es])));
    }
    if let Some(sf) = s.sample_format {
        let sf_vec = vec![sf; usize::from(s.samples_per_pixel)];
        tags.push((339, shorts(&sf_vec)));
    }
    tags.sort_by_key(|t| t.0);

    let mut out = Vec::new();
    out.extend_from_slice(if be { b"MM" } else { b"II" });
    if s.bigtiff {
        out.extend_from_slice(&u16b(43));
        out.extend_from_slice(&u16b(8));
        out.extend_from_slice(&u16b(0));
        out.extend_from_slice(&u64b(ifd_offset as u64));
    } else {
        out.extend_from_slice(&u16b(42));
        out.extend_from_slice(&u32b(ifd_offset as u32));
    }
    for st in s.strips {
        out.extend_from_slice(st);
    }
    while out.len() < ifd_offset {
        out.push(0);
    }

    let inline_cap = if s.bigtiff { 8usize } else { 4usize };
    let ifd_size = if s.bigtiff {
        8 + tags.len() * 20 + 8
    } else {
        2 + tags.len() * 12 + 4
    };
    let mut extra = Vec::new();
    let extra_base = ifd_offset + ifd_size;

    if s.bigtiff {
        out.extend_from_slice(&u64b(tags.len() as u64));
    } else {
        out.extend_from_slice(&u16b(tags.len() as u16));
    }
    for (tag, (ftype, count, raw)) in &tags {
        out.extend_from_slice(&u16b(*tag));
        out.extend_from_slice(&u16b(*ftype));
        if s.bigtiff {
            out.extend_from_slice(&u64b(*count));
        } else {
            out.extend_from_slice(&u32b(*count as u32));
        }
        if raw.len() <= inline_cap {
            out.extend_from_slice(raw);
            out.resize(out.len() + (inline_cap - raw.len()), 0);
        } else {
            if !extra.len().is_multiple_of(2) {
                extra.push(0);
            }
            let off = (extra_base + extra.len()) as u64;
            extra.extend_from_slice(raw);
            if s.bigtiff {
                out.extend_from_slice(&u64b(off));
            } else {
                out.extend_from_slice(&u32b(off as u32));
            }
        }
    }
    if s.bigtiff {
        out.extend_from_slice(&u64b(0));
    } else {
        out.extend_from_slice(&u32b(0));
    }
    out.extend_from_slice(&extra);
    out
}

#[test]
fn edge_tiff_bigtiff_multipage_planar_and_sample_format() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0xE200);

    // BigTIFF LE (via TiffEncoder::new_big) & multi-page mixed dims/formats.
    let p0_gray8: Vec<u8> = (0..5 * 3).map(|_| rng.next_u8()).collect();
    let p1_rgb16: Vec<u16> = (0..11 * 7 * 3)
        .map(|_| (rng.next_u32() & 0xFFFF) as u16)
        .collect();
    let p2_rgba8: Vec<u8> = (0..4 * 9 * 4).map(|_| rng.next_u8()).collect();
    let p3_rgb32f: Vec<f32> = (0..3 * 2 * 3)
        .map(|_| rng.next_f32_range(-1.5, 8.0))
        .collect();

    for is_big in [false, true] {
        let mut buf = Vec::new();
        if is_big {
            let mut enc = TiffEncoder::new_big(Cursor::new(&mut buf)).unwrap();
            enc.write_image::<colortype::Gray8>(5, 3, &p0_gray8)
                .unwrap();
            enc.write_image::<colortype::RGB16>(11, 7, &p1_rgb16)
                .unwrap();
            enc.write_image::<colortype::RGBA8>(4, 9, &p2_rgba8)
                .unwrap();
            enc.write_image::<colortype::RGB32Float>(3, 2, &p3_rgb32f)
                .unwrap();
        } else {
            let mut enc = TiffEncoder::new(Cursor::new(&mut buf)).unwrap();
            enc.write_image::<colortype::Gray8>(5, 3, &p0_gray8)
                .unwrap();
            enc.write_image::<colortype::RGB16>(11, 7, &p1_rgb16)
                .unwrap();
            enc.write_image::<colortype::RGBA8>(4, 9, &p2_rgba8)
                .unwrap();
            enc.write_image::<colortype::RGB32Float>(3, 2, &p3_rgb32f)
                .unwrap();
        }
        let first = decode_tiff(&buf, &budget).unwrap();
        assert_eq!(first.frame_count(), 4, "big={is_big}");
        assert_eq!(first.data, p0_gray8);
        assert_seekable_stream_parity(&buf, &first, &budget, 13, &format!("tiff mp big={is_big}"));

        let pages = decode_tiff_pages(&buf, &budget).unwrap();
        assert_eq!(pages.len(), 4);
        assert_eq!(pages[0].data, p0_gray8);
        assert_eq!(pages[1].samples_u16().unwrap(), p1_rgb16);
        assert_eq!(pages[2].data, p2_rgba8);
        assert_eq!(pages[3].samples_f32().unwrap(), p3_rgb32f);

        let tight_frames = ResourceBudget {
            max_frames: 3,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            decode_tiff_pages(&buf, &tight_frames),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::Frames,
                ..
            })
        ));
    }

    // Hand-crafted BigTIFF big-endian (MM 00 43) RGB16 17x13 with LONG8 offsets.
    let rgb16_vals: Vec<u16> = (0..17 * 13 * 3)
        .map(|_| (rng.next_u32() & 0xFFFF) as u16)
        .collect();
    let rgb16_be: Vec<u8> = rgb16_vals.iter().flat_map(|v| v.to_be_bytes()).collect();
    let bt_be = build_raw_tiff(&TiffSpec {
        width: 17,
        height: 13,
        bits_per_sample: 16,
        samples_per_pixel: 3,
        photometric: 2,
        planar_config: 1,
        rows_per_strip: 13,
        sample_format: None, // omitted -> defaults to Uint
        extra_samples: None,
        big_endian: true,
        bigtiff: true,
        strips: &[rgb16_be],
    });
    assert_eq!(&bt_be[..4], &[b'M', b'M', 0, 43]);
    let dec_bt_be = decode_tiff(&bt_be, &budget).unwrap();
    assert_eq!(dec_bt_be.samples_u16().unwrap(), rgb16_vals);
    assert_matches_image(
        &dec_bt_be,
        &load_image(&bt_be, ImageFormat::Tiff, "bt_be"),
        "bt_be",
    );
    assert_seekable_stream_parity(&bt_be, &dec_bt_be, &budget, 17, "bt_be");

    // Planar (PlanarConfiguration=2) vs chunky (1), multi-strip (rps=2 on 7x5 odd dims).
    let (w, h, rps) = (7u32, 5u32, 2u32);
    for (bps, spp, sf, es, label) in [
        (8u16, 3u16, None, None, "rgb8"),
        (8, 4, None, Some(2u16), "rgba8"),
        (16, 3, None, None, "rgb16"),
        (16, 4, Some(1u16), Some(2u16), "rgba16"),
        (32, 3, Some(3u16), None, "rgb32f"),
    ] {
        let sample_bytes = usize::from(bps) / 8;
        let ch = usize::from(spp);
        let mut interleaved = Vec::with_capacity((w * h) as usize * ch * sample_bytes);
        for _ in 0..(w * h) as usize * ch {
            match bps {
                8 => interleaved.push(rng.next_u8()),
                16 => {
                    interleaved.extend_from_slice(&((rng.next_u32() & 0xFFFF) as u16).to_le_bytes())
                }
                32 => interleaved.extend_from_slice(&rng.next_f32_range(-2.0, 9.0).to_le_bytes()),
                _ => unreachable!(),
            }
        }
        let mut chunky_strips = Vec::new();
        for y0 in (0..h).step_by(rps as usize) {
            let y1 = (y0 + rps).min(h);
            let row_b = (w as usize) * ch * sample_bytes;
            chunky_strips.push(interleaved[y0 as usize * row_b..y1 as usize * row_b].to_vec());
        }
        let mut planar_strips = Vec::new();
        for c in 0..ch {
            for y0 in (0..h).step_by(rps as usize) {
                let y1 = (y0 + rps).min(h);
                let mut st = Vec::new();
                for y in y0..y1 {
                    for x in 0..w {
                        let base = (((y * w + x) as usize) * ch + c) * sample_bytes;
                        st.extend_from_slice(&interleaved[base..base + sample_bytes]);
                    }
                }
                planar_strips.push(st);
            }
        }
        let chunky = build_raw_tiff(&TiffSpec {
            width: w,
            height: h,
            bits_per_sample: bps,
            samples_per_pixel: spp,
            photometric: 2,
            planar_config: 1,
            rows_per_strip: rps,
            sample_format: sf,
            extra_samples: es,
            big_endian: false,
            bigtiff: false,
            strips: &chunky_strips,
        });
        let planar = build_raw_tiff(&TiffSpec {
            width: w,
            height: h,
            bits_per_sample: bps,
            samples_per_pixel: spp,
            photometric: 2,
            planar_config: 2,
            rows_per_strip: rps,
            sample_format: sf,
            extra_samples: es,
            big_endian: false,
            bigtiff: false,
            strips: &planar_strips,
        });
        let dec_c = decode_tiff(&chunky, &budget).unwrap();
        let dec_p =
            decode_tiff(&planar, &budget).unwrap_or_else(|e| panic!("planar {label} failed: {e}"));
        assert_eq!(dec_p.spec, dec_c.spec, "planar vs chunky spec {label}");
        assert_eq!(dec_p.data, dec_c.data, "planar vs chunky data {label}");
        assert_matches_image(
            &dec_p,
            &load_image(&planar, ImageFormat::Tiff, &format!("planar {label}")),
            &format!("planar {label}"),
        );
        assert_seekable_stream_parity(&chunky, &dec_c, &budget, 11, &format!("chunky {label}"));
        match open_seekable_stream_decoder(ChunkedSeekReader::new(&planar, 11), &budget) {
            Ok(mut sd) => assert_eq!(read_all_rows(&mut sd).unwrap(), dec_p.data),
            Err(ImgError::UnsupportedFeature { .. }) => {}
            Err(other) => panic!("planar {label} stream err: {other}"),
        }
    }

    // Omitted & invalid SampleFormat rules (TIFF 6.0 §8: omitted defaults to Uint=1).
    let g8_omit = build_raw_tiff(&TiffSpec {
        width: 3,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        photometric: 1,
        planar_config: 1,
        rows_per_strip: 2,
        sample_format: None,
        extra_samples: None,
        big_endian: false,
        bigtiff: false,
        strips: &[vec![1, 2, 3, 4, 5, 6]],
    });
    assert_eq!(
        decode_tiff(&g8_omit, &budget).unwrap().data,
        [1, 2, 3, 4, 5, 6]
    );

    // 32-bit with omitted SampleFormat defaults to Uint -> must NOT be decoded as F32.
    let f_strip: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for (bps, sf, strip) in [
        (32u16, None, f_strip.clone()),
        (32, Some(1), f_strip.clone()),
        (8, Some(2), vec![1u8, 2, 3, 4]),
        (16, Some(2), vec![0u8; 8]),
        (16, Some(3), vec![0u8; 8]),
    ] {
        let t = build_raw_tiff(&TiffSpec {
            width: 2,
            height: 2,
            bits_per_sample: bps,
            samples_per_pixel: 1,
            photometric: 1,
            planar_config: 1,
            rows_per_strip: 2,
            sample_format: sf,
            extra_samples: None,
            big_endian: false,
            bigtiff: false,
            strips: &[strip],
        });
        assert!(
            matches!(
                decode_tiff(&t, &budget),
                Err(ImgError::UnsupportedFeature { .. })
            ),
            "expected Unsupported for bps={bps} sf={sf:?}"
        );
    }
    let g32_fp = build_raw_tiff(&TiffSpec {
        width: 2,
        height: 2,
        bits_per_sample: 32,
        samples_per_pixel: 1,
        photometric: 1,
        planar_config: 1,
        rows_per_strip: 2,
        sample_format: Some(3),
        extra_samples: None,
        big_endian: false,
        bigtiff: false,
        strips: &[f_strip],
    });
    assert_eq!(
        decode_tiff(&g32_fp, &budget)
            .unwrap()
            .samples_f32()
            .unwrap(),
        [1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn edge_webp_vp8_vp8l_alph_and_anmf() {
    let budget = ResourceBudget::default();
    let vp8_17x13 = extract_webp_chunk(VP8_LOSSY_17X13, b"VP8 ");

    let assert_rgba_tol = |actual: &[u8], expected: &[u8], rgb_tol: u8, a_tol: u8, lbl: &str| {
        assert_eq!(actual.len(), expected.len(), "{lbl}: len");
        for (i, (a, e)) in actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0)
            .enumerate()
        {
            for c in 0..3 {
                assert!(
                    a[c].abs_diff(e[c]) <= rgb_tol,
                    "{lbl} px{i} ch{c}: got {}, expected {} (tol {rgb_tol})",
                    a[c],
                    e[c]
                );
            }
            assert!(
                a[3].abs_diff(e[3]) <= a_tol,
                "{lbl} px{i} alpha: got {}, expected {} (tol {a_tol})",
                a[3],
                e[3]
            );
        }
    };

    // VP8X + uncompressed ALPH (compression=0) across all 4 filtering modes (0..=3).
    // 14-bit ITU-R BT.601 YUV->RGB is within <= 1 LSB of `image-webp`; alpha is exact.
    let (w, h) = (17usize, 13usize);
    let mut rng = SplitMix64::new(0xE300);
    let alpha_deltas: Vec<u8> = (0..w * h).map(|_| rng.next_u8()).collect();
    for filter_mode in 0u8..=3 {
        let mut vp8x = vec![0x10u8, 0, 0, 0]; // ALPHA
        vp8x.extend_from_slice(&((w - 1) as u32).to_le_bytes()[..3]);
        vp8x.extend_from_slice(&((h - 1) as u32).to_le_bytes()[..3]);
        let mut alph = Vec::with_capacity(1 + w * h);
        alph.push(filter_mode << 2); // bits 3..2 = filter, bits 1..0 = 0 (uncompressed)
        alph.extend_from_slice(&alpha_deltas);
        let webp = make_webp_container(&[(b"VP8X", &vp8x), (b"ALPH", &alph), (b"VP8 ", vp8_17x13)]);
        let lbl = format!("webp raw ALPH filter={filter_mode}");
        let dec = decode_webp(&webp, &budget).unwrap_or_else(|e| panic!("{lbl}: {e}"));
        assert_eq!(dec.pixel_format(), PixelFormat::RGBA8);
        let ref_img = load_image(&webp, ImageFormat::WebP, &lbl);
        assert_eq!(
            (dec.width(), dec.height()),
            (ref_img.width(), ref_img.height())
        );
        assert_rgba_tol(&dec.data, &ref_img.to_rgba8().into_raw(), 1, 0, &lbl);
    }

    // VP8X + ICCP + compressed ALPH + VP8.
    let icc = b"webp-icc-odd-len!"; // 17 bytes -> tests RIFF pad byte
    let mut vp8x_icc = vec![0x30u8, 0, 0, 0]; // ICC (0x20) | ALPHA (0x10)
    vp8x_icc.extend_from_slice(&12u32.to_le_bytes()[..3]);
    vp8x_icc.extend_from_slice(&10u32.to_le_bytes()[..3]);
    let webp_icc = make_webp_container(&[
        (b"VP8X", &vp8x_icc),
        (b"ICCP", icc),
        (b"ALPH", extract_webp_chunk(VP8X_ALPH_13X11, b"ALPH")),
        (b"VP8 ", extract_webp_chunk(VP8X_ALPH_13X11, b"VP8 ")),
    ]);
    let dec_icc = decode_webp(&webp_icc, &budget).unwrap();
    assert_eq!(dec_icc.spec.color.icc_profile.as_deref(), Some(&icc[..]));
    let ref_icc = load_image(&webp_icc, ImageFormat::WebP, "webp icc+alph");
    assert_eq!(
        (dec_icc.width(), dec_icc.height()),
        (ref_icc.width(), ref_icc.height())
    );
    assert_rgba_tol(
        &dec_icc.data,
        &ref_icc.to_rgba8().into_raw(),
        1,
        0,
        "webp icc+alph",
    );

    // 4-frame ANMF exercising all 4 (blend, dispose) flag combinations + odd subframe dims.
    let mk_vp8l = |fw: u32, fh: u32, rgba: [u8; 4]| -> Vec<u8> {
        let spec = ImageSpec::new(fw, fh, PixelFormat::RGBA8).unwrap();
        let data = rgba.repeat((fw * fh) as usize);
        let enc = encode_webp(&spec, &data).unwrap();
        extract_webp_chunk(&enc, b"VP8L").to_vec()
    };
    let mk_anmf = |x: u32, y: u32, fw: u32, fh: u32, flags: u8, payload: &[u8]| -> Vec<u8> {
        let mut p = Vec::new();
        for v in [x / 2, y / 2, fw - 1, fh - 1, 30] {
            p.extend_from_slice(&v.to_le_bytes()[..3]);
        }
        p.push(flags);
        p.extend_from_slice(payload);
        p
    };
    let f0 = riff_chunk(b"VP8L", &mk_vp8l(18, 14, [40, 100, 200, 255]));
    let f1 = riff_chunk(b"VP8L", &mk_vp8l(7, 5, [240, 20, 20, 128]));
    let mut f2 = riff_chunk(b"ALPH", extract_webp_chunk(VP8X_ALPH_13X11, b"ALPH"));
    f2.extend_from_slice(&riff_chunk(
        b"VP8 ",
        extract_webp_chunk(VP8X_ALPH_13X11, b"VP8 "),
    ));
    let f3 = riff_chunk(b"VP8L", &mk_vp8l(9, 7, [20, 230, 80, 180]));

    let a0 = mk_anmf(0, 0, 18, 14, 0x02, &f0); // overwrite, dispose=none
    let a1 = mk_anmf(2, 2, 7, 5, 0x01, &f1); // blend, dispose=bg
    let a2 = mk_anmf(4, 2, 13, 11, 0x03, &f2); // overwrite, dispose=bg
    let a3 = mk_anmf(2, 4, 9, 7, 0x00, &f3); // blend, dispose=none

    let mut vp8x_a = vec![0x12u8, 0, 0, 0];
    vp8x_a.extend_from_slice(&17u32.to_le_bytes()[..3]);
    vp8x_a.extend_from_slice(&13u32.to_le_bytes()[..3]);
    let anim = [50u8, 60, 70, 200, 2, 0];
    let anim_webp = make_webp_container(&[
        (b"VP8X", &vp8x_a),
        (b"ANIM", &anim),
        (b"ANMF", &a0),
        (b"ANMF", &a1),
        (b"ANMF", &a2),
        (b"ANMF", &a3),
    ]);
    let frames = decode_webp_frames(&anim_webp, &budget).unwrap();
    let mut ref_dec = image::codecs::webp::WebPDecoder::new(Cursor::new(&anim_webp)).unwrap();
    // Match RFC 9649 §2.7.1.3 ANIM background color (BGRA [50, 60, 70, 200] -> RGBA) so
    // `image-webp` executes `dispose=bg` clearing on `a1` and `a2`.
    ref_dec
        .set_background_color(image::Rgba([70, 60, 50, 200]))
        .unwrap();
    let ref_frames = ref_dec.into_frames().collect_frames().unwrap();
    assert_eq!(frames.len(), 4);
    assert_eq!(ref_frames.len(), 4);
    // f0: lossless overwrite (exact); f1/f3: RFC 9649 rounded Blend::Over vs
    // `image-webp` truncating fixed-point (<= 1 LSB); f2: lossy ALPH+VP8
    // overwrite (<= 1 LSB RGB, exact alpha & disposed background).
    let tols = [(0u8, 0u8), (1, 1), (1, 0), (1, 1)];
    for (i, ((o, r), &(rt, at))) in frames.iter().zip(ref_frames.iter()).zip(&tols).enumerate() {
        assert_rgba_tol(
            &o.data,
            r.buffer().as_raw().as_slice(),
            rt,
            at,
            &format!("anmf frame {i}"),
        );
    }
}

#[test]
fn edge_exr_compressions_half_float_and_windows() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0xE400);

    // 33 rows crosses both ZIP16 (16-line) and PIZ (32-line) block boundaries.
    for &(w, h) in &[(1usize, 1usize), (7, 5), (17, 33)] {
        let px = w * h;
        let r: Vec<f32> = (0..px).map(|_| rng.next_f32_range(-4.0, 64.0)).collect();
        let g: Vec<f32> = (0..px).map(|_| rng.next_f32_range(-4.0, 64.0)).collect();
        let b: Vec<f32> = (0..px).map(|_| rng.next_f32_range(-4.0, 64.0)).collect();
        let a: Vec<f32> = (0..px).map(|_| rng.next_f32_range(0.0, 1.0)).collect();

        for comp in [
            Compression::Uncompressed,
            Compression::RLE,
            Compression::ZIP1,
            Compression::ZIP16,
            Compression::PIZ,
        ] {
            for is_half in [false, true] {
                let mk = |name: &str, v: &[f32]| -> AnyChannel<FlatSamples> {
                    if is_half {
                        AnyChannel::new(
                            Text::from(name),
                            FlatSamples::F16(v.iter().map(|&x| ExrF16::from_f32(x)).collect()),
                        )
                    } else {
                        AnyChannel::new(Text::from(name), FlatSamples::F32(v.to_vec()))
                    }
                };
                let q = |x: f32| {
                    if is_half {
                        ExrF16::from_f32(x).to_f32()
                    } else {
                        x
                    }
                };
                for (mode, chs) in [
                    ("y", vec![mk("Y", &r)]),
                    ("rgb", vec![mk("R", &r), mk("G", &g), mk("B", &b)]),
                    (
                        "rgba",
                        vec![mk("R", &r), mk("G", &g), mk("B", &b), mk("A", &a)],
                    ),
                ] {
                    let layer = Layer::new(
                        (w, h),
                        LayerAttributes::named("l"),
                        Encoding {
                            compression: comp,
                            ..Encoding::UNCOMPRESSED
                        },
                        AnyChannels::sort(chs.into_iter().collect()),
                    );
                    let mut buf = Vec::new();
                    ExrImage::from_layer(layer)
                        .write()
                        .to_buffered(Cursor::new(&mut buf))
                        .unwrap();
                    let lbl = format!("exr {comp:?} half={is_half} {mode} {w}x{h}");
                    let dec = decode_exr(&buf, &budget).unwrap_or_else(|e| panic!("{lbl}: {e}"));
                    let got = dec.samples_f32().unwrap();
                    for i in 0..px {
                        let exp = match mode {
                            "y" => [q(r[i]), q(r[i]), q(r[i]), 1.0],
                            "rgb" => [q(r[i]), q(g[i]), q(b[i]), 1.0],
                            _ => [q(r[i]), q(g[i]), q(b[i]), q(a[i])],
                        };
                        assert_eq!(&got[i * 4..i * 4 + 4], &exp, "{lbl} px {i}");
                    }
                }
            }
        }
    }

    // Tiled EXR (8x8 tiles on odd 19x13) with PIZ and ZIP16, F16 & F32.
    for comp in [Compression::PIZ, Compression::ZIP16] {
        for is_half in [false, true] {
            let (w, h) = (19usize, 13usize);
            let vals: Vec<f32> = (0..w * h).map(|i| (i as f32) * 0.125 - 2.0).collect();
            let mk = |n: &str| {
                if is_half {
                    AnyChannel::new(
                        Text::from(n),
                        FlatSamples::F16(vals.iter().map(|&x| ExrF16::from_f32(x)).collect()),
                    )
                } else {
                    AnyChannel::new(Text::from(n), FlatSamples::F32(vals.clone()))
                }
            };
            let layer = Layer::new(
                (w, h),
                LayerAttributes::named("tiled"),
                Encoding {
                    compression: comp,
                    blocks: Blocks::Tiles(Vec2(8, 8)),
                    ..Encoding::UNCOMPRESSED
                },
                AnyChannels::sort([mk("R"), mk("G"), mk("B"), mk("A")].into_iter().collect()),
            );
            let mut buf = Vec::new();
            ExrImage::from_layer(layer)
                .write()
                .to_buffered(Cursor::new(&mut buf))
                .unwrap();
            let dec = decode_exr(&buf, &budget).unwrap();
            assert_matches_image(
                &dec,
                &load_image(&buf, ImageFormat::OpenExr, "exr tiled"),
                "exr tiled",
            );
        }
    }

    // Inset and overscan dataWindow vs displayWindow (RGBA).
    for (tag, disp, pos, size) in [
        (
            "inset",
            (10usize, 8usize),
            Vec2(2i32, 3i32),
            (5usize, 4usize),
        ),
        ("overscan", (6, 5), Vec2(-2, -1), (10, 8)),
    ] {
        let px = size.0 * size.1;
        let v: Vec<f32> = (0..px).map(|i| (i + 1) as f32 * 0.5).collect();
        let mut attrs = LayerAttributes::named(tag);
        attrs.layer_position = pos;
        let layer = Layer::new(
            size,
            attrs,
            Encoding::FAST_LOSSLESS,
            AnyChannels::sort(
                ["R", "G", "B", "A"]
                    .into_iter()
                    .map(|n| AnyChannel::new(Text::from(n), FlatSamples::F32(v.clone())))
                    .collect(),
            ),
        );
        let img_attrs = ImageAttributes::new(IntegerBounds::new((0, 0), disp));
        let mut buf = Vec::new();
        ExrImage::new(img_attrs, layer)
            .write()
            .to_buffered(Cursor::new(&mut buf))
            .unwrap();
        let dec = decode_exr(&buf, &budget).unwrap();
        assert_matches_image(
            &dec,
            &load_image(&buf, ImageFormat::OpenExr, tag),
            &format!("exr window {tag}"),
        );
    }
}

#[test]
fn edge_gif_disposal_previous_local_palettes_and_1x1() {
    let budget = ResourceBudget::default();

    // 1x1 multi-frame with no global palette, local palettes only, Previous & Background.
    let mut g1 = Vec::new();
    {
        let mut enc = gif::Encoder::new(&mut g1, 1, 1, &[]).unwrap();
        for (pal, idx, trns, disp) in [
            (
                vec![10, 20, 30, 255, 0, 0],
                1u8,
                Some(0),
                gif::DisposalMethod::Previous,
            ),
            (
                vec![0, 0, 0, 0, 255, 0],
                0,
                Some(0),
                gif::DisposalMethod::Keep,
            ),
            (vec![0, 0, 0, 0, 0, 255], 1, None, gif::DisposalMethod::Keep),
            (
                vec![255, 255, 0, 0, 0, 0],
                0,
                None,
                gif::DisposalMethod::Previous,
            ),
            (
                vec![0, 0, 0, 9, 9, 9],
                0,
                Some(0),
                gif::DisposalMethod::Background,
            ),
            (
                vec![0, 0, 0, 9, 9, 9],
                0,
                Some(0),
                gif::DisposalMethod::Keep,
            ),
        ] {
            enc.write_frame(&gif::Frame {
                width: 1,
                height: 1,
                delay: 3,
                dispose: disp,
                transparent: trns,
                palette: Some(pal),
                buffer: Cow::Owned(vec![idx]),
                ..gif::Frame::default()
            })
            .unwrap();
        }
    }
    let frames = decode_gif_frames(&g1, &budget).unwrap();
    let ref_frames = image::codecs::gif::GifDecoder::new(Cursor::new(&g1))
        .unwrap()
        .into_frames()
        .collect_frames()
        .unwrap();
    assert_eq!(frames.len(), 6);
    for (i, (o, r)) in frames.iter().zip(ref_frames.iter()).enumerate() {
        assert_eq!(o.image.data, r.buffer().as_raw().as_slice(), "gif 1x1 f{i}");
    }
    assert_eq!(frames[0].image.data, [255, 0, 0, 255]);
    assert_eq!(frames[1].image.data, [0, 0, 0, 0]);
    assert_eq!(frames[2].image.data, [0, 0, 255, 255]);
    assert_eq!(frames[3].image.data, [255, 255, 0, 255]);
    assert_eq!(frames[4].image.data, [0, 0, 255, 255]);
    assert_eq!(frames[5].image.data, [0, 0, 0, 0]);

    // Varying local palette sizes (2, 4, 16, 256) + interlaced frame, no global palette.
    let mut gm = Vec::new();
    {
        let mut enc = gif::Encoder::new(&mut gm, 9, 9, &[]).unwrap();
        for (fi, n_colors) in [2usize, 4, 16, 256].into_iter().enumerate() {
            let pal: Vec<u8> = (0..n_colors)
                .flat_map(|c| {
                    [
                        ((c * 37 + fi * 50) & 0xFF) as u8,
                        ((c * 71 + fi * 20) & 0xFF) as u8,
                        ((c * 113) & 0xFF) as u8,
                    ]
                })
                .collect();
            let buf: Vec<u8> = (0..81).map(|i| (i % n_colors) as u8).collect();
            enc.write_frame(&gif::Frame {
                width: 9,
                height: 9,
                interlaced: fi == 2,
                dispose: if fi == 1 {
                    gif::DisposalMethod::Previous
                } else {
                    gif::DisposalMethod::Keep
                },
                transparent: (fi % 2 == 1).then_some(0),
                palette: Some(pal),
                buffer: Cow::Owned(buf),
                ..gif::Frame::default()
            })
            .unwrap();
        }
    }
    let f_m = decode_gif_frames(&gm, &budget).unwrap();
    let r_m = image::codecs::gif::GifDecoder::new(Cursor::new(&gm))
        .unwrap()
        .into_frames()
        .collect_frames()
        .unwrap();
    assert_eq!(f_m.len(), 4);
    for (i, (o, r)) in f_m.iter().zip(r_m.iter()).enumerate() {
        assert_eq!(o.image.data, r.buffer().as_raw().as_slice(), "gif lct f{i}");
    }

    // Minimal GIF87a 1x1 header (no extensions).
    let mut g87 = Vec::new();
    {
        let mut enc = gif::Encoder::new(&mut g87, 1, 1, &[12, 34, 56, 78, 90, 123]).unwrap();
        enc.write_frame(&gif::Frame {
            width: 1,
            height: 1,
            buffer: Cow::Owned(vec![1]),
            ..gif::Frame::default()
        })
        .unwrap();
    }
    g87[..6].copy_from_slice(b"GIF87a");
    assert_eq!(decode_gif(&g87, &budget).unwrap().data, [78, 90, 123, 255]);
}

struct BmpBuild<'a> {
    dib_size: u32, // 40 (v3), 108 (v4), 124 (v5)
    width: u32,
    height: i32, // negative = top-down
    bpp: u16,
    compression: u32,
    masks: Option<[u32; 4]>, // R, G, B, A
    palette: &'a [[u8; 4]],  // BGRA
    pixels: &'a [u8],
}

fn build_bmp(b: &BmpBuild<'_>) -> Vec<u8> {
    let mut dib = vec![0u8; b.dib_size as usize];
    dib[0..4].copy_from_slice(&b.dib_size.to_le_bytes());
    dib[4..8].copy_from_slice(&(b.width as i32).to_le_bytes());
    dib[8..12].copy_from_slice(&b.height.to_le_bytes());
    dib[12..14].copy_from_slice(&1u16.to_le_bytes());
    dib[14..16].copy_from_slice(&b.bpp.to_le_bytes());
    dib[16..20].copy_from_slice(&b.compression.to_le_bytes());
    dib[20..24].copy_from_slice(&(b.pixels.len() as u32).to_le_bytes());
    dib[32..36].copy_from_slice(&(b.palette.len() as u32).to_le_bytes());
    let mut extra_masks = Vec::new();
    if let Some(m) = b.masks {
        if b.dib_size >= 108 {
            for (i, &mv) in m.iter().enumerate() {
                dib[40 + i * 4..44 + i * 4].copy_from_slice(&mv.to_le_bytes());
            }
            dib[56..60].copy_from_slice(b"BGRs"); // LCS_sRGB
        } else {
            let n = if b.compression == 6 { 4 } else { 3 };
            for &mv in &m[..n] {
                extra_masks.extend_from_slice(&mv.to_le_bytes());
            }
        }
    }
    let data_off = 14 + dib.len() + extra_masks.len() + b.palette.len() * 4;
    let file_size = data_off + b.pixels.len();
    let mut out = Vec::with_capacity(file_size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&(data_off as u32).to_le_bytes());
    out.extend_from_slice(&dib);
    out.extend_from_slice(&extra_masks);
    for p in b.palette {
        out.extend_from_slice(p);
    }
    out.extend_from_slice(b.pixels);
    out
}

#[test]
fn edge_bmp_v3_v4_v5_orientations_and_rle() {
    let budget = ResourceBudget::default();

    // v3/v4/v5 24-bpp top-down and bottom-up (odd width 5 -> 15 bytes + 1 pad byte).
    let (w, h) = (5u32, 3u32);
    let mut expected_rgb = Vec::new();
    for y in 0..h {
        for x in 0..w {
            expected_rgb.extend_from_slice(&[(x * 45 + 10) as u8, (y * 80 + 20) as u8, 150]);
        }
    }
    for dib_size in [40u32, 108, 124] {
        for top_down in [false, true] {
            let mut px = Vec::new();
            for row_i in 0..h {
                let y = if top_down { row_i } else { h - 1 - row_i };
                for x in 0..w {
                    let i = ((y * w + x) * 3) as usize;
                    px.extend_from_slice(&[
                        expected_rgb[i + 2],
                        expected_rgb[i + 1],
                        expected_rgb[i],
                    ]);
                }
                px.push(0xCC); // row pad sentinel
            }
            let bmp = build_bmp(&BmpBuild {
                dib_size,
                width: w,
                height: if top_down { -(h as i32) } else { h as i32 },
                bpp: 24,
                compression: 0,
                masks: None,
                palette: &[],
                pixels: &px,
            });
            let lbl = format!("bmp24 dib={dib_size} td={top_down}");
            let dec = decode_bmp(&bmp, &budget).unwrap();
            assert_eq!(dec.data, expected_rgb, "{lbl}");
            assert_matches_image(&dec, &load_image(&bmp, ImageFormat::Bmp, &lbl), &lbl);
        }
    }

    // v4 and v5 32-bpp BI_BITFIELDS (BGRA, RGBA, and zero alpha mask), top-down & bottom-up.
    for dib_size in [108u32, 124] {
        for (tag, masks, expect_alpha) in [
            (
                "bgra",
                [0x00FF_0000, 0x0000_FF00, 0x0000_00FF, 0xFF00_0000],
                true,
            ),
            (
                "rgba",
                [0xFF00_0000, 0x00FF_0000, 0x0000_FF00, 0x0000_00FF],
                true,
            ),
            (
                "bgrx",
                [0x00FF_0000, 0x0000_FF00, 0x0000_00FF, 0x0000_0000],
                false,
            ),
        ] {
            for top_down in [false, true] {
                let words: [u32; 6] = [
                    0x1122_3344,
                    0x5566_7788,
                    0x99AA_BBCC,
                    0xDDEE_FF00,
                    0x0012_3456,
                    0xFE01_807F,
                ];
                let px: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
                let bmp = build_bmp(&BmpBuild {
                    dib_size,
                    width: 3,
                    height: if top_down { -2 } else { 2 },
                    bpp: 32,
                    compression: 3, // BI_BITFIELDS
                    masks: Some(masks),
                    palette: &[],
                    pixels: &px,
                });
                let lbl = format!("bmp32 dib={dib_size} {tag} td={top_down}");
                let dec = decode_bmp(&bmp, &budget).unwrap();
                assert_eq!(dec.channel_layout().has_alpha(), expect_alpha, "{lbl}");
                assert_matches_image(&dec, &load_image(&bmp, ImageFormat::Bmp, &lbl), &lbl);
            }
        }
    }

    // v3 16-bpp RGB565 BI_BITFIELDS (odd width 3 -> 6 bytes + 2 pad).
    let rgb565_px: Vec<u8> = [
        0xF800u16, 0x07E0, 0x001F, 0x0000, 0xFFFF, 0x0000, 0x8410, 0x0000,
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    let bmp565 = build_bmp(&BmpBuild {
        dib_size: 40,
        width: 3,
        height: 2,
        bpp: 16,
        compression: 3,
        masks: Some([0xF800, 0x07E0, 0x001F, 0]),
        palette: &[],
        pixels: &rgb565_px,
    });
    let dec565 = decode_bmp(&bmp565, &budget).unwrap();
    assert_matches_image(
        &dec565,
        &load_image(&bmp565, ImageFormat::Bmp, "bmp565"),
        "bmp565",
    );

    // BI_RLE8: encoded run, odd-length absolute mode (word-padded), delta, EOL, early EOB.
    let pal = [
        [0u8, 0, 0, 0],
        [0, 0, 255, 0],
        [0, 255, 0, 0],
        [255, 0, 0, 0],
        [0, 255, 255, 0],
    ];
    let rle8 = [
        3, 1, // 3x idx 1
        0, 3, 2, 3, 4, 0, // absolute 3 bytes + 1 pad byte
        0, 0, // EOL -> row 1
        0, 2, 2, 1, // delta (+2, +1) -> (2, 2)
        2, 4, // 2x idx 4
        0, 1, // EOB (row 3 left empty)
    ];
    let bmp_rle8 = build_bmp(&BmpBuild {
        dib_size: 40,
        width: 6,
        height: 4,
        bpp: 8,
        compression: 1,
        masks: None,
        palette: &pal,
        pixels: &rle8,
    });
    let dec_rle8 = decode_bmp(&bmp_rle8, &budget).unwrap();
    assert_matches_image(
        &dec_rle8,
        &load_image(&bmp_rle8, ImageFormat::Bmp, "bmp rle8"),
        "bmp rle8",
    );

    // BI_RLE4: odd encoded run, odd absolute mode (5 nibbles = 3 bytes + 1 pad), EOL, EOB.
    let rle4 = [
        5, 0x12, // 1,2,1,2,1
        0, 0, // EOL
        0, 5, 0x34, 0x12, 0x40, 0x00, // abs 5 nibbles + pad
        0, 1, // EOB
    ];
    let bmp_rle4 = build_bmp(&BmpBuild {
        dib_size: 40,
        width: 5,
        height: 2,
        bpp: 4,
        compression: 2,
        masks: None,
        palette: &pal,
        pixels: &rle4,
    });
    let dec_rle4 = decode_bmp(&bmp_rle4, &budget).unwrap();
    assert_matches_image(
        &dec_rle4,
        &load_image(&bmp_rle4, ImageFormat::Bmp, "bmp rle4"),
        "bmp rle4",
    );

    // Top-down RLE8 must be rejected per BMP specification.
    let bad_td_rle = build_bmp(&BmpBuild {
        dib_size: 40,
        width: 6,
        height: -4,
        bpp: 8,
        compression: 1,
        masks: None,
        palette: &pal,
        pixels: &rle8,
    });
    assert!(decode_bmp(&bad_td_rle, &budget).is_err());
}

fn tga_rle_encode(pixels: &[u8], bpp_bytes: usize) -> Vec<u8> {
    let count = pixels.len() / bpp_bytes;
    let mut out = Vec::new();
    let mut i = 0;
    while i < count {
        let cur = &pixels[i * bpp_bytes..(i + 1) * bpp_bytes];
        let mut run = 1;
        while i + run < count
            && run < 128
            && &pixels[(i + run) * bpp_bytes..(i + run + 1) * bpp_bytes] == cur
        {
            run += 1;
        }
        if run >= 2 {
            out.push(0x80 | ((run - 1) as u8));
            out.extend_from_slice(cur);
            i += run;
        } else {
            let mut lit = 1;
            while i + lit < count && lit < 128 {
                if i + lit + 1 < count
                    && pixels[(i + lit) * bpp_bytes..(i + lit + 1) * bpp_bytes]
                        == pixels[(i + lit + 1) * bpp_bytes..(i + lit + 2) * bpp_bytes]
                {
                    break;
                }
                lit += 1;
            }
            out.push((lit - 1) as u8);
            out.extend_from_slice(&pixels[i * bpp_bytes..(i + lit) * bpp_bytes]);
            i += lit;
        }
    }
    out
}

#[test]
fn edge_tga_origins_depths_and_rle() {
    let budget = ResourceBudget::default();
    let footer = b"\0\0\0\0\0\0\0\0TRUEVISION-XFILE.\0";
    let (w, h) = (7u16, 5u16);

    // Canonical top-left RGBA image with runs that span scanline boundaries.
    let mut canon = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if (x == 6 && y == 1) || (x <= 2 && y == 2) {
                canon.push([200u8, 100, 50, 180]);
            } else {
                canon.push([
                    (x * 35) as u8,
                    (y * 50) as u8,
                    ((x + y) * 20) as u8,
                    255 - (x * 20) as u8,
                ]);
            }
        }
    }

    for (orig_name, top, right) in [
        ("bl", false, false),
        ("br", false, true),
        ("tl", true, false),
        ("tr", true, true),
    ] {
        for (img_type, bpp, alpha_bits, is_rle) in [
            (2u8, 24u8, 0u8, false),
            (10, 24, 0, true),
            (2, 32, 8, false),
            (10, 32, 8, true),
            (3, 8, 0, false),
            (11, 8, 0, true),
        ] {
            for with_footer in [false, true] {
                let mut raw = Vec::new();
                for sy in 0..h {
                    let y = if top { sy } else { h - 1 - sy };
                    for sx in 0..w {
                        let x = if right { w - 1 - sx } else { sx };
                        let [r, g, b, a] = canon[(y * w + x) as usize];
                        match bpp {
                            8 => raw.push(r),
                            24 => raw.extend_from_slice(&[b, g, r]),
                            32 => raw.extend_from_slice(&[b, g, r, a]),
                            _ => unreachable!(),
                        }
                    }
                }
                let payload = if is_rle {
                    tga_rle_encode(&raw, usize::from(bpp) / 8)
                } else {
                    raw
                };
                let id = b"tga-id";
                let mut tga = vec![0u8; 18];
                tga[0] = id.len() as u8;
                tga[2] = img_type;
                tga[12..14].copy_from_slice(&w.to_le_bytes());
                tga[14..16].copy_from_slice(&h.to_le_bytes());
                tga[16] = bpp;
                tga[17] =
                    alpha_bits | (if right { 0x10 } else { 0 }) | (if top { 0x20 } else { 0 });
                tga.extend_from_slice(id);
                tga.extend_from_slice(&payload);
                if with_footer {
                    tga.extend_from_slice(footer);
                }
                let lbl = format!("tga {orig_name} t={img_type} {bpp}b f={with_footer}");
                let dec = if with_footer {
                    let (fmt, d) = decode_auto(&tga, &budget).unwrap();
                    assert_eq!(fmt, CodecFormat::Tga);
                    d
                } else {
                    decode_tga(&tga, &budget).unwrap()
                };
                let expected: Vec<u8> = canon
                    .iter()
                    .flat_map(|&[r, g, b, a]| match bpp {
                        8 => vec![r],
                        24 => vec![r, g, b],
                        _ => vec![r, g, b, a],
                    })
                    .collect();
                assert_eq!(dec.data, expected, "{lbl}: vs canonical");
                assert_matches_image(&dec, &load_image(&tga, ImageFormat::Tga, &lbl), &lbl);
            }
        }
    }

    // Color-mapped TGA (type 1 & RLE type 9) with non-zero cmap_first_entry = 2.
    let cmap_bgr = [
        10u8, 20, 200, // idx 2
        30, 210, 40, // idx 3
        220, 50, 60, // idx 4
    ];
    let idxs = [2u8, 2, 2, 3, 4, 4];
    for (img_type, payload) in [(1u8, idxs.to_vec()), (9u8, tga_rle_encode(&idxs, 1))] {
        let mut tga = vec![0u8; 18];
        tga[1] = 1; // color map present
        tga[2] = img_type;
        tga[3..5].copy_from_slice(&2u16.to_le_bytes()); // first entry index = 2
        tga[5..7].copy_from_slice(&3u16.to_le_bytes()); // length = 3
        tga[7] = 24;
        tga[12..14].copy_from_slice(&3u16.to_le_bytes());
        tga[14..16].copy_from_slice(&2u16.to_le_bytes());
        tga[16] = 8;
        tga[17] = 0x20; // top-left
        tga.extend_from_slice(&cmap_bgr);
        tga.extend_from_slice(&payload);
        let dec = decode_tga(&tga, &budget).unwrap();
        let exp: Vec<u8> = idxs
            .iter()
            .flat_map(|&i| match i {
                2 => [200u8, 20, 10],
                3 => [40, 210, 30],
                _ => [60, 50, 220],
            })
            .collect();
        assert_eq!(dec.data, exp, "tga cmap type={img_type}");
    }
}

#[test]
fn edge_hdr_rle_and_non_rle() {
    let budget = ResourceBudget::default();

    // Non-RLE flat scanlines (width < 8 AND width >= 8), #?RGBE, CRLF, comments, exponent bounds.
    let rgbe_samples: [[u8; 4]; 4] = [
        [0, 0, 0, 0],     // e=0 -> zero
        [128, 64, 32, 1], // e=1 -> subnormal
        [200, 100, 50, 128],
        [255, 128, 1, 255], // e=255 -> max finite exponent
    ];
    for (magic, w, h, nl) in [
        ("#?RADIANCE", 1u32, 1u32, "\n"),
        ("#?RGBE", 7, 3, "\r\n"),
        ("#?RADIANCE", 12, 4, "\n"),
    ] {
        let mut hdr = format!(
            "{magic}{nl}# comment line{nl}EXPOSURE=1.0{nl}FORMAT=32-bit_rle_rgbe{nl}{nl}-Y {h} +X {w}{nl}"
        )
        .into_bytes();
        for i in 0..(w * h) as usize {
            hdr.extend_from_slice(&rgbe_samples[i % rgbe_samples.len()]);
        }
        let lbl = format!("hdr flat {magic} {w}x{h}");
        let dec = decode_hdr(&hdr, &budget).unwrap_or_else(|e| panic!("{lbl}: {e}"));
        // `image` 0.25 only accepts the `#?RADIANCE` signature (not `#?RGBE`), so compare `#?RGBE`
        // + CRLF against `image` decoding the identical RGBE payload with a `#?RADIANCE` header.
        let ref_bytes = if magic == "#?RGBE" {
            let mut r = format!(
                "#?RADIANCE\n# comment line\nEXPOSURE=1.0\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n"
            )
            .into_bytes();
            for i in 0..(w * h) as usize {
                r.extend_from_slice(&rgbe_samples[i % rgbe_samples.len()]);
            }
            r
        } else {
            hdr.clone()
        };
        assert_matches_image(&dec, &load_image(&ref_bytes, ImageFormat::Hdr, &lbl), &lbl);
    }

    // Legacy old-RLE ([1, 1, 1, count]) on width 10.
    let mut old_rle = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 10\n".to_vec();
    old_rle.extend_from_slice(&[180, 90, 45, 129]); // 1 pixel
    old_rle.extend_from_slice(&[1, 1, 1, 6]); // repeat 6 more -> 7
    old_rle.extend_from_slice(&[10, 200, 100, 128]); // 8
    old_rle.extend_from_slice(&[1, 1, 1, 2]); // repeat 2 more -> 10
    let dec_old = decode_hdr(&old_rle, &budget).unwrap();
    assert_matches_image(
        &dec_old,
        &load_image(&old_rle, ImageFormat::Hdr, "hdr old rle"),
        "hdr old rle",
    );

    // New adaptive RLE with width 130 (> 127 run-length split) and mixed runs/literals.
    let (w, h) = (130u32, 3u32);
    let mut vals = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            if y == 0 {
                vals.extend_from_slice(&[3.5f32, 0.75, 12.25]);
            } else {
                vals.extend_from_slice(&[(x as f32) * 0.1, (y as f32) * 2.0, 0.5]);
            }
        }
    }
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let spec = ImageSpec::new(
        w,
        h,
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false).unwrap(),
    )
    .unwrap();
    let enc = encode_hdr(&spec, &raw).unwrap();
    let dec_rle = decode_hdr(&enc, &budget).unwrap();
    assert_matches_image(
        &dec_rle,
        &load_image(&enc, ImageFormat::Hdr, "hdr rle 130"),
        "hdr rle 130",
    );

    // All 8 Radiance orientations (flat 4x3). `image` 0.25 only supports `-Y +X`, so anchor the
    // canonical 12-pixel sequence against `image` 0.25 and verify every flipped/transposed layout
    // maps each `(x, y)` to the exact canonical sample (plus `image` whenever supported).
    let (ow, oh) = (4usize, 3usize);
    let orient_rgbe: Vec<[u8; 4]> = (0..12u8)
        .map(|i| [20 + i * 15, 200 - i * 10, 50 + i * 5, 128])
        .collect();
    let mut std_hdr = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 3 +X 4\n".to_vec();
    for px in &orient_rgbe {
        std_hdr.extend_from_slice(px);
    }
    let std_ref = load_image(&std_hdr, ImageFormat::Hdr, "-Y 3 +X 4")
        .into_rgb32f()
        .into_raw();
    for (res_line, y_major, flip_x, flip_y) in [
        ("-Y 3 +X 4", true, false, false),
        ("+Y 3 +X 4", true, false, true),
        ("-Y 3 -X 4", true, true, false),
        ("+Y 3 -X 4", true, true, true),
        ("+X 4 -Y 3", false, false, false),
        ("+X 4 +Y 3", false, false, true),
        ("-X 4 -Y 3", false, true, false),
        ("-X 4 +Y 3", false, true, true),
    ] {
        let mut hdr = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n{res_line}\n").into_bytes();
        let (lines, scan_len) = if y_major { (oh, ow) } else { (ow, oh) };
        for line in 0..lines {
            for i in 0..scan_len {
                let (rx, ry) = if y_major { (i, line) } else { (line, i) };
                let x = if flip_x { ow - 1 - rx } else { rx };
                let y = if flip_y { oh - 1 - ry } else { ry };
                hdr.extend_from_slice(&orient_rgbe[y * ow + x]);
            }
        }
        let dec = decode_hdr(&hdr, &budget).unwrap_or_else(|e| panic!("{res_line}: {e}"));
        assert_eq!(dec.dimensions(), (ow as u32, oh as u32), "{res_line}");
        assert_eq!(dec.samples_f32().unwrap(), std_ref, "{res_line} pixels");
        if let Ok(dyn_img) = image::load_from_memory_with_format(&hdr, ImageFormat::Hdr) {
            assert_matches_image(&dec, &dyn_img, res_line);
        }
    }

    // 32-bit_rle_xyze decodes cleanly to finite linear RGB.
    let mut xyze = b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 2\n".to_vec();
    xyze.extend_from_slice(&[243, 255, 255, 128, 0, 0, 0, 0]);
    let dec_xyz = decode_hdr(&xyze, &budget).unwrap();
    let f = dec_xyz.samples_f32().unwrap();
    assert!(f.iter().all(|v| v.is_finite()));
    assert_eq!(&f[3..6], &[0.0, 0.0, 0.0]);
}

#[test]
fn edge_ico_multi_entry() {
    let budget = ResourceBudget::default();
    let mk_rgba = |w: u32, h: u32, seed: u64| -> (ImageSpec, Vec<u8>) {
        let mut rng = SplitMix64::new(seed);
        let spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
        let data: Vec<u8> = (0..(w * h * 4) as usize).map(|_| rng.next_u8()).collect();
        (spec, data)
    };
    let (s1, d1) = mk_rgba(1, 1, 11);
    let (s16, d16) = mk_rgba(16, 16, 16);
    let (s32, d32) = mk_rgba(32, 32, 32);
    let (s48, d48) = mk_rgba(48, 48, 48);
    // 256x256 encodes as 0x00 width/height in ICONDIRENTRY.
    let (s256, d256) = mk_rgba(256, 256, 256);

    let ico = encode_ico_entries(&[
        IcoEntryInput {
            spec: &s1,
            data: &d1,
            payload: IcoPayloadFormat::Bmp,
        },
        IcoEntryInput {
            spec: &s16,
            data: &d16,
            payload: IcoPayloadFormat::Bmp,
        },
        IcoEntryInput {
            spec: &s32,
            data: &d32,
            payload: IcoPayloadFormat::Png,
        },
        IcoEntryInput {
            spec: &s48,
            data: &d48,
            payload: IcoPayloadFormat::Bmp,
        },
        IcoEntryInput {
            spec: &s256,
            data: &d256,
            payload: IcoPayloadFormat::Png,
        },
    ])
    .unwrap();
    // Verify 5th ICONDIRENTRY stores (0, 0) for 256x256.
    let e5_off = 6 + 4 * 16;
    assert_eq!((ico[e5_off], ico[e5_off + 1]), (0, 0));

    let best = decode_ico(&ico, &budget).unwrap();
    assert_eq!(best.dimensions(), (256, 256));
    assert_eq!(best.data, d256);
    assert_matches_image(
        &best,
        &load_image(&ico, ImageFormat::Ico, "ico multi"),
        "ico multi",
    );

    let all = decode_ico_entries(&ico, &budget).unwrap();
    assert_eq!(all.len(), 5);
    assert_eq!(all[0].data, d1);
    assert_eq!(all[1].data, d16);
    assert_eq!(all[2].data, d32);
    assert_eq!(all[3].data, d48);
    assert_eq!(all[4].data, d256);

    // Solid-color 256x256 PNG-in-ICO exceeds the default 256:1 decompressed ratio budget, and
    // decodes cleanly once the ratio budget permits it.
    let solid256 = [12u8, 180, 90, 200].repeat(256 * 256);
    let solid_ico = encode_ico_entries(&[IcoEntryInput {
        spec: &s256,
        data: &solid256,
        payload: IcoPayloadFormat::Png,
    }])
    .unwrap();
    assert!(matches!(
        decode_ico(&solid_ico, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
    let relaxed = ResourceBudget {
        max_decompressed_ratio: 1024,
        ..ResourceBudget::default()
    };
    assert_eq!(decode_ico(&solid_ico, &relaxed).unwrap().data, solid256);

    // 24-bpp BMP DIB + 1-bit AND mask inside ICO (2x2, top-left transparent via AND bit=1).
    let mut dib = vec![0u8; 40];
    dib[0..4].copy_from_slice(&40u32.to_le_bytes());
    dib[4..8].copy_from_slice(&2i32.to_le_bytes());
    dib[8..12].copy_from_slice(&4i32.to_le_bytes()); // doubled height
    dib[12..14].copy_from_slice(&1u16.to_le_bytes());
    dib[14..16].copy_from_slice(&24u16.to_le_bytes());
    // Bottom row (y=1): blue, green (6B + 2B pad); top row (y=0): red, white.
    dib.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0]);
    dib.extend_from_slice(&[0, 0, 255, 255, 255, 255, 0, 0]);
    // AND mask (bottom-up, 4B/row): y=1 opaque, y=0 bit7=1 (x=0 transparent).
    dib.extend_from_slice(&[0x00, 0, 0, 0]);
    dib.extend_from_slice(&[0x80, 0, 0, 0]);
    let mut ico24 = vec![0u8, 0, 1, 0, 1, 0]; // reserved, type=1, count=1
    ico24.extend_from_slice(&[2, 2, 0, 0, 1, 0, 24, 0]);
    ico24.extend_from_slice(&(dib.len() as u32).to_le_bytes());
    ico24.extend_from_slice(&22u32.to_le_bytes());
    ico24.extend_from_slice(&dib);
    let dec24 = decode_ico(&ico24, &budget).unwrap();
    assert_eq!(dec24.data[3], 0);
    assert_eq!(&dec24.data[4..8], &[255, 255, 255, 255]);
    assert_eq!(&dec24.data[8..12], &[0, 0, 255, 255]);
    assert_eq!(&dec24.data[12..16], &[0, 255, 0, 255]);
}

fn mp4_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + body.len());
    inner.push(version);
    inner.extend_from_slice(&flags.to_be_bytes()[1..4]);
    inner.extend_from_slice(body);
    mp4_box(fourcc, &inner)
}

fn extract_mdat(avif: &[u8]) -> Vec<u8> {
    let mut pos = 0;
    while pos + 8 <= avif.len() {
        let sz = u32::from_be_bytes(avif[pos..pos + 4].try_into().unwrap()) as usize;
        if &avif[pos + 4..pos + 8] == b"mdat" {
            return avif[pos + 8..pos + sz].to_vec();
        }
        pos += sz;
    }
    panic!("no mdat box");
}

fn build_avif_grid(
    rows: u8,
    cols: u8,
    out_w: u32,
    out_h: u32,
    flags_32bit: bool,
    tiles: &[&[u8]],
    order: &[u16],
) -> Vec<u8> {
    let mut grid_desc = vec![0u8, u8::from(flags_32bit), rows - 1, cols - 1];
    if flags_32bit {
        grid_desc.extend_from_slice(&out_w.to_be_bytes());
        grid_desc.extend_from_slice(&out_h.to_be_bytes());
    } else {
        grid_desc.extend_from_slice(&(out_w as u16).to_be_bytes());
        grid_desc.extend_from_slice(&(out_h as u16).to_be_bytes());
    }
    let mut idat = Vec::new();
    let mut extents = vec![(1u16, 0u32, grid_desc.len() as u32)];
    idat.extend_from_slice(&grid_desc);
    for (i, t) in tiles.iter().enumerate() {
        let off = idat.len() as u32;
        idat.extend_from_slice(t);
        extents.push(((i + 2) as u16, off, t.len() as u32));
    }

    let infe = |id: u16, kind: &[u8; 4]| {
        let mut b = id.to_be_bytes().to_vec();
        b.extend_from_slice(&[0, 0]);
        b.extend_from_slice(kind);
        b.push(0);
        full_box(b"infe", 2, 0, &b)
    };
    let mut iinf = ((tiles.len() + 1) as u16).to_be_bytes().to_vec();
    iinf.extend_from_slice(&infe(1, b"grid"));
    for i in 0..tiles.len() {
        iinf.extend_from_slice(&infe((i + 2) as u16, b"av01"));
    }

    // iloc v1: offset_size=4, length_size=4, base_offset_size=0, index_size=0.
    let mut iloc = vec![0x44u8, 0x00];
    iloc.extend_from_slice(&(extents.len() as u16).to_be_bytes());
    for (id, off, len) in extents {
        iloc.extend_from_slice(&id.to_be_bytes());
        iloc.extend_from_slice(&1u16.to_be_bytes()); // construction_method = 1 (idat)
        iloc.extend_from_slice(&0u16.to_be_bytes()); // data_ref_idx
        iloc.extend_from_slice(&1u16.to_be_bytes()); // extent_count
        iloc.extend_from_slice(&off.to_be_bytes());
        iloc.extend_from_slice(&len.to_be_bytes());
    }

    let mut dimg = 1u16.to_be_bytes().to_vec();
    dimg.extend_from_slice(&(order.len() as u16).to_be_bytes());
    for &to in order {
        dimg.extend_from_slice(&to.to_be_bytes());
    }

    let mut meta = Vec::new();
    meta.extend_from_slice(&full_box(b"pitm", 0, 0, &1u16.to_be_bytes()));
    meta.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf));
    meta.extend_from_slice(&full_box(b"iloc", 1, 0, &iloc));
    meta.extend_from_slice(&full_box(b"iref", 0, 0, &mp4_box(b"dimg", &dimg)));
    meta.extend_from_slice(&mp4_box(b"idat", &idat));

    let mut ftyp_body = b"mif1\0\0\0\0avif".to_vec();
    ftyp_body.extend_from_slice(b"miaf");
    let mut out = mp4_box(b"ftyp", &ftyp_body);
    out.extend_from_slice(&full_box(b"meta", 0, 0, &meta));
    out
}

#[test]
fn edge_avif_8bit_10bit_alpha_and_grid() {
    let budget = ResourceBudget::default();

    // 8-bit and 10-bit RGB & RGBA across odd dims.
    for (bd, exp_st, exp_bits) in [
        (AvifBitDepth::Eight, SampleType::U8, 8u8),
        (AvifBitDepth::Ten, SampleType::U16, 10u8),
    ] {
        let opts = AvifEncodeOptions {
            quality: 96.0,
            alpha_quality: 96.0,
            speed: 10,
            bit_depth: bd,
        };
        for &(w, h) in &[(1u32, 1u32), (7, 5), (17, 13)] {
            for has_alpha in [false, true] {
                let fmt = if has_alpha {
                    PixelFormat::RGBA8
                } else {
                    PixelFormat::RGB8
                };
                let mut spec = ImageSpec::new(w, h, fmt).unwrap();
                spec.color.alpha = if has_alpha {
                    AlphaMode::Straight
                } else {
                    AlphaMode::Opaque
                };
                let px = if has_alpha {
                    [200u8, 80, 40, 128].repeat((w * h) as usize)
                } else {
                    [200u8, 80, 40].repeat((w * h) as usize)
                };
                let enc = encode_avif_with_options(&spec, &px, opts).unwrap();
                let (cf, dec) = decode_auto(&enc, &budget).unwrap();
                assert_eq!(cf, CodecFormat::Avif);
                assert_eq!(dec.dimensions(), (w, h));
                assert_eq!(dec.sample_type(), exp_st);
                assert_eq!(dec.bit_depth().bits(), exp_bits);
                assert_eq!(dec.channel_layout().has_alpha(), has_alpha);
                let f = dec.to_rgba_f32().unwrap();
                assert!(
                    (f[0][0] - 200.0 / 255.0).abs() < 0.08,
                    "{bd:?} {w}x{h} R={}",
                    f[0][0]
                );
                assert!(
                    (f[0][1] - 80.0 / 255.0).abs() < 0.08,
                    "{bd:?} {w}x{h} G={}",
                    f[0][1]
                );
                assert!(
                    (f[0][2] - 40.0 / 255.0).abs() < 0.08,
                    "{bd:?} {w}x{h} B={}",
                    f[0][2]
                );
                if has_alpha {
                    assert!(
                        (f[0][3] - 128.0 / 255.0).abs() < 0.08,
                        "{bd:?} {w}x{h} A={}",
                        f[0][3]
                    );
                }
            }
        }
    }

    // Non-square 2x3 ImageGrid (8x8 tiles -> cropped to 21x13), flags=0 (16-bit) and flags=1 (32-bit),
    // for both 8-bit and 10-bit AV1 tiles.
    let s8 = ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap();
    for bd in [AvifBitDepth::Eight, AvifBitDepth::Ten] {
        let opts = AvifEncodeOptions {
            quality: 98.0,
            alpha_quality: 98.0,
            speed: 10,
            bit_depth: bd,
        };
        let r_obu =
            extract_mdat(&encode_avif_with_options(&s8, &[240, 10, 10].repeat(64), opts).unwrap());
        let g_obu =
            extract_mdat(&encode_avif_with_options(&s8, &[10, 240, 10].repeat(64), opts).unwrap());
        let b_obu =
            extract_mdat(&encode_avif_with_options(&s8, &[10, 10, 240].repeat(64), opts).unwrap());
        for flags_32 in [false, true] {
            let grid = build_avif_grid(
                2,
                3,
                21,
                13,
                flags_32,
                &[&r_obu, &g_obu, &b_obu],
                &[2, 3, 4, 4, 2, 3],
            );
            let dec = decode_avif(&grid, &budget).unwrap();
            assert_eq!(dec.dimensions(), (21, 13));
            assert_eq!(dec.capabilities.tile_grid, Some((3, 2)));
            let f = dec.to_rgba_f32().unwrap();
            let at = |x: usize, y: usize| f[y * 21 + x];
            assert!(at(2, 2)[0] > 0.8 && at(2, 2)[1] < 0.2); // R
            assert!(at(10, 2)[1] > 0.8 && at(10, 2)[0] < 0.2); // G
            assert!(at(19, 2)[2] > 0.8 && at(19, 2)[0] < 0.2); // B
            assert!(at(2, 11)[2] > 0.8 && at(2, 11)[0] < 0.2); // B
            assert!(at(10, 11)[0] > 0.8 && at(10, 11)[2] < 0.2); // R
            assert!(at(19, 11)[1] > 0.8 && at(19, 11)[0] < 0.2); // G
        }
    }
}

#[test]
fn edge_pnm_qoi_dng_and_jxl_containers() {
    let budget = ResourceBudget::default();

    // PNM: P1 & P4 odd widths, P2/P3 with comments & non-255 maxval, P7 PAM.
    for w in [1u32, 7, 9, 17] {
        let bits: Vec<u8> = (0..(w * 3) as usize)
            .map(|i| u8::from(i % 3 == 0))
            .collect();
        let p1 = encode_pbm_p1(w, 3, &bits, Some("odd pbm"), true);
        let p4 = encode_pbm_p4(w, 3, &bits, Some("odd p4"));
        let d1 = decode_pnm(&p1, &budget).unwrap();
        let d4 = decode_pnm(&p4, &budget).unwrap();
        assert_eq!(d1.data, d4.data, "pbm P1 vs P4 w={w}");
        assert_matches_image(&d4, &load_image(&p4, ImageFormat::Pnm, "p4"), "p4");
        assert_row_stream_parity(&p4, &d4, &budget, 3, 0, "p4 stream");
    }
    let p2 = b"P2\n# comment\n3 2 # inline\n15\n0 7 15\n3 12 1\n";
    let d_p2 = decode_pnm(p2, &budget).unwrap();
    assert_eq!(d_p2.dimensions(), (3, 2));
    assert_eq!(d_p2.data[0], 0);
    assert_eq!(d_p2.data[2], 255);
    assert_row_stream_parity(p2, &d_p2, &budget, 2, 0, "p2 stream");

    let p3 = b"P3\n2 1\n255\n10 20 30   200 210 220\n";
    let d_p3 = decode_pnm(p3, &budget).unwrap();
    assert_eq!(d_p3.data, [10, 20, 30, 200, 210, 220]);
    assert_row_stream_parity(p3, &d_p3, &budget, 3, 0, "p3 stream");

    let pam_ga = b"P7\nWIDTH 2\nHEIGHT 1\nDEPTH 2\nMAXVAL 255\nTUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n\x10\x80\xFE\x00";
    let d_pam = decode_pnm(pam_ga, &budget).unwrap();
    assert_eq!(d_pam.channel_layout(), ChannelLayout::GrayAlpha);
    assert_eq!(d_pam.data, [0x10, 0x80, 0xFE, 0x00]);
    assert_row_stream_parity(pam_ga, &d_pam, &budget, 4, 0, "pam ga");

    // QOI: run > 62, index, diff, luma, rgb, rgba, and colorspace byte 0 (sRGB) vs 1 (linear).
    let mut q_px = Vec::new();
    for _ in 0..80 {
        q_px.extend_from_slice(&[100u8, 120, 140, 255]); // RUN > 62
    }
    q_px.extend_from_slice(&[101, 121, 139, 255]); // DIFF
    q_px.extend_from_slice(&[115, 135, 150, 255]); // LUMA
    q_px.extend_from_slice(&[10, 240, 30, 255]); // RGB
    q_px.extend_from_slice(&[10, 240, 30, 77]); // RGBA
    q_px.extend_from_slice(&[100, 120, 140, 255]); // INDEX
    for (tf, cs_byte) in [(TransferFn::Srgb, 0u8), (TransferFn::Linear, 1u8)] {
        let mut spec = ImageSpec::new(17, 5, PixelFormat::RGBA8).unwrap();
        spec.color.transfer = tf;
        let enc = encode_qoi(&spec, &q_px).unwrap();
        assert_eq!(enc[13], cs_byte);
        let dec = decode_qoi(&enc, &budget).unwrap();
        assert_eq!(dec.data, q_px);
        assert_eq!(dec.spec.color.transfer, tf);
        assert_matches_image(&dec, &load_image(&enc, ImageFormat::Qoi, "qoi"), "qoi");
        assert_row_stream_parity(&enc, &dec, &budget, 3, 0, "qoi stream");
    }

    // DNG via libimg-codec: decode_auto routes preview-bearing DNG to CodecFormat::Dng.
    let samples: Vec<u16> = (0..6 * 6).map(|i| 200 + (i as u16) * 50).collect();
    let mosaic =
        RawMosaicBuffer::new(6, 6, CfaPattern::Rggb, BitDepth::B12, samples.clone()).unwrap();
    let meta = DngMetadata::from_mosaic(&mosaic).unwrap();
    let dng_prev = libimg_raw::encode_dng(
        &mosaic,
        &meta,
        &DngWriteOptions {
            emit_subifd_preview: true,
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    let (fmt, dec_dng) = decode_auto(&dng_prev, &budget).unwrap();
    assert_eq!(fmt, CodecFormat::Dng);
    assert_eq!(dec_dng.dimensions(), (6, 6));
    assert_eq!(dec_dng, decode_dng(&dng_prev, &budget).unwrap());
    let params = DevelopParams::from_dng_metadata(&meta, None).unwrap();
    assert_eq!(dec_dng, develop_dng(&dng_prev, &params, &budget).unwrap());

    let cfa_fmt = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: CfaPattern::Rggb,
        },
        SampleType::U16,
        BitDepth::B12,
        false,
    )
    .unwrap();
    let cfa_spec = ImageSpec::new(6, 6, cfa_fmt).unwrap();
    let cfa_bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let enc_dng = encode_dng(&cfa_spec, &cfa_bytes).unwrap();
    assert_eq!(decode_dng(&enc_dng, &budget).unwrap().data, dec_dng.data);

    // Regression: preflight must validate truncated (0..=3B) and inline DNG OpcodeList1/2/3 tags
    // in both classic TIFF (4B inline) and BigTIFF (8B inline).
    for tag in [51008u16, 51009, 51022] {
        let mk_classic = |count: u32, inline: [u8; 4]| {
            let mut t = Vec::new();
            t.extend_from_slice(b"II");
            t.extend_from_slice(&42u16.to_le_bytes());
            t.extend_from_slice(&8u32.to_le_bytes());
            t.extend_from_slice(&3u16.to_le_bytes());
            for (k, v) in [(256u16, 2u32), (257u16, 2u32)] {
                t.extend_from_slice(&k.to_le_bytes());
                t.extend_from_slice(&4u16.to_le_bytes());
                t.extend_from_slice(&1u32.to_le_bytes());
                t.extend_from_slice(&v.to_le_bytes());
            }
            t.extend_from_slice(&tag.to_le_bytes());
            t.extend_from_slice(&7u16.to_le_bytes()); // UNDEFINED
            t.extend_from_slice(&count.to_le_bytes());
            t.extend_from_slice(&inline);
            t.extend_from_slice(&0u32.to_le_bytes());
            t
        };
        assert!(
            check_container_preflight(&mk_classic(4, [0, 0, 0, 0]), &budget).is_ok(),
            "tag {tag} inline empty"
        );
        for len in 0..=3u32 {
            assert!(
                check_container_preflight(&mk_classic(len, [0, 0, 0, 0]), &budget).is_err(),
                "tag {tag} truncated {len}B"
            );
        }
        for bad_count in [1u32, u32::MAX] {
            assert!(
                check_container_preflight(&mk_classic(4, bad_count.to_be_bytes()), &budget)
                    .is_err(),
                "tag {tag} inline count={bad_count}"
            );
        }
        // BigTIFF 8-byte inline OpcodeList declaring count=1 (needs 20 bytes).
        let mut bt = Vec::new();
        bt.extend_from_slice(b"II");
        bt.extend_from_slice(&43u16.to_le_bytes());
        bt.extend_from_slice(&8u16.to_le_bytes());
        bt.extend_from_slice(&0u16.to_le_bytes());
        bt.extend_from_slice(&16u64.to_le_bytes());
        bt.extend_from_slice(&3u64.to_le_bytes());
        for (k, v) in [(256u16, 2u64), (257u16, 2u64)] {
            bt.extend_from_slice(&k.to_le_bytes());
            bt.extend_from_slice(&16u16.to_le_bytes());
            bt.extend_from_slice(&1u64.to_le_bytes());
            bt.extend_from_slice(&v.to_le_bytes());
        }
        bt.extend_from_slice(&tag.to_le_bytes());
        bt.extend_from_slice(&7u16.to_le_bytes());
        bt.extend_from_slice(&8u64.to_le_bytes());
        bt.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 0]);
        bt.extend_from_slice(&0u64.to_le_bytes());
        assert!(
            check_container_preflight(&bt, &budget).is_err(),
            "tag {tag} bigtiff inline count=1"
        );
    }

    // JXL: bare codestream & ISOBMFF container stubs sniff + preflight + fail closed on decode_auto.
    let jxl_bare = [0xFFu8, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    let jxl_box = [
        0x00u8, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ];
    for (tag, bytes) in [("jxl bare", &jxl_bare[..]), ("jxl box", &jxl_box[..])] {
        assert_eq!(sniff_container(bytes), ContainerKind::Jxl, "{tag}");
        let src = StreamSource::new(ChunkedReader::new(bytes, 3));
        let rep = check_source_preflight(&src, &budget);
        assert_eq!(rep, check_container_preflight(bytes, &budget), "{tag}");
        let rep = rep.unwrap_or_else(|e| panic!("{tag}: preflight failed: {e}"));
        assert_eq!(rep.container, ContainerKind::Jxl, "{tag}");
        #[cfg(feature = "jxl")]
        assert!(
            matches!(
                decode_auto(bytes, &budget),
                Err(ImgError::MalformedContainer { .. } | ImgError::UnsupportedFeature { .. })
            ),
            "{tag}"
        );
        #[cfg(not(feature = "jxl"))]
        assert!(
            matches!(
                decode_auto(bytes, &budget),
                Err(ImgError::UnsupportedFeature { .. })
            ),
            "{tag}"
        );
    }
}

#[test]
fn edge_non_seekable_chunked_stream_parity_all_17_families() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0xE900);
    let (w, h) = (9u32, 7u32);
    let rgb_data: Vec<u8> = (0..(w * h * 3) as usize).map(|_| rng.next_u8()).collect();
    let rgba_data: Vec<u8> = (0..(w * h * 4) as usize).map(|_| rng.next_u8()).collect();
    let rgb_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    let rgba_spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
    let f32_rgb_data: Vec<u8> = (0..(w * h * 3) as usize)
        .flat_map(|_| rng.next_f32_range(0.0, 5.0).to_ne_bytes())
        .collect();
    let f32_rgb_spec = ImageSpec::new(
        w,
        h,
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false).unwrap(),
    )
    .unwrap();
    let mosaic = RawMosaicBuffer::new(
        6,
        6,
        CfaPattern::Bggr,
        BitDepth::B12,
        (0..36).map(|i| (i * 90) as u16).collect(),
    )
    .unwrap();

    let families: Vec<(CodecFormat, Vec<u8>)> = vec![
        (
            CodecFormat::Png,
            encode_png(&rgba_spec, &rgba_data).unwrap(),
        ),
        (
            CodecFormat::Jpeg,
            encode_jpeg_synthetic(
                w as u16,
                h as u16,
                JpegSubsampling::S420,
                JpegMode::ProgressiveSof2,
                1,
                &rgb_data,
            ),
        ),
        (
            CodecFormat::Tiff,
            encode_tiff(&rgba_spec, &rgba_data).unwrap(),
        ),
        (CodecFormat::Webp, VP8X_ALPH_13X11.to_vec()),
        (
            CodecFormat::Exr,
            encode_exr(&f32_rgb_spec, &f32_rgb_data).unwrap(),
        ),
        (
            CodecFormat::Gif,
            encode_gif(&rgba_spec, &rgba_data).unwrap(),
        ),
        (
            CodecFormat::Bmp,
            encode_bmp(&rgba_spec, &rgba_data).unwrap(),
        ),
        (
            CodecFormat::Tga,
            encode_tga(&rgba_spec, &rgba_data).unwrap(),
        ),
        (
            CodecFormat::Hdr,
            encode_hdr(&f32_rgb_spec, &f32_rgb_data).unwrap(),
        ),
        (
            CodecFormat::Ico,
            encode_ico_entries(&[IcoEntryInput {
                spec: &rgba_spec,
                data: &rgba_data,
                payload: IcoPayloadFormat::Bmp,
            }])
            .unwrap(),
        ),
        (
            CodecFormat::Avif,
            encode_avif_with_options(
                &rgb_spec,
                &rgb_data,
                AvifEncodeOptions {
                    quality: 80.0,
                    alpha_quality: 80.0,
                    speed: 10,
                    bit_depth: AvifBitDepth::Eight,
                },
            )
            .unwrap(),
        ),
        (CodecFormat::Pnm, encode_pnm(&rgb_spec, &rgb_data).unwrap()),
        (
            CodecFormat::Qoi,
            encode_qoi(&rgba_spec, &rgba_data).unwrap(),
        ),
        (
            CodecFormat::Dng,
            libimg_raw::encode_dng_simple(&mosaic).unwrap(),
        ),
        (CodecFormat::Farbfeld, {
            let ff_spec =
                ImageSpec::new(rgba_spec.width, rgba_spec.height, PixelFormat::RGBA16).unwrap();
            let ff_data: Vec<u8> = rgba_data
                .iter()
                .flat_map(|&b| (u16::from(b) * 257).to_ne_bytes())
                .collect();
            encode_farbfeld(&ff_spec, &ff_data).unwrap()
        }),
        (
            CodecFormat::Dds,
            encode_dds(&rgba_spec, &rgba_data).unwrap(),
        ),
        (CodecFormat::Psd, {
            let mut psd = Vec::with_capacity(40 + rgb_data.len());
            psd.extend_from_slice(b"8BPS");
            psd.extend_from_slice(&1u16.to_be_bytes());
            psd.extend_from_slice(&[0u8; 6]);
            psd.extend_from_slice(&3u16.to_be_bytes());
            psd.extend_from_slice(&rgb_spec.height.to_be_bytes());
            psd.extend_from_slice(&rgb_spec.width.to_be_bytes());
            psd.extend_from_slice(&8u16.to_be_bytes());
            psd.extend_from_slice(&3u16.to_be_bytes());
            psd.extend_from_slice(&[0u8; 12]); // empty color mode, resources, layer/mask
            psd.extend_from_slice(&0u16.to_be_bytes()); // Raw
            for ch in 0..3 {
                for px in rgb_data.as_chunks::<3>().0 {
                    psd.push(px[ch]);
                }
            }
            psd
        }),
    ];
    assert_eq!(families.len(), 17);

    for (fmt, bytes) in &families {
        let (got_fmt, expected) = decode_auto(bytes, &budget).unwrap();
        assert_eq!(got_fmt, *fmt);
        for chunk in [1usize, 7, 63, 4096] {
            let lbl = format!("stream17 {fmt:?}");
            assert_chunked_source_parity(bytes, *fmt, &expected, &budget, chunk, &lbl);
            if matches!(
                fmt,
                CodecFormat::Png | CodecFormat::Pnm | CodecFormat::Qoi | CodecFormat::Farbfeld
            ) {
                assert_row_stream_parity(bytes, &expected, &budget, chunk, 5, &lbl);
            }
        }
    }

    // > 64 KiB payloads crossing PREFLIGHT_HEADER_WINDOW with incompressible noise.
    let (lw, lh) = (160u32, 120u32); // 160*120*4 = 76,800 > 65,536
    let big_rgba: Vec<u8> = (0..(lw * lh * 4) as usize).map(|_| rng.next_u8()).collect();
    let big_spec = ImageSpec::new(lw, lh, PixelFormat::RGBA8).unwrap();
    for (fmt, bytes) in [
        (CodecFormat::Png, encode_png(&big_spec, &big_rgba).unwrap()),
        (CodecFormat::Pnm, encode_pnm(&big_spec, &big_rgba).unwrap()),
        (CodecFormat::Qoi, encode_qoi(&big_spec, &big_rgba).unwrap()),
    ] {
        assert!(
            bytes.len() > PREFLIGHT_HEADER_WINDOW,
            "{fmt:?} len={}",
            bytes.len()
        );
        let (_, expected) = decode_auto(&bytes, &budget).unwrap();
        let lbl = format!("big64k {fmt:?}");
        assert_chunked_source_parity(&bytes, fmt, &expected, &budget, 1021, &lbl);
        assert_row_stream_parity(&bytes, &expected, &budget, 317, 7, &lbl);
    }

    let big_tiff = encode_tiff(&big_spec, &big_rgba).unwrap();
    assert!(big_tiff.len() > PREFLIGHT_HEADER_WINDOW);
    let expected_tiff = decode_tiff(&big_tiff, &budget).unwrap();
    assert_seekable_stream_parity(&big_tiff, &expected_tiff, &budget, 509, "big64k tiff");

    // > 64 KiB farbfeld, DDS, and PSD crossing PREFLIGHT_HEADER_WINDOW.
    let big_ff_spec = ImageSpec::new(lw, lh, PixelFormat::RGBA16).unwrap();
    let big_ff_data: Vec<u8> = big_rgba
        .iter()
        .flat_map(|&b| (u16::from(b) * 257).to_ne_bytes())
        .collect();
    let big_ff = encode_farbfeld(&big_ff_spec, &big_ff_data).unwrap();
    assert!(big_ff.len() > PREFLIGHT_HEADER_WINDOW);
    let (_, expected_ff) = decode_auto(&big_ff, &budget).unwrap();
    assert_chunked_source_parity(
        &big_ff,
        CodecFormat::Farbfeld,
        &expected_ff,
        &budget,
        1021,
        "big64k ff",
    );
    assert_row_stream_parity(&big_ff, &expected_ff, &budget, 317, 7, "big64k ff");

    let big_dds = encode_dds(&big_spec, &big_rgba).unwrap();
    assert!(big_dds.len() > PREFLIGHT_HEADER_WINDOW);
    let (_, expected_dds) = decode_auto(&big_dds, &budget).unwrap();
    assert_chunked_source_parity(
        &big_dds,
        CodecFormat::Dds,
        &expected_dds,
        &budget,
        1021,
        "big64k dds",
    );

    let mut big_psd = Vec::with_capacity(40 + big_rgba.len());
    big_psd.extend_from_slice(b"8BPS\x00\x01\0\0\0\0\0\0\x00\x04");
    big_psd.extend_from_slice(&lh.to_be_bytes());
    big_psd.extend_from_slice(&lw.to_be_bytes());
    big_psd.extend_from_slice(&8u16.to_be_bytes());
    big_psd.extend_from_slice(&3u16.to_be_bytes());
    big_psd.extend_from_slice(&[0u8; 14]); // empty sections + Raw compression
    for ch in 0..4 {
        for px in big_rgba.as_chunks::<4>().0 {
            big_psd.push(px[ch]);
        }
    }
    assert!(big_psd.len() > PREFLIGHT_HEADER_WINDOW);
    let (_, expected_psd) = decode_auto(&big_psd, &budget).unwrap();
    assert_chunked_source_parity(
        &big_psd,
        CodecFormat::Psd,
        &expected_psd,
        &budget,
        1021,
        "big64k psd",
    );
}

#[test]
fn farbfeld_dds_psd_edge_dimensions_and_registry_matrix() {
    let budget = ResourceBudget::default();
    let mut reg = libimg_core::CodecRegistry::new();
    libimg_codec::register_builtin_codecs(&mut reg).unwrap();
    #[cfg(feature = "raw")]
    assert_eq!(
        reg.list().len(),
        if cfg!(feature = "jxl") { 19 } else { 18 },
        "expected all built-in codecs"
    );

    // Odd/non-multiple-of-4/1x1/prime dimensions for farbfeld, DDS (RGBA8 + BC1), and PSD/PSB.
    for (w, h) in [(1u32, 1), (1, 7), (7, 1), (3, 5), (17, 13)] {
        let px = (w * h) as usize;
        let rgba16: Vec<u8> = (0..px * 4)
            .flat_map(|i| ((i as u16).wrapping_mul(0x1357)).to_ne_bytes())
            .collect();
        let ff_spec = ImageSpec::new(w, h, PixelFormat::RGBA16).unwrap();
        let ff = encode_farbfeld(&ff_spec, &rgba16).unwrap();
        assert_eq!(sniff_container(&ff), ContainerKind::Farbfeld);
        let (fmt, dec) = decode_auto(&ff, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Farbfeld);
        assert_eq!(dec.dimensions(), (w, h));
        assert_eq!(dec.data, rgba16);

        let rgba8: Vec<u8> = (0..px * 4).map(|i| (i * 37 + 11) as u8).collect();
        let dds_spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
        let dds = encode_dds(&dds_spec, &rgba8).unwrap();
        assert_eq!(sniff_container(&dds), ContainerKind::Dds);
        let (fmt, dec) = decode_auto(&dds, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Dds);
        assert_eq!(dec.dimensions(), (w, h));
        assert_eq!(dec.data, rgba8);

        // Non-multiple-of-4 DDS BC1 (DXT1) solid white (0xFFFF) clipped to (w, h).
        let bc1_blocks = (w.div_ceil(4) * h.div_ceil(4)) as usize;
        let bc1_len = bc1_blocks * 8;
        let mut bc1 = Vec::with_capacity(128 + bc1_len);
        bc1.extend_from_slice(b"DDS ");
        for f in [124u32, 0x8_1007, h, w, bc1_len as u32, 0, 1] {
            bc1.extend_from_slice(&f.to_le_bytes());
        }
        bc1.extend_from_slice(&[0u8; 44]);
        bc1.extend_from_slice(&32u32.to_le_bytes());
        bc1.extend_from_slice(&4u32.to_le_bytes());
        bc1.extend_from_slice(b"DXT1");
        bc1.extend_from_slice(&[0u8; 20]);
        bc1.extend_from_slice(&0x1000u32.to_le_bytes());
        bc1.extend_from_slice(&[0u8; 16]);
        for _ in 0..bc1_blocks {
            bc1.extend_from_slice(&[0xFF, 0xFF, 0x00, 0x00, 0, 0, 0, 0]);
        }
        let (fmt, dec_bc1) = decode_auto(&bc1, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Dds);
        assert_eq!(dec_bc1.dimensions(), (w, h));
        assert_eq!(dec_bc1.data, vec![255u8; px * 4]);

        // PSB v2 Grayscale 8-bit Raw.
        let gray: Vec<u8> = (0..px).map(|i| (i * 53) as u8).collect();
        let mut psb = Vec::with_capacity(44 + px);
        psb.extend_from_slice(b"8BPS\x00\x02\0\0\0\0\0\0\x00\x01");
        psb.extend_from_slice(&h.to_be_bytes());
        psb.extend_from_slice(&w.to_be_bytes());
        psb.extend_from_slice(&8u16.to_be_bytes());
        psb.extend_from_slice(&1u16.to_be_bytes());
        psb.extend_from_slice(&[0u8; 4 + 4 + 8 + 2]); // cm, ir, 64-bit lm, Raw
        psb.extend_from_slice(&gray);
        assert_eq!(sniff_container(&psb), ContainerKind::Psd);
        let (fmt, dec) = decode_auto(&psb, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Psd);
        assert_eq!(dec.dimensions(), (w, h));
        assert_eq!(dec.data, gray);
    }
}

#[test]
fn jpeg_encode_adversarial_bounds_and_registry() {
    let mut reg = libimg_core::CodecRegistry::new();
    libimg_codec::register_builtin_codecs(&mut reg).unwrap();
    assert_eq!(
        reg.get("jpeg").expect("jpeg codec").can_encode,
        cfg!(feature = "jpeg_encode")
    );

    #[cfg(not(feature = "jpeg_encode"))]
    {
        let spec = ImageSpec::new(4, 4, PixelFormat::RGB8).unwrap();
        let img = DecodedImage::new(
            spec,
            libimg_core::DecodeCapabilities::default(),
            vec![0; 48],
        )
        .unwrap();
        assert!(matches!(
            libimg_codec::encode_format(&img, CodecFormat::Jpeg),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    #[cfg(feature = "jpeg_encode")]
    {
        use libimg_codec::{
            JPEG_ICC_MAX_TOTAL_BYTES, JpegEncodeOptions, JpegSubsampling as EncSub, encode_jpeg,
            encode_jpeg_with_budget, encode_jpeg_with_options,
        };

        let budget = ResourceBudget::default();
        let spec8 = ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap();
        let rgb8 = vec![100u8; 8 * 8 * 3];

        // Quality bounds: 0, 101, 255 rejected; 1 and 100 accepted.
        for bad_q in [0u8, 101, 255] {
            let err = encode_jpeg_with_options(
                &spec8,
                &rgb8,
                JpegEncodeOptions {
                    quality: bad_q,
                    subsampling: EncSub::S420,
                },
            )
            .unwrap_err();
            assert!(
                matches!(err, ImgError::MalformedContainer { .. }),
                "q={bad_q}: {err:?}"
            );
        }
        for ok_q in [1u8, 100] {
            assert!(
                encode_jpeg_with_options(
                    &spec8,
                    &rgb8,
                    JpegEncodeOptions {
                        quality: ok_q,
                        subsampling: EncSub::S420,
                    },
                )
                .is_ok()
            );
        }

        // Zero dimensions rejected.
        for (w, h) in [(0u32, 8), (8, 0), (0, 0)] {
            let mut zero = spec8.clone();
            zero.width = w;
            zero.height = h;
            assert!(matches!(
                encode_jpeg(&zero, &[]),
                Err(ImgError::MalformedContainer { .. })
            ));
        }

        // SOF0 16-bit limit (65_536 fits default max_width=65_536, must fail SOF0 check).
        for (w, h) in [(65_536u32, 1), (1, 65_536)] {
            let over = ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap();
            assert!(matches!(
                encode_jpeg(&over, &[]),
                Err(ImgError::MalformedContainer {
                    limit: Some(65_535),
                    observed: Some(65_536),
                    ..
                })
            ));
        }
        // 65_535 x 1 succeeds and passes preflight.
        let max_w_spec = ImageSpec::new(65_535, 1, PixelFormat::GRAY8).unwrap();
        let max_w_jpg = encode_jpeg(&max_w_spec, &vec![128u8; 65_535]).unwrap();
        let max_w_rep = check_container_preflight(&max_w_jpg, &budget).unwrap();
        assert_eq!((max_w_rep.width, max_w_rep.height), (Some(65_535), Some(1)));

        // Dimension & pixel budget checks fire before data-length check / allocation.
        let huge_px = ImageSpec::new(65_535, 65_535, PixelFormat::RGB8).unwrap();
        assert!(matches!(
            encode_jpeg(&huge_px, &[]),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::Pixels,
                ..
            })
        ));
        let tight_w = ResourceBudget {
            max_width: 7,
            ..budget.clone()
        };
        assert!(matches!(
            encode_jpeg_with_budget(&spec8, &rgb8, JpegEncodeOptions::default(), None, &tight_w),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::Width,
                ..
            })
        ));
        let tight_h = ResourceBudget {
            max_height: 7,
            ..budget.clone()
        };
        assert!(matches!(
            encode_jpeg_with_budget(&spec8, &rgb8, JpegEncodeOptions::default(), None, &tight_h),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::Height,
                ..
            })
        ));
        let invalid_budget = ResourceBudget {
            max_live_bytes: 0,
            ..budget.clone()
        };
        assert!(matches!(
            encode_jpeg_with_budget(
                &spec8,
                &rgb8,
                JpegEncodeOptions::default(),
                None,
                &invalid_budget,
            ),
            Err(ImgError::MalformedContainer { .. })
        ));

        // Allocation budget: below framing, below input raster, and exact output-len boundary.
        let below_header = ResourceBudget {
            max_live_bytes: 624,
            ..budget.clone()
        };
        assert!(matches!(
            encode_jpeg_with_budget(
                &spec8,
                &rgb8,
                JpegEncodeOptions::default(),
                None,
                &below_header,
            ),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));
        let spec64 = ImageSpec::new(64, 64, PixelFormat::RGB8).unwrap();
        let below_raster = ResourceBudget {
            max_live_bytes: 4096,
            ..budget.clone()
        };
        assert!(matches!(
            encode_jpeg_with_budget(
                &spec64,
                &[],
                JpegEncodeOptions::default(),
                None,
                &below_raster,
            ),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));
        let mut rng = SplitMix64::new(0x9E37_79B9);
        let noise: Vec<u8> = (0..16 * 16 * 3).map(|_| rng.next_u8()).collect();
        let spec16 = ImageSpec::new(16, 16, PixelFormat::RGB8).unwrap();
        let q100 = JpegEncodeOptions {
            quality: 100,
            subsampling: EncSub::S444,
        };
        let full = encode_jpeg_with_options(&spec16, &noise, q100).unwrap();
        assert!(full.len() > noise.len(), "expected Q100 noise > raw 768 B");
        let exact_budget = ResourceBudget {
            max_live_bytes: full.len() as u64,
            ..budget.clone()
        };
        assert_eq!(
            encode_jpeg_with_budget(&spec16, &noise, q100, None, &exact_budget).unwrap(),
            full
        );
        let short_budget = ResourceBudget {
            max_live_bytes: (full.len() - 1) as u64,
            ..budget.clone()
        };
        assert!(matches!(
            encode_jpeg_with_budget(&spec16, &noise, q100, None, &short_budget),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));

        // Metadata budget & 255-chunk APP2 ICC cap.
        let mut icc_spec = spec8.clone();
        icc_spec.color.icc_profile = Some(Arc::from(vec![0xABu8; 256]));
        let tight_meta = ResourceBudget {
            max_metadata_bytes: 128,
            ..budget.clone()
        };
        assert!(matches!(
            encode_jpeg_with_budget(
                &icc_spec,
                &rgb8,
                JpegEncodeOptions::default(),
                None,
                &tight_meta,
            ),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::MetadataBytes,
                ..
            })
        ));
        icc_spec.color.icc_profile = Some(Arc::from(vec![0u8; JPEG_ICC_MAX_TOTAL_BYTES + 1]));
        let big_meta = ResourceBudget {
            max_metadata_bytes: 64 * 1024 * 1024,
            ..budget
        };
        assert!(matches!(
            encode_jpeg_with_budget(
                &icc_spec,
                &rgb8,
                JpegEncodeOptions::default(),
                None,
                &big_meta,
            ),
            Err(ImgError::MalformedContainer { .. })
        ));

        // Single-segment APP1 EXIF cap (65_533 - 6 = 65_527 bytes) fails fast before encoding.
        let mut exif_spec = spec8.clone();
        exif_spec.exif = Some(Arc::from(vec![0u8; 65_528]));
        assert!(matches!(
            encode_jpeg(&exif_spec, &rgb8),
            Err(ImgError::MalformedContainer {
                limit: Some(65_527),
                observed: Some(65_528),
                ..
            })
        ));

        // Input byte-length mismatch (short & long).
        assert!(matches!(
            encode_jpeg(&spec8, &rgb8[..rgb8.len() - 1]),
            Err(ImgError::MalformedContainer { .. })
        ));
        let mut long = rgb8;
        long.push(0);
        assert!(matches!(
            encode_jpeg(&spec8, &long),
            Err(ImgError::MalformedContainer { .. })
        ));

        // Unsupported pixel formats (layouts, sample types, planar, sub-8-bit).
        let bad_fmts = [
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U8,
                BitDepth::B8,
                false,
            )
            .unwrap(),
            PixelFormat::new(ChannelLayout::Bgr, SampleType::U8, BitDepth::B8, false).unwrap(),
            PixelFormat::new(ChannelLayout::Bgra, SampleType::U8, BitDepth::B8, false).unwrap(),
            PixelFormat::GRAY16,
            PixelFormat::RGBA16,
            PixelFormat::RGBA_F32,
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap(),
            PixelFormat::new(
                ChannelLayout::Gray,
                SampleType::U8,
                BitDepth::new(4).unwrap(),
                false,
            )
            .unwrap(),
        ];
        for fmt in bad_fmts {
            let s = ImageSpec::new(2, 2, fmt).unwrap();
            let buf = vec![0u8; s.buffer_bytes().unwrap()];
            assert!(
                matches!(
                    encode_jpeg(&s, &buf),
                    Err(ImgError::UnsupportedFeature { .. })
                ),
                "expected UnsupportedFeature for {fmt:?}"
            );
        }
    }
}
