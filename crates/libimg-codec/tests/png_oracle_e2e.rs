#![cfg(feature = "png")]

//! Public-API end-to-end PNG (ISO/IEC 15948) and APNG 1.0 conformance and
//! bidirectional differential oracle tests against `png 0.18` (dev-dependency only).

use std::borrow::Cow;
use std::io::{self, Cursor, Read, Write};
use std::sync::Arc;

use flate2::Compression as FlateCompression;
use flate2::write::ZlibEncoder;
use libimg_codec::stream::{
    PngStreamSink, RowDecoder, SharedBuffer, StreamSink, open_stream_decoder,
};
use libimg_codec::{
    DecodedImage, FrameBlend, FrameDisposal, ImageFrame, ImageSequence, LoopCount,
    build_minimal_exif_orientation, decode_png, decode_png_frames, encode_png, encode_png_frames,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, Cicp, DecodeCapabilities, ImageSpec, ImgError,
    Orientation, PixelFormat, ResourceBudget, SampleType,
};
use libimg_test::containers::{
    PngEncodeOptions, encode_png_adam7, encode_png_custom, inject_png_chunk_before_iend,
    png_chunk_crc,
};
use libimg_test::generators::SplitMix64;

const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn zlib_compress(data: &[u8], level: FlateCompression) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), level);
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn make_ihdr(w: u32, h: u32, bd: u8, ct: u8, comp: u8, filt: u8, interlace: u8) -> [u8; 13] {
    let mut out = [0u8; 13];
    out[0..4].copy_from_slice(&w.to_be_bytes());
    out[4..8].copy_from_slice(&h.to_be_bytes());
    out[8] = bd;
    out[9] = ct;
    out[10] = comp;
    out[11] = filt;
    out[12] = interlace;
    out
}

fn assemble_png(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut out = Vec::from(PNG_SIG);
    for (ctype, payload) in chunks {
        out.extend_from_slice(&png_chunk_crc(ctype, payload));
    }
    out
}

fn inject_after_ihdr(png_bytes: &[u8], ctype: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let chunk = png_chunk_crc(ctype, payload);
    let mut out = Vec::with_capacity(png_bytes.len() + chunk.len());
    out.extend_from_slice(&png_bytes[..33]);
    out.extend_from_slice(&chunk);
    out.extend_from_slice(&png_bytes[33..]);
    out
}

fn inject_before_idat(png_bytes: &[u8], ctype: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut pos = 8usize;
    while pos + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes(png_bytes[pos..pos + 4].try_into().unwrap()) as usize;
        if &png_bytes[pos + 4..pos + 8] == b"IDAT" {
            let chunk = png_chunk_crc(ctype, payload);
            let mut out = Vec::with_capacity(png_bytes.len() + chunk.len());
            out.extend_from_slice(&png_bytes[..pos]);
            out.extend_from_slice(&chunk);
            out.extend_from_slice(&png_bytes[pos..]);
            return out;
        }
        pos += 12 + len;
    }
    panic!("no IDAT chunk found");
}

fn extract_idat(png_bytes: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut pre = Vec::from(&png_bytes[..8]);
    let mut idat = Vec::new();
    let mut post = Vec::new();
    let mut saw_idat = false;
    let mut pos = 8usize;
    while pos + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes(png_bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ct = &png_bytes[pos + 4..pos + 8];
        let end = pos + 12 + len;
        if ct == b"IDAT" {
            saw_idat = true;
            idat.extend_from_slice(&png_bytes[pos + 8..pos + 8 + len]);
        } else if !saw_idat {
            pre.extend_from_slice(&png_bytes[pos..end]);
        } else {
            post.extend_from_slice(&png_bytes[pos..end]);
        }
        pos = end;
        if ct == b"IEND" {
            break;
        }
    }
    (pre, idat, post)
}

fn make_iccp_payload(name: &[u8], raw_icc: &[u8], level: FlateCompression) -> Vec<u8> {
    let mut p = Vec::with_capacity(name.len() + 2 + raw_icc.len());
    p.extend_from_slice(name);
    p.push(0);
    p.push(0);
    p.extend_from_slice(&zlib_compress(raw_icc, level));
    p
}

fn make_fake_icc(len: usize, declared: u32) -> Vec<u8> {
    let mut raw: Vec<u8> = (0..len).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
    if len >= 4 {
        raw[..4].copy_from_slice(&declared.to_be_bytes());
    }
    raw
}

fn make_fctl(
    seq: u32,
    rect: (u32, u32, u32, u32),
    delay: (u16, u16),
    dispose: u8,
    blend: u8,
) -> [u8; 26] {
    let mut b = [0u8; 26];
    b[0..4].copy_from_slice(&seq.to_be_bytes());
    b[4..8].copy_from_slice(&rect.0.to_be_bytes());
    b[8..12].copy_from_slice(&rect.1.to_be_bytes());
    b[12..16].copy_from_slice(&rect.2.to_be_bytes());
    b[16..20].copy_from_slice(&rect.3.to_be_bytes());
    b[20..22].copy_from_slice(&delay.0.to_be_bytes());
    b[22..24].copy_from_slice(&delay.1.to_be_bytes());
    b[24] = dispose;
    b[25] = blend;
    b
}

fn make_fdat(seq: u32, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + data.len());
    out.extend_from_slice(&seq.to_be_bytes());
    out.extend_from_slice(data);
    out
}

fn pack_subbyte(w: u32, h: u32, bits: u8, vals: &[u8], pad_ones: bool) -> Vec<u8> {
    let b = usize::from(bits);
    let spb = 8 / b;
    let stride = (w as usize * b).div_ceil(8);
    let mask = (1u8 << b) - 1;
    let mut out = vec![if pad_ones { 0xFFu8 } else { 0u8 }; stride * h as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let v = vals[y * w as usize + x] & mask;
            let shift = 8 - b * (1 + (x % spb));
            let slot = &mut out[y * stride + x / spb];
            *slot = (*slot & !(mask << shift)) | (v << shift);
        }
    }
    out
}

fn oracle_decode_png(
    bytes: &[u8],
) -> Result<(u32, u32, ChannelLayout, SampleType, Vec<u8>), png::DecodingError> {
    let mut dec = png::Decoder::new(Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND);
    dec.set_ignore_text_chunk(true);
    dec.set_ignore_iccp_chunk(true);
    let mut reader = dec.read_info()?;
    let (ct, bd) = reader.output_color_type();
    let layout = match ct {
        png::ColorType::Grayscale => ChannelLayout::Gray,
        png::ColorType::GrayscaleAlpha => ChannelLayout::GrayAlpha,
        png::ColorType::Rgb => ChannelLayout::Rgb,
        png::ColorType::Rgba => ChannelLayout::Rgba,
        png::ColorType::Indexed => panic!("oracle left indexed unexpanded"),
    };
    let st = match bd {
        png::BitDepth::Eight => SampleType::U8,
        png::BitDepth::Sixteen => SampleType::U16,
        other => panic!("unexpected oracle bit depth {other:?}"),
    };
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf)?;
    buf.truncate(info.buffer_size());
    if st == SampleType::U16 {
        for pair in buf.as_chunks_mut::<2>().0 {
            let v = u16::from_be_bytes(*pair);
            *pair = v.to_ne_bytes();
        }
    }
    Ok((info.width, info.height, layout, st, buf))
}

fn assert_matches_png_oracle(bytes: &[u8], check_stream: bool, ctx: &str) -> DecodedImage {
    let budget = ResourceBudget::default();
    let (ow, oh, olayout, ost, odata) =
        oracle_decode_png(bytes).unwrap_or_else(|e| panic!("{ctx}: png 0.18 failed: {e}"));
    let got = decode_png(bytes, &budget)
        .unwrap_or_else(|e| panic!("{ctx}: libimg decode_png failed: {e}"));
    assert_eq!(got.spec.width, ow, "{ctx}: width");
    assert_eq!(got.spec.height, oh, "{ctx}: height");
    assert_eq!(got.spec.format.layout, olayout, "{ctx}: layout");
    assert_eq!(got.spec.format.sample_type, ost, "{ctx}: sample_type");
    assert_eq!(
        got.spec.color.alpha,
        if olayout.has_alpha() {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        "{ctx}: alpha"
    );
    assert_eq!(got.data, odata, "{ctx}: pixels");

    let got_simd = libimg_codec::PreflightedBytes::check(bytes, &budget)
        .and_then(|p| p.decode_format_with_simd(libimg_codec::CodecFormat::Png, true))
        .unwrap_or_else(|e| panic!("{ctx}: libimg decode_format_with_simd failed: {e}"));
    assert_eq!(got_simd.data, odata, "{ctx}: simd pixels");

    if check_stream {
        for simd in [false, true] {
            let mut sdec = open_stream_decoder(Cursor::new(bytes), &budget)
                .unwrap_or_else(|e| panic!("{ctx}: open_stream_decoder failed: {e}"));
            sdec.set_simd_enabled(simd);
            assert_eq!(sdec.spec().format, got.spec.format, "{ctx}: stream format");
            assert_eq!(sdec.spec().color, got.spec.color, "{ctx}: stream color");
            let rb = sdec.spec().row_bytes().unwrap();
            let mut row = vec![0u8; rb];
            let mut streamed = Vec::with_capacity(odata.len());
            while sdec
                .read_next_row(&mut row)
                .unwrap_or_else(|e| panic!("{ctx}: stream read_next_row (simd={simd}) failed: {e}"))
            {
                streamed.extend_from_slice(&row);
            }
            sdec.finish()
                .unwrap_or_else(|e| panic!("{ctx}: stream finish (simd={simd}) failed: {e}"));
            assert_eq!(streamed, odata, "{ctx}: streamed pixels (simd={simd})");
        }
    }
    got
}

fn make_palette(count: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|i| {
            let b = i as u8;
            [
                b.wrapping_mul(37).wrapping_add(5),
                255u8.wrapping_sub(b.wrapping_mul(19)),
                b.wrapping_mul(73) ^ 0xA5,
            ]
        })
        .collect()
}

const ALL_15_FORMATS: &[(png::ColorType, png::BitDepth, u8, usize)] = &[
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

fn gen_wire_pixels(
    rng: &mut SplitMix64,
    w: u32,
    h: u32,
    bits: u8,
    channels: usize,
    max_idx: Option<usize>,
    pad_ones: bool,
) -> Vec<u8> {
    let px = (w * h) as usize;
    if bits < 8 {
        let bound = max_idx.unwrap_or(1usize << bits);
        let vals: Vec<u8> = (0..px)
            .map(|_| (rng.next_u8() as usize % bound) as u8)
            .collect();
        pack_subbyte(w, h, bits, &vals, pad_ones)
    } else if bits == 8 {
        if let Some(bound) = max_idx {
            (0..px)
                .map(|_| (rng.next_u8() as usize % bound) as u8)
                .collect()
        } else {
            (0..px * channels).map(|_| rng.next_u8()).collect()
        }
    } else {
        (0..px * channels * 2).map(|_| rng.next_u8()).collect()
    }
}

#[test]
fn e2e_all_color_types_bit_depths_and_filters_vs_png_oracle() {
    let mut rng = SplitMix64::new(0x7007_0001);
    let filters = [
        png::Filter::NoFilter,
        png::Filter::Sub,
        png::Filter::Up,
        png::Filter::Avg,
        png::Filter::Paeth,
        png::Filter::Adaptive,
    ];
    let dims = [
        (1, 1),
        (2, 1),
        (3, 5),
        (7, 3),
        (8, 8),
        (9, 7),
        (17, 13),
        (33, 19),
    ];

    for &(ct, bd, bits, ch) in ALL_15_FORMATS {
        let pal_len = (1usize << bits.min(8)).min(256);
        let pal = (ct == png::ColorType::Indexed).then(|| make_palette(pal_len));
        for &(w, h) in &dims {
            for &filter in &filters {
                let pad_ones = bits < 8 && (w + h) % 2 == 1;
                let raw = gen_wire_pixels(
                    &mut rng,
                    w,
                    h,
                    bits,
                    ch,
                    pal.as_ref().map(|_| pal_len),
                    pad_ones,
                );
                let bytes = encode_png_custom(
                    &PngEncodeOptions {
                        width: w,
                        height: h,
                        color_type: ct,
                        bit_depth: bd,
                        filter,
                        palette: pal.as_deref(),
                        trns: None,
                    },
                    &raw,
                );
                assert_matches_png_oracle(
                    &bytes,
                    true,
                    &format!("{ct:?}/{bits}b {w}x{h} {filter:?} pad={pad_ones}"),
                );
            }
        }
    }

    // Mixed per-row filters (including Avg & Paeth on row 0) across all 6 filter bpp values
    // (1, 2, 3, 4, 6, 8) using raw filtered streams with exact Paeth tie-breaking residuals.
    for (ct, bd, bpp) in [
        (0u8, 8u8, 1usize),
        (4, 8, 2),
        (2, 8, 3),
        (6, 8, 4),
        (2, 16, 6),
        (6, 16, 8),
    ] {
        let (w, h) = (19u32, 15u32);
        let rb = w as usize * bpp;
        for first_filter in 0..=4u8 {
            let mut filtered = Vec::with_capacity(h as usize * (rb + 1));
            for y in 0..h as usize {
                filtered.push((first_filter + y as u8) % 5);
                for x in 0..rb {
                    // Mix deterministic tie-inducing values (0, 128, 255, equal pairs) and RNG.
                    let v = match (y, x % 4) {
                        (0, 0) => 100,
                        (0, 1) => 100,
                        (1, 0) => 0,
                        (1, 1) => 255,
                        _ => rng.next_u8(),
                    };
                    filtered.push(v);
                }
            }
            let ihdr = make_ihdr(w, h, bd, ct, 0, 0, 0);
            let idat = zlib_compress(&filtered, FlateCompression::fast());
            let bytes = assemble_png(&[(b"IHDR", &ihdr), (b"IDAT", &idat), (b"IEND", &[])]);
            assert_matches_png_oracle(&bytes, true, &format!("mixed bpp={bpp} f0={first_filter}"));
        }
    }
}

#[test]
fn e2e_plte_and_trns_expansion_and_edge_cases() {
    let mut rng = SplitMix64::new(0x7007_0002);
    let budget = ResourceBudget::default();

    // Indexed 1/2/4/8 with partial/full PLTE and none/empty/partial/full tRNS.
    for (bd, bits, pal_counts) in [
        (png::BitDepth::One, 1u8, &[1usize, 2][..]),
        (png::BitDepth::Two, 2, &[1, 3, 4][..]),
        (png::BitDepth::Four, 4, &[1, 7, 13, 16][..]),
        (png::BitDepth::Eight, 8, &[1, 13, 200, 256][..]),
    ] {
        for &pc in pal_counts {
            let pal = make_palette(pc);
            let raw = gen_wire_pixels(&mut rng, 15, 9, bits, 1, Some(pc), true);
            let trns_lens = [0usize, 1, pc / 2, pc];
            for &tl in &trns_lens {
                let alphas: Vec<u8> = (0..tl).map(|i| ((i * 53) & 0xFF) as u8).collect();
                let bytes = encode_png_custom(
                    &PngEncodeOptions {
                        width: 15,
                        height: 9,
                        color_type: png::ColorType::Indexed,
                        bit_depth: bd,
                        filter: png::Filter::Paeth,
                        palette: Some(&pal),
                        trns: Some(&alphas),
                    },
                    &raw,
                );
                let dec = assert_matches_png_oracle(
                    &bytes,
                    true,
                    &format!("idx{bits} pal={pc} trns={tl}"),
                );
                assert_eq!(
                    dec.spec.format.layout,
                    if tl == 0 {
                        ChannelLayout::Rgb
                    } else {
                        ChannelLayout::Rgba
                    }
                );
            }
        }
    }

    // Gray 1/2/4/8/16 with tRNS key (matching 0, mid, max).
    for (bd, bits) in [
        (png::BitDepth::One, 1u8),
        (png::BitDepth::Two, 2),
        (png::BitDepth::Four, 4),
        (png::BitDepth::Eight, 8),
    ] {
        let max_v = (1u16 << bits) - 1;
        let vals: Vec<u8> = (0..11 * 5)
            .map(|i| (i as u16 % (max_v + 1)) as u8)
            .collect();
        let raw = if bits < 8 {
            pack_subbyte(11, 5, bits, &vals, true)
        } else {
            vals.clone()
        };
        for key in [0u16, max_v / 2, max_v] {
            let bytes = encode_png_custom(
                &PngEncodeOptions {
                    width: 11,
                    height: 5,
                    color_type: png::ColorType::Grayscale,
                    bit_depth: bd,
                    filter: png::Filter::Avg,
                    palette: None,
                    trns: Some(&key.to_be_bytes()),
                },
                &raw,
            );
            let dec = assert_matches_png_oracle(&bytes, true, &format!("gray{bits} trns={key}"));
            assert_eq!(dec.spec.format.layout, ChannelLayout::GrayAlpha);
        }
    }

    let g16_samples = [0u16, 1, 0x1234, 0x1235, 0x8000, u16::MAX];
    let g16_raw: Vec<u8> = g16_samples.iter().flat_map(|v| v.to_be_bytes()).collect();
    for key in [0u16, 0x1234, u16::MAX, 0x9999] {
        let bytes = encode_png_custom(
            &PngEncodeOptions {
                width: 3,
                height: 2,
                color_type: png::ColorType::Grayscale,
                bit_depth: png::BitDepth::Sixteen,
                filter: png::Filter::Sub,
                palette: None,
                trns: Some(&key.to_be_bytes()),
            },
            &g16_raw,
        );
        let dec = assert_matches_png_oracle(&bytes, true, &format!("gray16 trns={key:#x}"));
        assert_eq!(dec.spec.format.layout, ChannelLayout::GrayAlpha);
        assert_eq!(dec.spec.format.sample_type, SampleType::U16);
    }

    // RGB 8 & 16 with tRNS (exact match vs single-channel mismatch).
    let rgb8_raw = [
        10u8, 20, 30, 10, 20, 31, 10, 21, 30, 11, 20, 30, 0, 0, 0, 255, 255, 255,
    ];
    let rgb8_key = [0u8, 10, 0, 20, 0, 30];
    let rgb8_png = encode_png_custom(
        &PngEncodeOptions {
            width: 3,
            height: 2,
            color_type: png::ColorType::Rgb,
            bit_depth: png::BitDepth::Eight,
            filter: png::Filter::Up,
            palette: None,
            trns: Some(&rgb8_key),
        },
        &rgb8_raw,
    );
    let dec_rgb8 = assert_matches_png_oracle(&rgb8_png, true, "rgb8 trns");
    assert_eq!(dec_rgb8.data[3], 0);
    assert_eq!(dec_rgb8.data[7], 255);
    assert_eq!(dec_rgb8.data[11], 255);
    assert_eq!(dec_rgb8.data[15], 255);

    let rgb16_samples = [
        0x0102u16, 0x0304, 0x0506, 0x0102, 0x0304, 0x0507, 0xFFFF, 0xFFFF, 0xFFFF, 0, 0, 0,
    ];
    let rgb16_raw: Vec<u8> = rgb16_samples.iter().flat_map(|v| v.to_be_bytes()).collect();
    let rgb16_key = [0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06];
    let rgb16_png = encode_png_custom(
        &PngEncodeOptions {
            width: 2,
            height: 2,
            color_type: png::ColorType::Rgb,
            bit_depth: png::BitDepth::Sixteen,
            filter: png::Filter::Paeth,
            palette: None,
            trns: Some(&rgb16_key),
        },
        &rgb16_raw,
    );
    let dec_rgb16 = assert_matches_png_oracle(&rgb16_png, true, "rgb16 trns");
    assert_eq!(dec_rgb16.samples_u16().unwrap()[3], 0);
    assert_eq!(dec_rgb16.samples_u16().unwrap()[7], u16::MAX);

    // Optional suggested PLTE on RGB (before tRNS) and RGBA.
    let rgb_ihdr = make_ihdr(1, 1, 8, 2, 0, 0, 0);
    let rgb_idat = zlib_compress(&[0, 10, 20, 30], FlateCompression::fast());
    let rgb_opt_plte = assemble_png(&[
        (b"IHDR", &rgb_ihdr),
        (b"PLTE", &[1, 2, 3, 4, 5, 6]),
        (b"tRNS", &rgb8_key),
        (b"IDAT", &rgb_idat),
        (b"IEND", &[]),
    ]);
    assert_matches_png_oracle(&rgb_opt_plte, true, "rgb optional PLTE + tRNS");

    let rgba_ihdr = make_ihdr(1, 1, 8, 6, 0, 0, 0);
    let rgba_idat = zlib_compress(&[0, 10, 20, 30, 40], FlateCompression::fast());
    let rgba_opt_plte = assemble_png(&[
        (b"IHDR", &rgba_ihdr),
        (b"PLTE", &[1, 2, 3]),
        (b"IDAT", &rgba_idat),
        (b"IEND", &[]),
    ]);
    assert_matches_png_oracle(&rgba_opt_plte, true, "rgba optional PLTE");

    // Invalid PLTE / tRNS cases.
    let idx8_ihdr = make_ihdr(1, 1, 8, 3, 0, 0, 0);
    let idx1_ihdr = make_ihdr(1, 1, 1, 3, 0, 0, 0);
    let idx2_ihdr = make_ihdr(1, 1, 2, 3, 0, 0, 0);
    let idx4_ihdr = make_ihdr(1, 1, 4, 3, 0, 0, 0);
    let g8_ihdr = make_ihdr(1, 1, 8, 0, 0, 0, 0);
    let ga8_ihdr = make_ihdr(1, 1, 8, 4, 0, 0, 0);
    let z_1b = zlib_compress(&[0, 0], FlateCompression::fast());
    let z_2b = zlib_compress(&[0, 0, 255], FlateCompression::fast());
    let z_oob = zlib_compress(&[0, 2], FlateCompression::fast());
    let pal3 = [1u8, 2, 3];
    let pal6 = [1u8, 2, 3, 4, 5, 6];
    let pal9 = [0u8; 9];
    let pal15 = [0u8; 15];
    let pal51 = [0u8; 51];
    let pal771 = [0u8; 771];

    let bad_cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "missing PLTE",
            assemble_png(&[(b"IHDR", &idx8_ihdr), (b"IDAT", &z_1b), (b"IEND", &[])]),
        ),
        (
            "empty PLTE",
            assemble_png(&[
                (b"IHDR", &idx8_ihdr),
                (b"PLTE", &[]),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE len 1",
            assemble_png(&[
                (b"IHDR", &idx8_ihdr),
                (b"PLTE", &[0]),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE len 4",
            assemble_png(&[
                (b"IHDR", &idx8_ihdr),
                (b"PLTE", &[0; 4]),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE len 771",
            assemble_png(&[
                (b"IHDR", &idx8_ihdr),
                (b"PLTE", &pal771),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE > 1-bit",
            assemble_png(&[
                (b"IHDR", &idx1_ihdr),
                (b"PLTE", &pal9),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE > 2-bit",
            assemble_png(&[
                (b"IHDR", &idx2_ihdr),
                (b"PLTE", &pal15),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE > 4-bit",
            assemble_png(&[
                (b"IHDR", &idx4_ihdr),
                (b"PLTE", &pal51),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "dup PLTE",
            assemble_png(&[
                (b"IHDR", &idx8_ihdr),
                (b"PLTE", &pal3),
                (b"PLTE", &pal3),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE on gray",
            assemble_png(&[
                (b"IHDR", &g8_ihdr),
                (b"PLTE", &pal3),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE on gray_alpha",
            assemble_png(&[
                (b"IHDR", &ga8_ihdr),
                (b"PLTE", &pal3),
                (b"IDAT", &z_2b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE after tRNS",
            assemble_png(&[
                (b"IHDR", &rgb_ihdr),
                (b"tRNS", &rgb8_key),
                (b"PLTE", &pal3),
                (b"IDAT", &rgb_idat),
                (b"IEND", &[]),
            ]),
        ),
        (
            "PLTE after IDAT",
            assemble_png(&[
                (b"IHDR", &rgb_ihdr),
                (b"IDAT", &rgb_idat),
                (b"PLTE", &pal3),
                (b"IEND", &[]),
            ]),
        ),
        (
            "tRNS before PLTE",
            assemble_png(&[
                (b"IHDR", &idx8_ihdr),
                (b"tRNS", &[0]),
                (b"PLTE", &pal3),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "tRNS > PLTE",
            assemble_png(&[
                (b"IHDR", &idx8_ihdr),
                (b"PLTE", &pal3),
                (b"tRNS", &[0, 1]),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "dup tRNS",
            assemble_png(&[
                (b"IHDR", &g8_ihdr),
                (b"tRNS", &[0, 0]),
                (b"tRNS", &[0, 1]),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "gray tRNS len 1",
            assemble_png(&[
                (b"IHDR", &g8_ihdr),
                (b"tRNS", &[0]),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "gray tRNS len 3",
            assemble_png(&[
                (b"IHDR", &g8_ihdr),
                (b"tRNS", &[0; 3]),
                (b"IDAT", &z_1b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "rgb tRNS len 5",
            assemble_png(&[
                (b"IHDR", &rgb_ihdr),
                (b"tRNS", &[0; 5]),
                (b"IDAT", &rgb_idat),
                (b"IEND", &[]),
            ]),
        ),
        (
            "rgb tRNS len 7",
            assemble_png(&[
                (b"IHDR", &rgb_ihdr),
                (b"tRNS", &[0; 7]),
                (b"IDAT", &rgb_idat),
                (b"IEND", &[]),
            ]),
        ),
        (
            "tRNS on gray_alpha",
            assemble_png(&[
                (b"IHDR", &ga8_ihdr),
                (b"tRNS", &[0, 0]),
                (b"IDAT", &z_2b),
                (b"IEND", &[]),
            ]),
        ),
        (
            "tRNS on rgba",
            assemble_png(&[
                (b"IHDR", &rgba_ihdr),
                (b"tRNS", &rgb8_key),
                (b"IDAT", &rgba_idat),
                (b"IEND", &[]),
            ]),
        ),
        (
            "tRNS after IDAT",
            assemble_png(&[
                (b"IHDR", &g8_ihdr),
                (b"IDAT", &z_1b),
                (b"tRNS", &[0, 0]),
                (b"IEND", &[]),
            ]),
        ),
        (
            "palette idx oob",
            assemble_png(&[
                (b"IHDR", &idx8_ihdr),
                (b"PLTE", &pal6),
                (b"IDAT", &z_oob),
                (b"IEND", &[]),
            ]),
        ),
        (
            "palette idx oob trns",
            assemble_png(&[
                (b"IHDR", &idx8_ihdr),
                (b"PLTE", &pal6),
                (b"tRNS", &[128]),
                (b"IDAT", &z_oob),
                (b"IEND", &[]),
            ]),
        ),
    ];
    for (label, bytes) in bad_cases {
        assert!(
            matches!(
                decode_png(&bytes, &budget),
                Err(ImgError::MalformedContainer { .. })
            ),
            "{label} must fail with MalformedContainer"
        );
    }
}

#[test]
fn e2e_adam7_all_15_formats_trns_and_dimensions_vs_png_oracle() {
    let mut rng = SplitMix64::new(0x7007_ADA7);
    let filters = [
        png::Filter::NoFilter,
        png::Filter::Sub,
        png::Filter::Up,
        png::Filter::Avg,
        png::Filter::Paeth,
    ];
    let dims = [
        (1, 1),
        (1, 2),
        (2, 1),
        (1, 8),
        (8, 1),
        (3, 3),
        (4, 5),
        (5, 4),
        (6, 7),
        (7, 6),
        (8, 8),
        (9, 9),
        (15, 17),
    ];

    for &(ct, bd, bits, ch) in ALL_15_FORMATS {
        let pal_len = (1usize << bits.min(8)).min(32);
        let pal = (ct == png::ColorType::Indexed).then(|| make_palette(pal_len));
        let trns_opt: Option<Vec<u8>> = match ct {
            png::ColorType::Grayscale => Some(1u16.to_be_bytes().to_vec()),
            png::ColorType::Rgb => Some(vec![0, 5, 0, 6, 0, 7]),
            png::ColorType::Indexed => {
                Some((0..pal_len.div_ceil(2)).map(|i| (i * 41) as u8).collect())
            }
            _ => None,
        };
        for (di, &(w, h)) in dims.iter().enumerate() {
            let filter = filters[di % filters.len()];
            let raw = gen_wire_pixels(
                &mut rng,
                w,
                h,
                bits,
                ch,
                pal.as_ref().map(|_| pal_len),
                false,
            );
            for use_trns in [false, true] {
                if use_trns && trns_opt.is_none() {
                    continue;
                }
                let bytes = encode_png_adam7(
                    &PngEncodeOptions {
                        width: w,
                        height: h,
                        color_type: ct,
                        bit_depth: bd,
                        filter,
                        palette: pal.as_deref(),
                        trns: if use_trns { trns_opt.as_deref() } else { None },
                    },
                    &raw,
                );
                assert_matches_png_oracle(
                    &bytes,
                    false,
                    &format!("adam7 {ct:?}/{bits}b {w}x{h} {filter:?} trns={use_trns}"),
                );
            }
        }
    }

    // Streaming rejects Adam7 with UnsupportedFeature when within budget.
    let small_adam7 = encode_png_adam7(
        &PngEncodeOptions {
            width: 3,
            height: 3,
            color_type: png::ColorType::Rgb,
            bit_depth: png::BitDepth::Sixteen,
            filter: png::Filter::Paeth,
            palette: None,
            trns: None,
        },
        &[0x12u8; 3 * 3 * 6],
    );
    assert!(matches!(
        open_stream_decoder(Cursor::new(&small_adam7), &ResourceBudget::default()),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}

#[test]
fn e2e_bidirectional_encode_decode_roundtrips_and_u16_tails() {
    let mut rng = SplitMix64::new(0x7007_0004);
    let budget = ResourceBudget::default();

    let layouts = [
        (
            ChannelLayout::Gray,
            SampleType::U8,
            BitDepth::B8,
            png::ColorType::Grayscale,
            png::BitDepth::Eight,
        ),
        (
            ChannelLayout::GrayAlpha,
            SampleType::U8,
            BitDepth::B8,
            png::ColorType::GrayscaleAlpha,
            png::BitDepth::Eight,
        ),
        (
            ChannelLayout::Rgb,
            SampleType::U8,
            BitDepth::B8,
            png::ColorType::Rgb,
            png::BitDepth::Eight,
        ),
        (
            ChannelLayout::Rgba,
            SampleType::U8,
            BitDepth::B8,
            png::ColorType::Rgba,
            png::BitDepth::Eight,
        ),
        (
            ChannelLayout::Gray,
            SampleType::U16,
            BitDepth::B16,
            png::ColorType::Grayscale,
            png::BitDepth::Sixteen,
        ),
        (
            ChannelLayout::GrayAlpha,
            SampleType::U16,
            BitDepth::B16,
            png::ColorType::GrayscaleAlpha,
            png::BitDepth::Sixteen,
        ),
        (
            ChannelLayout::Rgb,
            SampleType::U16,
            BitDepth::B16,
            png::ColorType::Rgb,
            png::BitDepth::Sixteen,
        ),
        (
            ChannelLayout::Rgba,
            SampleType::U16,
            BitDepth::B16,
            png::ColorType::Rgba,
            png::BitDepth::Sixteen,
        ),
    ];

    for (layout, st, bd, pct, pbd) in layouts {
        let fmt = PixelFormat::new(layout, st, bd, false).unwrap();
        let (w, h) = (37u32, 23u32);
        let spec = ImageSpec::new(w, h, fmt).unwrap();
        let n = spec.buffer_bytes().unwrap();

        // 4 pixel patterns: zeros, smooth gradient, repeating checker, random noise.
        let patterns: [Vec<u8>; 4] = [
            vec![0u8; n],
            (0..n).map(|i| ((i / 3) + (i % 7)) as u8).collect(),
            (0..n)
                .map(|i| if (i / 12) % 2 == 0 { 0x33 } else { 0xCC })
                .collect(),
            (0..n).map(|_| rng.next_u8()).collect(),
        ];
        for (pi, data) in patterns.iter().enumerate() {
            let encoded = encode_png(&spec, data).unwrap();
            let dec =
                assert_matches_png_oracle(&encoded, true, &format!("enc {layout:?}/{st:?} p{pi}"));
            assert_eq!(&dec.data, data);
            assert_eq!(dec.data.capacity(), data.len());
        }

        // png 0.18 encoder across all compression presets -> libimg decode_png + stream.
        let mut wire = patterns[3].clone();
        if st == SampleType::U16 {
            for p in wire.as_chunks_mut::<2>().0 {
                *p = u16::from_ne_bytes(*p).to_be_bytes();
            }
        }
        for comp in [
            png::Compression::NoCompression,
            png::Compression::Fast,
            png::Compression::Balanced,
            png::Compression::High,
        ] {
            let mut out = Vec::new();
            {
                let mut enc = png::Encoder::new(Cursor::new(&mut out), w, h);
                enc.set_color(pct);
                enc.set_depth(pbd);
                enc.set_compression(comp);
                enc.set_filter(png::Filter::Adaptive);
                let mut wr = enc.write_header().unwrap();
                wr.write_image_data(&wire).unwrap();
            }
            let dec = assert_matches_png_oracle(
                &out,
                true,
                &format!("png_enc {layout:?}/{st:?} {comp:?}"),
            );
            assert_eq!(dec.data, patterns[3]);
        }
    }

    // Multi-IDAT & multi-window-slide images (including a 120 KiB/row scanline straddling zbuf).
    let rgb16 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap();
    for (w, h, fmt) in [
        (512u32, 200u32, PixelFormat::RGBA8),
        (300, 200, rgb16),
        (40_000, 2, PixelFormat::RGB8),
    ] {
        let spec = ImageSpec::new(w, h, fmt).unwrap();
        let data: Vec<u8> = (0..spec.buffer_bytes().unwrap())
            .map(|_| rng.next_u8())
            .collect();
        let encoded = encode_png(&spec, &data).unwrap();
        let wide_budget = ResourceBudget {
            max_width: 65_536,
            ..ResourceBudget::default()
        };
        let dec = decode_png(&encoded, &wide_budget).unwrap();
        assert_eq!(dec.data, data);
        let (_, _, _, _, odata) = oracle_decode_png(&encoded).unwrap();
        assert_eq!(odata, data);

        let mut sdec = open_stream_decoder(Cursor::new(&encoded), &wide_budget).unwrap();
        let mut row = vec![0u8; spec.row_bytes().unwrap()];
        let mut streamed = Vec::with_capacity(data.len());
        while sdec.read_next_row(&mut row).unwrap() {
            streamed.extend_from_slice(&row);
        }
        sdec.finish().unwrap();
        assert_eq!(streamed, data);
    }

    // U16 odd widths & all 8-byte SWAR tail lengths + exact capacity + final IDAT CRC corruption.
    let mut u16_cases: Vec<(u32, u32, PixelFormat)> = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 15]
        .into_iter()
        .map(|w| (w, 3, PixelFormat::GRAY16))
        .collect();
    u16_cases.extend([
        (1, 1, PixelFormat::GRAY16),
        (3, 5, PixelFormat::GRAY16),
        (1, 3, rgb16),
        (3, 4, rgb16),
        (5, 3, PixelFormat::RGBA16),
        (9, 7, rgb16),
    ]);
    for (w, h, fmt) in u16_cases {
        let spec = ImageSpec::new(w, h, fmt).unwrap();
        let n_samples = spec.buffer_bytes().unwrap() / 2;
        let data: Vec<u8> = (0..n_samples)
            .flat_map(|i| ((i as u16).wrapping_mul(0x0107).wrapping_add(0x00A5)).to_ne_bytes())
            .collect();
        let encoded = encode_png(&spec, &data).unwrap();
        let dec = assert_matches_png_oracle(&encoded, true, &format!("u16 {w}x{h} {fmt:?}"));
        assert_eq!(dec.data, data);
        assert_eq!(dec.data.capacity(), data.len());

        let mut corrupt = encoded;
        let mut pos = 8usize;
        let mut last_crc = None;
        while pos + 12 <= corrupt.len() {
            let len = u32::from_be_bytes(corrupt[pos..pos + 4].try_into().unwrap()) as usize;
            if &corrupt[pos + 4..pos + 8] == b"IDAT" {
                last_crc = Some(pos + 8 + len);
            }
            pos += 12 + len;
        }
        corrupt[last_crc.unwrap()] ^= 0x01;
        assert!(decode_png(&corrupt, &budget).is_err());
    }

    // Repeating periods 1..=20 (exercises all overlapping DEFLATE match-copy distances).
    for period in 1..=20usize {
        let data: Vec<u8> = (0..256 * 32)
            .map(|i| ((i % period) * 19 + 3) as u8)
            .collect();
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(Cursor::new(&mut out), 256, 32);
            enc.set_color(png::ColorType::Grayscale);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_filter(png::Filter::NoFilter);
            enc.set_compression(png::Compression::Fast);
            enc.write_header().unwrap().write_image_data(&data).unwrap();
        }
        let dec = assert_matches_png_oracle(&out, true, &format!("period={period}"));
        assert_eq!(dec.data, data);
    }

    // encode_png error paths.
    let planar = ImageSpec::new(
        2,
        2,
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        encode_png(&planar, &[0; 12]),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let f32_spec = ImageSpec::new(2, 2, PixelFormat::RGBA_F32).unwrap();
    assert!(matches!(
        encode_png(&f32_spec, &[0; 64]),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let f16_spec = ImageSpec::new(
        2,
        2,
        PixelFormat::new(ChannelLayout::Rgba, SampleType::F16, BitDepth::B16, false).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        encode_png(&f16_spec, &[0; 32]),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let ok_spec = ImageSpec::new(2, 2, PixelFormat::RGB8).unwrap();
    assert!(encode_png(&ok_spec, &[0; 11]).is_err());
    assert!(encode_png(&ok_spec, &[0; 13]).is_err());
}

#[test]
fn e2e_idat_fragmentation_zero_length_and_zlib_boundaries() {
    let mut rng = SplitMix64::new(0x7007_0005);
    let budget = ResourceBudget::default();
    let spec = ImageSpec::new(29, 17, PixelFormat::RGBA8).unwrap();
    let data: Vec<u8> = (0..spec.buffer_bytes().unwrap())
        .map(|_| rng.next_u8())
        .collect();
    let base = encode_png(&spec, &data).unwrap();
    let (pre, idat, post) = extract_idat(&base);

    for step in [1usize, 3, 7, 17, 255] {
        let mut frag = pre.clone();
        frag.extend_from_slice(&png_chunk_crc(b"IDAT", &[])); // leading empty IDAT
        for (i, piece) in idat.chunks(step).enumerate() {
            frag.extend_from_slice(&png_chunk_crc(b"IDAT", piece));
            if i == 1 {
                frag.extend_from_slice(&png_chunk_crc(b"IDAT", &[])); // middle empty IDAT
            }
        }
        frag.extend_from_slice(&png_chunk_crc(b"IDAT", &[])); // trailing empty IDAT
        frag.extend_from_slice(&post);
        let dec = assert_matches_png_oracle(&frag, true, &format!("idat step={step}"));
        assert_eq!(dec.data, data);
    }

    // Non-consecutive IDAT rejected (both mid-stream and trailing).
    let mid = idat.len() / 2;
    let mut split = pre.clone();
    split.extend_from_slice(&png_chunk_crc(b"IDAT", &idat[..mid]));
    split.extend_from_slice(&png_chunk_crc(b"tEXt", b"k\0v"));
    split.extend_from_slice(&png_chunk_crc(b"IDAT", &idat[mid..]));
    split.extend_from_slice(&post);
    assert!(decode_png(&split, &budget).is_err());

    let mut trailing_idat = pre;
    trailing_idat.extend_from_slice(&png_chunk_crc(b"IDAT", &idat));
    trailing_idat.extend_from_slice(&png_chunk_crc(b"tEXt", b"k\0v"));
    trailing_idat.extend_from_slice(&png_chunk_crc(b"IDAT", &[]));
    trailing_idat.extend_from_slice(&post);
    assert!(decode_png(&trailing_idat, &budget).is_err());

    // Zlib length -1 / +1 (compressed & stored), corrupt Adler-32, FDICT=1, bad header, bad filter.
    let ihdr = make_ihdr(4, 2, 8, 2, 0, 0, 0);
    let mut raw = vec![0u8; 2 * (1 + 12)];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = if i == 0 || i == 13 { 0 } else { (i * 13) as u8 };
    }
    for level in [FlateCompression::none(), FlateCompression::fast()] {
        let short = zlib_compress(&raw[..raw.len() - 1], level);
        assert!(
            decode_png(
                &assemble_png(&[(b"IHDR", &ihdr), (b"IDAT", &short), (b"IEND", &[])]),
                &budget
            )
            .is_err()
        );
        let mut longer = raw.clone();
        longer.push(0);
        let long_z = zlib_compress(&longer, level);
        assert!(
            decode_png(
                &assemble_png(&[(b"IHDR", &ihdr), (b"IDAT", &long_z), (b"IEND", &[])]),
                &budget
            )
            .is_err()
        );
    }
    let good_z = zlib_compress(&raw, FlateCompression::default());
    for bit in 0..32usize {
        let mut bad = good_z.clone();
        let idx = bad.len() - 4 + bit / 8;
        bad[idx] ^= 1 << (bit % 8);
        assert!(
            decode_png(
                &assemble_png(&[(b"IHDR", &ihdr), (b"IDAT", &bad), (b"IEND", &[])]),
                &budget
            )
            .is_err()
        );
    }
    // FDICT=1 (CMF=0x78, FLG=0xBB -> 0x78BB % 31 == 0, bit 5 set) and invalid CMF=0x79.
    assert!(
        decode_png(
            &assemble_png(&[
                (b"IHDR", &ihdr),
                (b"IDAT", &[0x78, 0xBB, 0, 0, 0, 1]),
                (b"IEND", &[])
            ]),
            &budget
        )
        .is_err()
    );
    assert!(
        decode_png(
            &assemble_png(&[
                (b"IHDR", &ihdr),
                (b"IDAT", &[0x79, 0x9C, 0, 0, 0, 1]),
                (b"IEND", &[])
            ]),
            &budget
        )
        .is_err()
    );

    // Invalid filter byte on row 0 and row 1.
    for row_off in [0usize, 13] {
        for bad_f in [5u8, 6, 128, 255] {
            let mut bad_raw = raw.clone();
            bad_raw[row_off] = bad_f;
            let z = zlib_compress(&bad_raw, FlateCompression::fast());
            assert!(
                decode_png(
                    &assemble_png(&[(b"IHDR", &ihdr), (b"IDAT", &z), (b"IEND", &[])]),
                    &budget
                )
                .is_err()
            );
        }
    }

    // Minimal CINFO=0 (256-byte window) valid stored zlib stream.
    let mut cinfo0 = zlib_compress(&raw, FlateCompression::none());
    cinfo0[0] = 0x08; // CM=8, CINFO=0
    cinfo0[1] = (31 - (0x0800u16 % 31)) as u8;
    let cinfo0_png = assemble_png(&[(b"IHDR", &ihdr), (b"IDAT", &cinfo0), (b"IEND", &[])]);
    assert_matches_png_oracle(&cinfo0_png, true, "cinfo=0");
}

#[test]
fn e2e_apng_bidirectional_oracle_and_adversarial() {
    let budget = ResourceBudget::default();
    let make_img = |w: u32, h: u32, fmt: PixelFormat, data: Vec<u8>| {
        DecodedImage::new(
            ImageSpec::new(w, h, fmt).unwrap(),
            DecodeCapabilities::default(),
            data,
        )
        .unwrap()
    };

    // 1. libimg::encode_png_frames -> png 0.18 oracle inspection (metadata, acTL, fcTL, pixels).
    let icc = make_fake_icc(160, 160);
    let exif = build_minimal_exif_orientation(Orientation::Rotate90);
    let mut f0 = make_img(4, 4, PixelFormat::RGBA8, [200, 10, 20, 255].repeat(16));
    f0.spec.color.icc_profile = Some(Arc::from(icc.as_slice()));
    f0.spec.color.cicp = Some(Cicp::DISPLAY_P3);
    f0.spec.exif = Some(Arc::from(exif.as_slice()));
    f0.spec.orientation = Some(Orientation::Rotate90);
    let f1 = make_img(2, 2, PixelFormat::RGBA8, [0, 200, 0, 128].repeat(4));
    let f2 = make_img(
        2,
        1,
        PixelFormat::RGBA8,
        [10, 20, 250, 0, 10, 20, 250, 255].to_vec(),
    );

    let seq = ImageSequence::new(
        4,
        4,
        vec![
            ImageFrame::new(f0.clone())
                .with_delay_ms(50)
                .with_disposal(FrameDisposal::Previous) // frame 0 Previous -> Background!
                .with_blend(FrameBlend::Source),
            ImageFrame::new(f1.clone())
                .with_offset(1, 1)
                .with_delay_ms(100_000)
                .with_disposal(FrameDisposal::Previous)
                .with_blend(FrameBlend::Over),
            ImageFrame::new(f2.clone())
                .with_offset(1, 1)
                .with_delay_ms(1_000_000)
                .with_disposal(FrameDisposal::Background)
                .with_blend(FrameBlend::Over),
        ],
    )
    .unwrap()
    .with_loop_count(LoopCount::Finite(7));

    let apng = encode_png_frames(&seq).unwrap();
    {
        let mut dec = png::Decoder::new(Cursor::new(&apng));
        dec.set_transformations(png::Transformations::EXPAND);
        let mut r = dec.read_info().unwrap();
        let ac = r.info().animation_control().unwrap();
        assert_eq!((ac.num_frames, ac.num_plays), (3, 7));
        assert_eq!(r.info().icc_profile.as_deref(), Some(icc.as_slice()));
        assert_eq!(r.info().exif_metadata.as_deref(), Some(exif.as_slice()));
        let cicp = r.info().coding_independent_code_points.unwrap();
        assert_eq!(
            (
                cicp.color_primaries,
                cicp.transfer_function,
                cicp.matrix_coefficients,
                cicp.is_video_full_range_image
            ),
            (12, 13, 0, true)
        );

        let mut buf = vec![0u8; r.output_buffer_size().unwrap()];
        for (exp_w, exp_h, exp_data) in [(4, 4, &f0.data), (2, 2, &f1.data), (2, 1, &f2.data)] {
            let info = r.next_frame(&mut buf).unwrap();
            assert_eq!((info.width, info.height), (exp_w, exp_h));
            assert_eq!(&buf[..info.buffer_size()], exp_data.as_slice());
        }
    }

    let rt = decode_png_frames(&apng, &budget).unwrap();
    assert_eq!(rt.loop_count, LoopCount::Finite(7));
    assert_eq!(rt.frames[0].delay_ms, 50);
    assert_eq!(rt.frames[1].delay_ms, 100_000);
    assert_eq!(rt.frames[2].delay_ms, 1_000_000);
    // Frame 0 Previous cleared canvas to transparent black before frame 1.
    assert_eq!(&rt.frames[1].image.data[0..4], &[0, 0, 0, 0]);
    let o11 = (4 + 1) * 4;
    assert_eq!(&rt.frames[1].image.data[o11..o11 + 4], &[0, 200, 0, 128]);
    // Frame 1 Previous restored (1,1) to transparent black; frame 2 pixel 0 has sa=0, pixel 1 sa=255.
    assert_eq!(&rt.frames[2].image.data[o11..o11 + 4], &[0, 0, 0, 0]);
    assert_eq!(
        &rt.frames[2].image.data[o11 + 4..o11 + 8],
        &[10, 20, 250, 255]
    );

    // 2. png 0.18 encoder -> libimg::decode_png_frames (separate default IDAT + delay_den=0 + U16 Over).
    let mut png_apng = Vec::new();
    {
        let mut enc = png::Encoder::new(Cursor::new(&mut png_apng), 4, 4);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_animated(2, 0).unwrap();
        enc.set_sep_def_img(true).unwrap();
        let mut wr = enc.write_header().unwrap();
        wr.write_image_data(&[9u8, 8, 7].repeat(16)).unwrap(); // default IDAT
        wr.set_frame_delay(5, 0).unwrap(); // delay_den=0 -> 5/100s = 50 ms
        wr.set_frame_dimension(2, 2).unwrap();
        wr.set_frame_position(1, 1).unwrap();
        wr.set_dispose_op(png::DisposeOp::Background).unwrap();
        wr.set_blend_op(png::BlendOp::Source).unwrap();
        wr.write_image_data(&[100u8, 150, 200].repeat(4)).unwrap();
        wr.set_frame_delay(1, 4).unwrap(); // 250 ms
        wr.reset_frame_position().unwrap();
        wr.set_frame_dimension(1, 1).unwrap();
        wr.set_frame_position(0, 0).unwrap();
        wr.set_dispose_op(png::DisposeOp::None).unwrap();
        wr.write_image_data(&[1u8, 2, 3]).unwrap();
    }
    // Static decode_png returns the separate default IDAT with frame_count=2.
    let static_def = decode_png(&png_apng, &budget).unwrap();
    assert_eq!(static_def.spec.frame_count, 2);
    assert_eq!(static_def.spec.format.layout, ChannelLayout::Rgb);
    assert_eq!(static_def.data, [9u8, 8, 7].repeat(16));
    // decode_png_frames skips default IDAT and promotes RGB8 -> RGBA8 due to subrect f0.
    let anim = decode_png_frames(&png_apng, &budget).unwrap();
    assert_eq!(anim.loop_count, LoopCount::Infinite);
    assert_eq!(anim.frames.len(), 2);
    assert_eq!(anim.frames[0].image.spec.format.layout, ChannelLayout::Rgba);
    assert_eq!(anim.frames[0].delay_ms, 50);
    assert_eq!(anim.frames[1].delay_ms, 250);
    assert_eq!(&anim.frames[0].image.data[0..4], &[0, 0, 0, 0]);
    assert_eq!(
        &anim.frames[0].image.data[o11..o11 + 4],
        &[100, 150, 200, 255]
    );
    assert_eq!(&anim.frames[1].image.data[o11..o11 + 4], &[0, 0, 0, 0]);
    assert_eq!(&anim.frames[1].image.data[0..4], &[1, 2, 3, 255]);

    // 3. Single-frame animated (delay > 0) vs static shortcut, max delay & overflow, format mismatch.
    let s1 = make_img(2, 2, PixelFormat::GRAY8, vec![1, 2, 3, 4]);
    let seq_static = ImageSequence::new(2, 2, vec![ImageFrame::new(s1.clone())])
        .unwrap()
        .with_loop_count(LoopCount::ONCE);
    let enc_static = encode_png_frames(&seq_static).unwrap();
    assert!(!enc_static.windows(4).any(|w| w == b"acTL"));
    let seq_anim1 = ImageSequence::new(
        2,
        2,
        vec![ImageFrame::new(s1.clone()).with_delay_ms(65_535_000)],
    )
    .unwrap()
    .with_loop_count(LoopCount::ONCE);
    let dec_anim1 = decode_png_frames(&encode_png_frames(&seq_anim1).unwrap(), &budget).unwrap();
    assert_eq!(dec_anim1.frames[0].delay_ms, 65_535_000);
    let seq_too_long = ImageSequence::new(
        2,
        2,
        vec![ImageFrame::new(s1.clone()).with_delay_ms(65_535_001)],
    )
    .unwrap();
    assert!(encode_png_frames(&seq_too_long).is_err());
    let seq_mismatch = ImageSequence::new(
        2,
        2,
        vec![
            ImageFrame::new(s1),
            ImageFrame::new(make_img(2, 2, PixelFormat::RGB8, vec![0; 12])),
        ],
    )
    .unwrap();
    assert!(encode_png_frames(&seq_mismatch).is_err());

    // 4. U16 RGBA Over blending + Gray8 subrect promotion to GrayAlpha8.
    let u16_px =
        |vals: [u16; 4]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_ne_bytes()).collect() };
    let seq_u16 = ImageSequence::new(
        1,
        1,
        vec![
            ImageFrame::new(make_img(
                1,
                1,
                PixelFormat::RGBA16,
                u16_px([40_000, 0, 0, 65_535]),
            )),
            ImageFrame::new(make_img(
                1,
                1,
                PixelFormat::RGBA16,
                u16_px([0, 40_000, 0, 32_768]),
            ))
            .with_blend(FrameBlend::Over),
        ],
    )
    .unwrap();
    let dec_u16 = decode_png_frames(&encode_png_frames(&seq_u16).unwrap(), &budget).unwrap();
    let s = dec_u16.frames[1].image.samples_u16().unwrap();
    assert_eq!(s[3], 65_535);
    assert!((19_999..=20_001).contains(&s[0]) && (19_999..=20_001).contains(&s[1]));

    let seq_gray = ImageSequence::new(
        2,
        2,
        vec![
            ImageFrame::new(make_img(2, 2, PixelFormat::GRAY8, vec![90; 4]))
                .with_disposal(FrameDisposal::Background),
            ImageFrame::new(make_img(1, 1, PixelFormat::GRAY8, vec![42])).with_offset(1, 1),
        ],
    )
    .unwrap();
    let dec_gray = decode_png_frames(&encode_png_frames(&seq_gray).unwrap(), &budget).unwrap();
    assert_eq!(
        dec_gray.frames[1].image.spec.format.layout,
        ChannelLayout::GrayAlpha
    );
    assert_eq!(
        dec_gray.frames[1].image.data,
        vec![0, 0, 0, 0, 0, 0, 42, 255]
    );

    // 5. Indexed + tRNS APNG with split fdAT + empty 4-byte-seq fdAT, and Adam7 APNG.
    let idx_ihdr = make_ihdr(2, 2, 8, 3, 0, 0, 0);
    let actl2 = [0, 0, 0, 2, 0, 0, 0, 1];
    let pal = [255u8, 0, 0, 0, 255, 0];
    let trns = [255u8, 0];
    let z0 = zlib_compress(&[0, 0, 0, 0, 0, 0], FlateCompression::fast());
    let z1 = zlib_compress(&[0, 1, 0, 0, 0, 1], FlateCompression::fast());
    let fctl0 = make_fctl(0, (2, 2, 0, 0), (10, 1000), 0, 0);
    let fctl1 = make_fctl(1, (2, 2, 0, 0), (20, 1000), 0, 0);
    let fd_a = make_fdat(2, &z1[..3]);
    let fd_empty = make_fdat(3, &[]);
    let fd_b = make_fdat(4, &z1[3..]);
    let idx_apng = assemble_png(&[
        (b"IHDR", &idx_ihdr),
        (b"acTL", &actl2),
        (b"PLTE", &pal),
        (b"tRNS", &trns),
        (b"fcTL", &fctl0),
        (b"IDAT", &z0),
        (b"fcTL", &fctl1),
        (b"fdAT", &fd_a),
        (b"fdAT", &fd_empty),
        (b"fdAT", &fd_b),
        (b"IEND", &[]),
    ]);
    let dec_idx = decode_png_frames(&idx_apng, &budget).unwrap();
    assert_eq!(dec_idx.frames[0].image.data, [255, 0, 0, 255].repeat(4));
    assert_eq!(
        dec_idx.frames[1].image.data,
        vec![0, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 0]
    );

    // Adam7 2-frame APNG (3x3 RGB8).
    let a0_px: Vec<u8> = (0..27).map(|i| i * 9).collect();
    let a1_px: Vec<u8> = (0..27).map(|i| 250 - i * 7).collect();
    let a0_png = encode_png_adam7(
        &PngEncodeOptions {
            width: 3,
            height: 3,
            color_type: png::ColorType::Rgb,
            bit_depth: png::BitDepth::Eight,
            filter: png::Filter::Paeth,
            palette: None,
            trns: None,
        },
        &a0_px,
    );
    let a1_png = encode_png_adam7(
        &PngEncodeOptions {
            width: 3,
            height: 3,
            color_type: png::ColorType::Rgb,
            bit_depth: png::BitDepth::Eight,
            filter: png::Filter::Sub,
            palette: None,
            trns: None,
        },
        &a1_px,
    );
    let (_, az0, _) = extract_idat(&a0_png);
    let (_, az1, _) = extract_idat(&a1_png);
    let a_ihdr = make_ihdr(3, 3, 8, 2, 0, 0, 1);
    let af0 = make_fctl(0, (3, 3, 0, 0), (1, 10), 0, 0);
    let af1 = make_fctl(1, (3, 3, 0, 0), (1, 10), 0, 0);
    let afd1 = make_fdat(2, &az1);
    let adam7_apng = assemble_png(&[
        (b"IHDR", &a_ihdr),
        (b"acTL", &actl2),
        (b"fcTL", &af0),
        (b"IDAT", &az0),
        (b"fcTL", &af1),
        (b"fdAT", &afd1),
        (b"IEND", &[]),
    ]);
    let dec_a = decode_png_frames(&adam7_apng, &budget).unwrap();
    assert_eq!(dec_a.frames[0].image.data, a0_px);
    assert_eq!(dec_a.frames[1].image.data, a1_px);

    // 6. Adversarial APNG matrix.
    let g_ihdr = make_ihdr(2, 2, 8, 0, 0, 0, 0);
    let actl0 = [0, 0, 0, 0, 0, 0, 0, 0];
    let actl1 = [0, 0, 0, 1, 0, 0, 0, 0];
    let fd1 = make_fdat(2, &z1);
    let fd_bad_seq = make_fdat(3, &z1);
    let fd_stray = make_fdat(3, &[]);
    let fctl1_bad_seq = make_fctl(2, (2, 2, 0, 0), (10, 1000), 0, 0);
    let fctl0_small = make_fctl(0, (1, 1, 0, 0), (10, 1000), 0, 0);
    let fctl_bad_disp = make_fctl(0, (2, 2, 0, 0), (10, 1000), 3, 0);
    let fctl_bad_blend = make_fctl(0, (2, 2, 0, 0), (10, 1000), 0, 2);
    let bad_apngs: Vec<(&str, Vec<u8>)> = vec![
        (
            "acTL 0 frames",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl0),
                (b"IDAT", &z0),
                (b"IEND", &[]),
            ]),
        ),
        (
            "dup acTL",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl1),
                (b"acTL", &actl1),
                (b"fcTL", &fctl0),
                (b"IDAT", &z0),
                (b"IEND", &[]),
            ]),
        ),
        (
            "acTL after IDAT",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"IDAT", &z0),
                (b"acTL", &actl1),
                (b"IEND", &[]),
            ]),
        ),
        (
            "fcTL without acTL",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"fcTL", &fctl0),
                (b"IDAT", &z0),
                (b"IEND", &[]),
            ]),
        ),
        (
            "fdAT without acTL",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"IDAT", &z0),
                (b"fdAT", &fd1),
                (b"IEND", &[]),
            ]),
        ),
        (
            "fdAT before IDAT",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl1),
                (b"fdAT", &fd1),
                (b"IDAT", &z0),
                (b"IEND", &[]),
            ]),
        ),
        (
            "fdAT len < 4",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl2),
                (b"fcTL", &fctl0),
                (b"IDAT", &z0),
                (b"fcTL", &fctl1),
                (b"fdAT", &[0, 0, 0]),
                (b"IEND", &[]),
            ]),
        ),
        (
            "two fcTL before IDAT",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl2),
                (b"fcTL", &fctl0),
                (b"fcTL", &fctl1),
                (b"IDAT", &z0),
                (b"IEND", &[]),
            ]),
        ),
        (
            "pre-IDAT fcTL small",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl1),
                (b"fcTL", &fctl0_small),
                (b"IDAT", &z0),
                (b"IEND", &[]),
            ]),
        ),
        (
            "fcTL seq gap",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl2),
                (b"fcTL", &fctl0),
                (b"IDAT", &z0),
                (b"fcTL", &fctl1_bad_seq),
                (b"fdAT", &fd1),
                (b"IEND", &[]),
            ]),
        ),
        (
            "fdAT seq gap",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl2),
                (b"fcTL", &fctl0),
                (b"IDAT", &z0),
                (b"fcTL", &fctl1),
                (b"fdAT", &fd_bad_seq),
                (b"IEND", &[]),
            ]),
        ),
        (
            "fcTL missing fdAT",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl2),
                (b"fcTL", &fctl0),
                (b"IDAT", &z0),
                (b"fcTL", &fctl1),
                (b"IEND", &[]),
            ]),
        ),
        (
            "stray fdAT after tEXt",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl2),
                (b"fcTL", &fctl0),
                (b"IDAT", &z0),
                (b"fcTL", &fctl1),
                (b"fdAT", &fd1),
                (b"tEXt", b"a\0b"),
                (b"fdAT", &fd_stray),
                (b"IEND", &[]),
            ]),
        ),
        (
            "fcTL count mismatch",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl2),
                (b"fcTL", &fctl0),
                (b"IDAT", &z0),
                (b"IEND", &[]),
            ]),
        ),
        (
            "bad dispose_op",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl1),
                (b"fcTL", &fctl_bad_disp),
                (b"IDAT", &z0),
                (b"IEND", &[]),
            ]),
        ),
        (
            "bad blend_op",
            assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"acTL", &actl1),
                (b"fcTL", &fctl_bad_blend),
                (b"IDAT", &z0),
                (b"IEND", &[]),
            ]),
        ),
    ];
    for (label, bytes) in bad_apngs {
        assert!(
            decode_png_frames(&bytes, &budget).is_err(),
            "{label} must fail"
        );
    }

    // Corrupt CRC on acTL, fcTL, IDAT (default), and fdAT.
    for tag in [b"acTL", b"fcTL", b"IDAT", b"fdAT"] {
        let mut bad = png_apng.clone();
        let mut pos = 8usize;
        while pos + 12 <= bad.len() {
            let len = u32::from_be_bytes(bad[pos..pos + 4].try_into().unwrap()) as usize;
            if &bad[pos + 4..pos + 8] == tag {
                bad[pos + 8 + len] ^= 0x80;
                break;
            }
            pos += 12 + len;
        }
        assert!(
            decode_png_frames(&bad, &budget).is_err(),
            "corrupt {tag:?} CRC must fail"
        );
    }

    // Budget guards on APNG.
    assert!(matches!(
        decode_png_frames(
            &apng,
            &ResourceBudget {
                max_frames: 2,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        })
    ));
    assert!(matches!(
        decode_png_frames(
            &apng,
            &ResourceBudget {
                max_live_bytes: 128,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
}

#[test]
fn e2e_metadata_chunks_srgb_gama_chrm_cicp_iccp_exif_phys_text() {
    let budget = ResourceBudget::default();
    let idx_ihdr = make_ihdr(2, 1, 8, 3, 0, 0, 0);
    let pal = [10u8, 20, 30, 40, 50, 60];
    let idat = zlib_compress(&[0, 0, 1], FlateCompression::fast());
    let base = assemble_png(&[
        (b"IHDR", &idx_ihdr),
        (b"PLTE", &pal),
        (b"IDAT", &idat),
        (b"IEND", &[]),
    ]);

    // Valid sRGB intents 0..=3, gAMA, cHRM, cICP, pHYs, iCCP (1 & 79 byte names), text, unknown ancillary.
    for intent in 0..=3u8 {
        assert_matches_png_oracle(&inject_after_ihdr(&base, b"sRGB", &[intent]), true, "sRGB");
    }
    for gamma in [0u32, 45_455, 50_000, 100_000] {
        assert_matches_png_oracle(
            &inject_after_ihdr(&base, b"gAMA", &gamma.to_be_bytes()),
            true,
            "gAMA",
        );
    }
    let chrm_srgb: Vec<u8> = [31270u32, 32900, 64000, 33000, 30000, 60000, 15000, 6000]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    assert_matches_png_oracle(&inject_after_ihdr(&base, b"cHRM", &chrm_srgb), true, "cHRM");
    for unit in [0u8, 1] {
        let mut phys = [0u8; 9];
        phys[0..4].copy_from_slice(&2835u32.to_be_bytes());
        phys[4..8].copy_from_slice(&2835u32.to_be_bytes());
        phys[8] = unit;
        // pHYs is valid both before and after PLTE.
        assert_matches_png_oracle(&inject_after_ihdr(&base, b"pHYs", &phys), true, "pHYs pre");
        assert_matches_png_oracle(
            &inject_before_idat(&base, b"pHYs", &phys),
            true,
            "pHYs post-PLTE",
        );
    }
    for name_len in [1usize, 79] {
        let name = vec![b'P'; name_len];
        let icc = make_fake_icc(200, 200);
        let p = make_iccp_payload(&name, &icc, FlateCompression::best());
        let with_both = inject_after_ihdr(&inject_after_ihdr(&base, b"sRGB", &[0]), b"iCCP", &p);
        let dec = assert_matches_png_oracle(&with_both, true, &format!("iCCP name={name_len}"));
        assert_eq!(dec.spec.color.icc_profile.as_deref(), Some(icc.as_slice()));
    }
    for o in 1..=8u16 {
        let orient = Orientation::from_exif(o).unwrap();
        let exif = build_minimal_exif_orientation(orient);
        let dec = decode_png(&inject_after_ihdr(&base, b"eXIf", &exif), &budget).unwrap();
        assert_eq!(dec.spec.orientation, Some(orient));
        assert_eq!(dec.spec.exif.as_deref(), Some(exif.as_slice()));
    }
    let ztxt = [
        b"Desc\0\0".as_slice(),
        &zlib_compress(b"hello", FlateCompression::fast()),
    ]
    .concat();
    let itxt = b"Title\0\0\0en\0Title\0hello";
    let with_text = inject_png_chunk_before_iend(
        &inject_after_ihdr(
            &inject_after_ihdr(
                &inject_after_ihdr(&base, b"tEXt", b"Author\0libimg"),
                b"zTXt",
                &ztxt,
            ),
            b"iTXt",
            itxt,
        ),
        b"zunk",
        b"ignored-reserved-bit",
    );
    assert_matches_png_oracle(&with_text, true, "text + unknown ancillary");

    // Invalid metadata chunks & ordering.
    let icc_small = make_iccp_payload(b"p", &make_fake_icc(160, 160), FlateCompression::fast());
    let icc_name0 = make_iccp_payload(b"", &make_fake_icc(32, 32), FlateCompression::fast());
    let icc_name80 = make_iccp_payload(
        &[b'x'; 80],
        &make_fake_icc(32, 32),
        FlateCompression::fast(),
    );
    let bad_meta: Vec<(&str, Vec<u8>)> = vec![
        ("sRGB len 0", inject_after_ihdr(&base, b"sRGB", &[])),
        ("sRGB len 2", inject_after_ihdr(&base, b"sRGB", &[0, 0])),
        ("sRGB intent 4", inject_after_ihdr(&base, b"sRGB", &[4])),
        (
            "sRGB dup",
            inject_after_ihdr(&inject_after_ihdr(&base, b"sRGB", &[0]), b"sRGB", &[1]),
        ),
        ("sRGB after PLTE", inject_before_idat(&base, b"sRGB", &[0])),
        ("gAMA len 3", inject_after_ihdr(&base, b"gAMA", &[0; 3])),
        ("gAMA len 5", inject_after_ihdr(&base, b"gAMA", &[0; 5])),
        (
            "gAMA dup",
            inject_after_ihdr(
                &inject_after_ihdr(&base, b"gAMA", &[0; 4]),
                b"gAMA",
                &[0; 4],
            ),
        ),
        (
            "gAMA after PLTE",
            inject_before_idat(&base, b"gAMA", &[0; 4]),
        ),
        ("cHRM len 31", inject_after_ihdr(&base, b"cHRM", &[0; 31])),
        ("cHRM len 33", inject_after_ihdr(&base, b"cHRM", &[0; 33])),
        (
            "cHRM dup",
            inject_after_ihdr(
                &inject_after_ihdr(&base, b"cHRM", &chrm_srgb),
                b"cHRM",
                &chrm_srgb,
            ),
        ),
        (
            "cHRM after PLTE",
            inject_before_idat(&base, b"cHRM", &chrm_srgb),
        ),
        ("cICP len 3", inject_after_ihdr(&base, b"cICP", &[1, 13, 0])),
        (
            "cICP len 5",
            inject_after_ihdr(&base, b"cICP", &[1, 13, 0, 1, 0]),
        ),
        (
            "cICP full_range 2",
            inject_after_ihdr(&base, b"cICP", &[1, 13, 0, 2]),
        ),
        (
            "cICP dup",
            inject_after_ihdr(
                &inject_after_ihdr(&base, b"cICP", &[1, 13, 0, 1]),
                b"cICP",
                &[1, 13, 0, 1],
            ),
        ),
        (
            "cICP after PLTE",
            inject_before_idat(&base, b"cICP", &[1, 13, 0, 1]),
        ),
        ("pHYs len 8", inject_after_ihdr(&base, b"pHYs", &[0; 8])),
        ("pHYs len 10", inject_after_ihdr(&base, b"pHYs", &[0; 10])),
        (
            "pHYs unit 2",
            inject_after_ihdr(&base, b"pHYs", &[0, 0, 0, 1, 0, 0, 0, 1, 2]),
        ),
        (
            "pHYs dup",
            inject_after_ihdr(
                &inject_after_ihdr(&base, b"pHYs", &[0; 9]),
                b"pHYs",
                &[0; 9],
            ),
        ),
        ("iCCP name 0", inject_after_ihdr(&base, b"iCCP", &icc_name0)),
        (
            "iCCP name 80",
            inject_after_ihdr(&base, b"iCCP", &icc_name80),
        ),
        (
            "iCCP dup",
            inject_after_ihdr(
                &inject_after_ihdr(&base, b"iCCP", &icc_small),
                b"iCCP",
                &icc_small,
            ),
        ),
        (
            "iCCP after PLTE",
            inject_before_idat(&base, b"iCCP", &icc_small),
        ),
        (
            "unknown critical pre",
            inject_after_ihdr(&base, b"XUNK", &[1, 2]),
        ),
        (
            "unknown critical post",
            inject_png_chunk_before_iend(&base, b"XUNK", &[1, 2]),
        ),
        ("non-alpha type", inject_after_ihdr(&base, b"tEX1", b"k\0v")),
    ];
    for (label, bytes) in bad_meta {
        assert!(decode_png(&bytes, &budget).is_err(), "{label} must fail");
    }

    // Corrupt CRC on both eager (<= 64 KiB) and non-eager (> 64 KiB) iCCP, and post-IDAT eXIf.
    for icc_len in [256usize, 70_000] {
        let p = make_iccp_payload(
            b"icc",
            &make_fake_icc(icc_len, icc_len as u32),
            FlateCompression::fast(),
        );
        let mut bad = inject_after_ihdr(&base, b"iCCP", &p);
        let crc_off = 33 + 8 + p.len();
        bad[crc_off] ^= 0x01;
        assert!(
            decode_png(&bad, &budget).is_err(),
            "bad iCCP CRC len={icc_len} must fail"
        );
    }
    let exif = build_minimal_exif_orientation(Orientation::Rotate180);
    let mut bad_post_exif = inject_png_chunk_before_iend(&base, b"eXIf", &exif);
    let exif_crc_off = bad_post_exif.len() - 12 - 1;
    bad_post_exif[exif_crc_off] ^= 0x40;
    assert!(
        decode_png(&bad_post_exif, &budget).is_err(),
        "bad post-IDAT eXIf CRC must fail"
    );
}

#[test]
fn e2e_corrupt_headers_crc_truncations_and_resource_budgets() {
    let budget = ResourceBudget::default();
    let ihdr = make_ihdr(2, 2, 8, 3, 0, 0, 0);
    let chrm = [0u8; 32];
    let phys = [0, 0, 11, 19, 0, 0, 11, 19, 1];
    let iccp = make_iccp_payload(b"p", &make_fake_icc(128, 128), FlateCompression::fast());
    let exif = build_minimal_exif_orientation(Orientation::Normal);
    let pal = [1u8, 2, 3, 4, 5, 6];
    let trns = [200u8];
    let idat = zlib_compress(&[0, 0, 1, 0, 1, 0], FlateCompression::fast());
    let rich = assemble_png(&[
        (b"IHDR", &ihdr),
        (b"sRGB", &[0]),
        (b"gAMA", &45_455u32.to_be_bytes()),
        (b"cHRM", &chrm),
        (b"cICP", &[1, 13, 0, 1]),
        (b"pHYs", &phys),
        (b"iCCP", &iccp),
        (b"PLTE", &pal),
        (b"tRNS", &trns),
        (b"tEXt", b"k\0v"),
        (b"eXIf", &exif),
        (b"IDAT", &idat),
        (b"IEND", &[]),
    ]);
    assert_matches_png_oracle(&rich, true, "rich valid");

    // Flip CRC of every single chunk in `rich`.
    let mut pos = 8usize;
    let mut count = 0usize;
    while pos + 12 <= rich.len() {
        let len = u32::from_be_bytes(rich[pos..pos + 4].try_into().unwrap()) as usize;
        let name = String::from_utf8_lossy(&rich[pos + 4..pos + 8]).into_owned();
        let mut bad = rich.clone();
        bad[pos + 8 + len + 3] ^= 0x01;
        assert!(
            decode_png(&bad, &budget).is_err(),
            "CRC flip on {name} must fail"
        );
        pos += 12 + len;
        count += 1;
    }
    assert_eq!(count, 13);

    // Every signature byte flip + empty + JPEG + every-prefix truncation.
    for i in 0..8 {
        let mut bad = rich.clone();
        bad[i] ^= 0x01;
        assert!(decode_png(&bad, &budget).is_err());
    }
    assert!(decode_png(&[], &budget).is_err());
    assert!(decode_png(&[0xFF, 0xD8, 0xFF, 0xD9], &budget).is_err());
    for cut in 0..rich.len() {
        assert!(decode_png(&rich[..cut], &budget).is_err(), "prefix {cut}");
        assert!(
            open_stream_decoder(Cursor::new(&rich[..cut]), &budget).is_err(),
            "stream prefix {cut}"
        );
    }

    // IHDR structural errors.
    let g_ihdr = make_ihdr(1, 1, 8, 0, 0, 0, 0);
    let z1 = zlib_compress(&[0, 0], FlateCompression::fast());
    assert!(
        decode_png(
            &assemble_png(&[(b"IHDR", &g_ihdr[..12]), (b"IDAT", &z1), (b"IEND", &[])]),
            &budget
        )
        .is_err()
    );
    assert!(
        decode_png(
            &assemble_png(&[(b"IHDR", &[0u8; 14]), (b"IDAT", &z1), (b"IEND", &[])]),
            &budget
        )
        .is_err()
    );
    assert!(
        decode_png(
            &assemble_png(&[
                (b"tEXt", b"a\0b"),
                (b"IHDR", &g_ihdr),
                (b"IDAT", &z1),
                (b"IEND", &[])
            ]),
            &budget
        )
        .is_err()
    );
    assert!(
        decode_png(
            &assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"IHDR", &g_ihdr),
                (b"IDAT", &z1),
                (b"IEND", &[])
            ]),
            &budget
        )
        .is_err()
    );
    assert!(
        decode_png(
            &assemble_png(&[
                (b"IHDR", &g_ihdr),
                (b"IDAT", &z1),
                (b"IHDR", &g_ihdr),
                (b"IEND", &[])
            ]),
            &budget
        )
        .is_err()
    );
    assert!(
        decode_png(
            &assemble_png(&[(b"IHDR", &g_ihdr), (b"IDAT", &z1), (b"IEND", &[0])]),
            &budget
        )
        .is_err()
    );
    assert!(
        decode_png(
            &assemble_png(&[(b"IHDR", &g_ihdr), (b"IEND", &[])]),
            &budget
        )
        .is_err()
    );
    for (c, f, i) in [(1, 0, 0), (0, 1, 0), (0, 0, 2), (0, 0, 255)] {
        let h = make_ihdr(1, 1, 8, 0, c, f, i);
        assert!(
            decode_png(
                &assemble_png(&[(b"IHDR", &h), (b"IDAT", &z1), (b"IEND", &[])]),
                &budget
            )
            .is_err()
        );
    }
    for (w, h) in [(0u32, 1), (1, 0), (0x8000_0000, 1), (1, 0x8000_0000)] {
        let hdr = make_ihdr(w, h, 8, 0, 0, 0, 0);
        let p = assemble_png(&[(b"IHDR", &hdr), (b"IDAT", &z1), (b"IEND", &[])]);
        let huge = ResourceBudget {
            max_width: u32::MAX,
            max_height: u32::MAX,
            max_pixels: u64::MAX,
            max_live_bytes: u64::MAX,
            max_total_bytes: u64::MAX,
            max_decompressed_ratio: u32::MAX,
            ..ResourceBudget::default()
        };
        assert!(decode_png(&p, &huge).is_err(), "dims {w}x{h} must fail");
    }

    // Exhaustive invalid (color_type, bit_depth) pairs.
    for ct in 0..=7u8 {
        for bd in [0u8, 1, 2, 3, 4, 8, 12, 16, 32] {
            let valid = matches!(
                (ct, bd),
                (0, 1 | 2 | 4 | 8 | 16)
                    | (2, 8 | 16)
                    | (3, 1 | 2 | 4 | 8)
                    | (4, 8 | 16)
                    | (6, 8 | 16)
            );
            if !valid {
                let h = make_ihdr(1, 1, bd, ct, 0, 0, 0);
                assert!(
                    decode_png(
                        &assemble_png(&[(b"IHDR", &h), (b"IDAT", &z1), (b"IEND", &[])]),
                        &budget
                    )
                    .is_err(),
                    "ct={ct} bd={bd} must fail"
                );
            }
        }
    }

    // ResourceBudget guards.
    assert!(matches!(
        decode_png(
            &rich,
            &ResourceBudget {
                max_width: 1,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));
    assert!(matches!(
        decode_png(
            &rich,
            &ResourceBudget {
                max_height: 1,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Height,
            ..
        })
    ));
    assert!(matches!(
        decode_png(
            &rich,
            &ResourceBudget {
                max_pixels: 3,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Pixels,
            ..
        })
    ));
    assert!(matches!(
        decode_png(
            &rich,
            &ResourceBudget {
                max_chunk_bytes: 16,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        })
    ));
    assert!(matches!(
        decode_png(
            &rich,
            &ResourceBudget {
                max_ifd_entries: 4,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));
    assert!(matches!(
        decode_png(
            &rich,
            &ResourceBudget {
                max_metadata_bytes: 8,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // Deterministic 300-iteration mutated-PNG sweep (recomputing chunk CRCs half the time).
    let mut rng = SplitMix64::new(0x7007_F022);
    let fuzz_budget = ResourceBudget {
        max_width: 256,
        max_height: 256,
        max_live_bytes: 1024 * 1024,
        max_metadata_bytes: 64 * 1024,
        ..ResourceBudget::default()
    };
    for iter in 0..300usize {
        let mut m = rich.clone();
        let flips = 1 + (rng.next_u8() as usize % 3);
        for _ in 0..flips {
            let idx = (rng.next_u64() as usize) % m.len();
            m[idx] ^= rng.next_u8().max(1);
        }
        if iter % 2 == 0 {
            let mut p = 8usize;
            while p + 12 <= m.len() {
                let len = u32::from_be_bytes(m[p..p + 4].try_into().unwrap()) as usize;
                if p.saturating_add(12).saturating_add(len) > m.len() {
                    break;
                }
                let ct: [u8; 4] = m[p + 4..p + 8].try_into().unwrap();
                let rebuilt = png_chunk_crc(&ct, &m[p + 8..p + 8 + len]);
                m[p..p + 12 + len].copy_from_slice(&rebuilt);
                p += 12 + len;
            }
        }
        if let Ok(got) = decode_png(&m, &fuzz_budget)
            && let Ok((ow, oh, ol, ost, odata)) = oracle_decode_png(&m)
        {
            assert_eq!(
                (
                    got.spec.width,
                    got.spec.height,
                    got.spec.format.layout,
                    got.spec.format.sample_type
                ),
                (ow, oh, ol, ost)
            );
            assert_eq!(got.data, odata, "fuzz iter {iter}");
        }
    }
}

struct ChunkedEintrReader<'a> {
    data: &'a [u8],
    pos: usize,
    max_chunk: usize,
    calls: usize,
    eintr_every: usize,
}

impl Read for ChunkedEintrReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        if self.eintr_every > 0 && self.calls.is_multiple_of(self.eintr_every) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "eintr"));
        }
        let take = (self.data.len() - self.pos)
            .min(buf.len())
            .min(self.max_chunk);
        buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
        self.pos += take;
        Ok(take)
    }
}

struct FailAtWriter {
    written: usize,
    fail_after: usize,
    fail_flush: bool,
}

impl Write for FailAtWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.written >= self.fail_after {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "write fail"));
        }
        let take = (self.fail_after - self.written).min(buf.len());
        self.written += take;
        Ok(take)
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.fail_flush {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "flush fail"));
        }
        Ok(())
    }
}

#[test]
fn e2e_streaming_reader_writer_edge_cases() {
    let mut rng = SplitMix64::new(0x7007_57EA);
    let budget = ResourceBudget::default();

    // Place iCCP and eXIf AFTER a 70 KiB tEXt chunk so both cross past the 64 KiB preflight head.
    let spec = ImageSpec::new(32, 16, PixelFormat::RGBA8).unwrap();
    let px: Vec<u8> = (0..spec.buffer_bytes().unwrap())
        .map(|_| rng.next_u8())
        .collect();
    let base = encode_png(&spec, &px).unwrap();
    let mut pad = b"Pad\0".to_vec();
    pad.resize(70 * 1024, b'p');
    let icc = make_fake_icc(1024, 1024);
    let iccp = make_iccp_payload(b"LateICC", &icc, FlateCompression::fast());
    let exif = build_minimal_exif_orientation(Orientation::Rotate270);
    let late_meta = inject_after_ihdr(
        &inject_after_ihdr(&inject_after_ihdr(&base, b"eXIf", &exif), b"iCCP", &iccp),
        b"tEXt",
        &pad,
    );
    assert!(late_meta.len() > 70 * 1024);

    for (max_chunk, eintr_every) in [(7usize, 13usize), (63, 7), (4096, 3)] {
        let r = ChunkedEintrReader {
            data: &late_meta,
            pos: 0,
            max_chunk,
            calls: 0,
            eintr_every,
        };
        let mut dec = open_stream_decoder(r, &budget).unwrap();
        assert_eq!(
            dec.spec().color.icc_profile.as_deref(),
            Some(icc.as_slice())
        );
        assert_eq!(dec.spec().exif.as_deref(), Some(exif.as_slice()));
        assert_eq!(dec.spec().orientation, Some(Orientation::Rotate270));
        // Wrong dst length & premature finish.
        assert!(dec.read_next_row(&mut [0u8; 3]).is_err());
        assert!(dec.finish().is_err());
        let mut row = vec![0u8; spec.row_bytes().unwrap()];
        let mut out = Vec::with_capacity(px.len());
        while dec.read_next_row(&mut row).unwrap() {
            out.extend_from_slice(&row);
        }
        dec.finish().unwrap();
        dec.finish().unwrap(); // idempotent
        assert_eq!(out, px);
    }

    // Over-budget late iCCP (MetadataBytes & LiveBytes) and corrupt late iCCP CRC.
    let big_icc = make_fake_icc(256 * 1024, 256 * 1024);
    let big_iccp = make_iccp_payload(b"Big", &big_icc, FlateCompression::fast());
    let late_big = inject_after_ihdr(&inject_after_ihdr(&base, b"iCCP", &big_iccp), b"tEXt", &pad);
    assert!(matches!(
        open_stream_decoder(
            Cursor::new(&late_big),
            &ResourceBudget {
                max_metadata_bytes: 128 * 1024,
                ..ResourceBudget::default()
            },
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    assert!(matches!(
        open_stream_decoder(
            Cursor::new(&late_big),
            &ResourceBudget {
                max_live_bytes: 128 * 1024,
                max_metadata_bytes: 1024 * 1024,
                ..ResourceBudget::default()
            },
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    let mut bad_late_iend = late_meta.clone();
    *bad_late_iend.last_mut().unwrap() ^= 0x01;
    let mut dec_bad = open_stream_decoder(Cursor::new(&bad_late_iend), &budget).unwrap();
    let mut row = vec![0u8; spec.row_bytes().unwrap()];
    let err = loop {
        match dec_bad.read_next_row(&mut row) {
            Ok(true) => {}
            Ok(false) => break dec_bad.finish().err(),
            Err(e) => break Some(e),
        }
    };
    assert!(
        err.is_some(),
        "corrupt IEND CRC on >64 KiB stream must fail"
    );

    // BytesRead cap mid-header (past 64 KiB prefix).
    assert!(matches!(
        open_stream_decoder(
            Cursor::new(&late_meta),
            &ResourceBudget {
                max_bytes_read: 68 * 1024,
                ..ResourceBudget::default()
            },
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        })
    ));

    // PngStreamSink: U8 & U16, > 128 KiB multi-IDAT, with iCCP + cICP + eXIf round-trip vs png 0.18.
    let rgb16 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap();
    for (w, h, fmt) in [(256u32, 160u32, PixelFormat::RGBA8), (129, 17, rgb16)] {
        let mut s = ImageSpec::new(w, h, fmt).unwrap();
        s.color.icc_profile = Some(Arc::from(icc.as_slice()));
        s.color.cicp = Some(Cicp::REC2020_PQ);
        s.exif = Some(Arc::from(exif.as_slice()));
        s.orientation = Some(Orientation::Rotate270);
        let data: Vec<u8> = (0..s.buffer_bytes().unwrap())
            .map(|_| rng.next_u8())
            .collect();
        let rb = s.row_bytes().unwrap();

        let shared = SharedBuffer::default();
        let mut sink = PngStreamSink::new(shared.clone());
        sink.begin(&s, &budget).unwrap();
        assert!(sink.begin(&s, &budget).is_err()); // double begin
        for (y, r) in data.chunks_exact(rb).enumerate() {
            sink.write_row(y as u32, r).unwrap();
        }
        sink.finish().unwrap();
        let len1 = shared.clone_bytes().len();
        sink.finish().unwrap(); // idempotent
        assert_eq!(shared.clone_bytes().len(), len1);
        assert!(sink.write_row(0, &data[..rb]).is_err()); // after finish

        let encoded = shared.clone_bytes();
        let dec = assert_matches_png_oracle(&encoded, true, &format!("sink {w}x{h} {fmt:?}"));
        assert_eq!(dec.data, data);
        assert_eq!(dec.spec.color.icc_profile.as_deref(), Some(icc.as_slice()));
        assert_eq!(dec.spec.color.cicp, Some(Cicp::REC2020_PQ));
        assert_eq!(dec.spec.exif.as_deref(), Some(exif.as_slice()));
        assert_eq!(dec.spec.orientation, Some(Orientation::Rotate270));

        // Also confirm png 0.18 reads the emitted iCCP, cICP, and eXIf chunks.
        let r = png::Decoder::new(Cursor::new(&encoded))
            .read_info()
            .unwrap();
        assert_eq!(r.info().icc_profile, Some(Cow::Borrowed(icc.as_slice())));
        assert_eq!(r.info().exif_metadata, Some(Cow::Borrowed(exif.as_slice())));
        assert_eq!(
            r.info()
                .coding_independent_code_points
                .unwrap()
                .transfer_function,
            16
        );

        // FailAtWriter: fail right inside IEND (len1 - 4), mid-stream (len1 / 2), and flush-only.
        for (fail_after, fail_flush) in [(len1 / 2, false), (len1 - 4, false), (usize::MAX, true)] {
            let mut fsink = PngStreamSink::new(FailAtWriter {
                written: 0,
                fail_after,
                fail_flush,
            });
            let res = fsink.begin(&s, &budget).and_then(|()| {
                for (y, r) in data.chunks_exact(rb).enumerate() {
                    fsink.write_row(y as u32, r)?;
                }
                fsink.finish()
            });
            assert!(
                res.is_err(),
                "expected I/O error at fail_after={fail_after} flush={fail_flush}"
            );
        }
    }

    // PngStreamSink lifecycle errors.
    let tiny = ImageSpec::new(2, 2, PixelFormat::RGB8).unwrap();
    let mut s_pre = PngStreamSink::new(Vec::<u8>::new());
    assert!(s_pre.write_row(0, &[0; 6]).is_err());
    assert!(s_pre.finish().is_err());
    let mut s_ord = PngStreamSink::new(Vec::<u8>::new());
    s_ord.begin(&tiny, &budget).unwrap();
    assert!(s_ord.write_row(1, &[0; 6]).is_err());
    assert!(s_ord.write_row(0, &[0; 5]).is_err());
    s_ord.write_row(0, &[0; 6]).unwrap();
    assert!(s_ord.finish().is_err()); // only 1 of 2 rows written
}

#[test]
fn e2e_png_simd_mixed_filters_apng_ico_and_extra_zlib_bytes() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0x51D0_504E);

    // Exercise every direct bpp (1, 2, 3, 4, 6, 8), mixed filter sequences (including None/Sub
    // followed by Up/Avg/Paeth for streaming `peek_byte` prev-row skip-copy), and odd widths
    // crossing 12/24/96-byte unfilter boundaries.
    let filter_seq = [4u8, 0, 2, 1, 3, 0, 4, 1, 2, 3, 4, 0, 1, 4];
    for &(ct, bd, bpp) in &[
        (0u8, 8u8, 1usize),
        (0, 16, 2),
        (2, 8, 3),
        (6, 8, 4),
        (2, 16, 6),
        (6, 16, 8),
    ] {
        for &w in &[1u32, 2, 3, 4, 5, 7, 11, 12, 13, 17, 33, 64, 97, 131] {
            let h = filter_seq.len() as u32;
            let row_bytes = (w as usize) * bpp;
            let mut raw = Vec::with_capacity((row_bytes + 1) * filter_seq.len());
            for &f in &filter_seq {
                raw.push(f);
                for _ in 0..row_bytes {
                    raw.push(rng.next_u64() as u8);
                }
            }
            let idat = zlib_compress(&raw, FlateCompression::default());
            let ihdr = make_ihdr(w, h, bd, ct, 0, 0, 0);
            let bytes = assemble_png(&[(b"IHDR", &ihdr), (b"IDAT", &idat), (b"IEND", &[])]);
            let got = assert_matches_png_oracle(&bytes, true, &format!("ct={ct} bd={bd} w={w}"));

            // Also verify seekable stream decoder with SIMD enabled.
            let mut seek_dec =
                libimg_codec::stream::open_seekable_stream_decoder(Cursor::new(&bytes), &budget)
                    .unwrap();
            seek_dec.set_simd_enabled(true);
            let mut row = vec![0u8; row_bytes];
            let mut out = Vec::with_capacity(got.data.len());
            while seek_dec.read_next_row(&mut row).unwrap() {
                out.extend_from_slice(&row);
            }
            seek_dec.finish().unwrap();
            assert_eq!(out, got.data, "seekable simd ct={ct} bd={bd} w={w}");
        }
    }

    // Extra decompressed bytes (+1 inside ZBUF_FAST_HEADROOM, +400 beyond it) must be rejected
    // for both scalar and SIMD, and repeated streaming `read_next_row` after error must not panic.
    for extra in [1usize, 320, 400] {
        let (w, h) = (37u32, 4u32);
        let mut raw = vec![0u8; (w as usize * 3 + 1) * h as usize + extra];
        for y in 0..h as usize {
            raw[y * (w as usize * 3 + 1)] = 4;
        }
        let idat = zlib_compress(&raw, FlateCompression::fast());
        let ihdr = make_ihdr(w, h, 8, 2, 0, 0, 0);
        let bytes = assemble_png(&[(b"IHDR", &ihdr), (b"IDAT", &idat), (b"IEND", &[])]);
        for simd in [false, true] {
            let res = libimg_codec::PreflightedBytes::check(&bytes, &budget)
                .and_then(|p| p.decode_format_with_simd(libimg_codec::CodecFormat::Png, simd));
            assert!(res.is_err(), "extra={extra} simd={simd} must fail");
            let mut sdec = open_stream_decoder(Cursor::new(&bytes), &budget).unwrap();
            sdec.set_simd_enabled(simd);
            let mut row = vec![0u8; w as usize * 3];
            assert!(sdec.read_next_row(&mut row).is_err());
            assert!(
                sdec.read_next_row(&mut row).is_err(),
                "extra={extra} simd={simd} repeat read_next_row must fail"
            );
        }
    }

    // Corrupt IDAT CRC (with > 64 B IDAT so PCLMULQDQ runs) must fail under both scalar and SIMD.
    let mut raw_ok = vec![0u8; 16 * 129];
    for row in raw_ok.as_chunks_mut::<129>().0 {
        for b in &mut row[1..] {
            *b = rng.next_u64() as u8;
        }
    }
    let idat_ok = zlib_compress(&raw_ok, FlateCompression::fast());
    assert!(idat_ok.len() > 128);
    let ihdr_ok = make_ihdr(128, 16, 8, 0, 0, 0, 0);
    let mut bad_crc = assemble_png(&[(b"IHDR", &ihdr_ok), (b"IDAT", &idat_ok), (b"IEND", &[])]);
    let idat_crc_pos = bad_crc.len() - 12 - 1;
    bad_crc[idat_crc_pos] ^= 0x80;
    for simd in [false, true] {
        let res = libimg_codec::PreflightedBytes::check(&bad_crc, &budget)
            .and_then(|p| p.decode_format_with_simd(libimg_codec::CodecFormat::Png, simd));
        assert!(res.is_err(), "bad IDAT CRC simd={simd} must fail");
    }

    // Multi-frame APNG: `decode_frames_with_simd(true)` matches `decode_frames` bit-for-bit.
    let spec = ImageSpec::new(41, 9, PixelFormat::RGBA8).unwrap();
    let mut frames = Vec::new();
    for f in 0..3u32 {
        let data: Vec<u8> = (0..41 * 9 * 4)
            .map(|i| (rng.next_u64() as u8).wrapping_add((f * 31 + i as u32) as u8))
            .collect();
        let img = DecodedImage::new(spec.clone(), DecodeCapabilities::default(), data).unwrap();
        frames.push(ImageFrame::new(img));
    }
    let seq = ImageSequence::from_frames(frames)
        .unwrap()
        .with_loop_count(LoopCount::Infinite);
    let apng = encode_png_frames(&seq).unwrap();
    let s_safe = decode_png_frames(&apng, &budget).unwrap();
    let s_simd = libimg_codec::sequence::decode_frames_with_simd(&apng, &budget, true).unwrap();
    assert_eq!(s_safe.frames.len(), s_simd.frames.len());
    for (a, b) in s_safe.frames.iter().zip(&s_simd.frames) {
        assert_eq!(a.image.data, b.image.data);
    }

    // PNG-in-ICO parity when `ico` feature is enabled.
    #[cfg(feature = "ico")]
    {
        let ico_spec = ImageSpec::new(37, 13, PixelFormat::RGBA8).unwrap();
        let ico_px: Vec<u8> = (0..37 * 13 * 4).map(|_| rng.next_u64() as u8).collect();
        let ico = libimg_codec::encode_ico(&ico_spec, &ico_px).unwrap();
        let i_safe = libimg_codec::PreflightedBytes::check(&ico, &budget)
            .and_then(|p| p.decode_format_with_simd(libimg_codec::CodecFormat::Ico, false))
            .unwrap();
        let i_simd = libimg_codec::PreflightedBytes::check(&ico, &budget)
            .and_then(|p| p.decode_format_with_simd(libimg_codec::CodecFormat::Ico, true))
            .unwrap();
        assert_eq!(i_safe.data, ico_px);
        assert_eq!(i_simd.data, ico_px);
    }
}
