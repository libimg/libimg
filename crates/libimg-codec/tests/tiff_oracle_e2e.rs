#![cfg(feature = "tiff")]
#![forbid(unsafe_code)]

//! Public-API end-to-end TIFF 6.0 and BigTIFF conformance and bidirectional differential oracle
//! tests against `tiff 0.11` and `image 0.25` (dev-dependencies only).

use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use flate2::Compression as FlateCompression;
use flate2::write::ZlibEncoder;
use image::ImageDecoder as _;
use libimg_codec::stream::{RowDecoder, open_seekable_stream_decoder};
use libimg_codec::{
    CodecFormat, DecodedImage, ImageFrame, ImageSequence, LoopCount, PREFLIGHT_HEADER_WINDOW,
    TiffCompression, TiffEncodeOptions, decode_auto, decode_frames, decode_tiff,
    decode_tiff_frames, decode_tiff_pages, encode_frames, encode_frames_with_budget, encode_tiff,
    encode_tiff_pages_with_options, encode_tiff_with_options,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, DecodeCapabilities, ImageSpec, ImgError,
    Orientation, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use libimg_test::generators::SplitMix64;
use tiff::decoder::{Decoder as OracleDecoder, DecodingResult};
use tiff::encoder::{
    Compression as OracleComp, DeflateLevel, Predictor as OraclePred, TiffEncoder, colortype,
};
use tiff::tags::Tag;

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), FlateCompression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn packbits_encode_simple(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in data.chunks(128) {
        out.push((chunk.len() - 1) as u8);
        out.extend_from_slice(chunk);
    }
    out
}

/// Independent MSB-first TIFF LZW encoder (early change) for crafting edge-case payloads
/// (leading clear count, deferred clear up to 4095, etc.).
fn lzw_msb_encode_custom(
    data: &[u8],
    leading_clears: usize,
    clear_at: u16,
    defer_misses: usize,
) -> (Vec<u8>, bool) {
    use std::collections::HashMap;
    struct Msb {
        bytes: Vec<u8>,
        buf: u32,
        cnt: u32,
    }
    impl Msb {
        fn push(&mut self, code: u16, width: u32) {
            self.buf = (self.buf << width) | u32::from(code);
            self.cnt += width;
            while self.cnt >= 8 {
                self.cnt -= 8;
                self.bytes.push((self.buf >> self.cnt) as u8);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.cnt > 0 {
                self.bytes.push((self.buf << (8 - self.cnt)) as u8);
            }
            self.bytes
        }
    }

    let mut w = Msb {
        bytes: Vec::new(),
        buf: 0,
        cnt: 0,
    };
    let mut code_size = 9u32;
    let mut next_code = 258u16;
    let mut dict: HashMap<(u16, u8), u16> = HashMap::new();
    let mut deferred = 0usize;
    let mut hit_deferred = false;
    for _ in 0..leading_clears {
        w.push(256, code_size);
    }
    if let Some((&first, rest)) = data.split_first() {
        let mut prefix = u16::from(first);
        for &b in rest {
            if let Some(&c) = dict.get(&(prefix, b)) {
                prefix = c;
                continue;
            }
            w.push(prefix, code_size);
            if next_code < clear_at {
                dict.insert((prefix, b), next_code);
                next_code += 1;
                if u32::from(next_code) == (1u32 << code_size) && code_size < 12 {
                    code_size += 1;
                }
            } else if deferred < defer_misses {
                deferred += 1;
                hit_deferred = true;
            } else {
                w.push(256, code_size);
                dict.clear();
                code_size = 9;
                next_code = 258;
                deferred = 0;
            }
            prefix = u16::from(b);
        }
        w.push(prefix, code_size);
        if u32::from(next_code) + 1 == (1u32 << code_size) && code_size < 12 {
            code_size += 1;
        }
    }
    w.push(257, code_size);
    (w.finish(), hit_deferred)
}

#[derive(Clone)]
struct RawTag {
    tag: u16,
    ty: u16,
    count: u64,
    bytes: Vec<u8>,
}

impl RawTag {
    fn u16s(tag: u16, vals: &[u16], be: bool) -> Self {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        }
        Self {
            tag,
            ty: 3,
            count: vals.len() as u64,
            bytes,
        }
    }

    fn u32s(tag: u16, vals: &[u32], be: bool) -> Self {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        }
        Self {
            tag,
            ty: 4,
            count: vals.len() as u64,
            bytes,
        }
    }

    fn u64s(tag: u16, vals: &[u64], be: bool) -> Self {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        }
        Self {
            tag,
            ty: 16,
            count: vals.len() as u64,
            bytes,
        }
    }

    fn offsets(tag: u16, vals: &[u64], be: bool, big: bool) -> Self {
        if big {
            Self::u64s(tag, vals, be)
        } else {
            let v32: Vec<u32> = vals.iter().map(|&v| u32::try_from(v).unwrap()).collect();
            Self::u32s(tag, &v32, be)
        }
    }
}

fn push_u16(out: &mut Vec<u8>, v: u16, be: bool) {
    out.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
}

fn push_u32(out: &mut Vec<u8>, v: u32, be: bool) {
    out.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
}

fn push_u64(out: &mut Vec<u8>, v: u64, be: bool) {
    out.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
}

fn build_tiff_from_tags(
    be: bool,
    big: bool,
    chunks: &[Vec<u8>],
    extra_pad: usize,
    sort_tags: bool,
    make_tags: impl FnOnce(&[u64], &[u64]) -> Vec<RawTag>,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(if be { b"MM" } else { b"II" });
    if big {
        push_u16(&mut out, 43, be);
        push_u16(&mut out, 8, be);
        push_u16(&mut out, 0, be);
        push_u64(&mut out, 0, be);
    } else {
        push_u16(&mut out, 42, be);
        push_u32(&mut out, 0, be);
    }
    if extra_pad > 0 {
        out.resize(out.len() + extra_pad, 0);
    }

    let mut offs = Vec::with_capacity(chunks.len());
    let mut cnts = Vec::with_capacity(chunks.len());
    for c in chunks {
        if !out.len().is_multiple_of(2) {
            out.push(0);
        }
        offs.push(out.len() as u64);
        cnts.push(c.len() as u64);
        out.extend_from_slice(c);
    }

    let mut tags = make_tags(&offs, &cnts);
    if sort_tags {
        tags.sort_by_key(|t| t.tag);
    }
    let inline_cap = if big { 8usize } else { 4usize };
    let mut encoded = Vec::with_capacity(tags.len());
    for t in &tags {
        let mut raw = [0u8; 8];
        if t.bytes.len() <= inline_cap {
            raw[..t.bytes.len()].copy_from_slice(&t.bytes);
        } else {
            if !out.len().is_multiple_of(2) {
                out.push(0);
            }
            let off = out.len() as u64;
            out.extend_from_slice(&t.bytes);
            if big {
                raw = if be {
                    off.to_be_bytes()
                } else {
                    off.to_le_bytes()
                };
            } else {
                let o32 = u32::try_from(off).unwrap();
                raw[..4].copy_from_slice(&if be {
                    o32.to_be_bytes()
                } else {
                    o32.to_le_bytes()
                });
            }
        }
        encoded.push((t.tag, t.ty, t.count, raw));
    }

    if !out.len().is_multiple_of(2) {
        out.push(0);
    }
    let ifd_off = out.len() as u64;
    if big {
        let b = if be {
            ifd_off.to_be_bytes()
        } else {
            ifd_off.to_le_bytes()
        };
        out[8..16].copy_from_slice(&b);
        push_u64(&mut out, encoded.len() as u64, be);
        for (tag, ty, cnt, raw) in encoded {
            push_u16(&mut out, tag, be);
            push_u16(&mut out, ty, be);
            push_u64(&mut out, cnt, be);
            out.extend_from_slice(&raw);
        }
        push_u64(&mut out, 0, be);
    } else {
        let o32 = u32::try_from(ifd_off).unwrap();
        let b = if be {
            o32.to_be_bytes()
        } else {
            o32.to_le_bytes()
        };
        out[4..8].copy_from_slice(&b);
        push_u16(&mut out, encoded.len() as u16, be);
        for (tag, ty, cnt, raw) in encoded {
            push_u16(&mut out, tag, be);
            push_u16(&mut out, ty, be);
            push_u32(&mut out, u32::try_from(cnt).unwrap(), be);
            out.extend_from_slice(&raw[..4]);
        }
        push_u32(&mut out, 0, be);
    }
    out
}

fn oracle_decode_interleaved_bytes(
    bytes: &[u8],
    w: usize,
    h: usize,
    spp: usize,
    sb: usize,
) -> Vec<u8> {
    let mut dec = OracleDecoder::new(Cursor::new(bytes)).expect("oracle Decoder::new");
    let mut buf = DecodingResult::U8(Vec::new());
    let layout = dec
        .read_image_to_buffer(&mut buf)
        .expect("oracle read_image_to_buffer");
    let raw = buf.as_buffer(0).as_bytes().to_vec();
    if layout.planes <= 1 {
        return raw;
    }
    let stride = layout.plane_stride.unwrap().get();
    let mut out = Vec::with_capacity(w * h * spp * sb);
    for px in 0..(w * h) {
        for p in 0..spp {
            let off = p * stride + px * sb;
            out.extend_from_slice(&raw[off..off + sb]);
        }
    }
    out
}

fn cmyk_to_rgb_expected(raw_ne: &[u8], bps: u16) -> Vec<u8> {
    if bps == 8 {
        let mut out = Vec::with_capacity((raw_ne.len() / 4) * 3);
        for cmyk in raw_ne.as_chunks::<4>().0 {
            let kf = 1.0 - f32::from(cmyk[3]) / 255.0;
            out.push(((255.0 - f32::from(cmyk[0])) * kf) as u8);
            out.push(((255.0 - f32::from(cmyk[1])) * kf) as u8);
            out.push(((255.0 - f32::from(cmyk[2])) * kf) as u8);
        }
        out
    } else {
        let mut out = Vec::with_capacity((raw_ne.len() / 8) * 6);
        for cmyk in raw_ne.as_chunks::<8>().0 {
            let c = f32::from(u16::from_ne_bytes([cmyk[0], cmyk[1]]));
            let m = f32::from(u16::from_ne_bytes([cmyk[2], cmyk[3]]));
            let y = f32::from(u16::from_ne_bytes([cmyk[4], cmyk[5]]));
            let k = f32::from(u16::from_ne_bytes([cmyk[6], cmyk[7]]));
            let kf = 1.0 - k / 65535.0;
            out.extend_from_slice(&(((65535.0 - c) * kf) as u16).to_ne_bytes());
            out.extend_from_slice(&(((65535.0 - m) * kf) as u16).to_ne_bytes());
            out.extend_from_slice(&(((65535.0 - y) * kf) as u16).to_ne_bytes());
        }
        out
    }
}

fn ne_to_endian(data: &[u8], bps: u16, be: bool) -> Vec<u8> {
    let mut out = data.to_vec();
    if be != cfg!(target_endian = "big") {
        match bps {
            16 => {
                for p in out.as_chunks_mut::<2>().0 {
                    p.swap(0, 1);
                }
            }
            32 => {
                for q in out.as_chunks_mut::<4>().0 {
                    q.reverse();
                }
            }
            _ => {}
        }
    }
    out
}

fn apply_predictor_encode(
    chunk_ne: &[u8],
    row_w: usize,
    rows: usize,
    stride: usize,
    bps: u16,
    pred: u16,
    be: bool,
) -> Vec<u8> {
    match pred {
        1 => ne_to_endian(chunk_ne, bps, be),
        2 => {
            let mut out = chunk_ne.to_vec();
            let row_samples = row_w * stride;
            match bps {
                8 => {
                    for row in out.chunks_exact_mut(row_samples).take(rows) {
                        for i in (stride..row.len()).rev() {
                            row[i] = row[i].wrapping_sub(row[i - stride]);
                        }
                    }
                }
                16 => {
                    for row in out.chunks_exact_mut(row_samples * 2).take(rows) {
                        let s = row.as_chunks_mut::<2>().0;
                        for i in (stride..s.len()).rev() {
                            let cur = u16::from_ne_bytes(s[i]);
                            let prev = u16::from_ne_bytes(s[i - stride]);
                            s[i] = cur.wrapping_sub(prev).to_ne_bytes();
                        }
                    }
                }
                32 => {
                    for row in out.chunks_exact_mut(row_samples * 4).take(rows) {
                        let s = row.as_chunks_mut::<4>().0;
                        for i in (stride..s.len()).rev() {
                            let cur = u32::from_ne_bytes(s[i]);
                            let prev = u32::from_ne_bytes(s[i - stride]);
                            s[i] = cur.wrapping_sub(prev).to_ne_bytes();
                        }
                    }
                }
                _ => panic!("bad bps {bps}"),
            }
            ne_to_endian(&out, bps, be)
        }
        3 => {
            assert_eq!(bps, 32);
            let row_samples = row_w * stride;
            let row_bytes = row_samples * 4;
            let mut out = vec![0u8; chunk_ne.len()];
            for (src_row, dst_row) in chunk_ne
                .chunks_exact(row_bytes)
                .zip(out.chunks_exact_mut(row_bytes))
                .take(rows)
            {
                for (i, q) in src_row.as_chunks::<4>().0.iter().enumerate() {
                    let b = u32::from_ne_bytes(*q).to_be_bytes();
                    dst_row[i] = b[0];
                    dst_row[row_samples + i] = b[1];
                    dst_row[2 * row_samples + i] = b[2];
                    dst_row[3 * row_samples + i] = b[3];
                }
                for i in (stride..row_bytes).rev() {
                    dst_row[i] = dst_row[i].wrapping_sub(dst_row[i - stride]);
                }
            }
            out
        }
        _ => panic!("bad pred {pred}"),
    }
}

fn assert_classic_ifd_sorted_and_aligned(bytes: &[u8]) {
    let be = &bytes[..2] == b"MM";
    let r16 = |o: usize| {
        if be {
            u16::from_be_bytes([bytes[o], bytes[o + 1]])
        } else {
            u16::from_le_bytes([bytes[o], bytes[o + 1]])
        }
    };
    let r32 = |o: usize| {
        let a = [bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]];
        if be {
            u32::from_be_bytes(a)
        } else {
            u32::from_le_bytes(a)
        }
    };
    let mut ifd = r32(4) as usize;
    while ifd != 0 {
        assert_eq!(ifd % 2, 0, "IFD offset {ifd} must be even");
        let cnt = r16(ifd) as usize;
        let mut prev: Option<u16> = None;
        for i in 0..cnt {
            let e = ifd + 2 + i * 12;
            let tag = r16(e);
            if let Some(p) = prev {
                assert!(tag > p, "IFD tags not strictly ascending: {p} -> {tag}");
            }
            prev = Some(tag);
            let ty = r16(e + 2);
            let n = r32(e + 4) as usize;
            let unit = match ty {
                1 | 2 | 6 | 7 => 1,
                3 | 8 => 2,
                4 | 9 | 11 | 13 => 4,
                5 | 10 | 12 | 16..=18 => 8,
                _ => 1,
            };
            if n * unit > 4 {
                let off = r32(e + 8);
                assert_eq!(off % 2, 0, "tag {tag} offset {off} must be even");
            }
        }
        ifd = r32(ifd + 2 + cnt * 12) as usize;
    }
}

fn read_stream_all(bytes: &[u8], budget: &ResourceBudget) -> (ImageSpec, Vec<u8>) {
    let mut dec = open_seekable_stream_decoder(Cursor::new(bytes), budget).unwrap();
    let spec = dec.spec().clone();
    let mut row = vec![0u8; spec.row_bytes().unwrap()];
    let mut out = Vec::with_capacity(spec.buffer_bytes().unwrap());
    while dec.read_next_row(&mut row).unwrap() {
        out.extend_from_slice(&row);
    }
    dec.finish().unwrap();
    (spec, out)
}

#[test]
fn tiff_e2e_all_formats_and_compressions_bidirectional() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0x71FF_0001);
    let dims = [(1u32, 1u32), (1, 7), (7, 1), (17, 13), (33, 19)];
    let layouts = [
        (ChannelLayout::Gray, AlphaMode::Opaque),
        (ChannelLayout::GrayAlpha, AlphaMode::Straight),
        (ChannelLayout::GrayAlpha, AlphaMode::Premultiplied),
        (ChannelLayout::Rgb, AlphaMode::Opaque),
        (ChannelLayout::Rgba, AlphaMode::Straight),
        (ChannelLayout::Rgba, AlphaMode::Premultiplied),
    ];
    let depths = [
        (SampleType::U8, BitDepth::B8),
        (SampleType::U16, BitDepth::B16),
        (SampleType::F32, BitDepth::B32),
    ];
    let comps = [
        (TiffCompression::Uncompressed, 1u16),
        (TiffCompression::Lzw, 5u16),
        (TiffCompression::Deflate, 8u16),
        (TiffCompression::PackBits, 32773u16),
    ];
    let special_f32 = [
        0.0f32,
        -0.0,
        1.0,
        -2.5,
        42.75,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7FC0_1234),
        f32::from_bits(1), // subnormal
    ];

    for (li, &(layout, alpha)) in layouts.iter().enumerate() {
        for (di, &(st, bd)) in depths.iter().enumerate() {
            let (w, h) = dims[(li + di) % dims.len()];
            let fmt = PixelFormat::new(layout, st, bd, false).unwrap();
            let mut spec = ImageSpec::new(w, h, fmt).unwrap();
            spec.color.alpha = alpha;
            let n_samples = (w * h) as usize * usize::from(layout.channel_count());
            let mut data = Vec::with_capacity(n_samples * fmt.bytes_per_sample());
            for i in 0..n_samples {
                match st {
                    SampleType::U8 => data.push(rng.next_u8()),
                    SampleType::U16 => {
                        data.extend_from_slice(&((rng.next_u32() & 0xFFFF) as u16).to_ne_bytes())
                    }
                    SampleType::F32 => {
                        let v = if i < special_f32.len() {
                            special_f32[i]
                        } else {
                            rng.next_f32_range(-10.0, 25.0)
                        };
                        data.extend_from_slice(&v.to_ne_bytes());
                    }
                    _ => unreachable!(),
                }
            }

            for &(comp, exp_tag) in &comps {
                let enc =
                    encode_tiff_with_options(&spec, &data, TiffEncodeOptions { compression: comp })
                        .unwrap();
                assert_classic_ifd_sorted_and_aligned(&enc);

                // Verify via tiff 0.11 oracle.
                let mut od = OracleDecoder::new(Cursor::new(&enc)).unwrap();
                assert_eq!(
                    od.find_tag_unsigned::<u16>(Tag::Compression).unwrap(),
                    Some(exp_tag)
                );
                if comp == TiffCompression::PackBits {
                    assert_eq!(
                        od.find_tag_unsigned::<u32>(Tag::RowsPerStrip).unwrap(),
                        Some(1)
                    );
                }
                let exp_extra = match (layout.has_alpha(), alpha) {
                    (false, _) => None,
                    (true, AlphaMode::Premultiplied) => Some(vec![1u16]),
                    (true, _) => Some(vec![2u16]),
                };
                assert_eq!(
                    od.find_tag_unsigned_vec::<u16>(Tag::ExtraSamples).unwrap(),
                    exp_extra
                );
                let mut ores = od.read_image().unwrap();
                assert_eq!(
                    ores.as_buffer(0).as_bytes(),
                    data.as_slice(),
                    "oracle mismatch {layout:?} {st:?} {comp:?}"
                );

                // Verify via libimg decode_auto and seekable stream.
                let (det, dec) = decode_auto(&enc, &budget).unwrap();
                assert_eq!(det, CodecFormat::Tiff);
                assert_eq!(dec.spec.format, fmt);
                assert_eq!(dec.spec.color.alpha, alpha);
                assert_eq!(dec.data, data, "self {layout:?} {st:?} {comp:?}");
                let (sspec, sdata) = read_stream_all(&enc, &budget);
                assert_eq!(sspec.format, fmt);
                assert_eq!(sdata, data, "stream {layout:?} {st:?} {comp:?}");
            }
        }
    }

    // Reverse: tiff 0.11 encoder (classic + BigTIFF) across compressions & predictors.
    let (w, h) = (19u32, 11u32);
    let ocomps = [
        OracleComp::Uncompressed,
        OracleComp::Lzw,
        OracleComp::Deflate(DeflateLevel::Fast),
        OracleComp::Deflate(DeflateLevel::Balanced),
        OracleComp::Deflate(DeflateLevel::Best),
        OracleComp::Packbits,
    ];
    let g8: Vec<u8> = (0..w * h).map(|_| rng.next_u8()).collect();
    let rgb16: Vec<u16> = (0..w * h * 3).map(|_| rng.next_u32() as u16).collect();
    let rgba8: Vec<u8> = (0..w * h * 4).map(|_| rng.next_u8()).collect();
    let rgba32f: Vec<f32> = (0..w * h * 4)
        .map(|i| {
            if (i as usize) < special_f32.len() {
                special_f32[i as usize]
            } else {
                rng.next_f32_range(-5.0, 50.0)
            }
        })
        .collect();
    let rgb16_ne: Vec<u8> = rgb16.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let rgba32f_ne: Vec<u8> = rgba32f.iter().flat_map(|v| v.to_ne_bytes()).collect();

    for big in [false, true] {
        for (ci, comp) in ocomps.into_iter().enumerate() {
            for pred in [OraclePred::None, OraclePred::Horizontal] {
                let mut b_g8 = Vec::new();
                let mut b_rgb16 = Vec::new();
                let mut b_rgba8 = Vec::new();
                if big {
                    TiffEncoder::new_big(Cursor::new(&mut b_g8))
                        .unwrap()
                        .with_compression(comp)
                        .with_predictor(pred)
                        .write_image::<colortype::Gray8>(w, h, &g8)
                        .unwrap();
                    TiffEncoder::new_big(Cursor::new(&mut b_rgb16))
                        .unwrap()
                        .with_compression(comp)
                        .with_predictor(pred)
                        .write_image::<colortype::RGB16>(w, h, &rgb16)
                        .unwrap();
                    TiffEncoder::new_big(Cursor::new(&mut b_rgba8))
                        .unwrap()
                        .with_compression(comp)
                        .with_predictor(pred)
                        .write_image::<colortype::RGBA8>(w, h, &rgba8)
                        .unwrap();
                } else {
                    TiffEncoder::new(Cursor::new(&mut b_g8))
                        .unwrap()
                        .with_compression(comp)
                        .with_predictor(pred)
                        .write_image::<colortype::Gray8>(w, h, &g8)
                        .unwrap();
                    TiffEncoder::new(Cursor::new(&mut b_rgb16))
                        .unwrap()
                        .with_compression(comp)
                        .with_predictor(pred)
                        .write_image::<colortype::RGB16>(w, h, &rgb16)
                        .unwrap();
                    TiffEncoder::new(Cursor::new(&mut b_rgba8))
                        .unwrap()
                        .with_compression(comp)
                        .with_predictor(pred)
                        .write_image::<colortype::RGBA8>(w, h, &rgba8)
                        .unwrap();
                }
                for (lbl, buf, exp) in [
                    ("g8", &b_g8, g8.as_slice()),
                    ("rgb16", &b_rgb16, rgb16_ne.as_slice()),
                    ("rgba8", &b_rgba8, rgba8.as_slice()),
                ] {
                    let dec = decode_tiff(buf, &budget).unwrap();
                    assert_eq!(dec.data, exp, "rev {lbl} big={big} ci={ci} {pred:?}");
                    let (_, sdata) = read_stream_all(buf, &budget);
                    assert_eq!(sdata, exp, "rev stream {lbl} big={big} ci={ci} {pred:?}");
                }
            }
            let mut b_f32 = Vec::new();
            if big {
                TiffEncoder::new_big(Cursor::new(&mut b_f32))
                    .unwrap()
                    .with_compression(comp)
                    .write_image::<colortype::RGBA32Float>(w, h, &rgba32f)
                    .unwrap();
            } else {
                TiffEncoder::new(Cursor::new(&mut b_f32))
                    .unwrap()
                    .with_compression(comp)
                    .write_image::<colortype::RGBA32Float>(w, h, &rgba32f)
                    .unwrap();
            }
            assert_eq!(decode_tiff(&b_f32, &budget).unwrap().data, rgba32f_ne);
        }
    }
}

#[test]
fn tiff_e2e_classic_bigtiff_le_be_striped_tiled_planar_matrix() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0x71FF_0002);

    // (label, photometric, spp, bps, sample_format, extra_samples)
    let formats = [
        ("g8", 1u16, 1u16, 8u16, 1u16, None),
        ("g16", 1, 1, 16, 1, None),
        ("g32f", 1, 1, 32, 3, None),
        ("ga8", 1, 2, 8, 1, Some(2u16)),
        ("ga16", 1, 2, 16, 1, Some(1)),
        ("ga32f", 1, 2, 32, 3, Some(2)),
        ("rgb8", 2, 3, 8, 1, None),
        ("rgb16", 2, 3, 16, 1, None),
        ("rgb32f", 2, 3, 32, 3, None),
        ("rgba8", 2, 4, 8, 1, Some(2)),
        ("rgba16", 2, 4, 16, 1, Some(1)),
        ("rgba32f", 2, 4, 32, 3, Some(2)),
        ("cmyk8", 5, 4, 8, 1, None),
        ("cmyk16", 5, 4, 16, 1, None),
    ];

    // Geometries: (w, h, Option<(tw, th)>, Option<rps>)
    let geoms = [
        (19u32, 11u32, None, Some(3u64)), // multi-strip, partial last strip
        (5, 3, None, None),               // omitted RowsPerStrip
        (7, 4, None, Some(u64::from(u32::MAX))), // u32::MAX sentinel
        (19, 21, Some((16u32, 16u32)), None), // partial edge tiles
        (5, 3, Some((16, 16)), None),     // tile larger than image
        (1, 1, Some((16, 16)), None),     // 1x1 in 16x16 tile
        (13, 11, Some((8, 8)), None),     // non-16 tile size
    ];

    for &(lbl, photo, spp, bps, sf, extra) in &formats {
        let sb = usize::from(bps) / 8;
        let spp_u = usize::from(spp);
        for (gi, &(w, h, tile, rps_opt)) in geoms.iter().enumerate() {
            let (wu, hu) = (w as usize, h as usize);
            let mut raw_ne = Vec::with_capacity(wu * hu * spp_u * sb);
            for _ in 0..(wu * hu * spp_u) {
                match bps {
                    8 => raw_ne.push(rng.next_u8()),
                    16 => raw_ne.extend_from_slice(&(rng.next_u32() as u16).to_ne_bytes()),
                    32 => raw_ne.extend_from_slice(&rng.next_f32_range(-3.0, 9.0).to_ne_bytes()),
                    _ => unreachable!(),
                }
            }
            let expected = if photo == 5 {
                cmyk_to_rgb_expected(&raw_ne, bps)
            } else {
                raw_ne.clone()
            };

            for (big, be) in [(false, false), (false, true), (true, false), (true, true)] {
                // Keep matrix snappy while exercising every format on all 4 (big, be) & both planar.
                if gi >= 4 && (big != be) {
                    continue;
                }
                for planar in [1u16, 2u16] {
                    let planes = if planar == 2 { spp_u } else { 1 };
                    let stride = if planar == 2 { 1 } else { spp_u };
                    let mut chunks = Vec::new();
                    let (cw, ch, cols, rows, is_tile) = match tile {
                        Some((tw, th)) => (tw, th, w.div_ceil(tw), h.div_ceil(th), true),
                        None => {
                            let r = rps_opt.unwrap_or(u64::from(h)).min(u64::from(h)) as u32;
                            (w, r, 1, h.div_ceil(r), false)
                        }
                    };
                    for p in 0..planes {
                        for gy in 0..rows {
                            let y0 = (gy * ch) as usize;
                            let sh = if is_tile {
                                ch as usize
                            } else {
                                (ch as usize).min(hu - y0)
                            };
                            for gx in 0..cols {
                                let x0 = (gx * cw) as usize;
                                let mut c = vec![0u8; (cw as usize) * sh * stride * sb];
                                for ry in 0..sh {
                                    if y0 + ry >= hu {
                                        break;
                                    }
                                    for rx in 0..(cw as usize) {
                                        if x0 + rx >= wu {
                                            break;
                                        }
                                        let src_px = ((y0 + ry) * wu + (x0 + rx)) * spp_u;
                                        let dst_px = (ry * (cw as usize) + rx) * stride;
                                        if planar == 2 {
                                            let s = (src_px + p) * sb;
                                            let d = dst_px * sb;
                                            c[d..d + sb].copy_from_slice(&raw_ne[s..s + sb]);
                                        } else {
                                            let s = src_px * sb;
                                            let d = dst_px * sb;
                                            let n = spp_u * sb;
                                            c[d..d + n].copy_from_slice(&raw_ne[s..s + n]);
                                        }
                                    }
                                }
                                chunks.push(ne_to_endian(&c, bps, be));
                            }
                        }
                    }

                    let tiff_bytes =
                        build_tiff_from_tags(be, big, &chunks, 0, true, |offs, cnts| {
                            let mut tags = vec![
                                RawTag::offsets(256, &[u64::from(w)], be, big),
                                RawTag::offsets(257, &[u64::from(h)], be, big),
                                RawTag::u16s(258, &vec![bps; spp_u], be),
                                RawTag::u16s(259, &[1], be),
                                RawTag::u16s(262, &[photo], be),
                                RawTag::u16s(277, &[spp], be),
                                RawTag::u16s(284, &[planar], be),
                                RawTag::u16s(339, &vec![sf; spp_u], be),
                            ];
                            if let Some(es) = extra {
                                tags.push(RawTag::u16s(338, &[es], be));
                            }
                            if let Some((tw, th)) = tile {
                                tags.push(RawTag::u32s(322, &[tw], be));
                                tags.push(RawTag::u32s(323, &[th], be));
                                tags.push(RawTag::offsets(324, offs, be, big));
                                tags.push(RawTag::offsets(325, cnts, be, big));
                            } else {
                                // Exercise SHORT StripOffsets/StripByteCounts on small classic TIFFs.
                                if !big
                                    && gi == 1
                                    && offs.iter().all(|&o| o <= u64::from(u16::MAX))
                                    && cnts.iter().all(|&c| c <= u64::from(u16::MAX))
                                {
                                    let o16: Vec<u16> = offs.iter().map(|&o| o as u16).collect();
                                    let c16: Vec<u16> = cnts.iter().map(|&c| c as u16).collect();
                                    tags.push(RawTag::u16s(273, &o16, be));
                                    tags.push(RawTag::u16s(279, &c16, be));
                                } else {
                                    tags.push(RawTag::offsets(273, offs, be, big));
                                    tags.push(RawTag::offsets(279, cnts, be, big));
                                }
                                if let Some(rps) = rps_opt {
                                    let v = if big && rps == u64::from(u32::MAX) {
                                        u64::MAX
                                    } else {
                                        rps
                                    };
                                    tags.push(RawTag::offsets(278, &[v], be, big));
                                }
                            }
                            tags
                        });

                    let tag_lbl = format!("{lbl} g={gi} big={big} be={be} p={planar}");
                    let dec = decode_tiff(&tiff_bytes, &budget)
                        .unwrap_or_else(|e| panic!("{tag_lbl}: {e}"));
                    assert_eq!(dec.data, expected, "{tag_lbl}");
                    if let Some((tw, th)) = tile {
                        assert_eq!(dec.capabilities.seek_tier, SeekTier::TierATile2D);
                        assert_eq!(dec.capabilities.tile_shape, Some((tw, th)));
                        let (tc, tr) = (w.div_ceil(tw), h.div_ceil(th));
                        let exp_grid = (tc * tr > 1).then_some((tc, tr));
                        assert_eq!(dec.capabilities.tile_grid, exp_grid);
                    } else {
                        assert_eq!(dec.capabilities.seek_tier, SeekTier::TierBStrip1D);
                    }
                    assert_eq!(dec.capabilities.supports_roi, photo != 5);

                    // Cross-check against tiff 0.11 oracle (skip u64::MAX rps where tiff 0.11
                    // expects u32, and multi-sample planar tiled where tiff 0.11.3's
                    // read_image_to_buffer panics on its internal row_stride assertion;
                    // those cases are verified against raw_ne above and independently via libtiff).
                    let skip_oracle = (big && rps_opt == Some(u64::from(u32::MAX)))
                        || (tile.is_some() && planar == 2 && spp > 1);
                    if !skip_oracle {
                        let oraw = oracle_decode_interleaved_bytes(&tiff_bytes, wu, hu, spp_u, sb);
                        assert_eq!(oraw, raw_ne, "oracle {tag_lbl}");
                    }
                }
            }
        }
    }
}

#[test]
fn tiff_e2e_predictors_1_2_3_and_old_deflate_le_be() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0x71FF_0003);

    // (photo, spp, bps, sf, extra, pred)
    let cases = [
        (1u16, 1u16, 8u16, 1u16, None, 2u16),
        (2, 3, 8, 1, None, 2),
        (2, 4, 8, 1, Some(2u16), 2),
        (1, 1, 16, 1, None, 2),
        (2, 3, 16, 1, None, 2),
        (2, 4, 16, 1, Some(1), 2),
        (1, 1, 32, 3, None, 2),
        (2, 3, 32, 3, None, 2),
        (1, 1, 32, 3, None, 3),
        (1, 2, 32, 3, Some(2), 3),
        (2, 3, 32, 3, None, 3),
        (2, 4, 32, 3, Some(2), 3),
    ];
    let special = [
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7FC0_ABCD),
        f32::from_bits(3),
        -123.456,
        9876.5,
    ];

    for &(photo, spp, bps, sf, extra, pred) in &cases {
        let sb = usize::from(bps) / 8;
        let spp_u = usize::from(spp);
        for (w, h, tiled) in [(1u32, 3u32, false), (19, 11, false), (19, 11, true)] {
            let (wu, hu) = (w as usize, h as usize);
            let mut raw_ne = Vec::with_capacity(wu * hu * spp_u * sb);
            for i in 0..(wu * hu * spp_u) {
                match bps {
                    8 => raw_ne.push(if i % 5 == 0 { 0xFF } else { rng.next_u8() }),
                    16 => {
                        let v = if i % 5 == 0 {
                            0xFFFFu16
                        } else {
                            rng.next_u32() as u16
                        };
                        raw_ne.extend_from_slice(&v.to_ne_bytes());
                    }
                    32 => {
                        let v = if i < special.len() {
                            special[i]
                        } else {
                            rng.next_f32_range(-100.0, 100.0)
                        };
                        raw_ne.extend_from_slice(&v.to_ne_bytes());
                    }
                    _ => unreachable!(),
                }
            }

            for (be, big) in [(false, false), (true, false), (true, true)] {
                for planar in [1u16, 2u16] {
                    if planar == 2 && spp == 1 {
                        continue;
                    }
                    for comp in [1u16, 5, 8, 32946, 32773] {
                        let planes = if planar == 2 { spp_u } else { 1 };
                        let stride = if planar == 2 { 1 } else { spp_u };
                        let (cw, ch, cols, rows) = if tiled {
                            (16u32, 16u32, w.div_ceil(16), h.div_ceil(16))
                        } else {
                            (w, 3u32, 1, h.div_ceil(3))
                        };
                        let mut chunks = Vec::new();
                        for p in 0..planes {
                            for gy in 0..rows {
                                let y0 = (gy * ch) as usize;
                                let sh = if tiled {
                                    ch as usize
                                } else {
                                    (ch as usize).min(hu - y0)
                                };
                                for gx in 0..cols {
                                    let x0 = (gx * cw) as usize;
                                    // Non-zero padding in partial tiles confirms predictor uses
                                    // full tile_width, not valid_w.
                                    let mut c = vec![0x33u8; (cw as usize) * sh * stride * sb];
                                    for ry in 0..sh.min(hu - y0) {
                                        for rx in 0..(cw as usize).min(wu - x0) {
                                            let sp = ((y0 + ry) * wu + (x0 + rx)) * spp_u;
                                            let dp = (ry * (cw as usize) + rx) * stride;
                                            if planar == 2 {
                                                c[dp * sb..(dp + 1) * sb].copy_from_slice(
                                                    &raw_ne[(sp + p) * sb..(sp + p + 1) * sb],
                                                );
                                            } else {
                                                let n = spp_u * sb;
                                                c[dp * sb..dp * sb + n]
                                                    .copy_from_slice(&raw_ne[sp * sb..sp * sb + n]);
                                            }
                                        }
                                    }
                                    let predicted = apply_predictor_encode(
                                        &c,
                                        cw as usize,
                                        sh,
                                        stride,
                                        bps,
                                        pred,
                                        be,
                                    );
                                    let packed = match comp {
                                        1 => predicted,
                                        5 => lzw_msb_encode_custom(&predicted, 1, 4094, 0).0,
                                        8 | 32946 => zlib_compress(&predicted),
                                        32773 => packbits_encode_simple(&predicted),
                                        _ => unreachable!(),
                                    };
                                    chunks.push(packed);
                                }
                            }
                        }

                        let bytes =
                            build_tiff_from_tags(be, big, &chunks, 0, true, |offs, cnts| {
                                let mut tags = vec![
                                    RawTag::u32s(256, &[w], be),
                                    RawTag::u32s(257, &[h], be),
                                    RawTag::u16s(258, &vec![bps; spp_u], be),
                                    RawTag::u16s(259, &[comp], be),
                                    RawTag::u16s(262, &[photo], be),
                                    RawTag::u16s(277, &[spp], be),
                                    RawTag::u16s(284, &[planar], be),
                                    RawTag::u16s(317, &[pred], be),
                                    RawTag::u16s(339, &vec![sf; spp_u], be),
                                ];
                                if let Some(es) = extra {
                                    tags.push(RawTag::u16s(338, &[es], be));
                                }
                                if tiled {
                                    tags.push(RawTag::u32s(322, &[16], be));
                                    tags.push(RawTag::u32s(323, &[16], be));
                                    tags.push(RawTag::offsets(324, offs, be, big));
                                    tags.push(RawTag::offsets(325, cnts, be, big));
                                } else {
                                    tags.push(RawTag::offsets(273, offs, be, big));
                                    tags.push(RawTag::u32s(278, &[3], be));
                                    tags.push(RawTag::offsets(279, cnts, be, big));
                                }
                                tags
                            });

                        let lbl = format!(
                            "spp={spp} bps={bps} pred={pred} {w}x{h} tiled={tiled} be={be} big={big} p={planar} c={comp}"
                        );
                        let dec =
                            decode_tiff(&bytes, &budget).unwrap_or_else(|e| panic!("{lbl}: {e}"));
                        assert_eq!(dec.data, raw_ne, "{lbl}");
                        if !tiled && planar == 1 {
                            let (_, sdata) = read_stream_all(&bytes, &budget);
                            assert_eq!(sdata, raw_ne, "stream {lbl}");
                        }
                        // Cross-check against tiff 0.11 oracle on representative subset (skip
                        // multi-sample planar tiled where tiff 0.11.3's read_image_to_buffer
                        // panics/fails on its internal row_stride assertion).
                        if (comp == 8 || comp == 32946 || comp == 5)
                            && !(tiled && planar == 2 && spp > 1)
                        {
                            let oraw = oracle_decode_interleaved_bytes(&bytes, wu, hu, spp_u, sb);
                            assert_eq!(oraw, raw_ne, "oracle {lbl}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn tiff_e2e_l1_white_is_zero_and_cmyk() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0x71FF_0004);

    // 1-bit Gray(1) across widths, BlackIsZero & WhiteIsZero, omitted defaults, compressions.
    for w in [1u32, 2, 7, 8, 9, 15, 16, 17, 33] {
        let h = 5u32;
        let rb = (w as usize).div_ceil(8);
        let packed: Vec<u8> = (0..rb * h as usize).map(|_| rng.next_u8()).collect();
        for photo in [0u16, 1u16] {
            let mut expected = Vec::with_capacity((w * h) as usize);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let mut bit = (packed[y * rb + x / 8] >> (7 - (x % 8))) & 1;
                    if photo == 0 {
                        bit ^= 1;
                    }
                    expected.push(if bit != 0 { 255 } else { 0 });
                }
            }
            for comp in [1u16, 5, 8, 32773] {
                let mut strips = Vec::new();
                for y0 in (0..h as usize).step_by(2) {
                    let y1 = (y0 + 2).min(h as usize);
                    let sl = &packed[y0 * rb..y1 * rb];
                    strips.push(match comp {
                        1 => sl.to_vec(),
                        5 => lzw_msb_encode_custom(sl, 1, 4094, 0).0,
                        8 => zlib_compress(sl),
                        32773 => packbits_encode_simple(sl),
                        _ => unreachable!(),
                    });
                }
                let be = w % 2 == 0;
                let bytes = build_tiff_from_tags(be, false, &strips, 0, true, |offs, cnts| {
                    let mut tags = vec![
                        RawTag::u32s(256, &[w], be),
                        RawTag::u32s(257, &[h], be),
                        RawTag::u16s(262, &[photo], be),
                        RawTag::offsets(273, offs, be, false),
                        RawTag::u32s(278, &[2], be),
                        RawTag::offsets(279, cnts, be, false),
                    ];
                    // Omit BitsPerSample/SamplesPerPixel/Compression on uncompressed to test defaults.
                    if comp != 1 {
                        tags.push(RawTag::u16s(258, &[1], be));
                        tags.push(RawTag::u16s(259, &[comp], be));
                        tags.push(RawTag::u16s(277, &[1], be));
                    }
                    tags
                });
                let dec = decode_tiff(&bytes, &budget).unwrap();
                assert_eq!(dec.spec.format, PixelFormat::GRAY8);
                assert!(!dec.capabilities.supports_roi);
                assert_eq!(dec.data, expected, "l1 w={w} photo={photo} comp={comp}");
                let (_, sdata) = read_stream_all(&bytes, &budget);
                assert_eq!(sdata, expected);

                // Cross-check against tiff 0.11.
                let mut od = OracleDecoder::new(Cursor::new(&bytes)).unwrap();
                let DecodingResult::U8(opacked) = od.read_image().unwrap() else {
                    panic!("expected U8");
                };
                let mut oexp = Vec::with_capacity((w * h) as usize);
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let bit = (opacked[y * rb + x / 8] >> (7 - (x % 8))) & 1;
                        oexp.push(if bit != 0 { 255 } else { 0 });
                    }
                }
                assert_eq!(dec.data, oexp, "l1 oracle w={w} photo={photo} comp={comp}");
            }
        }
    }

    // Tiled 1-bit Gray(1) with partial edge tiles (16x16 on 19x11 and 8x8 on 13x5).
    for (w, h, tw, th) in [(19u32, 11u32, 16u32, 16u32), (13, 5, 8, 8)] {
        for photo in [0u16, 1u16] {
            let bits: Vec<u8> = (0..w * h).map(|_| rng.next_u8() & 1).collect();
            let trb = (tw as usize).div_ceil(8);
            let mut tiles = Vec::new();
            for ty in 0..h.div_ceil(th) {
                for tx in 0..w.div_ceil(tw) {
                    let mut t = vec![0u8; trb * th as usize];
                    for ry in 0..th {
                        let y = ty * th + ry;
                        if y >= h {
                            break;
                        }
                        for rx in 0..tw {
                            let x = tx * tw + rx;
                            if x >= w {
                                break;
                            }
                            if bits[(y * w + x) as usize] != 0 {
                                t[ry as usize * trb + rx as usize / 8] |= 1 << (7 - (rx % 8));
                            }
                        }
                    }
                    tiles.push(t);
                }
            }
            let bytes = build_tiff_from_tags(false, false, &tiles, 0, true, |offs, cnts| {
                vec![
                    RawTag::u32s(256, &[w], false),
                    RawTag::u32s(257, &[h], false),
                    RawTag::u16s(258, &[1], false),
                    RawTag::u16s(259, &[1], false),
                    RawTag::u16s(262, &[photo], false),
                    RawTag::u32s(322, &[tw], false),
                    RawTag::u32s(323, &[th], false),
                    RawTag::offsets(324, offs, false, false),
                    RawTag::offsets(325, cnts, false, false),
                ]
            });
            let expected: Vec<u8> = bits
                .iter()
                .map(|&b| {
                    let v = if photo == 0 { b ^ 1 } else { b };
                    if v != 0 { 255 } else { 0 }
                })
                .collect();
            assert_eq!(decode_tiff(&bytes, &budget).unwrap().data, expected);
        }
    }

    // WhiteIsZero on Gray8, Gray16, Gray32F (vs tiff 0.11) and GrayA8/16/32F (alpha preserved).
    let g8 = vec![0u8, 1, 127, 255];
    let g16: Vec<u16> = vec![0, 1, 32768, 65535];
    let g32: Vec<f32> = vec![0.0, 0.25, 0.75, 1.0];
    for (bps, sf, raw_ne, exp_ne) in [
        (8u16, 1u16, g8.clone(), vec![255u8, 254, 128, 0]),
        (
            16,
            1,
            g16.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            [65535u16, 65534, 32767, 0]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
        ),
        (
            32,
            3,
            g32.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            [1.0f32, 0.75, 0.25, 0.0]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
        ),
    ] {
        for be in [false, true] {
            let chunk = ne_to_endian(&raw_ne, bps, be);
            let bytes = build_tiff_from_tags(be, false, &[chunk], 0, true, |offs, cnts| {
                vec![
                    RawTag::u32s(256, &[2], be),
                    RawTag::u32s(257, &[2], be),
                    RawTag::u16s(258, &[bps], be),
                    RawTag::u16s(262, &[0], be),
                    RawTag::offsets(273, offs, be, false),
                    RawTag::offsets(279, cnts, be, false),
                    RawTag::u16s(339, &[sf], be),
                ]
            });
            let dec = decode_tiff(&bytes, &budget).unwrap();
            assert_eq!(dec.data, exp_ne, "wiz bps={bps} be={be}");
            let oraw = oracle_decode_interleaved_bytes(&bytes, 2, 2, 1, usize::from(bps) / 8);
            assert_eq!(dec.data, oraw, "wiz oracle bps={bps} be={be}");
        }
    }
    // WhiteIsZero GrayA8 chunky & planar: gray inverted, alpha untouched.
    let ga8_chunky =
        build_tiff_from_tags(false, false, &[vec![0, 200, 100, 50]], 0, true, |o, c| {
            vec![
                RawTag::u32s(256, &[2], false),
                RawTag::u32s(257, &[1], false),
                RawTag::u16s(258, &[8, 8], false),
                RawTag::u16s(262, &[0], false),
                RawTag::offsets(273, o, false, false),
                RawTag::u16s(277, &[2], false),
                RawTag::offsets(279, c, false, false),
                RawTag::u16s(338, &[2], false),
            ]
        });
    let ga8_planar = build_tiff_from_tags(
        false,
        false,
        &[vec![0, 100], vec![200, 50]],
        0,
        true,
        |o, c| {
            vec![
                RawTag::u32s(256, &[2], false),
                RawTag::u32s(257, &[1], false),
                RawTag::u16s(258, &[8, 8], false),
                RawTag::u16s(262, &[0], false),
                RawTag::offsets(273, o, false, false),
                RawTag::u16s(277, &[2], false),
                RawTag::offsets(279, c, false, false),
                RawTag::u16s(284, &[2], false),
                RawTag::u16s(338, &[2], false),
            ]
        },
    );
    assert_eq!(
        decode_tiff(&ga8_chunky, &budget).unwrap().data,
        [255, 200, 155, 50]
    );
    assert_eq!(
        decode_tiff(&ga8_planar, &budget).unwrap().data,
        [255, 200, 155, 50]
    );

    // CMYK8 & CMYK16 via tiff::encoder (LZW/Deflate/PackBits + Horizontal) vs image 0.25.
    let cmyk8: Vec<u8> = (0..13 * 9 * 4).map(|_| rng.next_u8()).collect();
    let cmyk16: Vec<u16> = (0..13 * 9 * 4).map(|_| rng.next_u32() as u16).collect();
    for comp in [
        OracleComp::Uncompressed,
        OracleComp::Lzw,
        OracleComp::Deflate(DeflateLevel::Balanced),
        OracleComp::Packbits,
    ] {
        let mut b8 = Vec::new();
        TiffEncoder::new(Cursor::new(&mut b8))
            .unwrap()
            .with_compression(comp)
            .with_predictor(OraclePred::Horizontal)
            .write_image::<colortype::CMYK8>(13, 9, &cmyk8)
            .unwrap();
        let ref8 = image::codecs::tiff::TiffDecoder::new(Cursor::new(&b8)).unwrap();
        let mut rbuf8 = vec![0u8; ref8.total_bytes() as usize];
        ref8.read_image(&mut rbuf8).unwrap();
        assert_eq!(decode_tiff(&b8, &budget).unwrap().data, rbuf8);
        assert_eq!(read_stream_all(&b8, &budget).1, rbuf8);

        let mut b16 = Vec::new();
        TiffEncoder::new(Cursor::new(&mut b16))
            .unwrap()
            .with_compression(comp)
            .with_predictor(OraclePred::Horizontal)
            .write_image::<colortype::CMYK16>(13, 9, &cmyk16)
            .unwrap();
        let ref16 = image::codecs::tiff::TiffDecoder::new(Cursor::new(&b16)).unwrap();
        let mut rbuf16 = vec![0u8; ref16.total_bytes() as usize];
        ref16.read_image(&mut rbuf16).unwrap();
        assert_eq!(decode_tiff(&b16, &budget).unwrap().data, rbuf16);
        assert_eq!(read_stream_all(&b16, &budget).1, rbuf16);
    }
}

#[test]
fn tiff_e2e_lzw_and_packbits_boundaries() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0x71FF_0005);

    // Sweep lengths around every TIFF LZW early-change boundary (511, 1023, 2047, 4094/4095)
    // plus multi-reset 16 KiB and 64 KiB, using distinct-pair pseudo-random bytes so the
    // final prefix + EOI hits the exact bit-width transition.
    let mut lengths: Vec<u32> = (1..=16).collect();
    lengths.extend(248..=264);
    lengths.extend(755..=780);
    lengths.extend(1770..=1810);
    lengths.extend(3820..=3860);
    lengths.extend([16_384, 65_536]);

    // Also include deterministic 0..256 distinct bytes hitting exact 253/254/255 entries (510/511/512).
    let lzw_opts = TiffEncodeOptions {
        compression: TiffCompression::Lzw,
    };
    for len in lengths {
        let data: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let (w, h) = if len == 65_536 { (256, 256) } else { (len, 1) };
        let spec = ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap();

        // libimg -> tiff 0.11 & self
        let ours = encode_tiff_with_options(&spec, &data, lzw_opts).unwrap();
        let oraw = oracle_decode_interleaved_bytes(&ours, w as usize, h as usize, 1, 1);
        assert_eq!(oraw, data, "lzw us->oracle len={len}");
        assert_eq!(
            decode_tiff(&ours, &budget).unwrap().data,
            data,
            "lzw self len={len}"
        );

        // tiff 0.11 -> libimg
        let mut theirs = Vec::new();
        TiffEncoder::new(Cursor::new(&mut theirs))
            .unwrap()
            .with_compression(OracleComp::Lzw)
            .write_image::<colortype::Gray8>(w, h, &data)
            .unwrap();
        assert_eq!(
            decode_tiff(&theirs, &budget)
                .unwrap_or_else(|e| panic!("lzw oracle->us len={len}: {e}"))
                .data,
            data,
            "lzw oracle->us len={len}"
        );
    }

    // Exact 0,1,2,...,len-1 (zero repeated pairs -> exact next_code = 258 + len - 1).
    for len in 250u32..=256 {
        let data: Vec<u8> = (0..len).map(|i| i as u8).collect();
        let spec = ImageSpec::new(len, 1, PixelFormat::GRAY8).unwrap();
        let ours = encode_tiff_with_options(&spec, &data, lzw_opts).unwrap();
        assert_eq!(
            oracle_decode_interleaved_bytes(&ours, len as usize, 1, 1, 1),
            data,
            "exact ramp us->oracle len={len}"
        );
        let mut theirs = Vec::new();
        TiffEncoder::new(Cursor::new(&mut theirs))
            .unwrap()
            .with_compression(OracleComp::Lzw)
            .write_image::<colortype::Gray8>(len, 1, &data)
            .unwrap();
        assert_eq!(
            decode_tiff(&theirs, &budget)
                .unwrap_or_else(|e| panic!("exact ramp oracle->us len={len}: {e}"))
                .data,
            data
        );
    }

    // KwKwK, consecutive/omitted leading clears, and deferred clear at 4096.
    for (lbl, w, h, data) in [
        ("const_50k", 250u32, 200u32, vec![0xA5u8; 50_000]),
        ("ab_8k", 128, 64, (0..8192).map(|i| (i % 2) as u8).collect()),
        (
            "abc_9k",
            90,
            100,
            (0..9000).map(|i| (i % 3) as u8).collect(),
        ),
    ] {
        let spec = ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap();
        let ours = encode_tiff_with_options(&spec, &data, lzw_opts).unwrap();
        assert_eq!(
            oracle_decode_interleaved_bytes(&ours, w as usize, h as usize, 1, 1),
            data,
            "{lbl}"
        );
        assert_eq!(decode_tiff(&ours, &budget).unwrap().data, data, "{lbl}");
    }
    let mut def_data: Vec<u8> = (0..10_000).map(|_| rng.next_u8()).collect();
    let replay = def_data[3500..9884].to_vec();
    def_data.extend_from_slice(&replay);
    let (lzw_def, hit) = lzw_msb_encode_custom(&def_data, 3, 4096, 400);
    assert!(hit);
    for (lbl, payload, w, h, exp) in [
        (
            "deferred_4096",
            lzw_def,
            128u32,
            128u32,
            def_data.as_slice(),
        ),
        (
            "no_leading_clear",
            lzw_msb_encode_custom(&[1, 2, 3, 1, 2, 3, 1, 2], 0, 4094, 0).0,
            8,
            1,
            &[1u8, 2, 3, 1, 2, 3, 1, 2][..],
        ),
    ] {
        let bytes = build_tiff_from_tags(false, false, &[payload], 0, true, |o, c| {
            vec![
                RawTag::u32s(256, &[w], false),
                RawTag::u32s(257, &[h], false),
                RawTag::u16s(258, &[8], false),
                RawTag::u16s(259, &[5], false),
                RawTag::u16s(262, &[1], false),
                RawTag::offsets(273, o, false, false),
                RawTag::offsets(279, c, false, false),
            ]
        });
        assert_eq!(decode_tiff(&bytes, &budget).unwrap().data, exp, "{lbl}");
    }

    // PackBits run-length boundaries + alternating pairs + 0x80 no-ops.
    let pb_opts = TiffEncodeOptions {
        compression: TiffCompression::PackBits,
    };
    for len in [1usize, 2, 3, 127, 128, 129, 256, 300] {
        for (kind, data) in [
            ("rep", vec![0x7Eu8; len]),
            ("lit", (0..len).map(|i| (i * 13) as u8).collect()),
            ("pairs", (0..len).map(|i| (i / 2) as u8).collect()),
        ] {
            let spec = ImageSpec::new(len as u32, 1, PixelFormat::GRAY8).unwrap();
            let enc = encode_tiff_with_options(&spec, &data, pb_opts).unwrap();
            assert_eq!(
                oracle_decode_interleaved_bytes(&enc, len, 1, 1, 1),
                data,
                "pb {kind} {len}"
            );
            assert_eq!(decode_tiff(&enc, &budget).unwrap().data, data);
        }
    }
    // Hand-crafted PackBits with leading/middle/trailing 0x80 (-128) no-ops, multi-row strip.
    let pb_noop = vec![0x80, 0x01, 10, 20, 0x80, 0xFD, 99, 0x80]; // [10, 20, 99, 99, 99, 99]
    let pb_tiff = build_tiff_from_tags(false, false, &[pb_noop], 0, true, |o, c| {
        vec![
            RawTag::u32s(256, &[3], false),
            RawTag::u32s(257, &[2], false),
            RawTag::u16s(258, &[8], false),
            RawTag::u16s(259, &[32773], false),
            RawTag::u16s(262, &[1], false),
            RawTag::offsets(273, o, false, false),
            RawTag::u32s(278, &[2], false),
            RawTag::offsets(279, c, false, false),
        ]
    });
    assert_eq!(
        decode_tiff(&pb_tiff, &budget).unwrap().data,
        [10, 20, 99, 99, 99, 99]
    );

    // Multi-strip (> 1,000,000 B) Uncompressed, Lzw, Deflate verified by tiff 0.11 & streaming.
    let big_spec = ImageSpec::new(512, 512, PixelFormat::RGBA8).unwrap();
    let big_data: Vec<u8> = (0..512 * 512 * 4)
        .map(|i| ((i / 64 + (i % 7)) & 0xFF) as u8)
        .collect();
    for comp in [
        TiffCompression::Uncompressed,
        TiffCompression::Lzw,
        TiffCompression::Deflate,
    ] {
        let enc = encode_tiff_with_options(
            &big_spec,
            &big_data,
            TiffEncodeOptions { compression: comp },
        )
        .unwrap();
        assert_eq!(
            oracle_decode_interleaved_bytes(&enc, 512, 512, 4, 1),
            big_data
        );
        assert_eq!(read_stream_all(&enc, &budget).1, big_data);
    }
}

fn build_exif_with_gps(be: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"Exif\0\0");
    let mut tiff = Vec::new();
    tiff.extend_from_slice(if be { b"MM" } else { b"II" });
    push_u16(&mut tiff, 42, be);
    push_u32(&mut tiff, 0, be);

    let write_ifd = |buf: &mut Vec<u8>, mut tags: Vec<RawTag>| -> u32 {
        tags.sort_by_key(|t| t.tag);
        let mut enc = Vec::new();
        for t in &tags {
            let mut raw = [0u8; 4];
            if t.bytes.len() <= 4 {
                raw[..t.bytes.len()].copy_from_slice(&t.bytes);
            } else {
                if !buf.len().is_multiple_of(2) {
                    buf.push(0);
                }
                let off = buf.len() as u32;
                buf.extend_from_slice(&t.bytes);
                raw = if be {
                    off.to_be_bytes()
                } else {
                    off.to_le_bytes()
                };
            }
            enc.push((t.tag, t.ty, t.count as u32, raw));
        }
        if !buf.len().is_multiple_of(2) {
            buf.push(0);
        }
        let ifd_off = buf.len() as u32;
        push_u16(buf, enc.len() as u16, be);
        for (tag, ty, cnt, raw) in enc {
            push_u16(buf, tag, be);
            push_u16(buf, ty, be);
            push_u32(buf, cnt, be);
            buf.extend_from_slice(&raw);
        }
        push_u32(buf, 0, be);
        ifd_off
    };
    let ascii = |tag: u16, s: &[u8]| RawTag {
        tag,
        ty: 2,
        count: s.len() as u64,
        bytes: s.to_vec(),
    };
    let rats = |tag: u16, pairs: &[(u32, u32)]| {
        let mut b = Vec::new();
        for &(n, d) in pairs {
            push_u32(&mut b, n, be);
            push_u32(&mut b, d, be);
        }
        RawTag {
            tag,
            ty: 5,
            count: pairs.len() as u64,
            bytes: b,
        }
    };

    let exif_off = write_ifd(
        &mut tiff,
        vec![
            rats(0x829A, &[(1, 250)]),        // ExposureTime
            RawTag::u16s(0x8827, &[400], be), // ISOSpeedRatings
            RawTag {
                tag: 0x9000,
                ty: 7,
                count: 4,
                bytes: b"0232".to_vec(),
            },
            ascii(0x9003, b"2026:12:26 10:00:00\0"),
        ],
    );
    let gps_off = write_ifd(
        &mut tiff,
        vec![
            RawTag {
                tag: 0x0000,
                ty: 1,
                count: 4,
                bytes: vec![2, 3, 0, 0],
            },
            ascii(0x0001, b"N\0"),
            rats(0x0002, &[(37, 1), (25, 1), (19, 1)]),
        ],
    );
    let ifd0_off = write_ifd(
        &mut tiff,
        vec![
            ascii(0x010E, b"DescTest\0"),
            ascii(0x010F, b"LibimgCam\0"),
            ascii(0x0110, b"M11-Clean\0"),
            RawTag::u16s(0x0112, &[3], be), // Rotate180
            ascii(0x0131, b"libimg-0.1\0"),
            ascii(0x0132, b"2026:12:26 10:00:00\0"),
            ascii(0x013B, b"Tester\0"),
            ascii(0x8298, b"CC0\0"),
            RawTag::u32s(34665, &[exif_off], be),
            RawTag::u32s(34853, &[gps_off], be),
        ],
    );
    tiff[4..8].copy_from_slice(&if be {
        ifd0_off.to_be_bytes()
    } else {
        ifd0_off.to_le_bytes()
    });
    out.extend_from_slice(&tiff);
    out
}

#[test]
fn tiff_e2e_multipage_metadata_exif_gps_icc_and_tags() {
    let budget = ResourceBudget::default();

    // ICC profile: 0, 1, 4 (inline), 17, 129 (odd out-of-line) bytes.
    for len in [0usize, 1, 4, 17, 129] {
        let icc: Vec<u8> = (0..len).map(|i| (i * 19 + 7) as u8).collect();
        let mut spec = ImageSpec::new(3, 2, PixelFormat::RGB8).unwrap();
        spec.color.icc_profile = Some(Arc::from(icc.as_slice()));
        let enc = encode_tiff(&spec, &[42u8; 18]).unwrap();
        assert_classic_ifd_sorted_and_aligned(&enc);
        let dec = decode_tiff(&enc, &budget).unwrap();
        assert_eq!(dec.spec.color.icc_profile.as_deref(), Some(icc.as_slice()));
        let mut od = OracleDecoder::new(Cursor::new(&enc)).unwrap();
        assert_eq!(
            od.find_tag_unsigned_vec::<u8>(Tag::IccProfile)
                .unwrap_or_else(|e| panic!("icc len={len}: {e}")),
            Some(icc.clone()),
            "icc len={len}"
        );
        // tiff 0.11 boxes inline BYTE[<=4] as Value::Unsigned (even for its own TiffEncoder
        // output), so get_tag_u8_vec / image::icc_profile apply to out-of-line (> 4 B) profiles.
        if len > 4 {
            assert_eq!(od.get_tag_u8_vec(Tag::IccProfile).unwrap(), icc);
            let mut id = image::codecs::tiff::TiffDecoder::new(Cursor::new(&enc)).unwrap();
            assert_eq!(id.icc_profile().unwrap(), Some(icc));
        }
    }

    // ICC as UNDEFINED (7) accepted; ICC with wrong type SHORT (3) ignored cleanly.
    for (ty, expect_some) in [(1u16, true), (7, true), (3, false)] {
        let icc_bytes = vec![0xABu8; 12];
        let count = if ty == 3 { 6 } else { 12 };
        let bytes = build_tiff_from_tags(false, false, &[vec![1, 2, 3, 4]], 0, true, |o, c| {
            vec![
                RawTag::u32s(256, &[2], false),
                RawTag::u32s(257, &[2], false),
                RawTag::u16s(258, &[8], false),
                RawTag::u16s(262, &[1], false),
                RawTag::offsets(273, o, false, false),
                RawTag::offsets(279, c, false, false),
                RawTag {
                    tag: 34675,
                    ty,
                    count,
                    bytes: icc_bytes.clone(),
                },
            ]
        });
        let dec = decode_tiff(&bytes, &budget).unwrap();
        assert_eq!(dec.spec.color.icc_profile.is_some(), expect_some);
    }

    // All 8 orientations + invalid 0/9 -> None.
    for code in 1u16..=8 {
        let orient = Orientation::from_exif(code).unwrap();
        let mut spec = ImageSpec::new(2, 2, PixelFormat::GRAY8).unwrap();
        spec.orientation = Some(orient);
        let enc = encode_tiff(&spec, &[1, 2, 3, 4]).unwrap();
        assert_eq!(
            decode_tiff(&enc, &budget).unwrap().spec.orientation,
            Some(orient)
        );
        let mut od = OracleDecoder::new(Cursor::new(&enc)).unwrap();
        assert_eq!(
            od.find_tag_unsigned::<u16>(Tag::Orientation).unwrap(),
            Some(code)
        );
    }
    for bad_o in [0u16, 9] {
        let bytes = build_tiff_from_tags(false, false, &[vec![1]], 0, true, |o, c| {
            vec![
                RawTag::u32s(256, &[1], false),
                RawTag::u32s(257, &[1], false),
                RawTag::u16s(258, &[8], false),
                RawTag::u16s(262, &[1], false),
                RawTag::offsets(273, o, false, false),
                RawTag::u16s(274, &[bad_o], false),
                RawTag::offsets(279, c, false, false),
            ]
        });
        assert_eq!(decode_tiff(&bytes, &budget).unwrap().spec.orientation, None);
    }

    // Rich EXIF + GPS + IFD0 tags (from both LE and BE source EXIF) across all 4 compressions.
    for exif_be in [false, true] {
        let exif = build_exif_with_gps(exif_be);
        for override_orient in [None, Some(Orientation::Rotate90)] {
            let mut spec = ImageSpec::new(4, 3, PixelFormat::RGBA8).unwrap();
            spec.exif = Some(Arc::from(exif.as_slice()));
            spec.orientation = override_orient;
            spec.color.alpha = AlphaMode::Premultiplied;
            let px: Vec<u8> = (0..48).collect();
            for comp in [
                TiffCompression::Uncompressed,
                TiffCompression::Lzw,
                TiffCompression::Deflate,
                TiffCompression::PackBits,
            ] {
                let enc =
                    encode_tiff_with_options(&spec, &px, TiffEncodeOptions { compression: comp })
                        .unwrap();
                assert_classic_ifd_sorted_and_aligned(&enc);
                let dec = decode_tiff(&enc, &budget).unwrap();
                assert_eq!(dec.data, px);
                assert_eq!(
                    dec.spec.orientation,
                    Some(override_orient.unwrap_or(Orientation::Rotate180))
                );
                let out_exif = dec.spec.exif.as_deref().expect("exif preserved");
                for needle in [
                    &b"DescTest\0"[..],
                    b"LibimgCam\0",
                    b"M11-Clean\0",
                    b"libimg-0.1\0",
                    b"Tester\0",
                    b"CC0\0",
                    b"0232",
                    b"2026:12:26 10:00:00\0",
                ] {
                    assert!(
                        out_exif.windows(needle.len()).any(|w| w == needle),
                        "missing {needle:?} (be={exif_be} {comp:?})"
                    );
                }
                let mut od = OracleDecoder::new(Cursor::new(&enc)).unwrap();
                assert!(
                    od.find_tag_unsigned::<u32>(Tag::ExifDirectory)
                        .unwrap()
                        .is_some()
                );
                assert!(
                    od.find_tag_unsigned::<u32>(Tag::GpsDirectory)
                        .unwrap()
                        .is_some()
                );
            }
        }
    }

    // 5-page heterogeneous multi-page round-trip + PageNumber check.
    let pages: Vec<DecodedImage> = (0..5u32)
        .map(|i| {
            let mut spec = ImageSpec::new(i + 1, 2, PixelFormat::RGB8).unwrap();
            spec.orientation = Orientation::from_exif((i + 1) as u16);
            DecodedImage::new(
                spec,
                DecodeCapabilities::default(),
                vec![(i * 40) as u8; ((i + 1) * 2 * 3) as usize],
            )
            .unwrap()
        })
        .collect();
    let mp = encode_tiff_pages_with_options(
        &pages,
        TiffEncodeOptions {
            compression: TiffCompression::Deflate,
        },
    )
    .unwrap();
    assert_classic_ifd_sorted_and_aligned(&mp);
    let dec_pages = decode_tiff_pages(&mp, &budget).unwrap();
    let dec_seq = decode_tiff_frames(&mp, &budget).unwrap();
    assert_eq!(dec_seq, decode_frames(&mp, &budget).unwrap());
    assert_eq!(dec_seq.loop_count, LoopCount::ONCE);
    assert_eq!(dec_pages.len(), 5);
    let mut od = OracleDecoder::new(Cursor::new(&mp)).unwrap();
    for (i, (d, orig)) in dec_pages.iter().zip(&pages).enumerate() {
        assert_eq!(d.data, orig.data);
        assert_eq!(d.spec.orientation, orig.spec.orientation);
        assert_eq!(
            od.find_tag_unsigned_vec::<u16>(Tag::Unknown(297)).unwrap(),
            Some(vec![i as u16, 5])
        );
        if i + 1 < 5 {
            od.next_image().unwrap();
        }
    }

    // ExtraSamples edge cases: 2-sample Gray without alpha ExtraSamples -> Unsupported;
    // RGBA with omitted or 0 ExtraSamples -> Straight.
    for es in [None, Some(0u16)] {
        let g2 = build_tiff_from_tags(false, false, &[vec![1, 2]], 0, true, |o, c| {
            let mut t = vec![
                RawTag::u32s(256, &[1], false),
                RawTag::u32s(257, &[1], false),
                RawTag::u16s(258, &[8, 8], false),
                RawTag::u16s(262, &[1], false),
                RawTag::offsets(273, o, false, false),
                RawTag::u16s(277, &[2], false),
                RawTag::offsets(279, c, false, false),
            ];
            if let Some(v) = es {
                t.push(RawTag::u16s(338, &[v], false));
            }
            t
        });
        assert!(matches!(
            decode_tiff(&g2, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        let rgba = build_tiff_from_tags(false, false, &[vec![1, 2, 3, 4]], 0, true, |o, c| {
            let mut t = vec![
                RawTag::u32s(256, &[1], false),
                RawTag::u32s(257, &[1], false),
                RawTag::u16s(258, &[8, 8, 8, 8], false),
                RawTag::u16s(262, &[2], false),
                RawTag::offsets(273, o, false, false),
                RawTag::u16s(277, &[4], false),
                RawTag::offsets(279, c, false, false),
            ];
            if let Some(v) = es {
                t.push(RawTag::u16s(338, &[v], false));
            }
            t
        });
        assert_eq!(
            decode_tiff(&rgba, &budget).unwrap().spec.color.alpha,
            AlphaMode::Straight
        );
    }

    // Unsorted IFD, reversed StripByteCounts before StripOffsets, duplicate tag (last wins),
    // single-element BitsPerSample & SampleFormat for spp=3, and padded uncompressed strip.
    let quirky = build_tiff_from_tags(
        false,
        false,
        &[vec![1, 2, 3, 0xEE, 0xFF], vec![4, 5, 6, 0xDD]],
        0,
        false,
        |o, c| {
            vec![
                RawTag::offsets(279, c, false, false), // placed before 273
                RawTag::offsets(273, o, false, false),
                RawTag::u16s(274, &[1], false),
                RawTag::u16s(274, &[6], false), // duplicate -> Rotate90 wins
                RawTag::u32s(257, &[2], false),
                RawTag::u32s(256, &[1], false),
                RawTag::u16s(258, &[8], false), // single element for spp=3
                RawTag::u16s(339, &[1], false), // single element for spp=3
                RawTag::u16s(262, &[2], false),
                RawTag::u16s(277, &[3], false),
                RawTag::u32s(278, &[1], false),
            ]
        },
    );
    let qdec = decode_tiff(&quirky, &budget).unwrap();
    assert_eq!(qdec.data, [1, 2, 3, 4, 5, 6]);
    assert_eq!(qdec.spec.orientation, Some(Orientation::Rotate90));

    // Public-API encode_frames_with_budget exact output-cap check.
    let img = DecodedImage::new(
        ImageSpec::new(8, 8, PixelFormat::GRAY8).unwrap(),
        DecodeCapabilities::default(),
        vec![7u8; 64],
    )
    .unwrap();
    let seq = ImageSequence::from_frames(vec![ImageFrame::new(img)]).unwrap();
    let full = encode_frames(&seq, CodecFormat::Tiff).unwrap();
    assert!(matches!(
        encode_frames_with_budget(
            &seq,
            CodecFormat::Tiff,
            &ResourceBudget {
                max_live_bytes: (full.len() - 1) as u64,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert_eq!(
        encode_frames_with_budget(
            &seq,
            CodecFormat::Tiff,
            &ResourceBudget {
                max_live_bytes: full.len() as u64,
                ..ResourceBudget::default()
            }
        )
        .unwrap(),
        full
    );
}

struct StrictSeekReader<'a> {
    inner: Cursor<&'a [u8]>,
    max_chunk: usize,
    eintr_every: usize,
    calls: usize,
}

impl Read for StrictSeekReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        if self.eintr_every > 0 && self.calls.is_multiple_of(self.eintr_every) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "injected EINTR"));
        }
        let cap = buf.len().min(self.max_chunk);
        self.inner.read(&mut buf[..cap])
    }
}

impl Seek for StrictSeekReader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        assert!(
            !matches!(pos, SeekFrom::End(_)),
            "TiffReader must never call SeekFrom::End"
        );
        self.inner.seek(pos)
    }
}

#[test]
fn tiff_e2e_streaming_and_corrupt_bombs() {
    let budget = ResourceBudget::default();

    // Streaming with 1-byte / 7-byte short reads, EINTR, no SeekFrom::End, and exact max_bytes_read.
    let spec = ImageSpec::new(11, 7, PixelFormat::RGB8).unwrap();
    let px: Vec<u8> = (0..11 * 7 * 3).map(|i| (i * 17) as u8).collect();
    for comp in [
        TiffCompression::Uncompressed,
        TiffCompression::Lzw,
        TiffCompression::Deflate,
        TiffCompression::PackBits,
    ] {
        let enc =
            encode_tiff_with_options(&spec, &px, TiffEncodeOptions { compression: comp }).unwrap();
        let exact_budget = ResourceBudget {
            max_bytes_read: enc.len() as u64,
            ..ResourceBudget::default()
        };
        for max_chunk in [1usize, 7] {
            let r = StrictSeekReader {
                inner: Cursor::new(&enc),
                max_chunk,
                eintr_every: 5,
                calls: 0,
            };
            let mut dec = open_seekable_stream_decoder(r, &exact_budget).unwrap();
            // Wrong row buffer length rejected.
            assert!(matches!(
                dec.read_next_row(&mut [0u8; 2]),
                Err(ImgError::MalformedContainer { .. })
            ));
            // Early finish rejected.
            assert!(matches!(
                dec.finish(),
                Err(ImgError::MalformedContainer { .. })
            ));
            let mut row = vec![0u8; dec.spec().row_bytes().unwrap()];
            let mut out = Vec::new();
            while dec.read_next_row(&mut row).unwrap() {
                out.extend_from_slice(&row);
            }
            dec.finish().unwrap();
            assert_eq!(out, px, "strict stream {comp:?} chunk={max_chunk}");
        }
        // max_bytes_read - 1 fails with BytesRead.
        let short_budget = ResourceBudget {
            max_bytes_read: (enc.len() - 1) as u64,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            open_seekable_stream_decoder(Cursor::new(&enc), &short_budget),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::BytesRead,
                ..
            })
        ));
    }

    // Trailing-IFD (> 64 KiB) streaming rejects max_ifd_entries, max_chunk_bytes, and tiled.
    let pad = PREFLIGHT_HEADER_WINDOW + 128;
    let trailing = build_tiff_from_tags(false, false, &[vec![9u8; 64]], pad, true, |o, c| {
        vec![
            RawTag::u32s(256, &[8], false),
            RawTag::u32s(257, &[8], false),
            RawTag::u16s(258, &[8], false),
            RawTag::u16s(262, &[1], false),
            RawTag::offsets(273, o, false, false),
            RawTag::offsets(279, c, false, false),
        ]
    });
    assert!(matches!(
        open_seekable_stream_decoder(
            Cursor::new(&trailing),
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
    let mut small_chunk_dec = open_seekable_stream_decoder(
        Cursor::new(&trailing),
        &ResourceBudget {
            max_chunk_bytes: 32,
            ..ResourceBudget::default()
        },
    )
    .unwrap();
    assert!(matches!(
        small_chunk_dec.read_next_row(&mut [0u8; 8]),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        })
    ));

    // Corrupt headers & IFD cycles.
    for bad in [
        vec![],
        vec![b'X', b'X', 42, 0, 8, 0, 0, 0],
        vec![b'I', b'I', 41, 0, 8, 0, 0, 0],
        vec![b'I', b'I', 44, 0, 8, 0, 0, 0],
        vec![b'I', b'I', 42, 0, 0, 0, 0, 0], // null first_ifd
        vec![b'I', b'I', 42, 0, 4, 0, 0, 0, 0, 0], // overlaps header
        vec![b'I', b'I', 43, 0, 4, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0], // bad offset_size
        vec![b'I', b'I', 43, 0, 8, 0, 1, 0, 16, 0, 0, 0, 0, 0, 0, 0], // bad reserved
        vec![b'I', b'I', 43, 0, 8, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0], // overlaps BigTIFF header
    ] {
        assert!(decode_tiff(&bad, &budget).is_err());
    }
    // Self-cycle classic & 2-node cycle BigTIFF.
    let mut cyc = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    cyc.extend_from_slice(&0u16.to_le_bytes());
    cyc.extend_from_slice(&8u32.to_le_bytes());
    assert!(matches!(
        decode_tiff(&cyc, &budget),
        Err(ImgError::CycleDetected { .. })
    ));
    let mut cyc_big = vec![b'I', b'I', 43, 0, 8, 0, 0, 0];
    cyc_big.extend_from_slice(&16u64.to_le_bytes());
    cyc_big.extend_from_slice(&0u64.to_le_bytes());
    cyc_big.extend_from_slice(&32u64.to_le_bytes());
    cyc_big.extend_from_slice(&0u64.to_le_bytes());
    cyc_big.extend_from_slice(&16u64.to_le_bytes());
    assert!(matches!(
        decode_tiff(&cyc_big, &budget),
        Err(ImgError::CycleDetected { .. })
    ));

    // Helper for 2x2 Gray8 tag-mutation error matrix.
    let base_tags = |o: &[u64], c: &[u64]| {
        vec![
            RawTag::u32s(256, &[2], false),
            RawTag::u32s(257, &[2], false),
            RawTag::u16s(258, &[8], false),
            RawTag::u16s(262, &[1], false),
            RawTag::offsets(273, o, false, false),
            RawTag::offsets(279, c, false, false),
        ]
    };
    // Missing each required tag.
    for drop_tag in [256u16, 257, 262, 273, 279] {
        let b = build_tiff_from_tags(false, false, &[vec![0; 4]], 0, true, |o, c| {
            base_tags(o, c)
                .into_iter()
                .filter(|t| t.tag != drop_tag)
                .collect()
        });
        assert!(
            matches!(
                decode_tiff(&b, &budget),
                Err(ImgError::MalformedContainer { .. })
            ),
            "drop {drop_tag}"
        );
    }
    // Malformed tag values.
    let malformed_overrides: Vec<(&str, Vec<RawTag>)> = vec![
        ("rps_0", vec![RawTag::u32s(278, &[0], false)]),
        ("spp_0", vec![RawTag::u16s(277, &[0], false)]),
        ("planar_3", vec![RawTag::u16s(284, &[3], false)]),
        ("empty_bps", vec![RawTag::u16s(258, &[], false)]),
        ("bps_cnt_mismatch", vec![RawTag::u16s(258, &[8, 8], false)]),
        ("sf_cnt_mismatch", vec![RawTag::u16s(339, &[1, 1], false)]),
        ("mixed_strip_tile", vec![RawTag::u32s(322, &[16], false)]),
        ("width_count_2", vec![RawTag::u16s(256, &[2, 2], false)]),
        (
            "width_ascii",
            vec![RawTag {
                tag: 256,
                ty: 2,
                count: 1,
                bytes: vec![2],
            }],
        ),
        ("long8_in_classic", vec![RawTag::u64s(256, &[2], false)]),
        ("short_strip_array", vec![RawTag::u32s(278, &[1], false)]),
        ("chunk_past_eof", vec![RawTag::u32s(279, &[9999], false)]),
    ];
    for (lbl, ov) in malformed_overrides {
        let b = build_tiff_from_tags(false, false, &[vec![0; 4]], 0, true, |o, c| {
            let mut t: Vec<RawTag> = base_tags(o, c)
                .into_iter()
                .filter(|x| !ov.iter().any(|y| y.tag == x.tag))
                .collect();
            t.extend(ov.clone());
            t
        });
        assert!(
            decode_tiff(&b, &budget).is_err(),
            "expected error for {lbl}"
        );
    }
    // Chunk offset + byte_count u64 overflow in BigTIFF.
    let ov_big = build_tiff_from_tags(false, true, &[vec![0; 4]], 0, true, |_, _| {
        vec![
            RawTag::u32s(256, &[2], false),
            RawTag::u32s(257, &[2], false),
            RawTag::u16s(258, &[8], false),
            RawTag::u16s(262, &[1], false),
            RawTag::u64s(273, &[u64::MAX - 1], false),
            RawTag::u64s(279, &[16], false),
        ]
    });
    assert!(matches!(
        decode_tiff(&ov_big, &budget),
        Err(ImgError::IntegerOverflow { .. })
    ));

    // Unsupported features.
    let unsupported_overrides: Vec<(&str, Vec<RawTag>)> = vec![
        ("comp_ccitt2", vec![RawTag::u16s(259, &[2], false)]),
        ("comp_jpeg7", vec![RawTag::u16s(259, &[7], false)]),
        ("comp_999", vec![RawTag::u16s(259, &[999], false)]),
        ("pred_0", vec![RawTag::u16s(317, &[0], false)]),
        ("pred_4", vec![RawTag::u16s(317, &[4], false)]),
        ("pred_3_on_8bit", vec![RawTag::u16s(317, &[3], false)]),
        (
            "pred_2_on_1bit",
            vec![
                RawTag::u16s(258, &[1], false),
                RawTag::u16s(317, &[2], false),
            ],
        ),
        ("photo_palette", vec![RawTag::u16s(262, &[3], false)]),
        ("photo_ycbcr", vec![RawTag::u16s(262, &[6], false)]),
        ("photo_cielab", vec![RawTag::u16s(262, &[8], false)]),
        (
            "non_uniform_bps",
            vec![
                RawTag::u16s(262, &[2], false),
                RawTag::u16s(277, &[3], false),
                RawTag::u16s(258, &[5, 6, 5], false),
            ],
        ),
        ("sf_void", vec![RawTag::u16s(339, &[4], false)]),
    ];
    for (lbl, ov) in unsupported_overrides {
        let b = build_tiff_from_tags(false, false, &[vec![0; 4]], 0, true, |o, c| {
            let mut t: Vec<RawTag> = base_tags(o, c)
                .into_iter()
                .filter(|x| !ov.iter().any(|y| y.tag == x.tag))
                .collect();
            t.extend(ov.clone());
            t
        });
        assert!(
            matches!(
                decode_tiff(&b, &budget),
                Err(ImgError::UnsupportedFeature { .. })
            ),
            "expected UnsupportedFeature for {lbl}"
        );
    }

    // Corrupt compressed payloads (LZW, Deflate, PackBits) for 2x2 Gray8 (4 bytes expected).
    let mut bad_adler = zlib_compress(&[1, 2, 3, 4]);
    *bad_adler.last_mut().unwrap() ^= 0xFF;
    let corrupt_payloads = [
        ("uncomp_short", 1u16, vec![1, 2, 3]),
        ("lzw_short", 5, lzw_msb_encode_custom(&[1, 2], 1, 4094, 0).0),
        (
            "lzw_over",
            5,
            lzw_msb_encode_custom(&[1, 2, 3, 4, 5], 1, 4094, 0).0,
        ),
        ("lzw_bad_code", 5, vec![0x80, 0x40, 0x80]), // clear(256), 258 (no prev)
        ("deflate_short", 8, zlib_compress(&[1, 2, 3])),
        ("deflate_over", 8, zlib_compress(&[1, 2, 3, 4, 5])),
        ("deflate_bad_adler", 8, bad_adler),
        ("deflate_bad_hdr", 8, vec![0x00, 0x00, 0x00]),
        ("pb_short", 32773, vec![0x01, 1, 2]),
        ("pb_over_lit", 32773, vec![0x04, 1, 2, 3, 4, 5]),
        ("pb_over_rep", 32773, vec![0xFC, 9]), // 5 repeats > 4
        ("pb_trunc_lit", 32773, vec![0x03, 1, 2]),
        ("pb_trunc_rep", 32773, vec![0xFE]),
    ];
    for (lbl, comp, payload) in corrupt_payloads {
        let b = build_tiff_from_tags(false, false, &[payload], 0, true, |o, c| {
            let mut t = base_tags(o, c);
            t.push(RawTag::u16s(259, &[comp], false));
            t
        });
        assert!(
            matches!(
                decode_tiff(&b, &budget),
                Err(ImgError::MalformedContainer { .. })
            ),
            "expected MalformedContainer for {lbl}"
        );
    }

    // 1x1 image with 65536x65536 tile bomb -> BudgetExceeded (never allocates 4 GiB).
    let tile_bomb = build_tiff_from_tags(false, false, &[vec![0x78, 0x9C]], 0, true, |o, c| {
        vec![
            RawTag::u32s(256, &[1], false),
            RawTag::u32s(257, &[1], false),
            RawTag::u16s(258, &[8], false),
            RawTag::u16s(259, &[8], false),
            RawTag::u16s(262, &[1], false),
            RawTag::u32s(322, &[65_536], false),
            RawTag::u32s(323, &[65_536], false),
            RawTag::offsets(324, o, false, false),
            RawTag::offsets(325, c, false, false),
        ]
    });
    assert!(matches!(
        decode_tiff(&tile_bomb, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        open_seekable_stream_decoder(Cursor::new(&tile_bomb), &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    // Zero tile dimension rejected.
    let zero_tile = build_tiff_from_tags(false, false, &[vec![0]], 0, true, |o, c| {
        vec![
            RawTag::u32s(256, &[1], false),
            RawTag::u32s(257, &[1], false),
            RawTag::u16s(258, &[8], false),
            RawTag::u16s(262, &[1], false),
            RawTag::u32s(322, &[0], false),
            RawTag::u32s(323, &[16], false),
            RawTag::offsets(324, o, false, false),
            RawTag::offsets(325, c, false, false),
        ]
    });
    assert!(matches!(
        decode_tiff(&zero_tile, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Every-prefix truncation sweep on a valid LZW TIFF.
    let sample = encode_tiff_with_options(
        &ImageSpec::new(8, 8, PixelFormat::RGBA8).unwrap(),
        &[0x55u8; 256],
        TiffEncodeOptions {
            compression: TiffCompression::Lzw,
        },
    )
    .unwrap();
    for cut in 0..sample.len() {
        assert!(decode_tiff(&sample[..cut], &budget).is_err(), "cut={cut}");
    }
}
