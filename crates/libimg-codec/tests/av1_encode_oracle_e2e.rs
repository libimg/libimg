#![cfg(feature = "avif")]
#![forbid(unsafe_code)]
//! Public-API end-to-end conformance and differential oracle tests for the
//! clean-room in-house AV1 OBU bitstream encoder and ISOBMFF still/animated
//! AVIF muxer.
//!
//! Every encoded bitstream is validated through `fabric_av1` (direct `av1C` +
//! OBU decode) and/or `libimg_codec::decode_avif`, and cross-checked against
//! `ravif` (`[dev-dependencies]`) as a black-box E2E quality/interop oracle.

use std::sync::Arc;

use libimg_codec::{
    AvifBitDepth, AvifEncodeOptions, CodecFormat, DecodedImage, FrameBlend, FrameDisposal, GainMap,
    GainMapImageFormat, GainMapKind, ImageFrame, ImageSequence, LoopCount, decode_avif,
    decode_avif_frames, encode_avif, encode_avif_frames, encode_avif_frames_with_options,
    encode_avif_with_budget, encode_avif_with_gain_map, encode_avif_with_options, encode_format,
    encode_frames, encode_frames_with_budget,
};
use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, Cicp, DecodeCapabilities, ImageSpec, ImgError, Orientation,
    PixelFormat, Primaries, ResourceBudget, SampleType, TransferFn,
};

// ---------------------------------------------------------------------------
// Minimal test-only ISOBMFF & OBU inspector
// ---------------------------------------------------------------------------

struct BoxView<'a> {
    fourcc: [u8; 4],
    payload: &'a [u8],
}

fn iter_boxes(mut buf: &[u8]) -> Vec<BoxView<'_>> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        assert!(buf.len() >= 8, "truncated ISOBMFF box header");
        let size32 = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let fourcc = [buf[4], buf[5], buf[6], buf[7]];
        let (hdr, size) = if size32 == 1 {
            assert!(buf.len() >= 16, "truncated 64-bit ISOBMFF box header");
            (
                16usize,
                usize::try_from(u64::from_be_bytes(buf[8..16].try_into().unwrap())).unwrap(),
            )
        } else {
            (8usize, size32 as usize)
        };
        assert!(
            size >= hdr && size <= buf.len(),
            "invalid box {:?} size {size} (hdr {hdr}, rem {})",
            std::str::from_utf8(&fourcc),
            buf.len()
        );
        out.push(BoxView {
            fourcc,
            payload: &buf[hdr..size],
        });
        buf = &buf[size..];
    }
    out
}

fn find_box<'a>(boxes: &[BoxView<'a>], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    boxes
        .iter()
        .find(|b| &b.fourcc == fourcc)
        .map(|b| b.payload)
}

struct ParsedItem {
    id: u16,
    item_type: [u8; 4],
    offset: usize,
    length: usize,
    props: Vec<(bool, usize)>,
}

struct ParsedStill<'a> {
    major_brand: [u8; 4],
    compat_brands: Vec<[u8; 4]>,
    primary_id: u16,
    items: Vec<ParsedItem>,
    ipco: Vec<BoxView<'a>>,
    irefs: Vec<([u8; 4], u16, Vec<u16>)>,
    mdat_start: usize,
    mdat_end: usize,
}

fn parse_still(bytes: &[u8]) -> ParsedStill<'_> {
    let top = iter_boxes(bytes);
    let ftyp = find_box(&top, b"ftyp").expect("ftyp box");
    assert!(ftyp.len() >= 8 && ftyp.len().is_multiple_of(4));
    let major_brand: [u8; 4] = ftyp[0..4].try_into().unwrap();
    let compat_brands = ftyp[8..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();

    let mut pos = 0usize;
    let mut mdat_range = None;
    while pos < bytes.len() {
        let size32 = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap());
        let fourcc = &bytes[pos + 4..pos + 8];
        let (hdr, size) = if size32 == 1 {
            (
                16usize,
                usize::try_from(u64::from_be_bytes(
                    bytes[pos + 8..pos + 16].try_into().unwrap(),
                ))
                .unwrap(),
            )
        } else {
            (8usize, size32 as usize)
        };
        if fourcc == b"mdat" {
            mdat_range = Some((pos + hdr, pos + size));
        }
        pos += size;
    }
    let (mdat_start, mdat_end) = mdat_range.expect("mdat box");

    let meta = find_box(&top, b"meta").expect("meta box");
    assert_eq!(&meta[0..4], &[0, 0, 0, 0], "meta FullBox v0");
    let mboxes = iter_boxes(&meta[4..]);
    assert_eq!(&mboxes[0].fourcc, b"hdlr", "hdlr must be first in meta");
    assert_eq!(&mboxes[0].payload[8..12], b"pict");

    let pitm = find_box(&mboxes, b"pitm").expect("pitm");
    let primary_id = u16::from_be_bytes([pitm[4], pitm[5]]);

    let iinf = find_box(&mboxes, b"iinf").expect("iinf");
    let entry_count = u16::from_be_bytes([iinf[4], iinf[5]]) as usize;
    let infes = iter_boxes(&iinf[6..]);
    assert_eq!(infes.len(), entry_count);
    let mut items: Vec<ParsedItem> = infes
        .iter()
        .map(|b| {
            assert_eq!(&b.fourcc, b"infe");
            assert_eq!(b.payload[0], 2);
            ParsedItem {
                id: u16::from_be_bytes([b.payload[4], b.payload[5]]),
                item_type: b.payload[8..12].try_into().unwrap(),
                offset: 0,
                length: 0,
                props: Vec::new(),
            }
        })
        .collect();

    let mut irefs = Vec::new();
    if let Some(iref) = find_box(&mboxes, b"iref") {
        for rb in iter_boxes(&iref[4..]) {
            let from = u16::from_be_bytes([rb.payload[0], rb.payload[1]]);
            let cnt = u16::from_be_bytes([rb.payload[2], rb.payload[3]]) as usize;
            let to = (0..cnt)
                .map(|i| u16::from_be_bytes([rb.payload[4 + 2 * i], rb.payload[5 + 2 * i]]))
                .collect();
            irefs.push((rb.fourcc, from, to));
        }
    }

    let iprp = find_box(&mboxes, b"iprp").expect("iprp");
    let pboxes = iter_boxes(iprp);
    let ipco = iter_boxes(find_box(&pboxes, b"ipco").expect("ipco"));
    let ipma = find_box(&pboxes, b"ipma").expect("ipma");
    assert_eq!(ipma[0], 0);
    let wide = (ipma[3] & 1) != 0;
    let ipma_cnt = u32::from_be_bytes(ipma[4..8].try_into().unwrap()) as usize;
    let mut cur = 8usize;
    for _ in 0..ipma_cnt {
        let id = u16::from_be_bytes([ipma[cur], ipma[cur + 1]]);
        let acnt = ipma[cur + 2] as usize;
        cur += 3;
        let mut props = Vec::with_capacity(acnt);
        for _ in 0..acnt {
            if wide {
                let v = u16::from_be_bytes([ipma[cur], ipma[cur + 1]]);
                cur += 2;
                props.push(((v & 0x8000) != 0, (v & 0x7fff) as usize));
            } else {
                let v = ipma[cur];
                cur += 1;
                props.push(((v & 0x80) != 0, (v & 0x7f) as usize));
            }
        }
        let item = items.iter_mut().find(|it| it.id == id).expect("ipma item");
        item.props = props;
    }

    let iloc = find_box(&mboxes, b"iloc").expect("iloc");
    assert_eq!(iloc[0], 0);
    let off_sz = (iloc[4] >> 4) as usize;
    let len_sz = (iloc[4] & 0x0f) as usize;
    let base_sz = (iloc[5] >> 4) as usize;
    assert_eq!(base_sz, 0);
    let icnt = u16::from_be_bytes([iloc[6], iloc[7]]) as usize;
    let mut cur = 8usize;
    for _ in 0..icnt {
        let id = u16::from_be_bytes([iloc[cur], iloc[cur + 1]]);
        let ecnt = u16::from_be_bytes([iloc[cur + 4], iloc[cur + 5]]);
        assert_eq!(ecnt, 1);
        cur += 6;
        let read_n = |s: &[u8]| -> usize {
            let mut v = 0u64;
            for &b in s {
                v = (v << 8) | u64::from(b);
            }
            usize::try_from(v).unwrap()
        };
        let off = read_n(&iloc[cur..cur + off_sz]);
        cur += off_sz;
        let len = read_n(&iloc[cur..cur + len_sz]);
        cur += len_sz;
        let item = items.iter_mut().find(|it| it.id == id).expect("iloc item");
        item.offset = off;
        item.length = len;
    }

    ParsedStill {
        major_brand,
        compat_brands,
        primary_id,
        items,
        ipco,
        irefs,
        mdat_start,
        mdat_end,
    }
}

fn parse_obus(mut buf: &[u8]) -> Vec<(u8, &[u8])> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let hdr = buf[0];
        assert_eq!(hdr & 0x80, 0, "obu_forbidden_bit");
        let obu_type = (hdr >> 3) & 0x0f;
        let ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        assert_eq!(hdr & 0x01, 0, "obu_reserved_1bit");
        assert!(!ext && has_size, "expected obu_has_size_field=1, ext=0");
        buf = &buf[1..];
        let mut size = 0usize;
        let mut shift = 0;
        loop {
            let b = buf[0];
            buf = &buf[1..];
            size |= usize::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
            assert!(shift < 56);
        }
        assert!(size <= buf.len(), "truncated OBU payload");
        out.push((obu_type, &buf[..size]));
        buf = &buf[size..];
    }
    out
}

fn decode_item_with_fabric<'a>(
    bytes: &'a [u8],
    parsed: &ParsedStill<'a>,
    item_id: u16,
) -> (fabric_av1::Picture, &'a [u8], &'a [u8]) {
    let item = parsed
        .items
        .iter()
        .find(|it| it.id == item_id)
        .expect("item");
    let av1c = item
        .props
        .iter()
        .find_map(|&(_, idx)| {
            let b = &parsed.ipco[idx - 1];
            (&b.fourcc == b"av1C").then_some(b.payload)
        })
        .expect("av1C property");
    assert_eq!(av1c[0], 0x81, "av1C marker=1 version=1");
    let obu = &bytes[item.offset..item.offset + item.length];
    let obus = parse_obus(obu);
    let types: Vec<u8> = obus.iter().map(|&(t, _)| t).collect();
    assert_eq!(
        types,
        vec![2, 1, 6],
        "expected OBU_TEMPORAL_DELIMITER + OBU_SEQUENCE_HEADER + OBU_FRAME"
    );
    assert!(obus[0].1.is_empty(), "empty TD payload");
    let mut dec = fabric_av1::Decoder::from_av1c(av1c).expect("fabric_av1 from_av1c");
    let mut pics = dec.decode(obu).expect("fabric_av1 decode");
    assert_eq!(pics.len(), 1, "expected exactly 1 decoded picture");
    let pic = pics.pop().unwrap();
    (pic, av1c, obu)
}

// ---------------------------------------------------------------------------
// Synthetic image generators & metrics
// ---------------------------------------------------------------------------

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn make_scene_rgb8(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (mut r, mut g, mut b) = if x < w / 2 && y < h / 2 {
                // Smooth diagonal gradient.
                (
                    (x * 255 / w.max(1)) as u8,
                    (y * 255 / h.max(1)) as u8,
                    (((x + y) * 180) / (w + h).max(1) + 40) as u8,
                )
            } else if x >= w / 2 && y < h / 2 {
                // Correlated RGB ramp (exercises CfL and V/H/SMOOTH/PAETH).
                let t = ((x * 7 + y * 3) % 192) as u8;
                (t.saturating_add(30), t, (t / 2).saturating_add(15))
            } else if x < w / 2 {
                // Sharp rectangular blocks & stripes.
                if ((x / 8) + (y / 8)) % 2 == 0 {
                    (220, 60, 40)
                } else {
                    (35, 140, 210)
                }
            } else {
                // Gentle sinusoidal-like waves + crisp edge.
                let fx = (x as f64 * 0.23).sin();
                let fy = (y as f64 * 0.19).cos();
                (
                    (128.0 + 90.0 * fx).round() as u8,
                    (128.0 + 85.0 * fy).round() as u8,
                    (128.0 + 70.0 * (fx * fy)).round() as u8,
                )
            };
            if w >= 32 && h >= 32 && x >= w / 4 && x < w / 4 + 8 && y >= h / 4 && y < h / 4 + 8 {
                r = 250;
                g = 245;
                b = 20;
            }
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sse = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = i64::from(x) - i64::from(y);
        sse += (d * d) as u64;
    }
    if sse == 0 {
        return f64::INFINITY;
    }
    let mse = sse as f64 / a.len() as f64;
    10.0 * (255.0 * 255.0 / mse).log10()
}

fn psnr_u10(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sse = 0u64;
    let n = a.len() / 2;
    for (ca, cb) in a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0.iter()) {
        let x = i64::from(u16::from_le_bytes([ca[0], ca[1]]));
        let y = i64::from(u16::from_le_bytes([cb[0], cb[1]]));
        let d = x - y;
        sse += (d * d) as u64;
    }
    if sse == 0 {
        return f64::INFINITY;
    }
    let mse = sse as f64 / n as f64;
    10.0 * (1023.0 * 1023.0 / mse).log10()
}

fn make_spec(w: u32, h: u32, layout: ChannelLayout, sample: SampleType, bd: BitDepth) -> ImageSpec {
    let fmt = PixelFormat::new(layout, sample, bd, false).unwrap();
    let mut spec = ImageSpec::new(w.max(1), h.max(1), fmt).unwrap();
    spec.width = w;
    spec.height = h;
    spec
}

const fn mk_cicp(cp: u8, tc: u8, mc: u8, full_range: bool) -> Cicp {
    Cicp {
        color_primaries: cp,
        transfer_characteristics: tc,
        matrix_coefficients: mc,
        full_range,
    }
}

fn build_iso_21496_payload(multichannel: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.push(if multichannel { 0xc0 } else { 0x40 });
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&2500u32.to_be_bytes());
    out.extend_from_slice(&1000u32.to_be_bytes());
    let n = if multichannel { 3i32 } else { 1i32 };
    for c in 0..n {
        out.extend_from_slice(&(-10 * c).to_be_bytes());
        out.extend_from_slice(&100u32.to_be_bytes());
        out.extend_from_slice(&(200 + 50 * c).to_be_bytes());
        out.extend_from_slice(&100u32.to_be_bytes());
        out.extend_from_slice(&100u32.to_be_bytes());
        out.extend_from_slice(&100u32.to_be_bytes());
        out.extend_from_slice(&1i32.to_be_bytes());
        out.extend_from_slice(&64u32.to_be_bytes());
        out.extend_from_slice(&1i32.to_be_bytes());
        out.extend_from_slice(&64u32.to_be_bytes());
    }
    out
}

fn decode_default(bytes: &[u8]) -> DecodedImage {
    decode_avif(bytes, &ResourceBudget::default()).expect("decode_avif")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn e2e_odd_tiny_and_boundary_dimensions() {
    let dims = [
        (1, 1),
        (2, 2),
        (3, 5),
        (5, 3),
        (7, 9),
        (8, 8),
        (9, 15),
        (16, 16),
        (17, 31),
        (31, 17),
        (32, 32),
        (33, 49),
        (63, 65),
        (65, 63),
        (64, 64),
        (128, 96),
        (130, 131),
    ];

    for (w, h) in dims {
        let rgb = make_scene_rgb8(w, h);
        let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);

        // Lossless q=100 (Profile 1, 4:4:4, MC_IDENTITY, WHT) must be bit-exact.
        let ll = encode_avif_with_options(
            &spec,
            &rgb,
            AvifEncodeOptions {
                quality: 100.0,
                speed: 8,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("lossless {w}x{h}: {e}"));
        let parsed = parse_still(&ll);
        let (pic, av1c, _) = decode_item_with_fabric(&ll, &parsed, parsed.primary_id);
        assert_eq!((pic.width as u32, pic.height as u32), (w, h));
        assert_eq!(pic.bit_depth, 8);
        assert!(!pic.monochrome && !pic.subsampling_x && !pic.subsampling_y);
        assert_eq!(pic.matrix_coefficients, 0);
        assert!(pic.full_range);
        assert_eq!(av1c[1] >> 5, 1, "Profile 1 for 4:4:4");
        let dec = decode_default(&ll);
        assert_eq!((dec.spec.width, dec.spec.height), (w, h));
        assert_eq!(dec.data, rgb, "lossless mismatch at {w}x{h}");

        // Lossy q=80 (Profile 0, 4:2:0) and q=92 (Profile 1, 4:4:4).
        for (q, expect_ss, expect_prof, speed) in [(80.0, true, 0u8, 6u8), (92.0, false, 1u8, 4u8)]
        {
            let avif = encode_avif_with_options(
                &spec,
                &rgb,
                AvifEncodeOptions {
                    quality: q,
                    speed,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("lossy q={q} {w}x{h}: {e}"));
            let parsed = parse_still(&avif);
            let (pic, av1c, _) = decode_item_with_fabric(&avif, &parsed, parsed.primary_id);
            assert_eq!((pic.width as u32, pic.height as u32), (w, h));
            assert_eq!(
                (pic.subsampling_x, pic.subsampling_y),
                (expect_ss, expect_ss)
            );
            assert_eq!(av1c[1] >> 5, expect_prof);
            assert!(pic.full_range);
            let dec = decode_default(&avif);
            assert_eq!((dec.spec.width, dec.spec.height), (w, h));
            let p = psnr_u8(&rgb, &dec.data);
            let min_psnr = if !expect_ss {
                32.0
            } else if w < 16 || h < 16 {
                // 4:2:0 averages 4 distinct scene quadrants inside tiny 2x2 blocks.
                14.0
            } else {
                22.0
            };
            assert!(
                p >= min_psnr,
                "low PSNR {p:.2} dB at {w}x{h} q={q} speed={speed}"
            );
        }

        // Monochrome Gray 4:0:0 (Profile 0, mono_chrome=1).
        let gray: Vec<u8> = rgb.as_chunks::<3>().0.iter().map(|c| c[1]).collect();
        let gspec = make_spec(w, h, ChannelLayout::Gray, SampleType::U8, BitDepth::B8);
        let gavif = encode_avif_with_options(
            &gspec,
            &gray,
            AvifEncodeOptions {
                quality: 85.0,
                speed: 8,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("gray {w}x{h}: {e}"));
        let gparsed = parse_still(&gavif);
        let (gpic, gav1c, _) = decode_item_with_fabric(&gavif, &gparsed, gparsed.primary_id);
        assert_eq!((gpic.width as u32, gpic.height as u32), (w, h));
        assert!(gpic.monochrome && gpic.subsampling_x && gpic.subsampling_y);
        assert_eq!(gav1c[1] >> 5, 0);
        assert_ne!(gav1c[2] & 0x10, 0, "av1C monochrome bit");
        let gdec = decode_default(&gavif);
        let gdec_y: Vec<u8> = gdec.data.as_chunks::<3>().0.iter().map(|c| c[0]).collect();
        assert!(psnr_u8(&gray, &gdec_y) >= 28.0, "gray PSNR at {w}x{h}");
    }
}

#[test]
fn e2e_multi_tile_wide_frame_and_flat_64x64_skip() {
    // Width 4160 > MAX_TILE_WIDTH (4096) forces 2 uniform AV1 tile columns and
    // explicit tile_size_minus_1 framing in tile_group_obu.
    let (w, h) = (4160u32, 16u32);
    let rgb = make_scene_rgb8(w, h);
    let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
    let wide_budget = ResourceBudget {
        max_decompressed_ratio: 4096,
        ..Default::default()
    };

    let ll = encode_avif_with_options(
        &spec,
        &rgb,
        AvifEncodeOptions {
            quality: 100.0,
            speed: 10,
            ..Default::default()
        },
    )
    .expect("4160x16 lossless");
    let parsed = parse_still(&ll);
    let (pic, av1c, _) = decode_item_with_fabric(&ll, &parsed, parsed.primary_id);
    assert_eq!((pic.width, pic.height), (4160, 16));
    assert_eq!(av1c[1] & 0x1f, 4, "level 3.0 covers 4160x16 (max_h=4352)");
    let dec = decode_avif(&ll, &wide_budget).expect("decode 4160x16 lossless");
    assert_eq!(dec.data, rgb);

    let lossy = encode_avif_with_options(
        &spec,
        &rgb,
        AvifEncodeOptions {
            quality: 80.0,
            speed: 8,
            ..Default::default()
        },
    )
    .expect("4160x16 lossy");
    let dec_lossy = decode_avif(&lossy, &wide_budget).expect("decode 4160x16 lossy");
    assert_eq!((dec_lossy.spec.width, dec_lossy.spec.height), (w, h));
    assert!(psnr_u8(&rgb, &dec_lossy.data) >= 28.0);

    // Solid 256x192 exercises BLOCK_64X64 flat DC_PRED skip across 8/10-bit and
    // 4:0:0 / 4:2:0 / 4:4:4.
    let (sw, sh) = (256u32, 192u32);
    let solid_rgb: Vec<u8> = [73u8, 181, 219]
        .into_iter()
        .cycle()
        .take((sw * sh * 3) as usize)
        .collect();
    let sspec = make_spec(sw, sh, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
    let solid_ll = encode_avif_with_options(
        &sspec,
        &solid_rgb,
        AvifEncodeOptions {
            quality: 100.0,
            speed: 8,
            ..Default::default()
        },
    )
    .expect("solid 256x192 lossless");
    assert!(
        solid_ll.len() < 1024,
        "solid 256x192 lossless should compress cleanly, got {} bytes",
        solid_ll.len()
    );
    let dec_s = decode_avif(&solid_ll, &wide_budget).expect("decode solid lossless");
    assert_eq!(dec_s.data, solid_rgb);

    let solid_420 = encode_avif_with_options(
        &sspec,
        &solid_rgb,
        AvifEncodeOptions {
            quality: 80.0,
            speed: 8,
            ..Default::default()
        },
    )
    .expect("solid 256x192 4:2:0");
    assert!(solid_420.len() < 1024, "got {} bytes", solid_420.len());
    let dec_s420 = decode_avif(&solid_420, &wide_budget).expect("decode solid 4:2:0");
    assert!(psnr_u8(&solid_rgb, &dec_s420.data) >= 40.0);

    // 10-bit solid Gray 4:0:0.
    let solid_g10: Vec<u8> = 777u16
        .to_le_bytes()
        .into_iter()
        .cycle()
        .take((sw * sh * 2) as usize)
        .collect();
    let g10_spec = make_spec(sw, sh, ChannelLayout::Gray, SampleType::U16, BitDepth::B10);
    let g10_avif = encode_avif_with_options(
        &g10_spec,
        &solid_g10,
        AvifEncodeOptions {
            quality: 100.0,
            bit_depth: AvifBitDepth::Ten,
            speed: 8,
            ..Default::default()
        },
    )
    .expect("solid 10-bit gray");
    assert!(g10_avif.len() < 1024, "got {} bytes", g10_avif.len());
    let dec_g10 = decode_avif(&g10_avif, &wide_budget).expect("decode solid 10-bit gray");
    for px in dec_g10.data.as_chunks::<2>().0.iter() {
        assert_eq!(u16::from_le_bytes([px[0], px[1]]), 777);
    }
}

#[test]
fn e2e_layouts_bit_depths_and_alpha_modes() {
    let (w, h) = (25u32, 19u32);

    // Fully opaque RGBA omits the auxiliary alpha item.
    let mut opaque_rgba = Vec::with_capacity((w * h * 4) as usize);
    for c in make_scene_rgb8(w, h).as_chunks::<3>().0.iter() {
        opaque_rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
    }
    let rgba_spec = make_spec(w, h, ChannelLayout::Rgba, SampleType::U8, BitDepth::B8);
    let opaque_avif = encode_avif_with_options(
        &rgba_spec,
        &opaque_rgba,
        AvifEncodeOptions {
            quality: 100.0,
            alpha_quality: 100.0,
            speed: 8,
            ..Default::default()
        },
    )
    .expect("opaque rgba");
    let op = parse_still(&opaque_avif);
    assert_eq!(op.items.len(), 1, "opaque RGBA must omit aux alpha item");
    assert!(op.ipco.iter().all(|b| &b.fourcc != b"auxC"));
    let dec_op = decode_default(&opaque_avif);
    assert_eq!(dec_op.spec.format.layout, ChannelLayout::Rgb);
    assert_eq!(dec_op.spec.color.alpha, AlphaMode::Opaque);

    // Translucent RGBA (straight & premultiplied) emits 4:0:0 full-range alpha
    // with auxC URN and no colr property on the alpha item (AVIF v1.1.0 §4).
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let a = match (x + y) % 5 {
                0 => 0u8,
                1 => 1,
                2 => 127,
                3 => 254,
                _ => 255,
            };
            rgba.extend_from_slice(&[
                ((x * 10) as u8).min(a),
                ((y * 12) as u8).min(a),
                (((x + y) * 5) as u8).min(a),
                a,
            ]);
        }
    }
    for (alpha_mode, expect_prem) in [
        (AlphaMode::Straight, false),
        (AlphaMode::Premultiplied, true),
    ] {
        let mut spec = rgba_spec.clone();
        spec.color.alpha = alpha_mode;
        let avif = encode_avif_with_options(
            &spec,
            &rgba,
            AvifEncodeOptions {
                quality: 100.0,
                alpha_quality: 100.0,
                speed: 8,
                ..Default::default()
            },
        )
        .expect("rgba encode");
        let parsed = parse_still(&avif);
        assert_eq!(parsed.items.len(), 2);
        let (apic, aav1c, _) = decode_item_with_fabric(&avif, &parsed, 2);
        assert!(apic.monochrome && apic.full_range);
        assert_eq!(aav1c[1] >> 5, 0);
        let alpha_item = parsed.items.iter().find(|it| it.id == 2).unwrap();
        let alpha_fourccs: Vec<[u8; 4]> = alpha_item
            .props
            .iter()
            .map(|&(_, idx)| parsed.ipco[idx - 1].fourcc)
            .collect();
        assert!(alpha_fourccs.contains(b"auxC"));
        assert!(!alpha_fourccs.contains(b"colr"));
        let auxc = alpha_item
            .props
            .iter()
            .find_map(|&(_, idx)| {
                let b = &parsed.ipco[idx - 1];
                (&b.fourcc == b"auxC").then_some(b.payload)
            })
            .unwrap();
        assert_eq!(&auxc[4..], b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0");
        assert!(
            parsed
                .irefs
                .iter()
                .any(|(t, from, to)| t == b"auxl" && *from == 2 && to == &[1])
        );
        assert_eq!(
            parsed
                .irefs
                .iter()
                .any(|(t, from, to)| t == b"prem" && *from == 1 && to == &[2]),
            expect_prem
        );
        let dec = decode_default(&avif);
        assert_eq!(dec.spec.color.alpha, alpha_mode);
        assert_eq!(dec.data, rgba);
    }

    // Straight-alpha 4:2:0 lossy: transparent pixels carrying bright magenta
    // garbage must not bleed into adjacent opaque green pixels in the same 2x2.
    let mut bleed = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16 {
        for x in 0..16 {
            if x % 2 == 0 && y % 2 == 0 {
                bleed.extend_from_slice(&[20, 220, 40, 255]);
            } else {
                bleed.extend_from_slice(&[255, 0, 255, 0]);
            }
        }
    }
    let bleed_spec = make_spec(16, 16, ChannelLayout::Rgba, SampleType::U8, BitDepth::B8);
    let bleed_avif = encode_avif_with_options(
        &bleed_spec,
        &bleed,
        AvifEncodeOptions {
            quality: 85.0,
            alpha_quality: 100.0,
            speed: 8,
            ..Default::default()
        },
    )
    .expect("bleed rgba");
    let dec_bleed = decode_default(&bleed_avif);
    for y in (0..16).step_by(2) {
        for x in (0..16).step_by(2) {
            let i = (y * 16 + x) * 4;
            assert!(
                dec_bleed.data[i + 1] > 180 && dec_bleed.data[i] < 60 && dec_bleed.data[i + 2] < 80,
                "chroma bleed at ({x},{y}): {:?}",
                &dec_bleed.data[i..i + 4]
            );
            assert_eq!(dec_bleed.data[i + 3], 255);
        }
    }

    // GrayAlpha 8-bit & 10-bit (B10), plus U16 B12/B16 -> 10-bit and U16 -> 8-bit.
    let mut ga8 = Vec::with_capacity((w * h * 2) as usize);
    let mut ga10 = Vec::with_capacity((w * h * 4) as usize);
    for i in 0..(w * h) {
        let g8 = ((i * 13) % 256) as u8;
        let a8 = ((i * 7) % 255) as u8;
        ga8.extend_from_slice(&[g8, a8]);
        let g10 = ((i * 37) % 1024) as u16;
        let a10 = ((i * 29) % 1023) as u16;
        ga10.extend_from_slice(&g10.to_le_bytes());
        ga10.extend_from_slice(&a10.to_le_bytes());
    }
    let ga8_dec = decode_default(
        &encode_avif_with_options(
            &make_spec(w, h, ChannelLayout::GrayAlpha, SampleType::U8, BitDepth::B8),
            &ga8,
            AvifEncodeOptions {
                quality: 100.0,
                alpha_quality: 100.0,
                speed: 8,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    for (src, dst) in ga8
        .as_chunks::<2>()
        .0
        .iter()
        .zip(ga8_dec.data.as_chunks::<4>().0.iter())
    {
        assert_eq!(dst, &[src[0], src[0], src[0], src[1]]);
    }

    let ga10_dec = decode_default(
        &encode_avif_with_options(
            &make_spec(
                w,
                h,
                ChannelLayout::GrayAlpha,
                SampleType::U16,
                BitDepth::B10,
            ),
            &ga10,
            AvifEncodeOptions {
                quality: 100.0,
                alpha_quality: 100.0,
                bit_depth: AvifBitDepth::Ten,
                speed: 8,
            },
        )
        .unwrap(),
    );
    assert_eq!(ga10_dec.spec.format.bit_depth, BitDepth::B10);
    for (src, dst) in ga10
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ga10_dec.data.as_chunks::<8>().0.iter())
    {
        assert_eq!(&dst[0..2], &src[0..2]);
        assert_eq!(&dst[2..4], &src[0..2]);
        assert_eq!(&dst[4..6], &src[0..2]);
        assert_eq!(&dst[6..8], &src[2..4]);
    }

    for (src_bd, src_max) in [(BitDepth::B12, 4095u32), (BitDepth::B16, 65535u32)] {
        let mut buf = Vec::new();
        let mut expected10 = Vec::new();
        for i in 0..(8 * 8 * 3) {
            let v = (i * src_max) / (8 * 8 * 3 - 1);
            buf.extend_from_slice(&(v as u16).to_le_bytes());
            let s10 = ((v * 1023 + src_max / 2) / src_max) as u16;
            expected10.extend_from_slice(&s10.to_le_bytes());
        }
        let spec = make_spec(8, 8, ChannelLayout::Rgb, SampleType::U16, src_bd);
        let dec10 = decode_default(
            &encode_avif_with_options(
                &spec,
                &buf,
                AvifEncodeOptions {
                    quality: 100.0,
                    bit_depth: AvifBitDepth::Ten,
                    speed: 8,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        assert_eq!(dec10.data, expected10);
        let dec8 = decode_default(
            &encode_avif_with_options(
                &spec,
                &buf,
                AvifEncodeOptions {
                    quality: 100.0,
                    bit_depth: AvifBitDepth::Eight,
                    speed: 8,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        assert_eq!(dec8.spec.format.sample_type, SampleType::U8);
        assert_eq!(dec8.data[0], 0);
        assert_eq!(*dec8.data.last().unwrap(), 255);
    }
}

#[test]
fn e2e_lossless_wht_bit_exact_and_extreme_amplitudes() {
    let (w, h) = (48u32, 40u32);
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;

    // 8-bit patterns: checkerboard, stripes, impulses, random noise.
    let mut patterns8 = Vec::new();
    let mut checker8 = Vec::new();
    let mut stripes8 = Vec::new();
    let mut noise8 = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let c = if (x + y) % 2 == 0 { 0u8 } else { 255u8 };
            checker8.extend_from_slice(&[c, 255 - c, c]);
            stripes8.extend_from_slice(&[
                if x % 3 == 0 { 255 } else { 0 },
                if y % 2 == 0 { 255 } else { 0 },
                if (x + y) % 4 == 0 { 255 } else { 0 },
            ]);
            let r = xorshift64(&mut rng);
            noise8.extend_from_slice(&[r as u8, (r >> 8) as u8, (r >> 16) as u8]);
        }
    }
    patterns8.push(("checker8", checker8));
    patterns8.push(("stripes8", stripes8));
    patterns8.push(("noise8", noise8));

    let spec8 = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
    for (name, data) in &patterns8 {
        let ll = encode_avif_with_options(
            &spec8,
            data,
            AvifEncodeOptions {
                quality: 100.0,
                speed: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let dec = decode_default(&ll);
        assert_eq!(&dec.data, data, "lossless 8-bit {name}");

        // Lossy at speed=1 exercises all 5 TX_SET_INTRA_2 transforms (DCT/ADST/IDTX),
        // all 7 intra modes, CfL, and extreme Exp-Golomb coefficient tails.
        for q in [1.0, 10.0, 50.0, 85.0, 95.0, 99.0] {
            let avif = encode_avif_with_options(
                &spec8,
                data,
                AvifEncodeOptions {
                    quality: q,
                    speed: 1,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{name} q={q}: {e}"));
            let parsed = parse_still(&avif);
            let (pic, _, _) = decode_item_with_fabric(&avif, &parsed, parsed.primary_id);
            assert_eq!((pic.width as u32, pic.height as u32), (w, h));
            let dec = decode_default(&avif);
            if q >= 99.0 {
                assert!(
                    psnr_u8(data, &dec.data) >= 40.0,
                    "{name} q=99 PSNR={:.2}",
                    psnr_u8(data, &dec.data)
                );
            }
        }
    }

    // 10-bit extreme checkerboard + random noise (lossless bit-exact + lossy speed=1).
    let mut checker10 = Vec::new();
    let mut noise10 = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let c = if (x + y) % 2 == 0 { 0u16 } else { 1023u16 };
            for v in [c, 1023 - c, c] {
                checker10.extend_from_slice(&v.to_le_bytes());
            }
            let r = xorshift64(&mut rng);
            for v in [
                (r & 1023) as u16,
                ((r >> 10) & 1023) as u16,
                ((r >> 20) & 1023) as u16,
            ] {
                noise10.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let spec10 = make_spec(w, h, ChannelLayout::Rgb, SampleType::U16, BitDepth::B10);
    for (name, data) in [("checker10", &checker10), ("noise10", &noise10)] {
        let ll = encode_avif_with_options(
            &spec10,
            data,
            AvifEncodeOptions {
                quality: 100.0,
                bit_depth: AvifBitDepth::Ten,
                speed: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let dec = decode_default(&ll);
        assert_eq!(&dec.data, data, "lossless 10-bit {name}");

        for q in [1.0, 50.0, 85.0, 95.0, 99.0] {
            let avif = encode_avif_with_options(
                &spec10,
                data,
                AvifEncodeOptions {
                    quality: q,
                    bit_depth: AvifBitDepth::Ten,
                    speed: 1,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{name} q={q}: {e}"));
            let dec = decode_default(&avif);
            assert_eq!((dec.spec.width, dec.spec.height), (w, h));
            if q >= 99.0 {
                assert!(
                    psnr_u10(data, &dec.data) >= 38.0,
                    "{name} q=99 PSNR={:.2}",
                    psnr_u10(data, &dec.data)
                );
            }
        }
    }
}

#[test]
fn e2e_quality_and_speed_sweeps_vs_ravif_oracle() {
    let (w, h) = (128u32, 96u32);
    let rgb = make_scene_rgb8(w, h);
    let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);

    let qualities = [1.0, 10.0, 25.0, 50.0, 75.0, 85.0, 90.0, 95.0, 99.0, 100.0];
    let mut results = Vec::new();
    for q in qualities {
        let avif = encode_avif_with_options(
            &spec,
            &rgb,
            AvifEncodeOptions {
                quality: q,
                speed: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let parsed = parse_still(&avif);
        if q < 90.0 {
            assert!(
                parsed.compat_brands.contains(b"MA1B"),
                "q={q} 8-bit 4:2:0 should carry MA1B"
            );
        } else {
            assert!(
                parsed.compat_brands.contains(b"MA1A"),
                "q={q} 4:4:4 should carry MA1A"
            );
        }
        let (pic, _, _) = decode_item_with_fabric(&avif, &parsed, parsed.primary_id);
        assert_eq!((pic.width as u32, pic.height as u32), (w, h));
        let dec = decode_default(&avif);
        let p = psnr_u8(&rgb, &dec.data);
        results.push((q, avif.len(), p));
    }
    let find_q = |tq: f32| results.iter().copied().find(|r| r.0 == tq).unwrap();
    let (_, b10, p10) = find_q(10.0);
    let (_, b50, p50) = find_q(50.0);
    let (_, b85, p85) = find_q(85.0);
    let (_, b95, p95) = find_q(95.0);
    let (_, b100, p100) = find_q(100.0);
    assert!(
        p10 < p50 && p50 < p85 && p85 < p95 && p100.is_infinite(),
        "PSNR curve not increasing: {results:?}"
    );
    assert!(
        b10 < b50 && b50 < b85 && b85 < b95 && b95 < b100,
        "byte curve not increasing: {results:?}"
    );
    assert!(b85 < rgb.len() / 2, "q=85 should compress well: {b85}");

    // Every speed 1..=10 decodes cleanly at both 4:2:0 (q=80) and 4:4:4 (q=92).
    for speed in 1..=10 {
        for q in [80.0, 92.0] {
            let avif = encode_avif_with_options(
                &spec,
                &rgb,
                AvifEncodeOptions {
                    quality: q,
                    speed,
                    ..Default::default()
                },
            )
            .unwrap();
            let dec = decode_default(&avif);
            let p = psnr_u8(&rgb, &dec.data);
            assert!(
                p >= if q < 90.0 { 30.0 } else { 38.0 },
                "speed={speed} q={q} PSNR={p:.2}"
            );
        }
    }

    // Black-box differential comparison against ravif (dev-dependency oracle).
    let ravif_px: Vec<ravif::RGB8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| ravif::RGB8::new(c[0], c[1], c[2]))
        .collect();
    let ravif_img = ravif::Img::new(ravif_px.as_slice(), w as usize, h as usize);
    let ravif_85 = ravif::Encoder::new()
        .with_quality(85.0)
        .with_speed(8)
        .with_bit_depth(ravif::BitDepth::Eight)
        .with_internal_color_model(ravif::ColorModel::YCbCr)
        .encode_rgb(ravif_img)
        .expect("ravif encode rgb");
    let ravif_dec = decode_default(&ravif_85.avif_file);
    let ravif_psnr = psnr_u8(&rgb, &ravif_dec.data);
    assert!(
        p95 >= ravif_psnr - 4.0 && p85 >= 30.0,
        "libimg p85={p85:.2} ({b85}B) p95={p95:.2} ({b95}B) vs ravif q85={ravif_psnr:.2} ({}B)",
        ravif_85.avif_file.len()
    );
    assert!(
        b85 <= ravif_85.avif_file.len() * 3,
        "libimg q85={b85}B unexpectedly huge vs ravif {}B",
        ravif_85.avif_file.len()
    );

    // Also verify ravif RGBA + 10-bit interop with decode_avif.
    let ravif_rgba: Vec<ravif::RGBA8> = (0..(16 * 16))
        .map(|i| ravif::RGBA8::new((i % 255) as u8, 120, 40, ((i * 3) % 255) as u8))
        .collect();
    let ravif_a = ravif::Encoder::new()
        .with_quality(80.0)
        .with_alpha_quality(90.0)
        .with_speed(10)
        .with_bit_depth(ravif::BitDepth::Ten)
        .encode_rgba(ravif::Img::new(ravif_rgba.as_slice(), 16, 16))
        .expect("ravif encode rgba10");
    let ravif_a_dec = decode_default(&ravif_a.avif_file);
    assert_eq!(ravif_a_dec.spec.format.layout, ChannelLayout::Rgba);
    assert_eq!(ravif_a_dec.spec.format.bit_depth, BitDepth::B10);
}

#[test]
fn e2e_cicp_icc_exif_xmp_and_gain_map_roundtrips() {
    let (w, h) = (32u32, 24u32);
    let rgb = make_scene_rgb8(w, h);

    // CICP primaries/transfer combinations (BT.709, sRGB, DisplayP3, BT.2020, PQ, HLG).
    let cicps = [
        mk_cicp(1, 1, 1, true),  // BT.709
        Cicp::SRGB,              // sRGB (1/13)
        Cicp::DISPLAY_P3,        // Display P3 (12/13)
        mk_cicp(9, 14, 9, true), // BT.2020 10-bit SDR
        Cicp::REC2020_PQ,        // BT.2020 PQ (9/16)
        Cicp::REC2020_HLG,       // BT.2020 HLG (9/18)
        mk_cicp(1, 13, 4, true), // FCC
        mk_cicp(1, 13, 5, true), // BT.470BG
        mk_cicp(1, 13, 6, true), // BT.601
        mk_cicp(1, 13, 7, true), // SMPTE 240M
        mk_cicp(1, 13, 8, true), // YCgCo
    ];
    for cicp in cicps {
        let mut spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
        spec.color.cicp = Some(cicp);
        let bd = if matches!(cicp.transfer_characteristics, 14 | 16 | 18) {
            AvifBitDepth::Ten
        } else {
            AvifBitDepth::Eight
        };
        let avif = encode_avif_with_options(
            &spec,
            &rgb,
            AvifEncodeOptions {
                quality: 92.0,
                bit_depth: bd,
                speed: 8,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("cicp {cicp:?}: {e}"));
        let parsed = parse_still(&avif);
        let (pic, _, _) = decode_item_with_fabric(&avif, &parsed, parsed.primary_id);
        let dec = decode_default(&avif);
        let got = dec.spec.color.cicp.expect("decoded CICP");
        assert_eq!(got.color_primaries, cicp.color_primaries);
        assert_eq!(got.transfer_characteristics, cicp.transfer_characteristics);
        assert!(got.full_range && pic.full_range);
        if matches!(cicp.matrix_coefficients, 1 | 4 | 5 | 6 | 7 | 8 | 9) {
            assert_eq!(pic.matrix_coefficients, cicp.matrix_coefficients);
            let nclx = parsed
                .ipco
                .iter()
                .find(|b| &b.fourcc == b"colr" && b.payload.starts_with(b"nclx"))
                .expect("colr nclx")
                .payload;
            assert_eq!(
                u16::from_be_bytes([nclx[8], nclx[9]]),
                u16::from(cicp.matrix_coefficients)
            );
            assert_eq!(nclx[10], 0x80, "colr nclx full_range_flag=1");
            assert_eq!(got.matrix_coefficients, 0, "decoded RGB uses MC_IDENTITY");
        }
        if bd == AvifBitDepth::Eight {
            assert!(
                psnr_u8(&rgb, &dec.data) >= 34.0,
                "cicp {cicp:?} PSNR={:.2}",
                psnr_u8(&rgb, &dec.data)
            );
        }
    }

    // ColorInfo without explicit CICP derives DisplayP3 + PQ.
    let mut p3_spec = make_spec(16, 16, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
    p3_spec.color.cicp = None;
    p3_spec.color.primaries = Primaries::DisplayP3;
    p3_spec.color.transfer = TransferFn::Pq;
    let p3_dec = decode_default(&encode_avif(&p3_spec, &make_scene_rgb8(16, 16)).unwrap());
    let p3_cicp = p3_dec.spec.color.cicp.expect("derived CICP");
    assert_eq!(
        (p3_cicp.color_primaries, p3_cicp.transfer_characteristics),
        (12, 16)
    );

    // ICC profile + EXIF + all 8 orientations + ISO 21496-1 tmap gain map + XMP.
    let gm_gray: Vec<u8> = (0..(16 * 12)).map(|i| (i & 0xff) as u8).collect();
    let gm_avif = encode_avif(
        &make_spec(16, 12, ChannelLayout::Gray, SampleType::U8, BitDepth::B8),
        &gm_gray,
    )
    .unwrap();
    let gm_parsed = parse_still(&gm_avif);
    let (_, gm_av1c, gm_obu) = decode_item_with_fabric(&gm_avif, &gm_parsed, gm_parsed.primary_id);
    let iso = build_iso_21496_payload(true);
    let xmp = b"<x:xmpmeta xmlns:x='adobe:ns:meta/'><hdrgm:Version>1.0</hdrgm:Version></x:xmpmeta>";
    let gm = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from(gm_obu),
        width: Some(16),
        height: Some(12),
        iso_21496: Some(Arc::from(iso.as_slice())),
        xmp: Some(Arc::from(xmp.as_slice())),
        primary_xmp: None,
        av1c: Some(Arc::from(gm_av1c)),
    };

    let fake_icc = b"FAKE_ICC_PROFILE_PAYLOAD_FOR_ROUNDTRIP_TEST_0123456789".to_vec();
    for orient in [
        Orientation::Normal,
        Orientation::FlipHorizontal,
        Orientation::Rotate180,
        Orientation::FlipVertical,
        Orientation::Transpose,
        Orientation::Rotate90,
        Orientation::Transverse,
        Orientation::Rotate270,
    ] {
        let mut spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
        spec.color.icc_profile = Some(Arc::from(fake_icc.as_slice()));
        spec.orientation = Some(orient);
        if orient == Orientation::Normal {
            spec.exif = Some(Arc::from(
                libimg_codec::build_minimal_exif_orientation(orient).as_slice(),
            ));
        }
        let avif = encode_avif_with_gain_map(
            &spec,
            &rgb,
            AvifEncodeOptions {
                quality: 90.0,
                speed: 8,
                ..Default::default()
            },
            Some(&gm),
        )
        .unwrap();
        let dec = decode_default(&avif);
        assert_eq!(
            dec.spec.color.icc_profile.as_deref(),
            Some(fake_icc.as_slice())
        );
        assert_eq!(dec.spec.orientation, Some(orient));
        let dec_gm = dec.gain_map.expect("decoded gain map");
        assert_eq!(dec_gm.image_format, GainMapImageFormat::Av1);
        assert_eq!(&*dec_gm.image_data, gm_obu);
        assert_eq!(dec_gm.iso_21496.as_deref(), Some(iso.as_slice()));
        assert_eq!(dec_gm.xmp.as_deref(), Some(xmp.as_slice()));
    }

    // Non-AV1 gain map is ignored without error.
    let jpeg_gm = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Jpeg,
        image_data: Arc::from([0xffu8, 0xd8, 0xff, 0xd9].as_slice()),
        width: None,
        height: None,
        iso_21496: None,
        xmp: None,
        primary_xmp: None,
        av1c: None,
    };
    let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
    let avif = encode_avif_with_gain_map(&spec, &rgb, AvifEncodeOptions::default(), Some(&jpeg_gm))
        .unwrap();
    assert!(decode_default(&avif).gain_map.is_none());
}

#[test]
fn e2e_avis_animation_sequences() {
    let (w, h) = (19u32, 13u32);
    let make_frame = |idx: u8, layout: ChannelLayout, alpha_mode: AlphaMode, delay_ms: u32| {
        let mut spec = make_spec(w, h, layout, SampleType::U8, BitDepth::B8);
        spec.color.alpha = alpha_mode;
        spec.color.cicp = Some(Cicp::DISPLAY_P3);
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let r = (x as u8).wrapping_mul(11).wrapping_add(idx * 40);
                let g = (y as u8).wrapping_mul(17).wrapping_add(idx * 25);
                let b = idx * 70;
                let a = if idx == 1 {
                    255
                } else {
                    ((x * 9 + y * 7) % 255) as u8
                };
                match layout {
                    ChannelLayout::Gray => data.push(r),
                    ChannelLayout::Rgb => data.extend_from_slice(&[r, g, b]),
                    ChannelLayout::Rgba => {
                        data.extend_from_slice(&[r.min(a), g.min(a), b.min(a), a])
                    }
                    _ => unreachable!(),
                }
            }
        }
        ImageFrame {
            image: DecodedImage {
                spec,
                data,
                capabilities: DecodeCapabilities::default(),
                gain_map: None,
            },
            delay_ms,
            x_offset: 0,
            y_offset: 0,
            disposal: FrameDisposal::None,
            blend: FrameBlend::Source,
        }
    };

    // Mixed RGBA + RGB premultiplied lossless sequence with odd dimensions.
    let frames = vec![
        make_frame(0, ChannelLayout::Rgba, AlphaMode::Premultiplied, 50),
        make_frame(1, ChannelLayout::Rgb, AlphaMode::Opaque, 100),
        make_frame(2, ChannelLayout::Rgba, AlphaMode::Premultiplied, 75),
    ];
    for loop_count in [
        LoopCount::Infinite,
        LoopCount::Finite(1),
        LoopCount::Finite(4),
    ] {
        let seq = ImageSequence {
            width: w,
            height: h,
            loop_count,
            frames: frames.clone(),
        };
        let avis = encode_avif_frames_with_options(
            &seq,
            AvifEncodeOptions {
                quality: 100.0,
                alpha_quality: 100.0,
                speed: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let parsed = parse_still(&avis);
        assert_eq!(&parsed.major_brand, b"avis");
        let (_, _, obu0) = decode_item_with_fabric(&avis, &parsed, parsed.primary_id);
        let seq_hdr = parse_obus(obu0)[1].1;
        assert_eq!(seq_hdr[0] & 0x10, 0, "avis must set still_picture=0");

        let dec = decode_avif_frames(&avis, &ResourceBudget::default()).unwrap();
        assert_eq!(dec.loop_count, loop_count);
        assert_eq!(dec.frames.len(), 3);
        assert_eq!(dec.frames[0].delay_ms, 50);
        assert_eq!(dec.frames[1].delay_ms, 100);
        assert_eq!(dec.frames[2].delay_ms, 75);
        assert_eq!(
            dec.frames[0].image.spec.color.alpha,
            AlphaMode::Premultiplied
        );
        assert_eq!(dec.frames[0].image.data, frames[0].image.data);
        assert_eq!(dec.frames[2].image.data, frames[2].image.data);
        for (src, dst) in frames[1]
            .image
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .zip(dec.frames[1].image.data.as_chunks::<4>().0.iter())
        {
            assert_eq!(dst, &[src[0], src[1], src[2], 255]);
        }
    }

    // Zero-duration loops + 10-bit Gray (4:0:0) sequence.
    for loop_count in [LoopCount::Infinite, LoopCount::Finite(3)] {
        let seq = ImageSequence {
            width: w,
            height: h,
            loop_count,
            frames: vec![
                make_frame(0, ChannelLayout::Gray, AlphaMode::Opaque, 0),
                make_frame(1, ChannelLayout::Gray, AlphaMode::Opaque, 0),
            ],
        };
        let avis = encode_avif_frames_with_options(
            &seq,
            AvifEncodeOptions {
                quality: 85.0,
                bit_depth: AvifBitDepth::Ten,
                speed: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let dec = decode_avif_frames(&avis, &ResourceBudget::default()).unwrap();
        assert_eq!(dec.loop_count, loop_count);
        assert_eq!(dec.frames[0].image.spec.format.bit_depth, BitDepth::B10);
    }

    // Still AVIF sets still_picture=1 and reduced_still_picture_header=1.
    let still = encode_avif(&frames[1].image.spec, &frames[1].image.data).unwrap();
    let sp = parse_still(&still);
    let (_, _, sobu) = decode_item_with_fabric(&still, &sp, sp.primary_id);
    let sseq = parse_obus(sobu)[1].1;
    assert_eq!(
        sseq[0] & 0x18,
        0x18,
        "still AVIF must set still_picture=1 & rsph=1"
    );
}

#[test]
fn e2e_determinism_and_isobmff_structure() {
    let (w, h) = (64u32, 48u32);
    let rgb = make_scene_rgb8(w, h);
    let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
    let img = DecodedImage {
        spec: spec.clone(),
        data: rgb.clone(),
        capabilities: DecodeCapabilities::default(),
        gain_map: None,
    };

    let a = encode_avif(&spec, &rgb).unwrap();
    let b = encode_avif_with_options(&spec, &rgb, AvifEncodeOptions::default()).unwrap();
    let c = encode_avif_with_gain_map(&spec, &rgb, AvifEncodeOptions::default(), None).unwrap();
    let d = encode_avif_with_budget(
        &spec,
        &rgb,
        AvifEncodeOptions::default(),
        None,
        &ResourceBudget::default(),
    )
    .unwrap();
    let e = encode_format(&img, CodecFormat::Avif).unwrap();
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert_eq!(a, d);
    assert_eq!(a, e);

    let parsed = parse_still(&a);
    assert_eq!(&parsed.major_brand, b"avif");
    assert!(parsed.compat_brands.contains(b"mif1"));
    assert!(parsed.compat_brands.contains(b"miaf"));
    assert_eq!(parsed.primary_id, 1);
    assert_eq!(&parsed.items[0].item_type, b"av01");
    let mut extents: Vec<(usize, usize)> = parsed
        .items
        .iter()
        .map(|it| (it.offset, it.length))
        .collect();
    extents.sort_unstable();
    let mut cursor = parsed.mdat_start;
    for (off, len) in extents {
        assert_eq!(off, cursor, "contiguous non-overlapping iloc extents");
        cursor += len;
    }
    assert_eq!(cursor, parsed.mdat_end);

    // Sequence determinism.
    let seq = ImageSequence {
        width: w,
        height: h,
        loop_count: LoopCount::Infinite,
        frames: vec![ImageFrame {
            image: img,
            delay_ms: 40,
            x_offset: 0,
            y_offset: 0,
            disposal: FrameDisposal::None,
            blend: FrameBlend::Source,
        }],
    };
    assert_eq!(
        encode_avif_frames(&seq).unwrap(),
        encode_frames(&seq, CodecFormat::Avif).unwrap()
    );
}

#[test]
fn e2e_resource_budget_and_invalid_inputs() {
    // Zero dimensions & > 65536 AV1 frame limit.
    for (w, h) in [(0, 0), (0, 8), (8, 0)] {
        let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
        assert!(encode_avif(&spec, &[]).is_err(), "{w}x{h} must fail");
    }
    let huge_b = ResourceBudget {
        max_width: 100_000,
        ..Default::default()
    };
    let wide_spec = make_spec(65537, 1, ChannelLayout::Gray, SampleType::U8, BitDepth::B8);
    assert!(
        encode_avif_with_budget(
            &wide_spec,
            &vec![0u8; 65537],
            AvifEncodeOptions::default(),
            None,
            &huge_b,
        )
        .is_err()
    );

    // Planar, unsupported sample types, unsupported layouts, wrong buffer len.
    let mut planar = make_spec(4, 4, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
    planar.format.is_planar = true;
    assert!(encode_avif(&planar, &[0u8; 48]).is_err());
    for (st, bd, len) in [
        (SampleType::F16, BitDepth::B16, 96),
        (SampleType::F32, BitDepth::B32, 192),
    ] {
        let spec = make_spec(4, 4, ChannelLayout::Rgb, st, bd);
        assert!(encode_avif(&spec, &vec![0u8; len]).is_err());
    }
    for (layout, len) in [(ChannelLayout::Bgr, 48), (ChannelLayout::Bgra, 64)] {
        let spec = make_spec(4, 4, layout, SampleType::U8, BitDepth::B8);
        assert!(encode_avif(&spec, &vec![0u8; len]).is_err());
    }
    let spec4 = make_spec(4, 4, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);
    assert!(encode_avif(&spec4, &[0u8; 47]).is_err());
    assert!(encode_avif(&spec4, &[0u8; 49]).is_err());

    // Invalid quality, alpha_quality, speed.
    for bad_q in [
        0.0,
        -1.0,
        0.99,
        100.01,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(
            encode_avif_with_options(
                &spec4,
                &[0u8; 48],
                AvifEncodeOptions {
                    quality: bad_q,
                    ..Default::default()
                },
            )
            .is_err()
        );
        assert!(
            encode_avif_with_options(
                &spec4,
                &[0u8; 48],
                AvifEncodeOptions {
                    alpha_quality: bad_q,
                    ..Default::default()
                },
            )
            .is_err()
        );
    }
    for bad_speed in [0u8, 11, 255] {
        assert!(
            encode_avif_with_options(
                &spec4,
                &[0u8; 48],
                AvifEncodeOptions {
                    speed: bad_speed,
                    ..Default::default()
                },
            )
            .is_err()
        );
    }

    // Invalid gain map.
    let empty_gm = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from([].as_slice()),
        width: None,
        height: None,
        iso_21496: None,
        xmp: None,
        primary_xmp: None,
        av1c: None,
    };
    assert!(
        encode_avif_with_gain_map(
            &spec4,
            &[0u8; 48],
            AvifEncodeOptions::default(),
            Some(&empty_gm)
        )
        .is_err()
    );
    let bad_iso_gm = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from([0x12u8, 0x00].as_slice()),
        width: None,
        height: None,
        iso_21496: Some(Arc::from([0u8, 1, 2].as_slice())),
        xmp: None,
        primary_xmp: None,
        av1c: None,
    };
    assert!(
        encode_avif_with_gain_map(
            &spec4,
            &[0u8; 48],
            AvifEncodeOptions::default(),
            Some(&bad_iso_gm),
        )
        .is_err()
    );

    // Invalid budget & tight dimension/metadata/live/total budget sweeps.
    let (w, h) = (32u32, 32u32);
    let rgb = make_scene_rgb8(w, h);
    let spec = make_spec(w, h, ChannelLayout::Rgb, SampleType::U8, BitDepth::B8);

    let invalid_b = ResourceBudget {
        max_live_bytes: 0,
        ..Default::default()
    };
    assert!(
        encode_avif_with_budget(&spec, &rgb, AvifEncodeOptions::default(), None, &invalid_b)
            .is_err()
    );

    let dim_b = ResourceBudget {
        max_width: 16,
        ..Default::default()
    };
    assert!(matches!(
        encode_avif_with_budget(&spec, &rgb, AvifEncodeOptions::default(), None, &dim_b),
        Err(ImgError::BudgetExceeded { .. })
    ));

    let mut icc_spec = spec.clone();
    icc_spec.color.icc_profile = Some(Arc::from(vec![0u8; 512].as_slice()));
    let meta_b = ResourceBudget {
        max_metadata_bytes: 128,
        ..Default::default()
    };
    assert!(matches!(
        encode_avif_with_budget(&icc_spec, &rgb, AvifEncodeOptions::default(), None, &meta_b),
        Err(ImgError::BudgetExceeded { .. })
    ));

    let mut saw_err = false;
    let mut saw_ok = false;
    for cap in [
        1u64, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536,
    ] {
        let b = ResourceBudget {
            max_live_bytes: cap,
            ..Default::default()
        };
        match encode_avif_with_budget(&spec, &rgb, AvifEncodeOptions::default(), None, &b) {
            Err(ImgError::BudgetExceeded { .. }) => saw_err = true,
            Ok(bytes) => {
                saw_ok = true;
                let dec = decode_default(&bytes);
                assert_eq!((dec.spec.width, dec.spec.height), (w, h));
            }
            Err(other) => panic!("unexpected error at max_live_bytes={cap}: {other}"),
        }
    }
    assert!(saw_err && saw_ok);

    let mut saw_total_err = false;
    let mut saw_total_ok = false;
    for cap in [256u64, 1024, 4096, 8192, 16384, 32768, 131072] {
        let b = ResourceBudget {
            max_live_bytes: cap,
            max_total_bytes: cap,
            ..Default::default()
        };
        match encode_avif_with_budget(&spec, &rgb, AvifEncodeOptions::default(), None, &b) {
            Err(ImgError::BudgetExceeded { .. }) => saw_total_err = true,
            Ok(bytes) => {
                saw_total_ok = true;
                let dec = decode_default(&bytes);
                assert_eq!((dec.spec.width, dec.spec.height), (w, h));
            }
            Err(other) => panic!("unexpected error at max_total_bytes={cap}: {other}"),
        }
    }
    assert!(saw_total_err && saw_total_ok);

    // Animated sequence tight budget.
    let seq = ImageSequence {
        width: w,
        height: h,
        loop_count: LoopCount::Infinite,
        frames: vec![ImageFrame {
            image: DecodedImage {
                spec,
                data: rgb,
                capabilities: DecodeCapabilities::default(),
                gain_map: None,
            },
            delay_ms: 50,
            x_offset: 0,
            y_offset: 0,
            disposal: FrameDisposal::None,
            blend: FrameBlend::Source,
        }],
    };
    let tiny = ResourceBudget {
        max_live_bytes: 512,
        max_total_bytes: 512,
        ..Default::default()
    };
    assert!(matches!(
        encode_frames_with_budget(&seq, CodecFormat::Avif, &tiny),
        Err(ImgError::BudgetExceeded { .. })
    ));
}
