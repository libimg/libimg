#![cfg(feature = "avif")]
#![forbid(unsafe_code)]

use std::io::Cursor;
use std::sync::Arc;

use libimg_codec::{
    AvifBitDepth, AvifEncodeOptions, CodecFormat, DecodedImage, ImageFrame, ImageSequence,
    LoopCount, check_container_preflight, decode_auto, decode_avif, decode_avif_frames,
    decode_frames, decode_frames_source, encode_avif, encode_avif_frames,
    encode_avif_frames_with_options, encode_avif_with_options, encode_format, encode_frames,
    encode_frames_with_budget, is_avif_brand,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, DecodeCapabilities, ImageSpec, ImgError,
    Orientation, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};
use libimg_io::{SliceSource, StreamSource};

// ============================================================================
// AVIF tests
// ============================================================================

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
    inner.push(((flags >> 16) & 0xFF) as u8);
    inner.push(((flags >> 8) & 0xFF) as u8);
    inner.push((flags & 0xFF) as u8);
    inner.extend_from_slice(body);
    mp4_box(fourcc, &inner)
}

fn ftyp_box(major: &[u8; 4], compat: &[[u8; 4]]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(major);
    body.extend_from_slice(&0u32.to_be_bytes());
    for c in compat {
        body.extend_from_slice(c);
    }
    mp4_box(b"ftyp", &body)
}

fn infe_v2(id: u16, item_type: &[u8; 4]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&id.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes());
    b.extend_from_slice(item_type);
    b.push(0);
    full_box(b"infe", 2, 0, &b)
}

fn extract_mdat_payload(avif: &[u8]) -> Vec<u8> {
    let mut pos = 0;
    while pos + 8 <= avif.len() {
        let sz = u32::from_be_bytes(avif[pos..pos + 4].try_into().unwrap()) as usize;
        if &avif[pos + 4..pos + 8] == b"mdat" {
            return avif[pos + 8..pos + sz].to_vec();
        }
        pos += sz;
    }
    panic!("no mdat box found");
}

fn find_box<'a>(buf: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    let mut pos = 0;
    while pos + 8 <= buf.len() {
        let sz = u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        if sz < 8 || pos + sz > buf.len() {
            return None;
        }
        if &buf[pos + 4..pos + 8] == target {
            return Some(&buf[pos + 8..pos + sz]);
        }
        pos += sz;
    }
    None
}

fn build_idat_iloc(entries: &[(u16, u32, u32)]) -> Vec<u8> {
    let mut b = Vec::new();
    b.push(0x44); // offset_size=4, length_size=4
    b.push(0x00); // base_offset_size=0, index_size=0
    b.extend_from_slice(&(entries.len() as u16).to_be_bytes());
    for &(id, off, len) in entries {
        b.extend_from_slice(&id.to_be_bytes());
        b.extend_from_slice(&1u16.to_be_bytes()); // construction_method = 1 (idat)
        b.extend_from_slice(&0u16.to_be_bytes()); // dref = 0
        b.extend_from_slice(&1u16.to_be_bytes()); // extent_count = 1
        b.extend_from_slice(&off.to_be_bytes());
        b.extend_from_slice(&len.to_be_bytes());
    }
    full_box(b"iloc", 1, 0, &b)
}

fn iref_entry_v0(kind: &[u8; 4], from: u16, to: &[u16]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&from.to_be_bytes());
    b.extend_from_slice(&(to.len() as u16).to_be_bytes());
    for &t in to {
        b.extend_from_slice(&t.to_be_bytes());
    }
    mp4_box(kind, &b)
}

#[test]
fn avif_brand_detection() {
    assert!(is_avif_brand(&ftyp_box(b"avif", &[*b"mif1"])));
    assert!(is_avif_brand(&ftyp_box(b"avis", &[*b"avif"])));
    assert!(is_avif_brand(&ftyp_box(b"mif1", &[*b"miaf"])));
    assert!(is_avif_brand(&ftyp_box(b"mif1", &[*b"heic", *b"avif"])));
    assert!(!is_avif_brand(&ftyp_box(b"heic", &[*b"mif1"])));
    assert!(!is_avif_brand(&ftyp_box(b"mif1", &[*b"heic"])));
    assert!(!is_avif_brand(&ftyp_box(b"mp42", &[*b"isom"])));
    assert!(is_avif_brand(&ftyp_box(b"msf1", &[*b"mif1"])));
    assert!(is_avif_brand(&ftyp_box(b"unif", &[])));
    assert!(is_avif_brand(&ftyp_box(b"mif1", &[*b"unif"])));
    assert!(is_avif_brand(&ftyp_box(b"mp42", &[*b"unif"])));
    for hevc in [
        b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs",
    ] {
        assert!(!is_avif_brand(&ftyp_box(hevc, &[*b"mif1"])));
        assert!(!is_avif_brand(&ftyp_box(b"msf1", &[*hevc])));
        assert!(!is_avif_brand(&ftyp_box(b"unif", &[*hevc])));
    }
}

#[test]
fn avif_roundtrip_8bit_alpha_10bit_and_mono() {
    let budget = ResourceBudget::default();
    let (w, h) = (16, 16);
    let fast_opts = AvifEncodeOptions {
        quality: 95.0,
        alpha_quality: 95.0,
        speed: 10,
        bit_depth: AvifBitDepth::Eight,
    };

    // 8-bit RGB smooth gradient
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            rgb.extend_from_slice(&[(x * 16) as u8, (y * 16) as u8, 128]);
        }
    }
    let spec_rgb = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    let avif_rgb = encode_avif_with_options(&spec_rgb, &rgb, fast_opts).unwrap();
    let (fmt, dec_rgb) = decode_auto(&avif_rgb, &budget).unwrap();
    assert_eq!(fmt, CodecFormat::Avif);
    assert_eq!(dec_rgb.spec.format, PixelFormat::RGB8);
    assert_eq!(dec_rgb.spec.color.alpha, AlphaMode::Opaque);
    let max_err = rgb
        .iter()
        .zip(&dec_rgb.data)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap();
    assert!(max_err <= 12, "8-bit RGB AVIF max_err={max_err}");

    // 8-bit RGBA with varying alpha (0, 128, 255)
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let a = if x < 4 {
                0
            } else if x < 12 {
                128
            } else {
                255
            };
            rgba.extend_from_slice(&[200, (y * 12) as u8, 60, a]);
        }
    }
    let spec_rgba = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
    let avif_rgba = encode_avif_with_options(&spec_rgba, &rgba, fast_opts).unwrap();
    let dec_rgba = decode_avif(&avif_rgba, &budget).unwrap();
    assert_eq!(dec_rgba.spec.format, PixelFormat::RGBA8);
    assert_eq!(dec_rgba.spec.color.alpha, AlphaMode::Straight);
    for (s, d) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dec_rgba.data.as_chunks::<4>().0)
    {
        assert!(s[3].abs_diff(d[3]) <= 12, "alpha {} vs {}", s[3], d[3]);
        if s[3] > 0 {
            for c in 0..3 {
                assert!(s[c].abs_diff(d[c]) <= 20, "ch {c}: {} vs {}", s[c], d[c]);
            }
        }
    }

    // Monochrome: decode the alpha item directly as primary by flipping pitm in avif_rgba
    let meta_body = &find_box(&avif_rgba, b"meta").unwrap()[4..];
    let iref_body = &find_box(meta_body, b"iref").unwrap()[4..];
    let auxl_body = find_box(iref_body, b"auxl").unwrap();
    let alpha_item_id = u16::from_be_bytes([auxl_body[0], auxl_body[1]]);
    let mut mono_avif = avif_rgba.clone();
    let pitm_pos = mono_avif
        .windows(4)
        .position(|w| w == b"pitm")
        .expect("pitm");
    mono_avif[pitm_pos + 8..pitm_pos + 10].copy_from_slice(&alpha_item_id.to_be_bytes());
    let dec_mono = decode_avif(&mono_avif, &budget).unwrap();
    assert_eq!(dec_mono.spec.format, PixelFormat::RGB8);
    for (s, d) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dec_mono.data.as_chunks::<3>().0)
    {
        assert_eq!(d[0], d[1]);
        assert_eq!(d[1], d[2]);
        assert!(s[3].abs_diff(d[0]) <= 12, "mono {} vs {}", s[3], d[0]);
    }

    // 10-bit U8 -> AvifBitDepth::Ten
    let avif_10 = encode_avif_with_options(
        &spec_rgb,
        &rgb,
        AvifEncodeOptions {
            bit_depth: AvifBitDepth::Ten,
            ..fast_opts
        },
    )
    .unwrap();
    let dec_10 = decode_avif(&avif_10, &budget).unwrap();
    assert_eq!(dec_10.spec.format.sample_type, SampleType::U16);
    assert_eq!(dec_10.spec.format.bit_depth.bits(), 10);
    let f10 = dec_10.to_rgba_f32().unwrap();
    for (s, d) in rgb.as_chunks::<3>().0.iter().zip(&f10) {
        for c in 0..3 {
            assert!((f32::from(s[c]) / 255.0 - d[c]).abs() < 0.06);
        }
    }

    // 10-bit U16 RGBA (Identity/GBR) via encode_avif default
    let fmt_u16 = PixelFormat::new(
        ChannelLayout::Rgba,
        SampleType::U16,
        BitDepth::new(10).unwrap(),
        false,
    )
    .unwrap();
    let mut u16_bytes = Vec::with_capacity((w * h * 8) as usize);
    for y in 0..h {
        for x in 0..w {
            for v in [(x * 60) as u16, (y * 60) as u16, 512u16, 768u16] {
                u16_bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let spec_u16 = ImageSpec::new(w, h, fmt_u16).unwrap();
    let avif_u16 = encode_avif(&spec_u16, &u16_bytes).unwrap();
    let dec_u16 = decode_avif(&avif_u16, &budget).unwrap();
    assert_eq!(dec_u16.spec.format.bit_depth.bits(), 10);
    assert_eq!(dec_u16.spec.format.layout, ChannelLayout::Rgba);
    let s_out = dec_u16.samples_u16().unwrap();
    assert!(s_out.iter().all(|&v| v <= 1023));
    for y in 0..h as usize {
        for x in 0..w as usize {
            let base = (y * w as usize + x) * 4;
            let exp = [(x * 60) as i32, (y * 60) as i32, 512, 768];
            for c in 0..4 {
                assert!(
                    (i32::from(s_out[base + c]) - exp[c]).abs() <= 40,
                    "10-bit U16 mismatch at ({x},{y}) c={c}: got {} exp {}",
                    s_out[base + c],
                    exp[c]
                );
            }
        }
    }

    // U16 input with explicit AvifBitDepth::Eight honors 8-bit output & RGBA values
    let avif_u16_to_8 = encode_avif_with_options(
        &spec_u16,
        &u16_bytes,
        AvifEncodeOptions {
            quality: 90.0,
            alpha_quality: 95.0,
            speed: 10,
            bit_depth: AvifBitDepth::Eight,
        },
    )
    .unwrap();
    let dec_u16_to_8 = decode_avif(&avif_u16_to_8, &budget).unwrap();
    assert_eq!(dec_u16_to_8.spec.format, PixelFormat::RGBA8);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let base = (y * w as usize + x) * 4;
            let exp10 = [(x * 60) as i32, (y * 60) as i32, 512, 768];
            for (c, &e10) in exp10.iter().enumerate() {
                let exp8 = (e10 * 255 + 511) / 1023;
                assert!(
                    (i32::from(dec_u16_to_8.data[base + c]) - exp8).abs() <= 16,
                    "U16->8-bit mismatch at ({x},{y}) c={c}: got {} exp {exp8}",
                    dec_u16_to_8.data[base + c]
                );
            }
        }
    }

    // encode_format dispatch smoke for Gray8
    let gray_img = DecodedImage::new(
        ImageSpec::new(8, 8, PixelFormat::GRAY8).unwrap(),
        DecodeCapabilities::default(),
        vec![180u8; 64],
    )
    .unwrap();
    let enc_g = encode_format(&gray_img, CodecFormat::Avif).unwrap();
    let dec_g = decode_avif(&enc_g, &budget).unwrap();
    assert!((i32::from(dec_g.data[0]) - 180).abs() <= 10);
}

#[test]
fn avif_grid_and_b7_bombs() {
    let budget = ResourceBudget::default();
    let opts = AvifEncodeOptions {
        quality: 98.0,
        alpha_quality: 98.0,
        speed: 10,
        bit_depth: AvifBitDepth::Eight,
    };
    let s8 = ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap();
    let red_avif = encode_avif_with_options(&s8, &[240, 10, 10].repeat(64), opts).unwrap();
    let blue_avif = encode_avif_with_options(&s8, &[10, 20, 240].repeat(64), opts).unwrap();
    let red_obu = extract_mdat_payload(&red_avif);
    let blue_obu = extract_mdat_payload(&blue_avif);

    // 2x2 ImageGrid cropped to 14x13 using idat construction_method=1
    let grid_desc = [
        0u8, 0, // version=0, flags=0 (16-bit dims)
        1, 1, // rows_minus_1=1 (2), cols_minus_1=1 (2)
        0, 14, 0, 13, // output 14x13
    ];
    let mut idat = Vec::new();
    let off_grid = 0u32;
    idat.extend_from_slice(&grid_desc);
    let off_red = idat.len() as u32;
    idat.extend_from_slice(&red_obu);
    let off_blue = idat.len() as u32;
    idat.extend_from_slice(&blue_obu);

    let mut iinf_body = 3u16.to_be_bytes().to_vec();
    iinf_body.extend_from_slice(&infe_v2(1, b"grid"));
    iinf_body.extend_from_slice(&infe_v2(2, b"av01"));
    iinf_body.extend_from_slice(&infe_v2(3, b"av01"));

    let iloc = build_idat_iloc(&[
        (1, off_grid, grid_desc.len() as u32),
        (2, off_red, red_obu.len() as u32),
        (3, off_blue, blue_obu.len() as u32),
    ]);
    let iref = full_box(b"iref", 0, 0, &iref_entry_v0(b"dimg", 1, &[2, 3, 3, 2]));
    let mut meta_inner = Vec::new();
    meta_inner.extend_from_slice(&full_box(b"pitm", 0, 0, &1u16.to_be_bytes()));
    meta_inner.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf_body));
    meta_inner.extend_from_slice(&iloc);
    meta_inner.extend_from_slice(&iref);
    meta_inner.extend_from_slice(&mp4_box(b"idat", &idat));

    let mut grid_avif = ftyp_box(b"mif1", &[*b"avif"]);
    grid_avif.extend_from_slice(&full_box(b"meta", 0, 0, &meta_inner));
    let dec = decode_avif(&grid_avif, &budget).unwrap();
    assert_eq!((dec.spec.width, dec.spec.height), (14, 13));
    assert_eq!(dec.capabilities.tile_grid, Some((2, 2)));
    assert_eq!(dec.capabilities.tile_shape, Some((8, 8)));
    let px = |x: usize, y: usize| &dec.data[(y * 14 + x) * 3..(y * 14 + x + 1) * 3];
    assert!(px(2, 2)[0] > 200 && px(2, 2)[2] < 40); // top-left red
    assert!(px(10, 2)[2] > 200 && px(10, 2)[0] < 40); // top-right blue
    assert!(px(2, 10)[2] > 200 && px(2, 10)[0] < 40); // bottom-left blue
    assert!(px(10, 10)[0] > 200 && px(10, 10)[2] < 40); // bottom-right red

    // B7: self-referential dimg (1 -> 1)
    let make_iref_bomb = |entries: Vec<u8>| {
        let mut b = ftyp_box(b"avif", &[*b"mif1"]);
        let iref = full_box(b"iref", 0, 0, &entries);
        b.extend_from_slice(&full_box(b"meta", 0, 0, &iref));
        b
    };
    let self_loop = make_iref_bomb(iref_entry_v0(b"dimg", 1, &[1]));
    assert!(matches!(
        check_container_preflight(&self_loop, &budget),
        Err(ImgError::CycleDetected { .. })
    ));

    // B7: 2-node cyclic dimg (1 -> 2 -> 1) and cyclic auxl (1 -> 2 -> 1)
    for kind in [b"dimg", b"auxl"] {
        let mut e = iref_entry_v0(kind, 1, &[2]);
        e.extend_from_slice(&iref_entry_v0(kind, 2, &[1]));
        let bomb = make_iref_bomb(e);
        assert!(matches!(
            check_container_preflight(&bomb, &budget),
            Err(ImgError::CycleDetected { .. })
        ));
    }

    // Valid premultiplied pair (auxl: 2 -> 1, prem: 1 -> 2) is NOT flagged as a cycle
    let mut prem_ok = iref_entry_v0(b"auxl", 2, &[1]);
    prem_ok.extend_from_slice(&iref_entry_v0(b"prem", 1, &[2]));
    assert!(check_container_preflight(&make_iref_bomb(prem_ok), &budget).is_ok());

    // B7: deeply nested meta boxes
    let mut nested = Vec::new();
    for _ in 0..80 {
        nested = full_box(b"meta", 0, 0, &nested);
    }
    let mut deep = ftyp_box(b"avif", &[]);
    deep.extend_from_slice(&nested);
    assert!(check_container_preflight(&deep, &budget).is_err());

    // B1: huge ispe
    let mut ispe_body = Vec::new();
    ispe_body.extend_from_slice(&100_000u32.to_be_bytes());
    ispe_body.extend_from_slice(&100_000u32.to_be_bytes());
    let ipco = mp4_box(b"ipco", &full_box(b"ispe", 0, 0, &ispe_body));
    let iprp = mp4_box(b"iprp", &ipco);
    let mut b1 = ftyp_box(b"avif", &[]);
    b1.extend_from_slice(&full_box(b"meta", 0, 0, &iprp));
    assert!(matches!(
        check_container_preflight(&b1, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Spoofed small ispe (1x1) with huge AV1 OBU_SEQUENCE_HEADER (65536x65536)
    // reduced_still_picture_header=1: profile=0(3), still=1(1), reduced=1(1), level=0(5),
    // w_bits-1=15(4), h_bits-1=15(4), max_w-1=0xFFFF(16), max_h-1=0xFFFF(16) -> 50 bits
    let seq_payload = [
        0b0001_1000,
        0b0011_1111,
        0b1111_1111,
        0xFF,
        0xFF,
        0xFF,
        0xFF,
    ];
    let mut obu = vec![0x0A, seq_payload.len() as u8]; // OBU_SEQUENCE_HEADER + has_size
    obu.extend_from_slice(&seq_payload);
    let mut spoof_iinf = 1u16.to_be_bytes().to_vec();
    spoof_iinf.extend_from_slice(&infe_v2(1, b"av01"));
    let mut spoof_meta = Vec::new();
    spoof_meta.extend_from_slice(&full_box(b"pitm", 0, 0, &1u16.to_be_bytes()));
    spoof_meta.extend_from_slice(&full_box(b"iinf", 0, 0, &spoof_iinf));
    spoof_meta.extend_from_slice(&build_idat_iloc(&[(1, 0, obu.len() as u32)]));
    spoof_meta.extend_from_slice(&mp4_box(b"idat", &obu));
    let mut spoof = ftyp_box(b"avif", &[]);
    spoof.extend_from_slice(&full_box(b"meta", 0, 0, &spoof_meta));
    let tight_dim = ResourceBudget {
        max_width: 64,
        max_height: 64,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_avif(&spoof, &tight_dim),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // B4: oversized colr prof ICC metadata
    let mut prof = b"prof".to_vec();
    prof.extend_from_slice(&[0u8; 64]);
    let icc_iprp = mp4_box(b"iprp", &mp4_box(b"ipco", &mp4_box(b"colr", &prof)));
    let mut b4 = ftyp_box(b"avif", &[]);
    b4.extend_from_slice(&full_box(b"meta", 0, 0, &icc_iprp));
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 16,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_avif(&b4, &tight_meta),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Invalid encode options
    assert!(
        encode_avif_with_options(
            &s8,
            &[0; 192],
            AvifEncodeOptions {
                quality: f32::NAN,
                ..opts
            }
        )
        .is_err()
    );
    assert!(
        encode_avif_with_options(&s8, &[0; 192], AvifEncodeOptions { speed: 0, ..opts }).is_err()
    );
}

fn ipma_v0(entries: &[(u16, &[(bool, u8)])]) -> Vec<u8> {
    let mut body = (entries.len() as u32).to_be_bytes().to_vec();
    for &(item_id, assocs) in entries {
        body.extend_from_slice(&item_id.to_be_bytes());
        body.push(assocs.len() as u8);
        for &(essential, idx) in assocs {
            body.push(if essential { 0x80 | idx } else { idx });
        }
    }
    full_box(b"ipma", 0, 0, &body)
}

#[test]
fn avif_budget_amplification_metadata_and_cicp_guards() {
    let budget = ResourceBudget::default();
    let opts = AvifEncodeOptions {
        quality: 90.0,
        alpha_quality: 90.0,
        speed: 10,
        bit_depth: AvifBitDepth::Eight,
    };
    let s8 = ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap();
    let red_avif = encode_avif_with_options(&s8, &[240, 20, 20].repeat(64), opts).unwrap();
    let red_obu = extract_mdat_payload(&red_avif);

    // P1-3(b): decoded RGB Cicp reports Identity matrix (0) and full_range = true,
    // even when the container colr nclx specifies BT.601 (6) limited-range.
    let nclx_601_limited = mp4_box(b"colr", b"nclx\x00\x01\x00\x0d\x00\x06\x00");
    let mut iinf1 = 1u16.to_be_bytes().to_vec();
    iinf1.extend_from_slice(&infe_v2(1, b"av01"));
    let mut iprp_body = mp4_box(b"ipco", &nclx_601_limited);
    iprp_body.extend_from_slice(&ipma_v0(&[(1, &[(false, 1)])]));
    let mut m = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    m.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf1));
    m.extend_from_slice(&build_idat_iloc(&[(1, 0, red_obu.len() as u32)]));
    m.extend_from_slice(&mp4_box(b"iprp", &iprp_body));
    m.extend_from_slice(&mp4_box(b"idat", &red_obu));
    let mut cicp_avif = ftyp_box(b"avif", &[*b"mif1"]);
    cicp_avif.extend_from_slice(&full_box(b"meta", 0, 0, &m));
    let dec_cicp = decode_avif(&cicp_avif, &budget).unwrap();
    let cicp = dec_cicp.spec.color.cicp.expect("cicp present");
    assert_eq!(cicp.matrix_coefficients, 0);
    assert!(cicp.full_range);

    // P1-1(a): nested 1x2 grids G1 -> [leaf, G2], G2 -> [leaf, leaf] (each 8x8 RGB = 192 B).
    // Peak live is G1 canvas (192) + G2 canvas (192) + leaf (192) = 576 B.
    let grid_1x2 = [0u8, 0, 0, 1, 0, 8, 0, 8];
    let mut idat = grid_1x2.to_vec();
    let off_leaf = idat.len() as u32;
    idat.extend_from_slice(&red_obu);
    let mut iinf3 = 3u16.to_be_bytes().to_vec();
    iinf3.extend_from_slice(&infe_v2(1, b"grid"));
    iinf3.extend_from_slice(&infe_v2(2, b"grid"));
    iinf3.extend_from_slice(&infe_v2(3, b"av01"));
    let mut iref_b = iref_entry_v0(b"dimg", 1, &[3, 2]);
    iref_b.extend_from_slice(&iref_entry_v0(b"dimg", 2, &[3, 3]));
    let mut nm = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    nm.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf3));
    nm.extend_from_slice(&build_idat_iloc(&[
        (1, 0, grid_1x2.len() as u32),
        (2, 0, grid_1x2.len() as u32),
        (3, off_leaf, red_obu.len() as u32),
    ]));
    nm.extend_from_slice(&full_box(b"iref", 0, 0, &iref_b));
    nm.extend_from_slice(&mp4_box(b"idat", &idat));
    let mut nested_grid = ftyp_box(b"avif", &[*b"mif1"]);
    nested_grid.extend_from_slice(&full_box(b"meta", 0, 0, &nm));
    let tight_384 = ResourceBudget {
        max_live_bytes: 384, // fits 2 * 192, not 3 * 192
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_avif(&nested_grid, &tight_384),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    let fit_576 = ResourceBudget {
        max_live_bytes: 576,
        ..ResourceBudget::default()
    };
    assert!(decode_avif(&nested_grid, &fit_576).is_ok());

    // P1-1(a): color + alpha + out peak live check (8x8 RGBA: 192 + 64 + 256 = 512 B).
    let s8a = ImageSpec::new(8, 8, PixelFormat::RGBA8).unwrap();
    let rgba_avif = encode_avif_with_options(&s8a, &[200, 10, 10, 128].repeat(64), opts).unwrap();
    assert!(matches!(
        decode_avif(
            &rgba_avif,
            &ResourceBudget {
                max_live_bytes: 511,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(
        decode_avif(
            &rgba_avif,
            &ResourceBudget {
                max_live_bytes: 512,
                ..ResourceBudget::default()
            }
        )
        .is_ok()
    );

    // P1-1(b): ispe-less B2 ratio bomb via 1024x1024 OBU_SEQUENCE_HEADER (3 MiB from ~120 B)
    // profile=0(3), still=1(1), reduced=1(1), level=0(5), w_bits-1=9(4), h_bits-1=9(4),
    // max_w-1=1023(10), max_h-1=1023(10) -> 38 bits
    let seq_1024 = [0b0001_1000, 0b0010_0110, 0b0111_1111, 0xFF, 0b1111_1100];
    let mut obu_1024 = vec![0x0A, seq_1024.len() as u8];
    obu_1024.extend_from_slice(&seq_1024);
    let mut b2m = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    b2m.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf1));
    b2m.extend_from_slice(&build_idat_iloc(&[(1, 0, obu_1024.len() as u32)]));
    b2m.extend_from_slice(&mp4_box(b"idat", &obu_1024));
    let mut b2_av01 = ftyp_box(b"avif", &[]);
    b2_av01.extend_from_slice(&full_box(b"meta", 0, 0, &b2m));
    assert!(matches!(
        decode_avif(&b2_av01, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));

    // P1-1(b): ispe-less B2 ratio bomb via ImageGrid descriptor (1024x1024 = 3 MiB from ~120 B)
    let big_grid = [0u8, 0, 0, 0, 0x04, 0x00, 0x04, 0x00];
    let mut iinf_g = 1u16.to_be_bytes().to_vec();
    iinf_g.extend_from_slice(&infe_v2(1, b"grid"));
    let mut gm = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    gm.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf_g));
    gm.extend_from_slice(&build_idat_iloc(&[(1, 0, big_grid.len() as u32)]));
    gm.extend_from_slice(&mp4_box(b"idat", &big_grid));
    let mut b2_grid = ftyp_box(b"avif", &[]);
    b2_grid.extend_from_slice(&full_box(b"meta", 0, 0, &gm));
    assert!(matches!(
        decode_avif(&b2_grid, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));

    // P1-2(a): sibling zero-sized iloc boxes (2 * 2048 extents) rejected in preflight,
    // and single 2048-extent iloc rejected under max_live_bytes = 1024 in decode_avif.
    let zero_iloc = |item_id: u16, ext_count: u16| {
        let mut b = vec![0u8, 0]; // offset_size=length_size=base_offset_size=0
        b.extend_from_slice(&1u16.to_be_bytes());
        b.extend_from_slice(&item_id.to_be_bytes());
        b.extend_from_slice(&0u16.to_be_bytes()); // dref=0
        b.extend_from_slice(&ext_count.to_be_bytes());
        full_box(b"iloc", 0, 0, &b)
    };
    let mut dup_iloc_meta = zero_iloc(1, 2048);
    dup_iloc_meta.extend_from_slice(&zero_iloc(2, 2048));
    let mut dup_iloc = ftyp_box(b"avif", &[]);
    dup_iloc.extend_from_slice(&full_box(b"meta", 0, 0, &dup_iloc_meta));
    assert!(matches!(
        check_container_preflight(&dup_iloc, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));
    let mut one_iloc = ftyp_box(b"avif", &[]);
    one_iloc.extend_from_slice(&full_box(b"meta", 0, 0, &zero_iloc(1, 2048)));
    assert!(matches!(
        decode_avif(
            &one_iloc,
            &ResourceBudget {
                max_live_bytes: 1024,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    // Duplicate small iinf / iloc / iref rejected in decode_avif
    for dup_box in [
        full_box(b"iinf", 0, 0, &0u16.to_be_bytes()),
        zero_iloc(1, 0),
        full_box(b"iref", 0, 0, &[]),
    ] {
        let mut dm = dup_box.clone();
        dm.extend_from_slice(&dup_box);
        let mut f = ftyp_box(b"avif", &[]);
        f.extend_from_slice(&full_box(b"meta", 0, 0, &dm));
        let err = decode_avif(&f, &budget).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "got: {err}");
    }
    // Cumulative ipma associations across multiple ipma boxes
    let mut multi_ipma = mp4_box(b"ipco", &mp4_box(b"pasp", &[0, 0, 0, 1, 0, 0, 0, 1]));
    let ten = [(false, 1u8); 10];
    multi_ipma.extend_from_slice(&ipma_v0(&[(1, &ten)]));
    multi_ipma.extend_from_slice(&ipma_v0(&[(1, &ten)]));
    let mut ipma_f = ftyp_box(b"avif", &[]);
    ipma_f.extend_from_slice(&full_box(b"meta", 0, 0, &mp4_box(b"iprp", &multi_ipma)));
    assert!(matches!(
        decode_avif(
            &ipma_f,
            &ResourceBudget {
                max_ifd_entries: 16,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));

    // P1-2(b): > 1 irot or > 1 imir per item rejected
    for prop in [mp4_box(b"irot", &[1]), mp4_box(b"imir", &[1])] {
        let mut ip = mp4_box(b"ipco", &prop);
        ip.extend_from_slice(&ipma_v0(&[(1, &[(true, 1), (true, 1)])]));
        let mut tm = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
        tm.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf1));
        tm.extend_from_slice(&build_idat_iloc(&[(1, 0, red_obu.len() as u32)]));
        tm.extend_from_slice(&mp4_box(b"iprp", &ip));
        tm.extend_from_slice(&mp4_box(b"idat", &red_obu));
        let mut tf = ftyp_box(b"avif", &[]);
        tf.extend_from_slice(&full_box(b"meta", 0, 0, &tm));
        assert!(decode_avif(&tf, &budget).is_err());
    }

    // P1-2(c): oversized auxC rejected under max_metadata_bytes = 16
    let big_auxc = full_box(b"auxC", 0, 0, &[b'a'; 64]);
    let mut auxc_f = ftyp_box(b"avif", &[]);
    auxc_f.extend_from_slice(&full_box(
        b"meta",
        0,
        0,
        &mp4_box(b"iprp", &mp4_box(b"ipco", &big_auxc)),
    ));
    assert!(matches!(
        decode_avif(
            &auxc_f,
            &ResourceBudget {
                max_metadata_bytes: 16,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // P2-1: decreasing-ID iref chain 100 -> 99 -> ... -> 1 rejected in preflight,
    // and > 2048 dimg edges fail closed even when max_ifd_entries is raised.
    let mut dec_chain = Vec::new();
    for id in (2u16..=100).rev() {
        dec_chain.extend_from_slice(&iref_entry_v0(b"dimg", id, &[id - 1]));
    }
    let mut chain_f = ftyp_box(b"avif", &[]);
    chain_f.extend_from_slice(&full_box(
        b"meta",
        0,
        0,
        &full_box(b"iref", 0, 0, &dec_chain),
    ));
    assert!(matches!(
        check_container_preflight(&chain_f, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::RecursionDepth,
            ..
        })
    ));
    let many_targets: Vec<u16> = (2u16..=2050).collect(); // 2049 edges
    let mut many_f = ftyp_box(b"avif", &[]);
    many_f.extend_from_slice(&full_box(
        b"meta",
        0,
        0,
        &full_box(b"iref", 0, 0, &iref_entry_v0(b"dimg", 1, &many_targets)),
    ));
    assert!(matches!(
        check_container_preflight(
            &many_f,
            &ResourceBudget {
                max_ifd_entries: 4096,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));

    // P2-4(a): unrelated non-alpha auxl item with essential unknown property is ignored
    let mut ipco_aux = full_box(b"auxC", 0, 0, b"urn:example:gainmap\0");
    ipco_aux.extend_from_slice(&mp4_box(b"zzzz", &[1, 2, 3, 4]));
    let mut iprp_aux = mp4_box(b"ipco", &ipco_aux);
    iprp_aux.extend_from_slice(&ipma_v0(&[(2, &[(false, 1), (true, 2)])]));
    let mut iinf2 = 2u16.to_be_bytes().to_vec();
    iinf2.extend_from_slice(&infe_v2(1, b"av01"));
    iinf2.extend_from_slice(&infe_v2(2, b"av01"));
    let mut am = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    am.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf2));
    am.extend_from_slice(&build_idat_iloc(&[(1, 0, red_obu.len() as u32)]));
    am.extend_from_slice(&full_box(b"iref", 0, 0, &iref_entry_v0(b"auxl", 2, &[1])));
    am.extend_from_slice(&mp4_box(b"iprp", &iprp_aux));
    am.extend_from_slice(&mp4_box(b"idat", &red_obu));
    let mut aux_f = ftyp_box(b"avif", &[]);
    aux_f.extend_from_slice(&full_box(b"meta", 0, 0, &am));
    let dec_aux = decode_avif(&aux_f, &budget).unwrap();
    assert_eq!(dec_aux.spec.format, PixelFormat::RGB8);

    // P2-4(b): grid tile without its own colr nclx inherits parent grid's colr nclx
    let grid_1x1 = [0u8, 0, 0, 0, 0, 8, 0, 8];
    let mut g_idat = grid_1x1.to_vec();
    g_idat.extend_from_slice(&red_obu);
    let mut iinf_gt = 2u16.to_be_bytes().to_vec();
    iinf_gt.extend_from_slice(&infe_v2(1, b"grid"));
    iinf_gt.extend_from_slice(&infe_v2(2, b"av01"));
    let mut iprp_g = mp4_box(b"ipco", &nclx_601_limited);
    iprp_g.extend_from_slice(&ipma_v0(&[(1, &[(false, 1)])]));
    let mut gnm = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    gnm.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf_gt));
    gnm.extend_from_slice(&build_idat_iloc(&[
        (1, 0, grid_1x1.len() as u32),
        (2, grid_1x1.len() as u32, red_obu.len() as u32),
    ]));
    gnm.extend_from_slice(&full_box(b"iref", 0, 0, &iref_entry_v0(b"dimg", 1, &[2])));
    gnm.extend_from_slice(&mp4_box(b"iprp", &iprp_g));
    gnm.extend_from_slice(&mp4_box(b"idat", &g_idat));
    let mut grid_nclx = ftyp_box(b"avif", &[]);
    grid_nclx.extend_from_slice(&full_box(b"meta", 0, 0, &gnm));
    let dec_gn = decode_avif(&grid_nclx, &budget).unwrap();
    assert_eq!(dec_gn.data, dec_cicp.data);
    assert_ne!(dec_gn.data, dec_aux.data);
}

// ============================================================================
// ISO/IEC 23001-17 `unci` + animated AVIF (`avis`) tests
// ============================================================================

fn ispe_box(w: u32, h: u32) -> Vec<u8> {
    let mut b = Vec::with_capacity(8);
    b.extend_from_slice(&w.to_be_bytes());
    b.extend_from_slice(&h.to_be_bytes());
    full_box(b"ispe", 0, 0, &b)
}

fn cmpd_box(types: &[u16]) -> Vec<u8> {
    let mut b = Vec::with_capacity(4 + types.len() * 2);
    b.extend_from_slice(&(types.len() as u32).to_be_bytes());
    for &t in types {
        b.extend_from_slice(&t.to_be_bytes());
        if t >= 0x8000 {
            b.extend_from_slice(b"urn:example:custom\0");
        }
    }
    mp4_box(b"cmpd", &b)
}

struct UnccV0Spec<'a> {
    comps: &'a [(u16, u8, u8, u8)], // (index, bit_depth, format, align_size)
    sampling: u8,
    interleave: u8,
    block_size: u8,
    flags: u8,
    pixel_size: u32,
    row_align: u32,
    tile_align: u32,
    tile_cols_minus_one: u32,
    tile_rows_minus_one: u32,
}

fn uncc_v0_box(s: &UnccV0Spec<'_>) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + s.comps.len() * 5 + 24);
    b.extend_from_slice(&0u32.to_be_bytes()); // profile
    b.extend_from_slice(&(s.comps.len() as u32).to_be_bytes());
    for &(idx, bd, fmt, align) in s.comps {
        b.extend_from_slice(&idx.to_be_bytes());
        b.push(bd - 1);
        b.push(fmt);
        b.push(align);
    }
    b.extend_from_slice(&[s.sampling, s.interleave, s.block_size, s.flags]);
    b.extend_from_slice(&s.pixel_size.to_be_bytes());
    b.extend_from_slice(&s.row_align.to_be_bytes());
    b.extend_from_slice(&s.tile_align.to_be_bytes());
    b.extend_from_slice(&s.tile_cols_minus_one.to_be_bytes());
    b.extend_from_slice(&s.tile_rows_minus_one.to_be_bytes());
    full_box(b"uncC", 0, 0, &b)
}

fn build_single_unci(brand: &[u8; 4], props: &[(bool, Vec<u8>)], payload: &[u8]) -> Vec<u8> {
    let mut iinf = 1u16.to_be_bytes().to_vec();
    iinf.extend_from_slice(&infe_v2(1, b"unci"));
    let mut ipco = Vec::new();
    let mut assocs = Vec::new();
    for (i, (ess, p)) in props.iter().enumerate() {
        ipco.extend_from_slice(p);
        assocs.push((*ess, (i + 1) as u8));
    }
    let mut iprp = mp4_box(b"ipco", &ipco);
    iprp.extend_from_slice(&ipma_v0(&[(1, &assocs)]));
    let mut meta = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    meta.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf));
    meta.extend_from_slice(&build_idat_iloc(&[(1, 0, payload.len() as u32)]));
    meta.extend_from_slice(&mp4_box(b"iprp", &iprp));
    meta.extend_from_slice(&mp4_box(b"idat", payload));
    let mut out = ftyp_box(brand, &[*b"mif1"]);
    out.extend_from_slice(&full_box(b"meta", 0, 0, &meta));
    out
}

fn align_up(v: usize, a: usize) -> usize {
    if a <= 1 || v.is_multiple_of(a) {
        v
    } else {
        v + (a - v % a)
    }
}

fn pack_unci_payload(
    w: usize,
    h: usize,
    expected: &[u16],
    src_to_dst: &[usize],
    s: &UnccV0Spec<'_>,
) -> Vec<u8> {
    let nc = src_to_dst.len();
    let bd = s.comps[0].1;
    let sb = usize::from(bd / 8);
    let le = (s.flags & 0x80) != 0;
    let cols = (s.tile_cols_minus_one + 1) as usize;
    let rows = (s.tile_rows_minus_one + 1) as usize;
    let tw = w / cols;
    let th = h / rows;
    let nt = cols * rows;
    let ra = s.row_align as usize;
    let ta = s.tile_align as usize;
    let write = |buf: &mut [u8], off: usize, val: u16| {
        if sb == 1 {
            buf[off] = val as u8;
        } else {
            let bytes = if le {
                val.to_le_bytes()
            } else {
                val.to_be_bytes()
            };
            buf[off..off + 2].copy_from_slice(&bytes);
        }
    };
    let (px_s, row_s, plane_s, tile_s, total) = match s.interleave {
        1 => {
            let ps = if s.pixel_size == 0 {
                nc * sb
            } else {
                s.pixel_size as usize
            };
            let rs = align_up(tw * ps, ra);
            let ts = align_up(th * rs, ta);
            (ps, rs, 0, ts, nt * ts)
        }
        0 => {
            let rs = align_up(tw * sb, ra);
            let ts = align_up(th * rs, ta);
            (sb, rs, nt * ts, ts, nc * nt * ts)
        }
        4 => {
            let rs = align_up(tw * sb, ra);
            let pl = th * rs;
            let ts = align_up(nc * pl, ta);
            (sb, rs, pl, ts, nt * ts)
        }
        3 => {
            let rs = align_up(tw * sb, ra);
            let rg = nc * rs;
            let ts = align_up(th * rg, ta);
            (sb, rs, rg, ts, nt * ts)
        }
        _ => panic!("unexpected interleave"),
    };
    let mut buf = vec![0xAAu8; total];
    for ty in 0..rows {
        for tx in 0..cols {
            let t = ty * cols + tx;
            for ry in 0..th {
                for rx in 0..tw {
                    let y = ty * th + ry;
                    let x = tx * tw + rx;
                    for (c, &dc) in src_to_dst.iter().enumerate() {
                        let val = expected[(y * w + x) * nc + dc];
                        let off = match s.interleave {
                            1 => t * tile_s + ry * row_s + rx * px_s + c * sb,
                            0 => c * plane_s + t * tile_s + ry * row_s + rx * sb,
                            4 => t * tile_s + c * plane_s + ry * row_s + rx * sb,
                            3 => t * tile_s + ry * plane_s + c * row_s + rx * sb,
                            _ => unreachable!(),
                        };
                        write(&mut buf, off, val);
                    }
                }
            }
        }
    }
    buf
}

#[test]
fn unci_decode_layouts_depths_interleaves_and_alignments() {
    let budget = ResourceBudget::default();
    let (w, h) = (6usize, 4usize);
    let cases: &[(ChannelLayout, &[u16], &[usize])] = &[
        (ChannelLayout::Gray, &[0], &[0]),
        (ChannelLayout::GrayAlpha, &[0, 7], &[0, 1]),
        (ChannelLayout::GrayAlpha, &[7, 0], &[1, 0]),
        (ChannelLayout::Rgb, &[4, 5, 6], &[0, 1, 2]),
        (ChannelLayout::Rgb, &[6, 5, 4], &[2, 1, 0]),
        (ChannelLayout::Rgba, &[4, 5, 6, 7], &[0, 1, 2, 3]),
        (ChannelLayout::Rgba, &[6, 5, 4, 7], &[2, 1, 0, 3]),
        (ChannelLayout::Rgba, &[7, 4, 5, 6], &[3, 0, 1, 2]),
    ];

    for &(layout, comp_types, src_to_dst) in cases {
        let nc = comp_types.len();
        for &(bd, le) in &[(8u8, false), (16u8, false), (16u8, true)] {
            let sb = bd / 8;
            let mut expected_u16 = Vec::with_capacity(w * h * nc);
            let mut expected_bytes = Vec::with_capacity(w * h * nc * usize::from(sb));
            for i in 0..(w * h * nc) {
                let v = if bd == 8 {
                    ((i * 37 + 13) & 0xFF) as u16
                } else {
                    ((i * 4099 + 0x0123) & 0xFFFF) as u16
                };
                expected_u16.push(v);
                if bd == 8 {
                    expected_bytes.push(v as u8);
                } else {
                    expected_bytes.extend_from_slice(&v.to_ne_bytes());
                }
            }
            for &interleave in &[0u8, 1, 3, 4] {
                for &(tc, tr, padded) in &[(1u32, 1u32, false), (2, 2, true)] {
                    let comps: Vec<(u16, u8, u8, u8)> = (0..nc)
                        .map(|i| (i as u16, bd, 0, if padded { sb } else { 0 }))
                        .collect();
                    let spec = UnccV0Spec {
                        comps: &comps,
                        sampling: 0,
                        interleave,
                        block_size: 0,
                        flags: if le { 0x80 } else { 0x00 } | if padded { 0x08 } else { 0x00 },
                        pixel_size: if padded && interleave == 1 {
                            (nc as u32) * u32::from(sb) + 3
                        } else {
                            0
                        },
                        row_align: if padded { 7 } else { 0 },
                        tile_align: if padded { 16 } else { 0 },
                        tile_cols_minus_one: tc - 1,
                        tile_rows_minus_one: tr - 1,
                    };
                    let payload = pack_unci_payload(w, h, &expected_u16, src_to_dst, &spec);
                    let file = build_single_unci(
                        b"unif",
                        &[
                            (false, ispe_box(w as u32, h as u32)),
                            (true, cmpd_box(comp_types)),
                            (true, uncc_v0_box(&spec)),
                        ],
                        &payload,
                    );
                    let dec = decode_avif(&file, &budget).unwrap();
                    assert_eq!((dec.spec.width, dec.spec.height), (6, 4));
                    assert_eq!(dec.spec.format.layout, layout);
                    assert_eq!(dec.spec.format.bit_depth.bits(), bd);
                    assert_eq!(
                        dec.spec.format.sample_type,
                        if bd == 8 {
                            SampleType::U8
                        } else {
                            SampleType::U16
                        }
                    );
                    assert_eq!(dec.data, expected_bytes);
                    if tc > 1 || tr > 1 {
                        assert_eq!(dec.capabilities.seek_tier, SeekTier::TierATile2D);
                        assert_eq!(dec.capabilities.tile_shape, Some((3, 2)));
                    }
                }
            }
        }
    }

    // Unreferenced custom component_type >= 0x8000 with URI before R/G/B in cmpd.
    let spec = UnccV0Spec {
        comps: &[(1, 8, 0, 0), (2, 8, 0, 0), (3, 8, 0, 0)],
        sampling: 0,
        interleave: 1,
        block_size: 0,
        flags: 0,
        pixel_size: 0,
        row_align: 0,
        tile_align: 0,
        tile_cols_minus_one: 0,
        tile_rows_minus_one: 0,
    };
    let uri_file = build_single_unci(
        b"mif1",
        &[
            (false, ispe_box(1, 1)),
            (true, cmpd_box(&[0x8001, 4, 5, 6])),
            (true, uncc_v0_box(&spec)),
        ],
        &[11, 22, 33],
    );
    let (fmt, dec_uri) = decode_auto(&uri_file, &budget).unwrap();
    assert_eq!(fmt, CodecFormat::Avif);
    assert_eq!(dec_uri.data, [11, 22, 33]);

    // uncC v1 profiles (rgb3, rgba, abgr) without cmpd + decode_avif_frames 1-frame wrap.
    for (profile, brand, raw, want_fmt, want) in [
        (
            b"rgb3",
            b"unif",
            &[1u8, 2, 3, 4, 5, 6][..],
            PixelFormat::RGB8,
            &[1u8, 2, 3, 4, 5, 6][..],
        ),
        (
            b"rgba",
            b"mif1",
            &[1, 2, 3, 4, 5, 6, 7, 8][..],
            PixelFormat::RGBA8,
            &[1, 2, 3, 4, 5, 6, 7, 8][..],
        ),
        (
            b"abgr",
            b"avif",
            &[4, 3, 2, 1, 8, 7, 6, 5][..],
            PixelFormat::RGBA8,
            &[1, 2, 3, 4, 5, 6, 7, 8][..],
        ),
    ] {
        let file = build_single_unci(
            brand,
            &[
                (false, ispe_box(2, 1)),
                (true, full_box(b"uncC", 1, 0, profile)),
            ],
            raw,
        );
        let seq = decode_avif_frames(&file, &budget).unwrap();
        assert_eq!(seq.loop_count, LoopCount::ONCE);
        assert_eq!(seq.frames.len(), 1);
        assert_eq!(seq.frames[0].image.spec.format, want_fmt);
        assert_eq!(seq.frames[0].image.data, want);
    }
}

#[test]
fn unci_transforms_colr_auxl_alpha_and_grid() {
    let budget = ResourceBudget::default();
    let gray_spec = UnccV0Spec {
        comps: &[(0, 8, 0, 0)],
        sampling: 0,
        interleave: 0,
        block_size: 0,
        flags: 0,
        pixel_size: 0,
        row_align: 0,
        tile_align: 0,
        tile_cols_minus_one: 0,
        tile_rows_minus_one: 0,
    };
    // 2x1 [10, 20] rotated 90 deg CCW -> 1x2 [20, 10], then imir axis 0 (vertical flip) -> [10, 20].
    let mut nclx = b"nclx".to_vec();
    nclx.extend_from_slice(&9u16.to_be_bytes()); // BT.2020
    nclx.extend_from_slice(&16u16.to_be_bytes()); // PQ
    nclx.extend_from_slice(&0u16.to_be_bytes());
    nclx.push(0x00); // limited range
    let fake_icc = b"FAKE-ICC-UNCI-PROFILE";
    let mut prof = b"prof".to_vec();
    prof.extend_from_slice(fake_icc);

    let file = build_single_unci(
        b"unif",
        &[
            (false, ispe_box(2, 1)),
            (true, cmpd_box(&[0])),
            (true, uncc_v0_box(&gray_spec)),
            (false, mp4_box(b"colr", &nclx)),
            (false, mp4_box(b"colr", &prof)),
            (true, mp4_box(b"irot", &[1])),
        ],
        &[10, 20],
    );
    let dec = decode_avif(&file, &budget).unwrap();
    assert_eq!((dec.spec.width, dec.spec.height), (1, 2));
    assert_eq!(dec.data, [20, 10]);
    assert_eq!(dec.spec.orientation, Some(Orientation::Normal));
    assert_eq!(dec.spec.color.primaries, Primaries::Rec2020);
    assert_eq!(dec.spec.color.transfer, TransferFn::Pq);
    assert!(!dec.spec.color.cicp.unwrap().full_range);
    assert_eq!(dec.spec.color.icc_profile.as_deref(), Some(&fake_icc[..]));

    // Also verify `irot` (90 CCW) + `imir` (axis 0: vertical flip of 1x2 [20, 10] -> [10, 20]).
    let file_mir = build_single_unci(
        b"unif",
        &[
            (false, ispe_box(2, 1)),
            (true, cmpd_box(&[0])),
            (true, uncc_v0_box(&gray_spec)),
            (true, mp4_box(b"irot", &[1])),
            (true, mp4_box(b"imir", &[0])),
        ],
        &[10, 20],
    );
    let dec_mir = decode_avif(&file_mir, &budget).unwrap();
    assert_eq!((dec_mir.spec.width, dec_mir.spec.height), (1, 2));
    assert_eq!(dec_mir.data, [10, 20]);

    // RGB8 unci + 16-bit BE unci auxl alpha (component type 7) with prem.
    let alpha16_spec = UnccV0Spec {
        comps: &[(0, 16, 0, 0)],
        sampling: 0,
        interleave: 0,
        block_size: 0,
        flags: 0,
        pixel_size: 0,
        row_align: 0,
        tile_align: 0,
        tile_cols_minus_one: 0,
        tile_rows_minus_one: 0,
    };
    let build_with_auxl = |primary_uncc: Vec<u8>, primary_data: &[u8], prem: bool| -> Vec<u8> {
        let alpha_data = [0x00u8, 0x00, 0xFF, 0xFF];
        let mut idat = primary_data.to_vec();
        idat.extend_from_slice(&alpha_data);
        let mut iinf = 2u16.to_be_bytes().to_vec();
        iinf.extend_from_slice(&infe_v2(1, b"unci"));
        iinf.extend_from_slice(&infe_v2(2, b"unci"));
        let mut ipco = ispe_box(2, 1); // 1
        ipco.extend_from_slice(&primary_uncc); // 2
        ipco.extend_from_slice(&cmpd_box(&[7])); // 3
        ipco.extend_from_slice(&uncc_v0_box(&alpha16_spec)); // 4
        ipco.extend_from_slice(&full_box(
            b"auxC",
            0,
            0,
            b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0",
        )); // 5
        let mut iprp = mp4_box(b"ipco", &ipco);
        iprp.extend_from_slice(&ipma_v0(&[
            (1, &[(false, 1), (true, 2)]),
            (2, &[(false, 1), (true, 3), (true, 4), (true, 5)]),
        ]));
        let mut iref = iref_entry_v0(b"auxl", 2, &[1]);
        if prem {
            iref.extend_from_slice(&iref_entry_v0(b"prem", 1, &[2]));
        }
        let mut meta = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
        meta.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf));
        meta.extend_from_slice(&build_idat_iloc(&[
            (1, 0, primary_data.len() as u32),
            (2, primary_data.len() as u32, alpha_data.len() as u32),
        ]));
        meta.extend_from_slice(&full_box(b"iref", 0, 0, &iref));
        meta.extend_from_slice(&mp4_box(b"iprp", &iprp));
        meta.extend_from_slice(&mp4_box(b"idat", &idat));
        let mut out = ftyp_box(b"unif", &[*b"mif1"]);
        out.extend_from_slice(&full_box(b"meta", 0, 0, &meta));
        out
    };
    let prem_file = build_with_auxl(
        full_box(b"uncC", 1, 0, b"rgb3"),
        &[10, 20, 30, 40, 50, 60],
        true,
    );
    let dec_prem = decode_avif(&prem_file, &budget).unwrap();
    assert_eq!(dec_prem.spec.format, PixelFormat::RGBA8);
    assert_eq!(dec_prem.spec.color.alpha, AlphaMode::Premultiplied);
    assert_eq!(dec_prem.data, [10, 20, 30, 0, 40, 50, 60, 255]);

    // Embedded alpha + auxl alpha rejected.
    let dup_alpha = build_with_auxl(full_box(b"uncC", 1, 0, b"rgba"), &[1; 8], false);
    assert!(matches!(
        decode_avif(&dup_alpha, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // 2x1 grid of Gray8 unci tiles expands to RGB8.
    let grid_desc = [0u8, 0, 0, 1, 0, 2, 0, 1];
    let mut idat = grid_desc.to_vec();
    idat.extend_from_slice(&[50, 200]);
    let mut iinf = 3u16.to_be_bytes().to_vec();
    iinf.extend_from_slice(&infe_v2(1, b"grid"));
    iinf.extend_from_slice(&infe_v2(2, b"unci"));
    iinf.extend_from_slice(&infe_v2(3, b"unci"));
    let mut ipco = ispe_box(1, 1);
    ipco.extend_from_slice(&cmpd_box(&[0]));
    ipco.extend_from_slice(&uncc_v0_box(&gray_spec));
    let mut iprp = mp4_box(b"ipco", &ipco);
    iprp.extend_from_slice(&ipma_v0(&[
        (2, &[(false, 1), (true, 2), (true, 3)]),
        (3, &[(false, 1), (true, 2), (true, 3)]),
    ]));
    let mut meta = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    meta.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf));
    meta.extend_from_slice(&build_idat_iloc(&[
        (1, 0, grid_desc.len() as u32),
        (2, grid_desc.len() as u32, 1),
        (3, grid_desc.len() as u32 + 1, 1),
    ]));
    meta.extend_from_slice(&full_box(
        b"iref",
        0,
        0,
        &iref_entry_v0(b"dimg", 1, &[2, 3]),
    ));
    meta.extend_from_slice(&mp4_box(b"iprp", &iprp));
    meta.extend_from_slice(&mp4_box(b"idat", &idat));
    let mut grid_file = ftyp_box(b"mif1", &[]);
    grid_file.extend_from_slice(&full_box(b"meta", 0, 0, &meta));
    let dec_grid = decode_avif(&grid_file, &budget).unwrap();
    assert_eq!(dec_grid.spec.format, PixelFormat::RGB8);
    assert_eq!(dec_grid.data, [50, 50, 50, 200, 200, 200]);
}

#[test]
fn unci_unsupported_and_adversarial_bounds() {
    let budget = ResourceBudget::default();
    let base = |comps: &'static [(u16, u8, u8, u8)]| UnccV0Spec {
        comps,
        sampling: 0,
        interleave: 1,
        block_size: 0,
        flags: 0,
        pixel_size: 0,
        row_align: 0,
        tile_align: 0,
        tile_cols_minus_one: 0,
        tile_rows_minus_one: 0,
    };
    let mk = |w: u32, h: u32, ct: &[u16], s: &UnccV0Spec<'_>, payload: &[u8]| {
        build_single_unci(
            b"unif",
            &[
                (false, ispe_box(w, h)),
                (true, cmpd_box(ct)),
                (true, uncc_v0_box(s)),
            ],
            payload,
        )
    };
    let pad = [0u8; 64];

    // Unsupported modes
    let mut s = base(&[(0, 8, 0, 0), (1, 8, 0, 0), (2, 8, 0, 0)]);
    s.sampling = 2;
    assert!(matches!(
        decode_avif(&mk(2, 2, &[4, 5, 6], &s, &pad), &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    s.sampling = 0;
    s.block_size = 4;
    assert!(matches!(
        decode_avif(&mk(2, 2, &[4, 5, 6], &s, &pad), &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    s.block_size = 0;
    for bad_il in [2u8, 5] {
        s.interleave = bad_il;
        assert!(matches!(
            decode_avif(&mk(2, 2, &[4, 5, 6], &s, &pad), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    for (ct, comps) in [
        (&[0u16][..], &[(0u16, 16u8, 1u8, 0u8)][..]), // float
        (&[0][..], &[(0, 8, 3, 0)][..]),              // signed
        (&[0][..], &[(0, 10, 0, 0)][..]),             // 10-bit
        (&[0][..], &[(0, 8, 0, 4)][..]),              // align > sample_bytes
        (&[0, 7][..], &[(0, 8, 0, 0), (1, 16, 0, 0)][..]), // mixed depth
        (
            &[1, 2, 3][..],
            &[(0, 8, 0, 0), (1, 8, 0, 0), (2, 8, 0, 0)][..],
        ), // YCbCr
        (&[0x8001][..], &[(0, 8, 0, 0)][..]),         // custom URI comp
        (
            &[4, 5, 6, 7, 0][..],
            &[
                (0, 8, 0, 0),
                (1, 8, 0, 0),
                (2, 8, 0, 0),
                (3, 8, 0, 0),
                (4, 8, 0, 0),
            ][..],
        ), // 5 comps
    ] {
        assert!(matches!(
            decode_avif(&mk(2, 2, ct, &base(comps), &pad), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    for ess in [false, true] {
        let f = build_single_unci(
            b"unif",
            &[
                (false, ispe_box(1, 1)),
                (true, full_box(b"uncC", 1, 0, b"rgb3")),
                (ess, full_box(b"cmpC", 0, 0, b"defl\0")),
            ],
            &[0, 0, 0],
        );
        assert!(matches!(
            decode_avif(&f, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    for bad_uncc in [
        full_box(b"uncC", 1, 0, b"yuv4"),
        full_box(b"uncC", 2, 0, b"rgb3"),
    ] {
        let f = build_single_unci(b"unif", &[(false, ispe_box(1, 1)), (true, bad_uncc)], &pad);
        assert!(matches!(
            decode_avif(&f, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    let heic_unci = build_single_unci(
        b"heic",
        &[
            (false, ispe_box(1, 1)),
            (true, full_box(b"uncC", 1, 0, b"rgb3")),
        ],
        &[1, 2, 3],
    );
    assert!(matches!(
        decode_avif(&heic_unci, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Malformed / bounds / overflow / budget
    assert!(matches!(
        decode_avif(
            &build_single_unci(
                b"unif",
                &[
                    (false, ispe_box(1, 1)),
                    (true, uncc_v0_box(&base(&[(0, 8, 0, 0)]))),
                ],
                &[0],
            ),
            &budget
        ),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        decode_avif(&mk(1, 1, &[0], &base(&[]), &pad), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        decode_avif(&mk(1, 1, &[0], &base(&[(1, 8, 0, 0)]), &pad), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        decode_avif(
            &mk(
                1,
                1,
                &[4, 4, 5],
                &base(&[(0, 8, 0, 0), (1, 8, 0, 0), (2, 8, 0, 0)]),
                &pad
            ),
            &budget
        ),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        decode_avif(&mk(1, 1, &[0], &base(&[(0, 16, 0, 1)]), &pad), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    let mut bad_px = base(&[(0, 8, 0, 0), (1, 8, 0, 0), (2, 8, 0, 0)]);
    bad_px.pixel_size = 2;
    assert!(matches!(
        decode_avif(&mk(1, 1, &[4, 5, 6], &bad_px, &pad), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    bad_px.interleave = 0;
    bad_px.pixel_size = 4;
    assert!(matches!(
        decode_avif(&mk(1, 1, &[4, 5, 6], &bad_px, &pad), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    let mut bad_grid = base(&[(0, 8, 0, 0)]);
    bad_grid.tile_cols_minus_one = 1;
    assert!(matches!(
        decode_avif(&mk(5, 4, &[0], &bad_grid, &pad), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    // Truncated by 1 byte & huge row_align_size rejected before allocation.
    assert!(matches!(
        decode_avif(&mk(2, 2, &[0], &base(&[(0, 8, 0, 0)]), &[0; 3]), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    let mut huge_align = base(&[(0, 8, 0, 0)]);
    huge_align.row_align = u32::MAX;
    assert!(matches!(
        decode_avif(&mk(2, 2, &[0], &huge_align, &[0; 4]), &budget),
        Err(ImgError::MalformedContainer { .. } | ImgError::IntegerOverflow { .. })
    ));
    // Tile-count u64 overflow & max_tiles in preflight.
    let mut tile_ovf = base(&[(0, 8, 0, 0)]);
    tile_ovf.tile_cols_minus_one = u32::MAX;
    tile_ovf.tile_rows_minus_one = u32::MAX;
    assert!(matches!(
        check_container_preflight(&mk(2, 2, &[0], &tile_ovf, &pad), &budget),
        Err(ImgError::IntegerOverflow { .. })
    ));
    let mut many_tiles = base(&[(0, 8, 0, 0)]);
    many_tiles.tile_cols_minus_one = 3;
    many_tiles.tile_rows_minus_one = 3;
    let mut tight_tiles = budget.clone();
    tight_tiles.max_tile_count = 4;
    assert!(matches!(
        check_container_preflight(&mk(4, 4, &[0], &many_tiles, &pad), &tight_tiles),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::TileCount,
            ..
        })
    ));
    // Overlapping iloc extent ratio bomb (> 64 KiB output from 1 KiB idat).
    let mut iloc = vec![0x44, 0x00, 0, 1, 0, 1, 0, 1, 0, 0];
    iloc.extend_from_slice(&128u16.to_be_bytes());
    for _ in 0..128 {
        iloc.extend_from_slice(&0u32.to_be_bytes());
        iloc.extend_from_slice(&1024u32.to_be_bytes());
    }
    let mut iinf = 1u16.to_be_bytes().to_vec();
    iinf.extend_from_slice(&infe_v2(1, b"unci"));
    let mut ipco = ispe_box(256, 512);
    ipco.extend_from_slice(&cmpd_box(&[0]));
    ipco.extend_from_slice(&uncc_v0_box(&base(&[(0, 8, 0, 0)])));
    let mut iprp = mp4_box(b"ipco", &ipco);
    iprp.extend_from_slice(&ipma_v0(&[(1, &[(false, 1), (true, 2), (true, 3)])]));
    let mut meta = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    meta.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf));
    meta.extend_from_slice(&full_box(b"iloc", 1, 0, &iloc));
    meta.extend_from_slice(&mp4_box(b"iprp", &iprp));
    meta.extend_from_slice(&mp4_box(b"idat", &[0u8; 1024]));
    let mut bomb = ftyp_box(b"unif", &[]);
    bomb.extend_from_slice(&full_box(b"meta", 0, 0, &meta));
    let mut tight_ratio = budget.clone();
    tight_ratio.max_decompressed_ratio = 4;
    assert!(matches!(
        decode_avif(&bomb, &tight_ratio),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
}

fn solid_img(w: u32, h: u32, fmt: PixelFormat, px: &[u8]) -> DecodedImage {
    let spec = ImageSpec::new(w, h, fmt).unwrap();
    let mut data = Vec::with_capacity((w * h) as usize * px.len());
    for _ in 0..(w * h) {
        data.extend_from_slice(px);
    }
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn extract_av1c(avif: &[u8]) -> Vec<u8> {
    let meta = find_box(avif, b"meta").unwrap();
    let iprp = find_box(&meta[4..], b"iprp").unwrap();
    let ipco = find_box(iprp, b"ipco").unwrap();
    find_box(ipco, b"av1C").unwrap().to_vec()
}

#[test]
fn avis_encode_decode_roundtrip_alpha_loops_icc_and_streaming() {
    let budget = ResourceBudget::default();
    let fast = AvifEncodeOptions {
        quality: 95.0,
        alpha_quality: 95.0,
        speed: 10,
        bit_depth: AvifBitDepth::Eight,
    };
    let mut f0 = solid_img(16, 16, PixelFormat::RGB8, &[220, 30, 30]);
    let fake_icc: Arc<[u8]> = Arc::from(&b"AVIS-TEST-ICC-PROFILE-BYTES"[..]);
    f0.spec.color.icc_profile = Some(fake_icc.clone());
    let f1 = solid_img(16, 16, PixelFormat::RGB8, &[30, 210, 40]);
    let f2 = solid_img(16, 16, PixelFormat::RGB8, &[30, 40, 220]);
    let seq = ImageSequence::from_frames(vec![
        ImageFrame::new(f0.clone()).with_delay_ms(50),
        ImageFrame::new(f1).with_delay_ms(120),
        ImageFrame::new(f2).with_delay_ms(120),
    ])
    .unwrap()
    .with_loop_count(LoopCount::Finite(3));

    let avis = encode_avif_frames_with_options(&seq, fast).unwrap();
    let ftyp = find_box(&avis, b"ftyp").unwrap();
    assert_eq!(&ftyp[0..4], b"avis");
    assert!(ftyp[8..].as_chunks::<4>().0.contains(b"msf1"));
    assert!(find_box(&avis, b"meta").is_some());
    assert!(find_box(&avis, b"moov").is_some());
    assert!(find_box(&avis, b"mdat").is_some());

    let rep = check_container_preflight(&avis, &budget).unwrap();
    assert_eq!(rep.frames, 3);
    assert_eq!((rep.width, rep.height), (Some(16), Some(16)));

    let dec = decode_avif_frames(&avis, &budget).unwrap();
    assert_eq!(dec.frames.len(), 3);
    assert_eq!(dec.loop_count, LoopCount::Finite(3));
    assert_eq!(
        dec.frames.iter().map(|f| f.delay_ms).collect::<Vec<_>>(),
        [50, 120, 120]
    );
    for (frame, want) in dec
        .frames
        .iter()
        .zip([[220u8, 30, 30], [30, 210, 40], [30, 40, 220]])
    {
        assert_eq!(frame.image.spec.format, PixelFormat::RGB8);
        assert_eq!(frame.image.spec.frame_count, 3);
        assert_eq!(
            frame.image.spec.color.icc_profile.as_deref(),
            Some(&fake_icc[..])
        );
        for (c, &w) in want.iter().enumerate() {
            assert!(frame.image.data[c].abs_diff(w) <= 12);
        }
    }

    // Single-frame decode_avif reads shared-offset meta/pitm primary item.
    let primary = decode_avif(&avis, &budget).unwrap();
    assert_eq!(primary.spec.frame_count, 3);
    assert_eq!(primary.data, dec.frames[0].image.data);
    assert_eq!(
        primary.spec.color.icc_profile.as_deref(),
        Some(&fake_icc[..])
    );

    // decode_frames + decode_frames_source (SliceSource & StreamSource) parity.
    let dec_auto = decode_frames(&avis, &budget).unwrap();
    let (dec_slice, _) = decode_frames_source(&SliceSource::new(&avis), &budget).unwrap();
    let (dec_stream, _) =
        decode_frames_source(&StreamSource::new(Cursor::new(avis.clone())), &budget).unwrap();
    for other in [&dec_auto, &dec_slice, &dec_stream] {
        assert_eq!(other.loop_count, dec.loop_count);
        assert_eq!(other.frames.len(), 3);
        for (a, b) in other.frames.iter().zip(&dec.frames) {
            assert_eq!(a.delay_ms, b.delay_ms);
            assert_eq!(a.image.data, b.image.data);
        }
    }

    // Default encode_avif_frames and encode_frames(CodecFormat::Avif) match.
    let one = ImageSequence::from_frames(vec![ImageFrame::new(f0.clone()).with_delay_ms(40)])
        .unwrap()
        .with_loop_count(LoopCount::ONCE);
    assert_eq!(
        encode_avif_frames(&one).unwrap(),
        encode_frames(&one, CodecFormat::Avif).unwrap()
    );

    // Still AVIF wraps as 1-frame LoopCount::ONCE (even with a stray non-visual moov track).
    let still = encode_avif_with_options(&f0.spec, &f0.data, fast).unwrap();
    let still_seq = decode_avif_frames(&still, &budget).unwrap();
    assert_eq!(still_seq.frames.len(), 1);
    assert_eq!(still_seq.loop_count, LoopCount::ONCE);
    let mut still_with_soun = still.clone();
    let mut soun_moov = build_v0_mvhd(1000, 100);
    soun_moov.extend_from_slice(&build_trak_v0(
        1,
        b"soun",
        (0, 0),
        (1000, 100),
        &[],
        &full_box(b"stsz", 0, 0, &u32_list(&[4, 5])),
    ));
    still_with_soun.extend_from_slice(&mp4_box(b"moov", &soun_moov));
    let soun_seq = decode_avif_frames(&still_with_soun, &budget).unwrap();
    assert_eq!(soun_seq.frames.len(), 1);
    assert_eq!(soun_seq.frames[0].image.spec.frame_count, 1);
    assert_eq!(soun_seq.loop_count, LoopCount::ONCE);

    // Mixed-alpha sequence: opaque RGBA, translucent RGBA, RGB -> all 3 decode RGBA8.
    let alpha_seq = ImageSequence::from_frames(vec![
        ImageFrame::new(solid_img(16, 16, PixelFormat::RGBA8, &[200, 50, 50, 255]))
            .with_delay_ms(30),
        ImageFrame::new(solid_img(16, 16, PixelFormat::RGBA8, &[50, 200, 50, 96]))
            .with_delay_ms(60),
        ImageFrame::new(solid_img(16, 16, PixelFormat::RGB8, &[50, 50, 200])).with_delay_ms(90),
    ])
    .unwrap();
    let alpha_avis = encode_avif_frames_with_options(&alpha_seq, fast).unwrap();
    // Infinite loop uses single-pass elst segment_duration (180 ms) + all-1s v1 mvhd/tkhd duration.
    let alpha_moov = find_box(&alpha_avis, b"moov").unwrap();
    let alpha_mvhd = find_box(alpha_moov, b"mvhd").unwrap();
    assert_eq!(&alpha_mvhd[24..32], &u64::MAX.to_be_bytes());
    let alpha_trak = find_box(alpha_moov, b"trak").unwrap();
    let alpha_tkhd = find_box(alpha_trak, b"tkhd").unwrap();
    assert_eq!(&alpha_tkhd[28..36], &u64::MAX.to_be_bytes());
    let alpha_elst = find_box(find_box(alpha_trak, b"edts").unwrap(), b"elst").unwrap();
    assert_eq!(&alpha_elst[0..4], &[1, 0, 0, 1]);
    assert_eq!(&alpha_elst[8..16], &180u64.to_be_bytes());
    // Also verify v1 tkhd INT64_MAX sentinel and single-pass mvhd + 3x tkhd duration.
    let mut patched = alpha_avis.clone();
    let mvhd_pos = patched.windows(4).position(|w| w == b"mvhd").unwrap();
    let tkhd_pos = patched.windows(4).position(|w| w == b"tkhd").unwrap();
    patched[mvhd_pos + 28..mvhd_pos + 36].copy_from_slice(&180u64.to_be_bytes());
    patched[tkhd_pos + 32..tkhd_pos + 40].copy_from_slice(&(i64::MAX as u64).to_be_bytes());
    assert_eq!(
        decode_avif_frames(&patched, &budget).unwrap().loop_count,
        LoopCount::Infinite
    );
    patched[tkhd_pos + 32..tkhd_pos + 40].copy_from_slice(&540u64.to_be_bytes());
    assert_eq!(
        decode_avif_frames(&patched, &budget).unwrap().loop_count,
        LoopCount::Finite(3)
    );
    // Zero-duration Infinite omits edts and still round-trips as Infinite.
    let zero_inf = ImageSequence::from_frames(vec![ImageFrame::new(f0.clone())]).unwrap();
    let zero_inf_avis = encode_avif_frames_with_options(&zero_inf, fast).unwrap();
    let zero_trak = find_box(find_box(&zero_inf_avis, b"moov").unwrap(), b"trak").unwrap();
    assert!(find_box(zero_trak, b"edts").is_none());
    assert_eq!(
        decode_avif_frames(&zero_inf_avis, &budget)
            .unwrap()
            .loop_count,
        LoopCount::Infinite
    );
    let dec_a = decode_avif_frames(&alpha_avis, &budget).unwrap();
    assert_eq!(dec_a.frames.len(), 3);
    assert_eq!(dec_a.loop_count, LoopCount::Infinite);
    for (frame, want_a) in dec_a.frames.iter().zip([255u8, 96, 255]) {
        assert_eq!(frame.image.spec.format, PixelFormat::RGBA8);
        assert_eq!(frame.image.spec.color.alpha, AlphaMode::Straight);
        assert!(frame.image.data[3].abs_diff(want_a) <= 4);
    }
    let primary_a = decode_avif(&alpha_avis, &budget).unwrap();
    assert_eq!(primary_a.spec.format, PixelFormat::RGBA8);
    assert_eq!(primary_a.data[3], 255);

    // Mixed U8 + U16 10-bit sequence exercises multi-entry stsd/stsc.
    let rgb10 = PixelFormat::new(
        ChannelLayout::Rgb,
        SampleType::U16,
        BitDepth::new(10).unwrap(),
        false,
    )
    .unwrap();
    let mut px10 = Vec::new();
    for v in [100u16, 800, 200] {
        px10.extend_from_slice(&v.to_ne_bytes());
    }
    let seq10 = ImageSequence::from_frames(vec![
        ImageFrame::new(solid_img(8, 8, PixelFormat::RGB8, &[200, 40, 40])).with_delay_ms(25),
        ImageFrame::new(solid_img(8, 8, rgb10, &px10)).with_delay_ms(25),
    ])
    .unwrap();
    let opts10 = AvifEncodeOptions {
        bit_depth: AvifBitDepth::Ten,
        ..fast
    };
    let avis10 = encode_avif_frames_with_options(&seq10, opts10).unwrap();
    let dec10 = decode_avif_frames(&avis10, &budget).unwrap();
    assert_eq!(dec10.frames.len(), 2);
    assert_eq!(dec10.frames[1].image.spec.format, rgb10);
    let g10 = u16::from_ne_bytes([dec10.frames[1].image.data[2], dec10.frames[1].image.data[3]]);
    assert!(g10.abs_diff(800) <= 32);
    // Default encode_avif_frames auto-selects 10-bit when any frame is U16 (matching encode_avif).
    let auto10 = decode_avif_frames(&encode_avif_frames(&seq10).unwrap(), &budget).unwrap();
    assert_eq!(auto10.frames[1].image.spec.format, rgb10);

    // LoopCount variants (including O(1) Finite(1_000_000) and zero-duration).
    for lc in [
        LoopCount::Infinite,
        LoopCount::ONCE,
        LoopCount::Finite(5),
        LoopCount::Finite(1_000_000),
    ] {
        let s = one.clone().with_loop_count(lc);
        let b = encode_avif_frames_with_options(&s, fast).unwrap();
        assert!(b.len() < 4096);
        assert_eq!(decode_avif_frames(&b, &budget).unwrap().loop_count, lc);
    }
    let zero_seq = ImageSequence::from_frames(vec![ImageFrame::new(solid_img(
        8,
        8,
        PixelFormat::RGB8,
        &[10, 20, 30],
    ))])
    .unwrap()
    .with_loop_count(LoopCount::Finite(3));
    let zero_b = encode_avif_frames_with_options(&zero_seq, fast).unwrap();
    assert_eq!(
        decode_avif_frames(&zero_b, &budget).unwrap().loop_count,
        LoopCount::Finite(3)
    );
    assert!(matches!(
        encode_avif_frames_with_options(
            &zero_seq.clone().with_loop_count(LoopCount::Finite(2000)),
            fast
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        encode_avif_frames_with_options(&zero_seq.with_loop_count(LoopCount::Finite(0)), fast),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Encoder rejections: offset/sub-canvas, planar, F32, bad quality, budget.
    let off_seq = ImageSequence::new(
        16,
        16,
        vec![ImageFrame::new(solid_img(8, 8, PixelFormat::RGB8, &[0, 0, 0])).with_offset(2, 2)],
    )
    .unwrap();
    assert!(matches!(
        encode_avif_frames_with_options(&off_seq, fast),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let planar = PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap();
    let planar_seq =
        ImageSequence::from_frames(vec![ImageFrame::new(solid_img(4, 4, planar, &[0, 0, 0]))])
            .unwrap();
    assert!(matches!(
        encode_avif_frames_with_options(&planar_seq, fast),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let f32_seq = ImageSequence::from_frames(vec![ImageFrame::new(solid_img(
        4,
        4,
        PixelFormat::RGBA_F32,
        &[0; 16],
    ))])
    .unwrap();
    assert!(matches!(
        encode_avif_frames_with_options(&f32_seq, fast),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        encode_avif_frames_with_options(
            &one,
            AvifEncodeOptions {
                quality: 0.0,
                ..fast
            }
        ),
        Err(ImgError::MalformedContainer { .. })
    ));
    let mut tight_frames = budget.clone();
    tight_frames.max_frames = 1;
    assert!(matches!(
        encode_frames_with_budget(&seq, CodecFormat::Avif, &tight_frames),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        })
    ));
    let mut tight_meta = budget.clone();
    tight_meta.max_metadata_bytes = 32;
    assert!(matches!(
        encode_frames_with_budget(&one, CodecFormat::Avif, &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
}

fn build_v0_mvhd(ts: u32, dur: u32) -> Vec<u8> {
    let mut b = vec![0u8; 96];
    b[8..12].copy_from_slice(&ts.to_be_bytes());
    b[12..16].copy_from_slice(&dur.to_be_bytes());
    b[92..96].copy_from_slice(&3u32.to_be_bytes());
    full_box(b"mvhd", 0, 0, &b)
}

fn build_v0_tkhd(id: u32, dur: u32, w: u16, h: u16) -> Vec<u8> {
    let mut b = vec![0u8; 80];
    b[8..12].copy_from_slice(&id.to_be_bytes());
    b[16..20].copy_from_slice(&dur.to_be_bytes());
    b[72..76].copy_from_slice(&(u32::from(w) << 16).to_be_bytes());
    b[76..80].copy_from_slice(&(u32::from(h) << 16).to_be_bytes());
    full_box(b"tkhd", 0, 1, &b)
}

fn build_v0_mdhd(ts: u32, dur: u32) -> Vec<u8> {
    let mut b = vec![0u8; 20];
    b[8..12].copy_from_slice(&ts.to_be_bytes());
    b[12..16].copy_from_slice(&dur.to_be_bytes());
    full_box(b"mdhd", 0, 0, &b)
}

fn build_av01_stsd(w: u16, h: u16, av1c: &[u8], aux_urn: Option<&[u8]>) -> Vec<u8> {
    let mut vse = vec![0u8; 78];
    vse[6..8].copy_from_slice(&1u16.to_be_bytes());
    vse[24..26].copy_from_slice(&w.to_be_bytes());
    vse[26..28].copy_from_slice(&h.to_be_bytes());
    vse.extend_from_slice(&mp4_box(b"av1C", av1c));
    if let Some(urn) = aux_urn {
        vse.extend_from_slice(&full_box(b"auxi", 0, 0, urn));
    }
    let mut body = 1u32.to_be_bytes().to_vec();
    body.extend_from_slice(&mp4_box(b"av01", &vse));
    full_box(b"stsd", 0, 0, &body)
}

fn build_hdlr_box(handler: &[u8; 4]) -> Vec<u8> {
    let mut b = [0u8; 21];
    b[4..8].copy_from_slice(handler);
    full_box(b"hdlr", 0, 0, &b)
}

fn build_trak_v0(
    id: u32,
    handler: &[u8; 4],
    dims: (u16, u16),
    mdhd: (u32, u32),
    extra_trak: &[u8],
    stbl_body: &[u8],
) -> Vec<u8> {
    let minf = mp4_box(b"minf", &mp4_box(b"stbl", stbl_body));
    let mut mdia = build_v0_mdhd(mdhd.0, mdhd.1);
    mdia.extend_from_slice(&build_hdlr_box(handler));
    mdia.extend_from_slice(&minf);
    let mut trak = build_v0_tkhd(id, mdhd.1, dims.0, dims.1);
    trak.extend_from_slice(extra_trak);
    trak.extend_from_slice(&mp4_box(b"mdia", &mdia));
    mp4_box(b"trak", &trak)
}

fn u32_list(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_be_bytes()).collect()
}

#[test]
fn avis_without_meta_co64_vide_v0_prem_and_elst_variants() {
    let budget = ResourceBudget::default();
    let fast = AvifEncodeOptions {
        quality: 90.0,
        alpha_quality: 90.0,
        speed: 10,
        bit_depth: AvifBitDepth::Eight,
    };
    let still = encode_avif_with_options(
        &ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap(),
        &[180u8, 60, 40].repeat(64),
        fast,
    )
    .unwrap();
    let obu = extract_mdat_payload(&still);
    let av1c = extract_av1c(&still);
    let obu_len = obu.len() as u32;

    let ftyp = ftyp_box(b"avis", &[*b"msf1"]);
    let mdat = mp4_box(b"mdat", &obu);
    let obu_off = (ftyp.len() + 8) as u64;

    let make_avis = |elst: Option<Vec<u8>>, with_prem_alpha: bool| -> Vec<u8> {
        let mut co64 = 2u32.to_be_bytes().to_vec();
        co64.extend_from_slice(&obu_off.to_be_bytes());
        co64.extend_from_slice(&obu_off.to_be_bytes());
        let mut stbl = build_av01_stsd(8, 8, &av1c, None);
        stbl.extend_from_slice(&full_box(b"stts", 0, 0, &u32_list(&[2, 1, 3000, 1, 4500])));
        stbl.extend_from_slice(&full_box(b"stsc", 0, 0, &u32_list(&[1, 1, 1, 1])));
        stbl.extend_from_slice(&full_box(b"stsz", 0, 0, &u32_list(&[obu_len, 2])));
        stbl.extend_from_slice(&full_box(b"co64", 0, 0, &co64));
        let mut extra = Vec::new();
        if let Some(e) = elst {
            extra.extend_from_slice(&mp4_box(b"edts", &e));
        }
        if with_prem_alpha {
            extra.extend_from_slice(&mp4_box(b"tref", &mp4_box(b"prem", &2u32.to_be_bytes())));
        }
        let mut moov = build_v0_mvhd(90_000, 7500);
        moov.extend_from_slice(&build_trak_v0(
            1,
            b"vide",
            (8, 8),
            (90_000, 7500),
            &extra,
            &stbl,
        ));
        if with_prem_alpha {
            let mut astbl = build_av01_stsd(
                8,
                8,
                &av1c,
                Some(b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0"),
            );
            astbl.extend_from_slice(&full_box(b"stts", 0, 0, &u32_list(&[1, 2, 3750])));
            astbl.extend_from_slice(&full_box(b"stsc", 0, 0, &u32_list(&[1, 1, 1, 1])));
            astbl.extend_from_slice(&full_box(b"stsz", 0, 0, &u32_list(&[obu_len, 2])));
            astbl.extend_from_slice(&full_box(b"co64", 0, 0, &co64));
            let tref = mp4_box(b"tref", &mp4_box(b"auxl", &1u32.to_be_bytes()));
            moov.extend_from_slice(&build_trak_v0(
                2,
                b"auxv",
                (8, 8),
                (90_000, 7500),
                &tref,
                &astbl,
            ));
        }
        let mut out = ftyp.clone();
        out.extend_from_slice(&mdat);
        out.extend_from_slice(&mp4_box(b"moov", &moov));
        out
    };

    // No meta, no elst -> Infinite; 90 kHz deltas 3000 -> 33 ms, 4500 -> 50 ms.
    let no_elst = make_avis(None, false);
    let seq = decode_avif_frames(&no_elst, &budget).unwrap();
    assert_eq!(seq.loop_count, LoopCount::Infinite);
    assert_eq!(
        seq.frames.iter().map(|f| f.delay_ms).collect::<Vec<_>>(),
        [33, 50]
    );

    // Tight budget fits 1 frame (8*8*4=256 preflight, 192 RGB) but not 2 frames (384 RGB).
    let mut one_frame_budget = budget.clone();
    one_frame_budget.max_live_bytes = 300;
    let f0 = decode_avif(&no_elst, &one_frame_budget).unwrap();
    assert_eq!(f0.spec.frame_count, 2);
    assert_eq!(f0.data, seq.frames[0].image.data);
    assert!(matches!(
        decode_avif_frames(&no_elst, &one_frame_budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    // elst v0 flags=0 with 2 entries -> Finite(2); flags=1 seg_dur=0 -> Infinite.
    let elst2 = full_box(
        b"elst",
        0,
        0,
        &u32_list(&[2, 7500, 0, 0x0001_0000, 7500, 0, 0x0001_0000]),
    );
    assert_eq!(
        decode_avif_frames(&make_avis(Some(elst2), false), &budget)
            .unwrap()
            .loop_count,
        LoopCount::Finite(2)
    );
    let elst_inf = full_box(b"elst", 0, 1, &u32_list(&[1, 0, 0, 0x0001_0000]));
    let prem_seq = decode_avif_frames(&make_avis(Some(elst_inf), true), &budget).unwrap();
    assert_eq!(prem_seq.loop_count, LoopCount::Infinite);
    assert_eq!(prem_seq.frames[0].image.spec.format, PixelFormat::RGBA8);
    assert_eq!(
        prem_seq.frames[0].image.spec.color.alpha,
        AlphaMode::Premultiplied
    );

    // elst v0 flags=1 seg_dur=7500 with v0 tkhd all-1s (u32::MAX) -> Infinite,
    // and v0 tkhd 3*7500 (while mvhd stays 7500) -> Finite(3).
    let elst_rep = full_box(b"elst", 0, 1, &u32_list(&[1, 7500, 0, 0x0001_0000]));
    let mut v0_rep = make_avis(Some(elst_rep), false);
    let tkhd_pos = v0_rep.windows(4).position(|w| w == b"tkhd").unwrap();
    v0_rep[tkhd_pos + 24..tkhd_pos + 28].copy_from_slice(&u32::MAX.to_be_bytes());
    assert_eq!(
        decode_avif_frames(&v0_rep, &budget).unwrap().loop_count,
        LoopCount::Infinite
    );
    v0_rep[tkhd_pos + 24..tkhd_pos + 28].copy_from_slice(&(7500u32 * 3).to_be_bytes());
    assert_eq!(
        decode_avif_frames(&v0_rep, &budget).unwrap().loop_count,
        LoopCount::Finite(3)
    );
}

#[test]
fn avis_adversarial_sample_tables_and_budgets() {
    let budget = ResourceBudget::default();
    let ftyp = ftyp_box(b"avis", &[*b"msf1"]);
    let mdat = mp4_box(b"mdat", &[0u8; 16]);
    let data_off = (ftyp.len() + 8) as u32;
    let dummy_av1c = [0x81u8, 0x00, 0x0C, 0x00];
    let stsd = build_av01_stsd(8, 8, &dummy_av1c, None);

    let wrap = |mvhd_ts: u32, mdhd_ts: u32, track_id: u32, stbl_parts: &[Vec<u8>]| -> Vec<u8> {
        let stbl: Vec<u8> = stbl_parts.iter().flatten().copied().collect();
        let mut moov = build_v0_mvhd(mvhd_ts, 100);
        moov.extend_from_slice(&build_trak_v0(
            track_id,
            b"pict",
            (8, 8),
            (mdhd_ts, 100),
            &[],
            &stbl,
        ));
        let mut out = ftyp.clone();
        out.extend_from_slice(&mdat);
        out.extend_from_slice(&mp4_box(b"moov", &moov));
        out
    };
    let ok_stts = full_box(b"stts", 0, 0, &u32_list(&[1, 1, 10]));
    let ok_stsc = full_box(b"stsc", 0, 0, &u32_list(&[1, 1, 1, 1]));
    let ok_stsz = full_box(b"stsz", 0, 0, &u32_list(&[8, 1]));
    let ok_stco = full_box(b"stco", 0, 0, &u32_list(&[1, data_off]));

    // sample_count > max_frames
    let mut cap = budget.clone();
    cap.max_frames = 4;
    let too_many = wrap(
        1000,
        1000,
        1,
        &[
            stsd.clone(),
            ok_stts.clone(),
            ok_stsc.clone(),
            full_box(b"stsz", 0, 0, &u32_list(&[0, 10_000])),
            ok_stco.clone(),
        ],
    );
    assert!(matches!(
        decode_avif_frames(&too_many, &cap),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        })
    ));

    // Deceptive/malformed stsz, stts, stsc, stco, co64, timescales, track_id
    let mut bad_co64 = 1u32.to_be_bytes().to_vec();
    bad_co64.extend_from_slice(&u64::MAX.to_be_bytes());
    let malformed_cases = [
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                ok_stsc.clone(),
                full_box(b"stsz", 0, 0, &u32_list(&[0, 4])), // truncated variable stsz
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                ok_stsc.clone(),
                full_box(b"stsz", 0, 0, &u32_list(&[u32::MAX, 1])),
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                ok_stsc.clone(),
                full_box(b"stsz", 0, 0, &u32_list(&[0, 1, 0])), // zero-byte sample
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                full_box(b"stts", 0, 0, &u32_list(&[1, 2, 10])), // stts != stsz
                ok_stsc.clone(),
                ok_stsz.clone(),
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                full_box(b"stsc", 0, 0, &u32_list(&[1, 2, 1, 1])), // first_chunk != 1
                ok_stsz.clone(),
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                full_box(b"stsc", 0, 0, &u32_list(&[1, 1, 0, 1])), // samples_per_chunk == 0
                ok_stsz.clone(),
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                full_box(b"stsc", 0, 0, &u32_list(&[1, 1, u32::MAX, 1])), // huge spc
                ok_stsz.clone(),
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                full_box(b"stsc", 0, 0, &u32_list(&[1, 1, 1, 2])), // OOB desc_idx
                ok_stsz.clone(),
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                ok_stsc.clone(),
                ok_stsz.clone(),
                full_box(b"co64", 0, 0, &bad_co64),
            ],
        ),
        wrap(
            1000,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                ok_stsc.clone(),
                ok_stsz.clone(),
                ok_stco.clone(),
                full_box(b"co64", 0, 0, &bad_co64), // duplicate stco + co64
            ],
        ),
        wrap(
            0,
            1000,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                ok_stsc.clone(),
                ok_stsz.clone(),
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            0,
            1,
            &[
                stsd.clone(),
                ok_stts.clone(),
                ok_stsc.clone(),
                ok_stsz.clone(),
                ok_stco.clone(),
            ],
        ),
        wrap(
            1000,
            1000,
            0,
            &[
                stsd.clone(),
                ok_stts.clone(),
                ok_stsc.clone(),
                ok_stsz.clone(),
                ok_stco.clone(),
            ],
        ),
    ];
    for (i, case) in malformed_cases.iter().enumerate() {
        let err = decode_avif_frames(case, &budget).unwrap_err();
        assert!(
            matches!(err, ImgError::MalformedContainer { .. }),
            "case {i} got {err:?}"
        );
    }

    // stts delay_ms overflow
    let delay_ovf = wrap(
        1000,
        1,
        1,
        &[
            stsd.clone(),
            full_box(b"stts", 0, 0, &u32_list(&[1, 1, u32::MAX])),
            ok_stsc.clone(),
            ok_stsz.clone(),
            ok_stco.clone(),
        ],
    );
    assert!(matches!(
        decode_avif_frames(&delay_ovf, &budget),
        Err(ImgError::IntegerOverflow { .. })
    ));

    // stts sample_count overflow / budget
    let stts_ovf = wrap(
        1000,
        1000,
        1,
        &[
            stsd.clone(),
            full_box(b"stts", 0, 0, &u32_list(&[2, u32::MAX, 1, 1, 1])),
            ok_stsc.clone(),
            ok_stsz.clone(),
            ok_stco.clone(),
        ],
    );
    assert!(matches!(
        decode_avif_frames(&stts_ovf, &budget),
        Err(ImgError::BudgetExceeded { .. } | ImgError::IntegerOverflow { .. })
    ));

    // Missing moov, empty moov, duplicate moov, duplicate track_id
    assert!(matches!(
        decode_avif_frames(&ftyp, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    let mut empty_moov = ftyp.clone();
    empty_moov.extend_from_slice(&mp4_box(b"moov", &build_v0_mvhd(1000, 0)));
    assert!(matches!(
        decode_avif_frames(&empty_moov, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    let mut dup_moov = empty_moov.clone();
    dup_moov.extend_from_slice(&mp4_box(b"moov", &build_v0_mvhd(1000, 0)));
    assert!(matches!(
        decode_avif_frames(&dup_moov, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    let ok_stbl: Vec<u8> = [
        stsd.clone(),
        ok_stts.clone(),
        ok_stsc.clone(),
        ok_stsz.clone(),
        ok_stco.clone(),
    ]
    .concat();
    let mut dup_tid_moov = build_v0_mvhd(1000, 10);
    dup_tid_moov.extend_from_slice(&build_trak_v0(
        1,
        b"pict",
        (8, 8),
        (1000, 10),
        &[],
        &ok_stbl,
    ));
    dup_tid_moov.extend_from_slice(&build_trak_v0(
        1,
        b"auxv",
        (8, 8),
        (1000, 10),
        &[],
        &ok_stbl,
    ));
    let mut dup_tid = ftyp.clone();
    dup_tid.extend_from_slice(&mdat);
    dup_tid.extend_from_slice(&mp4_box(b"moov", &dup_tid_moov));
    assert!(matches!(
        decode_avif_frames(&dup_tid, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Alpha track sample-count mismatch and dimension mismatch.
    let alpha_urn = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0";
    let tref = mp4_box(b"tref", &mp4_box(b"auxl", &1u32.to_be_bytes()));
    for (adims, acount) in [((8u16, 8u16), 2u32), ((4, 4), 1)] {
        let mut astbl = build_av01_stsd(adims.0, adims.1, &dummy_av1c, Some(alpha_urn));
        astbl.extend_from_slice(&full_box(b"stts", 0, 0, &u32_list(&[1, acount, 10])));
        astbl.extend_from_slice(&full_box(b"stsc", 0, 0, &u32_list(&[1, 1, acount, 1])));
        astbl.extend_from_slice(&full_box(b"stsz", 0, 0, &u32_list(&[4, acount])));
        astbl.extend_from_slice(&ok_stco);
        let mut m = build_v0_mvhd(1000, 10);
        m.extend_from_slice(&build_trak_v0(
            1,
            b"pict",
            (8, 8),
            (1000, 10),
            &[],
            &ok_stbl,
        ));
        m.extend_from_slice(&build_trak_v0(2, b"auxv", adims, (1000, 10), &tref, &astbl));
        let mut f = ftyp.clone();
        f.extend_from_slice(&mdat);
        f.extend_from_slice(&mp4_box(b"moov", &m));
        let err = decode_avif_frames(&f, &budget).unwrap_err();
        assert!(
            matches!(err, ImgError::MalformedContainer { .. }),
            "alpha mismatch ({adims:?}, {acount}) got {err:?}"
        );
    }

    // Fragmented mvex + 0 samples -> UnsupportedFeature; hvc1 sample entry -> UnsupportedFeature.
    let zero_stbl: Vec<u8> = [
        stsd,
        full_box(b"stts", 0, 0, &u32_list(&[0])),
        full_box(b"stsc", 0, 0, &u32_list(&[0])),
        full_box(b"stsz", 0, 0, &u32_list(&[0, 0])),
        full_box(b"stco", 0, 0, &u32_list(&[0])),
    ]
    .concat();
    let mut frag_moov = build_v0_mvhd(1000, 0);
    frag_moov.extend_from_slice(&mp4_box(b"mvex", &[]));
    frag_moov.extend_from_slice(&build_trak_v0(
        1,
        b"pict",
        (8, 8),
        (1000, 0),
        &[],
        &zero_stbl,
    ));
    let mut frag = ftyp.clone();
    frag.extend_from_slice(&mp4_box(b"moov", &frag_moov));
    assert!(matches!(
        decode_avif_frames(&frag, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    let mut hvc1_body = 1u32.to_be_bytes().to_vec();
    hvc1_body.extend_from_slice(&mp4_box(b"hvc1", &[0u8; 78]));
    let hvc1 = wrap(
        1000,
        1000,
        1,
        &[
            full_box(b"stsd", 0, 0, &hvc1_body),
            ok_stts,
            ok_stsc,
            ok_stsz,
            ok_stco,
        ],
    );
    assert!(matches!(
        decode_avif_frames(&hvc1, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Cumulative decompression-ratio bomb rejected BEFORE decoding dummy OBU bytes.
    let big_stsd = build_av01_stsd(256, 256, &dummy_av1c, None);
    let ratio_bomb = wrap(
        1000,
        1000,
        1,
        &[
            big_stsd,
            full_box(b"stts", 0, 0, &u32_list(&[1, 1, 10])),
            full_box(b"stsc", 0, 0, &u32_list(&[1, 1, 1, 1])),
            full_box(b"stsz", 0, 0, &u32_list(&[8, 1])),
            full_box(b"stco", 0, 0, &u32_list(&[1, data_off])),
        ],
    );
    let mut tight_ratio = budget.clone();
    tight_ratio.max_decompressed_ratio = 4;
    assert!(matches!(
        decode_avif_frames(&ratio_bomb, &tight_ratio),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));

    // Per-sample max_chunk_bytes and aliased stco/co64 sample-byte amplification
    // rejected BEFORE scanning/decoding dummy OBU bytes (0x80 forbidden bit would
    // fail with MalformedContainer if precheck_av1_obus were ever reached).
    let sample_len = 4096u32;
    let pad_mdat = mp4_box(b"mdat", &vec![0x80u8; sample_len as usize]);
    let pad_off = (ftyp.len() + 8) as u32;
    let tiny_stsd = build_av01_stsd(1, 1, &dummy_av1c, None);
    let make_aliased = |count: u32, use_co64: bool| -> Vec<u8> {
        let chunk_box = if use_co64 {
            let mut body = count.to_be_bytes().to_vec();
            for _ in 0..count {
                body.extend_from_slice(&u64::from(pad_off).to_be_bytes());
            }
            full_box(b"co64", 0, 0, &body)
        } else {
            let mut vals = vec![count];
            vals.resize(count as usize + 1, pad_off);
            full_box(b"stco", 0, 0, &u32_list(&vals))
        };
        let stbl: Vec<u8> = [
            tiny_stsd.clone(),
            full_box(b"stts", 0, 0, &u32_list(&[1, count, 10])),
            full_box(b"stsc", 0, 0, &u32_list(&[1, 1, 1, 1])),
            full_box(b"stsz", 0, 0, &u32_list(&[sample_len, count])),
            chunk_box,
        ]
        .into_iter()
        .flatten()
        .collect();
        let mut moov = build_v0_mvhd(1000, count * 10);
        moov.extend_from_slice(&build_trak_v0(
            1,
            b"pict",
            (1, 1),
            (1000, count * 10),
            &[],
            &stbl,
        ));
        let mut out = ftyp.clone();
        out.extend_from_slice(&pad_mdat);
        out.extend_from_slice(&mp4_box(b"moov", &moov));
        out
    };
    let mut tight_chunk = budget.clone();
    tight_chunk.max_chunk_bytes = 1024;
    for use_co64 in [false, true] {
        let single = make_aliased(1, use_co64);
        assert!(matches!(
            decode_avif_frames(&single, &tight_chunk),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::ChunkBytes,
                ..
            })
        ));
        assert!(matches!(
            decode_avif(&single, &tight_chunk),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::ChunkBytes,
                ..
            })
        ));

        // 32 x 4 KiB = 128 KiB aliased samples in ~4.7 KiB 1x1 avis (only 96 B decoded pixels).
        let aliased = make_aliased(32, use_co64);
        let mut tight_read = budget.clone();
        tight_read.max_bytes_read = 16 * 1024;
        assert!(matches!(
            decode_avif_frames(&aliased, &tight_read),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::BytesRead,
                ..
            })
        ));
        assert!(matches!(
            decode_avif_frames(&aliased, &tight_ratio),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::DecompressedRatio,
                ..
            })
        ));
    }

    // Cumulative moov table_bytes across multiple tracks cannot exceed max_live_bytes.
    let mut multi_moov = build_v0_mvhd(1000, 10);
    let mut stco_vals = vec![64u32];
    stco_vals.resize(65, data_off);
    let stco_512 = full_box(b"stco", 0, 0, &u32_list(&stco_vals)); // 64 * 8 = 512 B each
    for tid in 1..=3u32 {
        multi_moov.extend_from_slice(&build_trak_v0(
            tid,
            b"pict",
            (1, 1),
            (1000, 10),
            &[],
            &stco_512,
        ));
    }
    let mut multi_file = ftyp.clone();
    multi_file.extend_from_slice(&mdat);
    multi_file.extend_from_slice(&mp4_box(b"moov", &multi_moov));
    let mut tight_tables = budget.clone();
    tight_tables.max_live_bytes = 1024;
    assert!(matches!(
        decode_avif_frames(&multi_file, &tight_tables),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    // Multi-entry auxv stsd mixing an alpha entry with a non-alpha entry is rejected.
    let alpha_stsd_1 = build_av01_stsd(
        1,
        1,
        &dummy_av1c,
        Some(b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"),
    );
    let mut mixed_stsd_body = 2u32.to_be_bytes().to_vec();
    mixed_stsd_body.extend_from_slice(&alpha_stsd_1[16..]);
    mixed_stsd_body.extend_from_slice(&tiny_stsd[16..]);
    let color_stbl: Vec<u8> = [
        tiny_stsd,
        full_box(b"stts", 0, 0, &u32_list(&[1, 1, 10])),
        full_box(b"stsc", 0, 0, &u32_list(&[1, 1, 1, 1])),
        full_box(b"stsz", 0, 0, &u32_list(&[8, 1])),
        full_box(b"stco", 0, 0, &u32_list(&[1, data_off])),
    ]
    .into_iter()
    .flatten()
    .collect();
    let alpha_stbl: Vec<u8> = [
        full_box(b"stsd", 0, 0, &mixed_stsd_body),
        full_box(b"stts", 0, 0, &u32_list(&[1, 1, 10])),
        full_box(b"stsc", 0, 0, &u32_list(&[1, 1, 1, 2])),
        full_box(b"stsz", 0, 0, &u32_list(&[8, 1])),
        full_box(b"stco", 0, 0, &u32_list(&[1, data_off])),
    ]
    .into_iter()
    .flatten()
    .collect();
    let mut mixed_moov = build_v0_mvhd(1000, 10);
    mixed_moov.extend_from_slice(&build_trak_v0(
        1,
        b"pict",
        (1, 1),
        (1000, 10),
        &[],
        &color_stbl,
    ));
    mixed_moov.extend_from_slice(&build_trak_v0(
        2,
        b"auxv",
        (1, 1),
        (1000, 10),
        &mp4_box(b"tref", &mp4_box(b"auxl", &1u32.to_be_bytes())),
        &alpha_stbl,
    ));
    let mut mixed_file = ftyp.clone();
    mixed_file.extend_from_slice(&mdat);
    mixed_file.extend_from_slice(&mp4_box(b"moov", &mixed_moov));
    let mixed_err = decode_avif_frames(&mixed_file, &budget).unwrap_err();
    assert!(
        matches!(mixed_err, ImgError::MalformedContainer { .. })
            && mixed_err.to_string().contains("non-alpha sample entry"),
        "unexpected error: {mixed_err:?}"
    );

    // HEIC rejected by decode_frames_source.
    let heic = ftyp_box(b"heic", &[*b"mif1"]);
    assert!(matches!(
        decode_frames_source(&StreamSource::new(Cursor::new(heic)), &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}
