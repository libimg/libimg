#![cfg(feature = "avif")]
#![forbid(unsafe_code)]

use libimg_codec::{
    AvifBitDepth, AvifEncodeOptions, CodecFormat, DecodedImage, check_container_preflight,
    decode_auto, decode_avif, encode_avif, encode_avif_with_options, encode_format, is_avif_brand,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, DecodeCapabilities, ImageSpec, ImgError,
    PixelFormat, ResourceBudget, SampleType,
};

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
