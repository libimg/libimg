#![cfg(all(feature = "pnm", feature = "qoi"))]

use image::ImageFormat;
use libimg_codec::{
    ContainerKind, decode_pnm, decode_qoi, encode_pam, encode_pnm, encode_qoi, sniff_container,
};
use libimg_core::{
    BitDepth, ChannelLayout, ColorInfo, ImageSpec, ImgError, PixelFormat, ResourceBudget,
    SampleType, TransferFn,
};
use libimg_testkit::fuzz::assert_rejected_safely;
use libimg_testkit::generators::SplitMix64;

#[test]
fn pnm_all_7_formats_comments_odd_dims_and_image_differential() {
    // 1. P1 (ASCII PBM) & P4 (Binary PBM) across non-8-multiple widths (`1x1`, `5x3`, `9x4`, `16x8`).
    for (w, h) in [(1u32, 1u32), (5, 3), (9, 4), (16, 8)] {
        let mut p1 = format!("P1\n# header comment\n{w} # inline\n{h}\n").into_bytes();
        let row_bytes = (w as usize).div_ceil(8);
        let mut p4 = format!("P4\n# p4 comment\n{w} {h}\n").into_bytes();
        let mut rng = SplitMix64::new(0x9001 + u64::from(w) * 17 + u64::from(h));
        for y in 0..h {
            let mut row = vec![0u8; row_bytes];
            for x in 0..w {
                let bit = ((rng.next_u8() ^ ((x + y) as u8)) & 1) != 0;
                p1.extend_from_slice(if bit { b"1 " } else { b"0 " });
                if bit {
                    row[(x as usize) / 8] |= 0x80 >> ((x as usize) % 8);
                }
            }
            p1.push(b'\n');
            p4.extend_from_slice(&row);
        }

        let d_p1 = decode_pnm(&p1, &ResourceBudget::default()).unwrap();
        let d_p4 = decode_pnm(&p4, &ResourceBudget::default()).unwrap();
        assert_eq!(d_p1.spec.format, PixelFormat::GRAY8);
        assert_eq!(d_p1.data, d_p4.data, "P1 vs P4 mismatch on {w}x{h}");

        let ext = image::load_from_memory_with_format(&p4, ImageFormat::Pnm).unwrap();
        assert_eq!(
            d_p4.data,
            ext.to_luma8().into_raw(),
            "P4 vs image crate mismatch on {w}x{h}"
        );
    }

    // 2. P2 (ASCII PGM) & P5 (Binary PGM) for `maxval` in {15, 255, 65535}.
    for (maxval, w, h) in [(15u32, 7u32, 5u32), (255, 11, 7), (65535, 9, 5)] {
        let mut rng = SplitMix64::new(0xD555 + u64::from(maxval));
        let mut p2 = format!("P2\n# gray comment\n{w} {h}\n{maxval}\n").into_bytes();
        let mut p5 = format!("P5\n{w} {h}\n{maxval}\n").into_bytes();
        for _ in 0..(w * h) {
            let v = if maxval <= 255 {
                u32::from(rng.next_u8()) % (maxval + 1)
            } else {
                u32::from(rng.next_u32() as u16)
            };
            p2.extend_from_slice(format!("{v} ").as_bytes());
            if maxval <= 255 {
                p5.push(v as u8);
            } else {
                p5.extend_from_slice(&(v as u16).to_be_bytes());
            }
        }
        let d_p2 = decode_pnm(&p2, &ResourceBudget::default()).unwrap();
        let d_p5 = decode_pnm(&p5, &ResourceBudget::default()).unwrap();
        assert_eq!(d_p2.data, d_p5.data, "P2 vs P5 mismatch maxval={maxval}");

        let ext = image::load_from_memory_with_format(&p5, ImageFormat::Pnm).unwrap();
        if maxval <= 255 {
            assert_eq!(d_p5.spec.format, PixelFormat::GRAY8);
            assert_eq!(d_p5.data, ext.to_luma8().into_raw());
        } else {
            assert_eq!(d_p5.spec.format, PixelFormat::GRAY16);
            let ext_bytes: Vec<u8> = ext
                .to_luma16()
                .into_raw()
                .into_iter()
                .flat_map(u16::to_ne_bytes)
                .collect();
            assert_eq!(d_p5.data, ext_bytes);
        }
    }

    // 3. P3 (ASCII PPM) & P6 (Binary PPM) + `encode_pnm` round-trip.
    let rgb16_fmt =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap();
    for (maxval, w, h) in [(31u32, 7u32, 4u32), (255, 13, 9), (65535, 8, 6)] {
        let mut rng = SplitMix64::new(0xC666 + u64::from(maxval));
        let mut p3 = format!("P3\n# rgb comment\n{w} {h}\n{maxval}\n").into_bytes();
        let mut p6 = format!("P6\n{w} {h}\n{maxval}\n").into_bytes();
        for _ in 0..(w * h * 3) {
            let v = if maxval <= 255 {
                u32::from(rng.next_u8()) % (maxval + 1)
            } else {
                u32::from(rng.next_u32() as u16)
            };
            p3.extend_from_slice(format!("{v}\t").as_bytes());
            if maxval <= 255 {
                p6.push(v as u8);
            } else {
                p6.extend_from_slice(&(v as u16).to_be_bytes());
            }
        }
        let d_p3 = decode_pnm(&p3, &ResourceBudget::default()).unwrap();
        let d_p6 = decode_pnm(&p6, &ResourceBudget::default()).unwrap();
        assert_eq!(d_p3.data, d_p6.data, "P3 vs P6 mismatch maxval={maxval}");

        let ext = image::load_from_memory_with_format(&p6, ImageFormat::Pnm).unwrap();
        if maxval <= 255 {
            assert_eq!(d_p6.spec.format, PixelFormat::RGB8);
            assert_eq!(d_p6.data, ext.to_rgb8().into_raw());
        } else {
            assert_eq!(d_p6.spec.format, rgb16_fmt);
            let ext_bytes: Vec<u8> = ext
                .to_rgb16()
                .into_raw()
                .into_iter()
                .flat_map(u16::to_ne_bytes)
                .collect();
            assert_eq!(d_p6.data, ext_bytes);
        }

        if maxval == 255 || maxval == 65535 {
            let enc = encode_pnm(&d_p6.spec, &d_p6.data).unwrap();
            let rt = decode_pnm(&enc, &ResourceBudget::default()).unwrap();
            assert_eq!(rt.data, d_p6.data);
        }
    }

    // 4. P7 (PAM) across GRAYSCALE, GRAYSCALE_ALPHA, RGB, RGB_ALPHA at 8-bit and 16-bit.
    let graya8 = PixelFormat::new(
        ChannelLayout::GrayAlpha,
        SampleType::U8,
        BitDepth::B8,
        false,
    )
    .unwrap();
    let graya16 = PixelFormat::new(
        ChannelLayout::GrayAlpha,
        SampleType::U16,
        BitDepth::B16,
        false,
    )
    .unwrap();
    for fmt in [
        PixelFormat::GRAY8,
        graya8,
        PixelFormat::RGB8,
        PixelFormat::RGBA8,
        PixelFormat::GRAY16,
        graya16,
        rgb16_fmt,
        PixelFormat::RGBA16,
    ] {
        let spec = ImageSpec::new(7, 5, fmt).unwrap();
        let bytes_len = spec.buffer_bytes().unwrap();
        let mut rng = SplitMix64::new(0x7007 ^ (bytes_len as u64));
        let raw: Vec<u8> = (0..bytes_len).map(|_| rng.next_u8()).collect();
        let pam = encode_pam(&spec, &raw).unwrap();
        assert_eq!(sniff_container(&pam), ContainerKind::Pnm);
        let dec = decode_pnm(&pam, &ResourceBudget::default()).unwrap();
        assert_eq!(dec.spec.format, fmt);
        assert_eq!(dec.data, raw);
    }

    // 5. Reject malformed PNM headers (`maxval == 0`, `maxval > 65535`, DEPTH 0, missing ENDHDR, truncated).
    assert_rejected_safely(
        decode_pnm(b"P5\n4 4\n0\n\0\0\0\0", &ResourceBudget::default()),
        "maxval 0",
    );
    assert_rejected_safely(
        decode_pnm(b"P6\n4 4\n65536\n", &ResourceBudget::default()),
        "maxval 65536",
    );
    assert_rejected_safely(
        decode_pnm(
            b"P7\nWIDTH 2\nHEIGHT 2\nDEPTH 0\nMAXVAL 255\nENDHDR\n",
            &ResourceBudget::default(),
        ),
        "PAM DEPTH 0",
    );
    assert_rejected_safely(
        decode_pnm(
            b"P7\nWIDTH 2\nHEIGHT 2\nDEPTH 1\nMAXVAL 255\n1234",
            &ResourceBudget::default(),
        ),
        "PAM missing ENDHDR",
    );
    assert_rejected_safely(
        decode_pnm(b"P6\n4 4\n255\n123", &ResourceBudget::default()),
        "truncated P6",
    );
}

#[test]
fn qoi_all_opcodes_run_62_boundary_tail_marker_and_image_differential() {
    // Craft an RGBA8 stream exercising every QOI opcode:
    // - QOI_OP_RUN of 62 identical pixels (max run = 62 -> byte 0xFE? No, 62 -> 0xC0 | 61 = 0xFD; 63 would collide with RGB!)
    //   Followed by 65 identical pixels (forces split: 62 + 3)
    // - QOI_OP_DIFF (`dr/dg/db in -2..=1`, same alpha)
    // - QOI_OP_LUMA (`dg in -32..=31`, `dr_dg/db_dg in -8..=7`)
    // - QOI_OP_INDEX (repeat earlier pixel already in 64-entry hash table)
    // - QOI_OP_RGB (large color jump, same alpha)
    // - QOI_OP_RGBA (alpha change)
    let mut pixels: Vec<[u8; 4]> = Vec::new();
    // 62 black-opaque pixels -> exact max OP_RUN(62) without RGB collision (0xFE)
    pixels.extend(std::iter::repeat_n([0, 0, 0, 255], 62));
    // 65 grey pixels -> splits into 1 RGB/DIFF + OP_RUN(62) + OP_RUN(2)
    pixels.extend(std::iter::repeat_n([100, 100, 100, 255], 65));
    // QOI_OP_DIFF: (-1, +1, 0)
    pixels.push([99, 101, 100, 255]);
    // QOI_OP_LUMA: dg=+10, dr_dg=-3 (+7), db_dg=+4 (+14)
    pixels.push([106, 111, 114, 255]);
    // QOI_OP_INDEX: back to [0, 0, 0, 255] which is in hash slot
    pixels.push([0, 0, 0, 255]);
    // QOI_OP_RGB: big jump, alpha=255
    pixels.push([250, 12, 200, 255]);
    // QOI_OP_RGBA: alpha change
    pixels.push([250, 12, 200, 128]);

    let w = pixels.len() as u32;
    let raw: Vec<u8> = pixels.iter().flatten().copied().collect();
    let mut spec = ImageSpec::new(w, 1, PixelFormat::RGBA8).unwrap();
    spec.color = ColorInfo {
        transfer: TransferFn::Linear,
        ..ColorInfo::srgb()
    };

    let qoi = encode_qoi(&spec, &raw).unwrap();
    assert_eq!(sniff_container(&qoi), ContainerKind::Qoi);
    assert_eq!(&qoi[qoi.len() - 8..], &[0, 0, 0, 0, 0, 0, 0, 1]);

    let dec = decode_qoi(&qoi, &ResourceBudget::default()).unwrap();
    assert_eq!(dec.spec.color.transfer, TransferFn::Linear);
    assert_eq!(dec.data, raw);

    // Differential oracle against `image` crate QOI decoder.
    let ext = image::load_from_memory_with_format(&qoi, ImageFormat::Qoi).unwrap();
    assert_eq!(dec.data, ext.to_rgba8().into_raw());

    // Corrupt 8-byte end marker (`0x00*7 + 0x01` -> `0x00*8`) must be rejected.
    let mut bad_tail = qoi.clone();
    *bad_tail.last_mut().unwrap() = 0x00;
    let err = decode_qoi(&bad_tail, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));

    // Overlong QOI_OP_RUN exceeding declared pixel count must be rejected.
    let mut over_run = b"qoif".to_vec();
    over_run.extend_from_slice(&1u32.to_be_bytes());
    over_run.extend_from_slice(&1u32.to_be_bytes());
    over_run.extend_from_slice(&[3, 0, 0xC1, 0, 0, 0, 0, 0, 0, 0, 1]); // run=2 for 1 pixel
    assert_rejected_safely(
        decode_qoi(&over_run, &ResourceBudget::default()),
        "overlong QOI OP_RUN",
    );
}
