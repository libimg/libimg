#![cfg(feature = "raw")]

use libimg_codec::{
    ContainerKind, RawPackFormat, RawUnpackParams, check_container_preflight, pack_raw_bayer,
    sniff_container, unpack_raw_bayer,
};
use libimg_core::{
    BitDepth, BudgetKind, CfaPattern, ChannelLayout, ImageSpec, ImgError, PixelFormat,
    ResourceBudget, SampleType,
};
use libimg_testkit::fuzz::{assert_budget_exceeded, assert_rejected_safely};
use libimg_testkit::generators::SplitMix64;

fn build_tiff_subifd_fixture(big_endian: bool, is_bigtiff: bool, w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let push_u16 = |b: &mut Vec<u8>, v: u16| {
        if big_endian {
            b.extend_from_slice(&v.to_be_bytes());
        } else {
            b.extend_from_slice(&v.to_le_bytes());
        }
    };
    let push_u32 = |b: &mut Vec<u8>, v: u32| {
        if big_endian {
            b.extend_from_slice(&v.to_be_bytes());
        } else {
            b.extend_from_slice(&v.to_le_bytes());
        }
    };
    let push_u64 = |b: &mut Vec<u8>, v: u64| {
        if big_endian {
            b.extend_from_slice(&v.to_be_bytes());
        } else {
            b.extend_from_slice(&v.to_le_bytes());
        }
    };

    out.extend_from_slice(if big_endian { b"MM" } else { b"II" });
    if is_bigtiff {
        push_u16(&mut out, 43);
        push_u16(&mut out, 8);
        push_u16(&mut out, 0);
        push_u64(&mut out, 16);
        let sub_off = 16u64 + 8 + 3 * 20 + 8;
        push_u64(&mut out, 3);
        push_u16(&mut out, 256);
        push_u16(&mut out, 16);
        push_u64(&mut out, 1);
        push_u64(&mut out, 64);
        push_u16(&mut out, 257);
        push_u16(&mut out, 16);
        push_u64(&mut out, 1);
        push_u64(&mut out, 48);
        push_u16(&mut out, 330);
        push_u16(&mut out, 18);
        push_u64(&mut out, 1);
        push_u64(&mut out, sub_off);
        push_u64(&mut out, 0);

        push_u64(&mut out, 2);
        push_u16(&mut out, 256);
        push_u16(&mut out, 16);
        push_u64(&mut out, 1);
        push_u64(&mut out, u64::from(w));
        push_u16(&mut out, 257);
        push_u16(&mut out, 16);
        push_u64(&mut out, 1);
        push_u64(&mut out, u64::from(h));
        push_u64(&mut out, 0);
    } else {
        push_u16(&mut out, 42);
        push_u32(&mut out, 8);
        let sub_off = 8u32 + 2 + 3 * 12 + 4;
        push_u16(&mut out, 3);
        push_u16(&mut out, 256);
        push_u16(&mut out, 4);
        push_u32(&mut out, 1);
        push_u32(&mut out, 64);
        push_u16(&mut out, 257);
        push_u16(&mut out, 4);
        push_u32(&mut out, 1);
        push_u32(&mut out, 48);
        push_u16(&mut out, 330);
        push_u16(&mut out, 4);
        push_u32(&mut out, 1);
        push_u32(&mut out, sub_off);
        push_u32(&mut out, 0);

        push_u16(&mut out, 2);
        push_u16(&mut out, 256);
        push_u16(&mut out, 4);
        push_u32(&mut out, 1);
        push_u32(&mut out, w);
        push_u16(&mut out, 257);
        push_u16(&mut out, 4);
        push_u32(&mut out, 1);
        push_u32(&mut out, h);
        push_u32(&mut out, 0);
    }
    out
}

#[test]
fn raw_bayer_all_packings_phases_strides_and_bit_masking() {
    let phases = [
        CfaPattern::Rggb,
        CfaPattern::Bggr,
        CfaPattern::Grbg,
        CfaPattern::Gbrg,
    ];
    let packs = [
        RawPackFormat::Packed12Be,
        RawPackFormat::Packed12Le,
        RawPackFormat::Packed14Be,
        RawPackFormat::Packed14Le,
        RawPackFormat::Unpacked16Le { bit_depth: 10 },
        RawPackFormat::Unpacked16Le { bit_depth: 12 },
        RawPackFormat::Unpacked16Be { bit_depth: 14 },
        RawPackFormat::Unpacked16Be { bit_depth: 16 },
    ];

    for (idx, (w, h)) in [(1u32, 1u32), (3, 5), (7, 9), (16, 12)]
        .into_iter()
        .enumerate()
    {
        let pattern = phases[idx % phases.len()];
        let mut rng = SplitMix64::new(0xB47E ^ u64::from(w * 31 + h));

        for pack in packs {
            let bits = pack.bit_depth().unwrap();
            let mask = u16::MAX >> (16 - bits.bits());
            let format =
                PixelFormat::new(ChannelLayout::Cfa { pattern }, SampleType::U16, bits, false)
                    .unwrap();
            let spec = ImageSpec::new(w, h, format).unwrap();
            let mut raw_u16_ne = Vec::with_capacity((w * h * 2) as usize);
            let mut expected_samples = Vec::with_capacity((w * h) as usize);
            for _ in 0..(w * h) {
                let s = (rng.next_u32() as u16) & mask;
                expected_samples.push(s);
                raw_u16_ne.extend_from_slice(&s.to_ne_bytes());
            }

            let tight = pack_raw_bayer(&spec, &raw_u16_ne, pack).unwrap();
            let min_row = pack.min_row_bytes(w).unwrap();
            assert_eq!(tight.len(), min_row * (h as usize));

            let padded_stride = min_row + 7;
            let mut padded = Vec::with_capacity(padded_stride * (h as usize));
            for y in 0..(h as usize) {
                padded.extend_from_slice(&tight[y * min_row..(y + 1) * min_row]);
                padded.extend_from_slice(&[0xA5; 7]);
            }

            for (buf, stride) in [(&tight, None), (&padded, Some(padded_stride))] {
                let params = RawUnpackParams {
                    width: w,
                    height: h,
                    pattern,
                    pack,
                    row_stride_bytes: stride,
                };
                let dec = unpack_raw_bayer(buf, params, &ResourceBudget::default()).unwrap();
                assert_eq!(dec.spec.format.layout, ChannelLayout::Cfa { pattern });
                assert_eq!(
                    dec.spec.format.bit_depth,
                    BitDepth::new(bits.bits()).unwrap()
                );
                assert_eq!(dec.samples_u16().unwrap(), expected_samples);
            }

            if !tight.is_empty() {
                let params = RawUnpackParams {
                    width: w,
                    height: h,
                    pattern,
                    pack,
                    row_stride_bytes: None,
                };
                assert_rejected_safely(
                    unpack_raw_bayer(
                        &tight[..tight.len() - 1],
                        params,
                        &ResourceBudget::default(),
                    ),
                    "truncated RAW buffer",
                );
            }
        }
    }

    // Verify high bits above `bit_depth` (`10`-bit / `12`-bit unpacked) are masked cleanly.
    let raw_high_bits: Vec<u8> = [0xFFFFu16, 0x0401, 0x03FF, 0x0000]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let masked = unpack_raw_bayer(
        &raw_high_bits,
        RawUnpackParams {
            width: 2,
            height: 2,
            pattern: CfaPattern::Bggr,
            pack: RawPackFormat::Unpacked16Le { bit_depth: 10 },
            row_stride_bytes: None,
        },
        &ResourceBudget::default(),
    )
    .unwrap();
    assert_eq!(
        masked.samples_u16().unwrap(),
        vec![0x03FF, 0x0001, 0x03FF, 0x0000]
    );

    assert_rejected_safely(
        unpack_raw_bayer(
            &[0u8; 8],
            RawUnpackParams {
                width: 2,
                height: 2,
                pattern: CfaPattern::Rggb,
                pack: RawPackFormat::Unpacked16Le { bit_depth: 7 },
                row_stride_bytes: None,
            },
            &ResourceBudget::default(),
        ),
        "RAW bit_depth=7",
    );
    assert_rejected_safely(
        unpack_raw_bayer(
            &[0u8; 16],
            RawUnpackParams {
                width: 4,
                height: 2,
                pattern: CfaPattern::Rggb,
                pack: RawPackFormat::Packed12Le,
                row_stride_bytes: Some(5),
            },
            &ResourceBudget::default(),
        ),
        "RAW stride < min_row_bytes",
    );
}

#[test]
fn raw_dng_tiff_bigtiff_subifd_and_opcode_list_bounds() {
    for big_endian in [false, true] {
        let valid = build_tiff_subifd_fixture(big_endian, false, 640, 480);
        assert_eq!(sniff_container(&valid), ContainerKind::Tiff);
        let rep = check_container_preflight(&valid, &ResourceBudget::default()).unwrap();
        assert_eq!((rep.width, rep.height), (Some(640), Some(480)));

        let big = build_tiff_subifd_fixture(big_endian, true, 320, 240);
        let rep_big = check_container_preflight(&big, &ResourceBudget::default()).unwrap();
        assert_eq!((rep_big.width, rep_big.height), (Some(320), Some(240)));

        let tight_ifd = ResourceBudget {
            max_ifd_entries: 4,
            ..ResourceBudget::default()
        };
        let err = check_container_preflight(&valid, &tight_ifd).unwrap_err();
        assert_budget_exceeded(&err, BudgetKind::IfdEntries);
    }

    // DNG OpcodeList (`tag = 51008`) where declared `opcode_count` exceeds tag payload size -> rejected!
    let mut dng_opcode_bomb = Vec::new();
    dng_opcode_bomb.extend_from_slice(b"II*\0");
    dng_opcode_bomb.extend_from_slice(&8u32.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&3u16.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&256u16.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&4u16.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&1u32.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&16u32.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&257u16.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&4u16.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&1u32.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&16u32.to_le_bytes());
    let opcode_off = 8u32 + 2 + 3 * 12 + 4;
    dng_opcode_bomb.extend_from_slice(&51008u16.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&7u16.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&8u32.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&opcode_off.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&0u32.to_le_bytes());
    dng_opcode_bomb.extend_from_slice(&10_000u32.to_be_bytes());
    dng_opcode_bomb.extend_from_slice(&[0u8; 4]);
    let err = check_container_preflight(&dng_opcode_bomb, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));
}
