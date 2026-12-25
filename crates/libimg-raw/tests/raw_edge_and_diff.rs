#![forbid(unsafe_code)]

//! Comprehensive RAW/DNG edge-case and differential test suite for `libimg-raw`.
//!
//! Covers all 4 Bayer patterns, 12/14/16-bit packing (with independent bit-level
//! reference unpackers), `ActiveArea` crop + odd ROI CFA phase shifts,
//! `BlackLevel`/`WhiteLevel` (`SHORT`/`LONG`/`RATIONAL`), `AsShotNeutral`,
//! `ColorMatrix1` (+ `ColorMatrix2` & `LinearizationTable` contract checks),
//! `OpcodeList1–3` (including `GainMap` opcode 9), over-white highlight
//! clamping/headroom, all implemented `DemosaicAlgorithm` variants (`Bilinear`,
//! `MalvarHeCutler`), and TIFF IFD0 preview vs RAW `develop_raw` parity against
//! optional host `magick` (ImageMagick 7 + LibRaw) when present on `$PATH`.

use std::fs;
use std::process::{Command, Stdio};

use libimg_core::{
    BitDepth, CfaPattern, ImgError, ImgResult, PixelFormat, ResourceBudget, TransferFn,
};
use libimg_io::{ByteSource, MeteredSource, SliceSource};
use libimg_raw::{
    DemosaicAlgorithm, DevelopParams, DngCompression, DngEndianness, DngMetadata, DngWriteOptions,
    RawMosaicBuffer, RawPackFormat, RawUnpackParams, bayer_channel_at, bayer_phase_index,
    camera_wb_to_linear_srgb, decode_dng, decode_dng_roi_source, decode_dng_source, demosaic_bayer,
    develop_raw, develop_raw_pixels, encode_dng, looks_like_dng, pack_raw_bayer,
    preflight_dng_source, shift_bayer_pattern, unpack_raw_bayer,
};
use libimg_test::generators::SplitMix64;

const ALL_BAYER: [CfaPattern; 4] = [
    CfaPattern::Rggb,
    CfaPattern::Bggr,
    CfaPattern::Grbg,
    CfaPattern::Gbrg,
];

const ALL_DEMOSAIC: [DemosaicAlgorithm; 2] = [
    DemosaicAlgorithm::Bilinear,
    DemosaicAlgorithm::MalvarHeCutler,
];

/// Non-resident seekable `ByteSource` returning short reads (`<= max_chunk`) and
/// `as_slice() == None` to exercise `decode_dng_source` / `preflight_dng_source`.
struct ShortReadSource {
    data: Vec<u8>,
    max_chunk: usize,
}

impl ByteSource for ShortReadSource {
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        let Ok(off) = usize::try_from(offset) else {
            return Ok(0);
        };
        if off >= self.data.len() {
            return Ok(0);
        }
        let n = (self.data.len() - off).min(dst.len()).min(self.max_chunk);
        dst[..n].copy_from_slice(&self.data[off..off + n]);
        Ok(n)
    }
}

fn cfa_bytes(pattern: CfaPattern) -> [u8; 4] {
    match pattern {
        CfaPattern::Rggb => [0, 1, 1, 2],
        CfaPattern::Bggr => [2, 1, 1, 0],
        CfaPattern::Grbg => [1, 0, 2, 1],
        CfaPattern::Gbrg => [1, 2, 0, 1],
        other => panic!("unexpected CFA pattern {other:?}"),
    }
}

/// Independent bit-by-bit reference unpacker for MSB-first (`be=true`) and
/// LSB-first (`be=false`) tightly packed `bits`-wide rows.
fn ref_unpack_row(row: &[u8], width: usize, bits: usize, be: bool) -> Vec<u16> {
    let mut out = Vec::with_capacity(width);
    for i in 0..width {
        let mut v = 0u16;
        for b in 0..bits {
            let bit_pos = i * bits + b;
            let byte = row[bit_pos / 8];
            let bit = if be {
                (byte >> (7 - (bit_pos % 8))) & 1
            } else {
                (byte >> (bit_pos % 8)) & 1
            };
            if be {
                v = (v << 1) | u16::from(bit);
            } else {
                v |= u16::from(bit) << b;
            }
        }
        out.push(v);
    }
    out
}

fn synth_mosaic(w: u32, h: u32, pattern: CfaPattern, bits: u8, seed: u64) -> RawMosaicBuffer {
    let mut rng = SplitMix64::new(seed);
    let mask = u16::MAX >> (16 - bits);
    let samples: Vec<u16> = (0..(w * h) as usize)
        .map(|_| (rng.next_u32() as u16) & mask)
        .collect();
    RawMosaicBuffer::new(w, h, pattern, BitDepth::new(bits).unwrap(), samples).unwrap()
}

fn flat_rgb_mosaic(
    w: u32,
    h: u32,
    pattern: CfaPattern,
    bits: u8,
    rgb: [u16; 3],
) -> RawMosaicBuffer {
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let ch = bayer_channel_at(pattern, x, y).unwrap();
            samples.push(rgb[ch.rgb_index()]);
        }
    }
    RawMosaicBuffer::new(w, h, pattern, BitDepth::new(bits).unwrap(), samples).unwrap()
}

#[derive(Clone)]
struct RawTag {
    tag: u16,
    ftype: u16,
    count: u32,
    bytes: Vec<u8>,
}

impl RawTag {
    fn bytes_tag(tag: u16, ftype: u16, data: Vec<u8>) -> Self {
        Self {
            tag,
            ftype,
            count: data.len() as u32,
            bytes: data,
        }
    }

    fn shorts(tag: u16, vals: &[u16], be: bool) -> Self {
        Self {
            tag,
            ftype: 3,
            count: vals.len() as u32,
            bytes: vals
                .iter()
                .flat_map(|&v| if be { v.to_be_bytes() } else { v.to_le_bytes() })
                .collect(),
        }
    }

    fn longs(tag: u16, vals: &[u32], be: bool) -> Self {
        Self {
            tag,
            ftype: 4,
            count: vals.len() as u32,
            bytes: vals
                .iter()
                .flat_map(|&v| if be { v.to_be_bytes() } else { v.to_le_bytes() })
                .collect(),
        }
    }

    fn rationals(tag: u16, vals: &[(u32, u32)], be: bool) -> Self {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &(n, d) in vals {
            bytes.extend_from_slice(&if be { n.to_be_bytes() } else { n.to_le_bytes() });
            bytes.extend_from_slice(&if be { d.to_be_bytes() } else { d.to_le_bytes() });
        }
        Self {
            tag,
            ftype: 5,
            count: vals.len() as u32,
            bytes,
        }
    }

    fn srationals(tag: u16, vals: &[(i32, i32)], be: bool) -> Self {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &(n, d) in vals {
            bytes.extend_from_slice(&if be { n.to_be_bytes() } else { n.to_le_bytes() });
            bytes.extend_from_slice(&if be { d.to_be_bytes() } else { d.to_le_bytes() });
        }
        Self {
            tag,
            ftype: 10,
            count: vals.len() as u32,
            bytes,
        }
    }
}

/// Build a minimal classic-TIFF uncompressed 16-bit Bayer CFA DNG with custom extra tags.
fn build_custom_dng_16(
    w: u32,
    h: u32,
    pattern: CfaPattern,
    samples: &[u16],
    be: bool,
    extra_tags: Vec<RawTag>,
) -> Vec<u8> {
    assert_eq!(samples.len(), (w * h) as usize);
    let u16b = |v: u16| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    let u32b = |v: u32| if be { v.to_be_bytes() } else { v.to_le_bytes() };

    let strip: Vec<u8> = samples.iter().flat_map(|&s| u16b(s)).collect();
    let strip_off = 8u32;
    let ifd_off = 8 + strip.len();

    let mut tags = vec![
        RawTag::longs(254, &[0], be),
        RawTag::longs(256, &[w], be),
        RawTag::longs(257, &[h], be),
        RawTag::shorts(258, &[16], be),
        RawTag::shorts(259, &[1], be),
        RawTag::shorts(262, &[32803], be), // CFA
        RawTag::longs(273, &[strip_off], be),
        RawTag::shorts(277, &[1], be),
        RawTag::longs(278, &[h], be),
        RawTag::longs(279, &[strip.len() as u32], be),
        RawTag::shorts(284, &[1], be),
        RawTag::shorts(33421, &[2, 2], be),
        RawTag::bytes_tag(33422, 1, cfa_bytes(pattern).to_vec()),
        RawTag::bytes_tag(50706, 1, vec![1, 4, 0, 0]),
        RawTag::bytes_tag(50707, 1, vec![1, 4, 0, 0]),
    ];
    tags.extend(extra_tags);
    tags.sort_by_key(|t| t.tag);

    let mut out = Vec::new();
    out.extend_from_slice(if be { b"MM" } else { b"II" });
    out.extend_from_slice(&u16b(42));
    out.extend_from_slice(&u32b(ifd_off as u32));
    out.extend_from_slice(&strip);

    let extra_base = ifd_off + 2 + tags.len() * 12 + 4;
    let mut extra = Vec::new();
    out.extend_from_slice(&u16b(tags.len() as u16));
    for t in &tags {
        out.extend_from_slice(&u16b(t.tag));
        out.extend_from_slice(&u16b(t.ftype));
        out.extend_from_slice(&u32b(t.count));
        if t.bytes.len() <= 4 {
            out.extend_from_slice(&t.bytes);
            out.resize(out.len() + (4 - t.bytes.len()), 0);
        } else {
            if !extra.len().is_multiple_of(2) {
                extra.push(0);
            }
            let off = (extra_base + extra.len()) as u32;
            extra.extend_from_slice(&t.bytes);
            out.extend_from_slice(&u32b(off));
        }
    }
    out.extend_from_slice(&u32b(0));
    out.extend_from_slice(&extra);
    out
}

#[test]
fn raw_pack_unpack_all_bayer_patterns_depths_and_odd_strides() {
    let budget = ResourceBudget::default();
    let packs = [
        RawPackFormat::Packed12Be,
        RawPackFormat::Packed12Le,
        RawPackFormat::Packed14Be,
        RawPackFormat::Packed14Le,
        RawPackFormat::Unpacked16Le { bit_depth: 8 },
        RawPackFormat::Unpacked16Le { bit_depth: 10 },
        RawPackFormat::Unpacked16Le { bit_depth: 12 },
        RawPackFormat::Unpacked16Le { bit_depth: 14 },
        RawPackFormat::Unpacked16Le { bit_depth: 16 },
        RawPackFormat::Unpacked16Be { bit_depth: 12 },
        RawPackFormat::Unpacked16Be { bit_depth: 14 },
        RawPackFormat::Unpacked16Be { bit_depth: 16 },
    ];
    let dims = [
        (1u32, 1u32),
        (2, 2),
        (3, 5),
        (5, 3),
        (6, 6),
        (7, 4),
        (17, 19),
    ];

    for (pi, &pattern) in ALL_BAYER.iter().enumerate() {
        for (fi, &pack) in packs.iter().enumerate() {
            let bits = pack.bit_depth().unwrap().bits();
            for &(w, h) in &dims {
                let seed = 0x1000 + (pi as u64) * 101 + (fi as u64) * 17 + u64::from(w * 31 + h);
                let mosaic = synth_mosaic(w, h, pattern, bits, seed);
                let packed = pack_raw_bayer(&mosaic, pack).unwrap();
                let min_row = pack.min_row_bytes(w).unwrap();
                assert_eq!(packed.len(), min_row * h as usize);

                // Independent bit-level reference check for 12/14-bit packed formats.
                if let Some(be) = match pack {
                    RawPackFormat::Packed12Be | RawPackFormat::Packed14Be => Some(true),
                    RawPackFormat::Packed12Le | RawPackFormat::Packed14Le => Some(false),
                    _ => None,
                } {
                    for y in 0..h as usize {
                        let row = &packed[y * min_row..(y + 1) * min_row];
                        let got = ref_unpack_row(row, w as usize, usize::from(bits), be);
                        assert_eq!(
                            got,
                            &mosaic.samples[y * w as usize..(y + 1) * w as usize],
                            "ref unpack {pack:?} {w}x{h} y={y}"
                        );
                    }
                }

                // Tight round-trip.
                let params = RawUnpackParams {
                    width: w,
                    height: h,
                    pattern,
                    pack,
                    row_stride_bytes: None,
                };
                let unpacked = unpack_raw_bayer(&packed, params, &budget).unwrap();
                assert_eq!(unpacked.samples, mosaic.samples);
                assert_eq!(unpacked.pattern().unwrap(), pattern);
                assert_eq!(unpacked.bit_depth().bits(), bits);

                // Padded row stride filled with 0xFF garbage bytes.
                let stride = min_row + 5;
                let mut padded = vec![0xFFu8; stride * h as usize];
                for y in 0..h as usize {
                    padded[y * stride..y * stride + min_row]
                        .copy_from_slice(&packed[y * min_row..(y + 1) * min_row]);
                }
                let up_pad = unpack_raw_bayer(
                    &padded,
                    RawUnpackParams {
                        row_stride_bytes: Some(stride),
                        ..params
                    },
                    &budget,
                )
                .unwrap();
                assert_eq!(up_pad.samples, mosaic.samples);

                // Truncated by 1 byte & short stride rejected.
                assert!(unpack_raw_bayer(&packed[..packed.len() - 1], params, &budget).is_err());
                if min_row > 0 {
                    assert!(
                        unpack_raw_bayer(
                            &packed,
                            RawUnpackParams {
                                row_stride_bytes: Some(min_row - 1),
                                ..params
                            },
                            &budget,
                        )
                        .is_err()
                    );
                }
            }
        }
    }

    // Upper-bit masking on Unpacked16Le/Be { bit_depth: 12 }.
    let dirty_le: Vec<u8> = [0xF123u16, 0xABCD, 0xFFFF, 0xE000]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let up = unpack_raw_bayer(
        &dirty_le,
        RawUnpackParams {
            width: 2,
            height: 2,
            pattern: CfaPattern::Rggb,
            pack: RawPackFormat::Unpacked16Le { bit_depth: 12 },
            row_stride_bytes: None,
        },
        &budget,
    )
    .unwrap();
    assert_eq!(up.samples, [0x0123, 0x0BCD, 0x0FFF, 0x0000]);
}

#[test]
fn raw_dng_all_bayer_depths_endianness_compressions_and_odd_dims() {
    let budget = ResourceBudget::default();
    for &pattern in &ALL_BAYER {
        for bits in [12u8, 14, 16] {
            for &(w, h) in &[(2u32, 2u32), (6, 6), (17, 19)] {
                let mosaic = synth_mosaic(
                    w,
                    h,
                    pattern,
                    bits,
                    0x2000 + u64::from(bits) * 53 + u64::from(w * 19 + h),
                );
                let meta = DngMetadata::from_mosaic(&mosaic).unwrap();
                for endianness in [DngEndianness::Little, DngEndianness::Big] {
                    let configs = [
                        DngWriteOptions {
                            endianness,
                            compression: DngCompression::Uncompressed,
                            rows_per_strip: Some(3),
                            ..DngWriteOptions::default()
                        },
                        DngWriteOptions {
                            endianness,
                            compression: DngCompression::Deflate,
                            tiff_predictor: 2,
                            tile_size: Some((8, 8)), // larger than 2x2/6x6, non-divisible on 17x19
                            ..DngWriteOptions::default()
                        },
                        DngWriteOptions {
                            endianness,
                            compression: DngCompression::LosslessJpeg,
                            ljpeg_predictor: 7,
                            ljpeg_restart_interval: 5,
                            ..DngWriteOptions::default()
                        },
                    ];
                    for opts in configs {
                        let lbl = format!(
                            "dng {pattern:?} {bits}b {w}x{h} {endianness:?} {:?}",
                            opts.compression
                        );
                        let bytes = encode_dng(&mosaic, &meta, &opts)
                            .unwrap_or_else(|e| panic!("{lbl} encode: {e}"));
                        assert!(looks_like_dng(&bytes), "{lbl}");
                        let dec = decode_dng(&bytes, &budget)
                            .unwrap_or_else(|e| panic!("{lbl} decode: {e}"));
                        assert_eq!(dec.mosaic.samples, mosaic.samples, "{lbl}");
                        assert_eq!(dec.metadata.cfa_pattern, pattern, "{lbl}");
                        assert_eq!(dec.metadata.bit_depth.bits(), bits, "{lbl}");
                        assert_eq!(dec.metadata.endianness, endianness, "{lbl}");

                        // Non-resident short-read ByteSource parity on 17x19.
                        if (w, h) == (17, 19) && pattern == CfaPattern::Gbrg {
                            let src = ShortReadSource {
                                data: bytes.clone(),
                                max_chunk: 13,
                            };
                            let req_budget = ResourceBudget {
                                max_range_requests: 100_000,
                                ..budget.clone()
                            };
                            let pre = preflight_dng_source(&src, &req_budget).unwrap();
                            assert_eq!(pre, dec.metadata, "{lbl} preflight");
                            let dec_s = decode_dng_source(&src, &req_budget).unwrap();
                            assert_eq!(dec_s, dec, "{lbl} source parity");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn raw_dng_active_area_crop_and_cfa_phase_shift() {
    let budget = ResourceBudget::default();

    // Group law: shift_bayer_pattern matches bayer_channel_at(p, x + dx, y + dy).
    for &p in &ALL_BAYER {
        for dy in 0..4u32 {
            for dx in 0..4u32 {
                let shifted = shift_bayer_pattern(p, dx, dy).unwrap();
                for y in 0..4u32 {
                    for x in 0..4u32 {
                        assert_eq!(
                            bayer_channel_at(shifted, x, y).unwrap(),
                            bayer_channel_at(p, x + dx, y + dy).unwrap()
                        );
                    }
                }
            }
        }
    }

    // ActiveArea (SHORT and LONG, LE and BE) at odd and even origins.
    // Per Adobe DNG 1.4/1.7, CFAPattern and BlackLevel are anchored at ActiveArea (top, left).
    let (fw, fh) = (24u32, 26u32);
    let area = [3u32, 5, 22, 22]; // odd top=3, left=5 -> 17x19 active area
    let (aw, ah) = (area[3] - area[1], area[2] - area[0]);
    assert_eq!((aw, ah), (17, 19));
    let bl = [100.0f32, 200.0, 300.0, 400.0];
    let wl = [4095.0f32; 4];
    let target_rgb = [0.6f32, 0.35, 0.8];

    for &pattern in &ALL_BAYER {
        // Fill optical-black border with sentinel 0xDEAD, active area with flat color + phase BL.
        let mut samples = vec![0xDEADu16; (fw * fh) as usize];
        for ay in 0..ah {
            for ax in 0..aw {
                let phase = bayer_phase_index(ax, ay);
                let ch = bayer_channel_at(pattern, ax, ay).unwrap();
                let v = bl[phase] + target_rgb[ch.rgb_index()] * (wl[phase] - bl[phase]);
                samples[((area[0] + ay) * fw + (area[1] + ax)) as usize] = v.round() as u16;
            }
        }

        for be in [false, true] {
            for use_short in [false, true] {
                let aa_tag = if use_short {
                    RawTag::shorts(
                        50829,
                        &[
                            area[0] as u16,
                            area[1] as u16,
                            area[2] as u16,
                            area[3] as u16,
                        ],
                        be,
                    )
                } else {
                    RawTag::longs(50829, &area, be)
                };
                let dng = build_custom_dng_16(
                    fw,
                    fh,
                    pattern,
                    &samples,
                    be,
                    vec![
                        RawTag::shorts(50713, &[2, 2], be),
                        RawTag::shorts(50714, &[100, 200, 300, 400], be),
                        RawTag::shorts(50717, &[4095], be),
                        aa_tag,
                    ],
                );
                let dec = decode_dng(&dng, &budget).unwrap();
                assert_eq!((dec.mosaic.width(), dec.mosaic.height()), (aw, ah));
                assert_eq!(dec.metadata.active_area, Some(area));
                assert_eq!(dec.mosaic.pattern().unwrap(), pattern);
                assert!(!dec.mosaic.samples.contains(&0xDEAD));

                let full_params = DevelopParams::from_dng_metadata(&dec.metadata, None).unwrap();
                let full_dev = develop_raw_pixels(&dec.mosaic, &full_params, &budget).unwrap();

                // Odd/even ROI crops shift CFA phase by (rx, ry) and match full mosaic.
                let src = SliceSource::new(&dng);
                for (rx, ry, rw, rh) in [
                    (0u32, 0u32, 5u32, 7u32),
                    (1, 0, 5, 7),
                    (0, 1, 7, 5),
                    (1, 1, 9, 11),
                    (3, 4, 1, 1),
                    (0, 0, 17, 19),
                ] {
                    let roi = decode_dng_roi_source(&src, (rx, ry, rw, rh), &budget).unwrap();
                    assert_eq!(
                        roi.pattern().unwrap(),
                        shift_bayer_pattern(pattern, rx, ry).unwrap()
                    );
                    for y in 0..rh {
                        for x in 0..rw {
                            assert_eq!(
                                roi.sample_at(x, y),
                                dec.mosaic.sample_at(rx + x, ry + y),
                                "roi mismatch {pattern:?} ({rx},{ry}) at ({x},{y})"
                            );
                        }
                    }
                    if rw >= 2 && rh >= 2 {
                        let mut roi_params = full_params.clone();
                        for py in 0..2u32 {
                            for px in 0..2u32 {
                                roi_params.black_level[bayer_phase_index(px, py)] =
                                    bl[bayer_phase_index(px + rx, py + ry)];
                            }
                        }
                        let roi_dev = develop_raw_pixels(&roi, &roi_params, &budget).unwrap();
                        let ref_px = full_dev[(8 * aw + 8) as usize];
                        let got_px = roi_dev[((rh / 2) * rw + (rw / 2)) as usize];
                        for c in 0..3 {
                            assert!(
                                (got_px[c] - ref_px[c]).abs() < 1e-3,
                                "roi dev {pattern:?} ({rx},{ry}) c={c}: {} vs {}",
                                got_px[c],
                                ref_px[c]
                            );
                        }
                    }
                }

                // ROI extending past ActiveArea (even if inside full 24x26) is rejected.
                assert!(decode_dng_roi_source(&src, (0, 0, aw + 1, ah), &budget).is_err());
                assert!(decode_dng_roi_source(&src, (0, 0, aw, ah + 1), &budget).is_err());
            }
        }
    }

    // Invalid ActiveArea tags rejected.
    let s = vec![0u16; 16];
    for bad in [
        vec![0u32, 0, 4], // count != 4
        vec![2, 0, 2, 4], // top == bottom
        vec![3, 0, 2, 4], // top > bottom
        vec![0, 2, 4, 2], // left == right
        vec![0, 0, 5, 4], // bottom > h
        vec![0, 0, 4, 5], // right > w
    ] {
        let dng = build_custom_dng_16(
            4,
            4,
            CfaPattern::Rggb,
            &s,
            false,
            vec![RawTag::longs(50829, &bad, false)],
        );
        assert!(decode_dng(&dng, &budget).is_err(), "bad ActiveArea {bad:?}");
    }
}

#[test]
fn raw_dng_black_and_white_level_short_long_rational() {
    let budget = ResourceBudget::default();
    let samples = vec![2048u16; 16];

    type LevelCase = (&'static str, Vec<RawTag>, [f32; 4], [f32; 4]);
    for be in [false, true] {
        let cases: Vec<LevelCase> = vec![
            (
                "short scalar",
                vec![
                    RawTag::shorts(50713, &[1, 1], be),
                    RawTag::shorts(50714, &[512], be),
                    RawTag::shorts(50717, &[15360], be),
                ],
                [512.0; 4],
                [15360.0; 4],
            ),
            (
                "short quad",
                vec![
                    RawTag::shorts(50713, &[2, 2], be),
                    RawTag::shorts(50714, &[100, 101, 102, 103], be),
                    RawTag::shorts(50717, &[4000, 4010, 4020, 4030], be),
                ],
                [100.0, 101.0, 102.0, 103.0],
                [4000.0, 4010.0, 4020.0, 4030.0],
            ),
            (
                "long scalar",
                vec![
                    RawTag::longs(50714, &[2048], be),
                    RawTag::longs(50717, &[65535], be),
                ],
                [2048.0; 4],
                [65535.0; 4],
            ),
            (
                "long quad",
                vec![
                    RawTag::shorts(50713, &[2, 2], be),
                    RawTag::longs(50714, &[250, 260, 270, 280], be),
                    RawTag::longs(50717, &[60000, 61000, 62000, 63000], be),
                ],
                [250.0, 260.0, 270.0, 280.0],
                [60000.0, 61000.0, 62000.0, 63000.0],
            ),
            (
                "rational scalar",
                vec![
                    RawTag::rationals(50714, &[(1025, 2)], be),
                    RawTag::rationals(50717, &[(65535, 4)], be),
                ],
                [512.5; 4],
                [16383.75; 4],
            ),
            (
                "rational quad",
                vec![
                    RawTag::shorts(50713, &[2, 2], be),
                    RawTag::rationals(50714, &[(1025, 2), (2051, 4), (513, 1), (4099, 8)], be),
                    RawTag::rationals(50717, &[(8001, 2), (8002, 2), (8003, 2), (8004, 2)], be),
                ],
                [512.5, 512.75, 513.0, 512.375],
                [4000.5, 4001.0, 4001.5, 4002.0],
            ),
        ];
        for (name, tags, exp_bl, exp_wl) in cases {
            let dng = build_custom_dng_16(4, 4, CfaPattern::Rggb, &samples, be, tags);
            let dec = decode_dng(&dng, &budget).unwrap();
            assert_eq!(dec.metadata.black_level, Some(exp_bl), "{name} be={be} bl");
            assert_eq!(dec.metadata.white_level, Some(exp_wl), "{name} be={be} wl");
            let params = DevelopParams::from_dng_metadata(&dec.metadata, None).unwrap();
            let px = develop_raw_pixels(&dec.mosaic, &params, &budget).unwrap();
            assert!(px.iter().flatten().all(|v| v.is_finite()));
        }

        // Zero-denominator RATIONAL rejected.
        let bad_rat = build_custom_dng_16(
            4,
            4,
            CfaPattern::Rggb,
            &samples,
            be,
            vec![RawTag::rationals(50714, &[(512, 0)], be)],
        );
        assert!(decode_dng(&bad_rat, &budget).is_err());

        // white_level <= black_level rejected by DevelopParams::from_dng_metadata.
        let inv = build_custom_dng_16(
            4,
            4,
            CfaPattern::Rggb,
            &samples,
            be,
            vec![
                RawTag::shorts(50714, &[1000], be),
                RawTag::shorts(50717, &[1000], be),
            ],
        );
        let dec_inv = decode_dng(&inv, &budget).unwrap();
        assert!(DevelopParams::from_dng_metadata(&dec_inv.metadata, None).is_err());
    }

    // Distinct per-phase black & white levels normalize exact midpoint to 0.5 gray.
    let mut mid_samples = Vec::with_capacity(36);
    let bl = [100u16, 500, 1000, 2000];
    let wl = [1100u16, 2500, 5000, 10000];
    for y in 0..6u32 {
        for x in 0..6u32 {
            let p = bayer_phase_index(x, y);
            mid_samples.push((bl[p] + wl[p]) / 2);
        }
    }
    let dng = build_custom_dng_16(
        6,
        6,
        CfaPattern::Grbg,
        &mid_samples,
        false,
        vec![
            RawTag::shorts(50713, &[2, 2], false),
            RawTag::shorts(50714, &bl, false),
            RawTag::shorts(50717, &wl, false),
        ],
    );
    let dec = decode_dng(&dng, &budget).unwrap();
    let params = DevelopParams::from_dng_metadata(&dec.metadata, None).unwrap();
    let px = develop_raw_pixels(&dec.mosaic, &params, &budget).unwrap();
    for (i, p) in px.iter().enumerate() {
        assert_eq!(*p, [0.5, 0.5, 0.5, 1.0], "phase midpoint px {i}");
    }
}

/// Build a valid DNG 1.3+ `OpcodeList` payload containing a single `GainMap` (opcode ID 9).
fn build_gain_map_opcode_list(flags: u32, gains: &[f32; 4]) -> Vec<u8> {
    let mut body = Vec::new();
    // Area: top, left, bottom, right, plane, planes, rowPitch, colPitch, mapPointsV, mapPointsH
    for v in [0u32, 0, 6, 6, 0, 1, 1, 1, 2, 2] {
        body.extend_from_slice(&v.to_be_bytes());
    }
    // mapSpacingV, mapSpacingH, mapOriginV, mapOriginH (f64 BE)
    for d in [1.0f64, 1.0, 0.0, 0.0] {
        body.extend_from_slice(&d.to_be_bytes());
    }
    body.extend_from_slice(&1u32.to_be_bytes()); // mapPlanes = 1
    for &g in gains {
        body.extend_from_slice(&g.to_be_bytes());
    }
    let mut list = Vec::new();
    list.extend_from_slice(&1u32.to_be_bytes()); // opcode_count = 1
    list.extend_from_slice(&9u32.to_be_bytes()); // opcode ID = 9 (GainMap)
    list.extend_from_slice(&0x0103_0000u32.to_be_bytes()); // DNG 1.3.0.0
    list.extend_from_slice(&flags.to_be_bytes());
    list.extend_from_slice(&(body.len() as u32).to_be_bytes());
    list.extend_from_slice(&body);
    list
}

#[test]
fn raw_dng_as_shot_neutral_color_matrix_opcodes_and_highlights() {
    let budget = ResourceBudget::default();

    // Clean-room synthetic invertible CIE XYZ -> camera ColorMatrix1 (with negative
    // off-diagonals), matching `configs/cameras/synthetic_apsc_14bit.toml`.
    let cm1_rat: [(i32, i32); 9] = [
        (12500, 10000),
        (-1500, 10000),
        (-1000, 10000),
        (-2000, 10000),
        (13500, 10000),
        (-1500, 10000),
        (-500, 10000),
        (-2500, 10000),
        (13000, 10000),
    ];
    let cm2_rat: [(i32, i32); 9] = [
        (8000, 10000),
        (-1000, 10000),
        (-500, 10000),
        (-3500, 10000),
        (11500, 10000),
        (2200, 10000),
        (-700, 10000),
        (1800, 10000),
        (6000, 10000),
    ];

    for (asn_rat, scale) in [
        (
            [(4500u32, 10000u32), (10000, 10000), (7200, 10000)],
            20000.0f32,
        ),
        ([(1, 1), (1, 1), (1, 1)], 30000.0),
        ([(800, 1000), (900, 1000), (500, 1000)], 20000.0),
    ] {
        let asn = [
            asn_rat[0].0 as f32 / asn_rat[0].1 as f32,
            asn_rat[1].0 as f32 / asn_rat[1].1 as f32,
            asn_rat[2].0 as f32 / asn_rat[2].1 as f32,
        ];
        let raw_rgb = [
            (asn[0] * scale).round() as u16,
            (asn[1] * scale).round() as u16,
            (asn[2] * scale).round() as u16,
        ];
        let mosaic = flat_rgb_mosaic(6, 6, CfaPattern::Rggb, 16, raw_rgb);
        // Include ColorMatrix2 (50722) + CalibrationIlluminant2 (50779) + LinearizationTable (50712)
        // to verify safe parsing alongside ColorMatrix1 (ColorMatrix2/LinearizationTable are not yet
        // applied by libimg-raw).
        let lut: Vec<u16> = (0..16).map(|i| i * 256).collect();
        let dng = build_custom_dng_16(
            6,
            6,
            CfaPattern::Rggb,
            &mosaic.samples,
            false,
            vec![
                RawTag::shorts(50712, &lut, false),
                RawTag::shorts(50714, &[0], false),
                RawTag::longs(50717, &[40000], false),
                RawTag::srationals(50721, &cm1_rat, false),
                RawTag::srationals(50722, &cm2_rat, false),
                RawTag::rationals(50728, &asn_rat, false),
                RawTag::shorts(50778, &[21], false),
                RawTag::shorts(50779, &[17], false),
            ],
        );
        let dec = decode_dng(&dng, &budget).unwrap();
        assert_eq!(dec.metadata.calibration_illuminant1, Some(21));
        assert_eq!(dec.mosaic.samples, mosaic.samples);
        let cm1 = dec.metadata.color_matrix_1.unwrap();
        let m = camera_wb_to_linear_srgb(&cm1, asn).unwrap();
        // Bradford adaptation maps [1, 1, 1] WB-camera -> [1, 1, 1] linear sRGB.
        for (ri, row) in m.iter().enumerate() {
            let sum = row[0] + row[1] + row[2];
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "row {ri} sum={sum} for asn={asn:?}"
            );
        }
        let params = DevelopParams::from_dng_metadata(&dec.metadata, None).unwrap();
        let dev = develop_raw_pixels(&dec.mosaic, &params, &budget).unwrap();
        let exp_g = (asn[1] * scale) / 40000.0;
        let c = dev[3 * 6 + 3];
        for ch in 0..3 {
            assert!(
                (c[ch] - exp_g).abs() < 1e-4,
                "neutral {asn:?} c={c:?} exp={exp_g}"
            );
        }
    }

    // Singular ColorMatrix1, zero-denom SRATIONAL, and zero AsShotNeutral rejected.
    let s = vec![1000u16; 36];
    let singular = build_custom_dng_16(
        6,
        6,
        CfaPattern::Rggb,
        &s,
        false,
        vec![RawTag::srationals(50721, &[(1, 1); 9], false)],
    );
    let dec_sing = decode_dng(&singular, &budget).unwrap();
    assert!(DevelopParams::from_dng_metadata(&dec_sing.metadata, None).is_err());

    let zero_denom = build_custom_dng_16(
        6,
        6,
        CfaPattern::Rggb,
        &s,
        false,
        vec![RawTag::srationals(50721, &[(1, 0); 9], false)],
    );
    assert!(decode_dng(&zero_denom, &budget).is_err());

    let zero_wb = build_custom_dng_16(
        6,
        6,
        CfaPattern::Rggb,
        &s,
        false,
        vec![RawTag::rationals(50728, &[(0, 1), (1, 1), (1, 1)], false)],
    );
    let dec_zwb = decode_dng(&zero_wb, &budget).unwrap();
    assert!(DevelopParams::from_dng_metadata(&dec_zwb.metadata, None).is_err());

    // OpcodeList1/2/3 (51008/51009/51022): empty, valid GainMap (opcode 9), and malformed bounds.
    let gm_opt = build_gain_map_opcode_list(1, &[1.0, 1.25, 1.25, 1.5]);
    for tag in [51008u16, 51009, 51022] {
        let empty = build_custom_dng_16(
            6,
            6,
            CfaPattern::Rggb,
            &s,
            false,
            vec![RawTag::bytes_tag(tag, 7, vec![0, 0, 0, 0])],
        );
        assert_eq!(decode_dng(&empty, &budget).unwrap().mosaic.samples, s);

        let valid_gm = build_custom_dng_16(
            6,
            6,
            CfaPattern::Rggb,
            &s,
            false,
            vec![RawTag::bytes_tag(tag, 7, gm_opt.clone())],
        );
        assert_eq!(decode_dng(&valid_gm, &budget).unwrap().mosaic.samples, s);

        // Inline 4-byte OpcodeList claiming count=1 (needs >= 20 bytes) -> rejected.
        let bad_inline = build_custom_dng_16(
            6,
            6,
            CfaPattern::Rggb,
            &s,
            false,
            vec![RawTag::bytes_tag(tag, 7, vec![0, 0, 0, 1])],
        );
        assert!(
            matches!(
                decode_dng(&bad_inline, &budget),
                Err(ImgError::MalformedContainer { offset: None, .. })
            ),
            "tag {tag} inline bomb"
        );

        // Out-of-line OpcodeList claiming count=u32::MAX -> rejected.
        let mut bad_ool = vec![0xFF, 0xFF, 0xFF, 0xFF];
        bad_ool.extend_from_slice(&[0u8; 16]);
        let bad_dng = build_custom_dng_16(
            6,
            6,
            CfaPattern::Rggb,
            &s,
            false,
            vec![RawTag::bytes_tag(tag, 7, bad_ool)],
        );
        assert!(
            matches!(
                decode_dng(&bad_dng, &budget),
                Err(ImgError::MalformedContainer {
                    offset: Some(_),
                    ..
                })
            ),
            "tag {tag} ool bomb"
        );

        // Regression: truncated 0..=3-byte OpcodeList cannot hold the 4-byte opcode_count header.
        for len in 0..=3usize {
            let trunc = build_custom_dng_16(
                6,
                6,
                CfaPattern::Rggb,
                &s,
                false,
                vec![RawTag::bytes_tag(tag, 7, vec![0; len])],
            );
            assert!(
                matches!(
                    decode_dng(&trunc, &budget),
                    Err(ImgError::MalformedContainer { offset: None, .. })
                ),
                "tag {tag} truncated {len}B"
            );
        }
    }

    // Over-white highlights & WB-boosted clipping: clamp_output true vs false.
    let hi_mosaic = flat_rgb_mosaic(6, 6, CfaPattern::Rggb, 12, [4095, 4095, 4095]);
    let mut params = DevelopParams::from_mosaic(&hi_mosaic);
    params.black_level = [100.0; 4];
    params.white_level = [2100.0; 4]; // samples exceed white_level (~2.0x)
    params.as_shot_neutral = [0.5, 1.0, 0.75];
    params.clamp_output = true;
    let clamped = develop_raw_pixels(&hi_mosaic, &params, &budget).unwrap();
    for p in &clamped {
        assert!(p[0..3].iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert_eq!(p[3], 1.0);
    }
    params.clamp_output = false;
    let unclamped = develop_raw_pixels(&hi_mosaic, &params, &budget).unwrap();
    assert!(unclamped.iter().flatten().all(|v| v.is_finite()));
    assert!(
        unclamped[3 * 6 + 3][0] > 1.5,
        "expected preserved HDR highlight headroom, got {:?}",
        unclamped[3 * 6 + 3]
    );
}

#[test]
fn raw_demosaic_algorithms_parity_and_edge_dims() {
    let budget = ResourceBudget::default();
    let dims = [
        (1u32, 1u32),
        (1, 2),
        (2, 1),
        (2, 2),
        (3, 3),
        (6, 6),
        (17, 19),
        (19, 17),
    ];

    // Constant flat RGB: on all dims >= 2x2 (every Bayer channel present), both
    // Bilinear and MalvarHeCutler must reproduce exact [R, G, B] at EVERY pixel (incl. borders).
    let rgb = [3000u16, 1500, 750];
    let exp = [3000.0 / 4095.0, 1500.0 / 4095.0, 750.0 / 4095.0];
    for &alg in &ALL_DEMOSAIC {
        for &pattern in &ALL_BAYER {
            for &(w, h) in &dims {
                let mosaic = flat_rgb_mosaic(w, h, pattern, 12, rgb);
                let out = demosaic_bayer(&mosaic, alg, &budget).unwrap();
                assert_eq!(out.len(), (w * h) as usize);
                assert!(out.iter().flatten().all(|v| v.is_finite()));
                if w >= 2 && h >= 2 {
                    for (i, px) in out.iter().enumerate() {
                        for c in 0..3 {
                            assert!(
                                (px[c] - exp[c]).abs() < 1e-5,
                                "flat {alg:?} {pattern:?} {w}x{h} px={i} c={c}: {} vs {}",
                                px[c],
                                exp[c]
                            );
                        }
                        assert_eq!(px[3], 1.0);
                    }
                }
            }
        }
    }

    // Affine linear plane: interior (margin 2) is exact for both Bilinear and MalvarHeCutler.
    let (w, h) = (17u32, 19u32);
    for &pattern in &ALL_BAYER {
        let mut samples = Vec::with_capacity((w * h) as usize);
        let plane =
            |x: u32, y: u32, c: usize| -> u16 { (200 + x * 40 + y * 30 + (c as u32) * 500) as u16 };
        for y in 0..h {
            for x in 0..w {
                let c = bayer_channel_at(pattern, x, y).unwrap().rgb_index();
                samples.push(plane(x, y, c));
            }
        }
        let mosaic = RawMosaicBuffer::new(w, h, pattern, BitDepth::B12, samples).unwrap();
        for &alg in &ALL_DEMOSAIC {
            let out = demosaic_bayer(&mosaic, alg, &budget).unwrap();
            for y in 2..h - 2 {
                for x in 2..w - 2 {
                    let px = out[(y * w + x) as usize];
                    for (c, &got) in px.iter().enumerate().take(3) {
                        let e = f32::from(plane(x, y, c)) / 4095.0;
                        assert!(
                            (got - e).abs() < 1e-5,
                            "affine {alg:?} {pattern:?} ({x},{y}) c={c}: {got} vs {e}"
                        );
                    }
                }
            }
        }
    }

    // Correlated-channel neutral vertical step edge: MalvarHeCutler has lower RMSE than Bilinear.
    let (ew, eh) = (17u32, 19u32);
    let mut edge_samples = Vec::with_capacity((ew * eh) as usize);
    let mut truth = Vec::with_capacity((ew * eh) as usize);
    for _y in 0..eh {
        for x in 0..ew {
            let v = if x < 8 { 500u16 } else { 3500u16 };
            edge_samples.push(v);
            truth.push(f32::from(v) / 4095.0);
        }
    }
    let edge_m =
        RawMosaicBuffer::new(ew, eh, CfaPattern::Rggb, BitDepth::B12, edge_samples).unwrap();
    let rmse = |alg: DemosaicAlgorithm| -> f64 {
        let out = demosaic_bayer(&edge_m, alg, &budget).unwrap();
        let mut sse = 0.0f64;
        let mut n = 0usize;
        for y in 2..eh - 2 {
            for x in 2..ew - 2 {
                let i = (y * ew + x) as usize;
                for &v in &out[i][..3] {
                    let d = f64::from(v - truth[i]);
                    sse += d * d;
                    n += 1;
                }
            }
        }
        (sse / n as f64).sqrt()
    };
    let r_bil = rmse(DemosaicAlgorithm::Bilinear);
    let r_mhc = rmse(DemosaicAlgorithm::MalvarHeCutler);
    assert!(
        r_mhc < r_bil,
        "expected MalvarHeCutler RMSE ({r_mhc:.5}) < Bilinear ({r_bil:.5}) on neutral edge"
    );

    // develop_raw matches develop_raw_pixels bit-for-bit.
    let params = DevelopParams::from_mosaic(&edge_m);
    let (spec, _caps, bytes) = develop_raw(&edge_m, &params, &budget).unwrap();
    assert_eq!(spec.format, PixelFormat::RGBA_F32);
    assert_eq!(spec.color.transfer, TransferFn::Linear);
    let px = develop_raw_pixels(&edge_m, &params, &budget).unwrap();
    let from_bytes: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let flat_px: Vec<f32> = px.into_iter().flatten().collect();
    assert_eq!(from_bytes, flat_px);
}

fn magick_supports_dng() -> bool {
    // Require the built-in LibRaw (`raw`) delegate rather than an external dcraw/ufraw-batch
    // delegate so `dng:use-camera-wb` and the default BT.709 curve are guaranteed.
    let Ok(ver) = Command::new("magick")
        .arg("-version")
        .stdin(Stdio::null())
        .output()
    else {
        return false;
    };
    if !ver.status.success() {
        return false;
    }
    let has_builtin_raw = String::from_utf8_lossy(&ver.stdout).lines().any(|line| {
        line.strip_prefix("Delegates (built-in):")
            .is_some_and(|rest| rest.split_whitespace().any(|d| d == "raw"))
    });
    if !has_builtin_raw {
        return false;
    }

    let Ok(out) = Command::new("magick")
        .args(["-list", "format"])
        .stdin(Stdio::null())
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let (mut has_dng, mut has_tiff) = (false, false);
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 3 && cols[2].starts_with('r') {
            let name = cols[0].trim_end_matches('*');
            has_dng |= name.eq_ignore_ascii_case("DNG");
            has_tiff |= name.eq_ignore_ascii_case("TIFF");
        }
    }
    has_dng && has_tiff
}

#[test]
fn raw_dng_tiff_preview_and_optional_magick_diff() {
    let budget = ResourceBudget::default();

    // Standard sRGB (D65) XYZ -> linear sRGB matrix (IEC 61966-2-1) so a camera
    // whose primaries are linear sRGB has ColorMatrix1 = XYZ_to_sRGB.
    let xyz_to_srgb = [
        [3.240_454_2_f32, -1.537_138_5, -0.498_531_4],
        [-0.969_266, 1.876_010_8, 0.041_556],
        [0.055_643_4, -0.204_025_9, 1.057_225_2],
    ];

    // Offline preview vs non-preview parity.
    let (w, h) = (32u32, 24u32);
    let mosaic = flat_rgb_mosaic(w, h, CfaPattern::Rggb, 16, [32000, 16000, 8000]);
    let mut meta = DngMetadata::from_mosaic(&mosaic).unwrap();
    meta.black_level = Some([0.0; 4]);
    meta.white_level = Some([65535.0; 4]);
    meta.as_shot_neutral = Some([1.0, 1.0, 1.0]);
    meta.color_matrix_1 = Some(xyz_to_srgb);
    meta.calibration_illuminant1 = Some(21); // D65

    let no_prev = encode_dng(&mosaic, &meta, &DngWriteOptions::default()).unwrap();
    let with_prev = encode_dng(
        &mosaic,
        &meta,
        &DngWriteOptions {
            emit_subifd_preview: true,
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    let d_no = decode_dng(&no_prev, &budget).unwrap();
    let d_pr = decode_dng(&with_prev, &budget).unwrap();
    assert!(!d_no.metadata.has_subifds);
    assert!(d_pr.metadata.has_subifds);
    assert_eq!(d_pr.mosaic, d_no.mosaic);
    assert_eq!((d_pr.mosaic.width(), d_pr.mosaic.height()), (w, h));

    let metered = MeteredSource::with_budget(SliceSource::new(&with_prev), budget.clone());
    let d_src = decode_dng_source(&metered, &budget).unwrap();
    assert_eq!(d_src, d_pr);

    // Optional host ImageMagick 7 (LibRaw) differential check.
    if !magick_supports_dng() {
        eprintln!("[skip] magick with DNG/LibRaw delegate not found on $PATH");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let prev_path = tmp.path().join("with_prev.dng");
    fs::write(&prev_path, &with_prev).unwrap();

    // 1. Reading IFD0 strictly as TIFF returns the embedded 2x2 grayscale preview.
    let tiff_out = tmp.path().join("prev.gray");
    let tiff_in = format!("tiff:{}", prev_path.display());
    let tiff_dst = format!("gray:{}", tiff_out.display());
    let id = Command::new("magick")
        .args(["identify", "-format", "%wx%h", &tiff_in])
        .env("MAGICK_THREAD_LIMIT", "1")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        id.status.success(),
        "magick identify tiff: {}",
        String::from_utf8_lossy(&id.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&id.stdout).trim(), "2x2");
    let conv = Command::new("magick")
        .args([&tiff_in, "-depth", "8", &tiff_dst])
        .env("MAGICK_THREAD_LIMIT", "1")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(conv.status.success());
    assert_eq!(fs::read(&tiff_out).unwrap(), [0u8, 128, 128, 255]);

    // 2. Reading as DNG (LibRaw) develops the full-res CFA across all 4 Bayer patterns,
    //    both preview & no-preview, matching libimg-raw linear RGB after sRGB/BT.709 decode.
    //    Use `dng:use-camera-wb=true`, `dng:no-auto-bright=true`, `dng:output-color=1`.
    let mut verified = 0usize;
    for &pattern in &ALL_BAYER {
        for (bits, comp, emit_prev) in [
            (16u8, DngCompression::Uncompressed, true),
            (12, DngCompression::Uncompressed, false),
            (14, DngCompression::LosslessJpeg, false),
        ] {
            let max_v = ((1u32 << bits) - 1) as f32;
            let bl = (0.05 * max_v).round();
            let raw_rgb = [
                (bl + 0.50 * (max_v - bl)).round() as u16,
                (bl + 0.25 * (max_v - bl)).round() as u16,
                (bl + 0.12 * (max_v - bl)).round() as u16,
            ];
            let m = flat_rgb_mosaic(w, h, pattern, bits, raw_rgb);
            let mut md = DngMetadata::from_mosaic(&m).unwrap();
            md.black_level = Some([bl; 4]);
            md.white_level = Some([max_v; 4]);
            md.as_shot_neutral = Some([1.0, 1.0, 1.0]);
            md.color_matrix_1 = Some(xyz_to_srgb);
            md.calibration_illuminant1 = Some(21);
            let bytes = encode_dng(
                &m,
                &md,
                &DngWriteOptions {
                    compression: comp,
                    emit_subifd_preview: emit_prev,
                    ..DngWriteOptions::default()
                },
            )
            .unwrap();
            let dec = decode_dng(&bytes, &budget).unwrap();
            let params = DevelopParams::from_dng_metadata(&dec.metadata, None).unwrap();
            let our_px = develop_raw_pixels(&dec.mosaic, &params, &budget).unwrap();
            let our_center = our_px[(12 * w + 16) as usize];

            let dp = tmp.path().join("case.dng");
            let op = tmp.path().join("case.rgb");
            fs::write(&dp, &bytes).unwrap();
            let _ = fs::remove_file(&op);
            let dng_in = format!("dng:{}", dp.display());
            let rgb_out = format!("rgb:{}", op.display());
            let out = Command::new("magick")
                .args([
                    "-define",
                    "dng:use-camera-wb=true",
                    "-define",
                    "dng:no-auto-bright=true",
                    "-define",
                    "dng:output-color=1",
                    "-define",
                    "dng:interpolation-quality=0",
                    &dng_in,
                    "-depth",
                    "16",
                    "-endian",
                    "LSB",
                    &rgb_out,
                ])
                .env("MAGICK_THREAD_LIMIT", "1")
                .env("OMP_NUM_THREADS", "1")
                .stdin(Stdio::null())
                .output()
                .unwrap();
            let lbl = format!("magick dng {pattern:?} {bits}b {comp:?} prev={emit_prev}");
            assert!(
                out.status.success(),
                "{lbl}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let raw16 = fs::read(&op).unwrap();
            assert_eq!(raw16.len(), (w * h * 3 * 2) as usize, "{lbl}: dims");
            let base = ((12 * w + 16) * 3 * 2) as usize;
            // ImageMagick 7's DNG coder exposes no `dng:gamma` define and outputs LibRaw's default
            // BT.709-like curve (`gamm = {1/2.222, 4.5}`); invert it to compare in linear sRGB.
            let libraw_to_linear = |y: f32| -> f32 {
                const TOE: f32 = 0.018_053_97;
                const ALPHA: f32 = 0.099_296_8;
                if y <= 4.5 * TOE {
                    y / 4.5
                } else {
                    ((y + ALPHA) / (1.0 + ALPHA)).powf(2.222)
                }
            };
            let m_rgb = [
                libraw_to_linear(
                    f32::from(u16::from_le_bytes([raw16[base], raw16[base + 1]])) / 65535.0,
                ),
                libraw_to_linear(
                    f32::from(u16::from_le_bytes([raw16[base + 2], raw16[base + 3]])) / 65535.0,
                ),
                libraw_to_linear(
                    f32::from(u16::from_le_bytes([raw16[base + 4], raw16[base + 5]])) / 65535.0,
                ),
            ];
            for c in 0..3 {
                assert!(
                    (m_rgb[c] - our_center[c]).abs() < 0.005,
                    "{lbl}: magick_linear={m_rgb:?} vs ours={:?}",
                    &our_center[..3]
                );
            }
            verified += 1;
        }
    }
    eprintln!("[magick dng oracle] verified preview + {verified} RAW develop cases");
}
