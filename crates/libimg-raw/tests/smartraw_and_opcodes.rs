#![forbid(unsafe_code)]

//! Behavioral, roundtrip, DNG integration, and adversarial boundary tests for
//! DNG 1.3–1.6 `OpcodeList1/2/3`, dual-illuminant DCP, LCP lens correction, and
//! SmartRAW ISP stages (highlight recovery, CFA-aware denoise, tone mapping).

use libimg_core::{BitDepth, CfaPattern, ImgError, ResourceBudget};
use libimg_ops::{LocalToneMapParams, ToneMapCurve, ToneMapParams};
use libimg_raw::{
    DCP_TIFF_MAGIC, DemosaicAlgorithm, DevelopParams, DngCameraProfile, DngOpcode, GainMapOpcode,
    HighlightRecoveryMode, HighlightRecoveryParams, HsvLut, HsvLutEncoding, LensCorrectionProfile,
    MAX_GAIN_MAP_ENTRIES, OpcodeAreaSpec, OpcodeEntry, OpcodeFlags, OpcodeImage, OpcodeList,
    OpcodePolicy, RawDenoiseParams, RawMosaicBuffer, RawToneMap, SmartRawOptions, TcaModel,
    XTransPattern, apply_opcode_list, apply_opcode_list_raw_u16, apply_opcode_list_rgba_f32,
    cct_interpolation_weight, decode_and_develop_dng, decode_dng, denoise_cfa_plane,
    denoise_chroma_rgba_f32, develop_raw, encode_dng_simple, encode_opcode_list,
    illuminant_cct_kelvin, parse_opcode_list, recover_highlights_rgba_f32, xy_to_cct_kelvin,
};

fn full_area(w: u32, h: u32, planes: u32) -> OpcodeAreaSpec {
    OpcodeAreaSpec {
        top: 0,
        left: 0,
        bottom: h,
        right: w,
        plane: 0,
        planes,
        row_pitch: 1,
        col_pitch: 1,
    }
}

fn entry(opcode: DngOpcode) -> OpcodeEntry {
    OpcodeEntry {
        min_dng_version: 0x0103_0000,
        flags: OpcodeFlags(0),
        opcode,
    }
}

fn luma709(px: [f32; 4]) -> f32 {
    0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]
}

fn bytes_to_rgba(b: &[u8]) -> Vec<[f32; 4]> {
    b.as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            [
                f32::from_le_bytes(c[0..4].try_into().unwrap()),
                f32::from_le_bytes(c[4..8].try_into().unwrap()),
                f32::from_le_bytes(c[8..12].try_into().unwrap()),
                f32::from_le_bytes(c[12..16].try_into().unwrap()),
            ]
        })
        .collect()
}

/// Build a minimal little-endian TIFF/DNG 1.4 16-bit uncompressed Bayer image
/// with arbitrary extra IFD tags (e.g. OpcodeList1/2/3, DCP tags).
fn build_custom_dng(
    w: u32,
    h: u32,
    samples: &[u16],
    extra_tags: &[(u16, u16, u32, Vec<u8>)],
) -> Vec<u8> {
    let mut tags: Vec<(u16, u16, u32, Vec<u8>)> = vec![
        (254, 4, 1, 0u32.to_le_bytes().to_vec()),  // NewSubfileType
        (256, 4, 1, w.to_le_bytes().to_vec()),     // ImageWidth
        (257, 4, 1, h.to_le_bytes().to_vec()),     // ImageLength
        (258, 3, 1, 16u16.to_le_bytes().to_vec()), // BitsPerSample
        (259, 3, 1, 1u16.to_le_bytes().to_vec()),  // Compression = 1
        (262, 3, 1, 32803u16.to_le_bytes().to_vec()), // Photometric = CFA
        (277, 3, 1, 1u16.to_le_bytes().to_vec()),  // SamplesPerPixel
        (278, 4, 1, h.to_le_bytes().to_vec()),     // RowsPerStrip
        (
            279,
            4,
            1,
            ((samples.len() * 2) as u32).to_le_bytes().to_vec(),
        ),
        (33421, 3, 2, vec![2, 0, 2, 0]), // CFARepeatPatternDim
        (33422, 1, 4, vec![0, 1, 1, 2]), // CFAPattern RGGB
        (50706, 1, 4, vec![1, 4, 0, 0]), // DNGVersion
        (50714, 4, 1, 0u32.to_le_bytes().to_vec()), // BlackLevel
        (50717, 4, 1, 65535u32.to_le_bytes().to_vec()), // WhiteLevel
    ];
    for t in extra_tags {
        tags.retain(|e| e.0 != t.0);
        tags.push(t.clone());
    }
    // Placeholder for StripOffsets (273).
    tags.push((273, 4, 1, vec![0, 0, 0, 0]));
    tags.sort_by_key(|t| t.0);

    let ifd_off = 8usize;
    let ifd_end = ifd_off + 2 + tags.len() * 12 + 4;
    let mut payload = Vec::new();
    let mut out = vec![0u8; ifd_end];
    out[0..4].copy_from_slice(&[b'I', b'I', 42, 0]);
    out[4..8].copy_from_slice(&(ifd_off as u32).to_le_bytes());
    out[8..10].copy_from_slice(&(tags.len() as u16).to_le_bytes());

    let mut strip_off_slot = 0usize;
    for (i, (tag, ty, count, data)) in tags.iter().enumerate() {
        let pos = ifd_off + 2 + i * 12;
        out[pos..pos + 2].copy_from_slice(&tag.to_le_bytes());
        out[pos + 2..pos + 4].copy_from_slice(&ty.to_le_bytes());
        out[pos + 4..pos + 8].copy_from_slice(&count.to_le_bytes());
        if *tag == 273 {
            strip_off_slot = pos + 8;
        } else if data.len() <= 4 {
            out[pos + 8..pos + 8 + data.len()].copy_from_slice(data);
        } else {
            if payload.len() % 2 == 1 {
                payload.push(0);
            }
            let off = (ifd_end + payload.len()) as u32;
            out[pos + 8..pos + 12].copy_from_slice(&off.to_le_bytes());
            payload.extend_from_slice(data);
        }
    }
    if payload.len() % 2 == 1 {
        payload.push(0);
    }
    let strip_off = (ifd_end + payload.len()) as u32;
    out[strip_off_slot..strip_off_slot + 4].copy_from_slice(&strip_off.to_le_bytes());
    for &s in samples {
        payload.extend_from_slice(&s.to_le_bytes());
    }
    out.extend_from_slice(&payload);
    out
}

fn srat_mat(m: [[f32; 3]; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(72);
    for row in m {
        for v in row {
            let num = (f64::from(v) * 10_000.0).round() as i32;
            out.extend_from_slice(&num.to_le_bytes());
            out.extend_from_slice(&10_000i32.to_le_bytes());
        }
    }
    out
}

fn rat3(v: [f32; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24);
    for x in v {
        let num = (f64::from(x) * 10_000.0).round() as u32;
        out.extend_from_slice(&num.to_le_bytes());
        out.extend_from_slice(&10_000u32.to_le_bytes());
    }
    out
}

#[test]
fn all_13_dng_opcodes_wire_roundtrip_and_execute() {
    let budget = ResourceBudget::default();
    let policy = OpcodePolicy::default();

    let all = OpcodeList {
        entries: vec![
            entry(DngOpcode::WarpRectilinear {
                coeffs: vec![[1.0, 0.05, -0.01, 0.002, 0.001, -0.001]],
                cx: 0.5,
                cy: 0.5,
            }),
            entry(DngOpcode::WarpFisheye {
                coeffs: vec![[0.9, 0.02, 0.0, 0.0]],
                cx: 0.5,
                cy: 0.5,
            }),
            entry(DngOpcode::FixVignetteRadial {
                coeffs: [0.25, 0.0, 0.0, 0.0, 0.0],
                cx: 0.5,
                cy: 0.5,
            }),
            entry(DngOpcode::FixBadPixelsConstant {
                constant: 0,
                bayer_phase: 0,
            }),
            entry(DngOpcode::FixBadPixelsList {
                bayer_phase: 0,
                points: vec![[2, 2], [999, 999]],
                rects: vec![[4, 4, 5, 5]],
            }),
            entry(DngOpcode::TrimBounds {
                top: 1,
                left: 2,
                bottom: 7,
                right: 8,
            }),
            entry(DngOpcode::MapTable {
                area: full_area(4, 4, 1),
                table: vec![10, 20, 30, 40],
            }),
            entry(DngOpcode::MapPolynomial {
                area: full_area(4, 4, 1),
                coeffs: vec![0.1, 0.5, 0.25],
            }),
            entry(DngOpcode::GainMap(GainMapOpcode {
                area: full_area(4, 4, 1),
                map_points_v: 2,
                map_points_h: 2,
                map_spacing_v: 1.0,
                map_spacing_h: 1.0,
                map_origin_v: 0.0,
                map_origin_h: 0.0,
                map_planes: 1,
                gains: vec![1.0, 2.0, 3.0, 4.0],
            })),
            entry(DngOpcode::DeltaPerRow {
                area: full_area(4, 2, 1),
                deltas: vec![0.1, -0.2],
            }),
            entry(DngOpcode::DeltaPerColumn {
                area: full_area(2, 4, 1),
                deltas: vec![0.05, 0.15],
            }),
            entry(DngOpcode::ScalePerRow {
                area: full_area(4, 2, 1),
                scales: vec![2.0, 0.5],
            }),
            entry(DngOpcode::ScalePerColumn {
                area: full_area(2, 4, 1),
                scales: vec![1.5, 0.25],
            }),
        ],
    };
    let wire = encode_opcode_list(&all).unwrap();
    let parsed = parse_opcode_list(&wire, Some(0), policy, &budget).unwrap();
    assert_eq!(parsed, all);

    // 1. WarpRectilinear identity vs extreme coefficients (clamp cleanly, no NaN/panic).
    let id_warp = OpcodeList {
        entries: vec![entry(DngOpcode::WarpRectilinear {
            coeffs: vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 3],
            cx: 0.5,
            cy: 0.5,
        })],
    };
    assert!(id_warp.is_identity_for(8, 8, 3, policy));
    let mut grad = OpcodeImage::new(9, 9, 1, (0..81).map(|i| (i as f32) / 80.0).collect()).unwrap();
    let extreme = OpcodeList {
        entries: vec![entry(DngOpcode::WarpRectilinear {
            coeffs: vec![[1e6, 1e6, 0.0, 0.0, 1e4, -1e4]],
            cx: 0.5,
            cy: 0.5,
        })],
    };
    apply_opcode_list(&mut grad, &extreme, policy, &budget).unwrap();
    assert!(
        grad.data
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
    // Center pixel (4, 4) has dx = dy = 0 -> exact 40/80 = 0.5.
    assert!((grad.data[40] - 0.5).abs() < 1e-6);

    // 2. WarpFisheye keeps center fixed and clamps extremes.
    let mut fish_img =
        OpcodeImage::new(9, 9, 1, (0..81).map(|i| (i as f32) / 80.0).collect()).unwrap();
    let fish = OpcodeList {
        entries: vec![entry(DngOpcode::WarpFisheye {
            coeffs: vec![[1.0, 0.0, 0.0, 0.0]],
            cx: 0.5,
            cy: 0.5,
        })],
    };
    assert!(!fish.is_identity_for(9, 9, 1, policy));
    apply_opcode_list(&mut fish_img, &fish, policy, &budget).unwrap();
    assert!((fish_img.data[40] - 0.5).abs() < 1e-6);
    assert!(fish_img.data[80] < 1.0 && fish_img.data[80] > 0.5);

    // 3. FixVignetteRadial: DNG pixel-center convention (x+0.5 - 0.5*w) / hypot(0.5*w, 0.5*h).
    // Center (2, 2) has r = 0; corner (0, 0) has r^2 = (2.0 / 2.5)^2 = 0.64 -> 0.4 * 1.32 = 0.528.
    let mut vig_img = OpcodeImage::new(5, 5, 3, vec![0.4; 75]).unwrap();
    let vig = OpcodeList {
        entries: vec![entry(DngOpcode::FixVignetteRadial {
            coeffs: [0.5, 0.0, 0.0, 0.0, 0.0],
            cx: 0.5,
            cy: 0.5,
        })],
    };
    apply_opcode_list(&mut vig_img, &vig, policy, &budget).unwrap();
    assert!((vig_img.data[(2 * 5 + 2) * 3] - 0.4).abs() < 1e-6);
    assert!((vig_img.data[0] - 0.528).abs() < 1e-5);

    // 4. FixBadPixelsConstant on raw u16 Bayer RGGB (same-channel interpolation only).
    let mut raw = vec![0u16; 6 * 6];
    for y in 0..6 {
        for x in 0..6 {
            raw[y * 6 + x] = match (y & 1, x & 1) {
                (0, 0) => 1000, // R
                (1, 1) => 3000, // B
                _ => 2000,      // G
            };
        }
    }
    raw[2 * 6 + 2] = 0; // bad R
    raw[2 * 6 + 3] = 0; // bad G (adjacent!)
    let fix_c = OpcodeList {
        entries: vec![entry(DngOpcode::FixBadPixelsConstant {
            constant: 0,
            bayer_phase: 1, // DNG BayerPhase 1 = RGGB (0 = GRBG, 2 = BGGR, 3 = GBRG)
        })],
    };
    assert_eq!(
        apply_opcode_list_raw_u16(6, 6, 4095, &mut raw, &fix_c, policy, &budget).unwrap(),
        (6, 6, 0, 0)
    );
    assert_eq!(raw[2 * 6 + 2], 1000);
    assert_eq!(raw[2 * 6 + 3], 2000);

    // 5. FixBadPixelsList (point + rect + ignored OOB point).
    let mut list_img = OpcodeImage::new(6, 6, 1, vec![0.5; 36]).unwrap();
    list_img.data[2 * 6 + 2] = 99.0;
    list_img.data[4 * 6 + 4] = 99.0;
    let fix_l = OpcodeList {
        entries: vec![entry(DngOpcode::FixBadPixelsList {
            bayer_phase: 0,
            points: vec![[2, 2], [50, 50]],
            rects: vec![[4, 4, 5, 5]],
        })],
    };
    apply_opcode_list(&mut list_img, &fix_l, policy, &budget).unwrap();
    assert!((list_img.data[2 * 6 + 2] - 0.5).abs() < 1e-6);
    assert!((list_img.data[4 * 6 + 4] - 0.5).abs() < 1e-6);

    // 6. TrimBounds + cumulative origin.
    let mut trim_img = OpcodeImage::new(6, 5, 1, (0..30).map(|i| i as f32).collect()).unwrap();
    let trim = OpcodeList {
        entries: vec![
            entry(DngOpcode::TrimBounds {
                top: 1,
                left: 2,
                bottom: 5,
                right: 6,
            }),
            entry(DngOpcode::TrimBounds {
                top: 1,
                left: 1,
                bottom: 3,
                right: 3,
            }),
        ],
    };
    apply_opcode_list(&mut trim_img, &trim, policy, &budget).unwrap();
    assert_eq!(trim_img.trim_origin, (2, 3));
    assert_eq!((trim_img.width, trim_img.height), (2, 2));
    assert_eq!(trim_img.data, vec![15.0, 16.0, 21.0, 22.0]);

    // 7. MapTable on raw u16 (with clamp past table_size).
    let mut mt = vec![0u16, 1, 2, 100];
    let mt_op = OpcodeList {
        entries: vec![entry(DngOpcode::MapTable {
            area: full_area(2, 2, 1),
            table: vec![10, 20, 30],
        })],
    };
    apply_opcode_list_raw_u16(2, 2, 65535, &mut mt, &mt_op, policy, &budget).unwrap();
    assert_eq!(mt, vec![10, 20, 30, 30]);

    // 8. MapPolynomial: 0.1 + 0.5*x + 0.25*x^2, input & output clamped to [0, 1].
    let mut poly_img = OpcodeImage::new(3, 1, 1, vec![0.0, 0.5, 2.0]).unwrap();
    let poly_op = OpcodeList {
        entries: vec![entry(DngOpcode::MapPolynomial {
            area: full_area(3, 1, 1),
            coeffs: vec![0.1, 0.5, 0.25],
        })],
    };
    apply_opcode_list(&mut poly_img, &poly_op, policy, &budget).unwrap();
    assert!((poly_img.data[0] - 0.1).abs() < 1e-6);
    assert!((poly_img.data[1] - 0.4125).abs() < 1e-6);
    assert!((poly_img.data[2] - 0.85).abs() < 1e-6);
    let poly_clamp = OpcodeList {
        entries: vec![entry(DngOpcode::MapPolynomial {
            area: full_area(3, 1, 1),
            coeffs: vec![0.5, 1.0],
        })],
    };
    apply_opcode_list(&mut poly_img, &poly_clamp, policy, &budget).unwrap();
    assert_eq!(poly_img.data[2], 1.0);

    // 9. GainMap bilinear interpolation + all-1.0 identity + 3-plane RGBA (alpha set to 1.0).
    let id_gm = OpcodeList {
        entries: vec![entry(DngOpcode::GainMap(GainMapOpcode {
            area: full_area(4, 4, 3),
            map_points_v: 2,
            map_points_h: 2,
            map_spacing_v: 1.0,
            map_spacing_h: 1.0,
            map_origin_v: 0.0,
            map_origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.0; 4],
        }))],
    };
    assert!(id_gm.is_identity_for(4, 4, 3, policy));
    let mut rgba = vec![[1.0f32, 1.0, 1.0, 0.25]; 9];
    let gm_op = OpcodeList {
        entries: vec![entry(DngOpcode::GainMap(GainMapOpcode {
            area: full_area(3, 3, 3),
            map_points_v: 2,
            map_points_h: 2,
            map_spacing_v: 1.0,
            map_spacing_h: 1.0,
            map_origin_v: 0.0,
            map_origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.0, 2.0, 3.0, 4.0],
        }))],
    };
    assert_eq!(
        apply_opcode_list_rgba_f32(3, 3, &mut rgba, &gm_op, policy, &budget).unwrap(),
        (3, 3, 0, 0)
    );
    assert!((rgba[0][0] - 1.0).abs() < 1e-6);
    assert!((rgba[2][0] - 2.0).abs() < 1e-6);
    assert!((rgba[6][0] - 3.0).abs() < 1e-6);
    assert!((rgba[8][0] - 4.0).abs() < 1e-6);
    assert!((rgba[4][0] - 2.5).abs() < 1e-6);
    assert_eq!(rgba[4][3].to_bits(), 1.0f32.to_bits());

    // 10-13. Delta/Scale per row/column with Bayer pitch = 2.
    let mut ds = OpcodeImage::new(4, 4, 1, vec![1.0; 16]).unwrap();
    let sub = OpcodeAreaSpec {
        top: 0,
        left: 0,
        bottom: 4,
        right: 4,
        plane: 0,
        planes: 1,
        row_pitch: 2,
        col_pitch: 2,
    };
    let ds_op = OpcodeList {
        entries: vec![
            entry(DngOpcode::DeltaPerRow {
                area: sub,
                deltas: vec![1.0, 3.0],
            }),
            entry(DngOpcode::ScalePerRow {
                area: sub,
                scales: vec![2.0, 0.5],
            }),
            entry(DngOpcode::DeltaPerColumn {
                area: sub,
                deltas: vec![0.0, 1.0],
            }),
            entry(DngOpcode::ScalePerColumn {
                area: sub,
                scales: vec![1.0, 3.0],
            }),
        ],
    };
    apply_opcode_list(&mut ds, &ds_op, policy, &budget).unwrap();
    assert!((ds.data[0] - 4.0).abs() < 1e-6);
    assert!((ds.data[2] - 15.0).abs() < 1e-6);
    assert!((ds.data[8] - 2.0).abs() < 1e-6);
    assert!((ds.data[10] - 9.0).abs() < 1e-6);
    assert_eq!(ds.data[1], 1.0); // odd column untouched
    assert_eq!(ds.data[4], 1.0); // odd row untouched
}

#[test]
fn opcode_policy_and_malicious_payloads() {
    let budget = ResourceBudget::default();
    let mk_raw = |id: u32, ver: u32, flags: u32, body: &[u8]| {
        let mut b = Vec::new();
        b.extend_from_slice(&1u32.to_be_bytes());
        b.extend_from_slice(&id.to_be_bytes());
        b.extend_from_slice(&ver.to_be_bytes());
        b.extend_from_slice(&flags.to_be_bytes());
        b.extend_from_slice(&(body.len() as u32).to_be_bytes());
        b.extend_from_slice(body);
        b
    };

    // Unknown optional opcode skipped by default, rejected when strict.
    let unk_opt = mk_raw(999, 0x0103_0000, 1, &[1, 2, 3]);
    let parsed = parse_opcode_list(&unk_opt, None, OpcodePolicy::default(), &budget).unwrap();
    let mut img = OpcodeImage::new(2, 2, 1, vec![0.5; 4]).unwrap();
    apply_opcode_list(&mut img, &parsed, OpcodePolicy::default(), &budget).unwrap();
    let strict = OpcodePolicy {
        ignore_if_optional: false,
        is_preview: false,
    };
    assert!(matches!(
        parse_opcode_list(&unk_opt, None, strict, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    // Unknown required opcode always rejected.
    let unk_req = mk_raw(999, 0x0103_0000, 0, &[]);
    assert!(parse_opcode_list(&unk_req, None, OpcodePolicy::default(), &budget).is_err());
    // Future min_dng_version optional vs required.
    let fut_opt = mk_raw(3, 0x0109_0000, 1, &[]);
    assert!(parse_opcode_list(&fut_opt, None, OpcodePolicy::default(), &budget).is_ok());
    let fut_req = mk_raw(3, 0x0109_0000, 0, &[]);
    assert!(parse_opcode_list(&fut_req, None, OpcodePolicy::default(), &budget).is_err());

    // SKIP_FOR_PREVIEW flag.
    let prev_list = OpcodeList {
        entries: vec![OpcodeEntry {
            min_dng_version: 0x0103_0000,
            flags: OpcodeFlags(OpcodeFlags::SKIP_FOR_PREVIEW),
            opcode: DngOpcode::ScalePerRow {
                area: full_area(2, 2, 1),
                scales: vec![2.0, 2.0],
            },
        }],
    };
    apply_opcode_list(
        &mut img,
        &prev_list,
        OpcodePolicy {
            ignore_if_optional: true,
            is_preview: true,
        },
        &budget,
    )
    .unwrap();
    assert_eq!(img.data, vec![0.5; 4]);

    // Truncated header & trailing bytes.
    assert!(parse_opcode_list(&[0, 0, 0], None, OpcodePolicy::default(), &budget).is_err());
    assert!(parse_opcode_list(&unk_opt[..12], None, OpcodePolicy::default(), &budget).is_err());
    let mut trailing = unk_opt.clone();
    trailing.push(0);
    assert!(parse_opcode_list(&trailing, None, OpcodePolicy::default(), &budget).is_err());

    // Oversized GainMap grid (u64 overflow & > MAX_GAIN_MAP_ENTRIES).
    for (mv, mh, mp) in [
        (u32::MAX, u32::MAX, 4u32),
        ((MAX_GAIN_MAP_ENTRIES as u32) + 1, 1, 1),
    ] {
        let mut body = vec![0u8; 32]; // area
        body[8..12].copy_from_slice(&4u32.to_be_bytes());
        body[12..16].copy_from_slice(&4u32.to_be_bytes());
        body[20..24].copy_from_slice(&1u32.to_be_bytes());
        body[24..28].copy_from_slice(&1u32.to_be_bytes());
        body[28..32].copy_from_slice(&1u32.to_be_bytes());
        body.extend_from_slice(&mv.to_be_bytes());
        body.extend_from_slice(&mh.to_be_bytes());
        for d in [1.0f64, 1.0, 0.0, 0.0] {
            body.extend_from_slice(&d.to_be_bytes());
        }
        body.extend_from_slice(&mp.to_be_bytes());
        let raw = mk_raw(9, 0x0103_0000, 0, &body);
        assert!(parse_opcode_list(&raw, None, OpcodePolicy::default(), &budget).is_err());
    }

    // NaN/Inf in FixVignetteRadial, cx out of [0, 1], degree 9, bayer_phase 4, negative gain.
    let bad_lists = [
        OpcodeList {
            entries: vec![entry(DngOpcode::FixVignetteRadial {
                coeffs: [f64::NAN, 0.0, 0.0, 0.0, 0.0],
                cx: 0.5,
                cy: 0.5,
            })],
        },
        OpcodeList {
            entries: vec![entry(DngOpcode::FixVignetteRadial {
                coeffs: [0.0; 5],
                cx: 1.5,
                cy: 0.5,
            })],
        },
        OpcodeList {
            entries: vec![entry(DngOpcode::MapPolynomial {
                area: full_area(2, 2, 1),
                coeffs: vec![0.0; 10],
            })],
        },
        OpcodeList {
            entries: vec![entry(DngOpcode::FixBadPixelsConstant {
                constant: 0,
                bayer_phase: 4,
            })],
        },
        OpcodeList {
            entries: vec![entry(DngOpcode::FixBadPixelsList {
                bayer_phase: 0,
                points: vec![],
                rects: vec![[3, 0, 2, 2]],
            })],
        },
        OpcodeList {
            entries: vec![entry(DngOpcode::GainMap(GainMapOpcode {
                area: full_area(2, 2, 1),
                map_points_v: 1,
                map_points_h: 1,
                map_spacing_v: 1.0,
                map_spacing_h: 1.0,
                map_origin_v: 0.0,
                map_origin_h: 0.0,
                map_planes: 1,
                gains: vec![-0.5],
            }))],
        },
    ];
    for bl in &bad_lists {
        let w = encode_opcode_list(bl).unwrap();
        assert!(parse_opcode_list(&w, None, OpcodePolicy::default(), &budget).is_err());
    }

    // DeltaPerRow count mismatch.
    let bad_count = OpcodeList {
        entries: vec![entry(DngOpcode::DeltaPerRow {
            area: full_area(2, 2, 1),
            deltas: vec![0.1],
        })],
    };
    assert!(apply_opcode_list(&mut img, &bad_count, OpcodePolicy::default(), &budget).is_err());

    // Tight ResourceBudget on GainMap parse.
    let gm_wire = encode_opcode_list(&OpcodeList {
        entries: vec![entry(DngOpcode::GainMap(GainMapOpcode {
            area: full_area(8, 8, 1),
            map_points_v: 32,
            map_points_h: 32,
            map_spacing_v: 0.03,
            map_spacing_h: 0.03,
            map_origin_v: 0.0,
            map_origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.0; 1024],
        }))],
    })
    .unwrap();
    let tight = ResourceBudget {
        max_live_bytes: 512,
        ..ResourceBudget::default()
    };
    assert!(parse_opcode_list(&gm_wire, None, OpcodePolicy::default(), &tight).is_err());
}

#[test]
fn dng_end_to_end_opcodelists_identity_parity_and_embedded_dcp() {
    let budget = ResourceBudget::default();
    let (w, h) = (8u32, 8u32);
    let mut samples = vec![0u16; (w * h) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            samples[y * w as usize + x] = match (y & 1, x & 1) {
                (0, 0) => 20_000,
                (1, 1) => 24_000,
                _ => 32_000,
            };
        }
    }
    let cm1 = [
        [0.85, -0.25, -0.08],
        [-0.38, 1.18, 0.22],
        [-0.06, 0.16, 0.62],
    ];
    let cm2 = [
        [0.72, -0.18, -0.05],
        [-0.32, 1.12, 0.20],
        [-0.04, 0.12, 0.70],
    ];
    let base_tags = vec![
        (50721, 10, 9, srat_mat(cm1)),
        (50728, 5, 3, rat3([0.6, 1.0, 0.75])),
        (50778, 3, 1, 17u16.to_le_bytes().to_vec()),
    ];
    let plain_dng = build_custom_dng(w, h, &samples, &base_tags);
    let (s0, _, b0) = decode_and_develop_dng(&plain_dng, None, &budget, false).unwrap();

    // Identity OpcodeList3 + embedded dual-illuminant DCP stay 100% bit-exact by default.
    let id_op3 = encode_opcode_list(&OpcodeList {
        entries: vec![
            entry(DngOpcode::WarpRectilinear {
                coeffs: vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 3],
                cx: 0.5,
                cy: 0.5,
            }),
            entry(DngOpcode::GainMap(GainMapOpcode {
                area: full_area(w, h, 3),
                map_points_v: 2,
                map_points_h: 2,
                map_spacing_v: 1.0,
                map_spacing_h: 1.0,
                map_origin_v: 0.0,
                map_origin_h: 0.0,
                map_planes: 1,
                gains: vec![1.0; 4],
            })),
        ],
    })
    .unwrap();
    let mut be_bytes = Vec::new();
    be_bytes.extend_from_slice(&10_000i32.to_le_bytes()); // +1.0 EV BaselineExposure
    be_bytes.extend_from_slice(&10_000i32.to_le_bytes());
    let mut rich_tags = base_tags.clone();
    rich_tags.push((50722, 10, 9, srat_mat(cm2)));
    rich_tags.push((50779, 3, 1, 21u16.to_le_bytes().to_vec()));
    rich_tags.push((50730, 10, 1, be_bytes));
    rich_tags.push((51022, 7, id_op3.len() as u32, id_op3));
    let rich_dng = build_custom_dng(w, h, &samples, &rich_tags);
    let (s1, _, b1) = decode_and_develop_dng(&rich_dng, None, &budget, false).unwrap();
    assert_eq!(s0, s1);
    assert_eq!(b0, b1, "default decode_and_develop_dng must stay bit-exact");

    // Opting into embedded DCP applies dual-illuminant profile + +1.0 EV BaselineExposure.
    let decoded = decode_dng(&rich_dng, &budget).unwrap();
    assert!(decoded.metadata.camera_profile.is_some());
    assert_eq!(decoded.metadata.opcode_lists.list3.entries.len(), 2);
    let mut dcp_params =
        DevelopParams::from_dng_metadata_with_dcp(&decoded.metadata, None).unwrap();
    dcp_params.clamp_output = false;
    let (_, _, b_dcp) =
        decode_and_develop_dng(&rich_dng, Some(&dcp_params), &budget, false).unwrap();
    assert_ne!(b_dcp, b0);
    let px_dcp = bytes_to_rgba(&b_dcp);
    assert!(px_dcp.iter().all(|p| p.iter().all(|v| v.is_finite())));

    // Active OpcodeList1 (FixBadPixels + odd TrimBounds (1,1)->(7,7)),
    // OpcodeList2 (GainMap 1.25), OpcodeList3 (ScalePerRow 0.5 + TrimBounds -> 4x4).
    let mut bad_samples = samples.clone();
    bad_samples[2 * w as usize + 2] = 0;
    let op1 = encode_opcode_list(&OpcodeList {
        entries: vec![
            entry(DngOpcode::FixBadPixelsConstant {
                constant: 0,
                bayer_phase: 1, // RGGB
            }),
            entry(DngOpcode::TrimBounds {
                top: 1,
                left: 1,
                bottom: 7,
                right: 7,
            }),
        ],
    })
    .unwrap();
    let op2 = encode_opcode_list(&OpcodeList {
        entries: vec![entry(DngOpcode::GainMap(GainMapOpcode {
            area: full_area(6, 6, 1),
            map_points_v: 1,
            map_points_h: 1,
            map_spacing_v: 1.0,
            map_spacing_h: 1.0,
            map_origin_v: 0.0,
            map_origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.25],
        }))],
    })
    .unwrap();
    let op3 = encode_opcode_list(&OpcodeList {
        entries: vec![
            entry(DngOpcode::ScalePerRow {
                area: full_area(6, 6, 3),
                scales: vec![0.5; 6],
            }),
            entry(DngOpcode::TrimBounds {
                top: 1,
                left: 1,
                bottom: 5,
                right: 5,
            }),
        ],
    })
    .unwrap();
    let mut op_tags = base_tags;
    op_tags.push((51008, 7, op1.len() as u32, op1));
    op_tags.push((51009, 7, op2.len() as u32, op2));
    op_tags.push((51022, 7, op3.len() as u32, op3));
    let op_dng = build_custom_dng(w, h, &bad_samples, &op_tags);
    let (s_op, _, b_op) = decode_and_develop_dng(&op_dng, None, &budget, false).unwrap();
    assert_eq!((s_op.width, s_op.height), (4, 4));
    let px_op = bytes_to_rgba(&b_op);
    assert!(px_op.iter().all(|p| p.iter().all(|v| v.is_finite())));
    // Compare against apply_opcodes = false (keeps full 8x8).
    let mut no_op = DevelopParams::from_dng_metadata(&decoded.metadata, None).unwrap();
    no_op.smart_raw.apply_opcodes = false;
    let (s_no, _, _) = decode_and_develop_dng(&op_dng, Some(&no_op), &budget, false).unwrap();
    assert_eq!((s_no.width, s_no.height), (8, 8));
}

#[test]
fn dcp_dual_illuminant_hsv_lut_and_roundtrips() {
    let budget = ResourceBudget::default();
    assert_eq!(illuminant_cct_kelvin(17), Some(2856.0));
    assert_eq!(illuminant_cct_kelvin(21), Some(6504.0));
    assert!((xy_to_cct_kelvin(0.3127, 0.3290) - 6504.0).abs() < 30.0);
    assert!((xy_to_cct_kelvin(0.3457, 0.3585) - 5003.0).abs() < 30.0);
    assert!((xy_to_cct_kelvin(0.4476, 0.4074) - 2856.0).abs() < 40.0);

    assert_eq!(cct_interpolation_weight(2500.0, 2856.0, 6504.0), 0.0);
    assert_eq!(cct_interpolation_weight(8000.0, 2856.0, 6504.0), 1.0);
    let w_mid = cct_interpolation_weight(4000.0, 2856.0, 6504.0);
    assert!(w_mid > 0.4 && w_mid < 0.6);
    assert!((w_mid + cct_interpolation_weight(4000.0, 6504.0, 2856.0) - 1.0).abs() < 1e-6);

    // ForwardMatrix rows summing to D50 XYZ (0.96422, 1.0, 0.82521) map neutral [1,1,1] -> D65 [1,1,1].
    let fm_d50 = [
        [0.436_07, 0.385_06, 0.143_09],
        [0.222_50, 0.716_87, 0.060_63],
        [0.013_93, 0.097_10, 0.714_18],
    ];
    let hsm1 = HsvLut {
        hue_divs: 6,
        sat_divs: 2,
        val_divs: 1,
        encoding: HsvLutEncoding::Linear,
        data: vec![[0.0, 1.0, 1.0]; 12],
    };
    let mut hsm2_entries = vec![[0.0, 1.0, 1.0]; 12];
    for h in 0..6 {
        hsm2_entries[h * 2 + 1] = [10.0, 1.1, 1.0];
    }
    let hsm2 = HsvLut {
        hue_divs: 6,
        sat_divs: 2,
        val_divs: 1,
        encoding: HsvLutEncoding::Linear,
        data: hsm2_entries,
    };
    let look = HsvLut {
        hue_divs: 6,
        sat_divs: 2,
        val_divs: 3,
        encoding: HsvLutEncoding::Srgb,
        data: vec![[0.0, 1.0, 1.0]; 36],
    };

    let prof = DngCameraProfile {
        name: Some("Test Dual".to_owned()),
        unique_camera_model: Some("TestCam".to_owned()),
        calibration_illuminant1: 17,
        calibration_illuminant2: Some(21),
        color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        color_matrix_2: Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        camera_calibration_1: Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        camera_calibration_2: Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        forward_matrix_1: Some(fm_d50),
        forward_matrix_2: Some(fm_d50),
        baseline_exposure: 0.0,
        hue_sat_map_1: Some(hsm1),
        hue_sat_map_2: Some(hsm2),
        look_table: Some(look),
        tone_curve: None,
    };
    prof.validate().unwrap();

    // Warm (StdA XYZ) -> weight ~0; cool (D65 XYZ) -> weight ~1; mid (D50 XYZ) -> strictly between.
    let r_warm = prof.resolve_transform([1.0985, 1.0, 0.3558]).unwrap();
    let r_cool = prof.resolve_transform([0.95047, 1.0, 1.08883]).unwrap();
    let r_mid = prof.resolve_transform([0.96422, 1.0, 0.82521]).unwrap();
    assert!(
        r_warm.illuminant2_weight < 0.05,
        "{}",
        r_warm.illuminant2_weight
    );
    assert!(
        r_cool.illuminant2_weight > 0.95,
        "{}",
        r_cool.illuminant2_weight
    );
    assert!(
        r_mid.illuminant2_weight > 0.5 && r_mid.illuminant2_weight < 0.9,
        "{}",
        r_mid.illuminant2_weight
    );
    let neutral = r_cool.apply_pixel([0.5, 0.5, 0.5, 1.0]);
    for &c in &neutral[..3] {
        assert!((c - 0.5).abs() < 2e-3, "{neutral:?}");
    }

    // Cyclic hue wrap across 359 -> 1 deg in HsvLut.
    let mut wrap_entries = vec![[0.0, 1.0, 1.0]; 12];
    wrap_entries[1] = [15.0, 1.0, 1.0]; // hue bin 0 (0 deg), sat 1
    let wrap_lut = HsvLut {
        hue_divs: 6,
        sat_divs: 2,
        val_divs: 1,
        encoding: HsvLutEncoding::Linear,
        data: wrap_entries,
    };
    let near_359 = wrap_lut.apply_rgb([1.0, 0.0, 0.01]);
    let near_1 = wrap_lut.apply_rgb([1.0, 0.01, 0.0]);
    assert!(near_359[1] > 0.15 && near_1[1] > 0.15);

    // TOML and binary .dcp (0x4352) roundtrips.
    let toml_s = prof.to_toml_string().unwrap();
    let from_toml = DngCameraProfile::from_toml_str(&toml_s).unwrap();
    assert_eq!(from_toml.name, prof.name);
    assert_eq!(from_toml.calibration_illuminant2, Some(21));

    let dcp_bytes = prof.to_dcp_bytes().unwrap();
    assert_eq!(
        u16::from_le_bytes([dcp_bytes[2], dcp_bytes[3]]),
        DCP_TIFF_MAGIC
    );
    let from_bin = DngCameraProfile::from_dcp_bytes(&dcp_bytes, &budget).unwrap();
    assert_eq!(from_bin.name, prof.name);
    assert!(from_bin.hue_sat_map_1.is_some() && from_bin.hue_sat_map_2.is_some());
    assert!(from_bin.look_table.is_some());
    // DCP encodes matrices as DNG SRATIONAL with denominator 10_000 (<= 0.5e-4 rounding).
    assert!((from_bin.forward_matrix_1.unwrap()[0][0] - fm_d50[0][0]).abs() < 1e-4);

    // Malformed DCP inputs.
    let mut bad_magic = dcp_bytes.clone();
    bad_magic[2] = 42;
    bad_magic[3] = 0;
    assert!(DngCameraProfile::from_dcp_bytes(&bad_magic, &budget).is_err());
    assert!(DngCameraProfile::from_dcp_bytes(&dcp_bytes[..10], &budget).is_err());
    assert!(DngCameraProfile::from_toml_str("unknown_key = 1\n").is_err());
    assert!(
        HsvLut {
            hue_divs: 1,
            sat_divs: 2,
            val_divs: 1,
            encoding: HsvLutEncoding::Linear,
            data: vec![[f32::NAN, 1.0, 1.0]; 2],
        }
        .validate()
        .is_err()
    );
    assert!(
        HsvLut {
            hue_divs: 1,
            sat_divs: 2,
            val_divs: 1,
            encoding: HsvLutEncoding::Linear,
            data: vec![[0.0, -1.0, 1.0]; 2]
        }
        .validate()
        .is_err()
    );
    assert!(
        HsvLut {
            hue_divs: 1000,
            sat_divs: 1000,
            val_divs: 10,
            encoding: HsvLutEncoding::Linear,
            data: vec![]
        }
        .validate()
        .is_err()
    );
    let mut singular = prof.clone();
    singular.color_matrix_1 = [[0.0; 3]; 3];
    singular.color_matrix_2 = None;
    assert!(singular.resolve_transform([1.0, 1.0, 1.0]).is_err());
}

#[test]
fn lcp_vignette_distortion_tca_and_roundtrips() {
    let budget = ResourceBudget::default();
    let id = LensCorrectionProfile::default();
    assert!(id.is_identity());

    // Vignette-only exact inverse recovery of 1 - 0.3 * r^2 on a 9x9 image (half-diagonal 4.5*sqrt(2)).
    let (w, h) = (9u32, 9u32);
    let max_r = (4.5f64 * 4.5 + 4.5 * 4.5).sqrt();
    let mut px = Vec::with_capacity(81);
    for y in 0..h {
        for x in 0..w {
            let r2 =
                ((f64::from(x) - 4.0).powi(2) + (f64::from(y) - 4.0).powi(2)) / (max_r * max_r);
            let falloff = (1.0 - 0.3 * r2) as f32;
            px.push([0.5 * falloff, 0.5 * falloff, 0.5 * falloff, 0.625]);
        }
    }
    let vig_lcp = LensCorrectionProfile {
        name: Some("50mm f/1.4".to_owned()),
        vignette: [-0.3, 0.0, 0.0],
        ..LensCorrectionProfile::default()
    };
    vig_lcp.apply_rgba_f32(w, h, &mut px, &budget).unwrap();
    for p in &px {
        assert!((p[0] - 0.5).abs() < 1e-5, "{p:?}");
        assert_eq!(p[3].to_bits(), 0.625f32.to_bits());
    }

    // R/B TCA shifts R and B oppositely while keeping G fixed.
    let mut grad = Vec::with_capacity(81);
    for _y in 0..h {
        for x in 0..w {
            let v = (x as f32) / 8.0;
            grad.push([v, v, v, 1.0]);
        }
    }
    let tca_lcp = LensCorrectionProfile {
        name: Some("24mm".to_owned()),
        tca_red: TcaModel {
            scale: 1.1,
            radial: [0.0; 3],
        },
        tca_blue: TcaModel {
            scale: 0.9,
            radial: [0.0; 3],
        },
        ..LensCorrectionProfile::default()
    };
    tca_lcp.apply_rgba_f32(w, h, &mut grad, &budget).unwrap();
    let sample = grad[4 * 9 + 6]; // right of center
    assert!((sample[1] - 6.0 / 8.0).abs() < 1e-6);
    assert!(sample[0] > sample[1] && sample[2] < sample[1], "{sample:?}");

    // Extreme distortion clamps cleanly without NaN.
    let extreme = LensCorrectionProfile {
        radial_distortion: [1e6, -1e6, 1e6],
        tangential_distortion: [1e4, -1e4],
        ..LensCorrectionProfile::default()
    };
    extreme.apply_rgba_f32(w, h, &mut grad, &budget).unwrap();
    assert!(grad.iter().all(|p| p.iter().all(|v| v.is_finite())));

    // TOML + LLCP v1 binary roundtrip & malformed checks.
    let toml_s = tca_lcp.to_toml_string().unwrap();
    assert_eq!(
        LensCorrectionProfile::from_toml_str(&toml_s).unwrap(),
        tca_lcp
    );
    let bin = tca_lcp.to_bytes().unwrap();
    assert_eq!(LensCorrectionProfile::from_bytes(&bin).unwrap(), tca_lcp);
    let mut bad_bin = bin.clone();
    bad_bin[0] = b'X';
    assert!(LensCorrectionProfile::from_bytes(&bad_bin).is_err());
    let mut trail = bin.clone();
    trail.push(0);
    assert!(LensCorrectionProfile::from_bytes(&trail).is_err());
    assert!(
        LensCorrectionProfile {
            focal_scale: [0.0, 1.0],
            ..LensCorrectionProfile::default()
        }
        .validate()
        .is_err()
    );
    let tight = ResourceBudget {
        max_live_bytes: 64,
        ..ResourceBudget::default()
    };
    assert!(tca_lcp.apply_rgba_f32(w, h, &mut grad, &tight).is_err());
}

#[test]
fn smartraw_highlight_recovery_denoise_and_full_develop() {
    let budget = ResourceBudget::default();
    let wb = [2.0f32, 1.0, 1.5];

    // 1. Clipped green magenta cast [1.3, 1.0, 1.3] surrounded by neutral unclipped pixels.
    let mut base = vec![[0.6f32, 0.6, 0.6, 1.0]; 25];
    base[12] = [1.3, 1.0, 1.3, 0.5]; // G clipped at 1.0, R/B unclipped
    base[0] = [2.0, 1.0, 1.5, 1.0]; // all 3 clipped

    let mut cr = base.clone();
    recover_highlights_rgba_f32(
        5,
        5,
        &mut cr,
        wb,
        HighlightRecoveryParams {
            mode: HighlightRecoveryMode::ColorRatio,
            threshold: 0.99,
            strength: 1.0,
        },
    )
    .unwrap();
    assert!(
        (cr[12][1] - 1.3).abs() < 1e-4,
        "magenta cast not fixed: {:?}",
        cr[12]
    );
    assert_eq!(cr[12][3].to_bits(), 0.5f32.to_bits());
    assert_eq!(cr[0][0], cr[0][1]);
    assert_eq!(cr[0][1], cr[0][2]);
    assert_eq!(cr[24], [0.6, 0.6, 0.6, 1.0]); // unclipped bit-exact

    let mut clipped = base.clone();
    recover_highlights_rgba_f32(
        5,
        5,
        &mut clipped,
        wb,
        HighlightRecoveryParams {
            mode: HighlightRecoveryMode::Clip,
            threshold: 0.99,
            strength: 1.0,
        },
    )
    .unwrap();
    assert_eq!(clipped[12], [0.99, 0.99, 0.99, 0.5]);

    // Warm sunset neighbors: LCH smoothly attenuates chroma relative to ColorRatio.
    let mut warm = vec![[0.9f32, 0.5, 0.2, 1.0]; 25];
    warm[12] = [1.8, 1.0, 0.4, 1.0]; // G clipped
    let mut warm_cr = warm.clone();
    let mut warm_lch = warm;
    recover_highlights_rgba_f32(
        5,
        5,
        &mut warm_cr,
        wb,
        HighlightRecoveryParams {
            mode: HighlightRecoveryMode::ColorRatio,
            threshold: 0.99,
            strength: 1.0,
        },
    )
    .unwrap();
    recover_highlights_rgba_f32(
        5,
        5,
        &mut warm_lch,
        wb,
        HighlightRecoveryParams {
            mode: HighlightRecoveryMode::Lch,
            threshold: 0.99,
            strength: 1.0,
        },
    )
    .unwrap();
    let spread_cr = warm_cr[12][0] - warm_cr[12][2];
    let spread_lch = warm_lch[12][0] - warm_lch[12][2];
    assert!(
        spread_lch < spread_cr && spread_lch > 0.0,
        "{spread_lch} vs {spread_cr}"
    );

    // 2. CFA impulse removal (Bayer & X-Trans) + green equilibration + luma denoise.
    let mut cfa = vec![0.4f32; 12 * 12];
    cfa[6 * 12 + 6] = 0.99; // hot pixel
    cfa[4 * 12 + 4] = 0.01; // dead pixel
    denoise_cfa_plane(
        12,
        12,
        CfaPattern::Rggb,
        None,
        &mut cfa,
        RawDenoiseParams {
            impulse_threshold: 0.2,
            ..RawDenoiseParams::default()
        },
        &budget,
    )
    .unwrap();
    assert!((cfa[6 * 12 + 6] - 0.4).abs() < 1e-5);
    assert!((cfa[4 * 12 + 4] - 0.4).abs() < 1e-5);

    let mut xt = vec![0.4f32; 12 * 12];
    xt[6 * 12 + 6] = 0.99;
    denoise_cfa_plane(
        12,
        12,
        CfaPattern::XTrans6x6,
        Some(&XTransPattern::STANDARD),
        &mut xt,
        RawDenoiseParams {
            impulse_threshold: 0.2,
            ..RawDenoiseParams::default()
        },
        &budget,
    )
    .unwrap();
    assert!((xt[6 * 12 + 6] - 0.4).abs() < 1e-5);

    // Green equilibration reduces Gr/Gb imbalance.
    let mut ge = vec![0.5f32; 8 * 8];
    for y in 0..8 {
        for x in 0..8 {
            if (y & 1) == 0 && (x & 1) == 1 {
                ge[y * 8 + x] = 0.52;
            } else if (y & 1) == 1 && (x & 1) == 0 {
                ge[y * 8 + x] = 0.48;
            }
        }
    }
    denoise_cfa_plane(
        8,
        8,
        CfaPattern::Rggb,
        None,
        &mut ge,
        RawDenoiseParams {
            green_equilibration: 0.5,
            ..RawDenoiseParams::default()
        },
        &budget,
    )
    .unwrap();
    assert!((ge[2 * 8 + 3] - ge[3 * 8 + 2]).abs() < 0.01);

    // Luma denoise reduces same-channel noise variance.
    let mut noisy = Vec::with_capacity(16 * 16);
    for y in 0..16 {
        for x in 0..16 {
            let s = if ((x / 2) + (y / 2)) % 2 == 0 {
                0.03
            } else {
                -0.03
            };
            noisy.push(0.5 + s);
        }
    }
    denoise_cfa_plane(
        16,
        16,
        CfaPattern::Rggb,
        None,
        &mut noisy,
        RawDenoiseParams {
            luma_strength: 0.8,
            ..RawDenoiseParams::default()
        },
        &budget,
    )
    .unwrap();
    assert!((noisy[8 * 16 + 8] - 0.5).abs() < 0.02);

    // Chroma denoise reduces chroma noise while keeping exact Rec.709 luminance Y.
    let mut cpx = Vec::with_capacity(16 * 16);
    for y in 0..16 {
        for x in 0..16 {
            let d = if (x + y) % 2 == 0 { 0.06f32 } else { -0.06 };
            let r = 0.5 + d;
            let b = 0.5 - d;
            let g = (0.5 - 0.2126 * r - 0.0722 * b) / 0.7152;
            cpx.push([r, g, b, 1.0]);
        }
    }
    let y_before = luma709(cpx[8 * 16 + 8]);
    denoise_chroma_rgba_f32(16, 16, &mut cpx, 0.9, &budget).unwrap();
    let y_after = luma709(cpx[8 * 16 + 8]);
    assert!((y_after - y_before).abs() < 1e-5);
    assert!((cpx[8 * 16 + 8][0] - cpx[8 * 16 + 8][2]).abs() < 0.05);

    // 3. Full develop_raw with SmartRawOptions (Global + Local tone mapping).
    let mosaic = RawMosaicBuffer::new(
        16,
        16,
        CfaPattern::Rggb,
        BitDepth::new(12).unwrap(),
        (0..256).map(|i| 500 + ((i * 13) % 3500) as u16).collect(),
    )
    .unwrap();
    let mut params = DevelopParams {
        algorithm: DemosaicAlgorithm::Rcd,
        smart_raw: SmartRawOptions {
            highlight_recovery: HighlightRecoveryParams {
                mode: HighlightRecoveryMode::Lch,
                threshold: 0.95,
                strength: 1.0,
            },
            denoise: RawDenoiseParams {
                impulse_threshold: 0.25,
                green_equilibration: 0.05,
                luma_strength: 0.3,
                chroma_strength: 0.5,
                ..RawDenoiseParams::default()
            },
            tone_map: Some(RawToneMap::Local(LocalToneMapParams {
                global: ToneMapParams {
                    curve: ToneMapCurve::AgX,
                    exposure_ev: 0.5,
                    white_point: 4.0,
                    chroma_preserve: 0.75,
                },
                shadows: 0.3,
                highlights: -0.3,
                detail: 1.1,
                radius: 4,
                edge_eps: 0.04,
            })),
            ..SmartRawOptions::default()
        },
        ..DevelopParams::default()
    };
    let (spec, _, out) = develop_raw(&mosaic, &params, &budget).unwrap();
    assert_eq!((spec.width, spec.height), (16, 16));
    assert!(
        bytes_to_rgba(&out)
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)))
    );

    params.smart_raw.tone_map = Some(RawToneMap::Global(ToneMapParams::default()));
    let (_, _, out_g) = develop_raw(&mosaic, &params, &budget).unwrap();
    assert!(
        bytes_to_rgba(&out_g)
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)))
    );

    // Invalid SmartRawOptions rejected.
    params.smart_raw.denoise.chroma_strength = 1.5;
    assert!(develop_raw(&mosaic, &params, &budget).is_err());

    // Sanity check encode_dng_simple -> decode_dng leaves opcode_lists empty and camera_profile None.
    let dng = encode_dng_simple(&mosaic).unwrap();
    let dec = decode_dng(&dng, &budget).unwrap();
    assert!(dec.metadata.opcode_lists.is_empty());
    assert!(dec.metadata.camera_profile.is_none());
}

#[test]
fn wave2_hardening_opcodes_dcp_and_smartraw_regressions() {
    let budget = ResourceBudget::default();

    // 1. FixBadPixelsList O(R + W*H) 2D diff array: 100_000 overlapping near-full-frame rects
    // must match a single rect bit-for-bit and complete quickly without OOM/hang.
    let (w, h) = (256u32, 256u32);
    let mut base = vec![0.25f32; (w * h) as usize];
    for y in 0..h as usize {
        base[y * w as usize + (w as usize - 1)] = 0.75;
        base[y * w as usize + (w as usize - 2)] = 0.1;
    }
    let single_list = OpcodeList {
        entries: vec![entry(DngOpcode::FixBadPixelsList {
            bayer_phase: 1,
            points: vec![],
            rects: vec![[0, 0, h, w - 1]],
        })],
    };
    let burst_list = OpcodeList {
        entries: vec![entry(DngOpcode::FixBadPixelsList {
            bayer_phase: 1,
            points: vec![],
            rects: vec![[0, 0, h, w - 1]; 100_000],
        })],
    };
    let mut img_single = OpcodeImage::new(w, h, 1, base.clone()).unwrap();
    let mut img_burst = OpcodeImage::new(w, h, 1, base.clone()).unwrap();
    apply_opcode_list(
        &mut img_single,
        &single_list,
        OpcodePolicy::default(),
        &budget,
    )
    .unwrap();
    let t0 = std::time::Instant::now();
    apply_opcode_list(
        &mut img_burst,
        &burst_list,
        OpcodePolicy::default(),
        &budget,
    )
    .unwrap();
    let elapsed = t0.elapsed();
    assert_eq!(img_burst.data, img_single.data);
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "100k overlapping rects took {elapsed:?}"
    );
    // Diff-array path must also reject inverted rects and enforce max_live_bytes (img + mask + diff = 9 B/px).
    let tight_diff = ResourceBudget {
        max_live_bytes: u64::from(w) * u64::from(h) * 6,
        ..ResourceBudget::default()
    };
    let mut img_tight = OpcodeImage::new(w, h, 1, base).unwrap();
    assert!(matches!(
        apply_opcode_list(
            &mut img_tight,
            &burst_list,
            OpcodePolicy::default(),
            &tight_diff
        ),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let mut mixed_rects = vec![[2, 2, 10, 10]; 8];
    mixed_rects.push([0, 0, 16, 16]);
    mixed_rects.push([5, 5, 5, 8]); // empty rect after full-frame rect must still fail
    let bad_rect_list = OpcodeList {
        entries: vec![entry(DngOpcode::FixBadPixelsList {
            bayer_phase: 0,
            points: vec![],
            rects: mixed_rects,
        })],
    };
    let mut img_bad = OpcodeImage::new(16, 16, 1, vec![0.5; 256]).unwrap();
    assert!(
        apply_opcode_list(
            &mut img_bad,
            &bad_rect_list,
            OpcodePolicy::default(),
            &budget
        )
        .is_err()
    );
    // Multi-rect non-trivial overlap parity (diff array vs single-pass union).
    let overlap_rects = vec![[1, 1, 6, 6], [4, 4, 12, 12], [2, 8, 9, 15], [10, 0, 16, 5]];
    let mut repeated_rects = Vec::new();
    for _ in 0..10 {
        repeated_rects.extend_from_slice(&overlap_rects);
    }
    let seed16: Vec<f32> = (0..256).map(|i| (i as f32) / 255.0).collect();
    let mut img_a = OpcodeImage::new(16, 16, 1, seed16.clone()).unwrap();
    let mut img_b = OpcodeImage::new(16, 16, 1, seed16).unwrap();
    apply_opcode_list(
        &mut img_a,
        &OpcodeList {
            entries: vec![entry(DngOpcode::FixBadPixelsList {
                bayer_phase: 2,
                points: vec![[14, 14]],
                rects: overlap_rects,
            })],
        },
        OpcodePolicy::default(),
        &budget,
    )
    .unwrap();
    apply_opcode_list(
        &mut img_b,
        &OpcodeList {
            entries: vec![entry(DngOpcode::FixBadPixelsList {
                bayer_phase: 2,
                points: vec![[14, 14]],
                rects: repeated_rects,
            })],
        },
        OpcodePolicy::default(),
        &budget,
    )
    .unwrap();
    assert_eq!(img_a.data, img_b.data);

    // 2. Sub-allocation max_live_bytes subtraction in apply_opcode_list_rgba_f32 (40 B/px)
    // and apply_opcode_list_raw_u16 (10 B/px).
    let warp_list = OpcodeList {
        entries: vec![entry(DngOpcode::WarpRectilinear {
            coeffs: vec![[1.0, 0.05, 0.0, 0.0, 0.0, 0.0]],
            cx: 0.5,
            cy: 0.5,
        })],
    };
    let (sw, sh) = (16u32, 16u32);
    let spx = u64::from(sw) * u64::from(sh);
    let mut rgba = vec![[0.2, 0.4, 0.6, 1.0]; spx as usize];
    let err_rgba = apply_opcode_list_rgba_f32(
        sw,
        sh,
        &mut rgba,
        &warp_list,
        OpcodePolicy::default(),
        &ResourceBudget {
            max_live_bytes: 30 * spx,
            ..ResourceBudget::default()
        },
    )
    .expect_err("30 B/px must reject 40 B/px live RGBA+RGB+warp scratch");
    assert!(matches!(
        err_rgba,
        ImgError::BudgetExceeded {
            kind: libimg_core::BudgetKind::LiveBytes,
            ..
        }
    ));
    apply_opcode_list_rgba_f32(
        sw,
        sh,
        &mut rgba,
        &warp_list,
        OpcodePolicy::default(),
        &ResourceBudget {
            max_live_bytes: 40 * spx,
            ..ResourceBudget::default()
        },
    )
    .unwrap();

    let mut raw16 = vec![1000u16; spx as usize];
    let err_raw = apply_opcode_list_raw_u16(
        sw,
        sh,
        65535,
        &mut raw16,
        &warp_list,
        OpcodePolicy::default(),
        &ResourceBudget {
            max_live_bytes: 9 * spx,
            ..ResourceBudget::default()
        },
    )
    .expect_err("9 B/px must reject 10 B/px live u16+f32+warp scratch");
    assert!(matches!(
        err_raw,
        ImgError::BudgetExceeded {
            kind: libimg_core::BudgetKind::LiveBytes,
            ..
        }
    ));
    apply_opcode_list_raw_u16(
        sw,
        sh,
        65535,
        &mut raw16,
        &warp_list,
        OpcodePolicy::default(),
        &ResourceBudget {
            max_live_bytes: 10 * spx,
            ..ResourceBudget::default()
        },
    )
    .unwrap();

    // 3. read_and_parse_opcode_tag enforces max_chunk_bytes and pre-alloc check_bytes_read.
    let big_gm = OpcodeList {
        entries: vec![entry(DngOpcode::GainMap(GainMapOpcode {
            area: full_area(8, 8, 1),
            map_points_v: 16,
            map_points_h: 16,
            map_spacing_v: 1.0 / 15.0,
            map_spacing_h: 1.0 / 15.0,
            map_origin_v: 0.0,
            map_origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.0; 256], // 1024 B of gains + header > 1 KiB
        }))],
    };
    let op_bytes = encode_opcode_list(&big_gm).unwrap();
    assert!(op_bytes.len() > 1024 && op_bytes.len() < 4096);
    let dng_with_op = build_custom_dng(
        8,
        8,
        &[500u16; 64],
        &[(51009, 7, op_bytes.len() as u32, op_bytes)],
    );
    let chunk_err = decode_dng(
        &dng_with_op,
        &ResourceBudget {
            max_chunk_bytes: 512,
            max_metadata_bytes: 4096,
            ..ResourceBudget::default()
        },
    )
    .expect_err("OpcodeList > max_chunk_bytes must fail");
    assert!(matches!(
        chunk_err,
        ImgError::BudgetExceeded {
            kind: libimg_core::BudgetKind::ChunkBytes,
            ..
        }
    ));
    let read_err = decode_dng(
        &dng_with_op,
        &ResourceBudget {
            max_bytes_read: 512,
            max_metadata_bytes: 4096,
            ..ResourceBudget::default()
        },
    )
    .expect_err("OpcodeList > max_bytes_read must fail");
    assert!(matches!(
        read_err,
        ImgError::BudgetExceeded {
            kind: libimg_core::BudgetKind::BytesRead,
            ..
        }
    ));

    // 4. is_identity_for rejects malformed directly-constructed ASTs (P3-2).
    let invalid_ids = [
        DngOpcode::WarpRectilinear {
            coeffs: vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            cx: 1.5,
            cy: 0.5,
        },
        DngOpcode::FixVignetteRadial {
            coeffs: [0.0; 5],
            cx: 0.5,
            cy: f64::NAN,
        },
        DngOpcode::FixBadPixelsList {
            bayer_phase: 4,
            points: vec![],
            rects: vec![],
        },
        DngOpcode::GainMap(GainMapOpcode {
            area: full_area(8, 8, 1),
            map_points_v: 2,
            map_points_h: 2,
            map_spacing_v: 0.0,
            map_spacing_h: 1.0,
            map_origin_v: 0.0,
            map_origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.0; 4],
        }),
        DngOpcode::GainMap(GainMapOpcode {
            area: full_area(8, 8, 1),
            map_points_v: 2,
            map_points_h: 2,
            map_spacing_v: 1.0,
            map_spacing_h: 1.0,
            map_origin_v: f64::INFINITY,
            map_origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.0; 4],
        }),
        DngOpcode::GainMap(GainMapOpcode {
            area: full_area(8, 8, 1),
            map_points_v: 2,
            map_points_h: 2,
            map_spacing_v: 1.0,
            map_spacing_h: 1.0,
            map_origin_v: 0.0,
            map_origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.0; 3],
        }),
        DngOpcode::DeltaPerRow {
            area: full_area(8, 6, 1),
            deltas: vec![0.0; 5],
        },
        DngOpcode::DeltaPerColumn {
            area: full_area(8, 6, 1),
            deltas: vec![0.0; 6],
        },
        DngOpcode::ScalePerRow {
            area: full_area(8, 6, 1),
            scales: vec![1.0; 8],
        },
        DngOpcode::ScalePerColumn {
            area: full_area(8, 6, 1),
            scales: vec![1.0; 7],
        },
    ];
    for op in invalid_ids {
        assert!(!op.is_identity_for(8, 8, 1), "must reject {op:?}");
        let mut img = OpcodeImage::new(8, 8, 1, vec![0.5; 64]).unwrap();
        assert!(
            apply_opcode_list(
                &mut img,
                &OpcodeList {
                    entries: vec![entry(op.clone())],
                },
                OpcodePolicy::default(),
                &budget,
            )
            .is_err(),
            "apply must reject {op:?}"
        );
    }

    // 5. denoise_cfa_plane(..., XTrans6x6, None) defaults to XTransPattern::STANDARD.
    let (xw, xh) = (12u32, 12u32);
    let mut xt_plane = Vec::with_capacity((xw * xh) as usize);
    for y in 0..xh {
        for x in 0..xw {
            let ch = XTransPattern::STANDARD.channel_at(x, y).rgb_index();
            xt_plane.push([0.9, 0.2, 0.5][ch]);
        }
    }
    let mut xt_none = xt_plane.clone();
    let mut xt_std = xt_plane.clone();
    let dn = RawDenoiseParams {
        impulse_threshold: 0.1,
        luma_strength: 0.8,
        ..RawDenoiseParams::default()
    };
    denoise_cfa_plane(
        xw,
        xh,
        CfaPattern::XTrans6x6,
        None,
        &mut xt_none,
        dn,
        &budget,
    )
    .unwrap();
    denoise_cfa_plane(
        xw,
        xh,
        CfaPattern::XTrans6x6,
        Some(&XTransPattern::STANDARD),
        &mut xt_std,
        dn,
        &budget,
    )
    .unwrap();
    assert_eq!(xt_none, xt_std);
    // Constant per-channel X-Trans plane stays uncorrupted (not collapsed to green 0.2).
    for (a, b) in xt_none.iter().zip(&xt_plane) {
        assert!((a - b).abs() < 1e-6, "got {a}, expected {b}");
    }

    // 6. HsvLutEncoding::Srgb is continuous across v = 1.0 for vs != 1.0.
    for vs in [0.0f32, 0.5, 0.8, 1.0, 1.2] {
        let lut = HsvLut {
            hue_divs: 1,
            sat_divs: 2,
            val_divs: 1,
            encoding: HsvLutEncoding::Srgb,
            data: vec![[0.0, 1.0, vs]; 2],
        };
        let at_one = lut.apply_rgb([1.0, 0.5, 0.5]);
        let above = lut.apply_rgb([1.0001, 0.50005, 0.50005]);
        for c in 0..3 {
            assert!(
                (above[c] - at_one[c]).abs() < 5e-4,
                "vs={vs} c={c}: at_one={at_one:?} above={above:?}"
            );
        }
        let above_same_gb = lut.apply_rgb([1.0001, 0.5, 0.5]);
        assert!(
            (above_same_gb[0] - at_one[0]).abs() < 5e-4,
            "vs={vs}: at_one={at_one:?} above_same_gb={above_same_gb:?}"
        );
    }

    // 7. HighlightRecoveryMode::Clip +Inf stays finite (no Inf * 0.0 = NaN), and
    // ColorRatio/Lch post-blend stays >= clip[c] on clipped channels (P3-3).
    for strength in [0.5f32, 1.0] {
        let mut px = [[f32::INFINITY, 0.5, f32::NAN, 1.0]];
        recover_highlights_rgba_f32(
            1,
            1,
            &mut px,
            [2.0, 1.0, 1.5],
            HighlightRecoveryParams {
                mode: HighlightRecoveryMode::Clip,
                threshold: 0.98,
                strength,
            },
        )
        .unwrap();
        assert!(px[0].iter().all(|v| v.is_finite()), "got {:?}", px[0]);
        assert_eq!(px[0][0], 0.98);
    }
    let clip_thr = 0.98f32;
    let wb = [2.0f32, 1.0, 1.5];
    for mode in [
        HighlightRecoveryMode::ColorRatio,
        HighlightRecoveryMode::Lch,
    ] {
        for strength in [0.1f32, 0.3, 0.7, 0.9, 1.0] {
            let mut px = [[0.5, clip_thr, 0.5, 1.0]];
            recover_highlights_rgba_f32(
                1,
                1,
                &mut px,
                wb,
                HighlightRecoveryParams {
                    mode,
                    threshold: clip_thr,
                    strength,
                },
            )
            .unwrap();
            assert!(
                px[0][1] >= wb[1] * clip_thr,
                "mode={mode:?} s={strength}: {} < {}",
                px[0][1],
                wb[1] * clip_thr
            );
        }
    }
}

#[test]
fn smartraw_default_serde_wire_compat_and_presets_bayer_xtrans() {
    use libimg_raw::{SmartRawPreset, develop_raw_pixels};

    // Default DevelopParams omits `smart_raw`; default RawDenoiseParams omits new additive fields.
    let def_params = DevelopParams::default();
    assert!(def_params.smart_raw.is_default());
    assert!(def_params.smart_raw.is_isp_noop());
    let params_toml = toml::to_string(&def_params).unwrap();
    assert!(!params_toml.contains("smart_raw"), "{params_toml}");
    assert_eq!(
        toml::from_str::<DevelopParams>(&params_toml).unwrap(),
        def_params
    );

    let def_sr = SmartRawOptions::default();
    let sr_toml = toml::to_string(&def_sr).unwrap();
    for field in ["detail_preserve", "chroma_balance", "post_luma_strength"] {
        assert!(
            !sr_toml.contains(field),
            "default emitted {field}: {sr_toml}"
        );
    }
    assert_eq!(toml::from_str::<SmartRawOptions>(&sr_toml).unwrap(), def_sr);

    // All 5 presets round-trip IDs, validate, and zero green_equilibration on X-Trans.
    for preset in SmartRawPreset::ALL {
        assert_eq!(SmartRawPreset::from_id(preset.as_str()), Some(preset));
        let bayer_opts = preset.options_for_cfa(CfaPattern::Rggb);
        bayer_opts.validate().unwrap();
        assert_eq!(bayer_opts, SmartRawOptions::from_preset(preset));
        let xt_opts = SmartRawOptions::from_preset_for_cfa(preset, CfaPattern::XTrans6x6);
        xt_opts.validate().unwrap();
        assert_eq!(xt_opts.denoise.green_equilibration, 0.0);
        let round =
            toml::from_str::<SmartRawOptions>(&toml::to_string(&bayer_opts).unwrap()).unwrap();
        assert_eq!(round, bayer_opts);
    }
    assert_eq!(SmartRawPreset::from_id("nope"), None);

    // End-to-end finite [0, 1] output on tiny and multi-tile Bayer + X-Trans mosaics.
    let budget = ResourceBudget::default();
    for &(w, h) in &[(1u32, 1u32), (2, 2), (3, 3), (18, 18)] {
        let samples: Vec<u16> = (0..(w * h))
            .map(|i| ((i.wrapping_mul(131) + 17) % 16_384) as u16)
            .collect();
        for (pat, algo) in [
            (CfaPattern::Rggb, DemosaicAlgorithm::MalvarHeCutler),
            (CfaPattern::XTrans6x6, DemosaicAlgorithm::XTransBilinear),
            (CfaPattern::XTrans6x6, DemosaicAlgorithm::XTransDirectional),
        ] {
            let mosaic =
                RawMosaicBuffer::new(w, h, pat, BitDepth::new(14).unwrap(), samples.clone())
                    .unwrap();
            for preset in SmartRawPreset::ALL {
                let mut p = DevelopParams::from_mosaic(&mosaic).with_smart_raw_preset(preset);
                p.algorithm = algo;
                p.smart_raw = preset.options_for_cfa(pat);
                let out = develop_raw_pixels(&mosaic, &p, &budget).unwrap();
                assert_eq!(out.len(), (w * h) as usize);
                for px in &out {
                    assert_eq!(px[3], 1.0);
                    assert!(
                        px[..3]
                            .iter()
                            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                        "{preset:?} {pat:?} {w}x{h}: {px:?}"
                    );
                }
            }
        }
    }

    // Behavioral calibration: FlatLog lifts dark shadows; HighlightSafe softens bright highlights;
    // HighIsoFilmic lowers variance on a noisy flat mosaic relative to Neutral.
    let dark = RawMosaicBuffer::new(
        12,
        12,
        CfaPattern::Rggb,
        BitDepth::new(14).unwrap(),
        vec![300u16; 144],
    )
    .unwrap();
    let p_neu = DevelopParams::from_mosaic(&dark).with_smart_raw_preset(SmartRawPreset::Neutral);
    let p_flat = DevelopParams::from_mosaic(&dark).with_smart_raw_preset(SmartRawPreset::FlatLog);
    let d_neu = develop_raw_pixels(&dark, &p_neu, &budget).unwrap();
    let d_flat = develop_raw_pixels(&dark, &p_flat, &budget).unwrap();
    assert!(
        d_flat[78][1] > d_neu[78][1],
        "flat={} neu={}",
        d_flat[78][1],
        d_neu[78][1]
    );

    let bright = RawMosaicBuffer::new(
        12,
        12,
        CfaPattern::Rggb,
        BitDepth::new(14).unwrap(),
        vec![16_000u16; 144],
    )
    .unwrap();
    let p_hi =
        DevelopParams::from_mosaic(&bright).with_smart_raw_preset(SmartRawPreset::HighlightSafe);
    let b_neu = develop_raw_pixels(&bright, &p_neu, &budget).unwrap();
    let b_hi = develop_raw_pixels(&bright, &p_hi, &budget).unwrap();
    assert!(
        b_hi[78][1] < b_neu[78][1],
        "hi={} neu={}",
        b_hi[78][1],
        b_neu[78][1]
    );

    let noisy_samples: Vec<u16> = (0..18u32 * 18)
        .map(|i| {
            let jitter = ((i.wrapping_mul(73) % 11) as i32 - 5) * 90;
            (4000 + jitter) as u16
        })
        .collect();
    let noisy = RawMosaicBuffer::new(
        18,
        18,
        CfaPattern::Rggb,
        BitDepth::new(14).unwrap(),
        noisy_samples,
    )
    .unwrap();
    let var_of = |pxs: &[[f32; 4]]| -> f64 {
        let m = pxs.iter().map(|p| f64::from(p[1])).sum::<f64>() / (pxs.len() as f64);
        pxs.iter()
            .map(|p| (f64::from(p[1]) - m).powi(2))
            .sum::<f64>()
            / (pxs.len() as f64)
    };
    let n_neu = develop_raw_pixels(
        &noisy,
        &DevelopParams::from_mosaic(&noisy).with_smart_raw_preset(SmartRawPreset::Neutral),
        &budget,
    )
    .unwrap();
    let n_iso = develop_raw_pixels(
        &noisy,
        &DevelopParams::from_mosaic(&noisy).with_smart_raw_preset(SmartRawPreset::HighIsoFilmic),
        &budget,
    )
    .unwrap();
    assert!(
        var_of(&n_iso) < var_of(&n_neu),
        "iso={} neu={}",
        var_of(&n_iso),
        var_of(&n_neu)
    );
}

#[test]
fn raw_denoise_rgba_and_normalize_edge_cases_and_budget() {
    use libimg_raw::{denoise_rgba_f32, normalize_mosaic_f32};

    let budget = ResourceBudget::default();
    let (w, h) = (8u32, 8u32);
    let mut base = Vec::with_capacity(64);
    for y in 0..h {
        for x in 0..w {
            let side = if x < 4 { 0.2f32 } else { 0.32f32 };
            let sign = if (x + y) % 2 == 0 { 1.0f32 } else { -1.0f32 };
            base.push([side + 0.05 * sign, side, side + 0.05 * sign, 0.625]);
        }
    }

    // Zero-strength is bit-exact identity.
    let mut id = base.clone();
    denoise_rgba_f32(w, h, &mut id, RawDenoiseParams::default(), &budget).unwrap();
    assert_eq!(id, base);

    // detail_preserve retains a sharper step edge.
    let mut low_d = base.clone();
    let mut hi_d = base.clone();
    denoise_rgba_f32(
        w,
        h,
        &mut low_d,
        RawDenoiseParams {
            post_luma_strength: 0.9,
            detail_preserve: 0.0,
            ..RawDenoiseParams::default()
        },
        &budget,
    )
    .unwrap();
    denoise_rgba_f32(
        w,
        h,
        &mut hi_d,
        RawDenoiseParams {
            post_luma_strength: 0.9,
            detail_preserve: 0.9,
            ..RawDenoiseParams::default()
        },
        &budget,
    )
    .unwrap();
    let edge_low = (low_d[4 * 8 + 4][1] - low_d[4 * 8 + 3][1]).abs();
    let edge_hi = (hi_d[4 * 8 + 4][1] - hi_d[4 * 8 + 3][1]).abs();
    assert!(edge_hi > edge_low, "edge_hi={edge_hi} edge_low={edge_low}");

    // chroma_balance +1 smooths Cb more than Cr; -1 smooths Cr more than Cb.
    let mut flat_c = Vec::with_capacity(64);
    for y in 0..h {
        for x in 0..w {
            let s = if (x + y) % 2 == 0 { 0.06f32 } else { -0.06f32 };
            flat_c.push([0.4 + s, 0.4, 0.4 + s, 1.0]);
        }
    }
    let mut pos = flat_c.clone();
    let mut neg = flat_c.clone();
    denoise_rgba_f32(
        w,
        h,
        &mut pos,
        RawDenoiseParams {
            chroma_strength: 0.6,
            chroma_balance: 1.0,
            ..RawDenoiseParams::default()
        },
        &budget,
    )
    .unwrap();
    denoise_rgba_f32(
        w,
        h,
        &mut neg,
        RawDenoiseParams {
            chroma_strength: 0.6,
            chroma_balance: -1.0,
            ..RawDenoiseParams::default()
        },
        &budget,
    )
    .unwrap();
    let cb_diff = |p: [f32; 4]| (p[2] - p[1]).abs();
    let cr_diff = |p: [f32; 4]| (p[0] - p[1]).abs();
    assert!(cb_diff(pos[27]) < cb_diff(neg[27]));
    assert!(cr_diff(neg[27]) < cr_diff(pos[27]));

    // Adversarial NaN/Inf/negative + 1x1 + alpha preserved.
    let strong = RawDenoiseParams {
        impulse_threshold: 0.2,
        green_equilibration: 0.05,
        luma_strength: 0.5,
        chroma_strength: 0.5,
        post_luma_strength: 0.5,
        detail_preserve: 0.4,
        chroma_balance: 0.2,
    };
    let mut adv = vec![
        [f32::NAN, 0.2, 0.3, 0.3],
        [0.4, f32::INFINITY, -0.5, 0.7],
        [-0.2, 0.1, f32::NEG_INFINITY, 0.9],
        [0.5, 0.4, 0.3, 0.1],
    ];
    let alphas: Vec<u32> = adv.iter().map(|p| p[3].to_bits()).collect();
    denoise_rgba_f32(2, 2, &mut adv, strong, &budget).unwrap();
    for (px, a) in adv.iter().zip(alphas) {
        assert_eq!(px[3].to_bits(), a);
        assert!(px[..3].iter().all(|v| v.is_finite()), "got {px:?}");
    }
    let mut one = [[0.25, -0.1, 0.5, 0.5]];
    denoise_rgba_f32(1, 1, &mut one, strong, &budget).unwrap();
    assert!(one[0].iter().all(|v| v.is_finite()));

    let mut cfa_adv = vec![
        f32::NAN,
        0.3,
        f32::INFINITY,
        -0.2,
        0.4,
        0.5,
        0.2,
        f32::NEG_INFINITY,
        0.3,
    ];
    denoise_cfa_plane(3, 3, CfaPattern::Rggb, None, &mut cfa_adv, strong, &budget).unwrap();
    assert!(cfa_adv.iter().all(|v| v.is_finite()), "got {cfa_adv:?}");

    // Invalid params & tight budget.
    for bad in [
        RawDenoiseParams {
            detail_preserve: 1.1,
            ..RawDenoiseParams::default()
        },
        RawDenoiseParams {
            post_luma_strength: f32::NAN,
            ..RawDenoiseParams::default()
        },
        RawDenoiseParams {
            chroma_balance: -1.5,
            ..RawDenoiseParams::default()
        },
        RawDenoiseParams {
            chroma_balance: 1.5,
            ..RawDenoiseParams::default()
        },
    ] {
        assert!(bad.validate().is_err());
    }
    let tight = ResourceBudget {
        max_live_bytes: 32,
        max_total_bytes: 32,
        ..budget
    };
    let mut tmp = base.clone();
    assert!(matches!(
        denoise_rgba_f32(w, h, &mut tmp, strong, &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));

    let mosaic = RawMosaicBuffer::new(
        4,
        4,
        CfaPattern::Rggb,
        BitDepth::new(12).unwrap(),
        vec![1024u16; 16],
    )
    .unwrap();
    let mut p = DevelopParams::from_mosaic(&mosaic);
    p.black_level = [256.0; 4];
    p.white_level = [1280.0; 4];
    let norm = normalize_mosaic_f32(&mosaic, &p, &budget).unwrap();
    assert!(norm.iter().all(|&v| (v - 0.75).abs() < 1e-7));
    assert!(matches!(
        normalize_mosaic_f32(&mosaic, &p, &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

#[test]
fn smartraw_m20_serde_compact_defaults_and_roundtrip() {
    use libimg_raw::{DefringeParams, HotPixelParams};

    let def = SmartRawOptions::default();
    let encoded = toml::to_string(&def).expect("serialize default SmartRawOptions");
    assert!(
        !encoded.contains("hot_pixel"),
        "default hot_pixel must be skipped: {encoded}"
    );
    assert!(
        !encoded.contains("defringe"),
        "default defringe must be skipped: {encoded}"
    );
    let back: SmartRawOptions = toml::from_str(&encoded).expect("deserialize default");
    assert_eq!(back, def);
    let empty: SmartRawOptions = toml::from_str("").expect("deserialize empty legacy TOML");
    assert_eq!(empty, def);

    for algo in [
        DemosaicAlgorithm::Amaze,
        DemosaicAlgorithm::DualRcdAmaze,
        DemosaicAlgorithm::XTransMarkesteijn,
    ] {
        let mut dp = DevelopParams {
            algorithm: algo,
            ..DevelopParams::default()
        };
        dp.smart_raw.highlight_recovery = HighlightRecoveryParams {
            mode: HighlightRecoveryMode::Guided,
            threshold: 0.95,
            strength: 0.85,
        };
        dp.smart_raw.hot_pixel = HotPixelParams {
            threshold: 0.15,
            strength: 0.9,
            suppress_dead: true,
        };
        dp.smart_raw.defringe = DefringeParams {
            strength: 0.7,
            edge_threshold: 0.12,
            lateral_ca_red: 0.002,
            lateral_ca_blue: -0.002,
            auto_lateral_ca: false,
        };
        let s = toml::to_string(&dp).expect("serialize DevelopParams");
        let rt: DevelopParams = toml::from_str(&s).expect("roundtrip DevelopParams");
        assert_eq!(rt, dp);
    }
}
