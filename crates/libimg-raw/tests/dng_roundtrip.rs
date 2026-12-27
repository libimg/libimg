use libimg_core::{BitDepth, BudgetKind, CfaPattern, ImgError, ResourceBudget};
use libimg_io::{MeteredSource, SliceSource};
use libimg_raw::{
    DngCompression, DngEndianness, DngMetadata, DngWriteOptions, RawMosaicBuffer, decode_dng,
    decode_dng_roi_source, encode_dng, looks_like_dng, preflight_dng_source,
};

fn synth_mosaic(w: u32, h: u32, pattern: CfaPattern, bits: u8) -> RawMosaicBuffer {
    let max_val = (1u32 << bits) - 1;
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = ((x * 73 + y * 139 + ((x ^ y) * 17)) % (max_val + 1)) as u16;
            samples.push(v);
        }
    }
    RawMosaicBuffer::new(w, h, pattern, BitDepth::new(bits).unwrap(), samples).unwrap()
}

fn synth_meta(w: u32, h: u32, pattern: CfaPattern, bits: u8) -> DngMetadata {
    let max_v = ((1u32 << bits) - 1) as f32;
    DngMetadata {
        dng_version: [1, 4, 0, 0],
        dng_backward_version: [1, 4, 0, 0],
        make: Some("SyntheticCam".to_owned()),
        model: Some("TestBody".to_owned()),
        unique_camera_model: Some("SyntheticCam TestBody".to_owned()),
        width: w,
        height: h,
        active_area: Some([0, 0, h, w]),
        cfa_pattern: pattern,
        bit_depth: BitDepth::new(bits).unwrap(),
        compression: DngCompression::Uncompressed,
        predictor: 1,
        is_tiled: false,
        tile_width: None,
        tile_height: None,
        rows_per_strip: None,
        black_level: Some([16.0; 4]),
        white_level: Some([max_v; 4]),
        as_shot_neutral: Some([0.5, 1.0, 0.7]),
        calibration_illuminant1: Some(21),
        color_matrix_1: Some([[1.5, -0.3, -0.1], [-0.2, 1.2, 0.0], [0.05, -0.25, 1.3]]),
        camera_profile: None,
        opcode_lists: libimg_raw::DngOpcodeLists::default(),
        endianness: DngEndianness::Little,
        has_subifds: false,
        is_bigtiff: false,
    }
}

#[test]
fn dng_uncompressed_le_be_all_cfa_and_depths() {
    let budget = ResourceBudget::default();
    for endianness in [DngEndianness::Little, DngEndianness::Big] {
        for pattern in [
            CfaPattern::Rggb,
            CfaPattern::Bggr,
            CfaPattern::Grbg,
            CfaPattern::Gbrg,
        ] {
            for bits in [8u8, 12, 14, 16] {
                let mosaic = synth_mosaic(22, 18, pattern, bits);
                let meta = synth_meta(22, 18, pattern, bits);
                let opts = DngWriteOptions {
                    endianness,
                    compression: DngCompression::Uncompressed,
                    rows_per_strip: Some(6),
                    ..DngWriteOptions::default()
                };
                let bytes = encode_dng(&mosaic, &meta, &opts).unwrap();
                assert!(looks_like_dng(&bytes));
                let decoded = decode_dng(&bytes, &budget).unwrap();
                assert_eq!(decoded.mosaic.samples, mosaic.samples);
                assert_eq!(decoded.metadata.cfa_pattern, pattern);
                assert_eq!(decoded.metadata.bit_depth.bits(), bits);
                assert_eq!(decoded.metadata.endianness, endianness);
                assert_eq!(decoded.metadata.make.as_deref(), Some("SyntheticCam"));
                assert_eq!(decoded.metadata.as_shot_neutral, Some([0.5, 1.0, 0.7]));
            }
        }
    }
}

#[test]
fn dng_tiled_deflate_and_subifds_roundtrip() {
    let budget = ResourceBudget::default();
    let mosaic = synth_mosaic(29, 23, CfaPattern::Grbg, 14);
    let meta = synth_meta(29, 23, CfaPattern::Grbg, 14);

    for predictor in [1u16, 2] {
        let opts = DngWriteOptions {
            endianness: DngEndianness::Little,
            compression: DngCompression::Deflate,
            tiff_predictor: predictor,
            tile_size: Some((16, 16)),
            emit_subifd_preview: true,
            dng_version: [1, 7, 1, 0],
            ..DngWriteOptions::default()
        };
        let bytes = encode_dng(&mosaic, &meta, &opts).unwrap();
        assert!(looks_like_dng(&bytes));
        let decoded = decode_dng(&bytes, &budget).unwrap();
        assert_eq!(decoded.mosaic.samples, mosaic.samples);
        assert!(decoded.metadata.has_subifds);
        assert!(decoded.metadata.is_tiled);
        assert_eq!(decoded.metadata.tile_width, Some(16));
        assert_eq!(decoded.metadata.tile_height, Some(16));
        assert_eq!(decoded.metadata.dng_version, [1, 7, 1, 0]);
        assert_eq!(decoded.metadata.predictor, predictor);
    }
}

#[test]
fn dng_ljpeg_predictors_two_component_pt_and_dri_roundtrip() {
    let budget = ResourceBudget::default();
    let mosaic14 = synth_mosaic(32, 24, CfaPattern::Rggb, 14);
    let meta14 = synth_meta(32, 24, CfaPattern::Rggb, 14);

    // 1-component and 2-component across all predictors 1..=7
    for two_comp in [false, true] {
        for pred in 1..=7u8 {
            let opts = DngWriteOptions {
                compression: DngCompression::LosslessJpeg,
                ljpeg_predictor: pred,
                ljpeg_two_component: two_comp,
                ljpeg_restart_interval: if pred == 4 { 8 } else { 0 },
                tile_size: Some((16, 12)),
                ..DngWriteOptions::default()
            };
            let bytes = encode_dng(&mosaic14, &meta14, &opts).unwrap();
            let decoded = decode_dng(&bytes, &budget).unwrap();
            assert_eq!(
                decoded.mosaic.samples, mosaic14.samples,
                "LJPEG mismatch two_comp={two_comp} pred={pred}"
            );
        }
    }

    // Point transform Pt > 0 shifts least-significant bits symmetrically.
    let mosaic12 = synth_mosaic(24, 16, CfaPattern::Bggr, 12);
    let meta12 = synth_meta(24, 16, CfaPattern::Bggr, 12);
    let opts_pt = DngWriteOptions {
        compression: DngCompression::LosslessJpeg,
        ljpeg_predictor: 1,
        ljpeg_point_transform: 2,
        ..DngWriteOptions::default()
    };
    let bytes_pt = encode_dng(&mosaic12, &meta12, &opts_pt).unwrap();
    let decoded_pt = decode_dng(&bytes_pt, &budget).unwrap();
    for (got, orig) in decoded_pt.mosaic.samples.iter().zip(&mosaic12.samples) {
        assert_eq!(*got, (orig >> 2) << 2);
    }
}

#[test]
fn dng_bytesource_roi_reads_only_intersecting_tiles() {
    let budget = ResourceBudget::default();
    let mosaic = synth_mosaic(128, 128, CfaPattern::Rggb, 16);
    let meta = synth_meta(128, 128, CfaPattern::Rggb, 16);
    let opts = DngWriteOptions {
        compression: DngCompression::Uncompressed,
        tile_size: Some((16, 16)),
        emit_subifd_preview: true,
        ..DngWriteOptions::default()
    };
    let bytes = encode_dng(&mosaic, &meta, &opts).unwrap();

    let source = MeteredSource::with_budget(SliceSource::new(&bytes), budget.clone());
    let roi = decode_dng_roi_source(&source, (16, 16, 16, 16), &budget).unwrap();
    let snap = source.meter().snapshot();

    // Full 128x128x2 = 32768 pixel bytes; 16x16 ROI should read well under 8 KiB total.
    assert!(
        snap.bytes_read < (bytes.len() as u64) / 4,
        "ROI read {} bytes out of {} total",
        snap.bytes_read,
        bytes.len()
    );
    assert_eq!(roi.width(), 16);
    assert_eq!(roi.height(), 16);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let expected = mosaic.samples[((y + 16) * 128 + (x + 16)) as usize];
            let got = roi.samples[(y * 16 + x) as usize];
            assert_eq!(got, expected);
        }
    }
}

#[test]
fn dng_adversarial_ifd_cycle_subifd_cycle_and_bombs_rejected() {
    let budget = ResourceBudget::default();

    // 1. Plain non-CFA TIFF is not DNG.
    let mut rgb_tiff = Vec::new();
    rgb_tiff.extend_from_slice(b"II*\0");
    rgb_tiff.extend_from_slice(&8u32.to_le_bytes());
    rgb_tiff.extend_from_slice(&1u16.to_le_bytes());
    rgb_tiff.extend_from_slice(&256u16.to_le_bytes());
    rgb_tiff.extend_from_slice(&4u16.to_le_bytes());
    rgb_tiff.extend_from_slice(&1u32.to_le_bytes());
    rgb_tiff.extend_from_slice(&16u32.to_le_bytes());
    rgb_tiff.extend_from_slice(&0u32.to_le_bytes());
    assert!(!looks_like_dng(&rgb_tiff));

    // 2. IFD0 -> next_ifd self-cycle
    let mut ifd_cycle = Vec::new();
    ifd_cycle.extend_from_slice(b"II*\0");
    ifd_cycle.extend_from_slice(&8u32.to_le_bytes());
    ifd_cycle.extend_from_slice(&1u16.to_le_bytes());
    ifd_cycle.extend_from_slice(&50706u16.to_le_bytes());
    ifd_cycle.extend_from_slice(&1u16.to_le_bytes());
    ifd_cycle.extend_from_slice(&4u32.to_le_bytes());
    ifd_cycle.extend_from_slice(&[1, 4, 0, 0]);
    ifd_cycle.extend_from_slice(&8u32.to_le_bytes()); // self-cycle
    let err = preflight_dng_source(&SliceSource::new(&ifd_cycle), &budget).unwrap_err();
    assert!(matches!(err, ImgError::CycleDetected { .. }));

    // 3. SubIFDs circular pointer back to IFD0 (offset 8)
    let mut sub_cycle = Vec::new();
    sub_cycle.extend_from_slice(b"II*\0");
    sub_cycle.extend_from_slice(&8u32.to_le_bytes());
    sub_cycle.extend_from_slice(&2u16.to_le_bytes());
    // Tag 50706 DNGVersion
    sub_cycle.extend_from_slice(&50706u16.to_le_bytes());
    sub_cycle.extend_from_slice(&1u16.to_le_bytes());
    sub_cycle.extend_from_slice(&4u32.to_le_bytes());
    sub_cycle.extend_from_slice(&[1, 4, 0, 0]);
    // Tag 330 SubIFDs -> 8 (cycles back to IFD0)
    sub_cycle.extend_from_slice(&330u16.to_le_bytes());
    sub_cycle.extend_from_slice(&13u16.to_le_bytes());
    sub_cycle.extend_from_slice(&1u32.to_le_bytes());
    sub_cycle.extend_from_slice(&8u32.to_le_bytes());
    sub_cycle.extend_from_slice(&0u32.to_le_bytes());
    let err_sub = preflight_dng_source(&SliceSource::new(&sub_cycle), &budget).unwrap_err();
    assert!(matches!(err_sub, ImgError::CycleDetected { .. }));

    // 4. Dimension bomb (patch ImageWidth tag to 200_000 under ResourceBudget::strict())
    let mosaic = synth_mosaic(8, 8, CfaPattern::Rggb, 12);
    let strict = ResourceBudget::strict();
    let mut bomb_bytes = encode_dng(
        &mosaic,
        &synth_meta(8, 8, CfaPattern::Rggb, 12),
        &DngWriteOptions::default(),
    )
    .unwrap();
    let ifd0_off =
        u32::from_le_bytes([bomb_bytes[4], bomb_bytes[5], bomb_bytes[6], bomb_bytes[7]]) as usize;
    let entry_cnt = u16::from_le_bytes([bomb_bytes[ifd0_off], bomb_bytes[ifd0_off + 1]]) as usize;
    let mut patched_w = false;
    for i in 0..entry_cnt {
        let off = ifd0_off + 2 + i * 12;
        if u16::from_le_bytes([bomb_bytes[off], bomb_bytes[off + 1]]) == 256 {
            bomb_bytes[off + 8..off + 12].copy_from_slice(&200_000u32.to_le_bytes());
            patched_w = true;
        }
    }
    assert!(patched_w);
    let dim_err = decode_dng(&bomb_bytes, &strict).unwrap_err();
    assert!(matches!(
        dim_err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            limit,
            observed: 200_000,
            ..
        } if limit == u64::from(strict.max_width)
    ));

    // 5. Truncated LJPEG entropy stream (shrink StripByteCounts so decode_ljpeg itself is exercised)
    let mut ljpeg_bytes = encode_dng(
        &mosaic,
        &synth_meta(8, 8, CfaPattern::Rggb, 12),
        &DngWriteOptions {
            compression: DngCompression::LosslessJpeg,
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    let lj_ifd = u32::from_le_bytes([
        ljpeg_bytes[4],
        ljpeg_bytes[5],
        ljpeg_bytes[6],
        ljpeg_bytes[7],
    ]) as usize;
    let lj_cnt = u16::from_le_bytes([ljpeg_bytes[lj_ifd], ljpeg_bytes[lj_ifd + 1]]) as usize;
    let mut strip_off = 0usize;
    let mut strip_len = 0usize;
    let mut strip_len_tag_off = 0usize;
    for i in 0..lj_cnt {
        let off = lj_ifd + 2 + i * 12;
        let tag = u16::from_le_bytes([ljpeg_bytes[off], ljpeg_bytes[off + 1]]);
        if tag == 273 {
            strip_off =
                u32::from_le_bytes(ljpeg_bytes[off + 8..off + 12].try_into().unwrap()) as usize;
        } else if tag == 279 {
            strip_len =
                u32::from_le_bytes(ljpeg_bytes[off + 8..off + 12].try_into().unwrap()) as usize;
            strip_len_tag_off = off + 8;
        }
    }
    assert!(strip_len > 12);
    for shrink in [4usize, strip_len / 2, strip_len - 3] {
        let mut trunc_stream = ljpeg_bytes.clone();
        trunc_stream[strip_len_tag_off..strip_len_tag_off + 4]
            .copy_from_slice(&(shrink as u32).to_le_bytes());
        trunc_stream.truncate(strip_off + shrink);
        libimg_test::fuzz::assert_rejected_safely(
            decode_dng(&trunc_stream, &budget),
            &format!("ljpeg_stream_trunc_{shrink}"),
        );
    }
    for seed in 1..=5u64 {
        let mut flipped = libimg_test::fuzz::flip_bits(&ljpeg_bytes, seed, 6);
        if flipped.len() > 20 {
            let _ = decode_dng(&flipped, &budget);
            let last = flipped.len() - 1;
            flipped[last] ^= 0xFF;
            let _ = decode_dng(&flipped, &budget);
        }
    }
    let _ = &mut ljpeg_bytes;
}

#[test]
fn dng_bigtiff_minimal_container_parses() {
    // Construct a minimal valid Little-Endian BigTIFF (version 43) Bayer CFA DNG.
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&43u16.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes()); // offset_size
    buf.extend_from_slice(&0u16.to_le_bytes()); // reserved
    buf.extend_from_slice(&16u64.to_le_bytes()); // first IFD at 16

    // 9 entries * 20 bytes + 8 + 8 = 196 bytes -> pixel strip starts at 16 + 196 = 212
    let strip_off = 212u64;
    buf.extend_from_slice(&9u64.to_le_bytes());

    let push_entry = |b: &mut Vec<u8>, tag: u16, ftype: u16, count: u64, val: [u8; 8]| {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ftype.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&val);
    };

    let v_u64 = |n: u64| n.to_le_bytes();
    push_entry(&mut buf, 256, 4, 1, v_u64(4)); // ImageWidth=4
    push_entry(&mut buf, 257, 4, 1, v_u64(4)); // ImageLength=4
    push_entry(&mut buf, 258, 3, 1, v_u64(16)); // BitsPerSample=16
    push_entry(&mut buf, 262, 3, 1, v_u64(32803)); // Photometric=CFA
    push_entry(&mut buf, 273, 16, 1, v_u64(strip_off)); // StripOffsets (LONG8)
    push_entry(&mut buf, 279, 16, 1, v_u64(32)); // StripByteCounts (4*4*2=32)
    push_entry(&mut buf, 33421, 3, 2, [2, 0, 2, 0, 0, 0, 0, 0]); // CFARepeatPatternDim=[2,2]
    push_entry(&mut buf, 33422, 1, 4, [0, 1, 1, 2, 0, 0, 0, 0]); // CFAPattern=RGGB
    push_entry(&mut buf, 50706, 1, 4, [1, 4, 0, 0, 0, 0, 0, 0]); // DNGVersion
    buf.extend_from_slice(&0u64.to_le_bytes()); // next_ifd=0

    assert_eq!(buf.len() as u64, strip_off);
    for i in 0..16u16 {
        buf.extend_from_slice(&(i * 100).to_le_bytes());
    }

    assert!(looks_like_dng(&buf));
    let decoded = decode_dng(&buf, &ResourceBudget::default()).unwrap();
    assert!(decoded.metadata.is_bigtiff);
    assert_eq!(decoded.mosaic.width(), 4);
    assert_eq!(decoded.mosaic.height(), 4);
    assert_eq!(decoded.mosaic.samples[15], 1500);
}

#[test]
fn dng_ifd0_thumbnail_routes_to_cfa_subifd_and_active_area_crops_with_cfa_shift() {
    let budget = ResourceBudget::default();
    let full_mosaic = synth_mosaic(10, 10, CfaPattern::Rggb, 12);
    let mut meta = synth_meta(10, 10, CfaPattern::Rggb, 12);
    // Crop away 1px top + 1px left optical black border -> 8x8 RGGB output (anchored at ActiveArea).
    meta.active_area = Some([1, 1, 9, 9]);

    let dng_bytes = encode_dng(
        &full_mosaic,
        &meta,
        &DngWriteOptions {
            emit_subifd_preview: true,
            ..DngWriteOptions::default()
        },
    )
    .unwrap();

    // 1. ActiveArea crop on full decode + ROI decode (CFAPattern stays anchored at ActiveArea origin)
    let decoded = decode_dng(&dng_bytes, &budget).unwrap();
    assert_eq!(decoded.mosaic.width(), 8);
    assert_eq!(decoded.mosaic.height(), 8);
    assert_eq!(decoded.mosaic.pattern().unwrap(), CfaPattern::Rggb);
    for y in 0..8u32 {
        for x in 0..8u32 {
            let expected = full_mosaic.samples[((y + 1) * 10 + (x + 1)) as usize];
            assert_eq!(decoded.mosaic.samples[(y * 8 + x) as usize], expected);
        }
    }
    let roi = decode_dng_roi_source(&SliceSource::new(&dng_bytes), (2, 3, 4, 3), &budget).unwrap();
    // Active area is RGGB; ROI at (2,3) within active area shifts RGGB -> GBRG.
    assert_eq!(roi.pattern().unwrap(), CfaPattern::Gbrg);
    for y in 0..3u32 {
        for x in 0..4u32 {
            let expected = decoded.mosaic.samples[((y + 3) * 8 + (x + 2)) as usize];
            assert_eq!(roi.samples[(y * 4 + x) as usize], expected);
        }
    }

    // 2. Classic DNG where IFD0 is a reduced-resolution RGB thumbnail (NewSubfileType=1)
    // and SubIFDs points to the full-res Bayer CFA SubIFD (NewSubfileType=0).
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II*\0");
    buf.extend_from_slice(&8u32.to_le_bytes());

    let ifd0_entries = 8u16;
    let subifd_off = 8u32 + 2 + u32::from(ifd0_entries) * 12 + 4;
    let sub_entries = 10u16;
    let strip_off = subifd_off + 2 + u32::from(sub_entries) * 12 + 4;

    let push32 = |b: &mut Vec<u8>, tag: u16, ftype: u16, count: u32, val: [u8; 4]| {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ftype.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&val);
    };

    // IFD0 (thumbnail, RGB Photometric=2, NewSubfileType=1)
    buf.extend_from_slice(&ifd0_entries.to_le_bytes());
    push32(&mut buf, 254, 4, 1, 1u32.to_le_bytes()); // NewSubfileType=1 (reduced-res)
    push32(&mut buf, 256, 4, 1, 2u32.to_le_bytes()); // Width=2
    push32(&mut buf, 257, 4, 1, 2u32.to_le_bytes()); // Length=2
    push32(&mut buf, 258, 3, 1, 8u32.to_le_bytes()); // BitsPerSample=8
    push32(&mut buf, 262, 3, 1, 2u32.to_le_bytes()); // Photometric=RGB
    push32(&mut buf, 277, 3, 1, 3u32.to_le_bytes()); // SamplesPerPixel=3
    push32(&mut buf, 330, 13, 1, subifd_off.to_le_bytes()); // SubIFDs -> subifd_off
    push32(&mut buf, 50706, 1, 4, [1, 4, 0, 0]); // DNGVersion
    buf.extend_from_slice(&0u32.to_le_bytes()); // next_ifd=0
    assert_eq!(buf.len() as u32, subifd_off);

    // SubIFD (full-res Bayer CFA)
    buf.extend_from_slice(&sub_entries.to_le_bytes());
    push32(&mut buf, 254, 4, 1, 0u32.to_le_bytes()); // NewSubfileType=0
    push32(&mut buf, 256, 4, 1, 4u32.to_le_bytes()); // Width=4
    push32(&mut buf, 257, 4, 1, 4u32.to_le_bytes()); // Length=4
    push32(&mut buf, 258, 3, 1, 16u32.to_le_bytes()); // BitsPerSample=16
    push32(&mut buf, 259, 3, 1, 1u32.to_le_bytes()); // Compression=1
    push32(&mut buf, 262, 3, 1, 32803u32.to_le_bytes()); // Photometric=CFA
    push32(&mut buf, 273, 4, 1, strip_off.to_le_bytes()); // StripOffsets
    push32(&mut buf, 279, 4, 1, 32u32.to_le_bytes()); // StripByteCounts
    push32(&mut buf, 33421, 3, 2, [2, 0, 2, 0]); // CFARepeatPatternDim=[2,2]
    push32(&mut buf, 33422, 1, 4, [0, 1, 1, 2]); // CFAPattern=RGGB
    buf.extend_from_slice(&0u32.to_le_bytes()); // next_ifd=0
    assert_eq!(buf.len() as u32, strip_off);

    for i in 0..16u16 {
        buf.extend_from_slice(&(i * 77).to_le_bytes());
    }

    assert!(looks_like_dng(&buf));
    let sub_decoded = decode_dng(&buf, &budget).unwrap();
    assert!(sub_decoded.metadata.has_subifds);
    assert_eq!(sub_decoded.mosaic.width(), 4);
    assert_eq!(sub_decoded.mosaic.height(), 4);
    assert_eq!(sub_decoded.mosaic.samples[15], 15 * 77);
}

#[test]
fn dng_rejects_duplicate_tags_excessive_subifds_and_strip_bomb() {
    let budget = ResourceBudget {
        max_live_bytes: 1024,
        ..ResourceBudget::default()
    };

    let push32 = |b: &mut Vec<u8>, tag: u16, ftype: u16, count: u32, val: [u8; 4]| {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ftype.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&val);
    };

    // 1. Duplicate tag in IFD
    let mut dup = Vec::new();
    dup.extend_from_slice(b"II*\0");
    dup.extend_from_slice(&8u32.to_le_bytes());
    dup.extend_from_slice(&2u16.to_le_bytes());
    push32(&mut dup, 50706, 1, 4, [1, 4, 0, 0]);
    push32(&mut dup, 50706, 1, 4, [1, 4, 0, 0]);
    dup.extend_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        preflight_dng_source(&SliceSource::new(&dup), &budget).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));

    // 2. StripByteCounts exceeding max_live_bytes (within container bounds)
    let mosaic = synth_mosaic(8, 8, CfaPattern::Rggb, 16);
    let meta = synth_meta(8, 8, CfaPattern::Rggb, 16);
    let mut bytes = encode_dng(&mosaic, &meta, &DngWriteOptions::default()).unwrap();
    // Pad container so 4096 stays within file length, testing alloc budget gate specifically.
    bytes.resize(8192, 0);
    let ifd0_off = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let count = u16::from_le_bytes([bytes[ifd0_off], bytes[ifd0_off + 1]]) as usize;
    let mut patched = false;
    for i in 0..count {
        let off = ifd0_off + 2 + i * 12;
        if u16::from_le_bytes([bytes[off], bytes[off + 1]]) == 279 {
            bytes[off + 8..off + 12].copy_from_slice(&4096u32.to_le_bytes());
            patched = true;
        }
    }
    assert!(patched);
    assert!(matches!(
        decode_dng(&bytes, &budget).unwrap_err(),
        ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        }
    ));

    // 3. Excessive SubIFDs count exceeding max_ifd_entries rejected before allocation
    let mut sub_bomb = Vec::new();
    sub_bomb.extend_from_slice(b"II*\0");
    sub_bomb.extend_from_slice(&8u32.to_le_bytes());
    sub_bomb.extend_from_slice(&2u16.to_le_bytes());
    push32(&mut sub_bomb, 50706, 1, 4, [1, 4, 0, 0]);
    push32(&mut sub_bomb, 330, 13, 1_000_000, 8u32.to_le_bytes());
    sub_bomb.extend_from_slice(&0u32.to_le_bytes());
    sub_bomb.resize(4096, 0);
    assert!(matches!(
        preflight_dng_source(&SliceSource::new(&sub_bomb), &budget).unwrap_err(),
        ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        } | ImgError::MalformedContainer { .. }
    ));
}

#[test]
fn dng_rejects_overlapping_chunks_invalid_cfa_dim_subifd_next_cycle_and_malformed_ljpeg() {
    let budget = ResourceBudget::default();
    let push32 = |b: &mut Vec<u8>, tag: u16, ftype: u16, count: u32, val: [u8; 4]| {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ftype.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&val);
    };

    // 1. Overlapping StripOffsets rejected
    let mosaic = synth_mosaic(8, 8, CfaPattern::Rggb, 16);
    let meta = synth_meta(8, 8, CfaPattern::Rggb, 16);
    let mut overlap = encode_dng(
        &mosaic,
        &meta,
        &DngWriteOptions {
            rows_per_strip: Some(4),
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    let ifd0_off = u32::from_le_bytes(overlap[4..8].try_into().unwrap()) as usize;
    let cnt = u16::from_le_bytes(overlap[ifd0_off..ifd0_off + 2].try_into().unwrap()) as usize;
    let mut strip_off_ptr = 0usize;
    for i in 0..cnt {
        let off = ifd0_off + 2 + i * 12;
        if u16::from_le_bytes([overlap[off], overlap[off + 1]]) == 273 {
            strip_off_ptr =
                u32::from_le_bytes(overlap[off + 8..off + 12].try_into().unwrap()) as usize;
        }
    }
    assert!(strip_off_ptr > 0);
    let first_strip = u32::from_le_bytes(
        overlap[strip_off_ptr..strip_off_ptr + 4]
            .try_into()
            .unwrap(),
    );
    overlap[strip_off_ptr + 4..strip_off_ptr + 8].copy_from_slice(&first_strip.to_le_bytes());
    assert!(matches!(
        decode_dng(&overlap, &budget).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));

    // 2. CFARepeatPatternDim != [2, 2] rejected
    let mut bad_dim = encode_dng(&mosaic, &meta, &DngWriteOptions::default()).unwrap();
    let bad_ifd0 = u32::from_le_bytes(bad_dim[4..8].try_into().unwrap()) as usize;
    let bad_cnt = u16::from_le_bytes(bad_dim[bad_ifd0..bad_ifd0 + 2].try_into().unwrap()) as usize;
    for i in 0..bad_cnt {
        let off = bad_ifd0 + 2 + i * 12;
        if u16::from_le_bytes([bad_dim[off], bad_dim[off + 1]]) == 33421 {
            bad_dim[off + 8..off + 12].copy_from_slice(&[3, 0, 3, 0]);
        }
    }
    assert!(matches!(
        decode_dng(&bad_dim, &budget).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));

    // 3. Uncompressed strip with byte_count < expected rejected before sample alloc
    let mut short_uncomp = encode_dng(&mosaic, &meta, &DngWriteOptions::default()).unwrap();
    let su_ifd0 = u32::from_le_bytes(short_uncomp[4..8].try_into().unwrap()) as usize;
    let su_cnt =
        u16::from_le_bytes(short_uncomp[su_ifd0..su_ifd0 + 2].try_into().unwrap()) as usize;
    for i in 0..su_cnt {
        let off = su_ifd0 + 2 + i * 12;
        if u16::from_le_bytes([short_uncomp[off], short_uncomp[off + 1]]) == 279 {
            short_uncomp[off + 8..off + 12].copy_from_slice(&4u32.to_le_bytes());
        }
    }
    assert!(matches!(
        decode_dng(&short_uncomp, &budget).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));

    // 4. SubIFD next_ifd cycle rejected with CycleDetected
    let mut sub_next_cycle = Vec::new();
    sub_next_cycle.extend_from_slice(b"II*\0");
    sub_next_cycle.extend_from_slice(&8u32.to_le_bytes());
    let sub_off = 8u32 + 2 + 2 * 12 + 4;
    sub_next_cycle.extend_from_slice(&2u16.to_le_bytes());
    push32(&mut sub_next_cycle, 50706, 1, 4, [1, 4, 0, 0]);
    push32(&mut sub_next_cycle, 330, 13, 1, sub_off.to_le_bytes());
    sub_next_cycle.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(sub_next_cycle.len() as u32, sub_off);
    sub_next_cycle.extend_from_slice(&1u16.to_le_bytes());
    push32(&mut sub_next_cycle, 256, 4, 1, 4u32.to_le_bytes());
    sub_next_cycle.extend_from_slice(&sub_off.to_le_bytes()); // SubIFD next_ifd self-cycle!
    assert!(matches!(
        preflight_dng_source(&SliceSource::new(&sub_next_cycle), &budget).unwrap_err(),
        ImgError::CycleDetected { .. }
    ));

    // 5. WhiteLevel emitted as SHORT/LONG count=1 (not RATIONAL[4])
    let wl_dng = encode_dng(&mosaic, &meta, &DngWriteOptions::default()).unwrap();
    let wl_ifd0 = u32::from_le_bytes(wl_dng[4..8].try_into().unwrap()) as usize;
    let wl_cnt = u16::from_le_bytes(wl_dng[wl_ifd0..wl_ifd0 + 2].try_into().unwrap()) as usize;
    let mut found_wl = false;
    for i in 0..wl_cnt {
        let off = wl_ifd0 + 2 + i * 12;
        if u16::from_le_bytes([wl_dng[off], wl_dng[off + 1]]) == 50717 {
            let ftype = u16::from_le_bytes([wl_dng[off + 2], wl_dng[off + 3]]);
            let fcount = u32::from_le_bytes(wl_dng[off + 4..off + 8].try_into().unwrap());
            assert!(ftype == 3 || ftype == 4);
            assert_eq!(fcount, 1);
            found_wl = true;
        }
    }
    assert!(found_wl);

    // 6. ActiveArea validation in encode_dng (empty region rejected)
    let mut bad_aa_meta = meta.clone();
    bad_aa_meta.active_area = Some([2, 2, 2, 6]);
    assert!(encode_dng(&mosaic, &bad_aa_meta, &DngWriteOptions::default()).is_err());

    // 6b. Tiny image (16x16, total_image_raw_bytes=512 <= 64KiB) with huge tile (4096x4096)
    // must still enforce max_decompressed_ratio on the tile!
    let tiny_img =
        RawMosaicBuffer::new(16, 16, CfaPattern::Rggb, BitDepth::B16, vec![0; 256]).unwrap();
    let mut huge_tile_bomb = encode_dng(
        &tiny_img,
        &synth_meta(16, 16, CfaPattern::Rggb, 16),
        &DngWriteOptions {
            compression: DngCompression::Deflate,
            tile_size: Some((16, 16)),
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    let ht_ifd0 = u32::from_le_bytes(huge_tile_bomb[4..8].try_into().unwrap()) as usize;
    let ht_cnt =
        u16::from_le_bytes(huge_tile_bomb[ht_ifd0..ht_ifd0 + 2].try_into().unwrap()) as usize;
    for i in 0..ht_cnt {
        let off = ht_ifd0 + 2 + i * 12;
        let tag = u16::from_le_bytes([huge_tile_bomb[off], huge_tile_bomb[off + 1]]);
        if tag == 322 || tag == 323 {
            huge_tile_bomb[off + 8..off + 12].copy_from_slice(&4096u32.to_le_bytes());
        }
    }
    assert!(matches!(
        decode_dng(&huge_tile_bomb, &budget).unwrap_err(),
        ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        }
    ));

    // 7. ROI decode succeeds when budget.max_bytes_read < total file size
    let tiled_big = synth_mosaic(32, 32, CfaPattern::Rggb, 12);
    let tiled_meta = synth_meta(32, 32, CfaPattern::Rggb, 12);
    let tiled_bytes = encode_dng(
        &tiled_big,
        &tiled_meta,
        &DngWriteOptions {
            tile_size: Some((8, 8)),
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    let tight_io = ResourceBudget {
        max_bytes_read: (tiled_bytes.len() as u64) - 64,
        ..ResourceBudget::default()
    };
    let roi =
        decode_dng_roi_source(&SliceSource::new(&tiled_bytes), (0, 0, 8, 8), &tight_io).unwrap();
    assert_eq!(roi.width(), 8);

    // 8. 64x64 flat 16-bit Deflate DNG succeeds under ResourceBudget::default()
    let flat64 =
        RawMosaicBuffer::new(64, 64, CfaPattern::Rggb, BitDepth::B16, vec![1024; 64 * 64]).unwrap();
    let flat64_bytes = encode_dng(
        &flat64,
        &synth_meta(64, 64, CfaPattern::Rggb, 16),
        &DngWriteOptions {
            compression: DngCompression::Deflate,
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        decode_dng(&flat64_bytes, &budget).unwrap().mosaic.samples,
        flat64.samples
    );

    // 9. LJPEG 8-bit + 16-bit extreme diff (+-32768 / ssss=16) roundtrip + malformed DHT checks
    let m8 = synth_mosaic(16, 16, CfaPattern::Bggr, 8);
    let m8_bytes = encode_dng(
        &m8,
        &synth_meta(16, 16, CfaPattern::Bggr, 8),
        &DngWriteOptions {
            compression: DngCompression::LosslessJpeg,
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        decode_dng(&m8_bytes, &budget).unwrap().mosaic.samples,
        m8.samples
    );

    let mut samples16 = vec![0u16; 16 * 16];
    for (i, s) in samples16.iter_mut().enumerate() {
        *s = if i % 2 == 0 { 0 } else { 32768 };
    }
    let m16 =
        RawMosaicBuffer::new(16, 16, CfaPattern::Rggb, BitDepth::B16, samples16.clone()).unwrap();
    let m16_bytes = encode_dng(
        &m16,
        &synth_meta(16, 16, CfaPattern::Rggb, 16),
        &DngWriteOptions {
            compression: DngCompression::LosslessJpeg,
            ljpeg_predictor: 1,
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        decode_dng(&m16_bytes, &budget).unwrap().mosaic.samples,
        samples16
    );

    // Two-component 16-bit LJPEG: alternating pairs (0, 0, 32768, 32768, ...) exercise +-32768 per component.
    let mut samples16_2c = vec![0u16; 16 * 16];
    for (i, s) in samples16_2c.iter_mut().enumerate() {
        *s = if (i / 2) % 2 == 0 { 0 } else { 32768 };
    }
    let m16_2c = RawMosaicBuffer::new(
        16,
        16,
        CfaPattern::Rggb,
        BitDepth::B16,
        samples16_2c.clone(),
    )
    .unwrap();
    let m16_2c_bytes = encode_dng(
        &m16_2c,
        &synth_meta(16, 16, CfaPattern::Rggb, 16),
        &DngWriteOptions {
            compression: DngCompression::LosslessJpeg,
            ljpeg_predictor: 1,
            ljpeg_two_component: true,
            ..DngWriteOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        decode_dng(&m16_2c_bytes, &budget).unwrap().mosaic.samples,
        samples16_2c
    );

    // Craft minimal LJPEG DNG wrapper helper for DHT / entropy error paths
    let wrap_ljpeg_dng = |ljpeg: &[u8]| -> Vec<u8> {
        let mut d = encode_dng(
            &synth_mosaic(2, 2, CfaPattern::Rggb, 12),
            &synth_meta(2, 2, CfaPattern::Rggb, 12),
            &DngWriteOptions::default(),
        )
        .unwrap();
        let ifd0 = u32::from_le_bytes(d[4..8].try_into().unwrap()) as usize;
        let cnt = u16::from_le_bytes(d[ifd0..ifd0 + 2].try_into().unwrap()) as usize;
        let new_off = d.len() as u32;
        for i in 0..cnt {
            let off = ifd0 + 2 + i * 12;
            let tag = u16::from_le_bytes([d[off], d[off + 1]]);
            if tag == 259 {
                d[off + 8..off + 12].copy_from_slice(&[7, 0, 0, 0]);
            } else if tag == 273 {
                d[off + 8..off + 12].copy_from_slice(&new_off.to_le_bytes());
            } else if tag == 279 {
                d[off + 8..off + 12].copy_from_slice(&(ljpeg.len() as u32).to_le_bytes());
            }
        }
        d.extend_from_slice(ljpeg);
        d
    };

    // DHT tc == 1 rejected specifically (SOF3 included so only DHT class check fails)
    let dht_tc1 = [
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 11, 12, 0, 2, 0, 2, 1, 1, 0x11, 0, 0xFF, 0xC4, 0x00, 20,
        0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0xFF, 0xDA, 0x00, 0x08, 0x01,
        0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xD9,
    ];
    let err_tc1 = decode_dng(&wrap_ljpeg_dng(&dht_tc1), &budget).unwrap_err();
    assert!(err_tc1.to_string().contains("DHT class/id"), "{err_tc1}");

    // Overfull DHT (>2 symbols of length 1) rejected specifically
    let dht_overfull = [
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 11, 12, 0, 2, 0, 2, 1, 1, 0x11, 0, 0xFF, 0xC4, 0x00, 22,
        0x00, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x01, 0x02, 0xFF, 0xDA, 0x00,
        0x08, 0x01, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xD9,
    ];
    let err_overfull = decode_dng(&wrap_ljpeg_dng(&dht_overfull), &budget).unwrap_err();
    assert!(
        err_overfull.to_string().contains("overfull LJPEG Huffman"),
        "{err_overfull}"
    );

    // Symbol category > 16 rejected specifically
    let dht_cat17 = [
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 11, 12, 0, 2, 0, 2, 1, 1, 0x11, 0, 0xFF, 0xC4, 0x00, 20,
        0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17, 0xFF, 0xDA, 0x00, 0x08, 0x01,
        0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xD9,
    ];
    let err_cat17 = decode_dng(&wrap_ljpeg_dng(&dht_cat17), &budget).unwrap_err();
    assert!(
        err_cat17.to_string().contains("symbol category 17"),
        "{err_cat17}"
    );

    // Invalid Huffman code (all 1s > 16 bits with 1-bit code 0 only) rejected specifically
    let dht_bad_code = [
        0xFF, 0xD8, 0xFF, 0xC4, 0x00, 20, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0x00, 0xFF, 0xC3, 0x00, 11, 12, 0, 2, 0, 2, 1, 1, 0x11, 0, 0xFF, 0xDA, 0x00, 8, 1, 1, 0, 1,
        0, 0, 0xFE, 0xFE, 0xFE, 0xFF, 0xD9,
    ];
    let err_bad_code = decode_dng(&wrap_ljpeg_dng(&dht_bad_code), &budget).unwrap_err();
    assert!(
        err_bad_code
            .to_string()
            .contains("invalid LJPEG Huffman code"),
        "{err_bad_code}"
    );
}
