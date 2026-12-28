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
        ..DngMetadata::default()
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

fn dummy_caps(bits: u8) -> libimg_core::DecodeCapabilities {
    libimg_core::DecodeCapabilities {
        seek_tier: libimg_core::SeekTier::TierBStrip1D,
        tile_grid: None,
        tile_shape: None,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: bits,
        subband_parallelism: 1,
        shrink_scales: 1,
        sparse_zero_tiles: false,
        ..Default::default()
    }
}

fn patch_ifd0_short_tag(buf: &mut [u8], tag: u16, new_val: u16) -> bool {
    let be = &buf[0..2] == b"MM";
    let r16 = |b: &[u8]| {
        if be {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        }
    };
    let ifd = if be {
        u32::from_be_bytes(buf[4..8].try_into().unwrap())
    } else {
        u32::from_le_bytes(buf[4..8].try_into().unwrap())
    } as usize;
    let n = r16(&buf[ifd..ifd + 2]) as usize;
    for i in 0..n {
        let e = ifd + 2 + i * 12;
        if r16(&buf[e..e + 2]) == tag && r16(&buf[e + 2..e + 4]) == 3 {
            let bytes = if be {
                new_val.to_be_bytes()
            } else {
                new_val.to_le_bytes()
            };
            buf[e + 8..e + 10].copy_from_slice(&bytes);
            return true;
        }
    }
    false
}

fn build_le_dng_with_tags(mut tags: Vec<(u16, u16, u32, Vec<u8>)>, strip: &[u8]) -> Vec<u8> {
    tags.push((273, 4, 1, 0u32.to_le_bytes().to_vec()));
    tags.push((279, 4, 1, (strip.len() as u32).to_le_bytes().to_vec()));
    tags.sort_by_key(|t| t.0);
    let dir_bytes = 2 + tags.len() * 12 + 4;
    let mut extra = Vec::new();
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    let mut strip_off_pos = 0usize;
    for (tag, ty, cnt, val) in &tags {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&cnt.to_le_bytes());
        if *tag == 273 {
            strip_off_pos = out.len();
        }
        if val.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..val.len()].copy_from_slice(val);
            out.extend_from_slice(&inline);
        } else {
            let off = (8 + dir_bytes + extra.len()) as u32;
            out.extend_from_slice(&off.to_le_bytes());
            extra.extend_from_slice(val);
            if val.len() & 1 != 0 {
                extra.push(0);
            }
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&extra);
    let strip_off = out.len() as u32;
    out[strip_off_pos..strip_off_pos + 4].copy_from_slice(&strip_off.to_le_bytes());
    out.extend_from_slice(strip);
    out
}

fn f32_bits(xs: &[f32]) -> Vec<u32> {
    xs.iter().map(|v| v.to_bits()).collect()
}

fn rgba_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}

#[test]
fn dng_float_cfa_roundtrip_matrix_and_old_deflate() {
    use libimg_io::container::{f16_to_f32, f24_to_f32, f32_to_f16_bits, f32_to_f24_bits};
    use libimg_raw::{
        DngFloatMosaic, DngPayload, DngSampleFormat, decode_and_develop_dng, decode_dng_any,
        decode_dng_any_source_with_simd, decode_dng_any_with_simd, encode_dng_payload,
    };

    let budget = ResourceBudget::default();
    let specials = [
        0.0f32,
        -0.0,
        1.0,
        -0.25,
        2.5,
        f32::from_bits(0x0000_0001), // f32 subnormal
        f16_to_f32(0x0001),          // f16 subnormal
        f24_to_f32(0x0000_0001),     // f24 subnormal
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];

    for (w, h, tile_size, rps, preview) in [
        (19u32, 11u32, None, Some(4u32), false),
        (19, 11, Some((8, 6)), None, false),
        (19, 11, Some((8, 6)), None, true),
        (1, 1, None, None, false),
    ] {
        let mut samples = Vec::with_capacity((w * h) as usize);
        for i in 0..(w * h) as usize {
            if i < specials.len() {
                samples.push(specials[i]);
            } else {
                samples.push(((i * 37) % 1000) as f32 / 1000.0 + 0.001 * (i as f32));
            }
        }
        for bits in [16u8, 24, 32] {
            let expected: Vec<f32> = samples
                .iter()
                .map(|&v| match bits {
                    16 => f16_to_f32(f32_to_f16_bits(v)),
                    24 => f24_to_f32(f32_to_f24_bits(v)),
                    _ => v,
                })
                .collect();
            let mosaic = DngFloatMosaic {
                width: w,
                height: h,
                pattern: CfaPattern::Rggb,
                bit_depth: BitDepth::new(bits).unwrap(),
                capabilities: dummy_caps(bits),
                samples: samples.clone(),
            };
            let meta = DngMetadata::from_float_mosaic(&mosaic).unwrap();
            let payload = DngPayload::CfaF32(mosaic);

            for endianness in [DngEndianness::Little, DngEndianness::Big] {
                let mut modes = vec![
                    (DngCompression::Uncompressed, 1u16),
                    (DngCompression::Deflate, 1),
                    (DngCompression::Deflate, 3),
                ];
                if bits != 24 {
                    modes.push((DngCompression::Deflate, 2));
                }
                for (compression, tiff_predictor) in modes {
                    let opts = DngWriteOptions {
                        endianness,
                        compression,
                        tiff_predictor,
                        tile_size,
                        rows_per_strip: rps,
                        emit_subifd_preview: preview,
                        ..DngWriteOptions::default()
                    };
                    let mut bytes = encode_dng_payload(&payload, &meta, &opts, &budget).unwrap();
                    assert!(looks_like_dng(&bytes));
                    assert!(matches!(
                        decode_dng(&bytes, &budget),
                        Err(ImgError::UnsupportedFeature { .. })
                    ));

                    let dec_s = decode_dng_any(&bytes, &budget).unwrap();
                    let dec_v = decode_dng_any_with_simd(&bytes, &budget, true).unwrap();
                    let dec_src =
                        decode_dng_any_source_with_simd(&SliceSource::new(&bytes), &budget, true)
                            .unwrap();
                    assert_eq!(dec_s.metadata.sample_format, DngSampleFormat::IeeeFloat);
                    assert_eq!(dec_s.metadata.bit_depth.bits(), bits);
                    assert!(!dec_s.metadata.is_linear_raw);
                    for (label, d) in [("scalar", &dec_s), ("simd", &dec_v), ("src", &dec_src)] {
                        let DngPayload::CfaF32(m) = &d.payload else {
                            panic!("expected CfaF32");
                        };
                        assert_eq!(
                            f32_bits(&m.samples),
                            f32_bits(&expected),
                            "{label} {w}x{h} b={bits} {endianness:?} {compression:?} p={tiff_predictor}"
                        );
                    }

                    // Legacy Adobe Deflate code 32946 decodes identically.
                    if !preview && compression == DngCompression::Deflate && tiff_predictor == 3 {
                        assert!(patch_ifd0_short_tag(&mut bytes, 259, 32946));
                        let old = decode_dng_any_with_simd(&bytes, &budget, true).unwrap();
                        let DngPayload::CfaF32(m) = old.payload else {
                            panic!("expected CfaF32");
                        };
                        assert_eq!(f32_bits(&m.samples), f32_bits(&expected));
                    }

                    // Develop sanitizes NaN/±Inf/denormals to finite RGBA with SIMD parity.
                    if !preview && tiff_predictor != 2 {
                        let (sp_s, _, out_s) =
                            decode_and_develop_dng(&bytes, None, &budget, false).unwrap();
                        let (sp_v, _, out_v) =
                            decode_and_develop_dng(&bytes, None, &budget, true).unwrap();
                        assert_eq!((sp_s.width, sp_s.height), (w, h));
                        assert_eq!(sp_s, sp_v);
                        assert_eq!(out_s, out_v);
                        assert!(rgba_bytes_to_f32(&out_s).iter().all(|v| v.is_finite()));
                    }
                }
            }

            // Invalid predictor/compression combos rejected.
            let bad_lj = DngWriteOptions {
                compression: DngCompression::LosslessJpeg,
                ..DngWriteOptions::default()
            };
            assert!(matches!(
                encode_dng_payload(&payload, &meta, &bad_lj, &budget),
                Err(ImgError::UnsupportedFeature { .. })
            ));
            let bad_uncomp_p3 = DngWriteOptions {
                compression: DngCompression::Uncompressed,
                tiff_predictor: 3,
                ..DngWriteOptions::default()
            };
            assert!(matches!(
                encode_dng_payload(&payload, &meta, &bad_uncomp_p3, &budget),
                Err(ImgError::UnsupportedFeature { .. })
            ));
            if bits == 24 {
                let bad_p2 = DngWriteOptions {
                    compression: DngCompression::Deflate,
                    tiff_predictor: 2,
                    ..DngWriteOptions::default()
                };
                assert!(matches!(
                    encode_dng_payload(&payload, &meta, &bad_p2, &budget),
                    Err(ImgError::UnsupportedFeature { .. })
                ));
            }
        }
    }

    // Predictor=3 rejected on integer DNG.
    let u_mos = synth_mosaic(8, 4, CfaPattern::Rggb, 16);
    let u_meta = DngMetadata::from_mosaic(&u_mos).unwrap();
    assert!(matches!(
        encode_dng(
            &u_mos,
            &u_meta,
            &DngWriteOptions {
                compression: DngCompression::Deflate,
                tiff_predictor: 3,
                ..DngWriteOptions::default()
            }
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}

#[test]
fn dng_linear_raw_roundtrip_and_no_demosaic_develop() {
    use libimg_io::container::{f16_to_f32, f24_to_f32, f32_to_f16_bits, f32_to_f24_bits};
    use libimg_raw::{
        DngLinearBuffer, DngLinearSamples, DngPayload, DngSampleFormat, decode_and_develop_dng,
        decode_dng_any, decode_dng_any_with_simd, encode_dng_payload,
    };

    let budget = ResourceBudget::default();
    let (w, h) = (13u32, 9u32);

    // Integer LinearRaw: 1-ch & 3-ch, u8 & u16, Uncompressed / Deflate P1,P2 / LJPEG P1..7 + DRI.
    for channels in [1u16, 3] {
        for bits in [8u8, 16] {
            let max_v = (1u32 << bits) - 1;
            let n = (w * h * u32::from(channels)) as usize;
            let samples: Vec<u16> = (0..n)
                .map(|i| ((i as u32 * 97 + (i as u32 ^ 0x5A) * 13) % (max_v + 1)) as u16)
                .collect();
            let lin = DngLinearBuffer {
                width: w,
                height: h,
                channels,
                bit_depth: BitDepth::new(bits).unwrap(),
                sample_format: DngSampleFormat::Uint,
                capabilities: dummy_caps(bits),
                samples: DngLinearSamples::U16(samples.clone()),
            };
            let mut meta = DngMetadata::from_linear(&lin).unwrap();
            if channels == 3 {
                meta.black_level = Some([1.0, 2.0, 3.0, 2.0]);
                meta.white_level = Some([
                    max_v as f32,
                    (max_v - 1) as f32,
                    (max_v - 2) as f32,
                    (max_v - 1) as f32,
                ]);
            }
            let payload = DngPayload::Linear(lin);
            for endianness in [DngEndianness::Little, DngEndianness::Big] {
                for tile_size in [None, Some((6, 5))] {
                    for (compression, tiff_predictor) in [
                        (DngCompression::Uncompressed, 1),
                        (DngCompression::Deflate, 1),
                        (DngCompression::Deflate, 2),
                    ] {
                        let bytes = encode_dng_payload(
                            &payload,
                            &meta,
                            &DngWriteOptions {
                                endianness,
                                compression,
                                tiff_predictor,
                                tile_size,
                                rows_per_strip: Some(3),
                                ..DngWriteOptions::default()
                            },
                            &budget,
                        )
                        .unwrap();
                        assert!(looks_like_dng(&bytes));
                        assert!(matches!(
                            decode_dng(&bytes, &budget),
                            Err(ImgError::UnsupportedFeature { .. })
                        ));
                        for simd in [false, true] {
                            let d = decode_dng_any_with_simd(&bytes, &budget, simd).unwrap();
                            assert!(d.metadata.is_linear_raw);
                            assert_eq!(d.metadata.samples_per_pixel, channels);
                            assert_eq!(d.metadata.black_level, meta.black_level);
                            assert_eq!(d.metadata.white_level, meta.white_level);
                            let DngPayload::Linear(got) = d.payload else {
                                panic!("expected Linear");
                            };
                            assert_eq!(got.samples, DngLinearSamples::U16(samples.clone()));
                        }
                    }
                }
            }
            for ljpeg_predictor in 1..=7u8 {
                let bytes = encode_dng_payload(
                    &payload,
                    &meta,
                    &DngWriteOptions {
                        compression: DngCompression::LosslessJpeg,
                        ljpeg_predictor,
                        ljpeg_restart_interval: if ljpeg_predictor == 4 { 7 } else { 0 },
                        tile_size: if ljpeg_predictor % 2 == 0 {
                            Some((6, 5))
                        } else {
                            None
                        },
                        ..DngWriteOptions::default()
                    },
                    &budget,
                )
                .unwrap();
                let d = decode_dng_any(&bytes, &budget).unwrap();
                let DngPayload::Linear(got) = d.payload else {
                    panic!("expected Linear");
                };
                assert_eq!(
                    got.samples,
                    DngLinearSamples::U16(samples.clone()),
                    "ch={channels} bits={bits} pred={ljpeg_predictor}"
                );
            }
        }

        // Float LinearRaw: f16, f24, f32 with fractional WhiteLevel and ActiveArea crop.
        for bits in [16u8, 24, 32] {
            let n = (w * h * u32::from(channels)) as usize;
            let raw: Vec<f32> = (0..n).map(|i| ((i * 53) % 500) as f32 / 250.0).collect();
            let q = |v: f32| match bits {
                16 => f16_to_f32(f32_to_f16_bits(v)),
                24 => f24_to_f32(f32_to_f24_bits(v)),
                _ => v,
            };
            let lin = DngLinearBuffer {
                width: w,
                height: h,
                channels,
                bit_depth: BitDepth::new(bits).unwrap(),
                sample_format: DngSampleFormat::IeeeFloat,
                capabilities: dummy_caps(bits),
                samples: DngLinearSamples::F32(raw.clone()),
            };
            let mut meta = DngMetadata::from_linear(&lin).unwrap();
            meta.active_area = Some([1, 2, 7, 11]);
            meta.white_level = Some([2.5; 4]);
            let bytes = encode_dng_payload(
                &DngPayload::Linear(lin),
                &meta,
                &DngWriteOptions {
                    endianness: DngEndianness::Big,
                    compression: DngCompression::Deflate,
                    tiff_predictor: 3,
                    tile_size: Some((5, 4)),
                    ..DngWriteOptions::default()
                },
                &budget,
            )
            .unwrap();
            let d = decode_dng_any_with_simd(&bytes, &budget, true).unwrap();
            let DngPayload::Linear(got) = d.payload else {
                panic!("expected Linear");
            };
            assert_eq!((got.width, got.height, got.channels), (9, 6, channels));
            let DngLinearSamples::F32(gs) = got.samples else {
                panic!("expected F32");
            };
            let mut exp = Vec::new();
            let c = channels as usize;
            for y in 1..7usize {
                for x in 2..11usize {
                    for k in 0..c {
                        exp.push(q(raw[(y * w as usize + x) * c + k]));
                    }
                }
            }
            assert_eq!(f32_bits(&gs), f32_bits(&exp));
            assert!((d.metadata.white_level.unwrap()[0] - 2.5).abs() < 1e-4);
        }
    }

    // Sharp 1-pixel RGB checkerboard develops with ZERO CFA demosaicing bleed.
    let mut rgb = Vec::new();
    for y in 0..4usize {
        for x in 0..4usize {
            match (x + y) % 3 {
                0 => rgb.extend_from_slice(&[1.0f32, 0.0, 0.0]),
                1 => rgb.extend_from_slice(&[0.0, 1.0, 0.0]),
                _ => rgb.extend_from_slice(&[0.0, 0.0, 1.0]),
            }
        }
    }
    let lin_rgb = DngLinearBuffer {
        width: 4,
        height: 4,
        channels: 3,
        bit_depth: BitDepth::new(32).unwrap(),
        sample_format: DngSampleFormat::IeeeFloat,
        capabilities: dummy_caps(32),
        samples: DngLinearSamples::F32(rgb.clone()),
    };
    let meta_rgb = DngMetadata::from_linear(&lin_rgb).unwrap();
    let bytes_rgb = encode_dng_payload(
        &DngPayload::Linear(lin_rgb),
        &meta_rgb,
        &DngWriteOptions::default(),
        &budget,
    )
    .unwrap();
    let (sp, _, out) = decode_and_develop_dng(&bytes_rgb, None, &budget, true).unwrap();
    assert_eq!((sp.width, sp.height), (4, 4));
    let px = rgba_bytes_to_f32(&out);
    let m = libimg_raw::camera_wb_to_linear_srgb(
        &meta_rgb.color_matrix_1.unwrap(),
        meta_rgb.as_shot_neutral.unwrap(),
    )
    .unwrap();
    for i in 0..16 {
        let (r, g, b) = (rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
        let exp = [
            (m[0][0] * r + m[0][1] * g + m[0][2] * b).clamp(0.0, 1.0),
            (m[1][0] * r + m[1][1] * g + m[1][2] * b).clamp(0.0, 1.0),
            (m[2][0] * r + m[2][1] * g + m[2][2] * b).clamp(0.0, 1.0),
            1.0,
        ];
        assert_eq!(&px[i * 4..i * 4 + 4], &exp, "px {i}");
    }

    // 1-ch monochrome LinearRaw replicates into R=G=B with identity matrix/WB.
    let mono = DngLinearBuffer {
        width: 2,
        height: 2,
        channels: 1,
        bit_depth: BitDepth::new(16).unwrap(),
        sample_format: DngSampleFormat::Uint,
        capabilities: dummy_caps(16),
        samples: DngLinearSamples::U16(vec![0, 500, 1000, 250]),
    };
    let mut meta_mono = DngMetadata::from_linear(&mono).unwrap();
    meta_mono.white_level = Some([1000.0; 4]);
    let bytes_mono = encode_dng_payload(
        &DngPayload::Linear(mono),
        &meta_mono,
        &DngWriteOptions::default(),
        &budget,
    )
    .unwrap();
    let (_, _, out_m) = decode_and_develop_dng(&bytes_mono, None, &budget, false).unwrap();
    let pm = rgba_bytes_to_f32(&out_m);
    for (i, &v) in [0.0f32, 0.5, 1.0, 0.25].iter().enumerate() {
        for c in 0..3 {
            assert!(
                (pm[i * 4 + c] - v).abs() < 1e-5,
                "mono px {i} c={c}: got {} exp {v}",
                pm[i * 4 + c]
            );
        }
        assert_eq!(pm[i * 4 + 3], 1.0);
    }
}

#[test]
fn dng_metadata_masked_areas_crop_orientation_tone_curve_and_white_xy() {
    use libimg_raw::{
        DevelopParams, DngCameraProfile, ProfileToneCurve, decode_and_develop_dng, decode_dng_any,
        xy_to_camera_neutral,
    };

    let budget = ResourceBudget::default();
    // 10x8 raw with ActiveArea [2, 2, 8, 10] (8x6) and MaskedAreas [0, 0, 2, 10] + [2, 0, 8, 2].
    let (w, h) = (10u32, 8u32);
    let mut samples = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let phase = ((y & 1) * 2 + (x & 1)) as usize;
            let ob = [100u16, 120, 140, 160][phase];
            samples[(y * w + x) as usize] = if y >= 2 && x >= 2 { ob + 400 } else { ob };
        }
    }
    let mosaic =
        RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::new(16).unwrap(), samples).unwrap();
    let mut base_meta = DngMetadata::from_mosaic(&mosaic).unwrap();
    base_meta.active_area = Some([2, 2, 8, 10]);
    base_meta.black_level = Some([0.0; 4]);
    base_meta.white_level = Some([1000.0; 4]);
    let base_bytes = encode_dng(&mosaic, &base_meta, &DngWriteOptions::default()).unwrap();

    let tc = ProfileToneCurve::new(vec![
        [0.0, 0.0],
        [0.25, 0.10],
        [0.5, 0.55],
        [0.75, 0.90],
        [1.0, 1.0],
    ])
    .unwrap();
    assert!(!tc.is_identity());
    let lut = tc.build_lut().unwrap();
    let mut prev = -1.0f32;
    for i in 0..=1000 {
        let y = lut.sample(i as f32 / 1000.0);
        assert!(y >= prev - 1e-6 && (0.0..=1.0).contains(&y));
        prev = y;
    }

    let mut rich_meta = base_meta.clone();
    rich_meta.masked_areas = vec![[0, 0, 2, 10], [2, 0, 8, 2]];
    rich_meta.default_crop = Some([1, 1, 6, 4]);
    rich_meta.orientation = Some(6);
    rich_meta.profile_tone_curve = Some(tc.clone());

    for endianness in [DngEndianness::Little, DngEndianness::Big] {
        let rich_bytes = encode_dng(
            &mosaic,
            &rich_meta,
            &DngWriteOptions {
                endianness,
                ..DngWriteOptions::default()
            },
        )
        .unwrap();
        let any = decode_dng_any(&rich_bytes, &budget).unwrap();
        assert_eq!(any.metadata.masked_areas, rich_meta.masked_areas);
        assert_eq!(any.metadata.default_crop, Some([1, 1, 6, 4]));
        assert_eq!(any.metadata.orientation, Some(6));
        assert_eq!(any.metadata.profile_tone_curve.as_ref(), Some(&tc));
        assert_eq!(any.masked_black_level, Some([100.0, 120.0, 140.0, 160.0]));

        // Default decode_and_develop_dng is 100% bit-exact vs base DNG without the new tags.
        let (sp_b, _, out_b) = decode_and_develop_dng(&base_bytes, None, &budget, false).unwrap();
        let (sp_r, _, out_r) = decode_and_develop_dng(&rich_bytes, None, &budget, false).unwrap();
        assert_eq!(sp_b, sp_r);
        assert_eq!(out_b, out_r);

        // Opt-in masked-area black refinement lowers the developed pixels to match OB subtraction.
        let mut p_ob = DevelopParams::from_dng_metadata(&any.metadata, None).unwrap();
        p_ob.smart_raw.refine_black_from_masked_areas = true;
        let (_, _, out_ob) =
            decode_and_develop_dng(&rich_bytes, Some(&p_ob), &budget, false).unwrap();
        let mut p_exp = DevelopParams::from_dng_metadata(&base_meta, None).unwrap();
        p_exp.black_level = [100.0, 120.0, 140.0, 160.0];
        let (_, _, out_exp) =
            decode_and_develop_dng(&base_bytes, Some(&p_exp), &budget, false).unwrap();
        assert_eq!(out_ob, out_exp);
        assert_ne!(out_ob, out_b);

        // Opt-in default crop outputs exact [1, 1, 6, 4] sub-rectangle of the 8x6 developed frame.
        let mut p_crop = DevelopParams::from_dng_metadata(&any.metadata, None).unwrap();
        p_crop.smart_raw.apply_default_crop = true;
        let (sp_c, _, out_c) =
            decode_and_develop_dng(&rich_bytes, Some(&p_crop), &budget, false).unwrap();
        assert_eq!((sp_c.width, sp_c.height), (6, 4));
        for y in 0..4usize {
            let src_off = ((y + 1) * 8 + 1) * 16;
            let dst_off = y * 6 * 16;
            assert_eq!(
                &out_c[dst_off..dst_off + 6 * 16],
                &out_b[src_off..src_off + 6 * 16]
            );
        }

        // Opt-in ProfileToneCurve modifies output (and identity curve stays bit-exact).
        let mut p_tc = DevelopParams::from_dng_metadata(&any.metadata, None).unwrap();
        p_tc.smart_raw.apply_profile_tone_curve = true;
        let (_, _, out_tc) =
            decode_and_develop_dng(&rich_bytes, Some(&p_tc), &budget, false).unwrap();
        assert_ne!(out_tc, out_b);
        assert!(rgba_bytes_to_f32(&out_tc).iter().all(|v| v.is_finite()));
    }

    // DCP binary + TOML roundtrip preserves ProfileToneCurve.
    let dcp = DngCameraProfile {
        tone_curve: Some(tc.clone()),
        ..DngCameraProfile::default()
    };
    let dcp_bin = dcp.to_dcp_bytes().unwrap();
    assert_eq!(
        DngCameraProfile::from_dcp_bytes(&dcp_bin, &budget)
            .unwrap()
            .tone_curve,
        Some(tc.clone())
    );
    let dcp_toml = dcp.to_toml_string().unwrap();
    assert_eq!(
        DngCameraProfile::from_toml_str(&dcp_toml)
            .unwrap()
            .tone_curve,
        Some(tc)
    );

    // AsShotWhiteXY (50729) roundtrip & fallback when AsShotNeutral is absent.
    let mut xy_meta = base_meta.clone();
    xy_meta.as_shot_neutral = None;
    xy_meta.as_shot_white_xy = Some([0.3127, 0.3290]);
    xy_meta.color_matrix_1 = Some([[0.8, -0.1, 0.0], [0.0, 1.0, 0.0], [0.0, -0.1, 0.9]]);
    let xy_bytes = encode_dng(&mosaic, &xy_meta, &DngWriteOptions::default()).unwrap();
    let xy_dec = preflight_dng_source(&SliceSource::new(&xy_bytes), &budget).unwrap();
    assert_eq!(xy_dec.as_shot_neutral, None);
    let got_xy = xy_dec.as_shot_white_xy.unwrap();
    assert!((got_xy[0] - 0.3127).abs() < 1e-4 && (got_xy[1] - 0.3290).abs() < 1e-4);
    let p_xy = DevelopParams::from_dng_metadata(&xy_dec, None).unwrap();
    assert_eq!(
        p_xy.as_shot_neutral,
        xy_to_camera_neutral(got_xy, &xy_dec.color_matrix_1.unwrap()).unwrap()
    );

    // RATIONAL and lone DefaultCropOrigin/DefaultCropSize + out-of-range Orientation ignored on decode.
    let base_tags = || {
        vec![
            (256, 4, 1, 8u32.to_le_bytes().to_vec()),
            (257, 4, 1, 6u32.to_le_bytes().to_vec()),
            (258, 3, 1, 8u16.to_le_bytes().to_vec()),
            (259, 3, 1, 1u16.to_le_bytes().to_vec()),
            (262, 3, 1, 34892u16.to_le_bytes().to_vec()),
            (277, 3, 1, 1u16.to_le_bytes().to_vec()),
            (278, 4, 1, 6u32.to_le_bytes().to_vec()),
            (50706, 1, 4, vec![1, 4, 0, 0]),
        ]
    };
    let strip = vec![128u8; 48];
    let mut t1 = base_tags();
    t1.push((274, 3, 1, 99u16.to_le_bytes().to_vec()));
    let rat_origin: Vec<u8> = [2u32, 1, 1, 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    t1.push((50719, 5, 2, rat_origin));
    let m1 = preflight_dng_source(
        &SliceSource::new(&build_le_dng_with_tags(t1, &strip)),
        &budget,
    )
    .unwrap();
    assert_eq!(m1.default_crop, Some([2, 1, 6, 5]));
    assert_eq!(m1.orientation, None);

    let mut t2 = base_tags();
    let short_size: Vec<u8> = [5u16, 4].into_iter().flat_map(u16::to_le_bytes).collect();
    t2.push((50720, 3, 2, short_size));
    let m2 = preflight_dng_source(
        &SliceSource::new(&build_le_dng_with_tags(t2, &strip)),
        &budget,
    )
    .unwrap();
    assert_eq!(m2.default_crop, Some([0, 0, 5, 4]));
}

#[test]
fn dng_malicious_float_linear_predictor_metadata_and_encode_budgets() {
    use libimg_io::deflate::{CompressionLevel, compress_zlib};
    use libimg_raw::{
        DngFloatMosaic, DngLinearBuffer, DngLinearSamples, DngPayload, DngSampleFormat,
        MAX_MASKED_AREAS, ProfileToneCurve, decode_dng_any, encode_dng_payload,
        encode_dng_with_budget,
    };

    let budget = ResourceBudget::default();
    let mk_lin = |extra: Vec<(u16, u16, u32, Vec<u8>)>, strip: &[u8]| {
        let mut tags = vec![
            (256, 4, 1, 4u32.to_le_bytes().to_vec()),
            (257, 4, 1, 4u32.to_le_bytes().to_vec()),
            (262, 3, 1, 34892u16.to_le_bytes().to_vec()),
            (278, 4, 1, 4u32.to_le_bytes().to_vec()),
            (50706, 1, 4, vec![1, 4, 0, 0]),
        ];
        tags.extend(extra);
        build_le_dng_with_tags(tags, strip)
    };
    let u16s = |xs: &[u16]| xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let u32s = |xs: &[u32]| xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let f32s = |xs: &[f32]| xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();

    // LinearRaw SamplesPerPixel not in {1, 3}.
    for bad_spp in [0u16, 2, 4] {
        let b = mk_lin(
            vec![(258, 3, 1, u16s(&[8])), (277, 3, 1, u16s(&[bad_spp]))],
            &[0u8; 64],
        );
        assert!(matches!(
            decode_dng_any(&b, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // Non-uniform / unsupported SampleFormat and BitsPerSample.
    for extra in [
        vec![
            (258, 3, 1, u16s(&[16])),
            (277, 3, 1, u16s(&[1])),
            (339, 3, 1, u16s(&[2])),
        ],
        vec![
            (258, 3, 3, u16s(&[16, 16, 16])),
            (277, 3, 1, u16s(&[3])),
            (339, 3, 3, u16s(&[1, 3, 1])),
        ],
        vec![(258, 3, 3, u16s(&[8, 16, 8])), (277, 3, 1, u16s(&[3]))],
        vec![
            (258, 3, 1, u16s(&[8])),
            (277, 3, 1, u16s(&[1])),
            (339, 3, 1, u16s(&[3])),
        ],
        vec![
            (258, 3, 1, u16s(&[12])),
            (277, 3, 1, u16s(&[1])),
            (339, 3, 1, u16s(&[3])),
        ],
        vec![
            (258, 3, 1, u16s(&[64])),
            (277, 3, 1, u16s(&[1])),
            (339, 3, 1, u16s(&[3])),
        ],
    ] {
        assert!(decode_dng_any(&mk_lin(extra, &[0u8; 256]), &budget).is_err());
    }

    // Predictor=3 Deflate stream whose decompressed size != 4 * 4 * 1 * 4 (64).
    for bad_len in [0usize, 63, 65, 128] {
        let z = compress_zlib(&vec![0u8; bad_len], CompressionLevel::Default);
        let b = mk_lin(
            vec![
                (258, 3, 1, u16s(&[32])),
                (259, 3, 1, u16s(&[8])),
                (277, 3, 1, u16s(&[1])),
                (317, 3, 1, u16s(&[3])),
                (339, 3, 1, u16s(&[3])),
            ],
            &z,
        );
        assert!(decode_dng_any(&b, &budget).is_err(), "bad_len={bad_len}");
    }

    // Malicious MaskedAreas (50830).
    let too_many: Vec<u32> = vec![0; (MAX_MASKED_AREAS + 1) * 4];
    for (cnt, vals) in [
        (3u32, u32s(&[0, 0, 1])),
        (4, u32s(&[0, 0, 2, 4])), // overlaps ActiveArea [1, 0, 4, 4]
        (4, u32s(&[0, 0, 1, 5])), // OOB right
        (4, u32s(&[1, 0, 1, 4])), // empty/inverted
        (8, u32s(&[0, 0, 1, 3, 0, 2, 1, 4])), // mutually overlapping
        (too_many.len() as u32, u32s(&too_many)),
    ] {
        let b = mk_lin(
            vec![
                (258, 3, 1, u16s(&[8])),
                (277, 3, 1, u16s(&[1])),
                (50829, 4, 4, u32s(&[1, 0, 4, 4])),
                (50830, 4, cnt, vals),
            ],
            &[0u8; 16],
        );
        assert!(decode_dng_any(&b, &budget).is_err());
    }

    // Malicious ProfileToneCurve (50940) and AsShotWhiteXY (50729).
    for bad_tc in [
        vec![0.0f32, 0.0],
        vec![0.0, 0.0, 1.0],
        vec![0.0, 0.0, 0.5, 0.5, 0.5, 0.6, 1.0, 1.0],
        vec![0.0, 0.0, 0.6, 0.5, 0.4, 0.6, 1.0, 1.0],
        vec![0.0, 0.0, f32::NAN, 0.5, 1.0, 1.0],
        vec![-0.1, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 1.1, 1.0],
        vec![0.0, 0.0, 1.0, 1.5],
    ] {
        assert!(ProfileToneCurve::from_flat(&bad_tc).is_err());
        let b = mk_lin(
            vec![
                (258, 3, 1, u16s(&[8])),
                (277, 3, 1, u16s(&[1])),
                (50940, 11, bad_tc.len() as u32, f32s(&bad_tc)),
            ],
            &[0u8; 16],
        );
        assert!(decode_dng_any(&b, &budget).is_err());
    }
    // Wrong field type for 50940.
    let bad_tc_ty = mk_lin(
        vec![
            (258, 3, 1, u16s(&[8])),
            (277, 3, 1, u16s(&[1])),
            (50940, 4, 4, u32s(&[0, 0, 1, 1])),
        ],
        &[0u8; 16],
    );
    assert!(decode_dng_any(&bad_tc_ty, &budget).is_err());

    for bad_xy in [[0u32, 1, 0, 1], [6, 10, 5, 10], [1, 0, 1, 2]] {
        let b = mk_lin(
            vec![
                (258, 3, 1, u16s(&[8])),
                (277, 3, 1, u16s(&[1])),
                (50729, 5, 2, u32s(&bad_xy)),
            ],
            &[0u8; 16],
        );
        assert!(decode_dng_any(&b, &budget).is_err());
    }

    // Zero-dim and variant-mismatch encode rejected.
    let zero_f = DngFloatMosaic {
        width: 0,
        height: 4,
        pattern: CfaPattern::Rggb,
        bit_depth: BitDepth::new(32).unwrap(),
        capabilities: dummy_caps(32),
        samples: Vec::new(),
    };
    assert!(
        encode_dng_payload(
            &DngPayload::CfaF32(zero_f),
            &DngMetadata::default(),
            &DngWriteOptions::default(),
            &budget,
        )
        .is_err()
    );
    let mismatch = DngLinearBuffer {
        width: 2,
        height: 2,
        channels: 1,
        bit_depth: BitDepth::new(16).unwrap(),
        sample_format: DngSampleFormat::IeeeFloat,
        capabilities: dummy_caps(16),
        samples: DngLinearSamples::U16(vec![0; 4]),
    };
    assert!(
        encode_dng_payload(
            &DngPayload::Linear(mismatch),
            &DngMetadata::default(),
            &DngWriteOptions::default(),
            &budget,
        )
        .is_err()
    );

    // Oversized encode_dng_with_budget / encode_dng_payload rejected with LiveBytes.
    for bits in [12u8, 16] {
        let mos = synth_mosaic(64, 32, CfaPattern::Rggb, bits);
        let mut meta = DngMetadata::from_mosaic(&mos).unwrap();
        meta.orientation = Some(9);
        assert!(encode_dng(&mos, &meta, &DngWriteOptions::default()).is_err());
        meta.orientation = None;
        let mosaic_bytes = (mos.samples.len() as u64) * 2;
        let tight = ResourceBudget {
            max_live_bytes: mosaic_bytes + 64,
            ..ResourceBudget::default()
        };
        for (compression, tiff_predictor) in [
            (DngCompression::Uncompressed, 1),
            (DngCompression::Deflate, 2),
            (DngCompression::LosslessJpeg, 1),
        ] {
            let opts = DngWriteOptions {
                compression,
                tiff_predictor,
                ..DngWriteOptions::default()
            };
            assert!(matches!(
                encode_dng_with_budget(&mos, &meta, &opts, &tight),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::LiveBytes,
                    ..
                })
            ));
            let ok = encode_dng_with_budget(&mos, &meta, &opts, &budget).unwrap();
            assert_eq!(ok, encode_dng(&mos, &meta, &opts).unwrap());
        }
    }
    let fm = DngFloatMosaic {
        width: 32,
        height: 16,
        pattern: CfaPattern::Rggb,
        bit_depth: BitDepth::new(32).unwrap(),
        capabilities: dummy_caps(32),
        samples: (0..512).map(|i| i as f32 / 512.0).collect(),
    };
    let fm_meta = DngMetadata::from_float_mosaic(&fm).unwrap();
    let tight_f = ResourceBudget {
        max_live_bytes: 512 * 4 + 1024,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        encode_dng_payload(
            &DngPayload::CfaF32(fm),
            &fm_meta,
            &DngWriteOptions {
                compression: DngCompression::Deflate,
                tiff_predictor: 3,
                ..DngWriteOptions::default()
            },
            &tight_f,
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
}

#[test]
fn dng_opcodes_gain_map_and_vignette_simd_bit_exact() {
    use libimg_raw::{
        DngOpcode, GainMapOpcode, OpcodeAreaSpec, OpcodeEntry, OpcodeFlags, OpcodeImage,
        OpcodeList, OpcodePolicy, apply_opcode_list, apply_opcode_list_with_simd,
    };

    let budget = ResourceBudget::default();
    let (w, h) = (37u32, 19u32);
    for planes in [1u32, 2, 3] {
        let data: Vec<f32> = (0..(w * h * planes) as usize)
            .map(|i| ((i * 29 + 7) % 1000) as f32 / 1000.0)
            .collect();
        let vig = OpcodeList {
            entries: vec![OpcodeEntry::new(
                DngOpcode::FixVignetteRadial {
                    coeffs: [0.35, -0.12, 0.08, -0.02, 0.01],
                    cx: 0.47,
                    cy: 0.53,
                },
                OpcodeFlags::default(),
            )],
        };
        let mut a = OpcodeImage::new(w, h, planes, data.clone()).unwrap();
        let mut b = OpcodeImage::new(w, h, planes, data.clone()).unwrap();
        apply_opcode_list(&mut a, &vig, OpcodePolicy::default(), &budget).unwrap();
        apply_opcode_list_with_simd(&mut b, &vig, OpcodePolicy::default(), &budget, true).unwrap();
        assert_eq!(f32_bits(&a.data), f32_bits(&b.data), "vig planes={planes}");

        for (rp, cp, mp, mh, mv) in [
            (1u32, 1u32, 1u32, 5u32, 4u32),
            (2, 2, 1, 5, 4),
            (1, 1, planes, 4, 3),
            (1, 1, 1, 1, 1),
        ] {
            let gains: Vec<f32> = (0..(mv * mh * mp) as usize)
                .map(|i| 0.8 + ((i * 17) % 50) as f32 * 0.02)
                .collect();
            let gm = OpcodeList {
                entries: vec![OpcodeEntry::new(
                    DngOpcode::GainMap(GainMapOpcode {
                        area: OpcodeAreaSpec {
                            top: 1,
                            left: 2,
                            bottom: h - 1,
                            right: w - 1,
                            plane: 0,
                            planes,
                            row_pitch: rp,
                            col_pitch: cp,
                        },
                        map_points_v: mv,
                        map_points_h: mh,
                        map_spacing_v: 0.25,
                        map_spacing_h: 0.2,
                        map_origin_v: 0.1,
                        map_origin_h: 0.05,
                        map_planes: mp,
                        gains,
                    }),
                    OpcodeFlags::default(),
                )],
            };
            let mut ga = OpcodeImage::new(w, h, planes, data.clone()).unwrap();
            let mut gb = OpcodeImage::new(w, h, planes, data.clone()).unwrap();
            apply_opcode_list(&mut ga, &gm, OpcodePolicy::default(), &budget).unwrap();
            apply_opcode_list_with_simd(&mut gb, &gm, OpcodePolicy::default(), &budget, true)
                .unwrap();
            assert_eq!(
                f32_bits(&ga.data),
                f32_bits(&gb.data),
                "gm planes={planes} rp={rp} cp={cp} mp={mp} {mh}x{mv}"
            );
        }
    }
}

#[test]
fn m18_w3_wave2_carry_forwards() {
    use libimg_raw::{
        CameraProfile, DevelopParams, DngFloatMosaic, DngLinearBuffer, DngLinearSamples, DngOpcode,
        DngPayload, DngSampleFormat, GainMapOpcode, OpcodeAreaSpec, OpcodeEntry, OpcodeFlags,
        OpcodeImage, OpcodeList, OpcodePolicy, apply_opcode_list, apply_opcode_list_with_simd,
        decode_dng_any, decode_dng_any_source, encode_dng_payload,
    };

    let budget = ResourceBudget::default();
    let u16_le = |v: u16| v.to_le_bytes().to_vec();
    let u16s_le = |vs: &[u16]| -> Vec<u8> { vs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let u32_le = |v: u32| v.to_le_bytes().to_vec();
    let rats_le = |rs: &[(u32, u32)]| -> Vec<u8> {
        rs.iter()
            .flat_map(|&(n, d)| [n.to_le_bytes(), d.to_le_bytes()].concat())
            .collect()
    };

    // P2-1: SampleFormat (339) and BitsPerSample (258) reject count != 1 && != spp BEFORE
    // reading the tag payload, and non-uniform spp=3 errors do not dump full `{vals:?}`.
    let strip_rgb = vec![0u8; 4 * 4 * 3 * 2];
    let base_lin_tags = |extra: Vec<(u16, u16, u32, Vec<u8>)>| {
        let mut t = vec![
            (256, 4, 1, u32_le(4)),
            (257, 4, 1, u32_le(4)),
            (259, 3, 1, u16_le(1)),
            (262, 3, 1, u16_le(34892)),
            (277, 3, 1, u16_le(3)),
            (278, 4, 1, u32_le(4)),
            (50706, 1, 4, vec![1, 4, 0, 0]),
        ];
        t.extend(extra);
        t
    };
    let huge_count = 1_000_000u32;
    let huge_payload = vec![0u8; (huge_count as usize) * 2];
    for bad_tag in [339u16, 258u16] {
        let mut extra = vec![(bad_tag, 3, huge_count, huge_payload.clone())];
        if bad_tag == 339 {
            extra.push((258, 3, 1, u16_le(16)));
        }
        let dng = build_le_dng_with_tags(base_lin_tags(extra), &strip_rgb);
        let metered = MeteredSource::new(SliceSource::new(&dng));
        let err = decode_dng_any_source(&metered, &budget).unwrap_err();
        assert!(
            matches!(err, ImgError::MalformedContainer { .. }),
            "{err:?}"
        );
        assert!(
            metered.meter().bytes_read() < 4096,
            "tag {bad_tag} read {} bytes before rejecting count",
            metered.meter().bytes_read()
        );
        // Also count=2 for spp=3.
        let mut extra2 = vec![(bad_tag, 3, 2, u16s_le(&[1, 1]))];
        if bad_tag == 339 {
            extra2.push((258, 3, 1, u16_le(16)));
        }
        let dng2 = build_le_dng_with_tags(base_lin_tags(extra2), &strip_rgb);
        assert!(matches!(
            decode_dng_any(&dng2, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
    }
    let sf_mismatch = build_le_dng_with_tags(
        base_lin_tags(vec![
            (258, 3, 1, u16_le(16)),
            (339, 3, 3, u16s_le(&[1, 3, 1])),
        ]),
        &strip_rgb,
    );
    let sf_msg = decode_dng_any(&sf_mismatch, &budget)
        .unwrap_err()
        .to_string();
    assert!(
        sf_msg.contains("first=1, found=3") && !sf_msg.contains("[1, 3, 1]"),
        "{sf_msg}"
    );
    let bps_mismatch = build_le_dng_with_tags(
        base_lin_tags(vec![(258, 3, 3, u16s_le(&[16, 8, 16]))]),
        &strip_rgb,
    );
    let bps_msg = decode_dng_any(&bps_mismatch, &budget)
        .unwrap_err()
        .to_string();
    assert!(
        bps_msg.contains("first=16, found=8") && !bps_msg.contains("[16, 8, 16]"),
        "{bps_msg}"
    );

    // P2-2: DevelopParams::from_dng_metadata gates fallback black/white on Uint only.
    let profile = CameraProfile {
        id: "test_int".to_owned(),
        make: "Test".to_owned(),
        model: "Cam".to_owned(),
        unique_camera_model: None,
        cfa_pattern: CfaPattern::Rggb,
        xtrans_pattern: None,
        bit_depth: 14,
        black_level: [512.0; 4],
        white_level: [15360.0; 4],
        as_shot_neutral: [0.5, 1.0, 0.75],
        calibration_illuminant1: 21,
        color_matrix_1: [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
    };
    let float_meta = DngMetadata {
        sample_format: DngSampleFormat::IeeeFloat,
        bit_depth: BitDepth::new(32).unwrap(),
        black_level: None,
        white_level: None,
        as_shot_neutral: None,
        color_matrix_1: None,
        ..DngMetadata::default()
    };
    let fp = DevelopParams::from_dng_metadata(&float_meta, Some(&profile)).unwrap();
    assert_eq!(fp.black_level, [0.0; 4]);
    assert_eq!(fp.white_level, [1.0; 4]);
    assert_eq!(fp.as_shot_neutral, profile.as_shot_neutral);
    assert_eq!(fp.color_matrix_1, profile.color_matrix_1);
    let uint_meta = DngMetadata {
        sample_format: DngSampleFormat::Uint,
        bit_depth: BitDepth::new(14).unwrap(),
        black_level: None,
        white_level: None,
        ..DngMetadata::default()
    };
    let up = DevelopParams::from_dng_metadata(&uint_meta, Some(&profile)).unwrap();
    assert_eq!(up.black_level, [512.0; 4]);
    assert_eq!(up.white_level, [15360.0; 4]);

    // P2-3: GainMap with huge col_pitch (0x8000_0000) and planes 2/3 applies gain to col 0 only.
    for planes in [2u32, 3] {
        let (w, h) = (4u32, 2u32);
        let data = vec![0.25f32; (w * h * planes) as usize];
        let gm = OpcodeList {
            entries: vec![OpcodeEntry::new(
                DngOpcode::GainMap(GainMapOpcode {
                    area: OpcodeAreaSpec {
                        top: 0,
                        left: 1,
                        bottom: h,
                        right: w,
                        plane: 0,
                        planes,
                        row_pitch: 1,
                        col_pitch: 0x8000_0000,
                    },
                    map_points_v: 1,
                    map_points_h: 1,
                    map_spacing_v: 1.0,
                    map_spacing_h: 1.0,
                    map_origin_v: 0.0,
                    map_origin_h: 0.0,
                    map_planes: 1,
                    gains: vec![2.0],
                }),
                OpcodeFlags::default(),
            )],
        };
        let mut a = OpcodeImage::new(w, h, planes, data.clone()).unwrap();
        let mut b = OpcodeImage::new(w, h, planes, data).unwrap();
        apply_opcode_list(&mut a, &gm, OpcodePolicy::default(), &budget).unwrap();
        apply_opcode_list_with_simd(&mut b, &gm, OpcodePolicy::default(), &budget, true).unwrap();
        assert_eq!(f32_bits(&a.data), f32_bits(&b.data));
        let p = planes as usize;
        for y in 0..(h as usize) {
            for x in 0..(w as usize) {
                let want = if x == 1 { 0.5 } else { 0.25 };
                for c in 0..p {
                    assert_eq!(a.data[(y * (w as usize) + x) * p + c], want);
                }
            }
        }
    }

    // P3-1: 3-ch LinearRaw masked_black_level[3] matches green (mean(1)), not blue (mean(2)).
    let (lw, lh) = (4u32, 4u32);
    let mut lin_px = vec![0u16; (lw * lh * 3) as usize];
    for y in 0..4usize {
        for x in 0..4usize {
            let i = (y * 4 + x) * 3;
            if y == 0 {
                lin_px[i..i + 3].copy_from_slice(&[100, 200, 300]);
            } else {
                lin_px[i..i + 3].copy_from_slice(&[1000, 2000, 3000]);
            }
        }
    }
    let lin_buf = DngLinearBuffer {
        width: lw,
        height: lh,
        channels: 3,
        bit_depth: BitDepth::new(16).unwrap(),
        sample_format: DngSampleFormat::Uint,
        capabilities: dummy_caps(16),
        samples: DngLinearSamples::U16(lin_px),
    };
    let lin_meta = DngMetadata {
        width: lw,
        height: lh,
        is_linear_raw: true,
        samples_per_pixel: 3,
        bit_depth: BitDepth::new(16).unwrap(),
        active_area: Some([1, 0, 4, 4]),
        masked_areas: vec![[0, 0, 1, 4]],
        ..DngMetadata::default()
    };
    let lin_dng = encode_dng_payload(
        &DngPayload::Linear(lin_buf),
        &lin_meta,
        &DngWriteOptions::default(),
        &budget,
    )
    .unwrap();
    let lin_dec = decode_dng_any(&lin_dng, &budget).unwrap();
    assert_eq!(
        lin_dec.masked_black_level,
        Some([100.0, 200.0, 300.0, 200.0])
    );

    // P3-2(a): IeeeFloat WhiteLevel = 5e-5 does not snap to 0; 1.0 stays exact.
    let fm = DngFloatMosaic {
        width: 8,
        height: 8,
        pattern: CfaPattern::Rggb,
        bit_depth: BitDepth::new(32).unwrap(),
        capabilities: dummy_caps(32),
        samples: (0..64).map(|i| (i as f32) * 1e-6).collect(),
    };
    for wl in [5e-5_f32, 1.0_f32] {
        let m = DngMetadata {
            width: 8,
            height: 8,
            sample_format: DngSampleFormat::IeeeFloat,
            bit_depth: BitDepth::new(32).unwrap(),
            black_level: Some([0.0; 4]),
            white_level: Some([wl; 4]),
            ..DngMetadata::default()
        };
        let enc = encode_dng_payload(
            &DngPayload::CfaF32(fm.clone()),
            &m,
            &DngWriteOptions::default(),
            &budget,
        )
        .unwrap();
        let dec = decode_dng_any(&enc, &budget).unwrap();
        let got = dec.metadata.white_level.unwrap()[0];
        assert!((got - wl).abs() <= 1e-9, "wl={wl} got={got}");
    }

    // P3-2(b): fractional RATIONAL DefaultCrop origin+size sum clamp (0.5 + 7.5 on 8x8).
    let strip8 = vec![0u8; 8 * 8 * 2];
    let mk_crop_dng = |orig: [(u32, u32); 2], sz: [(u32, u32); 2]| {
        build_le_dng_with_tags(
            vec![
                (256, 4, 1, u32_le(8)),
                (257, 4, 1, u32_le(8)),
                (258, 3, 1, u16_le(16)),
                (259, 3, 1, u16_le(1)),
                (262, 3, 1, u16_le(32803)),
                (278, 4, 1, u32_le(8)),
                (33421, 3, 2, u16s_le(&[2, 2])),
                (33422, 1, 4, vec![0, 1, 1, 2]),
                (50706, 1, 4, vec![1, 4, 0, 0]),
                (50719, 5, 2, rats_le(&orig)),
                (50720, 5, 2, rats_le(&sz)),
            ],
            &strip8,
        )
    };
    let c1 = decode_dng(&mk_crop_dng([(1, 2), (1, 2)], [(15, 2), (15, 2)]), &budget).unwrap();
    assert_eq!(c1.metadata.default_crop, Some([1, 1, 7, 7]));
    let c2 = decode_dng(&mk_crop_dng([(15, 2), (15, 2)], [(1, 2), (1, 2)]), &budget).unwrap();
    assert_eq!(c2.metadata.default_crop, Some([7, 7, 1, 1]));
    assert!(decode_dng(&mk_crop_dng([(1, 2), (0, 1)], [(8, 1), (8, 1)]), &budget).is_err());
    // Slightly OOB fractional DefaultCrop that would round down to `limit = 8` must fail.
    assert!(decode_dng(&mk_crop_dng([(0, 1), (0, 1)], [(42, 5), (8, 1)]), &budget).is_err());
    assert!(decode_dng(&mk_crop_dng([(2, 5), (0, 1)], [(8, 1), (8, 1)]), &budget).is_err());
    assert!(decode_dng(&mk_crop_dng([(0, 1), (1, 10)], [(8, 1), (8, 1)]), &budget).is_err());
    assert!(decode_dng(&mk_crop_dng([(1, 0), (0, 1)], [(4, 1), (4, 1)]), &budget).is_err());

    // P3-2(c): DngWriteOptions::simd_enabled is byte-identical to false for uint & float encode.
    for bits in [8u8, 16] {
        let mos = synth_mosaic(37, 13, CfaPattern::Rggb, bits);
        let meta = synth_meta(37, 13, CfaPattern::Rggb, bits);
        for endianness in [DngEndianness::Little, DngEndianness::Big] {
            for pred in [1u16, 2] {
                let mk = |simd_enabled| DngWriteOptions {
                    compression: DngCompression::Deflate,
                    tiff_predictor: pred,
                    endianness,
                    simd_enabled,
                    ..DngWriteOptions::default()
                };
                assert_eq!(
                    encode_dng(&mos, &meta, &mk(false)).unwrap(),
                    encode_dng(&mos, &meta, &mk(true)).unwrap(),
                    "uint bits={bits} {endianness:?} pred={pred}"
                );
            }
        }
    }
    let f_samples: Vec<f32> = (0..(37 * 11))
        .map(|i| ((i * 73 + 19) % 4096) as f32 / 4096.0)
        .collect();
    for bits in [16u8, 24, 32] {
        let fmos = DngFloatMosaic {
            width: 37,
            height: 11,
            pattern: CfaPattern::Rggb,
            bit_depth: BitDepth::new(bits).unwrap(),
            capabilities: dummy_caps(bits),
            samples: f_samples.clone(),
        };
        let fmeta = DngMetadata {
            width: 37,
            height: 11,
            sample_format: DngSampleFormat::IeeeFloat,
            bit_depth: BitDepth::new(bits).unwrap(),
            ..DngMetadata::default()
        };
        for endianness in [DngEndianness::Little, DngEndianness::Big] {
            let preds: &[u16] = if bits == 24 { &[1, 3] } else { &[1, 2, 3] };
            for &pred in preds {
                let mk = |simd_enabled| DngWriteOptions {
                    compression: DngCompression::Deflate,
                    tiff_predictor: pred,
                    endianness,
                    simd_enabled,
                    ..DngWriteOptions::default()
                };
                assert_eq!(
                    encode_dng_payload(
                        &DngPayload::CfaF32(fmos.clone()),
                        &fmeta,
                        &mk(false),
                        &budget
                    )
                    .unwrap(),
                    encode_dng_payload(
                        &DngPayload::CfaF32(fmos.clone()),
                        &fmeta,
                        &mk(true),
                        &budget
                    )
                    .unwrap(),
                    "float bits={bits} {endianness:?} pred={pred}"
                );
            }
        }
    }

    // P3-3: LJPEG SOF3 error text reflects allow_three_comp.
    let mk_sof3 = |nf: u8| -> Vec<u8> {
        let mut s = vec![0xFF, 0xD8, 0xFF, 0xC3];
        let len = (8 + 3 * usize::from(nf)) as u16;
        s.extend_from_slice(&len.to_be_bytes());
        s.push(16); // precision
        s.extend_from_slice(&4u16.to_be_bytes());
        s.extend_from_slice(&4u16.to_be_bytes());
        s.push(nf);
        for i in 0..nf {
            s.extend_from_slice(&[i + 1, 0x11, 0]);
        }
        s.extend_from_slice(&[0xFF, 0xD9]);
        s
    };
    let lin_sof5 = build_le_dng_with_tags(
        vec![
            (256, 4, 1, u32_le(4)),
            (257, 4, 1, u32_le(4)),
            (258, 3, 1, u16_le(16)),
            (259, 3, 1, u16_le(7)),
            (262, 3, 1, u16_le(34892)),
            (277, 3, 1, u16_le(3)),
            (278, 4, 1, u32_le(4)),
            (50706, 1, 4, vec![1, 4, 0, 0]),
        ],
        &mk_sof3(5),
    );
    let lin_err = decode_dng_any(&lin_sof5, &budget).unwrap_err().to_string();
    assert!(lin_err.contains("1, 2, 3, or 4"), "{lin_err}");
    let cfa_sof3 = build_le_dng_with_tags(
        vec![
            (256, 4, 1, u32_le(4)),
            (257, 4, 1, u32_le(4)),
            (258, 3, 1, u16_le(16)),
            (259, 3, 1, u16_le(7)),
            (262, 3, 1, u16_le(32803)),
            (278, 4, 1, u32_le(4)),
            (33421, 3, 2, u16s_le(&[2, 2])),
            (33422, 1, 4, vec![0, 1, 1, 2]),
            (50706, 1, 4, vec![1, 4, 0, 0]),
        ],
        &mk_sof3(3),
    );
    let cfa_err = decode_dng(&cfa_sof3, &budget).unwrap_err().to_string();
    assert!(cfa_err.contains("1, 2, or 4"), "{cfa_err}");
}

#[test]
fn dng_xtrans_6x6_cfa_roundtrip_roi_develop_and_rejections() {
    use libimg_raw::{XTransPattern, decode_and_develop_dng, decode_dng_any};

    let budget = ResourceBudget::default();
    let (w, h) = (24u32, 18u32);
    let xp = XTransPattern::STANDARD.shifted(2, 5);
    assert_eq!(
        XTransPattern::from_rgb_bytes(&xp.to_rgb_bytes()).unwrap(),
        xp
    );
    let samples: Vec<u16> = (0..(w * h) as usize)
        .map(|i| ((i * 131 + 17) % 16384) as u16)
        .collect();
    let mos =
        RawMosaicBuffer::new_xtrans(w, h, xp, BitDepth::new(14).unwrap(), samples.clone()).unwrap();
    let mut meta = DngMetadata::from_mosaic(&mos).unwrap();
    meta.black_level = Some([512.0, 512.0, 512.0, 512.0]);
    meta.white_level = Some([16383.0; 4]);
    meta.as_shot_neutral = Some([0.55, 1.0, 0.65]);

    for opts in [
        DngWriteOptions::default(),
        DngWriteOptions {
            compression: DngCompression::LosslessJpeg,
            tile_size: Some((12, 6)),
            ..DngWriteOptions::default()
        },
        DngWriteOptions {
            compression: DngCompression::Deflate,
            tiff_predictor: 2,
            endianness: DngEndianness::Big,
            simd_enabled: true,
            ..DngWriteOptions::default()
        },
    ] {
        let bytes = encode_dng(&mos, &meta, &opts).unwrap();
        let dec = decode_dng(&bytes, &budget).unwrap();
        assert_eq!(dec.metadata.cfa_pattern, CfaPattern::XTrans6x6);
        assert_eq!(dec.metadata.xtrans_pattern, Some(xp));
        assert_eq!(dec.mosaic.xtrans_pattern(), Some(xp));
        assert_eq!(dec.mosaic.samples, samples);

        // Arbitrary-origin DNG ROI shifts the 6x6 X-Trans tile accurately.
        let (rx, ry, rw, rh) = (5u32, 7u32, 11u32, 9u32);
        let roi =
            decode_dng_roi_source(&SliceSource::new(&bytes), (rx, ry, rw, rh), &budget).unwrap();
        assert_eq!(roi.xtrans_pattern(), Some(xp.shifted(rx, ry)));
        for y in 0..rh {
            for x in 0..rw {
                assert_eq!(
                    roi.samples[(y * rw + x) as usize],
                    samples[((ry + y) * w + (rx + x)) as usize]
                );
            }
        }

        // Default develop selects XTransDirectional; safe and SIMD are bit-exact.
        let dev_safe = decode_and_develop_dng(&bytes, None, &budget, false).unwrap();
        let dev_simd = decode_and_develop_dng(&bytes, None, &budget, true).unwrap();
        assert_eq!(dev_safe.2, dev_simd.2);
    }

    // MaskedAreas on X-Trans DNG (phase-aligned to ActiveArea).
    let mut masked_px = vec![1000u16; (12 * 12) as usize];
    for y in 0..2usize {
        for x in 0..12usize {
            let xx = x % 6;
            let xy = (y + 6 - 2) % 6;
            masked_px[y * 12 + x] = match xp.rgb_index_at(xx, xy) {
                0 => 10,
                1 => 20 + (y as u16) * 5,
                _ => 40,
            };
        }
    }
    let mmos =
        RawMosaicBuffer::new_xtrans(12, 12, xp, BitDepth::new(14).unwrap(), masked_px).unwrap();
    let mut mmeta = DngMetadata::from_mosaic(&mmos).unwrap();
    mmeta.active_area = Some([2, 0, 12, 12]);
    mmeta.masked_areas = vec![[0, 0, 2, 12]];
    let mdng = encode_dng(&mmos, &mmeta, &DngWriteOptions::default()).unwrap();
    let mdec = decode_dng_any(&mdng, &budget).unwrap();
    assert_eq!(mdec.masked_black_level, Some([10.0, 20.0, 25.0, 40.0]));

    // Reject float 6x6 X-Trans, wrong CFAPattern count, and invalid CFARepeatPatternDim.
    let u16_le = |v: u16| v.to_le_bytes().to_vec();
    let u32_le = |v: u32| v.to_le_bytes().to_vec();
    let dim66 = [6u16.to_le_bytes(), 6u16.to_le_bytes()].concat();
    let float_xt = build_le_dng_with_tags(
        vec![
            (256, 4, 1, u32_le(6)),
            (257, 4, 1, u32_le(6)),
            (258, 3, 1, u16_le(32)),
            (259, 3, 1, u16_le(1)),
            (262, 3, 1, u16_le(32803)),
            (278, 4, 1, u32_le(6)),
            (339, 3, 1, u16_le(3)),
            (33421, 3, 2, dim66.clone()),
            (33422, 1, 36, xp.to_rgb_bytes().to_vec()),
            (50706, 1, 4, vec![1, 4, 0, 0]),
        ],
        &[0u8; 6 * 6 * 4],
    );
    assert!(matches!(
        decode_dng_any(&float_xt, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let short_xt = build_le_dng_with_tags(
        vec![
            (256, 4, 1, u32_le(6)),
            (257, 4, 1, u32_le(6)),
            (258, 3, 1, u16_le(16)),
            (259, 3, 1, u16_le(1)),
            (262, 3, 1, u16_le(32803)),
            (278, 4, 1, u32_le(6)),
            (33421, 3, 2, dim66),
            (33422, 1, 35, vec![0u8; 35]),
            (50706, 1, 4, vec![1, 4, 0, 0]),
        ],
        &[0u8; 6 * 6 * 2],
    );
    assert!(matches!(
        decode_dng(&short_xt, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    let bad_dim = build_le_dng_with_tags(
        vec![
            (256, 4, 1, u32_le(6)),
            (257, 4, 1, u32_le(6)),
            (258, 3, 1, u16_le(16)),
            (259, 3, 1, u16_le(1)),
            (262, 3, 1, u16_le(32803)),
            (278, 4, 1, u32_le(6)),
            (
                33421,
                3,
                2,
                [4u16.to_le_bytes(), 4u16.to_le_bytes()].concat(),
            ),
            (33422, 1, 16, vec![0u8; 16]),
            (50706, 1, 4, vec![1, 4, 0, 0]),
        ],
        &[0u8; 6 * 6 * 2],
    );
    assert!(matches!(
        decode_dng(&bad_dim, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[test]
fn dng_m18_w4_xtrans_black_repeat_dim_and_mono_linear_raw() {
    use libimg_raw::{DngLinearSamples, DngPayload, XTransPattern, decode_dng_any};

    let budget = ResourceBudget::default();
    let u16_le = |v: u16| v.to_le_bytes().to_vec();
    let u32_le = |v: u32| v.to_le_bytes().to_vec();
    let find_le_tag = |buf: &[u8], tag_id: u16| -> Option<(u16, u32, [u8; 4])> {
        let mut stack = vec![u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize];
        while let Some(off) = stack.pop() {
            if off == 0 {
                continue;
            }
            let n = u16::from_le_bytes(buf[off..off + 2].try_into().unwrap()) as usize;
            for i in 0..n {
                let e = &buf[off + 2 + i * 12..off + 14 + i * 12];
                let t = u16::from_le_bytes(e[0..2].try_into().unwrap());
                let ty = u16::from_le_bytes(e[2..4].try_into().unwrap());
                let cnt = u32::from_le_bytes(e[4..8].try_into().unwrap());
                let val: [u8; 4] = e[8..12].try_into().unwrap();
                if t == tag_id {
                    return Some((ty, cnt, val));
                }
                if t == 330 && cnt == 1 {
                    stack.push(u32::from_le_bytes(val) as usize);
                }
            }
        }
        None
    };

    let xp = XTransPattern::STANDARD.shifted(2, 1);
    let samples: Vec<u16> = (0..36u16).map(|i| 1000 + i * 10).collect();
    let mos = RawMosaicBuffer::new_xtrans(6, 6, xp, BitDepth::new(14).unwrap(), samples).unwrap();

    // Uniform X-Trans black level emits BlackLevelRepeatDim = [1, 1] and 1-entry BlackLevel.
    let mut meta_u = synth_meta(6, 6, CfaPattern::XTrans6x6, 14);
    meta_u.xtrans_pattern = Some(xp);
    meta_u.black_level = Some([512.0; 4]);
    let bytes_u = encode_dng(&mos, &meta_u, &DngWriteOptions::default()).unwrap();
    let (_, rcnt_u, rval_u) = find_le_tag(&bytes_u, 50713).unwrap();
    assert_eq!(rcnt_u, 2);
    assert_eq!(
        [
            u16::from_le_bytes([rval_u[0], rval_u[1]]),
            u16::from_le_bytes([rval_u[2], rval_u[3]])
        ],
        [1, 1]
    );
    assert_eq!(find_le_tag(&bytes_u, 50714).unwrap().1, 1);
    assert_eq!(
        decode_dng(&bytes_u, &budget).unwrap().metadata.black_level,
        Some([512.0; 4])
    );

    // Non-uniform X-Trans black level emits [6, 6] and 36 entries mapped via `xp`.
    let mut meta_nu = meta_u;
    meta_nu.black_level = Some([100.0, 102.0, 104.0, 106.0]);
    let bytes_nu = encode_dng(&mos, &meta_nu, &DngWriteOptions::default()).unwrap();
    let (_, rcnt_nu, rval_nu) = find_le_tag(&bytes_nu, 50713).unwrap();
    assert_eq!(rcnt_nu, 2);
    assert_eq!(
        [
            u16::from_le_bytes([rval_nu[0], rval_nu[1]]),
            u16::from_le_bytes([rval_nu[2], rval_nu[3]])
        ],
        [6, 6]
    );
    let (_, bcnt_nu, bval_nu) = find_le_tag(&bytes_nu, 50714).unwrap();
    assert_eq!(bcnt_nu, 36);
    let boff = u32::from_le_bytes(bval_nu) as usize;
    for y in 0..6usize {
        for x in 0..6usize {
            let p = boff + (y * 6 + x) * 8;
            let num = u32::from_le_bytes(bytes_nu[p..p + 4].try_into().unwrap());
            let den = u32::from_le_bytes(bytes_nu[p + 4..p + 8].try_into().unwrap());
            let exp = match xp.rgb_index_at(x, y) {
                0 => 100.0,
                1 if y % 2 == 0 => 102.0,
                1 => 104.0,
                _ => 106.0,
            };
            assert_eq!(num as f32 / den as f32, exp, "({x},{y})");
        }
    }
    assert_eq!(
        decode_dng(&bytes_nu, &budget).unwrap().metadata.black_level,
        Some([100.0, 102.0, 104.0, 106.0])
    );

    // 36-entry X-Trans BlackLevel with negative entry at index 35 is rejected.
    let mut bad_bl = Vec::with_capacity(36 * 8);
    for i in 0..36 {
        let num: i32 = if i == 35 { -1 } else { 100 };
        bad_bl.extend_from_slice(&num.to_le_bytes());
        bad_bl.extend_from_slice(&1i32.to_le_bytes());
    }
    let bad_xt = build_le_dng_with_tags(
        vec![
            (256, 4, 1, u32_le(6)),
            (257, 4, 1, u32_le(6)),
            (258, 3, 1, u16_le(16)),
            (259, 3, 1, u16_le(1)),
            (262, 3, 1, u16_le(32803)),
            (278, 4, 1, u32_le(6)),
            (
                33421,
                3,
                2,
                [6u16.to_le_bytes(), 6u16.to_le_bytes()].concat(),
            ),
            (33422, 1, 36, xp.to_rgb_bytes().to_vec()),
            (50706, 1, 4, vec![1, 4, 0, 0]),
            (
                50713,
                3,
                2,
                [6u16.to_le_bytes(), 6u16.to_le_bytes()].concat(),
            ),
            (50714, 10, 36, bad_bl),
        ],
        &[0u8; 6 * 6 * 2],
    );
    assert!(matches!(
        decode_dng(&bad_xt, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // 1-ch monochrome LinearRaw DNG with 1x3 ColorMatrix1 and 1-entry AsShotNeutral.
    let mut cm_1x3 = Vec::new();
    for (n, d) in [(2126i32, 10000i32), (7152, 10000), (722, 10000)] {
        cm_1x3.extend_from_slice(&n.to_le_bytes());
        cm_1x3.extend_from_slice(&d.to_le_bytes());
    }
    let asn_1 = [4u32.to_le_bytes(), 5u32.to_le_bytes()].concat();
    let mono_px: Vec<u8> = [10u16, 20, 30, 40]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let mono_dng = build_le_dng_with_tags(
        vec![
            (256, 4, 1, u32_le(2)),
            (257, 4, 1, u32_le(2)),
            (258, 3, 1, u16_le(16)),
            (259, 3, 1, u16_le(1)),
            (262, 3, 1, u16_le(34892)),
            (277, 3, 1, u16_le(1)),
            (278, 4, 1, u32_le(2)),
            (50706, 1, 4, vec![1, 4, 0, 0]),
            (50721, 10, 3, cm_1x3),
            (50728, 5, 1, asn_1),
        ],
        &mono_px,
    );
    let dec_m = decode_dng_any(&mono_dng, &budget).unwrap();
    assert_eq!(dec_m.metadata.color_matrix_1, None);
    let asn = dec_m.metadata.as_shot_neutral.unwrap();
    assert!(asn.iter().all(|&v| (v - 0.8).abs() < 1e-6));
    match dec_m.payload {
        DngPayload::Linear(lin) => {
            assert_eq!((lin.width, lin.height, lin.channels), (2, 2, 1));
            assert_eq!(lin.samples, DngLinearSamples::U16(vec![10, 20, 30, 40]));
        }
        other => panic!("expected Linear payload, got {other:?}"),
    }
}

#[test]
fn default_crop_fractional_exact_u128_rational_bounds() {
    use libimg_raw::decode_dng_any;
    let u16_le = |v: u16| v.to_le_bytes().to_vec();
    let u32_le = |v: u32| v.to_le_bytes().to_vec();
    let budget = ResourceBudget::default();
    let px: Vec<u8> = [10u16, 20, 30, 40]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let rat_pair = |a: (u32, u32), b: (u32, u32)| -> Vec<u8> {
        [
            a.0.to_le_bytes(),
            a.1.to_le_bytes(),
            b.0.to_le_bytes(),
            b.1.to_le_bytes(),
        ]
        .concat()
    };
    let mk = |ox: (u32, u32), sx: (u32, u32)| {
        build_le_dng_with_tags(
            vec![
                (256, 4, 1, u32_le(2)),
                (257, 4, 1, u32_le(2)),
                (258, 3, 1, u16_le(16)),
                (259, 3, 1, u16_le(1)),
                (262, 3, 1, u16_le(34892)),
                (277, 3, 1, u16_le(1)),
                (278, 4, 1, u32_le(2)),
                (50706, 1, 4, vec![1, 4, 0, 0]),
                (50719, 5, 2, rat_pair(ox, (0, 1))),
                (50720, 5, 2, rat_pair(sx, (2, 1))),
            ],
            &px,
        )
    };

    // d = 10^9: 1/d + (2d+1)/(d+1) = 2 + 1/(d*(d+1)) > 2, yet rounds to <= 2.0 in f64.
    let d = 1_000_000_000u32;
    assert!((1.0 / f64::from(d)) + (f64::from(2 * d + 1) / f64::from(d + 1)) <= 2.0);
    let over = decode_dng_any(&mk((1, d), (2 * d + 1, d + 1)), &budget);
    assert!(
        matches!(over, Err(ImgError::MalformedContainer { .. })),
        "expected exact u128 rejection, got {over:?}"
    );

    // (d-1)/d + (d+2)/(d+1) = 2 - 1/(d*(d+1)) < 2, and exact 1/3 + 5/3 == 2, 1/2 + 3/2 == 2.
    let under = decode_dng_any(&mk((d - 1, d), (d + 2, d + 1)), &budget).unwrap();
    assert_eq!(under.metadata.default_crop, Some([1, 0, 1, 2]));
    let thirds = decode_dng_any(&mk((1, 3), (5, 3)), &budget).unwrap();
    assert_eq!(thirds.metadata.default_crop, Some([0, 0, 2, 2]));
    let halves = decode_dng_any(&mk((1, 2), (3, 2)), &budget).unwrap();
    assert_eq!(halves.metadata.default_crop, Some([1, 0, 1, 2]));
}
