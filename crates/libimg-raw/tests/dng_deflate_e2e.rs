//! Public-API end-to-end DNG Deflate differential tests against `flate2`.

use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use libimg_core::{BitDepth, CfaPattern, ImgError, ResourceBudget};
use libimg_raw::{
    DngCompression, DngEndianness, DngMetadata, DngWriteOptions, RawMosaicBuffer, decode_dng,
    encode_dng,
};

fn make_mosaic(w: u32, h: u32, bits: u8) -> RawMosaicBuffer {
    let mask = (1u32 << bits) - 1;
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = ((x.wrapping_mul(37) + y.wrapping_mul(91) + ((x ^ y) & 0x1F)) & mask) as u16;
            samples.push(v);
        }
    }
    RawMosaicBuffer::new(
        w,
        h,
        CfaPattern::Rggb,
        BitDepth::new(bits).unwrap(),
        samples,
    )
    .unwrap()
}

fn make_meta(w: u32, h: u32, bits: u8, endianness: DngEndianness) -> DngMetadata {
    let max_v = ((1u32 << bits) - 1) as f32;
    DngMetadata {
        dng_version: [1, 4, 0, 0],
        dng_backward_version: [1, 4, 0, 0],
        make: Some("SyntheticCam".to_owned()),
        model: Some("DeflateE2E".to_owned()),
        unique_camera_model: Some("SyntheticCam DeflateE2E".to_owned()),
        width: w,
        height: h,
        active_area: Some([0, 0, h, w]),
        cfa_pattern: CfaPattern::Rggb,
        bit_depth: BitDepth::new(bits).unwrap(),
        compression: DngCompression::Deflate,
        predictor: 1,
        is_tiled: false,
        tile_width: None,
        tile_height: None,
        rows_per_strip: None,
        black_level: Some([0.0; 4]),
        white_level: Some([max_v; 4]),
        as_shot_neutral: Some([0.5, 1.0, 0.7]),
        calibration_illuminant1: Some(21),
        color_matrix_1: Some([[1.5, -0.3, -0.1], [-0.2, 1.2, 0.0], [0.05, -0.25, 1.3]]),
        camera_profile: None,
        opcode_lists: libimg_raw::DngOpcodeLists::default(),
        endianness,
        has_subifds: false,
        is_bigtiff: false,
        ..DngMetadata::default()
    }
}

fn read_u16(buf: &[u8], off: usize, be: bool) -> u16 {
    let a = [buf[off], buf[off + 1]];
    if be {
        u16::from_be_bytes(a)
    } else {
        u16::from_le_bytes(a)
    }
}

fn read_u32(buf: &[u8], off: usize, be: bool) -> u32 {
    let a = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
    if be {
        u32::from_be_bytes(a)
    } else {
        u32::from_le_bytes(a)
    }
}

fn write_u32(buf: &mut [u8], off: usize, val: u32, be: bool) {
    let a = if be {
        val.to_be_bytes()
    } else {
        val.to_le_bytes()
    };
    buf[off..off + 4].copy_from_slice(&a);
}

/// Locate the single inline `LONG` `StripOffsets` (273) and `StripByteCounts` (279)
/// value-field positions in classic TIFF IFD0.
fn find_single_strip_fields(dng: &[u8]) -> (bool, usize, usize, u32, u32) {
    let be = match &dng[..2] {
        b"II" => false,
        b"MM" => true,
        other => panic!("unexpected TIFF magic {other:?}"),
    };
    assert_eq!(read_u16(dng, 2, be), 42);
    let ifd = read_u32(dng, 4, be) as usize;
    let count = read_u16(dng, ifd, be) as usize;
    let mut off_field = None;
    let mut len_field = None;
    for i in 0..count {
        let e = ifd + 2 + i * 12;
        let tag = read_u16(dng, e, be);
        let ty = read_u16(dng, e + 2, be);
        let n = read_u32(dng, e + 4, be);
        if tag == 273 {
            assert_eq!((ty, n), (4, 1));
            off_field = Some((e + 8, read_u32(dng, e + 8, be)));
        } else if tag == 279 {
            assert_eq!((ty, n), (4, 1));
            len_field = Some((e + 8, read_u32(dng, e + 8, be)));
        }
    }
    let (of, ov) = off_field.expect("StripOffsets");
    let (lf, lv) = len_field.expect("StripByteCounts");
    (be, of, lf, ov, lv)
}

fn replace_single_strip(dng: &[u8], new_payload: &[u8]) -> Vec<u8> {
    let (be, off_field, len_field, _, _) = find_single_strip_fields(dng);
    let mut out = dng.to_vec();
    let new_off = out.len() as u32;
    out.extend_from_slice(new_payload);
    write_u32(&mut out, off_field, new_off, be);
    write_u32(&mut out, len_field, new_payload.len() as u32, be);
    out
}

fn flate_enc(raw: &[u8], level: u32) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(level));
    enc.write_all(raw).unwrap();
    enc.finish().unwrap()
}

fn flate_dec(z: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    ZlibDecoder::new(z).read_to_end(&mut out).unwrap();
    out
}

#[test]
fn dng_deflate_bidirectional_flate2_oracle_and_errors() {
    let budget = ResourceBudget::default();

    for endianness in [DngEndianness::Little, DngEndianness::Big] {
        for bits in [8u8, 12, 14, 16] {
            for predictor in [1u16, 2] {
                let (w, h) = (32u32, 20u32);
                let mosaic = make_mosaic(w, h, bits);
                let meta = make_meta(w, h, bits, endianness);
                let opts = DngWriteOptions {
                    endianness,
                    compression: DngCompression::Deflate,
                    tiff_predictor: predictor,
                    rows_per_strip: Some(h),
                    ..DngWriteOptions::default()
                };
                let dng = encode_dng(&mosaic, &meta, &opts).unwrap();
                let (_, _, _, off, len) = find_single_strip_fields(&dng);
                let strip = &dng[off as usize..(off + len) as usize];

                // 1. libimg-raw's encoded zlib strip decodes cleanly via flate2 oracle.
                let raw_packed = flate_dec(strip);
                let expected_row = (w as usize * usize::from(bits)).div_ceil(8);
                assert_eq!(raw_packed.len(), expected_row * h as usize);

                // 2. Re-encode with flate2 across stored/fast/default/best and decode via libimg-raw.
                for lvl in [0, 1, 6, 9] {
                    let patched = replace_single_strip(&dng, &flate_enc(&raw_packed, lvl));
                    let dec = decode_dng(&patched, &budget).unwrap();
                    assert_eq!(
                        dec.mosaic.samples, mosaic.samples,
                        "endian={endianness:?} bits={bits} pred={predictor} lvl={lvl}"
                    );
                }

                // 3. Reject corrupt Adler-32, truncation, +1/-1 byte, and invalid zlib header.
                let mut bad_adler = strip.to_vec();
                *bad_adler.last_mut().unwrap() ^= 0x01;
                let mut plus1 = raw_packed.clone();
                plus1.push(0);
                let minus1 = &raw_packed[..raw_packed.len() - 1];
                for bad in [
                    bad_adler,
                    strip[..strip.len() - 1].to_vec(),
                    strip[..strip.len() / 2].to_vec(),
                    flate_enc(&plus1, 1),
                    flate_enc(minus1, 1),
                    vec![0xFF, 0xFF, 0x00, 0x00],
                ] {
                    let patched = replace_single_strip(&dng, &bad);
                    assert!(
                        matches!(
                            decode_dng(&patched, &budget),
                            Err(ImgError::MalformedContainer { .. })
                        ),
                        "expected MalformedContainer for bits={bits} pred={predictor}"
                    );
                }
            }
        }
    }

    // Multi-block (> 128 KiB) 16-bit DNG Deflate strip + tiled round-trip.
    let (w, h) = (320u32, 240u32); // 153,600 raw bytes (> 2 x 65,535 B DEFLATE blocks)
    let mosaic = make_mosaic(w, h, 16);
    let meta = make_meta(w, h, 16, DngEndianness::Little);
    let opts = DngWriteOptions {
        endianness: DngEndianness::Little,
        compression: DngCompression::Deflate,
        tiff_predictor: 2,
        rows_per_strip: Some(h),
        ..DngWriteOptions::default()
    };
    let dng = encode_dng(&mosaic, &meta, &opts).unwrap();
    let (_, _, _, off, len) = find_single_strip_fields(&dng);
    let raw_packed = flate_dec(&dng[off as usize..(off + len) as usize]);
    assert_eq!(raw_packed.len(), (w * h * 2) as usize);
    let patched = replace_single_strip(&dng, &flate_enc(&raw_packed, 9));
    assert_eq!(
        decode_dng(&patched, &budget).unwrap().mosaic.samples,
        mosaic.samples
    );

    let tiled_opts = DngWriteOptions {
        endianness: DngEndianness::Little,
        compression: DngCompression::Deflate,
        tiff_predictor: 2,
        tile_size: Some((64, 64)),
        ..DngWriteOptions::default()
    };
    let tiled = encode_dng(&mosaic, &meta, &tiled_opts).unwrap();
    assert_eq!(
        decode_dng(&tiled, &budget).unwrap().mosaic.samples,
        mosaic.samples
    );
}
