#![no_main]
#![forbid(unsafe_code)]

use std::io::Cursor;

use arbitrary::Unstructured;
use libfuzzer_sys::{Corpus, fuzz_target};
use libimg_codec::decode_dng as codec_decode_dng;
use libimg_core::{CfaPattern, ImageSpec, ResourceBudget};
use libimg_fuzz::{
    ChunkedByteSource, MAX_FUZZ_INPUT_BYTES, assert_decoded_within_budget, fuzz_budget,
    tight_fuzz_budget,
};
use libimg_io::{SliceSource, StreamSource};
use libimg_raw::{
    CameraProfile, DemosaicAlgorithm, DevelopParams, RawPackFormat, RawUnpackParams,
    decode_dng_roi_source, decode_dng_source, develop_raw, looks_like_dng, preflight_dng_source,
    unpack_raw_bayer,
};

fn assert_raw_spec_within_budget(spec: &ImageSpec, byte_len: usize, budget: &ResourceBudget) {
    assert!(spec.width > 0 && spec.width <= budget.max_width);
    assert!(spec.height > 0 && spec.height <= budget.max_height);
    assert!(u64::from(spec.width) * u64::from(spec.height) <= budget.max_pixels);
    assert_eq!(
        spec.buffer_bytes().expect("valid raw buffer_bytes"),
        byte_len
    );
    assert!((byte_len as u64) <= budget.max_live_bytes);
}

fn cfa_from_byte(b: u8) -> CfaPattern {
    match b % 6 {
        0 => CfaPattern::Rggb,
        1 => CfaPattern::Bggr,
        2 => CfaPattern::Grbg,
        3 => CfaPattern::Gbrg,
        4 => CfaPattern::XTrans6x6,
        _ => CfaPattern::FourColor,
    }
}

fn pack_from_bytes(kind: u8, depth: u8) -> RawPackFormat {
    match kind % 6 {
        0 => RawPackFormat::Packed12Be,
        1 => RawPackFormat::Packed12Le,
        2 => RawPackFormat::Packed14Be,
        3 => RawPackFormat::Packed14Le,
        4 => RawPackFormat::Unpacked16Le { bit_depth: depth },
        _ => RawPackFormat::Unpacked16Be { bit_depth: depth },
    }
}

fn fuzzed_roi(data: &[u8]) -> (u32, u32, u32, u32) {
    let mut u = Unstructured::new(data);
    let x = u.arbitrary::<u32>().unwrap_or(0);
    let y = u.arbitrary::<u32>().unwrap_or(0);
    let w = u.arbitrary::<u32>().unwrap_or(1);
    let h = u.arbitrary::<u32>().unwrap_or(1);
    (x, y, w, h)
}

fn fuzzed_develop_params(data: &[u8]) -> DevelopParams {
    let mut u = Unstructured::new(data);
    let algorithm = if u.arbitrary::<bool>().unwrap_or(false) {
        DemosaicAlgorithm::Bilinear
    } else {
        DemosaicAlgorithm::MalvarHeCutler
    };
    let next_f32 = |u: &mut Unstructured<'_>| f32::from_bits(u.arbitrary::<u32>().unwrap_or(0));
    DevelopParams {
        algorithm,
        black_level: [
            next_f32(&mut u),
            next_f32(&mut u),
            next_f32(&mut u),
            next_f32(&mut u),
        ],
        white_level: [
            next_f32(&mut u),
            next_f32(&mut u),
            next_f32(&mut u),
            next_f32(&mut u),
        ],
        as_shot_neutral: [next_f32(&mut u), next_f32(&mut u), next_f32(&mut u)],
        color_matrix_1: [
            [next_f32(&mut u), next_f32(&mut u), next_f32(&mut u)],
            [next_f32(&mut u), next_f32(&mut u), next_f32(&mut u)],
            [next_f32(&mut u), next_f32(&mut u), next_f32(&mut u)],
        ],
        clamp_output: u.arbitrary::<bool>().unwrap_or(true),
    }
}

fuzz_target!(|data: &[u8]| -> Corpus {
    if data.len() > MAX_FUZZ_INPUT_BYTES {
        return Corpus::Reject;
    }

    let budget = fuzz_budget();
    let tight = tight_fuzz_budget();

    let _ = looks_like_dng(data);

    let slice_src = SliceSource::new(data);
    for b in [&budget, &tight] {
        if let Ok(meta) = preflight_dng_source(&slice_src, b) {
            assert!(meta.width > 0 && meta.width <= b.max_width);
            assert!(meta.height > 0 && meta.height <= b.max_height);
            assert!(u64::from(meta.width) * u64::from(meta.height) <= b.max_pixels);
        }
    }

    // Short-reading seekable source and non-seekable StreamSource must never panic.
    let min_chunk = if data.len() <= 2048 { 3 } else { 512 };
    let chunked = ChunkedByteSource::new(
        data,
        Some(data.len() as u64),
        [min_chunk, min_chunk * 3, 64.max(min_chunk), 1024],
        0,
    );
    let _ = preflight_dng_source(&chunked, &budget);
    let stream = StreamSource::new(Cursor::new(data));
    let _ = preflight_dng_source(&stream, &budget);

    // Full DNG decode + develop (both metadata-derived and neutral/fuzzed params).
    if let Ok(dng) = decode_dng_source(&slice_src, &budget) {
        assert_raw_spec_within_budget(&dng.mosaic.spec, dng.mosaic.samples.len() * 2, &budget);

        let flags = data.last().copied().unwrap_or(0);
        if let Ok(mut params) = DevelopParams::from_dng_metadata(&dng.metadata, None) {
            params.algorithm = if flags & 1 == 0 {
                DemosaicAlgorithm::MalvarHeCutler
            } else {
                DemosaicAlgorithm::Bilinear
            };
            params.clamp_output = flags & 2 == 0;
            if let Ok((spec, _caps, bytes)) = develop_raw(&dng.mosaic, &params, &budget) {
                assert_raw_spec_within_budget(&spec, bytes.len(), &budget);
            }
        }

        let mut neutral = DevelopParams::from_mosaic(&dng.mosaic);
        neutral.algorithm = if flags & 1 == 0 {
            DemosaicAlgorithm::Bilinear
        } else {
            DemosaicAlgorithm::MalvarHeCutler
        };
        if let Ok((spec, _caps, bytes)) = develop_raw(&dng.mosaic, &neutral, &budget) {
            assert_raw_spec_within_budget(&spec, bytes.len(), &budget);
        }

        // Exercise arbitrary/extreme (NaN, Inf, singular, inverted) DevelopParams.
        let tail = &data[data.len().saturating_sub(88)..];
        let wild = fuzzed_develop_params(tail);
        if let Ok((spec, _caps, bytes)) = develop_raw(&dng.mosaic, &wild, &budget) {
            assert_raw_spec_within_budget(&spec, bytes.len(), &budget);
        }

        // Bounded odd-offset ROI (exercises CFA phase shift and tile/strip clipping).
        let mw = dng.mosaic.width();
        let mh = dng.mosaic.height();
        let rx = u32::from(flags & 0x07) % mw;
        let ry = u32::from((flags >> 3) & 0x07) % mh;
        let rw = (mw - rx).clamp(1, 7);
        let rh = (mh - ry).clamp(1, 5);
        if let Ok(roi) = decode_dng_roi_source(&chunked, (rx, ry, rw, rh), &budget) {
            assert_raw_spec_within_budget(&roi.spec, roi.samples.len() * 2, &budget);
        }
    }

    // Unbounded/overflowing ROI and codec-level decode_dng (which also runs container preflight).
    let roi_rect = fuzzed_roi(&data[data.len().saturating_sub(16)..]);
    if let Ok(roi) = decode_dng_roi_source(&slice_src, roi_rect, &budget) {
        assert_raw_spec_within_budget(&roi.spec, roi.samples.len() * 2, &budget);
    }
    if let Ok(img) = codec_decode_dng(data, &budget) {
        assert_decoded_within_budget(&img, &budget);
    }

    // Secondary modes: packed RAW Bayer unpacker and CameraProfile TOML parser.
    if let Some((&0x7E, rest)) = data.split_first() {
        let mut u = Unstructured::new(rest);
        if let (Ok(mode), Ok(w), Ok(h), Ok(cfa), Ok(pk), Ok(depth), Ok(has_stride), Ok(stride)) = (
            u.arbitrary::<u8>(),
            u.arbitrary::<u32>(),
            u.arbitrary::<u32>(),
            u.arbitrary::<u8>(),
            u.arbitrary::<u8>(),
            u.arbitrary::<u8>(),
            u.arbitrary::<bool>(),
            u.arbitrary::<u32>(),
        ) {
            let (width, height) = if mode & 1 == 0 {
                (w % 129, h % 129)
            } else {
                (w, h)
            };
            let params = RawUnpackParams {
                width,
                height,
                pattern: cfa_from_byte(cfa),
                pack: pack_from_bytes(pk, depth),
                row_stride_bytes: has_stride.then_some(stride as usize),
            };
            if let Ok(mosaic) = unpack_raw_bayer(u.take_rest(), params, &budget) {
                assert_raw_spec_within_budget(&mosaic.spec, mosaic.samples.len() * 2, &budget);
            }
        }
    } else if let Some((&0x7F, rest)) = data.split_first()
        && rest.len() <= 16 * 1024
        && let Ok(text) = std::str::from_utf8(rest)
        && let Ok(profile) = CameraProfile::from_toml_str(text)
    {
        let _ = DevelopParams::from_camera_profile(&profile);
    }

    Corpus::Keep
});
