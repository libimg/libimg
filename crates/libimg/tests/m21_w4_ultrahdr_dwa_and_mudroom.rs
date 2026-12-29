//! M21 Wave 4 integration tests:
//! - Clean-room OpenEXR `DWAA` (8, 32-scanline) and `DWAB` (9, 256-scanline)
//!   encode/decode round-trip fidelity, lossless RLE alpha, Huffman & DEFLATE
//!   AC coding, `NaN`/`Inf` safety, `ResourceBudget` guards, and corrupt-payload
//!   fuzzing.
//! - Clean-room ISO/TS 21496-1 UltraHDR gain-map encode/decode and linear HDR
//!   reconstruction across JPEG (`APP2` + MPF + `hdrgm:` XMP fallback), AVIF
//!   (`tmap` + `auxl`), and JXL (`jhgm` box), including adversarial metadata
//!   and truncation rejection.
//! - Mudroom Part-2 pure-image primitives:
//!   1. `compute_cull_telemetry` + `cluster_hashes_hamming`
//!   2. `extract_look_profile` + `solve_look_profile` (`< 3 ms` in release) +
//!      `smooth_edit_deltas`
//!   3. `SoftProofTransform` (intents, ISO 18619 BPC, paper-white, OOG mask/%,
//!      CMYK LUT proof) + `sharpen_for_output_rgba_f32` (`Matte`/`Glossy`).

#![cfg(all(
    feature = "exr",
    feature = "jpeg_encode",
    feature = "avif",
    feature = "jxl",
    not(target_arch = "wasm32")
))]

use std::f32::consts::FRAC_PI_2;
use std::time::Instant;

use libimg::codec::{
    AvifEncodeOptions, CodecFormat, DecodedImage, ExrCompression, ExrEncodeOptions,
    GainMapImageFormat, GainMapKind, JpegEncodeOptions, JpegSubsampling, check_container_preflight,
    decode_auto, decode_exr, encode_format_with_budget, parse_iso_21496_1,
};
use libimg::ops::{ColorProfile, RenderingIntent};
use libimg::{
    BitDepth, CULL_GRID_SIZE, ChannelLayout, CullOptions, DEFAULT_DWA_COMPRESSION_LEVEL,
    DecodeCapabilities, EditDelta, ExrDwaAcCompression, ExrDwaOptions, GainMapChannelParams,
    GainMapComputeOptions, GainMapParams, HdrReconstructOptions, ImageSpec, JxlJhgmBox,
    LOOK_PROFILE_VERSION, LookProfile, MAX_CLUSTER_HASHES, MAX_DWA_COMPRESSION_LEVEL,
    MAX_GAIN_MAP_GAMMA, MAX_GAIN_MAP_HEADROOM_LOG2, MAX_OUTPUT_PPI, MIN_OUTPUT_PPI, OutlierReason,
    OutputSharpenOptions, PixelFormat, Primaries, PrintMedia, ResourceBudget, SampleType,
    SharpenAmount, SoftProofOptions, SoftProofTransform, SolveResult, SolveStatus,
    TemporalSmoothOptions, TransferFn, UltraHdrAvifOptions, UltraHdrJpegOptions,
    UltraHdrMetadataMode, apply_edit_delta_rgba_f32, apply_gain_map_rgba_f32,
    cluster_hashes_hamming, compute_cull_telemetry, compute_gain_map, decode_gain_map_image,
    encode_exr_dwa_with_budget, encode_exr_with_budget, encode_gain_map_jxl, encode_hdrgm_xmp,
    encode_iso_21496_1, encode_jxl_jhgm_box, encode_jxl_with_gain_map, encode_ultrahdr_avif,
    encode_ultrahdr_jpeg, encode_ultrahdr_jxl, extract_look_profile,
    extract_look_profile_from_refs, hamming_distance, linear_srgb_to_oklab, oklab_to_linear_srgb,
    parse_hdrgm_xmp, parse_jxl_jhgm_box, reconstruct_hdr, reconstruct_hdr_with_options,
    resolve_gain_map_params, sharpen_for_output_rgba_f32, smooth_edit_deltas, solve_look_profile,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn next_gauss(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn maybe_dump(name: &str, bytes: &[u8]) {
    if let Ok(dir) = std::env::var("LIBIMG_TEST_DUMP_DIR")
        && !dir.is_empty()
    {
        let p = std::path::Path::new(&dir).join(name);
        let _ = std::fs::write(p, bytes);
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let he = exp - 127 + 15;
    if he >= 31 {
        return sign | 0x7c00;
    }
    if he <= 0 {
        if he < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - he);
        return sign | (((m + 0x1000) >> 13) as u16);
    }
    sign | (((he as u16) << 10) + (((mant + 0x1000) >> 13) as u16))
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) * (1.0 / (1024.0 * 16384.0));
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn read_f32_samples(img: &DecodedImage) -> Vec<f32> {
    match img.spec.format.sample_type {
        SampleType::F32 => img
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        SampleType::F16 => img
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        other => panic!("expected float EXR output, got {other:?}"),
    }
}

fn make_smooth_hdr_exr_data(
    w: u32,
    h: u32,
    layout: ChannelLayout,
    sample_type: SampleType,
    peak: f32,
) -> (ImageSpec, Vec<u8>, Vec<f32>) {
    let depth = if sample_type == SampleType::F16 {
        16
    } else {
        32
    };
    let fmt = PixelFormat::new(layout, sample_type, BitDepth::new(depth).unwrap(), false).unwrap();
    let mut spec = ImageSpec::new(w, h, fmt).unwrap();
    spec.color.transfer = TransferFn::Linear;
    let ch = match layout {
        ChannelLayout::Gray => 1,
        ChannelLayout::Rgb => 3,
        ChannelLayout::Rgba => 4,
        _ => unreachable!(),
    };
    let mut floats = Vec::with_capacity((w * h) as usize * ch);
    let mut bytes = Vec::with_capacity(floats.capacity() * (depth as usize / 8));
    for y in 0..h {
        let v = (y as f32) / (h.max(1) as f32);
        for x in 0..w {
            let u = (x as f32) / (w.max(1) as f32);
            let r = (0.05 + 0.6 * u + 0.25 * (u * 6.0).sin().abs()) * peak;
            let g = (0.05 + 0.5 * v + 0.25 * ((u + v) * 4.0).cos().abs()) * peak;
            let b = (0.04 + 0.4 * (1.0 - u) + 0.2 * (v * 5.0).sin().abs()) * peak;
            let a = ((x * 7 + y * 13) % 251) as f32 / 250.0;
            let vals = [r, g, b, a];
            for &s in &vals[..ch] {
                if sample_type == SampleType::F16 {
                    let hb = f32_to_f16_bits(s);
                    floats.push(f16_bits_to_f32(hb));
                    bytes.extend_from_slice(&hb.to_le_bytes());
                } else {
                    floats.push(s);
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
    }
    (spec, bytes, floats)
}

fn srgb_oetf_u8(lin: f32) -> u8 {
    let x = lin.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn make_sdr_hdr_pair(
    w: u32,
    h: u32,
    boost_max: f32,
) -> (DecodedImage, DecodedImage, Vec<[f32; 3]>) {
    let mut sdr_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    sdr_spec.color.primaries = Primaries::Srgb;
    sdr_spec.color.transfer = TransferFn::Srgb;
    let mut hdr_spec = ImageSpec::new(w, h, PixelFormat::RGBA_F32).unwrap();
    hdr_spec.color.primaries = Primaries::Srgb;
    hdr_spec.color.transfer = TransferFn::Linear;

    let mut sdr_bytes = Vec::with_capacity((w * h * 3) as usize);
    let mut hdr_bytes = Vec::with_capacity((w * h * 16) as usize);
    let mut hdr_rgb = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32) / ((h - 1).max(1) as f32);
        for x in 0..w {
            let u = (x as f32) / ((w - 1).max(1) as f32);
            let sr = 0.08 + 0.72 * u;
            let sg = 0.08 + 0.65 * v;
            let sb = 0.10 + 0.55 * (0.5 * (u + (1.0 - v)));
            let gain = 1.0 + (boost_max - 1.0) * (u * v);
            let hr = sr * gain;
            let hg = sg * gain;
            let hb = sb * gain;
            sdr_bytes.extend_from_slice(&[srgb_oetf_u8(sr), srgb_oetf_u8(sg), srgb_oetf_u8(sb)]);
            for c in [hr, hg, hb, 1.0f32] {
                hdr_bytes.extend_from_slice(&c.to_le_bytes());
            }
            hdr_rgb.push([hr, hg, hb]);
        }
    }
    let caps = DecodeCapabilities::default();
    let sdr = DecodedImage::new(sdr_spec, caps, sdr_bytes).unwrap();
    let hdr = DecodedImage::new(hdr_spec, caps, hdr_bytes).unwrap();
    (sdr, hdr, hdr_rgb)
}

fn read_rgba_f32(img: &DecodedImage) -> Vec<[f32; 4]> {
    assert_eq!(img.spec.format, PixelFormat::RGBA_F32);
    img.data
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            [
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                f32::from_le_bytes([c[12], c[13], c[14], c[15]]),
            ]
        })
        .collect()
}

fn contains_subslice(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

// ============================================================================
// 1. OpenEXR DWAA / DWAB
// ============================================================================

#[test]
fn exr_dwaa_dwab_roundtrip_layouts_depths_and_lossless_alpha() {
    let budget = ResourceBudget::default();
    let cases = [
        (
            1,
            1,
            ChannelLayout::Rgb,
            SampleType::F16,
            ExrCompression::Dwaa,
            ExrDwaAcCompression::StaticHuffman,
        ),
        (
            7,
            5,
            ChannelLayout::Rgba,
            SampleType::F16,
            ExrCompression::Dwaa,
            ExrDwaAcCompression::Deflate,
        ),
        (
            19,
            37,
            ChannelLayout::Gray,
            SampleType::F16,
            ExrCompression::Dwaa,
            ExrDwaAcCompression::StaticHuffman,
        ),
        (
            64,
            96,
            ChannelLayout::Rgb,
            SampleType::F16,
            ExrCompression::Dwaa,
            ExrDwaAcCompression::StaticHuffman,
        ),
        (
            64,
            96,
            ChannelLayout::Rgba,
            SampleType::F16,
            ExrCompression::Dwaa,
            ExrDwaAcCompression::Deflate,
        ),
        (
            64,
            96,
            ChannelLayout::Rgba,
            SampleType::F32,
            ExrCompression::Dwaa,
            ExrDwaAcCompression::StaticHuffman,
        ),
        (
            33,
            270,
            ChannelLayout::Rgba,
            SampleType::F16,
            ExrCompression::Dwab,
            ExrDwaAcCompression::StaticHuffman,
        ),
        (
            32,
            260,
            ChannelLayout::Rgb,
            SampleType::F32,
            ExrCompression::Dwab,
            ExrDwaAcCompression::Deflate,
        ),
        (
            40,
            40,
            ChannelLayout::Gray,
            SampleType::F32,
            ExrCompression::Dwab,
            ExrDwaAcCompression::Deflate,
        ),
    ];

    for (w, h, layout, st, comp, ac) in cases {
        let (spec, data, orig) = make_smooth_hdr_exr_data(w, h, layout, st, 4.0);
        let opts = ExrDwaOptions {
            compression_level: DEFAULT_DWA_COMPRESSION_LEVEL,
            ac_compression: ac,
        };
        let encoded =
            encode_exr_dwa_with_budget(&spec, &data, comp, opts, &budget).unwrap_or_else(|e| {
                panic!("encode failed for {w}x{h} {layout:?} {st:?} {comp:?} {ac:?}: {e}")
            });
        assert!(
            contains_subslice(&encoded, b"dwaCompressionLevel\0float\0"),
            "missing dwaCompressionLevel header attr"
        );
        let expected_code = if comp == ExrCompression::Dwaa {
            8u8
        } else {
            9u8
        };
        let comp_tag = [
            b'c',
            b'o',
            b'm',
            b'p',
            b'r',
            b'e',
            b's',
            b's',
            b'i',
            b'o',
            b'n',
            0,
            b'c',
            b'o',
            b'm',
            b'p',
            b'r',
            b'e',
            b's',
            b's',
            b'i',
            b'o',
            b'n',
            0,
            1,
            0,
            0,
            0,
            expected_code,
        ];
        assert!(contains_subslice(&encoded, &comp_tag));

        let dec = decode_exr(&encoded, &budget).unwrap_or_else(|e| {
            panic!("decode failed for {w}x{h} {layout:?} {st:?} {comp:?} {ac:?}: {e}")
        });
        assert_eq!((dec.spec.width, dec.spec.height), (w, h));
        let got = read_f32_samples(&dec);
        let ch = match layout {
            ChannelLayout::Gray => 1,
            ChannelLayout::Rgb => 3,
            ChannelLayout::Rgba => 4,
            _ => unreachable!(),
        };
        let got_ch = usize::from(dec.spec.format.layout.channel_count());
        assert_eq!(got.len(), (w * h) as usize * got_ch);
        let mut sq_err = 0.0f64;
        let mut n_col = 0usize;
        for (o, g) in orig.chunks_exact(ch).zip(got.chunks_exact(got_ch)) {
            let col_ch = if ch == 4 { 3 } else { ch };
            for c in 0..col_ch {
                assert!(g[c].is_finite(), "non-finite decoded sample");
                let d = f64::from(g[c] - o[c]);
                sq_err += d * d;
                n_col += 1;
            }
            if ch == 4 {
                // Alpha is stored via lossless RLE (bit-exact in F16 and F32).
                assert_eq!(
                    g[3].to_bits(),
                    o[3].to_bits(),
                    "alpha not lossless for {w}x{h} {st:?} {comp:?}"
                );
            } else if got_ch == 4 {
                assert_eq!(g[3], 1.0, "default opaque alpha expected");
            }
        }
        let rmse = (sq_err / (n_col as f64)).sqrt();
        let psnr = 20.0 * (4.0 / rmse.max(1e-12)).log10();
        assert!(
            psnr > 32.0,
            "low DWA PSNR {psnr:.2} dB (rmse={rmse:.4}) for {w}x{h} {layout:?} {st:?} {comp:?} {ac:?}"
        );
    }

    // Dump representative files for optional black-box OpenEXR CLI interop.
    let (spec, data, _) =
        make_smooth_hdr_exr_data(128, 96, ChannelLayout::Rgba, SampleType::F16, 4.0);
    let dwaa_huff = encode_exr_dwa_with_budget(
        &spec,
        &data,
        ExrCompression::Dwaa,
        ExrDwaOptions::default(),
        &budget,
    )
    .unwrap();
    let dwaa_def = encode_exr_dwa_with_budget(
        &spec,
        &data,
        ExrCompression::Dwaa,
        ExrDwaOptions {
            compression_level: 45.0,
            ac_compression: ExrDwaAcCompression::Deflate,
        },
        &budget,
    )
    .unwrap();
    let (spec_b, data_b, _) =
        make_smooth_hdr_exr_data(128, 300, ChannelLayout::Rgba, SampleType::F16, 4.0);
    let dwab_huff = encode_exr_with_budget(
        &spec_b,
        &data_b,
        ExrEncodeOptions {
            compression: ExrCompression::Dwab,
        },
        &budget,
    )
    .unwrap();
    let (spec_ref, data_ref, _) =
        make_smooth_hdr_exr_data(128, 96, ChannelLayout::Rgba, SampleType::F16, 4.0);
    let zip_ref = encode_exr_with_budget(
        &spec_ref,
        &data_ref,
        ExrEncodeOptions {
            compression: ExrCompression::Zip,
        },
        &budget,
    )
    .unwrap();
    maybe_dump("dwaa_huff.exr", &dwaa_huff);
    maybe_dump("dwaa_deflate.exr", &dwaa_def);
    maybe_dump("dwab_huff.exr", &dwab_huff);
    maybe_dump("ref_zip.exr", &zip_ref);
}

#[test]
fn exr_dwa_compression_levels_nan_safety_and_adversarial_fuzz() {
    let budget = ResourceBudget::default();
    let (spec, data, orig) =
        make_smooth_hdr_exr_data(128, 64, ChannelLayout::Rgb, SampleType::F16, 2.0);
    let mut sizes = Vec::new();
    let mut rmses = Vec::new();
    for level in [0.0f32, 45.0, 250.0] {
        let enc = encode_exr_dwa_with_budget(
            &spec,
            &data,
            ExrCompression::Dwaa,
            ExrDwaOptions {
                compression_level: level,
                ac_compression: ExrDwaAcCompression::StaticHuffman,
            },
            &budget,
        )
        .unwrap();
        let dec = decode_exr(&enc, &budget).unwrap();
        let got = read_f32_samples(&dec);
        let got_ch = usize::from(dec.spec.format.layout.channel_count());
        let mse: f64 = orig
            .as_chunks::<3>()
            .0
            .iter()
            .zip(got.chunks_exact(got_ch))
            .map(|(a, b)| {
                f64::from(a[0] - b[0]).powi(2)
                    + f64::from(a[1] - b[1]).powi(2)
                    + f64::from(a[2] - b[2]).powi(2)
            })
            .sum::<f64>()
            / (orig.len() as f64);
        sizes.push(enc.len());
        rmses.push(mse.sqrt());
    }
    assert!(
        sizes[2] <= sizes[0],
        "expected level 250 <= level 0 bytes: {sizes:?}"
    );
    assert!(
        rmses[0] <= rmses[2] + 1e-4,
        "expected level 0 rmse <= level 250: {rmses:?}"
    );
    assert!(
        sizes[1] < data.len(),
        "expected DWA compression < raw ({} vs {})",
        sizes[1],
        data.len()
    );

    // NaN / Inf / negative input values never panic and decode cleanly.
    let mut bad_spec = ImageSpec::new(16, 16, PixelFormat::RGBA_F32).unwrap();
    bad_spec.color.transfer = TransferFn::Linear;
    let mut bad_bytes = Vec::with_capacity(16 * 16 * 16);
    for i in 0..(16 * 16) {
        let px = match i % 5 {
            0 => [f32::NAN, 0.5, -1.0, 1.0],
            1 => [f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.5],
            2 => [1e6, 1e-7, -0.0, 0.25],
            _ => [0.3, 0.6, 0.9, 1.0],
        };
        for c in px {
            bad_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    let enc_bad = encode_exr_dwa_with_budget(
        &bad_spec,
        &bad_bytes,
        ExrCompression::Dwaa,
        ExrDwaOptions::default(),
        &budget,
    )
    .unwrap();
    let dec_bad = decode_exr(&enc_bad, &budget).unwrap();
    assert_eq!((dec_bad.spec.width, dec_bad.spec.height), (16, 16));

    // Invalid options & non-DWA compression rejected.
    for lvl in [
        -0.1,
        f32::NAN,
        f32::INFINITY,
        MAX_DWA_COMPRESSION_LEVEL + 1.0,
    ] {
        assert!(
            encode_exr_dwa_with_budget(
                &spec,
                &data,
                ExrCompression::Dwaa,
                ExrDwaOptions {
                    compression_level: lvl,
                    ac_compression: ExrDwaAcCompression::StaticHuffman,
                },
                &budget,
            )
            .is_err()
        );
    }
    assert!(
        encode_exr_dwa_with_budget(
            &spec,
            &data,
            ExrCompression::Zip,
            ExrDwaOptions::default(),
            &budget,
        )
        .is_err()
    );

    // Tight ResourceBudget rejects encode and decode cleanly.
    let tiny = ResourceBudget {
        max_live_bytes: 256,
        ..ResourceBudget::default()
    };
    assert!(
        encode_exr_dwa_with_budget(
            &spec,
            &data,
            ExrCompression::Dwaa,
            ExrDwaOptions::default(),
            &tiny,
        )
        .is_err()
    );

    // Truncation + 250 deterministic PRNG mutations under a bounded 4 MiB budget.
    let sample = encode_exr_dwa_with_budget(
        &spec,
        &data,
        ExrCompression::Dwaa,
        ExrDwaOptions::default(),
        &budget,
    )
    .unwrap();
    assert!(decode_exr(&sample, &tiny).is_err());
    let fuzz_budget = ResourceBudget {
        max_live_bytes: 4 * 1024 * 1024,
        max_pixels: 65_536,
        ..ResourceBudget::default()
    };
    for cut in (0..sample.len()).step_by((sample.len() / 64).max(1)) {
        assert!(decode_exr(&sample[..cut], &fuzz_budget).is_err());
    }
    let mut rng = XorShift64(0x2104_d0aa_cafe);
    for _ in 0..250 {
        let mut mutated = sample.clone();
        let n_flips = 1 + (rng.next_u64() as usize % 6);
        for _ in 0..n_flips {
            let idx = rng.next_u64() as usize % mutated.len();
            mutated[idx] ^= (rng.next_u64() as u8) | 1;
        }
        let _ = decode_exr(&mutated, &fuzz_budget);
    }
}

#[test]
fn exr_dwa_optional_external_oracle_decode() {
    let Ok(dir) = std::env::var("LIBIMG_TEST_ORACLE_EXR_DIR") else {
        return;
    };
    let budget = ResourceBudget::default();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("exr") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let dec = decode_exr(&bytes, &budget)
            .unwrap_or_else(|e| panic!("failed decoding oracle EXR {}: {e}", path.display()));
        let samples = read_f32_samples(&dec);
        assert!(samples.iter().all(|v| v.is_finite()));
        let (_, _, orig) = make_smooth_hdr_exr_data(
            dec.spec.width,
            dec.spec.height,
            ChannelLayout::Rgba,
            SampleType::F16,
            4.0,
        );
        let mut sq = 0.0f64;
        let mut a_mis = 0usize;
        for (o, g) in orig
            .as_chunks::<4>()
            .0
            .iter()
            .zip(samples.as_chunks::<4>().0)
        {
            for c in 0..3 {
                sq += f64::from(g[c] - o[c]).powi(2);
            }
            if o[3].to_bits() != g[3].to_bits() {
                a_mis += 1;
            }
        }
        let rmse = (sq / ((dec.spec.width * dec.spec.height * 3) as f64)).sqrt();
        let psnr = 20.0 * (4.0 / rmse.max(1e-12)).log10();
        eprintln!(
            "ORACLE_EXR_OK {} {}x{} psnr={psnr:.2}dB rmse={rmse:.5} alpha_mismatch={a_mis}",
            path.file_name().unwrap().to_string_lossy(),
            dec.spec.width,
            dec.spec.height,
        );
        assert!(
            psnr > 32.0,
            "oracle EXR {} low PSNR {psnr:.2} dB",
            path.display()
        );
        assert_eq!(
            a_mis,
            0,
            "oracle EXR {} alpha mismatch {a_mis}",
            path.display()
        );
    }
}

// ============================================================================
// 2. ISO/TS 21496-1 UltraHDR Gain Maps (JPEG / AVIF / JXL)
// ============================================================================

#[test]
fn ultrahdr_iso_21496_and_hdrgm_xmp_roundtrip_and_adversarial() {
    let budget = ResourceBudget::default();
    for (multi, use_base) in [(false, true), (true, false)] {
        let ch0 = GainMapChannelParams {
            gain_map_min: -0.5,
            gain_map_max: 2.25,
            gamma: 1.25,
            base_offset: 1.0 / 64.0,
            alternate_offset: 1.0 / 32.0,
        };
        let ch1 = GainMapChannelParams {
            gain_map_min: 0.0,
            gain_map_max: 2.0,
            gamma: 1.0,
            base_offset: 0.01,
            alternate_offset: 0.02,
        };
        let ch2 = GainMapChannelParams {
            gain_map_min: 0.125,
            gain_map_max: 1.75,
            gamma: 0.8,
            base_offset: 0.0,
            alternate_offset: 0.015,
        };
        let params = GainMapParams {
            is_multichannel: multi,
            use_base_color_space: use_base,
            base_hdr_headroom: 0.0,
            alternate_hdr_headroom: 2.25,
            channels: if multi { [ch0, ch1, ch2] } else { [ch0; 3] },
            negate_log_boost: false,
        };
        let iso_meta = params.to_iso_21496().unwrap();
        let wire = encode_iso_21496_1(&iso_meta).unwrap();
        let parsed = parse_iso_21496_1(&wire).unwrap();
        let back = GainMapParams::from_iso_21496(&parsed).unwrap();
        assert_eq!(back.is_multichannel, multi);
        assert_eq!(back.use_base_color_space, use_base);
        assert!((back.alternate_hdr_headroom - 2.25).abs() < 1e-4);
        let n = if multi { 3 } else { 1 };
        for c in 0..n {
            assert!((back.channels[c].gain_map_min - params.channels[c].gain_map_min).abs() < 1e-4);
            assert!((back.channels[c].gain_map_max - params.channels[c].gain_map_max).abs() < 1e-4);
            assert!((back.channels[c].gamma - params.channels[c].gamma).abs() < 1e-4);
            assert!((back.channels[c].base_offset - params.channels[c].base_offset).abs() < 1e-4);
            assert!(
                (back.channels[c].alternate_offset - params.channels[c].alternate_offset).abs()
                    < 1e-4
            );
        }
        // Every truncation of ISO 21496-1 binary payload is rejected.
        for cut in 0..wire.len() {
            assert!(parse_iso_21496_1(&wire[..cut]).is_err());
        }

        // XMP round-trip.
        let xmp = encode_hdrgm_xmp(&params).unwrap();
        let xback = parse_hdrgm_xmp(&xmp, &budget).unwrap();
        assert_eq!(xback.is_multichannel, multi);
        assert!((xback.alternate_hdr_headroom - 2.25).abs() < 1e-4);
        for c in 0..n {
            assert!(
                (xback.channels[c].gain_map_max - params.channels[c].gain_map_max).abs() < 1e-4
            );
            assert!((xback.channels[c].gamma - params.channels[c].gamma).abs() < 1e-4);
        }
    }

    // BaseRenditionIsHDR="True" sets negate_log_boost.
    let hdr_base_xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" hdrgm:BaseRenditionIsHDR="True" hdrgm:GainMapMin="0" hdrgm:GainMapMax="2.0" hdrgm:Gamma="1.0" hdrgm:OffsetSDR="0.015625" hdrgm:OffsetHDR="0.015625" hdrgm:HDRCapacityMin="0" hdrgm:HDRCapacityMax="2.0"/></rdf:RDF></x:xmpmeta>"#;
    let hb = parse_hdrgm_xmp(hdr_base_xmp, &budget).unwrap();
    assert!(hb.negate_log_boost);
    assert!((hb.base_hdr_headroom - 2.0).abs() < 1e-5);
    assert!((hb.alternate_hdr_headroom - 0.0).abs() < 1e-5);

    // Reject XXE / DOCTYPE, NaN/Inf/extreme gamma/headroom, and tight metadata budget.
    let bad_xmps: [&[u8]; 5] = [
        b"<!DOCTYPE foo [<!ENTITY x 'y'>]><rdf:Description hdrgm:Version=\"1.0\"/>",
        br#"<rdf:Description xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" hdrgm:Gamma="NaN"/>"#,
        br#"<rdf:Description xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" hdrgm:Gamma="0"/>"#,
        br#"<rdf:Description xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" hdrgm:HDRCapacityMax="999"/>"#,
        br#"<rdf:Description xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" hdrgm:GainMapMin="3" hdrgm:GainMapMax="1"/>"#,
    ];
    for bx in bad_xmps {
        assert!(parse_hdrgm_xmp(bx, &budget).is_err());
    }
    let tiny_meta = ResourceBudget {
        max_metadata_bytes: 32,
        ..ResourceBudget::default()
    };
    assert!(parse_hdrgm_xmp(hdr_base_xmp, &tiny_meta).is_err());

    // Extreme GainMapParams rejected.
    let mut bad_p = GainMapParams {
        is_multichannel: false,
        use_base_color_space: true,
        base_hdr_headroom: 0.0,
        alternate_hdr_headroom: (MAX_GAIN_MAP_HEADROOM_LOG2 as f32) + 1.0,
        channels: [GainMapChannelParams::default(); 3],
        negate_log_boost: false,
    };
    assert!(bad_p.validate().is_err());
    bad_p.alternate_hdr_headroom = f32::NAN;
    assert!(bad_p.validate().is_err());
    bad_p.alternate_hdr_headroom = 2.0;
    bad_p.channels[0].gamma = (MAX_GAIN_MAP_GAMMA as f32) + 1.0;
    assert!(bad_p.validate().is_err());
}

#[test]
fn ultrahdr_jpeg_avif_jxl_end_to_end_and_reconstruction() {
    let budget = ResourceBudget::default();
    let (w, h) = (64, 48);
    let (sdr, hdr, hdr_rgb) = make_sdr_hdr_pair(w, h, 4.0);

    // Compute single-channel (scale 2) and multichannel (scale 1) gain maps.
    let gm_mono = compute_gain_map(
        &sdr,
        &hdr,
        &GainMapComputeOptions {
            scale_factor: 2,
            multichannel: false,
            ..GainMapComputeOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(
        (gm_mono.image.spec.width, gm_mono.image.spec.height),
        (32, 24)
    );
    assert!(gm_mono.params.alternate_hdr_headroom > 1.8);

    let gm_rgb = compute_gain_map(
        &sdr,
        &hdr,
        &GainMapComputeOptions {
            scale_factor: 1,
            multichannel: true,
            ..GainMapComputeOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(
        (gm_rgb.image.spec.width, gm_rgb.image.spec.height),
        (64, 48)
    );

    let check_recon = |label: &str, dec: &DecodedImage, max_rmse: f64| {
        let gm = dec.gain_map.as_ref().expect("missing gain_map");
        let params = resolve_gain_map_params(gm, &budget).unwrap();
        let gm_img = decode_gain_map_image(gm, &budget).unwrap();
        assert!(gm_img.spec.width > 0 && gm_img.spec.height > 0);

        let r0 = read_rgba_f32(&reconstruct_hdr(dec, 0.0, &budget).unwrap());
        let r_mid = read_rgba_f32(
            &reconstruct_hdr(dec, params.alternate_hdr_headroom * 0.5, &budget).unwrap(),
        );
        let r_full =
            read_rgba_f32(&reconstruct_hdr(dec, params.alternate_hdr_headroom, &budget).unwrap());
        let r_over = read_rgba_f32(
            &reconstruct_hdr(dec, params.alternate_hdr_headroom + 4.0, &budget).unwrap(),
        );
        assert_eq!(r_full, r_over, "{label}: headroom > alt must clamp");
        let corner = (w * h - 1) as usize;
        assert!(
            r0[corner][0] < r_mid[corner][0] && r_mid[corner][0] < r_full[corner][0],
            "{label}: non-monotonic headroom interpolation: {} {} {}",
            r0[corner][0],
            r_mid[corner][0],
            r_full[corner][0]
        );
        let mse: f64 = r_full
            .iter()
            .zip(&hdr_rgb)
            .map(|(g, o)| {
                f64::from(g[0] - o[0]).powi(2)
                    + f64::from(g[1] - o[1]).powi(2)
                    + f64::from(g[2] - o[2]).powi(2)
            })
            .sum::<f64>()
            / ((w * h * 3) as f64);
        let rmse = mse.sqrt();
        assert!(
            rmse < max_rmse,
            "{label}: HDR recon rmse={rmse:.4} >= {max_rmse}"
        );
        assert!(reconstruct_hdr(dec, f32::NAN, &budget).is_err());
        assert!(reconstruct_hdr(dec, f32::INFINITY, &budget).is_err());
    };

    // JPEG: all 3 metadata modes.
    for (mode, gm, label) in [
        (UltraHdrMetadataMode::Iso21496AndXmp, &gm_mono, "jpeg_both"),
        (UltraHdrMetadataMode::Iso21496Only, &gm_rgb, "jpeg_iso_rgb"),
        (UltraHdrMetadataMode::XmpOnly, &gm_mono, "jpeg_xmp"),
    ] {
        let jpg = encode_ultrahdr_jpeg(
            &sdr,
            gm,
            UltraHdrJpegOptions {
                base: JpegEncodeOptions {
                    quality: 96,
                    subsampling: JpegSubsampling::S444,
                },
                gain_map: JpegEncodeOptions {
                    quality: 96,
                    subsampling: JpegSubsampling::S444,
                },
                metadata: mode,
            },
            &budget,
        )
        .unwrap();
        if mode != UltraHdrMetadataMode::XmpOnly {
            assert!(contains_subslice(&jpg, b"urn:iso:std:iso:ts:21496:-1\0"));
        }
        let pf = check_container_preflight(&jpg, &budget).unwrap();
        assert!(pf.has_gain_map, "{label}: preflight missed gain map");
        let (fmt, dec) = decode_auto(&jpg, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Jpeg);
        assert_eq!(
            dec.gain_map.as_ref().unwrap().image_format,
            GainMapImageFormat::Jpeg
        );
        if mode == UltraHdrMetadataMode::XmpOnly {
            assert_eq!(
                dec.gain_map.as_ref().unwrap().kind,
                GainMapKind::UltraHdrXmp
            );
        }
        check_recon(label, &dec, 0.12);
        if label == "jpeg_both" {
            maybe_dump("ultrahdr.jpg", &jpg);
        }
    }

    // AVIF: tmap + auxl (with and without XMP).
    for (include_xmp, label) in [(false, "avif_tmap"), (true, "avif_tmap_xmp")] {
        let avif = encode_ultrahdr_avif(
            &sdr,
            &gm_mono,
            UltraHdrAvifOptions {
                base: AvifEncodeOptions {
                    quality: 95.0,
                    speed: 10,
                    ..AvifEncodeOptions::default()
                },
                gain_map: AvifEncodeOptions {
                    quality: 95.0,
                    speed: 10,
                    ..AvifEncodeOptions::default()
                },
                include_xmp,
            },
            &budget,
        )
        .unwrap();
        assert!(contains_subslice(&avif, b"tmap"));
        let (fmt, dec) = decode_auto(&avif, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Avif);
        assert_eq!(
            dec.gain_map.as_ref().unwrap().image_format,
            GainMapImageFormat::Av1
        );
        check_recon(label, &dec, 0.18);
        if !include_xmp {
            maybe_dump("ultrahdr.avif", &avif);
        }
        // Truncated AVIF never panics.
        for cut in [0, 16, avif.len() / 2, avif.len() - 1] {
            let _ = decode_auto(&avif[..cut], &budget);
        }
    }

    // JXL: jhgm box (mono + rgb), registry round-trip, bare codestream when None.
    for (gm, label) in [(&gm_mono, "jxl_mono"), (&gm_rgb, "jxl_rgb")] {
        let jxl = encode_ultrahdr_jxl(&sdr, gm, &budget).unwrap();
        assert!(contains_subslice(&jxl, b"jhgm"));
        let pf = check_container_preflight(&jxl, &budget).unwrap();
        assert!(pf.has_gain_map, "{label}: preflight missed jhgm");
        let (fmt, dec) = decode_auto(&jxl, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Jxl);
        assert_eq!(
            dec.gain_map.as_ref().unwrap().image_format,
            GainMapImageFormat::Jxl
        );
        check_recon(label, &dec, 0.06);

        // Registry encode_format_with_budget preserves jhgm.
        let re_enc = encode_format_with_budget(&dec, CodecFormat::Jxl, &budget).unwrap();
        let (_, re_dec) = decode_auto(&re_enc, &budget).unwrap();
        assert!(re_dec.gain_map.is_some());
        if label == "jxl_mono" {
            maybe_dump("ultrahdr.jxl", &jxl);
        }
    }
    let bare_jxl = encode_jxl_with_gain_map(&sdr.spec, &sdr.data, None, &budget).unwrap();
    assert_eq!(
        &bare_jxl[..2],
        &[0xff, 0x0a],
        "None gain_map must stay bare JXL codestream"
    );

    // jhgm box parse/encode & adversarial checks.
    let jgm = encode_gain_map_jxl(&gm_mono.image, &gm_mono.params, &budget).unwrap();
    let jhgm_payload = encode_jxl_jhgm_box(
        JxlJhgmBox {
            iso_21496: jgm.iso_21496.as_deref().unwrap(),
            color_encoding: &[],
            alt_icc: &[],
            codestream: &jgm.image_data,
        },
        &budget,
    )
    .unwrap();
    let parsed_box = parse_jxl_jhgm_box(&jhgm_payload, &budget).unwrap();
    assert_eq!(parsed_box.iso_21496, jgm.iso_21496.as_deref().unwrap());
    assert_eq!(parsed_box.codestream, &*jgm.image_data);
    let mut bad_ver = jhgm_payload.clone();
    bad_ver[0] = 99;
    assert!(parse_jxl_jhgm_box(&bad_ver, &budget).is_err());
    for cut in 0..8.min(jhgm_payload.len()) {
        assert!(parse_jxl_jhgm_box(&jhgm_payload[..cut], &budget).is_err());
    }

    // apply_gain_map_rgba_f32 in-place & alternate-primaries reconstruct_hdr_with_options.
    let mut buf = vec![[0.5, 0.5, 0.5, 0.75]; (w * h) as usize];
    apply_gain_map_rgba_f32(
        (w, h),
        &mut buf,
        &gm_mono.image,
        &gm_mono.params,
        1.5,
        &budget,
    )
    .unwrap();
    assert!(buf.iter().all(|p| p[3] == 0.75 && p[0].is_finite()));
    let mut dec_alt = sdr.clone();
    dec_alt.gain_map = Some(jgm);
    let alt_out = reconstruct_hdr_with_options(
        &dec_alt,
        &HdrReconstructOptions {
            target_headroom_log2: 1.0,
            alternate_primaries: Some(Primaries::DisplayP3),
        },
        &budget,
    )
    .unwrap();
    assert_eq!(alt_out.spec.color.transfer, TransferFn::Linear);
    assert!(reconstruct_hdr(&sdr, 1.0, &budget).is_err());
}

// ============================================================================
// 3. Mudroom Cull Telemetry
// ============================================================================

#[test]
fn cull_telemetry_sharpness_blur_exposure_hashes_noise_and_edges() {
    let budget = ResourceBudget::default();
    let (w, h) = (128u32, 128u32);

    // Off-center sharp checkerboard in grid cell (6, 1).
    let mut img = vec![[0.3, 0.3, 0.3, 1.0]; (w * h) as usize];
    for y in 18..30 {
        for x in 98..110 {
            let v = if (x + y) % 2 == 0 { 0.85 } else { 0.1 };
            img[(y * w + x) as usize] = [v, v, v, 1.0];
        }
    }
    let t1 = compute_cull_telemetry(w, h, &img, &CullOptions::default(), &budget).unwrap();
    let t2 = compute_cull_telemetry(w, h, &img, &CullOptions::default(), &budget).unwrap();
    assert_eq!(t1, t2, "cull telemetry must be bit-deterministic");
    assert_eq!(t1.sharpness.grid_tenengrad.len(), CULL_GRID_SIZE);
    assert_eq!(t1.sharpness.peak_grid_cell, (6, 1));
    assert!(t1.sharpness.grid_tenengrad[1][6] > 100.0 * t1.sharpness.center_tenengrad.max(1e-6));
    assert!(t1.noise_mad.is_none());

    // Directional motion blur: horizontal streaks (only vary in y) vs vertical streaks.
    let mut h_streak = vec![[0.0; 4]; (w * h) as usize];
    let mut v_streak = vec![[0.0; 4]; (w * h) as usize];
    let mut iso = vec![[0.0; 4]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let sy = 0.5 + 0.3 * (y as f32 * 0.4).sin();
            let sx = 0.5 + 0.3 * (x as f32 * 0.4).sin();
            h_streak[(y * w + x) as usize] = [sy, sy, sy, 1.0];
            v_streak[(y * w + x) as usize] = [sx, sx, sx, 1.0];
            let si = 0.5 * (sx + sy);
            iso[(y * w + x) as usize] = [si, si, si, 1.0];
        }
    }
    let th = compute_cull_telemetry(w, h, &h_streak, &CullOptions::default(), &budget).unwrap();
    let tv = compute_cull_telemetry(w, h, &v_streak, &CullOptions::default(), &budget).unwrap();
    let ti = compute_cull_telemetry(w, h, &iso, &CullOptions::default(), &budget).unwrap();
    assert!(th.motion_blur.anisotropy > 0.95 && th.motion_blur.blur_angle_rad.abs() < 0.05);
    assert!(
        tv.motion_blur.anisotropy > 0.95
            && (tv.motion_blur.blur_angle_rad.abs() - FRAC_PI_2).abs() < 0.05
    );
    assert!(ti.motion_blur.anisotropy < 0.1);

    // Exposure clipping, percentiles, and NaN/Inf counting.
    let mut exp_img = Vec::with_capacity(100);
    for i in 0..100 {
        let px = match i {
            0..=4 => [0.0, 0.0, 0.0, 1.0],
            5..=9 => [1.0, 0.5, 0.5, 1.0],
            10..=14 => [1.0, 1.0, 1.0, 1.0],
            15 => [f32::NAN, 0.2, 0.2, 1.0],
            16 => [f32::INFINITY, 0.2, 0.2, 1.0],
            _ => {
                let v = 0.05 + 0.85 * ((i - 17) as f32 / 82.0);
                [v, v, v, 1.0]
            }
        };
        exp_img.push(px);
    }
    let te = compute_cull_telemetry(10, 10, &exp_img, &CullOptions::default(), &budget).unwrap();
    assert_eq!(te.exposure.non_finite_pixels, 2);
    assert!((te.exposure.clipped_highlight_all_pct - 5.0).abs() < 1e-4);
    assert!(te.exposure.clipped_highlight_any_pct >= 10.0);
    assert!(te.exposure.crushed_shadow_all_pct >= 5.0);
    let p = te.exposure.percentiles;
    assert!(
        p.p1 <= p.p5
            && p.p5 <= p.p25
            && p.p25 <= p.p50
            && p.p50 <= p.p75
            && p.p75 <= p.p95
            && p.p95 <= p.p99
    );
    assert!(te.exposure.mean_luma.is_finite());

    // Flat images (including non-multiple-of-9 width 100) have exact zero pHash/dHash.
    for val in [0.1f32, 0.3, 0.9] {
        let flat = vec![[val, val, val, 1.0]; 100 * 100];
        let tf = compute_cull_telemetry(100, 100, &flat, &CullOptions::default(), &budget).unwrap();
        assert_eq!(tf.phash, 0, "flat {val} phash != 0");
        assert_eq!(tf.dhash, 0, "flat {val} dhash != 0");
    }

    // pHash/dHash invariance to brightness/contrast & Hamming clustering.
    let mut pat_a = vec![[0.0; 4]; 64 * 64];
    let mut pat_b = vec![[0.0; 4]; 64 * 64];
    let mut pat_c = vec![[0.0; 4]; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            let v = 0.2
                + 0.3 * (x as f32 / 64.0)
                + 0.2 * ((x as f32 * 0.15).sin() * (y as f32 * 0.12).cos());
            pat_a[y * 64 + x] = [v, v, v, 1.0];
            let vb = v * 0.7 + 0.15;
            pat_b[y * 64 + x] = [vb, vb, vb, 1.0];
            let vc = 0.9 - v;
            pat_c[y * 64 + x] = [vc, vc, vc, 1.0];
        }
    }
    let ha = compute_cull_telemetry(64, 64, &pat_a, &CullOptions::default(), &budget).unwrap();
    let hb = compute_cull_telemetry(64, 64, &pat_b, &CullOptions::default(), &budget).unwrap();
    let hc = compute_cull_telemetry(64, 64, &pat_c, &CullOptions::default(), &budget).unwrap();
    assert!(hamming_distance(ha.phash, hb.phash) <= 2);
    assert!(hamming_distance(ha.dhash, hb.dhash) <= 2);
    assert!(hamming_distance(ha.phash, hc.phash) >= 40);
    let clusters = cluster_hashes_hamming(&[ha.phash, hc.phash, hb.phash], 4, &budget).unwrap();
    assert_eq!(clusters.len(), 2);
    assert_eq!(clusters[0].members, vec![0, 2]);
    assert_eq!(clusters[1].members, vec![1]);
    assert!(cluster_hashes_hamming(&[0], 65, &budget).is_err());
    assert!(cluster_hashes_hamming(&vec![0u64; MAX_CLUSTER_HASHES + 1], 4, &budget).is_err());

    // Flat-patch MAD noise recovery (sigma = 0.02) + thin image (1000x5, 5x1000) regression.
    let noise_opts = CullOptions {
        compute_noise: true,
        ..CullOptions::default()
    };
    let mut rng = XorShift64(0x9015_e001);
    let mut noisy = vec![[0.0; 4]; 128 * 128];
    for y in 0..128 {
        for x in 0..128 {
            let base = if x < 64 { 0.4 } else { 0.7 };
            let v = (base + 0.02 * rng.next_gauss()).clamp(0.0, 1.0);
            noisy[y * 128 + x] = [v, v, v, 1.0];
        }
    }
    let tn = compute_cull_telemetry(128, 128, &noisy, &noise_opts, &budget).unwrap();
    let sigma = tn.noise_mad.unwrap();
    assert!((sigma - 0.02).abs() < 0.008, "unexpected MAD sigma={sigma}");
    for (tw, th) in [(1, 1), (2, 2), (5, 5), (1000, 5), (5, 1000)] {
        let thin = vec![[0.4, 0.4, 0.4, 1.0]; (tw * th) as usize];
        let tt = compute_cull_telemetry(tw, th, &thin, &noise_opts, &budget).unwrap();
        assert!(tt.noise_mad.unwrap().is_finite() && tt.noise_mad.unwrap() < 1e-5);
    }

    // Invalid options & tight budget rejected.
    let bad_opts = CullOptions {
        shadow_crush_threshold: 0.5,
        highlight_clip_threshold: 0.5,
        ..CullOptions::default()
    };
    assert!(compute_cull_telemetry(4, 4, &vec![[0.5; 4]; 16], &bad_opts, &budget).is_err());
    let tiny = ResourceBudget {
        max_live_bytes: 64,
        ..ResourceBudget::default()
    };
    assert!(compute_cull_telemetry(w, h, &img, &CullOptions::default(), &tiny).is_err());
}

// ============================================================================
// 4. Mudroom LookProfile Solver
// ============================================================================

fn make_natural_proxy(w: u32, h: u32, ev: f32, warm: f32, chroma: f32) -> Vec<[f32; 4]> {
    let gain = 2.0f32.powf(ev);
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32) / ((h - 1).max(1) as f32);
        for x in 0..w {
            let u = (x as f32) / ((w - 1).max(1) as f32);
            let lum = 0.02 + 0.55 * (0.65 * v + 0.35 * u).powf(1.4);
            let (dr, dg, db) = if u < 0.35 {
                (0.0, 0.0, 0.0) // neutral patch for reliable WB
            } else if u < 0.7 {
                (0.14 * lum, 0.02 * lum, -0.10 * lum) // warm / skin-ish
            } else {
                (-0.08 * lum, 0.08 * lum, -0.02 * lum) // foliage
            };
            let r = ((lum + dr * chroma) * gain * (1.0 + warm)).max(0.0);
            let g = ((lum + dg * chroma) * gain).max(0.0);
            let b = ((lum + db * chroma) * gain * (1.0 - warm)).max(0.0);
            out.push([r, g, b, 1.0]);
        }
    }
    out
}

fn assert_solve_finite(r: &SolveResult) {
    let d = r.delta;
    for v in [
        d.ev_delta,
        d.wb_temp_delta,
        d.wb_tint_delta,
        d.black_lift,
        d.shadow_lift,
        d.highlight_protect,
        d.contrast_delta,
        d.chroma_scale,
        r.residual_l,
        r.residual_c,
        r.wb_confidence,
        r.clipped_hl_pct,
    ] {
        assert!(v.is_finite(), "non-finite field in {r:?}");
    }
    assert!((0.0..=1.0).contains(&r.wb_confidence));
    assert!((0.0..=100.0).contains(&r.clipped_hl_pct));
}

#[test]
fn look_profile_oklab_solve_outliers_smoothing_and_latency() {
    let budget = ResourceBudget::default();

    // OKLab round-trip.
    for rgb in [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.8, 0.2, 0.1],
        [0.1, 0.6, 0.4],
    ] {
        let lab = linear_srgb_to_oklab(rgb);
        let back = oklab_to_linear_srgb(lab);
        for c in 0..3 {
            assert!(
                (back[c] - rgb[c]).abs() < 1e-5,
                "oklab rt {rgb:?} -> {back:?}"
            );
        }
    }

    let hero = make_natural_proxy(256, 256, 0.0, 0.0, 1.0);
    let profile = extract_look_profile(256, 256, &hero, &budget).unwrap();
    assert_eq!(profile.version, LOOK_PROFILE_VERSION);
    profile.validate().unwrap();
    let profile_multi: LookProfile =
        extract_look_profile_from_refs(&[(256, 256, &hero), (256, 256, &hero)], &budget).unwrap();
    assert_eq!(profile_multi.version, profile.version);
    profile_multi.validate().unwrap();
    assert!(extract_look_profile_from_refs(&[], &budget).is_err());
    let mut bad_prof = profile;
    bad_prof.version = 999;
    assert!(bad_prof.validate().is_err());

    // Identity self-solve.
    let s_id = solve_look_profile(256, 256, &hero, &profile, &budget).unwrap();
    let s_id2 = solve_look_profile(256, 256, &hero, &profile, &budget).unwrap();
    assert_eq!(s_id, s_id2, "solver must be bit-deterministic");
    assert_solve_finite(&s_id);
    assert_eq!(s_id.status, SolveStatus::Matched, "{s_id:?}");
    assert!(s_id.delta.ev_delta.abs() < 0.08);
    assert!(s_id.residual_l < 0.02);

    // Perturbed exposure (-0.9 EV) & chroma (0.8) recovers cleanly.
    let dark = make_natural_proxy(256, 256, -0.9, 0.0, 0.8);
    let s_dark = solve_look_profile(256, 256, &dark, &profile, &budget).unwrap();
    assert_solve_finite(&s_dark);
    assert_eq!(s_dark.status, SolveStatus::Matched, "{s_dark:?}");
    assert!(
        s_dark.delta.ev_delta > 0.5,
        "expected positive EV: {s_dark:?}"
    );
    assert!(s_dark.residual_l < 0.05, "high residual_l: {s_dark:?}");
    let mut edited = dark.clone();
    apply_edit_delta_rgba_f32(&mut edited, &s_dark.delta).unwrap();
    assert!(edited.iter().all(|p| p.iter().all(|v| v.is_finite())));

    // Clamped status with tight max_ev_delta and generous residual/key limits.
    let mut tight_prof = profile;
    tight_prof.bounds.max_ev_delta = 0.25;
    tight_prof.bounds.max_residual_l = 0.5;
    tight_prof.bounds.max_residual_c = 0.5;
    tight_prof.bounds.max_key_delta = 1.0;
    let s_clamp = solve_look_profile(256, 256, &dark, &tight_prof, &budget).unwrap();
    assert_solve_finite(&s_clamp);
    assert_eq!(s_clamp.status, SolveStatus::Clamped, "{s_clamp:?}");
    assert!(s_clamp.reasons.contains(&OutlierReason::ClampedExposure));

    // Degenerate / clipped / monochrome / bimodal mixed-lighting outliers.
    for (label, px) in [
        ("zero", [0.0, 0.0, 0.0, 1.0]),
        ("nan", [f32::NAN, f32::NAN, f32::NAN, 1.0]),
        ("inf", [f32::INFINITY, 1.0, 1.0, 1.0]),
        ("white", [1.0, 1.0, 1.0, 1.0]),
    ] {
        let buf = vec![px; 64 * 64];
        let sr = solve_look_profile(64, 64, &buf, &profile, &budget).unwrap();
        assert_solve_finite(&sr);
        assert_eq!(sr.status, SolveStatus::Outlier, "{label}: {sr:?}");
    }
    let vivid_hero = make_natural_proxy(128, 128, 0.0, 0.0, 6.0);
    let vivid_prof = extract_look_profile(128, 128, &vivid_hero, &budget).unwrap();
    let mono = make_natural_proxy(128, 128, 0.0, 0.0, 0.0);
    let s_mono = solve_look_profile(128, 128, &mono, &vivid_prof, &budget).unwrap();
    assert_solve_finite(&s_mono);
    assert_eq!(s_mono.status, SolveStatus::Outlier, "{s_mono:?}");
    assert!(s_mono.reasons.contains(&OutlierReason::MonochromeMismatch));

    let mut bimodal = vec![[0.0; 4]; 128 * 128];
    for y in 0..128 {
        let l = 0.15 + 0.35 * (y as f32 / 127.0);
        for x in 0..128 {
            bimodal[y * 128 + x] = if x < 64 {
                [l * 1.8, l * 0.7, l * 0.15, 1.0] // strong warm orange
            } else {
                [l * 0.15, l * 0.7, l * 1.8, 1.0] // strong cool blue
            };
        }
    }
    let s_bi = solve_look_profile(128, 128, &bimodal, &profile, &budget).unwrap();
    assert_solve_finite(&s_bi);
    assert_eq!(s_bi.status, SolveStatus::Outlier, "{s_bi:?}");

    // Temporal smoothing: damps jitter, skips outlier, respects scene cut.
    let mk = |ev: f32, status: SolveStatus| SolveResult {
        delta: EditDelta {
            ev_delta: ev,
            ..EditDelta::identity()
        },
        residual_l: 0.01,
        residual_c: 0.01,
        wb_confidence: 0.9,
        clipped_hl_pct: 0.0,
        status,
        reasons: Vec::new(),
    };
    let seq = vec![
        mk(0.0, SolveStatus::Matched),
        mk(0.4, SolveStatus::Matched),
        mk(0.0, SolveStatus::Matched),
        mk(0.9, SolveStatus::Outlier),
        mk(2.2, SolveStatus::Matched),
    ];
    let sm = smooth_edit_deltas(&seq, &TemporalSmoothOptions::default()).unwrap();
    assert!(sm[1].ev_delta < 0.35 && sm[1].ev_delta > 0.05);
    assert_eq!(sm[3].ev_delta, 0.9, "outlier must stay untouched");
    assert_eq!(
        sm[4].ev_delta, 2.2,
        "scene cut beyond max_ev_jump must not bleed"
    );
    assert!(
        smooth_edit_deltas(
            &seq,
            &TemporalSmoothOptions {
                window_radius: 65,
                ..TemporalSmoothOptions::default()
            }
        )
        .is_err()
    );

    // Latency check on 256x256 and 512x512 proxies (< 3 ms enforced in release).
    for edge in [256u32, 512u32] {
        let proxy = make_natural_proxy(edge, edge, -0.7, 0.05, 0.9);
        let _ = solve_look_profile(edge, edge, &proxy, &profile, &budget).unwrap();
        let mut us = Vec::new();
        for _ in 0..9 {
            let t0 = Instant::now();
            let _ = solve_look_profile(edge, edge, &proxy, &profile, &budget).unwrap();
            us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        us.sort_by(f64::total_cmp);
        let med_us = us[us.len() / 2];
        eprintln!("LOOK_SOLVE_{edge}x{edge}_MED_US={med_us:.1}");
        #[cfg(not(debug_assertions))]
        assert!(
            med_us < 3_000.0,
            "LookProfile {edge}x{edge} median {med_us:.1} us >= 3000 us"
        );
    }
}

// ============================================================================
// 5. ICC Soft-Proofing & Output Sharpening
// ============================================================================

fn s15f16(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn xyz_tag(x: f64, y: f64, z: f64) -> Vec<u8> {
    let mut b = Vec::with_capacity(20);
    b.extend_from_slice(b"XYZ \0\0\0\0");
    b.extend_from_slice(&s15f16(x));
    b.extend_from_slice(&s15f16(y));
    b.extend_from_slice(&s15f16(z));
    b
}

fn curv_tag(entries: &[u16]) -> Vec<u8> {
    let mut b = Vec::with_capacity(12 + entries.len() * 2);
    b.extend_from_slice(b"curv\0\0\0\0");
    b.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for &e in entries {
        b.extend_from_slice(&e.to_be_bytes());
    }
    b
}

fn build_icc_v2(
    class: &[u8; 4],
    space: &[u8; 4],
    pcs: &[u8; 4],
    tags: &[(&[u8; 4], Vec<u8>)],
) -> Vec<u8> {
    let table_len = 4 + tags.len() * 12;
    let mut off = 128 + table_len;
    let mut table = Vec::with_capacity(table_len);
    table.extend_from_slice(&(tags.len() as u32).to_be_bytes());
    let mut body = Vec::new();
    for (sig, payload) in tags {
        table.extend_from_slice(*sig);
        table.extend_from_slice(&(off as u32).to_be_bytes());
        table.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        body.extend_from_slice(payload);
        let pad = (4 - (payload.len() % 4)) % 4;
        body.resize(body.len() + pad, 0);
        off += payload.len() + pad;
    }
    let total = 128 + table.len() + body.len();
    let mut hdr = vec![0u8; 128];
    hdr[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    hdr[8..12].copy_from_slice(&[2, 0x40, 0, 0]);
    hdr[12..16].copy_from_slice(class);
    hdr[16..20].copy_from_slice(space);
    hdr[20..24].copy_from_slice(pcs);
    hdr[36..40].copy_from_slice(b"acsp");
    // D50 PCS illuminant.
    hdr[68..72].copy_from_slice(&s15f16(0.9642));
    hdr[72..76].copy_from_slice(&s15f16(1.0));
    hdr[76..80].copy_from_slice(&s15f16(0.8249));
    hdr.extend_from_slice(&table);
    hdr.extend_from_slice(&body);
    hdr
}

fn build_mft1_tag(in_ch: u8, out_ch: u8, grid: u8, clut: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"mft1\0\0\0\0");
    b.extend_from_slice(&[in_ch, out_ch, grid, 0]);
    for r in 0..3 {
        for c in 0..3 {
            b.extend_from_slice(&s15f16(if r == c { 1.0 } else { 0.0 }));
        }
    }
    for _ in 0..in_ch {
        for i in 0..=255u8 {
            b.push(i);
        }
    }
    b.extend_from_slice(clut);
    for _ in 0..out_ch {
        for i in 0..=255u8 {
            b.push(i);
        }
    }
    b
}

#[test]
fn icc_softproof_intents_bpc_paper_white_cmyk_and_gamut_mask() {
    let budget = ResourceBudget::default();
    let srgb = ColorProfile::srgb();
    let p3 = ColorProfile::display_p3();

    // sRGB -> sRGB -> sRGB identity.
    let id_tf =
        SoftProofTransform::new(&srgb, &srgb, &srgb, SoftProofOptions::default(), &budget).unwrap();
    let src = vec![
        [0.0, 0.0, 0.0, 1.0],
        [0.5, 0.5, 0.5, 1.0],
        [1.0, 0.0, 0.0, 0.5],
        [1.0, 1.0, 1.0, 1.0],
    ];
    let mut dst = vec![[0.0; 4]; src.len()];
    let rep = id_tf
        .apply_rgba_f32(&src, &mut dst, false, &budget)
        .unwrap();
    assert_eq!(rep.out_of_gamut_pixels, 0);
    assert_eq!(rep.out_of_gamut_pct, 0.0);
    for (s, d) in src.iter().zip(&dst) {
        for c in 0..4 {
            assert!((s[c] - d[c]).abs() < 2e-3, "identity drift {s:?} -> {d:?}");
        }
    }

    // Display P3 -> sRGB -> Display P3 flags saturated P3 primaries, not neutral grays.
    let p3_src = vec![
        [0.5, 0.5, 0.5, 1.0],
        [0.2, 0.2, 0.2, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
    ];
    for intent in [
        RenderingIntent::Perceptual,
        RenderingIntent::RelativeColorimetric,
        RenderingIntent::Saturation,
        RenderingIntent::AbsoluteColorimetric,
    ] {
        let tf = SoftProofTransform::new(
            &p3,
            &srgb,
            &p3,
            SoftProofOptions {
                intent,
                ..SoftProofOptions::default()
            },
            &budget,
        )
        .unwrap();
        let mut out = vec![[0.0; 4]; 4];
        let r = tf
            .apply_rgba_f32(&p3_src, &mut out, false, &budget)
            .unwrap();
        assert_eq!(r.out_of_gamut_mask, vec![0, 0, 255, 255], "{intent:?}");
        assert!((r.out_of_gamut_pct - 50.0).abs() < 1e-4);
        assert!(r.max_gamut_delta_e > 5.0);

        let mut in_place = p3_src.clone();
        let r_ip = tf
            .apply_rgba_f32_in_place(&mut in_place, false, &budget)
            .unwrap();
        assert_eq!(out, in_place);
        assert_eq!(r, r_ip);
    }

    // emit_mask: false skips mask allocation while keeping counts.
    let tf_nomask = SoftProofTransform::new(
        &p3,
        &srgb,
        &p3,
        SoftProofOptions {
            emit_mask: false,
            ..SoftProofOptions::default()
        },
        &budget,
    )
    .unwrap();
    let r_nm = tf_nomask
        .apply_rgba_f32(&p3_src, &mut dst, false, &budget)
        .unwrap();
    assert!(r_nm.out_of_gamut_mask.is_empty());
    assert_eq!(r_nm.out_of_gamut_pixels, 2);

    // Synthetic matte paper ICC v2 profile: lifted black (0.06) + warm dim paper white.
    let trc: Vec<u16> = (0..=255)
        .map(|i| {
            let t = (i as f64) / 255.0;
            ((0.06 + 0.94 * t) * 65535.0).round() as u16
        })
        .collect();
    let paper_bytes = build_icc_v2(
        b"prtr",
        b"RGB ",
        b"XYZ ",
        &[
            (b"wtpt", xyz_tag(0.86, 0.85, 0.60)),
            (b"rXYZ", xyz_tag(0.4360747, 0.2225045, 0.0139322)),
            (b"gXYZ", xyz_tag(0.3850649, 0.7168786, 0.0971045)),
            (b"bXYZ", xyz_tag(0.1430804, 0.0606169, 0.7141733)),
            (b"rTRC", curv_tag(&trc)),
            (b"gTRC", curv_tag(&trc)),
            (b"bTRC", curv_tag(&trc)),
        ],
    );
    let paper = ColorProfile::from_icc(&paper_bytes, &budget).unwrap();
    let ramp: Vec<[f32; 4]> = (0..=10)
        .map(|i| {
            let v = (i as f32) / 10.0;
            [v, v, v, 1.0]
        })
        .collect();

    let tf_bpc = SoftProofTransform::new(
        &srgb,
        &paper,
        &srgb,
        SoftProofOptions {
            black_point_compensation: true,
            simulate_paper_white: true,
            ..SoftProofOptions::default()
        },
        &budget,
    )
    .unwrap();
    let tf_nobpc = SoftProofTransform::new(
        &srgb,
        &paper,
        &srgb,
        SoftProofOptions {
            black_point_compensation: false,
            simulate_paper_white: false,
            ..SoftProofOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert!(tf_bpc.proof_black_point_y() > 0.05);
    let mut out_bpc = vec![[0.0; 4]; ramp.len()];
    let mut out_nobpc = vec![[0.0; 4]; ramp.len()];
    tf_bpc
        .apply_rgba_f32(&ramp, &mut out_bpc, false, &budget)
        .unwrap();
    tf_nobpc
        .apply_rgba_f32(&ramp, &mut out_nobpc, false, &budget)
        .unwrap();
    for w in out_bpc.windows(2) {
        assert!(
            w[0][1] <= w[1][1] + 1e-6,
            "BPC ramp not monotonic: {out_bpc:?}"
        );
        assert!(w[0].iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
    // BPC keeps deep shadow 0.2 separated from 0.0; without BPC both crush to paper black.
    assert!(
        out_bpc[2][1] > out_bpc[0][1] + 0.02,
        "BPC failed to separate shadows"
    );
    assert!(
        (out_nobpc[2][1] - out_nobpc[0][1]).abs() < 0.005,
        "no-BPC should crush <0.06"
    );
    // Paper white shifts [1,1,1] warm and dimmer than 1.0.
    let pw = out_bpc[10];
    assert!(
        pw[0] > pw[2] + 0.05 && pw[1] < 0.98,
        "paper white not warm/dim: {pw:?}"
    );

    // NaN / Inf clamped cleanly to [0, 1].
    let mut bad = vec![[f32::NAN, f32::INFINITY, -5.0, 2.0]];
    tf_bpc
        .apply_rgba_f32_in_place(&mut bad, true, &budget)
        .unwrap();
    assert!(
        bad[0]
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
    );

    // Synthetic CMYK ICC v2 proofing profile (Lab PCS, 2x2x2x2 A2B0 + 2x2x2 B2A0).
    let mut a2b_clut = Vec::with_capacity(16 * 3);
    for c in 0..2u8 {
        for m in 0..2u8 {
            for y in 0..2u8 {
                for k in 0..2u8 {
                    let l = if k == 1 {
                        20
                    } else {
                        240u8.saturating_sub((c + m + y) * 60)
                    };
                    a2b_clut.extend_from_slice(&[l, 128, 128]);
                }
            }
        }
    }
    let mut b2a_clut = Vec::with_capacity(8 * 4);
    for l in 0..2u8 {
        for _a in 0..2u8 {
            for _b in 0..2u8 {
                let k = if l == 0 { 255 } else { 0 };
                b2a_clut.extend_from_slice(&[0, 0, 0, k]);
            }
        }
    }
    let cmyk_ok_bytes = build_icc_v2(
        b"prtr",
        b"CMYK",
        b"Lab ",
        &[
            (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
            (b"A2B0", build_mft1_tag(4, 3, 2, &a2b_clut)),
            (b"B2A0", build_mft1_tag(3, 4, 2, &b2a_clut)),
        ],
    );
    let cmyk_ok = ColorProfile::from_icc(&cmyk_ok_bytes, &budget).unwrap();
    let tf_cmyk =
        SoftProofTransform::new(&srgb, &cmyk_ok, &srgb, SoftProofOptions::default(), &budget)
            .unwrap();
    let mut cmyk_out = vec![[0.0; 4]; 4];
    let cmyk_rep = tf_cmyk
        .apply_rgba_f32(&src, &mut cmyk_out, false, &budget)
        .unwrap();
    assert!(cmyk_rep.out_of_gamut_pixels >= 1); // pure red is OOG in neutral-only CMYK
    assert!(
        SoftProofTransform::new(&cmyk_ok, &srgb, &srgb, SoftProofOptions::default(), &budget)
            .is_err()
    );
    assert!(
        SoftProofTransform::new(&srgb, &srgb, &cmyk_ok, SoftProofOptions::default(), &budget)
            .is_err()
    );

    let cmyk_no_b2a_bytes = build_icc_v2(
        b"prtr",
        b"CMYK",
        b"Lab ",
        &[
            (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
            (b"A2B0", build_mft1_tag(4, 3, 2, &a2b_clut)),
        ],
    );
    let cmyk_no_b2a = ColorProfile::from_icc(&cmyk_no_b2a_bytes, &budget).unwrap();
    assert!(
        SoftProofTransform::new(
            &srgb,
            &cmyk_no_b2a,
            &srgb,
            SoftProofOptions::default(),
            &budget
        )
        .is_err()
    );
    assert!(
        SoftProofTransform::new(
            &srgb,
            &srgb,
            &srgb,
            SoftProofOptions {
                gamut_delta_e_threshold: f32::NAN,
                ..SoftProofOptions::default()
            },
            &budget,
        )
        .is_err()
    );
}

#[test]
fn output_sharpen_media_ppi_halo_and_bounds() {
    let budget = ResourceBudget::default();
    let matte_opts = OutputSharpenOptions {
        media: PrintMedia::Matte,
        ..OutputSharpenOptions::default()
    };
    let glossy_opts = OutputSharpenOptions {
        media: PrintMedia::Glossy,
        ..OutputSharpenOptions::default()
    };
    let (ms, mg) = matte_opts.resolved_kernel_params();
    let (gs, gg) = glossy_opts.resolved_kernel_params();
    assert!(ms > gs && mg > gg);

    let (s150, _) = OutputSharpenOptions {
        target_ppi: 150.0,
        ..glossy_opts
    }
    .resolved_kernel_params();
    let (s600, _) = OutputSharpenOptions {
        target_ppi: 600.0,
        ..glossy_opts
    }
    .resolved_kernel_params();
    assert!(s600 > s150);
    let (d10, _) = OutputSharpenOptions {
        viewing_distance_in: 10.0,
        ..glossy_opts
    }
    .resolved_kernel_params();
    let (d28, _) = OutputSharpenOptions {
        viewing_distance_in: 28.0,
        ..glossy_opts
    }
    .resolved_kernel_params();
    assert!(d28 > d10);
    let (_, g_lo) = OutputSharpenOptions {
        amount: SharpenAmount::Low,
        ..glossy_opts
    }
    .resolved_kernel_params();
    let (_, g_hi) = OutputSharpenOptions {
        amount: SharpenAmount::High,
        ..glossy_opts
    }
    .resolved_kernel_params();
    assert!(g_lo < gg && gg < g_hi);

    // Step edge: Matte boosts more than Glossy, halo_limit strictly caps delta, alpha preserved.
    let (w, h) = (32u32, 16u32);
    let mut base = vec![[0.0; 4]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let v = if x < 16 { 0.25 } else { 0.75 };
            base[(y * w + x) as usize] = [v, v, v, 0.6];
        }
    }
    let mut im_m = base.clone();
    let mut im_g = base.clone();
    sharpen_for_output_rgba_f32(w, h, &mut im_m, &matte_opts, &budget).unwrap();
    sharpen_for_output_rgba_f32(w, h, &mut im_g, &glossy_opts, &budget).unwrap();
    let idx = (8 * w + 16) as usize;
    assert!(im_m[idx][0] > im_g[idx][0] && im_g[idx][0] > 0.75);
    assert!(
        im_m.iter()
            .all(|p| p[3] == 0.6 && p.iter().all(|&v| (0.0..=1.0).contains(&v)))
    );

    let mut im_halo = base.clone();
    sharpen_for_output_rgba_f32(
        w,
        h,
        &mut im_halo,
        &OutputSharpenOptions {
            halo_limit: 0.05,
            amount: SharpenAmount::High,
            ..matte_opts
        },
        &budget,
    )
    .unwrap();
    for (b, s) in base.iter().zip(&im_halo) {
        assert!((s[0] - b[0]).abs() <= 0.05 + 1e-6);
    }

    // Flat image unchanged; 1x1 works; invalid PPI & tight budget rejected.
    let mut flat = vec![[0.4, 0.5, 0.6, 1.0]; 16 * 16];
    let flat_orig = flat.clone();
    sharpen_for_output_rgba_f32(16, 16, &mut flat, &matte_opts, &budget).unwrap();
    assert_eq!(flat, flat_orig);
    let mut one = vec![[f32::NAN, 2.0, -1.0, 0.5]];
    sharpen_for_output_rgba_f32(1, 1, &mut one, &glossy_opts, &budget).unwrap();
    assert!(
        one[0]
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
    );

    for bad_ppi in [MIN_OUTPUT_PPI - 1.0, MAX_OUTPUT_PPI + 1.0, f32::NAN] {
        assert!(
            sharpen_for_output_rgba_f32(
                w,
                h,
                &mut base.clone(),
                &OutputSharpenOptions {
                    target_ppi: bad_ppi,
                    ..glossy_opts
                },
                &budget,
            )
            .is_err()
        );
    }
    let tiny = ResourceBudget {
        max_live_bytes: 16,
        ..ResourceBudget::default()
    };
    assert!(sharpen_for_output_rgba_f32(w, h, &mut base.clone(), &matte_opts, &tiny).is_err());
}
