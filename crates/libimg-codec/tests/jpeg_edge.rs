#![cfg(feature = "jpeg")]

use image::ImageFormat;
use libimg_codec::{ContainerKind, check_container_preflight, decode_jpeg, sniff_container};
use libimg_core::{BudgetKind, ChannelLayout, ImgError, PixelFormat, ResourceBudget};
use libimg_test::containers::{JpegMode, JpegSubsampling, encode_jpeg_synthetic};
use libimg_test::fuzz::{assert_budget_exceeded, assert_rejected_safely, truncate_bytes};
use libimg_test::generators::ramp_rgba_f32;
use libimg_test::oracles::{compute_rgba_f32_metrics, to_image_rgba8, zune_decode_jpeg_rgb};

fn smooth_rgb_and_luma(width: u16, height: u16) -> (Vec<u8>, Vec<u8>) {
    let rgba_f32 = ramp_rgba_f32(u32::from(width), u32::from(height), 1.0);
    let rgba_img = to_image_rgba8(u32::from(width), u32::from(height), &rgba_f32);
    let raw = rgba_img.into_raw();
    let mut rgb = Vec::with_capacity(usize::from(width) * usize::from(height) * 3);
    let mut luma = Vec::with_capacity(usize::from(width) * usize::from(height));
    for px in raw.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
        let y = (0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2]))
            .round()
            .clamp(0.0, 255.0) as u8;
        luma.push(y);
    }
    (rgb, luma)
}

fn assert_u8_close(a: &[u8], b: &[u8], max_tol: u8, mean_tol: f64, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_d = 0u8;
    let mut sum = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x.abs_diff(y);
        max_d = max_d.max(d);
        sum += u64::from(d);
    }
    let mean = sum as f64 / a.len().max(1) as f64;
    assert!(
        max_d <= max_tol && mean <= mean_tol,
        "{label}: max_abs={max_d} (tol {max_tol}), mean_abs={mean:.4} (tol {mean_tol:.4})"
    );
}

/// Documented IDCT + chroma-subsampling RMSE tolerances against uncompressed RGB/Luma ground truth:
/// - `4:4:4` / `Y8`: IDCT RMSE <= 0.030 across all dims (`1x1`..`64x48`).
/// - `4:2:2` / `4:2:0`: IDCT + 2x2 chroma-subsampling RMSE <= 0.030 on `>= 17x13`,
///   and <= 0.100 on tiny `< 16px` full-range ramps (`7x9` has step `1/6 ≈ 0.167` per pixel,
///   so 2x2 chroma averaging alone has ~0.083 Nyquist error).
///
/// Cross-decoder differential oracle (`decode_jpeg` vs `zune_decode_jpeg_rgb` / `image`):
/// `<= 1` LSB on `Y8`, `<= 3` LSB on `4:4:4` RGB, `<= 4` LSB on subsampled `4:2:2` / `4:2:0` RGB
/// (independent 13-bit integer IDCT, YCbCr->RGB, and triangle chroma-upsampling rounding).
#[test]
fn jpeg_edge_subsampling_progressive_dri_and_odd_mcu_differential() {
    let dims = [(1u16, 1u16), (7, 9), (17, 13), (33, 19), (64, 48)];
    let configs = [
        (JpegSubsampling::S444, JpegMode::BaselineSof0, 0u16, false),
        (JpegSubsampling::S422, JpegMode::BaselineSof0, 0, true),
        (JpegSubsampling::S420, JpegMode::BaselineSof0, 0, true),
        (JpegSubsampling::Y8, JpegMode::BaselineSof0, 0, false),
        (JpegSubsampling::S420, JpegMode::BaselineSof0, 2, true),
        (JpegSubsampling::S444, JpegMode::ProgressiveSof2, 0, false),
        (JpegSubsampling::S420, JpegMode::ProgressiveSof2, 2, true),
        (JpegSubsampling::Y8, JpegMode::ProgressiveSof2, 1, false),
    ];

    for (w, h) in dims {
        let (rgb, luma) = smooth_rgb_and_luma(w, h);
        let gt_rgba: Vec<[f32; 4]> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| {
                [
                    f32::from(c[0]) / 255.0,
                    f32::from(c[1]) / 255.0,
                    f32::from(c[2]) / 255.0,
                    1.0,
                ]
            })
            .collect();
        let gt_luma_rgba: Vec<[f32; 4]> = luma
            .iter()
            .map(|&y| {
                let f = f32::from(y) / 255.0;
                [f, f, f, 1.0]
            })
            .collect();

        for (subsamp, mode, dri, is_subsampled) in configs {
            let rmse_tol = if is_subsampled && w < 16 {
                0.100
            } else {
                0.030
            };
            let src_pixels = if subsamp == JpegSubsampling::Y8 {
                &luma
            } else {
                &rgb
            };
            let jpg = encode_jpeg_synthetic(w, h, subsamp, mode, dri, src_pixels);
            assert_eq!(sniff_container(&jpg), ContainerKind::Jpeg);

            let report = check_container_preflight(&jpg, &ResourceBudget::default()).unwrap();
            assert_eq!(report.width, Some(u32::from(w)));
            assert_eq!(report.height, Some(u32::from(h)));
            if mode == JpegMode::ProgressiveSof2 {
                let expected_scans = if subsamp == JpegSubsampling::Y8 { 3 } else { 7 };
                assert_eq!(report.progressive_scans, expected_scans);
            } else {
                assert_eq!(report.progressive_scans, 1);
            }

            let decoded = decode_jpeg(&jpg, &ResourceBudget::default()).unwrap_or_else(|e| {
                panic!("decode_jpeg failed for {w}x{h} {subsamp:?} {mode:?} dri={dri}: {e}")
            });
            assert_eq!(decoded.spec.width, u32::from(w));
            assert_eq!(decoded.spec.height, u32::from(h));
            if subsamp == JpegSubsampling::Y8 {
                assert_eq!(decoded.spec.format, PixelFormat::GRAY8);
                assert_eq!(decoded.spec.format.layout, ChannelLayout::Gray);
            } else {
                assert_eq!(decoded.spec.format, PixelFormat::RGB8);
                assert_eq!(decoded.spec.format.layout, ChannelLayout::Rgb);
            }

            // 1. Cross-decoder differential match against `zune_decode_jpeg_rgb`.
            let (max_lsb, mean_lsb) = if subsamp == JpegSubsampling::Y8 {
                (1u8, 0.5)
            } else if is_subsampled {
                (4u8, 1.0)
            } else {
                (3u8, 0.5)
            };
            let (zw, zh, zrgb) = zune_decode_jpeg_rgb(&jpg).unwrap();
            assert_eq!((zw, zh), (u32::from(w), u32::from(h)));
            let dec_rgba = decoded.to_rgba_f32().unwrap();
            let zune_rgba: Vec<[f32; 4]> = zrgb
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| {
                    [
                        f32::from(c[0]) / 255.0,
                        f32::from(c[1]) / 255.0,
                        f32::from(c[2]) / 255.0,
                        1.0,
                    ]
                })
                .collect();
            let diff_zune =
                compute_rgba_f32_metrics(&dec_rgba, &zune_rgba, f64::from(max_lsb) / 255.0 + 1e-6);
            assert_eq!(
                diff_zune.mismatches, 0,
                "libimg vs zune-jpeg exceeded {max_lsb} LSB on {w}x{h} {subsamp:?} {mode:?} dri={dri}"
            );

            // 2. Cross-decoder differential match against `image` crate JPEG decoder.
            let img_ext = image::load_from_memory_with_format(&jpg, ImageFormat::Jpeg).unwrap();
            let lbl = format!("{w}x{h} {subsamp:?} {mode:?} dri={dri}");
            if subsamp == JpegSubsampling::Y8 {
                assert_u8_close(
                    &decoded.data,
                    &img_ext.to_luma8().into_raw(),
                    max_lsb,
                    mean_lsb,
                    &lbl,
                );
            } else {
                assert_u8_close(
                    &decoded.data,
                    &img_ext.to_rgb8().into_raw(),
                    max_lsb,
                    mean_lsb,
                    &lbl,
                );
            }

            // 3. Quantitative IDCT RMSE / PSNR check against original uncompressed pixels.
            let gt = if subsamp == JpegSubsampling::Y8 {
                &gt_luma_rgba
            } else {
                &gt_rgba
            };
            let gt_metrics = compute_rgba_f32_metrics(&dec_rgba, gt, 1.0);
            assert!(
                gt_metrics.rmse <= rmse_tol,
                "{w}x{h} {subsamp:?} {mode:?} dri={dri}: IDCT RMSE {:.5} > tol {rmse_tol:.5}",
                gt_metrics.rmse
            );
        }
    }
}

#[test]
fn jpeg_edge_rejects_malformed_markers_truncated_huffman_and_scan_bombs() {
    let (rgb, _) = smooth_rgb_and_luma(16, 16);
    let valid_prog = encode_jpeg_synthetic(
        16,
        16,
        JpegSubsampling::S420,
        JpegMode::ProgressiveSof2,
        2,
        &rgb,
    );

    // 1. Progressive scan count bomb (7 scans > max_scans=4).
    let tight_scans = ResourceBudget {
        max_scans: 4,
        ..ResourceBudget::default()
    };
    let err = decode_jpeg(&valid_prog, &tight_scans).unwrap_err();
    assert_budget_exceeded(&err, BudgetKind::Scans);

    // 2. Truncated Huffman bitstream / missing EOI across multiple prefix lengths.
    for cut in [2usize, 10, valid_prog.len() / 2, valid_prog.len() - 2] {
        let truncated = truncate_bytes(&valid_prog, cut);
        assert_rejected_safely(
            decode_jpeg(&truncated, &ResourceBudget::default()),
            &format!("truncated JPEG len={cut}"),
        );
    }

    // 3. Malformed marker segment length < 2 (`FF E0 00 01`).
    let bad_seg_len = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x01, 0xFF, 0xD9];
    let err = decode_jpeg(&bad_seg_len, &ResourceBudget::default()).unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));

    // 4. Malformed DRI segment length != 4 (`FF DD 00 03 01`).
    let bad_dri = [0xFF, 0xD8, 0xFF, 0xDD, 0x00, 0x03, 0x01, 0xFF, 0xD9];
    assert_rejected_safely(
        decode_jpeg(&bad_dri, &ResourceBudget::default()),
        "bad DRI len",
    );

    // 5. Truncated DHT segment before Huffman payload.
    let bad_dht = [0xFF, 0xD8, 0xFF, 0xC4, 0x00, 0x13, 0x00, 0xFF, 0xD9];
    assert_rejected_safely(
        decode_jpeg(&bad_dht, &ResourceBudget::default()),
        "bad DHT len",
    );

    // 6. Corrupt SOS header (`Ns = 5` > max 4 components).
    let mut bad_sos = vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0,
    ];
    bad_sos.extend_from_slice(&[0xFF, 0xDA, 0x00, 6, 5, 1, 0, 0, 63, 0, 0xFF, 0xD9]);
    assert_rejected_safely(
        decode_jpeg(&bad_sos, &ResourceBudget::default()),
        "bad SOS Ns",
    );
}

#[test]
fn jpeg_registry_and_encode_feature_gate() {
    use libimg_codec::{CodecFormat, DecodedImage, encode_format, register_builtin_codecs};
    use libimg_core::{CodecRegistry, DecodeCapabilities, ImageSpec};

    let mut reg = CodecRegistry::new();
    register_builtin_codecs(&mut reg).unwrap();
    let info = reg.get("jpeg").expect("jpeg registered");
    assert!(info.can_decode);
    assert_eq!(info.can_encode, cfg!(feature = "jpeg_encode"));

    let spec = ImageSpec::new(4, 4, PixelFormat::RGB8).unwrap();
    let img = DecodedImage::new(spec, DecodeCapabilities::default(), vec![128u8; 48]).unwrap();
    let res = encode_format(&img, CodecFormat::Jpeg);
    #[cfg(feature = "jpeg_encode")]
    {
        let jpg = res.expect("jpeg_encode enabled");
        assert_eq!(sniff_container(&jpg), ContainerKind::Jpeg);
    }
    #[cfg(not(feature = "jpeg_encode"))]
    assert!(matches!(res, Err(ImgError::UnsupportedFeature { .. })));
}

#[cfg(feature = "jpeg_encode")]
mod encode_tests {
    use std::sync::Arc;

    use libimg_codec::{
        CodecFormat, DecodedImage, GainMap, GainMapImageFormat, GainMapKind,
        JPEG_ICC_MAX_CHUNK_BYTES, JpegEncodeOptions, JpegSubsampling as EncSub,
        build_minimal_exif_orientation, encode_format, encode_jpeg, encode_jpeg_with_budget,
        encode_jpeg_with_options,
    };
    use libimg_core::{DecodeCapabilities, ImageSpec, Orientation};

    use super::*;

    struct ParsedMarkers {
        markers: Vec<u8>,
        sof0_comps: Vec<(u8, u8, u8)>,
        entropy_start: usize,
    }

    fn inspect_primary_jpeg(jpg: &[u8]) -> ParsedMarkers {
        assert!(jpg.len() >= 4 && jpg[0] == 0xFF && jpg[1] == 0xD8);
        assert_eq!(&jpg[jpg.len() - 2..], &[0xFF, 0xD9]);
        let mut pos = 2usize;
        let mut markers = Vec::new();
        let mut sof0_comps = Vec::new();
        let entropy_start = loop {
            assert_eq!(jpg[pos], 0xFF, "expected marker at {pos}");
            let m = jpg[pos + 1];
            markers.push(m);
            let seg_len = usize::from(u16::from_be_bytes([jpg[pos + 2], jpg[pos + 3]]));
            let payload = &jpg[pos + 4..pos + 2 + seg_len];
            if m == 0xC0 {
                assert_eq!(payload[0], 8, "SOF0 precision must be 8");
                let nf = usize::from(payload[5]);
                assert_eq!(payload.len(), 6 + 3 * nf);
                for c in payload[6..].as_chunks::<3>().0 {
                    sof0_comps.push((c[0], c[1], c[2]));
                }
            }
            pos += 2 + seg_len;
            if m == 0xDA {
                break pos;
            }
        };
        // Every 0xFF inside entropy-coded baseline scan (no DRI) must be stuffed with 0x00.
        let entropy = &jpg[entropy_start..jpg.len() - 2];
        let mut i = 0;
        while i < entropy.len() {
            if entropy[i] == 0xFF {
                assert_eq!(
                    entropy.get(i + 1),
                    Some(&0x00),
                    "unstuffed 0xFF in entropy scan at offset {i}"
                );
                i += 2;
            } else {
                i += 1;
            }
        }
        ParsedMarkers {
            markers,
            sof0_comps,
            entropy_start,
        }
    }

    fn rmse_u8(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let sum: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum();
        (sum / a.len() as f64).sqrt()
    }

    #[test]
    fn jpeg_encode_roundtrip() {
        let budget = ResourceBudget::default();
        let dims = [
            (1u16, 1u16),
            (1, 17),
            (17, 1),
            (7, 9),
            (8, 8),
            (9, 15),
            (15, 17),
            (16, 16),
            (33, 19),
            (64, 48),
        ];

        for (w, h) in dims {
            let (rgb, luma) = smooth_rgb_and_luma(w, h);
            let mut rgba = Vec::with_capacity(usize::from(w) * usize::from(h) * 4);
            for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
                rgba.extend_from_slice(&[px[0], px[1], px[2], ((i * 53) & 0xFF) as u8]);
            }

            // Gray8 (4:0:0): single-component SOF0, no chroma tables, ignores subsampling field.
            let g_spec = ImageSpec::new(u32::from(w), u32::from(h), PixelFormat::GRAY8).unwrap();
            let g_jpg = encode_jpeg_with_options(
                &g_spec,
                &luma,
                JpegEncodeOptions {
                    quality: 92,
                    subsampling: EncSub::S420,
                },
            )
            .unwrap();
            let g_jpg_444 = encode_jpeg_with_options(
                &g_spec,
                &luma,
                JpegEncodeOptions {
                    quality: 92,
                    subsampling: EncSub::S444,
                },
            )
            .unwrap();
            assert_eq!(g_jpg, g_jpg_444, "Gray8 must always emit identical 4:0:0");
            let g_info = inspect_primary_jpeg(&g_jpg);
            assert_eq!(g_info.markers, [0xE0, 0xDB, 0xC0, 0xC4, 0xC4, 0xDA]);
            assert_eq!(g_info.sof0_comps, [(1, 0x11, 0)]);
            assert_eq!(g_info.entropy_start, 328);
            let g_dec = decode_jpeg(&g_jpg, &budget).unwrap();
            assert_eq!(g_dec.spec.format, PixelFormat::GRAY8);
            assert_eq!(g_dec.dimensions(), (u32::from(w), u32::from(h)));
            let g_img = image::load_from_memory_with_format(&g_jpg, ImageFormat::Jpeg).unwrap();
            assert_u8_close(
                &g_dec.data,
                &g_img.to_luma8().into_raw(),
                1,
                0.5,
                &format!("gray {w}x{h}"),
            );
            assert!(
                rmse_u8(&g_dec.data, &luma) <= 8.0,
                "gray {w}x{h} rmse={}",
                rmse_u8(&g_dec.data, &luma)
            );

            // Rgb8 and Rgba8 (alpha-stripped -> byte-identical) for 4:4:4 and 4:2:0.
            let rgb_spec = ImageSpec::new(u32::from(w), u32::from(h), PixelFormat::RGB8).unwrap();
            let rgba_spec = ImageSpec::new(u32::from(w), u32::from(h), PixelFormat::RGBA8).unwrap();
            for (sub, expected_hv) in [(EncSub::S444, 0x11u8), (EncSub::S420, 0x22u8)] {
                let opts = JpegEncodeOptions {
                    quality: 92,
                    subsampling: sub,
                };
                let jpg = encode_jpeg_with_options(&rgb_spec, &rgb, opts).unwrap();
                let jpg_rgba = encode_jpeg_with_options(&rgba_spec, &rgba, opts).unwrap();
                assert_eq!(jpg, jpg_rgba, "Rgba8 must drop alpha identically to Rgb8");

                let info = inspect_primary_jpeg(&jpg);
                assert_eq!(
                    info.markers,
                    [0xE0, 0xDB, 0xDB, 0xC0, 0xC4, 0xC4, 0xC4, 0xC4, 0xDA]
                );
                assert_eq!(
                    info.sof0_comps,
                    [(1, expected_hv, 0), (2, 0x11, 1), (3, 0x11, 1)]
                );
                assert_eq!(info.entropy_start, 623);

                let rep = check_container_preflight(&jpg, &budget).unwrap();
                assert_eq!(rep.container, ContainerKind::Jpeg);
                assert_eq!(
                    (rep.width, rep.height),
                    (Some(u32::from(w)), Some(u32::from(h)))
                );
                assert_eq!(rep.progressive_scans, 1);

                let dec = decode_jpeg(&jpg, &budget).unwrap();
                assert_eq!(dec.spec.format, PixelFormat::RGB8);
                assert_eq!(dec.dimensions(), (u32::from(w), u32::from(h)));

                let (max_lsb, mean_lsb) = if sub == EncSub::S444 {
                    (3, 0.5)
                } else {
                    (4, 1.0)
                };
                let (zw, zh, zrgb) = zune_decode_jpeg_rgb(&jpg).unwrap();
                assert_eq!((zw, zh), (u32::from(w), u32::from(h)));
                assert_u8_close(
                    &dec.data,
                    &zrgb,
                    max_lsb,
                    mean_lsb,
                    &format!("zune {w}x{h} {sub:?}"),
                );

                let img_ext = image::load_from_memory_with_format(&jpg, ImageFormat::Jpeg).unwrap();
                assert_u8_close(
                    &dec.data,
                    &img_ext.to_rgb8().into_raw(),
                    max_lsb,
                    mean_lsb,
                    &format!("image {w}x{h} {sub:?}"),
                );

                let tol = if sub == EncSub::S420 && (w < 16 || h < 16) {
                    26.0
                } else {
                    8.0
                };
                let r = rmse_u8(&dec.data, &rgb);
                assert!(r <= tol, "rgb {w}x{h} {sub:?} rmse={r:.2} > {tol}");
            }
        }

        // Edge-replicated partial MCU padding: 1x1 and 3x5 solid black stay black (no white halo).
        for (w, h) in [(1u32, 1), (3, 5)] {
            let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
            for val in [0u8, 255] {
                let src = vec![val; (w * h * 3) as usize];
                let jpg = encode_jpeg_with_options(
                    &spec,
                    &src,
                    JpegEncodeOptions {
                        quality: 50,
                        subsampling: EncSub::S420,
                    },
                )
                .unwrap();
                let dec = decode_jpeg(&jpg, &budget).unwrap();
                assert!(
                    dec.data.iter().all(|&b| b.abs_diff(val) <= 1),
                    "solid {val} {w}x{h} drifted: {:?}",
                    &dec.data[..3]
                );
            }
        }

        // Default encode_jpeg matches encode_jpeg_with_options(Default) and encode_format.
        let spec = ImageSpec::new(17, 13, PixelFormat::RGB8).unwrap();
        let (rgb, _) = smooth_rgb_and_luma(17, 13);
        let img =
            DecodedImage::new(spec.clone(), DecodeCapabilities::default(), rgb.clone()).unwrap();
        let a = encode_jpeg(&spec, &rgb).unwrap();
        let b = encode_jpeg_with_options(&spec, &rgb, JpegEncodeOptions::default()).unwrap();
        let c = encode_format(&img, CodecFormat::Jpeg).unwrap();
        assert_eq!(a, b);
        assert_eq!(b, c);
    }

    #[test]
    fn jpeg_encode_quality_monotonicity_subsampling_and_extremes() {
        let budget = ResourceBudget::default();
        let (w, h) = (64u32, 64u32);
        let mut tex = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let fx = f64::from(x);
                let fy = f64::from(y);
                let r = 128.0 + 60.0 * (fx * 0.17).sin() + 45.0 * (fy * 0.43 + fx * 0.29).cos();
                let g = 128.0 + 55.0 * (fy * 0.23).cos() + 50.0 * ((fx - fy) * 0.61).sin();
                let b = 128.0 + 65.0 * ((fx + fy) * 0.13).sin() + 40.0 * (fx * 0.91).cos();
                tex.push(r.round().clamp(0.0, 255.0) as u8);
                tex.push(g.round().clamp(0.0, 255.0) as u8);
                tex.push(b.round().clamp(0.0, 255.0) as u8);
            }
        }
        let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();

        for sub in [EncSub::S444, EncSub::S420] {
            let mut prev_len = 0usize;
            let mut prev_rmse = f64::INFINITY;
            for quality in [1u8, 10, 30, 50, 75, 90, 100] {
                let jpg = encode_jpeg_with_options(
                    &spec,
                    &tex,
                    JpegEncodeOptions {
                        quality,
                        subsampling: sub,
                    },
                )
                .unwrap();
                let dec = decode_jpeg(&jpg, &budget).unwrap();
                let r = rmse_u8(&dec.data, &tex);
                assert!(
                    jpg.len() > prev_len,
                    "{sub:?} q={quality}: len {} not > prev {prev_len}",
                    jpg.len()
                );
                assert!(
                    r < prev_rmse,
                    "{sub:?} q={quality}: rmse {r:.3} not < prev {prev_rmse:.3}"
                );
                prev_len = jpg.len();
                prev_rmse = r;
            }
            if sub == EncSub::S444 {
                assert!(prev_rmse < 2.0, "Q100 4:4:4 rmse={prev_rmse:.3}");
            }
        }

        // 4:4:4 preserves a sharp 1px red/cyan chroma checkerboard far better than 4:2:0.
        let mut chroma_chk = Vec::with_capacity(32 * 32 * 3);
        for y in 0..32 {
            for x in 0..32 {
                if (x + y) % 2 == 0 {
                    chroma_chk.extend_from_slice(&[240, 20, 20]);
                } else {
                    chroma_chk.extend_from_slice(&[20, 220, 240]);
                }
            }
        }
        let c_spec = ImageSpec::new(32, 32, PixelFormat::RGB8).unwrap();
        let j444 = encode_jpeg_with_options(
            &c_spec,
            &chroma_chk,
            JpegEncodeOptions {
                quality: 95,
                subsampling: EncSub::S444,
            },
        )
        .unwrap();
        let j420 = encode_jpeg_with_options(
            &c_spec,
            &chroma_chk,
            JpegEncodeOptions {
                quality: 95,
                subsampling: EncSub::S420,
            },
        )
        .unwrap();
        let r444 = rmse_u8(&decode_jpeg(&j444, &budget).unwrap().data, &chroma_chk);
        let r420 = rmse_u8(&decode_jpeg(&j420, &budget).unwrap().data, &chroma_chk);
        assert!(r444 < 10.0 && r420 > r444 * 5.0, "r444={r444} r420={r420}");

        // Extreme DC swing (0 -> 255 -> 0 8x8 blocks at Q100 => DIFF = ±2040, category 11)
        // and 1px 0/255 checkerboard (high-frequency AC + ZRL 0xF0 runs).
        let mut extreme = vec![0u8; 32 * 8];
        for y in 0..8 {
            for x in 0..32 {
                extreme[y * 32 + x] = match x / 8 {
                    0 => 0,
                    1 => 255,
                    2 => 0,
                    _ => {
                        if (x + y) % 2 == 0 {
                            255
                        } else {
                            0
                        }
                    }
                };
            }
        }
        let e_spec = ImageSpec::new(32, 8, PixelFormat::GRAY8).unwrap();
        let e_jpg = encode_jpeg_with_options(
            &e_spec,
            &extreme,
            JpegEncodeOptions {
                quality: 100,
                subsampling: EncSub::S444,
            },
        )
        .unwrap();
        let e_info = inspect_primary_jpeg(&e_jpg);
        let entropy = &e_jpg[e_info.entropy_start..e_jpg.len() - 2];
        assert!(
            entropy.windows(2).any(|w| w == [0xFF, 0x00]),
            "expected at least one stuffed 0xFF 0x00 byte in extreme Q100 scan"
        );
        let e_dec = decode_jpeg(&e_jpg, &budget).unwrap();
        assert!(rmse_u8(&e_dec.data, &extreme) <= 1.0);
        let e_img = image::load_from_memory_with_format(&e_jpg, ImageFormat::Jpeg).unwrap();
        assert_eq!(e_dec.data, e_img.to_luma8().into_raw());
    }

    #[test]
    fn jpeg_encode_metadata_icc_exif_orientation_and_gain_map_roundtrip() {
        let budget = ResourceBudget::default();
        let (rgb, _) = smooth_rgb_and_luma(16, 12);
        let plain_spec = ImageSpec::new(16, 12, PixelFormat::RGB8).unwrap();
        let plain = encode_jpeg(&plain_spec, &rgb).unwrap();

        // Identity orientation + empty ICC + empty/prefix-only EXIF stay single-pass (no APP1/APP2).
        let mut noop_spec = plain_spec.clone();
        noop_spec.orientation = Some(Orientation::Normal);
        noop_spec.color.icc_profile = Some(Arc::from(&[][..]));
        noop_spec.exif = Some(Arc::from(&b"Exif\0\0"[..]));
        assert_eq!(encode_jpeg(&noop_spec, &rgb).unwrap(), plain);

        // Multi-chunk ICC APP2 + synthesized Orientation::Rotate90 APP1 EXIF.
        let multi_icc: Vec<u8> = (0..(JPEG_ICC_MAX_CHUNK_BYTES + 777))
            .map(|i| ((i * 29 + 13) & 0xFF) as u8)
            .collect();
        let mut rich_spec = plain_spec.clone();
        rich_spec.color.icc_profile = Some(Arc::from(multi_icc.as_slice()));
        rich_spec.orientation = Some(Orientation::Rotate90);
        let rich_jpg = encode_jpeg(&rich_spec, &rgb).unwrap();
        let rich_info = inspect_primary_jpeg(&rich_jpg);
        assert_eq!(rich_info.markers.iter().filter(|&&m| m == 0xE1).count(), 1);
        assert_eq!(rich_info.markers.iter().filter(|&&m| m == 0xE2).count(), 2);
        let rich_dec = decode_jpeg(&rich_jpg, &budget).unwrap();
        assert_eq!(
            rich_dec.spec.color.icc_profile.as_deref(),
            Some(multi_icc.as_slice())
        );
        assert_eq!(rich_dec.spec.orientation, Some(Orientation::Rotate90));
        assert_eq!(rich_dec.data, decode_jpeg(&plain, &budget).unwrap().data);

        // Existing EXIF with Rotate180 updated to FlipHorizontal via spec.orientation.
        let mut exif_spec = plain_spec.clone();
        exif_spec.exif = Some(Arc::from(build_minimal_exif_orientation(
            Orientation::Rotate180,
        )));
        exif_spec.orientation = Some(Orientation::FlipHorizontal);
        let exif_dec = decode_jpeg(&encode_jpeg(&exif_spec, &rgb).unwrap(), &budget).unwrap();
        assert_eq!(exif_dec.spec.orientation, Some(Orientation::FlipHorizontal));

        // Existing EXIF preserved when spec.orientation is None.
        exif_spec.orientation = None;
        let exif_keep = decode_jpeg(&encode_jpeg(&exif_spec, &rgb).unwrap(), &budget).unwrap();
        assert_eq!(exif_keep.spec.orientation, Some(Orientation::Rotate180));

        // JPEG GainMap (XMP hdrgm + MPF) round-trips via encode_jpeg_with_budget & encode_format.
        let sec_spec = ImageSpec::new(8, 6, PixelFormat::GRAY8).unwrap();
        let sec_jpg = encode_jpeg(&sec_spec, &[200u8; 48]).unwrap();
        let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" hdrgm:GainMapMax="2.0"/></rdf:RDF></x:xmpmeta>"#;
        let gm = GainMap {
            kind: GainMapKind::UltraHdrXmp,
            image_format: GainMapImageFormat::Jpeg,
            image_data: Arc::from(sec_jpg.as_slice()),
            width: Some(8),
            height: Some(6),
            iso_21496: None,
            xmp: Some(Arc::from(&xmp[..])),
            primary_xmp: None,
            av1c: None,
        };
        let gm_jpg = encode_jpeg_with_budget(
            &plain_spec,
            &rgb,
            JpegEncodeOptions::default(),
            Some(&gm),
            &budget,
        )
        .unwrap();
        let gm_img = DecodedImage::new(
            plain_spec.clone(),
            DecodeCapabilities::default(),
            rgb.clone(),
        )
        .unwrap()
        .with_gain_map(Some(gm));
        assert_eq!(encode_format(&gm_img, CodecFormat::Jpeg).unwrap(), gm_jpg);
        let gm_dec = decode_jpeg(&gm_jpg, &budget).unwrap();
        assert!(gm_dec.spec.has_gain_map);
        let got_gm = gm_dec.gain_map.expect("gain map preserved");
        assert_eq!(got_gm.image_format, GainMapImageFormat::Jpeg);
        assert_eq!((got_gm.width, got_gm.height), (Some(8), Some(6)));

        // Non-JPEG (AV1) gain map: rejected by encode_jpeg_with_budget, dropped by encode_format.
        let av1_gm = GainMap {
            kind: GainMapKind::Iso21496,
            image_format: GainMapImageFormat::Av1,
            image_data: Arc::from(&[0x12, 0x00][..]),
            width: Some(8),
            height: Some(6),
            iso_21496: None,
            xmp: None,
            primary_xmp: None,
            av1c: None,
        };
        assert!(matches!(
            encode_jpeg_with_budget(
                &plain_spec,
                &rgb,
                JpegEncodeOptions::default(),
                Some(&av1_gm),
                &budget,
            ),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        let av1_img = DecodedImage::new(plain_spec, DecodeCapabilities::default(), rgb)
            .unwrap()
            .with_gain_map(Some(av1_gm));
        assert_eq!(encode_format(&av1_img, CodecFormat::Jpeg).unwrap(), plain);
    }
}
