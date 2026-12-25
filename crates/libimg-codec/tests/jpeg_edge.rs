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

/// Documented IDCT + chroma-subsampling RMSE tolerances against uncompressed RGB/Luma ground truth:
/// - `4:4:4` / `Y8`: IDCT RMSE <= 0.030 across all dims (`1x1`..`64x48`).
/// - `4:2:2` / `4:2:0`: IDCT + 2x2 chroma-subsampling RMSE <= 0.030 on `>= 17x13`,
///   and <= 0.100 on tiny `< 16px` full-range ramps (`7x9` has step `1/6 ≈ 0.167` per pixel,
///   so 2x2 chroma averaging alone has ~0.083 Nyquist error).
///
/// Differential oracle (`decode_jpeg` vs `zune_decode_jpeg_rgb` / `image`): exact (`0` mismatches).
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

            // 1. Differential match against `zune_decode_jpeg_rgb` (bit-exact in RGB8).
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
            let diff_zune = compute_rgba_f32_metrics(&dec_rgba, &zune_rgba, 1e-6);
            assert_eq!(
                diff_zune.mismatches, 0,
                "libimg vs zune-jpeg mismatch on {w}x{h} {subsamp:?} {mode:?} dri={dri}"
            );

            // 2. Differential match against `image` crate JPEG decoder.
            let img_ext = image::load_from_memory_with_format(&jpg, ImageFormat::Jpeg).unwrap();
            if subsamp == JpegSubsampling::Y8 {
                assert_eq!(decoded.data, img_ext.to_luma8().into_raw());
            } else {
                assert_eq!(decoded.data, img_ext.to_rgb8().into_raw());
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
