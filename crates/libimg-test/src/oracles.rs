use image::imageops::FilterType;
use image::{Rgba32FImage, RgbaImage};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

use crate::TestkitError;
use crate::generators::{rgba_f32_to_u8, rgba_u8_to_f32};

/// Quantitative error summary between two RGBA `f32` buffers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffMetrics {
    pub max_abs: f64,
    pub rmse: f64,
    pub psnr_db: f64,
    pub mismatches: usize,
}

/// Compute `max_abs`, `rmse`, `psnr_db` (peak `1.0`), and count of lanes exceeding `abs_tol`.
/// Non-finite mismatches yield `max_abs = f64::INFINITY` and increment `mismatches`.
pub fn compute_rgba_f32_metrics(
    actual: &[[f32; 4]],
    expected: &[[f32; 4]],
    abs_tol: f64,
) -> DiffMetrics {
    assert_eq!(
        actual.len(),
        expected.len(),
        "RGBA buffer length mismatch: actual {} vs expected {}",
        actual.len(),
        expected.len()
    );
    if actual.is_empty() {
        return DiffMetrics {
            max_abs: 0.0,
            rmse: 0.0,
            psnr_db: f64::INFINITY,
            mismatches: 0,
        };
    }

    let mut max_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut mismatches = 0usize;
    let total_lanes = (actual.len() * 4) as f64;

    for (a, e) in actual.iter().zip(expected.iter()) {
        for c in 0..4 {
            let av = f64::from(a[c]);
            let ev = f64::from(e[c]);
            if !av.is_finite() || !ev.is_finite() {
                if av.to_bits() != ev.to_bits() {
                    mismatches += 1;
                    max_abs = f64::INFINITY;
                    sum_sq = f64::INFINITY;
                }
                continue;
            }
            let d = (av - ev).abs();
            if d > max_abs {
                max_abs = d;
            }
            if d > abs_tol {
                mismatches += 1;
            }
            sum_sq += d * d;
        }
    }

    let mse = sum_sq / total_lanes;
    let rmse = mse.sqrt();
    let psnr_db = if mse == 0.0 {
        f64::INFINITY
    } else if !mse.is_finite() {
        0.0
    } else {
        10.0 * (1.0 / mse).log10()
    };

    DiffMetrics {
        max_abs,
        rmse,
        psnr_db,
        mismatches,
    }
}

/// Assert bit-identical RGBA `f32` slices (treating identical bit patterns as equal).
pub fn assert_rgba_f32_exact(actual: &[[f32; 4]], expected: &[[f32; 4]], context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: length mismatch {} vs {}",
        actual.len(),
        expected.len()
    );
    for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                a[c].to_bits(),
                e[c].to_bits(),
                "{context}: pixel {idx} lane {c} mismatch: actual {:?} vs expected {:?}",
                a,
                e
            );
        }
    }
}

/// Assert `max_abs <= max_abs_tol` and `rmse <= rmse_tol` across all RGBA `f32` lanes.
pub fn assert_rgba_f32_close(
    actual: &[[f32; 4]],
    expected: &[[f32; 4]],
    max_abs_tol: f64,
    rmse_tol: f64,
    context: &str,
) -> DiffMetrics {
    let m = compute_rgba_f32_metrics(actual, expected, max_abs_tol);
    assert!(
        m.max_abs.is_finite() && m.max_abs <= max_abs_tol,
        "{context}: max_abs {} > tol {max_abs_tol} (rmse={}, mismatches={})",
        m.max_abs,
        m.rmse,
        m.mismatches
    );
    assert!(
        m.rmse.is_finite() && m.rmse <= rmse_tol,
        "{context}: rmse {} > tol {rmse_tol} (max_abs={})",
        m.rmse,
        m.max_abs
    );
    m
}

/// Assert PSNR >= `min_psnr_db` across normalized `[0.0, 1.0]` RGBA `f32` buffers.
pub fn assert_psnr_at_least(
    actual: &[[f32; 4]],
    expected: &[[f32; 4]],
    min_psnr_db: f64,
    context: &str,
) -> DiffMetrics {
    let m = compute_rgba_f32_metrics(actual, expected, 1.0);
    assert!(
        m.psnr_db >= min_psnr_db,
        "{context}: psnr_db {:.3} < min {min_psnr_db:.3} (rmse={:.6}, max_abs={:.6})",
        m.psnr_db,
        m.rmse,
        m.max_abs
    );
    m
}

/// Assert every channel of every pixel is finite (no `NaN`, no `±Inf`).
pub fn assert_all_finite(pixels: &[[f32; 4]], context: &str) {
    for (idx, px) in pixels.iter().enumerate() {
        for (c, &v) in px.iter().enumerate() {
            assert!(
                v.is_finite(),
                "{context}: non-finite sample at pixel {idx} lane {c}: {v:?}"
            );
        }
    }
}

/// Convert RGBA `f32` pixels into `image::RgbaImage` (`u8`, clamped `[0, 1]`).
pub fn to_image_rgba8(width: u32, height: u32, rgba: &[[f32; 4]]) -> RgbaImage {
    let bytes = rgba_f32_to_u8(rgba);
    RgbaImage::from_raw(width, height, bytes).expect("RGBA8 buffer matches dimensions")
}

/// Convert `image::RgbaImage` back to normalized `[0.0, 1.0]` RGBA `f32` pixels.
pub fn from_image_rgba8(img: &RgbaImage) -> Vec<[f32; 4]> {
    rgba_u8_to_f32(img.as_raw())
}

/// Convert RGBA `f32` pixels into `image::Rgba32FImage`.
pub fn to_image_rgba32f(width: u32, height: u32, rgba: &[[f32; 4]]) -> Rgba32FImage {
    let mut flat = Vec::with_capacity(rgba.len() * 4);
    for px in rgba {
        flat.extend_from_slice(px);
    }
    Rgba32FImage::from_raw(width, height, flat).expect("RGBA32F buffer matches dimensions")
}

/// Convert `image::Rgba32FImage` back to `Vec<[f32; 4]>`.
pub fn from_image_rgba32f(img: &Rgba32FImage) -> Vec<[f32; 4]> {
    img.as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| [px[0], px[1], px[2], px[3]])
        .collect()
}

/// Differential `image::imageops::flip_horizontal` over RGBA `f32`.
pub fn imageops_flip_h(width: u32, height: u32, rgba: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let img = to_image_rgba32f(width, height, rgba);
    from_image_rgba32f(&image::imageops::flip_horizontal(&img))
}

/// Differential `image::imageops::flip_vertical` over RGBA `f32`.
pub fn imageops_flip_v(width: u32, height: u32, rgba: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let img = to_image_rgba32f(width, height, rgba);
    from_image_rgba32f(&image::imageops::flip_vertical(&img))
}

/// Differential `image::imageops::rotate90` over RGBA `f32`.
pub fn imageops_rotate90(width: u32, height: u32, rgba: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let img = to_image_rgba32f(width, height, rgba);
    from_image_rgba32f(&image::imageops::rotate90(&img))
}

/// Differential `image::imageops::rotate180` over RGBA `f32`.
pub fn imageops_rotate180(width: u32, height: u32, rgba: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let img = to_image_rgba32f(width, height, rgba);
    from_image_rgba32f(&image::imageops::rotate180(&img))
}

/// Differential `image::imageops::rotate270` over RGBA `f32`.
pub fn imageops_rotate270(width: u32, height: u32, rgba: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let img = to_image_rgba32f(width, height, rgba);
    from_image_rgba32f(&image::imageops::rotate270(&img))
}

/// Differential `image::imageops::crop_imm` over RGBA `f32`.
pub fn imageops_crop(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    x: u32,
    y: u32,
    cw: u32,
    ch: u32,
) -> Vec<[f32; 4]> {
    let img = to_image_rgba32f(width, height, rgba);
    let cropped = image::imageops::crop_imm(&img, x, y, cw, ch).to_image();
    from_image_rgba32f(&cropped)
}

/// Differential `image::imageops::filter3x3` over RGBA `u8` quantized space.
/// Note: `image 0.25::imageops::filter3x3` only writes interior pixels `(1..width-1, 1..height-1)`
/// and leaves the 1-pixel perimeter zero-initialized; callers comparing against `BorderMode`
/// should slice the interior `(1..width-1, 1..height-1)` region.
pub fn imageops_filter3x3_u8(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    kernel: &[f32; 9],
) -> Vec<[f32; 4]> {
    let img = to_image_rgba8(width, height, rgba);
    let out = image::imageops::filter3x3(&img, kernel);
    from_image_rgba8(&out)
}

/// Differential `image::imageops::blur` over RGBA `u8` quantized space.
pub fn imageops_blur_u8(width: u32, height: u32, rgba: &[[f32; 4]], sigma: f32) -> Vec<[f32; 4]> {
    let img = to_image_rgba8(width, height, rgba);
    let out = image::imageops::blur(&img, sigma);
    from_image_rgba8(&out)
}

/// Differential `image::imageops::resize(..., FilterType::Triangle)` over RGBA `u8`.
/// Note: for upsampling (`dst_w >= width && dst_h >= height`), `imageops::Triangle` uses
/// half-pixel center coordinates `((dx + 0.5) * sw / dw) - 0.5` with radius 1.0, matching
/// pure 2x2 center-aligned bilinear interpolation; for downsampling, `imageops::Triangle`
/// widens filter support to `sw / dw` whereas pure 2x2 bilinear samples 4 neighbors.
pub fn imageops_resize_triangle_u8(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    dst_width: u32,
    dst_height: u32,
) -> Vec<[f32; 4]> {
    let img = to_image_rgba8(width, height, rgba);
    let out = image::imageops::resize(&img, dst_width, dst_height, FilterType::Triangle);
    from_image_rgba8(&out)
}

/// Differential JPEG decode via `zune-jpeg 0.5`, returning `(width, height, rgb_bytes)`.
pub fn zune_decode_jpeg_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), TestkitError> {
    let opts = DecoderOptions::new_safe().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
    dec.decode_headers()
        .map_err(|e| TestkitError::ZuneJpeg(format!("{e:?}")))?;
    let info = dec
        .info()
        .ok_or_else(|| TestkitError::ZuneJpeg("missing JPEG info".to_owned()))?;
    let pixels = dec
        .decode()
        .map_err(|e| TestkitError::ZuneJpeg(format!("{e:?}")))?;
    Ok((u32::from(info.width), u32::from(info.height), pixels))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use image::ImageEncoder;
    use image::codecs::jpeg::JpegEncoder;

    use super::*;
    use crate::fuzz::{flip_byte_at, truncate_bytes};
    use crate::generators::{checkerboard_rgba_u8, rgba_u8_to_f32};

    #[test]
    fn testkit_metrics_psnr_and_zune_jpeg_helper() {
        let u8_px = checkerboard_rgba_u8(16, 16, 4);
        let f32_px = rgba_u8_to_f32(&u8_px);
        assert_psnr_at_least(&f32_px, &f32_px, 60.0, "identical_psnr");
        let m = compute_rgba_f32_metrics(&f32_px, &f32_px, 1e-6);
        assert_eq!(m.mismatches, 0);
        assert!(m.psnr_db.is_infinite());

        let mut rgb = Vec::with_capacity(16 * 16 * 3);
        for px in u8_px.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[..3]);
        }
        let mut jpg = Vec::new();
        JpegEncoder::new_with_quality(Cursor::new(&mut jpg), 95)
            .write_image(&rgb, 16, 16, image::ExtendedColorType::Rgb8)
            .unwrap();
        let (w, h, dec) = zune_decode_jpeg_rgb(&jpg).unwrap();
        assert_eq!((w, h), (16, 16));
        assert_eq!(dec.len(), 16 * 16 * 3);
        assert!(truncate_bytes(&jpg, 4).len() == 4);
        assert_ne!(flip_byte_at(&jpg, 0, 0x01)[0], jpg[0]);
    }
}
