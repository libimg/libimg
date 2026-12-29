//! Strict clean-room native JPEG XL (ISO/IEC 18181-1 / 18181-2) codec.
//!
//! Supports bare `0xFF 0x0A` codestreams and ISO BMFF `JXL ` containers
//! (`jxlc`, sequential `jxlp`, `jxll`, `Exif`, `colr` ICC, `xml `, `jumb`),
//! full `SizeHeader` / `ImageMetadata` / `ColourEncoding` parsing, embedded
//! entropy-coded `want_icc` ICC profiles (decode and encode, bounded by
//! [`ResourceBudget::max_metadata_bytes`]), B1–B10 [`ResourceBudget`] preflight
//! guards, lossless/near-lossless Modular frame decoding (including XYB),
//! lossy VarDCT + XYB frame decoding (all 27 `AcStrategy` transforms, adaptive
//! LF smoothing, YToX/YToB CfL, Gaborish, EPF, multi-group/multi-pass, 8- and
//! 16-bit integer grayscale/RGB with optional alpha), plus lossless Modular
//! encoding.
//!
//! Animated, preview, YCbCr, floating-point, noise/patches/splines/LF-frame,
//! upsampled, cropped, and custom non-default `DequantMatrices` codestreams
//! fail closed with [`ImgError::UnsupportedFeature`].

mod bits;
mod encode;
mod entropy;
mod header;
mod icc;
mod modular;
mod vardct;
mod vardct_transform;

use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    Orientation, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use crate::DecodedImage;
use crate::preflight::{self, ContainerKind, PreflightReport};

pub use encode::{encode_jxl_with_budget, encode_jxl_with_gain_map};
pub(crate) use header::annotate_jxl_preflight_jhgm;
pub use header::{JXL_CODESTREAM_MAGIC, JXL_CONTAINER_MAGIC};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use header::{encode_jhgm_box, parse_jhgm_box};

use bits::{BitReader, try_alloc_filled};
use header::{parse_container, read_codestream_header, read_frame_header, read_toc};
use modular::decode_modular_frame;
use vardct::{
    VarDctDecodeOpts, XybTarget, decode_vardct_frame, quantize_sample, xyb_to_encoded_rgb,
};

/// Encode an interleaved 8- or 16-bit image as lossless Modular JPEG XL using
/// [`ResourceBudget::default`].
pub fn encode_jxl(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    encode_jxl_with_budget(spec, data, &ResourceBudget::default())
}

/// Registry encoder adapter preserving attached JXL `jhgm` gain maps (ignoring
/// non-JXL gain-map bitstreams, matching JPEG and AVIF dispatch).
pub(crate) fn encode_jxl_dispatch(
    spec: &ImageSpec,
    data: &[u8],
    gain_map: Option<&crate::GainMap>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let jxl_gm = gain_map.filter(|gm| gm.image_format == crate::GainMapImageFormat::Jxl);
    encode_jxl_with_gain_map(spec, data, jxl_gm, budget)
}

/// Decode a bare or container-wrapped JPEG XL (Modular or lossy VarDCT/XYB)
/// image with B1–B10 preflight checks enforced against `budget`.
pub fn decode_jxl(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::preflight_jxl(src, true, budget)?;
    decode_jxl_preflighted(src, budget, &report, false)
}

/// Decode a JPEG XL (Modular or lossy VarDCT/XYB) image after
/// [`preflight::preflight_jxl`] has passed.
pub(crate) fn decode_jxl_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        decode_jxl_inner(src, budget, report, simd_enabled, 1, None)
    }
    #[cfg(target_arch = "wasm32")]
    {
        decode_jxl_inner(src, budget, report, simd_enabled)
    }
}

fn decode_jxl_inner(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
    simd_enabled: bool,
    #[cfg(not(target_arch = "wasm32"))] max_workers: usize,
    #[cfg(not(target_arch = "wasm32"))] executor: Option<&JxlBandExecutor<'_>>,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Jxl {
        return Err(ImgError::malformed(
            format!("expected JXL container, got {:?}", report.container),
            Some(0),
        ));
    }

    let container = parse_container(src, budget)?;
    let mut br = BitReader::new(&container.codestream);
    let hdr = read_codestream_header(&mut br, src.len() as u64, budget)?;

    let (sample_type, bit_depth, is_u16) = match hdr.bits_per_sample {
        8 => (SampleType::U8, BitDepth::B8, false),
        16 => (SampleType::U16, BitDepth::B16, true),
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported JXL integer bit depth {other} (expected 8 or 16)"),
                Some(br.byte_offset() as u64),
            ));
        }
    };

    let num_color = if hdr.is_gray { 1usize } else { 3usize };
    let alpha_ec = hdr
        .extra_channels
        .iter()
        .enumerate()
        .find(|(_, ec)| ec.is_alpha);
    if let Some((_, ec)) = alpha_ec
        && (ec.dim_shift != 0 || ec.bits_per_sample != hdr.bits_per_sample)
    {
        return Err(ImgError::unsupported(
            "JXL alpha channel with mismatched bit depth or dim_shift is not supported",
            Some(br.byte_offset() as u64),
        ));
    }

    if hdr.xyb_encoded && !hdr.xyb_target_supported {
        return Err(ImgError::unsupported(
            "unsupported JXL XYB target color encoding (non-D65 white point, custom primaries, or unknown/XYB color space or transfer)",
            Some(br.byte_offset() as u64),
        ));
    }

    let layout = match (hdr.is_gray, alpha_ec.is_some()) {
        (true, false) => ChannelLayout::Gray,
        (true, true) => ChannelLayout::GrayAlpha,
        (false, false) => ChannelLayout::Rgb,
        (false, true) => ChannelLayout::Rgba,
    };
    let format = PixelFormat::new(layout, sample_type, bit_depth, false)?;
    let mut spec = ImageSpec::new(hdr.width, hdr.height, format)?;
    spec.color = if hdr.xyb_encoded && hdr.want_icc {
        libimg_core::ColorInfo::srgb()
    } else {
        hdr.color.clone()
    };
    spec.color.alpha = match alpha_ec {
        Some((_, ec)) if ec.alpha_associated => AlphaMode::Premultiplied,
        Some(_) => AlphaMode::Straight,
        None => AlphaMode::Opaque,
    };
    if !hdr.xyb_encoded
        && spec.color.icc_profile.is_none()
        && let Some(ref icc) = container.icc
    {
        spec.color.icc_profile = Some(Arc::clone(icc));
    }
    if hdr.orientation != Orientation::Normal {
        spec.orientation = Some(hdr.orientation);
    }
    spec.exif = container.exif;

    budget.check_spec(&spec)?;
    let out_bytes = spec.buffer_bytes()?;
    budget.check_decompressed_ratio(src.len() as u64, out_bytes as u64)?;

    let fh = read_frame_header(&mut br, &hdr, budget)?;
    let sections = read_toc(&mut br, &fh, budget)?;
    let out = if fh.is_vardct {
        decode_vardct_frame(
            &hdr,
            &fh,
            &sections,
            VarDctDecodeOpts {
                alpha_ec_idx: alpha_ec.map(|(i, _)| i),
                out_bytes,
                compressed_bytes: src.len() as u64,
                simd: simd_enabled,
                #[cfg(not(target_arch = "wasm32"))]
                max_workers,
                #[cfg(not(target_arch = "wasm32"))]
                executor,
                #[cfg(target_arch = "wasm32")]
                _marker: core::marker::PhantomData,
            },
            budget,
        )?
    } else {
        let (channels, lf_dequant) =
            decode_modular_frame(&hdr, &fh, &sections, src.len() as u64, budget)?;
        let npx = (hdr.width as usize) * (hdr.height as usize);
        let mut out = try_alloc_filled(out_bytes, 0u8, budget)?;
        let frame_color = if hdr.xyb_encoded { 3usize } else { num_color };
        let alpha_idx = alpha_ec.map(|(i, _)| frame_color + i);
        let out_ch = num_color + usize::from(alpha_idx.is_some());

        if channels.len() < frame_color {
            return Err(ImgError::malformed(
                "JXL decoded channel count mismatch",
                None,
            ));
        }

        if hdr.xyb_encoded {
            for ch in &channels[..3] {
                if ch.data.len() != npx {
                    return Err(ImgError::malformed(
                        "JXL decoded channel length mismatch",
                        None,
                    ));
                }
            }
            let alpha = if let Some(ai) = alpha_idx {
                let ach = channels.get(ai).ok_or_else(|| {
                    ImgError::malformed("JXL decoded alpha channel missing", None)
                })?;
                if ach.data.len() != npx {
                    return Err(ImgError::malformed(
                        "JXL decoded alpha length mismatch",
                        None,
                    ));
                }
                Some(ach.data.as_slice())
            } else {
                None
            };
            let target = XybTarget::from_header(&hdr);
            let max_val = if is_u16 { 65_535.0 } else { 255.0 };
            let max_i = if is_u16 { 65_535 } else { 255 };
            // ISO/IEC 18181-1 §F.4 / §E.2: XYB Modular stores color channels as
            // `[Y, X, B - Y]` (scaled by `LfChannelDequantization` `[m_x, m_y, m_b]`).
            for i in 0..npx {
                let cy = channels[0].data[i];
                let cx = channels[1].data[i];
                let cb = channels[2].data[i];
                let xyb = [
                    (cx as f32) * lf_dequant[0],
                    (cy as f32) * lf_dequant[1],
                    ((i64::from(cb) + i64::from(cy)) as f32) * lf_dequant[2],
                ];
                let rgb = xyb_to_encoded_rgb(xyb, &hdr.opsin, &target);
                if is_u16 {
                    let base = i * out_ch * 2;
                    for (c, &rv) in rgb.iter().enumerate().take(num_color) {
                        let v = quantize_sample(rv, max_val) as u16;
                        out[base + c * 2..base + c * 2 + 2].copy_from_slice(&v.to_ne_bytes());
                    }
                    if let Some(ap) = alpha {
                        let a = ap[i].clamp(0, max_i) as u16;
                        out[base + num_color * 2..base + num_color * 2 + 2]
                            .copy_from_slice(&a.to_ne_bytes());
                    }
                } else {
                    let base = i * out_ch;
                    for (c, &rv) in rgb.iter().enumerate().take(num_color) {
                        out[base + c] = quantize_sample(rv, max_val) as u8;
                    }
                    if let Some(ap) = alpha {
                        out[base + num_color] = ap[i].clamp(0, max_i) as u8;
                    }
                }
            }
        } else {
            let mut src_planes: [&[i32]; 4] = [&[]; 4];
            for (c, slot) in src_planes.iter_mut().enumerate().take(num_color) {
                if channels[c].data.len() != npx {
                    return Err(ImgError::malformed(
                        "JXL decoded channel length mismatch",
                        None,
                    ));
                }
                *slot = &channels[c].data;
            }
            if let Some(ai) = alpha_idx {
                let ach = channels.get(ai).ok_or_else(|| {
                    ImgError::malformed("JXL decoded alpha channel missing", None)
                })?;
                if ach.data.len() != npx {
                    return Err(ImgError::malformed(
                        "JXL decoded alpha length mismatch",
                        None,
                    ));
                }
                src_planes[num_color] = &ach.data;
            }

            if is_u16 {
                for i in 0..npx {
                    let base = i * out_ch * 2;
                    for (c, plane) in src_planes.iter().enumerate().take(out_ch) {
                        let v = plane[i].clamp(0, 65_535) as u16;
                        let b = v.to_ne_bytes();
                        out[base + c * 2] = b[0];
                        out[base + c * 2 + 1] = b[1];
                    }
                }
            } else {
                for i in 0..npx {
                    let base = i * out_ch;
                    for (c, plane) in src_planes.iter().enumerate().take(out_ch) {
                        out[base + c] = plane[i].clamp(0, 255) as u8;
                    }
                }
            }
        }
        out
    };

    let tile_grid = if fh.num_groups > 1 {
        Some((fh.num_groups_x, fh.num_groups_y))
    } else {
        None
    };
    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCMinusMultiPass,
        tile_grid,
        tile_shape: tile_grid.map(|_| (fh.group_dim, fh.group_dim)),
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: 16,
        subband_parallelism: 1,
        min_working_set_bytes: out_bytes as u64,
        ..DecodeCapabilities::default()
    };

    let gain_map = if let Some(jhgm) = container.jhgm {
        let gm_rep = preflight::preflight_jxl(jhgm.codestream, true, budget)?;
        let gm_live = (out.len() as u64)
            .checked_add(jhgm.codestream.len() as u64)
            .and_then(|v| v.checked_add(jhgm.iso_21496.len() as u64))
            .ok_or_else(|| ImgError::overflow("jxl_gainmap_live_bytes", None, None))?;
        budget.check_alloc_bytes(gm_live)?;
        Some(crate::GainMap {
            kind: crate::GainMapKind::Iso21496,
            image_format: crate::GainMapImageFormat::Jxl,
            image_data: Arc::from(jhgm.codestream),
            width: gm_rep.width,
            height: gm_rep.height,
            iso_21496: Some(Arc::from(jhgm.iso_21496)),
            xmp: None,
            primary_xmp: None,
            av1c: None,
        })
    } else {
        None
    };

    Ok(DecodedImage::new(spec, capabilities, out)?.with_gain_map(gain_map))
}

/// Parse only the JXL codestream header (stopping before the first frame) to
/// extract `ColorInfo` (including any codestream-embedded ICC profile or CICP).
/// Appended at EOF so `wasm32` line numbers remain byte-identical.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn probe_codestream_color(
    prefix: &[u8],
    total_compressed_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<libimg_core::ColorInfo> {
    let mut br = BitReader::new(prefix);
    let hdr = read_codestream_header(&mut br, total_compressed_bytes, budget)?;
    Ok(hdr.color)
}

/// Fallible per-band worker closure invoked by [`JxlBandExecutor`].
#[cfg(not(target_arch = "wasm32"))]
pub type JxlBandTask<'a> = dyn Fn(usize, &mut [f32]) -> ImgResult<()> + Send + Sync + 'a;

/// Zero-dependency parallel `f32` band/group dispatch callback for [`decode_jxl_with_bands`].
#[cfg(not(target_arch = "wasm32"))]
pub type JxlBandExecutor<'a> =
    dyn Fn(&mut [&mut [f32]], &JxlBandTask<'_>) -> ImgResult<()> + Sync + 'a;

/// Decode a bare or container-wrapped JPEG XL image with explicit SIMD dispatch control
/// (active only when the `simd` Cargo feature is enabled).
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_jxl_with_simd(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    let report = preflight::preflight_jxl(src, true, budget)?;
    decode_jxl_inner(src, budget, &report, simd_enabled, 1, None)
}

/// Decode a bare or container-wrapped JPEG XL image, dispatching eligible multi-group
/// VarDCT `PassGroup` tiles and Gaborish/EPF restoration row bands through `executor`
/// while capping concurrent group scratch strictly within [`ResourceBudget::max_live_bytes`]
/// (falling back to sequential execution when the budget cannot fit two worker tiles).
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_jxl_with_bands(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
    max_workers: usize,
    executor: Option<&JxlBandExecutor<'_>>,
) -> ImgResult<DecodedImage> {
    let report = preflight::preflight_jxl(src, true, budget)?;
    decode_jxl_inner(src, budget, &report, simd_enabled, max_workers, executor)
}
