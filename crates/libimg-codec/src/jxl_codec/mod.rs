//! Strict clean-room native JPEG XL (ISO/IEC 18181-1 / 18181-2) Modular codec.
//!
//! Supports bare `0xFF 0x0A` codestreams and ISO BMFF `JXL ` containers
//! (`jxlc`, sequential `jxlp`, `jxll`, `Exif`, `colr` ICC, `xml `, `jumb`),
//! full `SizeHeader` / `ImageMetadata` / `ColourEncoding` parsing, B1–B10
//! [`ResourceBudget`] preflight guards, and lossless/near-lossless Modular
//! frame decoding (RCT, Palette, Squeeze, all 14 predictors including the
//! self-correcting weighted predictor, MA trees, prefix codes, alias-mapped
//! rANS, LZ77, multi-group and multi-pass frames, 8- and 16-bit integer
//! grayscale/RGB with optional alpha) plus lossless Modular encoding.
//!
//! VarDCT (lossy DCT), animated, preview, XYB, YCbCr, floating-point, and
//! entropy-coded `want_icc` embedded-ICC codestreams fail closed with
//! [`ImgError::UnsupportedFeature`]. Callers needing VarDCT or full Tier-2
//! decoding may unregister `"jxl"` and attach `libimg-plugin-jxl` via
//! `libimg::plugin::register_jxl_plugin`.

mod bits;
mod encode;
mod entropy;
mod header;
mod modular;

use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    Orientation, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use crate::DecodedImage;
use crate::preflight::{self, ContainerKind, PreflightReport};

pub use encode::encode_jxl_with_budget;
pub use header::{JXL_CODESTREAM_MAGIC, JXL_CONTAINER_MAGIC};

use bits::{BitReader, try_alloc_filled};
use header::{parse_container, read_codestream_header, read_frame_header, read_toc};
use modular::decode_modular_frame;

/// Encode an interleaved 8- or 16-bit image as lossless Modular JPEG XL using
/// [`ResourceBudget::default`].
pub fn encode_jxl(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    encode_jxl_with_budget(spec, data, &ResourceBudget::default())
}

/// Decode a bare or container-wrapped JPEG XL Modular image with B1–B10
/// preflight checks enforced against `budget`.
pub fn decode_jxl(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::preflight_jxl(src, true, budget)?;
    decode_jxl_preflighted(src, budget, &report)
}

/// Decode a JPEG XL Modular image after [`preflight::preflight_jxl`] has passed.
pub(crate) fn decode_jxl_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Jxl {
        return Err(ImgError::malformed(
            format!("expected JXL container, got {:?}", report.container),
            Some(0),
        ));
    }

    let container = parse_container(src, budget)?;
    let mut br = BitReader::new(&container.codestream);
    let hdr = read_codestream_header(&mut br, budget)?;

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

    let layout = match (hdr.is_gray, alpha_ec.is_some()) {
        (true, false) => ChannelLayout::Gray,
        (true, true) => ChannelLayout::GrayAlpha,
        (false, false) => ChannelLayout::Rgb,
        (false, true) => ChannelLayout::Rgba,
    };
    let format = PixelFormat::new(layout, sample_type, bit_depth, false)?;
    let mut spec = ImageSpec::new(hdr.width, hdr.height, format)?;
    spec.color = hdr.color.clone();
    spec.color.alpha = match alpha_ec {
        Some((_, ec)) if ec.alpha_associated => AlphaMode::Premultiplied,
        Some(_) => AlphaMode::Straight,
        None => AlphaMode::Opaque,
    };
    if spec.color.icc_profile.is_none()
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
    let channels = decode_modular_frame(&hdr, &fh, &sections, src.len() as u64, budget)?;

    let npx = (hdr.width as usize) * (hdr.height as usize);
    let mut out = try_alloc_filled(out_bytes, 0u8, budget)?;
    let alpha_idx = alpha_ec.map(|(i, _)| num_color + i);
    let out_ch = num_color + usize::from(alpha_idx.is_some());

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
        if channels[ai].data.len() != npx {
            return Err(ImgError::malformed(
                "JXL decoded alpha length mismatch",
                None,
            ));
        }
        src_planes[num_color] = &channels[ai].data;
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

    DecodedImage::new(spec, capabilities, out)
}
