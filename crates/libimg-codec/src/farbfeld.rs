//! Clean-room farbfeld (`farbfeld`) 16-bit RGBA decoder and encoder.
//!
//! Implements the suckless farbfeld specification: an 8-byte `"farbfeld"` magic,
//! big-endian `u32` width and height, followed by exactly `width * height * 8` bytes
//! of row-major, big-endian, non-premultiplied 16-bit sRGB RGBA samples.

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use crate::preflight::{self, FARBFELD_HEADER_BYTES};
use crate::{ContainerKind, DecodedImage};

const FARBFELD_MAGIC: &[u8; 8] = b"farbfeld";

/// Build the validated [`ImageSpec`] and [`DecodeCapabilities`] for a farbfeld raster.
pub(crate) fn farbfeld_spec_and_caps(
    width: u32,
    height: u32,
) -> ImgResult<(ImageSpec, DecodeCapabilities)> {
    let mut spec = ImageSpec::new(width, height, PixelFormat::RGBA16)?;
    let mut color = ColorInfo::srgb();
    color.alpha = AlphaMode::Straight;
    spec.color = color;
    let row_bytes = spec.row_bytes()? as u64;
    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: 16,
        min_working_set_bytes: row_bytes,
        ..DecodeCapabilities::default()
    };
    Ok((spec, capabilities))
}

/// Convert a row of big-endian `u16` samples to native-endian in place.
#[inline]
pub(crate) fn be_u16_to_ne_in_place(bytes: &mut [u8]) {
    if cfg!(target_endian = "little") {
        for pair in bytes.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
}

/// Decode a farbfeld image into interleaved native-endian `RGBA16` under [`ResourceBudget`].
///
/// Rejects truncated headers/payloads, zero dimensions, overflow, budget violations, and
/// any trailing bytes past `16 + width * height * 8` before allocating the pixel buffer.
pub fn decode_farbfeld(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_farbfeld_preflighted(src, budget, &report)
}

pub(crate) fn decode_farbfeld_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Farbfeld {
        return Err(ImgError::malformed(
            format!("expected farbfeld container, got {:?}", report.container),
            Some(0),
        ));
    }
    let (Some(width), Some(height)) = (report.width, report.height) else {
        return Err(ImgError::malformed("truncated farbfeld header", Some(0)));
    };

    let (spec, capabilities) = farbfeld_spec_and_caps(width, height)?;
    budget.check_spec(&spec)?;
    let out_bytes = spec.buffer_bytes()?;

    let payload = &src[FARBFELD_HEADER_BYTES..];
    if payload.len() != out_bytes {
        return Err(ImgError::malformed_bounds(
            "farbfeld pixel payload length mismatch",
            Some(FARBFELD_HEADER_BYTES as u64),
            out_bytes as u64,
            payload.len() as u64,
        ));
    }

    let mut data = Vec::with_capacity(out_bytes);
    data.extend_from_slice(payload);
    be_u16_to_ne_in_place(&mut data);

    DecodedImage::new(spec, capabilities, data)
}

/// Encode an interleaved native-endian `RGBA16` (`BitDepth::B16`) image as farbfeld bytes.
pub fn encode_farbfeld(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "farbfeld image dimensions must be non-zero",
            None,
        ));
    }
    if spec.format.is_planar
        || spec.format.layout != ChannelLayout::Rgba
        || spec.format.sample_type != SampleType::U16
        || spec.format.bit_depth != BitDepth::B16
    {
        return Err(ImgError::unsupported(
            format!(
                "farbfeld encoder requires interleaved 16-bit RGBA U16, got {:?}",
                spec.format
            ),
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "farbfeld encode input buffer length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    let total = expected.checked_add(FARBFELD_HEADER_BYTES).ok_or_else(|| {
        ImgError::overflow(
            "farbfeld_encode_bytes",
            Some(expected as u64),
            Some(FARBFELD_HEADER_BYTES as u64),
        )
    })?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(FARBFELD_MAGIC);
    out.extend_from_slice(&spec.width.to_be_bytes());
    out.extend_from_slice(&spec.height.to_be_bytes());
    for pair in data.as_chunks::<2>().0 {
        let v = u16::from_ne_bytes(*pair);
        out.extend_from_slice(&v.to_be_bytes());
    }
    Ok(out)
}
