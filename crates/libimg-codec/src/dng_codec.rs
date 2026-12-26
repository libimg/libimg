use libimg_core::{ChannelLayout, ImageSpec, ImgError, ImgResult, ResourceBudget, SampleType};
use libimg_raw::{DevelopParams, RawMosaicBuffer};

use crate::{ContainerKind, DecodedImage, preflight};

/// Decode and develop a DNG Bayer CFA container into linear sRGB RGBA `f32` pixels under `budget`.
pub fn decode_dng(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_dng_preflighted(src, budget, &report)
}

pub(crate) fn decode_dng_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Tiff {
        return Err(ImgError::malformed(
            format!("expected TIFF/DNG container, got {:?}", report.container),
            Some(0),
        ));
    }
    let dng = libimg_raw::decode_dng(src, budget)?;
    let params = DevelopParams::from_dng_metadata(&dng.metadata, None)?;
    let (mut spec, caps, data) = libimg_raw::develop_raw(&dng.mosaic, &params, budget)?;
    attach_dng_exif(src, &mut spec, budget)?;
    DecodedImage::new(spec, caps, data)
}

/// Decode a DNG Bayer CFA container and develop it using explicit [`DevelopParams`] under `budget`.
pub fn develop_dng(
    src: &[u8],
    params: &DevelopParams,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != ContainerKind::Tiff {
        return Err(ImgError::malformed(
            format!("expected TIFF/DNG container, got {:?}", report.container),
            Some(0),
        ));
    }
    let dng = libimg_raw::decode_dng(src, budget)?;
    let (mut spec, caps, data) = libimg_raw::develop_raw(&dng.mosaic, params, budget)?;
    attach_dng_exif(src, &mut spec, budget)?;
    DecodedImage::new(spec, caps, data)
}

fn attach_dng_exif(src: &[u8], spec: &mut ImageSpec, budget: &ResourceBudget) -> ImgResult<()> {
    let prior_meta = spec
        .color
        .icc_profile
        .as_ref()
        .map_or(0u64, |b| b.len() as u64);
    let (orientation, exif) =
        crate::exif::extract_tiff_exif_and_orientation(src, 0, prior_meta, budget)?;
    spec.orientation = orientation;
    spec.exif = exif;
    Ok(())
}

/// Encode a `ChannelLayout::Cfa` `U16` [`DecodedImage`] as a standard DNG container.
pub fn encode_dng(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    let ChannelLayout::Cfa { pattern } = spec.format.layout else {
        return Err(ImgError::unsupported(
            "DNG encoding requires ChannelLayout::Cfa with SampleType::U16 (or use libimg::raw::encode_dng)",
            None,
        ));
    };
    if spec.format.sample_type != SampleType::U16 {
        return Err(ImgError::unsupported(
            "DNG encoding requires SampleType::U16",
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "DNG CFA encode buffer byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    let mut samples = Vec::with_capacity(data.len() / 2);
    for pair in data.as_chunks::<2>().0 {
        samples.push(u16::from_ne_bytes([pair[0], pair[1]]));
    }
    let mosaic = RawMosaicBuffer::new(
        spec.width,
        spec.height,
        pattern,
        spec.format.bit_depth,
        samples,
    )?;
    libimg_raw::encode_dng_simple(&mosaic)
}
