use std::sync::Arc;

use libimg_core::{
    AlphaMode, BudgetKind, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    PixelFormat, ResourceBudget, SeekTier,
};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;
use zune_jpeg::errors::DecodeErrors;

use crate::{DecodedImage, preflight};

/// Decode a JPEG image using `zune-jpeg 0.5` gated by [`preflight::check_container_preflight`]
/// (`B2`, `B3`, `B5`, `B10`) and exact [`ResourceBudget`] memory verification before pixel alloc.
pub fn decode_jpeg(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;

    let options = DecoderOptions::new_safe()
        .set_max_width(budget.max_width as usize)
        .set_max_height(budget.max_height as usize)
        .jpeg_set_max_scans(budget.max_scans as usize);

    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(src), options);
    decoder
        .decode_headers()
        .map_err(|e| map_jpeg_error(e, budget))?;

    let info = decoder.info().ok_or_else(|| {
        ImgError::malformed("JPEG headers unavailable after decode_headers", None)
    })?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    budget.check_dimensions(width, height)?;

    let input_cs = decoder.input_colorspace().unwrap_or(ColorSpace::YCbCr);
    let (out_cs, pixel_format) = match input_cs {
        ColorSpace::Luma => (ColorSpace::Luma, PixelFormat::GRAY8),
        _ => (ColorSpace::RGB, PixelFormat::RGB8),
    };

    let updated_opts = decoder.options().jpeg_set_out_colorspace(out_cs);
    decoder.set_options(updated_opts);

    let mut spec = ImageSpec::new(width, height, pixel_format)?;
    let mut color = ColorInfo::srgb();
    color.alpha = AlphaMode::Opaque;
    if let Some(icc) = decoder.icc_profile() {
        budget.check_metadata_bytes(icc.len() as u64)?;
        color.icc_profile = Some(Arc::from(icc));
    }
    spec.color = color;
    budget.check_spec(&spec)?;

    let out_bytes = decoder.output_buffer_size().ok_or_else(|| {
        ImgError::overflow(
            "jpeg_output_buffer_size",
            Some(u64::from(width)),
            Some(u64::from(height)),
        )
    })?;
    budget.check_alloc_bytes(out_bytes as u64)?;

    // Ensure combined preflight estimate (including progressive JCOEF exposure) stays inside budget.
    if report.estimated_live_bytes > budget.max_live_bytes {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            report.estimated_live_bytes,
        ));
    }

    let mut out = vec![0u8; out_bytes];
    decoder
        .decode_into(&mut out)
        .map_err(|e| map_jpeg_error(e, budget))?;

    let expected = spec.buffer_bytes()?;
    if out.len() != expected {
        return Err(ImgError::malformed_bounds(
            "decoded JPEG byte length mismatch",
            None,
            expected as u64,
            out.len() as u64,
        ));
    }

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierBMinusRestartScan,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: 8,
        shrink_scales: 4, // 1/1, 1/2, 1/4, 1/8 native IDCT scaling
        min_working_set_bytes: spec.row_bytes()? as u64,
        ..DecodeCapabilities::default()
    };

    Ok(DecodedImage {
        spec,
        capabilities,
        data: out,
    })
}

fn map_jpeg_error(err: DecodeErrors, budget: &ResourceBudget) -> ImgError {
    match err {
        DecodeErrors::LargeDimensions(observed) => ImgError::budget_exceeded(
            BudgetKind::Width,
            u64::from(budget.max_width),
            observed as u64,
        ),
        DecodeErrors::ExhaustedData => ImgError::malformed("truncated JPEG bitstream", None),
        DecodeErrors::Unsupported(u) => ImgError::unsupported(format!("{u:?}"), None),
        other => ImgError::malformed(other.to_string(), None),
    }
}
