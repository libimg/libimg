use std::io::Cursor;
use std::sync::Arc;

use image_webp::{ColorType, DecodingError, EncodingError, WebPDecoder, WebPEncoder};
use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use crate::{ContainerKind, DecodedImage, preflight};

/// Decode a WebP image (`VP8` lossy, `VP8L` lossless, `VP8X` extended/animated frame 0)
/// gated by [`preflight::check_container_preflight`] (`B1–B10`) and [`ResourceBudget`].
pub fn decode_webp(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != ContainerKind::Webp {
        return Err(ImgError::malformed(
            format!("expected WebP container, got {:?}", report.container),
            Some(0),
        ));
    }

    let mut decoder =
        WebPDecoder::new(Cursor::new(src)).map_err(|e| map_webp_decode_error(e, budget))?;
    decoder.set_memory_limit(usize::try_from(budget.max_live_bytes).unwrap_or(usize::MAX));

    let (width, height) = decoder.dimensions();
    budget.check_dimensions(width, height)?;

    let has_alpha = decoder.has_alpha();
    let format = if has_alpha {
        PixelFormat::RGBA8
    } else {
        PixelFormat::RGB8
    };
    let mut spec = ImageSpec::new(width, height, format)?;
    spec.frame_count = if decoder.is_animated() {
        decoder.num_frames().max(1)
    } else {
        1
    };
    budget.check_frames(spec.frame_count)?;

    let mut color = ColorInfo::srgb();
    color.alpha = if has_alpha {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    if let Some(icc) = decoder
        .icc_profile()
        .map_err(|e| map_webp_decode_error(e, budget))?
    {
        budget.check_metadata_bytes(icc.len() as u64)?;
        color.icc_profile = Some(Arc::from(icc));
    }
    spec.color = color;
    budget.check_spec(&spec)?;

    let out_bytes = decoder.output_buffer_size().ok_or_else(|| {
        ImgError::overflow(
            "webp_output_buffer_size",
            Some(u64::from(width)),
            Some(u64::from(height)),
        )
    })?;
    let expected = spec.buffer_bytes()?;
    if out_bytes != expected {
        return Err(ImgError::malformed_bounds(
            "WebP output buffer size does not match PixelFormat",
            None,
            expected as u64,
            out_bytes as u64,
        ));
    }
    budget.check_alloc_bytes(out_bytes as u64)?;

    let mut data = vec![0u8; out_bytes];
    decoder
        .read_image(&mut data)
        .map_err(|e| map_webp_decode_error(e, budget))?;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: 8,
        min_working_set_bytes: spec.buffer_bytes_u64()?,
        ..DecodeCapabilities::default()
    };

    DecodedImage::new(spec, capabilities, data)
}

/// Decode all frames (`0..N`) of a WebP image (`ANIM`/`ANMF` or single-frame fallback) gated by
/// `budget.max_frames` and `budget.max_live_bytes`.
pub fn decode_webp_frames(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<DecodedImage>> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != ContainerKind::Webp {
        return Err(ImgError::malformed(
            format!("expected WebP container, got {:?}", report.container),
            Some(0),
        ));
    }

    let mut decoder =
        WebPDecoder::new(Cursor::new(src)).map_err(|e| map_webp_decode_error(e, budget))?;
    if !decoder.is_animated() {
        return Ok(vec![decode_webp(src, budget)?]);
    }
    decoder.set_memory_limit(usize::try_from(budget.max_live_bytes).unwrap_or(usize::MAX));

    let (width, height) = decoder.dimensions();
    budget.check_dimensions(width, height)?;
    let frame_count = decoder.num_frames().max(1);
    budget.check_frames(frame_count)?;

    let has_alpha = decoder.has_alpha();
    let format = if has_alpha {
        PixelFormat::RGBA8
    } else {
        PixelFormat::RGB8
    };
    let mut spec = ImageSpec::new(width, height, format)?;
    spec.frame_count = frame_count;
    let mut color = ColorInfo::srgb();
    color.alpha = if has_alpha {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    if let Some(icc) = decoder
        .icc_profile()
        .map_err(|e| map_webp_decode_error(e, budget))?
    {
        budget.check_metadata_bytes(icc.len() as u64)?;
        color.icc_profile = Some(Arc::from(icc));
    }
    spec.color = color;
    budget.check_spec(&spec)?;

    let out_bytes = decoder.output_buffer_size().ok_or_else(|| {
        ImgError::overflow(
            "webp_output_buffer_size",
            Some(u64::from(width)),
            Some(u64::from(height)),
        )
    })?;
    let expected = spec.buffer_bytes()?;
    if out_bytes != expected {
        return Err(ImgError::malformed_bounds(
            "WebP output buffer size does not match PixelFormat",
            None,
            expected as u64,
            out_bytes as u64,
        ));
    }
    let total_alloc = (out_bytes as u64)
        .checked_mul(u64::from(frame_count))
        .ok_or_else(|| {
            ImgError::overflow(
                "webp_all_frames_bytes",
                Some(out_bytes as u64),
                Some(u64::from(frame_count)),
            )
        })?;
    budget.check_alloc_bytes(total_alloc)?;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: 8,
        min_working_set_bytes: spec.buffer_bytes_u64()?,
        ..DecodeCapabilities::default()
    };

    let mut canvas = vec![0u8; out_bytes];
    let mut frames = Vec::with_capacity(frame_count as usize);
    for _ in 0..frame_count {
        decoder
            .read_frame(&mut canvas)
            .map_err(|e| map_webp_decode_error(e, budget))?;
        frames.push(DecodedImage::new(
            spec.clone(),
            capabilities,
            canvas.clone(),
        )?);
    }
    Ok(frames)
}

/// Encode an interleaved `U8` [`ImageSpec`] + buffer as a lossless WebP container (`VP8L` / `VP8X`).
pub fn encode_webp(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    spec.format.validate()?;
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "WebP dimensions must be strictly positive",
            None,
        ));
    }
    if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
        return Err(ImgError::unsupported(
            "WebP lossless encoder supports interleaved U8 pixels only",
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "WebP input pixel buffer byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    let color_type = match spec.format.layout {
        ChannelLayout::Gray => ColorType::L8,
        ChannelLayout::GrayAlpha => ColorType::La8,
        ChannelLayout::Rgb => ColorType::Rgb8,
        ChannelLayout::Rgba => ColorType::Rgba8,
        other => {
            return Err(ImgError::unsupported(
                format!("WebP encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    };

    let mut out = Vec::new();
    let mut encoder = WebPEncoder::new(&mut out);
    if let Some(icc) = &spec.color.icc_profile {
        encoder.set_icc_profile(icc.to_vec());
    }
    encoder
        .encode(data, spec.width, spec.height, color_type)
        .map_err(map_webp_encode_error)?;
    Ok(out)
}

fn map_webp_decode_error(err: DecodingError, budget: &ResourceBudget) -> ImgError {
    match err {
        DecodingError::IoError(io_err) => io_err.into(),
        DecodingError::MemoryLimitExceeded | DecodingError::ImageTooLarge => {
            ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                budget.max_live_bytes.saturating_add(1),
            )
        }
        DecodingError::UnsupportedFeature(msg) => ImgError::unsupported(msg, None),
        other => ImgError::malformed(other.to_string(), None),
    }
}

fn map_webp_encode_error(err: EncodingError) -> ImgError {
    match err {
        EncodingError::IoError(io_err) => io_err.into(),
        EncodingError::InvalidDimensions => {
            ImgError::malformed("WebP encoder rejected image dimensions (> 16384)", None)
        }
        other => ImgError::malformed(other.to_string(), None),
    }
}
