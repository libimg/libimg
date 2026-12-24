use std::io::Cursor;
use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, Cicp, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use png::{
    BitDepth as PngBitDepth, ColorType as PngColorType, Decoder, Encoder, Limits, Transformations,
};

use crate::{DecodedImage, preflight};

/// Decode a PNG image using `png 0.18` gated by [`preflight::check_container_preflight`]
/// and [`ResourceBudget`] (`B1`, `B2`, `B5`, `B6`, `B10`).
pub fn decode_png(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;

    let internal_limit_bytes =
        usize::try_from((budget.max_live_bytes / 2).max(1)).unwrap_or(usize::MAX);
    let mut decoder = Decoder::new_with_limits(
        Cursor::new(src),
        Limits {
            bytes: internal_limit_bytes,
        },
    );
    decoder.set_transformations(Transformations::EXPAND);
    if budget.max_metadata_bytes == 0 {
        decoder.set_ignore_text_chunk(true);
        decoder.set_ignore_iccp_chunk(true);
    }

    let mut reader = decoder.read_info().map_err(map_png_error)?;
    let (out_color, out_depth) = reader.output_color_type();
    let info = reader.info();
    let width = info.width;
    let height = info.height;
    let frame_count = info
        .animation_control()
        .map_or(1, |ac| ac.num_frames.max(1));

    let layout = match out_color {
        PngColorType::Grayscale => ChannelLayout::Gray,
        PngColorType::GrayscaleAlpha => ChannelLayout::GrayAlpha,
        PngColorType::Rgb => ChannelLayout::Rgb,
        PngColorType::Rgba => ChannelLayout::Rgba,
        PngColorType::Indexed => {
            return Err(ImgError::malformed(
                "PNG indexed color remained unexpanded",
                None,
            ));
        }
    };
    let (sample_type, bit_depth) = match out_depth {
        PngBitDepth::Eight => (SampleType::U8, BitDepth::B8),
        PngBitDepth::Sixteen => (SampleType::U16, BitDepth::B16),
        other => {
            return Err(ImgError::unsupported(
                format!("unexpected expanded PNG bit depth {other:?}"),
                None,
            ));
        }
    };

    let format = PixelFormat::new(layout, sample_type, bit_depth, false)?;
    let mut spec = ImageSpec::new(width, height, format)?;
    spec.frame_count = frame_count.max(report.frames);

    let alpha = if layout.has_alpha() {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    let mut color = if let Some(cicp) = info.coding_independent_code_points {
        let mapped = Cicp {
            color_primaries: cicp.color_primaries,
            transfer_characteristics: cicp.transfer_function,
            matrix_coefficients: cicp.matrix_coefficients,
            full_range: cicp.is_video_full_range_image,
        };
        ColorInfo::from_cicp(mapped, alpha)
    } else {
        let mut c = ColorInfo::srgb();
        c.alpha = alpha;
        c
    };
    if let Some(ref icc) = info.icc_profile {
        budget.check_metadata_bytes(icc.len() as u64)?;
        color.icc_profile = Some(Arc::from(icc.as_ref()));
    }
    spec.color = color;
    budget.check_spec(&spec)?;

    let out_buf_bytes = reader.output_buffer_size().ok_or_else(|| {
        ImgError::overflow(
            "png_output_buffer_size",
            Some(u64::from(width)),
            Some(u64::from(height)),
        )
    })?;
    let total_frame_bytes = (out_buf_bytes as u64)
        .checked_mul(u64::from(spec.frame_count.max(1)))
        .ok_or_else(|| {
            ImgError::overflow(
                "png_total_frame_bytes",
                Some(out_buf_bytes as u64),
                Some(u64::from(spec.frame_count)),
            )
        })?;
    budget.check_alloc_bytes(total_frame_bytes)?;
    let peak_with_scratch = (out_buf_bytes as u64)
        .checked_add((spec.row_bytes()? as u64).saturating_mul(4))
        .ok_or_else(|| ImgError::overflow("png_peak_bytes", Some(out_buf_bytes as u64), None))?;
    budget.check_alloc_bytes(peak_with_scratch)?;

    let mut raw = vec![0u8; out_buf_bytes];
    let out_info = reader.next_frame(&mut raw).map_err(map_png_error)?;
    let frame_bytes = out_info.buffer_size();
    raw.truncate(frame_bytes);

    let expected = spec.buffer_bytes()?;
    if raw.len() != expected {
        return Err(ImgError::malformed_bounds(
            "decoded PNG frame byte length mismatch",
            None,
            expected as u64,
            raw.len() as u64,
        ));
    }

    // PNG stores 16-bit samples big-endian; normalize in-place to native-endian `u16`
    // matching `TileData::U16` without allocating a second full-frame buffer.
    if sample_type == SampleType::U16 {
        for pair in raw.chunks_exact_mut(2) {
            let val = u16::from_be_bytes([pair[0], pair[1]]);
            pair.copy_from_slice(&val.to_ne_bytes());
        }
    }
    let data = raw;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: bit_depth.bits(),
        min_working_set_bytes: spec.row_bytes()? as u64,
        ..DecodeCapabilities::default()
    };

    Ok(DecodedImage {
        spec,
        capabilities,
        data,
    })
}

/// Encode an interleaved `U8`/`U16` [`ImageSpec`] + buffer as a PNG byte vector.
pub fn encode_png(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    spec.format.validate()?;
    if spec.format.is_planar || spec.format.sample_type.is_float() {
        return Err(ImgError::unsupported(
            "PNG encoder requires interleaved U8 or U16 pixels",
            None,
        ));
    }
    let color_type = match spec.format.layout {
        ChannelLayout::Gray => PngColorType::Grayscale,
        ChannelLayout::GrayAlpha => PngColorType::GrayscaleAlpha,
        ChannelLayout::Rgb => PngColorType::Rgb,
        ChannelLayout::Rgba => PngColorType::Rgba,
        other => {
            return Err(ImgError::unsupported(
                format!("PNG encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    };
    let bit_depth = match spec.format.sample_type {
        SampleType::U8 => PngBitDepth::Eight,
        SampleType::U16 => PngBitDepth::Sixteen,
        _ => unreachable!(),
    };

    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "PNG encode buffer length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    let mut out = Vec::new();
    {
        let mut info = png::Info::with_size(spec.width, spec.height);
        info.color_type = color_type;
        info.bit_depth = bit_depth;
        if let Some(ref icc) = spec.color.icc_profile {
            info.icc_profile = Some(std::borrow::Cow::Borrowed(icc.as_ref()));
        }
        let encoder = Encoder::with_info(&mut out, info).map_err(map_png_encode_error)?;
        let mut writer = encoder.write_header().map_err(map_png_encode_error)?;
        if let Some(cicp) = spec.color.cicp {
            writer
                .write_chunk(
                    png::chunk::cICP,
                    &[
                        cicp.color_primaries,
                        cicp.transfer_characteristics,
                        cicp.matrix_coefficients,
                        u8::from(cicp.full_range),
                    ],
                )
                .map_err(map_png_encode_error)?;
        }
        if spec.format.sample_type == SampleType::U16 {
            let mut be = Vec::with_capacity(expected);
            for pair in data.chunks_exact(2) {
                let val = u16::from_ne_bytes([pair[0], pair[1]]);
                be.extend_from_slice(&val.to_be_bytes());
            }
            writer.write_image_data(&be).map_err(map_png_encode_error)?;
        } else {
            writer
                .write_image_data(data)
                .map_err(map_png_encode_error)?;
        }
    }
    Ok(out)
}

fn map_png_error(err: png::DecodingError) -> ImgError {
    match err {
        png::DecodingError::LimitsExceeded => {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, 0, 0)
        }
        png::DecodingError::IoError(io_err) => io_err.into(),
        png::DecodingError::Format(msg) => ImgError::malformed(msg.to_string(), None),
        png::DecodingError::Parameter(param) => ImgError::malformed(param.to_string(), None),
    }
}

fn map_png_encode_error(err: png::EncodingError) -> ImgError {
    match err {
        png::EncodingError::IoError(io_err) => io_err.into(),
        other => ImgError::malformed(other.to_string(), None),
    }
}
