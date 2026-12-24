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

    // `png 0.18` inflates `iCCP` up to `Limits::bytes` inside `read_info()` (and otherwise only
    // charges ancillary chunks + 1 scanline row). Ignore text chunks unconditionally and cap
    // `Limits::bytes` to preflight metadata + budget headroom + 1 scanline, clamped to `max_live_bytes`.
    let max_scanline_bytes = u64::from(report.width.unwrap_or(budget.max_width))
        .saturating_mul(8)
        .saturating_add(64);
    let internal_limit_u64 = report
        .metadata_bytes
        .saturating_add(budget.max_metadata_bytes)
        .saturating_add(max_scanline_bytes)
        .min(budget.max_live_bytes)
        .max(1);
    let internal_limit_bytes = usize::try_from(internal_limit_u64).unwrap_or(usize::MAX);
    let mut decoder = Decoder::new_with_limits(
        Cursor::new(src),
        Limits {
            bytes: internal_limit_bytes,
        },
    );
    decoder.set_transformations(Transformations::EXPAND);
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);

    let mut reader = decoder.read_info().map_err(|err| match err {
        png::DecodingError::LimitsExceeded => ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            budget.max_metadata_bytes,
            budget.max_metadata_bytes.saturating_add(1),
        ),
        other => map_png_error(other, budget.max_live_bytes),
    })?;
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
    if let Some(icc) = extract_png_iccp_bounded(src, budget)? {
        color.icc_profile = Some(Arc::from(icc));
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
    let out_info = reader
        .next_frame(&mut raw)
        .map_err(|err| map_png_error(err, budget.max_live_bytes))?;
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

pub(crate) fn map_png_error(err: png::DecodingError, max_live_bytes: u64) -> ImgError {
    match err {
        png::DecodingError::LimitsExceeded => ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            max_live_bytes,
            max_live_bytes.saturating_add(1),
        ),
        png::DecodingError::IoError(io_err) => io_err.into(),
        png::DecodingError::Format(msg) => ImgError::malformed(msg.to_string(), None),
        png::DecodingError::Parameter(param) => ImgError::malformed(param.to_string(), None),
    }
}

/// Extract and bounded-inflate a PNG `iCCP` chunk directly so inflated bytes exceeding
/// `budget.max_metadata_bytes` or `budget.max_live_bytes` (or corrupt zlib streams) always fail closed deterministically.
pub(crate) fn extract_png_iccp_bounded(
    src: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    extract_png_iccp_bounded_prefix(src, true, budget)
}

/// Bounded `iCCP` extraction for a leading PNG prefix (`is_complete == false` stops cleanly when a chunk
/// spans beyond the prefix window, while still failing closed on malformed or corrupt `iCCP` chunks present in `src`).
pub(crate) fn extract_png_iccp_bounded_prefix(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    use std::io::Read;

    if budget.max_metadata_bytes == 0 || src.len() < 8 {
        return Ok(None);
    }
    let effective_cap = budget.max_metadata_bytes.min(budget.max_live_bytes);
    let max_meta = usize::try_from(effective_cap).unwrap_or(usize::MAX);
    let mut cur = libimg_io::SafeCursor::new(src);
    cur.skip(8)?;
    while !cur.is_empty() {
        if !is_complete && cur.remaining() < 8 {
            break;
        }
        let len = cur.read_u32_be()? as usize;
        let ctype = cur.read_array::<4>()?;
        if &ctype == b"IEND" || &ctype == b"IDAT" {
            break;
        }
        if !is_complete && (cur.remaining() as u64) < (len as u64).saturating_add(4) {
            break;
        }
        let payload = cur.read_bytes(len)?;
        let _crc = cur.read_u32_be()?;
        if &ctype == b"iCCP" {
            let Some(nul) = payload.iter().position(|&b| b == 0) else {
                return Err(ImgError::malformed(
                    "invalid PNG iCCP profile name",
                    Some(cur.stream_offset()),
                ));
            };
            let comp_idx = nul + 1;
            if comp_idx >= payload.len() || payload[comp_idx] != 0 {
                return Err(ImgError::malformed(
                    "invalid PNG iCCP compression method",
                    Some(cur.stream_offset()),
                ));
            }
            let zstream = &payload[comp_idx + 1..];
            let decoder = flate2::read::ZlibDecoder::new(zstream);
            let mut limited = decoder.take((max_meta as u64).saturating_add(1));
            let mut out = Vec::new();
            limited.read_to_end(&mut out)?;
            if out.len() > max_meta {
                if (out.len() as u64) > budget.max_live_bytes {
                    return Err(ImgError::budget_exceeded(
                        BudgetKind::LiveBytes,
                        budget.max_live_bytes,
                        out.len() as u64,
                    ));
                }
                return Err(ImgError::budget_exceeded(
                    BudgetKind::MetadataBytes,
                    budget.max_metadata_bytes,
                    out.len() as u64,
                ));
            }
            return Ok(Some(out));
        }
    }
    Ok(None)
}

pub(crate) fn map_png_encode_error(err: png::EncodingError) -> ImgError {
    match err {
        png::EncodingError::IoError(io_err) => io_err.into(),
        other => ImgError::malformed(other.to_string(), None),
    }
}
