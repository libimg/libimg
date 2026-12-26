use std::io::Cursor;
use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, Cicp, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use png::{
    BitDepth as PngBitDepth, BlendOp, ColorType as PngColorType, Decoder, DisposeOp, Encoder,
    Limits, Transformations,
};

use crate::exif::{
    copy_exif_bounded, prepare_exif_for_encode, prepare_exif_for_encode_with_budget,
};
use crate::preflight::{self, PngPreflightHints};
use crate::sequence::{
    FrameBlend, FrameDisposal, ImageFrame, ImageSequence, LoopCount, check_frame_rect,
};
use crate::{DecodedImage, PreflightReport};

/// Decode a PNG image using `png 0.18` gated by [`preflight::check_container_preflight`]
/// and [`ResourceBudget`] (`B1`, `B2`, `B5`, `B6`, `B10`).
pub fn decode_png(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let (report, hints) = preflight::check_container_preflight_with_hints(src, budget)?;
    decode_png_preflighted(src, budget, &report, hints.png)
}

pub(crate) fn decode_png_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
    hints: PngPreflightHints,
) -> ImgResult<DecodedImage> {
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
    let mut icc_bytes = 0u64;
    let icc_opt = if hints.scanned {
        if let Some(icc) = hints.iccp_inflated {
            Some(icc)
        } else if let Some((start, end)) = hints.iccp_span {
            if budget.max_metadata_bytes == 0 {
                None
            } else {
                Some(inflate_png_iccp_payload(
                    &src[start..end],
                    (end as u64).saturating_add(4),
                    budget,
                )?)
            }
        } else {
            None
        }
    } else {
        extract_png_iccp_bounded(src, budget)?
    };
    if let Some(icc) = icc_opt {
        icc_bytes = icc.len() as u64;
        color.icc_profile = Some(Arc::from(icc));
    }
    spec.color = color;
    let (orientation, exif) = if hints.scanned {
        match hints.exif_span {
            Some((start, end)) => copy_exif_bounded(&src[start..end], icc_bytes, budget)?,
            None => (None, None),
        }
    } else {
        extract_png_exif_bounded_prefix(src, true, icc_bytes, budget)?
    };
    spec.orientation = orientation;
    spec.exif = exif;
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

    let expected = spec.buffer_bytes()?;
    let interlaced = reader.info().interlaced;
    // PNG stores 16-bit samples big-endian; normalize to native-endian `u16` matching
    // `TileData::U16`. For non-interlaced 16-bit frames, stream rows into an unzeroed
    // `Vec::with_capacity(expected)` and byte-swap each row while hot in L1 cache (avoiding both
    // a full-frame zero-fill and a second cold-cache pass); `next_row()` returning `Ok(None)`
    // still invokes `finish_decoding()` to flush and validate the remaining IDAT stream/CRC.
    let data = if sample_type == SampleType::U16 && !interlaced && out_buf_bytes == expected {
        let mut raw = Vec::with_capacity(expected);
        while let Some(row) = reader
            .next_row()
            .map_err(|err| map_png_error(err, budget.max_live_bytes))?
        {
            let row_data = row.data();
            let start = raw.len();
            let next_len = start.saturating_add(row_data.len());
            if next_len > expected {
                return Err(ImgError::malformed_bounds(
                    "decoded PNG frame byte length mismatch",
                    None,
                    expected as u64,
                    next_len as u64,
                ));
            }
            raw.extend_from_slice(row_data);
            swap_u16_be_to_ne(&mut raw[start..]);
        }
        if raw.len() != expected {
            return Err(ImgError::malformed_bounds(
                "decoded PNG frame byte length mismatch",
                None,
                expected as u64,
                raw.len() as u64,
            ));
        }
        raw
    } else {
        let mut raw = vec![0u8; out_buf_bytes];
        let out_info = reader
            .next_frame(&mut raw)
            .map_err(|err| map_png_error(err, budget.max_live_bytes))?;
        let frame_bytes = out_info.buffer_size();
        raw.truncate(frame_bytes);

        if raw.len() != expected {
            return Err(ImgError::malformed_bounds(
                "decoded PNG frame byte length mismatch",
                None,
                expected as u64,
                raw.len() as u64,
            ));
        }

        if sample_type == SampleType::U16 {
            swap_u16_be_to_ne(&mut raw);
        }
        raw
    };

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
        gain_map: None,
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
        if let Some(exif) = prepare_exif_for_encode(spec.exif.as_deref(), spec.orientation)? {
            info.exif_metadata = Some(exif);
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
            for pair in data.as_chunks::<2>().0 {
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

/// Decode all frames of a PNG or APNG (`acTL`/`fcTL`/`fdAT`) into a unified [`ImageSequence`].
///
/// Static PNGs return a single-frame sequence with [`LoopCount::ONCE`]. Animated PNGs are
/// composited onto the full `IHDR` canvas (honoring `fcTL` sub-rectangles, `dispose_op`,
/// `blend_op`, and optional separate default `IDAT` images), enforcing `budget.check_frames`,
/// `budget.check_dimensions`, and cumulative `budget.check_alloc_bytes` (including compositing
/// and scratch buffers) before allocating frame memory.
pub fn decode_png_frames(src: &[u8], budget: &ResourceBudget) -> ImgResult<ImageSequence> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != crate::ContainerKind::Png {
        return Err(ImgError::malformed(
            format!("expected PNG container, got {:?}", report.container),
            Some(0),
        ));
    }

    let max_scanline_bytes = u64::from(report.width.unwrap_or(budget.max_width))
        .saturating_mul(8)
        .saturating_add(64);
    let internal_limit_u64 = report
        .metadata_bytes
        .saturating_add(budget.max_metadata_bytes)
        .saturating_add(max_scanline_bytes)
        .min(budget.max_live_bytes)
        .max(1);
    let mut decoder = Decoder::new_with_limits(
        Cursor::new(src),
        Limits {
            bytes: usize::try_from(internal_limit_u64).unwrap_or(usize::MAX),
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

    let (width, height, is_animated) = {
        let info = reader.info();
        (info.width, info.height, info.animation_control().is_some())
    };
    if !is_animated {
        drop(reader);
        let img = decode_png(src, budget)?;
        return Ok(ImageSequence::from_frames(vec![ImageFrame::new(img)])?
            .with_loop_count(LoopCount::ONCE));
    }
    budget.check_dimensions(width, height)?;

    let apng = scan_apng_chunks(src, width, height, budget)?;
    let num_frames = apng.num_frames;
    budget.check_frames(num_frames)?;

    let (out_color, out_depth) = reader.output_color_type();
    let src_layout = match out_color {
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

    let dst_layout = if apng.needs_alpha && !src_layout.has_alpha() {
        match src_layout {
            ChannelLayout::Gray => ChannelLayout::GrayAlpha,
            ChannelLayout::Rgb => ChannelLayout::Rgba,
            other => other,
        }
    } else {
        src_layout
    };

    let dst_format = PixelFormat::new(dst_layout, sample_type, bit_depth, false)?;
    let mut base_spec = ImageSpec::new(width, height, dst_format)?;
    base_spec.frame_count = num_frames;

    let alpha = if dst_layout.has_alpha() {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    let mut color = if let Some(cicp) = reader.info().coding_independent_code_points {
        ColorInfo::from_cicp(
            Cicp {
                color_primaries: cicp.color_primaries,
                transfer_characteristics: cicp.transfer_function,
                matrix_coefficients: cicp.matrix_coefficients,
                full_range: cicp.is_video_full_range_image,
            },
            alpha,
        )
    } else {
        let mut c = ColorInfo::srgb();
        c.alpha = alpha;
        c
    };
    let mut icc_bytes = 0u64;
    if let Some(icc) = extract_png_iccp_bounded(src, budget)? {
        icc_bytes = icc.len() as u64;
        color.icc_profile = Some(Arc::from(icc));
    }
    base_spec.color = color;
    let (orientation, exif) = extract_png_exif_bounded_prefix(src, true, icc_bytes, budget)?;
    base_spec.orientation = orientation;
    base_spec.exif = exif;
    budget.check_spec(&base_spec)?;

    let out_buf_bytes = reader.output_buffer_size().ok_or_else(|| {
        ImgError::overflow(
            "apng_output_buffer_size",
            Some(u64::from(width)),
            Some(u64::from(height)),
        )
    })?;
    let canvas_bytes = base_spec.buffer_bytes()?;
    let prev_bytes = if apng.needs_prev {
        canvas_bytes as u64
    } else {
        0
    };
    let row_scratch = (base_spec.row_bytes()? as u64).saturating_mul(4);
    // Final frame moves `canvas` directly, so peak owned canvases = `num_frames * canvas_bytes`.
    let peak_live = (canvas_bytes as u64)
        .checked_mul(u64::from(num_frames))
        .and_then(|v| v.checked_add(out_buf_bytes as u64))
        .and_then(|v| v.checked_add(prev_bytes))
        .and_then(|v| v.checked_add(row_scratch))
        .ok_or_else(|| {
            ImgError::overflow(
                "apng_peak_live_bytes",
                Some(canvas_bytes as u64),
                Some(u64::from(num_frames)),
            )
        })?;
    budget.check_alloc_bytes(peak_live)?;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: bit_depth.bits(),
        min_working_set_bytes: canvas_bytes as u64,
        ..DecodeCapabilities::default()
    };

    let mut scratch = vec![0u8; out_buf_bytes];
    if !apng.has_fctl_before_idat {
        // Skip the separate default `IDAT` image; it is not part of the animation sequence.
        reader
            .next_frame(&mut scratch)
            .map_err(|err| map_png_error(err, budget.max_live_bytes))?;
    }

    let mut canvas = vec![0u8; canvas_bytes];
    let mut prev_buf = if apng.needs_prev {
        vec![0u8; canvas_bytes]
    } else {
        Vec::new()
    };
    let src_bpp = usize::from(src_layout.channel_count()) * sample_type.byte_size();
    let dst_bpp = usize::from(dst_layout.channel_count()) * sample_type.byte_size();
    let mut frames = Vec::with_capacity(num_frames as usize);

    for (idx, fc) in apng.frames.iter().enumerate() {
        let out_info = reader
            .next_frame(&mut scratch)
            .map_err(|err| map_png_error(err, budget.max_live_bytes))?;
        if out_info.width != fc.width || out_info.height != fc.height {
            return Err(ImgError::malformed(
                format!(
                    "APNG frame {idx} decoded dimensions {}x{} do not match fcTL {}x{}",
                    out_info.width, out_info.height, fc.width, fc.height
                ),
                None,
            ));
        }
        let expected_src = (fc.width as usize)
            .checked_mul(fc.height as usize)
            .and_then(|px| px.checked_mul(src_bpp))
            .ok_or_else(|| ImgError::overflow("apng_frame_src_bytes", None, None))?;
        let got = out_info.buffer_size();
        if got != expected_src || got > scratch.len() {
            return Err(ImgError::malformed_bounds(
                "APNG frame decoded byte length mismatch",
                None,
                expected_src as u64,
                got as u64,
            ));
        }
        let frame_src = &mut scratch[..got];
        if sample_type == SampleType::U16 {
            swap_u16_be_to_ne(frame_src);
        }

        let is_last = idx + 1 == apng.frames.len();
        let save_prev = !is_last && fc.disposal == FrameDisposal::Previous && idx > 0;
        if save_prev {
            copy_apng_rect(&canvas, &mut prev_buf, width as usize, dst_bpp, fc);
        }

        composite_apng_rect(
            &mut canvas,
            width as usize,
            dst_layout,
            frame_src,
            src_layout,
            sample_type,
            fc,
        );

        let frame_data = if is_last {
            std::mem::take(&mut canvas)
        } else {
            let snap = canvas.clone();
            match fc.disposal {
                FrameDisposal::None => {}
                // Per APNG spec, `Previous` on frame 0 is treated as `Background`.
                FrameDisposal::Background => {
                    clear_apng_rect(&mut canvas, width as usize, dst_bpp, fc);
                }
                FrameDisposal::Previous => {
                    if idx == 0 {
                        clear_apng_rect(&mut canvas, width as usize, dst_bpp, fc);
                    } else {
                        restore_apng_rect(&prev_buf, &mut canvas, width as usize, dst_bpp, fc);
                    }
                }
            }
            snap
        };

        let image = DecodedImage::new(base_spec.clone(), capabilities, frame_data)?;
        frames.push(ImageFrame {
            image,
            delay_ms: fc.delay_ms,
            disposal: fc.disposal,
            blend: fc.blend,
            x_offset: 0,
            y_offset: 0,
        });
    }

    let loop_count = if apng.num_plays == 0 {
        LoopCount::Infinite
    } else {
        LoopCount::Finite(apng.num_plays)
    };
    Ok(ImageSequence::new(width, height, frames)?.with_loop_count(loop_count))
}

/// Encode an [`ImageSequence`] as a PNG / APNG byte vector under [`ResourceBudget::default()`].
pub fn encode_png_frames(sequence: &ImageSequence) -> ImgResult<Vec<u8>> {
    crate::sequence::encode_frames_with_budget(
        sequence,
        crate::CodecFormat::Png,
        &ResourceBudget::default(),
    )
}

/// Encode an [`ImageSequence`] as a PNG / APNG (`acTL`/`fcTL`/`fdAT`) byte vector under `budget`.
pub(crate) fn encode_png_frames_with_budget(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    if sequence.frames.len() == 1 {
        let f = &sequence.frames[0];
        if f.x_offset == 0
            && f.y_offset == 0
            && f.image.width() == sequence.width
            && f.image.height() == sequence.height
            && f.delay_ms == 0
            && sequence.loop_count == LoopCount::ONCE
        {
            return encode_png(&f.image.spec, &f.image.data);
        }
    }

    let first_spec = &sequence.frames[0].image.spec;
    let fmt = first_spec.format;
    if fmt.is_planar || fmt.sample_type.is_float() {
        return Err(ImgError::unsupported(
            "APNG encoder requires interleaved U8 or U16 pixels",
            None,
        ));
    }
    let color_type = match fmt.layout {
        ChannelLayout::Gray => PngColorType::Grayscale,
        ChannelLayout::GrayAlpha => PngColorType::GrayscaleAlpha,
        ChannelLayout::Rgb => PngColorType::Rgb,
        ChannelLayout::Rgba => PngColorType::Rgba,
        other => {
            return Err(ImgError::unsupported(
                format!("APNG encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    };
    let bit_depth = match fmt.sample_type {
        SampleType::U8 => PngBitDepth::Eight,
        SampleType::U16 => PngBitDepth::Sixteen,
        _ => unreachable!(),
    };

    let num_frames = u32::try_from(sequence.frames.len()).map_err(|_| {
        ImgError::overflow("apng_num_frames", Some(sequence.frames.len() as u64), None)
    })?;
    let num_plays = match sequence.loop_count {
        LoopCount::Infinite => 0,
        LoopCount::Finite(n) => n,
    };

    for (idx, f) in sequence.frames.iter().enumerate() {
        if f.image.spec.format != fmt {
            return Err(ImgError::unsupported(
                format!(
                    "APNG frame {idx} pixel format {:?} differs from frame 0 {:?}",
                    f.image.spec.format, fmt
                ),
                None,
            ));
        }
        check_frame_rect(
            sequence.width,
            sequence.height,
            f.x_offset,
            f.y_offset,
            f.image.width(),
            f.image.height(),
            "APNG fcTL",
        )?;
        let _ = delay_ms_to_apng_rational(f.delay_ms)?;
    }

    let f0 = &sequence.frames[0];
    let sep_def = f0.x_offset != 0
        || f0.y_offset != 0
        || f0.image.width() != sequence.width
        || f0.image.height() != sequence.height;
    let bpp = usize::from(fmt.channel_count()) * fmt.bytes_per_sample();
    let canvas_bytes = u64::from(sequence.width)
        .checked_mul(u64::from(sequence.height))
        .and_then(|px| px.checked_mul(bpp as u64))
        .ok_or_else(|| ImgError::overflow("apng_encode_canvas_bytes", None, None))?;
    if sep_def || fmt.sample_type == SampleType::U16 {
        budget.check_alloc_bytes(canvas_bytes)?;
    }

    let exif = prepare_exif_for_encode_with_budget(
        first_spec.exif.as_deref(),
        first_spec.orientation,
        budget,
    )?;
    let meta_total = (first_spec.color.icc_profile.as_ref().map_or(0, |b| b.len()) as u64)
        .checked_add(exif.as_ref().map_or(0, |b| b.len()) as u64)
        .ok_or_else(|| ImgError::overflow("apng_encode_meta_bytes", None, None))?;
    if meta_total > 0 {
        budget.check_metadata_bytes(meta_total)?;
    }

    let mut out = Vec::new();
    {
        let mut info = png::Info::with_size(sequence.width, sequence.height);
        info.color_type = color_type;
        info.bit_depth = bit_depth;
        if let Some(ref icc) = first_spec.color.icc_profile {
            info.icc_profile = Some(std::borrow::Cow::Borrowed(icc.as_ref()));
        }
        if let Some(exif_bytes) = exif {
            info.exif_metadata = Some(exif_bytes);
        }
        let mut encoder = Encoder::with_info(&mut out, info).map_err(map_png_encode_error)?;
        encoder
            .set_animated(num_frames, num_plays)
            .map_err(map_png_encode_error)?;
        if sep_def {
            encoder
                .set_sep_def_img(true)
                .map_err(map_png_encode_error)?;
        }
        let mut writer = encoder.write_header().map_err(map_png_encode_error)?;
        if let Some(cicp) = first_spec.color.cicp {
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
        if sep_def {
            let blank = vec![0u8; canvas_bytes as usize];
            writer
                .write_image_data(&blank)
                .map_err(map_png_encode_error)?;
        }

        let mut be_scratch = Vec::new();
        for f in &sequence.frames {
            let (num, den) = delay_ms_to_apng_rational(f.delay_ms)?;
            writer
                .set_frame_delay(num, den)
                .map_err(map_png_encode_error)?;
            writer
                .set_dispose_op(match f.disposal {
                    FrameDisposal::None => DisposeOp::None,
                    FrameDisposal::Background => DisposeOp::Background,
                    FrameDisposal::Previous => DisposeOp::Previous,
                })
                .map_err(map_png_encode_error)?;
            writer
                .set_blend_op(match f.blend {
                    FrameBlend::Source => BlendOp::Source,
                    FrameBlend::Over => BlendOp::Over,
                })
                .map_err(map_png_encode_error)?;
            writer
                .reset_frame_position()
                .map_err(map_png_encode_error)?;
            writer
                .set_frame_dimension(f.image.width(), f.image.height())
                .map_err(map_png_encode_error)?;
            writer
                .set_frame_position(f.x_offset, f.y_offset)
                .map_err(map_png_encode_error)?;
            if fmt.sample_type == SampleType::U16 {
                be_scratch.clear();
                be_scratch.reserve(f.image.data.len());
                for pair in f.image.data.as_chunks::<2>().0 {
                    let val = u16::from_ne_bytes([pair[0], pair[1]]);
                    be_scratch.extend_from_slice(&val.to_be_bytes());
                }
                writer
                    .write_image_data(&be_scratch)
                    .map_err(map_png_encode_error)?;
            } else {
                writer
                    .write_image_data(&f.image.data)
                    .map_err(map_png_encode_error)?;
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct ApngFrameCtrl {
    width: u32,
    height: u32,
    x_offset: u32,
    y_offset: u32,
    delay_ms: u32,
    disposal: FrameDisposal,
    blend: FrameBlend,
}

struct ApngScan {
    num_frames: u32,
    num_plays: u32,
    has_fctl_before_idat: bool,
    needs_alpha: bool,
    needs_prev: bool,
    frames: Vec<ApngFrameCtrl>,
}

fn scan_apng_chunks(
    src: &[u8],
    canvas_w: u32,
    canvas_h: u32,
    budget: &ResourceBudget,
) -> ImgResult<ApngScan> {
    let mut cur = libimg_io::SafeCursor::new(src);
    cur.skip(8)?;
    let mut actl: Option<(u32, u32)> = None;
    let mut saw_idat = false;
    let mut has_fctl_before_idat = false;
    let mut frames = Vec::new();
    let mut any_subrect = false;
    let mut any_bg_dispose = false;
    let mut needs_prev = false;

    while !cur.is_empty() {
        let len = cur.read_u32_be()? as usize;
        let ctype = cur.read_array::<4>()?;
        let offset = cur.stream_offset();
        let payload = cur.read_bytes(len)?;
        let _crc = cur.read_u32_be()?;
        match &ctype {
            b"IEND" => break,
            b"IDAT" => saw_idat = true,
            b"acTL" => {
                if payload.len() != 8 {
                    return Err(ImgError::malformed(
                        "invalid APNG acTL length",
                        Some(offset),
                    ));
                }
                let num_frames =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                let num_plays =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                if num_frames == 0 {
                    return Err(ImgError::malformed(
                        "APNG acTL num_frames must be >= 1",
                        Some(offset),
                    ));
                }
                budget.check_frames(num_frames)?;
                actl = Some((num_frames, num_plays));
            }
            b"fcTL" => {
                if payload.len() != 26 {
                    return Err(ImgError::malformed(
                        "invalid APNG fcTL length",
                        Some(offset),
                    ));
                }
                let next_count = u32::try_from(frames.len() + 1)
                    .map_err(|_| ImgError::overflow("apng_fctl_count", None, None))?;
                budget.check_frames(next_count)?;
                if !saw_idat {
                    has_fctl_before_idat = true;
                }
                let fw = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                let fh = u32::from_be_bytes([payload[8], payload[9], payload[10], payload[11]]);
                let x_off =
                    u32::from_be_bytes([payload[12], payload[13], payload[14], payload[15]]);
                let y_off =
                    u32::from_be_bytes([payload[16], payload[17], payload[18], payload[19]]);
                check_frame_rect(canvas_w, canvas_h, x_off, y_off, fw, fh, "APNG fcTL")?;
                let delay_num = u16::from_be_bytes([payload[20], payload[21]]);
                let delay_den = u16::from_be_bytes([payload[22], payload[23]]);
                let den = if delay_den == 0 {
                    100u64
                } else {
                    u64::from(delay_den)
                };
                let delay_ms = u32::try_from((u64::from(delay_num) * 1000 + den / 2) / den)
                    .unwrap_or(u32::MAX);
                let disposal = match payload[24] {
                    0 => FrameDisposal::None,
                    1 => FrameDisposal::Background,
                    2 => FrameDisposal::Previous,
                    other => {
                        return Err(ImgError::malformed(
                            format!("invalid APNG fcTL dispose_op {other}"),
                            Some(offset),
                        ));
                    }
                };
                let blend = match payload[25] {
                    0 => FrameBlend::Source,
                    1 => FrameBlend::Over,
                    other => {
                        return Err(ImgError::malformed(
                            format!("invalid APNG fcTL blend_op {other}"),
                            Some(offset),
                        ));
                    }
                };
                if x_off != 0 || y_off != 0 || fw != canvas_w || fh != canvas_h {
                    any_subrect = true;
                }
                if disposal == FrameDisposal::Background {
                    any_bg_dispose = true;
                }
                if disposal == FrameDisposal::Previous && !frames.is_empty() {
                    needs_prev = true;
                }
                frames.push(ApngFrameCtrl {
                    width: fw,
                    height: fh,
                    x_offset: x_off,
                    y_offset: y_off,
                    delay_ms,
                    disposal,
                    blend,
                });
            }
            _ => {}
        }
    }

    let (num_frames, num_plays) =
        actl.ok_or_else(|| ImgError::malformed("APNG missing acTL chunk", None))?;
    if frames.len() != num_frames as usize {
        return Err(ImgError::malformed_bounds(
            "APNG fcTL count does not match acTL num_frames",
            None,
            u64::from(num_frames),
            frames.len() as u64,
        ));
    }
    let f0 = frames[0];
    let f0_subrect =
        f0.x_offset != 0 || f0.y_offset != 0 || f0.width != canvas_w || f0.height != canvas_h;
    let needs_alpha =
        f0_subrect || (any_subrect && (any_bg_dispose || f0.disposal == FrameDisposal::Previous));
    Ok(ApngScan {
        num_frames,
        num_plays,
        has_fctl_before_idat,
        needs_alpha,
        needs_prev,
        frames,
    })
}

fn delay_ms_to_apng_rational(delay_ms: u32) -> ImgResult<(u16, u16)> {
    if let Ok(n) = u16::try_from(delay_ms) {
        Ok((n, 1000))
    } else if delay_ms <= 655_350 {
        Ok(((delay_ms + 5) / 10) as u16).map(|n| (n, 100))
    } else if delay_ms <= 6_553_500 {
        Ok(((delay_ms + 50) / 100) as u16).map(|n| (n, 10))
    } else if delay_ms <= 65_535_000 {
        Ok(((delay_ms + 500) / 1000) as u16).map(|n| (n, 1))
    } else {
        Err(ImgError::malformed_bounds(
            "APNG frame delay exceeds 65535 seconds",
            None,
            65_535_000,
            u64::from(delay_ms),
        ))
    }
}

fn copy_apng_rect(canvas: &[u8], prev: &mut [u8], canvas_w: usize, bpp: usize, fc: &ApngFrameCtrl) {
    let row_bytes = (fc.width as usize) * bpp;
    let stride = canvas_w * bpp;
    for y in 0..fc.height as usize {
        let src_off = (fc.y_offset as usize + y) * stride + (fc.x_offset as usize) * bpp;
        let dst_off = y * row_bytes;
        prev[dst_off..dst_off + row_bytes].copy_from_slice(&canvas[src_off..src_off + row_bytes]);
    }
}

fn restore_apng_rect(
    prev: &[u8],
    canvas: &mut [u8],
    canvas_w: usize,
    bpp: usize,
    fc: &ApngFrameCtrl,
) {
    let row_bytes = (fc.width as usize) * bpp;
    let stride = canvas_w * bpp;
    for y in 0..fc.height as usize {
        let src_off = y * row_bytes;
        let dst_off = (fc.y_offset as usize + y) * stride + (fc.x_offset as usize) * bpp;
        canvas[dst_off..dst_off + row_bytes].copy_from_slice(&prev[src_off..src_off + row_bytes]);
    }
}

fn clear_apng_rect(canvas: &mut [u8], canvas_w: usize, bpp: usize, fc: &ApngFrameCtrl) {
    let row_bytes = (fc.width as usize) * bpp;
    let stride = canvas_w * bpp;
    for y in 0..fc.height as usize {
        let dst_off = (fc.y_offset as usize + y) * stride + (fc.x_offset as usize) * bpp;
        canvas[dst_off..dst_off + row_bytes].fill(0);
    }
}

fn composite_apng_rect(
    canvas: &mut [u8],
    canvas_w: usize,
    dst_layout: ChannelLayout,
    src: &[u8],
    src_layout: ChannelLayout,
    sample_type: SampleType,
    fc: &ApngFrameCtrl,
) {
    let src_has_alpha = src_layout.has_alpha();
    let dst_has_alpha = dst_layout.has_alpha();
    let src_ch = usize::from(src_layout.channel_count());
    let dst_ch = usize::from(dst_layout.channel_count());
    let color_ch = if src_has_alpha { src_ch - 1 } else { src_ch };
    let fw = fc.width as usize;
    let fh = fc.height as usize;
    let x0 = fc.x_offset as usize;
    let y0 = fc.y_offset as usize;

    // Fast path: opaque source or BlendOp::Source with identical layout.
    if src_layout == dst_layout && (fc.blend == FrameBlend::Source || !src_has_alpha) {
        let bpp = src_ch * sample_type.byte_size();
        let row_bytes = fw * bpp;
        let stride = canvas_w * bpp;
        for y in 0..fh {
            let s = y * row_bytes;
            let d = (y0 + y) * stride + x0 * bpp;
            canvas[d..d + row_bytes].copy_from_slice(&src[s..s + row_bytes]);
        }
        return;
    }

    if sample_type == SampleType::U8 {
        for y in 0..fh {
            let s_row = y * fw * src_ch;
            let d_row = ((y0 + y) * canvas_w + x0) * dst_ch;
            for x in 0..fw {
                let sp = &src[s_row + x * src_ch..s_row + (x + 1) * src_ch];
                let dp = &mut canvas[d_row + x * dst_ch..d_row + (x + 1) * dst_ch];
                let sa = if src_has_alpha { sp[color_ch] } else { 255 };
                if fc.blend == FrameBlend::Source || sa == 255 {
                    dp[..color_ch].copy_from_slice(&sp[..color_ch]);
                    if dst_has_alpha {
                        dp[color_ch] = sa;
                    }
                } else if sa > 0 {
                    let da = u32::from(dp[color_ch]);
                    let sa32 = u32::from(sa);
                    let inv = 255 - sa32;
                    let out_a_num = sa32 * 255 + da * inv;
                    let out_a = (out_a_num + 127) / 255;
                    if out_a > 0 {
                        for c in 0..color_ch {
                            let num = u32::from(sp[c]) * sa32 * 255 + u32::from(dp[c]) * da * inv;
                            dp[c] = ((num + out_a_num / 2) / out_a_num).min(255) as u8;
                        }
                    }
                    dp[color_ch] = out_a.min(255) as u8;
                }
            }
        }
    } else {
        for y in 0..fh {
            let s_row = y * fw * src_ch * 2;
            let d_row = ((y0 + y) * canvas_w + x0) * dst_ch * 2;
            for x in 0..fw {
                let sp = &src[s_row + x * src_ch * 2..s_row + (x + 1) * src_ch * 2];
                let dp = &mut canvas[d_row + x * dst_ch * 2..d_row + (x + 1) * dst_ch * 2];
                let sa = if src_has_alpha {
                    u16::from_ne_bytes([sp[color_ch * 2], sp[color_ch * 2 + 1]])
                } else {
                    u16::MAX
                };
                if fc.blend == FrameBlend::Source || sa == u16::MAX {
                    dp[..color_ch * 2].copy_from_slice(&sp[..color_ch * 2]);
                    if dst_has_alpha {
                        dp[color_ch * 2..color_ch * 2 + 2].copy_from_slice(&sa.to_ne_bytes());
                    }
                } else if sa > 0 {
                    let da =
                        u64::from(u16::from_ne_bytes([dp[color_ch * 2], dp[color_ch * 2 + 1]]));
                    let sa64 = u64::from(sa);
                    let inv = 65_535 - sa64;
                    let out_a_num = sa64 * 65_535 + da * inv;
                    let out_a = (out_a_num + 32_767) / 65_535;
                    if out_a > 0 {
                        for c in 0..color_ch {
                            let sc = u64::from(u16::from_ne_bytes([sp[c * 2], sp[c * 2 + 1]]));
                            let dc = u64::from(u16::from_ne_bytes([dp[c * 2], dp[c * 2 + 1]]));
                            let num = sc * sa64 * 65_535 + dc * da * inv;
                            let oc = ((num + out_a_num / 2) / out_a_num).min(65_535) as u16;
                            dp[c * 2..c * 2 + 2].copy_from_slice(&oc.to_ne_bytes());
                        }
                    }
                    dp[color_ch * 2..color_ch * 2 + 2]
                        .copy_from_slice(&(out_a.min(65_535) as u16).to_ne_bytes());
                }
            }
        }
    }
}

/// Bounded `eXIf` extraction for a complete PNG or leading PNG prefix.
///
/// Checks cumulative `budget.check_metadata_bytes` and `budget.check_alloc_bytes` (including
/// `prior_meta_bytes`) before copying the `eXIf` payload.
pub(crate) fn extract_png_exif_bounded_prefix(
    src: &[u8],
    is_complete: bool,
    prior_meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<crate::exif::ParsedExif> {
    if src.len() < 8 {
        return Ok((None, None));
    }
    let mut cur = libimg_io::SafeCursor::new(src);
    cur.skip(8)?;
    while !cur.is_empty() {
        if !is_complete && cur.remaining() < 8 {
            break;
        }
        let len = cur.read_u32_be()? as usize;
        let ctype = cur.read_array::<4>()?;
        if &ctype == b"IEND" {
            break;
        }
        if !is_complete && (cur.remaining() as u64) < (len as u64).saturating_add(4) {
            break;
        }
        if &ctype == b"eXIf" {
            let payload = cur.read_bytes(len)?;
            let _crc = cur.read_u32_be()?;
            return copy_exif_bounded(payload, prior_meta_bytes, budget);
        }
        let skip = len
            .checked_add(4)
            .ok_or_else(|| ImgError::overflow("png_chunk_skip", Some(len as u64), None))?;
        cur.skip(skip)?;
    }
    Ok((None, None))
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
    if budget.max_metadata_bytes == 0 || src.len() < 8 {
        return Ok(None);
    }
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
            return inflate_png_iccp_payload(payload, cur.stream_offset(), budget).map(Some);
        }
    }
    Ok(None)
}

fn inflate_png_iccp_payload(
    payload: &[u8],
    err_offset: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let effective_cap = budget.max_metadata_bytes.min(budget.max_live_bytes);
    let max_meta = usize::try_from(effective_cap).unwrap_or(usize::MAX);
    let Some(nul) = payload.iter().position(|&b| b == 0) else {
        return Err(ImgError::malformed(
            "invalid PNG iCCP profile name",
            Some(err_offset),
        ));
    };
    let comp_idx = nul + 1;
    if comp_idx >= payload.len() || payload[comp_idx] != 0 {
        return Err(ImgError::malformed(
            "invalid PNG iCCP compression method",
            Some(err_offset),
        ));
    }
    let zstream = &payload[comp_idx + 1..];
    // Reuse `fdeflate` (already pulled in by `png`) rather than linking a second
    // zlib inflater (`miniz_oxide::inflate`) into `wasm32` minimal bundles.
    // Pass `max_meta + 1` so an exact-`max_meta` stream finishes verifying its
    // trailing Adler-32 checksum before `is_done()` is checked.
    let out = match fdeflate::decompress_to_vec_bounded(zstream, max_meta.saturating_add(1)) {
        Ok(v) => v,
        Err(fdeflate::BoundedDecompressionError::OutputTooLarge { partial_output }) => {
            partial_output
        }
        Err(fdeflate::BoundedDecompressionError::DecompressionError { inner }) => {
            return Err(ImgError::malformed(
                format!("invalid PNG iCCP zlib stream: {inner:?}"),
                Some(err_offset),
            ));
        }
    };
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
    Ok(out)
}

/// Convert big-endian `u16` sample pairs in `buf` to native endianness in place using 8-byte SWAR.
#[inline]
fn swap_u16_be_to_ne(buf: &mut [u8]) {
    #[cfg(target_endian = "little")]
    {
        let (chunks, rem) = buf.as_chunks_mut::<8>();
        for chunk in chunks {
            let v = u64::from_ne_bytes(*chunk);
            let swapped = ((v & 0x00FF_00FF_00FF_00FF) << 8) | ((v & 0xFF00_FF00_FF00_FF00) >> 8);
            *chunk = swapped.to_ne_bytes();
        }
        for pair in rem.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    #[cfg(target_endian = "big")]
    let _ = buf;
}

pub(crate) fn map_png_encode_error(err: png::EncodingError) -> ImgError {
    match err {
        png::EncodingError::IoError(io_err) => io_err.into(),
        other => ImgError::malformed(other.to_string(), None),
    }
}

#[cfg(test)]
mod u16_decode_tests {
    use super::*;

    #[test]
    fn swap_u16_be_to_ne_matches_scalar_for_all_tail_lengths() {
        for len in [0usize, 2, 4, 6, 8, 10, 12, 14, 16, 18, 30] {
            let src: Vec<u8> = (0..len).map(|i| (i * 37 + 0x13) as u8).collect();
            let mut expected = src.clone();
            for pair in expected.as_chunks_mut::<2>().0 {
                let val = u16::from_be_bytes(*pair);
                *pair = val.to_ne_bytes();
            }
            let mut actual = src;
            swap_u16_be_to_ne(&mut actual);
            assert_eq!(actual, expected, "len={len}");
        }
    }

    #[test]
    fn decode_png_u16_streaming_odd_widths_and_corrupt_idat_crc() {
        let budget = ResourceBudget::default();
        let rgb16 =
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap();
        for (w, h, fmt) in [
            (1, 1, PixelFormat::GRAY16),
            (3, 5, PixelFormat::GRAY16),
            (1, 3, rgb16),
            (3, 4, rgb16),
            (5, 3, PixelFormat::RGBA16),
            (9, 7, rgb16),
        ] {
            let spec = ImageSpec::new(w, h, fmt).unwrap();
            let n_samples = spec.buffer_bytes().unwrap() / 2;
            let data: Vec<u8> = (0..n_samples)
                .flat_map(|i| ((i as u16).wrapping_mul(0x0107).wrapping_add(0x00A5)).to_ne_bytes())
                .collect();
            let encoded = encode_png(&spec, &data).unwrap();
            let decoded = decode_png(&encoded, &budget).unwrap();
            assert_eq!(decoded.spec.format, fmt);
            assert_eq!(decoded.data, data, "{w}x{h} {fmt:?}");
            assert_eq!(decoded.data.capacity(), data.len());

            // Flip the final IDAT chunk's CRC byte and ensure `next_row()` flushing still rejects.
            let mut corrupt = encoded.clone();
            let mut pos = 8usize;
            let mut last_idat_crc = None;
            while pos + 12 <= corrupt.len() {
                let len = u32::from_be_bytes(corrupt[pos..pos + 4].try_into().unwrap()) as usize;
                if &corrupt[pos + 4..pos + 8] == b"IDAT" {
                    last_idat_crc = Some(pos + 8 + len);
                }
                pos += 12 + len;
            }
            let crc_off = last_idat_crc.expect("encoded PNG must contain IDAT");
            corrupt[crc_off] ^= 0x01;
            assert!(
                decode_png(&corrupt, &budget).is_err(),
                "corrupt IDAT CRC must fail for {w}x{h} {fmt:?}"
            );
        }
    }

    #[test]
    fn decode_png_u16_interlaced_adam7_fallback_roundtrip() {
        // Build a minimal 3x3 RGB16 Adam7-interlaced PNG using `flate2` to exercise the
        // non-streaming `next_frame` + `swap_u16_be_to_ne` path.
        use flate2::Compression;
        use flate2::write::ZlibEncoder;
        use std::io::Write;

        fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(kind);
            out.extend_from_slice(payload);
            let mut crc = flate2::Crc::new();
            crc.update(&out[start..]);
            out.extend_from_slice(&crc.sum().to_be_bytes());
        }

        let (w, h) = (3usize, 3usize);
        let px = |x: usize, y: usize| -> [u16; 3] {
            let base = ((y * w + x) as u16) * 0x1111;
            [
                base.wrapping_add(0x0102),
                base.wrapping_add(0x0304),
                base.wrapping_add(0x0506),
            ]
        };
        let passes = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        let mut raw_stream = Vec::new();
        for (x0, y0, dx, dy) in passes {
            if x0 >= w || y0 >= h {
                continue;
            }
            for y in (y0..h).step_by(dy) {
                raw_stream.push(0); // filter None
                for x in (x0..w).step_by(dx) {
                    for s in px(x, y) {
                        raw_stream.extend_from_slice(&s.to_be_bytes());
                    }
                }
            }
        }
        let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
        z.write_all(&raw_stream).unwrap();
        let idat = z.finish().unwrap();

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[16, 2, 0, 0, 1]); // 16-bit RGB, Adam7

        let mut png_bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        push_chunk(&mut png_bytes, b"IHDR", &ihdr);
        push_chunk(&mut png_bytes, b"IDAT", &idat);
        push_chunk(&mut png_bytes, b"IEND", &[]);

        let decoded = decode_png(&png_bytes, &ResourceBudget::default()).unwrap();
        let mut expected = Vec::with_capacity(w * h * 6);
        for y in 0..h {
            for x in 0..w {
                for s in px(x, y) {
                    expected.extend_from_slice(&s.to_ne_bytes());
                }
            }
        }
        let rgb16 =
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap();
        assert_eq!(decoded.spec.format, rgb16);
        assert_eq!(decoded.data, expected);
    }
}
