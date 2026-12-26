use std::io::Cursor;
use std::sync::Arc;

use image_webp::{
    ColorType, DecodingError, EncodingError, LoopCount as WebpLoopCount, WebPDecoder, WebPEncoder,
};
use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use crate::exif::{
    copy_exif_bounded, prepare_exif_for_encode, prepare_exif_for_encode_with_budget,
};
use crate::sequence::{
    FrameBlend, FrameDisposal, ImageFrame, ImageSequence, LoopCount, check_frame_rect,
};
use crate::{ContainerKind, DecodedImage, PreflightReport, preflight};

/// Decode a WebP image (`VP8` lossy, `VP8L` lossless, `VP8X` extended/animated frame 0)
/// gated by [`preflight::check_container_preflight`] (`B1–B10`) and [`ResourceBudget`].
pub fn decode_webp(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_webp_preflighted(src, budget, &report)
}

pub(crate) fn decode_webp_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Webp {
        return Err(ImgError::malformed(
            format!("expected WebP container, got {:?}", report.container),
            Some(0),
        ));
    }

    let decoder =
        WebPDecoder::new(Cursor::new(src)).map_err(|e| map_webp_decode_error(e, budget))?;
    decode_webp_from_decoder(src, decoder, budget)
}

fn decode_webp_from_decoder(
    src: &[u8],
    mut decoder: WebPDecoder<Cursor<&[u8]>>,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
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
    // Only extended `VP8X` containers can carry `ICCP` or `EXIF` chunks in `image-webp`.
    if src.get(12..16) == Some(b"VP8X") {
        let mut icc_bytes = 0u64;
        if let Some(icc) = decoder
            .icc_profile()
            .map_err(|e| map_webp_decode_error(e, budget))?
        {
            budget.check_metadata_bytes(icc.len() as u64)?;
            icc_bytes = icc.len() as u64;
            color.icc_profile = Some(Arc::from(icc));
        }
        if let Some(exif) = decoder
            .exif_metadata()
            .map_err(|e| map_webp_decode_error(e, budget))?
        {
            let (orientation, exif_arc) = copy_exif_bounded(&exif, icc_bytes, budget)?;
            spec.orientation = orientation;
            spec.exif = exif_arc;
        }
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
    let out_bytes_u64 = out_bytes as u64;
    budget.check_alloc_bytes(out_bytes_u64)?;

    let mut data = vec![0u8; out_bytes];
    decoder
        .read_image(&mut data)
        .map_err(|e| map_webp_decode_error(e, budget))?;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: 8,
        min_working_set_bytes: out_bytes_u64,
        ..DecodeCapabilities::default()
    };

    DecodedImage::new(spec, capabilities, data)
}

/// Decode all frames (`0..N`) of a WebP image (`ANIM`/`ANMF` or single-frame fallback) gated by
/// `budget.max_frames` and `budget.max_live_bytes`.
pub fn decode_webp_frames(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<DecodedImage>> {
    Ok(decode_webp_sequence(src, budget)?
        .frames
        .into_iter()
        .map(|f| f.image)
        .collect())
}

/// Decode all frames of a WebP image into a unified [`ImageSequence`], preserving frame delays,
/// `ANMF` disposal/blend flags, loop count, ICC profile, and EXIF metadata.
pub(crate) fn decode_webp_sequence(
    src: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<ImageSequence> {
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
        let img = decode_webp_from_decoder(src, decoder, budget)?;
        return Ok(ImageSequence::from_frames(vec![ImageFrame::new(img)])?
            .with_loop_count(LoopCount::ONCE));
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
    let mut icc_bytes = 0u64;
    if let Some(icc) = decoder
        .icc_profile()
        .map_err(|e| map_webp_decode_error(e, budget))?
    {
        budget.check_metadata_bytes(icc.len() as u64)?;
        icc_bytes = icc.len() as u64;
        color.icc_profile = Some(Arc::from(icc));
    }
    spec.color = color;
    if let Some(exif) = decoder
        .exif_metadata()
        .map_err(|e| map_webp_decode_error(e, budget))?
    {
        let (orientation, exif_arc) = copy_exif_bounded(&exif, icc_bytes, budget)?;
        spec.orientation = orientation;
        spec.exif = exif_arc;
    }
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

    let loop_count = match decoder.loop_count() {
        WebpLoopCount::Forever => LoopCount::Infinite,
        WebpLoopCount::Times(n) => LoopCount::Finite(u32::from(n.get())),
    };
    let anmf_meta = scan_webp_anmf_meta(src, width, height, frame_count as usize);
    // `image-webp` 0.2.4 leaves `background_color = None` by default, silently skipping `ANMF`
    // dispose-to-background clearing (RFC 9649 §2.7.1.3). Apply the `ANIM` background color hint
    // (BGRA on the wire -> RGBA for `image-webp`'s canvas), unless a bare lossy `VP8 ` frame
    // (no `ALPH`, not a full-canvas overwrite) follows a `Background`-disposed frame — in which
    // case `image-webp` 0.2.4's `composite_frame` clears its 4-byte RGBA canvas at stride 3.
    let has_bare_vp8_after_dispose = anmf_meta
        .windows(2)
        .any(|pair| pair[0].0 == FrameDisposal::Background && pair[1].2);
    if !has_bare_vp8_after_dispose {
        let bg_rgba = decoder
            .background_color_hint()
            .map_or([0, 0, 0, 0], |[b, g, r, a]| [r, g, b, a]);
        decoder
            .set_background_color(bg_rgba)
            .map_err(|e| map_webp_decode_error(e, budget))?;
    }

    let mut canvas = vec![0u8; out_bytes];
    let mut frames = Vec::with_capacity(frame_count as usize);
    for idx in 0..frame_count as usize {
        let delay_ms = decoder
            .read_frame(&mut canvas)
            .map_err(|e| map_webp_decode_error(e, budget))?;
        let (disposal, blend, _) =
            anmf_meta
                .get(idx)
                .copied()
                .unwrap_or((FrameDisposal::None, FrameBlend::Over, false));
        // Move `canvas` on the final frame so peak owned frame memory stays `frame_count * out_bytes`.
        let frame_buf = if idx + 1 == frame_count as usize {
            std::mem::take(&mut canvas)
        } else {
            canvas.clone()
        };
        let image = DecodedImage::new(spec.clone(), capabilities, frame_buf)?;
        frames.push(ImageFrame {
            image,
            delay_ms,
            disposal,
            blend,
            x_offset: 0,
            y_offset: 0,
        });
    }
    Ok(ImageSequence::new(width, height, frames)?.with_loop_count(loop_count))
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
    if let Some(exif) = prepare_exif_for_encode(spec.exif.as_deref(), spec.orientation)? {
        encoder.set_exif_metadata(exif.into_owned());
    }
    encoder
        .encode(data, spec.width, spec.height, color_type)
        .map_err(map_webp_encode_error)?;
    Ok(out)
}

/// Encode an [`ImageSequence`] as a lossless animated WebP container (`RIFF`/`VP8X`/`ANIM`/`ANMF`
/// muxed over `image-webp` `VP8L` chunks) under [`ResourceBudget::default()`].
pub fn encode_webp_frames(sequence: &ImageSequence) -> ImgResult<Vec<u8>> {
    crate::sequence::encode_frames_with_budget(
        sequence,
        crate::CodecFormat::Webp,
        &ResourceBudget::default(),
    )
}

/// Encode an [`ImageSequence`] as a lossless animated WebP container under `budget`.
///
/// Follows the WebP Container Specification (RFC 9649):
/// - `x_offset` and `y_offset` must be even (`ANMF` stores 2-pixel-aligned 24-bit offsets).
/// - `delay_ms` must fit in 24 bits (`<= 0x00FF_FFFF`).
/// - [`FrameDisposal::Previous`] is rejected because WebP supports only `None` and `Background`.
/// - `LoopCount::Finite(n)` must fit in `1..=65535`.
pub(crate) fn encode_webp_frames_with_budget(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    const WEBP_MAX_DIM: u32 = 16_384;
    const WEBP_MAX_DELAY_MS: u32 = 0x00FF_FFFF;

    if sequence.width > WEBP_MAX_DIM || sequence.height > WEBP_MAX_DIM {
        return Err(ImgError::malformed(
            "WebP canvas dimensions exceed 16384",
            None,
        ));
    }

    if sequence.frames.len() == 1 {
        let f = &sequence.frames[0];
        if f.x_offset == 0
            && f.y_offset == 0
            && f.image.width() == sequence.width
            && f.image.height() == sequence.height
            && f.delay_ms == 0
            && sequence.loop_count == LoopCount::ONCE
        {
            return encode_webp(&f.image.spec, &f.image.data);
        }
    }

    let loop_u16 = match sequence.loop_count {
        LoopCount::Infinite => 0u16,
        LoopCount::Finite(n) if (1..=u32::from(u16::MAX)).contains(&n) => n as u16,
        LoopCount::Finite(n) => {
            return Err(ImgError::malformed_bounds(
                "WebP finite loop count must be in 1..=65535",
                None,
                u64::from(u16::MAX),
                u64::from(n),
            ));
        }
    };

    let mut any_alpha = false;
    for f in &sequence.frames {
        let spec = &f.image.spec;
        if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
            return Err(ImgError::unsupported(
                "WebP lossless encoder supports interleaved U8 pixels only",
                None,
            ));
        }
        check_frame_rect(
            sequence.width,
            sequence.height,
            f.x_offset,
            f.y_offset,
            spec.width,
            spec.height,
            "WebP ANMF",
        )?;
        if (f.x_offset & 1) != 0 || (f.y_offset & 1) != 0 {
            return Err(ImgError::unsupported(
                format!(
                    "WebP ANMF requires even frame offsets, got ({}, {})",
                    f.x_offset, f.y_offset
                ),
                None,
            ));
        }
        if f.delay_ms > WEBP_MAX_DELAY_MS {
            return Err(ImgError::malformed_bounds(
                "WebP ANMF frame delay exceeds 24-bit limit",
                None,
                u64::from(WEBP_MAX_DELAY_MS),
                u64::from(f.delay_ms),
            ));
        }
        if f.disposal == FrameDisposal::Previous {
            return Err(ImgError::unsupported(
                "WebP ANMF does not support FrameDisposal::Previous",
                None,
            ));
        }
        if spec.format.layout.has_alpha() {
            any_alpha = true;
        }
    }

    let first_spec = &sequence.frames[0].image.spec;
    let icc = first_spec.color.icc_profile.as_deref();
    let exif = prepare_exif_for_encode_with_budget(
        first_spec.exif.as_deref(),
        first_spec.orientation,
        budget,
    )?;
    let meta_total = (icc.map_or(0, <[u8]>::len) as u64)
        .checked_add(exif.as_ref().map_or(0, |e| e.len()) as u64)
        .ok_or_else(|| ImgError::overflow("webp_anim_meta_bytes", None, None))?;
    if meta_total > 0 {
        budget.check_metadata_bytes(meta_total)?;
    }

    // Encode each frame into a standalone lossless VP8L stream and extract its VP8L chunk.
    let mut vp8l_chunks: Vec<Vec<u8>> = Vec::with_capacity(sequence.frames.len());
    let mut encoded_anmf_total = 0u64;
    for f in &sequence.frames {
        let spec = &f.image.spec;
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
        let mut single = Vec::new();
        WebPEncoder::new(&mut single)
            .encode(&f.image.data, spec.width, spec.height, color_type)
            .map_err(map_webp_encode_error)?;
        if single.len() < 25 || &single[12..16] != b"VP8L" {
            return Err(ImgError::malformed(
                "unexpected WebP lossless chunk header from encoder",
                None,
            ));
        }
        let vp8l_len =
            u32::from_le_bytes([single[16], single[17], single[18], single[19]]) as usize;
        let vp8l_end = 20usize
            .checked_add(vp8l_len)
            .ok_or_else(|| ImgError::overflow("webp_vp8l_end", None, None))?;
        if vp8l_end > single.len() {
            return Err(ImgError::malformed(
                "truncated VP8L chunk from encoder",
                None,
            ));
        }
        if (single[24] & 0x10) != 0 {
            any_alpha = true;
        }
        let vp8l_padded = (vp8l_len as u64) + ((vp8l_len & 1) as u64);
        // ANMF: 8-byte RIFF chunk header + 16-byte ANMF header + 8-byte VP8L header + padded payload
        let anmf_wire = 32u64
            .checked_add(vp8l_padded)
            .ok_or_else(|| ImgError::overflow("webp_anmf_wire", None, None))?;
        budget.check_chunk_bytes(anmf_wire - 8)?;
        encoded_anmf_total = encoded_anmf_total
            .checked_add(anmf_wire)
            .ok_or_else(|| ImgError::overflow("webp_anmf_total", None, None))?;
        budget.check_alloc_bytes(encoded_anmf_total)?;
        vp8l_chunks.push(single[20..vp8l_end].to_vec());
    }

    let padded_chunk_wire = |len: usize| -> u64 { 8 + (len as u64) + ((len & 1) as u64) };
    let icc_wire = icc.map_or(0, |b| padded_chunk_wire(b.len()));
    let exif_wire = exif.as_ref().map_or(0, |b| padded_chunk_wire(b.len()));
    // RIFF(12) + VP8X(8+10=18) + ICCP + ANIM(8+6=14) + ANMFs + EXIF
    let total_len = 44u64
        .checked_add(icc_wire)
        .and_then(|v| v.checked_add(encoded_anmf_total))
        .and_then(|v| v.checked_add(exif_wire))
        .ok_or_else(|| ImgError::overflow("webp_riff_total", None, None))?;
    if total_len > u64::from(u32::MAX) {
        return Err(ImgError::malformed(
            "animated WebP exceeds 32-bit RIFF container limit",
            None,
        ));
    }
    let peak = total_len
        .checked_add(encoded_anmf_total)
        .ok_or_else(|| ImgError::overflow("webp_mux_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let mut flags = 0x02u8; // Animation
    if icc.is_some() {
        flags |= 0x20;
    }
    if any_alpha {
        flags |= 0x10;
    }
    if exif.is_some() {
        flags |= 0x08;
    }

    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((total_len - 8) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");

    // VP8X (10-byte payload)
    out.extend_from_slice(b"VP8X");
    out.extend_from_slice(&10u32.to_le_bytes());
    out.extend_from_slice(&[flags, 0, 0, 0]);
    write_u24_le(&mut out, sequence.width - 1);
    write_u24_le(&mut out, sequence.height - 1);

    if let Some(icc_bytes) = icc {
        write_riff_chunk(&mut out, b"ICCP", icc_bytes);
    }

    // ANIM (6-byte payload: transparent black BGRA + loop count)
    out.extend_from_slice(b"ANIM");
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&loop_u16.to_le_bytes());

    for (f, vp8l) in sequence.frames.iter().zip(vp8l_chunks.iter()) {
        let vp8l_padded = vp8l.len() + (vp8l.len() & 1);
        let anmf_payload_len = (16 + 8 + vp8l_padded) as u32;
        out.extend_from_slice(b"ANMF");
        out.extend_from_slice(&anmf_payload_len.to_le_bytes());
        write_u24_le(&mut out, f.x_offset / 2);
        write_u24_le(&mut out, f.y_offset / 2);
        write_u24_le(&mut out, f.image.width() - 1);
        write_u24_le(&mut out, f.image.height() - 1);
        write_u24_le(&mut out, f.delay_ms);
        let mut frame_flags = 0u8;
        if f.blend == FrameBlend::Source {
            frame_flags |= 0x02; // 1 = do not blend, 0 = alpha blend
        }
        if f.disposal == FrameDisposal::Background {
            frame_flags |= 0x01; // 1 = dispose to background, 0 = do not dispose
        }
        out.push(frame_flags);
        write_riff_chunk(&mut out, b"VP8L", vp8l);
    }

    if let Some(ref exif_bytes) = exif {
        write_riff_chunk(&mut out, b"EXIF", exif_bytes);
    }
    Ok(out)
}

fn write_u24_le(out: &mut Vec<u8>, v: u32) {
    let b = v.to_le_bytes();
    out.extend_from_slice(&b[..3]);
}

fn write_riff_chunk(out: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if (payload.len() & 1) != 0 {
        out.push(0);
    }
}

fn scan_webp_anmf_meta(
    src: &[u8],
    canvas_w: u32,
    canvas_h: u32,
    max_frames: usize,
) -> Vec<(FrameDisposal, FrameBlend, bool)> {
    let mut out = Vec::with_capacity(max_frames);
    if src.len() < 30 || &src[12..16] != b"VP8X" {
        return out;
    }
    let read_u24 = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], 0]);
    let mut pos = 30usize;
    while pos + 8 <= src.len() && out.len() < max_frames {
        let fourcc = &src[pos..pos + 4];
        let size =
            u32::from_le_bytes([src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]]) as usize;
        let payload_start = pos + 8;
        let Some(payload_end) = payload_start.checked_add(size) else {
            break;
        };
        if payload_end > src.len() {
            break;
        }
        if fourcc == b"ANMF" && size >= 16 {
            let hdr = &src[payload_start..payload_start + 16];
            let fx = read_u24(&hdr[0..3]).saturating_mul(2);
            let fy = read_u24(&hdr[3..6]).saturating_mul(2);
            let fw = read_u24(&hdr[6..9]).saturating_add(1);
            let fh = read_u24(&hdr[9..12]).saturating_add(1);
            let flags = hdr[15];
            let disposal = if (flags & 0x01) != 0 {
                FrameDisposal::Background
            } else {
                FrameDisposal::None
            };
            let blend = if (flags & 0x02) != 0 {
                FrameBlend::Source
            } else {
                FrameBlend::Over
            };
            let is_full_overwrite = fx == 0
                && fy == 0
                && fw == canvas_w
                && fh == canvas_h
                && blend == FrameBlend::Source;
            let bare_vp8_needs_clear = !is_full_overwrite
                && size >= 20
                && &src[payload_start + 16..payload_start + 20] == b"VP8 ";
            out.push((disposal, blend, bare_vp8_needs_clear));
        }
        let Some(next) = payload_end.checked_add(size & 1) else {
            break;
        };
        pos = next;
    }
    out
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
