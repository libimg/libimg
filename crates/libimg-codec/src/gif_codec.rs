use std::io::Cursor;
use std::num::NonZeroU64;

use gif::{ColorOutput, DecodeOptions, DisposalMethod, Encoder, Frame, MemoryLimit, Repeat};
use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use crate::sequence::{
    FrameBlend, FrameDisposal, ImageFrame, ImageSequence, LoopCount, check_frame_rect,
};
use crate::{ContainerKind, DecodedImage, PreflightReport, preflight};

/// GIF frame disposal behavior after rendering a frame onto the logical screen canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GifDisposal {
    Any,
    Keep,
    Background,
    Previous,
}

impl From<DisposalMethod> for GifDisposal {
    fn from(value: DisposalMethod) -> Self {
        match value {
            DisposalMethod::Any => Self::Any,
            DisposalMethod::Keep => Self::Keep,
            DisposalMethod::Background => Self::Background,
            DisposalMethod::Previous => Self::Previous,
        }
    }
}

impl From<GifDisposal> for DisposalMethod {
    fn from(value: GifDisposal) -> Self {
        match value {
            GifDisposal::Any => Self::Any,
            GifDisposal::Keep => Self::Keep,
            GifDisposal::Background => Self::Background,
            GifDisposal::Previous => Self::Previous,
        }
    }
}

/// A composited RGBA8 animation frame extracted from a GIF container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GifDecodedFrame {
    pub image: DecodedImage,
    pub delay_cs: u16,
    pub disposal: GifDisposal,
}

/// Input frame specification for multi-frame [`encode_gif_frames`].
#[derive(Debug, Clone)]
pub struct GifFrameInput<'a> {
    pub rgba8: &'a [u8],
    pub delay_cs: u16,
    pub disposal: GifDisposal,
}

/// Decode frame 0 of a GIF (`GIF87a` / `GIF89a`) into `PixelFormat::RGBA8` composited onto the
/// logical screen canvas, gated by [`preflight::check_container_preflight`] (`B1–B10`) and
/// [`ResourceBudget`].
pub fn decode_gif(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_gif_preflighted(src, budget, &report)
}

pub(crate) fn decode_gif_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Gif {
        return Err(ImgError::malformed(
            format!("expected GIF container, got {:?}", report.container),
            Some(0),
        ));
    }

    // Decode frame 0 as indexed bytes and expand directly through a 256-entry RGBA LUT onto the
    // zero-initialized logical screen canvas, avoiding `gif`'s intermediate RGBA frame buffer,
    // a throwaway `non_disposed` canvas, and per-pixel disposal/bounds checks.
    let mut decoder = open_gif_decoder_with_output(src, budget, ColorOutput::Indexed)?;
    let width = u32::from(decoder.width());
    let height = u32::from(decoder.height());
    budget.check_dimensions(width, height)?;

    let mut spec = ImageSpec::new(width, height, PixelFormat::RGBA8)?;
    spec.frame_count = report.frames.max(1);
    spec.color.alpha = AlphaMode::Straight;
    budget.check_spec(&spec)?;

    let canvas_bytes = spec.buffer_bytes()?;
    budget.check_alloc_bytes(canvas_bytes as u64)?;

    let (left, top, fw, fh, transparent, local_lut) = {
        let info = decoder
            .next_frame_info()
            .map_err(|e| map_gif_decode_error(e, budget))?
            .ok_or_else(|| ImgError::malformed("GIF stream contains no image frames", None))?;
        let left = u32::from(info.left);
        let top = u32::from(info.top);
        let fw = u32::from(info.width);
        let fh = u32::from(info.height);
        if fw == 0
            || fh == 0
            || left.checked_add(fw).is_none_or(|x| x > width)
            || top.checked_add(fh).is_none_or(|y| y > height)
        {
            return Err(ImgError::malformed(
                "GIF frame rectangle out of logical screen bounds",
                None,
            ));
        }
        let local_lut = info
            .palette
            .as_deref()
            .map(|pal| build_gif_rgba_lut(pal, info.transparent));
        (left, top, fw, fh, info.transparent, local_lut)
    };
    let lut = match local_lut {
        Some(lut) => lut,
        None => {
            let pal = decoder.global_palette().ok_or_else(|| {
                ImgError::malformed("no color table available for current frame", None)
            })?;
            build_gif_rgba_lut(pal, transparent)
        }
    };

    let fw_usize = fw as usize;
    let frame_px = fw_usize * (fh as usize);
    let mut indices = vec![0u8; frame_px];
    decoder
        .read_into_buffer(&mut indices)
        .map_err(|e| map_gif_decode_error(e, budget))?;

    let mut canvas = vec![0u8; canvas_bytes];
    if left == 0 && top == 0 && fw == width && fh == height {
        for (dst, &idx) in canvas.as_chunks_mut::<4>().0.iter_mut().zip(&indices) {
            *dst = lut[idx as usize];
        }
    } else {
        let cw = width as usize;
        let left_usize = left as usize;
        let top_usize = top as usize;
        let row_bytes = fw_usize * 4;
        for (fy, src_row) in indices.chunks_exact(fw_usize).enumerate() {
            let dst_start = ((top_usize + fy) * cw + left_usize) * 4;
            let dst_row = canvas[dst_start..dst_start + row_bytes]
                .as_chunks_mut::<4>()
                .0;
            for (dst, &idx) in dst_row.iter_mut().zip(src_row) {
                *dst = lut[idx as usize];
            }
        }
    }

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: 8,
        min_working_set_bytes: canvas_bytes as u64,
        ..DecodeCapabilities::default()
    };

    DecodedImage::new(spec, capabilities, canvas)
}

/// Decode and composite all frames (`0..N`) of an animated GIF onto the logical screen canvas,
/// honoring sub-frame `(left, top)` offsets, transparency, and [`GifDisposal`] rules.
pub fn decode_gif_frames(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<GifDecodedFrame>> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != ContainerKind::Gif {
        return Err(ImgError::malformed(
            format!("expected GIF container, got {:?}", report.container),
            Some(0),
        ));
    }

    let frame_count = report.frames.max(1);
    budget.check_frames(frame_count)?;

    let mut decoder = open_gif_decoder(src, budget)?;
    let width = u32::from(decoder.width());
    let height = u32::from(decoder.height());
    budget.check_dimensions(width, height)?;

    let mut base_spec = ImageSpec::new(width, height, PixelFormat::RGBA8)?;
    base_spec.frame_count = frame_count;
    base_spec.color = ColorInfo::srgb();
    base_spec.color.alpha = AlphaMode::Straight;
    budget.check_spec(&base_spec)?;

    let canvas_bytes = base_spec.buffer_bytes()?;
    let total_alloc = (canvas_bytes as u64)
        .checked_mul(u64::from(frame_count))
        .ok_or_else(|| {
            ImgError::overflow(
                "gif_all_frames_bytes",
                Some(canvas_bytes as u64),
                Some(u64::from(frame_count)),
            )
        })?;
    budget.check_alloc_bytes(total_alloc)?;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: 8,
        min_working_set_bytes: canvas_bytes as u64,
        ..DecodeCapabilities::default()
    };

    let mut non_disposed = vec![0u8; canvas_bytes];
    let mut frames = Vec::with_capacity(frame_count as usize);

    while let Some(frame) = decoder
        .read_next_frame()
        .map_err(|e| map_gif_decode_error(e, budget))?
    {
        let next_idx = u32::try_from(frames.len() + 1)
            .map_err(|_| ImgError::overflow("gif_frame_idx", Some(frames.len() as u64), None))?;
        budget.check_frames(next_idx)?;

        let delay_cs = frame.delay;
        let disposal = GifDisposal::from(frame.dispose);
        let mut canvas = non_disposed.clone();
        composite_gif_frame(width, height, frame, &mut non_disposed, &mut canvas)?;
        let image = DecodedImage::new(base_spec.clone(), capabilities, canvas)?;
        frames.push(GifDecodedFrame {
            image,
            delay_cs,
            disposal,
        });
    }

    if frames.is_empty() {
        return Err(ImgError::malformed(
            "GIF stream contains no image frames",
            None,
        ));
    }

    Ok(frames)
}

/// Encode a single-frame [`ImageSpec`] (`U8` `Gray`/`GrayAlpha`/`Rgb`/`Rgba`) into a GIF byte stream.
pub fn encode_gif(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    spec.format.validate()?;
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "GIF dimensions must be strictly positive",
            None,
        ));
    }
    if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
        return Err(ImgError::unsupported(
            "GIF encoder supports interleaved U8 pixels only",
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "GIF input pixel buffer byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    let w16 = u16::try_from(spec.width).map_err(|_| {
        ImgError::malformed_bounds(
            "GIF width exceeds 16-bit logical screen limit (65535)",
            None,
            u64::from(u16::MAX),
            u64::from(spec.width),
        )
    })?;
    let h16 = u16::try_from(spec.height).map_err(|_| {
        ImgError::malformed_bounds(
            "GIF height exceeds 16-bit logical screen limit (65535)",
            None,
            u64::from(u16::MAX),
            u64::from(spec.height),
        )
    })?;

    let rgba = to_rgba8_owned(spec.format.layout, data)?;
    let frame = GifFrameInput {
        rgba8: &rgba,
        delay_cs: 0,
        disposal: GifDisposal::Keep,
    };
    encode_gif_frames(w16, h16, &[frame], false)
}

/// Encode one or more full-canvas `RGBA8` frames into a GIF89a byte stream.
pub fn encode_gif_frames(
    width: u16,
    height: u16,
    frames: &[GifFrameInput<'_>],
    repeat_forever: bool,
) -> ImgResult<Vec<u8>> {
    if width == 0 || height == 0 || frames.is_empty() {
        return Err(ImgError::malformed(
            "GIF requires positive dimensions and at least one frame",
            None,
        ));
    }
    let expected = usize::from(width)
        .checked_mul(usize::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ImgError::overflow("gif_encode_bytes", None, None))?;

    let mut out = Vec::new();
    {
        let mut encoder =
            Encoder::new(&mut out, width, height, &[]).map_err(map_gif_encode_error)?;
        if repeat_forever {
            encoder
                .set_repeat(Repeat::Infinite)
                .map_err(map_gif_encode_error)?;
        }
        for input in frames {
            if input.rgba8.len() != expected {
                return Err(ImgError::malformed_bounds(
                    "GIF frame RGBA8 buffer length mismatch",
                    None,
                    expected as u64,
                    input.rgba8.len() as u64,
                ));
            }
            let mut scratch = input.rgba8.to_vec();
            let mut frame = Frame::from_rgba(width, height, &mut scratch);
            frame.delay = input.delay_cs;
            frame.dispose = DisposalMethod::from(input.disposal);
            encoder.write_frame(&frame).map_err(map_gif_encode_error)?;
        }
    }
    Ok(out)
}

/// Decode all frames of a GIF into a unified [`ImageSequence`], enforcing `budget.check_frames`
/// and cumulative live-byte caps (including the compositing canvas) before allocation.
pub(crate) fn decode_gif_sequence(src: &[u8], budget: &ResourceBudget) -> ImgResult<ImageSequence> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != ContainerKind::Gif {
        return Err(ImgError::malformed(
            format!("expected GIF container, got {:?}", report.container),
            Some(0),
        ));
    }

    let frame_count = report.frames.max(1);
    budget.check_frames(frame_count)?;

    let mut decoder = open_gif_decoder(src, budget)?;
    let width = u32::from(decoder.width());
    let height = u32::from(decoder.height());
    budget.check_dimensions(width, height)?;

    let mut base_spec = ImageSpec::new(width, height, PixelFormat::RGBA8)?;
    base_spec.frame_count = frame_count;
    base_spec.color = ColorInfo::srgb();
    base_spec.color.alpha = AlphaMode::Straight;
    budget.check_spec(&base_spec)?;

    let canvas_bytes = base_spec.buffer_bytes()?;
    let peak_alloc = (canvas_bytes as u64)
        .checked_mul(u64::from(frame_count).saturating_add(1))
        .ok_or_else(|| {
            ImgError::overflow(
                "gif_sequence_peak_bytes",
                Some(canvas_bytes as u64),
                Some(u64::from(frame_count)),
            )
        })?;
    budget.check_alloc_bytes(peak_alloc)?;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: 8,
        min_working_set_bytes: canvas_bytes as u64,
        ..DecodeCapabilities::default()
    };

    let mut non_disposed = vec![0u8; canvas_bytes];
    let mut frames = Vec::with_capacity(frame_count as usize);

    while let Some(frame) = decoder
        .read_next_frame()
        .map_err(|e| map_gif_decode_error(e, budget))?
    {
        let next_idx = u32::try_from(frames.len() + 1)
            .map_err(|_| ImgError::overflow("gif_frame_idx", Some(frames.len() as u64), None))?;
        budget.check_frames(next_idx)?;
        let needed = (canvas_bytes as u64)
            .checked_mul(u64::from(next_idx).saturating_add(1))
            .ok_or_else(|| ImgError::overflow("gif_sequence_live_bytes", None, None))?;
        budget.check_alloc_bytes(needed)?;

        let delay_ms = u32::from(frame.delay).saturating_mul(10);
        let disposal = match frame.dispose {
            DisposalMethod::Any | DisposalMethod::Keep => FrameDisposal::None,
            DisposalMethod::Background => FrameDisposal::Background,
            DisposalMethod::Previous => FrameDisposal::Previous,
        };
        let mut canvas = non_disposed.clone();
        composite_gif_frame(width, height, frame, &mut non_disposed, &mut canvas)?;
        let image = DecodedImage::new(base_spec.clone(), capabilities, canvas)?;
        frames.push(ImageFrame {
            image,
            delay_ms,
            disposal,
            blend: FrameBlend::Over,
            x_offset: 0,
            y_offset: 0,
        });
    }

    if frames.is_empty() {
        return Err(ImgError::malformed(
            "GIF stream contains no image frames",
            None,
        ));
    }

    let loop_count = match decoder.repeat() {
        Repeat::Infinite => LoopCount::Infinite,
        Repeat::Finite(n) => LoopCount::Finite(u32::from(n) + 1),
    };
    Ok(ImageSequence::new(width, height, frames)?.with_loop_count(loop_count))
}

/// Encode a unified [`ImageSequence`] into a GIF89a byte stream under `budget`.
pub(crate) fn encode_gif_sequence(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let w16 = u16::try_from(sequence.width).map_err(|_| {
        ImgError::malformed_bounds(
            "GIF width exceeds 16-bit logical screen limit (65535)",
            None,
            u64::from(u16::MAX),
            u64::from(sequence.width),
        )
    })?;
    let h16 = u16::try_from(sequence.height).map_err(|_| {
        ImgError::malformed_bounds(
            "GIF height exceeds 16-bit logical screen limit (65535)",
            None,
            u64::from(u16::MAX),
            u64::from(sequence.height),
        )
    })?;

    let repeat = match sequence.loop_count {
        LoopCount::Infinite => Some(Repeat::Infinite),
        LoopCount::Finite(1) => None,
        LoopCount::Finite(n) => {
            let extra = n
                .checked_sub(1)
                .and_then(|v| u16::try_from(v).ok())
                .ok_or_else(|| {
                    ImgError::malformed_bounds(
                        "GIF finite loop count must be in 1..=65536",
                        None,
                        65_536,
                        u64::from(n),
                    )
                })?;
            Some(Repeat::Finite(extra))
        }
    };

    for input in &sequence.frames {
        let spec = &input.image.spec;
        if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
            return Err(ImgError::unsupported(
                "GIF encoder supports interleaved U8 pixels only",
                None,
            ));
        }
        check_frame_rect(
            sequence.width,
            sequence.height,
            input.x_offset,
            input.y_offset,
            spec.width,
            spec.height,
            "GIF",
        )?;
        let rgba_bytes = u64::from(spec.width)
            .checked_mul(u64::from(spec.height))
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| ImgError::overflow("gif_frame_rgba_bytes", None, None))?;
        budget.check_alloc_bytes(rgba_bytes)?;
    }

    let mut out = Vec::new();
    {
        let mut encoder = Encoder::new(&mut out, w16, h16, &[]).map_err(map_gif_encode_error)?;
        if let Some(rep) = repeat {
            encoder.set_repeat(rep).map_err(map_gif_encode_error)?;
        }
        for input in &sequence.frames {
            let spec = &input.image.spec;
            let mut rgba = to_rgba8_owned(spec.format.layout, &input.image.data)?;
            let mut frame = Frame::from_rgba(spec.width as u16, spec.height as u16, &mut rgba);
            frame.left = input.x_offset as u16;
            frame.top = input.y_offset as u16;
            frame.delay = u16::try_from(input.delay_ms.saturating_add(5) / 10).unwrap_or(u16::MAX);
            frame.dispose = match input.disposal {
                FrameDisposal::None => DisposalMethod::Keep,
                FrameDisposal::Background => DisposalMethod::Background,
                FrameDisposal::Previous => DisposalMethod::Previous,
            };
            encoder.write_frame(&frame).map_err(map_gif_encode_error)?;
        }
    }
    Ok(out)
}

fn open_gif_decoder<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<gif::Decoder<Cursor<&'a [u8]>>> {
    open_gif_decoder_with_output(src, budget, ColorOutput::RGBA)
}

fn open_gif_decoder_with_output<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
    color_output: ColorOutput,
) -> ImgResult<gif::Decoder<Cursor<&'a [u8]>>> {
    let mut opts = DecodeOptions::new();
    opts.set_color_output(color_output);
    let mem_limit = NonZeroU64::new(budget.max_live_bytes.max(1)).expect("max(1) is non-zero");
    opts.set_memory_limit(MemoryLimit::Bytes(mem_limit));
    opts.read_info(Cursor::new(src))
        .map_err(|e| map_gif_decode_error(e, budget))
}

/// Build a 256-entry RGBA8 lookup table for frame-0 compositing onto a transparent-black canvas.
/// Out-of-palette indices and the optional transparent index both map to `[0, 0, 0, 0]`,
/// matching [`composite_gif_frame`] over a zeroed `non_disposed` buffer.
#[inline]
fn build_gif_rgba_lut(palette: &[u8], transparent: Option<u8>) -> [[u8; 4]; 256] {
    let mut lut = [[0u8; 4]; 256];
    for (slot, rgb) in lut.iter_mut().zip(palette.as_chunks::<3>().0) {
        *slot = [rgb[0], rgb[1], rgb[2], 0xFF];
    }
    if let Some(t) = transparent {
        lut[t as usize] = [0, 0, 0, 0];
    }
    lut
}

fn composite_gif_frame(
    canvas_w: u32,
    canvas_h: u32,
    frame: &Frame<'_>,
    non_disposed: &mut [u8],
    canvas: &mut [u8],
) -> ImgResult<()> {
    let left = u32::from(frame.left);
    let top = u32::from(frame.top);
    let fw = u32::from(frame.width);
    let fh = u32::from(frame.height);
    if fw == 0
        || fh == 0
        || left.checked_add(fw).is_none_or(|x| x > canvas_w)
        || top.checked_add(fh).is_none_or(|y| y > canvas_h)
    {
        return Err(ImgError::malformed(
            "GIF frame rectangle out of logical screen bounds",
            None,
        ));
    }
    let expected_frame_bytes = (fw as usize) * (fh as usize) * 4;
    if frame.buffer.len() < expected_frame_bytes {
        return Err(ImgError::malformed_bounds(
            "GIF decoded frame shorter than frame bounds",
            None,
            expected_frame_bytes as u64,
            frame.buffer.len() as u64,
        ));
    }

    let cw = canvas_w as usize;
    let dispose = frame.dispose;
    for fy in 0..fh as usize {
        for fx in 0..fw as usize {
            let src_idx = (fy * (fw as usize) + fx) * 4;
            let dst_idx = ((top as usize + fy) * cw + (left as usize + fx)) * 4;
            let mut px = [
                frame.buffer[src_idx],
                frame.buffer[src_idx + 1],
                frame.buffer[src_idx + 2],
                frame.buffer[src_idx + 3],
            ];
            if px[3] == 0 {
                px = [
                    non_disposed[dst_idx],
                    non_disposed[dst_idx + 1],
                    non_disposed[dst_idx + 2],
                    non_disposed[dst_idx + 3],
                ];
            }
            canvas[dst_idx..dst_idx + 4].copy_from_slice(&px);

            match dispose {
                DisposalMethod::Any | DisposalMethod::Keep => {
                    non_disposed[dst_idx..dst_idx + 4].copy_from_slice(&px);
                }
                DisposalMethod::Background => {
                    non_disposed[dst_idx..dst_idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                }
                DisposalMethod::Previous => {}
            }
        }
    }
    Ok(())
}

fn to_rgba8_owned(layout: ChannelLayout, data: &[u8]) -> ImgResult<Vec<u8>> {
    match layout {
        ChannelLayout::Gray => {
            let mut out = Vec::with_capacity(data.len() * 4);
            for &g in data {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            Ok(out)
        }
        ChannelLayout::GrayAlpha => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for px in data.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            Ok(out)
        }
        ChannelLayout::Rgb => {
            let mut out = Vec::with_capacity((data.len() / 3) * 4);
            for px in data.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            Ok(out)
        }
        ChannelLayout::Rgba => Ok(data.to_vec()),
        other => Err(ImgError::unsupported(
            format!("GIF encoder does not support channel layout {other:?}"),
            None,
        )),
    }
}

fn map_gif_decode_error(err: gif::DecodingError, budget: &ResourceBudget) -> ImgError {
    match err {
        gif::DecodingError::Io(io_err) => io_err.into(),
        gif::DecodingError::MemoryLimit | gif::DecodingError::OutOfMemory => {
            ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                budget.max_live_bytes.saturating_add(1),
            )
        }
        gif::DecodingError::Format(fmt_err) => ImgError::malformed(fmt_err.to_string(), None),
        other => ImgError::malformed(other.to_string(), None),
    }
}

fn map_gif_encode_error(err: gif::EncodingError) -> ImgError {
    match err {
        gif::EncodingError::Io(io_err) => io_err.into(),
        other => ImgError::malformed(other.to_string(), None),
    }
}
