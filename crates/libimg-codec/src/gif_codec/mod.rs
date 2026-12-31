//! Clean-room GIF87a / GIF89a decoder and encoder (`#![forbid(unsafe_code)]`).

mod decode;
mod encode;

use std::borrow::Cow;

use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use self::decode::{GifFrameHeader, GifReader, GifRepeat, INTERLACE_PASSES};
use self::encode::{EncodedGifFrame, GifWriter};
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
    // zero-initialized logical screen canvas, avoiding an intermediate RGBA frame buffer, a
    // second de-interlace buffer, and a throwaway `non_disposed` canvas.
    let mut reader = GifReader::new(src, budget)?;
    let width = u32::from(reader.width());
    let height = u32::from(reader.height());
    budget.check_dimensions(width, height)?;

    let mut spec = ImageSpec::new(width, height, PixelFormat::RGBA8)?;
    spec.frame_count = report.frames.max(1);
    spec.color.alpha = AlphaMode::Straight;
    budget.check_spec(&spec)?;

    let canvas_bytes = spec.buffer_bytes()?;
    budget.check_alloc_bytes(canvas_bytes as u64)?;

    let header = reader
        .next_frame_header()?
        .ok_or_else(|| ImgError::malformed("GIF stream contains no image frames", None))?;
    let lut = resolve_frame_lut(&header, reader.global_palette())?;

    let fw = usize::from(header.width);
    let fh = usize::from(header.height);
    let frame_px = fw * fh;
    let mut indices = alloc_zeroed(frame_px, budget)?;
    reader.read_frame_indices(&mut indices)?;

    let mut canvas = alloc_zeroed(canvas_bytes, budget)?;
    if !header.interlaced
        && header.left == 0
        && header.top == 0
        && u32::from(header.width) == width
        && u32::from(header.height) == height
    {
        for (dst, &idx) in canvas.as_chunks_mut::<4>().0.iter_mut().zip(&indices) {
            *dst = lut[usize::from(idx)];
        }
    } else {
        let cw = width as usize;
        let left = usize::from(header.left);
        let top = usize::from(header.top);
        let row_bytes = fw * 4;
        for_each_frame_row(fh, header.interlaced, |src_y, fy| {
            let src_row = &indices[src_y * fw..(src_y + 1) * fw];
            let dst_start = ((top + fy) * cw + left) * 4;
            let dst_row = canvas[dst_start..dst_start + row_bytes]
                .as_chunks_mut::<4>()
                .0;
            for (dst, &idx) in dst_row.iter_mut().zip(src_row) {
                *dst = lut[usize::from(idx)];
            }
        });
    }

    let capabilities = gif_capabilities(canvas_bytes);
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

    let mut reader = GifReader::new(src, budget)?;
    let width = u32::from(reader.width());
    let height = u32::from(reader.height());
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

    let capabilities = gif_capabilities(canvas_bytes);
    let mut non_disposed = alloc_zeroed(canvas_bytes, budget)?;
    let mut indices = Vec::new();
    let mut frames = Vec::with_capacity(frame_count as usize);

    while let Some(header) = reader.next_frame_header()? {
        let next_idx = u32::try_from(frames.len() + 1)
            .map_err(|_| ImgError::overflow("gif_frame_idx", Some(frames.len() as u64), None))?;
        budget.check_frames(next_idx)?;
        let needed = (canvas_bytes as u64)
            .checked_mul(u64::from(next_idx))
            .ok_or_else(|| ImgError::overflow("gif_all_frames_bytes", None, None))?;
        budget.check_alloc_bytes(needed)?;

        let lut = resolve_frame_lut(&header, reader.global_palette())?;
        let frame_px = usize::from(header.width) * usize::from(header.height);
        resize_scratch(&mut indices, frame_px, budget)?;
        reader.read_frame_indices(&mut indices[..frame_px])?;

        let mut canvas = clone_budgeted(&non_disposed, budget)?;
        composite_indexed_frame(
            width as usize,
            &header,
            &indices[..frame_px],
            &lut,
            &mut non_disposed,
            &mut canvas,
        );
        let image = DecodedImage::new(base_spec.clone(), capabilities, canvas)?;
        frames.push(GifDecodedFrame {
            image,
            delay_cs: header.delay_cs,
            disposal: header.disposal,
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

    let rgba = to_rgba8(spec.format.layout, data)?;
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

    let repeat = repeat_forever.then_some(GifRepeat::Infinite);
    let mut writer = GifWriter::new(width, height, repeat, None)?;
    for input in frames {
        if input.rgba8.len() != expected {
            return Err(ImgError::malformed_bounds(
                "GIF frame RGBA8 buffer length mismatch",
                None,
                expected as u64,
                input.rgba8.len() as u64,
            ));
        }
        writer.write_frame(&EncodedGifFrame {
            left: 0,
            top: 0,
            width,
            height,
            delay_cs: input.delay_cs,
            disposal: input.disposal,
            rgba8: input.rgba8,
        })?;
    }
    writer.finish()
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

    let mut reader = GifReader::new(src, budget)?;
    let width = u32::from(reader.width());
    let height = u32::from(reader.height());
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

    let capabilities = gif_capabilities(canvas_bytes);
    let mut non_disposed = alloc_zeroed(canvas_bytes, budget)?;
    let mut indices = Vec::new();
    let mut frames = Vec::with_capacity(frame_count as usize);

    while let Some(header) = reader.next_frame_header()? {
        let next_idx = u32::try_from(frames.len() + 1)
            .map_err(|_| ImgError::overflow("gif_frame_idx", Some(frames.len() as u64), None))?;
        budget.check_frames(next_idx)?;
        let needed = (canvas_bytes as u64)
            .checked_mul(u64::from(next_idx).saturating_add(1))
            .ok_or_else(|| ImgError::overflow("gif_sequence_live_bytes", None, None))?;
        budget.check_alloc_bytes(needed)?;

        let lut = resolve_frame_lut(&header, reader.global_palette())?;
        let frame_px = usize::from(header.width) * usize::from(header.height);
        resize_scratch(&mut indices, frame_px, budget)?;
        reader.read_frame_indices(&mut indices[..frame_px])?;

        let delay_ms = u32::from(header.delay_cs).saturating_mul(10);
        let disposal = match header.disposal {
            GifDisposal::Any | GifDisposal::Keep => FrameDisposal::None,
            GifDisposal::Background => FrameDisposal::Background,
            GifDisposal::Previous => FrameDisposal::Previous,
        };
        let mut canvas = clone_budgeted(&non_disposed, budget)?;
        composite_indexed_frame(
            width as usize,
            &header,
            &indices[..frame_px],
            &lut,
            &mut non_disposed,
            &mut canvas,
        );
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

    let loop_count = match reader.repeat() {
        GifRepeat::Infinite => LoopCount::Infinite,
        GifRepeat::Finite(n) => LoopCount::Finite(u32::from(n) + 1),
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
        LoopCount::Infinite => Some(GifRepeat::Infinite),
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
            Some(GifRepeat::Finite(extra))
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

    let mut writer = GifWriter::new(w16, h16, repeat, Some(budget))?;
    for input in &sequence.frames {
        let spec = &input.image.spec;
        let rgba = to_rgba8(spec.format.layout, &input.image.data)?;
        let delay_cs = u16::try_from(input.delay_ms.saturating_add(5) / 10).unwrap_or(u16::MAX);
        let disposal = match input.disposal {
            FrameDisposal::None => GifDisposal::Keep,
            FrameDisposal::Background => GifDisposal::Background,
            FrameDisposal::Previous => GifDisposal::Previous,
        };
        writer.write_frame(&EncodedGifFrame {
            left: input.x_offset as u16,
            top: input.y_offset as u16,
            width: spec.width as u16,
            height: spec.height as u16,
            delay_cs,
            disposal,
            rgba8: &rgba,
        })?;
    }
    writer.finish()
}

#[inline]
fn gif_capabilities(canvas_bytes: usize) -> DecodeCapabilities {
    DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: 8,
        min_working_set_bytes: canvas_bytes as u64,
        ..DecodeCapabilities::default()
    }
}

fn alloc_zeroed(len: usize, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let mut buf = Vec::new();
    if buf.try_reserve_exact(len).is_err() {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            len as u64,
        ));
    }
    buf.resize(len, 0);
    Ok(buf)
}

fn resize_scratch(buf: &mut Vec<u8>, len: usize, budget: &ResourceBudget) -> ImgResult<()> {
    if len > buf.len() {
        let extra = len - buf.len();
        if len > buf.capacity() && buf.try_reserve_exact(extra).is_err() {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                len as u64,
            ));
        }
        buf.resize(len, 0);
    }
    Ok(())
}

fn clone_budgeted(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let mut buf = Vec::new();
    if buf.try_reserve_exact(src.len()).is_err() {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            src.len() as u64,
        ));
    }
    buf.extend_from_slice(src);
    Ok(buf)
}

#[inline]
fn resolve_frame_lut(
    header: &GifFrameHeader<'_>,
    global_palette: Option<&[u8]>,
) -> ImgResult<[[u8; 4]; 256]> {
    let pal = header
        .local_palette
        .or(global_palette)
        .ok_or_else(|| ImgError::malformed("no color table available for current frame", None))?;
    Ok(build_gif_rgba_lut(pal, header.transparent))
}

/// Build a 256-entry RGBA8 lookup table for GIF compositing.
///
/// Out-of-palette indices and the optional transparent index both map to `[0, 0, 0, 0]`,
/// leaving the underlying `non_disposed` canvas pixel visible (or transparent black on frame 0).
#[inline]
fn build_gif_rgba_lut(palette: &[u8], transparent: Option<u8>) -> [[u8; 4]; 256] {
    let mut lut = [[0u8; 4]; 256];
    for (slot, rgb) in lut.iter_mut().zip(palette.as_chunks::<3>().0) {
        *slot = [rgb[0], rgb[1], rgb[2], 0xFF];
    }
    if let Some(t) = transparent {
        lut[usize::from(t)] = [0, 0, 0, 0];
    }
    lut
}

#[inline]
fn for_each_frame_row(height: usize, interlaced: bool, mut visit: impl FnMut(usize, usize)) {
    if !interlaced {
        for y in 0..height {
            visit(y, y);
        }
        return;
    }
    let mut src_y = 0usize;
    for (start, step) in INTERLACE_PASSES {
        let mut fy = start;
        while fy < height {
            visit(src_y, fy);
            src_y += 1;
            fy += step;
        }
    }
}

fn composite_indexed_frame(
    canvas_w: usize,
    header: &GifFrameHeader<'_>,
    indices: &[u8],
    lut: &[[u8; 4]; 256],
    non_disposed: &mut [u8],
    canvas: &mut [u8],
) {
    let left = usize::from(header.left);
    let top = usize::from(header.top);
    let fw = usize::from(header.width);
    let fh = usize::from(header.height);
    let row_bytes = fw * 4;
    let disposal = header.disposal;

    for_each_frame_row(fh, header.interlaced, |src_y, fy| {
        let src_row = &indices[src_y * fw..(src_y + 1) * fw];
        let dst_start = ((top + fy) * canvas_w + left) * 4;
        let dst_end = dst_start + row_bytes;
        let can_row = canvas[dst_start..dst_end].as_chunks_mut::<4>().0;
        let nd_row = non_disposed[dst_start..dst_end].as_chunks_mut::<4>().0;

        match disposal {
            GifDisposal::Any | GifDisposal::Keep => {
                for ((c, nd), &idx) in can_row.iter_mut().zip(nd_row.iter_mut()).zip(src_row) {
                    let px = lut[usize::from(idx)];
                    if px[3] != 0 {
                        *c = px;
                        *nd = px;
                    }
                }
            }
            GifDisposal::Background => {
                for ((c, nd), &idx) in can_row.iter_mut().zip(nd_row.iter_mut()).zip(src_row) {
                    let px = lut[usize::from(idx)];
                    if px[3] != 0 {
                        *c = px;
                    }
                    *nd = [0, 0, 0, 0];
                }
            }
            GifDisposal::Previous => {
                for (c, &idx) in can_row.iter_mut().zip(src_row) {
                    let px = lut[usize::from(idx)];
                    if px[3] != 0 {
                        *c = px;
                    }
                }
            }
        }
    });
}

fn to_rgba8(layout: ChannelLayout, data: &[u8]) -> ImgResult<Cow<'_, [u8]>> {
    let alloc_rgba = |pixels: usize| -> ImgResult<Vec<u8>> {
        let len = pixels
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("gif_encode_rgba_bytes", None, None))?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| ImgError::overflow("gif_encode_rgba_alloc", Some(len as u64), None))?;
        Ok(out)
    };
    match layout {
        ChannelLayout::Gray => {
            let mut out = alloc_rgba(data.len())?;
            for &g in data {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            Ok(Cow::Owned(out))
        }
        ChannelLayout::GrayAlpha => {
            let mut out = alloc_rgba(data.len() / 2)?;
            for px in data.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            Ok(Cow::Owned(out))
        }
        ChannelLayout::Rgb => {
            let mut out = alloc_rgba(data.len() / 3)?;
            for px in data.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            Ok(Cow::Owned(out))
        }
        ChannelLayout::Rgba => Ok(Cow::Borrowed(data)),
        other => Err(ImgError::unsupported(
            format!("GIF encoder does not support channel layout {other:?}"),
            None,
        )),
    }
}

// Appended at EOF so `wasm32` panic-location line numbers remain byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
mod anim_fast;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use anim_fast::{decode_gif_sequence_with_simd, encode_gif_sequence_with_bands};

#[cfg(test)]
mod tests;
