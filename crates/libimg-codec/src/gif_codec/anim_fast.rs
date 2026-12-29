//! Non-`wasm32` accelerated GIF sequence decode/encode paths (bit-exact with
//! [`super::decode_gif_sequence`] and [`super::encode_gif_sequence`]).

use super::*;
use crate::sequence::{SequenceBandExecutor, SequenceBandSlot, frame_bytes_equal};

#[inline]
fn composite_row(
    dst: &mut [[u8; 4]],
    src: &[u8],
    lut: &[[u8; 4]; 256],
    transparent: Option<u8>,
    simd_enabled: bool,
) {
    #[cfg(feature = "simd")]
    if simd_enabled {
        libimg_simd::gif_composite_indexed_row(dst, src, lut, transparent);
        return;
    }
    let _ = (transparent, simd_enabled);
    for (d, &idx) in dst.iter_mut().zip(src) {
        let px = lut[usize::from(idx)];
        if px[3] != 0 {
            *d = px;
        }
    }
}

/// Bit-exact accelerated GIF sequence decoder: caches the global palette LUT
/// across frames, performs single-pass compositing for `Any`/`Keep` disposal,
/// bulk-clears `Background` rows, and dispatches `libimg_simd::gif_composite_indexed_row`
/// when `simd_enabled` is `true` and `feature = "simd"` is enabled.
pub(crate) fn decode_gif_sequence_with_simd(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<ImageSequence> {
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
    let mut global_lut = reader
        .global_palette()
        .map(|pal| build_gif_rgba_lut(pal, None));
    let mut local_lut: [[u8; 4]; 256];
    let canvas_w = width as usize;

    while let Some(header) = reader.next_frame_header()? {
        let next_idx = u32::try_from(frames.len() + 1)
            .map_err(|_| ImgError::overflow("gif_frame_idx", Some(frames.len() as u64), None))?;
        budget.check_frames(next_idx)?;
        let needed = (canvas_bytes as u64)
            .checked_mul(u64::from(next_idx).saturating_add(1))
            .ok_or_else(|| ImgError::overflow("gif_sequence_live_bytes", None, None))?;
        budget.check_alloc_bytes(needed)?;

        let mut saved_global: Option<(usize, [u8; 4])> = None;
        let lut: &[[u8; 4]; 256] = if let Some(lpal) = header.local_palette {
            local_lut = build_gif_rgba_lut(lpal, header.transparent);
            &local_lut
        } else if let Some(ref mut glut) = global_lut {
            if let Some(t) = header.transparent {
                let ti = usize::from(t);
                saved_global = Some((ti, glut[ti]));
                glut[ti] = [0, 0, 0, 0];
            }
            glut
        } else {
            return Err(ImgError::malformed(
                "no color table available for current frame",
                None,
            ));
        };

        let frame_px = usize::from(header.width) * usize::from(header.height);
        resize_scratch(&mut indices, frame_px, budget)?;
        reader.read_frame_indices(&mut indices[..frame_px])?;

        let delay_ms = u32::from(header.delay_cs).saturating_mul(10);
        let left = usize::from(header.left);
        let top = usize::from(header.top);
        let fw = usize::from(header.width);
        let fh = usize::from(header.height);
        let row_bytes = fw * 4;
        let idx_slice = &indices[..frame_px];

        let (disposal, canvas) = match header.disposal {
            GifDisposal::Any | GifDisposal::Keep => {
                for_each_frame_row(fh, header.interlaced, |src_y, fy| {
                    let src_row = &idx_slice[src_y * fw..(src_y + 1) * fw];
                    let dst_start = ((top + fy) * canvas_w + left) * 4;
                    let nd_row = non_disposed[dst_start..dst_start + row_bytes]
                        .as_chunks_mut::<4>()
                        .0;
                    composite_row(nd_row, src_row, lut, header.transparent, simd_enabled);
                });
                (FrameDisposal::None, clone_budgeted(&non_disposed, budget)?)
            }
            GifDisposal::Background => {
                let mut canvas = clone_budgeted(&non_disposed, budget)?;
                for_each_frame_row(fh, header.interlaced, |src_y, fy| {
                    let src_row = &idx_slice[src_y * fw..(src_y + 1) * fw];
                    let dst_start = ((top + fy) * canvas_w + left) * 4;
                    let dst_end = dst_start + row_bytes;
                    let can_row = canvas[dst_start..dst_end].as_chunks_mut::<4>().0;
                    composite_row(can_row, src_row, lut, header.transparent, simd_enabled);
                    non_disposed[dst_start..dst_end].fill(0);
                });
                (FrameDisposal::Background, canvas)
            }
            GifDisposal::Previous => {
                let mut canvas = clone_budgeted(&non_disposed, budget)?;
                for_each_frame_row(fh, header.interlaced, |src_y, fy| {
                    let src_row = &idx_slice[src_y * fw..(src_y + 1) * fw];
                    let dst_start = ((top + fy) * canvas_w + left) * 4;
                    let can_row = canvas[dst_start..dst_start + row_bytes]
                        .as_chunks_mut::<4>()
                        .0;
                    composite_row(can_row, src_row, lut, header.transparent, simd_enabled);
                });
                (FrameDisposal::Previous, canvas)
            }
        };

        if let (Some((ti, prev)), Some(glut)) = (saved_global, global_lut.as_mut()) {
            glut[ti] = prev;
        }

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

fn to_rgba8_into<'a>(
    layout: ChannelLayout,
    data: &'a [u8],
    scratch: &'a mut Vec<u8>,
) -> ImgResult<&'a [u8]> {
    if layout == ChannelLayout::Rgba {
        return Ok(data);
    }
    let pixels = match layout {
        ChannelLayout::Gray => data.len(),
        ChannelLayout::GrayAlpha => data.len() / 2,
        ChannelLayout::Rgb => data.len() / 3,
        other => {
            return Err(ImgError::unsupported(
                format!("GIF encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    };
    let len = pixels
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("gif_encode_rgba_bytes", None, None))?;
    scratch.clear();
    if len > scratch.capacity() {
        scratch
            .try_reserve_exact(len)
            .map_err(|_| ImgError::overflow("gif_encode_rgba_alloc", Some(len as u64), None))?;
    }
    match layout {
        ChannelLayout::Gray => {
            for &g in data {
                scratch.extend_from_slice(&[g, g, g, 255]);
            }
        }
        ChannelLayout::GrayAlpha => {
            for px in data.as_chunks::<2>().0 {
                scratch.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        ChannelLayout::Rgb => {
            for px in data.as_chunks::<3>().0 {
                scratch.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        other => {
            return Err(ImgError::unsupported(
                format!("GIF encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    }
    Ok(scratch.as_slice())
}

#[inline]
fn gif_frame_meta(input: &ImageFrame) -> (u16, u16, u16, u16, u16, GifDisposal) {
    let spec = &input.image.spec;
    let delay_cs = u16::try_from(input.delay_ms.saturating_add(5) / 10).unwrap_or(u16::MAX);
    let disposal = match input.disposal {
        FrameDisposal::None => GifDisposal::Keep,
        FrameDisposal::Background => GifDisposal::Background,
        FrameDisposal::Previous => GifDisposal::Previous,
    };
    (
        input.x_offset as u16,
        input.y_offset as u16,
        spec.width as u16,
        spec.height as u16,
        delay_cs,
        disposal,
    )
}

#[inline]
fn gif_frames_identical(a: &ImageFrame, b: &ImageFrame, simd_enabled: bool) -> bool {
    a.image.spec.format.layout == b.image.spec.format.layout
        && gif_frame_meta(a) == gif_frame_meta(b)
        && frame_bytes_equal(&a.image.data, &b.image.data, simd_enabled)
}

/// Bit-exact accelerated GIF sequence encoder: reuses a single RGBA conversion
/// scratch buffer, deduplicates identical consecutive frames, and optionally
/// encodes independent unique frames in parallel under split `max_live_bytes`.
pub(crate) fn encode_gif_sequence_with_bands(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &SequenceBandExecutor<'_>)>,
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

    let mut max_rgba_bytes = 0u64;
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
        max_rgba_bytes = max_rgba_bytes.max(rgba_bytes);
    }

    if let Some((max_workers, exec)) = parallel
        && sequence.frames.len() >= 2
        && max_workers >= 2
    {
        let n = sequence.frames.len();
        let mut unique_indices = Vec::with_capacity(n);
        let mut frame_to_unique = Vec::with_capacity(n);
        for (i, input) in sequence.frames.iter().enumerate() {
            if i > 0 && gif_frames_identical(&sequence.frames[i - 1], input, simd_enabled) {
                frame_to_unique.push(unique_indices.len() - 1);
            } else {
                frame_to_unique.push(unique_indices.len());
                unique_indices.push(i);
            }
        }
        let u = unique_indices.len();
        let per_limit = (budget.max_live_bytes / 2) / (u.max(1) as u64);
        if u >= 2 && per_limit >= max_rgba_bytes.saturating_add(65_536) {
            let mut slots: Vec<SequenceBandSlot> = (0..u).map(|_| Default::default()).collect();
            {
                let mut bands: Vec<&mut [SequenceBandSlot]> = slots.chunks_mut(1).collect();
                let task = |idx: usize, band: &mut [SequenceBandSlot]| -> ImgResult<()> {
                    let slot = &mut band[0];
                    let input = &sequence.frames[unique_indices[idx]];
                    let (left, top, width, height, delay_cs, disposal) = gif_frame_meta(input);
                    let mut scratch = Vec::new();
                    let rgba8 = to_rgba8_into(
                        input.image.spec.format.layout,
                        &input.image.data,
                        &mut scratch,
                    )?;
                    match GifWriter::encode_frame_standalone(
                        &EncodedGifFrame {
                            left,
                            top,
                            width,
                            height,
                            delay_cs,
                            disposal,
                            rgba8,
                        },
                        Some(per_limit),
                    ) {
                        Ok(bytes) => {
                            slot.bytes = bytes;
                            Ok(())
                        }
                        Err(ImgError::BudgetExceeded { .. }) => {
                            slot.budget_hit = true;
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                };
                exec(&mut bands, &task)?;
            }
            if !slots.iter().any(|s| s.budget_hit) {
                let mut writer = GifWriter::new(w16, h16, repeat, Some(budget))?;
                for &uidx in &frame_to_unique {
                    writer.append_raw(&slots[uidx].bytes)?;
                }
                return writer.finish();
            }
        }
    }

    let mut writer = GifWriter::new(w16, h16, repeat, Some(budget))?;
    let mut scratch = Vec::new();
    let mut prev_range: Option<(usize, usize)> = None;
    for (i, input) in sequence.frames.iter().enumerate() {
        if let Some((start, end)) = prev_range
            && gif_frames_identical(&sequence.frames[i - 1], input, simd_enabled)
        {
            let new_start = writer.byte_len();
            writer.repeat_range(start, end)?;
            prev_range = Some((new_start, writer.byte_len()));
            continue;
        }
        let (left, top, width, height, delay_cs, disposal) = gif_frame_meta(input);
        let rgba8 = to_rgba8_into(
            input.image.spec.format.layout,
            &input.image.data,
            &mut scratch,
        )?;
        let start = writer.byte_len();
        writer.write_frame(&EncodedGifFrame {
            left,
            top,
            width,
            height,
            delay_cs,
            disposal,
            rgba8,
        })?;
        prev_range = Some((start, writer.byte_len()));
    }
    writer.finish()
}
