//! Non-`wasm32` accelerated WebP sequence decode/encode and multi-partition VP8
//! parallel decode entry points (bit-exact with [`super::decode_webp`],
//! [`super::decode_webp_sequence_with_simd`], and [`super::encode_webp_frames_with_budget`]).

use super::*;
use crate::sequence::{
    SequenceBandExecutor, SequenceBandSlot, frame_bytes_equal, validate_encode_sequence,
};
use vp8::{WebpBandExecutor, decode_vp8_into_with_bands};

/// Decode a WebP image like [`super::decode_webp`], forwarding `simd_enabled`
/// and dispatching multi-partition RFC 6386 §9.5 VP8 keyframes (`2`, `4`, or
/// `8` token partitions) through `parallel` via a deadlock-free wavefront.
///
/// Output is SHA-256 bit-exact with [`super::decode_webp`]. Falls back cleanly
/// to the streaming sequential decoder for single-partition VP8, `VP8L`, small
/// frames, or tight [`ResourceBudget`]s.
pub fn decode_webp_with_bands(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &WebpBandExecutor<'_>)>,
) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != ContainerKind::Webp {
        return Err(ImgError::malformed(
            format!("expected WebP container, got {:?}", report.container),
            Some(0),
        ));
    }
    let Some(par) = parallel else {
        return decode_webp_preflighted(src, budget, &report, simd_enabled);
    };
    let parsed = parse_container(src, budget)?;
    if let ContainerBody::Still {
        alph,
        image: FrameBitstream::Vp8 { payload, offset },
    } = parsed.body
    {
        let mut live = LiveBudget::with_simd(budget, simd_enabled);
        let spec = build_spec(&parsed, budget, &mut live)?;
        let out_bytes = spec.buffer_bytes()?;
        let dims = (parsed.width, parsed.height);
        let mut buf = live.alloc_filled(out_bytes, 0u8)?;
        let mode = if parsed.has_alpha {
            if let Some(ac) = alph {
                decode_alph_into_rgba(ac, dims, &mut buf, &mut live)?;
                Vp8Output::Rgba8PreserveAlpha
            } else {
                Vp8Output::Rgba8Opaque
            }
        } else {
            Vp8Output::Rgb8
        };
        decode_vp8_into_with_bands(payload, offset, dims, mode, &mut buf, &mut live, Some(par))?;
        return DecodedImage::new(spec, webp_capabilities(out_bytes as u64), buf);
    }
    match &parsed.body {
        ContainerBody::Still { alph, image } => {
            decode_still(&parsed, *alph, *image, budget, simd_enabled)
        }
        ContainerBody::Animated {
            bg_rgba, frames, ..
        } => {
            let mut live = LiveBudget::with_simd(budget, simd_enabled);
            let spec = build_spec(&parsed, budget, &mut live)?;
            let out_bytes = spec.buffer_bytes_u64()?;
            let canvas_bytes = rgba_canvas_bytes(parsed.width, parsed.height)?;
            let mut canvas = live.alloc_filled(canvas_bytes, 0u8)?;
            if *bg_rgba != [0, 0, 0, 0] {
                canvas.as_chunks_mut::<4>().0.fill(*bg_rgba);
            }
            let f0 = &frames[0];
            if is_full_overwrite(f0, (parsed.width, parsed.height))
                && let FrameBitstream::Vp8 { payload, offset } = f0.image
            {
                let mode = if let Some(ac) = f0.alph {
                    decode_alph_into_rgba(ac, (f0.width, f0.height), &mut canvas, &mut live)?;
                    Vp8Output::Rgba8PreserveAlpha
                } else {
                    Vp8Output::Rgba8Opaque
                };
                decode_vp8_into_with_bands(
                    payload,
                    offset,
                    (f0.width, f0.height),
                    mode,
                    &mut canvas,
                    &mut live,
                    Some(par),
                )?;
            } else {
                render_anmf_frame(f0, (parsed.width, parsed.height), &mut canvas, &mut live)?;
            }
            if !parsed.has_alpha {
                compact_rgba_to_rgb(&mut canvas, simd_enabled);
            }
            DecodedImage::new(spec, webp_capabilities(out_bytes), canvas)
        }
    }
}

#[inline]
fn is_full_overwrite(frame: &AnmfFrame<'_>, canvas_dims: (u32, u32)) -> bool {
    frame.x == 0
        && frame.y == 0
        && frame.width == canvas_dims.0
        && frame.height == canvas_dims.1
        && frame.blend == FrameBlend::Source
}

#[inline]
fn composite_sub_rgba(
    frame: &AnmfFrame<'_>,
    canvas_w: usize,
    sub: &[u8],
    canvas: &mut [u8],
    simd_enabled: bool,
) {
    let fw = frame.width as usize;
    let fh = frame.height as usize;
    let fx = frame.x as usize;
    let fy = frame.y as usize;
    let dst_px = canvas.as_chunks_mut::<4>().0;
    let src_px = sub.as_chunks::<4>().0;
    for r in 0..fh {
        let d_row = &mut dst_px[(fy + r) * canvas_w + fx..(fy + r) * canvas_w + fx + fw];
        let s_row = &src_px[r * fw..(r + 1) * fw];
        if frame.blend == FrameBlend::Source {
            d_row.copy_from_slice(s_row);
        } else {
            #[cfg(feature = "simd")]
            if simd_enabled {
                libimg_simd::rgba_blend_over_u8(d_row, s_row);
                continue;
            }
            let _ = simd_enabled;
            for (d, &s) in d_row.iter_mut().zip(s_row) {
                blend_over_rgba(d, s);
            }
        }
    }
}

#[inline]
fn snapshot_canvas(
    canvas: &[u8],
    out_bytes: usize,
    has_alpha: bool,
    simd_enabled: bool,
    live: &mut LiveBudget<'_>,
) -> ImgResult<Vec<u8>> {
    if has_alpha {
        let mut copy = live.alloc_cap::<u8>(out_bytes)?;
        copy.extend_from_slice(canvas);
        return Ok(copy);
    }
    #[cfg(feature = "simd")]
    if simd_enabled {
        let mut copy = live.alloc_filled(out_bytes, 0u8)?;
        libimg_simd::rgba_to_rgb_copy(canvas.as_chunks::<4>().0, &mut copy);
        return Ok(copy);
    }
    let _ = simd_enabled;
    let mut copy = live.alloc_cap::<u8>(out_bytes)?;
    for px in canvas.as_chunks::<4>().0 {
        copy.extend_from_slice(&px[..3]);
    }
    Ok(copy)
}

/// Bit-exact accelerated animated WebP sequence decoder: reuses a single
/// sub-frame RGBA scratch buffer, skips redundant `Background` clears before a
/// full-canvas `Source` overwrite, dispatches SIMD Porter-Duff `Over` blending
/// and RGBA->RGB snapshots, and optionally decodes `ANMF` payloads in bounded
/// parallel batches under `budget`.
pub(crate) fn decode_webp_sequence_with_bands(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &SequenceBandExecutor<'_>)>,
) -> ImgResult<ImageSequence> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != ContainerKind::Webp {
        return Err(ImgError::malformed(
            format!("expected WebP container, got {:?}", report.container),
            Some(0),
        ));
    }

    let parsed = parse_container(src, budget)?;
    let (bg_rgba, loop_count, anmf_frames) = match &parsed.body {
        ContainerBody::Still { alph, image } => {
            let img = decode_still(&parsed, *alph, *image, budget, simd_enabled)?;
            return Ok(ImageSequence::from_frames(vec![ImageFrame::new(img)])?
                .with_loop_count(LoopCount::ONCE));
        }
        ContainerBody::Animated {
            bg_rgba,
            loop_count,
            frames,
        } => (*bg_rgba, *loop_count, frames.as_slice()),
    };

    let mut live = LiveBudget::with_simd(budget, simd_enabled);
    let spec = build_spec(&parsed, budget, &mut live)?;
    let out_bytes = spec.buffer_bytes()?;
    let canvas_bytes = rgba_canvas_bytes(parsed.width, parsed.height)?;
    let frame_count = anmf_frames.len();
    let total_frames_bytes = (out_bytes as u64)
        .checked_mul((frame_count - 1) as u64)
        .and_then(|v| v.checked_add(canvas_bytes as u64))
        .and_then(|v| v.checked_add(live.mark()))
        .ok_or_else(|| {
            ImgError::overflow(
                "webp_all_frames_bytes",
                Some(out_bytes as u64),
                Some(frame_count as u64),
            )
        })?;
    budget.check_alloc_bytes(total_frames_bytes)?;

    let capabilities = webp_capabilities(spec.buffer_bytes_u64()?);
    let mut canvas = live.alloc_filled(canvas_bytes, 0u8)?;
    let canvas_dims = (parsed.width, parsed.height);
    if bg_rgba != [0, 0, 0, 0] && !is_full_overwrite(&anmf_frames[0], canvas_dims) {
        canvas.as_chunks_mut::<4>().0.fill(bg_rgba);
    }
    let mut frames = live.alloc_cap::<ImageFrame>(frame_count)?;
    let mut sub_scratch: Vec<u8> = Vec::new();
    let mut scratch_charged = 0u64;

    let mut idx = 0usize;
    let mut allow_parallel = true;
    while idx < frame_count {
        // Attempt bounded parallel batch decode of independent ANMF payloads.
        if allow_parallel
            && let Some((max_workers, exec)) = parallel
            && max_workers >= 2
            && frame_count - idx >= 2
        {
            if scratch_charged > 0 {
                sub_scratch = Vec::new();
                live.release(scratch_charged);
                scratch_charged = 0;
            }
            let batch = max_workers.min(frame_count - idx);
            let mut max_sub = 0u64;
            for af in &anmf_frames[idx..idx + batch] {
                let sb = u64::from(af.width)
                    .checked_mul(u64::from(af.height))
                    .and_then(|p| p.checked_mul(4))
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "webp_anmf_bytes",
                            Some(u64::from(af.width)),
                            Some(u64::from(af.height)),
                        )
                    })?;
                max_sub = max_sub.max(sb);
            }
            let cap_limit = budget.max_live_bytes.min(budget.max_total_bytes);
            let rem = cap_limit.saturating_sub(live.mark());
            let batch_out = (out_bytes as u64).saturating_mul(batch as u64);
            let per_worker = rem.saturating_sub(batch_out) / (batch as u64);
            if per_worker >= max_sub.saturating_add(65_536) {
                let mut wbudget = budget.clone();
                wbudget.max_live_bytes = per_worker;
                wbudget.max_total_bytes = per_worker;
                let mut slots: Vec<SequenceBandSlot> =
                    (0..batch).map(|_| Default::default()).collect();
                {
                    let mut bands: Vec<&mut [SequenceBandSlot]> = slots.chunks_mut(1).collect();
                    let slice = &anmf_frames[idx..idx + batch];
                    let task = |bi: usize, band: &mut [SequenceBandSlot]| -> ImgResult<()> {
                        let slot = &mut band[0];
                        let af = &slice[bi];
                        let sub_bytes = (af.width as usize) * (af.height as usize) * 4;
                        let mut wlive = LiveBudget::with_simd(&wbudget, simd_enabled);
                        let res = (|| -> ImgResult<Vec<u8>> {
                            let mut buf = wlive.alloc_filled(sub_bytes, 0u8)?;
                            decode_frame_into_rgba(
                                af.alph,
                                af.image,
                                (af.width, af.height),
                                &mut buf,
                                &mut wlive,
                            )?;
                            Ok(buf)
                        })();
                        match res {
                            Ok(buf) => {
                                slot.bytes = buf;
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
                    for (bi, mut slot) in slots.into_iter().enumerate() {
                        let fi = idx + bi;
                        let af = &anmf_frames[fi];
                        let is_last = fi + 1 == frame_count;
                        let next_full =
                            !is_last && is_full_overwrite(&anmf_frames[fi + 1], canvas_dims);
                        let sub = std::mem::take(&mut slot.bytes);
                        let frame_buf = if is_full_overwrite(af, canvas_dims) {
                            if is_last {
                                drop(std::mem::take(&mut canvas));
                                let mut buf = sub;
                                if !parsed.has_alpha {
                                    compact_rgba_to_rgb(&mut buf, simd_enabled);
                                }
                                buf
                            } else if next_full && parsed.has_alpha {
                                live.reserve(out_bytes as u64)?;
                                sub
                            } else {
                                canvas = sub;
                                let copy = snapshot_canvas(
                                    &canvas,
                                    out_bytes,
                                    parsed.has_alpha,
                                    simd_enabled,
                                    &mut live,
                                )?;
                                if af.disposal == FrameDisposal::Background && !next_full {
                                    fill_rect_rgba(
                                        &mut canvas,
                                        parsed.width as usize,
                                        (af.x, af.y, af.width, af.height),
                                        bg_rgba,
                                    );
                                }
                                copy
                            }
                        } else {
                            composite_sub_rgba(
                                af,
                                parsed.width as usize,
                                &sub,
                                &mut canvas,
                                simd_enabled,
                            );
                            drop(sub);
                            if is_last {
                                let mut buf = std::mem::take(&mut canvas);
                                if !parsed.has_alpha {
                                    compact_rgba_to_rgb(&mut buf, simd_enabled);
                                }
                                buf
                            } else {
                                let copy = snapshot_canvas(
                                    &canvas,
                                    out_bytes,
                                    parsed.has_alpha,
                                    simd_enabled,
                                    &mut live,
                                )?;
                                if af.disposal == FrameDisposal::Background && !next_full {
                                    fill_rect_rgba(
                                        &mut canvas,
                                        parsed.width as usize,
                                        (af.x, af.y, af.width, af.height),
                                        bg_rgba,
                                    );
                                }
                                copy
                            }
                        };
                        let image = DecodedImage::new(spec.clone(), capabilities, frame_buf)?;
                        frames.push(ImageFrame {
                            image,
                            delay_ms: af.delay_ms,
                            disposal: af.disposal,
                            blend: af.blend,
                            x_offset: 0,
                            y_offset: 0,
                        });
                    }
                    idx += batch;
                    continue;
                }
                allow_parallel = false;
            }
        }

        // Sequential frame decode with reusable sub-frame scratch buffer.
        let af = &anmf_frames[idx];
        let is_last = idx + 1 == frame_count;
        let next_full = !is_last && is_full_overwrite(&anmf_frames[idx + 1], canvas_dims);
        if is_full_overwrite(af, canvas_dims) {
            if scratch_charged > 0 && !live.can_reserve(canvas_bytes as u64) {
                sub_scratch = Vec::new();
                live.release(scratch_charged);
                scratch_charged = 0;
            }
            let mark = live.mark();
            let res = decode_frame_into_rgba(
                af.alph,
                af.image,
                (af.width, af.height),
                &mut canvas,
                &mut live,
            );
            live.restore(mark);
            if should_retry_after_scratch_shrink(&res) && scratch_charged > 0 {
                sub_scratch = Vec::new();
                live.release(scratch_charged);
                scratch_charged = 0;
                let retry_mark = live.mark();
                let retry = decode_frame_into_rgba(
                    af.alph,
                    af.image,
                    (af.width, af.height),
                    &mut canvas,
                    &mut live,
                );
                live.restore(retry_mark);
                retry?;
            } else {
                res?;
            }
        } else {
            let fw = af.width as usize;
            let fh = af.height as usize;
            let sub_bytes = fw
                .checked_mul(fh)
                .and_then(|p| p.checked_mul(4))
                .ok_or_else(|| {
                    ImgError::overflow("webp_anmf_bytes", Some(fw as u64), Some(fh as u64))
                })?;
            if sub_scratch.len() < sub_bytes {
                if scratch_charged > 0 {
                    drop(sub_scratch);
                    live.release(scratch_charged);
                }
                sub_scratch = live.alloc_filled(sub_bytes, 0u8)?;
                scratch_charged = sub_bytes as u64;
            } else {
                sub_scratch[..sub_bytes].fill(0);
            }
            let mark = live.mark();
            let res = decode_frame_into_rgba(
                af.alph,
                af.image,
                (af.width, af.height),
                &mut sub_scratch[..sub_bytes],
                &mut live,
            );
            live.restore(mark);
            if should_retry_after_scratch_shrink(&res) && scratch_charged > sub_bytes as u64 {
                drop(sub_scratch);
                live.release(scratch_charged);
                sub_scratch = live.alloc_filled(sub_bytes, 0u8)?;
                scratch_charged = sub_bytes as u64;
                let retry_mark = live.mark();
                let retry = decode_frame_into_rgba(
                    af.alph,
                    af.image,
                    (af.width, af.height),
                    &mut sub_scratch[..sub_bytes],
                    &mut live,
                );
                live.restore(retry_mark);
                retry?;
            } else {
                res?;
            }
            composite_sub_rgba(
                af,
                parsed.width as usize,
                &sub_scratch[..sub_bytes],
                &mut canvas,
                simd_enabled,
            );
        }

        let frame_buf = if is_last {
            if scratch_charged > 0 {
                sub_scratch = Vec::new();
                live.release(scratch_charged);
                scratch_charged = 0;
            }
            let mut buf = std::mem::take(&mut canvas);
            if !parsed.has_alpha {
                compact_rgba_to_rgb(&mut buf, simd_enabled);
            }
            buf
        } else {
            if scratch_charged > 0 && !live.can_reserve(out_bytes as u64) {
                sub_scratch = Vec::new();
                live.release(scratch_charged);
                scratch_charged = 0;
            }
            let copy = snapshot_canvas(
                &canvas,
                out_bytes,
                parsed.has_alpha,
                simd_enabled,
                &mut live,
            )?;
            if af.disposal == FrameDisposal::Background && !next_full {
                fill_rect_rgba(
                    &mut canvas,
                    parsed.width as usize,
                    (af.x, af.y, af.width, af.height),
                    bg_rgba,
                );
            }
            copy
        };
        let image = DecodedImage::new(spec.clone(), capabilities, frame_buf)?;
        frames.push(ImageFrame {
            image,
            delay_ms: af.delay_ms,
            disposal: af.disposal,
            blend: af.blend,
            x_offset: 0,
            y_offset: 0,
        });
        idx += 1;
    }

    Ok(ImageSequence::new(parsed.width, parsed.height, frames)?.with_loop_count(loop_count))
}

#[inline]
fn row_diff_bounds(a: &[[u8; 4]], b: &[[u8; 4]], simd_enabled: bool) -> Option<(usize, usize)> {
    #[cfg(feature = "simd")]
    if simd_enabled {
        return libimg_simd::rgba_diff_bounds_u8(a, b);
    }
    let _ = simd_enabled;
    let n = a.len().min(b.len());
    let first = (0..n).find(|&i| a[i] != b[i])?;
    let last = (first..n).rfind(|&i| a[i] != b[i]).unwrap_or(first);
    Some((first, last + 1))
}

/// Compute the even-offset-aligned RFC 9649 `ANMF` dirty bounding box
/// `(x, y, w, h)` between two equal-size `RGBA8` frames (`(0, 0, 1, 1)` when
/// identical).
fn even_dirty_rect_rgba8(
    prev: &[u8],
    next: &[u8],
    width: usize,
    height: usize,
    simd_enabled: bool,
) -> (u32, u32, u32, u32) {
    let pa = prev.as_chunks::<4>().0;
    let pb = next.as_chunks::<4>().0;
    let mut min_x = width;
    let mut max_x = 0usize;
    let mut min_y = height;
    let mut max_y = 0usize;
    for y in 0..height {
        let off = y * width;
        if let Some((x0, x1)) =
            row_diff_bounds(&pa[off..off + width], &pb[off..off + width], simd_enabled)
        {
            min_x = min_x.min(x0);
            max_x = max_x.max(x1);
            if min_y == height {
                min_y = y;
            }
            max_y = y + 1;
        }
    }
    if max_x == 0 {
        return (0, 0, 1, 1);
    }
    let x0 = min_x & !1;
    let y0 = min_y & !1;
    (
        x0 as u32,
        y0 as u32,
        (max_x - x0) as u32,
        (max_y - y0) as u32,
    )
}

/// Bit-exact accelerated lossless animated WebP encoder: deduplicates identical
/// consecutive frames and optionally encodes independent `VP8L` payloads in
/// parallel through `parallel` under split [`ResourceBudget`] caps.
pub(crate) fn encode_webp_frames_with_bands(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &SequenceBandExecutor<'_>)>,
) -> ImgResult<Vec<u8>> {
    encode_webp_frames_fast_impl(sequence, budget, simd_enabled, false, parallel)
}

/// Encode an [`ImageSequence`] as a lossless animated WebP container under
/// `budget`, cropping consecutive full-canvas `RGBA8` `FrameDisposal::None` +
/// `FrameBlend::Source` frames to their even-aligned inter-frame dirty
/// rectangle (using SIMD diffing when `simd_enabled` and `feature = "simd"` are
/// enabled).
///
/// Decoded composited frames are pixel-identical to [`super::encode_webp_frames`],
/// and output bytes are bit-exact across `simd_enabled = false | true`.
pub fn encode_webp_frames_delta(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<Vec<u8>> {
    validate_encode_sequence(sequence, budget)?;
    encode_webp_frames_fast_impl(sequence, budget, simd_enabled, true, None)
}

fn encode_webp_frames_fast_impl(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
    simd_enabled: bool,
    crop_deltas: bool,
    parallel: Option<(usize, &SequenceBandExecutor<'_>)>,
) -> ImgResult<Vec<u8>> {
    if sequence.width > VP8L_MAX_DIM || sequence.height > VP8L_MAX_DIM {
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
            return encode_webp_inner(&f.image.spec, &f.image.data, Some(budget));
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
    let mut max_frame_bytes = 0u64;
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
        max_frame_bytes = max_frame_bytes.max(f.image.data.len() as u64);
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

    let n = sequence.frames.len();
    let mut rects: Vec<(u32, u32, u32, u32)> = sequence
        .frames
        .iter()
        .map(|f| (f.x_offset, f.y_offset, f.image.width(), f.image.height()))
        .collect();
    let mut unique_chunks: Vec<Vec<u8>> = Vec::new();
    let mut frame_to_chunk: Vec<usize> = Vec::with_capacity(n);

    let mut used_parallel = false;
    if !crop_deltas
        && let Some((max_workers, exec)) = parallel
        && n >= 2
        && max_workers >= 2
    {
        let mut unique_indices = Vec::with_capacity(n);
        let mut map = Vec::with_capacity(n);
        for (i, f) in sequence.frames.iter().enumerate() {
            let same = i > 0 && {
                let p = &sequence.frames[i - 1];
                p.image.width() == f.image.width()
                    && p.image.height() == f.image.height()
                    && p.image.spec.format.layout == f.image.spec.format.layout
                    && frame_bytes_equal(&p.image.data, &f.image.data, simd_enabled)
            };
            if same {
                map.push(unique_indices.len() - 1);
            } else {
                map.push(unique_indices.len());
                unique_indices.push(i);
            }
        }
        let u = unique_indices.len();
        let cap_limit = budget.max_live_bytes.min(budget.max_total_bytes);
        let per_worker = cap_limit / (u.max(1) as u64);
        if u >= 2 && per_worker >= max_frame_bytes.saturating_mul(2).saturating_add(65_536) {
            let mut wbudget = budget.clone();
            wbudget.max_live_bytes = per_worker;
            wbudget.max_total_bytes = per_worker;
            let mut slots: Vec<SequenceBandSlot> = (0..u).map(|_| Default::default()).collect();
            {
                let mut bands: Vec<&mut [SequenceBandSlot]> = slots.chunks_mut(1).collect();
                let task = |ui: usize, band: &mut [SequenceBandSlot]| -> ImgResult<()> {
                    let slot = &mut band[0];
                    let f = &sequence.frames[unique_indices[ui]];
                    let spec = &f.image.spec;
                    match encode_vp8l(
                        &f.image.data,
                        spec.width,
                        spec.height,
                        spec.format.layout,
                        Some(&wbudget),
                    ) {
                        Ok((vp8l, has_alpha)) => {
                            slot.bytes = vp8l;
                            slot.flag = has_alpha;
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
                unique_chunks.reserve(u);
                for slot in slots {
                    if slot.flag {
                        any_alpha = true;
                    }
                    unique_chunks.push(slot.bytes);
                }
                frame_to_chunk = map;
                used_parallel = true;
            }
        }
    }

    let mut encoded_anmf_total = 0u64;
    if used_parallel {
        for &ci in &frame_to_chunk {
            let vp8l = &unique_chunks[ci];
            let vp8l_padded = (vp8l.len() as u64) + ((vp8l.len() & 1) as u64);
            let anmf_wire = 32u64
                .checked_add(vp8l_padded)
                .ok_or_else(|| ImgError::overflow("webp_anmf_wire", None, None))?;
            budget.check_chunk_bytes(anmf_wire - 8)?;
            encoded_anmf_total = encoded_anmf_total
                .checked_add(anmf_wire)
                .ok_or_else(|| ImgError::overflow("webp_anmf_total", None, None))?;
            budget.check_alloc_bytes(encoded_anmf_total)?;
        }
    } else {
        unique_chunks.try_reserve_exact(n).map_err(|_| {
            ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                budget.max_live_bytes.saturating_add(1),
            )
        })?;
        let mut crop_scratch: Vec<u8> = Vec::new();
        for (i, f) in sequence.frames.iter().enumerate() {
            let spec = &f.image.spec;
            let is_full_rgba_src_none = |fr: &ImageFrame| {
                fr.x_offset == 0
                    && fr.y_offset == 0
                    && fr.image.width() == sequence.width
                    && fr.image.height() == sequence.height
                    && fr.image.spec.format == PixelFormat::RGBA8
                    && fr.disposal == FrameDisposal::None
                    && fr.blend == FrameBlend::Source
            };
            let ci = if crop_deltas
                && i > 0
                && is_full_rgba_src_none(&sequence.frames[i - 1])
                && is_full_rgba_src_none(f)
            {
                let cw = sequence.width as usize;
                let ch = sequence.height as usize;
                let (rx, ry, rw, rh) = even_dirty_rect_rgba8(
                    &sequence.frames[i - 1].image.data,
                    &f.image.data,
                    cw,
                    ch,
                    simd_enabled,
                );
                let (vp8l, has_alpha) = if rw == sequence.width && rh == sequence.height {
                    encode_vp8l(&f.image.data, rw, rh, spec.format.layout, Some(budget))?
                } else {
                    rects[i] = (rx, ry, rw, rh);
                    let row_bytes = (rw as usize) * 4;
                    let crop_len = row_bytes * (rh as usize);
                    budget.check_alloc_bytes(encoded_anmf_total.saturating_add(crop_len as u64))?;
                    crop_scratch.clear();
                    if crop_len > crop_scratch.capacity() {
                        crop_scratch.try_reserve_exact(crop_len).map_err(|_| {
                            ImgError::budget_exceeded(
                                BudgetKind::LiveBytes,
                                budget.max_live_bytes,
                                crop_len as u64,
                            )
                        })?;
                    }
                    for r in 0..(rh as usize) {
                        let s = ((ry as usize + r) * cw + rx as usize) * 4;
                        crop_scratch.extend_from_slice(&f.image.data[s..s + row_bytes]);
                    }
                    encode_vp8l(&crop_scratch, rw, rh, spec.format.layout, Some(budget))?
                };
                if has_alpha {
                    any_alpha = true;
                }
                let id = unique_chunks.len();
                unique_chunks.push(vp8l);
                id
            } else if !crop_deltas && i > 0 && {
                let p = &sequence.frames[i - 1];
                p.image.width() == spec.width
                    && p.image.height() == spec.height
                    && p.image.spec.format.layout == spec.format.layout
                    && frame_bytes_equal(&p.image.data, &f.image.data, simd_enabled)
            } {
                unique_chunks.len() - 1
            } else {
                let (vp8l, has_alpha) = encode_vp8l(
                    &f.image.data,
                    spec.width,
                    spec.height,
                    spec.format.layout,
                    Some(budget),
                )?;
                if has_alpha {
                    any_alpha = true;
                }
                let id = unique_chunks.len();
                unique_chunks.push(vp8l);
                id
            };
            let vp8l = &unique_chunks[ci];
            let vp8l_padded = (vp8l.len() as u64) + ((vp8l.len() & 1) as u64);
            let anmf_wire = 32u64
                .checked_add(vp8l_padded)
                .ok_or_else(|| ImgError::overflow("webp_anmf_wire", None, None))?;
            budget.check_chunk_bytes(anmf_wire - 8)?;
            encoded_anmf_total = encoded_anmf_total
                .checked_add(anmf_wire)
                .ok_or_else(|| ImgError::overflow("webp_anmf_total", None, None))?;
            budget.check_alloc_bytes(encoded_anmf_total)?;
            frame_to_chunk.push(ci);
        }
    }

    let icc_wire = icc.map_or(0, |b| padded_chunk_wire(b.len()));
    let exif_wire = exif.as_ref().map_or(0, |b| padded_chunk_wire(b.len()));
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

    let mut flags = VP8X_FLAG_ANIM;
    if icc.is_some() {
        flags |= VP8X_FLAG_ICC;
    }
    if any_alpha {
        flags |= VP8X_FLAG_ALPHA;
    }
    if exif.is_some() {
        flags |= VP8X_FLAG_EXIF;
    }

    let mut out = try_alloc_out(total_len as usize, Some(budget.max_live_bytes))?;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((total_len - 8) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");

    out.extend_from_slice(b"VP8X");
    out.extend_from_slice(&10u32.to_le_bytes());
    out.extend_from_slice(&[flags, 0, 0, 0]);
    write_u24_le(&mut out, sequence.width - 1);
    write_u24_le(&mut out, sequence.height - 1);

    if let Some(icc_bytes) = icc {
        write_riff_chunk(&mut out, b"ICCP", icc_bytes);
    }

    out.extend_from_slice(b"ANIM");
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&loop_u16.to_le_bytes());

    for (i, f) in sequence.frames.iter().enumerate() {
        let vp8l = &unique_chunks[frame_to_chunk[i]];
        let (rx, ry, rw, rh) = rects[i];
        let vp8l_padded = vp8l.len() + (vp8l.len() & 1);
        let anmf_payload_len = (16 + 8 + vp8l_padded) as u32;
        out.extend_from_slice(b"ANMF");
        out.extend_from_slice(&anmf_payload_len.to_le_bytes());
        write_u24_le(&mut out, rx / 2);
        write_u24_le(&mut out, ry / 2);
        write_u24_le(&mut out, rw - 1);
        write_u24_le(&mut out, rh - 1);
        write_u24_le(&mut out, f.delay_ms);
        let mut frame_flags = 0u8;
        if f.blend == FrameBlend::Source {
            frame_flags |= 0x02;
        }
        if f.disposal == FrameDisposal::Background {
            frame_flags |= 0x01;
        }
        out.push(frame_flags);
        write_riff_chunk(&mut out, b"VP8L", vp8l);
    }

    if let Some(ref exif_bytes) = exif {
        write_riff_chunk(&mut out, b"EXIF", exif_bytes);
    }
    Ok(out)
}

#[inline]
fn should_retry_after_scratch_shrink<T>(res: &ImgResult<T>) -> bool {
    matches!(
        res,
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_shrink_retry_only_triggers_on_live_bytes() {
        let live: ImgResult<()> = Err(ImgError::budget_exceeded(BudgetKind::LiveBytes, 10, 20));
        assert!(should_retry_after_scratch_shrink(&live));
        for kind in [
            BudgetKind::TotalBytes,
            BudgetKind::Pixels,
            BudgetKind::Frames,
            BudgetKind::WallMs,
            BudgetKind::ChunkBytes,
            BudgetKind::DecompressedRatio,
        ] {
            let other: ImgResult<()> = Err(ImgError::budget_exceeded(kind, 10, 20));
            assert!(
                !should_retry_after_scratch_shrink(&other),
                "must not retry on {kind:?}"
            );
        }
        let mal: ImgResult<()> = Err(ImgError::malformed("bad", None));
        assert!(!should_retry_after_scratch_shrink(&mal));
        assert!(!should_retry_after_scratch_shrink(&Ok(())));
    }
}
