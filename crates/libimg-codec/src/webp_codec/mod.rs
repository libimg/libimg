//! Clean-room WebP (`RIFF`/`WEBP`) decoder and lossless encoder.
//!
//! Implements the WebP Container Specification (IETF RFC 9649 §2: `VP8 `,
//! `VP8L`, `VP8X`, `ALPH`, `ICCP`, `EXIF`, `XMP `, `ANIM`, `ANMF`), VP8 lossy
//! keyframe decoding (IETF RFC 6386), and VP8L lossless decoding and encoding
//! (IETF RFC 9649 §3) with `#![forbid(unsafe_code)]` and strict
//! [`ResourceBudget`] (`B1–B10`) accounting.

mod vp8;
mod vp8_tables;
mod vp8l;
mod vp8l_enc;

use std::sync::Arc;

use libimg_core::{
    AlphaMode, BudgetKind, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use crate::exif::{
    copy_exif_bounded, prepare_exif_for_encode, prepare_exif_for_encode_with_budget,
};
use crate::sequence::{
    FrameBlend, FrameDisposal, ImageFrame, ImageSequence, LoopCount, check_frame_rect,
};
use crate::{ContainerKind, DecodedImage, PreflightReport, preflight};

use self::vp8::{Vp8Output, decode_vp8_into, parse_vp8_uncompressed_header};
use self::vp8l::{VP8L_MAX_DIM, decode_vp8l_stream, parse_vp8l_header};
use self::vp8l_enc::encode_vp8l;

const VP8X_FLAG_ANIM: u8 = 0x02;
const VP8X_FLAG_EXIF: u8 = 0x08;
const VP8X_FLAG_ALPHA: u8 = 0x10;
const VP8X_FLAG_ICC: u8 = 0x20;
const WEBP_MAX_DELAY_MS: u32 = 0x00FF_FFFF;

/// Cumulative live-memory tracker guarding every decoder heap allocation
/// against [`ResourceBudget::check_alloc_bytes`] before `try_reserve_exact`.
pub(super) struct LiveBudget<'a> {
    budget: &'a ResourceBudget,
    live: u64,
    pub(super) simd: bool,
}

impl<'a> LiveBudget<'a> {
    fn with_simd(budget: &'a ResourceBudget, simd: bool) -> Self {
        Self {
            budget,
            live: 0,
            simd,
        }
    }

    #[inline]
    pub(super) fn mark(&self) -> u64 {
        self.live
    }

    #[inline]
    pub(super) fn restore(&mut self, mark: u64) {
        self.live = mark;
    }

    #[inline]
    pub(super) fn can_reserve(&self, bytes: u64) -> bool {
        self.live
            .checked_add(bytes)
            .is_some_and(|next| self.budget.check_alloc_bytes(next).is_ok())
    }

    #[inline]
    pub(super) fn reserve(&mut self, bytes: u64) -> ImgResult<()> {
        let next = self
            .live
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow("webp_live_bytes", Some(self.live), Some(bytes)))?;
        self.budget.check_alloc_bytes(next)?;
        self.live = next;
        Ok(())
    }

    #[inline]
    pub(super) fn release(&mut self, bytes: u64) {
        self.live = self.live.saturating_sub(bytes);
    }

    #[cold]
    pub(super) fn oom_error(&self, extra: u64) -> ImgError {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            self.budget.max_live_bytes,
            self.live.saturating_add(extra),
        )
    }

    pub(super) fn alloc_cap<T>(&mut self, cap: usize) -> ImgResult<Vec<T>> {
        let bytes = (cap as u64)
            .checked_mul(core::mem::size_of::<T>() as u64)
            .ok_or_else(|| ImgError::overflow("webp_alloc_bytes", Some(cap as u64), None))?;
        self.reserve(bytes)?;
        let mut v = Vec::new();
        if v.try_reserve_exact(cap).is_err() {
            self.release(bytes);
            return Err(self.oom_error(bytes));
        }
        Ok(v)
    }

    pub(super) fn alloc_filled<T: Copy>(&mut self, len: usize, val: T) -> ImgResult<Vec<T>> {
        let mut v = self.alloc_cap(len)?;
        v.resize(len, val);
        Ok(v)
    }
}

#[derive(Clone, Copy)]
enum FrameBitstream<'a> {
    Vp8 { payload: &'a [u8], offset: u64 },
    Vp8l { payload: &'a [u8], offset: u64 },
}

#[derive(Clone, Copy)]
struct AlphaChunk<'a> {
    payload: &'a [u8],
    offset: u64,
}

#[derive(Clone, Copy)]
struct AnmfFrame<'a> {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    delay_ms: u32,
    disposal: FrameDisposal,
    blend: FrameBlend,
    alph: Option<AlphaChunk<'a>>,
    image: FrameBitstream<'a>,
}

enum ContainerBody<'a> {
    Still {
        alph: Option<AlphaChunk<'a>>,
        image: FrameBitstream<'a>,
    },
    Animated {
        bg_rgba: [u8; 4],
        loop_count: LoopCount,
        frames: Vec<AnmfFrame<'a>>,
    },
}

struct ParsedWebp<'a> {
    width: u32,
    height: u32,
    has_alpha: bool,
    icc: Option<&'a [u8]>,
    exif: Option<&'a [u8]>,
    body: ContainerBody<'a>,
}

#[inline]
fn read_u24_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], 0])
}

#[inline]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn parse_anmf<'a>(
    payload: &'a [u8],
    payload_off: u64,
    canvas: (u32, u32),
    budget: &ResourceBudget,
) -> ImgResult<AnmfFrame<'a>> {
    if payload.len() < 16 {
        return Err(ImgError::malformed_bounds(
            "WebP ANMF chunk smaller than 16-byte frame header",
            Some(payload_off),
            16,
            payload.len() as u64,
        ));
    }
    let x = read_u24_le(&payload[0..3]) * 2;
    let y = read_u24_le(&payload[3..6]) * 2;
    let width = read_u24_le(&payload[6..9]) + 1;
    let height = read_u24_le(&payload[9..12]) + 1;
    let delay_ms = read_u24_le(&payload[12..15]);
    let flags = payload[15];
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
    budget.check_dimensions(width, height)?;
    check_frame_rect(canvas.0, canvas.1, x, y, width, height, "WebP ANMF")?;

    let mut pos = 16usize;
    let mut alph: Option<AlphaChunk<'a>> = None;
    let mut image: Option<FrameBitstream<'a>> = None;
    while pos < payload.len() {
        let avail = payload.len() - pos;
        if avail < 8 {
            return Err(ImgError::malformed_bounds(
                "truncated WebP ANMF nested chunk header",
                Some(payload_off + pos as u64),
                8,
                avail as u64,
            ));
        }
        let tag = &payload[pos..pos + 4];
        let size = read_u32_le(&payload[pos + 4..pos + 8]);
        let size_u64 = u64::from(size);
        budget.check_chunk_bytes(size_u64)?;
        let sub_start = pos + 8;
        let sub_avail = payload.len() - sub_start;
        if size_u64 > sub_avail as u64 {
            return Err(ImgError::malformed_bounds(
                "truncated WebP ANMF nested frame chunk",
                Some(payload_off + sub_start as u64),
                size_u64,
                sub_avail as u64,
            ));
        }
        let size_usize = size as usize;
        let sub = &payload[sub_start..sub_start + size_usize];
        let sub_off = payload_off + sub_start as u64;

        if image.is_none() {
            match tag {
                b"ALPH" => {
                    if alph.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate WebP ANMF ALPH chunk",
                            Some(sub_off),
                        ));
                    }
                    alph = Some(AlphaChunk {
                        payload: sub,
                        offset: sub_off,
                    });
                }
                b"VP8 " => {
                    let (iw, ih, _) = parse_vp8_uncompressed_header(sub, sub_off)?;
                    budget.check_dimensions(iw, ih)?;
                    if (iw, ih) != (width, height) {
                        return Err(ImgError::malformed(
                            format!(
                                "WebP ANMF VP8 dimensions {iw}x{ih} do not match frame {width}x{height}"
                            ),
                            Some(sub_off),
                        ));
                    }
                    image = Some(FrameBitstream::Vp8 {
                        payload: sub,
                        offset: sub_off,
                    });
                }
                b"VP8L" => {
                    if alph.is_some() {
                        return Err(ImgError::malformed(
                            "WebP ANMF ALPH must be followed by VP8 chunk",
                            Some(sub_off),
                        ));
                    }
                    let (iw, ih, _) = parse_vp8l_header(sub, sub_off)?;
                    budget.check_dimensions(iw, ih)?;
                    if (iw, ih) != (width, height) {
                        return Err(ImgError::malformed(
                            format!(
                                "WebP ANMF VP8L dimensions {iw}x{ih} do not match frame {width}x{height}"
                            ),
                            Some(sub_off),
                        ));
                    }
                    image = Some(FrameBitstream::Vp8l {
                        payload: sub,
                        offset: sub_off,
                    });
                }
                _ => {
                    if alph.is_some() {
                        return Err(ImgError::malformed(
                            "WebP ANMF ALPH must be followed by VP8 chunk",
                            Some(sub_off),
                        ));
                    }
                    return Err(ImgError::malformed(
                        format!("unexpected WebP ANMF nested chunk {tag:?}"),
                        Some(sub_off),
                    ));
                }
            }
        }
        // RFC 9649 §2.7.1.6: unknown chunks after the frame bitstream are ignored.
        let padded = size_usize.saturating_add(size_usize & 1);
        pos = sub_start + padded.min(sub_avail);
    }

    let Some(image) = image else {
        let msg = if alph.is_some() {
            "WebP ANMF ALPH missing following VP8 chunk"
        } else {
            "WebP ANMF missing nested frame chunk"
        };
        return Err(ImgError::malformed(msg, Some(payload_off)));
    };

    Ok(AnmfFrame {
        x,
        y,
        width,
        height,
        delay_ms,
        disposal,
        blend,
        alph,
        image,
    })
}

fn parse_container<'a>(src: &'a [u8], budget: &ResourceBudget) -> ImgResult<ParsedWebp<'a>> {
    if src.len() < 20 || &src[0..4] != b"RIFF" || &src[8..12] != b"WEBP" {
        return Err(ImgError::malformed(
            "invalid WebP RIFF/WEBP header",
            Some(0),
        ));
    }
    let riff_size = read_u32_le(&src[4..8]);
    if riff_size < 12 {
        return Err(ImgError::malformed_bounds(
            "WebP RIFF payload smaller than header and first chunk",
            Some(4),
            12,
            u64::from(riff_size),
        ));
    }
    let riff_end_u64 = u64::from(riff_size) + 8;
    if riff_end_u64 > src.len() as u64 {
        return Err(ImgError::malformed_bounds(
            "truncated WebP RIFF payload",
            Some(4),
            riff_end_u64,
            src.len() as u64,
        ));
    }
    let riff_end = riff_end_u64 as usize;

    let first_tag = &src[12..16];
    let first_size = read_u32_le(&src[16..20]);
    let first_size_u64 = u64::from(first_size);
    budget.check_chunk_bytes(first_size_u64)?;
    if first_size_u64 > (riff_end - 20) as u64 {
        return Err(ImgError::malformed_bounds(
            "WebP first chunk exceeds RIFF boundary",
            Some(20),
            first_size_u64,
            (riff_end - 20) as u64,
        ));
    }
    let first_payload = &src[20..20 + first_size as usize];

    match first_tag {
        b"VP8 " => {
            let (width, height, _) = parse_vp8_uncompressed_header(first_payload, 20)?;
            budget.check_dimensions(width, height)?;
            Ok(ParsedWebp {
                width,
                height,
                has_alpha: false,
                icc: None,
                exif: None,
                body: ContainerBody::Still {
                    alph: None,
                    image: FrameBitstream::Vp8 {
                        payload: first_payload,
                        offset: 20,
                    },
                },
            })
        }
        b"VP8L" => {
            let (width, height, has_alpha) = parse_vp8l_header(first_payload, 20)?;
            budget.check_dimensions(width, height)?;
            Ok(ParsedWebp {
                width,
                height,
                has_alpha,
                icc: None,
                exif: None,
                body: ContainerBody::Still {
                    alph: None,
                    image: FrameBitstream::Vp8l {
                        payload: first_payload,
                        offset: 20,
                    },
                },
            })
        }
        b"VP8X" => parse_vp8x_container(src, riff_end, first_payload, budget),
        other => Err(ImgError::malformed(
            format!("unexpected WebP first chunk {other:?}"),
            Some(12),
        )),
    }
}

fn parse_vp8x_container<'a>(
    src: &'a [u8],
    riff_end: usize,
    vp8x: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<ParsedWebp<'a>> {
    if vp8x.len() != 10 {
        return Err(ImgError::malformed_bounds(
            "WebP VP8X chunk must be 10 bytes",
            Some(20),
            10,
            vp8x.len() as u64,
        ));
    }
    // RFC 9649 §2.7: readers MUST ignore reserved bits.
    let flags = vp8x[0];
    let flag_alpha = (flags & VP8X_FLAG_ALPHA) != 0;
    let flag_anim = (flags & VP8X_FLAG_ANIM) != 0;
    let width = read_u24_le(&vp8x[4..7]) + 1;
    let height = read_u24_le(&vp8x[7..10]) + 1;
    budget.check_dimensions(width, height)?;
    if u64::from(width) * u64::from(height) > u64::from(u32::MAX) {
        return Err(ImgError::malformed(
            "WebP VP8X canvas pixel count exceeds 2^32 - 1",
            Some(24),
        ));
    }

    let mut icc: Option<&'a [u8]> = None;
    let mut exif: Option<&'a [u8]> = None;
    let mut meta_bytes = 0u64;
    let mut anim: Option<([u8; 4], LoopCount)> = None;
    let mut frames: Vec<AnmfFrame<'a>> = Vec::new();
    let mut still_alph: Option<AlphaChunk<'a>> = None;
    let mut still_image: Option<FrameBitstream<'a>> = None;

    let mut pos = 30usize;
    while pos < riff_end {
        let avail = riff_end - pos;
        if avail < 8 {
            return Err(ImgError::malformed_bounds(
                "truncated WebP subchunk header",
                Some(pos as u64),
                8,
                avail as u64,
            ));
        }
        let tag = &src[pos..pos + 4];
        let size = read_u32_le(&src[pos + 4..pos + 8]);
        let size_u64 = u64::from(size);
        budget.check_chunk_bytes(size_u64)?;
        let payload_start = pos + 8;
        let payload_avail = riff_end - payload_start;
        if size_u64 > payload_avail as u64 {
            return Err(ImgError::malformed_bounds(
                "truncated WebP subchunk",
                Some(payload_start as u64),
                size_u64,
                payload_avail as u64,
            ));
        }
        let size_usize = size as usize;
        let payload = &src[payload_start..payload_start + size_usize];
        let payload_off = payload_start as u64;

        match tag {
            b"ICCP" | b"EXIF" | b"XMP " => {
                meta_bytes = meta_bytes.checked_add(size_u64).ok_or_else(|| {
                    ImgError::overflow("webp_metadata_bytes", Some(meta_bytes), Some(size_u64))
                })?;
                budget.check_metadata_bytes(meta_bytes)?;
                // RFC 9649 §2.7.1.4–2.7.1.5: keep the first chunk of each type.
                if tag == b"ICCP" && icc.is_none() {
                    icc = Some(payload);
                } else if tag == b"EXIF" && exif.is_none() {
                    exif = Some(payload);
                }
            }
            b"ANIM" if flag_anim => {
                if size != 6 {
                    return Err(ImgError::malformed_bounds(
                        "WebP ANIM chunk must be 6 bytes",
                        Some(payload_off),
                        6,
                        size_u64,
                    ));
                }
                if anim.is_none() {
                    // BGRA on the wire -> RGBA.
                    let bg_rgba = [payload[2], payload[1], payload[0], payload[3]];
                    let raw_loop = u16::from_le_bytes([payload[4], payload[5]]);
                    let loop_count = if raw_loop == 0 {
                        LoopCount::Infinite
                    } else {
                        LoopCount::Finite(u32::from(raw_loop))
                    };
                    anim = Some((bg_rgba, loop_count));
                }
            }
            b"ANMF" if flag_anim => {
                let next_count = u32::try_from(frames.len().saturating_add(1)).unwrap_or(u32::MAX);
                budget.check_frames(next_count)?;
                let frame = parse_anmf(payload, payload_off, (width, height), budget)?;
                if frames.try_reserve(1).is_err() {
                    return Err(ImgError::budget_exceeded(
                        BudgetKind::LiveBytes,
                        budget.max_live_bytes,
                        budget.max_live_bytes.saturating_add(1),
                    ));
                }
                frames.push(frame);
            }
            b"ALPH" if !flag_anim && still_image.is_none() && still_alph.is_none() => {
                still_alph = Some(AlphaChunk {
                    payload,
                    offset: payload_off,
                });
            }
            b"VP8 " if !flag_anim && still_image.is_none() => {
                let (iw, ih, _) = parse_vp8_uncompressed_header(payload, payload_off)?;
                budget.check_dimensions(iw, ih)?;
                if (iw, ih) != (width, height) {
                    return Err(ImgError::malformed(
                        format!(
                            "WebP inner VP8 dimensions {iw}x{ih} do not match canvas {width}x{height}"
                        ),
                        Some(payload_off),
                    ));
                }
                still_image = Some(FrameBitstream::Vp8 {
                    payload,
                    offset: payload_off,
                });
            }
            b"VP8L" if !flag_anim && still_image.is_none() => {
                let (iw, ih, _) = parse_vp8l_header(payload, payload_off)?;
                budget.check_dimensions(iw, ih)?;
                if (iw, ih) != (width, height) {
                    return Err(ImgError::malformed(
                        format!(
                            "WebP inner VP8L dimensions {iw}x{ih} do not match canvas {width}x{height}"
                        ),
                        Some(payload_off),
                    ));
                }
                still_image = Some(FrameBitstream::Vp8l {
                    payload,
                    offset: payload_off,
                });
            }
            _ => {}
        }

        let padded = size_usize.saturating_add(size_usize & 1);
        pos = payload_start + padded.min(payload_avail);
    }

    if flag_anim {
        let Some((bg_rgba, loop_count)) = anim else {
            return Err(ImgError::malformed(
                "animated WebP VP8X container missing ANIM chunk",
                Some(30),
            ));
        };
        if frames.is_empty() {
            return Err(ImgError::malformed(
                "animated WebP VP8X container missing ANMF frame chunks",
                Some(30),
            ));
        }
        Ok(ParsedWebp {
            width,
            height,
            // Output format tracks `VP8X`'s alpha flag (matching still `VP8X` and
            // `encode_webp_frames`); internal compositing still runs on an RGBA8
            // canvas per RFC 9649 §2.7.2.
            has_alpha: flag_alpha,
            icc,
            exif,
            body: ContainerBody::Animated {
                bg_rgba,
                loop_count,
                frames,
            },
        })
    } else {
        let Some(image) = still_image else {
            return Err(ImgError::malformed(
                "WebP VP8X container missing VP8/VP8L image data",
                Some(30),
            ));
        };
        Ok(ParsedWebp {
            width,
            height,
            has_alpha: flag_alpha,
            icc,
            exif,
            body: ContainerBody::Still {
                alph: still_alph,
                image,
            },
        })
    }
}

/// Decode an `ALPH` chunk (RFC 9649 §2.7.1.2) into the alpha channel (`px[3]`)
/// of `out_rgba` (`width * height * 4` bytes), reusing `out_rgba` as scratch
/// for lossless VP8L alpha before `VP8 ` overwrites RGB.
fn decode_alph_into_rgba(
    alph: AlphaChunk<'_>,
    dims: (u32, u32),
    out_rgba: &mut [u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let Some((&hdr, data)) = alph.payload.split_first() else {
        return Err(ImgError::malformed(
            "empty WebP ALPH chunk",
            Some(alph.offset),
        ));
    };
    let filter = (hdr >> 2) & 0x03;
    let compression = hdr & 0x03;
    let width = dims.0 as usize;
    let height = dims.1 as usize;
    let total = width * height;

    match compression {
        0 => {
            if data.len() != total {
                return Err(ImgError::malformed_bounds(
                    "WebP uncompressed ALPH payload length mismatch",
                    Some(alph.offset + 1),
                    total as u64,
                    data.len() as u64,
                ));
            }
            for (px, &a) in out_rgba.as_chunks_mut::<4>().0.iter_mut().zip(data.iter()) {
                px[3] = a;
            }
        }
        1 => {
            decode_vp8l_stream(data, alph.offset + 1, dims, out_rgba, live)?;
            for px in out_rgba.as_chunks_mut::<4>().0.iter_mut() {
                px[3] = px[1];
            }
        }
        other => {
            return Err(ImgError::malformed(
                format!("unsupported WebP ALPH compression method {other}"),
                Some(alph.offset),
            ));
        }
    }

    if filter == 0 {
        return Ok(());
    }

    let px = out_rgba.as_chunks_mut::<4>().0;
    // Top row: all three non-trivial filters predict (x, 0) from (x - 1, 0).
    let mut left = px[0][3];
    for p in &mut px[1..width] {
        left = left.wrapping_add(p[3]);
        p[3] = left;
    }

    for y in 1..height {
        let (before, rest) = px.split_at_mut(y * width);
        let prev = &before[(y - 1) * width..y * width];
        let cur = &mut rest[..width];
        // Leftmost column: all three non-trivial filters predict (0, y) from (0, y - 1).
        let mut a = prev[0][3].wrapping_add(cur[0][3]);
        cur[0][3] = a;
        match filter {
            1 => {
                for p in &mut cur[1..] {
                    a = a.wrapping_add(p[3]);
                    p[3] = a;
                }
            }
            2 => {
                for (p, &up) in cur[1..].iter_mut().zip(&prev[1..]) {
                    p[3] = up[3].wrapping_add(p[3]);
                }
            }
            _ => {
                let mut c = prev[0][3];
                for (p, &up) in cur[1..].iter_mut().zip(&prev[1..]) {
                    let b = up[3];
                    let pred = (i32::from(a) + i32::from(b) - i32::from(c)).clamp(0, 255) as u8;
                    a = pred.wrapping_add(p[3]);
                    p[3] = a;
                    c = b;
                }
            }
        }
    }
    Ok(())
}

fn decode_frame_into_rgba(
    alph: Option<AlphaChunk<'_>>,
    image: FrameBitstream<'_>,
    dims: (u32, u32),
    out_rgba: &mut [u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    match image {
        FrameBitstream::Vp8 { payload, offset } => {
            let mode = if let Some(ac) = alph {
                decode_alph_into_rgba(ac, dims, out_rgba, live)?;
                Vp8Output::Rgba8PreserveAlpha
            } else {
                Vp8Output::Rgba8Opaque
            };
            decode_vp8_into(payload, offset, dims, mode, out_rgba, live)
        }
        FrameBitstream::Vp8l { payload, offset } => {
            decode_vp8l_stream(&payload[5..], offset + 5, dims, out_rgba, live)
        }
    }
}

fn rgba_canvas_bytes(width: u32, height: u32) -> ImgResult<usize> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .and_then(|b| usize::try_from(b).ok())
        .ok_or_else(|| {
            ImgError::overflow(
                "webp_rgba_canvas_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })
}

fn compact_rgba_to_rgb(buf: &mut Vec<u8>, simd: bool) {
    #[cfg(feature = "simd")]
    if simd && libimg_simd::has_hw_webp() {
        let new_len = libimg_simd::rgba_to_rgb_compact(buf);
        buf.truncate(new_len);
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = simd;

    let pixels = buf.len() / 4;
    let mut i = 0usize;
    while i + 4 <= pixels {
        let s = i * 4;
        let d = i * 3;
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&buf[s..s + 16]);
        let p0 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) & 0x00ff_ffff;
        let p1 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) & 0x00ff_ffff;
        let p2 = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) & 0x00ff_ffff;
        let p3 = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) & 0x00ff_ffff;
        let lo = u64::from(p0) | (u64::from(p1) << 24) | (u64::from(p2) << 48);
        let hi = (p2 >> 16) | (p3 << 8);
        buf[d..d + 8].copy_from_slice(&lo.to_le_bytes());
        buf[d + 8..d + 12].copy_from_slice(&hi.to_le_bytes());
        i += 4;
    }
    for j in i..pixels {
        let s = j * 4;
        let d = j * 3;
        let (r, g, b) = (buf[s], buf[s + 1], buf[s + 2]);
        buf[d] = r;
        buf[d + 1] = g;
        buf[d + 2] = b;
    }
    buf.truncate(pixels * 3);
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn blend_over_rgba(dst: &mut [u8; 4], src: [u8; 4]) {
    let sa = u32::from(src[3]);
    if sa == 0 {
        return;
    }
    let da = u32::from(dst[3]);
    if sa == 255 || da == 0 {
        *dst = src;
        return;
    }
    // RFC 9649 §2.7.1.1 Porter-Duff source-over in exact rounded integer math.
    let sa_255 = sa * 255;
    let da_inv = da * (255 - sa);
    let out_a_255 = sa_255 + da_inv;
    let half = out_a_255 / 2;
    dst[0] = ((u32::from(src[0]) * sa_255 + u32::from(dst[0]) * da_inv + half) / out_a_255) as u8;
    dst[1] = ((u32::from(src[1]) * sa_255 + u32::from(dst[1]) * da_inv + half) / out_a_255) as u8;
    dst[2] = ((u32::from(src[2]) * sa_255 + u32::from(dst[2]) * da_inv + half) / out_a_255) as u8;
    dst[3] = ((out_a_255 + 127) / 255) as u8;
}

fn fill_rect_rgba(canvas: &mut [u8], canvas_w: usize, rect: (u32, u32, u32, u32), rgba: [u8; 4]) {
    let (x, y, w, h) = (
        rect.0 as usize,
        rect.1 as usize,
        rect.2 as usize,
        rect.3 as usize,
    );
    let px = canvas.as_chunks_mut::<4>().0;
    for row in y..y + h {
        let start = row * canvas_w + x;
        px[start..start + w].fill(rgba);
    }
}

fn render_anmf_frame(
    frame: &AnmfFrame<'_>,
    canvas_dims: (u32, u32),
    canvas: &mut [u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let is_full_overwrite = frame.x == 0
        && frame.y == 0
        && frame.width == canvas_dims.0
        && frame.height == canvas_dims.1
        && frame.blend == FrameBlend::Source;
    if is_full_overwrite {
        return decode_frame_into_rgba(
            frame.alph,
            frame.image,
            (frame.width, frame.height),
            canvas,
            live,
        );
    }

    let mark = live.mark();
    let res = (|| {
        let fw = frame.width as usize;
        let fh = frame.height as usize;
        let sub_bytes = fw
            .checked_mul(fh)
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| {
                ImgError::overflow("webp_anmf_bytes", Some(fw as u64), Some(fh as u64))
            })?;
        let mut sub = live.alloc_filled(sub_bytes, 0u8)?;
        decode_frame_into_rgba(
            frame.alph,
            frame.image,
            (frame.width, frame.height),
            &mut sub,
            live,
        )?;
        let cw = canvas_dims.0 as usize;
        let fx = frame.x as usize;
        let fy = frame.y as usize;
        let dst_px = canvas.as_chunks_mut::<4>().0;
        let src_px = sub.as_chunks::<4>().0;
        for r in 0..fh {
            let d_row = &mut dst_px[(fy + r) * cw + fx..(fy + r) * cw + fx + fw];
            let s_row = &src_px[r * fw..(r + 1) * fw];
            if frame.blend == FrameBlend::Source {
                d_row.copy_from_slice(s_row);
            } else {
                for (d, &s) in d_row.iter_mut().zip(s_row.iter()) {
                    blend_over_rgba(d, s);
                }
            }
        }
        Ok(())
    })();
    live.restore(mark);
    res
}

fn build_spec(
    parsed: &ParsedWebp<'_>,
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<ImageSpec> {
    let format = if parsed.has_alpha {
        PixelFormat::RGBA8
    } else {
        PixelFormat::RGB8
    };
    let mut spec = ImageSpec::new(parsed.width, parsed.height, format)?;
    spec.frame_count = match &parsed.body {
        ContainerBody::Still { .. } => 1,
        ContainerBody::Animated { frames, .. } => {
            u32::try_from(frames.len()).unwrap_or(u32::MAX).max(1)
        }
    };
    budget.check_frames(spec.frame_count)?;

    let mut color = ColorInfo::srgb();
    color.alpha = if parsed.has_alpha {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    let mut icc_bytes = 0u64;
    if let Some(icc) = parsed.icc {
        let len_u64 = icc.len() as u64;
        budget.check_metadata_bytes(len_u64)?;
        let mut copy = live.alloc_cap::<u8>(icc.len())?;
        copy.extend_from_slice(icc);
        icc_bytes = len_u64;
        color.icc_profile = Some(Arc::from(copy));
    }
    if let Some(exif) = parsed.exif {
        let (orientation, exif_arc) = copy_exif_bounded(exif, icc_bytes, budget)?;
        if let Some(ref arc) = exif_arc {
            live.reserve(arc.len() as u64)?;
        }
        spec.orientation = orientation;
        spec.exif = exif_arc;
    }
    spec.color = color;
    budget.check_spec(&spec)?;
    Ok(spec)
}

fn webp_capabilities(min_working_set_bytes: u64) -> DecodeCapabilities {
    DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: 8,
        min_working_set_bytes,
        ..DecodeCapabilities::default()
    }
}

fn decode_still(
    parsed: &ParsedWebp<'_>,
    alph: Option<AlphaChunk<'_>>,
    image: FrameBitstream<'_>,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    let mut live = LiveBudget::with_simd(budget, simd_enabled);
    let spec = build_spec(parsed, budget, &mut live)?;
    let out_bytes = spec.buffer_bytes()?;
    let dims = (parsed.width, parsed.height);

    let data = if parsed.has_alpha {
        let mut buf = live.alloc_filled(out_bytes, 0u8)?;
        decode_frame_into_rgba(alph, image, dims, &mut buf, &mut live)?;
        buf
    } else {
        match image {
            FrameBitstream::Vp8 { payload, offset } => {
                let mut buf = live.alloc_filled(out_bytes, 0u8)?;
                decode_vp8_into(payload, offset, dims, Vp8Output::Rgb8, &mut buf, &mut live)?;
                buf
            }
            FrameBitstream::Vp8l { payload, offset } => {
                let rgba_bytes = (parsed.width as usize)
                    .checked_mul(parsed.height as usize)
                    .and_then(|p| p.checked_mul(4))
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "webp_vp8l_rgba_bytes",
                            Some(u64::from(parsed.width)),
                            Some(u64::from(parsed.height)),
                        )
                    })?;
                let mut buf = live.alloc_filled(rgba_bytes, 0u8)?;
                decode_vp8l_stream(&payload[5..], offset + 5, dims, &mut buf, &mut live)?;
                compact_rgba_to_rgb(&mut buf, simd_enabled);
                buf
            }
        }
    };

    DecodedImage::new(spec, webp_capabilities(out_bytes as u64), data)
}

/// Decode a WebP image (`VP8` lossy, `VP8L` lossless, `VP8X` extended/animated frame 0)
/// gated by [`preflight::check_container_preflight`] (`B1–B10`) and [`ResourceBudget`].
pub fn decode_webp(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_webp_preflighted(src, budget, &report, false)
}

pub(crate) fn decode_webp_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Webp {
        return Err(ImgError::malformed(
            format!("expected WebP container, got {:?}", report.container),
            Some(0),
        ));
    }

    let parsed = parse_container(src, budget)?;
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
            render_anmf_frame(
                &frames[0],
                (parsed.width, parsed.height),
                &mut canvas,
                &mut live,
            )?;
            if !parsed.has_alpha {
                compact_rgba_to_rgb(&mut canvas, simd_enabled);
            }
            DecodedImage::new(spec, webp_capabilities(out_bytes), canvas)
        }
    }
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
    decode_webp_sequence_with_simd(src, budget, false)
}

pub(crate) fn decode_webp_sequence_with_simd(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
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
    if bg_rgba != [0, 0, 0, 0] {
        canvas.as_chunks_mut::<4>().0.fill(bg_rgba);
    }
    let mut frames = live.alloc_cap::<ImageFrame>(frame_count)?;
    let canvas_dims = (parsed.width, parsed.height);

    for (idx, af) in anmf_frames.iter().enumerate() {
        render_anmf_frame(af, canvas_dims, &mut canvas, &mut live)?;
        // Move `canvas` on the final frame so peak owned frame memory stays
        // `canvas_bytes + (frame_count - 1) * out_bytes`.
        let is_last = idx + 1 == frame_count;
        let frame_buf = if is_last {
            let mut buf = std::mem::take(&mut canvas);
            if !parsed.has_alpha {
                compact_rgba_to_rgb(&mut buf, simd_enabled);
            }
            buf
        } else {
            let mut copy = live.alloc_cap::<u8>(out_bytes)?;
            if parsed.has_alpha {
                copy.extend_from_slice(&canvas);
            } else {
                for px in canvas.as_chunks::<4>().0 {
                    copy.extend_from_slice(&px[..3]);
                }
            }
            if af.disposal == FrameDisposal::Background {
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
    }

    Ok(ImageSequence::new(parsed.width, parsed.height, frames)?.with_loop_count(loop_count))
}

fn try_alloc_out(len: usize, limit: Option<u64>) -> ImgResult<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| {
        let cap = limit.unwrap_or((len as u64).saturating_sub(1));
        ImgError::budget_exceeded(BudgetKind::LiveBytes, cap, len as u64)
    })?;
    Ok(out)
}

#[inline]
fn padded_chunk_wire(len: usize) -> u64 {
    8 + (len as u64) + ((len & 1) as u64)
}

/// Encode an interleaved `U8` [`ImageSpec`] + buffer as a lossless WebP container (`VP8L` / `VP8X`).
pub fn encode_webp(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    encode_webp_inner(spec, data, None)
}

fn encode_webp_inner(
    spec: &ImageSpec,
    data: &[u8],
    budget: Option<&ResourceBudget>,
) -> ImgResult<Vec<u8>> {
    spec.format.validate()?;
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "WebP dimensions must be strictly positive",
            None,
        ));
    }
    if spec.width > VP8L_MAX_DIM || spec.height > VP8L_MAX_DIM {
        return Err(ImgError::malformed(
            "WebP encoder rejected image dimensions (> 16384)",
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

    let icc = spec.color.icc_profile.as_deref();
    let exif = match budget {
        Some(b) => prepare_exif_for_encode_with_budget(spec.exif.as_deref(), spec.orientation, b)?,
        None => prepare_exif_for_encode(spec.exif.as_deref(), spec.orientation)?,
    };
    if let Some(b) = budget {
        let meta_total = (icc.map_or(0, <[u8]>::len) as u64)
            .checked_add(exif.as_ref().map_or(0, |e| e.len()) as u64)
            .ok_or_else(|| ImgError::overflow("webp_meta_bytes", None, None))?;
        if meta_total > 0 {
            b.check_metadata_bytes(meta_total)?;
        }
    }

    let (vp8l, has_alpha) = encode_vp8l(data, spec.width, spec.height, spec.format.layout, budget)?;
    let vp8l_wire = padded_chunk_wire(vp8l.len());
    let extended = icc.is_some() || exif.is_some();
    let icc_wire = icc.map_or(0, |b| padded_chunk_wire(b.len()));
    let exif_wire = exif.as_ref().map_or(0, |b| padded_chunk_wire(b.len()));
    let header_wire = if extended { 30u64 } else { 12u64 };
    let total_len = header_wire
        .checked_add(icc_wire)
        .and_then(|v| v.checked_add(vp8l_wire))
        .and_then(|v| v.checked_add(exif_wire))
        .ok_or_else(|| ImgError::overflow("webp_riff_total", None, None))?;
    if total_len > u64::from(u32::MAX) {
        return Err(ImgError::malformed(
            "WebP exceeds 32-bit RIFF container limit",
            None,
        ));
    }
    if let Some(b) = budget {
        b.check_chunk_bytes(vp8l.len() as u64)?;
        let peak = total_len
            .checked_add(vp8l.len() as u64)
            .ok_or_else(|| ImgError::overflow("webp_encode_peak", None, None))?;
        b.check_alloc_bytes(peak)?;
    }

    let mut out = try_alloc_out(total_len as usize, budget.map(|b| b.max_live_bytes))?;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((total_len - 8) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");

    if extended {
        let mut flags = 0u8;
        if icc.is_some() {
            flags |= VP8X_FLAG_ICC;
        }
        if has_alpha {
            flags |= VP8X_FLAG_ALPHA;
        }
        if exif.is_some() {
            flags |= VP8X_FLAG_EXIF;
        }
        out.extend_from_slice(b"VP8X");
        out.extend_from_slice(&10u32.to_le_bytes());
        out.extend_from_slice(&[flags, 0, 0, 0]);
        write_u24_le(&mut out, spec.width - 1);
        write_u24_le(&mut out, spec.height - 1);
        if let Some(icc_bytes) = icc {
            write_riff_chunk(&mut out, b"ICCP", icc_bytes);
        }
    }

    write_riff_chunk(&mut out, b"VP8L", &vp8l);

    if let Some(ref exif_bytes) = exif {
        write_riff_chunk(&mut out, b"EXIF", exif_bytes);
    }
    Ok(out)
}

/// Encode an [`ImageSequence`] as a lossless animated WebP container (`RIFF`/`VP8X`/`ANIM`/`ANMF`
/// muxed over in-house `VP8L` chunks) under [`ResourceBudget::default()`].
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

    let mut vp8l_chunks: Vec<Vec<u8>> = Vec::new();
    vp8l_chunks
        .try_reserve_exact(sequence.frames.len())
        .map_err(|_| {
            ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                budget.max_live_bytes.saturating_add(1),
            )
        })?;
    let mut encoded_anmf_total = 0u64;
    for f in &sequence.frames {
        let spec = &f.image.spec;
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
        let vp8l_padded = (vp8l.len() as u64) + ((vp8l.len() & 1) as u64);
        // ANMF: 8-byte RIFF chunk header + 16-byte ANMF header + 8-byte VP8L header + padded payload
        let anmf_wire = 32u64
            .checked_add(vp8l_padded)
            .ok_or_else(|| ImgError::overflow("webp_anmf_wire", None, None))?;
        budget.check_chunk_bytes(anmf_wire - 8)?;
        encoded_anmf_total = encoded_anmf_total
            .checked_add(anmf_wire)
            .ok_or_else(|| ImgError::overflow("webp_anmf_total", None, None))?;
        budget.check_alloc_bytes(encoded_anmf_total)?;
        vp8l_chunks.push(vp8l);
    }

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
