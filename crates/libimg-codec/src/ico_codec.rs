//! Clean-room Windows ICO (`ICONDIR`) multi-entry decoder and encoder supporting both
//! PNG-in-ICO payloads and BMP DIB (`2 * h` XOR + 1-bit AND alpha mask) payloads.

use libimg_core::{
    AlphaMode, ChannelLayout, ColorInfo, ImageSpec, ImgError, ImgResult, PixelFormat,
    ResourceBudget, SampleType,
};
use libimg_io::{CycleGuard, SafeCursor};

use crate::bmp_codec::{decode_bmp_dib_for_ico, encode_bmp_dib_for_ico};
use crate::png_codec::{decode_png_with_simd, encode_png};
use crate::preflight::{self, IcoDirEntry, parse_ico_entry};
use crate::{ContainerKind, DecodedImage, PreflightReport};

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// Payload encoding used for an entry passed to [`encode_ico_entries`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IcoPayloadFormat {
    /// Embedded PNG stream (compact, standard for modern icons up to `256x256`).
    #[default]
    Png,
    /// Embedded 32-bpp `BITMAPINFOHEADER` DIB (`2 * h` XOR BGRA + 1-bit AND mask).
    Bmp,
}

/// One icon frame passed to [`encode_ico_entries`].
#[derive(Debug, Clone, Copy)]
pub struct IcoEntryInput<'a> {
    pub spec: &'a ImageSpec,
    pub data: &'a [u8],
    pub payload: IcoPayloadFormat,
}

fn parse_ico_header<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
) -> ImgResult<(SafeCursor<'a>, u16, u64)> {
    if report.container != ContainerKind::Ico {
        return Err(ImgError::malformed(
            format!("expected ICO container, got {:?}", report.container),
            Some(0),
        ));
    }
    let mut cur = SafeCursor::new(src);
    let reserved = cur.read_u16_le()?;
    let image_type = cur.read_u16_le()?;
    let count = cur.read_u16_le()?;
    if reserved != 0 || image_type != 1 || count == 0 {
        return Err(ImgError::malformed("invalid ICO ICONDIR header", Some(0)));
    }
    budget.check_frames(u32::from(count))?;
    budget.check_ifd_entries(u32::from(count))?;
    let dir_end = 6u64 + u64::from(count) * 16;
    Ok((cur, count, dir_end))
}

fn read_ico_directory(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<IcoDirEntry>> {
    let report = preflight::check_container_preflight(src, budget)?;
    let (mut cur, count, dir_end) = parse_ico_header(src, budget, &report)?;
    let mut guard = CycleGuard::from_budget(budget);
    let mut entries = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        guard.visit_offset(cur.stream_offset())?;
        entries.push(parse_ico_entry(
            &mut cur,
            dir_end,
            src.len() as u64,
            true,
            budget,
        )?);
    }
    Ok(entries)
}

fn decode_ico_entry(
    src: &[u8],
    entry: IcoDirEntry,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    let start = usize::try_from(entry.image_offset)
        .map_err(|_| ImgError::overflow("ico_entry_offset_usize", None, None))?;
    let len = usize::try_from(entry.image_len)
        .map_err(|_| ImgError::overflow("ico_entry_len_usize", None, None))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| ImgError::overflow("ico_entry_end", Some(start as u64), Some(len as u64)))?;
    let payload = src.get(start..end).ok_or_else(|| {
        ImgError::malformed_bounds(
            "ICO entry payload extends past end of file",
            Some(u64::from(entry.image_offset)),
            end as u64,
            src.len() as u64,
        )
    })?;

    if payload.starts_with(PNG_MAGIC) {
        let img = decode_png_with_simd(payload, budget, simd_enabled)?;
        normalize_to_rgba8(img, budget)
    } else {
        decode_bmp_dib_for_ico(payload, u64::from(entry.image_offset), budget)
    }
}

fn rgba8_spec_from(src: &ImageSpec) -> ImgResult<ImageSpec> {
    let mut spec = ImageSpec::new(src.width, src.height, PixelFormat::RGBA8)?;
    spec.color = ColorInfo {
        alpha: if src.format.layout.has_alpha() {
            src.color.alpha
        } else {
            AlphaMode::Opaque
        },
        ..src.color.clone()
    };
    Ok(spec)
}

fn expand_u8_to_rgba8(layout: ChannelLayout, src: &[u8], out: &mut Vec<u8>) -> bool {
    match layout {
        ChannelLayout::Gray => {
            for &g in src {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            true
        }
        ChannelLayout::GrayAlpha => {
            for px in src.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            true
        }
        ChannelLayout::Rgb => {
            for px in src.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            true
        }
        _ => false,
    }
}

fn normalize_to_rgba8(img: DecodedImage, budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    if img.spec.format == PixelFormat::RGBA8 {
        return Ok(img);
    }
    let spec = rgba8_spec_from(&img.spec)?;
    budget.check_spec(&spec)?;
    let out_len = spec.buffer_bytes()?;
    let in_len = img.data.len() as u64;
    budget.check_alloc_bytes(in_len.saturating_add(out_len as u64))?;

    let mut out = Vec::with_capacity(out_len);
    match (img.spec.format.sample_type, img.spec.format.layout) {
        (SampleType::U8, layout) if expand_u8_to_rgba8(layout, &img.data, &mut out) => {}
        (SampleType::U16, layout) => {
            let to8 = |b: &[u8]| -> u8 {
                let v = u16::from_ne_bytes([b[0], b[1]]);
                ((u32::from(v) * 255 + 32_767) / 65_535) as u8
            };
            match layout {
                ChannelLayout::Gray => {
                    for px in img.data.as_chunks::<2>().0 {
                        let g = to8(px);
                        out.extend_from_slice(&[g, g, g, 255]);
                    }
                }
                ChannelLayout::GrayAlpha => {
                    for px in img.data.as_chunks::<4>().0 {
                        let g = to8(&px[0..2]);
                        out.extend_from_slice(&[g, g, g, to8(&px[2..4])]);
                    }
                }
                ChannelLayout::Rgb => {
                    for px in img.data.as_chunks::<6>().0 {
                        out.extend_from_slice(&[
                            to8(&px[0..2]),
                            to8(&px[2..4]),
                            to8(&px[4..6]),
                            255,
                        ]);
                    }
                }
                ChannelLayout::Rgba => {
                    for px in img.data.as_chunks::<8>().0 {
                        out.extend_from_slice(&[
                            to8(&px[0..2]),
                            to8(&px[2..4]),
                            to8(&px[4..6]),
                            to8(&px[6..8]),
                        ]);
                    }
                }
                other => {
                    return Err(ImgError::unsupported(
                        format!("unsupported PNG-in-ICO U16 layout {other:?}"),
                        None,
                    ));
                }
            }
        }
        (st, layout) => {
            return Err(ImgError::unsupported(
                format!("unsupported PNG-in-ICO format {st:?} {layout:?}"),
                None,
            ));
        }
    }
    DecodedImage::new(spec, img.capabilities, out)
}

/// Decode the highest-scoring entry of an ICO container into `PixelFormat::RGBA8`.
///
/// Ranks entries by `(bits_per_pixel, width * height)` (matching `image` 0.25). Use
/// [`decode_ico_entries`] to decode every entry in directory order.
pub fn decode_ico(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_ico_preflighted(src, budget, &report, false)
}

pub(crate) fn decode_ico_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    let (mut cur, count, dir_end) = parse_ico_header(src, budget, report)?;
    let src_len = src.len() as u64;
    let mut best = parse_ico_entry(&mut cur, dir_end, src_len, true, budget)?;
    let mut best_score = (
        best.bits_per_pixel,
        u64::from(best.width) * u64::from(best.height),
    );
    for _ in 1..count {
        let entry = parse_ico_entry(&mut cur, dir_end, src_len, true, budget)?;
        let score = (
            entry.bits_per_pixel,
            u64::from(entry.width) * u64::from(entry.height),
        );
        if score > best_score {
            best = entry;
            best_score = score;
        }
    }
    decode_ico_entry(src, best, budget, simd_enabled)
}

/// Decode all entries of an ICO container in directory order into `PixelFormat::RGBA8`,
/// enforcing cumulative output size against [`ResourceBudget::max_live_bytes`].
pub fn decode_ico_entries(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<DecodedImage>> {
    let entries = read_ico_directory(src, budget)?;
    let mut cumulative_bytes = 0u64;
    let mut images = Vec::with_capacity(entries.len());
    for entry in entries {
        let remaining = budget.max_live_bytes.saturating_sub(cumulative_bytes);
        if remaining == 0 {
            return Err(ImgError::budget_exceeded(
                libimg_core::BudgetKind::LiveBytes,
                budget.max_live_bytes,
                cumulative_bytes.saturating_add(1),
            ));
        }
        let mut entry_budget = budget.clone();
        entry_budget.max_live_bytes = remaining;
        let entry_est = u64::from(entry.width) * u64::from(entry.height) * 4;
        let est_total = cumulative_bytes.saturating_add(entry_est);
        if est_total > 64 * 1024 {
            budget.check_decompressed_ratio(src.len() as u64, est_total)?;
        }
        let img = decode_ico_entry(src, entry, &entry_budget, false)?;
        cumulative_bytes = cumulative_bytes
            .checked_add(img.data.len() as u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "ico_cumulative_bytes",
                    Some(cumulative_bytes),
                    Some(img.data.len() as u64),
                )
            })?;
        budget.check_alloc_bytes(cumulative_bytes)?;
        if cumulative_bytes > 64 * 1024 {
            budget.check_decompressed_ratio(src.len() as u64, cumulative_bytes)?;
        }
        images.push(img);
    }
    Ok(images)
}

fn encode_png_for_ico(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    if spec.format.layout == ChannelLayout::Rgba {
        return encode_png(spec, data);
    }
    if !matches!(
        spec.format.layout,
        ChannelLayout::Gray | ChannelLayout::GrayAlpha | ChannelLayout::Rgb
    ) {
        return Err(ImgError::unsupported(
            format!(
                "ICO encoder does not support channel layout {:?}",
                spec.format.layout
            ),
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "ICO PNG encoder input byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    let rgba_spec = rgba8_spec_from(spec)?;
    let mut rgba = Vec::with_capacity(rgba_spec.buffer_bytes()?);
    let expanded = expand_u8_to_rgba8(spec.format.layout, data, &mut rgba);
    debug_assert!(expanded);
    encode_png(&rgba_spec, &rgba)
}

/// Encode a single interleaved `U8` image (`1..=256` per side) as a PNG-backed ICO file.
pub fn encode_ico(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    encode_ico_entries(&[IcoEntryInput {
        spec,
        data,
        payload: IcoPayloadFormat::Png,
    }])
}

/// Encode one or more interleaved `U8` images (`1..=256` per side) into a multi-entry ICO file.
pub fn encode_ico_entries(entries: &[IcoEntryInput<'_>]) -> ImgResult<Vec<u8>> {
    if entries.is_empty() {
        return Err(ImgError::malformed(
            "ICO encoder requires at least one entry",
            None,
        ));
    }
    let count = u16::try_from(entries.len()).map_err(|_| {
        ImgError::malformed_bounds(
            "ICO entry count exceeds 65535",
            None,
            u64::from(u16::MAX),
            entries.len() as u64,
        )
    })?;

    let mut payloads = Vec::with_capacity(entries.len());
    let mut total_payload = 0u64;
    for entry in entries {
        let spec = entry.spec;
        if spec.width == 0 || spec.height == 0 || spec.width > 256 || spec.height > 256 {
            return Err(ImgError::malformed_bounds(
                format!(
                    "ICO entry dimensions {}x{} must be within 1..=256",
                    spec.width, spec.height
                ),
                None,
                256,
                u64::from(spec.width.max(spec.height)),
            ));
        }
        if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
            return Err(ImgError::unsupported(
                format!(
                    "ICO encoder requires interleaved U8 pixels, got {:?} (planar={})",
                    spec.format.sample_type, spec.format.is_planar
                ),
                None,
            ));
        }
        // Windows ICO requires embedded PNG payloads to be 32-bpp RGBA (matching BMP DIB output
        // and strict decoders such as `image` 0.25); keep existing RGBA8 input bytes unchanged.
        let bpp: u16 = 32;
        let encoded = match entry.payload {
            IcoPayloadFormat::Png => encode_png_for_ico(spec, entry.data)?,
            IcoPayloadFormat::Bmp => encode_bmp_dib_for_ico(spec, entry.data)?,
        };
        total_payload = total_payload
            .checked_add(encoded.len() as u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "ico_encode_payload_total",
                    Some(total_payload),
                    Some(encoded.len() as u64),
                )
            })?;
        payloads.push((spec.width, spec.height, bpp, encoded));
    }

    let dir_bytes = 6u64 + u64::from(count) * 16;
    let total_bytes = dir_bytes.checked_add(total_payload).ok_or_else(|| {
        ImgError::overflow("ico_encode_total", Some(dir_bytes), Some(total_payload))
    })?;
    let total_u32 = u32::try_from(total_bytes)
        .map_err(|_| ImgError::overflow("ico_encode_total_u32", Some(total_bytes), None))?;

    let mut out = Vec::with_capacity(total_u32 as usize);
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // type = ICO
    out.extend_from_slice(&count.to_le_bytes());

    let mut offset = dir_bytes as u32;
    for (w, h, bpp, data) in &payloads {
        let w_byte = if *w == 256 { 0u8 } else { *w as u8 };
        let h_byte = if *h == 256 { 0u8 } else { *h as u8 };
        let len = data.len() as u32;
        out.push(w_byte);
        out.push(h_byte);
        out.push(0); // color_count (0 = >= 256 / no palette)
        out.push(0); // reserved
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&bpp.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += len;
    }
    for (_, _, _, data) in payloads {
        out.extend_from_slice(&data);
    }
    Ok(out)
}
