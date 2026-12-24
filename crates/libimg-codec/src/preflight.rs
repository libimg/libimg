use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_io::{ByteSource, CycleGuard, SafeCursor};
use serde::{Deserialize, Serialize};

/// Bounded header window read from non-slice [`ByteSource`] implementations during preflight.
pub const PREFLIGHT_HEADER_WINDOW: usize = 64 * 1024;

/// Identified container family during adversarial header preflight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContainerKind {
    Png,
    Jpeg,
    Tiff,
    Gif,
    Webp,
    Isobmff,
    OpenExr,
    Jxl,
    Pnm,
    Qoi,
    Unknown,
}

/// Summary produced by [`check_container_preflight`] without allocating pixel buffers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub container: ContainerKind,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub estimated_live_bytes: u64,
    pub frames: u32,
    pub progressive_scans: u32,
    pub metadata_bytes: u64,
    pub chunks_or_boxes_inspected: u64,
}

/// Inspect a container byte slice using [`SafeCursor`], [`CycleGuard`], and [`ResourceBudget`]
/// before any decoder allocates pixel, coefficient, or metadata buffers.
///
/// Enforces adversarial bomb classes `B1–B10` in `< 100 µs` and `< 64 KiB` live memory.
pub fn check_container_preflight(
    src: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    check_container_prefix_preflight(src, true, budget)
}

/// Inspect either a complete container (`is_complete = true`) or a leading header window
/// (`is_complete = false`) using [`SafeCursor`], [`CycleGuard`], and [`ResourceBudget`].
///
/// When `is_complete` is `false`, header dimensions, live byte budgets, chunk limits, and
/// cycle checks are enforced on everything inside `src`, while EOF/trailing-marker checks are
/// deferred until the full payload is assembled.
pub fn check_container_prefix_preflight(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    budget.validate()?;
    if src.is_empty() {
        return Err(ImgError::malformed("empty input buffer", Some(0)));
    }
    budget.check_bytes_read(src.len() as u64)?;

    let container = sniff_container(src);
    match container {
        ContainerKind::Png => preflight_png(src, is_complete, budget),
        ContainerKind::Jpeg => preflight_jpeg(src, is_complete, budget),
        ContainerKind::Tiff => preflight_tiff(src, is_complete, budget),
        ContainerKind::Gif => preflight_gif(src, is_complete, budget),
        ContainerKind::Webp => preflight_webp(src, is_complete, budget),
        ContainerKind::Isobmff => preflight_isobmff(src, is_complete, budget),
        ContainerKind::OpenExr => preflight_openexr(src, is_complete, budget),
        ContainerKind::Jxl => preflight_jxl(src, is_complete, budget),
        ContainerKind::Pnm => preflight_pnm(src, is_complete, budget),
        ContainerKind::Qoi => preflight_qoi(src, is_complete, budget),
        ContainerKind::Unknown => Ok(PreflightReport {
            container: ContainerKind::Unknown,
            width: None,
            height: None,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes: 0,
            chunks_or_boxes_inspected: 0,
        }),
    }
}

/// Bounded preflight over an arbitrary [`ByteSource`].
///
/// Uses zero-copy `as_slice()` when resident, or reads at most [`PREFLIGHT_HEADER_WINDOW`] bytes
/// (clamped to `budget.max_bytes_read`) before any full-stream fetch.
pub fn check_source_preflight<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    budget.validate()?;
    if let Some(total) = source.len() {
        if total == 0 {
            return Err(ImgError::malformed("empty byte source", Some(0)));
        }
        budget.check_bytes_read(total)?;
    }
    if let Some(slice) = source.as_slice() {
        return check_container_prefix_preflight(slice, true, budget);
    }
    let window_cap = usize::try_from(budget.max_bytes_read.min(PREFLIGHT_HEADER_WINDOW as u64))
        .unwrap_or(PREFLIGHT_HEADER_WINDOW);
    let to_read = source.len().map_or(window_cap, |n| {
        usize::try_from(n).unwrap_or(window_cap).min(window_cap)
    });
    let mut buf = vec![0u8; to_read];
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = source.read_at(filled as u64, &mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    buf.truncate(filled);
    let is_complete =
        filled < window_cap || source.len().is_some_and(|total| (filled as u64) >= total);
    check_container_prefix_preflight(&buf, is_complete, budget)
}

/// Identify container family from leading magic bytes without panicking on short slices.
pub fn sniff_container(head: &[u8]) -> ContainerKind {
    if head.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        ContainerKind::Png
    } else if head.starts_with(&[0xFF, 0xD8]) {
        ContainerKind::Jpeg
    } else if head.starts_with(b"II\x2A\x00")
        || head.starts_with(b"MM\x00\x2A")
        || head.starts_with(b"II\x2B\x00")
        || head.starts_with(b"MM\x00\x2B")
    {
        ContainerKind::Tiff
    } else if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        ContainerKind::Gif
    } else if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WEBP" {
        ContainerKind::Webp
    } else if head.starts_with(&[0xFF, 0x0A])
        || head.starts_with(&[
            0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
        ])
    {
        ContainerKind::Jxl
    } else if head.len() >= 12 && &head[4..8] == b"ftyp" {
        ContainerKind::Isobmff
    } else if head.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
        ContainerKind::OpenExr
    } else if head.starts_with(b"qoif") {
        ContainerKind::Qoi
    } else if matches!(head.get(..2), Some([b'P', b'1'..=b'7']))
        && head.get(2).is_some_and(|b| b.is_ascii_whitespace())
    {
        ContainerKind::Pnm
    } else {
        ContainerKind::Unknown
    }
}

fn preflight_png(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let sig = cur.read_array::<8>()?;
    if sig != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Err(ImgError::malformed("invalid PNG signature", Some(0)));
    }

    let ihdr_len = cur.read_u32_be()?;
    let ihdr_type = cur.read_array::<4>()?;
    if &ihdr_type != b"IHDR" || ihdr_len != 13 {
        return Err(ImgError::malformed(
            "PNG must start with 13-byte IHDR chunk",
            Some(8),
        ));
    }
    let width = cur.read_u32_be()?;
    let height = cur.read_u32_be()?;
    let bit_depth = cur.read_u8()?;
    let color_type = cur.read_u8()?;
    let compression = cur.read_u8()?;
    let filter = cur.read_u8()?;
    let interlace = cur.read_u8()?;
    let _ihdr_crc = cur.read_u32_be()?;

    if compression != 0 || filter != 0 || interlace > 1 {
        return Err(ImgError::malformed(
            "invalid PNG IHDR compression/filter/interlace method",
            Some(8),
        ));
    }

    let samples_per_pixel: u64 = match (color_type, bit_depth) {
        (0, 1 | 2 | 4 | 8 | 16) => 1,
        (2, 8 | 16) => 3,
        (3, 1 | 2 | 4 | 8) => 1,
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => {
            return Err(ImgError::malformed(
                format!("invalid PNG color_type={color_type} bit_depth={bit_depth}"),
                Some(8),
            ));
        }
    };

    budget.check_dimensions(width, height)?;

    // Account for expanded RGBA/RGB/Gray decoded buffer and raw filtered scanlines.
    let decoded_channels: u64 = match color_type {
        0 => 1,
        2 => 3,
        3 => 4, // worst-case RGBA with tRNS
        4 => 2,
        6 => 4,
        _ => 4,
    };
    let sample_bytes: u64 = if bit_depth == 16 { 2 } else { 1 };
    let decoded_live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(decoded_channels))
        .and_then(|c| c.checked_mul(sample_bytes))
        .ok_or_else(|| {
            ImgError::overflow(
                "png_decoded_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(decoded_live_bytes)?;

    let bits_per_pixel = samples_per_pixel
        .checked_mul(u64::from(bit_depth))
        .ok_or_else(|| {
            ImgError::overflow(
                "png_bpp",
                Some(samples_per_pixel),
                Some(u64::from(bit_depth)),
            )
        })?;
    let raw_row_bits = u64::from(width)
        .checked_mul(bits_per_pixel)
        .ok_or_else(|| {
            ImgError::overflow("png_row_bits", Some(u64::from(width)), Some(bits_per_pixel))
        })?;
    let raw_row_bytes = raw_row_bits
        .div_ceil(8)
        .checked_add(1)
        .ok_or_else(|| ImgError::overflow("png_row_bytes", Some(raw_row_bits), Some(1)))?;
    let raw_uncompressed_bytes = raw_row_bytes
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            ImgError::overflow(
                "png_raw_bytes",
                Some(raw_row_bytes),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(raw_uncompressed_bytes)?;

    let mut chunk_steps: u64 = 1; // IHDR counted above
    let mut non_data_chunks: u32 = 0;

    let mut idat_bytes = 0u64;
    let mut fdat_bytes = 0u64;
    let mut metadata_bytes = 0u64;
    let mut declared_frames: Option<u32> = None;
    let mut fctl_frames = 0u32;
    let mut saw_iend = false;

    while !cur.is_empty() {
        if !is_complete && cur.remaining() < 8 {
            break;
        }
        let chunk_offset = cur.stream_offset();
        chunk_steps = chunk_steps.saturating_add(1);
        let chunk_len = cur.read_u32_be()?;
        let chunk_type = cur.read_array::<4>()?;
        let chunk_len_u64 = u64::from(chunk_len);
        budget.check_chunk_bytes(chunk_len_u64)?;

        let is_data_chunk = matches!(&chunk_type, b"IDAT" | b"fdAT") && chunk_len > 0;
        if !is_data_chunk {
            non_data_chunks = non_data_chunks.saturating_add(1);
            budget.check_ifd_entries(non_data_chunks)?;
        }

        let chunk_len_usize = usize::try_from(chunk_len)
            .map_err(|_| ImgError::overflow("png_chunk_len_usize", Some(chunk_len_u64), None))?;
        let payload_and_crc = chunk_len_usize
            .checked_add(4)
            .ok_or_else(|| ImgError::overflow("png_chunk_crc", Some(chunk_len_u64), Some(4)))?;
        if cur.remaining() < payload_and_crc {
            if !is_complete {
                break;
            }
            return Err(ImgError::malformed_bounds(
                "truncated PNG chunk payload",
                Some(chunk_offset),
                payload_and_crc as u64,
                cur.remaining() as u64,
            ));
        }

        let mut payload = cur.sub_cursor(chunk_len_usize)?;
        let _crc = cur.read_u32_be()?;

        match &chunk_type {
            b"IDAT" => {
                idat_bytes = idat_bytes.checked_add(chunk_len_u64).ok_or_else(|| {
                    ImgError::overflow("png_idat_bytes", Some(idat_bytes), Some(chunk_len_u64))
                })?;
            }
            b"fdAT" => {
                if chunk_len < 4 {
                    return Err(ImgError::malformed(
                        "APNG fdAT chunk shorter than 4-byte sequence number",
                        Some(chunk_offset),
                    ));
                }
                let data_bytes = chunk_len_u64 - 4;
                fdat_bytes = fdat_bytes.checked_add(data_bytes).ok_or_else(|| {
                    ImgError::overflow("png_fdat_bytes", Some(fdat_bytes), Some(data_bytes))
                })?;
            }
            b"acTL" => {
                if chunk_len != 8 {
                    return Err(ImgError::malformed(
                        "APNG acTL chunk must be 8 bytes",
                        Some(chunk_offset),
                    ));
                }
                let num_frames = payload.read_u32_be()?;
                let _num_plays = payload.read_u32_be()?;
                if num_frames == 0 {
                    return Err(ImgError::malformed(
                        "APNG acTL num_frames must be >= 1",
                        Some(chunk_offset),
                    ));
                }
                budget.check_frames(num_frames)?;
                declared_frames = Some(num_frames);
            }
            b"fcTL" => {
                if chunk_len != 26 {
                    return Err(ImgError::malformed(
                        "APNG fcTL chunk must be 26 bytes",
                        Some(chunk_offset),
                    ));
                }
                let _seq = payload.read_u32_be()?;
                let fw = payload.read_u32_be()?;
                let fh = payload.read_u32_be()?;
                let x_off = payload.read_u32_be()?;
                let y_off = payload.read_u32_be()?;
                let _delay_num = payload.read_u16_be()?;
                let _delay_den = payload.read_u16_be()?;
                let _dispose = payload.read_u8()?;
                let _blend = payload.read_u8()?;
                if fw == 0
                    || fh == 0
                    || x_off.checked_add(fw).is_none_or(|end_x| end_x > width)
                    || y_off.checked_add(fh).is_none_or(|end_y| end_y > height)
                {
                    return Err(ImgError::malformed(
                        "APNG fcTL frame rectangle out of canvas bounds",
                        Some(chunk_offset),
                    ));
                }
                fctl_frames = fctl_frames.saturating_add(1);
                budget.check_frames(fctl_frames)?;
            }
            b"IEND" => {
                if chunk_len != 0 {
                    return Err(ImgError::malformed(
                        "PNG IEND chunk must be empty",
                        Some(chunk_offset),
                    ));
                }
                saw_iend = true;
                break;
            }
            other => {
                if other == b"iCCP" {
                    validate_png_iccp_header(&mut payload, chunk_offset, budget)?;
                }
                metadata_bytes = metadata_bytes.checked_add(chunk_len_u64).ok_or_else(|| {
                    ImgError::overflow(
                        "png_metadata_bytes",
                        Some(metadata_bytes),
                        Some(chunk_len_u64),
                    )
                })?;
                budget.check_metadata_bytes(metadata_bytes)?;
            }
        }
    }

    let frames = declared_frames.unwrap_or(0).max(fctl_frames).max(1);
    budget.check_frames(frames)?;
    let per_frame_live = decoded_live_bytes.max(raw_uncompressed_bytes);
    let total_live_bytes = if frames > 1 {
        per_frame_live
            .checked_mul(u64::from(frames))
            .ok_or_else(|| {
                ImgError::overflow(
                    "png_apng_live_bytes",
                    Some(per_frame_live),
                    Some(u64::from(frames)),
                )
            })?
    } else {
        per_frame_live
    };
    budget.check_alloc_bytes(total_live_bytes)?;

    if is_complete {
        if !saw_iend {
            return Err(ImgError::malformed(
                "truncated PNG missing IEND",
                Some(src.len() as u64),
            ));
        }
        if idat_bytes == 0 {
            return Err(ImgError::malformed("PNG missing IDAT payload", Some(8)));
        }
        // Enforce B1 high-ratio DEFLATE bomb guard separately on frame-0 IDAT and extra APNG fdAT frames
        // so a 100 B frame-0 IDAT bomb cannot be diluted by a large frame-1 fdAT payload.
        if raw_uncompressed_bytes > 64 * 1024 {
            budget.check_decompressed_ratio(idat_bytes, raw_uncompressed_bytes)?;
        }
        if fdat_bytes > 0 && frames > 1 {
            let remaining_raw = raw_uncompressed_bytes
                .checked_mul(u64::from(frames - 1))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "png_fdat_raw_bytes",
                        Some(raw_uncompressed_bytes),
                        Some(u64::from(frames - 1)),
                    )
                })?;
            if remaining_raw > 64 * 1024 {
                budget.check_decompressed_ratio(fdat_bytes, remaining_raw)?;
            }
        }
    }

    Ok(PreflightReport {
        container: ContainerKind::Png,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: total_live_bytes,
        frames,
        progressive_scans: 0,
        metadata_bytes,
        chunks_or_boxes_inspected: chunk_steps,
    })
}

fn validate_png_iccp_header(
    payload: &mut SafeCursor<'_>,
    chunk_offset: u64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    // PNG iCCP: 1..=79 byte Latin-1 profile name + NUL + 1-byte compression method (0 = zlib) + stream.
    let mut name_len = 0usize;
    let mut found_nul = false;
    for _ in 0..80 {
        if payload.is_empty() {
            break;
        }
        let b = payload.read_u8()?;
        if b == 0 {
            found_nul = true;
            break;
        }
        name_len += 1;
    }
    if !found_nul || name_len == 0 || payload.is_empty() {
        return Err(ImgError::malformed(
            "invalid PNG iCCP profile name or missing compression method",
            Some(chunk_offset),
        ));
    }
    let compression = payload.read_u8()?;
    if compression != 0 {
        return Err(ImgError::malformed(
            format!("unsupported PNG iCCP compression method {compression}"),
            Some(chunk_offset),
        ));
    }
    let zslice = payload.remaining_slice();
    #[cfg(feature = "png")]
    if !zslice.is_empty() {
        use std::io::Read;
        // ICC.1 / ISO 15076-1 headers are 128 bytes; shorter test payloads are not ICC headers.
        let mut dec = flate2::read::ZlibDecoder::new(zslice).take(128);
        let mut hdr = [0u8; 128];
        let mut read_len = 0usize;
        while read_len < hdr.len() {
            match dec.read(&mut hdr[read_len..]) {
                Ok(0) => break,
                Ok(n) => read_len += n,
                Err(_) => break,
            }
        }
        if read_len > 0 {
            budget.check_metadata_bytes(read_len as u64)?;
        }
        if read_len >= 128 {
            let declared_icc_bytes =
                u64::from(u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]));
            budget.check_metadata_bytes(declared_icc_bytes)?;
        }
    }
    #[cfg(not(feature = "png"))]
    let _ = (zslice, budget);
    Ok(())
}

fn preflight_jpeg(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    if cur.read_u8()? != 0xFF || cur.read_u8()? != 0xD8 {
        return Err(ImgError::malformed("invalid JPEG SOI marker", Some(0)));
    }

    let mut marker_steps: u64 = 0;
    let mut non_rst_markers: u32 = 0;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut components: Option<u8> = None;
    let mut max_v_samp: u32 = 1;
    let mut is_progressive = false;
    let mut scans = 0u32;
    let mut metadata_bytes = 0u64;
    let mut saw_eoi = false;

    while !cur.is_empty() {
        let marker_offset = cur.stream_offset();
        // Skip 0xFF marker fill bytes safely, bounded by remaining slice length.
        let mut b = cur.read_u8()?;
        if b != 0xFF {
            return Err(ImgError::malformed(
                format!("expected JPEG marker 0xFF, got 0x{b:02X}"),
                Some(marker_offset),
            ));
        }
        while b == 0xFF {
            if cur.is_empty() {
                if !is_complete {
                    break;
                }
                return Err(ImgError::malformed(
                    "truncated JPEG marker stream",
                    Some(cur.stream_offset()),
                ));
            }
            b = cur.read_u8()?;
        }
        if b == 0xFF {
            break;
        }

        let marker = b;
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) || marker == 0xD8 {
            continue;
        }
        if marker == 0xD9 {
            saw_eoi = true;
            break;
        }

        marker_steps = marker_steps.saturating_add(1);
        non_rst_markers = non_rst_markers.saturating_add(1);
        budget.check_ifd_entries(non_rst_markers)?;
        if !is_complete && cur.remaining() < 2 {
            break;
        }
        let seg_len = cur.read_u16_be()?;
        if seg_len < 2 {
            return Err(ImgError::malformed_bounds(
                "JPEG marker segment length < 2",
                Some(marker_offset),
                2,
                u64::from(seg_len),
            ));
        }
        let payload_len = usize::from(seg_len - 2);
        if !is_complete && cur.remaining() < payload_len {
            break;
        }
        let mut seg = cur.sub_cursor(payload_len)?;

        // SOF0..=SOF15 excluding DHT(0xC4), JPG(0xC8), DAC(0xCC)
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            if payload_len < 6 {
                return Err(ImgError::malformed(
                    "truncated JPEG SOF segment",
                    Some(marker_offset),
                ));
            }
            let precision = seg.read_u8()?;
            if !matches!(precision, 8 | 12 | 16) {
                return Err(ImgError::malformed(
                    format!("unsupported JPEG SOF precision {precision}"),
                    Some(marker_offset),
                ));
            }
            let h = u32::from(seg.read_u16_be()?);
            let w = u32::from(seg.read_u16_be()?);
            let comps = seg.read_u8()?;
            if comps == 0 || comps > 4 {
                return Err(ImgError::malformed(
                    format!("invalid JPEG component count {comps}"),
                    Some(marker_offset),
                ));
            }
            let expected_len = 6usize + 3usize * usize::from(comps);
            if payload_len != expected_len {
                return Err(ImgError::malformed_bounds(
                    "JPEG SOF payload length mismatch",
                    Some(marker_offset),
                    expected_len as u64,
                    payload_len as u64,
                ));
            }
            let mut hv_sum = 0u16;
            let mut sof_max_v = 1u32;
            for _ in 0..comps {
                let _cid = seg.read_u8()?;
                let hv = seg.read_u8()?;
                let h_samp = hv >> 4;
                let v_samp = hv & 0x0F;
                if !(1..=4).contains(&h_samp) || !(1..=4).contains(&v_samp) {
                    return Err(ImgError::malformed(
                        "invalid JPEG component sampling factor",
                        Some(marker_offset),
                    ));
                }
                hv_sum = hv_sum.saturating_add(u16::from(h_samp) * u16::from(v_samp));
                sof_max_v = sof_max_v.max(u32::from(v_samp));
                let _qt = seg.read_u8()?;
            }
            if comps > 1 && hv_sum > 10 {
                return Err(ImgError::malformed(
                    format!("JPEG MCU sampling factor sum {hv_sum} exceeds ITU-T T.81 limit 10"),
                    Some(marker_offset),
                ));
            }
            budget.check_dimensions(w, h)?;
            is_progressive = matches!(marker, 0xC2 | 0xC6 | 0xCA | 0xCE);
            width = Some(w);
            height = Some(h);
            components = Some(comps);
            max_v_samp = sof_max_v;
        } else if marker == 0xDD {
            if payload_len != 2 {
                return Err(ImgError::malformed(
                    "JPEG DRI marker segment must have length 4",
                    Some(marker_offset),
                ));
            }
            let _dri = seg.read_u16_be()?;
        } else if (0xE0..=0xEF).contains(&marker) || marker == 0xFE {
            metadata_bytes = metadata_bytes
                .checked_add(payload_len as u64)
                .ok_or_else(|| {
                    ImgError::overflow(
                        "jpeg_metadata_bytes",
                        Some(metadata_bytes),
                        Some(payload_len as u64),
                    )
                })?;
            budget.check_metadata_bytes(metadata_bytes)?;
        } else if marker == 0xDA {
            // SOS: validate scan count against max_scans (B3).
            if payload_len < 4 {
                return Err(ImgError::malformed(
                    "truncated JPEG SOS header",
                    Some(marker_offset),
                ));
            }
            let ns = seg.read_u8()?;
            let expected_sos = 1usize + 2usize * usize::from(ns) + 3usize;
            if ns == 0 || payload_len != expected_sos || components.is_some_and(|c| ns > c) {
                return Err(ImgError::malformed(
                    "invalid JPEG SOS component count/length",
                    Some(marker_offset),
                ));
            }
            scans = scans.saturating_add(1);
            budget.check_scans(scans)?;

            // Advance through byte-stuffed entropy stream until next non-stuffed, non-RST marker.
            let rem = cur.remaining_slice();
            let mut idx = 0usize;
            let mut found_next_marker = false;
            while idx < rem.len() {
                if let Some(rel) = rem[idx..].iter().position(|&byte| byte == 0xFF) {
                    let ff_pos = idx + rel;
                    let mut after = ff_pos + 1;
                    while after < rem.len() && rem[after] == 0xFF {
                        after += 1;
                    }
                    if after >= rem.len() {
                        // Trailing 0xFF at EOF: leave cursor at ff_pos so loop detects truncation/EOF.
                        cur.skip(ff_pos)?;
                        found_next_marker = true;
                        break;
                    }
                    let next_byte = rem[after];
                    if next_byte == 0x00 || (0xD0..=0xD7).contains(&next_byte) {
                        idx = after + 1;
                        continue;
                    }
                    cur.skip(ff_pos)?;
                    found_next_marker = true;
                    break;
                } else {
                    break;
                }
            }
            if !found_next_marker {
                if !is_complete {
                    break;
                }
                return Err(ImgError::malformed(
                    "truncated JPEG entropy scan missing EOI",
                    Some(src.len() as u64),
                ));
            }
        }
    }

    if !is_complete && (width.is_none() || height.is_none() || components.is_none()) {
        return Ok(PreflightReport {
            container: ContainerKind::Jpeg,
            width,
            height,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: scans,
            metadata_bytes,
            chunks_or_boxes_inspected: marker_steps,
        });
    }

    let (Some(w), Some(h), Some(comps)) = (width, height, components) else {
        return Err(ImgError::malformed(
            "JPEG missing SOF header",
            Some(src.len() as u64),
        ));
    };
    if is_complete && (scans == 0 || !saw_eoi) {
        return Err(ImgError::malformed(
            "truncated JPEG missing SOS or EOI",
            Some(src.len() as u64),
        ));
    }

    let out_comps = if comps == 1 { 1u64 } else { 3u64 };
    let mut estimated_live = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|px| px.checked_mul(out_comps))
        .ok_or_else(|| {
            ImgError::overflow("jpeg_output_bytes", Some(u64::from(w)), Some(u64::from(h)))
        })?;

    let padded_w = u64::from(w.div_ceil(8))
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("jpeg_mcu_w", Some(u64::from(w)), Some(8)))?;
    let padded_h = u64::from(h.div_ceil(8))
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("jpeg_mcu_h", Some(u64::from(h)), Some(8)))?;
    // Account for MCU IDCT strip + YCbCr/chroma-upsample scratch per row strip.
    let mcu_strip_h = u64::from(max_v_samp).saturating_mul(8);
    let mcu_scratch_bytes = padded_w
        .checked_mul(mcu_strip_h)
        .and_then(|px| px.checked_mul(u64::from(comps).saturating_mul(2).saturating_add(out_comps)))
        .ok_or_else(|| ImgError::overflow("jpeg_mcu_scratch", Some(padded_w), Some(mcu_strip_h)))?;
    estimated_live = estimated_live
        .checked_add(mcu_scratch_bytes)
        .ok_or_else(|| {
            ImgError::overflow(
                "jpeg_live_plus_mcu",
                Some(estimated_live),
                Some(mcu_scratch_bytes),
            )
        })?;

    if is_progressive {
        let jcoef_bytes = padded_w
            .checked_mul(padded_h)
            .and_then(|px| px.checked_mul(u64::from(comps)))
            .and_then(|s| s.checked_mul(2))
            .ok_or_else(|| {
                ImgError::overflow("jpeg_jcoef_bytes", Some(padded_w), Some(padded_h))
            })?;
        estimated_live = estimated_live.checked_add(jcoef_bytes).ok_or_else(|| {
            ImgError::overflow(
                "jpeg_total_live_bytes",
                Some(estimated_live),
                Some(jcoef_bytes),
            )
        })?;
    }
    budget.check_alloc_bytes(estimated_live)?;

    Ok(PreflightReport {
        container: ContainerKind::Jpeg,
        width: Some(w),
        height: Some(h),
        estimated_live_bytes: estimated_live,
        frames: 1,
        progressive_scans: scans,
        metadata_bytes,
        chunks_or_boxes_inspected: marker_steps,
    })
}

fn preflight_tiff(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let endian = cur.read_array::<2>()?;
    let big_endian = match &endian {
        b"II" => false,
        b"MM" => true,
        _ => return Err(ImgError::malformed("invalid TIFF byte order", Some(0))),
    };

    let version = tiff_read_u16(&mut cur, big_endian)?;
    let is_bigtiff = match version {
        42 => false,
        43 => true,
        _ => {
            return Err(ImgError::malformed(
                format!("unsupported TIFF version {version}"),
                Some(2),
            ));
        }
    };

    let first_ifd = if is_bigtiff {
        let offset_size = tiff_read_u16(&mut cur, big_endian)?;
        let reserved = tiff_read_u16(&mut cur, big_endian)?;
        if offset_size != 8 || reserved != 0 {
            return Err(ImgError::malformed("invalid BigTIFF header", Some(4)));
        }
        tiff_read_u64(&mut cur, big_endian)?
    } else {
        u64::from(tiff_read_u32(&mut cur, big_endian)?)
    };
    if first_ifd == 0 {
        return Err(ImgError::malformed(
            "TIFF has null root IFD offset",
            Some(4),
        ));
    }
    if !is_complete && first_ifd >= src.len() as u64 {
        return Ok(PreflightReport {
            container: ContainerKind::Tiff,
            width: None,
            height: None,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes: 0,
            chunks_or_boxes_inspected: 0,
        });
    }

    let mut state = TiffScanState {
        src,
        is_complete,
        budget,
        big_endian,
        is_bigtiff,
        guard: CycleGuard::from_budget(budget),
        total_entries: 0,
        best_w: None,
        best_h: None,
        best_live: 0,
        metadata_bytes: 0,
        frames: 0,
    };

    scan_tiff_ifd_chain(&mut state, first_ifd, false)?;

    Ok(PreflightReport {
        container: ContainerKind::Tiff,
        width: state.best_w,
        height: state.best_h,
        estimated_live_bytes: state.best_live,
        frames: state.frames.max(1),
        progressive_scans: 0,
        metadata_bytes: state.metadata_bytes,
        chunks_or_boxes_inspected: state.guard.steps(),
    })
}

struct TiffScanState<'a> {
    src: &'a [u8],
    is_complete: bool,
    budget: &'a ResourceBudget,
    big_endian: bool,
    is_bigtiff: bool,
    guard: CycleGuard,
    total_entries: u32,
    best_w: Option<u32>,
    best_h: Option<u32>,
    best_live: u64,
    metadata_bytes: u64,
    frames: u32,
}

fn tiff_read_u16(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<u16> {
    if big_endian {
        cur.read_u16_be()
    } else {
        cur.read_u16_le()
    }
}

fn tiff_read_u32(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<u32> {
    if big_endian {
        cur.read_u32_be()
    } else {
        cur.read_u32_le()
    }
}

fn tiff_read_u64(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<u64> {
    if big_endian {
        cur.read_u64_be()
    } else {
        cur.read_u64_le()
    }
}

fn scan_tiff_ifd_chain(
    state: &mut TiffScanState<'_>,
    mut ifd_offset: u64,
    is_sub_ifd: bool,
) -> ImgResult<()> {
    let mut cur = SafeCursor::new(state.src);
    while ifd_offset != 0 {
        if !state.is_complete && ifd_offset >= state.src.len() as u64 {
            break;
        }
        if is_sub_ifd {
            state.guard.enter(ifd_offset)?;
        } else {
            state.guard.visit_offset(ifd_offset)?;
        }

        let res = scan_single_tiff_ifd(state, &mut cur, ifd_offset, is_sub_ifd);
        if is_sub_ifd {
            state.guard.leave();
        }
        ifd_offset = res?;
    }
    Ok(())
}

fn scan_single_tiff_ifd(
    state: &mut TiffScanState<'_>,
    cur: &mut SafeCursor<'_>,
    ifd_offset: u64,
    is_sub_ifd: bool,
) -> ImgResult<u64> {
    let off_usize = usize::try_from(ifd_offset)
        .map_err(|_| ImgError::overflow("tiff_ifd_offset", Some(ifd_offset), None))?;
    cur.seek(off_usize)?;

    let count_width = if state.is_bigtiff { 8usize } else { 2usize };
    if !state.is_complete && cur.remaining() < count_width {
        return Ok(0);
    }

    let entry_count = if state.is_bigtiff {
        let cnt = tiff_read_u64(cur, state.big_endian)?;
        u32::try_from(cnt).map_err(|_| {
            ImgError::budget_exceeded_at(
                BudgetKind::IfdEntries,
                u64::from(state.budget.max_ifd_entries),
                cnt,
                ifd_offset,
                "BigTIFF IFD entry count overflow",
            )
        })?
    } else {
        u32::from(tiff_read_u16(cur, state.big_endian)?)
    };

    state.total_entries = state
        .total_entries
        .checked_add(entry_count)
        .ok_or_else(|| {
            ImgError::overflow(
                "tiff_total_ifd_entries",
                Some(u64::from(state.total_entries)),
                Some(u64::from(entry_count)),
            )
        })?;
    state.budget.check_ifd_entries(state.total_entries)?;

    if !is_sub_ifd {
        state.frames = state.frames.saturating_add(1);
        state.budget.check_frames(state.frames)?;
    }

    let entry_wire_bytes = if state.is_bigtiff { 20usize } else { 12usize };
    let mut cur_w: Option<u32> = None;
    let mut cur_h: Option<u32> = None;
    let mut spp: u32 = 1;
    let mut bps: u32 = 8;
    let mut sub_ifds: Vec<u64> = Vec::new();

    for _ in 0..entry_count {
        if !state.is_complete && cur.remaining() < entry_wire_bytes {
            break;
        }
        let entry_off = cur.stream_offset();
        let tag = tiff_read_u16(cur, state.big_endian)?;
        let field_type = tiff_read_u16(cur, state.big_endian)?;
        let count = if state.is_bigtiff {
            tiff_read_u64(cur, state.big_endian)?
        } else {
            u64::from(tiff_read_u32(cur, state.big_endian)?)
        };
        let inline_cap: u64 = if state.is_bigtiff { 8 } else { 4 };
        let raw_val_bytes = if state.is_bigtiff {
            cur.read_array::<8>()?.to_vec()
        } else {
            cur.read_array::<4>()?.to_vec()
        };

        let type_size: u64 = match field_type {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 | 16 | 17 | 18 => 8,
            _ => 1,
        };
        let payload_bytes = count.checked_mul(type_size).ok_or_else(|| {
            ImgError::overflow("tiff_tag_payload_bytes", Some(count), Some(type_size))
        })?;

        let read_offset_u64 = || -> u64 {
            match (state.big_endian, state.is_bigtiff) {
                (true, true) => {
                    let arr: [u8; 8] = raw_val_bytes[..8].try_into().unwrap_or([0; 8]);
                    u64::from_be_bytes(arr)
                }
                (false, true) => {
                    let arr: [u8; 8] = raw_val_bytes[..8].try_into().unwrap_or([0; 8]);
                    u64::from_le_bytes(arr)
                }
                (true, false) => u64::from(u32::from_be_bytes([
                    raw_val_bytes[0],
                    raw_val_bytes[1],
                    raw_val_bytes[2],
                    raw_val_bytes[3],
                ])),
                (false, false) => u64::from(u32::from_le_bytes([
                    raw_val_bytes[0],
                    raw_val_bytes[1],
                    raw_val_bytes[2],
                    raw_val_bytes[3],
                ])),
            }
        };
        let read_inline_u64 = || -> u64 {
            match (field_type, state.big_endian, state.is_bigtiff) {
                (1 | 6, _, _) => u64::from(raw_val_bytes[0]),
                (3 | 8, true, _) => {
                    u64::from(u16::from_be_bytes([raw_val_bytes[0], raw_val_bytes[1]]))
                }
                (3 | 8, false, _) => {
                    u64::from(u16::from_le_bytes([raw_val_bytes[0], raw_val_bytes[1]]))
                }
                (16..=18, true, true) => {
                    let arr: [u8; 8] = raw_val_bytes[..8].try_into().unwrap_or([0; 8]);
                    u64::from_be_bytes(arr)
                }
                (16..=18, false, true) => {
                    let arr: [u8; 8] = raw_val_bytes[..8].try_into().unwrap_or([0; 8]);
                    u64::from_le_bytes(arr)
                }
                (_, true, _) => u64::from(u32::from_be_bytes([
                    raw_val_bytes[0],
                    raw_val_bytes[1],
                    raw_val_bytes[2],
                    raw_val_bytes[3],
                ])),
                (_, false, _) => u64::from(u32::from_le_bytes([
                    raw_val_bytes[0],
                    raw_val_bytes[1],
                    raw_val_bytes[2],
                    raw_val_bytes[3],
                ])),
            }
        };
        let read_dim_u32 = |kind: BudgetKind, limit: u32| -> ImgResult<u32> {
            let v = read_inline_u64();
            u32::try_from(v).map_err(|_| {
                ImgError::budget_exceeded_at(
                    kind,
                    u64::from(limit),
                    v,
                    entry_off,
                    "TIFF dimension exceeds u32",
                )
            })
        };

        let tiff_header_bytes: u64 = if state.is_bigtiff { 16 } else { 8 };
        let is_strip_or_tile_array = matches!(tag, 273 | 279 | 324 | 325);
        let is_subifd_ptr = matches!(tag, 330 | 34665 | 34853 | 40965);

        if is_strip_or_tile_array {
            state.budget.check_tile_count(count)?;
        }

        let mut out_of_line_in_window = true;
        if payload_bytes > inline_cap {
            let data_off = read_offset_u64();
            if data_off < tiff_header_bytes {
                return Err(ImgError::malformed_bounds(
                    format!("TIFF tag {tag} out-of-line offset overlaps TIFF header"),
                    Some(entry_off),
                    tiff_header_bytes,
                    data_off,
                ));
            }
            let end = data_off.checked_add(payload_bytes).ok_or_else(|| {
                ImgError::overflow("tiff_tag_offset_end", Some(data_off), Some(payload_bytes))
            })?;
            if end > state.src.len() as u64 {
                if !state.is_complete {
                    out_of_line_in_window = false;
                } else {
                    return Err(ImgError::malformed_bounds(
                        format!("TIFF tag {tag} payload exceeds file bounds"),
                        Some(entry_off),
                        state.src.len() as u64,
                        end,
                    ));
                }
            }
            if !is_strip_or_tile_array && !is_subifd_ptr {
                state.budget.check_metadata_bytes(payload_bytes)?;
                state.metadata_bytes =
                    state
                        .metadata_bytes
                        .checked_add(payload_bytes)
                        .ok_or_else(|| {
                            ImgError::overflow(
                                "tiff_metadata_bytes",
                                Some(state.metadata_bytes),
                                Some(payload_bytes),
                            )
                        })?;
                state.budget.check_metadata_bytes(state.metadata_bytes)?;
            }
        }

        match tag {
            256 => cur_w = Some(read_dim_u32(BudgetKind::Width, state.budget.max_width)?),
            257 => cur_h = Some(read_dim_u32(BudgetKind::Height, state.budget.max_height)?),
            258 => {
                if count == 1 {
                    bps = read_inline_u64().clamp(1, 64) as u32;
                } else if payload_bytes <= inline_cap {
                    let elems = count.min(inline_cap / type_size.max(1));
                    let mut max_bps = 1u32;
                    for i in 0..elems as usize {
                        let v = if type_size == 2 {
                            let off = i * 2;
                            if state.big_endian {
                                u32::from(u16::from_be_bytes([
                                    raw_val_bytes[off],
                                    raw_val_bytes[off + 1],
                                ]))
                            } else {
                                u32::from(u16::from_le_bytes([
                                    raw_val_bytes[off],
                                    raw_val_bytes[off + 1],
                                ]))
                            }
                        } else {
                            u32::from(raw_val_bytes[i])
                        };
                        max_bps = max_bps.max(v.clamp(1, 64));
                    }
                    bps = max_bps;
                } else if out_of_line_in_window && count <= 64 {
                    let off = usize::try_from(read_offset_u64())
                        .map_err(|_| ImgError::overflow("tiff_bps_table", None, None))?;
                    let mut bps_cur = SafeCursor::new(state.src);
                    bps_cur.seek(off)?;
                    let mut max_bps = 1u32;
                    for _ in 0..count {
                        let v = if type_size == 2 {
                            u32::from(tiff_read_u16(&mut bps_cur, state.big_endian)?)
                        } else {
                            u32::from(bps_cur.read_u8()?)
                        };
                        max_bps = max_bps.max(v.clamp(1, 64));
                    }
                    bps = max_bps;
                }
            }
            277 => spp = read_inline_u64().clamp(1, 64) as u32,
            330 | 34665 | 34853 | 40965 => {
                if count == 1 {
                    let sub_off = read_inline_u64();
                    if sub_off != 0 {
                        let projected = state
                            .total_entries
                            .saturating_add(u32::try_from(sub_ifds.len()).unwrap_or(u32::MAX))
                            .saturating_add(1);
                        state.budget.check_ifd_entries(projected)?;
                        sub_ifds.push(sub_off);
                    }
                } else if payload_bytes > inline_cap {
                    let projected = u64::from(state.total_entries)
                        .saturating_add(sub_ifds.len() as u64)
                        .saturating_add(count);
                    if count > u64::from(state.budget.max_ifd_entries)
                        || projected > u64::from(state.budget.max_ifd_entries)
                    {
                        return Err(ImgError::budget_exceeded_at(
                            BudgetKind::IfdEntries,
                            u64::from(state.budget.max_ifd_entries),
                            projected.max(count),
                            entry_off,
                            "too many SubIFD offsets",
                        ));
                    }
                    if out_of_line_in_window {
                        let off = usize::try_from(read_offset_u64())
                            .map_err(|_| ImgError::overflow("tiff_subifd_table", None, None))?;
                        let mut sub_cur = SafeCursor::new(state.src);
                        sub_cur.seek(off)?;
                        for _ in 0..count {
                            let sub_off = if type_size == 8 {
                                tiff_read_u64(&mut sub_cur, state.big_endian)?
                            } else {
                                u64::from(tiff_read_u32(&mut sub_cur, state.big_endian)?)
                            };
                            if sub_off != 0 {
                                sub_ifds.push(sub_off);
                            }
                        }
                    }
                }
            }
            51008 | 51009 | 51022 => {
                if payload_bytes >= 4 && payload_bytes > inline_cap && out_of_line_in_window {
                    let off = usize::try_from(read_offset_u64())
                        .map_err(|_| ImgError::overflow("dng_opcode_offset", None, None))?;
                    let mut op_cur = SafeCursor::new(state.src);
                    op_cur.seek(off)?;
                    let opcode_count = op_cur.read_u32_be()?;
                    let min_needed = u64::from(opcode_count)
                        .checked_mul(16)
                        .and_then(|v| v.checked_add(4))
                        .ok_or_else(|| {
                            ImgError::overflow(
                                "dng_opcode_count",
                                Some(u64::from(opcode_count)),
                                Some(16),
                            )
                        })?;
                    if min_needed > payload_bytes {
                        return Err(ImgError::malformed_bounds(
                            "DNG OpcodeList opcode_count exceeds tag payload size",
                            Some(off as u64),
                            payload_bytes,
                            min_needed,
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    if let (Some(w), Some(h)) = (cur_w, cur_h) {
        state.budget.check_dimensions(w, h)?;
        let sample_bytes = u64::from(bps).div_ceil(8);
        let live = u64::from(w)
            .checked_mul(u64::from(h))
            .and_then(|px| px.checked_mul(u64::from(spp)))
            .and_then(|c| c.checked_mul(sample_bytes))
            .ok_or_else(|| {
                ImgError::overflow("tiff_live_bytes", Some(u64::from(w)), Some(u64::from(h)))
            })?;
        state.budget.check_alloc_bytes(live)?;
        if state.best_w.is_none() || live > state.best_live {
            state.best_w = Some(w);
            state.best_h = Some(h);
            state.best_live = live;
        }
    }

    let next_ifd_width = if state.is_bigtiff { 8usize } else { 4usize };
    let next_ifd = if !state.is_complete && cur.remaining() < next_ifd_width {
        0
    } else if state.is_bigtiff {
        tiff_read_u64(cur, state.big_endian)?
    } else {
        u64::from(tiff_read_u32(cur, state.big_endian)?)
    };

    for sub_off in sub_ifds {
        scan_tiff_ifd_chain(state, sub_off, true)?;
    }

    Ok(next_ifd)
}

fn preflight_gif(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let sig = cur.read_array::<6>()?;
    if &sig != b"GIF87a" && &sig != b"GIF89a" {
        return Err(ImgError::malformed("invalid GIF signature", Some(0)));
    }
    let width = u32::from(cur.read_u16_le()?);
    let height = u32::from(cur.read_u16_le()?);
    let packed = cur.read_u8()?;
    let _bg = cur.read_u8()?;
    let _aspect = cur.read_u8()?;

    budget.check_dimensions(width, height)?;
    let live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            ImgError::overflow(
                "gif_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(live_bytes)?;

    if (packed & 0x80) != 0 {
        let gct_entries = 1usize << ((packed & 0x07) + 1);
        cur.skip(gct_entries * 3)?;
    }

    let mut gif_steps: u64 = 0;
    let mut non_subblock_blocks: u32 = 0;
    let mut frames = 0u32;
    let mut saw_trailer = false;

    let max_gif_blocks = budget
        .max_ifd_entries
        .max(budget.max_frames.saturating_mul(2));
    while !cur.is_empty() {
        let off = cur.stream_offset();
        gif_steps = gif_steps.saturating_add(1);
        non_subblock_blocks = non_subblock_blocks.saturating_add(1);
        if non_subblock_blocks > max_gif_blocks {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::IfdEntries,
                u64::from(max_gif_blocks),
                u64::from(non_subblock_blocks),
                off,
                "GIF block count exceeds budget",
            ));
        }
        let intro = cur.read_u8()?;
        match intro {
            0x3B => {
                saw_trailer = true;
                break;
            }
            0x2C => {
                // Image Descriptor
                if !is_complete && cur.remaining() < 9 {
                    break;
                }
                let left = u32::from(cur.read_u16_le()?);
                let top = u32::from(cur.read_u16_le()?);
                let fw = u32::from(cur.read_u16_le()?);
                let fh = u32::from(cur.read_u16_le()?);
                let lpacked = cur.read_u8()?;
                if fw == 0
                    || fh == 0
                    || left.checked_add(fw).is_none_or(|x| x > width)
                    || top.checked_add(fh).is_none_or(|y| y > height)
                {
                    return Err(ImgError::malformed(
                        "GIF frame rectangle out of logical screen bounds",
                        Some(off),
                    ));
                }
                frames = frames.saturating_add(1);
                budget.check_frames(frames)?;
                if (lpacked & 0x80) != 0 {
                    let lct_entries = 1usize << ((lpacked & 0x07) + 1);
                    if !is_complete && cur.remaining() < lct_entries * 3 {
                        break;
                    }
                    cur.skip(lct_entries * 3)?;
                }
                if !is_complete && cur.is_empty() {
                    break;
                }
                let _lzw_min_code = cur.read_u8()?;
                if !skip_gif_sub_blocks(&mut cur, &mut gif_steps, is_complete)? {
                    break;
                }
            }
            0x21 => {
                if !is_complete && cur.is_empty() {
                    break;
                }
                let _label = cur.read_u8()?;
                if !skip_gif_sub_blocks(&mut cur, &mut gif_steps, is_complete)? {
                    break;
                }
            }
            other => {
                return Err(ImgError::malformed(
                    format!("unexpected GIF block introducer 0x{other:02X}"),
                    Some(off),
                ));
            }
        }
    }

    if !is_complete {
        return Ok(PreflightReport {
            container: ContainerKind::Gif,
            width: Some(width),
            height: Some(height),
            estimated_live_bytes: live_bytes,
            frames: frames.max(1),
            progressive_scans: 0,
            metadata_bytes: 0,
            chunks_or_boxes_inspected: gif_steps,
        });
    }

    if !saw_trailer || frames == 0 {
        return Err(ImgError::malformed(
            "truncated GIF missing frame or trailer",
            Some(src.len() as u64),
        ));
    }

    Ok(PreflightReport {
        container: ContainerKind::Gif,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: live_bytes,
        frames,
        progressive_scans: 0,
        metadata_bytes: 0,
        chunks_or_boxes_inspected: gif_steps,
    })
}

fn skip_gif_sub_blocks(
    cur: &mut SafeCursor<'_>,
    steps: &mut u64,
    is_complete: bool,
) -> ImgResult<bool> {
    loop {
        if !is_complete && cur.is_empty() {
            return Ok(false);
        }
        *steps = steps.saturating_add(1);
        let len = cur.read_u8()?;
        if len == 0 {
            return Ok(true);
        }
        if !is_complete && cur.remaining() < usize::from(len) {
            return Ok(false);
        }
        cur.skip(usize::from(len))?;
    }
}

fn preflight_isobmff(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let mut guard = CycleGuard::from_budget(budget);
    let mut state = IsobmffScanState::default();
    scan_isobmff_boxes(&mut cur, budget, &mut guard, &mut state, is_complete)?;
    if !state.saw_ftyp {
        return Err(ImgError::malformed(
            "ISOBMFF container missing ftyp box",
            Some(0),
        ));
    }
    Ok(PreflightReport {
        container: ContainerKind::Isobmff,
        width: state.width,
        height: state.height,
        estimated_live_bytes: state.estimated_live_bytes,
        frames: state.frames.max(1),
        progressive_scans: 0,
        metadata_bytes: state.metadata_bytes,
        chunks_or_boxes_inspected: guard.steps(),
    })
}

#[derive(Default)]
struct IsobmffScanState {
    saw_ftyp: bool,
    width: Option<u32>,
    height: Option<u32>,
    estimated_live_bytes: u64,
    frames: u32,
    metadata_bytes: u64,
    jxl_header_checked: bool,
}

fn scan_isobmff_boxes(
    cur: &mut SafeCursor<'_>,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    state: &mut IsobmffScanState,
    is_complete: bool,
) -> ImgResult<()> {
    while !cur.is_empty() {
        if !is_complete && cur.remaining() < 8 {
            break;
        }
        let box_offset = cur.stream_offset();
        let size32 = cur.read_u32_be()?;
        let box_type = cur.read_array::<4>()?;
        let (box_size, header_bytes) = if size32 == 1 {
            if !is_complete && cur.remaining() < 8 {
                break;
            }
            let large = cur.read_u64_be()?;
            (large, 16u64)
        } else if size32 == 0 {
            let rem = (cur.remaining() as u64).checked_add(8).ok_or_else(|| {
                ImgError::overflow(
                    "isobmff_eof_box_size",
                    Some(cur.remaining() as u64),
                    Some(8),
                )
            })?;
            (rem, 8u64)
        } else {
            (u64::from(size32), 8u64)
        };

        let _box_end = guard.enter_box(box_offset, box_size, header_bytes)?;
        let payload_u64 = box_size - header_bytes;
        if (cur.remaining() as u64) < payload_u64 {
            guard.leave();
            if !is_complete {
                break;
            }
            return Err(ImgError::malformed_bounds(
                "truncated ISOBMFF box payload",
                Some(box_offset),
                payload_u64,
                cur.remaining() as u64,
            ));
        }
        let payload_len = usize::try_from(payload_u64)
            .map_err(|_| ImgError::overflow("isobmff_payload_usize", Some(payload_u64), None))?;
        let mut payload = cur.sub_cursor(payload_len)?;

        match &box_type {
            b"ftyp" => {
                if payload_len < 4 {
                    guard.leave();
                    return Err(ImgError::malformed("truncated ftyp box", Some(box_offset)));
                }
                state.saw_ftyp = true;
            }
            b"ispe" => {
                if payload_len < 12 {
                    guard.leave();
                    return Err(ImgError::malformed("truncated ispe box", Some(box_offset)));
                }
                let _ver_flags = payload.read_u32_be()?;
                let w = payload.read_u32_be()?;
                let h = payload.read_u32_be()?;
                budget.check_dimensions(w, h)?;
                let live = u64::from(w)
                    .checked_mul(u64::from(h))
                    .and_then(|px| px.checked_mul(4))
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "ispe_live_bytes",
                            Some(u64::from(w)),
                            Some(u64::from(h)),
                        )
                    })?;
                budget.check_alloc_bytes(live)?;
                state.width = Some(state.width.map_or(w, |cur_w| cur_w.max(w)));
                state.height = Some(state.height.map_or(h, |cur_h| cur_h.max(h)));
                state.estimated_live_bytes = state.estimated_live_bytes.max(live);
            }
            b"grid" => {
                if payload_len < 8 {
                    guard.leave();
                    return Err(ImgError::malformed(
                        "truncated AVIF/HEIF grid box",
                        Some(box_offset),
                    ));
                }
                let _ver = payload.read_u8()?;
                let flags = payload.read_u8()?;
                let rows_m1 = u64::from(payload.read_u8()?);
                let cols_m1 = u64::from(payload.read_u8()?);
                let tiles = (rows_m1 + 1) * (cols_m1 + 1);
                budget.check_tile_count(tiles)?;
                let (w, h) = if (flags & 1) == 0 {
                    (
                        u32::from(payload.read_u16_be()?),
                        u32::from(payload.read_u16_be()?),
                    )
                } else {
                    if payload.remaining() < 8 {
                        guard.leave();
                        return Err(ImgError::malformed(
                            "truncated 32-bit grid box",
                            Some(box_offset),
                        ));
                    }
                    (payload.read_u32_be()?, payload.read_u32_be()?)
                };
                budget.check_dimensions(w, h)?;
                let live = u64::from(w)
                    .checked_mul(u64::from(h))
                    .and_then(|px| px.checked_mul(4))
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "grid_live_bytes",
                            Some(u64::from(w)),
                            Some(u64::from(h)),
                        )
                    })?;
                budget.check_alloc_bytes(live)?;
                state.width = Some(w);
                state.height = Some(h);
                state.estimated_live_bytes = state.estimated_live_bytes.max(live);
            }
            b"iloc" => {
                check_isobmff_iloc(&mut payload, budget)?;
            }
            b"stsz" => {
                if payload_len >= 12 {
                    let _ver_flags = payload.read_u32_be()?;
                    let _sample_size = payload.read_u32_be()?;
                    let sample_count = payload.read_u32_be()?;
                    if sample_count > 0 {
                        budget.check_frames(sample_count)?;
                        state.frames = state.frames.max(sample_count);
                    }
                }
            }
            b"jxlc" | b"jxlp" => {
                let slice = if &box_type == b"jxlp" {
                    if payload_len < 4 {
                        guard.leave();
                        return Err(ImgError::malformed("truncated jxlp box", Some(box_offset)));
                    }
                    let _seq = payload.read_u32_be()?;
                    payload.remaining_slice()
                } else {
                    payload.as_slice()
                };
                if !state.jxl_header_checked && slice.starts_with(&[0xFF, 0x0A]) {
                    let jxl_rep = preflight_jxl_codestream(slice, budget)?;
                    state.width = jxl_rep.width;
                    state.height = jxl_rep.height;
                    state.estimated_live_bytes =
                        state.estimated_live_bytes.max(jxl_rep.estimated_live_bytes);
                    state.jxl_header_checked = true;
                }
            }
            b"Exif" | b"xml " => {
                state.metadata_bytes = state.metadata_bytes.saturating_add(payload_u64);
                budget.check_metadata_bytes(state.metadata_bytes)?;
            }
            b"meta" => {
                if payload_len >= 4 {
                    let _fullbox_header = payload.read_u32_be()?;
                    scan_isobmff_boxes(&mut payload, budget, guard, state, true)?;
                }
            }
            b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"iprp" | b"ipco" | b"iref"
            | b"dinf" | b"udta" => {
                scan_isobmff_boxes(&mut payload, budget, guard, state, true)?;
            }
            _ => {}
        }

        guard.leave();
        if size32 == 0 {
            break;
        }
    }
    Ok(())
}

fn check_isobmff_iloc(payload: &mut SafeCursor<'_>, budget: &ResourceBudget) -> ImgResult<()> {
    if payload.remaining() < 6 {
        return Err(ImgError::malformed(
            "truncated iloc box",
            Some(payload.stream_offset()),
        ));
    }
    let version = payload.read_u8()?;
    let _flags = payload.read_array::<3>()?;
    let sizes1 = payload.read_u8()?;
    let sizes2 = payload.read_u8()?;
    let offset_size = sizes1 >> 4;
    let length_size = sizes1 & 0x0F;
    let base_offset_size = sizes2 >> 4;
    let index_size = if version == 1 || version == 2 {
        sizes2 & 0x0F
    } else {
        0
    };
    for sz in [offset_size, length_size, base_offset_size, index_size] {
        if !matches!(sz, 0 | 4 | 8) {
            return Err(ImgError::malformed(
                format!("invalid iloc field size {sz}"),
                Some(payload.stream_offset()),
            ));
        }
    }
    let item_count = if version < 2 {
        u32::from(payload.read_u16_be()?)
    } else if version == 2 {
        payload.read_u32_be()?
    } else {
        return Err(ImgError::malformed(
            "unsupported iloc version",
            Some(payload.stream_offset()),
        ));
    };
    budget.check_ifd_entries(item_count)?;
    let mut total_extents = 0u32;
    for _ in 0..item_count {
        let _item_id = if version < 2 {
            u32::from(payload.read_u16_be()?)
        } else {
            payload.read_u32_be()?
        };
        if version == 1 || version == 2 {
            let _construction_method = payload.read_u16_be()?;
        }
        let _dref = payload.read_u16_be()?;
        let base_offset = read_sized_uint(payload, base_offset_size)?;
        let extent_count = payload.read_u16_be()?;
        total_extents = total_extents
            .checked_add(u32::from(extent_count))
            .ok_or_else(|| {
                ImgError::budget_exceeded(
                    BudgetKind::IfdEntries,
                    u64::from(budget.max_ifd_entries),
                    u64::from(u32::MAX),
                )
            })?;
        budget.check_ifd_entries(total_extents)?;
        for _ in 0..extent_count {
            if (version == 1 || version == 2) && index_size > 0 {
                let _ = read_sized_uint(payload, index_size)?;
            }
            let ext_off = read_sized_uint(payload, offset_size)?;
            let ext_len = read_sized_uint(payload, length_size)?;
            let abs_off = base_offset.checked_add(ext_off).ok_or_else(|| {
                ImgError::overflow("iloc_base_plus_extent", Some(base_offset), Some(ext_off))
            })?;
            let _end = abs_off.checked_add(ext_len).ok_or_else(|| {
                ImgError::overflow("iloc_extent_end", Some(abs_off), Some(ext_len))
            })?;
        }
    }
    Ok(())
}

fn read_sized_uint(cur: &mut SafeCursor<'_>, size_bytes: u8) -> ImgResult<u64> {
    match size_bytes {
        0 => Ok(0),
        4 => Ok(u64::from(cur.read_u32_be()?)),
        8 => cur.read_u64_be(),
        other => Err(ImgError::malformed(
            format!("invalid sized uint width {other}"),
            Some(cur.stream_offset()),
        )),
    }
}

fn preflight_openexr(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let magic = cur.read_array::<4>()?;
    if magic != [0x76, 0x2F, 0x31, 0x01] {
        return Err(ImgError::malformed("invalid OpenEXR magic", Some(0)));
    }
    let version_field = cur.read_u32_le()?;
    let version = version_field & 0xFF;
    if version != 2 {
        return Err(ImgError::malformed(
            format!("unsupported OpenEXR version {version}"),
            Some(4),
        ));
    }
    let is_tiled = (version_field & 0x200) != 0;
    let is_multipart = (version_field & 0x1000) != 0;
    if is_multipart {
        return Err(ImgError::unsupported(
            "OpenEXR multipart header preflight requires part table",
            Some(4),
        ));
    }

    let mut guard = CycleGuard::from_budget(budget);
    let mut metadata_bytes = 0u64;
    let mut data_window: Option<(i32, i32, i32, i32)> = None;
    let mut display_window: Option<(i32, i32, i32, i32)> = None;
    let mut bpp: u64 = 0;
    let mut compression: Option<u8> = None;
    let mut line_order: Option<u8> = None;
    let mut tile_desc: Option<(u32, u32, u8)> = None;
    let mut saw_header_end = false;

    loop {
        if !is_complete && cur.is_empty() {
            return Ok(PreflightReport {
                container: ContainerKind::OpenExr,
                width: None,
                height: None,
                estimated_live_bytes: 0,
                frames: 1,
                progressive_scans: 0,
                metadata_bytes,
                chunks_or_boxes_inspected: guard.steps(),
            });
        }
        guard.visit_offset(cur.stream_offset())?;
        let name = match read_c_string_bounded(&mut cur, 255) {
            Ok(n) => n,
            Err(_) if !is_complete => {
                return Ok(PreflightReport {
                    container: ContainerKind::OpenExr,
                    width: None,
                    height: None,
                    estimated_live_bytes: 0,
                    frames: 1,
                    progressive_scans: 0,
                    metadata_bytes,
                    chunks_or_boxes_inspected: guard.steps(),
                });
            }
            Err(e) => return Err(e),
        };
        if name.is_empty() {
            saw_header_end = true;
            break;
        }
        if !is_complete && cur.is_empty() {
            return Ok(PreflightReport {
                container: ContainerKind::OpenExr,
                width: None,
                height: None,
                estimated_live_bytes: 0,
                frames: 1,
                progressive_scans: 0,
                metadata_bytes,
                chunks_or_boxes_inspected: guard.steps(),
            });
        }
        let attr_type = read_c_string_bounded(&mut cur, 255)?;
        if !is_complete && cur.remaining() < 4 {
            break;
        }
        let attr_size = cur.read_u32_le()?;
        let attr_size_u64 = u64::from(attr_size);
        budget.check_chunk_bytes(attr_size_u64)?;
        metadata_bytes = metadata_bytes.checked_add(attr_size_u64).ok_or_else(|| {
            ImgError::overflow(
                "exr_metadata_bytes",
                Some(metadata_bytes),
                Some(attr_size_u64),
            )
        })?;
        budget.check_metadata_bytes(metadata_bytes)?;

        if (cur.remaining() as u64) < attr_size_u64 {
            if !is_complete {
                break;
            }
            return Err(ImgError::malformed_bounds(
                "truncated OpenEXR attribute payload",
                Some(cur.stream_offset()),
                attr_size_u64,
                cur.remaining() as u64,
            ));
        }
        let attr_len = usize::try_from(attr_size)
            .map_err(|_| ImgError::overflow("exr_attr_size_usize", Some(attr_size_u64), None))?;
        let mut attr_cur = cur.sub_cursor(attr_len)?;

        match (name.as_slice(), attr_type.as_slice()) {
            (b"dataWindow", b"box2i") => {
                if attr_len != 16 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR dataWindow size",
                        Some(attr_cur.stream_offset()),
                    ));
                }
                let x_min = attr_cur.read_i32_le()?;
                let y_min = attr_cur.read_i32_le()?;
                let x_max = attr_cur.read_i32_le()?;
                let y_max = attr_cur.read_i32_le()?;
                data_window = Some((x_min, y_min, x_max, y_max));
            }
            (b"displayWindow", b"box2i") => {
                if attr_len != 16 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR displayWindow size",
                        Some(attr_cur.stream_offset()),
                    ));
                }
                let x_min = attr_cur.read_i32_le()?;
                let y_min = attr_cur.read_i32_le()?;
                let x_max = attr_cur.read_i32_le()?;
                let y_max = attr_cur.read_i32_le()?;
                display_window = Some((x_min, y_min, x_max, y_max));
            }
            (b"channels", b"chlist") => {
                let mut ch_bpp = 0u64;
                while !attr_cur.is_empty() {
                    let ch_name = read_c_string_bounded(&mut attr_cur, 255)?;
                    if ch_name.is_empty() {
                        break;
                    }
                    let pixel_type = attr_cur.read_i32_le()?;
                    let _p_linear = attr_cur.read_u8()?;
                    let _reserved = attr_cur.read_array::<3>()?;
                    let _x_samp = attr_cur.read_i32_le()?;
                    let _y_samp = attr_cur.read_i32_le()?;
                    let ch_bytes = match pixel_type {
                        0 | 2 => 4u64, // UINT or FLOAT
                        1 => 2u64,     // HALF
                        other => {
                            return Err(ImgError::malformed(
                                format!("invalid OpenEXR channel pixel type {other}"),
                                Some(attr_cur.stream_offset()),
                            ));
                        }
                    };
                    ch_bpp = ch_bpp.checked_add(ch_bytes).ok_or_else(|| {
                        ImgError::overflow("exr_bpp", Some(ch_bpp), Some(ch_bytes))
                    })?;
                }
                bpp = ch_bpp;
            }
            (b"compression", b"compression") => {
                if attr_len != 1 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR compression attribute",
                        None,
                    ));
                }
                compression = Some(attr_cur.read_u8()?);
            }
            (b"lineOrder", b"lineOrder") => {
                if attr_len != 1 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR lineOrder attribute",
                        None,
                    ));
                }
                line_order = Some(attr_cur.read_u8()?);
            }
            (b"tiles", b"tiledesc") => {
                if attr_len != 9 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR tiledesc attribute",
                        None,
                    ));
                }
                let x_size = attr_cur.read_u32_le()?;
                let y_size = attr_cur.read_u32_le()?;
                let mode = attr_cur.read_u8()?;
                if x_size == 0 || y_size == 0 {
                    return Err(ImgError::malformed(
                        "OpenEXR tile size must be non-zero",
                        None,
                    ));
                }
                tile_desc = Some((x_size, y_size, mode));
            }
            _ => {}
        }
    }

    if !is_complete && data_window.is_none() {
        return Ok(PreflightReport {
            container: ContainerKind::OpenExr,
            width: None,
            height: None,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes,
            chunks_or_boxes_inspected: guard.steps(),
        });
    }

    let Some((x_min, y_min, x_max, y_max)) = data_window else {
        return Err(ImgError::malformed("OpenEXR missing dataWindow", Some(8)));
    };
    let w_i64 = i64::from(x_max) - i64::from(x_min) + 1;
    let h_i64 = i64::from(y_max) - i64::from(y_min) + 1;
    if w_i64 <= 0 || h_i64 <= 0 {
        return Err(ImgError::malformed(
            "OpenEXR dataWindow has non-positive dimensions",
            Some(8),
        ));
    }
    let width = u32::try_from(w_i64).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::Width, u64::from(budget.max_width), w_i64 as u64)
    })?;
    let height = u32::try_from(h_i64).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::Height,
            u64::from(budget.max_height),
            h_i64 as u64,
        )
    })?;
    budget.check_dimensions(width, height)?;
    if let Some((dx_min, dy_min, dx_max, dy_max)) = display_window {
        let dw_i64 = i64::from(dx_max) - i64::from(dx_min) + 1;
        let dh_i64 = i64::from(dy_max) - i64::from(dy_min) + 1;
        if dw_i64 <= 0 || dh_i64 <= 0 {
            return Err(ImgError::malformed(
                "OpenEXR displayWindow has non-positive dimensions",
                Some(8),
            ));
        }
        let dw = u32::try_from(dw_i64).map_err(|_| {
            ImgError::budget_exceeded(
                BudgetKind::Width,
                u64::from(budget.max_width),
                dw_i64 as u64,
            )
        })?;
        let dh = u32::try_from(dh_i64).map_err(|_| {
            ImgError::budget_exceeded(
                BudgetKind::Height,
                u64::from(budget.max_height),
                dh_i64 as u64,
            )
        })?;
        budget.check_dimensions(dw, dh)?;
        let disp_rgba_f32 = u64::from(dw)
            .checked_mul(u64::from(dh))
            .and_then(|px| px.checked_mul(16))
            .ok_or_else(|| {
                ImgError::overflow(
                    "exr_display_bytes",
                    Some(u64::from(dw)),
                    Some(u64::from(dh)),
                )
            })?;
        budget.check_alloc_bytes(disp_rgba_f32)?;
    }

    let effective_bpp = bpp.max(4);
    let live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(effective_bpp))
        .ok_or_else(|| {
            ImgError::overflow(
                "exr_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(live_bytes)?;

    // Validate chunk offset table bounds & monotonicity (B8/B9).
    let chunk_count: u64 = if is_tiled {
        let Some((tx, ty, _mode)) = tile_desc else {
            if !is_complete && !saw_header_end {
                return Ok(PreflightReport {
                    container: ContainerKind::OpenExr,
                    width: Some(width),
                    height: Some(height),
                    estimated_live_bytes: live_bytes,
                    frames: 1,
                    progressive_scans: 0,
                    metadata_bytes,
                    chunks_or_boxes_inspected: guard.steps(),
                });
            }
            return Err(ImgError::malformed(
                "tiled OpenEXR missing tiles attribute",
                None,
            ));
        };
        let cols = u64::from(width.div_ceil(tx));
        let rows = u64::from(height.div_ceil(ty));
        cols.checked_mul(rows)
            .ok_or_else(|| ImgError::overflow("exr_tile_chunk_count", Some(cols), Some(rows)))?
    } else {
        let lines_per_chunk: u32 = match compression.unwrap_or(0) {
            0..=2 => 1,
            3 | 5 => 16,
            4 | 6 | 7 | 8 | 11 => 32,
            9 | 10 | 12 => 256,
            _ => 1,
        };
        u64::from(height.div_ceil(lines_per_chunk))
    };
    budget.check_tile_count(chunk_count)?;
    let table_bytes = chunk_count
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("exr_chunk_table_bytes", Some(chunk_count), Some(8)))?;
    if !is_complete {
        return Ok(PreflightReport {
            container: ContainerKind::OpenExr,
            width: Some(width),
            height: Some(height),
            estimated_live_bytes: live_bytes,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes,
            chunks_or_boxes_inspected: guard.steps(),
        });
    }
    if (cur.remaining() as u64) < table_bytes {
        return Err(ImgError::malformed_bounds(
            "truncated OpenEXR chunk offset table",
            Some(cur.stream_offset()),
            table_bytes,
            cur.remaining() as u64,
        ));
    }
    let table_end = cur.stream_offset().saturating_add(table_bytes);
    let increasing_y = line_order.unwrap_or(0) == 0;
    let mut prev_chunk_off = 0u64;
    for idx in 0..chunk_count {
        let off = cur.read_u64_le()?;
        if off < table_end
            || off >= src.len() as u64
            || (increasing_y && idx > 0 && off <= prev_chunk_off)
        {
            return Err(ImgError::malformed(
                format!("corrupt OpenEXR chunk offset {off} at chunk {idx}"),
                Some(cur.stream_offset()),
            ));
        }
        prev_chunk_off = off;
    }

    Ok(PreflightReport {
        container: ContainerKind::OpenExr,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes,
        chunks_or_boxes_inspected: guard.steps(),
    })
}

fn read_c_string_bounded(cur: &mut SafeCursor<'_>, max_len: usize) -> ImgResult<Vec<u8>> {
    let mut out = Vec::new();
    for _ in 0..=max_len {
        let b = cur.read_u8()?;
        if b == 0 {
            return Ok(out);
        }
        out.push(b);
    }
    Err(ImgError::malformed(
        "unterminated OpenEXR header string",
        Some(cur.stream_offset()),
    ))
}

fn preflight_jxl(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    if src.starts_with(&[
        0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ]) {
        let mut cur = SafeCursor::new(src);
        let mut guard = CycleGuard::from_budget(budget);
        let mut state = IsobmffScanState {
            saw_ftyp: true,
            ..IsobmffScanState::default()
        };
        scan_isobmff_boxes(&mut cur, budget, &mut guard, &mut state, is_complete)?;
        return Ok(PreflightReport {
            container: ContainerKind::Jxl,
            width: state.width,
            height: state.height,
            estimated_live_bytes: state.estimated_live_bytes,
            frames: state.frames.max(1),
            progressive_scans: 0,
            metadata_bytes: state.metadata_bytes,
            chunks_or_boxes_inspected: guard.steps(),
        });
    }
    preflight_jxl_codestream(src, budget)
}

fn preflight_jxl_codestream(src: &[u8], budget: &ResourceBudget) -> ImgResult<PreflightReport> {
    if src.len() < 4 || !src.starts_with(&[0xFF, 0x0A]) {
        return Err(ImgError::malformed(
            "truncated or invalid JXL codestream",
            Some(0),
        ));
    }
    let mut br = LsbBitReader::new(&src[2..]);
    let div8 = br.read_bits(1)? == 1;
    let height = if div8 {
        (br.read_bits(5)? + 1) * 8
    } else {
        read_jxl_u32(&mut br, [9, 13, 18, 30], [1, 1, 1, 1])?
    };
    let ratio = br.read_bits(3)?;
    let width = match ratio {
        0 => {
            if div8 {
                (br.read_bits(5)? + 1) * 8
            } else {
                read_jxl_u32(&mut br, [9, 13, 18, 30], [1, 1, 1, 1])?
            }
        }
        1 => height,
        2 => (u64::from(height) * 12 / 10) as u32,
        3 => (u64::from(height) * 4 / 3) as u32,
        4 => (u64::from(height) * 3 / 2) as u32,
        5 => (u64::from(height) * 16 / 9) as u32,
        6 => (u64::from(height) * 5 / 4) as u32,
        7 => u64::from(height).saturating_mul(2).min(u64::from(u32::MAX)) as u32,
        _ => height,
    };

    budget.check_dimensions(width, height)?;
    let live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            ImgError::overflow(
                "jxl_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(live_bytes)?;

    Ok(PreflightReport {
        container: ContainerKind::Jxl,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: 0,
        chunks_or_boxes_inspected: 1,
    })
}

fn read_jxl_u32(br: &mut LsbBitReader<'_>, bits: [u8; 4], offsets: [u32; 4]) -> ImgResult<u32> {
    let sel = br.read_bits(2)? as usize;
    let val = br.read_bits(bits[sel])?;
    val.checked_add(offsets[sel]).ok_or_else(|| {
        ImgError::overflow(
            "jxl_u32",
            Some(u64::from(val)),
            Some(u64::from(offsets[sel])),
        )
    })
}

struct LsbBitReader<'a> {
    data: &'a [u8],
    byte_idx: usize,
    bit_pos: u8,
}

impl<'a> LsbBitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_idx: 0,
            bit_pos: 0,
        }
    }

    fn read_bits(&mut self, n: u8) -> ImgResult<u32> {
        let mut out = 0u32;
        for shift in 0..n {
            if self.byte_idx >= self.data.len() {
                return Err(ImgError::malformed(
                    "truncated JXL SizeHeader bitstream",
                    Some(self.byte_idx as u64),
                ));
            }
            let bit = u32::from((self.data[self.byte_idx] >> self.bit_pos) & 1);
            out |= bit << shift;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_idx += 1;
            }
        }
        Ok(out)
    }
}

fn preflight_pnm(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let info = crate::pnm::parse_pnm_header(src, budget)?;
    let sample_bytes = if info.maxval > 255 { 2u64 } else { 1u64 };
    let expected_bytes = u64::from(info.width)
        .checked_mul(u64::from(info.height))
        .and_then(|px| px.checked_mul(u64::from(info.channels)))
        .and_then(|c| c.checked_mul(sample_bytes))
        .ok_or_else(|| {
            ImgError::overflow(
                "pnm_payload_bytes",
                Some(u64::from(info.width)),
                Some(u64::from(info.height)),
            )
        })?;
    budget.check_alloc_bytes(expected_bytes)?;

    if is_complete {
        let min_wire_bytes = match info.kind {
            crate::pnm::PnmKind::P5Gray
            | crate::pnm::PnmKind::P6Rgb
            | crate::pnm::PnmKind::P7Pam => expected_bytes,
            crate::pnm::PnmKind::P4BitmapBinary => u64::from(info.width)
                .div_ceil(8)
                .checked_mul(u64::from(info.height))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "p4_wire_bytes",
                        Some(u64::from(info.width)),
                        Some(u64::from(info.height)),
                    )
                })?,
            crate::pnm::PnmKind::P1BitmapAscii
            | crate::pnm::PnmKind::P2GrayAscii
            | crate::pnm::PnmKind::P3RgbAscii => {
                if expected_bytes > 0 {
                    1
                } else {
                    0
                }
            }
        };
        let available = (src.len().saturating_sub(info.data_offset)) as u64;
        if available < min_wire_bytes {
            return Err(ImgError::malformed_bounds(
                "truncated PNM/PAM raster payload",
                Some(info.data_offset as u64),
                min_wire_bytes,
                available,
            ));
        }
    }
    Ok(PreflightReport {
        container: ContainerKind::Pnm,
        width: Some(info.width),
        height: Some(info.height),
        estimated_live_bytes: expected_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: info.data_offset as u64,
        chunks_or_boxes_inspected: 1,
    })
}

fn preflight_qoi(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let magic = cur.read_array::<4>()?;
    if &magic != b"qoif" {
        return Err(ImgError::malformed("invalid QOI magic", Some(0)));
    }
    let width = cur.read_u32_be()?;
    let height = cur.read_u32_be()?;
    let channels = cur.read_u8()?;
    let colorspace = cur.read_u8()?;
    if !matches!(channels, 3 | 4) {
        return Err(ImgError::malformed(
            format!("invalid QOI channel count {channels}"),
            Some(12),
        ));
    }
    if colorspace > 1 {
        return Err(ImgError::malformed(
            format!("invalid QOI colorspace {colorspace}"),
            Some(13),
        ));
    }
    budget.check_dimensions(width, height)?;
    let live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(u64::from(channels)))
        .ok_or_else(|| {
            ImgError::overflow(
                "qoi_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(live_bytes)?;

    if is_complete && (src.len() < 14 + 8 || src[src.len() - 8..] != [0, 0, 0, 0, 0, 0, 0, 1]) {
        return Err(ImgError::malformed(
            "truncated QOI stream or missing 8-byte end marker",
            Some(src.len() as u64),
        ));
    }

    Ok(PreflightReport {
        container: ContainerKind::Qoi,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: 14,
        chunks_or_boxes_inspected: 1,
    })
}

fn parse_webp_vp8_dims(payload: &[u8], offset: u64) -> ImgResult<(u32, u32)> {
    if payload.len() < 10 {
        return Err(ImgError::malformed_bounds(
            "WebP VP8 chunk smaller than 10-byte frame header",
            Some(offset),
            10,
            payload.len() as u64,
        ));
    }
    if (payload[0] & 1) != 0 {
        return Err(ImgError::unsupported(
            "WebP VP8 non-keyframe is not supported",
            Some(offset),
        ));
    }
    if payload[3..6] != [0x9D, 0x01, 0x2A] {
        return Err(ImgError::malformed(
            "invalid WebP VP8 keyframe start code",
            Some(offset),
        ));
    }
    let width = u32::from(u16::from_le_bytes([payload[6], payload[7]]) & 0x3FFF);
    let height = u32::from(u16::from_le_bytes([payload[8], payload[9]]) & 0x3FFF);
    Ok((width, height))
}

fn parse_webp_vp8l_header(payload: &[u8], offset: u64) -> ImgResult<(u32, u32, bool)> {
    if payload.len() < 5 {
        return Err(ImgError::malformed_bounds(
            "WebP VP8L chunk smaller than 5-byte header",
            Some(offset),
            5,
            payload.len() as u64,
        ));
    }
    if payload[0] != 0x2F {
        return Err(ImgError::malformed(
            "invalid WebP VP8L signature",
            Some(offset),
        ));
    }
    let header = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
    let version = header >> 29;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported WebP VP8L version {version}"),
            Some(offset),
        ));
    }
    let width = (header & 0x3FFF) + 1;
    let height = ((header >> 14) & 0x3FFF) + 1;
    let has_alpha = ((header >> 28) & 1) != 0;
    Ok((width, height, has_alpha))
}

fn validate_webp_inner_bitstream(
    fourcc: &[u8; 4],
    payload: &[u8],
    offset: u64,
    expected_w: u32,
    expected_h: u32,
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    match fourcc {
        b"VP8 " => {
            if !is_complete && payload.len() < 10 {
                return Ok(());
            }
            let (iw, ih) = parse_webp_vp8_dims(payload, offset)?;
            budget.check_dimensions(iw, ih)?;
            if (iw, ih) != (expected_w, expected_h) {
                return Err(ImgError::malformed(
                    format!(
                        "WebP inner VP8 dimensions {iw}x{ih} do not match container/frame {expected_w}x{expected_h}"
                    ),
                    Some(offset),
                ));
            }
        }
        b"VP8L" => {
            if !is_complete && payload.len() < 5 {
                return Ok(());
            }
            let (iw, ih, _) = parse_webp_vp8l_header(payload, offset)?;
            budget.check_dimensions(iw, ih)?;
            if (iw, ih) != (expected_w, expected_h) {
                return Err(ImgError::malformed(
                    format!(
                        "WebP inner VP8L dimensions {iw}x{ih} do not match container/frame {expected_w}x{expected_h}"
                    ),
                    Some(offset),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn preflight_webp(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let riff = cur.read_array::<4>()?;
    let riff_size = cur.read_u32_le()?;
    let webp = cur.read_array::<4>()?;
    if &riff != b"RIFF" || &webp != b"WEBP" {
        return Err(ImgError::malformed(
            "invalid WebP RIFF/WEBP header",
            Some(0),
        ));
    }
    if riff_size < 4 {
        return Err(ImgError::malformed_bounds(
            "WebP RIFF chunk size smaller than 4-byte WEBP form type",
            Some(4),
            4,
            u64::from(riff_size),
        ));
    }
    if is_complete && (u64::from(riff_size) + 8) > src.len() as u64 {
        return Err(ImgError::malformed_bounds(
            "truncated WebP RIFF payload",
            Some(4),
            u64::from(riff_size) + 8,
            src.len() as u64,
        ));
    }

    let mut guard = CycleGuard::from_budget(budget);
    if !is_complete && cur.remaining() < 8 {
        return Ok(PreflightReport {
            container: ContainerKind::Webp,
            width: None,
            height: None,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes: 0,
            chunks_or_boxes_inspected: 0,
        });
    }

    guard.visit_offset(cur.stream_offset())?;
    let first_fourcc = cur.read_array::<4>()?;
    let first_size = cur.read_u32_le()?;
    let first_size_u64 = u64::from(first_size);
    budget.check_chunk_bytes(first_size_u64)?;

    match &first_fourcc {
        b"VP8 " => {
            if first_size < 10 {
                return Err(ImgError::malformed_bounds(
                    "WebP VP8 chunk smaller than 10-byte frame header",
                    Some(cur.stream_offset()),
                    10,
                    first_size_u64,
                ));
            }
            if is_complete && (cur.remaining() as u64) < first_size_u64 {
                return Err(ImgError::malformed_bounds(
                    "truncated WebP VP8 chunk",
                    Some(cur.stream_offset()),
                    first_size_u64,
                    cur.remaining() as u64,
                ));
            }
            if !is_complete && cur.remaining() < 10 {
                return Ok(PreflightReport {
                    container: ContainerKind::Webp,
                    width: None,
                    height: None,
                    estimated_live_bytes: 0,
                    frames: 1,
                    progressive_scans: 0,
                    metadata_bytes: 0,
                    chunks_or_boxes_inspected: guard.steps(),
                });
            }
            let header = cur.read_array::<10>()?;
            let (width, height) = parse_webp_vp8_dims(&header, cur.stream_offset())?;
            budget.check_dimensions(width, height)?;
            let live_bytes = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(3))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "webp_live_bytes",
                        Some(u64::from(width)),
                        Some(u64::from(height)),
                    )
                })?;
            budget.check_alloc_bytes(live_bytes)?;
            Ok(PreflightReport {
                container: ContainerKind::Webp,
                width: Some(width),
                height: Some(height),
                estimated_live_bytes: live_bytes,
                frames: 1,
                progressive_scans: 0,
                metadata_bytes: 0,
                chunks_or_boxes_inspected: guard.steps(),
            })
        }
        b"VP8L" => {
            if first_size < 5 {
                return Err(ImgError::malformed_bounds(
                    "WebP VP8L chunk smaller than 5-byte header",
                    Some(cur.stream_offset()),
                    5,
                    first_size_u64,
                ));
            }
            if is_complete && (cur.remaining() as u64) < first_size_u64 {
                return Err(ImgError::malformed_bounds(
                    "truncated WebP VP8L chunk",
                    Some(cur.stream_offset()),
                    first_size_u64,
                    cur.remaining() as u64,
                ));
            }
            if !is_complete && cur.remaining() < 5 {
                return Ok(PreflightReport {
                    container: ContainerKind::Webp,
                    width: None,
                    height: None,
                    estimated_live_bytes: 0,
                    frames: 1,
                    progressive_scans: 0,
                    metadata_bytes: 0,
                    chunks_or_boxes_inspected: guard.steps(),
                });
            }
            let header = cur.read_array::<5>()?;
            let (width, height, has_alpha) = parse_webp_vp8l_header(&header, cur.stream_offset())?;
            budget.check_dimensions(width, height)?;
            let bpp = if has_alpha { 4u64 } else { 3u64 };
            let live_bytes = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(bpp))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "webp_live_bytes",
                        Some(u64::from(width)),
                        Some(u64::from(height)),
                    )
                })?;
            budget.check_alloc_bytes(live_bytes)?;
            Ok(PreflightReport {
                container: ContainerKind::Webp,
                width: Some(width),
                height: Some(height),
                estimated_live_bytes: live_bytes,
                frames: 1,
                progressive_scans: 0,
                metadata_bytes: 0,
                chunks_or_boxes_inspected: guard.steps(),
            })
        }
        b"VP8X" => {
            if first_size != 10 {
                return Err(ImgError::malformed_bounds(
                    "WebP VP8X chunk must be 10 bytes",
                    Some(cur.stream_offset()),
                    10,
                    first_size_u64,
                ));
            }
            if !is_complete && cur.remaining() < 10 {
                return Ok(PreflightReport {
                    container: ContainerKind::Webp,
                    width: None,
                    height: None,
                    estimated_live_bytes: 0,
                    frames: 1,
                    progressive_scans: 0,
                    metadata_bytes: 0,
                    chunks_or_boxes_inspected: guard.steps(),
                });
            }
            let flags = cur.read_u32_le()?;
            let has_alpha = (flags & 0x10) != 0;
            let is_anim = (flags & 0x02) != 0;
            let w_bytes = cur.read_array::<3>()?;
            let h_bytes = cur.read_array::<3>()?;
            let width = (u32::from(w_bytes[0])
                | (u32::from(w_bytes[1]) << 8)
                | (u32::from(w_bytes[2]) << 16))
                + 1;
            let height = (u32::from(h_bytes[0])
                | (u32::from(h_bytes[1]) << 8)
                | (u32::from(h_bytes[2]) << 16))
                + 1;
            budget.check_dimensions(width, height)?;
            let bpp = if has_alpha || is_anim { 4u64 } else { 3u64 };
            let live_bytes = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(bpp))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "webp_live_bytes",
                        Some(u64::from(width)),
                        Some(u64::from(height)),
                    )
                })?;
            budget.check_alloc_bytes(live_bytes)?;

            let mut metadata_bytes = 0u64;
            let mut frames = 0u32;
            let mut saw_image_data = false;

            // `image-webp` scans up to `30 + riff_size.saturating_sub(12)` (= `riff_size + 18`),
            // which can extend up to 10 bytes past `riff_size + 8` if trailing bytes exist.
            let max_end = u64::from(riff_size)
                .saturating_add(18)
                .min(src.len() as u64);
            while cur.stream_offset() < max_end {
                let avail_in_riff = max_end.saturating_sub(cur.stream_offset());
                if avail_in_riff < 8 {
                    if !is_complete {
                        break;
                    }
                    // Trailing padding/bytes past `riff_size + 8` without a full chunk header:
                    // stop scanning once past the RIFF boundary (`riff_size + 8`).
                    if cur.stream_offset() >= u64::from(riff_size).saturating_add(8) {
                        break;
                    }
                    return Err(ImgError::malformed_bounds(
                        "truncated WebP subchunk header",
                        Some(cur.stream_offset()),
                        8,
                        avail_in_riff,
                    ));
                }
                guard.visit_offset(cur.stream_offset())?;
                let fourcc = cur.read_array::<4>()?;
                let size = cur.read_u32_le()?;
                let size_u64 = u64::from(size);
                budget.check_chunk_bytes(size_u64)?;
                if matches!(&fourcc, b"ICCP" | b"EXIF" | b"XMP ") {
                    metadata_bytes = metadata_bytes.checked_add(size_u64).ok_or_else(|| {
                        ImgError::overflow(
                            "webp_metadata_bytes",
                            Some(metadata_bytes),
                            Some(size_u64),
                        )
                    })?;
                    budget.check_metadata_bytes(metadata_bytes)?;
                }
                let payload_avail = max_end.saturating_sub(cur.stream_offset());
                if payload_avail < size_u64 {
                    if !is_complete {
                        break;
                    }
                    return Err(ImgError::malformed_bounds(
                        "truncated WebP subchunk",
                        Some(cur.stream_offset()),
                        size_u64,
                        payload_avail,
                    ));
                }
                let padded = size_u64 + (size_u64 & 1);
                let payload_off = cur.stream_offset() as usize;
                let payload_slice = &src[payload_off..payload_off + size_u64 as usize];
                match &fourcc {
                    b"ANMF" => {
                        if size < 16 {
                            return Err(ImgError::malformed_bounds(
                                "WebP ANMF chunk smaller than 16-byte frame header",
                                Some(cur.stream_offset()),
                                16,
                                size_u64,
                            ));
                        }
                        frames = frames.saturating_add(1);
                        budget.check_frames(frames)?;
                        let header_slice = &payload_slice[..16];
                        let fx = (u32::from(header_slice[0])
                            | (u32::from(header_slice[1]) << 8)
                            | (u32::from(header_slice[2]) << 16))
                            * 2;
                        let fy = (u32::from(header_slice[3])
                            | (u32::from(header_slice[4]) << 8)
                            | (u32::from(header_slice[5]) << 16))
                            * 2;
                        let fw = (u32::from(header_slice[6])
                            | (u32::from(header_slice[7]) << 8)
                            | (u32::from(header_slice[8]) << 16))
                            + 1;
                        let fh = (u32::from(header_slice[9])
                            | (u32::from(header_slice[10]) << 8)
                            | (u32::from(header_slice[11]) << 16))
                            + 1;
                        budget.check_dimensions(fw, fh)?;
                        if fx.checked_add(fw).is_none_or(|x| x > width)
                            || fy.checked_add(fh).is_none_or(|y| y > height)
                        {
                            return Err(ImgError::malformed(
                                "WebP ANMF frame rectangle exceeds canvas bounds",
                                Some(cur.stream_offset()),
                            ));
                        }
                        // Inspect nested frame bitstream ([ALPH +] VP8 / VP8L) before decoder runs.
                        let mut anmf_pos = 16usize;
                        if payload_slice.len().saturating_sub(anmf_pos) >= 8 {
                            let sub_tag: [u8; 4] = payload_slice[anmf_pos..anmf_pos + 4]
                                .try_into()
                                .unwrap_or([0; 4]);
                            let sub_len = u32::from_le_bytes([
                                payload_slice[anmf_pos + 4],
                                payload_slice[anmf_pos + 5],
                                payload_slice[anmf_pos + 6],
                                payload_slice[anmf_pos + 7],
                            ]);
                            let sub_len_u64 = u64::from(sub_len);
                            budget.check_chunk_bytes(sub_len_u64)?;
                            anmf_pos += 8;
                            let sub_avail = payload_slice.len().saturating_sub(anmf_pos);
                            let sub_padded =
                                (sub_len as usize).saturating_add((sub_len as usize) & 1);
                            if (sub_avail as u64) < sub_len_u64 {
                                if is_complete {
                                    return Err(ImgError::malformed_bounds(
                                        "truncated WebP ANMF nested frame chunk",
                                        Some(cur.stream_offset() + anmf_pos as u64),
                                        sub_len_u64,
                                        sub_avail as u64,
                                    ));
                                }
                            } else if &sub_tag == b"ALPH" {
                                anmf_pos = anmf_pos.saturating_add(sub_padded);
                                if payload_slice.len().saturating_sub(anmf_pos) >= 8 {
                                    let img_tag: [u8; 4] = payload_slice[anmf_pos..anmf_pos + 4]
                                        .try_into()
                                        .unwrap_or([0; 4]);
                                    let img_len = u32::from_le_bytes([
                                        payload_slice[anmf_pos + 4],
                                        payload_slice[anmf_pos + 5],
                                        payload_slice[anmf_pos + 6],
                                        payload_slice[anmf_pos + 7],
                                    ]);
                                    budget.check_chunk_bytes(u64::from(img_len))?;
                                    if &img_tag != b"VP8 " {
                                        return Err(ImgError::malformed(
                                            "WebP ANMF ALPH must be followed by VP8 chunk",
                                            Some(cur.stream_offset() + anmf_pos as u64),
                                        ));
                                    }
                                    anmf_pos += 8;
                                    let img_avail = payload_slice.len().saturating_sub(anmf_pos);
                                    if (img_avail as u64) < u64::from(img_len) {
                                        if is_complete {
                                            return Err(ImgError::malformed_bounds(
                                                "truncated WebP ANMF VP8 chunk after ALPH",
                                                Some(cur.stream_offset() + anmf_pos as u64),
                                                u64::from(img_len),
                                                img_avail as u64,
                                            ));
                                        }
                                    } else {
                                        validate_webp_inner_bitstream(
                                            &img_tag,
                                            &payload_slice[anmf_pos..anmf_pos + img_len as usize],
                                            cur.stream_offset() + anmf_pos as u64,
                                            fw,
                                            fh,
                                            is_complete,
                                            budget,
                                        )?;
                                    }
                                } else if is_complete {
                                    return Err(ImgError::malformed(
                                        "WebP ANMF ALPH missing following VP8 chunk",
                                        Some(cur.stream_offset() + anmf_pos as u64),
                                    ));
                                }
                            } else {
                                validate_webp_inner_bitstream(
                                    &sub_tag,
                                    &payload_slice[anmf_pos..anmf_pos + sub_len as usize],
                                    cur.stream_offset() + anmf_pos as u64,
                                    fw,
                                    fh,
                                    is_complete,
                                    budget,
                                )?;
                            }
                        } else if is_complete {
                            return Err(ImgError::malformed(
                                "WebP ANMF missing nested frame chunk",
                                Some(cur.stream_offset()),
                            ));
                        }
                        saw_image_data = true;
                    }
                    b"VP8 " | b"VP8L" => {
                        validate_webp_inner_bitstream(
                            &fourcc,
                            payload_slice,
                            cur.stream_offset(),
                            width,
                            height,
                            is_complete,
                            budget,
                        )?;
                        saw_image_data = true;
                    }
                    _ => {}
                }
                let advance = usize::try_from(padded.min(payload_avail))
                    .map_err(|_| ImgError::overflow("webp_chunk_advance", Some(padded), None))?;
                cur.skip(advance)?;
            }

            if is_complete && !saw_image_data {
                return Err(ImgError::malformed(
                    "WebP VP8X container missing VP8/VP8L/ANMF image data",
                    Some(cur.stream_offset()),
                ));
            }

            Ok(PreflightReport {
                container: ContainerKind::Webp,
                width: Some(width),
                height: Some(height),
                estimated_live_bytes: live_bytes,
                frames: frames.max(1),
                progressive_scans: 0,
                metadata_bytes,
                chunks_or_boxes_inspected: guard.steps(),
            })
        }
        other => Err(ImgError::malformed(
            format!("unexpected WebP first chunk {other:?}"),
            Some(12),
        )),
    }
}
